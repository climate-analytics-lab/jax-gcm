r"""Write JCM output as CMOR NetCDF files, one variable per file.

Reads one or more JCM netCDF files, or a JCM run directory containing
``*_monthly_YYYY-MM.nc`` and/or ``*_day*.nc`` chunk files, and writes into
``--out``::

    <var>_Amon_<model>_<experiment>_<member>_<grid>_<YYYYMM>-<YYYYMM>.nc
    <var>_day_<model>_<experiment>_<member>_<grid>_<YYYYMMDD>-<YYYYMMDD>.nc
    sftlf_fx_<model>_<experiment>_<member>_<grid>.nc
    areacella_fx_<model>_<experiment>_<member>_<grid>.nc

Three CMOR tables are written: ``Amon`` (monthly means), ``day`` (daily means,
plus ``tasmax``/``tasmin``) and ``fx`` (fixed fields). 3-D fields are
interpolated to pressure levels, by default the CMOR ``plev19`` coordinate for
``Amon`` and ``plev8`` for ``day``. For ``day``, input that is not already
calendar-day means is aggregated to calendar days: averaged output
(``cell_methods: time: mean``) by the time each averaging interval spends in
the day, sub-daily instantaneous output by the day of each sample's time
stamp. ``--start-year``/``--end-year`` select what is written: an averaging
interval that crosses New Year still contributes to the days on either side.

The tool knows no experiment or intercomparison. Which variables and levels a
project asks for, and how it arranges its directories, are passed in with
``--variables``, ``--plevs``/``--daily-plevs`` and ``--out``.

The variable mappings, CF metadata, constants and the atomic single-variable
NetCDF writer are in :mod:`jcm.cmor_converter`, which ``tools/aerocom_cmor.py``
shares.

Examples
--------
A completed run directory, every variable the run can supply, monthly and
daily::

    python tools/cmor_writer.py /path/to/jcm-run \
        --model JCM-ECHAM-1M --experiment amip --member r1i1p1f1 \
        --out cmor/amip/r1i1p1f1

A chosen set of daily variables on two levels::

    python tools/cmor_writer.py /path/to/jcm-run --freq day \
        --model JCM-ECHAM-1M --experiment amip \
        --variables pr,tas,tasmax,tasmin,rlut,ua,zg --daily-plevs 850,200 \
        --out cmor/amip/r1i1p1f1

"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import pathlib
import re
import sys
import warnings
from collections.abc import Collection, Sequence

import numpy as np
import xarray as xr

from jcm.analysis import validate_pressure_levels
from jcm.cmor_converter import (
    CMOR_META,
    FX_VARS,
    PLEV_VARS,
    cmor_variable,
    date_ymd,
    extract_direct_variable,
    extract_plev_variable,
    extract_prw,
    extract_tas,
    get_time_bounds,
    median_step_days,
    time_bounds_names,
    to_cmip_layout,
    validate_token,
    validate_variant_label,
    write_cmor_variable,
)
from jcm.temporal_aggregation import time_cell_operations

#: The CMOR ``plev19`` coordinate [hPa], which the ``Amon`` table puts its
#: 3-D fields on: troposphere and stratosphere up to 1 hPa.
PLEV19_HPA: tuple[float, ...] = (
    1000.0, 925.0, 850.0, 700.0, 600.0, 500.0, 400.0, 300.0, 250.0,
    200.0, 150.0, 100.0, 70.0, 50.0, 30.0, 20.0, 10.0, 5.0, 1.0,
)

#: The CMOR ``plev8`` coordinate [hPa], which the ``day`` table puts its 3-D
#: fields on.
PLEV8_HPA: tuple[float, ...] = (
    1000.0, 850.0, 700.0, 500.0, 250.0, 100.0, 50.0, 10.0,
)

#: Default daily variable set: every time-varying CMOR variable.
DEFAULT_DAILY_VARS: tuple[str, ...] = tuple(
    v for v in CMOR_META if v not in FX_VARS
)

#: Default monthly variable set: the same without the daily extremes, which
#: cannot be formed from monthly means.
DEFAULT_MONTHLY_VARS: tuple[str, ...] = tuple(
    v for v in DEFAULT_DAILY_VARS if v not in ("tasmax", "tasmin")
)


@dataclasses.dataclass(frozen=True)
class _Table:
    """Per-CMOR-table defaults for the time-varying variables."""

    frequency: str
    plevs_hpa: tuple[float, ...]
    variables: tuple[str, ...]
    #: Leading digits of ``YYYYMMDD`` kept in the filename date stamp.
    stamp_digits: int


_TABLES: dict[str, _Table] = {
    "Amon": _Table("mon", PLEV19_HPA, DEFAULT_MONTHLY_VARS, 6),
    "day": _Table("day", PLEV8_HPA, DEFAULT_DAILY_VARS, 8),
}

_MONTHLY_FILE_RE = re.compile(r"^(?P<prefix>.+)_monthly_\d{4}-\d{2}\.nc$")
_CHUNK_FILE_RE = re.compile(r"^(?P<prefix>.+)_day(?P<day>\d+(?:\.\d+)?)\.nc$")


def _seconds_since(values, origin) -> np.ndarray:
    """Seconds from ``origin`` to each of ``values`` (datetime64 or cftime)."""
    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.datetime64):
        return (values - origin) / np.timedelta64(1, "s")
    return np.array([(v - origin).total_seconds() for v in values.ravel()],
                    dtype=np.float64).reshape(values.shape)


def _midnight(value):
    """Return 00:00 of the calendar day that holds ``value`` (datetime64 or cftime)."""
    if isinstance(value, np.datetime64):
        return value.astype("datetime64[D]").astype(value.dtype)
    return value.replace(hour=0, minute=0, second=0, microsecond=0)


def _day_starts(origin, n_days: int) -> np.ndarray:
    """Return the first ``n_days`` midnights from ``origin`` (itself a midnight)."""
    if isinstance(origin, np.datetime64):
        return origin + np.arange(n_days) * np.timedelta64(1, "D")
    return np.array([origin + datetime.timedelta(days=k) for k in range(n_days)])


#: Seconds in a calendar day.
_DAY_S = 86400.0

#: Calendar days aggregated in one piece. The seconds each input sample spends
#: in each day are a matrix with a handful of entries per row; it is laid out
#: densely one block of days at a time, so its size grows with the length of
#: the run and not with its square, while a variable still costs a few array
#: operations per block and not per day.
_DAY_BLOCK = 64

#: CMOR variables the daily aggregation forms itself from the input at its own
#: cadence, because they cannot be formed from the daily means of the source
#: fields: the daily extremes, and a product of saved fields (the column
#: water vapour, humidity times layer mass), whose mean is not the product of
#: the means. They are stored under their CMOR names, and a field of one of
#: these names is written as that variable, as an input's own ``tasmax`` is.
_FORMED_AT_INPUT_CADENCE = ("tasmax", "tasmin", "prw")


def _in_years(times: xr.DataArray, start_year: int | None, end_year: int | None) -> np.ndarray:
    """Whether each of ``times`` is in the calendar years ``start_year`` to ``end_year``."""
    years = times.dt.year.values
    keep = np.ones(years.shape, dtype=bool)
    if start_year is not None:
        keep &= years >= start_year
    if end_year is not None:
        keep &= years <= end_year
    return keep


def _is_interval_mean(ds: xr.Dataset) -> bool:
    """Whether the time-dependent variables of ``ds`` are means over its ``time_bounds``.

    JCM writes ``time_bounds`` on instantaneous output too (for a sample they
    are the save interval that ended at it) and marks averaged output with
    ``cell_methods: time: mean`` on every time-dependent variable
    (:meth:`jcm.predictions.ModelPredictions.to_xarray`). The marker, not the
    presence of bounds, therefore says whether the bounds are averaging
    intervals. Bookkeeping variables without it (a monthly file's
    ``time_coverage``) do not make a file instantaneous, so one marked
    variable is enough.
    """
    bounds = set(time_bounds_names(ds))
    return any(
        "mean" in time_cell_operations(var.attrs.get("cell_methods", ""))
        for name, var in ds.data_vars.items()
        if name not in bounds and "time" in var.dims
    )


def _interval_contributions(bounds: np.ndarray):
    """Return what each averaging interval contributes to each calendar day it touches.

    ``(origin, sample, day, weight, full)``: ``sample[k]`` spends
    ``weight[k]`` seconds in the day ``day[k]`` days after the midnight
    ``origin``, and a day is complete when its weights sum to ``full`` (the
    day's length, to within a second). An interval that crosses midnight has
    one entry per day it touches, so the arrays are as long as the input, not
    as the input times the number of days.
    """
    origin = _midnight(bounds[:, 0].min())
    edges = _seconds_since(bounds, origin)
    index = np.nonzero(edges[:, 1] > edges[:, 0])[0]
    start, end = edges[index, 0], edges[index, 1]
    first = np.floor(start / _DAY_S).astype(np.int64)
    last = np.maximum(first, np.ceil(end / _DAY_S).astype(np.int64) - 1)
    touched = last - first + 1
    day = np.repeat(first, touched) + (
        np.arange(touched.sum()) - np.repeat(np.cumsum(touched) - touched, touched)
    )
    weight = (
        np.minimum(np.repeat(end, touched), (day + 1) * _DAY_S)
        - np.maximum(np.repeat(start, touched), day * _DAY_S)
    )
    return origin, np.repeat(index, touched), day, weight, _DAY_S - 1.0


def _sample_contributions(times: np.ndarray, bounds: np.ndarray | None):
    """Return what each instantaneous sample contributes to the day of its time stamp.

    The same ``(origin, sample, day, weight, full)`` as
    :func:`_interval_contributions`, with every sample counting once in the
    calendar day that holds its stamp. A day is complete when it holds as
    many samples as the sampling step always puts in a day: the whole number
    of steps in 24 h, so a step that does not divide the day (9 h: two or
    three samples a day) loses no day inside the run. The step is the width
    of the save intervals in ``bounds`` when the file has them, otherwise the
    spacing of the stamps; a single sample without bounds has no step and
    completes no day.
    """
    origin = _midnight(times.min())
    seconds = _seconds_since(times, origin)
    day = np.floor(seconds / _DAY_S).astype(np.int64)
    if bounds is not None and bounds.shape[0] > 0:
        steps = _seconds_since(bounds[:, 1], origin) - _seconds_since(bounds[:, 0], origin)
    else:
        steps = np.diff(np.sort(seconds))
    steps = steps[steps > 0.0]
    # the tolerance keeps a step a rounding error over a divisor of the day
    per_day = max(1.0, np.floor(_DAY_S / np.median(steps) + 1e-6)) if steps.size else np.inf
    return origin, np.arange(seconds.size), day, np.ones(seconds.size), per_day


def _resample_to_daily(
    ds: xr.Dataset,
    start_year: int | None = None,
    end_year: int | None = None,
    form: Collection[str] = _FORMED_AT_INPUT_CADENCE,
) -> xr.Dataset:
    """Aggregate a JCM Dataset to calendar-day means plus ``tasmax``/``tasmin``.

    Only the days of the calendar years ``start_year`` to ``end_year`` are
    formed; ``ds`` should hold every interval that reaches into them
    (:func:`_slice_years` with ``reaching``). ``form`` names the variables of
    :data:`_FORMED_AT_INPUT_CADENCE` that are wanted: each reads its source
    fields at the input cadence, which the others are spared.

    **Interval means** (:func:`_is_interval_mean`, with ``time_bounds``):
    every interval contributes to each calendar day in proportion to the time
    it spends in that day. The intervals of a run need not be equal (a save
    interval is cut short at a month edge) and need not end at midnight (a
    run that starts at noon with a one-day save interval), so neither an
    unweighted mean nor assigning an interval to the day of its time stamp
    gives the daily mean. ``tasmax``/``tasmin`` are the extremes
    of the intervals that touch the day, which bound the true extremes from
    inside because a mean hides the extreme within its interval.

    **Instantaneous samples** (everything else, whether or not the file has
    ``time_bounds``): every sample belongs to the calendar day of its time
    stamp and counts equally. JCM stamps a sample at the end of its save
    interval, so the one taken at midnight opens the new day.

    Either way a day the input does not cover completely is left out: a mean
    over part of a day is not a daily mean. For samples that is a day with
    fewer of them than the sampling step puts in a day, which is the first
    day of a run (its opening midnight is not saved) and the day its closing
    midnight sample starts.

    The source fields are averaged, and the CMOR variables are then made from
    their daily means, except those of :data:`_FORMED_AT_INPUT_CADENCE`.
    Pressure-level fields are therefore interpolated from the daily-mean
    profile at the daily-mean pressure, as the monthly table's are from
    monthly means. Against interpolating each 6-hourly sample first, that
    moves ``ta`` by 0.001 K rms (0.015 K at most) and ``zg`` by 0.007 m rms
    (0.12 m at most) on the 850, 500 and 250 hPa levels in ten days of
    developed weather in a T31 SPEEDY run.
    """
    bounds = get_time_bounds(ds)
    ds_no_bounds = ds.drop_vars(time_bounds_names(ds))
    # Before aggregation (see _FORMED_AT_INPUT_CADENCE): near-surface
    # temperature for the daily extremes, and the column water vapour.
    extremes = [name for name in ("tasmax", "tasmin") if name in form]
    tas_raw = extract_tas(ds_no_bounds) if extremes else None
    prw_raw = extract_prw(ds_no_bounds) if "prw" in form else None

    if bounds is not None and bounds.shape[0] > 0 and _is_interval_mean(ds):
        origin, sample, day, weight, full = _interval_contributions(bounds.values)
        covered = "partly covered by the input"
    else:
        origin, sample, day, weight, full = _sample_contributions(
            ds["time"].values, None if bounds is None else bounds.values)
        covered = "holding fewer samples than a full day"

    whole = np.bincount(day, weights=weight) >= full
    all_days = _day_starts(origin, whole.size)
    wanted = _in_years(xr.DataArray(all_days, dims="day"), start_year, end_year)
    complete = whole & wanted
    if not complete.any():
        raise ValueError(
            "The input covers no complete calendar day"
            + ("" if wanted.all() else f" of the years [{start_year}, {end_year}]")
            + ", so no daily mean can be formed from it."
        )
    if not whole[wanted].all():
        print(
            f"INFO tools/cmor_writer.py: {int((wanted & ~whole).sum())} "
            f"calendar day(s) {covered} were left out.",
            file=sys.stderr,
        )
    days = np.nonzero(complete)[0]
    day_values = all_days[days]

    # The contributions sorted by day, and where each complete day's begin.
    order = np.argsort(day, kind="stable")
    sample, day, weight = sample[order], day[order], weight[order]
    begin = np.searchsorted(day, days, side="left")
    end = np.searchsorted(day, days, side="right")

    # Per block of days: the samples that touch it (``columns``) with their
    # weights as a (day, sample) matrix, and the same samples listed day by
    # day (``listed``, a sample that touches two days twice) with the offset
    # at which each day's begin (``starts``).
    blocks = []
    for lo in range(0, days.size, _DAY_BLOCK):
        hi = min(lo + _DAY_BLOCK, days.size)
        counts = end[lo:hi] - begin[lo:hi]
        entries = np.concatenate([np.arange(begin[k], end[k]) for k in range(lo, hi)])
        listed = sample[entries]
        columns, column_of = np.unique(listed, return_inverse=True)
        matrix = np.zeros((hi - lo, columns.size))
        matrix[np.repeat(np.arange(hi - lo), counts), column_of] = weight[entries]
        blocks.append((
            columns, xr.DataArray(matrix, dims=("day", "time")),
            listed, np.cumsum(counts) - counts,
        ))

    def _weighted_mean(da: xr.DataArray) -> xr.DataArray:
        # weighted over the valid samples only, as a plain mean skips NaN
        parts = []
        for columns, weights, _, _ in blocks:
            block = da.isel(time=columns)
            num = xr.dot(weights, block.fillna(0.0), dim="time")
            den = xr.dot(weights, block.notnull().astype(np.float64), dim="time")
            parts.append(num / den.where(den > 0.0))
        out = xr.concat(parts, dim="day").astype(da.dtype, copy=False)
        out.attrs = dict(da.attrs)
        return out

    def _extreme(da: xr.DataArray, ufunc: np.ufunc) -> xr.DataArray:
        # ``fmax``/``fmin`` skip NaN as a plain extreme does; ``reduceat``
        # reduces each day's run of the listed samples in one call
        parts = []
        for _, _, listed, starts in blocks:
            block = da.isel(time=listed)
            if block.chunks is not None:
                block = block.chunk({"time": -1})
            parts.append(xr.apply_ufunc(
                lambda values, starts=starts: ufunc.reduceat(values, starts, axis=-1),
                block,
                input_core_dims=[["time"]],
                output_core_dims=[["day"]],
                dask="parallelized",
                output_dtypes=[da.dtype],
                dask_gufunc_kwargs={"output_sizes": {"day": starts.size}},
                keep_attrs=True,
            ))
        return xr.concat(parts, dim="day").transpose("day", ...)

    data_vars = {}
    for name, da in ds_no_bounds.data_vars.items():
        if "time" not in da.dims:
            data_vars[name] = da
        elif da.dtype.kind in "fiub":
            data_vars[name] = _weighted_mean(
                da if da.dtype.kind == "f" else da.astype(np.float64)
            )
        # a non-numeric time series has no mean and is not exported
    daily = xr.Dataset(data_vars, attrs=dict(ds.attrs))
    if prw_raw is not None:
        daily["prw"] = _weighted_mean(prw_raw)
    if tas_raw is not None:
        for name, ufunc in (("tasmax", np.fmax), ("tasmin", np.fmin)):
            if name in extremes and name not in daily.data_vars:
                daily[name] = _extreme(tas_raw, ufunc)
    daily = daily.rename({"day": "time"}).assign_coords(time=("time", day_values))
    daily["time"].attrs = {k: v for k, v in ds["time"].attrs.items() if k != "bounds"}
    daily["time"].encoding = dict(ds["time"].encoding)

    one_day = (
        np.timedelta64(1, "D")
        if isinstance(day_values[0], np.datetime64)
        else datetime.timedelta(days=1)
    )
    tb = np.stack([day_values, day_values + one_day], axis=-1)
    daily["time_bounds"] = xr.DataArray(tb, dims=("time", "bounds"))
    daily["time"].attrs["bounds"] = "time_bounds"
    return daily


def _warn_if_samples(ds: xr.Dataset, table: str) -> xr.Dataset:
    """Warn when input already at the table's cadence holds samples, not means.

    The ``Amon`` and ``day`` tables hold time means and the files say so in
    ``cell_methods``. One instantaneous sample per month or day is not a mean
    of it, and there is nothing to aggregate it from, so the fields are
    written as they are and the user is told.
    """
    if not _is_interval_mean(ds):
        warnings.warn(
            f"The input's variables do not declare 'cell_methods: time: mean' "
            f"(JCM marks averaged output with it), so they are instantaneous "
            f"samples; table {table!r} holds time means and the files will "
            "label one sample per period as its mean. Convert averaged output "
            "(run.output_averages=true) instead.",
            UserWarning,
            stacklevel=3,
        )
    return ds


def _are_calendar_days(bounds: np.ndarray) -> bool:
    """Whether every interval of ``bounds`` runs from one midnight to the next."""
    edges = _seconds_since(bounds, _midnight(bounds[:, 0].min()))
    return bool(
        np.all(edges[:, 0] % _DAY_S == 0.0) and np.all(edges[:, 1] - edges[:, 0] == _DAY_S)
    )


def _are_calendar_months(bounds: np.ndarray) -> bool:
    """Whether every interval of ``bounds`` runs from the start of a month to the next."""
    for start, end in bounds:
        (y0, m0, d0), (y1, m1, d1) = date_ymd(start), date_ymd(end)
        if not (d0 == d1 == 1 and _midnight(start) == start and _midnight(end) == end
                and (y1 * 12 + m1) - (y0 * 12 + m0) == 1):
            return False
    return True


def _match_table_cadence(
    ds: xr.Dataset,
    table: str,
    resample_daily: bool,
    start_year: int | None = None,
    end_year: int | None = None,
    form: Collection[str] = _FORMED_AT_INPUT_CADENCE,
) -> xr.Dataset:
    """Check the cadence of ``ds`` against ``table``, aggregating to calendar days for ``day``.

    ``start_year`` and ``end_year`` limit the days an aggregation forms, and
    ``form`` the variables it forms at the input cadence
    (:func:`_resample_to_daily`).

    Interval means are aggregated unless their intervals already are calendar
    days: sub-daily ones, and day-long ones that do not run from midnight to
    midnight (a run started at noon, or the shorter interval a save schedule
    inserts at a month edge). Monthly means are not formed here, so interval
    means for ``Amon`` whose intervals are not calendar months (a fixed
    30-day save interval) are written as they are, with a warning.
    """
    bounds = get_time_bounds(ds)
    step_days = median_step_days(ds, bounds)
    if step_days is None:
        return ds
    averaged = bounds is not None and _is_interval_mean(ds)
    if table == "Amon":
        if step_days < 25.0:
            raise ValueError(
                f"Expected monthly data for table='Amon', but median time step is "
                f"{step_days:.2f} days. Pass --freq day for daily/sub-daily inputs."
            )
        if averaged and not _are_calendar_months(bounds.values):
            warnings.warn(
                "The input's averaging intervals are not calendar months; table "
                "'Amon' holds calendar-month means and the files will label each "
                "interval as the month it starts in. Convert monthly-mean output "
                "(run.monthly_means=true) instead.",
                UserWarning,
                stacklevel=2,
            )
        return _warn_if_samples(ds, table)
    if step_days > 1.5:
        raise ValueError(
            f"Expected daily or sub-daily data for table='day', but median "
            f"time step is {step_days:.2f} days."
        )
    if step_days >= 0.9 and not averaged:
        return _warn_if_samples(ds, table)
    if step_days >= 0.9 and _are_calendar_days(bounds.values):
        return ds
    if not resample_daily:
        raise ValueError(
            f"Input for table='day' has intervals that are not calendar days "
            f"({step_days * 24:.2f} h cadence). "
            "Enable daily resampling (--resample-daily) to aggregate to daily means "
            "and tasmax/tasmin."
        )
    print(
        f"INFO tools/cmor_writer.py: resampling input ({step_days * 24:.2f} h "
        "cadence) to calendar-day means (plus tasmax/tasmin).",
        file=sys.stderr,
    )
    return _resample_to_daily(ds, start_year, end_year, form)


def _time_stamp(
    ds: xr.Dataset,
    stamp_digits: int,
    time_bounds: xr.DataArray | None = None,
) -> str:
    """Format the ``<start>-<end>`` CMOR date token from ``time_bounds`` (or ``ds['time']``)."""
    if "time" not in ds.coords or ds.sizes.get("time", 0) == 0:
        raise ValueError("Dataset has no non-empty 'time' coordinate.")
    starts = ds.coords["time"].values if time_bounds is None else time_bounds.values[:, 0]
    return "-".join(
        "{:04d}{:02d}{:02d}".format(*date_ymd(t))[:stamp_digits]
        for t in (starts[0], starts[-1])
    )


def cmor_filename(
    var: str,
    table: str,
    model: str,
    experiment: str,
    member: str,
    grid_label: str,
    date_stamp: str | None = None,
) -> str:
    """Return the file name ``<var>_<table>_<model>_<experiment>_<member>_<grid>[_<dates>].nc``.

    This is the order of the CMIP6 data reference syntax; the fixed fields
    carry no date stamp.
    """
    if table == "fx" or not date_stamp:
        return f"{var}_{table}_{model}_{experiment}_{member}_{grid_label}.nc"
    return f"{var}_{table}_{model}_{experiment}_{member}_{grid_label}_{date_stamp}.nc"


def _slice_years(
    ds: xr.Dataset,
    start_year: int | None,
    end_year: int | None,
    *,
    reaching: bool = False,
) -> xr.Dataset:
    """Keep the times of ``ds`` in the calendar years ``start_year`` to ``end_year``.

    A time is in the year of its stamp, which for a mean is the middle of its
    averaging interval. With ``reaching``, a mean is kept whenever its
    interval reaches into the years at all (it ends after the first begins
    and starts in or before the last). That is the input the daily aggregation
    needs: an interval from 23:00 on 31 December to 05:00 on 1 January is
    stamped in the new year and still holds the last hour of the old one.
    """
    if start_year is None and end_year is None:
        return ds
    if start_year is not None and end_year is not None and start_year > end_year:
        raise ValueError(f"The year filter [{start_year}, {end_year}] is empty.")
    if "time" not in ds.coords:
        raise ValueError("Cannot apply --start-year/--end-year: dataset has no 'time' coordinate.")
    bounds = get_time_bounds(ds)
    if reaching and bounds is not None and _is_interval_mean(ds):
        # an interval that ends as a year begins spends no time in it
        ends = bounds.values[:, 1]
        tick = (
            np.timedelta64(1, "us")
            if np.issubdtype(ends.dtype, np.datetime64)
            else datetime.timedelta(microseconds=1)
        )
        last_instant = bounds[:, 1].copy(data=ends - tick)
        keep = (
            _in_years(last_instant, start_year, None)
            & _in_years(bounds[:, 0], None, end_year)
        )
    else:
        keep = _in_years(ds["time"], start_year, end_year)
    sliced = ds.isel(time=np.nonzero(keep)[0])
    if sliced.sizes.get("time", 0) == 0:
        raise ValueError(
            f"Year filter [{start_year}, {end_year}] left zero timesteps."
        )
    return sliced


def convert_dataset(
    ds: xr.Dataset,
    *,
    model: str,
    experiment: str,
    member: str = "r1i1p1f1",
    table: str = "Amon",
    grid_label: str = "gn",
    outdir: pathlib.Path,
    variables: Sequence[str] | None = None,
    plevs_hpa: Sequence[float] | None = None,
    fx_vars: Collection[str] | None = None,
    resample_daily: bool = True,
    start_year: int | None = None,
    end_year: int | None = None,
    dry_run: bool = False,
) -> tuple[dict[str, str], list[str]]:
    """Write one JCM Dataset as CMOR files in ``outdir``.

    ``variables`` selects the CMOR variables to export (default: the table's
    standard set). ``fx_vars`` selects the fixed grid fields to write alongside
    them: ``None`` means every fixed field, or just those named in an explicit
    ``variables``; pass an empty collection to write none.

    Returns ``(written, missing)``: the filename written for each CMOR
    variable, and the sorted names of the target variables the input could not
    supply.
    """
    validate_token("--model", model)
    validate_token("--experiment", experiment)
    validate_token("--grid-label", grid_label)
    validate_variant_label(member)
    if table not in _TABLES:
        raise ValueError(f"Unsupported CMOR table {table!r}; expected 'Amon' or 'day'.")
    spec = _TABLES[table]

    explicit_plevs = plevs_hpa is not None
    plevs = (
        validate_pressure_levels(plevs_hpa).tolist()
        if explicit_plevs
        else list(spec.plevs_hpa)
    )

    if variables is None:
        target_vars = list(spec.variables)
    else:
        unknown = [v for v in variables if v not in CMOR_META]
        if unknown:
            raise ValueError(f"Unknown CMOR variable(s): {', '.join(unknown)}")
        target_vars = list(dict.fromkeys(variables))
    if fx_vars is None:
        fx_vars = FX_VARS if variables is None else target_vars

    # The year filter applies to what is written. An aggregation to days is
    # first given every mean that reaches into the years, so that the first
    # and last day of the selection are complete.
    ds = _slice_years(ds, start_year, end_year, reaching=True)
    ds = _match_table_cadence(
        ds, table, resample_daily, start_year, end_year,
        form=[name for name in _FORMED_AT_INPUT_CADENCE if name in target_vars],
    )
    ds = _slice_years(ds, start_year, end_year)
    time_bounds = get_time_bounds(ds)

    if not dry_run:
        outdir.mkdir(parents=True, exist_ok=True)
    date_stamp = _time_stamp(ds, spec.stamp_digits, time_bounds)

    # Stream one variable at a time (time-varying first, then fx) to keep peak
    # memory low on long runs: (variable, table, frequency, date stamp, bounds).
    jobs = [
        (v, table, spec.frequency, date_stamp, time_bounds)
        for v in sorted(set(target_vars) - FX_VARS)
    ] + [(v, "fx", "fx", None, None) for v in sorted(FX_VARS.intersection(fx_vars))]

    written: dict[str, str] = {}
    missing: list[str] = []
    for cmor, tbl, frequency, stamp, bounds in jobs:
        if cmor in PLEV_VARS:
            da = extract_plev_variable(ds, cmor, plevs, subset_preinterp=explicit_plevs)
        elif cmor in _FORMED_AT_INPUT_CADENCE and cmor in ds.data_vars:
            da = ds[cmor]
        else:
            da = extract_direct_variable(ds, cmor)
        if da is None:
            missing.append(cmor)
            continue
        fname = cmor_filename(cmor, tbl, model, experiment, member, grid_label, stamp)
        written[cmor] = write_cmor_variable(
            cmor_variable(to_cmip_layout(da), cmor, table=tbl),
            outdir / fname,
            {
                "Conventions": "CF-1.8",
                "model_id": model,
                "source_id": model,
                "experiment_id": experiment,
                "variant_label": member,
                "table_id": tbl,
                "variable_id": cmor,
                "realm": "atmos",
                "frequency": frequency,
                "grid_label": grid_label,
                "comment": "Produced by tools/cmor_writer.py from JCM output.",
            },
            time_bounds=bounds,
            dry_run=dry_run,
        )

    missing.sort()
    if missing and variables is not None:
        warnings.warn(
            f"Requested CMOR variable(s) not available in input ({table}): "
            f"{', '.join(missing)}",
            UserWarning,
            stacklevel=2,
        )
    return written, missing


def _classify_inputs(
    files: Sequence[pathlib.Path],
) -> tuple[list[tuple[pathlib.Path, re.Match]], list[tuple[pathlib.Path, re.Match]]]:
    """Split ``files`` into monthly files and chunk files (ordered by day), by filename."""
    monthly = [(p, m) for p in files if (m := _MONTHLY_FILE_RE.match(p.name))]
    chunks = sorted(
        ((p, m) for p in files if (m := _CHUNK_FILE_RE.match(p.name))),
        key=lambda item: float(item[1].group("day")),
    )
    return monthly, chunks


def discover_inputs(
    paths: Sequence[pathlib.Path],
    freq: str = "auto",
    prefix: str | None = None,
) -> dict[str, list[pathlib.Path]]:
    """Resolve input files or a JCM run directory into ``{'Amon': [...], 'day': [...]}``."""
    if len(paths) == 1 and paths[0].is_dir():
        run_dir = paths[0]
        monthly, chunks = _classify_inputs(sorted(run_dir.glob("*.nc")))
        if prefix is not None:
            monthly = [(p, m) for p, m in monthly if m.group("prefix") == prefix]
            chunks = [(p, m) for p, m in chunks if m.group("prefix") == prefix]
        else:
            prefixes = {m.group("prefix") for _, m in monthly + chunks}
            if len(prefixes) > 1:
                raise ValueError(
                    f"Multiple JCM run prefixes found in {run_dir}: "
                    f"{', '.join(sorted(prefixes))}. Pass --prefix or explicit file paths."
                )

        out: dict[str, list[pathlib.Path]] = {}
        if freq != "day" and monthly:
            out["Amon"] = [p for p, _ in monthly]
        if freq != "mon" and chunks:
            out["day"] = [p for p, _ in chunks]
        if freq == "both" and len(out) < 2:
            missing_tables = [t for t in _TABLES if t not in out]
            raise FileNotFoundError(
                f"--freq both requested, but missing {', '.join(missing_tables)} files in {run_dir}"
            )
        if not out:
            raise FileNotFoundError(
                f"No *_monthly_YYYY-MM.nc or *_day*.nc files found in {run_dir}"
            )
        return out

    files = [pathlib.Path(p) for p in paths]
    dirs = [str(p) for p in files if p.is_dir()]
    if dirs:
        raise ValueError(
            f"Pass either a single run directory or explicit NetCDF files, not both: {', '.join(dirs)}"
        )
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Input file(s) not found: {', '.join(missing)}")
    if freq == "day":
        return {"day": files}
    if freq == "mon":
        return {"Amon": files}

    monthly, chunks = _classify_inputs(files)
    chunk_files = [p for p, _ in chunks]
    if monthly and chunks and len(monthly) + len(chunks) == len(files):
        return {"Amon": [p for p, _ in monthly], "day": chunk_files}
    if freq == "both":
        raise FileNotFoundError(
            "--freq both requires both *_monthly_YYYY-MM.nc and *_day*.nc inputs."
        )
    if len(chunks) == len(files):
        return {"day": chunk_files}
    return {"Amon": files}


def _open_inputs(files: Sequence[pathlib.Path]) -> xr.Dataset:
    if len(files) == 1:
        try:
            # Lazy, so that the daily aggregation reads only the fields the
            # requested variables are made from, not the whole file.
            return xr.open_dataset(files[0], chunks={})
        except (ImportError, ValueError):
            # dask is not installed
            return xr.open_dataset(files[0])
    try:
        return xr.open_mfdataset(
            [str(p) for p in files],
            combine="by_coords",
            data_vars="minimal",
            coords="minimal",
            compat="override",
        )
    except ImportError:
        # Fallback when dask is not installed.
        datasets = [xr.open_dataset(p) for p in files]
        try:
            combined = xr.concat(
                datasets,
                dim="time",
                data_vars="minimal",
                coords="minimal",
                compat="override",
            )
            return combined.sortby("time")
        finally:
            for d in datasets:
                d.close()


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "inputs",
        nargs="+",
        type=pathlib.Path,
        help="JCM run directory or one or more JCM output NetCDF files",
    )
    ap.add_argument("--model", required=True, help="Model name for CMOR filenames (no underscores)")
    ap.add_argument(
        "--experiment",
        required=True,
        help="Experiment name for CMOR filenames and the experiment_id attribute (no underscores)",
    )
    ap.add_argument(
        "--member",
        default="r1i1p1f1",
        help="CMIP variant label (default: %(default)s)",
    )
    ap.add_argument(
        "--grid-label",
        default="gn",
        help="CMOR grid label (default: %(default)s)",
    )
    ap.add_argument(
        "--freq",
        default="auto",
        choices=("auto", "both", "mon", "day"),
        help="Which frequencies to export (default: %(default)s)",
    )
    ap.add_argument(
        "--prefix",
        help="Optional JCM filename prefix when a directory contains multiple runs",
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("cmor"),
        help="Directory the files are written into (default: %(default)s)",
    )
    ap.add_argument(
        "--variables",
        help="Optional comma-separated subset of CMOR variables to export",
    )
    ap.add_argument(
        "--plevs",
        help="Comma-separated pressure levels in hPa for monthly 3D fields (default: the 19 levels of plev19)",
    )
    ap.add_argument(
        "--daily-plevs",
        help="Comma-separated pressure levels in hPa for daily 3D fields (default: the 8 levels of plev8)",
    )
    ap.add_argument(
        "--start-year",
        type=int,
        help="Optional first calendar year (inclusive) to write",
    )
    ap.add_argument(
        "--end-year",
        type=int,
        help="Optional last calendar year (inclusive) to write",
    )
    ap.add_argument(
        "--resample-daily",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Aggregate input whose intervals are not calendar days (sub-daily, or day-long but "
        "not midnight to midnight) to daily means plus tasmax/tasmin (default: enabled)",
    )
    ap.add_argument(
        "--no-fx",
        action="store_true",
        help="Skip writing fixed grid fields (sftlf, areacella)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print filenames that would be written without writing NetCDF files",
    )
    return ap


def _split_csv(raw: str) -> list[str]:
    """Split a comma-separated CLI value, dropping empty items."""
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_plev_arg(raw: str | None, flag: str) -> list[float] | None:
    """Parse a ``--plevs``-style value, failing before any input is opened."""
    if raw is None:
        return None
    parts = _split_csv(raw)
    if not parts:
        raise ValueError(f"{flag} must be a non-empty comma-separated list of pressures in hPa.")
    try:
        vals = [float(x) for x in parts]
    except ValueError as exc:
        raise ValueError(f"{flag}={raw!r}: could not parse pressure levels as floats.") from exc
    return validate_pressure_levels(vals).tolist()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    variables = _split_csv(args.variables) if args.variables else None
    plevs = {
        "Amon": _parse_plev_arg(args.plevs, "--plevs"),
        "day": _parse_plev_arg(args.daily_plevs, "--daily-plevs"),
    }

    grouped = discover_inputs(args.inputs, freq=args.freq, prefix=args.prefix)
    outdir = args.out

    # Fixed fields are written once, from the first table that can supply them.
    remaining_fx: set[str] = set()
    if not args.no_fx:
        remaining_fx = set(FX_VARS if variables is None else FX_VARS.intersection(variables))

    all_written: list[str] = []
    missing_by_table: dict[str, list[str]] = {}
    for table in _TABLES:
        if table not in grouped:
            continue
        with _open_inputs(grouped[table]) as ds:
            written, missing = convert_dataset(
                ds,
                model=args.model,
                experiment=args.experiment,
                member=args.member,
                table=table,
                grid_label=args.grid_label,
                outdir=outdir,
                variables=variables,
                plevs_hpa=plevs[table],
                fx_vars=set(remaining_fx),
                resample_daily=args.resample_daily,
                start_year=args.start_year,
                end_year=args.end_year,
                dry_run=args.dry_run,
            )
        remaining_fx -= written.keys()
        all_written.extend(written.values())
        if missing:
            missing_by_table[table] = missing

    verb = "would write" if args.dry_run else "wrote"
    print(f"{verb} {len(all_written)} file(s) to {outdir}")
    for fname in all_written:
        print(" ", fname)
    for table, miss in missing_by_table.items():
        print(f"\n{len(miss)} target {table} variable(s) unavailable in input:")
        print("  " + ", ".join(miss))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
