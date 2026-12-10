"""Ozone forcing for the ECHAM-RRTMGP pipeline.

Reads a *pre-interpolated* ozone netCDF (``(time, level=nlev, lat, lon)``
mole/mole — the format produced by ``jcm.data.bc.interpolate_ozone``)
and exposes a per-column profile that ``EchamBoundaryConditions`` hands
straight to RRTMGP. The vertical interpolation from the source file's
plev grid onto the model's hybrid-level centers happens **offline** in
the prep script so the online code is just an array slice — no per-step
``vmap`` of ``jnp.interp``.

Two routing modes, chosen by the declared ``align_mode`` (never by the
file's time axis — :func:`jcm.forcing.resolve_align`, #884; ``auto``
resolves only data-mirror/packaged products, from their manifest kind):

* ``wrap_year`` — a 12-month climatology. Year wraps to itself: the
  record of the model clock's Gregorian calendar month is held, switching
  on the 1st, so the same January slice is returned every January
  regardless of year. Files like ``T63L47_ozone_picontrol.nc``.
* ``by_date`` / ``by_date_interp`` — transient. The file's exact ``time``
  coordinate and ``ForcingData.select(date)`` provide the date-aligned
  slice (e.g. an SSP / historical multi-year run gets the right monthly
  value for *that* year); ``by_date_interp`` interpolates linearly between
  the mid-month means (the mirror's ``ozone_amip`` resolves to it).

In both cases ``ForcingData.select(date)`` descends into
``OzoneClimatology`` (it is a ``tree_math.struct``, i.e. a pytree) and
collapses the ``TimeSeries`` leaf to that step's slice, so downstream
consumers always read a plain ``(nlev, ncols)`` array.

Expected file layout (output of ``jcm/data/bc/interpolate_ozone.py``):
- ``O3``: ``(time, level, lat, lon)`` in mole/mole.
- ``level_pressure_pa``: ``(level,)`` reference pressure in Pa
  (informational; not used at run time).
- ``lat``: ``(nlat,)`` degrees north; values must match the model grid.
- ``lon``: ``(nlon,)`` degrees east; values must match the model grid.
- ``level``: ``(nlev,)`` indices; ``nlev`` must match the model.

Source files in their native plev grid (CMIP6 piControl, SSP forcing,
etc.) should be passed through ``jcm.data.bc.interpolate_ozone`` first.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import tree_math


# Coordinate-match tolerance (degrees). T63 grid spacing is ~1.875°, so
# 1e-3° = ~110 m on the surface — well below any sane regridding error.
_LATLON_TOL_DEG = 1e-3


def _check_level_axis(ds, path, vertical, required: bool) -> None:
    """Compare a file's mid-level hybrid coefficients with the model's.

    The ozone file is mapped onto the model's levels with no vertical
    interpolation, so a file built on other levels (a built-in bundle on a user
    table, or a bundle for a different table) would put ozone at the wrong
    pressures without any error. "The same levels" is
    :func:`jcm.physics.echam.echam_levels.same_hybrid_coefficients`, which
    admits the pySES backend's regularised top interface.
    """
    if "level_a_pa" not in ds or "level_b" not in ds:
        if required:
            raise ValueError(
                f"Ozone file {path} is a published level-resolved bundle, on "
                "one of ECHAM's built-in tables, but this grid's levels are a "
                "user table (grid.level_table) and the file carries no vertical "
                "coordinate (level_a_pa/level_b) to check. Supply a file built "
                "on these levels (jcm.data.bc.interpolate_ozone."
                "vertical_interp_log_p maps a pressure-level field onto "
                "them; a local file is taken as your statement that it is), or "
                "set forcing.ozone_file=analytic.")
        return
    from jcm.physics.echam.echam_levels import same_hybrid_coefficients
    if not same_hybrid_coefficients(
            ds["level_a_pa"].values, ds["level_b"].values,
            vertical.a_centers, vertical.b_centers):
        raise ValueError(
            f"Ozone file {path}: its mid-level hybrid coefficients "
            "(level_a_pa/level_b) are not the model's, so mapping it level for "
            "level would put ozone at the wrong pressures. Build it on this "
            "grid's levels (jcm.data.bc.interpolate_ozone.vertical_interp_log_p "
            "maps a pressure-level field onto them).")


@tree_math.struct
class OzoneClimatology:
    """Per-column ozone profiles in ppmv on the model's vertical grid.

    Carried on :class:`~jcm.forcing.ForcingData` so the seasonal /
    scenario evolution rides through the same ``select(date)`` slicer
    that already drives SST, sea ice, CO2, etc. Pre-select,
    :attr:`o3_ppmv` is a :class:`~jcm.forcing.TimeSeries` of shape
    ``(ntime, nlev, ncols)`` (12 for a climatology, ``> 12`` for a
    transient file); post-select it is a plain ``jnp.ndarray`` of
    shape ``(nlev, ncols)`` for the current step.

    The empty sentinel (no climatology file loaded) stays a plain
    zero-size ``jnp.ndarray`` — never a ``TimeSeries`` — so
    :meth:`is_loaded` can structurally distinguish "no data" from
    "loaded but a tiny grid" (SCM column).
    """

    # Either a ``jnp.ndarray`` (post-select slice OR empty sentinel) or a
    # ``TimeSeries`` (pre-select monthly climatology / transient). The
    # annotation is intentionally generic — the same field name is reused
    # on both sides of ``ForcingData.select(date)`` to match how
    # ``sea_surface_temperature`` and friends behave.
    o3_ppmv: Any

    @classmethod
    def from_file(
        cls,
        path: str | Path | list,
        nlon: int,
        nlat: int,
        nlev: int,
        var_name: str = "O3",
        lat_deg: np.ndarray | None = None,
        lon_deg: np.ndarray | None = None,
        align_mode: str = "auto",
        persist: str = "strict",
        anchors: str = "mid_month",
        vertical=None,
        require_vertical_axis: bool = False,
    ) -> "OzoneClimatology":
        """Load a pre-interpolated ozone file as a ``TimeSeries`` leaf.

        The time alignment is declared by ``align_mode``, never inferred
        from the file's time axis (see the module docstring).

        Args:
            path: Path to the netCDF file produced by
                ``jcm.data.bc.interpolate_ozone``, or a list of yearly
                transient files sharing one time epoch (concatenated
                along time and routed to ``BY_DATE_INTERP`` — mid-month
                monthly means are linearly interpolated in time).
            nlon: Expected number of longitude points (must match file).
            nlat: Expected number of latitude points (must match file).
            nlev: Expected number of vertical levels (must match the
                model's hybrid grid; the prep script writes this many).
            var_name: Source variable name (default ``"O3"``).
            lat_deg: Optional 1-D ``(nlat,)`` model latitudes in
                degrees. When provided, the loader checks the file's
                ``lat`` values match within ``1e-3°``. Catches files
                with the right shape but flipped or shifted grids
                (descending vs ascending latitude, ``[0,360)`` vs
                ``[-180,180)`` longitude, etc.) before they silently
                wire ozone into the wrong columns.
            lon_deg: Optional 1-D ``(nlon,)`` model longitudes in
                degrees, same role as ``lat_deg``.
            align_mode: ``wrap_year`` | ``by_date`` | ``by_date_interp``,
                or ``auto`` (default) — resolved from the manifest for a
                data-mirror/packaged product (a transient one →
                ``by_date_interp``) and an error for any other file
                (``forcing.ozone_align``; :func:`jcm.forcing.resolve_align`).
            persist: ``strict`` (default) | ``hold`` — the declared
                out-of-range policy of a transient file
                (``forcing.ozone_persist``): a run outside its time axis
                fails at start under ``strict``, and ``hold`` declares
                holding the end months intended
                (:func:`jcm.forcing.check_forcing_coverage`, #900). Ignored
                for a ``wrap_year`` climatology.
            anchors: ``"mid_month"`` (default) | ``"month_start"`` — the
                reconstruction of a ``wrap_year`` climatology's annual
                cycle (#902, ``forcing.monthly_anchors``): ECHAM's
                mid-month ``time_weights`` interpolation (``mo_o3clim.f90``
                L711/L748) versus the pre-#902 behaviour (held from the
                1st). Ignored for a transient file.

            vertical: the model's ``HybridCoordinates``, when known. The file
                is mapped onto the model level for level, so when it carries
                its own mid-level coefficients (``level_a_pa`` /
                ``level_b``, written by ``jcm.data.bc.interpolate_ozone``)
                they must equal the model's; a mismatch raises.
            require_vertical_axis: raise when ``vertical`` is given but the
                file carries no such coefficients (set by the caller for a
                published bundle on a user level table, which nothing in the
                file can vouch for).

        Returns:
            ``OzoneClimatology`` whose ``o3_ppmv`` is a
            ``TimeSeries`` shaped ``(ntime, nlev, nlon * nlat)`` with
            longitude as the slower index, in ppmv, aligned as declared.

        """
        import xarray as xr
        # Local import: ``jcm.forcing`` already imports this module via
        # ``ForcingData``, so importing it at module top would cycle.
        from jcm.forcing import (WRAP_YEAR, align_mode_code, make_time_series,
                                 persist_code, resolve_align)

        align = align_mode_code(resolve_align(
            align_mode, paths=path, config_key="forcing.ozone_align",
            transient="by_date_interp"))
        persist = persist_code(persist, config_key="forcing.ozone_persist")

        from_yearly_list = isinstance(path, (list, tuple))
        if from_yearly_list:
            # Yearly transient files (issue #610), concatenated along
            # time in the given (ascending-year) order. Raw time values
            # only concatenate meaningfully when every file shares one
            # epoch, so heterogeneous units raise rather than silently
            # producing a scrambled axis.
            paths = [Path(p) for p in path]
            dsets = [xr.open_dataset(p, decode_times=False) for p in paths]
            units = {str(d["time"].attrs.get("units")) for d in dsets}
            if len(units) > 1:
                raise ValueError(
                    f"Yearly ozone files disagree on time units {units}; "
                    "rebuild them with a common epoch.")
            from jcm.forcing import _grid_coords, snap_to_grid
            ref = _grid_coords(dsets[0])
            dsets = [snap_to_grid(d, ref, str(p), str(paths[0]))
                     for d, p in zip(dsets, paths)]
            ds = xr.concat(dsets, dim="time")
            path = paths[0]
            level_sources = list(zip(dsets, paths))
        else:
            path = Path(path)
            # ``decode_times=False`` to read the raw values + units; we
            # decode below only if we end up in the BY_DATE branch.
            ds = xr.open_dataset(path, decode_times=False)
            level_sources = [(ds, path)]
        if var_name not in ds.data_vars:
            raise ValueError(
                f"Ozone file {path} missing '{var_name}' variable; have "
                f"{list(ds.data_vars)}"
            )
        o3 = ds[var_name].values
        if o3.ndim != 4:
            raise ValueError(
                f"Expected '{var_name}' shape (time, level, lat, lon); "
                f"got {o3.shape}"
            )
        ntime, nlev_file, nlat_file, nlon_file = o3.shape
        if (nlev_file, nlon_file, nlat_file) != (nlev, nlon, nlat):
            raise ValueError(
                f"Ozone file grid ({nlev_file}×{nlat_file}×{nlon_file} "
                f"= level×lat×lon) does not match model "
                f"({nlev}×{nlat}×{nlon}). Re-run "
                f"``jcm.data.bc.interpolate_ozone`` against the right "
                f"vertical resolution / horizontal grid."
            )

        if vertical is not None:
            # Each file's own coefficients, not the concatenated dataset's:
            # the time concatenation stacks these static variables along
            # ``time``, and every year of a list has to be on the model's
            # levels, not only the first.
            for source, source_path in level_sources:
                _check_level_axis(source, source_path, vertical,
                                  require_vertical_axis)

        # Coord-value validation — shape match alone won't catch a file
        # with the same N points but flipped/shifted lat or lon (e.g.
        # descending latitude or 0..360 vs -180..180 longitude). Optional
        # because the test fixtures and SCM cases sometimes don't have
        # the model lat/lon to compare against.
        if lat_deg is not None or lon_deg is not None:
            if "lat" not in ds.coords or "lon" not in ds.coords:
                raise ValueError(
                    f"Ozone file {path} missing lat/lon coordinates; "
                    f"cannot validate grid. Either provide a file with "
                    f"both ``lat`` and ``lon`` coords or skip the check "
                    f"by omitting the model coord arrays."
                )
        if lat_deg is not None:
            file_lat = np.asarray(ds["lat"].values, dtype=float)
            if not np.allclose(file_lat, lat_deg, atol=_LATLON_TOL_DEG):
                raise ValueError(
                    f"Ozone file {path} latitudes don't match model "
                    f"grid (atol={_LATLON_TOL_DEG}°). File: "
                    f"[{file_lat[0]:.3f}..{file_lat[-1]:.3f}], "
                    f"model: [{lat_deg[0]:.3f}..{lat_deg[-1]:.3f}]. "
                    f"Re-interpolate the source file onto the model "
                    f"grid via ``jcm.data.bc.interpolate_ozone``."
                )
        if lon_deg is not None:
            file_lon = np.asarray(ds["lon"].values, dtype=float)
            if not np.allclose(file_lon, lon_deg, atol=_LATLON_TOL_DEG):
                raise ValueError(
                    f"Ozone file {path} longitudes don't match model "
                    f"grid (atol={_LATLON_TOL_DEG}°). File: "
                    f"[{file_lon[0]:.3f}..{file_lon[-1]:.3f}], "
                    f"model: [{lon_deg[0]:.3f}..{lon_deg[-1]:.3f}]. "
                    f"Re-interpolate the source file onto the model "
                    f"grid via ``jcm.data.bc.interpolate_ozone``."
                )

        # mole/mole → ppmv (consumed as ppmv by ``RRTMGPRadiation``).
        o3_ppmv_raw = o3 * 1e6
        # Reorder each timestep to (nlev, nlon, nlat) then flatten to
        # ncols matching ``ComposablePhysics._reshape_state_to_columns``
        # (3-D ``(nlev, nlon, nlat) → reshape(nlev, ncols)`` ⇒
        # lon-major, lat-minor in memory).
        o3_t = np.transpose(o3_ppmv_raw, (0, 1, 3, 2))  # (T, lev, lon, lat)
        o3_cols = o3_t.reshape(ntime, nlev, nlon * nlat)

        # Routing by the declared mode. A climatology is the 12-month
        # contract WRAP_YEAR's calendar-month selection assumes; its records
        # carry nominal month-start labels (the source stamps are not read,
        # so idealised-calendar climatologies load). A transient file keeps
        # its decoded exact dates.
        if align == WRAP_YEAR:
            if ntime != 12:
                raise ValueError(
                    f"Ozone file {path} is declared a climatology "
                    f"(align=wrap_year) but has {ntime} time steps; a "
                    "climatology is 12 monthly means. Set "
                    "forcing.ozone_align=by_date / by_date_interp for a "
                    "transient series.")
            times = np.arange("2001-01", "2002-01",
                              dtype="datetime64[M]").astype("datetime64[s]")
        else:
            times = _decode_time_axis(ds, path)

        ts = make_time_series(
            jnp.asarray(o3_cols, dtype=jnp.float32),
            times,
            align_mode=align,
            persist=persist,
            anchors=anchors,
        )
        return cls(o3_ppmv=ts)

    @classmethod
    def empty(cls) -> "OzoneClimatology":
        """Sentinel value used when no climatology file is provided.

        Uses a zero-size ``jnp.ndarray`` (not a ``TimeSeries``) so
        :meth:`is_loaded` can distinguish the sentinel from a
        legitimately-loaded single-column climatology (e.g. an SCM run
        with ``nlon == nlat == 1``). Callers can check
        :meth:`is_loaded` to decide whether to use this forcing or fall
        back to an analytical profile.
        """
        return cls(o3_ppmv=jnp.zeros((0, 0), dtype=jnp.float32))

    def is_loaded(self) -> bool:
        """Cheap Python-side check that the climatology has real data.

        Works at both stages of the forcing pipeline:
        - Pre-select, ``o3_ppmv`` is a ``TimeSeries`` whose ``.values``
          carries the data.
        - Post-select (and for the empty sentinel), ``o3_ppmv`` is a
          plain ``jnp.ndarray``.

        Both expose ``.size``.
        """
        arr = getattr(self.o3_ppmv, "values", self.o3_ppmv)
        return bool(arr.size > 0)


def _decode_time_axis(ds, path: Path):
    """Decode a transient ozone file's exact Gregorian time axis.

    Mirrors ``jcm.forcing._time_axis_from_ds`` but works on the
    raw ``(values, units)`` pair (the file is opened with
    ``decode_times=False`` so a climatology's stamps, which may use an
    idealised calendar, are never decoded).
    """
    import xarray as xr
    from jcm.forcing import _time_axis_from_ds

    # Re-decode just the time coord. ``xr.decode_cf`` on the whole
    # dataset would also try to re-encode masked O3 values etc., which
    # is unnecessary here.
    if "time" not in ds.coords:
        raise ValueError(
            f"Date-aligned ozone file {path} has no decodable ``time`` "
            "coordinate."
        )
    time_da = xr.decode_cf(ds[["time"]])["time"]
    return _time_axis_from_ds(xr.Dataset(coords={"time": time_da}))
