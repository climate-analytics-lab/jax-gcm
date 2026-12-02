"""A daily biomass-burning emission product alongside the monthly anthropogenic one.

The emission loader reads each ``forcing.emissions_file`` list entry as its own
product with its own time axis and alignment, so a daily fire product needs no
new schema: it is a second file whose ``emis_biomass_burning_<species>``
variables carry a daily ``time`` axis, read ``by_date``. These tests pin that,
the per-chunk windowing of a sub-weekly emission stream, and that the monthly
path is untouched.
"""

import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import jax_datetime as jdt
import numpy as np
import xarray as xr

from jcm.date import DateData
from jcm.forcing import BY_DATE, WRAP_YEAR, _select_time_series, make_time_series
from jcm.nudging import finest_dated_spacing, samples_per_span, window_target
from jcm.runners_test import _NULL_EMISSIONS, _compose

_START = np.datetime64("2025-07-20")
_NDAYS = 60


def _daily_times():
    return np.arange(_START, _START + np.timedelta64(_NDAYS, "D"))


def _date(when):
    return DateData.set_date(jdt.to_datetime(np.datetime64(when, "s")))


class DailyFireProductTest(unittest.TestCase):
    def _coords(self):
        from jcm.runners import build_coords
        return build_coords(_compose(["physics=echam", "grid=echam_t42_l8_sigma"]))

    def _build(self, with_daily=True, daily_align="by_date"):
        from omegaconf import open_dict

        from jcm.runners import build_forcing
        coords = self._coords()
        nlon, nlat = coords.horizontal.nodal_shape
        base = {"lon": np.linspace(0, 360, nlon, endpoint=False),
                "lat": np.linspace(-87, 87, nlat)}
        with tempfile.TemporaryDirectory() as tmp:
            # Monthly anthropogenic product: 12 records, January-December.
            monthly = np.stack([np.full((nlon, nlat), 100.0 + m) for m in range(12)])
            anthro = Path(tmp) / "anthro.nc"
            xr.Dataset(
                {"emis_surface_combustion_bc": (("time", "lon", "lat"), monthly)},
                coords={**base, "time": np.arange(12)}).to_netcdf(anthro)
            files, aligns = [str(anthro)], ["wrap_year"]
            if with_daily:
                days = _daily_times()
                # Value encodes the day index (+ 0.5 for the second column) so
                # the selected record is identifiable.
                vals = np.stack([np.full((nlon, nlat), float(d)) for d in range(days.size)])
                daily = Path(tmp) / "fire_2025.nc"
                xr.Dataset(
                    {f"emis_biomass_burning_{sp}": (("time", "lon", "lat"), vals * k)
                     for sp, k in (("so2", 1.0), ("bc", 2.0), ("oc", 3.0))},
                    coords={**base, "time": days}).to_netcdf(daily)
                files.append(str(daily))
                aligns.append(daily_align)
            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam",
                            "grid=echam_t42_l8_sigma"])
            with open_dict(cfg):
                cfg.forcing.emissions_file = files
                cfg.forcing.emissions_align = aligns
            return build_forcing(cfg, coords)

    def test_daily_stream_loads_by_date_next_to_the_monthly_one(self):
        f = self._build()
        em = f.anthropogenic_emissions
        self.assertEqual(int(em["emis_surface_combustion_bc"].align_mode), WRAP_YEAR)
        self.assertEqual(em["emis_surface_combustion_bc"].values.shape[0], 12)
        for sp in ("so2", "bc", "oc"):
            leaf = em[f"emis_biomass_burning_{sp}"]
            self.assertEqual(int(leaf.align_mode), BY_DATE)
            self.assertEqual(leaf.values.shape[0], _NDAYS)
        # Each date picks its own day's record, held through that day
        # (a daily record is stamped 00:00 and covers the 24 h from there).
        for day, hour in ((0, 0), (0, 23), (5, 12), (_NDAYS - 1, 6)):
            when = _START + np.timedelta64(day, "D") + np.timedelta64(hour, "h")
            sel = f.select(_date(when)).anthropogenic_emissions
            for sp, k in (("so2", 1.0), ("bc", 2.0), ("oc", 3.0)):
                self.assertEqual(
                    float(np.asarray(sel[f"emis_biomass_burning_{sp}"])[0, 0]),
                    k * day)
            # The monthly stream steps by calendar month (January = 100).
            month = 100.0 + (when.astype("datetime64[M]").astype(int) % 12)
            self.assertEqual(
                float(np.asarray(sel["emis_surface_combustion_bc"])[0, 0]), month)

    def test_the_monthly_stream_is_unchanged_by_adding_the_daily_one(self):
        with_daily, without = self._build(), self._build(with_daily=False)
        a = with_daily.anthropogenic_emissions["emis_surface_combustion_bc"]
        b = without.anthropogenic_emissions["emis_surface_combustion_bc"]
        np.testing.assert_array_equal(np.asarray(a.values), np.asarray(b.values))
        for when in ("2025-07-31T23:00", "2025-08-01T00:00", "2025-08-20T12:00"):
            np.testing.assert_array_equal(
                np.asarray(with_daily.select(_date(when))
                           .anthropogenic_emissions["emis_surface_combustion_bc"]),
                np.asarray(without.select(_date(when))
                           .anthropogenic_emissions["emis_surface_combustion_bc"]))


class SubWeeklyEmissionWindowTest(unittest.TestCase):
    @staticmethod
    def _mapping():
        days = jdt.to_datetime(_daily_times().astype("datetime64[s]"))
        daily = np.arange(_NDAYS, dtype=np.float32)[:, None, None] * np.ones((_NDAYS, 2, 3), np.float32)
        months = jdt.to_datetime(np.array(
            [np.datetime64(f"2025-{m:02d}-01T00") for m in range(1, 13)]).astype("datetime64[s]"))
        monthly = np.arange(12, dtype=np.float32)[:, None, None] * np.ones((12, 2, 3), np.float32)
        return {"emis_biomass_burning_bc": make_time_series(daily, days, align_mode=BY_DATE),
                "emis_surface_combustion_bc": make_time_series(
                    monthly, months, align_mode=BY_DATE),
                "emis_static": np.ones((2, 3), np.float32)}

    def test_spacing_gate_separates_daily_from_monthly(self):
        m = self._mapping()
        self.assertEqual(finest_dated_spacing(m), 86400)
        self.assertGreater(finest_dated_spacing(
            {"x": m["emis_surface_combustion_bc"]}), 7 * 86400)
        self.assertIsNone(finest_dated_spacing({"x": np.ones(3)}))

    def test_window_selects_like_the_whole_stream(self):
        m = self._mapping()
        span = 5 * 86400
        n = samples_per_span(m, span)
        self.assertEqual(n, 7)
        for start in ("2025-07-20T00", "2025-08-03T07", "2025-09-12T23"):
            t0 = np.datetime64(start).astype("datetime64[s]")
            win = window_target(m, int(t0.astype(np.int64)), n)
            self.assertEqual(win["emis_biomass_burning_bc"].values.shape[0], n)
            # a static leaf goes whole; a dated monthly leaf longer than the
            # window is cut with it (same selection, checked below)
            self.assertIs(win["emis_static"], m["emis_static"])
            for dt_h in (0, 7, 24, 61, 119):
                when = t0 + np.timedelta64(dt_h * 3600, "s")
                if when >= _START + np.timedelta64(_NDAYS, "D"):
                    continue
                date = DateData.set_date(jdt.to_datetime(when))
                for key in ("emis_biomass_burning_bc", "emis_surface_combustion_bc"):
                    np.testing.assert_array_equal(
                        np.asarray(_select_time_series(win[key], date)),
                        np.asarray(_select_time_series(m[key], date)),
                        err_msg=f"{key} start={start} +{dt_h}h")


    def test_window_forcing_windows_emissions_with_the_target_call(self):
        """One ``window_forcing`` call cuts a daily stream like ``window_target``
        and leaves a monthly-only mapping whole.
        """
        from jcm.nudging import window_forcing

        class _Forcing:
            # window_forcing only reads these attributes and calls ``copy``.
            nudging_target = None

            def __init__(self, emis):
                self.anthropogenic_emissions = emis

            def copy(self, **kw):
                return _Forcing(kw.get("anthropogenic_emissions",
                                       self.anthropogenic_emissions))

        m = self._mapping()
        t0 = int(np.datetime64("2025-08-03T07").astype("datetime64[s]").astype(np.int64))
        out = window_forcing(_Forcing(m), t0, 5 * 86400)
        win = window_target(m, t0, samples_per_span(m, 5 * 86400))
        np.testing.assert_array_equal(
            np.asarray(out.anthropogenic_emissions["emis_biomass_burning_bc"].values),
            np.asarray(win["emis_biomass_burning_bc"].values))
        monthly = {"emis_surface_combustion_bc": m["emis_surface_combustion_bc"]}
        f = _Forcing(monthly)
        self.assertIs(window_forcing(f, t0, 5 * 86400), f)


class ChunkedDailyEmissionWindowTest(unittest.TestCase):
    """The chunked runner hands each chunk its window of a daily stream, and a
    monthly stream goes whole; the result is unchanged either way.
    """

    def _run(self, tmpdir, daily):
        from jcm.forcing import make_time_series as mts
        from jcm.model import Model
        from jcm.runners import _ensure_parent_forcing, build_forcing, build_model, run_chunked

        cfg = _compose([
            "physics=held_suarez", "grid=held_suarez_t31_l8",
            "run.time_step=180", "run.total_time=4", "run.save_interval=1",
            "run.chunk_days=2", "run.start_time=2025-07-20",
            f"run.output_prefix={tmpdir}/chunk"])
        model = build_model(cfg)
        nodal = tuple(model.coords.horizontal.nodal_shape)
        if daily:
            times = jdt.to_datetime(np.arange(
                np.datetime64("2025-07-19"), np.datetime64("2025-08-30")).astype("datetime64[s]"))
        else:
            times = jdt.to_datetime(np.array(
                [np.datetime64(f"2025-{m:02d}-01") for m in range(1, 13)]).astype("datetime64[s]"))
        vals = np.arange(times.delta.days.shape[0], dtype=np.float32)[:, None, None] \
            * np.ones((1, *nodal), np.float32)
        emis = {"emis_biomass_burning_bc": mts(vals, times, align_mode=BY_DATE,
                                               persist="hold")}
        forcing = _ensure_parent_forcing(build_forcing(cfg, model.coords), model.coords)
        forcing = forcing.copy(anthropogenic_emissions=emis)
        seen = []
        orig_run, orig_resume = Model.run, Model.resume

        def spy(orig):
            def wrapper(self_, *a, **k):
                seen.append(k["forcing"].anthropogenic_emissions[
                    "emis_biomass_burning_bc"].values.shape[0])
                return orig(self_, *a, **k)
            return wrapper

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(Model, "run", spy(orig_run)))
            stack.enter_context(mock.patch.object(Model, "resume", spy(orig_resume)))
            run_chunked(cfg, chunk_days=2, output_prefix=f"{tmpdir}/chunk",
                        model=model, forcing=forcing)
        return seen, times.delta.days.shape[0]

    def test_daily_stream_is_windowed_per_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            seen, total = self._run(tmp, daily=True)
        # 2-day chunks: ceil(2 d / 1 d) + 2 = 4 daily samples, not the 42 of the stream.
        self.assertGreaterEqual(len(seen), 2)
        self.assertEqual(set(seen), {4})
        self.assertGreater(total, 4)

    def test_monthly_stream_goes_whole(self):
        with tempfile.TemporaryDirectory() as tmp:
            seen, total = self._run(tmp, daily=False)
        self.assertEqual(set(seen), {total})


if __name__ == "__main__":
    unittest.main()
