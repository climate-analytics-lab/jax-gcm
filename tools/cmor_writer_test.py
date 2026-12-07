"""Unit tests for ``tools/cmor_writer.py``."""

from __future__ import annotations

import pathlib
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
import pytest
import xarray as xr

import jcm.constants as c
from tools import cmor_writer


def _make_synthetic_jcm_dataset(
    times: np.ndarray,
    bounds: np.ndarray,
    *,
    descending_lat: bool = False,
    averaged: bool = True,
) -> xr.Dataset:
    """Create a realistic JCM output Dataset in JCM's native ``(..., lon, lat)`` order.

    ``averaged`` marks the time-dependent variables ``cell_methods: time:
    mean``, as JCM does on averaged output; instantaneous output has the same
    ``time_bounds`` and no marker.
    """
    x, _ = np.polynomial.legendre.leggauss(8)
    lat = np.degrees(np.arcsin(x))
    if descending_lat:
        lat = lat[::-1]
    lon = np.arange(16, dtype=float) * (360.0 / 16.0)
    nt, nlev, nlon, nlat = len(times), 4, len(lon), len(lat)

    # Surface-first pressure levels: 1000, 850, 500, 200 hPa in Pa.
    p_1d = np.array([100000.0, 85000.0, 50000.0, 20000.0], dtype=np.float32)
    p_full = np.broadcast_to(p_1d[None, :, None, None], (nt, nlev, nlon, nlat)).copy()
    dp_1d = np.array([15000.0, 25000.0, 35000.0, 25000.0], dtype=np.float32)
    dp = np.broadcast_to(dp_1d[None, :, None, None], (nt, nlev, nlon, nlat)).copy()

    t_3d = np.broadcast_to(
        np.array([290.0, 280.0, 255.0, 220.0], dtype=np.float32)[None, :, None, None],
        (nt, nlev, nlon, nlat),
    ).copy()
    q_3d = np.full((nt, nlev, nlon, nlat), 0.005, dtype=np.float32)
    rh_3d = np.full((nt, nlev, nlon, nlat), 0.65, dtype=np.float32)
    u_3d = np.full((nt, nlev, nlon, nlat), 10.0, dtype=np.float32)
    v_3d = np.full((nt, nlev, nlon, nlat), -2.0, dtype=np.float32)
    z_3d = np.broadcast_to(
        np.array([100.0, 1500.0, 5500.0, 12000.0], dtype=np.float32)[None, :, None, None],
        (nt, nlev, nlon, nlat),
    ).copy()

    # Land mask: northern half is land (1.0), southern half is ocean (0.0).
    land_2d = np.where(lat[None, :] > 0.0, 1.0, 0.0).astype(np.float32)
    land_frac = np.broadcast_to(land_2d[None, :, :], (nt, nlon, nlat)).copy()

    ds = xr.Dataset(
        data_vars={
            "temperature": (("time", "level", "lon", "lat"), t_3d),
            "specific_humidity": (("time", "level", "lon", "lat"), q_3d),
            "relative_humidity": (("time", "level", "lon", "lat"), rh_3d),
            "u_wind": (("time", "level", "lon", "lat"), u_3d),
            "v_wind": (("time", "level", "lon", "lat"), v_3d),
            "height_full": (("time", "level", "lon", "lat"), z_3d),
            "pressure_full": (("time", "level", "lon", "lat"), p_full),
            "pressure_thickness": (("time", "level", "lon", "lat"), dp),
            "surface_pressure": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 101325.0, dtype=np.float32)),
            "surface.temperature_2m": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 288.0, dtype=np.float32)),
            "surface.surface_temperature": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 289.0, dtype=np.float32)),
            "surface.humidity_2m": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 0.01, dtype=np.float32)),
            "surface.evaporation": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 3e-5, dtype=np.float32)),
            "surface.latent_heat_flux": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 80.0, dtype=np.float32)),
            "surface.sensible_heat_flux_dry": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 20.0, dtype=np.float32)),
            "clouds.precip_rain": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 2e-5, dtype=np.float32)),
            "clouds.precip_snow": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 0.5e-5, dtype=np.float32)),
            "convection.precip_conv": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 1e-5, dtype=np.float32)),
            "clouds.total_cloud_cover": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 0.62, dtype=np.float32)),
            "radiation.toa_sw_down": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 340.0, dtype=np.float32)),
            "radiation.toa_sw_up": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 100.0, dtype=np.float32)),
            "radiation.toa_sw_up_clear": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 55.0, dtype=np.float32)),
            "radiation.toa_lw_up": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 240.0, dtype=np.float32)),
            "radiation.toa_lw_up_clear": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 265.0, dtype=np.float32)),
            "radiation.surface_sw_down": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 190.0, dtype=np.float32)),
            "radiation.surface_sw_up": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 25.0, dtype=np.float32)),
            "radiation.surface_lw_down": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 340.0, dtype=np.float32)),
            "radiation.surface_lw_up": (("time", "lon", "lat"), np.full((nt, nlon, nlat), 395.0, dtype=np.float32)),
            "surface_exchange.tile_fraction.2": (
                ("time", "lon", "lat"),
                land_frac,
                {"surface_type": "land", "units": "1"},
            ),
            "time_bounds": (("time", "bounds"), bounds),
        },
        coords={
            "time": ("time", times, {"bounds": "time_bounds"}),
            "level": np.arange(nlev),
            "lon": lon,
            "lat": lat,
        },
    )
    if averaged:
        for name, var in ds.data_vars.items():
            if name != "time_bounds" and "time" in var.dims:
                var.attrs["cell_methods"] = "time: mean"
    return ds


def _monthly_dataset(*months: str, **kwargs) -> xr.Dataset:
    """Synthetic monthly-mean Dataset with one step per ``YYYY-MM`` in ``months``."""
    starts = np.array(months or ("1979-01",), dtype="datetime64[M]")
    bounds = np.stack([starts, starts + np.timedelta64(1, "M")], axis=-1).astype("datetime64[ns]")
    times = bounds[:, 0] + np.timedelta64(15, "D")
    return _make_synthetic_jcm_dataset(times, bounds, **kwargs)


def _stepped_dataset(start: str, n_steps: int, hours: int, **kwargs) -> xr.Dataset:
    """Synthetic Dataset of ``n_steps`` consecutive ``hours``-long intervals."""
    step = np.timedelta64(hours, "h")
    times = (np.datetime64(start, "h") + step * np.arange(n_steps)).astype("datetime64[ns]")
    return _make_synthetic_jcm_dataset(
        times, np.stack([times, times + step], axis=-1), **kwargs)


class _CmorTestCase(unittest.TestCase):
    """Convert into a per-test temporary directory and read the results back."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)
        self.outdir = self.tmp / "out"

    def convert(self, ds: xr.Dataset, **kwargs) -> dict[str, str]:
        """Run ``convert_dataset`` into ``self.outdir``; return ``{cmor: filename}``."""
        kwargs = {"model": "JCM", "experiment": "amip", "outdir": self.outdir, **kwargs}
        self.written, self.missing = cmor_writer.convert_dataset(ds, **kwargs)
        return self.written

    def read(self, cmor: str) -> xr.Dataset:
        """Load the file written for ``cmor`` by the last :meth:`convert`."""
        with xr.open_dataset(self.outdir / self.written[cmor]) as out:
            return out.load()


class MonthlyConversionTest(_CmorTestCase):
    """CMOR naming, CF metadata, pressure interpolation, and derived fields."""

    def setUp(self):
        super().setUp()
        self.convert(
            _monthly_dataset("1979-01", "1979-02", descending_lat=True),
            model="JCM-ECHAM-1M",
            member="r1i1p1f1",
            table="Amon",
            plevs_hpa=(850.0, 500.0, 200.0),
        )

    def test_filenames_follow_cmor_convention(self):
        for var in ("tas", "pr", "prw", "ta", "hur", "zg"):
            self.assertEqual(
                self.written[var],
                f"{var}_Amon_JCM-ECHAM-1M_amip_r1i1p1f1_gn_197901-197902.nc",
            )
        for var in ("sftlf", "areacella"):
            self.assertEqual(self.written[var], f"{var}_fx_JCM-ECHAM-1M_amip_r1i1p1f1_gn.nc")
        for fname in self.written.values():
            self.assertTrue((self.outdir / fname).is_file(), fname)

    def test_2d_variable_layout_and_cf_metadata(self):
        pr_ds = self.read("pr")
        self.assertEqual(pr_ds["pr"].dims, ("time", "lat", "lon"))
        self.assertEqual(pr_ds["pr"].attrs["units"], "kg m-2 s-1")
        self.assertEqual(pr_ds["pr"].attrs["standard_name"], "precipitation_flux")
        self.assertEqual(pr_ds["pr"].attrs["cell_methods"], "area: time: mean")
        self.assertEqual(pr_ds.attrs["variable_id"], "pr")
        self.assertEqual(pr_ds.attrs["realm"], "atmos")
        self.assertEqual(pr_ds["lat"].attrs["standard_name"], "latitude")
        self.assertEqual(pr_ds["lon"].attrs["standard_name"], "longitude")
        self.assertEqual(pr_ds["time"].attrs["standard_name"], "time")
        self.assertEqual(pr_ds["time"].attrs["bounds"], "time_bounds")
        self.assertIn("time_bounds", pr_ds.data_vars)
        # The input latitude is north-to-south; CMOR output is south-to-north.
        self.assertTrue(np.all(np.diff(pr_ds["lat"].values) > 0))

    def test_pr_sums_rain_snow_and_convective_precipitation(self):
        np.testing.assert_allclose(self.read("pr")["pr"].values, 3.5e-5, rtol=1e-5)

    def test_flux_positive_direction(self):
        self.assertEqual(self.read("rlut")["rlut"].attrs["positive"], "up")
        self.assertEqual(self.read("rsdt")["rsdt"].attrs["positive"], "down")

    def test_clt_is_scaled_to_percent(self):
        clt = self.read("clt")["clt"]
        self.assertEqual(clt.attrs["units"], "%")
        np.testing.assert_allclose(clt.values, 62.0, rtol=1e-5)

    def test_prw_is_column_integral_of_specific_humidity(self):
        # prw = sum(q * dp) / g, using the live jcm.constants.grav.
        np.testing.assert_allclose(
            self.read("prw")["prw"].values, 0.005 * 100000.0 / c.grav, rtol=1e-4
        )

    def test_3d_variables_are_interpolated_to_cf_pressure_levels(self):
        ta_ds = self.read("ta")
        self.assertEqual(ta_ds["ta"].dims, ("time", "plev", "lat", "lon"))
        self.assertEqual(ta_ds["plev"].attrs["standard_name"], "air_pressure")
        self.assertEqual(ta_ds["plev"].attrs["units"], "Pa")
        np.testing.assert_allclose(ta_ds["plev"].values, [85000.0, 50000.0, 20000.0])
        zg = self.read("zg")["zg"]
        for i, (want_ta, want_zg) in enumerate([(280.0, 1500.0), (255.0, 5500.0), (220.0, 12000.0)]):
            np.testing.assert_allclose(ta_ds["ta"].isel(plev=i).values, want_ta, rtol=1e-5)
            np.testing.assert_allclose(zg.isel(plev=i).values, want_zg, rtol=1e-5)

    def test_hur_is_scaled_to_percent(self):
        hur = self.read("hur")["hur"]
        self.assertEqual(hur.attrs["units"], "%")
        np.testing.assert_allclose(hur.values, 65.0, rtol=1e-5)

    def test_fx_land_fraction(self):
        sftlf = self.read("sftlf")["sftlf"]
        self.assertEqual(sftlf.dims, ("lat", "lon"))
        self.assertEqual(sftlf.attrs["units"], "%")
        self.assertEqual(sftlf.attrs["standard_name"], "land_area_fraction")
        self.assertEqual(sftlf.attrs["cell_methods"], "area: mean")
        # Ascending lat: southern half 0%, northern half 100%.
        np.testing.assert_allclose(sftlf.isel(lat=0).values, 0.0)
        np.testing.assert_allclose(sftlf.isel(lat=-1).values, 100.0)

    def test_fx_cell_area_tiles_the_sphere(self):
        area = self.read("areacella")["areacella"]
        self.assertEqual(area.dims, ("lat", "lon"))
        self.assertEqual(area.attrs["units"], "m2")
        self.assertEqual(area.attrs["standard_name"], "cell_area")
        self.assertEqual(area.attrs["cell_methods"], "area: sum")
        np.testing.assert_allclose(float(area.sum()), 4.0 * np.pi * c.rearth**2, rtol=1e-6)


class CadenceTest(_CmorTestCase):
    """Cadence validation and sub-daily -> daily resampling."""

    def setUp(self):
        super().setUp()
        # 8 x 6-hourly steps spanning 2 days with a diurnal cycle in tas.
        self.ds = _stepped_dataset("1979-01-01", 8, hours=6)
        diurnal = np.array([280.0, 286.0, 294.0, 288.0, 282.0, 288.0, 296.0, 290.0], dtype=np.float32)
        self.ds["surface.temperature_2m"].values[:] = diurnal[:, None, None]

    def test_subdaily_input_is_rejected_for_amon(self):
        with self.assertRaisesRegex(ValueError, "Expected monthly"):
            self.convert(self.ds, table="Amon")

    def test_subdaily_input_is_rejected_without_resampling(self):
        with self.assertRaisesRegex(ValueError, "not calendar days"):
            self.convert(self.ds, table="day", resample_daily=False)

    def test_monthly_input_is_rejected_for_day(self):
        with self.assertRaisesRegex(ValueError, "Expected daily or sub-daily"):
            self.convert(_monthly_dataset(), table="day")

    def test_subdaily_input_is_resampled_to_daily_mean_max_and_min(self):
        written = self.convert(
            self.ds, table="day", variables=["tas", "tasmax", "tasmin"], fx_vars=()
        )
        self.assertEqual(
            written,
            {v: f"{v}_day_JCM_amip_r1i1p1f1_gn_19790101-19790102.nc"
             for v in ("tas", "tasmax", "tasmin")},
        )
        expected = {
            "tas": ("area: time: mean", [287.0, 289.0]),
            "tasmax": ("area: mean time: maximum", [294.0, 296.0]),
            "tasmin": ("area: mean time: minimum", [280.0, 282.0]),
        }
        for var, (cell_methods, daily_values) in expected.items():
            da = self.read(var)[var]
            self.assertEqual(da.sizes["time"], 2)
            self.assertEqual(da.attrs["cell_methods"], cell_methods)
            for day, want in enumerate(daily_values):
                np.testing.assert_allclose(da.isel(time=day).values, want, rtol=1e-5)


class DailyAggregationTest(_CmorTestCase):
    """Sub-daily intervals are apportioned to calendar days by the time spent in each."""

    @staticmethod
    def _intervals(edges_hours, values, start="1979-01-01") -> xr.Dataset:
        """Consecutive intervals with the given edges [h from ``start``] and tas values."""
        t0 = np.datetime64(start, "h")
        edges = (t0 + np.asarray(edges_hours) * np.timedelta64(1, "h")).astype("datetime64[ns]")
        bounds = np.stack([edges[:-1], edges[1:]], axis=-1)
        ds = _make_synthetic_jcm_dataset(bounds[:, 0], bounds)
        ds["surface.temperature_2m"].values[:] = np.asarray(values, dtype=np.float32)[:, None, None]
        return ds

    def _daily(self, ds, variables=("tas", "tasmax", "tasmin")):
        self.convert(ds, table="day", variables=list(variables), fx_vars=())
        return {v: self.read(v)[v] for v in variables}

    def test_unequal_intervals_are_weighted_by_duration(self):
        # 6 h at 280 K then 18 h at 304 K: the day's mean is 298 K, not 292 K
        out = self._daily(self._intervals([0, 6, 24, 30, 48], [280.0, 304.0, 280.0, 304.0]))
        np.testing.assert_allclose(out["tas"].values, 298.0, rtol=1e-6)
        np.testing.assert_allclose(out["tasmax"].values, 304.0, rtol=1e-6)
        np.testing.assert_allclose(out["tasmin"].values, 280.0, rtol=1e-6)
        self.assertEqual(out["tas"].sizes["time"], 2)

    def test_an_interval_crossing_midnight_is_shared_between_the_two_days(self):
        a, b, c_, d = 280.0, 290.0, 300.0, 310.0
        out = self._daily(self._intervals([0, 18, 36, 54, 72], [a, b, c_, d]))
        want_mean = [(18 * a + 6 * b) / 24, (12 * b + 12 * c_) / 24, (6 * c_ + 18 * d) / 24]
        for day in range(3):
            np.testing.assert_allclose(out["tas"].isel(time=day).values, want_mean[day], rtol=1e-6)
        # an interval that touches a day counts towards that day's extremes
        np.testing.assert_allclose(out["tasmax"].mean(("lat", "lon")).values, [b, c_, d], rtol=1e-6)
        np.testing.assert_allclose(out["tasmin"].mean(("lat", "lon")).values, [a, b, c_], rtol=1e-6)

    def test_days_only_partly_covered_are_left_out(self):
        # 12:00 on the 1st to 00:00 on the 3rd: only the 2nd is a whole day
        ds = self._intervals([12, 18, 24, 30, 36, 42, 48], [1.0, 2.0, 280.0, 284.0, 288.0, 292.0])
        written = self.convert(ds, table="day", variables=["tas"], fx_vars=())
        self.assertEqual(written["tas"], "tas_day_JCM_amip_r1i1p1f1_gn_19790102-19790102.nc")
        out = self.read("tas")
        self.assertEqual(out.sizes["time"], 1)
        np.testing.assert_allclose(out["tas"].values, 286.0, rtol=1e-6)
        np.testing.assert_array_equal(
            out["time_bounds"].values[0],
            np.array(["1979-01-02", "1979-01-03"], dtype="datetime64[ns]"),
        )

    def test_input_without_a_complete_day_is_refused(self):
        ds = self._intervals([6, 12, 18], [280.0, 290.0])
        with self.assertRaisesRegex(ValueError, "no complete calendar day"):
            self.convert(ds, table="day", variables=["tas"], fx_vars=())

    def test_missing_samples_are_skipped_in_the_weighted_mean(self):
        ds = self._intervals([0, 6, 12, 18, 24], [280.0, 290.0, 300.0, 310.0])
        ds["surface.temperature_2m"].values[1] = np.nan
        out = self._daily(ds, variables=("tas",))
        np.testing.assert_allclose(out["tas"].values, (280.0 + 300.0 + 310.0) / 3, rtol=1e-6)

    def test_instantaneous_samples_count_equally_on_the_day_of_their_stamp(self):
        ds = self._intervals([0, 6, 12, 18, 24], [280.0, 290.0, 300.0, 310.0])
        ds = ds.drop_vars("time_bounds")
        del ds["time"].attrs["bounds"]
        out = self._daily(ds)
        np.testing.assert_allclose(out["tas"].values, 295.0, rtol=1e-6)
        np.testing.assert_allclose(out["tasmax"].values, 310.0, rtol=1e-6)
        np.testing.assert_allclose(out["tasmin"].values, 280.0, rtol=1e-6)

    @staticmethod
    def _snapshots(stamp_hours, values, start="1979-01-01", hours=6) -> xr.Dataset:
        """JCM instantaneous output: each sample stamped at the end of its save interval.

        The file has the same positive-width ``time_bounds`` as averaged
        output (the interval that ended at the sample) and no ``time: mean``.
        """
        t0 = np.datetime64(start, "h")
        stamps = (t0 + np.asarray(stamp_hours) * np.timedelta64(1, "h")).astype("datetime64[ns]")
        bounds = np.stack([stamps - np.timedelta64(hours, "h"), stamps], axis=-1)
        ds = _make_synthetic_jcm_dataset(stamps, bounds, averaged=False)
        ds["surface.temperature_2m"].values[:] = np.asarray(values, dtype=np.float32)[:, None, None]
        return ds

    def test_snapshots_with_bounds_are_grouped_by_stamp_not_by_interval(self):
        # 6-hourly samples at 06:00 on the 1st ... 00:00 on the 4th
        values = [1.0, 2.0, 3.0,                    # the 1st: 06, 12, 18
                  280.0, 284.0, 288.0, 292.0,       # the 2nd: 00, 06, 12, 18
                  300.0, 281.0, 282.0, 283.0,       # the 3rd: 00, 06, 12, 18
                  500.0]                            # the 4th: 00
        ds = self._snapshots(range(6, 78, 6), values)
        self.assertFalse(cmor_writer._is_interval_mean(ds))
        written = self.convert(ds, table="day", variables=["tas", "tasmax", "tasmin"], fx_vars=())
        # the 1st lacks its opening midnight and the 4th has only that sample
        self.assertEqual(written["tas"], "tas_day_JCM_amip_r1i1p1f1_gn_19790102-19790103.nc")
        out = {v: self.read(v)[v].mean(("lat", "lon")).values for v in written}
        # the sample at 00:00 on the 3rd (300) is the 3rd's, not the 2nd's
        np.testing.assert_allclose(out["tas"], [286.0, 286.5], rtol=1e-6)
        np.testing.assert_allclose(out["tasmax"], [292.0, 300.0], rtol=1e-6)
        np.testing.assert_allclose(out["tasmin"], [280.0, 281.0], rtol=1e-6)
        # the same file marked as interval means puts each value in the
        # interval before its stamp, which is a different daily mean
        for var in ds.data_vars.values():
            if "time" in var.dims and var.name != "time_bounds":
                var.attrs["cell_methods"] = "time: mean"
        self.assertTrue(cmor_writer._is_interval_mean(ds))
        self.convert(ds, table="day", variables=["tas"], fx_vars=())
        as_means = self.read("tas")["tas"].mean(("lat", "lon")).values
        np.testing.assert_allclose(
            as_means,
            [(1 + 2 + 3 + 280) / 4, (284 + 288 + 292 + 300) / 4, (281 + 282 + 283 + 500) / 4],
            rtol=1e-6)

    def test_a_lone_sample_is_not_a_daily_mean(self):
        # the midnight sample a year filter leaves from a 6-hourly snapshot run
        ds = self._snapshots(range(6, 54, 6), 280.0 + np.arange(8))
        with self.assertRaisesRegex(ValueError, "no complete calendar day"):
            self.convert(ds.isel(time=[3]), table="day", variables=["tas"], fx_vars=())

    def test_a_sampling_step_that_does_not_divide_the_day_loses_no_inner_day(self):
        # 9-hourly samples put two or three stamps in a day; the last, at
        # 03:00 on the 8th, is alone in its day
        ds = self._snapshots(range(9, 180, 9), 280.0 + np.arange(19), hours=9)
        self.convert(ds, table="day", variables=["tas"], fx_vars=())
        out = self.read("tas")
        np.testing.assert_array_equal(
            out["time_bounds"].values[:, 0],
            np.arange("1979-01-01", "1979-01-08", dtype="datetime64[D]").astype("datetime64[ns]"),
        )
        # the 3rd holds the stamps at 54 h and 63 h: the sixth and seventh samples
        np.testing.assert_allclose(
            out["tas"].sel(time="1979-01-03").mean().values, 280.0 + 5.5, rtol=1e-6)

    def test_day_long_intervals_off_midnight_are_apportioned_to_calendar_days(self):
        # a run started at noon with a one-day save interval, cut at the month edge
        ds = self._intervals([12, 36, 60, 72, 96], [280.0, 290.0, 300.0, 310.0], start="1979-01-29")
        written = self.convert(ds, table="day", variables=["tas"], fx_vars=())
        self.assertEqual(written["tas"], "tas_day_JCM_amip_r1i1p1f1_gn_19790130-19790201.nc")
        out = self.read("tas")
        np.testing.assert_allclose(
            out["tas"].mean(("lat", "lon")).values, [285.0, 295.0, 310.0], rtol=1e-6)
        np.testing.assert_array_equal(
            out["time_bounds"].values,
            np.array([["1979-01-30", "1979-01-31"], ["1979-01-31", "1979-02-01"],
                      ["1979-02-01", "1979-02-02"]], dtype="datetime64[ns]"))
        with self.assertRaisesRegex(ValueError, "not calendar days"):
            self.convert(ds, table="day", variables=["tas"], fx_vars=(), resample_daily=False)

    def test_calendar_day_means_are_written_as_they_are(self):
        ds = _stepped_dataset("1979-01-01", 3, hours=24)
        with mock.patch.object(cmor_writer, "_resample_to_daily") as resample:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                self.convert(ds, table="day", variables=["tas"], fx_vars=())
        resample.assert_not_called()

    def test_means_over_intervals_that_are_not_months_warn_for_amon(self):
        starts = np.datetime64("1979-01-01") + 30 * np.arange(3)
        bounds = np.stack([starts, starts + 30], axis=-1).astype("datetime64[ns]")
        ds = _make_synthetic_jcm_dataset(bounds[:, 0] + np.timedelta64(15, "D"), bounds)
        with self.assertWarnsRegex(UserWarning, "not calendar months"):
            self.convert(ds, table="Amon", variables=["tas"], fx_vars=())
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.convert(_monthly_dataset("1979-12", "1980-01", "1980-02"),
                         table="Amon", variables=["tas"], fx_vars=())

    def test_one_marked_variable_makes_a_file_averaged(self):
        ds = self._intervals([0, 6, 12], [280.0, 290.0])
        ds["time_coverage"] = ("time", np.ones(ds.sizes["time"]))  # bookkeeping, unmarked
        self.assertTrue(cmor_writer._is_interval_mean(ds))
        for var in ds.data_vars.values():
            var.attrs.pop("cell_methods", None)
        self.assertFalse(cmor_writer._is_interval_mean(ds))

    def test_a_long_run_is_aggregated_in_blocks_of_days(self):
        # 18 h intervals over 150 days: most cross a midnight, and the run
        # spans more than two blocks of days
        n = 200
        rng = np.random.default_rng(0)
        values = 250.0 + 50.0 * rng.random(n)
        ds = self._intervals(18 * np.arange(n + 1), values)
        self.assertGreater(n * 18 // 24, 2 * cmor_writer._DAY_BLOCK)
        out = self._daily(ds)
        # reference: the dense day-by-interval overlap, in hours
        edges = 18.0 * np.arange(n + 1)
        lo = 24.0 * np.arange(n * 18 // 24)[:, None]
        overlap = np.clip(np.minimum(edges[None, 1:], lo + 24.0)
                          - np.maximum(edges[None, :-1], lo), 0.0, None)
        np.testing.assert_allclose(
            out["tas"].mean(("lat", "lon")).values, overlap @ values / 24.0, rtol=1e-6)
        touched = np.where(overlap > 0.0, values[None, :], np.nan)
        np.testing.assert_allclose(
            out["tasmax"].mean(("lat", "lon")).values, np.nanmax(touched, axis=1), rtol=1e-6)
        np.testing.assert_allclose(
            out["tasmin"].mean(("lat", "lon")).values, np.nanmin(touched, axis=1), rtol=1e-6)
        # the block size does not change the result
        with mock.patch.object(cmor_writer, "_DAY_BLOCK", 3):
            small = self._daily(ds)
        for var in out:
            np.testing.assert_array_equal(small[var].values, out[var].values)

    def test_chunked_input_gives_the_same_daily_fields(self):
        pytest.importorskip("dask")
        n = 40
        values = 250.0 + 50.0 * np.random.default_rng(1).random(n)
        ds = self._intervals(18 * np.arange(n + 1), values)
        ds["surface.temperature_2m"].values[3, 0, 0] = np.nan
        ds["specific_humidity"].values[:] *= (values / 250.0).astype(np.float32)[:, None, None, None]
        variables = ("tas", "tasmax", "tasmin", "prw")
        eager = self._daily(ds, variables)
        with mock.patch.object(cmor_writer, "_DAY_BLOCK", 4):
            lazy = self._daily(ds.chunk({"time": 7}), variables)
        for var in eager:
            np.testing.assert_array_equal(lazy[var].values, eager[var].values)

    def test_contributions_grow_with_the_run_not_with_its_square(self):
        n = 4000  # 18 h intervals: 3000 days
        t0 = np.datetime64("1979-01-01", "h")
        edges = (t0 + 18 * np.arange(n + 1) * np.timedelta64(1, "h")).astype("datetime64[ns]")
        _, sample, day, weight, full = cmor_writer._interval_contributions(
            np.stack([edges[:-1], edges[1:]], axis=-1))
        # every interval touches one or two days
        self.assertLessEqual(sample.size, 2 * n)
        self.assertEqual(sample.size, day.size)
        np.testing.assert_allclose(np.bincount(sample, weights=weight), 18 * 3600.0)
        np.testing.assert_allclose(np.bincount(day, weights=weight), 86400.0)
        self.assertEqual(full, 86399.0)

    def test_samples_at_the_table_cadence_are_written_with_a_warning(self):
        for table, ds in (("Amon", _monthly_dataset(averaged=False)),
                          ("day", _stepped_dataset("1979-01-01", 2, hours=24, averaged=False))):
            with self.assertWarnsRegex(UserWarning, "instantaneous samples"):
                self.convert(ds, table=table, variables=["tas"], fx_vars=())
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.convert(_monthly_dataset(), table="Amon", variables=["tas"], fx_vars=())

    def test_cftime_intervals(self):
        import cftime

        ds = self._intervals([0, 6, 24, 30, 48], [280.0, 304.0, 282.0, 306.0])
        stamps = ds["time_bounds"].values
        bounds = np.empty(stamps.shape, dtype=object)
        for idx, stamp in np.ndenumerate(stamps):
            year, month, day, hour = (int(x) for x in str(stamp)[:13].replace("T", "-").split("-"))
            bounds[idx] = cftime.DatetimeNoLeap(year, month, day, hour)
        ds = ds.drop_vars("time_bounds").assign_coords(time=("time", bounds[:, 0], {"bounds": "time_bounds"}))
        ds["time_bounds"] = (("time", "bounds"), bounds)
        out = self._daily(ds, variables=("tas",))
        np.testing.assert_allclose(out["tas"].mean(("lat", "lon")).values, [298.0, 300.0], rtol=1e-6)

    @staticmethod
    def _to_noleap(ds: xr.Dataset) -> xr.Dataset:
        """``ds`` with its time stamps and bounds as ``cftime.DatetimeNoLeap``."""
        import cftime

        def convert(values):
            out = np.empty(values.shape, dtype=object)
            for idx, stamp in np.ndenumerate(values):
                year, month, day, hour = (
                    int(x) for x in str(stamp)[:13].replace("T", "-").split("-"))
                out[idx] = cftime.DatetimeNoLeap(year, month, day, hour)
            return out

        bounds = convert(ds["time_bounds"].values)
        stamps = convert(ds["time"].values)
        ds = ds.drop_vars("time_bounds").assign_coords(
            time=("time", stamps, {"bounds": "time_bounds"}))
        ds["time_bounds"] = (("time", "bounds"), bounds)
        return ds

    def _year_crossing_means(self) -> xr.Dataset:
        """6 h means from 23:00 on 29 December 1978, stamped mid-interval.

        Every fourth interval crosses a midnight; the one from 23:00 on the
        31st to 05:00 on 1 January is stamped in 1979.
        """
        values = 280.0 + np.arange(17)
        ds = self._intervals(-1 + 6 * np.arange(18), values, start="1978-12-30")
        return ds.assign_coords(time=("time", (
            ds["time"].values + np.timedelta64(3, "h")), dict(ds["time"].attrs)))

    def test_the_year_filter_keeps_the_days_at_the_edge_of_the_year_whole(self):
        ds = self._year_crossing_means()
        # hours of each interval in a day: 5 of the one that opens it, three
        # whole intervals, and 1 of the one that closes it
        def day_mean(first):  # index of the interval that opens the day
            v = 280.0 + np.arange(first, first + 5)
            return (5 * v[0] + 6 * v[1:4].sum() + v[4]) / 24.0
        for to_calendar in (lambda x: x, self._to_noleap):
            for kwargs, name, expected in (
                ({"end_year": 1978}, "19781230-19781231", [day_mean(0), day_mean(4)]),
                ({"start_year": 1979}, "19790101-19790102", [day_mean(8), day_mean(12)]),
                ({}, "19781230-19790102", [day_mean(k) for k in (0, 4, 8, 12)]),
            ):
                written = self.convert(
                    to_calendar(ds), table="day", variables=["tas"], fx_vars=(), **kwargs)
                self.assertEqual(written["tas"], f"tas_day_JCM_amip_r1i1p1f1_gn_{name}.nc")
                np.testing.assert_allclose(
                    self.read("tas")["tas"].mean(("lat", "lon")).values, expected, rtol=1e-6)

    def test_days_outside_the_requested_years_are_not_reported_as_left_out(self):
        import contextlib
        import io

        # 23:00 on 29 December to 23:00 on 1 January: the 29th and the 1st
        # are partly covered, and only the 29th is in 1978
        ds = self._intervals(-1 + 6 * np.arange(13), 280.0 + np.arange(12), start="1978-12-30")
        ds = ds.assign_coords(time=("time", (
            ds["time"].values + np.timedelta64(3, "h")), dict(ds["time"].attrs)))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            written = self.convert(
                ds, table="day", variables=["tas"], fx_vars=(), start_year=1978, end_year=1978)
        self.assertEqual(written["tas"], "tas_day_JCM_amip_r1i1p1f1_gn_19781230-19781231.nc")
        self.assertIn("1 calendar day(s) partly covered", err.getvalue())
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.convert(ds, table="day", variables=["tas"], fx_vars=())
        self.assertIn("2 calendar day(s) partly covered", err.getvalue())

    def test_a_year_with_no_complete_day_is_refused_by_name(self):
        # 1979 is reached only by the five hours after the last midnight
        ds = self._year_crossing_means().isel(time=slice(0, 9))
        with self.assertRaisesRegex(ValueError, r"no complete calendar day of the years \[1979, None\]"):
            self.convert(ds, table="day", variables=["tas"], fx_vars=(), start_year=1979)

    def test_a_mean_that_ends_as_the_year_begins_does_not_reach_into_it(self):
        # 6 h means that stop at 00:00 on 1 January 1979
        ds = self._intervals(6 * np.arange(9), 280.0 + np.arange(8), start="1978-12-30")
        ds = ds.assign_coords(time=("time", (
            ds["time"].values + np.timedelta64(3, "h")), dict(ds["time"].attrs)))
        for to_calendar in (lambda x: x, self._to_noleap):
            with self.assertRaisesRegex(ValueError, "left zero timesteps"):
                self.convert(to_calendar(ds), table="day", variables=["tas"], fx_vars=(),
                             start_year=1979)
        with self.assertRaisesRegex(ValueError, r"year filter \[1979, 1978\] is empty"):
            self.convert(ds, table="day", variables=["tas"], fx_vars=(),
                         start_year=1979, end_year=1978)

    def test_only_the_requested_variables_are_formed_at_the_input_cadence(self):
        ds = self._intervals([0, 12, 24], [280.0, 290.0])
        with mock.patch.object(cmor_writer, "extract_prw") as prw, \
                mock.patch.object(cmor_writer, "extract_tas", wraps=cmor_writer.extract_tas) as tas:
            daily = cmor_writer._resample_to_daily(ds, form=())
            prw.assert_not_called()
            tas.assert_not_called()
            self.assertFalse({"tasmax", "tasmin", "prw"} & set(daily.data_vars))
            daily = cmor_writer._resample_to_daily(ds, form=("tasmin",))
            self.assertIn("tasmin", daily.data_vars)
            self.assertNotIn("tasmax", daily.data_vars)
            prw.assert_not_called()
            self.convert(ds, table="day", variables=["tas", "rlut"], fx_vars=())
            prw.assert_not_called()

    def test_day_long_means_from_noon_keep_the_last_day_of_the_year(self):
        # noon to noon: the mean that closes 31 December is stamped at midnight on 1 January
        ds = self._intervals(12 + 24 * np.arange(5), [280.0, 290.0, 300.0, 310.0], start="1978-12-28")
        ds = ds.assign_coords(time=("time", (
            ds["time"].values + np.timedelta64(12, "h")), dict(ds["time"].attrs)))
        written = self.convert(ds, table="day", variables=["tas"], fx_vars=(), end_year=1978)
        self.assertEqual(written["tas"], "tas_day_JCM_amip_r1i1p1f1_gn_19781229-19781231.nc")
        np.testing.assert_allclose(
            self.read("tas")["tas"].mean(("lat", "lon")).values, [285.0, 295.0, 305.0], rtol=1e-6)

    def test_snapshots_are_filtered_by_the_year_of_their_stamp(self):
        # 6-hourly samples from 06:00 on 30 December to 00:00 on 2 January
        ds = self._snapshots(range(6, 78, 6), 280.0 + np.arange(12), start="1978-12-30")
        written = self.convert(ds, table="day", variables=["tas"], fx_vars=(), end_year=1978)
        # the 31st: 00, 06, 12, 18; the midnight sample of 1 January opens 1979
        self.assertEqual(written["tas"], "tas_day_JCM_amip_r1i1p1f1_gn_19781231-19781231.nc")
        np.testing.assert_allclose(self.read("tas")["tas"].values, 280.0 + 4.5, rtol=1e-6)
        written = self.convert(ds, table="day", variables=["tas"], fx_vars=(), start_year=1979)
        self.assertEqual(written["tas"], "tas_day_JCM_amip_r1i1p1f1_gn_19790101-19790101.nc")
        np.testing.assert_allclose(self.read("tas")["tas"].values, 280.0 + 8.5, rtol=1e-6)

    def test_column_water_vapour_is_integrated_before_it_is_averaged(self):
        # two 12 h means: dry and thin layers, then moist and thick ones
        ds = self._intervals([0, 12, 24], [280.0, 290.0])
        for k, (q, thickness) in enumerate(((0.001, 0.5), (0.009, 1.5))):
            ds["specific_humidity"].values[k] = q
            ds["pressure_thickness"].values[k] *= thickness
        column = 100000.0 / c.grav
        out = self._daily(ds, variables=("prw",))
        # the mean of the two column integrals, not the integral of the mean
        # humidity over the mean thickness (0.005 * column)
        np.testing.assert_allclose(
            out["prw"].values, 0.5 * (0.001 * 0.5 + 0.009 * 1.5) * column, rtol=1e-5)
        self.assertEqual(out["prw"].attrs["units"], "kg m-2")
        # a saved column integral is averaged as it is
        ds["aerocom_prw"] = ds["surface.temperature_2m"].copy(
            data=np.broadcast_to(np.array([10.0, 30.0], dtype=np.float32)[:, None, None],
                                 ds["surface.temperature_2m"].shape))
        np.testing.assert_allclose(
            self._daily(ds, variables=("prw",))["prw"].values, 20.0, rtol=1e-6)


class SourceFallbackTest(_CmorTestCase):
    """Fallback sources, unit handling, and pre-interpolated inputs."""

    def test_speedy_precipitation_and_land_tile_found_by_metadata(self):
        times = np.array(["1979-01-16"], dtype="datetime64[ns]")
        bounds = np.array([["1979-01-01", "1979-02-01"]], dtype="datetime64[ns]")
        lat = np.linspace(-60.0, 60.0, 5)
        lon = np.linspace(0.0, 300.0, 6)
        land = np.where(lat[None, :] >= 0.0, 1.0, 0.0).astype(np.float32)

        def tile(fraction, surface_type):
            return (
                ("time", "lon", "lat"),
                np.broadcast_to(fraction[None, :, :], (1, 6, 5)).copy(),
                {"surface_type": surface_type, "units": "1"},
            )

        mean = {"cell_methods": "time: mean"}
        ds = xr.Dataset(
            data_vars={
                "condensation.precls": (
                    ("time", "lon", "lat"), np.full((1, 6, 5), 0.02, dtype=np.float32), mean),
                "convection.precnv": (
                    ("time", "lon", "lat"), np.full((1, 6, 5), 0.01, dtype=np.float32), mean),
                "surface_exchange.tile_fraction.0": tile(1.0 - land, "sea"),
                "surface_exchange.tile_fraction.1": tile(land, "land"),
                "time_bounds": (("time", "bounds"), bounds),
            },
            coords={"time": ("time", times, {"bounds": "time_bounds"}), "lon": lon, "lat": lat},
        )
        written = self.convert(ds, model="JCM-SPEEDY", table="Amon")
        self.assertEqual(written["pr"], "pr_Amon_JCM-SPEEDY_amip_r1i1p1f1_gn_197901-197901.nc")
        self.assertEqual(written["sftlf"], "sftlf_fx_JCM-SPEEDY_amip_r1i1p1f1_gn.nc")
        # SPEEDY precipitation is g m-2 s-1; the land tile is index 1, not ECHAM's 2.
        np.testing.assert_allclose(self.read("pr")["pr"].values, 3e-5, rtol=1e-5)
        sftlf = self.read("sftlf")["sftlf"]
        np.testing.assert_allclose(sftlf.isel(lat=0).values, 0.0)
        np.testing.assert_allclose(sftlf.isel(lat=-1).values, 100.0)

    def test_tas_falls_back_to_lowest_model_level_with_a_warning(self):
        ds = _monthly_dataset().drop_vars("surface.temperature_2m")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.convert(ds, variables=["tas"])
        self.assertTrue(any("lowest-model-level" in str(w.message) for w in caught))
        np.testing.assert_allclose(self.read("tas")["tas"].values, 290.0, rtol=1e-5)

    def test_sources_already_in_percent_are_not_rescaled(self):
        ds = _monthly_dataset()
        for name in ("clouds.total_cloud_cover", "relative_humidity"):
            ds[name] = ds[name] * 100.0
            ds[name].attrs["units"] = "%"
        self.convert(ds, variables=["clt", "hur"], plevs_hpa=(850.0, 500.0))
        np.testing.assert_allclose(self.read("clt")["clt"].values, 62.0, rtol=1e-5)
        np.testing.assert_allclose(self.read("hur")["hur"].values, 65.0, rtol=1e-5)

    def test_zg_falls_back_to_geopotential_over_gravity(self):
        ds = _monthly_dataset()
        ds["geopotential"] = ds["height_full"] * c.grav
        self.convert(ds.drop_vars("height_full"), variables=["zg"], plevs_hpa=(850.0, 500.0))
        zg = self.read("zg")["zg"]
        np.testing.assert_allclose(zg.isel(plev=0).values, 1500.0, rtol=1e-5)
        np.testing.assert_allclose(zg.isel(plev=1).values, 5500.0, rtol=1e-5)

    def test_preinterpolated_hpa_levels_become_pa_and_are_subset(self):
        pre_ds = xr.Dataset(
            data_vars={"temperature": (("time", "plev", "lat", "lon"), np.full((1, 3, 2, 2), 260.0, dtype=np.float32))},
            coords={
                "time": np.array(["1979-01-16"], dtype="datetime64[ns]"),
                "plev": ("plev", [850.0, 500.0, 200.0], {"units": "hPa"}),
                "lat": [-10.0, 10.0],
                "lon": [0.0, 180.0],
            },
        )
        self.convert(pre_ds, variables=["ta"], plevs_hpa=(850.0, 200.0))
        ta_pre = self.read("ta")
        self.assertEqual(ta_pre["plev"].attrs["units"], "Pa")
        np.testing.assert_allclose(ta_pre["plev"].values, [85000.0, 20000.0])

    def test_unavailable_variables_are_reported_and_warned_about(self):
        with self.assertWarnsRegex(UserWarning, "not available in input.*psl"):
            written = self.convert(_monthly_dataset(), variables=["tas", "psl"])
        self.assertEqual(list(written), ["tas"])
        self.assertEqual(self.missing, ["psl"])


class ConvertOptionsTest(_CmorTestCase):
    """Variable/fx selection, year slicing, dry runs, and argument validation."""

    def test_dry_run_reports_filenames_without_touching_the_filesystem(self):
        ds = _monthly_dataset("1978-12", "1979-01", "1980-01")
        written = self.convert(
            ds, variables=["tas"], start_year=1979, end_year=1979, dry_run=True
        )
        self.assertFalse(self.outdir.exists())
        # The year filter kept only 1979-01.
        self.assertEqual(written, {"tas": "tas_Amon_JCM_amip_r1i1p1f1_gn_197901-197901.nc"})

    def test_fixed_fields_follow_variables_unless_fx_vars_is_given(self):
        ds = _monthly_dataset()
        self.assertEqual(set(self.convert(ds, variables=["tas"], dry_run=True)), {"tas"})
        self.assertEqual(
            set(self.convert(ds, variables=["tas", "sftlf"], dry_run=True)), {"tas", "sftlf"}
        )
        self.assertEqual(
            set(self.convert(ds, variables=["tas"], fx_vars=["areacella"], dry_run=True)),
            {"tas", "areacella"},
        )
        self.assertFalse(
            cmor_writer.FX_VARS & set(self.convert(ds, fx_vars=(), dry_run=True))
        )

    def test_bad_tokens_and_unknown_variables_are_rejected(self):
        ds = _monthly_dataset()
        for bad in ({"model": "bad_name"}, {"member": "mem1"}, {"variables": ["not_a_var"]},
                    {"table": "6hr"}):
            with self.subTest(bad), self.assertRaises(ValueError):
                self.convert(ds, **bad)

    @staticmethod
    def _with_field(ds, name, value):
        like = ds["clouds.total_cloud_cover"]
        ds[name] = (like.dims, np.full(like.shape, value, dtype=np.float32))
        return ds

    def _aerocom_value(self, ds, cmor):
        from tools import aerocom_cmor

        ac_dir = self.tmp / f"ac-{cmor}"
        written, _ = aerocom_cmor.convert(ds, "JCM", "CTRL", "1979", "monthly", ac_dir)
        with xr.open_dataset(ac_dir / next(f for f in written if f"_{cmor}_" in f)) as out:
            return out[cmor].load()

    def test_clt_is_the_cloud_scheme_cover_whether_or_not_the_aerocom_term_ran(self):
        ds = self._with_field(_monthly_dataset(), "radiation.total_cloud_cover", 0.72)
        self.convert(ds, table="Amon", variables=["clt"])
        np.testing.assert_allclose(self.read("clt")["clt"].values, 62.0, rtol=1e-5)
        np.testing.assert_allclose(self._aerocom_value(ds, "clt").values, 0.62, rtol=1e-5)
        # the term's thresholded cover changes the AeroCom converter's clt only
        ds = self._with_field(ds, "aerocom_clt", 0.5)
        self.convert(ds, table="Amon", variables=["clt"])
        np.testing.assert_allclose(self.read("clt")["clt"].values, 62.0, rtol=1e-5)
        np.testing.assert_allclose(self._aerocom_value(ds, "clt").values, 0.5, rtol=1e-5)
        # without the cloud scheme's cover both fall back to the radiation's
        ds = ds.drop_vars(["clouds.total_cloud_cover", "aerocom_clt"])
        self.convert(ds, table="Amon", variables=["clt"])
        np.testing.assert_allclose(self.read("clt")["clt"].values, 72.0, rtol=1e-5)
        np.testing.assert_allclose(self._aerocom_value(ds, "clt").values, 0.72, rtol=1e-5)

    def test_near_surface_fields_are_the_host_schemes_whether_or_not_the_term_ran(self):
        ds = _monthly_dataset()
        host = {"tas": ("surface.temperature_2m", 288.0),
                "uas": ("vertical_diffusion.wind_10m_u", 3.0),
                "vas": ("vertical_diffusion.wind_10m_v", -2.0)}
        for src, value in host.values():
            ds = self._with_field(ds, src, value)
        self.convert(ds, table="Amon", variables=list(host))
        for cmor, (_, value) in host.items():
            np.testing.assert_allclose(self.read(cmor)[cmor].values, value, rtol=1e-5)
            np.testing.assert_allclose(self._aerocom_value(ds, cmor).values, value, rtol=1e-5)
        # the term's own diagnoses change the AeroCom converter's fields only
        term = {"tas": 287.5, "uas": 2.5, "vas": -1.5}
        for cmor, value in term.items():
            ds = self._with_field(ds, f"aerocom_{cmor}", value)
        self.convert(ds, table="Amon", variables=list(host))
        for cmor, (_, value) in host.items():
            np.testing.assert_allclose(self.read(cmor)[cmor].values, value, rtol=1e-5)
            np.testing.assert_allclose(
                self._aerocom_value(ds, cmor).values, term[cmor], rtol=1e-5)

    def test_the_term_alone_does_not_supply_the_near_surface_fields(self):
        ds = _monthly_dataset().drop_vars("surface.temperature_2m")
        for cmor, value in {"tas": 287.5, "uas": 2.5, "vas": -1.5}.items():
            ds = self._with_field(ds, f"aerocom_{cmor}", value)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.convert(ds, table="Amon", variables=["tas", "uas", "vas"])
        # tas is the lowest-level temperature, not the term's 287.5
        self.assertTrue(any("lowest-model-level" in str(w.message) for w in caught))
        np.testing.assert_allclose(self.read("tas")["tas"].values, 290.0, rtol=1e-5)
        self.assertEqual(sorted(self.missing), ["uas", "vas"])

    def test_cltmodis_is_its_own_variable_corrected_for_night(self):
        ds = self._with_field(_monthly_dataset(), "cltmodis", 0.3)
        ds = self._with_field(ds, "cosp_sunlit", 0.5)
        ds["cosp_sunlit"].values[:, 0, :] = 0.0  # a longitude the sun never reached
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.convert(ds, table="Amon", variables=["clt", "cltmodis"])
        # the simulator leaves the model's own cover alone
        np.testing.assert_allclose(self.read("clt")["clt"].values, 62.0, rtol=1e-5)
        out = self.read("cltmodis")["cltmodis"]
        self.assertEqual(out.attrs["units"], "%")
        self.assertEqual(out.attrs["standard_name"], "cloud_area_fraction")
        modis = out.transpose("time", "lon", "lat")
        np.testing.assert_allclose(modis.values[:, 1:, :], 60.0, rtol=1e-5)
        self.assertTrue(np.isnan(modis.values[:, 0, :]).all())
        # the AeroCom converter writes the same two fields under the same names
        aerocom = self._aerocom_value(ds, "cltmodis").transpose("time", "lon", "lat")
        np.testing.assert_allclose(aerocom.values[:, 1:, :], 60.0, rtol=1e-5)
        np.testing.assert_allclose(self._aerocom_value(ds, "clt").values, 0.62, rtol=1e-5)

    def test_cltmodis_without_its_sunlit_companion_is_not_written(self):
        ds = self._with_field(_monthly_dataset(), "cltmodis", 0.3)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.convert(ds, table="Amon", variables=["clt", "cltmodis"])
        self.assertIn("cosp_sunlit", " ".join(str(w.message) for w in caught))
        self.assertEqual(self.missing, ["cltmodis"])
        np.testing.assert_allclose(self.read("clt")["clt"].values, 62.0, rtol=1e-5)

    def test_a_run_without_the_simulator_reports_cltmodis_as_unavailable(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.convert(_monthly_dataset(), table="Amon")
        self.assertIn("cltmodis", self.missing)
        self.assertIn("clt", self.written)

    def test_aerocom_name_table_takes_the_shared_names_from_the_shared_sources(self):
        """Every AeroCom row for a shared name is a row of the shared table, best last.

        ``tas``, ``uas``, ``vas`` and ``clt`` have one row more: the AeroCom
        diagnostics term's field, last and so preferred, which is not a shared
        source.
        """
        from jcm import cmor_converter
        from tools import aerocom_cmor

        own = {name: [f"aerocom_{name}"] for name in ("tas", "uas", "vas", "clt")}
        for cmor in aerocom_cmor._SHARED_VERT:
            rows = [src for src, row in aerocom_cmor.NAME_MAP.items() if row[0] == cmor]
            expected = list(reversed(cmor_converter.SOURCES[cmor])) + own.get(cmor, [])
            self.assertEqual(rows, expected, cmor)
        for name, (src,) in own.items():
            self.assertNotIn(src, cmor_converter.SOURCES[name])


class CliTest(_CmorTestCase):
    """Input discovery and the command line."""

    def setUp(self):
        super().setUp()
        # Two monthly files and one 2-day daily chunk file.
        self.run_dir = self.tmp / "jcm-run"
        self.run_dir.mkdir()
        self.monthly = self.run_dir / "jcm_monthly_1979-01.nc"
        self.daily = self.run_dir / "jcm_day2.nc"
        _monthly_dataset("1979-01").to_netcdf(self.monthly)
        _monthly_dataset("1979-02").to_netcdf(self.run_dir / "jcm_monthly_1979-02.nc")
        _stepped_dataset("1979-01-01", 2, hours=24).to_netcdf(self.daily)

    def run_cli(self, *argv) -> None:
        self.assertEqual(
            cmor_writer.main([
                *map(str, argv), "--model", "JCM-ECHAM-1M", "--experiment", "amip",
                "--out", str(self.outdir),
            ]),
            0,
        )

    def test_run_directory_writes_monthly_daily_and_fx_into_out(self):
        self.run_cli(self.run_dir, "--member", "r2i1p1f1",
                     "--plevs", "850,500", "--daily-plevs", "850,200")
        for fname in (
            "pr_Amon_JCM-ECHAM-1M_amip_r2i1p1f1_gn_197901-197902.nc",
            "pr_day_JCM-ECHAM-1M_amip_r2i1p1f1_gn_19790101-19790102.nc",
            "ua_day_JCM-ECHAM-1M_amip_r2i1p1f1_gn_19790101-19790102.nc",
            "sftlf_fx_JCM-ECHAM-1M_amip_r2i1p1f1_gn.nc",
        ):
            self.assertTrue((self.outdir / fname).is_file(), fname)
        # nothing is nested under the experiment or the member
        self.assertEqual([p for p in self.outdir.iterdir() if p.is_dir()], [])

    def test_variables_selects_the_files_and_emits_no_fx(self):
        self.run_cli(self.monthly, "--variables", "ts,rsdt,rsut,rlut")
        self.assertEqual(
            sorted(p.name for p in self.outdir.iterdir()),
            [f"{v}_Amon_JCM-ECHAM-1M_amip_r1i1p1f1_gn_197901-197901.nc"
             for v in ("rlut", "rsdt", "rsut", "ts")],
        )

    def test_the_experiment_has_no_default(self):
        with self.assertRaises(SystemExit):
            cmor_writer.main([str(self.monthly), "--model", "JCM", "--out", str(self.outdir)])

    def test_default_tables_are_the_cmor_coordinates_and_every_variable(self):
        # the daily table carries the extremes, the monthly one cannot
        self.assertEqual(
            set(cmor_writer.DEFAULT_DAILY_VARS) - set(cmor_writer.DEFAULT_MONTHLY_VARS),
            {"tasmax", "tasmin"},
        )
        self.assertEqual(len(cmor_writer.PLEV19_HPA), 19)
        self.assertEqual(len(cmor_writer.PLEV8_HPA), 8)
        self.assertLessEqual(set(cmor_writer.PLEV8_HPA), set(cmor_writer.PLEV19_HPA))
        self.run_cli(self.daily, "--freq", "day", "--no-fx")
        with xr.open_dataset(
            self.outdir / "ua_day_JCM-ECHAM-1M_amip_r1i1p1f1_gn_19790101-19790102.nc"
        ) as out:
            np.testing.assert_allclose(
                np.sort(out["plev"].values)[::-1], np.array(cmor_writer.PLEV8_HPA) * 100.0
            )

    def test_explicit_monthly_and_daily_files_partition_by_name(self):
        grouped = cmor_writer.discover_inputs([self.monthly, self.daily], freq="both")
        self.assertEqual(grouped, {"Amon": [self.monthly], "day": [self.daily]})

    def test_freq_both_fails_when_one_frequency_is_missing(self):
        with self.assertRaises(FileNotFoundError):
            cmor_writer.discover_inputs([self.monthly], freq="both")

    def test_multiple_run_prefixes_require_prefix(self):
        other = self.run_dir / "other_monthly_1979-01.nc"
        _monthly_dataset("1979-01").to_netcdf(other)
        with self.assertRaisesRegex(ValueError, "Multiple JCM run prefixes"):
            cmor_writer.discover_inputs([self.run_dir])
        self.assertEqual(cmor_writer.discover_inputs([self.run_dir], prefix="other"), {"Amon": [other]})


if __name__ == "__main__":
    unittest.main()
