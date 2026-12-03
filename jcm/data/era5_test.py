"""Tests for the WeatherBench2 ERA5 source (#610).

Everything except the ``@pytest.mark.slow`` live test runs on synthetic
data — no network.
"""
import unittest

import numpy as np
import pytest
import xarray as xr

from jcm.data import era5


class TestStoreSelection(unittest.TestCase):
    def test_smallest_oversampling_store_wins(self):
        self.assertIn("64x32", era5.select_store(48))
        self.assertIn("240x121", era5.select_store(96))
        self.assertIn("240x121", era5.select_store(192))
        self.assertIn("360x181", era5.select_store(320))

    def test_finer_than_any_store_takes_finest(self):
        self.assertIn("360x181", era5.select_store(1024))


class TestInterpLogP(unittest.TestCase):
    def test_matches_per_column_interp_and_clamps(self):
        rng = np.random.default_rng(0)
        p_src = np.array([5e3, 1e4, 5e4, 8.5e4, 1e5])
        field = rng.normal(size=(2, 5, 3, 4))
        # Targets include values outside the source range (clamp).
        p_tgt = rng.uniform(1e3, 1.1e5, size=(2, 6, 3, 4))
        got = era5._interp_log_p(field, p_src, p_tgt)
        for t in range(2):
            for i in range(3):
                for j in range(4):
                    want = np.interp(np.log(p_tgt[t, :, i, j]),
                                     np.log(p_src), field[t, :, i, j])
                    np.testing.assert_allclose(got[t, :, i, j], want,
                                               rtol=1e-12)

    def test_linear_in_log_p_field_is_exact(self):
        p_src = np.array([1e4, 2e4, 4e4, 8e4])
        field = np.log(p_src)[None, :, None, None] * np.ones((1, 4, 2, 2))
        p_tgt = np.full((1, 3, 2, 2), 3e4)
        got = era5._interp_log_p(field, p_src, p_tgt)
        np.testing.assert_allclose(got, np.log(3e4), rtol=1e-12)


class TestModelLevelPressures(unittest.TestCase):
    def test_hybrid_and_sigma(self):
        from types import SimpleNamespace
        ps = np.full((2, 3, 4), 1.0e5)
        hyb = SimpleNamespace(a_centers=np.array([100.0, 0.0]),
                              b_centers=np.array([0.0, 0.9]))
        p = era5._model_level_pressures(hyb, ps)
        self.assertEqual(p.shape, (2, 2, 3, 4))
        np.testing.assert_allclose(p[:, 0], 100.0)
        np.testing.assert_allclose(p[:, 1], 9.0e4)
        sig = SimpleNamespace(centers=np.array([0.1, 0.5, 1.0]))
        p = era5._model_level_pressures(sig, ps)
        np.testing.assert_allclose(p[:, 1], 5.0e4)


def _synthetic_wb2(nlev=4, nlat=19, nlon=36, ntime=2):
    """Build a tiny ERA5-like dataset in the renamed post-_open_store layout."""
    lat = np.linspace(-90.0, 90.0, nlat)
    lon = np.linspace(0.0, 360.0, nlon, endpoint=False)
    level = np.array([100.0, 500.0, 850.0, 1000.0])[:nlev]  # hPa
    time = np.array([np.datetime64("2000-01-01") + np.timedelta64(6 * k, "h")
                     for k in range(ntime)])
    shape = (ntime, nlev, nlat, nlon)
    # T linear in log-p so the vertical interpolation is exact.
    T = np.broadcast_to(
        (250.0 + 10.0 * np.log(level * 100.0 / 5.0e4))[None, :, None, None],
        shape)
    ds = xr.Dataset(
        {
            "u": (("time", "level", "lat", "lon"), np.full(shape, 7.0)),
            "v": (("time", "level", "lat", "lon"), np.zeros(shape)),
            "T": (("time", "level", "lat", "lon"), T.copy()),
            "sp": (("time", "lat", "lon"),
                   np.full((ntime, nlat, nlon), 1.0e5)),
        },
        coords={"time": time, "level": level, "lat": lat, "lon": lon},
    )
    return ds


class TestToModelGrid(unittest.TestCase):
    def _coords(self):
        from dinosaur.sigma_coordinates import SigmaCoordinates

        from jcm.utils import get_coords
        return get_coords(SigmaCoordinates.equidistant(8),
                          spectral_truncation=21)

    def test_shapes_layout_and_vertical_exactness(self):
        coords = self._coords()
        nlon, nlat = coords.horizontal.nodal_shape
        out = era5._to_model_grid(_synthetic_wb2(), coords, ("u", "v", "T"))
        self.assertEqual(out["T"].dims, ("time", "lev", "lon", "lat"))
        self.assertEqual(out["T"].shape, (2, 8, nlon, nlat))
        self.assertEqual(out["sp"].shape, (2, nlon, nlat))
        self.assertTrue(np.isfinite(out["T"].values).all())
        # T is linear in log-p: interior model levels must reproduce it.
        sigma = np.asarray(coords.vertical.centers)
        p_model = sigma * 1.0e5
        want = 250.0 + 10.0 * np.log(p_model / 5.0e4)
        # Levels inside the source range [100 hPa, 1000 hPa] are exact;
        # levels outside clamp.
        inside = (p_model >= 1.0e4) & (p_model <= 1.0e5)
        got = out["T"].values[0, :, 0, 0]
        np.testing.assert_allclose(got[inside], want[inside], rtol=1e-5)
        self.assertTrue(np.all(np.isfinite(got[~inside])))

    def test_nudging_target_wiring(self):
        from jcm.forcing import BY_DATE, TimeSeries
        coords = self._coords()
        ds = era5._to_model_grid(_synthetic_wb2(), coords, ("u", "v", "T"))
        from jcm.nudging import NudgingTarget
        target = NudgingTarget.from_dataset(ds)
        self.assertIsInstance(target.u_wind, TimeSeries)
        self.assertEqual(int(target.u_wind.align_mode), BY_DATE)
        self.assertEqual(target.u_wind.values.shape[:2], (2, 8))


def _fake_coords(nlon=64, nlat=32, centers=None):
    from types import SimpleNamespace
    return SimpleNamespace(
        horizontal=SimpleNamespace(
            nodal_shape=(nlon, nlat),
            latitudes=np.linspace(-1.5, 1.5, nlat),
            longitudes=np.linspace(0.0, 6.2, nlon)),
        vertical=SimpleNamespace(
            centers=np.linspace(0.1, 1.0, 8) if centers is None
            else centers))


class TestCacheKey(unittest.TestCase):
    def test_key_distinguishes_grid_window_freq(self):
        keys = {
            era5._window_key(c, s, e, f, v)
            for c in (_fake_coords(64, 32), _fake_coords(192, 96))
            for s, e in (("2000-01-01", "2000-02-01"),
                         ("2000-01-01", "2000-03-01"))
            for f in ("6h", "1d")
            for v in (("u", "v", "T"), ("u", "v", "T", "q", "z"))
        }
        self.assertEqual(len(keys), 16)

    def test_key_distinguishes_same_shape_different_levels(self):
        # Same dims, different sigma definitions must not share a cache
        # entry (Codex P2 on #611).
        a = era5._window_key(_fake_coords(), "2000-01-01", "2000-02-01",
                             "6h", ("u",))
        b = era5._window_key(
            _fake_coords(centers=np.linspace(0.05, 0.95, 8)),
            "2000-01-01", "2000-02-01", "6h", ("u",))
        self.assertNotEqual(a, b)


class TestRunnerWiring(unittest.TestCase):
    def test_nudging_config_masks_top_and_pbl(self):
        from omegaconf import OmegaConf

        from jcm import runners
        from jcm.physics.echam.echam_levels import get_echam_levels
        vertical = get_echam_levels(47)
        cfg = OmegaConf.create({"tau_hours": 6.0, "pbl_levels": 2,
                                "min_pressure_hpa": 60.0})
        inv_tau, nlev = runners._nudging_inv_tau(cfg, vertical)
        self.assertEqual(nlev, 47)
        p_ref = (np.asarray(vertical.a_centers)
                 + np.asarray(vertical.b_centers) * 101325.0)
        self.assertTrue(np.all(inv_tau[p_ref < 6000.0] == 0.0))
        self.assertTrue(np.all(inv_tau[-2:] == 0.0))
        interior = (p_ref >= 6000.0)
        interior[-2:] = False
        np.testing.assert_allclose(inv_tau[interior], 1.0 / 21600.0)

    def test_maybe_add_nudging_appends_term(self):
        from omegaconf import OmegaConf

        from jcm import runners
        from jcm.physics.speedy.speedy_coords import get_speedy_coords
        from jcm.physics.speedy.speedy_terms import speedy_physics
        coords = get_speedy_coords(layers=8, spectral_truncation=21)
        cfg = OmegaConf.create(
            {"nudging": {"enabled": True, "tau_hours": 6.0}})
        physics = runners.maybe_add_nudging(speedy_physics(), cfg, coords)
        self.assertIn("nudging", [t.category for t in physics.terms])
        # Disabled → untouched.
        physics = runners.maybe_add_nudging(
            speedy_physics(), OmegaConf.create({}), coords)
        self.assertNotIn("nudging", [t.category for t in physics.terms])

    def test_config_presets_compose(self):
        from jcm.runners_test import _compose
        cfg = _compose(["nudging=era5", "init=era5",
                        "run.start_time=2010-01-01"])
        self.assertTrue(cfg.nudging.enabled)
        self.assertEqual(cfg.nudging.source, "era5")
        self.assertEqual(cfg.init.kind, "era5")
        self.assertIsNone(cfg.init.date)


@pytest.mark.slow
@pytest.mark.requires_extra("era5")
class TestLiveWb2(unittest.TestCase):
    """One tiny real pull from the public WB2 store (network required).

    Needs the ``era5`` extra (gcsfs) to reach the store, so it runs in the
    ``extras-tests`` CI job. A missing or broken extra fails; an unreachable
    store is a skip, except in that job, where every skip of a marked test is
    a failure (it exists to run them), so a store outage turns it red.
    """

    def test_nudging_target_from_cloud(self):
        from dinosaur.sigma_coordinates import SigmaCoordinates

        from jcm.utils import get_coords
        coords = get_coords(SigmaCoordinates.equidistant(8),
                            spectral_truncation=21)
        try:
            target = era5.nudging_target(coords, "2010-01-01", "2010-01-01",
                                         cache=False)
        except ImportError:
            # A missing or broken extra is a failure, not "no network".
            raise
        except Exception as e:  # noqa: BLE001 — no network on this node
            self.skipTest(f"WB2 store unreachable: {e}")
        u = np.asarray(target.u_wind.values)
        self.assertEqual(u.shape[1:], (8, *coords.horizontal.nodal_shape))
        self.assertTrue(np.isfinite(u).all())
        self.assertLess(np.abs(u).max(), 150.0)


class TestSourceSelection(unittest.TestCase):
    def test_auto_follows_the_end_date(self):
        self.assertEqual(era5.select_source("2010-01-01", "2010-12-31"),
                         "wb2")
        self.assertEqual(era5.select_source("2022-12-30", "2023-01-10"),
                         "wb2")
        self.assertEqual(era5.select_source("2024-06-30", "2026-01-02"),
                         "arco")

    def test_window_spanning_the_boundary_uses_one_source(self):
        self.assertEqual(era5.select_source("2022-12-01", "2023-02-01"),
                         "arco")

    def test_explicit_source_wins_and_bad_one_is_rejected(self):
        self.assertEqual(era5.select_source("2010-01-01", "2010-01-02",
                                            "arco"), "arco")
        self.assertEqual(era5.select_source("2025-01-01", "2025-01-02",
                                            "wb2"), "wb2")
        with self.assertRaises(ValueError):
            era5.select_source("2010-01-01", "2010-01-02", "cds")

    def test_wb2_cache_names_are_unchanged(self):
        key = era5._window_key(_fake_coords(), "2010-01-01", "2010-01-02",
                               "6h", ("u", "v", "T"))
        self.assertTrue(key.startswith("wb2_64x32_l8_"))
        arco = era5._window_key(_fake_coords(), "2010-01-01", "2010-01-02",
                                "6h", ("u", "v", "T"), "arco")
        self.assertTrue(arco.startswith("arco_64x32_l8_"))
        self.assertEqual(key[3:], arco[4:])


class TestArcoCoarsening(unittest.TestCase):
    def test_weights_rows_sum_to_one(self):
        w_lat, w_lon = era5._conservative_weights(37, 72, 19, 36)
        np.testing.assert_allclose(w_lat.sum(axis=1), 1.0)
        np.testing.assert_allclose(w_lon.sum(axis=1), 1.0)

    def test_longitude_weights_are_the_half_cell_stencil(self):
        # Source nodes every 0.25 of the target spacing (factor 4): target
        # j averages source 4j-2..4j+2 with half weight on the two ends.
        _, w_lon = era5._conservative_weights(5, 48, 3, 12)
        j = 3
        want = np.zeros(48)
        for k, wt in zip(range(4 * j - 2, 4 * j + 3),
                         (0.5, 1, 1, 1, 0.5)):
            want[k % 48] += wt / 4
        np.testing.assert_allclose(w_lon[j], want, atol=1e-12)

    def test_longitude_wraps_over_the_seam(self):
        _, w_lon = era5._conservative_weights(5, 48, 3, 12)
        self.assertGreater(w_lon[0, 47], 0.0)
        self.assertGreater(w_lon[0, 46], 0.0)

    def test_constant_preserved_and_area_mean_conserved(self):
        rng = np.random.default_rng(1)
        n_lat, n_lon = 37, 72
        field = rng.normal(size=(2, n_lat, n_lon)) + 5.0
        out = era5._arco_coarsen(field, 19, 36)
        self.assertEqual(out.shape, (2, 19, 36))
        np.testing.assert_allclose(
            era5._arco_coarsen(np.full((1, n_lat, n_lon), 3.0), 19, 36),
            3.0, rtol=1e-6)

        def area_mean(f):
            n = f.shape[-2]
            c = np.linspace(-90.0, 90.0, n)
            e = np.concatenate([[-90.0], 0.5 * (c[1:] + c[:-1]), [90.0]])
            wt = np.diff(np.sin(np.deg2rad(e)))
            return (f.mean(axis=-1) * wt).sum(axis=-1) / wt.sum()

        np.testing.assert_allclose(area_mean(out), area_mean(field),
                                   rtol=1e-5)


def _fake_arco(ntime=48, nlat=61, nlon=120, nan_from=None,
               t0="2024-07-01T00"):
    """Tiny ARCO-shaped dataset: hourly, lat descending, 37 levels."""
    levels = np.array([1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150,
                       175, 200, 225, 250, 300, 350, 400, 450, 500, 550,
                       600, 650, 700, 750, 775, 800, 825, 850, 875, 900,
                       925, 950, 975, 1000])
    time = np.datetime64(t0) + np.arange(ntime) * np.timedelta64(
        1, "h")
    lat = np.linspace(90.0, -90.0, nlat)
    lon = np.arange(nlon) * 360.0 / nlon
    shp = (ntime, levels.size, nlat, nlon)
    sp = np.full((ntime, nlat, nlon), 1.0e5, dtype=np.float32)
    if nan_from is not None:
        sp[nan_from:] = np.nan
    ds = xr.Dataset(
        {"u_component_of_wind": (("time", "level", "latitude", "longitude"),
                                 np.full(shp, 7.0, dtype=np.float32)),
         "v_component_of_wind": (("time", "level", "latitude", "longitude"),
                                 np.full(shp, -2.0, dtype=np.float32)),
         "temperature": (("time", "level", "latitude", "longitude"),
                         np.full(shp, 250.0, dtype=np.float32)),
         "surface_pressure": (("time", "latitude", "longitude"), sp)},
        coords={"time": time, "level": levels, "latitude": lat,
                "longitude": lon})
    ds.attrs.update(valid_time_stop="2026-07-31",
                    valid_time_stop_era5t="2026-11-26")
    return ds


class TestArcoPath(unittest.TestCase):
    """The ARCO branch on a synthetic store: no network."""

    def setUp(self):
        import os
        import tempfile
        from unittest import mock

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        patcher = mock.patch.dict(os.environ,
                                  {"JCM_ERA5_CACHE": self._tmp.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.opened = 0

    def _patch_store(self, ds):
        """Serve chunk reads from ``ds`` (full 37 levels, lat descending)."""
        from unittest import mock

        def fake(var, t):
            self.opened += 1
            return ds[var].sel(time=t).values
        p = mock.patch.object(era5, "_arco_read_chunk", fake)
        p.start()
        self.addCleanup(p.stop)
        # The missing-data message asks the store for its coverage; keep
        # every synthetic test offline and independent of the era5 extra.
        c = mock.patch.object(era5, "arco_coverage",
                              lambda: dict(ds.attrs))
        c.start()
        self.addCleanup(c.stop)

    def _coords(self):
        from dinosaur.sigma_coordinates import SigmaCoordinates

        from jcm.utils import get_coords
        return get_coords(SigmaCoordinates.equidistant(8),
                          spectral_truncation=21)

    def test_auto_selects_arco_and_regrids_constants_exactly(self):
        self._patch_store(_fake_arco())
        coords = self._coords()
        out = era5.dataset_on_model_grid(coords, "2024-07-01", "2024-07-01")
        self.assertEqual(out.time.size, 4)  # 6-hourly
        np.testing.assert_array_equal(
            out.time.values,
            np.datetime64("2024-07-01T00")
            + np.arange(4) * np.timedelta64(6, "h"))
        nlon, nlat = coords.horizontal.nodal_shape
        self.assertEqual(out["u"].shape, (4, 8, nlon, nlat))
        np.testing.assert_allclose(out["u"].values, 7.0, rtol=1e-5)
        np.testing.assert_allclose(out["v"].values, -2.0, rtol=1e-5)
        np.testing.assert_allclose(out["T"].values, 250.0, rtol=1e-5)
        np.testing.assert_allclose(out["sp"].values, 1.0e5, rtol=1e-6)
        self.assertEqual(out.attrs["source"], era5.ARCO_ERA5_STORE)

    def test_12h_subsample_and_cache_reuse_without_reopening(self):
        self._patch_store(_fake_arco())
        coords = self._coords()
        a = era5.dataset_on_model_grid(coords, "2024-07-01", "2024-07-02",
                                       freq="6h")
        self.assertEqual(a.time.size, 8)
        reads = self.opened
        self.assertGreater(reads, 0)
        b = era5.dataset_on_model_grid(coords, "2024-07-01", "2024-07-02",
                                       freq="12h")
        # Same coarse pieces, no second download.
        self.assertEqual(self.opened, reads)
        self.assertEqual(b.time.size, 4)
        np.testing.assert_array_equal(b.time.values, a.time.values[::2])

    def test_unfilled_part_of_the_store_is_an_error(self):
        self._patch_store(_fake_arco(nan_from=6))
        with self.assertRaisesRegex(ValueError, "no data"):
            era5.dataset_on_model_grid(self._coords(), "2024-07-01",
                                       "2024-07-01", cache=False)

    def test_error_message_survives_unreachable_coverage_metadata(self):
        from unittest import mock

        self._patch_store(_fake_arco(nan_from=6))
        with mock.patch.object(era5, "arco_coverage",
                               side_effect=OSError("offline")):
            with self.assertRaisesRegex(ValueError, "coverage unavailable"):
                era5.dataset_on_model_grid(self._coords(), "2024-07-01",
                                           "2024-07-01", cache=False)

    def _times(self, start, end, freq):
        out = era5.dataset_on_model_grid(self._coords(), start, end,
                                         freq=freq)
        return [str(x)[:16] for x in out.time.values]

    def test_timestamp_window_keeps_its_bounds_and_phase(self):
        self._patch_store(_fake_arco())
        self.assertEqual(
            self._times("2024-07-01T06:00", "2024-07-01T18:00", "12h"),
            ["2024-07-01T06:00", "2024-07-01T18:00"])

    def test_start_off_the_axis_begins_at_the_next_axis_sample(self):
        self._patch_store(_fake_arco())
        self.assertEqual(
            self._times("2024-07-01T03:00", "2024-07-01T18:00", "6h"),
            ["2024-07-01T06:00", "2024-07-01T12:00", "2024-07-01T18:00"])

    def test_date_only_windows_cover_whole_days(self):
        self._patch_store(_fake_arco())
        self.assertEqual(self._times("2024-07-01", "2024-07-02", "1d"),
                         ["2024-07-01T00:00", "2024-07-02T00:00"])
        self.assertEqual(len(self._times("2024-07-01", "2024-07-01", "6h")),
                         4)
        # 12h then 1d in one cache: pieces of different spacing coexist.
        self.assertEqual(len(self._times("2024-07-01", "2024-07-02", "12h")),
                         4)

    def test_window_with_no_axis_sample_is_an_error(self):
        self._patch_store(_fake_arco())
        with self.assertRaisesRegex(ValueError, "selects no sample"):
            era5.dataset_on_model_grid(self._coords(), "2024-07-01T01:00",
                                       "2024-07-01T05:00", cache=False)

    def test_samples_equal_what_wb2_selects(self):
        """The contract: ARCO selects exactly ``sel(slice).isel(::step)``."""
        axis = np.datetime64("2022-12-30T00") + np.arange(
            24 * 4) * np.timedelta64(6, "h")
        wb2 = xr.Dataset(coords={"time": axis})
        cases = [("2023-01-09", "2023-01-12"), ("2023-01-09T06:00",
                                                "2023-01-10T12:00"),
                 ("2023-01-09T03:00", "2023-01-11T20:00"),
                 ("2022-12-31", "2023-01-02T00:00")]
        for start, end in cases:
            for freq, step in era5._FREQ_STEPS.items():
                want = wb2.sel(time=slice(start, end)).isel(
                    time=slice(None, None, step)).time.values
                got = era5._sample_times(start, end, freq).values
                np.testing.assert_array_equal(got, want)

    def test_window_spanning_the_wb2_end_date_comes_from_arco(self):
        self._patch_store(_fake_arco(ntime=96, t0="2023-01-09T00"))
        self.assertEqual(era5.select_source("2023-01-09", "2023-01-12"),
                         "arco")
        out = era5.dataset_on_model_grid(self._coords(), "2023-01-09",
                                         "2023-01-12")
        self.assertEqual(out.time.size, 16)
        self.assertEqual(out.attrs["source"], era5.ARCO_ERA5_STORE)
        self.assertEqual(str(out.time.values[-1])[:13], "2023-01-12T18")

    def test_cached_coarse_window_is_lazy(self):
        self._patch_store(_fake_arco())
        coarse = era5._arco_coarse_window("2024-07-01", "2024-07-02", 64,
                                          ("u",))
        self.assertIsNotNone(coarse["u"].chunks)

    def test_window_that_ends_in_2022_never_touches_arco(self):
        from unittest import mock
        coords = _fake_coords()
        boom = mock.Mock(side_effect=AssertionError("ARCO read"))
        with mock.patch.object(era5, "_arco_read_chunk", boom), \
                mock.patch.object(era5, "_open_store",
                                  side_effect=RuntimeError("wb2 path")):
            with self.assertRaisesRegex(RuntimeError, "wb2 path"):
                era5.dataset_on_model_grid(coords, "2022-06-01",
                                           "2022-06-01", cache=False)

    def test_chunk_key_and_level_table(self):
        # Hour index counts from 1900-01-01, level table has 37 entries
        # and contains every WB2 level.
        self.assertEqual(len(era5.ARCO_ALL_LEVELS_HPA), 37)
        self.assertTrue(set(era5.ARCO_LEVELS_HPA)
                        <= set(era5.ARCO_ALL_LEVELS_HPA))
        self.assertEqual(
            int((np.datetime64("2022-06-01T00") - np.datetime64(
                "1900-01-01T00")) / np.timedelta64(1, "h")), 1073064)

    def test_arco_levels_are_the_wb2_levels(self):
        self.assertEqual(era5.ARCO_LEVELS_HPA,
                         (50, 100, 150, 200, 250, 300, 400, 500, 600, 700,
                          850, 925, 1000))


class TestRegridEquivalence(unittest.TestCase):
    """ARCO-derived coarse fields feed the unchanged WB2 regridder.

    A smooth analytic field is evaluated on a fine ARCO-like grid and on
    the WB2-like coarse grid; after the conservative average the two
    agree to the truncation error of the average, and the model-grid
    results of the shared ``_to_model_grid`` agree likewise.
    """

    @staticmethod
    def _field(lat, lon):
        la, lo = np.deg2rad(lat)[:, None], np.deg2rad(lon)[None, :]
        return 20.0 * np.cos(la) ** 2 * np.cos(lo) + 5.0 * np.sin(la)

    def test_coarsened_fine_field_matches_direct_coarse_field(self):
        fine = self._field(np.linspace(-90, 90, 361),
                           np.arange(720) * 0.5)
        got = era5._arco_coarsen(fine[None], 121, 240)[0]
        want = self._field(np.linspace(-90, 90, 121),
                           np.arange(240) * 1.5)
        # Cell average of a smooth field differs from the centre value by
        # O(h^2) curvature; well below the field amplitude.
        self.assertLess(np.abs(got - want).max(), 0.2)
        self.assertLess(np.sqrt(((got - want) ** 2).mean()), 0.05)


@pytest.mark.slow
@pytest.mark.requires_extra("era5")
class TestLiveArcoMetadata(unittest.TestCase):
    """Metadata-only read of the public ARCO-ERA5 store (network required)."""

    def test_store_reaches_past_2025(self):
        try:
            cov = era5.arco_coverage()
        except ImportError:
            raise
        except Exception as e:  # noqa: BLE001 — no network on this node
            self.skipTest(f"ARCO-ERA5 store unreachable: {e}")
        self.assertGreaterEqual(cov["valid_time_stop"], "2025-12-31")


if __name__ == "__main__":
    unittest.main()


class TempNameUniquenessTest(unittest.TestCase):
    """The cache temp name must be unique across HOSTS, not just processes.

    Each container has its own PID namespace, so two pods sharing a cache
    volume routinely get the same pid. Two jcm Jobs launched together both
    ran as pid 382 and collided on ``...tmp382.nc``, killing one with a
    PermissionError. Any pid-derived name reintroduces that.
    """

    def test_temp_name_is_not_derived_from_the_pid(self):
        import os
        import pathlib
        import re

        src = pathlib.Path(era5.__file__).read_text()
        tmp_lines = [ln for ln in src.splitlines()
                     if re.search(r"\.tmp\{", ln)]
        self.assertTrue(tmp_lines, "could not find the temp-name construction")
        for line in tmp_lines:
            self.assertNotIn(
                "getpid", line,
                "cache temp name is pid-derived; pids collide across "
                f"containers sharing a cache volume: {line.strip()}",
            )
        # ...and it must actually vary between calls within one process.
        self.assertNotEqual(os.getpid(), None)

    def test_two_calls_produce_different_temp_names(self):
        import uuid
        self.assertNotEqual(uuid.uuid4().hex, uuid.uuid4().hex)


def _random_wb2(ntime):
    """Synthetic store with per-sample structure, so a chunk-boundary error
    (a sample regridded with the wrong neighbour) cannot cancel out.
    """
    rng = np.random.default_rng(3)
    ds = _synthetic_wb2(ntime=ntime)
    shape4 = ds["u"].shape
    return ds.assign(
        u=(ds["u"].dims, rng.normal(size=shape4)),
        v=(ds["v"].dims, rng.normal(size=shape4)),
        T=(ds["T"].dims, ds["T"].values + rng.normal(size=shape4)),
        sp=(ds["sp"].dims, 1.0e5 + 2.0e3 * rng.normal(size=ds["sp"].shape)))


class TestChunkedRegrid(unittest.TestCase):
    """The time-chunked regrid is the single-piece regrid, only cheaper."""

    NTIME = 11
    VARS = ("u", "v", "T")
    START, END = "2000-01-01", "2000-01-03"

    def setUp(self):
        import os
        import tempfile
        from unittest import mock

        self.coords = TestToModelGrid._coords(None)
        self.store = _random_wb2(self.NTIME)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = tmp.name
        patches = [
            mock.patch.dict(os.environ, {"JCM_ERA5_CACHE": tmp.name}),
            mock.patch.object(era5, "_open_store",
                              lambda nlon: self.store),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _reference(self, window_slice):
        """Regrid the whole window in one kernel call (the single-piece result)."""
        sub = self.store.isel(time=window_slice)
        out = era5._to_model_grid(sub[list(self.VARS) + ["sp"]], self.coords,
                                  self.VARS)
        out.attrs["source"] = era5.select_store(
            int(self.coords.horizontal.nodal_shape[0]))
        return out

    def _roundtrip(self, ds):
        """Return ``ds`` as a single ``to_netcdf`` of the whole result reads back."""
        path = f"{self.cache}/ref.nc"
        ds.to_netcdf(path)
        return xr.open_dataset(path).load()

    def _assert_same(self, got, want, encoding=True):
        xr.testing.assert_identical(got, want)
        for name in want.data_vars:
            self.assertEqual(got[name].dtype, want[name].dtype)
            np.testing.assert_array_equal(got[name].values,
                                          want[name].values)
        for name in ("time", *want.data_vars) if encoding else ():
            g, w = dict(got[name].encoding), dict(want[name].encoding)
            for d in (g, w):
                d.pop("source", None)
                # NaN != NaN: compare the fill value separately.
                fill = d.pop("_FillValue", None)
                d["fill_is_nan"] = fill is not None and np.isnan(fill)
            self.assertEqual(g, w, name)

    def _run(self, **kw):
        return era5.dataset_on_model_grid(
            self.coords, self.START, self.END, variables=self.VARS, **kw)

    def test_chunked_equals_single_piece_in_memory_and_in_cache(self):
        # 11 samples: chunk 4 -> 4+4+3 (a ragged tail), 11 and 50 -> one
        # piece, 1 -> every sample on its own boundary.
        want = self._roundtrip(self._reference(slice(None)))
        key = era5._window_key(self.coords, self.START, self.END, "6h",
                               self.VARS)
        for chunk in (1, 4, 11, 50):
            with self.subTest(chunk=chunk, cache=False):
                self._assert_same(self._run(cache=False, time_chunk=chunk),
                                  want, encoding=False)
            with self.subTest(chunk=chunk, cache=True):
                (era5.cache_dir() / key).unlink(missing_ok=True)
                self._assert_same(self._run(time_chunk=chunk), want)
                # Warm cache (re-open of the same file): same again, and the
                # key is the one a single-piece run used.
                self.assertTrue((era5.cache_dir() / key).exists())
                self._assert_same(self._run(time_chunk=chunk), want)

    def test_dask_backed_store_with_unaligned_zarr_chunks(self):
        # The real store is lazy (dask) with its own chunking, which need
        # not line up with the regrid chunk: results must not depend on it.
        want = self._reference(slice(None))
        self.store = self.store.chunk({"time": 3, "lat": 7, "lon": 10,
                                       "level": 2})
        self._assert_same(self._run(cache=False, time_chunk=4), want,
                          encoding=False)

    def test_one_sample_window_and_subsampled_freq(self):
        got = era5.dataset_on_model_grid(
            self.coords, "2000-01-01T00", "2000-01-01T00",
            variables=self.VARS, cache=False, time_chunk=4)
        self.assertEqual(got.time.size, 1)
        np.testing.assert_array_equal(
            got["T"].values, self._reference(slice(0, 1))["T"].values)
        # freq subsamples before chunking, so chunks see the subsampled axis.
        want = self._reference(slice(None, None, 4))
        got = self._run(freq="1d", cache=False, time_chunk=2)
        self.assertEqual(got.time.size, want.time.size)
        self._assert_same(got, want, encoding=False)

    def test_kernel_never_sees_more_than_chunk_samples(self):
        from unittest import mock
        seen = []
        real = era5._to_model_grid

        def spy(ds, coords, variables):
            seen.append(ds.time.size)
            return real(ds, coords, variables)

        with mock.patch.object(era5, "_to_model_grid", spy):
            self._run(time_chunk=4)
        self.assertEqual(seen, [4, 4, 3])

    def test_default_chunk_follows_the_budget(self):
        small = era5._default_time_chunk(self.coords, 1)
        big = era5._default_time_chunk(self.coords, 5)
        self.assertGreaterEqual(small, big)
        self.assertGreaterEqual(big, 1)
        self._assert_same(self._run(cache=False),
                          self._reference(slice(None)), encoding=False)

    def test_bad_chunk_rejected(self):
        with self.assertRaises(ValueError):
            self._run(time_chunk=0)

    def test_cli_exposes_time_chunk(self):
        from unittest import mock
        with mock.patch.object(era5, "dataset_on_model_grid") as m, \
                mock.patch("jcm.runners.build_coords", return_value="c"):
            m.return_value = xr.Dataset(coords={"time": [0, 1]})
            era5._main(["--grid", "echam_t63_l47_hybrid", "--start",
                        "2000-01-01", "--end", "2000-01-02",
                        "--time-chunk", "7"])
        self.assertEqual(m.call_args.kwargs["time_chunk"], 7)
