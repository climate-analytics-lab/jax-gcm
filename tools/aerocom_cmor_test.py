"""Tests for the time-mean safety fix (jax-gcm#1079) in aerocom_cmor.py.

These build the kind of per-step sequence ``CloudsatCosp`` would emit under
``output_averages`` (some night steps, some fully-attenuated-layer steps),
average them exactly as ``jcm.model.integrate`` does (a plain arithmetic
mean of every field, companions included), and check that running the
resulting one-frame Dataset through ``convert()`` recovers the
CFMIP/CMIP-defined conditional mean -- not the plain time mean. No jcosp
dependency: this only exercises the post-processing math, with synthetic
numbers standing in for jcosp's outputs.
"""

import contextlib
import io
import pathlib
import tempfile
import unittest

import numpy as np
import xarray as xr

from tools import aerocom_cmor as cmor
from tools.aerocom_cmor import convert


def _capture_stderr():
    """Build a fresh ``redirect_stderr`` context manager over a new buffer."""
    return contextlib.redirect_stderr(io.StringIO())


def _mean_frame(steps: dict[str, np.ndarray]) -> xr.Dataset:
    """Plain time mean of each per-step field, as a single (1, 1) frame.

    ``steps[name]`` is a 1-D array of per-step values; the returned
    Dataset holds ``mean(steps[name])`` on a trivial (lat=1, lon=1) grid,
    exactly what ``output_averages`` would have produced for a single
    gridpoint.
    """
    return xr.Dataset({
        name: xr.DataArray(np.full((1, 1), float(np.mean(vals))),
                           dims=("lat", "lon"))
        for name, vals in steps.items()
    })


def _write_and_read(ds: xr.Dataset, var: str) -> float:
    with tempfile.TemporaryDirectory() as td:
        written, _ = convert(ds, "JCM-t", "all_2000", "2010", "monthly",
                             pathlib.Path(td))
        fname = [f for f in written if f"_{var}_" in f]
        assert len(fname) == 1, (var, written)
        got = xr.open_dataset(pathlib.Path(td) / fname[0])
        return float(got[var].values[0, 0])


class CalipsoValidWeightedMeanTest(unittest.TestCase):
    """cllcalipso/.../cltcalipso: GOCCP excludes undefined profiles and
    POOLS valid-subcolumn counts rather than averaging per-step ratios.

    The term stores the field pre-multiplied by that step's valid
    fraction (``cllcalipso_n``, "nsublayer/ncolumns" -- see
    ``cosp_cloudsat.py::_calipso``), so these fixtures build the PRODUCT
    directly: ``cllcalipso`` = (fraction of valid subcolumns that are
    cloudy) x (fraction of subcolumns that are valid at all).
    """

    def test_recovers_valid_only_mean(self):
        # 4 steps, binary validity (every subcolumn in a step is either
        # all valid or all attenuated): in-layer cover 0.6 and 0.2 on the
        # two valid steps, the two attenuated steps contribute 0 to both
        # series (the term already zeros those via _defined()).
        cover = [0.6, 0.0, 0.2, 0.0]
        valid = [1.0, 0.0, 1.0, 0.0]
        ds = _mean_frame({"cllcalipso": cover, "cllcalipso_n": valid})
        got = _write_and_read(ds, "cllcalipso")
        # Valid-only mean of (0.6, 0.2) = 0.4, in percent.
        self.assertAlmostEqual(got, 40.0, places=5)

    def test_plain_mean_would_have_been_wrong(self):
        """Sanity check that the naive (pre-fix) mean differs materially."""
        cover = [0.6, 0.0, 0.2, 0.0]
        valid = [1.0, 0.0, 1.0, 0.0]
        plain_mean_pct = 100.0 * np.mean(cover)   # 20.0
        ds = _mean_frame({"cllcalipso": cover, "cllcalipso_n": valid})
        got = _write_and_read(ds, "cllcalipso")
        self.assertNotAlmostEqual(got, plain_mean_pct, places=3)
        self.assertAlmostEqual(got, 40.0, places=5)

    def test_pools_valid_subcolumn_counts_not_per_step_ratios(self):
        """Regression test for a Codex finding on this PR.

        Two steps, both "valid" (nsublayer > 0) but with DIFFERENT
        fractions of subcolumns actually usable: step 1 has an in-layer
        cover of 0.5 among its valid subcolumns but only 40% of
        subcolumns were valid at all; step 2 has cover 1.0 with 100%
        valid. GOCCP's pooled estimate is sum(frac*n)/sum(n) = (0.5*0.4 +
        1.0*1.0)/(0.4 + 1.0) = 6/7 (~85.7%), NOT the naive equal-weight
        average of the two ratios (0.5 + 1.0)/2 = 75% a bare 0/1 validity
        flag (treating both steps as "equally valid") would have given.
        """
        weighted_cover = [0.5 * 0.4, 1.0 * 1.0]  # the term's pre-weighted field
        valid_frac = [0.4, 1.0]
        ds = _mean_frame({
            "cllcalipso": weighted_cover, "cllcalipso_n": valid_frac})
        got = _write_and_read(ds, "cllcalipso")
        self.assertAlmostEqual(got, 100.0 * 6.0 / 7.0, places=5)
        naive_binary_pct = 100.0 * 0.75
        self.assertNotAlmostEqual(got, naive_binary_pct, places=3)

    def test_missing_companion_falls_back_with_warning(self):
        cover = [0.6, 0.0, 0.2, 0.0]
        ds = _mean_frame({"cllcalipso": cover})  # no _n companion
        with _capture_stderr() as err:
            got = _write_and_read(ds, "cllcalipso")
        self.assertIn("jax-gcm#1079", err.getvalue())
        # Falls back to the plain (biased) mean, in percent.
        self.assertAlmostEqual(got, 100.0 * np.mean(cover), places=5)

    def test_all_undefined_is_nan_not_zero(self):
        """A layer that is NEVER valid must report missing, not 0 cover."""
        cover = [0.0, 0.0]
        valid = [0.0, 0.0]
        ds = _mean_frame({"cllcalipso": cover, "cllcalipso_n": valid})
        got = _write_and_read(ds, "cllcalipso")
        self.assertTrue(np.isnan(got))


class ModisSunlitDaytimeMeanTest(unittest.TestCase):
    """cltmodis/clwmodis/climodis/cltisccp: CFMIP daytime means."""

    def test_recovers_daytime_mean(self):
        # 4 steps: 2 night (field forced to 0 by the term's night masking),
        # 2 day with cover 0.5 and 0.3.
        clt = [0.0, 0.5, 0.0, 0.3]
        sunlit = [0.0, 1.0, 0.0, 1.0]
        ds = _mean_frame({"cltmodis": clt, "cosp_sunlit": sunlit})
        got = _write_and_read(ds, "cltmodis")
        # Daytime-only mean of (0.5, 0.3) = 0.4, in percent.
        self.assertAlmostEqual(got, 40.0, places=5)

    def test_plain_mean_is_biased_by_sunlit_fraction(self):
        clt = [0.0, 0.5, 0.0, 0.3]
        sunlit = [0.0, 1.0, 0.0, 1.0]
        plain_mean_pct = 100.0 * np.mean(clt)  # 20.0 (half the daytime value)
        ds = _mean_frame({"cltmodis": clt, "cosp_sunlit": sunlit})
        got = _write_and_read(ds, "cltmodis")
        self.assertNotAlmostEqual(got, plain_mean_pct, places=3)

    def test_histogram_channel_recovers_daytime_mean(self):
        """The joint histograms get the same correction, per channel.

        ``clmodis`` needs all 7x7 = 49 ``clmodis.<i>`` channels present
        before ``_collect_histograms`` reassembles it (same requirement
        ``cosp_cloudsat_test.HistogramCmorTest`` exercises); each channel
        here follows the same night/day-with-two-different-values pattern
        as the scalar test above, with a distinct per-channel magnitude.
        """
        n_bins = 49
        sunlit = [0.0, 1.0, 0.0, 1.0]
        rng = np.random.default_rng(0)
        day_a = rng.uniform(0.01, 0.1, size=n_bins)
        day_b = rng.uniform(0.01, 0.1, size=n_bins)
        steps = {"cosp_sunlit": sunlit}
        for i in range(n_bins):
            steps[f"clmodis.{i}"] = [0.0, day_a[i], 0.0, day_b[i]]
        ds = _mean_frame(steps)
        with tempfile.TemporaryDirectory() as td:
            written, _ = convert(ds, "JCM-t", "all_2000", "2010", "monthly",
                                 pathlib.Path(td))
            fname = [f for f in written if "_clmodis_" in f]
            self.assertEqual(len(fname), 1)
            got = xr.open_dataset(pathlib.Path(td) / fname[0])
        expected_pct = 100.0 * (day_a + day_b) / 2.0  # daytime-only mean
        np.testing.assert_allclose(
            got["clmodis"].values.reshape(-1), expected_pct, atol=1e-5)

    def test_missing_sunlit_companion_falls_back_with_warning(self):
        clt = [0.0, 0.5, 0.0, 0.3]
        ds = _mean_frame({"cltmodis": clt})  # no cosp_sunlit companion
        with _capture_stderr() as err:
            got = _write_and_read(ds, "cltmodis")
        self.assertIn("jax-gcm#1079", err.getvalue())
        self.assertAlmostEqual(got, 100.0 * np.mean(clt), places=5)


class ModisInCloudRatioTest(unittest.TestCase):
    """reffclwmodis/tauwmodis/lwpmodis (+ice): CMIP in-cloud means.

    ``cosp_sunlit`` is included in every "new format" fixture below even
    though these tests are not about day/night: the term only ever emits
    the pre-weighted ``reffclwmodis``/etc. together with ``cosp_sunlit``
    (both gated on ``enable_modis or enable_isccp``), so a real post-fix
    file always has it, and the fallback tests below rely on exactly that.
    """

    def test_recovers_in_cloud_mean(self):
        # 4 steps: liquid cloud present (cf=0.4) on 2 steps with Reff 1e-5 m
        # and 2e-5 m; absent (cf=0, weighted product also 0) the other 2.
        clwmodis = [0.0, 0.4, 0.0, 0.4]
        reff_weighted = [0.0, 1e-5 * 0.4, 0.0, 2e-5 * 0.4]
        ds = _mean_frame({
            "reffclwmodis": reff_weighted, "clwmodis": clwmodis,
            "cosp_sunlit": [1.0, 1.0, 1.0, 1.0]})
        got = _write_and_read(ds, "reffclwmodis")
        # In-cloud mean of (1e-5, 2e-5) = 1.5e-5 m (units pass through as-is).
        self.assertAlmostEqual(got, 1.5e-5, places=10)

    def test_plain_mean_is_presence_weighted_not_in_cloud(self):
        clwmodis = [0.0, 0.4, 0.0, 0.4]
        reff_weighted = [0.0, 1e-5 * 0.4, 0.0, 2e-5 * 0.4]
        plain_mean = np.mean(reff_weighted)  # 3e-6, not the in-cloud 1.5e-5
        ds = _mean_frame({
            "reffclwmodis": reff_weighted, "clwmodis": clwmodis,
            "cosp_sunlit": [1.0, 1.0, 1.0, 1.0]})
        got = _write_and_read(ds, "reffclwmodis")
        self.assertNotAlmostEqual(got, plain_mean, places=8)

    def test_night_steps_cancel_without_a_separate_sunlit_division(self):
        """The ratio is self-correcting for night.

        Adding more all-zero (night) steps to both series must not move
        the recovered value, even though ``cosp_sunlit`` here is NOT all
        ones -- its presence only gates whether the ratio is applied at
        all (see ``test_weight_present_without_sunlit_marker_is_not_
        divided`` below); the ratio itself needs no sunlit division.
        """
        clwmodis = [0.0, 0.4, 0.0, 0.4, 0.0, 0.0, 0.0]
        reff_weighted = [0.0, 1e-5 * 0.4, 0.0, 2e-5 * 0.4, 0.0, 0.0, 0.0]
        sunlit = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        ds = _mean_frame({
            "reffclwmodis": reff_weighted, "clwmodis": clwmodis,
            "cosp_sunlit": sunlit})
        got = _write_and_read(ds, "reffclwmodis")
        self.assertAlmostEqual(got, 1.5e-5, places=10)

    def test_weight_present_without_sunlit_marker_is_not_divided(self):
        """Regression test for a Codex finding on this PR.

        A pre-jax-gcm#1079 file has ``clwmodis`` (it always existed) but
        NOT ``cosp_sunlit`` (brand new) even though ``reffclwmodis`` there
        is still the OLD, unweighted, bare in-cloud mean. ``clwmodis``'s
        mere presence must NOT be read as "this is the new weighted
        format" -- that would divide a historical mean by cloud fraction
        and inflate it, silently corrupting old data instead of falling
        back.
        """
        reff_bare = [4e-6, 8e-6]  # NOT pre-weighted -- the old format.
        clwmodis = [0.4, 0.5]
        ds = _mean_frame({
            "reffclwmodis": reff_bare, "clwmodis": clwmodis})
        with _capture_stderr() as err:
            got = _write_and_read(ds, "reffclwmodis")
        self.assertIn("jax-gcm#1079", err.getvalue())
        self.assertIn("cosp_sunlit", err.getvalue())
        # Passed through unmodified -- NOT divided by clwmodis.
        self.assertAlmostEqual(got, np.mean(reff_bare), places=10)

    def test_missing_weight_companion_falls_back_with_warning(self):
        """``cosp_sunlit`` present but the weight itself absent.

        Should not happen from the term, but the code must not crash.
        """
        reff_weighted = [0.0, 4e-6, 0.0, 8e-6]
        ds = _mean_frame({
            "reffclwmodis": reff_weighted,
            "cosp_sunlit": [0.0, 1.0, 0.0, 1.0]})  # no clwmodis
        with _capture_stderr() as err:
            got = _write_and_read(ds, "reffclwmodis")
        self.assertIn("jax-gcm#1079", err.getvalue())
        self.assertAlmostEqual(got, np.mean(reff_weighted), places=10)

    def test_never_cloudy_is_nan_not_zero(self):
        ds = _mean_frame({
            "reffclwmodis": [0.0, 0.0], "clwmodis": [0.0, 0.0],
            "cosp_sunlit": [1.0, 1.0]})
        got = _write_and_read(ds, "reffclwmodis")
        self.assertTrue(np.isnan(got))


class CompanionSourcesNotReportedAsUnmappedTest(unittest.TestCase):
    """The #1079 companions are consumed, not a coverage gap."""

    def test_companions_absent_from_skipped(self):
        ds = _mean_frame({
            "cltcalipso": [0.5], "cltcalipso_n": [1.0],
            "cltmodis": [0.3], "cosp_sunlit": [1.0],
            "reffclwmodis": [4e-6], "clwmodis": [0.4],
        })
        with tempfile.TemporaryDirectory() as td:
            _, skipped = convert(ds, "JCM-t", "all_2000", "2010", "monthly",
                                 pathlib.Path(td))
        for companion in ("cltcalipso_n", "cosp_sunlit"):
            self.assertNotIn(companion, skipped)


# The 62 fields of one real ``*_dayN_snapshots.nc`` of the AP4 smoke year
# (``run.snapshot_variables`` of the AeroCom 3-hourly set).
SNAPSHOT_FIELDS = (
    "abs550aer", "accretn", "aerindex", "aerocom_cdnc", "aerocom_cdnum",
    "aerocom_cdr", "aerocom_clt", "aerocom_cod", "aerocom_codice",
    "aerocom_codliq", "aerocom_icc", "aerocom_icnum", "aerocom_icr",
    "aerocom_iwp", "aerocom_lcc", "aerocom_lts", "aerocom_lwp",
    "aerocom_ttop", "aerocom_u200", "aerocom_u700", "aerocom_uas",
    "aerocom_v200", "aerocom_v700", "aerocom_vas", "aerocom_w500",
    "aerocom_w700", "ang550865aer", "autoconv", "clhcalipso", "clhcalipso_n",
    "climodis", "cllcalipso", "cllcalipso_n", "clmcalipso", "clmcalipso_n",
    "clouds_precip_rain", "clouds_precip_snow", "cltcalipso", "cltcalipso_n",
    "cltmodis", "clwmodis", "cosp_sunlit", "iwpmodis", "lwpmodis", "od550aer",
    "radiation_surface_lw_down", "radiation_surface_lw_up",
    "radiation_surface_sw_down", "radiation_surface_sw_up",
    "radiation_toa_lw_up", "radiation_toa_lw_up_clear", "radiation_toa_sw_up",
    "radiation_toa_sw_up_clear", "radiation_toa_sw_up_clear_noa",
    "radiation_toa_sw_up_noa", "reffclimodis", "reffclwmodis",
    "surface_latent_heat_flux", "surface_sensible_heat_flux_dry", "tauimodis",
    "tauwmodis", "wbf",
)


def _stream_frame(names, ntime, nlat=3, nlon=4, tname="time", start=None):
    """Build a tiny dataset of constant-per-time fields, one value per sample."""
    t = start if start is not None else np.datetime64("2010-01-01T03:00")
    times = t + np.arange(ntime) * np.timedelta64(3, "h")
    data = {
        n: xr.DataArray(
            np.broadcast_to(np.arange(ntime, dtype=float)[:, None, None] + 1.0,
                            (ntime, nlon, nlat)).copy(),
            dims=(tname, "lon", "lat"))
        for n in names
    }
    return xr.Dataset(
        data, coords={tname: times, "lon": np.arange(nlon) * 90.0,
                      "lat": np.linspace(-60.0, 60.0, nlat)})


class SnapshotNamesTest(unittest.TestCase):
    """Snapshot files spell dotted names with underscores (gap 1)."""

    def test_every_snapshot_field_is_accounted_for(self):
        self.assertEqual(len(SNAPSHOT_FIELDS), 62)
        rep = cmor.field_report(SNAPSHOT_FIELDS)
        self.assertEqual([k for k, v in rep.items() if v == "UNMAPPED"], [])
        # the fifteen the tool used to leave unconverted
        for f in ("radiation_toa_sw_up_noa", "surface_latent_heat_flux",
                  "surface_sensible_heat_flux_dry", "clouds_precip_rain",
                  "clouds_precip_snow", "radiation_surface_lw_up",
                  "ang550865aer"):
            self.assertTrue(rep[f].startswith("->"), (f, rep[f]))

    def test_superseded_and_aliased_sources_are_reported_not_unmapped(self):
        rep = cmor.field_report(["geopotential", "height_full", "aerocom_iwp",
                                 "aerocom_clivi", "cosp_sunlit"], "mmppe")
        self.assertTrue(rep["geopotential"].startswith("superseded"))
        self.assertEqual(rep["height_full"], "-> zfull")
        self.assertNotIn("UNMAPPED", rep.values())

    def test_underscored_names_convert_like_dotted_ones(self):
        ds = _stream_frame(["radiation_toa_sw_up", "radiation_toa_sw_up_noa",
                            "surface_latent_heat_flux", "clouds_precip_snow",
                            "ang550865aer"], 2, tname="snap_time")
        with tempfile.TemporaryDirectory() as td:
            written, skipped = convert(ds, "JCM-t", "all_2000", "2010",
                                       "3hourly", pathlib.Path(td))
        for var in ("rsut", "rsutnoa", "hfls", "prls", "angstrm"):
            self.assertTrue(any(f"_{var}_" in f for f in written), var)
        self.assertEqual(skipped, [])

    def test_exact_550_865_angstrom_beats_band_ratio(self):
        ds = _stream_frame(["jam_optics.angstrom", "ang550865aer"], 1)
        ds["jam_optics.angstrom"] *= 100.0
        with tempfile.TemporaryDirectory() as td:
            written, _ = convert(ds, "JCM-t", "all_2000", "2010", "monthly",
                                 pathlib.Path(td))
            f = [w for w in written if "_angstrm_" in w][0]
            got = xr.open_dataset(pathlib.Path(td) / f)["angstrm"]
            self.assertEqual(float(got.max()), 1.0)


def _mmppe_var(filename):
    """Return the <VariableName> of an MMPPE file name (it may hold underscores)."""
    return "_".join(filename.split("_")[5:-3])


class ConventionNamesTest(unittest.TestCase):
    def _convert(self, ds, convention, **kw):
        td = tempfile.mkdtemp()
        written, skipped = convert(ds, "JCM-t", "MMPPE", "2010", "monthly",
                                   pathlib.Path(td), convention=convention,
                                   simulation="PD", **kw)
        return pathlib.Path(td), written, skipped

    def test_filename_forms(self):
        f = cmor._filename("mmppe", "M", "MMPPE", "rsut", "TOA", "2025",
                           "6hourly", "PD", "ens003")
        self.assertEqual(f, "aerocom4_M_MMPPE_ens003_PD_rsut_Column_2025_"
                            "6hourly.nc")
        f = cmor._filename("aerocom4", "M", "AP4-CTRL", "ps", "Surface",
                           "2010", "monthly", "PD-NudTran")
        self.assertEqual(f, "aerocom4_M_AP4-CTRL-PD-NudTran_ps_Surface_2010_"
                            "monthly.nc")

    def test_mmppe_renames_and_filter(self):
        ds = _stream_frame(
            ["radiation.toa_sw_up_noa", "radiation.toa_sw_up",
             "aerocom_burden_so4", "aerocom_cdnc", "aerocom_cdr",
             "emi_so2", "dry_du", "aerocom_wbase", "internal_thing"], 1)
        _, written, _ = self._convert(ds, "mmppe")
        names = {_mmppe_var(w) for w in written}
        self.assertEqual(names, {"rsutaf", "rsut", "loadso4", "cdnctop",
                                 "reffclwtop", "emiso2", "drydust", "wb"})

    def test_mmppe_sums_and_units(self):
        ds = _stream_frame(
            ["emi_oc", "emi_poa", "clouds.precip_rain", "clouds.precip_snow",
             "convection.precip_conv", "cltmodis", "clwmodis", "cosp_sunlit",
             "od550_mode_ns", "od550_mode_ks", "od550_mode_as",
             "od550_mode_ki", "od550_mode_ai", "od550_mode_cs"], 1)
        td, written, _ = self._convert(ds, "mmppe")
        names = {_mmppe_var(w) for w in written}
        for n in ("emioa", "pr", "od550aer_fine", "od550aer_cs", "cltmodis",
                  "lccmodis"):
            self.assertIn(n, names)

        def val(n):
            f = [w for w in written if f"_{n}_" in w][0]
            return float(xr.open_dataset(td / f)[n].values.flat[0])
        self.assertEqual(val("emioa"), 2.0)
        self.assertEqual(val("pr"), 3.0)
        self.assertEqual(val("od550aer_fine"), 5.0)
        # sunlit = 1 so the daytime mean is the value, as a fraction not %
        self.assertAlmostEqual(val("cltmodis"), 1.0, places=6)

    def test_surface_pm_is_the_lowest_level(self):
        pm = xr.DataArray(
            np.arange(3.0)[None, :, None, None] * np.ones((1, 3, 4, 3)),
            dims=("time", "level", "lon", "lat"))
        ds = xr.Dataset({"aerocom_PM1": pm})
        td, written, _ = self._convert(ds, "mmppe")
        self.assertEqual(sorted(_mmppe_var(w) for w in written), ["pm1sf"])
        got = xr.open_dataset(td / written[0])["pm1sf"]
        self.assertEqual(got.dims, ("time", "lon", "lat"))
        self.assertEqual(float(got.max()), 0.0)

    def test_sum_needing_all_sources_is_skipped_when_one_is_missing(self):
        ds = _stream_frame(["clouds.precip_rain", "clouds.precip_snow"], 1)
        _, written, _ = self._convert(ds, "mmppe")
        self.assertNotIn("pr", {_mmppe_var(w) for w in written})

    def test_ap4_sheet_names_and_percent(self):
        ds = _stream_frame(["aerocom_u200", "aerocom_clt", "aerocom_uas",
                            "radiation.toa_sw_up_noa"], 1)
        td = pathlib.Path(tempfile.mkdtemp())
        written, _ = convert(ds, "JCM-t", "AP4-CTRL", "2010", "monthly", td,
                             convention="aerocom4", simulation="PD-NudClim")
        names = {w.split("_")[3] for w in written}
        self.assertEqual(names, {"ua200", "clt", "uas", "ua10m", "rsutca"})
        f = [w for w in written if "_clt_" in w][0]
        self.assertEqual(float(xr.open_dataset(td / f)["clt"].values.flat[0]),
                         100.0)

    def test_mmppe_aliases_only_name_protocol_variables(self):
        protocol = cmor.protocol_names("mmppe")
        for src, target in cmor.CONVENTIONS["mmppe"]["renames"].items():
            targets = (target,) if isinstance(target, str) else target
            for t in targets:
                if t.startswith("od550aer_ns"):
                    continue    # M7 nucleation mode: not asked for
                self.assertIn(t, protocol, (src, t))

    def test_protocol_lists_have_no_duplicates(self):
        # MMPPE.md lists od550aer_cs/_ci as mandatory and again as optional
        rows = [(n, opt) for n, _d, _f, opt, _u in cmor._proto.MMPPE_VARIABLES]
        self.assertEqual(len(rows), len(set(rows)))


class BranchFieldsTest(unittest.TestCase):
    """Fields the CCN, aerosol and cloud branches add (names and fallbacks)."""

    def _go(self, ds, convention="mmppe", freq="monthly"):
        td = pathlib.Path(tempfile.mkdtemp())
        written, skipped = convert(ds, "JCM-t", "MMPPE", "2010", freq, td,
                                   convention=convention, simulation="PD")
        return td, written, skipped

    def _var(self, td, written, name):
        f = [w for w in written if _mmppe_var(w) == name][0]
        return xr.open_dataset(td / f)

    def test_ccn_and_number_names_by_convention(self):
        names = ["aerocom_ccn01", "aerocom_ccn03sf", "aerocom_ccn01bl",
                 "aerocom_ccn03vi", "aerocom_conccn30_50sf",
                 "aerocom_conccn150vi"]
        ds = _stream_frame(names, 1)
        _, written, _ = self._go(ds)
        self.assertEqual(sorted(_mmppe_var(w) for w in written),
                         ["ccn01", "ccn01bl", "ccn03sf", "ccn03vi",
                          "conccn150vi", "conccn30_50sf"])
        # aci-baseline (default) names
        td = pathlib.Path(tempfile.mkdtemp())
        written, _ = convert(ds, "JCM-t", "X", "2010", "monthly", td)
        got = {w.split("_")[3] for w in written}
        self.assertIn("ccn0.1bl", got)
        self.assertIn("colccn.3", got)
        self.assertTrue(any("_ccn0.1bl_CustomLevel_" in w for w in written))

    def test_aerosol_names_units_and_gas_tracers(self):
        ds = _stream_frame(
            ["aerocom_od550aer_fine", "aerocom_ang440670aer", "aerocom_so4sf",
             "aerocom_bcsf", "aerocom_pm2p5sf", "aerocom_loadoa",
             "aerocom_loadaerh2o", "aerocom_mmrso4", "aerocom_mmraerh2o",
             "g_dms", "g_so2", "sed_so4", "sed_du"], 1)
        td, written, _ = self._go(ds)
        names = sorted(_mmppe_var(w) for w in written)
        self.assertEqual(names, sorted([
            "od550aer_fine", "angstrm440_670", "so4sf", "bcsf", "pm2p5sf",
            "loadoa", "loadaerh2o", "mmrso4", "mmraerh2o", "mmrdms", "mmrso2",
            "sedso4", "seddust"]))
        self.assertEqual(self._var(td, written, "mmrdms")["mmrdms"]
                         .attrs["units"], "kg kg-1")

    def test_model_field_preferred_over_tool_derivation(self):
        ds = _stream_frame(["aerocom_loadoa", "burden_oc"], 1)
        ds = ds.rename({"burden_oc": "aerocom_burden_oc"})
        ds["aerocom_loadoa"] = ds["aerocom_loadoa"] * 7.0
        td, written, _ = self._go(ds)
        got = self._var(td, written, "loadoa")["loadoa"]
        self.assertEqual(float(got.max()), 7.0)
        self.assertIn("model field aerocom_loadoa used", got.attrs["comment"])
        # without the model field the sum of the burdens is the fallback
        ds2 = ds.drop_vars("aerocom_loadoa")
        td, written, _ = self._go(ds2)
        got = self._var(td, written, "loadoa")["loadoa"]
        self.assertEqual(float(got.max()), 1.0)
        self.assertIn("derived by the tool", got.attrs["comment"])
        # PM at the surface: model field vs lowest level of PM1
        pm = xr.DataArray(np.ones((1, 2, 4, 3)) * np.arange(2.0)[None, :, None, None] + 5,
                          dims=("time", "level", "lon", "lat"))
        ds3 = xr.Dataset({"aerocom_PM1": pm})
        td, written, _ = self._go(ds3)
        self.assertEqual(float(self._var(td, written, "pm1sf")["pm1sf"].max()), 5.0)
        ds3["aerocom_pm1sf"] = pm.isel(level=0, drop=True) * 0 + 99.0
        td, written, _ = self._go(ds3)
        self.assertEqual(float(self._var(td, written, "pm1sf")["pm1sf"].max()), 99.0)

    def test_report_line_lists_the_source_notes(self):
        ds = _stream_frame(["aerocom_loadoa", "g_dms"], 1)
        rep_notes = {n: o.note for n, o in cmor._plan(ds, "mmppe")[0].items()}
        self.assertIn("model field", rep_notes["loadoa"])

    def test_height_stack_is_one_customlevel_file(self):
        heights = (20, 200, 500, 1000, 2000, 3500, 6000, 10000)
        ds = _stream_frame([f"aerocom_ec355aer_{h}m" for h in heights], 2)
        for i, h in enumerate(heights):
            ds[f"aerocom_ec355aer_{h}m"] = ds[f"aerocom_ec355aer_{h}m"] + 100 * i
        td, written, skipped = self._go(ds, freq="6hourly")
        self.assertEqual([_mmppe_var(w) for w in written], ["ec355aer"])
        self.assertIn("_ec355aer_CustomLevel_2010_6hourly.nc", written[0])
        got = xr.open_dataset(td / written[0])["ec355aer"]
        self.assertEqual(set(got.dims), {"time", "height", "lat", "lon"})
        self.assertEqual(list(got.height.values), list(map(float, heights)))
        self.assertEqual(float(got.isel(height=3, time=0, lat=0, lon=0)), 301.0)
        self.assertEqual(skipped, [])
        # the 3-D monthly field wins when a run has both
        ds["ec355aer"] = _stream_frame(["x"], 2)["x"]
        ds["ec355aer"] = ds["ec355aer"].expand_dims(level=[0, 1]).transpose(
            "time", "level", "lon", "lat")
        _, written, _ = self._go(ds)
        self.assertIn("_ec355aer_ModelLevel_", written[0])

    def test_dry_deposition_proper_preferred_and_labelled(self):
        ds = _stream_frame(["dry_du", "turb_dry_du", "dry_so4", "sed_oc",
                            "sed_poa"], 1)
        ds["turb_dry_du"] = ds["turb_dry_du"] * 0.5
        td, written, _ = self._go(ds)
        du = self._var(td, written, "drydust")["drydust"]
        self.assertEqual(float(du.max()), 0.5)
        self.assertIn("turb_dry_du used", du.attrs["comment"])
        self.assertNotIn("sedimentation + turbulent deposition",
                         du.attrs["comment"])
        so4 = self._var(td, written, "dryso4")["dryso4"]
        self.assertIn("sedimentation + turbulent", so4.attrs["comment"])
        self.assertEqual(float(self._var(td, written, "sedoa")["sedoa"].max()), 2.0)

    def test_cloud_fields_and_preferences(self):
        ds = _stream_frame(["aerocom_lts", "aerocom_lts1000", "aerocom_prcr",
                            "aerocom_prc_rain", "aerocom_cbh",
                            "aerocom_n_liq_layer", "aerocom_wbase"], 2)
        ds["aerocom_lts"] += 10.0
        ds["aerocom_prcr"] += 10.0
        ds["aerocom_n_liq_layer"] = ds["aerocom_n_liq_layer"] * 0 + \
            xr.DataArray([0.0, 2.0], dims="time")
        td, written, _ = self._go(ds)
        self.assertEqual(float(self._var(td, written, "lts")["lts"].max()), 2.0)
        self.assertEqual(float(self._var(td, written, "prcr")["prcr"].max()), 2.0)
        cbh = self._var(td, written, "cbh")["cbh"]
        self.assertTrue(np.isnan(cbh.isel(time=0)).all())
        self.assertEqual(float(cbh.isel(time=1, lat=0, lon=0)), 2.0)
        wb = self._var(td, written, "wb")["wb"]
        self.assertIn("NOT the activation updraft", wb.attrs["comment"])

    def test_sftlf_percent_wa_and_number_mixing_ratios(self):
        ds = _stream_frame(["surface_exchange.tile_fraction.2"], 1)
        ds["surface_exchange.tile_fraction.2"] *= 0.25
        ds2 = _stream_frame(["qnc", "qni", "cdnc3d_unused"], 1)
        ds = ds.merge(ds2.drop_vars("cdnc3d_unused"))
        td, written, _ = self._go(ds)
        self.assertEqual(float(self._var(td, written, "sftlf")["sftlf"].max()), 25.0)
        self.assertEqual(self._var(td, written, "nmrcdnc")["nmrcdnc"]
                         .attrs["units"], "kg-1")
        self.assertIn("model field qnc used",
                      self._var(td, written, "nmrcdnc")["nmrcdnc"].attrs["comment"])
        # snapshot-style underscored name
        ds3 = _stream_frame(["surface_exchange_tile_fraction_2"], 1)
        _, w3, _ = self._go(ds3)
        self.assertEqual([_mmppe_var(w) for w in w3], ["sftlf"])

    def test_aci_baseline_wind_and_aod_aliases(self):
        ds = _stream_frame(["aerocom_uas", "aerocom_vas", "od550aer"], 1)
        td = pathlib.Path(tempfile.mkdtemp())
        written, _ = convert(ds, "JCM-t", "X", "2010", "monthly", td)
        self.assertEqual({w.split("_")[3] for w in written},
                         {"uas", "u10", "vas", "v10", "od550aer", "aod550aer"})

    def test_aci_net_fluxes_stratiform_precip_and_clear_sky_surface(self):
        ds = _stream_frame(["radiation.surface_sw_down", "radiation.surface_sw_up",
                            "radiation.surface_lw_down", "radiation.surface_lw_up",
                            "clouds.precip_rain", "clouds.precip_snow"], 1)
        ds["radiation.surface_sw_down"] *= 10.0
        ds["radiation.surface_lw_up"] *= 3.0
        # interface fields, index 0 = surface; give the levels distinct values
        lev = xr.DataArray(np.arange(3.0)[None, :, None, None] + 1.0
                           + np.zeros((1, 3, 4, 3)),
                           dims=("time", "level_i", "lon", "lat"))
        ds["radiation.sw_flux_up_clear"] = lev * 5.0
        ds["radiation.sw_flux_down_clear"] = lev * 7.0
        td = pathlib.Path(tempfile.mkdtemp())
        written, _ = convert(ds, "JCM-t", "X", "2010", "monthly", td)

        def val(n):
            f = [w for w in written if w.split("_")[3] == n][0]
            return float(xr.open_dataset(td / f)[n].max())
        self.assertEqual(val("rss"), 10.0 - 1.0)
        self.assertEqual(val("rls"), 1.0 - 3.0)
        self.assertEqual(val("sprecip"), 2.0)
        self.assertEqual(val("rsuscs"), 5.0)
        self.assertEqual(val("rsdscs"), 7.0)
        f = [w for w in written if "_rss_" in w][0]
        self.assertIn("positive downward", xr.open_dataset(td / f)["rss"].attrs["comment"])
        # not written under the other conventions' name sets
        _, w2, _ = self._go(ds, convention="mmppe")
        self.assertNotIn("rss", [_mmppe_var(w) for w in w2])

    def test_aci_reff_histogram_aliases(self):
        names = [f"lwpreffmodis.{i}" for i in range(56)]
        ds = _stream_frame(names, 1)
        ds["cosp_sunlit"] = ds["lwpreffmodis.0"] * 0 + 1.0
        td = pathlib.Path(tempfile.mkdtemp())
        written, _ = convert(ds, "JCM-t", "X", "2010", "monthly", td)
        f = [w for w in written if "_clmodisliquidReff_" in w][0]
        got = xr.open_dataset(td / f)
        self.assertEqual(got["clmodisliquidReff"].attrs["units"], "%")
        self.assertEqual(got.sizes["lwp"], 7)
        self.assertEqual(got.sizes["effectiveRadiusLiq"], 8)
        self.assertIn("lwp_bnds", got)
        self.assertTrue(any("_lwpreffmodis_" in w for w in written))

    def test_albsrfc_from_mean_fluxes_not_the_model_albedo(self):
        ds = _stream_frame(["radiation.surface_sw_up", "radiation.surface_sw_down",
                            "aerocom_albedo"], 2)
        ds["radiation.surface_sw_down"] = ds["radiation.surface_sw_down"] * 4.0
        ds["radiation.surface_sw_down"][1] = 0.0       # night: no denominator
        td, written, _ = self._go(ds)
        alb = self._var(td, written, "albsrfc")["albsrfc"]
        self.assertAlmostEqual(float(alb.isel(time=0, lat=0, lon=0)), 0.25)
        self.assertTrue(np.isnan(alb.isel(time=1)).all())
        self.assertNotIn("albedo", [_mmppe_var(w) for w in written])
        _, w2, _ = self._go(ds, convention="aerocom")
        self.assertFalse(any("_albedo_" in w for w in w2))

    def test_tautmodis_is_deweighted_by_total_cover(self):
        # two steps: cover 0.5 and 0.25, in-cloud tau 4 and 8; the field is
        # stored pre-weighted (cover * tau) and its mean divided by the cover mean
        cover, tau = [0.5, 0.25], [4.0, 8.0]
        ds = _mean_frame({"cltmodis": cover, "cosp_sunlit": [1.0, 1.0],
                          "tautmodis": [c * t for c, t in zip(cover, tau)]})
        td, written, _ = self._go(ds)
        got = float(self._var(td, written, "codmodis")["codmodis"].values.flat[0])
        # mean(cover * tau) / mean(cover) = 2.0 / 0.375
        self.assertAlmostEqual(got, 2.0 / 0.375, places=5)

    def test_clmodisice_histogram_is_reassembled(self):
        ds = _stream_frame([f"clmodisice.{i}" for i in range(49)], 1)
        ds["cosp_sunlit"] = ds["clmodisice.0"] * 0 + 1.0
        td = pathlib.Path(tempfile.mkdtemp())
        written, _ = convert(ds, "JCM-t", "X", "2010", "monthly", td)
        f = [w for w in written if "_clmodisice_" in w][0]
        got = xr.open_dataset(td / f)["clmodisice"]
        self.assertEqual(got.sizes["tau"], 7)
        self.assertEqual(got.sizes["plev7"], 7)


class RunModeTest(unittest.TestCase):
    """One file per variable per year from a run's whole stream."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.run = self.tmp / "run"
        self.run.mkdir()
        fields = ["radiation_toa_sw_up", "od550aer", "cltmodis", "cosp_sunlit"]
        # three model days; the third ends on the first sample of 2011
        start = np.datetime64("2010-12-30T03:00")
        for day in range(1, 4):
            ds = _stream_frame(fields, 8, tname="snap_time",
                               start=start + (day - 1) * np.timedelta64(1, "D"))
            ds["od550aer"] = ds["od550aer"] + 10.0 * day
            ds.to_netcdf(self.run / f"r_day{day}_snapshots.nc")
        for m in (1, 2):
            d = _stream_frame(["radiation.toa_sw_up", "aerocom_burden_so4",
                               "radiation.surface_sw_down"], 1,
                              start=np.datetime64(f"2010-0{m}-16T12:00"))
            d["time_bounds"] = (("time", "bounds"), np.array(
                [[np.datetime64(f"2010-0{m}-01"), np.datetime64(f"2010-0{m+1}-01")]]))
            d["time"].attrs["bounds"] = "time_bounds"
            d["time"].encoding["units"] = d["time_bounds"].encoding["units"] = \
                "days since 2010-01-01"
            d["radiation.toa_sw_up"] += 100.0 * m
            d.to_netcdf(self.run / f"r_monthly_2010-0{m}.nc")

    def test_snapshots_concatenated_by_year(self):
        out = self.tmp / "o"
        rep = cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "AP4-CTRL",
                               2010, out, simulation="PD-NudClim")
        self.assertEqual(rep.files_in, 2)
        # samples run 2010-12-30 03:00 ... 2011-01-02 00:00 (post-step
        # stamps, so each day ends at the next day's 00:00): day 1 and 7 of
        # day 2 are 2010, the 00:00 of 2011-01-01 and all of day 3 are not
        f = out / ("aerocom4_JCM-t_AP4-CTRL-PD-NudClim_od550aer_Column_2010_"
                   "3hourly.nc")
        got = xr.open_dataset(f)
        self.assertEqual(got.sizes["time"], 15)
        self.assertEqual(rep.samples, 15)
        self.assertEqual(rep.dropped_samples, 9)
        self.assertEqual(got["od550aer"].dims, ("time", "lat", "lon"))
        self.assertTrue(got.time.to_index().is_monotonic_increasing)
        self.assertEqual(got["od550aer"].encoding["zlib"], True)
        self.assertEqual(got["od550aer"].attrs["cell_methods"], "time: point")
        self.assertNotIn("time_bounds", got)
        # day 2 carries the +20 offset
        self.assertEqual(float(got["od550aer"].isel(time=8, lat=0, lon=0)), 21.0)
        # companion consumed, the underscored flux converted
        self.assertTrue((out / ("aerocom4_JCM-t_AP4-CTRL-PD-NudClim_rsut_TOA_"
                                "2010_3hourly.nc")).exists())
        self.assertEqual(rep.skipped["cosp_sunlit"][:8], "consumed")

    def test_six_hourly_subsample_and_mmppe_names(self):
        out = self.tmp / "o"
        cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "MMPPE", 2010,
                         out, convention="mmppe", simulation="PD",
                         ensemble_id="ens001", six_hourly=True)
        f = out / ("aerocom4_JCM-t_MMPPE_ens001_PD_od550aer_Column_2010_"
                   "6hourly.nc")
        got = xr.open_dataset(f)
        hours = got.time.dt.hour.values
        self.assertTrue(set(hours) <= {0, 6, 12, 18})
        self.assertEqual(got.sizes["time"], 7)
        self.assertTrue((out / ("aerocom4_JCM-t_MMPPE_ens001_PD_rsut_Column_"
                                "2010_6hourly.nc")).exists())
        # MMPPE has no TOA word, and 3-hourly output is refused
        with self.assertRaises(SystemExit):
            cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "MMPPE",
                             2010, out, convention="mmppe", simulation="PD")

    def test_monthly_files_keep_time_bounds(self):
        out = self.tmp / "o"
        rep = cmor.convert_run(self.run / "r", "monthly", "JCM-t", "AP4-CTRL",
                               2010, out, simulation="PD-NudClim")
        f = out / ("aerocom4_JCM-t_AP4-CTRL-PD-NudClim_rsut_TOA_2010_"
                   "monthly.nc")
        got = xr.open_dataset(f)
        self.assertEqual(got.sizes["time"], 2)
        self.assertEqual(got["rsut"].attrs["cell_methods"], "time: mean")
        self.assertEqual(got.time_bounds.shape, (2, 2))
        self.assertEqual(float(got["rsut"].isel(time=1, lat=0, lon=0)), 201.0)
        self.assertIn("_loadso4_", "".join(rep.written))

    def test_batches_do_not_change_the_result(self):
        a, b = self.tmp / "a", self.tmp / "b"
        for out, gb in ((a, 6.0), (b, 1e-9)):
            cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "X", 2010,
                             out, batch_gb=gb)
        for f in a.glob("*.nc"):
            xr.testing.assert_identical(xr.open_dataset(f),
                                        xr.open_dataset(b / f.name))

    def test_fractional_day_suffixes_are_discovered_in_numeric_order(self):
        d = self.tmp / "frac"
        d.mkdir()
        # the names jcm.runners writes with ``_day{days:.12g}``
        for name in ("0.5", "1", "1.25", "10", "2"):
            _stream_frame(["od550aer"], 1, tname="snap_time").to_netcdf(
                d / f"r_day{name}_snapshots.nc")
        (d / "r_day3_snapshots.nc.tmp").write_bytes(b"")
        (d / "r_day4_obs_x.nc").write_bytes(b"")
        got = [f.name for f in cmor.list_stream_files(d / "r", "snapshots")]
        self.assertEqual(got, [f"r_day{n}_snapshots.nc"
                               for n in ("0.5", "1", "1.25", "2", "10")])

    def test_gap_in_a_stream_is_reported_loudly(self):
        # drop day 2: day 1 ends 2010-12-31 00:00, day 3 starts 2011-01-01
        (self.run / "r_day2_snapshots.nc").unlink()
        with self.assertWarnsRegex(UserWarning, "not contiguous"):
            rep = cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "X",
                                   2010, self.tmp / "o")
        self.assertEqual(len(rep.gaps), 1)
        # monthly: January then March (February's file missing)
        d = xr.open_dataset(self.run / "r_monthly_2010-02.nc").load()
        d.close()
        (self.run / "r_monthly_2010-02.nc").unlink()
        d = d.assign_coords(time=[np.datetime64("2010-03-16T12:00")])
        d["time_bounds"] = (("time", "bounds"), np.array(
            [[np.datetime64("2010-03-01"), np.datetime64("2010-04-01")]]))
        d["time"].attrs["bounds"] = "time_bounds"
        d.to_netcdf(self.run / "r_monthly_2010-03.nc")
        with self.assertWarnsRegex(UserWarning, "not contiguous"):
            rep = cmor.convert_run(self.run / "r", "monthly", "JCM-t", "X",
                                   2010, self.tmp / "o2")
        self.assertEqual(len(rep.gaps), 1)

    def test_contiguous_stream_has_no_gap(self):
        rep = cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "X", 2010,
                               self.tmp / "o")
        self.assertEqual(rep.gaps, [])

    def test_all_mapped_keeps_non_protocol_variables_in_whole_run_mode(self):
        d = {}
        for kw, sub in ((dict(), "p"), (dict(protocol_only=False), "a")):
            out = self.tmp / sub
            cmor.convert_run(self.run / "r", "monthly", "JCM-t", "MMPPE", 2010,
                             out, convention="mmppe", simulation="PD", **kw)
            d[sub] = {f.name for f in out.glob("*.nc")}
        self.assertLess(d["p"], d["a"])
        single = self.tmp / "s"
        ds = xr.open_dataset(self.run / "r_monthly_2010-01.nc", decode_times=False)
        written, _ = cmor.convert(ds, "JCM-t", "MMPPE", "2010", "monthly", single,
                                  convention="mmppe", simulation="PD",
                                  ensemble_id="ens000", protocol_only=False)
        self.assertEqual({w.replace("_2010_monthly", "") for w in written},
                         {n.replace("_2010_monthly", "") for n in d["a"]})

    def test_wrong_year_and_bad_ensemble_id_are_refused(self):
        with self.assertRaises(SystemExit):
            cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "X", 1999,
                             self.tmp / "o")
        with self.assertRaises(SystemExit):
            cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "X", 2010,
                             self.tmp / "o", convention="mmppe",
                             simulation="PD", ensemble_id="ens1",
                             six_hourly=True)


class FlipLevelsTest(unittest.TestCase):
    """--flip-levels reverses level AND level_i, by coordinate."""

    def _ds(self):
        nlev = 3
        lev = np.array([0.9, 0.5, 0.1])
        levi = np.array([1.0, 0.7, 0.3, 0.0])
        t = np.arange(nlev, dtype=float)
        ti = np.arange(nlev + 1, dtype=float)
        ds = xr.Dataset(
            {"temperature": (("time", "level", "lat", "lon"),
                             np.broadcast_to(t[None, :, None, None], (1, nlev, 2, 2)).copy()),
             "pressure_half": (("time", "level_i", "lat", "lon"),
                               np.broadcast_to(ti[None, :, None, None], (1, nlev + 1, 2, 2)).copy())},
            coords={"time": [np.datetime64("2010-01-16")], "level": lev,
                    "level_i": levi, "lat": [-10.0, 10.0], "lon": [0.0, 180.0]})
        ds["level_i"].attrs["positive"] = "down"
        return ds

    def test_interface_fields_flip_with_full_levels(self):
        for mode in ("single", "run"):
            tmp = pathlib.Path(tempfile.mkdtemp())
            if mode == "single":
                cmor.convert(self._ds(), "JCM-t", "X", "2010", "monthly", tmp,
                             convention="mmppe", simulation="PD",
                             ensemble_id="ens000", flip_levels=True,
                             protocol_only=False)
            else:
                run = tmp / "run"
                run.mkdir()
                d = self._ds()
                d["time_bounds"] = (("time", "bounds"), np.array(
                    [[np.datetime64("2010-01-01"), np.datetime64("2010-02-01")]]))
                d["time"].attrs["bounds"] = "time_bounds"
                d.to_netcdf(run / "r_monthly_2010-01.nc")
                cmor.convert_run(run / "r", "monthly", "JCM-t", "X", 2010,
                                 tmp / "o", convention="mmppe",
                                 simulation="PD", flip_levels=True,
                                 protocol_only=False)
                tmp = tmp / "o"
            for var, dim in (("phalf", "level_i"), ("ta", "level")):
                f = next(tmp.glob(f"*_{var}_*.nc"))
                got = xr.open_dataset(f)
                self.assertEqual(got.attrs["level_order"], "TOA-first")
                # TOA first: the coordinate values ascend and the data are
                # the reversed (TOA-first) profile, selected by value
                self.assertTrue(got[dim].to_index().is_monotonic_increasing, (mode, var))
                top = got[var].isel({dim: 0}).values.ravel()[0]
                lo = got[var].sel({dim: got[dim].max()}).values.ravel()[0]
                self.assertEqual((top, lo), ((3.0, 0.0) if var == "phalf" else (2.0, 0.0)))


if __name__ == "__main__":
    unittest.main()
