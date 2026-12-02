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
            d = _stream_frame(["radiation.toa_sw_up", "aerocom_burden_so4"], 1,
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

    def test_wrong_year_and_bad_ensemble_id_are_refused(self):
        with self.assertRaises(SystemExit):
            cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "X", 1999,
                             self.tmp / "o")
        with self.assertRaises(SystemExit):
            cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "X", 2010,
                             self.tmp / "o", convention="mmppe",
                             simulation="PD", ensemble_id="ens1",
                             six_hourly=True)


if __name__ == "__main__":
    unittest.main()
