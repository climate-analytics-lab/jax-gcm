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
                                 "aerocom_clivi", "cosp_sunlit"])
        self.assertTrue(rep["geopotential"].startswith("superseded"))
        self.assertEqual(rep["height_full"], "-> zg")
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


# A synthetic convention, written to a file by the tests so ``load_convention``
# is exercised on the way in.  The names are deliberately not any protocol's:
# every recipe kind and every top-level key appears once.
CONVENTION_YAML = r"""
name: synthetic
filename: "syn_{model}_{experiment}_{member}_{simulation}_{var}_{vert}_{period}_{freq}.nc"
vert_words: {TOA: Column}
member_pattern: 'm\d{2}'
member_default: m00
only_listed: true
default_freqs: [monthly]

renames:
  rsutnoa: rsut_free
  rlutnoa: rlut_free
  burden_so4: so4_load
  emi_so2: [emi_so2_a, emi_so2_b]
  drydu: drydust_x
  zg: zfull_x
  cdnc: cdnc_top
  uas: [uas, uas_b]
  wbase: wb_x
  iwp: clivi
  tautmodis: tau_total
sums:
  oa_emi: {sources: [emi_oc, emi_poa, emi_soa, emi_moa], require_all: false, units: "kg m-2 s-1", vert: Surface}
  loadoa: {sources: [burden_oc, burden_poa], require_all: false, units: "kg m-2", vert: Column}
  pr_tot: {sources: [prlr, prls, prc], require_all: true, units: "kg m-2 s-1", vert: Surface}
  fine_od: {sources: [od550_mode_ns, od550_mode_ks], require_all: true, units: "1", vert: Column}
  sed_oa: {sources: [sedoc, sedpoa, sedsoa, sedmoa], require_all: false, units: "kg m-2 s-1", vert: Surface}
ratios:
  numr_x: {num: cdnc3d, den: rho, units: "kg-1", vert: ModelLevel}
  alb_x: {num: rsus, den: rsds, units: "1", vert: Surface, eps: 0.001}
diffs:
  net_sw: {a: rsds, b: rsus, units: "W m-2", vert: Surface}
iface0:
  sw_up_clear_sf: {source: "radiation.sw_flux_up_clear", units: "W m-2"}
lowest:
  pm1_sf: {source: PM1, units: "kg m-3", vert: Surface}
hist_aliases:
  lwpreffmodis: lwp_reff_alias
units:
  cltmodis: {units: "1", factor: 0.01}
  clt: {units: "%", factor: 100.0}
dry_split: turb_dry_
variables:
  - {name: rsut, freqs: [monthly, 6hourly], units: "W m-2"}
  - {name: rsut_free, freqs: [monthly, 6hourly]}
  - {name: so4_load}
  - {name: emi_so2_a}
  - {name: emi_so2_b}
  - {name: drydust_x}
  - {name: zfull_x}
  - {name: cdnc_top}
  - {name: uas}
  - {name: uas_b}
  - {name: wb_x, freqs: [6hourly]}
  - {name: clivi}
  - {name: tau_total}
  - {name: oa_emi}
  - {name: loadoa}
  - {name: pr_tot}
  - {name: fine_od}
  - {name: sed_oa}
  - {name: numr_x}
  - {name: alb_x}
  - {name: net_sw}
  - {name: sw_up_clear_sf}
  - {name: pm1_sf}
  - {name: lwp_reff_alias}
  - {name: cltmodis}
  - {name: clt}
  - {name: dryoa}
  - {name: od550aer, freqs: [6hourly, monthly]}
  - {name: never_made}
notes:
  never_made: "the model has no such field"
caveats:
  oa_emi: "synthetic caveat text"
"""


def _write_convention(text=CONVENTION_YAML, name="synthetic.yaml"):
    path = pathlib.Path(tempfile.mkdtemp()) / name
    path.write_text(text)
    return path


def _var(filename):
    """Return the <VariableName> of a ``syn_`` file name (it may hold underscores)."""
    return "_".join(filename.split("_")[5:-3])


class ConventionFileTest(unittest.TestCase):
    """What a convention file can say, with a synthetic protocol."""

    @classmethod
    def setUpClass(cls):
        cls.conv = cmor.load_convention(_write_convention())

    def _convert(self, ds, **kw):
        td = pathlib.Path(tempfile.mkdtemp())
        kw.setdefault("simulation", "PD")
        written, skipped = convert(ds, "JCM-t", "EXP", "2010", "monthly", td,
                                   convention=self.conv, **kw)
        return td, written, skipped

    def _read(self, td, written, name):
        f = [w for w in written if _var(w) == name][0]
        return xr.open_dataset(td / f)

    def test_filename_templates(self):
        f = cmor._filename(self.conv, "M", "EXP", "rsut", "TOA", "2025",
                           "6hourly", "PD", "m03")
        self.assertEqual(f, "syn_M_EXP_m03_PD_rsut_Column_2025_6hourly.nc")
        # no vert_words entry: the vertical word passes through
        self.assertIn("_ps_Surface_", cmor._filename(
            self.conv, "M", "EXP", "ps", "Surface", "2025", "monthly", "PD"))
        # the member falls back to the convention's default
        self.assertIn("_m00_", cmor._filename(
            self.conv, "M", "EXP", "ps", "Surface", "2025", "monthly", "PD"))
        # built-in forms: the aerocom4 simulation joins the experiment field
        f = cmor._filename("aerocom4", "M", "EXP", "ps", "Surface", "2010",
                           "monthly", "PD-NudTran")
        self.assertEqual(f, "aerocom4_M_EXP-PD-NudTran_ps_Surface_2010_monthly.nc")
        f = cmor._filename("aerocom4", "M", "EXP", "ps", "Surface", "2010",
                           "monthly")
        self.assertEqual(f, "aerocom4_M_EXP_ps_Surface_2010_monthly.nc")
        f = cmor._filename("aerocom", "M", "EXP", "ps", "Surface", "2010",
                           "monthly", "ignored")
        self.assertEqual(f, "aerocom_M_EXP_ps_Surface_2010_monthly.nc")

    def test_required_file_name_fields_are_asked_for(self):
        ds = _stream_frame(["radiation.toa_sw_up"], 1)
        with self.assertRaisesRegex(SystemExit, "simulation"):
            convert(ds, "JCM-t", "EXP", "2010", "monthly",
                    pathlib.Path(tempfile.mkdtemp()), convention=self.conv)
        with self.assertRaisesRegex(SystemExit, "expects"):
            convert(ds, "JCM-t", "EXP", "2010", "monthly",
                    pathlib.Path(tempfile.mkdtemp()), convention=self.conv,
                    simulation="PD", member="ens1")

    def test_renames_and_listed_filter(self):
        ds = _stream_frame(
            ["radiation.toa_sw_up_noa", "radiation.toa_sw_up",
             "aerocom_burden_so4", "aerocom_cdnc", "emi_so2", "dry_du",
             "aerocom_uas", "internal_thing", "radiation.surface_sw_up"], 1)
        _, written, _ = self._convert(ds)
        self.assertEqual({_var(w) for w in written},
                         {"rsut_free", "rsut", "so4_load", "cdnc_top",
                          "emi_so2_a", "emi_so2_b", "drydust_x", "uas",
                          "uas_b"})
        # --all-mapped: the mapped names the list does not name come too
        _, written, _ = self._convert(ds, only_listed=False)
        self.assertIn("rsus", {_var(w) for w in written})

    def test_listing_is_per_frequency(self):
        self.assertIn("wb_x", cmor.listed_names(self.conv))
        self.assertNotIn("wb_x", cmor.listed_names(self.conv, "monthly"))
        self.assertIn("wb_x", cmor.listed_names(self.conv, "6hourly"))
        # a name without freqs takes default_freqs
        self.assertIn("so4_load", cmor.listed_names(self.conv, "monthly"))
        self.assertNotIn("so4_load", cmor.listed_names(self.conv, "6hourly"))

    def test_sums_units_and_derived_names(self):
        ds = _stream_frame(
            ["emi_oc", "emi_poa", "clouds.precip_rain", "clouds.precip_snow",
             "convection.precip_conv", "cltmodis", "cosp_sunlit",
             "od550_mode_ns", "od550_mode_ks", "aerocom_clt"], 1)
        td, written, _ = self._convert(ds)
        names = {_var(w) for w in written}
        for n in ("oa_emi", "pr_tot", "fine_od", "cltmodis", "clt"):
            self.assertIn(n, names)
        self.assertEqual(float(self._read(td, written, "oa_emi")["oa_emi"].max()), 2.0)
        self.assertEqual(float(self._read(td, written, "pr_tot")["pr_tot"].max()), 3.0)
        self.assertEqual(float(self._read(td, written, "fine_od")["fine_od"].max()), 2.0)
        # sunlit = 1 so the daytime mean is the value; the factor turns the
        # default percent into a fraction
        got = self._read(td, written, "cltmodis")["cltmodis"]
        self.assertAlmostEqual(float(got.max()), 1.0, places=6)
        self.assertEqual(got.attrs["units"], "1")
        clt = self._read(td, written, "clt")["clt"]
        self.assertEqual(clt.attrs["units"], "%")
        self.assertEqual(float(clt.max()), 100.0)

    def test_sum_needing_all_sources_is_skipped_when_one_is_missing(self):
        ds = _stream_frame(["clouds.precip_rain", "clouds.precip_snow"], 1)
        _, written, _ = self._convert(ds)
        self.assertNotIn("pr_tot", {_var(w) for w in written})

    def test_surface_pm_is_the_lowest_level(self):
        pm = xr.DataArray(
            np.arange(3.0)[None, :, None, None] * np.ones((1, 3, 4, 3)),
            dims=("time", "level", "lon", "lat"))
        td, written, _ = self._convert(xr.Dataset({"aerocom_PM1": pm}))
        self.assertEqual(sorted(_var(w) for w in written), ["pm1_sf"])
        got = xr.open_dataset(td / written[0])["pm1_sf"]
        self.assertEqual(got.dims, ("time", "lon", "lat"))
        self.assertEqual(float(got.max()), 0.0)

    def test_model_field_preferred_over_tool_derivation(self):
        ds = _stream_frame(["aerocom_loadoa", "burden_oc"], 1)
        ds = ds.rename({"burden_oc": "aerocom_burden_oc"})
        ds["aerocom_loadoa"] = ds["aerocom_loadoa"] * 7.0
        td, written, _ = self._convert(ds)
        got = self._read(td, written, "loadoa")["loadoa"]
        self.assertEqual(float(got.max()), 7.0)
        self.assertIn("model field aerocom_loadoa used", got.attrs["comment"])
        # without the model field the sum of the burdens is the fallback
        td, written, _ = self._convert(ds.drop_vars("aerocom_loadoa"))
        got = self._read(td, written, "loadoa")["loadoa"]
        self.assertEqual(float(got.max()), 1.0)
        self.assertIn("derived by the tool", got.attrs["comment"])
        # lowest level: model field vs derivation
        pm = xr.DataArray(np.ones((1, 2, 4, 3)) * np.arange(2.0)[None, :, None, None] + 5,
                          dims=("time", "level", "lon", "lat"))
        ds3 = xr.Dataset({"aerocom_PM1": pm})
        td, written, _ = self._convert(ds3)
        self.assertEqual(float(self._read(td, written, "pm1_sf")["pm1_sf"].max()), 5.0)

    def test_report_line_lists_the_source_notes(self):
        ds = _stream_frame(["aerocom_loadoa", "g_dms"], 1)
        notes = {n: o.note for n, o in cmor._plan(ds, self.conv)[0].items()}
        self.assertIn("model field", notes["loadoa"])

    def test_ratio_from_mean_fluxes_with_a_missing_threshold(self):
        ds = _stream_frame(["radiation.surface_sw_up", "radiation.surface_sw_down",
                            "aerocom_albedo"], 2)
        ds["radiation.surface_sw_down"] = ds["radiation.surface_sw_down"] * 4.0
        ds["radiation.surface_sw_down"][1] = 0.0       # night: no denominator
        td, written, _ = self._convert(ds, only_listed=False)
        alb = self._read(td, written, "alb_x")["alb_x"]
        self.assertAlmostEqual(float(alb.isel(time=0, lat=0, lon=0)), 0.25)
        self.assertTrue(np.isnan(alb.isel(time=1)).all())
        # the model's own albedo is 0 at night: not written under any name
        self.assertNotIn("albedo", {_var(w) for w in written})
        _, w2, _ = self._convert(ds, only_listed=False, member="m01")
        self.assertIn("_m01_", w2[0])

    def test_ratio_without_threshold_and_multi_level_numerator(self):
        ds = _stream_frame(["cdnc3d_unused"], 1).drop_vars("cdnc3d_unused")
        ds["aerocom_cdnc3d"] = _stream_frame(["x"], 1)["x"].expand_dims(
            level=[0, 1]).transpose("time", "level", "lon", "lat") * 6.0
        ds["air_density"] = ds["aerocom_cdnc3d"] * 0 + 2.0
        td, written, _ = self._convert(ds, only_listed=False)
        got = self._read(td, written, "numr_x")["numr_x"]
        self.assertEqual(float(got.max()), 3.0)
        self.assertEqual(got.attrs["units"], "kg-1")

    def test_net_fluxes_and_surface_interface(self):
        ds = _stream_frame(["radiation.surface_sw_down", "radiation.surface_sw_up"], 1)
        ds["radiation.surface_sw_down"] *= 10.0
        # interface field, index 0 = surface; give the levels distinct values
        lev = xr.DataArray(np.arange(3.0)[None, :, None, None] + 1.0
                           + np.zeros((1, 3, 4, 3)),
                           dims=("time", "level_i", "lon", "lat"))
        ds["radiation.sw_flux_up_clear"] = lev * 5.0
        td, written, _ = self._convert(ds)
        got = self._read(td, written, "net_sw")["net_sw"]
        self.assertEqual(float(got.max()), 10.0 - 1.0)
        self.assertIn("positive downward", got.attrs["comment"])
        self.assertEqual(float(self._read(td, written, "sw_up_clear_sf")
                               ["sw_up_clear_sf"].max()), 5.0)

    def test_histogram_alias_is_a_second_file(self):
        ds = _stream_frame([f"lwpreffmodis.{i}" for i in range(56)], 1)
        ds["cosp_sunlit"] = ds["lwpreffmodis.0"] * 0 + 1.0
        td, written, _ = self._convert(ds, only_listed=False)
        f = [w for w in written if "_lwp_reff_alias_" in w][0]
        got = xr.open_dataset(td / f)
        self.assertEqual(got["lwp_reff_alias"].attrs["units"], "%")
        self.assertEqual(got.sizes["lwp"], 7)
        self.assertEqual(got.sizes["effectiveRadiusLiq"], 8)
        self.assertTrue(any("_lwpreffmodis_" in w for w in written))

    def test_dry_deposition_proper_preferred_and_labelled(self):
        ds = _stream_frame(["dry_du", "turb_dry_du", "dry_so4", "sed_oc",
                            "sed_poa"], 1)
        ds["turb_dry_du"] = ds["turb_dry_du"] * 0.5
        td, written, _ = self._convert(ds, only_listed=False)
        du = self._read(td, written, "drydust_x")["drydust_x"]
        self.assertEqual(float(du.max()), 0.5)
        self.assertIn("turb_dry_du used", du.attrs["comment"])
        self.assertNotIn("sedimentation + turbulent dry deposition", du.attrs["comment"])
        # a default-name caveat stays on the default name
        so4 = self._read(td, written, "dryso4")["dryso4"]
        self.assertIn("sedimentation + turbulent", so4.attrs["comment"])
        self.assertEqual(float(self._read(td, written, "sed_oa")["sed_oa"].max()), 2.0)

    def test_convention_caveats_and_tool_caveats(self):
        ds = _stream_frame(["emi_oc", "aerocom_wbase"], 1)
        td, written, _ = self._convert(ds, only_listed=False)
        self.assertIn("synthetic caveat text",
                      self._read(td, written, "oa_emi")["oa_emi"].attrs["comment"])
        # ``wb_x`` is the renamed default name ``wbase``: the tool's caveat is
        # keyed by the default name, so it does not follow a rename
        self.assertNotIn("Note", self._read(td, written, "wb_x")["wb_x"]
                         .attrs["comment"])
        # built-in conventions: the tool's caveats follow the default name
        td2 = pathlib.Path(tempfile.mkdtemp())
        w2, _ = convert(ds, "JCM-t", "X", "2010", "monthly", td2,
                        convention="aerocom4")
        f = [w for w in w2 if "_wbase_" in w][0]
        self.assertIn("NOT the activation updraft",
                      xr.open_dataset(td2 / f)["wbase"].attrs["comment"])
        # the plain aerocom form keeps single-file output free of notes
        w3, _ = convert(ds, "JCM-t", "X", "2010", "monthly", td2,
                        convention="aerocom")
        f = [w for w in w3 if "_wbase_" in w][0]
        self.assertNotIn("Note", xr.open_dataset(td2 / f)["wbase"].attrs["comment"])

    def test_rename_onto_a_default_name_supersedes_it(self):
        rep = cmor.field_report(["aerocom_iwp", "aerocom_clivi", "geopotential",
                                 "height_full", "cosp_sunlit"], self.conv)
        # iwp is renamed to clivi; the later table row (aerocom_clivi) wins
        self.assertTrue(rep["aerocom_iwp"].startswith("superseded"), rep)
        self.assertEqual(rep["aerocom_clivi"], "-> clivi")
        self.assertEqual(rep["height_full"], "-> zfull_x")
        self.assertNotIn("UNMAPPED", rep.values())


class ConventionValidationTest(unittest.TestCase):
    """Malformed convention files are refused, naming the key."""

    def _err(self, text):
        with self.assertRaises(cmor.ConventionError) as cm:
            cmor.load_convention(_write_convention(text))
        return str(cm.exception)

    def test_a_valid_minimal_file_and_the_empty_file(self):
        conv = cmor.load_convention(_write_convention("filename: 'x_{var}.nc'\n"))
        self.assertEqual(conv["renames"], {})
        self.assertEqual(cmor.load_convention(_write_convention(""))["filename"],
                         cmor._FORM_AEROCOM)

    def test_unknown_keys(self):
        self.assertIn("frobnicate", self._err("frobnicate: 1\n"))
        self.assertIn("sums.x.source", self._err(
            "sums:\n  x: {source: [a], units: u, vert: Column}\n"))

    def test_malformed_recipes_name_their_key(self):
        self.assertIn("sums.x", self._err("sums:\n  x: {sources: [a], vert: Column}\n"))
        self.assertIn("sums.x.vert", self._err(
            "sums:\n  x: {sources: [a], units: u, vert: Everywhere}\n"))
        self.assertIn("ratios.r.eps", self._err(
            "ratios:\n  r: {num: a, den: b, units: u, vert: Column, eps: -1}\n"))
        self.assertIn("renames.a", self._err("renames:\n  a: 3\n"))
        self.assertIn("units.c.factor", self._err(
            "units:\n  c: {units: u, factor: fast}\n"))
        self.assertIn("variables[1]", self._err(
            "variables:\n  - {name: a}\n  - {nom: b}\n"))
        self.assertIn("variables[0].freqs", self._err(
            "variables:\n  - {name: a, freqs: []}\n"))
        self.assertIn("only_listed", self._err("only_listed: true\n"))
        self.assertIn("only_listed", self._err("only_listed: 3\n"))
        self.assertIn("hist_aliases.h", self._err("hist_aliases:\n  h: h\n"))
        self.assertIn("variables", self._err("variables: {a: 1}\n"))

    def test_colliding_names_are_errors(self):
        self.assertIn("also a target of renames.a", self._err(
            "renames:\n  a: z\n  b: [y, z]\n"))
        self.assertIn("also created by sums.s", self._err(
            "sums:\n  s: {sources: [a], units: u, vert: Column}\n"
            "ratios:\n  s: {num: a, den: b, units: u, vert: Column}\n"))
        self.assertIn("also created by lowest.l", self._err(
            "lowest:\n  l: {source: a, units: u, vert: Surface}\n"
            "hist_aliases:\n  h: l\n"))
        self.assertIn("lists the same name twice", self._err("renames:\n  a: [z, z]\n"))
        self.assertIn("duplicate name", self._err(
            "variables:\n  - {name: a}\n  - {name: a, freqs: [monthly]}\n"))

    def test_file_name_template(self):
        self.assertIn("{nonsense}", self._err("filename: 'x_{var}_{nonsense}.nc'\n"))
        self.assertIn("{var}", self._err("filename: 'x_{model}.nc'\n"))
        self.assertIn(".nc", self._err("filename: 'x_{var}.txt'\n"))
        self.assertIn("[...]", self._err("filename: 'x_[{var}.nc'\n"))
        self.assertIn("format specifier", self._err("filename: 'x_{var:>5}.nc'\n"))

    def test_member_pattern_and_default(self):
        self.assertIn("member_default", self._err(
            "member_pattern: 'ens\\d{3}'\nmember_default: e1\n"))
        self.assertIn("member_pattern", self._err("member_pattern: '('\n"))

    def test_unreadable_and_non_mapping_files(self):
        with self.assertRaises(cmor.ConventionError):
            cmor.load_convention(pathlib.Path(tempfile.mkdtemp()) / "none.yaml")
        self.assertIn("mapping", self._err("- a\n- b\n"))

    def test_unknown_builtin_name_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "unknown convention"):
            cmor._resolve_convention("nope")


class BranchFieldsTest(unittest.TestCase):
    """Default names and fallbacks of the CCN, aerosol and cloud fields."""

    def _go(self, ds, convention="aerocom4", freq="monthly"):
        td = pathlib.Path(tempfile.mkdtemp())
        written, skipped = convert(ds, "JCM-t", "EXP", "2010", freq, td,
                                   convention=convention)
        return td, written, skipped

    @staticmethod
    def _name(filename):
        return "_".join(filename.split("_")[3:-3])

    def _var(self, td, written, name):
        f = [w for w in written if self._name(w) == name][0]
        return xr.open_dataset(td / f)

    def test_ccn_and_number_names(self):
        names = ["aerocom_ccn01", "aerocom_ccn03sf", "aerocom_ccn01bl",
                 "aerocom_ccn03vi", "aerocom_conccn30_50sf",
                 "aerocom_conccn150vi"]
        _, written, _ = self._go(_stream_frame(names, 1))
        self.assertEqual(sorted(self._name(w) for w in written),
                         sorted(["ccn01", "ccn03sf", "ccn0.1bl", "colccn.3",
                                 "conccn150vi", "conccn30_50sf"]))
        self.assertTrue(any("_ccn0.1bl_CustomLevel_" in w for w in written))

    def test_aerosol_names_units_and_gas_tracers(self):
        ds = _stream_frame(
            ["aerocom_od550aer_fine", "aerocom_ang440670aer", "aerocom_so4sf",
             "aerocom_bcsf", "aerocom_pm2p5sf", "aerocom_loadoa",
             "aerocom_loadaerh2o", "aerocom_mmrso4", "aerocom_mmraerh2o",
             "g_dms", "g_so2", "sed_so4", "sed_du"], 1)
        td, written, _ = self._go(ds)
        names = sorted(self._name(w) for w in written)
        self.assertEqual(names, sorted([
            "od550aer_fine", "angstrm440_670", "so4sf", "bcsf", "pm2p5sf",
            "loadoa", "loadaerh2o", "mmrso4", "mmraerh2o", "mmrdms", "mmrso2",
            "sedso4", "seddust"]))
        self.assertEqual(self._var(td, written, "mmrdms")["mmrdms"]
                         .attrs["units"], "kg kg-1")

    def test_height_stack_is_one_customlevel_file(self):
        heights = (20, 200, 500, 1000, 2000, 3500, 6000, 10000)
        ds = _stream_frame([f"aerocom_ec355aer_{h}m" for h in heights], 2)
        for i, h in enumerate(heights):
            ds[f"aerocom_ec355aer_{h}m"] = ds[f"aerocom_ec355aer_{h}m"] + 100 * i
        td, written, skipped = self._go(ds, freq="6hourly")
        self.assertEqual([self._name(w) for w in written], ["ec355aer"])
        self.assertIn("_ec355aer_CustomLevel_2010_6hourly.nc", written[0])
        got = xr.open_dataset(td / written[0])["ec355aer"]
        self.assertEqual(set(got.dims), {"time", "height", "lat", "lon"})
        self.assertEqual(list(got.height.values), list(map(float, heights)))
        self.assertEqual(float(got.isel(height=3, time=0, lat=0, lon=0)), 301.0)
        self.assertEqual(skipped, [])
        # the 3-D field wins when a run has both
        ds["ec355aer"] = _stream_frame(["x"], 2)["x"]
        ds["ec355aer"] = ds["ec355aer"].expand_dims(level=[0, 1]).transpose(
            "time", "level", "lon", "lat")
        _, written, _ = self._go(ds)
        self.assertIn("_ec355aer_ModelLevel_", written[0])

    def test_cloud_fields_and_preferences(self):
        ds = _stream_frame(["aerocom_lts", "aerocom_lts1000", "aerocom_prcr",
                            "aerocom_prc_rain", "aerocom_cbh",
                            "aerocom_n_liq_layer", "aerocom_wbase"], 2)
        ds["aerocom_lts"] += 10.0
        ds["aerocom_prcr"] += 10.0
        ds["aerocom_n_liq_layer"] = ds["aerocom_n_liq_layer"] * 0 + \
            xr.DataArray([0.0, 2.0], dims="time")
        td, written, _ = self._go(ds)
        # the later table row wins for the same name
        self.assertEqual(float(self._var(td, written, "lts")["lts"].max()), 2.0)
        self.assertEqual(float(self._var(td, written, "prcr")["prcr"].max()), 2.0)
        cbh = self._var(td, written, "cbh")["cbh"]
        self.assertTrue(np.isnan(cbh.isel(time=0)).all())
        self.assertEqual(float(cbh.isel(time=1, lat=0, lon=0)), 2.0)
        wb = self._var(td, written, "wbase")["wbase"]
        self.assertIn("NOT the activation updraft", wb.attrs["comment"])

    def test_sftlf_percent_wa_and_number_mixing_ratios(self):
        ds = _stream_frame(["surface_exchange.tile_fraction.2"], 1)
        ds["surface_exchange.tile_fraction.2"] *= 0.25
        ds = ds.merge(_stream_frame(["qnc", "qni"], 1))
        td, written, _ = self._go(ds)
        self.assertEqual(float(self._var(td, written, "sftlf")["sftlf"].max()), 25.0)
        self.assertEqual(self._var(td, written, "nmrcdnc")["nmrcdnc"]
                         .attrs["units"], "kg-1")
        # snapshot-style underscored name
        _, w3, _ = self._go(_stream_frame(["surface_exchange_tile_fraction_2"], 1))
        self.assertEqual([self._name(w) for w in w3], ["sftlf"])

    def test_albedo_of_the_night_zero_field_is_not_written(self):
        ds = _stream_frame(["radiation.surface_sw_up", "aerocom_albedo"], 2)
        _, written, _ = self._go(ds)
        self.assertNotIn("albedo", [self._name(w) for w in written])

    def test_tautmodis_is_deweighted_by_total_cover(self):
        # two steps: cover 0.5 and 0.25, in-cloud tau 4 and 8; the field is
        # stored pre-weighted (cover * tau) and its mean divided by the cover mean
        cover, tau = [0.5, 0.25], [4.0, 8.0]
        ds = _mean_frame({"cltmodis": cover, "cosp_sunlit": [1.0, 1.0],
                          "tautmodis": [c * t for c, t in zip(cover, tau)]})
        td, written, _ = self._go(ds)
        got = float(self._var(td, written, "tautmodis")["tautmodis"].values.flat[0])
        # mean(cover * tau) / mean(cover) = 2.0 / 0.375
        self.assertAlmostEqual(got, 2.0 / 0.375, places=5)

    def test_clmodisice_histogram_is_reassembled(self):
        ds = _stream_frame([f"clmodisice.{i}" for i in range(49)], 1)
        ds["cosp_sunlit"] = ds["clmodisice.0"] * 0 + 1.0
        td, written, _ = self._go(ds)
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
        self.conv = cmor.load_convention(_write_convention())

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

    def test_every_hours_subsample_and_member_in_the_file_name(self):
        out = self.tmp / "o"
        cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "EXP", 2010,
                         out, convention=self.conv, simulation="PD",
                         member="m01", every_hours=6)
        f = out / "syn_JCM-t_EXP_m01_PD_od550aer_Column_2010_6hourly.nc"
        got = xr.open_dataset(f)
        self.assertTrue(set(got.time.dt.hour.values) <= {0, 6, 12, 18})
        self.assertEqual(got.sizes["time"], 7)
        self.assertEqual(got.attrs["ensemble_id"], "m01")
        # the convention's vert_words: no TOA word in the file name
        self.assertTrue((out / ("syn_JCM-t_EXP_m01_PD_rsut_Column_2010_"
                                "6hourly.nc")).exists())
        # a frequency the list never names is refused
        with self.assertRaisesRegex(SystemExit, "6hourly, monthly only"):
            cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "EXP",
                             2010, out, convention=self.conv, simulation="PD")

    def test_every_hours_words_and_refusals(self):
        self.assertEqual(cmor._freq_word("snapshots", None), "3hourly")
        self.assertEqual(cmor._freq_word("snapshots", 3), "3hourly")
        self.assertEqual(cmor._freq_word("snapshots", 12), "12hourly")
        self.assertEqual(cmor._freq_word("snapshots", 1), "hourly")
        self.assertEqual(cmor._freq_word("snapshots", 24), "daily")
        self.assertEqual(cmor._freq_word("monthly", None), "monthly")
        with self.assertRaisesRegex(SystemExit, "divide 24"):
            cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "X", 2010,
                             self.tmp / "o", every_hours=5)
        with self.assertRaisesRegex(SystemExit, "snapshots"):
            cmor.convert_run(self.run / "r", "monthly", "JCM-t", "X", 2010,
                             self.tmp / "o", every_hours=6)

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
        self.assertIn("_burden_so4_", "".join(rep.written))

    def test_not_produced_report_lists_what_the_stream_lacks(self):
        rep = cmor.convert_run(self.run / "r", "monthly", "JCM-t", "EXP", 2010,
                               self.tmp / "o", convention=self.conv,
                               simulation="PD")
        # listed at monthly (explicitly or by default_freqs) and not produced
        self.assertIn("never_made", rep.not_produced)
        self.assertIn("lwp_reff_alias", rep.not_produced)
        self.assertNotIn("rsut", rep.not_produced)
        # ``wb_x`` is listed at 6hourly only: not expected from the monthly stream
        self.assertNotIn("wb_x", rep.not_produced)
        rep = cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "EXP", 2010,
                               self.tmp / "o2", convention=self.conv,
                               simulation="PD", every_hours=6)
        self.assertIn("wb_x", rep.not_produced)
        self.assertNotIn("never_made", rep.not_produced)    # monthly only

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

    def test_all_mapped_keeps_unlisted_variables_in_whole_run_mode(self):
        d = {}
        for kw, sub in ((dict(), "p"), (dict(only_listed=False), "a")):
            out = self.tmp / sub
            cmor.convert_run(self.run / "r", "monthly", "JCM-t", "EXP", 2010,
                             out, convention=self.conv, simulation="PD", **kw)
            d[sub] = {f.name for f in out.glob("*.nc")}
        self.assertLess(d["p"], d["a"])
        single = self.tmp / "s"
        ds = xr.open_dataset(self.run / "r_monthly_2010-01.nc", decode_times=False)
        written, _ = cmor.convert(ds, "JCM-t", "EXP", "2010", "monthly", single,
                                  convention=self.conv, simulation="PD",
                                  member="m00", only_listed=False)
        self.assertEqual({w.replace("_2010_monthly", "") for w in written},
                         {n.replace("_2010_monthly", "") for n in d["a"]})

    def test_wrong_year_bad_member_and_missing_simulation_are_refused(self):
        with self.assertRaises(SystemExit):
            cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "X", 1999,
                             self.tmp / "o")
        with self.assertRaisesRegex(SystemExit, "member"):
            cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "X", 2010,
                             self.tmp / "o", convention=self.conv,
                             simulation="PD", member="m1", every_hours=6)
        with self.assertRaisesRegex(SystemExit, "simulation"):
            cmor.convert_run(self.run / "r", "snapshots", "JCM-t", "X", 2010,
                             self.tmp / "o", convention=self.conv,
                             every_hours=6)

    def test_command_line_with_a_convention_file(self):
        path = _write_convention()
        out = self.tmp / "cli"
        with contextlib.redirect_stdout(io.StringIO()) as so:
            rc = cmor.main(["--run-prefix", str(self.run / "r"), "--stream",
                            "monthly", "--year", "2010", "--model", "JCM-t",
                            "--experiment", "EXP", "--simulation", "PD",
                            "--convention-file", str(path), "--out", str(out)])
        self.assertEqual(rc, 0)
        self.assertTrue((out / "syn_JCM-t_EXP_m00_PD_rsut_Column_2010_monthly.nc")
                        .exists())
        text = so.getvalue()
        self.assertIn("protocol variable(s) not produced", text)
        self.assertIn("never_made (the model has no such field)", text)
        # single-file mode through the same option, with the 6-hourly word
        single = self.tmp / "single.nc"
        xr.open_dataset(self.run / "r_monthly_2010-01.nc", decode_times=False
                        ).to_netcdf(single)
        with contextlib.redirect_stdout(io.StringIO()):
            rc = cmor.main([str(single), "--period", "2010", "--freq", "6hourly",
                            "--model", "JCM-t", "--experiment", "EXP",
                            "--simulation", "PD", "--member", "m02",
                            "--convention-file", str(path),
                            "--out", str(self.tmp / "cli1")])
        self.assertTrue((self.tmp / "cli1" /
                         "syn_JCM-t_EXP_m02_PD_rsut_Column_2010_6hourly.nc").exists())
        # a bad file is a one-line error naming the key, not a traceback
        bad = _write_convention("renames:\n  a: 3\n")
        with self.assertRaisesRegex(SystemExit, "renames.a"):
            cmor.main([str(single), "--period", "2010", "--model", "JCM-t",
                       "--experiment", "EXP", "--convention-file", str(bad)])
        # member and simulation containing an underscore are refused in run mode
        with self.assertRaisesRegex(SystemExit, "--member"):
            cmor.main(["--run-prefix", str(self.run / "r"), "--stream", "monthly",
                       "--year", "2010", "--model", "JCM-t", "--experiment", "EXP",
                       "--member", "m_1", "--out", str(self.tmp / "cli2")])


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
                             convention="aerocom4", flip_levels=True)
            else:
                run = tmp / "run"
                run.mkdir()
                d = self._ds()
                d["time_bounds"] = (("time", "bounds"), np.array(
                    [[np.datetime64("2010-01-01"), np.datetime64("2010-02-01")]]))
                d["time"].attrs["bounds"] = "time_bounds"
                d.to_netcdf(run / "r_monthly_2010-01.nc")
                cmor.convert_run(run / "r", "monthly", "JCM-t", "X", 2010,
                                 tmp / "o", convention="aerocom4",
                                 flip_levels=True)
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
