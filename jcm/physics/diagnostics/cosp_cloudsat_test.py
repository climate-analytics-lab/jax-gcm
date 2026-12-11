"""Tests for the CloudSat COSP diagnostic hook.

Needs the optional ``cosp`` extra (jax-cosp, ``requires_extra("cosp")``):
skipped without it, and run by the ``extras-tests`` CI job, which installs it.
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jcm.forcing import ForcingData
from jcm.physics.aerosol.aerosol_types import AerosolData
from jcm.physics.clouds.cloud_data import CloudData
from jcm.physics.convection.tiedtke_nordeng.types import ConvectionData
from jcm.physics.diagnostics.moist_air_state import MoistAirColumnState
from jcm.physics_interface import PhysicsState
from jcm.terrain import TerrainData
from jcm.utils import get_coords

pytestmark = pytest.mark.requires_extra("cosp")

# T21 is the smallest supported grid; the term runs column-vectorized.
NLEV, NLAT, NLON = 10, 64, 32
NCOLS = NLAT * NLON


def _setup():
    """Column-vectorized state with a raining warm cloud in half the columns."""
    coords = get_coords(np.linspace(0, 1, NLEV + 1), nodal_shape=(NLAT, NLON))
    terrain = TerrainData.aquaplanet(coords)
    forcing = ForcingData.zeros((NLAT, NLON))

    temperature = jnp.broadcast_to(
        jnp.linspace(210.0, 290.0, NLEV)[:, None], (NLEV, NCOLS))
    q = 0.8 * 6.11e2 * 0.622 / 1e5 * jnp.exp(
        17.27 * (temperature - 273.15) / (temperature - 35.85))
    state = PhysicsState.zeros(
        (NLEV, NCOLS),
        temperature=temperature,
        specific_humidity=q,
        geopotential=jnp.broadcast_to(
            9.81 * jnp.linspace(18000.0, 100.0, NLEV)[:, None], (NLEV, NCOLS)),
        normalized_surface_pressure=jnp.ones((NCOLS,)),
    )

    prep = MoistAirColumnState()
    prep.cache_coords(coords)
    _, diagnostics = prep(state, {"_dt_seconds": 900.0}, forcing, terrain)

    # A warm liquid cloud (levels 7-8, T > 273 K) raining to the surface in
    # the even columns; ice cloud aloft (levels 3-4) in column 0 only.
    clouds = CloudData.zeros((NCOLS,), NLEV)
    cf = np.zeros((NLEV, NCOLS))
    qc = np.zeros((NLEV, NCOLS))
    qi = np.zeros((NLEV, NCOLS))
    rain = np.zeros((NLEV, NCOLS))
    cols = np.arange(0, NCOLS, 2)
    cf[7:9, cols] = 0.7
    qc[7:9, cols] = 4e-4
    rain[7:, cols] = 4e-4  # kg m-2 s-1 below cloud base
    cf[3:5, 0] = 0.6
    qi[3:5, 0] = 1e-4
    clouds = clouds.copy(cloud_fraction=jnp.asarray(cf), qc=jnp.asarray(qc),
                         qi=jnp.asarray(qi), rain_flux=jnp.asarray(rain),
                         snow_flux=jnp.zeros((NLEV, NCOLS)),
                         precip_rain=jnp.asarray(rain[-1]))
    convection = ConvectionData.zeros((NCOLS,), NLEV)
    # Keep ``thermo_run`` consistent with the seeded CloudData. In the real
    # model these agree by construction — CloudData holds the STEP-START
    # condensate and ``thermo_run`` the post-microphysics values, and the
    # simulators read the latter. A fixture that seeds only CloudData would
    # hand the simulators a cloud-free thermo_run and quietly test the old
    # (stale-condensate) behaviour.
    tr = diagnostics.get("thermo_run")
    if tr is not None:
        diagnostics = {**diagnostics,
                       "thermo_run": {**tr, "qc": jnp.asarray(qc),
                                      "qi": jnp.asarray(qi)}}
    # The ECHAM compositions always carry an aerosol struct; its Twomey
    # factor scales the 1-moment droplet number the radii are formed from.
    diagnostics = {**diagnostics, "clouds": clouds, "convection": convection,
                   "aerosol": AerosolData.zeros((NCOLS,), NLEV)}
    return state, diagnostics, forcing, terrain


class CloudsatCospTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from jcm.physics.diagnostics.cosp_cloudsat import CloudsatCosp

        cls.term = CloudsatCosp(ncolumns=20, seed=1)
        cls.setup = _setup()

    def test_outputs_shapes_and_ranges(self):
        state, diagnostics, forcing, terrain = self.setup
        tend, diag = self.term(state, diagnostics, forcing, terrain)
        for key in ("cosp_warm_rain", "cosp_cold_rain", "cosp_warm_drizzle",
                    "cosp_cold_drizzle", "cosp_pia"):
            self.assertEqual(diag[key].shape, (NCOLS,), key)
            self.assertTrue(bool(jnp.isfinite(diag[key]).all()), key)
        self.assertEqual(diag["cosp_precip_cover"].shape, (NCOLS, 10))
        frac = np.stack([np.asarray(diag[k]) for k in (
            "cosp_warm_rain", "cosp_cold_rain", "cosp_warm_drizzle",
            "cosp_cold_drizzle")])
        self.assertTrue(((frac >= 0) & (frac <= 1)).all())
        # Zero physics tendency: this is a pure diagnostic.
        self.assertEqual(float(jnp.abs(tend.temperature).max()), 0.0)

    def test_warm_rain_detected_in_raining_columns(self):
        state, diagnostics, forcing, terrain = self.setup
        _, diag = self.term(state, diagnostics, forcing, terrain)
        rainy = np.asarray(diag["cosp_warm_rain"]
                           + diag["cosp_warm_drizzle"]
                           + diag["cosp_cold_rain"]
                           + diag["cosp_cold_drizzle"])
        # Even columns rain; odd columns are clear.
        self.assertTrue((rainy[np.arange(2, NCOLS, 2)] > 0).all(), rainy)
        self.assertTrue((rainy[1::2] == 0).all(), rainy)

    def test_refuses_a_convection_record_without_its_condensate(self):
        """Without convective condensate the radar would see convection as clear."""
        from types import SimpleNamespace
        state, diagnostics, forcing, terrain = self.setup
        diagnostics = {**diagnostics, "convection": SimpleNamespace(
            precip_conv=jnp.zeros(NCOLS), precip_conv_snow=jnp.zeros(NCOLS))}
        with self.assertRaisesRegex(ValueError, "qc_conv"):
            self.term(state, diagnostics, forcing, terrain)

    def test_jit(self):
        state, diagnostics, forcing, terrain = self.setup

        @jax.jit
        def run(s):
            _, d = self.term(s, diagnostics, forcing, terrain)
            return d["cosp_warm_rain"]

        out = run(state)
        self.assertTrue(bool(jnp.isfinite(out).all()))


class FactoryWiringTest(unittest.TestCase):
    def test_enable_cosp_adds_term_after_microphysics(self):
        from jcm.physics.echam.echam_terms import echam_physics

        physics = echam_physics(enable_cosp=True, checkpoint_terms=False)
        names = [t.name for t in physics.terms]
        self.assertIn("cloudsat_cosp", names)
        self.assertGreater(names.index("cloudsat_cosp"),
                           names.index("echam_1m_microphysics"))

    def test_disabled_by_default(self):
        from jcm.physics.echam.echam_terms import echam_physics

        physics = echam_physics(checkpoint_terms=False)
        self.assertNotIn("cloudsat_cosp", [t.name for t in physics.terms])


if __name__ == "__main__":
    unittest.main()


class CalipsoModisTest(unittest.TestCase):
    """CALIPSO and MODIS run on the radar's SCOPS realization."""

    @classmethod
    def setUpClass(cls):
        cls.setup = _setup()

    def _run(self, **kw):
        from jcm.physics.diagnostics.cosp_cloudsat import CloudsatCosp
        term = CloudsatCosp(ncolumns=20, seed=1, **kw)
        state, diagnostics, forcing, terrain = self.setup
        return term(state, diagnostics, forcing, terrain)[1]

    def test_simulators_use_post_microphysics_condensate(self):
        """The simulators must read ``thermo_run`` qc/qi, not the step-start
        CloudData values.

        CloudData holds the condensate as it was at the START of the step:
        microphysics returns its effect as a tendency (operator splitting),
        so the struct is stale by the time this diagnostic runs. Reading it
        makes every satellite product disagree with the saved tracer state
        whenever microphysics is active — which is essentially always.

        Here the two are driven APART deliberately: thermo_run is emptied
        while CloudData keeps its cloud. A simulator reading CloudData would
        still report cloud; one reading thermo_run correctly reports none.
        """
        state, diagnostics, forcing, terrain = self.setup
        tr = diagnostics.get("thermo_run")
        self.assertIsNotNone(tr, "fixture must carry thermo_run")
        emptied = {**diagnostics,
                   "thermo_run": {**tr,
                                  "qc": jnp.zeros_like(tr["qc"]),
                                  "qi": jnp.zeros_like(tr["qi"])}}
        from jcm.physics.diagnostics.cosp_cloudsat import CloudsatCosp
        term = CloudsatCosp(ncolumns=20, seed=1, enable_calipso=True,
                            enable_modis=True)
        out = term(state, emptied, forcing, terrain)[1]
        # CloudData still has cloud; thermo_run does not. Post-microphysics
        # wins, so the retrievals must be empty.
        self.assertEqual(float(np.asarray(out["cltcalipso"]).max()), 0.0)
        self.assertEqual(float(np.asarray(out["cltmodis"]).max()), 0.0)
        # ...and with thermo_run carrying the cloud, they are not.
        full = term(state, diagnostics, forcing, terrain)[1]
        self.assertGreater(float(np.asarray(full["cltcalipso"]).max()), 0.0)

    def test_calipso_layered_cover_is_a_fraction(self):
        diag = self._run(enable_calipso=True)
        for key in ("cltcalipso", "cllcalipso", "clmcalipso", "clhcalipso"):
            arr = np.asarray(diag[key])
            self.assertEqual(arr.shape, (NCOLS,), key)
            self.assertTrue(np.isfinite(arr).all(), key)
            # jcosp reports percent; the term converts to a [0,1] fraction.
            self.assertGreaterEqual(arr.min(), -1e-6, key)
            self.assertLessEqual(arr.max(), 1.0 + 1e-6, key)

    def test_calipso_sees_the_seeded_cloud(self):
        """The fixture has cloud, so total lidar cover must be non-zero."""
        diag = self._run(enable_calipso=True)
        self.assertGreater(float(np.asarray(diag["cltcalipso"]).max()), 0.0)

    def test_covers_respond_to_the_cloud_fraction(self):
        """The simulated covers have a derivative in the model cloud fraction.

        A cover is a count of subcolumns, so it is piecewise constant in the
        cloud fraction SCOPS sampled them from; its derivative comes from
        jcosp's subcolumn weight alone. The joint driver applies that weight
        to MODIS itself. The CALIPSO path runs the column stage here, and
        has to pass it on: without it ``cltcalipso`` keeps its value and its
        derivative is exactly zero.

        The fixture makes the derivative known. Its cloud decks are thick
        enough for both instruments to detect every cloudy subcolumn, so
        the expected cover is the deck's cloud fraction, and its derivative
        in a scaling of that fraction is the cover itself.
        """
        from jcm.physics.diagnostics.cosp_cloudsat import CloudsatCosp
        term = CloudsatCosp(ncolumns=20, seed=1, enable_calipso=True,
                            enable_modis=True)
        state, diagnostics, forcing, terrain = self.setup
        clouds = diagnostics["clouds"]
        keys = ("cltcalipso", "cllcalipso", "cltmodis")

        def covers(scale):
            scaled = clouds.copy(cloud_fraction=clouds.cloud_fraction * scale)
            out = term(state, {**diagnostics, "clouds": scaled},
                       forcing, terrain)[1]
            return {k: jnp.mean(out[k]) for k in keys}

        value, tangent = jax.jvp(covers, (1.0,), (1.0,))
        for key in keys:
            cover = float(value[key])
            self.assertGreater(cover, 0.3, key)
            # Sampling noise of 20 subcolumns in each of 512 cloudy columns
            # is about 1 % of the derivative.
            self.assertAlmostEqual(float(tangent[key]), cover,
                                   delta=0.05 * cover, msg=key)
            # Reverse mode is the adjoint of forward mode.
            grad = jax.grad(lambda s, k=key: covers(s)[k])(1.0)
            np.testing.assert_allclose(float(grad), float(tangent[key]),
                                       rtol=1e-4, err_msg=key)

    def test_radii_follow_the_condensate_not_the_radiation(self):
        """The simulators form radii from the condensate they read.

        ``clouds.r_eff_*`` are the radiation's radii: formed from the
        step-start condensate before the microphysics ran, so 0 in a layer
        the microphysics filled after the solve. ``lidar_optics`` reads a
        radius <= 0 as "class absent" and the MODIS optical depth floors it
        at 1 nm, so either would misreport that layer. The fixture's
        ``clouds.r_eff_*`` are 0 everywhere while ``thermo_run`` holds the
        cloud; the lidar must still see it, and nothing may depend on the
        radiation's radii.
        """
        from jcm.physics.diagnostics.cosp_cloudsat import CloudsatCosp
        state, diagnostics, forcing, terrain = self.setup
        clouds = diagnostics["clouds"]
        self.assertEqual(float(jnp.abs(clouds.r_eff_liq).max()), 0.0)
        term = CloudsatCosp(ncolumns=20, seed=1, enable_calipso=True,
                            enable_modis=True)
        zero = term(state, diagnostics, forcing, terrain)[1]
        self.assertGreater(float(np.asarray(zero["cltcalipso"]).max()), 0.0)
        other = {**diagnostics, "clouds": clouds.copy(
            r_eff_liq=jnp.full_like(clouds.r_eff_liq, 20.0),
            r_eff_ice=jnp.full_like(clouds.r_eff_ice, 60.0))}
        moved = term(state, other, forcing, terrain)[1]
        for key in ("cltcalipso", "cltmodis", "tauwmodis", "reffclwmodis",
                    "cosp_warm_rain"):
            np.testing.assert_array_equal(
                np.asarray(zero[key]), np.asarray(moved[key]),
                err_msg=f"{key} depends on the radiation's radii")

    def test_modis_outputs_are_finite_and_physical(self):
        diag = self._run(enable_modis=True)
        for key in ("cltmodis", "clwmodis", "climodis"):
            arr = np.asarray(diag[key])
            self.assertEqual(arr.shape, (NCOLS,), key)
            self.assertGreaterEqual(arr.min(), -1e-6, key)
            self.assertLessEqual(arr.max(), 1.0 + 1e-6, key)
        for key in ("tauwmodis", "tauimodis", "reffclwmodis", "reffclimodis",
                    "lwpmodis", "iwpmodis"):
            arr = np.asarray(diag[key])
            self.assertTrue(np.isfinite(arr).all(), key)
            self.assertGreaterEqual(arr.min(), -1e-9, key)

    def test_cloud_cci_water_paths(self):
        """``lwpcci``/``iwpcci``: all-sky paths under Cloud_cci's rules.

        Cloud_cci's liquid conversion equals MODIS's and its two-phase rule
        calls liquid every subcolumn MODIS does (cloud-top liquid share above
        0.5 against at least 0.7), so the all-sky liquid path can only gain
        on ``lwpmodis`` (itself stored cloud-fraction-weighted, i.e.
        all-sky). With no radiation diagnostic every point counts as day.
        """
        diag = self._run(enable_modis=True)
        lwp, iwp = np.asarray(diag["lwpcci"]), np.asarray(diag["iwpcci"])
        for key, arr in (("lwpcci", lwp), ("iwpcci", iwp)):
            self.assertEqual(arr.shape, (NCOLS,), key)
            self.assertTrue(np.isfinite(arr).all(), key)
            self.assertGreaterEqual(arr.min(), 0.0, key)
        np.testing.assert_array_equal(np.asarray(diag["cosp_sunlit_cci"]), 1.0)
        self.assertTrue(
            (lwp >= np.asarray(diag["lwpmodis"]) * (1 - 1e-5)).all())
        # The fixture's liquid cloud sits in the even columns and its only
        # ice in column 0.
        self.assertGreater(lwp[2::2].min(), 0.0)
        np.testing.assert_array_equal(lwp[1::2], 0.0)
        np.testing.assert_array_equal(iwp[1:], 0.0)
        self.assertNotIn("lwpcci", self._run())

    def test_cloud_cci_daylight_is_narrower_than_sunlit(self):
        """CC4CL retrieves below a solar zenith angle of 80 degrees only.

        A sun 5 degrees above the horizon is day for MODIS/ISCCP
        (``cosp_sunlit``) and not for Cloud_cci: its paths are zero there and
        its own companion says so, while a high sun leaves them untouched.
        """
        from types import SimpleNamespace
        from jcm.physics.diagnostics.cosp_cloudsat import CloudsatCosp
        state, diagnostics, forcing, terrain = self.setup
        cos_zenith = np.full((NCOLS,), 0.6)
        cos_zenith[0:4] = np.cos(np.deg2rad(85.0))
        cos_zenith[4:6] = -0.2
        term = CloudsatCosp(ncolumns=20, seed=1, enable_modis=True)
        lit = term(state, diagnostics, forcing, terrain)[1]
        diag = term(state, {**diagnostics, "radiation": SimpleNamespace(
            cos_zenith=jnp.asarray(cos_zenith))}, forcing, terrain)[1]
        np.testing.assert_array_equal(
            np.asarray(diag["cosp_sunlit"]), (cos_zenith > 0).astype(float))
        day = np.asarray(diag["cosp_sunlit_cci"])
        np.testing.assert_array_equal(
            day, (cos_zenith > np.cos(np.deg2rad(80.0))).astype(float))
        for key in ("lwpcci", "iwpcci"):
            np.testing.assert_array_equal(
                np.asarray(diag[key]), np.asarray(lit[key]) * day, err_msg=key)
        # Low sun, but still a MODIS retrieval in the same column.
        self.assertGreater(float(diag["lwpmodis"][2]), 0.0)
        self.assertEqual(float(diag["lwpcci"][2]), 0.0)

    def test_radar_diagnostics_unchanged_by_the_extra_simulators(self):
        """Adding MODIS/CALIPSO must not perturb the CloudSat results.

        They share one SCOPS draw, so the radar output has to be identical —
        if it moves, the subcolumn realization is being regenerated rather
        than reused, which would both cost more and decouple the instruments.
        """
        base = self._run()
        both = self._run(enable_calipso=True, enable_modis=True)
        for key in ("cosp_warm_rain", "cosp_cold_rain", "cosp_pia"):
            np.testing.assert_allclose(
                np.asarray(both[key]), np.asarray(base[key]), rtol=1e-6,
                err_msg=f"{key} changed when extra simulators were enabled")

    def test_disabled_by_default(self):
        diag = self._run()
        for key in ("cltcalipso", "cltmodis"):
            self.assertNotIn(key, diag)


class JointHistogramTest(unittest.TestCase):
    """The COSP joint histograms (jax-gcm#597) ride the same realization."""

    @classmethod
    def setUpClass(cls):
        cls.setup = _setup()

    def _run(self, **kw):
        from jcm.physics.diagnostics.cosp_cloudsat import CloudsatCosp
        term = CloudsatCosp(ncolumns=20, seed=1, **kw)
        state, diagnostics, forcing, terrain = self.setup
        return term(state, diagnostics, forcing, terrain)[1]

    def test_modis_histograms_emitted_with_expected_channels(self):
        from jcosp import config as jc
        diag = self._run(enable_modis=True)
        ncols = np.asarray(diag["cltmodis"]).shape[-1]
        expect = {
            "clmodis": jc.NUM_MODIS_TAU_BINS * jc.NUM_MODIS_PRES_BINS,
            "jpdftaureliqmodis":
                jc.NUM_MODIS_TAU_BINS * jc.NUM_MODIS_REFF_LIQ_BINS,
            "jpdftaureicemodis":
                jc.NUM_MODIS_TAU_BINS * jc.NUM_MODIS_REFF_ICE_BINS,
            "lwpreffmodis":
                jc.NUM_MODIS_LWP_BINS * jc.NUM_MODIS_REFF_LIQ_BINS,
            "iwpreffmodis":
                jc.NUM_MODIS_IWP_BINS * jc.NUM_MODIS_REFF_ICE_BINS,
        }
        for key, nbins in expect.items():
            arr = np.asarray(diag[key])
            self.assertEqual(arr.shape, (ncols, nbins), key)
            self.assertTrue((arr >= 0.0).all() and (arr <= 1.0 + 1e-6).all(),
                            f"{key} not a fraction")

    def test_clmodis_sums_to_the_total_cloud_fraction(self):
        """Summing the tau/CTP histogram over its bins recovers cltmodis.

        Both are subcolumn fractions of the SAME retrieval set; the
        histogram merely bins it. (The tau >= 0.3 MODIS detection floor
        applies to both, so the identity is exact up to float error.)
        """
        diag = self._run(enable_modis=True)
        hist_sum = np.asarray(diag["clmodis"]).sum(axis=-1)
        clt = np.asarray(diag["cltmodis"])
        np.testing.assert_allclose(hist_sum, clt, atol=1e-5)

    def test_calipso_cfad_emitted_and_bounded(self):
        from jcosp import config as jc
        diag = self._run(enable_calipso=True)
        arr = np.asarray(diag["cfadLidarsr532"])
        ncols = np.asarray(diag["cltcalipso"]).shape[-1]
        self.assertEqual(arr.shape, (ncols, jc.SR_BINS * jc.N_VGRID))
        self.assertTrue((arr >= 0.0).all() and (arr <= 1.0 + 1e-6).all())

    def test_isccp_histogram_and_total_cover(self):
        from jcosp import config as jc
        diag = self._run(enable_isccp=True)
        ncols = np.asarray(diag["cosp_warm_rain"]).shape[-1]
        cli = np.asarray(diag["clisccp"])
        self.assertEqual(
            cli.shape, (ncols, jc.NUM_ISCCP_TAU_BINS * jc.NUM_ISCCP_PRES_BINS))
        clt = np.asarray(diag["cltisccp"])
        self.assertTrue((clt >= 0.0).all() and (clt <= 1.0 + 1e-6).all())
        # The seeded cloud deck must be visible to ICARUS.
        self.assertGreater(clt.max(), 0.0)
        # MODIS fields must NOT be emitted by the ISCCP-only configuration,
        # even though the joint driver computes them internally.
        self.assertNotIn("cltmodis", diag)

    def test_radar_diagnostics_unchanged_by_isccp(self):
        base = self._run()
        with_isccp = self._run(enable_isccp=True)
        np.testing.assert_array_equal(np.asarray(base["cosp_warm_rain"]),
                                      np.asarray(with_isccp["cosp_warm_rain"]))

    def test_factory_passes_the_isccp_flag(self):
        from jcm.physics.diagnostics.cosp_cloudsat import CloudsatCosp
        from jcm.physics.echam.echam_terms import echam_physics
        physics = echam_physics(enable_cosp=True, cosp_isccp=True,
                                checkpoint_terms=False)
        terms = [t for t in physics.terms if isinstance(t, CloudsatCosp)]
        self.assertEqual(len(terms), 1)
        self.assertTrue(terms[0].enable_isccp)

    def test_histograms_absent_when_flags_off(self):
        diag = self._run()
        for key in ("clmodis", "cfadLidarsr532", "clisccp", "cltisccp",
                    "jpdftaureliqmodis", "lwpreffmodis"):
            self.assertNotIn(key, diag)


class ModisExtraTest(unittest.TestCase):
    """``tautmodis`` and ``clmodisice`` (``modis_extra``): the MODIS total
    optical thickness and the ice-topped CTP-tau histogram.
    """

    @classmethod
    def setUpClass(cls):
        cls.setup = _setup()

    def _run(self, **kw):
        from jcm.physics.diagnostics.cosp_cloudsat import CloudsatCosp
        term = CloudsatCosp(ncolumns=20, seed=1, **kw)
        state, diagnostics, forcing, terrain = self.setup
        return term(state, diagnostics, forcing, terrain)[1]

    def test_off_unless_requested(self):
        diag = self._run(enable_modis=True)
        self.assertNotIn("tautmodis", diag)
        self.assertNotIn("clmodisice", diag)
        # The flag is moot without the MODIS simulator.
        diag = self._run(modis_extra=True)
        self.assertNotIn("tautmodis", diag)

    def test_ice_histogram_sums_to_the_ice_cloud_fraction(self):
        """Both count the same ice-topped retrievals; the histogram bins them."""
        from jcosp import config as jc
        diag = self._run(enable_modis=True, modis_extra=True)
        hist = np.asarray(diag["clmodisice"])
        self.assertEqual(
            hist.shape[-1], jc.NUM_MODIS_TAU_BINS * jc.NUM_MODIS_PRES_BINS)
        self.assertTrue((hist >= 0.0).all() and (hist <= 1.0 + 1e-6).all())
        np.testing.assert_allclose(
            hist.sum(axis=-1), np.asarray(diag["climodis"]), atol=1e-5)
        # Ice-topped cloud is a subset of all cloud.
        self.assertTrue((hist.sum(axis=-1)
                         <= np.asarray(diag["cltmodis"]) + 1e-5).all())

    def test_total_optical_thickness_is_cloud_fraction_weighted(self):
        diag = self._run(enable_modis=True, modis_extra=True)
        taut = np.asarray(diag["tautmodis"])
        clt = np.asarray(diag["cltmodis"])
        self.assertTrue(np.isfinite(taut).all())
        self.assertGreaterEqual(taut.min(), 0.0)
        np.testing.assert_array_equal(taut[clt == 0.0], 0.0)
        self.assertGreater(taut.max(), 0.0)
        # An in-cloud mean (taut / clt) of a cloud detected only above tau 0.3
        # cannot be below that floor.
        incloud = taut[clt > 0.0] / clt[clt > 0.0]
        self.assertGreaterEqual(incloud.min(), 0.3 - 1e-4)

    def test_factory_passes_the_flag(self):
        from jcm.physics.diagnostics.cosp_cloudsat import CloudsatCosp
        from jcm.physics.echam.echam_terms import echam_physics
        physics = echam_physics(enable_cosp=True, cosp_modis=True,
                                cosp_modis_extra=True, checkpoint_terms=False)
        (term,) = [t for t in physics.terms if isinstance(t, CloudsatCosp)]
        self.assertTrue(term.modis_extra)


class HistogramCmorTest(unittest.TestCase):
    """The CMOR writer reassembles the flattened histogram channels."""

    def test_bin_tables_match_jcosp(self):
        """The writer's hard-coded bin tables must mirror jcosp's config."""
        import tools.aerocom_cmor as cm
        from jcosp import config as jc
        np.testing.assert_allclose(cm._TAU_EDGES, jc.MODIS_HIST_TAU)
        np.testing.assert_allclose(cm._TAU_CENTERS, jc.MODIS_HIST_TAU_CENTERS)
        np.testing.assert_allclose(cm._CTP_CENTERS_PA, jc.MODIS_HIST_PRES_CENTERS)
        np.testing.assert_allclose(cm._REFF_LIQ_EDGES, jc.MODIS_HIST_REFF_LIQ)
        np.testing.assert_allclose(cm._REFF_ICE_EDGES, jc.MODIS_HIST_REFF_ICE)
        np.testing.assert_allclose(cm._LWP_EDGES, jc.MODIS_HIST_LWP)
        np.testing.assert_allclose(cm._IWP_EDGES, jc.MODIS_HIST_IWP)
        np.testing.assert_allclose(cm._SR_EDGES, jc.CALIPSO_HIST_BSCT)
        self.assertEqual(cm._CFAD_NLEV, jc.N_VGRID)
        self.assertEqual(cm._CFAD_DZ, jc.VGRID_ZSTEP)

    def test_roundtrip_reassembly(self):
        """clmodis.<i> channels come back as a binned, bounded variable."""
        import pathlib
        import tempfile

        import xarray as xr
        from tools.aerocom_cmor import convert

        rng = np.random.default_rng(0)
        n1, n2 = 7, 7
        vals = rng.uniform(0.0, 0.02, size=(n1 * n2, 3, 4))
        ds = xr.Dataset({
            f"clmodis.{i}": xr.DataArray(vals[i], dims=("lat", "lon"))
            for i in range(n1 * n2)
        })
        with tempfile.TemporaryDirectory() as td:
            written, skipped = convert(
                ds, "JCM-t", "all_2000", "2010", "monthly", pathlib.Path(td))
            fname = [f for f in written if "_clmodis_" in f]
            self.assertEqual(len(fname), 1)
            got = xr.open_dataset(pathlib.Path(td) / fname[0])
        self.assertEqual(got["clmodis"].dims, ("tau", "plev7", "lat", "lon"))
        # Percent, C-order (tau-major) inverse of the flattening.
        np.testing.assert_allclose(
            got["clmodis"].values, vals.reshape(n1, n2, 3, 4) * 100.0,
            rtol=1e-6)
        # CF bounds present and attached.
        self.assertIn("tau_bnds", got)
        self.assertEqual(got["tau"].attrs["bounds"], "tau_bnds")
        self.assertEqual(got["clmodis"].attrs["units"], "%")
        # Consumed channels are not reported as unmapped.
        self.assertTrue(all(not s.startswith("clmodis.") for s in skipped))

    def test_cltisccp_reaches_a_submission_file(self):
        """The scalar ISCCP cover must be written, not silently skipped.

        Codex on PR #598: clisccp was reassembled but cltisccp had no
        NAME_MAP entry, so the ACI preset lost one of its advertised
        ISCCP products with only the skipped-report to notice.
        """
        import pathlib
        import tempfile

        import xarray as xr
        from tools.aerocom_cmor import convert

        ds = xr.Dataset({"cltisccp": xr.DataArray(
            np.full((3, 4), 0.5), dims=("lat", "lon"))})
        with tempfile.TemporaryDirectory() as td:
            written, skipped = convert(
                ds, "JCM-t", "all_2000", "2010", "monthly", pathlib.Path(td))
            self.assertNotIn("cltisccp", skipped)
            fname = [f for f in written if "_cltisccp_" in f]
            self.assertEqual(len(fname), 1)
            got = xr.open_dataset(pathlib.Path(td) / fname[0])
        np.testing.assert_allclose(got["cltisccp"].values, 50.0)
        self.assertEqual(got["cltisccp"].attrs["standard_name"],
                         "cloud_area_fraction")


class SimulatorInputDerivativeTest(unittest.TestCase):
    """The adapter hands jcosp inputs whose derivatives are finite."""

    def test_layer_optical_depth_value_and_derivatives(self):
        from jcm.physics.diagnostics import cosp_cloudsat as cc

        p_half = jnp.asarray(
            np.linspace(0.0, 1e5, 4)[:, None] * np.ones((1, 3)), jnp.float32)

        def plain(r_liq, r_ice, qc, qi):
            dm = jnp.diff(p_half, axis=0) / cc.c.grav
            rl = jnp.maximum(r_liq * 1e-6, 1e-9)
            ri = jnp.maximum(r_ice * 1e-6, 1e-9)
            return 1.5 * qc * dm / (1000.0 * rl) + 1.5 * qi * dm / (917.0 * ri)

        def tau(r_liq, r_ice, qc, qi):
            return cc._layer_optical_depth(r_liq, r_ice, p_half, qc, qi)

        for radius in (0.0, 1e-30, 1e-12, 0.5, 2.5, 11.0):
            for water in (0.0, 1e-30, 1e-12, 1e-4):
                args = tuple(jnp.full((3, 3), v, jnp.float32)
                             for v in (radius, radius, water, water))
                np.testing.assert_allclose(
                    np.asarray(jax.jit(tau)(*args)),
                    np.asarray(jax.jit(plain)(*args)), rtol=2e-6, atol=0.0)
                ones = tuple(jnp.ones_like(a) for a in args)
                _, tangent = jax.jit(
                    lambda *a: jax.jvp(tau, a, ones))(*args)
                out, vjp = jax.vjp(tau, *args)
                for leaf in (tangent, *vjp(jnp.ones_like(out))):
                    self.assertTrue(bool(jnp.isfinite(leaf).all()),
                                    (radius, water))
        # An empty layer's radius (0) is no particle's: held, where the plain
        # quotient carries qc / r**2.
        args = (jnp.full((3, 3), 0.0), jnp.full((3, 3), 0.0),
                jnp.full((3, 3), 1e-4), jnp.full((3, 3), 1e-4))
        tangent = jax.jvp(tau, args, tuple(jnp.ones_like(a) for a in args))[1]
        self.assertEqual(float(jnp.abs(tangent).max()), 0.0)
        plain_tangent = jax.jvp(
            plain, args, tuple(jnp.ones_like(a) for a in args))[1]
        self.assertTrue(float(jnp.abs(plain_tangent).max()) > 1e6)

    def test_term_derivatives_are_finite_with_vanishing_fluxes(self):
        """The term's tangent and cotangent are finite at fluxes of 0, 1e-28, 1e-20 and 4e-4.

        The adapter hands the model's fluxes and condensate to jcosp as they
        are, so a layer with a vanishing (but nonzero) flux reaches the
        simulators' particle-size and frozen-fraction expressions. Their
        derivatives are held there (``jcosp.guarded``); a jcosp without that
        gives non-finite entries.
        """
        from jcm.physics.diagnostics.cosp_cloudsat import CloudsatCosp

        state, diagnostics, forcing, terrain = _setup()
        term = CloudsatCosp(ncolumns=20, seed=1)
        clouds = diagnostics["clouds"]
        # The four flux sizes are spread over the raining columns, and the
        # cloud condensate takes the same sizes.
        sizes = jnp.asarray([0.0, 1e-28, 1e-20, 4e-4], jnp.float32)
        pick = sizes[(jnp.arange(NCOLS) // 2) % 4][None, :]
        rain = jnp.where(clouds.rain_flux > 0.0, pick, 0.0)
        snow = 0.5 * rain
        qc = jnp.where(clouds.qc > 0.0, pick, 0.0)

        def run(rain, snow, qc):
            thermo_run = diagnostics.get("thermo_run")
            diag_in = {**diagnostics,
                       "clouds": clouds.copy(rain_flux=rain, snow_flux=snow, qc=qc)}
            if thermo_run is not None:
                diag_in["thermo_run"] = {**thermo_run, "qc": qc}
            _, diag = term(state, diag_in, forcing, terrain)
            return tuple(v for v in jax.tree.leaves(diag)
                         if jnp.issubdtype(jnp.asarray(v).dtype, jnp.floating))

        args = (rain, snow, qc)
        ones = tuple(jnp.ones_like(a) for a in args)
        out, tangent = jax.jit(lambda a, t: jax.jvp(run, a, t))(args, ones)
        _, vjp = jax.vjp(run, *args)
        cotangent = jax.jit(vjp)(tuple(jnp.ones_like(o) for o in out))
        for leaf in out:
            self.assertTrue(bool(jnp.isfinite(leaf).all()))
        for leaf in tangent:
            self.assertTrue(bool(jnp.isfinite(leaf).all()))
        for leaf in cotangent:
            self.assertTrue(bool(jnp.isfinite(leaf).all()))
