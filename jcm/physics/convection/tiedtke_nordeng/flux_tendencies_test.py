"""Tests for the convective precipitation flux/tendency helpers.

Focus: the sub-cloud rain-evaporation precipitation cover selected by the
HAM submodel (jax-gcm#812). ECHAM ``cuflx`` uses the updraft area
``pmfu/(zwu·zrhou)`` under ``lham`` and the constant ``zcucov = 0.05``
otherwise (``mo_cufluxdts.f90:414-420``); :func:`updraft_area_cover` is the
shared implementation of that area (the JAM convective washout uses the same
function) and :func:`convective_precip_fluxes` routes its Kessler
evaporation through it when ``use_updraft_cover`` is set.
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

import jcm.constants as c
from jcm.physics.convection.tiedtke_nordeng.flux_tendencies import (
    calculate_tendencies,
    cevapcu_profile,
    convective_precip_fluxes,
    updraft_area_cover,
)
from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
    saturation_mixing_ratio,
)
from jcm.physics.convection.tiedtke_nordeng.types import (
    ECHAM_CEVAPCU_COEFFICIENT,
    ConvectionParameters,
)
from jcm.testing import check_gradients


class TestUpdraftAreaCover(unittest.TestCase):
    """The updraft-area cover ``pmfu/(zwu·rho)`` with ECHAM's sub-cloud taper."""

    def setUp(self):
        # Top-first: a plume occupying levels 1-2, cloud base at level 2,
        # nothing below in the raw flux (the taper is rebuilt).
        self.mfu = jnp.array([0.0, 0.2, 0.2, 0.0])
        self.layer = jnp.full((4,), 200.0)   # equal air mass per layer
        self.rho = jnp.ones((4,))
        self.w_u = 2.0

    def test_deep_column_matches_hand_computed_area(self):
        # In-plume levels: 0.2/(2·1) = 0.1. Level 3 sits below cloud base
        # (level 2) with half the air mass below its top interface (200 of
        # 400), so the linear taper zzp = 0.5 gives 0.2·0.5/(2·1) = 0.05.
        cover = np.asarray(updraft_area_cover(
            self.mfu, self.rho, jnp.array(1), self.layer, self.w_u))
        np.testing.assert_allclose(cover, [0.0, 0.1, 0.1, 0.05], rtol=1e-6)

    def test_midlevel_taper_is_squared(self):
        # ktype == 3 squares the sub-cloud pressure ratio (0.5² = 0.25).
        cover = np.asarray(updraft_area_cover(
            self.mfu, self.rho, jnp.array(3), self.layer, self.w_u))
        np.testing.assert_allclose(cover, [0.0, 0.1, 0.1, 0.025], rtol=1e-6)

    def test_no_plume_gives_zero_cover(self):
        cover = updraft_area_cover(
            jnp.zeros((4,)), self.rho, jnp.array(1), self.layer, self.w_u)
        np.testing.assert_array_equal(np.asarray(cover), 0.0)

    def test_velocity_is_floored_not_divided_by_zero(self):
        # A zero assumed updraft speed falls back to the 0.01 m/s floor
        # rather than producing an infinite area.
        cover = np.asarray(updraft_area_cover(
            self.mfu, self.rho, jnp.array(1), self.layer, 0.0))
        self.assertTrue(np.all(np.isfinite(cover)))
        np.testing.assert_allclose(cover[1], 0.2 / (0.01 * 1.0), rtol=1e-6)

    def test_not_clipped_unlike_the_wetdep_cover(self):
        # cuflx applies NO clamp; an area above the whole box is returned
        # raw (the wet-deposition caller clips, the evaporation does not).
        huge = jnp.array([0.0, 10.0, 10.0, 0.0])
        cover = np.asarray(updraft_area_cover(
            huge, self.rho, jnp.array(1), self.layer, self.w_u))
        self.assertGreater(cover[1], 1.0)

    def test_taper_on_the_real_l47_grid(self):
        # ECHAM's sub-cloud taper is a ratio of HALF-LEVEL pressure
        # differences: zzp = (p_s - p_half(jk)) / (p_s - p_half(kcbot))
        # (mo_cufluxdts.f90:236). Reconstructed here by cumulatively
        # summing the layer weights, so the weights must be the true
        # half-level Δp of the production hybrid grid — the dual-grid
        # centre-to-centre spacing of the tendency ledger accumulates a
        # systematic p_s - p_half error wherever adjacent thicknesses
        # differ, which on L47 is everywhere.
        from jcm.physics.echam.echam_levels import get_echam_levels

        levels = get_echam_levels(47)
        ps = 101325.0
        phalf = np.asarray(levels.a_boundaries) + np.asarray(
            levels.b_boundaries) * ps          # (48,), TOA-first
        dp = jnp.asarray(np.diff(phalf))       # true layer Δp (47,)
        nlev = dp.shape[0]

        kbase = 40                             # ~793 hPa cloud base
        mfu = jnp.where(jnp.arange(nlev) <= kbase, 0.0, 0.0)
        mfu = mfu.at[35:kbase + 1].set(0.1)    # plume levels 35..40
        rho = jnp.ones((nlev,))
        w_u = 2.0

        cover = np.asarray(updraft_area_cover(
            mfu, rho, jnp.array(1), dp, w_u))

        # Hand-computed reference straight from the half-level pressures.
        zzp = (ps - phalf[:-1]) / (ps - phalf[kbase])
        expected = np.where(np.arange(nlev) > kbase,
                            0.1 * zzp / (w_u * 1.0), 0.0)
        expected[35:kbase + 1] = 0.1 / (w_u * 1.0)
        np.testing.assert_allclose(cover, expected, rtol=1e-5)

        # The dual-grid tendency spacing (centre-to-centre full-level
        # diffs, last value duplicated) is NOT a valid weight: on this
        # grid it visibly distorts the sub-cloud taper.
        pfull = 0.5 * (phalf[:-1] + phalf[1:])
        dp_dual = np.abs(np.diff(pfull))
        dp_dual = jnp.asarray(np.concatenate([dp_dual, dp_dual[-1:]]))
        cover_dual = np.asarray(updraft_area_cover(
            mfu, rho, jnp.array(1), dp_dual, w_u))
        sub = np.arange(nlev) > kbase
        self.assertGreater(
            float(np.max(np.abs(cover_dual[sub] - expected[sub])
                         / expected[sub])), 0.01)

    def test_broadcasting_native_column_equals_block(self):
        block_mfu = jnp.stack([self.mfu, self.mfu * 0.5], axis=1)
        block_rho = jnp.ones((4, 2))
        block_layer = jnp.full((4, 2), 200.0)
        ktype = jnp.array([1, 3])
        block = np.asarray(updraft_area_cover(
            block_mfu, block_rho, ktype, block_layer, self.w_u))
        col0 = np.asarray(updraft_area_cover(
            block_mfu[:, 0], block_rho[:, 0], ktype[0], block_layer[:, 0],
            self.w_u))
        np.testing.assert_allclose(block[:, 0], col0, rtol=1e-6)


class TestSubCloudEvaporationCover(unittest.TestCase):
    """Routing the cuflx Kessler evaporation through the two cover choices."""

    def setUp(self):
        # Warm column (all rain), dry sub-cloud air so qs − q > 0 drives
        # evaporation; precip generated in the plume (levels 1-2) then falls
        # through the sub-cloud levels 3-4 below cloud base (kbase = 2).
        self.temperature = jnp.array([278.0, 282.0, 286.0, 290.0, 294.0])
        self.humidity = jnp.full((5,), 1.0e-3)
        self.pressure = jnp.array([2.0e4, 4.0e4, 6.0e4, 8.0e4, 1.0e5])
        self.dp_lev = jnp.full((5,), 2.0e4)
        self.kbase = 2
        self.pdmfup = jnp.array([0.0, 2.0e-3, 2.0e-3, 0.0, 0.0])
        self.pdmfdp = jnp.zeros((5,))
        self.dt = 1800.0
        self.mfu = jnp.array([0.0, 0.05, 0.05, 0.0, 0.0])
        self.tu = jnp.array([0.0, 282.0, 286.0, 0.0, 0.0])

    def _run(self, use_updraft_cover, mfu=None, tu=None,
             conservative_downdraft=False):
        return convective_precip_fluxes(
            self.temperature, self.humidity, self.pressure, self.dp_lev,
            self.kbase, self.pdmfup, self.pdmfdp, self.dt,
            updraft_temperature=self.tu if tu is None else tu,
            updraft_mass_flux=self.mfu if mfu is None else mfu,
            ktype=jnp.array(1),
            updraft_velocity=2.0,
            use_updraft_cover=use_updraft_cover,
            # Uniform column: the true layer mass Δp/g coincides with the
            # ledger spacing here, so the cover values are unaffected by
            # the weight choice (which only matters on stretched grids —
            # see TestUpdraftAreaCover.test_taper_on_the_real_l47_grid).
            updraft_layer_mass=self.dp_lev / 9.80665,
            # This class exercises the sub-cloud evaporation (pdmfdp is
            # zero in every scenario here), so the downdraft conservation
            # switch is inert; pinned to ECHAM's own behaviour (``False``)
            # so these cases stay independent of #912's default.
            conservative_downdraft=conservative_downdraft,
        )

    def test_evaporation_depletes_surface_rain_and_stays_finite(self):
        total_gen = float(jnp.sum(self.pdmfup))
        for flag in (False, True):
            rain_sfc, snow_sfc, _, _, pdmfup_adj, precip_flux, _, _, _ = (
                self._run(flag))
            self.assertTrue(np.all(np.isfinite(np.asarray(rain_sfc))))
            self.assertTrue(np.all(np.isfinite(np.asarray(pdmfup_adj))))
            self.assertTrue(np.all(np.isfinite(np.asarray(precip_flux))))
            # Some rain evaporated below cloud base, none created.
            self.assertLess(float(rain_sfc), total_gen)
            self.assertGreaterEqual(float(rain_sfc), 0.0)
            self.assertAlmostEqual(float(snow_sfc), 0.0)

    def test_evap_fraction_is_ham_prevap(self):
        """HAMMOZ ``prevap``: the fraction of the falling precip evaporated.

        Below the precipitating levels no precip forms, so ``prevap`` of a
        sub-cloud layer is the fraction of the flux entering it that does
        not leave through its bottom (``zfevapr/zfrain`` of cuflx and
        ``prep_wetdep_hydro``), and it is zero where nothing evaporates.
        """
        for flag in (False, True):
            out = self._run(flag)
            flux, evap = np.asarray(out[5]), np.asarray(out[7])
            rain_sfc = float(out[0])
            below = np.append(flux[1:], rain_sfc)
            for k in (3, 4):
                np.testing.assert_allclose(
                    evap[k], (flux[k] - below[k]) / flux[k], rtol=1e-5)
            self.assertGreater(float(evap[3]), 0.0)
            np.testing.assert_array_equal(evap[:2], 0.0)
            self.assertTrue(np.all((evap >= 0.0) & (evap <= 1.0)))

    def test_non_ham_path_ignores_the_updraft_flux(self):
        # With the constant 0.05 cover the updraft fields are unused, so the
        # result must not depend on them (proves the switch is off).
        base = self._run(False)
        perturbed = self._run(
            False, mfu=jnp.array([0.0, 0.9, 0.9, 0.0, 0.0]),
            tu=jnp.array([0.0, 260.0, 260.0, 0.0, 0.0]))
        np.testing.assert_allclose(
            np.asarray(base[0]), np.asarray(perturbed[0]), rtol=1e-12)

    def test_floor_source_is_the_water_the_flux_floor_creates(self):
        """Downdraft uptake beyond the plume's rain: the floor's created water.

        ``cuflx`` floors the rain flux at zero while ``cudtdq`` charges the
        unfloored ``pdmfup + pdmfdp`` to the vapour, so the column loses
        ``precip - floor_source`` of water (#912). With no downdraft the
        source is exactly zero; with an uptake exceeding the generated rain by
        ``d`` it is ``d`` and the surface rain is zero.
        """
        self.assertEqual(float(self._run(False)[6]), 0.0)
        excess = 1.5e-3
        uptake = -(jnp.sum(self.pdmfup) + excess)
        original = self.pdmfdp
        try:
            self.pdmfdp = jnp.array([0.0, 0.0, uptake, 0.0, 0.0])
            out = self._run(False)
        finally:
            self.pdmfdp = original
        self.assertAlmostEqual(float(out[0]), 0.0)
        self.assertAlmostEqual(float(out[6]), excess, places=9)

    def test_ham_and_non_ham_covers_give_different_evaporation(self):
        # The updraft area here (≈0.025 at the surface) differs from 0.05,
        # so the evaporated amount — and the surface rain — must differ.
        rain_false = float(self._run(False)[0])
        rain_true = float(self._run(True)[0])
        self.assertNotAlmostEqual(rain_false, rain_true, places=7)

    def test_gradients_finite_including_zero_updraft_flux(self):
        def loss(w_u, temperature, humidity, mfu, tu):
            rain_sfc, *_ = convective_precip_fluxes(
                temperature, humidity, self.pressure, self.dp_lev,
                self.kbase, self.pdmfup, self.pdmfdp, self.dt,
                updraft_temperature=tu, updraft_mass_flux=mfu,
                ktype=jnp.array(1), updraft_velocity=w_u,
                use_updraft_cover=True,
                updraft_layer_mass=self.dp_lev / 9.80665)
            return jnp.sum(rain_sfc)

        grad = jax.grad(loss, argnums=(0, 1, 2))
        # Healthy plume: every gradient finite.
        g = grad(2.0, self.temperature, self.humidity, self.mfu, self.tu)
        for leaf in jax.tree_util.tree_leaves(g):
            self.assertTrue(np.all(np.isfinite(np.asarray(leaf))))
        # Degenerate column — zero updraft flux drives the cover (and its
        # zwu·ρ_u denominators) to zero everywhere; the discarded-lane
        # substitution must keep every gradient finite (jax-gcm#558/#559).
        zeros = jnp.zeros((5,))
        g0 = grad(2.0, self.temperature, self.humidity, zeros, zeros)
        for leaf in jax.tree_util.tree_leaves(g0):
            self.assertTrue(np.all(np.isfinite(np.asarray(leaf))))
        # No plume ⇒ no rain shaft ⇒ the assumed updraft speed is inert.
        self.assertEqual(float(g0[0]), 0.0)


class TestConservativeDowndraftUptake(unittest.TestCase):
    """#912: the downdraft must not create water via ``cuflx``'s floor.

    ``cumastr`` scales the FIRST ascent's downdraft to the closed cloud-base
    flux and re-runs ``cuasc`` rather than re-running the downdraft
    (mo_cumastr.f90:944-986). When the final (re-run) ascent rains less than
    that stale, scaled downdraft takes up, ECHAM's unconditional floor on
    the surface rain/snow flux (mo_cufluxdts.f90:324-325) creates the
    shortfall as water while ``cudtdq`` still charges the unfloored amount
    to the heat/moisture ledger.
    ``ConvectionParameters.conservative_downdraft_uptake`` (default
    ``True``) is the deviation that bounds the uptake instead, through
    ``calculate_tendencies``/``convective_precip_fluxes``.
    """

    def _run(self, downdraft_uptake, conservative):
        from jcm.physics.convection.tiedtke_nordeng.downdraft import (
            DowndraftState,
        )
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            ConvectionParameters,
        )
        from jcm.physics.convection.tiedtke_nordeng.updraft import (
            UpdatedraftState,
        )

        # Warm throughout (no snow/melting) so the water ledger is a pure
        # rain-phase check. Plume (and downdraft) occupy levels 1-2;
        # cloud base is level 2; levels 3-4 are sub-cloud.
        temperature = jnp.array([278.0, 282.0, 286.0, 290.0, 294.0])
        humidity = jnp.full((5,), 1.0e-3)
        pressure = jnp.array([2.0e4, 4.0e4, 6.0e4, 8.0e4, 1.0e5])
        pressure_half = jnp.array(
            [1.0e4, 3.0e4, 5.0e4, 7.0e4, 9.0e4, 1.1e5])
        rho = pressure / (c.rd * temperature)
        zeros = jnp.zeros((5,))
        # The FINAL ascent's rain generation: 1e-3 kg/m2/s at each of the
        # two plume layers — the amount a demoted/re-run (thinner) plume
        # might realistically produce after the Nordeng rescale.
        pdmfup = jnp.array([0.0, 1.0e-3, 1.0e-3, 0.0, 0.0])
        updraft = UpdatedraftState(
            tu=jnp.array([0.0, 282.0, 286.0, 0.0, 0.0]),
            qu=zeros, lu=zeros,
            mfu=jnp.array([0.0, 0.05, 0.05, 0.0, 0.0]),
            entr=zeros, detr=zeros, buoy=zeros,
            pdmfup=pdmfup, plude=zeros, uu=zeros, vu=zeros,
        )
        # The (scaled, not re-run) downdraft's rain uptake at level 2, as if
        # ``cuddraf``'s first-ascent-based ``pdmfdp`` were sized for a plume
        # that rained more than this re-run one actually does.
        downdraft = DowndraftState(
            td=temperature, qd=zeros,
            mfd=jnp.zeros((5,)).at[2].set(-0.01),
            pdmfdp=jnp.zeros((5,)).at[2].set(downdraft_uptake),
            ud=zeros, vd=zeros, lfs=0, active=True,
        )
        config = ConvectionParameters.default(
            conservative_downdraft_uptake=conservative)
        tend = calculate_tendencies(
            temperature, humidity, zeros, zeros, pressure, rho, zeros,
            updraft, downdraft, kbase=2, ktop=0, dt=1800.0, config=config,
            ktype=jnp.array(1), pressure_half=pressure_half,
        )
        mass = jnp.diff(pressure_half) / c.grav
        return tend, mass

    def _water_leak(self, tend, mass):
        """Column water tendency integral + surface precip.

        Zero iff the column's water is exactly conserved; equals
        ``precip_floor_source`` otherwise, by construction of ``cuflx``'s
        floor (see ``convective_precip_fluxes``).
        """
        return (
            float(jnp.sum(tend.dqdt * mass))
            + float(jnp.sum(tend.dqc_dt * mass))
            + float(jnp.sum(tend.dqi_dt * mass))
            + float(tend.precip_conv)
        )

    def test_default_parameter_is_conservative(self):
        self.assertTrue(
            ConvectionParameters.default().conservative_downdraft_uptake)

    def test_echam_faithful_floor_creates_water_when_disabled(self):
        """The ECHAM-faithful (opt-out) path reproduces the #912 bug."""
        excess = 2.0e-3
        uptake = -(2.0e-3 + excess)   # exceeds the plume's 1e-3 + 1e-3 rain
        tend, mass = self._run(uptake, conservative=False)
        self.assertAlmostEqual(
            float(tend.precip_floor_source), excess, places=9)
        self.assertAlmostEqual(float(tend.precip_conv), 0.0, places=9)
        # The floor creates exactly the water the ledger then leaks.
        self.assertAlmostEqual(
            self._water_leak(tend, mass), float(tend.precip_floor_source),
            places=9)

    def test_conservative_default_closes_the_water_ledger(self):
        """The default bounds the uptake: no floor, exact conservation."""
        excess = 2.0e-3
        uptake = -(2.0e-3 + excess)
        tend, mass = self._run(uptake, conservative=True)
        self.assertAlmostEqual(
            float(tend.precip_floor_source), 0.0, places=9)
        self.assertAlmostEqual(self._water_leak(tend, mass), 0.0, places=9)

    def test_conservative_treatment_is_a_noop_when_the_floor_never_binds(self):
        """A downdraft the rain comfortably covers is untouched either way."""
        modest_uptake = -1.0e-3   # well inside the plume's 2e-3 total
        off, _ = self._run(modest_uptake, conservative=False)
        on, _ = self._run(modest_uptake, conservative=True)
        for field in ("precip_conv", "precip_floor_source", "dtedt", "dqdt"):
            np.testing.assert_allclose(
                np.asarray(getattr(off, field)),
                np.asarray(getattr(on, field)), rtol=1e-12, atol=1e-18)

    def test_floor_source_slope_is_the_floors_and_not_a_tie_at_zero(self):
        """``precip_floor_source`` is differentiated only where the floor binds.

        With the floor binding (ECHAM's own behaviour) the water it creates
        falls one-for-one with the downdraft's uptake, ``-1`` per unit
        ``pdmfdp``. With the conservative bound, or with the uptake exactly
        balancing the rain (the pre-floor flux is 0 and a plain ``maximum``
        passes half its slope), it is zero for every perturbation and so is
        its slope.
        """
        def created(conservative):
            return jax.grad(
                lambda u: self._run(u, conservative)[0].precip_floor_source)

        binding = jnp.float32(-4.0e-3)         # beyond the 2e-3 of rain
        balanced = jnp.float32(-2.0e-3)        # exactly the rain generated
        np.testing.assert_allclose(float(created(False)(binding)), -1.0)
        self.assertEqual(float(created(False)(balanced)), 0.0)
        self.assertEqual(float(created(True)(binding)), 0.0)
        self.assertEqual(float(created(True)(balanced)), 0.0)

    def test_bounded_uptake_releases_less_latent_heat(self):
        """Clipping the uptake is physical: less evaporative cooling."""
        excess = 2.0e-3
        uptake = -(2.0e-3 + excess)
        off, _ = self._run(uptake, conservative=False)
        on, _ = self._run(uptake, conservative=True)
        # The downdraft layer cools less once it cannot evaporate rain that
        # was never really there to evaporate.
        self.assertGreater(float(on.dtedt[2]), float(off.dtedt[2]))


class TestTaperWeightPlumbing(unittest.TestCase):
    """``calculate_tendencies`` feeds the cover the unfloored layer mass."""

    def _run(self, layer_mass, layer_thickness):
        import jcm.constants as c
        from jcm.physics.convection.tiedtke_nordeng.downdraft import (
            DowndraftState,
        )
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            ConvectionParameters,
        )
        from jcm.physics.convection.tiedtke_nordeng.updraft import (
            UpdatedraftState,
        )

        temperature = jnp.array([278.0, 282.0, 286.0, 290.0, 294.0])
        humidity = jnp.full((5,), 1.0e-3)
        pressure = jnp.array([2.0e4, 4.0e4, 6.0e4, 8.0e4, 1.0e5])
        rho = pressure / (c.rd * temperature)
        zeros = jnp.zeros((5,))
        updraft = UpdatedraftState(
            tu=jnp.array([0.0, 282.0, 286.0, 0.0, 0.0]),
            qu=zeros, lu=zeros,
            mfu=jnp.array([0.0, 0.05, 0.05, 0.0, 0.0]),
            entr=zeros, detr=zeros, buoy=zeros,
            pdmfup=jnp.array([0.0, 2.0e-3, 2.0e-3, 0.0, 0.0]),
            plude=zeros,
            uu=zeros, vu=zeros,
        )
        downdraft = DowndraftState(
            td=temperature, qd=zeros, mfd=zeros, pdmfdp=zeros,
            ud=zeros, vd=zeros,
            lfs=0, active=False,
        )
        return calculate_tendencies(
            temperature, humidity, zeros, zeros, pressure, rho,
            layer_thickness, updraft, downdraft, kbase=2, ktop=1,
            dt=1800.0, config=ConvectionParameters.default(),
            ktype=jnp.array(1), use_updraft_cover=True,
            layer_mass=layer_mass,
        )

    def test_layer_mass_wins_over_the_thickness_product(self):
        # The taper weight must be the SUPPLIED unfloored Δp/g, not
        # ρ·layer_thickness: with a deliberately wrong (floored-style)
        # thickness, supplying the true mass must still give the same
        # precipitation as the internally consistent column ...
        import jcm.constants as c

        temperature = jnp.array([278.0, 282.0, 286.0, 290.0, 294.0])
        pressure = jnp.array([2.0e4, 4.0e4, 6.0e4, 8.0e4, 1.0e5])
        rho = pressure / (c.rd * temperature)
        mass_true = jnp.full((5,), 2.0e4) / c.grav
        dz_true = mass_true / rho
        a = self._run(mass_true, dz_true)
        b = self._run(mass_true, jnp.full((5,), 10.0))
        np.testing.assert_allclose(
            float(a.precip_conv), float(b.precip_conv), rtol=1e-12)
        # ... and the fallback (layer_mass=None) reproduces ρ·Δz exactly,
        # which coincides with the truth only when Δz is unfloored.
        fb = self._run(None, dz_true)
        np.testing.assert_allclose(
            float(a.precip_conv), float(fb.precip_conv), rtol=1e-12)

    def test_a_different_layer_mass_changes_the_sub_cloud_cover(self):
        # Sanity that the weight is live: a non-uniform mass profile below
        # cloud base changes the taper, the cover, and hence the surface
        # precipitation after sub-cloud evaporation.
        import jcm.constants as c

        temperature = jnp.array([278.0, 282.0, 286.0, 290.0, 294.0])
        pressure = jnp.array([2.0e4, 4.0e4, 6.0e4, 8.0e4, 1.0e5])
        rho = pressure / (c.rd * temperature)
        mass_true = jnp.full((5,), 2.0e4) / c.grav
        dz_true = mass_true / rho
        a = self._run(mass_true, dz_true)
        skewed = mass_true * jnp.array([1.0, 1.0, 1.0, 3.0, 3.0])
        s = self._run(skewed, dz_true)
        self.assertNotAlmostEqual(
            float(a.precip_conv), float(s.precip_conv), places=9)


class TestCevapcuProfile(unittest.TestCase):
    """ECHAM's ``cevapcu(jk)`` (iniphy.f90:87-89) and its leading coefficient."""

    ETA = jnp.array([1.0e-5, 1.0e-3, 0.05, 0.3, 0.7, 0.99, 1.0])

    @staticmethod
    def _iniphy(eta):
        """Evaluate iniphy.f90:87-89 as transcribed, with the literal ``1.93E-6``."""
        return (
            1.93e-6 * 261.0
            * jnp.sqrt(1.0e3 / (38.3 * 0.293) * jnp.sqrt(jnp.clip(eta, 1e-4, 1.0)))
            * 0.5 / c.grav
        )

    def test_default_is_iniphys_expression_exactly(self):
        # Parameterising the coefficient must not move a bit of the default
        # profile. ``ConvectionParameters`` carries it as an array leaf, so
        # the equality has to hold for that form as well as for the float, in
        # both precisions the model runs in. Whether the transcription agrees
        # with compiled ECHAM is the job of the cumastr reference data
        # (``jcm/data/test/echam_cumastr_reference``, whose sub-cloud
        # evaporation columns run the profile), not of this comparison.
        for x64 in (False, True):
            with jax.enable_x64(x64):
                eta = self.ETA.astype(jnp.float64 if x64 else jnp.float32)
                want = np.asarray(self._iniphy(eta))
                leaf = jnp.asarray(ConvectionParameters.default().cevapcu)
                for got in (cevapcu_profile(eta),
                            cevapcu_profile(eta, ECHAM_CEVAPCU_COEFFICIENT),
                            cevapcu_profile(eta, leaf)):
                    np.testing.assert_array_equal(np.asarray(got), want)

    def test_coefficient_scales_the_whole_level_dependent_profile(self):
        base = np.asarray(cevapcu_profile(self.ETA))
        doubled = np.asarray(
            cevapcu_profile(self.ETA, 2.0 * ECHAM_CEVAPCU_COEFFICIENT))
        # A power-of-two factor is exact, so the ratio is 2 at every level.
        np.testing.assert_array_equal(doubled, 2.0 * base)
        # The shape stays ECHAM's: it grows with eta, and the clip at the top
        # keeps it positive.
        self.assertTrue(np.all(np.diff(base) > 0.0))
        self.assertGreater(float(base[0]), 0.0)

    def test_default_parameter_is_echams_coefficient(self):
        self.assertEqual(ECHAM_CEVAPCU_COEFFICIENT, 1.93e-6)
        self.assertEqual(
            float(ConvectionParameters.default().cevapcu),
            float(np.float32(ECHAM_CEVAPCU_COEFFICIENT)))


class TestSubCloudEvaporationCoefficient(unittest.TestCase):
    """``cevapcu`` sets how fast convective rain evaporates below cloud base.

    The column is chosen so that ECHAM's Kessler chain, not its cap, decides
    the evaporation. ``cuflx`` takes the weaker of two limits per layer:
    the chain ``(√(rain/cover) − cevapcu(k)·Δp·(qs − q))²·cover``, and a cap
    that moistens the layer to no more than 80 % of saturation in one step
    (``zrmin``). Where the cap binds the coefficient changes nothing — in the
    warm, dry column of ``TestSubCloudEvaporationCover`` it does not, at
    ``dt`` = 1800 s, anywhere between 0.5x and 2x ECHAM's value — so a test
    of the coefficient has to sit where the chain is the smaller limit:
    half-saturated sub-cloud air and a 600 s step.
    """

    DT = 600.0
    PRECIP_PER_PLUME_LAYER = 1.0e-3
    # Regression values (float32) of ``_run`` at ECHAM's coefficient: the
    # surface rain, then ``pdmfup_adj``, ``precip_flux`` and ``evap_fraction``
    # per layer, for the constant 0.05 cover (``False``) and the updraft-area
    # cover (``True``). Taken with the profile's ``1.93E-6`` as the literal of
    # iniphy.f90:87-89, which ``TestCevapcuProfile`` compares the profile
    # against exactly.
    PINNED = {
        False: (
            0.00044985744,
            [0.0, 0.001, 0.00039263256, -0.00051661086, -0.00042616433],
            [0.0, 0.0, 0.001, 0.0013926326, 0.0008760218],
            [0.0, 0.0, 0.30368373, 0.3709599, 0.48647687],
        ),
        True: (
            0.0011125670,
            [0.0, 0.001, 0.00048980233, -0.0002662827, -0.000110952766],
            [0.0, 0.0, 0.001, 0.0014898024, 0.0012235197],
            [0.0, 0.0, 0.25509885, 0.17873693, 0.09068327],
        ),
    }

    def setUp(self):
        self.temperature = jnp.array([278.0, 282.0, 286.0, 290.0, 294.0])
        self.pressure = jnp.array([2.0e4, 4.0e4, 6.0e4, 8.0e4, 1.0e5])
        self.dp_lev = jnp.full((5,), 2.0e4)
        self.humidity = 0.5 * jax.vmap(saturation_mixing_ratio)(
            self.pressure, self.temperature)
        self.pdmfup = jnp.array(
            [0.0, 1.0, 1.0, 0.0, 0.0]) * self.PRECIP_PER_PLUME_LAYER
        self.mfu = jnp.array([0.0, 0.05, 0.05, 0.0, 0.0])
        self.tu = jnp.array([0.0, 282.0, 286.0, 0.0, 0.0])

    def _run(self, use_updraft_cover=False, **kwargs):
        return convective_precip_fluxes(
            self.temperature, self.humidity, self.pressure, self.dp_lev, 2,
            self.pdmfup, jnp.zeros((5,)), self.DT,
            updraft_temperature=self.tu, updraft_mass_flux=self.mfu,
            ktype=jnp.array(1), updraft_velocity=2.0,
            use_updraft_cover=use_updraft_cover,
            updraft_layer_mass=self.dp_lev / 9.80665, **kwargs)

    def _evaporated(self, factor, **kwargs):
        """Column rain evaporated, i.e. what ``cudtdq`` charges as a sink."""
        out = self._run(
            cevapcu_coefficient=factor * ECHAM_CEVAPCU_COEFFICIENT, **kwargs)
        return float(jnp.sum(self.pdmfup - out[4]))

    def test_default_coefficient_gives_the_regression_fluxes(self):
        leaf = jnp.asarray(ConvectionParameters.default().cevapcu)
        for flag, (rain, adj, flux, evap) in self.PINNED.items():
            for kwargs in ({}, {"cevapcu_coefficient": ECHAM_CEVAPCU_COEFFICIENT},
                           {"cevapcu_coefficient": leaf}):
                out = self._run(flag, **kwargs)
                # Room for the platform's ``exp`` in the saturation humidity
                # (a change of the profile moves these by 1e-2 or more); the
                # profile itself is compared exactly in ``TestCevapcuProfile``.
                np.testing.assert_allclose(float(out[0]), rain, rtol=1e-5)
                np.testing.assert_allclose(
                    np.asarray(out[4]), adj, rtol=1e-5, atol=1e-12)
                np.testing.assert_allclose(
                    np.asarray(out[5]), flux, rtol=1e-5, atol=1e-12)
                np.testing.assert_allclose(
                    np.asarray(out[7]), evap, rtol=1e-5, atol=1e-12)

    def test_doubling_the_coefficient_changes_the_evaporation_tendency(self):
        total = float(jnp.sum(self.pdmfup))
        evaporated = {f: self._evaporated(f) for f in (0.0, 0.5, 1.0, 2.0)}
        # No coefficient, no evaporation: the chain depletes nothing.
        self.assertEqual(evaporated[0.0], 0.0)
        # More coefficient, more evaporation; doubling it is a first-order
        # change of the tendency (about a fifth of the column's rain here),
        # not a rounding one.
        self.assertGreater(evaporated[1.0], 1.2 * evaporated[0.5])
        self.assertGreater(evaporated[2.0], 1.2 * evaporated[1.0])
        self.assertLess(evaporated[2.0], total)
        # The per-layer ledger the tendencies are built from moves with it,
        # not only the column total: the first sub-cloud layer, which the
        # doubled coefficient evaporates more of, is charged a larger sink.
        doubled = self._run(
            cevapcu_coefficient=2.0 * ECHAM_CEVAPCU_COEFFICIENT)
        default = self._run()
        self.assertLess(float(doubled[4][3]), float(default[4][3]) - 1.0e-4)
        self.assertLess(float(doubled[0]), float(default[0]))
        # The updraft-area cover the HAM submodel selects shares the profile.
        self.assertGreater(
            self._evaporated(2.0, use_updraft_cover=True),
            self._evaporated(0.5, use_updraft_cover=True))

    def test_the_saturation_cap_leaves_the_coefficient_inert_where_it_binds(self):
        # ECHAM's ``zrmin``: a layer is not moistened beyond 80 % of
        # saturation in one step, whatever the chain asks for. In warm, dry
        # sub-cloud air under a 1800 s step the cap is the smaller limit at
        # every coefficient from 0.5x to 1e6x ECHAM's, so the evaporation is
        # the cap's and neither depends on the coefficient nor consumes all
        # the rain. This is ECHAM's formulation, not a plumbing failure; it is
        # why the tests above use half-saturated air and a 600 s step.
        self.humidity = jnp.full((5,), 1.0e-3)
        self.pdmfup = jnp.array([0.0, 2.0e-3, 2.0e-3, 0.0, 0.0])
        self.DT = 1800.0
        capped = [self._evaporated(f) for f in (0.5, 1.0, 2.0, 1.0e6)]
        self.assertEqual(len(set(capped)), 1)
        self.assertGreater(capped[0], 0.0)
        self.assertLess(capped[0], float(jnp.sum(self.pdmfup)))

    def test_coefficient_gradient_is_finite_and_not_zero(self):
        """d(fluxes)/d(cevapcu) is the AD derivative, and it is live.

        ``live_inputs`` asserts the coefficient's reverse gradient is finite
        and not identically zero, which is the failure this guards: a
        parameter the scheme never reads has a trivially finite zero for a
        gradient.
        """
        def fluxes(coefficient):
            out = self._run(cevapcu_coefficient=coefficient)
            return out[0], out[4], out[5], out[7]

        check_gradients(
            fluxes, (jnp.asarray(ECHAM_CEVAPCU_COEFFICIENT),), rtol=2e-2,
            live_inputs=("[0]",))
        # The sign is the physics: a larger coefficient evaporates more, so
        # less rain reaches the surface.
        slope = jax.grad(lambda x: fluxes(x)[0])(
            jnp.asarray(ECHAM_CEVAPCU_COEFFICIENT))
        self.assertTrue(np.isfinite(float(slope)))
        self.assertLess(float(slope), 0.0)


class TestDerivativesAtEmptyReservoirs(unittest.TestCase):
    """Finite forward and reverse derivatives where the rain reservoir is empty.

    The sub-cloud rain flux, the surface precipitation and the shaft's
    cover are legitimately zero or vanishingly small: a weakly precipitating
    plume, a plume that evaporates before the surface. Their derivatives are
    held (a constant) below ``_RAIN_FLUX_HOLD`` instead of carrying the
    reciprocal of a near-empty flux, which overflows in float32 a few
    operations later.
    """

    def _flux_function(self, use_updraft_cover):
        pressure = jnp.array([2.0e4, 4.0e4, 6.0e4, 8.0e4, 1.0e5])
        dp_lev = jnp.full((5,), 2.0e4)
        mfu = jnp.array([0.0, 0.05, 0.05, 0.0, 0.0])
        tu = jnp.array([0.0, 282.0, 286.0, 0.0, 0.0])

        def fluxes(pdmfup, temperature, humidity):
            return convective_precip_fluxes(
                temperature, humidity, pressure, dp_lev, 2, pdmfup,
                jnp.zeros((5,)), 1800.0, updraft_temperature=tu,
                updraft_mass_flux=mfu, ktype=jnp.array(1),
                updraft_velocity=2.0, use_updraft_cover=use_updraft_cover,
                updraft_layer_mass=dp_lev / 9.80665,
                conservative_downdraft=False)
        return fluxes

    def test_precip_fluxes_have_finite_derivatives_at_every_rain_scale(self):
        """All-ones tangent and cotangent, float32, jitted, from 0 to 2e-3."""
        from jcm.physics.convection.tiedtke_nordeng.flux_tendencies import (
            _RAIN_FLUX_HOLD,
        )
        temperature = jnp.array([278.0, 282.0, 286.0, 290.0, 294.0])
        humidity = jnp.full((5,), 1.0e-3)
        for use_cover in (False, True):
            fluxes = self._flux_function(use_cover)
            jvp = jax.jit(lambda *a: jax.jvp(
                fluxes, a, tuple(jnp.ones_like(x) for x in a)))
            vjp = jax.jit(lambda *a: jax.vjp(fluxes, *a))
            # ``2e-20`` is above the 1e-20 floor of the evaporation-fraction
            # ratios and below float32's 1.08e-19 squared-denominator bound.
            for rain in (0.0, 1e-38, 1e-30, 1e-25, 2e-20, 1e-15,
                         _RAIN_FLUX_HOLD, 1e-8, 2e-3):
                pdmfup = jnp.array([0.0, rain, rain, 0.0, 0.0], jnp.float32)
                args = (pdmfup, temperature, humidity)
                out, tangent = jvp(*args)
                _, pull = vjp(*args)
                cotangent = pull(jax.tree.map(jnp.ones_like, out))
                for leaf in jax.tree.leaves((tangent, cotangent)):
                    self.assertTrue(
                        np.all(np.isfinite(np.asarray(leaf))),
                        f"cover={use_cover} rain={rain}")

    def test_reciprocal_flux_expressions_keep_their_values(self):
        """The held quotients return the plain floored/masked values bit for bit."""
        from jcm.guarded_math import masked_divide
        from jcm.physics.convection.tiedtke_nordeng.flux_tendencies import (
            _RAIN_FLUX_HOLD,
        )
        flux = jnp.array([0.0, 1e-38, 1e-21, 1e-20, 2e-20, 1e-15, _RAIN_FLUX_HOLD,
                          1e-8, 1e-3], jnp.float32)
        plain = jnp.where(flux > 1e-20, 1.0 / jnp.where(flux > 1e-20, flux, 1.0), 0.0)
        np.testing.assert_array_equal(
            np.asarray(masked_divide(1.0, flux, floor=1e-20, hold=_RAIN_FLUX_HOLD)),
            np.asarray(plain))
        # The plain form's tangent overflows at 2e-20; the held form's does not.
        tangent = lambda f: jax.jvp(f, (flux,), (jnp.ones_like(flux),))[1]
        self.assertFalse(np.all(np.isfinite(np.asarray(tangent(
            lambda x: jnp.where(x > 1e-20, 1.0 / jnp.where(x > 1e-20, x, 1.0), 0.0))))))
        self.assertTrue(np.all(np.isfinite(np.asarray(tangent(
            lambda x: masked_divide(1.0, x, floor=1e-20, hold=_RAIN_FLUX_HOLD))))))

    def test_taper_ratio_is_finite_when_the_subcloud_column_is_empty(self):
        """``subcloud_taper`` with the cloud base at the surface interface."""
        from jcm.physics.convection.tiedtke_nordeng.flux_tendencies import (
            subcloud_taper,
        )
        flux = jnp.array([0.0, 1.0, 2.0, 3.0])
        for gap in (0.0, 1e-38, 1e-30, 1e-25, 1e-3, 1e2):
            def taper(ps, f):
                paph = jnp.stack([ps - 3e4, ps - 2e4, ps - 1e4, ps - gap, ps])
                return subcloud_taper(f, 3, jnp.array(1), paph)
            args = (jnp.float32(1e5), flux)
            _, tangent = jax.jit(lambda *a: jax.jvp(
                taper, a, tuple(jnp.ones_like(x) for x in a)))(*args)
            _, pull = jax.jit(lambda *a: jax.vjp(taper, *a))(*args)
            cotangent = pull(jnp.ones(4))
            for leaf in jax.tree.leaves((tangent, cotangent)):
                self.assertTrue(np.all(np.isfinite(np.asarray(leaf))), gap)


    def test_taper_ratio_derivative_is_held_below_the_subcloud_mass_threshold(self):
        """The taper's mass ratio holds its derivative for a trace sub-cloud mass.

        ``zzp = (ps - p_half) / (ps - p_base)``: with the sub-cloud mass
        ``ps - p_base`` at or below ``_TAPER_MASS_HOLD`` the ratio keeps its
        value and is a constant for both AD modes; above it the response to
        the base pressure is the ratio's own, ``(ps - p_half) / (ps - p_base)**2``.
        The pressures are those of a 100 Pa column, so that a milli-pascal
        sub-cloud mass is representable in float32.
        """
        from jcm.physics.convection.tiedtke_nordeng.flux_tendencies import (
            _TAPER_MASS_HOLD, subcloud_taper,
        )
        flux = jnp.array([1.0, 2.0, 3.0, 4.0], jnp.float32)
        ps = 100.0
        for thickness, held in ((4e-4, True), (_TAPER_MASS_HOLD / 2, True), (20.0, False)):
            # Interfaces 0..4; the cloud base is interface 2, and the layer
            # below it is split in two equal halves.
            def taper(p_base, thickness=thickness):
                paph = jnp.stack([
                    jnp.float32(ps - 4.0 * thickness - 10.0),
                    jnp.float32(ps - 3.0 * thickness - 5.0),
                    p_base, jnp.float32(ps - 0.5 * thickness),
                    jnp.float32(ps)])
                return subcloud_taper(flux, 2, jnp.array(1), paph)

            p_base = jnp.float32(ps - thickness)
            sub = float(ps) - float(p_base)
            lower = float(ps) - float(jnp.float32(ps - 0.5 * thickness))
            self.assertEqual(held, sub <= _TAPER_MASS_HOLD)
            # The value is the plain taper: flux at the base times the ratio.
            np.testing.assert_allclose(
                float(taper(p_base)[3]), 3.0 * lower / sub, rtol=1e-5)
            tangent = jax.jvp(taper, (p_base,), (jnp.float32(1.0),))[1]
            cotangent = jax.grad(lambda b: taper(b)[3])(p_base)
            if held:
                self.assertTrue(np.all(np.asarray(tangent) == 0.0))
                self.assertEqual(float(cotangent), 0.0)
            else:
                expected = 3.0 * lower / sub ** 2
                np.testing.assert_allclose(float(tangent[3]), expected, rtol=1e-4)
                np.testing.assert_allclose(float(cotangent), expected, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
