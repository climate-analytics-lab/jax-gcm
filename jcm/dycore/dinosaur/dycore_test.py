"""Tests for the dinosaur dycore backend: transport and trajectory output."""

import unittest

import numpy as np


class SemiLagrangianRequiredTest(unittest.TestCase):
    """The SL core is a hard requirement of the dinosaur backend.

    It is the default transport and what the physics-decided mode always uses
    for tracer-carrying physics — Eulerian spectral transport rings negative on
    sharp emission sources and NaN'd the aerosol microphysics (#521), so an
    explicit Eulerian request with tracers only warns — and a dinosaur without
    it is not a usable install even for the tracer-free Eulerian path.
    """

    def test_missing_sl_core_fails_with_an_actionable_message(self):
        from unittest import mock

        from jcm.dycore.dinosaur import dycore as dycore_mod

        with mock.patch.object(dycore_mod, "semi_lagrangian_available",
                               return_value=False):
            with self.assertRaises(RuntimeError) as ctx:
                dycore_mod._require_semi_lagrangian()
        msg = str(ctx.exception)
        # The message has to say what to install, not just what is wrong.
        self.assertIn("semi-Lagrangian", msg)
        self.assertIn("pip install", msg)

    def test_a_dinosaur_without_the_fused_transport_is_not_usable(self):
        """The mass fixer calls the transport with low-order tracers; 1.5.1 lacks it."""
        from dinosaur import primitive_equations

        from jcm.dycore.dinosaur import dycore as dycore_mod

        name = dycore_mod._FUSED_TRANSPORT
        saved = getattr(primitive_equations, name)
        delattr(primitive_equations, name)
        try:
            self.assertFalse(dycore_mod.semi_lagrangian_available())
            with self.assertRaisesRegex(RuntimeError, "fused low-order"):
                dycore_mod._require_semi_lagrangian()
        finally:
            setattr(primitive_equations, name, saved)
        self.assertTrue(dycore_mod.semi_lagrangian_available())

    def test_available_probe_matches_the_installed_dinosaur(self):
        from dinosaur import primitive_equations

        from jcm.dycore.dinosaur.dycore import semi_lagrangian_available

        import importlib.util

        expected = all(
            hasattr(primitive_equations, n)
            for n in ("SemiLagrangianPrimitiveEquations",
                      "SemiLagrangianPrimitiveEquationsHybrid",
                      "_semi_lagrangian_transport_with_low_order_tracers")
        ) and importlib.util.find_spec(
            "dinosaur.lagrange_interpolation") is not None
        if expected:
            from dinosaur import lagrange_interpolation
            expected = hasattr(lagrange_interpolation, "level_clamp_bounds")
        self.assertEqual(semi_lagrangian_available(), expected)

    def test_a_dinosaur_without_the_window_clamp_is_not_usable(self):
        from unittest import mock

        from dinosaur import lagrange_interpolation

        from jcm.dycore.dinosaur import dycore as dycore_mod

        with mock.patch.object(lagrange_interpolation, "level_clamp_bounds"):
            self.assertTrue(dycore_mod.semi_lagrangian_available())
        saved = lagrange_interpolation.level_clamp_bounds
        del lagrange_interpolation.level_clamp_bounds
        try:
            self.assertFalse(dycore_mod.semi_lagrangian_available())
        finally:
            lagrange_interpolation.level_clamp_bounds = saved


def _sl_available() -> bool:
    from jcm.dycore.dinosaur.dycore import semi_lagrangian_available

    return semi_lagrangian_available()


def _small_dycore(**kwargs):
    from jcm.dycore.dinosaur.dycore import DinosaurDycore
    from jcm.physics.speedy.speedy_coords import get_speedy_coords
    from jcm.terrain import TerrainData

    coords = get_speedy_coords(layers=8, spectral_truncation=21)
    return DinosaurDycore(
        coords=coords,
        terrain=TerrainData.aquaplanet(coords),
        dt_seconds=2400.0,
        **kwargs,
    )


@unittest.skipUnless(_sl_available(), "needs the semi-Lagrangian dinosaur")
class AdvectionSelectionTest(unittest.TestCase):
    """``advection`` selection: explicit, physics-decided, and the #521 warning.

    Eulerian spectral transport is meant for tracer-free physics (SPEEDY
    declares it — it carries no extra tracers and SL costs ~4x its CPU step
    for nothing). Spectral transport of a sharp tracer rings negative and
    NaN'd the aerosol microphysics (#521), so the physics-decided mode never
    picks it for tracers, and an explicit request with tracers warns.
    """

    def _dust(self):
        from jcm.physics.physics_term import TracerSpec

        return {"dust": TracerSpec(name="dust")}

    def test_unknown_scheme_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "advection must be one of"):
            _small_dycore(advection="spectral")

    def test_explicit_eulerian_builds_the_spectral_core(self):
        from dinosaur import primitive_equations

        dycore = _small_dycore(advection="eulerian")
        self.assertEqual(dycore.advection, "eulerian")
        self.assertIsInstance(dycore.primitive, primitive_equations.PrimitiveEquations)
        self.assertNotIsInstance(
            dycore.primitive, primitive_equations.SemiLagrangianPrimitiveEquations)
        self.assertEqual(dycore._nodal_tracers, ())

    def test_explicit_eulerian_with_tracers_warns(self):
        with self.assertLogs("jcm.dycore.dinosaur.dycore", "WARNING") as logs:
            dycore = _small_dycore(advection="eulerian", tracer_specs=self._dust())
        self.assertIn("#521", logs.output[0])
        self.assertEqual(dycore.advection, "eulerian")

    def test_unresolved_default_is_semi_lagrangian(self):
        dycore = _small_dycore()
        self.assertIsNone(dycore.advection_requested)
        self.assertEqual(dycore.advection, "semi_lagrangian")

    def test_auto_mode_adopts_a_tracer_free_eulerian_preference(self):
        dycore = _small_dycore()
        self.assertEqual(dycore.resolve_advection("eulerian"), "eulerian")
        self.assertEqual(dycore._nodal_tracers, ())

    def test_auto_mode_keeps_tracers_semi_lagrangian(self):
        dycore = _small_dycore(tracer_specs=self._dust())
        self.assertEqual(dycore.resolve_advection("eulerian"), "semi_lagrangian")
        self.assertEqual(tuple(dycore.primitive.nodal_tracers),
                         ("dust", "specific_humidity"))

    def test_auto_mode_leaves_eulerian_when_tracers_arrive(self):
        dycore = _small_dycore()
        dycore.resolve_advection("eulerian")
        dycore.tracer_specs = self._dust()
        self.assertEqual(dycore.advection, "semi_lagrangian")
        self.assertEqual(tuple(dycore.primitive.nodal_tracers),
                         ("dust", "specific_humidity"))

    def test_explicit_choice_beats_the_physics_preference(self):
        dycore = _small_dycore(advection="semi_lagrangian")
        self.assertEqual(dycore.resolve_advection("eulerian"), "semi_lagrangian")

    def test_bad_physics_preference_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "preferred_advection"):
            _small_dycore().resolve_advection("spectral")

    def test_model_resolves_speedy_to_eulerian(self):
        from jcm.model import Model
        from jcm.physics.speedy.speedy_terms import speedy_physics

        model = Model(coords=_small_dycore().coords, physics=speedy_physics())
        self.assertEqual(model.dycore.advection, "eulerian")
        # Explicit dycore in auto mode resolves the same way.
        model = Model(_small_dycore(), physics=speedy_physics())
        self.assertEqual(model.dycore.advection, "eulerian")

    def test_model_puts_speedy_plus_tracers_on_semi_lagrangian(self):
        from typing import ClassVar

        from jcm.model import Model
        from jcm.physics.physics_term import PhysicsTerm, TracerSpec
        from jcm.physics.speedy.speedy_terms import speedy_physics
        from jcm.physics_interface import PhysicsTendency

        class DustTerm(PhysicsTerm):
            name: ClassVar[str] = "dust_term"
            category: ClassVar[str] = "test"

            @classmethod
            def required_tracers(cls):
                return (TracerSpec("dust"),)

            def __call__(self, state, diagnostics, forcing, terrain):
                return PhysicsTendency.zeros(state.temperature.shape), diagnostics

        physics = speedy_physics() + DustTerm()
        self.assertEqual(physics.preferred_advection(), "eulerian")
        model = Model(_small_dycore(), physics=physics)
        self.assertEqual(model.dycore.advection, "semi_lagrangian")
        self.assertIn("dust", model.dycore.primitive.nodal_tracers)

    def test_model_leaves_held_suarez_semi_lagrangian(self):
        from jcm.model import Model
        from jcm.physics.held_suarez.held_suarez_physics import held_suarez_physics

        model = Model(_small_dycore(), physics=held_suarez_physics())
        self.assertEqual(model.dycore.advection, "semi_lagrangian")

    def test_eulerian_speedy_steps_finite(self):
        import jax
        import numpy as np

        from jcm.forcing import ForcingData
        from jcm.model import Model
        from jcm.physics.speedy.speedy_terms import speedy_physics

        dycore = _small_dycore(advection="eulerian")
        model = Model(dycore, physics=speedy_physics())
        preds = model.run(
            forcing=ForcingData.zeros(dycore.coords.horizontal.nodal_shape),
            save_interval=0.25, total_time=0.5)
        for leaf in jax.tree_util.tree_leaves(preds.dynamics):
            self.assertTrue(np.all(np.isfinite(np.asarray(leaf))))


@unittest.skipUnless(_sl_available(), "needs the semi-Lagrangian dinosaur")
class TracerRegistrationSyncTest(unittest.TestCase):
    """Late tracer registration must reconfigure the SL transport.

    ``Model.__init__`` writes ``dycore.tracer_specs`` after construction
    (the supported pre-built-dycore path ships default empty specs). The
    nodal registration is baked into the primitive, filters and step
    function, so that write has to rebuild them — otherwise every
    late-registered tracer would silently ride modal, defeating the
    nodal/monotone transport guarantee (#625 review P1).
    """

    def test_assigning_tracer_specs_rebuilds_the_nodal_registration(self):
        from jcm.physics.physics_term import TracerSpec

        dycore = _small_dycore()
        self.assertEqual(dycore.primitive.nodal_tracers, ("specific_humidity",))

        stale_primitive = dycore.primitive
        dycore.tracer_specs = {"dust": TracerSpec(name="dust")}
        self.assertIsNot(dycore.primitive, stale_primitive)
        self.assertEqual(tuple(dycore.primitive.nodal_tracers),
                         ("dust", "specific_humidity"))

    def test_reassigning_identical_specs_does_not_rebuild(self):
        from jcm.physics.physics_term import TracerSpec

        specs = {"dust": TracerSpec(name="dust")}
        dycore = _small_dycore(tracer_specs=specs)
        primitive = dycore.primitive
        dycore.tracer_specs = dict(specs)
        self.assertIs(dycore.primitive, primitive)

    def test_model_with_prebuilt_dycore_registers_physics_tracers(self):
        from typing import ClassVar

        from jcm.model import Model
        from jcm.physics.composable_physics import ComposablePhysics
        from jcm.physics.physics_term import PhysicsTerm, TracerSpec
        from jcm.physics_interface import PhysicsTendency

        class TracerTerm(PhysicsTerm):
            name: ClassVar[str] = "tracer_term"
            category: ClassVar[str] = "test"

            @classmethod
            def required_tracers(cls):
                return (TracerSpec("test_tracer"),)

            def __call__(self, state, diagnostics, forcing, terrain):
                return PhysicsTendency.zeros(state.temperature.shape), diagnostics

        # The supported pre-built-dycore path: specs default empty here...
        dycore = _small_dycore()
        model = Model(dycore, physics=ComposablePhysics(terms=[TracerTerm()]))
        # ...and Model's post-construction sync must reach the primitive.
        self.assertIn("test_tracer", model.dycore.primitive.nodal_tracers)


@unittest.skipUnless(_sl_available(), "needs the semi-Lagrangian dinosaur")
class OffCenteringDefaultTest(unittest.TestCase):
    """Direct construction must default to the validated off-centering.

    Zero off-centering is unstable over real orography (see
    docs/source/design/dinosaur_sl_jam_configuration.md), so the
    constructor default has to match the runner's validated value rather
    than silently handing non-Hydra users the unstable configuration
    (#625 review P1).
    """

    def test_constructor_default_is_the_shared_constant(self):
        from jcm.dycore.dinosaur.dycore import DEFAULT_OFF_CENTERING

        self.assertEqual(DEFAULT_OFF_CENTERING, 0.2)
        self.assertEqual(_small_dycore().off_centering, DEFAULT_OFF_CENTERING)

    def test_sl_options_still_override(self):
        dycore = _small_dycore(sl_options={"off_centering": 0.05})
        self.assertEqual(dycore.off_centering, 0.05)

    def test_interpolation_windows_cover_what_the_flow_can_reach(self):
        """Dinosaur limits a displacement to the stencil window.

        The meridional default has to cover the fastest wind the model can
        hold in one step, and the vertical one the measured level-crossing
        rate with its margin, scaled with the step and the number of levels.
        """
        import math

        from jcm.dycore.dinosaur.dycore import (
            _SL_LEVELS_PER_SECOND, _SL_MAX_WIND)

        dycore = _small_dycore()
        primitive = dycore._primitive
        dy = (math.pi * float(dycore.constants.rearth)
              / dycore.coords.horizontal.latitude_nodes)
        self.assertGreaterEqual(
            primitive.max_lat_shift * dy, _SL_MAX_WIND * dycore.dt_seconds)
        self.assertGreaterEqual(primitive.max_vertical_shift, 2)
        self.assertGreaterEqual(
            primitive.max_vertical_shift,
            _SL_LEVELS_PER_SECOND * dycore.dt_seconds
            * dycore.coords.vertical.layers)
        # The reference point of the rule: L47 with a 12-minute step.
        self.assertEqual(
            max(2, math.ceil(_SL_LEVELS_PER_SECOND * 720.0 * 47)), 2)
        self.assertEqual(
            max(2, math.ceil(_SL_LEVELS_PER_SECOND * 720.0 * 95)), 3)

        tuned = _small_dycore(
            sl_options={"max_lat_shift": 9, "max_vertical_shift": 3})
        self.assertEqual(tuned._primitive.max_lat_shift, 9)
        self.assertEqual(tuned._primitive.max_vertical_shift, 3)


@unittest.skipUnless(_sl_available(), "needs the semi-Lagrangian dinosaur")
class TracerMassFixerTest(unittest.TestCase):
    """The SL global mass fixer (#713).

    Semi-Lagrangian transport does not conserve tracer mass; with the
    quasi-monotone limiter the error is systematically POSITIVE wherever
    strong sinks leave sharp minima (the limiter can only add mass when it
    clips an interpolation undershoot at a minimum). The 2026-08 aerosol
    runaway compounded exactly this. The fixer restores each nodal
    tracer's global ``integral(q dp)`` to its pre-transport value every
    step.
    """

    def setUp(self):
        # The fixer closes integral(q dp) to roundoff, so the closure
        # assertions below only hold in float64: in float32 the residual is
        # ~1e-6, the precision of the sum itself rather than a transport leak.
        import jax

        prior = jax.config.read("jax_enable_x64")
        jax.config.update("jax_enable_x64", True)
        self.addCleanup(jax.config.update, "jax_enable_x64", prior)

    def _dycore_with_tracer(self):
        from jcm.physics.physics_term import TracerSpec

        dycore = _small_dycore(
            tracer_specs={"dust": TracerSpec(name="dust")},
        )
        state = dycore.initial_state(None, random_seed=0)
        return dycore, state

    def _mass(self, dycore, state):
        import jax.numpy as jnp
        import numpy as np

        w = np.asarray(dycore.coords.horizontal.quadrature_weights)
        dp = dycore._nodal_tracer_column_weight(state)
        return float(jnp.sum(state.tracers["dust"] * dp * w))

    def test_fixer_restores_transport_mass_error(self):
        import jax.numpy as jnp

        dycore, state = self._dycore_with_tracer()
        # A rough positive field (the regime where SL leaks).
        q = 1e-9 * (1.0 + 0.9 * jnp.sin(
            jnp.arange(state.tracers["dust"].size, dtype=jnp.float64)
        ).reshape(state.tracers["dust"].shape))
        state.tracers = {**state.tracers, "dust": jnp.abs(q)}
        # Fabricate a 1% transport gain on the same state.
        gained = state.replace(
            tracers={**state.tracers, "dust": 1.01 * state.tracers["dust"]},
        )
        fixed = dycore._fix_nodal_tracer_mass(state, gained)
        self.assertAlmostEqual(
            self._mass(dycore, fixed) / self._mass(dycore, state), 1.0,
            places=10,
        )

    def test_fixer_guards_empty_fields_and_clips(self):
        import jax.numpy as jnp
        import numpy as np

        dycore, state = self._dycore_with_tracer()
        zero = state.replace(
            tracers={**state.tracers,
                     "dust": jnp.zeros_like(state.tracers["dust"])},
        )
        # Zero reference AND zero current: passes through untouched.
        out = dycore._fix_nodal_tracer_mass(zero, zero)
        np.testing.assert_array_equal(np.asarray(out.tracers["dust"]), 0.0)
        # A 10x discrepancy is not interpolation error: the clip bounds the
        # correction at 1.5x rather than silently absorbing a real bug.
        small = state.replace(
            tracers={**state.tracers,
                     "dust": jnp.full_like(state.tracers["dust"], 1e-10)},
        )
        big = state.replace(
            tracers={**state.tracers,
                     "dust": jnp.full_like(state.tracers["dust"], 1e-9)},
        )
        out = dycore._fix_nodal_tracer_mass(big, small)
        np.testing.assert_allclose(
            np.asarray(out.tracers["dust"]), 1.5e-10, rtol=1e-6,
        )

    def test_step_conserves_nodal_tracer_mass(self):
        import jax.numpy as jnp

        dycore, state = self._dycore_with_tracer()
        # Sharp positive blob: the hard case for SL conservation.
        shape = state.tracers["dust"].shape
        q = jnp.zeros(shape, dtype=jnp.float64)
        q = q.at[:, 10:14, 20:24].set(1e-8)
        state.tracers = {**state.tracers, "dust": q}
        m0 = self._mass(dycore, state)
        s = state
        for _ in range(5):
            s = dycore.step(s, None)
        m5 = self._mass(dycore, s)
        # ps evolves, so integral(q dp) is conserved per step against the
        # step's own reference; over 5 dry adiabatic steps the drift must
        # be at the clip/roundoff level, not the raw SL leak.
        self.assertAlmostEqual(m5 / m0, 1.0, places=6)


def _moist_l47_dycore(**sl_options):
    """T21, ECHAM L47 hybrid SL dycore with explicit ``sl_options``."""
    from jcm.dycore.dinosaur.dycore import DinosaurDycore
    from jcm.physics.echam.echam_levels import get_echam_levels
    from jcm.terrain import TerrainData
    from jcm.utils import get_coords

    coords = get_coords(get_echam_levels(47), spectral_truncation=21)
    return DinosaurDycore(
        coords=coords, terrain=TerrainData.aquaplanet(coords),
        dt_seconds=2400.0, advection="semi_lagrangian",
        sl_options=sl_options,
    )


def _moist_divergent_state(dycore, divergence=2e-5):
    """Build a humid, vertically moving state: the regime where SL leaks water.

    Humidity is convex in σ (``q ∝ σ³``, as the real profile is in the
    troposphere), and a resolved first-baroclinic-mode divergence
    (convergence below, divergence aloft, ``cos(πσ)``) drives the vertical
    displacements at which linear interpolation over-reads a convex profile.
    """
    import jax
    import jax.numpy as jnp

    import jcm.constants as c

    state = dycore.initial_state(None, random_seed=0)
    grid = dycore.coords.horizontal
    sig_half = (np.asarray(dycore._a_half) / c.p0
                + np.asarray(dycore._b_half))
    sig = jnp.asarray(0.5 * (sig_half[1:] + sig_half[:-1]))[:, None, None]
    lat = jnp.asarray(grid.latitudes)[None, None, :]
    q = 0.018 * sig ** 3 * (0.3 + 0.7 * jnp.cos(lat) ** 2) * jnp.ones(
        (1,) + grid.nodal_shape)
    noise = jax.random.normal(jax.random.PRNGKey(1), (1,) + grid.nodal_shape)
    div = grid.clip_wavenumbers(grid.to_modal(
        divergence * noise * jnp.cos(jnp.pi * sig)))
    m = jnp.arange(div.shape[-2])[None, :, None]
    total = jnp.arange(div.shape[-1])[None, None, :]
    div = div * (m < 8) * (total < 8)
    # Stored the way the core carries humidity: on the grid under
    # ``nodal_humidity``, spectral coefficients otherwise.
    q = q if dycore.nodal_humidity else grid.to_modal(q)
    return state.replace(
        divergence=div,
        tracers={**state.tracers, "specific_humidity": q},
    )


def _global_water(dycore, state):
    """Global-mean column water vapour [kg/m²] of a hybrid dycore state."""
    import jax.numpy as jnp

    import jcm.constants as c

    grid = dycore.coords.horizontal
    w = jnp.asarray(grid.quadrature_weights)
    q = state.tracers["specific_humidity"]
    if not dycore.nodal_humidity:
        q = grid.to_nodal(q)
    dp = dycore._nodal_tracer_column_weight(state)
    total = jnp.sum(q * dp * w) / jnp.sum(w * jnp.ones(grid.nodal_shape))
    return float(total) / c.grav


@unittest.skipUnless(_sl_available(), "needs the semi-Lagrangian dinosaur")
class HumidityMassConservationTest(unittest.TestCase):
    """The SL step's global water budget closes, for either humidity storage.

    ``specific_humidity`` rides the SL core on the grid (``nodal_humidity``,
    the default) or as spectral coefficients. Dinosaur's SL transport
    does not conserve ``∫ q·dp``, and with linear vertical interpolation the
    error is a one-signed SOURCE, because linear interpolation over-reads a
    convex profile whatever the direction of the vertical motion: at T63L47
    it was +0.24 mm/day, ~9 % of precipitation. Cubic vertical interpolation
    removes the systematic error and the humidity mass fixer closes what is
    left to round-off: the modal fixer for a spectral humidity, the nodal
    tracers' local and global fixers for a gridpoint one.

    One simulated day at T21 on the ECHAM L47 grid, from a humid state with
    resolved vertical motion, and a gridpoint moistening tendency so the
    physics term and its spectral projection are in the budget too. The
    budget residual is ``S = ΔW/Δt − ∫P dp/g`` [mm/day].
    """

    _STEPS = 36

    @classmethod
    def setUpClass(cls):
        cls.residual = {}
        for name, opts in {
            "linear": dict(vertical_interpolation_order="linear",
                           humidity_mass_fixer=False, nodal_humidity=False),
            "cubic": dict(vertical_interpolation_order="cubic",
                          humidity_mass_fixer=False, nodal_humidity=False),
            "cubic+fixer": dict(vertical_interpolation_order="cubic",
                                humidity_mass_fixer=True, nodal_humidity=False),
            "nodal linear": dict(vertical_interpolation_order="linear",
                                 mass_fixer=False, nodal_humidity=True),
            "nodal cubic+fixers": dict(vertical_interpolation_order="cubic",
                                       nodal_humidity=True),
        }.items():
            cls.residual[name] = cls._budget_residual(_moist_l47_dycore(**opts))

    @classmethod
    def _budget_residual(cls, dycore):
        import jax
        import jax.numpy as jnp

        import jcm.constants as c
        from jcm.physics_interface import PhysicsTendency

        state = _moist_divergent_state(dycore)
        grid_state = dycore.to_physics_state(state)
        shape = grid_state.temperature.shape
        # A grid-scale-noisy moistening, so part of it lies beyond the
        # truncation and the projection is exercised.
        noise = jax.random.uniform(jax.random.PRNGKey(2), shape)
        dqdt = 1e-9 * (1.0 + noise)
        tendency = PhysicsTendency(
            u_wind=jnp.zeros(shape), v_wind=jnp.zeros(shape),
            temperature=jnp.zeros(shape), specific_humidity=dqdt,
        )
        ps = grid_state.normalized_surface_pressure * c.p0
        a = jnp.asarray(dycore._a_half)[:, None, None]
        b = jnp.asarray(dycore._b_half)[:, None, None]
        dp_phys = jnp.diff(a + b * ps[None], axis=0)
        w = np.asarray(dycore.coords.horizontal.quadrature_weights)
        column = np.asarray(jnp.sum(dqdt * dp_phys, 0))
        source = float(np.sum(column * w) / np.sum(w * np.ones(ps.shape))) / c.grav
        step = jax.jit(lambda s: dycore.step(s, tendency))
        w0 = _global_water(dycore, state)
        for _ in range(cls._STEPS):
            state = step(state)
        seconds = cls._STEPS * dycore.dt_seconds
        dwdt = (_global_water(dycore, state) - w0) / seconds
        return (dwdt - source) * 86400.0

    def test_linear_vertical_interpolation_is_a_water_source(self):
        # The case is sensitive: without either remedy the budget is open.
        self.assertGreater(self.residual["linear"], 0.1)

    def test_cubic_alone_closes_within_two_hundredths_of_a_mm_per_day(self):
        self.assertLess(abs(self.residual["cubic"]), 0.02)

    def test_the_humidity_fixer_closes_to_round_off(self):
        # float32 global sums: ~1e-5 mm/day is the precision of the
        # integral itself, not a transport leak.
        self.assertLess(abs(self.residual["cubic+fixer"]), 1e-3)

    def test_gridpoint_humidity_needs_the_fixers_too(self):
        # The nodal transport leaks as well without a fixer ...
        self.assertGreater(abs(self.residual["nodal linear"]), 0.1)

    def test_the_nodal_fixers_close_gridpoint_humidity_to_round_off(self):
        # ... and the nodal tracers' fixers close it.
        self.assertLess(abs(self.residual["nodal cubic+fixers"]), 1e-3)


@unittest.skipUnless(_sl_available(), "needs the semi-Lagrangian dinosaur")
class HumidityMassFixerTest(unittest.TestCase):
    """``_fix_humidity_mass`` restores ``∫ q·dp`` exactly, and only under SL."""

    def setUp(self):
        import jax

        prior = jax.config.read("jax_enable_x64")
        jax.config.update("jax_enable_x64", True)
        self.addCleanup(jax.config.update, "jax_enable_x64", prior)

    def _mass(self, dycore, state):
        import jax.numpy as jnp

        grid = dycore.coords.horizontal
        w = jnp.asarray(grid.quadrature_weights)
        q = grid.to_nodal(state.tracers["specific_humidity"])
        return float(jnp.sum(q * dycore._nodal_tracer_column_weight(state) * w))

    def test_restores_a_transport_gain(self):
        dycore = _moist_l47_dycore(nodal_humidity=False)
        state = _moist_divergent_state(dycore)
        q = state.tracers["specific_humidity"]
        gained = state.replace(
            tracers={**state.tracers, "specific_humidity": 1.01 * q})
        fixed = dycore._fix_humidity_mass(state, gained)
        self.assertAlmostEqual(
            self._mass(dycore, fixed) / self._mass(dycore, state), 1.0,
            places=10)

    def test_a_dry_state_passes_through_bit_for_bit(self):
        dycore = _small_dycore(sl_options={"nodal_humidity": False})
        state = dycore.initial_state(None, random_seed=0)
        out = dycore._fix_humidity_mass(state, state)
        np.testing.assert_array_equal(
            np.asarray(out.tracers["specific_humidity"]),
            np.asarray(state.tracers["specific_humidity"]))

    def test_defaults(self):
        dycore = _small_dycore()
        self.assertEqual(dycore.vertical_interpolation_order, "cubic")
        self.assertEqual(dycore.primitive.vertical_interpolation_order, "cubic")
        self.assertTrue(dycore.humidity_mass_fixer)
        self.assertTrue(dycore.local_mass_fixer)  # #1062
        # ``mass_fixer=False`` switches every fixer off, humidity and the
        # nodal tracers' local fixer alike.
        off = _small_dycore(sl_options={"mass_fixer": False})
        self.assertFalse(off.humidity_mass_fixer)
        self.assertFalse(off.local_mass_fixer)

    def test_grids_below_four_levels_default_to_linear(self):
        from jcm.dycore.dinosaur.dycore import DinosaurDycore
        from jcm.physics.speedy.speedy_coords import get_speedy_coords
        from jcm.terrain import TerrainData

        coords = get_speedy_coords(layers=3, spectral_truncation=21)
        dycore = DinosaurDycore(coords=coords,
                                terrain=TerrainData.aquaplanet(coords),
                                dt_seconds=2400.0)
        self.assertEqual(dycore.vertical_interpolation_order, "linear")

    def test_an_unknown_order_is_rejected(self):
        with self.assertRaises(ValueError):
            _small_dycore(sl_options={"vertical_interpolation_order": "quintic"})

    def test_the_eulerian_step_runs_no_fixer(self):
        # Eulerian transport is flux-consistent: its step stays exactly the
        # tendency add, the dynamics and the filters, so tracer-free SPEEDY on
        # the Eulerian core is bit-identical to a build without the fixer.
        import jax
        import jax.numpy as jnp

        from jcm.physics_interface import PhysicsTendency

        dycore = _small_dycore(advection="eulerian")
        state = dycore.initial_state(None, random_seed=0)
        grid = dycore.coords.horizontal
        q = 0.01 * jnp.ones((dycore.coords.vertical.layers,) + grid.nodal_shape)
        state = state.replace(
            tracers={**state.tracers, "specific_humidity": grid.to_modal(q)})
        shape = q.shape
        tendency = PhysicsTendency(
            u_wind=jnp.zeros(shape), v_wind=jnp.zeros(shape),
            temperature=jnp.zeros(shape),
            specific_humidity=1e-9 * jax.random.uniform(
                jax.random.PRNGKey(0), shape))
        got = dycore.step(state, tendency)
        expected = dycore._dynamics_step_fn(
            dycore._apply_physics_tendency(state, tendency))
        for f in dycore._filters:
            expected = f(state, expected)
        for a, b in zip(jax.tree_util.tree_leaves(got),
                        jax.tree_util.tree_leaves(expected)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


class AfterPhysicsStateTest(unittest.TestCase):
    """``after_physics_state`` is the state the dynamics really starts from.

    It differs from the gridpoint add ``x + dt·P`` by what the spectral
    projection of the tendency drops (temperature, and humidity when it is
    stored spectrally), and it equals the state ``step`` hands to its
    dynamics.
    """

    def _setup(self, nodal_humidity=True):
        import jax
        import jax.numpy as jnp

        from jcm.physics.physics_term import TracerSpec
        from jcm.physics_interface import PhysicsTendency

        dycore = _small_dycore(tracer_specs={"qc": TracerSpec(name="qc")},
                               sl_options={"nodal_humidity": nodal_humidity})
        state = dycore.initial_state(None, random_seed=0)
        grid = dycore.to_physics_state(state)
        shape = grid.temperature.shape
        # Grid-scale noise: plenty of it lies beyond the T21 truncation.
        noise = jax.random.normal(jax.random.PRNGKey(3), shape)
        tendency = PhysicsTendency(
            u_wind=jnp.zeros(shape), v_wind=jnp.zeros(shape),
            temperature=1e-4 * noise,
            specific_humidity=1e-9 * jnp.abs(noise),
            tracers={"qc": 1e-10 * jnp.abs(noise)},
        )
        return dycore, state, grid, tendency

    def test_differs_from_the_gridpoint_add_by_the_projection_residual(self):
        import numpy as np

        from jcm.dycore.base import DynamicalCore

        dycore, state, grid, tendency = self._setup(nodal_humidity=False)
        after = dycore.after_physics_state(state, tendency)
        naive = DynamicalCore.after_physics_state(dycore, state, tendency)
        dt = dycore.dt_seconds
        for name in ("temperature", "specific_humidity"):
            residual = np.asarray(getattr(after, name) - getattr(naive, name))
            added = dt * np.asarray(getattr(tendency, name))
            # A large share of grid-scale noise is truncated away.
            rel = np.sqrt(np.mean(residual ** 2)) / np.sqrt(np.mean(added ** 2))
            self.assertGreater(rel, 0.1, name)
        # The semi-Lagrangian qc stays nodal: no projection, no residual.
        np.testing.assert_allclose(np.asarray(after.tracers["qc"]),
                                   np.asarray(naive.tracers["qc"]),
                                   rtol=1e-6, atol=1e-14)

    def test_equals_what_step_advances_from(self):
        for nodal_humidity in (True, False):
            with self.subTest(nodal_humidity=nodal_humidity):
                self._check_equals_what_step_advances_from(nodal_humidity)

    def _check_equals_what_step_advances_from(self, nodal_humidity):
        import numpy as np

        from jcm.dycore.dinosaur.state_bridge import dynamics_state_to_physics_state

        dycore, state, grid, tendency = self._setup(nodal_humidity)
        after = dycore.after_physics_state(state, tendency)
        # With the dynamics, the filters and the mass fixer switched off,
        # ``step`` returns exactly the state it would have advanced from.
        dycore._dynamics_step_fn = lambda s: s
        dycore._filters = []
        dycore._sl_options = {**dycore._sl_options, "mass_fixer": False}
        advanced_from = dynamics_state_to_physics_state(
            dycore.step(state, tendency), dycore._primitive,
            tracer_specs=dycore.tracer_specs,
            nodal_tracers=dycore._nodal_tracers)
        for name in ("temperature", "specific_humidity", "u_wind", "v_wind"):
            np.testing.assert_array_equal(np.asarray(getattr(after, name)),
                                          np.asarray(getattr(advanced_from, name)))
        np.testing.assert_array_equal(np.asarray(after.tracers["qc"]),
                                      np.asarray(advanced_from.tracers["qc"]))

    def test_no_tendency_is_the_unfiltered_state(self):
        import numpy as np

        dycore, state, grid, _ = self._setup()
        after = dycore.after_physics_state(state, None)
        np.testing.assert_array_equal(np.asarray(after.temperature),
                                      np.asarray(grid.temperature))


@unittest.skipUnless(_sl_available(), "needs the semi-Lagrangian dinosaur")
class NodalHumidityTest(unittest.TestCase):
    """``sl_options['nodal_humidity']``: humidity carried on the grid.

    On by default. The physics increment of humidity then reaches the state
    whole at every grid point (ECHAM keeps humidity on the grid), while
    temperature is still projected onto the spectral basis.
    """

    def _setup(self, nodal):
        import jax
        import jax.numpy as jnp

        from jcm.physics.physics_term import TracerSpec
        from jcm.physics_interface import PhysicsTendency

        dycore = _small_dycore(tracer_specs={"qc": TracerSpec(name="qc")},
                               sl_options={"nodal_humidity": nodal})
        grid0 = dycore.to_physics_state(dycore.initial_state(None, random_seed=0))
        # A moist, positive humidity field so the transport has work to do.
        shape = grid0.temperature.shape
        q = 1e-3 * (1.0 + 0.5 * jax.random.uniform(jax.random.PRNGKey(1), shape))
        state = dycore.initial_state(grid0.copy(specific_humidity=q))
        noise = jax.random.normal(jax.random.PRNGKey(3), shape)
        tendency = PhysicsTendency(
            u_wind=jnp.zeros(shape), v_wind=jnp.zeros(shape),
            temperature=1e-4 * noise,
            specific_humidity=1e-9 * noise,
            tracers={"qc": jnp.zeros(shape)},
        )
        return dycore, state, tendency

    def test_on_by_default_and_opt_out(self):
        dycore = _small_dycore()
        self.assertTrue(dycore.nodal_humidity)
        self.assertIn("specific_humidity", dycore._nodal_tracers)
        off = _small_dycore(sl_options={"nodal_humidity": False})
        self.assertFalse(off.nodal_humidity)
        self.assertNotIn("specific_humidity", off._nodal_tracers)
        # The Eulerian core has no nodal storage: the flag does not apply.
        eulerian = _small_dycore(advection="eulerian")
        self.assertFalse(eulerian.nodal_humidity)
        self.assertNotIn("specific_humidity", eulerian._nodal_tracers)

    def test_humidity_increment_is_applied_whole(self):
        import numpy as np

        from jcm.dycore.base import DynamicalCore

        dycore, state, tendency = self._setup(nodal=True)
        self.assertEqual(state.tracers["specific_humidity"].shape,
                         dycore.to_physics_state(state).specific_humidity.shape)
        after = dycore.after_physics_state(state, tendency)
        naive = DynamicalCore.after_physics_state(dycore, state, tendency)
        np.testing.assert_allclose(np.asarray(after.specific_humidity),
                                   np.asarray(naive.specific_humidity),
                                   rtol=1e-6, atol=1e-14)
        # Temperature stays spectral: its grid-scale increment is still cut.
        residual = np.asarray(after.temperature - naive.temperature)
        self.assertGreater(np.abs(residual).max(), 1e-3 * dycore.dt_seconds * 1e-4)

    def test_step_is_finite_and_conserves_humidity_mass(self):
        import numpy as np

        dycore, state, tendency = self._setup(nodal=True)
        after = dycore._apply_physics_tendency(state, tendency)
        new = dycore.step(state, tendency)
        q = np.asarray(new.tracers["specific_humidity"])
        self.assertTrue(np.all(np.isfinite(q)))
        self.assertGreaterEqual(q.min(), 0.0)
        w = np.asarray(dycore.coords.horizontal.quadrature_weights)

        def mass(s):
            dp = np.asarray(dycore._nodal_tracer_column_weight(s))
            return float(np.sum(np.asarray(s.tracers["specific_humidity"]) * dp * w))

        np.testing.assert_allclose(mass(new), mass(after), rtol=1e-5)

    def test_gradients_through_the_gridpoint_humidity_step(self):
        """The humidity step stays differentiable with humidity on the grid.

        The quasi-monotone limiter makes the transport piecewise smooth, so
        the AD/difference agreement is checked to a loose tolerance in one
        direction; the point is that the derivative of the stored humidity
        with respect to the humidity and its physics increment is finite and
        is the derivative of the step, not a zeroed or NaN one.
        """
        import jax

        from jcm.testing import check_gradients

        dycore, state, tendency = self._setup(nodal=True)
        q0 = state.tracers["specific_humidity"]

        def stored_q(q, dqdt):
            s = state.replace(tracers={**state.tracers, "specific_humidity": q})
            new = dycore.step(s, tendency.copy(specific_humidity=dqdt))
            return new.tracers["specific_humidity"]

        g = jax.grad(lambda q: jax.numpy.sum(stored_q(q, tendency.specific_humidity)))(q0)
        self.assertTrue(np.all(np.isfinite(np.asarray(g))))
        self.assertGreater(float(np.abs(np.asarray(g)).max()), 0.0)
        check_gradients(stored_q, (q0, tendency.specific_humidity), rtol=0.05)


def _plain_quotient_fixer(dycore, state_ref, state_new, divide=None):
    """Apply the mass fixer written with a bare ``target / current``.

    The formulation ``DinosaurDycore._fix_nodal_tracer_mass`` must reproduce
    bit for bit, kept here as the reference for the forward and as the control
    for the derivative tests below.
    """
    import jax.numpy as jnp

    if divide is None:
        divide = jnp.divide
    w = jnp.asarray(dycore.coords.horizontal.quadrature_weights)
    dp_ref = dycore._nodal_tracer_column_weight(state_ref)
    dp_new = dycore._nodal_tracer_column_weight(state_new)
    tracers = dict(state_new.tracers)
    for name in dycore._nodal_tracers:
        q_ref, q_new = state_ref.tracers[name], tracers[name]
        target = jnp.sum(q_ref * dp_ref * w)
        current = jnp.sum(q_new * dp_new * w)
        tiny = jnp.asarray(1e-300, dtype=q_new.dtype) if \
            q_new.dtype == jnp.float64 else jnp.asarray(1e-30, q_new.dtype)
        ok = (current > tiny) & (target > tiny)
        safe_current = jnp.where(ok, current, 1.0)
        safe_target = jnp.where(ok, target, 1.0)
        scale = jnp.where(
            ok, jnp.clip(divide(safe_target, safe_current), 2.0 / 3.0, 1.5), 1.0)
        tracers[name] = q_new * scale
    return state_new.replace(tracers=tracers)


@unittest.skipUnless(_sl_available(), "needs the semi-Lagrangian dinosaur")
class TracerMassFixerGradientTest(unittest.TestCase):
    """The mass fixer differentiates finitely whatever the tracer totals are.

    The fixer rescales a tracer by ``target / current``, the ratio of its
    global mass before and after transport, and guards the division with a
    positivity mask. A mask does not bound the *derivative*: the quotient's
    reverse rule needs ``current**-2``, which is ``inf`` in float32 for any
    ``current`` below ~1.08e-19, so a total that is positive but is only a
    rounding residue (a cloud scheme's cancelling corrections in clear air,
    summing to ~1e-21) passes the mask and turns a zero cotangent into ``nan``
    over the whole dynamical state. Every derivative case below sits in that
    band, whose edges follow the working dtype.
    """

    # Global mass totals the forward is compared at, spanning an empty field,
    # a subnormal, the old guard, the unguarded band, an ordinary field and a
    # large one.
    TOTALS = (0.0, 1e-40, 1e-30, 3e-21, 1e-10, 1.0)

    def _setup(self):
        import jax.numpy as jnp
        import numpy as np

        from jcm.physics.physics_term import TracerSpec

        dycore = _small_dycore(tracer_specs={"dust": TracerSpec(name="dust")})
        state = dycore.initial_state(None, random_seed=0)
        dtype = state.tracers["dust"].dtype
        # integral(dp w) over the grid: a uniform tracer of value f has
        # global mass f * measure.
        w = np.asarray(dycore.coords.horizontal.quadrature_weights)
        dp = np.asarray(dycore._nodal_tracer_column_weight(state))
        measure = float((dp * w).sum())

        def with_total(total):
            """Return the state with a uniform ``dust`` field of global mass ``total``."""
            field = jnp.full(state.tracers["dust"].shape, total / measure, dtype)
            return state.replace(tracers={**state.tracers, "dust": field})

        return dycore, state, with_total, dtype

    @staticmethod
    def _unguarded_total(dtype):
        """Return a total above the fixer's guard whose square underflows ``dtype``."""
        import numpy as np

        return 1e-2 * float(np.sqrt(np.finfo(dtype).tiny))

    def test_forward_is_the_plain_quotient_bit_for_bit(self):
        import itertools

        dycore, _, with_total, _ = self._setup()
        for t_ref, t_new in itertools.product(self.TOTALS, self.TOTALS):
            ref, new = with_total(t_ref), with_total(t_new)
            got = dycore._fix_nodal_tracer_mass(ref, new)
            expected = _plain_quotient_fixer(dycore, ref, new)
            np.testing.assert_array_equal(
                np.asarray(got.tracers["dust"]),
                np.asarray(expected.tracers["dust"]),
                err_msg=f"totals ({t_ref}, {t_new})")

    def _pullback(self, dycore, fixer, state_ref, state_new, ct):
        """Reverse-mode pullback of ``fixer`` w.r.t. the new tracer field, jitted."""
        import jax

        def f(q_new):
            return fixer(
                state_ref,
                state_new.replace(tracers={**state_new.tracers, "dust": q_new}),
            ).tracers["dust"]

        @jax.jit
        def run(q_new, cotangent):
            return jax.vjp(f, q_new)[1](cotangent)[0]

        q_new = state_new.tracers["dust"]
        return np.asarray(run(q_new, ct * np.ones_like(q_new)))

    def test_zero_and_unit_cotangents_are_finite_in_the_unguarded_band(self):
        from jcm.testing import inverse_square_quotient

        dycore, _, with_total, dtype = self._setup()
        total = self._unguarded_total(dtype)
        # Before and after transport differ by a rounding-sized fraction, so
        # the ratio is ~1 and unclipped.
        ref, new = with_total(total), with_total(total * (1.0 + 1e-6))
        for ct in (0.0, 1.0):
            grad = self._pullback(
                dycore, dycore._fix_nodal_tracer_mass, ref, new, ct)
            self.assertTrue(np.all(np.isfinite(grad)), ct)
            # Newer JAX division is safe; pin the historical failure rule.
            plain = self._pullback(
                dycore, lambda a, b: _plain_quotient_fixer(
                    dycore, a, b, inverse_square_quotient),
                ref, new, ct)
            self.assertFalse(np.all(np.isfinite(plain)), ct)

    def test_empty_fields_have_a_finite_zero_cotangent_gradient(self):
        dycore, _, with_total, _ = self._setup()
        zero = with_total(0.0)
        grad = self._pullback(
            dycore, dycore._fix_nodal_tracer_mass, zero, zero, 0.0)
        np.testing.assert_array_equal(grad, 0.0)

    def test_step_with_a_residue_tendency_has_a_finite_zero_cotangent_pullback(self):
        # The path the two-step ECHAM gradient takes: a cold-start (empty)
        # tracer receives a rounding-sized physics tendency, the fixer sees
        # totals in the unguarded band, and a zero cotangent must stay zero
        # through the whole dynamical state.
        from unittest import mock

        import jax
        import jax.numpy as jnp

        from jcm.dycore.dinosaur import dycore as dycore_mod
        from jcm.physics_interface import PhysicsTendency
        from jcm.testing import inverse_square_quotient

        dycore, state, with_total, dtype = self._setup()
        state = with_total(0.0)
        measure = float(np.sum(
            np.asarray(dycore._nodal_tracer_column_weight(state))
            * np.asarray(dycore.coords.horizontal.quadrature_weights)))
        total = self._unguarded_total(dtype)
        shape = state.tracers["dust"].shape
        zeros = jnp.zeros(shape, dtype)
        tendency = PhysicsTendency(
            u_wind=zeros, v_wind=zeros, temperature=zeros,
            specific_humidity=zeros,
            tracers={"dust": jnp.full(
                shape, total / measure / dycore.dt_seconds, dtype)},
        )

        def zero_pullback():
            @jax.jit
            def run(s):
                out, vjp = jax.vjp(lambda x: dycore.step(x, tendency), s)
                return vjp(jax.tree.map(jnp.zeros_like, out))[0]

            return jax.tree.leaves(run(state))

        leaves = [np.asarray(x) for x in zero_pullback()]
        self.assertTrue(all(np.all(np.isfinite(x)) for x in leaves))
        # Pin the unsafe derivative without depending on JAX's division rule.
        with mock.patch.object(dycore_mod, "stable_quotient",
                               inverse_square_quotient):
            plain = [np.asarray(x) for x in zero_pullback()]
        self.assertFalse(all(np.all(np.isfinite(x)) for x in plain))

    def test_gradient_matches_a_float64_finite_difference(self):
        # Ordinary field, ratio inside the clip: compare the directional
        # derivative of <ct, fixed(q)> with a central difference of a float64
        # numpy re-implementation (no dependence on the code under test).
        import jax
        import jax.numpy as jnp

        dycore, state, _, dtype = self._setup()
        w = np.asarray(dycore.coords.horizontal.quadrature_weights, np.float64)
        dp = np.asarray(dycore._nodal_tracer_column_weight(state), np.float64)
        rng = np.random.default_rng(0)
        shape = state.tracers["dust"].shape
        q_ref = 1e-9 * (1.0 + 0.5 * rng.random(shape))
        q_new = 1.02 * q_ref * (1.0 + 0.01 * rng.standard_normal(shape))
        ct = rng.standard_normal(shape)
        direction = rng.standard_normal(shape) * q_new

        def numpy_fixed(q):
            scale = np.clip((q_ref * dp * w).sum() / (q * dp * w).sum(),
                            2.0 / 3.0, 1.5)
            return q * scale

        eps = 1e-6
        fd = (np.sum(ct * numpy_fixed(q_new + eps * direction))
              - np.sum(ct * numpy_fixed(q_new - eps * direction))) / (2 * eps)

        ref = state.replace(tracers={
            **state.tracers, "dust": jnp.asarray(q_ref, dtype)})
        new = state.replace(tracers={
            **state.tracers, "dust": jnp.asarray(q_new, dtype)})
        out = np.asarray(dycore._fix_nodal_tracer_mass(ref, new).tracers["dust"])
        np.testing.assert_allclose(out, numpy_fixed(q_new), rtol=1e-5)

        def f(q):
            return dycore._fix_nodal_tracer_mass(
                ref, new.replace(tracers={**new.tracers, "dust": q})
            ).tracers["dust"]

        q0 = jnp.asarray(q_new, dtype)
        _, jvp = jax.jvp(f, (q0,), (jnp.asarray(direction, dtype),))
        vjp = jax.vjp(f, q0)[1](jnp.asarray(ct, dtype))[0]
        forward = float(np.sum(ct * np.asarray(jvp, np.float64)))
        reverse = float(np.sum(np.asarray(vjp, np.float64) * direction))
        np.testing.assert_allclose(forward, fd, rtol=2e-3)
        np.testing.assert_allclose(reverse, fd, rtol=2e-3)


class TrajectoryToXarrayTest(unittest.TestCase):
    """``DinosaurDycore.to_xarray`` converts a real run's predictions.

    The protocol makes each backend own its trajectory conversion, and
    ``ModelPredictions.to_xarray`` (what the chunked CLI writes) delegates
    here, so a direct ``model.dycore.to_xarray(predictions, labels)`` has to
    accept what a run returns — physics diagnostics nested in dicts such as
    ``_prev_step`` and ``water_positivity_correction`` — name them as the
    written files do, and keep the exact ``datetime64`` labels it is given as
    the time axis (#951).
    """

    @classmethod
    def setUpClass(cls):
        from jcm.model import Model
        from jcm.physics.held_suarez.held_suarez_physics import (
            held_suarez_physics,
        )
        from jcm.physics.held_suarez.utils import get_held_suarez_coords
        from jcm.physics.speedy.speedy_coords import get_speedy_coords
        from jcm.physics.speedy.speedy_terms import speedy_physics
        from jcm.terrain import TerrainData

        # The reproduction from the issue, verbatim.
        c = get_held_suarez_coords()
        cls.held_suarez = Model(coords=c, terrain=TerrainData.from_coords(c),
                                time_step=180, physics=held_suarez_physics())
        cls.held_suarez_run = cls.held_suarez.run(
            save_interval="3 hours", total_time="6 hours")

        coords = get_speedy_coords(layers=8, spectral_truncation=21)
        cls.speedy = Model(coords=coords,
                           terrain=TerrainData.from_coords(coords),
                           physics=speedy_physics(), time_step=30.0,
                           start_time="2001-07-01")
        cls.speedy_run = cls.speedy.run(save_interval="1 hour",
                                        total_time="2 hours")
        cls.speedy_means = cls.speedy.run(save_interval="1 hour",
                                          total_time="2 hours",
                                          output_averages=True)

    def _direct(self, model, predictions):
        return model.dycore.to_xarray(predictions._predictions,
                                      predictions.time_labels())

    def test_the_issue_reproduction_converts(self):
        # Raised ``AttributeError: 'dict' object has no attribute 'shape'``.
        predictions = self.held_suarez_run
        self.assertIn("_prev_step", predictions.physics)
        self.assertIn("water_positivity_correction", predictions.physics)
        ds = self._direct(self.held_suarez, predictions)
        self.assertIn("water_positivity_correction.total_water_tendency", ds)
        self.assertFalse([name for name in ds.data_vars
                          if name.startswith("_prev_step")])

    def test_variables_match_what_the_written_file_holds(self):
        """The CLI writes ``ModelPredictions.to_xarray()``; so must this.

        The only variable the wrapper adds is ``time_bounds``; for interval
        means it also drops the categorical diagnostics it lists in
        ``omitted_interval_mean_variables``, which a trajectory conversion
        (before cell methods exist) keeps.
        """
        cases = (("held_suarez", self.held_suarez, self.held_suarez_run),
                 ("speedy", self.speedy, self.speedy_run),
                 ("speedy means", self.speedy, self.speedy_means))
        for name, model, predictions in cases:
            with self.subTest(case=name):
                direct = self._direct(model, predictions)
                written = predictions.to_xarray()
                omitted = written.attrs.get(
                    "omitted_interval_mean_variables", "")
                expected = (set(written.data_vars) - {"time_bounds"}
                            | set(filter(None, omitted.split(","))))
                self.assertEqual(set(direct.data_vars), expected)
                for var in ("temperature", "u_wind"):
                    self.assertEqual(direct[var].dims, written[var].dims)
                    self.assertEqual(direct[var].attrs.get("units"),
                                     written[var].attrs.get("units"))
                    np.testing.assert_array_equal(direct[var].values,
                                                  written[var].values)
        # A SPEEDY run's typed sub-structs are named by field, not position.
        self.assertIn("condensation.precls", self._direct(
            self.speedy, self.speedy_run))
        self.assertIn("iptop", " ".join(
            self.speedy_means.to_xarray().attrs[
                "omitted_interval_mean_variables"].split(",")))

    def test_a_trajectory_fetched_to_the_host_writes_the_same_file(self):
        """Host arrays write the same variables as device arrays.

        ``jax.device_get`` turns every leaf into a numpy array; the file a
        trajectory writes must not depend on where its arrays live.
        """
        import jax

        for model, predictions in ((self.held_suarez, self.held_suarez_run),
                                   (self.speedy, self.speedy_run)):
            on_host = jax.device_get(predictions).with_context(model)
            self.assertEqual(set(on_host.to_xarray().data_vars),
                             set(predictions.to_xarray().data_vars))

    def test_time_axis_is_the_exact_labels_given(self):
        for model, predictions in ((self.held_suarez, self.held_suarez_run),
                                   (self.speedy, self.speedy_run),
                                   (self.speedy, self.speedy_means)):
            labels = predictions.time_labels()
            self.assertTrue(np.issubdtype(labels.dtype, np.datetime64))
            ds = self._direct(model, predictions)
            np.testing.assert_array_equal(ds["time"].values, labels)
        # Dated, not elapsed: the SPEEDY run starts on 2001-07-01.
        np.testing.assert_array_equal(
            self._direct(self.speedy, self.speedy_run)["time"].values,
            np.array(["2001-07-01T01:00", "2001-07-01T02:00"],
                     dtype="datetime64[ms]"))
        # An elapsed-time axis carries no date, so it is refused rather than
        # silently relabelled.
        with self.assertRaisesRegex(TypeError, "datetime64"):
            self.held_suarez.dycore.to_xarray(
                self.held_suarez_run._predictions, np.array([0.125, 0.25]))

    def test_explicit_physics_wins_and_none_bound_is_refused(self):
        from jcm.dycore.dinosaur.dycore import DinosaurDycore

        predictions = self.held_suarez_run
        # Passing the physics explicitly is the same conversion.
        ds = self.held_suarez.dycore.to_xarray(
            predictions._predictions, predictions.time_labels(),
            physics=self.held_suarez.physics)
        self.assertEqual(set(ds.data_vars),
                         set(self._direct(self.held_suarez,
                                          predictions).data_vars))
        # A dycore no Model composed has nothing to name the diagnostics
        # with; that is an error, not a guess at their names.
        standalone = DinosaurDycore(coords=self.held_suarez.coords,
                                    terrain=self.held_suarez.terrain,
                                    dt_seconds=180.0)
        self.assertIsNone(standalone.output_physics)
        with self.assertRaisesRegex(TypeError, "no physics package"):
            standalone.to_xarray(predictions._predictions,
                                 predictions.time_labels())


def _windy_state(dycore, seed=5):
    """Return a state with resolved random wind, temperature and surface pressure."""
    import jax

    state = dycore.initial_state(None, random_seed=0)
    grid = dycore.coords.horizontal
    clean = lambda x: grid.to_modal(grid.to_nodal(x))  # noqa: E731
    k = jax.random.split(jax.random.PRNGKey(seed), 4)
    noise = lambda key, like, scale: clean(  # noqa: E731
        scale * jax.random.normal(key, like.shape, like.dtype))
    return state.replace(
        vorticity=noise(k[0], state.vorticity, 2e-5),
        divergence=noise(k[1], state.divergence, 4e-6),
        temperature_variation=(state.temperature_variation
                               + noise(k[2], state.temperature_variation, 2.0)),
        log_surface_pressure=(state.log_surface_pressure
                              + noise(k[3], state.log_surface_pressure, 0.05)),
    )


def _energy_change(dycore, a, b):
    """Global ``sum w dp (c_p dT + dK)`` and ``sum w dp dK`` from ``a`` to ``b``.

    Formed from field differences (the temperature difference in modal space,
    which is linear), so the float32 rounding of ``c_p T`` does not enter.
    """
    import jax.numpy as jnp

    import jcm.constants as c
    from dinosaur.spherical_harmonic import vor_div_to_uv_nodal

    grid = dycore.coords.horizontal
    ua, va = vor_div_to_uv_nodal(grid, a.vorticity, a.divergence)
    ub, vb = vor_div_to_uv_nodal(grid, b.vorticity, b.divergence)
    dk = 0.5 * ((ub - ua) * (ub + ua) + (vb - va) * (vb + va))
    dt = grid.to_nodal(b.temperature_variation - a.temperature_variation)
    w = dycore._nodal_tracer_column_weight(b) * jnp.asarray(grid.quadrature_weights)
    return float(jnp.sum((c.cpd * dt + dk) * w)), float(jnp.sum(dk * w))


@unittest.skipUnless(_sl_available(), "needs the semi-Lagrangian dinosaur")
class FrictionalHeatingTest(unittest.TestCase):
    """The momentum hyperdiffusion's kinetic-energy loss returned as heat."""

    def test_off_by_default_and_settled_by_the_physics(self):
        dycore = _small_dycore()
        self.assertFalse(dycore.frictional_heating)
        self.assertEqual(len(dycore._filters), 4)
        self.assertTrue(dycore.resolve_frictional_heating(True))
        # div and vor_q fold into one filter that heats.
        self.assertEqual(len(dycore._filters), 3)
        self.assertFalse(dycore.resolve_frictional_heating(None))
        self.assertEqual(len(dycore._filters), 4)

    def test_an_explicit_filter_setting_beats_the_physics(self):
        from jcm.diffusion import DiffusionFilter

        off = DiffusionFilter.default().replace(frictional_heating=False)
        self.assertFalse(_small_dycore(diffusion=off).resolve_frictional_heating(True))
        on = DiffusionFilter.default().replace(frictional_heating=True)
        dycore = _small_dycore(diffusion=on)
        self.assertTrue(dycore.frictional_heating)
        self.assertTrue(dycore.resolve_frictional_heating(None))
        # ``scaled`` keeps the choice.
        self.assertTrue(on.scaled(0.5).frictional_heating)

    def test_model_resolves_speedy_on_and_held_suarez_off(self):
        from jcm.model import Model
        from jcm.physics.held_suarez.held_suarez_physics import held_suarez_physics
        from jcm.physics.speedy.speedy_terms import speedy_physics

        self.assertTrue(Model(_small_dycore(), physics=speedy_physics())
                        .dycore.frictional_heating)
        self.assertFalse(Model(_small_dycore(), physics=held_suarez_physics())
                         .dycore.frictional_heating)

    def _diffuse(self, heating):
        from jcm.diffusion import DiffusionFilter

        dycore = _small_dycore(
            diffusion=DiffusionFilter.default().replace(frictional_heating=heating))
        state = _windy_state(dycore)
        after = state
        # [ps, temperature, momentum (heated)] or [ps, temperature, div, vor_q]
        for f in dycore._filters[2:]:
            after = f(state, after)
        return dycore, state, after

    def test_total_energy_is_unchanged_to_round_off(self):
        dycore, before, after = self._diffuse(True)
        d_energy, d_kinetic = _energy_change(dycore, before, after)
        self.assertLess(d_kinetic, 0.0)
        self.assertLess(abs(d_energy), 1e-4 * abs(d_kinetic))

    def test_without_heating_the_loss_is_kinetic_energy(self):
        dycore, before, after = self._diffuse(False)
        d_energy, d_kinetic = _energy_change(dycore, before, after)
        self.assertLess(d_kinetic, 0.0)
        self.assertEqual(d_energy, d_kinetic)

    def test_heating_is_local(self):
        """The heat goes where the kinetic energy was lost, not spread evenly."""
        import numpy as np

        dycore, before, after = self._diffuse(True)
        grid = dycore.coords.horizontal
        heat = np.asarray(grid.to_nodal(after.temperature_variation
                                        - before.temperature_variation))
        self.assertGreater(heat.std(), heat.mean())

    def test_gradients(self):
        from jcm.diffusion import DiffusionFilter
        from jcm.testing import check_gradients

        dycore = _small_dycore(
            diffusion=DiffusionFilter.default().replace(frictional_heating=True))
        # A zero background temperature, so the output is the heating alone
        # rather than a small increment on a field float32 rounds coarsely.
        state = _windy_state(dycore)
        state = state.replace(
            temperature_variation=0.0 * state.temperature_variation)
        heat_filter = dycore._filters[-1]

        def heated(vor, div, lsp):
            s = state.replace(vorticity=vor, divergence=div,
                              log_surface_pressure=lsp)
            return heat_filter(s, s).temperature_variation

        check_gradients(heated, (state.vorticity, state.divergence,
                                 state.log_surface_pressure), rtol=1e-2)


@unittest.skipUnless(_sl_available(), "needs the semi-Lagrangian dinosaur")
class DiffusionCorrectionTest(unittest.TestCase):
    """``step(..., diffusion_correction=c)`` diffuses ``x + c``, not ``x``."""

    def _dycore(self, **kwargs):
        dycore = _small_dycore(advection="eulerian", **kwargs)
        # Filters alone: no dynamics in the way of the comparison.
        dycore._dynamics_step_fn = lambda s: s
        return dycore

    def _orographic(self, dycore, scale):
        """Return a smooth, level-dependent gridpoint field shaped like a mountain."""
        import jax.numpy as jnp

        grid = dycore.coords.horizontal
        lon, sin_lat = grid.nodal_mesh
        bump = jnp.exp(-((lon - 1.5) ** 2 + (sin_lat - 0.5) ** 2) / 0.05)
        sigma = jnp.asarray(dycore.coords.vertical.centers)
        return scale * sigma[:, None, None] * bump[None]

    def test_the_corrected_field_is_not_diffused(self):
        """A field that is exactly ``-c`` plus a constant is left alone."""
        import numpy as np

        dycore = self._dycore()
        grid = dycore.coords.horizontal
        state = dycore.initial_state(None, random_seed=0)
        corr = {"temperature": self._orographic(dycore, 30.0),
                "specific_humidity": self._orographic(dycore, 4e-3)}
        state = state.replace(
            temperature_variation=(state.temperature_variation
                                   - grid.to_modal(corr["temperature"])),
            tracers={"specific_humidity": grid.to_modal(
                0.01 - corr["specific_humidity"])})
        corrected = dycore.step(state, None, diffusion_correction=corr)
        raw = dycore.step(state, None)
        for get in (lambda s: s.temperature_variation,
                    lambda s: s.tracers["specific_humidity"]):
            kept = np.abs(np.asarray(get(corrected) - get(state))).max()
            diffused = np.abs(np.asarray(get(raw) - get(state))).max()
            self.assertGreater(diffused, 0.0)
            self.assertLess(kept, 1e-3 * diffused)

    def test_a_uniform_correction_changes_nothing(self):
        import jax.numpy as jnp
        import numpy as np

        dycore = self._dycore()
        state = _windy_state(dycore)
        shape = (dycore.coords.vertical.layers,) + dycore.coords.horizontal.nodal_shape
        uniform = {"temperature": 7.0 * jnp.ones(shape)}
        np.testing.assert_allclose(
            np.asarray(dycore.step(state, None, diffusion_correction=uniform)
                       .temperature_variation),
            np.asarray(dycore.step(state, None).temperature_variation),
            atol=1e-4)

    def test_nodal_humidity_is_not_corrected(self):
        dycore = _small_dycore(sl_options={"nodal_humidity": True})
        modal = dycore._modal_diffusion_correction(
            {"specific_humidity": self._orographic(dycore, 1e-3)})
        self.assertEqual(modal, {})

    def test_unknown_fields_are_rejected(self):
        dycore = self._dycore()
        with self.assertRaisesRegex(ValueError, "u_wind"):
            dycore._modal_diffusion_correction(
                {"u_wind": self._orographic(dycore, 1.0)})

    def test_model_passes_speedy_corrections(self):
        """A SPEEDY Model hands the dycore finite, non-zero corrections.

        On a mountain with land around it, so both corrections are non-zero:
        a NaN, or a reshape or unit slip on the way from the physics to the
        dycore, shows here. Which surface temperature and geopotential the
        correction uses is pinned in ``speedy_terms_test.py``.
        """
        import jax
        import jax.numpy as jnp
        import numpy as np

        from jcm.dycore.dinosaur.dycore import DinosaurDycore
        from jcm.forcing import ForcingData
        from jcm.model import Model
        from jcm.physics.speedy.speedy_coords import get_speedy_coords
        from jcm.physics.speedy.speedy_terms import speedy_physics
        from jcm.terrain import TerrainData

        coords = get_speedy_coords(layers=8, spectral_truncation=21)
        lon, sin_lat = coords.horizontal.nodal_mesh
        mountain = 3000.0 * jnp.exp(-((lon - 1.5) ** 2 + (sin_lat - 0.5) ** 2) / 0.05)
        terrain = TerrainData.from_coords(
            coords, orography=mountain, fmask=(mountain > 100.0).astype(float))
        dycore = DinosaurDycore(coords=coords, terrain=terrain, dt_seconds=2400.0)
        seen = []
        original = dycore.step

        def spy(state, tendency, diffusion_correction=None):
            jax.debug.callback(lambda c: seen.append(c), diffusion_correction)
            return original(state, tendency, diffusion_correction)

        model = Model(dycore, physics=speedy_physics())
        model.dycore.step = spy
        nodal = coords.horizontal.nodal_shape
        forcing = ForcingData.zeros(nodal).copy(
            sea_surface_temperature=290.0 * jnp.ones(nodal),
            stl_am=280.0 * jnp.ones(nodal))
        model.run(forcing=forcing, save_interval=1 / 36, total_time=1 / 36)
        self.assertTrue(seen)
        for name in ("temperature", "specific_humidity"):
            value = np.asarray(seen[0][name])
            self.assertEqual(value.shape, (8,) + nodal, name)
            self.assertTrue(np.all(np.isfinite(value)), name)
            self.assertGreater(np.abs(value).max(), 0.0, name)
        # ~6 K/km at the summit's lowest level.
        self.assertGreater(float(np.asarray(seen[0]["temperature"])[-1].max()), 10.0)
