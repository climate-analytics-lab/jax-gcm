"""Tests for the local (Bermejo–Conde) semi-Lagrangian tracer mass fixer."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from jcm.dycore.dinosaur.tracer_mass_fixer import bermejo_conde_correction


def _fields(seed=0, shape=(4, 6, 5)):
    # High-order values a clear margin above or below the low-order ones, so
    # the weights' kink at q_high == q_low is never within a finite-difference
    # step of a point.
    rng = np.random.default_rng(seed)
    q_low = rng.uniform(0.3, 1.0, shape)
    side = rng.choice([-1.0, 1.0], shape)
    q_high = q_low + side * rng.uniform(0.05, 0.25, shape)
    mass = rng.uniform(0.5, 1.5, shape)
    return jnp.asarray(q_high), jnp.asarray(q_low), jnp.asarray(mass)


class BermejoCondeCorrectionTest(unittest.TestCase):
    """Diamantakis & Flemming (2014) Eqs. (5)-(6), β = 1."""

    def test_restores_the_target_mass(self):
        q_high, q_low, m = _fields()
        for frac in (0.98, 1.02):                 # deficit and surplus
            target = frac * float(jnp.sum(q_high * m))
            q1 = bermejo_conde_correction(q_high, q_low, target, m)
            np.testing.assert_allclose(float(jnp.sum(q1 * m)), target,
                                       rtol=1e-6)

    def test_surplus_comes_off_where_the_cubic_sits_above_the_linear(self):
        q_high, q_low, m = _fields(1)
        target = 0.99 * float(jnp.sum(q_high * m))
        q1 = np.asarray(bermejo_conde_correction(q_high, q_low, target, m))
        q_high, q_low = np.asarray(q_high), np.asarray(q_low)
        above = q_high > q_low
        # Lowered only where the high-order value exceeds the low-order one,
        # untouched elsewhere, and never below the low-order value.
        self.assertTrue((q1[above] <= q_high[above]).all())
        np.testing.assert_array_equal(q1[~above], q_high[~above])
        self.assertTrue((q1 >= np.minimum(q_high, q_low) - 1e-6).all())
        self.assertTrue((q1 >= 0.0).all())

    def test_deficit_is_restored_where_the_cubic_sits_below_the_linear(self):
        q_high, q_low, m = _fields(2)
        target = 1.01 * float(jnp.sum(q_high * m))
        q1 = np.asarray(bermejo_conde_correction(q_high, q_low, target, m))
        q_high, q_low = np.asarray(q_high), np.asarray(q_low)
        below = q_high < q_low
        self.assertTrue((q1[below] >= q_high[below]).all())
        np.testing.assert_array_equal(q1[~below], q_high[~below])
        self.assertTrue((q1 <= np.maximum(q_high, q_low) + 1e-6).all())

    def test_an_error_beyond_the_weights_capacity_is_left_over(self):
        # lambda is held at 1: every weighted point goes to the linear value
        # and the rest of the error stays (for the global fixer).
        q_high, q_low, m = _fields(3)
        target = 0.5 * float(jnp.sum(q_high * m))
        q1 = np.asarray(bermejo_conde_correction(q_high, q_low, target, m))
        expected = np.minimum(np.asarray(q_high), np.asarray(q_low))
        np.testing.assert_allclose(q1, expected, rtol=1e-6)

    def test_no_error_and_no_weights_are_no_ops(self):
        q_high, q_low, m = _fields(4)
        exact = float(jnp.sum(q_high * m))
        np.testing.assert_allclose(
            bermejo_conde_correction(q_high, q_low, exact, m), q_high,
            rtol=1e-6)
        # Identical high- and low-order fields: nothing to weight by.
        np.testing.assert_array_equal(
            bermejo_conde_correction(q_high, q_high, 0.9 * exact, m), q_high)

    def test_beta_other_than_one_concentrates_the_weight(self):
        # beta != 1 exercises the ``w ** beta`` branch bermejo_conde_correction
        # takes only off the beta == 1.0 fast path; the IFS default stays 1
        # (BC_BETA), so this checks the general form against a direct
        # evaluation of Eqs. (5)-(6) rather than against a reference number.
        # A smaller excess than the beta=1 tests: squaring the already-small
        # weights shrinks the correction capacity, so a 3% excess (as used
        # elsewhere in this file) would exceed it and clip lambda at 1 --
        # exercising test_an_error_beyond_the_weights_capacity_is_left_over's
        # case instead of this one's. 0.3% stays within capacity here.
        q_high, q_low, m = _fields(6)
        target = 0.997 * float(jnp.sum(q_high * m))
        q1 = bermejo_conde_correction(q_high, q_low, target, m, beta=2.0)
        np.testing.assert_allclose(float(jnp.sum(q1 * m)), target, rtol=1e-6)
        excess = float(jnp.sum(q_high * m) - target)
        sign = 1.0 if excess >= 0.0 else -1.0
        w = jnp.maximum(sign * (q_high - q_low), 0.0) ** 2.0
        lam = min(max(excess * sign / float(jnp.sum(w * m)), 0.0), 1.0)
        self.assertLess(lam, 1.0)          # within capacity, as intended
        np.testing.assert_allclose(q1, q_high - sign * lam * w, rtol=1e-5)

    def test_beta_other_than_one_never_overshoots_past_the_low_order_value(self):
        # Codex review finding on this PR: with gaps > 1, w = gap**beta can
        # EXCEED the gap itself (0.3 ** 1 < 0.3, but 2 ** 2 > 2), so a lambda
        # that is otherwise in [0, 1] applied directly to w pushed a point
        # past q_low -- here, past zero, from entirely positive inputs.
        # Reproduces that exact case (q_high=[3,100], q_low=[1,99], unit
        # masses, target=98, beta=2 -- old code gave [-1, 99]) and sweeps
        # beta x gap-scale x excess-direction so every combination that
        # could overshoot is checked, not just the one Codex happened to
        # report.
        q_high = jnp.array([3.0, 100.0])
        q_low = jnp.array([1.0, 99.0])
        m = jnp.ones(2)
        q1 = bermejo_conde_correction(q_high, q_low, jnp.asarray(98.0), m,
                                      beta=2.0)
        np.testing.assert_allclose(np.asarray(q1), [1.0, 99.0], atol=1e-6)

        rng = np.random.default_rng(7)
        for beta in (1.0, 1.5, 2.0, 3.0):
            for gap_scale in (0.1, 1.0, 5.0):           # gap < 1 and gap > 1
                for frac in (0.9, 0.99, 1.01, 1.1):      # deficit/surplus,
                                                          # within/beyond
                                                          # capacity
                    q_low = jnp.asarray(rng.uniform(0.3, 1.0, 6))
                    side = jnp.asarray(rng.choice([-1.0, 1.0], 6))
                    q_high = q_low + side * gap_scale * jnp.asarray(
                        rng.uniform(0.2, 1.0, 6))
                    mass = jnp.asarray(rng.uniform(0.5, 1.5, 6))
                    target = frac * float(jnp.sum(q_high * mass))
                    q1 = np.asarray(bermejo_conde_correction(
                        q_high, q_low, jnp.asarray(target), mass, beta=beta))
                    lo = np.minimum(np.asarray(q_high), np.asarray(q_low))
                    hi = np.maximum(np.asarray(q_high), np.asarray(q_low))
                    self.assertTrue(
                        np.all((q1 >= lo - 1e-5) & (q1 <= hi + 1e-5)),
                        msg=f"beta={beta} gap_scale={gap_scale} frac={frac} "
                            f"q1={q1} lo={lo} hi={hi}")

    def test_gradients(self):
        from jcm.testing import check_gradients

        q_high, q_low, m = _fields(5)
        target = jnp.asarray(0.99 * float(jnp.sum(q_high * m)))
        check_gradients(
            lambda qh, ql, t: bermejo_conde_correction(qh, ql, t, m),
            (q_high, q_low, target), rtol=1e-3)
        # A uniform field has zero weights everywhere: the guarded quotient
        # must still give finite derivatives.
        flat = jnp.ones((3, 4, 5))
        g = jax.grad(lambda t: jnp.sum(
            bermejo_conde_correction(flat, flat, t, flat)))(jnp.asarray(50.0))
        self.assertTrue(np.isfinite(float(g)))

    def test_batched_correction_matches_per_tracer(self):
        _, _, m = _fields(10)
        q_high_list, q_low_list, targets = [], [], []
        for idx, frac in enumerate((0.97, 1.03, 0.995, 1.01)):
            qh, ql, _ = _fields(20 + idx)
            q_high_list.append(qh)
            q_low_list.append(ql)
            targets.append(frac * float(jnp.sum(qh * m)))

        qh_stack = jnp.stack(q_high_list, axis=0)
        ql_stack = jnp.stack(q_low_list, axis=0)
        target_vec = jnp.asarray(targets, dtype=qh_stack.dtype)

        got_batch = bermejo_conde_correction(qh_stack, ql_stack, target_vec, m)
        for i in range(len(targets)):
            expected = bermejo_conde_correction(
                q_high_list[i], q_low_list[i], target_vec[i], m,
            )
            np.testing.assert_allclose(got_batch[i], expected, rtol=1e-6, atol=1e-7)


def _sl_dycore(local, **sl_options):
    from jcm.dycore.dinosaur.dycore import DinosaurDycore
    from jcm.physics.physics_term import TracerSpec
    from jcm.physics.speedy.speedy_coords import get_speedy_coords
    from jcm.terrain import TerrainData

    coords = get_speedy_coords(layers=8, spectral_truncation=21)
    return DinosaurDycore(
        coords=coords, terrain=TerrainData.aquaplanet(coords), dt_seconds=2400.0,
        advection="semi_lagrangian",
        tracer_specs={"dust": TracerSpec(name="dust")},
        sl_options={"local_mass_fixer": local, **sl_options},
    )


class SemiLagrangianTransportTest(unittest.TestCase):
    """The fixer inside the dinosaur SL step, on a sharp, patchy tracer.

    ``_dynamics_step_fn`` is the whole two-stage Crank-Nicolson RK2 step, not
    just the transport the fixer corrects: the corrector's semi-Lagrangian
    result is then combined with an explicit term and run through the
    implicit gravity-wave solve, which also updates ``log_surface_pressure``
    (``_fix_nodal_tracer_mass``'s own docstring calls this "the pressure
    change between the transport and the end of the step"). So a global-mass
    check against the *final* state is not exactly round-off even with the
    local fixer on -- it is round-off plus that pressure-change residual,
    which is what the global proportional fixer in ``step()`` (not exercised
    here) closes. The tolerances below bound that residual, not zero.
    """

    def _patchy_state(self, dycore):
        # A patch of a few cells on one level in otherwise clean air: the
        # regime where the quasi-monotone limiter's clipping of the cubic
        # undershoots creates mass at the edges (#1062).
        state = dycore.initial_state(None, random_seed=0)
        blob = np.zeros(state.tracers["dust"].shape)
        blob[3, 10:13, 20:23] = 1.0
        q0 = jnp.asarray(1e-8 * blob, dtype=state.temperature_variation.dtype)
        return state.replace(tracers={**state.tracers, "dust": q0})

    def _step(self, local):
        dycore = _sl_dycore(local=local)
        state = self._patchy_state(dycore)
        # Transport alone, before the global proportional fixer.
        moved = dycore._dynamics_step_fn(state)
        return dycore, state, moved

    def _mass(self, dycore, state):
        w = np.asarray(dycore.coords.horizontal.quadrature_weights)
        dp = np.asarray(dycore._nodal_tracer_column_weight(state))
        return float((np.asarray(state.tracers["dust"]) * dp * w).sum())

    def test_transport_keeps_the_mass_without_the_global_factor(self):
        dycore, state, moved = self._step(local=True)
        rel = self._mass(dycore, moved) / self._mass(dycore, state) - 1.0
        self.assertLess(abs(rel), 1e-4)
        self.assertGreaterEqual(float(jnp.min(moved.tracers["dust"])), 0.0)

    def test_without_it_the_limiter_creates_mass(self):
        # The control: the quasi-monotone limiter's creation the local fixer
        # removes (and the global proportional fixer would otherwise take
        # back from wherever the tracer is). Measured ~2.1e-5 at this grid's
        # resolution and blob size; the threshold is an order of magnitude
        # below that, not the measured value itself, so the test isn't
        # fragile to the exact random seed or grid.
        dycore, state, moved = self._step(local=False)
        rel = self._mass(dycore, moved) / self._mass(dycore, state) - 1.0
        self.assertGreater(rel, 1e-6)

    def test_locality_a_patchy_region_does_not_drain_a_distant_smooth_one(self):
        """A single sharp feature's correction stays near it.

        Reproduces, at unit-test scale, the mechanism #1062 reports: with
        only the global proportional fixer, the limiter's creation at the
        patch is returned in proportion to the *whole* field, so a distant,
        perfectly smooth reservoir loses mass even though nothing happened
        to it locally. With the local fixer the correction is confined to
        the departure-point neighbourhood of the patch itself.
        """
        dycore = _sl_dycore(local=True)
        state = self._patchy_state(dycore)
        # A spatially uniform background reservoir, far from the patch and
        # far larger than it, with no structure for the limiter to clip.
        background = 1e-6 * np.ones(state.tracers["dust"].shape)
        q0 = jnp.asarray(background, dtype=state.temperature_variation.dtype)
        patch = np.asarray(state.tracers["dust"])
        q0 = jnp.asarray(np.where(patch > 0, patch, q0),
                         dtype=state.temperature_variation.dtype)
        state = state.replace(tracers={**state.tracers, "dust": q0})

        moved = dycore._dynamics_step_fn(state)

        # The far side of the grid from the patch (patch sits at lon index
        # 10:13 of a length ~2*21+? nodal grid; take an antipodal longitude
        # band well away from it and away from the poles).
        far = np.asarray(moved.tracers["dust"])[3, -13:-10, 20:23]
        rel_far = far / background[3, -13:-10, 20:23] - 1.0
        self.assertLess(np.max(np.abs(rel_far)), 1e-6)

    def test_low_order_solution_is_the_linear_transport_of_the_input(self):
        """The fixer's low-order field is dinosaur's ``transport_scalar``.

        The transport returns it alongside the cubic field
        (``_semi_lagrangian_transport_with_low_order_tracers``); this pins
        what that is: the
        unlimited linear interpolation of each input tracer at the same
        departure points, on both of dinosaur's interpolation backends.
        """
        from unittest import mock
        from dinosaur import primitive_equations, semi_lagrangian

        for backend in ("cpu", "tpu"):    # gather / matmul
            with self.subTest(backend=backend), mock.patch.object(
                    jax, "default_backend", return_value=backend):
                jax.clear_caches()
                dycore = _sl_dycore(local=True)
                state = self._patchy_state(dycore)
                eq = dycore._primitive
                seen = {}
                fused = "_semi_lagrangian_transport_with_low_order_tracers"
                real = getattr(primitive_equations, fused)

                def spy(equation, st, dep, nodes):
                    out = real(equation, st, dep, nodes)
                    seen.update(state=st, dep=dep, nodes=nodes, q_low=out[1])
                    return out

                with mock.patch.object(primitive_equations, fused, spy):
                    dycore._dynamics_step_fn(state)
                self.assertGreaterEqual(len(seen["q_low"]), 2)
                low = semi_lagrangian.GridInterpolator(
                    eq.coords.horizontal, "linear", None,
                    method=eq.interpolation_method,
                    max_lat_shift=eq.max_lat_shift)
                for name, q_low in seen["q_low"].items():
                    expected = semi_lagrangian.transport_scalar(
                        seen["state"].tracers[name], seen["dep"].full,
                        seen["nodes"], low, vertical_order="linear",
                        max_vertical_shift=eq.max_vertical_shift)
                    np.testing.assert_allclose(
                        np.asarray(q_low), np.asarray(expected),
                        rtol=1e-5, atol=1e-12, err_msg=name)
        jax.clear_caches()


class NonConservedTracerTest(unittest.TestCase):
    """``TracerSpec(conserved=False)`` exempts a tracer from both mass fixers.

    ``dust`` (conserved) and ``clock`` (not) carry the same patchy field, so
    any difference between them after a step is the fixers' doing.
    """

    @staticmethod
    def _dycore(local, clock_conserved=False, **sl_options):
        from jcm.dycore.dinosaur.dycore import DinosaurDycore
        from jcm.physics.physics_term import TracerSpec
        from jcm.physics.speedy.speedy_coords import get_speedy_coords
        from jcm.terrain import TerrainData

        coords = get_speedy_coords(layers=8, spectral_truncation=21)
        return DinosaurDycore(
            coords=coords, terrain=TerrainData.aquaplanet(coords),
            dt_seconds=2400.0, advection="semi_lagrangian",
            tracer_specs={
                "dust": TracerSpec(name="dust"),
                "clock": TracerSpec(name="clock", conserved=clock_conserved),
            },
            sl_options={"local_mass_fixer": local, **sl_options},
        )

    @staticmethod
    def _state(dycore):
        state = dycore.initial_state(None, random_seed=0)
        blob = np.zeros(state.tracers["dust"].shape)
        blob[3, 10:13, 20:23] = 1.0
        q0 = jnp.asarray(1e-8 * blob, dtype=state.temperature_variation.dtype)
        return state.replace(tracers={**state.tracers, "dust": q0, "clock": q0})

    @staticmethod
    def _mass(dycore, state, name):
        w = np.asarray(dycore.coords.horizontal.quadrature_weights)
        dp = np.asarray(dycore._nodal_tracer_column_weight(state))
        return float((np.asarray(state.tracers[name]) * dp * w).sum())

    def test_mass_fixed_set_excludes_only_the_exempt_tracer(self):
        d = self._dycore(local=True)
        self.assertEqual(set(d.mass_fixed_tracers) & {"dust", "clock"}, {"dust"})
        self.assertIn("clock", d._nodal_tracers)  # still transported nodally
        self.assertIn("specific_humidity", d.mass_fixed_tracers)

    def test_local_fixer_leaves_the_exempt_tracer_unfixed(self):
        d = self._dycore(local=True)
        moved = d._dynamics_step_fn(self._state(d))
        # Reference: the same step with no local fixer at all.
        d0 = self._dycore(local=False)
        ref = d0._dynamics_step_fn(self._state(d0))
        np.testing.assert_array_equal(
            np.asarray(moved.tracers["clock"]), np.asarray(ref.tracers["clock"]))
        # The conserved tracer in the same state IS corrected.
        self.assertGreater(
            float(np.max(np.abs(np.asarray(moved.tracers["dust"])
                                - np.asarray(ref.tracers["dust"])))), 0.0)
        # Transport and the limiter still act on the exempt tracer.
        self.assertGreaterEqual(float(jnp.min(moved.tracers["clock"])), 0.0)
        self.assertGreater(float(jnp.sum(moved.tracers["clock"] != 0)), 9.0)

    def test_global_fixer_leaves_the_exempt_tracer_unscaled(self):
        d = self._dycore(local=False)
        state = self._state(d)
        moved = d._dynamics_step_fn(state)
        # Perturb both tracers' mass identically, as transport error would.
        bumped = moved.replace(tracers={
            **moved.tracers,
            "dust": 1.1 * moved.tracers["dust"],
            "clock": 1.1 * moved.tracers["clock"]})
        fixed = d._fix_nodal_tracer_mass(state, bumped)
        np.testing.assert_array_equal(
            np.asarray(fixed.tracers["clock"]),
            np.asarray(bumped.tracers["clock"]))
        self.assertAlmostEqual(
            self._mass(d, fixed, "dust") / self._mass(d, state, "dust"),
            1.0, places=3)
        self.assertGreater(
            self._mass(d, fixed, "clock") / self._mass(d, state, "clock"), 1.05)

    def test_default_path_is_unchanged(self):
        # An explicit conserved=True spec and a single-tracer dycore (which
        # never sees the exemption) give the conserved tracer's step bit for
        # bit, and the full step() runs both fixers on it.
        d_true = self._dycore(local=True, clock_conserved=True)
        d_one = _sl_dycore(local=True)
        self.assertEqual(d_true.mass_fixed_tracers, d_true._nodal_tracers)
        s_true = self._state(d_true)
        s_one = d_one.initial_state(None, random_seed=0).replace(
            tracers={**d_one.initial_state(None, random_seed=0).tracers,
                     "dust": s_true.tracers["dust"]})
        out_true = d_true._dynamics_step_fn(s_true)
        out_one = d_one._dynamics_step_fn(s_one)
        np.testing.assert_array_equal(
            np.asarray(out_true.tracers["dust"]),
            np.asarray(out_one.tracers["dust"]))
        np.testing.assert_array_equal(
            np.asarray(out_true.tracers["clock"]),
            np.asarray(out_true.tracers["dust"]))

    def test_flipping_the_flag_through_the_setter_rebuilds_transport(self):
        d = self._dycore(local=True, clock_conserved=True)
        state = self._state(d)
        before = d._dynamics_step_fn(state)
        d.tracer_specs = dict(self._dycore(local=True).tracer_specs)
        self.assertEqual(set(d.mass_fixed_tracers) & {"dust", "clock"}, {"dust"})
        after = d._dynamics_step_fn(state)
        self.assertFalse(np.array_equal(np.asarray(before.tracers["clock"]),
                                        np.asarray(after.tracers["clock"])))

    def test_nonconserved_humidity_spec_is_rejected(self):
        from jcm.physics.physics_term import TracerSpec

        d = self._dycore(local=True)
        with self.assertRaises(ValueError):
            d.tracer_specs = {"specific_humidity": TracerSpec(
                "specific_humidity", conserved=False)}


if __name__ == "__main__":
    unittest.main()
