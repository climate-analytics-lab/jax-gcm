"""Phase 2 tests: gas-phase sulfur chemistry (DMS/SO2 -> SO2/H2SO4) (#496)."""

import math
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.aerosol.jam.chemistry.oxidants import OxidantField, air_number_density
from jcm.physics.aerosol.jam.chemistry.sulfur_gas import (
    SulfurGasChemistry,
    _k_dms_no3,
    _k_dms_oh,
    _k_so2_oh,
    sulfur_gas_tendencies,
)
from jcm.physics.aerosol.jam.gas_species import GAS_SPECIES
from jcm.physics.aerosol.jam.tracer_layout import gas_name
from jcm.physics_interface import PhysicsState

_M = {sp: GAS_SPECIES[sp].molar_mass for sp in ("dms", "so2", "h2so4")}


class RateConstantTest(unittest.TestCase):
    def test_rates_positive_and_finite(self):
        t = jnp.asarray(280.0)
        n_air = jnp.asarray(2.3e19)
        k1, k2 = _k_dms_oh(t, n_air)
        for k in (k1, k2, _k_so2_oh(t, n_air), _k_dms_no3(t)):
            self.assertTrue(np.isfinite(float(k)))
            self.assertGreater(float(k), 0.0)

    def test_dms_oh_abstraction_matches_ham(self):
        # k1 = 9.6e-12 * exp(-234/T)
        t = 280.0
        k1, _ = _k_dms_oh(jnp.asarray(t), jnp.asarray(2.3e19))
        self.assertAlmostEqual(float(k1), 9.6e-12 * np.exp(-234.0 / t), places=18)


class RateConstantExtremeColdTest(unittest.TestCase):
    """The DMS+OH addition rate is the published expression at any T.

    The ``ma-t63-l47`` model top has reached 48.6 K at 4 Pa (a captured
    3.0.0rc1 run): there the float32 quotient was inf/inf = NaN, and 0 from
    about 84 K down to 50 K.
    """

    def test_addition_rate_finite_and_matches_float64_reference(self):
        lo2 = math.log(0.21)
        for T in (300.0, 220.0, 120.0, 84.0, 70.0, 48.6, 30.0):
            n_air = 4.0 / (1.380649e-23 * T) * 1.0e-6     # 4 Pa [molec/cm³]
            _, k2 = _k_dms_oh(jnp.asarray(T, jnp.float32),
                              jnp.asarray(n_air, jnp.float32))
            k2 = float(k2)
            self.assertTrue(np.isfinite(k2), f"k2 non-finite at {T} K")
            # float64 reference of the same expression, in log space.
            num = math.log(1.7e-42) + 7810.0 / T + lo2 + math.log(n_air)
            den = math.log1p(math.exp(math.log(5.5e-31) + 7460.0 / T + lo2
                                      + math.log(n_air))) if T > 60.0 else (
                math.log(5.5e-31) + 7460.0 / T + lo2 + math.log(n_air))
            np.testing.assert_allclose(k2, math.exp(num - den), rtol=2e-4)


class SulfurGasTendencyTest(unittest.TestCase):
    def _call(self, oh, no3, dms=1.0e-10, so2=1.0e-10):
        shape = (2,)
        return sulfur_gas_tendencies(
            dms=jnp.full(shape, dms),
            so2=jnp.full(shape, so2),
            temperature=jnp.full(shape, 280.0),
            pressure=jnp.full(shape, 9.0e4),
            oh=jnp.full(shape, oh),
            no3=jnp.full(shape, no3),
            dt=jnp.asarray(1800.0),
            soag_production=jnp.asarray(2.0e-15),
        )

    def test_finite(self):
        t = self._call(oh=2.0e6, no3=0.0)
        for v in t.values():
            self.assertTrue(np.all(np.isfinite(np.asarray(v))))

    def test_sulfur_moles_conserved(self):
        # DMS, SO2, H2SO4 each carry one S — molar S rate must sum to ~0
        # (relative to the component magnitudes; float32-appropriate tolerance).
        t = self._call(oh=2.0e6, no3=5.0e7)
        components = [
            np.asarray(t[gas_name(sp)]) / _M[sp] for sp in ("dms", "so2", "h2so4")
        ]
        s_rate = sum(components)
        scale = sum(np.abs(c) for c in components)
        self.assertTrue(
            np.all(np.abs(s_rate) <= 1.0e-5 * np.maximum(scale, 1.0e-30))
        )

    def test_daytime_makes_h2so4_and_consumes_dms(self):
        t = self._call(oh=3.0e6, no3=0.0)
        self.assertLess(float(t[gas_name("dms")][0]), 0.0)      # DMS lost
        self.assertGreater(float(t[gas_name("h2so4")][0]), 0.0)  # H2SO4 made

    def test_nighttime_no3_makes_so2_not_h2so4(self):
        t = self._call(oh=0.0, no3=5.0e7)
        self.assertLess(float(t[gas_name("dms")][0]), 0.0)        # DMS lost via NO3
        self.assertGreater(float(t[gas_name("so2")][0]), 0.0)     # -> SO2
        self.assertAlmostEqual(float(t[gas_name("h2so4")][0]), 0.0)  # no OH -> no H2SO4

    def test_soag_produced(self):
        t = self._call(oh=1.0e6, no3=0.0)
        self.assertGreater(float(t[gas_name("soag")][0]), 0.0)


class SulfurGasGradientTest(unittest.TestCase):
    """float32 reverse-mode gradients are finite at every probed state (#971)."""

    # Fixed parameter order matching ``sulfur_gas_tendencies`` positionally,
    # so ``jax.grad(..., argnums=...)`` indexes the right leaf.
    _ARGNUMS = (0, 1, 2, 3, 4, 5, 7)  # dms, so2, t, p, oh, no3, soag (skip dt)

    def _loss(self, dms, so2, t, p, oh, no3, dt, soag):
        out = sulfur_gas_tendencies(dms, so2, t, p, oh, no3, dt, soag)
        return sum(jnp.sum(v) for v in out.values())

    def _run(self, t, oh, no3, soag):
        args = (
            jnp.asarray(1.0e-9, jnp.float32), jnp.asarray(1.0e-9, jnp.float32),
            jnp.asarray(t, jnp.float32), jnp.asarray(9.0e4, jnp.float32),
            jnp.asarray(oh, jnp.float32), jnp.asarray(no3, jnp.float32),
            jnp.asarray(1800.0, jnp.float32), jnp.asarray(soag, jnp.float32),
        )
        return jax.jit(jax.grad(self._loss, argnums=self._ARGNUMS))(*args)

    def test_both_oxidants_absent(self):
        """``k_dms = k_oh + k_no3 = 0`` whenever OH and NO3 are both zero --
        an ordinary state (polar night with no NO3 field, a cold start).
        ``frac_oh = k_oh / max(k_dms, _TINY)``'s reverse pass used to NaN
        here, at every temperature (grid-searched: 320, 290, 200, 100, 50 K).
        """
        for t in (320.0, 290.0, 200.0, 100.0, 50.0):
            with self.subTest(t=t):
                g = self._run(t, oh=0.0, no3=0.0, soag=0.0)
                for leaf in g:
                    self.assertTrue(np.isfinite(float(leaf)), (t, leaf))

    def test_h2so4_gradient_wrt_oh_matches_the_one_sided_limit_at_zero(self):
        """At oh=no3=0 the H2SO4 sensitivity to OH must be the TRUE
        one-sided limit, not zero (PR #1113 review of the first fix).

        A first fix double-``where``d the branching fraction
        ``k_oh/max(k_dms,_TINY)`` directly: that made ``d(dms_lost_oh)/
        d(oh)`` zero at oh=no3=0, because the ``where``'s constant branch
        there has zero slope -- but the true one-sided limit, as OH departs
        from 0 with DMS present and SO2 absent, is
        ``dms * (k1+k2) * (1 - f_so2(0))`` (the per-channel loss form's
        ``phi(0) = 1``), which is nonzero. The rewrite (``_stable_phi``,
        used directly on each channel's own rate rather than on their
        ratio) must reproduce this analytic value, not just be finite.
        """
        from jcm.physics.aerosol.jam.chemistry.sulfur_gas import (
            _k_dms_oh, _CONV_DMS_H2SO4,
        )
        from jcm.physics.aerosol.jam.chemistry.oxidants import air_number_density
        from jcm.physics.aerosol.jam.tracer_layout import gas_name

        dms = jnp.asarray(1.0e-9, jnp.float32)
        t = jnp.asarray(290.0, jnp.float32)
        p = jnp.asarray(9.0e4, jnp.float32)
        dt = jnp.asarray(1800.0, jnp.float32)

        def h2so4_tendency(oh):
            out = sulfur_gas_tendencies(
                dms, jnp.asarray(0.0, jnp.float32), t, p, oh,
                jnp.asarray(0.0, jnp.float32), dt, jnp.asarray(0.0, jnp.float32))
            return out[gas_name("h2so4")]

        g_oh = jax.grad(h2so4_tendency)(jnp.asarray(0.0, jnp.float32))
        # The rates themselves are tiny (~1e-21), so compare against a
        # threshold at that physical scale rather than
        # ``assertNotAlmostEqual``'s default (7 decimal *places*, which
        # rounds this whole quantity to 0).
        self.assertGreater(abs(float(g_oh)), 1.0e-25)

        n_air = air_number_density(t, p)
        k1, k2 = _k_dms_oh(t, n_air)
        f_so2_at_0 = (k1 + 0.75 * k2) / (k1 + k2)
        analytic = float(dms) * float(k1 + k2) * (1.0 - float(f_so2_at_0)) * _CONV_DMS_H2SO4
        np.testing.assert_allclose(float(g_oh), analytic, rtol=1e-4)

    def test_ordinary_oxidants_present(self):
        """Both oxidants present, across the model temperature range: the
        `air_number_density` fix this PR also makes (every rate here reads
        it) must not have broken the ordinary, non-degenerate case.
        """
        for t in (320.0, 290.0, 200.0):
            with self.subTest(t=t):
                g = self._run(t, oh=1.0e6, no3=1.0e8, soag=1.0e-15)
                for leaf in g:
                    self.assertTrue(np.isfinite(float(leaf)), (t, leaf))


class SulfurGasTermTest(unittest.TestCase):
    def _setup(self, nlev=3, ncols=2):
        shape = (nlev, ncols)
        tracers = {
            gas_name("dms"): jnp.full(shape, 1.0e-10),
            gas_name("so2"): jnp.full(shape, 1.0e-10),
            gas_name("h2so4"): jnp.zeros(shape),
            gas_name("soag"): jnp.zeros(shape),
        }
        state = PhysicsState.zeros(shape).copy(
            temperature=jnp.full(shape, 280.0), tracers=tracers,
        )
        ox = OxidantField(
            oh=jnp.full(shape, 2.0e6), no3=jnp.full(shape, 1.0e7),
            o3=jnp.full(shape, 1.0e12), h2o2=jnp.full(shape, 1.0e10),
        )
        diagnostics = {
            "oxidants": ox,
            "pressure_full": jnp.full(shape, 9.0e4),
            "_dt_seconds": 1800.0,
        }
        return state, diagnostics

    def test_term_declares_gas_tracers(self):
        names = {s.name for s in SulfurGasChemistry().required_tracers()}
        self.assertEqual(names, {"g_dms", "g_so2", "g_h2so4", "g_soag"})

    def test_term_produces_finite_tendencies(self):
        state, diagnostics = self._setup()
        tend, _ = SulfurGasChemistry()(state, diagnostics, None, None)
        self.assertIn(gas_name("h2so4"), tend.tracers)
        for v in tend.tracers.values():
            self.assertTrue(np.all(np.isfinite(np.asarray(v))))

    def test_emissions_and_transport_precede_oxidation(self):
        state, diagnostics = self._setup()
        dt = diagnostics["_dt_seconds"]
        source = {"g_dms": jnp.full_like(state.temperature, 1e-12),
                  "g_so2": -0.5 * state.tracers["g_so2"] / dt}
        working = state.copy(tracers={
            k: q + dt * source.get(k, 0.0) for k, q in state.tracers.items()})
        term = SulfurGasChemistry()
        expected, _ = term(working, diagnostics, None, None)
        actual, _ = term(state, {**diagnostics, "_tendency_run": {
            "tracers": source}}, None, None)
        for name in expected.tracers:
            np.testing.assert_allclose(actual.tracers[name], expected.tracers[name])

    def test_grad_through_soag_param_finite(self):
        from jcm.physics.aerosol.jam.chemistry.sulfur_gas import (
            SulfurGasParameters,
        )

        state, diagnostics = self._setup()

        def loss(prod):
            term = SulfurGasChemistry(
                params=SulfurGasParameters(soag_production=prod)
            )
            tend, _ = term(state, diagnostics, None, None)
            return sum(jnp.sum(v ** 2) for v in tend.tracers.values())

        g = jax.grad(loss)(jnp.asarray(2.0e-15))
        self.assertTrue(np.isfinite(float(g)))


class So2OhScaleTest(unittest.TestCase):
    """``so2_oh_scale``, the multiplier on the gas-phase SO2 + OH rate."""

    def _call(self, scale=None, dt=1800.0):
        shape = (2,)
        kw = {} if scale is None else {"so2_oh_scale": jnp.asarray(scale)}
        return sulfur_gas_tendencies(
            dms=jnp.zeros(shape), so2=jnp.full(shape, 1.0e-9),
            temperature=jnp.full(shape, 280.0), pressure=jnp.full(shape, 9.0e4),
            oh=jnp.full(shape, 2.0e6), no3=jnp.zeros(shape),
            dt=jnp.asarray(dt), soag_production=jnp.asarray(0.0), **kw)

    def test_default_is_one_bit_for_bit(self):
        a, b = self._call(), self._call(1.0)
        for k in a:
            np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))
        self.assertEqual(float(SulfurGasChemistry().params.get_value()
                               .so2_oh_scale), 1.0)

    def test_scales_the_rate_constant(self):
        # The loss is so2 * (1 - exp(-s * k * dt)), the k of the published
        # rate: a scale s is exactly s in the rate, so in the small-k*dt
        # limit the H2SO4 production scales by s.
        n_air = air_number_density(jnp.asarray(280.0), jnp.asarray(9.0e4))
        k = float(_k_so2_oh(jnp.asarray(280.0), n_air)) * 2.0e6
        for s in (0.5, 2.0):
            out = self._call(s, dt=1800.0)
            lost = 1.0e-9 * (1.0 - math.exp(-s * k * 1800.0))
            want = lost * float(GAS_SPECIES["h2so4"].molar_mass
                                / GAS_SPECIES["so2"].molar_mass) / 1800.0
            np.testing.assert_allclose(
                np.asarray(out[gas_name("h2so4")]), want, rtol=2e-4)
            # Sulfur is conserved: what SO2 loses H2SO4 gains.
            np.testing.assert_allclose(
                np.asarray(out[gas_name("so2")]) * float(_M["h2so4"] / _M["so2"]),
                -np.asarray(out[gas_name("h2so4")]), rtol=1e-5)
        base = self._call()[gas_name("h2so4")]
        self.assertTrue(bool(jnp.all(self._call(2.0)[gas_name("h2so4")] > base)))
        self.assertTrue(bool(jnp.all(self._call(0.5)[gas_name("h2so4")] < base)))

    def test_does_not_touch_dms_oxidation(self):
        shape = (2,)
        def dms_tend(scale):
            return sulfur_gas_tendencies(
                dms=jnp.full(shape, 1.0e-10), so2=jnp.zeros(shape),
                temperature=jnp.full(shape, 280.0),
                pressure=jnp.full(shape, 9.0e4), oh=jnp.full(shape, 2.0e6),
                no3=jnp.zeros(shape), dt=jnp.asarray(1800.0),
                soag_production=jnp.asarray(0.0),
                so2_oh_scale=jnp.asarray(scale))[gas_name("dms")]
        np.testing.assert_array_equal(np.asarray(dms_tend(1.0)),
                                      np.asarray(dms_tend(3.0)))


if __name__ == "__main__":
    unittest.main()
