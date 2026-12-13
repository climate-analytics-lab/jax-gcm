"""Tests for the fixed-sigma evaluation helpers in speedy_coords.py.

SPEEDY's physics schemes evaluate several boundary-layer diagnostics at fixed
sigma surfaces (via :func:`interp_to_sigma` and :data:`PBL_TOP_SIGMA`) so that
their answers are independent of the number of vertical levels. These tests
lock in the two contracts that makes safe:

1. On the 8-level reference grid the fixed sigmas coincide with model layer
   centres, so fixed-sigma evaluation reproduces the validated 8-level level
   indexing (bit-for-bit up to float32 rounding of the sigma table).
2. On any other grid the evaluation is a static, differentiable linear
   combination of the two bracketing levels.
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.speedy.speedy_coords import (
    PBL_TOP_SIGMA,
    SpeedyCoords,
    compute_speedy_vertical_coords,
    get_speedy_coords,
    interp_to_sigma,
)


class InterpToSigmaTest(unittest.TestCase):
    def test_native_coordinate_metrics_are_unchanged(self):
        for nlev in (7, 8, 16):
            coords = get_speedy_coords(layers=nlev, spectral_truncation=21)
            actual = SpeedyCoords.from_coordinate_system(coords)
            expected = compute_speedy_vertical_coords(nlev)
            for name, value in zip(
                ("hsg", "fsg", "dhs", "sigl", "grdsig", "grdscp", "wvi"),
                expected,
            ):
                np.testing.assert_array_equal(getattr(actual, name), value)

    def test_hybrid_coordinates_preserve_legacy_approximation(self):
        from jcm.physics.echam.echam_levels import get_echam_levels
        from jcm.utils import get_coords

        coords = get_coords(get_echam_levels(47), spectral_truncation=21)
        actual = SpeedyCoords.from_coordinate_system(coords)
        expected = compute_speedy_vertical_coords(47)
        for name, value in zip(
            ("hsg", "fsg", "dhs", "sigl", "grdsig", "grdscp", "wvi"),
            expected,
        ):
            np.testing.assert_array_equal(getattr(actual, name), value)

    def test_reproduces_level_indexing_on_8_level_grid(self):
        # The 8-level sigma table has layer centres at exactly the reference
        # sigmas used by the physics (0.835 = second-lowest, 0.95 = lowest), so
        # fixed-sigma evaluation must return those levels' values.
        _, fsg, *_ = compute_speedy_vertical_coords(8)
        field = jnp.arange(8, dtype=jnp.float32) ** 2 + 3.0
        np.testing.assert_allclose(
            interp_to_sigma(field, fsg, PBL_TOP_SIGMA), field[-2], rtol=1e-5)
        np.testing.assert_allclose(
            interp_to_sigma(field, fsg, 0.95), field[-1], rtol=1e-5)
        np.testing.assert_allclose(
            interp_to_sigma(field, fsg, float(fsg[3])), field[3], rtol=1e-5)

    def test_linear_between_levels(self):
        _, fsg, *_ = compute_speedy_vertical_coords(8)
        # On a field linear in sigma, interpolation is exact at any target.
        field = 2.0 * fsg + 1.0
        for sig_t in (0.3, 0.6, PBL_TOP_SIGMA, 0.9):
            np.testing.assert_allclose(
                interp_to_sigma(field, fsg, sig_t), 2.0 * sig_t + 1.0,
                rtol=1e-5)

    def test_leading_axis_only(self):
        # Interpolation acts on the level axis and broadcasts over trailing
        # (horizontal) axes.
        _, fsg, *_ = compute_speedy_vertical_coords(16)
        field = jnp.tile(fsg[:, None, None], (1, 4, 3)) * jnp.arange(3)
        out = interp_to_sigma(field, fsg, 0.7)
        self.assertEqual(out.shape, (4, 3))
        np.testing.assert_allclose(out, 0.7 * jnp.broadcast_to(jnp.arange(3), (4, 3)),
                                   rtol=1e-5)

    def test_differentiable_with_constant_weights(self):
        # The gather indices and weights depend only on the (static) sigma
        # grid, so the derivative w.r.t. the field is a constant two-point
        # stencil with weights summing to one — and never NaN.
        _, fsg, *_ = compute_speedy_vertical_coords(24)
        grad = jax.grad(lambda f: interp_to_sigma(f, fsg, PBL_TOP_SIGMA))(
            jnp.ones(24))
        self.assertFalse(jnp.isnan(grad).any())
        np.testing.assert_allclose(grad.sum(), 1.0, rtol=1e-6)
        self.assertLessEqual(int((grad != 0).sum()), 2)

    def test_surface_flux_lapse_weight_matches_wvi_on_8_levels(self):
        # The surface-flux scheme extrapolates the surface air temperature with
        # the factor (log(0.99) - sigl[-1]) / (sigl[-1] - log(PBL_TOP_SIGMA)).
        # On the 8-level grid, where PBL_TOP_SIGMA is the second-lowest layer
        # centre, this must equal the original interpolation weight wvi[-1, 1],
        # keeping the validated 8-level surface fluxes unchanged.
        _, _, _, sigl, _, _, wvi = compute_speedy_vertical_coords(8)
        fac = (np.log(0.99) - float(sigl[-1])) / (
            float(sigl[-1]) - np.log(PBL_TOP_SIGMA))
        np.testing.assert_allclose(fac, float(wvi[-1, 1]), rtol=1e-5)

    def test_too_few_levels_for_speedy_physics_raises(self):
        # SPEEDY physics needs kx >= 5 (the convective cloud-top search over
        # interior levels 1..kx-4 is empty below that, and jnp.argmax over an
        # empty axis fails at trace time with an opaque error). The physics-
        # side coordinate builder must reject small kx early and clearly.
        for kx in (2, 3, 4):
            with self.assertRaisesRegex(ValueError, "at least 5"):
                compute_speedy_vertical_coords(kx)
        # kx = 5 is the smallest wired-up count and must construct fine.
        hsg, *_ = compute_speedy_vertical_coords(5)
        self.assertEqual(hsg.shape, (6,))



class TestStratosphereProfile(unittest.TestCase):
    """The latitude-dependent top of the troposphere (stratosphere_sigma_top)."""

    def test_default_is_exactly_the_global_constant(self):
        from jcm.physics.speedy.speedy_coords import (
            stratosphere_mask, stratosphere_sigma_top)
        lat = jnp.linspace(-1.5, 1.5, 48)
        top = stratosphere_sigma_top(lat)
        np.testing.assert_array_equal(np.asarray(top), np.full(48, np.float32(0.2)))
        fsg = jnp.asarray(compute_speedy_vertical_coords(8)[1])
        np.testing.assert_array_equal(
            np.asarray(stratosphere_mask(fsg, top)),
            np.broadcast_to(np.asarray(stratosphere_mask(fsg))[:, None], (8, 48)))

    def test_end_values_and_log_blend(self):
        from jcm.physics.speedy.speedy_coords import stratosphere_sigma_top
        lat = jnp.radians(jnp.array([0.0, 20.0, 35.0, 50.0, 80.0, -80.0]))
        top = np.asarray(stratosphere_sigma_top(lat, 0.085, 0.28, 20.0, 50.0))
        np.testing.assert_allclose(top[[0, 1]], 0.085, rtol=1e-6)
        np.testing.assert_allclose(top[[3, 4, 5]], 0.28, rtol=1e-6)
        # mid-blend: cos^2(pi/4) = 1/2, i.e. the geometric mean
        np.testing.assert_allclose(top[2], np.sqrt(0.085 * 0.28), rtol=1e-5)

    def test_mask_broadcasts_over_any_horizontal_shape(self):
        from jcm.physics.speedy.speedy_coords import stratosphere_mask, stratosphere_sigma_top
        fsg = jnp.asarray(compute_speedy_vertical_coords(16, boundaries=[
            0, .05, .075, .104, .136, .172, .212, .258, .309, .367, .432, .505,
            .587, .679, .783, .9, 1.0])[1])
        lat = jnp.radians(jnp.linspace(-85, 85, 12))
        m1 = stratosphere_mask(fsg, stratosphere_sigma_top(lat, 0.085, 0.28, 20.0, 50.0))
        # (kx, ix, il) layout: the (1, il) profile gives (kx, 1, il)
        m3 = stratosphere_mask(fsg, stratosphere_sigma_top(lat[None], 0.085, 0.28, 20.0, 50.0))
        np.testing.assert_array_equal(np.asarray(m1), np.asarray(m3)[:, 0])
        # one column at a time (a (kx,) block per latitude) agrees column by column
        for j in range(12):
            mj = stratosphere_mask(fsg, stratosphere_sigma_top(lat[j], 0.085, 0.28, 20.0, 50.0))
            np.testing.assert_array_equal(np.asarray(mj), np.asarray(m1)[:, j])
        # more layers are stratospheric at the poles than in the tropics
        assert int(m1[:, 0].sum()) > int(m1[:, 6].sum())

    def test_ozone_weight_follows_profile_and_default(self):
        from jcm.physics.speedy.speedy_coords import ozone_sigma_weight, stratosphere_sigma_top
        fsg = jnp.asarray(compute_speedy_vertical_coords(8)[1])
        np.testing.assert_array_equal(
            np.asarray(ozone_sigma_weight(fsg, 1.0, stratosphere_sigma_top(jnp.zeros(3)))),
            np.broadcast_to(np.asarray(ozone_sigma_weight(fsg, 1.0))[:, None], (8, 3)))


if __name__ == "__main__":
    unittest.main()
