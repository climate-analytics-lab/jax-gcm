"""Tests for :mod:`jcm.dycore.dinosaur.dot_precision`."""

from __future__ import annotations

import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np
from dinosaur import jax_numpy_utils, spherical_harmonic

from jcm.dycore.dinosaur import dot_precision

X6 = jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6
X3 = jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3
HIGHEST = jax.lax.Precision.HIGHEST


def _dinosaur_defaults():
    """Patch both dinosaur defaults back to their upstream values for a test."""
    return (mock.patch.object(jax_numpy_utils, "FLOAT32_DOT_ALGORITHM", X6),
            mock.patch.object(spherical_harmonic, "FAST_TRANSFORM_DOT_ALGORITHM", X3))


class ApplyWorkaroundTest(unittest.TestCase):

    def test_replaces_both_defaults(self):
        p1, p2 = _dinosaur_defaults()
        with p1, p2:
            changed = dot_precision.apply_dot_precision_workaround()
            self.assertEqual(changed, {"float32": True, "fast_transform": True})
            self.assertEqual(jax_numpy_utils.FLOAT32_DOT_ALGORITHM, HIGHEST)
            self.assertEqual(spherical_harmonic.FAST_TRANSFORM_DOT_ALGORITHM, HIGHEST)

    def test_override_does_not_depend_on_the_jaxlib_version(self):
        # jaxlib 0.11.2 fixed the A100 defect but not the one on Hopper and newer
        # GPUs, so the jaxlib version alone does not say whether X6 is correct.
        for version in ("0.10.2", "0.11.2", "0.12.1", "99.0.0"):
            p1, p2 = _dinosaur_defaults()
            with p1, p2, mock.patch.object(jaxlib, "__version__", version):
                changed = dot_precision.apply_dot_precision_workaround()
                self.assertEqual(changed, {"float32": True, "fast_transform": True}, version)
                self.assertEqual(jax_numpy_utils.FLOAT32_DOT_ALGORITHM, HIGHEST, version)

    def test_respects_caller_chosen_algorithms(self):
        chosen = jax.lax.DotAlgorithmPreset.BF16_BF16_F32
        with mock.patch.object(jax_numpy_utils, "FLOAT32_DOT_ALGORITHM", chosen), \
                mock.patch.object(spherical_harmonic, "FAST_TRANSFORM_DOT_ALGORITHM", chosen):
            changed = dot_precision.apply_dot_precision_workaround()
            self.assertEqual(changed, {"float32": False, "fast_transform": False})
            self.assertEqual(jax_numpy_utils.FLOAT32_DOT_ALGORITHM, chosen)
            self.assertEqual(spherical_harmonic.FAST_TRANSFORM_DOT_ALGORITHM, chosen)

    def test_none_transform_default_defers_to_the_float32_override(self):
        # dinosaur >= 1.5.1 ships FAST_TRANSFORM_DOT_ALGORITHM = None: the
        # transforms then resolve through FLOAT32_DOT_ALGORITHM on GPU and to
        # HIGHEST elsewhere, so there is nothing to replace, and the float32
        # override is what makes the transforms HIGHEST.
        with mock.patch.object(jax_numpy_utils, "FLOAT32_DOT_ALGORITHM", X6), \
                mock.patch.object(spherical_harmonic, "FAST_TRANSFORM_DOT_ALGORITHM", None):
            changed = dot_precision.apply_dot_precision_workaround()
            self.assertEqual(changed, {"float32": True, "fast_transform": False})
            self.assertIsNone(spherical_harmonic.FAST_TRANSFORM_DOT_ALGORITHM)
            self.assertEqual(dot_precision.effective_transform_dot_algorithm(), HIGHEST)
            # dinosaur's own resolution agrees with the mirror on this backend.
            x = jnp.ones((2, 2), jnp.float32)
            resolved = jax_numpy_utils.resolve_dot_precision(
                None, x, x, float32_algorithm=spherical_harmonic.FAST_TRANSFORM_DOT_ALGORITHM)
            self.assertEqual(resolved, dot_precision.effective_transform_dot_algorithm())

    def test_applied_on_import(self):
        # jcm imports jcm.dycore.dinosaur, which applies the workaround. What
        # matters is the algorithm the transforms actually resolve to, whichever
        # default this dinosaur release ships (X3 in 1.5.0, None since 1.5.1).
        self.assertEqual(jax_numpy_utils.FLOAT32_DOT_ALGORITHM, HIGHEST)
        self.assertEqual(dot_precision.effective_transform_dot_algorithm(), HIGHEST)


def single_level_transform_error(grid_name, algorithm):
    """Relative error of a single-level inverse transform run with ``algorithm``.

    The inverse transform of a single-level (size-1 leading dim) field, with
    dinosaur's constant Legendre basis, is the shape XLA:GPU gets wrong in X6
    and the one that produces log surface pressure. The reference is a float64
    numpy evaluation of the same basis. On a GPU, passing X6 measures what the
    override avoids: ~2e-5 on an A100 with jaxlib < 0.11.2 and 1e-3 to 3e-3 on an
    RTX PRO 6000 Blackwell with jaxlib 0.10.2 to 0.12.1, against ~5e-7 for
    correct float32.
    """
    grid = getattr(spherical_harmonic.Grid, grid_name)()
    x = np.random.default_rng(0).standard_normal((1,) + grid.modal_shape).astype(np.float32)
    basis = grid.spherical_harmonics.basis
    p = np.asarray(basis.p, np.float64)
    f = np.asarray(basis.f, np.float64)
    expected = np.einsum("im,...mj->...ij", f,
                         np.einsum("mjl,...ml->...mj", p, x.astype(np.float64)))
    with mock.patch.object(jax_numpy_utils, "FLOAT32_DOT_ALGORITHM", algorithm):
        # A fresh function per call, so jit cannot reuse a trace made with
        # another algorithm.
        actual = np.asarray(jax.jit(lambda v: grid.to_nodal(v))(jnp.asarray(x)), np.float64)
    return float(np.abs(actual - expected).max() / np.abs(expected).max())


@unittest.skipUnless(jax.default_backend() == "gpu", "the X6 defects are GPU-only")
class SingleLevelTransformGpuTest(unittest.TestCase):
    """The algorithm jcm runs with must transform a single level accurately."""

    def test_single_level_inverse_transform(self):
        for name in ("T42", "TL63"):
            with self.subTest(grid=name):
                error = single_level_transform_error(
                    name, jax_numpy_utils.FLOAT32_DOT_ALGORITHM)
                self.assertLess(error, 2e-6)


if __name__ == "__main__":
    unittest.main()
