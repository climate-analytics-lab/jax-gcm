"""Keep dinosaur's float32 GPU matmuls at ``Precision.HIGHEST``.

Since 1.5.0, dinosaur resolves float32 ``einsum``/``dot`` calls to bfloat16
emulation on GPU, with two separate defaults. jcm overrides both, for
different reasons, on every jaxlib.

``jax_numpy_utils.FLOAT32_DOT_ALGORITHM`` (``BF16_BF16_F32_X6``) covers the
vertical operators and the ``RealSphericalHarmonics`` transforms of
single-device runs. XLA:GPU has computed one shape of it wrongly: a
contraction whose other operand has a size-1 free dimension. That shape is
exactly the inverse transform of a single-level field, so
``log_surface_pressure`` picks up the same error pattern every step. Two
separate defects have been seen:

* A100 (sm_80), jaxlib 0.10.2 to 0.11.1: when the operand is a compile-time
  constant (the numpy Legendre basis), constant folding permutes its bf16
  split, leaving ~2e-5 relative error instead of ~1e-7. Fixed in jaxlib
  0.11.2. In the hybrid semi-Lagrangian core this integrates into a
  hemispheric mass drift: a T63L47 Held-Suarez aquaplanet reaches a -116 hPa
  NH-SH surface-pressure asymmetry in 30 days, against +0.03 hPa with
  ``HIGHEST`` (#892, neuralgcm/dinosaur#147).
* Hopper and newer (sm_90 and up), every jaxlib tested, 0.10.2 to 0.12.1: XLA's
  ``dot-strength-reduction`` pass expands such a dot into multiplies and a
  reduction, and these GPUs multiply the bf16 pieces in bf16. Each partial
  product is then rounded before it is accumulated, leaving ~2e-3 relative
  error, the accuracy of a single bf16 pass, whether or not the operand is a
  constant. Ampere does those multiplies in float32, where they are exact. The
  fix proposed upstream is openxla/xla#52822. Measured on an RTX PRO 6000
  Blackwell (sm_120): the error is largest at the polar rows, and a T63L47
  ``t63-echam-1m`` warm start falls below 100 K with winds over 400 m/s within
  a simulated day, and is NaN by the second.

The override applies on every jaxlib. Whether X6 is correct depends on the GPU
as well as on the XLA release: a jaxlib that fixed the first defect still has
the second. The override cannot look at the GPU, because it runs on import and
importing jcm creates no backend (#859), and the X6 speed-up it gives up is
about 2 % on an A100 (below).

``spherical_harmonic.FAST_TRANSFORM_DOT_ALGORITHM`` (``BF16_BF16_F32_X3``)
covers the ``FastSphericalHarmonics`` transforms used when ``spmd_mesh`` is
set. The constant-folding bug does not cause this one: disabling that XLA pass
leaves it unchanged. On GPU, 3-pass bfloat16 transforms measurably alter the
solution. A T63L47 Held-Suarez aquaplanet loses 0.1 hPa of global-mean
surface pressure on the first day and spins up about 4 hPa too weakly at
40-60N over 10 days, and ``HIGHEST`` restores the single-device reference. On
CPU, X3 already gives results identical to ``HIGHEST``.

Measured cost: on one A100, +2 % per simulated day single-device and +8 % with
SPMD for the dycore-only Held-Suarez case (the worst case, as physics dilutes
it in full runs). On the RTX PRO 6000, ``t63-echam-1m`` with the override takes
about 5 s per simulated day on both jaxlib 0.10.2 and 0.12.1.

A caller who wants dinosaur's X6 on a GPU where it has been checked can set
``jax_numpy_utils.FLOAT32_DOT_ALGORITHM`` after importing jcm and before
building a model. ``single_level_transform_error("T42", X6)`` in
``dot_precision_test.py`` is the check, run on that GPU with the jaxlib in use:
it should be below 2e-6. ``SingleLevelTransformGpuTest`` in the same file is
not, because it measures the algorithm jcm runs with, which is the override.
CI runs on CPU and skips that test, so run it on a GPU host when changing this
module or the jax pin.
"""

from __future__ import annotations

import logging

import jax
from dinosaur import jax_numpy_utils, spherical_harmonic

logger = logging.getLogger(__name__)

# dinosaur's own defaults. Only these values are replaced, so a caller who
# chose an algorithm before importing jcm keeps their choice.
_DINOSAUR_FLOAT32_DEFAULT = jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6
# dinosaur 1.5.0 shipped X3 for the fast transforms; 1.5.1 ships ``None``,
# which makes ``resolve_dot_precision`` fall back to ``FLOAT32_DOT_ALGORITHM``
# on GPU and ``Precision.HIGHEST`` elsewhere. ``None`` therefore inherits the
# float32 override below and needs no replacement of its own (see
# :func:`effective_transform_dot_algorithm`).
_DINOSAUR_TRANSFORM_DEFAULT = jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3


def effective_transform_dot_algorithm():
    """Return the algorithm dinosaur's fast transforms resolve float32 dots to.

    Mirrors ``jax_numpy_utils.resolve_dot_precision(None, ..., float32_algorithm=
    FAST_TRANSFORM_DOT_ALGORITHM)`` for float32 operands: an explicit transform
    algorithm wins; ``None`` (dinosaur >= 1.5.1) defers to
    ``FLOAT32_DOT_ALGORITHM`` on GPU and to ``Precision.HIGHEST`` on every
    other backend.
    """
    chosen = spherical_harmonic.FAST_TRANSFORM_DOT_ALGORITHM
    if chosen is not None:
        return chosen
    if jax.default_backend() == "gpu":
        return jax_numpy_utils.FLOAT32_DOT_ALGORITHM
    return jax.lax.Precision.HIGHEST


def apply_dot_precision_workaround() -> dict[str, bool]:
    """Resolve dinosaur's float32 GPU dots to ``Precision.HIGHEST``.

    Must run before any dinosaur computation is traced, because dinosaur reads
    both defaults at trace time. It is called on import of
    :mod:`jcm.dycore.dinosaur`, which ``import jcm`` performs.

    ``FLOAT32_DOT_ALGORITHM`` is only consulted on GPU, so that override does
    not change CPU or TPU. ``FAST_TRANSFORM_DOT_ALGORITHM`` applies on every
    platform; on CPU, X3 already matches ``HIGHEST``, and on TPU the override
    trades speed for the same accuracy as the other backends. dinosaur 1.5.1
    ships that default as ``None`` (defer to ``FLOAT32_DOT_ALGORITHM`` on GPU,
    ``HIGHEST`` elsewhere); it is left alone, because the float32 override
    already resolves it to ``HIGHEST``.

    Returns which of the two defaults were changed.
    """
    changed = {"float32": False, "fast_transform": False}
    if jax_numpy_utils.FLOAT32_DOT_ALGORITHM == _DINOSAUR_FLOAT32_DEFAULT:
        jax_numpy_utils.FLOAT32_DOT_ALGORITHM = jax.lax.Precision.HIGHEST
        changed["float32"] = True
    if spherical_harmonic.FAST_TRANSFORM_DOT_ALGORITHM == _DINOSAUR_TRANSFORM_DEFAULT:
        spherical_harmonic.FAST_TRANSFORM_DOT_ALGORITHM = jax.lax.Precision.HIGHEST
        changed["fast_transform"] = True
    if any(changed.values()):
        logger.debug("dinosaur float32 dots -> Precision.HIGHEST: %s", changed)
    return changed
