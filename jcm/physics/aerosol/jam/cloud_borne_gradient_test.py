"""Derivatives of the cloud-borne exchange stay finite over near-empty cloud processes.

The evaporated fraction of the cloud-borne reservoir divides by the cell's
condensate, and a pair's liquid share divides by the pair's activated
partition; both are zero in a clear or aerosol-free cell and tiny at a cloud
edge. The value is the plain floored or masked expression; the derivative is
the true one above a physical hold and zero below. The test evaluates the
forward- and reverse-mode derivative in float32 under ``jax.jit`` at an exact
zero, subnormal, far-below-float32-square, hold and ordinary reservoir, with a
tangent and cotangent large enough that any surviving 1/reservoir factor
overflows.
"""
import jax
import jax.numpy as jnp
import numpy as np

import jcm  # noqa: F401  (one division derivative on every supported jax)
from jcm.physics.aerosol.jam.cloud_borne import CloudBorneExchange
from jcm.physics.aerosol.jam import cloud_borne_test

F32 = jnp.float32
LEVELS = jnp.asarray(
    [0.0, 1e-38, 1e-30, 1e-25, 1e-22, 1e-19, 1e-16, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-6, 1e-3],
    F32)
BIG = 1.0e20


def _finite(x):
    return bool(np.all(np.isfinite(np.asarray(x))))


def _derivatives(fn, *args):
    @jax.jit
    def both(*a):
        y, jv = jax.jvp(fn, a, tuple(jnp.ones_like(x) for x in a))
        _, jv_big = jax.jvp(fn, a, tuple(jnp.full_like(x, BIG) for x in a))
        _, pull = jax.vjp(fn, *a)
        return y, (jv, jv_big), pull(jnp.ones_like(y)), pull(jnp.full_like(y, BIG))
    return both(*args)


def _assert_finite_derivatives(fn, *args):
    y, jv, g1, g2 = _derivatives(fn, *args)
    assert _finite(y), "value"
    assert _finite(jv[0]) and _finite(jv[1]), "jvp"
    assert all(_finite(g) for g in g1), "vjp (ones)"
    assert all(_finite(g) for g in g2), "vjp (large cotangent)"


def test_exchange_derivatives_finite_over_trace_condensate_and_activated_fractions():
    n = LEVELS.shape[0]
    helper = cloud_borne_test.CloudBorneExchangeTest()
    state, diagnostics = helper._setup(
        nlev=3, ncols=n, cloud_fraction=0.0, q_cb=1.0e-10, n_cb=1.0e7)
    clouds = diagnostics["clouds"]
    act = diagnostics["_jam_activation"]
    term = CloudBorneExchange()
    shape = state.temperature.shape
    dt = 1800.0

    def tendencies(evaporation, pool, frac_scale):
        clouds.condensate_evaporation_rate = jnp.broadcast_to(evaporation, shape) / dt
        clouds.incloud_liquid = jnp.broadcast_to(pool, shape)
        clouds.process_cloud_fraction = jnp.full(shape, 0.5)
        d = dict(diagnostics)
        d["_jam_activation"] = act.replace(
            number_frac=act.number_frac * frac_scale, mass_frac=act.mass_frac * frac_scale) \
            if hasattr(act, "replace") else act.copy(
                number_frac=act.number_frac * frac_scale, mass_frac=act.mass_frac * frac_scale)
        tend, _ = term(state, d, None, None)
        return jnp.stack([v for _, v in sorted(tend.tracers.items())])

    ones = jnp.ones((n,), F32)
    _assert_finite_derivatives(tendencies, LEVELS, LEVELS, ones)
    _assert_finite_derivatives(tendencies, ones * 1e-3, ones * 1e-3, LEVELS)
