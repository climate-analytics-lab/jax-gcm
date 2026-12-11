"""Derivatives of the mixed-phase freezing partition stay finite over empty classes.

The dust and soot fractions of the activated droplets and of the insoluble
population divide by those populations, which are zero in an aerosol-free
cell, and each species' share of its class divides by the class mass. The value
is the plain masked or floored expression; the derivative is the true one above
a physical hold and zero below. Each test evaluates the forward- and
reverse-mode derivative in float32 under ``jax.jit`` at an exact zero,
subnormal, far-below-float32-square, hold and ordinary reservoir, with a
tangent and cotangent large enough that any surviving 1/reservoir factor
overflows.
"""
import jax
import jax.numpy as jnp
import numpy as np

import jcm  # noqa: F401  (one division derivative on every supported jax)
from jcm.physics.aerosol.jam import MAM4_SPEC
from jcm.physics.aerosol.jam.ice_nucleation import ham_freezing as hf
from jcm.physics.aerosol.jam.ice_nucleation.ham_freezing import (
    MAM4_FREEZING_CLASSES, ZEPS, ham_freezing_aerosol)
from jcm.testing import check_gradients

F32 = jnp.float32
LEVELS = jnp.asarray(
    [0.0, 1e-38, 1e-30, 1e-25, 1e-22, 1e-19, 1e-16, 3e-16, 1e-12, 1e-9, 1e-6, 1e-3, 0.3, 1.0],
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
    return y, jv, g1, g2


def _overflows(fn, *args):
    """Report whether the plain expression has a non-finite derivative."""
    _, jv_big = jax.jvp(fn, args, tuple(jnp.full_like(x, BIG) for x in args))
    y, pull = jax.vjp(fn, *args)
    return not (_finite(jv_big) and all(_finite(g) for g in pull(jnp.full_like(y, BIG))))


def _plain_fraction(n, total):
    den = total + ZEPS
    below = n < den
    return jnp.where(below, n / jnp.where(below, den, 1.0), 1.0)


def test_fraction_holds_the_population_derivative():
    n = jnp.full_like(LEVELS, 1.0e-16)

    def new(total):
        return hf._fraction(n, total)

    def plain(total):
        return _plain_fraction(n, total)

    np.testing.assert_array_equal(np.asarray(new(LEVELS)), np.asarray(plain(LEVELS)))
    _, _, _, g2 = _assert_finite_derivatives(new, LEVELS)
    assert np.all(np.asarray(g2[0])[np.asarray(LEVELS) <= hf._POPULATION_HOLD] == 0.0)
    # Negative control: a droplet population of 1e-16 m-3 against dust of 1e-17 m-3
    # has the 1/total amplifier (4.5e15) in the plain expression, held to zero here.
    d_old = jax.grad(lambda t: jnp.sum(plain(t)))(jnp.zeros_like(LEVELS) + 1e-17)
    d_new = jax.grad(lambda t: jnp.sum(new(t)))(jnp.zeros_like(LEVELS) + 1e-17)
    assert float(jnp.abs(d_old).max()) > 1e12 and float(jnp.abs(d_new).max()) == 0.0
    _assert_finite_derivatives(lambda x: hf._fraction(x, LEVELS), jnp.full_like(LEVELS, 1e-15))
    check_gradients(lambda t: hf._fraction(F32(1e3), t), (jnp.asarray([1e8], F32),), rtol=2e-2)


def _masses(scale):
    """Return the MAM4 freezing classes' masses [kg/kg], scaled per column."""
    out = {}
    base = {("du", "acc"): 2e-10, ("so4", "acc"): 1e-9, ("bc", "acc"): 1e-11,
            ("du", "cor"): 3e-9, ("ss", "cor"): 1e-9, ("bc", "pcm"): 5e-11,
            ("poa", "pcm"): 2e-10}
    for short in ("acc", "cor", "pcm"):
        for sp in MAM4_SPEC.mode(short).species:
            out[(sp, short)] = base.get((sp, short), 0.0) * scale
    return out


def test_freezing_partition_derivatives_finite_over_empty_classes_and_populations():
    n = LEVELS.shape[0]
    full = lambda v: jnp.full((n,), v, F32)  # noqa: E731

    def partition(scale, cdnc, n_pcm):
        fa = ham_freezing_aerosol(
            MAM4_SPEC, MAM4_FREEZING_CLASSES, _masses(scale), {"pcm": n_pcm},
            {"acc": 3e7 * scale, "cor": 5e4 * scale, "ait": full(0.0)},
            {"acc": full(1e-7), "ait": full(2e-8), "cor": full(1e-6), "pcm": full(3e-8)},
            full(0.7), cdnc)
        return jnp.stack([fa.dust_soluble, fa.dust_insoluble_accumulation,
                          fa.dust_insoluble_coarse, fa.bc_soluble, fa.bc_insoluble])

    _assert_finite_derivatives(partition, LEVELS, full(5e7), full(5e8))
    _assert_finite_derivatives(partition, full(1.0), LEVELS * 1e8, LEVELS * 1e8)
    check_gradients(
        lambda s: partition(s, full(5e7)[:1], full(5e8)[:1]),
        (jnp.asarray([1.0], F32),), rtol=3e-2)


def test_species_share_holds_its_derivative_for_a_trace_class():
    # A species' share of its class is ``mass / class mass``; the class mass
    # between the forward floor ZEPS and ``_CLASS_MASS_HOLD`` leaves the value
    # the plain share but holds its derivative, in both AD modes.
    species = MAM4_SPEC.mode("acc").species
    assert "du" in species
    others = [sp for sp in species if sp != "du"]

    def share(du, rest):
        masses = {("du", "acc"): du, **{(sp, "acc"): rest for sp in others}}
        return hf._ratio_pow(MAM4_SPEC, "acc", "du", masses, False)

    assert hf.ZEPS < 4e-16 < hf._CLASS_MASS_HOLD
    for du, rest, held in ((F32(2e-16), F32(1e-16), True), (F32(2e-9), F32(1e-9), False)):
        value = share(du, rest)
        total = float(du) + len(others) * float(rest)
        np.testing.assert_allclose(float(value), (float(du) / total) ** (2.0 / 3.0), rtol=1e-5)
        tangent = jax.jvp(share, (du, rest), (F32(1.0), F32(0.0)))[1]
        cotangent = jax.grad(share, (0, 1))(du, rest)
        if held:
            assert float(tangent) == 0.0
            assert float(cotangent[0]) == 0.0 and float(cotangent[1]) == 0.0
        else:
            ratio = float(du) / total
            expected = (2.0 / 3.0) * ratio ** (-1.0 / 3.0) * (total - float(du)) / total ** 2
            np.testing.assert_allclose(float(tangent), expected, rtol=1e-4)
            np.testing.assert_allclose(float(cotangent[0]), expected, rtol=1e-4)
