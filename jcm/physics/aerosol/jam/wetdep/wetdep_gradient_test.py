"""Derivatives of the wet-deposition functions stay finite over near-empty reservoirs.

The in-cloud nucleation-scavenging chain forms ratios of hydrometeor number to
the activating population, the convective in-cloud rate divides by the
updraft condensate, and the re-injection budget takes shares of the total
removal rate and of the incoming precipitation flux. All of them meet exact
zeros and near-empty values in a climate run. The value is the plain floored
or masked expression; the derivative is the true one above a physical hold and
zero below. Each test evaluates the forward- and reverse-mode derivative in
float32 under ``jax.jit`` at an exact zero, subnormal, far-below-float32-square,
hold and ordinary reservoir, with a cotangent large enough that any surviving
1/reservoir factor overflows.
"""
from decimal import Decimal, getcontext

import jax
import jax.numpy as jnp
import numpy as np

import jcm  # noqa: F401  (one division derivative on every supported jax)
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


# ---------------------------------------------------------------------------
# ham_nucleation: the inverse-erf approximation behind ham_m7_invertlogtail
# ---------------------------------------------------------------------------

def _inverse_erf_exact(xie):
    """Evaluate the Fortran's ``sqrt(-b + sqrt(b**2 - c))`` in 60-digit arithmetic."""
    from jcm.physics.aerosol.jam.wetdep.ham_nucleation import _PI
    getcontext().prec = 60
    pi = Decimal(_PI)
    a = (3 * pi * (4 - pi)) / (8 * (pi - 3))
    x = Decimal(float(xie))
    log1mx2 = (1 - x * x).ln()
    b = 2 / pi * a + log1mx2 / 2
    c = log1mx2 * a
    y = (-b + (b * b - c).sqrt()).sqrt()
    return float(-y if x < 0 else y)


def _inverse_erf_plain(xie):
    """Evaluate the Fortran's expression directly in the working precision."""
    from jcm.physics.aerosol.jam.wetdep.ham_nucleation import _PI
    a = (3.0 * _PI * (4.0 - _PI)) / (8.0 * (_PI - 3.0))
    log1mx2 = jnp.log(1.0 - xie * xie)
    b = 2.0 / _PI * a + 0.5 * log1mx2
    c = log1mx2 * a
    y = jnp.sqrt(-b + jnp.sqrt(b * b - c))
    return jnp.where(xie < 0.0, -y, y)


XIE = np.asarray(
    [0.0, 1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 3e-4, 5e-4, 1e-3, 1e-2, 0.1, 0.5, 0.9,
     0.99, 0.999, 0.99999], np.float32)


def test_inverse_erf_matches_the_exact_formula_where_the_plain_one_loses_it():
    from jcm.physics.aerosol.jam.wetdep.ham_nucleation import _inverse_erf_rational
    xie = jnp.asarray(np.concatenate([XIE, -XIE[1:]]))
    exact = np.asarray([_inverse_erf_exact(x) for x in xie])
    new = np.asarray(_inverse_erf_rational(xie))
    plain = np.asarray(_inverse_erf_plain(xie))
    np.testing.assert_allclose(new, exact, rtol=2e-6, atol=0.0)
    # Negative control: the direct float32 evaluation returns exactly 0 below
    # |xie| ~ 5e-4 and is off by 10 % at 1e-3.
    small = (np.abs(np.asarray(xie)) < 4e-4) & (np.asarray(xie) != 0.0)
    assert np.all(plain[small] == 0.0)
    assert abs(plain[np.asarray(xie) == np.float32(1e-3)][0] - exact[list(np.asarray(xie)).index(np.float32(1e-3))]) > 1e-2 * 8.86e-4


def test_inverse_erf_slope_at_zero_is_the_erf_inverse_slope():
    from jcm.physics.aerosol.jam.wetdep.ham_nucleation import _inverse_erf_rational
    _, jv, _, _ = _assert_finite_derivatives(
        _inverse_erf_rational, jnp.asarray([0.0, 1e-9, 1e-6, -1e-6], F32))
    # d erf^-1 / dx at 0 is sqrt(pi) / 2.
    np.testing.assert_allclose(np.asarray(jv[0]), np.sqrt(np.pi) / 2, rtol=1e-3)


def test_inverse_erf_derivatives_finite_across_the_range():
    from jcm.physics.aerosol.jam.wetdep.ham_nucleation import _inverse_erf_rational
    xie = jnp.asarray(np.concatenate([XIE, -XIE, [1.0, -1.0, 1.5, -2.0]]).astype(np.float32))
    _assert_finite_derivatives(_inverse_erf_rational, xie)
    assert _overflows(_inverse_erf_plain, jnp.asarray([1e-4, 3e-4], F32))
    check_gradients(_inverse_erf_rational, (jnp.asarray([0.3, -0.6, 1e-2], F32),), rtol=2e-2)


def test_invertlogtail_radius_derivatives_finite_over_xie():
    from jcm.physics.aerosol.jam.wetdep.ham_nucleation import ham_m7_invertlogtail

    def radius(xie):
        return ham_m7_invertlogtail(F32(1.09e-7), xie, F32(0.46373403))

    xie = jnp.asarray(np.concatenate([XIE, -XIE, [1.0, 2.0, -1.0]]).astype(np.float32))
    _assert_finite_derivatives(radius, xie)


# ---------------------------------------------------------------------------
# ham_nucleation: hydrometeor number over the activating population
# ---------------------------------------------------------------------------

def _water_plain(cdnc, rho, na, frac):
    from jcm.physics.aerosol.jam.activation.ham_activation import ZEPS
    ok = (cdnc > 1.0e-30) & (na > ZEPS)
    num = cdnc * rho * frac
    ratio = jnp.where(ok, num / jnp.where(ok, na, 1.0), 0.0)
    return jnp.where(ok, 1.0 - 2.0 * jnp.clip(ratio, 0.0, 1.0), 1.0)


def test_water_phase_xie_holds_the_population_derivative():
    from jcm.physics.aerosol.jam.wetdep.ham_nucleation import water_phase_xie
    cdnc = jnp.full_like(LEVELS, 1.0e5)
    one = jnp.ones_like(LEVELS)
    half = jnp.full_like(LEVELS, 0.5)

    def new(na):
        return water_phase_xie(cdnc, one, na, half)

    def plain(na):
        return _water_plain(cdnc, one, na, half)

    np.testing.assert_array_equal(np.asarray(new(LEVELS)), np.asarray(plain(LEVELS)))
    _, _, _, g2 = _assert_finite_derivatives(new, LEVELS)
    held = np.asarray(LEVELS) <= 1.0e-3
    np.testing.assert_array_equal(np.asarray(g2[0])[held], 0.0)
    assert _overflows(plain, LEVELS), "negative control"
    _assert_finite_derivatives(lambda c: water_phase_xie(c, one, jnp.full_like(c, 1e8), half),
                               LEVELS)


def _ice_plain(icnc, n_ks, n_as, n_cs, short):
    from jcm.physics.aerosol.jam.activation.ham_activation import ZEPS

    def safe(mask, num, den):
        return jnp.where(mask, num / jnp.where(mask, den, 1.0), 0.0)
    if short == "cs":
        ratio = safe(n_cs > ZEPS, icnc, n_cs)
    elif short == "as":
        ratio = safe(n_as > ZEPS, jnp.maximum(icnc - n_cs, 0.0), n_as)
    else:
        ratio = safe(n_ks > ZEPS, jnp.maximum(icnc - n_cs - n_as, 0.0), n_ks)
    ratio = jnp.clip(ratio, 0.0, 1.0)
    return jnp.where(icnc > 1.0e-30, 1.0 - 2.0 * ratio, 1.0)


def test_ice_phase_xie_holds_the_population_derivative():
    from jcm.physics.aerosol.jam.wetdep.ham_nucleation import ice_phase_xie
    icnc = jnp.full_like(LEVELS, 1.0e4)
    zero = jnp.zeros_like(LEVELS)
    for short in ("ks", "as", "cs"):
        def new(pop, short=short):
            return ice_phase_xie(icnc, pop, pop, pop, short)

        def plain(pop, short=short):
            return _ice_plain(icnc, pop, pop, pop, short)

        np.testing.assert_array_equal(np.asarray(new(LEVELS)), np.asarray(plain(LEVELS)))
        _assert_finite_derivatives(new, LEVELS)
        assert _overflows(plain, LEVELS), f"negative control {short}"
    # An ordinary state: finite differences agree.
    check_gradients(lambda n: ice_phase_xie(F32(1e3), zero[:1] + 0, n, n, "cs"),
                    (jnp.asarray([2e3], F32),), rtol=2e-2)


# ---------------------------------------------------------------------------
# wetdep_term: convective in-cloud rate, evaporated fraction, removal shares
# ---------------------------------------------------------------------------

def test_conv_in_cloud_rate_holds_the_condensate_derivative():
    from jcm.physics.aerosol.jam.wetdep.wetdep_term import (
        WetDepParameters, conv_in_cloud_rate)
    params = WetDepParameters.default()
    form = jnp.full_like(LEVELS, 1.0e-4)
    rho = jnp.ones_like(LEVELS)
    dz = jnp.full_like(LEVELS, 500.0)

    def new(cond):
        return conv_in_cloud_rate(form, cond, rho, dz, params)

    def plain(cond):
        local_form = jnp.maximum(form, 0.0) / (rho * dz)
        rate = params.conv_scav_ratio * local_form / jnp.maximum(cond, 1.0e-30)
        return jnp.where(cond > 1.0e-12, rate, 0.0)

    np.testing.assert_array_equal(np.asarray(new(LEVELS)), np.asarray(plain(LEVELS)))
    _, _, _, g2 = _assert_finite_derivatives(new, LEVELS)
    assert np.all(np.asarray(g2[0])[np.asarray(LEVELS) <= 1.0e-10] == 0.0)
    # Negative control: the plain expression's slope at a just-live
    # condensate is the 1/condensate amplifier, which the hold removes.
    just_live = jnp.asarray([2.0e-12], F32)
    old_slope = jax.grad(lambda q: jnp.sum(plain(jnp.broadcast_to(q, LEVELS.shape))[:1]))(just_live)
    new_slope = jax.grad(lambda q: jnp.sum(new(jnp.broadcast_to(q, LEVELS.shape))[:1]))(just_live)
    assert abs(float(old_slope[0])) > 1.0e10 and float(new_slope[0]) == 0.0
    # Above the hold the derivative is the true one.
    cond = jnp.asarray([1e-4], F32)
    check_gradients(lambda q: new(jnp.broadcast_to(q, LEVELS.shape))[:1], (cond,), rtol=2e-2)


def test_wet_scavenging_term_derivatives_finite_in_virga_and_trace_precipitation():
    """Evaporating fraction and removal shares over trace precipitation fluxes."""
    from jcm.physics.aerosol.jam.wetdep.wetdep_test import WetDepTermTest
    from jcm.physics.aerosol.jam.wetdep.wetdep_term import WetScavenging
    ncols = LEVELS.shape[0]
    state, diagnostics, spec, mass_name = WetDepTermTest()._setup(nlev=4, ncols=ncols)
    clouds = diagnostics["clouds"]
    key = mass_name(spec.modes[0].species[0], spec.modes[0].short)
    term = WetScavenging()

    def loss(form_scale, evap_scale):
        c = clouds.copy(
            precip_formation_rate=clouds.precip_formation_rate * 0.0 + form_scale[None, :],
            precip_evaporation_rate=jnp.zeros_like(clouds.precip_formation_rate)
            + evap_scale[None, :])
        d = dict(diagnostics)
        d["clouds"] = c
        tend, _ = term(state, d, None, None)
        return jnp.stack([tend.tracers[key], tend.tracers[mass_name(
            spec.modes[1].species[0], spec.modes[1].short)]])

    _assert_finite_derivatives(loss, LEVELS * 1e-6, LEVELS * 1e-6)


def _assert_quotient_contract(fn, denominators, floor, hold, numerator_scale):
    """Check the held-quotient contract of a ``numerator / denominator`` site.

    Value: the quotient where the denominator exceeds ``floor``, zero below.
    Derivative, both modes and both arguments: exactly zero at and below
    ``hold`` (including the band between ``floor`` and ``hold`` where the
    value is still the quotient), and ``(1/den, -num/den**2)`` above it.
    """
    for den in denominators:
        d = F32(den)
        n = F32(numerator_scale * den)
        value = fn(n, d)
        expected_value = (numerator_scale if den > floor else 0.0)
        np.testing.assert_allclose(float(value), expected_value, rtol=1e-5)
        tangents = [jax.jvp(fn, (n, d), t)[1] for t in
                    ((F32(1.0), F32(0.0)), (F32(0.0), F32(1.0)))]
        grads = jax.grad(fn, (0, 1))(n, d)
        if den <= hold:
            assert tangents[0] == 0.0 and tangents[1] == 0.0, den
            assert grads[0] == 0.0 and grads[1] == 0.0, den
        else:
            np.testing.assert_allclose(float(tangents[0]), 1.0 / den, rtol=1e-5)
            np.testing.assert_allclose(float(tangents[1]), -numerator_scale / den, rtol=1e-5)
            np.testing.assert_allclose(float(grads[0]), 1.0 / den, rtol=1e-5)
            np.testing.assert_allclose(float(grads[1]), -numerator_scale / den, rtol=1e-5)


def test_evaporating_fraction_holds_its_derivative_in_trace_precipitation():
    from jcm.physics.aerosol.jam.wetdep.wetdep_term import (
        _FLUX_FLOOR, _FLUX_HOLD, evaporating_fraction)
    assert _FLUX_FLOOR < 1e-11 < _FLUX_HOLD
    _assert_quotient_contract(
        evaporating_fraction, (0.0, 5e-13, 1e-12, 1e-11, _FLUX_HOLD, 1e-8, 1e-3),
        _FLUX_FLOOR, _FLUX_HOLD, 0.3)


def test_removal_share_holds_its_derivative_for_a_trace_total_rate():
    from jcm.physics.aerosol.jam.wetdep.wetdep_term import (
        _RATE_FLOOR, _RATE_HOLD, removal_share)
    assert _RATE_FLOOR < 1e-12 < _RATE_HOLD
    _assert_quotient_contract(
        removal_share, (0.0, 1e-16, _RATE_FLOOR, 1e-12, 1e-11, _RATE_HOLD, 1e-8, 1e-3),
        _RATE_FLOOR, _RATE_HOLD, 0.4)


def test_conv_in_cloud_rate_derivative_is_exactly_zero_in_the_held_band():
    from jcm.physics.aerosol.jam.wetdep.wetdep_term import (
        _CONV_CONDENSATE_HOLD, _CONV_CONDENSATE_MIN, WetDepParameters,
        conv_in_cloud_rate)
    params = WetDepParameters.default()
    rho, dz = F32(1.0), F32(500.0)

    def rate(form, cond):
        return conv_in_cloud_rate(form, cond, rho, dz, params)

    form = F32(1e-4)
    for cond in (5e-13, 1e-12, 1e-11, _CONV_CONDENSATE_HOLD):
        # live above the floor (value is the quotient), derivative held
        value = rate(form, F32(cond))
        assert (float(value) > 0.0) == (cond > _CONV_CONDENSATE_MIN)
        assert float(jax.grad(rate, 1)(form, F32(cond))) == 0.0, cond
        assert float(jax.grad(rate, 0)(form, F32(cond))) == 0.0, cond
        assert float(jax.jvp(rate, (form, F32(cond)), (F32(1.0), F32(1.0)))[1]) == 0.0
    cond = F32(1e-6)
    np.testing.assert_allclose(
        float(jax.grad(rate, 1)(form, cond)),
        -float(rate(form, cond)) / float(cond), rtol=1e-5)
