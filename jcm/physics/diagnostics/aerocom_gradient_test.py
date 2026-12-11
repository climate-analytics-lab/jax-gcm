"""Derivatives of the AeroCom diagnostics stay finite over empty condensate, night and clean air.

The diagnostics are calibration observables, so gradients are taken through
them: the liquid fraction of the condensate divides by a layer's condensate,
the surface albedo divides by the downwelling shortwave (zero at night), the
Angstrom exponent takes logarithms of aerosol optical depths that vanish in
clean air, and the lognormal cut-off fractions take the logarithm of a mode's
diameter. The value is the plain floored or masked expression; the derivative
is the true one above a physical hold and zero below. Each test evaluates the
forward- and reverse-mode derivative in float32 under ``jax.jit`` with a
tangent and cotangent large enough that any surviving 1/reservoir factor
overflows.
"""
import jax
import jax.numpy as jnp
import numpy as np

import jcm  # noqa: F401  (one division derivative on every supported jax)
from jcm.physics.diagnostics.aerocom import (
    AerocomDiagnostics, _lognormal_number_above, _MIN_CONDENSATE)

F32 = jnp.float32
LEVELS = jnp.asarray(
    [0.0, 1e-38, 1e-30, 1e-25, 1e-22, 1e-19, 1e-16, 1e-13, 1e-12, 1e-9, 1e-6, 1e-3, 0.3, 1.0],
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


def test_liquid_fraction_of_the_condensate_holds_its_derivative_in_clear_air():
    nz, n = 4, LEVELS.shape[0]
    term = AerocomDiagnostics()

    class _Clouds:
        cloud_fraction = jnp.full((nz, n), 0.5)

    p_half = jnp.linspace(1000.0, 101000.0, nz + 1)[:, None] * jnp.ones((1, n))
    temperature = jnp.full((nz, n), 260.0)
    cdnc_ic = jnp.full((nz, n), 1.0e8)
    r_liq = jnp.full((nz, n), 10.0e-6)
    r_ice = jnp.full((nz, n), 30.0e-6)

    def products(qc, qi):
        out = term._cloud_group(
            _Clouds(), temperature, p_half, cdnc_ic,
            jnp.broadcast_to(qc, (nz, n)), jnp.broadcast_to(qi, (nz, n)), r_liq, r_ice)
        return jnp.stack([out["aerocom_lcc"], out["aerocom_cod"]])

    _assert_finite_derivatives(products, LEVELS, LEVELS)
    _assert_finite_derivatives(products, LEVELS, jnp.zeros_like(LEVELS))
    assert _MIN_CONDENSATE <= 1e-12


def test_surface_albedo_holds_its_derivative_at_night():
    n, nlev = LEVELS.shape[0], 3
    term = AerocomDiagnostics(groups=("column",))
    p_half = jnp.linspace(1000.0, 101000.0, nlev + 1)[:, None] * jnp.ones((1, n))

    class _State:
        specific_humidity = jnp.zeros((nlev, n))

    class _Radiation:
        pass

    def albedo(sw_down, sw_up):
        rad = _Radiation()
        rad.surface_sw_down = sw_down
        rad.surface_sw_up = sw_up
        out = term._column_group(_State(), {"radiation": rad}, p_half, None, None)
        return out["aerocom_albedo"]

    down = LEVELS
    up = 0.2 * LEVELS
    y, _, g1, g2 = _assert_finite_derivatives(albedo, down, up)
    # Where the sun is up the albedo is the plain ratio.
    lit = np.asarray(down) >= 1.0
    np.testing.assert_allclose(np.asarray(y)[lit], 0.2, rtol=1e-6)
    # At night (below the hold) the ratio is a constant in the derivative.
    night = np.asarray(down) <= 1.0e-3
    assert np.all(np.asarray(g1[0])[night] == 0.0) and np.all(np.asarray(g1[1])[night] == 0.0)


def test_lognormal_cutoff_fraction_holds_the_diameter_derivative_of_an_empty_mode():
    def above(r_dry):
        return _lognormal_number_above(
            jnp.full_like(r_dry, 1.0e8), r_dry, F32(1.8), 7.0e-8)

    _assert_finite_derivatives(above, LEVELS * 1.0e-6)
    _, _, g1, _ = _assert_finite_derivatives(above, jnp.asarray([1e-8, 5e-8, 1e-7], F32))
    assert np.all(np.asarray(g1[0]) != 0.0)


def test_angstrom_exponent_finite_in_clean_air():
    from jcm.physics.diagnostics import aerocom_aerosol_test as helpers
    from jcm.physics.diagnostics.aerocom_aerosol import aerosol_surface_group
    p_half, state, diag, _ = helpers._scene()
    term = helpers._term()
    for value in (0.0, 1e-38, 1e-30, 1e-20, 1e-12, 1e-9, 1e-6, 1e-3, 0.3):
        def angstrom(od440, od670):
            d = dict(diag)
            d["od440aer"], d["od670aer"] = od440, od670
            return aerosol_surface_group(term, state, d, p_half)["aerocom_ang440670aer"]

        v = jnp.full((2,), value, F32)
        _assert_finite_derivatives(angstrom, v, 0.5 * v)


def test_liquid_fraction_derivative_is_exactly_zero_below_the_condensate_hold():
    from jcm.physics.diagnostics.aerocom_cloud import (
        _LIQUID_FRACTION_HOLD, liquid_fraction)
    assert _MIN_CONDENSATE < 1e-13 < _LIQUID_FRACTION_HOLD
    for total in (0.0, 5e-20, _MIN_CONDENSATE, 1e-16, 1e-13, _LIQUID_FRACTION_HOLD,
                  1e-9, 1e-3):
        qc, qi = F32(0.3 * total), F32(0.7 * total)
        # The value is the plain share above the floor and zero at or below it.
        np.testing.assert_allclose(
            float(liquid_fraction(qc, qi)), 0.3 if total > _MIN_CONDENSATE else 0.0,
            rtol=1e-5)
        tangents = [jax.jvp(liquid_fraction, (qc, qi), t)[1] for t in
                    ((F32(1.0), F32(0.0)), (F32(0.0), F32(1.0)))]
        grads = jax.grad(liquid_fraction, (0, 1))(qc, qi)
        if total <= _LIQUID_FRACTION_HOLD:
            assert tangents[0] == 0.0 and tangents[1] == 0.0, total
            assert grads[0] == 0.0 and grads[1] == 0.0, total
        else:
            # d/dqc = qi / total**2, d/dqi = -qc / total**2.
            np.testing.assert_allclose(float(tangents[0]), 0.7 / total, rtol=1e-4)
            np.testing.assert_allclose(float(tangents[1]), -0.3 / total, rtol=1e-4)
            np.testing.assert_allclose(float(grads[0]), 0.7 / total, rtol=1e-4)
            np.testing.assert_allclose(float(grads[1]), -0.3 / total, rtol=1e-4)
