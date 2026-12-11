"""Derivatives of the activation scheme stay finite over empty populations and PDF tails.

The updraft-PDF weighted means divide by the total Gaussian weight, which
underflows to nothing when the large-scale updraft puts every bin in the tail;
the activated fraction and the available-to-activated ratios divide by a
population that is zero in an aerosol-free cell; the ARG peak supersaturation
takes ``1/sqrt(1/Smax**2)`` of an empty population. The value is the plain
floored or masked expression; the derivative is the true one above a physical
hold and zero below. Each test evaluates the forward- and reverse-mode
derivative in float32 under ``jax.jit``, with a cotangent large enough that
any surviving 1/reservoir factor overflows.
"""
import jax
import jax.numpy as jnp
import numpy as np

import jcm  # noqa: F401  (one division derivative on every supported jax)
from jcm.physics.aerosol.jam.activation.ham_activation import (
    ZEPS, ham_arg, ham_updraft, ham_updraft_mean)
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


# Large-scale pressure velocity [Pa/s] that moves the updraft-PDF bins from the
# bulk of the Gaussian (0) into its far tail, where the total weight underflows.
OMEGA = jnp.asarray([0.0, 1.0, 3.0, 5.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 15.0, 30.0, -5.0], F32)


def _updraft_args(omega):
    ones = jnp.ones_like(omega)
    return jnp.full_like(omega, 0.1), omega, ones


def test_updraft_mean_holds_the_derivative_when_the_pdf_has_no_weight_on_the_bins():
    def new(omega):
        tke, om, rho = _updraft_args(omega)
        return ham_updraft_mean(tke, om, rho, 0.0, 0.7, n_pdf_bins=20)

    def plain(omega):
        tke, om, rho = _updraft_args(omega)
        w, pwpdf = ham_updraft(tke, om, rho, 0.0, 0.7, n_pdf_bins=20)
        weight = jnp.where(w > ZEPS, pwpdf, 0.0)
        total = jnp.sum(weight, axis=0)
        ok = total > 0.0
        return jnp.where(ok, jnp.sum(w * weight, axis=0) / jnp.where(ok, total, 1.0), 0.0)

    np.testing.assert_array_equal(np.asarray(new(OMEGA)), np.asarray(plain(OMEGA)))
    _assert_finite_derivatives(new, OMEGA)
    assert _overflows(plain, OMEGA), "negative control"
    check_gradients(new, (jnp.asarray([-2.0, 0.5], F32),), rtol=3e-2)


def _arg_inputs(n):
    r_dry = jnp.full((2, n), 1e-7, F32)
    a = jnp.full((2, n), 1e-9, F32)
    b = jnp.full((2, n), 0.5, F32)
    can_activate = jnp.asarray([True, False])
    sigma_g = jnp.full((2,), 1.6, F32)
    return r_dry, a, b, can_activate, sigma_g


def test_ham_arg_pdf_fraction_derivatives_finite_in_the_updraft_tail_and_empty_cells():
    n = OMEGA.shape[0]
    r_dry, a, b, can_activate, sigma_g = _arg_inputs(n)
    t = jnp.full((n,), 280.0, F32)
    p = jnp.full((n,), 9.0e4, F32)
    q = jnp.full((n,), 5.0e-3, F32)
    esw = jnp.full((n,), 1000.0, F32)

    def activated(omega, number_scale):
        tke, om, rho = _updraft_args(omega)
        w, pwpdf = ham_updraft(tke, om, rho, 0.0, 0.7, n_pdf_bins=20)
        number = jnp.full((2, n), 1.0e8, F32) * number_scale
        cdnc, frac, *_ = ham_arg(r_dry, number, a, b, can_activate, sigma_g, w, pwpdf, t, p, q, esw)
        return jnp.concatenate([cdnc[None], frac])

    _assert_finite_derivatives(activated, OMEGA, jnp.ones_like(OMEGA))
    _assert_finite_derivatives(activated, jnp.full_like(OMEGA, 0.5), LEVELS)


def test_arg_peak_supersaturation_derivatives_finite_for_an_empty_population():
    from jcm.physics.aerosol.jam.activation.arg import arg_activation
    n = LEVELS.shape[0]
    m = 2
    can = jnp.asarray([1.0, 0.0]).reshape(m, 1, 1)
    sigma_g = jnp.full((m, 1, 1), 1.6, F32)

    def new(number):
        num = jnp.broadcast_to(number[None, :, None], (m, n, 1))
        out = arg_activation(
            jnp.full((m, n, 1), 1e-7, F32), jnp.full((m, n, 1), 0.5, F32), num, sigma_g, can,
            jnp.full((n, 1), 0.3, F32), jnp.full((n, 1), 280.0, F32),
            jnp.full((n, 1), 9.0e4, F32), 1.6)
        return jnp.concatenate([jnp.ravel(o) for o in out])

    _assert_finite_derivatives(new, LEVELS)
    check_gradients(lambda x: new(x)[:1], (jnp.asarray([1e8], F32),), rtol=3e-2)


def test_term_activated_fractions_derivatives_finite_over_empty_populations():
    from jcm.physics.aerosol.jam.activation.ham_activation_term import HamActivation
    from jcm.physics.aerosol.jam.activation.ham_activation_test import HamActivationTermTest
    n = LEVELS.shape[0]
    helper = HamActivationTermTest()
    for scheme in ("arg", "lin_leaitch"):
        state, diag = helper._state_and_diag(nlev=3, ncols=n, scheme=scheme)
        term = HamActivation(helper._spec(), scheme=scheme)
        jam = diag["_jam_state"]

        def outputs(number_scale, tke, term=term, state=state, diag=diag, jam=jam):
            d = dict(diag)
            d["_jam_state"] = jam.replace(number=jam.number * number_scale[None, None, :]) \
                if hasattr(jam, "replace") else jam.copy(
                    number=jam.number * number_scale[None, None, :])
            d["vertical_diffusion"] = type("V", (), {"tke": jnp.broadcast_to(tke, (3, n))})()
            _, out = term(state, d, None, None)
            act = out["_jam_activation"]
            return jnp.stack([out["activated_cdnc"], out["activated_fraction"],
                              act.number_frac[0], act.mass_frac[0]])

        _assert_finite_derivatives(outputs, LEVELS, jnp.full((n,), 0.3, F32))
