"""Float32 range and derivative robustness of the Kaercher-Lohmann cirrus port.

``cirrus.py`` works in the Fortran's cgs units, where products of the physical
constants reach 1e30 and beyond. These tests pin that the reordered ``A3`` of
``XFRZHOM`` equals the Fortran-order formula, and that forward- and
reverse-mode derivatives of ``_xfrzhom`` stay finite in float32 for
state tangents far larger than the state itself.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.clouds.lohmann_2m import cirrus

_TEMP = np.array([195.0, 205.0, 215.0, 225.0])
_P_HPA = np.array([150.0, 250.0, 400.0])
_V_CMS = np.array([5.0, 50.0, 500.0])


def _states() -> np.ndarray:
    """``_xfrzhom`` arguments (rows) on a grid of cirrus conditions (columns).

    Order: ctot, p_hpa, v_cms, coolr, pw, scr, temp, pice, pwcr, dt, with the
    ice saturation ratio at its homogeneous-freezing threshold ``SCRHOM(T)``.
    """
    cols = []
    for t in _TEMP:
        with jax.enable_x64(True):
            pice = float(cirrus._pisat(jnp.float64(t)))
            scr = float(cirrus._scrhom(jnp.float64(t)))
        for p in _P_HPA:
            for v in _V_CMS:
                cols.append([1.0e3, p, v, cirrus._GRAV * v / cirrus._CPAIR,
                             scr * pice, scr, t, pice, scr * pice, 1200.0])
    return np.array(cols).T


def _a3_fortran_order(pcr, temp):
    """``XFRZHOM``'s ``A3`` as the Fortran writes it (mo_cirrus.f90), left to right."""
    return (0.001 * cirrus._XWW ** 2 * cirrus._HEAT ** 2
            / (cirrus._AVOG * cirrus._XWA * pcr * temp * cirrus._CPAIR))


def _outputs(fn, args):
    return fn(*args)[1:]          # (ci, ri); si is not an input to the nucleation


def _jvp(fn, dtype, scale):
    a = _states()
    primals = tuple(jnp.asarray(r, dtype) for r in a)
    tangents = tuple(jnp.asarray(scale * r, dtype) for r in a)
    return jax.jvp(lambda *x: _outputs(fn, x), primals, tangents)


def test_a3_float32_matches_float64_fortran_order():
    """The folded ``A3`` equals the Fortran-order formula to float32 round-off."""
    pcr = np.geomspace(20.0, 1000.0, 40)[:, None]
    temp = np.linspace(180.0, 240.0, 30)[None, :]
    with jax.enable_x64(True):
        ref = np.asarray(_a3_fortran_order(jnp.asarray(pcr), jnp.asarray(temp)))
    new = np.asarray(cirrus._A3_COEF / (jnp.asarray(pcr, jnp.float32)
                                         * jnp.asarray(temp, jnp.float32)))
    assert np.all(np.isfinite(new)) and np.all(new > 0.0)
    np.testing.assert_allclose(new, ref, rtol=1e-5)


def test_xfrzhom_float32_matches_float64():
    """``_xfrzhom`` in float32 reproduces its own float64 evaluation."""
    a = _states()
    out32 = _outputs(cirrus._xfrzhom, tuple(jnp.asarray(r, jnp.float32) for r in a))
    with jax.enable_x64(True):
        out64 = _outputs(cirrus._xfrzhom, tuple(jnp.asarray(r, jnp.float64) for r in a))
    for o32, o64 in zip(out32, out64):
        np.testing.assert_allclose(np.asarray(o32), np.asarray(o64), rtol=1e-5)


def test_fortran_order_a3_overflows_float32_tangent():
    """Why ``A3`` is folded: left to right, its float32 tangent is not finite.

    The partial product ``AVOG*XWA*PCR*TEMP`` is ~1e30; times ``CPAIR`` its
    tangent leaves the float32 range for a state tangent ~1e2 of the state,
    though the derivative of ``A3`` is ~1e-17 of that scale.
    """
    pcr = jnp.float32(250.0)
    temp = jnp.float32(215.0)
    tangent = (1.0e2 * pcr, 1.0e2 * temp)
    _, naive = jax.jvp(_a3_fortran_order, (pcr, temp), tangent)
    _, folded = jax.jvp(lambda p, t: cirrus._A3_COEF / (p * t), (pcr, temp), tangent)
    assert not bool(jnp.isfinite(naive))
    assert bool(jnp.isfinite(folded))


def test_xfrzhom_float32_jvp_finite_for_huge_state_tangent():
    """A tangent 1e16 times the state gives a finite float32 jvp, equal to float64's."""
    scale = 1.0e16
    _, t32 = _jvp(cirrus._xfrzhom, jnp.float32, scale)
    with jax.enable_x64(True):
        _, t64 = _jvp(cirrus._xfrzhom, jnp.float64, scale)
    for a32, a64 in zip(t32, t64):
        a32 = np.asarray(a32, np.float64)
        assert np.all(np.isfinite(a32))
        np.testing.assert_allclose(a32, np.asarray(a64), rtol=1e-3)


def test_xfrzhom_float32_grad_finite():
    """Reverse mode through ``_xfrzhom`` is finite in float32."""
    args = tuple(jnp.asarray(r, jnp.float32) for r in _states())

    def total(*x):
        ci, ri = _outputs(cirrus._xfrzhom, x)
        return jnp.sum(ci * 1.0e-3) + jnp.sum(ri * 1.0e4)

    grads = jax.grad(total, argnums=tuple(range(10)))(*args)
    for g in grads:
        assert bool(jnp.all(jnp.isfinite(g)))
