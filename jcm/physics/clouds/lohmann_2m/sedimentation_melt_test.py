"""Tests of ``sedimentation_ice``'s fall speeds and of its derivative.

``CloudParams2M.sediment_inflow_at_own_speed`` selects which mean crystal mass
sets the speed at which the incoming ice flux relaxes in a layer: the ice
already in the layer (ECHAM's single speed) or the incoming flux's own;
``sediment_mean_mass_cover_floor`` floors the cover in the resident mean mass.
``sediment_surrogate_derivative`` (off by default) keeps the selected form's value and gives it
the two-population form's derivative. The slope tests use the exact
derivative of each form (``_ECHAM`` and friends have the selector off).
``melt_surrogate_derivative`` (off by default) keeps the melt energy limit's
value and holds it in the derivative.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jcm.constants as c
from jcm.physics.clouds.lohmann_2m.sedimentation_melt import (
    melt_falling_flux,
    sedimentation_ice,
)
from jcm.physics.clouds.lohmann_2m_params import CloudParams2M
from jcm.testing import check_gradients

_DEFAULT = CloudParams2M.default()
_ECHAM = dataclasses.replace(_DEFAULT, sediment_surrogate_derivative=False)
_SURROGATE = dataclasses.replace(_DEFAULT, sediment_surrogate_derivative=True)
_OWN = dataclasses.replace(_ECHAM, sediment_inflow_at_own_speed=True)
_FLOOR = dataclasses.replace(_ECHAM, sediment_mean_mass_cover_floor=True)
_BOTH = dataclasses.replace(_OWN, sediment_mean_mass_cover_floor=True)
_DT = 720.0


def _layer(resident_ice=1.0e-10, cover=0.0, icnc=0.0, flux=1.7e-5,
           flux_n=7.8e4, dtype=jnp.float32):
    """Build a clear layer under an ice cloud (column 12852 k46 of the January state)."""
    a = lambda v: jnp.asarray(v, dtype)  # noqa: E731
    return dict(
        cloud_fraction=a(cover), air_density_correction=a(1.0),
        pressure_thickness=a(2500.0), air_density=a(1.37),
        inv_air_density_rcp=a(1.0 / 1.37), ice_mmr_gridmean=a(resident_ice),
        icnc_in_cloud=a(icnc), ice_flux=a(flux), ice_flux_n=a(flux_n),
        falling_ice_fraction=a(1.0))


def _held_ice(params, **layer):
    return sedimentation_ice(**_layer(**layer), dt=jnp.asarray(_DT, jnp.float32),
                             params=params)[0]


@pytest.mark.parametrize("params", [_ECHAM, _OWN, _FLOOR, _BOTH],
                         ids=["echam", "own", "floor", "both"])
def test_sedimentation_conserves_ice_mass(params):
    """Ice the layer gains is ice the outgoing flux loses: q·Δp/g + F·Δt."""
    x = _layer(resident_ice=3.0e-6, cover=0.5, icnc=2.0e5)
    q1, _, f1, *_ = sedimentation_ice(**x, dt=jnp.asarray(_DT, jnp.float32), params=params)
    before = float(x["ice_mmr_gridmean"]) * 2500.0 / c.grav + float(x["ice_flux"]) * _DT
    after = float(q1) * 2500.0 / c.grav + float(f1) * _DT
    np.testing.assert_allclose(after, before, rtol=1e-5)
    assert float(q1) > 0.0 and float(f1) > 0.0


def test_same_crystals_give_echams_relaxation():
    """Where the incoming crystals have the layer's own mean mass the two forms agree."""
    resident, icnc, cover, rho = 4.0e-6, 3.0e5, 1.0, 1.37
    mean_mass = rho * resident / (icnc * cover)
    flux = 2.0e-6
    kw = dict(resident_ice=resident, cover=cover, icnc=icnc, flux=flux,
              flux_n=flux / mean_mass)
    out_echam = sedimentation_ice(**_layer(**kw), dt=jnp.asarray(_DT, jnp.float32), params=_ECHAM)
    out_own = sedimentation_ice(**_layer(**kw), dt=jnp.asarray(_DT, jnp.float32), params=_OWN)
    for e, o in zip(out_echam, out_own):
        np.testing.assert_allclose(np.asarray(o), np.asarray(e), rtol=2e-6)


def test_held_up_ice_does_not_follow_a_vanishing_resident_ice():
    """The hold-up of a finite incoming flux is set by the incoming crystals.

    With ECHAM's single speed, the speed in a layer without crystals of its
    own comes from the layer's ice over the ``icemin`` floor number, so a
    resident ice of 1e-10 kg/kg sets how much of 1.7e-5 kg m-2 s-1 is held
    back: the slope of the held ice with respect to the resident ice is about
    -1e3. With the incoming flux at its own speed the slope is that of the
    resident ice's own decay, at most 1.
    """
    slope = lambda p: float(jax.grad(  # noqa: E731
        lambda q: _held_ice(p, resident_ice=q))(jnp.asarray(1.0e-10, jnp.float32)))
    assert slope(_ECHAM) < -100.0
    assert abs(slope(_OWN)) <= 1.0
    # and the incoming ice is still held back: the layer gains ice
    assert float(_held_ice(_OWN)) > 1.0e-6


def test_held_up_ice_does_not_follow_a_sub_threshold_cover():
    """In a layer whose cover is below ``clc_min`` the cover does not set the hold-up.

    The resident number enters as ``picnc·paclc``, so with one speed per layer
    the hold-up of the incoming flux follows a cover of 4e-4 (column 5249 k38).
    """
    kw = dict(resident_ice=1.0e-6, icnc=3.5e6, flux=5.7e-6, flux_n=3.4e5)
    slope = lambda p: float(jax.grad(  # noqa: E731
        lambda cf: _held_ice(p, cover=cf, **kw))(jnp.asarray(3.7e-4, jnp.float32)))
    assert abs(slope(_OWN)) < 0.1 * abs(slope(_ECHAM))


def test_number_less_inflow_keeps_echams_speed():
    """An incoming flux without a number flux has no mean mass; it takes the layer's speed."""
    kw = dict(resident_ice=3.0e-6, cover=0.5, icnc=2.0e5, flux=2.0e-6, flux_n=0.0)
    np.testing.assert_array_equal(np.asarray(_held_ice(_OWN, **kw)),
                                  np.asarray(_held_ice(_ECHAM, **kw)))


def test_own_speed_gradients():
    """AD against central differences through both relaxation terms."""
    def f(q, cf, flux, flux_n):
        x = _layer(resident_ice=q, cover=cf, icnc=2.0e5, flux=flux, flux_n=flux_n)
        out = sedimentation_ice(**x, dt=jnp.asarray(_DT, jnp.float32), params=_OWN)
        return out[0], out[2], out[3]
    args = tuple(jnp.asarray(v, jnp.float32) for v in (3.0e-6, 0.5, 2.0e-6, 3.0e3))
    check_gradients(f, args, rtol=5e-2)


def test_resident_mean_mass_takes_the_cover_floor():
    """Below ``clc_min`` the resident crystals' mean mass does not follow the cover.

    ECHAM converts the in-cloud number to a grid mean with the raw cover for
    the fall speed only; the radius of the same crystals elsewhere in the
    scheme uses the cover floored at ``clc_min``. Column 10313 k21 of the
    January state (cover 1.2e-3, no incoming ice) has a one-step eigenvalue
    of +17.6 through it.
    """
    kw = dict(resident_ice=5.9e-8, icnc=1.66e5, flux=0.0, flux_n=0.0)
    slope = lambda p: float(jax.grad(  # noqa: E731
        lambda cf: _held_ice(p, cover=cf, **kw))(jnp.asarray(1.2e-3, jnp.float32)))
    assert abs(slope(_ECHAM)) > 1.0e-6
    assert slope(_FLOOR) == 0.0
    # at and above clc_min the two conversions are the same
    for cf in (0.01, 0.3, 1.0):
        np.testing.assert_array_equal(np.asarray(_held_ice(_FLOOR, cover=cf, **kw)),
                                      np.asarray(_held_ice(_ECHAM, cover=cf, **kw)))


def test_both_switches_gradients():
    """AD against central differences with both switches, cover below clc_min."""
    def f(q, cf, flux, flux_n):
        x = _layer(resident_ice=q, cover=cf, icnc=2.0e5, flux=flux, flux_n=flux_n)
        out = sedimentation_ice(**x, dt=jnp.asarray(_DT, jnp.float32), params=_BOTH)
        return out[0], out[2], out[3]
    args = tuple(jnp.asarray(v, jnp.float32) for v in (3.0e-6, 0.004, 2.0e-6, 3.0e3))
    check_gradients(f, args, rtol=5e-2)


# --- The surrogate derivative (default): ECHAM's value, the two-population slope

# Degenerate and ordinary layers: a trace with no crystals under a flux
# (12852 k46), a sub-clc_min cover (5249 k38, 10313 k21), a cloudy layer.
_CASES = [
    dict(resident_ice=1.0e-10, cover=0.0, icnc=0.0, flux=1.7e-5, flux_n=7.8e4),
    dict(resident_ice=1.0e-6, cover=3.7e-4, icnc=3.5e6, flux=5.7e-6, flux_n=3.4e5),
    dict(resident_ice=5.9e-8, cover=1.2e-3, icnc=1.66e5, flux=0.0, flux_n=0.0),
    dict(resident_ice=3.0e-6, cover=0.5, icnc=2.0e5, flux=2.0e-6, flux_n=3.0e3),
]
_ARGS = ("ice_mmr_gridmean", "cloud_fraction", "icnc_in_cloud", "ice_flux", "ice_flux_n")


def _fn(params, case, dtype):
    """``sedimentation_ice`` as a function of the state-like inputs of one layer."""
    base = _layer(**case, dtype=dtype)

    def f(*xs):
        x = {**base, **dict(zip(_ARGS, xs))}
        return sedimentation_ice(**x, dt=jnp.asarray(_DT, dtype), params=params)

    return f, tuple(base[k] for k in _ARGS)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("case", range(len(_CASES)))
def test_surrogate_derivative_keeps_echams_value(case, dtype):
    """With the selector on or off the outputs are ECHAM's, bit for bit, under jit."""
    with jax.enable_x64(dtype == jnp.float64):
        f_on, x = _fn(_SURROGATE, _CASES[case], dtype)
        f_off, _ = _fn(_ECHAM, _CASES[case], dtype)
        for a, b in zip(jax.jit(f_on)(*x), jax.jit(f_off)(*x)):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("case", range(len(_CASES)))
def test_surrogate_derivative_is_the_two_population_forms(case):
    """Forward and reverse derivatives are the both-switches form's; off, ECHAM's.

    Reverse is compared with the both-switches form's reverse, not with
    forward mode: with no incoming ice, ``falling_ice_fraction``'s forward and
    reverse derivatives differ in every form, ECHAM's included.
    """
    f_on, x = _fn(_SURROGATE, _CASES[case], jnp.float32)
    f_both, _ = _fn(dataclasses.replace(_BOTH, sediment_surrogate_derivative=False),
                    _CASES[case], jnp.float32)
    f_off, _ = _fn(_ECHAM, _CASES[case], jnp.float32)
    for i in range(len(x)):
        jon, jboth, joff = (jax.jacfwd(f, argnums=i)(*x) for f in (f_on, f_both, f_off))
        ron, rboth = (jax.jacrev(f, argnums=i)(*x) for f in (f_on, f_both))
        # same function differentiated; the custom rule's graph may round differently
        for a, b, r, rb in zip(jon, jboth, ron, rboth):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=0)
            np.testing.assert_allclose(np.asarray(r), np.asarray(rb), rtol=1e-5, atol=0)
            assert np.all(np.isfinite(np.asarray(a)))
    # off: the exact derivative of ECHAM's form, which differs in the degenerate layers
    if case in (0, 1):
        jon, joff = (jax.jacfwd(f, argnums=0)(*x) for f in (f_on, f_off))
        assert not np.array_equal(np.asarray(jon[0]), np.asarray(joff[0]))


def test_surrogate_derivative_bounds_the_degenerate_layer():
    """The trace-ice layer: ECHAM's d(held ice)/d(resident) < -100, the default's |.| <= 1."""
    slope = lambda p: float(jax.grad(  # noqa: E731
        lambda q: _held_ice(p, resident_ice=q))(jnp.asarray(1.0e-10, jnp.float32)))
    assert slope(_ECHAM) < -100.0
    assert abs(slope(_SURROGATE)) <= 1.0


def test_surrogate_derivative_with_one_forward_switch():
    """One forward switch on: that form's value, the two-population form's derivative."""
    one = dataclasses.replace(_OWN, sediment_surrogate_derivative=True)
    f_one, x = _fn(one, _CASES[1], jnp.float32)
    f_own, _ = _fn(_OWN, _CASES[1], jnp.float32)
    f_both, _ = _fn(_BOTH, _CASES[1], jnp.float32)
    for a, b in zip(f_one(*x), f_own(*x)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for a, b in zip(jax.jacfwd(f_one, argnums=1)(*x), jax.jacfwd(f_both, argnums=1)(*x)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=0)


def test_surrogate_derivative_gradients():
    """AD against central differences of the two-population form, through the default."""
    def f(q, cf, flux, flux_n):
        x = _layer(resident_ice=q, cover=cf, icnc=2.0e5, flux=flux, flux_n=flux_n)
        out = sedimentation_ice(**x, dt=jnp.asarray(_DT, jnp.float32),
                                params=dataclasses.replace(_BOTH, sediment_surrogate_derivative=False))
        return out[0], out[2], out[3]
    args = tuple(jnp.asarray(v, jnp.float32) for v in (3.0e-6, 0.004, 2.0e-6, 3.0e3))
    check_gradients(f, args, rtol=5e-2)
    g = jax.grad(lambda q: sum(jnp.sum(o) for o in sedimentation_ice(
        **_layer(resident_ice=q, cover=0.004, icnc=2.0e5, flux=2.0e-6, flux_n=3.0e3),
        dt=jnp.asarray(_DT, jnp.float32), params=_SURROGATE)))(jnp.asarray(3.0e-6, jnp.float32))
    assert np.isfinite(float(g))


_MELT_EXACT = dataclasses.replace(_DEFAULT, melt_surrogate_derivative=False)
_MELT_HELD = dataclasses.replace(_DEFAULT, melt_surrogate_derivative=True)
# Layers just above tmelt (energy-limited melt: the 1.2 mK excess of column
# 2803 k45 of the January state) and well above it (flux-limited melt).
_MELT_CASES = [dict(t=273.1512, snow=2.0e-5, ice=3.0e-6),
               dict(t=276.0, snow=2.0e-6, ice=1.0e-7)]


def _melt(params, case, dtype=jnp.float32):
    a = lambda v: jnp.asarray(v, dtype)  # noqa: E731
    lvdcp, lsdcp = a(2.5e6 / 1004.0), a(2.834e6 / 1004.0)

    def f(t, snow, ice):
        return melt_falling_flux(t, a(1700.0), lsdcp, lvdcp, a(1.0e-5), snow,
                                 ice, a(4.0e3), a(_DT), params)

    return f, (a(case["t"]), a(case["snow"]), a(case["ice"]))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("case", range(len(_MELT_CASES)))
def test_melt_surrogate_derivative_keeps_echams_value(case, dtype):
    """Melting with the limit held or not is ECHAM's, bit for bit, under jit."""
    with jax.enable_x64(dtype == jnp.float64):
        f_on, x = _melt(_MELT_HELD, _MELT_CASES[case], dtype)
        f_off, _ = _melt(_MELT_EXACT, _MELT_CASES[case], dtype)
        for a, b in zip(jax.jit(f_on)(*x), jax.jit(f_off)(*x)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_melt_surrogate_derivative_holds_the_energy_limit():
    """Energy-limited: exact d(melt)/dT is cp/Lf per kelvin, held it is zero."""
    f_on, x = _melt(_MELT_HELD, _MELT_CASES[0])
    f_off, _ = _melt(_MELT_EXACT, _MELT_CASES[0])
    d_off = jax.jacfwd(f_off, argnums=0)(*x)
    d_on = jax.jacfwd(f_on, argnums=0)(*x)
    lf = (2.834e6 - 2.5e6) / 1004.0
    # psmlt and pximlt (outputs 4, 5) both melt at the full energy limit.
    np.testing.assert_allclose(float(d_off[4]), 1.0 / lf, rtol=1e-4)
    np.testing.assert_allclose(float(d_off[5]), 1.0 / lf, rtol=1e-4)
    for d in d_on:
        assert float(d) == 0.0
    # Reverse mode agrees.
    g_on = jax.grad(lambda *a: f_on(*a)[5])(*x)
    assert float(g_on) == 0.0


def test_melt_surrogate_derivative_keeps_the_flux_slopes():
    """Flux-limited melt keeps its exact derivative in the falling fluxes."""
    for case in _MELT_CASES:
        f_on, x = _melt(_MELT_HELD, case)
        f_off, _ = _melt(_MELT_EXACT, case)
        j_on = jax.jacfwd(f_on, argnums=(1, 2))(*x)
        j_off = jax.jacfwd(f_off, argnums=(1, 2))(*x)
        for a, b in zip(jax.tree_util.tree_leaves(j_on),
                        jax.tree_util.tree_leaves(j_off)):
            assert bool(jnp.isfinite(a))
            np.testing.assert_allclose(float(a), float(b), rtol=1e-6)
    # Well above tmelt the melt is flux-limited and the temperature slope is
    # zero either way.
    f_off, x = _melt(_MELT_EXACT, _MELT_CASES[1])
    assert float(jax.jacfwd(f_off, argnums=0)(*x)[5]) == 0.0
