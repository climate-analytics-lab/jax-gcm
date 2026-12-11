"""Derivatives of the JAM core stay finite over near-empty reservoirs.

Every function here forms an intensive quantity (kappa, a density, a radius, a
fraction, an albedo) from a reservoir that is legitimately zero or vanishingly
small in a climate run: a mode nothing has been emitted into, an elevated
column the injection Gaussian underflows over, a stratospheric layer with no
aerosol. The value is the plain floored or masked expression; the derivative is
the true one above a physical hold and zero below. Each test evaluates the
forward-mode and reverse-mode derivative in float32 under ``jax.jit`` at an
exact zero, subnormal, far-below-float32-square, hold and ordinary reservoir.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jcm  # noqa: F401  (one division derivative on every supported jax)
from jcm.testing import check_gradients

F32 = jnp.float32
# Reservoir levels: empty, subnormal-adjacent, the 1e-30..1e-19 zone where a
# bare quotient derivative overflows, the holds, ordinary.
LEVELS = jnp.asarray(
    [0.0, 1e-38, 1e-30, 1e-25, 1e-22, 1e-19, 1e-18, 1e-15, 1e-12, 1e-9, 1e-6, 0.3], F32)
# A cotangent big enough that a surviving 1/reservoir factor of a reservoir
# below ~1e-29 overflows float32, yet small enough that the held derivative
# (bounded by 1/hold, 1e18 at the smallest hold used) stays finite.
BIG = 1.0e10


def _finite(x):
    return bool(np.all(np.isfinite(np.asarray(x))))


def _all_finite(xs):
    return all(_finite(x) for x in xs)


def _derivatives(fn, *args, cotangent=BIG):
    """Evaluate jvp (ones tangent) and vjp (ones and large cotangent) of ``fn``, jitted."""
    @jax.jit
    def both(*a):
        y, jv = jax.jvp(fn, a, tuple(jnp.ones_like(x) for x in a))
        _, pull = jax.vjp(fn, *a)
        return (y, jv, pull(jnp.ones_like(y)), pull(jnp.full_like(y, cotangent)))

    return both(*args)


def _assert_finite_derivatives(fn, *args, cotangent=BIG):
    y, jv, g1, g2 = _derivatives(fn, *args, cotangent=cotangent)
    assert _finite(y), "value"
    assert _finite(jv), "jvp"
    assert _all_finite(g1), "vjp (ones)"
    assert _all_finite(g2), "vjp (large cotangent)"
    return y, jv, g1, g2


def _vjp_overflows(fn, *args, cotangent=BIG):
    """Return whether the plain expression's reverse derivative is not finite."""
    y, pull = jax.vjp(fn, *args)
    return not _all_finite(pull(jnp.full_like(y, cotangent)))


# ---------------------------------------------------------------------------
# microphysics/base.py: mode_kappa_and_mass
# ---------------------------------------------------------------------------

def test_mode_kappa_and_mass_value_matches_plain_expression_and_holds_derivative():
    from jcm.physics.aerosol.jam.microphysics.base import (
        _HOLD_VOL, ModalMicrophysicsTerm)
    tiny = 1.0e-40
    density, hygroscopicity = 1500.0, 0.6

    def new(m):
        kappa, _ = ModalMicrophysicsTerm.mode_kappa_and_mass(
            [[(m, density, hygroscopicity)]], tiny_vol=tiny)
        return kappa[0]

    def old(m):
        v = m / density
        return jnp.where(v > tiny, v * hygroscopicity / jnp.maximum(v, tiny), 0.0)

    np.testing.assert_array_equal(np.asarray(new(LEVELS)), np.asarray(old(LEVELS)))
    _, _, _, g2 = _assert_finite_derivatives(new, LEVELS)
    held = np.asarray(LEVELS) <= density * _HOLD_VOL
    np.testing.assert_array_equal(np.asarray(g2[0])[held], 0.0)
    assert _vjp_overflows(old, LEVELS), "negative control"


def test_mode_kappa_and_mass_ordinary_state_gradient_matches_difference():
    from jcm.physics.aerosol.jam.microphysics.base import ModalMicrophysicsTerm

    def f(m1, m2):
        kappa, _ = ModalMicrophysicsTerm.mode_kappa_and_mass(
            [[(m1, 1800.0, 0.5), (m2, 2200.0, 0.1)]])
        return kappa[0]

    check_gradients(f, (jnp.full((4,), 1e-9, F32), jnp.full((4,), 3e-9, F32)), rtol=2e-2)


def test_hold_near_empty_modes_keeps_value_and_zeroes_empty_cotangent():
    from jcm.physics.aerosol.jam.microphysics.base import (
        _HOLD_NUM, _HOLD_SIZE_VOL, ModalMicrophysicsTerm)
    # Volume and number straddle each size hold: an empty mode (zero, or below
    # ``_HOLD_SIZE_VOL``), a trace one just above it (1e-20 m^3/kg lies below
    # the kappa hold but is a real nucleation-mode population), an ordinary
    # one, and one with no particles.
    vol = jnp.asarray([0.0, 0.5 * _HOLD_SIZE_VOL, 1e-20, 1e-12, 1e-12], F32)
    num = jnp.asarray([1e8, 1e8, 1e8, 1e8, 0.5 * _HOLD_NUM], F32)
    x = jnp.asarray([2.0, 3.0, 4.0, 5.0, 6.0], F32)

    def f(x):
        return ModalMicrophysicsTerm.hold_near_empty_modes([x], [vol], [num])[0]

    np.testing.assert_array_equal(np.asarray(f(x)), np.asarray(x))
    g = jax.grad(lambda x: jnp.sum(f(x)))(x)
    np.testing.assert_array_equal(np.asarray(g), [0.0, 0.0, 1.0, 1.0, 0.0])


def test_nucleation_mode_radius_keeps_its_derivative_at_one_particle_per_cm3():
    """A 1.5 nm mode at 1 cm^-3 is a real population: its radius responds to V and N.

    V = 3.7e-20 m^3/kg and N = 1e6 kg^-1 (sigma 1.59) give a number-median
    radius of 1.5 nm, ``dr/dV = r / (3 V)`` (1.4e10) and ``dr/dN = -r / (3 N)``,
    far below the 2e15 bound the size hold keeps inside float32.
    """
    from jcm.physics.aerosol.jam.microphysics.base import (
        _HOLD_SIZE_VOL, ModalMicrophysicsTerm)
    sigma = 1.59
    shape = math.exp(-4.5 * math.log(sigma) ** 2)

    def radius(vol, num):
        return (3.0 * vol / (4.0 * math.pi * num) * shape) ** (1.0 / 3.0)

    def held_radius(vol, num):
        r = radius(vol, num)
        return ModalMicrophysicsTerm.hold_near_empty_modes([r], [vol], [num])[0]

    vol, num = F32(3.7e-20), F32(1.0e6)
    assert vol > _HOLD_SIZE_VOL
    r = float(held_radius(vol, num))
    np.testing.assert_allclose(r, 1.5e-9, rtol=0.05)
    d_vol, d_num = jax.jit(jax.grad(held_radius, (0, 1)))(vol, num)
    np.testing.assert_allclose(float(d_vol), r / (3.0 * float(vol)), rtol=1e-4)
    np.testing.assert_allclose(float(d_num), -r / (3.0 * float(num)), rtol=1e-4)
    assert np.isfinite(float(d_vol)) and float(d_vol) > 1e9
    tangent = jax.jvp(held_radius, (vol, num), (F32(1.0), F32(0.0)))[1]
    np.testing.assert_allclose(float(tangent), float(d_vol), rtol=1e-6)
    # An empty mode (volume at the size hold) is a constant.
    empty = jax.grad(held_radius, (0, 1))(F32(_HOLD_SIZE_VOL), num)
    assert float(empty[0]) == 0.0 and float(empty[1]) == 0.0


# ---------------------------------------------------------------------------
# microphysics/placeholder.py
# ---------------------------------------------------------------------------

def test_placeholder_equilibrium_state_derivatives_finite_over_empty_modes():
    from jcm.physics.aerosol.jam.microphysics.mam4_data import MAM4_SPEC
    from jcm.physics.aerosol.jam.microphysics.placeholder import (
        equilibrium_modal_state)
    from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name

    sat = jnp.full(LEVELS.shape, 0.7, F32)

    def fn(scale):
        masses = {mass_name(sp, m.short): 1e3 * scale * LEVELS * (1.0 + 0.1 * i)
                  for i, m in enumerate(MAM4_SPEC.modes) for sp in m.species}
        numbers = {number_name(m.short): 1e9 * scale * LEVELS for m in MAM4_SPEC.modes}
        st = equilibrium_modal_state(masses, numbers, MAM4_SPEC, sat)
        return jnp.stack([st.r_dry, st.r_wet, st.rho, st.kappa], axis=0)

    for scale in (F32(1.0), F32(1e-10), F32(0.0)):
        _assert_finite_derivatives(fn, scale)

    def old_kappa(m):
        v = m / 1500.0
        return jnp.where(v > 1e-40, v * 0.5 / jnp.maximum(v, 1e-40), 0.0)

    assert _vjp_overflows(old_kappa, LEVELS), "negative control"


# ---------------------------------------------------------------------------
# emissions/injection.py
# ---------------------------------------------------------------------------

def _elevated_column(base_height):
    dz = np.asarray([3000.0, 2000.0, 1200.0, 700.0, 300.0, 100.0])[:, None]
    z = base_height + np.asarray([6000.0, 3000.0, 1500.0, 600.0, 200.0, 50.0])[:, None]
    return jnp.asarray(z, F32), jnp.asarray(dz, F32)


@pytest.mark.parametrize("base_height", [0.0, 280.0, 400.0, 3000.0])
@pytest.mark.parametrize("injection_height", [0.0, 50.0, 1000.0])
@pytest.mark.parametrize("injection_thickness", [1.0, 30.0, 1500.0])
def test_injection_weights_finite_derivatives_over_elevated_terrain(
        base_height, injection_height, injection_thickness):
    from jcm.physics.aerosol.jam.emissions.injection import gaussian_injection_weights
    z, dz = _elevated_column(base_height)
    args = (z, dz, F32(injection_height), F32(injection_thickness))
    y, *_ = _assert_finite_derivatives(gaussian_injection_weights, *args)
    np.testing.assert_allclose(np.asarray(jnp.sum(y, axis=0)), 1.0, rtol=1e-5)


def test_injection_weights_match_plain_gaussian_where_it_is_representable():
    from jcm.physics.aerosol.jam.emissions.injection import gaussian_injection_weights
    z, dz = _elevated_column(0.0)
    h, s = F32(1000.0), F32(1500.0)
    got = gaussian_injection_weights(z, dz, h, s)
    zz = (z - h) / s
    g = jnp.exp(-0.5 * zz * zz) * dz
    want = g / jnp.sum(g, axis=0, keepdims=True)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=2e-6)


def test_injection_plain_expression_overflows_over_elevated_terrain():
    z, dz = _elevated_column(340.0)

    def old(h):
        zz = (z - h) / 30.0
        g = jnp.exp(-0.5 * zz * zz) * dz
        total = jnp.sum(g, axis=0, keepdims=True)
        safe = total > 0.0
        return jnp.where(safe, g / jnp.where(safe, total, 1.0), 0.0)

    # The Gaussian sums to ~2e-35 here: the quotient derivative overflows.
    assert _vjp_overflows(old, F32(0.0))


def test_injection_far_outside_column_keeps_nearest_layer_fallback():
    from jcm.physics.aerosol.jam.emissions.injection import gaussian_injection_weights
    z, dz = _elevated_column(0.0)
    w = gaussian_injection_weights(z, dz, F32(1.0e6), F32(1.0))
    np.testing.assert_array_equal(np.asarray(w[:, 0]), [1.0, 0, 0, 0, 0, 0])


def test_injection_ordinary_gradient_matches_difference():
    from jcm.physics.aerosol.jam.emissions.injection import gaussian_injection_weights
    z, dz = _elevated_column(0.0)
    check_gradients(
        lambda h, s: gaussian_injection_weights(z, dz, h, s),
        (F32(800.0), F32(900.0)), rtol=2e-2)


# ---------------------------------------------------------------------------
# optics/optics_term.py
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_optics_derivatives_finite_for_near_empty_aerosol():
    from jcm.physics.aerosol.jam.optics import optics_term_test as ot
    from jcm.physics.aerosol.jam.optics.optics_term import JamOpticsTerm
    state, diagnostics, band, *_ = ot._setup(nlev=3, ncols=2)
    term = JamOpticsTerm(optics_diagnostics=True)
    term.cache_band_config(band)

    def outputs(scale):
        tr = {k: v * scale for k, v in state.tracers.items()}
        aer = diagnostics["_jam_state"]
        d = {**diagnostics, "_jam_state": aer.copy(number=aer.number * scale)}
        _, out = term(state.copy(tracers=tr), d, None, None)
        a = out["aerosol"]
        diag = [out[k] for k in sorted(out) if k != "aerosol"
                and isinstance(out[k], jax.Array)
                and jnp.issubdtype(out[k].dtype, jnp.floating)]
        return jnp.concatenate([jnp.ravel(x) for x in (
            a.aod_sw_per_band, a.ssa_sw_per_band, a.asy_sw_per_band,
            a.aod_lw_per_band, a.ssa_lw_per_band, a.asy_lw_per_band, *diag)])

    # The reservoir scale is an argument, so one compiled program (the cost of
    # this test) serves every level.
    @jax.jit
    def both(scale):
        y, jv = jax.jvp(outputs, (scale,), (jnp.ones_like(scale),))
        _, pull = jax.vjp(outputs, scale)
        return y, jv, pull(jnp.ones_like(y)), pull(jnp.full_like(y, 1e10))

    for level in (0.0, 1e-30, 1e-25, 1e-22, 1e-19, 1e-12, 1.0):
        y, jv, g1, g2 = both(F32(level))
        assert _finite(y), ("value", level)
        assert _finite(jv), ("jvp", level)
        assert _all_finite(g1), ("vjp (ones)", level)
        assert _all_finite(g2), ("vjp (large cotangent)", level)


def test_optics_ssa_quotient_value_and_negative_control():
    from jcm.guarded_math import clamped_divide
    from jcm.physics.aerosol.jam.optics.optics_term import _HOLD_TAU, _TINY
    aod = LEVELS
    scat = 0.9 * LEVELS

    def new(aod, scat):
        return jnp.clip(clamped_divide(scat, aod, floor=_TINY, hold=_HOLD_TAU), 0.0, 1.0)

    def old(aod, scat):
        return jnp.clip(scat / jnp.maximum(aod, _TINY), 0.0, 1.0)

    np.testing.assert_array_equal(np.asarray(new(aod, scat)), np.asarray(old(aod, scat)))
    _assert_finite_derivatives(new, aod, scat)
    assert _vjp_overflows(old, aod, scat), "negative control"


def test_angstrom_exponent_value_and_finite_derivative():
    from jcm.physics.aerosol.jam.optics.optics_term import _TINY, _angstrom_exponent
    lam = math.log(550.0 / 865.0)
    od_a = LEVELS
    od_b = jnp.flip(LEVELS) * 0.7

    def new(a, b):
        return _angstrom_exponent(a, b, lam, 1.5)

    def old(a, b):
        both = (a > _TINY) & (b > _TINY)
        ratio = jnp.maximum(a, _TINY) / jnp.maximum(b, _TINY)
        return jnp.where(both, -jnp.log(ratio) / lam, 1.5)

    np.testing.assert_array_equal(np.asarray(new(od_a, od_b)), np.asarray(old(od_a, od_b)))
    _assert_finite_derivatives(new, od_a, od_b, cotangent=1e20)
    assert _vjp_overflows(old, od_a, od_b, cotangent=1e20), "negative control"
    check_gradients(new, (jnp.full((3,), 0.2, F32), jnp.full((3,), 0.1, F32)), rtol=2e-2)


# ---------------------------------------------------------------------------
# emissions/dust.py: number-conserving emitted diameter
# ---------------------------------------------------------------------------

def test_dust_effective_diameter_value_and_finite_derivative():
    from jcm.physics.aerosol.jam.emissions.dust import _effective_diameter
    window = (0.1, 1.0)
    mass = LEVELS * 1e-3
    number = LEVELS * 1e6

    def new(m, n):
        return _effective_diameter(m, n, window)

    def old(m, n):
        ok = n > 0.0
        ratio = jnp.where(ok, m, 1.0) / jnp.where(ok, n, 1.0)
        return jnp.where(ok, ratio ** (1.0 / 3.0) * 1.0e-2,
                         math.sqrt(window[0] * window[1]) * 1.0e-6)

    np.testing.assert_array_equal(np.asarray(new(mass, number)),
                                  np.asarray(old(mass, number)))
    _assert_finite_derivatives(new, mass, number, cotangent=1e20)
    assert _vjp_overflows(old, mass, number, cotangent=1e20), "negative control"


# ---------------------------------------------------------------------------
# chemistry/aqueous.py: droplet-held share of fresh cloud-borne sulfate
# ---------------------------------------------------------------------------

def test_aqueous_share_quotient_value_and_finite_derivative():
    from jcm.guarded_math import clamped_divide
    from jcm.physics.aerosol.jam.chemistry.aqueous import _CB_SO4_HOLD, _CB_SO4_MIN
    share = F32(0.4)

    def new(old_mass, fresh):
        total = old_mass + fresh
        mixed = clamped_divide(share * old_mass + fresh, total,
                               floor=_CB_SO4_MIN, hold=_CB_SO4_HOLD)
        return jnp.where(total > _CB_SO4_MIN, mixed, share)

    def old(old_mass, fresh):
        total = old_mass + fresh
        mixed = (share * old_mass + fresh) / jnp.maximum(total, _CB_SO4_MIN)
        return jnp.where(total > _CB_SO4_MIN, mixed, share)

    a, b = LEVELS * 1e-9, LEVELS * 2e-9
    np.testing.assert_array_equal(np.asarray(new(a, b)), np.asarray(old(a, b)))
    _assert_finite_derivatives(new, a, b, cotangent=1e22)
    assert _vjp_overflows(old, a, b, cotangent=1e22), "negative control"


# ---------------------------------------------------------------------------
# chemistry/gcr_ionisation.py: geomagnetic longitude on the dipole axis
# ---------------------------------------------------------------------------

def test_geo2mag_on_dipole_axis_has_finite_derivative(monkeypatch):
    from jcm.physics.aerosol.jam.chemistry import gcr_ionisation as gi
    # Geomagnetic frame = geographic frame: the pole is the dipole axis, where
    # the horizontal projection is exactly zero.
    monkeypatch.setattr(
        gi, "_dipole_axis_coefficients",
        lambda year, doy: (F32(0.0), F32(1.0), F32(0.0), F32(1.0)))

    def f(lat, lon):
        mag_lat, mag_lon = gi.geo2mag(lat, lon, 2000.0, 100.0)
        return mag_lat + mag_lon

    lat = jnp.asarray([90.0, 45.0], F32)
    lon = jnp.asarray([10.0, 10.0], F32)
    _assert_finite_derivatives(f, lat, lon)
