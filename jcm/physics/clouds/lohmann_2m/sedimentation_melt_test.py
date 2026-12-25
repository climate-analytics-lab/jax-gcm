"""Tests of ``sedimentation_ice``'s fall speed for the ice falling in from above.

``CloudParams2M.sediment_inflow_at_own_speed`` selects which mean crystal mass
sets the speed at which the incoming ice flux relaxes in a layer: the ice
already in the layer (ECHAM's single speed) or the incoming flux's own.
``CloudParams2M.sediment_inflow_speed_held`` keeps ECHAM's value and holds
that speed in the derivative where the layer has no crystals of its own.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jcm.constants as c
from jcm import sensitivity
from jcm.physics.clouds.lohmann_2m.scheme import cloud_microphysics_2m
from jcm.physics.clouds.lohmann_2m.sedimentation_melt import (
    _ice_fall_speed,
    sedimentation_ice,
)
from jcm.physics.clouds.lohmann_2m_params import CloudParams2M
from jcm.testing import check_gradients

_ECHAM = CloudParams2M.default()
# ECHAM's form with its exact derivative: the forward-switch tests below
# measure the slope of the forward model itself.
_EXACT = dataclasses.replace(_ECHAM, sediment_inflow_speed_held=False)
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
    assert slope(_EXACT) < -100.0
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
    assert abs(slope(_OWN)) < 0.1 * abs(slope(_EXACT))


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


# --- sediment_inflow_speed_held: ECHAM's value, the inflow speed held in the
# derivative where the layer's ice is a trace beside the ice entering it -----

# Incoming ice per step, as a mixing ratio, for a flux into _layer's 2500 Pa.
_PER_STEP = _DT * c.grav / 2500.0

# (name, layer), held: a trace layer without crystals (n10-sst event 31, k39
# of the 2010-01-01 trajectory: 3.7e-9 kg/kg under 5.4e-5 kg/kg per step of
# incoming ice) and a trace layer with crystals (census column 7089, k46 of the
# January state: 2.5e-9 kg/kg, 292 crystals per m3, under 5.8e-6 kg/kg per
# step). Exact: a cover sliver (resident share 6 %), a layer without crystals
# whose ice is 17 % of the total, a layer with crystals of its own, and a
# layer with no incoming ice.
_HELD = [
    ("trace_no_crystals", dict(resident_ice=3.7e-9, cover=0.133, icnc=1.0e-12,
                               flux=5.4e-5 / _PER_STEP, flux_n=7.6e3)),
    ("trace_with_crystals", dict(resident_ice=2.53e-9, cover=1.0, icnc=292.0,
                                 flux=5.76e-6 / _PER_STEP, flux_n=7.25)),
]
_EXACT_LAYERS = [
    ("sliver", dict(resident_ice=1.0e-6, cover=3.7e-4, icnc=3.5e6,
                    flux=5.7e-6, flux_n=3.4e5)),
    ("no_crystals_large_share", dict(resident_ice=3.23e-7, cover=0.554, icnc=1.0e-12,
                                     flux=1.59e-6 / _PER_STEP, flux_n=82.2)),
    ("own_crystals", dict(resident_ice=2.6e-5, cover=1.0, icnc=3.6e4,
                          flux=2.0e-6, flux_n=1.3e4)),
    ("no_inflow", dict(resident_ice=5.9e-8, cover=1.2e-3, icnc=1.66e5,
                       flux=0.0, flux_n=0.0)),
]
_LAYERS = _HELD + _EXACT_LAYERS
_ARGS = ("resident_ice", "cover", "flux", "flux_n", "icnc")


def test_inflow_speed_held_layer_shares():
    """The held layers sit below the 1 % resident share, the exact ones above it."""
    share = lambda kw: kw["resident_ice"] / (kw["resident_ice"] + kw["flux"] * _PER_STEP)  # noqa: E731
    assert all(share(kw) < _ECHAM.sediment_inflow_hold_share for _, kw in _HELD)
    assert all(share(kw) > _ECHAM.sediment_inflow_hold_share for _, kw in _EXACT_LAYERS)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("name,kw", _LAYERS, ids=[n for n, _ in _LAYERS])
def test_inflow_speed_held_keeps_echams_value_bitwise(dtype, name, kw):
    """Every output is ECHAM's, bit for bit, under jit."""
    with jax.enable_x64(dtype == jnp.float64):
        x = _layer(**kw, dtype=dtype)
        dt = jnp.asarray(_DT, dtype)
        held = jax.jit(lambda x_: sedimentation_ice(**x_, dt=dt, params=_ECHAM))(x)
        exact = jax.jit(lambda x_: sedimentation_ice(**x_, dt=dt, params=_EXACT))(x)
        for h, e in zip(held, exact):
            assert h.dtype == dtype
            assert np.asarray(h).tobytes() == np.asarray(e).tobytes()


def _relaxed(params, q, cf, flux, flux_n, icnc):
    x = _layer(resident_ice=q, cover=cf, icnc=icnc, flux=flux, flux_n=flux_n,
               dtype=jnp.float64)
    out = sedimentation_ice(**x, dt=jnp.asarray(_DT, jnp.float64), params=params)
    return out[0], out[1], out[2], out[3]


@jax.enable_x64(True)
@pytest.mark.parametrize("name,kw", _HELD, ids=[n for n, _ in _HELD])
def test_inflow_speed_held_derivative_of_a_trace(name, kw):
    """Where the layer's ice is a trace the inflow's hold-up does not follow it.

    The derivative is that of ECHAM's relaxation with the speed of the
    incoming ice held at its value: with respect to the resident ice it is the
    resident ice's own decay, d/dq [q*exp(-a(v(q)))]; with respect to the
    incoming flux it is ECHAM's exact (1 - exp(-a))/(rho*v). ECHAM's exact
    slope with respect to the resident ice is -beta*holdup/q, below -100 here.
    """
    args = tuple(jnp.asarray(kw[k], jnp.float64) for k in _ARGS)
    jh = jax.jacfwd(lambda *a: _relaxed(_ECHAM, *a), argnums=(0, 2))(*args)
    je = jax.jacfwd(lambda *a: _relaxed(_EXACT, *a), argnums=(0, 2))(*args)
    rho, dp = 1.37, 2500.0

    def resident_decay(q):
        number = max(kw["icnc"] * kw["cover"], float(_ECHAM.icemin))
        v = _ice_fall_speed(jnp.maximum(rho * q / number, _ECHAM.mi), 1.0, _ECHAM)
        return q * jnp.exp(-_DT * c.grav * v * rho / dp)

    np.testing.assert_allclose(float(jh[0][0]), float(jax.grad(resident_decay)(args[0])),
                               rtol=1e-12)
    assert abs(float(jh[0][0])) <= 1.0
    assert float(je[0][0]) < -100.0
    # the incoming flux keeps ECHAM's exact derivative, mass and number
    np.testing.assert_allclose(float(jh[0][1]), float(je[0][1]), rtol=1e-12)
    np.testing.assert_allclose(float(jh[2][1]), float(je[2][1]), rtol=1e-12)
    for leaf in jax.tree_util.tree_leaves((jh, je)):
        assert np.isfinite(np.asarray(leaf)).all()


@jax.enable_x64(True)
@pytest.mark.parametrize("name,kw", _EXACT_LAYERS, ids=[n for n, _ in _EXACT_LAYERS])
def test_inflow_speed_held_is_exact_above_the_share(name, kw):
    """Where the layer's ice is not a trace the derivative is ECHAM's exact one."""
    args = tuple(jnp.asarray(kw[k], jnp.float64) for k in _ARGS)
    jh = jax.jacfwd(lambda *a: _relaxed(_ECHAM, *a), argnums=(0, 1, 2, 3, 4))(*args)
    je = jax.jacfwd(lambda *a: _relaxed(_EXACT, *a), argnums=(0, 1, 2, 3, 4))(*args)
    for h, e in zip(jax.tree_util.tree_leaves(jh), jax.tree_util.tree_leaves(je)):
        assert np.asarray(h).tobytes() == np.asarray(e).tobytes()


@jax.enable_x64(True)
def test_inflow_speed_held_forward_and_reverse_agree():
    """Forward and reverse mode of the held derivative agree, and both are finite."""
    _, kw = _HELD[0]
    args = tuple(jnp.asarray(kw[k], jnp.float64) for k in _ARGS)
    f = lambda *a: jnp.stack(_relaxed(_ECHAM, *a)[::2])  # noqa: E731
    jf = jax.jacfwd(f, argnums=(0, 1, 2))(*args)
    jr = jax.jacrev(f, argnums=(0, 1, 2))(*args)
    for a, b in zip(jf, jr):
        assert np.isfinite(np.asarray(a)).all()
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-10, atol=1e-30)


def test_inflow_speed_held_default_and_static():
    """The switch defaults on, and it and its share are static aux data, not leaves."""
    assert CloudParams2M.default().sediment_inflow_speed_held is True
    assert CloudParams2M.default().sediment_inflow_hold_share == 0.01
    other = dataclasses.replace(_ECHAM, sediment_inflow_hold_share=0.5)
    leaves = jax.tree_util.tree_leaves(_ECHAM)
    for p in (_EXACT, other):
        assert jax.tree_util.tree_structure(p) != jax.tree_util.tree_structure(_ECHAM)
        assert len(jax.tree_util.tree_leaves(p)) == len(leaves)
    assert all(not isinstance(v, bool) for v in leaves)


def _column(dtype):
    """Three levels: an ice cloud over a clear layer with a trace of ice and no crystals, over clear air."""
    a = lambda *v: jnp.asarray(v, dtype)  # noqa: E731
    return dict(
        temperature_m1=a(253.0, 255.6, 258.1), specific_humidity_m1=a(9.5e-4, 1.18e-3, 1.14e-3),
        pressure=a(6.77e4, 7.19e4, 7.61e4), qc_m1=a(0.0, 0.0, 0.0), qi_m1=a(3.1e-5, 3.7e-9, 0.0),
        qnc_m1=a(0.0, 0.0, 0.0), qni_m1=a(8.1e3, 0.0, 0.0), cloud_fraction=a(1.0, 0.133, 0.0),
        air_density=a(0.93, 0.98, 1.03), layer_thickness=a(463.0, 437.0, 409.0),
        tke=a(1e-10, 1e-10, 1e-10), activated_cdnc=a(6.8e3, 2.5e3, 0.0),
        ice_nuclei=a(0.0, 0.0, 0.0), ice_nuclei_deposition=a(0.0, 0.0, 0.0))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_inflow_speed_held_column_tendencies_bitwise(dtype):
    """The whole 2M column gives ECHAM's tendencies and fluxes bit for bit."""
    with jax.enable_x64(dtype == jnp.float64):
        col = _column(dtype)
        dt = jnp.asarray(_DT, dtype)
        run = lambda p: jax.jit(  # noqa: E731
            lambda c_: cloud_microphysics_2m(**c_, dt=dt, params=p))(col)
        held, exact = run(_ECHAM), run(_EXACT)
        for h, e in zip(jax.tree_util.tree_leaves(held), jax.tree_util.tree_leaves(exact)):
            assert np.asarray(h).tobytes() == np.asarray(e).tobytes()
        # the trace layer sheds the held-up ice into the clear layer below
        assert float(held[0].dqidt[1]) != 0.0


def test_column_eigenvalues_identify_trace_ice_feedback():
    """Measure the temperature and ice feedback across all three levels (#1284)."""
    inputs = {k: v[None, :] for k, v in _column(jnp.float32).items()}
    state = {k: inputs.pop(k) for k in ("temperature_m1", "qi_m1")}
    dt = jnp.float32(_DT)

    def spectrum(params):
        def step(s, fixed):
            t = cloud_microphysics_2m(**s, **fixed, dt=dt, params=params)[0]
            return dict(temperature_m1=s["temperature_m1"] + dt * t.dtedt,
                        qi_m1=s["qi_m1"] + dt * t.dqidt)

        return sensitivity.column_eigenvalues(step, state, inputs)

    exact = spectrum(_EXACT)
    assert exact.shape == (1, 6)
    assert exact.real.min() < -100.
    assert abs(spectrum(_ECHAM)).max() < 1.


def test_inflow_speed_held_column_derivative():
    """Through the column, the trace layer's ice no longer sets the release of the inflow."""
    col = _column(jnp.float32)
    dt = jnp.asarray(_DT, jnp.float32)

    def dT(p):
        def f(qi1):
            c_ = dict(col, qi_m1=col["qi_m1"].at[1].set(qi1))
            return cloud_microphysics_2m(**c_, dt=dt, params=p)[0].dtedt * _DT
        return jax.jacfwd(f)(col["qi_m1"][1])

    held, exact = np.asarray(dT(_ECHAM)), np.asarray(dT(_EXACT))
    assert np.isfinite(held).all() and np.isfinite(exact).all()
    # dT/dqi in K per kg/kg: ECHAM's exact slope is ~1e6 (the released ice
    # sublimates below); held, it is of the order of the latent heat ratio
    assert np.abs(exact).max() > 1.0e5
    assert np.abs(held).max() < 1.0e4
