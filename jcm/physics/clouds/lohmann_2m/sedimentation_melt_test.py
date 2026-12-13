"""Tests of ``sedimentation_ice``'s fall speed for the ice falling in from above.

``CloudParams2M.sediment_inflow_at_own_speed`` selects which mean crystal mass
sets the speed at which the incoming ice flux relaxes in a layer: the ice
already in the layer (ECHAM's single speed) or the incoming flux's own.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jcm.constants as c
from jcm.physics.clouds.lohmann_2m.sedimentation_melt import sedimentation_ice
from jcm.physics.clouds.lohmann_2m_params import CloudParams2M
from jcm.testing import check_gradients

_ECHAM = CloudParams2M.default()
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
