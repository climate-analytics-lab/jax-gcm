"""Derivatives of the prescribed-aerosol schemes stay finite over vanishing optical depth.

The MACv2-SP single-scattering albedo, asymmetry and Angstrom exponent are
ratios of optical-depth sums that vanish in the tail of every plume and under
orography. The value is the plain floored or masked expression; the
derivative is the true one above a physical hold and zero below. Each test
evaluates the forward- and reverse-mode derivative in float32 under
``jax.jit`` with a tangent and cotangent large enough that any surviving
1/reservoir factor overflows.
"""
import jax
import jax.numpy as jnp
import numpy as np

import jcm  # noqa: F401  (one division derivative on every supported jax)
from jcm.physics.aerosol.aerosol_types import AerosolData
from jcm.physics.aerosol.macv2_sp import get_simple_aerosol
from jcm.physics.aerosol.macv2_sp_params import AerosolParameters

F32 = jnp.float32
LEVELS = jnp.asarray(
    [0.0, 1e-38, 1e-30, 1e-25, 1e-22, 1e-19, 1e-16, 1e-12, 1e-9, 1e-6, 1e-3, 1e-2, 0.3, 1.0],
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


def test_macv2_sp_optical_properties_finite_in_the_plume_tails():
    n = 16
    lats = jnp.full((n,), 49.4, F32)
    lons = 20.6 + jnp.linspace(0.0, 150.0, n).astype(F32)
    nlev = 30
    z = jnp.linspace(15000.0, 250.0, nlev).astype(F32)
    height = jnp.broadcast_to(z[:, None], (nlev, n))
    dz = jnp.full((nlev, n), 500.0, F32)
    oro = jnp.concatenate([jnp.zeros((n - 2,), F32), jnp.asarray([4000.0, 12000.0], F32)])
    bands = jnp.asarray([400.0, 550.0, 700.0, 1500.0])
    base = AerosolParameters.default()

    class _Forcing:
        aerosol_year_weight = jnp.ones(base.aod_spmx.shape[0])
        aerosol_ann_cycle = jnp.ones((base.ftr_weight.shape[0], base.aod_spmx.shape[0]))

    def fields(lon, amplitude):
        params = base.replace(aod_spmx=base.aod_spmx * amplitude) if hasattr(base, "replace") \
            else type(base)(**{**{k: getattr(base, k) for k in base.__dataclass_fields__},
                               "aod_spmx": base.aod_spmx * amplitude})
        data = AerosolData.zeros((n,), nlev, n_bnd_sw=bands.shape[0], n_bnd_lw=1)
        out = get_simple_aerosol(height, dz, oro, lats, lon, data, params, _Forcing, bands)
        return jnp.concatenate([jnp.ravel(f) for f in (
            out.ssa_profile, out.asy_profile, out.ssa_sw_per_band, out.asy_sw_per_band,
            out.angstrom, out.aod_total)])

    _assert_finite_derivatives(fields, lons, F32(1.0))


def test_macv2_natural_completing_divisions_finite_for_vanishing_optics():
    from jcm.physics.aerosol import macv2_natural_test as helpers
    from jcm.physics.aerosol.macv2_natural import add_to_aerosol, natural_aerosol_optics
    n = LEVELS.shape[0]
    clim = helpers._climatology((n,), seed=5)
    optics = natural_aerosol_optics(
        clim, helpers._heights(8, horiz=(n,)), helpers._centres(helpers._RRTMGP_SW),
        helpers._centres(helpers._RRTMGP_LW))
    slot = AerosolData.zeros((n,), 8)

    def mixed(scale):
        scaled = {k: v * scale for k, v in optics.items()}
        out = add_to_aerosol(slot, scaled)
        return jnp.concatenate([jnp.ravel(f) for f in (
            out.aod_sw_per_band, out.ssa_sw_per_band, out.asy_sw_per_band,
            out.ssa_lw_per_band)])

    _assert_finite_derivatives(mixed, LEVELS)


def test_macv2_natural_layer_distribution_finite_when_the_column_barely_overlaps():
    from jcm.physics.aerosol import macv2_natural_test as helpers
    from jcm.physics.aerosol.macv2_natural import distribute_layer_fractions
    n = 12
    clim = helpers._climatology((n,), seed=3)
    # The model column's lowest interface rises to within metres of the
    # climatology's top, so almost no profile weight is left to normalise.
    surface = jnp.asarray(
        [0.0, 5000.0, 15000.0, 19000.0, 19990.0, 19999.0, 19999.99, 20000.0, 20010.0, 21000.0,
         25000.0, 30000.0], F32)

    def spread(offset):
        half = (jnp.linspace(1.0, 0.0, 7)[:, None] * (40000.0 - surface[None, :])
                + surface[None, :])
        return distribute_layer_fractions(
            clim["layer_fraction_coarse"], clim["layer_bottom"], clim["layer_top"],
            half + offset)

    _assert_finite_derivatives(spread, jnp.zeros((n,), F32))


# ---------------------------------------------------------------------------
# The held-derivative contract at each call site: with the denominator at or
# below ``_AOD_HOLD`` (and above the forward floor) the value is the plain
# quotient and the derivative, in both AD modes, is exactly zero; above the
# hold it is the quotient's own derivative.
# ---------------------------------------------------------------------------

def _macv2_sp_setup():
    n = 16
    lats = jnp.full((n,), 49.4, F32)
    lons = 20.6 + jnp.linspace(0.0, 150.0, n).astype(F32)
    nlev = 30
    z = jnp.linspace(15000.0, 250.0, nlev).astype(F32)
    height = jnp.broadcast_to(z[:, None], (nlev, n))
    dz = jnp.full((nlev, n), 500.0, F32)
    oro = jnp.zeros((n,), F32)
    bands = jnp.asarray([400.0, 550.0, 700.0, 1500.0])
    base = AerosolParameters.default()

    class _Forcing:
        aerosol_year_weight = jnp.ones(base.aod_spmx.shape[0])
        aerosol_ann_cycle = jnp.ones((base.ftr_weight.shape[0], base.aod_spmx.shape[0]))

    def run(ssa550, asy550, angstrom, amplitude):
        params = base.replace(
            aod_spmx=base.aod_spmx * amplitude, ssa550=ssa550, asy550=asy550,
            angstrom=angstrom)
        data = AerosolData.zeros((n,), nlev, n_bnd_sw=bands.shape[0], n_bnd_lw=1)
        return get_simple_aerosol(height, dz, oro, lats, lons, data, params,
                                  _Forcing, bands)

    return base, run


def test_macv2_sp_ratios_hold_their_derivative_below_the_optical_depth_hold():
    from jcm.physics.aerosol.macv2_sp import _AOD_HOLD
    base, run = _macv2_sp_setup()

    def ratios(ssa550, asy550, angstrom, amplitude):
        out = run(ssa550, asy550, angstrom, amplitude)
        return (out.ssa_profile, out.asy_profile, out.ssa_sw_per_band,
                out.asy_sw_per_band, out.angstrom)

    point = (base.ssa550, base.asy550, base.angstrom)
    ones = tuple(jnp.ones_like(x) for x in point)
    jvp = jax.jit(lambda a: jax.jvp(
        lambda *p: ratios(*p, a), point, ones))
    vjp = jax.jit(lambda a: jax.vjp(lambda *p: ratios(*p, a), *point))

    # Amplitude 1e-12 puts every plume cell's optical depth between the
    # forward floor 1e-15 and the hold 1e-8: the values are the plain
    # quotients, the derivatives with respect to the optics are zero.
    weak = F32(1e-12)
    values, tangent = jvp(weak)
    assert float(jnp.max(values[0] < 1.0)) == 1.0     # live, not the fill
    for leaf in tangent:
        np.testing.assert_array_equal(np.asarray(leaf), 0.0)
    values, pull = vjp(weak)
    for seed in (jnp.ones_like, lambda x: jnp.full_like(x, BIG)):
        for leaf in pull(tuple(seed(v) for v in values)):
            np.testing.assert_array_equal(np.asarray(leaf), 0.0)

    # At full amplitude the layer SSA is the optical-depth-weighted mean of
    # the plume SSAs, so its derivative with respect to all plume SSAs
    # together is one in a cell above the hold and zero in a tail cell at or
    # below it. The 550 nm band's optical depth is the cell's optical depth.
    values, tangent = jvp(F32(1.0))
    aod = np.asarray(run(*point, F32(1.0)).aod_sw_per_band[1])
    above, within = aod > _AOD_HOLD, (aod > 1e-15) & (aod <= _AOD_HOLD)
    assert above.any() and within.any()
    np.testing.assert_allclose(np.asarray(tangent[0])[above], 1.0, rtol=1e-5)
    np.testing.assert_array_equal(np.asarray(tangent[0])[within], 0.0)


def test_macv2_natural_completing_quotients_hold_their_derivative_at_weak_optics():
    from jcm.physics.aerosol import macv2_natural_test as helpers
    from jcm.physics.aerosol.macv2_natural import (
        _AOD_HOLD, add_to_aerosol, natural_aerosol_optics)
    n = 3
    clim = helpers._climatology((n,), seed=5)
    optics = natural_aerosol_optics(
        clim, helpers._heights(8, horiz=(n,)), helpers._centres(helpers._RRTMGP_SW),
        helpers._centres(helpers._RRTMGP_LW))
    slot = AerosolData.zeros((n,), 8)

    def ratios(scat_sw, forward_sw, absorption_lw, scale):
        o = {k: v * scale for k, v in optics.items()}
        o = {**o, "scat_sw": scat_sw * scale, "forward_sw": forward_sw * scale,
             "absorption_lw": absorption_lw * scale}
        out = add_to_aerosol(slot, o)
        return out.ssa_sw_per_band, out.asy_sw_per_band, out.ssa_lw_per_band

    point = (optics["scat_sw"], optics["forward_sw"], optics["absorption_lw"])
    ones = tuple(jnp.ones_like(x) for x in point)
    for scale, held in ((1e-12, True), (1.0, False)):
        sc = F32(scale)
        values, tangent = jax.jvp(lambda *p: ratios(*p, sc), point, ones)
        _, pull = jax.vjp(lambda *p: ratios(*p, sc), *point)
        cotangent = pull(tuple(jnp.ones_like(v) for v in values))
        if held:
            # The totals are 1e-12 of an ordinary optical depth: above the
            # forward floor, below the hold.
            assert float(jnp.max(optics["tau_sw"] * sc)) < _AOD_HOLD
            for leaf in (*tangent[:2], *cotangent[:2]):
                np.testing.assert_array_equal(np.asarray(leaf), 0.0)
        else:
            # ssa = scat / tau: d ssa / d scat = 1 / tau.
            tau = np.asarray(optics["tau_sw"])
            live = tau > _AOD_HOLD
            assert live.any()
            np.testing.assert_allclose(
                np.asarray(tangent[0])[live], 1.0 / tau[live], rtol=1e-4)


def test_layer_fractions_hold_their_derivative_where_the_column_barely_overlaps():
    from jcm.physics.aerosol.macv2_natural import (
        _PROFILE_HOLD, distribute_layer_fractions)
    bottom, top = jnp.asarray([0.0], F32), jnp.asarray([1.0e6], F32)
    fraction = jnp.ones((1,), F32)

    def spread(mid, interfaces):
        half = jnp.stack([interfaces[0], mid, interfaces[1]])
        return distribute_layer_fractions(fraction, bottom, top, half)

    # Two model layers split the climatology layer at ``mid``; the overlaps
    # are ``upper - mid`` and ``mid`` metres of a million-metre layer.
    for upper, mid, held in ((2e-3, 1e-3, True), (2e3, 1e3, False)):
        interfaces = jnp.asarray([upper, -1000.0], F32)
        m = F32(mid)
        total = upper / 1.0e6
        assert (total <= _PROFILE_HOLD) == held
        value, tangent = jax.jvp(lambda x: spread(x, interfaces), (m,), (F32(1.0),))
        np.testing.assert_allclose(np.asarray(value), [0.5, 0.5], rtol=1e-6)
        _, pull = jax.vjp(lambda x: spread(x, interfaces), m)
        cotangent = pull(jnp.asarray([1.0, 0.0], F32))[0]
        if held:
            np.testing.assert_array_equal(np.asarray(tangent), 0.0)
            assert float(cotangent) == 0.0
        else:
            # out_1 = (upper - mid) / upper: d out_1 / d mid = -1 / upper.
            np.testing.assert_allclose(np.asarray(tangent), [-1.0 / upper, 1.0 / upper],
                                       rtol=1e-5)
            np.testing.assert_allclose(float(cotangent), -1.0 / upper, rtol=1e-5)
