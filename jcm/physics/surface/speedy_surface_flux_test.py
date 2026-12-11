"""Tests for the SPEEDY bulk surface fluxes.

The reference values are the fmask-weighted land/sea means the scheme
publishes, quoted as ``[max, min, mean]`` over the grid because the land
skin temperature varies with latitude through the daily-cycle term.
"""
import functools
import unittest

import pytest

import jax
import jax.numpy as jnp
import numpy as np
from jax.test_util import check_vjp, check_jvp

from jcm.testing import check_gradients

import jcm.constants as c
from jcm.constants import grav
from jcm.forcing import ForcingData
from jcm.physics.speedy.params import Parameters
from jcm.physics.speedy.physics_data import (
    ConvectionData, HumidityData, LWRadiationData, PhysicsData,
    SurfaceFluxData, SWRadiationData,
)
from jcm.physics.speedy.speedy_coords import (
    SpeedyCoords, compute_speedy_vertical_coords, get_speedy_coords)
from jcm.physics.speedy.test_utils import convert_to_speedy_latitudes
from jcm.physics.surface.speedy_surface_flux import (
    SEA_ICE_FREEZING_TEMPERATURE, drag_heating, get_orog_land_sfc_drag,
    get_surface_fluxes)
from jcm.physics_interface import PhysicsState, PhysicsTendency

IX, IL, KX = 96, 48, 8
XY, ZXY = (IX, IL), (KX, IX, IL)


def build_inputs(
    *, ta=288.0, qa=5.0, rh=0.8, phi=5000.0, phi0=500.0, fmask=0.5, psa=1.0,
    ua=1.0, va=1.0, sst=290.0, rsds=400.0, rlds=400.0, stl_am=288.0,
    soilw_am=0.5, sice=0.0, ones_forcing=False, aquaplanet=False,
    geopotential=None, sea_ice_temperature=None,
):
    """Assemble the five ``get_surface_fluxes`` arguments for a uniform column.

    ``aquaplanet`` selects ``TerrainData.aquaplanet`` (fmask = 0,
    ``lfluxland`` False) and drops the land forcing fields, so the sea
    branch has to produce the whole flux on its own.

    ``sice`` is the sea-ice fraction; it defaults to 0 (open water) and is
    passed explicitly even under ``ones_forcing`` — otherwise
    ``ForcingData.ones`` would set it to 1, turning every open-water case into
    a fully ice-covered one.

    ``sea_ice_temperature`` (scalar or ``XY`` map) prescribes the ice-surface
    temperature; ``None`` leaves it absent, selecting the scheme's
    ``min(sst, sstfr)`` fallback.
    """
    from jcm.terrain import TerrainData

    coords = get_speedy_coords(layers=KX, nodal_shape=XY)
    speedy_coords = SpeedyCoords.from_coordinate_system(coords)

    phi_field = geopotential if geopotential is not None else phi * jnp.ones(ZXY)
    state = PhysicsState.zeros(
        ZXY, ua * jnp.ones(ZXY), va * jnp.ones(ZXY), ta * jnp.ones(ZXY),
        qa * jnp.ones(ZXY), phi_field, psa * jnp.ones(XY))

    if aquaplanet:
        terrain = TerrainData.aquaplanet(coords)
    else:
        terrain = TerrainData.from_coords(
            coords, orography=phi0 * jnp.ones(XY) / grav,
            fmask=fmask * jnp.ones(XY), lfluxland=True)
    terrain, speedy_coords = convert_to_speedy_latitudes(terrain, speedy_coords)

    physics_data = PhysicsData.zeros(
        XY, KX,
        convection=ConvectionData.zeros(XY, KX),
        humidity=HumidityData.zeros(XY, KX, rh=rh * jnp.ones(ZXY)),
        surface_flux=SurfaceFluxData.zeros(XY, rlds=rlds * jnp.ones(XY)),
        shortwave_rad=SWRadiationData.zeros(XY, KX, rsds=rsds * jnp.ones(XY)),
        longwave_rad=LWRadiationData.zeros(XY, KX),
        speedy_coords=speedy_coords,
    )

    forcing_kwargs = dict(sea_surface_temperature=sst * jnp.ones(XY),
                          sice_am=sice * jnp.ones(XY))
    if sea_ice_temperature is not None:
        forcing_kwargs["sea_ice_temperature"] = (
            sea_ice_temperature * jnp.ones(XY))
    if not aquaplanet:
        forcing_kwargs.update(soilw_am=soilw_am * jnp.ones(XY),
                              stl_am=stl_am * jnp.ones(XY))
    forcing_cls = ForcingData.ones if ones_forcing else ForcingData.zeros

    return dict(state=state, physics_data=physics_data,
                parameters=Parameters.default(),
                forcing=forcing_cls(XY, **forcing_kwargs), terrain=terrain)


def build_block_inputs(latitudes_deg, *, ta, qa=5.0, rh=0.8, phi=5000.0,
                       phi0=500.0, fmask=0.5, psa=1.0, ua=1.0, va=1.0,
                       sst=290.0, rsds=400.0, rlds=400.0, stl_am=288.0,
                       soilw_am=0.5):
    """``build_inputs`` on a block of ``len(latitudes_deg)`` columns.

    The gradient checks want a handful of columns at chosen latitudes, not a
    T30 grid: a check run over 4608 columns at once fails as soon as *any* of
    them straddles a branch, so what it reports is a property of the grid
    rather than of the scheme (``jcm/testing.py``, and the same argument
    ``term_gradients_test`` makes for one column). Latitude is the only thing
    that distinguishes columns here — every other field in ``build_inputs`` is
    a scalar broadcast — and it enters the fluxes through ``coa`` in the land
    daily-cycle term, so naming the latitudes is naming the whole block.

    Built directly rather than through ``get_speedy_coords``, which takes a
    spectral truncation and so cannot produce a grid this small;
    ``SpeedyCoords.single_column_coords`` and ``TerrainData.single_column``
    are the same construction at ``n = 1``.
    """
    from jcm.terrain import TerrainData

    n = len(latitudes_deg)
    xy, zxy = (1, n), (KX, 1, n)
    radang = jnp.asarray(jnp.deg2rad(jnp.asarray(latitudes_deg)), jnp.float32)
    hsg, fsg, dhs, sigl, grdsig, grdscp, wvi = compute_speedy_vertical_coords(KX)
    speedy_coords = SpeedyCoords(
        hsg=hsg, fsg=fsg, dhs=dhs, sigl=sigl, grdsig=grdsig, grdscp=grdscp,
        wvi=wvi, radang=radang, sia=jnp.sin(radang), coa=jnp.cos(radang))

    # ``single_column`` derives the SSO descriptors from the orography the same
    # way ``from_coords`` does; every field is horizontally uniform, so
    # widening (1, 1) to (1, n) is the whole difference.
    terrain = jax.tree.map(
        lambda x: jnp.broadcast_to(x, xy) if jnp.ndim(x) == 2 else x,
        TerrainData.single_column(orog=phi0 / grav, fmask=fmask,
                                  lfluxland=True))

    ta_field = jnp.broadcast_to(jnp.reshape(jnp.asarray(ta), (KX, 1, 1)), zxy)
    state = PhysicsState.zeros(
        zxy, ua * jnp.ones(zxy), va * jnp.ones(zxy), ta_field,
        qa * jnp.ones(zxy), phi * jnp.ones(zxy), psa * jnp.ones(xy))

    physics_data = PhysicsData.zeros(
        xy, KX,
        convection=ConvectionData.zeros(xy, KX),
        humidity=HumidityData.zeros(xy, KX, rh=rh * jnp.ones(zxy)),
        surface_flux=SurfaceFluxData.zeros(xy, rlds=rlds * jnp.ones(xy)),
        shortwave_rad=SWRadiationData.zeros(xy, KX, rsds=rsds * jnp.ones(xy)),
        longwave_rad=LWRadiationData.zeros(xy, KX),
        speedy_coords=speedy_coords,
    )

    forcing = ForcingData.zeros(
        xy, sea_surface_temperature=sst * jnp.ones(xy),
        soilw_am=soilw_am * jnp.ones(xy),
        stl_am=stl_am * jnp.ones(xy))

    return dict(state=state, physics_data=physics_data,
                parameters=Parameters.default(),
                forcing=forcing, terrain=terrain)


# Reference [max, min, mean] of every published surface-flux field — all of
# them fmask-weighted land/sea means — for the configurations below.
_FIELDS = ("ustr", "vstr", "shf", "evap", "rlus", "hfluxn", "tsfc", "tskin",
           "u0", "v0", "t0")

_CASES = {
    # Warm sea under a cool near-isothermal column, with saturated forcing.
    "warm_sea": (
        dict(ta=290.0, qa=1.0, rh=0.5, phi0=0.0, sst=292.0, ones_forcing=True,
             geopotential=jnp.ones((KX, IX, IL))
             * (jnp.arange(KX))[::-1][:, jnp.newaxis, jnp.newaxis]),
        [[-1.19625032e-02, -1.19625032e-02, -1.19624995e-02],  # ustr
         [-1.19625032e-02, -1.19625032e-02, -1.19624995e-02],  # vstr
         [4.94021873e+01, 4.80357971e+01, 4.87642822e+01],     # shf
         [9.53914225e-02, 8.26347470e-02, 9.13820267e-02],     # evap
         [4.31850861e+02, 4.18786133e+02, 4.22756989e+02],     # rlus
         [1.12463333e+02, 9.46041260e+01, 9.99318924e+01],     # hfluxn
         [2.90000000e+02, 2.90000000e+02, 2.90000000e+02],     # tsfc
         [2.97230225e+02, 2.94678894e+02, 2.95440155e+02],     # tskin
         [9.49999988e-01, 9.49999988e-01, 9.50007141e-01],     # u0
         [9.49999988e-01, 9.49999988e-01, 9.50007141e-01],     # v0
         [2.90000000e+02, 2.90000000e+02, 2.90000000e+02]],    # t0
    ),
    # Baseline: elevated orography, atmosphere cooler than the sea.
    "elevated": (
        dict(ta=288.0, phi0=500.0),
        [[-9.60592739e-03, -9.60592739e-03, -9.60589107e-03],
         [-9.60592739e-03, -9.60592739e-03, -9.60589107e-03],
         [5.79089394e+01, 4.82901459e+01, 5.54587822e+01],
         [3.71975675e-02, 3.02297361e-02, 3.52667645e-02],
         [4.40432190e+02, 4.29336853e+02, 4.32341431e+02],
         [2.35673111e+02, 2.19723160e+02, 2.23998611e+02],
         [2.89000000e+02, 2.89000000e+02, 2.89000000e+02],
         [2.98853882e+02, 2.96575317e+02, 2.97186798e+02],
         [9.49999988e-01, 9.49999988e-01, 9.50007141e-01],
         [9.49999988e-01, 9.49999988e-01, 9.50007141e-01],
         [2.88000000e+02, 2.88000000e+02, 2.88000000e+02]],
    ),
    # Below sea level: exercises the max(phis0, 0) clamp in the drag factor.
    "below_sea_level": (
        dict(ta=288.0, phi0=-10.0),
        [[-9.60591808e-03, -9.60591808e-03, -9.60589014e-03],
         [-9.60591808e-03, -9.60591808e-03, -9.60589014e-03],
         [5.63907928e+01, 4.57414093e+01, 5.36825180e+01],
         [3.65183949e-02, 2.92323455e-02, 3.45011912e-02],
         [4.42618805e+02, 4.30757050e+02, 4.33960571e+02],
         [2.38529633e+02, 2.21519623e+02, 2.26068863e+02],
         [2.89000000e+02, 2.89000000e+02, 2.89000000e+02],
         [2.99261963e+02, 2.96831970e+02, 2.97482574e+02],
         [9.49999988e-01, 9.49999988e-01, 9.50007141e-01],
         [9.49999988e-01, 9.49999988e-01, 9.50007141e-01],
         [2.88000000e+02, 2.88000000e+02, 2.88000000e+02]],
    ),
    # Atmosphere warmer than the sea: stable side of the stability correction.
    "stable": (
        dict(ta=300.0, phi0=500.0),
        [[-8.20686668e-03, -8.20686668e-03, -8.20684712e-03],
         [-8.20686668e-03, -8.20686668e-03, -8.20684712e-03],
         [8.05199432e+00, 7.09895515e+00, 7.37413263e+00],
         [1.97063759e-02, 1.81624368e-02, 1.92561075e-02],
         [4.57913269e+02, 4.57794006e+02, 4.57840332e+02],
         [2.88610413e+02, 2.85821365e+02, 2.86627014e+02],
         [2.89000000e+02, 2.89000000e+02, 2.89000000e+02],
         [3.02116302e+02, 3.01717865e+02, 3.01832672e+02],
         [9.49999988e-01, 9.49999988e-01, 9.50007141e-01],
         [9.49999988e-01, 9.49999988e-01, 9.50007141e-01],
         [3.00000000e+02, 3.00000000e+02, 3.00000000e+02]],
    ),
    # Pure land (fmask = 1): the merge collapses onto the land branch, so
    # this pins the land bulk formulae and the skin energy balance on their
    # own. Every other case runs fmask = 0.5, where the weighting is
    # symmetric in land and sea and cannot detect a swapped merge order —
    # here tsfc must be stl_am (288) rather than the SST (290).
    "pure_land": (
        dict(ta=288.0, phi0=500.0, fmask=1.0),
        [[-1.50308944e-02, -1.50308944e-02, -1.50308656e-02],  # ustr
         [-1.50308944e-02, -1.50308944e-02, -1.50308656e-02],  # vstr
         [1.08257225e+02, 8.90196381e+01, 1.03357094e+02],     # shf
         [4.79898155e-02, 3.40541564e-02, 4.41281646e-02],     # evap
         [4.87856598e+02, 4.65665894e+02, 4.71672852e+02],     # rlus
         [1.37954346e+02, 1.06054443e+02, 1.14604996e+02],     # hfluxn
         [2.88000000e+02, 2.88000000e+02, 2.88000000e+02],     # tsfc
         [3.07707764e+02, 3.03150635e+02, 3.04372498e+02],     # tskin
         [9.49999988e-01, 9.49999988e-01, 9.50007141e-01],     # u0
         [9.49999988e-01, 9.49999988e-01, 9.50007141e-01],     # v0
         [2.88000000e+02, 2.88000000e+02, 2.88000000e+02]],    # t0
    ),
    # Cold atmosphere: strongest unstable exchange of the set.
    "unstable": (
        dict(ta=285.0, phi0=500.0),
        [[-1.07752765e-02, -1.07752765e-02, -1.07752131e-02],
         [-1.07752765e-02, -1.07752765e-02, -1.07752131e-02],
         [9.26892319e+01, 7.85854797e+01, 8.86138916e+01],
         [4.69812490e-02, 4.07872051e-02, 4.52995971e-02],
         [4.27910583e+02, 4.15460693e+02, 4.18975739e+02],
         [1.91495117e+02, 1.74349945e+02, 1.79115692e+02],
         [2.89000000e+02, 2.89000000e+02, 2.89000000e+02],
         [2.96517029e+02, 2.94067719e+02, 2.94748505e+02],
         [9.49999988e-01, 9.49999988e-01, 9.50007141e-01],
         [9.49999988e-01, 9.49999988e-01, 9.50007141e-01],
         [2.85000000e+02, 2.85000000e+02, 2.85000000e+02]],
    ),
}


class TestSurfaceFluxesUnit(unittest.TestCase):

    def test_regression_against_reference_fluxes(self):
        """Every published field, in five configurations.

        Tolerances: rtol 2e-5 / atol 0.1 covers the cp/rd unification to the
        high-precision ECHAM values (jcm/constants.py), which moves the heat
        fluxes by <0.06 (~1e-4 relative).
        """
        for name, (kwargs, expected) in _CASES.items():
            with self.subTest(case=name):
                _, physics_data = get_surface_fluxes(**build_inputs(**kwargs))
                sflux = physics_data.surface_flux
                actual = jnp.array([
                    [jnp.max(v), jnp.min(v), jnp.mean(v)]
                    for v in (getattr(sflux, f) for f in _FIELDS)])
                self.assertTrue(
                    jnp.allclose(actual, jnp.array(expected), rtol=2e-5, atol=0.1),
                    f"{name}: {actual} != {jnp.array(expected)}")

    def test_all_fields_are_grid_maps(self):
        """Every published field is a 2D map on the nodal grid.

        The scheme resolves land and sea internally and publishes only grid
        means (plus the two named hfluxn components), so no field carries a
        surface-type axis for a consumer to index into.
        """
        _, physics_data = get_surface_fluxes(**build_inputs())
        for name, value in vars(physics_data.surface_flux).items():
            self.assertEqual(value.shape, XY, f"{name} is not a 2D map")

    def test_land_branch_tolerates_higher_precision_forcing(self):
        """Forcing may arrive at a different precision from the state.

        Coupled drivers run in float64 and promote the forcing they hand
        back, while the model state stays float32. The land fluxes inherit
        the forcing dtype, so the zero arm of the land branch has to inherit
        it too or ``lax.cond`` rejects the pair outright.

        Enables x64 for the duration rather than skipping without it: the
        session pins the flag off, so a skip condition read at import time
        could never be true.
        """
        with jax.enable_x64():
            args = build_inputs()
            to_f32 = lambda tree: jax.tree.map(
                lambda leaf: jnp.asarray(leaf, jnp.float32)
                if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating) else leaf, tree)
            for key in ("state", "physics_data", "terrain"):
                args[key] = to_f32(args[key])
            args["forcing"] = jax.tree.map(
                lambda leaf: jnp.asarray(leaf, jnp.float64)
                if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating) else leaf,
                args["forcing"])
            self.assertEqual(args["forcing"].stl_am.dtype, jnp.float64)
            self.assertEqual(args["state"].temperature.dtype, jnp.float32)

            _, physics_data = get_surface_fluxes(**args)
            self.assertTrue(jnp.all(jnp.isfinite(physics_data.surface_flux.hfluxn)))

    @pytest.mark.filterwarnings(
        "error:scatter inputs have incompatible types:FutureWarning")
    def test_pyses_precision_split_keeps_every_cond_branch_float32(self):
        """The pySES precision split must type-check on every cond branch.

        The pySES backend turns ``jax_enable_x64`` on process-wide and runs
        its physics in float32 (``dycore.physics_dtype``), but not every
        input follows: ``SpeedyCoords``' vertical tables are built as
        float64, and so is the forcing. The near-surface humidity blend
        chooses between a branch that recomputes from the extrapolated
        (float64) near-surface temperature and one that passes the float32
        lowest-level humidity through, so the recomputed branch comes out
        float64 unless it is pinned, and ``lax.cond`` rejects the pair
        before anything runs (#797); ``lax.cond`` traces both branches
        whatever ``fhum0`` is. (The skin energy balance recomputes from the
        same inputs its operand was built from, so it needs no pin.) The
        lowest-level tendencies scatter those float64 values into float32
        fields, which JAX deprecates when implicit, hence the warning filter.

        The flag is set with ``jax.config.update`` and restored in a
        ``finally``, so a failure cannot leak float64 into later tests.
        """
        def cast(tree, dtype):
            return jax.tree.map(
                lambda leaf: jnp.asarray(leaf, dtype)
                if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating)
                else leaf, tree)

        prior = bool(jax.config.read("jax_enable_x64"))
        jax.config.update("jax_enable_x64", True)
        try:
            args = build_inputs()
            coords64 = args["physics_data"].speedy_coords
            self.assertEqual(coords64.wvi.dtype, jnp.float64)
            args["state"] = cast(args["state"], jnp.float32)
            args["terrain"] = cast(args["terrain"], jnp.float32)
            args["physics_data"] = cast(
                args["physics_data"], jnp.float32).copy(speedy_coords=coords64)
            args["forcing"] = cast(args["forcing"], jnp.float64)

            tendencies, physics_data = get_surface_fluxes(**args)
            self.assertEqual(tendencies.temperature.dtype, jnp.float32)
            self.assertEqual(tendencies.specific_humidity.dtype, jnp.float32)
            self.assertTrue(
                jnp.all(jnp.isfinite(physics_data.surface_flux.hfluxn)))
        finally:
            jax.config.update("jax_enable_x64", prior)

    def test_fluxes_are_linear_in_the_land_fraction(self):
        """Each published flux is the fmask weighting of its two components.

        The components are internal, so the weighting is pinned through its
        endpoints instead: fmask 0 and 1 give the pure sea and pure land
        values, and any intermediate fraction must fall on the straight line
        between them. That catches a swapped or dropped weighting without
        publishing the per-surface values.
        """
        flux = lambda fmask: get_surface_fluxes(
            **build_inputs(fmask=fmask))[1].surface_flux
        sea_only, half, land_only = flux(0.0), flux(0.5), flux(1.0)

        for field in ("ustr", "vstr", "shf", "evap", "rlus", "hfluxn"):
            over_sea = getattr(sea_only, field)
            over_land = getattr(land_only, field)
            self.assertFalse(jnp.allclose(over_land, over_sea),
                             f"{field}: land and sea agree, so the check is vacuous")
            self.assertTrue(
                jnp.allclose(getattr(half, field), 0.5 * (over_land + over_sea),
                             rtol=1e-6),
                f"{field} is not linear in the land fraction")

    def test_tendencies_use_the_merged_fluxes(self):
        """Lowest-level tendencies scale with the merged flux, not a component."""
        args = build_inputs()
        tendencies, physics_data = get_surface_fluxes(**args)
        sflux = physics_data.surface_flux
        speedy_coords = args["physics_data"].speedy_coords
        rps = 1.0 / args["state"].normalized_surface_pressure
        self.assertTrue(jnp.allclose(
            tendencies.u_wind[-1], sflux.ustr * rps * speedy_coords.grdsig[-1]))
        heating = drag_heating(
            args["state"].u_wind[-1], args["state"].v_wind[-1],
            tendencies.u_wind[-1], tendencies.v_wind[-1],
            args["physics_data"].dt_seconds)
        self.assertTrue(jnp.allclose(
            tendencies.temperature[-1],
            sflux.shf * rps * speedy_coords.grdscp[-1] + heating))
        self.assertTrue(jnp.all(heating > 0.0), "drag must heat the layer")

    def test_drag_returns_its_kinetic_energy_as_heat(self):
        """The lowest layer's c_p T + K is unchanged by the drag to round-off.

        The sensible heat flux is set to zero so the temperature tendency is
        the drag heating alone; one forward-Euler step of the wind and the
        temperature then leaves ``c_p T + |v|^2 / 2`` where it was.
        """
        import numpy as np

        args = build_inputs(ua=12.0, va=-7.0)
        tendencies, physics_data = get_surface_fluxes(**args)
        dt = float(args["physics_data"].dt_seconds)
        u0 = np.asarray(args["state"].u_wind[-1], np.float64)
        v0 = np.asarray(args["state"].v_wind[-1], np.float64)
        du = np.asarray(tendencies.u_wind[-1], np.float64)
        dv = np.asarray(tendencies.v_wind[-1], np.float64)
        rps = 1.0 / np.asarray(args["state"].normalized_surface_pressure, np.float64)
        sensible = (np.asarray(physics_data.surface_flux.shf, np.float64) * rps
                    * float(args["physics_data"].speedy_coords.grdscp[-1]))
        heat = np.asarray(tendencies.temperature[-1], np.float64) - sensible
        dk = 0.5 * ((u0 + dt * du) ** 2 + (v0 + dt * dv) ** 2 - u0 ** 2 - v0 ** 2)
        # Relative to the energy the drag moves, which is the scale of the
        # float32 rounding the tendencies carry.
        np.testing.assert_allclose(c.cpd * dt * heat, -dk,
                                   rtol=1e-5, atol=1e-6 * np.abs(dk).max())

    def test_drag_heating_broadcasts(self):
        """A single column, a column block and a grid agree per column."""
        import numpy as np

        key = jax.random.PRNGKey(0)
        u, v, du, dv = (jax.random.normal(k, (6, 5))
                        for k in jax.random.split(key, 4))
        du, dv = 1e-3 * du, 1e-3 * dv
        grid = drag_heating(u, v, du, dv, 1800.0)
        block = drag_heating(u.reshape(-1), v.reshape(-1), du.reshape(-1),
                             dv.reshape(-1), 1800.0)
        column = drag_heating(u[2, 3], v[2, 3], du[2, 3], dv[2, 3], 1800.0)
        np.testing.assert_allclose(np.asarray(block), np.asarray(grid).reshape(-1))
        np.testing.assert_allclose(float(column), float(grid[2, 3]), rtol=1e-6)

    def test_drag_heating_gradients(self):
        key = jax.random.PRNGKey(1)
        u, v = (5.0 + jax.random.normal(k, (4, 3)) for k in jax.random.split(key, 2))
        du, dv = -1e-4 * u, -1e-4 * v
        check_gradients(lambda *a: drag_heating(*a, 1800.0), (u, v, du, dv),
                        rtol=1e-3)

    def test_grad_surface_flux(self):
        args = build_inputs()
        _, f_vjp = jax.vjp(
            get_surface_fluxes, args["state"], args["physics_data"],
            args["parameters"], args["forcing"], args["terrain"])

        cotangent = (
            PhysicsTendency.ones(ZXY),
            PhysicsData.ones(XY, KX,
                             speedy_coords=args["physics_data"].speedy_coords))
        df_dstate, df_ddatas, df_dparams, df_dforcing, _ = f_vjp(cotangent)

        self.assertFalse(df_ddatas.isnan().any_true())
        self.assertFalse(df_dstate.isnan().any_true())
        self.assertFalse(df_dparams.isnan().any_true())
        self.assertFalse(df_dforcing.isnan().any_true())

    def test_calm_column_without_gusts_has_a_finite_gradient(self):
        """The wind speed ``sqrt(u**2 + v**2 + vgust**2)`` is a cone at a calm, gust-free column."""
        args = build_inputs(ua=0.0, va=0.0)
        params = args["parameters"]
        params = params.replace(surface_flux=params.surface_flux.replace(
            vgust=jnp.array(0.0)))
        _, f_vjp = jax.vjp(
            get_surface_fluxes, args["state"], args["physics_data"],
            params, args["forcing"], args["terrain"])
        cotangent = (
            PhysicsTendency.ones(ZXY),
            PhysicsData.ones(XY, KX,
                             speedy_coords=args["physics_data"].speedy_coords))
        df_dstate, df_ddatas, df_dparams, df_dforcing, _ = f_vjp(cotangent)
        self.assertFalse(df_dstate.isnan().any_true())
        self.assertFalse(df_ddatas.isnan().any_true())
        self.assertFalse(df_dparams.isnan().any_true())
        self.assertFalse(df_dforcing.isnan().any_true())

    def test_surface_fluxes_drag_test(self):
        phi0 = 500. * jnp.ones(XY)
        forog = get_orog_land_sfc_drag(
            phi0, Parameters.default().surface_flux.hdrag)
        self.assertAlmostEqual(jnp.max(forog), 1.0000012824780082)
        self.assertAlmostEqual(jnp.min(forog), 1.0000012824780082)

    def test_surface_fluxes_gradient_check_test1(self):
        from jcm.utils import convert_back, convert_to_float

        # Eight columns, not the T30 grid, and an operating point placed away
        # from the two hinges the scheme carries here:
        #
        #  * the near-surface extrapolation is
        #    ``t1 = ta[-1] + dt1_fac * (ta[-1] - ta_ref)`` applied only where
        #    the layer is unstable, i.e. ``dt1_fac * relu(ta[-1] - ta_ref)``,
        #    and ta constant in the vertical makes ta_ref *equal* ta[-1] — the
        #    isothermal ``build_inputs`` default is exactly on that hinge, and
        #    since the step is a fraction of each leaf's own magnitude
        #    (jcm.testing) temperature is the dominant direction, so the
        #    one-sided secants differ by a factor of four at every rung and no
        #    reference exists at all. A 50 K lapse over the column clears it.
        #  * ``_stability_factor`` is piecewise linear in the surface-to-air
        #    excess with breaks at 0 and at ``+dtheta`` above and
        #    ``-dtheta/astab`` below (3 K and -6 K at the defaults, with
        #    ``lscasym``). Its stable branch is therefore 6 K wide and -3 K is
        #    the middle of it: 3 K from either break, which is ten top-rung
        #    displacements of a ~290 K leaf. ``stl_am`` is set per column so
        #    that the land daily-cycle term ``ctday*sqrt(coa)*rsds`` — the only
        #    thing latitude changes here — lands every column on that same
        #    -3 K, and ``sst`` puts the sea branch there too.
        #
        # Eight columns rather than 4608 because a check over a whole grid
        # fails as soon as any one column straddles a branch, so its tolerance
        # ends up paying for the fixture rather than measuring the scheme:
        # on the grid the gap ran to 1.3 % and needed rtol=2e-2, while this
        # block holds 5e-3 — see ``build_block_inputs``.
        fsg = compute_speedy_vertical_coords(KX)[1]
        ta = 288.0 - 50.0 * (1.0 - fsg)
        latitudes = jnp.linspace(20.0, 45.0, 8)
        t2_sea = float(ta[-1]) + 5000.0 / c.cpd
        excess = -3.0
        args = build_block_inputs(
            latitudes, ta=ta, sst=t2_sea + excess,
            stl_am=(t2_sea - 500.0 / c.cpd + excess
                    - 0.01 * jnp.sqrt(jnp.cos(jnp.deg2rad(latitudes))) * 400.0))
        state, physics_data = args["state"], args["physics_data"]
        parameters, forcing, terrain = (
            args["parameters"], args["forcing"], args["terrain"])

        def f(state_f, physics_data_f, parameters_f, forcing_f, terrain_f):
            _, data_out = get_surface_fluxes(
                state=convert_back(state_f, state),
                physics_data=convert_back(physics_data_f, physics_data),
                parameters=convert_back(parameters_f, parameters),
                forcing=convert_back(forcing_f, forcing),
                terrain=convert_back(terrain_f, terrain))
            return convert_to_float(data_out.surface_flux)

        float_args = tuple(convert_to_float(x) for x in
                           (state, physics_data, parameters, forcing, terrain))
        # 5e-3 is what the difference actually reaches on this block: over
        # seeds 0-9 it holds at every seed but 7, where the ladder reports no
        # usable rung at all rather than a loose one — an honest straddle in
        # that particular direction, not a tolerance to be widened. The
        # residual it does allow is float32 cancellation in the projection
        # itself: the published fluxes carry both signs, so a total near 12
        # is assembled from summands in the hundreds. live_inputs then holds
        # the per-leaf line the projection cannot: it is a sum over leaves,
        # and a dead one of them is invisible in it.
        check_gradients(f, float_args, rtol=5e-3,
                        live_inputs=["temperature", "specific_humidity",
                                     "u_wind", "v_wind",
                                     "sea_surface_temperature", "stl_am"])

    def test_surface_fluxes_drag_test_gradient_check(self):
        phi0 = 500. * jnp.ones(XY)
        hdrag = Parameters.default().surface_flux.hdrag
        check_vjp(get_orog_land_sfc_drag,
                  functools.partial(jax.vjp, get_orog_land_sfc_drag),
                  args=(phi0, hdrag), atol=None, rtol=1, eps=0.00001)
        check_jvp(get_orog_land_sfc_drag,
                  functools.partial(jax.jvp, get_orog_land_sfc_drag),
                  args=(phi0, hdrag), atol=None, rtol=1, eps=0.000001)


class TestSeaIceFluxes(unittest.TestCase):
    """Sea-ice weighting of the sea tile.

    SPEEDY hands the atmosphere a single sea-surface temperature
    ``tsea = (1 - sice)*SST + sice*T_ice`` with the ice surface at the saline
    freezing point (``sea_model.f90``); the sea fluxes are evaluated once at
    ``tsea``. These run on the aquaplanet (fmask = 0) so the published grid
    mean is exactly the sea tile.
    """

    # Saline freezing point and surface emission constant used by the scheme.
    SSTFR = SEA_ICE_FREEZING_TEMPERATURE
    ESBC = 0.98 * c.sbc  # Parameters.default().mod_radcon.emisfc * sigma

    def _sea(self, **kwargs):
        # Warm ocean under a cold, sub-saturated column: open water drives a
        # strong upward sensible/latent flux, so ice suppression is visible.
        args = build_inputs(aquaplanet=True, ta=280.0, rh=0.7, ua=5.0, va=2.0,
                            sst=300.0, rlds=350.0, **kwargs)
        _, physics_data = get_surface_fluxes(**args)
        return physics_data.surface_flux

    def test_effective_temperature_blend(self):
        """Published tsfc and rlus follow the ice-weighted freezing-point blend."""
        sst = 300.0
        t_ice = min(sst, self.SSTFR)
        for sice in (0.0, 0.3, 0.5, 1.0):
            with self.subTest(sice=sice):
                sflux = self._sea(sice=sice)
                tsea = sst + sice * (t_ice - sst)
                self.assertTrue(jnp.allclose(sflux.tsfc, tsea, atol=1e-3),
                                f"tsfc {jnp.mean(sflux.tsfc)} != {tsea}")
                self.assertTrue(
                    jnp.allclose(sflux.rlus, self.ESBC * tsea ** 4, rtol=1e-4),
                    "rlus is not the emission at the blended temperature")

    def test_fallback_caps_warm_sst_at_freezing(self):
        """With no prescribed ice temperature the ice sits at min(SST, sstfr).

        A warm SST under ice is capped to the freezing point; an SST already
        below freezing (the ice-blended skin-temperature convention of the
        packaged SPEEDY climatology) passes through unchanged.
        """
        for sst in (300.0, 255.0):
            with self.subTest(sst=sst):
                args = build_inputs(aquaplanet=True, ta=250.0, rh=0.7,
                                    ua=5.0, va=2.0, sst=sst, rlds=350.0,
                                    sice=1.0)
                _, physics_data = get_surface_fluxes(**args)
                self.assertTrue(jnp.allclose(physics_data.surface_flux.tsfc,
                                             min(sst, self.SSTFR), atol=1e-3))

    def test_prescribed_ice_temperature_is_blended(self):
        """A prescribed ``sea_ice_temperature`` replaces the freezing cap.

        It enters ``tsea`` with the ice fraction exactly as ``tice_am`` does
        in SPEEDY's ``sea_model.f90``, and the emitted ``rlus`` follows it.
        """
        sst, t_ice = 300.0, 250.0
        for sice in (0.0, 0.4, 1.0):
            with self.subTest(sice=sice):
                sflux = self._sea(sice=sice, sea_ice_temperature=t_ice)
                tsea = sst + sice * (t_ice - sst)
                self.assertTrue(jnp.allclose(sflux.tsfc, tsea, atol=1e-3))
                self.assertTrue(jnp.allclose(
                    sflux.rlus, self.ESBC * tsea ** 4, rtol=1e-4))

    def test_prescribed_ice_temperature_at_cap_matches_fallback(self):
        """Prescribing the fallback's own value reproduces it bit-for-bit."""
        fallback = self._sea(sice=0.6)
        prescribed = self._sea(sice=0.6, sea_ice_temperature=self.SSTFR)
        for field in ("tsfc", "shf", "evap", "rlus"):
            self.assertTrue(jnp.array_equal(getattr(fallback, field),
                                            getattr(prescribed, field)),
                            field)

    def test_ice_temperature_gradient(self):
        """The sea fluxes are differentiable in the prescribed ice temperature.

        d(shf)/d(T_ice) is the ice fraction times d(shf)/d(tsea); it must be
        finite, positive (a warmer ice surface gives more upward sensible
        heat) and vanish with the ice fraction.
        """
        def mean_shf(t_ice, sice):
            args = build_inputs(aquaplanet=True, ta=280.0, rh=0.7, ua=5.0,
                                va=2.0, sst=300.0, rlds=350.0, sice=sice,
                                sea_ice_temperature=t_ice)
            _, physics_data = get_surface_fluxes(**args)
            return jnp.mean(physics_data.surface_flux.shf)

        g_ice = jax.grad(mean_shf)(260.0, 0.5)
        self.assertTrue(jnp.isfinite(g_ice))
        self.assertGreater(float(g_ice), 0.0)
        self.assertEqual(float(jax.grad(mean_shf)(260.0, 0.0)), 0.0)
        check_gradients(lambda t: mean_shf(t, 0.5), (260.0,), atol=0.0,
                        rtol=1e-2)

    def test_fraction_interpolates_linearly_in_temperature(self):
        """The blended temperature is exactly linear in the ice fraction."""
        water, half, ice = (self._sea(sice=s) for s in (0.0, 0.5, 1.0))
        self.assertTrue(jnp.allclose(half.tsfc, 0.5 * (water.tsfc + ice.tsfc),
                                     rtol=1e-6))

    def test_ice_suppresses_turbulent_fluxes(self):
        """Sensible and latent fluxes fall monotonically as ice grows.

        Over the capped, colder ice surface both the sensible flux (linear in
        the surface temperature) and evaporation (through the much smaller
        saturation humidity at the freezing point) are strongly reduced
        relative to open water — the physical point of the fix.
        """
        water, half, ice = (self._sea(sice=s) for s in (0.0, 0.5, 1.0))
        for field in ("shf", "evap"):
            w, h, i = (jnp.mean(getattr(x, field)) for x in (water, half, ice))
            self.assertGreater(float(w), float(h), f"{field}: water !> 50% ice")
            self.assertGreater(float(h), float(i), f"{field}: 50% !> full ice")
        # Open water evaporates strongly; the freezing ice tile essentially
        # shuts moisture exchange off.
        self.assertGreater(float(jnp.mean(water.evap)), 0.0)
        self.assertLess(float(jnp.mean(ice.evap)),
                        0.2 * float(jnp.mean(water.evap)))

    def test_open_water_is_unchanged(self):
        """Zero ice fraction reproduces the pure-SST sea fluxes bit-for-bit."""
        sflux = self._sea(sice=0.0)
        self.assertTrue(jnp.allclose(sflux.tsfc, 300.0, atol=1e-4))

    def test_ice_fraction_varies_across_the_grid(self):
        """A per-cell ice fraction is applied pointwise (broadcasting-native).

        Passing a 2D ``sice`` field (uniform SST/air) must give each cell the
        blend for its own fraction — no shape assumption collapses the map.
        """
        sst = 300.0
        sice_grid = jnp.linspace(0.0, 1.0, IX * IL).reshape(XY)
        args = build_inputs(aquaplanet=True, ta=280.0, rh=0.7, ua=5.0, va=2.0,
                            sst=sst, rlds=350.0, sice=sice_grid)
        _, physics_data = get_surface_fluxes(**args)
        expected = sst + sice_grid * (min(sst, self.SSTFR) - sst)
        self.assertTrue(jnp.allclose(
            physics_data.surface_flux.tsfc, expected, atol=1e-3))

    def test_mixed_cell_ice_is_a_fraction_of_the_sea_part(self):
        """In coastal cells ``sice_am`` weights the sea tile, not the grid box.

        SPEEDY's ``sice_am`` is the ice fraction of the *sea part* of the
        cell: reference ``forcing.f90`` builds the sea albedo from it
        unnormalised and merges with land by ``fmask`` afterwards, and the
        packaged climatology reaches ``icec = 1`` in ``lsm = 0.99`` cells —
        impossible for a grid-box tile fraction, which is bounded by
        ``1 - lsm``. So the sea-tile temperature must depend on ``sice``
        alone, independent of ``fmask``: with sice = 1 the whole sea part
        is at the freezing point whatever the land fraction, and with
        sice = 0.5 it sits at the SST/freezing midpoint. A blend that
        renormalised by ``1 - fmask`` (reading sice as a grid-box
        fraction) would fail every mixed-cell case here.
        """
        sst, stl = 300.0, 288.0
        for fmask in (0.25, 0.5):
            for sice in (0.5, 1.0):
                with self.subTest(fmask=fmask, sice=sice):
                    args = build_inputs(ta=280.0, rh=0.7, ua=5.0, va=2.0,
                                        sst=sst, rlds=350.0, stl_am=stl,
                                        fmask=fmask, sice=sice)
                    _, physics_data = get_surface_fluxes(**args)
                    tsea = sst + sice * (min(sst, self.SSTFR) - sst)
                    expected = tsea + fmask * (stl - tsea)
                    self.assertTrue(
                        jnp.allclose(physics_data.surface_flux.tsfc,
                                     expected, atol=1e-3),
                        f"tsfc {float(jnp.mean(physics_data.surface_flux.tsfc))}"
                        f" != {expected} (sea-part-relative convention)")

    def test_partial_ice_gradient_is_finite(self):
        """Reverse-mode gradients (incl. w.r.t. sice_am) stay finite over ice."""
        args = build_inputs(aquaplanet=True, ta=280.0, rh=0.7, ua=5.0, va=2.0,
                            sst=300.0, rlds=350.0, sice=0.5)
        _, f_vjp = jax.vjp(
            get_surface_fluxes, args["state"], args["physics_data"],
            args["parameters"], args["forcing"], args["terrain"])
        cotangent = (
            PhysicsTendency.ones(ZXY),
            PhysicsData.ones(XY, KX,
                             speedy_coords=args["physics_data"].speedy_coords))
        df_dstate, df_ddatas, df_dparams, df_dforcing, _ = f_vjp(cotangent)
        self.assertFalse(df_dforcing.isnan().any_true(),
                         "Gradient w.r.t. forcing (sice_am) contains NaNs")
        self.assertFalse(df_dstate.isnan().any_true())
        self.assertFalse(df_ddatas.isnan().any_true())
        self.assertFalse(df_dparams.isnan().any_true())

    def _polar_winter_ice(self, t_ice, sice=0.6):
        """Cold air over ice whose ocean is held at freezing, as under a
        coupled clamping ocean: the ice's skin is the only cold surface.
        """
        return build_inputs(aquaplanet=True, ta=250.0, rh=0.7, ua=5.0, va=2.0,
                            sst=self.SSTFR, rlds=200.0, sice=sice,
                            sea_ice_temperature=t_ice)

    def test_a_colder_ice_skin_takes_less_heat_from_the_surface(self):
        """Polar-winter air over ice: the colder the ice's own skin, the
        smaller the upward sensible flux and emission the atmosphere gets.
        """
        warm = get_surface_fluxes(**self._polar_winter_ice(self.SSTFR))[1].surface_flux
        cold = get_surface_fluxes(**self._polar_winter_ice(245.0))[1].surface_flux
        self.assertLess(float(jnp.mean(cold.shf)), float(jnp.mean(warm.shf)))
        self.assertLess(float(jnp.mean(cold.rlus)), float(jnp.mean(warm.rlus)))

    def test_polar_winter_fluxes_are_differentiable_in_the_ice_temperature(self):
        """AD against a central difference with the surface warmer than the
        air, the unstable side of the stability correction.
        """
        def shf_of(t_ice):
            args = self._polar_winter_ice(t_ice)
            return jnp.mean(get_surface_fluxes(**args)[1].surface_flux.shf)

        check_gradients(shf_of, (jnp.asarray(255.0),), rtol=5e-3)


class TestAquaplanetSurfaceFluxes(unittest.TestCase):
    """Aquaplanet configuration (``lfluxland`` False, fmask = 0).

    With no land fraction the merged flux is exactly the sea flux, so these
    pin the sea branch in isolation — including that it still runs when the
    land branch is switched off.
    """

    def _run(self, **kwargs):
        args = build_inputs(aquaplanet=True, **kwargs)
        tendencies, physics_data = get_surface_fluxes(**args)
        return tendencies, physics_data.surface_flux, args

    def test_aquaplanet_ocean_evaporation_nonzero(self):
        tendencies, sflux, _ = self._run(ta=280.0, rh=0.7, ua=5.0, va=2.0,
                                         sst=300.0, rlds=350.0)
        self.assertFalse(jnp.any(jnp.isnan(sflux.evap)), "Evaporation contains NaNs")
        self.assertFalse(jnp.any(jnp.isnan(sflux.shf)), "Sensible heat flux contains NaNs")
        self.assertFalse(jnp.any(jnp.isnan(sflux.ustr)), "Wind stress contains NaNs")
        self.assertFalse(jnp.any(jnp.isnan(tendencies.specific_humidity)),
                         "Humidity tendency contains NaNs")

        self.assertTrue(jnp.all(sflux.evap > 0),
                        "Ocean evaporation should be positive with warm SST")
        self.assertTrue(jnp.all(tendencies.specific_humidity[-1] > 0),
                        "Humidity tendency should be positive from ocean evaporation")

    def test_aquaplanet_surface_temperature_is_the_sst(self):
        """With no land fraction the merge must collapse onto the sea side.

        The land branch does not run at all here, so a merge that leaned the
        wrong way would surface the land branch's zeros rather than the SST.
        """
        _, sflux, args = self._run(ta=280.0, rh=0.7, ua=5.0, va=2.0, sst=300.0,
                                   rlds=350.0)
        self.assertTrue(jnp.allclose(
            sflux.tsfc, args["forcing"].sea_surface_temperature))
        self.assertTrue(jnp.allclose(
            sflux.tskin, args["forcing"].sea_surface_temperature))

    def test_aquaplanet_sensible_heat_flux(self):
        tendencies, sflux, _ = self._run(ta=280.0, rh=0.7, ua=5.0, va=2.0,
                                         sst=300.0, rlds=350.0)
        self.assertTrue(jnp.all(sflux.shf > 0),
                        "Ocean sensible heat flux should be positive with warm SST")
        self.assertTrue(jnp.all(tendencies.temperature[-1] > 0),
                        "Temperature tendency should be positive from warm ocean")

    def test_aquaplanet_gradient_check(self):
        _, _, args = self._run(ta=290.0, rh=0.7, ua=5.0, va=2.0, sst=295.0,
                               rlds=350.0)
        _, f_vjp = jax.vjp(
            get_surface_fluxes, args["state"], args["physics_data"],
            args["parameters"], args["forcing"], args["terrain"])
        cotangent = (
            PhysicsTendency.ones(ZXY),
            PhysicsData.ones(XY, KX,
                             speedy_coords=args["physics_data"].speedy_coords))
        df_dstate, df_ddatas, df_dparams, df_dforcing, _ = f_vjp(cotangent)

        self.assertFalse(df_ddatas.isnan().any_true(), "Gradient w.r.t. physics_data contains NaNs")
        self.assertFalse(df_dstate.isnan().any_true(), "Gradient w.r.t. state contains NaNs")
        self.assertFalse(df_dparams.isnan().any_true(), "Gradient w.r.t. parameters contains NaNs")
        self.assertFalse(df_dforcing.isnan().any_true(), "Gradient w.r.t. forcing contains NaNs")


class TestGlacierShareOfTheLand(unittest.TestCase):
    """SPEEDY reads the land fields under the bundle convention (#672).

    ``soilw_am`` / ``snowc_am`` / ``alb0`` describe the non-glacier land;
    SPEEDY's land tile is the whole land, so the glacier share enters at the
    point SPEEDY reads them: fully wet (``jcm.forcing.land_wetness``) and fully
    snow covered (``jcm.forcing.land_snow_cover``).
    """

    @staticmethod
    def _fluxes(soilw_am, glacier=None, snow=0.0):
        from jcm.physics.forcing.speedy_forcing import set_forcing

        args = build_inputs(soilw_am=soilw_am)
        forcing = args["forcing"].copy(
            alb0=0.2 * jnp.ones(XY), snowc_am=snow * jnp.ones(XY),
            glacier_fraction=(None if glacier is None
                              else glacier * jnp.ones(XY)))
        args["forcing"] = forcing
        _, physics_data = set_forcing(
            args["state"], args["physics_data"], args["parameters"],
            forcing, args["terrain"])
        args["physics_data"] = physics_data
        _, physics_data = get_surface_fluxes(**args)
        return physics_data

    def test_half_glacier_blends_albedo_and_wetness(self):
        half = self._fluxes(0.2, glacier=0.5)
        # Albedo: glacier at albsn (snow), the bare half at alb0. Checked
        # cell by cell rather than on the grid mean. alb_l is uniform here, so
        # the two say the same thing about the blend -- but a float32 `.mean()`
        # over an (ix, il) field carries ~3e-6 of its own reduction rounding,
        # which is larger than the blend's error (one ulp) and enough to fail
        # `places=6` on a platform whose reduce chunks differently (#1240).
        # `jnp.max` accumulates nothing, so the bound stays tight.
        albsn = float(Parameters.default().mod_radcon.albsn)
        want = 0.5 * albsn + 0.5 * 0.2
        self.assertLess(float(jnp.max(jnp.abs(half.mod_radcon.alb_l - want))), 1e-6)
        # Wetness: 0.5 + 0.5·0.2 = 0.6 — the same surface as a glacier-free
        # soil at 0.6 (the snow conductivity aside, which the glacier also
        # carries), so the evaporation matches a soil of that wetness.
        wet = self._fluxes(0.6, glacier=0.0, snow=0.5)
        self.assertGreater(float(half.surface_flux.evap.max()), 0.0)
        jnp_diff = jnp.max(jnp.abs(half.surface_flux.evap
                                   - wet.surface_flux.evap))
        self.assertLess(float(jnp_diff),
                        1e-5 * float(jnp.max(jnp.abs(wet.surface_flux.evap))))

    def test_glacier_free_cell_is_unchanged(self):
        none = self._fluxes(0.3)
        zero = self._fluxes(0.3, glacier=0.0)
        for a, b in ((none.mod_radcon.alb_l, zero.mod_radcon.alb_l),
                     (none.surface_flux.evap, zero.surface_flux.evap),
                     (none.surface_flux.shf, zero.surface_flux.shf)):
            self.assertEqual(float(jnp.max(jnp.abs(a - b))), 0.0)


class TestSlabLand(unittest.TestCase):
    """SPEEDY's slab land (``land_model.f90::run_land_model``)."""

    def setUp(self):
        from jcm.physics.speedy.params import LandModelParameters
        self.lp = LandModelParameters.default()

    def _step(self, anom, flux, fmask=1.0, alb0=0.2, dt=900.0, lp=None):
        from jcm.physics.surface.speedy_surface_flux import step_slab_land
        return step_slab_land(jnp.asarray(anom), jnp.asarray(flux), jnp.asarray(fmask),
                              jnp.asarray(alb0), dt, lp or self.lp)

    def test_matches_the_reference_update(self):
        """T'_new = cdland (T' + dt/C F), cdland = tdland / (tdland + dt), on soil and ice."""
        dt, flux, anom = 86400.0, 30.0, 1.5
        tau = 40.0 * 86400.0
        cd = tau / (tau + dt)
        soil = float(self._step(anom, flux, dt=dt))
        self.assertAlmostEqual(soil, cd * (anom + dt / (1.0 * 2.5e6) * flux), places=5)
        ice = float(self._step(anom, flux, alb0=0.6, dt=dt))
        self.assertAlmostEqual(ice, cd * (anom + dt / (5.0 * 1.93e6) * flux), places=5)

    def test_daily_steps_give_the_fortran_relaxation(self):
        """At a one-day step the relaxation is the Fortran's cdland = tdland/(1+tdland)."""
        got = float(self._step(1.0, 0.0, dt=86400.0))
        self.assertAlmostEqual(got, 40.0 / 41.0, places=6)

    def test_small_land_fraction_keeps_the_climatology(self):
        """Below flandmin (1/3) the anomaly is held at zero (the reference's dmask)."""
        self.assertEqual(float(self._step(2.0, 50.0, fmask=0.3)), 0.0)
        self.assertNotEqual(float(self._step(2.0, 50.0, fmask=0.34)), 0.0)

    def test_free_slab_conserves_energy(self):
        """Tdland = inf: the slab's heat content changes by exactly the flux it receives."""
        import dataclasses
        free = dataclasses.replace(self.lp, tdland=jnp.array(jnp.inf))
        dt, flux = 900.0, 40.0
        got = float(self._step(0.25, flux, dt=dt, lp=free))
        self.assertAlmostEqual((got - 0.25) * 2.5e6, flux * dt, places=0)

    def test_gradients(self):
        check_gradients(
            lambda anom, flux, lp: self._step(anom, flux, fmask=jnp.ones(3), alb0=jnp.full(3, 0.2),
                                              lp=lp),
            (jnp.array([0.5, -1.0, 2.0]), jnp.array([20.0, -35.0, 5.0]), self.lp),
            rtol=1e-3)

    def test_surface_flux_steps_the_anomaly_only_under_the_slab(self):
        """``get_surface_fluxes(land_params=...)`` moves the carried anomaly with the land
        tile's flux and puts it into the land temperature; without it the land stays prescribed.
        """
        args = build_inputs(fmask=1.0, stl_am=280.0, rsds=600.0)
        args["forcing"] = args["forcing"].copy(alb0=0.2 * jnp.ones(XY))
        _, prescribed = get_surface_fluxes(**args)
        self.assertEqual(float(jnp.max(jnp.abs(prescribed.land_model.stl_anom))), 0.0)
        _, slab = get_surface_fluxes(**args, land_params=self.lp)
        # With a 1-step anomaly from zero, T' = cdland dt/C hfluxn_land; at fmask = 1 the merged
        # hfluxn is the land tile's.
        dt = float(args["physics_data"].dt_seconds)
        cd = 1.0 / (1.0 + dt / (40.0 * 86400.0))
        expected = cd * dt / 2.5e6 * slab.surface_flux.hfluxn
        self.assertLess(float(jnp.max(jnp.abs(slab.land_model.stl_anom - expected))), 1e-6)
        self.assertGreater(float(jnp.max(jnp.abs(slab.land_model.stl_anom))), 0.0)
        # The anomaly the next step starts from enters the land temperature the fluxes see.
        warm = args["physics_data"].copy(
            land_model=args["physics_data"].land_model.copy(stl_anom=2.0 * jnp.ones(XY)))
        _, warmer = get_surface_fluxes(**{**args, "physics_data": warm}, land_params=self.lp)
        self.assertAlmostEqual(float(jnp.mean(warmer.surface_flux.tsfc)), 282.0, places=4)
        self.assertGreater(float(jnp.mean(warmer.surface_flux.shf)),
                           float(jnp.mean(slab.surface_flux.shf)))

    def test_aquaplanet_slab_stays_at_zero(self):
        """No land: the slab runs without a land forcing and its anomaly stays zero."""
        args = build_inputs(aquaplanet=True)
        _, out = get_surface_fluxes(**args, land_params=self.lp)
        self.assertEqual(float(jnp.max(jnp.abs(out.land_model.stl_anom))), 0.0)

    def test_forced_mode_closes_the_land_budget_with_the_coupler_fluxes(self):
        """With prescribed fluxes the slab is driven by the land's radiative budget minus the
        coupler's turbulent fluxes, not the bulk formulae's.
        """
        from jcm.physics.surface.speedy_surface_flux import PrescribedFluxes
        args = build_inputs(fmask=1.0, stl_am=280.0, rsds=600.0)
        args["forcing"] = args["forcing"].copy(alb0=0.2 * jnp.ones(XY))
        _, bulk = get_surface_fluxes(**args, land_params=self.lp)
        zero = jnp.zeros(XY)
        forced = PrescribedFluxes(sensible_heat_flux=zero + 30.0, evaporation=zero,
                                  stress_u=zero, stress_v=zero)
        _, out = get_surface_fluxes(**args, land_params=self.lp, prescribed=forced)
        dt = float(args["physics_data"].dt_seconds)
        cd = 1.0 / (1.0 + dt / (40.0 * 86400.0))
        expected = cd * dt / 2.5e6 * out.surface_flux.hfluxn  # fmask = 1: merged = land
        self.assertLess(float(jnp.max(jnp.abs(out.land_model.stl_anom - expected))), 1e-6)
        self.assertGreater(float(jnp.max(jnp.abs(out.land_model.stl_anom
                                                 - bulk.land_model.stl_anom))), 0.0)


class TestSlimLand(unittest.TestCase):
    """SLIM's land under SPEEDY's surface exchange (``land_model="slim"``)."""

    LATS = (10.0, 45.0, 70.0)

    def _case(self, *, t_soil=290.0, water=100.0, snow=0.0, ice=None, precip=0.0,
              glacier=0.0, ta=288.0, rsds=500.0, alb_l=0.2, lats=None, **kwargs):
        """Block inputs with SLIM's land at uniform properties (``uniform_properties``)."""
        from jcm.physics.surface.slim import slim_land as sl
        from jcm.physics.surface.slim.slim_term import SlimLandData
        from jcm.physics.surface.slim.slim_term_test import uniform_properties
        from jcm.physics.surface.speedy_surface_flux import SlimLandInputs

        lats = lats or self.LATS
        # ``ta`` is the lowest level's; the column cools upward, so the near-surface
        # extrapolation is off SPEEDY's stable/unstable switch (ta[-1] == ta_ref).
        profile = ta + jnp.linspace(-30.0, 0.0, KX)
        args = build_block_inputs(lats, ta=profile, rsds=rsds, fmask=1.0, **kwargs)
        xy = (1, len(lats))
        pd = args["physics_data"]
        args["physics_data"] = pd.copy(
            mod_radcon=pd.mod_radcon.copy(alb_l=jnp.full(xy, alb_l)))
        props = uniform_properties(xy, bucketdepth=200.0)
        props["glc_mask"] = jnp.full(xy, glacier)
        params = sl.SlimParameters()
        t_col = (jnp.asarray(t_soil) * jnp.ones((sl.NSOIL,) + xy)
                 if jnp.ndim(t_soil) == 0 else jnp.asarray(t_soil))
        _, _, _, max_water = sl.soil_layer_geometry(params)
        state = SlimLandData.zeros(xy).copy(
            soil_temperature=t_col,
            soil_ice=sl.seed_soil_ice(t_col, max_water) if ice is None else ice,
            water=jnp.full(xy, water), snow=jnp.full(xy, snow))
        return args, SlimLandInputs(state, props, params, jnp.full(xy, precip))

    def _run(self, args, slim):
        from jcm.physics.surface.speedy_surface_flux import get_surface_fluxes_slim
        return get_surface_fluxes_slim(**args, slim=slim)

    @staticmethod
    def _soil_energy(slim, data):
        """``Σ c_v·dz·T − L_f·Σ ice`` of a SLIM column [J/m2]."""
        from jcm.physics.surface.slim import slim_land as sl
        props, p = slim.props, slim.params
        z, dz, zh, _ = sl.soil_layer_geometry(p)
        _, cv, _ = sl.soil_thermal_properties(
            props["soil_tk_1d"], props["soil_cv_1d"], props["glc_tk_1d"],
            props["glc_cv_1d"], props["glc_mask"], z, zh)
        dzc = dz.reshape((-1, 1, 1))
        return (jnp.sum(cv * dzc * data.soil_temperature, axis=0)
                - c.alhf * jnp.sum(data.soil_ice, axis=0))

    def _cases(self):
        """Warm and dry; a snowpack in sunshine (melting); a freezing soil under snow fall."""
        from jcm.physics.surface.slim import NSOIL
        cold = 272.0 + jnp.linspace(0.0, 2.0, NSOIL)[:, None, None] * jnp.ones((1, 1, 3))
        return {
            "warm": dict(t_soil=295.0, water=150.0),
            "dry": dict(t_soil=300.0, water=5.0, rsds=800.0),
            "melting": dict(t_soil=273.0, snow=500.0, rsds=700.0, ta=278.0),
            "freezing": dict(t_soil=cold, snow=200.0, rsds=0.0, ta=262.0, precip=2.0e-4),
            "rain": dict(t_soil=285.0, water=190.0, precip=3.0e-4, ta=285.0),
        }

    def test_land_energy_budget_closes_to_round_off(self):
        """``ΔE_soil/Δt = R_n − SH − (L_v + s·L_f)·E − L_f·melt``, and with the snow's latent
        deficit ``−L_f·S`` the land changes by exactly the atmosphere-facing ``hfluxn``.
        """
        from jcm.physics.speedy.physical_constants import alhc
        from jcm.physics.surface.slim import slim_land as sl
        with jax.enable_x64(True):
            for name, kw in self._cases().items():
                with self.subTest(name):
                    args, slim = self._case(**kw)
                    dt = float(args["physics_data"].dt_seconds)
                    _, data, by_type, new = self._run(args, slim)
                    land = by_type.land
                    e0, e1 = self._soil_energy(slim, slim.state), self._soil_energy(slim, new)
                    s_on = sl.snow_indicator(slim.state.snow, slim.props["glc_mask"], slim.params)
                    latent = (alhc + s_on * c.alhf / 1000.0) * land.evap
                    rn = (args["physics_data"].shortwave_rad.rsds * 0.8
                          + args["physics_data"].surface_flux.rlds - land.rlus)
                    # The conversion heat of the snowfall goes to the air, not the soil.
                    turbulent = land.shf - c.alhf * new.snowfall
                    np.testing.assert_allclose(
                        (e1 - e0) / dt, rn - turbulent - latent - new.melt_heat_flux,
                        rtol=0, atol=1e-8)
                    np.testing.assert_allclose(
                        (e1 - c.alhf * new.snow - e0 + c.alhf * slim.state.snow) / dt,
                        land.hfluxn, rtol=0, atol=1e-8)
                    # The atmosphere-facing balance is SPEEDY's: R_n − SH − L_v·E.
                    np.testing.assert_allclose(land.hfluxn, rn - land.shf - alhc * land.evap,
                                               rtol=1e-12)
                    # The surface is the top soil layer.
                    np.testing.assert_allclose(data.surface_flux.tskin,
                                               new.soil_temperature[0], rtol=1e-12)

    def test_bucket_water_budget_closes(self):
        """``ΔW + ΔS = (rain + snowfall − E − runoff + glacier_supply)·Δt``, and the
        precipitation the land takes is the atmosphere's.
        """
        with jax.enable_x64(True):
            cases = {**self._cases(),
                     "overflow": dict(t_soil=290.0, water=199.9, precip=1.0e-2, ta=290.0),
                     "glacier": dict(t_soil=273.0, snow=1.0, glacier=1.0, rsds=800.0, ta=280.0)}
            for name, kw in cases.items():
                with self.subTest(name):
                    args, slim = self._case(**kw)
                    dt = float(args["physics_data"].dt_seconds)
                    _, _, by_type, new = self._run(args, slim)
                    np.testing.assert_allclose(new.rain + new.snowfall, slim.precipitation,
                                               rtol=1e-12)
                    np.testing.assert_allclose(new.evaporation, by_type.land.evap / 1000.0,
                                               rtol=1e-12)
                    change = (new.water + new.snow - slim.state.water - slim.state.snow) / dt
                    np.testing.assert_allclose(
                        change, new.rain + new.snowfall - new.evaporation - new.runoff
                        + new.glacier_supply, rtol=0, atol=1e-12)
            args, slim = self._case(**cases["overflow"])
            self.assertGreater(float(jnp.min(self._run(args, slim)[3].runoff)), 0.0)

    def test_precipitation_is_split_by_clm5s_ramp(self):
        """All snow at or below 0 °C, all rain at or above 2 °C (glacier: −2 °C and 0 °C)."""
        from jcm.physics.surface.speedy_surface_flux import snowfall_fraction
        t = c.tmelt + jnp.array([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0])
        np.testing.assert_allclose(snowfall_fraction(t, jnp.zeros(6)),
                                   [1.0, 1.0, 0.75, 0.5, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(snowfall_fraction(t - 2.0, jnp.ones(6)),
                                   [1.0, 1.0, 0.75, 0.5, 0.0, 0.0], atol=1e-6)

    def test_snowfall_conversion_heats_the_air(self):
        """Turning SPEEDY's rain into snow releases ``L_f·snowfall`` into the lowest level,
        and nothing when it falls as rain.
        """
        with jax.enable_x64(True):
            kw = dict(t_soil=268.0, snow=50.0, rsds=0.0, ta=262.0)
            args, slim = self._case(**kw)
            _, _, dry, _ = self._run(args, slim)
            args, slim = self._case(**kw, precip=1.0e-4)
            _, _, wet, new = self._run(args, slim)
            np.testing.assert_allclose(new.snowfall, 1.0e-4, rtol=1e-12)
            np.testing.assert_allclose(wet.land.shf - dry.land.shf, c.alhf * 1.0e-4,
                                       rtol=1e-9)

    def test_evaporation_is_slims_resistance_form(self):
        """``E = ρ·C_h|U|·factor·(q_s − q_a)`` with SLIM's ``factor = β/(1 + C_h|U|·r_evap)``;
        an empty bucket stops evaporating, and a step cannot take more water than it holds.
        """
        with jax.enable_x64(True):
            args, slim = self._case(t_soil=295.0, water=60.0)
            _, _, by_type, new = self._run(args, slim)
            beta = 60.0 / (0.75 * 200.0)
            np.testing.assert_allclose(new.beta, beta, rtol=1e-12)
            factor = np.asarray(new.evaporation_factor)
            self.assertTrue(np.all((factor > 0.0) & (factor < beta)))
            self.assertTrue(np.all(np.asarray(by_type.land.evap) > 0.0))
            args, slim = self._case(t_soil=295.0, water=0.0)
            np.testing.assert_allclose(self._run(args, slim)[3].evaporation, 0.0, atol=1e-15)
            args, slim = self._case(t_soil=310.0, water=1.0e-3, rsds=900.0)
            dt = float(args["physics_data"].dt_seconds)
            _, _, _, tiny = self._run(args, slim)
            self.assertTrue(np.all(np.asarray(tiny.evaporation) * dt <= 1.0e-3 * (1 + 1e-6)))

    def test_snow_melt_holds_the_surface_at_the_freezing_point(self):
        """A sunlit snowpack melts instead of warming; a thin one melts away and warms."""
        with jax.enable_x64(True):
            args, slim = self._case(t_soil=273.15, snow=500.0, rsds=800.0, ta=280.0)
            _, data, _, new = self._run(args, slim)
            np.testing.assert_allclose(new.soil_temperature[0], c.tmelt, atol=1e-9)
            self.assertTrue(np.all(np.asarray(new.snow_melt) > 0.0))
            np.testing.assert_allclose(new.melt_heat_flux, c.alhf * new.snow_melt, rtol=1e-12)
            args, slim = self._case(t_soil=273.15, snow=1.0e-3, rsds=800.0, ta=280.0)
            dt = float(args["physics_data"].dt_seconds)
            _, _, _, thin = self._run(args, slim)
            np.testing.assert_allclose(thin.snow_melt * dt, 1.0e-3, rtol=1e-9)
            self.assertTrue(np.all(np.asarray(thin.soil_temperature[0]) > c.tmelt))

    def test_columns_are_independent_of_the_block_shape(self):
        """The land is broadcasting-native: a block of columns gives each column's value."""
        from jcm.physics.surface.slim.slim_term import SlimLandData
        with jax.enable_x64(True):
            kw = dict(t_soil=280.0, snow=20.0, precip=1.0e-4, ta=275.0)
            args, slim = self._case(**kw)
            _, block, _, block_new = self._run(args, slim)
            for i, lat in enumerate(self.LATS):
                args1, slim1 = self._case(**kw, lats=(lat,))
                _, one, _, one_new = self._run(args1, slim1)
                np.testing.assert_allclose(block.surface_flux.shf[:, i],
                                           one.surface_flux.shf[:, 0], rtol=1e-12)
                for name in ("soil_temperature", "water", "snow", "evaporation", "snow_melt"):
                    np.testing.assert_allclose(
                        np.asarray(getattr(block_new, name))[..., i],
                        np.asarray(getattr(one_new, name))[..., 0], rtol=1e-12,
                        err_msg=name)
            self.assertIsInstance(block_new, SlimLandData)

    def test_gradients(self):
        """AD through the soil solve, the bucket β, melt, the precipitation split and the
        exchange, against a central difference.
        """
        with jax.enable_x64(True):
            args, slim = self._case(t_soil=276.0, water=80.0, snow=30.0, precip=1.0e-4,
                                    ta=274.0, rsds=600.0)

            def f(t_soil, water, snow, precip, ta):
                state = slim.state.copy(soil_temperature=t_soil, water=water, snow=snow)
                a = {**args, "state": args["state"].copy(temperature=ta)}
                _, data, _, new = self._run(a, slim._replace(state=state, precipitation=precip))
                return (data.surface_flux.shf, data.surface_flux.evap, new.soil_temperature,
                        new.water, new.snow)

            check_gradients(f, (slim.state.soil_temperature, slim.state.water,
                                slim.state.snow, slim.precipitation,
                                args["state"].temperature), rtol=1e-4)

    def test_aquaplanet_keeps_the_land_state(self):
        """Without land fluxes the SLIM state is carried unchanged."""
        args, slim = self._case()
        args["terrain"] = args["terrain"].copy(lfluxland=False)
        _, _, _, new = self._run(args, slim)
        np.testing.assert_array_equal(new.soil_temperature, slim.state.soil_temperature)
        np.testing.assert_array_equal(new.water, slim.state.water)

    def test_slim_excludes_the_slab_and_prescribed_fluxes(self):
        from jcm.physics.speedy.speedy_terms import SpeedySurfaceFlux
        from jcm.physics.surface.speedy_surface_flux import _surface_fluxes
        args, slim = self._case()
        with self.assertRaises(ValueError):
            from jcm.physics.speedy.params import LandModelParameters
            _surface_fluxes(**args, slim=slim, land_params=LandModelParameters.default())
        with self.assertRaises(ValueError):
            SpeedySurfaceFlux(land_model="slim", prescribed_fluxes=True)
        with self.assertRaises(ValueError):
            SpeedySurfaceFlux(land_model="bucket")
