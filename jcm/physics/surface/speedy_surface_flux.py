"""SPEEDY bulk surface fluxes (port of SPEEDY's ``suflux.f90``).

Exchange of momentum, heat and moisture between the surface and the lowest
model level, using bulk aerodynamic formulae with a stability correction.

Two surface types
-----------------
Every flux is computed twice — once over the land fraction of the cell and
once over the sea fraction — because the two differ in surface temperature,
albedo, exchange coefficient and (over land) an orographic drag enhancement
and an interactive skin temperature. The atmosphere only ever feels the
area-weighted grid mean

    merged = sea + fmask * (land - sea)

so every field of ``physics_data.surface_flux`` — including ``hfluxn``,
the net heat flux into the surface medium — is that merged 2D map. The land
and sea values themselves are returned separately by
:func:`get_surface_fluxes_by_type`, for a coupler that needs the flux each
surface received (a land or ocean model on a partly-land cell); the merge
above is exactly their ``fmask``-weighted sum.

Sea ice
-------
The sea tile itself is a mix of open water and sea ice. SPEEDY couples the
two the way its ocean/ice model hands a single sea-surface temperature to
the atmosphere (``sea_model.f90``): it area-weights the temperature the bulk
formulae see by the ice fraction,

    tsea = sst + sice * (t_ice - sst) = (1 - sice) * sst + sice * t_ice,

and then evaluates the sea fluxes *once* at ``tsea`` — it blends the
temperature, not the fluxes. ``suflux.f90`` therefore never mentions sea ice;
it is already baked into the ``tsea`` it receives. jcm prescribes the
open-water SST, the ice fraction ``forcing.sice_am`` and, optionally, the
ice-surface temperature ``forcing.sea_ice_temperature`` (SPEEDY's
``tice_am``): the ``sea_ice_temperature`` variable of the forcing file, or
the skin temperature a coupled sea-ice model hands back. When
the forcing carries no ice temperature, the ice surface is taken as the SST
capped at the saline freezing point ``sstfr = 273.2 - 1.8 K``
(:data:`SEA_ICE_FREEZING_TEMPERATURE`, SPEEDY's constant; the 271.38 K ECHAM
``ctfreez`` the TTE-TKE tiled path uses is the same number). That cap is
exact for both SST conventions the packaged files use under ice: a
water-temperature SST sits at freezing already, and an ice-blended skin
temperature below freezing passes through unchanged. Over ice this cold
surface — colder than the underlying water and holding far less saturation
humidity — is what suppresses the sensible and latent exchange relative to
open water; a coupled ice's own skin, tens of kelvin colder in a polar
winter, suppresses it further: with ``SurfaceFluxParameters.lice_balance``
the ice surface is instead the temperature at which its own surface energy
balance closes (:func:`_ice_surface_temperature`, docs/source/science/surface.md).
The sensible-heat flux is linear in the surface temperature, so
blending ``tsea`` is exactly equivalent to area-weighting the water and ice
sensible fluxes; for evaporation (non-linear through ``qsat``) and the
stability factor, blending the temperature is SPEEDY's chosen approximation.

In the SPEEDY convention ``sice_am`` is the ice fraction **of the sea part**
of the cell, not a grid-box tile fraction, so it enters the sea-tile blend
directly: the ``fmask`` land/sea merge afterwards is the only place the sea
area weighting appears, and normalising by ``1 - fmask`` here would divide
the sea area out twice. Reference SPEEDY applies the same unnormalised
structure to the sea albedo (``forcing.f90``: ``alb_s = albsea +
sice_am*(albice - albsea)``, merged with the land albedo by ``fmask_l``
afterwards — ported verbatim in ``jcm/physics/forcing/speedy_forcing.py``)
and to the coupler's SST blend (``sea_model.f90`` above). The packaged
SPEEDY climatology carries the same convention: coastal cells reach
``icec = 1`` where ``lsm = 0.99``, which a grid-box tile fraction (bounded
by ``1 - lsm``) could never do. The ECHAM multi-tile path
(``surface/echam/``, TTE-TKE vdiff) instead reads the field under ECHAM's
box-tiling convention (``clip(sice, 0, 1 - land)``, tiles summing to 1) —
that is that scheme's own convention, not this one's.

Near-surface extrapolation
--------------------------
The bulk formulae need air properties at the surface layer (sigma = 0.99),
not at the lowest model level. Two extrapolations are made:

``t1``  using the *actual* near-surface lapse rate, measured between the
        lowest layer and a fixed sigma (the sub-cloud-layer top). Anchoring
        the reference in sigma makes the diagnosed lapse rate — and the
        stable/unstable branch selected from it — independent of the vertical
        grid. On the 8-level reference grid the fixed sigma is the
        second-lowest layer centre, reproducing SPEEDY's original
        ``wvi[kx-1, 1]`` interpolation weight exactly.

``t2``  using the *dry-adiabatic* lapse rate, which is what the stability
        correction compares the surface temperature against.

The land and sea variants of each differ only by the orographic offset: sea
values are extrapolated down to z = 0, land values stay at the model
orography.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import jit

from jcm.terrain import TerrainData
from jcm.forcing import ForcingData, land_wetness
from jcm.physics.speedy.params import (
    LandModelParameters, Parameters, SurfaceFluxParameters,
)
from jcm.physics_interface import PhysicsTendency, PhysicsState
from jcm.utils import cast_like
from jcm.physics.speedy.physics_data import PhysicsData
from jcm.physics.speedy.smoothing import (
    smooth_max, smooth_min, surrogate_gate, surrogate_pair, surrogate_pos,
)
import jcm.constants as c
from jcm.physics.speedy.physical_constants import alhc
from jcm.physics.speedy.speedy_coords import PBL_TOP_SIGMA, interp_to_sigma
from jcm.physics.clouds.speedy_humidity import get_qsat, rel_hum_to_spec_hum

#: Saline freezing point [K] (SPEEDY ``sstfr``): the ice-surface temperature
#: cap used when the forcing prescribes no ``sea_ice_temperature``.
SEA_ICE_FREEZING_TEMPERATURE = 273.2 - 1.8


#: Melting point of the ice surface [K]: the surface of sea ice is fresh, so
#: it cannot be warmer than 0 C however strong the sun; the surplus melts.
SEA_ICE_MELTING_TEMPERATURE = 273.15

#: Lower bound [K] of an ice-surface Newton iterate. No physical ice surface
#: is this cold (Antarctic records are ~184 K); the bound only keeps an iterate
#: that overshoots inside the range where the Tetens saturation of
#: ``get_qsat`` is finite (it is singular at 35.86 K), so it never binds in a
#: converged column.
SEA_ICE_MIN_TEMPERATURE = 150.0

#: Newton iterations of the ice-surface energy balance. The residual is a
#: concave function of the temperature with kinks where the stability factor
#: leaves its clipped plateaux; from the air-temperature first guess the
#: balance closes to below 0.01 W/m2 within five iterations over the range of
#: polar-night to summer-melt columns the unit tests cover.
_ICE_BALANCE_ITERATIONS = 5


def _ice_surface_temperature(air, sfp, rsds, rlds, esbc, alb_ice, t_start):
    """Ice-surface temperature from the surface energy balance [K].

    Zero-layer sea-ice thermodynamics (Semtner 1976): the ice has no heat
    capacity, so its surface temperature ``T`` is the one at which the net
    heat the atmosphere delivers to the surface is carried away by
    conduction from the water at the freezing point below,

        SW (1 - alb_ice) + LW_down - eps sigma T^4 - SH(T) - L E(T)
            + (k / h) (T_base - T) = 0,

    with the bulk-formula sensible and latent fluxes of this module
    evaluated at ``T`` (the stability factor included), ``k / h`` the
    conductance of an ice slab of conductivity ``ice_conductivity`` and
    effective thickness ``ice_thickness``, and ``T`` capped at the melting
    point. In winter the ice therefore sits tens of kelvin below the water
    (it radiates to the cold sky and the conduction only partly props it
    up); in summer the balance hits the cap and the ice surface stays at
    0 C.

    A forcing that prescribes no ice temperature has nothing from which
    SPEEDY's slab (``sea_model.f90::run_sea_model``) could form an anomaly:
    that slab is relaxed to a climatological ice temperature
    ``ticecl_ob`` derived from the sub-freezing under-ice SST of SPEEDY's own
    boundary file, and ERA5-style SST under ice is the water temperature. The
    balance needs no climatology and no carried state, which also keeps the
    term free of any state the host would have to checkpoint.

    The solve is a fixed number of Newton iterations started from ``t_start``
    (the capped SST); each iterate is projected onto the physical range
    ``[SEA_ICE_MIN_TEMPERATURE, SEA_ICE_MELTING_TEMPERATURE]``, and the
    stability factor is re-evaluated at each iterate. The unrolled
    iterations are differentiable end to end, so ``ice_thickness`` and
    ``ice_conductivity`` are ordinary gradient leaves (their gradient is
    zero in columns held at the melting cap).

    Args:
        air: Near-surface air (:class:`NearSurfaceAir`), sea variant used.
        sfp: Surface-flux parameters (exchange coefficients, ice thickness
            and conductivity).
        rsds, rlds: Downward surface shortwave and longwave [W/m2].
        esbc: Emissivity times the Stefan-Boltzmann constant.
        alb_ice: Albedo of the ice surface.
        t_start: First guess, also the temperature of the water below [K].

    Returns:
        The ice-surface temperature [K], same shape as ``t_start``.

    """
    conductance = sfp.ice_conductivity / sfp.ice_thickness
    absorbed = rsds * (1.0 - alb_ice) + rlds
    tmelt = SEA_ICE_MELTING_TEMPERATURE

    def imbalance(t):
        rho_wind = air.rho_wind * _stability_factor(t, air.t2_sea, sfp)
        turbulent = sfp.chs * rho_wind
        qsat = get_qsat(t, air.psa, 1.0)
        return (absorbed - esbc * t ** 4.0
                - turbulent * c.cpd * (t - air.t_sea)
                - alhc * turbulent * (qsat - air.q_sea)
                + conductance * (t_start - t))

    # Started at the near-surface air temperature when that is colder than
    # the water: over winter ice the answer lies within a few kelvin of it,
    # whereas the water temperature is tens of kelvin away and the
    # saturation term makes the first steps from there crawl.
    t = jnp.minimum(jnp.minimum(t_start, air.t_sea), tmelt)
    for _ in range(_ICE_BALANCE_ITERATIONS):
        # The slope includes the stability factor's dependence on ``t``, which
        # is strong where the surface crosses the dry-adiabatic reference
        # (the factor falls from its 1 + fstab plateau to well below 1 within
        # a few kelvin) and without which the iteration crawls. It is held
        # out of the gradient (Newton's step is exact at the root whatever
        # slope scales it). In a strongly stable column the turbulent flux
        # *decreases* with ``t`` fast enough to cancel the whole slope, so the
        # slope is floored by what is always there: the emission's
        # ``4 eps sigma t^3`` plus the conduction. Flooring by the conduction
        # alone (about 1 W m-2 K-1, a fifth of the emission slope) lets a
        # residual of a few hundred W m-2 throw the iterate by hundreds of
        # kelvin, to ~4 K, where the Tetens saturation of ``get_qsat`` is
        # singular and the NaN, merged into the grid-mean fluxes through
        # ``sea + fmask * (land - sea)``, takes the whole spectral state with
        # it the next step. That happens over the polar plateaux, where the
        # lapse-rate extrapolation of the lowest level to sea level puts the
        # "sea" air ~60 K above a sea tile that has zero weight there.
        residual, dresidual = jax.jvp(imbalance, (t,), (jnp.ones_like(t),))
        slope = jnp.maximum(-jax.lax.stop_gradient(dresidual),
                            conductance + 4.0 * esbc * jax.lax.stop_gradient(t) ** 3.0)
        t = jnp.clip(t + residual / slope, SEA_ICE_MIN_TEMPERATURE, tmelt)
    return t


class SurfaceTypeFluxes(NamedTuple):
    """Fluxes over a single surface type, all ``(ix, il)``.

    Sign convention follows SPEEDY: ``ustr``/``vstr`` are the stress on the
    atmosphere, ``shf``/``evap``/``rlus`` are upward (surface to atmosphere),
    and ``hfluxn`` is downward (into the surface). ``t_air``/``q_air`` are
    the extrapolated near-surface air the fluxes were computed against
    (:class:`NearSurfaceAir`), attached by :func:`get_surface_fluxes_by_type`.
    """

    ustr: jnp.ndarray    # u-stress [N/m2]
    vstr: jnp.ndarray    # v-stress [N/m2]
    shf: jnp.ndarray     # sensible heat flux [W/m2]
    evap: jnp.ndarray    # evaporation [g/m2/s]
    rlus: jnp.ndarray    # upward longwave emission [W/m2]
    hfluxn: jnp.ndarray  # net downward heat flux into the surface [W/m2]
    t_air: jnp.ndarray | None = None  # near-surface air temperature [K]
    q_air: jnp.ndarray | None = None  # near-surface specific humidity [g/kg]


class SurfaceFluxesByType(NamedTuple):
    """The sea and land fluxes the grid mean is merged from.

    ``merged = sea + fmask * (land - sea)`` holds field by field, so with
    tile fractions ``(1 - fmask, fmask)`` these are tiles whose
    fraction-weighted sum is exactly what the atmosphere received, and the
    near-surface air merges the same way (``t0 = t_sea + fmask * (t_land -
    t_sea)``). ``land`` is all zeros when the run computes no land fluxes at
    all (``terrain.lfluxland`` off, a global switch), which leaves the merge
    unchanged.
    """

    sea: SurfaceTypeFluxes
    land: SurfaceTypeFluxes


#: SPEEDY's tile axis on the surface-exchange contract, in tile-index order:
#: the fields of :class:`SurfaceFluxesByType`, which are keys of
#: :data:`jcm.physics.surface.surface_exchange.TILE_NAMES`.
SPEEDY_TILE_NAMES: tuple[str, ...] = SurfaceFluxesByType._fields


class PrescribedFluxes(NamedTuple):
    """Externally prescribed turbulent surface fluxes (jax-gcm#301).

    Carries the coupling-contract convention of
    :mod:`jcm.physics.surface.surface_exchange` — turbulent fluxes positive
    up, stress positive down (momentum into the surface), evaporation in
    kg/m2/s — so a coupler feeds jcm the very numbers the publishing side
    emits. Conversion to SPEEDY-internal units and signs happens inside
    :func:`get_surface_fluxes`.
    """

    sensible_heat_flux: jnp.ndarray  # [W/m2], positive up
    evaporation: jnp.ndarray         # [kg/m2/s], positive up
    stress_u: jnp.ndarray            # [N/m2], positive down (into surface)
    stress_v: jnp.ndarray            # [N/m2], positive down (into surface)


class NearSurfaceAir(NamedTuple):
    """Air properties extrapolated to the surface layer (sigma = 0.99).

    ``*_land`` / ``*_sea`` differ only through the orographic offset in the
    extrapolation (see the module docstring).
    """

    psa: jnp.ndarray        # normalised surface pressure
    u_wind: jnp.ndarray     # near-surface u-wind, fwind0-scaled [m/s]
    v_wind: jnp.ndarray     # near-surface v-wind, fwind0-scaled [m/s]
    u_bottom: jnp.ndarray   # lowest model level u-wind [m/s]
    v_bottom: jnp.ndarray   # lowest model level v-wind [m/s]
    t_land: jnp.ndarray    # temperature, actual lapse rate [K]
    t_sea: jnp.ndarray
    t2_land: jnp.ndarray   # temperature, dry-adiabatic lapse rate [K]
    t2_sea: jnp.ndarray
    q_land: jnp.ndarray    # specific humidity [g/kg]
    q_sea: jnp.ndarray
    rho_wind: jnp.ndarray  # density * wind speed incl. gustiness [kg/m2/s]


def _clipped_excess(excess, dtheta, astab):
    """Clip the surface-to-air temperature excess for the stability factor.

    The reference clips ``excess`` to ``+dtheta`` on the unstable side and,
    after the ``astab`` damping, to ``-dtheta`` on the stable side. Both
    clips are plateaux: in a clipped column the factor is ``1 +/- fstab``
    whatever ``dtheta`` is, so its reference derivative with respect to
    ``dtheta`` is exactly zero there, and a calibration of ``dtheta`` sees
    only the unclipped columns.
    """
    return jnp.where(
        excess > 0.0,
        jnp.minimum(dtheta, excess),
        jnp.maximum(-dtheta, astab * excess),
    )


def _smooth_clipped_excess(excess, dtheta, astab, width):
    """Smooth the clip of the damped excess for the reference clip's derivative.

    The damped excess (``excess`` where positive, ``astab * excess``
    otherwise: a kink at 0, not a plateau, so it stays as written) is
    clipped by a hyperbolic smooth minimum at ``+dtheta`` and maximum at
    ``-dtheta`` of half-width ``width`` [K]: one smooth function,
    continuous through ``excess = 0``, where its derivative is within
    ``(width/dtheta)^2`` of the reference's. Width 0 is the reference clip
    exactly.
    """
    damped = jnp.where(excess > 0.0, excess, astab * excess)
    return smooth_max(-dtheta, smooth_min(dtheta, damped, width), width)


_surrogate_clipped_excess = surrogate_pair(_clipped_excess, _smooth_clipped_excess)


def _stability_factor(surface_temp, t2, sfp: SurfaceFluxParameters):
    """Stability correction multiplying the neutral density-wind product.

    Driven by the surface-to-air potential temperature excess, clipped to
    +/- ``dtheta``. With ``lscasym`` the stable (negative) side is damped by
    half, so a stable surface suppresses exchange less than an equally
    unstable one enhances it. The clip keeps its hard value;
    ``stability_smoothing`` > 0 [K] gives it the derivative of a smooth
    clip (:func:`_smooth_clipped_excess`).
    """
    astab = jnp.where(sfp.lscasym, 0.5, 1.0)
    rdth = sfp.fstab / sfp.dtheta
    dth = _surrogate_clipped_excess(
        surface_temp - t2, sfp.dtheta, astab, sfp.stability_smoothing)
    return 1.0 + dth * rdth


def _near_surface_humidity(t_near, psa, rh_bottom, q_bottom, sfp: SurfaceFluxParameters):
    """Near-surface specific humidity [g/kg].

    ``fhum0`` blends between extrapolating at constant relative humidity
    (1) and holding the lowest-level specific humidity (0). The blend sits
    behind a ``cond`` rather than a ``where`` because ``fhum0`` defaults to
    0: the saturation calculation is then never evaluated, and — more to the
    point — its derivative never enters a reverse-mode pass, where a column
    driving ``get_qsat`` toward its singular denominator would contribute
    ``0 * inf`` to the gradient of the whole model.

    The blend is pinned to ``q_bottom``'s dtype, which the other branch
    returns unchanged. Under ``jax_enable_x64`` with a float32 state (the
    pySES backend's split) ``SpeedyCoords``' vertical tables are float64, so
    the extrapolated ``t_near`` is too, and without the pin ``lax.cond``
    rejects the two branches' differing dtypes.
    """
    return jax.lax.cond(
        sfp.fhum0 > 0.0,
        lambda _: cast_like(
            sfp.fhum0 * rel_hum_to_spec_hum(t_near, psa, 1.0, rh_bottom)[0]
            + (1.0 - sfp.fhum0) * q_bottom, q_bottom),
        lambda _: q_bottom,
        operand=None,
    )


def _land_fluxes(
    air: NearSurfaceAir,
    sfp: SurfaceFluxParameters,
    forcing: ForcingData,
    terrain: TerrainData,
    physics_data: PhysicsData,
    esbc,
    rsds,
    rlds,
    stl_am,
) -> tuple[SurfaceTypeFluxes, jnp.ndarray]:
    """Land fluxes and the skin temperature they are evaluated at.

    ``stl_am`` is the land (soil) temperature the fluxes see: the prescribed
    climatology ``forcing.stl_am``, plus the slab anomaly when the slab land
    runs (:func:`step_slab_land`).
    """
    snowc = physics_data.mod_radcon.snowc
    alb_l = physics_data.mod_radcon.alb_l

    # Effective skin temperature: the daytime skin excess over the prescribed
    # land temperature, scaled by absorbed shortwave. Compensates for the
    # non-linearity of the heat/moisture fluxes within the averaging period.
    tskin = (stl_am + sfp.ctday * jnp.sqrt(physics_data.speedy_coords.coa)
             * rsds * (1.0 - alb_l) * air.psa)

    rho_wind = air.rho_wind * _stability_factor(tskin, air.t2_land, sfp)

    # Momentum drag over land takes the neutral density-wind product (no
    # stability correction) but is enhanced over orography; heat and moisture
    # exchange use the stability-corrected one. The stress acts on the lowest
    # level wind, while the density-wind product carries the fwind0-scaled
    # near-surface wind and the gustiness floor.
    forog = get_orog_land_sfc_drag(terrain.phis0, sfp.hdrag)
    cdldv = sfp.cdl * air.rho_wind * forog
    ustr = -cdldv * air.u_bottom
    vstr = -cdldv * air.v_bottom

    chlcp = sfp.chl * c.cpd
    shf = chlcp * rho_wind * (tskin - air.t_land)

    qsat_skin = get_qsat(tskin, air.psa, 1.0)

    # The soil-moisture-limited evaporation onset is a hinge that zeroes
    # every gradient through dry land columns (and gates the d(Evap)/d(Tskin)
    # term in the energy balance below on the same hard condition). The
    # value is the hard maximum; evap_smoothing > 0 [g/kg] gives it the
    # derivative of a softplus of that half-width.
    # Whole-land availability: ``soilw_am`` describes the non-glacier land
    # and the glacier share evaporates at the potential rate
    # (``jcm.forcing.land_wetness``, the same combination the ECHAM path
    # uses). No glacier map (the T30 climatology) leaves ``soilw_am``.
    wetness = land_wetness(forcing.soilw_am,
                           getattr(forcing, "glacier_fraction", None))
    evap_excess = wetness * qsat_skin - air.q_land
    evap = sfp.chl * rho_wind * surrogate_pos(evap_excess, sfp.evap_smoothing)

    tsk3 = tskin ** 3.0
    drls = 4.0 * esbc * tsk3
    rlus = esbc * tsk3 * tskin
    hfluxn = rsds * (1.0 - alb_l) + rlds - (rlus + shf + alhc * evap)

    def skin_energy_balance(operand):
        """Redefine the skin temperature so the surface energy budget closes.

        One Newton step on the residual ``hfluxn``, treating the emission,
        sensible and latent terms as locally linear in the skin temperature.
        ``hfluxn`` then becomes the conductive flux into the soil below the
        skin, which is what drives the land reservoir.
        """
        tskin, shf, evap, rlus, hfluxn = operand

        clamb = sfp.clambda + snowc * (sfp.clambsn - sfp.clambda)
        residual = hfluxn - clamb * (tskin - stl_am)

        # d(Evap)/d(Tskin) for a 1-degree increment. The activity weight is
        # the hard evap > 0 mask, with the derivative of the sigmoid that is
        # the analytic slope of the evaporation hinge's softplus surrogate
        # above, so the two carry the same derivative.
        evap_gate = surrogate_gate(evap_excess, 0.0, sfp.evap_smoothing)
        dqsat = evap_gate * wetness * (
            get_qsat(tskin + 1.0, air.psa, 1.0) - qsat_skin)

        dtskin = residual / (
            clamb + drls + sfp.chl * rho_wind * (c.cpd + alhc * dqsat))
        tskin = tskin + dtskin

        return (
            tskin,
            shf + chlcp * rho_wind * dtskin,
            evap + sfp.chl * rho_wind * dqsat * dtskin,
            rlus + drls * dtskin,
            clamb * (tskin - stl_am),
        )

    tskin, shf, evap, rlus, hfluxn = jax.lax.cond(
        sfp.lskineb,
        skin_energy_balance,
        lambda operand: operand,
        operand=(tskin, shf, evap, rlus, hfluxn),
    )

    return SurfaceTypeFluxes(ustr, vstr, shf, evap, rlus, hfluxn), tskin


def _sea_fluxes(
    air: NearSurfaceAir,
    sfp: SurfaceFluxParameters,
    forcing: ForcingData,
    physics_data: PhysicsData,
    esbc,
    rsds,
    rlds,
    alb_ice,
) -> tuple[SurfaceTypeFluxes, jnp.ndarray]:
    """Sea fluxes and the ice-weighted temperature they are evaluated at.

    The sea tile mixes open water at the prescribed SST with sea ice at
    ``forcing.sea_ice_temperature`` (or, when that is ``None``, the surface
    energy balance's ice temperature with ``lice_balance``, else the SST capped
    at the saline freezing point), area-weighted by ``forcing.sice_am`` into a single
    effective sea-surface temperature (see the module docstring). Returning
    that temperature lets the caller publish ``tsfc``/``tskin`` over sea
    consistently with the ``rlus`` emitted here.
    """
    sst = forcing.sea_surface_temperature
    alb_s = physics_data.mod_radcon.alb_s

    # Ice-surface temperature: the prescribed field when the forcing carries
    # one (it always wins), else the surface energy balance of the ice when
    # ``lice_balance`` is on, else the SST capped at the saline freezing point
    # sstfr (SPEEDY's constant), which is also the balance's first guess and
    # the temperature of the water under the ice. ``None`` is static pytree
    # structure, so the first choice is a trace-time one, not a traced branch.
    if forcing.sea_ice_temperature is not None:
        t_ice = forcing.sea_ice_temperature
    else:
        t_ice = jnp.minimum(sst, SEA_ICE_FREEZING_TEMPERATURE)
        t_ice = jax.lax.cond(
            sfp.lice_balance,
            lambda t0: _ice_surface_temperature(
                air, sfp, rsds, rlds, esbc, alb_ice, t0).astype(t0.dtype),
            lambda t0: t0,
            t_ice)

    # Ice-weighted effective sea-surface temperature (SPEEDY sea_model.f90).
    sice = jnp.clip(forcing.sice_am, 0.0, 1.0)
    tsea = sst + sice * (t_ice - sst)

    rho_wind = air.rho_wind * _stability_factor(tsea, air.t2_sea, sfp)

    cdsdv = sfp.cds * rho_wind
    ustr = -cdsdv * air.u_bottom
    vstr = -cdsdv * air.v_bottom

    shf = sfp.chs * c.cpd * rho_wind * (tsea - air.t_sea)

    qsat_sea = get_qsat(tsea, air.psa, 1.0)
    evap = sfp.chs * rho_wind * (qsat_sea - air.q_sea)

    rlus = esbc * tsea ** 4.0
    hfluxn = rsds * (1.0 - alb_s) + rlds - (rlus + shf + alhc * evap)

    return SurfaceTypeFluxes(ustr, vstr, shf, evap, rlus, hfluxn), tsea


def _extrapolate_to_surface(
    state: PhysicsState,
    physics_data: PhysicsData,
    sfp: SurfaceFluxParameters,
    terrain: TerrainData,
) -> tuple[NearSurfaceAir, jnp.ndarray]:
    """Extrapolate the lowest model level down to the surface layer.

    Returns the near-surface air properties and the merged near-surface
    temperature ``t0`` (also used for the near-surface density).
    """
    psa = state.normalized_surface_pressure
    ta = state.temperature
    phi0 = terrain.orog * c.grav
    sigl = physics_data.speedy_coords.sigl
    kx = ta.shape[0]

    u_bottom, v_bottom = state.u_wind[-1], state.v_wind[-1]
    u_wind = sfp.fwind0 * u_bottom
    v_wind = sfp.fwind0 * v_bottom

    ta_ref = interp_to_sigma(ta, physics_data.speedy_coords.fsg, PBL_TOP_SIGMA)
    dt1_fac = (jnp.log(0.99) - sigl[kx - 1]) / (sigl[kx - 1] - jnp.log(PBL_TOP_SIGMA))
    dt1 = dt1_fac * (ta[-1] - ta_ref)

    # Actual-lapse-rate extrapolation; the sea variant continues down to z=0.
    t1_land = ta[-1] + dt1
    t1_sea = t1_land - phi0 * dt1 / (c.rd * 288.0 * sigl[kx - 1])

    # Dry-adiabatic extrapolation.
    rcp = 1.0 / c.cpd
    t2_sea = ta[-1] + rcp * state.geopotential[-1]
    t2_land = t2_sea - rcp * phi0

    # Blend the two extrapolations, but only where the near-surface layer is
    # statically unstable; in a stable layer the lowest-level temperature is
    # carried down unchanged.
    unstable = ta[-1] > ta_ref
    blend = lambda t1, t2: jnp.where(
        unstable, sfp.ftemp0 * t1 + (1.0 - sfp.ftemp0) * t2, ta[-1])
    t1_land, t1_sea = blend(t1_land, t2_land), blend(t1_sea, t2_sea)

    t0 = t1_sea + terrain.fmask * (t1_land - t1_sea)
    rho_wind = ((c.p0 * psa / (c.rd * t0))
                * jnp.sqrt(u_wind ** 2 + v_wind ** 2 + sfp.vgust ** 2))

    rh_bottom = physics_data.humidity.rh[-1]
    q_bottom = state.specific_humidity[-1]
    air = NearSurfaceAir(
        psa=psa, u_wind=u_wind, v_wind=v_wind,
        u_bottom=u_bottom, v_bottom=v_bottom,
        t_land=t1_land, t_sea=t1_sea,
        t2_land=t2_land, t2_sea=t2_sea,
        q_land=_near_surface_humidity(t1_land, psa, rh_bottom, q_bottom, sfp),
        q_sea=_near_surface_humidity(t1_sea, psa, rh_bottom, q_bottom, sfp),
        rho_wind=rho_wind,
    )
    return air, t0


@jit
def get_surface_fluxes(
    state: PhysicsState,
    physics_data: PhysicsData,
    parameters: Parameters,
    forcing: ForcingData,
    terrain: TerrainData,
    prescribed: PrescribedFluxes | None = None,
    land_params: LandModelParameters | None = None,
) -> tuple[PhysicsTendency, PhysicsData]:
    """Surface fluxes and the tendencies they impose on the lowest level.

    :func:`get_surface_fluxes_by_type` without the per-type fluxes; see it
    for the arguments.
    """
    tendencies, physics_data, _ = get_surface_fluxes_by_type(
        state, physics_data, parameters, forcing, terrain,
        prescribed=prescribed, land_params=land_params)
    return tendencies, physics_data


@jit
def get_surface_fluxes_by_type(
    state: PhysicsState,
    physics_data: PhysicsData,
    parameters: Parameters,
    forcing: ForcingData,
    terrain: TerrainData,
    prescribed: PrescribedFluxes | None = None,
    land_params: LandModelParameters | None = None,
) -> tuple[PhysicsTendency, PhysicsData, SurfaceFluxesByType | None]:
    """Surface fluxes, their lowest-level tendencies and the per-type fluxes.

    Args:
        state: Atmospheric state; the lowest level supplies the bulk-formula
            air properties.
        physics_data: Diagnostics; reads ``shortwave_rad.rsds``,
            ``surface_flux.rlds``, ``humidity.rh``, ``mod_radcon`` albedos and
            snow cover, and ``speedy_coords``.
        parameters: SPEEDY parameters; ``surface_flux`` and ``mod_radcon``.
        forcing: Boundary conditions; open-water sea-surface temperature,
            sea-ice fraction ``sice_am`` (blended into the effective sea
            temperature), land surface temperature ``stl_am`` and soil
            wetness ``soilw_am``.
        terrain: Orography, land fraction ``fmask``, and ``lfluxland``.
        prescribed: Optional externally computed turbulent fluxes
            (jax-gcm#301, coupling-contract units/signs — see
            :class:`PrescribedFluxes`). When given, they REPLACE the bulk
            formulae's merged grid-mean stress, sensible heat and
            evaporation — land and sea alike — while the radiative and
            skin-temperature bookkeeping stays interactive; ``hfluxn`` is
            re-closed against the prescribed turbulent fluxes so the
            published surface energy budget stays exact.
        land_params: SPEEDY's slab land (``land_model.f90``), or ``None`` for the
            prescribed land, whose temperature is the climatology
            ``forcing.stl_am``. With it the land tile sees ``stl_am`` plus the
            carried anomaly ``physics_data.land_model.stl_anom``, and the
            anomaly is stepped with this step's land-tile net heat flux
            (:func:`step_slab_land`).

    Returns:
        The wind, temperature and humidity tendencies applied to the lowest
        model level; ``physics_data`` with ``surface_flux`` updated; and the
        sea and land fluxes the grid mean was merged from
        (:class:`SurfaceFluxesByType`). In forced mode the last is ``None``:
        the delivered fluxes are then the coupler's grid means, which no
        per-type split reproduces.

    """
    sfp = parameters.surface_flux
    esbc = parameters.mod_radcon.emisfc * c.sbc
    rsds = physics_data.shortwave_rad.rsds
    rlds = physics_data.surface_flux.rlds
    fmask = terrain.fmask

    air, t0 = _extrapolate_to_surface(state, physics_data, sfp, terrain)

    # Skipping the land branch entirely (rather than masking it) keeps
    # aquaplanet runs free of the land forcing fields, which are absent there.
    # The zero branch is built from the shapes and dtypes the land branch
    # would produce: those follow the land forcing, which a caller may hand
    # us at a different precision from the state, and lax.cond requires the
    # two branches to agree exactly.
    # The land temperature the land tile sees: SPEEDY's prescribed
    # climatology, or the slab land's (land_model.f90: ``stl_am = stl_lm``),
    # i.e. that climatology plus the carried anomaly.
    stl_land = forcing.stl_am
    if land_params is not None:
        stl_land = stl_land + physics_data.land_model.stl_anom.astype(stl_land.dtype)
    land_fluxes = lambda: _land_fluxes(
        air, sfp, forcing, terrain, physics_data, esbc, rsds, rlds, stl_land)
    no_land = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype),
                           jax.eval_shape(land_fluxes))
    land, tskin = jax.lax.cond(
        terrain.lfluxland, lambda _: land_fluxes(), lambda _: no_land, operand=None,
    )
    sea, tsea = _sea_fluxes(air, sfp, forcing, physics_data, esbc, rsds, rlds,
                            parameters.mod_radcon.albice)

    merged = jax.tree.map(lambda over_land, over_sea:
                          over_sea + fmask * (over_land - over_sea), land, sea)

    if prescribed is not None:
        # Forced mode (#301): the coupler's turbulent fluxes replace the
        # bulk-formula grid means at the SAME seam the interactive values
        # occupy, so everything downstream — the bottom-level tendencies
        # below, the published ``surface_flux`` diagnostics, the upward-LW
        # term — sees prescribed and interactive fluxes through one code
        # path. Contract -> SPEEDY conversions: evaporation kg -> g/m2/s;
        # stress flips from "into the surface" (contract, positive down)
        # to SPEEDY's "on the atmosphere". ``hfluxn`` is re-closed by
        # swapping the turbulent terms of its energy budget
        # (hfluxn = R_net - shf - alhc*evap, radiative part untouched), so
        # the published net heat flux stays exactly consistent with what
        # the surface medium now receives.
        shf_new = prescribed.sensible_heat_flux
        evap_new = prescribed.evaporation * 1000.0
        merged = SurfaceTypeFluxes(
            ustr=-prescribed.stress_u,
            vstr=-prescribed.stress_v,
            shf=shf_new,
            evap=evap_new,
            rlus=merged.rlus,
            hfluxn=(merged.hfluxn + (merged.shf - shf_new)
                    + alhc * (merged.evap - evap_new)),
        )

    # ``tsea`` is the ice-weighted sea-surface temperature the sea fluxes were
    # evaluated at (open water blended with sea ice); publishing tsfc/tskin
    # from it keeps them consistent with the emitted ``rlus`` and with the
    # temperature the longwave scheme reads back as ``tsfc``.
    if land_params is not None:
        # Land-tile flux, not the land/sea merge: the slab is driven by
        # hfluxn(:,:,1), the land component (land_model.f90). In forced
        # mode the land receives the coupler's grid-mean turbulent fluxes,
        # so the land tile's budget is re-closed against them exactly as the
        # merged one is above.
        hfluxn_land = land.hfluxn
        if prescribed is not None:
            hfluxn_land = (hfluxn_land + (land.shf - merged.shf)
                           + alhc * (land.evap - merged.evap))
        # A forcing without a background albedo (an aquaplanet's) has no land
        # ice to tell apart; its land fraction is zero, which holds the anomaly
        # at zero anyway.
        alb0 = forcing.alb0 if forcing.alb0 is not None else jnp.zeros_like(fmask)
        stl_anom = step_slab_land(
            physics_data.land_model.stl_anom, hfluxn_land, fmask, alb0,
            physics_data.dt_seconds, land_params)
        physics_data = physics_data.copy(
            land_model=physics_data.land_model.copy(stl_anom=stl_anom))
    surface_flux_out = physics_data.surface_flux.copy(
        ustr=merged.ustr, vstr=merged.vstr, shf=merged.shf, evap=merged.evap,
        rlus=merged.rlus, hfluxn=merged.hfluxn,
        tsfc=tsea + fmask * (stl_land - tsea),
        tskin=tsea + fmask * (tskin - tsea),
        u0=air.u_wind, v0=air.v_wind, t0=t0,
        q0=air.q_sea + fmask * (air.q_land - air.q_sea),
    )
    physics_data = physics_data.copy(surface_flux=surface_flux_out)
    by_type = None if prescribed is not None else SurfaceFluxesByType(
        sea=sea._replace(t_air=air.t_sea, q_air=air.q_sea),
        land=land._replace(t_air=air.t_land, q_air=air.q_land))

    # Tendencies on the lowest level (physics.f90:197-205). Each increment
    # is cast to its field's dtype explicitly: ``grdsig``/``grdscp`` are
    # float64 under jax_enable_x64 with float32 physics (the pySES split),
    # and a scatter that narrows implicitly is deprecated in JAX (#797).
    rps = 1.0 / state.normalized_surface_pressure
    grdsig = physics_data.speedy_coords.grdsig[-1]
    grdscp = physics_data.speedy_coords.grdscp[-1]
    lowest = lambda field, increment: jnp.zeros_like(field).at[-1].add(
        increment.astype(field.dtype))
    du = merged.ustr * rps * grdsig
    dv = merged.vstr * rps * grdsig
    physics_tendencies = PhysicsTendency(
        lowest(state.u_wind, du),
        lowest(state.v_wind, dv),
        lowest(state.temperature, merged.shf * rps * grdscp
               + drag_heating(state.u_wind[-1], state.v_wind[-1], du, dv,
                              physics_data.dt_seconds)),
        lowest(state.specific_humidity, merged.evap * rps * grdsig),
    )

    return physics_tendencies, physics_data, by_type


def drag_heating(u, v, du, dv, dt_seconds):
    """Heating [K/s] that returns the surface drag's kinetic-energy loss.

    SPEEDY's ``suflux.f90`` removes momentum from the lowest level and does
    not return the kinetic energy it destroys, so the atmosphere loses that
    energy without heating (about 1.4 W m-2 global mean at T31). jcm returns
    it as heat in the same layer, as ECHAM's vertical diffusion does with its
    dissipation (``vdiff.f90``'s ``zdis``, ported in
    :mod:`jcm.physics.vertical_diffusion.tte_tke.vertical_diffusion`): a
    deliberate deviation from SPEEDY for energy conservation
    (docs/source/science/surface.md).

    The loss is the exact one of the forward-Euler update the wind receives,
    ``(|v + dt dv|^2 - |v|^2) / 2 = dt (v + dt dv / 2) . dv``, so the
    layer's ``c_p T + K`` is unchanged by the drag to round-off. Every array
    broadcasts against the others (one level, any horizontal shape).

    Args:
        u, v: Wind of the lowest level [m/s].
        du, dv: Drag tendency of that wind [m/s2].
        dt_seconds: Physics time step [s].

    """
    dissipation = (u + 0.5 * dt_seconds * du) * du + (v + 0.5 * dt_seconds * dv) * dv
    return -dissipation / c.cpd


def step_slab_land(stl_anom, hfluxn_land, fmask, alb0, dt_seconds,
                   land_params: LandModelParameters):
    """One step of SPEEDY's slab land (``land_model.f90::run_land_model``).

    The anomaly ``T'`` of the land slab from the prescribed climatology obeys
    ``C dT'/dt = hfluxn_land - C T'/tdland``; it is stepped as the reference
    steps it, explicit in the flux and implicit in the relaxation,

        T'_new = cdland * (T' + dt/C * hfluxn_land),  cdland = tdland/(tdland + dt),

    with ``dt`` the physics step and ``tdland`` in days, as ``land_model.f90``
    states them ("dissipation time (days)", ``run_land_model`` "integrates ...
    for one day"). speedy.f90 calls the coupler every 40-minute atmospheric
    step, with ``rhcapl = delt/hcapl`` consistent with that step but
    ``cdland = tdland/(1 + tdland)`` still in units of the call, so there the
    40 "days" relax in 40 steps (27 hours) and the land is all but held at the
    climatology; jcm integrates the stated equation with a consistent ``dt``.
    ``C`` is the soil slab's heat capacity, or the
    land-ice slab's where the background albedo is at or above
    ``albice_threshold`` (the reference's ice-sheet test ``alb0 >= 0.4``).
    Where the land fraction is below ``flandmin`` the anomaly is held at zero
    (the reference's domain mask ``dmask``): there the land keeps the
    climatology. Explicit stepping is stable by a wide margin -- the surface
    flux changes by ~20 W/m2 per K against ``C/dt`` ~ 1400 W/m2/K for the
    1 m soil at a 30-minute step.
    """
    dt = jnp.asarray(dt_seconds, stl_anom.dtype)
    lp = land_params
    capacity = jnp.where(alb0 < lp.albice_threshold,
                         lp.depth_soil * lp.hcap_soil,
                         lp.depth_lice * lp.hcap_lice)
    tau = lp.tdland * 86400.0
    # tau / (tau + dt) without inf/inf for a free slab (tdland = inf).
    cdland = 1.0 / (1.0 + dt / tau)
    dmask = fmask >= lp.flandmin
    new = cdland * (stl_anom + dt / capacity * hfluxn_land)
    return jnp.where(dmask, new, 0.0).astype(stl_anom.dtype)


@jit
def get_orog_land_sfc_drag(phis0, hdrag):
    """Orographic enhancement of the land momentum drag coefficient.

    Args:
        phis0: Surface geopotential [m2/s2].
        hdrag: Height scale of the correction [m].

    Returns:
        Multiplicative factor >= 1 on the land drag coefficient.

    """
    rhdrag = 1 / (c.grav * hdrag)

    return 1.0 + rhdrag * (1.0 - jnp.exp(-jnp.maximum(phis0, 0.0) * rhdrag))
