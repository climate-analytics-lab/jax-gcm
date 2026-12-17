"""Main vertical diffusion scheme for ECHAM physics.

This module provides the main interface for vertical diffusion and boundary layer
physics, integrating turbulence coefficient calculations with the matrix solver.
"""

import functools
import logging

import jax
import jax.numpy as jnp
import numpy as np
from typing import Tuple

import jcm.constants as c
from jcm.forcing import land_snow_cover
from jcm.physics.surface.echam import albedo as albedo_scheme
from jcm.physics.surface.echam.albedo import EchamSurfaceAlbedoParameters
from jcm.physics.surface.echam.sea_ice_temperature import (
    SeaIceTemperatureParameters,
    carried_ice_temperature,
    ice_thickness,
    update_ice_surface_temperature,
)
from jcm.physics.surface.echam.ocean import compute_ocean_roughness
from jcm.physics.thermodynamics import (
    saturation_specific_humidity,
    saturation_specific_humidity_and_derivative,
)
from jcm.physics.thermodynamics import jsbach_surface_humidity_boundary
from jcm.physics.surface.slim import slim_land
from jcm.physics.surface.slim.slim_land import SlimParameters
from jcm.physics.surface.slim.slim_term import (
    SLIM_LAND_KEY,
    SlimLandData,
    column_properties as slim_column_properties,
    resolve_state as slim_resolve_state,
)
from jcm.guarded_math import scale_derivative_tree
from .vertical_diffusion_types import (
    VDiffState, VDiffParameters, VDiffTendencies, VDiffDiagnostics,
    LandBalanceInputs, SurfaceTiles, InterfaceConductances, SlimColumnInputs,
)
from .moist_buoyancy import interior_buoyancy_and_shear, richardson_number
from .closure import interior_closure, surface_tke_boundary
from .turbulence_coefficients import compute_turbulence_diagnostics, tile_effective_wind
from .matrix_solver import _surface_air_density, vertical_diffusion_step


@jax.jit
def compute_dry_static_energy(
    temperature: jnp.ndarray,
    geopotential: jnp.ndarray
) -> jnp.ndarray:
    """Compute dry static energy.
    
    Args:
        temperature: Temperature [K]
        geopotential: Geopotential [m²/s²]
        
    Returns:
        Dry static energy [J/kg]

    """
    return c.cpd * temperature + geopotential


@jax.jit
def compute_virtual_temperature(
    temperature: jnp.ndarray,
    qv: jnp.ndarray
) -> jnp.ndarray:
    """Compute virtual temperature.
    
    Args:
        temperature: Temperature [K]
        qv: Water vapor mixing ratio [kg/kg]
        
    Returns:
        Virtual temperature [K]

    """
    return temperature * (1.0 + 0.608 * qv)


def _default_sublimation_fraction(like: jnp.ndarray) -> jnp.ndarray:
    """Sublimating share per tile when none is given: the sea-ice tile only.

    Tile index 1 is sea ice in the water/ice/land ordering this package
    uses throughout; a single-tile state has no ice tile.
    """
    out = jnp.zeros_like(like)
    return out.at[:, 1].set(1.0) if like.shape[1] > 1 else out


@jax.jit
def prepare_vertical_diffusion_state(
    u: jnp.ndarray,
    v: jnp.ndarray,
    temperature: jnp.ndarray,
    qv: jnp.ndarray,
    qc: jnp.ndarray,
    qi: jnp.ndarray,
    cloud_fraction: jnp.ndarray,
    pressure_full: jnp.ndarray,
    pressure_half: jnp.ndarray,
    geopotential: jnp.ndarray,
    height_full: jnp.ndarray,
    height_half: jnp.ndarray,
    surface_temperature: jnp.ndarray,
    surface_fraction: jnp.ndarray,
    roughness_length: jnp.ndarray,
    ocean_u: jnp.ndarray,
    ocean_v: jnp.ndarray,
    tke: jnp.ndarray,
    thv_variance: jnp.ndarray,
    roughness_heat: jnp.ndarray = None,
    surface_wetness: jnp.ndarray = None,
    surface_sublimation_fraction: jnp.ndarray = None,
    surface_cair: jnp.ndarray = None,
    surface_csat: jnp.ndarray = None,
    friction_velocity: jnp.ndarray = None,
    coriolis: jnp.ndarray = None,
) -> VDiffState:
    """Prepare the vertical diffusion state from input variables.

    Args:
        u: Zonal wind [m/s] (ncol, nlev)
        v: Meridional wind [m/s] (ncol, nlev)
        temperature: Temperature [K] (ncol, nlev)
        qv: Water vapor mixing ratio [kg/kg] (ncol, nlev)
        qc: Cloud water mixing ratio [kg/kg] (ncol, nlev)
        qi: Cloud ice mixing ratio [kg/kg] (ncol, nlev)
        cloud_fraction: Cloud cover [-] (ncol, nlev), ECHAM's ``paclc``
        pressure_full: Full level pressure [Pa] (ncol, nlev)
        pressure_half: Half level pressure [Pa] (ncol, nlev+1)
        geopotential: Geopotential [m²/s²] (ncol, nlev)
        height_full: Full level height [m] (ncol, nlev)
        height_half: Half level height [m] (ncol, nlev+1)
        surface_temperature: Surface temperature [K] (ncol, nsfc_type)
        surface_fraction: Surface type fraction [-] (ncol, nsfc_type)
        roughness_length: Momentum roughness z0m [m] (ncol, nsfc_type)
        ocean_u: Ocean u-velocity [m/s] (ncol,)
        ocean_v: Ocean v-velocity [m/s] (ncol,)
        tke: Turbulent kinetic energy of the interfaces [m²/s²] (ncol, nlev),
            column ``k`` the interface below full level ``k``, the last the
            surface layer (see :class:`VDiffState`).
        thv_variance: Variance of theta_v [K²] (ncol, nlev), as ``tke``.
        roughness_heat: Heat roughness z0h [m] (ncol, nsfc_type). When
            ``None``, defaults to ``0.1·roughness_length`` — a standard
            ratio that's good enough for the original Businger-Dyer
            scheme. The ECHAM-Louis scheme expects per-tile values from
            the boundary forcing; build them at the call site.
        surface_wetness: Effective surface saturation fraction
            (ncol, nsfc_type). When ``None``, defaults to ``1.0`` for
            every tile (open-water / saturated-leaf assumption); the
            ECHAM-Louis scheme uses this to scale land latent flux from
            the JSBACH-equivalent ``cair``.
        surface_sublimation_fraction: Fraction of each tile's potential
            evaporation that sublimates (ncol, nsfc_type), see
            :class:`VDiffState`. When ``None``: 1 for the sea-ice tile
            (index 1 of the water/ice/land ordering) and 0 elsewhere.
        surface_cair, surface_csat: JSBACH's humidity factors per tile
            (ncol, nsfc_type), see :class:`VDiffState`. ``None``: both
            ``surface_wetness``.
        friction_velocity: Previous step's grid-mean u* [m/s] (ncol,), see
            :class:`VDiffState`.
        coriolis: Coriolis parameter [1/s] (ncol,), see :class:`VDiffState`.

    Returns:
        Complete vertical diffusion state

    """
    # Compute air masses
    # dp should be positive (higher pressure - lower pressure)
    dp = jnp.diff(pressure_half, axis=1)  # This gives p[k+1] - p[k], which is positive
    air_mass = dp / c.grav

    if roughness_heat is None:
        roughness_heat = 0.1 * roughness_length
    if surface_wetness is None:
        surface_wetness = jnp.ones_like(roughness_length)
    if surface_sublimation_fraction is None:
        surface_sublimation_fraction = _default_sublimation_fraction(
            roughness_length)
    if surface_cair is None:
        surface_cair = surface_wetness
    if surface_csat is None:
        surface_csat = surface_wetness

    return VDiffState(
        u=u,
        v=v,
        temperature=temperature,
        qv=qv,
        qc=qc,
        qi=qi,
        cloud_fraction=cloud_fraction,
        pressure_full=pressure_full,
        pressure_half=pressure_half,
        geopotential=geopotential,
        air_mass=air_mass,
        surface_temperature=surface_temperature,
        surface_fraction=surface_fraction,
        roughness_length=roughness_length,
        roughness_heat=roughness_heat,
        surface_wetness=surface_wetness,
        height_full=height_full,
        height_half=height_half,
        tke=tke,
        thv_variance=thv_variance,
        ocean_u=ocean_u,
        ocean_v=ocean_v,
        surface_sublimation_fraction=surface_sublimation_fraction,
        surface_cair=surface_cair,
        surface_csat=surface_csat,
        friction_velocity=friction_velocity,
        coriolis=coriolis,
    )


# Fields of ``VDiffState`` that stay differentiated through the live state in
# the interior closure: inputs that carry a parameter's derivative (the
# roughness lengths and wetness) or the surface boundary rather than the
# interior trajectory state.
_LIVE_CLOSURE_INPUTS = frozenset({
    "roughness_length", "roughness_heat", "surface_wetness", "surface_fraction",
    "surface_temperature", "ocean_u", "ocean_v"})


def _scale_interior_state_derivative(state: VDiffState, scale: float) -> VDiffState:
    """``state`` with the derivative of its interior fields weighted by ``scale``."""
    if scale == 1.0:
        return state
    return state._replace(**{
        name: scale_derivative_tree(value, scale)
        for name, value in state._asdict().items()
        if name not in _LIVE_CLOSURE_INPUTS and value is not None})


@functools.partial(jax.jit, static_argnames=("couple_surface",))
def vertical_diffusion_column(
    state: VDiffState,
    params: VDiffParameters,
    dt: float,
    couple_surface: bool = True,
    land: LandBalanceInputs = None,
) -> Tuple[VDiffTendencies, VDiffDiagnostics]:
    """Compute vertical diffusion for a single column.

    By default the implicit solve carries the ECHAM surface exchange: the
    per-tile exchange velocities are computed *before* the matrix step;
    momentum couples through the fraction-weighted Robin bottom row, heat and
    moisture tile by tile through ECHAM's Richtmyer–Morton relations
    (:func:`~.matrix_solver.couple_surface_tiles`), and the delivered surface
    fluxes are diagnosed from the implicit solution (reported == delivered by
    construction — ECHAM's ``pev_vdiff`` identity). With ``land`` given, the
    land tile's skin temperature is solved with the lowest level instead of
    prescribed. Set ``couple_surface=False`` to run the interior-only
    operator with zero-flux (insulating, free-slip) boundaries — used by the
    forced-flux mode and by tests that pin the interior diffusion.

    Args:
        state: Vertical diffusion state
        params: Vertical diffusion parameters
        dt: Time step [s]
        couple_surface: Static flag — include the surface coupling (default).
        land: Inputs of the land skin energy balance, or ``None`` for a
            prescribed land temperature. Its ``saturation_slope`` is filled
            here, at the surface pressure the tiles' saturation uses.

    Returns:
        Tuple of (tendencies, diagnostics)

    """
    ncol, nlev = state.u.shape
    # The interior closure is evaluated on the state it then diffuses, and a
    # multi-step tangent through that feedback has a per-step gain above one,
    # so derivatives of a long run grow although the forward model is stable.
    # The closure therefore sees the trajectory state with its derivative
    # weighted by ``closure_state_derivative_scale`` (0 by default: the closure
    # is differentiated at the frozen state); its parameters keep their
    # derivative, forward values are unchanged, and a scale of 1 is the exact
    # derivative. ``live_state`` is restored after the closure, so the implicit
    # solve and the surface exchange stay differentiated through the live state.
    # The roughnesses and wetness (functions of parameters), the tile geometry
    # and the surface and ocean-current inputs are not trajectory state of the
    # interior and stay live.
    live_state = state
    state = _scale_interior_state_derivative(
        state, params.closure_state_derivative_scale)
    # One moist, cloud-weighted interior buoyancy and squared shear per
    # interface, as ECHAM forms them (``zbuoy``/``zshear``, vdiff.f90
    # l.777-799): the Richardson number and the TKE source of the closure both
    # read these two arrays.
    buoyancy, shear = interior_buoyancy_and_shear(state)
    ri = richardson_number(buoyancy, shear)

    # ECHAM's ``ustarm`` is the previous step's u*; with none (a cold start, or
    # a caller without a carry) it is ECHAM's ``lstart`` value of 1 m/s.
    u_star_prev = state.friction_velocity
    if u_star_prev is None:
        u_star_prev = jnp.ones(ncol, state.u.dtype)
    u_star_prev = jnp.where(u_star_prev > 0.0, u_star_prev, 1.0)
    coriolis = (jnp.zeros(ncol, state.u.dtype) if state.coriolis is None
                else state.coriolis)

    # === ECHAM's closure of the interior interfaces (vdiff.f90 l.730-860) ===
    # PBL extension, mixing length, Louis stability functions, the implicit
    # TKE source and the θ_v-variance budget, and the exchange coefficients of
    # every interior interface. The closure is vertical-on-axis-0; this
    # column's arrays are (ncol, nlev), so they are transposed in and out.
    closure = interior_closure(
        temperature=state.temperature.T, qv=state.qv.T, qc=state.qc.T, qi=state.qi.T,
        pressure_full=state.pressure_full.T, pressure_half=state.pressure_half.T,
        geopotential=state.geopotential.T, buoyancy=buoyancy.T, shear=shear.T,
        ri=ri.T, prev_tke=state.tke.T[:-1], prev_thv_variance=state.thv_variance.T[:-1],
        friction_velocity=u_star_prev, coriolis=coriolis, dt=dt, params=params,
    )
    state = live_state
    zero_row = jnp.zeros((ncol, 1), state.u.dtype)
    km = jnp.concatenate([closure.km.T, zero_row], axis=1)
    kh = jnp.concatenate([closure.kh.T, zero_row], axis=1)

    # Per-tile exchange velocities, computed BEFORE the matrix step so they
    # serve as the implicit solve's surface boundary condition and as the
    # surface layer's TKE boundary condition below.
    diagnostics = compute_turbulence_diagnostics(
        state, params, km, kh, kh,
        boundary_layer_height=closure.pbl.geopotential / c.grav,
        boundary_layer_level=closure.pbl.level,
        richardson_number=ri, mixing_length=closure.mixing_length.T,
    )

    # === The surface layer's row of TKE and θ_v variance ====================
    # ECHAM's surface tiles supply the lowest interface's TKE (Mailhot-Benoit,
    # from u*, the convective velocity scale and zghabl) and its transport
    # coefficients, the box-averaged momentum and heat exchange ``cdum`` and
    # ``cduh`` (vdiff.f90 l.1099-1102); the variance's surface row is that of
    # the lowest interior interface (l.865).
    frac = state.surface_fraction
    rho_s = _surface_air_density(state)
    # Per-tile effective wind (jax-gcm#915): water/ice relative to the ocean
    # current, land absolute — the SAME wind the per-tile exchange
    # coefficients above were built from
    # (``turbulence_coefficients.tile_effective_wind``), not the box's
    # absolute lowest-level wind, since ECHAM's own precalc_ocean/_ice
    # surface-TKE source (``mo_surface_ocean.f90`` l.387-388, 422-457) uses
    # that tile's own (current-relative, for water/ice) ``u*²``.
    u_tile_eff, v_tile_eff = tile_effective_wind(state)
    wind_speed_tile_eff = jnp.sqrt(jnp.maximum(
        u_tile_eff ** 2 + v_tile_eff ** 2, 1.0e-30))
    tke_surface = surface_tke_boundary(
        momentum_exchange=diagnostics.surface_exchange_momentum,
        heat_exchange=diagnostics.surface_exchange_heat,
        wind_speed=wind_speed_tile_eff,
        thv_surface=_tile_virtual_potential_temperature(state),
        thv_air=_lowest_virtual_potential_temperature(state),
        fraction=frac,
        pbl_geopotential=closure.pbl.geopotential,
        lowest_geopotential=closure.geopotential_above_surface[-1],
        params=params,
    )
    g_rho = c.grav * rho_s
    conductances = InterfaceConductances(
        momentum=closure.conductance_momentum.T,
        heat=closure.conductance_heat.T,
        tke=jnp.concatenate(
            [closure.conductance_tke.T,
             (g_rho * jnp.sum(frac * diagnostics.surface_exchange_momentum, axis=1))[:, None]],
            axis=1),
        thv=jnp.concatenate(
            [closure.conductance_thv.T,
             (g_rho * jnp.sum(frac * diagnostics.surface_exchange_heat, axis=1))[:, None]],
            axis=1),
    )
    post_source_tke = jnp.concatenate([closure.tke.T, tke_surface[:, None]], axis=1)
    post_source_thv_var = jnp.concatenate(
        [closure.thv_variance.T, closure.thv_variance.T[:, -1:]], axis=1)

    # The matrix solve transports the post-source TKE and variance (ECHAM's
    # split: the source step is implicit and analytic, the transport a separate
    # implicit solve, l.1235-1300). A shallow copy keeps the caller's state.
    state_for_solver = state._replace(
        tke=post_source_tke, thv_variance=post_source_thv_var,
    )

    if couple_surface:
        # === Surface coupling =================================================
        # Momentum: one fraction-weighted drag against the surface current,
        # ECHAM's box-averaged ``cdum`` (mo_surface.f90:1205-1219).
        # Heat and moisture: tile by tile (richtmyer_land/_ocean/_ice and
        # blend_zq_zt, see couple_surface_tiles). Each tile's moisture flux is
        # ρ·C·(csat·q_s − cair·q̂_K): cair = csat = 1 over water and ice, the
        # JSBACH factors over land. The surface saturation is ECHAM's ``ua``
        # table (Sonntag over ice at and below tmelt, over water above).
        # =====================================================================
        frac = state.surface_fraction
        c_mom = jnp.sum(frac * diagnostics.surface_exchange_momentum, axis=1)
        # The bottom-row momentum Robin target is the ocean current scaled by
        # the NON-LAND fraction (water + sea ice), not by the water fraction
        # alone: ECHAM's own box-averaged momentum row forms its RHS exactly
        # this way, ``zudif(jl,klev) = tpfac2·(pum1(jl,klev) −
        # pocu(jl)·(1−pfrl(jl)))`` (vdiff.f90 l.1355-1358, ``pfrl`` = land
        # fraction) — ECHAM has no separate sea-ice drift velocity in this
        # routine, so the one current it is given (``pocu``/``pocv``) is
        # applied over the whole non-land area. The ROW's structure needs no
        # change for this: ``c_mom`` is still the one fraction-weighted
        # coefficient ECHAM's ``cdum`` is (``mo_surface.f90:1205-1219``),
        # and only the (1 − land_fraction) scaling of the Robin target is
        # new here. What DOES need restructuring is ``c_mom``'s own INPUT:
        # ECHAM's ``precalc_ocean``/``precalc_ice`` build the water/ice
        # tiles' own Richardson number and exchange coefficients from the
        # CURRENT-RELATIVE wind, not the box's absolute one (both routines
        # are called with ``ocean_u``/``ocean_v``; ``precalc_land`` is not)
        # -- see ``turbulence_coefficients.tile_effective_wind``, which
        # feeds ``diagnostics.surface_exchange_momentum`` above. So the
        # water and sea-ice tiles' own contribution to ``c_mom`` is itself
        # current-dependent; only land's is not (jax-gcm#915).
        # ``frac[:, 2]`` would be wrong for a single-tile (water-only) test
        # column: JAX clamps an out-of-bounds static index to the last axis
        # position rather than raising, so with ``nsfc_type == 1`` that
        # would silently read the water tile's OWN fraction (1.0) as "land"
        # and zero the current entirely (Codex review). Land is tile index
        # 2 of the water/ice/land ordering only when it exists.
        land_fraction = frac[:, 2] if frac.shape[1] >= 3 else jnp.zeros_like(frac[:, 0])
        non_land_fraction = 1.0 - land_fraction
        surface_momentum = (c_mom,
                            state.ocean_u * non_land_fraction,
                            state.ocean_v * non_land_fraction)
        cair = state.surface_cair if state.surface_cair is not None else state.surface_wetness
        csat = state.surface_csat if state.surface_csat is not None else state.surface_wetness
        sub = state.surface_sublimation_fraction
        if sub is None:
            sub = _default_sublimation_fraction(frac)
        p_sfc = state.pressure_half[:, -1]
        qsat_tiles = saturation_specific_humidity(
            state.surface_temperature, p_sfc[:, None],
        )
        if land is not None:
            _, dqs = saturation_specific_humidity_and_derivative(
                land.temperature, p_sfc)
            land = land._replace(saturation_slope=dqs)
        surface_tiles = SurfaceTiles(
            fraction=frac,
            exchange_heat=diagnostics.surface_exchange_heat,
            exchange_moisture=diagnostics.surface_exchange_moisture,
            cair=jnp.clip(cair, 0.0, 1.0),
            csat=jnp.clip(csat, 0.0, 1.0),
            temperature=state.surface_temperature,
            saturation_humidity=qsat_tiles,
            sublimation_fraction=sub,
            land=land,
        )
    else:
        surface_momentum = None
        surface_tiles = None

    tendencies, surface_fluxes, land_balance = vertical_diffusion_step(
        state_for_solver, params, conductances, dt,
        surface_momentum=surface_momentum, surface_tiles=surface_tiles,
    )
    # The solver's TKE and variance tendencies are relative to the post-source
    # values it transported; the caller advances the carried (pre-source)
    # values, so both are rebased onto them:
    #   (X_new − X_carried)/dt = (X_post − X_carried)/dt + transport tendency.
    tke_tend_rebased = (
        tendencies.tke_tendency + (post_source_tke - state.tke) / dt
    )
    # ECHAM sets the variance's surface row to the solved row above it
    # (l.1292), so the surface row's tendency carries it there.
    thv_var_new = post_source_thv_var + dt * tendencies.thv_var_tendency
    thv_var_new = thv_var_new.at[:, -1].set(thv_var_new[:, -2])
    thv_var_tend_rebased = (thv_var_new - state.thv_variance) / dt
    tendencies = tendencies._replace(
        tke_tendency=tke_tend_rebased,
        thv_var_tendency=thv_var_tend_rebased,
    )
    # Kinetic energy the momentum diffusion removed, the heat ECHAM's ``zdis``
    # returns to the temperature (l.1418-1432): -Δ(½|u|²) per unit mass,
    # column-integrated as a rate [W/m²] (ECHAM's ``pvdis`` per step).
    u_new = state.u + dt * tendencies.u_tendency
    v_new = state.v + dt * tendencies.v_tendency
    ke_loss = 0.5 * (state.u ** 2 + state.v ** 2 - u_new ** 2 - v_new ** 2)
    diagnostics = diagnostics._replace(
        surface_fluxes=surface_fluxes, land_balance=land_balance,
        kinetic_energy_dissipation=jnp.sum(ke_loss * state.air_mass, axis=1) / dt)

    return tendencies, diagnostics


def _lowest_virtual_potential_temperature(state: VDiffState) -> jnp.ndarray:
    """``ztvir1(klev)``: θ_v of the lowest level, condensate loading included [K]."""
    t = state.temperature[:, -1]
    theta = t * (c.p0 / state.pressure_full[:, -1]) ** (c.rd / c.cpd)
    return theta * (1.0 + c.vtmpc1 * state.qv[:, -1]
                    - (state.qc[:, -1] + state.qi[:, -1]))


def _tile_virtual_potential_temperature(state: VDiffState) -> jnp.ndarray:
    """θ_v of each tile's surface [K] (ncol, nsfc_type).

    ECHAM's ``ztvw``/``ztvi``/``ztvl`` (``precalc_ocean``/``_ice``/``_land``):
    the skin temperature referenced to 1000 hPa from the surface pressure, with
    the tile's surface humidity ``csat·q_s + (1 − cair)·q_a`` (1 over water and
    ice), the same boundary humidity the surface layer's Richardson number uses.
    """
    p_sfc = state.pressure_half[:, -1:]
    t_s = state.surface_temperature
    cair = state.surface_cair if state.surface_cair is not None else state.surface_wetness
    csat = state.surface_csat if state.surface_csat is not None else state.surface_wetness
    q_s = jsbach_surface_humidity_boundary(
        saturation_specific_humidity(t_s, p_sfc), state.qv[:, -1:],
        jnp.clip(cair, 0.0, 1.0), jnp.clip(csat, 0.0, 1.0))
    return t_s * (c.p0 / p_sfc) ** (c.rd / c.cpd) * (1.0 + c.vtmpc1 * q_s)


@jax.jit
def vertical_diffusion_scheme(
    u: jnp.ndarray,
    v: jnp.ndarray,
    temperature: jnp.ndarray,
    qv: jnp.ndarray,
    qc: jnp.ndarray,
    qi: jnp.ndarray,
    cloud_fraction: jnp.ndarray,
    pressure_full: jnp.ndarray,
    pressure_half: jnp.ndarray,
    geopotential: jnp.ndarray,
    height_full: jnp.ndarray,
    height_half: jnp.ndarray,
    surface_temperature: jnp.ndarray,
    surface_fraction: jnp.ndarray,
    roughness_length: jnp.ndarray,
    ocean_u: jnp.ndarray,
    ocean_v: jnp.ndarray,
    tke: jnp.ndarray,
    thv_variance: jnp.ndarray,
    dt: float,
    params: VDiffParameters
) -> Tuple[VDiffTendencies, VDiffDiagnostics]:
    """Run vertical diffusion scheme interface.
    
    Args:
        u: Zonal wind [m/s] (ncol, nlev)
        v: Meridional wind [m/s] (ncol, nlev)
        temperature: Temperature [K] (ncol, nlev)
        qv: Water vapor mixing ratio [kg/kg] (ncol, nlev)
        qc: Cloud water mixing ratio [kg/kg] (ncol, nlev)
        qi: Cloud ice mixing ratio [kg/kg] (ncol, nlev)
        cloud_fraction: Cloud cover [-] (ncol, nlev)
        pressure_full: Full level pressure [Pa] (ncol, nlev)
        pressure_half: Half level pressure [Pa] (ncol, nlev+1)
        geopotential: Geopotential [m²/s²] (ncol, nlev)
        height_full: Full level height [m] (ncol, nlev)
        height_half: Half level height [m] (ncol, nlev+1)
        surface_temperature: Surface temperature [K] (ncol, nsfc_type)
        surface_fraction: Surface type fraction [-] (ncol, nsfc_type)
        roughness_length: Roughness length [m] (ncol, nsfc_type)
        ocean_u: Ocean u-velocity [m/s] (ncol,)
        ocean_v: Ocean v-velocity [m/s] (ncol,)
        tke: Turbulent kinetic energy [m²/s²] (ncol, nlev)
        thv_variance: Variance of theta_v [K²] (ncol, nlev)
        dt: Time step [s]
        params: Vertical diffusion parameters
        
    Returns:
        Tuple of (tendencies, diagnostics)

    """
    # Prepare state
    state = prepare_vertical_diffusion_state(
        u, v, temperature, qv, qc, qi, cloud_fraction,
        pressure_full, pressure_half, geopotential,
        height_full, height_half,
        surface_temperature, surface_fraction, roughness_length,
        ocean_u, ocean_v, tke, thv_variance
    )
    
    # Compute vertical diffusion
    tendencies, diagnostics = vertical_diffusion_column(state, params, dt)
    
    return tendencies, diagnostics


# Vectorized version for multiple columns
vertical_diffusion_scheme_vectorized = jax.vmap(
    vertical_diffusion_scheme,
    in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None),
    out_axes=(0, 0)
)


# ---------------------------------------------------------------------------
# Composable physics term wrapper
# ---------------------------------------------------------------------------

from typing import ClassVar  # noqa: E402

from flax import nnx  # noqa: E402

from jcm.forcing import ForcingData  # noqa: E402
from jcm.physics.diagnostics.moist_air_state import advance_thermo_run  # noqa: E402
from jcm.physics.radiation import SURFACE_OPTICS_KEY  # noqa: E402
from jcm.physics.surface.echam import jsbach_land  # noqa: E402
from jcm.physics.surface.echam.jsbach_land import JsbachLandParameters  # noqa: E402
from jcm.physics.vertical_diffusion.tte_tke.vertical_diffusion_types import (  # noqa: E402
    VerticalDiffusionData,
)
from jcm.physics.physics_term import PhysicsTerm, TracerSpec  # noqa: E402
from jcm.physics.coords_util import column_lat_lon  # noqa: E402
from .closure import INITIAL_THV_SIGMA  # noqa: E402
from jcm.physics_interface import PhysicsState, PhysicsTendency  # noqa: E402
from jcm.terrain import TerrainData  # noqa: E402


_LOGGER = logging.getLogger(__name__)
_LOGGED_NO_SOILW_REL = False


def _upper_layer_fill(forcing: ForcingData):
    """Return the bare soil's upper-layer fill: ``soilw_rel``, else ``soilw_am``.

    ``soilw_rel`` (ERA5 swvl1 over the field capacity of the 0-7 cm layer) is
    the quantity ECHAM6.3's 5-layer soil gives ``calc_relative_humidity_upper``;
    a bundle built before it existed carries only ``soilw_am``, which stands in
    (the two agree within a few per cent in most land boxes).
    ``TteTkeVerticalDiffusion.validate_forcing`` logs the substitution once, on
    the run's own forcing: the build's shape probe has no ``soilw_rel`` either.
    """
    if forcing.soilw_rel is not None:
        return forcing.soilw_rel
    return forcing.soilw_am


def forcing_land_temperature(forcing: ForcingData):
    """Return the land skin temperature a fixed-land-temperature run holds [K].

    A selected control-run skin-temperature archive takes precedence over
    the legacy soil-temperature fallback. Deep soil and prognostic seeds
    remain ``stl_am``.
    """
    if forcing.land_skin_temperature is not None:
        return forcing.land_skin_temperature
    return forcing.stl_am


class TteTkeVerticalDiffusion(PhysicsTerm):
    """TKE-based ECHAM vertical-diffusion / boundary-layer term.

    Wraps :func:`vertical_diffusion_column` (already column-batched, no
    per-column vmap needed). Reads pressure / height diagnostics from
    the moist-air dict, surface temperature / roughness from the legacy
    ``"surface"`` key, sea-ice / land-temp / soil-water from forcing,
    ``fmask`` from terrain. Builds the 3-tile (water/ice/land) per-column
    fractions, temperatures, roughness, and surface wetness inline. The
    water tile's MOMENTUM roughness is itself Charnock-derived
    (``z0 = cchar·u*²/g``, jax-gcm#1118, from the PREVIOUS step's water-tile
    friction velocity — see the comment at the ``roughness`` assignment
    below), and its HEAT roughness is then the ECHAM kB⁻¹ relationship
    ``exp(2 - 86.276 z0^0.375)`` of that same (now wind-dependent) value. The
    ice stays a fixed constant, as ECHAM's ``update_z0_ice`` keeps it. The
    prescribed land tile keeps a 1 cm constant, which is not ECHAM's (JSBACH's
    land roughness is vegetation plus orography, ~0.1-2 m); the SLIM land
    (``land_model="slim"``) takes SLIM's ``z0m = 0.1·h``, ``z0h = 0.1·z0m`` of
    the prescribed vegetation height.

    Owns the whole turbulent column, ECHAM-style: the per-tile exchange
    velocities are computed before the implicit solve and enter it as the
    bottom-row surface Robin boundary condition for u/v/T/qv, so the term's
    tendencies carry the surface fluxes (drag, sensible/latent heat,
    evaporation) as well as the interior mixing. The delivered fluxes are
    diagnosed from the implicit solution (reported == delivered ==
    column-integrated tendency, the ECHAM ``pev_vdiff`` identity) and
    exported as ``surface_evaporation`` / ``surface_sensible_heat`` /
    ``surface_latent_heat`` / ``surface_stress_u/v``, which the downstream
    ``EchamSurface`` term republishes as the public ``"surface"`` fluxes.

    The land tile is JSBACH's prescribed-moisture land (#979;
    :mod:`jcm.physics.surface.echam.jsbach_land`): its moisture flux carries
    JSBACH's humidity factors ``cair``/``csat``, and its skin temperature
    (``surface.land_surface_temperature``, carried) is solved with the lowest
    level from the land energy balance against the prescribed soil
    temperature ``stl_am``. The term writes the land tile's balance and
    factors onto the ``"surface"`` diagnostics.

    Reads the previous-step TKE from
    ``diagnostics["vertical_diffusion"].tke`` and writes the updated
    TKE / km / kh / surface exchange coefs / delivered surface fluxes /
    PBL height / friction_velocity back to the public
    ``"vertical_diffusion"`` key. TKE and the θ_v variance are floored at
    ECHAM's ``ztkemin`` (``VDiffParameters.totte_min``, 1e-10), and the
    exchange coefficients are ECHAM's, with no clip (:mod:`.closure`).
    """

    name: ClassVar[str] = "tte_tke_vertical_diffusion"
    category: ClassVar[str] = "vertical_diffusion"
    # ``vertical_diffusion`` is read for the previous step's TKE — that
    # comes from prev_physics_data, not a same-step upstream term, so it
    # is intentionally not in ``requires``.
    # ``clouds`` is the cloud cover that weights the saturated buoyancy of the
    # interior stability and of the lowest level (ECHAM's ``paclc`` from
    # ``cover``, diagnosed before ``vdiff`` within the step): required, so a
    # stack without a cover term is rejected at composition instead of mixing
    # every cloudy layer on its dry stability.
    requires: ClassVar[tuple[str, ...]] = (
        "pressure_full", "pressure_half",
        "height_full", "height_half",
        "surface", "clouds",
    )
    provides: ClassVar[tuple[str, ...]] = ("vertical_diffusion", "surface")
    # The structural shape comes from the declarative slot; TKE and the
    # variance stay zero (a cold start), and :meth:`initial_carry_state` below
    # seeds ``thv_sigma`` and the water tile's friction velocity.
    carry_slots: ClassVar[dict[str, type]] = {
        "vertical_diffusion": VerticalDiffusionData,
    }
    # The fields kept on ECHAM's interfaces (``closure.py``) are saved on the
    # ``level`` axis with one row per full level, the row of the interface
    # below it; the lowest level's row is the surface layer's. Stated on the
    # variables so a reader of the output does not take them for full-level
    # values.
    _INTERFACE_ROWS = (
        "Saved on the full-level axis, one row per level: the value of the "
        "interface below that level (between it and the level beneath, "
        "towards the surface, as ECHAM keeps it). The lowest level's row "
        "(index 0 of the surface-first output) is the surface layer's {}.")
    output_attrs: ClassVar[dict[str, dict[str, str]]] = {
        "vertical_diffusion.tke": {
            "units": "m2 s-2",
            "long_name": "turbulent kinetic energy on the interface below each level",
            "comment": _INTERFACE_ROWS.format(
                "TKE (Mailhot-Benoit, ECHAM's tkevn)"),
        },
        "vertical_diffusion.thv_variance": {
            "units": "K2",
            "long_name": ("variance of the virtual potential temperature on "
                          "the interface below each level"),
            "comment": _INTERFACE_ROWS.format(
                "row, which repeats the lowest interior interface's value "
                "(vdiff.f90 l.865)"),
        },
        "vertical_diffusion.km": {
            "units": "m2 s-1",
            "long_name": ("turbulent exchange coefficient of momentum on the "
                          "interface below each level"),
            "comment": _INTERFACE_ROWS.format(
                "row, which is 0 (the surface exchange is "
                "surface_exchange_momentum)"),
        },
        "vertical_diffusion.kh": {
            "units": "m2 s-1",
            "long_name": ("turbulent exchange coefficient of heat on the "
                          "interface below each level"),
            "comment": _INTERFACE_ROWS.format(
                "row, which is 0 (the surface exchange is "
                "surface_exchange_heat)"),
        },
        "vertical_diffusion.pbl_height": {
            "units": "m",
            "long_name": "boundary-layer extension height (ECHAM zghabl/g)",
            "comment": (
                "Height above the surface of the boundary-layer extension "
                "level ihpbl: the higher of the dynamic height 0.3 u*/f and "
                "the level below which the dry static energy exceeds its "
                "surface value, capped at 50000 m2 s-2 of geopotential "
                "(vdiff.f90 l.730-765). It is the depth over which the "
                "Blackadar mixing length applies, not a diagnosed inversion "
                "height; the TTE-TKE closure reads it as a level index."),
        },
        "vertical_diffusion.pbl_level": {
            "units": "1",
            "long_name": ("boundary-layer extension level index on the "
                          "top-first physics axis (0 = model top; ECHAM ihpbl)"),
            "comment": (
                "The full level pbl_height was diagnosed at. Unlike "
                "pbl_height it is not capped at 50000 m2 s-2 of "
                "geopotential, so above a ~5 km layer the two describe "
                "different heights by design (vdiff.f90 l.761 clips only "
                "the length scale). Counts from the model top, not from the "
                "first index of this file's surface-first level axis."),
        },
        "vertical_diffusion.wind_10m_current_relative": {
            "units": "m s-1",
            "long_name": ("open-water 10 m wind speed relative to the ocean "
                          "surface current"),
            "comment": (
                "Water-tile-only (ECHAM's wind10w, mo_surface_ocean.f90::"
                "postproc_ocean): the water tile's 10 m reduction applied "
                "to the current-relative lowest-level wind, "
                "sqrt((u-ocean_u)**2 + (v-ocean_v)**2). Equals the water "
                "entry of vertical_diffusion.wind_10m_tile when "
                "ForcingData.ocean_u/ocean_v are None (jax-gcm#915)."),
        },
    }
    # ``"radiation"`` feeds the JSBACH land energy balance's surface SW/LW
    # down (#979); it is same-step fresh in the default ``echam_physics``
    # order (the radiation term runs before this one), read via ``.get()``
    # only so this term still composes without a radiation term (a
    # vdiff-only unit-test harness) and degrades its land tile to zero
    # radiative forcing rather than failing to build. ``SURFACE_OPTICS_KEY``
    # (the boundary-conditions term's land albedo/emissivity) is likewise
    # same-step fresh — ``EchamBoundaryConditions`` runs first in the
    # composition — but optional, with a computed fallback below when
    # absent (jax-gcm#673).
    # ``"slim_land"`` is the SLIM land's carry (``land_model: slim``): the
    # step-start state (soil temperatures, buckets) written at the end of the
    # previous step by :class:`~jcm.physics.surface.slim.SlimLand`, which owns
    # the slot and runs after this term — a deliberate cross-step read. Read
    # only with ``land_model="slim"``; this term then writes the step's
    # soil column, melt and evaporation back into it for ``SlimLand``.
    optional_requires: ClassVar[tuple[str, ...]] = (
        "radiation", SURFACE_OPTICS_KEY, SLIM_LAND_KEY,
    )

    def __init__(self, params: VDiffParameters | None = None,
                 couple_surface: bool = True,
                 land_params: JsbachLandParameters | None = None,
                 ice_params: SeaIceTemperatureParameters | None = None,
                 land_model: str = "prescribed",
                 slim_params: SlimParameters | None = None):
        """Hold the scheme-native :class:`VDiffParameters`.

        Args:
            params: Scheme parameters (defaults to ECHAM values).
            land_params: Constants of the JSBACH land tile
                (:class:`~jcm.physics.surface.echam.jsbach_land.JsbachLandParameters`),
                differentiable leaves.
            ice_params: Constants of the sea-ice surface temperature
                (:class:`~jcm.physics.surface.echam.sea_ice_temperature.SeaIceTemperatureParameters`),
                differentiable leaves.
            couple_surface: Static flag forwarded to
                :func:`vertical_diffusion_column`. ``True`` (default): the
                implicit solve carries the surface exchange as its
                bottom-row Robin BC and the delivered fluxes are diagnosed
                from the solution. ``False``: interior-only diffusion with
                insulating / free-slip bottom boundaries — the forced
                surface mode (jax-gcm#301), where a downstream
                :class:`~jcm.physics.surface.prescribed_flux.
                PrescribedSurfaceFlux` term delivers externally prescribed
                fluxes explicitly instead (the exact replacement seam: the
                solve's surface coupling is OFF, so no double counting).
            land_model: ``"prescribed"`` (default): the prescribed-moisture
                JSBACH tile (``land_params``). ``"slim"``: the land tile is
                SLIM's — its surface is the top layer of SLIM's soil column,
                its evaporation SLIM's bucket form and its roughness SLIM's
                vegetation height; the composition must also hold
                :class:`~jcm.physics.surface.slim.SlimLand`, which owns the
                carried state.
            slim_params: Constants of SLIM
                (:class:`~jcm.physics.surface.slim.SlimParameters`), read with
                ``land_model="slim"``; ``None`` takes SLIM's values.

        """
        params = params or VDiffParameters.default()
        params.validate()
        self.params = nnx.Param(params)
        self.couple_surface = couple_surface
        self.land_params = nnx.Param(land_params or JsbachLandParameters.default())
        jsbach_land.check_land_temperature_mode(self.land_params.get_value())
        self.ice_params = nnx.Param(ice_params or SeaIceTemperatureParameters.default())
        if land_model not in ("prescribed", "slim"):
            raise ValueError(f"land_model must be 'prescribed' or 'slim', got {land_model!r}")
        self.land_model = land_model
        if land_model == "slim":
            slim_params = slim_params or SlimParameters.default()
            if not couple_surface:
                raise ValueError(
                    "land_model='slim' needs the coupled surface: its "
                    "temperature and evaporation are solved with the lowest level, "
                    "which the forced-flux mode (couple_surface=False) switches off.")
            if jsbach_land.check_land_temperature_mode(
                    self.land_params.get_value()) == "prescribed":
                raise ValueError(
                    "land_temperature='prescribed' holds the JSBACH tile's skin at the "
                    "forcing; it has no meaning for the SLIM land (land_model='slim').")
            slim_land.check_albedo_mode(slim_params)
        else:
            slim_params = None
        self.slim_params = None if slim_params is None else nnx.Param(slim_params)

    def consumed_forcing_fields(self) -> tuple[str, ...]:
        """Declare the forcing fields this term reads, so a supplied one is never ignored.

        ``ocean_u``/``ocean_v`` are declared unconditionally (jax-gcm#915):
        unlike the forced-mode ``prescribed_*`` fields (mode-gated — only a
        ``prescribed_fluxes=True``/``PrescribedSurfaceFlux`` configuration
        reads them), this term reads ``forcing.ocean_u/v`` on every call,
        treating ``None`` as a zero current, so whenever it is composed a
        supplied current is consumed (see :func:`check_ocean_current_consumers`).
        ``land_skin_temperature`` is declared only when the land boundary
        actually consumes it — a surface-coupled term with
        ``land_temperature='prescribed'`` — because a prognostic land run
        must not advertise a skin archive it would ignore.
        """
        fields = ["ocean_u", "ocean_v"]
        if (self.couple_surface and jsbach_land.check_land_temperature_mode(
                self.land_params.get_value()) == "prescribed"):
            fields.append("land_skin_temperature")
        return tuple(fields)

    def validate_forcing(self, forcing: ForcingData, run_window=None) -> None:
        """Report a missing ``soilw_rel``; reject ignored skin archives and
        check their dated coverage.
        """
        global _LOGGED_NO_SOILW_REL
        # Only a bundle's real soilw_am stands in for anything: aquaplanet,
        # default and single-column forcing carry zeros and no land to fill.
        # A traced soilw_am (forcing under jit/grad) cannot be read, so it is
        # taken to stand in.
        stand_in = None if forcing is None else forcing.soilw_am
        stand_in = getattr(stand_in, "values", stand_in)
        if (forcing is not None and forcing.soilw_rel is None
                and stand_in is not None
                and (isinstance(stand_in, jax.core.Tracer)
                     or np.any(np.asarray(stand_in) > 0.0))
                and not _LOGGED_NO_SOILW_REL):
            _LOGGER.warning(
                "forcing has no soilw_rel (a bundle built before #787): the bare-soil "
                "humidity of the ECHAM land tile uses soilw_am instead")
            _LOGGED_NO_SOILW_REL = True
        if forcing is None or forcing.land_skin_temperature is None:
            return
        if jsbach_land.check_land_temperature_mode(self.land_params.get_value()) != "prescribed":
            raise ValueError(
                "land_skin_temperature requires land_temperature='prescribed'; "
                "a prognostic land run must not receive a prescribed skin archive.")
        from jcm.forcing import check_forcing_coverage
        check_forcing_coverage(forcing, run_window, fields=("land_skin_temperature",),
                               owner=type(self).__name__)

    @classmethod
    def required_tracers(cls) -> tuple[TracerSpec, ...]:
        """``qc`` / ``qi`` are mixed by the diffusion solver."""
        return (
            TracerSpec("qc", units="kg/kg"),
            TracerSpec("qi", units="kg/kg"),
        )

    def cache_coords(self, coords) -> None:
        """Cache the Coriolis parameter ``f = 2Ω·sin(φ)`` of every column.

        ECHAM's ``coriol_2d``, which sets the dynamic PBL height ``0.3·u*/f``
        (``vdiff.f90`` l.738-739). A term whose coordinates were never cached
        (a bare unit-test composition) treats every column as equatorial,
        where ECHAM's ``zepcor`` floor applies.
        """
        lat, _ = column_lat_lon(coords.horizontal)
        self._coriolis = nnx.Variable(2.0 * c.omega * jnp.sin(lat))
        # Hemisphere of every column: the ice thickness ``siced`` is 2 m
        # north of the equator and 1 m south of it (``clsst.f90:126-128``).
        self._northern = nnx.Variable(lat > 0.0)

    def initial_carry_state(self, coords) -> dict:
        """Seed the carry as a cold start of ECHAM's vertical diffusion.

        TKE and the θ_v variance stay zero: the closure reads a carried 0 as
        an interface with no previous step and starts it as ECHAM does
        (``ioinitial.f90`` l.418-420 and the ``lstart`` branch of
        ``vdiff.f90`` l.845-847; see :func:`.closure.interior_closure`). The
        grid-mean ``u*`` likewise stays zero, which the column reads as
        ECHAM's ``lstart`` value of 1 m/s. ``thv_sigma``, which convection
        reads before this term has run once, starts at ECHAM's ``thvsig =
        1e-2`` K (l.421).
        """
        carry = super().initial_carry_state(coords)
        nlev, ncols = carry["vertical_diffusion"].tke.shape
        params = self.params.get_value()
        # Water-tile friction velocity, seeded so step 0's Charnock roughness
        # (jax-gcm#1118) is the 1e-4 m of a moderate wind rather than ECHAM's
        # floor (1.5e-5 m, ``Z0_OCEAN_MIN``) from an unseeded zero. The
        # ice/land tiles of this array are never read (only ``[:, 0]`` is),
        # so a uniform seed is fine.
        u_star_seed = jnp.sqrt(1.0e-4 * c.grav / params.cchar)
        carry["vertical_diffusion"] = carry["vertical_diffusion"].copy(
            thv_sigma=jnp.full((ncols,), INITIAL_THV_SIGMA),
            surface_friction_velocity_tile=jnp.full((ncols, 3), u_star_seed),
        )
        return carry

    def __call__(
        self,
        state: PhysicsState,
        diagnostics: dict,
        forcing: ForcingData,
        terrain: TerrainData,
    ) -> tuple[PhysicsTendency, dict]:
        """Compute vdiff tendencies and update ``vertical_diffusion``."""
        nlev, ncols = state.temperature.shape
        dt = diagnostics["_dt_seconds"]
        params = self.params.get_value()

        pressure_full = diagnostics["pressure_full"]
        pressure_half = diagnostics["pressure_half"]
        height_full = diagnostics["height_full"]
        height_half = diagnostics["height_half"]

        prev_vdiff = diagnostics.get(
            "vertical_diffusion",
            VerticalDiffusionData.zeros((ncols,), nlev),
        )
        # TKE and the θ_v variance of the interfaces, carried from the
        # previous step (ECHAM keeps ``ptkem1`` and ``pthvvar`` in the restart
        # file).
        tke = prev_vdiff.tke.reshape(nlev, ncols)
        thv_variance = prev_vdiff.thv_variance.reshape(nlev, ncols)
        coriolis = getattr(self, "_coriolis", None)
        coriolis = None if coriolis is None else coriolis.get_value()

        # Surface tile fractions: 0=water, 1=sea-ice, 2=land.
        nsfc_type = 3
        land_fraction = terrain.fmask.reshape(ncols)
        sea_ice_fraction = jnp.clip(
            forcing.sice_am.reshape(ncols), 0.0, 1.0 - land_fraction,
        )
        water_fraction = 1.0 - land_fraction - sea_ice_fraction
        surface_fraction = jnp.zeros((ncols, nsfc_type))
        surface_fraction = surface_fraction.at[:, 0].set(water_fraction)
        surface_fraction = surface_fraction.at[:, 1].set(sea_ice_fraction)
        surface_fraction = surface_fraction.at[:, 2].set(land_fraction)

        # Per-tile surface temperature: SST for water, the carried ice
        # surface temperature for ice, the land skin temperature for land.
        surface_in = diagnostics["surface"]
        # Water-tile temperature straight from the SST FORCING, not the
        # blended ``surface.surface_temperature`` — that is the
        # tile-WEIGHTED T**4 mean EchamBoundaryConditions forms for
        # radiation (#988), a single grid value that is never the right
        # temperature for any one tile's own turbulent exchange (Codex
        # review on #555, against the convention as it stood then: a
        # majority-tile snap that would have exchanged the residual ocean
        # fraction with the LAND temperature in mixed coastal cells).
        # Same per-tile sources as EchamSurface.
        sst_col = forcing.sea_surface_temperature.reshape(ncols)
        stl_col = forcing.stl_am.reshape(ncols)
        # The land skin temperature is prognostic (#979), carried in
        # ``surface.land_surface_temperature`` and seeded from stl_am when
        # unset (<= 0) by EchamBoundaryConditions; the same rule here keeps a
        # composition without that term well defined. With
        # ``land_temperature="prescribed"`` it is the forcing's, every step.
        land_p = self.land_params.get_value()
        prescribed_land = jsbach_land.check_land_temperature_mode(land_p) == "prescribed"
        carried = getattr(surface_in, "land_surface_temperature", None)
        slim_p = None if self.slim_params is None else self.slim_params.get_value()
        slim_data = slim_props = None
        if slim_p is not None:
            # The SLIM land: its surface temperature is the top soil layer of
            # the carried column (seeded from the forcing when unset).
            # The carry is owned by SlimLand (echam_physics(land_model='slim')
            # composes it); it is absent only in the structural probe, which
            # then sees an unset carry, seeded like a cold start.
            slim_carry = diagnostics.get(SLIM_LAND_KEY)
            if slim_carry is None:
                slim_carry = SlimLandData.zeros((ncols,))
            slim_props = slim_column_properties(forcing, ncols, slim_p)
            slim_data = slim_resolve_state(slim_carry, forcing, slim_props, ncols, slim_p)
        if slim_data is not None:
            land_temp_col = slim_data.soil_temperature[0]
        elif prescribed_land:
            land_temp_col = forcing_land_temperature(forcing).reshape(ncols)
        elif carried is None:
            land_temp_col = stl_col
        else:
            carried = carried.reshape(ncols)
            land_temp_col = jnp.where(carried > 0.0, carried, stl_col)
        # The ice tile's surface temperature is prognostic (``s_sicetemp``,
        # advanced below from this step's tile fluxes) and carried in
        # ``surface.ice_surface_temperature``; unset it starts at
        # min(SST, ctfreez).
        ice_p = self.ice_params.get_value()
        carried_ice = getattr(surface_in, "ice_surface_temperature", None)
        ice_temp_col = carried_ice_temperature(
            None if carried_ice is None else carried_ice.reshape(ncols),
            sst_col, sea_ice_fraction, ice_p)
        surface_temperature = jnp.stack(
            [sst_col, ice_temp_col, land_temp_col], axis=1,
        )

        # The water tile's momentum roughness follows ECHAM's Charnock
        # relation (``mo_surface_ocean.f90::update_z0_ocean``, jax-gcm#1118):
        # z0 = cchar·u*²/g, floored at ECHAM's 1.5e-5 m
        # (``ocean.py::compute_ocean_roughness``/``Z0_OCEAN_MIN``). ``u*`` is
        # the PREVIOUS step's water-tile friction velocity
        # (``prev_vdiff.surface_friction_velocity_tile[:, 0]``): this
        # roughness is itself an INPUT to ``compute_exchange_coefficients``
        # below, which is what produces THIS step's u* — so a same-step
        # value is unavailable and the update is necessarily a one-step-
        # lagged fixed point (see that carried field's docstring in
        # ``vertical_diffusion_types.py`` for why this also matches the
        # structural lag in ECHAM's own call sequence). ``cchar`` is the
        # reintroduced differentiable ``VDiffParameters`` leaf.
        prev_u_star_tile = jnp.asarray(
            prev_vdiff.surface_friction_velocity_tile).reshape(ncols, nsfc_type)
        z0_water_momentum = compute_ocean_roughness(prev_u_star_tile[:, 0], cchar=params.cchar)

        # The land tile's own momentum roughness is an unconditional 1 cm
        # constant, not ``surface_in.roughness_length``: that field is
        # PUBLIC (``jcm.physics.diagnostics.aerocom`` reads it as the
        # single grid-cell roughness for its 2 m-reduction diagnostic) and
        # majority-tile-gated for that reason (Codex review on #988). This
        # tile IS land whenever its fraction is nonzero, regardless of how
        # EchamBoundaryConditions' public field happens to be gated, so it
        # must not borrow that field -- doing so previously handed every
        # coastal cell with land_fraction in (0, 0.5] the OCEAN value
        # (1e-4 m) for its LAND tile, a 100x error with no ECHAM
        # counterpart. The ice tile stays a fixed 1 mm constant: ECHAM's
        # ``update_z0_ice`` (``mo_surface_ice.f90``) sets sea ice to a bare
        # literal too, not a wind-dependent formula, so only the water tile
        # becomes state-dependent here.
        # The SLIM land carries its own roughness: z0m = 0.1 x the prescribed
        # vegetation height, z0h = 0.1 x z0m (mml_main.F90 ~479-487).
        if slim_data is not None:
            z0_land_momentum = (slim_p.momentum_roughness_fraction
                                * slim_props["roughness"]).astype(z0_water_momentum.dtype)
        else:
            z0_land_momentum = jnp.full(ncols, 0.01)
        roughness = jnp.stack([
            z0_water_momentum,
            jnp.full(ncols, 1e-3),
            z0_land_momentum,
        ], axis=1)

        # Ocean heat roughness via the ECHAM kB⁻¹ relationship
        # z0h = z0m·exp(2 − 86.276·z0m^0.375) (precalc_ocean). With z0m = 1e-4 m
        # this gives z0h ≈ 4.9e-5 m, just below the momentum roughness. The
        # ``z0m·`` prefactor is essential: the bare ``exp(2 − 86·z0m^0.375)``
        # returns ≈0.49 m — an unphysically large ocean heat roughness (z0h ≫
        # z0m) that corrupts the ECHAM-Louis neutral heat/moisture exchange.
        z0_water = roughness[:, 0] * jnp.exp(2.0 - 86.276 * roughness[:, 0] ** 0.375)
        z0_ice = roughness[:, 1]
        z0_land = roughness[:, 2]
        if slim_data is not None:
            z0_land = slim_p.heat_roughness_fraction * z0_land
        roughness_heat = jnp.stack([z0_water, z0_ice, z0_land], axis=1)

        # Snow-covered share of the land: the prescribed ``snowc_am`` cover
        # of the non-glacier land plus the glaciers, fully snow covered as
        # JSBACH sets them (#672; convention on ``ForcingData``).
        glac_col = (jnp.zeros(ncols) if forcing.glacier_fraction is None
                    else forcing.glacier_fraction.reshape(ncols))
        snowc_col = jnp.clip(forcing.snowc_am.reshape(ncols), 0.0, 1.0)
        snow_col = land_snow_cover(snowc_col, glac_col)

        # === Land tile: JSBACH's humidity factors (#979) ======================
        # Prescribed-moisture land: soilw_am is the root-zone fill ws/wsmx the
        # water-stress factor reads, soilw_rel (ERA5 swvl1 over its field
        # capacity) the upper-layer fill ECHAM6.3's 5-layer soil gives the
        # bare-soil humidity. Vegetated fraction = the forest fraction.
        w_root = jnp.clip(forcing.soilw_am.reshape(ncols), 0.0, 1.0)
        w_upper = jnp.clip(_upper_layer_fill(forcing).reshape(ncols), 0.0, 1.0)
        veg_col = (jnp.zeros(ncols) if forcing.forest_fraction is None
                   else jnp.clip(forcing.forest_fraction.reshape(ncols), 0.0, 1.0))
        radiation = diagnostics.get("radiation")
        optics = diagnostics.get(SURFACE_OPTICS_KEY)
        zeros = jnp.zeros(ncols)
        sw_down = zeros if radiation is None else radiation.surface_sw_down.reshape(ncols)
        lw_down = zeros if radiation is None else radiation.surface_lw_down.reshape(ncols)
        if optics is not None and "land_albedo" in optics:
            land_albedo = optics["land_albedo"].reshape(ncols)
            land_emissivity = optics["land_emissivity"].reshape(ncols)
        else:
            from jcm.physics.forcing.echam_boundary_conditions import (
                SurfaceOpticsParameters,
            )
            land_albedo = jnp.clip(jnp.asarray(forcing.alb0).reshape(ncols), 0.0, 1.0)
            land_emissivity = jnp.full(ncols, SurfaceOpticsParameters().land_emissivity)
        # The held downward shortwave is absorbed through the albedo it was
        # solved with: the radiation holds the land albedo of its last solve
        # beside surface_sw_down/_up (ECHAM's JSBACH takes the radiation's net
        # shortwave and moves its interactive albedo only at a radiation
        # step), so a skin crossing the snow-albedo ramp between solves does
        # not open the budget against the held upward shortwave. Unset (<= 0:
        # a cold start, an older checkpoint, a radiation term that does not
        # hold it) the current step's albedo is used.
        solve_albedo = getattr(surface_in, "land_albedo_at_solve", None)
        if solve_albedo is not None:
            solve_albedo = solve_albedo.reshape(ncols)
            land_albedo = jnp.where(solve_albedo > 0.0, solve_albedo, land_albedo)
        land_sw_net = sw_down * (1.0 - land_albedo)
        # The ice tile's shortwave and longwave absorptivity, absorbed the same
        # way as the land's below: through the albedo the held radiation solve
        # used.
        if optics is not None and "ice_albedo" in optics:
            ice_albedo = optics["ice_albedo"].reshape(ncols)
            ice_emissivity = optics["ice_emissivity"].reshape(ncols)
        else:
            from jcm.physics.forcing.echam_boundary_conditions import (
                SurfaceOpticsParameters,
            )
            ice_albedo = albedo_scheme.sea_ice_albedo(ice_temp_col, EchamSurfaceAlbedoParameters())
            ice_emissivity = jnp.full(ncols, SurfaceOpticsParameters().seaice_emissivity)
        ice_solve_albedo = getattr(surface_in, "ice_albedo_at_solve", None)
        if ice_solve_albedo is not None:
            ice_solve_albedo = ice_solve_albedo.reshape(ncols)
            ice_albedo = jnp.where(ice_solve_albedo > 0.0, ice_solve_albedo, ice_albedo)
        ice_sw_net = sw_down * (1.0 - ice_albedo)
        canopy_conductance = jsbach_land.unstressed_canopy_conductance(
            land_p.leaf_area_index, land_p.par_fraction * land_sw_net, land_p)
        # The canopy factor reads the land tile's exchange velocity C_h·|U|;
        # like ECHAM's zchl it is the previous step's (ECHAM's factors are the
        # ones update_soil formed at the end of the previous step, and this
        # step's coefficients depend on them through the surface-layer
        # humidity). A cold start has none: see below.
        prev_exchange = jnp.asarray(prev_vdiff.surface_exchange_heat).reshape(ncols, nsfc_type)
        p_sfc = pressure_half[-1].reshape(ncols)
        q_sat_land = saturation_specific_humidity(land_temp_col, p_sfc)
        bare_h = jsbach_land.bare_soil_relative_humidity(w_upper)
        cair_land, csat_land, stress = jsbach_land.humidity_factors(
            bare_h, w_root, snowc_col, glac_col, veg_col, canopy_conductance,
            prev_exchange[:, 2], state.specific_humidity[-1].reshape(ncols), q_sat_land,
            land_p)
        # ECHAM starts the land without evaporation: a run that is not a
        # restart sets zcair = zcsat = 0 (mo_surface.f90::init_surface), and
        # update_soil forms the first factors at the end of that step. A carry
        # without a land exchange velocity is that first step.
        cold_start = prev_exchange[:, 2] <= 0.0
        cair_land = jnp.where(cold_start, 0.0, cair_land)
        csat_land = jnp.where(cold_start, 0.0, csat_land)
        slim_inputs = None
        if slim_data is not None:
            # SLIM's evaporation: β from the water bucket, β = 1 over snow and
            # glacier. The factor the solve uses is formed there with the
            # step's own exchange velocity (couple_surface_tiles); this
            # estimate from the previous step's sets the surface-layer
            # humidity the exchange coefficients are computed from.
            glacier = slim_props["glc_mask"]
            beta = slim_land.bucket_beta(slim_data.water, slim_props["bucketdepth"], slim_p)
            snow_on = slim_land.snow_indicator(slim_data.snow, glacier, slim_p)
            beta_eff = snow_on + (1.0 - snow_on) * beta
            factor = jnp.where(
                cold_start, beta_eff,
                slim_land.evaporation_factor(beta, snow_on, prev_exchange[:, 2],
                                             slim_props["evap_res"], slim_p))
            cair_land = csat_land = factor
            # The JSBACH ingredients have no meaning for SLIM's land:
            # water_stress_factor carries SLIM's bucket β instead, and the
            # bare-soil humidity and canopy conductance are published as 0.
            stress = beta
            bare_h = jnp.zeros_like(bare_h)
            canopy_conductance = jnp.zeros_like(canopy_conductance)
            z, dz, zh, max_water = slim_land.soil_layer_geometry(slim_p)
            _, cv, tkh = slim_land.soil_thermal_properties(
                slim_props["soil_tk_1d"], slim_props["soil_cv_1d"],
                slim_props["glc_tk_1d"], slim_props["glc_cv_1d"], glacier, z, zh)
            dtype_s = state.temperature.dtype
            slim_inputs = SlimColumnInputs(
                soil_temperature=slim_data.soil_temperature.astype(dtype_s),
                soil_ice=slim_data.soil_ice.astype(dtype_s),
                heat_capacity=cv.astype(dtype_s),
                interface_conductivity=tkh.astype(dtype_s),
                depth=z.astype(dtype_s), thickness=dz.astype(dtype_s),
                max_water=max_water.astype(dtype_s),
                snow=slim_data.snow, glacier=glacier,
                beta_effective=beta_eff, snow_on=snow_on,
                evaporative_resistance=slim_props["evap_res"],
                available_water=jnp.where(glacier > 0.5, jnp.inf,
                                          slim_data.water + slim_data.snow),
                params=slim_p,
            )
        # The land constants are float64 leaves under x64; the land tile keeps
        # the state's precision.
        dtype = state.temperature.dtype
        cair_land, csat_land, stress, bare_h, canopy_conductance = (
            x.astype(dtype) for x in (cair_land, csat_land, stress, bare_h, canopy_conductance))
        ones = jnp.ones(ncols, dtype)
        surface_cair = jnp.stack([ones, ones, cair_land], axis=1)
        surface_csat = jnp.stack([ones, ones, csat_land], axis=1)

        # === Land tile: skin energy balance (#979) ============================
        # Solved with the lowest level in the implicit solve whenever the
        # surface is coupled and there is radiation to drive it; otherwise the
        # land keeps the prescribed soil temperature.
        land_inputs = None
        if self.couple_surface and radiation is not None:
            heat_capacity, conductance = (
                x.astype(dtype) for x in jsbach_land.top_layer_thermal_properties(
                    snowc_col, glac_col, land_p))
            # Snow deeper than ECHAM's critical depth (the bundle's own
            # snowc = SWE/60 mm), or any glacier, holds the skin at tmelt.
            melt_capped = (glac_col > 0.0) | (
                (1.0 - glac_col) * snowc_col * land_p.full_cover_snow_water_equivalent
                > land_p.critical_snow_depth)
            land_inputs = LandBalanceInputs(
                temperature=land_temp_col,
                soil_temperature=stl_col,
                saturation_slope=zeros,   # filled by vertical_diffusion_column
                net_shortwave=land_sw_net,
                longwave_down=lw_down,
                emissivity=land_emissivity,
                heat_capacity=heat_capacity,
                conductance=conductance,
                melt_capped=melt_capped,
                params=land_p,
                slim=slim_inputs,
            )

        # Share of each tile's potential evaporation that sublimates (sets
        # the reported latent heat only): all of it over sea ice, the
        # snow-covered part over land.
        # SLIM sublimates where there is snow or glacier, the share snow_on
        # of its factor (couple_surface_tiles re-forms it with the factor the
        # solve uses).
        land_sublimation = (snow_col if slim_inputs is None
                            else (slim_inputs.snow_on * csat_land).astype(snow_col.dtype))
        surface_sublimation_fraction = jnp.stack([
            jnp.zeros(ncols),
            jnp.ones(ncols),
            land_sublimation,
        ], axis=1)

        # Ocean surface current, fed back from a coupled ocean
        # (``ForcingData.ocean_u/ocean_v``, jax-gcm#915; zero — a surface at
        # rest — when the coupler/forcing leaves them unset). Consumed two
        # ways downstream: raw, as the water-tile-only target of
        # ``wind_10m_current_relative`` (``compute_turbulence_diagnostics``,
        # ECHAM's ``wind10w``), and scaled by the non-land fraction as the
        # momentum Robin row's surface target (``vertical_diffusion_column``,
        # ECHAM's ``vdiff.f90`` l.1355-1358). See
        # docs/source/design/surface_exchange.md.
        ocean_u = (jnp.zeros(ncols) if forcing.ocean_u is None
                  else forcing.ocean_u.reshape(ncols))
        ocean_v = (jnp.zeros(ncols) if forcing.ocean_v is None
                  else forcing.ocean_v.reshape(ncols))

        qc = state.tracers.get("qc", jnp.zeros_like(state.temperature))
        qi = state.tracers.get("qi", jnp.zeros_like(state.temperature))

        vdiff_state = prepare_vertical_diffusion_state(
            u=state.u_wind.T,
            v=state.v_wind.T,
            temperature=state.temperature.T,
            qv=state.specific_humidity.T,
            qc=qc.T,
            qi=qi.T,
            cloud_fraction=diagnostics["clouds"].cloud_fraction.T,
            pressure_full=pressure_full.T,
            pressure_half=pressure_half.T,
            geopotential=state.geopotential.T,
            height_full=height_full.T,
            height_half=height_half.T,
            surface_temperature=surface_temperature,
            surface_fraction=surface_fraction,
            roughness_length=roughness,
            roughness_heat=roughness_heat,
            surface_wetness=surface_csat,
            surface_sublimation_fraction=surface_sublimation_fraction,
            surface_cair=surface_cair,
            surface_csat=surface_csat,
            ocean_u=ocean_u,
            ocean_v=ocean_v,
            tke=tke.T,
            thv_variance=thv_variance.T,
            friction_velocity=jnp.asarray(
                prev_vdiff.surface_friction_velocity).reshape(ncols),
            coriolis=coriolis,
        )

        vdiff_tendencies, vdiff_diagnostics = vertical_diffusion_column(
            vdiff_state, params, dt, couple_surface=self.couple_surface,
            land=land_inputs,
        )

        u_tend = vdiff_tendencies.u_tendency.T
        v_tend = vdiff_tendencies.v_tendency.T
        temp_tend = vdiff_tendencies.temperature_tendency.T
        qv_tend = vdiff_tendencies.qv_tendency.T
        qc_tend = vdiff_tendencies.qc_tendency.T
        qi_tend = vdiff_tendencies.qi_tendency.T
        tke_tend = vdiff_tendencies.tke_tendency.T
        thv_var_tend = vdiff_tendencies.thv_var_tendency.T

        km = vdiff_diagnostics.exchange_coeff_momentum.T
        kh = vdiff_diagnostics.exchange_coeff_heat.T
        pbl_height = vdiff_diagnostics.boundary_layer_height
        u_star = vdiff_diagnostics.friction_velocity
        u_star_tile = vdiff_diagnostics.surface_friction_velocity_tile
        wind_10m = vdiff_diagnostics.wind_10m

        # Per-tile surface exchange velocities (CH·|U|, CE·|U|, CM·|U|, all
        # m/s) from the configured surface-layer scheme. The momentum
        # coefficient is now a real CM·|U| (Louis/Businger drag), not the
        # interior diffusivity Km[lowest] (m²/s) it used to be tiled from —
        # that mismatch made the surface-stress implicit-damping factor in the
        # ``echam_surface`` term dimensionally wrong.
        surface_exchange_heat = vdiff_diagnostics.surface_exchange_heat
        surface_exchange_moisture = vdiff_diagnostics.surface_exchange_moisture
        surface_exchange_momentum = vdiff_diagnostics.surface_exchange_momentum

        # Delivered surface fluxes from the implicit surface-coupled solve
        # (diagnosed from the implicit solution, §1.8 of the ECHAM map:
        # reported == delivered == column-integrated tendency, exactly).
        # ``EchamSurface`` republishes these as the public "surface" fluxes.
        sfc_fluxes = vdiff_diagnostics.surface_fluxes

        # ``tke_tend`` carries the source step and the implicit transport
        # (``vertical_diffusion_column``). The transport of a non-negative
        # field by the implicit solve stays non-negative, so ECHAM floors only
        # the variance after it (ztkemin, vdiff.f90 l.1311) and aborts on a
        # negative TKE (l.1313); the same floor on TKE here is the round-off
        # guard that abort stands for.
        new_tke = jnp.maximum(tke + dt * tke_tend, params.totte_min)
        new_thv_var = jnp.maximum(thv_variance + dt * thv_var_tend, params.totte_min)
        # pthvsig = SQRT(pthvvar(klev-1)) (vdiff.f90:1338): the lowest
        # interior interface, row nlev-2 of the interface rows.
        new_thv_sigma = jnp.sqrt(new_thv_var[-2])

        tendency = PhysicsTendency(
            u_wind=u_tend,
            v_wind=v_tend,
            temperature=temp_tend,
            specific_humidity=qv_tend,
            tracers={"qc": qc_tend, "qi": qi_tend},
        )

        vdiff_out = prev_vdiff.copy(
            tke=new_tke,
            thv_variance=new_thv_var,
            thv_sigma=new_thv_sigma,
            km=km,
            kh=kh,
            # Same-step moisture-tendency profile for the Tiedtke zdqpbl
            # closure (ECHAM's pqte at cucall time; convection runs after
            # this term in the ECHAM physc ordering).
            qv_tendency=qv_tend,
            surface_exchange_heat=surface_exchange_heat,
            surface_exchange_moisture=surface_exchange_moisture,
            surface_exchange_momentum=surface_exchange_momentum,
            pbl_height=pbl_height,
            pbl_level=vdiff_diagnostics.boundary_layer_level,
            surface_friction_velocity=u_star,
            surface_friction_velocity_tile=u_star_tile,
            wind_10m=wind_10m,
            wind_10m_u=vdiff_diagnostics.wind_10m_u,
            wind_10m_v=vdiff_diagnostics.wind_10m_v,
            wind_10m_reduction=vdiff_diagnostics.wind_10m_reduction,
            heat_2m_reduction=vdiff_diagnostics.heat_2m_reduction,
            wind_10m_tile=vdiff_diagnostics.wind_10m_tile,
            wind_10m_u_tile=vdiff_diagnostics.wind_10m_u_tile,
            wind_10m_v_tile=vdiff_diagnostics.wind_10m_v_tile,
            wind_10m_current_relative=vdiff_diagnostics.wind_10m_current_relative,
            surface_fraction=surface_fraction,
            surface_evaporation=sfc_fluxes.evaporation,
            surface_sensible_heat=sfc_fluxes.sensible_heat,
            surface_sensible_heat_dry=sfc_fluxes.sensible_heat_dry,
            surface_latent_heat=sfc_fluxes.latent_heat,
            surface_stress_u=sfc_fluxes.stress_u,
            surface_stress_v=sfc_fluxes.stress_v,
        )

        # Advance the running thermodynamic view so downstream terms
        # (Tiedtke convection, then the cloud microphysics) see the
        # post-vdiff (T, q) — ECHAM's ``physc`` runs vdiff before
        # ``cucall``/``cloud`` and each sees the accumulated provisional
        # state (ztp1 = ptm1 + ptte·dt). Same pattern as the convection
        # wrapper; see ``advance_thermo_run`` for the operator-split
        # tendency-ownership rules (nothing is zeroed here).
        diagnostics = advance_thermo_run(
            diagnostics,
            dt,
            d_temperature=temp_tend,
            d_specific_humidity=qv_tend,
            # Condensate view too: downstream cloud terms must see the
            # DIFFUSED qc/qi, not the step-start tracers (Codex review).
            d_qc=qc_tend,
            d_qi=qi_tend,
        )

        # The ice tile: ECHAM's ``s_sicetemp`` on the fluxes the solve just
        # delivered to the atmosphere (evaluated at the step-start ice
        # temperature, as in ECHAM, where the lowest-level exchange is solved
        # with the old ``ptsi`` and the ice temperature is advanced after it).
        # Without a radiation term or with a prescribed-flux surface there is
        # no net flux to balance and the ice stays at its carried temperature.
        ice_idx = 1
        if self.couple_surface and radiation is not None:
            ice_net_flux = (
                ice_sw_net + ice_emissivity * lw_down
                - ice_emissivity * c.sbc * ice_temp_col ** 4
                - sfc_fluxes.sensible_heat_tile[:, ice_idx]
                - sfc_fluxes.latent_heat_tile[:, ice_idx])
            northern = getattr(self, "_northern", None)
            northern = (jnp.ones(ncols, bool) if northern is None
                        else northern.get_value())
            ice_new, ice_conduction, ice_melt = update_ice_surface_temperature(
                ice_temp_col, ice_net_flux, ice_thickness(northern, ice_p), dt, ice_p)
            has_ice = sea_ice_fraction > 0.0
            ice_new = jnp.where(has_ice, ice_new, ice_temp_col).astype(ice_temp_col.dtype)
            ice_balance = dict(
                ice_net_heat_flux=jnp.where(has_ice, ice_net_flux, 0.0),
                ice_conductive_heat_flux=jnp.where(has_ice, ice_conduction, 0.0),
                ice_melt_residual_flux=jnp.where(has_ice, ice_melt, 0.0),
            )
        else:
            ice_new = ice_temp_col
            ice_balance = dict(ice_net_heat_flux=zeros, ice_conductive_heat_flux=zeros,
                               ice_melt_residual_flux=zeros)

        # The land tile onto the public surface namespace. A prescribed land
        # (forced fluxes, or no radiation) keeps stl_am and reports no balance.
        lb = vdiff_diagnostics.land_balance
        if lb is None:
            balance = {name: zeros for name in (
                "land_net_radiation", "land_sensible_heat_flux", "land_latent_heat_flux",
                "ground_heat_flux", "snow_melt_heat_flux", "land_heat_storage",
                "land_evaporation", "land_energy_residual")}
            new_land_temperature = land_temp_col if prescribed_land else stl_col
        else:
            balance = dict(
                land_net_radiation=lb.net_radiation,
                land_sensible_heat_flux=lb.sensible_heat_flux,
                land_latent_heat_flux=lb.latent_heat_flux,
                ground_heat_flux=lb.ground_heat_flux,
                snow_melt_heat_flux=lb.melt_heat_flux,
                land_heat_storage=lb.heat_storage,
                land_evaporation=lb.evaporation,
                land_energy_residual=lb.energy_residual,
            )
            new_land_temperature = lb.temperature
        out = {**diagnostics, "vertical_diffusion": vdiff_out}
        if slim_data is not None:
            # The soil column, the melt and the land-tile evaporation of this
            # step, for SlimLand's water budget after the precipitation.
            land_area_e = zeros if lb is None else lb.evaporation
            if lb is not None and lb.slim is not None:
                so = lb.slim
                cair_land = csat_land = so.evaporation_factor
                slim_new = slim_data.copy(
                    soil_temperature=so.soil_temperature, soil_ice=so.soil_ice,
                    snow_melt=so.snow_melt, melt_heat_flux=so.melt_heat_flux,
                    phase_change_heat_flux=so.phase_change_heat_flux,
                    soil_heat_flux=so.soil_heat_flux, evaporation=land_area_e,
                    beta=stress, evaporation_factor=so.evaporation_factor,
                    roughness_length_momentum=z0_land_momentum)
            else:
                # No balance (no radiation to drive it): the column holds.
                slim_new = slim_data.copy(
                    snow_melt=zeros, melt_heat_flux=zeros, phase_change_heat_flux=zeros,
                    soil_heat_flux=zeros, evaporation=land_area_e, beta=stress,
                    evaporation_factor=csat_land,
                    roughness_length_momentum=z0_land_momentum)
            out[SLIM_LAND_KEY] = slim_new
            new_land_temperature = slim_new.soil_temperature[0]
        surface_out = surface_in.copy(
            land_surface_temperature=new_land_temperature,
            ice_surface_temperature=ice_new,
            **ice_balance,
            cair=cair_land,
            csat=csat_land,
            water_stress_factor=stress,
            bare_soil_humidity=bare_h,
            canopy_conductance=canopy_conductance,
            **balance,
        )

        return tendency, {**out, "surface": surface_out}


def check_ocean_current_consumers(physics, forcing) -> None:
    """Reject a coupled ocean current that no composed term consumes (jax-gcm#915).

    The ocean-current analogue of
    :func:`jcm.physics.surface.prescribed_flux.check_prescribed_flux_consumers`:
    a package with no ``TteTkeVerticalDiffusion`` (SPEEDY, Held-Suarez, or an
    ECHAM composition that dropped the term) never reads
    ``ForcingData.ocean_u/v``, so a current supplied to such a composition —
    via ``forcing.ocean_current`` or a coupler setting the fields directly —
    would be silently ignored. Consumers are found by the declared capability
    (:meth:`TteTkeVerticalDiffusion.consumed_forcing_fields`, aggregated by
    ``physics.consumed_forcing_fields()``), never by class name. Called from
    :func:`jcm.physics.surface.prescribed_flux.validate_run_forcing`, the one
    choke point every run entry point funnels through.
    """
    supplied = [name for name in ("ocean_u", "ocean_v")
               if getattr(forcing, name, None) is not None]
    if not supplied:
        return
    consumed_fn = getattr(physics, "consumed_forcing_fields", None)
    consumed = set(consumed_fn()) if consumed_fn is not None else set()
    if consumed.intersection(supplied):
        return
    raise ValueError(
        "forcing.ocean_current is set (ForcingData carries "
        f"{supplied}), but no term in the composed physics consumes an "
        "ocean current: only the ECHAM TteTkeVerticalDiffusion term reads "
        "ForcingData.ocean_u/v, so the run would silently ignore the "
        "supplied current. Compose an ECHAM physics package (which includes "
        "TteTkeVerticalDiffusion), or drop the ocean_current block / leave "
        "ocean_u/v None. See docs/source/design/surface_exchange.md.")
