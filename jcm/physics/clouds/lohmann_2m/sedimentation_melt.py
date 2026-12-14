"""Ice sedimentation and snow/ice melting for the Lohmann 2M scheme.

Split out of the monolithic ``lohmann_2m.py`` module (pure move, no
numerical change).
"""

import jax.numpy as jnp

import jcm.constants as c

from ..lohmann_2m_params import CloudParams2M
from ..cloud_utils import (
    consistency_number_to_mass,
    gridbox_frac_falling_hydrometeor,
)
from .types import melt_energy_limit_derivative, microphysics_dt_constants
from jcm.physics.surrogate_gradient import with_surrogate_gradient


def melt_falling_flux(
    temperature_previous: jnp.ndarray,
    pressure_thickness: jnp.ndarray,
    lsdcp: jnp.ndarray,
    lvdcp: jnp.ndarray,
    rain_flux: jnp.ndarray,
    snow_flux: jnp.ndarray,
    ice_flux: jnp.ndarray,
    ice_flux_n: jnp.ndarray,
    dt: jnp.ndarray,
    params: CloudParams2M,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray,
           jnp.ndarray]:
    """Melt the falling snow and ice-crystal flux ENTERING the level into rain.

    ECHAM's `melting_snow_and_ice` (F ~1170-1190) is one Fortran routine, but
    does two numerically independent things to two different pools: this is
    the flux half (snow/ice mass and number FLUXES, from the level above).
    Split out (#972/#1110/#1116) so `scheme.py` can call it, and the
    in-cloud half (:func:`melt_in_cloud_ice`), back to back and BOTH before
    sublimation and this level's own sedimentation — exactly where ECHAM
    has the single routine (F 1176-1182's `picnc`/`pxite` INOUT feed F
    1227-1232's sedimentation, after melt has already run). No ``T > tmelt``
    mask is needed here: ``ztdif = max(0, T - tmelt)`` already zeroes the
    melt capacity below freezing, exactly as ECHAM's own unmasked arithmetic
    does.

    Parameters
    ----------
    temperature_previous : jnp.ndarray
        Temperature at the previous timestep [K].
    pressure_thickness : jnp.ndarray
        Pressure thickness of the atmospheric layer [Pa].
    lsdcp : jnp.ndarray
        Ls/cp_moist [K] (ECHAM zlsdcp, #706).
    lvdcp : jnp.ndarray
        Lv/cp_moist [K] (ECHAM zlvdcp, #706).
    rain_flux, snow_flux : jnp.ndarray
        Rain / snow mass flux [kg/m^2/s] (INOUT).
    ice_flux, ice_flux_n : jnp.ndarray
        Ice-crystal mass / number flux entering the level [kg/m^2/s],
        [1/m^2/s] (INOUT).
    dt : jnp.ndarray
        Time step [s].

    Returns
    -------
    tuple
        ``rain_flux``, ``snow_flux``, ``ice_flux``, ``ice_flux_n`` (updated),
        ``psmlt`` (snow-flux melt diagnostic [kg/kg]), ``pximlt`` (ice-flux
        melt diagnostic [kg/kg]).

    """
    ztmst, _, _, zcons2, _ = microphysics_dt_constants(dt, params)

    # ------------------------------------------------------------
    # 1) Energy-limited melt capacity (per layer) from T - tmelt
    # ------------------------------------------------------------
    ztdif = jnp.maximum(0.0, temperature_previous - c.tmelt)
    melt_capacity = melt_energy_limit_derivative(
        zcons2 * ztdif * pressure_thickness
        / jnp.maximum(lsdcp - lvdcp, params.eps),
        params)

    # ------------------------------------------------------------
    # 2) Melt snow flux -> rain flux
    # ------------------------------------------------------------
    snow_melt_flux = jnp.minimum(params.xsec * snow_flux, melt_capacity)  # ztmp2
    rain_flux = rain_flux + snow_melt_flux
    snow_flux = snow_flux - snow_melt_flux

    # Diagnostic melting in mmr units (as in Fortran): psmlt = dt*grav*melt_flux / pdp
    psmlt = ztmst * c.grav * snow_melt_flux / jnp.maximum(pressure_thickness, params.eps)

    # ------------------------------------------------------------
    # 3) Melt ice-crystal mass flux from above -> (implicitly) rain water
    # ------------------------------------------------------------
    ice_melt_flux = jnp.minimum(params.xsec * ice_flux, melt_capacity)

    # Guarded at a physical minimum flux (1e-9 kg/m2/s), not epsec = 1e-12:
    # the ratio's VJP forms -g*x/(flux*flux), up to 1e24 per call for fluxes
    # just above the old floor (an ice-regime adjoint amplifier). Melting a
    # number flux out of a sub-1e-9 mass flux is physically nothing.
    _min_flux = 1.0e-9
    has_ice_flux = ice_flux > _min_flux
    ice_melt_flux_n = jnp.where(
        has_ice_flux,
        ice_flux_n * ice_melt_flux / jnp.maximum(ice_flux, _min_flux),
        0.0,
    )

    ice_flux = ice_flux - ice_melt_flux
    ice_flux_n = ice_flux_n - ice_melt_flux_n

    # Keep number flux consistent with remaining mass flux
    ice_flux_n = consistency_number_to_mass(pthreshold=params.epsec, pmass=ice_flux, pnumber=ice_flux_n)

    pximlt = ztmst * c.grav * ice_melt_flux / jnp.maximum(pressure_thickness, params.eps)

    return rain_flux, snow_flux, ice_flux, ice_flux_n, psmlt, pximlt


def melt_in_cloud_ice(
    melt_mask: jnp.ndarray,
    ice_cloud_previous: jnp.ndarray,
    icncq: jnp.ndarray,
    icnc: jnp.ndarray,
    qmel: jnp.ndarray,
    cdnc: jnp.ndarray,
    ice_tendency: jnp.ndarray,
    dt: jnp.ndarray,
    params: CloudParams2M,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Melt in-cloud ice mass and crystal number to droplets where ``T > tmelt``.

    The in-cloud half of ECHAM's `melting_snow_and_ice` (F ~1170-1190,
    :func:`melt_falling_flux` has the flux half and the #972/#1110/#1116
    context for the split). Runs BEFORE :func:`sedimentation_ice` in
    `scheme.py`, exactly where ECHAM has it: F 1176's `picnc`/`pxite` are
    INOUT, and F 1227's `zxip1 = pxim1 + ztmst*pxite` (sedimentation's own
    input) reads the melt-adjusted `pxite` this call produces — so a warm
    level's in-cloud ice is melted before any of it can sediment out as a
    still-frozen flux. ``ice_tendency`` here is therefore the PRE-
    sedimentation tendency (just the upstream increment, ECHAM's own
    `pxite` at F 1176, before section 4 touches it) — a call that fed it
    the post-sedimentation tendency instead (jcm's own order from #662
    through the first version of this fix) let a warm level's ice
    sediment before melting, which a local Codex review caught as a
    physical impossibility in ECHAM. #662 finding 2 itself is unaffected:
    that finding was the DISCARDED melt tendency across routines (fixed
    independently of call order), not a claim that ECHAM's own order was
    wrong or that jcm needed a different one. Unlike the flux half, this
    needs an explicit ``melt_mask``: ``ice_cloud_previous`` can be
    positive at any temperature, so there is no natural zero to fall back
    on below ``tmelt``.

    Parameters
    ----------
    melt_mask : jnp.ndarray
        ``T_m1 > tmelt`` (bool).
    ice_cloud_previous : jnp.ndarray
        Step-start in-cloud ice, ECHAM's ``pxim1`` [kg/kg].
    icncq : jnp.ndarray
        Section-1-exit ICNC (before `znidetr`/cirrus-nucleation join), the
        number transferred to droplets when ``melt_mask`` holds [1/m^3].
    icnc : jnp.ndarray
        ICNC (INOUT); ECHAM's own argument is the same value as ``icncq``.
    qmel : jnp.ndarray
        Droplet source rate accumulator from melting ice [1/m^3/s] (INOUT).
    cdnc : jnp.ndarray
        Cloud droplet number concentration [1/m^3] (INOUT).
    ice_tendency : jnp.ndarray
        Pre-sedimentation ice tendency [kg/kg/s] (INOUT) — the upstream
        increment rate only; sedimentation has not run yet.
    dt : jnp.ndarray
        Time step [s].

    Returns
    -------
    tuple
        ``icnc``, ``qmel``, ``cdnc``, ``ice_tendency`` (updated), ``pimlt``
        (in-cloud ice melt diagnostic [kg/kg]).

    """
    ztmst, ztmst_rcp, _, _, _ = microphysics_dt_constants(dt, params)

    ice_mass_candidate = jnp.maximum(ice_cloud_previous + ztmst * ice_tendency, 0.0)
    pimlt = jnp.where(melt_mask, ice_mass_candidate, 0.0)
    ice_tendency = ice_tendency - ztmst_rcp * pimlt

    add_to_cdnc = jnp.where(melt_mask, icncq, 0.0)
    icnc = jnp.where(melt_mask, params.icemin, icnc)
    cdnc = cdnc + add_to_cdnc
    qmel = qmel + ztmst * add_to_cdnc

    return icnc, qmel, cdnc, ice_tendency, pimlt


def melting_snow_and_ice(
    melt_mask: jnp.ndarray,
    temperature_previous: jnp.ndarray,
    ice_cloud_previous: jnp.ndarray,
    pressure_thickness: jnp.ndarray,
    icncq: jnp.ndarray,
    lsdcp: jnp.ndarray,
    lvdcp: jnp.ndarray,
    icnc: jnp.ndarray,
    qmel: jnp.ndarray,
    cdnc: jnp.ndarray,
    rain_flux: jnp.ndarray,
    snow_flux: jnp.ndarray,
    ice_flux: jnp.ndarray,
    ice_flux_n: jnp.ndarray,
    ice_tendency: jnp.ndarray,
    dt: jnp.ndarray,
    params: CloudParams2M,
) -> tuple:
    """Both melt pieces together, for callers that don't need them reordered.

    A thin, numerically-identical convenience wrapper around
    :func:`melt_falling_flux` then :func:`melt_in_cloud_ice` (ECHAM runs the
    two pieces back to back too, F ~1170-1190 — `scheme.py`'s column sweep
    calls them the same way, back to back and before sublimation/
    sedimentation; see both functions' docstrings). This wrapper exists for
    standalone testing and any caller that wants a single call.

    Parameters, returns: identical to the pre-split routine; see
    :func:`melt_falling_flux` and :func:`melt_in_cloud_ice` for what each
    does.
    """
    rain_flux, snow_flux, ice_flux, ice_flux_n, psmlt, pximlt = melt_falling_flux(
        temperature_previous, pressure_thickness, lsdcp, lvdcp,
        rain_flux, snow_flux, ice_flux, ice_flux_n, dt, params,
    )
    icnc, qmel, cdnc, ice_tendency, pimlt = melt_in_cloud_ice(
        melt_mask, ice_cloud_previous, icncq, icnc, qmel, cdnc, ice_tendency,
        dt, params,
    )
    return (
        icnc,
        qmel,
        cdnc,
        rain_flux,
        snow_flux,
        ice_flux,
        ice_flux_n,
        ice_tendency,
        pimlt,
        psmlt,
        pximlt,
    )


def _ice_fall_speed(mean_mass, air_density_correction, params):
    """Ice crystal fall speed [m/s] for a mean crystal mass [kg].

    The three-regime power law of ``sedimentation_ice``
    (mo_cloud_micro_2m.f90:2213-2230), limited to 1 cm/s - 2 m/s.
    """
    ll_small = mean_mass < params.ri_vol_mean_1
    ll_mid = jnp.logical_and(~ll_small, mean_mass < params.ri_vol_mean_2)

    zalfased = jnp.where(ll_small, params.alfased_1, params.alfased_2)
    zalfased = jnp.where(ll_mid, params.alfased_3, zalfased)

    zbetased = jnp.where(ll_small, params.betased_1, params.betased_2)
    zbetased = jnp.where(ll_mid, params.betased_3, zbetased)

    speed = params.fall * zalfased * (mean_mass ** zbetased) * air_density_correction
    return jnp.clip(speed, 0.001, 2.0)


def _sedimentation_ice_form(
    cloud_fraction: jnp.ndarray,          # paclc [0..1]
    air_density_correction: jnp.ndarray,  # paaa  (air-density correction for fall speed)
    pressure_thickness: jnp.ndarray,      # pdp [Pa]
    air_density: jnp.ndarray,             # prho [kg/m^3]
    inv_air_density_rcp: jnp.ndarray,     # prho_rcp [m^3/kg] (1/rho) in ICON naming
    ice_mmr_gridmean: jnp.ndarray,        # pxip1 (INOUT) grid-mean ice mass mixing ratio [kg/kg]
    icnc_in_cloud: jnp.ndarray,           # picnc (INOUT) in-cloud ice crystal number conc. [1/m^3]
    ice_flux: jnp.ndarray,                # pxiflux (INOUT) ice-crystal mass flux into layer from above [kg/m^2/s]
    ice_flux_n: jnp.ndarray,              # pxifluxn (INOUT) ice-crystal number flux into layer from above [1/m^2/s]
    falling_ice_fraction: jnp.ndarray,    # pclcfi (INOUT) fraction of grid box covered by sedimenting/falling ice [0..1]
    dt: jnp.ndarray,                      # ztmst [s]
    params: CloudParams2M,
) -> tuple[
    jnp.ndarray,  # ice_mmr_gridmean (updated) [kg/kg]
    jnp.ndarray,  # icnc_in_cloud (updated) [1/m^3]
    jnp.ndarray,  # ice_flux (updated) [kg/m^2/s]
    jnp.ndarray,  # ice_flux_n (updated) [1/m^2/s]
    jnp.ndarray,  # falling_ice_fraction (updated) [0..1]
    jnp.ndarray,  # ice_sedimentation_rate_in_cloud (pmrateps) [kg/kg]
]:
    """Sedimentation of cloud ice (mass + number) and update of falling-ice fluxes (Lin et al. (1983)).

    This is a JAX port of the Fortran subroutine `sedimentation_ice` from ICON/ECHAM
    (mo_cloud_microphysics_2m). It performs a single sedimentation step for **cloud ice**
    and updates the **falling ice fluxes** (mass and number) entering/leaving the layer.

    Conventions / important details
    -------------------------------
    - `ice_mmr_gridmean` is treated as a **grid-mean** cloud-ice mass mixing ratio [kg/kg] (Fortran `pxip1`).
    - `icnc_in_cloud` is treated as **in-cloud** ice crystal number concentration [1/m^3] (Fortran `picnc`).
      The routine converts it to **grid-mean** via: `zicnc_gridmean = icnc_in_cloud * cloud_fraction`
      for the sedimentation update, then converts back to in-cloud where `cloud_fraction > clc_min`.
    - `ice_flux` and `ice_flux_n` are **falling** ice fluxes coming from above (Fortran `pxiflux`, `pxifluxn`).
      They are updated by adding the flux contribution from sedimentation out of this level.
    - The fall speed depends on an effective mean mass-per-crystal proxy and is limited to [0.001, 2.0] m/s.
      With ``params.sediment_inflow_at_own_speed`` the ice entering from above relaxes at the speed of
      its own mean crystal mass (``ice_flux / ice_flux_n``) instead of the layer's; with
      ``params.sediment_mean_mass_cover_floor`` the layer's mean crystal mass takes the cover
      floored at ``clc_min``.
    - `falling_ice_fraction` is updated with `gridbox_frac_falling_hydrometeor(...)`, consistent with other
      precip/falling-hydrometeor routines in this module.
    - Finally, `ice_flux_n` is passed through `consistency_number_to_mass(...)` to enforce that number flux
      cannot remain nonzero when mass flux is essentially zero (ICON/ECHAM consistency safeguard).

    Parameters
    ----------
    cloud_fraction : array
        Cloud cover `paclc` [0..1].
    air_density_correction : array
        Density correction factor `paaa` used in the ice crystal fall velocity (dimensionless).
    pressure_thickness : array
        Layer pressure thickness `pdp` [Pa].
    air_density : array
        Air density `prho` [kg/m^3].
    inv_air_density_rcp : array
        Inverse air density `prho_rcp` [m^3/kg] (ICON naming; effectively 1/rho).
    ice_mmr_gridmean : array
        Grid-mean ice mass mixing ratio `pxip1` [kg/kg] (INOUT).
    icnc_in_cloud : array
        In-cloud ice crystal number concentration `picnc` [1/m^3] (INOUT).
    ice_flux : array
        Falling-ice *mass* flux entering from above `pxiflux` [kg/m^2/s] (INOUT).
    ice_flux_n : array
        Falling-ice *number* flux entering from above `pxifluxn` [1/m^2/s] (INOUT).
    falling_ice_fraction : array
        Gridbox fraction covered by sedimenting ice `pclcfi` [0..1] (INOUT).
    dt : array or scalar
        Microphysics time step `ztmst` [s].

    Returns
    -------
    ice_mmr_gridmean : array
        Updated grid-mean ice mass mixing ratio [kg/kg].
    icnc_in_cloud : array
        Updated in-cloud ice crystal number concentration [1/m^3].
    ice_flux : array
        Updated falling-ice mass flux [kg/m^2/s].
    ice_flux_n : array
        Updated falling-ice number flux [1/m^2/s].
    falling_ice_fraction : array
        Updated falling-ice fractional coverage [0..1].
    ice_sedimentation_rate_in_cloud : array
        Diagnostic in-cloud sedimented ice amount (`pmrateps`) [kg/kg].
        This is `zxi_delta / max(cloud_fraction, clc_min)` where clouds exist, otherwise the grid-mean `zxi_delta`.
        In ICON/ECHAM it is used for in-cloud scavenging diagnostics. It is
        negative where the layer absorbs more falling ice than it sheds, as
        in ECHAM (mo_cloud_micro_2m.f90:2264-2265).

    """
    # Fortran uses ztmst and zcons2 ( = ztmst * rgrav ) from common timestep constants.
    ztmst, _, _, zcons2, _ = microphysics_dt_constants(dt, params)

    # --- Keep a copy of grid-mean ice before sedimentation
    zxi_bf_sed = ice_mmr_gridmean

    # --- Convert ICNC to grid-mean and enforce minimum
    zicnc_gridmean = icnc_in_cloud * cloud_fraction
    zicnc_gridmean = jnp.maximum(zicnc_gridmean, params.icemin)
    zicnc_gridmean_bf_sed = zicnc_gridmean

    # --- Mean mass per crystal of the ice already in the layer
    # ECHAM divides by the grid-mean number picnc·paclc with the raw cover;
    # ``sediment_mean_mass_cover_floor`` floors the cover at clc_min, the
    # in-cloud convention of the rest of the scheme (see CloudParams2M).
    if params.sediment_mean_mass_cover_floor:
        zicnc_for_mass = jnp.maximum(
            icnc_in_cloud * jnp.maximum(cloud_fraction, params.clc_min), params.icemin)
    else:
        zicnc_for_mass = zicnc_gridmean
    zmmean = air_density * ice_mmr_gridmean / jnp.maximum(zicnc_for_mass, params.eps)
    zmmean = jnp.maximum(zmmean, params.mi)

    # --- Fall speed (mass and number use same here), limited as in Fortran
    zxifallmc = _ice_fall_speed(zmmean, air_density_correction, params)

    # --- Fall speed of the ice falling in from above
    # The step solves dq/dt = g·F/Δp − (g·ρ·v/Δp)·q in closed form for the
    # ice already in the layer (decaying at its speed v) and for the ice that
    # enters it at the constant rate F (relaxing towards F/(ρ·v_in)).
    # ``sediment_inflow_at_own_speed`` False is ECHAM's form, v_in = v: one
    # speed per layer, set by the mean crystal mass of the ice already there.
    # True gives the incoming ice the speed of its own mean crystal mass,
    # pxiflux/pxifluxn (the flux ratio is the concentration ratio because both
    # moments fall at one speed), so its hold-up does not depend on the
    # layer's own ice, which can be a trace with no crystals of its own; see
    # the switch on CloudParams2M. An incoming flux without a number flux has
    # no mean mass and keeps the layer's speed.
    if params.sediment_inflow_at_own_speed:
        has_number = ice_flux_n > 0.0
        zmmean_in = jnp.where(
            has_number,
            ice_flux / jnp.where(has_number, ice_flux_n, 1.0),
            zmmean)
        zmmean_in = jnp.maximum(zmmean_in, params.mi)
        zxifall_in = _ice_fall_speed(zmmean_in, air_density_correction, params)
    else:
        zxifall_in = zxifallmc
    zxifallnc = zxifallmc

    # --- Exponential coefficients (``_in``: the incoming ice; the same
    # numbers as zal1/zal3 when the incoming ice falls at the layer's speed)
    zal1 = ztmst * c.grav * zxifallmc * air_density / jnp.maximum(pressure_thickness, params.eps)
    zal3 = c.grav * ztmst * zxifallnc * air_density / jnp.maximum(pressure_thickness, params.eps)
    zal1_in = ztmst * c.grav * zxifall_in * air_density / jnp.maximum(pressure_thickness, params.eps)
    zal3_in = c.grav * ztmst * zxifall_in * air_density / jnp.maximum(pressure_thickness, params.eps)

    # --- Incoming-flux "equilibria" (MERGE to 0 if fall speed is too small)
    ll_mass = zxifall_in > params.eps
    zal2_raw = ice_flux * inv_air_density_rcp / jnp.maximum(zxifall_in, params.eps)
    zal2 = jnp.where(ll_mass, zal2_raw, 0.0)

    ll_num = zxifall_in > params.eps
    zal4_raw = ice_flux_n / jnp.maximum(zxifall_in, params.eps)
    zal4 = jnp.where(ll_num, zal4_raw, 0.0)

    # --- Update grid-mean ice mmr and grid-mean ICNC via relaxation form
    exp1 = jnp.exp(-zal1)
    exp3 = jnp.exp(-zal3)
    exp1_in = jnp.exp(-zal1_in)
    exp3_in = jnp.exp(-zal3_in)

    ice_mmr_gridmean = ice_mmr_gridmean * exp1 + zal2 * (1.0 - exp1_in)
    zicnc_gridmean = zicnc_gridmean * exp3 + zal4 * (1.0 - exp3_in)

    # --- Convert back to in-cloud ICNC where cloud fraction is meaningful
    has_cloud = cloud_fraction > params.clc_min
    icnc_in_cloud_candidate = zicnc_gridmean / jnp.maximum(cloud_fraction, params.clc_min)
    icnc_in_cloud = jnp.where(has_cloud, icnc_in_cloud_candidate, zicnc_gridmean)

    # --- Sedimented grid-mean amount
    # zxi_delta can be negative if the incoming flux equilibrium (zal2) exceeds
    # the initial ice content — the layer gains more mass from above than it loses.
    # In that case zxiflx_from_level would be negative (net absorption), which would
    # *reduce* the outgoing flux below the incoming flux. This is physically valid
    # (the layer is a net sink), but the outgoing flux itself cannot go below zero.
    zxi_delta = zxi_bf_sed - ice_mmr_gridmean

    # --- Flux contribution from this level (can be negative = net absorption from above)
    zxiflx_from_level = zcons2 * zxi_delta * pressure_thickness

    # --- In-cloud sedimentation diagnostic (pmrateps in Fortran)
    # Signed, as ECHAM has it (mo_cloud_micro_2m.f90:2258-2265): negative
    # where the layer absorbs more of the falling ice than it sheds. It
    # seeds the in-cloud snow-formation ledger (``zmrateps``) where the cold
    # chain does not overwrite it, so the published ledger
    # ``clouds.incloud_snow_formation`` can be negative. Its JAM consumers
    # floor the snow part on its own, apart from the liquid rain-formation
    # and riming parts, as HAM does (mo_hammoz_wetdep.f90:428-435).
    pmrateps_in_cloud = zxi_delta / jnp.maximum(cloud_fraction, params.clc_min)
    ice_sedimentation_rate_in_cloud = jnp.where(has_cloud, pmrateps_in_cloud, zxi_delta)

    # --- Update fraction covered by falling ice
    # ECHAM passes the signed flux from this level (2275-2277). An
    # absorbing level (negative contribution) keeps the incoming cover as
    # the "from above" share and weights it against the level's own cover
    # over the smaller total flux: the cover rises where the level's cloud
    # fraction is below the incoming cover and falls where it is above,
    # down to 0 at the [0, 1] clip inside the helper. A cover clipped to 0
    # switches off falling-ice sublimation (ll_falling_ice) in the levels
    # below while ice still falls, until a level sheds ice of its own —
    # ECHAM's behaviour, kept.
    falling_ice_fraction = gridbox_frac_falling_hydrometeor(
        precip_flux_from_above=ice_flux,
        precip_frac_from_above=falling_ice_fraction,
        precip_flux_from_level=zxiflx_from_level,
        precip_frac_from_level=cloud_fraction,
        params=params,
    )

    # --- Update mass flux
    # The outgoing flux = incoming + sedimented out of this level (negative
    # where the level absorbs). ECHAM adds without a floor (2279). In exact
    # arithmetic it cannot go negative: the relaxation keeps a fraction of
    # at least 1 − (1 − e^{-a})/a of the incoming flux falling through, so
    # the floor is a guard against round-off only.
    ice_flux = jnp.maximum(ice_flux + zxiflx_from_level, 0.0)

    # --- Update number flux
    # Same logic: delta_n can be negative (layer absorbs crystals from above).
    # Outgoing number flux cannot go below zero.
    delta_n = zcons2 * (zicnc_gridmean_bf_sed - zicnc_gridmean) * pressure_thickness * inv_air_density_rcp
    ice_flux_n = jnp.maximum(ice_flux_n + delta_n, 0.0)

    # --- Enforce mass/number consistency
    ice_flux_n = consistency_number_to_mass(pthreshold=params.epsec, pmass=ice_flux, pnumber=ice_flux_n)

    return (
        ice_mmr_gridmean,
        icnc_in_cloud,
        ice_flux,
        ice_flux_n,
        falling_ice_fraction,
        ice_sedimentation_rate_in_cloud,
    )


def sedimentation_ice(
    cloud_fraction, air_density_correction, pressure_thickness, air_density,
    inv_air_density_rcp, ice_mmr_gridmean, icnc_in_cloud, ice_flux, ice_flux_n,
    falling_ice_fraction, dt, params: CloudParams2M,
):
    """Sedimentation of cloud ice (mass + number) and the falling-ice fluxes.

    Arguments, outputs and conventions are those of the ECHAM routine
    (mo_cloud_micro_2m.f90::sedimentation_ice), documented on
    :func:`_sedimentation_ice_form`, which computes it.

    The value is the form the two forward switches select
    (``params.sediment_inflow_at_own_speed`` and
    ``params.sediment_mean_mass_cover_floor``; both ``False`` is ECHAM's).

    The derivative, with ``params.sediment_surrogate_derivative`` (default
    ``False``; see that field for why), is that of the two-population form, both forward switches on,
    evaluated at the same inputs: every output keeps the selected form's value
    bit for bit and carries the two-population form's tangent
    (:func:`jcm.physics.surrogate_gradient.with_surrogate_gradient`). ECHAM
    relaxes the incoming flux at the speed of the ice already in the layer,
    and where that ice is a trace with no crystals of its own, or its cover is
    far below ``clc_min``, the speed and with it the hold-up of the incoming
    ice follow a vanishing quantity: one step has a gain of 10^2-10^3 on the
    layer's ice and of 10-20 through its cover (#1281), although the value
    barely moves. The two-population form has the same value wherever the
    resident and incoming crystals are alike and the cover is above
    ``clc_min``, and no such gain. With both forward switches on the selected
    form is the two-population form and the derivative is its own; with one
    on, the derivative is still the two-population form's. ``False`` (the
    default) gives the exact derivative of the selected form.
    """
    args = (cloud_fraction, air_density_correction, pressure_thickness, air_density,
            inv_air_density_rcp, ice_mmr_gridmean, icnc_in_cloud, ice_flux, ice_flux_n,
            falling_ice_fraction, dt, params)
    both_on = params.sediment_inflow_at_own_speed and params.sediment_mean_mass_cover_floor
    if not params.sediment_surrogate_derivative or both_on:
        return _sedimentation_ice_form(*args)

    def surrogate(*a):
        p = a[-1].replace(sediment_inflow_at_own_speed=True,
                          sediment_mean_mass_cover_floor=True)
        return _sedimentation_ice_form(*a[:-1], p)

    return with_surrogate_gradient(_sedimentation_ice_form, surrogate)(*args)

