"""Flux calculations and tendency updates for Tiedtke-Nordeng convection

This module implements:
- Final mass flux adjustments
- Temperature and moisture tendency calculations
- Momentum transport
- Precipitation and cloud water/ice partitioning

Based on ICON mo_cufluxdts.f90

"""

import jax
import jax.numpy as jnp
from jax import lax
from typing import Tuple

import jcm.constants as c
from jcm.utils import level_scan, scan_unroll
from jcm.guarded_math import clamped_divide, guarded_sqrt, held_below, masked_divide
from jcm.physics.thermodynamics import moist_isobaric_heat_capacity
from .tiedtke_nordeng import ConvectionParameters, ConvectionTendencies
from .updraft import UpdatedraftState, column_environment
from .downdraft import DowndraftState
from .half_levels import HalfLevelEnvironment
from .types import ECHAM_CEVAPCU_COEFFICIENT

#: Floor on the assumed updraft velocity inside :func:`updraft_area_cover`'s
#: division [m/s]: a slower "updraft" is not one, and a tiny epsilon there
#: would put the guarded-division VJP in the float32 squared-underflow window
#: (the double-where NaN class, jax-gcm#558/#559). Matches the wet-deposition
#: port's floor so the shared cover is identical on both sides.
_UPDRAFT_VELOCITY_FLOOR = 0.01
#: Floor guarding the sub-cloud-taper mass-ratio denominator [Pa or kg/m²].
_MASS_EPS = 1.0e-30
#: Sub-cloud mass [Pa or kg/m²] at or below which the taper's mass ratio is a
#: constant in the derivative: far below the mass of the thinnest model layer
#: (~1 Pa at the model top, 1e2 Pa near the surface), where the sub-cloud
#: column is a single layer's roundoff.
_TAPER_MASS_HOLD = 1.0e-3
#: Precipitation flux [kg m-2 s-1] at or below which the sub-cloud rain flux
#: and the shaft's rain are empty for the derivative of their intensive
#: properties (the fraction evaporated, the flux per unit shaft area): 1e-12
#: kg m-2 s-1 is ~3e-5 mm per year of rain.
_RAIN_FLUX_HOLD = 1.0e-12
#: A rain shaft only exists where the updraft area is positive; below this the
#: column carries no plume there and the sub-cloud evaporation is switched off
#: (its safe-cover substitution keeps the discarded lane's VJP finite).
_COVER_FLOOR = 1.0e-12


def updraft_area_cover(
    mass_flux_up: jnp.ndarray,       # (nlev, *horiz) updraft flux, top-first [kg/m²/s]
    density: jnp.ndarray,            # (nlev, *horiz) density in the shaft [kg/m³]
    ktype: jnp.ndarray,             # (*horiz) convection type (3 = mid-level)
    layer_weight: jnp.ndarray,       # (nlev, *horiz) per-layer mass ∝ Δp [kg/m² or Pa]
    updraft_velocity: jnp.ndarray,   # assumed in-cloud updraft speed ``zwu`` [m/s]
) -> jnp.ndarray:
    """Fraction of the grid box occupied by the convective updraft/rain shaft.

    ECHAM ``cuflx`` (``mo_cufluxdts.f90:417``) estimates the updraft area
    from the mass flux and a prescribed updraft speed,
    ``zcucov = pmfu / (zwu·zrhou)`` with ``zwu`` the assumed in-cloud
    velocity (line 166, 2 m/s) and ``zrhou`` the density in the shaft.
    ECHAM reuses this as the footprint of the sub-cloud rain evaporation
    under the HAM submodel, and HAMMOZ ``prep_wetdep_hydro`` reuses the
    identical quantity for the convective wet deposition — so the two
    share one implementation here.

    The mass flux ECHAM feeds this is the plume's own profile through the
    cloud and, below cloud base, a taper that decreases linearly in
    pressure from the cloud-base value to zero at the surface
    (``pmfu(jk) = pmfu(kcbot)·zzp``, ``zzp = (p_s − p_half(jk)) /
    (p_s − p_half(kcbot))``, squared for mid-level convection;
    ``mo_cufluxdts.f90:233-239``) — the updraft draws its air from the
    whole sub-cloud layer, so the shaft below the base keeps its footprint
    and tapers to the surface. The supplied ``mass_flux_up`` carries only
    the plume profile (zero below cloud base), so that taper is rebuilt
    here from the layer masses: ``p_s − p_half(k) = g·Σ_{j≥k} m_j``, so the
    pressure ratio equals the ratio of the air mass below the two
    interfaces. ``layer_weight`` must therefore be proportional to the TRUE
    half-level thickness ``Δp = p_half(k+1) − p_half(k)`` of each layer —
    the moist-air ``pressure_thickness`` diagnostic (unfloored ``Δp``), the
    same layer mass the cudtdq ledger divides by — and not
    ``ρ·layer_thickness`` where that thickness carries the moist-air 10 m
    floor: the cumulative sum here turns any per-layer thickness error into
    a systematic bias in ``p_s − p_half`` on every stretched (hybrid) grid.
    Levels are top-first and ``mass_flux_up[k]`` is the flux through the TOP
    interface of layer ``k``; the cloud base is the lowest interface (largest
    index) with a non-zero flux.

    ``density`` is left to the caller: the sub-cloud evaporation inside the
    convection scheme has the updraft temperature available and passes the
    true updraft density ``zrhou = p/(rd·ptu)``, whereas the wet-deposition
    port has only the environment density and passes that as a stand-in
    (a few-per-cent difference over the ~2 % the assumed ``zwu`` already
    dominates).

    Not clipped: ``cuflx`` applies no clamp, and the evaporation uses the
    raw area. Callers that need a cover *fraction* (the wet deposition)
    clip to ``[0, 1]`` themselves. Broadcasting-native (vertical on axis 0).
    """
    # A negative updraft mass flux is not a plume; the Tiedtke ledger is
    # non-negative by construction, so this only pins the contract.
    mass_flux_up = jnp.maximum(mass_flux_up, 0.0)
    nlev = mass_flux_up.shape[0]
    idx = jnp.arange(nlev).reshape((nlev,) + (1,) * (mass_flux_up.ndim - 1))
    active = mass_flux_up > 0.0
    # Cloud base = lowest active level (largest index, top-first order);
    # -1 where the column carries no plume, which leaves every level with a
    # zero flux and hence zero cover.
    kbase = jnp.max(jnp.where(active, idx, -1), axis=0)
    take = jnp.maximum(kbase, 0)[jnp.newaxis]
    mfu_base = jnp.take_along_axis(mass_flux_up, take, axis=0)[0]
    # Air mass below each layer's TOP interface (the layer itself included).
    mass_below = jnp.cumsum(layer_weight[::-1], axis=0)[::-1]
    mass_below_base = jnp.take_along_axis(mass_below, take, axis=0)[0]
    zzp = clamped_divide(mass_below, mass_below_base, floor=_MASS_EPS,
                         hold=_TAPER_MASS_HOLD)
    zzp = jnp.where(ktype == 3, zzp * zzp, zzp)
    sub_cloud = (idx > kbase) & (kbase >= 0)
    mfu_eff = jnp.where(sub_cloud, mfu_base * zzp, mass_flux_up)
    w_u = jnp.maximum(updraft_velocity, _UPDRAFT_VELOCITY_FLOOR)
    return mfu_eff / (w_u * density)


def subcloud_taper(
    flux: jnp.ndarray,           # (nlev, *horiz) half-level flux, top-first
    kbase: jnp.ndarray,          # (*horiz) cloud-base interface kcbot
    ktype: jnp.ndarray,          # (*horiz) convection type (3 = mid-level)
    pressure_half: jnp.ndarray,  # (nlev + 1, *horiz) interface pressures
) -> jnp.ndarray:
    """ECHAM ``cuflx``'s sub-cloud taper of an updraft flux.

    Below the cloud-base interface the flux is its cloud-base value times
    ``zzp = (p_s − p_half(k))/(p_s − p_half(kcbot))``, squared for mid-level
    convection (mo_cufluxdts.f90:237-248): the plume draws its air from the
    whole sub-cloud layer, reaching zero at the surface. Entry ``k`` of the
    flux is its value at the TOP interface of layer ``k``; everything at and
    above ``kbase`` is returned unchanged. Broadcasting-native (vertical on
    axis 0), so the scheme's single columns and the term's ``(nlev, ncols)``
    blocks share it.
    """
    nlev = flux.shape[0]
    shape = (nlev,) + (1,) * (flux.ndim - 1)
    levels = jnp.arange(nlev).reshape(shape)
    kb = jnp.asarray(kbase)[jnp.newaxis]
    ps = pressure_half[-1:]
    p_base = jnp.take_along_axis(pressure_half, kb, axis=0)
    zzp = clamped_divide(ps - pressure_half[:-1], ps - p_base,
                         floor=_MASS_EPS, hold=_TAPER_MASS_HOLD)
    zzp = jnp.where(jnp.asarray(ktype)[jnp.newaxis] == 3, zzp * zzp, zzp)
    flux_base = jnp.take_along_axis(flux, kb, axis=0)
    return jnp.where(levels > kb, flux_base * zzp, flux)


def calculate_precipitation_rate(
    updraft_state: UpdatedraftState,
    kbase: int,
    dt: float,
    config: ConvectionParameters
) -> jnp.ndarray:
    """Calculate surface precipitation rate from convection.

    Sums the per-layer ``pdmfup`` (precipitation generated in the
    updraft, kg/m²/s) computed inside ``calculate_updraft``. Each layer
    converts a fraction ``cprcon * g * dz / (1 + cprcon * g * dz)`` of
    its liquid water content to precip, mirroring ECHAM
    ``mo_cuascent.f90`` lines 454-457. The column integral of those
    per-layer rates is the surface rain mass flux.

    Args:
        updraft_state: Updraft calculation results (with per-layer
            ``pdmfup`` precip generation already computed).
        kbase: Cloud base level (unused — kept for backwards-compat).
        dt: Time step (s) (unused — kept for backwards-compat).
        config: Convection configuration (unused — kept for
            backwards-compat).

    Returns:
        Surface precipitation rate (kg/m²/s).

    """
    return jnp.sum(updraft_state.pdmfup)


def cevapcu_profile(eta: jnp.ndarray,
                    coefficient=ECHAM_CEVAPCU_COEFFICIENT) -> jnp.ndarray:
    """ECHAM's level-dependent rain-evaporation coefficient ``cevapcu(jk)``.

    ``coefficient·261·√(10³/(38.3·0.293)·√eta)·0.5/g`` (``iniphy.f90:87-89``)
    in [(kg m⁻² s⁻¹)^½ Pa⁻¹], the factor of ``Δp·(qs − q)`` that
    :func:`convective_precip_fluxes` subtracts from the square root of the
    rain intensity. ECHAM hard-codes ``coefficient = 1.93E-6``
    (:data:`~jcm.physics.convection.tiedtke_nordeng.types.ECHAM_CEVAPCU_COEFFICIENT`);
    here it is the differentiable ``ConvectionParameters.cevapcu``, which
    scales the whole profile. ``eta`` is clipped to [1e-4, 1] so the double
    square root keeps a finite derivative at a vanishing pressure.

    Args:
        eta: Hybrid full-level coordinate ``ceta`` (``p/p_s`` of the column).
        coefficient: Leading coefficient (see above).

    Returns:
        The profile, shaped like ``eta``.

    """
    return (
        coefficient * 261.0
        * jnp.sqrt(1.0e3 / (38.3 * 0.293) * jnp.sqrt(jnp.clip(eta, 1e-4, 1.0)))
        * 0.5 / c.grav
    )


def convective_precip_fluxes(
    temperature: jnp.ndarray,
    humidity: jnp.ndarray,
    pressure: jnp.ndarray,
    dp_lev: jnp.ndarray,
    kbase: int,
    pdmfup: jnp.ndarray,
    pdmfdp: jnp.ndarray,
    dt: float,
    updraft_temperature: jnp.ndarray | None = None,
    updraft_mass_flux: jnp.ndarray | None = None,
    ktype: jnp.ndarray | None = None,
    updraft_velocity: jnp.ndarray = 2.0,
    use_updraft_cover: bool = False,
    updraft_layer_mass: jnp.ndarray | None = None,
    surface_pressure: jnp.ndarray | None = None,
    cevapcu_coefficient: jnp.ndarray = ECHAM_CEVAPCU_COEFFICIENT,
    conservative_downdraft: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray,
           jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """ECHAM ``cuflx`` precipitation budget (mo_cufluxdts.f90:265-491).

    Walks the column top→bottom three times, exactly as the Fortran:

    1. Partition newly generated precip (``pdmfup + pdmfdp``) into rain or
       snow by the full-level environment temperature; melt falling snow
       where ``T > tmelt + 2`` at the rate the layer's heat content allows
       (``zcons1`` form), recording the per-layer melt ``pdpmel`` whose
       ``−alf·pdpmel`` heat sink cudtdq applies.
    2. Below cloud base, evaporate the total precip flux with ECHAM's
       Kessler chain: the square root of the per-cover rain intensity is
       depleted linearly by ``cevapcu(k)·Δp·(qs−q)`` and squared back,
       capped so the layer is not moistened beyond 80 % of saturation in
       one step. The evaporated amount is charged (negative) into
       ``pdmfup`` so the same cudtdq ledger cools/moistens the layer.
       ``cevapcu`` is ECHAM's level-dependent profile (iniphy.f90:87-89;
       :func:`cevapcu_profile`), NOT a linear rate coefficient; its leading
       coefficient is the ``cevapcu_coefficient`` argument.
    3. Deplete the surface rain/snow fluxes proportionally by the total
       sub-cloud evaporation.

    Args:
        temperature: Full-level environment temperature [K] (TOA-first).
        humidity: Environment specific humidity [kg/kg].
        pressure: Full-level pressure [Pa].
        dp_lev: True per-layer pressure thickness ``Δp = p_half(k+1) −
            p_half(k)`` [Pa] (ECHAM ``paphp1(jk+1) − paphp1(jk)``).
        kbase: Cloud-base interface index ``kcbot`` (the evaporation acts in
            the layers at and below it).
        pdmfup: Per-layer updraft precip generation [kg/m²/s] (≥ 0).
        pdmfdp: Per-layer downdraft precip sink [kg/m²/s] (≤ 0).
        dt: Time step [s].
        updraft_temperature: Updraft temperature ``ptu`` [K] (TOA-first),
            used to build the updraft density for the sub-cloud
            evaporation cover; only read when ``use_updraft_cover``.
        updraft_mass_flux: Updraft mass flux ``pmfu`` [kg/m²/s]
            (TOA-first), the plume profile from which the updraft-area
            cover is built; only read when ``use_updraft_cover``.
        ktype: Convection type (1=deep, 2=shallow, 3=mid); selects the
            mid-level sub-cloud taper squaring in the cover.
        updraft_velocity: Assumed in-cloud updraft speed ``zwu`` [m/s].
        use_updraft_cover: When ``True`` the sub-cloud rain-evaporation
            footprint is the updraft area ``pmfu/(zwu·zrhou)`` — ECHAM's
            ``lham`` branch (``mo_cufluxdts.f90:416-417``); when ``False``
            it is ECHAM's non-HAM constant ``zcucov = 0.05`` (line 419).
        updraft_layer_mass: Per-layer air mass ∝ the true half-level
            ``Δp`` (``Δp/g`` [kg/m²]), the taper weight for the cover's
            sub-cloud ``p_s − p_half`` reconstruction. Required when
            ``use_updraft_cover``; the ledger passes ``dp_lev / g``.
        surface_pressure: The column's surface (bottom interface) pressure
            [Pa], the denominator of the ``cevapcu`` profile's ``eta``. The
            ledger passes it; without it the lowest full-level pressure
            stands in.
        cevapcu_coefficient: Leading coefficient of the ``cevapcu`` profile
            (ECHAM's ``1.93E-6``; the ledger passes
            ``ConvectionParameters.cevapcu``). It scales the whole profile,
            so it sets how fast rain evaporates below cloud base.
        conservative_downdraft: When ``True`` (the default;
            ``ConvectionParameters.conservative_downdraft_uptake``), pass 1
            below bounds the downdraft's per-level rain/snow uptake
            (``pdmfdp``) by the phase-split flux actually accumulated so far
            plus that level's own generation, so the running ``zrfl``/
            ``zsfl`` sums this function floors at the surface can never go
            negative in the first place — the conservative deviation from
            ECHAM tracked by #912. ``False`` reproduces ECHAM's own
            behaviour bit-for-bit: the unclipped ``pdmfup + pdmfdp`` running
            sum, floored only at the surface, which is where a downdraft
            whose (first-ascent-based, scaled) uptake exceeds the final
            ascent's rain creates water.

    Returns:
        ``(rain_sfc, snow_sfc, prain, pdpmel, pdmfup_adj, precip_flux,
        floor_source, evap_fraction, pdmfdp_adj)`` — surface rain and snow
        fluxes, the production-only diagnostic ``prain``, the per-layer snow
        melt, ``pdmfup`` including the (negative) sub-cloud evaporation
        increments, the total (rain + snow) precipitation flux ENTERING each
        layer from above, the column water [kg/m²/s] that ``cuflx``'s
        non-negative floor on the rain and snow fluxes creates when the
        downdraft takes up more rain than the plume generates (zero when
        ``conservative_downdraft``), the per-layer fraction of the falling
        precipitation that evaporates or sublimates there — HAMMOZ's
        ``prevap`` (see below) — and ``pdmfdp`` as actually applied to the
        rain/snow ledger (bounded when ``conservative_downdraft``, else
        identical to the ``pdmfdp`` argument): the heat/moisture tendency
        ledger must use THIS, not the raw argument, so the same bound that
        keeps the floor from creating water also keeps the latent-heat and
        moisture sources consistent with it.

    """
    nlev = len(temperature)
    # ECHAM ``zcons1 = cpd/(alf·grav·dt)`` (mo_cufluxdts.f90:146); the moist
    # factor ``(1 + vtmpc2·pqen)`` is applied per layer in ``zfac`` below
    # (line 303), with the PROVISIONAL humidity ``pqen`` exactly as there.
    zcons1 = c.cpd / (c.alhf * c.grav * dt)
    zcons2 = 1.0 / (c.grav * dt)
    ztmelp2 = c.tmelt + 2.0
    # Fractional precip cover for the sub-cloud Kessler evaporation
    # (mo_cufluxdts.f90:414-420). ECHAM keys it on the HAM submodel:
    #   * plain ECHAM (``.NOT.lham``): the constant ``zcucov = 0.05``;
    #   * with HAM active (``lham``): the updraft AREA
    #     ``pmfu/(zwu·zrhou)``, ``zrhou = p/(rd·ptu)`` the updraft density
    #     (lines 406-407), ``zwu`` the assumed in-cloud updraft speed
    #     (line 166) — the same footprint the JAM convective wet
    #     deposition uses (jax-gcm#812). ``use_updraft_cover`` mirrors that
    #     compile-time ``lham`` switch (set on ``TiedtkeConvection`` when the
    #     JAM chain is composed). Below cloud base the plume profile carries
    #     cuini's initial ``ptu = ptenh`` (ECHAM's own sub-cloud ``ptu`` is the
    #     dry-lifted parcel, within a few tenths of a kelvin of it — a
    #     negligible difference in a density); the full-level temperature is
    #     the fallback for callers passing an unset (zero) profile. The cover
    #     is a per-level array here.
    if use_updraft_cover:
        if updraft_layer_mass is None:
            # The ledger's dp_lev is NOT a valid taper weight (see the
            # docstring); silently substituting it would reintroduce the
            # stretched-grid bias this argument exists to prevent.
            raise ValueError(
                "use_updraft_cover=True requires updraft_layer_mass — the "
                "true per-layer air mass (∝ half-level Δp) for the "
                "sub-cloud taper."
            )
        t_rho = jnp.where(updraft_temperature > 1.0, updraft_temperature,
                          temperature)
        rho_updraft = pressure / (c.rd * t_rho)
        zcucov_lev = updraft_area_cover(
            updraft_mass_flux, rho_updraft, ktype, updraft_layer_mass,
            updraft_velocity,
        )
    else:
        zcucov_lev = jnp.full_like(dp_lev, 0.05)

    from .tiedtke_nordeng import saturation_mixing_ratio
    qs_env = jax.vmap(saturation_mixing_ratio)(pressure, temperature)

    # ECHAM cevapcu(jk) profile (iniphy.f90:87-89). ECHAM's ``ceta`` is the
    # grid's full-level hybrid coordinate, ``a/101325 + b`` at the layer
    # midpoint (mo_hyb.f90:212-220); the column's own ``p/p_s`` is that value
    # exactly on a sigma grid and at the reference surface pressure on a
    # hybrid one.
    p_surface = pressure[-1] if surface_pressure is None else surface_pressure
    eta = pressure / jnp.maximum(p_surface, 1.0)
    cevapcu = cevapcu_profile(eta, cevapcu_coefficient)

    # --- pass 1: rain/snow partition + melting (cuflx 296-313) ------------
    def partition_step(carry, xs):
        zrfl, zsfl = carry
        gen, T_k, q_k, dp_k = xs
        warm = T_k > c.tmelt
        zrfl = jnp.where(warm, zrfl + gen, zrfl)
        zsfl = jnp.where(warm, zsfl, zsfl + gen)
        zfac = zcons1 * (1.0 + c.vtmpc2 * q_k) * dp_k
        zsnmlt = jnp.where(
            warm & (zsfl > 0.0),
            jnp.minimum(zsfl, zfac * jnp.maximum(T_k - ztmelp2, 0.0)),
            0.0,
        )
        zsfl = zsfl - zsnmlt
        zrfl = zrfl + zsnmlt
        return (zrfl, zsfl), (zsnmlt, zrfl, zsfl)

    _unroll = scan_unroll(nlev)

    def run_partition(dn):
        gen = pdmfup + dn
        return level_scan(
            partition_step, (jnp.zeros(()), jnp.zeros(())),
            (gen, temperature, humidity, dp_lev),
            unroll=_unroll,
        )

    # ECHAM's own (unclipped) trajectory: whether the column needs any
    # correction at all is decided from THIS, not from an intermediate
    # value — a phase that dips negative partway down the column and is
    # repaid by generation further down (recovering before reaching the
    # surface) is not a defect to fix, since ECHAM's floor only ever looks
    # at the final (surface) total (mo_cufluxdts.f90:324-325).
    (prfl_raw, psfl_raw), _raw_outputs = run_partition(pdmfdp)

    if conservative_downdraft:
        # Bound the downdraft's uptake by the rain the FINAL ascent
        # generates (#912): wherever the (first-ascent-scaled, not re-run)
        # downdraft's cumulative uptake exceeds what reaches the surface,
        # forgive exactly that shortfall — per phase, since ECHAM's floor
        # acts on rain and snow independently — by reducing the magnitude
        # of ``pdmfdp`` (less uptake) at the DEEPEST matching-phase
        # downdraft-active levels first, working upward until the deficit
        # is exhausted. This is a level-by-level bound on the uptake that
        # is EXACTLY a no-op wherever the column's final total was already
        # non-negative (deficit = 0, nothing to forgive), so it cannot move
        # a case the floor below never would have caught; where the floor
        # would have caught one, it eliminates the shortfall at its source
        # instead of letting ``cudtdq`` charge an unfloored amount the
        # surface flux never saw.
        deficit_rain = jnp.maximum(-prfl_raw, 0.0)
        deficit_snow = jnp.maximum(-psfl_raw, 0.0)
        warm = temperature > c.tmelt
        uptake = -jnp.minimum(pdmfdp, 0.0)   # magnitude of the uptake, >= 0
        avail_rain = jnp.where(warm, uptake, 0.0)
        avail_snow = jnp.where(warm, 0.0, uptake)

        def allocate(avail, deficit):
            """Forgive ``avail`` from the bottom (surface) upward, up to
            ``deficit`` in total — a reverse (bottom-first) scan over the
            TOA-first ``avail`` profile.
            """
            def step(remaining, a):
                take = jnp.minimum(remaining, a)
                return remaining - take, take
            _, forgiven = level_scan(
                step, deficit, jnp.flip(avail, axis=0), unroll=_unroll,
            )
            return jnp.flip(forgiven, axis=0)

        forgive = allocate(avail_rain, deficit_rain) + allocate(
            avail_snow, deficit_snow)
        pdmfdp_corrected = pdmfdp + forgive
        # Only re-run the partition when there is something to forgive:
        # ``lax.cond`` (not a ``jnp.where`` blend of the two trajectories)
        # keeps the no-deficit case bit-identical to the raw run above
        # rather than merely numerically equal — the two differ at float
        # round-off (confirmed on the 758-column reference set), and this
        # scheme feeds a chaotic 80-day column integration where even a
        # round-off-level perturbation is visible in the trajectory
        # (rce_test.py). A case the deviation does not apply to must not
        # move AT ALL, not just negligibly.
        needs_fix = (deficit_rain > 0.0) | (deficit_snow > 0.0)

        def _fixed():
            return run_partition(pdmfdp_corrected)

        def _unfixed():
            return (prfl_raw, psfl_raw), _raw_outputs

        (prfl, psfl), (pdpmel, rain_lev, snow_lev) = lax.cond(
            needs_fix, _fixed, _unfixed)
        pdmfdp_adj = jnp.where(needs_fix, pdmfdp_corrected, pdmfdp)
    else:
        # ECHAM's own (non-conservative) behaviour: the unclipped downdraft
        # uptake, floored only at the surface below — where it can create
        # water (#912).
        pdmfdp_adj = pdmfdp
        prfl, psfl = prfl_raw, psfl_raw
        pdpmel, rain_lev, snow_lev = _raw_outputs

    # ``cuflx`` floors each phase's flux at zero (mo_cufluxdts.f90:324-325).
    # ECHAM's ledger vapour and heat sources are ``pdmfup + pdmfdp``
    # unfloored, so wherever the downdraft's rain uptake exceeds what the
    # plume generates the floor creates the difference as water: the surface
    # precipitation no longer equals the column's water loss. ECHAM has the
    # same floor; ``cumastr`` scales the first ascent's downdraft to the
    # closed flux and re-runs ``cuasc`` (mo_cumastr.f90:944-986), and a
    # second ascent that rains less than the scaled downdraft takes up (a
    # deep-to-shallow demotion with its larger entrainment) drives the flux
    # negative. With ``conservative_downdraft`` the forgiveness above already
    # cancels the deficit it was sized from (up to float round-off), so this
    # floor is a no-op and ``floor_source`` reads ~0; with it off this
    # reproduces ECHAM's created-water bug bit-for-bit, returned so the
    # column budget can still be closed by hand (#912).
    #
    # With ``conservative_downdraft`` the pre-floor flux is zero up to
    # rounding, so a plain ``maximum(-flux, 0)`` would pass ``0.5`` or ``1`` or
    # ``0`` times the flux's whole tangent (a tie at exactly 0, or the sign
    # of a rounding residue) to a quantity that is zero for every
    # perturbation. The water the floor creates is therefore differentiated
    # only where it exceeds ``_RAIN_FLUX_HOLD``, and its value is the plain
    # floor's (a NaN flux stays NaN).
    def _created_water(flux):
        created = jnp.where(~(flux >= 0.0), -flux, 0.0)
        return held_below(created, _RAIN_FLUX_HOLD)

    floor_source = _created_water(prfl) + _created_water(psfl)
    prfl = jnp.maximum(prfl, 0.0)
    psfl = jnp.maximum(psfl, 0.0)
    prain = jnp.sum(jnp.maximum(pdmfup, 0.0))

    # --- pass 2: sub-cloud Kessler evaporation (cuflx 411-440) ------------
    k_idx = jnp.arange(nlev)

    def evap_step(zpsubcl, xs):
        k, qs_k, q_k, dp_k, cevap_k, cov_k = xs
        # A rain shaft needs a positive cover; where the column carries no
        # plume the updraft-area cover is exactly zero and the constant
        # cover is 0.05, so this only ever masks the empty updraft-cover
        # lanes (below/outside the plume).
        has_shaft = cov_k > _COVER_FLOOR
        active = (k >= kbase) & (zpsubcl > 1e-20) & has_shaft
        # Substitute a safe unit cover on the discarded lanes so the
        # sqrt-division never sees a zero denominator; those lanes are
        # masked out of ``zdrfl``/``zpsubcl`` below, so the substitution is
        # invisible except that it keeps the VJP finite (the double-where
        # NaN-gradient guard, jax-gcm#558/#559).
        cov_safe = jnp.where(has_shaft, cov_k, 1.0)
        zrfl = zpsubcl
        # The root is of the rain flux per unit shaft area; its slope
        # ``0.5/sqrt(x)`` is held where that flux is empty
        # (``_RAIN_FLUX_HOLD``) while the value keeps ECHAM's floor.
        zrnew = (
            jnp.maximum(
                0.0,
                guarded_sqrt(
                    jnp.maximum(jnp.maximum(zrfl, 0.0) / cov_safe, 1.0e-30),
                    hold=_RAIN_FLUX_HOLD)
                - cevap_k * dp_k * jnp.maximum(qs_k - q_k, 0.0),
            ) ** 2
        ) * cov_safe
        zrmin = zrfl - cov_safe * jnp.maximum(0.8 * qs_k - q_k, 0.0) * zcons2 * dp_k
        zrnew = jnp.maximum(zrnew, zrmin)
        zrfln = jnp.maximum(zrnew, 0.0)
        zdrfl = jnp.where(active, jnp.minimum(0.0, zrfln - zrfl), 0.0)
        zpsubcl_new = jnp.where(active, zrfln, zpsubcl)
        return zpsubcl_new, (zdrfl, zpsubcl)

    zpsubcl_final, (zdrfl_per_level, zpsubcl_sav) = level_scan(
        evap_step, prfl + psfl,
        (k_idx, qs_env, humidity, dp_lev, cevapcu, zcucov_lev),
        unroll=_unroll,
    )
    pdmfup_adj = pdmfup + zdrfl_per_level  # negative increments (cuflx 437)

    # --- pass 3: proportional depletion (cuflx 486-491) -------------------
    zrsum = prfl + psfl
    zdpevap_tot = zpsubcl_final - zrsum  # ≤ 0
    # ``1/MAX(1e-20, zrsum)``. At or below that floor the depletion terms
    # scale with a precipitation flux of at most 1e-20 (exactly zero without
    # precipitation), so the factor is zeroed there instead: the
    # safe-denominator form keeps the reverse pass off ``0·inf``.
    # ``inv`` is the reciprocal of the surface precipitation flux: held (a
    # constant) where that flux is empty (``_RAIN_FLUX_HOLD``), which is also
    # where the fraction it forms with the depletion is meaningless.
    inv = masked_divide(1.0, zrsum, floor=1e-20, hold=_RAIN_FLUX_HOLD)
    rain_sfc = jnp.maximum(prfl + zdpevap_tot * prfl * inv, 0.0)
    snow_sfc = jnp.maximum(psfl + zdpevap_tot * psfl * inv, 0.0)

    # Total precip flux crossing each layer's TOP interface. Built from the
    # PHASE-RESOLVED legs with the same per-leg floor cuflx applies at the
    # surface (lines above): a downdraft sink can drive one leg negative
    # while the other is still falling, and a floored total would let that
    # negative cancel the surviving phase and understate the carrier. Each
    # leg is floored, then the sub-cloud evaporation already charged above
    # is applied to their sum, which reproduces ``rain_sfc + snow_sfc``
    # exactly at the surface. Shift by one layer for the top interface
    # (zero at the model top).
    flux_bottom = jnp.maximum(
        jnp.maximum(rain_lev, 0.0) + jnp.maximum(snow_lev, 0.0)
        + jnp.cumsum(zdrfl_per_level),
        0.0,
    )
    precip_flux = jnp.concatenate(
        [jnp.zeros_like(flux_bottom[:1]), flux_bottom[:-1]]
    )

    # The evaporation fraction the aerosol scavenging interface releases
    # scavenged aerosol by. ``cuflx`` hands ``wetdep_interface`` the
    # per-level evaporation ``zfevapr + zfsubls = zdpevap·(prfl + psfl) /
    # zpsubcl_sav`` (mo_cufluxdts.f90:443-455, the column totals after the
    # floor over the flux entering the level) and the per-level flux
    # ``zfrain + zfsnow`` of the first pass (lines 316-319, before any
    # evaporation); ``prep_wetdep_hydro`` forms ``prevap`` as their ratio
    # where that flux exceeds ``zmin`` and clips it to [0, 1]
    # (mo_hammoz_wetdep.f90:462-469).
    zdpevap = -zdrfl_per_level
    evap_lev = masked_divide(zdpevap * zrsum, zpsubcl_sav, floor=1e-20,
                             hold=_RAIN_FLUX_HOLD)
    zfprec = rain_lev + snow_lev
    has_prec = zfprec > 1e-10
    evap_fraction = jnp.where(
        has_prec,
        jnp.clip(evap_lev / jnp.where(has_prec, zfprec, 1.0), 0.0, 1.0),
        0.0,
    )

    return (rain_sfc, snow_sfc, prain, pdpmel, pdmfup_adj, precip_flux,
            floor_source, evap_fraction, pdmfdp_adj)


def calculate_tendencies(
    temperature: jnp.ndarray,
    humidity: jnp.ndarray,
    u_wind: jnp.ndarray,
    v_wind: jnp.ndarray,
    pressure: jnp.ndarray,
    rho: jnp.ndarray,
    layer_thickness: jnp.ndarray,
    updraft_state: UpdatedraftState,
    downdraft_state: DowndraftState,
    kbase: int,
    ktop: int,
    dt: float,
    config: ConvectionParameters,
    ktype: jnp.ndarray | None = None,
    use_updraft_cover: bool = False,
    layer_mass: jnp.ndarray | None = None,
    cp_moist: jnp.ndarray | None = None,
    pressure_half: jnp.ndarray | None = None,
    env: HalfLevelEnvironment | None = None,
) -> ConvectionTendencies:
    """Compute the final convective fluxes and tendencies (``cuflx``/``cudtdq``/``cududv``).

    A finite-volume ledger on the model's own layers. The updraft and
    downdraft profiles are half-level: entry ``k`` is the value at the TOP
    interface of layer ``k`` (top-first; the surface interface carries no
    flux). ``cuflx`` turns them into deviation fluxes against the half-level
    environment and tapers the updraft fluxes through the sub-cloud layer;
    ``cudtdq`` then gives each layer the difference of the fluxes through its
    two bounding interfaces plus its own per-layer sources, divided by the
    layer's true air mass ``Δp/g``. The column integral of every flux
    difference telescopes to zero, so the column budgets are exactly the
    per-layer sources: total water changes by minus the surface
    precipitation, on the same layer mass the host integrates with.

    Args:
        temperature: Environmental temperature (K) [nlev], top-first.
        humidity: Environmental humidity (kg/kg) [nlev]
        u_wind: Zonal wind (m/s) [nlev]
        v_wind: Meridional wind (m/s) [nlev]
        pressure: Full-level pressure (Pa) [nlev]
        rho: Air density (kg/m³) [nlev]
        layer_thickness: Layer thickness (m) [nlev]
        updraft_state: Half-level updraft state
        downdraft_state: Half-level downdraft state
        kbase: Cloud-base interface ``kcbot``
        ktop: Cloud-top interface (unused: the fluxes vanish above the
            plume, and ECHAM's ledger runs over the whole column)
        dt: Time step (s)
        config: Convection configuration
        ktype: Convection type (1=deep, 2=shallow, 3=mid) — mid-level
            plumes use the SQUARED sub-cloud taper (cuflx line 244).
        use_updraft_cover: Route the sub-cloud rain evaporation through the
            updraft-area cover instead of ECHAM's non-HAM ``zcucov = 0.05``
            (jax-gcm#812).
        layer_mass: Per-layer air mass ``Δp/g`` [kg/m²]; only used to
            rebuild the interfaces when neither ``env`` nor
            ``pressure_half`` is given (full-level midpoints otherwise).
        cp_moist: Moist heat capacity ``cpd·(1 + vtmpc2·q)`` [J/kg/K]
            [nlev] — ECHAM's ``pcpen`` in the ``zrcpm = 1/pcpen`` tendency
            conversion (mo_cufluxdts.f90:654, 718). ``None`` builds it from
            ``humidity``.
        pressure_half: Interface pressures [Pa] (nlev+1).
        env: Precomputed :class:`~.half_levels.HalfLevelEnvironment`.

    Returns:
        ConvectionTendencies with all tendency terms

    """
    del ktop
    nlev = temperature.shape[0]
    if cp_moist is None:
        cp_moist = moist_isobaric_heat_capacity(humidity)
    del rho, layer_thickness
    if env is None:
        env = column_environment(
            temperature, humidity, pressure, cp_moist, pressure_half,
            layer_mass=layer_mass,
        )
    ktype_eff = jnp.asarray(0) if ktype is None else ktype

    # True layer air mass per unit area — the ``g/(paphp1(jk+1)−paphp1(jk))``
    # of every cudtdq/cududv tendency — and the same mass the host applies
    # the tendencies with.
    mass = env.dp / c.grav

    # --- cuflx 1: deviation fluxes against the half-level environment -----
    # (mo_cufluxdts.f90:199-236)
    #   pmfus −= pmfu·(pcpcu·ptenh + pgeoh)   → pmfu·pcpcu·(ptu − ptenh)
    #   pmfuq −= pmfu·pqenh                     → pmfu·(pqu − pqenh)
    # and the same for the downdraft. The compensating subsidence of the
    # environment is what the subtraction represents: without it the
    # absolute plume static energy (~3·10⁵ J/kg) would dominate.
    mfu = updraft_state.mfu
    mfd = downdraft_state.mfd
    pmfus = mfu * env.cpcu * (updraft_state.tu - env.tenh)
    pmfuq = mfu * (updraft_state.qu - env.qenh)
    pmful = mfu * updraft_state.lu
    pmfds = mfd * env.cpcu * (downdraft_state.td - env.tenh)
    pmfdq = mfd * (downdraft_state.qd - env.qenh)

    # --- cuflx 1b: sub-cloud taper (lines 237-250) -------------------------
    # Below the cloud-base interface the updraft fluxes are the cloud-base
    # values scaled by the air mass below each interface relative to that
    # below cloud base, ``zzp = (p_s − p_half(k))/(p_s − p_half(kcbot))``
    # (squared for mid-level convection): the plume draws its air from the
    # whole sub-cloud layer, so the cloud-base flux divergence is spread
    # through it down to zero at the surface instead of landing on one layer.
    def _taper(flux):
        return subcloud_taper(flux, kbase, ktype_eff, env.paph)

    pmfus = _taper(pmfus)
    pmfuq = _taper(pmfuq)
    pmful = _taper(pmful)

    # --- flux divergence across each layer --------------------------------
    # ``F(k+1) − F(k)``: the flux entering through the bottom interface minus
    # the flux leaving through the top, with zero flux through the surface —
    # cudtdq's explicit ``jk == klev`` branch (lines 713-740) is exactly this
    # with the absent below-surface flux.
    def _div(flux):
        below = jnp.concatenate([flux[1:], jnp.zeros_like(flux[:1])], axis=0)
        return below - flux

    # cuflx 2: the precipitation budget (rain/snow partition, melting,
    # sub-cloud Kessler evaporation charged back into pdmfup), on the true
    # layer thickness.
    (rain_sfc, snow_sfc, prain, pdpmel, pdmfup_adj,
     precip_flux, floor_source, evap_fraction,
     pdmfdp_adj) = convective_precip_fluxes(
        temperature, humidity, pressure, env.dp, kbase,
        updraft_state.pdmfup, downdraft_state.pdmfdp, dt,
        updraft_temperature=updraft_state.tu,
        updraft_mass_flux=mfu,
        ktype=ktype,
        updraft_velocity=config.cu_updraft_velocity,
        use_updraft_cover=use_updraft_cover,
        updraft_layer_mass=mass,
        surface_pressure=env.paph[-1],
        cevapcu_coefficient=config.cevapcu,
        conservative_downdraft=config.conservative_downdraft_uptake,
    )
    plude = updraft_state.plude

    # --- cudtdq (lines 647-740) -------------------------------------------
    #   dT/dt = g/Δp · (1/pcpen) · [Δpmfus + Δpmfds − alf·pdpmel
    #                               − Δ(palvsh·pmful)
    #                               + zalv·(plude + pdmfup + pdmfdp)]
    #   dq/dt = g/Δp · [Δpmfuq + Δpmfdq + Δpmful − (plude + pdmfup + pdmfdp)]
    # The condensate flux carries the latent heat of the HALF-level phase
    # (``palvsh``, keyed to ``ptenh``); the per-layer sources carry that of
    # the FULL-level environment (``zalv``, keyed to ``pten``). Negative
    # pdmfup increments (sub-cloud evaporation) and pdmfdp (downdraft
    # evaporation) flip the source signs locally: cooling + re-moistening.
    # ``pdmfdp_adj`` is ``downdraft_state.pdmfdp`` exactly where
    # ``conservative_downdraft`` is off, and the SAME bounded uptake
    # ``convective_precip_fluxes``'s floor used otherwise (#912): the heat
    # and moisture sources must track whichever rain the water ledger
    # actually accounted as taken up, or the two ledgers would disagree
    # about how much the downdraft removed.
    zalv = jnp.where(temperature > c.tmelt, c.alhc, c.alhs)
    ledger_src = plude + pdmfup_adj + pdmfdp_adj
    heat = (
        _div(pmfus) + _div(pmfds) - c.alhf * pdpmel
        - _div(env.alvsh * pmful) + zalv * ledger_src
    )
    dtedt = heat / (cp_moist * mass)
    dqdt = (_div(pmfuq) + _div(pmfdq) + _div(pmful) - ledger_src) / mass

    # Detrained condensate feeds the stratiform cloud tracers
    # (``zxtec = g/Δp·plude`` split into pxtecl/pxteci by the full-level
    # temperature), NOT the vapour budget.
    liquid_frac = jnp.where(temperature > c.tmelt, 1.0, 0.0)
    dqc_dt = liquid_frac * plude / mass
    dqi_dt = (1.0 - liquid_frac) * plude / mass

    def calculate_momentum_transport():
        # ECHAM cududv (mo_cufluxdts.f90:874-960): the u/v tendency is the
        # divergence of the half-level deviation MOMENTUM fluxes of the
        # updraft and downdraft, each with its own plume wind
        # (``puu``/``pud``), against the environmental wind of the full level
        # ABOVE the interface (``ik = jk − 1``); the top interface copies the
        # one below it. Below cloud base both fluxes are the cloud-base values
        # under the same ``zzp`` taper as cuflx, so cumulus friction reaches
        # the surface.
        u_up = jnp.concatenate([u_wind[:1], u_wind[:-1]])
        v_up = jnp.concatenate([v_wind[:1], v_wind[:-1]])
        zmfuu = mfu * (updraft_state.uu - u_up)
        zmfuv = mfu * (updraft_state.vu - v_up)
        zmfdu = mfd * (downdraft_state.ud - u_up)
        zmfdv = mfd * (downdraft_state.vd - v_up)

        def _top_copy(flux):
            return flux.at[0].set(flux[1])

        fluxes = [_taper(_top_copy(f)) for f in (zmfuu, zmfuv, zmfdu, zmfdv)]
        zmfuu, zmfuv, zmfdu, zmfdv = fluxes
        return (_div(zmfuu + zmfdu) / mass, _div(zmfuv + zmfdv) / mass)

    dudt, dvdt = lax.cond(
        config.lmfdudv,
        calculate_momentum_transport,
        lambda: (jnp.zeros(nlev, temperature.dtype),
                 jnp.zeros(nlev, temperature.dtype)),
    )

    # Surface precipitation = rain + snow after the full cuflx budget
    # (generation − downdraft consumption − sub-cloud evaporation, with the
    # snow phase carried through melting).
    precip_rate = rain_sfc + snow_sfc

    # In-plume condensate of each layer (the half-level ``plu`` at its top
    # interface, where the updraft is active), phase-split by the UPDRAFT
    # temperature: ECHAM keys in-plume latent heat to ``ptu``
    # (mo_cuascent.f90:370) and only environment quantities to ``ptenh``, so
    # the plume's own freezing level is the plume's, not the environment's.
    # Consumers read the SUM; the split makes each half meaningful on its own.
    lu_in_plume = jnp.where(mfu > 0, updraft_state.lu, 0.0)
    plume_liquid = jnp.where(updraft_state.tu > c.tmelt, 1.0, 0.0)
    qc_conv = plume_liquid * lu_in_plume
    qi_conv = (1.0 - plume_liquid) * lu_in_plume

    return ConvectionTendencies(
        dtedt=dtedt,
        dqdt=dqdt,
        dudt=dudt,
        dvdt=dvdt,
        qc_conv=qc_conv,
        qi_conv=qi_conv,
        precip_formation=jnp.maximum(updraft_state.pdmfup, 0.0),
        precip_conv=precip_rate,
        precip_conv_snow=snow_sfc,
        precip_efficiency=(
            updraft_state.peff if updraft_state.peff is not None
            else jnp.zeros_like(qc_conv)
        ),
        precip_evap_fraction=evap_fraction,
        precip_flux=precip_flux,
        precip_floor_source=floor_source,
        dqc_dt=dqc_dt,
        dqi_dt=dqi_dt
    )

#: ECHAM's constant cloud-base first-guess mass flux, used when the PBL
#: moisture-budget closure is invalid (``mo_cumastr.f90:567``:
#: ``zmfub = FSEL(-zlo1, 0.01_wp, zdqpbl/(grav·MAX(zqumqe,zdqmin)))`` — the
#: literal ``0.01 kg m⁻² s⁻¹`` fallback). It is a genuine mass flux; the CAPE
#: dependence of DEEP convection is supplied afterwards by the Nordeng
#: ``zmfub1`` rescale, and shallow/mid keep this bounded constant.
ECHAM_MFUB_FALLBACK = 0.01


def mass_flux_closure(
    cape: jnp.ndarray,
    cin: jnp.ndarray,
    moisture_conv: jnp.ndarray,
    ktype: int,
    config: ConvectionParameters,
) -> jnp.ndarray:
    """ECHAM constant cloud-base first-guess mass flux (fallback path).

    Returns ECHAM's constant fallback ``zmfub = 0.01 kg m⁻² s⁻¹``
    (``mo_cumastr.f90:567``), floored/capped to ``[cmfcmin, cmfcmax]``. This
    is the first-guess flux ECHAM gives a column whose cloud-base moisture
    budget fails ``zlo1``, which it then makes non-convective;
    ``tiedtke_nordeng_convection`` uses ``ECHAM_MFUB_FALLBACK`` directly for
    the plume that gate rejects.

    It replaces the former ``cape/(g·τ)`` "closure", which had units of
    m s⁻¹ — dimensionally a velocity, not a mass flux (review finding 2.5).
    ``cape``, ``cin``, ``moisture_conv`` and ``ktype`` are accepted for
    backward compatibility with existing call sites but are not used: ECHAM's
    fallback is a single constant independent of type.

    Args:
        cape: CAPE (J/kg) — unused.
        cin: CIN (J/kg) — unused.
        moisture_conv: Low-level moisture convergence (kg/m²/s) — unused.
        ktype: Convection type (1=deep, 2=shallow, 3=mid) — unused.
        config: Convection configuration (supplies the clip bounds).

    Returns:
        Cloud base mass flux (kg/m²/s).

    """
    del cape, cin, moisture_conv, ktype
    return jnp.clip(
        jnp.asarray(ECHAM_MFUB_FALLBACK), config.cmfcmin, config.cmfcmax,
    )
