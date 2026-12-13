"""Parametrization of convection. Convection is modelled using a simplified
version of the Tiedtke (1993) mass-flux convection scheme.
"""
from functools import partial
from jax import jit
import jax
import jax.numpy as jnp
import numpy as np
from jcm.terrain import TerrainData
from jcm.forcing import ForcingData
from jcm.physics.speedy.params import Parameters
from jcm.physics_interface import PhysicsTendency, PhysicsState
from jcm.physics.speedy.physics_data import PhysicsData
from jcm.physics.speedy.speedy_coords import (
    PBL_TOP_SIGMA, interp_to_sigma, stratosphere_mask, stratosphere_sigma_top_for,
)
import jcm.constants as c
# alhc is the SPEEDY latent heat in J/g (consistent with q in g/kg); it is a
# SPEEDY-specific value, not the shared SI constant. Shared constants (cpd, p0,
# grav) are read as module attributes from jcm.constants.
from jcm.physics.speedy.physical_constants import alhc
from jcm.physics.speedy.smoothing import (
    _safe_width, smooth_gate, smooth_pos, surrogate_of, surrogate_pair,
)
from jcm.physics.clouds.rain_evaporation import layer_rain_evaporation

def _humidity_trigger(qa_surface, qthr_surface, qsat_surface, qa_pbl_top, qthr_pbl_top, qsat_pbl_top, width):
    """``qdif`` on the humidity-trigger branch: the gated surface-layer excess.

    The reference is ``(qa > qthr) * (qa_sc > qthr_sc) * max(qa - qthr, 0)``.
    The surface test is redundant with the hinge -- the excess is positive
    exactly where it passes -- so the block is ``gate(PBL-top) * pos(surface
    excess)``, the same value. At ``width`` > 0 (an RH fraction, scaled by
    each level's saturation humidity) the gate is a sigmoid and the hinge a
    softplus, so the derivative survives where either test, or both, fail.
    """
    surface_width = width * jax.lax.stop_gradient(qsat_surface)
    pbl_top_width = width * jax.lax.stop_gradient(qsat_pbl_top)
    return (smooth_gate(qa_pbl_top, qthr_pbl_top, pbl_top_width)
            * smooth_pos(qa_surface - qthr_surface, surface_width))


_surrogate_humidity_trigger = surrogate_of(_humidity_trigger)


def _mass_flux_pressure_factor(psa, psmin):
    """``fpsa``, the surface-pressure factor on the cloud-base mass flux.

    The reference switches convection off below ``psmin`` (``qdif`` is
    masked by ``psa > psmin``) and above it ramps the mass flux in as
    ``psa * min(1, (psa - psmin) * 2/(1 - psmin))``, reaching the full
    ``psa`` at ``(1 + psmin)/2``. The switch and the ramp's onset are the
    same decision -- the ramp is 0 at ``psmin`` -- so the factor carries
    both: the reference ramp wherever the reference reads it, and 0 at and
    below ``psmin``, where the reference's ramp (negative, or undefined for
    ``psmin >= 1``) is masked away. The published ``qdif`` keeps the mask.
    """
    rdps = _ramp_slope(psmin)
    return jnp.where(
        psa > psmin, psa * jnp.clip((psa - psmin) * rdps, 0.0, 1.0), 0.0)


def _ramp_slope(psmin):
    """``2/(1 - psmin)``, the ramp's slope in surface pressure, floored at ``psmin = 1``.

    The reference slope is infinite at ``psmin = 1`` (no convection anywhere)
    and negative beyond it. Both are outside the physical range, and the
    factor is masked to 0 there anyway, but the infinite slope leaves a
    ``0 * inf`` NaN in the derivative of the masked branch (Codex review,
    PR #1168). The floor of 1e-6 on ``1 - psmin`` keeps the slope finite
    there and is exactly ``2/(1 - psmin)`` for every ``psmin`` below
    ``1 - 1e-6``.
    """
    return 2.0 / jnp.maximum(1.0 - psmin, 1e-6)


def _smooth_mass_flux_pressure_factor(psa, psmin, width):
    """Smooth the surface-pressure factor for the switch's derivative.

    The reference derivative with respect to ``psmin`` is a plateau on
    both sides of the ramp: zero below the switch and zero above the cap,
    which at the default ``psmin = 0.8`` holds everywhere the surface
    pressure exceeds 900 hPa. Here the clipped ramp is a softplus pair in
    surface pressure, ``psa * rdps * (w*softplus((psa - psmin)/w) -
    w*softplus((psa - psmin - 1/rdps)/w))``, with ``width`` [normalised
    surface pressure] its half-width: one smooth function of ``psa`` and
    ``psmin`` (its mixed partials agree), the reference away from the two
    corners, and exactly the reference at width 0.
    """
    on, w = _safe_width(width)
    rdps = _ramp_slope(psmin)
    x = psa - psmin
    soft = psa * rdps * (w * jax.nn.softplus(x / w)
                         - w * jax.nn.softplus((x - 1.0 / rdps) / w))
    return jnp.where(on, soft, _mass_flux_pressure_factor(psa, psmin))


_surrogate_mass_flux_pressure_factor = surrogate_pair(
    _mass_flux_pressure_factor, _smooth_mass_flux_pressure_factor)


def _precnv(fuq_top, fmass_top, qsatb, cbmf, unit_excess):
    """Convective precipitation: the plume's moisture flux above saturation at cloud top."""
    return jnp.maximum(fuq_top - fmass_top * qsatb, 0.0)


def _smooth_precnv(fuq_top, fmass_top, qsatb, cbmf, unit_excess, width):
    """Smooth the precipitation onset, per unit cloud-base mass flux, for its derivative.

    Every plume flux is proportional to the cloud-base mass flux ``cbmf``,
    so the onset argument is ``cbmf * unit_excess`` with ``unit_excess`` the
    cloud-top moisture excess per unit cloud-base mass flux [g/kg]. A
    switched-off plume (``cbmf = 0``: the humidity trigger or the pressure
    switch failed) sits exactly on the hinge's corner, where AD's tie rule
    gives the reference hinge half its right-hand slope -- a tangent plume
    that rains half as much as the plume it switches on, in either sign of
    ``unit_excess``. ``cbmf * softplus(unit_excess)`` gives the corner the
    plume's own rain yield instead, ``max(unit_excess, 0)`` per unit mass
    flux at width 0, and keeps the reference derivative in a running plume.
    ``width`` is in g/kg per unit cloud-base mass flux.
    """
    return cbmf * smooth_pos(unit_excess, width)


_surrogate_precnv = surrogate_pair(_precnv, _smooth_precnv)


def _diluted_parcel_mse(h_base, h_env, hsg, eps, candidate_levels):
    """Moist static energy of a parcel that entrains environmental air as it rises.

    A cloud's buoyancy is set by its moist static energy against the saturation
    moist static energy of the environment (``h_p > h*_env``). An undiluted parcel
    keeps ``h_base`` all the way up, so cloud top depends only on the boundary layer
    and the temperature profile, not on how dry the free troposphere is. A real
    plume mixes with the air it passes through, which lowers its moist static
    energy more the drier that air is. Here the parcel crosses each layer ``j``
    (between half-levels ``hsg[j]`` and ``hsg[j+1]``) and relaxes toward that
    layer's environment ``h_env[j]`` with fractional entrainment ``eps`` per unit
    ``ln(sigma)``: ``h_p -> h_p + (1 - exp(-eps dln))(h_env - h_p)`` with
    ``dln = ln(hsg[j+1]/hsg[j])``. The exponential form is the exact integral over
    the layer, so it is stable for any ``eps``; ``-expm1`` keeps the update exactly
    0 at ``eps = 0``, which returns ``h_base`` bit for bit. The parcel starts at the
    top of the boundary layer (``kx-1``) and the candidate cloud-top test of layer
    ``m`` reads it at ``hsg[m+1]``, the interface below that layer (the interface
    ``mss2[m]`` of ``_diagnose_convection``).

    The returned values are piecewise smooth in ``eps`` and the environment, but the
    cloud top picked from them is a level index, so the cloud top itself has no
    derivative with respect to ``eps``.

    Args:
        h_base: Parcel moist static energy at the top of the boundary layer, ``(*h)``.
        h_env: Environment moist static energy ``se + alhc*q``, ``(kx, *h)``.
        hsg: Sigma half-levels, ``(kx+1,)``, top first.
        eps: Fractional entrainment per unit ``ln(sigma)``.
        candidate_levels: Static integer array of candidate cloud-top layers ``m``.

    Returns:
        ``(len(candidate_levels), *h)``: the parcel's moist static energy at the
        interface below each candidate layer.

    """
    kx = h_env.shape[0]
    layers = np.arange(kx - 2, int(candidate_levels[0]), -1)  # layers crossed, bottom to top
    dln = jnp.log(hsg[layers + 1] / hsg[layers])
    mix = (-jnp.expm1(-eps * dln)).reshape((-1,) + (1,) * h_base.ndim)

    def cross_layer(h, xs):
        h_layer, mixing = xs
        h = h + mixing * (h_layer - h)
        return h, h

    _, h_out = jax.lax.scan(cross_layer, h_base, (h_env[layers], mix))
    return h_out[(kx - 2) - (np.asarray(candidate_levels) + 1)]


def _survival(hsg, flux_top, detrain_fraction, detrain_sigma):
    """Fraction of the plume mass flux still rising at each interface, ``(kx, *horiz)``.

    The plume keeps all of its mass up to ``detrain_sigma`` (survival 1). Above
    it the surviving fraction falls linearly in sigma to ``1 - detrain_fraction``
    at the cloud-top interface ``flux_top`` (the top of the lowest layer that
    still carries the plume), so the mass flux reaching the top layer is
    ``1 - detrain_fraction`` of what the plume carried below ``detrain_sigma``
    and a deep cloud sheds mass over every level in between rather than all at
    its top. Where the cloud top is at or below ``detrain_sigma`` there is no
    detrainment region and the survival is 1 everywhere, so shallow convection is
    SPEEDY's single-layer detrainment. The survival is non-increasing with height,
    which keeps every layer's detrained mass non-negative, and is exactly 1 at
    ``detrain_fraction = 0``.

    Args:
        hsg: Sigma half-levels ``(kx+1,)``, top first; ``hsg[m]`` is the top of layer ``m``.
        flux_top: Cloud-top interface per column, ``(*horiz)``; ``kx+1`` flags no convection.
        detrain_fraction: Total detrained fraction of the mass flux.
        detrain_sigma: Sigma above which the plume starts to detrain.

    """
    kx = hsg.shape[0] - 1
    sigma_top = hsg[jnp.minimum(flux_top, kx)]
    depth = jnp.maximum(detrain_sigma - sigma_top, 1e-6)
    sigma_m = hsg[:kx].reshape((kx,) + (1,) * flux_top.ndim)
    shed = jnp.clip((detrain_sigma - sigma_m) / depth, 0.0, 1.0)
    survival = 1.0 - detrain_fraction * shed
    # The cloud-base interface carries the whole base flux (the PBL budget is
    # written with it), whatever detrain_sigma is.
    return survival.at[kx - 1].set(1.0)


def _plume_fluxes(base, enmass_tracer, survival):
    """Upward plume flux of a quantity at every interface, and what each layer detrains.

    ``base`` is the flux at the cloud-base interface and ``enmass_tracer`` the
    flux the plume entrains in each layer (zero outside the entraining layers).
    Air entrained at an interface enters with survival 1 and thereafter
    survives to a higher interface in the ratio of the two interfaces'
    survivals, so the flux at interface ``m`` is
    ``survival[m] * A[m]`` with
    ``A[m] = base + sum_{l >= m} enmass_tracer[l] / survival[l]``.
    That is the plume's mass, dry static energy or moisture with the detrained
    share of every layer removed at the composition it had when it entered the
    plume. At survival 1 the flux is the plain cumulative sum, SPEEDY's
    undetrained plume, bit for bit.

    Returns:
        ``(flux, shed)``: ``flux`` ``(kx, *horiz)`` at the interfaces and ``shed``
        ``(kx-1, *horiz)`` the amount layer ``m`` detrains, the flux into it from
        below plus what it entrains less the flux out of its top:
        ``(s[m+1] - s[m]) A[m+1] + (1 - s[m]) enmass_tracer[m]``, which is
        non-negative for a survival that does not increase with height and
        exactly 0 at survival 1.

    """
    safe = jnp.maximum(survival, 1e-3)
    accumulated = base + jnp.cumsum((enmass_tracer / safe)[::-1], axis=0)[::-1]
    shed = ((survival[1:] - survival[:-1]) * accumulated[1:]
            + (1.0 - survival[:-1]) * enmass_tracer[:-1])
    return survival * accumulated, shed


def _rain_evaporation_and_downdraft(
        rain_made, se, qa, qsat, temperature, sb_interface, qb_interface,
        cbmf, flux_top, psa, coords, conv):
    """Flux convergences of rain evaporation and of the saturated downdraft, and the rain they remove.

    Walks the column from the top down carrying the convective rain flux
    ``R`` (g m-2 s-1) still falling; the rain made in a layer joins ``R`` in
    that layer. Two sinks of that rain act in each layer, in this order.

    **Downdraft** (``downdraft_fraction`` eta_d; Tiedtke 1989's saturated
    downdraft in its simplest form). A stream of mass flux
    ``M_d = eta_d * cbmf`` [kg m-2 s-1] is fed by the air of the level of
    free sinking, the layer below the cloud top (and above the boundary
    layer) whose saturation moist static energy ``h* = se + alhc qsat`` is
    lowest: the mid-tropospheric minimum that makes air there heavier than
    its surroundings once rain evaporates into it. The stream keeps the moist
    static energy ``h_d`` that air had (evaporation, compression and the
    descent leave it unchanged), evaporates rain into itself as far as that
    brings it to saturation at each layer's temperature (``q_target``, from
    the linearised saturation curve about the layer temperature), no further
    than the rain falling and never drying, and descends without lateral
    exchange to the boundary layer, where it is deposited. The environment
    rises to compensate at each interface it crosses (interface values as for
    the updraft's compensating subsidence). The stream's state in a layer is
    ``q_d`` (its moisture) and ``h_d - alhc q_d`` (its dry static energy);
    the water it takes up, ``e_dd``, is the rain removed.

    **Evaporation** (``rain_evap_coef``; :func:`layer_rain_evaporation`) of
    the rain still falling after the downdraft into the layer's own
    environment, in the layers whose centre has sigma above
    ``rain_evap_sigma``.

    A layer's flux convergence is the flux of the stream and of the
    compensating environment through its two interfaces plus its own
    evaporation as vapour (``+e``) and cooling (``-alhc e`` of dry static
    energy). The stream and compensation fluxes telescope to zero over the
    column and each unit of evaporation adds ``e`` of vapour and removes
    ``alhc e`` of dry static energy, so the column's water gain equals the
    rain removed and its moist static energy is unchanged, whatever the
    clamps do.

    Left out of Tiedtke's downdraft: the 50/50 mixing of cloud and
    environmental air at the level of free sinking, entrainment and
    detrainment along the descent, a buoyancy test that ends the downdraft
    where it stops sinking, and a separate downdraft mass flux profile (it
    is one constant ``M_d``, deposited in the boundary layer); the
    saturation curve is linearised about the environment, not solved.

    Returns:
        ``(dfse, dfqa, removed)``: the convergences ``(kx, *horiz)`` in the
        units of the scheme's ``dfse`` [W m-2] and ``dfqa`` [g m-2 s-1] and
        the rain removed ``(*horiz)`` [g m-2 s-1].

    """
    kx = se.shape[0]
    horiz = se.shape[1:]
    layer = jnp.arange(kx).reshape((kx,) + (1,) * len(horiz))
    cast = lambda a: a.reshape((kx,) + (1,) * len(horiz))
    dp = cast(coords.dhs) * c.p0 * psa
    sigma = coords.fsg

    h_env = se + alhc * qa
    h_sat = se + alhc * qsat
    # Level of free sinking: lowest saturation moist static energy among the
    # layers below the cloud-top layer and above the boundary layer.
    candidate = (layer >= flux_top) & (layer <= kx - 2)
    lfs = jnp.argmin(jnp.where(candidate, h_sat, 1.0e30), axis=0)
    has_downdraft = jnp.any(candidate, axis=0)
    mass_flux = conv.downdraft_fraction * cbmf * has_downdraft
    h_d = jnp.take_along_axis(h_env, lfs[jnp.newaxis], axis=0)[0]
    safe_mass_flux = jnp.maximum(mass_flux, 1.0e-12)
    # d(q_sat)/dT from Clausius-Clapeyron [g/kg/K]
    slope = qsat * (alhc * 1.0e3) / (c.rv * temperature ** 2)

    falling = jnp.zeros(horiz, dtype=se.dtype)
    stream_q = jnp.zeros(horiz, dtype=se.dtype)
    removed = jnp.zeros(horiz, dtype=se.dtype)
    stream, source = [], []
    for m in range(kx):
        falling = falling + rain_made[m]
        in_stream = (lfs <= m) & has_downdraft
        q_in = jnp.where(lfs == m, qa[m], stream_q)
        d_temperature = (h_d - h_sat[m]) / (c.cpd + alhc * slope[m])
        q_target = jnp.maximum(qsat[m] + slope[m] * d_temperature, 0.0)
        e_dd = in_stream * jnp.minimum(
            mass_flux * jnp.maximum(q_target - q_in, 0.0), falling)
        stream_q = q_in + e_dd / safe_mass_flux
        falling = falling - e_dd
        e_rain = layer_rain_evaporation(
            falling, qa[m], qsat[m], dp[m], sigma[m],
            conv.rain_evap_coef, conv.rain_evap_rh_max, conv.rain_evap_tau,
            sigma[m] > conv.rain_evap_sigma)
        falling = falling - e_rain
        removed = removed + e_dd + e_rain
        source.append(e_dd + e_rain)
        # the stream's flux through the layer's lower interface (none from the
        # boundary layer, where it is deposited)
        leaves = in_stream & (m <= kx - 2)
        stream.append(leaves * mass_flux * jnp.stack([stream_q, h_d - alhc * stream_q]))
    source = jnp.stack(source)

    # Net downward flux of moisture and dry static energy through the lower
    # interface of each layer: the stream less the environment rising through it.
    crossing = (layer >= lfs) & has_downdraft & (layer <= kx - 2)
    interface_q = jnp.concatenate([qb_interface[1:], jnp.zeros((1,) + horiz, se.dtype)])
    interface_s = jnp.concatenate([sb_interface[1:], jnp.zeros((1,) + horiz, se.dtype)])
    stream = jnp.stack(stream)  # (kx, 2, *horiz)
    net_q = stream[:, 0] - crossing * mass_flux * interface_q
    net_s = stream[:, 1] - crossing * mass_flux * interface_s
    from_above = lambda net: jnp.concatenate([jnp.zeros((1,) + horiz, net.dtype), net[:-1]])
    dfqa = from_above(net_q) - net_q + source
    dfse = from_above(net_s) - net_s - alhc * source
    return dfse, dfqa, removed


@jit
def diagnose_convection(
    psa, se, qa, qsat,
    parameters: Parameters,
    physics_data: PhysicsData,
    forcing: ForcingData=None,
    terrain: TerrainData=None
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Diagnose convectively unstable gridboxes; see :func:`_diagnose_convection`.

    Returns:
    iptop: Top of convection (layer index)
    qdif: Excess humidity in convective gridboxes

    """
    iptop, _, qdif, _ = _diagnose_convection(
        psa, se, qa, qsat, parameters, physics_data, forcing, terrain)
    return iptop, qdif


def _diagnose_convection(
    psa, se, qa, qsat,
    parameters: Parameters,
    physics_data: PhysicsData,
    forcing: ForcingData=None,
    terrain: TerrainData=None
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Diagnose convectively unstable gridboxes

    Convection is activated in gridboxes with conditional instability. This
    is diagnosed by checking for any tropopsheric half level where the
    saturation moist static energy is lower than in the boundary-layer level.
    In gridboxes where this is true, convection is activated if either: there
    is convective instability - the actual moist static energy at the
    tropospheric level is lower than in the boundary-layer level, or, the
    relative humidity in the boundary-layer level and lowest tropospheric
    level exceed a set threshold (rhbl).

    Args:
    psa: Normalised surface pressure [p/p0]
    se: Dry static energy [c_p.T + g.z]
    qa: Specific humidity [g/kg]
    qsat: Saturation specific humidity [g/kg]

    Returns:
    iptop: Top of convection (layer index)
    flux_top: The cloud top the mass-flux computation uses: ``iptop``,
        and also ``ktop1`` in every other conditionally unstable column --
        those on the humidity-trigger branch whose RH test fails, and
        those below the ``psmin`` surface-pressure switch. Those columns
        have a mass flux of exactly 0 (``excess`` is 0 on the failed
        trigger, ``fpsa`` is 0 below the switch), so every flux they get
        is exactly 0; what they get from it is the trigger's or the
        switch's surrogate derivative carried through a whole plume --
        cloud base, entrainment, detrainment and precipitation -- so the
        column's moisture tangent balances its precipitation tangent.
    qdif: Excess humidity in convective gridboxes (0 below the switch)
    excess: ``qdif`` before the ``psa > psmin`` mask, which the mass flux
        is formed from; the switch is carried by its surface-pressure
        factor instead (``_mass_flux_pressure_factor``).

    """
    kx, ix, il = se.shape
    iptop = jnp.full((ix, il), kx + 1)  # Initialize iptop with nlp
    qdif = jnp.zeros((ix, il))

    # Saturation moist static energy
    mss = se + alhc * qsat

    rlhc = 1.0 / alhc

    # Minimum of moist static energy between the surface layer and the PBL top
    # The trigger compares the surface layer against the top of the sub-cloud
    # layer. That "PBL-top" reference is a *physical* depth (~150 hPa above the
    # surface), so it is evaluated at a fixed sigma rather than at an
    # index-relative level, keeping the trigger independent of the vertical
    # grid. On the 8-level reference grid the fixed sigma is the second-lowest
    # layer centre, so the validated behaviour is reproduced exactly there.
    fsg = physics_data.speedy_coords.fsg
    se_sc = interp_to_sigma(se, fsg, PBL_TOP_SIGMA)
    qa_sc = interp_to_sigma(qa, fsg, PBL_TOP_SIGMA)
    qsat_sc = interp_to_sigma(qsat, fsg, PBL_TOP_SIGMA)

    mse0 = se[kx-1] + alhc * qa[kx-1]
    mse1 = se_sc + alhc * qa_sc
    mse1 = jnp.minimum(mse0, mse1)

    # Saturation (or super-saturated) moist static energy in PBL
    mss0 = jnp.maximum(mse0, mss[kx-1])

    mss2 = jnp.pad(
        mss[:-1] + physics_data.speedy_coords.wvi[:-1, 1, jnp.newaxis, jnp.newaxis] * jnp.diff(mss, axis=0),
        ((0, 1), (0, 0), (0, 0)), mode='constant', constant_values=0 # adding a 'surface' mss2 of 0 to capture ktop2 = kx case
    )

    # Cloud top is the highest (least-sigma) unstable level. SPEEDY searched
    # k=3..kx-3 (1-indexed), i.e. indices 2..kx-4 here, which hardcodes "the top
    # two levels are stratosphere and cannot hold a cloud top". We replace that
    # upper bound with the sigma<0.2 stratosphere mask so the search range scales
    # with nlev: candidate levels run from the first interface below the very top
    # down to kx-4, and any candidate falling in the stratosphere is masked out
    # of the instability test so it is never chosen. The cloud *base* is the PBL
    # (lowest layer), which is already physical. strat_mask is static (fsg).
    possible_cltop_levels = jnp.arange(1, kx-3)
    # The mask is (kx, 1, il): the stratosphere top follows latitude, so the
    # candidate gate is per column and broadcasts against the (nlev, ix, il)
    # instability tests.
    strat_mask = stratosphere_mask(
        physics_data.speedy_coords.fsg,
        stratosphere_sigma_top_for(physics_data.speedy_coords, parameters.convection))
    not_strat_cand = ~strat_mask[possible_cltop_levels]
    # Both tests lift a parcel that has entrained environmental air on the way up
    # (entrainment_eps; 0 is the undiluted parcel). Dilution is monotone in the
    # parcel's starting value, so mse1 <= mss0 still gives ktop2 < kx only where
    # ktop1 < kx.
    eps = parameters.convection.entrainment_eps
    hsg = physics_data.speedy_coords.hsg
    candidates = np.arange(1, kx-3)
    h_env = se + alhc * qa
    parcel1 = _diluted_parcel_mse(mss0, h_env, hsg, eps, candidates)
    parcel2 = _diluted_parcel_mse(mse1, h_env, hsg, eps, candidates)
    get_cloud_top = lambda instability_mask: jnp.where(
        jnp.any(instability_mask, axis=0),
        (possible_cltop_levels+1)[jnp.argmax(instability_mask, axis=0)],
        jnp.array(kx)
    )

    # Check 1: conditional instability (MSS in PBL > MSS at top level)
    ktop1 = get_cloud_top((parcel1 > mss2[1:kx-3]) & not_strat_cand)

    # Check 2: gradient of actual moist static energy between lower and upper troposphere
    ktop2 = get_cloud_top((parcel2 > mss2[1:kx-3]) & not_strat_cand)
    msthr = jnp.squeeze(jnp.take_along_axis(mss2, ktop2[jnp.newaxis] - 1, axis=0), axis=0)

    # Check 3: RH > RH_c at both the surface layer and the PBL top
    qthr0 = parameters.convection.rhbl * qsat[kx-1]
    qthr1 = parameters.convection.rhbl * qsat_sc

    conditionally_unstable = ktop1 < kx
    case_1 = conditionally_unstable & (ktop2 < kx)

    # The humidity trigger is a value jump: when either RH condition flips,
    # qdif switches between 0 and the finite surface-layer excess, and the
    # reference derivative of that jump is zero on both sides. The whole
    # trigger * excess block is one surrogate (_humidity_trigger): its value
    # is the reference's exactly, and at trigger_smoothing > 0 (an RH
    # fraction, scaled by qsat to a humidity) its derivative is that of a
    # sigmoid gate times a softplus excess, which sees the switch as a ramp
    # of ~2 widths even where both tests fail. Width 0 gives the reference
    # derivative. qdif is written over the whole RH-trigger branch -- the
    # block's value zeroes it wherever the RH test fails, exactly as the
    # reference leaves it; iptop is a level index and keeps the hard test.
    w_rh = parameters.convection.trigger_smoothing
    lqthr = (qa[kx-1] > qthr0) & (qa_sc > qthr1)
    rh_branch = conditionally_unstable & ~(ktop2 < kx)
    case_2 = rh_branch & lqthr

    excess = jnp.where(case_1, jnp.maximum(qa[kx-1] - qthr0, (mse0 - msthr) * rlhc), qdif)
    excess = jnp.where(
        rh_branch,
        _surrogate_humidity_trigger(
            qa[kx-1], qthr0, qsat[kx-1], qa_sc, qthr1, qsat_sc, w_rh),
        excess,
    )

    # Convection needs psa > psmin: a switch whose reference derivative
    # with respect to psmin is zero on both sides. The published iptop and
    # qdif keep the hard mask; the mass flux is formed from the unmasked
    # excess and carries the switch in its surface-pressure factor
    # (_mass_flux_pressure_factor, 0 below psmin), whose surrogate
    # derivative then switches a whole plume on, as the trigger's does.
    mask_psa = psa > parameters.convection.psmin
    flux_top = jnp.where(conditionally_unstable, ktop1, iptop)
    iptop = jnp.where(mask_psa & (case_1 | case_2), ktop1, iptop)
    qdif = jnp.where(mask_psa, excess, 0.0)
    return iptop, flux_top, qdif, excess

@partial(jit, static_argnames=('rain_sinks',))
def get_convection_tendencies(
    state: PhysicsState,
    physics_data: PhysicsData,
    parameters: Parameters,
    forcing: ForcingData=None,
    terrain: TerrainData=None,
    rain_sinks: bool=True,
) -> tuple[PhysicsTendency, PhysicsData]:
    """Compute convective fluxes of dry static energy and moisture using a simplified mass-flux scheme.

    Args:
    psa: Normalised surface pressure [p/p0]
    se: Dry static energy [c_p.T + g.z]
    qa: Specific humidity [g/kg] in the adapter-provided legacy state.
    qsat: Saturation specific humidity [g/kg] - humidity.qsat
    rain_sinks: Static. False leaves the rain evaporation and downdraft block out
        of the program; it is only right where ``rain_evap_coef`` and
        ``downdraft_fraction`` are zero, when the block's terms are all exactly 0
        and omitting it keeps the compiled scheme identical to the one without
        them. The physics term sets it from the concrete parameters
        (``rain_evaporation.is_switched_off``); True always builds the block.

    Returns:
    iptop: Top of convection (layer index)
    cbmf: Cloud-base mass flux
    precnv: Convective precipitation [g/(m^2 s)]
    dfse:  Net flux of dry static energy into each atmospheric layer
    dfqa: Net flux of specific humidity into each atmospheric layer

    """
    se = c.cpd * state.temperature + state.geopotential
    qa = state.specific_humidity
    qsat = physics_data.humidity.qsat
    kx, ix, il = se.shape
    _zeros_3d = lambda: jnp.zeros((kx,ix,il))
    psa = state.normalized_surface_pressure
    
    # 1. Initialization of output and workspace arrays

    dfse, dfqa = _zeros_3d(), _zeros_3d()

    # Entrainment profile (up to sigma = 0.5)
    entr = jnp.maximum(0.0, physics_data.speedy_coords.fsg[1:kx-1] - 0.5)**2.0
    sentr = jnp.sum(entr)
    entr *= parameters.convection.entmax / sentr

    fqmax = 5.0 #maximum mass flux, not sure why this is needed
    fm0 = c.p0*physics_data.speedy_coords.dhs[-1]/(c.grav*parameters.convection.trcnv*3600.0) #prefactor for mass fluxes

    # 2. Check of conditions for convection. The plume is computed up to
    # flux_top and from the unmasked excess, which differ from the published
    # iptop and qdif only in columns whose fluxes are exactly zero (see
    # _diagnose_convection).
    iptop, flux_top, qdif, excess = _diagnose_convection(
        psa, se, qa, qsat, parameters, physics_data, forcing, terrain)

    # 3. Convection over selected grid-points
    mask = ~(flux_top == kx+1)
    # 3.1 Boundary layer (cloud base)
    k = kx - 1

    # Maximum specific humidity in the PBL
    qmax = jnp.maximum(1.01 * qa[-1], qsat[-1])

    interpolate = lambda tracer: tracer[:-1] + physics_data.speedy_coords.wvi[:-1, 1, jnp.newaxis, jnp.newaxis] * jnp.diff(tracer, axis=0)
    _sb_3d, _qb_3d = (_zeros_3d().at[1:].set(interpolate(tracer)) for tracer in (se, qa))
    
    # Dry static energy and moisture at upper boundary
    sb, qb = _sb_3d[k], jnp.minimum(_qb_3d, qa)[k]
    
    # Cloud-base mass flux. The surface-pressure factor is 0 below psmin,
    # where the published qdif is masked, so forming the flux from the
    # unmasked excess leaves every value unchanged and lets the switch's
    # surrogate derivative (psmin_smoothing) reach the plume. The factor
    # and the excess are independent decisions multiplied together, so a
    # column that fails both the switch and the humidity trigger keeps a
    # zero derivative in each (the product rule: each slope meets the
    # other's hard zero); neither decision alone would start its
    # convection. The fqmax cap on the humidity ratio is a plateau of the
    # same kind and stays hard: it engages only where the surface-layer
    # excess exceeds five times the cloud-base humidity gap.
    fpsa = _surrogate_mass_flux_pressure_factor(
        psa, parameters.convection.psmin, parameters.convection.psmin_smoothing)
    fmass = fm0 * fpsa * jnp.minimum(fqmax, excess / (qmax - qb))
    cbmf = mask * fmass

    # Upward fluxes at upper boundary
    fus, fuq = fmass * se[k], fmass * qmax

    # Downward fluxes at upper boundary
    fds, fdq = fmass * sb, fmass * qb

    # Net flux of dry static energy and moisture
    dfse, dfqa = dfse.at[k].set(fds - fus), dfqa.at[k].set(fdq - fuq)

    # 3.2 Intermediate layers (entrainment)

    # replace loop with masking
    _k_3d = jnp.arange(kx)[:, jnp.newaxis, jnp.newaxis]
    loop_mask = (kx - 2 >= _k_3d) & (_k_3d >= flux_top)
    
    #start by making entrainment profile:
    _enmass_3d = loop_mask * _zeros_3d().at[1:-1].set(entr[:, jnp.newaxis, jnp.newaxis] * psa * cbmf)

    # Upward fluxes at upper boundary of mass, energy, moisture. Between
    # detrain_sigma and cloud top the plume sheds mass at each interface
    # (_survival); the shed air carries the plume's own dry static energy and
    # moisture, and its condensate is removed below. At detrain_fraction = 0
    # the survival is 1 and these are SPEEDY's undetrained plume fluxes.
    survival = _survival(
        physics_data.speedy_coords.hsg, flux_top,
        parameters.convection.detrain_fraction, parameters.convection.detrain_sigma)
    plume = [_plume_fluxes(base_flux, _enmass_3d * tracer, survival)
             for base_flux, tracer in ((fmass, 1), (fus, se), (fuq, qa))]
    (_fmass_3d, shed_m), (_fus_3d, _), (_fuq_3d, shed_q) = plume

    # Downward fluxes
    _fds_3d, _fdq_3d = (_fmass_3d * _sb_3d).at[-1].set(fds), (_fmass_3d * _qb_3d).at[-1].set(fdq)

    # Detrained condensate. The air detrained in layer m is what the plume had
    # on entering it (the flux through the interface below plus what layer m
    # entrains) less what it keeps: mass D, moisture Q_d. It leaves the plume
    # saturated at the layer's own temperature, so the moisture it holds
    # beyond D * qsat condenses and rains out (the same excess over saturation
    # that SPEEDY rains out at the single top layer), the latent heat warming
    # the layer it detrains into. The detrained air thereby keeps its moist
    # static energy and the rain leaves with none, so column moist static
    # energy and water close as they do for the top-layer precipitation.
    # Where the plume is drier than saturation nothing condenses and the
    # detrained air keeps its own moisture. Formed per unit cloud-base mass
    # flux for the derivative, as the top-layer onset is (_surrogate_precnv).
    _enmass_unit_3d = loop_mask * _zeros_3d().at[1:-1].set(entr[:, jnp.newaxis, jnp.newaxis] * psa)
    (unit_fmass_3d, unit_shed_m), (unit_fuq_3d, unit_shed_q) = (
        _plume_fluxes(base, _enmass_unit_3d * tracer, survival)
        for base, tracer in ((1.0, 1), (qmax, qa)))
    condensate = loop_mask[:-1] * _surrogate_precnv(
        shed_q, shed_m, qsat[:-1], cbmf, unit_shed_q - unit_shed_m * qsat[:-1],
        parameters.convection.precnv_smoothing)

    # Calculate flux convergences, with the detrained condensate's rain and its latent heat
    dfse = dfse.at[:-1].set(loop_mask[:-1] * (jnp.diff(_fus_3d - _fds_3d, axis=0)) + alhc * condensate)
    dfqa = dfqa.at[:-1].set(loop_mask[:-1] * (jnp.diff(_fuq_3d - _fdq_3d, axis=0)) - condensate)

    # Secondary moisture flux
    delq = loop_mask * (parameters.convection.rhil * qsat - qa)
    moisture_flux_mask = delq > 0.
    fsq_masked = moisture_flux_mask * parameters.convection.smf * cbmf * delq
    dfqa += fsq_masked
    dfqa = dfqa.at[-1].add(-jnp.sum(fsq_masked, axis=0))

    # assuming that take_along_axis is at least as well-optimized as any workaround via masking
    index_array = lambda array, index: jnp.squeeze(jnp.take_along_axis(array, index[jnp.newaxis], axis=0), axis=0)
    pad_array = lambda array: jnp.pad(array, ((0, 2), (0, 0), (0, 0)), mode='constant', constant_values=0)
    fmass, fus, fuq, fds, fdq = (index_array(pad_array(_flux_3d), flux_top)
                                 for _flux_3d in (_fmass_3d, _fus_3d, _fuq_3d, _fds_3d, _fdq_3d))
    
    # 3.3 Top layer (condensation and detrainment)
    k = flux_top - 1

    # Flux of convective precipitation: the plume's moisture flux above
    # saturation at cloud top. The onset hinge zeroes the gradient of every
    # parameter through non-precipitating columns. Every plume flux is
    # proportional to the cloud-base mass flux, so the onset is also formed
    # per unit of it (unit_excess, the same plume without the cbmf factor)
    # for the derivative, which is then a whole plume's rain in a column
    # that is switching on (see _smooth_precnv). The value is the hard
    # hinge on the fluxes; precnv_smoothing > 0 [g/kg per unit cloud-base
    # mass flux] gives it the derivative of a softplus of that half-width.
    qsatb = index_array(pad_array(interpolate(qsat)), k)
    fmass_unit, fuq_unit = (
        index_array(pad_array(unit_flux_3d), flux_top)
        for unit_flux_3d in (unit_fmass_3d, unit_fuq_3d)
    )
    unit_excess = fuq_unit - fmass_unit * qsatb
    precnv_top = _surrogate_precnv(
        fuq, fmass, qsatb, cbmf, unit_excess, parameters.convection.precnv_smoothing)
    # Precipitation is the top layer's plus every detraining layer's condensate.
    precnv = precnv_top + jnp.sum(condensate, axis=0)

    # Net flux of dry static energy and moisture
    i, j = jnp.meshgrid(jnp.arange(ix), jnp.arange(il), indexing="ij")
    dfse = dfse.at[k, i, j].set(fus - fds + alhc * precnv_top)
    dfqa = dfqa.at[k, i, j].set(fuq - fdq - precnv_top)

    # Rain evaporation and the saturated downdraft act on the rain made above
    # (the top layer's and every detraining layer's) and move water and moist
    # static energy between layers; the surface precipitation loses the rain
    # they take. Concrete zeros of rain_evap_coef and downdraft_fraction leave
    # the block out of the program (rain_sinks False), so the scheme is then the
    # one without them bit for bit.
    if rain_sinks:
        rain_made = (jnp.arange(kx)[:, jnp.newaxis, jnp.newaxis] == (flux_top - 1)[jnp.newaxis]) * precnv_top[jnp.newaxis]
        rain_made = rain_made.at[:-1].add(condensate)
        ev_dfse, ev_dfqa, removed = _rain_evaporation_and_downdraft(
            rain_made, se, qa, qsat, state.temperature, _sb_3d, _qb_3d, cbmf, flux_top,
            psa, physics_data.speedy_coords, parameters.convection)
        dfse = dfse + ev_dfse
        dfqa = dfqa + ev_dfqa
        precnv = precnv - removed

    # convection in Speedy generates net *flux* -- not tendencies, so we convert dfse and dfqa to tendencies here
    # Another important note is that this goes from 2:kx in the fortran

    # Compute tendencies due to convection. Logic from physics.f90:127-130
    rps = 1/psa
    ttend = dfse.at[1:].set(dfse[1:] * rps * physics_data.speedy_coords.grdscp[1:, jnp.newaxis, jnp.newaxis])
    qtend = dfqa.at[1:].set(dfqa[1:] * rps * physics_data.speedy_coords.grdsig[1:, jnp.newaxis, jnp.newaxis])

    convection_out = physics_data.convection.copy(se=se, iptop=iptop, cbmf=cbmf, qdif=qdif, precnv=precnv)
    physics_data = physics_data.copy(convection=convection_out)
    physics_tendencies = PhysicsTendency.zeros(
        shape=state.temperature.shape,
        temperature=ttend,
        specific_humidity=qtend
    )
    
    return physics_tendencies, physics_data
