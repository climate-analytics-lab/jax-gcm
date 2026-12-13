"""Parametrization of large-scale condensation."""
from functools import partial
from jax import jit
import jax.numpy as jnp
from jcm.terrain import TerrainData
from jcm.forcing import ForcingData
from jcm.physics.speedy.params import Parameters
from jcm.physics_interface import PhysicsTendency, PhysicsState
from jcm.physics.speedy.physics_data import PhysicsData
import jcm.constants as c
# alhc is SPEEDY's latent heat in J/g (q is in g/kg). cpd, p0, grav are shared
# and read as module attributes from jcm.constants.
from jcm.physics.speedy.physical_constants import alhc
from jcm.physics.speedy.smoothing import surrogate_max, surrogate_min
from jcm.physics.clouds.rain_evaporation import layer_rain_evaporation

@partial(jit, static_argnames=('rain_sinks',))
def get_large_scale_condensation_tendencies(
    state: PhysicsState,
    physics_data: PhysicsData,
    parameters: Parameters,
    forcing: ForcingData,
    terrain: TerrainData,
    rain_sinks: bool = True,
) -> tuple[PhysicsTendency, PhysicsData]:
    """Compute large-scale condensation and associated tendencies of temperature and moisture

    Args:
        psa: Normalized surface pressure
        qa: Specific humidity [g/kg] in the adapter-provided legacy state.
        qsat: Saturation specific humidity [g/kg] - humidity.qsat
        iptop: Cloud top diagnosed from precipitation due to convection and large-scale condensation conv.iptop
        rain_sinks: Static. False leaves the rain evaporation block out of the program;
            only right where ``rain_evap_coef`` is zero (the physics term sets it from
            the concrete parameter, ``rain_evaporation.is_switched_off``).

    Returns:
        iptop: Cloud top diagnosed from precipitation due to convection and large-scale condensation
        precls: Precipitation due to large-scale condensation
        dtlsc: Temperature tendency due to large-scale condensation
        dqlsc: Specific humidity tendency due to large-scale condensation

    """
    # 1. Initialization
    humidity = physics_data.humidity
    conv = physics_data.convection
    
    # Initialize outputs
    dtlsc = jnp.zeros_like(state.specific_humidity)
    dqlsc = jnp.zeros_like(state.specific_humidity)
    
    # Constants for computation
    qsmax = 10.0

    rtlsc = 1.0 / (parameters.condensation.trlsc * 3600.0)
    tfact = alhc / c.cpd
    prg = c.p0 / c.grav

    psa2 = state.normalized_surface_pressure ** 2.0

    # Tendencies of temperature and moisture
    # NB. A maximum heating rate is imposed to avoid grid-point-storm 
    # instability
    
    # Compute sig2, rhref, and dqmax arrays
    sig2 = physics_data.speedy_coords.fsg**2.0
    
    rhref = parameters.condensation.rhlsc + parameters.condensation.drhlsc * (sig2 - 1.0)
    # The boundary-layer threshold rhblsc applies at the bottom level only,
    # and only where it exceeds the profile's own value there,
    # rhlsc - drhlsc * (1 - sigma_bottom^2). The selection is a plateau for
    # whichever parameter loses it: below the profile value rhblsc has no
    # effect on the model and its reference derivative is exactly zero (an
    # optimiser that steps it below the threshold is never pulled back),
    # and above it the profile's own rhlsc and drhlsc have no derivative
    # at this level. The value is the
    # hard maximum; bl_threshold_smoothing > 0 (an RH fraction) gives it
    # the derivative of the hyperbolic smooth maximum, so the losing
    # parameter keeps a derivative that decays with its distance from the
    # threshold.
    rhref = rhref.at[-1].set(surrogate_max(
        rhref[-1], parameters.condensation.rhblsc,
        parameters.condensation.bl_threshold_smoothing))
    dqmax = qsmax * sig2 * rtlsc

    # Compute dqa array
    dqa = rhref[:, jnp.newaxis, jnp.newaxis] * humidity.qsat - state.specific_humidity

    # Calculate dqlsc and dtlsc where dqa < 0. Both updates are cast to the
    # state's dtype explicitly: ``fsg`` is float64 under jax_enable_x64 with
    # float32 physics (the pySES split), and an implicitly narrowing scatter
    # is deprecated in JAX (#797).
    negative_dqa_mask = dqa < 0
    dqlsc = dqlsc.at[1:].set(jnp.where(
        negative_dqa_mask[1:], dqa[1:] * rtlsc, 0.0).astype(dqlsc.dtype))
    # The grid-point-storm heating cap is a hard minimum: once a column
    # saturates it, every parameter's gradient through the heating is
    # exactly zero. The value is the hard cap; cap_smoothing > 0 (a
    # fraction of the cap) gives it the derivative of the hyperbolic smooth
    # minimum, so a residual gradient survives saturation.
    cap = dqmax[1:, jnp.newaxis, jnp.newaxis] * psa2
    dtlsc = dtlsc.at[1:].set(jnp.where(
        negative_dqa_mask[1:],
        tfact * surrogate_min(-dqlsc[1:], cap, parameters.condensation.cap_smoothing * cap),
        0.,
    ).astype(dtlsc.dtype))

    # Update iptop to first level with condensation (dqa < 0), or keep conv.iptop if no condensation
    condensation_mask = dqa[1:] < 0
    first_cond_level = jnp.where(
        jnp.any(condensation_mask, axis=0),
        jnp.argmax(condensation_mask, axis=0) + 2,  # +2 for 1-indexed and [1:] slice
        conv.iptop  # No condensation: keep conv.iptop unchanged
    )
    iptop = jnp.minimum(first_cond_level, conv.iptop)

    # Large-scale precipitation
    pfact = physics_data.speedy_coords.dhs * prg
    precls = 0. - jnp.sum(pfact[1:, jnp.newaxis, jnp.newaxis] * dqlsc[1:], axis=0)
    precls *= state.normalized_surface_pressure

    # Evaporation of the rain falling through layers that do not condense. The
    # rain made in a layer (pfact * -dqlsc * psa, g m-2 s-1) falls through every
    # layer below it; a layer that itself condenses is saturated at the
    # condensation threshold and evaporates nothing. Each layer takes what the
    # shared law (rain_evaporation) allows from the flux still falling, adds it
    # as vapour (dqlsc) and removes its latent heat (dtlsc), and the surface
    # precipitation loses the column total, so water and moist static energy
    # are exactly as they were. A concrete rain_evap_coef of 0 leaves the block
    # out of the program (rain_sinks False), so the scheme is then the one
    # without evaporation bit for bit.
    if rain_sinks:
        psa = state.normalized_surface_pressure
        kx = state.specific_humidity.shape[0]
        layer_dp = physics_data.speedy_coords.dhs[:, jnp.newaxis, jnp.newaxis] * c.p0 * psa
        layer_mass_unit = pfact[:, jnp.newaxis, jnp.newaxis] * psa  # kg m-2 of the layer
        rain_made = layer_mass_unit * (0.0 - dqlsc)
        falling = jnp.zeros_like(precls)
        evaporated = [jnp.zeros_like(precls)]
        for m in range(1, kx):
            falling = falling + rain_made[m]
            evap = layer_rain_evaporation(
                falling, state.specific_humidity[m], humidity.qsat[m], layer_dp[m],
                physics_data.speedy_coords.fsg[m],
                parameters.condensation.rain_evap_coef, parameters.condensation.rain_evap_rh_max,
                parameters.condensation.rain_evap_tau, ~negative_dqa_mask[m])
            falling = falling - evap
            evaporated.append(evap)
        evaporated = jnp.stack(evaporated)
        dqlsc = dqlsc + (evaporated / layer_mass_unit).astype(dqlsc.dtype)
        dtlsc = dtlsc - (tfact * evaporated / layer_mass_unit).astype(dtlsc.dtype)
        precls = precls - jnp.sum(evaporated, axis=0)

    condensation_out = physics_data.condensation.copy(precls=precls)
    convection_out = physics_data.convection.copy(iptop=iptop)
    physics_data = physics_data.copy(condensation=condensation_out, convection=convection_out)
    physics_tendencies = PhysicsTendency.zeros(shape=state.temperature.shape,temperature=dtlsc, specific_humidity=dqlsc)
    
    return physics_tendencies, physics_data
