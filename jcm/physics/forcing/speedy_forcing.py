from jcm.terrain import TerrainData
from jcm.physics.speedy.params import Parameters
from jcm.physics.speedy.physics_data import ablco2_ref, PhysicsData
from jcm.forcing import ForcingData, DEFAULT_CO2_VMR_PPMV
from jcm.forcing import land_snow_cover as land_snow_cover_of
from jcm.physics_interface import PhysicsState, PhysicsTendency
from jcm.physics.radiation.speedy_shortwave import get_zonal_average_fields
import jax.numpy as jnp


# Reference CO2 concentration (ppmv) at which the CO2-band absorptivity
# `ModRadConParameters.ablco2_ref` applies: the forcing's default concentration
# (`jcm.forcing.DEFAULT_CO2_VMR_PPMV`, 420 ppmv), so a run with the default
# forcing absorbs with `ablco2_ref` itself -- SPEEDY's 6.0 unless tuned, the
# value its Fortran uses without the `increase_co2` ramp -- and any other
# concentration scales it linearly.
CO2_VMR_REF_PPMV = DEFAULT_CO2_VMR_PPMV


def ablco2_from_co2_vmr(co2_vmr_ppmv: jnp.ndarray, ablco2_ref=ablco2_ref) -> jnp.ndarray:
    """CO2 absorptivity used by SPEEDY shortwave/longwave, derived from
    a CO2 mixing ratio (ppmv).

    Linear scaling against the reference: `ablco2 = ablco2_ref * C / C_ref`,
    with `ablco2_ref` the absorptivity at the reference concentration (the
    `ModRadConParameters.ablco2_ref` tunable; SPEEDY's value by default).
    Chosen because SPEEDY's legacy `exp(0.005 * dyears)` ramp grew the
    absorptivity at ~0.5%/yr, close to the historical growth rate of the CO2
    concentration. A pure log-in-ratio mapping (CO2
    radiative-forcing physics) is also reasonable; the regression test in
    `speedy_co2_test.py` pins the linear form.
    """
    return ablco2_ref * co2_vmr_ppmv / CO2_VMR_REF_PPMV


def set_forcing(
    state: PhysicsState,
    physics_data: PhysicsData,
    parameters: Parameters,
    forcing: ForcingData=None,
    terrain: TerrainData=None,
    land_snow_cover=None,
    land_albedo=None,
) -> tuple[PhysicsTendency, PhysicsData]:
    """Set the step's radiative boundary conditions (albedo, CO2, insolation).

    ``land_snow_cover`` replaces the prescribed snow cover and ``land_albedo``
    the land albedo when an interactive land supplies them (the SLIM land:
    its snow bucket's cover, and its own albedo maps or ``None`` for SPEEDY's
    ``alb0 + cover·(albsn − alb0)``).
    """
    # 2. daily-mean radiative forcing
    physics_data = get_zonal_average_fields(state, physics_data, forcing=forcing, terrain=terrain)

    # total surface albedo
    fmask = terrain.fmask

    # Whole-land snow cover: ``snowc_am`` describes the non-glacier land and
    # a glacier is fully snow covered (the bundle convention, see
    # ``jcm.forcing.land_snow_cover``). With it, ``alb0 + S·(albsn − alb0)``
    # is exactly the tile average of the glacier at ``albsn`` and the
    # non-glacier land at its background plus snow. A forcing without a
    # glacier map (the T30 climatology) gives ``min(1, snowc_am)``.
    if land_snow_cover is None:
        snowc = land_snow_cover_of(forcing.snowc_am,
                                   getattr(forcing, "glacier_fraction", None))
    else:
        snowc = land_snow_cover
    alb_l = forcing.alb0 + snowc * (parameters.mod_radcon.albsn - forcing.alb0)
    if land_albedo is not None:
        alb_l = land_albedo
    alb_s = parameters.mod_radcon.albsea + forcing.sice_am * (parameters.mod_radcon.albice - parameters.mod_radcon.albsea)
    albsfc = alb_s + fmask * (alb_l - alb_s)

    ablco2 = ablco2_from_co2_vmr(forcing.co2_vmr, parameters.mod_radcon.ablco2_ref)

    mod_radcon = physics_data.mod_radcon.copy(snowc=snowc, alb_l=alb_l, alb_s=alb_s, albsfc=albsfc, ablco2=ablco2)

    physics_data = physics_data.copy(mod_radcon=mod_radcon)
    physics_tendencies = PhysicsTendency.zeros(state.temperature.shape)

    return physics_tendencies, physics_data


def diffusion_correction(tsfc, phis0, fsg) -> dict:
    """SPEEDY's orographic corrections to the horizontal diffusion of T and q.

    SPEEDY hyperdiffuses ``T + tcorh*tcorv`` and ``q + qcorh*qcorv`` instead of
    the raw fields (``time_stepping.f90::step``): on sigma surfaces the
    temperature and humidity fall with the height of the ground, and diffusing
    that orographic contrast would carry heat and moisture up the slopes of
    every mountain. The corrections add back, to first order, what a sigma
    level loses by lying at the height of the orography, so the diffused field
    is roughly the one on pressure surfaces. The horizontal components are set
    with the forcing (``forcing.f90::set_forcing``), the vertical ones once
    (``horizontal_diffusion.f90::initialize_horizontal_diffusion``):

    - ``tcorh = gamma/(1000 g) * phis0``, the temperature a standard lapse
      rate ``gamma`` puts between sea level and the ground, and
      ``tcorv = sigma**(R gamma / (1000 g))``, zero at the top level;
    - ``qcorh = refrh1 * (qsat(tsfc + tcorh, 1000 hPa) - qsat(tsfc, psfc))``,
      the humidity at ``refrh1`` relative humidity the same column would
      carry at sea level over what it carries at the ground (``psfc`` is the
      standard-atmosphere pressure there), and ``qcorv = sigma**(hscale/hshum)``,
      zero at the top two levels.

    The top-level zeros are SPEEDY's level indices, kept on any level count.

    Args:
        tsfc: Surface temperature [K], SPEEDY's ``fmask_l*stl_am +
            fmask_s*sst_am`` (any horizontal shape).
        phis0: Spectrally truncated surface geopotential [m2/s2]
            (``TerrainData.phis0``, SPEEDY's ``phis0``), same shape as
            ``tsfc``. The truncation matters to ``qcorh``, which is not
            linear in it.
        fsg: Full sigma levels, top first, shape ``(kx,)``.

    Returns:
        ``{"temperature": [K], "specific_humidity": [kg/kg]}``, each
        ``(kx, *horiz)``: the corrections the dynamical core adds before it
        diffuses and removes afterwards
        (:meth:`jcm.dycore.dinosaur.dycore.DinosaurDycore.step`).

    """
    from jcm.physics.clouds.speedy_humidity import get_qsat
    from jcm.physics.speedy.physical_constants import gamma, hscale, hshum, refrh1
    import jcm.constants as c

    gamlat = gamma / (1000.0 * c.grav)                 # K per m2 s-2 (setgam)
    corh = gamlat * phis0                              # tcorh [K]
    tref = tsfc + corh
    psfc = (tsfc / tref) ** (1.0 / (c.rd * gamlat))    # p_sfc / 1000 hPa
    qref = get_qsat(tref, jnp.ones_like(tref), 1.0)    # at 1000 hPa [g/kg]
    qsfc = get_qsat(tsfc, psfc, 1.0)                   # at the ground [g/kg]
    qcorh = 1.0e-3 * refrh1 * (qref - qsfc)            # [kg/kg]

    kx = fsg.shape[0]
    levels = jnp.arange(kx)
    tcorv = jnp.where(levels >= 1, fsg ** (c.rd * gamlat), 0.0)
    qcorv = jnp.where(levels >= 2, fsg ** (hscale / hshum), 0.0)
    column = (kx,) + (1,) * jnp.ndim(tsfc)
    return {
        "temperature": tcorv.reshape(column) * corh,
        "specific_humidity": qcorv.reshape(column) * qcorh,
    }
