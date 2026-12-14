"""Shared data structures and timestep constants for the Lohmann 2M scheme.

Split out of the monolithic ``lohmann_2m.py`` module (pure move, no
numerical change) so the process submodules can share the tendency
container and the ECHAM timestep-derived constants without cycles.
This module must not import any other module from this package.
"""

import jax
import jax.numpy as jnp
import tree_math
from typing import NamedTuple
from math import pi

import jcm.constants as c

from ..lohmann_2m_params import CloudParams2M


class MicrophysicsTendencies_2M(NamedTuple):
    """Tendencies from microphysics processes"""
    
    dtedt: jnp.ndarray          # Temperature tendency (K/s)
    dqdt: jnp.ndarray           # Specific humidity tendency (kg/kg/s)
    dqcdt: jnp.ndarray          # Cloud water tendency (kg/kg/s)
    dqidt: jnp.ndarray          # Cloud ice tendency (kg/kg/s)
    dqncdt: jnp.ndarray         # Cloud droplet number tendency (1/kg/s)
    dqnidt: jnp.ndarray         # Cloud ice crystal number tendency (1/kg/s)
    dqrdt: jnp.ndarray          # Rain water tendency (kg/kg/s)
    dqsdt: jnp.ndarray          # Snow tendency (kg/kg/s)

class ScavengingLedger(NamedTuple):
    """The ECHAM-HAM wet-scavenging interface (``cloud_subm_2``, #708).

    ECHAM-HAM does not reconstruct aerosol scavenging from cover x
    grid-mean state: ``cloud_subm_2`` receives the process-time ledger the
    microphysics itself integrated. These are its per-level equivalents,
    per column (each field is ``(nlev,)`` inside the scheme, stacked to
    ``(nlev, ncols)`` by the term's vmap). Published on ``CloudData`` for
    the JAM wet-deposition and cloud-borne exchange terms.

    ``incloud_liquid`` / ``incloud_ice`` are ECHAM's ``zmlwc``/``zmiwc``:
    the IN-CLOUD condensate captured just before precipitation formation
    (section 7), after the assembly's faithful zeroing (cells whose
    post-write-back cover fell below ``clc_min``, or whose value is below
    1e-20, carry zero — mo_cloud_micro_2m.f90:3660-3665). A zeroed pool
    with a positive formation rate therefore marks a cell the step fully
    converted to precipitation; consumers must treat that as
    scavenged-fraction 1, not 0 (the one documented deviation from
    HAMMOZ's ``prep_wetdep_hydro``, which maps it to 0 and misses the
    removal — the #708 dead zone).

    The formation rates are IN-CLOUD [kg/kg/s]: ``rain_formation`` is
    ``zmratepr`` (KK2000 autoconversion + both accretion pathways),
    ``snow_formation`` is ``zmrateps`` (ice-sedimentation seed per ECHAM
    1243, overwritten by aggregation + ice accretion where the cold chain
    runs, per the Fortran MERGE at 3310), and ``liquid_riming`` is
    ``zmsnowacl`` (cloud droplets collected by falling snow — a LIQUID
    sink into the frozen precip). ``snow_formation`` can be NEGATIVE: the
    sedimentation seed is signed, as ECHAM's (2258-2265), and is negative
    in a level that absorbs more falling ice than it sheds. Consumers floor
    it on its own, apart from the liquid rates, as HAM does
    (mo_hammoz_wetdep.f90:428-435).

    ``process_cloud_fraction`` is the cover the processes actually ran
    under (pre-write-back ``paclc``): the in-droplet share of interstitial
    aerosol during the step, where the post-microphysics
    ``CloudData.cloud_fraction`` is already 0 in emptied cells.

    ``condensate_evaporation`` is the grid-mean cloud-condensate
    evaporation ledger [kg/kg/s] (``zxlevap + zxievap``, #707): condensate
    in cloud-free cells plus the clear-sky share of positive increments
    returned to vapour. This is the resuspension key — a droplet that
    evaporates releases its aerosol; one that rains out does not.
    """

    incloud_liquid: jnp.ndarray            # zmlwc [kg/kg, in-cloud]
    incloud_ice: jnp.ndarray               # zmiwc [kg/kg, in-cloud]
    rain_formation: jnp.ndarray            # zmratepr/dt [kg/kg/s, in-cloud]
    snow_formation: jnp.ndarray            # zmrateps/dt [kg/kg/s, in-cloud; signed]
    liquid_riming: jnp.ndarray             # zmsnowacl/dt [kg/kg/s, in-cloud]
    process_cloud_fraction: jnp.ndarray    # paclc at process time [1]
    condensate_evaporation: jnp.ndarray    # (zxlevap+zxievap)/dt [kg/kg/s]


@tree_math.struct
class HeterogeneousFreezingAerosol:
    """The aerosol inputs of ECHAM-HAM's mixed-phase heterogeneous freezing.

    The eight fields ``mo_ham_freezing.f90::ham_IN_setup`` hands to
    ``het_mxphase_freezing`` through ``cloud_subm_1`` (mo_cloud_micro_2m.f90
    726-734, 1552-1567), per level ``(nlev, ncols)`` (``(nlev,)`` inside the
    column function). A composition with a prognostic aerosol publishes them
    under the diagnostics key ``"freezing_aerosol"``; the 2M scheme then
    freezes supercooled cloud water at ECHAM's contact and immersion rates.
    Without it the scheme uses its aerosol-free DeMott (2010) closure.

    The dust and BC fractions are dimensionless in [0, 1]:

    * ``dust_soluble`` / ``bc_soluble`` (``pfracdusol`` / ``pfracbcsol``):
      the surface-weighted number of activated droplets containing dust /
      black carbon over the activated CDNC (immersion freezing);
    * ``dust_insoluble_accumulation`` / ``dust_insoluble_coarse`` /
      ``bc_insoluble`` (``pfracduai`` / ``pfracduci`` / ``pfracbcinsol``):
      the surface-weighted dust / BC number of the insoluble modes over the
      total insoluble number (Brownian contact freezing).

    The radii [m] are the wet radii of the insoluble Aitken, accumulation and
    coarse modes (``prwetki`` / ``prwetai`` / ``prwetci``); zero for a mode
    the population does not have, which ECHAM treats as no contact nuclei.
    """

    dust_soluble: jnp.ndarray
    dust_insoluble_accumulation: jnp.ndarray
    dust_insoluble_coarse: jnp.ndarray
    bc_soluble: jnp.ndarray
    bc_insoluble: jnp.ndarray
    wet_radius_insoluble_aitken: jnp.ndarray
    wet_radius_insoluble_accumulation: jnp.ndarray
    wet_radius_insoluble_coarse: jnp.ndarray


def microphysics_dt_constants(dt: jnp.ndarray, params: CloudParams2M) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Constants that depend on the microphysics timestep. Here for consistency with ECHAM6,
    where they cannot be parameters.
    Constants are defined locally in each subroutine where needed.
    """
    ztmst = dt
    ztmst_rcp = 1.0 / jnp.maximum(ztmst, params.eps)
    zcons1 = c.cpd*c.vtmpc2
    # Match the ECHAM Fortran (mo_cloud_micro_2m.f90 line 535):
    # ``zcons2 = ztmst_rcp * rgrav = 1 / (dt * g)``. The earlier port had
    # ``ztmst * rgrav`` which was dt^2 too large in every site that uses
    # zcons2 to convert ``pdp * mmr`` into a flux (kg/m^2/s) — so the
    # large-scale surface precip diagnostic came out ~dt^2 (~5x10^5 at
    # dt=12 min) too large, and the latent heat in melt/sub paths was
    # similarly mis-scaled.
    zcons2 = ztmst_rcp * c.rgrav
    zcons3 = 1.0 / ( pi*params.crhosno*params.cn0s*params.cvtfall**(1.0/1.16) )**0.25
    
    return ztmst, ztmst_rcp, zcons1, zcons2, zcons3


def melt_energy_limit_derivative(melt_capacity, params: CloudParams2M):
    """Give the melt energy limit the derivative ``params`` selects.

    ECHAM's ``melting_snow_and_ice`` limits melting by the heat that brings
    the layer from ``ptm1`` to ``tmelt``: ``zcons2*max(0, T_m1 - tmelt)*dp
    /(Ls - Lv)`` [kg/m^2/s], with ``Ls - Lv = Lf`` over cp. The callers form
    that value; this returns it unchanged.

    With ``params.melt_surrogate_derivative`` (off by default) its
    derivative is that of the limit held at its value (zero). Where the limit binds,
    the layer sits just above ``tmelt`` and its exact slope, ``cp/Lf`` per
    kelvin of ``T_m1``, is multiplied by what the same step does with the
    melt: in a clear layer the melt water of the falling ice evaporates
    (scheme section 4, ``zxlevap``), cooling by ``(Lf + Lv)/Lf`` ~ 8.5 K per
    kelvin; melted snow escapes the snow sublimation below it, warming by
    about ``Lv/Lf``. One step then maps a temperature perturbation of the
    layer to about -6.6 or +7.5 times itself (#1281): the forward map's own
    slope, on the warm side of ``tmelt`` only. The forward map stays bounded
    because the next step starts below ``tmelt``, where its slope is 1,
    while the tangent compounds the factor at every step whose anchor lands
    above. Held, melting still responds to the falling fluxes, and the
    switch at ``tmelt`` keeps its (zero) reference derivative. False (the
    default): the exact derivative, the forward map's own slope.
    """
    if not params.melt_surrogate_derivative:
        return melt_capacity
    return jax.lax.stop_gradient(melt_capacity)
