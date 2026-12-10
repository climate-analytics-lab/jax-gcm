"""Tiedtke-Nordeng Mass-Flux Convection Scheme

This module implements the Tiedtke-Nordeng convection parameterization
in JAX, a port of ECHAM6.3's ``mo_cumastr.f90`` and the routines it calls
(``jcm/data/test/echam_cumastr_reference`` compares it with them compiled).

The scheme includes:
- Deep convection with CAPE closure
- Shallow convection with moisture convergence closure  
- Mid-level convection
- Convective momentum transport
- Downdraft processes

References:
- Tiedtke, M. (1989): A comprehensive mass flux scheme for cumulus
  parameterization in large-scale models. Mon. Weather Rev., 117, 1779-1800.
- Nordeng, T. E. (1994): Extended versions of the convective parametrization
  scheme at ECMWF and their impact on the mean and transient activity of the
  model in the tropics. ECMWF Tech. Memo. 206.


"""

import jax.numpy as jnp
import jax
from jax import lax
from typing import NamedTuple, Tuple

import jcm.constants as c
from jcm.physics.column_ops import take_level_axis0
# ECHAM's ``ua``-table saturation (Sonntag 1990) and the cuadjtq Newton
# adjustment; ``saturation_mixing_ratio`` is re-exported for flux_tendencies.
from jcm.physics.convection.tiedtke_nordeng.cuadjtq import (  # noqa: F401
    cuadjtq_newton,
    saturation_mixing_ratio,
)
from jcm.physics.thermodynamics import moist_isobaric_heat_capacity

# Import updraft, downdraft and flux modules after they're defined
# This avoids circular imports


# The scheme's data structures live in types.py; re-exported here so
# existing imports (updraft.py, downdraft.py, flux_tendencies.py, tests)
# keep working unchanged.
from jcm.physics.convection.tiedtke_nordeng.types import (  # noqa: F401
    CONVECTION_OUTPUT_ATTRS,
    ConvectionData,
    ConvectionParameters,
    ConvectionState,
    ConvectionTendencies,
)



def initialize_convection(temperature: jnp.ndarray,
                         humidity: jnp.ndarray,
                         pressure: jnp.ndarray,
                         u_wind: jnp.ndarray,
                         v_wind: jnp.ndarray,
                         config: ConvectionParameters) -> ConvectionState:
    """Initialize convection state variables
    
    Args:
        temperature: Environmental temperature (K) [nlev]
        humidity: Environmental specific humidity (kg/kg) [nlev]
        pressure: Environmental pressure (Pa) [nlev]
        u_wind: Zonal wind (m/s) [nlev]
        v_wind: Meridional wind (m/s) [nlev]
        config: Convection configuration
        
    Returns:
        Initial convection state

    """
    nlev = temperature.shape[0]
    
    # Initialize updraft properties with environmental values. Dtype follows
    # the inputs (not a hardcoded float32) so the scheme is correct whether the
    # model runs in float32 or float64 — both ``lax.cond`` branches must agree.
    tu = jnp.asarray(temperature)
    qu = jnp.asarray(humidity)
    lu = jnp.zeros_like(temperature)
    uu = jnp.asarray(u_wind)
    vu = jnp.asarray(v_wind)

    # Initialize downdraft properties.
    td = jnp.asarray(temperature)
    qd = jnp.asarray(humidity)
    ud = jnp.asarray(u_wind)
    vd = jnp.asarray(v_wind)

    # Initialize mass fluxes to zero.
    mfu = jnp.zeros_like(temperature)
    mfd = jnp.zeros_like(temperature)
    
    # Initialize convection diagnostics. The level indices and the type flag
    # are int32 EXPLICITLY: a bare ``jnp.array(0)`` is int64 whenever
    # ``jax_enable_x64`` is on (importing ``mam4_jax`` turns it on), and this
    # state is the no-convection branch of the activation ``lax.cond``,
    # whose other branch returns the int32 indices of the updraft scan.
    ktype = jnp.array(0, dtype=jnp.int32)  # No convection initially
    kbase = jnp.array(nlev - 1, dtype=jnp.int32)  # Surface level
    ktop = jnp.array(0, dtype=jnp.int32)   # Top level

    # Initialize precipitation (in the working float dtype, like the
    # profiles above, rather than the x64-dependent default of 0.0).
    prate = jnp.zeros((), dtype=jnp.result_type(temperature))
    
    return ConvectionState(
        tu=tu, qu=qu, lu=lu, uu=uu, vu=vu,
        td=td, qd=qd, ud=ud, vd=vd,
        mfu=mfu, mfd=mfd, entr=jnp.zeros_like(temperature),
        ktype=ktype, kbase=kbase, ktop=ktop,
        prate=prate,
        entrain_up=jnp.zeros_like(temperature),
        entrain_down=jnp.zeros_like(temperature),
    )


def cloud_base_lift(config: ConvectionParameters,
                    thvsig: jnp.ndarray | None = None) -> jnp.ndarray:
    """ECHAM ``cubase`` sub-grid buoyancy excess ``zlift`` [K].

    ``zlift = MIN(MAX(cminbuoy, MIN(cmaxbuoy, thvsig·cbfac)), 1.0)``
    (mo_cuinitialize.f90:291, mo_cuascent.f90:444). It represents the
    thermal excess of the warmest boundary-layer plumes over the grid-mean
    parcel, and it is what allows a parcel to cross the thin
    negative-buoyancy layer between its LCL and its LFC.

    ``thvsig`` is ECHAM's ``pthvsig``: the standard deviation of virtual
    potential temperature at the lowest interior interface (between the two
    lowest full levels, ``pthvvar(klev-1)``), produced by
    vdiff's PROGNOSTIC θ_v variance (``vdiff.f90:1338``). Passing it makes
    the convective trigger respond to what the boundary layer is actually
    doing — a well-mixed daytime layer carries a large σ(θ_v) and convects
    readily, a nocturnal stable layer carries almost none and does not. The
    scheme reads it off the ``vertical_diffusion`` diagnostic, which the
    TTE-TKE term publishes as ``thv_sigma``.

    ``config.cu_thvsig`` is the fallback for callers with no vdiff
    diagnostic — the column-mode tests and anyone driving the convection
    routine standalone. It is NOT the model path.

    Args:
        config: Convection configuration (cminbuoy / cmaxbuoy / cbfac, and
            the ``cu_thvsig`` fallback).
        thvsig: σ(θ_v) [K] from vdiff, shape ``(ncols,)`` or scalar. When
            ``None``, ``config.cu_thvsig`` is used.

    Returns:
        ``zlift`` [K], broadcasting against ``thvsig``.

    """
    sigma = config.cu_thvsig if thvsig is None else thvsig
    zlift = jnp.clip(sigma * config.cu_cbfac,
                     config.cu_cminbuoy, config.cu_cmaxbuoy)
    return jnp.minimum(zlift, 1.0)


def _toa_first_env(temperature, humidity, pressure, cp_moist, pressure_half,
                   env, layer_mass=None):
    """Canonicalise a trigger column to top-first and build its environment.

    Returns ``(is_surface_first, flip, t, q, p, cp, env)`` with every array
    top-first. ``env`` is used as given (it is always top-first); otherwise
    the ``cuini`` environment is built from ``pressure_half`` (flipped to
    top-first too) or, lacking it, reconstructed interfaces.
    """
    from .half_levels import half_level_environment, reconstruct_pressure_half
    is_surface_first = pressure[0] >= pressure[-1]
    flip = lambda a: jnp.where(is_surface_first, a[::-1], a)  # noqa: E731
    t, q, p, cp = (flip(a) for a in (temperature, humidity, pressure, cp_moist))
    if env is None:
        if pressure_half is None:
            lm = None if layer_mass is None else flip(layer_mass)
            paph = reconstruct_pressure_half(p, lm)
        else:
            paph = flip(pressure_half)
        env = half_level_environment(t, q, p, paph, cp)
    return is_surface_first, flip, t, q, p, cp, env


def find_cloud_base(temperature: jnp.ndarray,
                   humidity: jnp.ndarray,
                   pressure: jnp.ndarray,
                   config: ConvectionParameters,
                   thvsig: jnp.ndarray | None = None,
                   layer_thickness: jnp.ndarray | None = None,
                   cp_moist: jnp.ndarray | None = None,
                   pressure_half: jnp.ndarray | None = None,
                   env=None,
                   ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Find cloud base by ECHAM ``cubase``'s ``klab`` walk on half levels.

    Faithful port of ECHAM ``cubase`` (mo_cuinitialize.f90:276-320). The
    parcel starts at the lowest half level — the top interface of the bottom
    layer — with that interface's environment (``ptu = ptenh(klev)``,
    ``pqu = pqenh(klev)``, cuini), and is walked UP the interfaces one at a
    time, conserving dry static energy with the half-level moist heat
    capacity and geopotential::

        T_u(k) = ( pcpcu(k+1)·T_u(k+1) + pgeoh(k+1) − pgeoh(k) ) / pcpcu(k)

    which telescopes to a single lift from the lowest interface.

    At each interface, in order:

    1. **Dry buoyancy gate.** ``zbuo = Tv_u − Tv_e(ptenh, pqenh) + zlift``.
       If this is not positive the parcel could not have reached this level:
       ``klab`` falls to 0 and the column gets **no convection at all**.
    2. **Condensation** via the damped ``cuadjtq`` Newton step at the
       interface pressure. If the parcel condenses (``pqu < zqold``) this is
       the LCL, ``klab`` becomes 2, and **the walk stops here**.
    3. **Cloud-base test.** At that LCL only, with condensate loading:
       ``zbuo = T_u·(1 + vtmpc1·q_u − l_u) − Tv_e + zlift``. Cloud base
       exists iff this is positive.

    The consequence, which is ECHAM's and not an approximation of it: a
    column whose parcel is unbuoyant at its own LCL gets no convection,
    however thin the inhibition layer is. The reference does NOT search
    upward for the first condensing-and-buoyant level (the LFC).

    ``zlift`` is the sub-grid thermal excess from vdiff's prognostic θ_v
    variance (ECHAM ``pthvsig``); see :func:`cloud_base_lift`. Elevated
    convection is ``cubasmc``, ported in :func:`find_midlevel_cloud_base`.
    ``cubasmc`` fires only in a column that is not yet convective
    (``.NOT.ldcum``, mo_cuascent.f90:636), and a surface plume that passes
    cuasc's first cloud-level test makes it convective, so no second plume
    is seeded above it; one that takes no hold leaves the column to
    ``cubasmc`` in the second ascent, which the scheme's driver reproduces.

    The returned level is the cloud-base INTERFACE ``kcbot``, expressed as
    the index of the layer whose TOP interface it is (in the caller's
    ordering). ECHAM tests interfaces ``2 ≤ jk ≤ klev − 1``; without a
    cloud base the index is ECHAM's default ``kcbot = klev − 1``.

    Args:
        temperature: Environmental temperature (K) [nlev]
        humidity: Environmental specific humidity (kg/kg) [nlev]
        pressure: Full-level pressure (Pa) [nlev]
        config: Convection configuration
        thvsig: σ(θ_v) [K] from vdiff (ECHAM ``pthvsig``). ``None`` falls
            back to ``config.cu_thvsig``.
        layer_thickness: Accepted for call compatibility; the geopotential
            comes from the hydrostatic half-level environment.
        cp_moist: Moist heat capacity ``cpd·(1 + vtmpc2·q)`` [J/kg/K]
            [nlev] — ECHAM's ``pcpen``. ``None`` builds it from ``humidity``.
        pressure_half: Interface pressures [Pa] (nlev+1), same ordering as
            ``pressure``; reconstructed from ``pressure`` when ``None``.
        env: Precomputed top-first
            :class:`~.half_levels.HalfLevelEnvironment` (the scheme passes
            the one it built; the column must then be top-first).

    Returns:
        Tuple of (cloud_base_level, cloud_base_exists)

    """
    del layer_thickness
    nlev = temperature.shape[0]
    if cp_moist is None:
        cp_moist = moist_isobaric_heat_capacity(humidity)
    is_surface_first, _, _, _, _, _, env = _toa_first_env(
        temperature, humidity, pressure, cp_moist, pressure_half, env,
    )

    # The DSE walk from the lowest interface, telescoped: the seed's static
    # energy ``pcpcu(klev)·ptenh(klev) + pgeoh(klev)`` lifted with each
    # interface's ``pcpcu`` (mo_cuinitialize.f90:294-295).
    from .half_levels import cubase_seed_static_energy
    parcel_t_dry = (cubase_seed_static_energy(env) - env.geoh) / env.cpcu
    q_parcel = env.qenh[-1]
    parcel_t, parcel_q, parcel_l = cuadjtq_newton(
        parcel_t_dry, jnp.broadcast_to(q_parcel, parcel_t_dry.shape),
        env.paph[:-1],
    )
    condenses = parcel_l > 0.0            # ECHAM ``pqu(jk) < zqold(jk)``

    zlift = cloud_base_lift(config, thvsig)
    tv_env = env.tenh * (1.0 + c.vtmpc1 * env.qenh)
    # (1) sub-cloud dry buoyancy — the parcel still carries all its water.
    buoy_dry = parcel_t_dry * (1.0 + c.vtmpc1 * q_parcel) - tv_env + zlift
    # (3) cloud-base buoyancy with condensate loading.
    buoy_moist = (
        parcel_t * (1.0 + c.vtmpc1 * parcel_q - parcel_l) - tv_env + zlift
    )

    levels = jnp.arange(nlev)
    testable = (levels >= 1) & (levels <= nlev - 2)   # jk = 2 .. klev-1
    # ECHAM sets klab(klev) = 1 and walks up from klevm1. An interface is
    # REACHABLE only if every tested interface strictly below it kept
    # walking (non-condensing and dry-buoyant); the bottom interface always
    # does. Reverse cumulative product of the "keep walking" flag, shifted.
    keeps_walking = jnp.where(
        levels == nlev - 1, True, (~condenses) & (buoy_dry > 0.0))
    walk_from_below = jnp.flip(
        jnp.cumprod(jnp.flip(keeps_walking).astype(jnp.int32)))
    reachable = jnp.concatenate(
        [walk_from_below[1:] > 0, jnp.zeros(1, dtype=bool)])
    # The LCL is the lowest reachable interface that condenses; ECHAM stops
    # there.
    lcl_mask = reachable & condenses & testable
    has_lcl = jnp.any(lcl_mask)
    lcl = (nlev - 1) - jnp.argmax(jnp.flip(lcl_mask))   # largest index
    cloud_base_found = has_lcl & (take_level_axis0(buoy_moist, lcl) > 0.0)
    kcbot = jnp.where(cloud_base_found, lcl, nlev - 2)
    cloud_base_level = jnp.where(is_surface_first, nlev - 1 - kcbot, kcbot)
    return cloud_base_level, cloud_base_found


def find_midlevel_cloud_base(temperature: jnp.ndarray,
                             humidity: jnp.ndarray,
                             pressure: jnp.ndarray,
                             omega: jnp.ndarray,
                             layer_thickness: jnp.ndarray,
                             config: ConvectionParameters,
                             thvsig: jnp.ndarray | None = None,
                             cp_moist: jnp.ndarray | None = None,
                             pressure_half: jnp.ndarray | None = None,
                             env=None,
                             ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """ECHAM ``cubasmc``: the MID-LEVEL convection trigger.

    Faithful port of ECHAM ``cubasmc`` (mo_cuascent.f90:593-676), the
    second of the reference's two ways to start a plume. Where
    :func:`find_cloud_base` (``cubase``) lifts a *surface* parcel and so
    only fires for a moist, well-mixed boundary layer, this one starts a
    plume in a layer ``kk`` with **no surface connection at all**::

        .NOT.ldcum .AND. klab(kk+1) == 0
                   .AND. pqen(kk)   >  0.90·pqsen(kk)
                   .AND. pverv(kk)  <  0
                   .AND. pgeoh(kk)/grav > 1500 m

    — i.e. the environment there is within 10 % of saturation, resolved-scale
    ascent is lifting it, and the layer's top interface is above the
    boundary layer. ECHAM calls this from inside the ascent loop at every
    layer between ``nmctop`` (the 300 hPa level) and ``klevm1``, bottom-up,
    so the LOWEST qualifying layer wins.

    **The plume is seeded from the environment, not from the surface.**
    ``cubasmc`` sets ``kcbot = kk`` and seeds the plume at the layer's
    BOTTOM interface ``kk + 1``: ``pqu = pqen(kk)``, ``plu = 0``, and
    ``ptu = (pcpen·pten + pgeo − pgeoh(kk+1))/pcpen`` — the full-level
    environment brought dry-adiabatically down to that interface. Its
    cloud-base mass flux is the resolved ascent itself,
    ``clip(-omega/g, cmfcmin, cmfcmax)``, never rescaled (the Nordeng
    rescale is ``ktype == 1`` only, mo_cumastr.f90:898).

    **Retry-upward.** If the seeded plume is not buoyant after its first
    ascent step (across layer ``kk``, to its top interface) the ascent sets
    ``klab = 0`` there, and the next loop iteration lets ``cubasmc`` seed one
    layer higher. The net rule is therefore *the lowest qualifying layer
    whose plume survives its first step*, which is what the ``survives``
    term encodes — the DSE lift across the layer to an interface at or below
    the first ascent's 400 hPa cloud-top bound (the seed's static energy,
    ``pcpen(kk+1)·ptu(kk+1) + pgeoh(kk+1)`` with
    ``ptu(kk+1) = (pcpen(kk)·pten(kk) + pgeo(kk) − pgeoh(kk+1))/pcpen(kk)``,
    mo_cuascent.f90:641-649, converted back with the top interface's
    ``pcpcu``), a ``cuadjtq`` adjustment at the top
    interface pressure, and the buoyancy test against the half-level
    environment with the ``zlift`` bonus that applies because the interface
    below is ``klab == 1`` (mo_cuascent.f90:449).

    Once a seeded plume passes its first step the column is convective
    (``ldcum``) and ``cubasmc`` fires no more, so a plume that dies higher up
    is that column's convection, as in the reference.

    Args:
        temperature: Environmental temperature (K) [nlev]
        humidity: Environmental specific humidity (kg/kg) [nlev]
        pressure: Full-level pressure (Pa) [nlev]
        omega: Pressure vertical velocity Dp/Dt (Pa/s) [nlev], negative
            upward. This is ECHAM's ``pverv``; jcm takes it from the
            dycore's ``omega`` physics field. A zero profile (no provider)
            leaves the trigger permanently off, which is the correct
            physics for a column with no resolved ascent.
        layer_thickness: Accepted for call compatibility; heights come from
            the hydrostatic half-level environment.
        config: Convection configuration
        thvsig: σ(θ_v) [K] from vdiff, for the ``zlift`` in the survival
            test. ``None`` falls back to ``config.cu_thvsig``.
        cp_moist: Moist heat capacity ``cpd·(1 + vtmpc2·q)`` [J/kg/K]
            [nlev] (ECHAM ``pcpen``). ``None`` builds it from ``humidity``.
        pressure_half: Interface pressures [Pa] (nlev+1), same ordering as
            ``pressure``; reconstructed when ``None``.
        env: Precomputed top-first half-level environment.

    Returns:
        Tuple of (mid_level_base, mid_level_base_exists): the index of the
        seeding layer ``kk`` (= ``kcbot``) in the caller's ordering.

    """
    del layer_thickness
    nlev = temperature.shape[0]
    if cp_moist is None:
        cp_moist = moist_isobaric_heat_capacity(humidity)
    is_surface_first, flip, t, q, p, cp, env = _toa_first_env(
        temperature, humidity, pressure, cp_moist, pressure_half, env,
    )
    w = flip(omega)

    levels = jnp.arange(nlev)
    eligible = (
        (q > config.cu_midlev_rh * env.qsen)
        & (w < 0.0)
        & (env.geoh / c.grav > config.cu_midlev_zmin)
        # ECHAM ``ik < klevm1``: the lowest two layers are ``cubase``'s.
        & (levels <= nlev - 3)
        # ECHAM ``ik > nmctop``: no mid-level base at or above 300 hPa.
        # ECHAM fixes ``nmctop`` once from a reference 101320 Pa surface
        # pressure; evaluating the same cut on the live column instead makes
        # it independent of resolution and of surface pressure, which is the
        # quantity the criterion is really about.
        & (p > config.cu_midlev_ptop)
        & jnp.asarray(config.cu_lmfmid, dtype=bool)
    )

    # Survival of a seed in layer kk: the seed at interface kk+1 carries
    # ``pcpen(kk+1)·ptu(kk+1) + pgeoh(kk+1)`` (mo_cuascent.f90:641-649); one
    # DSE-conserving lift across the layer to interface kk, the damped
    # Newton adjustment there, then the buoyancy test WITH ``zlift``.
    from .half_levels import cubasmc_seed_static_energy
    t_lift = (cubasmc_seed_static_energy(cp, env) - env.geoh) / env.cpcu
    parcel_t, parcel_q, parcel_l = cuadjtq_newton(t_lift, q, env.paph[:-1])
    zlift = cloud_base_lift(config, thvsig)
    buoy = (
        parcel_t * (1.0 + c.vtmpc1 * parcel_q - parcel_l)
        - env.tenh * (1.0 + c.vtmpc1 * env.qenh)
        + zlift
    )
    # The first step must also lie at or below the first ascent's cloud-top
    # bound for a column without a surface plume — the interface just above
    # 400 hPa (``jk ≥ kctop0``, mo_cuascent.f90:191, 450-451).
    from .updraft import no_cubase_cloud_top_bound
    kctop0 = no_cubase_cloud_top_bound(env.paph)
    survives = (parcel_l > 0.0) & (buoy > 0.0) & (levels >= kctop0)

    ok = eligible & survives
    found = jnp.any(ok)
    base = (nlev - 1) - jnp.argmax(jnp.flip(ok))    # lowest qualifying layer
    base = jnp.where(found, base, nlev - 2)
    base_level = jnp.where(is_surface_first, nlev - 1 - base, base)
    return base_level, found


def midlevel_mass_flux(omega_at_base: jnp.ndarray,
                       config: ConvectionParameters) -> jnp.ndarray:
    """ECHAM ``cubasmc`` cloud-base mass flux for mid-level convection.

    ``zzzmb = MIN(cmfcmax, MAX(cmfcmin, -pverv/grav))``
    (mo_cuascent.f90:643-645). The mid-level plume is driven by the
    resolved ascent that triggered it, so its amplitude is that ascent
    expressed as a mass flux — there is no CAPE or moisture-budget closure
    here, and ECHAM leaves this value alone (the Nordeng rescale is
    ``ktype == 1`` only).
    """
    return jnp.clip(-omega_at_base / c.grav, config.cmfcmin, config.cmfcmax)


def _calculate_cape_cin(temperature: jnp.ndarray,
                      humidity: jnp.ndarray,
                      pressure: jnp.ndarray,
                      layer_thickness: jnp.ndarray,
                      cloud_base: int,
                      config: ConvectionParameters,
                      smooth_window=False) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Calculate CAPE and CIN for convective instability.

    Lifts a surface parcel: dry-adiabatic up to cloud base, moist-
    adiabatic above. CAPE is the positive-buoyancy work done between the
    LFC (level of free convection) and the EL (equilibrium level); CIN
    is the magnitude of negative-buoyancy work between cloud base and
    LFC. Stratospheric layers above the EL — where the parcel cools to
    absurdly low temperatures and gives massive bogus negative buoyancy
    — are not counted.

    A sounding diagnostic, not part of the scheme: ECHAM ``cumastr`` has no
    surface-parcel CAPE (its trigger is the ``cubase`` buoyancy walk, the
    ``zlo1`` moisture-budget gate and the first ascent test, and its closure
    CAPE is the in-plume ``zcape``), and :func:`tiedtke_nordeng_convection`
    does not call this function. The textbook dry-``cpd`` Poisson lift and
    pseudo-adiabat therefore stay as they are; ECHAM's moist ``cp`` belongs
    to the ported plume and ledger.

    Works for either input ordering:
      * TOA-first (level 0 = TOA, ICON/ECHAM convention used by the
        running model)
      * surface-first (level 0 = surface, used by some unit tests)
    Internally we always work in surface-first form so the moist-adiabat
    scan steps in the natural surface→TOA direction. The output is in
    the input's ordering for backward compatibility.

    Args:
        temperature: Environmental temperature (K) [nlev]
        humidity: Environmental specific humidity (kg/kg) [nlev]
        pressure: Environmental pressure (Pa) [nlev]
        layer_thickness: Layer thickness (m) [nlev]
        cloud_base: Cloud base level index in the input ordering
        config: Convection configuration

    Returns:
        Tuple of (CAPE, CIN) in J/kg

    """
    nlev = len(temperature)

    # Reorder to surface-first: level 0 = surface, level nlev-1 = TOA.
    # ``flip`` is a no-op when the input is already surface-first.
    is_surface_first = pressure[0] >= pressure[-1]
    flip = lambda a: jnp.where(is_surface_first, a, a[::-1])
    T_sf = flip(temperature)
    q_sf = flip(humidity)
    p_sf = flip(pressure)
    dz_sf = flip(layer_thickness)
    cb_sf = jnp.where(is_surface_first, cloud_base, nlev - 1 - cloud_base)

    surf_temp = T_sf[0]
    surf_humid = q_sf[0]
    surf_press = p_sf[0]
    k_levels = jnp.arange(nlev)

    # Below cloud base — dry-adiabatic ascent. q is conserved, so the
    # parcel mixing ratio stays at the surface value.
    parcel_temp_dry = surf_temp * (p_sf / surf_press) ** (c.rd / c.cpd)

    # Above cloud base — moist (pseudoadiabatic) ascent. We scan
    # surface→TOA (increasing index in surface-first) and only step the
    # parcel temperature when we are AT or above cloud base; below cb
    # the parcel just rides the dry adiabat we already computed.
    #
    # If the parcel arrives at cb already supersaturated (surf_q >
    # qsat(parcel_dry_T, p_cb) — common when find_cloud_base picks the
    # next discrete level above the true LCL), condense the excess and
    # warm the parcel by L/cp times the condensate. This raises the
    # cloud-base parcel temperature to its physically meaningful value
    # and prevents spurious cold biases that crush CAPE for warm
    # tropical columns.
    #
    # The condensation must go through the damped ``cuadjtq`` Newton step
    # (same routine the updraft uses), not an undamped ``L/cp·(q - qs(T))``:
    # condensing warms the parcel, which raises qs, so the undamped form
    # over-condenses and over-warms — +6.5 K instead of +2.0 K for a
    # 290 K / 16 g/kg parcel at 900 hPa, inflating CAPE and pushing
    # columns across the deep/shallow type threshold (issue #661).
    parcel_temp_at_cb_dry = take_level_axis0(parcel_temp_dry, cb_sf)
    p_cb = take_level_axis0(p_sf, cb_sf)
    cloud_base_temp, _, _ = cuadjtq_newton(
        parcel_temp_at_cb_dry, surf_humid, p_cb,
    )

    def _step(parcel_t, args):
        p_curr, p_next, k = args
        dp = p_next - p_curr  # negative going up
        qs = saturation_mixing_ratio(p_curr, parcel_t)
        dTdp = (1.0 / p_curr) * (c.rd * parcel_t + c.alhc * qs) / (
            c.cpd + c.alhc ** 2 * qs / (c.rv * parcel_t ** 2)
        )
        new_t = parcel_t + dTdp * dp
        # If we haven't reached cloud base yet, hold the parcel at the
        # cloud-base temperature so the moist integration starts from
        # the right pressure when k finally crosses cb.
        below_cb = k < cb_sf
        new_t = jnp.where(below_cb, cloud_base_temp, new_t)
        return new_t, new_t

    p_pairs = (p_sf[:-1], p_sf[1:], k_levels[:-1])
    _, parcel_after = lax.scan(_step, cloud_base_temp, p_pairs)
    parcel_temp_moist_sf = jnp.concatenate(
        [cloud_base_temp[jnp.newaxis], parcel_after],
    )

    is_above_cb = k_levels >= cb_sf
    parcel_temp_sf = jnp.where(
        is_above_cb, parcel_temp_moist_sf, parcel_temp_dry,
    )
    parcel_qs_sf = jax.vmap(saturation_mixing_ratio)(p_sf, parcel_temp_sf)
    # On the pseudoadiabat the parcel carries its saturation value, but it can
    # never hold *more* vapour than the total water it lifted off the surface
    # with (condensate is precipitated out, so parcel total water only ever
    # decreases). Without the cap, a cloud-base level at which the parcel is
    # still marginally subsaturated is credited with invented moisture and an
    # unearned virtual-temperature buoyancy — the CAPE-side face of #661.
    parcel_q_sf = jnp.where(
        is_above_cb, jnp.minimum(parcel_qs_sf, surf_humid), surf_humid,
    )

    env_tv_sf = T_sf * (1.0 + 0.61 * q_sf)
    parcel_tv_sf = parcel_temp_sf * (1.0 + 0.61 * parcel_q_sf)
    buoyancy_sf = c.grav * (parcel_tv_sf - env_tv_sf) / env_tv_sf

    if smooth_window and config.cape_buoyancy_width > 0:
        from .switches import cape_cin_window
        return cape_cin_window(
            buoyancy_sf, dz_sf, is_above_cb, config.cape_buoyancy_width)

    # LFC: lowest-altitude (smallest surface-first index) at-or-above cb
    #      where buoyancy first becomes positive.
    pos_above_cb = (buoyancy_sf > 0) & is_above_cb
    has_lfc = jnp.any(pos_above_cb)
    # ``argmax`` returns the FIRST True; surface-first means lowest-
    # altitude True is the smallest index, which is what we want.
    lfc_sf = jnp.argmax(pos_above_cb)
    lfc_sf = jnp.where(has_lfc, lfc_sf, nlev)

    # EL: first level above LFC (larger index in surface-first) where
    # buoyancy turns non-positive again. Without an EL we integrate to
    # TOA (k = nlev - 1).
    above_lfc_mask = k_levels > lfc_sf
    el_candidate_mask = above_lfc_mask & ~(buoyancy_sf > 0)
    has_el = jnp.any(el_candidate_mask)
    el_sf = jnp.argmax(el_candidate_mask)
    el_sf = jnp.where(has_el, el_sf, nlev)

    in_cape_layer = (k_levels >= lfc_sf) & (k_levels < el_sf)
    in_cin_layer = is_above_cb & (k_levels < lfc_sf)

    cape_contrib = jnp.where(
        in_cape_layer & (buoyancy_sf > 0), buoyancy_sf * dz_sf, 0.0,
    )
    cin_contrib = jnp.where(
        in_cin_layer & (buoyancy_sf <= 0), -buoyancy_sf * dz_sf, 0.0,
    )

    cape = jnp.where(has_lfc, jnp.sum(cape_contrib), 0.0)
    cin = jnp.where(has_lfc, jnp.sum(cin_contrib), 0.0)

    return cape, cin


def _cape_cin_surrogate(t, q, p, dz, base, config):
    """TOA-first diagnostic with interpolated bases and a soft LFC/EL window."""
    from .updraft import column_environment

    def at_base(index):
        return jnp.stack(_calculate_cape_cin(
            t, q, p, dz, index, config, smooth_window=True))

    if not config.cloud_base_interpolation:
        return tuple(at_base(base))
    env = column_environment(t, q, p)
    lower, weight = _cloud_base_bracket(env, base, jnp.asarray(True))
    values = lax.map(at_base, jnp.stack([base, lower]))
    return tuple((1.0 - weight) * values[0] + weight * values[1])


def calculate_cape_cin(temperature: jnp.ndarray, humidity: jnp.ndarray,
                      pressure: jnp.ndarray, layer_thickness: jnp.ndarray,
                      cloud_base: int, config: ConvectionParameters
                      ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Surface-parcel CAPE and CIN [J/kg], with reference-exact values.

    See :func:`_calculate_cape_cin` for the parcel lift and integration.
    Both vertical orderings are supported. Derivatives interpolate adjacent
    cloud-base lifts when ``cloud_base_interpolation`` is enabled, and use a
    soft first-buoyant-layer window of width ``cape_buoyancy_width`` [m/s²].
    A zero width and disabled interpolation select reference derivatives.
    This diagnostic is not the running scheme's in-plume CAPE closure.
    """
    from jcm.physics.surrogate_gradient import with_surrogate_gradient

    surface_first = pressure[0] >= pressure[-1]
    toa = lambda a: jnp.where(surface_first, a[::-1], a)
    base = jnp.where(surface_first, temperature.size - 1 - cloud_base, cloud_base)
    args = (toa(temperature), toa(humidity), toa(pressure),
            toa(layer_thickness), base, config)

    if config.cloud_base_interpolation or config.cape_buoyancy_width > 0:
        return with_surrogate_gradient(_calculate_cape_cin, _cape_cin_surrogate)(*args)
    return _calculate_cape_cin(*args)


def shallow_reclosure_flux(zmfub, zqumqe, zdqmin, zdqpbl, mfu_cfl_max, config):
    """ECHAM shallow re-closure cloud-base mass flux, with jcm's CFL cap.

    Recomputes the ktype=2 cloud-base flux from the PBL moisture budget
    (``zdqpbl/(g·max(zqumqe,zdqmin))``, ``zqumqe`` including the downdraft
    moisture) and accepts it only when it moves less than 20% from the
    first-guess ``zmfub`` — ECHAM ``mo_cumastr.f90:921-937``.

    ECHAM's shallow branch does NOT re-apply ``MIN(zmfub1, zmfmax)`` after the
    20% guard (unlike the deep branch at ``:904``), so a first guess just below
    the CFL limit can be raised to as much as ``1.2·zmfmax``. jcm treats
    ``mfu_cfl_max`` — the air mass of the cloud-base source layer per timestep —
    as a HARD stability invariant (the documented T63L47 hot-cell-runaway
    guard, applied to ``mass_flux_base`` and the deep ``zmfub1`` alike), so the
    accepted value is clipped here to the same final limits (the CFL cap and
    ``cmfcmax``). This is a small, deliberate deviation from ECHAM's 20%
    overshoot tolerance, keeping the CFL invariant consistent across the deep
    and shallow paths (Codex review on #874).
    """
    zmfub1 = jnp.where(
        (zdqpbl > 0.0) & (zqumqe > zdqmin) & (zmfub < mfu_cfl_max),
        zdqpbl / (c.grav * jnp.maximum(zqumqe, zdqmin)),
        zmfub,
    )
    # 20% acceptance window around the first guess.
    zmfub1 = jnp.where(jnp.abs(zmfub1 - zmfub) < 0.2 * zmfub, zmfub1, zmfub)
    # Re-apply jcm's cloud-base mass-flux limits (CFL cap and cmfcmax).
    return jnp.minimum(zmfub1, jnp.minimum(mfu_cfl_max, config.cmfcmax))


def _tiedtke_convection_toa_first(
    temperature: jnp.ndarray,
    humidity: jnp.ndarray,
    pressure: jnp.ndarray,
    layer_thickness: jnp.ndarray,
    rho: jnp.ndarray,
    u_wind: jnp.ndarray,
    v_wind: jnp.ndarray,
    qc: jnp.ndarray,
    qi: jnp.ndarray,
    dt: float,
    config: ConvectionParameters = None,
    land_fraction: jnp.ndarray | None = None,
    moisture_supply: jnp.ndarray | None = None,
    moisture_tend_profile: jnp.ndarray | None = None,
    thvsig: jnp.ndarray | None = None,
    omega: jnp.ndarray | None = None,
    qte_dynamics: jnp.ndarray | None = None,
    layer_mass: jnp.ndarray | None = None,
    humidity_m1: jnp.ndarray | None = None,
    use_updraft_cover: bool = False,
    pressure_half: jnp.ndarray | None = None,
    _cloud_base=None,
    _deep_weight=None,
    _interpolate_lfs=False,
) -> Tuple[ConvectionTendencies, ConvectionState]:
    """Run Tiedtke-Nordeng convection scheme with fixed qc/qi transport

    Args:
        temperature: Environmental temperature (K) [nlev]
        humidity: Environmental specific humidity (kg/kg) [nlev]
        pressure: Environmental pressure (Pa) [nlev]
        layer_thickness: Layer thickness (m) [nlev]
        rho: Air density (kg/m³) [nlev]
        u_wind: Zonal wind (m/s) [nlev]
        v_wind: Meridional wind (m/s) [nlev]
        qc: Cloud water mixing ratio (kg/kg) [nlev]
        qi: Cloud ice mixing ratio (kg/kg) [nlev]
        dt: Time step (s)
        config: Convection configuration
        land_fraction: Fraction of column underlying land (0=ocean, 1=land).
            At 0.5 or more the column takes ECHAM's land ``zdnoprc``
            precipitation-onset depth (``config.cu_dnoprc_land``), else the
            sea one (``config.cu_dnoprc_ocean``). Defaults to 0 (ocean).
        moisture_supply: Surface evaporation [kg/m²/s], upward positive —
            ECHAM's ``−pqhfla``. It sets the deep/shallow test's
            ``zhelp = 1.1·E``. Where no ``moisture_tend_profile`` is given it
            is also the physics part of ``pqte``, delivered to the lowest
            layer. Defaults to 0.
        moisture_tend_profile: The same-step vertical-diffusion moisture
            tendency [kg/kg/s] [nlev], which contains the surface
            evaporation vdiff delivered: the physics part of ECHAM's
            ``pqte``. ``None`` puts ``moisture_supply`` in the lowest layer.
        thvsig: σ(θ_v) [K] from vdiff (ECHAM ``pthvsig``), setting the
            cloud-base ``zlift``. ``None`` falls back to ``config.cu_thvsig``.
        omega: Pressure vertical velocity [Pa/s] [nlev], negative upward
            (ECHAM ``pverv``). Drives the ``cubasmc`` mid-level trigger.
            ``None`` means no resolved ascent is known, so that trigger
            stays off and only the surface-parcel ``cubase`` path can fire.
        qte_dynamics: The DYNAMICS moisture tendency of the just-completed
            dycore step [kg/kg/s] [nlev] — advection plus hyperdiffusion,
            reconstructed one step lagged by the wrapper (see there).
            Together with ``moisture_tend_profile`` (the same-step vdiff
            part) it forms ECHAM's ``pqte``, whose column integral ``zdqcv``
            drives the deep/shallow split and whose sub-cloud integral
            ``zdqpbl`` gates the column and sets its first-guess cloud-base
            flux. ``None`` (no host information) means no large-scale
            convergence is known.
        humidity_m1: STEP-START specific humidity [kg/kg] [nlev] (ECHAM
            ``pqm1``), from which the scheme's moist heat capacity
            ``cp = cpd·(1 + vtmpc2·max(q, 0))`` is built — ECHAM's ``zcpq``
            (mo_cumastr.f90:229), which uses ``pqm1`` rather than the
            provisional ``pqen`` the plume sees. ``None`` (standalone column
            callers with no separate step-start state) uses ``humidity``.
        layer_mass: Per-layer air mass ``Δp/g`` [kg/m²]; rebuilds the
            interfaces when ``pressure_half`` is not given.
        pressure_half: Interface pressures [Pa] (nlev+1), top-first — the
            host's ``pressure_half``. The whole scheme works on these half
            levels (ECHAM ``paphp1``); standalone callers without them get
            interfaces reconstructed from ``layer_mass``, or from the
            full-level pressures (midpoints) when that is absent too.

    Returns:
        Tuple of (tendencies, final_state) with fixed qc/qi transport. The
        state's profiles are half-level (entry ``k`` = top interface of
        layer ``k``) and ``kbase``/``ktop`` are interface indices.

    """
    # Built at call time, not as a default argument: a jax array in a
    # ``def`` default is created at import and initialises the JAX backend
    # on ``import`` (#859).
    if land_fraction is None:
        land_fraction = jnp.array(0.0)
    if moisture_supply is None:
        moisture_supply = jnp.array(0.0)
    if config is None:
        config = ConvectionParameters.default()

    nlev = len(temperature)

    # ECHAM's moist heat capacity ``zcpq = cpd·(1 + vtmpc2·MAX(pqm1, 0))``
    # (mo_cumastr.f90:229): every static-energy and latent-heat conversion
    # in the scheme divides by it — the cloud-base and mid-level parcel
    # lifts (``pcpcu``, cubase/cubasmc), the plume and downdraft DSE mixing
    # (cuasc/cuddraf), the Nordeng ``zheat`` (``zcpcui``), and the cudtdq
    # ledger (``pmfus``/``pmfds`` built with ``pcpcu``, divided by
    # ``pcpen``). ECHAM carries it at full levels (``pcpen``) and averages it
    # to the half levels (``pcpcu``) in cuini, below.
    cp_moist = moist_isobaric_heat_capacity(
        humidity if humidity_m1 is None else humidity_m1
    )

    # ECHAM ``cuini``: the half-level environment every part of the scheme
    # works against (see ``half_levels``). The virtual temperature of its
    # hydrostatic geopotential carries the cloud condensate (``zxp1``).
    from .updraft import column_environment
    env = column_environment(
        temperature, humidity, pressure, cp_moist, pressure_half,
        layer_mass=layer_mass, condensate=qc + qi,
    )
    layer_air_mass = env.dp / c.grav

    # Initialize state
    state = initialize_convection(
        temperature, humidity, pressure, 
        u_wind, v_wind, config
    )
    
    # --- The two ECHAM plume triggers ------------------------------------
    # 1. ``cubase``: lift a surface parcel (mo_cuinitialize.f90:276).
    # 2. ``cubasmc``: seed from the environment at a nearly-saturated,
    #    rising mid-tropospheric level (mo_cuascent.f90:593).
    # ECHAM runs the second only where the first produced nothing
    # (``klab(kk+1) == 0`` everywhere in a column with no surface plume), so
    # the surface path always wins when both would fire.
    # Both return interface indices ``kcbot`` (the layer whose TOP interface
    # is the cloud base; for cubasmc, the seeding layer).
    cloud_base_sfc, has_cloud_base_sfc = find_cloud_base(
        temperature, humidity, pressure, config, thvsig, layer_thickness,
        cp_moist=cp_moist, env=env,
    )
    if _cloud_base is not None:
        cloud_base_sfc = _cloud_base
    if omega is None:
        omega = jnp.zeros_like(temperature)
    midlev_base, has_midlev_base = find_midlevel_cloud_base(
        temperature, humidity, pressure, omega, layer_thickness, config,
        thvsig, cp_moist=cp_moist, env=env,
    )
    from .updraft import cubase_parcel
    from .switches import chain, relative_threshold_switch, threshold_switch
    dtype = temperature.dtype

    # --- The pre-convection moisture tendency ``pqte`` --------------------
    # ECHAM passes cumastr the moisture tendency of everything that ran
    # before it (``pqte``: transport plus the parameterised processes). jcm's
    # host supplies its two parts: the same-step vertical diffusion,
    # including the surface evaporation it delivered
    # (``moisture_tend_profile``), and the dynamics, one step lagged
    # (``qte_dynamics``). A standalone caller that gives the surface flux
    # alone gets it deposited in the lowest layer, which is where vertical
    # diffusion's surface boundary row delivers it.
    surface_evap = jnp.maximum(moisture_supply, 0.0)
    if moisture_tend_profile is None:
        pqte = jnp.concatenate([
            jnp.zeros_like(temperature[:-1]),
            jnp.reshape(surface_evap / layer_air_mass[-1], (1,)),
        ])
    else:
        pqte = moisture_tend_profile
    if qte_dynamics is not None:
        pqte = pqte + qte_dynamics

    # --- cumastr's moisture budget and type (mo_cumastr.f90:529-579) ------
    # All three are per unit of ``g`` here: jcm integrates over the layer
    # air mass ``Δp/g`` where ECHAM integrates over ``Δp``.
    #   zdqcv  = Σ pqte·Δp                     the whole column,
    #   zdqpbl = Σ_{jk ≥ kcbot} pqte·Δp        the layers at and below the
    #                                          cloud-base interface,
    #   zhelp  = MAX(0, −1.1·pqhfla·g)         1.1 times the surface
    #                                          evaporation.
    # The surface evaporation enters the supply only through ``pqte``, as the
    # moisture vertical diffusion delivered to the sub-cloud layers, and the
    # type test only through ``zhelp``.
    levels_all = jnp.arange(nlev)
    zdqcv = jnp.sum(pqte * layer_air_mass)
    zdqpbl = jnp.sum(jnp.where(levels_all >= cloud_base_sfc,
                               pqte * layer_air_mass, 0.0))
    zhelp = 1.1 * surface_evap

    # ``ldcum`` of a cubase column is cumastr's ``zlo1`` gate on the
    # moisture budget of the cloud-base parcel (lines 560-567, 579): the
    # sub-cloud layer must be gaining moisture, ``zdqpbl > 0``, and the parcel
    # must carry more water than the environment at cloud base,
    # ``zqumqe = pqu + plu − pqenh > zdqmin = MAX(0.01·pqenh, 1e-10)``.
    # Both comparisons are ECHAM's in the value; their derivatives are
    # logistic surrogates (``switches``), so the cloud-base flux of a column
    # near either threshold responds to the quantity that decides it.
    tu_cb, qu_cb, lu_cb = cubase_parcel(env, cloud_base_sfc)
    qenh_cb_sfc = take_level_axis0(env.qenh, cloud_base_sfc)
    zqumqe = qu_cb + lu_cb - qenh_cb_sfc
    zdqmin = jnp.maximum(0.01 * qenh_cb_sfc, 1.0e-10)
    zlo1 = chain(
        threshold_switch(zdqpbl, config.sub_cloud_supply_width),
        relative_threshold_switch(zqumqe, zdqmin,
                                  config.cloud_base_excess_width))
    cubase_on = has_cloud_base_sfc & (zlo1 > 0.5)

    # A column that is not convective after cubase and the ``zlo1`` gate is
    # the one where cuasc's ``cubasmc`` may seed a mid-level plume
    # (``.NOT.ldcum``, mo_cuascent.f90:636). A cubase column that fails the
    # gate and has no mid-level alternative still runs the plume the gate
    # rejects, at ECHAM's first-guess flux for it (0.01 kg/m²/s), and the
    # whole result is weighted by the gate (``zlo1`` = 0 in the value): the
    # output is ECHAM's exactly, and its derivative is the gate's surrogate
    # slope times that plume's ledger.
    use_midlev = (~cubase_on) & has_midlev_base
    cloud_base = jnp.where(use_midlev, midlev_base, cloud_base_sfc)
    has_cloud_base = has_cloud_base_sfc | use_midlev

    # Convection type: 0 = none, 1 = deep, 2 = shallow, 3 = mid-level.
    #
    # ``ktype`` follows ECHAM's *trigger*, not a diagnosis of the column:
    #
    #   * ``cubasmc`` sets ``ktype = 3`` outright (mo_cuascent.f90:655) —
    #     mid-level means "this plume was started with no surface
    #     connection", nothing else (#697).
    #   * ``cubase`` plumes are 1 or 2 by the moisture-convergence test,
    #     ``ktype = FSEL(zhelp − zdqcv, 2, 1)`` (mo_cumastr.f90:571-574):
    #     deep exactly where ``zdqcv > zhelp``, i.e. where the column
    #     converges moisture beyond 1.1 times what the surface evaporates;
    #     a column fed only by its own surface flux is shallow. A deep plume
    #     is then demoted to shallow if its realized cloud is thinner than
    #     200 hPa (line 752; see ``apply_full_convection``).
    #
    # A type surrogate must include its closure and flux ledger, not just
    # entrainment. The outer wrapper blends complete columns when enabled.
    w_deep = (zdqcv > zhelp).astype(dtype)
    if _deep_weight is not None:
        w_deep = jnp.asarray(_deep_weight, dtype)
    w_mid = use_midlev.astype(dtype)
    type_weights = jnp.stack([
        (1.0 - w_mid) * w_deep,                   # deep
        (1.0 - w_mid) * (1.0 - w_deep),           # shallow
        w_mid,                                    # mid
    ])
    conv_type = jnp.where(
        has_cloud_base,
        jnp.argmax(type_weights) + 1,
        0,
    ).astype(jnp.int32)

    # Initialize tendencies to zero. Dtype follows the inputs so the scheme is
    # float-structure agnostic (float32 or float64) and both ``lax.cond``
    # branches agree on output types.
    dtedt = jnp.zeros_like(temperature)
    dqdt = jnp.zeros_like(humidity)
    dudt = jnp.zeros_like(u_wind)
    dvdt = jnp.zeros_like(v_wind)
    qc_conv = jnp.zeros_like(temperature)
    qi_conv = jnp.zeros_like(temperature)
    precip_conv = jnp.zeros((), dtype=temperature.dtype)
    
    # Import modules here to avoid circular imports
    from .updraft import (
        calculate_updraft, cloud_base_mse, cubase_parcel, estimate_cloud_top,
        max_ascent_level, mse_minimum_level, no_cubase_cloud_top_bound,
        saturated_mse_hat,
    )
    from .downdraft import calculate_downdraft
    from .flux_tendencies import ECHAM_MFUB_FALLBACK, calculate_tendencies
    
    # Apply full convection scheme if active (with tracer transport)
    def apply_full_convection():
        levels = jnp.arange(nlev)
        # cuini's level of maximum resolved ascent ``klwmin``, which gates
        # cuentr's turbulent entrainment (mo_cuinitialize.f90:183-196).
        klwmin = max_ascent_level(omega)
        # cuasc's cloud-top bound for a column without a surface plume: the
        # interface just above 400 hPa (mo_cuascent.f90:191).
        kctop0_no_cubase = no_cubase_cloud_top_bound(env.paph)

        # --- Cloud-base mass flux: cumastr's first guess (lines 560-569) --
        # ECHAM anchors the cloud-base mass flux to the moisture budget of
        # the sub-cloud layer, not to CAPE:
        #
        #     zmfub = zdqpbl/(g·MAX(zqumqe, zdqmin))   where zlo1 holds,
        #             0.01 kg/m²/s                       elsewhere,
        #
        # the moisture the sub-cloud layer gains per step exported by the
        # cloud-base parcel's water excess ``zqumqe = pqu + plu − pqenh``.
        # The 0.01 is the flux of the plume ``zlo1`` rejects, whose result
        # carries the gate's zero in the value (see ``zlo1`` above). The
        # deep amplitude is then the Nordeng rescale below and the shallow
        # one the moisture re-closure after the downdraft.
        tu_cb, qu_cb, lu_cb = cubase_parcel(env, cloud_base)
        mass_flux_moisture = jnp.clip(
            zdqpbl / jnp.maximum(zqumqe, zdqmin),
            config.cmfcmin, config.cmfcmax,
        )
        mass_flux_fallback = jnp.clip(
            jnp.asarray(ECHAM_MFUB_FALLBACK, dtype),
            config.cmfcmin, config.cmfcmax)
        mass_flux_base = jnp.where(
            zlo1 > 0.5, mass_flux_moisture, mass_flux_fallback)

        # A ``cubasmc`` plume takes neither closure: its cloud-base flux is
        # the resolved ascent that triggered it (mo_cuascent.f90:643).
        # Neither the surface moisture budget nor surface-parcel CAPE has
        # any bearing on a plume with no surface connection.
        mass_flux_base = jnp.where(
            use_midlev,
            midlevel_mass_flux(take_level_axis0(omega, cloud_base), config),
            mass_flux_base,
        )

        # ECHAM mass-flux CFL cap (``mo_cumastr.f90:566-567``):
        #
        #     zmfmax = (paphp1(ikb) − paphp1(ikb−1))·zcons2
        #     zmfub  = MIN(zmfub, zmfmax)
        #
        # The flux through the cloud-base interface cannot exceed the air
        # mass of the layer directly above it per step, ``Δp/(g·dt)``.
        # Without this cap the closure can return arbitrarily large mass
        # fluxes when CAPE is high relative to the convective timescale,
        # producing run-away latent heating in a single step.
        # Direct indexing here, in the demotion depth and in the shallow
        # re-closure below, not ``take_level_axis0``. The masked reduction is
        # exact by itself, but with it two compiled variants of the scheme
        # (a surrogate width opted into or not) gave forward values one
        # float64 ulp apart on XLA:CPU, where they must be equal
        # (``surrogate_gradients_test.py::
        # test_default_type_gradient_matches_lagged_humidity_response``).
        mfu_cfl_max = layer_air_mass[jnp.maximum(cloud_base - 1, 0)] / dt
        mass_flux_base = jnp.minimum(mass_flux_base, mfu_cfl_max)
        
        # --- First-pass cloud top and organized-detrainment onset -----------
        # cumastr (mo_cumastr.f90:591-715): the cloud-base parcel's moist
        # static energy ``zhcbase`` against the environment's reduced
        # saturation value ``zhhatt`` gives the first ascent's cloud-top bound
        # ``ictop0``, and the moist-static-energy-lapse search gives the level
        # ``khmin`` above which deep plumes detrain in an organized way.
        hhatt = saturated_mse_hat(env)
        hcbase = cloud_base_mse(env, cloud_base, tu_cb, qu_cb)
        ictop0 = estimate_cloud_top(hhatt, hcbase, cloud_base)
        khmin = mse_minimum_level(
            env, temperature, humidity, cp_moist, cloud_base, ictop0)
        kctop0_first = jnp.where(use_midlev, kctop0_no_cubase, ictop0)

        def ascent(kcbot, kctop0, ktype_, mfub, weights):
            return calculate_updraft(
                temperature, humidity, pressure, layer_thickness, rho,
                kcbot, kctop0, ktype_, mfub, config,
                land_fraction=land_fraction,
                type_weights=weights,
                # ECHAM's zlift, for the one ascent test that uses it: the
                # first step above a ``cubasmc`` (klab == 1) cloud base.
                lift=cloud_base_lift(config, thvsig),
                # Environmental winds for the prognostic plume wind (cududv).
                u_wind=u_wind, v_wind=v_wind,
                cp_moist=cp_moist,
                env=env, dt=dt,
                moisture_tendency=pqte, klwmin=klwmin, khmin=khmin,
            )

        # First ascent (cuasc), at the first-guess cloud-base flux.
        updraft_state = ascent(
            cloud_base, kctop0_first, conv_type, mass_flux_base, type_weights)
        # ``kctop`` and ``ldcum``: a plume that passed no ascent test above
        # ``klevm1`` is not convection (mo_cuascent.f90:541).
        actual_ktop = updraft_state.kctop
        ldcum_first = actual_ktop != nlev - 2

        # --- ECHAM depth demotion (mo_cumastr.f90:750-753) ---------------
        # A "deep" plume whose realized cloud turns out thinner than
        # 200 hPa is re-labelled shallow:
        #
        #     zpbmpt = paphp1(kcbot) - paphp1(kctop)
        #     IF (ldcum .AND. ktype==1 .AND. zpbmpt < 2.e4) ktype = 2
        #
        # The demotion precedes the closure, and the final ascent below runs
        # with the demoted type's entrainment (ECHAM sets ``zentr = entrscv``
        # before its second cuasc).
        zpbmpt = env.paph[cloud_base] - env.paph[actual_ktop]
        conv_type_final = jnp.where(
            ldcum_first & (conv_type == 1) & (zpbmpt < 2.0e4),
            jnp.asarray(2, conv_type.dtype), conv_type,
        )

        # Column precipitation generated by the ascent (ECHAM ``zrfl`` =
        # Σ zdmfup), the rain the downdraft can evaporate into.
        precip_rate = jnp.where(
            ldcum_first, jnp.sum(updraft_state.pdmfup), 0.0)

        def finish(updraft_state, actual_ktop, lfs_override=None):
            # Downdraft (cudlfs + cuddraf, on half levels), searched inside the
            # realized cloud of a convective column.
            downdraft_state = calculate_downdraft(
                temperature, humidity, pressure, layer_thickness, rho,
                updraft_state, precip_rate, cloud_base, actual_ktop, config,
                u_wind=u_wind, v_wind=v_wind, cp_moist=cp_moist, env=env,
                mass_flux_base=mass_flux_base, _lfs=lfs_override,
            )

            # --- Nordeng CAPE closure (deep convection; mo_cumastr.f90:812-906)
            # Rescale the trial cloud-base flux so the REALIZED flux profile
            # would consume the plume CAPE in cmftau seconds:
            #     zmfub1 = zcape·zmfub / (zheat·cmftau)
            # Both integrals run over the cloud interfaces ``kctop < jk ≤ kcbot``
            # (lines 824-852). At interface ``jk`` the layer above it contributes
            # its thickness ``zdz = Δp(jk−1)·zroi/g`` with ``zroi`` the inverse
            # density of the half-level environment:
            #   zheat += [(pten(jk−1) − pten(jk) + g·zdz/pcpcu(jk))/ptenh(jk)
            #             + vtmpc1·(pqen(jk−1) − pqen(jk))]·g·(pmfu + pmfd)(jk)·zroi
            #   zcape += [g·(ptu − ptenh)/ptenh + g·vtmpc1·(pqu − pqenh)
            #             − g·plu](jk)·zdz
            # — the CAPE-consumption rate per unit net convective mass flux and
            # the plume CAPE with virtual-T and condensate loading. Both come
            # from this first ascent; the final amplitude is applied below.
            in_cloud = (levels > actual_ktop) & (levels <= cloud_base)
            dp_up = jnp.concatenate([env.dp[:1], env.dp[:-1]])
            temp_up = jnp.concatenate([temperature[:1], temperature[:-1]])
            hum_up = jnp.concatenate([humidity[:1], humidity[:-1]])
            zroi = (c.rd * env.tenh * (1.0 + c.vtmpc1 * env.qenh)
                    / jnp.maximum(env.paph[:-1], 1.0))
            zdz = dp_up * zroi / c.grav
            net_mf = updraft_state.mfu + downdraft_state.mfd
            zheat = jnp.sum(
                jnp.where(
                    in_cloud,
                    ((temp_up - temperature
                      + c.grav * zdz / env.cpcu) / env.tenh
                     + c.vtmpc1 * (hum_up - humidity))
                    * (c.grav * net_mf) * zroi,
                    0.0,
                )
            )
            zcape_plume = jnp.sum(
                jnp.where(
                    in_cloud,
                    (c.grav * (updraft_state.tu - env.tenh) / env.tenh
                     + c.grav * c.vtmpc1 * (updraft_state.qu - env.qenh)
                     - c.grav * updraft_state.lu) * zdz,
                    0.0,
                )
            )
            zmfub = jnp.maximum(mass_flux_base, config.cmfcmin)
            zmfub1 = zcape_plume * zmfub / (jnp.maximum(zheat, 1e-10) * config.tau)
            # Bounds (mo_cumastr.f90:902-904): at least ``0.001`` kg/m²/s — also
            # where the plume CAPE is not positive — and at most the CFL cap
            # above.
            zmfub1 = jnp.minimum(
                jnp.maximum(zmfub1, config.cu_mfub1_min), mfu_cfl_max)
            # ECHAM rescales EVERY deep column (mo_cumastr.f90:812-906): the
            # moisture-budget flux is only the FIRST GUESS; Nordeng's
            # zmfub1 = zcape·zmfub/(zheat·cmftau) sets the final amplitude.
            # ECHAM SHALLOW re-closure (mo_cumastr.f90:909-936): after the
            # downdrafts, a ktype==2 column recomputes its cloud-base flux from
            # the PBL moisture budget INCLUDING the downdraft moisture at cloud
            # base (zqumqe = qu + lu − zeps·qd − (1−zeps)·qenh at the cloud-base
            # interface, with zeps = cmfdeps where a downdraft reaches it) and
            # applies it only when it moves less than 20% from the first guess.
            ikb = cloud_base
            # ECHAM keys zeps on ``pmfd(ikb) < 0 .AND. loddraf``
            # (mo_cumastr.f90:924). ``loddraf`` is "a downdraft was initiated"
            # (an LFS was found); a negative downdraft mass flux AT the cloud-base
            # interface already implies it, so that is tested directly.
            zeps = jnp.where(
                downdraft_state.mfd[ikb] < 0.0, config.cmfdeps, 0.0,
            )
            zqumqe_sh = (
                updraft_state.qu[ikb] + updraft_state.lu[ikb]
                - zeps * downdraft_state.qd[ikb]
                - (1.0 - zeps) * env.qenh[ikb]
            )
            zdqmin_sh = jnp.maximum(0.01 * env.qenh[ikb], 1.0e-10)
            # The re-closed flux is accepted within a 20% window of the first
            # guess and then clipped to jcm's CFL cap / cmfcmax (see
            # ``shallow_reclosure_flux`` — ECHAM's shallow branch omits that final
            # clip, so a near-cap first guess could otherwise be raised past the
            # hard CFL limit the rest of the scheme enforces).
            zmfub1_sh = shallow_reclosure_flux(
                zmfub, zqumqe_sh, zdqmin_sh, zdqpbl * c.grav, mfu_cfl_max, config,
            )
            rescale_shallow = zmfub1_sh / zmfub

            rescale = jnp.where(
                conv_type_final == 1,
                zmfub1 / zmfub,
                jnp.where(conv_type_final == 2, rescale_shallow, 1.0),
            )

            # The final ascent (mo_cumastr.f90:974-1007): ECHAM re-runs cuasc with
            # the closed cloud-base flux ``zmfub1`` and the (possibly demoted)
            # final type, rather than scaling the first ascent. The ascent is not
            # linear in its base flux — the ``zmfmax`` limiter caps the flux
            # leaving each interface at the air mass of the layer above per step
            # — so only a re-run keeps that cap at the final amplitude. A deep
            # plume demoted to shallow re-ascends with the shallow entrainment,
            # and the first ascent's realized top becomes the cloud-top bound
            # (``ictop0 = kctop``, line 753).
            demoted = (conv_type == 1) & (conv_type_final == 2)
            type_weights_final = jnp.where(
                demoted,
                jnp.stack([jnp.zeros_like(type_weights[0]),
                           type_weights[0] + type_weights[1],
                           type_weights[2]]),
                type_weights,
            )
            # A surface plume that took no hold in the first ascent leaves the
            # column non-convective there, and the second ascent's ``cubasmc`` may
            # then seed a mid-level plume in it (cuasc resets ``klab`` for a
            # non-convective column, line 190): omega-driven, bounded at 400 hPa,
            # with no downdraft and no rescale.
            switch_mid = cubase_on & ~ldcum_first & has_midlev_base
            base_final = jnp.where(switch_mid, midlev_base, cloud_base)
            type_final = jnp.where(
                switch_mid, jnp.asarray(3, conv_type_final.dtype), conv_type_final)
            weights_final = jnp.where(
                switch_mid,
                jnp.stack([jnp.zeros_like(type_weights[0]),
                           jnp.zeros_like(type_weights[0]),
                           jnp.ones_like(type_weights[0])]),
                type_weights_final,
            )
            mfub_mid = jnp.minimum(
                midlevel_mass_flux(take_level_axis0(omega, midlev_base), config),
                take_level_axis0(
                    layer_air_mass, jnp.maximum(midlev_base - 1, 0)) / dt,
            )
            mfub_final = jnp.where(
                switch_mid, mfub_mid, mass_flux_base * rescale)
            kctop0_final = jnp.where(ldcum_first, actual_ktop, kctop0_no_cubase)
            first_ldcum_weight = updraft_state.ldcum_weight
            updraft_state = ascent(
                base_final, kctop0_final, type_final, mfub_final, weights_final)
            actual_ktop = updraft_state.kctop
            # ``ldcum`` at the ledger is a chain of decisions. A cubase column
            # must pass the cloud-base moisture budget (``zlo1``); then its first
            # ascent must pass an interface (mo_cuascent.f90:541) — a column the
            # first ascent leaves non-convective runs no surface plume in the
            # second, as cuasc resets ``pmfub`` and ``klab`` there (lines
            # 190, 216-217); then so must the final ascent. The mid-level
            # plume the second ascent seeds afresh is decided by that ascent
            # alone. As a weight the chain is 1.0 or 0.0, and where it fails its
            # derivative is that of the first link that failed (``switches.chain``).
            ldcum_weight = jnp.where(
                switch_mid,
                updraft_state.ldcum_weight,
                jnp.where(use_midlev,
                          chain(first_ldcum_weight, updraft_state.ldcum_weight),
                          chain(zlo1, first_ldcum_weight,
                                updraft_state.ldcum_weight)))
            ldcum = ldcum_weight > 0.5

            def _weighted(x):
                """``x`` weighted by ``ldcum``: ECHAM's value, the chain's slope.

                Where the column is not convective the ledger belongs to a plume
                ECHAM does not run; it contributes only through the weight's
                derivative, and a non-finite value there must not reach the
                output, whose value is zero.
                """
                safe = jnp.where(ldcum | jnp.isfinite(x), x, 0.0)
                return safe * ldcum_weight
            # The downdraft is not re-run: ECHAM scales its fluxes and rain uptake
            # by the same factor (mo_cumastr.f90:944-972). It exists only under a
            # plume that took hold in the first ascent (cudlfs requires
            # ``ldcum``), so a column that turned to a mid-level plume has none,
            # and ``cuflx`` cancels it where its level of free sinking, found in
            # the first ascent's cloud, lies above the final plume's top
            # (``IF (kdtop < kctop) lddraf = .FALSE.``, mo_cufluxdts.f90:189).
            # jcm removes the whole cancelled downdraft, a deliberate deviation.
            # ECHAM zeroes it only from ``kctop − 1`` down and keeps the levels
            # above as cuddraf left them: ABSOLUTE heat and moisture fluxes
            # (``pmfds = pmfd·(pcpcu·ptd + pgeoh)``, mo_cudescent.f90:164, 312),
            # converted to deviations only where the downdraft is kept
            # (mo_cufluxdts.f90:199-212), and cudtdq applies them from ``ktopm2``
            # down. An absolute static-energy flux of ~1e3 W/m² ending at
            # ``kctop − 1`` is a heating dipole estimated at order 10 K/hr, so
            # jcm does not reproduce it. The two agree wherever the LFS is at
            # most one interface above the top; it is two or more in 4 of 1.1
            # million column-steps over half a day of t63-echam-1m. ECHAM zeroes
            # the tracer fluxes of those levels too (mo_cufluxdts.f90:215-227).
            dd_active = ldcum_first & (downdraft_state.lfs >= actual_ktop)
            dd_scale = jnp.where(dd_active, rescale, 0.0)
            downdraft_state = downdraft_state._replace(
                mfd=downdraft_state.mfd * dd_scale,
                pdmfdp=downdraft_state.pdmfdp * dd_scale,
                dmfen=downdraft_state.dmfen * dd_scale,
            )

            # cuflx + cudtdq + cududv: the finite-volume ledger on the true
            # layer mass.
            tendencies = calculate_tendencies(
                temperature, humidity, u_wind, v_wind, pressure, rho, layer_thickness,
                updraft_state, downdraft_state,
                base_final, actual_ktop, dt, config,
                ktype=type_final, use_updraft_cover=use_updraft_cover,
                cp_moist=cp_moist, env=env,
            )
            # cuflx/cudtdq act only on convective columns (``ldcum``). The
            # ledger is weighted by ``ldcum_weight`` rather than masked: its value
            # is exactly zero where ECHAM's column is not convective, and its
            # derivative there is that of the switch that turned it off applied
            # to the ledger of the plume the scheme ran for the column.
            tendencies = jax.tree.map(_weighted, tendencies)

            # NOTE: ECHAM applies NO grid-mean saturation adjustment after
            # cudtdq (mo_cumastr.f90 — after the tendencies only cududv and the
            # tracer mass fixer run; environment supersaturation is the
            # stratiform cloud scheme's job, fed by the detrained condensate),
            # so the ledger's tendencies flow through unmodified.

            # Update state. The prognostic plume winds computed for the cududv
            # momentum transport (``uu``/``vu`` from cuasc, ``ud``/``vd`` from
            # cuddraf) are carried out on the state so a standalone caller
            # consuming it sees the actual in-plume winds rather than the
            # environment. They are intensive (m/s), so — unlike the mass fluxes —
            # they are NOT touched by the Nordeng amplitude rescale and carry no
            # cap scaling; the momentum TENDENCY the cap scales is separate.
            new_state = ConvectionState(
                tu=updraft_state.tu, qu=updraft_state.qu, lu=updraft_state.lu,
                uu=updraft_state.uu, vu=updraft_state.vu,
                td=downdraft_state.td, qd=downdraft_state.qd,
                ud=downdraft_state.ud, vd=downdraft_state.vd,
                mfu=updraft_state.mfu, mfd=downdraft_state.mfd,
                # Fractional entrainment (1/m) is rescale-invariant (a rate,
                # not a flux).
                entr=updraft_state.entr,
                ktype=jnp.where(ldcum, type_final, 0).astype(jnp.int32),
                kbase=jnp.asarray(base_final, dtype=jnp.int32),
                ktop=jnp.asarray(actual_ktop, dtype=jnp.int32),
                prate=tendencies.precip_conv,
                entrain_up=updraft_state.dmfen,
                entrain_down=downdraft_state.dmfen,
            )
            # A non-convective column publishes no plume; the published fluxes,
            # which drive the convective tracer transport, carry the same weight
            # as the ledger.
            new_state = new_state._replace(**{
                f: _weighted(getattr(new_state, f))
                for f in ("mfu", "mfd", "entrain_up", "entrain_down")})

            return tendencies, new_state

        if _interpolate_lfs:
            from .downdraft import find_lfs
            candidates, weight = find_lfs(
                temperature, humidity, pressure,
                updraft_state.tu, updraft_state.qu, updraft_state.mfu,
                precip_rate, cloud_base, actual_ktop, config, env=env,
                mass_flux_base=mass_flux_base, _interpolate=True)
            # Closure, final ascent and the rain/heat/water ledgers must see
            # each candidate descent before the complete outputs are blended.
            # As for the cloud-base candidates (``_convection_surrogate``), a
            # scan over a rematerialised finish keeps one candidate's
            # residuals live at a time in reverse mode. This runs only inside
            # that surrogate's batch of one, so the conditionals are already
            # selects.
            columns = lax.map(
                jax.checkpoint(lambda k: finish(updraft_state, actual_ktop, k)),
                candidates)
            return _blend_columns(columns, weight)
        return finish(updraft_state, actual_ktop)

    # No convection case (with fixed qc/qi placeholders)
    def no_convection():
        # Initialize fixed qc/qi tendencies to zero
        dqc_dt = jnp.zeros_like(qc)
        dqi_dt = jnp.zeros_like(qi)
        
        tendencies = ConvectionTendencies(
            dtedt=dtedt, dqdt=dqdt, dudt=dudt, dvdt=dvdt,
            qc_conv=qc_conv, qi_conv=qi_conv,
            precip_formation=jnp.zeros_like(qc),
            precip_conv=precip_conv,
            precip_conv_snow=precip_conv,
            precip_flux=jnp.zeros_like(qc),
            precip_floor_source=precip_conv,
            dqc_dt=dqc_dt, dqi_dt=dqi_dt,
            precip_efficiency=jnp.zeros_like(qc),
            precip_evap_fraction=jnp.zeros_like(qc),
        )
        return tendencies, state
    
    # Apply convection if active. lax.cond requires the two branches'
    # output types to match exactly, and whether an untyped literal is 32-
    # or 64-bit depends on ``jax_enable_x64``, so both branches are pinned
    # to one dtype per kind: float leaves to the input temperature dtype
    # (under x64 a few float64 constants inside the full-convection branch
    # promote dudt/dvdt/dqc_dt/dqi_dt), integer leaves — the ktype/kbase/
    # ktop indices — to int32, the index dtype the updraft scan produces.
    def _pin_leaf(x):
        if jnp.issubdtype(x.dtype, jnp.floating):
            return x.astype(temperature.dtype)
        if jnp.issubdtype(x.dtype, jnp.integer):
            return x.astype(jnp.int32)
        return x

    def _pin(fn):
        def wrapped():
            tend, st = fn()
            return (jax.tree.map(_pin_leaf, tend),
                    jax.tree.map(_pin_leaf, st))
        return wrapped

    tendencies, updated_state = lax.cond(
        conv_type > 0,
        _pin(apply_full_convection),
        _pin(no_convection)
    )

    return tendencies, updated_state


def _blend_columns(columns, weight):
    """Blend whole floating-point ledgers; integer diagnostics have no tangent."""
    return jax.tree.map(
        lambda x: ((1.0 - weight) * x[0] + weight * x[1]
                   if jnp.issubdtype(x.dtype, jnp.floating) else x[0]),
        columns)


def _cloud_base_bracket(env, base, found):
    """Adjacent reachable cloud bases and the lower base's saturation weight."""
    from .half_levels import cubase_seed_static_energy

    dry = (cubase_seed_static_energy(env) - env.geoh) / env.cpcu
    excess = env.qenh[-1] - saturation_mixing_ratio(env.paph[:-1], dry)
    lower = jnp.minimum(base + 1, dry.size - 2)
    bracket = found & (lower > base) & (excess[base] >= 0) & (excess[lower] <= 0)
    gap = jnp.where(bracket, excess[base] - excess[lower], 1.0)
    weight = jnp.where(
        bracket & (gap > 0), excess[base] / jnp.where(gap > 0, gap, 1.0), 0.0)
    return jnp.where(bracket, lower, base), weight


def _convection_surrogate(inputs, config, use_updraft_cover=False):
    """Interpolate complete columns across base-level and plume-type choices.

    The cloud-base weight locates saturation between two half levels by
    linear interpolation of the dry parcel's humidity excess. Each candidate
    runs its own moisture budget, ascent, closure, downdraft and flux ledger.
    A positive ``deep_convergence_width`` similarly blends complete shallow
    and deep columns. ``lfs_interpolation`` blends the closure and ledger
    for neighboring downdraft start levels. Other switches retain their configured derivatives;
    this does not smooth every decision in the scheme.

    ``inputs`` contains the TOA-first arguments of the column kernel, except
    ``config`` and the static ``use_updraft_cover`` option. This function's
    values are for derivative checks only; the public entry point returns
    the reference column's values through ``_with_column_surrogate``.
    """
    from .updraft import column_environment

    t, q, p = (inputs[name] for name in ("temperature", "humidity", "pressure"))
    q_m1 = inputs.get("humidity_m1")
    cp = moist_isobaric_heat_capacity(q if q_m1 is None else q_m1)
    env = column_environment(
        t, q, p, cp, inputs.get("pressure_half"),
        layer_mass=inputs.get("layer_mass"),
        condensate=inputs["qc"] + inputs["qi"])
    base, found = find_cloud_base(
        t, q, p, config, inputs.get("thvsig"), cp_moist=cp, env=env)

    if config.deep_convergence_width > 0:
        evaporation = jnp.maximum(inputs["moisture_supply"], 0.0)
        mass = env.dp / c.grav
        supply = inputs.get("moisture_tend_profile")
        if supply is None:
            supply = jnp.zeros_like(q).at[-1].set(evaporation / mass[-1])
        dynamics = inputs.get("qte_dynamics")
        if dynamics is not None:
            supply = supply + dynamics
        distance = jnp.sum(supply * mass) - 1.1 * evaporation
        deep = jax.nn.sigmoid(distance / config.deep_convergence_width)

    def at_base(k):
        def column(deep_weight=None):
            return _tiedtke_convection_toa_first(
                **inputs, config=config, use_updraft_cover=use_updraft_cover,
                _cloud_base=k, _deep_weight=deep_weight,
                _interpolate_lfs=config.lfs_interpolation)

        if config.deep_convergence_width == 0:
            return column()
        return _blend_columns(jax.vmap(column)(jnp.asarray([0.0, 1.0], t.dtype)), deep)

    def candidate(k):
        # A batch of one lowers the plume's conditionals to selects before
        # the JVP. Left as conditionals, their tangent path carries a
        # ``stop_gradient`` that reverse mode cannot transpose.
        columns = jax.vmap(at_base)(jnp.expand_dims(k, 0))
        return jax.tree.map(lambda x: x[0], columns)

    if not config.cloud_base_interpolation:
        return candidate(base)

    # Only bracket a reachable surface LCL; no extrapolation into a dry or
    # inhibited column, or past the lowest interface cubase tests.
    lower, weight = _cloud_base_bracket(env, base, found)
    # The two candidates are a scan over a rematerialised column, not one
    # batch: reverse mode then keeps only each candidate's inputs and
    # recomputes one candidate column at a time in the backward loop. The
    # downdraft-start candidates inside each column are evaluated the same
    # way. Evaluated as one batch, every candidate's residuals are live
    # together: the compiled two-step ECHAM gradient
    # (``gradient_finiteness_test``) then needs 9.3 GiB of XLA temporaries
    # and peaks at 16.9 GiB, past the memory of a 16 GB CI runner. As scans
    # it needs 2.5 GiB and peaks at 11.7 GiB, about what it needs with
    # neither interpolation. Rematerialising the calls as straight-line code
    # does not help the program XLA:CPU compiles: it keeps every
    # recomputation's buffers (9.3 GiB of temporaries again). The opt-in
    # deep/shallow pair inside each candidate stays one batch of two.
    columns = lax.map(jax.checkpoint(candidate), jnp.stack([base, lower]))
    return _blend_columns(columns, weight)


#: Tendencies ``cudtdq``/``cududv`` divide by the layer air mass ``Δp/g``;
#: the temperature tendency divides by ``cp·Δp/g`` instead (``zrcpm``).
_PER_UNIT_MASS_TENDENCIES = ("dqdt", "dqc_dt", "dqi_dt", "dudt", "dvdt")


def _ledger_divisors(column):
    """Return the ledger's per-layer divisors ``(Δp/g, cp·Δp/g)``.

    ``column`` is TOA-first. These are the divisors
    ``_tiedtke_convection_toa_first`` applies, rebuilt the same way:
    ``column_environment``'s interfaces (the host's ``pressure_half``, else
    rebuilt from ``layer_mass`` or the full levels) and the moist heat
    capacity of the step-start humidity.
    """
    from .half_levels import reconstruct_pressure_half

    q_cp = column.get("humidity_m1")
    cp = moist_isobaric_heat_capacity(
        column["humidity"] if q_cp is None else q_cp)
    paph = column.get("pressure_half")
    if paph is None:
        paph = reconstruct_pressure_half(column["pressure"], column.get("layer_mass"))
    mass = (paph[1:] - paph[:-1]) / c.grav
    return mass, cp * mass


def _with_column_surrogate(exact, surrogate):
    """Give ``exact``'s values the tangents of ``surrogate``'s extensive ledgers.

    :func:`~jcm.physics.surrogate_gradient.with_surrogate_gradient` applied to
    the tendencies as returned would give each per-unit-mass tendency
    ``X = E/m`` (``m = Δp/g``, or ``cp·Δp/g`` for the temperature tendency)
    the surrogate's tangent ``δX_s`` while its value stays the reference
    ``X_r``. A budget formed with the mass, such as the column
    water ``Σ m·(dqdt + dqc_dt + dqi_dt) + precip_conv − precip_floor_source``,
    would then have the tangent ``Σ δm·(X_r − X_s)`` rather than zero wherever
    a tangent moves the layer mass (a surface-pressure perturbation, through
    the host's interfaces), because the interpolated column's values differ
    from the reference column's. So the surrogate defines the tangent of the
    extensive ledger ``E``, and the division by the mass is differentiated
    exactly: ``δX = (δE_s − X_r·δm)/m = δX_s + (X_s − X_r)·δm/m``. Every
    linear budget of the extensive ledgers then closes in the tangent exactly
    as it does in the interpolated column. Dividing by the mass after the
    rule instead would move the values by rounding; this keeps them the
    reference's bit for bit. The other outputs (fluxes and rates per unit
    area, plume and in-plume quantities) carry the surrogate's tangent
    unchanged.
    """

    @jax.custom_jvp
    def f(column, params):
        return exact(column, params)

    @f.defjvp
    def f_jvp(primals, tangents):
        # The value is taken from ``f`` so that a second differentiation
        # meets this rule again, as in ``with_surrogate_gradient``.
        tend, state = f(*primals)
        (smooth, _), (d_tend, d_state) = jax.jvp(surrogate, primals, tangents)
        (mass, heat_mass), (d_mass, d_heat_mass) = jax.jvp(
            _ledger_divisors, (primals[0],), (tangents[0],))

        def corrected(name, divisor, d_divisor):
            return (getattr(d_tend, name)
                    + (getattr(smooth, name) - getattr(tend, name))
                    * d_divisor / divisor)

        d_tend = d_tend._replace(
            dtedt=corrected("dtedt", heat_mass, d_heat_mass),
            **{name: corrected(name, mass, d_mass)
               for name in _PER_UNIT_MASS_TENDENCIES})
        return (tend, state), (d_tend, d_state)

    return f


def tiedtke_nordeng_convection(
    temperature: jnp.ndarray,
    humidity: jnp.ndarray,
    pressure: jnp.ndarray,
    layer_thickness: jnp.ndarray,
    rho: jnp.ndarray,
    u_wind: jnp.ndarray,
    v_wind: jnp.ndarray,
    qc: jnp.ndarray,
    qi: jnp.ndarray,
    dt: float,
    config: ConvectionParameters = None,
    land_fraction: jnp.ndarray | None = None,
    moisture_supply: jnp.ndarray | None = None,
    moisture_tend_profile: jnp.ndarray | None = None,
    thvsig: jnp.ndarray | None = None,
    omega: jnp.ndarray | None = None,
    qte_dynamics: jnp.ndarray | None = None,
    layer_mass: jnp.ndarray | None = None,
    humidity_m1: jnp.ndarray | None = None,
    use_updraft_cover: bool = False,
    pressure_half: jnp.ndarray | None = None,
) -> Tuple[ConvectionTendencies, ConvectionState]:
    """Run the Tiedtke-Nordeng scheme in either vertical ordering.

    Orientation-canonicalizing entry point: the scheme's internals — in
    particular the ``calculate_updraft`` ascent scan (``reverse=True`` with
    the parcel entering from ``k+1``) and the downdraft descent — are
    written for the physics-internal TOA-first layout, while the trigger
    helpers (``find_cloud_base``, ``find_midlevel_cloud_base``) accept
    either ordering. Feeding a SURFACE-first column straight into the core
    therefore produced a plume that could never propagate past its own
    base level (the ascent looked for the parcel on the wrong side — the
    defect Codex flagged on the mid-level path, but it applied equally to
    ``cubase`` plumes). This wrapper flips a surface-first column into
    TOA-first, runs the core, and mirrors every returned profile and level
    index back, so both orderings give the same physics by construction.
    TOA-first input (the ``TiedtkeConvection`` model path) passes through
    unchanged. ``pressure_half`` (nlev+1 interfaces) follows the same
    ordering as ``pressure``. The returned half-level profiles keep their
    meaning under the mirror: entry ``k`` is the value at the interface that
    is the TOP of layer ``k``, and ``kbase``/``ktop`` index those layers.

    See :func:`_tiedtke_convection_toa_first` for the physics
    documentation and argument descriptions.
    """
    # Built at call time, not as a default argument: a jax array in a
    # ``def`` default is created at import and initialises the JAX backend
    # on ``import`` (#859).
    if land_fraction is None:
        land_fraction = jnp.array(0.0)
    if moisture_supply is None:
        moisture_supply = jnp.array(0.0)
    if config is None:
        config = ConvectionParameters.default()
    nlev = temperature.shape[0]
    is_surface_first = pressure[0] >= pressure[-1]

    def to_toa(a):
        return None if a is None else jnp.where(is_surface_first, a[::-1], a)

    inputs = dict(
        temperature=to_toa(temperature), humidity=to_toa(humidity),
        pressure=to_toa(pressure), layer_thickness=to_toa(layer_thickness),
        rho=to_toa(rho), u_wind=to_toa(u_wind), v_wind=to_toa(v_wind),
        qc=to_toa(qc), qi=to_toa(qi), dt=dt,
        land_fraction=land_fraction, moisture_supply=moisture_supply,
        moisture_tend_profile=to_toa(moisture_tend_profile), thvsig=thvsig,
        omega=to_toa(omega), qte_dynamics=to_toa(qte_dynamics),
        layer_mass=to_toa(layer_mass), humidity_m1=to_toa(humidity_m1),
        pressure_half=to_toa(pressure_half))

    def exact(column, params):
        return _tiedtke_convection_toa_first(
            **column, config=params, use_updraft_cover=use_updraft_cover)

    if (config.cloud_base_interpolation or config.deep_convergence_width > 0
            or config.lfs_interpolation):

        def surrogate(column, params):
            return _convection_surrogate(column, params, use_updraft_cover)

        tend, state = _with_column_surrogate(exact, surrogate)(inputs, config)
    else:
        tend, state = exact(inputs, config)

    def back(a):
        if hasattr(a, "ndim") and a.ndim >= 1 and a.shape[0] == nlev:
            return jnp.where(is_surface_first, a[::-1], a)
        return a

    def back_idx(k):
        return jnp.where(is_surface_first, nlev - 1 - k, k)

    tend = ConvectionTendencies(*(back(f) for f in tend))
    state = state._replace(
        **{f: back(getattr(state, f))
           for f in ("tu", "qu", "lu", "uu", "vu", "td", "qd", "ud", "vd",
                     "mfu", "mfd", "entr", "entrain_up", "entrain_down")},
        kbase=back_idx(state.kbase),
        ktop=back_idx(state.ktop),
    )
    return tend, state


# ---------------------------------------------------------------------------
# Composable physics term wrapper
# ---------------------------------------------------------------------------

from typing import ClassVar  # noqa: E402

from flax import nnx  # noqa: E402

from jcm.forcing import ForcingData  # noqa: E402
from jcm.physics.physics_term import PhysicsTerm, TracerSpec  # noqa: E402
from jcm.physics_interface import (  # noqa: E402
    POST_PHYSICS_STATE_KEY, PhysicsState, PhysicsTendency,
)
from jcm.terrain import TerrainData  # noqa: E402
from jcm.physics.diagnostics.moist_air_state import advance_thermo_run  # noqa: E402


class _PlumeSummary(NamedTuple):
    """The slice of :class:`ConvectionState` the term publishes.

    Only these fields leave the per-column ``vmap`` (the rest of the state is
    dead outside the scheme, and returning it would materialise every
    ``(nlev, ncols)`` plume profile). Named fields, rather than a bare
    tuple, so the order at the ``vmap`` site cannot be silently swapped with
    the order a consumer unpacks.
    """

    mfu: jnp.ndarray          # updraft mass flux (nlev,) per column
    mfd: jnp.ndarray          # downdraft mass flux (nlev,)
    entrain_up: jnp.ndarray   # updraft entrainment (nlev,)
    entrain_down: jnp.ndarray  # downdraft entrainment (nlev,)
    kbase: jnp.ndarray        # cloud-base level index
    ktop: jnp.ndarray         # cloud-top level index
    ktype: jnp.ndarray        # convection type (0 none, 1 deep, 2 shallow, 3 mid-level)


def _plume_type_and_depth(state, pressure_half, ncols):
    """Floating-point plume-type indicators and deep-plume interface pressures.

    The integer ``ktype``/``kbase``/``ktop`` are categorical and do not
    survive interval-mean output, so the type is published as 0/1
    indicators (whose time mean is a frequency) and a deep plume's
    ``kctop``/``kcbot`` as their interface pressures times the deep
    indicator. ``pressure_half`` is the term's top-first ``(nlev + 1,
    ncols)`` interface pressure, on the same axis as the indices.
    """
    if state is None:
        zero = jnp.zeros(ncols)
        return dict(deep_frequency=zero, shallow_frequency=zero,
                    midlevel_frequency=zero, deep_top_pressure=zero,
                    deep_base_pressure=zero)
    ktype = state.ktype.reshape(-1)
    dtype = pressure_half.dtype
    deep = (ktype == 1).astype(dtype)

    def interface_pressure(k):
        # A non-convective column's indices are placeholders; clipping keeps
        # the lookup in range, and ``take_level_axis0`` selects along the
        # vertical axis via masked reduction without a dynamic TPU gather.
        k_clipped = jnp.clip(
            k.reshape(-1).astype(jnp.int32), 0, pressure_half.shape[0] - 1,
        )
        return take_level_axis0(pressure_half, k_clipped)

    return dict(
        deep_frequency=deep,
        shallow_frequency=(ktype == 2).astype(dtype),
        midlevel_frequency=(ktype == 3).astype(dtype),
        deep_top_pressure=deep * interface_pressure(state.ktop),
        deep_base_pressure=deep * interface_pressure(state.kbase),
    )


class TiedtkeConvection(PhysicsTerm):
    """Tiedtke-Nordeng mass-flux convection as a composable PhysicsTerm.

    Operates on column-vectorized state ``(nlev, ncols)``. Calls the
    standalone :func:`tiedtke_nordeng_convection` scheme via ``jax.vmap``
    over columns. Holds its own :class:`ConvectionParameters` as
    ``nnx.Param`` so that gradients flow through them.

    Reads the moist-air diagnostics produced by
    :class:`~jcm.physics.diagnostics.moist_air_state.MoistAirColumnState`
    (``pressure_full``, ``layer_thickness``, ``air_density``), the
    current cloud diagnostics from ``diagnostics["clouds"]``, and the
    model timestep from ``diagnostics["_dt_seconds"]``. The environment
    (T, q) comes from the running ``thermo_run`` view (post-vdiff under
    the ECHAM physc term ordering; falls back to the raw state when
    absent). ECHAM's pre-convection moisture tendency ``pqte`` is the
    same-step ``vertical_diffusion.qv_tendency`` profile (which contains the
    surface evaporation vdiff delivered) plus the dynamics tendency of the
    previous step, reconstructed from the ``_prev_step`` carry; the surface
    evaporation from ``diagnostics["surface"]`` sets the deep/shallow test's
    ``zhelp``. Writes the
    :class:`ConvectionData` sub-struct under the public ``"convection"``
    key and advances ``clouds.qc`` / ``clouds.qi`` for downstream
    microphysics in the same split step.
    """

    name: ClassVar[str] = "tiedtke_convection"
    category: ClassVar[str] = "convection"
    requires: ClassVar[tuple[str, ...]] = (
        "pressure_full", "layer_thickness", "air_density", "clouds",
    )
    provides: ClassVar[tuple[str, ...]] = ("convection", "clouds")
    # CF/units metadata for the ``convection.*`` output fields (#740).
    output_attrs: ClassVar[dict[str, dict[str, str]]] = CONVECTION_OUTPUT_ATTRS

    requires_dycore_fields: ClassVar[tuple[str, ...]] = ()
    # The previous step's post-physics humidity: the state the dynamics
    # advanced from, so that the received humidity minus it is the dynamics
    # of the last step alone, ECHAM's dynamics part of ``pqte`` (see the
    # ``qte_dynamics`` block in ``compute_tendencies``).
    requires_post_physics_fields: ClassVar[tuple[str, ...]] = (
        "specific_humidity",)
    # All same-step: ``"pressure_half"``/``"pressure_thickness"`` come from
    # ``MoistAirColumnState`` (first in the composition, every step);
    # ``"surface"`` and ``"vertical_diffusion"`` from ``EchamSurface`` and
    # ``TteTkeVerticalDiffusion``, both upstream of this term in the
    # default ``echam_physics`` order (class docstring). ``"thermo_run"``
    # is likewise same-step fresh. ``"_prev_step"`` is the one genuine
    # cross-step read: written at the END of the previous step's term
    # loop (``ComposablePhysics``), so it is deliberately last step's —
    # the lagged-dynamics-tendency reconstruction the class docstring and
    # ``composable_physics.py`` describe. All five are read via ``.get()``
    # rather than ``requires`` so this term also composes without its
    # producer (reduced stacks, unit-test harnesses); each fallback is a
    # physically reasonable degraded input, not an accidental stale read
    # (jax-gcm#673).
    optional_requires: ClassVar[tuple[str, ...]] = (
        "pressure_half", "pressure_thickness", "surface",
        "vertical_diffusion", "thermo_run", "_prev_step",
    )

    def __init__(self, params: ConvectionParameters | None = None,
                 updraft_precip_cover: bool = False):
        """Hold the scheme-native :class:`ConvectionParameters`.

        ``updraft_precip_cover`` mirrors ECHAM's compile-time ``lham``
        switch on the sub-cloud rain-evaporation footprint
        (``mo_cufluxdts.f90:414-420``): with it ``True`` the evaporation
        acts over the updraft AREA ``pmfu/(zwu·zrhou)``, the same footprint
        the JAM convective wet deposition uses; with it ``False`` (plain
        ECHAM) it uses the constant ``zcucov = 0.05``. ``echam_physics``
        turns it on exactly when the JAM aerosol chain is composed
        (``aerosol_module='jam'``) — the jcm analogue of ``lham``
        (jax-gcm#812). It selects a code path at trace time, so it is a
        plain Python bool held on the term, not a differentiable leaf; the
        assumed updraft speed ``zwu`` it uses IS differentiable and lives
        on :class:`ConvectionParameters` as ``cu_updraft_velocity``.

        With ECHAM's ``lmfmid`` on (the reference default, setphys.f90:71)
        the scheme runs the ``cubasmc`` mid-level trigger, which needs the
        resolved pressure vertical velocity. That is declared here as a
        genuine ``omega`` dycore-field requirement rather than degraded to
        a zero fallback: a silently-absent omega would disable an entire
        convective trigger — precisely the failure #697 exists to fix — and
        would do it invisibly. Declaring it means a capable backend turns
        its omega provider on automatically (``Model.__init__``, the
        dinosaur-specific ``runners._want_omega`` before that), and a
        backend that cannot supply omega fails at Model construction with a
        pointed message instead of quietly losing elevated convection. Both
        shipped backends (dinosaur, pySES) can supply it (jax-gcm#698).

        The escape hatch — ECHAM's own namelist switch — still exists for a
        composition that wants ``cubasmc`` off for some other reason (cost,
        or a production preset like ``ma-ne30-l47``/``ma-ne30-l95`` pending
        its own stability validation)::

            +physics.terms.tiedtke_convection.params.cu_lmfmid=false

        Column-mode callers with no dycore at all are unaffected: they
        bypass the contract check, and a zero omega correctly means "no
        resolved ascent, so no mid-level convection".
        """
        params = params or ConvectionParameters.default()
        params.validate()
        self.params = nnx.Param(params)
        self._updraft_precip_cover = bool(updraft_precip_cover)
        if bool(params.cu_lmfmid):
            self.requires_dycore_fields = ("omega",)

    @classmethod
    def required_tracers(cls) -> tuple[TracerSpec, ...]:
        """Declare ``qc`` and ``qi`` so the dynamics carries them across steps.

        The scheme transports cloud water and ice prognostically inside
        each updraft/downdraft, so the tendencies it returns rely on
        seeing yesterday's qc/qi at the start of every column call.
        """
        return (
            TracerSpec("qc", units="kg/kg"),
            TracerSpec("qi", units="kg/kg"),
        )

    def __call__(
        self,
        state: PhysicsState,
        diagnostics: dict,
        forcing: ForcingData,
        terrain: TerrainData,
    ) -> tuple[PhysicsTendency, dict]:
        """Compute convective tendencies; write ``convection`` diagnostics."""
        nlev, ncols = state.temperature.shape
        dt = diagnostics["_dt_seconds"]
        params = self.params.get_value()

        pressure_full = diagnostics["pressure_full"]
        layer_thickness = diagnostics["layer_thickness"]
        air_density = diagnostics["air_density"]

        qc = state.tracers.get("qc", jnp.zeros_like(state.temperature))
        qi = state.tracers.get("qi", jnp.zeros_like(state.temperature))

        # Per-column land fraction selects between ECHAM's ocean and land
        # ``zdnoprc`` precip-zone thresholds inside the updraft.
        land_fraction = terrain.fmask.reshape(ncols)

        # Environment (T, q) for the parcel/closure calculations: the running
        # ``thermo_run`` view, which vdiff advanced with its same-step
        # tendencies (the term ordering follows ECHAM ``physc``: vdiff runs
        # before ``cucall``). This mirrors ECHAM's provisional variables
        # ``ztp1 = ptm1 + ptte·dt`` handed to ``cumastr`` — convection sees
        # the post-vdiff column, so it can consume what vdiff supplied THIS
        # step. Fall back to the raw state for stacks without the
        # ``MoistAirColumnState`` seeding term (unit tests, custom stacks).
        thermo_run = diagnostics.get("thermo_run")
        if thermo_run is None:
            temperature_env = state.temperature
            humidity_env = state.specific_humidity
        else:
            temperature_env = thermo_run["temperature"]
            humidity_env = thermo_run["specific_humidity"]

        # The SAME-STEP grid-box surface evaporation [kg/m²/s], ECHAM's
        # ``−pqhfla``: the deep/shallow test's ``zhelp = 1.1·E``. The vdiff
        # term (which owns the surface exchange as the bottom row of its
        # implicit solve) and the ``EchamSurface`` term that republishes its
        # delivered fluxes both run *before* convection, so this is this
        # step's delivered flux. Absent (a stack with no surface term) it is
        # zero.
        #
        # Read ``effective_evaporation`` — the moisture the column actually
        # received. Since the surface exchange became the bottom boundary row
        # of the vdiff implicit solve, this equals ``evaporation`` identically
        # (reported == delivered, the ECHAM pev_vdiff identity). Fall back to
        # the raw flux for any surface state predating the field.
        surface_diag = diagnostics.get("surface")
        if surface_diag is not None and getattr(
            surface_diag, "effective_evaporation", None) is not None:
            moisture_supply = jnp.maximum(
                jnp.asarray(surface_diag.effective_evaporation).reshape(ncols), 0.0
            )
        elif surface_diag is not None and hasattr(surface_diag, "evaporation"):
            moisture_supply = jnp.maximum(
                jnp.asarray(surface_diag.evaporation).reshape(ncols), 0.0
            )
        else:
            moisture_supply = jnp.zeros(ncols)

        # The physics part of ECHAM's ``pqte`` at ``cucall`` time: the
        # moisture tendency the vdiff solve applied THIS step (interior
        # mixing + the surface-evaporation boundary row), read from the
        # same-step ``vertical_diffusion`` diagnostics. With the dynamics part
        # below it forms the ``pqte`` whose integrals are the closure supply
        # ``zdqpbl`` and the type test's ``zdqcv``. A stack without vdiff
        # passes none, and the scheme then delivers the surface evaporation
        # to the lowest layer, where vdiff's surface row would have put it.
        vdiff_diag = diagnostics.get("vertical_diffusion")
        moisture_tend_profile = getattr(vdiff_diag, "qv_tendency", None)

        # ECHAM ``pthvsig`` — σ(θ_v) at the lowest interior interface, from
        # vdiff's prognostic θ_v variance. This is what sets the cloud-base
        # ``zlift``, so convective onset follows the boundary layer's actual
        # turbulent state rather than a namelist constant: a well-mixed
        # daytime layer earns the full 1 K excess and convects readily, a
        # nocturnal stable layer earns the 0.2 K floor and does not. With no
        # vdiff term in the package (column-mode tests, dry configurations)
        # the scheme falls back to ``params.cu_thvsig``.
        thvsig = getattr(vdiff_diag, "thv_sigma", None)
        if thvsig is None:
            thvsig = jnp.full((ncols,), params.cu_thvsig)
        thvsig = jnp.broadcast_to(jnp.reshape(thvsig, (-1,)), (ncols,))

        # ECHAM ``pverv`` — the resolved pressure vertical velocity, which
        # gates and scales the ``cubasmc`` mid-level trigger. The dycore
        # supplies it as the ``omega`` physics field; ``cu_lmfmid`` makes
        # that a hard construction-time requirement (see ``__init__``), so
        # the only paths that reach the zero fallback are ones with no
        # dycore at all — the ``get_empty_data`` structural probe and
        # column-mode callers. Zero omega means no resolved ascent, which
        # correctly leaves the mid-level trigger dormant rather than
        # silently mis-firing.
        omega = (diagnostics.get("_dycore_fields") or {}).get("omega")
        if omega is None:
            omega = jnp.zeros_like(state.temperature)
        omega = jnp.reshape(omega, (nlev, ncols))

        # The DYNAMICS moisture tendency of the just-completed dycore step,
        # ECHAM's dynamics part of ``pqte``. It enters both of cumastr's
        # integrals of ``pqte``: the deep/shallow test ``zdqcv`` and the
        # sub-cloud supply ``zdqpbl`` of the ``zlo1`` gate and the first-guess
        # cloud-base flux. It is one step lagged, the same provenance as
        # ECHAM's leapfrog ``pqte`` dynamics contribution.
        #
        # Under a dynamical core it is the received humidity minus the
        # carried post-physics humidity (``_post_physics_state``, the state
        # the dynamics actually advanced from), divided by dt. That is exact
        # whatever the core does to the physics increment. With humidity
        # stored on the grid (the dinosaur default, ``nodal_humidity``) it
        # agrees with ``(q_now − q_prev)/dt − P_prev`` up to the positivity
        # clip; with a spectral humidity
        # (``nodal_humidity: false``) the core adds only the projection T(P)
        # of the gridpoint tendency, discarding what the truncation cannot
        # hold (about half the grid-scale variance of a convective increment
        # at T63, all of its 2Δx part), and the ``_prev_step`` form would
        # count the discarded part,
        # ``−(P − T(P))``, as dynamics: a column that convection dried reads
        # as converging moisture where the drying was strongest, the
        # ``zdqpbl`` supply and the cloud-base flux rise there next step, and
        # its neighbours read as diverging. The feedback is positive at the
        # grid scale, which the dynamics cannot see, and paints a
        # checkerboard into the convective precipitation. ECHAM's ``pqte``
        # is the gridpoint dynamics tendency and contains no such term.
        #
        # Without a valid carried post-physics state (a host with no
        # dynamical core — single column, RCE — the first step of a run, a
        # checkpoint that predates the slot) the ``_prev_step`` form is used:
        # such hosts apply the physics tendency on the grid itself, so there
        # it is exact. Absent both (column tests): zeros, i.e. no known
        # convergence.
        prev = diagnostics.get("_prev_step")
        if prev is not None:
            q_prev = jnp.reshape(prev["specific_humidity"], (nlev, ncols))
            q_tend_prev = jnp.reshape(prev["q_tendency"], (nlev, ncols))
            qte_dynamics = (
                (state.specific_humidity - q_prev) / dt - q_tend_prev
            )
            # Step 1: the carry template is all-zeros, which would read as
            # a huge spurious "dynamics tendency" q_now/dt. A zero q_prev
            # field is not a state the model can produce; treat it as
            # "no previous step".
            qte_dynamics = jnp.where(
                jnp.any(q_prev > 0.0), qte_dynamics, 0.0,
            )
        else:
            qte_dynamics = jnp.zeros_like(state.specific_humidity)
        post = diagnostics.get(POST_PHYSICS_STATE_KEY)
        if post is not None:
            # The slot's validity is the carried flag (0 in the
            # construction-time template and on hosts that never write it),
            # never an inspection of field values.
            q_after_physics = jnp.reshape(
                post["specific_humidity"], (nlev, ncols))
            qte_dynamics = jnp.where(
                jnp.asarray(post["valid"]) > 0.5,
                (state.specific_humidity - q_after_physics) / dt,
                qte_dynamics,
            )

        # The scheme is a finite-volume ledger on the model's half levels
        # (ECHAM ``paphp1``), so it takes the host's interface pressures —
        # the same interfaces whose Δp the host applies the tendencies with,
        # which is what makes the scheme's column water and enthalpy budgets
        # the host's. Hand-built diagnostics dicts (unit tests, custom
        # stacks) without them get interfaces rebuilt from the true
        # ``pressure_thickness`` where present, else from the full-level
        # pressures — mirroring the ``thermo_run`` fallback above.
        # (``layer_thickness`` carries moist_air_state's 10 m floor and is
        # unusable for mass weighting, so it never enters.)
        pressure_thickness = diagnostics.get("pressure_thickness")
        layer_mass = (None if pressure_thickness is None
                      else pressure_thickness / c.grav)
        pressure_half = diagnostics.get("pressure_half")
        if pressure_half is None:
            from .half_levels import reconstruct_pressure_half
            pressure_half = reconstruct_pressure_half(pressure_full, layer_mass)
        if layer_mass is None:
            layer_mass = jnp.diff(pressure_half, axis=0) / c.grav

        # ``use_updraft_cover`` is a static Python bool (a trace-time code-path
        # selector), so it is closed over here rather than threaded as a
        # vmapped argument — the ``in_axes`` tuple stays aligned with the 20
        # mapped/broadcast array arguments (the last, ``pressure_half``, is
        # passed to the scheme by keyword).
        _use_updraft_cover = self._updraft_precip_cover

        def _column_scheme(*args):
            *core, paph = args
            tend, st = tiedtke_nordeng_convection(
                *core, use_updraft_cover=_use_updraft_cover,
                pressure_half=paph)
            st_slim = (
                None
                if st is None
                else _PlumeSummary(
                    mfu=st.mfu, mfd=st.mfd,
                    entrain_up=st.entrain_up, entrain_down=st.entrain_down,
                    kbase=st.kbase, ktop=st.ktop, ktype=st.ktype,
                )
            )
            return tend, st_slim

        # ``out_axes=-1`` places ``ncols`` on the trailing axis so 1-D
        # ``(nlev,)`` profiles emerge directly in ``(nlev, ncols)`` layout
        # (1.00x TPU tile density, no ``(ncols, nlev)`` transpose buffers)
        # while scalar diagnostics emerge as ``(ncols,)``.
        column_fn = jax.vmap(
            _column_scheme,
            in_axes=(1, 1, 1, 1, 1, 1, 1, 1, 1, None, None, 0, 0, 1, 0, 1, 1, 1,
                     1, 1),
            out_axes=-1,
        )
        tendencies_all, _state_all = column_fn(
            temperature_env, humidity_env,
            pressure_full, layer_thickness, air_density,
            state.u_wind, state.v_wind, qc, qi,
            dt, params, land_fraction, moisture_supply,
            moisture_tend_profile, thvsig, omega, qte_dynamics,
            layer_mass,
            # Step-start humidity (ECHAM ``pqm1``) for the moist ``cp``
            # (``zcpq``, mo_cumastr.f90:229) — NOT the post-vdiff
            # ``humidity_env`` the plume sees, matching ECHAM's split
            # between ``pqm1`` (heat capacity) and ``zqp1`` (environment).
            state.specific_humidity,
            pressure_half,
        )

        # The convective ledger is applied exactly as the column scheme
        # produces it, with no post-hoc rescale. ECHAM has no heating-rate
        # limiter on the convective tendency (``cuadjtq``, mo_cuadjust.f90,
        # carries no such bound); the limits it does apply are on the mass
        # flux itself, upstream of this ledger — the cloud-base CFL cap
        # inside ``tiedtke_nordeng_convection`` and the per-level
        # entrainment/ascent limits (``zmfmax``, mo_cumastr.f90:568-569 /
        # mo_cuascent.f90::cuasc l.301-367), both already ported. A jcm-only
        # 5 K/hr cap on top of those was carried as an explicitly-labelled
        # stopgap (#961); a 30-day A/B with it disabled (dev @ ddc50a01,
        # `ma-t63-l47`) moved every global-mean quantity checked (precip,
        # LWP/IWP, TOA fluxes, latent/sensible heat, aerosol burdens) by
        # less than the gate's 1 %/0.5 W m⁻² threshold and inside a 1-ppm
        # noise twin's own drift, so it was removed rather than kept as an
        # unused guard.
        tendency = PhysicsTendency(
            u_wind=tendencies_all.dudt,
            v_wind=tendencies_all.dvdt,
            temperature=tendencies_all.dtedt,
            specific_humidity=tendencies_all.dqdt,
            tracers={
                "qc": tendencies_all.dqc_dt,
                "qi": tendencies_all.dqi_dt,
            },
        )

        # Cloud-base/top / CAPE diagnostics aren't populated by the
        # wrapper today (the scheme returns the per-column state but we
        # don't reduce or surface it yet) — they stay as zeros for
        # back-compat with existing xarray field names. The heating /
        # moistening rates, by contrast, are the tendencies returned above,
        # surfaced so downstream analysis (e.g. an RCE convective-vs-
        # radiative heating balance) reads them straight off the trajectory
        # instead of re-running the term.
        #
        # Mass fluxes (half-level: each layer's TOP interface) and the
        # scheme's own absolute per-layer entrainment ledgers (#602, #622)
        # are published unscaled, exactly as the scheme returns them, so the
        # tracer transport they drive stays proportional to the heat and
        # moisture transport actually applied. The updraft flux is published
        # with cuflx's sub-cloud taper, exactly as the heat and moisture
        # ledger (and ECHAM's tracer flux ``pmfuxt``) use it, so every
        # transported quantity draws the cloud-base supply from the whole
        # sub-cloud layer. Custom/test schemes may return no state — zeros
        # then (like ktype), meaning no convective tracer transport.
        if _state_all is not None:
            from .flux_tendencies import subcloud_taper
            _mfu = subcloud_taper(
                _state_all.mfu,                                 # (nlev, ncols)
                jnp.reshape(_state_all.kbase, (ncols,)),
                jnp.reshape(_state_all.ktype, (ncols,)),
                pressure_half,
            )
            _mfd = _state_all.mfd
            _entrain = _state_all.entrain_up
            _entrain_dn = _state_all.entrain_down
            _cloud_base = _state_all.kbase.reshape(-1).astype(jnp.int32)
            _cloud_top = _state_all.ktop.reshape(-1).astype(jnp.int32)
            _ktype_col = _state_all.ktype.reshape(-1).astype(jnp.int32)
        else:
            _mfu = jnp.zeros_like(pressure_full)
            _mfd = jnp.zeros_like(pressure_full)
            _entrain = jnp.zeros_like(pressure_full)
            _entrain_dn = jnp.zeros_like(pressure_full)
            _cloud_base = jnp.zeros(ncols, dtype=jnp.int32)
            _cloud_top = jnp.zeros(ncols, dtype=jnp.int32)
            _ktype_col = jnp.zeros(ncols, dtype=jnp.int32)
        convection = ConvectionData(
            mass_flux_up=_mfu,
            mass_flux_down=_mfd,
            entrain_up=_entrain,
            entrain_down=_entrain_dn,
            # Updraft base / top level indices on this term's (top-first
            # physics) level axis, the analogues of ECHAM ``kcbot`` /
            # ``kctop``. The 1M cloud scheme reads ``cloud_top`` for ECHAM's
            # shallow-convection liquid test (``mo_cloud.f90``, the radiation
            # ``ktype = 4``); they carry a meaning only where ``ktype > 0``.
            # ``cloud_top`` is ECHAM's ``kctop``, the last interface whose
            # ascent test the plume passed (``cuasc``); the cloud-top
            # overshoot reaches the interface above it.
            cloud_base=_cloud_base,
            cloud_top=_cloud_top,
            cape=jnp.zeros(ncols),
            # Per-column convection type for downstream guards (the
            # Sundqvist Sc enhancement gates on ktype == 0). Custom /
            # test schemes may return no state — treat as no convection.
            ktype=_ktype_col,
            precip_conv=tendencies_all.precip_conv,
            precip_conv_snow=(
                tendencies_all.precip_conv_snow
                if tendencies_all.precip_conv_snow is not None
                else jnp.zeros_like(tendencies_all.precip_conv)
            ),
            precip_flux=tendencies_all.precip_flux,
            precip_floor_source=tendencies_all.precip_floor_source,
            precip_formation=tendencies_all.precip_formation,
            qc_conv=tendencies_all.qc_conv,
            qi_conv=tendencies_all.qi_conv,
            # Ratios of the plume's own quantities, published unscaled.
            precip_efficiency=(
                tendencies_all.precip_efficiency
                if tendencies_all.precip_efficiency is not None
                else jnp.zeros_like(tendencies_all.qc_conv)
            ),
            precip_evap_fraction=(
                tendencies_all.precip_evap_fraction
                if tendencies_all.precip_evap_fraction is not None
                else jnp.zeros_like(tendencies_all.qc_conv)
            ),
            heating_rate=tendency.temperature,
            moistening_rate=tendency.specific_humidity,
            **_plume_type_and_depth(_state_all, pressure_half, ncols),
        )

        # These floors keep the CloudData condensate view non-negative for the
        # terms downstream that read it (JAM's aqueous chemistry, the COSP
        # and AeroCom fallbacks); the cloud schemes take their condensate from
        # ``cloud_scheme_inputs`` instead. They do not modify ``tendency``
        # above or directly update prognostic state; the final summed qc/qi
        # tendency is capped and accounted once at the physics interface.
        #
        # The same detrainment is also published on its own, as ECHAM's
        # ``pxtecl``/``pxteci``: the cloud-tracer tendency this term returns
        # is the detrained condensate and nothing else (``plude`` split by
        # phase in ``flux_tendencies``; the in-plume condensate flux enters
        # the VAPOUR budget, as in cudtdq): the tendency applied to
        # ``clouds.qc/qi`` here, before their clip at zero, and the one in
        # the running tendency are the same value. Its phase split
        # is at tmelt on the environment temperature this term received
        # (ECHAM ``pten`` in cudtdq, mo_cufluxdts.f90:646-666). The cloud
        # schemes read these fields through
        # ``jcm.physics.clouds.cloud_inputs.cloud_scheme_inputs``, which takes
        # them out of the running condensate tendency and hands them on by
        # themselves, as ECHAM passes pxtecl/pxteci (physc.f90:1081). The 1M
        # scheme uses that split as-is; the Lohmann 2M re-splits the total by
        # its WBF criterion
        # (mo_cloud_micro_2m.f90:1300-1316) and needs the ice part to undo
        # the ice latent heat booked here (``zalv = als``) for condensate it
        # reclassifies as liquid.
        clouds = diagnostics["clouds"].copy(
            qc=jnp.maximum(
                diagnostics["clouds"].qc + tendency.tracers["qc"] * dt,
                0.0,
            ),
            qi=jnp.maximum(
                diagnostics["clouds"].qi + tendency.tracers["qi"] * dt,
                0.0,
            ),
            conv_detrainment_qc=tendency.tracers["qc"],
            conv_detrainment_qi=tendency.tracers["qi"],
        )

        # Advance the running thermodynamic state so the downstream cloud
        # microphysics sees the post-convection (T, q) — convective detrainment
        # already updated ``clouds.qc/qi`` above; this completes the
        # post-convection state the cloud scheme's saturation balance needs
        # (sequential convection->cloud coupling, see
        # ``jcm.physics.diagnostics.moist_air_state.advance_thermo_run``).
        # Condensate too, not just T and q: this scheme detrains convective
        # qc/qi (applied to ``clouds`` just above), so omitting it left
        # thermo_run's condensate at its PRE-convection value. The 2M scheme
        # then advanced that stale base by only its own microphysics
        # tendency, and every consumer of thermo_run qc/qi — the satellite
        # simulators and the AeroCom cloud diagnostics — lost the convective
        # detrainment entirely.
        diagnostics = advance_thermo_run(
            diagnostics,
            dt,
            d_temperature=tendency.temperature,
            d_specific_humidity=tendency.specific_humidity,
            d_qc=tendency.tracers["qc"],
            d_qi=tendency.tracers["qi"],
        )

        return tendency, {
            **diagnostics,
            "convection": convection,
            "clouds": clouds,
        }
