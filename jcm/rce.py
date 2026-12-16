"""Single-column radiative-convective equilibrium (RCE) on the SCM loop.

This is a thin configuration layer over :class:`jcm.single_column_model.SingleColumnModel`
and the composable ``PhysicsTerm`` stack — there is no bespoke time loop or
hand-rolled radiation/convection call here (cf. issue #523, whose prototype
called ``radiation_scheme_rrtmgp`` directly and integrated in plain Python).
Everything runs through the same ``compute_tendencies`` path the full model uses.

The pieces it wires together:

* **Radiation + convection as terms.** :func:`rce_physics` composes — directly
  with ``ComposablePhysics`` — just the radiation and convection terms plus the
  small diagnostic preamble radiation requires (pressure/density, surface BCs,
  zeroed aerosol + clouds). Betts-Miller is the default convection ("moist-
  adiabat relaxation at fixed RH" = Case 1 of #523); pass any radiation /
  convection term, or hand the SCM a fully custom ``physics`` instead.
* **Fixed SST as the lower boundary.** Set on ``forcing.sea_surface_temperature``;
  ``EchamBoundaryConditions`` (which runs before radiation) copies it into the
  ``surface`` diagnostic the radiation term reads. No surface-flux term needed.
* **Steady insolation through the Forcing interface.** A fixed
  :class:`jcm.forcing.SolarGeometry` on ``forcing.solar`` (the SCM holds forcing
  constant across the scan, so the sun is perpetual). The insolation *magnitude*
  is set by ``RadiationParameters.solar_constant``; tune it to hit a target TOA
  ``toa_sw_down`` (the RCEMIP convention of a fixed sun at a representative
  angle with a scaled solar constant).
* **Free-evolving temperature + a fixed-RH humidity closure.** Temperature is
  handed to the SCM's ``free_evolve`` machinery; specific humidity is re-diagnosed
  each step from the evolving temperature by :func:`fixed_rh_closure` via the
  SCM's ``state_closure`` hook. (A fixed-RH closure cannot be a ``PhysicsTerm``:
  terms communicate only through tendencies and the diagnostics dict, so one
  term cannot overwrite the ``q`` that downstream terms read within a step.)

**The whole-model column.** ``physics=`` accepts any composed package, and the
testbed's whole-model column is ``echam_physics()`` itself (RRTMGP radiation,
``AerosolFree`` in place of MACv2-SP, Tiedtke-Nordeng convection, the 1M
microphysics, surface exchange and TTE-TKE) with ``interactive_humidity=True``,
a fixed 5 m/s wind, no large-scale forcing and a solar constant of 420 W/m²
(431 W/m² at the top of the atmosphere at this fixed sun, 5 % above RCEMIP's
409.6). ``rce_test.py::TestRceWholeModelTiedtke`` pins its equilibrium, and
``docs/source/design/rce_testbed.md`` gives the configuration, why the
radiation is RRTMGP and not the grey scheme, and the bounds with their
measured spread.

Units note: ``PhysicsState.specific_humidity`` is **kg/kg** — the canonical
physics convention (confirmed against a full-model run: surface q ≈ 0.02 kg/kg,
RH ~0.2–1), which radiation, ``SundqvistCloudFraction``, ``TiedtkeConvection``
and the Betts-Miller *core* all consume directly. Building this testbed surfaced
a ``/1000`` unit bug in the ``BettsMillerConvection`` *term wrapper* (it treated
the kg/kg state as g/kg), which is fixed alongside this module; the closure here
therefore emits kg/kg.

Example::

    from jcm.rce import rce_column, rce_initial_state, run_rce

    # RRTMGP is the default radiation; convective_rh defaults to
    # relative_humidity − 0.1 so Betts-Miller actually precipitates (see
    # ``rce_column`` on why rhbm must sit below the environmental RH).
    scm = rce_column(sst=300.0, relative_humidity=0.7, co2_ppmv=0.0)
    ic  = rce_initial_state(scm.vertical, sst=300.0, relative_humidity=0.7)
    preds = run_rce(scm, ic, n_days=100)
    t_equilibrium = preds.relaxed_states["temperature"][-1]   # (nlev,) profile
"""

from __future__ import annotations

from typing import Callable, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from dinosaur.hybrid_coordinates import HybridCoordinates

import jcm.constants as c
from jcm.forcing import ForcingData, SolarGeometry
from jcm.physics_interface import PhysicsState, PhysicsTendency
from jcm.physics.aerosol.aerosol_types import AerosolData
from jcm.physics.clouds.cloud_data import CloudData
from jcm.physics.composable_physics import ComposablePhysics
from jcm.physics.convection.betts_miller import (
    BettsMillerConvection,
    BettsMillerParameters,
)
from jcm.physics.diagnostics.moist_air_state import MoistAirColumnState
from jcm.physics.echam.echam_levels import get_echam_levels
from jcm.physics.forcing.echam_boundary_conditions import (
    EchamBoundaryConditions,
    SurfaceOpticsParameters,
)
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics.radiation.radiation_types import RadiationParameters
from jcm.physics.radiation.rrtmgp import RRTMGPRadiation
from jcm.physics.surface.echam.albedo import EchamSurfaceAlbedoParameters
from jcm.single_column_model import (
    SCMPredictions, SingleColumnModel, hydrostatic_geopotential,
)
from jcm.utils import create_initial_tracers


class _ClearSky(PhysicsTerm):
    """Provide zeroed ``aerosol`` and ``clouds`` diagnostics for a clear-sky RCE.

    A radiation term ``requires`` the ``aerosol`` and ``clouds`` diagnostic keys,
    but for a clean clear-sky, aerosol-free RCE both are zero (cf. the zeroed
    ``aerosol_data`` and cloud fields in the issue #523 prototype). This stands
    in for the full ``Macv2SpAerosol`` + ``SundqvistCloudFraction`` terms; the SW
    band count for the aerosol optics is read from the active radiation backend.
    """

    name: ClassVar[str] = "clear_sky"
    category: ClassVar[str] = "clear_sky"
    provides: ClassVar[tuple[str, ...]] = ("aerosol", "clouds")

    def __init__(self) -> None:
        self._n_bnd_sw = 14
        self._n_bnd_lw = 16

    def cache_band_config(self, band_config) -> None:
        """Match the aerosol band count to the radiation backend (RRTMGP / grey)."""
        self._n_bnd_sw = len(band_config.sw_band_centers_nm)
        self._n_bnd_lw = len(band_config.lw_band_centers_nm)

    def __call__(self, state, diagnostics, forcing, terrain):
        """Return zero tendency and zeroed aerosol + cloud diagnostics."""
        nlev, ncols = state.temperature.shape
        return PhysicsTendency.zeros(state.temperature.shape), {
            **diagnostics,
            "aerosol": AerosolData.zeros(
                (ncols,), nlev, n_bnd_sw=self._n_bnd_sw, n_bnd_lw=self._n_bnd_lw,
            ),
            "clouds": CloudData.zeros((ncols,), nlev),
        }


class AerosolFree(PhysicsTerm):
    """Aerosol-free stand-in for the ``aerosol`` term of a full physics package.

    Publishes zero aerosol optics with a clean-air Twomey factor
    (``cdnc_factor = 1``, via ``AerosolData.zeros``) and leaves every other
    diagnostic -- in particular the cloud schemes' ``clouds`` -- untouched.
    Use it to run the whole ``echam_physics()`` stack as an RCE column:
    ``physics.replace("aerosol", AerosolFree())``. The default MACv2-SP term
    is a geographic plume climatology, so an RCE column placed at a given
    (lat, lon) inherits whatever plume happens to sit there -- at 0°N/0°E the
    Central African biomass-burning plume (AOD 0.33 at 550 nm, SSA 0.87,
    Ångström 2), which on its own absorbs ~100 W/m² of shortwave in the
    lower troposphere. That is not the idealised, aerosol-free RCE
    configuration.
    """

    name: ClassVar[str] = "aerosol_free"
    category: ClassVar[str] = "aerosol"
    provides: ClassVar[tuple[str, ...]] = ("aerosol",)

    def __init__(self) -> None:
        """Default to the RRTMGP band counts until ``cache_band_config`` runs."""
        self._n_bnd_sw = 14
        self._n_bnd_lw = 16

    def cache_band_config(self, band_config) -> None:
        """Match the aerosol band count to the radiation backend (RRTMGP / grey)."""
        self._n_bnd_sw = len(band_config.sw_band_centers_nm)
        self._n_bnd_lw = len(band_config.lw_band_centers_nm)

    def __call__(self, state, diagnostics, forcing, terrain):
        """Return zero tendency and zeroed (clean-air) aerosol diagnostics."""
        # Broadcasting-native: level on axis 0, any trailing horizontal shape.
        nlev, horiz = state.temperature.shape[0], state.temperature.shape[1:]
        return PhysicsTendency.zeros(state.temperature.shape), {
            **diagnostics,
            "aerosol": AerosolData.zeros(
                horiz, nlev, n_bnd_sw=self._n_bnd_sw, n_bnd_lw=self._n_bnd_lw,
            ),
        }


def _pressure_centers(vertical, surface_pressure_pa):
    """Full-level pressure [Pa] for a single column from the vertical coordinate.

    Reuses :meth:`HybridCoordinates.pressure_centers`; for sigma coordinates the
    full-level pressure is just ``sigma_centers · p_s``. Top-first (index 0 =
    model top), matching the column-state ordering.
    """
    if isinstance(vertical, HybridCoordinates):
        return vertical.pressure_centers(surface_pressure_pa)
    return jnp.asarray(vertical.centers) * surface_pressure_pa


# Pressure window [Pa] over which the prescribed RH tapers from its full
# tropospheric value (at and below ``_RH_TAPER_BASE_PA``) to zero (at and above
# ``_RH_TAPER_TOP_PA``). The taper exists *only* to keep the stratosphere dry:
# at the near-vacuum top-of-model pressures ``qsat`` diverges (``es`` exceeds the
# ambient pressure), so an unmodified ``rh·qsat`` injects spurious stratospheric
# moisture (and NaNs RRTMGP). Crucially the taper lives in the *stratosphere*
# (above ~100 hPa), leaving the whole convecting troposphere at the uniform
# environmental RH — the configuration of the validated homebrew RCE. An earlier
# Manabe-Wetherald σ-taper from the surface instead dried the *mid-troposphere*
# (RH ~0.05–0.36 there), which starved Betts-Miller's parcel-referenced trigger
# and silently switched convection off; see :func:`rce_column`.
_RH_TAPER_BASE_PA = 1.0e4   # 100 hPa: full RH at and below this (troposphere)
_RH_TAPER_TOP_PA = 2.0e3    # 20 hPa: RH forced to zero at and above this

# Stratospheric specific-humidity floor [kg/kg] ≈ 1.6 ppmv. The taper drives RH
# (and hence ``q``) to zero aloft; the floor keeps a small, physically realistic
# stratospheric water vapour (real lower-stratosphere H₂O is ~3–5 ppmv) instead
# of a bone-dry stratosphere. It is a climatological choice, not a numerical
# guard: RRTMGP's gas optics treat an absent absorber as absent (jax-rrtmgp
# guards the zero relative abundance), so a hard zero is finite.
_STRATOSPHERE_Q_FLOOR = 1.0e-6


def closure_saturation_specific_humidity(pfull, temperature, t_mix_min=238.15):
    """Saturation specific humidity [kg/kg] the fixed-RH closure holds RH against.

    A Tetens saturation vapour pressure, ``610.78·exp(a·Tc/(Tc + b))`` with
    ``(a, b) = (17.27, 237.3)`` over water and ``(21.87, 265.5)`` over ice,
    blended linearly between ``t_mix_min`` and ``tmelt``, and
    ``qs = eps·es/(p − (1 − eps)·es)`` with ``es`` capped below the pressure.
    The closure is a prescribed humidity profile of this idealised testbed,
    not a physics scheme: it keeps the saturation the RCE cases were set up
    and validated with, whatever convection and radiation terms run under it.
    ECHAM physics takes Sonntag (1990) from :mod:`jcm.physics.thermodynamics`.
    """
    tc = temperature - c.tmelt
    es_water = 610.78 * jnp.exp(17.27 * tc / (tc + 237.3))
    es_ice = 610.78 * jnp.exp(21.87 * tc / (tc + 265.5))
    weight = jnp.clip(
        (temperature - t_mix_min) / (c.tmelt - t_mix_min), 0.0, 1.0)
    es = weight * es_water + (1.0 - weight) * es_ice
    es_safe = jnp.minimum(es, 0.99 * jnp.maximum(pfull, 1.0))
    qs = c.eps * es_safe / jnp.maximum(pfull - es_safe * (1.0 - c.eps), 1.0)
    return jnp.clip(qs, 0.0, 0.5)


def _fixed_rh_specific_humidity(pfull, surface_pressure_pa, temperature, rh):
    """Fixed-RH specific humidity in **kg/kg**: uniform troposphere, dry stratosphere.

    RH equals the environmental value ``rh`` everywhere in the troposphere
    (``p ≥`` :data:`_RH_TAPER_BASE_PA`), tapers linearly to zero across the
    stratosphere (:data:`_RH_TAPER_BASE_PA` → :data:`_RH_TAPER_TOP_PA`), and the
    resulting ``q`` is floored at :data:`_STRATOSPHERE_Q_FLOOR` so the dry top
    still carries a realistic stratospheric trace amount. Holding the *whole
    troposphere* at the uniform environmental RH (rather than tapering from the
    surface) is what keeps the column moist enough for Betts-Miller to convect —
    the validated homebrew RCE setup. The result is kg/kg, the canonical
    ``PhysicsState.specific_humidity`` unit and the same unit
    :func:`closure_saturation_specific_humidity` returns.

    ``surface_pressure_pa`` is unused now that the taper is in absolute pressure
    (kept in the signature so callers need not special-case it).
    """
    del surface_pressure_pa
    rh_profile = rh * jnp.clip(
        (pfull - _RH_TAPER_TOP_PA) / (_RH_TAPER_BASE_PA - _RH_TAPER_TOP_PA),
        0.0, 1.0,
    )
    qsat = closure_saturation_specific_humidity(pfull, temperature)  # kg/kg
    return jnp.maximum(rh_profile * qsat, _STRATOSPHERE_Q_FLOOR)


def fixed_rh_closure(
    relative_humidity: float, vertical
) -> Callable[[PhysicsState, ForcingData], PhysicsState]:
    """Build a fixed-relative-humidity ``state_closure`` for the SCM.

    Returns ``f(state, forcing) -> state`` that overwrites ``specific_humidity``
    with the fixed-RH profile (uniform environmental RH through the troposphere,
    dry stratosphere; see :func:`_fixed_rh_specific_humidity`) computed from the
    column's *current* temperature. Applied by the SCM each step before physics,
    this slaves humidity to the freely evolving temperature — the fixed-RH
    assumption of Case 1 in issue #523.
    """
    rh = float(relative_humidity)

    def closure(state: PhysicsState, forcing: ForcingData) -> PhysicsState:
        ps = state.normalized_surface_pressure * c.p0
        pfull = _pressure_centers(vertical, ps)
        q = _fixed_rh_specific_humidity(pfull, ps, state.temperature, rh)
        return state.copy(specific_humidity=q)

    return closure


def steady_insolation(
    day_of_year_fraction: float = 0.22,
    time_of_day_fraction: float = 0.5,
) -> SolarGeometry:
    """Build a fixed :class:`SolarGeometry` for perpetual (steady) insolation.

    The SCM passes one static ``forcing`` every step, so a constant
    ``SolarGeometry`` places the sun at a fixed position — the perpetual-sun
    setup RCE uses. The defaults put the sun near an equinox at local noon; the
    geometry fixes the zenith *angle*, and the insolation *magnitude* is then
    controlled by ``RadiationParameters.solar_constant`` (tune it to hit a
    target ``toa_sw_down``). ``time_of_day_fraction`` and ``day_of_year_fraction``
    are fractions in ``[0, 1)``.
    """
    two_pi = 2.0 * np.pi
    return SolarGeometry(
        tyear=jnp.float32(day_of_year_fraction),
        orbital_phase=jnp.float32(two_pi * day_of_year_fraction),
        synodic_phase=jnp.float32(two_pi * time_of_day_fraction),
    )


def rce_physics(
    radiation: PhysicsTerm | None = None,
    convection: PhysicsTerm | None = None,
    detach_terms: tuple[str, ...] = (),
) -> ComposablePhysics:
    """Compose the minimal radiative-convective stack with ``ComposablePhysics``.

    A radiation term needs a few diagnostics, so the package is just what it
    requires — :class:`MoistAirColumnState` (pressure, density),
    :class:`EchamBoundaryConditions` (surface temperature/albedo and the analytic
    ozone/CO₂ radiation reads), and :class:`_ClearSky` (zeroed aerosol + cloud
    diagnostics) — followed by the ``radiation`` and ``convection`` terms. Six
    terms, composed directly: a clean clear-sky, fixed-SST radiative-convective
    column with no surface fluxes, vertical diffusion, microphysics or aerosol.

    Args:
        radiation: Radiation ``PhysicsTerm``; defaults to RRTMGP. Pass a
            ``GreyTwoStreamRadiation`` for a cheap test, or any custom term.
        convection: Convection ``PhysicsTerm``; defaults to Betts-Miller.
        detach_terms: Names of terms to detach from the derivative (see
            :class:`~jcm.physics.composable_physics.ComposablePhysics`).

    Returns:
        A ``ComposablePhysics`` (column-vectorised) ready for the SCM.

    """
    radiation = radiation or RRTMGPRadiation(params=RadiationParameters.default())
    convection = convection or BettsMillerConvection()
    # `band_config` is left unset (jax-gcm#926's final design): a value
    # precomputed here (this used to call
    # `RadiationBandConfig.from_rrtmgp(...)`/`.broadband()` itself) is
    # indistinguishable from a genuine user override once handed to
    # `ComposablePhysics(...)`, so it would survive a later
    # `replace("radiation", ...)` verbatim even after `radiation` itself
    # is gone. `_finalize`/`cache_coords()` derives the identical value
    # lazily, from whichever radiation term is actually in the final set.
    return ComposablePhysics(
        terms=[
            MoistAirColumnState(),
            # ECHAM ``lrce``: the open-water direct-beam albedo is the
            # constant 0.07 rather than the zenith-angle fit
            # (mo_surface_ocean.f90::update_albedo_ocean).
            EchamBoundaryConditions(surface_optics=SurfaceOpticsParameters(
                albedo=EchamSurfaceAlbedoParameters(rce=True))),
            _ClearSky(),
            radiation,
            convection,
        ],
        vectorize_columns=True,
        detach_terms=tuple(detach_terms),
    )


def rce_initial_state(
    vertical,
    *,
    sst: float = 300.0,
    relative_humidity: float = 0.7,
    lapse_rate: float = 6.5e-3,
    stratosphere_temperature: float = 200.0,
    surface_pressure: float | None = None,
    mixed_layer_top_m: float = 800.0,
) -> PhysicsState:
    """Build a 1-D column ``PhysicsState`` initial condition for an RCE run.

    A dry-adiabatic (well-mixed) sub-cloud layer below ``mixed_layer_top_m``
    under a ``lapse_rate`` (K/m) free troposphere from ``sst``, capped at
    ``stratosphere_temperature``, with humidity at fixed ``relative_humidity``
    (the same closure the run uses, so step 0 starts consistent). Winds are
    zero; ``qc``/``qi`` tracers are zero. Surface pressure defaults to the
    thermodynamic reference ``c.p0``. The geopotential is the profile's
    hydrostatic one (:func:`jcm.single_column_model.hydrostatic_geopotential`),
    which a column whose temperature evolves recomputes every step.

    The mixed layer is physics, not cosmetics: ECHAM's ``cubase`` trigger
    lifts a dry parcel from the lowest level and drops the column the moment
    it is not buoyant, so a sounding running at ``lapse_rate`` down to the
    surface loses ~3.3 K/km of parcel buoyancy and cannot trigger Tiedtke at
    any physical ``zlift`` (≤ 1 K). Real tropical sub-cloud layers — and the
    ones jcm's own vdiff produces — are near-neutral. Pass
    ``mixed_layer_top_m=0.0`` for the unmixed profile.

    Args:
        mixed_layer_top_m: Depth (m) of the dry-adiabatic sub-cloud layer.

    """
    ps = c.p0 if surface_pressure is None else float(surface_pressure)
    pfull = _pressure_centers(vertical, jnp.asarray(ps))

    # Height with a 7.6 km scale height (matches #523's prototype), purely to
    # lay out the lapse-rate profile; the geopotential returned is the
    # hydrostatic one of the profile it lays out.
    z = -7.6e3 * jnp.log(pfull / ps)
    # Continuous at the mixed-layer top: dry adiabat below, ``lapse_rate``
    # above, so the free troposphere keeps its conditional instability.
    z_ml = float(mixed_layer_top_m)
    dry_lapse = c.grav / c.cpd
    temperature = jnp.maximum(
        jnp.where(
            z <= z_ml,
            sst - dry_lapse * z,
            sst - dry_lapse * z_ml - lapse_rate * (z - z_ml),
        ),
        stratosphere_temperature,
    )
    q = _fixed_rh_specific_humidity(
        pfull, jnp.asarray(ps), temperature, float(relative_humidity),
    )
    nlev = pfull.shape[0]
    tracers = create_initial_tracers(nlev)

    return PhysicsState(
        u_wind=jnp.zeros(nlev),
        v_wind=jnp.zeros(nlev),
        temperature=temperature,
        specific_humidity=q,
        # Flat ocean: the surface geopotential is 0, as the column's terrain
        # (``TerrainData.single_column()``) has it.
        geopotential=hydrostatic_geopotential(
            vertical, temperature, q, tracers, ps, 0.0),
        normalized_surface_pressure=jnp.asarray(ps / c.p0),
        tracers=tracers,
    )


#: Free-troposphere pressure window [Pa] the JAM aerosol-pathway checks
#: compare soluble against insoluble loading in.
JAM_COLUMN_FT_WINDOW = (150.0e2, 600.0e2)


def jam_scavenging_column(vertical, physics, *, sst: float = 302.0,
                          relative_humidity: float = 0.8,
                          u_wind: float = 3.0):
    """Prescribed tropical column + JAM tracer seeds for the aerosol pathway.

    The release-validation SCM check and its unit-test regression guard run
    the same column, so they share one builder rather than two copies that
    drift apart. Seeds equal boundary-layer mass (and number) into a
    soluble/activatable accumulation mode and an insoluble primary-carbon
    mode: scavenging is then the only thing separating the two aloft.

    Args:
        vertical: Vertical coordinate (``get_echam_levels(nlev)``).
        physics: The composed package, queried for the tracers to seed.
        sst: Sea-surface temperature (K) anchoring the sounding.
        relative_humidity: Uniform tropospheric RH.
        u_wind: Background zonal wind (m/s) for the momentum path.

    Returns:
        ``(state, seed, pressure_full)`` — the column state, the initial
        tracer dict, and the full-level pressures (Pa) for level masks.

    """
    state = rce_initial_state(vertical, sst=sst,
                              relative_humidity=relative_humidity)
    nlev = state.temperature.shape[0]
    state = state.copy(u_wind=jnp.full(nlev, u_wind))

    ps = float(c.p0)
    pfull = np.asarray(_pressure_centers(vertical, jnp.asarray(ps)))

    names: list[str] = []
    for term in physics.terms:
        for spec in term.required_tracers():
            if spec.name not in names:
                names.append(spec.name)
    seed = {nm: jnp.full(nlev, 1e-30) for nm in names}
    bl = jnp.zeros(nlev).at[-5:].set(1.0)      # lowest 5 levels (surface-last)
    for nm, val in (("m_so4_acc", 2.0e-9), ("m_poa_pcm", 2.0e-9),
                    ("n_acc", 2.0e8), ("n_pcm", 2.0e8)):
        if nm in seed:
            seed[nm] = jnp.asarray(bl * val + 1e-30, dtype=jnp.float32)
    seed["qc"] = jnp.zeros(nlev)
    seed["qi"] = jnp.zeros(nlev)
    return state, seed, pfull


#: Large-scale moisture convergence [kg/m²/s] the prescribed JAM column is
#: taken to be under at its first step (~17 mm/day), spread over the lower half
#: of the column down to the surface — see
#: :func:`convergent_initial_physics_data`.
JAM_COLUMN_CONVERGENCE = 2.0e-4


def convergent_initial_physics_data(scm: SingleColumnModel, state: PhysicsState,
                                    convergence: float = JAM_COLUMN_CONVERGENCE):
    """Build the initial physics carry of a prescribed column under convergence.

    A prescribed (re-imposed every step) column is one whose dynamics exactly
    undoes the physics, and Tiedtke reads that from the ``_prev_step`` carry
    as ECHAM's lagged dynamics moisture tendency ``pqte`` (the
    ``TiedtkeConvection`` wrapper). Its deep/shallow split is ECHAM's
    moisture-convergence test, so such a column classifies DEEP only once a
    step has shown the dynamics resupplying moisture — and at the first step
    there is no previous step. The faithful ECHAM shallow plume (strongly
    entraining and detraining, ``entrscv``) does not rain in the tropical
    check column, so without that information the column settles on its
    non-precipitating shallow state, which carries no convective aerosol
    sink.

    This returns the model's own initial carry with ``_prev_step`` stating
    that the previous step's physics removed ``convergence`` [kg/m²/s] of
    vapour from the lower half of the column, the sub-cloud layers included —
    i.e. that the column is under that much large-scale moisture convergence,
    as a deep tropical column is. The sub-cloud layers must carry their share:
    ECHAM's cloud-base gate ``zlo1`` needs the moisture supply of exactly those
    layers, ``zdqpbl = Σ pqte·Δp`` below cloud base, to be positive, and in a
    column whose dynamics undoes the physics every step that supply is the
    previous step's other physics (the lagged ``pqte``): zero, to round-off, in
    a sub-cloud layer that the convergence does not reach, so convection would
    start or not on the sign of a rounding error. From there the deep plume's
    own drying keeps the lagged convergence signal alive, exactly as it would
    under sustained ascent.

    Args:
        scm: The single-column model the carry is for.
        state: The prescribed column state (its humidity is the carried
            ``specific_humidity``).
        convergence: Column moisture convergence [kg/m²/s].

    Returns:
        The ``initial_physics_data`` dict for :meth:`SingleColumnModel.run`.

    """
    template = scm.physics.get_empty_data(scm.coords)
    carry = scm.physics.initial_carry_state(scm.coords)
    data = {**template, **carry}
    prev = data["_prev_step"]
    nlev = state.specific_humidity.shape[0]
    vertical = scm.coords.vertical
    if isinstance(vertical, HybridCoordinates):
        a_half = jnp.asarray(vertical.a_boundaries)
        b_half = jnp.asarray(vertical.b_boundaries)
    else:
        b_half = jnp.asarray(vertical.boundaries)
        a_half = jnp.zeros_like(b_half)
    p_half = a_half + b_half * c.p0 * state.normalized_surface_pressure
    mass = jnp.diff(p_half) / c.grav
    levels = jnp.arange(nlev)
    lower_half = levels >= nlev // 2
    q_tendency = jnp.where(
        lower_half, -convergence / jnp.sum(jnp.where(lower_half, mass, 0.0)), 0.0)
    data["_prev_step"] = {
        **prev,
        "specific_humidity": jnp.reshape(
            state.specific_humidity, jnp.shape(prev["specific_humidity"])),
        "q_tendency": jnp.reshape(q_tendency, jnp.shape(prev["q_tendency"])),
    }
    return data


def rce_column(
    *,
    sst: float = 300.0,
    relative_humidity: float = 0.7,
    convective_rh: float | None = None,
    co2_ppmv: float = 348.0,
    solar_constant: float = 543.2,
    lat_deg: float = 42.55,
    nlev: int = 47,
    vertical=None,
    dt_seconds: float = 1200.0,
    radiation: PhysicsTerm | None = None,
    convection: PhysicsTerm | None = None,
    tau_convection: float = 7200.0,
    interactive_humidity: bool = False,
    day_of_year_fraction: float = 0.22,
    physics: ComposablePhysics | None = None,
) -> SingleColumnModel:
    """Configure a :class:`SingleColumnModel` for radiative-convective equilibrium.

    Builds the minimal RCE physics (unless ``physics`` is supplied), a fixed-SST
    + steady-insolation + fixed-CO₂ ``ForcingData``, and wires temperature into
    ``free_evolve`` with a :func:`fixed_rh_closure` ``state_closure`` (unless
    ``interactive_humidity=True``, in which case humidity evolves freely too and
    no closure is applied).

    Why ``rhbm`` is *not* ``relative_humidity``: these are two physically distinct
    relative humidities and conflating them silently kills convection. The
    environmental RH (``relative_humidity``) is what the fixed-RH closure holds the
    column at; ``rhbm`` is the target RH of Betts-Miller's moist-adiabatic
    *reference* profile. Because the reference humidity is built on the warmer
    lifted *parcel* (Isca's default, ``do_envsat=False``), deep — i.e.
    *precipitating* — convection only switches on when the column is moister than
    that reference, which requires ``rhbm < relative_humidity``. With
    ``rhbm == relative_humidity`` the column lands in Betts-Miller's
    non-precipitating "shallow" branch: under the ``SIMP`` flavor that returns
    *zero* tendency, and even the default ``SHALLOWER`` flavor only
    redistributes moisture without precipitating, so the column relaxes to
    near-*radiative* equilibrium (looks equilibrated, OLR fine) with deep
    convection doing nothing. So
    ``convective_rh`` defaults to ``relative_humidity − 0.1`` (the working homebrew
    used env 0.7 / rhbm 0.6), and supplying ``convective_rh >= relative_humidity``
    for the default Betts-Miller term is rejected as a no-op misconfiguration.

    Args:
        sst: Fixed sea-surface temperature [K] (the radiation lower boundary).
        relative_humidity: Environmental RH the fixed-RH humidity closure holds
            the column at (also seeds ``rce_initial_state``).
        convective_rh: Target RH ``rhbm`` of the *default* Betts-Miller reference
            profile. Must be ``< relative_humidity`` for deep convection (see
            above). Defaults to ``relative_humidity − 0.1`` (floored at 0.05).
            Ignored if ``convection`` is supplied.
        co2_ppmv: CO₂ volume mixing ratio [ppmv] on ``forcing.co2_vmr``.
        solar_constant: Solar constant [W/m²] for the *default* radiation term;
            tune to hit the target TOA SW. Ignored if ``radiation`` is given.
            The default 543.2 delivers the RCEMIP target ``toa_sw_down``
            ≈ 409.6 W/m² at this configuration's fixed sun (µ0 = 0.7427 at
            ``lat_deg=42.55`` / ``day_of_year_fraction=0.22``, orbital
            distance factor 1.0153): 543.2 × 1.0153 × 0.7427 ≈ 409.6. The
            previous default (728.4) was calibrated against the µ0²
            insolation bug in the RRTMGP glue (fixed alongside this change)
            and would now deliver ~549 W/m² — enough to shut Betts-Miller
            deep convection off entirely in the default column.
        lat_deg: Column latitude [deg] (fixes the zenith angle with ``solar``).
        nlev: Number of levels for ``get_echam_levels`` (47 or 95) when
            ``vertical`` is not given.
        vertical: Optional explicit vertical coordinate (e.g. a
            ``SigmaCoordinates`` for a cheap test grid); overrides ``nlev``.
        dt_seconds: Physics timestep [s].
        radiation: Radiation ``PhysicsTerm``; defaults to RRTMGP at
            ``solar_constant``.
        convection: Convection ``PhysicsTerm``; defaults to Betts-Miller at
            ``rhbm=relative_humidity``, ``tau_bm=tau_convection``.
        tau_convection: ``tau_bm`` [s] for the *default* Betts-Miller term.
        interactive_humidity: When ``True``, evolve humidity freely (no closure)
            instead of slaving it to fixed RH. NB: the minimal RCE stack has no
            moisture *source* (no surface evaporation / vertical diffusion term),
            so a freely evolving ``q`` only ever dries out and convection then
            shuts off — for an interactive-``q`` RCE add a surface-flux term to
            ``physics``. The fixed-RH default (this flag ``False``) is Case 1.
        day_of_year_fraction: Sun position for :func:`steady_insolation`.
        physics: Pre-built ``ComposablePhysics`` (skips the default build, so
            you compose any terms you like — the point of ``ComposablePhysics``).

    Returns:
        A ``SingleColumnModel`` ready for :func:`run_rce`.

    """
    if vertical is None:
        vertical = get_echam_levels(nlev)

    if physics is None:
        if radiation is None:
            radiation = RRTMGPRadiation(
                params=RadiationParameters.default(solar_constant=solar_constant),
            )
        if convection is None:
            rhbm = (
                max(float(relative_humidity) - 0.1, 0.05)
                if convective_rh is None
                else float(convective_rh)
            )
            if rhbm >= float(relative_humidity):
                raise ValueError(
                    f"convective_rh ({rhbm}) must be < relative_humidity "
                    f"({float(relative_humidity)}) for the default Betts-Miller "
                    "term: deep (precipitating) convection only fires when the "
                    "column is moister than the convective reference profile. "
                    "With convective_rh >= relative_humidity the scheme stays in "
                    "its non-precipitating branch and produces zero tendency."
                )
            convection = BettsMillerConvection(BettsMillerParameters.default().replace(
                rhbm=jnp.asarray(rhbm),
                tau_bm=jnp.asarray(float(tau_convection)),
            ))
        physics = rce_physics(radiation=radiation, convection=convection)

    forcing = ForcingData.zeros((1, 1)).copy(
        sea_surface_temperature=jnp.full((1, 1), float(sst)),
        co2_vmr=jnp.asarray(float(co2_ppmv)),
        solar=steady_insolation(day_of_year_fraction=day_of_year_fraction),
    )

    if interactive_humidity:
        free_evolve = ("specific_humidity", "temperature")
        state_closure = None
    else:
        free_evolve = ("temperature",)
        state_closure = fixed_rh_closure(relative_humidity, vertical)

    return SingleColumnModel(
        physics=physics,
        vertical=vertical,
        lat_deg=lat_deg,
        lon_deg=0.0,
        forcing=forcing,
        dt_seconds=dt_seconds,
        free_evolve=free_evolve,
        state_closure=state_closure,
    )


def run_rce(scm: SingleColumnModel, initial_state: PhysicsState, *, n_days: float) -> SCMPredictions:
    """Integrate an RCE column for ``n_days`` from ``initial_state``.

    The large-scale boundary state is constant in time for RCE, so the single
    initial condition is broadcast along a length-``n_steps`` time axis and
    handed to ``scm.run``; only the freely evolving prognostics (temperature,
    and humidity when interactive) and the diagnostics actually change step to
    step. The equilibrium profile is ``predictions.relaxed_states["temperature"][-1]``.

    ``scm.run`` returns the full per-step history, so keep ``n_days`` modest (or
    decimate afterwards) for long integrations.
    """
    n_steps = max(1, int(round(n_days * 86400.0 / scm.dt_seconds)))
    prescribed = jax.tree_util.tree_map(
        lambda x: jnp.broadcast_to(jnp.asarray(x), (n_steps,) + jnp.shape(x)),
        initial_state,
    )
    return scm.run(prescribed)
