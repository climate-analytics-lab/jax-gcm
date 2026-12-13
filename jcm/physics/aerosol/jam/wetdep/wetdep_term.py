"""``WetScavenging`` — in-cloud and below-cloud aerosol scavenging.

Removal pathways for aerosol, all differentiable, driven by the per-level
precipitation process rates the cloud microphysics schemes actually
integrate (``CloudData.precip_formation_rate`` / ``precip_evaporation_rate``,
#499; the carrier flux is their own cumulative ledger, which deliberately
excludes the sedimenting cloud-ice flux — see ``__call__``). With a prognostic
cloud-borne phase (``spec.cloud_borne``, #602) the stratiform in-cloud
pathway acts on the cloud-borne tracers at the condensate→precip
conversion rate and the interstitial tracers keep in-cloud and below-cloud
impaction and convective processing; without one, the in-cloud pathway acts
on interstitial aerosol weighted by its per-mode activated fractions plus
the impaction fractions (the implicit M7/TOMAS-style treatment):

* **In-cloud nucleation scavenging** — aerosol residing in cloud droplets is
  removed at the fraction cloud condensate converted to precipitation this
  step, read from the cloud scheme's process-time scavenging ledger
  (``incloud_scavenged_fractions`` — HAMMOZ's ``peffwat``/``peffice``, #708),
  which stays alive in cells the microphysics emptied, additionally weighted
  by HAM's mode-wise, temperature-regime stratiform fraction by default under
  ``scheme="jcm"`` (``stratiform_nucleation="ham"``, #1080,
  ``wetdep.stratiform_fractions``) — the explicit cloud-borne reservoir's
  removal is not assumed complete just because the mass is in-droplet.
  ``stratiform_nucleation="activated_fraction"`` keeps the previous, uncapped
  weighting; ``scheme="ham"`` is unaffected (it runs HAM's own size-dependent
  ``ic_scav_nuc`` instead).
* **In-cloud impaction scavenging** — cloud droplets and ice crystals
  collect interstitial aerosol (ECHAM-HAM's ``ic_scav_imp``,
  ``wetdep.incloud_impaction``): per mode, phase and moment, a fraction from
  Croft et al.'s collision tables at the 2M scheme's own droplet and crystal
  effective radii (``reffl``/``reffi``) and, for ice, its crystal number,
  removed with the same per-phase condensate→precip conversion as the
  in-droplet aerosol. With the explicit phase it acts on the interstitial
  aerosol in the cloud; without it, HAM's nucleation + impaction sum,
  capped at one, acts on the in-cloud aerosol.
* **Below-cloud impaction scavenging** — precipitation falling through a
  layer collects interstitial aerosol at CAM's Slinn impaction coefficient
  (``wetdep.impaction``), separately for the number and mass moments. Both
  contributions use the per-level flux ENTERING each layer — stratiform
  from the microphysics ledger, convective from
  ``ConvectionData.precip_flux`` (the cuflx rain + snow budget) — so the
  collection rate follows the carrier that is actually falling there and
  washout is confined below where precip actually forms. The stratiform
  carrier is not cloud-weighted: CAM's swept precipitating volume cancels
  against the in-precip-area rain rate (see ``below_cloud_rate``). The
  convective carrier acts only in the fraction of the box it falls
  through — HAMMOZ's updraft area ``M_u/(ρ·w_u)`` (``conv_precip_cover``,
  jax-gcm#781) — and removes ``f_cu·(1 − exp(−Λ·Δt))`` of the layer's
  interstitial aerosol (``conv_below_cloud_rate``).
* **Convective in-cloud scavenging** — the convective mirror of the
  stratiform pathway: scavenging ratio × (per-layer updraft precip
  formation / in-updraft condensate), from ``ConvectionData``'s
  ``precip_formation`` (ECHAM ``pdmfup``) and ``qc_conv``/``qi_conv``;
  activatable modes only. With ``in_plume_convective=True`` this
  environment-profile pathway is retired: the composed
  ``ConvectiveTracerTransport`` scavenges inside the updraft instead
  (jax-gcm#621, HAMMOZ ``csr_conv·peff`` in a closed plume budget) and
  this term only folds
  the transport term's surface fluxes into the ``wet_*`` ledger.
* **Re-evaporation re-injection** — aerosol scavenged by the stratiform
  pathways is carried in the falling precip; where that precip evaporates
  or sublimates, the same fraction of the carried aerosol returns to the
  INTERSTITIAL phase (a droplet that evaporates releases its aerosol, so
  cloud-borne-scavenged material also re-enters as interstitial). The
  aerosol-in-precip flux is integrated top to bottom per tracer, exactly
  mirroring HAMMOZ ``mo_ham_wetdep``'s re-evaporation ledger; the flux
  reaching the bottom is the net surface wet deposition. Aerosol the
  convective carrier scavenges below cloud is released the same way by the
  convective precipitation's own evaporation fraction
  (``ConvectionData.precip_evap_fraction``, HAMMOZ ``prevap``).

``ConvectionData`` is read via ``diagnostics.get("convection")`` with a
zero-precip fallback so the term still composes without a convection
scheme. A cloud scheme that does not populate the per-level process rates
(both ECHAM schemes do) yields zero stratiform scavenging altogether — the
in-cloud rate, the impaction carrier and the re-injection ledger all derive
from those two fields.

Mirrors ``mo_hammoz_wetdep``.
"""

from __future__ import annotations

import dataclasses
import math
from typing import ClassVar

import jax
import jax.numpy as jnp
import tree_math
from flax import nnx
from jax.scipy.special import ndtr, ndtri

from jcm.physics.aerosol.jam.cloud_borne_store import (
    CARRY_KEY,
    LIQUID_SHARE_KEY,
    apply_updates,
    carry_mode,
    mirror_names,
)
from jcm.physics.aerosol.jam.microphysics.mam4_data import MAM4_SPEC
from jcm.physics.aerosol.jam.population import ModalAerosolSpec
from jcm.physics.aerosol.jam.removal_split import split_view
from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name
from jcm.physics.aerosol.jam.wetdep import _wetdep_metal
from jcm.physics.aerosol.jam.wetdep.ham_below_cloud import (
    VARIANTS as BELOW_CLOUD_VARIANTS,
    aerosol_radius_bin,
    bc_rain_rate,
    bc_snow_rate,
    cmedr2mmedr,
    load_croft_tables,
    rain_rate_bin,
)
from jcm.physics.aerosol.jam.wetdep.ham_nucleation import (
    ice_phase_xie,
    lin_leaitch_available_number,
    nucleation_scavenged_fraction,
    water_phase_xie,
)
from jcm.physics.aerosol.jam.wetdep.incloud_impaction import (
    VARIANTS as INCLOUD_IMPACTION_VARIANTS,
    _aerosol_nodes,
    _droplet_nodes,
    _plate_nodes,
    crystal_impaction_fraction,
    droplet_impaction_fraction,
    impaction_radius_um,
)
from jcm.physics.aerosol.jam.wetdep.impaction import (
    IMPACT_SCALE_DEFAULT,
    MU_WATER_AIR_DEFAULT,
    bcscavcoef,
    build_impaction_table,
    table_log_coefficients,
)
from jcm.physics.aerosol.jam.wetdep.stratiform_fractions import (
    regime_fractions,
    strat_ice,
    strat_mix,
    strat_wat,
)
from jcm.physics.convection import record as convection_record
from jcm.physics.convection.tracer_transport import release_scavenged
from jcm.physics.physics_term import PhysicsTendency, PhysicsTerm

_EPS = 1.0e-30
# Physical floors for the re-injection budget's divisions. Values below
# these are dynamically negligible (a 1e-15 1/s removal rate is a ~30 Myr
# timescale; 1e-12 kg/m²/s is ~1e-4 mm/day), and a *physical* floor — not a
# tiny epsilon — keeps the guarded-division VJPs clear of the squared-
# underflow window in float32 (the double-where NaN class).
_RATE_FLOOR = 1.0e-15   # [1/s]
_FLUX_FLOOR = 1.0e-12   # [kg/m²/s]


@tree_math.struct
class WetDepParameters:
    """Tunable scavenging knobs (differentiable)."""

    incloud_scale: jnp.ndarray     # multiplies in-cloud removal (nucleation and impaction)
    sol_factb: jnp.ndarray         # below-cloud solubility factor [-]
    mu_water_air: jnp.ndarray      # water/air viscosity ratio, interception
    impact_scale: jnp.ndarray      # multiplies below-cloud inertial-impaction efficiency
    conv_scav_ratio: jnp.ndarray   # convective in-cloud scavenging ratio [-]
    conv_updraft_velocity: jnp.ndarray  # sets the convective precip footprint [m/s]
    # Per-mode (shape (n_modes,)) HAMMOZ mode-wise stratiform nucleation
    # fractions (#1080, ``wetdep.stratiform_fractions``), read by
    # ``WetScavenging(stratiform_nucleation="ham")`` (the default). Kept as
    # differentiable leaves, not the static lookup table's plain floats, so a
    # gradient can reach them. Empty by default — exactly
    # ``ConvTransportParameters.csr_conv``'s pattern: "the term's own
    # fractions", filled in by ``WetScavenging.__init__`` from whichever
    # population (``spec``) it is actually composed with (MAM4 or M7 alike),
    # which is what lets a field-override mapping apply to this default
    # before the population is known, and keeps every pre-#1080 direct
    # ``WetDepParameters(...)`` call site working unchanged.
    csr_strat_wat: jnp.ndarray = dataclasses.field(
        default_factory=lambda: jnp.asarray(()))
    csr_strat_mix: jnp.ndarray = dataclasses.field(
        default_factory=lambda: jnp.asarray(()))
    csr_strat_ice: jnp.ndarray = dataclasses.field(
        default_factory=lambda: jnp.asarray(()))

    @classmethod
    def default(cls, spec: ModalAerosolSpec | None = None) -> "WetDepParameters":
        # sol_factb: CAM's ``sol_factb_interstitial`` namelist default —
        # only the soluble part of interstitial aerosol is collected by
        # falling precip. CAM's un-set fallback is the mass-weighted
        # hygroscopicity of the mode, which every supported CAM
        # configuration overrides with this scalar.
        # mu_water_air / impact_scale: the two knobs on the Slinn collection
        # integral itself (interception viscosity ratio; inertial-impaction
        # efficiency). Defaults are CAM as written, so they are inert until
        # tuned; the knob-dependent part of the table is rebuilt per step.
        # conv_scav_ratio: fraction of soluble aerosol removed with the
        # condensate-to-precip conversion (HAMMOZ soluble-mode value).
        # conv_updraft_velocity: HAMMOZ's assumed in-cloud updraft speed;
        # the updraft mass flux divided by ρ·w_u is the updraft area, the
        # fraction of the box the convective precipitation falls through
        # (``conv_precip_cover``).
        # csr_strat_*: HAMMOZ's mode-wise stratiform fractions (#1080),
        # built from ``spec.modes`` if given, else left empty for
        # ``WetScavenging.__init__`` to fill in from its own ``spec``.
        return cls(
            incloud_scale=jnp.asarray(1.0),
            sol_factb=jnp.asarray(0.1),
            mu_water_air=jnp.asarray(MU_WATER_AIR_DEFAULT),
            impact_scale=jnp.asarray(IMPACT_SCALE_DEFAULT),
            conv_scav_ratio=jnp.asarray(0.99),
            conv_updraft_velocity=jnp.asarray(CONV_UPDRAFT_VELOCITY_DEFAULT),
            csr_strat_wat=jnp.asarray(
                [strat_wat(m.short) for m in spec.modes]
                if spec is not None else ()),
            csr_strat_mix=jnp.asarray(
                [strat_mix(m.short) for m in spec.modes]
                if spec is not None else ()),
            csr_strat_ice=jnp.asarray(
                [strat_ice(m.short) for m in spec.modes]
                if spec is not None else ()),
        )


#: HAMMOZ ``prep_wetdep_hydro``'s pool floor (``zmin = 1e-10``). The
#: scavenged fractions divide by the pool floored at it, and the ice share
#: ``pice`` switches to the formation-ledger split below it.
_LEDGER_POOL_MIN = 1.0e-10
#: Cap on a per-step scavenged fraction before converting it to an
#: equivalent decay rate via -log1p(-f)/dt: keeps the rate finite (~14/dt)
#: while the batched ``1 - exp(-rate*dt)`` still removes >0.999999 of the
#: tracer in fully-converting cells.
_FRACTION_CAP = 1.0 - 1.0e-6


def incloud_scavenged_fractions(
    clouds, dt: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Per-step in-cloud scavenged fractions from the process-time ledger.

    The port of HAMMOZ ``prep_wetdep_hydro`` (mo_hammoz_wetdep.f90:405-440):

    * ``f_wat = clip((zmratepr + zmsnowacl)·dt / zmlwc, 0, 1)`` — the
      fraction of the in-cloud liquid pool converted to precipitation
      this step (rain formation plus droplets rimed onto falling snow),
    * ``f_ice = clip(zmrateps·dt / zmiwc, 0, 1)`` — same for ice into
      snow (including the sedimenting-ice carrier ECHAM-HAM seeds it
      with),
    * ``pice`` — the ice mass fraction of the in-cloud pool, splitting a
      phase-agnostic tracer between the two fractions.

    Both numerator and denominator are captured at process time (the
    denominator BEFORE formation depletes it), so each fraction is
    bounded by construction — no unbounded rate ratio, no reliance on a
    floor to be "accidentally correct" in near-empty cells.

    One documented deviation from HAMMOZ (#708): where the pool is below
    HAMMOZ's ``zmin``, HAMMOZ maps the fraction to 0 — missing the removal
    in exactly the cells the step fully converted to precipitation (the
    assembly zeroes zmlwc/zmiwc where the post-write-back cover fell below
    ``clc_min``). Here the pool is floored at ``zmin`` in the division
    instead, so an emptied pool's fraction is ``clip(formation / zmin, 0,
    1)``: a formation ledger of at least ``zmin`` means the droplets became
    rain, and everything they carried goes with them.

    The floor, rather than a test of the ledger against zero, keeps both
    fractions continuous in the pool and in the ledger. The ledger can be a
    rounding remainder (3e-26 kg/kg in an emptied cell). A ``formation > 0``
    test would make that remainder a fraction of 1, so whether a cell's
    whole cloud-borne store rains out or is released would turn on whether
    a remainder is exactly zero: a 1e-12 start perturbation flips such
    cells, and the flips dominate a 1-hour twin pair's global sulfate
    difference (#1221). Under the floor a remainder gives a fraction of
    order 1e-16.

    ``pice`` keeps HAMMOZ's ``zmin`` switches: it falls back to the
    formation-ledger split where the pool is below ``zmin`` and the
    formation above it (and ``phase_split`` to the grid-mean condensate
    split where neither is). So the removal a phase-agnostic tracer sees,
    which ``pice`` weights between ``f_wat`` and ``f_ice``, can still
    switch where an emptied pool's formation crosses ``zmin``. That
    threshold sits at 1e-10, which a rounding remainder does not reach.
    """
    il = jnp.maximum(clouds.incloud_liquid, 0.0)
    ii = jnp.maximum(clouds.incloud_ice, 0.0)
    form_wat = jnp.maximum(
        clouds.incloud_rain_formation + clouds.incloud_riming, 0.0) * dt
    form_ice = jnp.maximum(clouds.incloud_snow_formation, 0.0) * dt

    f_wat = jnp.clip(form_wat / jnp.maximum(il, _LEDGER_POOL_MIN), 0.0, 1.0)
    f_ice = jnp.clip(form_ice / jnp.maximum(ii, _LEDGER_POOL_MIN), 0.0, 1.0)

    pool = il + ii
    form = form_wat + form_ice
    pice = jnp.where(
        pool > _LEDGER_POOL_MIN,
        ii / jnp.maximum(pool, _LEDGER_POOL_MIN),
        jnp.where(
            form > _LEDGER_POOL_MIN,
            form_ice / jnp.maximum(form, _LEDGER_POOL_MIN),
            0.0,
        ),
    )
    return f_wat, f_ice, pice


#: In-ice number fractions at or below this take a zero mass share, and at or
#: above ``1 - _ICE_SHARE_EDGE_HI`` a full one: the probit diverges at 0 and 1.
#: At 1e-12 the HAM mass share of a σ = 1.8 mode is ~1e-7, so the cut is below
#: anything the exchange or the removal can resolve.
_ICE_SHARE_EDGE_LO = 1.0e-12
_ICE_SHARE_EDGE_HI = 1.0e-6

#: Number mixing ratio [1/kg] below which a mode holds no particles to put in
#: the ice (a physical floor, far below any real population, for the f32 VJP of
#: the division). ``post_microphysics_icnc`` subtracts the same amount from the
#: crystal number to clear rounding remainders.
_NUMBER_FLOOR = 1.0e-3


def ice_phase_fractions(spec: ModalAerosolSpec, number, icnc):
    """Per-mode share of the in-cloud aerosol inside ice crystals (HAM rule).

    The port of ECHAM-HAM ``mo_ham_wetdep.f90::ic_scav_nuc`` for the ice phase
    (``nwetdep = 3``): every crystal holds one aerosol particle, and the
    crystals are filled from the largest activatable mode down. The number
    share of mode ``m`` is

        f_n(m) = clip((ICNC − Σ_{modes larger than m} N) / N_m, 0, 1),

    and the particles in the ice are the largest of the mode: the mass share
    is the log-normal mass tail beyond the radius whose number tail is
    ``f_n``, ``Φ(Φ⁻¹(f_n) + 3 ln σ)`` — the radius-free form of HAM's
    ``ham_m7_invertlogtail``/``ham_m7_logtail`` pair. Modes that cannot
    activate (HAM's insoluble modes) take none.

    Args:
        spec: the modal population.
        number: per-mode total number mixing ratio [1/kg] (interstitial plus,
            with an explicit phase, cloud-borne), ordered like ``spec.modes``.
        icnc: in-cloud ice crystal number [1/kg].

    Returns:
        ``(f_number, f_mass)``: per-mode lists like ``number``.

    """
    order = sorted(
        (i for i, m in enumerate(spec.modes) if m.can_activate),
        key=lambda i: spec.modes[i].dgnum, reverse=True,
    )
    zeros = jnp.zeros_like(icnc)
    f_number = [zeros for _ in spec.modes]
    f_mass = [zeros for _ in spec.modes]
    remaining = jnp.maximum(icnc, 0.0)
    for i in order:
        n = jnp.maximum(number[i], 0.0)
        has = n > _NUMBER_FLOOR
        f = jnp.where(has, jnp.clip(remaining / jnp.where(has, n, 1.0),
                                    0.0, 1.0), 0.0)
        remaining = jnp.maximum(remaining - n, 0.0)
        inner = (f > _ICE_SHARE_EDGE_LO) & (f < 1.0 - _ICE_SHARE_EDGE_HI)
        f_safe = jnp.where(inner, f, 0.5)
        shift = 3.0 * math.log(spec.modes[i].geom_std_dev)
        tail = ndtr(ndtri(f_safe) + shift)
        f_number[i] = f
        f_mass[i] = jnp.where(inner, tail, jnp.where(f >= 0.5, 1.0, 0.0))
    return f_number, f_mass


def post_microphysics_icnc(state, diagnostics, dt):
    """In-cloud ice crystal number [1/kg] as the cloud microphysics leaves it.

    The two-moment scheme's ``qni`` tracer (ECHAM's ``idt_icnc``, in-cloud
    crystals per kg of air) advanced by the tendency the terms upstream of
    the caller have accumulated this step — the ``t+dt`` value HAM's wet
    deposition reads after the cloud microphysics. Only the two-moment
    scheme carries crystal numbers, and neither the ice share of the
    in-cloud aerosol nor the crystals' impaction can be formed without
    them, so a host without ``qni`` is refused rather than read as
    crystal-free (the ECHAM factory already requires ``cloud_scheme='2m'``
    for JAM). A structural probe with no tracers seeded returns zeros.

    The number is reduced by ``_NUMBER_FLOOR`` (1e-3 per kg) and clipped at
    zero. Where the two-moment scheme removes all the ice, ``qni + dt·dqni``
    leaves a rounding remainder (1.5e-11 per kg was measured) rather than 0,
    and in a cell with almost no in-cloud aerosol partition the remainder
    alone decides which phase's scavenged fraction applies to the whole
    reservoir (#1221). Subtracting the floor maps any remainder to exactly
    zero while staying continuous; zeroing below the floor instead would
    move the jump to 1e-3 per kg rather than remove it. A real crystal
    population is many orders of magnitude larger, so the shift is
    negligible there.
    """
    qni = state.tracers.get("qni")
    if qni is None and not state.tracers:
        return jnp.zeros_like(state.temperature)
    if qni is None:
        raise ValueError(
            "JAM's in-cloud aerosol split and in-cloud impaction need the "
            "two-moment cloud scheme's ice crystal number (tracer 'qni'): "
            "the ice share is HAM's one-particle-per-crystal rule and the "
            "crystals collect aerosol by impaction. Compose JAM with "
            "cloud_scheme='2m'."
        )
    run = diagnostics.get("_tendency_run")
    dqni = None if run is None else run.get("tracers", {}).get("qni")
    if dqni is not None:
        qni = qni + dt * dqni
    return jnp.maximum(qni - _NUMBER_FLOOR, 0.0)


def incloud_effective_radii(state, diagnostics):
    """``(reffl, reffi)``: the 2M scheme's in-cloud droplet and crystal radii [um].

    ECHAM's ``mo_activ`` ``REFFL``/``REFFI`` streams, which HAM's in-cloud
    impaction reads: the two-moment microphysics' own effective radii of the
    condensate it leaves (``preffl``/``preffi``), 0 where a level holds no
    liquid or ice cloud. They are not the radii the radiation used
    (``clouds.r_eff_*``), which come from the step-start condensate by the
    radiation's own laws and are held between radiation steps. Only the
    two-moment scheme publishes them, so a host without them is refused
    rather than read as cloud-free; a structural probe with no tracers
    seeded returns zeros.
    """
    reffl = diagnostics.get("reffl")
    reffi = diagnostics.get("reffi")
    if reffl is not None and reffi is not None:
        return reffl, reffi
    if not state.tracers:
        zeros = jnp.zeros_like(state.temperature)
        return zeros, zeros
    raise ValueError(
        "JAM's in-cloud impaction scavenging needs the two-moment cloud "
        "scheme's in-cloud effective radii (diagnostics 'reffl' and "
        "'reffi'), which only Lohmann2MMicrophysics publishes. Compose JAM "
        "with cloud_scheme='2m', or build WetScavenging with "
        "incloud_impaction='none'."
    )


def phase_split(clouds, dt):
    """``(f_wat, f_ice, p_ice)``: HAM's in-cloud scavenged fractions and phase split.

    ``incloud_scavenged_fractions`` from the process-time ledger. Where that
    ledger holds neither a pool nor a formation (a cell the microphysics left
    covered but recorded no in-cloud condensate for), the ice share is taken
    from the cloud scheme's grid-mean condensate ``qi / (qc + qi)`` instead of
    defaulting to all-liquid, so an ice cloud is never read as a droplet cloud.
    """
    f_wat, f_ice, pice = incloud_scavenged_fractions(clouds, dt)
    pool = jnp.maximum(clouds.incloud_liquid, 0.0) + jnp.maximum(
        clouds.incloud_ice, 0.0)
    form = dt * (
        jnp.maximum(clouds.incloud_rain_formation + clouds.incloud_riming, 0.0)
        + jnp.maximum(clouds.incloud_snow_formation, 0.0))
    ledger = (pool > _LEDGER_POOL_MIN) | (form > _LEDGER_POOL_MIN)
    qc = jnp.maximum(clouds.qc, 0.0)
    qi = jnp.maximum(clouds.qi, 0.0)
    cond = qc + qi
    has_cond = cond > _LEDGER_POOL_MIN
    pice_cond = jnp.where(has_cond, qi / jnp.where(has_cond, cond, 1.0), 0.0)
    return f_wat, f_ice, jnp.where(ledger, pice, pice_cond)


def fraction_to_rate(fraction: jnp.ndarray, dt: jnp.ndarray) -> jnp.ndarray:
    """Equivalent first-order decay rate removing ``fraction`` over ``dt``.

    The batched scavenging update applies ``1 - exp(-rate·dt)``, so the
    exact inverse is ``-log1p(-f)/dt``; the cap keeps it finite at f = 1
    (fully-converting cells) while still removing >0.999999 of the tracer.
    """
    f = jnp.clip(fraction, 0.0, _FRACTION_CAP)
    return -jnp.log1p(-f) / dt


def below_cloud_rate(
    precip_flux: jnp.ndarray,  # (nlev, ncols) precip falling through [kg/m²/s]
    scav_coef: jnp.ndarray,    # Slinn impaction coefficient [1/mm]
    params: WetDepParameters,
) -> jnp.ndarray:
    """Below-cloud impaction scavenging rate [1/s].

    CAM ``wetdepa_v2``'s below-cloud term reduces to
    ``Λ = sol_factb · Λ₁(D_wet) · R``: the swept volume ``cldv`` cancels
    against the in-precip-area rain rate inside ``odds``, so it acts on the
    whole grid-mean interstitial tracer with no cloud weighting. ``Λ₁`` is
    the Slinn collection-efficiency integral over the raindrop and aerosol
    size distributions (``impaction.bcscavcoef``, per moment) in 1/mm, and
    ``R`` the precipitation flux in kg/m²/s ≡ mm/s. Slinn's efficiency is
    capped at 1, so ``Λ₁`` saturates at the rain's geometric sweep-out rate
    rather than growing without bound with particle size.

    ``precip_flux`` is the local flux entering each layer from above —
    a per-level profile for both the stratiform and convective carriers.
    """
    return params.sol_factb * scav_coef * jnp.maximum(precip_flux, 0.0)


#: HAMMOZ ``prep_wetdep_hydro``'s assumed in-cloud updraft velocity
#: (``zwu = 2.0`` m/s, mo_hammoz_wetdep.f90:410): the updraft mass flux
#: divided by ``ρ·w_u`` is the updraft area, which HAMMOZ takes as the
#: fraction of the grid box the convective precipitation falls through.
CONV_UPDRAFT_VELOCITY_DEFAULT = 2.0


def conv_precip_cover(
    mass_flux_up: jnp.ndarray,   # (nlev, *horiz) updraft flux at each layer's top [kg/m²/s]
    ktype: jnp.ndarray,          # (*horiz) convection type (3 = mid-level)
    layer_mass: jnp.ndarray,     # (nlev, *horiz) ρ·Δz [kg/m²]
    air_density: jnp.ndarray,    # (nlev, *horiz) [kg/m³]
    updraft_velocity: jnp.ndarray,  # [m/s]
) -> jnp.ndarray:
    """Fraction of the grid box the convective precipitation falls through.

    HAMMOZ ``mo_hammoz_wetdep.f90::prep_wetdep_hydro`` takes the updraft
    area as the precipitating fraction of the box for the convective wet
    deposition call, estimating it from the mass flux with a prescribed
    updraft velocity: ``zclceff = pmfu / (zwu·prhou)``. The mass flux it
    sees is the one ECHAM ``cuflx`` hands to ``cuflx_subm``: the plume's
    own profile through the cloud and, below the cloud base, a linear
    decrease in pressure from the cloud-base value to zero at the surface
    (``pmfu(jk) = pmfu(kcbot)·zzp``, ``zzp = (p_s − p_half(jk)) /
    (p_s − p_half(kcbot))``, squared for mid-level convection;
    mo_cufluxdts.f90:233-239) — the updraft draws its air from the whole
    sub-cloud layer, so the shaft below the base keeps its footprint and
    tapers to the surface. ``ConvectionData.mass_flux_up`` already carries
    that taper (the Tiedtke term publishes the flux its ledger uses), so
    the shared helper's reconstruction of it from the layer masses —
    ``p_s − p_half(k) = g·Σ_{j≥k} m_j`` below the lowest interface with a
    non-zero flux — is then a no-op; it keeps a plume-only profile correct
    too. Levels are top-first. With the JAM chain composed (ECHAM's
    ``lham``), the convection scheme's sub-cloud rain evaporation uses this
    same area as its footprint.

    One documented deviation: HAMMOZ divides by the UPDRAFT density
    ``zrhou = p/(rd·ptu)`` (mo_cufluxdts.f90:406-407); ``ConvectionData``
    publishes no updraft temperature, so the environment density stands
    in. ``f_cu`` is therefore low by ``(T_u − T_env)/T_env`` — a few K over
    ~280 K in the plume core, under 2 % — against an assumed ``w_u`` that is
    itself the dominant uncertainty of the estimate.

    The area itself is computed by the shared
    :func:`~jcm.physics.convection.tiedtke_nordeng.flux_tendencies.updraft_area_cover`
    — the single implementation the convection scheme's own sub-cloud rain
    evaporation also uses (jax-gcm#812) — so the wet-deposition and
    evaporation footprints cannot drift apart. That helper floors the
    velocity at a physical 0.01 m/s so the division stays clear of the
    float32 squared-underflow window when the differentiable ``w_u`` is
    driven towards zero (see the ``_RATE_FLOOR`` note above).

    Clipped to [0, 1] here: HAMMOZ does not clip, but an updraft area above
    the whole box is a closure artefact, not a cover. (The evaporation
    caller keeps the raw area, as ``cuflx`` does.)
    """
    from jcm.physics.convection.tiedtke_nordeng.flux_tendencies import (
        updraft_area_cover,
    )
    # HAMMOZ uses the environment density as a stand-in for ``zrhou``; the
    # taper weight is the layer air mass (the 10 m ``layer_thickness`` floor
    # never binds on the supported level sets, so it equals ECHAM's Δp
    # ratio). The shared helper does not clip; a cover fraction is [0, 1].
    return jnp.clip(
        updraft_area_cover(
            mass_flux_up, air_density, ktype, layer_mass, updraft_velocity,
        ),
        0.0, 1.0,
    )


def conv_below_cloud_rate(
    precip_flux: jnp.ndarray,   # (nlev, *horiz) convective precip entering [kg/m²/s]
    precip_cover: jnp.ndarray,  # (nlev, *horiz) fraction of the box it falls through
    scav_coef: jnp.ndarray,     # Slinn impaction coefficient [1/mm]
    params: WetDepParameters,
    dt: jnp.ndarray,
) -> jnp.ndarray:
    """Convective below-cloud impaction as an equivalent decay rate [1/s].

    HAMMOZ ``ham_wetdep`` (mo_ham_wetdep.f90:434-437) removes
    ``q_ambient · pclc · (1 − exp(−Λ·Δt))`` from a layer: the exponential
    removal happens inside the precipitating fraction ``pclc`` of the box
    and nowhere else, so a step can take at most that fraction of the
    layer's aerosol, and ``Λ`` is looked up at the grid-mean flux itself
    (``bc_rain`` feeds ``pfrain`` straight into the coefficient). For the
    convective carrier ``pclc`` is the updraft area (``conv_precip_cover``,
    jax-gcm#781). Returned as the first-order rate that removes exactly that
    fraction over ``Δt``, so it composes with the other pathways in the
    batched exponential update; for ``Λ·Δt ≪ 1`` it is ``cover · Λ``.

    This is HAMMOZ's form, not CAM's: ``wetdepa_v2`` rescales the rain rate
    to the precipitating area so the area cancels (``below_cloud_rate``,
    kept for the stratiform carrier). The two references differ by the
    factor ``cover`` for the convective carrier; see
    ``docs/source/design/jam_aerosol_removal.md``.
    """
    removed = -jnp.expm1(-below_cloud_rate(precip_flux, scav_coef, params) * dt)
    return fraction_to_rate(precip_cover * removed, dt)


def conv_in_cloud_rate(
    precip_formation: jnp.ndarray,  # (nlev, *horiz) updraft precip gen [kg/m²/s]
    conv_condensate: jnp.ndarray,   # (nlev, *horiz) in-updraft qc+qi [kg/kg]
    air_density: jnp.ndarray,
    layer_thickness: jnp.ndarray,
    params: WetDepParameters,
) -> jnp.ndarray:
    """Convective in-cloud (nucleation) scavenging rate [1/s].

    The convective mirror of the stratiform in-cloud pathway: scavenging
    ratio × (local
    condensate→precip conversion rate / in-updraft condensate), with the
    per-layer formation flux converted to a mixing-ratio rate by ρ·Δz.
    Zero wherever the updraft carries no condensate.
    """
    local_form = jnp.maximum(precip_formation, 0.0) / (
        air_density * layer_thickness
    )
    qcond = jnp.maximum(conv_condensate, _EPS)
    rate = params.conv_scav_ratio * local_form / qcond
    return jnp.where(conv_condensate > 1.0e-12, rate, 0.0)


def reinjection_budget(
    scavenged_below: jnp.ndarray,   # (K, nlev, ncols) impaction removal [kg/m²/s]
    scavenged_formed: jnp.ndarray,  # (K, nlev, ncols) in-cloud removal [kg/m²/s]
    evap_fraction: jnp.ndarray,     # (nlev, ncols) incoming-precip fraction evaporating
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Aerosol-in-precip ledger: re-injected flux per layer + surface flux.

    Integrates the scavenged-aerosol flux top to bottom, honouring the
    cloud schemes' own flux ordering (evaporation is capped by the
    INCOMING precip, formation is added after): aerosol impacted out by
    the falling precip within a layer (``scavenged_below``) joins the
    incoming carrier BEFORE the release — a fully-evaporating virga layer
    releases it rather than surface-depositing it through dry air — while
    aerosol scavenged into precip NEWLY FORMED in the layer
    (``scavenged_formed``) joins AFTER, because the incoming carrier's
    evaporation cannot touch precip that is only now forming and heading
    down. Returns ``(reinjected, surface_flux)`` with ``reinjected``
    shaped like the inputs and ``surface_flux`` ``(K, ncols)``, satisfying
    column conservation
    ``sum_k(scavenged_below + scavenged_formed - reinjected) =
    surface_flux`` exactly.
    """
    def step(carried, xs):
        s_below_k, s_form_k, e_k = xs        # (K, ncols) x2, (ncols,)
        incoming = carried + s_below_k
        released = incoming * e_k[jnp.newaxis, :]
        carried = incoming - released + s_form_k
        return carried, released

    k, nlev, ncols = scavenged_below.shape
    unroll = nlev if (jax.default_backend() == "mps" and nlev <= 96) else 1
    surface, released = jax.lax.scan(
        step,
        jnp.zeros((k, ncols), scavenged_below.dtype),
        (
            jnp.moveaxis(scavenged_below, 1, 0),
            jnp.moveaxis(scavenged_formed, 1, 0),
            evap_fraction,
        ),
        unroll=unroll,
    )
    return jnp.moveaxis(released, 0, 1), surface


class WetScavenging(PhysicsTerm):
    """In-cloud + below-cloud scavenging with re-evaporation re-injection."""

    name: ClassVar[str] = "jam_wet_deposition"
    category: ClassVar[str] = "aerosol_wetdep"
    requires: ClassVar[tuple[str, ...]] = (
        "_jam_state", "activated_fraction", "clouds",
        "air_density", "layer_thickness",
    )
    provides: ClassVar[tuple[str, ...]] = ()
    # All three are same-step (this term runs in the post-cloud block,
    # downstream of their producers in the default ``echam_physics``
    # order) but composition-OPTIONAL, each with a documented fallback:
    # ``"convection"`` degrades to zero convective precip (module
    # docstring) so the term still composes without a convection scheme;
    # ``"_jam_activation"`` (``ArgActivation``) and ``"_conv_scav_flux"``
    # (``ConvectiveTracerTransport``, published unconditionally when that
    # term IS composed) are read defensively for configurations that
    # compose JAM without one of those two. ``LIQUID_SHARE_KEY`` is written
    # by ``CloudBorneExchange`` immediately before this term in the
    # post-cloud block, only when the population prognoses a cloud-borne
    # phase (jax-gcm#673). The HAM schemes' stratiform inputs
    # (``precip_cover``/``pfrain``/``pfsnow``, and ``activated_cdnc`` for
    # ``nucleation_activation="ham_arg"``) are read only by the
    # configurations that need them; ``__init__`` adds each to the
    # instance's ``requires``, so ``_validate_ordering`` enforces them there.
    optional_requires: ClassVar[tuple[str, ...]] = (
        "convection", "_jam_activation", "_conv_scav_flux", LIQUID_SHARE_KEY,
        "precip_cover", "pfrain", "pfsnow", "activated_cdnc",
    )

    def __init__(
        self,
        params: WetDepParameters | None = None,
        *,
        spec: ModalAerosolSpec | None = None,
        in_plume_convective: bool = False,
        incloud_impaction: str = "ham",
        scheme: str = "jcm",
        nucleation_activation: str = "ham_arg",
        below_cloud_lookup: str = "ham",
        stratiform_nucleation: str = "ham",
    ):
        """Hold params and the population.

        ``in_plume_convective``: the composed ``ConvectiveTracerTransport``
        scavenges soluble aerosol inside the updraft (jax-gcm#621), so
        this term drops its own environment-profile convective in-cloud
        pathway (``conv_in_cloud_rate``) to avoid double counting —
        keeping convective below-cloud washout, which is a distinct
        (impaction) pathway — and folds the transport term's published
        surface fluxes into the AeroCom ``wet_*`` ledger.

        The stratiform in-cloud pathways read the cloud scheme's
        process-time scavenging ledger from ``CloudData``
        (``incloud_scavenged_fractions`` — the HAMMOZ ``cloud_subm``
        interface), so this term requires a cloud scheme that publishes
        it; the physics factory enforces that at compose time.

        ``incloud_impaction`` selects the in-cloud impaction scavenging of
        interstitial aerosol by droplets and ice crystals (ECHAM-HAM's
        ``ic_scav_imp``, see ``wetdep.incloud_impaction``): ``"ham"`` (the
        default, with the three r7492 table-lookup defects corrected),
        ``"ham_r7492"`` (the compiled r7492 lookup, for like-for-like
        comparison with ECHAM-HAM), or ``"none"`` (no in-cloud impaction, as
        in CAM, whose interstitial in-cloud solubility factor is zero). Any
        but ``"none"`` reads the 2M scheme's effective radii, so the term
        then requires ``reffl``/``reffi``.

        ``scheme`` selects the stratiform below-cloud and in-cloud nucleation
        pathways (#1017); in-cloud impaction is ``incloud_impaction``'s under
        every scheme, and the convective pathways are the same under all:

        - ``"jcm"`` (default): CAM's Slinn below-cloud impaction
          (``impaction.py``), and nucleation scavenging by ARG's activated
          fractions in the liquid part of the cloud and HAM's
          one-particle-per-crystal share in the ice part.
        - ``"ham_below_cloud"``: ECHAM-HAM's Croft below-cloud tables
          (``wetdep.ham_below_cloud``) in place of the Slinn pathway, with
          the ``"jcm"`` in-cloud treatment: a below-cloud ablation.
        - ``"ham"``: the Croft below-cloud tables plus HAM's own nucleation
          scavenging ``ic_scav_nuc`` (``wetdep.ham_nucleation``), which
          inverts each activating mode's lognormal tail at the radius that
          reproduces the step's droplet (water) or crystal (ice) number.
          Per phase the in-cloud fraction is ``get_icscavfrac``'s
          ``min(nucleation + impaction, 1)``, so with the default
          ``incloud_impaction="ham"`` this is HAM's full ``nwetdep = 3``.

        HAM's below-cloud removal acts only inside the precipitating fraction
        of the box, so both HAM schemes need the cloud scheme to publish
        ``"precip_cover"``, ``"pfrain"`` and ``"pfsnow"``
        (``Lohmann2MMicrophysics.configure_wetdep_hydro_diagnostics``, which
        ``echam_physics`` turns on with them). CAM's form needs no cover: its
        swept-volume cancellation makes the cloud weighting a no-op (see
        ``below_cloud_rate``). ``below_cloud_lookup`` selects the Croft rain
        lookup: ``"ham"`` (default) corrects r7492's swapped interpolation
        corners and its zero rate below the first rain-rate node,
        ``"ham_r7492"`` reproduces the compiled ``bc_rain``
        (``wetdep.ham_below_cloud``).

        ``"ham"`` also needs an M7-shaped ``spec`` with HAM's activating modes
        ``ks``/``as``/``cs`` (``ic_scav_nuc``'s mode gate,
        ``mo_ham_wetdep.f90:707-710``); any other population raises rather
        than run with nucleation scavenging silently off. For the same reason
        it refuses an explicit cloud-borne phase: there the in-droplet and
        in-crystal aerosol is the cloud-borne tracers', filled by
        ``CloudBorneExchange`` instead of ``ic_scav_nuc``. M7 has no such
        phase (``echam_physics(jam_cloud_borne=False)``).

        ``nucleation_activation`` is HAM's ``ncd_activ``: the activation
        scheme ``ic_scav_nuc`` takes its critical radius and per-mode fraction
        from, ``"ham_arg"`` (dry radius; needs ``activated_cdnc``) or
        ``"ham_lin_leaitch"`` (wet radius). It is read for ``scheme="ham"``
        only and must match the composed activation term
        (``jam_aerosol_physics`` checks that). CAM's ARG is not one of
        ``ncd_activ``'s options: ``ic_scav_nuc``'s ``na`` and ``frac(kmod)``
        are the diagnostics HAM's own activation schemes set
        (``mo_ham_activ.f90:409-416``). ``ic_scav_imp`` reads the wet radius
        under either.

        ``stratiform_nucleation`` selects the WEIGHT applied to ``f_wat``/
        ``f_ice`` (the per-step liquid/ice condensate->precip conversion)
        for stratiform nucleation scavenging of the droplet/crystal-resident
        aerosol under ``scheme="jcm"`` — both the explicit cloud-borne
        reservoir (``spec.cloud_borne``) and the implicit activated-fraction
        treatment used without one (#1080, see ``wetdep.stratiform_fractions``):
        ``"ham"`` (the default) is ECHAM-HAM's mode-wise, temperature-regime
        fraction table (``mo_ham_wetdep.f90::get_icscavfrac``
        ``kscavICtype=2``) read from ``params.csr_strat_{wat,mix,ice}``;
        ``"activated_fraction"`` is the pre-#1080 behaviour — the explicit
        reservoir rains out at the bare condensate conversion rate (weight
        1) and the implicit path weights by ARG's own per-mode activated
        number/mass fraction instead of a fixed table. The two are
        bit-for-bit identical on every OTHER pathway (impaction, below-cloud,
        convective, re-injection). Inert under ``scheme="ham"``, which
        already runs HAM's own size-dependent ``ic_scav_nuc``
        (``kscavICtype=3``) in place of both.
        """
        if incloud_impaction not in (*INCLOUD_IMPACTION_VARIANTS, "none"):
            raise ValueError(
                f"incloud_impaction={incloud_impaction!r}: choose one of "
                f"{(*INCLOUD_IMPACTION_VARIANTS, 'none')}."
            )
        if scheme not in ("jcm", "ham_below_cloud", "ham"):
            raise ValueError(
                "scheme must be 'jcm', 'ham_below_cloud' or 'ham', "
                f"got {scheme!r}")
        if nucleation_activation not in ("ham_arg", "ham_lin_leaitch"):
            raise ValueError(
                "nucleation_activation must be 'ham_arg' or 'ham_lin_leaitch', "
                f"got {nucleation_activation!r}")
        if below_cloud_lookup not in BELOW_CLOUD_VARIANTS:
            raise ValueError(
                f"below_cloud_lookup={below_cloud_lookup!r}: choose one of "
                f"{BELOW_CLOUD_VARIANTS}.")
        if stratiform_nucleation not in ("ham", "activated_fraction"):
            raise ValueError(
                f"stratiform_nucleation={stratiform_nucleation!r}: choose "
                "one of ('ham', 'activated_fraction')."
            )
        self.scheme = scheme
        self._below_cloud_lookup = below_cloud_lookup
        self._nucleation_activation = nucleation_activation
        self._stratiform_nucleation = stratiform_nucleation
        # Loaded here, outside any trace: a table memoized on first use inside
        # a traced call would cache tracers and leak them into a later trace.
        self._croft_tables = (
            load_croft_tables() if scheme in ("ham_below_cloud", "ham") else None
        )
        self._in_plume_convective = in_plume_convective
        self._incloud_impaction = incloud_impaction
        self._spec = spec or MAM4_SPEC
        if params is None:
            # Build the csr_strat_* table from THIS population only when
            # the "ham" weighting will actually read it (#1080's default):
            # ``WetDepParameters.default(spec=...)`` looks up every mode's
            # short code in ``HAM_CSR_STRAT`` and raises ``KeyError`` for an
            # unmapped one, which must not stop a custom/out-of-tree
            # population from constructing under "activated_fraction" — the
            # pre-#1080 alternative that never reads csr_strat_* at all.
            # Under "ham" an unmapped mode SHOULD still fail here, with
            # ``stratiform_fractions._lookup``'s own readable message
            # naming the offending short code. The M7 ``scheme="ham"``
            # path never reads csr_strat_* either (it carries HAM's own
            # ``ic_scav_nuc``), so it gets the bare defaults too, as the
            # explicit-``params`` branch below already assumes.
            reads_table = stratiform_nucleation == "ham" and scheme != "ham"
            params = WetDepParameters.default(
                spec=self._spec if reads_table else None)
        elif stratiform_nucleation == "ham" and scheme != "ham":
            # The mode-wise table is indexed by ``self._spec.modes``.
            # ``jnp.shape(...) == (0,)`` is ``ConvTransportParameters.
            # csr_conv``'s exact pattern: an explicit ``params`` whose
            # csr_strat_* were left empty (a field-override mapping applied
            # to ``WetDepParameters.default()`` before the population was
            # known, e.g. through ``echam_physics(wetdep={...})``) is filled
            # in from THIS population now; any other length must already
            # match it, or fail here — at construction time, where the
            # mismatch is obvious — rather than silently index past the
            # array under jit. Each of the three fields is checked and
            # filled INDEPENDENTLY (not as a set): a partial field-override
            # mapping such as ``echam_physics(wetdep={"csr_strat_wat":
            # [...]})`` legitimately leaves the other two empty, and that
            # must fill them rather than raise. ``scheme="ham"`` never
            # reads this weight (see the docstring above), so a mismatch
            # there is harmless and not checked.
            n_modes = len(self._spec.modes)
            lookups = {
                "csr_strat_wat": strat_wat,
                "csr_strat_mix": strat_mix,
                "csr_strat_ice": strat_ice,
            }
            fills = {}
            for field_name, lookup in lookups.items():
                shape = jnp.shape(getattr(params, field_name))
                if shape == (0,):
                    fills[field_name] = jnp.asarray(
                        [lookup(m.short) for m in self._spec.modes])
                elif shape != (n_modes,):
                    raise ValueError(
                        f"stratiform_nucleation='ham' needs params.{field_name}"
                        f" sized to this {n_modes}-mode population (or left"
                        f" empty, to be filled from it): got shape {shape}."
                        " Pass params=WetDepParameters.default(spec=spec)"
                        f" (or your own matching-length {field_name}), or use"
                        " stratiform_nucleation='activated_fraction'."
                    )
            if fills:
                params = dataclasses.replace(params, **fills)
        self.params = nnx.Param(params)
        if scheme == "ham":
            missing = {"ks", "as", "cs"} - {m.short for m in self._spec.modes}
            if missing:
                raise ValueError(
                    "scheme='ham' requires an M7-shaped population with "
                    "HAM's own activating modes 'ks', 'as', 'cs' "
                    f"(mo_ham_wetdep.f90:707-710); this population is "
                    f"missing {sorted(missing)}. Pass an M7 population "
                    "(e.g. microphysics.m7_data.M7_SPEC) as ``spec``, or "
                    "use scheme='ham_below_cloud' (below-cloud only; no "
                    "mode-identity requirement) or the default "
                    "scheme='jcm' instead."
                )
            if self._spec.cloud_borne:
                raise ValueError(
                    "scheme='ham' scavenges by HAM's ic_scav_nuc, which acts on "
                    "an implicit population; this spec carries an explicit "
                    "cloud-borne phase, whose in-cloud aerosol "
                    "CloudBorneExchange fills instead. Compose without it "
                    "(echam_physics(jam_cloud_borne=False), M7's own setting).")
        # Per-mode Slinn impaction tables, built once here exactly as CAM
        # builds them in ``modal_aero_bcscavcoef_init`` (the 50x51 double
        # integral is far too costly to evaluate per cell per step). CAM
        # tabulates against the mode's first-species material density.
        self._impaction_tables = tuple(
            build_impaction_table(
                mode.dgnum, mode.geom_std_dev,
                self._spec.species_props(mode.species[0]).density,
            )
            for mode in self._spec.modes
        )
        names_init: list[str] = []
        slots_init: list[int] = []
        roles_init: list[int] = []
        next_s = 0
        for mode in self._spec.modes:
            num_s = next_s
            next_s += 1
            n_nm = number_name(mode.short)
            names_init.append(n_nm)
            slots_init.append(num_s)
            mass_s = -1
            if mode.species:
                mass_s = next_s
                next_s += 1
                for sp in mode.species:
                    names_init.append(mass_name(sp, mode.short))
                    slots_init.append(mass_s)
            role_id = (
                3 if mode.short == "cs"
                else (2 if mode.short == "as" else (1 if mode.short == "ks" else 0))
            )
            roles_init.extend((role_id, num_s, mass_s))
        self._mps_names = tuple(names_init)
        self._mps_tracer_slots = tuple(slots_init)
        self._mps_mode_roles = tuple(roles_init)
        self._mps_n_slots = next_s
        self._mps_needed_tracers = tuple(dict.fromkeys((*names_init, "qni", "qnc")))
        name_to_idx = {nm: idx for idx, nm in enumerate(names_init)}
        self._mps_ks_as_cs_idx = (
            name_to_idx.get(number_name("ks"), -1),
            name_to_idx.get(number_name("as"), -1),
            name_to_idx.get(number_name("cs"), -1),
        )
        if carry_mode(self._spec):
            # In carry mode the store term must run upstream each step
            # (name-set fixing + vertical mixing); requiring its key makes
            # _validate_ordering enforce that, instead of apply_updates
            # silently seeding an unmixed, unmanaged dict.
            self.requires = (*self.requires, CARRY_KEY)
        if incloud_impaction != "none":
            self.requires = (*self.requires, "reffl", "reffi")
        if scheme in ("ham_below_cloud", "ham"):
            self.requires = (*self.requires, "precip_cover", "pfrain", "pfsnow")
        if scheme == "ham" and nucleation_activation == "ham_arg":
            self.requires = (*self.requires, "activated_cdnc")
        # The keys above depend on the configuration, so __call__ reads them
        # with ``diagnostics.get``: the class-level ``requires`` lists only
        # what every configuration reads, the class-level
        # ``optional_requires`` declares these for the static requires
        # audit, and ``_validate_ordering`` enforces these instance entries.

    _MPS_DIAG_KEYS: ClassVar[tuple[str, ...]] = (
        "_jam_state",
        "activated_fraction",
        "air_density",
        "layer_thickness",
        "_dt_seconds",
        "clouds",
        "convection",
        "_jam_activation",
        LIQUID_SHARE_KEY,
        "pfrain",
        "pfsnow",
        "precip_cover",
        "activated_cdnc",
        "reffl",
        "reffi",
        "_tendency_run",
        CARRY_KEY,
    )

    def _compute_slots(self, state, diagnostics):
        params = self.params.get_value()
        aer = diagnostics["_jam_state"]
        activated_fraction = diagnostics["activated_fraction"]
        air_density = diagnostics["air_density"]
        dz = diagnostics["layer_thickness"]
        dm = air_density * dz
        # Timestep for the implicit (exponential) scavenging update below.
        dt = diagnostics.get("_dt_seconds", 1800.0)

        clouds = diagnostics["clouds"]
        # Per-level stratiform process rates from the cloud scheme (#499):
        # the true local condensate→precip conversion and the falling-precip
        # evaporation. The carrier flux for impaction and the re-evap ledger
        # is rebuilt as the cumulative (formation − evaporation) integral of
        # those same rates rather than read from ``clouds.rain_flux +
        # snow_flux``: the schemes fold the sedimenting cloud-ice flux into
        # the frozen profile at interior levels, and that ice is not a
        # scavenging carrier (its sublimation is likewise excluded from
        # ``precip_evaporation_rate``), so using the profiles directly would
        # both drive impaction with a non-carrier flux and dilute the
        # re-evaporation fraction under cirrus. Melt only moves mass between
        # rain and snow, so the summed ledger is exact for the actual
        # precip; the floor guards accumulated round-off. Note the
        # ice-sedimentation flux that reaches the surface as snow therefore
        # carries no aerosol removal at all — a real missing sink, accepted
        # with the non-carrier stance.
        p_form = jnp.maximum(clouds.precip_formation_rate, 0.0)
        p_evap = jnp.maximum(clouds.precip_evaporation_rate, 0.0)
        strat_flux = jnp.maximum(
            jnp.cumsum((p_form - p_evap) * dm, axis=0), 0.0
        )
        flux_in = jnp.concatenate(
            [jnp.zeros_like(strat_flux[:1]), strat_flux[:-1]], axis=0
        )
        # Fraction of the precip entering a layer that evaporates within it,
        # guarded on a physical flux floor (see _FLUX_FLOOR note above).
        evap_fraction = jnp.where(
            flux_in > _FLUX_FLOOR,
            jnp.clip(p_evap * dm / jnp.maximum(flux_in, _FLUX_FLOOR), 0.0, 1.0),
            0.0,
        )

        # Convective precipitation (Tiedtke). Zero-precip fallback keeps the
        # term composable without a convection scheme (see module docstring).
        conv = diagnostics.get("convection")
        if conv is None:
            conv_flux_in = jnp.zeros_like(state.temperature)
            conv_cover = jnp.zeros_like(state.temperature)
            rate_conv_incloud = jnp.zeros_like(state.temperature)
            conv_evap_fraction = jnp.zeros_like(state.temperature)
        else:
            # Convective scavenging needs the plume's precipitation, cover
            # and condensate; a scheme that publishes only the surface flux
            # would have it silently switched off, so this refuses instead.
            convection_record.require_fields(
                conv,
                ("precip_evap_fraction", "precip_flux", "mass_flux_up",
                 "ktype", "qc_conv", "qi_conv")
                + (() if self._in_plume_convective else ("precip_formation",)),
                consumer="JAM wet deposition (convective scavenging)")
            # HAMMOZ ``prevap`` of the convective precipitation: the
            # convectively scavenged aerosol it carries returns to the
            # environment where it evaporates (below).
            conv_evap_fraction = conv.precip_evap_fraction
            # Local carrier flux for impaction — the convective precip
            # falling into this layer, as in ECHAM xtwetdep / CAM. It is
            # zero above the first precip-forming level, which is itself
            # the cloud-top confinement.
            conv_flux_in = conv.precip_flux
            # The fraction of the box that flux falls through: HAMMOZ's
            # updraft area (jax-gcm#781). The impaction below acts on the
            # grid-mean working copy, standing in for HAMMOZ's environment
            # value ``pxtenh``; the two differ by O(cover). ``dm`` is the
            # layer mass this term already integrates with; the taper is a
            # ratio of such masses, and the 10 m floor on layer_thickness
            # never binds on the supported level sets (65 m minimum on
            # L47/L95), so it equals the Δp ratio ECHAM uses.
            conv_cover = conv_precip_cover(
                conv.mass_flux_up, conv.ktype, dm, air_density,
                params.conv_updraft_velocity,
            )
            conv_condensate = conv.qc_conv + conv.qi_conv
            if self._in_plume_convective:
                # Retired here: the transport term removes inside the
                # ascent scan (see __init__ docstring).
                rate_conv_incloud = jnp.zeros_like(state.temperature)
            else:
                rate_conv_incloud = conv_in_cloud_rate(
                    conv.precip_formation, conv_condensate,
                    air_density, dz, params,
                )

        # Stratiform in-cloud (nucleation) scavenging rates from the
        # process-time ledger (#708): the per-step scavenged fraction of an
        # in-droplet tracer is HAMMOZ's peffwat/peffice split by the phase
        # mass fraction — bounded by construction, and alive in cells the
        # microphysics emptied (post-write-back cover 0). The in-droplet
        # SHARE of interstitial aerosol is keyed to the cover the
        # processes actually ran under (process_cloud_fraction), not the
        # post-write-back cover, for the same reason. The removal is
        # linear in the activated fraction, so keep the unit-fraction base
        # and apply per-mode, per-quantity fractions below: ARG's number
        # and mass fractions differ a lot (large particles activate
        # preferentially) and vary by mode. The aggregate fraction is kept
        # only as a fallback for standalone composition without ARG
        # upstream.
        #
        # HAM scavenges the in-cloud aerosol's two phases apart
        # (``mo_ham_wetdep.f90::ham_wetdep``): the water part, by its
        # activated fraction, at the liquid conversion ``f_wat``; the ice
        # part, by the one-particle-per-crystal share (``ic_scav_nuc``), at
        # the ice conversion ``f_ice``. With an explicit phase the exchange
        # term records each reservoir's droplet-held share; without one the
        # same split is formed here from the crystal number.
        f_wat, f_ice, pice = phase_split(clouds, dt)
        f_comb = (1.0 - pice) * f_wat + pice * f_ice
        rate_ledger = fraction_to_rate(f_comb, dt)
        cf_proc = jnp.clip(clouds.process_cloud_fraction, 0.0, 1.0)
        rate_ic_unit = params.incloud_scale * cf_proc * rate_ledger
        jam_act = diagnostics.get("_jam_activation")
        liquid_share = diagnostics.get(LIQUID_SHARE_KEY) or {}

        def phase_rate(share, f_liq_mode=1.0, f_ice_mode=1.0):
            """Return the removal rate of a reservoir with droplet-held ``share``.

            ``f_liq_mode``/``f_ice_mode`` additionally cap the water/ice
            conversion at HAMMOZ's mode-wise fraction (#1080,
            ``stratiform_nucleation="ham"``); left at their default of 1
            for the ``"activated_fraction"`` alternative, where the whole
            explicit cloud-borne reservoir rains out at the bare
            conversion rate.
            """
            return params.incloud_scale * fraction_to_rate(
                share * f_liq_mode * f_wat
                + (1.0 - share) * f_ice_mode * f_ice, dt)

        if self.scheme in ("ham_below_cloud", "ham"):
            # HAM's below-cloud tables read the 2M scheme's in-cloud,
            # cover-normalised rain/snow flux before evaporation (ECHAM's
            # ``zfrain``/``zfsnow``, mo_cloud_micro_2m.f90:1813) and act inside
            # its precipitating fraction ``pclc`` (mo_ham_wetdep.f90:434-437).
            pfrain_in = diagnostics.get("pfrain")
            pfsnow_in = diagnostics.get("pfsnow")
            precip_cover = jnp.clip(diagnostics.get("precip_cover"), 0.0, 1.0)

        # Build per-tracer scavenging rates and stack with the matching
        # tracers, so the elementwise removal runs as one batched op (rather
        # than an unrolled tendency per mode×species). Stratiform and
        # convective rates are kept separate: only stratiform-scavenged
        # aerosol enters the re-evaporation ledger (its carrier's per-level
        # evaporation is known). ``state.tracers`` is empty during
        # ``Model.get_empty_data``'s structural probe, so fall back to zeros
        # there (real runs have every declared tracer seeded).
        zeros = jnp.zeros_like(state.temperature)
        # Operator splitting: scavenge what sedimentation and dry deposition
        # left, not the step-start state (see ``removal_split``).
        view = split_view(self._spec, state, diagnostics)
        # Removal reads are floored at 0: spectral ringing leaves negative
        # lobes on near-zero tracers, and a removal rate applied to a
        # negative value INJECTS mass — the 30-day storage A/B measured
        # the advected cloud-borne fields being pumped net-negative by
        # exactly this interaction.
        names: list[str] = []
        # Interstitial destination for each stacked tracer's re-injected
        # aerosol: itself for interstitial tracers; the interstitial partner
        # for cloud-borne ones (an evaporated droplet releases its aerosol
        # to the interstitial phase).
        reinject_to: list[str] = []
        q_list: list[jnp.ndarray] = []
        slot_below: list[jnp.ndarray] = []
        slot_form: list[jnp.ndarray] = []
        slot_conv: list[jnp.ndarray] = []
        tracer_slots: list[int] = []
        # With a prognostic cloud-borne phase (``spec.cloud_borne``, #602) the
        # stratiform in-cloud (nucleation) pathway belongs to the cloud-borne
        # tracers, which sit in the droplets by definition: they are removed
        # at the full condensate→precip conversion rate, and the interstitial
        # tracers keep only impaction and convective processing (activated
        # aerosol first transfers via ``CloudBorneExchange``, then rains
        # out). Without it, the implicit treatment stands — the interstitial
        # tracers are scavenged by their per-mode activated fractions.
        explicit_cb = self._spec.cloud_borne
        # HAM's own nucleation scavenging replaces the implicit ARG split
        # (``__init__`` refuses it with an explicit phase).
        ham_nucleation = self.scheme == "ham"
        implicit_split = (not explicit_cb and jam_act is not None
                          and not ham_nucleation)
        impaction = self._incloud_impaction != "none"
        if implicit_split or impaction or ham_nucleation:
            icnc = post_microphysics_icnc(state, diagnostics, dt)
        if ham_nucleation:
            # ``ic_scav_nuc`` reads ``pxtp1c_sav``: the post-microphysics
            # in-cloud CDNC, ICNC and KS/AS/CS number, weighted by the cover
            # (mo_ham_wetdep.f90:518, 560-562).
            cloud_fraction = clouds.cloud_fraction
            cdnc_incloud = jnp.maximum(view.get("qnc", zeros), 0.0) * cloud_fraction
            icnc_incloud = icnc * cloud_fraction
            n_incloud = {
                short: jnp.maximum(view.get(number_name(short), zeros), 0.0)
                * cloud_fraction
                for short in ("ks", "as", "cs")
            }
            if self._nucleation_activation == "ham_arg":
                # ``na`` and ``frac(kmod)`` as ham_activ_diag_abdulrazzak_ghan_
                # strat sets them (mo_ham_activ.f90:409-416).
                if jam_act is None:
                    raise ValueError(
                        "scheme='ham' with nucleation_activation="
                        "'ham_arg' requires an activation term that "
                        "publishes '_jam_activation' (e.g. HamActivation "
                        "with scheme='arg' or ArgActivation).")
                nuc_na = diagnostics.get("activated_cdnc")
                nuc_radius = aer.r_dry
                nuc_frac = jam_act.number_frac
            else:
                nuc_na, nuc_frac = lin_leaitch_available_number(
                    aer.number * air_density[jnp.newaxis, ...],
                    jnp.asarray([m.can_activate for m in self._spec.modes]),
                    aer.r_wet,
                    jnp.asarray([m.geom_std_dev for m in self._spec.modes]),
                )
                nuc_radius = aer.r_wet
        if implicit_split:
            ice_number, ice_mass = ice_phase_fractions(
                self._spec,
                [jnp.maximum(view.get(number_name(m.short), zeros), 0.0)
                 for m in self._spec.modes],
                icnc)
        rain_bins = None
        if self.scheme in ("ham_below_cloud", "ham"):
            rain_bins = rain_rate_bin(pfrain_in, self._below_cloud_lookup)
        droplet_bins = None
        plate_bins = None
        if impaction:
            # In-cloud impaction (ECHAM-HAM ``ic_scav_imp``): the 2M scheme's
            # own droplet/crystal effective radii and the crystal number
            # concentration HAM forms as ``pxtp1c(idt_icnc)*prhop1`` (the
            # in-cloud ICNC after the microphysics, not cloud-weighted).
            reffl, reffi = incloud_effective_radii(state, diagnostics)
            icnc_m3 = icnc * air_density
            droplet_bins = _droplet_nodes(reffl)
            plate_step = 50.0 if self._incloud_impaction == "ham_r7492" else 25.0
            plate_bins = _plate_nodes(reffi, icnc_m3, plate_step)

        def impaction_fractions(mode, r_wet, moment):
            """HAM's per-phase impaction fractions of one mode and moment."""
            mr = impaction_radius_um(r_wet, mode.geom_std_dev, moment)
            aer_bins = _aerosol_nodes(mr, self._incloud_impaction)
            return (
                droplet_impaction_fraction(
                    reffl, mr, moment, self._incloud_impaction,
                    droplet_bins=droplet_bins, aerosol_bins=aer_bins),
                crystal_impaction_fraction(
                    reffi, icnc_m3, mr, dt, self._incloud_impaction,
                    plate_bins=plate_bins, aerosol_bins=aer_bins),
            )

        def impaction_rate(imp):
            """Return the removal rate of interstitial aerosol by in-cloud impaction alone.

            The interstitial aerosol in the cloudy part of the box
            (``cf_proc`` of the grid mean: the interstitial aerosol is taken
            as uniform across clear and cloudy air, as the exchange takes
            it), split between the phases by ``pice`` as HAM splits its
            in-cloud aerosol, collected at each phase's impaction fraction
            and removed with that phase's condensate→precip conversion
            (``ic_scav``: ``pxt·pfrac·peff``).
            """
            imp_w, imp_i = imp
            return params.incloud_scale * fraction_to_rate(
                cf_proc * ((1.0 - pice) * imp_w * f_wat
                           + pice * imp_i * f_ice), dt)

        def form_rate(f_liq, f_in_ice, imp):
            """Return the in-cloud removal rate of interstitial aerosol, HAM's implicit split.

            The cloudy part of the box, times each phase's in-cloud share times
            that phase's conversion, removed this step: the mass the explicit
            phase removes at exchange equilibrium. With impaction the
            in-cloud share is HAM's ``get_icscavfrac`` sum, nucleation plus
            impaction capped at one.
            """
            if imp is not None:
                f_liq = jnp.minimum(f_liq + imp[0], 1.0)
                f_in_ice = jnp.minimum(f_in_ice + imp[1], 1.0)
            return params.incloud_scale * fraction_to_rate(
                cf_proc * ((1.0 - pice) * f_liq * f_wat
                           + pice * f_in_ice * f_ice), dt)

        for i, mode in enumerate(self._spec.modes):
            # Number and mass ride different moments of the same lognormal,
            # so CAM tabulates and applies a separate impaction coefficient
            # for each (``scavcoefnv`` jnv=1 number / jnv=2 volume).
            table = self._impaction_tables[i]
            ln_num, ln_vol = table_log_coefficients(
                table, params.mu_water_air, params.impact_scale)
            coef_num, coef_mass = bcscavcoef(
                aer.r_wet[i], table.dgnum, ln_num, ln_vol)
            if self.scheme in ("ham_below_cloud", "ham"):
                # HAM's Croft tables replace the Slinn coefficient for the
                # stratiform carrier, at the wet count-median radius (number)
                # and mass-median radius (mass, ``cmedr2mmedr``,
                # mo_ham_wetdep.f90:218).
                mr_num = aer.r_wet[i]
                mr_mass = aer.r_wet[i] * cmedr2mmedr(mode.geom_std_dev)
                num_bins = aerosol_radius_bin(
                    jnp.minimum(mr_num, 50.0e-6),
                    self._croft_tables.caerorad,
                    self._below_cloud_lookup,
                )
                mass_bins = aerosol_radius_bin(
                    jnp.minimum(mr_mass, 50.0e-6),
                    self._croft_tables.caerorad,
                    self._below_cloud_lookup,
                )
                sfrain_num = bc_rain_rate(pfrain_in, mr_num, phase="number",
                                          tables=self._croft_tables,
                                          variant=self._below_cloud_lookup,
                                          rain_bins=rain_bins,
                                          radius_bins=num_bins)
                sfrain_mass = bc_rain_rate(pfrain_in, mr_mass, phase="mass",
                                           tables=self._croft_tables,
                                           variant=self._below_cloud_lookup,
                                           rain_bins=rain_bins,
                                           radius_bins=mass_bins)
                sfsnow_num = bc_snow_rate(pfsnow_in, mr_num,
                                          tables=self._croft_tables,
                                          variant=self._below_cloud_lookup,
                                          radius_bins=num_bins)
                sfsnow_mass = bc_snow_rate(pfsnow_in, mr_mass,
                                           tables=self._croft_tables,
                                           variant=self._below_cloud_lookup,
                                           radius_bins=mass_bins)
                # HAM removes ``pxtp10·pclc·(1 − exp(−dt·(sfrain + sfsnow)))``
                # (mo_ham_wetdep.f90:434-437); as the equivalent uncovered
                # rate it composes with the other rate families, as in
                # ``conv_below_cloud_rate``.
                removed_num = -jnp.expm1(-(sfrain_num + sfsnow_num) * dt)
                removed_mass = -jnp.expm1(-(sfrain_mass + sfsnow_mass) * dt)
                below_strat_num = fraction_to_rate(precip_cover * removed_num, dt)
                below_strat_mass = fraction_to_rate(
                    precip_cover * removed_mass, dt)
            else:
                below_strat_num = below_cloud_rate(flux_in, coef_num, params)
                below_strat_mass = below_cloud_rate(flux_in, coef_mass, params)
            below_conv_num = conv_below_cloud_rate(
                conv_flux_in, conv_cover, coef_num, params, dt,
            )
            below_conv_mass = conv_below_cloud_rate(
                conv_flux_in, conv_cover, coef_mass, params, dt,
            )
            # In-cloud impaction (HAM ``ic_scav_imp``) acts on every mode:
            # collision needs no solubility, and HAM computes it for every
            # mode, insoluble ones included.
            if impaction:
                imp_num = impaction_fractions(mode, aer.r_wet[i], "number")
                imp_mass = impaction_fractions(mode, aer.r_wet[i], "mass")
            # In-cloud nucleation acts on an activatable (soluble) mode's
            # interstitial aerosol only implicitly (via the activated
            # fraction) when there is no explicit cloud-borne phase to carry
            # it. Convective processing always acts on interstitial
            # (updrafts ingest environment air).
            if mode.can_activate and not explicit_cb:
                if ham_nucleation:
                    # ``ic_scav_nuc`` (mo_ham_wetdep.f90:684-795) per phase;
                    # it zeroes every mode but KS/AS/CS (:707-710).
                    if mode.short in ("ks", "as", "cs"):
                        ln_sigma = jnp.log(mode.geom_std_dev)
                        mass_factor = cmedr2mmedr(mode.geom_std_dev)
                        xie_water = water_phase_xie(
                            cdnc_incloud, air_density, nuc_na, nuc_frac[i])
                        xie_ice = ice_phase_xie(
                            icnc_incloud, n_incloud["ks"], n_incloud["as"],
                            n_incloud["cs"], mode.short)
                        fn_water, fm_water = nucleation_scavenged_fraction(
                            xie_water, nuc_radius[i], ln_sigma, mass_factor)
                        fn_ice, fm_ice = nucleation_scavenged_fraction(
                            xie_ice, nuc_radius[i], ln_sigma, mass_factor)
                    else:
                        fn_water = fm_water = fn_ice = fm_ice = zeros
                    form_num = form_rate(
                        fn_water, fn_ice, imp_num if impaction else None)
                    form_mass = form_rate(
                        fm_water, fm_ice, imp_mass if impaction else None)
                elif self._stratiform_nucleation == "ham":
                    # HAMMOZ's fixed mode-wise fraction (#1080 default) is
                    # the stratiform nucleation weight for EVERY
                    # can_activate mode here, whether or not an upstream
                    # activation diagnostic (``jam_act``) is published: it
                    # is read straight from ``params.csr_strat_*``, never
                    # from ``jam_act``, so it must be checked BEFORE the
                    # ``jam_act is not None`` gate below — that gate
                    # belongs only to the "activated_fraction" alternative,
                    # which names the ARG fractions it needs. Requiring
                    # ``jam_act`` here left a standalone composition (no
                    # upstream ``_jam_activation``, e.g. the documented
                    # fallback) falling through to the
                    # ``activated_fraction``-flavoured branch below even
                    # under the "ham" default. Impaction (if on) still adds
                    # on top, capped at one, as HAM's implicit construct
                    # does (``form_rate`` docstring).
                    f_liq_mode, f_ice_mode = regime_fractions(
                        params.csr_strat_wat[i], params.csr_strat_mix[i],
                        params.csr_strat_ice[i], state.temperature,
                    )
                    form_num = form_rate(
                        f_liq_mode, f_ice_mode,
                        imp_num if impaction else None)
                    form_mass = form_rate(
                        f_liq_mode, f_ice_mode,
                        imp_mass if impaction else None)
                elif jam_act is not None:
                    # "activated_fraction" (the pre-#1080 alternative) WITH
                    # an upstream activation diagnostic: ARG's own per-mode
                    # activated number/mass fraction.
                    nuc_liq_num, nuc_liq_mass = (
                        jam_act.number_frac[i], jam_act.mass_frac[i])
                    nuc_ice_num, nuc_ice_mass = ice_number[i], ice_mass[i]
                    form_num = form_rate(
                        nuc_liq_num, nuc_ice_num,
                        imp_num if impaction else None)
                    form_mass = form_rate(
                        nuc_liq_mass, nuc_ice_mass,
                        imp_mass if impaction else None)
                else:
                    # Standalone composition without ARG upstream AND
                    # "activated_fraction": the aggregate activated
                    # fraction, with the impaction rate added rather than
                    # HAM's capped sum (the batched exponential still
                    # bounds the removal by the tracer).
                    form_num = form_mass = activated_fraction * rate_ic_unit
                    if impaction:
                        form_num = form_num + impaction_rate(imp_num)
                        form_mass = form_mass + impaction_rate(imp_mass)
                conv_num = below_conv_num + rate_conv_incloud
                conv_mass = below_conv_mass + rate_conv_incloud
            elif not mode.can_activate and not ham_nucleation and (
                    self._stratiform_nucleation == "ham"):
                # HAM's fixed mode-wise table (``get_icscavfrac`` CASE(2),
                # mo_ham_wetdep.f90:602-630) carries no solubility gate: it
                # is read straight from the tracer's own mode, insoluble
                # modes included (``csr_strat_wat(KI)=0.20``,
                # ``mo_ham_m7ctl.f90:515-518``). A non-activating mode is
                # never credited into the explicit cloud-borne reservoir
                # either (ARG activation only draws from ``can_activate``
                # modes, so its carry entry — see ``mirror_names`` — stays
                # at zero), so its interstitial aerosol is the only aerosol
                # there is to scavenge, under ``explicit_cb`` or not: it
                # gets the table weight unconditionally. The
                # "activated_fraction" alternative has no such universal
                # per-mode table — it IS the ARG activated fraction, which
                # is undefined for an insoluble mode — so that variant
                # falls through to the impaction-only branch below exactly
                # as it did before #1080.
                f_liq_mode, f_ice_mode = regime_fractions(
                    params.csr_strat_wat[i], params.csr_strat_mix[i],
                    params.csr_strat_ice[i], state.temperature,
                )
                form_num = form_rate(
                    f_liq_mode, f_ice_mode, imp_num if impaction else None)
                form_mass = form_rate(
                    f_liq_mode, f_ice_mode, imp_mass if impaction else None)
                conv_num = below_conv_num
                conv_mass = below_conv_mass
            else:
                # The explicit phase holds the in-droplet and in-crystal
                # aerosol and removes it itself (the cloud-borne entries
                # below), and a non-activating mode under the
                # "activated_fraction" weighting has no implicit nucleation
                # fallback; what is left in the cloud is interstitial,
                # which impaction collects.
                if impaction:
                    form_num = impaction_rate(imp_num)
                    form_mass = impaction_rate(imp_mass)
                else:
                    form_num = form_mass = zeros
                if mode.can_activate:
                    conv_num = below_conv_num + rate_conv_incloud
                    conv_mass = below_conv_mass + rate_conv_incloud
                else:
                    conv_num = below_conv_num
                    conv_mass = below_conv_mass
            num_slot = len(slot_below)
            slot_below.append(below_strat_num)
            slot_form.append(form_num)
            slot_conv.append(conv_num)

            n_nm = number_name(mode.short)
            names.append(n_nm)
            reinject_to.append(n_nm)
            q_list.append(jnp.maximum(view.get(n_nm, zeros), 0.0))
            tracer_slots.append(num_slot)

            if mode.species:
                mass_slot = len(slot_below)
                slot_below.append(below_strat_mass)
                slot_form.append(form_mass)
                slot_conv.append(conv_mass)
                for sp in mode.species:
                    nm = mass_name(sp, mode.short)
                    names.append(nm)
                    reinject_to.append(nm)
                    q_list.append(jnp.maximum(view.get(nm, zeros), 0.0))
                    tracer_slots.append(mass_slot)

            if explicit_cb:
                if self._stratiform_nucleation == "ham":
                    f_liq_mode, f_ice_mode = regime_fractions(
                        params.csr_strat_wat[i], params.csr_strat_mix[i],
                        params.csr_strat_ice[i], state.temperature,
                    )
                pairs = [(number_name(mode.short, cloud_borne=True),
                          number_name(mode.short))] + [
                    (mass_name(sp, mode.short, cloud_borne=True),
                     mass_name(sp, mode.short))
                    for sp in mode.species
                ]
                for nm, partner in pairs:
                    cb_slot = len(slot_below)
                    names.append(nm)
                    reinject_to.append(partner)
                    q_list.append(jnp.maximum(view.get(nm, zeros), 0.0))
                    slot_below.append(zeros)
                    share = liquid_share.get(nm, 1.0 - pice)
                    if self._stratiform_nucleation == "ham":
                        slot_form.append(
                            phase_rate(share, f_liq_mode, f_ice_mode))
                    else:
                        slot_form.append(phase_rate(share))
                    slot_conv.append(zeros)
                    tracer_slots.append(cb_slot)

        # Evaluate exponential removal and rate-family shares once per unique
        # (mode, moment) rate slot rather than repeating across co-modal species.
        below_u = jnp.maximum(jnp.stack(slot_below), 0.0)
        form_u = jnp.maximum(jnp.stack(slot_form), 0.0)
        conv_u = jnp.maximum(jnp.stack(slot_conv), 0.0)
        rate_u = below_u + form_u + conv_u
        rem_frac_u = -jnp.expm1(-rate_u * dt)
        rate_safe_u = jnp.maximum(rate_u, _RATE_FLOOR)
        live_u = rate_u > _RATE_FLOOR
        sh_below_u = jnp.where(live_u, below_u / rate_safe_u, 0.0)
        sh_form_u = jnp.where(live_u, form_u / rate_safe_u, 0.0)
        sh_conv_u = jnp.where(live_u, conv_u / rate_safe_u, 0.0)

        q_stack = jnp.stack(q_list)
        slot_rates = jnp.stack(
            [rem_frac_u, sh_below_u, sh_form_u, sh_conv_u], axis=0
        )
        env_stack = jnp.stack(
            [
                dm,
                jnp.clip(evap_fraction, 0.0, 1.0),
                jnp.clip(conv_evap_fraction, 0.0, 1.0),
            ],
            axis=0,
        )
        return (
            q_stack,
            slot_rates,
            env_stack,
            tuple(names),
            tuple(reinject_to),
            tuple(tracer_slots),
            dt,
        )

    def __call__(self, state, diagnostics, forcing, terrain):
        explicit_cb = self._spec.cloud_borne
        params = self.params.get_value()
        use_metal = (
            not explicit_cb
            and bool(state.tracers)
            and state.temperature.ndim == 2
            and state.temperature.shape[0] <= 128
            and state.temperature.dtype == jnp.float32
            and jax.default_backend() == "mps"
            and _wetdep_metal.is_available()
            and not _wetdep_metal.has_tracer(state, diagnostics, params)
        )
        if use_metal:
            has_conv = diagnostics.get("convection") is not None
            has_jam_act = diagnostics.get("_jam_activation") is not None
            if has_conv:
                convection_record.require_fields(
                    diagnostics["convection"],
                    ("precip_evap_fraction", "precip_flux", "mass_flux_up",
                     "ktype", "qc_conv", "qi_conv")
                    + (() if self._in_plume_convective else ("precip_formation",)),
                    consumer="JAM wet deposition (convective scavenging)",
                )
            if (
                self.scheme == "ham"
                and self._nucleation_activation == "ham_arg"
                and not has_jam_act
            ):
                raise ValueError(
                    "scheme='ham' with nucleation_activation="
                    "'ham_arg' requires an activation term that "
                    "publishes '_jam_activation' (e.g. HamActivation "
                    "with scheme='arg' or ArgActivation)."
                )
            if self._incloud_impaction != "none" and (
                "reffl" not in diagnostics or "reffi" not in diagnostics
            ):
                incloud_effective_radii(state, diagnostics)
            if "qni" not in state.tracers:
                post_microphysics_icnc(state, diagnostics, 0.0)

            prep_fn, meta_flags = _get_wetdep_metal_prep_jit(
                spec=self._spec,
                impaction_tables=self._impaction_tables,
                mps_names=self._mps_names,
                ks_as_cs_idx=self._mps_ks_as_cs_idx,
                scheme=self.scheme,
                below_cloud_lookup=self._below_cloud_lookup,
                incloud_impaction=self._incloud_impaction,
                stratiform_nucleation=self._stratiform_nucleation,
                nucleation_activation=self._nucleation_activation,
                in_plume_convective=self._in_plume_convective,
                has_conv=has_conv,
                has_jam_act=has_jam_act,
            )
            state_tr = {
                k: state.tracers[k]
                for k in self._mps_needed_tracers
                if k in state.tracers
            }
            raw_run = (diagnostics.get("_tendency_run") or {}).get("tracers", {})
            run_tr = {
                k: raw_run[k]
                for k in self._mps_needed_tracers
                if k in raw_run
            }
            dt_in = diagnostics.get("_dt_seconds", 1800.0)
            (
                q_stack,
                cell_env,
                r_wet,
                nuc_rad,
                nuc_frac,
                alt_nuc,
                ln_table,
                params_f,
                mode_meta_f,
            ) = prep_fn(
                params,
                state.temperature,
                state_tr,
                run_tr,
                diagnostics["_jam_state"],
                diagnostics["activated_fraction"],
                diagnostics["air_density"],
                diagnostics["layer_thickness"],
                jnp.asarray(dt_in, dtype=jnp.float32),
                diagnostics["clouds"],
                diagnostics.get("convection"),
                diagnostics.get("_jam_activation"),
                diagnostics.get("pfrain"),
                diagnostics.get("pfsnow"),
                diagnostics.get("precip_cover"),
                diagnostics.get("activated_cdnc"),
                diagnostics.get("reffl"),
                diagnostics.get("reffi"),
            )
            net_dq, dep_flux = _wetdep_metal.run_wetdep_full_metal(
                q_stack=q_stack,
                cell_env=cell_env,
                r_wet=r_wet,
                nuc_rad=nuc_rad,
                nuc_frac=nuc_frac,
                alt_nuc=alt_nuc,
                ln_table=ln_table,
                params_f=params_f,
                mode_meta_f=mode_meta_f,
                mode_roles_i=self._mps_mode_roles,
                slot_idx=self._mps_tracer_slots,
                meta_flags=meta_flags,
                n_modes=len(self._spec.modes),
                n_slots=self._mps_n_slots,
            )
            tend_out, wet_updates = _get_wetdep_post_jit(
                self._mps_names, self._in_plume_convective
            )(
                net_dq,
                dep_flux,
                state.u_wind,
                state.v_wind,
                state.temperature,
                state.specific_humidity,
                {
                    k: diagnostics[k]
                    for k in diagnostics
                    if k.startswith("wet_")
                },
                diagnostics.get("_conv_scav_flux") or {},
            )
            return tend_out, {**diagnostics, **wet_updates}

        (
            q_stack,
            slot_rates,
            env_stack,
            names,
            reinject_to,
            tracer_slots,
            dt,
        ) = self._compute_slots(state, diagnostics)
        rem_frac_u, sh_below_u, sh_form_u, sh_conv_u = (
            slot_rates[0],
            slot_rates[1],
            slot_rates[2],
            slot_rates[3],
        )
        dm = env_stack[0]
        evap_fraction = env_stack[1]
        conv_evap_fraction = env_stack[2]
        removed_frac = jnp.stack([rem_frac_u[s] for s in tracer_slots])
        share_below = jnp.stack([sh_below_u[s] for s in tracer_slots])
        share_form = jnp.stack([sh_form_u[s] for s in tracer_slots])
        share_conv = jnp.stack([sh_conv_u[s] for s in tracer_slots])
        dq_stack = -(removed_frac * q_stack) / dt
        removed_flux = -dq_stack * dm[jnp.newaxis]
        reinjected, _surface = reinjection_budget(
            removed_flux * share_below,
            removed_flux * share_form,
            evap_fraction,
        )
        reinjected_conv, _conv_surface = release_scavenged(
            removed_flux * share_conv,
            conv_evap_fraction,
        )
        reinject_tend = (reinjected + reinjected_conv) / dm[jnp.newaxis]
        all_tends = {nm: dq_stack[k] for k, nm in enumerate(names)}
        for k, target in enumerate(reinject_to):
            all_tends[target] = all_tends[target] + reinject_tend[k]

        # Cloud-borne removals go to the active store; in carry mode they
        # integrate sequentially, in tracers mode they rejoin the tendency
        # dict unchanged.
        if carry_mode(self._spec):
            cb_updates = {
                nm: all_tends.pop(nm)
                for nm in mirror_names(self._spec) if nm in all_tends
            }
            diagnostics, passthrough = apply_updates(
                self._spec, diagnostics, cb_updates, dt,
            )
            tracer_tends = {**all_tends, **passthrough}
            flux_tends = {**tracer_tends, **cb_updates}
        else:
            tracer_tends = all_tends
            flux_tends = all_tends

        tendency = PhysicsTendency(
            u_wind=jnp.zeros_like(state.u_wind),
            v_wind=jnp.zeros_like(state.v_wind),
            temperature=jnp.zeros_like(state.temperature),
            specific_humidity=jnp.zeros_like(state.specific_humidity),
            tracers=tracer_tends,
        )
        # AeroCom deposition fluxes (jax-gcm#581): this term's NET removal
        # (scavenging minus re-injection), column-integrated, accumulated
        # onto the per-step-reset keys.
        from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
            DEPOSITED_SPECIES, _species_of, accumulate_deposition_fluxes)
        diagnostics = accumulate_deposition_fluxes(
            diagnostics, flux_tends,
            diagnostics["air_density"], diagnostics["layer_thickness"],
            kind="wet")
        # In-plume convective scavenging (jax-gcm#621) removes mass in the
        # transport term, whose tendencies never pass through this
        # accumulator — fold its published surface fluxes in here so the
        # ``wet_*`` ledger stays the complete wet sink. The keys all exist
        # after the accumulate call above.
        conv_scav = diagnostics.get("_conv_scav_flux")
        if self._in_plume_convective and conv_scav:
            diagnostics = dict(diagnostics)
            for nm, flx in conv_scav.items():
                species = _species_of(nm)
                if species in DEPOSITED_SPECIES:
                    key = f"wet_{species}"
                    diagnostics[key] = diagnostics[key] + flx
        return tendency, diagnostics

    def _call_mps_stacked(
        self,
        vec_state,
        state_tr_tup,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        acc_tr_list,
        tracer_keys,
        tr_idx_map,
        dyn_diag,
        dt_seconds,
        band_config,
        forcing,
        terrain,
    ):
        del tracer_keys, band_config, forcing, terrain
        if (
            self._spec.cloud_borne
            or not tr_idx_map
            or vec_state.temperature.ndim != 2
            or vec_state.temperature.shape[0] > 128
            or not _wetdep_metal.is_available()
            or "qni" not in tr_idx_map
            or not all(nm in tr_idx_map for nm in self._mps_names)
        ):
            return None

        params = self.params.get_value()
        has_conv = dyn_diag.get("convection") is not None
        has_jam_act = dyn_diag.get("_jam_activation") is not None
        if has_conv:
            convection_record.require_fields(
                dyn_diag["convection"],
                (
                    "precip_evap_fraction",
                    "precip_flux",
                    "mass_flux_up",
                    "ktype",
                    "qc_conv",
                    "qi_conv",
                )
                + (
                    ()
                    if self._in_plume_convective
                    else ("precip_formation",)
                ),
                consumer="JAM wet deposition (convective scavenging)",
            )
        if (
            self.scheme == "ham"
            and self._nucleation_activation == "ham_arg"
            and not has_jam_act
        ):
            raise ValueError(
                "scheme='ham' with nucleation_activation='ham_arg' requires "
                "an activation term that publishes '_jam_activation'."
            )
        if self._incloud_impaction != "none" and (
            "reffl" not in dyn_diag or "reffi" not in dyn_diag
        ):
            incloud_effective_radii(vec_state, dyn_diag)

        state_tr = {
            nm: state_tr_tup[tr_idx_map[nm]]
            for nm in self._mps_needed_tracers
            if nm in tr_idx_map
        }
        run_tr = {
            nm: acc_tr_list[tr_idx_map[nm]]
            for nm in self._mps_needed_tracers
            if nm in tr_idx_map
        }
        mps_idx = tuple(tr_idx_map[nm] for nm in self._mps_names)
        acc_sub = tuple(acc_tr_list[i] for i in mps_idx)
        prep_fn, meta_flags = _get_wetdep_metal_prep_jit(
            spec=self._spec,
            impaction_tables=self._impaction_tables,
            mps_names=self._mps_names,
            ks_as_cs_idx=self._mps_ks_as_cs_idx,
            scheme=self.scheme,
            below_cloud_lookup=self._below_cloud_lookup,
            incloud_impaction=self._incloud_impaction,
            stratiform_nucleation=self._stratiform_nucleation,
            nucleation_activation=self._nucleation_activation,
            in_plume_convective=self._in_plume_convective,
            has_conv=has_conv,
            has_jam_act=has_jam_act,
        )
        (
            q_stack,
            cell_env,
            r_wet,
            nuc_rad,
            nuc_frac,
            alt_nuc,
            ln_table,
            params_f,
            mode_meta_f,
        ) = prep_fn(
            params,
            vec_state.temperature,
            state_tr,
            run_tr,
            dyn_diag["_jam_state"],
            dyn_diag["activated_fraction"],
            dyn_diag["air_density"],
            dyn_diag["layer_thickness"],
            jnp.asarray(dt_seconds, dtype=jnp.float32),
            dyn_diag["clouds"],
            dyn_diag.get("convection"),
            dyn_diag.get("_jam_activation"),
            dyn_diag.get("pfrain"),
            dyn_diag.get("pfsnow"),
            dyn_diag.get("precip_cover"),
            dyn_diag.get("activated_cdnc"),
            dyn_diag.get("reffl"),
            dyn_diag.get("reffi"),
        )
        net_dq, dep_flux = _wetdep_metal.run_wetdep_full_metal(
            q_stack=q_stack,
            cell_env=cell_env,
            r_wet=r_wet,
            nuc_rad=nuc_rad,
            nuc_frac=nuc_frac,
            alt_nuc=alt_nuc,
            ln_table=ln_table,
            params_f=params_f,
            mode_meta_f=mode_meta_f,
            mode_roles_i=self._mps_mode_roles,
            slot_idx=self._mps_tracer_slots,
            meta_flags=meta_flags,
            n_modes=len(self._spec.modes),
            n_slots=self._mps_n_slots,
        )
        new_acc_sub, wet_updates = _get_wetdep_stacked_post_jit(
            self._mps_names, self._in_plume_convective
        )(
            acc_sub,
            net_dq,
            dep_flux,
            {k: dyn_diag[k] for k in dyn_diag if k.startswith("wet_")},
            dyn_diag.get("_conv_scav_flux") or {},
        )
        for pos, i in enumerate(mps_idx):
            acc_tr_list[i] = new_acc_sub[pos]
        return (
            acc_u,
            acc_v,
            acc_t,
            acc_q,
            acc_tr_list,
            {**dyn_diag, **wet_updates},
        )

    def _call_mps_mlx(
        self,
        *,
        vec_state,
        state_tr_mx,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        acc_tr_mx,
        stale_in_jax,
        mlx_ctx,
        tr_idx_map,
        dyn_diag,
        dt_seconds,
        forcing,
        terrain,
        mps_dev,
    ):
        del forcing, terrain
        if (
            self._spec.cloud_borne
            or not tr_idx_map
            or vec_state.temperature.ndim != 2
            or vec_state.temperature.shape[0] > 128
            or not _wetdep_metal.is_available()
            or "qni" not in tr_idx_map
            or not all(nm in tr_idx_map for nm in self._mps_names)
        ):
            return None

        has_conv = dyn_diag.get("convection") is not None
        has_jam_act = dyn_diag.get("_jam_activation") is not None
        jam_mx = mlx_ctx.get("jam_mx")
        jam_act_frac_mx = mlx_ctx.get("jam_act_frac_mx")
        use_mlx_aer = (
            jam_mx is not None
            and not (
                self.scheme != "ham"
                and self._stratiform_nucleation != "ham"
                and has_jam_act
            )
            and not (
                self.scheme == "ham"
                and self._nucleation_activation != "ham_arg"
            )
            and not (
                self._incloud_impaction != "none"
                and ("reffl" not in dyn_diag or "reffi" not in dyn_diag)
            )
            and (
                self.scheme != "ham"
                or ("qnc" in tr_idx_map and jam_act_frac_mx is not None)
            )
        )
        if not use_mlx_aer:
            return None

        import mlx.core as mx
        import numpy as np
        from jcm.physics._mps_staged import (
            accum_tracer_dq_mlx,
            gather_working_tracers_mlx,
            get_col_diag_mlx,
            jax_to_mx,
        )

        params = self.params.get_value()
        if has_conv:
            convection_record.require_fields(
                dyn_diag["convection"],
                (
                    "precip_evap_fraction",
                    "precip_flux",
                    "mass_flux_up",
                    "ktype",
                    "qc_conv",
                    "qi_conv",
                )
                + (
                    ()
                    if self._in_plume_convective
                    else ("precip_formation",)
                ),
                consumer="JAM wet deposition (convective scavenging)",
            )

        dt_f = float(dt_seconds)
        mps_idx = tuple(tr_idx_map[nm] for nm in self._mps_names)
        cld_out3d_mx = mlx_ctx.get("cld_out3d_mx")
        rho_mx = mlx_ctx.get("air_density_mx")
        conv_out3d_mx = mlx_ctx.get("conv_out3d_mx")
        conv_ktype_mx = mlx_ctx.get("conv_ktype_mx")
        can_mlx_env = (
            cld_out3d_mx is not None
            and (
                self.scheme not in ("ham_below_cloud", "ham")
                or int(cld_out3d_mx.shape[0]) >= 23
            )
            and (
                self.scheme == "ham"
                or self._stratiform_nucleation == "ham"
                or has_jam_act
            )
            and (
                self.scheme != "ham"
                or mlx_ctx.get("cdncact_mx") is not None
            )
        )
        can_direct_env = can_mlx_env and (
            not has_conv
            or (conv_out3d_mx is not None and conv_ktype_mx is not None)
        )
        if can_direct_env:
            if rho_mx is None:
                rho_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")
                mlx_ctx["air_density_mx"] = rho_mx
            dz_mx = mlx_ctx.get("dz_mx")
            if dz_mx is None:
                dz_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "layer_thickness")
                mlx_ctx["dz_mx"] = dz_mx
            tp_mx = mlx_ctx.get("tp_mx")
            temp_mx = (
                tp_mx[0]
                if tp_mx is not None
                else jax_to_mx(vec_state.temperature)
            )
            clouds = dyn_diag["clouds"]
            qc_qi_mx = mx.stack(
                [
                    jax_to_mx(clouds.qc),
                    jax_to_mx(clouds.qi),
                ],
                axis=0,
            )

            params_only_fn, meta_flags = _get_wetdep_params_only_jit(
                spec=self._spec,
                impaction_tables=self._impaction_tables,
                ks_as_cs_idx=self._mps_ks_as_cs_idx,
                scheme=self.scheme,
                below_cloud_lookup=self._below_cloud_lookup,
                incloud_impaction=self._incloud_impaction,
                stratiform_nucleation=self._stratiform_nucleation,
                has_jam_act=has_jam_act,
            )
            import jcm.constants as _wc

            p_refs = (*jax.tree_util.tree_leaves(params), _wc.physical_constants)
            p_key = (id(self), dt_f, meta_flags, *(id(v) for v in p_refs))
            p_cached = _WETDEP_PARAMS_MX_CACHE.get(p_key)
            if p_cached is not None and all(
                a is b for a, b in zip(p_cached[0], p_refs)
            ):
                (
                    ln_table,
                    params_f,
                    mode_meta_f,
                    updraft_vel_f,
                    conv_scav_ratio_f,
                ) = p_cached[1:]
            else:
                ln_j, pf_j, mm_j = params_only_fn(
                    params, jnp.asarray(dt_f, dtype=jnp.float32)
                )
                ln_table = mx.array(np.asarray(ln_j, dtype=np.float32))
                params_f = mx.array(np.asarray(pf_j, dtype=np.float32))
                mode_meta_f = mx.array(np.asarray(mm_j, dtype=np.float32))
                mx.eval(ln_table, params_f, mode_meta_f)
                uv_raw = params.conv_updraft_velocity
                updraft_vel_f = (
                    float(uv_raw)
                    if isinstance(uv_raw, (int, float, np.number))
                    else float(np.asarray(uv_raw))
                )
                csr_raw = params.conv_scav_ratio
                conv_scav_ratio_f = (
                    float(csr_raw)
                    if isinstance(csr_raw, (int, float, np.number))
                    else float(np.asarray(csr_raw))
                )
                if len(_WETDEP_PARAMS_MX_CACHE) >= 8:
                    _WETDEP_PARAMS_MX_CACHE.clear()
                _WETDEP_PARAMS_MX_CACHE[p_key] = (
                    p_refs,
                    ln_table,
                    params_f,
                    mode_meta_f,
                    updraft_vel_f,
                    conv_scav_ratio_f,
                )
            scheme_id = meta_flags[0]
            imp_mode = meta_flags[2]
            has_rate_conv_ic = bool(has_conv and not self._in_plume_convective)
            cell_env = _wetdep_metal.build_wetdep_cell_env_direct_mlx(
                tp_mx=temp_mx,
                dz_mx=dz_mx,
                rho_mx=rho_mx,
                qc_qi_mx=qc_qi_mx,
                cld_out3d_mx=cld_out3d_mx,
                state_tr_mx=state_tr_mx,
                acc_tr_mx=acc_tr_mx,
                qni_idx=tr_idx_map["qni"],
                qnc_idx=tr_idx_map.get("qnc", 0),
                cdncact_mx=mlx_ctx.get("cdncact_mx"),
                conv_out3d_mx=conv_out3d_mx,
                conv_ktype_mx=conv_ktype_mx,
                dt_f=dt_f,
                updraft_vel_f=updraft_vel_f,
                conv_scav_ratio_f=conv_scav_ratio_f,
                scheme_id=scheme_id,
                imp_mode=imp_mode,
                has_conv=has_conv,
                has_rate_conv_ic=has_rate_conv_ic,
            )
            r_wet_mx = jam_mx[1]
            if self.scheme == "ham":
                nuc_rad_mx = jam_mx[0]
                nuc_frac_mx = jam_act_frac_mx[0]
            else:
                nuc_rad_mx = mx.zeros((1,), dtype=mx.float32)
                nuc_frac_mx = mx.zeros((1,), dtype=mx.float32)
            alt_nuc_mx = mx.zeros((1,), dtype=mx.float32)
            ks_as_cs_tr_idx = tuple(
                mps_idx[q_i] if q_i >= 0 else -1
                for q_i in self._mps_ks_as_cs_idx
            )
            mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
            can_defer_wet = (
                bool(mlx_ctx.get("flux_reset_done", False))
                and mlx_out3d_accum is not None
            )
            acc_tr_mx, dep_flux_res = _wetdep_metal.run_wetdep_two_pass_mlx(
                state_tr_mx=state_tr_mx,
                acc_tr_mx=acc_tr_mx,
                mps_idx=mps_idx,
                ks_as_cs_tr_idx=ks_as_cs_tr_idx,
                cell_env_mx=cell_env,
                r_wet_mx=r_wet_mx,
                nuc_rad_mx=nuc_rad_mx,
                nuc_frac_mx=nuc_frac_mx,
                alt_nuc_mx=alt_nuc_mx,
                ln_table=ln_table,
                params_f=params_f,
                mode_meta_f=mode_meta_f,
                mode_roles_i=self._mps_mode_roles,
                slot_idx=self._mps_tracer_slots,
                meta_flags=meta_flags,
                n_modes=len(self._spec.modes),
                n_slots=self._mps_n_slots,
                mps_dev=mps_dev,
                return_mx_flux=can_defer_wet,
            )
            stale_in_jax.update(mps_idx)
            if can_defer_wet:
                from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
                    DEPOSITED_SPECIES,
                    _species_of,
                )

                ncols = int(state_tr_mx.shape[2])
                z_1d_mx = mx.zeros((ncols,), dtype=mx.float32)
                sp_map_mx: dict[str, object] = {}
                for k_i, nm in enumerate(self._mps_names):
                    sp = _species_of(nm)
                    if sp in DEPOSITED_SPECIES:
                        row_k = dep_flux_res[k_i]
                        prev_s = sp_map_mx.get(sp)
                        sp_map_mx[sp] = (
                            row_k if prev_s is None else (prev_s + row_k)
                        )
                if self._in_plume_convective:
                    cs_pack = mlx_ctx.get("conv_scav_pack_mx")
                    if cs_pack is not None:
                        cs_pairs, cs_mx = cs_pack
                        for pos_c, (_, nm_c) in enumerate(cs_pairs):
                            sp_c = _species_of(nm_c)
                            if sp_c in DEPOSITED_SPECIES:
                                prev_s = sp_map_mx.get(sp_c)
                                row_c = cs_mx[pos_c]
                                sp_map_mx[sp_c] = (
                                    row_c
                                    if prev_s is None
                                    else (prev_s + row_c)
                                )
                    else:
                        conv_scav_j = dyn_diag.get("_conv_scav_flux") or {}
                        for nm_c, flx_j in conv_scav_j.items():
                            sp_c = _species_of(nm_c)
                            if sp_c in DEPOSITED_SPECIES:
                                row_c = mx.array(
                                    np.array(flx_j, copy=False).reshape(ncols)
                                )
                                prev_s = sp_map_mx.get(sp_c)
                                sp_map_mx[sp_c] = (
                                    row_c
                                    if prev_s is None
                                    else (prev_s + row_c)
                                )
                wet_8_mx = mx.stack(
                    [sp_map_mx.get(sp, z_1d_mx) for sp in DEPOSITED_SPECIES],
                    axis=0,
                )
                prev_wet = mlx_out3d_accum.get("wet_1d")
                mlx_out3d_accum["wet_1d"] = (
                    wet_8_mx if prev_wet is None else (prev_wet + wet_8_mx)
                )
                if not mlx_ctx.get("materialize_final_carry", False):
                    return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag
                mx.eval(acc_tr_mx, wet_8_mx)
                from jcm.physics.aerosol.jam.emissions._emissions_metal import (
                    _get_unpack_1d_jit,
                )

                wet_8_j = jax.device_put(
                    np.array(wet_8_mx, copy=False), mps_dev
                )
                wet_tup = _get_unpack_1d_jit(len(DEPOSITED_SPECIES))(wet_8_j)
                wet_updates = {
                    f"wet_{sp}": wet_tup[idx_s]
                    for idx_s, sp in enumerate(DEPOSITED_SPECIES)
                }
                return (
                    acc_u,
                    acc_v,
                    acc_t,
                    acc_q,
                    acc_tr_mx,
                    {**dyn_diag, **wet_updates},
                )

            wet_updates = _get_wetdep_flux_only_post_jit(
                self._mps_names, self._in_plume_convective
            )(
                dep_flux_res,
                {k: dyn_diag[k] for k in dyn_diag if k.startswith("wet_")},
                dyn_diag.get("_conv_scav_flux") or {},
            )
            return (
                acc_u,
                acc_v,
                acc_t,
                acc_q,
                acc_tr_mx,
                {**dyn_diag, **wet_updates},
            )

        cloud_num_idx = (
            (tr_idx_map["qni"], tr_idx_map["qnc"])
            if self.scheme == "ham"
            else (tr_idx_map["qni"],)
        )
        q_mx = gather_working_tracers_mlx(
            state_tr_mx, acc_tr_mx, mps_idx, dt_f, floor_zero=True
        )
        q_cloud_mx = gather_working_tracers_mlx(
            state_tr_mx, acc_tr_mx, cloud_num_idx, dt_f, floor_zero=False
        )
        if can_mlx_env:
            if rho_mx is None:
                from jcm.physics._mps_staged import jax_to_mx

                rho_mx = jax_to_mx(dyn_diag["air_density"])
                mlx_ctx["air_density_mx"] = rho_mx
            compact_fn, meta_flags = _get_wetdep_mlx_compact_prep_jit(
                spec=self._spec,
                impaction_tables=self._impaction_tables,
                ks_as_cs_idx=self._mps_ks_as_cs_idx,
                scheme=self.scheme,
                below_cloud_lookup=self._below_cloud_lookup,
                incloud_impaction=self._incloud_impaction,
                stratiform_nucleation=self._stratiform_nucleation,
                in_plume_convective=self._in_plume_convective,
                has_conv=has_conv,
                has_jam_act=has_jam_act,
            )
            jax_env, ln_table, params_f, mode_meta_f = compact_fn(
                params,
                vec_state.temperature,
                dyn_diag["air_density"],
                dyn_diag["layer_thickness"],
                jnp.asarray(dt_f, dtype=jnp.float32),
                dyn_diag["clouds"],
                dyn_diag.get("convection"),
            )
            scheme_id = meta_flags[0]
            imp_mode = meta_flags[2]
            has_rate_conv_ic = 1 if (has_conv and not self._in_plume_convective) else 0
            cell_env = _wetdep_metal.build_wetdep_cell_env_mlx(
                jax_env_j=jax_env,
                cld_out3d_mx=cld_out3d_mx,
                q_cloud_mx=q_cloud_mx,
                rho_mx=rho_mx,
                cdncact_mx=mlx_ctx.get("cdncact_mx"),
                dt_f=dt_f,
                scheme_id=scheme_id,
                imp_mode=imp_mode,
                has_rate_conv_ic=has_rate_conv_ic,
            )
        else:
            mx.eval(q_mx, q_cloud_mx)
            q_cloud_j = jax.device_put(np.array(q_cloud_mx, copy=False), mps_dev)

            env_prep_fn, meta_flags = _get_wetdep_env_prep_jit(
                spec=self._spec,
                impaction_tables=self._impaction_tables,
                ks_as_cs_idx=self._mps_ks_as_cs_idx,
                scheme=self.scheme,
                below_cloud_lookup=self._below_cloud_lookup,
                incloud_impaction=self._incloud_impaction,
                stratiform_nucleation=self._stratiform_nucleation,
                in_plume_convective=self._in_plume_convective,
                has_conv=has_conv,
                has_jam_act=has_jam_act,
            )
            cell_env, ln_table, params_f, mode_meta_f = env_prep_fn(
                params,
                vec_state.temperature,
                q_cloud_j,
                dyn_diag["activated_fraction"],
                dyn_diag["air_density"],
                dyn_diag["layer_thickness"],
                jnp.asarray(dt_f, dtype=jnp.float32),
                dyn_diag["clouds"],
                dyn_diag.get("convection"),
                dyn_diag.get("pfrain"),
                dyn_diag.get("pfsnow"),
                dyn_diag.get("precip_cover"),
                dyn_diag.get("activated_cdnc"),
                dyn_diag.get("reffl"),
                dyn_diag.get("reffi"),
            )
        r_wet_mx = jam_mx[1]
        if self.scheme == "ham":
            nuc_rad_mx = jam_mx[0]
            nuc_frac_mx = jam_act_frac_mx[0]
        else:
            nuc_rad_mx = mx.zeros((1,), dtype=mx.float32)
            nuc_frac_mx = mx.zeros((1,), dtype=mx.float32)
        alt_nuc_mx = mx.zeros((1,), dtype=mx.float32)

        dq_mx, dep_flux = _wetdep_metal.run_wetdep_full_metal(
            q_stack=q_mx,
            cell_env=cell_env,
            r_wet=r_wet_mx,
            nuc_rad=nuc_rad_mx,
            nuc_frac=nuc_frac_mx,
            alt_nuc=alt_nuc_mx,
            ln_table=ln_table,
            params_f=params_f,
            mode_meta_f=mode_meta_f,
            mode_roles_i=self._mps_mode_roles,
            slot_idx=self._mps_tracer_slots,
            meta_flags=meta_flags,
            n_modes=len(self._spec.modes),
            n_slots=self._mps_n_slots,
            return_mx=True,
        )
        acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, dq_mx, mps_idx)
        stale_in_jax.update(mps_idx)
        mx.eval(acc_tr_mx)
        wet_updates = _get_wetdep_flux_only_post_jit(
            self._mps_names, self._in_plume_convective
        )(
            dep_flux,
            {k: dyn_diag[k] for k in dyn_diag if k.startswith("wet_")},
            dyn_diag.get("_conv_scav_flux") or {},
        )
        return (
            acc_u,
            acc_v,
            acc_t,
            acc_q,
            acc_tr_mx,
            {**dyn_diag, **wet_updates},
        )


_WETDEP_PREP_CACHE: dict[tuple, tuple[object, tuple[int, ...]]] = {}
_WETDEP_POST_CACHE: dict[tuple, object] = {}


def _get_wetdep_metal_prep_jit(
    *,
    spec: ModalAerosolSpec,
    impaction_tables: tuple,
    mps_names: tuple[str, ...],
    ks_as_cs_idx: tuple[int, int, int],
    scheme: str,
    below_cloud_lookup: str,
    incloud_impaction: str,
    stratiform_nucleation: str,
    nucleation_activation: str,
    in_plume_convective: bool,
    has_conv: bool,
    has_jam_act: bool,
):
    key = (
        id(spec),
        mps_names,
        scheme,
        below_cloud_lookup,
        incloud_impaction,
        stratiform_nucleation,
        nucleation_activation,
        in_plume_convective,
        has_conv,
        has_jam_act,
    )
    cached = _WETDEP_PREP_CACHE.get(key)
    if cached is not None:
        return cached

    scheme_id = {"jcm": 0, "ham_below_cloud": 1, "ham": 2}[scheme]
    bc_r7492 = 1 if below_cloud_lookup == "ham_r7492" else 0
    imp_mode = {"none": 0, "ham": 1, "ham_r7492": 2}[incloud_impaction]
    strat_nuc_mode = 0 if stratiform_nucleation == "ham" else 1
    meta_flags = (
        scheme_id,
        bc_r7492,
        imp_mode,
        strat_nuc_mode,
        1 if has_jam_act else 0,
        ks_as_cs_idx[0],
        ks_as_cs_idx[1],
        ks_as_cs_idx[2],
    )

    n_modes = len(spec.modes)
    dgnum_t = tuple(float(m.dgnum) for m in spec.modes)
    cmedr_t = tuple(float(cmedr2mmedr(m.geom_std_dev)) for m in spec.modes)
    lnsig_t = tuple(float(math.log(m.geom_std_dev)) for m in spec.modes)
    can_act_t = tuple(1.0 if m.can_activate else 0.0 for m in spec.modes)
    has_sp_t = tuple(1.0 if m.species else 0.0 for m in spec.modes)
    reads_csr_strat = stratiform_nucleation == "ham" and scheme != "ham"
    needs_alt_nuc = (
        scheme != "ham" and stratiform_nucleation != "ham" and has_jam_act
    )
    mode_short_num_names = tuple(number_name(m.short) for m in spec.modes)

    import jcm.constants as c

    @jax.jit
    def _prep(
        params,
        temperature,
        state_tr,
        run_tr,
        aer,
        activated_fraction,
        air_density,
        dz,
        dt,
        clouds,
        conv,
        jam_act,
        pfrain_in,
        pfsnow_in,
        precip_cover_in,
        activated_cdnc_in,
        reffl_in,
        reffi_in,
    ):
        zeros = jnp.zeros_like(temperature)
        dm = air_density * dz
        p_form_dm = jnp.maximum(clouds.precip_formation_rate, 0.0) * dm
        p_evap_dm = jnp.maximum(clouds.precip_evaporation_rate, 0.0) * dm
        if has_conv:
            conv_evap = jnp.clip(conv.precip_evap_fraction, 0.0, 1.0)
            conv_flux_in = conv.precip_flux
            conv_cover = conv_precip_cover(
                conv.mass_flux_up,
                conv.ktype,
                dm,
                air_density,
                params.conv_updraft_velocity,
            )
            if in_plume_convective:
                rate_conv_ic = zeros
            else:
                rate_conv_ic = conv_in_cloud_rate(
                    conv.precip_formation,
                    conv.qc_conv + conv.qi_conv,
                    air_density,
                    dz,
                    params,
                )
        else:
            conv_evap = zeros
            conv_flux_in = zeros
            conv_cover = zeros
            rate_conv_ic = zeros

        f_wat, f_ice, pice = phase_split(clouds, dt)
        cf_proc = jnp.clip(clouds.process_cloud_fraction, 0.0, 1.0)
        if scheme != "ham" and stratiform_nucleation != "ham" and not has_jam_act:
            f_comb = (1.0 - pice) * f_wat + pice * f_ice
            fallback_form_base = (
                activated_fraction
                * params.incloud_scale
                * cf_proc
                * fraction_to_rate(f_comb, dt)
            )
        else:
            fallback_form_base = zeros

        q_stack = jnp.stack(
            [
                jnp.maximum(
                    state_tr.get(nm, zeros) + dt * run_tr.get(nm, zeros), 0.0
                )
                for nm in mps_names
            ],
            axis=0,
        )
        qni_work = state_tr.get("qni", zeros) + dt * run_tr.get("qni", zeros)
        icnc = jnp.maximum(qni_work - _NUMBER_FLOOR, 0.0)

        pfrain = pfrain_in if scheme in ("ham_below_cloud", "ham") else zeros
        pfsnow = pfsnow_in if scheme in ("ham_below_cloud", "ham") else zeros
        precip_cover = (
            jnp.clip(precip_cover_in, 0.0, 1.0)
            if scheme in ("ham_below_cloud", "ham")
            else zeros
        )
        reffl = reffl_in if imp_mode != 0 else zeros
        reffi = reffi_in if imp_mode != 0 else zeros

        dummy_1d = jnp.zeros((1,), dtype=jnp.float32)
        if scheme == "ham":
            cf_tot = clouds.cloud_fraction
            qnc_work = jnp.maximum(
                state_tr.get("qnc", zeros) + dt * run_tr.get("qnc", zeros), 0.0
            )
            cdnc_incloud = qnc_work * cf_tot
            if nucleation_activation == "ham_arg":
                nuc_na = activated_cdnc_in
                nuc_rad = aer.r_dry
                nuc_frac = jam_act.number_frac
            else:
                nuc_na, nuc_frac = lin_leaitch_available_number(
                    aer.number * air_density[jnp.newaxis, ...],
                    jnp.asarray([m.can_activate for m in spec.modes]),
                    aer.r_wet,
                    jnp.asarray([m.geom_std_dev for m in spec.modes]),
                )
                nuc_rad = aer.r_wet
        else:
            cf_tot = zeros
            cdnc_incloud = zeros
            nuc_na = zeros
            nuc_rad = dummy_1d
            nuc_frac = dummy_1d

        if needs_alt_nuc:
            num_modes_work = [
                jnp.maximum(
                    state_tr.get(nm, zeros) + dt * run_tr.get(nm, zeros), 0.0
                )
                for nm in mode_short_num_names
            ]
            ice_num, ice_mass = ice_phase_fractions(spec, num_modes_work, icnc)
            alt_nuc = jnp.stack(
                [
                    jam_act.number_frac,
                    jam_act.mass_frac,
                    jnp.stack(ice_num, axis=0),
                    jnp.stack(ice_mass, axis=0),
                ],
                axis=0,
            )
        else:
            alt_nuc = dummy_1d

        ln_rows = []
        for idx_m in range(n_modes):
            ln_n, ln_v = table_log_coefficients(
                impaction_tables[idx_m],
                params.mu_water_air,
                params.impact_scale,
            )
            ln_rows.append(jnp.stack([ln_n, ln_v], axis=0))
        ln_table = jnp.stack(ln_rows, axis=0).astype(jnp.float32)

        cell_env = jnp.stack(
            [
                dm,
                p_form_dm,
                conv_evap,
                p_evap_dm,
                conv_flux_in,
                conv_cover,
                rate_conv_ic,
                f_wat,
                f_ice,
                pice,
                cf_proc,
                pfrain,
                pfsnow,
                precip_cover,
                reffl,
                reffi,
                icnc,
                temperature,
                air_density,
                cdnc_incloud,
                nuc_na,
                cf_tot,
                fallback_form_base,
            ],
            axis=0,
        )

        tmelt_f = jnp.asarray(c.tmelt, dtype=jnp.float32)
        cthomi_f = jnp.asarray(c.tmelt - 35.0, dtype=jnp.float32)
        params_f = jnp.stack(
            [
                jnp.asarray(dt, dtype=jnp.float32),
                jnp.asarray(params.incloud_scale, dtype=jnp.float32),
                jnp.asarray(params.sol_factb, dtype=jnp.float32),
                tmelt_f,
                cthomi_f,
                jnp.float32(0.0),
            ],
            axis=0,
        )

        meta_rows = []
        for idx_m in range(n_modes):
            if reads_csr_strat:
                cw = jnp.asarray(params.csr_strat_wat[idx_m], dtype=jnp.float32)
                cm = jnp.asarray(params.csr_strat_mix[idx_m], dtype=jnp.float32)
                ci = jnp.asarray(params.csr_strat_ice[idx_m], dtype=jnp.float32)
            else:
                cw = cm = ci = jnp.float32(0.0)
            meta_rows.append(
                jnp.stack(
                    [
                        jnp.float32(dgnum_t[idx_m]),
                        jnp.float32(cmedr_t[idx_m]),
                        jnp.float32(lnsig_t[idx_m]),
                        jnp.float32(can_act_t[idx_m]),
                        jnp.float32(has_sp_t[idx_m]),
                        cw,
                        cm,
                        ci,
                    ],
                    axis=0,
                )
            )
        mode_meta_f = jnp.concatenate(meta_rows, axis=0)
        return (
            q_stack,
            cell_env,
            aer.r_wet,
            nuc_rad,
            nuc_frac,
            alt_nuc,
            ln_table,
            params_f,
            mode_meta_f,
        )

    out = (_prep, meta_flags)
    _WETDEP_PREP_CACHE[key] = out
    return out


def _accumulate_wet_flux_from_1d(
    wet_diag: dict,
    dep_flux: jax.Array,
    species_indices: dict[str, tuple[int, ...]],
    in_plume_convective: bool,
    conv_scav: dict,
):
    from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
        DEPOSITED_SPECIES,
        _species_of,
    )

    horiz = dep_flux.shape[1:]
    dtype = dep_flux.dtype
    out_wet = dict(wet_diag)
    for sp in DEPOSITED_SPECIES:
        wkey = f"wet_{sp}"
        prev = out_wet.get(wkey)
        if prev is None:
            prev = jnp.zeros(horiz, dtype=dtype)
        idxs = species_indices[sp]
        if idxs:
            contrib = dep_flux[idxs[0]]
            for k_i in idxs[1:]:
                contrib = contrib + dep_flux[k_i]
            out_wet[wkey] = prev + contrib
        else:
            out_wet[wkey] = prev
    if in_plume_convective and conv_scav:
        for nm, flx in conv_scav.items():
            species = _species_of(nm)
            if species in DEPOSITED_SPECIES:
                wkey = f"wet_{species}"
                out_wet[wkey] = out_wet[wkey] + flx
    return out_wet


def _get_wetdep_post_jit(names: tuple[str, ...], in_plume_convective: bool):
    key = (names, in_plume_convective)
    fn = _WETDEP_POST_CACHE.get(key)
    if fn is not None:
        return fn

    from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
        DEPOSITED_SPECIES,
        _species_of,
    )

    species_indices = {
        sp: tuple(k for k, nm in enumerate(names) if _species_of(nm) == sp)
        for sp in DEPOSITED_SPECIES
    }

    @jax.jit
    def _post(
        net_dq,
        dep_flux,
        u_wind,
        v_wind,
        temperature,
        specific_humidity,
        wet_diag,
        conv_scav,
    ):
        tracer_tends = {nm: net_dq[k] for k, nm in enumerate(names)}
        tendency = PhysicsTendency(
            u_wind=jnp.zeros_like(u_wind),
            v_wind=jnp.zeros_like(v_wind),
            temperature=jnp.zeros_like(temperature),
            specific_humidity=jnp.zeros_like(specific_humidity),
            tracers=tracer_tends,
        )
        out_wet = _accumulate_wet_flux_from_1d(
            wet_diag, dep_flux, species_indices, in_plume_convective, conv_scav
        )
        return tendency, out_wet

    _WETDEP_POST_CACHE[key] = _post
    return _post


_WETDEP_STACKED_PREP_CACHE: dict[tuple, tuple[object, tuple[int, ...]]] = {}
_WETDEP_STACKED_POST_CACHE: dict[tuple, object] = {}


def _get_wetdep_stacked_prep_jit(
    *,
    spec: ModalAerosolSpec,
    impaction_tables: tuple,
    mps_names: tuple[str, ...],
    ks_as_cs_idx: tuple[int, int, int],
    scheme: str,
    below_cloud_lookup: str,
    incloud_impaction: str,
    stratiform_nucleation: str,
    nucleation_activation: str,
    in_plume_convective: bool,
    has_conv: bool,
    has_jam_act: bool,
    present_pairs: tuple[tuple[str, int], ...],
):
    key = (
        id(spec),
        mps_names,
        scheme,
        below_cloud_lookup,
        incloud_impaction,
        stratiform_nucleation,
        nucleation_activation,
        in_plume_convective,
        has_conv,
        has_jam_act,
        present_pairs,
    )
    cached = _WETDEP_STACKED_PREP_CACHE.get(key)
    if cached is not None:
        return cached

    inner_prep, meta_flags = _get_wetdep_metal_prep_jit(
        spec=spec,
        impaction_tables=impaction_tables,
        mps_names=mps_names,
        ks_as_cs_idx=ks_as_cs_idx,
        scheme=scheme,
        below_cloud_lookup=below_cloud_lookup,
        incloud_impaction=incloud_impaction,
        stratiform_nucleation=stratiform_nucleation,
        nucleation_activation=nucleation_activation,
        in_plume_convective=in_plume_convective,
        has_conv=has_conv,
        has_jam_act=has_jam_act,
    )

    @jax.jit
    def _prep_stacked(
        params,
        temperature,
        state_tr_stack,
        acc_tr_stack,
        aer,
        activated_fraction,
        air_density,
        dz,
        dt,
        clouds,
        conv,
        jam_act,
        pfrain_in,
        pfsnow_in,
        precip_cover_in,
        activated_cdnc_in,
        reffl_in,
        reffi_in,
    ):
        state_tr = {nm: state_tr_stack[idx] for nm, idx in present_pairs}
        run_tr = {nm: acc_tr_stack[idx] for nm, idx in present_pairs}
        return inner_prep(
            params,
            temperature,
            state_tr,
            run_tr,
            aer,
            activated_fraction,
            air_density,
            dz,
            dt,
            clouds,
            conv,
            jam_act,
            pfrain_in,
            pfsnow_in,
            precip_cover_in,
            activated_cdnc_in,
            reffl_in,
            reffi_in,
        )

    out = (_prep_stacked, meta_flags)
    _WETDEP_STACKED_PREP_CACHE[key] = out
    return out


def _get_wetdep_stacked_post_jit(
    names: tuple[str, ...],
    in_plume_convective: bool,
):
    key = (names, in_plume_convective)
    fn = _WETDEP_STACKED_POST_CACHE.get(key)
    if fn is not None:
        return fn

    from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
        DEPOSITED_SPECIES,
        _species_of,
    )

    n_names = len(names)
    species_indices = {
        sp: tuple(k for k, nm in enumerate(names) if _species_of(nm) == sp)
        for sp in DEPOSITED_SPECIES
    }

    @jax.jit
    def _post_stacked(
        acc_sub,
        net_dq,
        dep_flux,
        wet_diag,
        conv_scav,
    ):
        new_acc_sub = tuple(acc_sub[k] + net_dq[k] for k in range(n_names))
        out_wet = _accumulate_wet_flux_from_1d(
            wet_diag, dep_flux, species_indices, in_plume_convective, conv_scav
        )
        return new_acc_sub, out_wet

    _WETDEP_STACKED_POST_CACHE[key] = _post_stacked
    return _post_stacked


def _get_wetdep_env_prep_jit(
    *,
    spec: ModalAerosolSpec,
    impaction_tables: tuple,
    ks_as_cs_idx: tuple[int, int, int],
    scheme: str,
    below_cloud_lookup: str,
    incloud_impaction: str,
    stratiform_nucleation: str,
    in_plume_convective: bool,
    has_conv: bool,
    has_jam_act: bool,
):
    key = (
        "env_only",
        id(spec),
        ks_as_cs_idx,
        scheme,
        below_cloud_lookup,
        incloud_impaction,
        stratiform_nucleation,
        in_plume_convective,
        has_conv,
        has_jam_act,
    )
    cached = _WETDEP_PREP_CACHE.get(key)
    if cached is not None:
        return cached

    scheme_id = {"jcm": 0, "ham_below_cloud": 1, "ham": 2}[scheme]
    bc_r7492 = 1 if below_cloud_lookup == "ham_r7492" else 0
    imp_mode = {"none": 0, "ham": 1, "ham_r7492": 2}[incloud_impaction]
    strat_nuc_mode = 0 if stratiform_nucleation == "ham" else 1
    meta_flags = (
        scheme_id,
        bc_r7492,
        imp_mode,
        strat_nuc_mode,
        1 if has_jam_act else 0,
        ks_as_cs_idx[0],
        ks_as_cs_idx[1],
        ks_as_cs_idx[2],
    )

    n_modes = len(spec.modes)
    dgnum_t = tuple(float(m.dgnum) for m in spec.modes)
    cmedr_t = tuple(float(cmedr2mmedr(m.geom_std_dev)) for m in spec.modes)
    lnsig_t = tuple(float(math.log(m.geom_std_dev)) for m in spec.modes)
    can_act_t = tuple(1.0 if m.can_activate else 0.0 for m in spec.modes)
    has_sp_t = tuple(1.0 if m.species else 0.0 for m in spec.modes)
    reads_csr_strat = stratiform_nucleation == "ham" and scheme != "ham"

    import jcm.constants as c

    @jax.jit
    def _prep_env(
        params,
        temperature,
        q_cloud_j,
        activated_fraction,
        air_density,
        dz,
        dt,
        clouds,
        conv,
        pfrain_in,
        pfsnow_in,
        precip_cover_in,
        activated_cdnc_in,
        reffl_in,
        reffi_in,
    ):
        zeros = jnp.zeros_like(temperature)
        dm = air_density * dz
        p_form_dm = jnp.maximum(clouds.precip_formation_rate, 0.0) * dm
        p_evap_dm = jnp.maximum(clouds.precip_evaporation_rate, 0.0) * dm
        if has_conv:
            conv_evap = jnp.clip(conv.precip_evap_fraction, 0.0, 1.0)
            conv_flux_in = conv.precip_flux
            conv_cover = conv_precip_cover(
                conv.mass_flux_up,
                conv.ktype,
                dm,
                air_density,
                params.conv_updraft_velocity,
            )
            if in_plume_convective:
                rate_conv_ic = zeros
            else:
                rate_conv_ic = conv_in_cloud_rate(
                    conv.precip_formation,
                    conv.qc_conv + conv.qi_conv,
                    air_density,
                    dz,
                    params,
                )
        else:
            conv_evap = zeros
            conv_flux_in = zeros
            conv_cover = zeros
            rate_conv_ic = zeros

        f_wat, f_ice, pice = phase_split(clouds, dt)
        cf_proc = jnp.clip(clouds.process_cloud_fraction, 0.0, 1.0)
        if scheme != "ham" and stratiform_nucleation != "ham" and not has_jam_act:
            f_comb = (1.0 - pice) * f_wat + pice * f_ice
            fallback_form_base = (
                activated_fraction
                * params.incloud_scale
                * cf_proc
                * fraction_to_rate(f_comb, dt)
            )
        else:
            fallback_form_base = zeros

        icnc = jnp.maximum(q_cloud_j[0] - _NUMBER_FLOOR, 0.0)
        pfrain = pfrain_in if scheme in ("ham_below_cloud", "ham") else zeros
        pfsnow = pfsnow_in if scheme in ("ham_below_cloud", "ham") else zeros
        precip_cover = (
            jnp.clip(precip_cover_in, 0.0, 1.0)
            if scheme in ("ham_below_cloud", "ham")
            else zeros
        )
        reffl = reffl_in if imp_mode != 0 else zeros
        reffi = reffi_in if imp_mode != 0 else zeros

        if scheme == "ham":
            cf_tot = clouds.cloud_fraction
            cdnc_incloud = jnp.maximum(q_cloud_j[1], 0.0) * cf_tot
            nuc_na = activated_cdnc_in
        else:
            cf_tot = zeros
            cdnc_incloud = zeros
            nuc_na = zeros

        ln_rows = []
        for idx_m in range(n_modes):
            ln_n, ln_v = table_log_coefficients(
                impaction_tables[idx_m],
                params.mu_water_air,
                params.impact_scale,
            )
            ln_rows.append(jnp.stack([ln_n, ln_v], axis=0))
        ln_table = jnp.stack(ln_rows, axis=0).astype(jnp.float32)

        cell_env = jnp.stack(
            [
                dm,
                p_form_dm,
                conv_evap,
                p_evap_dm,
                conv_flux_in,
                conv_cover,
                rate_conv_ic,
                f_wat,
                f_ice,
                pice,
                cf_proc,
                pfrain,
                pfsnow,
                precip_cover,
                reffl,
                reffi,
                icnc,
                temperature,
                air_density,
                cdnc_incloud,
                nuc_na,
                cf_tot,
                fallback_form_base,
            ],
            axis=0,
        )

        tmelt_f = jnp.asarray(c.tmelt, dtype=jnp.float32)
        cthomi_f = jnp.asarray(c.tmelt - 35.0, dtype=jnp.float32)
        params_f = jnp.stack(
            [
                jnp.asarray(dt, dtype=jnp.float32),
                jnp.asarray(params.incloud_scale, dtype=jnp.float32),
                jnp.asarray(params.sol_factb, dtype=jnp.float32),
                tmelt_f,
                cthomi_f,
                jnp.float32(0.0),
            ],
            axis=0,
        )

        meta_rows = []
        for idx_m in range(n_modes):
            if reads_csr_strat:
                cw = jnp.asarray(params.csr_strat_wat[idx_m], dtype=jnp.float32)
                cm = jnp.asarray(params.csr_strat_mix[idx_m], dtype=jnp.float32)
                ci = jnp.asarray(params.csr_strat_ice[idx_m], dtype=jnp.float32)
            else:
                cw = cm = ci = jnp.float32(0.0)
            meta_rows.append(
                jnp.stack(
                    [
                        jnp.float32(dgnum_t[idx_m]),
                        jnp.float32(cmedr_t[idx_m]),
                        jnp.float32(lnsig_t[idx_m]),
                        jnp.float32(can_act_t[idx_m]),
                        jnp.float32(has_sp_t[idx_m]),
                        cw,
                        cm,
                        ci,
                    ],
                    axis=0,
                )
            )
        mode_meta_f = jnp.concatenate(meta_rows, axis=0)
        return cell_env, ln_table, params_f, mode_meta_f

    out = (_prep_env, meta_flags)
    _WETDEP_PREP_CACHE[key] = out
    return out


def _get_wetdep_flux_only_post_jit(
    names: tuple[str, ...],
    in_plume_convective: bool,
):
    key = ("flux_only", names, in_plume_convective)
    fn = _WETDEP_STACKED_POST_CACHE.get(key)
    if fn is not None:
        return fn

    from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
        DEPOSITED_SPECIES,
        _species_of,
    )

    species_indices = {
        sp: tuple(k for k, nm in enumerate(names) if _species_of(nm) == sp)
        for sp in DEPOSITED_SPECIES
    }

    @jax.jit
    def _post_flux(dep_flux, wet_diag, conv_scav):
        return _accumulate_wet_flux_from_1d(
            wet_diag, dep_flux, species_indices, in_plume_convective, conv_scav
        )

    _WETDEP_STACKED_POST_CACHE[key] = _post_flux
    return _post_flux


def _get_wetdep_mlx_compact_prep_jit(
    *,
    spec: ModalAerosolSpec,
    impaction_tables: tuple,
    ks_as_cs_idx: tuple[int, int, int],
    scheme: str,
    below_cloud_lookup: str,
    incloud_impaction: str,
    stratiform_nucleation: str,
    in_plume_convective: bool,
    has_conv: bool,
    has_jam_act: bool,
):
    key = (
        "mlx_compact_env",
        id(spec),
        ks_as_cs_idx,
        scheme,
        below_cloud_lookup,
        incloud_impaction,
        stratiform_nucleation,
        in_plume_convective,
        has_conv,
        has_jam_act,
    )
    cached = _WETDEP_PREP_CACHE.get(key)
    if cached is not None:
        return cached

    scheme_id = {"jcm": 0, "ham_below_cloud": 1, "ham": 2}[scheme]
    bc_r7492 = 1 if below_cloud_lookup == "ham_r7492" else 0
    imp_mode = {"none": 0, "ham": 1, "ham_r7492": 2}[incloud_impaction]
    strat_nuc_mode = 0 if stratiform_nucleation == "ham" else 1
    meta_flags = (
        scheme_id,
        bc_r7492,
        imp_mode,
        strat_nuc_mode,
        1 if has_jam_act else 0,
        ks_as_cs_idx[0],
        ks_as_cs_idx[1],
        ks_as_cs_idx[2],
    )

    n_modes = len(spec.modes)
    dgnum_t = tuple(float(m.dgnum) for m in spec.modes)
    cmedr_t = tuple(float(cmedr2mmedr(m.geom_std_dev)) for m in spec.modes)
    lnsig_t = tuple(float(math.log(m.geom_std_dev)) for m in spec.modes)
    can_act_t = tuple(1.0 if m.can_activate else 0.0 for m in spec.modes)
    has_sp_t = tuple(1.0 if m.species else 0.0 for m in spec.modes)
    reads_csr_strat = stratiform_nucleation == "ham" and scheme != "ham"

    import jcm.constants as c

    @jax.jit
    def _prep_compact(
        params,
        temperature,
        air_density,
        dz,
        dt,
        clouds,
        conv,
    ):
        zeros = jnp.zeros_like(temperature)
        dm = air_density * dz
        if has_conv:
            conv_evap = jnp.clip(conv.precip_evap_fraction, 0.0, 1.0)
            conv_flux_in = conv.precip_flux
            conv_cover = conv_precip_cover(
                conv.mass_flux_up,
                conv.ktype,
                dm,
                air_density,
                params.conv_updraft_velocity,
            )
            env_list = [
                temperature,
                dz,
                clouds.qc,
                clouds.qi,
                conv_evap,
                conv_flux_in,
                conv_cover,
            ]
            if not in_plume_convective:
                env_list.append(
                    conv_in_cloud_rate(
                        conv.precip_formation,
                        conv.qc_conv + conv.qi_conv,
                        air_density,
                        dz,
                        params,
                    )
                )
        else:
            env_list = [
                temperature,
                dz,
                clouds.qc,
                clouds.qi,
                zeros,
                zeros,
                zeros,
            ]

        jax_env = jnp.stack(
            [jnp.asarray(x, jnp.float32) for x in env_list], axis=0
        )

        ln_rows = []
        for idx_m in range(n_modes):
            ln_n, ln_v = table_log_coefficients(
                impaction_tables[idx_m],
                params.mu_water_air,
                params.impact_scale,
            )
            ln_rows.append(jnp.stack([ln_n, ln_v], axis=0))
        ln_table = jnp.stack(ln_rows, axis=0).astype(jnp.float32)

        tmelt_f = jnp.asarray(c.tmelt, dtype=jnp.float32)
        cthomi_f = jnp.asarray(c.tmelt - 35.0, dtype=jnp.float32)
        params_f = jnp.stack(
            [
                jnp.asarray(dt, dtype=jnp.float32),
                jnp.asarray(params.incloud_scale, dtype=jnp.float32),
                jnp.asarray(params.sol_factb, dtype=jnp.float32),
                tmelt_f,
                cthomi_f,
                jnp.float32(0.0),
            ],
            axis=0,
        )

        meta_rows = []
        for idx_m in range(n_modes):
            if reads_csr_strat:
                cw = jnp.asarray(params.csr_strat_wat[idx_m], dtype=jnp.float32)
                cm = jnp.asarray(params.csr_strat_mix[idx_m], dtype=jnp.float32)
                ci = jnp.asarray(params.csr_strat_ice[idx_m], dtype=jnp.float32)
            else:
                cw = cm = ci = jnp.float32(0.0)
            meta_rows.append(
                jnp.stack(
                    [
                        jnp.float32(dgnum_t[idx_m]),
                        jnp.float32(cmedr_t[idx_m]),
                        jnp.float32(lnsig_t[idx_m]),
                        jnp.float32(can_act_t[idx_m]),
                        jnp.float32(has_sp_t[idx_m]),
                        cw,
                        cm,
                        ci,
                    ],
                    axis=0,
                )
            )
        mode_meta_f = jnp.concatenate(meta_rows, axis=0)
        return jax_env, ln_table, params_f, mode_meta_f

    out = (_prep_compact, meta_flags)
    _WETDEP_PREP_CACHE[key] = out
    return out


_WETDEP_PARAMS_MX_CACHE: dict[tuple, tuple] = {}


@jax.jit
def _pack_wetdep_qc_qi_jit(qc, qi):
    return jnp.stack(
        [jnp.asarray(qc, jnp.float32), jnp.asarray(qi, jnp.float32)], axis=0
    )


def _get_wetdep_params_only_jit(
    *,
    spec: ModalAerosolSpec,
    impaction_tables: tuple,
    ks_as_cs_idx: tuple[int, int, int],
    scheme: str,
    below_cloud_lookup: str,
    incloud_impaction: str,
    stratiform_nucleation: str,
    has_jam_act: bool,
):
    key = (
        "mlx_params_only",
        id(spec),
        ks_as_cs_idx,
        scheme,
        below_cloud_lookup,
        incloud_impaction,
        stratiform_nucleation,
        has_jam_act,
    )
    cached = _WETDEP_PREP_CACHE.get(key)
    if cached is not None:
        return cached

    scheme_id = {"jcm": 0, "ham_below_cloud": 1, "ham": 2}[scheme]
    bc_r7492 = 1 if below_cloud_lookup == "ham_r7492" else 0
    imp_mode = {"none": 0, "ham": 1, "ham_r7492": 2}[incloud_impaction]
    strat_nuc_mode = 0 if stratiform_nucleation == "ham" else 1
    meta_flags = (
        scheme_id,
        bc_r7492,
        imp_mode,
        strat_nuc_mode,
        1 if has_jam_act else 0,
        ks_as_cs_idx[0],
        ks_as_cs_idx[1],
        ks_as_cs_idx[2],
    )

    n_modes = len(spec.modes)
    dgnum_t = tuple(float(m.dgnum) for m in spec.modes)
    cmedr_t = tuple(float(cmedr2mmedr(m.geom_std_dev)) for m in spec.modes)
    lnsig_t = tuple(float(math.log(m.geom_std_dev)) for m in spec.modes)
    can_act_t = tuple(1.0 if m.can_activate else 0.0 for m in spec.modes)
    has_sp_t = tuple(1.0 if m.species else 0.0 for m in spec.modes)
    reads_csr_strat = stratiform_nucleation == "ham" and scheme != "ham"

    import jcm.constants as c

    @jax.jit
    def _prep_params(params, dt):
        ln_rows = []
        for idx_m in range(n_modes):
            ln_n, ln_v = table_log_coefficients(
                impaction_tables[idx_m],
                params.mu_water_air,
                params.impact_scale,
            )
            ln_rows.append(jnp.stack([ln_n, ln_v], axis=0))
        ln_table = jnp.stack(ln_rows, axis=0).astype(jnp.float32)

        params_f = jnp.stack(
            [
                jnp.asarray(dt, dtype=jnp.float32),
                jnp.asarray(params.incloud_scale, dtype=jnp.float32),
                jnp.asarray(params.sol_factb, dtype=jnp.float32),
                jnp.asarray(c.tmelt, dtype=jnp.float32),
                jnp.asarray(c.tmelt - 35.0, dtype=jnp.float32),
                jnp.float32(0.0),
            ],
            axis=0,
        )

        meta_rows = []
        for idx_m in range(n_modes):
            if reads_csr_strat:
                cw = jnp.asarray(params.csr_strat_wat[idx_m], dtype=jnp.float32)
                cm = jnp.asarray(params.csr_strat_mix[idx_m], dtype=jnp.float32)
                ci = jnp.asarray(params.csr_strat_ice[idx_m], dtype=jnp.float32)
            else:
                cw = cm = ci = jnp.float32(0.0)
            meta_rows.append(
                jnp.stack(
                    [
                        jnp.float32(dgnum_t[idx_m]),
                        jnp.float32(cmedr_t[idx_m]),
                        jnp.float32(lnsig_t[idx_m]),
                        jnp.float32(can_act_t[idx_m]),
                        jnp.float32(has_sp_t[idx_m]),
                        cw,
                        cm,
                        ci,
                    ],
                    axis=0,
                )
            )
        mode_meta_f = jnp.concatenate(meta_rows, axis=0)
        return ln_table, params_f, mode_meta_f

    out = (_prep_params, meta_flags)
    _WETDEP_PREP_CACHE[key] = out
    return out
