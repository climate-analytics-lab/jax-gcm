"""Tegen/HAMMOZ wind-erosion dust emission.

Port of the MPI-BGC dust scheme ``mo_ham_dust.f90`` (``bgc_dust_initialize``,
``bgc_dust_calc_emis``) as configured by HAM2 (``ndust = 4``): a size-resolved
Marticorena-Bergametti (1995) saltation flux over a 191-class soil size grid
and a per-cell mixture of prescribed soil textures, sandblasted into an
emitted spectrum and integrated onto the population's own emission windows —
MAM4's accumulation/coarse by default, or M7's insoluble accumulation/coarse
with HAM's own fixed-radius number conversion when ``spec.dust_emission`` is
set (:class:`DustEmissionPolicy`, :func:`m7_dust_emission_policy`).

The chain, in CGS as the Fortran is (cm, cm/s, g, g cm⁻² s⁻¹):

* ``u* = vk·U10/ln(ZZ/z0)``                              MB95 (15)
* ``u*t(D)`` from the friction Reynolds number            MB95 (5)-(7)
* ``srel(D)``, ``srelV(D)`` from four lognormal soil populations per texture
                                                          MB95 (29)-(32)
* ``F(j,D) = srel·(1+R)²·(1−R)·cd·u*³·α_j``, ``R = u*t·s/u*``
                                                          MB95 (28)/(33), Tegen (2002) (3)
* sandblasting: each class ``k > 1`` redistributes over classes ``1…k`` in
  proportion to ``srelV``
* ``flux = Σ_bins · (1 − snow_cover) · pot_source``, zeroed where the soil is
  saturated.

Five prescribed fields drive it, all on the model grid (see
:mod:`jcm.forcing`): ``dust_source`` (monthly effective-LAI erodible fraction,
the gate *and* a linear factor), ``dust_preferential`` (paleolake area fraction,
a texture swap), ``dust_soil_types`` (nine texture area fractions),
``dust_regions`` (the 1-8 tuning index) and ``dust_roughness`` (the satellite
map, live only on the ``ndurough = 0`` sensitivity path — the Fortran reads it
every month and then overwrites it with the constant). A sixth,
``dust_msg`` (the MSG-SEVIRI Saharan dust-source-activation frequency), drives
the Sahara-source override live only on ``ndust = 5`` (:attr:`DustParameters.
use_msg_source`).

Two land fields gate the flux on top of those: the snow cover and the
ECHAM-like relative soil wetness ``ws/wsmx`` the saturation cut-off is defined
against. With the SLIM land (``land_model: slim``) they are the snow and water
buckets (:func:`slim_dust_gates`); with the prescribed land, ``snowc_am`` and
``soilw_rel`` (#787). A forcing without ``soilw_rel`` leaves that cut-off
inert and says so.

Documented in ``docs/source/science/aerosol.md``; the ``U10 = 10 m/s`` texture
switch is a hard step with zero gradient (#664).
"""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import Any, ClassVar, Mapping

import jax.numpy as jnp
import numpy as np
from flax import nnx, struct

from jcm.guarded_math import guarded_power, masked_divide
from jcm.forcing import land_snow_cover
from jcm.physics.surface.slim.slim_term import SLIM_LAND_KEY
from jcm.physics.aerosol.jam.emissions.distributors import distribute_surface_flux
from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
    accumulate_emission_fluxes, emission_flux_keys)
from jcm.physics.aerosol.jam.emissions.surface_wind import (
    MODEL_LEVEL_WIND_KEY, wind_10m)
from jcm.physics.aerosol.jam.microphysics.mam4_data import MAM4_SPEC
from jcm.physics.aerosol.jam.population import ModalAerosolSpec
from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name
from jcm.physics.physics_term import (
    PhysicsTendency, PhysicsTerm, with_field_overrides)

logger = logging.getLogger(__name__)

# --- structural constants (mo_ham_dust.f90 declaration block), CGS ----------
#: Soil size grid: 50 classes per decade from 0.2 µm; the Fortran's
#: ``DO WHILE (D <= Dmax + 1e-5)`` fills 191 of the 192 allocated classes.
DMIN = 2.0e-5          # cm
DMAX = 0.130           # cm
DSTEP = math.log(10.0) / 50.0
NCLASS = 191
ROA = 0.001227         # air density [g/cm³]
ROP = 2.65             # soil particle density [g/cm³]
VK = 0.4               # von Karman
ZZ = 1000.0            # reference height for the u* log law [cm]
GRAV_CGS = 9.80665 * 100.0
#: Flux dimensioning parameter ``cd = roa/(g·100)``, MB95 (33).
CD = ROA / GRAV_CGS
#: Above this 10 m wind the preferential source emits the clay (type 11)
#: spectrum instead of the silt (type 10) one — a hard step, see module docstring.
HIGH_WIND_MS = 10.0

#: MAM4 emission windows, dry diameter [µm]. The 10 µm edge is MAM4's own
#: coarse-mode convention, not HAM's: ``mo_ham_m7_emissions::ham_m7_dust_emis``
#: sums BGC-dust tracer 1 into M7's insoluble accumulation mode and tracers
#: 2-4 into its insoluble coarse mode (``min_ai``/``max_ai`` = 1,
#: ``min_ci``/``max_ci`` = 2, 4), so HAM's emitted mass is everything below its
#: tracer-4 edge — 15.887 µm on the ``Dmin`` 0.2 µm, ``Dstep`` ln-grid of
#: ``mo_ham_dust``. Tracers 5-8 (the "super-coarse mode", up to 1300 µm) are
#: computed and printed but never enter the aerosol. Mass above
#: ``SUPERCOARSE_UM`` is therefore discarded here for the same reason HAM
#: discards its tracers 5-8, but at a lower edge; the 10-15.887 µm slice
#: between the two conventions is 47 % of HAM's window in a jcm T63 year, and
#: ``docs/source/science/aerosol.md`` uses it to convert HAM's published
#: budget for comparison.
ACCUM_UM = (0.1, 1.0)
COARSE_UM = (1.0, 10.0)
SUPERCOARSE_UM = 10.0

#: Per-column diagnostic: the emitted mass flux discarded above
#: ``SUPERCOARSE_UM`` [kg/m²/s]. Not an ``emi_``/``emis_`` name — those prefixes
#: select emission fluxes in the forcing reader and the burden report, and this
#: mass deliberately never enters a tracer.
DUST_SUPERCOARSE_KEY = "dust_supercoarse_flux"

#: Per-column relative soil wetness the saturation cut-off actually read
#: (ECHAM ``ws/wsmx``; 0 where the forcing supplies none).
DUST_WETNESS_KEY = "dust_soil_wetness"
#: Per-column 1/0 flag: the column would emit if the soil were dry. It is the
#: emitted mass recomputed with the wetness cut-off removed and everything else
#: in place — the ``u*`` pre-gate, the per-class thresholds, the snow cover and
#: the erodible fraction — rather than the cheap ``u*`` pre-gate alone, which
#: is true in columns that emit nothing whatever the wetness (snow-covered, or
#: over the pre-gate but under every class threshold) and would dilute the
#: statistic. Published alongside the wetness so the cut-off's firing frequency
#: is measurable as a conditional one, ``mean(wetness > w0 | gate)``, instead of
#: being averaged over the ocean and the forests where it is meaningless.
DUST_SALTATION_GATE_KEY = "dust_saltation_gate"

#: The 17×14 soil table of ``mo_ham_dust.f90::set_dust_data``: four
#: ``(D_med [cm], σ_g, mass fraction)`` populations, then α [cm⁻¹] (the
#: vertical:horizontal flux ratio) and the residual soil moisture. Rows 5, 7, 8,
#: 9 and 12 are never referenced by the flux.
SOIL_TABLE = np.array([
    [0.0707, 2.0, 0.43, 0.0158, 2.0, 0.40, 0.0015, 2.0, 0.17, 0.0002, 2.0, 0.00, 2.1e-06, 0.20],
    [0.0707, 2.0, 0.00, 0.0158, 2.0, 0.37, 0.0015, 2.0, 0.33, 0.0002, 2.0, 0.30, 4.0e-06, 0.25],
    [0.0707, 2.0, 0.00, 0.0158, 2.0, 0.00, 0.0015, 2.0, 0.33, 0.0002, 2.0, 0.67, 1.0e-07, 0.50],
    [0.0707, 2.0, 0.10, 0.0158, 2.0, 0.50, 0.0015, 2.0, 0.20, 0.0002, 2.0, 0.20, 2.7e-06, 0.23],
    [0.0707, 2.0, 0.00, 0.0158, 2.0, 0.50, 0.0015, 2.0, 0.12, 0.0002, 2.0, 0.38, 2.8e-06, 0.25],
    [0.0707, 2.0, 0.00, 0.0158, 2.0, 0.27, 0.0015, 2.0, 0.25, 0.0002, 2.0, 0.48, 1.0e-07, 0.36],
    [0.0707, 2.0, 0.23, 0.0158, 2.0, 0.23, 0.0015, 2.0, 0.19, 0.0002, 2.0, 0.35, 2.5e-06, 0.25],
    [0.0707, 2.0, 0.25, 0.0158, 2.0, 0.25, 0.0015, 2.0, 0.25, 0.0002, 2.0, 0.25, 0.0, 0.50],
    [0.0707, 2.0, 0.25, 0.0158, 2.0, 0.25, 0.0015, 2.0, 0.25, 0.0002, 2.0, 0.25, 0.0, 0.50],
    [0.0707, 2.0, 0.00, 0.0158, 2.0, 0.00, 0.0015, 2.0, 1.00, 0.0002, 2.0, 0.00, 1.0e-05, 0.25],
    [0.0707, 2.0, 0.00, 0.0158, 2.0, 0.00, 0.0015, 2.0, 0.00, 0.0002, 2.0, 1.00, 1.0e-05, 0.25],
    [0.0707, 2.0, 0.00, 0.0158, 2.0, 0.00, 0.0027, 2.0, 1.00, 0.0002, 2.0, 0.00, 1.0e-05, 0.25],
    [0.0442, 1.5, 0.03, 0.0084, 1.5, 0.85, 0.0015, 2.0, 0.11, 0.0002, 2.0, 0.02, 1.9e-06, 0.12],
    [0.0450, 1.5, 0.00, 0.0070, 1.5, 0.33, 0.0015, 2.0, 0.50, 0.0002, 2.0, 0.17, 1.9e-04, 0.15],
    [0.0457, 1.8, 0.31, 0.0086, 1.5, 0.22, 0.0015, 2.0, 0.34, 0.0002, 2.0, 0.12, 3.9e-05, 0.13],
    [0.0293, 1.8, 0.39, 0.0090, 1.5, 0.16, 0.0015, 2.0, 0.35, 0.0002, 2.0, 0.10, 3.1e-05, 0.13],
    [0.0305, 1.5, 0.46, 0.0101, 1.5, 0.41, 0.0015, 2.0, 0.10, 0.0002, 2.0, 0.03, 2.8e-06, 0.12],
])
ALPHA_COL = 12
WRES_COL = 13

#: Soil-type file variables, in the order :class:`DustEmissions` consumes them.
#: Type 1 (coarse) is NOT in the file — it is the residual ``1 − Σ`` (and, under
#: ``k_dust_easo = 2``, the East-Asian total).
SOIL_TYPE_VARS = ("type2", "type3", "type4", "type6",
                  "type13", "type14", "type15", "type16", "type17")
#: The nine file fields as 1-based soil-table rows.
SOIL_TYPE_INDEX = (2, 3, 4, 6, 13, 14, 15, 16, 17)
#: The East-Asian subset (Laurent et al. 2006 / Cheng et al. 2008 textures).
EAST_ASIA_INDEX = (13, 14, 15, 16, 17)

#: ``(flux texture, spectrum texture)`` rows of the per-cell mixture, 1-based.
#: The last two are the preferential source, which takes its flux magnitude from
#: type 10 (silt) always and its emitted spectrum from type 10 below
#: ``HIGH_WIND_MS`` and type 11 (clay) above it.
MIXTURE_ROWS = ((1, 1), (2, 2), (3, 3), (4, 4), (6, 6),
                (13, 13), (14, 14), (15, 15), (16, 16), (17, 17),
                (10, 10), (10, 11))
_N_EAST_ASIA_ROWS = len(EAST_ASIA_INDEX)

#: Global multiplier on HAM's ``ndust = 4`` T63 regional threshold vector —
#: the single degree of freedom through which jcm calibrates its dust budget
#: (#808). It scales the saltation THRESHOLD and emission lives in the far tail
#: of the wind distribution, so it absorbs the host's wind climate; a *smaller*
#: value emits MORE. One scalar, because HAM's eight regional parameters cannot
#: be identified from global and zonal dust AOD: the regional ratios stay HAM's.
#: It applies to the ``ndust = 4`` T63 vector alone, the only grid carrying
#: native HAMMOZ source fields (#810). 0.85 is the JAM-MAM4 host's value on
#: the SLIM land (``docs/source/design/jam_aerosol_retune.md``, "The
#: structural refit"): the v3.1 joint fit's 0.720 was set against the bucket
#: land, and on SLIM's equilibrated soil moisture and roughness it emits 2700
#: Tg/yr with a 98 mg/m2 burden (AeroCom 1640 / 37.6); 0.80 still leaves 1910
#: Tg/yr and 63 mg/m2 (both release years at T63 L47). The annual response is
#: log-linear in the scale (-4.3 per unit for the emission, -5.5 for the
#: burden). At 0.85 the release year emits 1614 Tg/yr with a 55.5 mg/m2 burden
#: at T63 L47 and 1019 Tg/yr with 32.7 mg/m2 at T63 L95.
NDUSCALE_JCM_T63_SCALE = 0.85

#: Number of regions in ``dust_regions.nc`` (1 = everywhere else, 2 = N America,
#: 3 = S America, 4 = N Africa, 5 = S Africa, 6 = Middle East, 7 = Asia,
#: 8 = Australia; Huneeus et al. 2011).
N_REGIONS = 8


def soil_diameters() -> np.ndarray:
    """Return the 191 soil-class diameters [cm], ``D_k = Dmin·exp((k−1)·Dstep)``."""
    return DMIN * np.exp(np.arange(NCLASS) * DSTEP)


# --- M7 dust-emission policy (jax-gcm#1017) ---------------------------------
#
# HAM routes the SAME BGC-dust source (``bgc_dust_calc_emis``) straight into
# M7's own insoluble accumulation/coarse classes rather than MAM4's windows
# (``mo_ham_m7_emissions.f90::ham_m7_dust_emissions``, lines 652-780): BGC
# "tracer" 1 -> AI (``min_ai=max_ai=1``), tracers 2-4 -> CI (``min_ci=2,
# max_ci=4``; lines 690-693). A BGC tracer is a sum over
# :data:`_BGC_TRACER_CLASSES` (24) consecutive classes of the same 191-class
# soil size grid this module already uses (``mo_ham_dust.f90``: ``ntrace=8``
# line 98, ``nbin=24`` line 99) — tracer ``t`` (1-based) covers classes
# ``(t-1)*24+1 .. t*24`` — so AI is classes 1-24 and CI is classes 25-96;
# classes 97-191 (BGC tracers 5-8, the "super-coarse mode") are never summed
# into ``ibc_dust``/``ibc_dust+1`` and so never enter the aerosol here either,
# same as MAM4's :data:`SUPERCOARSE_UM` discard but at HAM's own, higher edge.
_BGC_TRACER_CLASSES = 24


def _bgc_tracer_edge_um(tracer: int) -> float:
    """Dry diameter [µm] of the FIRST class of 1-based BGC tracer ``tracer``.

    This is the half-open ``[lo, hi)`` boundary between tracer ``tracer - 1``
    and ``tracer`` on the module's own ``soil_diameters()`` grid — e.g.
    ``_bgc_tracer_edge_um(5) == 16.635...`` µm is the edge above which HAM's
    tracers 5-8 (and this module's windowing) discard the mass, a hair above
    the 15.887 µm diameter of tracer 4's LAST class quoted elsewhere in this
    module for narrative comparison with MAM4's ``SUPERCOARSE_UM``.
    """
    idx = (tracer - 1) * _BGC_TRACER_CLASSES
    return float(soil_diameters()[idx] * 1.0e4)


#: M7's insoluble accumulation (AI) and coarse (CI) emission windows [µm]:
#: BGC tracer 1 (classes 1-24) and tracers 2-4 (classes 25-96) respectively.
M7_AI_UM = (0.0, _bgc_tracer_edge_um(2))
M7_CI_UM = (_bgc_tracer_edge_um(2), _bgc_tracer_edge_um(5))

#: HAM's fixed source mass-median RADII for the M7 dust classes
#: (``mo_ham_m7_emissions.f90:180-181``) — unlike MAM4's number-conserving
#: ``_effective_diameter``, M7's number flux uses these two FIXED sizes
#: regardless of the emitted spectrum's own shape.
MMR_DUST_AI_M = 0.35e-6   # m
MMR_DUST_CI_M = 1.75e-6   # m
#: The reference σ_g M7's zm2n factors are defined at (``ref_sigma_dust_ai``
#: = ``sigma_fine``, ``ref_sigma_dust_ci`` = ``sigma_coarse``,
#: ``mo_ham_m7_emissions.f90:101-102``, asserted equal to the AI/CI modes'
#: own σ at ``mo_ham_m7ctl.f90:171-172`` by the Fortran's consistency check,
#: ``mo_ham_m7_emissions.f90:698``) — HAM constants, not population-derived.
_REF_SIGMA_DUST_AI = 1.59
_REF_SIGMA_DUST_CI = 2.0


def _m7_mass_median_number_factor(mmr_m: float, sigma_g: float,
                                  density: float) -> float:
    """HAM's mass-flux -> number-flux factor for a mass-MEDIAN radius class.

    ``mo_ham_m7_emissions.f90:261-262``: ``zm2n = 3/(4·pi·rho·mmr³) ·
    exp(4.5·ln(sigma_g)²)``, giving ``N = M · zm2n``. The exponential term
    MULTIPLIES here, the opposite sign from :attr:`AerosolMode.number_factor`
    (which divides by it) — because ``mmr`` is the lognormal's MASS-median
    radius, not its COUNT-median ``AerosolMode.dgnum``/2: for a lognormal
    with count-median radius r_n and geometric std σ_g, the mass-median
    radius is ``r_mmr = r_n · exp(3·ln²σ_g)`` (the standard moment shift), so
    substituting ``r_n = r_mmr · exp(-3·ln²σ_g)`` into the usual
    ``N = M / (rho · (4/3)·pi·r_n³ · exp(4.5·ln²σ_g))`` flips the sign of the
    exponent on the ``r_mmr``-based form derived here — reproducing HAM's
    formula exactly.
    """
    ln_sigma = math.log(sigma_g)
    return (3.0 / (4.0 * math.pi * density * mmr_m ** 3)) * math.exp(
        4.5 * ln_sigma ** 2)


@dataclasses.dataclass(frozen=True)
class DustEmissionPolicy:
    """Population-specific dust-emission window/mode/number policy.

    Pure compose-time data (never a JAX pytree leaf), like
    :class:`~jcm.physics.aerosol.jam.population.AerosolMode`. ``None`` (every
    MAM4-family population) keeps :class:`DustEmissions`'s existing
    behaviour: the species' ``primary_split("du")`` modes/fractions for the
    destination, :data:`ACCUM_UM`/:data:`COARSE_UM` for the windows, and a
    number-conserving effective diameter (:func:`_effective_diameter`) for
    the implied number flux. Setting ``spec.dust_emission`` to one of these
    switches all three to the policy's own values — built for M7 by
    :func:`m7_dust_emission_policy`.
    """

    accum_mode: str          # population mode short
    coarse_mode: str
    accum_um: tuple[float, float]
    coarse_um: tuple[float, float]
    #: Fixed number-per-mass factors [kg⁻¹] (HAM's ``zm2n``), used directly
    #: instead of the MAM4 number-conserving-diameter path.
    accum_number_factor: float
    coarse_number_factor: float


def m7_dust_emission_policy(du_density: float) -> DustEmissionPolicy:
    """Build the M7 :class:`DustEmissionPolicy`.

    ``du_density`` is the dust material density [kg/m³] from the CALLER's own
    species table (``microphysics/m7_data.py``'s ``M7_SPECIES["du"].density``
    = 2650, ``mo_ham_species.f90:411``), so this module carries no duplicate
    copy of that number — only HAM's own window/mode/radius constants above.
    """
    return DustEmissionPolicy(
        accum_mode="ai", coarse_mode="ci",
        accum_um=M7_AI_UM, coarse_um=M7_CI_UM,
        accum_number_factor=_m7_mass_median_number_factor(
            MMR_DUST_AI_M, _REF_SIGMA_DUST_AI, du_density),
        coarse_number_factor=_m7_mass_median_number_factor(
            MMR_DUST_CI_M, _REF_SIGMA_DUST_CI, du_density),
    )


def threshold_friction_velocity(diameters, a_rnolds, b_rnolds, x_rnolds,
                                d_thrsld, coeff):
    """MB95 (5)-(7) threshold friction velocity [cm/s] per soil class.

    A pure function of diameter — no soil type, no moisture, no cell dependence.
    The Reynolds branch switches at ``Re = 10``; the 0.129 prefactor is used in
    both branches.
    """
    re = a_rnolds * diameters ** x_rnolds + b_rnolds
    a = jnp.sqrt(ROP * GRAV_CGS * diameters / ROA)
    c = jnp.sqrt(1.0 + d_thrsld / diameters ** 2.5)
    low = 1.928 * re ** 0.092 - 1.0
    # Both branches are evaluated under `where`, so the low-Re sqrt must stay
    # finite (and its gradient defined) at large Re where the argument is >1 anyway.
    uth_low = coeff * a * c / jnp.sqrt(jnp.maximum(low, 1.0e-12))
    uth_high = coeff * a * c * (1.0 - 0.0858 * jnp.exp(-0.0617 * (re - 10.0)))
    return jnp.where(re < 10.0, uth_low, uth_high)


def soil_size_distributions(soil_table, diameters):
    """Relative surface ``srel`` and relative mass ``srelV`` per soil type.

    MB95 (29)-(32): each texture is a superposition of four lognormal
    populations; ``srel`` (basal surface, the flux weight) divides the mass
    density by ``xn = ρ_p·(2/3)·(D/2)``, ``srelV`` (mass, the sandblasting
    weight) does not. Returns ``(srel, srelV, su_srelV)``, each ``(17, 191)``
    with ``su_srelV`` the running cumulative ``srelV``.
    """
    d_med = soil_table[:, 0:12:3][:, :, None]      # (17, 4, 1)
    sigma = soil_table[:, 1:12:3][:, :, None]
    frac = soil_table[:, 2:12:3][:, :, None]
    ln_sig = jnp.log(sigma)
    xk = frac / (jnp.sqrt(2.0 * jnp.pi) * ln_sig)
    xl = (jnp.log(diameters)[None, None, :] - jnp.log(d_med)) ** 2 / (2.0 * ln_sig ** 2)
    xm = jnp.sum(xk * jnp.exp(-xl), axis=1)        # (17, 191) mass density
    xn = ROP * (2.0 / 3.0) * (diameters / 2.0)
    su = xm * DSTEP / xn
    su_v = xm * DSTEP
    srel = su / jnp.sum(su, axis=1, keepdims=True)
    srel_v = su_v / jnp.sum(su_v, axis=1, keepdims=True)
    return srel, srel_v, jnp.cumsum(srel_v, axis=1)


#: The five ``(window, moment)`` aggregates the emitted spectrum is reduced to:
#: mass and ``Σ F/D³`` (which fixes the number) for each MAM4 window, plus the
#: total mass so the discarded super-coarse remainder can be reported.
_AGGREGATES = (("acc", 0), ("acc", 1), ("cor", 0), ("cor", 1), ("all", 0))


def emission_weight_matrix(srel, srel_v, su_srel_v, diameters,
                           accum_um: tuple[float, float] = ACCUM_UM,
                           coarse_um: tuple[float, float] = COARSE_UM):
    """Reduce the sandblasting redistribution to one matrix per mixture row.

    The Fortran redistributes each saltating class ``k ≥ 2`` over classes
    ``1…k`` with weights ``srelV(k')/(su_srelV(k) − srelV(1))`` (the numerator
    includes ``k' = 1`` while the denominator excludes it, so the weights sum to
    slightly more than 1 — a faithful ~3e-5 non-conservation, not a typo). Since
    every aggregate is a fixed linear functional of the emitted spectrum, the
    double loop collapses exactly to

        ``Σ_{k'∈window} F(k')·D_{k'}^{-3q} = α · Σ_k W[c, k]·base(k)``

    with ``base(k) = (1+R)²(1−R)·cd·u*³`` the only column-dependent factor.
    That keeps the per-column working set at ``(191, ncols)`` instead of
    ``(ntype, 191, ncols)``; ``dust_test`` checks it against a direct transcription
    of the Fortran loops.

    ``accum_um``/``coarse_um`` default to MAM4's windows; a population with
    its own :class:`DustEmissionPolicy` (M7) passes its own windows instead,
    bit-identically reusing this same reduction.

    Returns ``(nrow, 5, 191)`` for :data:`MIXTURE_ROWS` and :data:`_AGGREGATES`.
    """
    d_um = diameters * 1.0e4
    windows = {"acc": (d_um >= accum_um[0]) & (d_um < accum_um[1]),
               "cor": (d_um >= coarse_um[0]) & (d_um < coarse_um[1]),
               "all": jnp.ones_like(d_um, dtype=bool)}
    rows = []
    for flux_type, size_type in MIXTURE_ROWS:
        jf, js = flux_type - 1, size_type - 1
        # Weights of the classes k >= 2 redistributing into the window.
        denom = su_srel_v[js, 1:] - srel_v[js, 0]
        combos = []
        for name, q in _AGGREGATES:
            moment = jnp.where(windows[name], diameters ** (-3 * q), 0.0)
            cumulative = jnp.cumsum(srel_v[js] * moment)
            head = srel[jf, 0] * moment[0]                     # class 1 emits at its own size
            tail = srel[jf, 1:] / denom * cumulative[1:]
            combos.append(jnp.concatenate([head[None], tail]))
        rows.append(jnp.stack(combos))
    return jnp.stack(rows)


@struct.dataclass
class DustParameters:
    """Tegen/HAMMOZ dust knobs — numeric leaves, code-path switches static.

    Defaults are the ``ndust = 4`` preset (Stier et al. 2005 + Cheng's
    East-Asian soils = the HAM2 configuration of Zhang et al. 2012 §4.1.5) at
    T63 free-running. Build another preset with :meth:`preset`.
    """

    soil_table: jnp.ndarray        # (17, 14) populations, α [cm⁻¹], residual moisture
    nduscale_reg: jnp.ndarray      # (8,) per-region multiplier on the THRESHOLD
    threshold_scale: jnp.ndarray   # (5,) utsc for soil types 13-17
    r_dust_umin: jnp.ndarray       # u* pre-gate [cm/s]
    r_dust_lai: jnp.ndarray        # pot_source gate
    r_dust_z0s: jnp.ndarray        # smooth-roughness reference [cm]
    ndurough: jnp.ndarray          # constant roughness [cm] when the map is off
    r_dust_scz0: jnp.ndarray       # roughness scale factor
    r_dust_z0min: jnp.ndarray      # roughness floor [cm]
    w0: jnp.ndarray                # relative soil wetness above which flux is zero
    aeff: jnp.ndarray              # MB95 (17) drag-partition constants
    xeff: jnp.ndarray
    a_rnolds: jnp.ndarray          # MB95 (5) friction-Reynolds fit
    b_rnolds: jnp.ndarray
    x_rnolds: jnp.ndarray
    d_thrsld: jnp.ndarray          # MB95 cohesion term
    uth_coeff: jnp.ndarray         # MB95 (6)/(7) prefactor

    #: ``k_dust_smst = 0``: add the Fécan et al. (1999) soil-moisture correction
    #: to the threshold. Off in every preset but ``ndust = 2``.
    fecan_moisture: bool = struct.field(pytree_node=False, default=False)
    #: ``k_dust_easo``: 1 zeroes the East-Asian textures, 2 replaces the cell
    #: with them, 0 is the Cheng implementation whose residual can go negative.
    east_asia: int = struct.field(pytree_node=False, default=2)
    #: ``ndurough = 0``: use the monthly satellite roughness map instead of the
    #: constant. The constant itself (``ndurough``) stays a differentiable leaf.
    use_roughness_map: bool = struct.field(pytree_node=False, default=False)
    #: ``ndust = 5`` only: replace the standard soil mixture in cells covered
    #: by the MSG-SEVIRI Saharan dust-source-activation map
    #: (``mo_ham_dust.f90:711-740``) — see :meth:`DustEmissions._soil_weights`.
    #: False (the Fortran skips this block entirely) for every other preset.
    use_msg_source: bool = struct.field(pytree_node=False, default=False)
    #: ``flux_scale``: a linear scale on the whole emitted dust mass
    #: and number flux, applied after every threshold and gate. 1 reproduces
    #: the unscaled flux bit for bit. (The saltation-threshold scale
    #: ``nduscale_reg`` is nonlinear; this one is not.)
    flux_scale: jnp.ndarray = struct.field(
        default_factory=lambda: jnp.asarray(1.0))

    @classmethod
    def preset(cls, ndust: int = 4, truncation: int | None = 63,
               nudged: bool = False,
               nduscale_scale: float | None = None) -> "DustParameters":
        """``mo_ham_dust.f90::get_dust_namelist_defaults`` for ``ndust`` 2-5.

        ``truncation = None`` means a non-spectral grid (the pySES CAM-SE
        backend). HAM tunes ``nduscale_reg`` only at T63 and its ``ndust = 3``
        polynomial only up to T63, so such a grid takes the same 0.86 the
        Fortran's ``CASE DEFAULT`` gives every other resolution.

        ``nduscale_scale`` multiplies the whole regional vector, preserving
        HAM's *ratios* between regions while moving the global emission — the
        single degree of freedom jcm calibrates (eight regional parameters
        cannot be identified from a global-mean and a zonal-mean dust AOD). ``None`` means
        "the calibrated default where jcm has one", which is
        :data:`NDUSCALE_JCM_T63_SCALE` on the ``ndust = 4`` T63 vector and 1
        everywhere else; an explicit value applies to whichever vector the
        preset built.
        """
        table = np.array(SOIL_TABLE, dtype=float)
        scale = np.ones(N_REGIONS)
        thresh = np.ones(_N_EAST_ASIA_ROWS)
        calibrated = 1.0
        if ndust == 2:                       # Cheng (2008)
            rough, lai, smst, easo = 0.0, 1.0e-10, True, 0
            scale[:] = 0.68
        elif ndust == 3:                     # Stier et al. (2005)
            rough, lai, smst, easo = 0.001, 1.0e-10, False, 1
            # Resolution fit tuned at T21/T42 to reproduce the T63 total; the
            # source warns it must be re-tuned above T63.
            poly = (0.86 if truncation is None else
                    -7.9365e-5 * truncation ** 2 + 0.0095238 * truncation + 0.575)
            scale[:] = 0.86 if truncation is None or truncation > 63 else poly
        elif ndust in (4, 5):
            # Stier (2005) + East-Asia soils (HAM2); ndust=5 additionally
            # swaps the Sahara to the MSG-SEVIRI source-activation map.
            # ``get_dust_namelist_defaults``'s ``CASE (4, 5)`` shares every
            # namelist default between the two -- only ``bgc_read_annual_
            # fields``'s post-read override (mo_ham_dust.f90:711-740) differs,
            # which is ``use_msg_source`` below, not a namelist parameter.
            rough, lai, smst, easo = 0.001, 0.1, False, 2
            table[13, ALPHA_COL] = 1.0e-6    # r_dust_af14: loess
            thresh[0] = 0.6                  # r_dust_sf13: Taklimakan
            if truncation == 63:
                high = 1.25 if nudged else 1.45
                low = 0.95 if nudged else 1.05
                scale[:] = [low, high, high, low, low, low, high, low]
                # The one grid/preset combination that carries a jcm
                # calibration scalar at all (#808); every other resolution and
                # preset keeps HAM's number untouched (#810). ndust=5 shares
                # ndust=4's T63 regional vector bit-for-bit (same CASE (4, 5)
                # namelist block), and the scale itself corrects a mismatch
                # between jcm's simulated 10 m wind climate and the one HAM's
                # nduscale_reg was tuned against -- a property of the HOST
                # model, not of which soil-source variant is active, so it
                # applies to ndust=5 exactly as it does to ndust=4 (reported
                # to the #1017 lead; not a STOP, since the reasoning carries
                # over directly from #808/#810 and nothing here is unverified).
                calibrated = NDUSCALE_JCM_T63_SCALE
            else:
                scale[:] = 0.86
        else:
            raise ValueError(
                f"ndust={ndust}: only 2 (Cheng), 3 (Stier 2005), 4 (Stier + "
                "East-Asia soils, HAM2) and 5 (Stier + East-Asia soils + MSG "
                "Saharan source-activation map, HAM2) are ported.")
        scale = scale * (calibrated if nduscale_scale is None
                         else float(nduscale_scale))
        return cls(
            soil_table=jnp.asarray(table),
            nduscale_reg=jnp.asarray(scale),
            threshold_scale=jnp.asarray(thresh),
            r_dust_umin=jnp.asarray(21.0),
            r_dust_lai=jnp.asarray(lai),
            r_dust_z0s=jnp.asarray(0.001),
            ndurough=jnp.asarray(rough if rough > 0.0 else 0.001),
            r_dust_scz0=jnp.asarray(1.0),
            r_dust_z0min=jnp.asarray(1.0e-5),
            w0=jnp.asarray(0.99),
            aeff=jnp.asarray(0.35),
            xeff=jnp.asarray(10.0),
            a_rnolds=jnp.asarray(1331.647),
            b_rnolds=jnp.asarray(0.38194),
            x_rnolds=jnp.asarray(1.561228),
            d_thrsld=jnp.asarray(2.31e-6),
            uth_coeff=jnp.asarray(0.129),
            fecan_moisture=smst,
            east_asia=easo,
            use_roughness_map=(rough == 0.0),
            use_msg_source=(ndust == 5),
        )

    @classmethod
    def default(cls) -> "DustParameters":
        return cls.preset()


def _column_field(forcing, name, ncols, default=0.0):
    """Return a ``(ncols,)`` forcing field, or ``default`` when absent/mis-shaped."""
    value = getattr(forcing, name, None) if forcing is not None else None
    if value is None or jnp.size(value) != ncols:
        return jnp.full((ncols,), default)
    return jnp.ravel(value)


def _relative_soil_wetness(forcing, ncols):
    """Return ECHAM's ``ws/wsmx`` per column, or a warned-about stand-in.

    ``forcing.soilw_rel`` (#787) is the relative wetness of the saltation
    layer — ERA5's 0-7 cm water over that soil's own field capacity — which is
    what ``mo_ham_dust.f90``'s ``zw1r = MIN(ws/wsmx, 1)`` means and what the
    ``w0 = 0.99`` cut-off is calibrated against.

    A forcing file without the channel leaves the cut-off inert (wetness 0 =
    never saturated) and says so. It deliberately does NOT fall back to
    ``soilw_am``: that field is SPEEDY's vegetation-weighted root-zone
    availability index, and substituting it for a relative wetness is the
    defect #787 exists to remove, so doing it quietly would be worse than
    running with a cut-off that is declared off.
    """
    wetness = getattr(forcing, "soilw_rel", None) if forcing is not None else None
    if wetness is None or jnp.size(wetness) != ncols:
        logger.warning(
            "DustEmissions: forcing.soilw_rel is %s, so the ws/wsmx > w0 "
            "saturation cut-off is INERT for this run — the relative wetness "
            "falls back to 0 everywhere, i.e. no soil is ever saturated. "
            "Rebuild the forcing bundle with the soilw_rel channel (#787) to "
            "gate emission on soil moisture.",
            "missing" if wetness is None else "the wrong shape")
        return jnp.zeros((ncols,))
    return jnp.clip(jnp.ravel(wetness), 0.0, 1.0)


#: ``cqsncr`` (``iniphy.f90``) and the ``zepsec``/``zsigfac`` of
#: ``mo_ham_dust.f90`` (l.1480-1481): ECHAM's snow-cover formula.
_CQSNCR = 0.95
_SNOW_EPS = 1.0e-12
_SNOW_SIGFAC = 0.15


def slim_dust_gates(slim, forcing, terrain, ncols):
    """HAM's snow cover and relative soil wetness from the SLIM land.

    ``mo_ham_dust.f90`` (l.1570-1600) forms both from ECHAM's land state:
    on non-glacier land ``zw1r = MIN(ws/wsmx, 1)`` and
    ``zcvs = cqsncr·tanh(sn_mm/10)·sqrt(sn_mm/(sn_mm + zepsec + zsigfac·orostd))``
    (``sn_mm`` the snow water equivalent in mm, the ``physc.f90`` cover), and
    on glaciers both are 1. With ``land_model: slim`` the land state is SLIM's:
    the water bucket over its capacity is ``ws/wsmx`` and the snow bucket is
    ``sn``. The canopy-snow branch (``snc``) has no SLIM counterpart. The
    carried state is the previous step's, which is also what HAM reads (the
    land updates after the emissions in ECHAM's step); an unset column is
    seeded as the land is.

    Returns ``(snow_cover, wetness)``, each ``(ncols,)``.
    """
    from jcm.physics.surface.slim.slim_land import SlimParameters
    from jcm.physics.surface.slim.slim_term import column_properties, resolve_state
    props = column_properties(forcing, ncols)
    state = resolve_state(slim, forcing, props, ncols, SlimParameters.default())
    glacier = props["glc_mask"] > 0.5
    # The capacity the land used last step (with its calibration lever),
    # carried by SlimLand; the map's own before the first step.
    carried_cap = jnp.ravel(slim.bucket_capacity)
    cap = jnp.where(carried_cap > 0.0, carried_cap, props["bucketdepth"])
    wetness = jnp.clip(state.water / jnp.where(cap > 0.0, cap, 1.0), 0.0, 1.0)
    sn_mm = jnp.maximum(state.snow, 0.0)
    orostd = getattr(terrain, "orostd", None)
    orostd = (jnp.zeros((ncols,)) if orostd is None or jnp.size(orostd) != ncols
              else jnp.ravel(orostd))
    # Snow-free land holds the bucket at exactly 0, where the square root's
    # derivative is infinite and the tanh factor's zero would turn it into a
    # NaN on the backward pass. The root is therefore taken of a positive
    # stand-in there and the cover set to 0 (its value, and its one-sided
    # derivative wherever the orography term is positive).
    snowy = sn_mm > 0.0
    sn_safe = jnp.where(snowy, sn_mm, 1.0)
    sigh = jnp.sqrt(sn_safe / (sn_safe + _SNOW_EPS + _SNOW_SIGFAC * orostd))
    cover = jnp.where(snowy, _CQSNCR * jnp.tanh(sn_safe / 10.0) * sigh, 0.0)
    return (jnp.where(glacier, 1.0, cover).astype(wetness.dtype),
            jnp.where(glacier, 1.0, wetness))


def _soil_fractions(forcing, ncols):
    """Return the nine prescribed texture area fractions, zero where unsupplied."""
    types = getattr(forcing, "dust_soil_types", None) if forcing is not None else None
    if types is None:
        return {name: jnp.zeros((ncols,)) for name in SOIL_TYPE_VARS}
    return {name: (jnp.ravel(types[name])
                   if name in types and jnp.size(types[name]) == ncols
                   else jnp.zeros((ncols,)))
            for name in SOIL_TYPE_VARS}


def _require_companions(forcing, ncols, params):
    """Fail rather than emit an untuned, all-coarse flux on missing companions.

    Unlike a missing ``dust_source`` (which disables the term), a missing
    texture / preferential / region field still emits: the residual becomes pure
    soil type 1 and every cell takes region 1. Both assembly doors already
    refuse this, so reaching it means the forcing was hand-assembled.

    ``params.use_msg_source`` (``ndust = 5``) additionally requires
    ``forcing.dust_msg`` — without it the Sahara-source override
    (:meth:`DustEmissions._soil_weights`) could not run and the preset would
    silently emit ndust=4's standard-mixture flux instead of HAM's
    MSG-SEVIRI-gated one.
    """
    missing = [name for name in
               ("dust_preferential", "dust_soil_types", "dust_regions")
               if getattr(forcing, name, None) is None]
    types = getattr(forcing, "dust_soil_types", None)
    if types is not None and any(
            name not in types or jnp.size(types[name]) != ncols
            for name in SOIL_TYPE_VARS):
        missing.append("dust_soil_types (all nine fields, on the model grid)")
    for name in ("dust_preferential", "dust_regions"):
        field = getattr(forcing, name, None)
        if field is not None and jnp.size(field) != ncols:
            missing.append(f"{name} (wrong shape for {ncols} columns)")
    if params.use_msg_source:
        msg = getattr(forcing, "dust_msg", None)
        if msg is None or jnp.size(msg) != ncols:
            missing.append("dust_msg (ndust=5's MSG-SEVIRI Saharan map)")
    if missing:
        raise ValueError(
            f"DustEmissions has a dust_source but {sorted(set(missing))} are "
            "missing or mis-shaped. Without them the scheme emits an untuned, "
            "all-coarse-soil flux rather than nothing, so it refuses instead. "
            "Supply the whole Tegen input set, or clear forcing.dust_source.")


class DustEmissions(PhysicsTerm):
    """Tegen/HAMMOZ dust emission into MAM4's accumulation and coarse modes."""

    name: ClassVar[str] = "jam_dust_emissions"
    category: ClassVar[str] = "aerosol_emissions"
    requires: ClassVar[tuple[str, ...]] = ("air_density", "layer_thickness")
    provides: ClassVar[tuple[str, ...]] = (
        emission_flux_keys() + (MODEL_LEVEL_WIND_KEY, DUST_SUPERCOARSE_KEY,
                                DUST_WETNESS_KEY, DUST_SALTATION_GATE_KEY))
    # The SLIM land's carry (``land_model: slim``): its water and snow buckets
    # feed the snow and soil-wetness gates (:func:`slim_dust_gates`). A
    # cross-step read of the state the land left at the end of the previous
    # step; absent with the prescribed land, which gates on the forcing.
    optional_requires: ClassVar[tuple[str, ...]] = (SLIM_LAND_KEY,)

    def __init__(
        self,
        params: DustParameters | None = None,
        *,
        ndust: int = 4,
        nudged: bool = False,
        nduscale_scale: float | None = None,
        spec: ModalAerosolSpec | None = None,
        field_overrides: Mapping[str, Any] | None = None,
    ):
        """Hold the parameters, the population and the static soil size grid.

        ``ndust``/``nudged``/``nduscale_scale`` select the preset
        :meth:`cache_coords` rebuilds at the model's own truncation; an
        explicit ``params`` overrides all three and is never rebuilt.

        ``field_overrides`` (jax-gcm#995/#1123) is a mapping of
        :class:`DustParameters` field overrides applied on top of that
        preset — here (at the fallback truncation, so an object exists
        before :meth:`cache_coords` ever runs) AND AGAIN by
        :meth:`cache_coords`, which reapplies it on the preset rebuilt for
        the real grid. It must NOT be resolved into ``params`` once and for
        all here: doing so (the original #995 door) made the result
        indistinguishable from an explicit object, so ``cache_coords`` left
        it at the fallback truncation forever — a T42 run silently kept the
        T63 ``nduscale_reg`` values a mapping override was applied to (Codex
        review, PR #1123). An explicit ``params`` wins over
        ``field_overrides``, as it does over ``ndust``/``nudged``/
        ``nduscale_scale``: the overrides are then inert, with no base left
        to apply to.
        """
        self._preset = (None if params is not None
                        else (ndust, nudged, nduscale_scale))
        self._field_overrides = field_overrides
        base = (params if params is not None
                else DustParameters.preset(ndust, nudged=nudged,
                                           nduscale_scale=nduscale_scale))
        if params is None and field_overrides is not None:
            base = with_field_overrides(base, field_overrides, scheme="dust")
        self.params = nnx.Param(base)
        self._spec = spec or MAM4_SPEC
        self._diameters = jnp.asarray(soil_diameters())
        policy: DustEmissionPolicy | None = self._spec.dust_emission
        if policy is None:
            # MAM4 default, unchanged: destination modes from the
            # population's primary-emission policy, MAM4's windows, and a
            # number-conserving effective diameter for the number flux.
            (self._accum, _), (self._coarse, _) = self._spec.primary_split("du")
            self._accum_um = ACCUM_UM
            self._coarse_um = COARSE_UM
            self._fixed_number_factor = None
        else:
            self._accum = self._spec.mode(policy.accum_mode)
            self._coarse = self._spec.mode(policy.coarse_mode)
            self._accum_um = policy.accum_um
            self._coarse_um = policy.coarse_um
            self._fixed_number_factor = (
                policy.accum_number_factor, policy.coarse_number_factor)

    def cache_coords(self, coords) -> None:
        """Rebuild the preset at the model's truncation.

        ``nduscale_reg`` is resolution-dependent — the ``ndust = 4`` regional
        vector is defined only at T63 and the ``ndust = 3`` polynomial only up
        to it — so the preset cannot be fixed at construction, where the grid is
        not yet known. An explicitly supplied ``DustParameters`` is left alone.
        Any ``field_overrides`` (jax-gcm#995/#1123) are reapplied on the
        freshly rebuilt preset, so a mapping override tracks the real grid
        exactly as the unoverridden preset does, rather than freezing at
        ``__init__``'s fallback truncation.
        """
        if self._preset is None:
            return
        ndust, nudged, nduscale_scale = self._preset
        # truncation = total_wavenumbers - 2, the relation utils.get_coords uses;
        # a non-spectral grid (pySES CAM-SE) has none and takes HAM's default.
        wavenumbers = getattr(coords.horizontal, "total_wavenumbers", None)
        truncation = None if wavenumbers is None else int(wavenumbers) - 2
        base = DustParameters.preset(ndust, truncation=truncation, nudged=nudged,
                                     nduscale_scale=nduscale_scale)
        if self._field_overrides is not None:
            base = with_field_overrides(base, self._field_overrides, scheme="dust")
        self.params = nnx.Param(base)

    def _soil_weights(self, forcing, ncols, params):
        """Per-cell area weights of :data:`MIXTURE_ROWS`, before the wind switch.

        Reproduces the two guarded East-Asia branches of the Fortran. The nine
        file fields are two *overlapping* partitions (global Zobler textures and
        Cheng's Chinese textures, which overlap over China), so a naive nine-way
        sum drives the type-1 residual negative.

        ``params.use_msg_source`` (``ndust = 5``) applies a THIRD override on
        top, exactly as ``bgc_read_annual_fields`` runs it after the East-Asia
        block (mo_ham_dust.f90:711-740): wherever ``forcing.dust_msg`` (HAM's
        ``mat_msg``, the MSG-SEVIRI Saharan dust-source-activation frequency,
        in [0, 1]) is positive, the residual and the four global Zobler
        textures (``mat_s1..mat_s6``) are zeroed -- the East-Asian textures
        are NOT touched by this block, so they are left to subtract out of
        ``residual`` unchanged (zero in practice, since the map and the
        East-Asian textures cover disjoint regions). The preferential source
        is then forced to 0 for ``0 < dust_msg < 0.01`` and to 1 (pure silt/
        clay spectrum, HAM's own ``fluxdiam_pf``) for ``dust_msg >= 0.01`` --
        reproduced as two sequential ``jnp.where``s in ``mat_msg``'s own
        order, since the second is a strict subset of the first and overrides
        it. (The Fortran's companion ``Z01 = Z02 = r_dust_z0s`` roughness
        override at ``dust_msg >= 0.01`` is a no-op here: ``ndust = 5``'s own
        ``ndurough = r_dust_z0s = 0.001 cm`` already gives every cell that
        constant roughness via :meth:`_roughness`, and every subsequent
        monthly ``bgc_set_constant_surf_rough`` call overwrites the annual
        override with the same global constant anyway, so there is no
        separate z0 behaviour to port.)
        """
        frac = _soil_fractions(forcing, ncols)
        psrc = jnp.clip(_column_field(forcing, "dust_preferential", ncols), 0.0, 1.0)
        east = [frac[f"type{i}"] for i in EAST_ASIA_INDEX]
        global_types = [frac[f"type{i}"] for i in (2, 3, 4, 6)]
        east_total = sum(east)
        base = jnp.ones((ncols,))
        if params.east_asia == 1:
            east = [jnp.zeros((ncols,)) for _ in east]
        elif params.east_asia == 2:
            replaced = east_total > 0.0
            base = jnp.where(replaced, east_total, base)
            global_types = [jnp.where(replaced, 0.0, f) for f in global_types]
            psrc = jnp.where(replaced, 0.0, psrc)
        if params.use_msg_source:
            msg = jnp.clip(_column_field(forcing, "dust_msg", ncols), 0.0, 1.0)
            active = msg > 0.0
            strong = msg >= 0.01
            base = jnp.where(active, 0.0, base)
            global_types = [jnp.where(active, 0.0, f) for f in global_types]
            psrc = jnp.where(strong, 1.0, jnp.where(active, 0.0, psrc))
        residual = base - sum(global_types) - sum(east)
        land = 1.0 - psrc
        return [land * residual] + [land * f for f in global_types] \
            + [land * f for f in east], psrc

    def _threshold_scale(self, forcing, ncols, params):
        """``utsc``: the East-Asian threshold multipliers, last match winning."""
        frac = _soil_fractions(forcing, ncols)
        utsc = jnp.ones((ncols,))
        for slot, index in enumerate(EAST_ASIA_INDEX):
            utsc = jnp.where(frac[f"type{index}"] > 0.0,
                             params.threshold_scale[slot], utsc)
        return utsc

    def _region_scale(self, forcing, ncols, params):
        """``nduscale_2d``: the per-region threshold multiplier from ``regions``."""
        regions = getattr(forcing, "dust_regions", None) if forcing is not None else None
        if regions is None or jnp.size(regions) != ncols:
            return jnp.full((ncols,), params.nduscale_reg[0])
        regions = jnp.round(jnp.ravel(regions))
        scale = jnp.zeros((ncols,))
        for r in range(N_REGIONS):
            scale = scale + params.nduscale_reg[r] * (regions == r + 1)
        # Region 1 is "everywhere else", so an unlabelled cell takes its value.
        return jnp.where(scale > 0.0, scale, params.nduscale_reg[0])

    def _roughness(self, forcing, ncols, params):
        """``Z01``/``Z02`` [cm], floored and scaled as ``bgc_read_fpar_field`` does."""
        # bgc_read_fpar_field floors and scales the map, then
        # bgc_set_constant_surf_rough OVERWRITES both with the raw ndurough, so
        # the constant takes neither the floor nor r_dust_scz0.
        if params.use_roughness_map:
            # ndust=2 is the only preset with a live roughness map, and the
            # Fortran aborts without the file; silently flooring z0 to z0min
            # would give feff = 1 and quietly emit the wrong flux.
            supplied = (getattr(forcing, "dust_roughness", None)
                        if forcing is not None else None)
            if supplied is None or jnp.size(supplied) != ncols:
                raise ValueError(
                    "DustParameters.use_roughness_map is set (ndust=2) but "
                    "forcing.dust_roughness is missing or the wrong shape. Set "
                    "forcing.dust_roughness_file (or 'auto'), or use the "
                    "default constant roughness.")
            z0 = jnp.ravel(supplied)
            return jnp.maximum(z0, params.r_dust_z0min) * params.r_dust_scz0
        return jnp.full((ncols,), 1.0) * params.ndurough

    def _inert(self, state, diagnostics, from_model_level, ncols):
        """Zero tendencies and zeroed diagnostics for a run with no dust source."""
        zero = jnp.zeros((state.temperature.shape[0], ncols))
        tracer_tends = {
            mass_name("du", self._accum.short): zero,
            mass_name("du", self._coarse.short): zero,
            number_name(self._accum.short): zero,
            number_name(self._coarse.short): zero,
        }
        tendency = PhysicsTendency(
            u_wind=jnp.zeros_like(state.u_wind),
            v_wind=jnp.zeros_like(state.v_wind),
            temperature=jnp.zeros_like(state.temperature),
            specific_humidity=jnp.zeros_like(state.specific_humidity),
            tracers=tracer_tends,
        )
        diagnostics = accumulate_emission_fluxes(
            diagnostics, tracer_tends, diagnostics["air_density"],
            diagnostics["layer_thickness"])
        diagnostics = {**diagnostics,
                       MODEL_LEVEL_WIND_KEY: jnp.maximum(
                           diagnostics.get(MODEL_LEVEL_WIND_KEY, 0.0),
                           from_model_level),
                       DUST_SUPERCOARSE_KEY: jnp.zeros((ncols,)),
                       DUST_WETNESS_KEY: jnp.zeros((ncols,)),
                       DUST_SALTATION_GATE_KEY: jnp.zeros((ncols,))}
        return tendency, diagnostics

    def __call__(self, state, diagnostics, forcing, terrain):
        p = self.params.get_value()
        air_density = diagnostics["air_density"]
        dz = diagnostics["layer_thickness"]
        nlev, ncols = state.temperature.shape
        d = self._diameters

        # The saltation threshold and the log law are both calibrated to a 10 m
        # wind, so a column falling back to the lowest model level (~33 m at
        # L47) emits nothing rather than over-driving u*³ with a sheared wind.
        u10, from_model_level = wind_10m(state, diagnostics)
        u10 = jnp.where(from_model_level > 0.0, 0.0,
                        jnp.maximum(jnp.ravel(u10), 0.0))
        # No source map means the term is switched off (an aquaplanet, SCM, or
        # forcing.dust_file=null): emit nothing WITHOUT validating the inputs a
        # disabled scheme never reads, so an emission-free run cannot fail on
        # preset-specific companion data.
        has_source = (forcing is not None
                      and getattr(forcing, "dust_source", None) is not None)
        if not has_source:
            return self._inert(state, diagnostics, from_model_level, ncols)
        _require_companions(forcing, ncols, p)
        pot = jnp.clip(_column_field(forcing, "dust_source", ncols), 0.0, 1.0)
        # Snow-covered share of the land, glaciers included (the
        # ``ForcingData`` snow convention; no glacier map reads as none).
        slim = diagnostics.get(SLIM_LAND_KEY)
        if slim is not None and getattr(forcing, "slim_properties", None) is not None:
            # The SLIM land carries the soil water and snow HAM reads from
            # ECHAM's land (``ws/wsmx`` and ``sn``), so the gates read them.
            snow, wetness = slim_dust_gates(slim, forcing, terrain, ncols)
        else:
            glacier = getattr(forcing, "glacier_fraction", None)
            snow = land_snow_cover(
                _column_field(forcing, "snowc_am", ncols),
                None if glacier is None
                else _column_field(forcing, "glacier_fraction", ncols))
            wetness = _relative_soil_wetness(forcing, ncols)

        z0 = self._roughness(forcing, ncols, p)
        # MB95 (17). With the default ndurough = z0s the log is zero and feff ≡ 1;
        # the obstacle-spacing factor is 1 because the Fortran never sets d1.
        feff = jnp.clip(
            1.0 - jnp.log(z0 / p.r_dust_z0s)
            / jnp.log(p.aeff * (p.xeff / p.r_dust_z0s) ** 0.8), 0.0, 1.0)
        u_star = VK * (u10 * 100.0) / jnp.log(ZZ / z0)     # MB95 (15), cm/s

        nduscale = self._region_scale(forcing, ncols, p)
        utsc = self._threshold_scale(forcing, ncols, p)
        safe_feff = jnp.where(feff > 0.0, feff, 1.0)
        # The cheap pre-gate uses umin = 21 cm/s (min_k u*t rounded up) and,
        # faithfully to the Fortran, omits utsc — so where utsc < 1 it withholds
        # a cell whose per-class threshold is already cleared (#804 discussion).
        mask = ((feff > 0.0)
                & (u_star > 0.0)
                & (u_star >= p.r_dust_umin * nduscale / safe_feff)
                & (pot > p.r_dust_lai))

        srel, srel_v, su_srel_v = soil_size_distributions(p.soil_table, d)
        weight_matrix = emission_weight_matrix(
            srel, srel_v, su_srel_v, d, self._accum_um, self._coarse_um)
        alpha = jnp.stack([p.soil_table[jf - 1, ALPHA_COL]
                           for jf, _ in MIXTURE_ROWS])                   # (nrow,)

        uth = threshold_friction_velocity(
            d, p.a_rnolds, p.b_rnolds, p.x_rnolds, p.d_thrsld, p.uth_coeff)
        safe_u = jnp.where(mask, u_star, 1.0)
        if p.fecan_moisture:
            # Fécan et al. (1999): the threshold rises once the soil water
            # exceeds the texture's residual moisture. The Fortran feeds this
            # branch min(ws/ρ_p, 1) — the bucket's water DEPTH scaled by the
            # particle density, Cheng's gravimetric stand-in — not the relative
            # wetness the saturation cut-off uses. jcm carries no absolute soil
            # water, so ``soilw_rel`` stands in here as well: a declared
            # approximation, and one that only bites on the ``ndust = 2`` path
            # this branch is exclusive to (#787).
            w_res = p.soil_table[:, WRES_COL] * 100.0                    # (17,)
            w = wetness * 100.0
            excess = w[None, :] - w_res[:, None]                         # (17, ncols)
            wet_soil = excess > 0.0
            # d(x^0.68)/dx is infinite at x = 0, and jnp.maximum's zero
            # cotangent turns that into NaN, so the dry branch never sees 0**p.
            safe = jnp.where(wet_soil, excess, 1.0)
            wet = jnp.where(wet_soil,
                            jnp.sqrt(1.0 + 1.21 * safe ** 0.68), 1.0)
            # fdp1/fdp2 carry solspe(j, nspe) for j = the FLUX texture, so the
            # two preferential rows both take type 10's residual moisture.
            wet = jnp.stack([wet[jf - 1] for jf, _ in MIXTURE_ROWS])     # (nrow, ncols)
            ratio = (uth[None, :, None] * wet[:, None, :]
                     * (nduscale * utsc / safe_feff / safe_u)[None, None, :])
            base = _saltation(ratio, safe_u)
            aggregates = jnp.einsum("rck,rki->rci", weight_matrix, base)
        else:
            ratio = uth[:, None] * (nduscale * utsc / safe_feff / safe_u)[None, :]
            base = _saltation(ratio, safe_u)                             # (191, ncols)
            aggregates = jnp.einsum("rck,ki->rci", weight_matrix, base)

        row_weights, psrc = self._soil_weights(forcing, ncols, p)
        # The preferential source keeps type 10's magnitude but switches its
        # emitted spectrum to type 11 (clay) above HIGH_WIND_MS — a hard step
        # with zero gradient (#664), ported as the step it is.
        high = u10 > HIGH_WIND_MS
        row_weights = row_weights + [psrc * (1.0 - high), psrc * high]
        weights = jnp.stack(row_weights) * alpha[:, None]                # (nrow, ncols)
        moments = jnp.einsum("rci,ri->ci", aggregates, weights)          # (5, ncols)

        # g cm⁻² s⁻¹ -> kg m⁻² s⁻¹ is ×1e4 (area) ×1e-3 (mass); the snow factor
        # and the potential-source multiplier are both unconditional, and a
        # saturated soil emits nothing in every preset.
        dry_scale = jnp.where(mask, 10.0 * (1.0 - snow) * pot, 0.0)
        scale = jnp.where(wetness <= p.w0, dry_scale, 0.0) * p.flux_scale
        mass_acc = moments[0] * scale
        mass_cor = moments[2] * scale
        mass_all = moments[4] * scale

        if self._fixed_number_factor is not None:
            # M7: number from HAM's own fixed mass-median-radius factors
            # (``mo_ham_m7_emissions.f90:261-262``), not the emitted
            # spectrum's own number-conserving diameter.
            fac_acc, fac_cor = self._fixed_number_factor
            fluxes = [("du", self._accum.short, mass_acc, None, fac_acc),
                      ("du", self._coarse.short, mass_cor, None, fac_cor)]
        else:
            num_acc = moments[1] * scale
            num_cor = moments[3] * scale
            # Number-conserving emitted diameter within each window: the
            # diameter at which one particle's mass equals mass/number,
            # D = (ΣF / Σ(F/D³))^(1/3).
            d_acc = _effective_diameter(mass_acc, num_acc, self._accum_um)
            d_cor = _effective_diameter(mass_cor, num_cor, self._coarse_um)
            fluxes = [("du", self._accum.short, mass_acc, d_acc),
                      ("du", self._coarse.short, mass_cor, d_cor)]
        tracer_tends = distribute_surface_flux(self._spec, fluxes, air_density, dz)

        tendency = PhysicsTendency(
            u_wind=jnp.zeros_like(state.u_wind),
            v_wind=jnp.zeros_like(state.v_wind),
            temperature=jnp.zeros_like(state.temperature),
            specific_humidity=jnp.zeros_like(state.specific_humidity),
            tracers=tracer_tends,
        )
        diagnostics = accumulate_emission_fluxes(
            diagnostics, tracer_tends, air_density, dz)
        diagnostics = {**diagnostics,
                       MODEL_LEVEL_WIND_KEY: jnp.maximum(
                           diagnostics.get(MODEL_LEVEL_WIND_KEY, 0.0),
                           from_model_level),
                       DUST_SUPERCOARSE_KEY: mass_all - mass_acc - mass_cor,
                       DUST_WETNESS_KEY: wetness,
                       DUST_SALTATION_GATE_KEY: (
                           moments[4] * dry_scale > 0.0).astype(wetness.dtype)}
        return tendency, diagnostics


def _saltation(ratio, u_star):
    """MB95 (28)/(33) saltation factor ``(1+R)²(1−R)·cd·u*³``, zero below threshold."""
    factor = (1.0 + ratio) ** 2 * (1.0 - ratio)
    return jnp.where(ratio < 1.0, factor, 0.0) * CD * u_star ** 3


#: Number integral ``sum(F / D**3)`` [kg m^-2 s^-1 cm^-3] (``F`` the emitted
#: mass flux, ``D`` the diameter in cm) and mean particle volume [cm^3] below
#: which the number-conserving diameter is held in the derivative. 1e-5 is the
#: integral of 1e-17 kg m^-2 s^-1 of 1 um dust (``F / D**3`` with ``D`` = 1e-4
#: cm), some six orders below an emitting source's flux; 1e-15 cm^3 is a 0.1 um
#: particle, below the emitted windows.
_HOLD_NUMBER_INTEGRAL = 1.0e-5
_HOLD_MEAN_VOLUME = 1.0e-15


def _effective_diameter(mass, number_integral, window_um):
    """``(Σ F / Σ F/D³)^(1/3)`` [m], falling back to the window's centre when idle."""
    fallback = math.sqrt(window_um[0] * window_um[1]) * 1.0e-6
    ok = number_integral > 0.0
    # Below the holds the diameter is a constant in the derivative: a window
    # with a vanishing emitted number has no particles to size, and the
    # quotient and cube-root derivatives (1/number, ratio**(-2/3)) overflow.
    ratio = masked_divide(mass, number_integral, floor=0.0,
                          hold=_HOLD_NUMBER_INTEGRAL, fill=1.0)
    cube_root = guarded_power(ratio, 1.0 / 3.0, hold=_HOLD_MEAN_VOLUME)
    return jnp.where(ok, cube_root * 1.0e-2, fallback)
