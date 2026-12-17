"""Every ECHAM term's derivative, term by term, on one column.

``gradient_finiteness_test`` asks whether a *whole rollout* differentiates; this
module asks the same question of each ``PhysicsTerm`` on its own, so a term that
loses its gradient is named rather than merely making the stack NaN. Two things
are checked per (term, operating point):

* **finiteness** — one jvp and one vjp through the term, with a per-leaf
  direction from :mod:`jcm.testing`, must be finite. This is the #558 /
  masked-``inf`` class and needs no tolerance and no assumption about which
  outputs are live. It is asserted directly rather than through
  ``check_gradients(reference="adjoint")`` because that reference additionally
  requires *every* differentiable output leaf to be non-zero, which no term
  satisfies across a whole diagnostics struct at a single operating point — a
  warm column has no snow flux, a cloud-free layer no effective radius.
* **a reference** — ``check_gradients`` against a central difference where one
  exists, and against the adjoint identity plus named live inputs where the
  term's own activation boundary means no two-sided derivative exists (see
  ``_CHECKS``).

Three choices shape what these checks mean.

**One column, not a grid.** The perturbation is a fraction of each leaf's RMS,
so on a 2048-column grid *some* column crosses *some* ``where`` threshold at
every rung of the ladder and no step is ever usable — the failure would be a
property of the grid, not of the term. One column at a chosen sounding makes
every branch the term takes one this file picked.

**Two regular operating points.** ``stable`` is a subtropical column with no
convection and no orography; ``convecting`` is a moist tropical column over a
hill, where convection, precipitation and the orographic drag are all active.
Several terms are differentiable at one and sit on an activation boundary at
the other, and that difference is itself the result.

**A fade sweep at the ``convecting`` point, checked for finiteness only.** A
real column holds reservoirs that are exactly zero (a clear cell's cloud water,
the rain flux below a dry layer, an aerosol mode nothing has been emitted
into, the wind of a calm night) and others many decades above underflow but far
below anything a scheme treats as present, and a derivative can be non-finite
only there: a denominator just above a mask threshold, an exact zero under a
root while its neighbours are live, a mode that has number but no mass. The
regular points reach none of that, and setting every reservoir to one tiny
value at once gates most paths off (no rain, no wet deposition). So the
finiteness case of each term at ``convecting`` also differentiates the column
with *one family* of reservoirs (``_FADE_FAMILIES``: aerosol mode mass, mode
number, gases, cloud condensate, cloud number, precipitation and convective
fluxes, cover, wind, TKE, sub-grid orography, optical depth, and ``all`` of
them) multiplied by each factor of ``_FADE_FACTORS`` (1e-8, 1e-20, 1e-32 and
exactly 0; fewer for the radiation terms) while everything else stays live.
Families are matched by leaf name, so a new tracer falls into one by pattern,
and a family with no non-zero leaf in a term's inputs is skipped. The
aerosol-cloud composition's own terms are swept the same way. The derivatives
are taken along all-ones directions through the one compiled program of the
term (``_shared_jit``). Only finiteness is asserted: a derivative a scheme
deliberately holds at zero below a threshold has no two-sided difference
quotient to be compared with.

**The column's geometry is held fixed.** ``MoistAirColumnState`` publishes
pressure, density, layer thickness and heights as deterministic functions of
the state; the model recomputes them every step. Perturbing them *independently
of* the state they come from is not a direction the model can move in, and with
a step relative to each leaf's RMS it is actively destructive: ``pressure_half``
spans 1 Pa to 1e5 Pa, so a 0.05% displacement of its RMS is 25 Pa — many times
the whole pressure of the top levels, which it drives negative. Those eight
fields (:data:`_FIXED_GEOMETRY`) are therefore closed over, not passed as
arguments. The rest of what that term publishes is *not*: ``thermo_run`` is the
environment temperature and humidity most schemes actually read — Tiedtke's
``temperature_env`` comes from there, not from ``state.temperature`` — so
freezing it would sever the state's own path into half the package and report
``state/temperature`` as a dead input. Everything else the term reads — the
prognostic state, the upstream diagnostics, forcing and terrain — is perturbed.

The outputs checked are the tendency ledger plus the diagnostics the term
declares in ``provides``, i.e. its own output contract. Diagnostics that merely
pass through would otherwise contribute an identity derivative to the
projection and dilute what the term actually computed. A cell may narrow that
further (``_Check.outputs`` / ``_Check.skip_outputs``) where the term returns a
field as a structural zero — a microphysics scheme's momentum tendency, a
gravity-wave scheme's moisture tendency — because the ``"adjoint"`` reference
requires every output it is given to be live.

The last section turns the same replay on the *parameters*: every float leaf
of every term's ``nnx.Param`` structs, for the ECHAM package, the aerosol-cloud
package (JAM feeding the Lohmann 2M scheme), the idealized grey radiation and
SPEEDY, must carry a finite derivative of the term's outputs — one subtest per
leaf, so a failure names the term, the operating point and the parameter.
That is where a masked fractional power of a parameter times a vanishing field
(#663) shows up, and where a closed-over or untraceable parameter does.
"""

from __future__ import annotations

import dataclasses
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

import jcm.constants as c
from jcm.column_coordinates import ColumnCoordinates
from jcm.forcing import ForcingData, SolarGeometry
from jcm.physics.aerosol.macv2_natural_test import _climatology
from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
    saturation_mixing_ratio,
)
from jcm.physics.echam.echam_levels import get_echam_levels
from jcm.physics.echam.echam_terms import echam_physics
from jcm.physics.echam.testing import idealized_echam_physics
from jcm.physics_interface import PhysicsState
from jcm.terrain import TerrainData
from jcm.testing import (_cotangent, _leaf_names, _tangent,
                         check_gradients)

# Replaying twelve terms and walking a step ladder for each takes minutes in
# total, which is a slow-suite cost rather than a per-push one. The individual
# cases are seconds each once the module-scoped replay is cached.
pytestmark = pytest.mark.slow

_NLEV = 47


@dataclasses.dataclass(frozen=True)
class _OperatingPoint:
    """A single column and the surface it sits over."""

    sst: float
    #: Relative humidity in the moist lower troposphere and well above it; the
    #: profile decays from one to the other over ``moist_depth_m``. A single
    #: constant will not do: Sundqvist diagnoses no cloud at all below its
    #: critical RH, and a term downstream of a cloud-free column is inert, so
    #: the check would be measuring nothing.
    rh_boundary_layer: float
    rh_free_troposphere: float
    moist_depth_m: float
    #: Strength [K] of a temperature inversion at the mixed-layer top, which is
    #: what ECHAM's stratocumulus enhancement looks for.
    inversion_k: float
    wind: float
    mixed_layer_top_m: float
    orography_m: float
    latitude_deg: float
    #: Peak cloud liquid / ice mixing ratio [kg/kg] of the seeded deck.
    cloud_liquid: float
    cloud_ice: float
    #: Large-scale moisture convergence [kg/m²/s] into the lowest eight
    #: levels, handed to the replay as the previous step's dynamics (the
    #: ``_prev_step`` carry from which Tiedtke reconstructs the dynamics part
    #: of ECHAM's ``pqte``). ECHAM convects where the sub-cloud layer gains
    #: moisture (``zdqpbl > 0``) and closes the cloud-base flux on that gain
    #: (``mo_cumastr.f90`` l.560-567), so a deep plume needs the
    #: boundary-layer convergence a convecting tropical column is under.
    convergence: float = 0.0
    #: Humidity of the mixed layer: ``True`` holds it at the value of the
    #: mixed layer's top level, so the layer is mixed in ``q`` as it is in
    #: ``θ`` (a convective boundary layer's structure); ``False`` keeps the
    #: relative-humidity profile through it. A dry-adiabatic layer whose
    #: ``q`` falls with height has ``θ_v`` falling with height: it is
    #: absolutely unstable, and ECHAM's closure (``vdiff.f90`` l.819-832, the
    #: Louis unstable branch at the shear floor of an unsheared layer) mixes
    #: it out within one step with ``K_h`` of order 1e4 m²/s, carrying the
    #: sub-cloud moisture above the cloud base.
    well_mixed_humidity: bool = False


_POINTS = {
    # Subtropical marine stratocumulus over a flat ocean: a moist, capped
    # boundary layer under dry free troposphere, statically stable, no
    # convection, and no sub-grid orography — so the Lott-Miller gate never
    # opens and every SSO denominator is zero, which is the aquaplanet
    # degeneracy issue #558 exists for.
    "stable": _OperatingPoint(
        sst=292.0, rh_boundary_layer=0.97, rh_free_troposphere=0.3,
        moist_depth_m=1500.0, inversion_k=5.0, wind=6.0,
        mixed_layer_top_m=1000.0, orography_m=0.0, latitude_deg=25.0,
        cloud_liquid=2.0e-4, cloud_ice=0.0),
    # Moist tropical over a 400 m hill: conditionally unstable through a deep
    # moist layer, with a sub-cloud layer well mixed in θ and q (ECHAM's
    # ``cubase`` lifts a dry parcel from the lowest level, so an unmixed
    # sounding cannot trigger Tiedtke at any physical ``zlift``; and a layer
    # mixed in θ alone is absolutely unstable in θ_v, which the vertical
    # diffusion mixes out on the first step, carrying the sub-cloud moisture
    # above the cloud base so that cumastr's ``zdqpbl`` turns negative), a
    # deep condensate load, and enough orography to activate Lott-Miller
    # (whose term is handed the column as land, ``_term_terrain``).
    "convecting": _OperatingPoint(
        sst=302.0, rh_boundary_layer=0.95, rh_free_troposphere=0.7,
        moist_depth_m=9000.0, inversion_k=0.0, wind=8.0,
        mixed_layer_top_m=900.0, orography_m=400.0, latitude_deg=5.0,
        cloud_liquid=4.0e-4, cloud_ice=4.0e-5, convergence=3.0e-4,
        well_mixed_humidity=True),
}

# Inputs held fixed, because they are absent at both operating points rather
# than small there, and every one of them is a non-negative fraction: a land
# fraction and a sea-ice fraction on an open tropical ocean, and the snow cover
# that goes with them. A leaf pinned at the boundary of its own domain has no
# two-sided derivative — displacing it downwards asks the surface scheme for
# its response to a negative tile fraction — so the whole direction along it is
# wasted, and with the tile selectors it crosses it reports a jump rather than
# a gradient. This is about the domain, never about convergence: no leaf is
# here because the check reads better without it.
_FIXED_INPUTS = ("fmask", "sice_am", "snowc_am")

# The purely geometric part of what ``MoistAirColumnState`` publishes: closed
# over rather than perturbed (see the module docstring). Spelled out rather
# than taken as ``MOIST_AIR_FIELDS`` so that adding a field to that tuple
# cannot silently remove it from the checked direction.
_FIXED_GEOMETRY = (
    "pressure_full", "pressure_half", "height_full", "height_half",
    "air_density", "pressure_thickness", "layer_thickness", "surface_pressure",
)

# The composition this module sweeps, in order. Asserted against the factory in
# ``test_every_term_is_covered`` so a term added to ``echam_physics`` cannot
# slip through unchecked.
_TERM_NAMES = (
    "moist_air_column_state",
    "echam_boundary_conditions",
    "macv2_sp_aerosol",
    "macv2_natural_aerosol",
    "simple_chemistry",
    "sundqvist_cloud_fraction",
    "rrtmgp_radiation",
    "tte_tke_vertical_diffusion",
    "echam_surface",
    "tiedtke_convection",
    "echam_1m_microphysics",
    "echam_surface_exchange",
    "hines_gwd",
    "lott_miller_sso",
)

_CONDENSATE_CLIP_KINK = (
    "jcm/physics/radiation/grey_two_stream/radiation_scheme.py:314-315 — "
    "cloud_water = jnp.maximum(cloud_water, 0.0), and the same for cloud_ice, "
    "applied to the condensate this scheme reads straight from the state "
    "tracers (cloud_data.py:317, radiation_cloud_fields, ECHAM's cover-then-"
    "radiation order). The seeded deck leaves that tracer at exactly 0 in most "
    "layers, so the clip sits ON the operating point: the plus and minus "
    "displacements are clipped in disjoint sets of layers, the two one-sided "
    "secants therefore measure different physics and stay O(1) apart at every "
    "rung, and the cloud optics' fractional dependence on the condensate path "
    "makes the central secant grow rather than converge as the step shrinks. "
    "Bisecting the direction one input leaf at a time puts the whole gap on "
    "one leaf: at the stable point state/tracers/qi alone gives D-=-1549, "
    "D+=0 against the full direction's -1606/-101, and at the convecting one "
    "state/tracers/qc alone gives 2070/-9.1 against 1243/-584. Freezing both "
    "drops the remaining gap an order of magnitude without restoring a "
    "reference — a one_sided of 0.3 to 0.5 survives on the cloud-fraction and "
    "aerosol leaves, and below eps ~ 1e-5 the projection is float32 noise. "
    "Not a lost gradient: every derivative here is finite in both modes, and "
    "the clip is the physics (negative condensate must not radiate). (#843)"
)

# The environment a column scheme actually reads. ECHAM hands ``cucall`` and
# ``cloud`` the provisional ``ztp1 = ptm1 + ptte*dt``, and the port follows: the
# schemes take T and q from the running ``thermo_run`` view, and touch
# ``state.temperature`` only for its shape. Naming ``state/temperature`` live
# would therefore assert something false about the port rather than about the
# scheme.
_ENVIRONMENT = ("['thermo_run']/['temperature']",
                "['thermo_run']/['specific_humidity']")

# The 1M scheme follows ECHAM's ``cloud`` argument list instead: the step-start
# state is its anchor (``ptm1``, ``pqm1``) and the running tendency of the
# upstream terms, ``_tendency_run``, is its increment (``ztmst*ptte``). This
# check holds plumbing keys fixed, so only the anchor can be live here; the
# increment path is differentiated by the package test below and by
# ``echam_1m_test.py``.
_ONE_MOMENT_ENVIRONMENT = ("[0]/temperature", "[0]/specific_humidity")

# The outputs of ``tte_tke_vertical_diffusion`` that are structural zeros on
# the two ocean columns: the land tile's fluxes and JSBACH humidity factors
# (the land fraction is a fixed 0, ``_FIXED_INPUTS``), the tile fractions
# (built from the fixed land and sea-ice fractions), the land's snow-melt
# heat flux (zero by construction away from a melt cap: the residual of a
# balance that closes, whose derivative is round-off, as in
# ``_LAND_TILE_SKIP``), the sea-ice tile's surface-temperature balance
# (``_ICE_BALANCE_ZEROS``) and the PBL height. That
# is ECHAM's ``zghabl/g = min(50000, pgeom1(ihpbl))/g`` (``vdiff.f90``
# l.761); on a cold start ``u*`` is ECHAM's 1 m/s, the dynamic height
# ``0.3·u*/max(|f|, 5e-5)`` is above 5 km at both latitudes, and the cap holds
# it at 50000/g at both points, so its derivative is exactly zero there.
# The sea-ice tile's ``s_sicetemp`` balance is gated on the sea-ice fraction
# (``jnp.where(has_ice, ...)``), which is the fixed 0 of ``_FIXED_INPUTS`` on
# every column this module sweeps: the three published fluxes are exactly 0.
_ICE_BALANCE_ZEROS = (
    "surface/ice_net_heat_flux", "surface/ice_conductive_heat_flux",
    "surface/ice_melt_residual_flux")

_TTE_TKE_STRUCTURAL_ZEROS = _ICE_BALANCE_ZEROS + (
    "surface/land_latent_heat_flux", "surface/land_evaporation",
    "surface/cair", "surface/csat", "surface/snow_melt_heat_flux",
    "vertical_diffusion/pbl_height", "vertical_diffusion/surface_fraction")

_CHEMISTRY_RELAXATION_KINK = (
    "jcm/physics/chemistry/simple_chemistry.py:313-314 — the term splits its net "
    "ozone relaxation rate into ozone_production = jnp.maximum(ozone_tendency, "
    "0.0) and ozone_loss = jnp.maximum(-ozone_tendency, 0.0), a corner at "
    "ozone_tendency == 0. On the replay's first step the term relaxes toward "
    "target = fixed_ozone_distribution(state) while current_ozone is the "
    "climatology EchamBoundaryConditions seeded from that SAME distribution, so "
    "ozone_tendency = (target - current)/tau is bit-identically 0 at every level "
    "and the operating point sits exactly on that corner (ozone_production == 0, "
    "ozone_loss rms 2.5e-13). Perturbing temperature (which moves target through "
    "the height profile) or current_ozone lifts the tendency off zero into "
    "production on one side and loss on the other, so the two one-sided secants "
    "measure the two arms of the split — D- ~ +5e7, D+ ~ -4e7 — and stay O(1) "
    "apart at every rung while the central secant sits stably at their mean; no "
    "central difference exists. Both operating points sit on it for the same "
    "reason. Not a lost gradient: both AD modes are finite (the finiteness case "
    "passes) and the production/loss split is the physics. (#843)"
)


@dataclasses.dataclass(frozen=True)
class _Check:
    """How one (term, operating point) cell is checked.

    ``reference="adjoint"`` is for a cell whose central difference reports the
    term's activation boundary rather than its derivative — the projection
    scales as ``jump/eps`` or the two one-sided secants stay O(1) apart however
    small the step. What remains there is the adjoint identity and a per-leaf
    assertion that the named inputs are live, which is what ``live_inputs`` is
    for.
    """

    reference: str = "difference"
    rtol: float = 2.0e-2
    adjoint_rtol: float = 1.0e-4
    live_inputs: tuple[str, ...] = ()
    #: ``"all"`` checks the tendency ledger and the ``provides`` diagnostics;
    #: ``"tendency"`` checks only the ledger. The narrow form is for a cell
    #: under the ``"adjoint"`` reference, which demands every checked output be
    #: live: a diagnostics struct always has fields that are legitimately zero
    #: at one operating point (no CAPE diagnostic is filled, no ice detrains
    #: from a warm plume), and listing them one by one would be a running
    #: inventory of the struct rather than a check.
    outputs: str = "all"
    #: Output keys dropped even from the ledger, each because the term returns
    #: that field as a structural zero rather than computing it. A
    #: ``"key/field"`` entry drops one field of a struct-valued diagnostic
    #: (see ``_drop_outputs``).
    skip_outputs: tuple[str, ...] = ()
    #: Input leaves held fixed in this cell on top of ``_FIXED_INPUTS``, each
    #: because the replay puts it on a code-path selector (see ``_freeze``).
    fixed_inputs: tuple[str, ...] = ()
    xfail_reference: str | None = None
    xfail_finiteness: str | None = None
    #: Why the ``"adjoint"`` reference is checked in float64: the arguments
    #: are promoted and the check runs under ``jax.enable_x64``, where the
    #: identity is exact up to round-off, instead of against float32 noise
    #: that is a property of the compiled code (``_promoted_to_float64``).
    #: The float32 finiteness check stays. ``None``: checked in the model's
    #: precision.
    adjoint_in_float64: str | None = None
    #: The term is inactive at this point, as its reference scheme is there:
    #: the reference check asserts that its tendency ledger is exactly zero
    #: instead of looking for a derivative that has nothing to describe.
    #: Finiteness is checked as everywhere else. The reason says why the
    #: term is off.
    off: str | None = None


# The outputs of ``sundqvist_cloud_fraction`` that are structural zeros: its
# tendency ledger (the cover emits none) and the step's convective-detrainment
# fields of ``clouds``, which the cover resets for ``TiedtkeConvection`` to
# write.
_SUNDQVIST_STRUCTURAL_ZEROS = (
    "u_wind", "v_wind", "temperature", "specific_humidity",
    "tracers/qc", "tracers/qi",
    "clouds/conv_detrainment_qc", "clouds/conv_detrainment_qi")

# ``macv2_natural_aerosol``'s cell (see ``_CHECKS``): the slot leaves that sit
# exactly at zero and select the empty-layer limits, the climatology's band
# limits and layer bounds, and the slot fields the term passes through.
_NATURAL_AEROSOL_SELECTORS = (
    "aod_sw_per_band", "aod_lw_per_band", "ssa_lw_per_band",
    "asy_lw_per_band")
_NATURAL_AEROSOL_GEOMETRY = tuple(
    f"natural_aerosol/['{name}']" for name in (
        "wavenumber_lower_sw", "wavenumber_upper_sw", "wavenumber_lower_lw",
        "wavenumber_upper_lw", "layer_bottom", "layer_top"))
_NATURAL_AEROSOL_PASS_THROUGH = tuple(
    f"aerosol/{name}" for name in (
        "aod_profile", "ssa_profile", "asy_profile", "aod_anthropogenic",
        "aod_background", "cdnc_factor", "Nccn", "angstrom"))

# Cells that are not the default. Keyed by (term, operating point); a term name
# alone applies to both points.
_CHECKS: dict = {
    # The boundary conditions read the carried land skin temperature (#979),
    # which a cold start holds at exactly 0 — the "unset" value that selects
    # the stl_am seed. Along that leaf the term jumps from the seed to the
    # perturbation itself, so no two-sided derivative exists there; once set
    # (every later step) it is an ordinary input, checked over land by
    # ``test_land_tile_term_gradients``.
    "echam_boundary_conditions": _Check(fixed_inputs=("land_surface_temperature",)),
    # The idealized grey radiation is not in the ECHAM composition; its term is
    # checked on its own by the ``test_grey_radiation_term_*`` tests below.
    # Finiteness holds at both points; only the two-sided reference is
    # missing, and for a reason that is the operating point rather than the
    # scheme.
    "grey_two_stream_radiation": _Check(xfail_reference=_CONDENSATE_CLIP_KINK),

    # The chemistry relaxes ozone toward a target it also seeds the current
    # field from, so on the replay's first step the net rate is zero and the
    # production/loss split sits exactly on its corner at both points; finiteness
    # holds, the two-sided reference does not. See ``_CHEMISTRY_RELAXATION_KINK``.
    "simple_chemistry": _Check(xfail_reference=_CHEMISTRY_RELAXATION_KINK),

    # RRTMGP has no central difference at either point, so the adjoint
    # identity is its reference. The gas optics are not the obstruction: they
    # interpolate their tables linearly in temperature, log-pressure and the
    # binary-species fraction, and along ``state/temperature`` and
    # ``state/specific_humidity`` alone, with the library promoted to float64,
    # the central difference agrees with AD to 1.5 % or better at every rung
    # from 1.25e-4 down to 6e-8 at both points. Two things are, and they
    # stack.
    #
    # 1. Inputs that sit exactly at zero. Where a condensate tracer is 0 the
    #    term has a kink: a negative step is clipped by
    #    ``prepare_radiation_state`` (grey_two_stream/radiation_scheme.py:
    #    221-222, the grey term's ``_CONDENSATE_CLIP_KINK`` on this scheme's
    #    path) and changes nothing, a positive step radiates, and AD returns
    #    the cloud-free side's derivative, 0. ``qi`` is 0 at every level of
    #    the stable column, and ``qc`` is 0 at 9 of the 17 convecting levels
    #    the radiation treats as cloudy (cloud fraction above 2e-3). Along
    #    ``qi`` alone on the stable column in float64, AD is exactly 0 and the
    #    secant into cloud is +919 at the last rung and still rising: the
    #    Moss/Foot radius (83.8 IWC^0.216) gets smaller as the step does, so
    #    the extinction per unit ice keeps growing until the radius reaches
    #    the table floor, at an ice content far below these steps on an
    #    all-zero leaf. With the ice radius pinned at that floor the same
    #    secant converges to +852. Along the full seed-0
    #    direction the stable column's float64 secants end at D- = +724 and
    #    D+ = -188 against an AD value of -196, and on the convecting column
    #    the condensate keeps them about 9 % apart down to the last rung.
    #    MACv2-SP's longwave aerosol triple (``aod/ssa/asy_lw_per_band``) is
    #    identically 0 at both points too, and on the stable column, with the
    #    condensate held fixed, it alone keeps the float64 secants from
    #    agreeing above a step of 1e-7. With the condensate tracers and every
    #    identically-zero input held fixed, the float64 central difference
    #    agrees with AD to 1.5 % or better at every rung from 3e-5 down to
    #    6e-8 at both points. The clip is the physics (negative condensate
    #    must not radiate); the kink is tracked in #843.
    # 2. float32. The library runs in float32 by construction (see
    #    ``radiation_scheme_rrtmgp``), and the heating of the top few-Pa
    #    layers is a difference of two large fluxes. Along T and q alone at a
    #    step of 1e-6, the float32 heating at the 1 and 4 Pa levels moves by
    #    6e-8 to 3e-7 K/s where float64 moves by about 1e-9. From a step of
    #    6.25e-5 to 1e-6 (62x smaller) the float64 change falls 27x to 72x
    #    and the float32 one 1x to 15x, so it is rounding, not response. With
    #    the inputs of (1) held fixed, the float32 ladder still finds no
    #    usable rung at either point.
    #
    # Holding the zero-valued inputs fixed would remove (1) but not (2), and
    # would stop checking the condensate's gradient where it is non-zero, so
    # the reference is the adjoint identity. It holds to at most 4.9e-5 over
    # seeds 0-5 at both points (float32 reduction order through the
    # per-g-point solves; 1e-3 keeps ~20x headroom), and the two inputs
    # radiation reads from the state must be live. The term returns heating
    # only: its momentum and moisture tendencies are structural zeros, and its
    # diagnostics carry fields that are legitimately zero here (the ``*_noa``
    # slots with no aerosol-free companion), hence the tendency-only output.
    "rrtmgp_radiation": _Check(
        reference="adjoint", adjoint_rtol=1.0e-3, outputs="tendency",
        skip_outputs=("u_wind", "v_wind", "specific_humidity",
                      "tracers/qc", "tracers/qi"),
        live_inputs=("[0]/temperature", "[0]/specific_humidity")),

    # ``macv2_natural_aerosol`` (handed a climatology, ``_term_forcing``) mixes
    # the background into the slot as sums of τ, τω and τωg and completes them
    # with divisions that take the reference's limits where a layer holds no
    # optical depth (``add_to_aerosol``: ω → 1, g → 0). Above the plumes and
    # above the climatology's 20 km lid a layer is empty of both, in every
    # band: 19 of the 47 levels here. There the slot's ``aod_sw_per_band`` is
    # exactly 0, the selector of that limit, and no two-sided derivative
    # exists along it: a positive step makes ω and g follow the slot's own
    # values, a negative one (a negative optical depth) leaves the limits,
    # and AD returns the empty layer's side. With the leaf free the central
    # difference converges, stably at every rung, to the mean of the two
    # sides, a fixed 12 away from AD at seed 2 on projections of 250 to 330.
    # The slot's longwave triple is exactly 0 at every level (MACv2-SP writes
    # none) and is the same selector for the longwave single-scattering
    # albedo. Those four leaves are held fixed for that reason; the derivative
    # with respect to an optical depth that is present is checked on
    # ``add_to_aerosol`` itself (``macv2_natural_test.py``). The band limits
    # select which climatology band a radiation band reads, and the layer
    # bounds are the climatology's vertical grid: geometry, as
    # ``_FIXED_GEOMETRY`` is for the model's own column. The anthropogenic
    # column, the layer profiles and the Twomey fields pass through the term
    # untouched and would only add an identity to the projection
    # (``_NATURAL_AEROSOL_PASS_THROUGH``); the total column is not among
    # them, because the term adds the background's 550 nm columns to it.
    "macv2_natural_aerosol": _Check(
        fixed_inputs=_NATURAL_AEROSOL_SELECTORS + _NATURAL_AEROSOL_GEOMETRY,
        skip_outputs=_NATURAL_AEROSOL_PASS_THROUGH),

    # ``sundqvist_cloud_fraction``'s value is ECHAM's cover, and its
    # derivative is, by design, that of the smooth surrogates of the b0 clip
    # and of the inversion stability test (``sundqvist._cover_surrogate``,
    # ``_zsat_surrogate``; docs/source/design/surrogate_gradients.md). A
    # central difference of the value therefore disagrees with AD wherever a
    # level sits near a clip edge or a column near the stability threshold
    # (8 % on the convecting column's projection), which is the surrogate
    # working, not a lost gradient. The cell checks what a surrogate
    # derivative must satisfy here: finite, not identically zero, adjoint,
    # and live in the temperature and humidity. That the derivative is the
    # surrogate's, that the surrogate is smooth, and how far it lies from the
    # value are checked on the functions themselves in ``sundqvist_test.py``.
    # Its tendency ledger and the detrainment fields are structural zeros
    # (``_SUNDQVIST_STRUCTURAL_ZEROS``).
    "sundqvist_cloud_fraction": _Check(
        reference="adjoint",
        skip_outputs=_SUNDQVIST_STRUCTURAL_ZEROS,
        live_inputs=("[0]/temperature", "[0]/specific_humidity")),
    # The stable column is exactly clear, and ``clouds.total_cloud_cover``, the
    # maximum-random overlap of that fraction, has only a subgradient at tied
    # layers: with every layer exactly zero JAX's tie rule gives the interior
    # layers a derivative of exactly zero (and the surrogate tangent of the end
    # layers is itself zero here), where the one-sided derivative is +1
    # (#1013). The convecting column has no exact ties between its cloudy
    # layers and checks the cover.
    ("sundqvist_cloud_fraction", "stable"): _Check(
        reference="adjoint",
        skip_outputs=_SUNDQVIST_STRUCTURAL_ZEROS + ("clouds/total_cloud_cover",),
        live_inputs=("[0]/temperature", "[0]/specific_humidity")),

    # TTE-TKE, the 1M microphysics and Hines each cross an internal activation
    # boundary under this direction, and none of them has a central difference
    # because of it: the secant doubles as the step halves — ``jump/eps``, a
    # jump of order one RMS-unit inside the step — and the two one-sided
    # secants stay O(1) apart down to the last rung. Repeating it in float64
    # leaves the jump exactly where it was, so it is the scheme's own switch
    # and not float32 noise. The adjoint identity and per-leaf input liveness
    # are what remain meaningful, and both hold.
    #
    # ``adjoint_rtol`` is relaxed because each projection is a long float32
    # reduction with heavy cancellation: the 1M scheme's top-to-bottom flux
    # ``lax.scan`` and the Hines ``lax.scan`` over the wave spectrum. Each
    # relaxation is sized to the spread actually measured over seeds 0-5
    # rather than to what passes — at most 1.2e-5 for Hines — so the
    # tolerance keeps 80x of headroom and still detects a tenth-of-a-percent
    # asymmetry; the 1M scheme's stable column keeps 2e-3 and its convecting
    # column the default. In float64 the Hines jvp and vjp projections agree
    # to 1.9e-15, so the float32 spread is reduction order, not a jvp/vjp
    # asymmetry. The 1M scheme's surrogate derivatives are ``custom_jvp``
    # rules whose reverse mode is the transpose of their forward rule, so
    # they add no asymmetry either.
    #
    # TTE-TKE's identity is checked in float64 (``adjoint_in_float64``),
    # where it holds to 4e-11 over seeds 0-5 at both points (with the replay
    # built in float32 and promoted, or built in float64); 1e-8 keeps 250x of
    # headroom. In float32 the two projections differ by 4e-4 to 1.6e-2 at
    # the stable point (1.2e-5 to 3e-4 at the convecting one) over the same
    # seeds, and both modes move as far from their float64 values:
    # it is the cancellation of the dry static energy the solve diffuses,
    # not an asymmetry. ``s = pgeom1 + c_pd·T·(1 + vtmpc2·q)`` carries the
    # geopotential above the surface, and the temperature is recovered as
    # the difference of ``s`` before and after the solve less ``pgeom1``
    # (``vdiff.f90`` l.1444-1446), so every direction that moves ``pgeom1``
    # contributes a term of the size of ``s`` that must cancel to the size of
    # the tendency. Split by input leaf on the stable column at seed 0, the
    # float32 gap sits in ``qi`` (identically zero there, so its tangent is
    # the absolute unit step, which moves ``T_v`` of the lowest level, hence
    # all of ``pgeom1``, by hundreds of kelvin; 2 % of its own projection),
    # the temperature (13 %) and the geopotential (8 %); the gap of every
    # other leaf is below 2e-5 of the total. Giving every square root of TKE
    # in the closure the derivative of a smooth surrogate (``√(e + 1e-4)``,
    # bounded at the floor ``ztkemin``, where ``d√e/de`` is 5e4) does not
    # close it: the gap stays between 6e-4 and 1.2e-1 over the same seeds,
    # so it is not the floor. Its outputs that are structural zeros on the
    # ocean columns are ``_TTE_TKE_STRUCTURAL_ZEROS``.
    "tte_tke_vertical_diffusion": _Check(
        reference="adjoint", adjoint_rtol=1.0e-8,
        live_inputs=("[0]/u_wind",), skip_outputs=_TTE_TKE_STRUCTURAL_ZEROS,
        adjoint_in_float64=(
            "the dry-static-energy solve cancels terms of the size of s to "
            "the size of the tendency, which float32 resolves to 2e-2")),
    # The microphysics moves water and the latent heat that goes with it; it
    # returns the momentum tendencies as structural zeros, and publishes
    # ``wbf`` as a zero on purpose (the 1M scheme has no explicit
    # Wegener-Bergeron-Findeisen transfer, but the key stays so the AeroCom
    # diagnostic set is scheme-independent). There is
    # nothing for the liveness guard to find in any of the three.
    "echam_1m_microphysics": _Check(
        reference="adjoint", adjoint_rtol=2.0e-3, live_inputs=_ONE_MOMENT_ENVIRONMENT,
        skip_outputs=("u_wind", "v_wind", "wbf")),
    # On the stable column ECHAM's cover is exactly 0 at every level but the
    # enhanced inversion level, where it is exactly 1 (the 0.88 relative
    # humidity there over csatsc = 0.7 is supersaturated): the deck's
    # humidity sits below the critical value everywhere else. The 1M
    # therefore evaporates all the seeded condensate, in the clear cells by
    # the clear-cell rule and in the overcast one by the evaporation cap at
    # the available condensate. Neither depends on the running temperature
    # or humidity, and no precipitation process runs, so those input
    # gradients and the process diagnostics' gradients are exactly zero.
    # The cell checks the tendencies, which depend on the condensate, and
    # asserts no live environment inputs; the convecting column keeps both.
    ("echam_1m_microphysics", "stable"): _Check(
        reference="adjoint", adjoint_rtol=2.0e-3, outputs="tendency",
        skip_outputs=("u_wind", "v_wind")),
    # The convecting column keeps the default adjoint tolerance. It makes no
    # surface snow (the snow from aloft melts in the warm column), so
    # ``clouds.precip_snow`` is structurally zero there and the per-output
    # liveness guard would reject it; the ``clouds`` outputs are checked on
    # the stable column above, and the tendencies here.
    ("echam_1m_microphysics", "convecting"): _Check(
        reference="adjoint", live_inputs=_ONE_MOMENT_ENVIRONMENT,
        skip_outputs=("u_wind", "v_wind", "wbf", "clouds")),
    # Hines returns a structurally zero moisture tendency — it moves momentum
    # and returns the dissipated energy as heat, nothing else — so there is
    # nothing for the liveness guard to find in that field.
    "hines_gwd": _Check(
        reference="adjoint", adjoint_rtol=1.0e-3, outputs="tendency",
        skip_outputs=("specific_humidity",),
        live_inputs=("[0]/u_wind", "[0]/temperature")),

    # On the stable column ECHAM's convection is off, and so is Tiedtke:
    # ``cubase`` finds a cloud base at the top of the capped boundary layer,
    # but vertical diffusion carries more moisture out of the sub-cloud layers
    # than the surface evaporates into them, so ``cumastr``'s ``zlo1`` gate
    # (``zdqpbl > 0``, mo_cumastr.f90:565) rejects the column, by about
    # 6e-6 kg/m²/s (30 times the 2e-7 width its surrogate takes when
    # selected). The column subsides; nothing resupplies it.
    ("tiedtke_convection", "stable"): _Check(
        off="the sub-cloud layer loses moisture (zdqpbl < 0): ECHAM's zlo1 "
            "gate makes the column non-convective"),

    # The convecting column is a deep plume under boundary-layer convergence
    # (``_OperatingPoint.convergence``). Its forward value is ECHAM's
    # decisions, whose derivatives are those of the logistic surrogates of
    # ``switches.py`` (docs/source/design/surrogate_gradients.md), so a
    # central difference of the value disagrees with AD wherever a switch is
    # near and the surrogate is active, by design. The convective heating
    # peaks at 3.0 K/h, a healthy-plume magnitude well short of anything
    # pathological. The adjoint identity and live environment inputs are
    # what is checked. The
    # plume stays warm enough to detrain no ice here, so the qi tendency is a
    # structural zero.
    ("tiedtke_convection", "convecting"): _Check(
        reference="adjoint", adjoint_rtol=3.0e-3, outputs="tendency",
        skip_outputs=("tracers/qi",), live_inputs=_ENVIRONMENT),
}


def _check_for(term_name: str, point: str) -> _Check:
    """Return the cell's configuration, most specific key first."""
    return _CHECKS.get((term_name, point), _CHECKS.get(term_name, _Check()))


def _steady_sun(day_fraction=0.22, time_of_day=0.5) -> SolarGeometry:
    """Return a fixed sun, so the column has a well-defined zenith angle."""
    two_pi = 2.0 * np.pi
    return SolarGeometry(
        tyear=jnp.float32(day_fraction),
        orbital_phase=jnp.float32(two_pi * day_fraction),
        synodic_phase=jnp.float32(two_pi * time_of_day),
    )


def _column_state(vertical, tracer_names, point: _OperatingPoint,
                  horizontal: tuple[int, ...] = (1,),
                  background: dict | None = None):
    """Build the ``(nlev, *horizontal)`` sounding of ``point``.

    Dry-adiabatic below ``mixed_layer_top_m`` and at 6.5 K/km above it, capped
    at a 200 K stratosphere, with the mixed layer's humidity uniform where
    ``point.well_mixed_humidity`` says so. The mixed layer is physics, not
    cosmetics: a column that runs at the free-tropospheric lapse rate all the
    way to the surface loses ~3.3 K/km of parcel buoyancy and cannot trigger
    Tiedtke at any physical ``zlift``, which is why the RCE helpers build the
    same shape.

    The vertical axis is whatever ``vertical`` gives — ECHAM's hybrid
    coefficients are top-first, as are SPEEDY's sigma levels — and nothing
    here assumes which end is which: every profile is written as a function
    of ``height``. ``horizontal`` is the host layout: ``(1,)`` for the ECHAM
    column-vectorised terms, ``(1, 1)`` for SPEEDY's ``(kx, ix, il)`` grid.
    ``background`` gives other tracers a mixing ratio instead of 0: the
    value is the one at the surface, decaying with a 2 km scale height, the
    shape of a boundary-layer aerosol (a uniform profile would leave every
    transport process with no gradient to act on).
    """
    ps = c.p0
    if hasattr(vertical, "a_boundaries"):
        a_half = jnp.asarray(vertical.a_boundaries)
        b_half = jnp.asarray(vertical.b_boundaries)
        p_half = a_half + b_half * ps
        p_full = 0.5 * (p_half[:-1] + p_half[1:])
    else:
        p_full = jnp.asarray(vertical.centers) * ps
    nlev = p_full.shape[0]

    height = -7.6e3 * jnp.log(p_full / ps)
    dry_lapse = c.grav / c.cpd
    temperature = jnp.maximum(
        jnp.where(
            height <= point.mixed_layer_top_m,
            point.sst - dry_lapse * height,
            point.sst - dry_lapse * point.mixed_layer_top_m
            - 6.5e-3 * (height - point.mixed_layer_top_m)),
        200.0)
    # A capping inversion at the mixed-layer top, which is the structure
    # ECHAM's stratocumulus enhancement searches for (a level warmer than the
    # one below it inside its inversion-height window).
    temperature = temperature + point.inversion_k * jnp.exp(
        -((height - point.mixed_layer_top_m) / 200.0) ** 2)
    qsat = jax.vmap(saturation_mixing_ratio)(p_full, temperature)
    relative_humidity = (
        point.rh_free_troposphere
        + (point.rh_boundary_layer - point.rh_free_troposphere)
        * jnp.exp(-(height / point.moist_depth_m) ** 2))
    humidity = relative_humidity * qsat
    if point.well_mixed_humidity:
        # Every mixed-layer level takes the humidity of the highest one.
        mixed = height <= point.mixed_layer_top_m
        top = jnp.argmax(jnp.where(mixed, height, -jnp.inf))
        humidity = jnp.where(mixed, humidity[top], humidity)

    # A condensate deck, so ``qc``/``qi`` are inputs with a magnitude rather
    # than leaves pinned at zero. A zero leaf has no RMS for the step to be
    # relative to, so ``check_gradients`` falls back to an absolute step — and
    # 1e-3 kg/kg of cloud water is ten times any real value, which drives the
    # microphysics and the cloud optics somewhere the model never goes.
    # Liquid fills the warm part of the column and ice the cold part, split at
    # the freezing level, which is also what makes both phases' pathways live.
    warm = temperature > c.tmelt
    shape = jnp.exp(-((height - 3.0e3) / 4.0e3) ** 2)
    liquid = jnp.where(warm, point.cloud_liquid * shape, 0.0)
    ice = jnp.where(warm, 0.0, point.cloud_ice * shape)

    # A sheared jet rather than a uniform wind. Hines launches its spectrum at
    # the bottom and deposits momentum where the Doppler shift breaks it, so a
    # column with no shear never breaks a wave and returns a drag that does not
    # depend on the wind at all — which reads as a lost gradient and is only
    # an inactive scheme. This profile peaks near 11 km, the height an
    # upper-tropospheric jet does.
    jet = 0.3 + 3.0 * jnp.exp(-((height - 11.0e3) / 7.0e3) ** 2)

    column = lambda x: jnp.asarray(x).reshape((nlev,) + horizontal)
    seeded = {"qc": column(liquid), "qi": column(ice)}
    return PhysicsState(
        u_wind=column(point.wind * jet),
        v_wind=column(0.5 * point.wind * jet),
        temperature=column(temperature),
        specific_humidity=column(humidity),
        geopotential=column(c.grav * height),
        normalized_surface_pressure=jnp.full(horizontal, ps / c.p0),
        tracers={name: seeded.get(name, column(
                     (background or {}).get(name, 0.0)
                     * jnp.exp(-height / 2.0e3)))
                 for name in tracer_names},
    )


@dataclasses.dataclass(frozen=True)
class _Replay:
    """One column, plus each term's input diagnostics at its turn to run."""

    physics: object
    state: PhysicsState
    forcing: ForcingData
    terrain: TerrainData
    snapshots: dict
    #: The cold-start carry the pass began from, and every diagnostic at its
    #: end — the carry the model's next step would begin from.
    carry: dict = dataclasses.field(default_factory=dict)
    final: dict = dataclasses.field(default_factory=dict)


_REPLAY_CACHE: dict[tuple[str, str], _Replay] = {}

# The compositions a replay can run. ``echam`` is the package this module is
# about; ``idealized`` puts the grey radiation in the radiation slot for the
# grey term's own checks; ``echam_jam_2m`` is the aerosol-cloud package (JAM
# modal aerosol feeding the Lohmann 2M scheme), whose terms the ECHAM default
# never builds and whose parameters the parameter-gradient checks below would
# otherwise never see.
#
# The RRTMGP term is built with the library's own placement of the gas optics
# (one g-point at a time, unrolled) rather than jcm's production default
# (``all_gpts``, 64 per chunk, scanned). The two programs give the same
# fluxes (``rrtmgp_test.py::TestRadiationLibraryOptions``), but reverse mode
# through the hoisted all-g-point gas optics on the CPU backend is far
# heavier: the ``rrtmgp_radiation`` finiteness check of one column peaks at
# 47.5 GiB of resident memory with the production default (51.4 GiB with
# ``all_gpts`` unrolled in chunks of 4) against 10.4 GiB with the placement
# below, which is what killed the 16 GB CI runner (exit 143) the first time
# the default changed. The cost is XLA's CPU codegen of a few giant backward
# kernels (the ~1000 weighted table reads of the hoisted gas optics fused
# into one sum each), so it does not shrink with the grid: differentiating
# the 8-level two-column fixture of ``rrtmgp_test.py`` through the production
# placement takes 10.8 GiB and 167 s in a fresh process. On the GPU the
# ordering is the other way round (the default needs 0.8x of per-g-point's
# backward scratch; ``docs/source/design/rrtmgp_gpu_performance.md``), so
# this pin is about the CPU test runner, not the placement. The derivative
# of the all-g-point program is checked in the library
# (``rrtmgp/rte/all_sky_test.py``, ``test_gradients_are_finite_and_match``),
# on its own fixtures.
_LIGHT_RADIATION = dict(
    radiation_gas_optics_mode="per_gpt", radiation_gpt_chunk=1,
    radiation_use_scan=False)
_FACTORIES = {
    "echam": lambda: echam_physics(checkpoint_terms=False,
                                   **_LIGHT_RADIATION),
    "idealized": lambda: idealized_echam_physics(checkpoint_terms=False),
    "echam_jam_2m": lambda: echam_physics(
        aerosol_module="jam", cloud_scheme="2m", checkpoint_terms=False,
        **_LIGHT_RADIATION),
}


def _jam_background(tracer_names) -> dict:
    """Give the aerosol-cloud package's tracers a clean marine aerosol.

    An aerosol-free column leaves every JAM process that acts on the
    population — activation, ice nucleation, in-cloud chemistry, cloud-borne
    exchange, transport — with nothing to act on, so its parameters would
    move nothing and a derivative check on them would be of zeros. The
    numbers (a few hundred Aitken and ~100 accumulation-mode particles per mg
    of air, sub-ppb sulfur gases, coarse sea salt) are marine; the 1 ppb of
    every species in the accumulation mode is closer to a lightly polluted
    boundary layer. Only the orders of magnitude matter here.
    """
    number = {"n_ait": 3.0e8, "n_acc": 1.0e8, "n_cor": 1.0e6, "n_pcm": 1.0e7}
    gases = {"g_so2": 1.0e-10, "g_h2so4": 1.0e-13, "g_dms": 1.0e-10,
             "g_soag": 1.0e-11}
    mass_by_mode = {"ait": 1.0e-10, "acc": 1.0e-9, "cor": 1.0e-9,
                    "pcm": 1.0e-10}
    out = {}
    for name in tracer_names:
        if name in number:
            out[name] = number[name]
        elif name in gases:
            out[name] = gases[name]
        elif name.startswith("m_"):
            mode = name.rsplit("_", 1)[-1]
            out[name] = (1.0e-8 if name == "m_ss_cor"
                         else mass_by_mode.get(mode, 0.0))
    return out


def _ocean_forcing(point: _OperatingPoint) -> ForcingData:
    """Ocean-like surface boundary values rather than the factory's zeros.

    A zero albedo or a zero soil wetness is a leaf pinned at the edge of its
    range, which would have to be frozen like the tile fractions above
    instead of carrying a real derivative.
    """
    return ForcingData.zeros((1, 1)).copy(
        sea_surface_temperature=jnp.full((1, 1), point.sst + 1.0),
        stl_am=jnp.full((1, 1), point.sst),
        alb0=jnp.full((1, 1), 0.07),
        soilw_am=jnp.full((1, 1), 0.3),
        solar=_steady_sun(),
    )


def _run_and_snapshot(physics, coords, state, forcing, terrain,
                      carry: dict | None = None) -> tuple[dict, dict, dict]:
    """Run ``physics``' terms in order, recording what each one is handed.

    The same ``_dt_seconds`` / ``_band_config`` injection and running
    ``_tendency_run`` accumulator as ``ComposablePhysics`` (both hosts publish
    it), whatever the state's layout. ``carry`` replaces the cold start
    ``initial_carry_state`` returns. Returns ``(snapshots, carry, final)``:
    each term's input diagnostics by name, the carry the pass began from, and
    the diagnostics at its end.
    """
    shape = state.temperature.shape
    carry = dict(physics.initial_carry_state(coords)
                 if carry is None else carry)
    diagnostics = dict(carry)
    diagnostics["_dt_seconds"] = physics.dt_seconds
    diagnostics["_band_config"] = physics.band_config
    running = {
        "u_wind": jnp.zeros(shape), "v_wind": jnp.zeros(shape),
        "temperature": jnp.zeros(shape),
        "specific_humidity": jnp.zeros(shape),
        "tracers": {name: jnp.zeros(shape) for name in state.tracers},
    }
    snapshots = {}
    for term in physics.terms:
        diagnostics["_tendency_run"] = running
        snapshots[term.name] = dict(diagnostics)
        tendency, diagnostics = term(state, diagnostics, forcing, terrain)
        running = {
            "u_wind": running["u_wind"] + tendency.u_wind,
            "v_wind": running["v_wind"] + tendency.v_wind,
            "temperature": running["temperature"] + tendency.temperature,
            "specific_humidity": (running["specific_humidity"]
                                  + tendency.specific_humidity),
            "tracers": {
                name: running["tracers"][name] + tendency.tracers.get(name, 0.0)
                for name in running["tracers"]},
        }
    return snapshots, carry, diagnostics


def _replay(point_name: str, idealized: bool = False,
            composition: str = "echam") -> _Replay:
    """Run the package once, snapshotting the diagnostics each term is given.

    Reproduces ``ComposablePhysics._compute_tendencies_columns`` on a one-column
    grid (see ``_run_and_snapshot``), so each term sees the diagnostics it
    would see on the model's first step. There is no dycore, so
    ``_dycore_fields`` is absent and Tiedtke's ``cubasmc`` mid-level trigger
    reads its documented zero-omega fallback (no resolved ascent, trigger
    dormant). The carry is the cold start ``initial_carry_state`` returns (TKE
    and θ_v variance zero, which the TTE-TKE closure starts as ECHAM's
    ``lstart`` does; no cloud-borne aerosol, no previous step's convection),
    an operating point the model really starts from. At a point
    with a ``convergence`` the carry also states the previous step's dynamics
    moisture tendency (``_convergent_carry``).

    ``composition`` names a ``_FACTORIES`` entry; ``idealized=True`` is the
    ``"idealized"`` one, the grey radiation in the radiation slot, for the
    grey term's own check.
    """
    if idealized:
        composition = "idealized"
    key = (point_name, composition)
    if key in _REPLAY_CACHE:
        return _REPLAY_CACHE[key]

    point = _POINTS[point_name]
    vertical = get_echam_levels(_NLEV)
    coords = ColumnCoordinates.at_location(vertical, point.latitude_deg, 0.0)
    physics = _FACTORIES[composition]()
    physics.cache_coords(coords)

    tracer_names = [spec.name for spec in physics.required_tracers()]
    state = _column_state(vertical, tracer_names, point,
                          background=_jam_background(tracer_names))
    terrain = TerrainData.single_column(orog=point.orography_m)
    forcing = _ocean_forcing(point)
    if composition == "echam_jam_2m":
        # ~2.5 nmol/L of seawater DMS [kg/m³]; JAM's DMS emissions emit
        # nothing from the zero concentration ``ForcingData`` defaults to.
        forcing = forcing.copy(dms_seawater=jnp.full((1, 1), 1.5e-7))
    snapshots, carry, final = _run_and_snapshot(
        physics, coords, state, forcing, terrain,
        carry=_convergent_carry(physics, coords, vertical, state, point))

    _REPLAY_CACHE[key] = _Replay(
        physics=physics, state=state, forcing=forcing, terrain=terrain,
        snapshots=snapshots, carry=carry, final=final)
    return _REPLAY_CACHE[key]


# The reservoir families of the fade sweep, each a pattern fully matched
# against a float leaf's own name (the field of a diagnostics struct, the key
# of a dict, the name of a tracer), in every state, carry, diagnostic and
# terrain structure a term is handed. Leaves that no family names (temperature,
# humidity, pressure, and intensive properties such as effective radius or
# single-scattering albedo) are never faded.
_FADE_FAMILIES = {
    "mode_mass": r"m_\w+",
    "mode_number": r"n_\w+",
    "gases": r"g_\w+",
    # Grid-mean and in-cloud condensate, liquid and ice together; the
    # sub-families below are the same leaves split by phase.
    "condensate": (
        r"q[cirs]|q[ci]_conv|conv_detrainment_q[ci]"
        r"|incloud_(liquid|ice|rain_formation|snow_formation|riming)"),
    "cloud_number": r"q(nc|ni)(_prev)?|droplet_number",
    # Precipitation, convective mass flux and the rates of the processes that
    # make them.
    "fluxes": (
        r"(rain|snow|precip)_flux|precip_(rain|snow|conv|conv_snow|formation"
        r"|formation_rate|evaporation_rate|floor_source)|precipitation"
        r"|condensate_evaporation_rate|rain_formation_warm|rain_from_melt"
        r"|mass_flux_(up|down)"),
    "cover": (
        r"cloud_fraction(_prev)?|process_cloud_fraction"
        r"|total_cloud_cover(_tau)?|(deep|shallow|midlevel)_frequency"
        r"|precip_evap_fraction|precip_efficiency"),
    # The wind, the speeds and friction velocity derived from it, and the
    # surface stresses.
    "wind": (
        r"[uv]_wind|wind_(10m(_[uv])?(_tile|_current_relative)?"
        r"|speed(_tile|_relative_to_current)?|[uv](_tile)?)"
        r"|surface_friction_velocity(_tile)?"
        r"|(surface_|bulk_)?(stress|momentum_flux)_[uv]"),
    "tke": r"tke|thv_variance",
    "orography": r"oro(std|sig|gam|the|pic|val)",
    "optical_depth": r"aod_\w+|natural_od550_\w+",
    # The same leaves as ``condensate``, by phase.
    "condensate_liquid": r"qc|qc_conv|conv_detrainment_qc|incloud_liquid",
    "condensate_ice": r"qi|qi_conv|conv_detrainment_qi|incloud_ice",
}
# Families that are a part of another, and so are not repeated in ``all``.
_FADE_SUBFAMILIES = ("condensate_liquid", "condensate_ice")
_FADE_FAMILIES["all"] = "|".join(
    f"(?:{pattern})" for name, pattern in _FADE_FAMILIES.items()
    if name not in _FADE_SUBFAMILIES)
_FADE_MATCHERS = {name: re.compile(pattern)
                  for name, pattern in _FADE_FAMILIES.items()}

# Multipliers: three decades spread over the range a reservoir can sit at
# above underflow (1e-8, 1e-20, 1e-32) and exactly 0. A faded leaf of a
# near-empty mixed state fails over a band of several decades, not at a single
# magnitude (the cover and mode-mass bands of a failing scheme span 7 to 35
# decades), so this spacing reaches them; the spacing is also what keeps the
# sweep within its run-time budget in a serial CI shard.
_FADE_FACTORS = (1e-8, 1e-20, 1e-32, 0.0)

# The base point the sweep runs at. ``convecting`` has rain, cloud, convection
# and orography descriptors live, so it reaches the most families, and every
# scheme found failing under the sweep fails at both bases; a sweep at the
# second base would double the run time (every variant is a jvp and a vjp
# through a term) for the same mixed states. The regular finiteness checks run
# at both.
_FADE_POINT = "convecting"

# Host plumbing that carries no reservoir and is not part of the state.
_FADE_SKIP_KEYS = ("_dt_seconds", "_band_config", "_tendency_run")


def _map_named(node, fn, name: str = ""):
    """``node`` with ``fn(name, leaf)`` applied to every float array leaf.

    Walks tuples, dicts and dataclasses, naming a leaf by its own field or
    key. Everything else is returned as it is.
    """
    if isinstance(node, (tuple, list)):
        return type(node)(_map_named(x, fn, name) for x in node)
    if isinstance(node, dict):
        return {k: node[k] if k in _FADE_SKIP_KEYS
                else _map_named(node[k], fn, str(k)) for k in node}
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        return dataclasses.replace(node, **{
            f.name: _map_named(getattr(node, f.name), fn, f.name)
            for f in dataclasses.fields(node)})
    if (isinstance(node, (jax.Array, np.ndarray)) and name
            and jnp.issubdtype(node.dtype, jnp.floating)):
        return fn(name, node)
    return node


def _fade(tree, family: str, factor: float):
    """``tree`` with every leaf of ``family`` multiplied by ``factor``.

    A Python scalar factor keeps each leaf's dtype and weak-type, so a faded
    argument has the aval of the base one and reuses its compiled program.
    """
    matcher = _FADE_MATCHERS[family]
    return _map_named(
        tree, lambda name, leaf: (leaf * factor if matcher.fullmatch(name)
                                  else leaf))


def _live_families(tree) -> list[str]:
    """Return the families with at least one non-zero leaf in ``tree``."""
    live = set()

    def note(name, leaf):
        if np.any(np.asarray(leaf) != 0.0):
            live.update(fam for fam, m in _FADE_MATCHERS.items()
                        if m.fullmatch(name))
        return leaf

    _map_named(tree, note)
    return [fam for fam in _FADE_FAMILIES if fam in live]


def _convergent_carry(physics, coords, vertical, state, point):
    """Return the cold-start carry, under ``point.convergence`` if it has one.

    The previous step's physics removed the convergence from the lowest eight
    levels, and the dynamics resupplied it: Tiedtke's lagged
    ``qte_dynamics = (q_now − q_prev)/dt − q_tendency_prev`` is then the
    convergence per unit air mass there. ``None`` (no convergence) is the
    plain cold start.
    """
    if not point.convergence:
        return None
    p_half = (jnp.asarray(vertical.a_boundaries)
              + jnp.asarray(vertical.b_boundaries)
              * c.p0 * state.normalized_surface_pressure[0])
    mass = jnp.diff(p_half) / c.grav
    lowest = jnp.arange(_NLEV) >= _NLEV - 8
    q_tendency = jnp.where(
        lowest, -point.convergence / jnp.sum(jnp.where(lowest, mass, 0.0)),
        0.0)
    carry = dict(physics.initial_carry_state(coords))
    carry["_prev_step"] = {
        "specific_humidity": state.specific_humidity,
        "q_tendency": jnp.broadcast_to(
            jnp.reshape(q_tendency, (-1,) + (1,) * (state.specific_humidity.ndim - 1)),
            state.specific_humidity.shape),
    }
    return carry


# Lott-Miller scales its whole drag by the land fraction (the ``*
# land_fraction`` in ``lott_miller.py::sso_drag``), and both soundings sit over
# ocean, which the surface tiles and the fixed ``fmask`` input are chosen for.
# Handed the replay's terrain, the SSO term returns exact zeros at the
# convecting hill as well as the flat stable column, so every check of it —
# finiteness, reference, parameters — would be a check of zero. That one term
# is therefore handed the column as land; no term upstream of it reads the
# difference, and the land fraction stays a fixed input (``_FIXED_INPUTS``).
_LAND_TERMS = ("lott_miller_sso",)


def _term_terrain(replay: _Replay, term_name: str) -> TerrainData:
    """Return the replay's terrain, as land for a term that acts over land only."""
    if term_name not in _LAND_TERMS:
        return replay.terrain
    return dataclasses.replace(
        replay.terrain, fmask=jnp.ones_like(replay.terrain.fmask))


# The replay's forcing carries no natural aerosol climatology, as an
# idealised run's does not, and ``Macv2NaturalAerosol`` then passes the slot
# through: every check of it would be a check of an identity. That one term
# is therefore handed a climatology (the synthetic one-column bundle of its
# own unit tests, on the real band limits and layer bounds). The replay
# itself stays without one, so the slot every later term is snapshotted with
# is the plumes' alone and the evidence recorded for those cells holds.
_NATURAL_AEROSOL_TERMS = ("macv2_natural_aerosol",)


def _term_forcing(replay: _Replay, term_name: str) -> ForcingData:
    """Return the replay's forcing, with a climatology for the term that reads one."""
    if term_name not in _NATURAL_AEROSOL_TERMS:
        return replay.forcing
    # Forcing fields are grid-shaped ``(..., nlon, nlat)``; one column is (1, 1).
    return replay.forcing.copy(natural_aerosol=_climatology(horiz=(1, 1)))


def _drop_outputs(out: dict, skip_outputs: tuple[str, ...]) -> dict:
    """``out`` without the ``skip_outputs`` entries.

    An entry that is a key of ``out`` drops that output (``"u_wind"``,
    ``"tracers/qc"``). A ``"key/field"`` entry that is not drops one field of
    the dataclass-valued output at ``key``, whose remaining fields are then
    checked as a dict: ``"clouds/conv_detrainment_qc"`` is a structural zero of
    the cover term, which clears it for the convection downstream, while the
    rest of the ``clouds`` it returns is live. A field the struct does not have
    is an error, so a renamed field cannot silently stop being skipped.
    """
    kept = {k: v for k, v in out.items() if k not in skip_outputs}
    for entry in skip_outputs:
        key, sep, field = entry.partition("/")
        if entry in out or not sep or key not in kept:
            continue
        node = kept[key]
        if dataclasses.is_dataclass(node):
            node = {f.name: getattr(node, f.name)
                    for f in dataclasses.fields(node)}
        if not isinstance(node, dict) or field not in node:
            raise KeyError(f"skip_outputs entry {entry!r}: output {key!r} "
                           f"has no field {field!r}")
        kept[key] = {k: v for k, v in node.items() if k != field}
    return kept


# The static switch that weights each of these terms' own dependence on the
# trajectory state in the derivative (0 by default: the scheme is
# differentiated at the frozen state), and its name on the term's parameters.
_STATE_DERIVATIVE_SWITCH = {
    "tte_tke_vertical_diffusion": "closure_state_derivative_scale",
    "sundqvist_cloud_fraction": "state_derivative_scale",
}


def _with_exact_state_derivative(term):
    """Return a copy of ``term`` whose derivative keeps its own state dependence.

    Only the two terms of ``_STATE_DERIVATIVE_SWITCH`` change; the copy leaves
    the replay's shared term (and every other test's view of it) alone.
    """
    switch = _STATE_DERIVATIVE_SWITCH.get(term.name)
    if switch is None:
        return term
    term = nnx.clone(term)
    term.params.set_value(term.params.get_value().replace(**{switch: 1.0}))
    return term


def _term_function(replay: _Replay, term_name: str,
                   outputs: str = "all", skip_outputs: tuple[str, ...] = (),
                   jitted: bool = False, exact_derivative: bool = False):
    """``(state, diagnostics, forcing, terrain) -> (tendency, provided)``.

    ``exact_derivative`` takes the terms of ``_STATE_DERIVATIVE_SWITCH`` with
    their exact derivative, for the checks against a difference quotient or
    an adjoint of the whole term.

    ``diagnostics`` here is only the part that is an independent input: the
    plumbing keys and the state-derived column geometry are closed over (see
    the module docstring). ``jitted`` compiles every term, not only RRTMGP,
    through ``_shared_jit``: the fade sweep calls the term hundreds of times
    and each eager call dispatches every operation of it.
    """
    term = next(t for t in replay.physics.terms if t.name == term_name)
    if exact_derivative:
        term = _with_exact_state_derivative(term)
    snapshot = replay.snapshots[term_name]
    fixed = {k: v for k, v in snapshot.items()
             if k.startswith("_") or k in _FIXED_GEOMETRY}
    free = {k: v for k, v in snapshot.items()
            if not k.startswith("_") and k not in _FIXED_GEOMETRY}
    provides = tuple(term.provides)

    def call(state, free_diagnostics, forcing, terrain, fixed=fixed):
        tendency, updated = term(
            state, {**fixed, **free_diagnostics}, forcing, terrain)
        out = {
            "u_wind": tendency.u_wind,
            "v_wind": tendency.v_wind,
            "temperature": tendency.temperature,
            "specific_humidity": tendency.specific_humidity,
            **{f"tracers/{name}": value
               for name, value in tendency.tracers.items()},
        }
        if outputs == "all":
            out.update({k: updated[k] for k in provides if k in updated})
        return _drop_outputs(out, skip_outputs)

    if jitted or term_name == "rrtmgp_radiation":
        # Compiled once rather than dispatched op by op: RRTMGP is thousands
        # of primitives, and eagerly each one gets its own CPU executable,
        # which takes the process past the kernel's memory-map limit
        # (vm.max_map_count) partway through the step ladder and aborts it.
        # The program is cached per term and takes the array leaves of the
        # closed-over inputs as arguments, so every operating point of a
        # composition (they share shapes) reuses one compilation: tracing
        # the vjp and jvp of this term is the largest single cost of the
        # module.
        call = _shared_jit(term, call, fixed, (outputs, skip_outputs))
    return call, (replay.state, free, _term_forcing(replay, term_name),
                  _term_terrain(replay, term_name))


_SHARED_JIT: dict[int, object] = {}


def _shared_jit(term, call, fixed, variant):
    """Return ``call`` as one cached jitted program with ``fixed`` as arguments.

    The array leaves of ``fixed`` are traced arguments; its other leaves
    (the step length, the band configuration) are the same at every
    operating point and stay closed over, as does ``term``. The cache is keyed
    by the term object, which a replay's physics holds for every point, and
    by which outputs ``call`` returns (``variant``).
    """
    leaves, treedef = jax.tree.flatten(fixed)
    is_array = [isinstance(x, (jax.Array, np.ndarray)) for x in leaves]
    static = [None if a else x for a, x in zip(is_array, leaves)]

    def rebuild(dynamic):
        it = iter(dynamic)
        return jax.tree.unflatten(
            treedef, [next(it) if a else x for a, x in zip(is_array, static)])

    key = (id(term), variant, treedef, tuple(is_array))
    if key not in _SHARED_JIT:
        _SHARED_JIT[key] = jax.jit(
            lambda state, free, forcing, terrain, dynamic: call(
                state, free, forcing, terrain, rebuild(dynamic)))
    shared = _SHARED_JIT[key]
    dynamic = [x for a, x in zip(is_array, leaves) if a]
    return lambda state, free, forcing, terrain: shared(
        state, free, forcing, terrain, dynamic)


def _assert_derivatives_are_finite(f, args, label):
    """One jvp and one vjp through ``f``, both finite everywhere.

    The direction and the cotangent are the same per-leaf-scaled ones
    ``check_gradients`` uses, so a leaf whose magnitude would otherwise leave
    it unperturbed still moves.
    """
    primal, vjp_fun = jax.vjp(f, *args)
    _, forward = jax.jvp(f, args, _tangent(args, 0))
    reverse = vjp_fun(_cotangent(primal, 1))
    # An integer leaf carries JAX's empty ``float0`` derivative in both modes,
    # which ``np.isfinite`` cannot even be asked about; there is nothing to
    # check on one.
    is_float = lambda x: jnp.issubdtype(jnp.result_type(x), jnp.floating)
    for mode, tree in (("forward", forward), ("reverse", reverse)):
        for leaf in jax.tree.leaves(tree):
            if is_float(leaf):
                assert np.all(np.isfinite(np.asarray(leaf))), (
                    f"{label}: a {mode}-mode derivative is not finite")


def _unit_direction(tree):
    """All-ones tangent (or cotangent) for ``tree``, ``float0`` on integer leaves."""
    return jax.tree.map(
        lambda x: (jnp.ones_like(x)
                   if jnp.issubdtype(jnp.result_type(x), jnp.floating)
                   else np.zeros(jnp.shape(x), jax.dtypes.float0)), tree)


def _assert_unit_derivatives_are_finite(f, args, label):
    """One jvp and one vjp along all-ones directions, both finite everywhere.

    The all-ones direction touches every input, so the Jacobian's partial
    derivatives are what is probed whatever the leaf's magnitude (a direction
    scaled to a faded leaf's RMS would shrink with it). A failure names the
    first non-finite leaf.
    """
    primal, vjp_fun = jax.vjp(f, *args)
    _, forward = jax.jvp(f, args, _unit_direction(args))
    reverse = vjp_fun(_unit_direction(primal))
    for mode, tree in (("forward", forward), ("reverse", reverse)):
        names = _leaf_names(tree)
        for name, leaf in zip(names, jax.tree.leaves(tree)):
            if jnp.issubdtype(jnp.result_type(leaf), jnp.floating):
                assert np.all(np.isfinite(np.asarray(leaf))), (
                    f"{label}: the {mode}-mode derivative leaf {name!r} is "
                    f"not finite")


# One RRTMGP derivative run takes ~8 s on the CPU backend (milliseconds to
# seconds for every other term), which makes it most of the sweep's run time.
# The radiation terms are therefore swept with two factors and with the
# families that set what a radiation scheme integrates (condensate, cover,
# aerosol optical depth, and all of them together); the others (fluxes, wind,
# TKE, orography, number, gases) reach it only as unused inputs.
_RADIATION_FADE_FACTORS = (1e-20, 0.0)
_RADIATION_FADE_FAMILIES = ("condensate", "cover", "optical_depth", "all")
_RADIATION_TERMS = ("rrtmgp_radiation", "grey_two_stream_radiation")


def _fade_factors(term_name: str) -> tuple[float, ...]:
    return (_RADIATION_FADE_FACTORS if term_name in _RADIATION_TERMS
            else _FADE_FACTORS)


def _fade_families(term_name: str) -> tuple[str, ...]:
    return (_RADIATION_FADE_FAMILIES if term_name in _RADIATION_TERMS
            else tuple(_FADE_FAMILIES))


def _assert_derivatives_survive_fading(f, args, label, subtests, term_name):
    """Every family of ``_FADE_FAMILIES`` at every factor, one subtest each."""
    factors = _fade_factors(term_name)
    families = _fade_families(term_name)
    for family in _live_families(args):
        if family not in families:
            continue
        for factor in factors:
            with subtests.test(family=family, factor=factor):
                _assert_unit_derivatives_are_finite(
                    f, _fade(args, family, factor),
                    f"{label} with {family} x {factor:g}")


def _cases(attribute):
    """One case per (term, operating point), xfailed where ``attribute`` says.

    A cell that names a defect gets a STRICT xfail, so the day the scheme it
    names is fixed the case turns from xfail into an unexpected pass and says
    so, instead of quietly staying disabled. The two tests take their xfails
    from different fields, because a term can lose its reference while its
    derivatives stay perfectly finite.

    ``raises=AssertionError`` narrows it to the failure the reason describes.
    ``check_gradients`` raises ``ValueError`` for a ``live_inputs`` or
    ``fixed_inputs`` name that matches no leaf, and several of these cells
    carry both a name list and an xfail; without the constraint, renaming a
    state field would convert that loud error into a green xfail and the
    strictness that is meant to fire on a fix never would.
    """
    cases = []
    for term_name in _TERM_NAMES:
        for point_name in sorted(_POINTS):
            reason = getattr(_check_for(term_name, point_name), attribute)
            cases.append(pytest.param(
                term_name, point_name, id=f"{term_name}-{point_name}",
                marks=([pytest.mark.xfail(strict=True, reason=reason,
                                          raises=AssertionError)]
                       if reason else [])))
    return cases


def test_every_term_is_covered():
    """``_TERM_NAMES`` is the composition, so a new term cannot slip through."""
    physics = echam_physics(checkpoint_terms=False)
    assert tuple(term.name for term in physics.terms) == _TERM_NAMES


def test_drop_outputs_drops_keys_and_struct_fields():
    """``skip_outputs`` drops whole outputs and single fields of a struct output.

    A field the struct does not have is rejected.
    """
    from jcm.physics.clouds.cloud_data import CloudData
    clouds = CloudData.zeros((2,), 3)
    out = {"u_wind": jnp.zeros(3), "tracers/qc": jnp.zeros(3), "clouds": clouds}
    kept = _drop_outputs(out, ("u_wind", "tracers/qc",
                                "clouds/conv_detrainment_qc"))
    assert set(kept) == {"clouds"}
    names = {f.name for f in dataclasses.fields(clouds)}
    assert set(kept["clouds"]) == names - {"conv_detrainment_qc"}
    assert kept["clouds"]["cloud_fraction"] is clouds.cloud_fraction
    with pytest.raises(KeyError, match="no field 'not_a_field'"):
        _drop_outputs(out, ("clouds/not_a_field",))


@pytest.mark.parametrize("point_name", sorted(_POINTS))
def test_grey_radiation_term_derivatives_are_finite(point_name, subtests):
    """The idealized grey radiation term, checked as a scheme of its own.

    It is not part of the ECHAM composition, so it is replayed inside the
    idealized one (same column, same upstream terms) and given the same
    finiteness check as every ECHAM term.
    """
    f, args = _term_function(
        _replay(point_name, idealized=True), "grey_two_stream_radiation",
        jitted=True)
    label = f"grey_two_stream_radiation/{point_name}"
    _assert_derivatives_are_finite(f, args, label)
    if point_name == _FADE_POINT:
        _assert_derivatives_survive_fading(
            f, args, label, subtests, "grey_two_stream_radiation")


@pytest.mark.parametrize("point_name", sorted(_POINTS))
@pytest.mark.xfail(strict=True, reason=_CONDENSATE_CLIP_KINK,
                   raises=AssertionError)
def test_grey_radiation_term_against_a_reference(point_name):
    """The grey term's reference check (strict xfail: the condensate clip)."""
    check = _check_for("grey_two_stream_radiation", point_name)
    f, args = _term_function(
        _replay(point_name, idealized=True), "grey_two_stream_radiation",
        outputs=check.outputs, skip_outputs=check.skip_outputs)
    check_gradients(f, args, rtol=check.rtol, atol=1e-8,
                    reference=check.reference,
                    adjoint_rtol=check.adjoint_rtol,
                    live_inputs=check.live_inputs,
                    fixed_inputs=_FIXED_INPUTS)


@pytest.mark.parametrize("term_name,point_name", _cases("xfail_finiteness"))
def test_term_derivatives_are_finite(term_name, point_name, subtests):
    """No term turns a finite forward pass into a non-finite derivative.

    Also with each reservoir family faded in turn (``_FADE_FAMILIES``).
    """
    f, args = _term_function(_replay(point_name), term_name, jitted=True)
    label = f"{term_name}/{point_name}"
    _assert_derivatives_are_finite(f, args, label)
    if point_name == _FADE_POINT:
        _assert_derivatives_survive_fading(f, args, label, subtests, term_name)


# The terms of the aerosol-cloud composition that the ``echam`` composition
# does not have, swept at ``_FADE_POINT``. A term that is in both compositions
# is the same program and is swept there (it does not read the JAM tracers).
# ``lohmann_2m_microphysics`` is swept here, in the aerosol-cloud composition
# that feeds it droplet and ice number; a 2M composition of its own would be a
# further forward pass of the whole package for the same term.
_FADE_TERMS = {
    "echam_jam_2m": (
        "aerosol_carry_seeder", "jam_cloud_borne_store",
        "reset_emission_fluxes", "jam_seasalt_emissions",
        "jam_dms_emissions", "jam_dust_emissions",
        "tracer_vertical_diffusion", "convective_tracer_transport",
        "jam_prescribed_oxidants", "jam_sulfur_gas_chemistry",
        "jam_placeholder_microphysics", "jam_optics", "arg_activation",
        "jam_ice_nucleation", "jam_sedimentation", "jam_dry_deposition",
        "lohmann_2m_microphysics", "jam_cloud_borne_exchange",
        "jam_aqueous_sulfur", "jam_wet_deposition"),
}
# (composition, term, point) cells whose derivative is not finite under some
# fade, each with the site and the reason; strict, like
# ``_Check.xfail_finiteness``.
_FADE_XFAILS: dict[tuple[str, str, str], str] = {}


def _fade_cases():
    cases = []
    for composition, terms in _FADE_TERMS.items():
        for term_name in terms:
            reason = _FADE_XFAILS.get((composition, term_name, _FADE_POINT))
            cases.append(pytest.param(
                composition, term_name, _FADE_POINT,
                id=f"{composition}-{term_name}-{_FADE_POINT}",
                marks=([pytest.mark.xfail(
                    strict=True, reason=reason, raises=AssertionError)]
                    if reason else [])))
    return cases


@pytest.mark.parametrize("composition,term_name,point_name", _fade_cases())
def test_term_derivatives_are_finite_under_fading(
        composition, term_name, point_name, subtests):
    """The fade sweep of the aerosol-cloud and 2M compositions' terms."""
    f, args = _term_function(
        _replay(point_name, composition=composition), term_name, jitted=True)
    label = f"{composition}/{term_name}/{point_name}"
    _assert_derivatives_are_finite(f, args, label)
    _assert_derivatives_survive_fading(f, args, label, subtests, term_name)


def test_every_faded_term_is_covered():
    """``_FADE_TERMS`` is the aerosol-cloud composition's terms the ``echam`` one lacks."""
    echam = {t.name for t in _FACTORIES["echam"]().terms}
    names = tuple(t.name for t in _FACTORIES["echam_jam_2m"]().terms
                  if t.name not in echam)
    swept = set(_FADE_TERMS["echam_jam_2m"])
    assert swept == set(names), (names, swept)


def test_fade_scales_the_leaves_of_a_family_by_name():
    """A family's leaves are multiplied, by the leaf's own name, and no others.

    Integer leaves, and names in no family, are untouched; the sub-families
    are parts of ``condensate``, and ``all`` is every other family together.
    """
    ones = lambda: jnp.full((3,), 2.0, jnp.float32)
    tree = ({
        "tracers": {"qc": ones(), "qi": ones(), "qnc": ones(),
                    "m_so4_acc": ones(), "n_acc": ones(), "g_so2": ones()},
        "u_wind": ones(), "temperature": ones(),
        "clouds": {"rain_flux": ones(), "cloud_fraction": ones(),
                   "r_eff_liq": ones(), "aod_total": ones()},
        "vd": {"tke": ones(), "km": ones(), "wind_10m_reduction": ones(),
               "wind_10m_u": ones()},
        "ktype": jnp.ones((3,), jnp.int32), "orostd": ones(),
    },)

    def leaves(node, out):
        for key, value in node.items():
            if isinstance(value, dict):
                leaves(value, out)
            else:
                out[key] = value
        return out

    by_family = {
        "mode_mass": {"m_so4_acc"}, "mode_number": {"n_acc"},
        "gases": {"g_so2"}, "condensate": {"qc", "qi"},
        "condensate_liquid": {"qc"}, "condensate_ice": {"qi"},
        "cloud_number": {"qnc"}, "fluxes": {"rain_flux"},
        "cover": {"cloud_fraction"}, "wind": {"u_wind", "wind_10m_u"},
        "tke": {"tke"}, "orography": {"orostd"},
        "optical_depth": {"aod_total"},
    }
    by_family["all"] = set().union(*(
        v for k, v in by_family.items() if k not in _FADE_SUBFAMILIES))
    assert set(by_family) == set(_FADE_FAMILIES)
    for family, faded_names in by_family.items():
        got = leaves(_fade(tree, family, 0.5)[0], {})
        for name, value in got.items():
            if name == "ktype":
                assert value.dtype == jnp.int32
                np.testing.assert_array_equal(np.asarray(value), 1)
                continue
            expected = 1.0 if name in faded_names else 2.0
            np.testing.assert_array_equal(
                np.asarray(value), np.float32(expected),
                err_msg=f"{family}/{name}")
            assert value.dtype == jnp.float32
    assert _live_families(tree) == list(_FADE_FAMILIES)
    assert _live_families(({"qc": jnp.zeros(3), "tke": ones()},)) == ["tke", "all"]


@pytest.mark.parametrize("term_name,point_name", _cases("xfail_reference"))
def test_term_gradients_against_a_reference(term_name, point_name):
    """Each term's AD agrees with a central difference, or with its adjoint.

    Which of the two, and with what tolerance, is ``_CHECKS`` — every entry
    there carries the evidence for choosing it.
    """
    check = _check_for(term_name, point_name)
    f, args = _term_function(
        _replay(point_name), term_name,
        outputs=check.outputs, skip_outputs=check.skip_outputs,
        exact_derivative=True)
    if check.off:
        outputs = f(*args)
        ledger = [k for k in outputs
                  if k in ("u_wind", "v_wind", "temperature",
                           "specific_humidity") or k.startswith("tracers/")]
        assert ledger
        for name in ledger:
            np.testing.assert_array_equal(
                np.asarray(outputs[name]), 0.0,
                err_msg=f"{term_name}/{point_name}/{name}: {check.off}")
        return
    kwargs = dict(
        rtol=check.rtol if check.reference == "difference" else None,
        # The projection is dimensionless — each output leaf's cotangent is
        # divided by its RMS and each input leaf's tangent multiplied by its
        # own — so this absolute floor means the same thing for every term:
        # a response below a hundred-millionth of a fractional displacement is
        # no response at all.
        atol=1e-8,
        reference=check.reference,
        adjoint_rtol=check.adjoint_rtol,
        live_inputs=check.live_inputs,
        fixed_inputs=_FIXED_INPUTS + check.fixed_inputs,
    )
    if check.adjoint_in_float64:
        # Scoped, so the process-global flag (which ``conftest.py`` pins) is
        # untouched; ``f`` closes over the replay's constants, which promote.
        with jax.enable_x64(True):
            check_gradients(f, _promoted_to_float64(args), **kwargs)
        return
    check_gradients(f, args, **kwargs)


# The land tile (#979). Both soundings sit over ocean, where the land tile's
# fraction is zero and nothing the vdiff or the surface term returns depends on
# it. The two terms that carry it — the vdiff, which solves the land skin
# energy balance with the lowest level through JSBACH's humidity factors, and
# ``EchamSurface``, which re-emits the cached longwave at the new skin
# temperature — are therefore also handed each column as land, the way
# ``_LAND_TERMS`` hands it to Lott-Miller. The forcing's soil fill (0.3) is
# below the critical fill and puts the bare-soil switch on the ``stable``
# column's near-saturated air inactive and the canopy water-stressed, so the
# surrogate derivatives of both are on the checked path; half the land is
# forest (the ocean forcing has none), so the canopy is on it too. The canopy
# factor reads the previous step's land exchange velocity, which a cold start
# has not got (it is 0, and the first step transpires at the unstressed
# rate), so these cells run on the warm replay (``_warm_replay``).
_LAND_TILE_TERMS = ("tte_tke_vertical_diffusion", "echam_surface")


def _as_land(forcing, terrain):
    """Return the replay's column as land with a half-forested cover."""
    return (forcing.copy(forest_fraction=jnp.full_like(forcing.stl_am, 0.5)),
            dataclasses.replace(terrain, fmask=jnp.ones_like(terrain.fmask)))
_LAND_TILE_SKIP = (
    # The PBL height sits on its 50000 m²/s² cap (``_TTE_TKE_STRUCTURAL_ZEROS``).
    "vertical_diffusion/pbl_height",
    # The tile fractions, built from the fixed land and sea-ice fractions.
    "vertical_diffusion/surface_fraction",
    # Zero by construction away from a snow or glacier melt cap: the budget
    # residual of a balance that closes.
    "surface/snow_melt_heat_flux",
) + _ICE_BALANCE_ZEROS
# What each term's land path must be live in: the vdiff's balance in the
# lowest level's state; the surface term's re-emission in the skin
# temperature the vdiff hands it.
_LAND_TILE_LIVE = {
    "tte_tke_vertical_diffusion": ("[0]/temperature", "[0]/specific_humidity",
                                   "[1]/['surface']/land_surface_temperature"),
    "echam_surface": ("[1]/['surface']/land_surface_temperature",),
}


# The vdiff's land cells check the adjoint identity in float64, as its ocean
# cells do (``adjoint_in_float64``). The identity is exact for AD, so what a
# float32 check measures is round-off of the compiled code, which depends on
# the instruction set (FMA or not) and, for the vdiff, on the column: the
# dry static energy the solve diffuses cancels to the size of the tendency
# (see the ``tte_tke_vertical_diffusion`` entry of ``_CHECKS``). On the warm
# replay these cells run on, the float32 mismatch over seeds 0-3 is 2.9e-6 to
# 1.6e-5 (convecting) and 5.4e-8 to 6.0e-7 (stable), where the cold-start
# ocean cells reach 1.3e-2; in float64 it is 0 to 1.8e-14, so
# ``_LAND_TILE_FLOAT64_ADJOINT_RTOL`` keeps five orders of magnitude of
# headroom and still rejects any asymmetry above round-off. The float32
# finiteness check stays: the model runs in float32 and that is where a
# degenerate-state cotangent (#558) would appear. The surface term's cells
# have no such cancellation (1.1e-7 in float32) and stay in float32.
_LAND_TILE_IN_FLOAT64 = ("tte_tke_vertical_diffusion",)
_LAND_TILE_FLOAT64_ADJOINT_RTOL = 1.0e-8


def _promoted_to_float64(args):
    """``args`` with every floating-point array leaf as float64."""
    return jax.tree.map(
        lambda x: (x.astype(jnp.float64)
                   if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)
                   else x),
        args)


@pytest.mark.parametrize("point_name", sorted(_POINTS))
@pytest.mark.parametrize("term_name", _LAND_TILE_TERMS)
def test_land_tile_term_gradients(term_name, point_name):
    """The land tile's derivatives are finite, adjoint and live."""
    # The surface term's only tendency is the lowest-level heating; its wind
    # and humidity tendencies are structural zeros.
    skip = _LAND_TILE_SKIP + (("u_wind", "v_wind", "specific_humidity")
                              if term_name == "echam_surface" else ())
    f, (state, free, forcing, terrain) = _term_function(
        _warm_replay(point_name, "echam"), term_name, skip_outputs=skip,
        exact_derivative=True)
    args = (state, free, *_as_land(forcing, terrain))
    _assert_derivatives_are_finite(f, args, f"{term_name}/land/{point_name}")
    if term_name in _LAND_TILE_IN_FLOAT64:
        # Scoped, so the process-global flag (which ``conftest.py`` pins) is
        # untouched; ``f`` closes over float32 replay constants, which promote.
        with jax.enable_x64(True):
            check_gradients(
                f, _promoted_to_float64(args), atol=1e-8, reference="adjoint",
                adjoint_rtol=_LAND_TILE_FLOAT64_ADJOINT_RTOL,
                live_inputs=_LAND_TILE_LIVE[term_name], fixed_inputs=_FIXED_INPUTS)
        return
    check_gradients(
        f, args, atol=1e-8, reference="adjoint", adjoint_rtol=1.0e-3,
        live_inputs=_LAND_TILE_LIVE[term_name], fixed_inputs=_FIXED_INPUTS)


@pytest.mark.parametrize("point_name", sorted(_POINTS))
def test_land_tile_parameters_are_live(point_name):
    """Every land-tile constant moves the land balance over land.

    The parameter sweep below checks the vdiff's land constants for
    finiteness on the ocean replays, where they move nothing; here the column
    is land, and each leaf of ``JsbachLandParameters`` that enters the balance
    must carry a non-zero derivative of it.
    """
    replay = _warm_replay(point_name, "echam")
    term = next(t for t in replay.physics.terms if t.name == "tte_tke_vertical_diffusion")
    graphdef, land_params, rest = nnx.split(term, nnx.PathContains("land_params"), ...)
    snapshot = replay.snapshots["tte_tke_vertical_diffusion"]
    forcing, land = _as_land(replay.forcing, replay.terrain)

    def call(land_params_):
        rebuilt = nnx.merge(graphdef, land_params_, rest)
        _, out = rebuilt(replay.state, dict(snapshot), forcing, land)
        sf = out["surface"]
        return (sf.land_surface_temperature, sf.land_latent_heat_flux,
                sf.ground_heat_flux, sf.cair, sf.csat)

    primal, vjp_fun = jax.vjp(call, land_params)
    grads = vjp_fun(_cotangent(primal, 1))[0]["land_params"].get_value()
    assert all(np.all(np.isfinite(np.asarray(v))) for v in jax.tree.leaves(grads))
    live = {name: float(np.abs(np.asarray(getattr(grads, name))))
            for name in ("leaf_area_index", "soil_heat_capacity", "soil_thermal_diffusivity",
                         "moisture_wilting_fraction", "moisture_critical_fraction",
                         "par_fraction")}
    assert all(v > 0.0 for v in live.values()), live


@pytest.mark.parametrize("point_name", sorted(_POINTS))
def test_package_tendency_is_finite_per_state_field(point_name):
    """The composed package's tendency, differentiated one state field at a time.

    The per-term checks above cannot see a poison that only exists once terms
    feed each other, and a projection over the whole state cannot say *which*
    field carries one. This runs ``compute_tendencies`` on the same single
    column and takes one jvp per ``PhysicsState`` leaf, so a non-finite
    derivative is reported against the field that produced it.

    It is the cheap counterpart of ``gradient_finiteness_test``'s two-step
    rollout, and a strictly wider direction than it: that test differentiates
    only ``solar_constant``, a single scalar whose path through the package on
    the first step touches almost none of it, while this one walks every
    prognostic field. Both the defects that used to surface here — the Planck
    denominator's float32 overflow and the 1M phase partition's ``0 * inf`` —
    were found through this direction and are fixed at their source.
    """
    replay = _replay(point_name)
    grid = lambda x: x.reshape(x.shape[0], 1, 1) if x.ndim == 2 else x.reshape(1, 1)
    state = PhysicsState(
        u_wind=grid(replay.state.u_wind),
        v_wind=grid(replay.state.v_wind),
        temperature=grid(replay.state.temperature),
        specific_humidity=grid(replay.state.specific_humidity),
        geopotential=grid(replay.state.geopotential),
        normalized_surface_pressure=grid(
            replay.state.normalized_surface_pressure),
        tracers={name: grid(value)
                 for name, value in replay.state.tracers.items()},
    )
    carry = replay.physics.initial_carry_state(
        ColumnCoordinates.at_location(
            get_echam_levels(_NLEV), _POINTS[point_name].latitude_deg, 0.0))

    def tendencies(state_):
        tendency, _ = replay.physics.compute_tendencies(
            state_, replay.forcing, replay.terrain, carry)
        return tendency

    # One compiled jvp, reused for every direction (all have the state's
    # shapes). Run eagerly, each direction dispatched the package op by op,
    # and the per-primitive executables alone took an xdist worker past the
    # kernel's memory-map limit (65,499 of vm.max_map_count's 65,530), where
    # the CPU JIT fails with "Failed to materialize symbols".
    jvp_tendencies = jax.jit(
        lambda state_, direction_: jax.jvp(
            tendencies, (state_,), (direction_,))[1])

    leaves, treedef = jax.tree_util.tree_flatten(state)
    names = _leaf_names(state)
    for index, name in enumerate(names):
        direction = jax.tree_util.tree_unflatten(treedef, [
            jnp.ones_like(leaf) if position == index else jnp.zeros_like(leaf)
            for position, leaf in enumerate(leaves)])
        forward = jvp_tendencies(state, direction)
        for leaf in jax.tree.leaves(forward):
            assert np.all(np.isfinite(np.asarray(leaf))), (
                f"{point_name}: the package tendency has a non-finite "
                f"derivative with respect to {name}")


@pytest.mark.parametrize("point_name", sorted(_POINTS))
def test_convection_parameter_gradients(point_name):
    """The convection tunables are differentiable, not closed-over constants.

    ``_term_function`` differentiates with respect to the term's *arguments*,
    which leaves the ``nnx.Param`` holding ``ConvectionParameters`` as a
    captured constant — and those are exactly the leaves a calibration run
    optimises. Splitting the params out and passing them in puts them back in
    the checked direction.
    """
    replay = _replay(point_name)
    term = next(t for t in replay.physics.terms
                if t.name == "tiedtke_convection")
    graphdef, params, rest = nnx.split(term, nnx.Param, ...)
    snapshot = replay.snapshots["tiedtke_convection"]
    provides = tuple(term.provides)

    def call(params_):
        rebuilt = nnx.merge(graphdef, params_, rest)
        tendency, updated = rebuilt(
            replay.state, dict(snapshot), replay.forcing, replay.terrain)
        return tendency, {k: updated[k] for k in provides if k in updated}

    _assert_derivatives_are_finite(
        call, (params,), f"tiedtke_convection params/{point_name}")
    # The parameters act through the plume, and through the surrogate
    # derivatives of ECHAM's decisions, on a column that convects; liveness
    # is asserted only there (the stable column does not convect).
    if point_name == "convecting":
        primal, vjp_fun = jax.vjp(call, params)
        gradients = vjp_fun(_cotangent(primal, 1))[0]
        assert any(
            np.any(np.asarray(leaf) != 0.0)
            for leaf in jax.tree.leaves(gradients)
            if jnp.issubdtype(jnp.result_type(leaf), jnp.floating)), (
            "no convection parameter carries a gradient on a convecting "
            "column")


# ---------------------------------------------------------------------------
# Parameter gradients: every tunable leaf of every term (#663)
# ---------------------------------------------------------------------------
#
# The checks above differentiate each term with respect to its *arguments*;
# the ``nnx.Param`` leaves a calibration run optimises are closed-over
# constants there. A derivative can be finite with respect to the state and
# NaN with respect to a parameter in the same column — a masked fractional
# power whose base is a parameter times a vanishing field (``tke_factor *
# TKE``) is exactly that — so this section splits every term's parameters out
# and differentiates the term's own outputs with respect to each float leaf.
# The term's outputs are its tendency ledger and every diagnostic it writes
# (see ``_parameter_gradients``), contracted with the same per-leaf
# RMS-scaled cotangent as above, so no output leaf can hide behind a larger
# one.

# ECHAM terms with float parameter leaves, by composition. A term that sits in
# more than one composition is checked in the first that builds it; the
# aerosol-cloud package adds the JAM chain and the Lohmann 2M scheme.
_ECHAM_PARAMETER_TERMS = (
    "echam_boundary_conditions",
    "macv2_sp_aerosol",
    "simple_chemistry",
    "sundqvist_cloud_fraction",
    "rrtmgp_radiation",
    "tte_tke_vertical_diffusion",
    "tiedtke_convection",
    "echam_1m_microphysics",
    "hines_gwd",
    "lott_miller_sso",
)
_JAM_2M_PARAMETER_TERMS = (
    "jam_cloud_borne_store",
    "jam_seasalt_emissions",
    "jam_dms_emissions",
    "jam_dust_emissions",
    "tracer_vertical_diffusion",
    "convective_tracer_transport",
    "jam_prescribed_oxidants",
    "jam_sulfur_gas_chemistry",
    "arg_activation",
    "jam_sedimentation",
    "jam_dry_deposition",
    "lohmann_2m_microphysics",
    "jam_cloud_borne_exchange",
    "jam_aqueous_sulfur",
    "jam_wet_deposition",
)
_SPEEDY_PARAMETER_TERMS = (
    "speedy_forcing",
    "speedy_convection",
    "speedy_large_scale_condensation",
    "speedy_clouds",
    "speedy_shortwave_radiation",
    "speedy_downward_longwave",
    "speedy_surface_flux",
    "speedy_upward_longwave",
    "speedy_vertical_diffusion",
)
_PARAMETER_TERMS = {
    "echam": _ECHAM_PARAMETER_TERMS,
    "echam_jam_2m": _JAM_2M_PARAMETER_TERMS,
    "idealized": ("grey_two_stream_radiation",),
    "speedy": _SPEEDY_PARAMETER_TERMS,
}

# The two soundings, plus a third ECHAM-family point for the class this
# section exists for: ``laminar`` is the ``stable`` column with the TKE every
# term reads set to exactly zero (``_laminar_replay``), the value
# ``VerticalDiffusionData.zeros`` holds (the TTE-TKE term's own fallback when
# no carry is present). The terms after TTE-TKE read the TKE it publishes,
# which it floors at ECHAM's ``ztkemin = 1e-10`` m²/s², and the terms before it
# read a cold-start carry only on a model's first step, so neither standard
# point hands them zero TKE, and a root of TKE times a parameter — JAM
# activation's ``sqrt(tke_factor * TKE)`` — has a NaN derivative with respect
# to that parameter there unless its base is guarded. SPEEDY carries no TKE,
# so it runs at the two soundings.
_ECHAM_PARAMETER_POINTS = ("convecting", "stable")
_SPEEDY_PARAMETER_POINTS = ("convecting", "stable")
# The degenerate input at the laminar point is the TKE, so it is checked for
# the terms that read it — all of them built by the aerosol-cloud package,
# which also re-checks TTE-TKE itself on a zero-TKE carry.
_LAMINAR_TERMS = ("tte_tke_vertical_diffusion", "arg_activation",
                  "lohmann_2m_microphysics")

# SPEEDY's standard vertical grid; the soundings are the same functions of
# height as the ECHAM columns, sampled at its sigma levels.
_SPEEDY_LEVELS = 8


def _laminar_replay(composition: str) -> _Replay:
    """Return the ``stable`` replay with the TKE every term reads set to zero.

    Each snapshot's ``vertical_diffusion`` entry — the carry for the terms
    before TTE-TKE, TTE-TKE's own output for those after it — is replaced by
    one whose TKE is exactly zero, so a term sees a laminar column however
    far downstream it sits. Only the TKE differs from ``stable``, which is
    why no second replay is needed.
    """
    key = ("laminar", composition)
    if key in _REPLAY_CACHE:
        return _REPLAY_CACHE[key]
    stable = _replay("stable", composition=composition)

    def laminar(snapshot):
        vd = snapshot.get("vertical_diffusion")
        if vd is None:
            return snapshot
        return {**snapshot, "vertical_diffusion": dataclasses.replace(
            vd, tke=jnp.zeros_like(vd.tke))}

    _REPLAY_CACHE[key] = dataclasses.replace(
        stable, snapshots={name: laminar(snapshot)
                           for name, snapshot in stable.snapshots.items()})
    return _REPLAY_CACHE[key]


def _speedy_replay(point_name: str) -> _Replay:
    """SPEEDY's package on the ``(kx, 1, 1)`` column of one sounding."""
    from dinosaur import sigma_coordinates

    from jcm.physics.speedy.speedy_coords import compute_sigma_boundaries
    from jcm.physics.speedy.speedy_terms import speedy_physics

    key = (point_name, "speedy")
    if key in _REPLAY_CACHE:
        return _REPLAY_CACHE[key]
    point = _POINTS[point_name]
    vertical = sigma_coordinates.SigmaCoordinates(
        compute_sigma_boundaries(_SPEEDY_LEVELS))
    coords = ColumnCoordinates.at_location(vertical, point.latitude_deg, 0.0)
    physics = speedy_physics(checkpoint_terms=False)
    physics.cache_coords(coords)
    state = _column_state(vertical, [], point, horizontal=(1, 1))
    terrain = TerrainData.single_column(orog=point.orography_m)
    forcing = _ocean_forcing(point)
    snapshots, carry, final = _run_and_snapshot(
        physics, coords, state, forcing, terrain)
    _REPLAY_CACHE[key] = _Replay(
        physics=physics, state=state, forcing=forcing, terrain=terrain,
        snapshots=snapshots, carry=carry, final=final)
    return _REPLAY_CACHE[key]


def _warm_replay(point_name: str, composition: str) -> _Replay:
    """Return ``point_name``'s replay with last step's diagnostics carried in.

    ``ComposablePhysics`` starts each step from the previous step's
    diagnostics (less its step-local keys), so a term that runs before the
    one producing a field reads last step's value of it. On the replay's
    single pass that is the cold start, and for the tracer-transport terms —
    mixing by the previous step's exchange coefficients, convective transport
    by its mass fluxes (absent before the first step), the cloud-borne
    store's mixing of the cloud-borne carry — the cold start is all zeros, so
    their parameters move nothing. Here each term is handed the pass's final
    diagnostics as the previous step's, overlaid with what this step wrote
    before it. It is an approximation of the second step, not the second
    step: the state is unchanged, and what the earlier terms wrote is the
    cold pass's output, not recomputed from the warm carry.
    """
    key = (point_name, f"{composition}/warm")
    if key in _REPLAY_CACHE:
        return _REPLAY_CACHE[key]
    cold = _replay(point_name, composition=composition)
    carried = {k: v for k, v in
               cold.physics._drop_step_local(cold.final).items()
               if k not in _HOST_KEYS}

    def warm(snapshot):
        written = {k: v for k, v in snapshot.items()
                   if not (k in cold.carry and v is cold.carry[k])}
        return {**carried, **written}

    _REPLAY_CACHE[key] = dataclasses.replace(
        cold, snapshots={name: warm(snapshot)
                         for name, snapshot in cold.snapshots.items()})
    return _REPLAY_CACHE[key]


# Terms that act on the previous step's carry and nothing else, checked on
# the warm replay (``_warm_replay``).
_WARM_TERMS = ("jam_cloud_borne_store", "tracer_vertical_diffusion",
               "convective_tracer_transport")


def _parameter_replay(composition: str, point_name: str,
                      term_name: str) -> _Replay:
    if composition == "speedy":
        return _speedy_replay(point_name)
    if point_name == "laminar":
        return _laminar_replay(composition)
    if term_name in _WARM_TERMS:
        return _warm_replay(point_name, composition)
    return _replay(point_name, composition=composition)


def _resolve(node, entry):
    """Descend one ``nnx.State`` path step on the module that produced it."""
    key = getattr(entry, "key", getattr(entry, "name", getattr(entry, "idx", None)))
    if isinstance(node, (list, tuple)):
        return node[int(key)]
    if isinstance(node, dict):
        return node[key]
    return getattr(node, str(key))


def _parameter_names(term, params) -> list[str]:
    """``<attribute>/<field>`` for every leaf of ``params``, in flatten order.

    ``nnx.State`` reports a parameter struct's leaves positionally
    (``['params']/.value/#5``), which names nothing a reader can find. Each
    leaf is instead attributed to the ``nnx.Param`` that holds it — found by
    walking the state path on the term itself — and named after its field in
    that Param's value by ``jcm.testing._leaf_names``. A Param's leaves
    flatten contiguously and in its value's own order, so they are assigned
    in sequence and the count is checked.
    """
    groups: dict[tuple, list[int]] = {}
    variables: dict[tuple, tuple[str, object]] = {}
    flat = jax.tree_util.tree_flatten_with_path(params)[0]
    for index, (path, _) in enumerate(flat):
        node, parts = term, []
        for depth, entry in enumerate(path):
            if isinstance(node, nnx.Variable):
                prefix = tuple(path[:depth])
                break
            node = _resolve(node, entry)
            parts.append(str(getattr(entry, "key", getattr(entry, "name", entry))))
        else:
            raise AssertionError(f"{term.name}: no nnx.Param on path {path}")
        groups.setdefault(prefix, []).append(index)
        variables[prefix] = ("/".join(parts), node.get_value())
    names = [""] * len(flat)
    for prefix, indices in groups.items():
        attribute, value = variables[prefix]
        fields = _leaf_names(value)
        assert len(fields) == len(indices), (
            f"{term.name}/{attribute}: {len(fields)} named leaves for "
            f"{len(indices)} state leaves")
        for index, field in zip(indices, fields):
            # flax struct fields come back as ``.name`` attribute keys, and a
            # bare-array Param has the empty name.
            field = "/".join(part.lstrip(".") for part in field.split("/"))
            names[index] = f"{attribute}/{field}" if field else attribute
    return names


_PARAMETER_GRADIENTS: dict[tuple[str, str, str], list] = {}

# What ``_run_and_snapshot`` injects for every term, as ``ComposablePhysics``
# does; no term's output.
_HOST_KEYS = ("_dt_seconds", "_band_config", "_tendency_run")


def _parameter_gradients(composition: str, point_name: str,
                         term_name: str) -> list[tuple[str, np.ndarray]]:
    """``[(name, d<outputs, cotangent>/d leaf)]`` for every float Param leaf.

    The outputs are the tendency ledger and every diagnostic the term writes,
    contracted with ``_cotangent``'s per-leaf RMS-scaled direction.

    Integer leaves (the radiation overlap code, the surface-layer scheme
    selector) choose a code path and carry no derivative, and the radiation
    reads its overlap code as a Python int, so they are closed over rather
    than traced.
    """
    key = (composition, point_name, term_name)
    if key in _PARAMETER_GRADIENTS:
        return _PARAMETER_GRADIENTS[key]
    replay = _parameter_replay(composition, point_name, term_name)
    term = next(t for t in replay.physics.terms if t.name == term_name)
    graphdef, params, rest = nnx.split(term, nnx.Param, ...)
    leaves, treedef = jax.tree_util.tree_flatten(params)
    names = _parameter_names(term, params)
    floats = [i for i, leaf in enumerate(leaves)
              if jnp.issubdtype(jnp.result_type(leaf), jnp.floating)]
    snapshot = replay.snapshots[term_name]
    terrain = _term_terrain(replay, term_name)

    def call(float_leaves):
        full = list(leaves)
        for index, value in zip(floats, float_leaves):
            full[index] = value
        rebuilt = nnx.merge(
            graphdef, jax.tree_util.tree_unflatten(treedef, full), rest)
        tendency, updated = rebuilt(
            replay.state, dict(snapshot), replay.forcing, terrain)
        # Every diagnostic the term writes, not only those it declares in
        # ``provides``: a scheme's parameters often act only through a carry
        # slot or a plumbing field a later term reads (SPEEDY's cloud cover
        # and radiation fluxes, the cloud-borne store), and restricting the
        # check to ``provides`` would leave those parameters with nothing to
        # move. An entry the term hands back untouched is the very object it
        # was given, so identity picks out what it wrote; the keys the host
        # injects are not the term's.
        written = {k: v for k, v in updated.items()
                   if k not in _HOST_KEYS
                   and (k not in snapshot or v is not snapshot[k])}
        return tendency, written

    if term_name == "rrtmgp_radiation":
        # Compiled once, for the memory-map reason ``_term_function`` gives.
        call = jax.jit(call)
    primal, vjp_fun = jax.vjp(call, [leaves[i] for i in floats])
    gradients = vjp_fun(_cotangent(primal, 1))[0]
    result = [(names[i], np.asarray(g)) for i, g in zip(floats, gradients)]
    _PARAMETER_GRADIENTS[key] = result
    return result


def _parameter_cases():
    cases = []
    for composition, terms in _PARAMETER_TERMS.items():
        points = (_SPEEDY_PARAMETER_POINTS if composition == "speedy"
                  else _ECHAM_PARAMETER_POINTS)
        cases.extend((composition, term_name, point_name)
                     for term_name in terms for point_name in points)
    cases.extend(("echam_jam_2m", term_name, "laminar")
                 for term_name in _LAMINAR_TERMS)
    return [pytest.param(*case, id="-".join(case)) for case in cases]


def test_every_parameterised_term_is_covered():
    """Each composition's parameterised terms are exactly the tuple above.

    A term that gains a float parameter, or a new term with one, fails here
    until it is listed, so no tunable leaf can go unchecked; one that loses
    them fails too, rather than leaving a vacuous case behind.
    """
    from jcm.physics.speedy.speedy_terms import speedy_physics

    factories = {**_FACTORIES,
                 "speedy": lambda: speedy_physics(checkpoint_terms=False)}
    seen: set[str] = set()
    for composition in ("echam", "echam_jam_2m", "idealized", "speedy"):
        physics = factories[composition]()
        parameterised = []
        for term in physics.terms:
            _, params, _ = nnx.split(term, nnx.Param, ...)
            if term.name not in seen and any(
                    jnp.issubdtype(jnp.result_type(leaf), jnp.floating)
                    for leaf in jax.tree.leaves(params)):
                parameterised.append(term.name)
            seen.add(term.name)
        assert tuple(parameterised) == _PARAMETER_TERMS[composition], composition


@pytest.mark.parametrize("composition,term_name,point_name", _parameter_cases())
def test_term_parameter_gradients_are_finite(composition, term_name,
                                             point_name, subtests):
    """d(term outputs)/d(parameter) is finite, one subtest per parameter leaf."""
    for name, gradient in _parameter_gradients(
            composition, point_name, term_name):
        with subtests.test(parameter=name):
            assert np.all(np.isfinite(gradient)), (
                f"{composition}/{term_name} at {point_name}: the derivative "
                f"with respect to {name} is not finite")


# Terms whose parameters no fixture here can move, each with the reason. The
# liveness test asserts they stay dead, so the entry is revisited the day a
# fixture change brings one to life rather than silently exempting it.
_INACTIVE_ON_THESE_COLUMNS = {
    ("echam_jam_2m", "jam_dust_emissions"): (
        "both columns are ocean with no Tegen dust source in the forcing, "
        "and the surface wind is below the saltation threshold anyway; "
        "jcm/physics/aerosol/jam/emissions/dust_test.py differentiates the "
        "soil table, the wetness and the alpha/region scalings at an "
        "emitting state"),
}


@pytest.mark.parametrize(
    "composition,term_name",
    [pytest.param(comp, term, id=f"{comp}-{term}")
     for comp, terms in _PARAMETER_TERMS.items() for term in terms])
def test_term_parameters_reach_the_outputs(composition, term_name):
    """Some parameter of the term moves its outputs at some operating point.

    Finiteness alone is vacuous for a parameter that the term never reads —
    a closed-over constant, or a leaf the ``nnx.Param`` no longer reaches,
    returns a zero that is trivially finite. This fences the term as a
    whole; which leaf is live at which point is the physics' business.
    """
    points = (_SPEEDY_PARAMETER_POINTS if composition == "speedy"
              else _ECHAM_PARAMETER_POINTS)
    live = [name for point_name in points
            for name, gradient in _parameter_gradients(
                composition, point_name, term_name)
            if np.any(gradient != 0.0)]
    reason = _INACTIVE_ON_THESE_COLUMNS.get((composition, term_name))
    if reason is not None:
        assert not live, (
            f"{composition}/{term_name} is listed as inactive ({reason}) but "
            f"{live} now move its outputs: drop it from the table")
        return
    assert live, (f"{composition}/{term_name}: no parameter has a non-zero "
                  f"derivative at any of {points}")
