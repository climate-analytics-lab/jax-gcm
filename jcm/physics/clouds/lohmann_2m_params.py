"""Tunable parameters for the 2-moment cloud microphysics.

Based on mo_echam_cloud_params + mo_cloud_utils from ECHAM6/ICON.

``CloudParams2M`` is a ``flax.struct.dataclass`` so every numeric tunable
is a pytree leaf visible to ``jax.grad`` when the struct is threaded
through the scheme (the term holds it in an ``nnx.Param``). The
genuinely *static* switches — ``nic_cirrus`` (cirrus-scheme selector),
``ldyn_cdnc_min`` (dynamic-vs-fixed CDNC floor), ``aerosol_free_freezing``
(:class:`AerosolFreeFreezing`, #1149) and the two ice-sedimentation fall
speed switches ``sediment_inflow_at_own_speed`` and
``sediment_mean_mass_cover_floor`` and the derivative switch
``sediment_inflow_speed_held`` — select
code paths with ordinary Python ``if`` at trace time, so they are
``pytree_node=False`` aux data and must stay plain ``int``/``bool``/``enum``.
The switch's threshold ``sediment_inflow_hold_share`` and the trace-snow
threshold ``snow_collection_trace_hold`` are static too: they place
derivative-only holds and are not tunables of the forward model.

There is deliberately no module-level default instance: parameters reach
the scheme only through the threaded struct, so overrides (and gradients
with respect to any leaf) actually take effect. The previous import-time
``cloud_params = CloudParams2M.default()`` bake plus per-name module
exports silently severed both.
"""

import enum
from math import pi

import jax.numpy as jnp
import numpy as np
from flax import struct

from jcm import constants as c

#: ECHAM's T63 snow/ice fall-speed prefactor (``mo_echam_cloud_params.f90``
#: l.190, 211), the value a build without a grid gets.
_T63_CVTFALL = 2.5


class AerosolFreeFreezing(enum.Enum):
    """Which closure feeds ``het_mxphase_freezing`` when no prognostic
    aerosol publishes ``freezing_aerosol`` (#1149).

    Both options feed the SAME ``het_mxphase_freezing`` contact/immersion
    rates (``deposition_freezing.py``) the HAM freezing inputs of a
    prognostic aerosol (JAM) would -- this switch only decides where those
    inputs come from without one. It is a static (``pytree_node=False``)
    selector: the two closures are different code paths (one calls
    ``het_mxphase_freezing``, the other runs an INP-number-cap closure that
    does not), not different parameter values of one path.
    """

    #: ECHAM's own aerosol-free mode, ``lccnclim`` (``mo_ccnclim.f90::
    #: ccnclim_IN_setup``): fixed climatological contact/immersion fractions
    #: and insoluble-mode wet radii fed to ``het_mxphase_freezing`` exactly
    #: as a prognostic aerosol's would be (:func:`jcm.physics.clouds.
    #: lohmann_2m.ccnclim.ccnclim_freezing_aerosol`). The default: this is
    #: ECHAM's own replacement for an aerosol-free run, so it is also jcm's.
    LCCNCLIM = "lccnclim"
    #: jcm's pre-#1149 closure: freeze one mean-mass droplet per new crystal
    #: up to the DeMott et al. (2010) INP number
    #: (``deposition_freezing.py::demott2010_inp``) on the prescribed
    #: coarse-aerosol number ``n_aer_coarse``. This parameterisation is in
    #: neither the ECHAM nor the CAM source tree -- kept only as an explicit,
    #: non-default option because the #941/#953 Fortran-reference harness's
    #: compiled ECHAM build is a genuinely aerosol-free standalone compile
    #: (fed exactly-zero HAM inputs, not ``lccnclim``'s nonzero climatological
    #: defaults; see ``lohmann_2m_fortran_reference_test.echam_params``) and
    #: needs a closure that goes to exactly zero at ``n_aer_coarse=0`` to stay
    #: comparable to it.
    DEMOTT = "demott"


#: The warm-rain pair of the 2M hosts whose droplet number is prescribed
#: (simple-plume activation), fitted with
#: :data:`~jcm.physics.clouds.echam_cloud_defaults.JCM_CALIBRATED_COVER_T63`
#: (``docs/source/design/jam_aerosol_retune.md``, "The v3.1 refit"). The
#: :class:`CloudParams2M` defaults are the JAM hosts'; ``echam_physics`` picks
#: the pair by droplet source, as it does the cover.
PRESCRIBED_DROPLET_WARM_RAIN_2M: dict[str, float] = dict(
    ccraut=12.5, cdnc_min_fixed=40.0)


@struct.dataclass
class CloudParams2M:
    """Cloud parameters for the ECHAM6/ICON 2-moment microphysical scheme."""

    # Physical constants snapshot (resolved from the live jcm.constants
    # singleton when default() is called, honouring set_constants).
    tmelt: jnp.ndarray
    grav: jnp.ndarray
    cthomi: jnp.ndarray      # homogeneous freezing threshold [K]

    # Snow / ice microphysics
    cn0s: jnp.ndarray        # snow size-distribution intercept [1/m^4]
    crhoi: jnp.ndarray       # bulk ice density [kg/m^3]
    crhosno: jnp.ndarray     # bulk snow density [kg/m^3]
    ccsaut: jnp.ndarray      # Levkov ice autoconversion timescale factor
    ccraut: jnp.ndarray      # warm autoconversion tuning
    ceffmax: jnp.ndarray     # max ice effective radius [um]
    ceffmin: jnp.ndarray     # min ice effective radius [um]
    ccwmin: jnp.ndarray      # cloud water limit for cover > 0 [kg/kg]
    cqtmin: jnp.ndarray      # total water minimum for cloud presence
    cvtfall: jnp.ndarray     # snow fall-speed factor

    # Utility guards. ``epsec``/``eps`` are PHYSICAL/numerical floors (~1e-12,
    # ~1e-7) that bound denominators/quantities away from zero and *do* change
    # the forward there. ``d_epsilon`` (~1e-30) is a DIFFERENTIABILITY floor:
    # it keeps the masked/dead branch of a ``where`` strictly positive so a
    # ``sqrt``/fractional-power there has a finite derivative (issue #558), and
    # must be far below any real value so it never perturbs the physics. Do NOT
    # substitute ``eps`` for it — a 1e-7 floor on e.g. the ice-radius base
    # inflates the effective radius of small ice.
    epsec: jnp.ndarray       # small number to avoid division by zero
    xsec: jnp.ndarray        # 1 - epsec
    eps: jnp.ndarray         # float32 machine epsilon
    d_epsilon: jnp.ndarray   # absolute floor for differentiability guards only

    # Ice-crystal mass / fall-speed relation
    mi: jnp.ndarray          # ice crystal mass at volume-mean radius cri [kg]
    ri_vol_mean_1: jnp.ndarray  # vol-mean ice crystal radius, range border 1 [m]
    ri_vol_mean_2: jnp.ndarray  # vol-mean ice crystal radius, range border 2 [m]
    alfased_1: jnp.ndarray   # ice crystal fall velocity coefficients ...
    alfased_2: jnp.ndarray
    alfased_3: jnp.ndarray
    betased_1: jnp.ndarray   # ... and exponents, per size range
    betased_2: jnp.ndarray
    betased_3: jnp.ndarray

    # Minimum-CDNC bounds (SF #475: implied by max droplet size)
    cdnc_min_upper: jnp.ndarray  # [1/m^3]
    cdnc_min_lower: jnp.ndarray  # [1/m^3]
    rcd_vol_max: jnp.ndarray     # [m] max mean-volume droplet radius
    cdnc_min_fixed: jnp.ndarray  # [cm^-3] fixed floor when not dynamic
    # Half-width [1/m^3] of the smooth replacement for the hard
    # ``max(activated_cdnc - cdnc, 0)`` nucleation increment in
    # ``update_in_cloud_water``. The hard max makes the loss piecewise in the
    # aerosol activation parameters (SPA prefactor/exponent): a cell whose
    # carried CDNC crosses the activation floor flips branches and the exact
    # local gradient stops tracking the large-scale Twomey response. The
    # smooth form overshoots by at most half this width at the corner.
    # Default 1e6 m^-3 (1 cm^-3), a few percent of typical activated CDNC;
    # 0.0 recovers the hard max exactly.
    activation_smoothing: jnp.ndarray  # [1/m^3]

    # Ice crystal number concentration bounds
    icemin: jnp.ndarray      # [1/m^3]
    icemax: jnp.ndarray      # [1/m^3]

    # Minimum volume-mean ice-crystal radius [m] for the nic_cirrus==1
    # ICNC diagnosis (assembly.update_in_cloud_water). A crystal cannot be
    # smaller than the coarse-mode aerosol it nucleates on, so ~100 nm is a
    # physical lower bound. A differentiable leaf like every tunable; the
    # float32-safe non-dimensionalisation of the ``1/r^3`` inversion uses a
    # separate STATIC scale in assembly.py precisely so this leaf's own
    # gradient never divides by its tiny cube (#846).
    cirrus_min_ice_radius: jnp.ndarray  # [m]

    # Reference droplet/crystal mass parameters
    mi0_rcp: jnp.ndarray     # [1/kg] reciprocal reference crystal mass

    # Fall-speed / density conversions
    fall: jnp.ndarray        # [-] fall-speed tuning constant
    rhoice: jnp.ndarray      # [kg/m^3] solid ice density
    conv_effr2mvr: jnp.ndarray  # effective radius -> mean volume radius
    clc_min: jnp.ndarray     # lower cloud-fraction limit in conversions

    # KK2000-style integrated sink exponents (autoconversion)
    exm1_1: jnp.ndarray
    exp_1: jnp.ndarray
    # The exponent of the in-cloud droplet number in the KK2000 rate
    # ``ccraut * 1350 * Nc**ccraut_cdnc_expo * qc**n`` (Nc [cm^-3]).
    ccraut_cdnc_expo: jnp.ndarray

    # Snow collection / accretion tuning
    fact_coll_eff: jnp.ndarray  # temp-dependent collection efficiency factor
    fact_tke: jnp.ndarray       # turbulence enhancement factor

    # Local accretion geometry (ECHAM zauloc = cauloc·dz/5000, clipped to
    # [clmin, clmax]): the fraction of the box in which NEWLY formed
    # rain/snow participates in accretion, a resolution-(layer-depth-)
    # dependent ramp (mo_cloud_micro_2m.f90:1618-1619). ECHAM zeroes it
    # additionally at the two levels around a diagnosed low-level
    # inversion when the large-scale vertical velocity is downward
    # (knvb/lonacc gate) — that needs pvervel, which is not plumbed to
    # this scheme yet (#705).
    cauloc: jnp.ndarray      # [-] zauloc ramp factor (ECHAM 2M hardwires 3)
    clmin: jnp.ndarray       # [-] lower zauloc clip (ECHAM 0.0)
    clmax: jnp.ndarray       # [-] upper zauloc clip (ECHAM 0.5)

    # Pruppacher & Klett (1997) ice mass-size relation
    fact_PK: jnp.ndarray     # [-] (g, cm) parameter; see cloud_utils notes
    pow_PK: jnp.ndarray      # [-]

    # Derived density shortcuts
    pirho_rcp: jnp.ndarray   # 1 / (pi * rhoh2o)
    cap: jnp.ndarray         # 2 / pi (capacitance factor, plate-like ice)
    cons4: jnp.ndarray       # 1 / (pi*crhosno*cn0s)^0.8125

    # Prescribed coarse-mode aerosol number (d > 0.5 um) for the DeMott
    # (2010) INP heterogeneous nucleation parameterization [cm^-3 at STP].
    # Read only when ``aerosol_free_freezing == AerosolFreeFreezing.DEMOTT``
    # (not the default since #1149; see that enum).
    n_aer_coarse: jnp.ndarray

    # Lohmann & Diehl (2006) immersion-freezing coefficients of the aerosol
    # heterogeneous freezing ``het_mxphase_freezing`` (ECHAM
    # mo_cloud_micro_2m.f90:2794-2797): montmorillonite dust (ECHAM's choice
    # over the commented kaolinite 6.15e-2) and black carbon, multiplying the
    # dust and BC fractions of the activated droplets. Differentiable leaves
    # so the aerosol-ice coupling can be calibrated by gradient; ECHAM
    # hard-codes them. Read whenever ``het_mxphase_freezing`` runs, whether
    # its fractions come from a prognostic aerosol (JAM) or from the
    # ``lccnclim`` climatology below (#1149) -- not read under the
    # ``AerosolFreeFreezing.DEMOTT`` fallback, which has no fraction inputs.
    immersion_coefficient_dust: jnp.ndarray
    immersion_coefficient_bc: jnp.ndarray

    # ECHAM's ``lccnclim`` climatological mixed-phase freezing inputs
    # (``mo_ccnclim.f90`` module-level ``CCNCLIMCTL`` namelist defaults,
    # F 71-79; see ``jcm.physics.clouds.lohmann_2m.ccnclim`` for why these
    # are plain global constants with no spatial/temporal dependence in the
    # compiled routine, despite the module's "CCN climatology" name).
    # Differentiable leaves, like ``immersion_coefficient_dust``/``_bc``
    # above, since they are physical tunables ECHAM hard-codes but jcm need
    # not; read only under ``AerosolFreeFreezing.LCCNCLIM`` (the default).
    ccnclim_fracdusol: jnp.ndarray     # fraction of dust in all soluble modes
    ccnclim_fracduai: jnp.ndarray      # fraction of dust in the insoluble accumulation mode
    ccnclim_fracduci: jnp.ndarray      # fraction of dust in the insoluble coarse mode
    ccnclim_fracbcsol: jnp.ndarray     # fraction of BC in all soluble modes
    ccnclim_fracbcinsol: jnp.ndarray   # fraction of BC in all insoluble modes
    ccnclim_rwetki: jnp.ndarray        # [m] wet radius, insoluble Aitken mode
    ccnclim_rwetai: jnp.ndarray        # [m] wet radius, insoluble accumulation mode
    ccnclim_rwetci: jnp.ndarray        # [m] wet radius, insoluble coarse mode

    # Static code-path selectors (trace-time Python branches; NOT leaves).
    # nic_cirrus=1: diagnostic ICNC from ice mass and mean crystal radius
    # (ECHAM licnc-diagnostic configuration) — the working default.
    # nic_cirrus=2: ECHAM-HAM's Kaercher-Lohmann homogeneous cirrus
    # nucleation (``lohmann_2m/cirrus.py::xfrzmstr``), limited by the
    # aerosol number available for freezing, HAM's ``papnx``, read from the
    # ``cirrus_aerosol_number`` diagnostic. Only a JAM population that
    # declares ``cirrus_aerosol_modes`` (M7) publishes it; without it papnx
    # is zero and the 1e-6 cm-3 floor leaves cirrus nucleation negligible,
    # so nic_cirrus=2 belongs with the M7 population (echam-jam-m7).
    nic_cirrus: int = struct.field(pytree_node=False, default=1)
    ldyn_cdnc_min: bool = struct.field(pytree_node=False, default=False)
    # Which closure feeds ``het_mxphase_freezing`` without a prognostic
    # aerosol (#1149; see :class:`AerosolFreeFreezing`). Default
    # ``LCCNCLIM``: ECHAM's own aerosol-free replacement, matching the
    # project's "faithful = science" default everywhere else in this scheme.
    aerosol_free_freezing: AerosolFreeFreezing = struct.field(
        pytree_node=False, default=AerosolFreeFreezing.LCCNCLIM)
    # The fall speeds of ice sedimentation
    # (``lohmann_2m/sedimentation_melt.py::sedimentation_ice``). ECHAM
    # (mo_cloud_micro_2m.f90::sedimentation_ice) gives each layer one speed,
    # from the mean crystal mass of the ice already in it, and relaxes both
    # that ice and the ice falling in from above with it. Where the layer
    # holds only a trace of ice with no crystals of its own (number at the
    # ``icemin`` floor) or a cover far below ``clc_min``, that speed is set by
    # a vanishing quantity, and the hold-up of a finite incoming flux, which
    # the clear-sky part of the layer then sublimates, follows it: one step of
    # such a column has a gain of 10^3 on its ice and of 7-17 through its
    # cover (#1281).
    #
    # ``sediment_inflow_at_own_speed``: the incoming ice relaxes at the speed
    # of its own mean crystal mass, pxiflux/pxifluxn, and the ice already in
    # the layer at its own: the exact solution for two populations that do
    # not exchange crystals within the step. ECHAM's form is the special case
    # of equal crystals.
    sediment_inflow_at_own_speed: bool = struct.field(
        pytree_node=False, default=False)
    # ``sediment_mean_mass_cover_floor``: the mean crystal mass of the ice in
    # the layer, rho·qi/(picnc·paclc), takes the cover floored at
    # ``clc_min``, the in-cloud convention the scheme uses for the same
    # crystals' radius (mo_cloud_micro_2m.f90:2367) and for every in-cloud
    # conversion of mass (DN/SF #473); ECHAM's sedimentation alone uses the
    # raw cover there. The number bookkeeping of the routine is unchanged.
    sediment_mean_mass_cover_floor: bool = struct.field(
        pytree_node=False, default=False)
    # ``sediment_inflow_speed_held`` (derivative only; read where
    # ``sediment_inflow_at_own_speed`` is False): the value is ECHAM's. Where
    # the ice already in the layer is less than ``sediment_inflow_hold_share``
    # of that ice plus the ice entering it in one step (g*F*dt/dp), the
    # derivative holds the speed at which the incoming ice relaxes. That speed
    # comes from the layer's mean crystal mass rho*q/N, so v ~ q**beta and the
    # hold-up of the incoming flux, F/(rho*v), has a slope of
    # -beta*holdup/q with respect to the layer's ice q. The forward model has
    # that slope only for perturbations smaller than q; a larger one releases
    # the whole hold-up, so where q is a trace beside the inflow (1e-11 to
    # 2e-8 kg/kg against 1e-6 to 5e-5 per step at the #1281 bursts and the
    # census columns, with N at the icemin floor or up to ~700 crystals per
    # m3) the map is a step of the hold-up's size and its local slope
    # (one-step gains of 35-160, Jacobian spectral radii of 24-360) represents
    # no finite perturbation. Held, the hold-up keeps its exact slope with
    # respect to F and the trace keeps the slope of its own decay,
    # q*exp(-a(v(q))); every other layer keeps the exact derivative. False is
    # the exact derivative of ECHAM's form.
    sediment_inflow_speed_held: bool = struct.field(
        pytree_node=False, default=True)
    # Resident share below which ``sediment_inflow_speed_held`` holds the
    # speed. At 1 % it holds every layer whose hold-up set a #1281 burst or a
    # census column's spectral radius (shares 1e-10 to 4.4e-3), and it leaves
    # unchanged the one-step gains of the bursts driven through the crystal
    # number, whose exact slopes the forward model follows over finite
    # perturbations.
    sediment_inflow_hold_share: float = struct.field(
        pytree_node=False, default=0.01)
    # Snow mass mixing ratio [kg/kg] below which the collection rates of
    # ``precip_formation_cold`` (riming of droplets, accretion of crystals:
    # ``cons4*zxsp**0.8125``, mo_cloud_micro_2m.f90 sections 4-5) hold the
    # snow in the derivative; the value is ECHAM's. The collection
    # coefficient has a relative slope 0.8125/zxsp, so for a trace of snow
    # (4e-10 kg/kg below a snow onset in the #1281 events) it is a slope
    # the forward model has only for perturbations of the trace's own size:
    # one-step gains of ~100, and the forward moves 1/100 of the tangent at a
    # 1e-3 relative humidity perturbation. Held below 1e-8 kg/kg the
    # one-step gain is 0.8 and the derivative matches that finite slope;
    # the snow keeps its own derivative everywhere else. 0 disables the hold.
    snow_collection_trace_hold: float = struct.field(
        pytree_node=False, default=1.0e-8)

    # The truncation whose resolution defaults the parameters were built from
    # (metadata for the host's grid check; not read by the scheme). ``None`` is
    # a grid without a spectral truncation.
    defaults_truncation: int | None = struct.field(pytree_node=False, default=63)

    # Width of the droplet floor in the derivative only [m⁻³].
    cdnc_floor_width: float = struct.field(pytree_node=False, default=0.0)

    def __post_init__(self):
        """Normalize ``aerosol_free_freezing`` to its canonical enum member.

        The STORED field is canonical regardless of which door built the
        instance -- ``default()`` OR ``with_field_overrides``'s direct
        ``__class__(**...)`` reconstruction of a Hydra/YAML override (whose
        value arrives as a plain string, e.g. ``"lccnclim"``), the same
        pattern ``VDiffParameters.__post_init__`` already uses for its own
        scheme selector (``surface_layer_scheme``). Without this, a string
        survives into the stored field uncoerced, every ``==`` comparison
        against an ``AerosolFreeFreezing`` member in ``scheme.py``'s section
        6.2 is then always ``False``, and an explicit ``aerosol_free_freezing:
        lccnclim`` override silently falls through to the DEMOTT branch
        instead -- the opposite of what was configured, with no error at
        all (a Codex review on the #1149 PR caught exactly this).
        ``AerosolFreeFreezing(value)`` is a no-op on an already-canonical
        member and raises ``ValueError`` on an unrecognised string rather
        than silently keeping it.
        """
        object.__setattr__(
            self, "aerosol_free_freezing",
            AerosolFreeFreezing(self.aerosol_free_freezing))

    @staticmethod
    def expand_field_overrides(overrides):
        """Expand ``ccraut_lwp_expo`` into the two fields it sets.

        The KK2000 autoconversion rate is ``A * qc**n`` with ``n`` the
        liquid-water exponent (2.47). Integrated over a step it needs two
        numbers derived from that ``n``: ``exm1_1 = n - 1`` and
        ``exp_1 = -1 / (n - 1)`` (``precip.autoconversion_and_accretion``). A
        config that wants to change ``n`` therefore sets
        ``ccraut_lwp_expo``, and both fields follow; setting only one of them would leave the sink
        integral inconsistent with the rate it integrates. Giving the
        exponent together with either derived field is ambiguous and
        raises. Called by
        :func:`~jcm.physics.physics_term.with_field_overrides` before it
        checks the keys.
        """
        overrides = dict(overrides or {})
        if "ccraut_lwp_expo" not in overrides:
            return overrides
        both = {"exm1_1", "exp_1"} & set(overrides)
        if both:
            raise ValueError(
                "ccraut_lwp_expo sets exm1_1 and exp_1 itself; do not also "
                f"give {sorted(both)}.")
        n = float(overrides.pop("ccraut_lwp_expo"))
        if n <= 1.0:
            raise ValueError(
                f"ccraut_lwp_expo must exceed 1 (the sink integral divides "
                f"by n - 1), got {n}.")
        overrides["exm1_1"] = n - 1.0
        overrides["exp_1"] = -1.0 / (n - 1.0)
        return overrides

    @classmethod
    def default(
        cls,
        tmelt: float | None = None,
        grav: float | None = None,
        cthomi: float | None = None,
        cn0s: float = 3e6,
        crhoi: float = 500.0,
        crhosno: float = 100.0,
        # Ice aggregation: ECHAM's generic value (mo_echam_cloud_params.f90).
        # ECHAM-HAM retunes it to 900 for its prognostic-CDNC / AR&G setup
        # (mo_activ.f90, activ_initialize, T63L47, cdnc_min_fixed = 40). That
        # retune belongs with HAM's own aerosol and its insoluble dust mode,
        # which jcm's MAM4-based JAM does not reproduce, so the JAM member
        # keeps the generic 95 until it does (maintainer decision; the JAM
        # retune swept it over 0.5-2 times 95 and kept 95). On one 10-day T63 JAM run, 900 gives an
        # ice water path of 7 g/m² and 95 gives 22.
        ccsaut: float = 95.0,
        # Warm autoconversion, calibrated on the JAM-MAM4 host at
        # cdnc_min_fixed = 10 (jam_aerosol_retune.md, "The v3.1 refit"); it sits
        # on the searched range's upper bound. HAM's own value at that floor is
        # 2.8 (mo_activ.f90). M7 sets its own; a prescribed droplet number takes
        # PRESCRIBED_DROPLET_WARM_RAIN_2M.
        ccraut: float = 30.0,
        ceffmax: float = 150.0,
        ceffmin: float = 10.0,
        ccwmin: float = 1e-7,
        cqtmin: float = 1e-12,
        cvtfall: float | None = None,
        epsec: float = 1e-12,
        # cri: assumed volume-mean radius of ice crystals produced when
        # melting; only enters through the derived crystal mass ``mi``.
        cri: float = 10e-6,
        ri_vol_mean_1: float = 2.166e-9,
        ri_vol_mean_2: float = 4.264e-8,
        alfased_1: float = 63292.4,
        alfased_2: float = 8.78,
        alfased_3: float = 329.75,
        betased_1: float = 0.5727,
        betased_2: float = 0.0954,
        betased_3: float = 0.3091,
        cdnc_min_upper: float = 40.0e6,
        cdnc_min_lower: float = 1.0e6,
        rcd_vol_max: float = 19.0e-6,
        icemin: float = 10.0,
        icemax: float = 1.0e7,
        cirrus_min_ice_radius: float = 1.0e-7,  # [m] ~100 nm coarse-mode aerosol size
        mi0: float = 1.0e-12,
        fall: float = 3.0,
        rhoice: float = 925.0,
        conv_effr2mvr: float = 0.9,
        clc_min: float = 0.01,
        exm1_1: float = 2.47 - 1.0,
        exp_1: float = -1.0 / (2.47 - 1.0),
        ccraut_cdnc_expo: float = -1.79,
        fact_coll_eff: float = 0.09,
        fact_tke: float = 0.7,
        cauloc: float = 3.0,
        clmin: float = 0.0,
        clmax: float = 0.5,
        fact_PK: float = 8.253e-3,
        pow_PK: float = 2.475,
        # [cm^-3] HAM's lower floor for activated droplets (mo_activ.f90). A
        # prescribed droplet number keeps 40 (PRESCRIBED_DROPLET_WARM_RAIN_2M):
        # there the floor sets most of the number, and 10 thins the cloud.
        cdnc_min_fixed: float = 10.0,
        activation_smoothing: float = 1.0e6,  # [1/m^3] smooth-max half-width for the nucleation increment
        n_aer_coarse: float = 0.5,
        immersion_coefficient_dust: float = 32.3,
        immersion_coefficient_bc: float = 2.91e-3,
        # mo_ccnclim.f90 F 71-79 (CCNCLIMCTL namelist defaults).
        ccnclim_fracdusol: float = 0.010,
        ccnclim_fracduai: float = 0.094,
        ccnclim_fracduci: float = 0.229,
        ccnclim_fracbcsol: float = 0.042,
        ccnclim_fracbcinsol: float = 0.0,
        ccnclim_rwetki: float = 1.0,       # [m] Fortran's own "dummy value" (F 73)
        ccnclim_rwetai: float = 2.59e-08,  # [m]
        ccnclim_rwetci: float = 7.97e-08,  # [m]
        nic_cirrus: int = 1,
        ldyn_cdnc_min: bool = False,
        aerosol_free_freezing: AerosolFreeFreezing = AerosolFreeFreezing.LCCNCLIM,
        truncation: int | None = 63,
    ) -> 'CloudParams2M':
        """Return default cloud parameters for the 2-moment scheme.

        ``cvtfall`` is the one parameter here that ECHAM sets per spectral
        truncation: the 2M reads ``sucloud``'s value
        (``mo_cloud_micro_2m.f90`` l.97, 536; ``mo_echam_cloud_params.f90``
        l.198-237), the same ``cvtfall`` the 1M reads. ``truncation`` selects
        it like the 1M's (63, the default and what a build without a grid gets,
        is ECHAM's T63 value 2.5; other truncations interpolate between the
        rows of ``echam_cloud_defaults``, whose ``cvtfall`` is ECHAM's at every
        row, ``None`` is a non-spectral grid, which takes the T63 row with a
        warning). An explicit ``cvtfall`` wins. The remaining
        defaults are not resolution dependent in ECHAM's 2M.
        """
        if cvtfall is None:
            if truncation == 63:
                cvtfall = _T63_CVTFALL
            else:
                from jcm.physics.clouds.echam_cloud_defaults import (
                    echam_cloud_defaults)
                cvtfall = echam_cloud_defaults(truncation)["cvtfall"]
        # Derived helpers — Python/numpy math so default() stays safe to
        # call under any tracing context.
        xsec = 1.0 - epsec
        eps_val = float(np.finfo(np.float32).eps)
        mi_val = 4.0 / 3.0 * cri ** 3 * pi * crhoi
        pirho_rcp_val = 1.0 / (pi * 1000.0)
        cap_val = 2.0 / pi
        cons4_val = 1.0 / (pi * crhosno * cn0s) ** 0.8125

        # Resolve constant-derived defaults here (not in the signature) so
        # they read the live jcm.constants singleton when default() is
        # *called*, honouring a set_constants override applied before model
        # construction.
        if tmelt is None:
            tmelt = c.tmelt
        if grav is None:
            grav = c.grav
        if cthomi is None:
            cthomi = c.tmelt - 35.0

        return cls(
            tmelt=jnp.array(tmelt),
            grav=jnp.array(grav),
            cthomi=jnp.array(cthomi),
            cn0s=jnp.array(cn0s),
            crhoi=jnp.array(crhoi),
            crhosno=jnp.array(crhosno),
            ccsaut=jnp.array(ccsaut),
            ccraut=jnp.array(ccraut),
            ceffmax=jnp.array(ceffmax),
            ceffmin=jnp.array(ceffmin),
            ccwmin=jnp.array(ccwmin),
            cqtmin=jnp.array(cqtmin),
            cvtfall=jnp.array(cvtfall),
            epsec=jnp.array(epsec),
            xsec=jnp.array(xsec),
            eps=jnp.array(eps_val),
            d_epsilon=jnp.array(1.0e-30),
            mi=jnp.array(mi_val),
            ri_vol_mean_1=jnp.array(ri_vol_mean_1),
            ri_vol_mean_2=jnp.array(ri_vol_mean_2),
            alfased_1=jnp.array(alfased_1),
            alfased_2=jnp.array(alfased_2),
            alfased_3=jnp.array(alfased_3),
            betased_1=jnp.array(betased_1),
            betased_2=jnp.array(betased_2),
            betased_3=jnp.array(betased_3),
            cdnc_min_upper=jnp.array(cdnc_min_upper),
            cdnc_min_lower=jnp.array(cdnc_min_lower),
            rcd_vol_max=jnp.array(rcd_vol_max),
            cdnc_min_fixed=jnp.array(cdnc_min_fixed),
            activation_smoothing=jnp.array(activation_smoothing),
            icemin=jnp.array(icemin),
            icemax=jnp.array(icemax),
            cirrus_min_ice_radius=jnp.array(cirrus_min_ice_radius),
            mi0_rcp=jnp.array(1.0 / mi0),
            fall=jnp.array(fall),
            rhoice=jnp.array(rhoice),
            conv_effr2mvr=jnp.array(conv_effr2mvr),
            clc_min=jnp.array(clc_min),
            exm1_1=jnp.array(exm1_1),
            exp_1=jnp.array(exp_1),
            ccraut_cdnc_expo=jnp.array(ccraut_cdnc_expo),
            fact_coll_eff=jnp.array(fact_coll_eff),
            fact_tke=jnp.array(fact_tke),
            cauloc=jnp.array(cauloc),
            clmin=jnp.array(clmin),
            clmax=jnp.array(clmax),
            fact_PK=jnp.array(fact_PK),
            pow_PK=jnp.array(pow_PK),
            pirho_rcp=jnp.array(pirho_rcp_val),
            cap=jnp.array(cap_val),
            cons4=jnp.array(cons4_val),
            n_aer_coarse=jnp.array(n_aer_coarse),
            immersion_coefficient_dust=jnp.array(immersion_coefficient_dust),
            immersion_coefficient_bc=jnp.array(immersion_coefficient_bc),
            ccnclim_fracdusol=jnp.array(ccnclim_fracdusol),
            ccnclim_fracduai=jnp.array(ccnclim_fracduai),
            ccnclim_fracduci=jnp.array(ccnclim_fracduci),
            ccnclim_fracbcsol=jnp.array(ccnclim_fracbcsol),
            ccnclim_fracbcinsol=jnp.array(ccnclim_fracbcinsol),
            ccnclim_rwetki=jnp.array(ccnclim_rwetki),
            ccnclim_rwetai=jnp.array(ccnclim_rwetai),
            ccnclim_rwetci=jnp.array(ccnclim_rwetci),
            nic_cirrus=int(nic_cirrus),
            ldyn_cdnc_min=bool(ldyn_cdnc_min),
            aerosol_free_freezing=aerosol_free_freezing,
            defaults_truncation=truncation,
        )
