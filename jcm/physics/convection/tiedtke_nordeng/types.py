"""Data structures for the Tiedtke-Nordeng convection scheme.

Pure data containers (parameters, per-column state, tendencies and
diagnostics) split out of ``tiedtke_nordeng.py`` so that the scheme
submodules (``updraft``, ``downdraft``, ``flux_tendencies``) can import
them without pulling in the full orchestrator. This module must not
import any other module from this package (no cycles).
"""

import jax
import jax.numpy as jnp
from typing import NamedTuple
from flax import struct
import tree_math


#: Leading coefficient of ECHAM's sub-cloud rain-evaporation profile,
#: ``cevapcu(jk) = 1.93E-6·261·√(10³/(38.3·0.293)·√ceta(jk))·0.5/g``
#: (``iniphy.f90:87-89``). It is the default of
#: ``ConvectionParameters.cevapcu`` and of ``convective_precip_fluxes``'s
#: ``cevapcu_coefficient``, so the two cannot drift apart.
ECHAM_CEVAPCU_COEFFICIENT = 1.93e-6

#: Mass flux [kg m-2 s-1] at or below which a plume (or downdraft) is empty for
#: the derivative of its intensive properties (static energy, humidity,
#: condensate, wind), which are the plume's fluxes over its mass flux: 1e-8 is
#: 1e-5 of the smallest cloud-base flux the closure sets (``cu_mfub1_min`` =
#: 1e-3) and 1e-3 of the 1 % of the base flux below which the ascent test ends
#: the plume (``switches.ASCENT_MIN_FLUX_FRACTION``). The values keep ECHAM's
#: floor ``cmfcmin`` (1e-10); only their derivative is held.
PLUME_FLUX_HOLD = 1.0e-8


#: Fields of :class:`ConvectionParameters` that are static
#: (``pytree_node=False``): the widths of the surrogates that define the
#: derivatives of ECHAM's convective decisions (:mod:`.switches`). The value
#: does not depend on them, so a gradient with respect to one would mean
#: nothing.
SURROGATE_WIDTH_FIELDS = (
    "ascent_condensate_width", "ascent_buoyancy_width",
    "ascent_mass_flux_width", "precip_onset_width",
    "deep_convergence_width", "sub_cloud_supply_width",
    "cloud_base_excess_width",
    "cape_buoyancy_width",
)


@struct.dataclass
class ConvectionParameters:
    """Configuration parameters for Tiedtke-Nordeng convection scheme.

    The numeric fields are differentiable pytree leaves, except the
    surrogate widths (:data:`SURROGATE_WIDTH_FIELDS`), which are static
    (``pytree_node=False``). ECHAM decides by hard comparisons whether a
    column convects, which plume type it carries, where the plume stops and
    where it starts to rain; jcm keeps each decision's value exactly and
    supports surrogate derivatives configured by these fields
    (:mod:`~jcm.physics.convection.tiedtke_nordeng.switches`,
    ``docs/source/design/surrogate_gradients.md``). A width of zero selects
    the reference derivative (the step, with zero derivative across the
    decision).

    The decisions split in two by what the surrogate's slope is bounded by.
    Five are on/off decisions over a whole plume: whether the column
    convects at all (``zlo1``'s sub-cloud moisture supply ``zdqpbl`` and
    cloud-base excess, ``sub_cloud_supply_width`` and
    ``cloud_base_excess_width``, mo_cumastr.f90), deep or shallow
    (``deep_convergence_width``), and whether the updraft continues above a
    level (the condensate test, ``ascent_condensate_width``, and the
    cloud-top buoyancy gate, ``ascent_buoyancy_width``). A logistic of width
    w across such a gate has slope (whole-plume tendency)/(4w); the widths
    that keep the surrogate sharp are far smaller than the change one step
    makes in the gated quantity, so nothing the step controls bounds the
    slope, and a single column can carry a one-step gain of tens to hundreds
    that ignites a multi-step tangent although the forward model is stable
    (``docs/source/design/bounded_multi_step_derivatives.md``). These five
    default to the reference derivative; the surrogate is one static setting
    away for single-step use. The surrogates that stay on by default have a
    slope bounded by construction: ``ascent_mass_flux_width`` acts where the
    plume flux is already about 1 % of its base flux, ``precip_onset_width``
    is about one layer thick so the slope is about the per-level change, and
    ``lfs_interpolation`` blends complete solutions at neighbouring levels.
    ``cloud_base_interpolation`` is a separate static switch: when True,
    derivatives interpolate complete neighboring cloud-base plumes at the dry
    parcel's saturation crossing (off by default, being an interpolant whose
    base-level slope a multi-step tangent amplifies like the gates above).
    The diagnostic LFC/EL window uses ``cape_buoyancy_width``. ECHAM has no CAPE trigger, and neither does
    this scheme: a surface plume convects when ``cubase`` finds a buoyant
    cloud base, the cloud-base moisture budget passes ``cumastr``'s ``zlo1``
    test and the ascents leave ``kctop`` above ``klevm1`` (a cloud base above
    ``klevm1`` passes by itself, its test in ``cuasc`` repeating
    ``cubase``'s; one at ``klevm1`` needs the first interface above it).
    """

    # Entrainment/detrainment parameters
    entrpen: float           # Entrainment rate for penetrative convection (m⁻¹)
    entrscv: float           # Entrainment rate for shallow convection (m⁻¹)
    entrmid: float           # Entrainment rate for mid-level convection (m⁻¹)
    cu_centrmax: float       # Hard cap on the ORGANIZED (Nordeng) fractional
                             # entrainment AND detrainment rates (m⁻¹) — ECHAM
                             # ``centrmax`` (mo_echam_conv_constants.f90), the
                             # same order as ``entrpen`` itself. Both reference
                             # schemes bound these per-metre rates: ECHAM caps
                             # ``zoentr``/``zorgde`` at 3.0e-4 m⁻¹
                             # (mo_cuascent.f90:525,784), CAM ZM at 2.0e-4.
                             # Without it a deep plume entrains/detrains a large
                             # fraction of its mass in a single stretched layer.
    
    # CAPE closure
    tau: float               # CAPE adjustment timescale (s)
    
    # Cloud base mass flux
    cmfcmax: float           # Maximum cloud base mass flux (kg/m²/s)
    cmfcmin: float           # Minimum cloud base mass flux (kg/m²/s)
    
    # Precipitation parameters
    cprcon: float            # Precip conversion coefficient [s²/m²] — ECHAM
                             # mo_echam_conv_constants.f90:127: 2.5e-4 at
                             # T31/T63, 1.5e-4 at T127+. Enters the ascent as
                             # ``plu/(1 + cprcon·Δgeopotential)``.
    cu_dnoprc_ocean: float   # Pressure thickness above cloud base before
                             # precip generation starts, over ocean (Pa)
                             # — ECHAM ``zdnoprc`` ocean default 1.5e4
    cu_dnoprc_land: float    # Same threshold over land (Pa) — ECHAM
                             # ``zdnoprc`` land default 3.0e4 (continental
                             # convection has thicker non-precipitating
                             # cloud-base layer)

    # Evaporation parameters
    cevapcu: float           # Leading coefficient of ECHAM's sub-cloud
                             # rain-evaporation profile ``cevapcu(jk) =
                             # cevapcu·261·√(10³/(38.3·0.293)·√eta)·0.5/g``
                             # (iniphy.f90:87-89), which ``cuflx`` applies as
                             # ``√(rain/cover) − cevapcu(jk)·Δp·(qs − q)``
                             # (mo_cufluxdts.f90:428-430). It scales the whole
                             # level-dependent profile. ECHAM hard-codes
                             # ``1.93E-6`` (``ECHAM_CEVAPCU_COEFFICIENT``,
                             # the default).
    cu_updraft_velocity: float  # Assumed in-cloud updraft speed ``zwu``
                             # (m/s) used to turn the updraft mass flux into
                             # the updraft AREA ``pmfu/(zwu*rhou)`` — ECHAM
                             # ``mo_cufluxdts.f90:166`` (zwu = 2.0). That area
                             # is the sub-cloud rain-evaporation footprint
                             # under the HAM submodel (``updraft_precip_cover``
                             # on ``TiedtkeConvection``) and the convective
                             # washout footprint the JAM wet deposition uses
                             # (jax-gcm#812).

    # Cloud top and closure (mo_echam_conv_constants.f90, ``cmfctop`` 0.2 at
    # T31/T63, 0.23 at T127+; the ``zmfub1`` floor is cumastr's literal).
    cu_cmfctop: float        # Relative mass flux of the cloud-top overshoot
                             # above the level of non-buoyancy (``cmfctop``)
    cu_mfub1_min: float      # Floor on the Nordeng deep cloud-base mass flux
                             # ``zmfub1`` [kg/m²/s] (mo_cumastr.f90:902,
                             # ``0.001``)

    # Downdraft parameters
    cmfdeps: float           # Downdraft mass flux fraction for LFS threshold
    entrdd: float            # Downdraft fractional entrainment rate (m⁻¹)

    # Cloud-base sub-grid buoyancy excess — ECHAM ``cubase``
    # (mo_cuinitialize.f90:291) ``zlift = MAX(cminbuoy, MIN(cmaxbuoy,
    # pthvsig*cbfac))``, then ``MIN(zlift, 1.0)``. This is the thermal
    # excess of the warmest boundary-layer plumes over the grid mean; it is
    # what lets a parcel cross the thin negative-buoyancy layer between its
    # LCL and its LFC. Without it a grid-mean parcel is essentially never
    # buoyant at its own LCL and no column convects.
    cu_cminbuoy: float       # Floor on the excess (K) — ECHAM 0.2
    cu_cmaxbuoy: float       # Ceiling on the excess (K) — ECHAM 1.0
    cu_cbfac: float          # Multiplier on thvsig (-) — ECHAM 1.0
    cu_thvsig: float         # FALLBACK sub-grid σ(θ_v) at the lowest interior
                             # interface (K), used only when the caller supplies
                             # no vdiff diagnostic (column-mode tests,
                             # standalone drivers). The model path takes
                             # ``thv_sigma`` from vdiff's prognostic θ_v
                             # variance — see ``cloud_base_lift``.

    # Mid-level convection trigger — ECHAM ``cubasmc`` (mo_cuascent.f90:593).
    # The SECOND way ECHAM starts a plume: at a level with no surface
    # connection at all, when the environment there is nearly saturated and
    # resolved-scale ascent is lifting it. This is what covers elevated
    # convection above a stable layer, warm-conveyor and frontal ascent, and
    # nocturnal elevated convection over land — everything the deliberately
    # strict surface-parcel ``cubase`` walk is not meant to catch.
    cu_midlev_rh: float      # Environmental RH the candidate level must
                             # exceed (-) — ECHAM's hard-coded 0.90
    cu_midlev_zmin: float    # Minimum height of the candidate layer's TOP
                             # interface above the surface (m) — ECHAM's
                             # ``pgeoh(kk)/grav > 1500``, which keeps the
                             # trigger out of the boundary layer that
                             # ``cubase`` already owns
    cu_midlev_ptop: float    # Pressure floor for the base (Pa) — ECHAM's
                             # ``nmctop``, the 300 hPa level, above which a
                             # mid-level base is not allowed

    # Switches (ECHAM namelist lmfdudv / lmfmid; carried as traced bools so
    # the struct stays a plain tree_math pytree)
    lmfdudv: jnp.ndarray
    cu_lmfmid: jnp.ndarray   # ECHAM ``lmfmid`` (setphys.f90:71, default
                             # .TRUE.): enable the mid-level trigger. Turning
                             # it off is the escape hatch for a dycore that
                             # cannot supply omega — see ``TiedtkeConvection``.

    # Surrogate widths (static). Each is the width of the logistic whose
    # derivative one of ECHAM's hard decisions carries; see ``switches.py``.
    # The ascent test (mo_cuascent.f90:442-451), per factor:
    # The condensate test and the cloud-top buoyancy gate ``zbuo > 0`` are
    # plume on/off gates: the default 0 keeps ECHAM's step with its zero
    # derivative (see the class docstring); a positive width selects the
    # logistic, in kg/kg for the condensate and K for the buoyancy.
    ascent_condensate_width: float = struct.field(
        pytree_node=False, default=0.0)      # condensed vapour [kg/kg]
    ascent_buoyancy_width: float = struct.field(
        pytree_node=False, default=0.0)      # ``zbuo`` [K]
    ascent_mass_flux_width: float = struct.field(
        pytree_node=False, default=2.0e-3)   # ``pmfu/pmfub - 0.01`` [-]
    # The precipitation onset ``zpbase - paphp1 >= zdnoprc``
    # (mo_cuascent.f90:454-455) [Pa].
    precip_onset_width: float = struct.field(
        pytree_node=False, default=2.0e3)
    # The deep/shallow test ``zdqcv > MAX(0, -1.1·pqhfla·g)``
    # (mo_cumastr.f90:571-574), per unit of ``g`` [kg/m²/s].
    # A plume on/off gate: default 0 (see the class docstring). A positive
    # width gives the scheme a humidity derivative of order 1e5 through the
    # lagged dynamics tendency, with the sign of the type change rather than
    # of the humidity response (docs/source/design/surrogate_gradients.md).
    deep_convergence_width: float = struct.field(
        pytree_node=False, default=0.0)
    # Interpolate complete neighboring plumes at the parcel's saturation level
    # for derivatives only. Off by default: the interpolant gives the base
    # level a slope that a multi-step tangent amplifies (see the class
    # docstring); the forward value is exact either way.
    cloud_base_interpolation: bool = struct.field(
        pytree_node=False, default=False)
    # Blend complete closure/ledger calculations across a downdraft start level.
    lfs_interpolation: bool = struct.field(pytree_node=False, default=True)
    # Diagnostic LFC/EL transition, about 0.3 K of virtual-T excess at 300 K.
    cape_buoyancy_width: float = struct.field(
        pytree_node=False, default=0.01)  # m/s²; diagnostic only
    # The ``zlo1`` gate of the cloud-base moisture budget
    # (mo_cumastr.f90:563-566): ``zdqpbl > 0`` per unit of ``g`` [kg/m²/s],
    # and ``zqumqe > zdqmin`` as a fraction of ``zdqmin`` [-]. Plume on/off
    # gates: default 0 (see the class docstring).
    sub_cloud_supply_width: float = struct.field(
        pytree_node=False, default=0.0)
    cloud_base_excess_width: float = struct.field(
        pytree_node=False, default=0.0)

    # Downdraft rain-uptake treatment (jax-gcm#912). ``cumastr`` scales the
    # FIRST ascent's downdraft to the closed cloud-base flux and re-runs
    # ``cuasc`` (mo_cumastr.f90:944-986) rather than re-running the
    # downdraft; ``cuflx`` then floors the column's rain/snow fluxes at
    # zero (mo_cufluxdts.f90:324-325) while ``cudtdq`` still charges the
    # UNFLOORED ``pdmfup + pdmfdp`` to the heat/moisture ledger. Wherever
    # the (stale, first-ascent-based) downdraft takes up more rain than the
    # SECOND ascent actually generates — a deep-to-shallow demotion with
    # its larger entrainment is the case measured in #912 — the floored
    # difference is created as water: the column gains more vapour than the
    # surface precipitation says it lost. ``True`` (the default) is a
    # DELIBERATE DEVIATION from ECHAM: :func:`~.flux_tendencies.
    # convective_precip_fluxes` bounds the downdraft's per-level rain/snow
    # uptake by what is actually available at that point in the column (the
    # running phase-split flux, built from the FINAL ascent's generation),
    # so the floor never has anything to catch, and feeds the SAME bounded
    # uptake to the heat/moisture ledger so the column's water and enthalpy
    # budgets close exactly (``precip_floor_source`` reads ~0). ``False``
    # reproduces ECHAM's own (non-conservative) floor bit-for-bit — kept
    # selectable for an A/B of convective precipitation and the global water
    # budget against the released (ECHAM-faithful) behaviour.
    conservative_downdraft_uptake: bool = struct.field(
        pytree_node=False, default=True)

    # The derivative of the organized-detrainment cap ``zodmax``
    # (mo_cuascent.f90:375-382): ``max((zhcbase − zmse)/znevn · Δp/ρ ·
    # pmfu, 0)``. Near cloud base the plume's moist static energy ``zmse``
    # equals the cloud-base value ``zhcbase`` to within the rounding of two
    # ~3e5 J/kg numbers, and ``znevn = Δgeoh·(zmse − zhhatt)/g`` can be
    # small, so the ratio is set by rounding there and its slope (of order
    # 1/znevn) has no meaning at any finite perturbation: a single step of
    # a T63 tangent was measured to gain a factor 300 in one column through
    # it, while a 1e-3 K perturbation of the forward moves the column by
    # 1/200 of that. ``True`` (the default) keeps ECHAM's value and holds
    # the ratio in the derivative where its numerator is unresolved (below
    # ``organized_detrainment_hold_gap``), so the cap there still scales
    # with the plume flux and layer depth it multiplies; ``False``
    # differentiates the ratio as written everywhere.
    organized_detrainment_cap_derivative: bool = struct.field(
        pytree_node=False, default=True)
    # Relative numerator ``|zhcbase − zmse|/|zhcbase|`` below which the
    # ratio is held: 1e-5 is 3.5 J/kg, the moist static energy a 3.5e-3 K
    # perturbation moves. The bursts the hold is for have numerators of one
    # f32 ulp of 3e5 J/kg (0.03 J/kg, relative 1e-7). Where the numerator
    # is resolved (270-8800 J/kg in deep tropical plumes) the ratio is a
    # physical quantity: holding it there was measured to make the
    # detrained-ice derivative 2.4 times the forward model's own slope, which
    # the exact derivative matches.
    organized_detrainment_hold_gap: float = struct.field(
        pytree_node=False, default=1.0e-5)

    @classmethod
    def default(cls, entrpen=1.0e-4, entrscv=3.0e-3, entrmid=1.0e-4,
                 cu_centrmax=3.0e-4,
                 tau=7200.0, cmfcmax=1.0, cmfcmin=1.0e-10, cprcon=2.5e-4,
                 cu_dnoprc_ocean=1.5e4, cu_dnoprc_land=3.0e4,
                 cevapcu=ECHAM_CEVAPCU_COEFFICIENT, cu_updraft_velocity=2.0,
                 cu_cmfctop=0.2, cu_mfub1_min=1.0e-3,
                 cmfdeps=0.3, entrdd=2.0e-4,
                 cu_cminbuoy=0.2, cu_cmaxbuoy=1.0, cu_cbfac=1.0,
                 cu_thvsig=1.0,
                 cu_midlev_rh=0.90, cu_midlev_zmin=1500.0,
                 cu_midlev_ptop=30_000.0,
                 lmfdudv=True, cu_lmfmid=True,
                 conservative_downdraft_uptake=True,
                 cloud_base_interpolation=False,
                 lfs_interpolation=True,
                 organized_detrainment_cap_derivative=True,
                 organized_detrainment_hold_gap=1.0e-5,
                 **widths) -> 'ConvectionParameters':
        """Return default convection parameters.

        The numeric arguments become array leaves. ``widths`` may set any of
        the static surrogate widths (:data:`SURROGATE_WIDTH_FIELDS`), which
        stay Python floats. ``cloud_base_interpolation`` and
        ``lfs_interpolation`` select neighboring-level derivatives, and
        ``organized_detrainment_cap_derivative`` the derivative of the
        ``zodmax`` cap; all three stay Python bools.
        ``organized_detrainment_hold_gap`` is that derivative's static
        threshold, a Python float.
        """
        unknown = sorted(set(widths) - set(SURROGATE_WIDTH_FIELDS))
        if unknown:
            raise TypeError(
                f"ConvectionParameters.default() got unknown field(s) "
                f"{unknown}; the surrogate widths are "
                f"{list(SURROGATE_WIDTH_FIELDS)}")
        params = cls(
            entrpen=jnp.array(entrpen),
            entrscv=jnp.array(entrscv),
            entrmid=jnp.array(entrmid),
            cu_centrmax=jnp.array(cu_centrmax),
            tau=jnp.array(tau),
            cmfcmax=jnp.array(cmfcmax),
            cmfcmin=jnp.array(cmfcmin),
            cprcon=jnp.array(cprcon),
            cu_dnoprc_ocean=jnp.array(cu_dnoprc_ocean),
            cu_dnoprc_land=jnp.array(cu_dnoprc_land),
            cevapcu=jnp.array(cevapcu),
            cu_updraft_velocity=jnp.array(cu_updraft_velocity),
            cu_cmfctop=jnp.array(cu_cmfctop),
            cu_mfub1_min=jnp.array(cu_mfub1_min),
            cmfdeps=jnp.array(cmfdeps),
            entrdd=jnp.array(entrdd),
            cu_cminbuoy=jnp.array(cu_cminbuoy),
            cu_cmaxbuoy=jnp.array(cu_cmaxbuoy),
            cu_cbfac=jnp.array(cu_cbfac),
            cu_thvsig=jnp.array(cu_thvsig),
            cu_midlev_rh=jnp.array(cu_midlev_rh),
            cu_midlev_zmin=jnp.array(cu_midlev_zmin),
            cu_midlev_ptop=jnp.array(cu_midlev_ptop),
            lmfdudv=jnp.array(lmfdudv),
            cu_lmfmid=jnp.array(cu_lmfmid),
            conservative_downdraft_uptake=bool(conservative_downdraft_uptake),
            cloud_base_interpolation=bool(cloud_base_interpolation),
            lfs_interpolation=bool(lfs_interpolation),
            organized_detrainment_cap_derivative=bool(
                organized_detrainment_cap_derivative),
            organized_detrainment_hold_gap=float(organized_detrainment_hold_gap),
            **{k: float(v) for k, v in widths.items()},
        )
        params.validate()
        return params

    def validate(self):
        """Reject a negative surrogate width (a width is a scale, or zero)."""
        for name in SURROGATE_WIDTH_FIELDS:
            value = getattr(self, name)
            if isinstance(value, jax.Array) or not isinstance(
                    value, (int, float)):
                raise TypeError(
                    f"ConvectionParameters.{name} is a static surrogate "
                    f"width and must be a Python number, got "
                    f"{type(value).__name__}")
            if value < 0:
                raise ValueError(
                    f"ConvectionParameters.{name} must be >= 0, got {value}")


class ConvectionState(NamedTuple):
    """State variables for convection scheme.

    The plume profiles live on HALF levels, as in ECHAM: entry ``k`` is the
    value at the TOP interface of layer ``k`` (``kbase``/``ktop`` are
    interface indices in that sense), and the per-layer ledgers
    (``entrain_up``/``entrain_down``) belong to layer ``k``.
    """
    
    # Updraft properties
    tu: jnp.ndarray          # Updraft temperature (K)
    qu: jnp.ndarray          # Updraft specific humidity (kg/kg)  
    lu: jnp.ndarray          # Updraft liquid water content (kg/kg)
    uu: jnp.ndarray          # Updraft zonal wind (m/s)
    vu: jnp.ndarray          # Updraft meridional wind (m/s)
    
    # Downdraft properties  
    td: jnp.ndarray          # Downdraft temperature (K)
    qd: jnp.ndarray          # Downdraft specific humidity (kg/kg)
    ud: jnp.ndarray          # Downdraft zonal wind (m/s)
    vd: jnp.ndarray          # Downdraft meridional wind (m/s)
    
    # Mass fluxes
    mfu: jnp.ndarray         # Updraft mass flux (kg/m²/s)
    mfd: jnp.ndarray         # Downdraft mass flux (kg/m²/s)
    entr: jnp.ndarray        # Fractional updraft entrainment rate (1/m)

    # Convection diagnostics
    ktype: jnp.ndarray       # Convection type (0=none, 1=deep, 2=shallow, 3=mid)
    kbase: jnp.ndarray       # Cloud base level index
    ktop: jnp.ndarray        # Cloud top level index
    
    # Precipitation
    prate: jnp.ndarray       # Precipitation rate (kg/m²/s)

    # Absolute per-layer entrainment into the updraft / downdraft
    # [kg/m²/s] (ECHAM ``zdmfen + zoentr`` / ``|zdmfen|``) — the ledgers the
    # convective tracer transport reads.
    entrain_up: jnp.ndarray
    entrain_down: jnp.ndarray


class ConvectionTendencies(NamedTuple):
    """Tendencies from convection scheme"""
    
    dtedt: jnp.ndarray       # Temperature tendency (K/s)
    dqdt: jnp.ndarray        # Specific humidity tendency (kg/kg/s)
    dudt: jnp.ndarray        # Zonal wind tendency (m/s²)
    dvdt: jnp.ndarray        # Meridional wind tendency (m/s²)
    
    # Convective fluxes
    qc_conv: jnp.ndarray     # Convective cloud water (kg/kg)
    qi_conv: jnp.ndarray     # Convective cloud ice (kg/kg)
    precip_formation: jnp.ndarray  # Per-layer updraft precip generation
                                   # (ECHAM ``pdmfup``) [kg/m²/s] (nlev,)
    
    # Surface fluxes
    precip_conv: jnp.ndarray # Convective precipitation (kg/m²/s)
    # Total convective precip flux entering each layer from above
    # [kg/m²/s] (nlev,) — the local carrier flux for below-cloud
    # (impaction) aerosol washout.
    precip_flux: jnp.ndarray
    # Column water ``cuflx``'s non-negative floor on the rain/snow fluxes
    # would create where a (stale, first-ascent-scaled) downdraft takes up
    # more rain than the final ascent generates [kg/m²/s] (scalar per
    # column); see ``convective_precip_fluxes``. Reads ~0 with the default
    # ``ConvectionParameters.conservative_downdraft_uptake = True``, which
    # bounds the uptake before the floor runs (#912); with it off this is
    # ECHAM's own created water.
    precip_floor_source: jnp.ndarray

    # Fixed tracer tendencies (qc, qi only)
    dqc_dt: jnp.ndarray      # Cloud water tendency (kg/kg/s)
    dqi_dt: jnp.ndarray      # Cloud ice tendency (kg/kg/s)

    # The aerosol scavenging interface (HAMMOZ ``cuflx_subm``): per-layer
    # fraction of the plume condensate converted to precipitation
    # (``peff``) and fraction of the falling precipitation evaporated
    # (``prevap``), both [-] (nlev,). ``None`` from schemes that do not
    # publish them; the wrapper then publishes zeros.
    precip_efficiency: jnp.ndarray | None = None
    precip_evap_fraction: jnp.ndarray | None = None
    # The snow part of ``precip_conv`` at the surface (``cuflx``'s ``pssfc``;
    # the rest is rain, ``prsfc``) [kg/m²/s] (scalar per column). ``None``
    # from schemes that do not split the phase; the wrapper then publishes
    # zeros.
    precip_conv_snow: jnp.ndarray | None = None


@tree_math.struct
class ConvectionData:
    """Diagnostic outputs from the Tiedtke-Nordeng convection scheme.

    Stored in the diagnostics dict under the ``"convection"`` key (no
    leading underscore — flows to user-facing xarray output as
    ``convection.<field>``). ``cloud_base`` / ``cloud_top`` are the
    updraft's base and top level indices (analogues of ECHAM ``kcbot`` /
    ``kctop``; see ``TiedtkeConvection``) on the
    TOP-FIRST physics level axis — index 0 is the model top, the reverse of
    the saved ``level`` axis — and mean something only where ``ktype > 0``.
    ``cape`` is reserved for a future port and is zero-filled today. ``mass_flux_up``/``down`` and
    ``entrain_up``/``entrain_down`` are populated, exactly as the column
    scheme returns them, for the convective tracer transport (#602, #622):
    the updraft and downdraft fluxes at each
    layer's TOP interface (ECHAM's half-level ``pmfu``/``pmfd``; the
    surface interface carries none — the updraft flux includes cuflx's
    linear-in-pressure sub-cloud taper below cloud base), and the absolute
    per-layer entrainment fluxes; per-layer detrainment follows from plume
    continuity, so it is not stored separately.
    """

    mass_flux_up: jnp.ndarray        # Updraft mass flux [kg/m²/s] (nlev, ncols)
    mass_flux_down: jnp.ndarray      # Downdraft mass flux [kg/m²/s] (nlev, ncols)
    entrain_up: jnp.ndarray          # Updraft entrainment flux per layer
                                     # [kg/m²/s] (nlev, ncols)
    entrain_down: jnp.ndarray        # Downdraft entrainment flux per layer
                                     # [kg/m²/s] (nlev, ncols)
    cloud_base: jnp.ndarray          # Cloud base level index, top-first (ncols,)
    cloud_top: jnp.ndarray           # Cloud top level index, top-first (ncols,)
    cape: jnp.ndarray                # CAPE [J/kg] (ncols,)
    ktype: jnp.ndarray               # Convection type per column (0=off,
                                     # 1=deep, 2=shallow, 3=mid; 4=shallow
                                     # with its liquid mostly below the
                                     # cloud top, set on 2 by the 1M cloud
                                     # scheme as ECHAM ``mo_cloud`` does) —
                                     # read next step by the Sundqvist Sc
                                     # guard (ktype==0) and the radiation
                                     # liquid inhomogeneity (ktype==4) (ncols,)
    precip_conv: jnp.ndarray         # Convective precipitation [kg/m²/s] (ncols,)
    # The snow part of ``precip_conv`` reaching the surface (ECHAM ``ssfc``,
    # the rest is rain, ``rsfc``) [kg/m²/s] (ncols,). The land surface
    # (SLIM's snow bucket) and the surface-exchange contract's rain/snow
    # split read it.
    precip_conv_snow: jnp.ndarray
    precip_flux: jnp.ndarray         # Convective precip flux entering each
                                     # layer from above [kg/m²/s] (nlev, ncols)
    # Column water [kg/m²/s] ``cuflx``'s non-negative floor on the
    # rain/snow fluxes would create where the downdraft's rain uptake
    # exceeds what the final ascent generates. Reads ~0 with the default
    # conservative downdraft-uptake treatment (#912), which bounds the
    # uptake before the floor runs; with ``ConvectionParameters.
    # conservative_downdraft_uptake = False`` (ECHAM's own behaviour) the
    # convective ledger removes ``precip_conv - precip_floor_source`` of
    # water, so a column budget closes as ``E - P + precip_floor_source``.
    # (ncols,)
    precip_floor_source: jnp.ndarray
    qc_conv: jnp.ndarray             # Convective cloud water [kg/kg] (nlev, ncols)
    precip_formation: jnp.ndarray    # Per-layer updraft precip generation
                                     # [kg/m²/s] (nlev, ncols)
    qi_conv: jnp.ndarray             # Convective cloud ice [kg/kg] (nlev, ncols)
    # The convective aerosol scavenging interface (HAMMOZ ``cuflx_subm`` →
    # ``wetdep_interface``), both intensive ratios of the plume's own
    # quantities:
    # ``precip_efficiency`` is the fraction of each layer's plume condensate
    # converted to precipitation there (``peffwat``/``peffice`` of
    # ``prep_wetdep_hydro`` from cuasc's ``pmrateprecip``/``pmwc``, combined
    # over the phases); ``precip_evap_fraction`` is the fraction of the
    # precipitation falling into the layer that evaporates or sublimates in
    # it (``prevap``). [-] (nlev, ncols)
    precip_efficiency: jnp.ndarray
    precip_evap_fraction: jnp.ndarray
    # Convective heating / moistening rates actually applied to the column —
    # the genuine per-level convective tendencies, exactly as
    # ``TiedtkeConvection`` returns them — the thing that balances
    # radiative cooling in an RCE column — exposed as first-class diagnostics so
    # they ride the saved trajectory exactly like ``RadiationData``'s
    # ``sw_heating_rate`` / ``lw_heating_rate``, rather than being recoverable
    # only by re-running the term. ``heating_rate`` mirrors the radiation naming
    # convention ([K/s]); ``moistening_rate`` is its specific-humidity analog.
    heating_rate: jnp.ndarray        # Convective heating rate [K/s] (nlev, ncols)
    moistening_rate: jnp.ndarray     # Convective moistening rate [kg/kg/s] (nlev, ncols)
    # Floating-point views of the plume type and depth. The integer
    # ``ktype``/``cloud_base``/``cloud_top`` above are categorical, so
    # interval-mean output omits them (``ModelPredictions.to_xarray``); these
    # survive time averaging. Each ``*_frequency`` is 1 where the column
    # convected with that ``ktype`` this step and 0 elsewhere, so its interval
    # mean is the type's frequency. ``deep_top_pressure`` /
    # ``deep_base_pressure`` are the interface pressures [Pa] of a deep
    # plume's ``kctop`` (the last interface whose ascent test passed) and
    # ``kcbot``, times the deep indicator: the interval mean divided by the
    # mean ``deep_frequency`` is the frequency-weighted mean deep cloud-top /
    # cloud-base pressure. (ncols,)
    deep_frequency: jnp.ndarray
    shallow_frequency: jnp.ndarray
    midlevel_frequency: jnp.ndarray
    deep_top_pressure: jnp.ndarray
    deep_base_pressure: jnp.ndarray

    @classmethod
    def zeros(cls, nodal_shape, nlev):
        """Construct a zero-filled ``ConvectionData`` for the given grid."""
        return cls(
            mass_flux_up=jnp.zeros((nlev,) + nodal_shape),
            mass_flux_down=jnp.zeros((nlev,) + nodal_shape),
            entrain_up=jnp.zeros((nlev,) + nodal_shape),
            entrain_down=jnp.zeros((nlev,) + nodal_shape),
            cloud_base=jnp.zeros(nodal_shape, dtype=jnp.int32),
            cloud_top=jnp.zeros(nodal_shape, dtype=jnp.int32),
            cape=jnp.zeros(nodal_shape),
            ktype=jnp.zeros(nodal_shape, dtype=jnp.int32),
            precip_conv=jnp.zeros(nodal_shape),
            precip_conv_snow=jnp.zeros(nodal_shape),
            precip_flux=jnp.zeros((nlev,) + nodal_shape),
            precip_floor_source=jnp.zeros(nodal_shape),
            precip_formation=jnp.zeros((nlev,) + nodal_shape),
            qc_conv=jnp.zeros((nlev,) + nodal_shape),
            qi_conv=jnp.zeros((nlev,) + nodal_shape),
            precip_efficiency=jnp.zeros((nlev,) + nodal_shape),
            precip_evap_fraction=jnp.zeros((nlev,) + nodal_shape),
            heating_rate=jnp.zeros((nlev,) + nodal_shape),
            moistening_rate=jnp.zeros((nlev,) + nodal_shape),
            deep_frequency=jnp.zeros(nodal_shape),
            shallow_frequency=jnp.zeros(nodal_shape),
            midlevel_frequency=jnp.zeros(nodal_shape),
            deep_top_pressure=jnp.zeros(nodal_shape),
            deep_base_pressure=jnp.zeros(nodal_shape),
        )


#: CF/units metadata for the :class:`ConvectionData` fields as they appear in
#: the output Dataset — flattened to ``convection.<field>`` keys (#740). Set as
#: ``output_attrs`` on :class:`TiedtkeConvection`. Units are taken verbatim from
#: the field comments above; CF standard names are used only where exact.
CONVECTION_OUTPUT_ATTRS: dict[str, dict[str, str]] = {
    "convection.mass_flux_up": {
        "standard_name": "atmosphere_updraft_convective_mass_flux",
        "units": "kg m-2 s-1", "long_name": "updraft convective mass flux"},
    "convection.mass_flux_down": {
        "standard_name": "atmosphere_downdraft_convective_mass_flux",
        "units": "kg m-2 s-1", "long_name": "downdraft convective mass flux"},
    "convection.entrain_up": {
        "units": "kg m-2 s-1",
        "long_name": "updraft entrainment flux per layer"},
    "convection.entrain_down": {
        "units": "kg m-2 s-1",
        "long_name": "downdraft entrainment flux per layer"},
    "convection.cloud_base": {
        "units": "1",
        "long_name": ("convective cloud base level index on the top-first "
                      "physics axis (0 = model top); valid where ktype > 0")},
    "convection.cloud_top": {
        "units": "1",
        "long_name": ("convective cloud top level index on the top-first "
                      "physics axis (0 = model top); valid where ktype > 0")},
    "convection.cape": {
        "units": "J kg-1",
        "long_name": "convective available potential energy"},
    "convection.ktype": {
        "units": "1",
        "long_name": ("convection type (0=off, 1=deep, 2=shallow, 3=mid, "
                      "4=shallow with liquid below cloud top [1M cloud "
                      "scheme])")},
    "convection.precip_conv": {
        "standard_name": "convective_precipitation_flux",
        "units": "kg m-2 s-1", "long_name": "convective precipitation flux"},
    "convection.precip_conv_snow": {
        "standard_name": "convective_snowfall_flux",
        "units": "kg m-2 s-1",
        "long_name": "snow part of the convective precipitation flux at the surface"},
    "convection.precip_flux": {
        "units": "kg m-2 s-1",
        "long_name": "convective precipitation flux entering each layer"},
    "convection.precip_floor_source": {
        "units": "kg m-2 s-1",
        "long_name": ("column water the convective scheme's non-negative "
                      "precipitation-flux floor would create; ~0 with the "
                      "default conservative downdraft-uptake treatment")},
    "convection.qc_conv": {
        "units": "kg kg-1", "long_name": "convective cloud water mixing ratio"},
    "convection.precip_formation": {
        "units": "kg m-2 s-1",
        "long_name": "per-layer updraft precipitation generation"},
    "convection.qi_conv": {
        "units": "kg kg-1", "long_name": "convective cloud ice mixing ratio"},
    "convection.precip_efficiency": {
        "units": "1",
        "long_name": ("fraction of the updraft condensate converted to "
                      "precipitation in each layer")},
    "convection.precip_evap_fraction": {
        "units": "1",
        "long_name": ("fraction of the convective precipitation entering "
                      "each layer that evaporates or sublimates there")},
    "convection.heating_rate": {
        "standard_name": "tendency_of_air_temperature_due_to_convection",
        "units": "K s-1", "long_name": "convective heating rate"},
    "convection.moistening_rate": {
        "standard_name": "tendency_of_specific_humidity_due_to_convection",
        "units": "kg kg-1 s-1", "long_name": "convective moistening rate"},
    "convection.deep_frequency": {
        "units": "1",
        "long_name": ("deep convection indicator (ktype == 1); its time "
                      "mean is the deep-convection frequency")},
    "convection.shallow_frequency": {
        "units": "1",
        "long_name": ("shallow convection indicator (ktype == 2); its time "
                      "mean is the shallow-convection frequency")},
    "convection.midlevel_frequency": {
        "units": "1",
        "long_name": ("mid-level convection indicator (ktype == 3); its "
                      "time mean is the mid-level-convection frequency")},
    "convection.deep_top_pressure": {
        "units": "Pa",
        "long_name": ("deep-plume cloud-top (kctop) interface pressure times "
                      "the deep indicator; divide its time mean by that of "
                      "deep_frequency for the mean deep cloud-top pressure")},
    "convection.deep_base_pressure": {
        "units": "Pa",
        "long_name": ("deep-plume cloud-base (kcbot) interface pressure times "
                      "the deep indicator; divide its time mean by that of "
                      "deep_frequency for the mean deep cloud-base pressure")},
}
