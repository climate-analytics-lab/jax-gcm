"""Data structures and types for vertical diffusion and boundary layer physics.

This module defines the key data structures used in vertical diffusion
calculations, following the ICON model structure.
"""

import dataclasses
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
import tree_math
from flax import struct

from jcm.physics.surface.echam.ocean import CHARNOCK_ALPHA_DEFAULT


def _tree_math_struct_with_static_fields(cls):
    """``tree_math.struct`` whose ``pytree_node=False`` fields are aux data.

    ``tree_math.struct`` flattens every field into a leaf. A derivative switch
    (``closure_state_derivative_scale``) selects a derivative rule at trace
    time and must be neither a leaf a gradient or an optimiser can see nor a
    tracer under ``jit``, so the fields declared with
    ``flax.struct.field(pytree_node=False)`` are carried as static aux data,
    exactly as flax's own struct dataclasses carry them, while the class keeps
    the ``tree_math`` vector arithmetic over its leaves.
    """
    dataclass_cls = dataclasses.dataclass(cls)
    fields = dataclasses.fields(dataclass_cls)
    leaf_names = tuple(f.name for f in fields if f.metadata.get("pytree_node", True))
    static_names = tuple(f.name for f in fields if not f.metadata.get("pytree_node", True))

    def tree_flatten(self):
        return (tuple(getattr(self, n) for n in leaf_names),
                tuple(getattr(self, n) for n in static_names))

    @classmethod
    def tree_unflatten(klass, aux, children):
        return klass(**dict(zip(leaf_names, children)), **dict(zip(static_names, aux)))

    wrapped = type(cls.__name__, (tree_math.VectorMixin, dataclass_cls), {
        "fields": property(lambda self: dataclasses.fields(self)),
        "asdict": lambda self: {f.name: getattr(self, f.name) for f in dataclasses.fields(self)},
        "astuple": lambda self: tuple(getattr(self, f.name) for f in dataclasses.fields(self)),
        "replace": dataclasses.replace,
        "tree_flatten": tree_flatten,
        "tree_unflatten": tree_unflatten,
        "__module__": cls.__module__,
    })
    return jax.tree_util.register_pytree_node_class(wrapped)


@_tree_math_struct_with_static_fields
class VDiffParameters:
    """Parameters for vertical diffusion scheme."""

    # Implicitness factors. ECHAM's ``cvdifts`` (iniphy.f90:67) is tpfac1; its
    # ``ztpfac2 = 1/cvdifts`` and ``ztpfac3 = 1 - ztpfac2`` (mo_soil.f90:1684,
    # mo_surface_boundary.f90:90) follow from it exactly. The solver works in
    # bb = X̂/tpfac1 units and the surface coupling reads X̂ = tpfac1·bb, so
    # the column budget of the surface fluxes closes to round-off only with
    # tpfac1·tpfac2 = 1: keep the three consistent when overriding one.
    tpfac1: float       # Factor for new timestep (implicit)
    tpfac2: float       # Factor for old timestep (explicit part), 1/tpfac1
    tpfac3: float       # Factor for time interpolation, 1 - tpfac2

    # Turbulence parameters
    totte_min: float    # ECHAM's ``ztkemin = 1e-10`` (vdiff.f90 l.575): the
                         # floor of the post-source TKE (l.841-843) and of the
                         # θ_v variance (l.860, 1311), in m²/s² and K².
    z0m_min: float      # Minimum roughness length

    # The TKE closure (``closure.py``), ECHAM6.3 ``vdiff.f90`` r7492.
    # Mellor-Yamada level-2 constants zh1, zh2, zm1, zm2, zm4 (l.597-601): the
    # neutral stability coefficients zshn = zh1·zh2·√2, zsmn =
    # zshn·zm1·zm2/zm4 and the dissipation constant zsmn³ = 1/zda1 follow
    # from them (l.602-604) and are never stored.
    closure_h1: float
    closure_h2: float
    closure_m1: float
    closure_m2: float
    closure_m4: float
    # ``clam`` (iniphy.f90:59): the asymptotic mixing length λ [m] of
    # Blackadar's formula inside the PBL extension, and the top of Holtslag and
    # Boville's height-dependent λ above it (vdiff.f90 l.805-817).
    mixing_length_asymptote: float
    # ``zchneu`` (l.596): the dynamic PBL height is zchneu·u*/|f| (l.739).
    pbl_dynamic_height_factor: float
    # ``zwstf`` (mo_surface_ocean.f90:301, and the land and ice tiles): the
    # weight of the squared convective velocity in the surface-layer TKE.
    surface_tke_convective_factor: float
    # ECHAM's radiative-convective-equilibrium switch ``lrce``
    # (mo_control.f90:82) as vdiff reads it (vdiff.f90 l.756-760): the PBL
    # extension is the convective level ``ihpblc`` alone, without the
    # dynamic height ``0.3·u*/|f|``, which in a non-rotating or equatorial
    # RCE column sits on the ``zepcor`` floor of |f| and says nothing about
    # the boundary layer. A configuration switch, not a tunable: a bool,
    # False for every 3D configuration, True in the RCE testbed. A tree_math
    # struct has no static fields, so it is a (non-float, hence
    # non-differentiable) leaf the closure selects with ``jnp.where``, the
    # same as ``surface_layer_scheme``.
    lrce: bool

    # Charnock ocean-roughness constant (ECHAM ``mo_physc2::cchar``,
    # ``iniphy.f90::cchar = 0.018``). Removed in jax-gcm#999 because its only
    # candidate consumer, ``ocean.py::compute_ocean_roughness``, sat on
    # ``EchamSurface``'s discarded reference bulk-flux path — a stored field
    # would have been an observationally dead tuning leaf (Codex review, PR
    # #1123). Reintroduced here in jax-gcm#1118 together with its real,
    # live consumer: the water tile's momentum roughness in
    # ``vertical_diffusion.py``'s ``TteTkeVerticalDiffusion.__call__`` is now
    # ``compute_ocean_roughness(prev_u_star_water, cchar=params.cchar)``
    # rather than a fixed 1e-4 m constant, so changing this leaf moves the
    # simulated surface drag/heat/moisture exchange over open water.
    cchar: float

    # Surface types. The tile COUNT is not itself a field (jax-gcm#999,
    # removed along with ``itop``, ECHAM's hard-coded top-level loop bound
    # ``vdiff.f90:606`` that the vectorized JAX solve has no use for): every
    # tile-shaped array's ``nsfc_type`` axis comes from its own shape
    # (``surface_fraction.shape[-1]`` etc, see e.g. ``surface_layer.py``'s
    # ``nsfc_type = temperature_surface.shape[1]``), never from a stored
    # count, so a value here could silently disagree with the arrays it
    # would have described.
    iwtr: int           # Index for water surface
    iice: int           # Index for ice surface
    ilnd: int           # Index for land surface

    # Surface-layer scheme selector (int flag — JAX won't trace strings).
    # 1 = "echam_louis"   (DEFAULT; faithful port of ECHAM6.3's own
    #                      precalc_land/_ocean/_ice stability functions —
    #                      Louis (1979) in both the stable and unstable
    #                      branches (jax-gcm#982); NOT ICON's own
    #                      mo_turbulence_diag::sfc_exchange_coeff, whose
    #                      stable branch is Mauritsen (2007) instead.
    #                      Its per-tile CH·|U|, CE·|U|, CM·|U| drive both the
    #                      surface flux and the implicit damping in the
    #                      ``echam_surface`` term, mirroring ECHAM's single
    #                      surface exchange coefficient.
    # 0 = "businger_dyer" (option; simpler bulk-Ri Businger-Dyer form).
    # See ``surface_layer.py`` for both implementations.
    surface_layer_scheme: int

    # ECHAM-Louis surface-layer scheme tunables (used when
    # ``surface_layer_scheme == SCHEME_ECHAM_LOUIS``). Defaults match
    # ECHAM ``mo_echam_vdiff_params``.
    surface_layer_fsl: float   # mid-surface-layer weighting
                               # (fraction of air; 1-fsl is surface)
    # ECHAM's ``cb`` and ``cc`` (iniphy.f90:61-62), one pair for the surface
    # layer and the interior stability functions alike (vdiff.f90 l.588-591).
    louis_cb: float            # Louis (1979) near-neutrality parameter
    louis_cc: float            # Louis (1979) unstable-branch parameter
    # ECHAM's ``cfreec`` and ``cgam`` (iniphy.f90:65-66): the open-water
    # tile's unstable heat coefficient is the neutral one enhanced by free
    # convection, ``(1 + zcr**cgam)**(1/cgam)`` with
    # ``zcr = cfreec/(C_hn·|U|)·|zbuoy|**(1/3)``
    # (``mo_surface_ocean.f90::precalc_ocean``), not the Louis factor the land
    # and ice tiles use. Differentiable leaves like ``louis_cb``/``louis_cc``.
    free_convection_coefficient: float   # cfreec
    free_convection_exponent: float      # cgam

    # Weight of the interior closure's own dependence on the trajectory state
    # in the derivative, in [0, 1] (static: it selects a derivative rule, it is
    # not a tunable and not a leaf). The closure (buoyancy, shear, Richardson
    # number, mixing length, km/kh and the conductances) is evaluated on the
    # state it then diffuses, and a multi-step tangent through that feedback has
    # a per-step gain above one, so derivatives of a long run grow without
    # bound although the forward model is stable. 0 (the default) differentiates
    # the closure at the frozen trajectory state: its parameters keep their
    # derivative, and the implicit solve and the surface exchange stay
    # differentiated through the live state. Forward values are the same for
    # every setting; 1.0 is the exact derivative.
    closure_state_derivative_scale: float = struct.field(
        pytree_node=False, default=0.0)

    SCHEME_BUSINGER_DYER = 0
    SCHEME_ECHAM_LOUIS = 1
    # Documented string aliases → canonical int flag. Kept as a class
    # attribute (no annotation, so not a dataclass field) so both the
    # ``default()`` door and the Hydra-override door (``runners._build_term``,
    # which reconstructs the class directly) map through the SAME table.
    _SCHEME_ALIASES = {
        "businger_dyer": SCHEME_BUSINGER_DYER,
        "echam_louis": SCHEME_ECHAM_LOUIS,
    }

    @classmethod
    def _normalize_scheme(cls, scheme):
        """Map a string alias to the canonical int flag; pass ints through.

        A traced leaf (under a jit trace, when the struct is unflattened) is
        not a ``str`` and passes through unchanged.
        """
        if isinstance(scheme, str):
            try:
                return cls._SCHEME_ALIASES[scheme]
            except KeyError:
                raise ValueError(
                    f"Unknown surface_layer_scheme {scheme!r}; expected one of "
                    f"{sorted(cls._SCHEME_ALIASES)} or the int constants "
                    f"{cls.SCHEME_BUSINGER_DYER} (Businger-Dyer) / "
                    f"{cls.SCHEME_ECHAM_LOUIS} (ECHAM-Louis)."
                )
        return scheme

    def __post_init__(self):
        """Normalize the scheme selector to its canonical int at construction.

        The STORED field is canonical regardless of which door built the
        instance — ``default()`` OR ``_build_term``'s direct
        ``__class__(**...)`` reconstruction of a Hydra override. The
        ``lax.cond`` dispatch in ``turbulence_coefficients`` then only ever
        compares an int, so the documented ``"businger_dyer"`` /
        ``"echam_louis"`` string aliases select the same branch as the int
        constants (companion fix to echam_1m's autoconversion_scheme, #674).
        """
        object.__setattr__(
            self, "surface_layer_scheme",
            self._normalize_scheme(self.surface_layer_scheme),
        )

    def validate(self):
        """Reject a TKE floor that is not positive, when its value is known.

        The static ``closure_state_derivative_scale`` is always checked to lie
        in [0, 1].

        ``ztkemin`` must be positive: the closure reads a carried TKE of
        exactly 0 as an interface with no previous step (ECHAM's ``lstart``),
        so a floor of 0 would cold-start every floored interface on every
        step, and ``√e`` at the floor would put ``√0``, whose derivative is
        infinite, into the gradient. Called by ``default()``, by both Hydra
        doors (``with_field_overrides``) and by the term's constructor; not
        by ``__post_init__``, which also builds the struct of a gradient or a
        zero tangent, whose ``totte_min`` is legitimately 0. A traced leaf
        carries no value to check and passes through.
        """
        scale = self.closure_state_derivative_scale
        if not 0.0 <= scale <= 1.0:
            raise ValueError(
                f"VDiffParameters.closure_state_derivative_scale = {scale!r} "
                "must lie in [0, 1] (0 freezes the closure's state derivative, "
                "1 keeps it exact).")
        totte_min = self.totte_min
        if isinstance(totte_min, jax.core.Tracer):
            return
        try:
            values = np.asarray(totte_min, dtype=np.float64)
        except (TypeError, ValueError):
            return
        if values.size and not np.all(values > 0.0):
            raise ValueError(
                f"VDiffParameters.totte_min = {totte_min!r}: the TKE floor "
                "(ECHAM's ztkemin = 1e-10 m²/s²) must be positive. A carried "
                "TKE of 0 marks a cold start, and the closure takes √TKE at "
                "the floor.")

    @classmethod
    def default(cls, tpfac1=1.5, tpfac2=None, tpfac3=None,
                 totte_min=1.0e-10, z0m_min=1.0e-5,
                 closure_h1=2.22, closure_h2=0.22, closure_m1=1.24,
                 closure_m2=2.37, closure_m4=3.69,
                 mixing_length_asymptote=150.0,
                 pbl_dynamic_height_factor=0.3,
                 surface_tke_convective_factor=0.2,
                 lrce=False,
                 cchar=CHARNOCK_ALPHA_DEFAULT,
                 iwtr=0, iice=1, ilnd=2,
                 surface_layer_scheme=1,
                 surface_layer_fsl=0.4,
                 louis_cb=5.0, louis_cc=5.0,
                 free_convection_coefficient=1.0e-3,
                 free_convection_exponent=1.25,
                 closure_state_derivative_scale=0.0) -> 'VDiffParameters':
        """Return default vertical diffusion parameters.

        ``surface_layer_scheme`` accepts either the int constant
        (``SCHEME_BUSINGER_DYER`` / ``SCHEME_ECHAM_LOUIS``) or the
        string aliases ``"businger_dyer"`` / ``"echam_louis"`` —
        ``__post_init__`` normalizes either form to the canonical int on
        the constructed instance.

        ``tpfac2``/``tpfac3`` default to ECHAM's ``1/tpfac1`` and
        ``1 - 1/tpfac1``.
        """
        if tpfac2 is None:
            tpfac2 = 1.0 / tpfac1
        if tpfac3 is None:
            tpfac3 = 1.0 - tpfac2
        params = cls(
            tpfac1=jnp.array(tpfac1),
            tpfac2=jnp.array(tpfac2),
            tpfac3=jnp.array(tpfac3),
            totte_min=jnp.array(totte_min),
            z0m_min=jnp.array(z0m_min),
            closure_h1=jnp.array(closure_h1),
            closure_h2=jnp.array(closure_h2),
            closure_m1=jnp.array(closure_m1),
            closure_m2=jnp.array(closure_m2),
            closure_m4=jnp.array(closure_m4),
            mixing_length_asymptote=jnp.array(mixing_length_asymptote),
            pbl_dynamic_height_factor=jnp.array(pbl_dynamic_height_factor),
            surface_tke_convective_factor=jnp.array(surface_tke_convective_factor),
            lrce=bool(lrce),
            cchar=jnp.array(cchar),
            iwtr=iwtr,
            iice=iice,
            ilnd=ilnd,
            surface_layer_scheme=surface_layer_scheme,
            surface_layer_fsl=jnp.array(surface_layer_fsl),
            louis_cb=jnp.array(louis_cb),
            louis_cc=jnp.array(louis_cc),
            free_convection_coefficient=jnp.array(free_convection_coefficient),
            free_convection_exponent=jnp.array(free_convection_exponent),
            closure_state_derivative_scale=float(closure_state_derivative_scale),
        )
        params.validate()
        return params


class VDiffState(NamedTuple):
    """Atmospheric state variables for vertical diffusion."""
    
    # Dynamical variables
    u: jnp.ndarray             # Zonal wind [m/s] (ncol, nlev)
    v: jnp.ndarray             # Meridional wind [m/s] (ncol, nlev)
    temperature: jnp.ndarray    # Temperature [K] (ncol, nlev)
    
    # Moisture variables
    qv: jnp.ndarray            # Water vapor mixing ratio [kg/kg] (ncol, nlev)
    qc: jnp.ndarray            # Cloud water mixing ratio [kg/kg] (ncol, nlev)
    qi: jnp.ndarray            # Cloud ice mixing ratio [kg/kg] (ncol, nlev)
    cloud_fraction: jnp.ndarray  # Cloud cover [-] (ncol, nlev): ECHAM's ``paclc``
                                 # from ``cover``, which weights the saturated
                                 # buoyancy of the interior and of the lowest
                                 # level (``moist_buoyancy.py``). Required: a
                                 # silent clear-sky default would make the
                                 # stability of every cloudy layer dry.

    # Atmospheric structure
    pressure_full: jnp.ndarray      # Full level pressure [Pa] (ncol, nlev)
    pressure_half: jnp.ndarray      # Half level pressure [Pa] (ncol, nlev+1)
    geopotential: jnp.ndarray       # Geopotential [m²/s²] (ncol, nlev)
    
    # Air mass (moist Δp/g — the single mass measure for every matrix row,
    # matching ECHAM's zqdp; jcm humidity/tracers are per moist mass).
    air_mass: jnp.ndarray          # Moist air mass [kg/m²] (ncol, nlev)
    
    # Surface properties
    surface_temperature: jnp.ndarray  # Surface temperature [K] (ncol, nsfc_type)
    surface_fraction: jnp.ndarray     # Surface type fraction [-] (ncol, nsfc_type)
    roughness_length: jnp.ndarray     # Momentum roughness z0m [m] (ncol, nsfc_type)
    roughness_heat: jnp.ndarray       # Heat roughness z0h [m] (ncol, nsfc_type) —
                                      # tile-specific. ECHAM uses
                                      # ``exp(2 - 86.276·z0^0.375)`` over open
                                      # water, ``z0`` over ice, and the
                                      # JSBACH ``paz0lh`` over land.
    surface_wetness: jnp.ndarray      # Effective surface saturation [-]
                                      # (ncol, nsfc_type). 1.0 means fully
                                      # saturated (open water / ice); over
                                      # land it's the JSBACH ``cair`` /
                                      # ``csat``-style fraction derived from
                                      # the boundary soil moisture.
    
    # Geometric heights
    height_full: jnp.ndarray       # Full level height [m] (ncol, nlev)
    height_half: jnp.ndarray       # Half level height [m] (ncol, nlev+1)
    
    # Turbulence variables, on interfaces as ECHAM keeps them (``closure.py``):
    # column ``k`` is the interface BELOW full level ``k`` (between levels
    # ``k`` and ``k + 1``), the last column the surface-layer value. A value of
    # exactly 0 marks an interface with no previous step (a cold start), which
    # the closure treats as ECHAM's ``lstart`` does.
    tke: jnp.ndarray              # Turbulent kinetic energy [m²/s²] (ncol, nlev)
    thv_variance: jnp.ndarray     # Variance of theta_v [K²] (ncol, nlev)
    
    # Ocean surface velocities (for momentum exchange)
    ocean_u: jnp.ndarray          # Ocean u-velocity [m/s] (ncol,)
    ocean_v: jnp.ndarray          # Ocean v-velocity [m/s] (ncol,)

    # Fraction of each tile's POTENTIAL evaporation that sublimates [-]
    # (ncol, nsfc_type): 1 over sea ice (ECHAM ``ahfli = als·evap``), the
    # snow-cover fraction over land (JSBACH ``alv·E + (als−alv)·snow_fract·
    # E_pot``), 0 over open water. Sets only the latent heat attached to the
    # surface moisture flux; the moisture flux itself does not depend on it.
    surface_sublimation_fraction: jnp.ndarray = None

    # JSBACH's humidity factors per tile (ncol, nsfc_type): the moisture flux
    # is ρ·C·(csat·q_s − cair·q̂_K) (mo_soil.f90:1900-1902) and the
    # surface-layer humidity ``csat·q_s + (1 − cair)·q_a`` (precalc_land
    # 200-232). 1 over water and ice; ``None`` takes ``surface_wetness`` for
    # both, the special case cair = csat.
    surface_cair: jnp.ndarray = None
    surface_csat: jnp.ndarray = None

    # The previous step's grid-mean friction velocity [m/s] (ncol,), ECHAM's
    # ``ustarm`` from the surface call of the step before, which sets the
    # dynamic PBL height (vdiff.f90 l.732-739). ``None``, or a value <= 0 (no
    # previous step), is ECHAM's ``lstart`` value of 1 m/s (l.723).
    friction_velocity: jnp.ndarray = None
    # Coriolis parameter f = 2Ω·sin(φ) [1/s] (ncol,), ECHAM's ``coriol_2d``.
    # ``None`` is f = 0, which the dynamic PBL height floors at ECHAM's
    # ``zepcor`` like any equatorial column.
    coriolis: jnp.ndarray = None


class InterfaceConductances(NamedTuple):
    """Exchange of the implicit solve per interface, ``g·ρ·K/Δz`` [Pa/s].

    ECHAM's ``zcfm``, ``zcfh``, ``zcdum``, ``zcthv`` (vdiff.f90 l.852-856)
    without their ``cvdifts·Δt`` factor, which the solver applies (see
    ``closure.py``). ``momentum``/``heat`` are the interior interfaces
    (ncol, nlev − 1), column ``k`` between full levels ``k`` and ``k + 1``;
    ``tke``/``thv`` are the TKE and θ_v-variance transport coefficients of
    every interface row (ncol, nlev), the last the surface layer's
    (``cdum``/``cduh``, l.1099-1101).
    """

    momentum: jnp.ndarray
    heat: jnp.ndarray
    tke: jnp.ndarray
    thv: jnp.ndarray


class SlimColumnInputs(NamedTuple):
    """The SLIM land column under the land tile (``land_model: slim``).

    With these the land tile's surface is SLIM's top soil layer: its balance
    sees the eliminated soil column (:func:`~jcm.physics.surface.slim.
    slim_land.eliminate_soil_column`), the evaporation factor is formed with
    the step's own exchange velocity, the melt is SLIM's and the column is
    completed after the solve (:func:`~.matrix_solver.couple_surface_tiles`).
    Profiles are ``(NSOIL, ncol)`` (or ``(NSOIL,)`` for the grid), the rest
    ``(ncol,)``.
    """

    soil_temperature: jnp.ndarray       # step-start soil temperatures [K]
    soil_ice: jnp.ndarray               # frozen thermodynamic water [kg/m2]
    heat_capacity: jnp.ndarray          # cv per layer [J m-3 K-1]
    interface_conductivity: jnp.ndarray  # tkh below each layer [W m-1 K-1] (NSOIL-1, ncol)
    depth: jnp.ndarray                  # layer depths z (NSOIL,) [m, negative down]
    thickness: jnp.ndarray              # layer thicknesses dz (NSOIL,) [m]
    max_water: jnp.ndarray              # thermodynamic water per layer (NSOIL,) [kg/m2]
    snow: jnp.ndarray                   # snow bucket [kg/m2]
    glacier: jnp.ndarray                # glacier indicator [1]
    beta_effective: jnp.ndarray         # snow_on + (1 - snow_on)·β [1]
    snow_on: jnp.ndarray                # snow (or glacier) indicator [1]
    evaporative_resistance: jnp.ndarray  # r_evap [s/m]
    available_water: jnp.ndarray        # W + S [kg/m2] (inf on glaciers)
    params: object                      # SlimParameters


class SlimColumnOutputs(NamedTuple):
    """The SLIM column after the solve (``(ncol,)`` unless noted)."""

    soil_temperature: jnp.ndarray       # (NSOIL, ncol) [K], after phase change
    soil_ice: jnp.ndarray               # (NSOIL, ncol) [kg/m2]
    snow_melt: jnp.ndarray              # [kg m-2 s-1]
    melt_heat_flux: jnp.ndarray         # L_f·melt [W/m2]
    phase_change_heat_flux: jnp.ndarray  # soil freezing heat release [W/m2]
    soil_heat_flux: jnp.ndarray         # conduction from layer 1 into the column [W/m2]
    evaporation_factor: jnp.ndarray     # the cair = csat used [1]


class LandBalanceInputs(NamedTuple):
    """Per-column inputs of the land skin energy balance (all ``(ncol,)``).

    The land tile (index 2) of :class:`SurfaceTiles` is then not prescribed:
    its skin temperature is solved with the lowest level by
    :func:`jcm.physics.surface.echam.jsbach_land.update_surfacetemp`. Its
    snow-covered share (``pfracsu``) is the tile's ``sublimation_fraction``,
    the one value both the balance and the reported latent heat read.
    """

    temperature: jnp.ndarray          # step-start skin temperature [K]
    soil_temperature: jnp.ndarray     # prescribed soil temperature below [K]
    saturation_slope: jnp.ndarray     # dq_s/dT at the skin [1/K]
    net_shortwave: jnp.ndarray        # SW absorbed by the land [W/m2]
    longwave_down: jnp.ndarray        # downward LW at the surface [W/m2]
    emissivity: jnp.ndarray           # land emissivity [1]
    heat_capacity: jnp.ndarray        # skin-layer capacity C_s [J/m2/K]
    conductance: jnp.ndarray          # conductance to the soil Λ [W/m2/K]
    melt_capped: jnp.ndarray          # bool: snow/glacier holds T <= tmelt
    params: object                    # JsbachLandParameters (melt-cap width)
    # SLIM's column (land_model: slim). When given, it replaces the JSBACH
    # top layer: heat_capacity, conductance, soil_temperature and melt_capped
    # are not read.
    slim: SlimColumnInputs = None


class SurfaceTiles(NamedTuple):
    """The surface as the implicit solve sees it, per tile (ncol, nsfc_type).

    Heat and moisture couple tile by tile through ECHAM's Richtmyer–Morton
    relations (``richtmyer_land/_ocean/_ice`` then ``blend_zq_zt``); see
    :func:`~.matrix_solver.vertical_diffusion_step`.
    """

    fraction: jnp.ndarray              # tile fraction [1], sums to 1
    exchange_heat: jnp.ndarray         # C_h·|U| [m/s]
    exchange_moisture: jnp.ndarray     # C_q·|U| [m/s]
    cair: jnp.ndarray                  # humidity factors [1]
    csat: jnp.ndarray
    temperature: jnp.ndarray           # surface temperature [K]
    saturation_humidity: jnp.ndarray   # q_s(T_s) [kg/kg]
    sublimation_fraction: jnp.ndarray  # sublimating share of E_pot [1]
    land: LandBalanceInputs = None     # None: the land tile is prescribed too


class LandBalanceOutputs(NamedTuple):
    """The land tile's balance after the solve (all ``(ncol,)``, W/m2 unless noted).

    ``energy_residual = net_radiation − sensible − latent``. With a prognostic
    skin it equals ``ground + melt + storage`` to round-off: ``melt`` is the
    energy a snow- or glacier-covered surface held at the melting point does
    not take up (prescribed snow has no mass to melt). With a prescribed skin
    the budget is open: ``ground``, ``melt`` and ``storage`` are 0 and the
    residual is the heat the prescription supplies or removes.
    """

    temperature: jnp.ndarray            # new skin temperature [K]
    ground_heat_flux: jnp.ndarray       # Λ·(T_new − T_soil), into the ground
    net_radiation: jnp.ndarray          # SW + εLW↓ − εσT⁴ (linearised, implicit T)
    sensible_heat_flux: jnp.ndarray     # land tile, positive up
    latent_heat_flux: jnp.ndarray       # land tile, positive up
    evaporation: jnp.ndarray            # land tile [kg/m2/s], positive up
    heat_storage: jnp.ndarray           # C_s·(T_new − T_old)/Δt
    melt_heat_flux: jnp.ndarray         # energy into melt at a capped surface
    energy_residual: jnp.ndarray        # Rn − SH − LH
    slim: SlimColumnOutputs = None      # the SLIM column (land_model: slim)



class VDiffTendencies(NamedTuple):
    """Tendencies computed by vertical diffusion."""
    
    # Momentum tendencies
    u_tendency: jnp.ndarray        # du/dt [m/s²] (ncol, nlev)
    v_tendency: jnp.ndarray        # dv/dt [m/s²] (ncol, nlev)
    
    # Thermodynamic tendencies
    temperature_tendency: jnp.ndarray  # dT/dt [K/s] (ncol, nlev)
    heating_rate: jnp.ndarray         # Heating rate [W/m²] (ncol, nlev)
    
    # Moisture tendencies
    qv_tendency: jnp.ndarray       # dqv/dt [kg/kg/s] (ncol, nlev)
    qc_tendency: jnp.ndarray       # dqc/dt [kg/kg/s] (ncol, nlev)
    qi_tendency: jnp.ndarray       # dqi/dt [kg/kg/s] (ncol, nlev)
    
    # Turbulence tendencies, on the interface rows of VDiffState.tke
    tke_tendency: jnp.ndarray      # dTKE/dt [m²/s³] (ncol, nlev)
    thv_var_tendency: jnp.ndarray  # d(theta_v_var)/dt [K²/s] (ncol, nlev)
    


class VDiffSurfaceFluxes(NamedTuple):
    """Surface fluxes delivered by the implicit surface-coupled column solve.

    Diagnosed from the *implicit solution* at the bottom level (the ECHAM
    ``mo_surface_ocean.f90:620-634`` identity): each flux equals the exchange
    term inside the solved bottom row, so the reported flux is exactly what
    the column received — ``Σ_k dm_k·dX_k/dt == flux`` by construction
    (ECHAM's ``pev_vdiff`` identity, ``vdiff.f90:1544-1551``).
    """

    evaporation: jnp.ndarray     # E [kg/m²/s] (ncol,), positive up (into column)
    sensible_heat: jnp.ndarray   # SH [W/m²] (ncol,), positive up (into column)
    latent_heat: jnp.ndarray     # LH = Σ_t f_t·L_t·E_t [W/m²] (ncol,)
    # SH with the dry-air heat capacity (SH minus the vapour enthalpy
    # (cpv - cpd)·T_s·E, per tile); the CMIP ``hfss`` definition.
    sensible_heat_dry: jnp.ndarray   # [W/m²] (ncol,), positive up
    # Downward momentum flux INTO the surface (positive with the wind);
    # the delivered column momentum change is its negative (verified
    # against the column-integrated tendency; see
    # matrix_solver._momentum_stress). Matches the #754
    # surface-exchange contract sign as-is.
    stress_u: jnp.ndarray        # τ_u into the surface [N/m²] (ncol,)
    stress_v: jnp.ndarray        # τ_v into the surface [N/m²] (ncol,)
    # Each tile's own sensible / latent flux [W/m²] (ncol, nsfc_type), positive
    # up: what a prognostic tile temperature (the ice tile's ``s_sicetemp``)
    # balances against. ``None`` for the zero-flux boundary.
    sensible_heat_tile: jnp.ndarray = None
    latent_heat_tile: jnp.ndarray = None

    @classmethod
    def zeros(cls, ncol):
        z = jnp.zeros(ncol)
        return cls(evaporation=z, sensible_heat=z, latent_heat=z,
                   sensible_heat_dry=z,
                   stress_u=z, stress_v=z)


class VDiffDiagnostics(NamedTuple):
    """Diagnostic variables from vertical diffusion."""

    # Exchange coefficients K = zsm·√e, zsh·√e of the interfaces (ncol, nlev):
    # column k is the interface below full level k, as VDiffState.tke; the
    # last column (the surface, whose exchange is surface_exchange_*) is 0.
    exchange_coeff_momentum: jnp.ndarray  # Momentum exchange coeff [m²/s]
    exchange_coeff_heat: jnp.ndarray      # Heat exchange coeff [m²/s]
    exchange_coeff_moisture: jnp.ndarray  # Moisture exchange coeff [m²/s] (= heat)

    # Surface exchange coefficients (exchange velocities CH·|U|, CE·|U|, CM·|U|
    # in m/s — multiply by air density for a bulk-aerodynamic flux factor).
    surface_exchange_heat: jnp.ndarray     # Surface heat exchange [m/s] (ncol, nsfc_type)
    surface_exchange_moisture: jnp.ndarray  # Surface moisture exchange [m/s] (ncol, nsfc_type)
    surface_exchange_momentum: jnp.ndarray  # Surface momentum exchange [m/s] (ncol, nsfc_type)

    # Boundary layer diagnostics
    boundary_layer_height: jnp.ndarray    # PBL extension zghabl/g [m] (ncol,)
    # ECHAM's ``ihpbl``, the full level the height above was taken at, as an
    # int32 index on the top-first physics axis (0 = model top, nlev-1 =
    # lowest level). Carried beside the height because the height cannot be
    # turned back into a level by a consumer: it is a geopotential above the
    # SURFACE, while ``height_full`` is above sea level. And it is NOT the
    # level the height resolves to whenever the cap binds: ``zghabl`` is
    # ``MIN(50000, pgeom1(ihpbl))`` (``closure.PBL_GEOPOTENTIAL_CAP``, ECHAM
    # ``vdiff.f90`` l.761) because that geopotential only feeds the
    # convective velocity scale, while ``ihpbl`` itself is unclipped -- ECHAM
    # clips the length scale, not its own diagnosis of where the layer ends.
    boundary_layer_level: jnp.ndarray     # ihpbl, top-first, int32 (ncol,)
    friction_velocity: jnp.ndarray        # u* [m/s] (ncol,), grid-mean
                                           # (fraction-weighted across tiles)
    convective_velocity: jnp.ndarray      # w* [m/s] (ncol,)
    # Per-tile friction velocity [m/s] (ncol, nsfc_type): the SAME
    # construction as ``friction_velocity`` above but from each tile's own
    # (unweighted) ``surface_exchange_momentum``, so a coastal cell's
    # land/ice stress cannot contaminate the open-water value. Carried
    # forward (``VerticalDiffusionData.surface_friction_velocity_tile``) so
    # next step's water-tile Charnock roughness
    # (``ocean.py::compute_ocean_roughness``, jax-gcm#1118) reads the
    # water tile's own u*, not the grid-mean blend.
    surface_friction_velocity_tile: jnp.ndarray

    # Grid-mean 10 m wind speed, the reference height every surface-flux
    # parameterization (sea salt, DMS) is calibrated to.
    wind_10m: jnp.ndarray                 # |U(10 m)| [m/s] (ncol,)
    # Its eastward/northward components (ECHAM ``u10``/``v10``) and the
    # per-tile 10 m wind the grid means are the fraction-weighted sums of.
    wind_10m_u: jnp.ndarray               # u(10 m) [m/s] (ncol,)
    wind_10m_v: jnp.ndarray               # v(10 m) [m/s] (ncol,)
    wind_10m_reduction: jnp.ndarray       # sum_t f_t zred_t [-] (ncol,)
    heat_2m_reduction: jnp.ndarray        # heat-profile factor [-] (ncol, nsfc_type)
    wind_10m_tile: jnp.ndarray            # |U(10 m)| per tile [m/s] (ncol, nsfc_type)
    wind_10m_u_tile: jnp.ndarray          # u(10 m) per tile [m/s] (ncol, nsfc_type)
    wind_10m_v_tile: jnp.ndarray          # v(10 m) per tile [m/s] (ncol, nsfc_type)
    # Open-water 10 m wind speed RELATIVE to the ocean surface current
    # (ECHAM ``wind10w``, ``mo_surface_ocean.f90::postproc_ocean`` l.711-713:
    # ``pwind10w = zred·sqrt((pum1−pocu)² + (pvm1−pocv)²)``), the quantity
    # ECHAM-MPIOM actually exchanges with the ocean (``collect.f90`` l.98-107,
    # jax-gcm#915). Distinct from ``wind_10m_tile[:, 0]`` (the water tile's
    # *absolute* 10 m speed, ``zred·|U_low|``): the two agree only when the
    # current is zero. Water-tile-only by construction (``postproc_ocean``
    # runs under the water mask); zero current reduces it to
    # ``wind_10m_tile[:, 0]`` exactly.
    wind_10m_current_relative: jnp.ndarray  # wind10w [m/s] (ncol,)

    # Richardson number zri of the interior interfaces [-] (ncol, nlev - 1)
    richardson_number: jnp.ndarray

    # Mixing length zmix of the interior interfaces [m] (ncol, nlev - 1)
    mixing_length: jnp.ndarray

    # Energy dissipation
    kinetic_energy_dissipation: jnp.ndarray  # KE dissipation [W/m²] (ncol,)

    # Delivered surface fluxes from the implicit surface-coupled solve
    # (filled by ``vertical_diffusion_column`` after the matrix step; zero
    # when the solve runs with the interior-only, zero-flux bottom BC).
    surface_fluxes: 'VDiffSurfaceFluxes' = None
    # The land tile's energy balance (``None`` when the land is prescribed).
    land_balance: 'LandBalanceOutputs' = None


class VDiffMatrixSystem(NamedTuple):
    """Tridiagonal matrix system for vertical diffusion solver."""
    
    # Coefficient matrices for different variable types
    # Shape: (ncol, nlev, 3, nmatrix) where 3 = [sub, diag, super]
    matrix_coeffs: jnp.ndarray
    
    # Bottom row matrices for surface boundary conditions
    # Shape: (ncol, 3, nsfc_type, nvar_surface)
    matrix_bottom: jnp.ndarray
    
    # Right-hand side vectors
    # Shape: (ncol, nlev, nvar_total)
    rhs_vectors: jnp.ndarray
    
    # Surface RHS vectors
    # Shape: (ncol, nsfc_type, nvar_surface)
    rhs_surface: jnp.ndarray
    
    # Matrix indices for different variable types
    # These map variables to their matrix type
    variable_to_matrix: jnp.ndarray
    
    # Variable indices
    iu: int = 0      # u-wind index
    iv: int = 1      # v-wind index
    ih: int = 2      # heat index
    iqv: int = 3     # moisture index
    iqc: int = 4     # cloud water index
    iqi: int = 5     # cloud ice index
    itke: int = 6    # TKE index
    ithv: int = 7    # theta_v variance index
    
    # Matrix type indices
    imu: int = 0     # momentum matrix
    imh: int = 1     # heat matrix
    imqv: int = 2    # moisture matrix
    imqc: int = 3    # cloud water matrix
    imtke: int = 4   # TKE matrix
    imthv: int = 5   # theta_v variance matrix


@tree_math.struct
class VerticalDiffusionData:
    """Diagnostics produced by the TTE-TKE vertical-diffusion term.

    Lives next to :class:`VDiffParameters` so the TTE-TKE scheme owns
    one self-contained type module.
    """

    # The interface fields below (km, kh, tke, thv_variance) are laid out as
    # ECHAM's vdiff keeps them: row k is the interface BELOW full level k
    # (between levels k and k + 1, ECHAM's ``jk = k + 1``) and the last row is
    # the surface layer. A consumer that reads row k "at level k" reads what
    # ECHAM's own consumers of ``ptkem1(jl,jk)`` read. See
    # docs/source/design/tte_tke_closure.md.
    #
    # Exchange coefficients K = zsm·√e, zsh·√e of the interior interfaces;
    # the last row (the surface, whose exchange is surface_exchange_*) is 0.
    km: jnp.ndarray                  # Momentum exchange coeff [m²/s] (nlev, ncols)
    kh: jnp.ndarray                  # Heat exchange coeff [m²/s] (nlev, ncols)

    # Surface exchange coefficients (per surface type)
    surface_exchange_heat: jnp.ndarray      # Surface heat exchange [m²/s] (ncols, nsfc_type)
    surface_exchange_moisture: jnp.ndarray  # Surface moisture exchange [m²/s] (ncols, nsfc_type)
    surface_exchange_momentum: jnp.ndarray  # Surface momentum exchange [m²/s] (ncols, nsfc_type)

    # Turbulent kinetic energy (ECHAM ``ptkem1``); the last row is the
    # surface-layer value ``tkevn``.
    tke: jnp.ndarray                 # TKE [m²/s²] (nlev, ncols)

    # Variance of virtual potential temperature. PROGNOSTIC — carried from
    # step to step exactly like TKE (ECHAM ``pthvvar``), because its budget
    # is a slow balance of production against dissipation and restarting it
    # from zero each step would leave it permanently near its floor.
    thv_variance: jnp.ndarray        # σ²(θ_v) [K²] (nlev, ncols)

    # Sub-grid σ(θ_v) of the lowest interior interface (between the two
    # lowest full levels) — ECHAM ``pthvsig = SQRT(pthvvar(klev-1))``
    # (vdiff.f90:1338). This is the thermal excess of the warmest
    # boundary-layer plumes over the grid mean, and it is what sets the
    # convective trigger's ``zlift``.
    thv_sigma: jnp.ndarray           # σ(θ_v) at klev-1 [K] (ncols,)

    # Moisture tendency profile applied by this step's vdiff solve
    # (interior mixing + the surface-evaporation bottom boundary row).
    # This is the same-step ECHAM ``pqte``-at-``cucall``-time analog that
    # the Tiedtke zdqpbl closure integrates over the sub-cloud layer —
    # available because the term ordering now runs vdiff BEFORE
    # convection, matching ECHAM ``physc``.
    qv_tendency: jnp.ndarray         # dqv/dt [kg/kg/s] (nlev, ncols)

    # Boundary layer diagnostics
    pbl_height: jnp.ndarray          # PBL extension zghabl/g [m] (ncols,)
    # The level ``pbl_height`` was diagnosed at (ECHAM ``ihpbl``), an int32
    # index on the top-first physics axis -- see
    # VDiffDiagnostics.boundary_layer_level for why it is published beside
    # the height. Consumers that pick a source layer from the boundary layer
    # (a convection scheme's parcel) read this, not a level recomputed from
    # the capped height. (ncols,)
    pbl_level: jnp.ndarray
    surface_friction_velocity: jnp.ndarray  # u* [m/s] (ncols,), grid-mean
    monin_obukhov_length: jnp.ndarray       # L [m] (ncols,)
    # Per-tile friction velocity [m/s] (ncols, nsfc_type) — see
    # VDiffDiagnostics.surface_friction_velocity_tile. Carried step to step
    # so the water tile's Charnock roughness update
    # (``vertical_diffusion.py``, jax-gcm#1118) reads THIS step's exchange
    # coefficients using the PREVIOUS step's water-tile u*: the roughness
    # must be known before the exchange coefficients that are themselves the
    # input to computing a fresh u*, so the update is a one-step-lagged
    # fixed point (standard practice; ECHAM's own ``update_z0_ocean`` has
    # the same structural lag — see that function's docstring).
    surface_friction_velocity_tile: jnp.ndarray

    # Diagnosed 10 m wind speed (ECHAM ``vphysc%velo10m``): the reference
    # height the surface-flux emission schemes are calibrated to.
    wind_10m: jnp.ndarray            # |U(10 m)| [m/s] (ncols,)
    # The same 10 m wind as a vector (ECHAM ``u10``/``v10``) and per tile
    # (0 = water, 1 = sea ice, 2 = land), with the tile fractions it was
    # weighted by: ``sum(surface_fraction * wind_10m_u_tile, -1) ==
    # wind_10m_u`` (and likewise for v and the speed). From the step-start
    # lowest-level wind, as ECHAM's u10 (``update_surface`` gets ``pum1``);
    # the surface-exchange contract publishes these.
    wind_10m_u: jnp.ndarray          # u(10 m) [m/s] (ncols,)
    wind_10m_v: jnp.ndarray          # v(10 m) [m/s] (ncols,)
    # The grid-mean reduction factor itself, sum_t f_t zred_t, so a
    # consumer can apply the same surface-layer profile to a lowest-level
    # wind at another time (the AeroCom uas/vas use the post-physics wind).
    wind_10m_reduction: jnp.ndarray  # [-] (ncols,)
    heat_2m_reduction: jnp.ndarray   # heat-profile factor [-] (ncols, nsfc_type)
    wind_10m_tile: jnp.ndarray       # |U(10 m)| per tile [m/s] (ncols, nsfc_type)
    wind_10m_u_tile: jnp.ndarray     # u(10 m) per tile [m/s] (ncols, nsfc_type)
    wind_10m_v_tile: jnp.ndarray     # v(10 m) per tile [m/s] (ncols, nsfc_type)
    # Open-water 10 m wind speed relative to the ocean surface current
    # (ECHAM ``wind10w``) — see VDiffDiagnostics.wind_10m_current_relative.
    wind_10m_current_relative: jnp.ndarray  # wind10w [m/s] (ncols,)
    surface_fraction: jnp.ndarray    # tile fractions [-] (ncols, nsfc_type)

    # Grid-mean surface fluxes DELIVERED by the implicit surface-coupled
    # column solve this step (diagnosed from the implicit solution, so they
    # equal the column-integrated vdiff tendencies exactly — the ECHAM
    # ``pev_vdiff == pqhfla`` identity). ``EchamSurface`` republishes these
    # as the public ``surface`` fluxes.
    surface_evaporation: jnp.ndarray     # E [kg/m²/s] (ncols,), positive up
    surface_sensible_heat: jnp.ndarray   # SH [W/m²] (ncols,), positive up
    surface_sensible_heat_dry: jnp.ndarray  # dry-cp SH [W/m²] (ncols,), positive up
    surface_latent_heat: jnp.ndarray     # LH [W/m²] (ncols,)
    # Positive-down: the momentum flux INTO the surface (see
    # VDiffSurfaceFluxes.stress_u above).
    surface_stress_u: jnp.ndarray        # τ_u into the surface [N/m²] (ncols,)
    surface_stress_v: jnp.ndarray        # τ_v into the surface [N/m²] (ncols,)

    @classmethod
    def zeros(cls, nodal_shape, nlev):
        nsfc_type = 3  # water, ice, land
        return cls(
            km=jnp.zeros((nlev,) + nodal_shape),
            kh=jnp.zeros((nlev,) + nodal_shape),
            surface_exchange_heat=jnp.zeros(nodal_shape + (nsfc_type,)),
            surface_exchange_moisture=jnp.zeros(nodal_shape + (nsfc_type,)),
            surface_exchange_momentum=jnp.zeros(nodal_shape + (nsfc_type,)),
            tke=jnp.zeros((nlev,) + nodal_shape),
            thv_variance=jnp.zeros((nlev,) + nodal_shape),
            thv_sigma=jnp.zeros(nodal_shape),
            qv_tendency=jnp.zeros((nlev,) + nodal_shape),
            pbl_height=jnp.zeros(nodal_shape),
            # The lowest level, not 0: 0 is the model TOP on this axis, so a
            # zero seed would read as a boundary layer filling the column to
            # anything that consumes the carry before the first vdiff step.
            # The lowest level is the degenerate-but-safe reading, a layer of
            # no depth, and matches the zero ``pbl_height`` beside it.
            pbl_level=jnp.full(nodal_shape, nlev - 1, dtype=jnp.int32),
            surface_friction_velocity=jnp.zeros(nodal_shape),
            monin_obukhov_length=jnp.zeros(nodal_shape),
            surface_friction_velocity_tile=jnp.zeros(nodal_shape + (nsfc_type,)),
            wind_10m=jnp.zeros(nodal_shape),
            wind_10m_u=jnp.zeros(nodal_shape),
            wind_10m_v=jnp.zeros(nodal_shape),
            wind_10m_reduction=jnp.zeros(nodal_shape),
            heat_2m_reduction=jnp.zeros(nodal_shape + (nsfc_type,)),
            wind_10m_tile=jnp.zeros(nodal_shape + (nsfc_type,)),
            wind_10m_u_tile=jnp.zeros(nodal_shape + (nsfc_type,)),
            wind_10m_v_tile=jnp.zeros(nodal_shape + (nsfc_type,)),
            wind_10m_current_relative=jnp.zeros(nodal_shape),
            surface_fraction=jnp.zeros(nodal_shape + (nsfc_type,)),
            surface_evaporation=jnp.zeros(nodal_shape),
            surface_sensible_heat=jnp.zeros(nodal_shape),
            surface_sensible_heat_dry=jnp.zeros(nodal_shape),
            surface_latent_heat=jnp.zeros(nodal_shape),
            surface_stress_u=jnp.zeros(nodal_shape),
            surface_stress_v=jnp.zeros(nodal_shape),
        )

    def copy(self, **kwargs):
        new_data = {
            'km': self.km,
            'kh': self.kh,
            'surface_exchange_heat': self.surface_exchange_heat,
            'surface_exchange_moisture': self.surface_exchange_moisture,
            'surface_exchange_momentum': self.surface_exchange_momentum,
            'tke': self.tke,
            'thv_variance': self.thv_variance,
            'thv_sigma': self.thv_sigma,
            'qv_tendency': self.qv_tendency,
            'pbl_height': self.pbl_height,
            'pbl_level': self.pbl_level,
            'surface_friction_velocity': self.surface_friction_velocity,
            'monin_obukhov_length': self.monin_obukhov_length,
            'surface_friction_velocity_tile': self.surface_friction_velocity_tile,
            'wind_10m': self.wind_10m,
            'wind_10m_u': self.wind_10m_u,
            'wind_10m_v': self.wind_10m_v,
            'wind_10m_reduction': self.wind_10m_reduction,
            'heat_2m_reduction': self.heat_2m_reduction,
            'wind_10m_tile': self.wind_10m_tile,
            'wind_10m_u_tile': self.wind_10m_u_tile,
            'wind_10m_v_tile': self.wind_10m_v_tile,
            'wind_10m_current_relative': self.wind_10m_current_relative,
            'surface_fraction': self.surface_fraction,
            'surface_evaporation': self.surface_evaporation,
            'surface_sensible_heat': self.surface_sensible_heat,
            'surface_sensible_heat_dry': self.surface_sensible_heat_dry,
            'surface_latent_heat': self.surface_latent_heat,
            'surface_stress_u': self.surface_stress_u,
            'surface_stress_v': self.surface_stress_v,
        }
        new_data.update(kwargs)
        return VerticalDiffusionData(**new_data)
