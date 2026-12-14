"""Dinosaur-backed implementation of the :class:`DynamicalCore` protocol.

Wraps the spectral primitive-equations dycore from the external ``dinosaur``
package. Owns the time step (semi-Lagrangian Crank-Nicolson RK2, or the
Eulerian IMEX-RK SIL3 for tracer-free physics that asks for it — see
``advection`` on :class:`DinosaurDycore`), the three diffusion filter closures,
the global-mean ps-conservation filter, the modal-orography truncation,
and the gridpoint↔modal conversions. Outside this subpackage the rest of
jax-gcm only sees the gridpoint :class:`PhysicsState` projection.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import logging

import jax
import jax.numpy as jnp
import numpy as np

import dinosaur
from dinosaur import primitive_equations, primitive_equations_states
from dinosaur.coordinate_systems import CoordinateSystem
from dinosaur.filtering import horizontal_diffusion_filter
from dinosaur.hybrid_coordinates import HybridCoordinates
from dinosaur.primitive_equations import State
from dinosaur.scales import SI_SCALE, units
from dinosaur.spherical_harmonic import vor_div_to_uv_nodal

import jcm.constants as jcm_constants
from jcm.constants import PhysicalConstants
from jcm.diffusion import (DiffusionFilter, level_dependent_scaling,
                           upper_level_weights)
from jcm.dycore.base import DynamicalCore, Predictions
from jcm.dycore.dinosaur.state_bridge import (
    CONDENSATE_TRACERS,
    dynamics_state_to_physics_state,
    physics_state_to_dynamics_state,
    physics_tendency_to_dynamics_tendency,
)
from jcm.filters import stable_quotient
from jcm.physics_interface import PhysicsState, PhysicsTendency
from jcm.terrain import TerrainData


def physics_specs_from_constants(
    constants: PhysicalConstants,
) -> primitive_equations.PrimitiveEquationsSpecs:
    """Build dinosaur's nondimensionalisation/equation constants from ``constants``.

    This is the single bridge that makes the dynamical core honour the same
    :class:`~jcm.constants.PhysicalConstants` as the physics, instead of
    dinosaur's own defaults. ``Cp`` is derived inside dinosaur as ``R/kappa``,
    so passing ``rd`` (= ``akap·cpd``) and ``akap`` reproduces ``cpd`` exactly.
    """
    return primitive_equations.PrimitiveEquationsSpecs.from_si(
        radius_si=constants.rearth * units.meter,
        angular_velocity_si=constants.omega / units.second,
        gravity_acceleration_si=constants.grav * units.meter / units.second**2,
        ideal_gas_constant_si=constants.rd * units.joule / units.kilogram / units.kelvin,
        water_vapor_gas_constant_si=constants.rv * units.joule / units.kilogram / units.kelvin,
        water_vapor_isobaric_heat_capacity_si=(
            constants.cpv * units.joule / units.kilogram / units.kelvin
        ),
        kappa_si=constants.akap * units.dimensionless,
        scale=SI_SCALE,
    )


# Default specs, built from the default (shared) PhysicalConstants so the
# dynamical core and physics agree on values out of the box. Consumers that
# need a fixed module-level handle (e.g. Held-Suarez) reference this; the
# dycore itself rebuilds per-instance from its injected ``constants``.
PHYSICS_SPECS = physics_specs_from_constants(PhysicalConstants.default())

logger = logging.getLogger(__name__)


#: Semi-Lagrangian transport classes jcm requires from dinosaur (released in
#: 1.4.0; ``requirements.txt`` pins >= 1.5.0 for the hybrid-level fix).
_SL_CLASSES = (
    "SemiLagrangianPrimitiveEquations",
    "SemiLagrangianPrimitiveEquationsHybrid",
)


def semi_lagrangian_available() -> bool:
    """Return True when the installed dinosaur provides the SL transport."""
    return all(hasattr(primitive_equations, name) for name in _SL_CLASSES)


#: Default off-centering for the semi-Lagrangian Crank–Nicolson step. A
#: centred step (0.0) is neutrally damped and goes unstable over real
#: orography in long runs; 0.2 is the production-validated value (see
#: docs/source/design/dinosaur_sl_jam_configuration.md). Single source of
#: truth for both direct construction and the Hydra runner.
DEFAULT_OFF_CENTERING = 0.2

#: Whether the semi-Lagrangian core carries ``specific_humidity`` on the grid
#: (nodal), as ECHAM does: its humidity ``qm1`` is a gridpoint field moved by
#: the flux-form ``tpcore`` (``mo_tpcore.f90``) and never projected onto the
#: spectral basis, so each physics increment of humidity reaches the state
#: whole at every grid point. A modal humidity would lose the part of every
#: increment the truncation cannot hold (about half its grid-scale variance
#: per step at T63), including the drying under a raining column, which
#: leaves that column free to keep raining at the grid scale. Single source of
#: truth for both direct construction and the Hydra runner.
DEFAULT_NODAL_HUMIDITY = True


#: Vertical interpolation orders dinosaur's semi-Lagrangian departure-point
#: interpolation offers (``semi_lagrangian.interpolate_3d``).
VERTICAL_INTERPOLATION_ORDERS = ("linear", "cubic")

#: Default vertical interpolation order of the semi-Lagrangian transport:
#: 4-point Lagrange cubic in the reference σ, degraded to linear in the first
#: and last cells — dinosaur's ``vertical_order="cubic"``, the IFS rule.
#: Linear interpolation overestimates every convex profile at the departure
#: points whatever the sign of the vertical displacement, and specific humidity
#: is convex in σ, so linear vertical interpolation is a one-signed water
#: source (~+0.24 mm/day at T63L47) as well as an energy sink. Cubic needs four
#: levels; coarser grids fall back to linear. Single source of truth for direct
#: construction and the Hydra runner; see
#: docs/source/design/tracer_mass_conservation.md.
DEFAULT_VERTICAL_INTERPOLATION = "cubic"


#: Coordinate in which the vertical stage of the semi-Lagrangian
#: interpolation is done, by vertical-coordinate family. Hybrid grids
#: interpolate in the log of the reference pressure: their top is pure
#: pressure and spaced geometrically, and Lagrange weights in ``s`` itself
#: there are both inaccurate (on L47 the linear top cell credits the lid
#: level with 0.44 of the vertical advection a profile linear in height
#: carries) and, in the cubic cells, anti-diffusive under upwelling (#1060).
#: Sigma grids (SPEEDY / Held-Suarez L8) are quasi-uniform in ``σ`` and keep
#: it. See jcm/dycore/dinosaur/log_pressure_interpolation.py and
#: docs/source/design/sl_vertical_interpolation.md.
DEFAULT_SL_VERTICAL_COORDINATE = {"hybrid": "log_pressure", "sigma": "sigma"}

#: Coordinates the vertical stage of the SL interpolation can use
#: (``sl_options['vertical_coordinate']`` / ``dycore.sl_vertical_coordinate``).
SL_VERTICAL_COORDINATES = ("log_pressure", "sigma")


#: Transport schemes the dinosaur backend offers (see ``DinosaurDycore``'s
#: ``advection`` argument). Semi-Lagrangian is the default and what the
#: physics-decided mode always picks for tracer-carrying physics; Eulerian is
#: meant for tracer-free physics (SPEEDY declares it). An explicit Eulerian with
#: extra tracers runs but logs a warning (spectral transport rings negative on
#: sharp sources, #521).
SEMI_LAGRANGIAN = "semi_lagrangian"
EULERIAN = "eulerian"
ADVECTION_SCHEMES = (SEMI_LAGRANGIAN, EULERIAN)


def _require_semi_lagrangian() -> None:
    """Fail with an actionable message when the SL core is missing.

    Semi-Lagrangian is the default transport and the one the physics-decided
    mode always uses for tracer-carrying physics — Eulerian spectral transport
    rings negative on sharp emission sources and NaN'd the aerosol
    microphysics (#521), so an explicit Eulerian request with tracers only runs
    with a warning. The SL core is therefore a hard install requirement of this
    backend, not an optional extra, even for runs that resolve to Eulerian.
    """
    if semi_lagrangian_available():
        return
    missing = [n for n in _SL_CLASSES if not hasattr(primitive_equations, n)]
    raise RuntimeError(
        "the installed dinosaur has no semi-Lagrangian transport "
        f"({', '.join(missing)} missing), and jcm's dinosaur backend "
        "requires it — it is the default transport and the one used for "
        "tracer-carrying physics, because the Eulerian spectral path rings "
        "negative on sharp sources and NaN's aerosol microphysics (#521). "
        "Install a current release:\n"
        "    pip install 'dinosaur>=1.5.0'\n"
        "and remove any older dinosaur checkout from PYTHONPATH."
    )


def _proportional_mass_scale(target, current, dtype):
    """Global factor ``target / current`` of the proportional mass fixers.

    Shared by :meth:`DinosaurDycore._fix_nodal_tracer_mass` and
    :meth:`DinosaurDycore._fix_humidity_mass`. Clipped to [2/3, 1.5]:
    per-step transport error is O(1e-3); a factor outside that band means
    something other than transport error (a genuinely empty field spinning
    up, a physics bug) and must surface in the budget diagnostics rather
    than be silently absorbed here.
    """
    # A fixer must never manufacture sign: only rescale when both
    # totals are meaningfully positive (mixing ratios; a cold-start
    # zero field or a ringing near-zero total passes through).
    tiny = jnp.asarray(1e-300, dtype=dtype) if \
        dtype == jnp.float64 else jnp.asarray(1e-30, dtype)
    ok = (current > tiny) & (target > tiny)
    # Double-where guard (#558): the masked branch's division must
    # see benign inputs, or its cotangent (∝ target/current²) blows
    # up through empty fields — qc/qi start at zero in every
    # cold-start run and this NaN'd the two-step gradient gate.
    #
    # ``tiny`` only keeps the totals positive; it is no bound on the
    # derivative. A bare ``target / current`` differentiates through
    # ``current**-2``, which is ``inf`` in float32 for every
    # ``current`` below 2**-63 ≈ 1.08e-19, far above ``tiny``. A total
    # in that band is not hypothetical: the ice tendency of clear
    # cells in the ECHAM 1M composition is exactly zero when evaluated
    # op by op and a ~1e-29 kg/kg/s rounding residue in a fused XLA
    # program; its global total, ~3e-21, passes the mask, and through
    # a bare quotient a zero cotangent times the ``inf`` is a NaN over
    # the whole dynamical state. :func:`jcm.filters.stable_quotient`
    # has the plain quotient's value and its exact derivative without
    # the square.
    safe_current = jnp.where(ok, current, 1.0)
    safe_target = jnp.where(ok, target, 1.0)
    return jnp.where(
        ok,
        jnp.clip(stable_quotient(safe_target, safe_current),
                 2.0 / 3.0, 1.5),
        1.0,
    )


class DinosaurDycore(DynamicalCore):
    """Spectral dynamical core backed by the ``dinosaur`` package.

    Args:
        coords: A dinosaur :class:`CoordinateSystem`.
        terrain: Boundary conditions (orography, land-sea mask, SSO descriptors).
        dt_seconds: Integration timestep in seconds.
        tracer_specs: Mapping ``name -> TracerSpec`` declaring every tracer the
            attached physics package needs. Used to seed the initial state and
            to drive the nondimensionalisation flag in
            :mod:`jcm.dycore.dinosaur.state_bridge`. May be ``None`` for
            dry-only runs. The user-facing :class:`jcm.model.Model` writes
            this every time it is constructed.
        diffusion: :class:`DiffusionFilter` describing horizontal hyperdiffusion
            scaling. Defaults to :meth:`DiffusionFilter.default`.
        advection: Transport scheme: ``"semi_lagrangian"``, ``"eulerian"``,
            or ``None`` (the default) to let the attached physics decide —
            :class:`jcm.model.Model` calls :meth:`resolve_advection` with
            :meth:`Physics.preferred_advection`. An unresolved ``None``
            (a dycore driven without a Model) runs semi-Lagrangian.
            An explicit ``"eulerian"`` with tracers is allowed but warns;
            see :meth:`__init__` for why.

    """

    #: :meth:`step` applies a physics ``diffusion_correction``.
    supports_diffusion_correction = True

    def __init__(
        self,
        coords: CoordinateSystem,
        terrain: TerrainData,
        dt_seconds: float,
        *,
        constants: PhysicalConstants | None = None,
        tracer_specs: Mapping[str, Any] | None = None,
        diffusion: DiffusionFilter | None = None,
        tracer_filter: Any | None = None,
        compute_frontogenesis: bool = False,
        compute_omega: bool = False,
        advection: str | None = None,
        sl_options: Mapping[str, Any] | None = None,
    ):
        """Initialise the dinosaur backend; see the class docstring for argument semantics.

        Transport is dinosaur's semi-Lagrangian core
        (neuralgcm/dinosaur#135) — departure-point transport with the
        Bermejo-Staniforth quasi-monotone limiter, integrated with
        ``semi_lagrangian_crank_nicolson_rk2`` (self-starting, so jcm's
        chunk/resume structure needs no special first step). Every jcm
        extra tracer (aerosol mass/number, gases, cloud condensate — all
        of ``tracer_specs``) is carried as a NODAL tracer: it never
        round-trips through the spectral basis, which removes the
        per-step Gibbs ringing that made sharp emission sources go
        negative and NaN the aerosol microphysics (#521), and makes the
        limiter's non-negativity exact. ``specific_humidity`` is nodal too
        by default (:data:`DEFAULT_NODAL_HUMIDITY`, ECHAM's gridpoint
        humidity): dinosaur projects it onto the spectral basis once per
        step for the q<->Tv coupling of the dynamics, while it is stored,
        transported and incremented by the physics on the grid.

        ``advection="eulerian"`` selects the classic spectral-transform
        transport (IMEX-RK SIL3), intended for physics that carries no
        extra tracers. Spectral transport of a sharp tracer rings negative
        and was the documented cause of aerosol blow-ups (#521), so the
        ``None`` (physics-decides) mode never picks it for a tracer-carrying
        composition, and an explicit request with tracers logs a warning
        (it runs, with the tracers transported spectrally). For
        tracer-free physics the SL core buys little, while on CPU its departure-point
        interpolation (gather-bound under XLA:CPU) costs ~4x the whole
        Eulerian step at T31L8. SPEEDY, whose climate was formulated and
        tuned on the Eulerian spectral core, therefore declares Eulerian
        (:meth:`jcm.physics.physics_term.PhysicsTerm.preferred_advection`);
        see docs/source/design/dinosaur_transport_selection.md.

        ``sl_options`` forwards extras (semi-Lagrangian only; ignored by
        the Eulerian step): ``interpolation_order``
        ('cubic'), ``monotone_tracers`` (True), ``departure_iterations``
        (1), ``off_centering`` (:data:`DEFAULT_OFF_CENTERING`),
        ``vertical_interpolation_order``
        (:data:`DEFAULT_VERTICAL_INTERPOLATION`, or linear below four
        levels), ``vertical_coordinate`` (the coordinate of the vertical
        interpolation: :data:`DEFAULT_SL_VERTICAL_COORDINATE`, i.e.
        ``log_pressure`` on hybrid grids and ``sigma`` on sigma grids; see
        :attr:`sl_vertical_coordinate`), ``mass_fixer`` (True: every global
        mass fixer below),
        ``humidity_mass_fixer`` (True: the fixer for a modal
        ``specific_humidity``; see :meth:`step`) and ``nodal_humidity``
        (:data:`DEFAULT_NODAL_HUMIDITY`; see :attr:`nodal_humidity`).
        """
        _require_semi_lagrangian()
        if advection is not None and advection not in ADVECTION_SCHEMES:
            raise ValueError(
                f"advection must be one of {ADVECTION_SCHEMES} or None "
                f"(let the physics decide), got {advection!r}"
            )
        # The caller's request (None = let the physics decide) is kept apart
        # from the resolved scheme so ``resolve_advection`` can tell an
        # explicit choice, which it must honour, from the auto mode.
        self._advection_request = advection
        self._advection = advection or SEMI_LAGRANGIAN
        self._sl_options = dict(sl_options or {})
        vorder = self._sl_options.get("vertical_interpolation_order")
        if vorder is not None and vorder not in VERTICAL_INTERPOLATION_ORDERS:
            raise ValueError(
                "sl_options['vertical_interpolation_order'] must be one of "
                f"{VERTICAL_INTERPOLATION_ORDERS} or None (the default), got "
                f"{vorder!r}"
            )
        vcoord = self._sl_options.get("vertical_coordinate")
        if vcoord is not None and vcoord not in SL_VERTICAL_COORDINATES:
            raise ValueError(
                "sl_options['vertical_coordinate'] must be one of "
                f"{SL_VERTICAL_COORDINATES} or None (the default), got "
                f"{vcoord!r}"
            )
        self.coords = coords
        self.terrain = terrain
        self.dt_seconds = float(dt_seconds)
        self.diffusion = diffusion or DiffusionFilter.default()
        # An explicit ``DiffusionFilter.frictional_heating`` is final; ``None``
        # is settled from the physics by :meth:`resolve_frictional_heating`
        # (off until then, as for a dycore driven without a Model).
        self._frictional_heating_request = self.diffusion.frictional_heating
        self._frictional_heating = bool(self._frictional_heating_request)
        # Optional gridpoint tracer filter (e.g. mass-conserving positivity)
        # applied as this spectral core projects to the physics gridpoint state
        # — see ``to_physics_state``. ``None`` disables it (the default). The
        # half-level (a, b) coefficients let ``to_physics_state`` reconstruct the
        # per-layer air mass ``Δp`` the filter weights by, dycore-side, from the
        # core's own vertical coordinate (hybrid a/b, or pure sigma → a=0, b=σ).
        self.tracer_filter = tracer_filter
        if isinstance(self.coords.vertical, HybridCoordinates):
            self._a_half = jnp.asarray(self.coords.vertical.a_boundaries)
            self._b_half = jnp.asarray(self.coords.vertical.b_boundaries)
        else:
            sigma_b = jnp.asarray(self.coords.vertical.boundaries)
            self._a_half = jnp.zeros_like(sigma_b)
            self._b_half = sigma_b
        self._tracer_specs = dict(tracer_specs) if tracer_specs else {}
        # Opt-in per-step frontogenesis diagnostic for the spectral frontal
        # GW source (CAM computes the analogous field inside its SE dycore).
        # Off by default: it costs horizontal finite differences of
        # (u, v, theta) every dt, which only the frontal GW term consumes.
        self.compute_frontogenesis = bool(compute_frontogenesis)
        # Opt-in pressure vertical velocity (omega = Dp/Dt) diagnostic on
        # the physics grid, for AeroCom's wap/w500/w700 (jax-gcm#409). Off
        # by default: it re-runs the diagnostic-state projection (a few
        # modal->nodal transforms) every step, which only output
        # consumers need.
        self.compute_omega = bool(compute_omega)

        # Physical constants drive both nondimensionalisation and the primitive
        # equations. Default to the *live* module singleton (read here at
        # construction time) so a prior jcm.constants.set_constants(...) is
        # honoured; an explicit ``constants`` argument overrides that.
        self.constants = constants if constants is not None else jcm_constants.physical_constants

        # Nondimensional timestep used throughout the dinosaur path.
        self._physics_specs = physics_specs_from_constants(self.constants)
        self._dt_si = (self.dt_seconds * units.second).to(units.second)
        self._dt = self._physics_specs.nondimensionalize(self._dt_si)
        # The physics' c_p, so the heat the frictional heating returns is
        # exactly the kinetic energy the diffusion removed in the c_p T + K
        # the physics and the energy diagnostics count.
        self._cp = self._physics_specs.nondimensionalize(
            self.constants.cpd * units.joule / units.kilogram / units.kelvin)

        # Build the dycore's primitive-equations operator + initial-state
        # helper. The reference-temperature profile that comes out of
        # ``isothermal_rest_atmosphere`` is what dinosaur's hybrid / sigma
        # State expects in ``temperature_variation``.
        self._default_state_fn, aux_features = primitive_equations_states.isothermal_rest_atmosphere(
            coords=self.coords,
            physics_specs=self._physics_specs,
            p0=self.constants.p0 * units.pascal,
            p1=0.01 * self.constants.p0 * units.pascal,
        )
        self._reference_temperature = aux_features[dinosaur.xarray_utils.REF_TEMP_KEY]

        # Orography is truncated against the spectral basis here — the SE
        # backend (pyses) will project against its own basis instead.
        self._truncated_orography = primitive_equations.truncated_modal_orography(
            self.terrain.orog, self.coords, wavenumbers_to_clip=2,
        )

        self._build_transport()

    def _build_transport(self) -> None:
        """(Re)build the tracer- and scheme-dependent transport machinery.

        The SL primitive registers every extra tracer as NODAL at
        construction, and the modal filters wrap around that registration,
        so the primitive, filters and step function must all be rebuilt
        whenever the tracer *set* or the transport scheme changes — see the
        ``tracer_specs`` setter and :meth:`resolve_advection`, which
        :class:`jcm.model.Model` drives after construction.
        """
        # Only the name set is baked into the transport; the setter compares
        # against this to decide whether a rebuild is needed.
        self._transport_tracer_names = tuple(self._tracer_specs)
        self._transport_unconserved = self._unconserved_tracers()
        if self._advection == EULERIAN:
            if self._tracer_specs:
                logger.warning(
                    "advection='eulerian' with extra tracers (%s): they are "
                    "transported spectrally, which rings negative on sharp "
                    "tracer fields (the cause of the aerosol-microphysics "
                    "NaNs in #521). Prefer advection='semi_lagrangian' (or "
                    "None to let the physics decide) for tracer-carrying "
                    "physics.", ", ".join(self._tracer_specs))
            self._nodal_tracers = ()
            self._cloud_keys = tuple(
                name for name in CONDENSATE_TRACERS if name in self._tracer_specs
            ) or None
            if isinstance(self.coords.vertical, HybridCoordinates):
                self._primitive = primitive_equations.PrimitiveEquationsHybrid(
                    reference_temperature=self._reference_temperature,
                    orography=self._truncated_orography,
                    coords=self.coords,
                    physics_specs=self._physics_specs,
                    hpa_quantity=units.pascal,
                    humidity_key='specific_humidity',
                    cloud_keys=self._cloud_keys,
                )
            else:
                self._primitive = primitive_equations.PrimitiveEquations(
                    reference_temperature=self._reference_temperature,
                    orography=self._truncated_orography,
                    coords=self.coords,
                    physics_specs=self._physics_specs,
                )
            self._filters = self._build_filters()
            self._dynamics_step_fn = self._build_dynamics_step_fn()
            return

        # Every jcm extra tracer rides nodally under semi-Lagrangian
        # transport (see the constructor docstring).
        self._nodal_tracers = tuple(self._tracer_specs)
        if self.nodal_humidity:
            # Humidity on the grid, as ECHAM's ``qm1`` (see
            # DEFAULT_NODAL_HUMIDITY). Dinosaur couples it to the dynamics
            # through one modal projection per step
            # (``_semi_lagrangian_nonadvective_terms``); the modal
            # hyperdiffusion skips it with the other nodal tracers, as
            # ECHAM's ``hdiff`` diffuses only vorticity, divergence and
            # temperature.
            self._nodal_tracers = self._nodal_tracers + ("specific_humidity",)

        # Condensate species this composition actually carries. Dinosaur
        # subtracts them from the virtual-temperature factor, matching
        # ECHAM6's ``Tv = T (1 + vtmpc1 q - (xl + xi))`` (dyn.f90::ztv). It
        # reads the stored tracer directly, which is why mass mixing ratios
        # cross the state bridge unscaled. Derived here rather than at
        # construction so a physics swap that adds or drops a condensate
        # species re-derives it alongside ``_nodal_tracers``.
        self._cloud_keys = tuple(
            name for name in CONDENSATE_TRACERS if name in self._tracer_specs
        ) or None

        # Dispatch on the vertical-coordinate family. Hybrid coords carry
        # ``a_boundaries`` in Pa; tell the dycore to interpret
        # ``hpa_quantity`` accordingly. Hybrid is the only family that
        # currently accepts a ``humidity_key`` / ``cloud_keys`` (q, condensate
        # <-> Tv coupling); the sigma family's dynamics stays dry.
        sl_kwargs = dict(
            interpolation_order=self._sl_options.get("interpolation_order", "cubic"),
            monotone_tracers=self._sl_options.get("monotone_tracers", True),
            nodal_tracers=self._nodal_tracers,
            departure_iterations=self._sl_options.get("departure_iterations", 1),
            vertical_interpolation_order=self.vertical_interpolation_order,
            local_mass_fixer=self.local_mass_fixer,
            mass_fixed_tracers=self.mass_fixed_tracers,
        )
        # Imported here, after ``_require_semi_lagrangian`` has run in
        # ``__init__``: the module subclasses dinosaur's SL classes at import
        # time, and an install without them must get that check's message.
        from jcm.dycore.dinosaur.log_pressure_interpolation import (
            LogPressureSemiLagrangianHybrid,
            LogPressureSemiLagrangianSigma,
        )
        from jcm.dycore.dinosaur.tracer_mass_fixer import (
            LocallyConservativeSemiLagrangianHybrid,
            LocallyConservativeSemiLagrangianSigma,
        )

        log_pressure = self.sl_vertical_coordinate == "log_pressure"
        if isinstance(self.coords.vertical, HybridCoordinates):
            sl_class = (LogPressureSemiLagrangianHybrid if log_pressure else
                        LocallyConservativeSemiLagrangianHybrid)
            self._primitive = sl_class(
                reference_temperature=self._reference_temperature,
                orography=self._truncated_orography,
                coords=self.coords,
                physics_specs=self._physics_specs,
                hpa_quantity=units.pascal,
                humidity_key='specific_humidity',
                cloud_keys=self._cloud_keys,
                **sl_kwargs,
            )
        else:
            sl_class = (LogPressureSemiLagrangianSigma if log_pressure else
                        LocallyConservativeSemiLagrangianSigma)
            self._primitive = sl_class(
                reference_temperature=self._reference_temperature,
                orography=self._truncated_orography,
                coords=self.coords,
                physics_specs=self._physics_specs,
                **sl_kwargs,
            )

        self._filters = self._build_filters()
        self._dynamics_step_fn = self._build_dynamics_step_fn()

    # ------------------------------------------------------------------
    # ABC properties / metadata
    # ------------------------------------------------------------------

    @property
    def primitive(self) -> primitive_equations.PrimitiveEquations:
        """The wrapped dinosaur primitive-equations operator.

        Exposed so that callers that legitimately need the dinosaur-side
        object (e.g. nudging-target construction reading
        ``primitive.reference_temperature``) don't have to reach through a
        private attribute. Not part of the :class:`DynamicalCore` protocol.
        """
        return self._primitive

    @property
    def physics_specs(self) -> primitive_equations.PrimitiveEquationsSpecs:
        """The dinosaur physics specs (SI nondimensionalisation)."""
        return self._physics_specs

    @property
    def dt_nondim(self):
        """Nondimensional timestep used by the dinosaur integrator."""
        return self._dt

    @property
    def dt_si(self):
        """Dimensional timestep as a pint quantity (seconds)."""
        return self._dt_si

    @property
    def advection(self) -> str:
        """The transport scheme in effect (``"semi_lagrangian"`` or ``"eulerian"``)."""
        return self._advection

    @property
    def advection_requested(self) -> str | None:
        """The constructor's ``advection`` (``None`` = let the physics decide)."""
        return self._advection_request

    def resolve_advection(self, preferred: str | None) -> str:
        """Settle the transport scheme from the attached physics' preference.

        An explicit constructor choice always wins. In the ``None`` mode the
        physics' preference is adopted, except that a tracer-carrying
        composition gets semi-Lagrangian — e.g. SPEEDY plus an aerosol
        package: SPEEDY's Eulerian preference should not put the aerosol
        tracers on the spectral transport that NaN'd them (#521). Rebuilds
        the transport if the scheme changed.

        Args:
            preferred: ``Physics.preferred_advection()`` — one of
                :data:`ADVECTION_SCHEMES`, or ``None`` for no preference.

        Returns:
            The resolved scheme.

        """
        if self._advection_request is not None:
            return self._advection
        if preferred is not None and preferred not in ADVECTION_SCHEMES:
            raise ValueError(
                f"physics preferred_advection must be one of "
                f"{ADVECTION_SCHEMES} or None, got {preferred!r}"
            )
        scheme = preferred or SEMI_LAGRANGIAN
        if scheme == EULERIAN and self._tracer_specs:
            scheme = SEMI_LAGRANGIAN
        if scheme != self._advection:
            self._advection = scheme
            self._build_transport()
        return self._advection

    @property
    def frictional_heating(self) -> bool:
        """Whether the momentum diffusion returns its kinetic-energy loss as heat."""
        return self._frictional_heating

    def resolve_frictional_heating(self, preferred: bool | None) -> bool:
        """Settle the frictional heating from the attached physics' preference.

        An explicit ``DiffusionFilter.frictional_heating`` always wins; with it
        unset the physics decides (:meth:`Physics.preferred_frictional_heating`,
        ``None`` meaning off). Rebuilds the filters if the choice changed.

        Args:
            preferred: The physics' preference, ``True``/``False``/``None``.

        Returns:
            The resolved choice.

        """
        if self._frictional_heating_request is not None:
            return self._frictional_heating
        heating = bool(preferred)
        if heating != self._frictional_heating:
            self._frictional_heating = heating
            self._filters = self._build_filters()
        return self._frictional_heating

    @property
    def off_centering(self) -> float:
        """Off-centering of the SL step (``sl_options`` override or the default)."""
        return float(self._sl_options.get("off_centering", DEFAULT_OFF_CENTERING))

    @property
    def vertical_interpolation_order(self) -> str:
        """Vertical order of the SL departure-point interpolation.

        The ``sl_options`` override, else :data:`DEFAULT_VERTICAL_INTERPOLATION`
        — except that a grid with fewer than four levels, which cannot carry a
        four-point stencil, defaults to linear.
        """
        order = self._sl_options.get("vertical_interpolation_order")
        if order is not None:
            return order
        if self.coords.vertical.layers < 4:
            return "linear"
        return DEFAULT_VERTICAL_INTERPOLATION

    @property
    def sl_vertical_coordinate(self) -> str:
        """Coordinate of the vertical stage of the SL interpolation.

        The ``sl_options`` override, else
        :data:`DEFAULT_SL_VERTICAL_COORDINATE` for the grid's vertical family:
        ``log_pressure`` (the log of the reference sigma ``s``) on hybrid
        grids, ``sigma`` (``s`` itself, dinosaur's native rule) on sigma grids.
        """
        vcoord = self._sl_options.get("vertical_coordinate")
        if vcoord is not None:
            return vcoord
        family = ("hybrid" if isinstance(self.coords.vertical, HybridCoordinates)
                  else "sigma")
        return DEFAULT_SL_VERTICAL_COORDINATE[family]

    @property
    def local_mass_fixer(self) -> bool:
        """Whether the SL transport restores each nodal tracer's mass locally.

        The Bermejo–Conde fixer of the IFS
        (:mod:`jcm.dycore.dinosaur.tracer_mass_fixer`), applied inside the
        transport itself so the quasi-monotone limiter's mass creation is
        taken back at the sharp features that produced it, rather than in
        proportion to the field everywhere (#1062). The global proportional
        fixer (:meth:`_fix_nodal_tracer_mass`) still runs afterwards to close
        whatever residual this one's weights could not absorb. Humidity is
        one of these nodal tracers unless :attr:`nodal_humidity` is off, in
        which case the modal ``specific_humidity`` gets
        :meth:`_fix_humidity_mass` instead. On unless
        ``sl_options`` sets ``local_mass_fixer`` (or ``mass_fixer``) false.
        """
        return bool(self._sl_options.get("mass_fixer", True)
                    and self._sl_options.get("local_mass_fixer", True))

    @property
    def nodal_humidity(self) -> bool:
        """Whether the SL core carries ``specific_humidity`` on the grid (nodal).

        On by default (:data:`DEFAULT_NODAL_HUMIDITY`, ECHAM's arrangement);
        ``sl_options['nodal_humidity'] = False`` keeps dinosaur's modal
        humidity, for comparison runs. Ignored by the Eulerian core, which has
        no nodal storage. Dinosaur couples a nodal humidity to the dynamics
        (virtual temperature) through one spectral projection per step, so
        the dynamics sees its truncated field while storage, transport and
        the physics increment stay on the grid.
        """
        return bool(self._advection == SEMI_LAGRANGIAN
                    and self._sl_options.get("nodal_humidity",
                                             DEFAULT_NODAL_HUMIDITY))

    @property
    def humidity_mass_fixer(self) -> bool:
        """Whether the SL step restores the global mass of ``specific_humidity``."""
        return bool(self._sl_options.get("mass_fixer", True)
                    and self._sl_options.get("humidity_mass_fixer", True))

    def _unconserved_tracers(self) -> tuple:
        """Names of the declared tracers with ``TracerSpec.conserved`` false.

        Read from the live specs. ``specific_humidity`` is the prognostic
        water species, not a physics-declared tracer (its mass budget is the
        water budget), so declaring it non-conserved is rejected rather than
        silently ignored.
        """
        names = tuple(n for n, spec in self._tracer_specs.items()
                      if not getattr(spec, "conserved", True))
        if "specific_humidity" in names:
            raise ValueError(
                "TracerSpec('specific_humidity', conserved=False) is not "
                "supported: humidity's mass fixers (nodal and modal) close "
                "the global water budget and are controlled by "
                "sl_options['mass_fixer'] / ['humidity_mass_fixer'].")
        return names

    @property
    def mass_fixed_tracers(self) -> tuple:
        """Nodal tracers whose mass the SL fixers restore.

        Every nodal tracer except those declared ``conserved=False``; both
        the local Bermejo-Conde fixer inside the transport step and the
        global proportional fixer (:meth:`_fix_nodal_tracer_mass`) act on
        exactly this set, and on nothing outside it. Nodal
        ``specific_humidity`` is always in it; a modal humidity is handled by
        :meth:`_fix_humidity_mass`, which the flag does not touch.
        """
        skip = set(self._unconserved_tracers())
        return tuple(n for n in self._nodal_tracers if n not in skip)

    @property
    def tracer_specs(self) -> dict:
        """Mapping ``name -> TracerSpec`` for every tracer the physics declares.

        Assignable: :class:`jcm.model.Model` writes it after construction to
        synchronise the dycore with the attached physics. The SL primitive,
        the filters and the step function all bake in the NODAL registration
        of these tracers, so a write that changes the tracer *set* rebuilds
        them — otherwise tracers registered late would silently fall back to
        modal (spectral) transport, reintroducing the ringing the SL core
        exists to remove.
        """
        return self._tracer_specs

    @tracer_specs.setter
    def tracer_specs(self, specs) -> None:
        specs = dict(specs) if specs else {}
        # Spec *values* (initial_value, nondimensionalize) are read live from
        # self._tracer_specs by initial_state/state-bridge calls; only the
        # name set and the set of non-conserved tracers (which the local
        # fixer in the transport class bakes in) force a rebuild.
        self._tracer_specs = specs
        rebuild = (tuple(specs) != self._transport_tracer_names
                   or self._unconserved_tracers() != self._transport_unconserved)
        if rebuild:
            # Auto mode: a physics swap that adds tracers leaves Eulerian
            # (resolve_advection's rule).
            if self._advection_request is None and specs:
                self._advection = SEMI_LAGRANGIAN
            self._build_transport()

    # ------------------------------------------------------------------
    # Filter construction (lifted from Model._make_diffusion_fn)
    # ------------------------------------------------------------------

    def _conserve_global_mean_ps(self, u, u_next):
        return u_next.replace(
            log_surface_pressure=u_next.log_surface_pressure.at[0, 0, 0].set(
                u.log_surface_pressure[0, 0, 0],
            ),
        )

    def _make_diffusion_fn(self, timescale, order, replace_fn, level_orders=None):
        """Hyperdiffusion filter closure for one of the three state slots.

        Damps the modal coefficients by ``exp(-dt/τ·(n(n+1)/N(N+1))**p)``; with
        ``diffusion.diffuse_zonal_mean`` False (the ECHAM ``lmidatm`` profile)
        the m = 0 column is restored afterwards, so the zonal mean is not
        diffused. With the zonal mean diffused (the SPEEDY default) the result
        is the filter's output unchanged.
        """
        keep_zonal_mean = not self.diffusion.diffuses_zonal_mean
        if keep_zonal_mean:
            # The zonal mean is the modal column with zonal wavenumber 0,
            # which dinosaur stores first on the longitude-mode axis (any SPMD
            # padding goes at the end).
            m_axis = np.asarray(self.coords.horizontal.modal_axes[0])
            if m_axis[0] != 0:
                raise ValueError(
                    "diffuse_zonal_mean=False needs the m = 0 coefficients "
                    "first on the longitude-mode axis; this grid's modal axis "
                    f"starts with m = {m_axis[0]}")

        def restore_zonal_mean(x_next, x_filtered):
            # Leave the m = 0 column as it was before the filter.
            if not keep_zonal_mean or not hasattr(x_next, "shape") \
                    or np.ndim(x_next) < 2:
                return x_filtered
            return x_filtered.at[..., 0, :].set(x_next[..., 0, :])

        if level_orders is None:
            def diffusion_filter(u, u_next):
                eigenvalues = self.coords.horizontal.laplacian_eigenvalues
                # ``abs(...).max()`` not ``abs(eigenvalues[-1])``: under SPMD
                # the modal axis is zero-padded to divide across devices, so the
                # last entry is a padding 0 and ``[-1]`` would give ``scale =
                # dt/0 = inf`` (NaN-ing the filtered field). The max is the true
                # largest-wavenumber eigenvalue with or without padding.
                scale = self._dt / (timescale * abs(eigenvalues).max() ** order)
                filter_fn = horizontal_diffusion_filter(self.coords.horizontal, scale, order)
                u_temp = jax.tree_util.tree_map(
                    restore_zonal_mean, u_next, filter_fn(u_next))
                return replace_fn(u_next, u_temp)
            return diffusion_filter

        eigenvalues = self.coords.horizontal.laplacian_eigenvalues
        scaling_const = np.asarray(level_dependent_scaling(
            eigenvalues, timescale, level_orders, self._dt,
        ))

        def diffusion_filter(u, u_next):
            def rescale(x):
                if not hasattr(x, "shape"):
                    return x
                target_shape = np.shape(x)
                if target_shape != np.broadcast_shapes(target_shape, scaling_const.shape):
                    return x
                return restore_zonal_mean(x, scaling_const * x)
            u_temp = jax.tree_util.tree_map(rescale, u_next)
            return replace_fn(u_next, u_temp)
        return diffusion_filter

    def _make_upper_dissipation_filter(self):
        """SPEEDY's stratospheric drag and extra diffusion as one modal filter.

        ``time_stepping.f90::step`` ("Stratospheric diffusion and zonal wind
        damping") gives the top layer (a) a linear drag
        ``-vor(m=0)/tdrs``, ``-div(m=0)/tdrs`` on the zonal-mean vorticity and
        divergence, and (b) an extra del^2 diffusion of vorticity,
        divergence and temperature with rate ``thds^-1 n(n+1)/(N(N+1))``
        (``horizontal_diffusion.f90``: ``dmps = hdifs*elap``), both integrated
        implicitly (``implicit.f90``: ``dmp1s = 1/(1 + dmps*dt)``). Per level
        k with vertical weight ``w_k`` (:func:`jcm.diffusion.upper_level_weights`)
        and spectral coefficient x of (n, m)::

            x -> x / (1 + dt * w_k * (delta_m0 / tau_drag
                                      + (n(n+1)/N(N+1)) / tau_diff))

        This is a filter on the stepped state, in the family of the
        hyperdiffusion above, for three reasons. The drag has to act on the
        m = 0 *spectral* coefficients: the zonal-mean (u, v) are linear in
        them, so one factor on vorticity and divergence damps both
        zonal-mean wind components exactly, with no grid-point round trip.
        The extra diffusion needs the total wavenumber n, which exists only
        here. And the implicit form is unconditionally stable, so a
        timescale shorter than the step cannot blow up. The drag removes no
        eddy and exchanges no angular momentum between levels: it is a
        sink of zonal-mean momentum standing in for the unresolved wave drag
        that drives the stratospheric residual circulation. Like SPEEDY's,
        it returns no frictional heat.

        Unlike the sponge, which damps the zonal anomalies (m != 0), this
        drag damps the zonal mean (m = 0) and is its complement.
        Returns ``None`` when neither term is configured.
        """
        d = self.diffusion
        if not d.has_upper_dissipation:
            return None
        for name in ("upper_drag_timescale", "upper_diffusion_timescale"):
            tau = getattr(d, name)
            if tau is not None and not tau > 0:
                raise ValueError(f"DiffusionFilter.{name} must be positive, got {tau}")
        m_axis = np.asarray(self.coords.horizontal.modal_axes[0])
        if m_axis[0] != 0:
            raise ValueError(
                "the upper drag needs the m = 0 coefficients first on the "
                f"longitude-mode axis; this grid's modal axis starts with m = {m_axis[0]}")
        sigma = np.asarray(self.coords.vertical.centers, dtype=np.float64)
        w = upper_level_weights(sigma, d.upper_taper_sigma)[:, None, None]
        eig = np.abs(np.asarray(self.coords.horizontal.laplacian_eigenvalues))
        elap = (eig / eig.max())[None, None, :]
        # Timescales and the step are both in seconds here (``dt_seconds``).
        shape = (len(sigma), len(m_axis), eig.shape[0])
        rate_drag = np.zeros(shape)
        if d.upper_drag_timescale is not None:
            rate_drag = np.broadcast_to(
                (w / d.upper_drag_timescale) * (m_axis == 0)[None, :, None], shape)
        rate_diff = np.zeros(shape)
        if d.upper_diffusion_timescale is not None:
            rate_diff = np.broadcast_to(
                (w / d.upper_diffusion_timescale) * elap, shape)
        # Drag: vorticity and divergence only (the zonal-mean wind). Extra
        # diffusion: vorticity, divergence and temperature, as in SPEEDY.
        factor_wind = 1.0 / (1.0 + self.dt_seconds * (rate_drag + rate_diff))
        factor_temp = 1.0 / (1.0 + self.dt_seconds * rate_diff)

        def upper_dissipation(u, u_next):
            del u

            def scale(x, f):
                if not hasattr(x, "shape") or np.shape(x) != f.shape:
                    return x
                return x * f.astype(x.dtype)

            return u_next.replace(
                vorticity=scale(u_next.vorticity, factor_wind),
                divergence=scale(u_next.divergence, factor_wind),
                temperature_variation=scale(
                    u_next.temperature_variation, factor_temp),
            )
        return upper_dissipation

    def _build_filters(self):
        diffuse_div = self._make_diffusion_fn(
            self.diffusion.div_timescale,
            self.diffusion.div_order,
            replace_fn=lambda u_next, u_temp: u_next.replace(divergence=u_temp.divergence),
            level_orders=self.diffusion.level_orders_div,
        )
        # Vorticity and the tracers (humidity included) share one filter unless
        # the config gives the tracers their own timescale or order (``q_timescale``,
        # ``q_order``),
        # in which case each gets a filter that replaces only its own field.
        split_q = (self.diffusion.q_timescale is not None
                   or self.diffusion.q_order is not None)
        q_tau = (self.diffusion.vor_q_timescale
                 if self.diffusion.q_timescale is None
                 else self.diffusion.q_timescale)
        q_order = (self.diffusion.vor_q_order
                   if self.diffusion.q_order is None
                   else self.diffusion.q_order)
        diffuse_vor_q = self._make_diffusion_fn(
            self.diffusion.vor_q_timescale,
            self.diffusion.vor_q_order,
            replace_fn=(
                (lambda u_next, u_temp: u_next.replace(
                    vorticity=u_temp.vorticity))
                if split_q else
                (lambda u_next, u_temp: u_next.replace(
                    vorticity=u_temp.vorticity,
                    tracers=dict(u_temp.tracers),
                ))),
            level_orders=self.diffusion.level_orders_vor_q,
        )
        diffuse_q = None if not split_q else self._make_diffusion_fn(
            q_tau,
            q_order,
            replace_fn=lambda u_next, u_temp: u_next.replace(
                tracers=dict(u_temp.tracers)),
            level_orders=self.diffusion.level_orders_vor_q,
        )
        if split_q:
            diffuse_vor, diffuse_tracers = diffuse_vor_q, diffuse_q

            def diffuse_vor_q(u, u_next):
                return diffuse_tracers(u, diffuse_vor(u, u_next))
        diffuse_temp = self._make_diffusion_fn(
            self.diffusion.temp_timescale,
            self.diffusion.temp_order,
            replace_fn=lambda u_next, u_temp: u_next.replace(
                temperature_variation=u_temp.temperature_variation,
            ),
            level_orders=self.diffusion.level_orders_temp,
        )
        # The three diffusions act on disjoint fields, so their order does
        # not matter to them; temperature goes first so the frictional heating
        # below is added after it and is not itself diffused (as in CAM-SE's
        # ``advance_hypervis``, which heats after the hyperviscosity step).
        filters = [self._conserve_global_mean_ps, diffuse_temp]
        if self._frictional_heating:
            def diffuse_momentum_with_heating(u, u_next):
                diffused = diffuse_vor_q(u, diffuse_div(u, u_next))
                return self._add_frictional_heating(u_next, diffused)
            filters.append(diffuse_momentum_with_heating)
        else:
            filters += [diffuse_div, diffuse_vor_q]
        upper = self._make_upper_dissipation_filter()
        if upper is not None:
            filters.append(upper)
        if self._nodal_tracers:
            # Modal hyperdiffusion masks are shaped like the spectral basis —
            # meaningless (and shape-incompatible) for the nodal tracers the
            # SL core carries. Wrap every filter so nodal tracers pass
            # through untouched (their smoothing is the SL interpolation +
            # quasi-monotone limiter, by design).
            filters = [
                primitive_equations.step_filter_excluding_nodal_tracers(
                    f, self._nodal_tracers,
                )
                for f in filters
            ]
        return filters

    def _add_frictional_heating(self, before, after):
        """Return the kinetic energy the momentum diffusion removed as heat.

        The heating is local, ``dT = -dK / c_p`` with ``dK = (|v_after|^2 -
        |v_before|^2) / 2`` on the grid (the winds the physics sees), as CAM
        heats after its hyperviscosity (``prim_advance_mod.F90::
        advance_hypervis``) and its Eulerian core after its horizontal
        diffusion (``spegrd.F90``'s call of ``difcor``). The heating is added to the modal temperature, and the
        projection onto the truncation drops the part of ``dK`` it cannot
        hold (``dK`` is quadratic in the winds, so it reaches wavenumbers the
        truncation does not). That part is returned as a uniform temperature
        increment, so the column ``c_p T + K`` integrated over the globe, with
        the same Gaussian quadrature and layer masses the mass fixers use,
        is unchanged by diffusion plus heating to round-off.
        """
        grid = self.coords.horizontal
        # The wind increment comes from the modal increment (the transform is
        # linear), not from differencing two gridpoint winds: the diffusion
        # barely touches the energetic large scales, so that difference would
        # cancel to float32 noise. dK = du.(u0 + du/2) is then exact.
        u0, v0 = vor_div_to_uv_nodal(grid, before.vorticity, before.divergence)
        du, dv = vor_div_to_uv_nodal(grid, after.vorticity - before.vorticity,
                                     after.divergence - before.divergence)
        dk = du * (u0 + 0.5 * du) + dv * (v0 + 0.5 * dv)
        heat_modal = grid.to_modal(-dk / self._cp)
        weight = (self._nodal_tracer_column_weight(after)
                  * jnp.asarray(grid.quadrature_weights))
        deficit = (-jnp.sum(dk * weight)
                   - self._cp * jnp.sum(grid.to_nodal(heat_modal) * weight))
        offset = deficit / (self._cp * jnp.sum(weight))
        heat_modal = heat_modal + offset * grid.to_modal(jnp.ones_like(dk[:1]))
        return after.replace(
            temperature_variation=after.temperature_variation
            + heat_modal.astype(after.temperature_variation.dtype))

    def _modal_diffusion_correction(self, correction) -> dict:
        """Project the physics' gridpoint diffusion corrections onto the spectral basis.

        Only fields this core's filters diffuse are kept: a nodal humidity
        (semi-Lagrangian ``nodal_humidity``) is not hyperdiffused, so a
        correction to it would be added and removed with nothing between.
        """
        if not correction:
            return {}
        unknown = set(correction) - {"temperature", "specific_humidity"}
        if unknown:
            raise ValueError(
                "diffusion_correction may name 'temperature' and "
                f"'specific_humidity' only, got {sorted(unknown)}")
        grid = self.coords.horizontal
        modal = {}
        if "temperature" in correction:
            # Temperature crosses the state bridge in kelvin unscaled.
            modal["temperature"] = grid.to_modal(correction["temperature"])
        if ("specific_humidity" in correction
                and "specific_humidity" not in self._nodal_tracers):
            modal["specific_humidity"] = grid.to_modal(
                self._physics_specs.nondimensionalize(
                    correction["specific_humidity"] * units.dimensionless))
        return modal

    @staticmethod
    def _shift_diffused_fields(state, modal_correction, sign):
        """Add (``sign=1``) or remove (``-1``) the modal diffusion corrections."""
        if "temperature" in modal_correction:
            t = state.temperature_variation
            state = state.replace(temperature_variation=t + sign * modal_correction[
                "temperature"].astype(t.dtype))
        if "specific_humidity" in modal_correction:
            tracers = dict(state.tracers)
            q = tracers["specific_humidity"]
            tracers["specific_humidity"] = q + sign * modal_correction[
                "specific_humidity"].astype(q.dtype)
            state = state.replace(tracers=tracers)
        return state

    # ------------------------------------------------------------------
    # Dynamics step (SL Crank-Nicolson RK2 or Eulerian IMEX-RK SIL3)
    # ------------------------------------------------------------------

    def _build_dynamics_step_fn(self):
        """Build the dynamics step (SL Crank–Nicolson RK2, or Eulerian IMEX-RK SIL3).

        The op-split caller adds the physics dynamics-tendency to the state
        forward-Euler-style before invoking this; the integrator advances
        ``state.sim_time`` by ``dt`` and applies its stages. The
        semi-Lagrangian path uses the self-starting two-stage
        ``semi_lagrangian_crank_nicolson_rk2`` (not SETTLS): it carries no
        cross-step departure memory, so jcm's chunked ``lax.scan`` /
        checkpoint-resume structure works unchanged. The Eulerian path uses
        dinosaur's IMEX-RK SIL3 — also single-step, so the same holds.
        """
        if self._advection == EULERIAN:
            return dinosaur.time_integration.imex_rk_sil3(self._primitive, self._dt)
        return dinosaur.time_integration.semi_lagrangian_crank_nicolson_rk2(
            self._primitive, self._dt,
            off_centering=self.off_centering,
        )

    # ------------------------------------------------------------------
    # DynamicalCore protocol implementation
    # ------------------------------------------------------------------

    def initial_state(
        self,
        physics_state: PhysicsState | None,
        *,
        sim_time: float = 0.0,
        random_seed: int = 0,
        tracer_specs: Mapping[str, Any] | None = None,
    ) -> State:
        """Build a dinosaur :class:`State` to seed the integration.

        Identical semantics to :meth:`Model.initial_state`. If
        ``physics_state`` is provided it is round-tripped through
        :func:`physics_state_to_dynamics_state`; otherwise the
        ``isothermal_rest_atmosphere`` default state is used with a small
        per-cell pressure perturbation seeded by ``random_seed``.
        """
        specs = dict(tracer_specs) if tracer_specs is not None else dict(self.tracer_specs)

        if physics_state is not None:
            state = physics_state_to_dynamics_state(
                physics_state, self._primitive, tracer_specs=specs,
                nodal_tracers=self._nodal_tracers,
            )
        else:
            state = self._default_state_fn(jax.random.PRNGKey(random_seed))
            # Sigma coords store ``log(P_s / p0)``; hybrid coords store
            # ``log(P_s in Pa)`` directly. Normalize only on the sigma path.
            if not isinstance(self.coords.vertical, HybridCoordinates):
                state.log_surface_pressure = self.coords.horizontal.to_modal(
                    self.coords.horizontal.to_nodal(state.log_surface_pressure)
                    - jnp.log(self._physics_specs.nondimensionalize(self.constants.p0 * units.pascal))
                )
            q0 = 0.0 * primitive_equations_states.gaussian_scalar(
                self.coords, self._physics_specs,
            )
            if 'specific_humidity' in self._nodal_tracers:
                q0 = self.coords.horizontal.to_nodal(q0)
            state.tracers = {'specific_humidity': q0}

        # Seed any required tracers not already present in ``state.tracers``.
        # Nodal tracers live on the gridpoint lat-lon grid (the whole point:
        # no spectral representation), so their seed is a nodal constant.
        nodal_ones = None
        if self._nodal_tracers:
            nlev = self.coords.vertical.layers
            nodal_ones = jnp.ones((nlev,) + self.coords.horizontal.nodal_shape)
        for spec in specs.values():
            if spec.name in state.tracers:
                continue
            if spec.name in self._nodal_tracers:
                state.tracers[spec.name] = spec.initial_value * nodal_ones
            else:
                state.tracers[spec.name] = (
                    spec.initial_value
                    * jnp.ones_like(state.tracers['specific_humidity'])
                )

        # replace(), not State(**state.asdict(), sim_time=...): asdict()
        # keeps the sim_time key whenever it is non-None, and the splat
        # form then raises duplicate-kwarg (same hazard as with_sim_time).
        return state.replace(sim_time=sim_time)

    def to_physics_state(self, state: State) -> PhysicsState:
        physics_state = dynamics_state_to_physics_state(
            state, self._primitive, tracer_specs=self.tracer_specs,
            nodal_tracers=self._nodal_tracers,
        )
        physics_state = self._clean_tracers(physics_state)
        # Then pin the cleaned gridpoint state to dinosaur's "physics" sharding
        # before it crosses into the (dycore-agnostic) physics packages. That
        # spec (``P(None, ('x', 'z'), 'y')``) replicates the vertical axis so
        # every column lives wholly on one device, and carries the device split
        # on longitude/latitude instead — the layout column physics wants, since
        # each column is independent. The dycore itself runs on
        # ``dycore_partition_spec`` (``P('z', 'x', 'y')``); the modal→nodal
        # transform here is where the two layouts meet. Under the recommended
        # longitude-only mesh ``(N, 1, 1)`` the two specs coincide, so this is
        # a free relabelling rather than a reshard. No-op without an
        # ``spmd_mesh``. See docs/source/design/parallelization.md.
        return self.coords.with_physics_sharding(physics_state)

    def after_physics_state(self, state: State,
                            physics_tendency: PhysicsTendency | None) -> PhysicsState:
        """Gridpoint state the dynamics starts from: ``state + dt·T(P)``.

        ``T`` is this core's own projection of the gridpoint tendency
        (:func:`physics_tendency_to_dynamics_tendency`: temperature, humidity
        and the modal tracers go through the spectral transform, which drops
        what the truncation cannot hold; the semi-Lagrangian tracers stay
        nodal). The sum is formed exactly as :meth:`step` forms it
        (:meth:`_apply_physics_tendency`) and converted back to gridpoint
        WITHOUT the tracer filter of :meth:`to_physics_state`: the filter
        cleans what physics receives, whereas this is the state the dynamics
        actually advances from. With no tracer filter configured,
        ``after_physics_state(state, P) − (to_physics_state(state) + dt·P)``
        is therefore exactly the projection residual ``dt·(T(P) − P)``, and a
        consumer that differences against the next step's state counts none of
        it as dynamics.
        """
        state_after_physics = self._apply_physics_tendency(state, physics_tendency)
        physics_state = dynamics_state_to_physics_state(
            state_after_physics, self._primitive, tracer_specs=self.tracer_specs,
            nodal_tracers=self._nodal_tracers,
        )
        return self.coords.with_physics_sharding(physics_state)

    def _apply_physics_tendency(self, state: State,
                                physics_tendency: PhysicsTendency | None) -> State:
        """Forward-Euler add the projected physics tendency (Lie split a)."""
        if physics_tendency is None:
            return state
        # The tendency comes back from physics in the "physics" sharding;
        # pin it explicitly so the gridpoint→modal transform inside
        # ``physics_tendency_to_dynamics_tendency`` reshards from a known
        # layout rather than whatever GSPMD happened to infer. No-op
        # without an ``spmd_mesh``.
        physics_tendency = self.coords.with_physics_sharding(physics_tendency)
        dyn_tendency = physics_tendency_to_dynamics_tendency(
            physics_tendency, self._primitive, tracer_specs=self.tracer_specs,
            nodal_tracers=self._nodal_tracers,
        )
        return state + self._dt * dyn_tendency

    def _clean_tracers(self, physics_state: PhysicsState) -> PhysicsState:
        """Apply the optional ``tracer_filter`` to the gridpoint tracers."""
        # Clean the gridpoint tracers as we hand them to the physics. A spectral
        # projection of a sharp, near-zero tracer source rings into negatives
        # (unphysical for aerosol microphysics / activation / optics); the
        # optional ``tracer_filter`` floors them here, dycore-side, so neither
        # the operator split nor the physics need to know about it. ``dp`` is the
        # per-layer air mass (∝ Δp) the mass-conserving rescale weights by, built
        # from this core's own (a, b) half-levels and the column surface
        # pressure. No-op (returns the state unchanged) when no filter is set or
        # there are no tracers.
        if self.tracer_filter is not None and physics_state.tracers:
            ps = physics_state.normalized_surface_pressure * self.constants.p0
            bcast = (slice(None),) + (jnp.newaxis,) * ps.ndim
            pressure_half = self._a_half[bcast] + self._b_half[bcast] * ps[jnp.newaxis, ...]
            dp = jnp.diff(pressure_half, axis=0)            # (nlev, *horiz)
            physics_state = physics_state.copy(
                tracers=self.tracer_filter(physics_state.tracers, dp),
            )
        return physics_state

    def physics_field_names(self) -> tuple[str, ...]:
        """Declare the enabled per-step dycore-side diagnostic fields."""
        names = []
        if self.compute_frontogenesis:
            names.append("frontogenesis")
        if self.compute_omega:
            names.append("omega")
        return tuple(names)

    def _compute_omega(self, state: State) -> jnp.ndarray:
        """Pressure vertical velocity omega = Dp/Dt [Pa/s] at level centres.

        Diagnosed from the modal state via dinosaur's own diagnostic-state
        computation, so the divergence, ``v . grad(ln ps)`` and vertical
        mass flux are exactly the ones the dynamics integrates. On hybrid
        levels (p = a + b ps):

            omega_k = b_k ps (v . grad ln ps)_k + b_k (dps/dt)
                      + (M_{k-1/2} + M_{k+1/2}) / 2

        with ``M = eta_dot dp/deta`` the boundary mass flux and
        ``dps/dt = -sum_k div(v dp)_k`` from continuity. On pure sigma
        levels (a = 0, b = sigma, M = sigma_dot ps) the same expression
        reduces to the classic ``omega = ps (sigma_dot + sigma d ln ps/dt)``,
        which is what the sigma branch computes directly. Returned
        dimensionalized, shape ``(nlev, nlon, nlat)``.
        """
        to_nodal = self.coords.horizontal.to_nodal
        vertical = self.coords.vertical
        # Omega needs no tracers, and under semi-Lagrangian advection the
        # extra tracers are stored NODAL, so the diagnostic-state helpers'
        # unconditional to_nodal over state.tracers would both crash (shape
        # mismatch) and waste one transform per tracer. Strip them.
        state = state.replace(tracers={})
        # Surface pressure in NONDIM PRESSURE units, (1, nlon, nlat) so the
        # leading axis broadcasts against (nlev, ...). The two coordinate
        # families store different conventions (see state_bridge): hybrid
        # keeps ``log(P_s)`` in nondim Pa directly, but sigma keeps the
        # NORMALIZED ``log(P_s / p0)`` (the sigma dynamics only ever use
        # grad/d-dt of log ps, which the scale cancels out of), so the
        # sigma path must restore the p0 factor here or omega comes out
        # ~1e5 too small (Codex P1 on #606).
        ps = jnp.exp(to_nodal(state.log_surface_pressure))
        if not isinstance(vertical, HybridCoordinates):
            ps = ps * self._physics_specs.nondimensionalize(
                self.constants.p0 * units.pascal)
        if isinstance(vertical, HybridCoordinates):
            # The primitive operator's nondim_coords, not self.coords: the
            # (a, b) tables must be nondimensionalized consistently with
            # the state's log_surface_pressure. Under jcm's SI scale the
            # two coincide numerically, but only nondim_coords is correct
            # by construction under any scale.
            ds = primitive_equations.compute_diagnostic_state_hybrid(
                state, self._primitive.nondim_coords)
            delta_b = vertical.sigma_thickness[:, jnp.newaxis, jnp.newaxis]
            b_bounds = jnp.asarray(vertical.b_boundaries)
            b_full = 0.5 * (b_bounds[:-1] + b_bounds[1:])[
                :, jnp.newaxis, jnp.newaxis]
            div_v_dp = (ds.layer_pressure_thickness * ds.divergence
                        + delta_b * ps * ds.u_dot_grad_log_sp)
            dps_dt = -jnp.sum(div_v_dp, axis=0, keepdims=True)
            mass_flux = ds.mass_flux_full  # (nlev+1, ...), zero at both ends
            omega = (b_full * ps * ds.u_dot_grad_log_sp
                     + b_full * dps_dt
                     + 0.5 * (mass_flux[:-1] + mass_flux[1:]))
        else:
            ds = primitive_equations.compute_diagnostic_state_sigma(
                state, self.coords)
            sigma = jnp.asarray(vertical.centers)[:, jnp.newaxis, jnp.newaxis]
            thickness = jnp.asarray(vertical.layer_thickness)[
                :, jnp.newaxis, jnp.newaxis]
            dlnps_dt = -jnp.sum(
                thickness * (ds.divergence + ds.u_dot_grad_log_sp),
                axis=0, keepdims=True)
            # sigma_dot lives on the nlev-1 inner boundaries; zero at the
            # top and bottom, centred average to the layer midpoints.
            sigma_dot = jnp.pad(ds.sigma_dot_full, [(1, 1), (0, 0), (0, 0)])
            sigma_dot_c = 0.5 * (sigma_dot[:-1] + sigma_dot[1:])
            omega = ps * (sigma_dot_c
                          + sigma * (ds.u_dot_grad_log_sp + dlnps_dt))
        return self._physics_specs.dimensionalize(
            omega, units.pascal / units.second).m

    def physics_fields(self, state, physics_state) -> dict:
        """Compute the enabled dycore-side diagnostics on the nodal grid.

        Frontogenesis (when ``compute_frontogenesis``):

        Uses the already-projected gridpoint ``physics_state`` (SI units):
        theta = T (p0/p)^kappa with the hybrid/sigma mid-level pressures
        from this core's own (a, b) coefficients, then the centred
        finite-difference frontogenesis of :func:`jcm.physics.
        gravity_waves.spectral.frontogenesis.frontogenesis_function`
        (a pure lat-lon function; importing it here is a deliberate
        dycore->shared-math dependency, mirroring CAM where the SE dycore
        owns ``compute_frontogenesis``). A spectral-gradient
        implementation is a possible upgrade — the FD version is
        second-order, and fields are smooth at the truncation scale.

        Omega (when ``compute_omega``): see :meth:`_compute_omega`.
        """
        if not (self.compute_frontogenesis or self.compute_omega):
            return {}
        out: dict = {}
        dtype = physics_state.temperature.dtype
        if self.compute_frontogenesis:
            from jcm.physics.gravity_waves.spectral.frontogenesis import (
                frontogenesis_function,
            )
            p0 = float(self.constants.p0)
            ps = physics_state.normalized_surface_pressure * p0
            a_full = 0.5 * (self._a_half[:-1] + self._a_half[1:])
            b_full = 0.5 * (self._b_half[:-1] + self._b_half[1:])
            shape = (-1,) + (1,) * ps.ndim
            p_full = (a_full.reshape(shape)
                      + b_full.reshape(shape) * ps[jnp.newaxis])
            kappa = float(self.constants.akap)
            theta = physics_state.temperature * (p0 / p_full) ** kappa
            frontgf = frontogenesis_function(
                physics_state.u_wind, physics_state.v_wind, theta,
                lons=jnp.asarray(self.coords.horizontal.longitudes),
                lats=jnp.asarray(self.coords.horizontal.latitudes),
            )
            out["frontogenesis"] = frontgf.astype(dtype)
        if self.compute_omega:
            out["omega"] = self._compute_omega(state).astype(dtype)
        return out

    def step(
        self,
        state: State,
        physics_tendency: PhysicsTendency | None,
        diffusion_correction: Mapping[str, Any] | None = None,
    ) -> State:
        """Advance ``state`` by one ``dt``.

        Order: forward-Euler add of the physics dynamics-tendency →
        semi-Lagrangian Crank-Nicolson RK2 dynamics step (inside which the
        local Bermejo–Conde fixer already restores each nodal tracer's mass
        at the departure points that produced the error, if
        :attr:`local_mass_fixer` is on — see
        :mod:`jcm.dycore.dinosaur.tracer_mass_fixer`) → spectral filters →
        (semi-Lagrangian only) the global mass fixers.

        ``diffusion_correction`` (gridpoint ``"temperature"`` [K] and/or
        ``"specific_humidity"`` [kg/kg], ``(nlev, lon, lat)``) is added to
        those fields before the filters and removed after them, so they
        diffuse ``x + c`` rather than ``x``: SPEEDY's orographic correction
        (``time_stepping.f90``: ``t + tcorh*tcorv``, ``q + qcorh*qcorv``;
        :func:`jcm.physics.forcing.speedy_forcing.diffusion_correction`).

        SL transport does not conserve ``∫ q·dp`` (dinosaur's own validation
        test says so), so after the filters every SL-transported water and
        tracer species gets its global mass restored to the post-physics,
        pre-transport value: the nodal tracers — humidity among them under
        :attr:`nodal_humidity` — through :meth:`_fix_nodal_tracer_mass`, a
        modal ``specific_humidity`` through :meth:`_fix_humidity_mass`.
        Without a fixer on humidity its transport error is never removed, and the global water budget
        carries it as a source the physics never sees (P − E ≠ −dPW/dt). For
        the nodal tracers the local fixer already closes almost all of the
        error inside the transport step, so this global pass is now mostly a
        round-off-sized residual rather than the correction itself (#1062).
        The Eulerian step is flux-consistent and runs no fixer. See
        docs/source/design/tracer_mass_conservation.md.
        """
        state_after_physics = self._apply_physics_tendency(state, physics_tendency)
        state_after_dyn = self._dynamics_step_fn(state_after_physics)
        state_next = state_after_dyn
        correction = self._modal_diffusion_correction(diffusion_correction)
        if correction:
            state_next = self._shift_diffused_fields(state_next, correction, 1)
        for f in self._filters:
            state_next = f(state, state_next)
        if correction:
            state_next = self._shift_diffused_fields(state_next, correction, -1)
        if self._advection != SEMI_LAGRANGIAN:
            return state_next
        if self._nodal_tracers and self._sl_options.get("mass_fixer", True):
            # The quasi-monotone limiter rectifies the SL error into
            # systematic CREATION where removal digs sharp minima — the #713
            # budget gauge measured it at >10% of the dust emission rate on
            # dev and unbounded once stronger sinks sharpened the fields.
            state_next = self._fix_nodal_tracer_mass(
                state_after_physics, state_next,
            )
        if self.humidity_mass_fixer and not self.nodal_humidity:
            # A nodal humidity is one of ``_nodal_tracers`` and was fixed
            # above with them.
            state_next = self._fix_humidity_mass(
                state_after_physics, state_next,
            )
        return state_next

    def _nodal_tracer_column_weight(self, state) -> jnp.ndarray:
        """Per-cell air-mass weight ``dp`` [nondim] for the mass-fixer integrals."""
        ps = jnp.exp(
            self.coords.horizontal.to_nodal(state.log_surface_pressure)
        )  # (1, lon, lat)
        vert = self.coords.vertical
        if isinstance(vert, HybridCoordinates):
            a = jnp.asarray(vert.a_boundaries)
            b = jnp.asarray(vert.b_boundaries)
            da = (a[1:] - a[:-1])[:, None, None]
            db = (b[1:] - b[:-1])[:, None, None]
            return da + db * ps
        sigma = jnp.asarray(vert.boundaries)
        return (sigma[1:] - sigma[:-1])[:, None, None] * ps

    def _fix_nodal_tracer_mass(self, state_ref, state_new):
        """ECMWF-style proportional global mass fixer for the SL tracers (#713).

        Semi-Lagrangian interpolation does not conserve ``∫ q·dp`` — and
        with the quasi-monotone limiter the error is one-signed wherever a
        strong sink leaves sharp minima (clipping interpolation
        undershoots at a minimum can only ADD mass), which is exactly the
        state strong scavenging/sedimentation produces. Each nodal tracer
        is therefore rescaled by one global factor per step so its
        post-transport mass equals the post-physics pre-transport value
        (Diamantakis & Flemming 2014, the proportional fixer): positivity
        and the spatial distribution are preserved, and the correction is
        spread in proportion to the field itself.

        The factor is clipped to [2/3, 1.5]: per-step interpolation error
        is O(1e-3); a factor outside that band means something other than
        transport error (a genuinely empty field spinning up, a physics
        bug) and must surface in the ``budget_dyn_*`` gauge rather than
        be silently absorbed here.

        Being global, the factor returns whatever mass error reaches it in
        proportion to the tracer everywhere, so it would move mass from
        smooth regions to patchy ones if it had to redistribute the
        limiter's creation itself. With :attr:`local_mass_fixer` on (the
        default — :mod:`jcm.dycore.dinosaur.tracer_mass_fixer`, #1062) that
        creation is already returned at the departure points that produced
        it, inside the transport step, and this pass only closes the
        round-off-sized remainder its weights could not absorb.

        Tracers declared ``TracerSpec(conserved=False)`` are skipped (see
        :attr:`mass_fixed_tracers`): their physics imposes a value, so the
        pre-transport mass is not a target for them.
        """
        w = jnp.asarray(self.coords.horizontal.quadrature_weights)
        dp_ref = self._nodal_tracer_column_weight(state_ref)
        dp_new = self._nodal_tracer_column_weight(state_new)
        tracers = dict(state_new.tracers)
        for name in self.mass_fixed_tracers:
            q_ref = state_ref.tracers[name]
            q_new = tracers[name]
            target = jnp.sum(q_ref * dp_ref * w)
            current = jnp.sum(q_new * dp_new * w)
            tracers[name] = q_new * _proportional_mass_scale(
                target, current, q_new.dtype)
        return state_new.replace(tracers=tracers)

    def _fix_humidity_mass(self, state_ref, state_new):
        """Proportional global mass fixer for the modal ``specific_humidity``.

        The same fixer as :meth:`_fix_nodal_tracer_mass` (one global factor,
        restoring ``∫ q·dp`` to its post-physics, pre-transport value),
        applied to humidity, which the SL core keeps modal for the implicit
        q↔Tv coupling. The integral is taken over the gridpoint field
        (``to_nodal`` of the modal coefficients, the same Gaussian
        quadrature and ``dp`` as the nodal tracers), and the factor scales
        the modal coefficients: the transform is linear, so the gridpoint
        field — and its integral — scale exactly.

        The fixer's job is the residual of a transport that is already
        accurate (cubic vertical interpolation leaves ~1e-3 of the linear
        error); it is not a substitute for that accuracy, because one global
        factor cannot undo an error that is spatially structured. A no-op
        (factor exactly 1) on a dry or cold-start-empty humidity field.
        """
        name = "specific_humidity"
        if name not in state_new.tracers:
            return state_new
        to_nodal = self.coords.horizontal.to_nodal
        w = jnp.asarray(self.coords.horizontal.quadrature_weights)
        q_new = state_new.tracers[name]
        target = jnp.sum(to_nodal(state_ref.tracers[name])
                         * self._nodal_tracer_column_weight(state_ref) * w)
        current = jnp.sum(to_nodal(q_new)
                          * self._nodal_tracer_column_weight(state_new) * w)
        scale = _proportional_mass_scale(target, current, q_new.dtype)
        return state_new.replace(
            tracers={**state_new.tracers, name: q_new * scale})

    def sim_time(self, state: State) -> jnp.ndarray:
        return state.sim_time

    def with_sim_time(self, state: State, sim_time) -> State:
        # replace() rather than State(**state.asdict(), ...): the state
        # already carries a sim_time key, so the splat form raises
        # duplicate-kwarg once sim_time is non-None (asdict only drops it
        # when None).
        return state.replace(sim_time=jnp.asarray(sim_time))

    # ------------------------------------------------------------------
    # Output & terrain
    # ------------------------------------------------------------------

    def to_xarray(self, predictions: Predictions, times, *,
                  additional_coords=None, physics=None):
        """Convert a saved trajectory to an :class:`xarray.Dataset`.

        The same Dataset :meth:`jcm.predictions.ModelPredictions.to_xarray`
        builds for a dinosaur run, before the time bounds, cell methods and
        provenance it adds: this is where that conversion lives
        (:func:`jcm.predictions.gridded_trajectory_dataset`), and
        ``ModelPredictions`` delegates here. Physics diagnostics are named by
        ``physics``, else by :attr:`output_physics` — the physics the
        :class:`~jcm.model.Model` composed this dycore with — so a direct
        ``model.dycore.to_xarray(predictions, labels)`` writes the variables
        the model's own output does. ``times`` must be the frames' exact
        ``datetime64`` labels; they are kept as given.

        The result is put through :func:`jcm.cf_metadata.finalize_output`, so
        this shares the surface-first vertical convention and CF metadata with
        every other backend rather than handing back the physics-internal
        TOA-first frame.
        """
        # Deferred: jcm.predictions imports the dycore protocol module.
        from jcm.predictions import gridded_trajectory_dataset

        return gridded_trajectory_dataset(
            predictions, times, coords=self.coords,
            physics=physics if physics is not None else self.output_physics,
            additional_coords=additional_coords,
        )

    def build_terrain(self, *, source_file=None, **kwargs) -> TerrainData:
        """Construct a :class:`TerrainData` against the dinosaur basis.

        Phase-1 implementation forwards to :class:`TerrainData` classmethods.
        The dinosaur-flavoured spectral truncation already lives in
        ``TerrainData.from_coords``/``from_file`` today; a subsequent PR will
        move that logic in here so the symmetric pyses backend can do its own
        SE projection in its own ``build_terrain``.
        """
        if source_file is None:
            return TerrainData.aquaplanet(self.coords)
        envelope = kwargs.pop("orog_envelope_wavenumber", None)
        if envelope is not None:
            return TerrainData.from_file(
                source_file, coords=self.coords,
                orog_envelope_wavenumber=envelope, **kwargs,
            )
        return TerrainData.from_coords(
            self.coords, terrain_file=source_file, **kwargs,
        )

    def required_tracers_ok(self, specs: Sequence[Any]) -> None:
        # No native restriction; dinosaur can carry any TracerSpec the
        # physics package declares.
        return None
