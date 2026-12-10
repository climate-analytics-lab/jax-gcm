"""Dycore-agnostic physics interface types and helpers.

This module defines the gridpoint-space data structures that physics packages
consume and produce — :class:`PhysicsState` and :class:`PhysicsTendency` — and
the :class:`Physics` base class that they implement.

It is **dycore-agnostic**: no spectral transforms or ``dinosaur`` symbols
appear here. The actual dycore↔physics conversion is owned by each backend
under ``jcm/dycore/<backend>/state_bridge.py`` (see
:mod:`jcm.dycore.dinosaur.state_bridge` for the canonical example).
"""

import copy
import logging
from collections.abc import Mapping, MutableMapping
from typing import Any, Callable, Dict, Optional, Tuple, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
import tree_math
from jax import tree_util

from jcm import constants as physical_constants
from jcm.forcing import ForcingData
from jcm.terrain import TerrainData

# The cross-step physics carry threaded through the integration scan. In the
# operator-split path (issue #471) the carry is built once at ``Model``
# construction time by :meth:`Physics.initial_carry_state` and threaded
# through ``Model.run / .resume`` as an explicit pytree.
#
# Today the carry is a ``dict`` of typed sub-structs keyed by name
# (``radiation``, ``vertical_diffusion``, ``clouds``, …). The alias documents
# intent and gives a single name to update if/when we promote the carry to a
# typed ``@tree_math.struct``.
PhysicsCarryState: TypeAlias = Dict[str, Any]

#: Cross-step carry key for the previous step's POST-PHYSICS state: the
#: gridpoint state after the physics tendency was applied and before the
#: dynamics ran, as the dynamical core actually advanced from it
#: (:meth:`jcm.dycore.base.DynamicalCore.after_physics_state`), passed through
#: :func:`verify_state` so it is in the representation the physics receives
#: (a consumer differencing it against the next received state must not read
#: the entry clamp of a small negative as dynamics). The slot is a
#: dict ``{"temperature", "specific_humidity", "tracers": {name: ...},
#: "valid"}`` in the physics package's own layout, present only when a
#: composed term declares ``requires_post_physics_fields``. ``valid`` is a
#: scalar, 1 once :func:`record_post_physics_anchor` has written the slot and
#: 0 in the construction template, so a first step and a checkpoint that
#: predates the slot read as "no anchor". A host with no ``DynamicalCore`` —
#: :class:`~jcm.prescribed_state_model.PrescribedStateModel` — ALSO writes it
#: (#623 follow-up, Codex P1 round 5), via :func:`record_post_physics_anchor`'s
#: no-dycore default (the gridpoint forward-Euler :func:`add_physics_tendency`
#: rather than a dycore's own tendency representation — see that function's
#: docstring for the approximation this implies). Consumers:
#: :func:`jcm.physics.clouds.cloud_inputs.cloud_scheme_inputs` and the Tiedtke
#: convection (the dynamics part of its ``pqte``).
POST_PHYSICS_STATE_KEY = "_post_physics_state"

logger = logging.getLogger(__name__)


# ``PhysicsState`` is the *physics-facing* common gridpoint type. Every
# physics scheme — radiation, convection, vertical diffusion, surface flux
# — consumes winds in physical space, so the boundary is u/v. A dycore
# whose native prognostic representation is something else (e.g. spectral
# vorticity / divergence for the dinosaur backend) is free to do so — the
# conversion to u/v happens inside the dycore's ``to_physics_state`` and
# is not visible to physics packages.


#: The array types a diagnostics flattening publishes: device arrays, and the
#: host arrays the same predictions hold after ``jax.device_get`` (a pytree
#: fetched to the host must serialize to the same variables).
OUTPUT_ARRAY_TYPES = (jax.Array, np.ndarray)


@tree_math.struct
class PhysicsState:
    u_wind: jnp.ndarray
    v_wind: jnp.ndarray
    temperature: jnp.ndarray
    specific_humidity: jnp.ndarray
    geopotential: jnp.ndarray
    normalized_surface_pressure: jnp.ndarray  # Normalized by global mean sea level pressure
    tracers: Dict[str, jnp.ndarray]  # Additional tracers beyond specific_humidity

    def __init__(self, u_wind, v_wind, temperature, specific_humidity, geopotential, normalized_surface_pressure, tracers=None):
        """Initialize PhysicsState with atmospheric variables."""
        self.u_wind = u_wind
        self.v_wind = v_wind
        self.temperature = temperature
        self.specific_humidity = specific_humidity
        self.geopotential = geopotential
        self.normalized_surface_pressure = normalized_surface_pressure
        self.tracers = tracers if tracers is not None else {}

    @classmethod
    def zeros(cls, shape, u_wind=None, v_wind=None, temperature=None, specific_humidity=None, geopotential=None, normalized_surface_pressure=None, tracers=None):
        return cls(
            u_wind if u_wind is not None else jnp.zeros(shape),
            v_wind if v_wind is not None else jnp.zeros(shape),
            temperature if temperature is not None else jnp.zeros(shape),
            specific_humidity if specific_humidity is not None else jnp.zeros(shape),
            geopotential if geopotential is not None else jnp.zeros(shape),
            normalized_surface_pressure if normalized_surface_pressure is not None else jnp.zeros(shape[1:]),
            tracers if tracers is not None else {}
        )

    @classmethod
    def ones(cls, shape, u_wind=None, v_wind=None, temperature=None, specific_humidity=None, geopotential=None, normalized_surface_pressure=None, tracers=None):
        return cls(
            u_wind if u_wind is not None else jnp.ones(shape),
            v_wind if v_wind is not None else jnp.ones(shape),
            temperature if temperature is not None else jnp.ones(shape),
            specific_humidity if specific_humidity is not None else jnp.ones(shape),
            geopotential if geopotential is not None else jnp.ones(shape),
            normalized_surface_pressure if normalized_surface_pressure is not None else jnp.ones(shape[1:]),
            tracers if tracers is not None else {}
        )

    def copy(self, u_wind=None, v_wind=None, temperature=None, specific_humidity=None, geopotential=None, normalized_surface_pressure=None, tracers=None):
        return PhysicsState(
            u_wind if u_wind is not None else self.u_wind,
            v_wind if v_wind is not None else self.v_wind,
            temperature if temperature is not None else self.temperature,
            specific_humidity if specific_humidity is not None else self.specific_humidity,
            geopotential if geopotential is not None else self.geopotential,
            normalized_surface_pressure if normalized_surface_pressure is not None else self.normalized_surface_pressure,
            tracers if tracers is not None else self.tracers,
        )

    def isnan(self):
        return tree_util.tree_map(jnp.isnan, self)

    def any_true(self):
        return tree_util.tree_reduce(lambda x, y: x or y, tree_util.tree_map(jnp.any, self))


PhysicsState.__doc__ = """Represents the state of the atmosphere in physical (nodal) space.

This structure holds the atmospheric variables on a grid, which are used as
inputs for the physics parameterizations. All fields are dimensional. In
particular, ``specific_humidity`` has one canonical representation throughout
the public physics API: the dimensionless mass fraction kg/kg. Backends and
legacy schemes with another native convention must convert at their boundary.

Attributes:
    u_wind : jnp.ndarray
        Zonal (east-west) component of wind.
    v_wind : jnp.ndarray
        Meridional (north-south) component of wind.
    temperature : jnp.ndarray
        Atmospheric temperature [K].
    specific_humidity : jnp.ndarray
        Mass of water vapor per unit mass of moist air [kg/kg].
    geopotential : jnp.ndarray
        Gravitational potential energy per unit mass [m2/s2].
    normalized_surface_pressure : jnp.ndarray
        Surface pressure normalized by a reference pressure p0.
"""


@tree_math.struct
class PhysicsTendency:
    u_wind: jnp.ndarray
    v_wind: jnp.ndarray
    temperature: jnp.ndarray
    specific_humidity: jnp.ndarray
    tracers: Dict[str, jnp.ndarray]  # Tendencies for additional tracers

    def __init__(self, u_wind, v_wind, temperature, specific_humidity, tracers=None):
        """Initialize PhysicsTendency with tendency fields."""
        self.u_wind = u_wind
        self.v_wind = v_wind
        self.temperature = temperature
        self.specific_humidity = specific_humidity
        self.tracers = tracers if tracers is not None else {}

    @classmethod
    def zeros(cls, shape, u_wind=None, v_wind=None, temperature=None, specific_humidity=None, tracers=None):
        return cls(
            u_wind if u_wind is not None else jnp.zeros(shape),
            v_wind if v_wind is not None else jnp.zeros(shape),
            temperature if temperature is not None else jnp.zeros(shape),
            specific_humidity if specific_humidity is not None else jnp.zeros(shape),
            tracers if tracers is not None else {}
        )

    @classmethod
    def ones(cls, shape, u_wind=None, v_wind=None, temperature=None, specific_humidity=None, tracers=None):
        return cls(
            u_wind if u_wind is not None else jnp.ones(shape),
            v_wind if v_wind is not None else jnp.ones(shape),
            temperature if temperature is not None else jnp.ones(shape),
            specific_humidity if specific_humidity is not None else jnp.ones(shape),
            tracers if tracers is not None else {}
        )

    def copy(self, u_wind=None, v_wind=None, temperature=None, specific_humidity=None, tracers=None):
        return PhysicsTendency(
            u_wind if u_wind is not None else self.u_wind,
            v_wind if v_wind is not None else self.v_wind,
            temperature if temperature is not None else self.temperature,
            specific_humidity if specific_humidity is not None else self.specific_humidity,
            tracers if tracers is not None else self.tracers,
        )


PhysicsTendency.__doc__ = """Represents the tendencies (rates of change) of physical variables.
These tendencies are computed by the physics parameterizations and are used
to update the model state over a time step. Fields use the same dimensional
conventions as :class:`PhysicsState` per second; specific humidity is therefore
kg/kg/s.

Attributes:
    u_wind : jnp.ndarray
        Tendency of the zonal wind component.
    v_wind : jnp.ndarray
        Tendency of the meridional wind component.
    temperature : jnp.ndarray
        Tendency of temperature.
    specific_humidity : jnp.ndarray
        Tendency of specific humidity [kg/kg/s].
    tracers : dict
        Tendencies of the additional tracers, keyed by tracer name.

Two tendencies add (or subtract) as a union over their ``tracers`` keys, a
missing key counting as zero: terms of one composition tend different tracer
sets, and none need declare the tendencies of the others. ``tree_math``'s own
arithmetic requires identical pytree structures, which would make every sum
of such terms an error, so the operators below align the key sets first.
Identical key sets take the unchanged ``tree_math`` path.
"""


def _align_tracer_keys(a: PhysicsTendency, b: PhysicsTendency):
    """Zero-fill each operand's missing tracer keys from the other's leaves."""
    if a.tracers.keys() == b.tracers.keys():
        return a, b
    fill = lambda src, ref: {  # noqa: E731
        k: src[k] if k in src else jnp.zeros_like(ref[k])
        for k in sorted(src.keys() | ref.keys())}
    return (a.copy(tracers=fill(a.tracers, b.tracers)),
            b.copy(tracers=fill(b.tracers, a.tracers)))


def _tendency_binary_op(vector_op):
    """Wrap a ``tree_math`` binary operator with tracer-key alignment."""
    def op(self, other):
        if isinstance(other, PhysicsTendency):
            self, other = _align_tracer_keys(self, other)
        return vector_op(self, other)
    op.__doc__ = vector_op.__doc__
    return op


# ``tree_math.struct`` puts its mixin first in the MRO, so the operators are
# replaced on the finished class rather than defined in its body.
PhysicsTendency.__add__ = _tendency_binary_op(PhysicsTendency.__add__)
PhysicsTendency.__sub__ = _tendency_binary_op(PhysicsTendency.__sub__)


class Physics:
    UNITS_TABLE_CSV_PATH = None
    cached_coords = None

    def units_table_paths(self) -> tuple:
        """Units/description CSVs to attach to ``to_xarray`` output.

        A container physics gathers the tables of the terms it holds, so
        each term ships the metadata for the diagnostics it publishes.
        """
        if self.UNITS_TABLE_CSV_PATH is None:
            return ()
        return (self.UNITS_TABLE_CSV_PATH,)

    def cache_coords(self, coords):
        return None

    def required_tracers(self):
        """Return a tuple of TracerSpec objects this physics needs in state.tracers.

        Default is empty — only ``specific_humidity`` is assumed. Composable
        physics packages override this to aggregate declarations from terms.
        """
        return ()

    def prognostic_carry_slots(self):
        """Carry keys holding prognostic state rather than diagnostics.

        Default is empty — a package whose whole cross-step carry is
        recomputed each step declares nothing. ``ComposablePhysics``
        aggregates the per-term declarations. A checkpoint restore refuses
        to seed or drop these when migrating a changed carry field set
        (``docs/source/design/checkpoint_compatibility.md``).
        """
        return ()

    def stable_time_step_minutes(self, coords) -> float | None:
        """Largest numerically-stable model time step (minutes), or ``None``.

        ``Model`` consults this when the user does not pass ``time_step`` and
        the Model is building its own dycore, so grid-dependent explicit-
        tendency stability limits (e.g. SPEEDY's surface drag in a thin
        bottom sigma layer) yield a stable default automatically. ``None``
        means "no physics-imposed limit" (the historical 30-minute default
        applies). ``ComposablePhysics`` aggregates per-term limits.
        """
        return None

    def preferred_advection(self) -> str | None:
        """Transport scheme this physics asks the dycore for, or ``None``.

        Consulted by :class:`~jcm.model.Model` for a dycore constructed with
        ``advection=None`` (see
        :meth:`jcm.dycore.dinosaur.dycore.DinosaurDycore.resolve_advection`).
        ``"eulerian"`` is honoured only when the physics carries no extra
        tracers; ``None`` means no preference (semi-Lagrangian).
        ``ComposablePhysics`` aggregates per-term preferences.
        """
        return None

    def preferred_frictional_heating(self) -> bool | None:
        """Whether the dycore should return its hyperdiffusion's KE loss as heat.

        Consulted by :class:`~jcm.model.Model` for a dycore whose
        :class:`~jcm.diffusion.DiffusionFilter` leaves ``frictional_heating``
        unset (see
        :meth:`jcm.dycore.dinosaur.dycore.DinosaurDycore.resolve_frictional_heating`).
        ``None`` means no preference (no heating). ``ComposablePhysics``
        aggregates per-term preferences.
        """
        return None

    def diffusion_correction(self, diagnostics, forcing, terrain) -> dict | None:
        """Gridpoint corrections the dycore adds to fields before diffusing them.

        A dycore that supports it (``DynamicalCore.supports_diffusion_correction``)
        hyperdiffuses ``x + c`` and subtracts ``c`` afterwards, for each field
        ``x`` named in the returned mapping (``"temperature"`` [K],
        ``"specific_humidity"`` [kg/kg]; each ``(nlev, *horiz)``). SPEEDY's
        orographic corrections are the case in point
        (:func:`jcm.physics.forcing.speedy_forcing.diffusion_correction`).
        :class:`~jcm.model.Model` calls this every step after the physics, with
        the step's diagnostics carry, forcing slice and terrain. ``None`` (the
        default) means no correction.
        """
        return None

    def required_dycore_fields(self):
        """Names of dycore-supplied fields this physics needs each step.

        See :meth:`jcm.dycore.base.DynamicalCore.physics_fields`.
        Default is empty; ``ComposablePhysics`` aggregates per-term
        declarations (``PhysicsTerm.requires_dycore_fields``).
        """
        return ()

    def post_physics_fields(self) -> tuple[str, ...]:
        """Fields of the post-physics state this physics carries to the next step.

        Names are ``"temperature"``, ``"specific_humidity"`` or tracer names.
        Non-empty means the host must hand every step's post-physics state to
        :meth:`record_post_physics_state` (see :data:`POST_PHYSICS_STATE_KEY`).
        Default is empty: no slot, no cost. ``ComposablePhysics`` aggregates
        per-term declarations (``PhysicsTerm.requires_post_physics_fields``).
        """
        return ()

    def record_post_physics_state(self, physics_data: Any,
                                  post_physics_state: PhysicsState) -> Any:
        """Store the step's post-physics state in the cross-step carry.

        Called by ``Model`` after the physics, with the gridpoint state
        :meth:`jcm.dycore.base.DynamicalCore.after_physics_state` returns,
        only when :meth:`post_physics_fields` is non-empty. Default: the
        carry unchanged.
        """
        del post_physics_state
        return physics_data

    def strip_unsaved_diagnostics(self, physics_data: Any) -> Any:
        """Return ``physics_data`` with non-exported sub-struct fields cleared.

        Called on diagnostics entering the time-averaging accumulator or saved
        ``Predictions.physics`` trajectory, never on the live cross-step carry
        or per-step observer inputs. Default: unchanged.
        """
        return physics_data

    def compute_tendencies(self, state: PhysicsState, forcing: ForcingData, terrain: TerrainData, prev_physics_data=None) -> Tuple[PhysicsTendency, Any]:
        """Compute the physical tendencies given the current state and data structs.

        Args:
            state: Current state variables.
            forcing: Forcing data — pre-sliced for the current step (the
                Model collapses every time-varying leaf, including
                ``solar`` and ``nudging_target``, before calling here).
            terrain: Terrain data (boundary conditions).
            prev_physics_data: Previous step's physics carry (a
                :data:`PhysicsCarryState`) — used by radiation sub-cycling,
                the analytic TKE source update, etc. ``None`` means "no
                carry available" (snapshot mode under the legacy path, or
                op-split's first ``dt``).

        Returns:
            Physical tendencies in PhysicsTendency format
            Object containing physics data

        """
        raise NotImplementedError("Physics compute_tendencies method not implemented.")

    def _finalize_tendency_verification(
        self,
        state: PhysicsState,
        raw_tendencies: PhysicsTendency,
        applied_tendencies: PhysicsTendency,
        water_corrections: dict[str, jnp.ndarray],
        physics_data: Any,
    ) -> Any:
        """Finalize carry data after the interface positivity verification.

        Most physics implementations have no post-verification carry work.
        Containers can override this protected hook when diagnostics must
        describe the tendency that the host actually integrates rather than
        the raw term sum.
        """
        del state, raw_tendencies, applied_tendencies, water_corrections
        return physics_data

    def initial_carry_state(self, coords) -> PhysicsCarryState:
        """Build the cross-step physics carry at ``Model`` construction time.

        Default returns ``{}``. ``ComposablePhysics`` aggregates per-term
        slots; raw subclasses can return whatever ``compute_tendencies``
        expects as ``prev_physics_data``.
        """
        return {}

    def get_empty_data(self, coords) -> Any:
        """Return a zero-filled diagnostics structure.

        ``Model`` uses this as the structural template for the cross-step
        physics carry and as the running-mean accumulator seed when
        ``output_averages=True``. Implementations should return the same
        pytree structure that ``compute_tendencies`` returns as its updated
        physics data.
        """
        return None

    def data_struct_to_dict(self, struct: Any, nodal_shape, sep: str = ".") -> dict[str, Any]:
        """Flattens a physics data struct into a dictionary.

        Args:
            struct: The struct to flatten.
            nodal_shape: Shape of the nodal grid (kx, ix, il).
            sep: Separator to use for constructing hierarchical keys.

        Returns:
            A dictionary representation of the struct, without nesting.

        """
        if struct is None:
            return {}

        def _to_dict_recursive(obj, parent_key=""):
            items = {}
            for key, val in obj.__dict__.items():
                new_key = f"{parent_key}{sep}{key}" if parent_key else key
                if val is None:
                    # Declared-but-unfilled optional field (e.g. the
                    # SurfaceExchange tile fields, #754): absence is
                    # explicit, so the variable is simply omitted from
                    # the output rather than published as a fake zero.
                    continue
                if isinstance(val, str) or (
                        isinstance(val, tuple)
                        and all(isinstance(v, str) for v in val)):
                    # Static string metadata (e.g. SurfaceExchange's
                    # ``wind_reference`` and ``tile_names``) is not an
                    # array variable; the publishing term carries it into
                    # the netCDF as variable attributes through its
                    # ``output_attrs``.
                    continue
                if isinstance(val, OUTPUT_ARRAY_TYPES):
                    items[new_key] = val
                elif hasattr(val, "__dict__") and val.__dict__:
                    items.update(_to_dict_recursive(val, parent_key=new_key))
                else:
                    raise ValueError(f"Unsupported type for key {new_key}: {type(val)}")
            return items

        items = _to_dict_recursive(struct)

        # replace multi-channel fields with a field for each channel
        _original_keys = list(items.keys())
        for k in _original_keys:
            s = items[k].shape
            if len(s) == 5 and s[1:-1] == nodal_shape or len(s) == 4 and s[1:-1] == nodal_shape[1:]:
                items.update({f"{k}{sep}{i}": items[k][..., i] for i in range(s[-1])})
                del items[k]

        return items


# Tracer names that are physically non-negative (mass mixing ratios,
# number concentrations, fractions). Any tracer in this set gets clipped
# to ``>= 0`` on its way into and out of physics. The clip is applied as
# a positive-definite filter so that small negatives produced by the
# horizontal-spectral round-trip of advected fields don't propagate into
# downstream physics terms. We deliberately do NOT clip to an upper bound:
# unphysically large values should surface as a visible regression rather
# than be silently masked.
_NON_NEGATIVE_TRACERS = frozenset({
    "specific_humidity", "qc", "qi", "qr", "qs", "qnc", "qni",
    "co2_vmr", "methane_vmr", "ozone_vmr",
})

# Water mass fields whose positivity correction contributes to the water
# budget. qnc/qni are number concentrations and the VMR fields are gases, so
# their positivity caps must not be folded into a water-mass diagnostic.
_WATER_MASS_TRACERS = frozenset({"qc", "qi", "qr", "qs"})

# Phase split of the water-mass tracers for the ECHAM negative-water
# correction (#806): the condensate a positivity cap ADDS is materialised as a
# condensation/deposition of the same cell's vapour, so the latent-heat charge
# needs the phase — liquid species heat with ``alhc``, frozen with ``alhs``
# (mo_cloud.f90 section 8.4 uses ``zlvdcp``/``zlsdcp`` the same way).
_LIQUID_WATER_TRACERS = frozenset({"qc", "qr"})
_ICE_WATER_TRACERS = frozenset({"qi", "qs"})

# Deliberately just the membership test above: JAM aerosol and gas tracers
# are NOT capped. Their tendency sums conservative redistributions (tracer
# vertical diffusion, convective transport) with paired transfers (sulfur
# chemistry, activation exchange), and clipping one side of a conserved
# pair creates mass. Their removal is bounded where it is produced, by the
# operator split in ``aerosol/jam/removal_split.py``. Do not re-add a name
# family here without re-reading that argument (and #806, the same defect
# in the retained water fields).


def working_tracers(state: PhysicsState, diagnostics: dict, *, base=None, names=None) -> dict:
    """Reconstruct tracers after earlier processes in this physics step.

    Sequential processes return only their change relative to this view.
    ``base`` can overlay separately integrated carry tracers; those must not
    also appear in the running tracer-tendency ledger. When ``names`` is
    supplied, only those tracer entries are reconstructed so callers with a
    known tracer subset do not emit dead tendency updates on unrelated tracers.
    Absent/scalar leaves in structural probes are skipped, matching the host's
    tracer contract.
    """
    view = state.tracers if base is None else base
    run = diagnostics.get("_tendency_run")
    if run is None:
        return view
    dt = diagnostics.get("_dt_seconds", 1800.0)
    run_tracers = run.get("tracers", {})
    if names is None:
        updated = dict(view)
        for name, tendency in run_tracers.items():
            prev = updated.get(name)
            if prev is None or jnp.ndim(tendency) != jnp.ndim(prev):
                continue
            updated[name] = prev + dt * tendency
        return updated
    updated = {}
    for name in names:
        prev = view.get(name)
        if prev is None:
            continue
        tendency = run_tracers.get(name)
        if tendency is not None and jnp.ndim(tendency) == jnp.ndim(prev):
            updated[name] = prev + dt * tendency
        else:
            updated[name] = prev
    return updated


def has_non_negative_tendency(name: str) -> bool:
    """Whether a tracer's tendency must not drive it below zero."""
    return name in _NON_NEGATIVE_TRACERS


def _clip_non_negative_tracers(tracers: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
    """Return a copy of ``tracers`` with positive-definite ones clamped to ``>= 0``."""
    return {
        name: (jnp.maximum(value, 0.0) if name in _NON_NEGATIVE_TRACERS else value)
        for name, value in tracers.items()
    }


def add_physics_tendency(physics_state: PhysicsState,
                         physics_tendency: PhysicsTendency,
                         dt_seconds) -> PhysicsState:
    """``physics_state + dt_seconds · physics_tendency`` on the gridpoint fields.

    Winds, temperature, humidity and every tracer of ``physics_state`` advance;
    a tracer the tendency does not carry is unchanged. Geopotential and surface
    pressure are left as they are (physics does not tend them).

    Lives here (rather than in ``jcm.dycore.base``, which uses it as the
    default :meth:`~jcm.dycore.base.DynamicalCore.after_physics_state`) because
    it is pure ``PhysicsState``/``PhysicsTendency`` arithmetic with no
    dycore-specific representation — :func:`record_post_physics_anchor` below
    needs exactly this as its own no-dycore default for
    :class:`~jcm.prescribed_state_model.PrescribedStateModel`, which has no
    ``DynamicalCore`` to delegate to.
    """
    tracers = {
        name: value + dt_seconds * physics_tendency.tracers[name]
        if name in physics_tendency.tracers else value
        for name, value in physics_state.tracers.items()
    }
    return physics_state.copy(
        u_wind=physics_state.u_wind + dt_seconds * physics_tendency.u_wind,
        v_wind=physics_state.v_wind + dt_seconds * physics_tendency.v_wind,
        temperature=(physics_state.temperature
                     + dt_seconds * physics_tendency.temperature),
        specific_humidity=(physics_state.specific_humidity
                           + dt_seconds * physics_tendency.specific_humidity),
        tracers=tracers,
    )


def verify_state(state: PhysicsState) -> PhysicsState:
    """Ensure the physical validity of the state variables.

    Clips ``specific_humidity`` and every positive-definite tracer (cloud
    water, ice, rain, snow, droplet- and ice-number concentrations, GHG
    volume mixing ratios) to ``>= 0``. Aerosol and gas tracers are
    deliberately left alone, here and on the tendency side (see
    :func:`has_non_negative_tendency`). We deliberately do NOT clip to an
    upper bound — aggressive caps hide bugs in the physics (particularly
    convection) that should surface as unphysical values rather than be
    silently masked. Individual physics routines apply local NaN-avoidance
    guards on their own narrow scopes (e.g. the ``q / (1-q)`` conversion
    in radiation).

    The clip is the visible side of a positive-definite filter that
    catches the small negatives the spectral horizontal-advection round-
    trip leaves on advected scalars (see the q-ringing fix in PR #458 for
    why this matters for the moisture cycle). It runs once at the start
    of every physics step on the gridpoint state.

    Args:
        state: The ``PhysicsState`` object.

    Returns:
        The verified and potentially corrected ``PhysicsState``.

    """
    qa = jnp.maximum(state.specific_humidity, 0.0)
    return state.copy(
        specific_humidity=qa,
        tracers=_clip_non_negative_tracers(state.tracers),
    )


def _verify_tendencies_with_water_corrections(
    state: PhysicsState,
    tendencies: PhysicsTendency,
    time_step,
) -> tuple[PhysicsTendency, dict[str, jnp.ndarray]]:
    """Return applied tendencies and stop-gradient water corrections.

    Two-part treatment of the water fields, following ECHAM's negative-water
    correction (mo_cloud.f90 section 8.4, "Corrections: Avoid negative cloud
    water/ice") — see ``docs/source/design/water_positivity_conservation.md``
    for the full derivation (#806):

    1. **Per-cell positivity cap** on every non-negative field: floor the
       tendency at the drain rate that empties the field and no further. For
       an overdrawn vertical-diffusion donor this reproduces the sequential
       (ECHAM `physc`-order) atmosphere state: the donor drains to zero and
       the transfer's receivers keep the water that genuinely left the donor.
       Reallocating the cap correction away from other layers instead is
       wrong in both directions — it either destroys the receivers' real
       water or steals untouched layers' pre-existing water (the seeded-cloud
       CRE regression caught by CI on the first version of PR #864).

    2. **Local vapour charge for the condensate corrections**: the condensate
       a cap ADDS is materialised as condensation/deposition of the same
       cell's vapour — ``q_tend -= correction`` with the matching latent-heat
       release on temperature — exactly ECHAM 8.4's ``pqte -= zdxlcor +
       zdxicor; ptte += zlvdcp*zdxlcor + zlsdcp*zdxicor``. Total water in the
       cell is then conserved exactly: in the common case where the overdraw
       came from double-counted condensate evaporation (a sink computed on
       the step-start state, unaware the redistribution had removed its
       supply), this removes precisely the phantom vapour that evaporation
       over-credited, and the heating cancels its phantom evaporative
       cooling. The charge is bounded by the vapour the cell can supply
       (after q's own cap), so it can never drive ``q`` negative; what the
       vapour cannot absorb stays in the water-positivity ledger (#824) as an
       honest, bounded artificial source. ``specific_humidity``'s own cap
       correction has no local donor (ECHAM prevents negative q at the
       producing terms instead) and is likewise ledgered.
    """
    dqdt = tendencies.specific_humidity
    qpos = jnp.maximum(state.specific_humidity, 0.0)

    def _cap(value, tend):
        # Floor the tendency at the drain rate that empties the tracer and no
        # further. ``max(tend, -max(value,0)/dt)`` equals the plain
        # ``-value/dt`` cap wherever ``value >= 0``, leaves any source
        # untouched, and on a tracer that arrives negative (aerosol is not
        # entry-clipped) stops the sink rather than inventing mass.
        return jnp.maximum(tend, -jnp.maximum(value, 0.0) / time_step)

    def _ste(result, tend):
        # Straight-through estimator (maintainability review B.1 cross-
        # cutting): the primal keeps the hard correction, but the cotangent
        # passes through to the producing tendency unchanged. The bare where()
        # rerouted gradients from the physics that produced the tendency onto
        # the STATE whenever it fired — and it fires routinely wherever
        # precip/evaporation drives q toward 0, silently detaching those cells
        # from any parameter being calibrated. The exact-primal form
        # ``stop_grad(result) + (tend - stop_grad(tend))`` is bitwise
        # ``result`` in the forward pass (the tend terms cancel exactly),
        # unlike ``tend + stop_grad(result - tend)`` whose re-association can
        # undershoot the drain by an ulp and produce q < 0.
        return jax.lax.stop_gradient(result) + (
            tend - jax.lax.stop_gradient(tend)
        )

    capped_dqdt = _cap(state.specific_humidity, dqdt)
    capped_tracer_tends = {
        name: (
            _cap(state.tracers[name], tend)
            if has_non_negative_tendency(name) and name in state.tracers
            else tend
        )
        for name, tend in tendencies.tracers.items()
    }

    # Condensate cap corrections by phase (>= 0 by construction), for the
    # vapour charge and its latent heat. Zero-shaped like q so compositions
    # without a given tracer contribute nothing.
    zeros = jnp.zeros_like(dqdt)
    liquid_correction = sum(
        (capped_tracer_tends[name] - tendencies.tracers[name]
         for name in tendencies.tracers if name in _LIQUID_WATER_TRACERS
         and name in state.tracers),
        zeros,
    )
    ice_correction = sum(
        (capped_tracer_tends[name] - tendencies.tracers[name]
         for name in tendencies.tracers if name in _ICE_WATER_TRACERS
         and name in state.tracers),
        zeros,
    )
    condensate_correction = liquid_correction + ice_correction

    # Vapour the cell can still supply after q's own cap: draining at
    # ``capped_dqdt`` for one step leaves ``qpos + dt*capped_dqdt >= 0``, so
    # the additional drainable rate is exactly this. Scale the charge down
    # uniformly (both phases alike) where the correction exceeds it, with a
    # safe denominator so a correction-free cell contributes no 0/0 to the
    # reverse-mode graph (#558/#559 poison-free guard).
    available = qpos / time_step + capped_dqdt
    safe_correction = jnp.where(
        condensate_correction > 0.0, condensate_correction, 1.0,
    )
    charge_fraction = jnp.where(
        condensate_correction > 0.0,
        jnp.clip(available / safe_correction, 0.0, 1.0),
        0.0,
    )
    charge = charge_fraction * condensate_correction
    # Exact drain-rate re-cap: ``capped_dqdt - charge >= -qpos/dt`` holds
    # algebraically (charge <= available), but the separate roundings can land
    # an ulp below the exact drain; the re-cap restores the non-negativity
    # guarantee bitwise (Codex P1 on #864).
    applied_dqdt = jnp.maximum(capped_dqdt - charge, -qpos / time_step)
    # Latent heat of the materialised condensation/deposition (ECHAM 8.4's
    # ``ptte`` charge), split by phase.
    heating = charge_fraction * (
        physical_constants.alhc * liquid_correction
        + physical_constants.alhs * ice_correction
    ) / physical_constants.cpd

    applied = tendencies.copy(
        specific_humidity=_ste(applied_dqdt, dqdt),
        temperature=_ste(
            tendencies.temperature + heating, tendencies.temperature,
        ),
        tracers={
            name: _ste(capped_tracer_tends[name], tend)
            for name, tend in tendencies.tracers.items()
        },
    )

    # Net positivity source per water field, ``applied - raw``. Detaching this
    # diagnostic is intentional: it records the artificial source in the
    # primal water budget without opening a second optimization path around
    # the straight-through estimator. Per cell the sum over fields is
    # ``>= 0`` (the vapour charge never exceeds the condensate corrections)
    # and ~0 wherever the cell's vapour absorbed the whole correction.
    corrections = {
        "specific_humidity": jax.lax.stop_gradient(
            applied.specific_humidity - tendencies.specific_humidity
        ),
    }
    corrections.update({
        name: jax.lax.stop_gradient(
            applied.tracers[name] - tendencies.tracers[name]
        )
        for name in tendencies.tracers
        if name in _WATER_MASS_TRACERS and name in applied.tracers
    })
    return applied, corrections


def verify_tendencies(state: PhysicsState, tendencies: PhysicsTendency, time_step) -> PhysicsTendency:
    """Adjust tendencies to prevent the state from becoming physically invalid in the next time step.

    For every positive-definite scalar (``specific_humidity`` plus every
    tracer :func:`has_non_negative_tendency` accepts) we cap the negative
    part of the tendency at ``-state / dt``, i.e. just enough to drive the
    field to zero rather than below. This mirrors what an implicit step
    on a linear sink would do for the same field.

    A cap alone is only budget-consistent for a field whose sinks were
    computed against the water actually available; under additive operator
    splitting they are not, so the cap's added condensate would otherwise be
    created from nothing. Following ECHAM's negative-water correction
    (mo_cloud.f90 section 8.4) the condensate corrections are charged to the
    same cell's vapour with the matching latent heat, bounded by the vapour
    available, so total water per cell is conserved to round-off wherever the
    vapour can supply the correction (#806; the mechanism note on
    :func:`_verify_tendencies_with_water_corrections` has the full argument).
    Aerosol and gas tracers are not capped at all: their tendency sums
    conservative redistributions whose donor half must not be clipped, and
    their removal is bounded where it is produced (see
    :func:`has_non_negative_tendency`).

    Args:
        state: The current ``PhysicsState`` (already passed through
            ``verify_state``).
        tendencies: The physics tendencies.
        time_step: The model time step in seconds.

    Returns:
        The verified ``PhysicsTendency``.

    """
    applied, _ = _verify_tendencies_with_water_corrections(
        state, tendencies, time_step,
    )
    return applied


def _record_water_positivity_corrections(
    diagnostics: dict,
    raw_tendencies: PhysicsTendency,
    applied_tendencies: PhysicsTendency,
    corrections: dict[str, jnp.ndarray],
) -> dict:
    """Attach applied-tendency water accounting to composable diagnostics."""
    prev_step = diagnostics.get("_prev_step")
    reference = (
        prev_step.get("q_tendency")
        if isinstance(prev_step, dict)
        else raw_tendencies.specific_humidity
    )

    # Column-vectorized physics returns grid-shaped tendencies but keeps its
    # diagnostic carry in (level, column) layout. Reshaping to the existing
    # _prev_step reference preserves that package-native layout and therefore
    # the fixed pytree shapes required by lax.scan.
    def _diagnostic_layout(value):
        return jnp.reshape(value, reference.shape)

    correction_diagnostics = {
        f"{name}_tendency": _diagnostic_layout(value)
        for name, value in corrections.items()
    }
    total = sum(
        correction_diagnostics.values(),
        jnp.zeros_like(_diagnostic_layout(raw_tendencies.specific_humidity)),
    )
    correction_diagnostics["total_water_tendency"] = total

    pressure_thickness = diagnostics.get("pressure_thickness")
    if pressure_thickness is not None:
        total_for_pressure = jnp.reshape(total, pressure_thickness.shape)
        correction_diagnostics["column_water_source"] = jnp.sum(
            total_for_pressure * pressure_thickness / physical_constants.grav,
            axis=0,
        )

    updated = {
        **diagnostics,
        "water_positivity_correction": correction_diagnostics,
    }
    if isinstance(prev_step, dict):
        updated["_prev_step"] = {
            **prev_step,
            "q_tendency": _diagnostic_layout(
                applied_tendencies.specific_humidity
            ),
        }
    return updated


def finalize_physics_tendencies_and_carry(
    clamped_physics_state: PhysicsState,
    raw_physics_tendency: PhysicsTendency,
    raw_carry,
    time_step: float,
    physics: Physics,
) -> Tuple[PhysicsTendency, Any]:
    """Verify raw tendencies and finalize the carry that is threaded onward.

    Factored out of :func:`compute_physics_step_gridpoint` (Codex P1, #623
    follow-up) so :class:`~jcm.prescribed_state_model.PrescribedStateModel`'s
    ``lax.scan`` path can produce the SAME finalized carry a live
    :class:`~jcm.model.Model` run threads, rather than a raw
    ``physics.compute_tendencies`` carry that is missing the water-
    positivity bookkeeping — specifically the capped ``_prev_step.
    q_tendency`` Tiedtke convection reads as the previous step's dynamics
    moisture tendency, and the ``water_positivity_correction`` diagnostic,
    which would otherwise stay at the cold-start template's zero forever.
    Both callers must pass the SAME ``clamped_physics_state`` they called
    ``physics.compute_tendencies`` with (:func:`verify_state`'s output),
    since :func:`_verify_tendencies_with_water_corrections`'s per-cell cap
    reads the state the raw tendency was diagnosed against.

    Args:
        clamped_physics_state: The state :func:`verify_state` produced —
            the SAME one passed to ``physics.compute_tendencies`` to get
            ``raw_physics_tendency``/``raw_carry``.
        raw_physics_tendency: ``physics.compute_tendencies``'s tendency
            output, unverified.
        raw_carry: ``physics.compute_tendencies``'s carry output
            (``prev_physics_data`` for the NEXT step), unverified.
        time_step: Model timestep in seconds, passed to
            :func:`verify_tendencies`-equivalent capping.
        physics: The active physics package (read for an optional
            ``_finalize_tendency_verification`` hook).

    Returns:
        ``(physics_tendency, new_carry)``: the verified tendency (water-
        positivity capped, with the matching latent-heat charge) and the
        carry a composable physics's ``_finalize_tendency_verification``
        stamps with that same verification (the applied ``q_tendency`` and
        the ``water_positivity_correction`` ledger). A raw, non-composable
        ``Physics`` subclass with no such hook gets ``raw_carry`` back
        unchanged — there is nothing to finalize into it.

    """
    physics_tendency, corrections = _verify_tendencies_with_water_corrections(
        clamped_physics_state, raw_physics_tendency, time_step,
    )
    new_carry = raw_carry
    finalize = getattr(physics, "_finalize_tendency_verification", None)
    if callable(finalize):
        new_carry = finalize(
            clamped_physics_state,
            raw_physics_tendency,
            physics_tendency,
            corrections,
            new_carry,
        )
    return physics_tendency, new_carry


def record_post_physics_anchor(
    physics: Physics,
    carry: Any,
    clamped_physics_state: PhysicsState,
    physics_tendency: PhysicsTendency,
    time_step: float,
    *,
    after_physics_state_fn: Optional[
        Callable[[PhysicsTendency], PhysicsState]
    ] = None,
) -> Any:
    """Anchor the post-physics state into the carry, when a term needs it.

    Codex P1 (#623 follow-up, round 5): the live :class:`~jcm.model.Model` op-
    split step records this anchor (:data:`POST_PHYSICS_STATE_KEY`) via
    ``physics.record_post_physics_state(...)`` right after finalizing the
    tendency/carry (:func:`finalize_physics_tendencies_and_carry`), but
    :class:`~jcm.prescribed_state_model.PrescribedStateModel`'s scan step
    previously never did — any term declaring ``requires_post_physics_fields``
    (e.g. :func:`jcm.physics.clouds.cloud_inputs.cloud_scheme_inputs`'s
    consumers, Tiedtke convection) therefore read the construction-time
    ``valid == 0`` template forever and fell back to a less exact
    calculation. Factored out as its OWN function (rather than folded into
    :func:`compute_physics_step_gridpoint`) because computing the anchor
    needs a genuinely dycore-specific operation — ``DynamicalCore.
    after_physics_state`` — that :func:`compute_physics_step_gridpoint`
    deliberately has no knowledge of; both callers instead call THIS
    function with whatever ``after_physics_state_fn`` fits their situation.

    No-ops (returns ``carry`` unchanged) when ``physics.post_physics_fields()``
    is empty — the common case, costing nothing.

    Args:
        physics: The active physics package (read for ``post_physics_fields``
            and ``record_post_physics_state``).
        carry: The carry to record the anchor into — the finalized carry
            :func:`finalize_physics_tendencies_and_carry` just produced.
        clamped_physics_state: The state :func:`verify_state` produced for
            this step (the one ``physics.compute_tendencies`` was called
            with). Used by the DEFAULT ``after_physics_state_fn`` only — a
            caller supplying its own closes over whatever state IT needs
            (see ``Model``'s below) and this argument is ignored.
        physics_tendency: The VERIFIED tendency (post water-positivity
            capping) this step is about to apply — the same one
            :meth:`DynamicalCore.step` would forward-Euler-add.
        time_step: Model timestep in seconds.
        after_physics_state_fn: ``physics_tendency -> PhysicsState``, the
            state the NEXT step's physics would see the dynamics start
            from. ``Model`` passes ``lambda t: self.dycore.
            after_physics_state(state, t)`` — a dycore-native closure over
            its own ``state``, since that method needs the pre-gridpoint-
            projection state :func:`compute_physics_step_gridpoint` never
            sees, and may apply the tendency in the dycore's own
            representation (e.g. Dinosaur's spectral projection,
            :meth:`jcm.dycore.dinosaur.dycore.DinosaurDycore.
            after_physics_state`) rather than gridpoint arithmetic. ``None``
            (the default, used by ``PrescribedStateModel``, which has no
            dycore to ask) falls back to the gridpoint forward-Euler add
            :func:`add_physics_tendency` on ``clamped_physics_state`` —
            exactly :meth:`DynamicalCore.after_physics_state`'s own default
            for a backend that does not override it, so this is the SAME
            approximation a dycore without a custom representation would
            make, not a new one invented for the prescribed-state path. The
            result is passed through :func:`verify_state` either way, so a
            consumer differencing it against the next step's (also clamped)
            state never reads an entry clamp as spurious dynamics.

    Returns:
        ``carry`` with :data:`POST_PHYSICS_STATE_KEY` set to the recorded,
        ``valid=1`` anchor, laid out and dtype-cast by
        ``physics.record_post_physics_state`` — unchanged when
        ``physics.post_physics_fields()`` is empty.

    """
    if not physics.post_physics_fields():
        return carry
    if after_physics_state_fn is not None:
        post_physics_state = after_physics_state_fn(physics_tendency)
    else:
        post_physics_state = add_physics_tendency(
            clamped_physics_state, physics_tendency, time_step)
    post_physics_state = verify_state(post_physics_state)
    return physics.record_post_physics_state(carry, post_physics_state)


def compute_physics_step_gridpoint(
    physics_state: PhysicsState,
    forcing: ForcingData,
    terrain: TerrainData,
    physics_state_carry,
    *,
    physics: Physics,
    time_step: float,
) -> Tuple[PhysicsTendency, Any]:
    """Run the operator-split physics step in gridpoint space.

    Pure gridpoint flow: :func:`verify_state` →
    ``physics.compute_tendencies`` → :func:`finalize_physics_tendencies_and_carry`
    (verify tendencies, finalize the carry). The dycore is responsible for
    the gridpoint↔native conversions either side; this function carries no
    dycore knowledge.

    Args:
        physics_state: Current gridpoint state (already projected from the
            dycore via :meth:`DynamicalCore.to_physics_state`).
        forcing: Time-sliced forcing for this step.
        terrain: Boundary conditions.
        physics_state_carry: Cross-step physics carry (the dict returned by
            the previous step's :meth:`Physics.compute_tendencies`).
        physics: The active physics package.
        time_step: Model timestep in seconds. Used by :func:`verify_tendencies`
            to cap negative-going tracer tendencies.

    Returns:
        ``(physics_tendency, new_physics_state_carry)``. The tendency is the
        verified value the host must integrate. Composable carries include
        per-field water positivity corrections and, when pressure thickness
        is available, their pressure-weighted column source. The dycore is
        responsible for converting ``physics_tendency`` into its own native
        tendency representation before integrating.

    """
    clamped_physics_state = verify_state(physics_state)
    raw_physics_tendency, raw_carry = physics.compute_tendencies(
        clamped_physics_state, forcing, terrain,
        prev_physics_data=physics_state_carry,
    )
    return finalize_physics_tendencies_and_carry(
        clamped_physics_state, raw_physics_tendency, raw_carry,
        time_step, physics,
    )


def _merge_mapping_carry(initial_carry: Mapping, template: Mapping) -> Mapping:
    """Union ``template``'s keys into ``initial_carry``, preserving its type.

    Codex P2 (#623 follow-up): a plain ``{**template, **initial_carry}``
    merge is value-correct (``initial_carry`` wins any shared key) but
    always produces a plain ``dict``, and the previous fix for that
    (``type(initial_carry)(merged)``) assumed every ``Mapping`` subclass has
    a one-argument "build from a mapping" constructor. That assumption
    fails for a legitimate pytree carry like ``collections.defaultdict``,
    whose first positional argument is ``default_factory`` — ``defaultdict
    (merged)`` tries to use ``merged`` itself as the factory and raises
    ``TypeError: first argument must be callable or None``. This rebuilds
    the merge through whatever type-preserving operation ``initial_carry``
    actually supports, trying progressively less specific ones:

    1. ``type(initial_carry) is dict`` — the plain-dict fast path
       (``ComposablePhysics``'s carry, the common case): the ``dict`` merge
       above is already the answer.
    2. No new keys at all (``template`` contributes nothing
       ``initial_carry`` doesn't already have) — then, key-by-key, the
       ``dict`` merge above is value-identical to ``initial_carry`` (it is
       spread second, so it wins every shared key), so the safest
       type-preserving "merge" is to round-trip ``initial_carry``'s own
       leaves through its own pytree flatten/unflatten rather than guess at
       a constructor for a type we don't otherwise know how to rebuild.
    3. A ``.copy(add_or_replace=...)`` method (``flax.core.FrozenDict``'s
       actual API) — call it with just the new keys. Guarded by
       ``TypeError`` because an unrelated ``.copy()`` (e.g. plain
       ``dict.copy``, no-arg) will raise on the unexpected keyword rather
       than silently doing the wrong thing.
    4. A ``MutableMapping`` (``defaultdict`` included) — ``copy.copy`` to
       avoid mutating the caller's ``initial_carry``, then assign the new
       keys in place. ``copy.copy`` on a ``defaultdict`` preserves its
       ``default_factory``, so the result is still a working ``defaultdict``.
    5. None of the above: raise rather than guess, naming the type so the
       caller can either give ``initial_carry_state`` a plain ``dict`` or
       ``FrozenDict`` carry, or make the custom ``Mapping`` support one of
       the operations above.
    """
    merged = {**template, **initial_carry}
    if type(initial_carry) is dict:
        return merged
    new_keys = merged.keys() - initial_carry.keys()
    if not new_keys:
        leaves, treedef = tree_util.tree_flatten(initial_carry)
        return tree_util.tree_unflatten(treedef, leaves)
    to_add = {k: merged[k] for k in new_keys}
    copy_method = getattr(initial_carry, "copy", None)
    if callable(copy_method):
        try:
            return copy_method(add_or_replace=to_add)
        except TypeError:
            pass
    if isinstance(initial_carry, MutableMapping):
        new_carry = copy.copy(initial_carry)
        for key, value in to_add.items():
            new_carry[key] = value
        return new_carry
    raise TypeError(
        "build_initial_physics_carry: Physics.initial_carry_state returned "
        f"a {type(initial_carry)!r} carry missing template key(s) "
        f"{sorted(new_keys)!r}, and this Mapping type supports neither a "
        "FrozenDict-style copy(add_or_replace=...) nor MutableMapping "
        "item assignment, so its type cannot be preserved while adding "
        "them. Return a dict, a flax.core.FrozenDict, or a MutableMapping "
        "from initial_carry_state, or make initial_carry_state already "
        "include every key get_empty_data produces."
    )


def build_initial_physics_carry(
    physics: Physics, coords, *, physics_dtype=None,
) -> Any:
    """Build a fresh cross-step physics carry for ``physics`` at ``coords``.

    Unions the deterministic per-term seed
    (:meth:`Physics.initial_carry_state` — e.g. TTE-TKE's initial TKE
    profile, JAM's empty cloud-borne reservoir) with the structural
    zero-template (:meth:`Physics.get_empty_data`, a probe trace of
    ``compute_tendencies`` that costs nothing to run via
    ``jax.eval_shape``). The union is needed because
    ``compute_tendencies`` returns the SAME dict as both "this step's
    diagnostics" and "next step's carry" (:mod:`jcm.physics.composable_physics`
    — the operator-split design, #471): the carry fed into iteration 1 of a
    ``lax.scan`` must already have every key/shape/dtype that iteration 1's
    output will have, including per-step diagnostic keys ``initial_carry_state``
    alone does not know about, or the scan's carry pytree changes shape
    between iterations and JAX rejects it.

    A composed physics (:class:`~jcm.physics.composable_physics.ComposablePhysics`
    — "composable physics is the only physics API") always returns a plain
    ``dict`` from both methods, so the common case is a plain dict merge
    (``initial_carry_state`` wins any overlapping key, since it holds the
    real seed where the template only holds a zero placeholder). A raw
    ``Physics`` subclass may instead return any ``Mapping`` pytree
    ``compute_tendencies`` accepts as ``prev_physics_data`` — e.g. a
    ``flax.core.FrozenDict`` — and the merge then preserves that SAME
    ``Mapping`` subclass (:func:`_merge_mapping_carry`) rather than coercing
    to a plain ``dict``: if ``compute_tendencies`` returns that subclass as
    the next carry (which it must, to keep returning the type it was seeded
    with), a merge that silently downgraded the type here would make the
    seed and the first scanned step's output different pytree types, which
    ``lax.scan`` rejects. Critically, the merge does **not** assume every
    ``Mapping`` accepts a single mapping argument in its constructor —
    ``type(initial_carry)(merged)`` raises for e.g. ``collections.defaultdict``
    (its first positional argument is ``default_factory``, not initial
    contents) even though ``defaultdict`` is a perfectly valid pytree carry.
    When ``initial_carry`` or ``template`` is not a ``Mapping`` at all
    (either may be ``None``, an array, or another pytree — see
    :meth:`Physics.initial_carry_state`), there is no key-wise union to
    perform, so the non-empty one is used as-is (preferring
    ``initial_carry``, falling back to ``template`` only when
    ``initial_carry`` is ``None``). The explicit ``is None`` check (rather
    than ``initial_carry or template``) matters: a JAX array's truth value
    is ambiguous, so ``or`` would raise.

    Shared by :meth:`jcm.model.Model.initial_physics_carry` (the live
    dynamical-core run) and
    :class:`jcm.prescribed_state_model.PrescribedStateModel` (sequential
    re-diagnosis of a saved trajectory, #623) so both cold-start from
    exactly the same carry for the same ``physics``/``coords`` — the two
    callers differ only in what drives the ``lax.scan`` (dynamics states vs.
    prescribed ones), not in how the carry is seeded.

    Args:
        physics: The physics package the carry is built for.
        coords: ``CoordinateSystem`` passed through to both per-term builders.
        physics_dtype: When set, cast every floating carry leaf to this
            dtype. Exists for dycores that run dynamics and physics at
            different precisions (pySES CAM-SE: float64 dynamics under
            ``jax_enable_x64``, float32 physics) — the template above is
            built at the process default, so without this cast the carry
            would fail ``lax.scan``'s type check against the float32
            ``compute_tendencies`` output on iteration 1. ``None`` (the
            default) leaves dtypes as built — correct for dycores at a
            single precision and for ``PrescribedStateModel``, which has no
            dycore to read a mismatched precision from.

    Returns:
        A carry pytree ready to pass as ``compute_tendencies``'
        ``prev_physics_data`` on the first scanned step.

    """
    template = physics.get_empty_data(coords)
    initial_carry = physics.initial_carry_state(coords)
    if isinstance(initial_carry, Mapping) and isinstance(template, Mapping):
        carry = _merge_mapping_carry(initial_carry, template)
    else:
        carry = template if initial_carry is None else initial_carry
    if physics_dtype is not None:
        carry = jax.tree.map(
            lambda x: x.astype(physics_dtype)
            if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)
            else (
                jnp.asarray(x, dtype=x.dtype)
                if getattr(x, "weak_type", False)
                else x
            ),
            carry,
        )
    else:
        # Strip weak_type on Python-float-seeded carry leaves (e.g. jnp.full(..., 0.0))
        # so the first chunk's jit(_run_from_state) trace matches the strong-typed
        # on-device carry passed to subsequent resume() chunks without recompiling.
        carry = jax.tree.map(
            lambda x: jnp.asarray(x, dtype=x.dtype)
            if getattr(x, "weak_type", False)
            else x,
            carry,
        )
    return carry
