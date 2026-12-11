"""ComposablePhysics: a Physics implementation built from composable terms.

ComposablePhysics holds an ordered list of PhysicsTerm instances and iterates
through them in ``compute_tendencies``, summing tendencies and threading a
``diagnostics`` dict forward. It implements the ``Physics`` interface that
``Model`` consumes.

The threaded ``diagnostics`` dict serves a dual role:

- Keys without a leading underscore (e.g. ``"cloud_fraction"``,
  ``"sw_heating_rate"``) are user-facing diagnostic outputs. They appear in
  the xarray Dataset returned by ``Model.run().to_xarray()``.
- Keys prefixed with ``_`` (e.g. ``"_radiation"``, ``"_chemistry"``) are
  internal inter-term state — typed PhysicsData sub-structs that downstream
  terms read but the user never sees. ``data_struct_to_dict`` filters them
  out of the user-facing output.

See docs/source/design/composable_physics.md for the full design.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec
from flax import nnx

from jcm import profiling
from jcm.physics_interface import (
    OUTPUT_ARRAY_TYPES,
    POST_PHYSICS_STATE_KEY,
    Physics,
    PhysicsState,
    PhysicsTendency,
    _record_water_positivity_corrections,
    _verify_tendencies_with_water_corrections,
)
from jcm.forcing import ForcingData
from jcm.terrain import TerrainData
from jcm.physics.budget_gauge import gauge_aerosol_budget
from jcm.physics.physics_term import PhysicsTerm, TracerSpec
from jcm.physics.radiation.band_config import RadiationBandConfig
from jcm.physics.radiation.radiation_types import radiation_parameters_of


_WATER_POSITIVITY_OUTPUT_ATTRS = {
    "water_positivity_correction.specific_humidity_tendency": {
        "units": "kg kg-1 s-1",
        "long_name": "specific-humidity positivity correction tendency",
        "description": "specific-humidity positivity correction tendency",
    },
    "water_positivity_correction.qc_tendency": {
        "units": "kg kg-1 s-1",
        "long_name": "cloud-liquid positivity correction tendency",
        "description": "cloud-liquid positivity correction tendency",
    },
    "water_positivity_correction.qi_tendency": {
        "units": "kg kg-1 s-1",
        "long_name": "cloud-ice positivity correction tendency",
        "description": "cloud-ice positivity correction tendency",
    },
    "water_positivity_correction.qr_tendency": {
        "units": "kg kg-1 s-1",
        "long_name": "rain-water positivity correction tendency",
        "description": "rain-water positivity correction tendency",
    },
    "water_positivity_correction.qs_tendency": {
        "units": "kg kg-1 s-1",
        "long_name": "snow-water positivity correction tendency",
        "description": "snow-water positivity correction tendency",
    },
    "water_positivity_correction.total_water_tendency": {
        "units": "kg kg-1 s-1",
        "long_name": "total artificial water source from positivity correction",
        "description": "total artificial water source from positivity correction",
    },
    "water_positivity_correction.column_water_source": {
        "units": "kg m-2 s-1",
        "long_name": "column artificial water source from positivity correction",
        "description": "column artificial water source from positivity correction",
    },
}


class ComposablePhysics(nnx.Module, Physics):
    """A physics package built from an ordered list of PhysicsTerm modules.

    Terms are called in order; each receives the diagnostics dict produced by
    all preceding terms (see module docstring for the dict's dual role) and
    returns a (tendency, updated_diagnostics) pair. Tendencies are summed.

    When ``vectorize_columns=True``, the 3D state ``(nlev, nlon, nlat)`` is
    reshaped to column format ``(nlev, ncols)`` before iterating terms, and
    accumulated tendencies are reshaped back to 3D afterward. This is the
    standard pattern for column-based physics schemes (ECHAM, and most
    comprehensive physics packages). SPEEDY operates directly on 3D arrays
    because its low resolution makes the reshape overhead not worthwhile.

    Composition operators (``__add__``, ``replace``, ``remove``) return new
    ``ComposablePhysics`` instances.
    """

    def __init__(
        self,
        terms: list[PhysicsTerm],
        checkpoint_terms: bool = True,
        vectorize_columns: bool = False,
        dt_seconds: float = 1800.0,
        band_config: RadiationBandConfig | None = None,
        detach_terms: tuple[str, ...] = (),
        *,
        _band_config_explicit: bool | None = None,
        _owned: bool = False,
    ):
        """Initialize ComposablePhysics.

        Args:
            terms: Ordered list of PhysicsTerm instances. Cloned as ONE
                ``nnx`` graph (via :func:`_clone_composition_terms`) before
                being adopted, UNLESS ``_owned`` says that already happened
                (jax-gcm#1106). Every ordinary caller — a factory, a
                notebook, a direct ``ComposablePhysics(terms=[...])`` call,
                a test — gets a composition that OWNS its terms outright:
                the caller's own objects are left unmodified and still
                usable afterward, and two separate constructions that
                happen to share one term INSTANCE never end up aliasing
                each other's CONFIGURATION or CACHED CARRY STATE (the exact
                bug :meth:`replace`/:meth:`remove`/both ``__add__``
                implementations were already hardened against by
                jax-gcm#926/PR #1096 — this extends the SAME guarantee to
                the one construction path that did not go through it: the
                raw constructor used to do ``self.terms = nnx.List(terms)``
                directly, storing the list BY REFERENCE, so a shared gated
                sibling or ``cache_band_config`` consumer handed to two raw
                constructions would have its cached, band-shaped carry
                state silently rewritten by whichever composition's
                ``cache_coords()`` ran last). See
                :func:`_clone_composition_terms`'s docstring for why the
                WHOLE collection is cloned in one call rather than
                term-by-term — a per-term clone would silently untie two
                terms that intentionally share one ``nnx.Variable``.

                **What this does NOT isolate:** ``nnx.clone``'s default
                (``arrays=False``) gives each clone its own ``nnx.Variable``
                *wrapper* objects — enough for the configuration/carry-state
                guarantee above, since every current
                ``cache_band_config``/``configure_radiation_gate``
                reassigns a wrapper's value outright — but the underlying
                JAX array *buffers* are shared, copy-on-write, exactly as
                they are everywhere else in ``nnx`` (and in JAX generally):
                immutable, and any functional update replaces the wrapper's
                reference rather than mutating the buffer in place. Deep-
                copying every parameter and band-shaped carry buffer on
                every construction and every ``replace``/``remove``/``+``
                call purely to also isolate the array DATA would be
                expensive for a pattern this codebase does not use: a
                ``ComposablePhysics`` is never donated as a ``jax.jit``
                argument (``jcm``'s jitted step takes the dycore/physics
                *state*, not the physics object itself), so there is no
                donation path that could invalidate a caller's retained
                term by overwriting a buffer two clones still point at.
            checkpoint_terms: Whether to checkpoint each term for memory
                efficiency during backpropagation (default True).
            vectorize_columns: Whether to reshape state from 3D to column
                format before iterating terms. Use True for column-based
                physics (ECHAM, etc.), False for grid-based (SPEEDY).
            dt_seconds: Physics timestep in seconds. Injected into the
                diagnostics dict as ``"_dt_seconds"`` at the top of every
                ``compute_tendencies`` call so terms that integrate by
                ``dt`` (chemistry, microphysics, vertical diffusion, …)
                read a single source of truth without needing model-wide
                date plumbing. ``Model.__init__`` overrides this to its
                own ``dt_si`` after the physics object is constructed.
            band_config: Shared radiation band centers (LW + SW). Owned
                here so wavelength-dependent terms (MACv2-SP aerosols,
                future banded chemistry) read the *active* radiation
                backend's bands instead of hardcoding constants. Injected
                into ``diagnostics["_band_config"]`` each step. ``None``
                (the default) means "derive from the final term set" —
                resolved by :meth:`_finalize` (called from
                :meth:`cache_coords`), never here and never by
                ``replace``/``remove``/``__add__`` (jax-gcm#926's final
                design; see ``docs/source/design/composable_physics.md``).
                A non-``None`` value passed HERE, by the caller, is a
                genuine override (typically for a custom radiation backend
                ``RadiationBandConfig.for_terms`` cannot itself recognize)
                and survives every composition-editing operator verbatim;
                :meth:`_finalize` still checks it against a *recognized*
                backend (RRTMGP/the NN emulator), since those have a real
                band structure a stale or mismatched override would
                otherwise silently corrupt. Whether THIS constructor call
                counts as supplying such an override — as opposed to one
                operator or another simply forwarding whatever value a
                prior :meth:`_finalize` left behind — is recorded
                separately in ``_band_config_explicit`` (below); this
                parameter alone does not settle it, because after even one
                :meth:`cache_coords` call ``band_config`` is ALWAYS
                non-``None`` (derived or explicit look identical as plain
                values) — see that parameter's docstring for why this
                distinction exists and ``test_replace_after_cache_coords_rederives_the_new_radiation_terms_bands``
                for the bug a value/provenance conflation caused (jax-gcm#926,
                GitHub review of PR #1096).
            detach_terms: Names (``term.name``) of terms to detach from the
                derivative. A detached term runs forward exactly as before,
                but every tendency it returns and every diagnostic it
                produces or modifies has zero derivative with respect to
                all of its inputs (state, diagnostics, forcing, terrain);
                a diagnostic it passes through unchanged keeps its identity
                derivative. The cut removes a term's sources and sinks
                together (cutting one edge of a balanced pair makes
                derivative growth worse, not better), so there is no
                per-input variant. A detached term is called without
                ``jax.checkpoint``: no reverse pass runs through it, and
                the pass-through test compares object identity, which a
                checkpointed call would not preserve. Identity, not value,
                decides: a term that rebuilds a leaf it does not change (an
                inner ``jax.jit`` around the whole routine, as in every
                SPEEDY term; the SLIM land carry's per-step re-seeding)
                counts as producing it, so that leaf's derivative is cut
                too. The test errs towards cutting more, never less; see
                ``docs/source/design/multi_step_differentiation.md``. A
                ``term.name`` is a
                class-level label and need not be unique in a composition;
                a name detaches EVERY term carrying it. Static (Python
                ``str``s, not traced). Unknown names raise ``ValueError``
                listing the valid ones. See :meth:`with_detached_terms`.
            _band_config_explicit: Internal — whether ``band_config`` is a
                genuine caller override rather than a value a previous
                :meth:`_finalize` derived and left on ``self.band_config``.
                ``None`` (every ordinary caller, including every factory
                and every test) infers it from ``band_config is not None``,
                i.e. "I passed a value, so I meant it as an override" — the
                only sensible reading for a *fresh* construction, where
                there is no prior derivation to have left anything behind.
                ``replace()``/``remove()``/both ``__add__`` implementations
                pass this through EXPLICITLY, decoupled from whether the
                carried-over ``band_config`` value happens to be ``None``:
                a composition that has already run :meth:`cache_coords`
                once has a non-``None`` ``band_config`` that is NOT an
                override (nobody passed it to this constructor; a prior
                :meth:`_finalize` call derived it from whatever radiation
                term was active THEN). Conflating "has a value" with "is an
                override" is exactly what let a composition's derived
                ``band_config`` survive a later ``replace("radiation",
                ...)`` verbatim as if it had been explicitly pinned: a
                recognized-backend swap (RRTMGP → grey) silently kept
                RRTMGP's 14/16 bands because :meth:`_finalize` only
                re-derives an unset (``None``) value or validates a
                genuinely explicit one against a *recognized* new backend —
                grey is unrecognized, so neither branch fired and the stale
                value from before the swap was never touched.
            _owned: Internal — ``True`` only from :meth:`replace`,
                :meth:`remove`, and both ``__add__`` implementations
                (:meth:`ComposablePhysics.__add__` and
                :meth:`~jcm.physics.physics_term.PhysicsTerm.__add__`),
                which already ran the exact ``terms`` list being passed
                here through :func:`_clone_composition_terms` themselves —
                they need the clone to happen BEFORE their own per-operator
                work that must land on the final, owned objects (e.g.
                :meth:`replace`'s ``adopt_runtime_configuration`` handover
                onto the cloned replacement, never the caller's own
                ``new_term``). Passing the already-cloned list straight
                through here, rather than cloning it a second time, is
                purely an efficiency choice — a second clone of an already
                owned, nobody-else-referenced list would be redundant but
                not wrong. ``False`` (every other caller — every factory,
                every test, every direct ``ComposablePhysics(terms=...)``
                call) means ``terms`` has NOT been cloned yet and this
                constructor is the only place that will do so.

        """
        # Isolates CONFIGURATION and CACHED CARRY STATE (distinct
        # `nnx.Variable` wrappers per composition, so one composition's
        # `cache_coords()` never rewrites another's), not array BUFFERS —
        # those stay shared, copy-on-write JAX values, as everywhere else
        # in `nnx`. See the `terms` Args entry above for why that is the
        # right scope (jcm never donates a ComposablePhysics into `jax.jit`
        # — the jitted step takes state, not the physics object — so there
        # is no donation path to invalidate a shared buffer through).
        self.terms = nnx.List(terms if _owned else _clone_composition_terms(terms))
        # Fields a term's struct carries but this configuration never
        # fills; withheld from output so their zero default cannot be read
        # as data (see _term_withheld_keys). Read from `self.terms` (the
        # OWNED list assigned above), not the `terms` parameter, so this
        # always reflects the objects the composition actually holds.
        self._term_withheld_keys = frozenset(
            key for t in self.terms for key in t.withheld_output_keys())
        # Per-term output-key renames (e.g. the MACv2-SP ``aerosol.*`` struct
        # fields → the ``macsp.*`` namespace, #640). Keyed by the INTERNAL
        # dotted diagnostics name and applied in ``data_struct_to_dict`` after
        # flattening; the FIRST term to claim a key wins (composition order),
        # matching the units-table / output_attrs precedence rule.
        output_key_map: dict[str, str] = {}
        for t in self.terms:
            for src, dst in getattr(t, "output_key_map", {}).items():
                output_key_map.setdefault(src, dst)
        self._output_key_map = output_key_map
        self.checkpoint_terms = checkpoint_terms
        self.vectorize_columns = vectorize_columns
        self.dt_seconds = float(dt_seconds)
        # Validated against the OWNED term list, so the check sees exactly
        # the composition that will run. Stored as a tuple (static, hashable,
        # order of first mention, duplicates dropped).
        if isinstance(detach_terms, str):
            detach_terms = (detach_terms,)
        valid_names = [t.name for t in self.terms]
        unknown = [n for n in detach_terms if n not in valid_names]
        if unknown:
            raise ValueError(
                f"detach_terms names unknown term(s) {unknown}; valid term "
                f"names in this composition: {sorted(set(valid_names))}")
        self.detach_terms = tuple(dict.fromkeys(detach_terms))
        # `None` means "not yet resolved" -- `_finalize` (called from
        # `cache_coords`) derives it from the final term set every time
        # this composition is actually used, UNLESS `_band_config_explicit`
        # says a genuine override is pinned. A caller-supplied value here
        # is kept as-is (jax-gcm#926's final design). `_band_config_explicit`
        # carries the provenance a bare value cannot: `band_config is not
        # None` is true BOTH for a genuine override and for a value a prior
        # `_finalize` call already derived, and conflating the two let a
        # derived value survive a later radiation-term swap verbatim as if
        # it had been pinned (see this constructor's docstring).
        self.band_config = band_config
        self._band_config_explicit = (
            band_config is not None if _band_config_explicit is None
            else _band_config_explicit
        )
        # Shardings for the flattened (nlev, ncols) / (ncols,) column layout,
        # populated by ``cache_coords`` when an ``spmd_mesh`` is configured.
        # ``None`` means "single device" — the constraints become no-ops.
        self._column_state_sharding: NamedSharding | None = None
        self._column_surface_sharding: NamedSharding | None = None
        # Union of the terms' ``requires_post_physics_fields``, in first-
        # declared order. Decided here, from the composition, so a package
        # none of whose terms reads the previous step's post-physics state
        # (SPEEDY, Held-Suarez, the idealised stacks) carries no slot and
        # the host does no extra work for it.
        post_fields: list[str] = []
        for t in self.terms:
            for name in getattr(t, "requires_post_physics_fields", ()):
                if name not in post_fields:
                    post_fields.append(name)
        self._post_physics_fields = tuple(post_fields)
        self._validate_ordering()

    # ------------------------------------------------------------------
    # Physics interface
    # ------------------------------------------------------------------

    def cache_coords(self, coords) -> None:
        """Delegate cache_coords (and band_config) to each term.

        Calls :meth:`_finalize` FIRST — the single point (jax-gcm#926's
        final design) that resolves/validates ``band_config`` and
        configures every gated sibling's cadence, so every term's own
        ``cache_coords``/``cache_band_config`` below sees the composition's
        truly final, validated configuration regardless of which
        ``replace``/``remove``/``__add__`` calls built it or in what order.

        Also pushes ``self.band_config`` into every term that opts in via
        :meth:`PhysicsTerm.cache_band_config`. Done here (not in
        ``initial_carry_state``) because terms with band-shaped carry
        slots — e.g. MACv2-SP aerosol's per-SW-band optics — need the
        band count *before* their ``initial_carry_state`` runs.

        Also derives the column-layout shardings used by the
        ``vectorize_columns`` path so the flattened ``(nlev, ncols)`` state
        stays sharded across devices instead of being silently gathered by
        XLA at the ``(nlon, nlat) -> ncols`` reshape.
        """
        self._finalize()
        self._column_state_sharding, self._column_surface_sharding = (
            _flattened_column_sharding(coords)
        )
        for term in self.terms:
            term.cache_coords(coords)
            term.cache_band_config(self.band_config)

    def _finalize(self) -> None:
        """Resolve/validate ``band_config`` and configure gated siblings (jax-gcm#926).

        THE single point this composition's radiation-derived configuration
        is ever computed — called by :meth:`cache_coords` before anything
        else. Every composition-editing operator (:meth:`replace`,
        :meth:`remove`, :meth:`__add__`,
        :meth:`~jcm.physics.physics_term.PhysicsTerm.__add__`) is a pure
        term-list (plus ownership-cloning — see each one's own docstring)
        operation with NO decision-making about radiation at all: nothing
        about ``band_config`` or gate cadence is ever computed anywhere
        except here, so no operator and no operand order can disagree
        about it. See ``docs/source/design/composable_physics.md`` for the
        full rationale and history.

        Mutates ``self.band_config`` in place exactly like
        ``cache_coords`` already mutates ``self._column_state_sharding`` —
        safe to call more than once (idempotent: a second call with
        NOTHING changed in between re-derives or re-validates the SAME
        final term set and reaches the same answer), and necessary for
        ``diagnostics["_band_config"]`` (set from ``self.band_config`` at
        the top of every ``compute_tendencies`` call, unchanged by this
        redesign) to see a resolved value without that per-step,
        JIT-traced code path ever having to search ``self.terms`` for the
        active radiation term itself.

        Whether a NON-``None`` ``self.band_config`` is re-derived or
        trusted verbatim is decided by ``self._band_config_explicit``, not
        by whether it happens to be ``None`` — a composition that has
        already run :meth:`cache_coords` once always has a non-``None``
        value, whether or not anyone ever passed one to the constructor
        (see ``ComposablePhysics.__init__``'s docstring). Without that
        separate flag, a value THIS method itself derived on a prior call
        would look indistinguishable from a genuine caller override on the
        next one — so a ``replace("radiation", grey)`` on a composition
        that had already run :meth:`cache_coords` with RRTMGP active would
        carry RRTMGP's derived 14 SW/16 LW bands into the grey composition
        completely silently: grey is an UNRECOGNIZED backend, so the
        ``elif`` branch below (which only fires for a *recognized* one)
        never even looks at it (jax-gcm#926, GitHub review of PR #1096).
        Re-deriving unconditionally whenever ``not
        self._band_config_explicit`` — rather than only when
        ``self.band_config is None`` — closes this regardless of how many
        ``cache_coords()`` calls separate the override-less composition's
        construction from its current term set.

        Raises:
            ValueError: more than one ``"radiation"``-category term (nothing
                says which is active); a gated sibling with no radiation
                term exposing readable ``RadiationParameters`` to read a
                cadence from; or a genuinely EXPLICIT ``band_config``
                (``self._band_config_explicit``) that disagrees with what a
                *recognized* backend (RRTMGP/the NN emulator — see
                :meth:`RadiationBandConfig.is_recognized`) actually
                provides. The last case is what catches an explicit
                override that no longer matches after a recognized backend
                was swapped in while the override itself was never updated
                to match — silently keeping it (wrong bands) or silently
                re-deriving it (discarding a deliberate override) are both
                worse than a loud, explicit error. An UNRECOGNIZED radiation
                term (grey, SPEEDY, a custom out-of-tree term) is never
                checked this way — ``for_terms`` has no opinion on it, which
                is the entire reason an explicit override exists in the
                first place. A NON-explicit value is never checked this way
                either — it is unconditionally re-derived instead (above).

        """
        radiation_terms = [t for t in self.terms if t.category == "radiation"]
        if len(radiation_terms) > 1:
            raise ValueError(
                f"This composition has {len(radiation_terms)} "
                f"\"radiation\"-category terms "
                f"({[type(t).__name__ for t in radiation_terms]}); nothing "
                "says which one is active. Remove the extras first, or use "
                "replace(\"radiation\", ...) to swap instead of adding."
            )
        rad_term = radiation_terms[0] if radiation_terms else None

        if not self._band_config_explicit:
            # Not a genuine override -- either still pending (`None`) or a
            # value a PRIOR `_finalize` call derived from a term set that
            # may since have changed underneath it (a `replace`/`remove`/
            # `__add__` carries both the value and this flag through
            # verbatim). Either way, re-derive from the CURRENT term set
            # every time, rather than only when `self.band_config is None`
            # -- see this method's docstring for the silent-staleness bug
            # that distinction alone left open.
            self.band_config = RadiationBandConfig.for_terms(self.terms)
        elif rad_term is not None and RadiationBandConfig.is_recognized(rad_term):
            natural = RadiationBandConfig.for_terms(self.terms)
            if natural != self.band_config:
                raise ValueError(
                    f"This composition's band_config ({self.band_config!r}) "
                    f"does not match what the active radiation term "
                    f"({type(rad_term).__name__}) actually provides "
                    f"({natural!r}). An explicit band_config survives "
                    "replace/remove/+ verbatim, so this is most likely a "
                    "value carried over from before this recognized "
                    "backend was swapped in -- pass the matching value, or "
                    "drop the override and let it derive automatically."
                )

        gated = [t for t in self.terms if hasattr(t, "configure_radiation_gate")]
        if gated:
            radiation_p = (
                radiation_parameters_of(rad_term) if rad_term is not None else None)
            if radiation_p is None:
                gated_names = [t.name for t in gated]
                where = ("no term with category 'radiation' is composed"
                         if rad_term is None
                         else f"the radiation term {type(rad_term).__name__} "
                              "exposes none")
                raise ValueError(
                    f"{gated_names} read their radiation cadence from "
                    f"the active radiation term's RadiationParameters, but "
                    f"{where}. Pass a radiation term whose `.params` (an "
                    "nnx.Param holding RadiationParameters, whose "
                    "radiation_interval it uses) exposes it, or remove the "
                    "gated term(s) from this composition."
                )
            for t in gated:
                t.configure_radiation_gate(radiation_p.radiation_interval)

    def required_tracers(self) -> tuple[TracerSpec, ...]:
        """Union of TracerSpecs declared by every term.

        Raises ``ValueError`` if two terms declare the same tracer name with
        different specs — ambiguity should be resolved at composition time,
        not silently.
        """
        seen: dict[str, TracerSpec] = {}
        for term in self.terms:
            for spec in term.required_tracers():
                if spec.name in seen and seen[spec.name] != spec:
                    raise ValueError(
                        f"Conflicting TracerSpec for {spec.name!r}: "
                        f"{seen[spec.name]} vs {spec}"
                    )
                seen[spec.name] = spec
        return tuple(seen.values())

    def prognostic_carry_slots(self) -> tuple[str, ...]:
        """Union of the carry keys terms declare as prognostic state.

        These are the keys a checkpoint restore must not seed or drop to
        absorb a field-set change, because nothing recomputes them — see
        :attr:`PhysicsTerm.prognostic_carry_slots` and
        ``docs/source/design/checkpoint_compatibility.md``.
        """
        seen: list[str] = []
        for term in self.terms:
            for key in getattr(term, "prognostic_carry_slots", ()):
                if key not in seen:
                    seen.append(key)
        return tuple(seen)

    def step_lagged_carry_slots(self) -> tuple[str, ...]:
        """Return the carry keys that mean something only exactly one ``dt`` later.

        Every other carry slot holds a VALUE the next step reads (TTE-TKE's
        turbulence state, the cloud-borne reservoir, last step's cloud
        fields): threading it across a longer-than-``dt`` gap is a coarser
        approximation of its trajectory, nothing worse. The two slots
        listed here hold a STATE ANCHOR that a consumer differences against
        the state it receives and divides by one ``dt`` to recover the
        dynamics tendency of the single step in between —
        ``_prev_step`` (Tiedtke's ``(q_now - q_prev)/dt - q_tendency_prev``
        moisture-convergence reconstruction, #699) and the post-physics
        state ``_post_physics_state`` (:func:`jcm.physics.clouds.
        cloud_inputs.cloud_scheme_inputs`' ``x_n - x_ap`` dynamics
        increment, Tiedtke's preferred form of the same quantity). Fed a
        state from any other distance in time, they do not approximate
        that tendency: they are wrong by the ratio of the gap to ``dt``.
        Both are written by this host (not by a term's ``carry_slots``) at
        the end of every step, so this host is the one that knows them. A
        host that feeds the carry across non-``dt`` gaps — currently only
        :class:`jcm.prescribed_state_model.PrescribedStateModel`, whose
        states are a saved run's snapshots — resets these to their cold
        template at every such gap, which is what their consumers already
        read on a first step and after a checkpoint restore (``Model``
        never checkpoints the post-physics anchor for the same reason).
        A live ``Model`` run never has such a gap and never calls this.
        """
        keys = ["_prev_step"]
        if self.post_physics_fields():
            keys.append(POST_PHYSICS_STATE_KEY)
        return tuple(keys)

    def required_dycore_fields(self) -> tuple[str, ...]:
        """Union of per-term ``requires_dycore_fields``, minus any field an
        upstream term already ``provides`` (a physics-side provider term
        satisfies the requirement just as well as the dycore).
        """
        available: set[str] = set()
        needed: list[str] = []
        for term in self.terms:
            for field in term.requires_dycore_fields:
                if field not in available and field not in needed:
                    needed.append(field)
            available.update(term.provides)
        return tuple(needed)

    def post_physics_fields(self) -> tuple[str, ...]:
        """Return the post-physics fields the composed terms read one step later.

        Temperature and humidity as named, plus the declared names that are
        tracers of this composition (a name that is neither is ignored).
        Empty means no ``_post_physics_state`` slot.
        """
        declared = {spec.name for spec in self.required_tracers()}
        return tuple(
            name for name in self._post_physics_fields
            if name in ("temperature", "specific_humidity") or name in declared
        )

    def _slot_names(self) -> tuple[str, ...]:
        """Fields the slot stores: temperature and humidity always, then the tracers.

        Temperature and humidity are kept even when no term names them so the
        slot has one fixed structure whatever the declaration.
        """
        return tuple(dict.fromkeys(
            ("temperature", "specific_humidity") + self.post_physics_fields()))

    def _post_physics_slot(self, fields: dict, valid) -> dict:
        """Assemble the ``_post_physics_state`` slot from per-field arrays."""
        tracers = {
            name: value for name, value in fields.items()
            if name not in ("temperature", "specific_humidity")
        }
        return {
            "temperature": fields["temperature"],
            "specific_humidity": fields["specific_humidity"],
            "tracers": tracers,
            "valid": valid,
        }

    def _empty_post_physics_slot(self, like: jnp.ndarray) -> dict:
        """Build an invalid (``valid = 0``) slot shaped like ``like`` (nlev, *horiz)."""
        fields = {name: jnp.zeros_like(like) for name in self._slot_names()}
        return self._post_physics_slot(
            fields, jnp.zeros((), dtype=like.dtype))

    def record_post_physics_state(self, physics_data, post_physics_state):
        """Write the step's post-physics state into the carry, flagged valid.

        ``post_physics_state`` is the dycore's gridpoint
        :class:`~jcm.physics_interface.PhysicsState` after the physics
        tendency and before the dynamics
        (:meth:`jcm.dycore.base.DynamicalCore.after_physics_state`). It is
        stored in the layout the terms see — flattened ``(nlev, ncols)``
        columns on the ``vectorize_columns`` path, the grid otherwise — at
        the carry's working dtype.
        """
        names = self.post_physics_fields()
        if not names or not isinstance(physics_data, dict):
            return physics_data
        slot_prev = physics_data.get(POST_PHYSICS_STATE_KEY)
        dtype = (slot_prev["temperature"].dtype if slot_prev is not None
                 else post_physics_state.temperature.dtype)

        def pick(name):
            if name == "temperature":
                return post_physics_state.temperature
            if name == "specific_humidity":
                return post_physics_state.specific_humidity
            return post_physics_state.tracers[name]

        def layout(field):
            if self.vectorize_columns:
                nlev = field.shape[0]
                field = field.reshape(nlev, -1)
            return field.astype(dtype)

        fields = {name: layout(pick(name)) for name in self._slot_names()}
        if self.vectorize_columns:
            # Same column sharding as the state the terms receive, so the
            # carried anchor and x_n are laid out alike (no-op on one device).
            fields = _shard_columns(fields, self._column_state_sharding,
                                    self._column_surface_sharding)
        slot = self._post_physics_slot(fields, jnp.ones((), dtype=dtype))
        return {**physics_data, POST_PHYSICS_STATE_KEY: slot}

    def stable_time_step_minutes(self, coords) -> float | None:
        """Most restrictive per-term stable time step (minutes), or ``None``.

        The minimum over every term's
        :meth:`PhysicsTerm.stable_time_step_minutes`; terms without a
        constraint return ``None`` and are ignored. ``None`` overall means no
        term imposes a limit.
        """
        limits = [
            limit for limit in (
                term.stable_time_step_minutes(coords) for term in self.terms
            ) if limit is not None
        ]
        return min(limits) if limits else None

    def preferred_advection(self) -> str | None:
        """Aggregate per-term transport preferences (see ``PhysicsTerm``).

        Any term asking for ``"semi_lagrangian"`` wins — for a term that may
        be a correctness requirement, whereas an ``"eulerian"`` preference
        is a fidelity/cost one. Otherwise any ``"eulerian"`` preference,
        else ``None`` (no preference).
        """
        prefs = {term.preferred_advection() for term in self.terms} - {None}
        for scheme in ("semi_lagrangian", "eulerian"):
            if scheme in prefs:
                return scheme
        return None

    def preferred_frictional_heating(self) -> bool | None:
        """Aggregate per-term frictional-heating preferences (see ``PhysicsTerm``).

        Any term asking for the heating wins, since it is an energy-budget
        requirement of that term's formulation; otherwise an explicit
        ``False``, else ``None`` (no preference).
        """
        prefs = {term.preferred_frictional_heating() for term in self.terms} - {None}
        if True in prefs:
            return True
        if False in prefs:
            return False
        return None

    def diffusion_correction(self, diagnostics, forcing, terrain) -> dict | None:
        """Merge the terms' diffusion corrections (see ``PhysicsTerm``).

        Raises:
            ValueError: if two terms correct the same field.

        """
        merged: dict = {}
        for term in self.terms:
            corrections = term.diffusion_correction(diagnostics, forcing, terrain)
            for name, value in (corrections or {}).items():
                if name in merged:
                    raise ValueError(
                        f"two physics terms supply a diffusion correction for "
                        f"{name!r}; the dycore can apply only one.")
                merged[name] = value
        return merged or None

    def compute_tendencies(
        self,
        state: PhysicsState,
        forcing: ForcingData,
        terrain: TerrainData,
        prev_physics_data=None,
    ) -> tuple[PhysicsTendency, dict[str, jnp.ndarray]]:
        """Compute total physics tendencies by iterating over terms.

        Args:
            state: Current atmospheric state.
            forcing: Boundary condition forcing data. The Model pre-slices
                every time-varying leaf (SST, ozone, nudging target, …)
                before calling this; terms see static-for-this-step arrays.
            terrain: Terrain boundary conditions.
            prev_physics_data: Previous step's diagnostics dict for caching
                expensive computations (e.g. radiation sub-stepping).
                None on the first step.

        Returns:
            Summed tendencies and the final diagnostics dict.

        """
        if self.vectorize_columns:
            tendencies, diagnostics = self._compute_tendencies_columns(
                state, forcing, terrain, prev_physics_data,
            )
        else:
            tendencies, diagnostics = self._compute_tendencies_3d(
                state, forcing, terrain, prev_physics_data,
            )
        # Strip pure-plumbing keys (timestep snapshot, sliced forcing,
        # parameter snapshot) before returning. These are re-injected at
        # the top of the next ``compute_tendencies`` call from
        # authoritative sources, so they don't need to ride in the saved
        # trajectory and would otherwise bloat the prediction dict and
        # break tree_map averaging tests against the legacy
        # ``PhysicsData``-shaped output.
        diagnostics = {
            k: v for k, v in diagnostics.items()
            if k not in self._INTERNAL_DIAGNOSTIC_KEYS
        }
        # Invariant: everything compute_tendencies returns is at the physics
        # working dtype (the state's). Under jax_enable_x64 with a float32
        # physics state (float64-dynamics dycores like pySES CAM-SE), float64
        # table constants inside individual terms would otherwise promote a
        # scattered subset of diagnostic leaves, and the cross-step lax.scan
        # carry then fails to type-check against its uniform-dtype template.
        # A no-op for the standard all-f32 (x64 disabled) and all-f64 runs.
        working = state.temperature.dtype

        def _pin(x):
            if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating):
                return x.astype(working)
            return x

        tendencies = jax.tree.map(_pin, tendencies)
        diagnostics = jax.tree.map(_pin, diagnostics)
        return tendencies, diagnostics

    def _finalize_tendency_verification(
        self,
        state: PhysicsState,
        raw_tendencies: PhysicsTendency,
        applied_tendencies: PhysicsTendency,
        water_corrections: dict[str, jnp.ndarray],
        physics_data: dict,
    ) -> dict:
        """Record the exact positivity source and applied carry tendency."""
        del state
        # The diagnostics carry must have one static pytree shape across a
        # scan.  A caller may carry extra dormant tracers in ``PhysicsState``
        # (the RCE helpers do this for reuse across minimal and full-ECHAM
        # columns), but those extras are not part of this composition's
        # contract.  Limit the ledger to specific humidity plus water tracers
        # declared by the active terms so the template and every live step
        # publish the same keys.  A term that evolves a tracer must declare it
        # via ``required_tracers()``.
        declared_tracers = {
            spec.name for spec in self.required_tracers()
        }
        water_corrections = {
            name: value
            for name, value in water_corrections.items()
            if name == "specific_humidity" or name in declared_tracers
        }
        return _record_water_positivity_corrections(
            physics_data,
            raw_tendencies,
            applied_tendencies,
            water_corrections,
        )

    def _call_term(self, term, state, diagnostics, forcing, terrain):
        """Call one term, checkpointed or detached; shared by both host loops."""
        if term.name in self.detach_terms:
            # No checkpoint: nothing differentiates through a detached term,
            # and the identity test in `_call_detached` needs the term's own
            # output leaves, not a checkpoint's re-materialised ones.
            call_fn = functools.partial(_call_detached, term)
        else:
            call_fn = jax.checkpoint(term) if self.checkpoint_terms else term
        # Tag the term's instructions so a profiler trace can be attributed
        # back to it; see jcm.profiling.
        call_fn = profiling.scoped(call_fn, term.name)
        return call_fn(state, diagnostics, forcing, terrain)

    def with_detached_terms(self, *names: str) -> ComposablePhysics:
        """Return a copy with ``names`` added to the detached terms.

        The union of the existing ``detach_terms`` and ``names`` is detached;
        ``self`` is unchanged. ``names`` are validated as in the constructor
        (``ValueError`` listing the valid names). See the constructor's
        ``detach_terms`` entry for the semantics.
        """
        return self._copy_with(
            _clone_composition_terms(list(self.terms)), extra_detach=names)

    def _copy_with(self, new_terms, *, extra_detach=()):
        """Build a composition over ``new_terms`` with this one's settings.

        ``new_terms`` is already the one-call clone (owned). This
        composition's detached names carry over only while some term in
        ``new_terms`` still has that name, so ``remove``/``replace`` never
        leave a stale name behind; ``extra_detach`` is added unfiltered and
        validated by the constructor.
        """
        present = {t.name for t in new_terms}
        carried = tuple(n for n in self.detach_terms if n in present)
        derived = ComposablePhysics(
            terms=new_terms,
            checkpoint_terms=self.checkpoint_terms,
            vectorize_columns=self.vectorize_columns,
            dt_seconds=self.dt_seconds,
            band_config=self.band_config,
            detach_terms=carried + tuple(extra_detach),
            _band_config_explicit=self._band_config_explicit,
            _owned=True,
        )
        # The column shardings are a function of the grid and mesh alone, so a
        # derived composition on the same grid has the source's. Carrying them
        # keeps the column-sharding constraints of a composition that is used
        # without a second ``cache_coords`` (a detached or parameter-bound copy
        # run on a multi-device mesh); the terms cloned from the source already
        # carry their own cached coordinates, and a later ``cache_coords``
        # recomputes both.
        derived._column_state_sharding = self._column_state_sharding
        derived._column_surface_sharding = self._column_surface_sharding
        return derived

    def _compute_tendencies_3d(
        self, state, forcing, terrain, prev_physics_data=None,
    ):
        """Iterate terms on the full 3D grid (e.g. SPEEDY)."""
        diagnostics: dict[str, jnp.ndarray] = {}
        if prev_physics_data is not None:
            diagnostics = {**prev_physics_data}

        diagnostics["_dt_seconds"] = self.dt_seconds
        diagnostics["_band_config"] = self.band_config

        # One zero entry per state tracer, as on the columns path: consumers
        # (the dycore tendency scatter, the positivity cap) index the
        # tendency by every state tracer, so the key set must not depend on
        # which terms happened to tend which tracer. A tendency for a tracer
        # absent from the state has no field to apply to and is dropped, as
        # ``_accumulate`` does for the columns path.
        tracer_keys = tuple(state.tracers)
        tendencies = PhysicsTendency.zeros(
            state.temperature.shape,
            tracers={name: jnp.zeros_like(field)
                     for name, field in state.tracers.items()})

        for term in self.terms:
            # Running tendency view, same contract as the columns path: a
            # term at position i sees the sum over terms [0, i). Both hosts
            # must publish it or a term that reconstructs the operator-split
            # state (JAM's removal chain) silently reverts to step-start
            # reads on one of them.
            diagnostics["_tendency_run"] = {
                "u_wind": tendencies.u_wind,
                "v_wind": tendencies.v_wind,
                "temperature": tendencies.temperature,
                "specific_humidity": tendencies.specific_humidity,
                "tracers": dict(tendencies.tracers),
            }
            tend, diagnostics = self._call_term(
                term, state, diagnostics, forcing, terrain)
            tendencies += tend
            tendencies = tendencies.copy(
                tracers={k: tendencies.tracers[k] for k in tracer_keys})

        # Same cross-step handoff as the columns path (see there for why).
        # This raw value fixes the compute_tendencies output structure; the
        # gridpoint interface replaces it with the applied post-cap tendency
        # before the carry leaves the host.
        diagnostics["_prev_step"] = {
            "specific_humidity": state.specific_humidity,
            "q_tendency": tendencies.specific_humidity,
        }
        diagnostics = self._ensure_post_physics_slot(
            diagnostics, state.temperature)

        return tendencies, self._drop_step_local(diagnostics)

    def _compute_tendencies_columns(
        self, state, forcing, terrain, prev_physics_data=None,
    ):
        """Column-vectorized term iteration.

        Reshapes state from 3D (nlev, nlon, nlat) to columns (nlev, ncols)
        before iterating terms, then reshapes accumulated tendencies back
        to 3D. This is the standard pattern for column-based physics schemes.
        """
        nlev, nlon, nlat = state.temperature.shape
        ncols = nlat * nlon

        vectorized_state = _reshape_state_to_columns(state, nlev, ncols)
        # Pin the flattened column layout: the level axis is replicated and the
        # column axis (the merged nlon*nlat) carries the device split, so each
        # whole column is local to one device and the per-column vmaps below
        # need no cross-device communication. No-op on a single device.
        vectorized_state = _shard_columns(
            vectorized_state,
            self._column_state_sharding,
            self._column_surface_sharding,
        )

        diagnostics: dict = {}
        if prev_physics_data is not None:
            diagnostics = {**prev_physics_data}

        # Dycore-supplied fields arrive grid-shaped (…, nlon, nlat) from
        # Model; terms on this path see the flattened (…, ncols) layout, so
        # reshape them the same lon-major way the state was reshaped —
        # otherwise a term mixes a (nlon, nlat) trigger with (ncols,) winds
        # (wrong rank or silent mis-broadcast).
        if "_dycore_fields" in diagnostics:
            def _to_cols(x):
                if (hasattr(x, "ndim") and x.ndim >= 2
                        and x.shape[-2:] == (nlon, nlat)):
                    return x.reshape(x.shape[:-2] + (ncols,))
                return x
            diagnostics["_dycore_fields"] = jax.tree_util.tree_map(
                _to_cols, diagnostics["_dycore_fields"])

        diagnostics["_dt_seconds"] = self.dt_seconds
        diagnostics["_band_config"] = self.band_config

        tracer_tends = {
            name: jnp.zeros((nlev, ncols))
            for name in state.tracers
        }
        acc = {
            "u_wind": jnp.zeros((nlev, ncols)),
            "v_wind": jnp.zeros((nlev, ncols)),
            "temperature": jnp.zeros((nlev, ncols)),
            "specific_humidity": jnp.zeros((nlev, ncols)),
            "tracers": tracer_tends,
        }

        for term in self.terms:
            # Running tendency view, for DIAGNOSTIC terms that must report the
            # state as it will be saved rather than as it was at step start.
            #
            # This is operator splitting: every term computes against the
            # step-start ``state`` and returns a tendency; the driver sums them
            # and the dycore applies that sum once. So ``state.tracers`` seen by
            # a term is ALWAYS the step-start value, and a diagnostic reading it
            # reports a step-stale field that disagrees with the tracers saved
            # at the same timestamp. ``thermo_run`` already solves this for
            # T/q/qc/qi; this is the same idea generalised to tracers and winds,
            # without each term having to opt in.
            #
            # A term running at position i sees the sum over terms [0, i). For
            # the diagnostics terms that consume it — which run last, after the
            # physics — that is the whole physics tendency. Structure is fixed
            # (the tracer key set comes from ``state.tracers``), so this is safe
            # in the ``lax.scan`` carry.
            diagnostics["_tendency_run"] = acc
            tend, diagnostics = self._call_term(
                term, vectorized_state, diagnostics, forcing, terrain)
            acc = _accumulate(acc, tend)

        # Publish the step-start humidity and this step's total physics
        # moisture tendency for the NEXT step (they ride the diagnostics
        # carry). A consumer can then reconstruct the DYNAMICS moisture
        # tendency of the just-completed dycore step as
        #
        #     dyn = (q_now - q_prev)/dt - q_tend_physics_prev
        #
        # which is everything the host applied between the two physics
        # calls: advection, hyperdiffusion, filters. This is exactly the
        # information ECHAM's ``pqte`` carries into ``cucall`` — and with
        # the same one-step-lagged provenance, since ECHAM's leapfrog
        # dynamics tendency is computed from the previous time level too.
        # ``acc`` is provisional here so compute_tendencies has one stable
        # output structure. The gridpoint interface replaces q_tendency with
        # its applied post-cap value before the carry leaves the host.
        # First consumer: the Tiedtke deep/shallow moisture-convergence
        # test (``zdqcv``, #699). Excluded from xarray output; zeros on
        # step 1 (the structural template), which reads as "no known
        # dynamics tendency yet".
        diagnostics["_prev_step"] = {
            "specific_humidity": vectorized_state.specific_humidity,
            "q_tendency": acc["specific_humidity"],
        }

        # Per-species aerosol mass-budget gauge (#713): entry mass, net
        # physics tendency, and the lagged DYNAMICS residual — the
        # in-step budget closure that makes a transport leak or an
        # unledgered physics source visible in one save window instead
        # of after months of compounding. No-op without aerosol tracers.
        diagnostics = gauge_aerosol_budget(
            diagnostics, vectorized_state, acc["tracers"], self.dt_seconds,
        )

        # Keep the accumulated tendencies column-sharded before the lon-major
        # un-flatten, so the (nlev, ncols) -> (nlev, nlon, nlat) reshape lands
        # back in the physics 3D sharding rather than triggering a gather.
        acc = _shard_columns(
            acc,
            self._column_state_sharding,
            self._column_surface_sharding,
        )
        tendencies = _reshape_tendencies_to_3d(acc, nlev, nlat, nlon)
        diagnostics = self._ensure_post_physics_slot(
            diagnostics, vectorized_state.temperature)
        return tendencies, self._drop_step_local(diagnostics)

    def _ensure_post_physics_slot(self, diagnostics: dict, like) -> dict:
        """Give the diagnostics an invalid post-physics slot where none rides in.

        On a live step the previous carry's slot passes through the term loop
        untouched and ``Model`` overwrites it after the physics. Where nothing
        rode in — the construction-time structural probe
        (:meth:`get_empty_data`), a host that calls without a carry — an
        invalid zero slot keeps the output structure the same as the carry's,
        which the ``lax.scan`` carry and the averaging accumulator require.
        """
        if not self.post_physics_fields() or POST_PHYSICS_STATE_KEY in diagnostics:
            return diagnostics
        return {**diagnostics,
                POST_PHYSICS_STATE_KEY: self._empty_post_physics_slot(like)}

    def get_empty_data(self, coords) -> dict[str, jnp.ndarray]:
        """Return a zero-filled template of the per-step diagnostics dict.

        Internal helper used by ``Model.initial_physics_carry``
        and ``Model._get_op_split_integrate_fn`` to discover the
        pytree structure of ``compute_tendencies``' output dict. The
        ``lax.scan`` carry needs to be that exact structure on
        iteration 1; ``initial_carry_state`` alone only covers the
        cross-step slots, so we union it with this structural template
        (zero values, used only for shape).

        Implementation: traces ``compute_tendencies`` once with
        ``jax.eval_shape`` at Model construction time — only the output
        pytree structure and shapes/dtypes are consumed, so nothing is
        compiled or executed (eagerly running the full physics stack
        un-jitted here cost tens of seconds per Model for the big ECHAM
        compositions, twice per construction). The result is *only ever
        used as a zero-filled template* — never as live cross-step
        physics state. (Mis-using its output as live state was the
        architectural bug `#470
        <https://github.com/climate-analytics-lab/jax-gcm/issues/470>`_
        tracks; the operator-split refactor in `#471` moved live
        state to ``initial_carry_state``.)

        """
        from jax.tree_util import tree_map

        # The probe defines the input pytree STRUCTURE (which tracers
        # exist, which forcing fields are present); its values are never
        # computed with — eval_shape traces abstractly, so even 0/0
        # paths in radiation cannot produce NaNs here.
        nodal_shape = coords.horizontal.nodal_shape
        nlev = coords.nodal_shape[0]
        shape_3d = (nlev,) + nodal_shape

        # Seed the probe with every declared tracer (zeros) so the template's
        # pytree structure matches real steps, where ``state.tracers`` holds
        # the keys aggregated from ``required_tracers()``. Terms that echo
        # ``state.tracers`` into the diagnostics dict (e.g. the StateSampler
        # feeding the virtual-observation channel) would otherwise produce a
        # carry whose structure differs from this template — a lax.scan
        # pytree mismatch on the first step.
        probe_state = PhysicsState.zeros(shape_3d).copy(
            temperature=jnp.full(shape_3d, 288.0),
            normalized_surface_pressure=jnp.ones(nodal_shape),
            tracers={
                spec.name: jnp.zeros(shape_3d)
                for spec in self.required_tracers()
            },
        )
        probe_forcing = ForcingData.zeros(nodal_shape)
        # Let terms complete the probe forcing the same way it seeds tracers
        # (above): a term that requires an optional forcing field for its
        # configuration — e.g. a forced-surface-flux term reading
        # ``prescribed_*`` — fills it here so the abstract trace follows the
        # real code path instead of a ``None``-guard.
        for term in self.terms:
            probe_forcing = term.augment_probe_forcing(probe_forcing)
        probe_terrain = TerrainData.aquaplanet(coords)

        diagnostics = jax.eval_shape(
            lambda s, f, t: self.compute_tendencies(s, f, t)[1],
            probe_state, probe_forcing, probe_terrain,
        )
        diagnostics = tree_map(
            lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), diagnostics,
        )
        zero_tendency = PhysicsTendency.zeros(
            shape_3d,
            tracers={
                spec.name: jnp.zeros(shape_3d)
                for spec in self.required_tracers()
            },
        )
        _, zero_corrections = _verify_tendencies_with_water_corrections(
            probe_state, zero_tendency, self.dt_seconds,
        )
        return self._finalize_tendency_verification(
            probe_state,
            zero_tendency,
            zero_tendency,
            zero_corrections,
            diagnostics,
        )

    def initial_carry_state(self, coords) -> dict[str, jnp.ndarray]:
        """Aggregate per-term cross-step carry-state slots.

        Iterates over the term list and merges each term's
        :meth:`PhysicsTerm.initial_carry_state` output into a single
        dict. Terms that don't override get ``{}`` and contribute
        nothing. Conflicting keys (same key written by multiple terms)
        raise ``ValueError`` — keys should be namespaced per-term.

        This is the deterministic replacement for :meth:`get_empty_data`
        in the operator-split path. It runs once at ``Model.__init__``
        time and the result becomes the initial value of the
        ``physics_state`` carry threaded through the scan.

        Args:
            coords: model :class:`dinosaur.coordinate_systems.CoordinateSystem`.

        Returns:
            A dict ``{"<key>": <slot>}`` containing every term's
            cross-step carry slots, ready to be passed as
            ``prev_physics_data`` to :meth:`compute_tendencies` on the
            first step.

        """
        carry: dict[str, jnp.ndarray] = {}
        for term in self.terms:
            slot = term.initial_carry_state(coords)
            if not slot:
                continue
            overlap = carry.keys() & slot.keys()
            if overlap:
                raise ValueError(
                    f"Term {term.name!r} initial_carry_state collides with "
                    f"an upstream term on keys {sorted(overlap)}. "
                    "Namespace per-term keys (e.g. ``_radiation``, ``_clouds``)."
                )
            carry.update(slot)
        if self.post_physics_fields():
            nodal_shape = coords.horizontal.nodal_shape
            nlev = coords.nodal_shape[0]
            shape = ((nlev, nodal_shape[0] * nodal_shape[1])
                     if self.vectorize_columns else (nlev,) + tuple(nodal_shape))
            carry[POST_PHYSICS_STATE_KEY] = self._empty_post_physics_slot(
                jnp.zeros(shape))
        return carry

    # Underscore-prefixed keys that are pure plumbing (timestep, sliced
    # forcing snapshots, parameter snapshots) and must NOT be flattened into
    # the user-facing xarray output.
    _INTERNAL_DIAGNOSTIC_KEYS: ClassVar[frozenset[str]] = frozenset({
        "_dt_seconds",
        "_band_config",
        "_dycore_fields",
        "_forcing_2d",
        "_echam_params",
        "_echam_coords",
        "_speedy_coords",
        # Per-mode ARG activated fractions — inter-term plumbing for the
        # cloud-borne exchange (#602), not an output field (the totals a
        # user wants are ``activated_cdnc``/``activated_fraction``).
        "_jam_activation",
        # Running post-physics thermodynamic view (advance_thermo_run):
        # an intermediate that duplicates the state fields; became
        # exportable once plain dicts flatten, so exclude it by name.
        "thermo_run",
        # Running tendency view for diagnostics (see the term loop); an
        # intermediate, not a field anyone wants in the netCDF.
        "_tendency_run",
    })

    # Per-step inputs one term hands to a later term of the SAME step. They
    # are rebuilt every step before anything reads them, so they are removed
    # before the diagnostics become the cross-step carry: never checkpointed,
    # never output, and no stale or zero-seeded value can reach a reader
    # after a restart. ``_surface_optics`` is the boundary-condition term's
    # surface albedo / emissivity for the radiation
    # (``jcm.physics.radiation.SURFACE_OPTICS_KEY``).
    _STEP_LOCAL_KEYS: ClassVar[frozenset[str]] = frozenset({
        "_surface_optics",
        # JAM's per-reservoir droplet-held share, written by the cloud-borne
        # exchange for the wet deposition and aqueous chemistry that follow
        # (``jcm.physics.aerosol.jam.cloud_borne_store.LIQUID_SHARE_KEY``).
        "_jam_cloud_borne_liquid_share",
        # The updraft the JAM activation used this step, for the AeroCom
        # ``wb_activ`` diagnostic, which runs after the TKE has been updated
        # (``jcm.physics.aerosol.jam.activation.arg_term.UPDRAFT_MEAN_KEY``).
        "_activation_updraft_mean",
    })

    @classmethod
    def _drop_step_local(cls, diagnostics: dict) -> dict:
        """``diagnostics`` without the :attr:`_STEP_LOCAL_KEYS`."""
        return {k: v for k, v in diagnostics.items()
                if k not in cls._STEP_LOCAL_KEYS}

    # Dict-valued diagnostics that must NOT flatten into user output.
    # ``_sampler_state`` duplicates the whole state for the observer path
    # and is stripped at the model level for the ordinary output routes;
    # it cannot go into ``_INTERNAL_DIAGNOSTIC_KEYS`` because observers
    # read it from the returned dict post-step.
    _UNFLATTENED_DICTS: ClassVar[frozenset[str]] = frozenset({
        "_sampler_state",
    })

    # Sub-struct fields that survive the flatten step but should be dropped
    # before reaching xarray. These are typically per-RRTMGP-band optical
    # properties — they're plumbing for the radiation coupling, have a
    # 14-element ``sw_band`` axis that ``data_to_xarray`` has no dim entry
    # for, and balloon save_intervals netCDFs by ~3× without adding
    # scientific value. Filter is applied to the full dotted key
    # (e.g. ``aerosol.aod_sw_per_band``).
    _EXCLUDED_OUTPUT_KEYS: ClassVar[frozenset[str]] = frozenset({
        # Cross-step (q, dq/dt) handoff for the lagged dynamics-tendency
        # reconstruction (#699) — carry plumbing, not an output field.
        "_prev_step",
        # The previous step's post-physics state, the cloud schemes' anchor
        # (``physics_interface.POST_PHYSICS_STATE_KEY``) — carry plumbing.
        POST_PHYSICS_STATE_KEY,
        # Cross-step per-species mass expectation for the #713 budget
        # gauge — carry plumbing, not an output field.
        "_budget_expected",
        "aerosol.aod_sw_per_band",
        "aerosol.ssa_sw_per_band",
        "aerosol.asy_sw_per_band",
        "aerosol.aod_lw_per_band",
        "aerosol.ssa_lw_per_band",
        "aerosol.asy_lw_per_band",
        # Internal carry state for the subsampled aerosol-free companion,
        # not a diagnostic: the last companion's aerosol effect as a
        # fraction of the all-sky flux. Never of interest in output.
        "radiation.noa_frac_toa_sw_up",
        "radiation.noa_frac_toa_lw_up",
        "radiation.noa_frac_toa_sw_up_clear",
        "radiation.noa_frac_toa_lw_up_clear",
        # The shortwave transmissivities the radiation carries between
        # solves (``jcm.physics.radiation.sw_solve_to_transmissivity``): the
        # published shortwave fluxes are rebuilt from them every step, so
        # they are carry plumbing, not an output field.
        *(f"radiation.{n}_trans" for n in (
            "sw_flux_up", "sw_flux_down", "sw_heating_rate",
            "sw_flux_up_clear", "sw_flux_down_clear",
            "surface_sw_down", "surface_sw_up", "toa_sw_up",
            "toa_sw_up_clear", "toa_sw_up_noa", "toa_sw_up_clear_noa")),
    })

    #: ``<struct>.<field>`` keys a TERM asks to withhold for this run —
    #: fields its struct always carries but which this configuration never
    #: populates. Publishing them would put a zero default in the output
    #: that is indistinguishable from real data: an aerosol-free TOA flux
    #: of 0 turns downstream ERFari (``rsut - rsutnoa``) into the whole
    #: all-sky flux, ~240 W/m2 instead of ~-1 (jax-gcm#647).
    _term_withheld_keys: frozenset[str] = frozenset()

    #: Internal-dotted-key → output-key renames aggregated from the terms'
    #: :attr:`PhysicsTerm.output_key_map` (see ``__init__``). Applied to every
    #: flattened output key so a scheme can publish its diagnostics under an
    #: explicit namespace (e.g. MACv2-SP's ``aerosol.*`` → ``macsp.*``, #640)
    #: without renaming the internal struct radiation/microphysics read.
    _output_key_map: Mapping[str, str] = {}

    def publishes_surface_exchange(self) -> bool:
        """Whether some term publishes the #754 surface-exchange contract.

        True when a composed term declares the package-independent
        ``"surface_exchange"`` diagnostics key (see
        :mod:`jcm.physics.surface.surface_exchange`) in ``provides`` —
        SPEEDY's surface-flux term and the ECHAM publisher do; Held-Suarez
        deliberately opts out (it resolves no surface fluxes).
        """
        from jcm.physics.surface.surface_exchange import SURFACE_EXCHANGE_KEY
        return any(
            SURFACE_EXCHANGE_KEY in getattr(term, "provides", ())
            for term in self.terms
        )

    def consumed_forcing_fields(self) -> tuple[str, ...]:
        """Union of the composed terms' :meth:`PhysicsTerm.consumed_forcing_fields`."""
        fields: list[str] = []
        for term in self.terms:
            hook = getattr(term, "consumed_forcing_fields", None)
            for name in (hook() if hook is not None else ()):
                if name not in fields:
                    fields.append(name)
        return tuple(fields)

    def validate_forcing(self, forcing, run_window=None) -> None:
        """Run every term's :meth:`PhysicsTerm.validate_forcing` once.

        :class:`~jcm.model.Model` calls this on the concrete run forcing
        before compiling, so a term that requires an optional field it
        cannot run without (e.g. forced-mode surface fluxes) fails loudly
        at run start rather than silently applying a zero. ``run_window``
        (``(start_seconds, end_seconds)`` since 1970-01-01, or ``None``
        when not concretely known) is passed through so a term can check a
        date-aligned series covers the run.
        """
        for term in self.terms:
            term.validate_forcing(forcing, run_window=run_window)

    def require_surface_exchange(self) -> None:
        """Fail loudly at composition time if no surface exchange is published.

        A coupler (JAX-ESM, an ocean/land component) calls this once on the
        composed package instead of discovering a missing
        ``diagnostics["surface_exchange"]`` key mid-run — the
        composition-time loudness #754 asks for.
        """
        if not self.publishes_surface_exchange():
            names = [getattr(term, "name", type(term).__name__)
                     for term in self.terms]
            raise ValueError(
                "No composed term publishes the 'surface_exchange' "
                f"coupling struct (terms: {names}). SPEEDY and ECHAM "
                "packages publish it; Held-Suarez opts out because it "
                "resolves no surface fluxes. See "
                "docs/source/design/surface_exchange.md."
            )

    def units_table_paths(self) -> tuple:
        """Units/description CSVs of every term in this package, deduplicated.

        Terms of the same family share one table, so the same path is
        usually contributed many times; the order terms were composed in is
        preserved, which is what decides precedence when two tables name the
        same variable.

        ``__add__`` accepts any callable carrying a ``category``, not only a
        ``PhysicsTerm``, so the attribute is read defensively — a term
        without a table must not turn into an ``AttributeError`` at the very
        end of a run, when the output is being written.
        """
        paths = list(super().units_table_paths())
        paths += [table for table in
                  (getattr(term, "UNITS_TABLE_CSV_PATH", None) for term in self.terms)
                  if table is not None]
        return tuple(dict.fromkeys(paths))

    def output_attrs(self) -> dict[str, dict[str, str]]:
        """Merge per-term ``output_attrs`` for the whole package (#740).

        Each term declares CF/units metadata for the output variables it
        produces, keyed by the dotted names they carry in the xarray Dataset
        (see :attr:`PhysicsTerm.output_attrs`). This aggregates them in
        composition order; the FIRST term to declare a given variable wins on
        a duplicate, matching the units-table precedence rule
        (``drop_duplicates(keep="first")``). Terms predating the attribute are
        tolerated via ``getattr``.
        """
        merged: dict[str, dict[str, str]] = {}
        for term in self.terms:
            for var, attrs in getattr(term, "output_attrs", {}).items():
                merged.setdefault(var, dict(attrs))
        for var, attrs in _WATER_POSITIVITY_OUTPUT_ATTRS.items():
            merged.setdefault(var, dict(attrs))
        return merged

    def data_struct_to_dict(
        self, struct: Any, nodal_shape=None, sep: str = "."
    ) -> dict[str, Any]:
        """Convert diagnostics to a flat dict for xarray output.

        The threaded diagnostics dict mixes three kinds of values:

        - Top-level array diagnostics (no leading underscore) — kept as-is.
        - Typed sub-structs of arrays stashed under ``_<name>`` for inter-term
          communication (``_radiation``, ``_humidity``, ...) — flattened into
          ``<name>.<field>`` user-facing keys (matches the legacy SPEEDY /
          ECHAM ``PhysicsData`` xarray layout).
        - Infrastructure objects (``_dt_seconds``, ``_echam_params``, ...)
          that are listed in :attr:`_INTERNAL_DIAGNOSTIC_KEYS` or that fail
          array-only flattening — silently dropped from user output.
        """
        if struct is None:
            return {}
        if not isinstance(struct, dict):
            return super().data_struct_to_dict(struct, nodal_shape, sep)

        items: dict[str, Any] = {}
        rename = self._output_key_map
        for k, v in struct.items():
            # The exclusion set holds dotted leaf names for sub-structs and
            # bare names for whole top-level entries (e.g. the ``_prev_step``
            # carry handoff, whose flattened children would otherwise pass).
            if (k in self._INTERNAL_DIAGNOSTIC_KEYS
                    or k in self._EXCLUDED_OUTPUT_KEYS):
                continue
            out_key = k.lstrip("_") if k.startswith("_") else k
            if not out_key:
                continue
            if isinstance(v, OUTPUT_ARRAY_TYPES):
                items[rename.get(out_key, out_key)] = v
            elif isinstance(v, dict) and k not in self._UNFLATTENED_DICTS:
                # Plain dict-of-arrays diagnostic (e.g. the carry-stored
                # cloud-borne fields ``_jam_cloud_borne``, #602 item 3, or the
                # JAM optics ``_jam_optics`` carry, #640): flatten one level
                # with the same separator convention as typed sub-structs.
                # Zero-size entries (empty band tables and the like) have no
                # xarray shape and are skipped.
                for sk, sv in v.items():
                    if isinstance(sv, OUTPUT_ARRAY_TYPES) and sv.size:
                        full_key = f"{out_key}{sep}{sk}"
                        items[rename.get(full_key, full_key)] = sv
            elif hasattr(v, "__dict__") and v.__dict__:
                # Typed sub-struct (e.g. PhysicsData.radiation). Flatten via
                # the parent recursive helper; skip if it raises (sub-structs
                # that contain non-array fields).
                try:
                    sub = super().data_struct_to_dict(v, nodal_shape, sep)
                except (ValueError, AttributeError):
                    continue
                for sk, sv in sub.items():
                    full_key = f"{out_key}{sep}{sk}"
                    if (full_key in self._EXCLUDED_OUTPUT_KEYS
                            or full_key in self._term_withheld_keys):
                        continue
                    items[rename.get(full_key, full_key)] = sv

        # Reshape column-vectorized diagnostics (a flattened ncols axis,
        # produced when ``vectorize_columns=True``) back to ``(lon, lat)``
        # before xarray sees them. The ``nodal_shape`` argument from
        # ``Predictions.to_xarray`` may include leading non-spatial axes
        # (level, time, ...); the spatial portion is the trailing pair.
        if nodal_shape is not None and len(nodal_shape) >= 2:
            spatial_shape = tuple(nodal_shape[-2:])
            ncols = spatial_shape[0] * spatial_shape[1]
            for k in list(items.keys()):
                v = items[k]
                if not isinstance(v, OUTPUT_ARRAY_TYPES):
                    continue
                if ncols not in v.shape:
                    continue
                # Find the (single) ncols axis and unflatten it.
                ncols_axes = [i for i, n in enumerate(v.shape) if n == ncols]
                if len(ncols_axes) != 1:
                    continue
                axis = ncols_axes[0]
                # A field already on the horizontal grid stays as it is. It
                # can only be mistaken for a flattened one when a horizontal
                # axis has length 1 — the pySES ``(1, ncol)`` physics layout,
                # whose column count equals its other axis — so skip an axis
                # that is already half of the ``(nlon, nlat)`` pair.
                if spatial_shape in (v.shape[max(axis - 1, 0):axis + 1],
                                     v.shape[axis:axis + 2]):
                    continue
                new_shape = (v.shape[:axis] + spatial_shape
                             + v.shape[axis + 1:])
                items[k] = v.reshape(new_shape)

        # Expand multi-channel fields (trailing dim beyond nodal_shape)
        if nodal_shape is not None:
            original_keys = list(items.keys())
            for k in original_keys:
                v = items[k]
                if not isinstance(v, OUTPUT_ARRAY_TYPES):
                    continue
                s = v.shape
                if (
                    len(s) == 5
                    and s[1:-1] == nodal_shape
                    or len(s) == 4
                    and s[1:-1] == nodal_shape[1:]
                    or len(s) == 3
                    and s[:-1] == nodal_shape
                ):
                    items.update(
                        {f"{k}{sep}{i}": v[..., i] for i in range(s[-1])}
                    )
                    del items[k]

        return items

    # ------------------------------------------------------------------
    # Composition operators
    # ------------------------------------------------------------------

    def __add__(self, other: ComposablePhysics | PhysicsTerm) -> ComposablePhysics:
        """Concatenate term lists from two physics objects.

        A PURE term-list operation (jax-gcm#926's final design — see
        :meth:`_finalize` and ``docs/source/design/composable_physics.md``
        for the full history and rationale): it makes NO decision about
        whether ``band_config`` should be preserved or re-derived, or which
        gated siblings need reconfiguring — none of that is decided
        anywhere at composition-edit time any more, only once, lazily, in
        :meth:`_finalize` (called from :meth:`cache_coords`). The two
        things this method DOES still decide, because they are inherent to
        combining exactly these two operands and nowhere else:

        - **Ownership**: EVERY term — from ``self`` as well as ``other`` —
          joins the result through :func:`_clone_composition_terms`, which
          ``nnx.clone``-s the COMBINED, concatenated list in ONE call (not
          each term separately — see that helper's docstring for why: a
          separate-per-term clone breaks intentional aliasing BETWEEN
          terms, e.g. two terms sharing one tied ``nnx.Variable``, which a
          single whole-collection clone preserves). ``nnx.clone``'s default
          (``variables=True``) gives each clone its OWN
          :class:`~flax.nnx.Variable` wrapper objects without copying the
          underlying JAX array *buffers* (JAX arrays are immutable, so a
          fresh wrapper around the SAME array is sufficient and cheap);
          this is enough to isolate the plain scalar/array attributes every
          current ``cache_band_config``/``configure_radiation_gate``
          implementation reassigns outright (``self._n_bnd_sw = ...``,
          ``self._radiation_interval_s = ...``) — but it does NOT deep-copy a
          plain Python list/dict attribute `.append()`-ed or mutated in
          place rather than reassigned (verified: a toy term's plain list
          attribute is the SAME object on both clones). No in-tree term
          does this today; see
          ``test_clone_does_not_deep_copy_plain_mutable_attributes`` in
          ``jcm/physics/composable_physics_test.py`` for the scope this
          pins. ``ComposablePhysics.__init__`` extends this same ownership
          guarantee to raw ``ComposablePhysics(terms=...)`` construction
          too (jax-gcm#1106) — this method's own clone, below, is simply
          handed to the constructor with ``_owned=True`` so it is not
          redundantly cloned a second time. ``self`` remains an
          independently live, usable composition after this call exactly like ``other``
          does, so a term carried over by reference from EITHER side would
          still be shared with it — and a later ``cache_coords()`` call on
          any of the three (``self``, ``other``, the result) could then
          silently rewrite what either of the others still expects.
        - **``band_config`` and its provenance** (``_band_config_explicit``)
          via :func:`_add_band_config`: ONE rule, independent of which
          operand (if either) owns the active radiation term — an
          EXPLICIT override on either side is kept; both sides explicit
          and different raises immediately (nothing to arbitrate by);
          neither side explicit resolves to ``(None, False)``, pending for
          :meth:`_finalize` to derive. The flag travels WITH the value
          rather than being re-inferred from it, since a composition that
          already ran :meth:`cache_coords` has a non-``None`` value that is
          not necessarily an override. See :func:`_add_band_config`'s
          docstring for why the radiation term's SIDE is deliberately not
          part of this decision at all (three rounds of patching a
          radiation-term-aware version of this rule is what that function's
          docstring explains).

        ``checkpoint_terms``/``vectorize_columns``/``dt_seconds`` go through
        the same "operand order cannot matter" discipline via
        :func:`_resolve_add_settings`, rather than this method simply
        keeping ``self``'s own values regardless of what ``other`` (if also
        a composition) carries. ``detach_terms`` is the union of both
        operands' detached names (a detached term stays detached whichever
        side it came from; validated against the combined composition).
        """
        unpacked = _unpack_add_operand(other)
        if unpacked is None:
            return NotImplemented
        other_terms, other_band_config, other_explicit, other_settings, _ = unpacked
        self_terms = list(self.terms)
        self_settings = _CompositionSettings(
            self.checkpoint_terms, self.vectorize_columns, self.dt_seconds,
            self.detach_terms)
        new_terms = _clone_composition_terms(self_terms + other_terms)
        band_config, band_config_explicit = _add_band_config(
            self.band_config, self._band_config_explicit,
            other_band_config, other_explicit)
        settings_kwargs = _resolve_add_settings(self_settings, other_settings)
        return ComposablePhysics(
            terms=new_terms,
            band_config=band_config,
            _band_config_explicit=band_config_explicit,
            # `new_terms` is already the ONE-call clone above (jax-gcm#1106:
            # the constructor would otherwise clone it a second, redundant
            # time).
            _owned=True,
            **settings_kwargs,
        )

    def __radd__(self, other):
        """Support sum() by handling 0 + ComposablePhysics."""
        if other == 0:
            return self
        return NotImplemented

    def replace(self, category: str, new_term: PhysicsTerm) -> ComposablePhysics:
        """Replace all terms of a given category with a single new term.

        A PURE term-list operation (jax-gcm#926's final design): ownership
        is the only invariant this method itself enforces. ``self`` remains
        an independently live, usable composition after this call, so
        EVERY term in the result — not just the incoming ``new_term`` — is
        cloned via :func:`_clone_composition_terms`, which clones the
        COMBINED list (the incoming replacement plus every unchanged
        survivor) in ONE ``nnx.clone`` call rather than term-by-term (cheap
        — see :func:`_clone_composition_terms` and :meth:`__add__`'s
        docstrings for what ``nnx.clone`` actually copies, why the whole
        collection has to go through ONE call rather than separate ones —
        otherwise two survivors that intentionally share a tied
        ``nnx.Variable`` would each get silently untied — and the scope
        that leaves open): an unchanged term carried over by REFERENCE
        would otherwise still be shared between ``self`` and the result,
        and a later ``cache_coords()`` call on either one could silently
        rewrite the other's cached, band-shaped carry state through it.
        ``band_config`` AND its provenance flag (``_band_config_explicit``)
        are both carried through VERBATIM, whatever they currently are
        (``band_config`` possibly ``None``/pending, possibly a value this
        composition's OWN ``_finalize`` already derived, possibly a genuine
        caller override; ``_band_config_explicit`` says which) — this
        method makes no ``category == "radiation"`` decision about either
        one at all; see :meth:`_finalize` for where (and how) ``band_config``
        is actually resolved/validated, lazily, the next time
        :meth:`cache_coords` runs. Carrying the FLAG through verbatim too
        (not just the value) is what lets ``_finalize`` tell "``self`` had
        already resolved this to a value, from a term set that may be
        different now" from "the caller genuinely pinned this" on the
        result — without it, a composition's own derived ``band_config``
        would look exactly like an override to the next ``replace()``,
        silently surviving a radiation-term swap it should have been
        re-derived across (jax-gcm#926, GitHub review of PR #1096).

        The new term is inserted at the position of the first replaced term,
        and inherits that term's post-compose configuration through
        :meth:`~jcm.physics.physics_term.PhysicsTerm.adopt_runtime_configuration`
        — settings a factory applied after assembly, from a sibling term,
        which the replacement's constructor could not have known. Without that
        handover a swapped-in term silently reverts to constructor defaults:
        an optics term replaced this way would lose its radiation cadence and
        recompute every band on every step. The clone happens FIRST (the
        WHOLE combined list, in one call), so the handover runs on the
        CLONED replacement that actually joins the result — never on the
        caller's own ``new_term`` object, which stays untouched and usable
        in another expression afterward.
        """
        old_terms = list(self.terms)
        # Build the combined RAW (uncloned) list first -- new_term plus
        # every unchanged survivor -- so the whole thing can go through
        # ONE `_clone_composition_terms` call below; cloning `new_term`
        # separately, up front, would treat it as its own graph root and
        # sever any tie it happens to share with a survivor, exactly the
        # bug this helper exists to avoid (see its docstring). Track where
        # the replacement landed and which original term it displaced, so
        # `adopt_runtime_configuration` can run on the CLONED replacement
        # afterward.
        combined = []
        replacement_index = None
        displaced_term = None
        for t in old_terms:
            if t.category == category:
                if replacement_index is None:
                    replacement_index = len(combined)
                    displaced_term = t
                    combined.append(new_term)
                # else: a later same-category term -- dropped, collapsed
                # into the single replacement like the first one.
            else:
                combined.append(t)
        if replacement_index is None:
            raise ValueError(
                f"No term with category {category!r} found. "
                f"Available categories: {[t.category for t in old_terms]}"
            )
        new_terms = _clone_composition_terms(combined)
        new_terms[replacement_index].adopt_runtime_configuration(displaced_term)
        return self._copy_with(new_terms)

    def remove(self, category: str) -> ComposablePhysics:
        """Remove all terms of a given category.

        A PURE filter (jax-gcm#926's final design): every surviving term
        joins the result through :func:`_clone_composition_terms`, which
        clones the WHOLE surviving list in ONE ``nnx.clone`` call, for the
        same ownership reason as :meth:`replace` — ``self`` remains an
        independently live composition, so a term carried over by
        reference would stay shared between it and the result. Cloning
        the collection as ONE call (rather than term-by-term) is what
        preserves any INTENTIONAL aliasing between two surviving terms
        (e.g. a tied ``nnx.Variable`` shared by two terms neither of which
        is in ``category``) instead of silently untying it on every
        ``remove`` call, including a true no-op one — see
        :func:`_clone_composition_terms`'s docstring. ``band_config`` AND
        ``_band_config_explicit`` are both carried through VERBATIM — see
        :meth:`_finalize` and :meth:`replace`'s docstring for why the flag
        has to travel with the value, not be re-inferred from it.
        """
        new_terms = _clone_composition_terms(
            [t for t in self.terms if t.category != category])
        return self._copy_with(new_terms)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_ordering(self) -> None:
        """Check that each term's ``requires`` are satisfied by upstream ``provides``.

        Raises ValueError if a term requires a diagnostic key that no
        upstream term provides.
        """
        available: set[str] = set()
        for term in self.terms:
            missing = set(term.requires) - available
            if missing:
                raise ValueError(
                    f"Term {term.name!r} requires diagnostics {missing} "
                    f"but no upstream term provides them. "
                    f"Available at this point: {available}"
                )
            available.update(term.provides)


# ------------------------------------------------------------------
# Ownership: cloning a whole term collection as ONE graph (jax-gcm#926,
# GitHub Codex review of PR #1096)
# ------------------------------------------------------------------

def _clone_composition_terms(terms) -> list[PhysicsTerm]:
    """Clone an entire term collection as ONE ``nnx`` graph.

    Every composition-editing operator (:meth:`ComposablePhysics.replace`,
    :meth:`~ComposablePhysics.remove`, :meth:`~ComposablePhysics.__add__`,
    :meth:`~jcm.physics.physics_term.PhysicsTerm.__add__`) needs to clone
    the terms joining its result, for the ownership reason each one's own
    docstring explains: the operand(s) a call is made on remain
    independently live afterward, so a term carried over BY REFERENCE
    would still be shared with whichever operand it came from, and a later
    ``cache_coords()`` on either one could silently rewrite the other's
    cached state through it. ``ComposablePhysics.__init__`` ALSO routes
    through this helper (unless ``_owned=True`` says its caller already
    did, i.e. one of the operators above) — the raw constructor used to
    store ``terms`` by reference instead, so two raw constructions sharing
    one term instance reproduced the identical aliasing bug (jax-gcm#1106).

    The EARLIER version of that fix cloned each term SEPARATELY —
    ``[nnx.clone(t) for t in terms]`` — which is wrong for a different
    reason than the one it was fixing: ``nnx.clone`` is graph-aware (see
    its own docstring, ``graph: bool | None = None`` defaulting to graph
    mode), so a SINGLE call clones every distinct object it reaches
    exactly once and rewires every reference to the same new object —
    but cloning ``t`` ALONE treats ``t`` as its own independent graph
    root. Two terms that INTENTIONALLY share an ``nnx.Variable`` or a
    submodule (a tied-parameter model) each get their OWN, now-DIFFERENT
    copy of that shared node when cloned this way — silently untying
    parameters that were meant to stay tied, even on a completely
    no-op edit (``physics.remove("category_that_does_not_exist")`` still
    ran every surviving term through its own separate ``nnx.clone`` call).
    This is a real correctness defect for a differentiable model: an
    optimizer stepping what it believes is one shared parameter would
    silently stop doing so after ANY composition edit.

    The fix: clone the WHOLE collection in one call. ``nnx.clone`` then
    sees the complete graph, clones each distinct underlying object once,
    and preserves every cross-term reference WITHIN it — while the
    collection as a whole is still fully isolated from whatever
    composition(s) it came from (no node is shared with the SOURCE
    either, which is the ownership property this was always for). Pass
    the complete, uncloned term list for the result — e.g.
    ``self_terms + other_terms`` for ``__add__``, or the filtered
    survivors for ``remove`` — and this returns the cloned replacement for
    every operator to use, uniformly.
    """
    return list(nnx.clone(list(terms)))


# ------------------------------------------------------------------
# Radiation-derived configuration (jax-gcm#926)
# ------------------------------------------------------------------

class _CompositionSettings(NamedTuple):
    """The per-composition settings that travel through ``+``."""

    checkpoint_terms: bool
    vectorize_columns: bool
    dt_seconds: float
    detach_terms: tuple[str, ...] = ()


def _unpack_add_operand(x):
    """Unpack an ``__add__`` operand for :meth:`ComposablePhysics.__add__`/
    :meth:`~jcm.physics.physics_term.PhysicsTerm.__add__`, which share this
    exact logic (a ``ComposablePhysics`` or a bare ``PhysicsTerm`` are the
    only two valid shapes on either side of ``+``).

    Returns:
        ``(terms, band_config, band_config_explicit, settings,
        is_composition)`` — ``settings`` is a :class:`_CompositionSettings`
        for a composition, or ``None`` for
        a bare term, which has none of these (nor a ``band_config``) to
        contribute; a bare term's ``band_config_explicit`` is always
        ``False`` for the same reason — it never held a genuine override of
        its own, only ever a value some composition it later joined would
        carry. ``None`` (the whole tuple) if ``x`` is neither shape —
        Python's operator protocol requires ``return NotImplemented``
        happen from ``__add__``/``__radd__`` itself, not from a plain
        helper, so the caller checks for this and returns it there.

    """
    if hasattr(x, 'terms'):
        return (list(x.terms), x.band_config, x._band_config_explicit,
                _CompositionSettings(x.checkpoint_terms, x.vectorize_columns,
                                     x.dt_seconds, tuple(x.detach_terms)),
                True)
    if hasattr(x, 'category') and callable(x):
        return [x], None, False, None, False
    return None


def _resolve_add_settings(
    self_settings: _CompositionSettings | None,
    other_settings: _CompositionSettings | None,
) -> dict:
    """Pick ``checkpoint_terms``/``vectorize_columns``/``dt_seconds``/
    ``detach_terms`` for ``+``.

    Each argument is that operand's :class:`_CompositionSettings`, or ``None``
    for a bare ``PhysicsTerm`` operand, which has none to contribute — this
    is also what distinguishes "a composition with these settings" from "no
    composition here", so no separate ``is_composition`` flag is needed.

    ``detach_terms`` is the union of both operands' names (``self``'s first):
    detaching is a property of a term, so it survives composition from either
    side and cannot conflict. The constructor validates the union against the
    combined term list.

    Returns:
        A dict of constructor kwargs to splice into the result's
        ``ComposablePhysics(...)`` call — empty when NEITHER operand is an
        existing composition, so ``term_a + term_b`` (itself a from-scratch
        composition — neither side has a prior composition to inherit
        settings from) gets the constructor's own defaults exactly as
        building it any other way would, rather than this function hard-
        coding a second copy of them.

    Raises:
        ValueError: both operands are compositions with DIFFERENT
            ``checkpoint_terms``/``vectorize_columns``/``dt_seconds`` —
            the same "incompatible, not silently resolved by operand order"
            rule :func:`_add_band_config` applies to ``band_config``;
            nothing says whether the LEFT or RIGHT operand's checkpointing,
            vectorization or timestep should win.

    """
    if self_settings is not None and other_settings is not None:
        if self_settings[:3] != other_settings[:3]:
            raise ValueError(
                "Both operands of this `+` are a ComposablePhysics with "
                "different checkpoint_terms/vectorize_columns/dt_seconds "
                f"({tuple(self_settings[:3])!r} vs "
                f"{tuple(other_settings[:3])!r}); nothing says "
                "which one should win. Make them match first, or build the "
                "combined composition directly with ComposablePhysics(...)."
            )
    settings = self_settings if self_settings is not None else other_settings
    if settings is None:
        return {}
    detach = tuple(dict.fromkeys(
        (self_settings.detach_terms if self_settings is not None else ())
        + (other_settings.detach_terms if other_settings is not None else ())))
    return dict(checkpoint_terms=settings.checkpoint_terms,
                vectorize_columns=settings.vectorize_columns,
                dt_seconds=settings.dt_seconds, detach_terms=detach)


def _is_float_array(x) -> bool:
    return isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating)


def _call_detached(term, state, diagnostics, forcing, terrain):
    """Call ``term`` with every derivative path through it cut.

    Inputs: every float ``jax.Array`` leaf of ``(state, diagnostics, forcing,
    terrain)`` is ``stop_gradient``-ed; integer/bool leaves and non-array
    entries (``_dt_seconds``, ``_band_config``, static plumbing) are left
    alone. Outputs: the tendency, and every diagnostic leaf the term PRODUCES
    or MODIFIES, are ``stop_gradient``-ed as well, which cuts the paths that
    do not come in through the four arguments: the term's own parameters (a
    traced value bound into its ``nnx.Param``) and anything else it closes
    over. A state, forcing or terrain leaf it stores verbatim under a
    diagnostic key is a produced diagnostic: only the INPUT ``diagnostics``
    are carried diagnostics.
    A leaf of the input ``diagnostics`` it PASSES THROUGH comes back as the very
    ``stop_gradient`` object it was given, and is swapped for the original
    input leaf, which restores the identity derivative of the carried
    diagnostic. The mapping is built here by ``id`` rather than assuming
    whether ``stop_gradient`` returns a new object (it may not for a concrete
    array); the substitution is leaf-wise over the OUTPUT structure, so keys a
    term adds or drops are handled, and a nested dict rebuilt around the same
    leaves still matches. A term that copies an unchanged leaf (a cast,
    ``jnp.asarray`` of a new buffer, a reshape round trip) loses that leaf's
    derivative: the safe direction.
    """
    originals: dict[int, object] = {}
    kept_alive = []

    def cut(x):
        if _is_float_array(x):
            return jax.lax.stop_gradient(x)
        return x

    def cut_diagnostic(x):
        y = cut(x)
        if y is not x:
            originals[id(y)] = x
            kept_alive.append(y)
        return y

    cut_args = (
        jax.tree_util.tree_map(cut, state),
        jax.tree_util.tree_map(cut_diagnostic, diagnostics),
        jax.tree_util.tree_map(cut, forcing),
        jax.tree_util.tree_map(cut, terrain),
    )
    tend, out_diagnostics = term(*cut_args)

    def restore_or_cut(x):
        original = originals.get(id(x))
        return cut(x) if original is None else original

    return (jax.tree_util.tree_map(cut, tend),
            jax.tree_util.tree_map(restore_or_cut, out_diagnostics))


def _add_band_config(self_band_config, self_explicit, other_band_config, other_explicit):
    """Merge ``(band_config, explicit)`` pairs for ``+`` — ONE total rule.

    Never derives or validates anything — that is entirely
    :meth:`ComposablePhysics._finalize`'s job, lazily, the next time
    ``cache_coords`` runs. This function only decides which
    ``(band_config, explicit)`` pair the combined composition carries
    forward, by ONE rule applied uniformly to every shape of ``+``,
    INDEPENDENT of which operand (if either) holds the active
    ``"radiation"``-category term:

    - An EXPLICIT override on either side is kept.
    - BOTH sides explicit and the values disagree: ambiguous (nothing says
      which override should win) — raise, naming both.
    - NEITHER side explicit (``None``/pending, or a value some prior
      ``_finalize`` call derived for a term set that may be completely
      different now): the result is ``(None, False)`` — pending, for
      :meth:`_finalize` to derive fresh from whatever radiation term
      ends up present in the FINAL combined term list. A derived value
      never survives an edit; only a genuine override does.

    Which side (if either) owns the active radiation term contributes
    NOTHING to this rule — it only decides something downstream, in
    :meth:`_finalize`: which backend an explicit override gets VALIDATED
    against (a *recognized* backend's real bands; an unrecognized one
    keeps the override unvalidated, since the override is the only way to
    describe such a backend's bands in the first place).

    **Why this replaced an earlier, radiation-term-aware version.** A
    prior version of this function branched on which operand's OWN terms
    included a ``"radiation"``-category one FIRST, and only fell back to
    comparing explicit values when NEITHER did. That branch was a third
    case-by-case special rule discovered on this exact merge (jax-gcm#926,
    GitHub review of PR #1096): it silently dropped a GENUINE explicit
    override sitting on the side with no radiation term whenever the
    OTHER side held even a bare, custom radiation
    :class:`~jcm.physics.physics_term.PhysicsTerm` — a bare term always
    reports ``(None, False)`` (see :func:`_unpack_add_operand`), so
    "whichever side owns radiation wins outright" preferred that
    ``(None, False)`` over a real override on the other side
    (``ComposablePhysics([consumer], band_config=custom) +
    CustomRadiation()`` silently went broadband at the next
    ``cache_coords()``). Each of the three rounds that found a variant of
    this bug patched the SHAPE it found, not the rule — removing the
    radiation-term check from this function entirely, rather than special-
    casing a fourth shape, is what makes a fourth round impossible: no
    branch here can ever again disagree about whether a VALUE on one side
    is real just because the OTHER side happens to look a certain way.

    Raises:
        ValueError: both operands are EXPLICIT and carry a DIFFERENT
            ``band_config``.

    Returns:
        ``(band_config, band_config_explicit)``.

    """
    if self_explicit and other_explicit:
        if self_band_config != other_band_config:
            raise ValueError(
                "Both operands of this `+` carry a DIFFERENT explicit "
                f"band_config ({self_band_config!r} vs "
                f"{other_band_config!r}); nothing says which should win. "
                "Pass matching overrides, or make only one side explicit."
            )
        return self_band_config, True
    if self_explicit:
        return self_band_config, True
    if other_explicit:
        return other_band_config, True
    return None, False


# ------------------------------------------------------------------
# Column vectorization helpers
# ------------------------------------------------------------------

def _flattened_column_sharding(coords):
    """Shardings for the flattened column layout, or ``(None, None)``.

    Physics flattens the ``(nlev, nlon, nlat)`` gridpoint state to
    ``(nlev, ncols)`` with longitude as the major axis (C-order reshape of the
    trailing two axes). dinosaur's ``physics_partition_spec`` —
    ``P(None, ('x', 'z'), 'y')`` by default — replicates the level axis and
    shards (lon, lat); merging the lon and lat mesh axes (lon first, matching
    the lon-major flatten) gives the sharding for the single column axis.

    Returns ``(state_sharding, surface_sharding)`` for the ``(nlev, ncols)``
    and ``(ncols,)`` ranks respectively, or ``(None, None)`` when no
    ``spmd_mesh`` is configured.

    Note: under the recommended longitude-only mesh ``(N, 1, 1)`` the merged
    axis reduces to ``'x'`` and the flatten is communication-free (only the
    major axis is sharded). A 2-D horizontal mesh (latitude split, ``y > 1``)
    is still correct but the flatten of two distinctly-sharded axes forces a
    reshard — keep latitude replicated to avoid it.
    """
    mesh = getattr(coords, "spmd_mesh", None)
    if mesh is None:
        return None, None

    spec = getattr(
        coords, "physics_partition_spec", PartitionSpec(None, ("x", "z"), "y"),
    )
    level, lon, lat = spec

    def _as_tuple(axis):
        if axis is None:
            return ()
        return tuple(axis) if isinstance(axis, tuple) else (axis,)

    merged = _as_tuple(lon) + _as_tuple(lat)  # lon-major flatten
    if not merged:
        col = None
    elif len(merged) == 1:
        col = merged[0]
    else:
        col = merged

    return (
        NamedSharding(mesh, PartitionSpec(level, col)),
        NamedSharding(mesh, PartitionSpec(col)),
    )


def flattened_column_shard_count(coords) -> tuple[int, str | None]:
    """Devices the flattened column axis is split over, and their platform.

    Returns ``(n_shards, platform)`` for the column sharding that
    :func:`_flattened_column_sharding` derives from ``coords``: the product of
    the mesh-axis sizes the column axis is partitioned over, and the platform
    (``"cpu"``, ``"gpu"``...) of the mesh's devices. ``(1, None)`` when no
    ``spmd_mesh`` is configured (or the column axis is replicated), where the
    platform is the process default backend. Terms that lay out their own
    column loop (``RRTMGPRadiation``'s column blocks) use it to keep every
    block spread over all the devices.
    """
    _, surface = _flattened_column_sharding(coords)
    if surface is None:
        return 1, None
    col = surface.spec[0]
    axes = () if col is None else (col if isinstance(col, tuple) else (col,))
    n = 1
    for axis in axes:
        n *= surface.mesh.shape[axis]
    return n, next(iter(surface.mesh.devices.flat)).platform


def _shard_columns(tree, state_sharding, surface_sharding):
    """Constrain flattened column leaves to ``state``/``surface`` shardings.

    2-D ``(nlev, ncols)`` leaves take ``state_sharding``; 1-D ``(ncols,)``
    surface leaves take ``surface_sharding``. A no-op when ``state_sharding``
    is ``None`` (single device). Works on both ``PhysicsState`` and the plain
    tendency-accumulator dict (the tracers sub-dict is traversed by tree_map).
    """
    if state_sharding is None:
        return tree

    def constrain(x):
        ndim = getattr(x, "ndim", None)
        if ndim == 2:
            return jax.lax.with_sharding_constraint(x, state_sharding)
        if ndim == 1:
            return jax.lax.with_sharding_constraint(x, surface_sharding)
        return x

    return jax.tree_util.tree_map(constrain, tree)


def _reshape_state_to_columns(state, nlev, ncols):
    """Reshape PhysicsState fields from 3D (nlev, nlon, nlat) to columns (nlev, ncols)."""
    from jcm.physics_interface import PhysicsState as PS

    def reshape_field(field):
        if field.ndim == 3:
            return field.reshape(nlev, ncols)
        elif field.ndim == 2:
            return field.reshape(ncols)
        return field

    reshaped = jax.tree_util.tree_map(reshape_field, {
        "u_wind": state.u_wind,
        "v_wind": state.v_wind,
        "temperature": state.temperature,
        "specific_humidity": state.specific_humidity,
        "geopotential": state.geopotential,
        "normalized_surface_pressure": state.normalized_surface_pressure,
    })
    tracers = {
        name: tracer.reshape(nlev, ncols)
        for name, tracer in state.tracers.items()
    }
    return PS(**reshaped, tracers=tracers)


def _accumulate(acc, tend):
    """Accumulate column-format tendencies."""
    return {
        "u_wind": acc["u_wind"] + tend.u_wind,
        "v_wind": acc["v_wind"] + tend.v_wind,
        "temperature": acc["temperature"] + tend.temperature,
        "specific_humidity": (
            acc["specific_humidity"] + tend.specific_humidity
        ),
        "tracers": {
            name: acc["tracers"][name] + tend.tracers.get(name, 0.0)
            for name in acc["tracers"]
        },
    }


def _reshape_tendencies_to_3d(tendencies, nlev, nlat, nlon):
    """Reshape column tendencies back to 3D (nlev, nlon, nlat)."""
    from jcm.physics_interface import PhysicsTendency as PT

    def reshape_to_3d(field):
        if field.ndim == 2:
            return field.reshape(nlev, nlon, nlat)
        return field

    return PT(
        u_wind=reshape_to_3d(tendencies["u_wind"]),
        v_wind=reshape_to_3d(tendencies["v_wind"]),
        temperature=reshape_to_3d(tendencies["temperature"]),
        specific_humidity=reshape_to_3d(
            tendencies["specific_humidity"],
        ),
        tracers={
            name: field.reshape(nlev, nlon, nlat)
            for name, field in tendencies["tracers"].items()
        },
    )
