"""Supported multi-step differentiation of a jcm run.

Differentiating a multi-step run by hand on ``Model._get_op_split_step_fn``
hits three traps. This module is the supported way round each.

1. **Parameters are not traced arguments.** ``Model._run_from_state`` is
   jitted with ``self`` static, and ``ComposablePhysics`` wraps each term in
   ``jax.checkpoint(term)``, whose trace cache is keyed by the term OBJECT.
   Patching an ``nnx.Param`` on a live model and re-tracing therefore reuses the
   first trace (a stale value) or leaks a tracer from it
   (``UnexpectedTracerError``). Here a parameter enters only through a
   :class:`ParameterBinding`: ``bind(values)`` returns a FRESH physics object
   graph (``nnx.merge``) carrying the values, so the per-term checkpoint cache
   misses by construction and no earlier trace can be reused. The bound physics
   is handed to :meth:`jcm.model.Model.step_function` for one trace, and the
   control parameters ``theta`` are traced ARGUMENTS of the jitted programs of a
   :class:`Rollout`, never closure constants, so one compiled program serves
   every ``theta``.
2. **A tape over the whole run does not fit.** ``jax.grad`` through a
   ``lax.scan`` or python loop of steps holds every step's reverse tape.
   :meth:`Rollout.tangent` carries a forward tangent one step at a time (memory:
   one step's forward tangent) and :meth:`Rollout.adjoint` stores a host
   snapshot every ``segment_steps`` steps, recomputes one segment at a time and
   pulls the cotangent back one step at a time (memory: one step's reverse tape
   plus one segment of states). Both are python loops over ONE jitted program;
   there is no ``lax.scan`` over steps.
3. **Derivative cuts by ``stop_gradient`` on a term's inputs** also cut every
   diagnostic the term merely passes through, and cutting one edge of a balanced
   pair (a source without its sink) makes growth worse. A cut is made on a
   whole term (``ComposablePhysics.with_detached_terms``), which removes its
   sources and sinks together, and :func:`fixed_meteorology` combines that with
   a ``detach_state`` that stop-gradients the dycore state and a
   ``detach_carry`` that does the same for the meteorological carry slots (the
   post-physics anchor and the previous-step record), so that derivatives flow
   only through the kept terms and the transport of the kept tracers.

Conventions
-----------
* Steps are counted from 1 within a call: ``record_steps`` and the ``k`` of
  ``step_loss(state, carry, k)`` refer to the state AFTER step ``k``.
* The clock advances as in ``Model._run_from_state``: step ``j`` (0-based in the
  call) is taken at ``start_time + j * dt`` with step counter ``start_step + j``.
  The clock is never differentiated.
* Integer and bool leaves carry ``float0`` tangents and cotangents.
* Snapshots kept by :meth:`Rollout.adjoint` live on the host (numpy).
* Parameters are the ``nnx.Param`` values of the physics. A term may hold
  several ``nnx.Param`` attributes (SPEEDY terms hold up to three); a parameter
  is addressed by term name, field name and, if the field name is not unique
  within the term, the attribute name. A parameter held in a plain
  ``nnx.Variable`` (e.g. the SPEEDY and ECHAM surface terms' ``surface_params`` /
  ``params``) is part of the model's static structure and is NOT reachable
  here (tracked in #1275).
"""
from __future__ import annotations

import dataclasses
import logging
from typing import Any, Callable, ClassVar

import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
from flax import nnx
from jax.flatten_util import ravel_pytree

from jcm.date import DateData
from jcm.physics_interface import POST_PHYSICS_STATE_KEY

logger = logging.getLogger(__name__)

__all__ = [
    "ParameterBinding", "split_parameters", "get_parameter", "set_parameter",
    "parameter_control", "parameter_scale", "forcing_offset", "forcing_scale",
    "forcing_scale_entries", "combine_controls",
    "Rollout", "PrimalResult", "TangentResult", "AdjointResult",
    "fixed_meteorology", "column_eigenvalues",
]

_NO_TERM = "<physics>"


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


def _address(physics, path) -> tuple[str, str]:
    """``(term name, attribute path)`` of an ``nnx`` state path.

    ``ComposablePhysics`` holds its terms in ``nnx.List`` ``terms``, so a
    parameter of the i-th term has the state path ``('terms', i, attr, ...)``.
    Anything else (a parameter held by the composition itself) is filed under
    the pseudo-term ``"<physics>"`` with the whole dotted path as attribute.
    """
    if len(path) >= 3 and path[0] == "terms" and isinstance(path[1], int):
        return physics.terms[path[1]].name, ".".join(str(p) for p in path[2:])
    return _NO_TERM, ".".join(str(p) for p in path)


@dataclasses.dataclass(frozen=True)
class ParameterBinding:
    """The ``nnx.Param`` values of a physics object and a way to put them back.

    Attributes
    ----------
    values : dict
        ``{term_name: {attribute: value}}``: the value held by every
        ``nnx.Param`` of the physics (typically a ``flax.struct.dataclass`` of
        numeric tunables). Its leaves are differentiable.

    """

    values: dict
    _graphdef: Any = dataclasses.field(repr=False)
    _rest: Any = dataclasses.field(repr=False)
    _template: tuple = dataclasses.field(repr=False)

    def bind(self, values: dict):
        """Return a FRESH physics object graph carrying ``values``.

        Everything that is not an ``nnx.Param`` (cached coordinates, static
        configuration, non-Param ``nnx.Variable`` state) is carried over
        unchanged by ``nnx.merge``, so the result is a drop-in for the original
        in :meth:`jcm.model.Model.step_function`. The term objects are new, which
        is what makes the per-term ``jax.checkpoint`` trace cache miss.

        Parameters
        ----------
        values : dict
            Same structure as :attr:`values`; leaves may be tracers.

        Returns
        -------
        ComposablePhysics
            A new physics object (same type as the one that was split).

        """
        flat = []
        for path, var, key in self._template:
            term, attr = key
            try:
                value = values[term][attr]
            except KeyError:
                raise ValueError(
                    f"values has no entry for term {term!r}, attribute "
                    f"{attr!r}; build it from ParameterBinding.values.") from None
            flat.append((path, var.replace(value=value)))
        return nnx.merge(self._graphdef, nnx.from_flat_state(flat), self._rest)


def split_parameters(physics) -> ParameterBinding:
    """Split ``physics`` into its ``nnx.Param`` values and the rest.

    Parameters
    ----------
    physics : ComposablePhysics
        A physics composition whose terms have unique names.

    Returns
    -------
    ParameterBinding
        ``.values`` is ``{term_name: {attribute: value}}`` and ``.bind(values)``
        rebuilds a fresh physics from such a dict.

    Raises
    ------
    ValueError
        If two terms share a name (a parameter could not be addressed).

    """
    terms = getattr(physics, "terms", ())
    names = [t.name for t in terms]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(
            f"Term names must be unique to address parameters; duplicated: {dup}.")
    graphdef, params, rest = nnx.split(physics, nnx.Param, ...)
    template = []
    values: dict = {}
    for path, var in nnx.to_flat_state(params):
        term, attr = _address(physics, path)
        template.append((path, var, (term, attr)))
        values.setdefault(term, {})[attr] = var.get_value()
    return ParameterBinding(values, graphdef, rest, tuple(template))


def _entry(values: dict, term: str, field: str, attribute: str | None):
    """``(attribute, struct)`` holding ``field`` in ``values[term]``."""
    if term not in values:
        raise ValueError(f"Unknown term {term!r}; terms with parameters: "
                         f"{sorted(values)}.")
    entries = values[term]
    if attribute is not None:
        if attribute not in entries:
            raise ValueError(f"Term {term!r} has no parameter attribute "
                             f"{attribute!r}; it has {sorted(entries)}.")
        hits = [attribute]
    else:
        hits = [a for a, v in entries.items()
                if dataclasses.is_dataclass(v) and field in {
                    f.name for f in dataclasses.fields(v)}]
    if not hits:
        avail = {a: [f.name for f in dataclasses.fields(v)]
                 for a, v in entries.items() if dataclasses.is_dataclass(v)}
        raise ValueError(f"Term {term!r} has no parameter field {field!r}; "
                         f"available (by attribute): {avail}.")
    if len(hits) > 1:
        raise ValueError(f"Field {field!r} of term {term!r} is ambiguous "
                         f"(held by attributes {hits}); pass attribute=.")
    struct = entries[hits[0]]
    if not (dataclasses.is_dataclass(struct)
            and field in {f.name for f in dataclasses.fields(struct)}):
        raise ValueError(f"Attribute {hits[0]!r} of term {term!r} is not a "
                         f"dataclass with a field {field!r}.")
    return hits[0], struct


def get_parameter(values: dict, term: str, field: str, *,
                  attribute: str | None = None):
    """Read one parameter field from a ``values`` dict.

    Parameters
    ----------
    values : dict
        ``ParameterBinding.values`` (or a modified copy).
    term : str
        ``PhysicsTerm.name`` of the term.
    field : str
        Field name of the parameter dataclass.
    attribute : str, optional
        Name of the ``nnx.Param`` attribute on the term; only needed when the
        term holds several dataclasses that all have a field ``field``.

    Returns
    -------
    The field's value.

    """
    _, struct = _entry(values, term, field, attribute)
    return getattr(struct, field)


def set_parameter(values: dict, term: str, field: str, value, *,
                  attribute: str | None = None) -> dict:
    """Return a copy of ``values`` with one parameter field replaced.

    Parameters
    ----------
    values, term, field, attribute
        As :func:`get_parameter`.
    value
        New field value (may be a tracer).

    Returns
    -------
    dict
        A new ``values``; the input is not modified.

    """
    attr, struct = _entry(values, term, field, attribute)
    return {**values, term: {**values[term],
                             attr: dataclasses.replace(struct, **{field: value})}}


# ---------------------------------------------------------------------------
# Controls: theta -> (values, forcing)
# ---------------------------------------------------------------------------


def _as_theta(theta, like=None):
    """``theta`` as an array in the dtype of ``like`` when that is an array."""
    dtype = getattr(like, "dtype", None)
    if dtype is not None and jnp.issubdtype(dtype, jnp.floating):
        return jnp.asarray(theta, dtype=dtype)
    return jnp.asarray(theta)


def parameter_control(term: str, field: str, *, attribute: str | None = None
                      ) -> Callable:
    """Control whose ``theta`` replaces one physics parameter field.

    Parameters
    ----------
    term, field, attribute
        Address of the parameter, see :func:`get_parameter`.

    Returns
    -------
    callable
        ``controls(theta, values, forcing) -> (values, forcing)``. ``theta`` has
        the shape of the field (a scalar for a scalar tunable).

    """
    def controls(theta, values, forcing):
        cur = get_parameter(values, term, field, attribute=attribute)
        if isinstance(cur, (bool, int)) or (
                hasattr(cur, "dtype")
                and not jnp.issubdtype(cur.dtype, jnp.floating)):
            raise ValueError(f"{term}.{field} is not a floating-point "
                             "parameter and cannot be differentiated.")
        return set_parameter(values, term, field, _as_theta(theta, cur),
                             attribute=attribute), forcing
    return controls


def parameter_scale(term: str, field: str, *, mask=None,
                    attribute: str | None = None) -> Callable:
    """Control scaling one parameter field by ``1 + (theta - 1) * mask``.

    ``theta = 1`` is the identity and ``theta`` is the *relative* value of the
    parameter, so a finite-difference step of 0.01 is a 1 % change. With a
    ``mask`` of the field's horizontal shape the scaled field becomes an
    array (a scalar tunable that the term broadcasts against its columns),
    which is how a regional scale of a global emission tunable is expressed.

    Parameters
    ----------
    term, field, attribute
        Address of the parameter, see :func:`get_parameter`.
    mask : array, optional
        Multiplies ``theta - 1``; ``None`` is all ones (a uniform scale).

    Returns
    -------
    callable
        ``controls(theta, values, forcing) -> (values, forcing)``; ``theta`` is
        a scalar.

    """
    def controls(theta, values, forcing):
        cur = get_parameter(values, term, field, attribute=attribute)
        if isinstance(cur, (bool, int)) or (
                hasattr(cur, "dtype")
                and not jnp.issubdtype(cur.dtype, jnp.floating)):
            raise ValueError(f"{term}.{field} is not a floating-point "
                             "parameter and cannot be differentiated.")
        base = jnp.asarray(cur)
        m = 1.0 if mask is None else jnp.asarray(mask, base.dtype)
        th = jnp.asarray(theta, base.dtype)
        return set_parameter(values, term, field, base * (1.0 + (th - 1.0) * m),
                             attribute=attribute), forcing
    return controls


def forcing_scale_entries(field: str, keys, mask=None) -> Callable:
    """Control scaling named entries of a dict-valued forcing field.

    For forcing fields that hold a mapping of time series (such as
    ``anthropogenic_emissions``, keyed by sector and species). Each listed
    entry is multiplied by ``1 + (theta - 1) * mask``; ``theta = 1`` is the
    identity and entries not listed are untouched.

    Parameters
    ----------
    field : str
        Attribute name on ``ForcingData`` holding a mapping.
    keys : sequence of str
        Entries to scale; every one must exist.
    mask : array, optional
        As :func:`forcing_offset`.

    Returns
    -------
    callable
        ``controls(theta, values, forcing) -> (values, forcing)``.

    """
    keys = tuple(keys)

    def controls(theta, values, forcing):
        from jcm.forcing import TimeSeries

        cur = getattr(forcing, field, None)
        if not isinstance(cur, dict) or not cur:
            raise ValueError(
                f"Forcing field {field!r} is not a non-empty mapping "
                f"(got {type(cur).__name__}); the run has no such entries to scale.")
        missing = [k for k in keys if k not in cur]
        if missing:
            raise ValueError(f"Forcing field {field!r} has no entries {missing}; "
                             f"available: {sorted(cur)}.")

        def scale(a):
            m = 1.0 if mask is None else jnp.asarray(mask, a.dtype)
            return a * (1.0 + (jnp.asarray(theta, a.dtype) - 1.0) * m)

        new = dict(cur)
        for k in keys:
            leaf = cur[k]
            new[k] = (dataclasses.replace(leaf, values=scale(leaf.values))
                      if isinstance(leaf, TimeSeries) else scale(jnp.asarray(leaf)))
        return values, dataclasses.replace(forcing, **{field: new})
    return controls


def _apply_to_field(forcing, field: str, fn):
    """Apply ``fn`` to the data of one (time-dependent) forcing field.

    A ``TimeSeries`` leaf is modified in its ``values`` (time on axis 0), so
    ``ForcingData.select`` slices the controlled data; a plain array is
    modified directly.
    """
    from jcm.forcing import TimeSeries

    cur = getattr(forcing, field, None)
    if cur is None:
        raise ValueError(f"Forcing has no field {field!r} to control.")
    if isinstance(cur, TimeSeries):
        new = dataclasses.replace(cur, values=fn(cur.values))
    else:
        new = fn(jnp.asarray(cur))
    return dataclasses.replace(forcing, **{field: new})


def forcing_offset(field: str, mask=None) -> Callable:
    """Control adding ``theta * mask`` to a forcing field (identity at 0).

    Parameters
    ----------
    field : str
        Attribute name on ``ForcingData`` (e.g. ``"sea_surface_temperature"``).
    mask : array, optional
        Broadcast against the field's trailing (horizontal) axes, so it applies
        at every time of a ``TimeSeries``. ``None`` is all ones.

    Returns
    -------
    callable
        ``controls(theta, values, forcing) -> (values, forcing)``; ``theta`` is
        a scalar or an array broadcastable against the field.

    """
    def controls(theta, values, forcing):
        def fn(a):
            m = 1.0 if mask is None else jnp.asarray(mask, a.dtype)
            return a + jnp.asarray(theta, a.dtype) * m
        return values, _apply_to_field(forcing, field, fn)
    return controls


def forcing_scale(field: str, mask=None) -> Callable:
    """Control multiplying a forcing field by ``1 + (theta - 1) * mask``.

    ``theta = 1`` is the identity; where ``mask`` is 0 the field is unchanged.

    Parameters
    ----------
    field, mask
        As :func:`forcing_offset`.

    Returns
    -------
    callable
        ``controls(theta, values, forcing) -> (values, forcing)``.

    """
    def controls(theta, values, forcing):
        def fn(a):
            m = 1.0 if mask is None else jnp.asarray(mask, a.dtype)
            return a * (1.0 + (jnp.asarray(theta, a.dtype) - 1.0) * m)
        return values, _apply_to_field(forcing, field, fn)
    return controls


def combine_controls(*controls: Callable) -> Callable:
    """Apply several controls in order; ``theta`` is the tuple of their thetas."""
    def combined(theta, values, forcing):
        if len(theta) != len(controls):
            raise ValueError(f"theta must be a tuple of {len(controls)} "
                             f"entries, got {len(theta)}.")
        for ctl, th in zip(controls, theta):
            values, forcing = ctl(th, values, forcing)
        return values, forcing
    return combined


# ---------------------------------------------------------------------------
# Pytree helpers
# ---------------------------------------------------------------------------


def _is_float(x) -> bool:
    dt = getattr(x, "dtype", None)
    return dt is not None and dt != jax.dtypes.float0 and jnp.issubdtype(
        dt, jnp.inexact)


def _zero_tangent(tree):
    """Zeros for float leaves, ``float0`` for everything else."""
    def z(a):
        a = jnp.asarray(a)
        if _is_float(a):
            return jnp.zeros_like(a)
        return np.zeros(a.shape, jax.dtypes.float0)
    return jax.tree_util.tree_map(z, tree)


def _tangent_like(primal, given):
    """``given`` coerced to the tangent type of ``primal`` (None: zeros)."""
    if given is None:
        return _zero_tangent(primal)
    return jax.tree_util.tree_map(
        lambda p, g: (jnp.asarray(g, dtype=jnp.asarray(p).dtype)
                      if _is_float(p) else
                      np.zeros(jnp.shape(p), jax.dtypes.float0)),
        primal, given)


def _add_ct(a, b):
    """Sum of two cotangent/tangent trees, leaving ``float0`` leaves alone."""
    return jax.tree_util.tree_map(
        lambda x, y: x if x.dtype == jax.dtypes.float0 else x + y, a, b)


def _leaf_names(tree, prefix: str) -> list[str]:
    """``keystr`` names of the float leaves of ``tree`` (``prefix`` first).

    Registered dataclass pytrees (the dycore ``State``) flatten with bare index
    keys, so the first level is named from the dataclass fields when their
    concatenated flattening is exactly the tree's own (checked by identity).
    """
    leaves = jax.tree_util.tree_leaves(tree)
    names = None
    if dataclasses.is_dataclass(tree):
        names, flat = [], []
        for f in dataclasses.fields(tree):
            sub = jax.tree_util.tree_flatten_with_path(getattr(tree, f.name))[0]
            names += [f".{f.name}{jax.tree_util.keystr(p)}" for p, _ in sub]
            flat += [v for _, v in sub]
        if len(flat) != len(leaves) or any(a is not b for a, b in zip(flat, leaves)):
            names = None
    if names is None:
        names = [jax.tree_util.keystr(p)
                 for p, _ in jax.tree_util.tree_flatten_with_path(tree)[0]]
    return [prefix + n for n, v in zip(names, leaves) if _is_float(v)]


def column_eigenvalues(step: Callable, columns, *inputs) -> jax.Array:
    """Eigenvalues of each independent column's one-step Jacobian.

    ``step(state, *inputs)`` advances one column and returns its new state
    with the same fields and shapes. For a term returning a tendency, form
    ``state + dt * tendency`` in the step. Include evolving carry in the
    state to measure its feedback. Extra inputs are held fixed.

    Every array has a leading column axis, removed before calling ``step``.
    State leaves must be float32 or float64 arrays. The result has shape
    ``(columns, scalar state entries per column)``, in no particular order.
    """
    leaves = jax.tree.leaves(columns)
    if not leaves or any(getattr(x, "dtype", None) not in (jnp.float32, jnp.float64)
                         for x in leaves):
        raise ValueError("Expected floating-point state arrays (float32 or float64)")
    if any(not x.ndim or not x.size for x in leaves):
        raise ValueError("Each state field needs a nonempty column axis and data")

    def spectrum(args):
        state, *fixed = args
        flat, unpack = ravel_pytree(state)

        def advance(x):
            updated = step(unpack(x), *fixed)
            if jax.tree.structure(updated) != jax.tree.structure(state):
                raise ValueError("Column step changed the state structure")
            if any(a.shape != b.shape for a, b in zip(
                    jax.tree.leaves(state), jax.tree.leaves(updated))):
                raise ValueError("Column step changed a state field shape")
            return ravel_pytree(updated)[0]

        return jnp.linalg.eigvals(jax.jacfwd(advance)(flat))

    # Keep only one dense Jacobian in memory at a time.
    return jax.lax.map(spectrum, (columns, *inputs))


def _monitor(tree) -> jax.Array:
    """``(n_float_leaves, 3)``: max|x|, RMS and non-finite count per float leaf.

    Max and RMS are over the finite entries; the RMS is scaled by the max so the
    squares cannot overflow. Each leaf is examined in its own precision, and
    the result has the widest float type among the leaves, so a float64
    tangent beyond the float32 range is counted as finite and its size is
    reported, not rounded to infinity.
    """
    rows = []
    for v in jax.tree_util.tree_leaves(tree):
        if not _is_float(v):
            continue
        a = jnp.abs(v).ravel()
        fin = jnp.isfinite(a)
        af = jnp.where(fin, a, 0.0)
        m = jnp.max(af, initial=0.0)
        safe = jnp.where(m > 0, m, 1.0)
        nfin = jnp.maximum(jnp.sum(fin), 1)
        rms = jnp.where(m > 0, m * jnp.sqrt(jnp.sum((af / safe) ** 2) / nfin), 0.0)
        rows.append(jnp.stack([m, rms, jnp.sum(~fin).astype(a.dtype)]))
    if not rows:
        return jnp.zeros((0, 3), jnp.float32)
    return jnp.stack(rows)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


class _MonitorMixin:
    """Growth-monitor helpers shared by the tangent and adjoint results."""

    monitor: np.ndarray
    leaf_names: list
    steps_run: np.ndarray
    _first_is_min: ClassVar[bool] = True

    def first_nonfinite_step(self) -> int | None:
        """First step in propagation order with a non-finite entry, else None.

        For a tangent this is the smallest such step ``k``; for an adjoint the
        largest (the cotangent travels from the last step to the first, and
        entry ``k`` is the cotangent at the INPUT of step ``k``).
        """
        if self.monitor.shape[0] == 0:
            return None
        bad = np.where(self.monitor[:, :, 2].sum(axis=1) > 0)[0]
        if bad.size == 0:
            return None
        k = self.steps_run[bad]
        return int(k.min() if self._first_is_min else k.max())

    def growth(self, leaf: str | None = None, reference_step: int | None = None
               ) -> np.ndarray:
        """Max-abs of the tangent/cotangent per step, relative to one step.

        Parameters
        ----------
        leaf : str, optional
            One of :attr:`leaf_names`; ``None`` takes the maximum over leaves.
        reference_step : int, optional
            Step whose value is 1 (default: the first step run). Entries are
            ``inf``/``nan`` where the reference value is 0.

        Returns
        -------
        numpy.ndarray
            One entry per step run (ascending step order).

        """
        if leaf is None:
            m = self.monitor[:, :, 0].max(axis=1) if self.monitor.shape[1] else \
                np.zeros(self.monitor.shape[0])
        else:
            m = self.monitor[:, self.leaf_names.index(leaf), 0]
        ref = self.steps_run[0] if reference_step is None else reference_step
        idx = np.where(self.steps_run == ref)[0]
        if idx.size == 0:
            raise ValueError(f"reference_step {ref} was not run.")
        with np.errstate(divide="ignore", invalid="ignore"):
            return m / m[idx[0]]


@dataclasses.dataclass
class PrimalResult:
    """Result of :meth:`Rollout.primal`.

    Attributes
    ----------
    steps : numpy.ndarray
        Recorded step numbers (counted from 1).
    objective : dict
        Name -> array over ``steps`` of the objective values.
    state, carry
        Final dycore state and physics carry (device arrays).

    """

    steps: np.ndarray
    objective: dict
    state: Any
    carry: Any


@dataclasses.dataclass
class TangentResult(_MonitorMixin):
    """Result of :meth:`Rollout.tangent`.

    Attributes
    ----------
    steps : numpy.ndarray
        Recorded step numbers (counted from 1; includes the stopping step if the
        run stopped on a non-finite tangent).
    objective, d_objective : dict
        Name -> arrays over ``steps`` of objective values and tangents.
    state, carry, dstate, dcarry
        Final primal and tangent (the tangent's integer leaves are ``float0``).
    monitor : numpy.ndarray
        ``(len(steps_run), n_leaves, 3)``: max|t|, RMS and non-finite count of
        every float leaf of the (state, carry) tangent after each step.
    leaf_names : list
        ``jax.tree_util.keystr`` names of the monitor's leaves (state, then
        carry).
    steps_run : numpy.ndarray
        Steps executed (``1..n`` or up to the stopping step).

    """

    steps: np.ndarray
    objective: dict
    d_objective: dict
    state: Any
    carry: Any
    dstate: Any
    dcarry: Any
    monitor: np.ndarray
    leaf_names: list
    steps_run: np.ndarray


@dataclasses.dataclass
class AdjointResult(_MonitorMixin):
    """Result of :meth:`Rollout.adjoint`.

    Attributes
    ----------
    loss : float
        ``sum_k step_loss(state_k, carry_k, k)`` over ``loss_steps``.
    grad_theta, grad_state, grad_carry
        Gradients of ``loss`` with respect to ``theta`` and the initial state
        and carry (integer leaves are ``float0``).
    monitor : numpy.ndarray
        ``(n_steps, n_leaves, 3)``; row ``k - 1`` is the cotangent of the
        (state, carry) at the INPUT of step ``k``.
    leaf_names, steps_run
        As :class:`TangentResult`.

    """

    loss: float
    grad_theta: Any
    grad_state: Any
    grad_carry: Any
    monitor: np.ndarray
    leaf_names: list
    steps_run: np.ndarray
    _first_is_min: ClassVar[bool] = False


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------


def _check_steps(steps, n_steps: int, what: str) -> np.ndarray:
    arr = np.unique(np.asarray([] if steps is None else list(steps), dtype=int))
    if arr.size and (arr[0] < 1 or arr[-1] > n_steps):
        raise ValueError(f"{what} must lie in 1..{n_steps}; got {arr.tolist()}.")
    return arr


class Rollout:
    """Differentiable multi-step run of a :class:`jcm.model.Model`.

    The single-step primal, ``jvp`` and ``vjp`` programs are jitted once per
    instance (on first use): ``theta``, state, carry, forcing and clock are
    traced arguments, so every call with a new ``theta`` reuses the compiled
    programs, and each trace builds its physics afresh from
    :meth:`ParameterBinding.bind`. ``detach_state`` and ``detach_carry`` are
    differentiated in a program of their own that acts on the tangent
    (cotangent) between steps, so the differentiated step is the same program
    with and without them.

    Parameters
    ----------
    model : jcm.model.Model
        Supplies the dycore, terrain, time step and (unless ``physics`` is
        given) the physics. Parameter values and the cached coordinates are those
        of the physics at construction.
    forcing : ForcingData
        Boundary conditions; may be modified by ``controls``.
    controls : callable, optional
        ``controls(theta, values, forcing) -> (values, forcing)``, see
        :func:`parameter_control`, :func:`forcing_offset`,
        :func:`forcing_scale` and :func:`combine_controls`. ``None``: the run
        depends only on the initial state and carry.
    objective : callable, optional
        ``objective(state, carry) -> dict[str, scalar]``, evaluated at the
        recorded steps.
    detach_state : callable, optional
        ``detach_state(state) -> state`` applied to the dycore state after every
        step; must be the identity on values (see :func:`fixed_meteorology`).
    detach_carry : callable, optional
        ``detach_carry(carry) -> carry`` applied to the physics carry after every
        step, alongside ``detach_state`` (the tangent, the cotangent and the
        loss gradient at a step all see it); must be the identity on values. The carry holds copies of
        the meteorology (the post-physics anchor, the previous-step record) that
        a kept term differences against the state, so cutting only the state
        would leave one side of that difference differentiable.
    physics : ComposablePhysics, optional
        Physics to differentiate in place of ``model.physics`` (e.g. with
        detached terms); it must be structurally identical to it.
    pin_state, pin_carry : callable, optional
        ``pin_state(state, reference_state)`` and
        ``pin_carry(carry, reference_carry)`` from :func:`pin_meteorology`;
        needed only by :meth:`primal_pinned`. Given together with a cut that
        they do not match, with only one of ``detach_state`` and
        ``detach_carry``, with a cut that detaches terms whole, or as only
        one of the two, the constructor raises ``ValueError``
        (see :func:`pin_meteorology`).

    """

    def __init__(self, model, forcing, *, controls: Callable | None = None,
                 objective: Callable | None = None,
                 detach_state: Callable | None = None,
                 detach_carry: Callable | None = None, physics=None,
                 pin_state: Callable | None = None,
                 pin_carry: Callable | None = None):
        """Snapshot the physics parameters and set up lazily jitted programs."""
        self.model = model
        self.forcing = forcing
        self._controls = controls
        self._objective = objective
        self._detach = detach_state
        self._detach_carry = detach_carry
        self._has_cut = detach_state is not None or detach_carry is not None
        self._pin_state = pin_state
        self._pin_carry = pin_carry
        physics = physics if physics is not None else model.physics
        self._check_pin(detach_state, detach_carry, physics)
        self._binding = split_parameters(physics)
        self._dt = int(model.dt_si.m)
        self._programs: dict = {}
        self._loss_programs: dict = {}

    def _check_pin(self, detach_state, detach_carry, physics):
        """Refuse a pin that is not the forward map of the cut.

        The pin reproduces the between-step cut of a physics with no term
        detached whole, selecting the same leaves. A tag
        (``_cut_leaves = (no term detached, kept tracers)``) on the functions
        of :func:`fixed_meteorology` and :func:`pin_meteorology` makes the
        selection checkable; functions without it are the caller's
        responsibility. The detached terms are read from ``physics``, the
        composition the rollout differentiates, whoever built it.
        """
        if self._pin_state is None and self._pin_carry is None:
            return
        if self._pin_state is None or self._pin_carry is None:
            raise ValueError("A pin needs both pin_state and pin_carry: with "
                             "one of them part of the cut is not reproduced.")
        # Both halves of the cut: the pin overwrites state and carry leaves,
        # so a tangent that cuts only one of them differentiates another map.
        if detach_state is None or detach_carry is None:
            raise ValueError("A pin is the forward map of a cut: pass the "
                             "detach_state and detach_carry it pins for.")
        pin_tags = {getattr(f, "_cut_leaves", None)
                    for f in (self._pin_state, self._pin_carry)} - {None}
        cut_tags = {getattr(f, "_cut_leaves", None)
                    for f in (detach_state, detach_carry)} - {None}
        detached = tuple(getattr(physics, "detach_terms", ()) or ())
        if detached or any(not all_kept for all_kept, _ in cut_tags):
            raise ValueError(
                "The cut detaches terms whole (keep_terms a list that omits "
                f"a term, or physics.detach_terms; detached here: "
                f"{list(detached)}), which also cuts inside the step; a "
                "step-boundary pin does not reproduce that. Use "
                "keep_terms='all' on a physics with no detached term.")
        norm = lambda tags: {(a, frozenset(k)) for a, k in tags}  # noqa: E731
        if len(norm(cut_tags)) > 1 or len(norm(pin_tags)) > 1 or (
                cut_tags and pin_tags and norm(cut_tags) != norm(pin_tags)):
            raise ValueError(
                f"The pin and the cut select different leaves (cut {cut_tags}, "
                f"pin {pin_tags}): build both with the same keep_tracers and "
                "close_coupled_tracers.")

    # -- single step ------------------------------------------------------

    def _step(self, forcing, theta, x, c, clock, k):
        """One step with the controls applied to a freshly bound physics."""
        values, f = self._binding.values, forcing
        if self._controls is not None:
            values, f = self._controls(theta, values, f)
        physics = self._binding.bind(values)
        step = self.model.step_function(f, physics=physics)
        return step(x, c, DateData(clock, k, self._dt))

    def _cut(self, x, c):
        """``detach_state`` and ``detach_carry`` applied to a step's output."""
        if self._detach is not None:
            x = self._detach(x)
        if self._detach_carry is not None:
            c = self._detach_carry(c)
        return x, c

    def _program(self, name: str):
        """Return the jitted program ``name``, built on first use."""
        if name in self._programs:
            return self._programs[name]

        # The step-boundary cut is a program of its own, applied to the tangent
        # (cotangent) between steps, never part of the differentiated step:
        # the ``jvp`` and ``vjp`` programs are then the same compiled programs
        # with and without a cut. A step differentiated with the cut inside it
        # has part of its output tangent dead, and XLA's GPU compilation of
        # that pruned program is not robust: measured on an A100 at T63L47 it
        # ran 200 to 700 times slower for some sets of kept tracers, and
        # faulted (CUDA_ERROR_ILLEGAL_ADDRESS) with a table-lookup derivative
        # surrogate in the aerosol optics.
        if name == "primal":
            def primal_step(forcing, theta, x, c, clock, k):
                return self._cut(*self._step(forcing, theta, x, c, clock, k))
            prog = jax.jit(primal_step)
        elif name == "pin":
            def pin(x, c, xr, cr):
                if self._pin_state is not None:
                    x = self._pin_state(x, xr)
                if self._pin_carry is not None:
                    c = self._pin_carry(c, cr)
                return x, c
            prog = jax.jit(pin)
        elif name == "cut_jvp":
            def cut_jvp(x, c, dx, dc):
                (xn, cn), (dxn, dcn) = jax.jvp(self._cut, (x, c), (dx, dc))
                return xn, cn, dxn, dcn, _monitor((dxn, dcn))
            prog = jax.jit(cut_jvp)
        elif name == "cut_vjp":
            def cut_vjp(x, c, ctx, ctc):
                _, pull = jax.vjp(self._cut, x, c)
                return pull((ctx, ctc))
            prog = jax.jit(cut_vjp)
        elif name == "jvp":
            def jvp_step(forcing, theta, x, c, clock, k, dtheta, dx, dc):
                f = lambda th, xx, cc: self._step(forcing, th, xx, cc, clock, k)  # noqa: E731
                (xn, cn), (dxn, dcn) = jax.jvp(f, (theta, x, c), (dtheta, dx, dc))
                return xn, cn, dxn, dcn, _monitor((dxn, dcn))
            prog = jax.jit(jvp_step)
        elif name == "vjp":
            def vjp_step(forcing, theta, x, c, clock, k, ctx, ctc, acc):
                f = lambda th, xx, cc: self._step(forcing, th, xx, cc, clock, k)  # noqa: E731
                _, pull = jax.vjp(f, theta, x, c)
                gth, gx, gc = pull((ctx, ctc))
                return gx, gc, _add_ct(acc, gth), _monitor((gx, gc))
            prog = jax.jit(vjp_step)
        elif name == "add":
            prog = jax.jit(_add_ct)
        elif name == "obj":
            prog = jax.jit(self._objective)
        elif name == "obj_jvp":
            def obj_jvp(x, c, dx, dc):
                return jax.jvp(self._objective, (x, c), (dx, dc))
            prog = jax.jit(obj_jvp)
        else:
            raise KeyError(name)
        self._programs[name] = prog
        return prog

    def _loss_program(self, step_loss: Callable):
        """Jitted ``(x, c, j) -> (loss, grad_x, grad_c)``, cached per function."""
        if step_loss not in self._loss_programs:
            def loss_grad(x, c, j):
                val, pull = jax.vjp(lambda xx, cc: step_loss(xx, cc, j), x, c)
                gx, gc = pull(jnp.ones_like(val))
                return val, gx, gc
            self._loss_programs[step_loss] = jax.jit(loss_grad)
        return self._loss_programs[step_loss]

    # -- helpers ----------------------------------------------------------

    def _theta(self, theta):
        if self._controls is None:
            if theta is not None:
                raise ValueError("theta was given but the Rollout has no controls.")
            return ()
        if theta is None:
            raise ValueError("The Rollout has controls; pass theta.")
        return jax.tree_util.tree_map(jnp.asarray, theta)

    def _clock(self, start_time, start_step: int, j: int):
        """``(clock, step counter)`` for the j-th (0-based) step of a call."""
        clock = start_time + jdt.Timedelta(seconds=jnp.int32(j * self._dt))
        return clock, jnp.int32(start_step + j)

    def _start(self, start_time):
        return self.model.start_time if start_time is None else start_time

    def _need_objective(self):
        if self._objective is None:
            raise ValueError("The Rollout has no objective.")

    # -- public API -------------------------------------------------------

    def primal(self, state, carry, theta=None, *, n_steps: int,
               record_steps=None, start_time=None, start_step: int = 0
               ) -> PrimalResult:
        """Run ``n_steps`` steps and evaluate the objective at ``record_steps``.

        Parameters
        ----------
        state, carry
            Initial dycore state and physics carry (e.g. from
            ``Model.bootstrap_state``).
        theta
            Control parameters (required if the Rollout has controls).
        n_steps : int
            Number of steps.
        record_steps : sequence of int, optional
            Steps (counted from 1) at which to evaluate the objective; default
            only the last. Ignored when the Rollout has no objective.
        start_time : jax_datetime.Datetime, optional
            Time at the start of the first step (default ``model.start_time``).
        start_step : int
            Model step counter at the start.

        Returns
        -------
        PrimalResult

        """
        theta = self._theta(theta)
        rec = _check_steps([n_steps] if record_steps is None else record_steps,
                           n_steps, "record_steps")
        start = self._start(start_time)
        step = self._program("primal")
        vals: dict[str, list] = {}
        x, c = state, carry
        for j in range(n_steps):
            clock, k = self._clock(start, start_step, j)
            x, c = step(self.forcing, theta, x, c, clock, k)
            if self._objective is not None and (j + 1) in rec:
                for name, v in self._program("obj")(x, c).items():
                    vals.setdefault(name, []).append(float(v))
        return PrimalResult(rec, {n: np.asarray(v) for n, v in vals.items()}, x, c)

    def primal_pinned(self, state, carry, thetas, reference_theta=None, *,
                      n_steps: int, record_steps=None, start_time=None,
                      start_step: int = 0) -> tuple[PrimalResult, ...]:
        """Run with the cut leaves pinned to an unperturbed reference run.

        The forward map whose derivative the between-step cut of
        :func:`fixed_meteorology` is: one reference run at
        ``reference_theta`` and one run per entry of ``thetas``, all from the
        same initial ``state`` and ``carry`` and stepped together. After every
        step each perturbed run's pinned leaves (:func:`pin_meteorology`: all
        but the kept tracers and the carry entries the cut leaves alone) are
        overwritten with the reference's post-step values, so the runs differ
        only through the kept tracers and the carry entries the cut leaves
        alone (those ``detach_carry`` does not name, which stay each run's own
        exactly as the cut leaves them differentiable). The reference is
        stepped once per step, however many ``thetas`` there are.

        The objective is evaluated after the step and its pin, as
        :meth:`tangent` evaluates it after the step and its cut: the same
        point of the step sequence, on the same (pinned) state. A central
        difference of these objectives is the finite-amplitude counterpart of
        the tangent. The reference's own objective needs no pin.

        Parameters
        ----------
        state, carry, n_steps, record_steps, start_time, start_step
            As :meth:`primal`.
        thetas : sequence
            Control values of the perturbed runs.
        reference_theta
            Control value of the reference run (``None`` for a Rollout
            without controls).

        Returns
        -------
        tuple of PrimalResult
            The reference run first, then one result per entry of ``thetas``.

        Raises
        ------
        ValueError
            If the Rollout was built without ``pin_state`` and ``pin_carry``.

        """
        if self._pin_state is None or self._pin_carry is None:
            raise ValueError(
                "primal_pinned needs pin_state and pin_carry "
                "(jcm.sensitivity.pin_meteorology).")
        ref_theta = self._theta(reference_theta)
        thetas = [self._theta(t) for t in thetas]
        rec = _check_steps([n_steps] if record_steps is None else record_steps,
                           n_steps, "record_steps")
        start = self._start(start_time)
        step, pin = self._program("primal"), self._program("pin")
        runs = [(state, carry)] * (1 + len(thetas))
        vals: list[dict[str, list]] = [{} for _ in runs]

        def record(i, x, c):
            for name, v in self._program("obj")(x, c).items():
                vals[i].setdefault(name, []).append(float(v))

        for j in range(n_steps):
            clock, k = self._clock(start, start_step, j)
            xr, cr = step(self.forcing, ref_theta, *runs[0], clock, k)
            new = [(xr, cr)]
            for th, (x, c) in zip(thetas, runs[1:]):
                x, c = step(self.forcing, th, x, c, clock, k)
                new.append(pin(x, c, xr, cr))
            runs = new
            if self._objective is not None and (j + 1) in rec:
                for i, (x, c) in enumerate(runs):
                    record(i, x, c)
        return tuple(
            PrimalResult(rec, {n: np.asarray(v) for n, v in vals[i].items()},
                         *runs[i]) for i in range(len(runs)))

    def tangent(self, state, carry, theta=None, *, dtheta=None, dstate=None,
                dcarry=None, n_steps: int, record_steps=None,
                stop_on_nonfinite: bool = True, start_time=None,
                start_step: int = 0) -> TangentResult:
        """Forward-mode derivative carried step by step.

        A python loop over one jitted ``jax.jvp`` of the step.

        Parameters
        ----------
        state, carry, theta, n_steps, record_steps, start_time, start_step
            As :meth:`primal`.
        dtheta, dstate, dcarry
            Input tangents with the structure of ``theta``, ``state`` and
            ``carry``; ``None`` is zero. Integer leaves are ignored.
        stop_on_nonfinite : bool
            Stop after the first step whose tangent has a non-finite entry (the
            objective is evaluated at that step too).

        Returns
        -------
        TangentResult

        """
        theta = self._theta(theta)
        rec = set(_check_steps([n_steps] if record_steps is None else record_steps,
                               n_steps, "record_steps").tolist())
        start = self._start(start_time)
        dth = _tangent_like(theta, dtheta)
        dx, dc = _tangent_like(state, dstate), _tangent_like(carry, dcarry)
        names = _leaf_names(state, "state") + _leaf_names(carry, "carry")
        step = self._program("jvp")
        cut = self._program("cut_jvp") if self._has_cut else None
        x, c = state, carry
        mon, ran, rec_done = [], [], []
        vals: dict[str, list] = {}
        dvals: dict[str, list] = {}
        for j in range(n_steps):
            clock, k = self._clock(start, start_step, j)
            x, c, dx, dc, st = step(self.forcing, theta, x, c, clock, k,
                                    dth, dx, dc)
            if cut is not None:
                x, c, dx, dc, st = cut(x, c, dx, dc)
            st = np.asarray(st)
            mon.append(st)
            ran.append(j + 1)
            bad = bool(st[:, 2].sum() > 0) and stop_on_nonfinite
            if self._objective is not None and ((j + 1) in rec or bad):
                v, dv = self._program("obj_jvp")(x, c, dx, dc)
                rec_done.append(j + 1)
                for n in v:
                    vals.setdefault(n, []).append(float(v[n]))
                    dvals.setdefault(n, []).append(float(dv[n]))
            if bad:
                break
        return TangentResult(
            steps=np.asarray(rec_done, dtype=int),
            objective={n: np.asarray(v) for n, v in vals.items()},
            d_objective={n: np.asarray(v) for n, v in dvals.items()},
            state=x, carry=c, dstate=dx, dcarry=dc,
            monitor=np.stack(mon), leaf_names=names, steps_run=np.asarray(ran))

    def adjoint(self, state, carry, theta=None, *, n_steps: int,
                step_loss: Callable, loss_steps, segment_steps: int | None = None,
                start_time=None, start_step: int = 0) -> AdjointResult:
        """Reverse-mode gradient of a summed per-step loss, by stored trajectory.

        Two-level checkpointing: the forward sweep stores a host (numpy)
        snapshot of (state, carry) every ``segment_steps`` steps; the backward
        sweep recomputes one segment at a time, keeps that segment's states on
        the device and pulls the cotangent back one step at a time with ONE
        jitted ``jax.vjp`` of the step. ``theta`` enters every step, so its
        gradient is accumulated over all steps. The cotangent of the carry is
        propagated like that of the state.

        Device memory is one step's reverse tape plus one segment of states.
        With RRTMGP radiation at T63L47 that tape is about 240 GiB unless the
        environment sets ``JCM_RRTMGP_COL_CHUNKS`` (8 gives a 42 GiB peak on
        ``t63-echam-jam``); see ``_maybe_chunked_vmap`` in
        ``jcm/physics/radiation/rrtmgp.py``.

        Parameters
        ----------
        state, carry, theta, n_steps, start_time, start_step
            As :meth:`primal`.
        step_loss : callable
            ``step_loss(state, carry, k) -> scalar``, the loss at the state and
            carry AFTER step ``k`` (``k`` counts from 1 and is a traced int32).
            Reuse the same function object across calls to reuse its compiled
            program.
        loss_steps : sequence of int
            Steps at which ``step_loss`` contributes; the loss is the sum.
        segment_steps : int, optional
            Steps between host snapshots (default ``round(sqrt(n_steps))``).

        Returns
        -------
        AdjointResult

        """
        theta = self._theta(theta)
        lsteps = set(_check_steps(loss_steps, n_steps, "loss_steps").tolist())
        seg = max(1, int(round(np.sqrt(n_steps)))) if segment_steps is None \
            else int(segment_steps)
        if seg < 1:
            raise ValueError("segment_steps must be >= 1.")
        start = self._start(start_time)
        step = self._program("primal")
        vjp = self._program("vjp")
        cut = self._program("cut_vjp") if self._has_cut else None
        add = self._program("add")
        loss_grad = self._loss_program(step_loss)

        def snapshot(tree):
            # Weakly typed leaves (python-scalar-like arrays) stay the original
            # device objects: a host round trip makes them strongly typed, which
            # is a different jit signature and would compile the primal program
            # a second time for the recompute. Everything else goes to the host.
            return jax.tree_util.tree_map(
                lambda v: v if getattr(v, "weak_type", False)
                else jax.device_get(v), tree)

        def restore(snap):
            return jax.tree_util.tree_map(
                lambda v: v if getattr(v, "weak_type", False) else jnp.asarray(v),
                snap)

        def forward(x, c, j):
            clock, k = self._clock(start, start_step, j)
            return step(self.forcing, theta, x, c, clock, k)

        # Forward sweep: host snapshots at steps 0, seg, 2 seg, ...
        snaps = {}
        x, c = state, carry
        for j in range(n_steps):
            if j % seg == 0:
                snaps[j] = snapshot((x, c))
            x, c = forward(x, c, j)
        ctx, ctc = _zero_tangent(x), _zero_tangent(c)
        acc = _zero_tangent(theta)
        loss = jnp.zeros(())
        mon = [None] * n_steps
        names = _leaf_names(state, "state") + _leaf_names(carry, "carry")

        # Backward sweep, one segment at a time (last first).
        for a in sorted(snaps, reverse=True):
            b = min(a + seg, n_steps)
            states = [restore(snaps[a])]
            for j in range(a, b):
                states.append(forward(*states[-1], j))
            for k in range(b, a, -1):
                if k in lsteps:
                    val, gx, gc = loss_grad(*states[k - a], jnp.int32(k))
                    loss = loss + val
                    ctx, ctc = add(ctx, gx), add(ctc, gc)
                if cut is not None:
                    # The cotangent of step k's output, loss term included,
                    # goes back through the cut before it enters the step.
                    ctx, ctc = cut(*states[k - a], ctx, ctc)
                states[k - a] = None
                xk, ck = states[k - 1 - a]
                clock, kk = self._clock(start, start_step, k - 1)
                ctx, ctc, acc, st = vjp(self.forcing, theta, xk, ck, clock, kk,
                                        ctx, ctc, acc)
                mon[k - 1] = np.asarray(st)
            del states
        return AdjointResult(
            loss=float(loss), grad_theta=acc, grad_state=ctx, grad_carry=ctc,
            monitor=np.stack(mon), leaf_names=names,
            steps_run=np.arange(1, n_steps + 1))


# ---------------------------------------------------------------------------
# Fixed meteorology
# ---------------------------------------------------------------------------


def _close_coupled_tracers(terms, keep_terms, keep_tracers, tracer_names,
                           quiet=False):
    """Return ``keep_tracers`` closed under the kept terms' coupled groups.

    A group sharing a member with the kept set is added whole, repeatedly
    until nothing is added, so groups that overlap (of one term or of several)
    are kept together; members absent from the state are skipped. The added
    names are logged as a warning unless ``quiet``.
    """
    kept = list(keep_tracers)
    groups = [(term.name, tuple(group)) for term in terms
              if term.name in keep_terms for group in term.coupled_tracers()]
    grew = True
    while grew:
        grew = False
        for name, group in groups:
            if not set(group) & set(kept):
                continue
            added = [n for n in group if n not in kept
                     and (tracer_names is None or n in tracer_names)]
            if added:
                (logger.debug if quiet else logger.warning)(
                    "fixed_meteorology: term %s updates %s jointly with the "
                    "kept tracers; keeping them differentiable as well "
                    "(close_coupled_tracers=False keeps the list as given).",
                    name, added)
                kept.extend(added)
                grew = True
    return tuple(kept)


def _select_kept(model, keep_terms, keep_tracers, close_coupled_tracers,
                 quiet=False):
    """Validate and resolve the kept terms and tracers of a fixed meteorology.

    Shared by :func:`fixed_meteorology` and :func:`pin_meteorology`, so the
    cut and the pin keep the same tracers.

    Returns
    -------
    (term names, kept terms, kept tracers, tracers named by the caller)

    """
    names = [t.name for t in model.physics.terms]
    if isinstance(keep_terms, str):
        if keep_terms != "all":
            raise ValueError(f"keep_terms is a list of term names or 'all', got {keep_terms!r}.")
        keep_terms = names
    keep_terms, keep_tracers = tuple(keep_terms), tuple(keep_tracers)
    missing = [n for n in keep_terms if n not in names]
    if missing:
        raise ValueError(f"Unknown terms {missing}; the composition has {names}.")
    tracer_names = set(getattr(model.dycore_state, "tracers", {}) or {}) \
        if model.dycore_state is not None else None
    if tracer_names is not None:
        bad = [n for n in keep_tracers if n not in tracer_names]
        if bad:
            raise ValueError(f"Unknown tracers {bad}; the state has "
                             f"{sorted(tracer_names)}.")
    given = keep_tracers
    if close_coupled_tracers:
        keep_tracers = _close_coupled_tracers(
            model.physics.terms, keep_terms, keep_tracers, tracer_names,
            quiet=quiet)
    return names, keep_terms, keep_tracers, given


def _blenders(keep_tracers, given):
    """``(blend_state, blend_carry)``: the single definition of the cut leaves.

    ``blend_state(own, other)`` takes every float leaf of the dycore state
    from ``other`` except the kept tracers, which stay ``own``'s;
    ``blend_carry(own, other)`` does the same for the carry entries that
    :func:`fixed_meteorology` cuts (the previous-step record, the post-physics
    anchor except its kept tracers) and leaves the other entries ``own``'s.
    ``other = stop_gradient(own)`` is the cut; ``other`` = a reference run's
    value is the pin (:func:`pin_meteorology`). Integer leaves stay ``own``'s.
    """
    def take(own, other):
        return jax.tree_util.tree_map(
            lambda a, b: b if _is_float(a) else a, own, other)

    def blend_state(own, other):
        out = take(own, other)
        tracers = dict(out.tracers)
        for n in keep_tracers:
            # A name the caller gave must exist; one the closure added
            # without a state to check it against is kept where present.
            if n in given or n in own.tracers:
                tracers[n] = own.tracers[n]
        return out.replace(tracers=tracers)

    def blend_carry(own, other):
        if not isinstance(own, dict):
            return own
        out = dict(own)
        if "_prev_step" in out:
            out["_prev_step"] = take(own["_prev_step"], other["_prev_step"])
        anchor = own.get(POST_PHYSICS_STATE_KEY)
        if anchor is not None:
            ref = other[POST_PHYSICS_STATE_KEY]
            # The anchor's tracers are keyed by the same names as the dycore
            # state's, so the kept ones are found by name.
            tracers = {n: (v if n in keep_tracers else take(v, ref["tracers"][n]))
                       for n, v in anchor["tracers"].items()}
            out[POST_PHYSICS_STATE_KEY] = {
                **take({k: v for k, v in anchor.items() if k != "tracers"},
                       {k: v for k, v in ref.items() if k != "tracers"}),
                "tracers": tracers}
        return out

    return blend_state, blend_carry


def fixed_meteorology(model, *, keep_terms, keep_tracers,
                       close_coupled_tracers=True):
    """Physics, ``detach_state`` and ``detach_carry`` that fix the meteorology.

    The forward run is unchanged; derivatives flow only through the terms in
    ``keep_terms`` and the dycore's transport of ``keep_tracers``. Every other
    term is detached as a whole
    (:meth:`jcm.physics.composable_physics.ComposablePhysics.with_detached_terms`),
    the returned ``detach_state`` stop-gradients every float leaf of the dycore
    state except the kept tracers, and the returned ``detach_carry``
    stop-gradients the same quantities in the physics carry: the post-physics
    anchor (temperature, humidity and every tracer but the kept ones) and the
    previous-step record. Those slots are written from the step-start state plus
    the physics tendencies, so a kept term (radiative heating, latent heating)
    puts a meteorological derivative into them; a cloud scheme that differences
    the state against the anchor would otherwise see one side of the difference
    cut and the other not.

    A kept term can declare groups of tracers it updates jointly
    (:meth:`jcm.physics.physics_term.PhysicsTerm.coupled_tracers`; a modal
    aerosol core declares its whole population). With
    ``close_coupled_tracers`` (the default) a group one of whose members is
    kept is kept whole, and the added names are logged: holding the
    derivative of part of a group while the term moves all of it is not the
    derivative of any forward model, and for the M7 mode transfer it is an
    amplifying tangent map (``jcm.physics.aerosol.jam.microphysics.base``).
    ``close_coupled_tracers=False`` keeps exactly ``keep_tracers``.

    Parameters
    ----------
    model : jcm.model.Model
        Model whose physics is a ``ComposablePhysics``.
    keep_terms : sequence of str or ``"all"``
        Names of the terms that stay differentiable; ``"all"`` keeps every
        term, so that only the step-boundary cuts of ``detach_state`` and
        ``detach_carry`` fix the meteorology.
    keep_tracers : sequence of str
        Names of the dycore tracers whose transport stays differentiable.
    close_coupled_tracers : bool
        Keep every tracer of a kept term's coupled group when one member is
        kept (default ``True``).

    Returns
    -------
    (physics, detach_state, detach_carry)
        Pass as ``Rollout(model, forcing, physics=physics,
        detach_state=detach_state, detach_carry=detach_carry, ...)``.

    Raises
    ------
    ValueError
        If a kept term or tracer does not exist.

    """
    names, keep_terms, keep_tracers, given = _select_kept(
        model, keep_terms, keep_tracers, close_coupled_tracers)
    physics = model.physics.with_detached_terms(
        *[n for n in names if n not in keep_terms])
    blend_state, blend_carry = _blenders(keep_tracers, given)

    def stop(tree):
        return jax.tree_util.tree_map(
            lambda v: jax.lax.stop_gradient(v) if _is_float(v) else v, tree)

    def detach_state(state):
        return blend_state(state, stop(state))

    def detach_carry(carry):
        return blend_carry(carry, stop(carry) if isinstance(carry, dict)
                           else carry)

    # What the cut selects, for ``Rollout`` to compare with a pin's. The
    # physics may arrive with terms already detached, which keep_terms does
    # not restore, so the first entry is read from the result.
    tag = (not physics.detach_terms, tuple(keep_tracers))
    detach_state._cut_leaves = detach_carry._cut_leaves = tag
    return physics, detach_state, detach_carry


def pin_meteorology(model, *, keep_tracers, close_coupled_tracers=True):
    """Pin functions: the forward map whose derivative ``fixed_meteorology`` is.

    The between-step cut of :func:`fixed_meteorology` (``keep_terms="all"``)
    stops the derivative of every float leaf of the state and of the carry
    entries it names, except the kept tracers. That tangent is the derivative
    of the following map: after every step, the cut leaves of a perturbed run
    are overwritten with those of an unperturbed reference run stepped
    alongside it, and the kept tracers keep the perturbed run's own values. A
    finite difference of that map (:meth:`Rollout.primal_pinned`) is therefore
    the like-for-like reference for the cut tangent, which a free-running
    finite difference is not: that one also contains the response through the
    meteorology.

    The leaves selected are those of :func:`fixed_meteorology`, from the same
    code (including the closure of ``keep_tracers`` under
    ``close_coupled_tracers``), so the pin and the cut cannot drift apart.
    Integer leaves are never replaced.

    The pin reproduces only the step-boundary cut. With terms detached whole
    (``keep_terms`` a list that omits a term) the tangent is also cut inside
    the step, which a step-boundary pin does not reproduce, so pinning is
    defined only for ``keep_terms="all"`` on a physics that has no term
    detached already (``keep_terms`` adds to a composition's
    ``detach_terms``, it does not clear them). The functions carry the leaves they
    select as an attribute, as those of :func:`fixed_meteorology` do, and
    :class:`Rollout` refuses a pin whose tag differs from the cut's or whose
    cut detaches terms, and a pin without both halves of a cut or with only
    one of ``pin_state`` and ``pin_carry``; the Hydra run mode builds both
    from one set of keys. Cut functions without the tag are not verified.

    Parameters
    ----------
    model : jcm.model.Model
        Model whose physics is a ``ComposablePhysics``.
    keep_tracers : sequence of str
        Names of the dycore tracers that keep the perturbed run's values.
    close_coupled_tracers : bool
        As in :func:`fixed_meteorology` (all terms are kept here). The names
        the closure adds are logged by :func:`fixed_meteorology` only.

    Returns
    -------
    (pin_state, pin_carry)
        ``pin_state(state, reference_state)`` returns ``state``'s kept tracers
        on top of ``reference_state``'s everything else;
        ``pin_carry(carry, reference_carry)`` does the same for the carry
        entries ``detach_carry`` cuts (the previous-step record and the
        post-physics anchor except its kept tracers) and leaves every other
        carry entry the run's own. Pass as ``Rollout(..., pin_state=...,
        pin_carry=...)``.

    Raises
    ------
    ValueError
        If a kept tracer does not exist.

    """
    # The closure is logged by ``fixed_meteorology``, which builds the cut the
    # pin is compared with.
    _, _, keep_tracers, given = _select_kept(
        model, "all", keep_tracers, close_coupled_tracers, quiet=True)
    pin_state, pin_carry = _blenders(keep_tracers, given)
    pin_state._cut_leaves = pin_carry._cut_leaves = (True, tuple(keep_tracers))
    return pin_state, pin_carry
