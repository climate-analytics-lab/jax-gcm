"""Run loops supplied by other packages.

``Model`` integrates with one jitted ``lax.scan``
(:meth:`jcm.model.Model._run_from_state`) on every platform. A package tuned
for one machine can supply its own run loop instead, by registering a
:class:`RunBackend` under the ``jcm.run_backends`` entry-point group::

    [project.entry-points."jcm.run_backends"]
    metal = "jcm_metal.backend:BACKEND"

Installing the package is then all a user does: ``Model(run_backend="auto")``,
the default, asks each installed backend whether it supports the run and uses
the first that does. ``"jax"`` always takes the built-in loop, and a backend's
name requires that backend.

The built-in loop stays the definition of the model. A backend must return what
it returns, to the accuracy the backend documents, and everything outside the
loop (argument checks, output conversion, checkpoints, provenance) is jcm's on
every backend. A backend usually needs jcm internals that carry no
compatibility promise, so it should test itself against the jcm versions it
supports. See ``docs/source/design/run_backends.md``.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
from importlib import metadata
from typing import Any, Protocol, runtime_checkable

import jax.numpy as jnp
from flax import nnx

from jcm.utils import has_tracer

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "jcm.run_backends"

#: ``run_backend`` value: the first installed backend that supports the run.
AUTO = "auto"
#: ``run_backend`` value, and recorded name, of the built-in loop.
JAX = "jax"


@dataclasses.dataclass(frozen=True)
class RunRequest:
    """One integration window, as the built-in loop receives it.

    The fields are :meth:`jcm.model.Model._run_from_state`'s arguments, already
    validated and defaulted. They travel as one object so that a new argument
    does not change the signature every backend implements; a backend that
    cannot honour a field it does not know should compare the field names
    against the set it was written for and decline.
    """

    initial_state: Any
    initial_physics_state: Any
    initial_time: Any
    initial_step: Any
    forcing: Any
    save_interval: Any
    total_time: Any
    output_averages: bool
    observer_xs: tuple
    snapshot_stride: int
    snapshot_fields: tuple
    output_selection: Any

    def run_args(self) -> tuple:
        """Return the fields in ``Model._run_from_state``'s argument order."""
        return tuple(getattr(self, f.name) for f in dataclasses.fields(self))


@runtime_checkable
class RunBackend(Protocol):
    """A run loop for one kind of machine.

    Two methods are optional.

    ``run_facts(model)`` returns what an output file should say about the run
    just made besides the backend's name, as a dict of provenance facts.

    ``prepare_chunk_io(model, predictions, run_state, *, checkpoint)`` is for
    chunked runs. :func:`jcm.runners.run_chunked` calls it on the main
    thread when a chunk has finished, before its output is converted and
    written on the I/O thread while the next chunk integrates. It returns
    ``(predictions, run_state, boundary_state)``: a backend whose device must
    not be used from two threads returns host copies, so that nothing is left
    for the I/O thread to ask the device for. ``boundary_state`` is the
    chunk-end state the health check reads: an object with ``u_wind``,
    ``v_wind``, ``temperature`` and ``specific_humidity`` in the units and
    layout of :class:`jcm.physics_interface.PhysicsState`. With ``None`` jcm
    derives it from ``run_state.dynamics``, so ``run_state`` may be left
    unconverted only when ``checkpoint`` is false *and* a boundary state is
    returned.
    """

    name: str

    def unsupported_reason(self, model, request: RunRequest) -> str | None:
        """Return why this backend cannot run ``request``, or ``None`` if it can.

        Called on every run, so it should be cheap. The inputs are concrete:
        a run inside a JAX transformation is never offered to a backend.
        """
        ...

    def run(self, model, request: RunRequest) -> tuple:
        """Integrate, returning what ``Model._run_from_state`` returns."""
        ...


@functools.lru_cache(maxsize=1)
def installed_backends() -> dict[str, RunBackend]:
    """Return the installed backends by name, read once per process.

    A backend that fails to import is reported and left out, so a broken
    optional package cannot stop a run that does not need it.
    """
    found: dict[str, RunBackend] = {}
    for entry in sorted(metadata.entry_points(group=ENTRY_POINT_GROUP),
                        key=lambda e: e.name):
        if entry.name in (AUTO, JAX):
            logger.warning("run backend %r (%s) uses a reserved name; ignored",
                           entry.name, entry.value)
            continue
        try:
            found[entry.name] = entry.load()
        except Exception:  # noqa: BLE001 — see the docstring
            logger.warning("run backend %r (%s) failed to load; ignored",
                           entry.name, entry.value, exc_info=True)
    return found


def check_choice(choice: str) -> str:
    """Return ``choice`` if it can be honoured, else raise ``ValueError``."""
    if choice in (AUTO, JAX) or choice in installed_backends():
        return choice
    names = [AUTO, JAX, *installed_backends()]
    raise ValueError(
        f"Unknown run backend {choice!r}; available here: {names}. Other "
        f"backends come from packages that register a {ENTRY_POINT_GROUP!r} "
        "entry point.")


def select_backend(model, request: RunRequest,
                   choice: str = AUTO) -> RunBackend | None:
    """Return the backend to integrate ``request`` with, ``None`` for the JAX loop.

    Raises:
        ValueError: ``choice`` names a backend that is not installed.
        RuntimeError: ``choice`` names a backend that cannot run ``request``,
            or the run is inside a JAX transformation. Asking for a backend by
            name is asking for its speed, so falling back quietly would hide
            the one thing the caller cares about.

    """
    check_choice(choice)
    if choice == JAX:
        return None
    named = choice != AUTO
    candidates = ({choice: installed_backends()[choice]} if named
                  else installed_backends())
    if not candidates:
        return None
    # A derivative with respect to a physics parameter or the terrain leaves
    # the request concrete: what is traced then is on the model. Under ``jit``
    # with everything closed over nothing is traced yet, but new arrays are.
    physics = model.physics
    traced = has_tracer(
        jnp.zeros(()), request, model.terrain,
        nnx.state(physics) if isinstance(physics, nnx.Module) else physics)
    for name, backend in candidates.items():
        reason = ("the run is inside a JAX transformation" if traced
                  else backend.unsupported_reason(model, request))
        if reason is None:
            return backend
        if named:
            raise RuntimeError(
                f"run backend {name!r} cannot run this model: {reason}. Use "
                f"run_backend={AUTO!r} or {JAX!r} to run it with JAX.")
        logger.info("run backend %r not used: %s", name, reason)
    return None
