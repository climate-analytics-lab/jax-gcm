"""Keep XLA:CPU's YNNPACK fusion off on the jaxlib releases where it is wrong.

From jaxlib 0.10 the XLA:CPU compiler can hand a ``dot`` and the reduction
that consumes it to YNNPACK as one fused kernel. Before jaxlib 0.12.1 that
kernel mishandles a broadcast (stride-0) operand, and once the output reaches
4096 elements it returns wrong values without any error, in float32, float64
and bfloat16 alike (jax-ml/jax#41414 and jax-ml/jax#42549; root cause
google/XNNPACK#11596, fixed by google/XNNPACK#11687, first released in jaxlib
0.12.1). Under ``jit``, the upstream reproducer
``(ones((64, 8)) @ ones((8, 64))).sum()`` gives 4096 rather than 32768 on
jaxlib 0.10.2, 0.11.1 and 0.12.0.1, and the gradient of ``sum(X.T @ (s * X))``
with respect to ``s`` is 16 times too small; 0.8.1, 0.9.1 and 0.12.1 are
correct (checked on macOS arm64 for #1226). Only programs compiled for the CPU
backend take this path; GPU programs never do.

``requirements.txt`` cannot make the fixed release the floor: CI and every
Python 3.11 install resolve no jax newer than 0.10.2, the climate-validation
baseline. Importing :mod:`jcm` instead appends
``--xla_cpu_experimental_ynn_fusion_type=`` to ``XLA_FLAGS`` when the
installed jaxlib is in ``[0.10, 0.12.1)``. The empty value is an empty list of
fusion types, so YNNPACK fuses nothing and every ``dot`` takes XLA's ordinary
CPU path. With the flag the reproducer is correct on 0.10.2 and 0.12.0.1.

This runs at import, unlike the opt-in process-global steps in
:func:`jcm.configurations.from_config`, for two reasons. XLA reads
``XLA_FLAGS`` once, when the first backend is created, so the flag has to be
in the environment before any jax array exists; a caller typically builds
coordinates, terrain and arrays of its own before constructing a model, so no
later jcm entry point is early enough. And the defect returns plausible wrong
numbers rather than an error, so an opt-in that a caller would have to know to
ask for protects nobody.

The step never overrides the caller:

* If ``XLA_FLAGS`` already names ``--xla_cpu_experimental_ynn_fusion_type``,
  with any value, it is left as it is. That is also the way to opt out: set the
  flag to the fusion types wanted.
* Below jaxlib 0.10 the flag does not exist, and XLA aborts at start-up on an
  unknown flag, so nothing is added there. From 0.12.1 the fusion is correct
  and stays on.
* If a backend already exists when :mod:`jcm` is imported (the caller ran jax
  computations first), the flag cannot take effect in this process any more.
  It is still set, so subprocesses inherit it, and a :class:`RuntimeWarning`
  says how to apply it.

Importing :mod:`jcm` still initialises no backend (#859): this module reads
the jaxlib version from package metadata and only asks jax's backend registry
whether a backend exists.
"""

from __future__ import annotations

import os
import re
import sys
import warnings
from importlib import metadata

FLAG = "--xla_cpu_experimental_ynn_fusion_type"
DISABLE = f"{FLAG}="
# jaxlib releases that ship the YNNPACK fusion with the broadcast-operand bug:
# the flag first exists in 0.10.0 (checked in each tag's pinned XLA) and the
# fix first ships in 0.12.1.
AFFECTED = ((0, 10), (0, 12, 1))


def _release(version: str) -> tuple[int, ...]:
    """Return the leading numeric release of ``version`` (``"0.12.0.1"`` -> (0, 12, 0, 1))."""
    match = re.match(r"\d+(?:\.\d+)*", version)
    return tuple(int(part) for part in match.group(0).split(".")) if match else ()


def is_affected(jaxlib_version: str) -> bool:
    """Return whether ``jaxlib_version`` ships the faulty YNNPACK fusion."""
    lower, upper = AFFECTED
    return lower <= _release(jaxlib_version) < upper


def _installed_jaxlib() -> str | None:
    try:
        return metadata.version("jaxlib")
    except metadata.PackageNotFoundError:
        return None


def _backends_initialised() -> bool:
    """Ask jax whether a backend exists, without creating one.

    Private jax API, read the same way ``jcm/import_side_effects_test.py``
    reads it. A jax that has not been imported yet has no backend.
    """
    if "jax" not in sys.modules:
        return False
    try:
        from jax._src import xla_bridge
    except ImportError:  # pragma: no cover - jax internals moved
        return False
    check = getattr(xla_bridge, "backends_are_initialized", None)
    if check is not None:
        return bool(check())
    return bool(getattr(xla_bridge, "_backends", None))


def disable_faulty_ynn_fusion(environ=None, jaxlib_version=None,
                              backends_initialised=None) -> bool:
    """Add ``--xla_cpu_experimental_ynn_fusion_type=`` to ``XLA_FLAGS`` where needed.

    See the module docstring for when and why. Idempotent.

    Args:
        environ: mapping to edit; ``os.environ`` by default.
        jaxlib_version: version to judge; the installed jaxlib by default.
        backends_initialised: whether a jax backend already exists; asked of
            jax by default.

    Returns:
        Whether the flag was added.

    """
    environ = os.environ if environ is None else environ
    if jaxlib_version is None:
        jaxlib_version = _installed_jaxlib()
    if jaxlib_version is None or not is_affected(jaxlib_version):
        return False
    flags = environ.get("XLA_FLAGS", "")
    if any(token.split("=", 1)[0] == FLAG for token in flags.split()):
        return False
    environ["XLA_FLAGS"] = f"{flags} {DISABLE}".strip()
    if backends_initialised is None:
        backends_initialised = _backends_initialised()
    if backends_initialised:
        warnings.warn(
            f"jaxlib {jaxlib_version} can return wrong CPU results from a fused "
            f"YNNPACK dot (jax-ml/jax#41414, fixed in jaxlib 0.12.1). jcm set "
            f"XLA_FLAGS={DISABLE} to turn that fusion off, but a jax backend "
            f"already exists in this process, so the flag only reaches "
            f"subprocesses. Import jcm before running any jax computation, or "
            f"export XLA_FLAGS={DISABLE} before starting Python.",
            RuntimeWarning, stacklevel=2)
    return True
