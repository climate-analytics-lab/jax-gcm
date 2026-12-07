"""Tests for the YNNPACK fusion workaround applied on ``import jcm``.

The unit tests drive :func:`disable_faulty_ynn_fusion` with an explicit
environment and version. The end-to-end tests run the upstream reproducer
(jax-ml/jax#41414) in a fresh subprocess, because the flag only takes effect
before a process creates its first jax backend, and the pytest process has
long since created one.
"""

import json
import os
import subprocess
import sys
import textwrap

import pytest

from jcm._xla_cpu_ynn import (
    DISABLE,
    FLAG,
    _installed_jaxlib,
    disable_faulty_ynn_fusion,
    is_affected,
)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("version, affected", [
    ("0.8.1", False),
    ("0.9.1", False),
    ("0.10.0", True),
    ("0.10.2", True),
    ("0.11.1", True),
    ("0.12.0.1", True),
    ("0.12.1", False),
    ("0.12.1.1", False),
    ("0.12.1.dev20261113", False),
    ("0.13.0", False),
    ("not-a-version", False),
])
def test_affected_range(version, affected):
    """The fusion is off exactly for jaxlib 0.10 up to, not including, 0.12.1."""
    assert is_affected(version) is affected


def test_adds_flag_and_keeps_existing_flags():
    """The flag is appended to whatever ``XLA_FLAGS`` held, once."""
    env = {"XLA_FLAGS": "--xla_force_host_platform_device_count=2"}
    assert disable_faulty_ynn_fusion(env, "0.10.2", backends_initialised=False)
    assert env["XLA_FLAGS"] == f"--xla_force_host_platform_device_count=2 {DISABLE}"
    assert not disable_faulty_ynn_fusion(env, "0.10.2", backends_initialised=False)
    assert env["XLA_FLAGS"].count(FLAG) == 1

    empty = {}
    assert disable_faulty_ynn_fusion(empty, "0.12.0.1", backends_initialised=False)
    assert empty["XLA_FLAGS"] == DISABLE


def test_caller_setting_wins():
    """A caller's own value for the flag, whatever it is, is left alone."""
    env = {"XLA_FLAGS": f"{FLAG}=dot,reduce"}
    assert not disable_faulty_ynn_fusion(env, "0.10.2", backends_initialised=False)
    assert env["XLA_FLAGS"] == f"{FLAG}=dot,reduce"


@pytest.mark.parametrize("version", ["0.9.1", "0.12.1", None])
def test_unaffected_or_unknown_jaxlib_is_left_alone(version, monkeypatch):
    """Below 0.10 the flag would abort XLA; from 0.12.1 it is not needed."""
    if version is None:
        monkeypatch.setattr("jcm._xla_cpu_ynn._installed_jaxlib", lambda: None)
    env = {"XLA_FLAGS": "--foo"}
    assert not disable_faulty_ynn_fusion(env, version, backends_initialised=False)
    assert env == {"XLA_FLAGS": "--foo"}


def test_warns_when_backend_already_exists():
    """Too late for this process: still set (for subprocesses), and say so."""
    env = {}
    with pytest.warns(RuntimeWarning, match="already exists"):
        assert disable_faulty_ynn_fusion(env, "0.10.2", backends_initialised=True)
    assert env["XLA_FLAGS"] == DISABLE


# Upstream reproducer: a jitted matmul against an all-ones operand followed by
# a sum (4096 output elements), and the gradient of a quadratic form whose
# backward pass multiplies by a broadcast scalar. On an affected jaxlib with
# the fusion on, they give 4096 and ~5334.
_REPRODUCER = textwrap.dedent(
    """
    import json, os, sys
    if sys.argv[1] == "jcm":
        import jcm  # noqa: F401
    import jax
    import jax.numpy as jnp
    import numpy as np
    x = jnp.ones((64, 8), jnp.float32)
    total = jax.jit(lambda x: (x @ jnp.ones((8, 64), jnp.float32)).sum())(x)
    X = jnp.linspace(-1.0, 1.0, 16000, dtype=jnp.float32).reshape(1000, 16)
    grad = jax.jit(jax.grad(lambda s, X: jnp.sum(X.T @ (s * X))))(1.0, X)
    Xn = np.asarray(X, np.float64)
    print(json.dumps({
        "total": float(total), "grad": float(grad),
        "grad_want": float(np.sum(Xn.T @ Xn)),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
    }))
    """
)


def _run_reproducer(mode):
    """Run the reproducer in a fresh CPU process without the flag inherited."""
    flags = " ".join(token for token in os.environ.get("XLA_FLAGS", "").split()
                     if token.split("=", 1)[0] != FLAG)
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "XLA_FLAGS": flags}
    proc = subprocess.run([sys.executable, "-c", _REPRODUCER, mode],
                          cwd=_REPO_ROOT, env=env, capture_output=True,
                          text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_import_jcm_gives_correct_cpu_matmul_reduction():
    """After ``import jcm`` the reproducer is right on every allowed jaxlib."""
    result = _run_reproducer("jcm")
    assert result["total"] == 32768.0
    assert result["grad"] == pytest.approx(result["grad_want"], rel=1e-4)
    installed = _installed_jaxlib()
    assert (FLAG in result["xla_flags"]) is bool(installed and is_affected(installed))


def test_reproducer_detects_the_fault_without_the_flag():
    """Negative control: on an affected jaxlib the reproducer does catch it.

    Without this the test above could pass for want of a reproducer that
    triggers. Skipped where the installed jaxlib is not affected; also skipped
    (with the observed values) if a platform's CPU path never takes the faulty
    fusion, so the gap is visible rather than silent.
    """
    installed = _installed_jaxlib()
    if not (installed and is_affected(installed)):
        pytest.skip(f"jaxlib {installed} does not ship the faulty fusion")
    result = _run_reproducer("jax")
    if result["total"] == 32768.0:
        pytest.skip(f"jaxlib {installed}: the reproducer does not trigger on "
                    f"this platform ({result})")
    assert result["total"] == 4096.0
    assert result["grad"] != pytest.approx(result["grad_want"], rel=1e-2)
