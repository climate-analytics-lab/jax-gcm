"""Give ``x / y`` the derivative rule of jax 0.12.1 on the jax releases before it.

Before jax 0.12.1 the tangent of ``x / y`` with respect to ``y`` is built as
``(-dy * x) * y**-2``. The value ``x / y`` never forms ``y**2``, but that
tangent does, and in float32 ``y**2`` leaves the representable range for every
``|y|`` below ``2**-63 ~ 1.08e-19`` (the square flushes to zero, so ``y**-2``
is ``inf``) and above ``~1.8e19`` (the square is ``inf``, so ``y**-2`` is 0
and ``dy * x`` is left to overflow on its own). A quotient whose true
derivative is an ordinary float32 number therefore differentiates to ``inf``,
and a zero cotangent or a zero ``x`` multiplying that ``inf`` is ``nan``.
Both bands are everyday values in a climate model's column physics: a
mixing ratio, number concentration or flux of a near-empty reservoir sits
far below ``1e-19`` in SI units, and a product of CGS constants sits far
above ``1e19``. The one ``nan`` then spreads through every reduction that
follows, in forward and reverse mode alike.

jax 0.12.1 writes the same derivative as ``(dx - q * dy) / y`` with
``q = x / y``, which needs only ``1 / y`` (jax-ml/jax ``_div_jvp``).
``requirements.txt`` cannot make that release the floor, because every Python
3.11 install resolves no jax newer than 0.10.2 (see
:mod:`jcm._xla_cpu_ynn`, which exists for the same reason). Importing
:mod:`jcm` instead registers that rule for the ``div`` primitive when the
installed jax is older than 0.12.1, so the model, and every package whose
column physics it differentiates through (the aerosol microphysics cores, the
radiation solver, the satellite simulators), has one division derivative on
every supported jax.

What the rule does and does not change:

* Values are untouched: the rule only replaces how the tangent is formed.
* The derivative is the exact derivative of ``x / y``, not a surrogate. Where
  the old rule was finite the two agree to rounding.
* A program traced before the rule is registered keeps the tangent it was
  traced with; :mod:`jcm` registers it at import, before it builds anything.
* A quotient over a denominator that is itself near zero still has a large
  derivative, because ``1 / y`` is large. That is the physics of a ratio over
  a near-empty reservoir, and is the business of :mod:`jcm.guarded_math`,
  not of this rule.

Importing :mod:`jcm` still initialises no backend (#859): registering a rule
edits a Python table and creates no array.
"""

from __future__ import annotations

from importlib import metadata

from jcm._xla_cpu_ynn import _release

# The first jax release whose ``div`` tangent avoids ``y**-2``.
FIXED_IN = (0, 12, 1)


def needs_division_rule(jax_version: str) -> bool:
    """Return whether ``jax_version`` forms the ``div`` tangent through ``y**-2``."""
    return _release(jax_version) < FIXED_IN


def _div_jvp(primals, tangents):
    """Tangent of ``x / y`` as ``(dx - q * dy) / y`` with ``q = x / y``."""
    from jax._src import ad_util
    from jax._src.lax import lax

    x, y = primals
    xdot, ydot = tangents
    q = lax.div(x, y)
    # jax's JVP trace binds a primitive directly, without calling its rule,
    # when every input tangent is a symbolic zero, so at least one of the two
    # is a real tangent here.
    x_zero = type(xdot) is ad_util.Zero
    y_zero = type(ydot) is ad_util.Zero
    if y_zero:
        return q, lax.div(xdot, y)
    if x_zero:
        return q, lax.mul(q, lax.neg(lax.div(ydot, y)))
    return q, lax.div(lax.sub(xdot, lax.mul(q, ydot)), y)


def install_division_rule(jax_version: str | None = None) -> bool:
    """Register :func:`_div_jvp` for ``div`` where the installed jax needs it.

    Idempotent. See the module docstring for when and why.

    Args:
        jax_version: version to judge; the installed jax by default.

    Returns:
        Whether the rule is registered after the call (``False`` on a jax
        that already has it built in).

    """
    if jax_version is None:
        jax_version = metadata.version("jax")
    if not needs_division_rule(jax_version):
        return False
    from jax._src.lax import lax
    from jax.interpreters import ad

    ad.primitive_jvps[lax.div_p] = _div_jvp
    return True
