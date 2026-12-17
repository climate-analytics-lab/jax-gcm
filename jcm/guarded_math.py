"""Singular elementary operations whose derivative stays finite.

A column model divides by, and takes roots, powers and logarithms of,
quantities that are legitimately zero or vanishingly small: the mass of an
aerosol mode nothing has been emitted into, the cloud water of a clear cell,
the flux below a precipitating layer that has evaporated, the kinetic energy
of a laminar layer. The forward code survives these with a floor or a mask.
The derivative does not, for two reasons (``JAX_gotchas.md``):

* AD differentiates the branch a ``jnp.where`` or ``jnp.clip`` discards and
  applies the mask afterwards, so an infinite local derivative on the
  discarded branch meets a zero and becomes ``nan``.
* An intensive property of a near-empty reservoir (a ratio of two tiny
  numbers, a radius from a tiny volume) has a derivative proportional to one
  over the reservoir. That derivative is real but has no bearing on anything
  downstream, which is weighted by the reservoir; carried through a few more
  operations in float32 it overflows, and the overflow is what the model sees.

Every function here takes the same two-part answer. The **value** is what the
plain floored or masked expression returns: the same arithmetic on the same
numbers, bit-identical when evaluated on its own (inside a larger jitted
program XLA may fuse it differently and move the last bit or two). The
**derivative** is the true derivative where
the argument is above a ``hold`` threshold and zero at and below it: an
intensive property of an empty reservoir is treated as a constant. ``hold`` is
a physical statement (below this the reservoir is empty for the purposes of
the scheme), chosen per call site from the scheme's own scales and never from
the float format; it is at least the forward ``floor`` it accompanies, so
that above ``hold`` the value is the unfloored expression and its derivative
is the derivative of what is returned. A static ``hold`` below a static
``floor`` is refused; where the floor is an array (a tunable parameter) the
order is not known when the expression is traced, and the larger of the two
is the hold, so the value is the floored or masked expression for every
setting of the floor.

The singular operation is evaluated on a benign argument wherever the result
is held (the double ``where``), so neither AD mode ever forms the singular
derivative, and the held value is computed from ``stop_gradient`` inputs.

All functions broadcast numpy-style and are agnostic to the layout of the
arrays they are given.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax


def _resolve_hold(floor, hold):
    """Return the hold to compare against: ``hold``, never below ``floor``.

    Two static thresholds in the wrong order are a coding error and raise.
    When either is an array the order cannot be decided at trace time (a
    floor that is a parameter leaf can be set above a call site's fixed
    hold), so the larger is returned: a live argument is then above the
    floor, which keeps the value the floored or masked expression.
    """
    if isinstance(floor, (int, float)) and isinstance(hold, (int, float)):
        if hold < floor:
            raise ValueError(
                f"hold ({hold}) must be at least floor ({floor}): between the two the "
                f"value would be floored while its derivative was taken unfloored.")
        return hold
    return jnp.maximum(hold, floor)


def clamped_divide(numerator, denominator, *, floor, hold=None):
    """``numerator / maximum(denominator, floor)`` with the derivative held below ``hold``.

    For a non-negative denominator that the forward code floors. The value is
    the floored quotient everywhere. The derivative with respect to both
    arguments is that of ``numerator / denominator`` where
    ``denominator > hold`` and zero elsewhere.

    Args:
        numerator: Array or scalar.
        denominator: Array or scalar; the reservoir. Compared, not
            ``abs``-ed: pass a magnitude.
        floor: Forward floor on the denominator (positive).
        hold: Denominators at or below this have a held (zero) derivative;
            ``floor`` by default, and at least ``floor``.

    Returns:
        ``numerator / maximum(denominator, floor)``.

    """
    hold = floor if hold is None else _resolve_hold(floor, hold)
    live = denominator > hold
    quotient = numerator / jnp.where(live, denominator, 1.0)
    held = lax.stop_gradient(numerator) / jnp.maximum(lax.stop_gradient(denominator), floor)
    return jnp.where(live, quotient, held)


def masked_divide(numerator, denominator, *, floor=0.0, hold=None, fill=0.0):
    """``numerator / denominator`` where ``denominator > floor``, ``fill`` elsewhere.

    For a non-negative denominator that the forward code masks. The value is
    the quotient above ``floor`` and ``fill`` at and below it. The derivative
    with respect to both arguments is that of the quotient where
    ``denominator > hold`` and zero elsewhere, including in the band between
    ``floor`` and ``hold``, where the value is still the quotient.

    Args:
        numerator: Array or scalar.
        denominator: Array or scalar; the reservoir. Compared, not
            ``abs``-ed: pass a magnitude.
        floor: Denominators at or below this return ``fill`` (default 0: a
            division guarded only against zero).
        hold: Denominators at or below this have a held (zero) derivative;
            ``floor`` by default, and at least ``floor``.
        fill: Value where the quotient is masked; its derivative is not
            propagated.

    Returns:
        The masked quotient.

    """
    hold = floor if hold is None else _resolve_hold(floor, hold)
    live = denominator > hold
    quotient = numerator / jnp.where(live, denominator, 1.0)
    frozen_den = lax.stop_gradient(denominator)
    unmasked = frozen_den > floor
    held = jnp.where(
        unmasked,
        lax.stop_gradient(numerator) / jnp.where(unmasked, frozen_den, 1.0),
        lax.stop_gradient(fill))
    return jnp.where(live, quotient, held)


def guarded_sqrt(x, *, hold=0.0):
    """``sqrt(maximum(x, 0))`` with the derivative held at and below ``hold``.

    ``sqrt`` has an infinite derivative at zero, and zero is an ordinary
    argument (a laminar layer's kinetic energy, a calm column's wind speed
    squared, a difference that cancels exactly in float32).
    ``sqrt(maximum(x, 0))`` does not help: the tie at zero still passes half
    of the infinite slope.

    Args:
        x: Array or scalar.
        hold: Arguments at or below this have a held (zero) derivative
            (default 0; must be ``>= 0``).

    Returns:
        ``sqrt(maximum(x, 0))``.

    """
    _resolve_hold(0.0, hold)
    live = x > hold
    root = jnp.sqrt(jnp.where(live, x, 1.0))
    held = jnp.sqrt(jnp.maximum(lax.stop_gradient(x), 0.0))
    return jnp.where(live, root, held)


def guarded_hypot(x, y, *, hold=0.0):
    """``sqrt(x**2 + y**2)`` with the derivative held where the norm vanishes.

    The Euclidean norm is a cone: no derivative exists at the origin and AD
    returns ``nan`` there. The origin is the common case, not an edge (a calm
    column, a flux that is identically zero above the level a wave reaches).
    The derivative reported there is zero, which is what the surrounding
    physics wants: a vanishing vector exerts nothing however it is approached.

    Args:
        x: Array or scalar component.
        y: Array or scalar component.
        hold: Squared norms at or below this have a held (zero) derivative
            (default 0).

    Returns:
        ``sqrt(x**2 + y**2)``.

    """
    return guarded_sqrt(x * x + y * y, hold=hold)


def guarded_power(base, exponent, *, floor=None, hold=None):
    """Raise ``base`` to ``exponent`` with the derivative held below ``hold``.

    A fractional power has an infinite derivative at a zero base, and a
    negative power an infinite value; a power of a near-empty reservoir (an
    effective radius from a vanishing water content, a fall speed from a
    vanishing flux) has a derivative that overflows float32 long before the
    value does.

    Args:
        base: Array or scalar; the reservoir (non-negative).
        exponent: Array or scalar. Its derivative is propagated where the
            base is live.
        floor: Forward floor on the base, for an expression that has one:
            the value is then ``maximum(base, floor) ** exponent``. ``None``
            (the default) applies none, and the value is ``base ** exponent``
            at every base: a negative base stays NaN, and a zero base under a
            negative exponent stays infinite, as in the plain power.
        hold: Bases at or below this have a held (zero) derivative. Defaults
            to ``floor`` and is required without one; at least ``floor``.

    Returns:
        ``base ** exponent``, floored as ``floor`` says.

    """
    if floor is None:
        if hold is None:
            raise ValueError("guarded_power needs a hold when it has no floor.")
        held_base = lax.stop_gradient(base)
    else:
        hold = floor if hold is None else _resolve_hold(floor, hold)
        held_base = jnp.maximum(lax.stop_gradient(base), floor)
    live = base > hold
    power = jnp.where(live, base, 1.0) ** exponent
    held = held_base ** lax.stop_gradient(exponent)
    return jnp.where(live, power, held)


def guarded_log(x, *, floor, hold=None):
    """``log(maximum(x, floor))`` with the derivative held below ``hold``.

    Args:
        x: Array or scalar (non-negative).
        floor: Forward floor on the argument (positive).
        hold: Arguments at or below this have a held (zero) derivative;
            ``floor`` by default, and at least ``floor``.

    Returns:
        ``log(maximum(x, floor))``.

    """
    hold = floor if hold is None else _resolve_hold(floor, hold)
    live = x > hold
    logarithm = jnp.log(jnp.where(live, x, 1.0))
    held = jnp.log(jnp.maximum(lax.stop_gradient(x), floor))
    return jnp.where(live, logarithm, held)


def held_below(x, hold):
    """``x`` itself, with its derivative held where ``x`` is at or below ``hold``.

    For a reservoir that feeds several singular operations at once (a mode
    radius passed to an external core, a number concentration that appears as
    ``1/N`` in a chain of expressions), holding the reservoir is simpler than
    guarding each operation: downstream derivatives are then taken along a
    constant. A NaN is held.

    Args:
        x: Array or scalar.
        hold: Values at or below this are constants in the derivative.

    Returns:
        ``x``, unchanged in value.

    """
    return held_where(x, ~(x > hold))


def held_where(x, empty):
    """``x`` itself, with its derivative held where ``empty`` is true.

    The form of :func:`held_below` for a property whose emptiness is judged
    on another quantity: the radius of a mode whose number is negligible, the
    diffusivity of a population with no particles.

    Args:
        x: Array or scalar.
        empty: Boolean, broadcastable against ``x``; true where ``x`` is a
            constant in the derivative.

    Returns:
        ``x``, unchanged in value.

    """
    return jnp.where(empty, lax.stop_gradient(x), x)


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _scaled_derivative(x, scale):
    return x


@_scaled_derivative.defjvp
def _scaled_derivative_jvp(scale, primals, tangents):
    (x,), (dx,) = primals, tangents
    # The primal output goes through the rule again, so a derivative of this
    # derivative is scaled too and a Hessian through the helper is symmetric.
    return _scaled_derivative(x, scale), dx * scale


def scale_derivative(x, scale):
    """``x`` itself, with its derivative multiplied by ``scale``.

    A closure that feeds back on the state it was computed from can carry a
    per-step linear gain above one even though the forward model is stable, so
    a multi-step tangent or adjoint grows without bound. ``scale`` weights the
    closure's own dependence on the trajectory state in the derivative, in
    forward and reverse mode alike, and leaves every value alone: ``0`` takes
    the closure at the frozen trajectory state (``stop_gradient``), ``1`` is
    the exact derivative.

    The value is ``x`` itself: a ``custom_jvp`` whose primal is the identity
    does no arithmetic on ``x``, so the result is bitwise ``x`` eagerly and
    under ``jit`` (the form ``sg(x) + scale * (x - sg(x))`` would not be, once
    XLA fuses it). The tangent rule is linear, so reverse mode follows by
    transposition.

    Args:
        x: Array or scalar.
        scale: Python float in ``[0, 1]``. It selects a derivative rule at
            trace time, so it is static and not itself differentiable.

    Returns:
        ``x``, unchanged in value. ``scale == 1`` returns the object ``x``
        (no node in the graph) and ``scale == 0`` is ``stop_gradient(x)``.

    Raises:
        ValueError: ``scale`` is outside ``[0, 1]``.

    """
    scale = float(scale)
    if not 0.0 <= scale <= 1.0:
        raise ValueError(
            f"scale ({scale}) must lie in [0, 1]: 0 freezes the derivative, "
            "1 keeps it exact, and a value outside would amplify the "
            "feedback the scale exists to bound.")
    if scale == 1.0:
        return x
    if scale == 0.0:
        return lax.stop_gradient(x)
    return _scaled_derivative(x, scale)


def scale_derivative_tree(tree, scale):
    """:func:`scale_derivative` on every floating-point leaf of a pytree.

    ``None`` entries (an absent optional field of a ``NamedTuple``) and
    non-floating leaves (integer indices, booleans) are returned unchanged,
    since they carry no derivative.

    Args:
        tree: Pytree of arrays.
        scale: Python float in ``[0, 1]``.

    Returns:
        A tree of the same structure with the same values.

    """
    scale_derivative(0.0, scale)  # validate even when the tree is empty
    return jax.tree_util.tree_map(
        lambda leaf: scale_derivative(leaf, scale)
        if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating) else leaf,
        tree)
