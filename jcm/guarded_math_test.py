"""Values are the plain expressions bit for bit; derivatives are finite and held below ``hold``."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jcm  # noqa: F401  (one division derivative on every supported jax)
from jcm import guarded_math as gm

F32 = jnp.float32
# A reservoir spanning empty, subnormal, far below float32's squarable range,
# the band between a float64-sized floor and a physical threshold, and live.
RESERVOIR = jnp.asarray([0.0, 1e-42, 1e-35, 1e-30, 1e-25, 1e-18, 1e-12, 1e-6, 0.3, 7.0], F32)
NUMERATOR = jnp.asarray([0.0, 3e-43, 5e-36, 0.0, 4e-26, 2e-18, 5e-13, 3e-7, 0.1, 2.0], F32)

CASES = {
    "clamped_divide": (
        lambda n, d: gm.clamped_divide(n, d, floor=1e-30, hold=1e-15),
        lambda n, d: n / jnp.maximum(d, 1e-30),
        lambda n, d: (1.0 / d, -n / d**2), 1e-15),
    "masked_divide": (
        lambda n, d: gm.masked_divide(n, d, floor=1e-30, hold=1e-15, fill=0.5),
        lambda n, d: jnp.where(d > 1e-30, n / jnp.where(d > 1e-30, d, 1.0), 0.5),
        lambda n, d: (1.0 / d, -n / d**2), 1e-15),
    "masked_divide_zero_guard": (
        lambda n, d: gm.masked_divide(n, d),
        lambda n, d: jnp.where(d > 0.0, n / jnp.where(d > 0.0, d, 1.0), 0.0),
        lambda n, d: (1.0 / d, -n / d**2), 0.0),
    "guarded_power": (
        lambda n, d: gm.guarded_power(d, 1.0 / 3.0, floor=1e-30, hold=1e-15) + 0.0 * n,
        lambda n, d: jnp.maximum(d, 1e-30) ** (1.0 / 3.0),
        lambda n, d: (0.0 * d, d ** (-2.0 / 3.0) / 3.0), 1e-15),
    "guarded_log": (
        lambda n, d: gm.guarded_log(d, floor=1e-30, hold=1e-15) + 0.0 * n,
        lambda n, d: jnp.log(jnp.maximum(d, 1e-30)),
        lambda n, d: (0.0 * d, 1.0 / d), 1e-15),
    "guarded_sqrt": (
        lambda n, d: gm.guarded_sqrt(d - 1e-12) + 0.0 * n,
        lambda n, d: jnp.sqrt(jnp.maximum(d - 1e-12, 0.0)),
        lambda n, d: (0.0 * d, 0.5 / np.sqrt(d - 1e-12)), 1e-12),
}


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("jit", [False, True])
def test_value_is_the_plain_expression_and_derivative_is_held(name, jit):
    guarded, plain, analytic, hold = CASES[name]
    wrap = jax.jit if jit else (lambda f: f)
    np.testing.assert_array_equal(wrap(guarded)(NUMERATOR, RESERVOIR), plain(NUMERATOR, RESERVOIR))

    grads = wrap(jax.grad(lambda n, d: jnp.sum(guarded(n, d)), argnums=(0, 1)))(
        NUMERATOR, RESERVOIR)
    live = np.asarray(RESERVOIR > hold)
    # The reference in float64: ``-n / d**2`` written out overflows float32
    # where the true derivative does not.
    expected = analytic(np.asarray(NUMERATOR, np.float64),
                        np.where(live, np.asarray(RESERVOIR, np.float64), 1.0))
    for grad, want in zip(grads, expected):
        assert np.all(np.isfinite(grad)), grad
        np.testing.assert_array_equal(np.asarray(grad)[~live], 0.0)
        np.testing.assert_allclose(np.asarray(grad)[live], np.asarray(want)[live], rtol=2e-5)

    # Forward mode, and a zero cotangent/tangent meeting the held cells.
    _, tangent = wrap(lambda n, d: jax.jvp(guarded, (n, d), (jnp.ones_like(n), jnp.ones_like(d))))(
        NUMERATOR, RESERVOIR)
    assert np.all(np.isfinite(tangent))
    np.testing.assert_array_equal(np.asarray(tangent)[~live], 0.0)
    masked = wrap(jax.grad(lambda n, d: jnp.sum(0.0 * guarded(n, d)), argnums=(0, 1)))(
        NUMERATOR, RESERVOIR)
    assert all(np.all(np.asarray(g) == 0.0) for g in masked)


def test_hypot_at_the_origin():
    x = jnp.asarray([0.0, 3.0, 0.0, -1e-30], F32)
    y = jnp.asarray([0.0, 4.0, 2.0, 0.0], F32)
    np.testing.assert_array_equal(gm.guarded_hypot(x, y), jnp.sqrt(x * x + y * y))
    gx, gy = jax.grad(lambda a, b: jnp.sum(gm.guarded_hypot(a, b)), argnums=(0, 1))(x, y)
    np.testing.assert_allclose(gx, [0.0, 0.6, 0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(gy, [0.0, 0.8, 1.0, 0.0], atol=1e-7)


def test_negative_arguments_and_exponent_derivative():
    np.testing.assert_array_equal(gm.guarded_sqrt(jnp.asarray([-1.0, -0.0, 4.0], F32)), [0.0, 0.0, 2.0])
    grad = jax.grad(lambda e: jnp.sum(gm.guarded_power(jnp.asarray([0.0, 2.0], F32), e, floor=0.0)))(F32(0.5))
    np.testing.assert_allclose(grad, np.log(2.0) * np.sqrt(2.0), rtol=1e-6)


def test_broadcasts_over_any_layout():
    column = jnp.linspace(0.0, 1.0, 5, dtype=F32)
    block = jnp.broadcast_to(column[:, None, None], (5, 3, 2))
    num = jnp.ones((5, 3, 2), F32)
    whole = gm.masked_divide(num, block, hold=0.1)
    np.testing.assert_array_equal(whole[:, 1, 1], gm.masked_divide(num[:, 0, 0], column, hold=0.1))
    np.testing.assert_array_equal(gm.clamped_divide(2.0, column, floor=0.5),
                                  2.0 / jnp.maximum(column, 0.5))


@pytest.mark.parametrize("call", [
    lambda: gm.clamped_divide(1.0, 1.0, floor=1e-3, hold=1e-6),
    lambda: gm.masked_divide(1.0, 1.0, floor=1e-3, hold=1e-6),
    lambda: gm.guarded_power(1.0, 2.0, floor=1e-3, hold=1e-6),
    lambda: gm.guarded_log(1.0, floor=1e-3, hold=1e-6),
    lambda: gm.guarded_sqrt(1.0, hold=-1.0),
])
def test_a_hold_below_the_floor_is_refused(call):
    with pytest.raises(ValueError, match="hold"):
        call()


_TRACED_FLOOR_CASES = {
    "clamped_divide": (
        lambda x, floor: gm.clamped_divide(2.0, x, floor=floor, hold=1e-6),
        lambda x, floor: 2.0 / jnp.maximum(x, floor)),
    "masked_divide": (
        lambda x, floor: gm.masked_divide(2.0, x, floor=floor, hold=1e-6),
        lambda x, floor: jnp.where(x > floor, 2.0 / x, 0.0)),
    "guarded_power": (
        lambda x, floor: gm.guarded_power(x, 0.5, floor=floor, hold=1e-6),
        lambda x, floor: jnp.maximum(x, floor) ** 0.5),
    "guarded_log": (
        lambda x, floor: gm.guarded_log(x, floor=floor, hold=1e-6),
        lambda x, floor: jnp.log(jnp.maximum(x, floor))),
}


@pytest.mark.parametrize("name", sorted(_TRACED_FLOOR_CASES))
def test_a_traced_floor_above_the_hold_keeps_the_floored_value(name):
    """A floor that is a parameter leaf can be set above a call site's hold.

    The value stays the plain floored or masked expression at every argument,
    the band between the hold and the floor included, and the derivative is
    held up to the floor.
    """
    guarded, plain = _TRACED_FLOOR_CASES[name]
    x = jnp.asarray([1e-8, 1e-6, 3e-6, 1e-4, 9e-4, 1e-3, 2e-3, 0.1, 1.0],
                    jnp.float32)
    floor = jnp.asarray(1e-3, jnp.float32)     # above the hold of 1e-6
    value = jax.jit(guarded)(x, floor)
    np.testing.assert_array_equal(np.asarray(value),
                                  np.asarray(jax.jit(plain)(x, floor)))
    slope = jax.vmap(jax.grad(guarded), in_axes=(0, None))(x, floor)
    reference = jax.vmap(jax.grad(plain), in_axes=(0, None))(x, floor)
    below = np.asarray(x <= floor)
    np.testing.assert_array_equal(np.asarray(slope)[below], 0.0)
    np.testing.assert_allclose(np.asarray(slope)[~below],
                               np.asarray(reference)[~below], rtol=1e-6)


@pytest.mark.parametrize("jit", [False, True])
def test_held_reservoir_keeps_its_value_and_loses_its_derivative(jit):
    hold = 1.0e-3
    x = jnp.asarray([0.0, 1.0e-38, 1.0e-12, hold, 2.0e-3, 5.0, jnp.nan], jnp.float32)

    def reciprocal_of_held(x):
        return 1.0 / jnp.maximum(gm.held_below(x, hold), 1.0e-30)

    fn = jax.jit(reciprocal_of_held) if jit else reciprocal_of_held
    value, tangent = jax.jvp(fn, (x,), (jnp.ones_like(x),))
    np.testing.assert_array_equal(
        np.asarray(value), np.asarray(1.0 / jnp.maximum(x, 1.0e-30)))
    np.testing.assert_array_equal(np.asarray(gm.held_below(x, hold)), np.asarray(x))
    np.testing.assert_array_equal(np.asarray(tangent[:4]), 0.0)
    np.testing.assert_allclose(np.asarray(tangent[4:6]), [-2.5e5, -0.04], rtol=1e-6)
    assert np.asarray(tangent[6]) == 0.0 or np.isnan(np.asarray(tangent[6]))

    empty = jnp.asarray([True, False])
    radius = jnp.asarray([3.0e-9, 4.0e-8], jnp.float32)
    grad = jax.grad(lambda r: jnp.sum(gm.held_where(r, empty) ** 2))(radius)
    np.testing.assert_allclose(np.asarray(grad), [0.0, 8.0e-8], rtol=1e-6)


@pytest.mark.parametrize("jit", [False, True])
def test_power_without_a_floor_is_the_plain_power_at_every_base(jit):
    hold = 1.0e-9
    base = jnp.asarray([-1.0, 0.0, 1.0e-25, hold, 1.0e-3, 8.0], F32)

    def cube_root(x):
        return gm.guarded_power(x, 1.0 / 3.0, hold=hold)

    fn = jax.jit(cube_root) if jit else cube_root
    plain = jax.jit(lambda x: x ** (1.0 / 3.0)) if jit else (lambda x: x ** (1.0 / 3.0))
    value, tangent = jax.jvp(fn, (base,), (jnp.ones_like(base),))
    np.testing.assert_array_equal(np.asarray(value), np.asarray(plain(base)))
    assert np.isnan(np.asarray(value)[0])  # a negative base is not hidden
    np.testing.assert_array_equal(np.asarray(tangent[:4]), 0.0)
    np.testing.assert_allclose(
        np.asarray(tangent[4:]), [100.0 / 3.0, 1.0 / 12.0], rtol=1e-5)
    inverse = gm.guarded_power(jnp.asarray([0.0, 4.0], F32), -0.5, hold=1.0e-3)
    assert np.isinf(np.asarray(inverse)[0]) and np.asarray(inverse)[1] == 0.5
    with pytest.raises(ValueError):
        gm.guarded_power(base, 0.5)


# ---------------------------------------------------------------------------
# scale_derivative
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scale", [0.0, 0.3, 1.0])
def test_scale_derivative_value_is_bitwise_x_under_jit(scale):
    x = jnp.asarray([0.1, -3.7e-5, 1.0 / 3.0, 123456.789], F32)
    np.testing.assert_array_equal(gm.scale_derivative(x, scale), x)
    np.testing.assert_array_equal(jax.jit(lambda a: gm.scale_derivative(a, scale))(x), x)
    # Inside a larger program, where XLA fuses the expression with its use.
    fused = jax.jit(lambda a: jnp.sin(gm.scale_derivative(a, scale)) * a)
    np.testing.assert_array_equal(fused(x), jnp.sin(x) * x)


@pytest.mark.parametrize("scale", [0.0, 0.3, 1.0])
def test_scale_derivative_scales_both_modes(scale):
    x = jnp.asarray([0.5, 2.0, -1.5], F32)
    f = lambda a: jnp.sum(jnp.sin(gm.scale_derivative(a, scale)) ** 2)  # noqa: E731
    exact = jax.grad(lambda a: jnp.sum(jnp.sin(a) ** 2))(x)
    np.testing.assert_allclose(jax.grad(f)(x), scale * exact, rtol=1e-6, atol=0)
    v = jnp.asarray([1.0, -2.0, 0.5], F32)
    _, tangent = jax.jvp(lambda a: jnp.sin(gm.scale_derivative(a, scale)), (x,), (v,))
    np.testing.assert_allclose(tangent, scale * jnp.cos(x) * v, rtol=1e-6, atol=0)


def test_scale_derivative_identity_and_range():
    x = jnp.ones(3)
    assert gm.scale_derivative(x, 1.0) is x
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError):
            gm.scale_derivative(x, bad)
        with pytest.raises(ValueError):
            gm.scale_derivative_tree({"a": x}, bad)


def test_scale_derivative_tree_skips_none_and_non_floating():
    tree = {"f": jnp.asarray([1.0, 2.0]), "i": jnp.asarray([1, 2]), "none": None,
            "b": jnp.asarray([True, False])}
    out = gm.scale_derivative_tree(tree, 0.5)
    assert out["none"] is None
    np.testing.assert_array_equal(out["i"], tree["i"])
    np.testing.assert_array_equal(out["b"], tree["b"])
    np.testing.assert_array_equal(out["f"], tree["f"])
    g = jax.grad(lambda t: jnp.sum(gm.scale_derivative_tree(t, 0.5)["f"]))(
        {**tree, "i": tree["i"].astype(F32), "b": tree["b"].astype(F32)})
    np.testing.assert_allclose(g["f"], [0.5, 0.5])


def test_scale_derivative_scales_every_order_consistently():
    """Second derivatives see the scale at each differentiation.

    ``g = scale_derivative(., s)`` has ``g' = s`` and ``g'' = 0``, so
    ``(f(g(x)))'' = s² f''`` and a mixed Hessian is symmetric.
    """
    scale = 0.5
    x = jnp.asarray(0.7, jnp.float32)
    f = lambda v: jnp.sin(v) * v ** 2
    exact = jax.hessian(f)(x)
    scaled = jax.hessian(lambda v: f(gm.scale_derivative(v, scale)))(x)
    np.testing.assert_allclose(scaled, scale ** 2 * exact, rtol=1e-6)

    product = lambda a: a[0] * gm.scale_derivative(a[1], scale)
    hess = np.asarray(jax.hessian(product)(jnp.asarray([1.3, -0.4], jnp.float32)))
    np.testing.assert_allclose(hess, hess.T, atol=0.0)
    np.testing.assert_allclose(hess[0, 1], scale, rtol=1e-6)
