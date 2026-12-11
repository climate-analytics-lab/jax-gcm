"""The ``div`` derivative rule :mod:`jcm` registers on jax older than 0.12.1."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jcm  # noqa: F401  (registers the rule)
from jcm._jax_division_rule import install_division_rule, needs_division_rule

F32 = jnp.float32


def test_version_gate():
    assert needs_division_rule("0.10.2")
    assert needs_division_rule("0.11.1")
    assert needs_division_rule("0.12.0")
    assert not needs_division_rule("0.12.1")
    assert not needs_division_rule("0.13.0")
    assert install_division_rule("0.12.1") is False
    if needs_division_rule(jax.__version__):
        # Registering on a jax that has the rule built in would replace it.
        assert install_division_rule("0.10.2") is True
    # The installed jax: registered exactly where it is needed, and idempotent.
    assert install_division_rule() is needs_division_rule(jax.__version__)
    assert install_division_rule() is needs_division_rule(jax.__version__)


@pytest.mark.parametrize("y", [1e-20, 1e-25, 1e-30, 6.4e36, 1e25])
def test_derivative_is_finite_outside_the_squarable_range(y):
    """``y**2`` is 0 or inf in float32 at these ``y``; the derivative is not."""
    y = F32(y)
    x = F32(3.0) * y            # the quotient is 3
    _, tangent = jax.jvp(lambda a, b: a / b, (x, y), (F32(0.0), y))
    np.testing.assert_allclose(tangent, -3.0, rtol=1e-6)
    gx, gy = jax.grad(lambda a, b: a / b, argnums=(0, 1))(x, y)
    np.testing.assert_allclose(gx * y, 1.0, rtol=1e-6)
    np.testing.assert_allclose(gy * y, -3.0, rtol=1e-6)


def test_zero_numerator_over_a_small_denominator_has_no_nan():
    """``0 * inf`` is how the old tangent turned a masked quotient into ``nan``."""
    def masked(q):
        frac = jnp.where(q > 0.0, 0.0 * q / jnp.maximum(q, 1e-30), 0.0)
        return jnp.sum(jnp.clip(frac, 0.0, 1.0))

    q = jnp.asarray([0.0, 1e-28, 1e-22, 1e-3], F32)
    assert np.all(np.isfinite(jax.grad(masked)(q)))
    assert np.all(np.isfinite(jax.jit(jax.grad(masked))(q)))
    _, tangent = jax.jvp(masked, (q,), (jnp.ones_like(q),))
    assert np.isfinite(tangent)


def test_agrees_with_the_analytic_derivative_in_the_ordinary_range():
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(5, 7)), F32)
    y = jnp.asarray(rng.uniform(0.5, 4.0, size=(5, 7)) * rng.choice([-1, 1], size=(5, 7)), F32)
    dx = jnp.asarray(rng.normal(size=(5, 7)), F32)
    dy = jnp.asarray(rng.normal(size=(5, 7)), F32)
    value, tangent = jax.jit(lambda *a: jax.jvp(jnp.divide, a[:2], a[2:]))(x, y, dx, dy)
    np.testing.assert_array_equal(value, x / y)
    np.testing.assert_allclose(tangent, dx / y - x * dy / y**2, rtol=2e-5, atol=1e-6)
    gx, gy = jax.grad(lambda a, b: jnp.sum(a / b), argnums=(0, 1))(x, y)
    np.testing.assert_allclose(gx, 1.0 / y, rtol=1e-6)
    np.testing.assert_allclose(gy, -x / y**2, rtol=2e-5)
    # Broadcasting, a scalar operand and a second derivative.
    np.testing.assert_allclose(jax.grad(lambda b: jnp.sum(x / b))(F32(2.0)),
                               -jnp.sum(x) / 4.0, rtol=1e-5)
    np.testing.assert_allclose(jax.grad(jax.grad(lambda b: 1.0 / b))(F32(2.0)), 0.25, rtol=1e-6)
    np.testing.assert_allclose(
        jax.vmap(jax.grad(lambda b: 3.0 / b))(jnp.asarray([1.0, 2.0], F32)), [-3.0, -0.75],
        rtol=1e-6)


def test_integer_and_complex_division_still_trace():
    assert jax.jvp(lambda a: a // 2, (jnp.arange(4),),
                   (np.zeros(4, jax.dtypes.float0),))[0].tolist() == [0, 0, 1, 1]
    z = jnp.asarray(1.0 + 2.0j, jnp.complex64)
    w = jnp.asarray(0.5 - 1.5j, jnp.complex64)
    _, tangent = jax.jvp(jnp.divide, (z, w), (jnp.ones_like(z), jnp.ones_like(w)))
    np.testing.assert_allclose(tangent, 1.0 / w - z / w**2, rtol=1e-5)


def test_symbolic_zero_tangents_take_the_single_tangent_branches():
    """The rule serves a quotient with one symbolic-zero tangent; jax never passes two."""
    from jax._src import ad_util

    from jcm._jax_division_rule import _div_jvp
    x, y = F32(6.0), F32(1e-25)
    dx, dy = F32(2.0), F32(3.0)
    zero = ad_util.Zero(jax.typeof(x))
    q, t = _div_jvp((x, y), (dx, zero))
    np.testing.assert_allclose(t, dx / y, rtol=1e-6)
    q, t = _div_jvp((x, y), (zero, dy))
    np.testing.assert_allclose(t, -(x / y) * dy / y, rtol=1e-6)
    np.testing.assert_allclose(q, x / y, rtol=1e-6)
    # Both tangents symbolic zero (a quotient of constants inside a jvp): the
    # trace binds ``div`` directly and the primal derivative is untouched.
    c1, c2 = F32(5.0), F32(2.0)
    value, tangent = jax.jvp(lambda t: t * (c1 / c2), (F32(1.0),), (F32(1.0),))
    np.testing.assert_allclose([value, tangent], [2.5, 2.5])
    np.testing.assert_allclose(jax.grad(lambda t: t * (c1 / c2))(F32(1.0)), 2.5)
