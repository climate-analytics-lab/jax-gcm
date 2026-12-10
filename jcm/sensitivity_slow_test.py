"""Slow tests for :mod:`jcm.sensitivity` (extra compilations)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jcm import sensitivity as S
from jcm.forcing import default_forcing
from jcm.model import Model
from jcm.physics.speedy.speedy_coords import get_speedy_coords

pytestmark = pytest.mark.slow

ABSORB = ("speedy_shortwave_radiation", "absdry")


@pytest.fixture(scope="module")
def parts():
    model = Model(coords=get_speedy_coords(layers=8, spectral_truncation=21))
    forcing = default_forcing(model.coords.horizontal)
    state, carry = model.bootstrap_state()
    theta = jnp.asarray(
        S.get_parameter(S.split_parameters(model.physics).values, *ABSORB),
        jnp.float32)
    return model, forcing, state, carry, theta


def test_fixed_meteorology_cuts_the_derivative_not_the_forward_run(parts):
    model, forcing, state, carry, theta = parts
    physics, detach, detach_c = S.fixed_meteorology(
        model, keep_terms=(ABSORB[0],), keep_tracers=("specific_humidity",))
    assert set(physics.detach_terms) == {
        t.name for t in model.physics.terms} - {ABSORB[0]}
    obj = lambda x, c: {"zm": jnp.sum(x.temperature_variation[:, 0, :])}  # noqa: E731
    ctl = S.parameter_control(*ABSORB)
    plain = S.Rollout(model, forcing, controls=ctl, objective=obj)
    fixed = S.Rollout(model, forcing, controls=ctl, objective=obj,
                      physics=physics, detach_state=detach,
                      detach_carry=detach_c)
    n = 3
    # The forward run is unchanged.
    a = plain.primal(state, carry, theta, n_steps=n).objective["zm"]
    b = fixed.primal(state, carry, theta, n_steps=n).objective["zm"]
    np.testing.assert_allclose(a, b, rtol=1e-5)

    # A parameter tangent moves the temperature in the plain run, not in the
    # fixed-meteorology run.
    dth = jnp.float32(1.0)
    tp = plain.tangent(state, carry, theta, dtheta=dth, n_steps=n)
    tf = fixed.tangent(state, carry, theta, dtheta=dth, n_steps=n)
    assert abs(tp.d_objective["zm"][0]) > 0
    assert tf.d_objective["zm"][0] == 0.0

    # An initial-state tangent survives only in the kept tracer.
    rng = np.random.default_rng(1)
    dst = jax.tree_util.tree_map(
        lambda v: jnp.asarray(rng.standard_normal(np.shape(v)) * 1e-3, v.dtype)
        if S._is_float(v) else v, state)
    tf = fixed.tangent(state, carry, theta, dstate=dst, n_steps=n)
    assert float(jnp.max(jnp.abs(tf.dstate.vorticity))) == 0.0
    assert float(jnp.max(jnp.abs(tf.dstate.tracers["specific_humidity"]))) > 0.0
    tp = plain.tangent(state, carry, theta, dstate=dst, n_steps=n)
    assert float(jnp.max(jnp.abs(tp.dstate.vorticity))) > 0.0
