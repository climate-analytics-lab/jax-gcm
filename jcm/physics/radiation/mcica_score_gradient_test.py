"""Exact small-column checks for maximum-random pattern probabilities."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.radiation.mcica import (
    generate_subcolumns_batch,
    maximum_random_log_probability,
)


def patterns(n):
    return jnp.asarray(list(itertools.product((False, True), repeat=n))).T[..., None]


def test_joint_probabilities_retained_rank():
    masks = patterns(3)
    cf = jnp.array([[0.1], [0.8], [0.2]])
    p = np.exp(np.asarray(maximum_random_log_probability(cf, masks)))[:, 0]
    np.testing.assert_allclose(p, [0.2, 0, 0.6, 0.1, 0, 0, 0, 0.1], atol=1e-7)
    np.testing.assert_allclose(p.sum(), 1.0, atol=1e-7)


def test_joint_probabilities_redraw_after_clear():
    cf = jnp.array([[0.8], [0.2], [0.8]])
    p = np.exp(np.asarray(maximum_random_log_probability(cf, patterns(3))))[:, 0]
    np.testing.assert_allclose(p, [0.05, 0.15, 0, 0, 0.15, 0.45, 0, 0.2], atol=1e-7)


def test_score_normalizes_and_differentiates_exact_expectation():
    masks = patterns(4)
    cf = jnp.array([[0.1], [0.7], [0.4], [0.9]])
    reward = jnp.sum(masks, axis=0) ** 2 + 2 * masks[0] * masks[-1]

    def exact(c):
        return jnp.sum(jnp.exp(maximum_random_log_probability(c, masks)) * reward)

    def estimator(c):
        logp = maximum_random_log_probability(c, masks)
        p = jax.lax.stop_gradient(jnp.exp(logp))
        out = reward + jax.lax.stop_gradient(reward) * (
            logp - jax.lax.stop_gradient(logp)
        )
        return jnp.sum(p * out)

    np.testing.assert_allclose(
        jax.grad(exact)(cf), jax.grad(estimator)(cf), rtol=2e-5, atol=2e-5
    )
    normalizer = lambda c: jnp.sum(jnp.exp(maximum_random_log_probability(c, masks)))
    np.testing.assert_allclose(normalizer(cf), 1.0, atol=1e-6)
    np.testing.assert_allclose(jax.grad(normalizer)(cf), 0.0, atol=2e-6)


def test_realized_patterns_at_clear_and_overcast_boundaries_stay_finite():
    cf = jnp.array([[0.0], [0.4], [1.0], [0.4], [0.0]])
    masks = generate_subcolumns_batch(
        cf,
        jnp.ones_like(cf) * 100,
        n_subcols=64,
        overlap="maximum_random",
        keys=jax.random.split(jax.random.PRNGKey(0), 1),
    )
    value, tangent = jax.jvp(
        lambda c: maximum_random_log_probability(c, masks), (cf,), (jnp.ones_like(cf),)
    )
    assert np.isfinite(value).all()
    assert np.isfinite(tangent).all()
    assert np.isfinite(
        jax.grad(lambda c: maximum_random_log_probability(c, masks).sum())(cf)
    ).all()


def test_opt_in_requires_both_library_score_arguments(monkeypatch):
    import pytest
    from jcm.physics.radiation import rrtmgp as radiation

    monkeypatch.setattr(radiation, "_ensure_rrtmgp", lambda: None)

    class MissingScoreAPI:
        def compute_heating_rate_zc(self, **kwargs):
            return kwargs

    monkeypatch.setattr(radiation, "RRTMGP", MissingScoreAPI)
    # Released dependencies must continue to construct the default term.
    assert not radiation.RRTMGPRadiation()._mcica_score_gradient
    with pytest.raises(RuntimeError, match="companion patch"):
        radiation.RRTMGPRadiation(mcica_score_gradient=True)

    class PartialScoreAPI:
        def compute_heating_rate_zc(self, *, cloud_log_probability_lw_per_gpt=None):
            return cloud_log_probability_lw_per_gpt

    monkeypatch.setattr(radiation, "RRTMGP", PartialScoreAPI)
    with pytest.raises(RuntimeError, match="companion patch"):
        radiation.RRTMGPRadiation(mcica_score_gradient=True)

    class ScoreAPI:
        def compute_heating_rate_zc(
            self,
            *,
            cloud_log_probability_lw_per_gpt=None,
            cloud_log_probability_sw_per_gpt=None,
        ):
            return cloud_log_probability_lw_per_gpt, cloud_log_probability_sw_per_gpt

    monkeypatch.setattr(radiation, "RRTMGP", ScoreAPI)
    assert radiation.RRTMGPRadiation(mcica_score_gradient=True)._mcica_score_gradient
