"""The maximum-random score gradient: pattern probabilities and the enabled path.

The probability law is checked by enumeration on small columns (every mask of
3 or 4 layers), which also gives the exact derivative of an expectation to
hold the likelihood-ratio estimator against, and by frequency against the
sampler. The option is then driven through ``RRTMGPRadiation``: what it
rejects when the term is built, and the gradient it yields against a finite
difference.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jcm.physics.radiation.mcica import (
    generate_subcolumns_batch,
    maximum_random_log_probability,
    visible_tangent,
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


def _dilution_flux(cover, water, masks):
    """Return a stand-in flux: each cloudy layer reflects ``tau / (1 + tau)``.

    ``tau`` is the in-cloud path ``water / cover``, so more cover dilutes the
    cloud (the pathwise derivative is negative) while making it more likely
    (the part only the score can supply).
    """
    c = cover[:, None, :]
    tau = jnp.where(c > 0, water[:, None, :] / jnp.where(c > 0, c, 1.0), 0.0)
    weight = jnp.arange(1.0, cover.shape[0] + 1.0)[:, None, None]
    return jnp.sum(masks * weight * tau / (1 + tau), axis=0)


def _score_estimate(cover, water, masks):
    logp = maximum_random_log_probability(cover, masks)
    p = jax.lax.stop_gradient(jnp.exp(logp))
    flux = _dilution_flux(cover, water, masks)
    return jnp.sum(p * (flux + jax.lax.stop_gradient(flux)
                        * (logp - jax.lax.stop_gradient(logp))))


def _expectation(cover, water, masks):
    return jnp.sum(jnp.exp(maximum_random_log_probability(cover, masks))
                   * _dilution_flux(cover, water, masks))


@pytest.mark.parametrize("edge, edge_water", [(0.0, 0.0), (1.0, 0.4)])
def test_edge_of_support_is_held_and_interior_layers_stay_exact(edge, edge_water):
    """A layer at cover exactly 0 or 1 contributes no score; the others are exact.

    Without the hold the clipped logarithm returns a slope for the edge layer
    (about -0.6 for the clear one here) although no sampled pattern can change
    there. The interior layers must be unaffected by a neighbour on the edge:
    their estimator derivative is the central difference of the enumerated
    expectation.
    """
    masks = patterns(4)
    cover = jnp.array([[0.5], [edge], [0.6], [0.2]])
    water = jnp.array([[0.2], [edge_water], [0.3], [0.05]])

    score = jax.grad(lambda c: maximum_random_log_probability(c, masks).sum())(cover)
    assert float(score[1, 0]) == 0.0

    estimate = np.asarray(jax.grad(_score_estimate)(cover, water, masks))[:, 0]
    h = 1e-3
    for k in (0, 2, 3):
        e = jnp.zeros_like(cover).at[k, 0].set(h)
        central = float((_expectation(cover + e, water, masks)
                         - _expectation(cover - e, water, masks)) / (2 * h))
        np.testing.assert_allclose(estimate[k], central, rtol=2e-2, atol=2e-3)
    # The edge layer keeps its pathwise derivative only: zero for the empty
    # clear layer, the dilution of the overcast one.
    pathwise = np.asarray(jax.grad(
        lambda c: jnp.sum(jax.lax.stop_gradient(
            jnp.exp(maximum_random_log_probability(c, masks)))
            * _dilution_flux(c, water, masks)))(cover))[:, 0]
    np.testing.assert_allclose(estimate[1], pathwise[1], rtol=1e-5, atol=1e-7)


def test_value_does_not_depend_on_the_hold():
    """The hold is a derivative statement: probabilities at the edge are exact."""
    masks = patterns(3)
    cover = jnp.array([[0.0], [0.4], [1.0]])
    p = np.exp(np.asarray(maximum_random_log_probability(cover, masks)))[:, 0]
    # Layer 0 never cloudy, layer 2 always: only 001 (0.6) and 011 (0.4).
    np.testing.assert_allclose(p, [0, 0.6, 0, 0.4, 0, 0, 0, 0], atol=1e-7)


def test_log_probability_keeps_the_dtype_of_the_cover():
    masks = patterns(3)
    assert maximum_random_log_probability(
        jnp.array([[0.1], [0.8], [0.2]]), masks).dtype == jnp.float32
    was = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    try:
        cover = jnp.array([[0.1], [0.8], [0.2]], dtype=jnp.float64)
        assert maximum_random_log_probability(cover, masks).dtype == jnp.float64
    finally:
        jax.config.update("jax_enable_x64", was)


def test_law_is_the_sampler_s():
    """Pattern frequencies of the sampler against the log-probability.

    The enumeration tests above hold the law against hand-computed values
    and against itself; this one holds it against what
    ``generate_subcolumns_batch`` draws, on columns that include a clear
    layer, an overcast one and two adjacent layers of equal cover.
    """
    n_draws = 200_000
    weights = 2 ** np.arange(5)[::-1, None]
    for seed, cover in enumerate((
            [0.31, 0.72, 0.15, 0.55, 0.9],
            [0.6, 0.0, 0.35, 1.0, 0.2],
            [0.45, 0.3, 0.3, 0.8, 0.1])):
        cf = jnp.asarray(cover, jnp.float32)[:, None]
        masks = generate_subcolumns_batch(
            cf, jnp.ones_like(cf) * 100.0, n_subcols=n_draws,
            overlap="maximum_random",
            keys=jax.random.split(jax.random.PRNGKey(seed), 1))
        codes = (np.asarray(masks)[:, :, 0] * weights).sum(axis=0)
        frequency = np.bincount(codes, minlength=32) / n_draws
        law = np.exp(np.asarray(
            maximum_random_log_probability(cf, patterns(5))))[:, 0]
        # Binomial noise of a frequency is at most 0.5 / sqrt(n) = 1.1e-3.
        np.testing.assert_allclose(frequency, law, atol=5e-3, err_msg=str(cover))
        # The score has zero mean under the sampler: 1 / c for a cloudy
        # draw of a layer at cover c has a standard error of about
        # sqrt((1 - c) / (c n)), under 0.01 here.
        mean_score = jax.grad(
            lambda c, m=masks: jnp.mean(maximum_random_log_probability(c, m)))(cf)
        np.testing.assert_allclose(np.asarray(mean_score), 0.0, atol=0.03,
                                   err_msg=str(cover))


@pytest.mark.parametrize("x64", [False, True])
def test_covers_the_sampler_cannot_tell_from_the_edge_are_held(x64):
    """A cover within the float32 rank spacing of 0 or 1 carries no score.

    The sampler compares float32 ranks with the float32 cover, so a float64
    cover of ``1 - 1e-12`` is overcast in every draw, as is the float32
    neighbour of 1; a cover below the rank spacing is cloudy only when the
    rank is exactly 0. A score for such a layer would not average to zero.
    """
    was = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", x64)
    try:
        dtype = jnp.float64 if x64 else jnp.float32
        near_one = 1.0 - 1e-12 if x64 else np.float32(1.0) - np.float32(2.0 ** -24)
        cf = jnp.asarray([[0.5], [near_one], [0.4], [1e-9], [0.3]], dtype=dtype)
        assert float(cf[1, 0]) < 1.0 and float(cf[3, 0]) > 0.0
        masks = generate_subcolumns_batch(
            cf, jnp.ones_like(cf) * 100.0, n_subcols=4096,
            overlap="maximum_random",
            keys=jax.random.split(jax.random.PRNGKey(3), 1))
        assert bool(np.asarray(masks[1]).all())
        score = np.asarray(jax.grad(
            lambda c: jnp.sum(maximum_random_log_probability(c, masks)))(cf))
        assert score[1, 0] == 0.0 and score[3, 0] == 0.0
        assert np.all(score[[0, 2, 4], 0] != 0.0)
    finally:
        jax.config.update("jax_enable_x64", was)


def test_opt_in_requires_both_library_score_arguments(monkeypatch):
    from jcm.physics.radiation import rrtmgp as radiation

    monkeypatch.setattr(radiation, "_ensure_rrtmgp", lambda: None)

    class MissingScoreAPI:
        def compute_heating_rate_zc(self, **kwargs):
            return kwargs

    monkeypatch.setattr(radiation, "RRTMGP", MissingScoreAPI)
    # A library older than the requirement (a stale checkout on PYTHONPATH)
    # still builds the default term; only the option is refused.
    assert not radiation.RRTMGPRadiation()._mcica_score_gradient
    with pytest.raises(RuntimeError, match="jax-rrtmgp>=0.9.0"):
        radiation.RRTMGPRadiation(mcica_score_gradient=True)

    class PartialScoreAPI:
        def compute_heating_rate_zc(self, *, cloud_log_probability_lw_per_gpt=None):
            return cloud_log_probability_lw_per_gpt

    monkeypatch.setattr(radiation, "RRTMGP", PartialScoreAPI)
    with pytest.raises(RuntimeError, match="jax-rrtmgp>=0.9.0"):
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


def test_unsupported_settings_are_rejected_when_the_term_is_built():
    from jcm.physics.radiation.radiation_types import RadiationParameters
    from jcm.physics.radiation.rrtmgp import RRTMGPRadiation

    assert RRTMGPRadiation(mcica_score_gradient=True)._mcica_score_gradient
    for kwargs, named in (
            (dict(gas_optics_mode="per_gpt"), "gas_optics_mode='all_gpts'"),
            (dict(use_scan=False, gpt_chunk=1), "use_scan=True"),
            (dict(gpt_chunk=1), "gpt_chunk > 1")):
        with pytest.raises(ValueError, match=named):
            RRTMGPRadiation(mcica_score_gradient=True, **kwargs)
    for overlap in (0, 2):
        with pytest.raises(ValueError, match="maximum_random"):
            RRTMGPRadiation(
                mcica_score_gradient=True,
                params=RadiationParameters.default(cloud_overlap=overlap))
    with pytest.warns(UserWarning, match="compute_cre=False"):
        RRTMGPRadiation(mcica_score_gradient=True, compute_cre=False)


@pytest.mark.slow
def test_enabled_term_recovers_the_response_to_cloud_cover():
    """The option through ``RRTMGPRadiation``: sign and size of d(flux)/d(cover).

    32 identical sunlit columns with a different cover in each layer are 32
    independent draws of every g-point's subcolumn. Scaling the cover with
    the grid-mean condensate fixed, the finite difference of the mean fluxes
    is the response of the expectation: more reflected shortwave, less
    outgoing longwave. The pathwise derivative has the opposite sign in both
    (only the dilution of the in-cloud water); with the score it has the
    sign and, within the sampling noise of 32 columns, the size of the finite
    difference. Forward values are identical with and without the option.
    """
    from flax import nnx
    from jcm.physics.radiation.rrtmgp import RRTMGPRadiation
    from jcm.physics.radiation.rrtmgp_test import _RRTMGPTermFixture

    class Fixture(_RRTMGPTermFixture):
        NLEV = 8
        NCOLS = 32
        COMPUTE_CRE = True

    fixture = Fixture()
    base, state, diag, forcing = fixture._term_and_inputs()
    diag, state = fixture._seed_aerosol_and_cloud(diag, state)
    cover = jnp.broadcast_to(
        jnp.linspace(0.25, 0.65, Fixture.NLEV)[:, None],
        (Fixture.NLEV, Fixture.NCOLS))

    def mean_fluxes(score):
        term = RRTMGPRadiation(params=base.params.get_value(), compute_cre=True,
                               mcica_score_gradient=score)
        # Every column at local noon on the equator: identical and sunlit.
        term._lats = nnx.Variable(jnp.zeros(Fixture.NCOLS))
        term._lons = nnx.Variable(jnp.zeros(Fixture.NCOLS))

        def fn(scale):
            clouds = diag["clouds"].copy(cloud_fraction=cover * scale)
            rad = term(state, {**diag, "clouds": clouds}, forcing, None)[1]["radiation"]
            return jnp.stack([jnp.mean(rad.toa_sw_up), jnp.mean(rad.toa_lw_up)])
        return fn

    one = jnp.float32(1.0)
    tangent = lambda fn: jax.jit(  # noqa: E731
        lambda a: jax.jvp(fn, (a,), (jnp.ones_like(a),)))(one)
    value_on, with_score = tangent(mean_fluxes(True))
    value_off, pathwise = tangent(mean_fluxes(False))
    np.testing.assert_array_equal(np.asarray(value_on), np.asarray(value_off))

    forward = jax.jit(mean_fluxes(False))
    h = 0.1
    finite_difference = np.asarray((forward(one + h) - forward(one - h)) / (2 * h))
    assert finite_difference[0] > 100.0 and finite_difference[1] < -10.0

    ratio = np.asarray(with_score) / finite_difference
    assert np.all((ratio > 0.6) & (ratio < 1.6)), (with_score, finite_difference)
    assert np.all(np.asarray(pathwise) * finite_difference < 0.0), (
        pathwise, finite_difference)


def test_visible_gradient_width_default_and_validation():
    from jcm.physics.radiation.rrtmgp import RRTMGPRadiation

    term = RRTMGPRadiation(mcica_score_gradient=True)
    assert term._visible_cover_gradient_width == 0.05
    for width in (0, -0.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="finite and positive"):
            RRTMGPRadiation(mcica_score_gradient=True, visible_cover_gradient_width=width)


def test_visible_gradient_matches_expected_smooth_cover():
    """Integrate all eight outcomes of three independent one-layer draws."""
    masks = patterns(3)[:, :, 0].T

    def trial(x, mask):
        cover, path = x
        logp = maximum_random_log_probability(cover.reshape(1, 1), mask[None, :, None])
        tau = jnp.where(mask[:, None], path / cover, 0.0)
        return (tau > 0.3).mean() + visible_tangent(tau, logp, 0.3, 0.05)[0]

    def expected(x):
        cover, path = x
        cloudy = jax.nn.sigmoid((path / cover - 0.3) / 0.05)
        return cover * cloudy + (1 - cover) * jax.nn.sigmoid(-6.0)

    draws = jax.vmap(trial, in_axes=(None, 0))
    for cover, path in [(0.3, 0.09), (0.7, 0.14), (0.49, 0.6), (0.1, 0.01)]:
        x = jnp.array([cover, path])
        prob = jnp.prod(jnp.where(masks, cover, 1 - cover), axis=1)
        estimate = prob @ jax.jacfwd(draws)(x, masks)
        np.testing.assert_allclose(estimate, jax.grad(expected)(x), atol=2e-6)
        hard = (jnp.where(masks, x[1] / x[0], 0.0) > 0.3).mean(axis=1)
        np.testing.assert_array_equal(draws(x, masks), hard)


@pytest.mark.slow
def test_visible_gradient_through_radiation_term():
    from flax import nnx
    from jcm.physics.radiation.rrtmgp import RRTMGPRadiation
    from jcm.physics.radiation.rrtmgp_test import _RRTMGPTermFixture

    class Fixture(_RRTMGPTermFixture):
        NLEV = 8
        NCOLS = 8
        COMPUTE_CRE = True

    fixture = Fixture()
    base, state, diag, forcing = fixture._term_and_inputs()
    diag, state = fixture._seed_aerosol_and_cloud(diag, state)
    cover = jnp.linspace(0.25, 0.65, Fixture.NLEV)[:, None] * jnp.ones(Fixture.NCOLS)

    def evaluate(**kwargs):
        term = RRTMGPRadiation(
            params=base.params.get_value(), compute_cre=True,
            **kwargs)
        term._lats = nnx.Variable(jnp.zeros(Fixture.NCOLS))
        term._lons = nnx.Variable(jnp.zeros(Fixture.NCOLS))

        def diagnostic(scale):
            clouds = diag["clouds"].copy(cloud_fraction=cover * scale)
            rad = term(state, {**diag, "clouds": clouds}, forcing, None)[1]["radiation"]
            return rad.total_cloud_cover_tau

        one = jnp.float32(1.0)
        return jax.jvp(jax.jit(diagnostic), (one,), (one,))

    original, disabled = evaluate()
    flux_only, opted_out = evaluate(mcica_score_gradient=True, visible_cover_gradient_width=None)
    visible, enabled = evaluate(mcica_score_gradient=True)
    np.testing.assert_array_equal(original, flux_only)
    np.testing.assert_array_equal(opted_out, 0.0)
    np.testing.assert_array_equal(original, visible)
    np.testing.assert_array_equal(disabled, 0.0)
    assert np.all(np.isfinite(enabled)) and np.any(enabled != 0.0)
