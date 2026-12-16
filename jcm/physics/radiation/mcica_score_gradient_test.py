"""The maximum-random score gradient: pattern probabilities and the enabled path.

The probability law is checked by enumeration on small columns (every mask of
3 or 4 layers), which also gives the exact derivative of an expectation to
hold the likelihood-ratio estimator against, and by frequency against the
sampler. Two term-level tests drive the option through ``RRTMGPRadiation``:
one checks what jcm passes to the library and runs with any ``jax-rrtmgp``,
the other compares the resulting gradient with a finite difference and needs
a ``jax-rrtmgp`` that accepts the pattern log-probabilities.
"""

import inspect
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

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


# The library output the term reads its TOA outgoing longwave flux from.
_TOA_LW = "toa_lw_flux_outgoing_2d_xy"


def _recording_library(record):
    """Patch the library call to accept, record and drop the score arguments.

    The installed ``jax-rrtmgp`` then solves as it always does, so the jcm
    side of the option (the probe, the checks, the log-probabilities it
    passes) runs against any library version. ``record`` receives the static
    facts of each call; the returned TOA longwave flux gains
    ``s - stop_gradient(s)`` with ``s`` the sum of the log-probabilities, so
    a derivative shows that they reach the call as functions of the cover.
    """
    from unittest import mock

    from jcm.physics.radiation import rrtmgp as radiation

    radiation._ensure_rrtmgp()
    solve = radiation.RRTMGP.compute_heating_rate_zc

    def compute_heating_rate_zc(
            self, *args, cloud_log_probability_lw_per_gpt=None,
            cloud_log_probability_sw_per_gpt=None, **kwargs):
        out = dict(solve(self, *args, **kwargs))
        logp = (cloud_log_probability_lw_per_gpt, cloud_log_probability_sw_per_gpt)
        record.append(dict(
            logp_shapes=tuple(None if x is None else x.shape for x in logp),
            mask_shapes=(kwargs["cloud_mask_lw_per_gpt"].shape,
                         kwargs["cloud_mask_sw_per_gpt"].shape)))
        if logp[0] is not None:
            s = jnp.sum(logp[0]) + jnp.sum(logp[1])
            out[_TOA_LW] = out[_TOA_LW] + (
                s - jax.lax.stop_gradient(s)).astype(out[_TOA_LW].dtype)
        return out

    return mock.patch.object(
        radiation.RRTMGP, "compute_heating_rate_zc", compute_heating_rate_zc)


def test_unsupported_settings_are_rejected_when_the_term_is_built():
    from jcm.physics.radiation.radiation_types import RadiationParameters
    from jcm.physics.radiation.rrtmgp import RRTMGPRadiation

    with _recording_library([]):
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
def test_term_passes_each_spectrum_its_own_log_probabilities():
    """The jcm side of the enabled option, against the installed library.

    With the option on, the column-minor call receives one log-probability
    per g-point and column for each spectrum, shaped like that spectrum's
    masks, and they depend on the cover; with it off it receives none.
    Forward values are the same either way.
    """
    from jcm.physics.radiation.rrtmgp import RRTMGPRadiation
    from jcm.physics.radiation.rrtmgp_test import _RRTMGPTermFixture

    class Fixture(_RRTMGPTermFixture):
        COMPUTE_CRE = True

    fixture = Fixture()
    base, state, diag, forcing = fixture._term_and_inputs()
    diag, state = fixture._seed_aerosol_and_cloud(diag, state)
    cover = jnp.broadcast_to(
        jnp.linspace(0.25, 0.65, Fixture.NLEV)[:, None],
        (Fixture.NLEV, Fixture.NCOLS))

    def tangent(score, record):
        with _recording_library(record):
            term = RRTMGPRadiation(params=base.params.get_value(),
                                   compute_cre=True, mcica_score_gradient=score)
            term._lats, term._lons = base._lats, base._lons

            def fn(scale):
                clouds = diag["clouds"].copy(cloud_fraction=cover * scale)
                rad = term(state, {**diag, "clouds": clouds}, forcing, None)[1]
                return jnp.mean(rad["radiation"].toa_lw_up)
            return jax.jvp(fn, (jnp.float32(1.0),), (jnp.float32(1.0),))

    calls_on, calls_off = [], []
    value_on, tangent_on = tangent(True, calls_on)
    value_off, tangent_off = tangent(False, calls_off)
    assert calls_on and calls_off
    for call in calls_on:
        mask_lw, mask_sw = call["mask_shapes"]
        # Masks are (nlev, n_gpt, ncols); the two spectra differ in n_gpt,
        # so a swapped pairing cannot pass.
        assert mask_lw[1] != mask_sw[1]
        assert call["logp_shapes"] == (mask_lw[1:], mask_sw[1:])
    assert all(call["logp_shapes"] == (None, None) for call in calls_off)
    assert float(value_on) == float(value_off)
    assert np.isfinite(float(tangent_on))
    assert abs(float(tangent_on) - float(tangent_off)) > 1.0


def _library_has_score_api():
    from jcm.physics.radiation import rrtmgp as radiation

    radiation._ensure_rrtmgp()
    method = getattr(radiation.RRTMGP, "compute_heating_rate_zc", None)
    return method is not None and {
        "cloud_log_probability_lw_per_gpt", "cloud_log_probability_sw_per_gpt",
    } <= set(inspect.signature(method).parameters)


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
    if not _library_has_score_api():
        pytest.skip("the installed jax-rrtmgp does not accept the cloud-pattern "
                    "log-probabilities this option passes")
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
