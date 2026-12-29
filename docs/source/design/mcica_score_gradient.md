# The McICA score gradient: fluxes that respond to cloud cover

`RRTMGPRadiation(mcica_score_gradient=True)` makes the derivative of the
radiative fluxes with respect to cloud cover an estimate of the derivative of
the flux *expected over cloud draws*. It adds a likelihood-ratio (score) term
to the pathwise derivative, changes no forward value, and is off by default.
This page says what the estimator is, what it covers, how to switch it on and
what has been measured.

## What the pathwise derivative leaves out

McICA represents a partly cloudy layer by binary subcolumns: each g-point sees
the layer either cloudy, with the in-cloud condensate, or clear
(`jcm/physics/radiation/mcica.py`). The cloudy-or-clear decision is a
comparison of a random rank with the cover, and a comparison has no
derivative. What automatic differentiation does see is the in-cloud
condensate, the grid-mean condensate divided by the cover. So the pathwise
derivative of a flux with respect to cover contains the dilution of the
cloud and nothing of its becoming more likely: more cover gives *less*
reflected shortwave and *more* outgoing longwave, the opposite of the
response of the model. A calibration or a sensitivity study that reaches a
flux through cloud cover follows a gradient of the wrong sign.

## The estimator

For a cloud pattern `m` drawn with probability `p(m; c)` from the layer covers
`c`, and a spectral flux `F(m; c)`,

```text
d E[F] / dc  =  E[ dF/dc  +  (F - B) d log p(m; c) / dc ]
```

for any `B` that does not depend on the draw. The first term is the pathwise
derivative; the second is what the option adds.

- **The log-probability is the sampler's own law.**
  `mcica.py::maximum_random_log_probability` scans the masks the way the
  maximum-random sampler draws them (`generate_subcolumns_batch`, ECHAM's
  `mo_cld_sampling.f90::sample_cld_state` rule): the rank of a subcolumn is
  uniform on an interval fixed by the decisions below it, a cloudy layer keeps
  the part under its cover, and a clear layer keeps the rest and redraws for
  the next layer. The pattern's probability is the product of the kept
  fractions. Independent per-layer probabilities would be the law of a
  different overlap.
- **The score is applied to each g-point before the spectral sum.** Every
  g-point has its own subcolumn, so each g-point's flux is multiplied by its
  own pattern's score. A broadband flux times the sum of all scores would have
  the same expectation and far more noise.
- **The clear-sky flux of the same g-point is the baseline `B`.** It does not
  depend on the cloud draw, and subtracting it removes the part of the flux
  that carries no information about cloud. Clear-sky outputs themselves get
  no score term. With `compute_cre=False` there is no clear-sky solve and the
  baseline is zero: the estimator is still unbiased and is several times
  noisier (for the outgoing longwave, a flux of about 240 W m⁻² is weighted
  in place of a cloud effect of about 30), and the term warns when built.
- **Values are unchanged.** The term added to a flux is
  `stop_gradient(F - B) * (log p - stop_gradient(log p))`, which is zero in
  value.

The library half lives in `jax-rrtmgp` (`rrtmgp/rte/two_stream.py::
_cloud_score_fluxes`, reached through the `cloud_log_probability_{lw,sw}_per_gpt`
arguments of `RRTMGP.compute_heating_rate_zc`); jcm computes the
log-probabilities and passes them.

## The edge of the support

A layer whose cover the sampler cannot tell from 0 or 1 is held constant in
the score. The sampler compares float32 ranks, spaced `2**-23`, with the
cover cast to float32, so a cover of exactly 0 or 1, one below that spacing,
or one within it of 1 (on a float64 host, any cover that rounds to 1 in
float32) has the same mask in every draw. The samples then say nothing about
a change of that cover, and the logarithm of the clipped rank interval would
return a large slope in its place whose mean over draws is not zero.
Genuinely clear cells pass no cover tangent to the radiation in any case; the
cells this matters for are covered-but-empty and overcast ones.

The consequence is a stated limit: the response of the expected flux to cloud
*appearing* in a clear layer, or a gap *opening* in an overcast one, is not in
the gradient. An overcast layer keeps its pathwise (dilution) derivative.

## Scope

- **Maximum-random overlap only** (jcm's default and ECHAM's rule). The
  log-probability is that rule's; the term raises under another.
- **The column-minor solve only** (`gas_optics_mode="all_gpts"`,
  `use_scan=True` and `gpt_chunk > 1`, the defaults; on CPU, an unsharded
  column axis), because only that solve exposes per-g-point fluxes ahead of
  the spectral sum. The term raises otherwise: when it is built for the
  solver options and the overlap rule, at the first radiation call for a
  sharded CPU column axis.
- **First order only.** Differentiating the estimator again does not give the
  second derivative of the expectation.
- **It is a sampling estimator.** The weights scale like one over the cover,
  so layers of small cover are the noisy ones. Average over columns, seeds or
  steps (steps only when each draws fresh masks, `mcica_freeze_step = 0`),
  and compare against finite differences that are themselves averaged over
  draws. A nonlinear loss of a noisy flux does not in general give an
  unbiased derivative of the expected loss.
- **Hours to a day, not a week.** The sampling noise of the score enters the
  heating rates, so in a multi-day rollout it feeds the growth of the state
  tangent (measured below).
- **Equal covers in adjacent layers** are a kink of the expectation itself
  (the order of the covers changes which layer truncates the rank). There
  the derivative along an equal change of both covers is exact; how it is
  divided between the two layers is the tie convention of `min`/`max`, not
  either one-sided derivative.
- **The other half of #1093 is untouched**: the library's cloud-presence gate
  has zero slope at zero path, so a covered-but-empty cell still passes no
  flux derivative with respect to its condensate.

## Switching it on

The library half is the pair of pattern log-probability arguments of
`compute_heating_rate_zc` in `jax-rrtmgp` 0.9.0, which is jcm's minimum
version. Construction of the term with the option raises on an older library
(a stale checkout ahead of the installed release on `PYTHONPATH`), naming the
version to install.

On a preset built from a term list (`t63-echam-2m`, `t63-echam-rrtmgp`):

```bash
python -m jcm.main +configuration=t63-echam-2m \
    physics.terms.rrtmgp_radiation.mcica_score_gradient=true
```

On a preset built by the `echam_physics` factory (`t63-echam-jam`):

```bash
python -m jcm.main +configuration=t63-echam-jam \
    physics.radiation_mcica_score_gradient=true
```

In Python it is `RRTMGPRadiation(mcica_score_gradient=True)` or
`echam_physics(radiation_mcica_score_gradient=True)`.

## Optional gradient for optically thick cloud cover

The radiation score alone leaves the derivative of `total_cloud_cover_tau`
at zero. To differentiate this diagnostic, set a positive sigmoid scale in
optical-depth units. For example, on the ECHAM two-moment preset use

```bash
python -m jcm.main +configuration=t63-echam-2m \
    physics.terms.rrtmgp_radiation.mcica_score_gradient=true \
    physics.terms.rrtmgp_radiation.visible_cover_gradient_width=0.05
```

The equivalent Python options are `RRTMGPRadiation(mcica_score_gradient=True,
visible_cover_gradient_width=0.05)`. The width defaults to `None` (disabled).
Read `total_cloud_cover_tau` directly in the loss to use its gradient.

The forward value still counts sampled subcolumns with optical depth above
`tau_threshold`. For the derivative, each draw contributes the derivative
of `sigmoid((tau - tau_threshold) / width)` with its mask held fixed, plus
a score term for how the probability of that mask changes. Subtracting
the mean sigmoid of the other draws in the column reduces sampling noise
without changing the expected score. Both terms reuse the radiation masks.

This estimates a first derivative of **expected smoothed cover**. A smaller
width sharpens the transition and can concentrate sensitivity in a few
draws. Finite differences of a single hard-threshold realization can
disagree with this estimate. The width leaves the flux estimator and
the physical optical-depth threshold unchanged.

## What has been measured

**The law and the estimator, by enumeration and by frequency.** Over every
mask of three- and four-layer columns the probabilities sum to one and match
hand-computed values, and the estimator's derivative equals that of the
enumerated expectation, also for the interior layers of a column that has a
layer on the edge of the support. Over 200 000 draws of five-layer columns
(one with a clear and an overcast layer, one with two equal adjacent covers)
the sampler's pattern frequencies match the law to sampling noise and the
score averages to zero in every layer (`mcica_score_gradient_test.py`). In a
separate check, for covers `[0.5, 0.3, 0.6, 0.2]` with a flux that dilutes with
cover the estimator gave `[0.0816, 0.1250, 0.3333, 0.1600]` against a central
difference of the enumerated expectation of `[0.0815, 0.1251, 0.3334,
0.1600]`, where the pathwise derivative alone is `[-0.204, -0.375, -0.667,
-0.640]`.

**Through the radiation term.** 32 identical sunlit columns of eight layers,
covers from 0.25 to 0.65, cover scaled with the grid-mean condensate fixed
(`mcica_score_gradient_test.py::
test_enabled_term_recovers_the_response_to_cloud_cover`):

| mean TOA flux | finite difference | pathwise | with the score |
|---|---|---|---|
| reflected shortwave (W m⁻²) | +457 | −40 | +432 |
| outgoing longwave (W m⁻²) | −62 | +1.0 | −60 |

**An isolated solve on model columns.** 128 cloud draws over 128 cloudy
T63L47 columns and six coefficients of the cloud scheme: the cosine between
the mean derivative and a 10 % finite difference is −0.995 (reflected
shortwave) and −0.978 (outgoing longwave) for the pathwise derivative and
0.9995 and 0.9986 with the score, at bit-identical fluxes.

**In the model, over the first hours.** `t63-echam-2m` from a January state,
the sensitivity check of [](multi_step_differentiation.md): response of global
means to a fractional change of the Sundqvist critical relative humidity
`crt`, tangent against an eight-member finite-difference ensemble.

| after 1 h | finite difference | pathwise | with the score |
|---|---|---|---|
| TOA net shortwave (W m⁻²) | +9.99 | −6.02 | +9.13 |
| outgoing longwave (W m⁻²) | +3.36 | −1.39 | +3.19 |

The ratios after two hours are 0.92 and 0.95. Without the hold at the edge of
the support the same tangents are 0.57 and 0.55 of the finite difference.

**In the model, over days.** The same check over a week (median of six
tangents, six-member finite-difference ensemble; the TOA net shortwave
response is +16.7, +18.0, +18.5 and +19.8 W m⁻² at days 1, 3, 5 and 7):

| tangent / finite difference | day 1 | day 3 | day 5 | day 7 |
|---|---|---|---|---|
| TOA net shortwave, pathwise | −0.25 | −0.58 | −1.73 | 0.00 |
| TOA net shortwave, with the score | 0.53 | −0.40 | −2.63 | −1.42 |
| cloud cover, pathwise | 0.74 | 0.72 | 0.77 | 1.30 |
| cloud cover, with the score | 0.78 | 0.67 | 0.27 | 1.85 |
| liquid water path, pathwise | 1.13 | 1.37 | 0.63 | 1.10 |
| liquid water path, with the score | 1.12 | 0.82 | 0.21 | 3.14 |

After one day the shortwave tangent has the right sign and about half the
size of the response (five of the six members between 8.3 and 13.0 W m⁻²).
Beyond a day it does not: single members reach hundreds of W m⁻² with either
setting, which is the growth of the state tangent rather than the radiation.
The score term adds to that growth, because its per-column sampling noise
enters the heating rates and from there the state: the state tangent has
grown 24, 216 and 472 times by days 3, 5 and 7 with the score, against 5, 27
and 40 without, and the cloud-cover and liquid-water-path tangents, which the
pathwise derivative tracks over the week, lose their agreement after day 3.

So the option is for horizons of hours to a day: a flux objective of a single
radiation call or a short rollout, averaged over many columns. For a
multi-day objective that does not need the flux response to cover, leave it
off.

## References

- Pincus, R., Barker, H. W., and Morcrette, J.-J. (2003): A fast, flexible,
  approximate technique for computing radiative transfer in inhomogeneous
  cloud fields. *J. Geophys. Res.*, 108, 4376.
- Räisänen, P., Barker, H. W., Khairoutdinov, M., Li, J., and Randall, D. A.
  (2004): Stochastic generation of subgrid-scale cloudy columns for
  large-scale models. *Q. J. R. Meteorol. Soc.*, 130, 2047–2067.
- Williams, R. J. (1992): Simple statistical gradient-following algorithms for
  connectionist reinforcement learning. *Machine Learning*, 8, 229–256 (the
  likelihood-ratio estimator and its baseline).
