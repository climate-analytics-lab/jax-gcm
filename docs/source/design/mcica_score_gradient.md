# Experimental McICA cloud-sampling gradients

`RRTMGPRadiation(mcica_score_gradient=True)` adds the missing cloud-occurrence
sensitivity of maximum-random McICA to the ordinary pathwise radiation
derivative. The option is **off by default** and changes derivatives, not the
hard cloud masks or the forward cloud-physics equations.

## Why a sampling derivative is needed

McICA uses binary subcolumns to sample partially cloudy layers. The ordinary
pathwise derivative treats the sampled cloudy/clear decisions as constants,
while still differentiating in-cloud condensate dilution. This can produce a
radiation sensitivity with the opposite sign to the cloud-draw-averaged finite
difference: more cloud area dilutes condensate in the realized cloudy area,
but the derivative misses the increased probability of a cloudy draw.

For a cloud pattern `m` with probability `p_theta(m)` and spectral flux
`F_theta(m)`, the first derivative of the expected flux is

```text
d E[F] / d theta = E[d F / d theta + (F - B) d log p_theta(m) / d theta].
```

`B` is the corresponding clear-sky spectral flux, independent of the cloud
draw. JCM computes the joint probability of each maximum-random subcolumn
using the conditional interval of its retained uniform rank, scanning from
the surface upward. Clear layers reset the conditional rank. Using only
independent layer Bernoulli probabilities would give the wrong overlap law.

The companion library patch adds the score term **before the spectral sum**,
using a clear-sky control variate separately at each g-point. Multiplying a
broadband flux by the sum of all g-point scores would have much higher noise.
No additional radiative-transfer solves are performed; the extra probability
scan, intermediate arrays and AD work have not been independently benchmarked.

## Dependency and activation

The released `jax-rrtmgp==0.8.0` does not implement the score API. The complete
companion change, including library unit tests, is temporarily distributed as
`tools/patches/jax-rrtmgp-mcica-score-gradient.patch`. It is based on library
commit `ac5f2dd4837ce0dbcc74bd496fb7e3d91ee6b651` (v0.8.0).

Apply it to a separate checkout before enabling the option:

```bash
git clone https://github.com/climate-analytics-lab/jax-rrtmgp.git /tmp/jax-rrtmgp-score
git -C /tmp/jax-rrtmgp-score checkout ac5f2dd4837ce0dbcc74bd496fb7e3d91ee6b651
# Run from the root of this JCM checkout:
git -C /tmp/jax-rrtmgp-score apply "$PWD/tools/patches/jax-rrtmgp-mcica-score-gradient.patch"
python -m pip install -e /tmp/jax-rrtmgp-score
JAX_PLATFORMS=cpu python -m pytest /tmp/jax-rrtmgp-score/rrtmgp/rte/cloud_score_test.py
```

Then append this override to an existing ECHAM-2M/T63/RRTMGP configuration:

```text
++physics.terms.rrtmgp_radiation.mcica_score_gradient=true
```

The constructor fails with application instructions when this is enabled with
a library lacking either the LW or SW argument. The default option remains
compatible with released dependencies. Only **maximum-random overlap and the
column-minor solver** are supported; incompatible solve paths fail explicitly.
The companion patch needs its own upstream review and release before this
feature can be considered ready for general use.

## Validation and limits

Analytical checks enumerate small columns to verify the overlap probabilities,
normalization, expected first derivatives and boundary finiteness. Library
checks cover a single-layer sign reversal, unchanged forward flux values,
clear-sky/aerosol-free control variates, and spectral padding.

At the original experimental JCM base `a43a1a5de950648a7e1d7ec4d0b1b671ce4f81b5`,
isolated RRTMGP tests used 128 cloud draws, 128 actual cloudy T63/L47 columns,
and six cloud-equation coefficients. Cosines between mean AD sensitivity
vectors and 10% finite differences were:

| TOA field | Ordinary pathwise AD | With score contribution |
| --- | ---: | ---: |
| Reflected shortwave (`rsut`) | -0.9946 | 0.9995 |
| Outgoing longwave (`rlut`) | -0.9777 | 0.9986 |

The isolated forward fluxes were bit identical. A full one-hour test used
ECHAM-2M, T63/L47, 12-minute timesteps, RRTMGP, and **five uninterrupted model
steps**. A broader seasonal-start pilot gave mean radiation sensitivity
cosines of approximately 0.925 (SW) and 0.863 (LW), versus -0.958 and -0.901
without the correction. A three-update four-field proxy fit reduced its
held-out squared loss by 6.23%; the LW component nevertheless worsened 35.4%.
That proxy is **not the monthly AtmosphereBench headline score**, and its
midnight-only initial times do not resolve the daily solar cycle. These
historical integration measurements are not a rerun on every newer `dev`
commit; the source-level unit checks accompany the rebased PR.

Important boundaries of the result:

- This estimates an **expectation over cloud draws**, not the exact local
  derivative of a fixed hard-mask realization. Compare seed-averaged
  sensitivities against finite differences at resolvable perturbation sizes.
- Finite gradients do not imply a useful climate-calibration direction.
  Precipitation and column-water sensitivities were not repaired by this fix.
- Six-hour trajectories remained finite but had badly amplified tangents and
  failed to yield held-out improvement. Long-horizon calibration is unresolved.
- The construction is **first order only**. Automatically differentiating it
  again does not provide an unbiased Hessian of the expected flux.
- A nonlinear loss applied to noisy fluxes and gradients need not yield an
  unbiased derivative of the expected loss. Validate the actual update with
  ordinary simulations.
- Conditional probabilities are clipped only to keep impossible-pattern
  arithmetic finite. Boundary finiteness is tested; this is not a claim of
  unbiased derivatives for support-changing perturbations at exactly zero or
  one cloud fraction, or at equal-fraction ordering kinks.
- The isolated solver preserves forward values exactly; a differently compiled
  full model can still exhibit floating-point trajectory differences.
