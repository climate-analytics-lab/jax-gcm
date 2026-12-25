# Derivatives that stay finite

A gradient through a day of ECHAM physics is a product of several hundred
thousand local derivatives per column. One `inf` or `nan` among them makes the
whole gradient `nan`, in forward and reverse mode alike, and it does so from
the first step. This page describes how the code keeps every local derivative
finite at the states the model actually visits. It is the companion of
[](surrogate_gradients.md), which deals with derivatives that are finite but
uninformative; `JAX_gotchas.md` is the short how-to for someone writing a
scheme.

## The failure

The forward code of a column scheme is full of quantities that are
legitimately zero or vanishingly small: the mass of an aerosol mode nothing has
been emitted into, the cloud water of a clear cell, the flux below a
precipitating layer that has evaporated, the kinetic energy of a laminar layer,
the wind of a calm column. Fortran guards them with a floor or a mask, and the
ported value is correct. The derivative is a separate matter, for three
reasons.

1. **AD differentiates the branch a mask discards.** `jnp.where`, `jnp.clip`
   and `jnp.maximum` select a value; the derivative of the unselected
   expression is still formed and multiplied by zero. If it is infinite, the
   product is `nan`.
2. **Float32 has a narrow range for intermediate products.** Production runs
   in float32, whose normal range is `1.2e-38` to `3.4e38`. A derivative can
   leave it where the value does not.
3. **An intensive property of an empty reservoir has an enormous, meaningless
   derivative.** The hygroscopicity of a mode holding `1e-28 kg/kg` of aerosol
   is a ratio of two tiny numbers. Its value is an ordinary number; its
   derivative with respect to either is of order `1e28`. Nothing downstream
   depends on it, because everything downstream is weighted by the reservoir,
   but a few multiplications later it has overflowed.

The shapes this takes in code are listed in `JAX_gotchas.md`. Each has a
finite, correct forward value at an ordinary state, which is why none of them
is visible in a forward run or in a gradient test at a comfortable operating
point.

## One division derivative on every supported jax

Before jax 0.12.1 the tangent of `x / y` is formed as `-x · y**-2 · dy`. The
square of `y` leaves float32 for every `|y|` below `2**-63 ≈ 1.08e-19` and
above about `1.8e19`, so a quotient whose own derivative is an ordinary number
differentiates to `inf` there. Mixing ratios, number concentrations and fluxes
of near-empty reservoirs sit far below the first bound in SI units; products
of CGS constants sit far above the second.

jax 0.12.1 forms the same derivative as `(dx − q·dy) / y` with `q = x / y`,
which needs only `1 / y`. `requirements.txt` cannot make that release the
floor, since every Python 3.11 install resolves jax 0.10.2. `import jcm`
therefore registers that rule for the `div` primitive when the installed jax
is older (`jcm/_jax_division_rule.py`). The rule is the exact derivative, not
a surrogate, and leaves values untouched. It applies to every division traced
after the import, which includes the packages the model differentiates
through: the aerosol microphysics cores, the radiation solver and the
satellite simulators.

## Held derivatives: `jcm.guarded_math`

The rule above removes an artefact of how a derivative was written. It does
not, and should not, remove the `1 / y` that is the derivative. For the third
failure the code makes a physical statement instead: **an intensive property of
an empty reservoir is a constant.**

Each function in `jcm.guarded_math` (`clamped_divide`, `masked_divide`,
`guarded_sqrt`, `guarded_hypot`, `guarded_power`, `guarded_log`) takes the
forward guard the scheme already has and one more threshold, `hold`:

- The **value** is the plain floored or masked expression at every argument:
  the same arithmetic on the same numbers, and bit-identical to it evaluated
  on its own. Inside a larger compiled program XLA may fuse the operations
  differently from the unguarded form, which moves a result by a unit or two
  in the last place, as any refactoring of a jitted expression can. Adopting a
  guarded function therefore leaves the validated climate and the reference
  tests against the Fortran where they are. Two schemes turn such a
  last-place difference into a visible one on a small share of columns,
  because they select a branch on a threshold: the Tiedtke-Nordeng plume
  (cloud base, type and top are comparisons) and the aerosol optics table
  lookup (nearest node). A one-ulp change in their input temperature or wet
  radius moves the same outputs by more than adopting the guarded functions
  does; this is the sensitivity of the scheme to rounding, the same one that
  makes two GPU runs of one configuration diverge.
- `guarded_power` without a `floor` is the plain power at every base, a
  negative or subnormal one included: an expression that had no floor gains
  none.
- The **derivative** is the true derivative where the reservoir is above
  `hold`, and exactly zero at and below it.

The singular operation is evaluated on a benign argument wherever the result
is held, so neither AD mode forms the singular derivative at all, and the held
value is computed from `stop_gradient` inputs.

`hold` is chosen per call site from the scheme's own scales: its test for
cloud being present, its minimum droplet number, the optical depth below which
an aerosol layer does nothing. It is a named constant with a unit and a
reason. It is never chosen from the float format, and it is never below the
forward floor, because between the two the value would be floored while its
derivative was not. Two literal thresholds in the wrong order are refused when
the expression is built. A floor that is a tunable parameter (the Tiedtke
minimum mass flux `cmfcmin` beside the plume-flux hold, for instance) can be
set above the hold of its call sites after the fact, so the functions compare
against the larger of the two: the value is the floored expression for every
setting of the floor, and the derivative is held up to it.

In the terms of [](surrogate_gradients.md) this is a surrogate derivative with
an exact value. The surrogate is "the ratio does not respond below `hold`",
and the step in the derivative at `hold` is where the quantity stops
mattering. It is a separate module because the two answer different needs. A
surrogate gradient replaces a derivative that is finite and uninformative
(a plateau, a switch) with an informative one, and its width is a modelling
choice. A held derivative removes one that is unbounded and irrelevant, and
its threshold is a statement about when a reservoir is empty.

### Expressions written for float32, not as the reference writes them

Four expressions are not the reference's formula evaluated term by term,
because that evaluation is wrong in float32 at arguments the model reaches.
Each computes the same quantity.

- **`ham_nucleation._inverse_erf_rational`.** The rational `erf⁻¹` of
  `mo_ham_tools.f90` lines 356-363 subtracts two numbers that agree to `x²`
  relative digits. Evaluated as written in float32, the difference is exactly
  zero for `|x|` below about 5e-4 and gives 9.77e-4 where the root is 8.86e-4
  at `x` = 1e-3. The code evaluates the same quantity without the
  cancellation, accurate to about 1e-7 relative at every `|x| < 1`.
- **Hines `zero_q`.** The `q -> 0` limit lane is taken for `|q| < 1e-30` in
  float64 and for `|q|` below the square root of the dtype's smallest normal
  (about 1.08e-19) in float32, where `q²` leaves the representable range and
  the quotient `1/q²` would overflow.
- **Injection weights.** `gaussian_injection_weights` normalises in the log
  domain, which agrees with the plain Gaussian to rounding and stays accurate
  where the plain sum is a float32 subnormal.
- **Cirrus `XFRZHOM` coefficient `A3`.** `mo_cirrus.f90` writes
  `A3 = 0.001·XWW²·HEAT² / (AVOG·XWA·p·T·CPAIR)` in cgs units. The
  denominator is 1.5e36 to 4e37 over cirrus conditions, one to two decades
  under the float32 maximum: the value is representable, but the tangent of
  the partial product `AVOG·XWA·p·T` (about 1e30 times the relative tangent
  of `p·T`) times `CPAIR` (1e7) leaves the range once a state tangent is
  between one and a hundred times the state, and the quotient rule returns
  NaN for a coefficient of order 1e-15 whose derivative is finite.
  `lohmann_2m.cirrus` folds the constants into one coefficient in double
  precision at import and divides it by `p·T`, which agrees with the
  term-by-term value to 3e-7 relative. A trace of the whole cirrus chain
  (`xfrzmstr`) and of the deposition rate that consumes it, evaluated
  equation by equation in float64 over cirrus conditions, finds no other
  state-dependent intermediate outside 1e-20 to 1e20, apart from the
  cancellation `xmi - xmi0` of a diagnostic the scheme does not use.

One behaviour follows from the guarded functions themselves: `guarded_sqrt`
returns NaN for a NaN argument, so a NaN turbulent kinetic energy reaching the
turbulent updraft of the cloud utilities or Lohmann deposition freezing stays
visible instead of being masked to zero.

## What is not held

- **Limiters and clips with finite derivatives.** A clipped cloud cover has a
  zero derivative on its plateau. That is a question of information, not of
  finiteness, and belongs to the surrogate gradients.
- **Large true slopes above the threshold.** The effective radius of a thin
  but real cloud responds steeply to its water content. That response is kept.
- **Unstable feedbacks between schemes.** A loop whose one-step gain exceeds
  one makes a tangent grow from step to step with every local derivative
  finite. Finite local derivatives are necessary for a usable multi-day
  gradient, not sufficient.
- **The inside of the M7 core.** The `m7-jax` package differentiates its own
  kernels, so the derivatives of its condensation sink, its coagulation
  kernels and its internal quotients are held inside the package, not here.
  The pinned release (0.2.0) does not hold them: on a January state the
  `jam_m7_jax_microphysics` term returns non-finite derivatives in cells whose
  modes are nearly empty, in both modes, with finite values. The adapter in
  `jcm/physics/aerosol/jam/microphysics/m7_jax.py` holds what it diagnoses
  from the core's output (radii, density) but cannot reach inside it. Every
  other term of the `t63-echam-jam` host is finite, and so is this one with
  the upstream change on the path (#1278).
- **The inside of the MAM4 core.** The `mam4-jax` package (pinned 0.5.1)
  likewise differentiates its own size, water-uptake and coagulation code. On
  a cold start of `t63-echam-jam-mam4` the `jam_mam4_jax_microphysics` term
  receives finite tangents and returns non-finite ones in a cell whose modes
  hold next to nothing (masses zero or subnormal, numbers of 1e-22 kg⁻¹ and
  below), first at step 8 of a sea-salt emission tangent; the first
  expression to fail is the transfer fraction of
  `mam4_jax/physics/calcsize.py`, a number-to-volume quotient of a dry volume
  near 1e-45. The adapter now holds a mode's mass and number in both the
  core input and the tendency subtraction when the two phases together
  have at most 1e-24 m³/kg of dry volume or 1e-3 particles/kg. This preserves
  the incoming state derivative. Fixed meteorology keeps both condensing
  gases with the modes. A populated mode can still amplify a perturbation
  through size and water uptake. Six-hour stability remains open (#1279).

## How it is checked

The contract has two halves, and each is checked where it can fail.

**The derivative, at each call site.** Every call site that holds a derivative
has a test beside its scheme that evaluates it at the degenerate argument: the
empty reservoir, the forward floor, a value between the floor and `hold`, and
one above `hold`. The test asserts that the forward and the reverse derivative
are finite there, that the derivative is exactly zero at and below `hold`, and
that the value is the plain expression's. `jcm/guarded_math_test.py` does the
same for the functions themselves, and `jcm/_jax_division_rule_test.py`
differentiates quotients across the float32 range against the analytic
derivative. A comfortable operating point cannot stand in for these: every one
of the expressions concerned has a finite derivative there.

**The derivative, for each term on a fading reservoir.**
`jcm/physics/echam/term_gradients_test.py` differentiates every ECHAM term,
the two-moment scheme and every JAM term, in both modes, while one family of
reservoirs at a time is scaled towards empty: mode masses, mode numbers, gases,
liquid and ice condensate, droplet and crystal numbers, precipitation and
convective fluxes, cover fractions, winds and stresses, turbulent kinetic
energy, sub-grid orography, optical depth, and all of them together. The
factors run from 1e-8 down to exactly zero, which carries each reservoir
through its forward floor and its `hold`. This is the check that a new scheme
or a new call site meets without anyone writing a test for it.

**The value, on the validated climate.** A 30-day January run of the
two-moment host (`t63-echam-2m`) on an A100 is bit-identical to the same run
with the plain floored expressions in place of the guarded functions: none of
its 279 output variables differs at day 5 or at day 30. The modal-aerosol host
(`t63-echam-jam`) is not bit-reproducible on that hardware, so it is compared
with noise twins, runs that differ from the control by one part per million in
gravity. Over 28 global-mean quantity and window pairs (burdens, AOD, liquid
and ice water path, precipitation and TOA fluxes, over days 5 to 10 and over
the 30 days) the guarded run lies outside the largest of three twins in six,
where chance alone gives about seven.

**There is no lint rule against small literals.** A floor such as `1e-30` is
correct forward code, and whether its derivative needs holding depends on what
multiplies it downstream, which a pattern match cannot see. The checks above
are on behaviour instead.

These checks establish that every *local* derivative is finite. Whether their
product over many steps stays finite is a property of the coupled model, set
by the feedbacks named under "What is not held".

## Thresholds in use

One row per distinct reservoir. Each threshold is a named module constant at
the call sites listed, with the unit and reasoning in the comment above it; the
science page of the process states the same values with their reference. An
entry of the form `a / b` is a pair of related thresholds of the same scheme.

| Reservoir | Threshold | Unit | Where it comes from | Used in |
|---|---|---|---|---|
| Aerosol mode volume (optics and kappa quotients) | 1e-18 | m³ kg⁻¹ | about 1.5e-15 kg/kg of material, six orders below a clean-air accumulation mode | JAM microphysics cores (volume-weighted kappa), placeholder kappa, optics |
| Aerosol mode volume (radius, diameter, density) | 1e-24 | m³ kg⁻¹ | about thirty 1.5 nm particles per kg of air (3e-5 cm⁻³), below any nucleation-mode population that takes part in growth or deposition; the radius derivative `r/(3V)` stays under about 2e15, inside float32 | JAM microphysics cores (diagnosed radius and diameter), placeholder dry density |
| Aerosol mode number | 1e-3 | kg⁻¹ | a thousand times M7's existence threshold (`CMIN_AERNL`) | JAM microphysics cores, placeholder |
| k-weighted mode volume | 1e-26 | m³ kg⁻¹ | the volume threshold times the smallest imaginary index (1e-8) | JAM optics |
| Aerosol radius / diameter | 1e-10 | m | M7's existence radius (`CMINRAD`) | JAM optics, AeroCom size cuts |
| Insoluble aerosol wet radius | 1e-9 | m | below the smallest aerosol the HAM modes represent | Lohmann deposition freezing |
| Aerosol or layer optical depth | 1e-8 | 1 | radiatively nothing; the radiation scheme's own lid mask removes far more | JAM optics, MACv2-SP, MACv2 natural, AeroCom diagnostics, cloud optics, grey two-stream, NN emulator |
| Cloud-particle effective radius (layer optical depth) | 1e-6 | m | below the smallest radius the radiation clamps to (2.5 µm) | COSP/CloudSat diagnostics |
| Activating population | 1e-3 | m⁻³ (kg⁻¹) | one particle per 1e3 m³ of air | HAM activation, ARG, wet deposition (nucleation scavenging), HAM freezing |
| ARG population number / 1/S²ₘₐₓ | 1 / 1e-4 | m⁻³ / 1 | one particle per m³ exerts no vapour competition; peak supersaturation of 100 | HAM activation, ARG |
| Updraft-PDF weight | 1e-12 | s m⁻¹ | no bin within 7 sigma of the large-scale updraft | HAM activation |
| In-cloud condensate or precipitation pool | 1e-10 | kg/kg | HAMMOZ `zmin` pool floor | wet deposition, cloud-borne store |
| Precipitation flux (aerosol removal) / scavenging rate | 1e-10 | kg m⁻² s⁻¹ / s⁻¹ | 1e-5 mm/day; a 300-year timescale | wet deposition |
| Cloud-borne partition / sulfate | 1e-9 / 1e-15 | 1 / kg/kg | a billionth of the aerosol in hydrometeors; a trillionth of a clean-air sulfate loading | cloud-borne store, aqueous chemistry |
| Freezing-class mass | 1e-15 | kg/kg | under a thousand particles per m³ | HAM freezing |
| Dust number integral `Σ F/D³` / mean particle volume | 1e-5 / 1e-15 | kg m⁻² s⁻¹ cm⁻³ / cm³ | the integral of 1e-17 kg m⁻² s⁻¹ of 1 µm dust (`D` in cm), far below an emitting source; a 0.1 µm particle | dust emission |
| Liquid condensate | 1e-12 | kg/kg | ECHAM's `cqtmin` | cloud utilities, Lohmann 2M, AeroCom cloud diagnostics |
| In-cloud ice content | 1e-9 | g m⁻³ | `cqtmin` at 1 kg m⁻³ | ECHAM 1M (Levkov ice-to-snow law), cloud optics |
| Ice-radius law base | 1e-9 | 1 | an effective radius under 1 µm | cloud utilities |
| Droplet or crystal number | 1 | m⁻³ (cm⁻³ for KK2000) | less than one particle per cubic metre | cloud utilities, Lohmann 2M, ECHAM 1M (KK2000) |
| Turbulent kinetic energy (turbulent updraft) | 1e-10 | m² s⁻² | ECHAM's `ztkemin` | cloud utilities, Lohmann 2M deposition freezing |
| Falling hydrometeor flux | 1e-9 | kg m⁻² s⁻¹ | the scheme's own minimum flux, 0.03 mm of water per year | cloud utilities, Lohmann 2M precipitation |
| Cloud or precipitation cover | 1e-6 | 1 | one part per million of the grid box | `grid_mean_to_in_cloud`, ECHAM 1M |
| Plume or downdraft mass flux | 1e-8 | kg m⁻² s⁻¹ | 1e-5 of the smallest cloud-base flux; 1e-3 of the ascent test's 1 % | Tiedtke-Nordeng updraft, downdraft, tracer transport |
| Rain flux (convective) | 1e-12 | kg m⁻² s⁻¹ | about 3e-5 mm per year | Tiedtke-Nordeng flux tendencies |
| Sub-cloud mass | 1e-3 | Pa | far below the thinnest layer | Tiedtke-Nordeng flux tendencies |
| Betts-Miller CAPE / column precipitation / reference humidity integral / boundary moistening | 1e-3 / 1e-12 / 1e-9 / 1e-9 | J/kg / kg m⁻² / kg/kg Pa / kg m⁻² | scales below which each ratio's denominator is no signal | Betts-Miller |
| Gravity-wave spectrum variance / heating | 1e-12 | m² s⁻² / W/kg | a millionth of the launch RMS wind; 1e-9 of an upper level's heating | Hines |
| Surface wind (launch direction) | 1e-3 | m s⁻¹ | a millimetre per second, Hines' wind floor | simple gravity-wave drag |
| Surface wind (squared) | 1e-12 | m² s⁻² | a micrometre per second | SPEEDY terms |
| Louis root argument | 1e-30 | 1 | the correction differs from 1 by under 1e-7 | TTE-TKE closure |
| Evaporative demand | 1e-9 | kg m⁻² | a thousandth of a micrometre of water | SLIM land |
| Geopotential difference | 1e-2 | m² s⁻² | a millimetre-thick sigma interval | SPEEDY shortwave |
| Emulator gas / cloud path / droplet enhancement | 1e-12 / 1e-9 / 1e-3 | kg/kg / kg m⁻² / 1 | below the fourth-root features' meaningful range; under RRTMGP's cloud gate | NN radiation emulator |
| Surface downwelling shortwave | 1e-3 | W m⁻² | night | AeroCom diagnostics |

The other turbulent-kinetic-energy roots (the TTE-TKE closure's source update and surface TKE) use `hold = 0`: the derivative is zero only at exactly zero TKE, and a NaN TKE propagates.
