# Derivatives that stay bounded over many steps

A tangent or an adjoint of a model run is the product of the Jacobians of its
steps. The forward model is stable, but that product need not be: the ECHAM
column physics contains closures whose *linearisation* amplifies a
perturbation at every step although the closures themselves are bounded. Left
alone, the tangent of a T63L47 run is a hundred times the finite-amplitude
response after two hours. This page describes
which derivatives the code evaluates differently by default so that a
multi-step derivative stays bounded and close to the finite-amplitude
response, why each one is chosen, and how to get the exact derivative back.

It is the third of three pages on derivatives. [](finite_derivatives.md) keeps
every local derivative finite; [](surrogate_gradients.md) gives a decision that
has a zero or undefined reference derivative the derivative of a smooth
function; this page is about derivatives that are finite and locally correct
and still useless once multiplied together. The tools that measure all of this
are in [](multi_step_differentiation.md).

## The failure

A column scheme diagnoses a coefficient from the state at the start of the
step and applies it over the step: an exchange coefficient from the Richardson
number, a cloud cover from the relative humidity, a cloud top from the parcel
buoyancy. Where the process it controls then changes the very quantity the
coefficient was diagnosed from, the step contains a feedback that is treated
explicitly in time. The nonlinear model tolerates a stiff feedback of this
kind because the coefficient is bounded: a cover lies between 0 and 1, a gate
is open or shut, a diffusivity is limited by its stability function. An
overshoot in one step is caught by the bound in the next.

The linearisation has no bound. Its gain around the loop is the slope of the
coefficient times the response of the process, and where a steep slope meets a
long time step that gain exceeds one in magnitude, usually with a negative
sign: the tangent of the column flips sign and grows every step. The
eigenvalues of the single-step column Jacobian `I + Δt ∂(tendency)/∂(state)`
show it directly. In a January state of `t63-echam-2m` about one column in six
has an eigenvalue of magnitude above 1.5, the largest above 10, while the
forward run from the same state is unremarkable.

This is the classical problem of linearised physics in variational data
assimilation, and the remedy here is the classical one: regularise the
linearisation, not the model. Mahfouf (1999) and Janisková and Lopez (2013)
describe the linearised physics of the ECMWF model, in which the perturbation
of the exchange coefficients is neglected or reduced in vertical diffusion and
the convection and condensation schemes are regularised to keep the tangent
linear model stable; Laroche et al. (2002) trace the same noise in a boundary
layer scheme to the linearisation of the exchange coefficients near neutral
stability with a long time step.

## What the code does

Every item below changes a derivative only. The forward values of the model
are bitwise the same for every setting of every switch, which the tests assert
term by term. Each switch is static configuration (it selects a derivative
rule when the model is traced; it is not a tunable and not a pytree leaf). The
two scales have a setting for the exact derivative. The two Tiedtke switches
default to the reference derivative of the decision and can select a
surrogate instead.

| Scheme | What is differentiated differently | Switch and default | Exact derivative |
|---|---|---|---|
| TTE-TKE vertical diffusion (`vertical_diffusion/tte_tke/vertical_diffusion.py::vertical_diffusion_column`) | The interior closure (buoyancy, shear, Richardson number, mixing length, `km`/`kh`, the conductances and the TKE source step) is differentiated at the frozen trajectory state. | `VDiffParameters.closure_state_derivative_scale = 0.0` | `1.0` |
| Sundqvist cloud cover (`clouds/sundqvist.py::calculate_cloud_fraction`) | The dependence of the cover on humidity, cloud ice, pressure, surface pressure and geopotential (`COVER_DAMPED_STATE_INPUTS`) is weighted by one half. | `CloudParameters.state_derivative_scale = 0.5` | `1.0` |
| Tiedtke-Nordeng updraft (`convection/tiedtke_nordeng/switches.py::ascent_test`) | The buoyancy test that ends the ascent is the reference step, with its zero derivative. | `ConvectionParameters.ascent_buoyancy_width = 0.0` | not applicable: a positive width selects a logistic surrogate |
| Tiedtke-Nordeng cloud base (`tiedtke_nordeng.py::_convection_surrogate`) | The cloud-base level is held fixed in the derivative. | `ConvectionParameters.cloud_base_interpolation = False` | not applicable: `True` selects the interpolating surrogate |

The first two use `jcm.guarded_math.scale_derivative(x, scale)`: the value is
`x` itself, and its derivative is multiplied by `scale` in forward and reverse
mode. A scale of 0 is `stop_gradient`, a scale of 1 returns `x` untouched, so
the exact setting adds nothing to the traced program.

### Vertical diffusion: the closure at the frozen state

The exchange coefficients of the TTE-TKE closure depend on the state through
the Richardson number, and the implicit solve then diffuses that same state.
The derivative of the diffused profile with respect to the coefficients, times
the derivative of the coefficients with respect to the profile, is the loop.
With the scale at 0 the closure sees the interior state (winds, temperature,
humidity, cloud water and ice, TKE and its companions) as constants in the
derivative. Three things stay exact:

- **The implicit solve.** The state is restored before the tridiagonal system
  is built, so the diffusion of a perturbation by the unperturbed coefficients
  is fully differentiated. This is the dominant part of the scheme's response.
- **The surface exchange.** Surface temperature, the ocean current, the
  roughness lengths, the surface wetness and the tile fractions are not
  frozen, so the response of the surface fluxes to an SST or a surface
  parameter is exact.
- **Every parameter.** A closure tunable keeps its one-step derivative; only
  its indirect effect through the next step's coefficients is left out.

What is lost is the change of the diffusivity with the perturbed state, and
with it the memory of the turbulence. The TKE and θv-variance source step
belongs to the closure, so at scale 0 the carried TKE and variance and the
closure diagnostics (Richardson number, boundary-layer height, mixing length,
exchange coefficients) have no derivative with respect to the state: a
sensitivity to the initial TKE is zero, and a closure parameter acts on the
TKE for one step.
An intermediate scale keeps part of it. At 0.5 the column water vapour
response to an SST change is closer to the finite-amplitude one, and the
outgoing longwave response at 12 h has the wrong sign, which is why 0 is the
default.

### Cloud cover: the humidity loop at half gain

The Sundqvist cover is a function of relative humidity, and the two-moment
scheme condenses towards the cover it is handed. Cover up, condensation up,
humidity down, cover down: a negative feedback through the humidity whose
linear gain per 12-minute step is above one wherever the cover ramp is steep.
The same loop exists through temperature (condensation warms, saturation
rises, relative humidity falls) and is weaker.

The code therefore treats the inputs of the cover differently:

- **Temperature keeps its exact derivative.** It is stable on its own, and it
  carries the response of the cover to a warming.
- **Humidity and the pressure fields are weighted by 0.5.** Halving the gain
  of the humidity loop is enough to bound it. Removing it altogether (scale 0)
  is also stable, but then the cover has no response to the moistening that
  accompanies a warming, and its response to SST is too large.
- **The cover parameters keep their direct derivative** for every setting.

The measurements behind this choice are in the table of
[the next section](#how-the-defaults-were-chosen).

### Convection: the cloud-top test and the cloud base

The updraft ends at the first level where the parcel is no longer buoyant.
The reference test is a step in the buoyancy excess; a logistic surrogate of
width 0.01 K gave it a derivative with a peak slope of 25 K⁻¹. Where a shallow
plume tops out on a near-neutral level under an inversion with a sharp drop of
humidity above it, that slope multiplies the whole detrainment profile, and
the single-step column Jacobian has eigenvalues of magnitude 4 to 9. These
columns are few at any instant and move from step to step, and their product
is the growth that sets in after six hours. With the width at 0 the test is
the step, the plume top does not move in the derivative, and every eigenvalue
of magnitude above 1.5 attributable to the convection scheme disappears.

A wider surrogate is not a remedy: at 0.5 K the tangent is bounded as well,
but the column water vapour response to SST falls to about half of the
finite-amplitude one and the longwave response overshoots it by up to three.

The cloud-base interpolation is the same kind of derivative one level lower:
it moves the base between two candidate columns, each with its own closure and
budget, and the difference between the candidates enters the derivative
divided by a small saturation deficit. It is off by default. The other Tiedtke
surrogates ([](surrogate_gradients.md)) stay on: setting the condensate and
mass-flux widths of the ascent test to zero as well leaves the growth
unchanged.

## How the defaults were chosen

All numbers in this section are from `t63-echam-2m` (T63L47, 12-minute step,
float32) started from the January warm state, on one A100. The controls are
those of the sensitivity presets: the cover parameter `crt`, a uniform SST
offset, and the convective conversion rate `cprcon`.

**Where the growth is.** The single-step Jacobian of the physics was formed
for every column and its spectral radius attributed to the term whose removal
brings it below one. Three groups account for the columns above 1.5: the
TTE-TKE closure in the boundary layer (1820 columns, 16 with the closure
frozen), the Tiedtke plumes described above, and the cover-condensation loop
in the two-moment scheme. Replacing the tangent of the dynamical core by the
identity, cutting every carried field between steps, or removing the momentum
inputs of the schemes does not change the growth: it is local to the column
physics.

**What the defaults give.** The sensitivity check
([](multi_step_differentiation.md)) with an 8-member ensemble, finite
differences at `crt` and `cprcon` ±10 % and SST ±1 K. Global-mean response,
tangent divided by ensemble-mean finite difference:

| Control → objective | 6 h | 12 h | 24 h |
|---|---|---|---|
| `crt` → cloud cover | 0.84 | 0.83 | 0.72 |
| `crt` → liquid water path | 1.14 | 1.24 | 1.10 |
| `crt` → TOA net shortwave | −0.11 | −0.42 | −0.17 |
| SST → column water vapour | 0.62 | 0.70 | 0.94 |
| SST → outgoing longwave | 0.87 | 0.52 | 0.88 |
| SST → cloud cover | 2.75 | 1.90 | 1.85 |
| SST → liquid water path | 3.37 | 1.28 | 2.14 |
| SST → precipitation | 0.70 | 0.71 | 0.27 |
| `cprcon` → column water vapour | 1.01 | 1.07 | 1.26 |
| `cprcon` → ice water path | 0.86 | 0.77 | 0.86 |
| `cprcon` → outgoing longwave | 0.73 | 0.64 | 0.70 |

Of the 33 objective and horizon pairs the ensemble resolves, 26 are
informative by the check's definition (right sign, within a factor of two).
The seven that are not are the shortwave response to `crt` at all three
horizons (see [below](#what-is-not-covered)), the cloud cover and liquid water
path response to SST at 6 h, and the liquid water path and precipitation
response to SST at 24 h. The precipitation response to `cprcon` is not
resolved by eight members at any of the three horizons.

With every switch at its exact setting the tangent of the liquid water path
with respect to `crt` is a hundred times the finite-difference response after
2 h.

**How far it holds.** The same derivative settings on a 3-day SST tangent,
against a single pair of runs at ±1 K: at 36 h the ratios are 1.40 (cloud
cover), 0.96 (column water vapour), 1.49 (liquid water path) and 1.88
(outgoing longwave). Between 36 h and 48 h the temperature tangent grows by a
factor of 25, and at 48 h the same ratios are 6.3, 0.36, 4.2 and 21. The
defaults buy a day and a half, not a week.

**The alternatives for the cover**, all with the other three defaults in
place, on the SST control and against a single pair of runs at ±1 K (the
diagnostic harness the settings were developed on; its 24 h values for the
default differ from the ensemble table by up to a factor of two in liquid
water path, which is the size of the uncertainty of a 24 h tangent of that
objective):

| Cover derivative | Bounded to 24 h | SST → cover at 24 h | SST → liquid water path at 24 h |
|---|---|---|---|
| temperature and humidity exact, the rest frozen | no: grows from 8 h | | |
| temperature exact, the rest at 0.75 | marginal: longwave response has the wrong sign at 12 h | 0.68 | 0.58 |
| temperature exact, the rest at 0.5 (default) | yes | 1.43 | 0.99 |
| temperature exact, the rest frozen (scale 0) | yes | 3.31 | 2.09 |
| everything at 0.5, temperature included | yes | 0.00 | 0.09 |
| everything frozen, temperature included | yes | 0 | 0.01 |
| humidity exact, the rest frozen | no: grows from 8 h | | |

The fully exact cover (scale 1), measured on the `crt` control, grows from
6 h. The table is why temperature is treated separately: the humidity
dependence is the unstable loop, and the response of the cover to a warming is
a near-cancellation between its temperature and humidity dependences that a
single weight on both cannot keep.

## What a user has to know

- **Nothing changes in a forward run**, and the one-step derivative of a
  scheme with respect to its own parameters is exact.
- **A multi-step derivative is an approximation by construction.** It leaves
  out the response of the boundary-layer diffusivity and TKE to the perturbed
  state, half of the cover's response to humidity, and the movement of the
  convective cloud top and base. The sensitivity check of
  [](multi_step_differentiation.md) is how to find out whether it is
  informative for a given control, objective and horizon; run it before
  trusting a gradient in an optimisation.
- **To recover the exact derivative** of a scheme, for a one-step study or a
  comparison with a finite difference of that scheme alone:

  ```bash
  python -m jcm.main +configuration=t63-echam-2m \
      +physics.terms.tte_tke_vertical_diffusion.params.closure_state_derivative_scale=1.0 \
      +physics.terms.sundqvist_cloud_fraction.params.state_derivative_scale=1.0
  ```

- **To select the Tiedtke surrogates** (a logistic of the cloud-top buoyancy
  test, an interpolated cloud base) in place of the reference derivative, set
  `ascent_buoyancy_width=0.01` and `cloud_base_interpolation=true` on
  `physics.terms.tiedtke_convection.params` in the same way.

## What is not covered

- **Horizons beyond a day and a half.** The tangent grows again from about
  40 h, as measured above.
- **The response of the shortwave flux to cloud cover** has the wrong sign
  from the first step, for a reason unrelated to growth: the McICA sampling of
  cloud occurrence has no pathwise derivative (#1093).
- **The first hours of the SST → cloud response.** The finite-amplitude
  response of cover and liquid water path changes sign between 2 h and 6 h; the
  tangent has the later sign throughout and is about three times too large at
  6 h.
- **Other hosts.** The settings were chosen on `t63-echam-2m` and apply to
  every host that uses these schemes; the one-moment host has not been
  scored. The modal aerosol microphysics has its own growth on a cold start
  of `t63-echam-jam-mam4` (#1279).

## References

- Janisková, M., and P. Lopez, 2013: Linearized physics for data assimilation
  at ECMWF. In *Data Assimilation for Atmospheric, Oceanic and Hydrologic
  Applications (Vol. II)*, Springer, 251–286 (also ECMWF Technical Memorandum
  666).
- Laroche, S., M. Tanguay, and Y. Delage, 2002: Linearization of a simplified
  planetary boundary layer parameterization. *Mon. Wea. Rev.*, **130**,
  2074–2087.
- Mahfouf, J.-F., 1999: Influence of physical processes on the tangent-linear
  approximation. *Tellus A*, **51**, 147–166.
