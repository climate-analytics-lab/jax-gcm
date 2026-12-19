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

A second form of the same failure needs no loop. Where a scheme decides by a
threshold whether a whole process runs (does this column convect, does the
updraft continue above this level), a smooth surrogate for the derivative of
that decision has a slope of the whole process divided by the surrogate's
width. A width narrow enough to follow the decision is far smaller than the
change one step makes in the tested quantity, so in a column that sits at the
threshold the one-step gain is in the tens or hundreds, and the tangent of that
column is multiplied by it in a single step. The forward model does nothing
unusual in that column.

This is the classical problem of linearised physics in variational data
assimilation, and the remedy here is the classical one: regularise the
linearisation, not the model. Mahfouf (1999) and Janisková and Lopez (2013)
describe the linearised physics of the ECMWF model, in which the perturbation
of the exchange coefficients is neglected or reduced in vertical diffusion and
the convection and condensation schemes are regularised to keep the tangent
linear model stable; Laroche et al. (2002) trace the same noise in a boundary
layer scheme to the linearisation of the exchange coefficients near neutral
stability with a long time step.

**What a derivative of this model can be checked against.** The forward model
has no linear regime at the grid point. Two runs of `t63-echam-2m` that differ
by a uniform SST offset of 10⁻⁴, 10⁻³ or 10⁻² K differ from each other by the
same amount from the second step on (an r.m.s. temperature difference of about
0.02 K at 6 h and 0.09 K at 24 h for all three), because any perturbation
moves some column across a threshold within the first steps, and the
difference field is uncorrelated with the tangent. A finite difference at a
small step therefore measures that noise. The reference a multi-step
derivative is held to on this page is the finite-amplitude response (SST
±1 K, a parameter ±10 %) averaged over an ensemble of perturbed initial
states, which is what the sensitivity check of
[](multi_step_differentiation.md) computes.

## What the code does

Every item below changes a derivative only. The forward values of the model
are bitwise the same for every setting of every switch, which the tests assert
term by term. Each switch is static configuration (it selects a derivative
rule when the model is traced; it is not a tunable and not a pytree leaf). The
two scales have a setting for the exact derivative. The Tiedtke switches
default to the reference derivative of the decision and can select a
surrogate instead.

| Scheme | What is differentiated differently | Switch and default | Exact derivative |
|---|---|---|---|
| TTE-TKE vertical diffusion (`vertical_diffusion/tte_tke/vertical_diffusion.py::vertical_diffusion_column`) | The interior closure (buoyancy, shear, Richardson number, mixing length, `km`/`kh`, the conductances and the TKE source step) is differentiated at the frozen trajectory state. | `VDiffParameters.closure_state_derivative_scale = 0.0` | `1.0` |
| Sundqvist cloud cover (`clouds/sundqvist.py::calculate_cloud_fraction`) | The dependence of the cover on humidity, cloud ice, pressure, surface pressure and geopotential (`COVER_DAMPED_STATE_INPUTS`) is weighted by one half. | `CloudParameters.state_derivative_scale = 0.5` | `1.0` |
| Tiedtke-Nordeng plume decisions (`convection/tiedtke_nordeng/switches.py`, `tiedtke_nordeng.py`) | The five tests that switch a whole plume on or off (sub-cloud moisture supply and cloud-base excess of the `zlo1` gate, deep or shallow, and the condensate and buoyancy tests that end the ascent) are the reference step, with zero derivative across the decision. | `ConvectionParameters.sub_cloud_supply_width`, `cloud_base_excess_width`, `deep_convergence_width`, `ascent_condensate_width`, `ascent_buoyancy_width`, all `0.0` | not applicable: a positive width selects a logistic surrogate |
| Tiedtke-Nordeng cloud base (`tiedtke_nordeng.py::_convection_surrogate`) | The cloud-base level is held fixed in the derivative. | `ConvectionParameters.cloud_base_interpolation = False` | not applicable: `True` selects the interpolating surrogate |
| Tiedtke-Nordeng organized-detrainment cap (`convection/tiedtke_nordeng/updraft.py::organized_detrainment_cap`) | The moist-static-energy ratio of `zodmax` is held where its numerator is under a relative `organized_detrainment_hold_gap` of the cloud-base energy. | `ConvectionParameters.organized_detrainment_cap_derivative = True`, `organized_detrainment_hold_gap = 1e-5` | `organized_detrainment_cap_derivative = False` |
| Two-moment ice sedimentation (`clouds/lohmann_2m/sedimentation_melt.py::sedimentation_ice`) | The fall speed applied to the incoming ice is held where the resident ice is under a share of resident plus incoming ice. | `CloudParams2M.sediment_inflow_speed_held = True`, `sediment_inflow_hold_share = 0.01` | `sediment_inflow_speed_held = False` |
| Two-moment snow collection (`clouds/lohmann_2m/precip.py::precip_formation_cold`) | The snow mixing ratio in the riming and accretion rates is held below a trace. | `CloudParams2M.snow_collection_trace_hold = 1e-8` kg/kg | `snow_collection_trace_hold = 0.0` |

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
outgoing longwave response at 12 h has the wrong sign, and over a week the
state tangent grows by a factor of 10⁴ where the default grows by tens, which
is why 0 is the default.

### Cloud cover: the state dependence at half weight

The Sundqvist cover is rediagnosed from the relative humidity every step, and
the two-moment scheme condenses towards the cover it is handed. With the exact
derivative of the cover the tangent of the coupled model grows without bound
from 6 to 8 h, although the forward model, whose cover is bounded, is stable.

The code treats the inputs of the cover differently:

- **Temperature keeps its exact derivative.** It is stable on its own, and it
  carries the response of the cover to a warming.
- **Humidity, cloud ice and the pressure fields are weighted by 0.5.** That
  bounds the tangent for a week. Removing the dependence altogether (scale 0)
  is also bounded, but then the cover has no response to the moistening that
  accompanies a warming, and its response to SST is too large.
- **The cover parameters keep their direct derivative** for every setting.

The half weight is an empirical setting: it is a value at which the ensemble
scores of the coupled model are bounded, and no local property of a cell or a
column has been found that predicts where the exact derivative could be kept
([what the growth is not](#the-cover-growth-is-a-property-of-the-coupled-model)).

The measurements behind this choice are in the table of
[the next section](#how-the-defaults-were-chosen).

### Convection: the decisions that switch a plume

ECHAM decides by hard comparisons whether a column convects, of which type,
and where the updraft stops. [](surrogate_gradients.md) gives each of these
decisions an optional logistic derivative. Whether such a surrogate can be on
in a multi-step derivative depends on what bounds its slope:

- **A decision over a whole plume has an unbounded slope.** The `zlo1` gate
  (sub-cloud moisture supply `zdqpbl > 0`, cloud-base excess
  `zqumqe > zdqmin`), the deep or shallow type, and the two tests that end the
  ascent (condensate, buoyancy) each multiply the tendencies of an entire
  plume. The logistic's slope is that plume divided by four widths, and the
  widths that follow the decision (2·10⁻⁷ kg m⁻² s⁻¹, 10⁻⁸ kg/kg, 0.01 K) are
  orders of magnitude below the change of the tested quantity in a step. These
  five default to width 0: the step, whose derivative across the decision is
  zero, so the plume neither appears nor disappears, and its top does not
  move, in the derivative.
- **A surrogate that blends neighbouring solutions has a bounded slope.**
  `ascent_mass_flux_width` acts where the plume flux has already fallen to
  about 1 % of its cloud-base value, `precip_onset_width` (2000 Pa) is about
  one layer thick, and `lfs_interpolation` interpolates complete downdraft
  solutions at adjacent levels. Their slopes are of the size of a per-level
  change, and they stay on.

The largest one-step gain of the convection scheme alone, over every column of
`t63-echam-2m` at six times between 0 and 61 h, with one surrogate switched on
at a time (spectral radius of `I + Δt ∂(tendency)/∂(T, q)` of the column):

| Surrogate switched on | Largest one-step gain |
|---|---|
| none (every decision at its reference derivative) | 3.6 to 5.0 |
| `sub_cloud_supply_width` = 2·10⁻⁷ | 35 |
| `ascent_condensate_width` = 10⁻⁸ | 119 |
| `ascent_buoyancy_width` = 0.01 | 4 to 9 in shallow plumes under an inversion (from the full-physics column census) |
| `cloud_base_excess_width` = 0.1 | no change of the largest (one more column at 2.1) |
| `ascent_mass_flux_width`, `precip_onset_width`, `cape_buoyancy_width` | no change |
| `lfs_interpolation` | no change of the largest (one more column at 2.1) |

The columns involved are few and are different ones at each step. The
buoyancy test tops a shallow plume on a near-neutral level under an inversion
with a sharp drop of humidity above it; the product of such columns is the
growth that sets in after six hours when that surrogate is on. The sub-cloud
supply test fires in a single clear-sky column at the top of the boundary
layer: with that surrogate on, one column at 16°N multiplies its whole
temperature tangent by 37 in one step of the full physics at 41 h (a time
between the six of the table, whose 35 is the convection scheme alone), where the convection scheme's
response to a humidity perturbation is 100 to 1000 times the finite difference
of the forward scheme at any step size, and at most four such columns hold
97 % or more of every increase of the global tangent between 36 h and 48 h. The onset is
the same for every control, because it is set by where the trajectory puts a
column on the threshold.

A wider surrogate is not a remedy: with the buoyancy width at 0.5 K the
tangent is bounded as well, but the column water vapour response to SST falls
to about half of the finite-amplitude one and the longwave response
overshoots it by up to three.

The cloud-base interpolation is the same kind of derivative one level lower:
it moves the base between two candidate columns, each with its own closure and
budget, and the difference between the candidates enters the derivative
divided by a small saturation deficit. It is off by default.

### Trace states and unresolved differences

A slope is only worth carrying through a step if the forward model has it over
some perturbation the step can make. Three terms contain a factor whose slope
is real only over a range smaller than any such perturbation, and in each the
value is ECHAM's and the factor is held in the derivative
([](surrogate_gradients.md) lists the sites and the Hydra keys). The remaining
factors keep their exact derivatives, so the term still responds to the state
and the fluxes it multiplies.

- **The organized-detrainment cap `zodmax`** (`mo_cuascent.f90:375-382`) is
  proportional to `(zhcbase − zmse)/znevn`. Near cloud base the numerator is
  the difference of two moist static energies of about 3×10⁵ J/kg and can be a
  single float32 rounding unit, over a small `znevn`. The slope exists over
  about 10⁻⁵ K, and which side of a rounding unit the numerator lands on
  differs between CPU and GPU. The ratio is held where the numerator is under
  `organized_detrainment_hold_gap` of `zhcbase`, and the cap keeps its
  dependence on the mass flux and the layer depth. Elsewhere the ratio is a
  physical quantity (270-8800 J/kg in deep tropical plumes) and its
  derivative is exact. One-step column gains at nine events of a 7-day tangent
  are 163 (median) and 517 (largest) without the hold and at most 1.02 with
  it.
- **The speed of the incoming ice in two-moment sedimentation** is ECHAM's
  single speed per layer, set by the mean crystal mass of the ice already
  there. Where that ice is a trace beside the flux entering the layer in the
  step (2×10⁻¹¹ to 2×10⁻⁸ kg/kg against 10⁻⁶ to 5×10⁻⁵ kg/kg), the hold-up of
  the incoming flux depends on the trace through the speed, with
  `d q_new / d q` of −74 to −2212. The forward model has that slope only for
  perturbations smaller than the trace: a finite difference equals the
  derivative up to a step of the resident mass, a quarter of it at ten times
  the resident mass, a hundredth at a thousand times. The speed is held in the
  derivative where the resident share is under 1 %: the hold-up keeps its exact
  slope in the incoming flux, and the trace keeps the slope of its own decay.
  Held layers have shares up to 0.44 % and the nearest layers whose exact slope
  is valid are at 1.3-1.8 %. One-step gains of 35 to 156 at six events become
  0.9-1.2, and the columns of a January state with a one-step gain above 10
  number 27 and 35 without the hold and none with it. The hold is not read
  when `sediment_inflow_at_own_speed` selects a speed set by the incoming ice
  itself ({doc}`../science/clouds_microphysics`).
- **Snow collection** (riming and accretion) is proportional to
  `zxsp**0.8125`, with relative slope `0.8125/zxsp`. At a snow mixing ratio of
  4×10⁻¹⁰ kg/kg the one-step column gain is 109 and the forward finite
  difference is 0.056, 0.009 and 0.001 of the derivative at relative steps of
  10⁻⁴, 10⁻³ and 10⁻². The snow is held below `snow_collection_trace_hold` and
  the gain is 0.8. A threshold of 10⁻⁹ kg/kg leaves a gain of 35.

What the three share is a difference or a trace that carries no information at
the scale of a step: the slope of a rounding unit, or of a mixing ratio far
below the flux that is about to replace it. The thresholds are placed at the
edge of what the forward model resolves, and above it the exact derivative is
kept.

## How the defaults were chosen

All numbers in this section are from `t63-echam-2m` (T63L47, 12-minute step,
float32) started from the January warm state, on one A100. The controls are
those of the sensitivity presets: the cover parameter `crt`, a uniform SST
offset, and the convective conversion rate `cprcon`.

**Where the growth is.** The single-step Jacobian of the physics was formed
for every column and its spectral radius attributed to the term whose removal
brings it below one. Three groups account for the columns above 1.5: the
TTE-TKE closure in the boundary layer (1820 columns, 16 with the closure
frozen), the Tiedtke plume decisions described above, and the
cover-condensation loop in the two-moment scheme. Replacing the tangent of the dynamical core by the
identity, cutting every carried field between steps, or removing the momentum
inputs of the schemes does not change the growth: it is local to the column
physics.

**What the defaults give over the first two days.** The sensitivity check
([](multi_step_differentiation.md)) with one tangent and an 8-member ensemble,
finite differences at `crt` and `cprcon` ±10 % and SST ±1 K. Global-mean
response, tangent divided by ensemble-mean finite difference:

| Control → objective | 6 h | 12 h | 24 h | 36 h | 48 h |
|---|---|---|---|---|---|
| `crt` → cloud cover | 0.87 | 0.83 | 0.72 | 0.77 | 0.70 |
| `crt` → liquid water path | 1.14 | 1.24 | 1.12 | 1.10 | 1.10 |
| `crt` → TOA net shortwave | −0.11 | −0.43 | −0.17 | −0.58 | −0.61 |
| SST → column water vapour | 0.61 | 0.69 | 0.77 | 0.80 | 0.81 |
| SST → liquid water path | 3.1 | 1.21 | 1.09 | 1.08 | 1.43 |
| SST → precipitation | 1.14 | 0.70 | 0.77 | 0.75 | 0.88 |
| SST → cloud cover | 6.7 | 1.98 | 1.70 | 1.49 | 2.03 |
| SST → outgoing longwave | 0.91 | 0.68 | 0.67 | 1.27 | 12 |
| `cprcon` → column water vapour | 1.01 | 1.07 | 1.29 | 1.43 | 1.53 |
| `cprcon` → ice water path | 0.85 | 0.77 | 0.84 | 0.87 | 0.88 |
| `cprcon` → outgoing longwave | 0.73 | 0.64 | 0.69 | 0.76 | 1.49 |

By the check's definition (right sign, within a factor of two) every pair is
informative from 12 h through 36 h except the shortwave response to `crt`,
which fails for a reason unrelated to growth, and at 6 h the cloud cover and
liquid water path responses to SST are too large (both are under
[what is not covered](#what-is-not-covered)). The precipitation response to
`cprcon` is not resolved by eight members at any horizon.

With every switch at its exact setting and the plume surrogates on, the
tangent of the liquid water path with respect to `crt` is a hundred times the
finite-difference response after 2 h.

**One trajectory and several.** Beyond two days the tangent of one trajectory
is no longer one number. A tangent that is close to the finite-amplitude
response for days is, in some trajectories, carried for a few steps by a
single column (most often through the ice number of a mixed-phase or cirrus
column, see [below](#what-is-not-covered)), and a global mean then takes the
value of that column. Which trajectory meets such a column, and when, differs
between runs that differ at round-off: of six trajectories started from the
same state with initial perturbations of 2.5×10⁻⁴ K, the tangent of the cloud
cover with respect to `crt` is within a factor of two of the ensemble response
at 7 days in three, and the other three are off by factors of tens with either
sign. The mean over trajectories inherits the outliers. The **median** does
not, and it is what `sensitivity.tangent.members` reports
([](multi_step_differentiation.md)): the tangent is taken on each of the first
members of the finite-difference ensemble and the median over them is compared
with the ensemble-mean finite difference.

**What the defaults give over a week.** Median over six tangents, six-member
finite-difference ensemble, started 31 December. In brackets, how many of the
six tangents are informative on their own; a dash marks a horizon at which the
ensemble does not resolve the finite-amplitude response:

| Control → objective | 1 d | 3 d | 5 d | 7 d |
|---|---|---|---|---|
| `crt` → cloud cover | 0.74 (6) | 0.72 (3) | 0.77 (4) | 1.30 (3) |
| `crt` → liquid water path | 1.13 (6) | 1.37 (5) | 0.63 (2) | 1.10 (3) |
| `crt` → TOA net shortwave | −0.25 (0) | −0.58 (0) | −1.73 (0) | 0.00 (0) |
| SST → column water vapour | 0.77 (6) | 0.84 (6) | 0.86 (5) | 0.92 (4) |
| SST → precipitation | 0.77 (6) | 0.94 (4) | 1.25 (5) | 0.67 (4) |
| SST → cloud cover | 1.63 (6) | 2.14 (2) | 3.06 (0) | 5.00 (0) |
| SST → liquid water path | 1.08 (6) | 2.27 (3) | 3.21 (0) | 3.07 (0) |
| SST → outgoing longwave | 0.62 (5) | – | 0.29 (1) | −3.84 (0) |
| `cprcon` → column water vapour | 1.30 (6) | 1.35 (4) | 1.07 (4) | 1.11 (4) |
| `cprcon` → ice water path | 0.86 (6) | 0.73 (4) | 1.98 (3) | 0.53 (3) |
| `cprcon` → outgoing longwave | 0.67 (6) | 0.83 (3) | 0.31 (3) | 0.61 (1) |

The median is informative at all four horizons for the response of cover and
liquid water path to `crt`, of water vapour and precipitation to SST, and of
water vapour to `cprcon`; these are the objectives the sensitivity presets
enforce. The ice water path and longwave responses to `cprcon` are informative
at days 1 and 3 and at the edge of the factor of two after that. The cloud and
longwave responses to SST are informative on the first day only, and the
shortwave response to `crt` at none, each for a reason given under
[what is not covered](#what-is-not-covered); the presets report those
objectives without enforcing them. The same medians over six trajectories that
differ by a change of gravity of 1 to 5 ppm, on this start date and on
1 January 2010, give the same picture (SST → water vapour 0.85 to 0.89 at 5 to
7 days).

The r.m.s. of the state tangent, each prognostic field normalised by its own
value at day 1 and the median taken over fields and over the six tangents,
grows by 4 (SST), 5 (`crt`) and 12 (`cprcon`) to day 3 and by 33, 40 and 95 to
day 7. The field that grows most is the divergence for the SST control
(78 at day 7) and the temperature for the other two (101 and 216).


**The modal-aerosol host.** `t63-echam-jam` (the M7 aerosol with interactive
droplet activation) uses the same schemes, and the cloud and convection
settings above need nothing further there: with four members, the response to
`crt` at 6, 12, 18 and 24 h is 0.68, 0.74, 0.71 and 0.69 of the
finite-amplitude one for cloud cover and 0.86, 0.75, 0.88 and 0.80 for the
liquid water path, and the state tangent doubles over the day. With the plume
surrogates on, the same run meets a column on the `zlo1` threshold at 13 h and
its tangent grows a hundredfold in five steps.

An aerosol-source control on this host is read at fixed meteorology
({doc}`multi_step_differentiation`), and four further things decide whether
its tangent follows the finite-amplitude response over a week. Each is a
default, and each alone is enough to lose the SO2 or the sea-salt
configuration when it is missing:

- *The whole modal population is kept.* Carrying the derivative of part of a
  mode is an amplifying tangent map of M7's mode transfer.
- *Every term is kept* (`keep_terms: all`), so the optical depth and the
  fluxes of a step respond to that step's aerosol.
- *Two holds in M7* ({doc}`surrogate_gradients`): the radius of the
  nucleation mode's residents where they are a trace beside the step's new
  particles (one-step gain 4.4e6 exact, at most 1 held), and the radius of an
  insoluble mode emptied of its mass (one-step gain 4e4 exact, 0.74 held).
  Without the second the coarse-insoluble number tangent grows by 10⁷ over a
  week from single Arctic cells.
- *The two nearest-node lookups are differentiated through the table's slope*
  (HAM's Mie tables and M7's kappa growth factor). Their exact derivative is
  zero, which leaves the optical-depth tangent at 0.4 of the response.

Tangent over the ensemble finite-amplitude response at 1, 3, 5 and 7 days
(emission ±50 % in the box, January; four free-running members and the median
of three tangents for the SO2 control, and for the sea-salt one 32 members,
two runs of its configuration's sixteen, with the median of their five
distinct tangents):

| Control → objective | 1 d | 3 d | 5 d | 7 d |
|---|---|---|---|---|
| SO2 emission → SO2 burden | 1.00 | 0.99 | 1.01 | 1.01 |
| SO2 emission → sulfate burden | 0.99 | 1.06 | 1.31 | 1.05 |
| SO2 emission → optical depth | 0.89 | 1.09 | 1.29 | 0.99 |
| sea-salt emission → sea-salt burden | 1.00 | 1.03 | 1.02 | 1.00 |
| sea-salt emission → reflected shortwave | unresolved | 1.09 | 0.93 | 0.78 |
| sea-salt emission → droplet number | unresolved | 1.02 | 0.93 | 1.60 |
| sea-salt emission → liquid water path | 0.65 | 0.98 | 0.90 | unresolved |

Every single tangent is informative on its own wherever the median is, except
one of the five sea-salt tangents for the day-7 droplet number (2.02). The
median growth of the state tangent over the week is 1.6 for the SO2
control and 9.6 for the sea-salt one; with the exact M7 derivatives and
lookups it is 8600 and 4200, and the optical-depth row reads 0.42, 0.40, 0.53
and 0.30. The free-running tangent of the same SO2 control follows the burdens
for three days (sulfate 1.00 and 1.02 at days 1 and 3) and is lost by day 5 to
the growth of the meteorological perturbation, which is the reason for fixed
meteorology.

The cloud rows of the sea-salt control need that many members. The cloud
water of the box differs between the plus and minus runs of a member with a
scatter of 5 to 20 % of its mean over the week: the four quartets of one
sixteen put the day-5 shortwave ratio at 0.58, 1.48 and 0.69 with one
unresolved, and one of them resolves the day-5 liquid water path. One run of
the configuration (sixteen members, three tangents) resolves the droplet
number and the shortwave at days 3 and 5 and the liquid water path at day 3;
the two runs read

| Sea-salt emission → objective | 1 d | 3 d | 5 d | 7 d |
|---|---|---|---|---|
| reflected shortwave | unresolved, unresolved | 1.14, 1.05 | 1.00, 0.87 | 0.71, unresolved |
| droplet number | unresolved, unresolved | 1.25, 0.84 | 1.02, 0.95 | 1.63, 1.93 |
| liquid water path | unresolved, unresolved | 0.90, 1.08 | 0.76, unresolved | unresolved, unresolved |

and both score every resolved pair as informative. The configuration
nevertheless enforces the burden alone. At days 1 and 7 sixteen members
resolve the cloud response at under 4 standard errors, and the tangent is 0.65
to 1.6 of the 32-member response there, towards the edges of the factor of two.
A draw that resolves such a pair is one whose finite difference came out
large, which pushes the ratio down, so over sixteen-member resamples of the 32
some cloud pair fails in a quarter (drawn without replacement) to two fifths
(with replacement) of them, most often the day-1 liquid water path; the burden
fails in none.

The same tangents over the finite difference that pins the meteorology
({doc}`multi_step_differentiation`), the forward map the fixed-meteorology
tangent is the derivative of (four members, the same step, each tangent over
its own member's difference; entries in brackets have an `fd_nonlinearity` of
1 or more and are not scores):

| Control → objective | 1 d | 3 d | 5 d | 7 d |
|---|---|---|---|---|
| SO2 emission → SO2 burden | 1.00 | 1.00 | 0.99 | 1.00 |
| SO2 emission → sulfate burden | 0.99 | 1.02 | 0.99 | 0.98 |
| SO2 emission → optical depth | 0.96 | 0.98 | 1.04 | 0.96 |
| sea-salt emission → sea-salt burden | 0.99 | 1.13 | 1.12 | 1.09 |
| sea-salt emission → droplet number | 0.57 | 1.05 | 1.03 | unresolved |
| sea-salt emission → reflected shortwave | unresolved | 0.75 | 0.58 | [1.47] |
| sea-salt emission → liquid water path | [0.74] | [0.42] | [0.18] | unresolved |

The SO2 response is linear over the step (`fd_nonlinearity` at most 0.12);
the pinned reference tightens the sulfate and optical-depth rows, and the SO2
burden is within 0.01 of 1 against either. For the sea-salt control it tests the
aerosol and the droplet number, and it is not a test of the liquid water path:
the two one-sided differences of the pinned response to ±50 % have opposite
signs in the median member (`fd_nonlinearity` 1.2, 1.1 and 1.6 at days 1, 3
and 5), so their central difference, about 2.5 and 5.5 times the tangent at days 3
and 5, is not an estimate of a derivative; the reflected shortwave of the same
runs contains that cloud-water response. A smaller step does not find a linear
range. At ±5 % the difference between the plus and minus runs of a member
scatters over members by as much as at ±50 % (standard deviation 2.4 g m⁻² at
day 3 at both steps, on a box mean of 31 g m⁻², while its mean falls from 11.7
to 2.6 g m⁻²), and four members resolve two cloud pairs of twelve and agree
with the tangent at one.
Pinning the meteorology removes the weather from the reference but not this
scatter of the cloud water itself, which only averaging over members reduces;
the free-running ensemble above is the reference for the cloud water.

**The alternatives for the cover**, with the closure frozen and the buoyancy
test and cloud base at their reference derivative, on the SST control and
against a single pair of runs at ±1 K (the diagnostic harness the settings
were developed on, which is why its values for the default differ from the
ensemble table):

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
dependence is what grows, and the response of the cover to a warming is
a near-cancellation between its temperature and humidity dependences that a
single weight on both cannot keep.

**The cover scale over a week.** Three trajectories that differ at round-off,
from each of two start dates, median tangent, the cover's humidity scale at
0.5 and at 0.75:

| | 1 d | 2 d | 3 d | 5 d | 7 d |
|---|---|---|---|---|---|
| SST control, pairs informative of 10, scale 0.5 | 10 | 8 | 8 | 5 | 3 |
| SST control, scale 0.75 | 9 | 7 | 5 | 4 | 1 |
| `crt` control, pairs informative of 4, scale 0.5 | 4 | 4 | 4 | 3 | 1 |
| `crt` control, scale 0.75 | 2 | 0 | 1 | 0 | 0 |

(The SST pairs are water vapour, precipitation, cover, liquid water path and
longwave on two start dates; the `crt` pairs are cover and liquid water path.)
At 0.75 the cover response to SST is 1.04, 1.03, 1.14 and 1.69 of the
finite-amplitude one at 1, 2, 3 and 5 days on the 2010-01-01 start, where the
default gives 1.79, 2.09, 2.00 and 3.00: the overestimate of the default is the
price of the half weight. But at 0.75 the tangent is not bounded for every control
and trajectory. The cover response to `crt` on the three trajectories of the
other start date is −1.4, −10 and +3.2 of the finite-amplitude one at day 1
and in the hundreds at day 7, where the default gives 0.72, 0.71 and 0.70 at
day 1; the SST control on that start date loses its water vapour response by
day 5. The finite-amplitude response itself is linear in the SST offset
between 0.25 and 3 K at every horizon to 7 days, so the overestimate belongs
to the tangent and not to the reference.

(the-cover-growth-is-a-property-of-the-coupled-model)=
**The cover growth is a property of the coupled model.** Three local pictures
of it were measured on the January state and none predicts the coupled
behaviour:

- *Not a negative feedback with a gain above one.* The loop "cover up,
  condensation up, humidity down, cover down", linearised over one step with
  the exact cover, has a gain above one in 11 of 108,288 cells (2304 columns,
  one in eight; median gain 0.02 where the cover is between 0.6 and 0.95).
- *A slow positive loop in single columns.* The one-step map of a column with
  the exact cover has a leading eigenvalue above 1.03 that is due to the cover
  in 85 of the 2304 columns (1.03 to 1.76 per step, with a positive Rayleigh
  quotient in 84). The cells that carry it are mostly upper-tropospheric ice
  cloud (weighted median 270 hPa and 220 K, about half of the weight between
  110 and 400 hPa, a fifth of it liquid): more cover, more sublimation
  weighted by it, a moister cell, more cover. In 11 of the 85 the forward
  column has the same growth at three amplitudes (finite differences along
  the mode give 1.140, 1.142 and 1.131 against a derivative of 1.140 in one,
  and are within 0.5 % in two others); in most of the rest the forward map
  along the mode is too narrow to compare at those amplitudes. One of the
  three sits on a shallow part of the ramp, so the steepness of the ramp is
  not what sets it.
- *The number of such columns does not rank the settings.* Columns with a
  leading eigenvalue above 1.03: 175 at scale 1, 118 at the default 0.5, 93 at
  scale 0, and 90 with the exact derivative everywhere except the cells inside
  that positive loop. The default is bounded for a week in the coupled model;
  the last setting, with fewer unstable columns, is not bounded for a day
  (below).

A single column forced in its boundary layer also gets the price of the half
weight the other way round from the coupled model. Where its tangent is
bounded and its response linear, the exact cover gives 0.92 and 0.88 of the
finite-amplitude cover response at 24 and 60 h (liquid water path 0.90 and
0.75) and the default 0.32 and 0.41 (0.61 and 0.46): an underestimate, where
the coupled model's response to SST is overestimated. Under an SST change the
temperature part of the cover tangent and the rest have opposite signs and
nearly cancel (summed over the partly cloudy cells of SST-forced columns
along the default tangent, −153 and +154 at 6 h, together +0.7, and within 5
to 15 % of each other from 1 h to 24 h), so weighting the second by one half
leaves a remainder of half the size of either (−76).

**Alternatives to a uniform weight** on the SST control of the 2000-12-31
start over a week (six tangent trajectories, six finite-difference members;
19 objective-horizon pairs are resolved). The first two rows keep the
temperature derivative exact everywhere; the third holds the whole state
derivative of the cover, temperature included, in the held cells:

| Cover derivative | Pairs informative of 19 | SST → cover at 1, 3, 5, 7 d | Median state-tangent growth at 7 d |
|---|---|---|---|
| uniform weight 0.5 (default) | 11 | 1.63, 2.14, 3.06, 5.00 | 33 |
| exact, relaxed in time towards the carried derivative (memory 0.9) | 9 | 0.32, 0.03, −0.26, −0.40 | 75 |
| exact, held in the cells whose cover loop is positive (3.3 % of cloudy cells) | 0 | 4.9·10⁵ at day 1; non-finite from 1.8 d | unbounded within day 1 |

A cap on the slope of the cover ramp was measured on the columns only, and
not taken to the coupled model: a cap on dC/dRH of 10 leaves 77 of the 85
columns unstable and changes 8 % of cloudy cells, and a cap of 1 leaves 7 and
changes 88 %, at which point the single-column cover response is 0.17 of the
finite-amplitude one. No cap stabilises the columns while keeping most cells
exact.


## What a user has to know

- **Nothing changes in a forward run**, and the one-step derivative of a
  scheme with respect to its own parameters is exact.
- **A multi-step derivative is an approximation by construction.** It leaves
  out the response of the boundary-layer diffusivity and TKE to the perturbed
  state, half of the cover's response to humidity, and the appearance,
  disappearance and change of depth of a convective plume. The sensitivity
  check of [](multi_step_differentiation.md) is how to find out whether it is
  informative for a given control, objective and horizon; run it before
  trusting a gradient in an optimisation.
- **Beyond two days, use several trajectories.** One trajectory's tangent is
  informative at 5 to 7 days in two to five of six trajectories, depending on
  the objective, and the others are wrong by large factors. The median over
  trajectories is informative where the table above says so. The sensitivity
  check does this with `sensitivity.tangent.members`. The corresponding
  estimator in an optimisation is the element-wise median of the gradients of
  several initial states, not their mean, which inherits the outliers; no
  optimisation has been run to measure it.
- **For an aerosol source, fix the meteorology and keep every term.**
  `sensitivity.fixed_meteorology.keep_terms=all` with the source's tracers in
  `keep_tracers` is how the two aerosol configurations run, and
  `jcm.sensitivity.fixed_meteorology(model, keep_terms="all", keep_tracers=...)`
  gives the same derivative to a `Rollout` in an optimisation. The burdens and
  the optical depth then follow a source over a week; the free-running
  tangent follows them for about three days. The M7 derivative settings are
  on by default and need an `m7-jax` later than 0.2.0 (with that release the
  adapter warns and uses the exact ones);
  `++physics.jam_optics_interpolated_derivative=false` and
  `++physics.jam_microphysics_options.interpolated_growth_derivative=false`,
  `.resident_hold_share=0` and `.insoluble_residue_hold=0` give the exact
  derivatives.
- **For reverse mode at T63L47, chunk the radiation.** The reverse pass of
  the RRTMGP term alone needs 237 GiB on the full grid; with
  `JCM_RRTMGP_COL_CHUNKS=8` set in the environment `Rollout.adjoint` peaks at
  42 GiB on `t63-echam-jam` (2.2 s a step) and 32 GiB on `t63-echam-2m`
  (1.4 s a step) ([](multi_step_differentiation.md)).
- **To recover the exact derivative** of a scheme, for a one-step study or a
  comparison with a finite difference of that scheme alone. On a preset built
  from a term list (`t63-echam-2m`):

  ```bash
  python -m jcm.main +configuration=t63-echam-2m \
      +physics.terms.tte_tke_vertical_diffusion.params.closure_state_derivative_scale=1.0 \
      +physics.terms.sundqvist_cloud_fraction.params.state_derivative_scale=1.0
  ```

  On a preset built by the `echam_physics` factory (`t63-echam-jam`) the same
  fields are keys of the scheme's parameter group:

  ```bash
  python -m jcm.main +configuration=t63-echam-jam \
      ++physics.vertical_diffusion.closure_state_derivative_scale=1.0 \
      ++physics.clouds.state_derivative_scale=1.0
  ```

- **To select a Tiedtke surrogate** in place of the reference derivative of a
  decision, set its width (or `cloud_base_interpolation=true`) the same way:
  under `physics.terms.tiedtke_convection.params` on a term-list preset and
  under `physics.convection` on a factory preset. The widths that follow each
  decision are listed in [](surrogate_gradients.md).
- **A derivative cut changes the compiled program**, and with it the forward
  trajectory at round-off level, which on this model is a different
  realisation within hours. A comparison of two derivative settings on one
  trajectory each can be decided by which trajectory met a column on a
  threshold; compare them on several (a noise twin, as in the local A/B
  recipe, is enough).

## What is not covered

- **The ice number of single columns, and with it the outgoing longwave
  flux.** What carries one trajectory's tangent away after two days is, in the
  events examined, a slope of the two-moment scheme that is real but narrow,
  next to a response that is genuine, and no setting found separates the two.
  Ice detrained by convection into a
  layer that holds almost none sets that layer's crystal number, with a
  relative sensitivity of about 30 that the finite difference of the scheme
  reproduces; the crystal number sets the effective radius and the radius the
  longwave emission (removing the ice-number tangent for ten steps takes an
  outgoing-longwave tangent of −4.5 to −0.33, and across a 7-day run the r.m.s.
  ice-number tangent and the size of the longwave tangent have a logarithmic
  correlation of 0.90). About two thirds to four fifths of that excess passes
  through the effective radius inside the radiation call and the rest through
  the microphysics of later steps. The slope is narrow: at the column that
  held 94 % of the squared ice-number tangent in one event, the forward model
  follows the column's longwave tangent only at about a 10⁻⁵ K change of SST
  (finite difference over tangent 0.91 at 10⁻⁵ K, 0.19 at 10⁻³ K and 0.02 at
  10⁻² K, where the tangent would cross the column's whole flux; smaller
  steps are at single-precision noise), and the global finite-amplitude
  response between 0.01 and 1 K is a quarter to a fifth of the tangent. That
  event is one trajectory whose tangent was carried for its first 45 h under
  an earlier set of derivative settings; carried under the defaults from the
  start, the same trajectory's longwave tangent at that step is −0.91, not
  −4.5, and what loses the week-long longwave score under the defaults has
  not been attributed. The ice-number tangent is nonetheless
  needed: with it zeroed after every step, or with the detrained crystal
  number held everywhere, the global longwave tangent of one trajectory has
  the wrong sign at 12 h and 24 h (+0.12 to +0.15 W m⁻² K⁻¹ against −0.17 and
  −0.62 from a single pair of runs at ±1 K, and −0.65 from the six-member
  ensemble at day 1), where the full tangent is 0.85 and 0.67 of that pair.
  Holding the
  detrained number only where the receiving layer is nearly empty (resident
  crystals under 1 % of the sum, 0.2 % of cloudy cells) leaves the week-long
  scores where they are (SST → longwave 0.62, −14, 0.31 and −4.6 at 1, 3, 5
  and 7 d against 0.62, −15, 0.29 and −3.8; one `cprcon` pair gained and one
  lost), so the code has no such hold. Two further slopes of this kind are
  equally those of the forward scheme: ice falling into a nearly clear layer
  whose cover, diagnosed just above the Sundqvist threshold, weights how much
  of it sublimates (a one-step eigenvalue of 7; from the amplitude scan of
  one such layer applied to the relative cover tangents of all of them, a 1 K
  SST change is within the kernel's linear range to 50 % for the median
  layer, at its edge or outside it for about a third of them and off by a
  factor of five for about 3 %),
  and deposition onto a seed of ice in ice-supersaturated air (10⁻¹⁰ kg/kg
  deposits about a thousand times its own mass within the step). Three kinks keep their reference derivative and
  are met occasionally: the clip of the cover seen by falling ice (a one-step
  gain of 13.5 at the event examined), the floor of the riming efficiency
  (19), and melting pinned at the melting point (a factor of two per step over
  five steps). The median over trajectories is the remedy for all of these as
  far as it reaches; it does not reach the longwave response beyond day 1 for
  an SST control or beyond day 3 for `cprcon`. Tracked in #1281; the forward
  formulations behind these slopes are catalogued in #1284.
- **The cloud response to a state perturbation after the first day.** With the
  cover's humidity dependence at half weight the tangent overestimates the
  response of cover and liquid water path to SST by a factor of 2 at day 3 and
  3 to 5 at day 7, in every trajectory. A larger scale removes the
  overestimate and loses the bound, and the alternatives to a uniform weight
  that were measured do worse
  ([the cover scale over a week](#how-the-defaults-were-chosen)). The response
  to the cover's own parameters is not affected: it keeps its direct
  derivative.
- **The response of the shortwave flux to cloud cover** has the wrong sign
  from the first step, for a reason unrelated to growth: the McICA sampling of
  cloud occurrence has no pathwise derivative (#1093). The opt-in score
  gradient ([](mcica_score_gradient.md)) supplies it over the first hours to
  a day; it is not a remedy at the horizons scored here, because beyond a day
  its sampling noise speeds the growth of the state tangent.
- **The early SST → cloud response.** The finite-amplitude response of cover
  and liquid water path to SST changes sign between 2 h and 6 h and is still
  small at 6 h; the tangent has the later sign and size throughout, which
  makes it seven (cover) and three (liquid water path) times too large at 6 h
  and its cover response about twice too large at 12 h.
- **The cloud response to an aerosol source** is scored on one cloud deck in
  one month (the sea-salt control over the south-east Pacific in January,
  within 0.78 to 1.60 of a 32-member free-running response from day 3 to
  day 7, and within 0.90 to 1.09 at days 3 and 5). Its liquid-water part has no like-for-like reference at fixed
  meteorology: the pinned finite difference is not linear at ±50 % and
  unresolved at ±5 %.
- **Reverse mode over a week.** The scores above are forward-mode tangents.
  `Rollout.adjoint` is the transpose of the same linearisation (tested on
  small grids, and at T63L47 over six steps of both hosts), so a
  field-valued control such as an emission map has the same derivative, but
  no week-long adjoint has been scored against an ensemble.
- **Other hosts.** The cloud and convection settings were chosen on
  `t63-echam-2m` and apply to every host that uses these schemes; the
  one-moment host has not been scored. The MAM4 aerosol microphysics has its
  own growth on a cold start of `t63-echam-jam-mam4` (#1279), and its
  sensitivity to an aerosol source has not been scored.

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
