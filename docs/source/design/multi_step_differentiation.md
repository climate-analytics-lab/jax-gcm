# Multi-step differentiation and the sensitivity check

Users differentiate runs of days, not steps: an emission inversion
differentiates a burden with respect to a source, a calibration differentiates
a radiative flux with respect to a cloud parameter, an SST sensitivity study
differentiates precipitation with respect to a boundary condition, and online
training differentiates a loss with respect to network weights. `jcm.sensitivity`
is the supported way to take those derivatives, and `jcm.sensitivity_check`
measures whether the result can be trusted.

## Three traps in a hand-rolled loop

A loop written by hand on the private `Model._get_op_split_step_fn` meets the
same three traps.

1. **A parameter is not a traced argument.** `Model._run_from_state` is jitted
   with the model static, and `ComposablePhysics` wraps each term in
   `jax.checkpoint(term)`, whose trace cache is keyed by the term *object*.
   Patching an `nnx.Param` of a live model and tracing again therefore reuses
   the first trace (a stale value) or leaks a tracer from it
   (`UnexpectedTracerError`).
2. **A tape over the whole run does not fit.** `jax.grad` through a `lax.scan`
   or a python loop of steps holds every step's reverse-mode tape. One hour of
   T63L47 ECHAM-2M needs 158 GiB.
3. **A derivative cut made on a term's inputs cuts too much.** A
   `stop_gradient` on the inputs of a term also removes the derivative of every
   diagnostic the term merely passes through, and cutting one edge of a
   balanced pair (a source without its sink) makes the growth of the
   derivative worse, not better.

## The API

`Model.step_function(forcing, *, physics=None)` is the public single step
`step(state, carry, date) -> (state_next, carry_next)`. Everything else is in
`jcm.sensitivity`.

**Controls.** A control is a pure function
`controls(theta, values, forcing) -> (values, forcing)`. `values` is the pytree
of every `nnx.Param` value of the physics, from `split_parameters(physics)`,
and `theta` is any pytree. The ready-made constructors are
`parameter_control` (theta replaces one parameter field), `parameter_scale`
(theta multiplies it, optionally over a mask), `forcing_offset`,
`forcing_scale`, `forcing_scale_entries` (the entries of a dict-valued forcing
such as the anthropogenic emissions) and `combine_controls`. A parameter is
addressed by term name and field name; a parameter held in a plain
`nnx.Variable` is part of the model's static structure and is not reachable
(the SPEEDY and ECHAM surface terms hold theirs this way; converting them is
tracked in #1275).

**Avoiding trap 1.** A parameter enters a `Rollout` only through
`ParameterBinding.bind(values)`, which returns a *fresh* physics object graph
(`nnx.merge`) carrying the values. Fresh term objects make the per-term
checkpoint cache miss by construction. The control parameter `theta` is a
traced argument of the jitted single-step programs, never a closure constant,
so one compilation serves every `theta`.

**Avoiding trap 2.** A `Rollout` is a python loop over *one* jitted program;
there is no `lax.scan` over steps.

- `Rollout.tangent` carries a forward-mode derivative step by step (one jitted
  `jax.jvp` of the step). Memory is one step's forward tangent, independent of
  the run length, and the objective's tangent is available at every recorded
  step in one pass.
- `Rollout.adjoint` computes the reverse-mode gradient of a summed per-step
  loss by stored trajectory with two levels of checkpointing. The forward sweep
  keeps a host snapshot of (state, carry) every `segment_steps` steps. The
  backward sweep recomputes one segment at a time, keeps that segment's states
  on the device, and pulls the cotangent back one step at a time with one
  jitted `jax.vjp`. Memory is one step's reverse tape plus one segment of
  states, and the snapshots live in host memory (a weakly typed leaf, a
python-scalar-like array, stays a device object: a host round trip would make
it strongly typed, a different `jit` signature, and compile the step a second
time for the recompute). The default segment length is
  the square root of the number of steps, which balances the recomputation
  against the stored states.
  One step's reverse tape is the floor, and at T63L47 the radiation sets it:
  of the 244 GiB that one step of `t63-echam-jam` asks for, 237 GiB is the
  RRTMGP term's (per-g-point profiles of every column held at once) and every
  other term together takes 18 GiB. `JCM_RRTMGP_COL_CHUNKS=8` in the
  environment checkpoints the radiation in eight column blocks
  ({doc}`rrtmgp_gpu_performance`); the adjoint then peaks at 42 GiB on an
  80 GiB card and costs 2.2 s a step, against 0.39 s for the tangent, and
  `grad · dθ` over six steps agrees with the tangent (optical depth to six
  digits, sulfate burden to 0.2 %). On `t63-echam-2m` the same setting gives
  a 32 GiB peak and 1.4 s a step, with `grad · dθ` of the cloud cover with
  respect to `crt` within 0.2 % of the tangent.

The clock advances as in `Model._run_from_state` and is not differentiated;
integer and boolean leaves of the state and carry carry `float0` tangents.

## Detached terms

A derivative cut is made on a *whole term*:
`ComposablePhysics(detach_terms=...)` (the Hydra key `physics.detach_terms`)
or `physics.with_detached_terms(*names)`. For a detached term the forward
values are bit-identical. The derivative of every tendency it returns, and of
every diagnostic it produces or modifies, is zero: with respect to all of its
inputs, and with respect to its own parameters, so a control placed on a
parameter of a detached term has a zero derivative. A diagnostic it passes
through unchanged keeps its identity derivative. Only the input `diagnostics` can be passed through: a state,
forcing or terrain leaf that a term stores verbatim under a diagnostic key is a
produced diagnostic, so its derivative is cut. A derived composition
(`with_detached_terms`, `replace`, `remove`, a bound parameter set) carries the
cached coordinate state of its source, including the column-sharding layout.

Only whole-term cuts are offered. A term's sources and sinks (a condensation
tendency and the vapour it consumes, an emission and the loss that balances it)
are removed together, which is the only consistent cut, and a cut on inputs
would sever the pass-through diagnostics (trap 3). A detached term is called
without `jax.checkpoint`, since there is no reverse pass through it to bound;
that also makes the detection of a pass-through diagnostic by object identity
possible.

A cut changes the stability of the linearisation as well as its content.
Removing a term that damps a quantity leaves the tangent of that quantity
undamped: on `t63-echam-jam`, detaching wet deposition and the aqueous sulfur
chemistry makes the aerosol tangents about a thousand times those of the full
derivative within 6 h and lets them grow roughly exponentially from there,
through activation and the droplet number into the meteorology, by three to
seven decades in 18 h depending on the trajectory. Such a derivative is finite but is no longer the
response of anything; detach a term to remove an amplifier, check the growth
monitor afterwards, and prefer [fixed meteorology](#fixed-meteorology), which
keeps a chain with its sinks, for an aerosol response.

Pass-through is decided by identity, not by value: a leaf counts as passed
through only when the term returns the very array it received. A term that
rebuilds a leaf it does not change is treated as producing it, so its derivative
is cut as well. This errs towards cutting more, never less. Two cases exist in
the shipped physics:

- An inner `jax.jit` never returns its input object, so a routine jitted as a
  whole rebuilds everything it returns. Every SPEEDY routine is, and a detached
  SPEEDY term therefore also cuts the carried structs that flow through it.
- The ECHAM terms forward their diagnostics by identity, with one exception: the
  SLIM land carry is re-seeded through `jnp.where` on every step
  (`slim_term.resolve_state`), so detaching `slim_land` or
  `tte_tke_vertical_diffusion` also cuts the derivative of the carried soil
  temperature, soil ice, water and snow.

## Fixed meteorology

For a tracer-driven control such as an emission scale, the response of interest
is the aerosol's, not the meteorology's. `fixed_meteorology(model, keep_terms,
keep_tracers)` returns a physics with every term not in `keep_terms` detached,
a `detach_state` that stop-gradients every dycore-state leaf except the kept
tracers, and a `detach_carry` that does the same in the physics carry. The
carry holds copies of the meteorology: the post-physics anchor (temperature,
humidity and the tracers, written from the step-start state plus the physics
tendencies, so a kept radiation or microphysics term puts a derivative into it)
and the previous-step record. A cloud scheme differences the state against that
anchor, so cutting only the state would leave one side of the difference
differentiable. The forward run is unchanged. The derivative flows only through
the kept terms and the dycore's transport of the kept tracers, so the
meteorology (winds, temperature, humidity, clouds) is a fixed background in the
derivative. The tangent in this mode isolates the part that is the aerosol
response from the part that is the growth of meteorological perturbations,
which is what an aerosol-source control wants to read. A kept term still sees
the meteorology through the forward values.

**The cut acts between steps.** `Rollout` differentiates the bare step and
applies the two cuts in a small program of their own to the tangent between
steps (in reverse mode to the cotangent of a step's output, the loss gradient
at that step included). That is the derivative of the run whose every step ends
in the cuts, and the differentiated step is the same compiled program with and
without them. The alternative, the cuts inside the differentiated step, leaves
part of the step's output tangent dead, and XLA's GPU compilation of that
pruned program is not robust. Measured on an A100 at T63L47 with the modal
aerosol: a tangent step took about 250 s with every aerosol tracer kept and
twelve terms kept by name, and 80 s with a trilinear table derivative in the
aerosol optics, against 0.4 s for the free-running tangent step; with the
optics' node-slope derivative it stopped with `CUDA_ERROR_ILLEGAL_ADDRESS`.
None of these happen on CPU or in the free-running step.

**`keep_terms: all`.** With every term kept, only the cuts between steps fix
the meteorology. Every one-step path is then exact: a kept tracer changes the
optical depth, the radiative fluxes and the droplet number diagnosed in the
same step, while the heating and the cloud water it changes do not reach the
next step. This is the setting of the two aerosol configurations. A list of
term names detaches the others whole and removes those one-step paths too.

**Coupled tracer groups.** A term can declare groups of tracers it updates
jointly (`PhysicsTerm.coupled_tracers()`), and with `close_coupled_tracers`
(the default) a group one of whose members is kept is kept whole; the run log
names the tracers added. A modal aerosol core declares its whole population,
and M7 adds the sulfuric acid gas. The reason is that keeping part of a mode is
not the derivative of any forward model. M7's redistribution between modes
moves a fraction of every species of a mode together, so with the sulfate of a
mode carried and its other species held, the transfer's tangent map has an
eigenvalue above one. On `t63-echam-jam` with only the sulfur tracers kept, the
tangent of the sulfate burden to an SO2 emission scale left the ensemble finite
difference after day 1 (ratios 0.98 and -20 at days 1 and 3) and the
nucleation-mode number tangent grew by 10^13 over a week; with the group
closed the same ratios are 0.99 and 1.06 and the median growth of the state
tangent over the week is 1.6. Cutting the insoluble modes instead, which the
sulfur never enters as mass, is also wrong: the accumulation-mode number
tangent is then three times the finite difference.

### The finite difference that pins the meteorology

The ensemble finite difference of the sensitivity check is free-running by
default: its plus and minus runs contain the response through the meteorology
and decorrelate as weather. A fixed-meteorology tangent is the derivative of a
different map, so the two are not the same quantity, and the cloud response of
an aerosol control cannot be judged against the free difference.

The map whose derivative the between-step cut is exists: after every step the
perturbed run's cut leaves are overwritten with the values of an unperturbed
reference run stepped alongside it, and only the kept tracers keep the
perturbed run's own values. `pin_meteorology(model, keep_tracers)` returns
`pin_state(state, reference_state)` and `pin_carry(carry, reference_carry)` for
it. They select the leaves with the same helper as `fixed_meteorology`
(including the closure of the kept tracers over coupled groups, logged once by
`fixed_meteorology`), so the derivative of the pin with respect to the run's
own argument is the cut, and with respect to the reference it is the
complement. Integer leaves and the carry entries `detach_carry` leaves alone
stay the run's own: those slots (turbulence state, last step's cloud fields,
and the like) are differentiable in the cut tangent and evolve with the kept
tracers in the pinned run, consistently.

The API takes the selection arguments twice, so the match is enforced where the
functions meet: both carry a tag (`_cut_leaves`: whether no term is detached
and the kept tracers after closure), and `Rollout` refuses a pin whose tag
differs from the cut's, a physics with a term detached whole (through
`keep_terms` or already in the composition's `detach_terms`), a pin without
both halves of a cut (`detach_state` and `detach_carry`), and a carry-only or
state-only pin. Cut functions without the tag are not verified.
The Hydra run mode builds both from one set of keys.

`Rollout.primal_pinned(state, carry, thetas, reference_theta, ...)` runs the
reference at `reference_theta` and one run per entry of `thetas`, stepped
together, and returns the reference's result followed by theirs. The objective
is evaluated after the step and its pin, the point at which `tangent`
evaluates it after the step and its cut. `run_check(fd_meteorology="fixed")`
(Hydra: `sensitivity.finite_difference.meteorology=fixed`) pins each member's
plus/minus pair to that member's own unperturbed run from the same initial
state.

**The verdict is paired.** A tangent member and the pinned difference of the
same member share their trajectory, so the like-for-like statistic is each
member's tangent over its own difference: `ratio` is the median of those, and
`informative` applies the rule of `verdict` (resolved, same sign, within the
factor) to it. `resolved` is still the ensemble of pinned differences against
`noise_multiple` standard errors, and `single_informative` counts members
informative against their own difference. The dataset attribute
`fd_meteorology` and the summary's reference line say which comparison the
ratio is.

**Step size.** The reference run is the run at the unperturbed control that a
free difference lacks. `fd_nonlinearity` is the median over members of
`|J+ - 2 J0 + J-| / |J+ - J-|`, 0 for a response linear over the step; the
summary shows it in fixed mode. At 1 or above the two one-sided differences
have opposite signs in the median member, and the central difference is then
not an estimate of a derivative whatever the ratio reads. A smaller step helps
only where the difference between the plus and minus runs shrinks with it,
which the pin does not guarantee: the kept tracers and the carry entries
that stay the run's own can differ between the two runs by an amount that
scatters over members as much at a small step as at a large one (the liquid
water path of the sea-salt control in {doc}`bounded_multi_step_derivatives`
is the measured case).

When to use which. `free` is the default and measures the full response,
meteorology included. `fixed` is the like-for-like reference for a
fixed-meteorology tangent; it leaves out the response through the meteorology,
which `free` contains. It costs three primal rollouts per member instead of two
(the reference is stepped once, alongside the pair). It requires
`fixed_meteorology.keep_terms: all` (or a list naming every term): with terms
detached whole the tangent is also cut inside the step, which a step-boundary
pin does not reproduce. It requires at least two members, because with one the
noise would be taken from a free-running twin, which is the weather noise this
reference removes, and a non-empty `keep_tracers`, because with none every leaf
is pinned and the difference is identically zero. The run mode rejects each
combination, and the check warns about an objective whose pinned difference is
exactly zero at every horizon and member, which does not depend on the kept
tracers at fixed meteorology.

## The growth monitor

Every tangent and adjoint step reports, for each float leaf of the (state,
carry) derivative, the maximum absolute value, the RMS and the number of
non-finite entries, computed on the device inside the jitted step and returned
as one small array. `first_nonfinite_step` names the step at which a
derivative first becomes non-finite, `growth()` the amplification of a leaf
relative to a reference step, and `leaf_names` the `jax.tree_util.keystr` path
of each leaf. A tangent that grows without bound is the symptom of a derivative
that is not informative at that horizon, and the monitor says where in the
state it first happens.

## Which columns amplify a perturbation?

`column_eigenvalues` computes the eigenvalues of the one-step derivative
for each independent column (#1284). A magnitude above one means growth
along that mode for the local linear map. A negative real eigenvalue also
reverses the sign. Repeat the calculation for each term of interest.

For example, take the temperature and ice response of the two-moment
scheme. Supply `columns` as a dictionary of its input profiles with shape
`(number_of_columns, number_of_levels)`. Leave out `dt` and `params`.
The example disables the hold on the speed of incoming ice to measure
the feedback from the ice already in a layer.

```python
import jax.numpy as jnp
from jcm.sensitivity import column_eigenvalues
from jcm.physics.clouds.lohmann_2m.scheme import cloud_microphysics_2m
from jcm.physics.clouds.lohmann_2m_params import CloudParams2M

dt = jnp.float32(720)
params = CloudParams2M.default().replace(sediment_inflow_speed_held=False)

def advance(state, fixed):
    t = cloud_microphysics_2m(**state, **fixed, dt=dt, params=params)[0]
    return dict(temperature_m1=state["temperature_m1"] + dt * t.dtedt,
                qi_m1=state["qi_m1"] + dt * t.dqidt)

state = {k: columns[k] for k in ("temperature_m1", "qi_m1")}
fixed = {k: v for k, v in columns.items() if k not in state}
values = column_eigenvalues(advance, state, fixed)
radius = jnp.max(jnp.abs(values), axis=1)
print(jnp.where(radius > 1.03)[0], jnp.where(~jnp.isfinite(radius))[0])
```

The first set of indices flags growth above 3% per step. The second flags
non-finite results. The three-level example in `sedimentation_melt_test.py`
shows how to compare the same columns with the hold on and off.

The calculation includes only fields in `state`. To measure a feedback
through cloud cover carried between steps, include that cover in the state
and return the updated cover. The derivative follows the configured holds
and surrogate gradients. A local eigenvalue alone cannot predict the growth
along a changing trajectory.

## The sensitivity check

### Why a single-trajectory finite difference is not a reference

The atmosphere is chaotic. A perturbation of 1e-6 of a control is also a
perturbation of the trajectory, and it grows into weather noise within days.
The difference quotient of one pair of runs measures that noise as much as the
response, so beyond a few hours it is not a reference for a derivative, and a
disagreement between it and a tangent says nothing about either.

What is well defined is the *ensemble-mean* response. The check takes the
central finite difference `(J(theta + h d) - J(theta - h d)) / 2h` for each of
`M` members whose initial conditions differ by a tiny temperature perturbation,
and averages over the members. The noise averages down as the square root of
`M`, and the spread across members gives its standard error.

### Definition of informative

At each horizon (default days 1, 3, 5, 7) the tangent of an objective is
**informative** when

- the ensemble-mean finite difference is **resolved**: its magnitude is at
  least `noise_multiple` (3) times its standard error; and
- the tangent is finite, has the same sign as that mean, and lies within a
  `factor` (2) of it: `1/factor <= tangent / mean <= factor`.

At a horizon where the mean is not resolved the response cannot be measured by
the ensemble. The check reports it as *unresolved*, which is neither a pass nor
a failure. A pair that is resolved but not informative, or whose tangent is not
finite, fails. The check is how a change to the model's differentiability is
scored: the number of informative pairs, and the horizon at which they stop.

### What the engine does

`jcm.sensitivity_check.run_check` takes a `Rollout`, an initial state and
carry, a base control value and a direction, and does the following.

- One tangent rollout along the direction on each of the first
  `tangent_members` members (default 1), each from the initial state that
  member's finite differences start from. If a tangent goes non-finite the
  step is recorded and that tangent stops; the finite differences carry on and
  fill every horizon. The tangent of the check is the median over the
  members' tangents. A tangent can be dominated by a single column for a few
  steps, and the step at which that happens differs between trajectories that
  differ by round-off, so one tangent is a noisy estimate of the derivative in
  the same way one finite-difference pair is. A median over trajectories
  discards a burst on a minority of them; a mean would be dragged by it. The
  median is formed from the members that are finite at the horizon, and the
  horizon is reported non-finite when fewer than `ceil(n / 2)` of the `n`
  tangent members are finite there, so a median is never formed from a
  minority. Every member's own tangent is kept (`tangent_by_member`), and
  `single_informative` counts, per objective and horizon, the members whose own
  tangent would pass the informative test; the summary shows it as `k/N`. Each
  extra tangent member costs one more tangent rollout, about three forward
  runs.
- Two primal rollouts per member, at `theta +- h d`. Member 0 is unperturbed;
  member `m` adds nodal white noise of standard deviation `amplitude * 250 K`
  (default `amplitude = 1e-6`, 2.5e-4 K), spectrally truncated, to the
  temperature of the dinosaur state, with seed `seed + m`. The
  `DynamicalCore` protocol has no state-perturbation hook, so another backend
  needs one (or the `perturb=` argument of `run_check`).
- The noise twin: the unperturbed objective of each member is the midpoint of
  its two runs, equal to the objective at `theta` up to a curvature term of
  order `h**2` that is far below the weather noise it measures. Its spread across
  members is reported next to the finite difference, so the divergence of the
  members is measured, not assumed. With a single member, one extra rollout
  from a perturbed state supplies the twin that the resolution test needs.
- The growth of the dycore-state tangent at each horizon relative to the first
  horizon, and the first non-finite step. The growth is reported per state
  leaf, each leaf's tangent RMS against its own value at the first horizon,
  because the leaves carry different units: a number concentration per
  kilogram sits ten or more decades above a mixing ratio, so an unscaled norm
  over the whole state would report the number tracers alone. The summary
  prints the median over leaves and names the leaf that grew most, which is
  where an amplifier acts.

The verdict arithmetic is a pure function of numbers (`verdict`), tested on
hand-made values. The result is a dataclass with `to_dataset()`, an
`xarray.Dataset` with dimensions `objective`, `horizon`, `member` and
`tangent_member`, and a
`summary()` table for the log.

### Objectives

Objectives are generic reductions; nothing in them is specific to an
experiment. Each is an area-weighted mean over the Gaussian weights of the
horizontal grid, global or over a latitude and longitude box (a box mean divides
by the weight inside the box): a per-column diagnostic addressed by a dotted
path into the physics carry (an attribute or a dict key per segment; a leading
`-` subtracts), the column burden of tracers (mixing ratio times air density
times layer thickness), the column water vapour, and the precipitation rate.
A path or tracer that the selected preset does not have fails at start-up with
the names that are available, which is what a JAM-only objective does on
another preset. Radiation-derived diagnostics are those of the last radiation
solve, so they change in steps every radiation interval; the tangent, the
finite differences and the twin see the same staircase.

### The Hydra run mode

The check is a run mode of the CLI, `run=sensitivity`, configured by the
`sensitivity` config group (`jcm/config/sensitivity/default.yaml` documents
every key):

```bash
python -m jcm.main +configuration=t63-echam-2m run=sensitivity \
    sensitivity=sst-offset init=from_state init.file=<warm state> \
    run.start_time=2000-12-31
```

`run=sensitivity` composes the `sensitivity` group itself (at the top level of
the config), so the key does not exist in the composed config of any other run
mode and the provenance hash of an ordinary run does not depend on it. The
forcing coverage window is `[start, start + max(horizons_days)]`, not
`run.total_time`: `Rollout` never runs `Model.run`, so the horizons are the
run length.

The control is `forcing_offset`, `forcing_scale` (optionally over a box, and
over named entries of a dict-valued forcing) or `parameter` (optionally
`relative`, so the finite difference is per fractional change, and over a box).
Five named configurations ship: a uniform SST offset; the Tiedtke-Nordeng
conversion coefficient of cloud water to precipitation; the Sundqvist critical
relative humidity; the sea-salt emission scale over a stratocumulus box; and
the anthropogenic SO2 emission scale over East Asia. The three two-moment
configurations take the median over six tangent trajectories, and the two
aerosol ones run at fixed meteorology with every term kept and take the median
over three; the sea-salt one scores it against sixteen free-running members,
which its cloud objectives need (see {doc}`bounded_multi_step_derivatives` for
what each gives over a week and why).

The mode writes the result dataset into the run directory and the summary to
the log. With `acceptance.enforce: true` it then raises, after the dataset is
written, listing the objective and horizon pairs that are resolved but not
informative or whose tangent, the median over the tangent members, is not
finite. A tangent that goes non-finite on a minority of the members does not
fail the run; the summary reports its first non-finite step.

An objective spec may carry `enforce: false` together with a `known_gap` naming
the reason: a tracked gap (for example the McICA cloud occurrence, which has no
cover derivative), or a response the configured ensemble resolves too
marginally for one run to decide (the cloud objectives of the sea-salt
configuration). Such an objective stays in the table, the summary (marked
`(not enforced)`) and the dataset (`enforced`, `known_gap`), but its pairs
cannot fail an enforced run, so a use case with a known gap can still be
enforced. The exemption must name its reason, and a `known_gap` on an enforced
objective is an error.

### Reading the result

Three outcomes are expected and each means something different.

- Informative at every resolved horizon: the tangent is the response the
  ensemble measures, and a gradient-based use of it is justified at that
  horizon.
- Informative early and not later: the tangent follows the response until
  the perturbation of the trajectory dominates it. The horizon at which this
  happens is the horizon up to which a gradient of that objective is usable.
- Unresolved: the ensemble could not measure the response either, so nothing
  is claimed. Lengthen the ensemble, enlarge the step, or choose an objective
  with a larger signal.

The finite-difference step has to be large enough that a difference of two
float32 runs is above rounding and small enough to stay in the linear range of
the response. Each named configuration states its step and why.
