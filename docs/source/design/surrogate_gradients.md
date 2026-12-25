# Reference-exact values with surrogate gradients

The physics ported from ECHAM and SPEEDY is piecewise. Cloud cover is clipped
to `[0, 1]`, the phase of new condensate is chosen by a temperature threshold,
a fall speed follows a power law whose slope is infinite at zero. Many of these
points lie inside the range the model visits at every step.

Two requirements pull in opposite directions there.

- **Fidelity.** The forward model has to be the reference formulation. The
  climate is validated and tuned against it, and a smoothed clip or a blended
  switch is a different model: a cover that never reaches exactly zero keeps
  condensate in cells the reference clears.
- **Differentiability.** The derivative of the reference formulation is
  useless at exactly these points. On a plateau it is identically zero, so an
  optimiser cannot see that a clipped quantity would respond. At a singular
  point it is unbounded and overflows a multi-step adjoint. Across a switch it
  ignores the switching variable.

`jcm.physics.surrogate_gradient.with_surrogate_gradient(exact, surrogate)`
meets both. The returned function evaluates `exact` and nothing else, so its
value is the reference's bit for bit. Its derivatives, in forward and reverse
mode and at every order, are those of `surrogate`, obtained by differentiating
`surrogate` itself.

This is the arrangement operational variational assimilation uses: the
nonlinear model runs the full physics, and the tangent-linear and adjoint
models run a regularised version of it (Janisková and Lopez 2013, *Linearized
physics for data assimilation at ECMWF*, in *Data Assimilation for
Atmospheric, Oceanic and Hydrologic Applications*, vol. II, Springer). In
machine learning it is the straight-through estimator (Bengio et al. 2013,
arXiv:1308.3432).

## When to use it

Use it where the reference derivative carries no usable information inside
the active range:

| Shape | Reference derivative | Example |
|---|---|---|
| Plateau of a clip or a `max` | identically zero | cloud cover clipped to `[0, 1]` |
| Threshold switch | zero with respect to the switching variable | ice or liquid chosen by temperature |
| Singular point | unbounded | `x ** 0.16` as `x` goes to zero |

Do not use it for an ordinary kink, where the derivative exists on both sides
and is bounded: automatic differentiation already returns a one-sided
derivative there and nothing is gained. Do not use it where the smooth form is
needed for the forward model to be well defined, such as a floor under a
denominator. That is a property of the value, and it stays in the value.

## Rules

1. **The derivative is a function's derivative, and there is exactly ONE of
   it.** `surrogate` is a named, smooth function next to `exact`. No
   hand-written slopes, and no mixing-and-matching a different surrogate per
   argument of a multi-argument `exact`: a tangent assembled from different
   functions' partials is not the gradient of any single smooth function, so
   its Hessian need not be symmetric and nested `jax.grad` becomes
   order-dependent (jax-gcm#1087 tried exactly this for `demott2010_inp`'s
   `n_aer_coarse ** exponent` and it was wrong for that reason, not fixable
   by patching the wrapper: `∂/∂exponent = n**exponent·log(n)` pins the
   surrogate to `n**exponent + c(exponent)` on any region where it must hold
   exactly, whose `∂/∂n` is then the UNBOUNDED exact one — the three demands
   "exact ∂/∂exponent", "bounded ∂/∂n" and "one consistent function" cannot
   all hold at once). Where one argument's true derivative is singular and
   another's is exact, pick the region instead: `exact` is usually already
   piecewise (a `where` on the singular argument), and the SAME single
   surrogate can differ by region too, as long as it is the one function
   whose derivative both arguments' tangents come from in each region (see
   `demott2010_inp` below: zero in both partials where the value is
   identically zero, one shared floored surrogate elsewhere).
2. **The width is static.** A smoothing width changes the derivative and not
   the value, so a gradient with respect to it has no meaning. It is a
   `pytree_node=False` field of the scheme's parameters, reachable from a
   Hydra override like any other field. Zero selects the reference
   derivative: the caller then calls `exact` directly.
3. **One surrogate per shared quantity.** Apply it where the quantity is
   formed, not where it is used. Every term of a budget that reads a clipped
   cover then sees the same derivative, and the tangent-linear budget closes
   as the nonlinear one does. A tendency per unit air mass is formed as an
   extensive ledger divided by the mass, and only the ledger is the
   surrogate's: a budget weights the tendency by a mass that is itself an
   argument, so a wrapped tendency would leave `Σ δm·(exact − surrogate)` in
   the budget's tangent wherever the two values differ. Differentiate the
   division by the mass exactly (`tiedtke_nordeng.py::_with_column_surrogate`).
4. **Three tests.** `jcm.testing.check_surrogate_gradient` checks that the
   value equals `exact`'s exactly, that both derivative modes equal
   `surrogate`'s, and that they are adjoint. `check_gradients` on `surrogate`
   alone checks that the surrogate is smooth. A third test bounds the
   distance between `exact` and `surrogate`, which is what makes the
   gradient relevant to the model that runs.
5. **The science page says so.** Each use is a `differentiability` choice
   recorded in the process section of `docs/source/science/`, with the
   surrogate and its width.

## Chains of decisions

A quantity that is on only when several switches all pass is a product of
their 0/1 values, and the product rule gives it no derivative where two or
more of them are 0: each factor's surrogate slope is multiplied by another
factor's zero. Weight each link only where the links before it passed,
``w = s1·where(s1, s2·where(s2, s3, 1), 1)``. The value is the same product;
where the chain fails, its derivative is that of the first switch that failed,
which is the decision that turned the quantity off.

That derivative is the quantity's as if the later links had passed, so the
chain needs the quantity to be one the scheme could produce then. A flux
proportional to the variable a later link tests is not: behind SPEEDY's
shallow-convection test `drh >= 0` the flux `a_shc·drh` is negative where the
test fails, and a chain through it hands the tangent a reversed flux. A block
like that is one surrogate whose smooth function evaluates each branch as the
scheme does (`speedy_vdiff._pbl_moisture_flux`).

## Holds

Some derivatives are neither zero nor unbounded but are real only over a range
smaller than any perturbation the model makes in a step: a ratio whose
numerator is a rounding unit, a rate that depends on a trace of a species
beside the flux that is about to overwhelm it. For these the derivative is
cut, not replaced: a factor is wrapped in `jax.lax.stop_gradient` where it is
unresolved, so the value is the reference's bit for bit and the remaining
factors keep their exact derivatives. There is no surrogate function, and the
rules above do not apply to it, except that

- the **region** where the factor is held is a static threshold, a
  `pytree_node=False` field of the scheme's parameters with the reference
  derivative one override away, and the held factor is selected with
  `jnp.where(unresolved, stop_gradient(x), x)`, so the derivative is exact
  everywhere else;
- the hold is **local to one factor of one expression**: the quantities it
  multiplies (a mass flux, a layer depth) keep their derivatives, and the
  tendency stays a function of every argument it had;
- the page of the process in `docs/source/science/` records the threshold, the
  size of the slope it removes and the finite-difference evidence that the
  slope is not one the model follows.

It is the device of [](finite_derivatives.md), where a quantity is held below a
floor, applied to a factor whose value is large and whose slope is not meaningful.
Why a multi-step derivative holds such a factor is in
[](bounded_multi_step_derivatives.md).

## Where it is used

| Site | Exact value | Surrogate | Width |
|---|---|---|---|
| Lohmann 2M droplet floor and excess droplets at freezing (`clouds/cloud_utils.py::cdnc_floor`) | `max(n, f)` | `f + w * softplus((n - f) / w)` | `cdnc_floor_width` in m⁻³, zero by default |
| Tiedtke ascent test, each interface (`convection/tiedtke_nordeng/switches.py::ascent_test`) | `cuasc`'s `pqu < zqold`, `zbuo > 0`, `pmfu ≥ 0.01·pmfub` (`mo_cuascent.f90:442-451`) | product of a rescaled logistic of the condensate and logistics of `zbuo` and of the flux fraction | `ascent_condensate_width` and `ascent_buoyancy_width` 0 by default (the step, zero derivative: plume on/off gates; positive widths in kg/kg and K select the logistic), `ascent_mass_flux_width` 2e-3 |
| Tiedtke precipitation onset (`updraft.py`) | `zpbase − paphp1 ≥ zdnoprc` (l.454-455) | logistic of the depth excess | `precip_onset_width` 2000 Pa |
| Tiedtke cloud-base level (`tiedtke_nordeng.py::_convection_surrogate`) | first reachable condensing, buoyant interface | complete neighboring columns interpolated at the dry parcel's saturation crossing | `cloud_base_interpolation=True` (off by default); no tunable width |
| Tiedtke downdraft start (`downdraft.py::find_lfs`) | highest eligible negatively buoyant mixture | neighboring starts interpolated at zero mixture buoyancy, each carried through closure and the final ledger | `lfs_interpolation=True`; no tunable width |
| CAPE/CIN diagnostic LFC and EL (`switches.py::cape_cin_window`) | first contiguous buoyant layer at or above cloud base | logistic first-layer window and softplus positive/negative work | `cape_buoyancy_width` 0.01 m/s²; diagnostic only |
| Tiedtke deep/shallow type (`tiedtke_nordeng.py::_convection_surrogate`) | `zdqcv > zhelp` (`mo_cumastr.f90:571-574`) | logistic blend of complete shallow and deep columns, opt-in | `deep_convergence_width` 0 by default (reference derivative); positive widths in kg m⁻² s⁻¹ |
| Tiedtke `zlo1` gate (`tiedtke_nordeng.py`) | `zdqpbl > 0` and `zqumqe > zdqmin` (l.563-566) | logistic, and logistic relative to `zdqmin` | `sub_cloud_supply_width` (kg m⁻² s⁻¹) and `cloud_base_excess_width` (fraction of `zdqmin`), both 0 by default (plume on/off gates: the reference derivative) |
| Tiedtke `ldcum` | the chain `zlo1` → first ascent → final ascent (`mo_cuascent.f90:541`) | the links' surrogates, chained as above; it weights the whole ledger and the published mass fluxes | – |
| DeMott (2010) INP, `n_aer_coarse ** exponent` (`clouds/lohmann_2m/deposition_freezing.py::demott2010_inp`) | the fractional power, 0 at `n_aer_coarse <= 0` | `where(n_aer_coarse > 0, max(n_aer_coarse, floor) ** exponent, 0)` -- ONE function; at `n_aer_coarse <= 0` the value is identically 0 for every `exponent`, so both partials are exactly 0 there (not DeMott's own, since the fit does not apply); for `0 < n_aer_coarse`, including below the floor where the fit is itself undefined, both partials are this one surrogate's | `_DEMOTT_N_AER_FLOOR_CM3` 0.01 cm⁻³, the fit's own calibration floor |

The cloud cover and the one-moment microphysics use it as recorded in their
science pages.

Three sites of the cloud and convection schemes hold a factor in the derivative (see "Holds" above); each is
static configuration with the exact derivative one override away. On a
term-list preset the Hydra keys are
`+physics.terms.tiedtke_convection.params.<field>=...` and
`+physics.terms.lohmann_2m_microphysics.params.<field>=...`.

| Site | Exact value | Held factor | Region, default, exact derivative |
|---|---|---|---|
| Tiedtke organized-detrainment cap `zodmax` (`convection/tiedtke_nordeng/updraft.py::organized_detrainment_cap`) | `max((zhcbase − zmse)/znevn · Δp/ρ · pmfu, 0)` (`mo_cuascent.f90:375-382`) | the moist-static-energy ratio `(zhcbase − zmse)/znevn`, whose numerator is two energies of about 3e5 J/kg and can be one float32 rounding unit; the cap still scales with the mass flux and layer depth | where `\|zhcbase − zmse\| < organized_detrainment_hold_gap · \|zhcbase\|`, gap 1e-5 (3.5 J/kg); `organized_detrainment_cap_derivative=True` by default, `False` differentiates the ratio everywhere |
| 2M ice sedimentation, speed of the incoming ice (`clouds/lohmann_2m/sedimentation_melt.py::sedimentation_ice`) | ECHAM's single fall speed per layer, from the mean crystal mass of the ice already there (`mo_cloud_micro_2m.f90:2206-2248`), applied to the ice falling in from above | that speed, as applied to the incoming ice: the hold-up of the incoming flux keeps its exact slope in the flux, the resident trace the slope of its own decay | where resident ice is under `sediment_inflow_hold_share` (1 %) of resident plus incoming ice of the step; `sediment_inflow_speed_held=True` by default, `False` is exact; not read when `sediment_inflow_at_own_speed` is on |
| 2M snow collection (`clouds/lohmann_2m/precip.py::precip_formation_cold`) | riming and accretion rates proportional to `zxsp**0.8125` (`mo_cloud_micro_2m.f90:3253,3292`) | the snow mixing ratio `zxsp` inside those two rates | where `zxsp` is under `snow_collection_trace_hold`, 1e-8 kg/kg; 0 disables the hold |

The modal aerosol (M7) holds two factors and differentiates two table lookups
through a surrogate. All four are static, change no value, and are set on a
factory preset with `++physics.jam_microphysics_options.<name>=...` (the
microphysics) and `++physics.jam_optics_interpolated_derivative=...` (the
optics). The microphysics ones live in the `m7-jax` core, in releases after
0.2.0; with a core that lacks one the adapter warns and runs that derivative
exact.

| Site | Exact value | Held factor | Region, default, exact derivative |
|---|---|---|---|
| M7 nucleation-mode coagulation (`m7-jax` `step_all_soa`, `m7_dnum`; adapter `aerosol/jam/microphysics/m7_jax.py`) | residents and new particles coagulate together with kernels at the residents' radius `(mass/number)^(1/3)` | the residents' step-start radius and density | where the residents hold under `resident_hold_share` (0.1) of the mode after the step's nucleation: the survival of the new particles then has a slope of survivors over the trace with respect to the trace (4.4e6 for residents of 4e-6 cm⁻³ beside 500 new cm⁻³), real only for perturbations the size of the trace; 0 is exact |
| M7 insoluble-mode radius (`m7-jax` `properties.py::_insoluble_geometry_soa`) | count-median radius and density of the Aitken, accumulation and coarse insoluble modes from their mass and number | that radius and density | where the radius is at or below `insoluble_residue_hold` (0.1) of the mode's lower size bound. The insoluble modes are never repartitioned, so settling and ageing can leave number with a residue of mass (a coarse mode of 232 kg⁻¹ at 2.3 nm); the ageing transfer, whose coating threshold goes as radius², then has a slope of 6.9e6 with respect to the residue, against 610 and 122 for perturbations of 10 % and 50 % of the tangent; 0 is exact |

| Site | Exact value | Surrogate | Width |
|---|---|---|---|
| M7 water uptake (`m7-jax` `properties.py::_growth_lookup`, `m7_kappa`) | growth factor at the nearest node of the kappa table in temperature, humidity, dry radius and kappa: piecewise constant, exact derivative zero | the table's slope at the node read (central differences of the neighbouring nodes, precomputed with the table) times the derivative of the continuous index positions; equal to the slope of the multilinear interpolant averaged over the two cells around the node | none: `interpolated_growth_derivative=True` by default, `False` is exact |
| HAM aerosol optics (`aerosol/jam/optics/ham_mie_tables.py::ham_rad_fitplus`, `mo_ham_rad.f90::ham_rad_fitplus`) | extinction, single-scattering albedo and asymmetry at the nearest node of the Mie table in size parameter and refractive index: piecewise constant, exact derivative zero | the same construction (`node_slope_table`; the extinction, a power of the size parameter, is differenced in its logarithm), read with one gather at the lookup's own indices | none: `jam_optics_interpolated_derivative=True` by default, `False` is exact |

The two lookups share one argument. A finite change of the aerosol moves cells
across table nodes and changes the optical depth in proportion (0.143 and
0.149 per unit SO2 emission scale at steps of 10 % and 50 %), while inside a
bin nothing changes, so a tangent through the lookups sees the particle number
and nothing of the size or the water: 0.45 of the one-step optical-depth
response. With the node slopes it is 1.00 to 1.05.

The slope each hold removes is real only over a perturbation of the factor's
own size, which no step supplies: the held ratio's slope exists over about
1e-5 K; the sedimentation hold-up's slope is steep for perturbations below the
resident mass and a hundredth of its size at a thousand times it; the snow
rate's forward finite difference is 0.056 of the derivative at a relative step
of 1e-4. The measurements are in {doc}`bounded_multi_step_derivatives` and in the
science pages ({doc}`../science/convection`, {doc}`../science/clouds_microphysics`).


The Tiedtke plume on/off gates (the ascent condensate and buoyancy tests, the
deep/shallow type and the two `zlo1` terms) default to width 0, the reference
derivative: a logistic of width w across a decision over a whole plume has
slope (whole-plume tendency)/(4w), which nothing the step controls bounds, so
it can give a multi-step tangent a per-step gain far above one
({doc}`bounded_multi_step_derivatives`). A positive width selects the
surrogate for single-step use. The surrogates that default on have a bounded
slope: `ascent_mass_flux_width` acts where the plume flux is already about
1 % of its base flux, `precip_onset_width` spans about one layer, and
`lfs_interpolation` blends complete solutions at neighbouring levels.

The COSP satellite simulators (`jcm.physics.diagnostics.cosp_cloudsat`, the
optional `cosp` extra) follow the same convention inside `jax-cosp`, whose
`docs/gradients.md` lists the sites and widths. Every simulated cover,
histogram and occurrence frequency is a count of subcolumns passing hard
tests, with the reference value and a derivative of two kinds. A threshold on
a continuous retrieved quantity (a detection limit, a reflectivity class, a
histogram bin edge) has a logistic step's derivative. The SCOPS subcolumn
sampler is not smoothed, because a subcolumn turning cloudy changes its
optical depth by a finite amount: it returns a weight per subcolumn, exactly
one in value, whose derivative is that of the log-probability of the
subcolumn's cloud profile, and every count over subcolumns is weighted by it.
That weight is the only route by which a simulated cover responds to the
model cloud fraction. The radar, MODIS and ISCCP receive it from `jax-cosp`'s
joint driver; the CALIPSO path calls the column stage itself and passes
`subcolumn_weight` on, to `distribute_hydrometeors`, to `lidar_column` and to
the valid-subcolumn count it forms for the pooled GOCCP cover. A statistic
added there from per-subcolumn output has to be weighted the same way, or it
keeps its value and has no derivative in the cloud fraction. The derivative
estimates that of the expected diagnostic over SCOPS draws, not of the sampled
one, with sampling noise that averages down over gridpoints and time steps.

SPEEDY's switches use it through the helpers of
`jcm.physics.speedy.smoothing` (`surrogate_gate`, `surrogate_pos`,
`surrogate_min`, `surrogate_max`, `surrogate_clip01`, `surrogate_sqrt`), each
the hard operation's value with the derivatives of the matching smooth
function. Every width defaults to 0, the reference derivative. SPEEDY's
parameters are `tree_math` structs, which have no static fields, so its
widths are pytree leaves; each surrogate holds its width fixed
(`stop_gradient`), so a gradient with respect to a width is exactly zero, as
for a static one.

| Site | Exact value | Surrogate | Width |
|---|---|---|---|
| SPEEDY humidity trigger (`speedy_convection.py::_humidity_trigger`) | both RH tests `> rhbl`, gating `qdif` (a value jump) | one surrogate for the whole block: a sigmoid gate on the PBL-top test times a softplus surface excess (the surface test is the excess's own sign), so a column failing both tests keeps a derivative; the plume is computed to `ktop1` across the trigger branch so the tangent's column moisture balances its rain | `convection.trigger_smoothing`, an RH fraction (scaled by `qsat`) |
| SPEEDY convective precipitation onset (`speedy_convection.py::_smooth_precnv`) | `max(fuq − fmass·qsatb, 0)`, the plume's cloud-top moisture flux above saturation | `cbmf · softplus(unit_excess)`, the onset per unit cloud-base mass flux: a switched-off plume sits exactly on the hinge's corner, where AD's tie rule gives its tangent half the plume's rain, in either sign of the excess; per unit, the corner has the plume's own rain yield (at width 0 the reference's right-hand derivative) and a running plume keeps the reference derivative | `convection.precnv_smoothing`, g/kg per unit cloud-base mass flux |
| SPEEDY grid-point-storm heating cap (`speedy_condensation.py`) | `min(-dqlsc, cap)` | hyperbolic minimum | `condensation.cap_smoothing`, a fraction of the cap |
| SPEEDY cloud cover (`speedy_shortwave.py::clouds`) | RH hinge and max over reference levels, the `pmaxcl` cap, `sqrt(max(eps, pr))`, the saturation at 1, the stratocumulus clips | softplus / hyperbolic min-max / softplus-pair clip; for the square root, `sqrt(pr+ + (w*pmaxcl)²)`, whose slope is bounded by `1/(2*w*pmaxcl)` where the reference's reaches ~1.6e4 per mm/day in drizzle | `shortwave_radiation.cover_smoothing`, a cover fraction |
| SPEEDY soil-moisture-limited evaporation (`speedy_surface_flux.py`) | `max(wetness*qsat - q, 0)` and its `evap > 0` activity weight in the skin balance | softplus and its sigmoid derivative | `surface_flux.evap_smoothing`, g/kg |
| SPEEDY shallow convection and moisture diffusion (`speedy_vdiff.py::_pbl_moisture_flux`) | at the lowest interface, `dmse >= 0` (jcm: `> 0`, differing only at a tie) choosing shallow convection `a_shc·max(drh, 0)` or moisture diffusion `a_vdi·drh` where `drh > drh0` (value jumps); the same onset above the PBL | one surrogate for the lowest interface's moisture flux: the two regimes crossfaded by a sigmoid in `dmse`, shallow convection's `max(drh, 0)` a softplus and the onset a sigmoid, so the `dmse` derivative is the jump the flux makes and is zero where neither regime carries a flux (below); sigmoid gates for the onsets above; softplus for the one-sided heat flux | `vertical_diffusion.mse_gate_smoothing` J/kg, `rh_gate_smoothing` an RH fraction |
| SPEEDY boundary-layer condensation threshold (`speedy_condensation.py`) | `max(rhref[-1], rhblsc)`, the bottom level's threshold: the losing side (`rhblsc`, or the profile's `rhlsc` and `drhlsc`) has no derivative there, and below the profile value `rhlsc − drhlsc·(1 − σ²)` `rhblsc` has none at all | hyperbolic maximum | `condensation.bl_threshold_smoothing`, an RH fraction |
| SPEEDY stability correction (`speedy_surface_flux.py::_smooth_clipped_excess`) | the surface-to-air excess clipped to `+dtheta` and, after the `astab` damping, to `−dtheta`: the factor is `1 ± fstab` on the plateaux, with no derivative in `dtheta` | one smooth clip of the damped excess: hyperbolic minimum at `+dtheta`, hyperbolic maximum at `−dtheta`, continuous through zero excess (the damping's kink stays) | `surface_flux.stability_smoothing`, K |
| SPEEDY convection surface-pressure switch (`speedy_convection.py::_smooth_mass_flux_pressure_factor`) | `psa > psmin` masking `qdif`, and `psa·min(1, (psa − psmin)·2/(1 − psmin))` on the cloud-base mass flux: no derivative in `psmin` below the switch or above the cap, which at the default `psmin` is everywhere the surface pressure exceeds 900 hPa | one softplus-pair ramp in surface pressure carrying the switch (the factor is 0 at and below `psmin`); the mass flux is formed from the unmasked excess so the derivative reaches the plume, as for the trigger. The switch and the trigger are independent decisions multiplied together, so a column failing both keeps a zero derivative in each | `convection.psmin_smoothing`, normalised surface pressure |

The square root is the singular-point case: in a multi-step adjoint of a
high-resolution coupled run its reference slope produced isolated grid-point
sensitivities orders of magnitude above their neighbours wherever it barely
rained.

The vertical diffusion's regime split is the case of a jump between two
branches. Its smooth function crossfades the branches as the scheme evaluates
them, so the derivative across the switch is the jump the flux makes, and none
where crossing it changes nothing. Assembled decision by decision instead
(each branch's sigmoid gates chained), it gave a column just below the switch
with `drh < 0`, where neither branch carries a flux, the derivative of a
reversed shallow-convection flux: in the tangent-linear model a positive
feedback on the bottom humidity, since `dmse` grows with it. On T30 L8 twin
forecasts at `mse_gate_smoothing` = 200 J/kg, a column that stayed within a
width or two of the switch for four days multiplied the model's humidity
tangent 2–10× every 12 hours, and the whitened 14-day tangent grew 4–220×
with the forecast bit-identical. The feedback's gain falls as 1/width: the
same derivative grew it up to 7×10⁴-fold at 50–100 J/kg, and stayed within
11 % only from about 500 J/kg. The crossfade of the jump the flux makes
keeps the 7- to 14-day tangent within 4 % of the width-0 one from 200 to
2000 J/kg in seven members, and from 50 J/kg in the two members the
decision-by-decision derivative grew. Across the switch,
shallow convection dries the bottom layer faster than the diffusion does
wherever `a_shc > a_vdi` (at the default relaxation times, unless deep
convection halves `a_shc` under an inversion with `qsat[kx]` below about
0.64·`qsat[nl1]`), so the jump damps the bottom humidity's tangent rather
than feeding it. Where it reverses, the switch repels the forward model too,
which leaves it rather than lingering, and the tangent's growth there is a
sensitivity of the model rather than of the surrogate.

### Tiedtke column choices

The cloud-base index controls the parcel, sub-cloud moisture budget, closure,
ascent and downdraft. Giving the index a fractional value would not change
the integer gathers and masks downstream. Instead, `_convection_surrogate`
runs the complete column with each of two neighboring cloud bases and blends
all floating-point tendencies and state outputs with the same weight.

Let `k` be the first reachable condensing interface and `k+1` the interface
below it. With dry-parcel humidity excess `d = q_parcel - q_sat(T_dry, p)`,
the weight of the lower candidate is
`w = d[k] / (d[k] - d[k+1])`. This is linear interpolation of the saturation
crossing, with `d[k] >= 0` and `d[k+1] <= 0`. At a base-level change, the
two adjacent interpolants meet at their common candidate column. The
interpolant is continuous there when the other decisions are unchanged;
its one-sided slopes can differ. No smoothing width is needed. The dry
parcel and saturation calculation are the same ones used by `cubase`.

An absent or inhibited surface cloud base is not extrapolated, and the
lowest testable interface has no lower candidate. These cases use the
existing column. The forward calculation still uses the exact integer base.
The default `cloud_base_interpolation=False` holds that index fixed in the
derivative; `True` selects the interpolation. The mid-level trigger and other level selections are unchanged. Integer diagnostics still have
no tangent; downstream decisions made from them are not smoothed by this
column surrogate.

`lfs_interpolation=True` applies the same construction to the level of free
sinking. If the first eligible negative-buoyancy mixture is at `k`, the
candidate above it is `k-1`. Its weight is
`-buoyancy[k] / (buoyancy[k-1] - buoyancy[k])`. Both candidates must lie
inside the reference cloud and pass the same rain-supply constraint. No
downdraft is invented for a column with no eligible start. Each candidate
descent feeds its own Nordeng/shallow closure, final ascent, downdraft
cancellation and flux ledger; only those complete outputs are blended.
Interpolating the descent alone would miss its effect on closure and the
integer start-level cancellation. `lfs_interpolation=False` restores the
fixed-start derivative. The wet-bulb calculation already uses the continuous
evaporation-only `cuadjtq` clip, with the ordinary kink at saturation.

The same weight blends every term of the water ledger, including detrained
condensate, surface precipitation and the floor source, so the interpolated
column conserves water. Its tendencies are per unit air mass `m = Δp/g`
(`cp·m` for temperature), and its values differ from the reference column's,
so `_with_column_surrogate` takes from it the tangent of each layer's
extensive ledger `m·X` and differentiates the division by `m` exactly:
`δX = δX_interp + (X_interp − X_ref)·δm/m`. A perturbation that moves the
layer mass, as surface pressure does through the host's interfaces, then
closes the tangent water budget as one at fixed mass does; giving the
reference tendencies the interpolant's own tangent would leave
`Σ δm·(X_ref − X_interp)` in it. The values stay the reference's bit for
bit. The heat tendencies come from each candidate's
existing heat ledger; no heat source is added by interpolation. The other
switches keep their configured surrogates. Finite-difference checks of the
column interpolant isolate these switches with zero widths, and avoid their
remaining kinks. This is not a globally smooth replacement of convection.

Only differentiation evaluates the extra candidates. With both level
interpolations enabled, two cloud-base ascents each feed two downdraft/closure
candidates. Enabling deep/shallow blending doubles these combinations.
The first ascent is shared by the two downdraft candidates. Ordinary forward runs evaluate only the
reference column. The cloud-base candidates, and the downdraft-start
candidates inside each, are scans over rematerialised calculations
(`lax.map` of `jax.checkpoint`), so reverse mode keeps only their inputs and
recomputes one candidate at a time. Evaluated as one batch, every
candidate's residuals are live at once: the compiled two-step ECHAM gradient
of `gradient_finiteness_test` then needs 9.3 GiB of XLA temporaries and
peaks at 16.9 GiB, more than a 16 GB CI runner holds. As scans it needs
2.5 GiB and peaks at 11.7 GiB, about what it needs with neither
interpolation. Rematerialising the calls as straight-line code does not help
the program XLA:CPU compiles, which keeps every recomputation's buffers. The
opt-in deep/shallow pair inside each candidate stays one batch of two.
Column tests check the transition, both derivative modes, state and
parameter sensitivities, and water conservation. The reference
column tests check unchanged forward values in both precisions.

The separate `calculate_cape_cin` diagnostic interpolates neighboring parcel
lifts with the same cloud-base weight. Its LFC/EL surrogate tracks two
probabilities in surface-first order: not yet reaching an LFC (`before`),
and being inside the first buoyant layer (`active`). At a level with
`p = sigmoid(buoyancy / cape_buoyancy_width)`,
`active_new = p * (before + active)` and `before_new = (1-p) * before`.
This ends each path at its first EL; a second buoyant layer cannot restart
it. CAPE integrates positive work using softplus. CIN integrates negative
work before the LFC, weighted by the probability of a later LFC, so the
zero-width limit retains the reference's zero CIN when there is no LFC.
The 0.01 m/s² default corresponds to about 0.3 K virtual-temperature excess
at 300 K. It sets a diagnostic transition scale, not a change in the running
scheme's in-plume closure. Set it to zero to use the exact LFC/EL window.
Enumeration of all paths in a five-level column independently checks the
window. Full parcel-lift tests cross cloud-base and EL boundaries, verify
both derivative modes, and retain exact forward CAPE/CIN values. The
approximation does not guarantee descent of every discontinuous objective.

The Tiedtke deep/shallow surrogate is opt-in because the tested moisture
convergence includes `(q_now - q_after_physics) / dt`. With the previous state
held fixed, a fractional change in specific humidity can span many surrogate widths.
The logistic's maximum slope is `1 / (4 * width)`, so a narrow width can add a
large artificial sensitivity even where the forward model stays in one regime.
Increasing the width reduces this contribution but does not make it the local
derivative of the forward model. A positive width now blends complete shallow
and deep columns, including their different closures and final ledgers, instead
of only blending entrainment while holding the closure's integer type fixed.
This makes the switching term proportional to the difference between the two
column outputs. It does not make a narrow width well conditioned. The default
`deep_convergence_width=0` gives no gradient through a change of type. The
forward switch is still discontinuous at the boundary.

A positive width opts into the complete-column logistic derivative
(`ConvectionParameters.default(deep_convergence_width=w)`, or the Hydra
override `+physics.terms.tiedtke_convection.params.deep_convergence_width=w`).
No width is recommended. The tested quantity moves by about 0.07 kg/m²/s for a
unit relative change of humidity and by 10⁻⁵ to 10⁻⁴ kg/m²/s from step to
step. At a width of 2×10⁻⁷ kg/m²/s, measured on every column of a T63L47 warm
state over three steps, the term's humidity derivative is up to 2.7×10⁵ times
the largest forward value in columns within a few widths of the test, and at
two of four columns examined it has the opposite sign to the converged finite
difference; with the width at 0 the derivative at the worst column equals
the finite difference.
The other running-scheme widths keep their defaults. To select reference derivatives for
all Tiedtke decisions in Python, use
`ConvectionParameters.default(cloud_base_interpolation=False, lfs_interpolation=False, **{name: 0.0 for name in SURROGATE_WIDTH_FIELDS})` (`cloud_base_interpolation` is already off by default),
with both names imported from `jcm.physics.convection.tiedtke_nordeng.types`.

## What a user has to know

The gradient is not the derivative of the value. A finite-difference check of
the whole model disagrees with automatic differentiation wherever a
surrogate is active, by design.

For first-order optimisation and variational assimilation, a surrogate can
provide a search direction where the reference derivative is zero. It does
not guarantee a descent direction for the forward model: its magnitude and
sign must be checked for the chosen objective. Methods that compare the
predicted and the actual change of the cost are also affected. A line
search with a curvature condition, or a trust-region ratio, can reject a good
step because the two differ near a switch. Setting every width to zero
recovers the reference derivative for such a method, at the price of the
plateaux and singular points described above.
