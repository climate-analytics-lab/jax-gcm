
# JAX Gotchas

## VMap

When using `vmap` in JAX, there are some gotchas to be aware of. One common issue is with scalar values that are looped over using `vmap`. In such cases, `vmap` treats the scalar as a vector, which can lead to unexpected behavior.

For example: in the original code we passed in one element of a vector called sig and checked its value. When vectorizing over the same function with `vmap` the comparison `sig <= 0.0` because `vmap` considers `sig` as a vector, even though conceptually is a scalar. To work around this, you can use alternative approaches like `jnp.less_equal` or `jnp.where` to handle the comparison correctly.

Here's an updated version of the code snippet:
`qsat = jnp.where(sig <= 0.0, 622.0 * qsat / (ps[0,0] - 0.378 * qsat), 622.0 * qsat / (sig * ps - 0.378 * qsat))`

## If/else statements

We can't have traditional if/else statements that depend on jax types. The solution is fairly straightforward, it requires the use of jax.lax.cond(). This requires you to write a function to execute if the conditional is true and a function to execute if it is false. There is an option to pass an operand to both functions (i.e. a tuple, array, etc). Example use cases can be found in surface_flux.py (this works for both forward passes of the function and gradients).

```
flag = True
def pass_fun(operand):
    return operand

def update_fun(operand):
    t, s, u, v = operand
    # some operations inserted here

    return (t,s,u,v)

t,s,u,v = jax.lax.cond(flag, update_fun, pass_fun, operand=(t,s,u,v))
```

## Gradients that are NaN or infinite where the forward pass is fine

Reverse-mode AD differentiates *every* branch, including the one a
`jnp.where`/`jnp.clip` discards, and applies the mask afterwards. So a guard
that makes the forward value finite does nothing for the gradient if the
guarded expression is singular on the untaken branch. Four shapes of this
were found across the ECHAM physics by `jcm.testing.check_gradients` (#820);
each had a correct forward value and a NaN or infinite derivative at an
ordinary operating point:

1. **Masked infinity.** `jnp.clip(a / jnp.maximum(jnp.abs(x), 1e-30), 0, 1)`
   where `x == 0`: the quotient's partial is `a / 1e-60`, which is `inf` in
   float32, and the clip's zero mask multiplies it — `0 * inf = nan`. The same
   happens to `jnp.exp(big)` evaluated on the branch a `where` discards.
2. **Tie at zero.** `jnp.sqrt(jnp.maximum(x, 0.0))` at `x == 0`: both
   arguments of `maximum` tie, JAX splits the derivative half to each, and
   half of `sqrt'(0) = inf` is still `inf`. Zero TKE is an ordinary state
   (laminar layer, cold start, zero-initialised carry), so this fires.
3. **Cone tip.** `jnp.sqrt(u**2 + v**2)` at `u = v = 0` (a calm column): no
   derivative exists there and AD returns `nan`.
4. **Float32 range in the derivative, not the value.** Before jax 0.12.1 a
   quotient's tangent is formed as `-num * den**-2`. For `(h*c) / (k*T)` the
   denominator squared, `(1.38e-23 * 250)**2 ~ 1e-41`, is below float32's
   smallest normal, so `dB/dT` is `inf` at *every* temperature; the same
   square is `inf` for a product of CGS constants near `1e36`. In general
   `den**-2` leaves float32 for every `|den|` below `2**-63 ~ 1.08e-19` or
   above `~1.8e19`, although `num / den` itself is an ordinary number, and a
   zero numerator or cotangent meeting that `inf` is `nan`. `import jcm`
   therefore registers jax 0.12.1's rule, `(dnum - q * dden) / den` with
   `q = num / den`, on every older jax (`jcm/_jax_division_rule.py`), so a
   division in jcm, or in any package differentiated through it, never forms
   the square. Two things are left to the author:
   - *Constants.* Fold products of physical constants in Python (float64) at
     module level, so the traced expression only sees the O(1)-O(1e6)
     physical variable (`HC_OVER_K / T`); a float32 product such as
     `XWW**2 * HEAT**2` can overflow as a value, not just as a derivative.
   - *Near-empty reservoirs.* `1 / den` is still as large as the denominator
     is small. A ratio, radius or fraction of a reservoir that is all but
     empty (a mode with no aerosol in it, a clear cell's cloud water, the
     rain flux below an evaporated shaft) has a true derivative of
     `1e20`-`1e38`, which means nothing physically and overflows a few
     operations later. A floor sized in float64 (`1e-30`, `1e-154`) keeps the
     value finite and does nothing for this.
   Rounding noise reaches these bands as readily as physics does: a compiled
   XLA program can leave a `~1e-29` residue where eager execution rounds to
   exactly zero, so a mask on `x > 0` is on in one and off in the other. A
   gradient that is NaN under `jit` but finite eagerly, with no NaN in
   `jax_debug_nans`' de-optimised rerun, is a compiled-program rounding
   difference; localise it by removing terms from the jitted step and by
   `XLA_FLAGS=--xla_disable_hlo_passes=algsimp` (or `fusion`).

The house idiom is the **double `where`**: make the *argument* safe before the
singular operation, then mask the result, so the singular function is never
differentiated at the singular point in either AD mode:

```python
safe_x = jnp.where(x > 0.0, x, 1.0)                 # untaken branch is benign
y = jnp.where(x > 0.0, jnp.sqrt(safe_x), 0.0)       # sqrt' is only ever taken at safe_x
```

`jcm.guarded_math` packages it for the operations that need it, and adds the
answer to the near-empty reservoir. Each function returns the value of the plain floored or
masked expression, and a derivative that is the true derivative
above a `hold` threshold and exactly zero at and below it:

```python
from jcm import guarded_math as gm

kappa = gm.masked_divide(vol_kappa, tot_vol, floor=1e-40, hold=EMPTY_MODE_VOLUME)
ssa   = gm.clamped_divide(scat, aod, floor=1e-30, hold=NEGLIGIBLE_AOD)
speed = gm.guarded_hypot(u, v)                      # (3): zero slope at the cone tip
tke_r = gm.guarded_sqrt(tke)                        # (2): zero slope at exactly 0
# a cube root of a ratio, each factor held on its own reservoir
# (``cloud_utils.safe_cbrt_quotient``, as ``lohmann_2m/precip.py`` calls it):
r_mean = safe_cbrt_quotient(raw_numerator, number, valid,
                            numerator_hold=NO_CONDENSATE, denominator_hold=NUMBER_PRESENT_HOLD)
```

`floor` (and `fill`) are the forward code's own guard, kept so that the value
does not change. `hold` is a physical statement, "below this the reservoir is
empty for the scheme's purposes", written as a named constant with its unit and
its reason, and taken from the scheme's own scales (its cloud-present test, its
minimum number, its negligible optical depth), never from the float format.
Below it the intensive quantity is a constant in the derivative, which is what
it is for everything downstream. See `docs/source/design/finite_derivatives.md`.

Check with `jcm.testing.check_gradients(f, args, rtol=...)`. It compares
`jvp` and `vjp` against a central difference whose step is *relative* to each
input leaf's magnitude, so a `stop_gradient`, an integer cast or a masked
infinity on a large-magnitude field cannot hide behind the small ones; with
`reference="adjoint"` and `live_inputs=(...)` it fences finiteness and
liveness where an output is piecewise constant (a level index) and no
difference quotient exists.

## A branch on a rounding residue is evaluated once per consumer

A `jnp.where` predicate computed from a difference of nearly equal quantities
is rounding noise wherever the exact difference is zero, and under `jit` that
noise is not one value: XLA duplicates cheap elementwise producers into every
consumer fusion, and on CPU LLVM contracts multiply-adds differently in each
copy (an operand with a second use cannot be fused), so each consumer can see a
different sign. If two selects read the same predicate and their arms differ
wildly at the threshold, the wind speed and a placeholder `1.0` for instance,
the program mixes the two arms in one cell. `jax.disable_jit()` and a float64
rerun of the *same* column can both look clean, because op-by-op evaluation has
one materialised predicate and the noise is smaller, not absent.

The Lott-Miller SSO energy cap did exactly this (#981): `zdis = 0.5*(|u|² -
|u + dt*a|²)` is 0 at every level without drag, and

```python
zust = u + dt * du; zvst = v + dt * dv
zdis = 0.5 * (u**2 + v**2 - zust**2 - zvst**2)
rescale = zdis < 0.0
s2 = jnp.where(rescale, zust**2 + zvst**2, 1.0)            # consumer 1
zred = jnp.sqrt(jnp.maximum((u**2 + v**2) / s2, 1e-30))
du_new = jnp.where(rescale, (zust * zred - u) / dt, du)     # consumer 2
```

returned 1.8 m/s² on a calm 30 m/s level under `jax.jit` on XLA:CPU (jax
0.10.2) with `du = dv = 0` as runtime inputs, and 0 op-by-op. The optimised HLO
holds the `compare ... direction=LT` in three separate fusions;
`XLA_FLAGS=--xla_disable_hlo_passes=fusion` or `--xla_backend_optimization_level=0`
removes it, `--xla_cpu_enable_fast_math=false` does not.

Write the branch so that every evaluation of it is within round-off of every
other: form the quantity without cancellation (`|u*|² - |u|² = Δu (2u + Δu) +
Δv (2v + Δv)` is exactly 0 for `Δ = 0`), and make the arms agree at the threshold
(`u* · min(1, |u|/|u*|)` instead of a `where` between a rescale and a
placeholder). Suspect this whenever a CPU run blows up where the GPU does not:
compare each term's tendencies `jit` against `jax.disable_jit()` on one state,
then look for the predicate in the compiled HLO
(`jax.jit(f).lower(*args).compile().as_text()`).

## `1 - exp(-x)` cancels; use `-expm1(-x)` instead

`1 - exp(-x)` is the textbook float32 cancellation: for a thin layer or a
weakly-absorbing band (`x` near 0), `exp(-x)` rounds to a float very close to
1, and subtracting it from 1 throws away most of the result's significant
digits — the relative error can be orders of magnitude at `x ~ 1e-4` to
`1e-8` in float32, where a radiation scheme's dry/thin bands actually sit.
`-jnp.expm1(-x)` computes the SAME analytic quantity without forming
`1 - (something close to 1)` at all, and is exact at `x = 0`.

jax-rrtmgp#17 applied this (plus eps-scaled thresholds and analytic
removable-singularity handling at resonances) to the two-stream radiative
transfer solver; `jcm.physics.radiation.grey_two_stream.two_stream` already
carries the same idioms (`_one_minus_exp_neg_over_x`, the `expm1`-based
diffuse/direct-beam forms). #571 propagated it to
`jcm/physics/radiation/speedy_shortwave.py` / `speedy_longwave.py`, whose
absorptivity/emissivity were formed as `1 - tau` from an already-rounded
transmissivity `tau = exp(-optical_depth)`. The fix computes the complement
directly from the SAME optical depth the transmissivity was built from —
reconstructing it from the rounded `tau` via `-log(tau)` would **not**
recover the lost precision, since `tau`'s rounding to a float near 1 already
discarded it before the log could see it. When the two values have to cross
a function boundary (SPEEDY's `mod_radcon.tau2` carry into
`speedy_longwave.py`), the complement travels alongside it as its own field
(`mod_radcon.emis2`) rather than being reconstructed downstream.

## Static arguments hold whole objects, and `Model` is one

`Model._run_from_state` is jitted with `self` static. A static argument is a
Python constant inside the trace, so the entire model (physics terms, their
`nnx.Param` values, the dycore) is baked into the executable when the physics is
first traced. `Model` hashes by identity, so an attribute mutated afterwards is
ignored wherever that executable is reused, and a later retrace may or may not
pick it up: the per-term `jax.checkpoint` wrapper caches its own jaxpr, so the
term may not be re-entered at all. An in-place edit is therefore neither
reliably applied nor reliably ignored:

```python
term.params.set_value(term.params.get_value().replace(trvdi=jnp.array(2.0)))
model.run(...)          # may run the OLD trvdi; no error either way
```

The per-term trace cache belongs to the physics object, so a new `Model` built
on the same, already-compiled physics at the same grid reuses it too. The next run after such an
edit warns (a `UserWarning` naming each changed parameter, once per field per
model), so the edit is at least not silent; an edit made before the physics
first runs is simply the value it compiles with.

Build the physics anew (and a new `Model` from it) to change a parameter, and
put the loop that does so inside one `jax.jit` so the rebuild is traced once
rather than compiled per iteration.
The corollary for anything on the `run` path: never require a concrete value
from inside the jitted computation (no `int()`/`float()` on a returned array).
That is fine at top level and raises `ConcretizationTypeError` the moment a
caller wraps the run in their own `jit`.
