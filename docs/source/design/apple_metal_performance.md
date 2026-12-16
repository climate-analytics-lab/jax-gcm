# Apple Silicon Metal performance (`t63-echam-jam`)

`t63-echam-jam` (ECHAM6 column physics, RRTMGP McICA radiation, JAM-M7 modal
aerosol, the Dinosaur two-time-level semi-Lagrangian dynamical core and 37
transported tracers) runs in `float32` on an Apple Silicon GPU through
[`jax-mps`](https://github.com/tillahoffmann/jax-mps) (a PJRT plugin, backend
name `mps`) and [`mlx`](https://github.com/ml-explore/mlx) Metal kernels that
share the same unified memory. This page records how that path is built, when
it is taken, how it was validated, and what it measured.

## Running it

The Metal path needs macOS on Apple Silicon:

```bash
pip install -e ".[m7]" jax-mps mlx
JAX_PLATFORMS=mps JAX_MPS_ASYNC_DISPATCH=1 \
    python -m jcm.main +configuration=t63-echam-jam init=from_state init.file=<warm state>
python tools/benchmark.py --preset t63-echam-jam --f32 --gpu 0 --days 6 --chunk-days 2 --save-interval 2
```

`tools/benchmark.py` sets `JAX_PLATFORMS=mps`, `JAX_MPS_ASYNC_DISPATCH=1` and
`JAX_MPS_CACHE_LIMIT_BYTES` (1 GiB) itself on a Mac without `nvidia-smi`, and
samples the GPU through `ioreg`'s `IOAccelerator` statistics
(`tools/gpu_util.py::apple_gpu_devices`). The JAM microphysics cores default
to float32 on `mps` (Metal has no float64), so `M7_JAX_ENABLE_X64` and
`MAM4_JAX_ENABLE_X64` need not be set ({doc}`jam_m7_configuration`); a
float64 warm state cannot seed the run, as on every other backend
({doc}`checkpoint_compatibility`).

`jax-mps` and `mlx` are not a `jcm` extra: both are macOS-only, and CI's
`extras-tests` job installs every declared extra on Linux and refuses to
start without all of them. The fused longwave + shortwave Metal solver lives in
`jax-rrtmgp` (`rrtmgp.rte.metal_kernels`, from jax-rrtmgp's Apple Metal
release onwards); with a `jax-rrtmgp` that lacks it
(`rrtmgp._rrtmgp_has_metal_kernels()` is False), radiation on `mps` runs the
library's JAX solver and the rest of the Metal path is unchanged.

## When the Metal path is taken

The concrete run loop (`jcm/_mps_run.py::run_from_state_mps`) replaces
`Model._run_from_state` only when **all** of these hold
(`can_use_mps_run`):

- `jax.default_backend() == "mps"` and MLX's Metal runtime is available;
- the dycore is a semi-Lagrangian `DinosaurDycore`;
- the physics is a column-vectorized `ComposablePhysics` with at least one
  term that has a Metal kernel (`_mps_staged.MPS_METAL_TERM_NAMES`), no
  sharded column mesh, and no term that overrides `diffusion_correction`;
- the working precision is `float32`;
- no input, parameter or observer leaf is a JAX tracer
  (`jcm.utils.has_tracer`).

Any `jax.jit`, `jax.grad`, `jax.jvp`, `jax.vjp`, explicit device mesh, or any
CPU, CUDA or TPU run fails the gate and runs the standard pure-JAX graph, which
is what gradients and calibration always see. Each Metal term repeats the same
tracer and precision check on its own inputs, so a term called inside a trace
on `mps` also takes its JAX implementation.

Within the loop, a composition the MLX-resident step does not support (modal
humidity, a tracer filter other than `MassConservingPositivity`, linear
interpolation, `monotone_tracers=False`) runs an eager step loop with the same
Metal column physics and the dycore's own `step`. Terms without a Metal
kernel run as fused JAX blocks between the Metal stages.

**Validated scope.** `t63-echam-jam` (JAM on the M7 population, Lohmann 2M,
RRTMGP) is the composition the kernels were written and benchmarked for.
Other ECHAM compositions whose terms carry the same names (the MAM4 and 1M
presets, for instance) pass the gate and run those kernels too, but have not
been run on a Mac.

## Motivation and bottleneck structure

On `mps`, tracing the whole operator-split step loop into one `lax.scan` over
MPSGraph runs into four structural limits:

1. **Sequential vertical recurrences and `while_loop`s.** Column schemes
   with conditional plumes or sequential vertical scans (Tiedtke–Nordeng
   convection, Hines and Lott–Miller gravity-wave drag, semi-Lagrangian
   `jnp.searchsorted`, Stokes sedimentation, and McICA cumulative-cloud-overlap
   draws) compile into host-synchronized per-level MPSGraph dispatches.
2. **Per-tracer dispatch fan-out.** Executing vertical diffusion, convective
   plume transport, scavenging, dry deposition, and 3-D semi-Lagrangian
   interpolation separately across 37 tracers issues hundreds of tiny kernels
   and duplicates stencil computation.
3. **Host/device staging overhead.** Copying intermediate column fields across
   separate framework buffers wastes unified-memory bandwidth, which on a
   10-core Apple M4 (120 GB/s unified memory, ~4 MB system-level cache) is the
   primary throughput ceiling.
4. **Threadgroup register occupancy.** Unlike data-centre GPUs with 256 KB
   register files per SM, Apple G16 GPU cores spill registers to device DRAM
   whenever a fused kernel holds large per-thread arrays across sequential
   passes, sharply degrading occupancy.

## Execution architecture

### 1. Unified-memory MLX staging (`jcm/_mps_run.py`, `jcm/physics/_mps_staged.py`)

`run_from_state_mps` runs the outer/inner operator-split loop on concrete
buffers with `Model._run_from_state`'s clock, forcing selection, carry,
averaging, snapshot, observer and output-selection semantics:

- **Zero-copy DLPack sharing.** Concrete `mps` `jax.Array`s and
  `mlx.core.array`s share unified memory via `mx.from_dlpack` /
  `np.array(..., copy=False)` without host copies.
- **Packed tracer tensor.** All 37 nodal tracers stay in one contiguous
  `(ntracers, nlev, ncols)` `float32` MLX tensor across the column physics
  sweep and the semi-Lagrangian stage-2 transport.
- **One MLX evaluation per step.** Every Metal term (`_call_mps_mlx`) enqueues
  its kernels on the default MLX stream without intermediate host barriers;
  one `mx.eval(...)` at the end of the sweep synchronizes tendencies and live
  carries together.
- **Forcing on the host calendar.** `_MpsForcingSelector` slices the 12-record
  climatologies once per half-month bracket instead of gathering every table
  every step, and is otherwise `ForcingData.select`.
- **Diagnostic coalescing (`_MpsDiagAccumulator`).** Unchanged cached leaves
  (cached radiation fluxes on non-radiation steps) keep their `jax.Array`
  identity across steps and coalesce `k` consecutive references into one
  `k * array`; pure-output 3-D/2-D diagnostics accumulate lazily in MLX and
  materialize once per saved frame.

The loop's compiled helpers are cached per model and per physics object, and
hold neither, so a sweep that builds many models frees each one's compiled
functions with it.

### 2. Coalesced Metal column physics kernels

Every column-minor `(nlev, ncols)` Metal kernel puts columns on the unit-stride
`thread_position_in_grid.x` axis (32-wide SIMD coalesced loads and stores):

- **Radiative transfer (`jax-rrtmgp` `rrtmgp.rte.metal_kernels` +
  `_mcica_metal.py`).** McICA Threefry2x32 subcolumn draws run in a Metal
  kernel writing `uint8` masks in `(nz, n_gpt, nc)` layout; the masks are the
  JAX path's bit for bit. On radiation steps `solve_lw_sw_zc_metal` shares the
  thermodynamic and gas staging and runs fused `(32, 8)` LW and SW two-stream
  solvers back to back on one MLX stream, with Gray-code problem deduplication
  and sunlit-column compaction. On non-radiation steps, cached LW heating and
  step-insolation SW heating replay directly on MLX.
- **Dark-column skip.** On `mps` the radiation call checks the largest solar
  elevation over the whole radiation window (`sw_window_steps`, the 2-hour
  sub-cycle): a column below twilight (`mu <= -1e-3`) at every replay step has
  zero shortwave insolation at every step it is used, so its shortwave solve
  is skipped and its fluxes are exact zeros (~44 % of columns). CUDA and CPU
  solve every column, because there the split costs more than it saves
  ({doc}`rrtmgp_cpu_performance`).
- **Convection, turbulence, clouds and gravity waves.** Tiedtke–Nordeng
  convection (`_convection_metal.py`), TTE-TKE vertical diffusion with split
  forward/backward block-Thomas solves (`_tte_tke_metal.py`), Lohmann
  2-moment microphysics (`_lohmann_2m_metal.py`), Hines non-orographic GWD
  (`_hines_metal.py`) and Lott–Miller SSO drag (`_sso_metal.py`) each run as
  register-bounded coalesced Metal kernels.
- **JAM-M7 aerosol.** Emissions, dry deposition and Stokes sedimentation
  (`_emissions_metal.py`), oxidant, aqueous and gas-phase sulfur chemistry
  (`_sulfur_metal.py`), Abdul-Razzak–Ghan activation
  (`_ham_activation_metal.py`), vertical tracer diffusion fused with
  convective plume transport (`_conv_tracer_metal.py`), the packed 7-mode M7
  nucleation/condensation/coagulation (`_m7_metal.py`), stratiform and
  convective wet scavenging (`_wetdep_metal.py`) and HAM Mie lookup-table
  optics (`_ham_optics_metal.py`) work directly on the packed
  `(ntracers, nlev, ncols)` MLX tensor.

### 3. Hybrid JAX + Metal semi-Lagrangian dynamical core (`_sl_fast.py`, `_sl_metal.py`)

On `mps`, `DinosaurDycore` keeps spherical-harmonic transforms, the spectral
Helmholtz solve and horizontal diffusion as compact `@jax.jit` contractions,
and moves the 3-D departure-point iteration, shared-stencil cubic Lagrange
interpolation, quasi-monotone limiting and the local Bermejo–Conde fixer
weights into one fused Metal pass over all 41 fields (`u, v, w_z, T'` and the
37 tracers). The scheme is the one every backend runs
({doc}`tracer_mass_conservation`): `_rk2_step_mps` is dinosaur's
`semi_lagrangian_crank_nicolson_rk2` with stage 1 transporting only the
coupled water (the other tracers' stage-1 values never reach stage 2), the
departure solve runs a fixed iteration count without `while_loop`, and the
local and global fixers act on the same reference states.

## Shared code and the other backends

Some shared physics was restructured so the Metal path and the JAX path read
the same intermediate quantities: HAM activation evaluates only the
activating modes (`ham_arg_fractions`), several vertical recurrences take an
`unroll` that is the level count on `mps` and 1 elsewhere, and a few
convection and wet-deposition loops were reordered. Off `mps` these compute
the same quantities as before, to float32 round-off. A CPU A/B of
`t63-echam-jam` (float32, 9 h from the M7 January warm state, against a
`+constants.grav=9.81000981` noise twin) had the PR-vs-reference RMS
difference of every output field at the noise twin's own (median ratio 1.0,
maximum 2.2) by the third 3-hour chunk. On CPU the restructured terms are
faster: one jitted T63 `t63-echam-jam` step takes 10.6 s on 64 cores against
11.1 s before (Tiedtke 0.43 s against 1.00 s, Hines 0.23 s against 0.40 s,
TTE-TKE 0.23 s against 0.34 s, each term timed alone). `ham_arg_fractions`
holds its per-mode inputs behind an `optimization_barrier`. Without it,
XLA recomputes the M7 step that produced them once per updraft bin, and the
CPU step takes 23.7 s.

## Validation

- **On CPU, in CI.** `jcm/mps_metal_dispatch_test.py` runs the gate, the eager
  fallback loop against `Model._run_from_state` (averaged and snapshot
  output), the host calendar and forcing selector against
  `ForcingData.select`, the diagnostic accumulator, and checks that the
  cached helpers do not keep a model or physics object alive.
  `jcm/dycore/dinosaur/_sl_fast_test.py` runs the pure-JAX departure points,
  transport, Bermejo–Conde fixer and RK2 step of the `mps` dycore against the
  reference. `mcica_test.py` checks the hand-written Threefry2x32 rounds
  against JAX's primitive and the Metal uniform formula for every mantissa.
- **On a Mac.** `MpsMetalKernelsParityTest` compares the McICA Metal masks with
  the JAX ones; it skips elsewhere. The other Metal kernels have no automated
  parity test against their JAX terms yet; their evidence is the benchmark run
  below (healthy prognostic bounds, no NaN). Per-kernel parity tests and a
  Metal-vs-CPU A/B are tracked in #1288.

## Known differences from the JAX terms

Read from the kernels, not measured, and all `mps`-only:

- Tiedtke–Nordeng's Metal kernel evaluates saturation vapour pressure from the
  analytic Sonntag formula; the JAX term reads its lookup table.
- The Metal activation kernel floors each working mass mixing ratio
  (step-start value plus the running tendency) at zero; the JAX term's
  `split_view` passes a negative working value through.
- McICA's total-cloud-cover sum may round differently from the JAX sum for a
  column whose subcolumn count sits at the cover threshold; the masks
  themselves are identical.

## Measured throughput (`t63-echam-jam`, Apple M4 10-core GPU, 16 GB)

Measured via `tools/benchmark.py --preset t63-echam-jam --f32 --gpu 0 --days 6 --chunk-days 2 --save-interval 2`
on a Mac mini (`Mac16,10`, Apple M4, 10-core GPU, 16 GB unified memory):

| configuration | s / sim-day | sim-days / hour | speedup vs Metal baseline |
|---|---:|---:|---:|
| CPU baseline (`JAX_PLATFORMS=cpu`, float32) | 2,235.6 | 1.6 | — |
| Unoptimized Metal baseline (`jax-mps` 0.2.0) | 1,593.6 | 2.3 | 1.0x |
| Staged concrete MPS loop + coalesced Metal physics + SL transport + fused LW+SW RRTMGP | **34.0** | **105.9** | **46.8x** |

Post-compile 2-day chunks converged to `[68.8 s, 67.2 s]` (2.3 % spread,
6.96 sim-years/day), with `0/409` NaN variables, healthy prognostic bounds,
88 % median GPU utilisation (95 % busy), and 10.17 GiB peak unified memory.
