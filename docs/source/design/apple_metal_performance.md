# Apple Silicon Metal performance (`echam-jam-m7`)

This document records the architecture and execution path used when running
`t63-echam-jam` (ECHAM6 column physics + RRTMGP McICA radiation + JAM-M7 modal
aerosol microphysics + Dinosaur two-time-level semi-Lagrangian dynamics + 37
transported tracers) in `float32` on Apple Silicon unified memory (`jax-mps` +
`mlx`).

## Motivation and bottleneck structure

On Apple Silicon (`mps`), tracing the entire operator-split `Model` step loop
into a monolithic `lax.scan` over MPSGraph runs into four structural limits:

1. **Sequential vertical recurrences and `WhileLoopPrimitive`s.** Column schemes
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
4. **Threadgroup register occupancy.** Unlike data-center GPUs with 256 KB
   register files per SM, Apple G16 GPU cores spill registers to device DRAM
   whenever a fused kernel holds large per-thread arrays across sequential
   passes, sharply degrading occupancy.

## Execution architecture

All Apple Silicon fast paths activate **only** when:

- `jax.default_backend() == "mps"`,
- the working precision is `float32`,
- `mlx` Metal is available, and
- no input or parameter leaf is a `jax.core.Tracer` (`has_any_tracer`).

Any `jax.jit`, `jax.grad`, `jax.jvp`, `jax.vjp`, explicit multi-device mesh, or
CPU/CUDA/TPU run bypasses the concrete Metal path and executes the standard
differentiable pure-JAX graph unchanged.

### 1. Unified-memory MLX staging (`jcm/_mps_run.py`, `jcm/physics/_mps_staged.py`)

`run_from_state_mps` executes the outer/inner operator-split loop on concrete
buffers while preserving exact `Model._run_from_state` clock, forcing, carry,
averaging, snapshot, observer, and output-selection semantics:

- **Zero-copy DLPack sharing.** Concrete `mps` `jax.Array`s and `mlx.core.array`s
  share unified memory via `mx.from_dlpack` / `np.array(..., copy=False)` without
  host copies.
- **Packed tracer tensor.** All 37 nodal tracers stay in a single contiguous
  `(ntracers, nlev, ncols)` `float32` MLX tensor (`state_tr_mx` / `acc_tr_mx`)
  across the entire column physics sweep and semi-Lagrangian Stage 2 transport,
  eliminating per-tracer Python dictionary loops and intermediate `jax.Array`
  allocations.
- **Single MLX evaluation per step.** Every column physics term (`_call_mps_mlx`)
  enqueues its Metal kernels onto the single default MLX command stream without
  intermediate host barriers; one `mx.eval(...)` at the end of the column sweep
  synchronizes tendencies and live carries together.
- **Run-length and placeholder diagnostic coalescing (`_MpsDiagAccumulator`).**
  Unchanged cached leaves (e.g., cached radiation fluxes on non-radiation steps)
  preserve Python `jax.Array` object identity across steps and coalesce `k`
  consecutive references into a single `k * array` (or zero-op pass-through when
  `k == inner_steps`), while pure-output 3-D/2-D diagnostics accumulate lazily
  in MLX and materialize once per saved frame.

### 2. Coalesced Metal column physics kernels

Every column-minor `(nlev, ncols)` Metal kernel places columns on the unit-stride
`thread_position_in_grid.x` axis (32-wide SIMD coalesced loads/stores):

- **Radiative transfer (`jax-rrtmgp` `rrtmgp.rte.metal_kernels` + `_mcica_metal.py`).**
  McICA Threefry2x32 subcolumn draws run in a dedicated Metal kernel outputting
  1-byte `uint8` masks directly in `(nz, n_gpt, nc)` layout. On radiation steps,
  `solve_lw_sw_zc_metal` shares thermodynamic/VMR staging and enqueues fused
  `(32, 8)` LW and SW two-stream solvers back-to-back onto one MLX stream with
  Gray-code problem deduplication and sunlit-column compaction. In addition,
  `_col_minor_prep_impl` checks the maximum solar elevation across the 2-hour
  radiation sub-stepping window (`sw_window_steps`): columns that remain strictly
  below twilight (`mu <= -1e-3`) for every step of the window have zero
  shortwave insolation at every replay step and are skipped in the SW solve
  (~44% of global columns, exact to `0.0` W/m²). On non-radiation steps, cached
  LW heating and step-insolation SW heating replay directly on MLX.
- **Convection, turbulence, clouds, and gravity waves.** Tiedtke–Nordeng
  convection (`_convection_metal.py`), TTE-TKE vertical diffusion and split
  forward/backward block-Thomas tridiagonal solves (`_tte_tke_metal.py`),
  Lohmann 2-moment cloud microphysics (`_lohmann_2m_metal.py`), Hines
  non-orographic GWD (`_hines_metal.py`), and Lott–Miller SSO drag
  (`_sso_metal.py`) each run as register-bounded coalesced Metal kernels.
- **JAM-M7 aerosol suite.** Emissions + dry deposition + Stokes sedimentation
  (`_emissions_metal.py`), oxidant/aqueous/gas-phase sulfur chemistry
  (`_sulfur_metal.py`), Abdul-Razzak–Ghan activation (`_ham_activation_metal.py`),
  combined vertical tracer diffusion + convective plume transport (`_conv_tracer_metal.py`),
  packed 7-mode M7 nucleation/condensation/coagulation (`_m7_metal.py`),
  size-resolved stratiform + convective wet scavenging (`_wetdep_metal.py`),
  and HAM Mie lookup-table optics (`_ham_optics_metal.py`) operate directly on
  the packed `(ntracers, nlev, ncols)` MLX tensor.

### 3. Hybrid JAX + Metal semi-Lagrangian dynamical core (`_sl_fast.py`, `_sl_metal.py`)

In `DinosaurDycore`, spherical-harmonic transforms (`sht_fwd` / `sht_inv`),
spectral Helmholtz solves, and horizontal diffusion run as compact `@jax.jit`
matrix contractions (`pre_stage1_fn`, `mid_stage_fn`, `post_stage2_fn`), while
3-D midpoint departure iteration, shared-stencil cubic Lagrange interpolation,
quasi-monotone clamping, and local Bermejo–Conde mass-fixer weights run in a
fused Metal kernel (`dep_and_interp_3d_metal`) across all 41 fields (`u, v, w_z,
T'` + 37 nodal tracers) in a single pass.

## Measured throughput (`t63-echam-jam`, Apple M4 10-core GPU, 16 GB)

Measured via `tools/benchmark.py --preset t63-echam-jam --f32 --gpu 0 --days 6 --chunk-days 2 --save-interval 2`
on a Mac mini (`Mac16,10`, Apple M4, 10-core GPU, 16 GB unified memory):

| configuration | s / sim-day | sim-days / hour | speedup vs Metal baseline |
|---|---:|---:|---:|
| CPU baseline (`JAX_PLATFORMS=cpu`, float32) | 2,235.6 | 1.6 | — |
| Unoptimized Metal baseline (`jax-mps` 0.2.0) | 1,593.6 | 2.3 | 1.0x |
| Staged concrete MPS loop + coalesced Metal physics + SL transport + fused LW+SW RRTMGP | **34.0** | **105.9** | **46.8x** |

Post-compile 2-day chunks converged to `[68.8 s, 67.2 s]` (2.3% spread,
6.96 sim-years/day), with `0/409` NaN variables, healthy prognostic bounds,
88% median GPU utilisation (95% busy), and 10.17 GiB peak unified memory.
