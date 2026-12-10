# Running the test suite: memory, and process-global state

The jcm test suite is memory-bound, not CPU-bound, and it runs a lot of code
that mutates process-global JAX configuration. Both facts change how you have
to run it — especially on a Derecho login node. This page explains what the
root `conftest.py` does about them and how to run the CI gates without
fighting the machine.

## Why a pytest process grows without bound

Every `jit`/`pmap` trace in a session leaves a compiled XLA executable in
JAX's caches, and the executable keeps its donated buffers and constants
alive. Nothing evicts them: a pytest process that has run 500 physics tests
is holding 500 executables, even though only the current test needs one. The
arrays involved are tiny — `rrtmgp_test.py` works on a handful of 10-level
columns — so the footprint is almost entirely compiled code and its
constants.

When the process hits a hard memory ceiling it is *killed*, and that never
looks like a test failure:

* under `pytest -n`, the symptom is `worker gwN crashed` and an arbitrary,
  run-dependent subset of "failures" (issue #704);
* in a single-process CI slow job (each of the two slow shards is one), it is
  exit 143/137 with every completed test passing (issue #745);
* in a long single-process run on Derecho, it is a segfault inside
  `backend_compile_and_load` (issue #729).

Tests within one class share their compilations (same fixtures, same shapes),
so the cache is worth keeping *within* a class and worth much less across
classes. The root `conftest.py` therefore calls `jax.clear_caches()` +
`gc.collect()` from a `pytest_runtest_teardown` hook at each class/module
boundary — but only once the process has grown by more than
`JCM_TEST_CACHE_GROWTH_MB` (default 1024) since the last clear. The gate
matters: clearing costs recompilation, and on light modules that cost is real
while the memory saved is not. It reads RSS from `/proc/self/statm`, falling
back to `getrusage`; where neither is available the gate cannot be evaluated
and the caches are dropped at every boundary.

Measured on this login node, `JAX_PLATFORMS=cpu pytest -q -m "not slow"`:

| | peak RSS | wall time |
| --- | --- | --- |
| **`jcm/physics/radiation/rrtmgp_test.py`** (41 tests) | | |
| no clearing | 7.66 GB | died at test 32/41 |
| clear at every boundary | 3.41 GB | 442 s |
| clear when 1 GB has accumulated | 4.85 GB | 439 s |
| **`clouds/sundqvist_test.py` + `convection/betts_miller`** (33 tests) | | |
| no clearing | 2.86 GB | 32.2 s |
| clear at every boundary | 2.08 GB | 47.3 s |
| clear when 1 GB has accumulated | 2.38 GB | 33.1 s |

The "no clearing" rrtmgp run is the bug itself: it was OOM-killed nine tests
short of the end, as a segfault inside `backend_compile_and_load`. Clearing at
*every* boundary caps memory hardest but costs 47% on the light modules, where
consecutive classes reuse the same executables; the growth gate buys almost
all of the memory back for no measurable time anywhere.

The clear applies to every suite, not just the `slow` one: the fast xdist
suite hits the same ceiling, and a worker that dies takes its tests with it.

Dropping the caches frees memory to the allocator, not to the OS. glibc keeps
freed heap mapped, so without further help a worker's RSS only ratchets up:
the per-test arrays and traces of a finished class, and the executables a
clear drops, stay resident, and the next class's differently-sized
allocations extend the heap instead of reusing them. The same hook therefore
calls glibc's `malloc_trim(0)` at every class/module boundary (a no-op where
there is no glibc), which returns the free pages to the OS. Measured with the
CI fast-suite command on a 2-worker run (`-n 2 --dist loadscope -m "not
slow"`, `JCM_TEST_CACHE_GROWTH_MB=256`) of the v3 datetime branch, peak worker
RSS on this workstation:

| | worker 0 | worker 1 | wall time |
| --- | --- | --- | --- |
| without the trim | 12.53 GB | 10.89 GB | 47.5 min |
| with the trim | 7.81 GB | 6.83 GB | 43.1 min |

Without it, the CI fast job was SIGTERM'd at 86-93 % (exit 143). That job
runs 2 workers on a 4 vCPU / 16 GB runner (`nproc` prints 4 and `free -m`
15989 MiB in the job logs; `-n auto` counts the 2 physical cores that psutil
reports, not the 4 logical ones), so the workers share 16 GB. Dev at the time
peaked at 12.47 GB on one worker in the same local measurement, and the two
workers' peaks in the table sum to 23.4 GB without the trim and 14.6 GB with
it, either side of the runner's 16 GB (the peaks need not coincide, so the
sum is an upper bound on what the two hold at once). The retained heap, not
any one test, was what brought the job to the ceiling. The remaining
high-water marks come from single heavy tests (the ECHAM forced-mode budget
checks and the 2M gradient tests), not from accumulation.

Memory mappings are a second ceiling, independent of RSS. Every compiled XLA
CPU executable holds several mappings, and the kernel caps a process at
`vm.max_map_count` of them (65,530 on kernels that keep the old default). The
op-by-op derivative checks in `jcm/physics/echam/term_gradients_test.py`
compile one executable per primitive, so a slow-suite worker reached the cap
while its RSS was still modest; the CPU JIT then fails with "Failed to
materialize symbols" and the worker aborts. The hook therefore also counts
`/proc/self/maps` at every test boundary and, past `JCM_TEST_MAX_MAPS`
(default 40,000), treats that test as a boundary even inside a class: it
trims the heap as above and clears the caches at once, whatever the RSS
growth. A clear releases the mappings: six Tiedtke derivative checks took a
process from 4,171 to 22,436 mappings, and the clear brought it back to
5,459.

The resident size itself is the third ceiling. A module of parametrized
functions has no class boundary inside it, so the growth gate never acts
there and the module keeps every executable its tests compile. The slow cases
of `jcm/physics/echam/term_gradients_test.py` reach 10 GiB that way once the
one-column RRTMGP finiteness check has run, and the reference-gradient check
of the same term, 27 tests later, adds to it: with the ceiling at zero the
module has peaked at 10.5 and at 12.8 GiB in two runs, depending on how much
of the freed heap the allocator can reuse. Past `JCM_TEST_MAX_RSS_MB`
(default 8192; zero disables it) a test boundary inside a class or module is
therefore treated as a group boundary: the freed heap is returned and, if the
process is still above the ceiling and has grown by
`JCM_TEST_CACHE_GROWTH_MB` since the last drop, the caches are dropped as
well. The growth budget is what keeps a group whose resident size is live data
rather than executables from being cleared after every test; such a group
pays one `malloc_trim` per test while it stays above the ceiling. A session's
first group has no floor to measure growth from, so past the ceiling its
caches are dropped whatever the budget, inside it or at its end. At the
default the module peaks at 9.9-10.2 GiB (two runs), and the highest peak of
the `slow-tests-radiation` shard is the jitted two-step gradient case below,
at 11.6-11.7 GiB.

The heaviest single tests are the two-step gradient cases of
`jcm/physics/echam/gradient_finiteness_test.py`. The 2M case differentiates the
ECHAM composition eagerly, and so compiles one executable per primitive and
holds as tape whatever it does not rematerialise; the 1M case differentiates
one jitted program, which has neither. They are two
parametrizations of one function in one module, so the hook above has no
boundary to act on between them; the module therefore calls the same three
steps (`jax.clear_caches`, `gc.collect`, `malloc_trim`) around each case itself.
The eager case rematerialises its tape: the physics runs with its production
`checkpoint_terms=True`, and the case wraps the dynamics step in
`jax.checkpoint` as well, which the physics setting does not reach and which
is the largest tape of a step (2.1 GiB of live arrays, most of it taken inside
the semi-Lagrangian transport, against 1.8 GiB for the physics terms
together). The jitted case wraps neither, which
for a compiled program costs memory instead of saving it. In a fresh process
on four pinned cores of the dev workstation (2026-11-16) the eager case peaks
at 10.8-11.6 GiB and the jitted one at 11.2 GiB; the module's two slow
cases together peak at 11.4-11.5 GiB, 3.0 GiB under the 14.5 GiB the runner
has free. The module docstring holds the budget and the measurements behind
each choice.

A two-step eager gradient holds whole whatever it does not rematerialise, so
its peak follows the model step: with only the terms wrapped the case peaks at
13.3-15.1 GiB, which reaches past what the runner has free, and a tracer added
to the transport or a block left unwrapped is paid for on both steps.
Re-measure the case when the dynamics step or a term grows.

Both gradient modules build RRTMGP with the library's per-g-point, unrolled
placement of the gas optics (`radiation_gas_optics_mode="per_gpt"`,
`radiation_gpt_chunk=1`, `radiation_use_scan=False`) rather than jcm's
production default (`all_gpts`, 64 per chunk, scanned;
`docs/source/design/rrtmgp_gpu_performance.md`). The placements give the same
fluxes, but reverse mode through the hoisted all-g-point gas optics on the CPU
backend is several times heavier: the one-column `rrtmgp_radiation` finiteness
check of `term_gradients_test.py` peaks at 47.5 GiB of resident memory with
the production default and 51.4 GiB with `all_gpts` unrolled in chunks of
four, against 10.4 GiB with the per-g-point placement (fresh process, dev
workstation, 2026-11-04). The first slow-shard run with the new default was
SIGTERM'd in that test (exit 143, "the runner has received a shutdown signal",
after ten minutes and a "very slow compile" alarm). The cost is in the
program, not the data: XLA's CPU backend fuses the roughly one thousand
weighted table reads of the hoisted gas optics into a few giant backward
kernels, and the LLVM codegen of those is what takes the memory (the HLO
passes finish in under 30 s; `optimization_barrier` is removed by the CPU
pipeline before fusion), so differentiating the 8-level two-column fixture of
`rrtmgp_test.py` through the production placement costs 10.8 GiB and 167 s in
a fresh process, far outside the light-test budget. No jcm test differentiates
that placement; the library checks the derivative of its all-g-point program
on its own fixtures (`rrtmgp/rte/all_sky_test.py`). The pin is a property of
the CPU compiler, not of the placement: on an A100 the production default
needs 0.8x of the per-g-point placement's backward scratch and a fifth of its
backward time (`rrtmgp_gpu_performance.md`, "Reverse mode"), and the
per-g-point pin here leaves the harnesses at their pre-0.6.0 cost (12.4 and
15.1 GiB against 12.1 and 15.2 GiB on `dev` with jax-rrtmgp 0.5.0).

## Derecho login nodes: a 10 GiB cgroup, not a slow CPU

Interactive work on a Derecho login node runs inside a per-user memory
cgroup:

```bash
cat /sys/fs/cgroup/memory/user.slice/user-$(id -u).slice/memory.limit_in_bytes
# 10737418240   (10 GiB, shared by every process you have running there)
```

That is the real cause of the "nondeterministic radiation failures" and the
"single-process run segfaults" reports: with several xdist workers each
holding a few GB of executables, the cgroup OOM killer takes whichever worker
asks for memory next, which is why the failing set changes run to run and why
every one of those tests passes in isolation.

Two related login-node observations that are *not* the problem:

* `nproc` reports **1** on a login node. That is `OMP_NUM_THREADS=1` set by
  `ncarenv` — `nproc --all` and `len(os.sched_getaffinity(0))` both report
  128. Oversubscription is not what makes `-n 8` fail there.
* `place=scatter:exclhost` PBS jobs with 200 GB have also segfaulted; they
  inherit the same `OMP_NUM_THREADS=1`, but their failures were likewise
  memory-shaped, not CPU-shaped.

### How to run the gates

* **Preferred:** on a compute node, via the `jcm-local-ci` skill's PBS flow.
  A `-q develop` node gives you the whole node's memory and `-n 12` behaves.
* **On a login node:** `-n 2` at most, and expect to run heavy packages
  (`jcm/physics/radiation/`, the JAM tests) separately. Watch the cgroup with
  `cat /sys/fs/cgroup/memory/user.slice/user-$(id -u).slice/memory.usage_in_bytes`
  while it runs.
* `JCM_TEST_CACHE_GROWTH_MB=0` makes the conftest clear at every class/module
  boundary — the tightest memory setting, at the recompilation cost in the
  table above. Use it if a run is still being killed.
* Never run `pytest -n 12` on a login node: 12 workers × a few GB against a
  10 GiB cap is a guaranteed OOM, and the resulting red run carries no
  information.

## GPU memory: preallocation, and why importing jcm is device-free

On a GPU host, XLA claims 75 % of the card the moment a JAX backend is first
initialised (`XLA_PYTHON_CLIENT_PREALLOCATE`, default on) — 61,222 MiB of an
80 GB A100 — and keeps it for the life of the process. The root
`conftest.py` therefore *forces* `XLA_PYTHON_CLIENT_PREALLOCATE=false` for the
session, overriding an inherited `true`. The reason is not only courtesy on a
shared box: the release-matrix regression integrates each member in a worker
subprocess, a worker can only use what the parent pytest process left on the
card, and the first test in the session that builds any jax array would
otherwise hand three-quarters of it to the parent. `generate_stats.generate()`
refuses to orchestrate without the same setting, for the same reason.
Preallocation changes when memory is claimed, never what a test computes.

Backend initialisation is lazy: `import jax` does not do it; the first query
that needs a device does (`jnp.array`, `jnp.asarray`, any `jnp` op,
`jax.devices()`). jcm keeps its *import* free of such queries (#859), so
`import jcm` — or importing any jcm module — leaves the backend uninitialised
and the GPU untouched, and the device is first touched when a model or physics
term builds arrays. `jcm/import_side_effects_test.py` enforces this: in a fresh
subprocess it imports `jcm`, then every jcm module one by one, and asserts
after each that `jax._src.xla_bridge.backends_are_initialized()` is still
false — the one choke point every device-array creation passes through, so it
catches a jax array however it is spelled. A GPU-gated companion checks with
`nvidia-smi` that the importing process holds no CUDA context, with a positive
control so it skips rather than passes where `nvidia-smi` cannot see the
process. The conftest guard still acts before collection because *tests*
touch the device, and the setting only counts if it predates the first one.

Keeping it that way, when writing a module:

* no jax array at module level, in a class body, or as a `def` default — all
  of them are evaluated at import. Store constant tables as tuples of Python
  floats (or numpy) and materialise them with `jnp.asarray(...)` where used;
  use `None` defaults resolved in the body, or numpy scalars
  (`np.int32(0)`) where a fixed dtype is the point. Materialising at use also
  makes the table's dtype follow the `jax_enable_x64` flag at the time the
  physics runs, not whichever flag was set when the module was first imported.
* derived Python constants that need arithmetic use `math`/numpy, not `jnp`
  followed by `float(...)`.
* `jax.config.update(...)` at import changes every later user's process; the
  one dependency that does it (`mam4_jax`, below) is imported lazily and
  wrapped.

## Process-global JAX config: `jax_enable_x64`

Three dependencies turn float64 on for the whole process:

* `import mam4_jax` does it at import time, and `Mam4JaxMicrophysics.__init__`
  does it again explicitly (default-on via `MAM4_JAX_ENABLE_X64`, so the
  dycore state built afterwards inherits the precision the MAM4 core needs);
* `M7JaxMicrophysics.__init__` does it the same way from its own variable,
  `M7_JAX_ENABLE_X64` (also default-on); it does not read MAM4's;
* the pySES CAM-SE backend does it when its first grid/dycore is built.

A test that leaves the flag on runs every later test in the same process (or
xdist worker) in float64, which fails dtype assertions in unrelated packages
and looks exactly like a numerical regression. The root `conftest.py` pins
the flag: an autouse function-scoped fixture restores it to the session's
starting value before *and* after every test, so neither a leak from an
earlier test nor a leak from this one can propagate.

Two deliberate exceptions:

* Tests marked `requires_extra("pyses")` are exempt. Their `setUpClass`
  fixtures build float64 backends that later tests in the same class reuse,
  so the flag must stay on for the life of the class. pySES turns it on only
  when it is first imported, and a class fixture is built before any
  function-scoped fixture runs, so the root `conftest.py` does this with two
  hooks rather than the pin: `pytest_runtest_setup` (`tryfirst`) turns the
  flag on before such a test's fixtures are built, and
  `pytest_runtest_teardown` restores the session default when the next test
  is not one of them (or there is none), before the next class's fixtures are
  built. Neither depends on test order, which matters because xdist's
  `--dist loadscope` dispatches the largest scopes first, interleaving the
  pySES classes with unrelated ones on a worker.
* `jcm/physics/aerosol/jam/microphysics/mam4_jax.py` restores the flag
  around its own `import mam4_jax`, so importing the adapter, wherever it
  happens, cannot change anyone's dtype.
  Constructing the adapter still sets the precision it needs; set
  `MAM4_JAX_ENABLE_X64=0` (`M7_JAX_ENABLE_X64=0` for the M7 adapter) to force
  a float32 core.

The default CI jobs never see the mam4 side of this: they install
`pip install -e .` with no extras, so those tests skip there. The pin is what
makes a local run with the `jcm[mam4]` extra installed agree with them. The
`extras-tests` job does see it: it installs every extra and runs the tests
they gate, mam4 and pySES classes in one process.

## The extras job's memory

`extras-tests` (`JCM_REQUIRE_EXTRAS=1 pytest -m requires_extra`) runs in a
single process, like the slow shards. Its peak is one test:
`hydra_config_test.py::test_delegating_config_completes_a_fresh_first_chunk`
drives one chunk of the production `dycore=pyses_ne30l47 run=pyses_year`
configuration on a test-size grid, and compiling that CAM-SE step takes the
process to 12.7 GB, alone as well as in the full selection (measured on a
workstation, 2026-09-29). The next heaviest, the pySES coupled-ECHAM smokes,
leave the process at 5-6.5 GB. A second xdist worker running one of those
beside that compile would take the 16 GB runner past its ceiling, so the job
does not use xdist. Serially the selection takes about 10 minutes of test
time on the CI runner (13 on the workstation).
