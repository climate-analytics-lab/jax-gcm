# Chunked runs: host work overlaps the next chunk

`jcm.runners.run_chunked` integrates a long run in chunks of
`run.chunk_days`. Between two integrations each chunk has host work to do:
convert the chunk's predictions to xarray (the device-to-host copy), feed
the monthly-mean stream, run the health check and the aerosol-budget report,
write the chunk and monthly netCDF files, and stage the monthly stream and
the checkpoint. The loop runs that work on a single I/O thread
(`jcm-chunk-io`) while the main thread integrates the next chunk, so on a GPU
it costs no wall time as long as it is shorter than one chunk's integration.

## Why the work is overlapped

The monitor and release-validation recipe is a year of daily means in 5-day
chunks streamed into monthly files (`run=longrun`; `run.chunk_days=5
run.save_interval=1 run.monthly_means=true run.save_chunks=false`). At T63L47
with JAM aerosol (`+configuration=ma-t63-l47`) on one A100, measured
2026-10-05 on a card with no other running job:

| per 5-day chunk | integration | host work | wall clock | sim-days/hour |
| --- | --- | --- | --- | --- |
| host work in series | 127–128 s | 34–38 s | ~165 s | 109 |
| host work overlapped | 127–129 s | 18–33 s, hidden | ~128 s | 140 |

Run serially, the host work was 22% of the wall clock. Overlapped, the time
between one chunk's end and the next chunk's start is under 0.1 s, the
integration itself is unchanged to within 1%, and the monthly files and the
checkpoint are byte-identical to the serial loop's.

Of the serial host time (profiled with `py-spy`), the monthly accumulator's per-variable
xarray bookkeeping was ~26 s, writing the pending month's float64 sums
(~1.8 GB, `.monthly.new`) ~6 s and the checkpoint (~1.3 GB) ~7 s. Monthly
files and the health check were a few seconds; the device-to-host copy
itself about one.

Two changes follow. The accumulator does its arithmetic on the NumPy
buffers in place (the alignment checks it relied on xarray for are done once
per chunk, before any statistic changes), which cuts its share from ~15 s to
~2 s per chunk at this size with bit-identical sums. And the remaining work
runs beside the next integration rather than between integrations, which
removes all of it from the wall clock. Writing less was not the lever: the
checkpoint and the staged month are what make a 5-day-chunk run resumable
bit for bit, and they are kept every chunk.

## Many output variables: fetch once, convert once

The overlap only hides host work that is shorter than the integration it
runs beside. A configuration that writes far more variables per chunk, in
shorter chunks, turned that around. With JAM-M7, the AeroCom diagnostics,
the no-aerosol radiation call and the CALIPSO, MODIS and ISCCP simulators
(`+configuration=t63-echam-jam ++physics.enable_aerocom=true
++physics.enable_cosp=true ...`, 1,472 output variables), nudged, in 1-day
chunks with 3-hourly snapshots and monthly means, one A100 integrates a day
in 45 s and the host work for that day took 91–99 s. The main thread waits
for chunk *n*'s job before queueing chunk *n + 1*'s, so the run advanced
at the host's pace: 38 simulated days per hour where the device could do 78.

Timed per call on the I/O thread (five 1-day chunks from a spun-up 1 August
state, measured 2026-12-01 on `dev`; the ranges are over the four chunks
whose host work has an integration running beside it):

| per 1-day chunk | before | after |
| --- | --- | --- |
| integration (main thread) | 44.5–45.3 s | 45.8–46.2 s |
| convert to xarray (after: fetch, then convert) | 7.8–10.9 s | 2.3–3.0 s |
| `_monthly_input` | 51.8–60.8 s | 0.5–0.6 s |
| monthly accumulator update | 3.8–7.0 s | 4.3–6.9 s |
| health check | 1.6–2.6 s | 1.0–1.5 s |
| snapshot file | 0.1–0.3 s | 0.1–0.3 s |
| monthly stream state (2.1 GB) | 7.0–8.0 s | 6.8–8.9 s |
| checkpoint (2.8 GB) | 13.0–17.0 s | 12.9–16.3 s |
| host work in total | 91–99 s | 32–36 s |
| a new chunk starts every | 91–99 s | 46.0–46.4 s |

Two things cost the time, and neither was output being written.

* `_monthly_input` replaced each device-backed variable by assigning it back
  through the Dataset. Each assignment re-merges every variable the Dataset
  holds, so the loop is quadratic in the variable count: 43–52 s of CPU
  with 1,472 variables.
  It now sets the fetched buffers on the Variable objects of its own shallow
  copy, which touches nothing else.
* The trajectory stayed on the device through `to_xarray`. Naming and
  reshaping the physics fields was then one device operation per variable,
  and every later read of a variable was its own device-to-host transfer,
  issued from the I/O thread while the next chunk held the device. With the
  quadratic loop gone that wait did not go away; it moved to the next
  reader, the health check, which took 29–30 s of wall clock on 2–4 s of
  CPU (measured at 3.1.0 with only the first change applied). The loop now
  fetches the chunk's whole prediction tree in one `jax.device_get`
  (`ModelPredictions.on_host`) and converts that, as `snapshot_dataset` and
  the observation datasets already did for theirs.

`to_xarray` itself is unchanged: called on a trajectory that is still on the
device it returns device-backed variables as before, so nothing changes for
a caller outside the chunk loop. Fetching inside `to_xarray` instead would
change what direct callers get: the arrays
`jax.device_get` returns are read-only, so `ds["t"] -= 273.15` raises where
it used to rebind, and NumPy promotes float32 against float64 weights where
JAX with x64 off does not, so `monthly_means()` and weighted means would
come back float64 with values differing at float32 rounding.

The monthly file (1,487 variables), the snapshot files and both restart
files are identical to the unchanged code's: the netCDF files variable by
variable, the restart files byte for byte. What is left of
the host work is the per-chunk restart state: the checkpoint and the staged
month are 20–25 s of the remaining 32–36 s at this size, written every chunk
by default. It runs beside the integration, so it costs wall clock only if
it grows past one chunk's integration time again. It does on a host whose
CPUs or disk are busy: in one run made with the workstation at a load
average near 157 the checkpoint took 27–46 s and the staged month 15–22 s,
and the run was host-bound again at 72–105 s per chunk.

`run.checkpoint_every` (sim-days) takes the restart state off the per-chunk
path: the checkpoint and the staged month are written at the first healthy
chunk boundary past each multiple of it, after a fresh start's first chunk
and after the last chunk. A resumed run still follows the uninterrupted
one's trajectory; what changes is where it resumes from. It re-integrates
from the last checkpoint and writes the files of those days again. See
[the checkpoint design page](checkpoint_compatibility.md).

## What the overlap preserves

* **Order.** One worker, so chunks' host work runs one at a time in chunk
  order; the monthly stream, the per-chunk reports and the checkpoint
  sequence advance exactly as in a serial loop. The main thread waits for
  chunk *n*'s job before queueing chunk *n + 1*'s.
* **What is written.** Each job reads only what was captured at its chunk
  boundary: the predictions and the model's `RunState`. The checkpoint is
  written from that state (`save_checkpoint(..., run_state=...)`) and the
  staged month is stamped with its clock, never from the model's live state,
  which by then belongs to the next chunk. Output files are identical to a
  serial loop's: the arithmetic is unchanged and runs in the same order.
* **The health gate.** A chunk is still checkpointed only after it passes
  its own health check. What changes is when a failure is acted on: the
  verdict on chunk *n* arrives while chunk *n + 1* integrates, so with
  `run.bail_on_unhealthy` the run stops after integrating one more chunk,
  which is discarded unwritten (no chunk file, no monthly file, no
  checkpoint). The cost is one chunk of compute on a run that is failing
  anyway.
* **Failures.** An exception in a job (a full disk, a refused write)
  surfaces in the main thread at the next chunk boundary. An exception in
  the integration still lets the queued job — a passing chunk's outputs and
  checkpoint — finish before it propagates.

The work needs its own thread rather than JAX's asynchronous dispatch: the
compiled chunk call does not return until the integration has finished
(measured: the call itself takes the whole ~128 s), so nothing queued after
it on the same thread could overlap. The call holds no GIL while it waits,
which is what lets the I/O thread's NumPy, xarray and netCDF work proceed
beside it (measured: the integration time is unchanged while that work
runs). No model code uses host callbacks that would need the GIL during the
integration.

## Reading the log

Each chunk's report ends with

```text
  Wall: 127.7s this chunk, 1222s total (118 sim days/hr)
  Host: 18.0s output and checkpoint work for this chunk (fetch 6.0, convert 0.1, monthly 5.0, health 1.0, budget 0.0, write 1.9)
```

`Wall` is the integration alone, as before (the running sim-days/hour
includes the compile in chunk 0); `Host` is that chunk's host work, which
overlapped the following chunk's integration. A `Host` time
approaching `Wall` means the I/O thread is about to become the critical path
(for example on a host whose CPUs are oversubscribed). The parenthesis
splits it into device-to-host fetch, Dataset conversion, monthly-mean
accumulation, health check, aerosol budget and file writes.

The I/O thread shares CPU cores with the threads that launch the next
chunk's kernels. A small-grid run is launch-bound (the GPU is idle for much
of each step), so on a host with only a couple of cores the I/O thread's
work delays kernel launches and lengthens `Wall`. `run.io_thread_nice`
raises the I/O thread's niceness (Linux, per thread, not the process) so the
launching threads win a contended core; it changes scheduling only, not
results. The default of 0 leaves scheduling untouched. Because a chunk's
report is printed by the I/O thread, it appears after the next chunk's
`Model starting` line.
