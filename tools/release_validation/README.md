# Release validation

Pre-release validation of the supported configuration matrix
(issue #638): a full-output year per member on one A100, climatological
health gates, and an SCM aerosol-pathway check. Run before tagging a
release or merging `dev` → `main`.

| member | physics | grid | pairing policy |
|---|---|---|---|
| speedy-t31 | `speedy` | T31 L8 | grey radiation |
| echam-1m-{t63,t106} | `echam` | L47 | RRTMGP + MACv2-SP |
| echam-2m-{t63,t106} | `echam-rrtmgp-2m` | L47 | RRTMGP + MACv2-SP |
| echam-jam-t63-{l47,l95} | `echam-jam` | T63 | RRTMGP + JAM |
| echam-jam-m7-t63-l47 | `echam-jam-m7` | T63 L47 | RRTMGP + JAM on HAM's M7 population |
| scm | full ECHAM+JAM physics | 1 column L47 | `scm_check.py` |

## The fast regression fixtures

The year-long runs above are the release gate; they are far too slow to catch
an accidental change during development. The same matrix therefore also backs
a **fast** regression — a few minutes per member — in
`jcm/model_test.py::test_release_matrix_default_statistics`, gated behind
`JCM_RUN_GPU_INTEGRATION_TESTS=1`.

Each member's fixture is a pair: the **bands** (`<member>_statistics.nc`,
committed under `jcm/data/test/release_matrix/`, tens to a few hundred KB so a
change shows up as a reviewable diff) and the **init state** it resumes from
(hosted on the data mirror under `bundles/<grid>_<levels>/init_states/`, since
it runs from a few MB to several GB). The bands describe the window that follows that exact state, so the two
are only meaningful together and are regenerated together — one command per
member, on a GPU:

```bash
CUDA_VISIBLE_DEVICES=<idx> python -c "import os; os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'; from jcm.data.test.release_matrix.generate_stats import generate; generate('echam-1m-t63', out_dir='/scr/$USER/fixtures', init_state='/scr/$USER/states/echam-1m-t63_<tag>.msgpack')"
```

`init_state` is the member's **warm state**: the end state of a full
release-validation year (the non-JAM members' year 1; the JAM members' year 2 or
later, since year 1 is the aerosol spin-up). The fixture is spun up 5 days from
it, and the band file records where it came from (`init_state_source`: the run,
its length, code and environment — read from the `<state>.provenance.json` that
must sit beside the state). Without `init_state` the spin-up starts from the
preset's own init, and the band file says so (`init_state_provenance`).

`XLA_PYTHON_CLIENT_PREALLOCATE=false` lets each worker grow only up to
`XLA_PYTHON_CLIENT_MEM_FRACTION` of the card (0.75 by default). On a 40 GB
A100 (Derecho) that is too little for `echam-jam-m7-t63-l47`'s stats window,
so export `XLA_PYTHON_CLIENT_MEM_FRACTION=0.93` there; the workers inherit it.

The workers take their precision from the environment, and a state's
precision is not converted on load, so each fixture must be generated and
checked at one precision. The JAM members' fixtures are not all the same: the
two MAM4 members' are float32 (`MAM4_JAX_ENABLE_X64=0`), and the M7 member's
is float64, because its 3.1 year ran at the M7 core's default
(`M7_JAX_ENABLE_X64=1`). Run the regression, and generate a fixture, with
`MAM4_JAX_ENABLE_X64=0 M7_JAX_ENABLE_X64=1`; under `M7_JAX_ENABLE_X64=0` the M7
member fails to load its state, naming the dtype.

Then upload the file it wrote — `<member>_fixture_<digest>.msgpack`, whose
name carries a digest of its own contents — additively under that member's
`init_states/` prefix (see `docs/source/design/data_mirror.md`). Upload it
under exactly the name `generate` produced: the band file records that path.
Mirror reads resolve at the pinned commit (`MIRROR_REVISION` in
`jcm/data/remote.py`), so bump the pin to the upload's commit in the same PR as
the bands, or no run can read the new state.

Before uploading, validate the new pair locally: point
`JCM_FIXTURE_STATE_DIR` at the directory holding the generated state(s) and
run the test. With it set, each member reads its state from there (digest
checked) and never from the mirror; a member whose state is absent is skipped,
named. A band file marked `hosted_state="pending"` (a state deliberately not
published yet) is skipped for the same reason when its state is not local, but
is validated like any other member when `JCM_FIXTURE_STATE_DIR` holds it.

**Bands are tied to a data-mirror commit.** `generate` records the commit its
inputs were read at as the band file's `data_mirror_revision`. The regression
fails a member whose band file names a different commit than the run's, with
"fixture generated at <A>, run uses <B>: regenerate the bands", instead of
reporting an input change as a physics regression. A band file without the
attribute predates it and is compared with a warning.

**The `noise` floor is the drawing host's.** XLA's GPU scatter is not
order-deterministic by default. On the UCSD A100 workstation two runs of one
window from one state differ in the last digits and diverge over the five
days, for every member, so bands drawn there carry a non-zero `noise`; on
Casper's A100s every repeat is bit-identical and `noise` is exactly zero. A
zero-`noise` band is narrower than the spread the other host shows: of two
SPEEDY windows run on the workstation against a Casper-drawn band, one reached
1.7 half-widths. `XLA_FLAGS=--xla_gpu_deterministic_ops=true` makes a window
bit-reproducible on one host (three SPEEDY windows and two JAM T63 L47 windows
identical on the workstation) but lands on neither host's default trajectory,
so it does not stand in for the measured spread. A band is therefore reliable
only on the host that drew it; a host-independent `noise` is tracked in #1204.

**Fringe levels of a cloud are banded against the profile peak.** For cloud
water, cloud ice and the cloud-borne aerosol masses, a level whose band mean is
non-zero and under 1 % of the variable's profile peak gets a half-width of at
least 1 % of that peak. The five-day global mean there is a handful of convective events and
differs between identical runs by several times itself, which a spread drawn
from seven windows does not cover; `_assert_within_release_bands` in
`jcm/model_test.py` carries the measurement. Every other variable, and every
level that holds 1 % of a peak or more, keeps its statistical band.

Every band is an area-weighted global mean — the grid's Gauss-Legendre
quadrature weights, via `jcm.analysis.global_mean`, never an equal-weight mean
over latitude rings — computed by the one reduction that both `generate` and
the test use. Band number concentrations, and the cloud-borne Aitken-mode
masses of the JAM members, are column burdens weighted by the layer air mass
`dp/g` (the `pressure_thickness` diagnostic): `air_density * layer_thickness`
is not a mass weight, because `layer_thickness` is floored at 10 m. Every
reduction propagates NaN, so a partially non-finite run fails its member
rather than averaging the finite cells into a band-sized mean.

Both are built through the member's **validated preset**, the same recipe this
directory's `matrix.yaml` names, so the regression covers what the project
claims to support rather than a composition invented for the test.

Two things to know before reading a failure:

- These are **regression** bands, not a climatology. They come from a short
  window after a short spin-up; drawn from a **warm state** (a full
  release-validation year, see above) they follow a year of spin-up — the JAM
  aerosol burdens take months to settle — and drawn from the preset's own init
  they band a cold-start transient, a weaker signal. The band file's
  `init_state_provenance` says which. A failure means "something changed", not
  "the physics is wrong".
- The **ECHAM members' bands describe the v3.1 calibration** (#1164): its
  cover, autoconversion, droplet-floor and aerosol defaults
  (`docs/source/design/jam_aerosol_retune.md`). They are drawn from warm states
  at the shipped values: the T63 members' from the calibration's 365-day
  confirmation years, the T106 and L95 members' from a year at those values
  (two for L95's aerosol); `speedy-t31`'s from a year from its preset's own
  init on the same tree. Drawn that way a JAM member's burdens are on their
  plateau, where a from-cold five-day window is still on the dust emission
  ramp. A band drawn before a calibration describes the previous cloud and
  aerosol climate, so a calibration redraws every member whose defaults it
  moves, in the same PR; a failure on bands drawn on the current defaults is a
  regression.

## Workflow

On Derecho (PBS); the same members as Kubernetes Jobs are under
[Workflow on Nautilus](#workflow-on-nautilus-kubernetes).

```bash
# 1. Generate + submit the year runs (Derecho; JAM aux inputs are the
#    present-day climatology mirror bundles, fetched at generation time)
python tools/release_validation/launch.py --repo . --submit

# 2. SCM member (CPU, ~15 min)
python tools/release_validation/scm_check.py 10

# 3. Health-check each finished run (exit 0 = all gates pass)
python tools/release_validation/health.py $SCRATCH/jam_runs/mx_<member>_<tag> \
    --last-n 40 --log runs/mx_<member>_<tag>.log
```

**The data-mirror commit is part of a validation run's provenance.**
`launch.py` records it in `<rundir>/mirror_revision.json` at first launch and
exports it into every job (a PBS job does not inherit the submitting shell).
`--resume` reuses the recorded commit; an explicit, different
`JCM_MIRROR_REVISION` is refused unless `--force-mirror-revision`, which
records the new commit and opts the job in to resuming across the switch.
If a forced launch dies before its first checkpoint, re-issue the same
`--resume --force-mirror-revision` command, which regenerates the opt-in; the
record stores only requested/source/commit/written.
Compare two validation runs only at the same commit.

Every artefact of a launch — rundir, PBS job name, outputs, log — is
namespaced by a run tag, which defaults to the launched repo's HEAD short
SHA (`--tag` overrides it; outside a git checkout it falls back to the UTC
date). A member is a *fresh* year, so `launch.py` refuses to write a job
whose rundir already holds a `checkpoint.msgpack` (or its `.prev`, which
`run_chunked` resumes from when the live file is missing): continue that
integration with `--resume`, or launch under a new `--tag`. The tag is what
keeps two branches' validation runs of the same member apart: sharing a
rundir lets `run_chunked` silently resume the other branch's checkpoint
(#701).

A FAIL is a recorded verdict, not necessarily a blocker: members with
known characteristics (the 1m bright-cloud TOA, SPEEDY's wet bias, the
JAM soa/ss calibration items tracked in JEM-Cal#4) fail their gates by
design until fixed or the matrix declares them expected. Post the table
as-is.

Gates: NaN scan on every saved variable; TOA net |≤10| W/m²; precip
2–4 mm/day; cloud cover 0.5–0.9 (SPEEDY 0.4–0.8, see below);
near-surface T 278–295 K; AOD₅₅₀
0.02–0.35; JAM per-species burdens vs loose AeroCom ranges. `--last-n 40`
scores the settled ~200 days of a from-zero spin-up year (full spin-up is
~9 months — see #638); a warm-started or second year's JAM aerosol drift
is scored over the whole run instead, detected automatically (#1081, see
below). The checker speaks both the ECHAM and SPEEDY field
dialects. Post the table to the release issue; compare settled sim-days/hr
against the baselines in #638 (>15% drop = runtime regression).

**Cloud cover** is ECHAM's own total cover `aclcov` — maximum-random overlap
of the instantaneous cloud fraction, `mo_cloud.f90` §10.2 — **accumulated in
the model** and saved as `clouds.total_cloud_cover` (the mean of the per-step
cover over the output interval, which is ECHAM's `paclcov` accumulation). A
total cover is the basis the satellite climatologies are quoted on, and the
online value is a deterministic function of the model's own fraction. Output
written before the field existed is still scored, from the offline overlap of
the saved `clouds.cloud_fraction` (`jcm.analysis.total_cloud_cover`), with a
`NOTE` saying so: that is an overlap of a time-mean profile, and it reads
**low** against the online cover (usually; the bias can have either sign, so it
is an estimate and not a bound). The gate's JSON record carries `basis` (`online`, `offline_mean_profile`, or
`speedy_cloudc`) so a table can say which it scored.

The observed total cover is printed beside the gate as `cloud_cover_obs`
(0.63: ESA-CCI CLOUD v3.0 AVHRR-AMPM `clt`, 1997-2016, global mean) and written
to the JSON under `references`. It is a reference, not a band.

The ECHAM band is **0.5–0.9**, placed on the maximum-random definition:
max-random reads +0.06 to +0.15 above a column max (+0.11 to +0.15 on the
pre-#690 years and a spin-up arm, +0.06 on the settled post-#707 control
years), so a band carried over from column-max experience would fail correct
members on the ceiling for a purely definitional reason. The online cover reads
above the offline overlap of the same run, which moves a member toward the
ceiling.

SPEEDY scores its own `shortwave_rad.cloudc` — an RH-based column cover with
no profile to overlap, and untouched by this work — so it gates on its own
**0.4–0.8**. Shifting it with the ECHAM band would tighten the floor of the
member that sits closest to it (recorded 0.57 and 0.58) for a reason that
does not apply to it.

Two more covers are **printed and not gated**: `cloud_cover_colmax`, the
column maximum of the saved fraction (a lower bound, kept so the #638/#782
tables stay readable), and `cloud_cover_radiation`, the McICA sub-column
cover the RRTMGP flux solve integrates (dropped when the run saved none, or
an all-zero field under grey radiation; the NOTE says which). The McICA
cover is a **different measurement, not a cross-check**: it is the cover of
the RH-diagnosed fraction radiation sees before the microphysics' write-back,
masked by condensate, with its own thin-cloud threshold and a finite sample
of sub-columns, so a gap between it and the gated cover is expected (+0.04 on a
measured warm-start arm).

**Cover numbers from before #707 are not comparable with these** — that PR
gave the 1M scheme ECHAM's `ccwmin` cover write-back, which redefined what
`clouds.cloud_fraction` counts. Its measured size (−0.066 of low cloud for
+0.15 W/m²: bookkeeping, not cloud) is a **column-max** figure and does not
carry over to the other definitions, where it is unmeasured. Rationale,
the measured table and the #782 decomposition:
`docs/source/design/cloud_cover_gate.md`.

### The JAM aerosol block

On a run whose saved variables show JAM is composed (modal mass tracers
plus a `jam_*` diagnostic namespace), `health.py` adds the statistics from
`aerosol_stats.py` — also runnable on its own:

```bash
python tools/release_validation/aerosol_stats.py $SCRATCH/jam_runs/mx_<member>_<tag>
```

It reduces each chunk file separately (a JAM year is ~60 GB and must never
be opened as one array, so budget ~40 min for a full T63 L47 year;
`--series-out` saves the reduction and `--series-in` re-scores it without
re-reading the run) and reports per-species burdens including the
cloud-borne phase, their logarithmic drift (a straight line over the final six
months of a record shorter than a year; over the final year of a longer one, fit
jointly with the annual harmonic because the sources are seasonal),
lifetimes, the mass-budget residual, sulfate's upper-level and hemispheric
distribution, AOD/Ångström, near-surface CDNC and N100, and the modal dry
radii. Three of those are **absolute gates**, not climatological ranges:
`|d ln B/dt| < 0.002 /day` (a record shorter than a year) or `< 0.003 /day`
(a year or more: 3 sigma of the annual-harmonic fit's scatter on stationary
years), `|budget residual| < 5 %`, and the per-step
dynamics residual `budget_dyn/mass < 0.1 %/step` from the #713 in-step gauge.
They exist
because an aerosol runaway (#658) stays inside a ×3-slack range gate until
its final fortnight — the drift statistic is what sees it coming, and the
residual says whether the cause is a source or a sink.

The residual's **sign** matters. Negative (more deposited than entered) is
mass creation and cannot be explained away. Positive (emitted mass
unaccounted for) is what a missing sink *diagnostic* also looks like, and on
output written before the #722 removal-ledger fix `dry_*` omits Slinn dry
deposition entirely — so the gate names that caveat instead of calling it a
leak. The drift gate reads burdens only and is unaffected either way.

The dynamics gate answers a different question from both: whether the
*transport* conserved mass. The runaway that motivated these gates was
semi-Lagrangian non-conservation, not aerosol physics — see the design doc.

**A warm-started or second year is scored on the whole-year fit, never
`--last-n`'s six-month window** (#1081): that window exists to skip a
cold-start's spin-up ramp, which a warm start never has. This is detected
automatically from the run's own `.hydra/config.yaml`
(`init.kind=from_state`, the same provenance a second year is produced
with) — `--warm-start {auto,yes,no}` overrides it explicitly — and affects
only the drift/ledger/mean (REQUEST) window; `--last-n` keeps its documented
meaning for every other gate, including the annual-budget window below.
**POA and BC**, whose emission is a prescribed external climatology rather
than the model's own interactive dust/sea-salt emission, additionally get a
periodic-box correction on the whole-year fit: a box driven by the run's own
emission series and a single constant lifetime has zero drift by
construction, and its own fitted slope is the fit's artefact on this run's
seasonal shape, which is subtracted from the raw slope before gating. Both
the raw and corrected slopes are reported (`raw_dlnB_dt_<sp>_per_day`,
`box_dlnB_dt_<sp>_per_day`; `dlnB_dt_<sp>_per_day` is the gated, corrected
one). Neither the limits above nor the dust/sea-salt path change — see
`docs/source/design/jam_regression.md`, "Which window, and the box-model
correction".

**The annual dust-emission budget reads the whole run directory, not
`--last-n` (#1010).** `DUST_EMISSION_TG_PER_YR` (400-2600 Tg/yr) is drawn on a
full T63 year, so `dust_emission_tg_per_yr` is always scored from the run
directory's own trailing year — its last 365 days, or the whole directory
when it holds less — regardless of what `--last-n` sliced the drift/ledger/
mean statistics above to. `--last-n 40` (200 days) therefore still scores it
whenever the run directory itself covers a year or more; it reads UNSCORED
only when the *run* is genuinely that short, never because of the `--last-n`
choice. The band was calibrated on full years including their first months,
so the whole record — cold-start ramp included — is the like-for-like window,
not a transient to discard. The printed table and `health.json`'s
`aerosol_stats` carry `dust_window_days` beside the statistic (and
`record_days` for the drift/ledger window), so a reader can tell which window
produced which number.

**Nothing passes by absence.** The drift and closure statistics need a window
of at least 90 days (below that a fitted slope is its own noise), the dynamics
gate needs, per species, the gauge, its mass denominator and a timestep, a
lifetime needs both deposition ledgers, a species the run does not carry has
no burden to score, and the annual dust budget needs the run directory itself
to span at least 300 days (see above — `--last-n` does not change this one).
Every one of those is printed as `UNSCORED` with its reason and counted in
the summary line, because a missing row would otherwise be indistinguishable
from one that passed. Use `--last-n` to pick the settled months for the
drift/ledger statistics, not to shrink the window below the floor.

**An UNSCORED gate does not fail the exit code, by design.** The commonest
causes are the user's own `--last-n` and a species the configuration does not
carry, and failing those would make the tool unusable for the windows it is
documented to support — so the report names them and the exit status ignores
them. The one exception: scoring *nothing at all* exits non-zero, because a
report that measured nothing has not passed anything and a harness reading only
the return code would otherwise see success. A release gate that wants a
stricter rule should read the `UNSCORED` lines, which is what they are for.

Non-JAM members skip the block. Rationale and the regression tolerance tiers:
`docs/source/design/jam_regression.md`.

Lean by construction: `matrix.yaml` members reference the validated
preset table in `tools/benchmark.py` (`PRESETS` — the single home of
known-good override sets), `health.py`'s burden gates derive from
`tools/jam_burden_report.py`'s shared species/anchor table (anchor
range × slack 3) applied to `aerosol_stats.py`'s annual means, and
per-grid inputs resolve automatically (`terrain=auto`,
`forcing.ozone_file=auto`), prefetched at submit time by `launch.py`.
SPEEDY profile facts (default run group + init; the longrun sponge
spans the whole L8 atmosphere) live with its preset in benchmark.py.

## Workflow on Nautilus (Kubernetes)

The same members as Kubernetes Jobs on the NRP Nautilus cluster (skill
`kubernetes-jcm-runs`): a pod has its A100-80GB to itself, and output lands
on the `jcm-runs` volume under `/runs/mx_<member>_<tag>/`. The Job is the one
`.claude/skills/kubernetes-jcm-runs/scripts/mkrun.py` builds for every
production run (`job_manifest`: pinned clone, GPU check, resume from the
checkpoint on every retry, health and day-count gates); `launch.py` supplies
the member's overrides — the list the PBS job runs, with the rundir on the
volume.

```bash
export SCRATCH=/scr/$USER    # launch records + fetched runs: $SCRATCH/nautilus_runs
export PATH=/data/dwatsonparris/micromamba/bin:$PATH             # kubectl

# 1. Inspect, validate against the API server, submit. The commit must be on
#    GitHub: the pod clones it from there.
python tools/release_validation/launch.py --site nautilus > /tmp/matrix.json
kubectl apply --dry-run=server -f /tmp/matrix.json
python tools/release_validation/launch.py --site nautilus --submit

# 2. Watch (the COMPLETIONS column; each Job tees its log to run.log too)
kubectl get jobs -l jcm-run
kubectl logs -f job/jcm-run-mx-<member>-<tag>

# 3. A Job that spent its retries (or was deleted): continue its run
python tools/release_validation/launch.py --site nautilus --members <member> \
    --tag <tag> --resume --submit

# 4. Copy a finished run off the volume, then score it as on Derecho
python tools/release_validation/launch.py --site nautilus --fetch \
    --members <member> --tag <tag>
R=$SCRATCH/nautilus_runs/mx_<member>_<tag>
python tools/release_validation/health.py $R --last-n 40 --log $R/run.log \
    --json $R/health.json
```

What the Kubernetes door adds, and why:

- **Pinned code.** `--pin jcm=REF` (default: the launched checkout's HEAD) is
  resolved to a full SHA when the Job is generated, and refused unless a
  branch or tag on GitHub contains it — an unpushed commit would otherwise
  fail only once a node was found and the image pulled. A branch or tag name
  means the one on GitHub. The default tag is the pinned commit's short SHA,
  so the run's name matches the `jcm=<sha>` its outputs record; the member
  definitions (`matrix.yaml`, `PRESETS`) are read from the launching
  checkout, which is warned about when it is not the pin. The image is
  pinned the same way: the site's `:latest` is resolved to its digest when
  the Job is generated, so an eviction retry or a resume weeks later runs the
  image the launch began on, and a republished image is a new launch.
- **The pinned commit's own environment.** The image carries an older jcm
  release, so the pod installs the pinned commit with its own requirements and
  the `mam4` extra (`pip install -e '/work/jcm[mam4]'`, what CI installs),
  holding the image's CUDA jax fixed by a constraint; the GPU check follows.
  The pins are mostly floors, so the first attempt writes what it resolved to
  `<rundir>/requirements.lock` and every later attempt of the launch installs
  exactly that — a release made mid-run cannot change the model across a
  checkpoint.
- **Inputs resolve in the pod,** which has network: the JAM aux inputs stay
  `hf://` URLs read at the mirror commit the Job exports
  (`JCM_MIRROR_REVISION`, recorded in `mirror_revision.json` exactly as on
  the PBS path). They are still prefetched here first, so a missing input
  refuses before a GPU is claimed; an `hf://` warm-start state is checked at
  the mirror commit, and one on the volume by the pod before it clones.
- **One run directory, one launch, one start.** Each launch is recorded as
  `$SCRATCH/nautilus_runs/<run>/launch.json` — the code pin, image, override list,
  length and Job name, with a digest — beside the manifest (`job.json`) and
  the mirror record. The generating node cannot see the volume, so the pod
  does what `check_fresh` does for a PBS rundir: it writes the same record
  into the rundir on its first attempt and refuses a Job whose definition
  differs or a checkpoint no record claims, and a Job launched without
  `--resume` refuses a checkpoint that another Job wrote (the Job's own
  retries pass: it lists its uid, from the pod's
  `batch.kubernetes.io/controller-uid` label, in the rundir's `JOBS`).
  Without this a reused tag — another machine, or a fresh relaunch after the
  Job was deleted — would resume an existing integration and report it as its
  own (#701). Regenerating the same launch is a no-op, and keeps its recorded
  mirror commit, so inspect-then-`--submit` works; a different definition
  under a recorded tag is refused.
- **Resuming.** Evictions need nothing: every retry (`--retries`, default 20,
  is the eviction budget) resumes from the checkpoint. `--resume` re-emits the
  recorded launch — whatever HEAD is now — and refuses `--pin`, `--days`,
  `--init` and `--extra`, since a resumed run must continue as it began.
  Precision is not in the launch record: every job runs at `PRECISION_ENV`,
  and an M7 run launched before that set `M7_JAX_ENABLE_X64=0` wrote float64
  checkpoints, which a float32 job refuses to load, so it resumes only from a
  checkout of that time. With
  `--submit` it replaces the finished Job of that name (Jobs are immutable;
  the output stays on the volume and its log in `run.log`) and never touches
  a running one. `--force-mirror-revision` works as on the PBS path, and
  only with `--resume`: a fresh Job never carries the opt-in. The pod also
  writes the mirror record into the rundir beside the launch record, so a
  launch copied to another machine with `--fetch` resumes there at the
  mirror commit it runs at; `--resume` without a mirror record is refused.
- A Job that fails deterministically (a refused rundir, a bad override)
  restarts until its retries are spent, holding its GPU in back-off:
  `kubectl delete job <name>` once the log shows why.
- `--job-prefix` (default `jcm-run`, mkrun.py's) gives a campaign sharing the
  namespace its own Job names. A Job name longer than 63 characters, or a
  tag or suffix with capitals, is refused rather than truncated or
  lowercased, because either would fold two runs onto one Job.
- `--memory` (default `64Gi`) is the pod's host memory. An OOM-killed
  container restarts at its checkpoint and dies there again, so raise it and
  `--resume`; it, like `--retries`, is not part of the launch definition.

### Retune arms (#682)

An arm is one member with a warm start, a length and extra Hydra overrides,
under a suffix that goes into its run name — its own rundir, Job and label.
A sweep is one invocation per arm, or a small loop; the control is the same
command without `--extra`:

```bash
TAG=$(git rev-parse --short HEAD)
STATE=/runs/mx_echam_jam_t63_l47_<spin-tag>/mx_echam_jam_t63_l47_<spin-tag>_day180.ckpt
L="python tools/release_validation/launch.py --site nautilus \
   --members echam-jam-t63-l47 --tag $TAG --days 60 --init $STATE --submit"
$L --suffix control
for e in 5 20 30; do    # Tiedtke's penetrative entrainment, 1e-5 /m (ECHAM: 10)
  $L --suffix entrpen$e --extra ++physics.convection.entrpen=${e}e-5
done
```

`--init` takes an `hf://bundles/<grid>_<levels>/init_states/...` state or a
path on the volume, at the precision the launcher runs every member at,
float32 (`PRECISION_ENV` in `launch.py`). The M7 member's hosted
`_v31_warm.msgpack` is float64 and a float32 run refuses it; warm-start that
member from its float32 copy,
`hf://bundles/t63_l47/init_states/echam-jam-m7-t63-l47_v31_warm_f32.msgpack`; `--extra` overrides land last, so they win — except the
run length (`run.total_time`, `run.end_time`), which is refused there: it is
`--days`, the target the completion gate checks. Warm-start
from something that does not move: a permanent archive
(`<prefix>_day<N>.ckpt`, written every 30 days by the JAM members) or the
final checkpoint of a finished run — not the rotating `checkpoint.msgpack` of
one still running. The factory-built JAM presets take per-scheme fields as
`++physics.convection.<field>=` (#935), the sea-salt and DMS emission scales
as `++physics.seasalt.scale=` and `++physics.dms.flux_scale=`, and the
calibrated wet-removal scales as `++physics.wetdep.incloud_scale=` (in-cloud
removal), `++physics.wetdep.impact_scale=` (the inertial-impaction efficiency
of the Slinn below-cloud collection; HAM's Croft tables, which carry M7's
stratiform below-cloud removal, have no such term) and
`++physics.conv_transport.conv_scav_scale=` for the convective in-plume
scavenging (likewise `drydep`, `sedimentation`, `activation`, `oxidants`,
`sulfur_gas`, `aqueous`, `cloud_borne_exchange`, `tracer_diffusion` and
`anthropogenic_params`: `++physics.<scheme>.<field>=`, an unknown field is an
error listing the valid ones; the `oxidants` proxies are superseded by the
oxidant climatology a run supplies, which is the default). `++` adds the key
or overrides the preset's own value; Hydra's `+` fails on a key the preset
already sets, as the JAM presets do for their calibrated levers. `dust`'s door is
layered on the `jam_dust_*`-flag-selected preset rather than a bare class
default, so `++physics.dust.<field>=` composes with
`physics.jam_dust_nduscale_scale=` rather than overriding it. The term-list
presets (echam-1m/2m) as `+physics.terms.tiedtke_convection.params.<field>=`.
On the PBS path the same flags build the same arm, but `--resume` there
regenerates from the command line, so repeat them.

### Fetching, scoring and ingesting

`--fetch` copies `/runs/<run>/` into `$SCRATCH/nautilus_runs/<run>/` (not the
PBS door's `jam_runs`, so a PBS and a Kubernetes run of one name never share a
directory) through a
throwaway CPU pod that mounts the volume read-only
(`kubernetes-jcm-runs/scripts/fetch_run.py`), skipping checkpoints unless
`--with-checkpoints` (the JAM archives run to ~1 GB each), and never over the
local `launch.json` that `--resume` reads: when the volume's copy differs or
is absent, the run on the volume is not this launch, and nothing is copied
(fetch it elsewhere with `fetch_run.py <run> <dest>` if it is wanted). The copy is incremental: a file already copied at the volume's
size and modification time is skipped, so re-running it after an interrupted
stream copies only what is missing, short or rewritten since, and it exits
non-zero while anything is missing or short. One member that fails (never
launched, a reader pod that will not start) is reported with the others.

The `jcm-runs` volume is shared and finite (500 Gi, and a JAM year of 5-day
chunks is tens of GB), so once a run is fetched and scored, remove it from
the volume — unless an arm still warm-starts from its checkpoints: a
short-lived pod that mounts `jcm-runs` read-write and runs
`rm -rf /runs/<run>` on that one directory, then is deleted.

Copying was chosen over scoring inside a pod because it needs less new code:
one small copy helper, after which `health.py`, `aerosol_stats.py` and
jcm-monitor's ingest run unchanged on a local directory, exactly as on a
Derecho run. Scoring in a pod would mean rebuilding the run's checkout and
environment there, and the monitor re-scores a raw run directory with the
run's own `health.py` anyway. The cost is moving the chunk files (tens of GB
for a JAM year) through `kubectl exec`.

A fetched run directory is what jcm-monitor's `ingest` takes: it reads the
run's `.hydra/` (the Job sets `hydra.run.dir` to the rundir), the chunk files'
`*.provenance.json` sidecars and `run.log`, and scores the run with the
`health.py` of the commit the run records. From the monitor's checkout
(`~/jcm-monitor`, see its README):

```bash
<monitor root>/venv/bin/python -m monitor.run ingest \
    $SCRATCH/nautilus_runs/mx_<member>_<tag> \
    --experiment rc-3.0.0 --arm <member> --member <member> --last-n 40
# a retune arm: the monitor keys it by the arm's model-defining overrides
<monitor root>/venv/bin/python -m monitor.run ingest \
    $SCRATCH/nautilus_runs/mx_echam_jam_t63_l47_<tag>_cape150 \
    --experiment tiedtke-retune --arm cape150 --member echam-jam-t63-l47
```
