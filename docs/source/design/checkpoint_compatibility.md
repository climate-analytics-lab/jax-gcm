# Checkpoint compatibility and migration

A checkpoint written by `jcm.checkpoint.save_checkpoint` holds exactly the
pair a run needs to continue — the backend-native dycore state and the
cross-step physics carry — plus an exact Gregorian datetime, integer step
count, run origin, timestep and elapsed sim-day count. It is restored
against a *destination* model that has already been bootstrapped, so the
model, not the file, supplies the pytree structure the arrays are poured
back into.

That makes a checkpoint a serialization of a live `Model`'s state, not a
self-describing archive format. Two consequences shape everything below:
a checkpoint is only portable between models that agree on the grid, the
levels and the physics composition; and the file needs enough metadata of
its own to say *which version's* conventions its numbers follow.

## What is stamped

Every checkpoint records:

| Key | Meaning |
| --- | --- |
| `schema_version` | integer on-disk layout version (`jcm.checkpoint.SCHEMA_VERSION`) |
| `jcm_version` | the writing installation's version, for provenance |
| `elapsed_days` | sim-days the donor run had completed |
| `clock` | normalized integer days/seconds, origin, step count and timestep (schema 2) |
| `dycore`, `physics` | the state arrays, each keyed by its **pytree name** |
| `physics_fields` | the ordered child names of each physics-carry struct/group |
| `dycore_tracers` | the saved tracer names, each with its `nondimensionalize` flag |
| `prognostic_carry_slots` | carry keys the writing composition called prognostic |

The array keys are what make migration possible. `tree_math.struct`
registers its structs without key paths, so JAX labels their children by
position; `jcm.checkpoint` recovers the field *name* from the dataclass
field order (child *i* is field *i*) and joins the path into
`tracers.qc`, `radiation.lw_flux_up`, `_prev_step.specific_humidity`.
Matching on those names instead of on a flat leaf index is what decouples
a checkpoint from the exact field set of the jcm that wrote it.

`physics_fields` and `dycore_tracers` are not needed to match arrays —
the names already do that. They record what the *writing* model declared,
which is the only thing a future unit migration can key on (see below)
and the first thing to read when a restore is refused.

## Exact-clock restart boundary

Schema 2 checkpoints resume only with the same `start_time` and timestep.
The loader validates that datetime, step count and elapsed duration agree.
Files predating schema 2 cannot continue a v3 run: their old seasonal
interpretation is not recoverable from the dynamical state. Import their
fields with `as_initial_condition=True`, which resets both clocks to the new
experiment origin. Unstamped files still require the explicit unit assertion
below. The `init=from_state` importer selects this initialization mode.

## The TTE-TKE interface rows (schema 4)

Schema 4 moved the TTE-TKE carry's `vertical_diffusion.tke`,
`thv_variance`, `km` and `kh` from full levels onto ECHAM's interface rows
(#996, {doc}`tte_tke_closure`): row `k` is the interface below full level
`k`, where an earlier file's row `k` held the interface above it. Loading a
file of schema 3 or earlier (stamped, or unstamped with `unstamped_scale`)
moves those rows up one and gives the new surface row what the scheme writes
there (0 for `km`/`kh`, the lowest interior interface's value for the variance
and, until the scheme's first step replaces it with the surface layer's, for
TKE); the INFO log
names the fields moved. The migration keys on the field names the file
carries, so it applies to any composition with a TTE-TKE term and to nothing
else.

## What migrates automatically

**A changed physics-carry field set.** A field the destination model
carries but the file does not have takes the freshly bootstrapped model's
value for it (`PhysicsTerm.initial_carry_state`, i.e. `.zeros()` for most
slots, or the term's documented seed such as TTE-TKE's cold-start zero).
A field the file has but this model no longer carries is dropped. Both are
logged at INFO on the `jcm.checkpoint` logger, naming the fields, so a
resume is auditable.

This is safe for the class of change that keeps occurring: carry fields
are diagnostics that terms rewrite within a step or two of the restart.
The one bounded exception is a radiation sub-cycle cache seeded this way,
which starts one radiation interval (default 2 h) stale — the same
staleness `init=from_state` already accepts, and negligible against
losing the restart. The land albedo of the last radiation solve
(`surface.land_albedo_at_solve`, which the land energy balance absorbs the
held shortwave through) is such a cache field: a file without it restores it
as 0, "unset", and the land uses the current step's albedo until the next
solve, at most one radiation interval.

**Except where a field is a deterministic function of another one the file
does carry.** A field the destination model declares in
`checkpoint._DERIVED_ON_MIGRATION` is computed from its registered source
field instead of taking the generic fresh-carry seed, whenever that source
field was itself genuinely restored (not also seeded). The class-default
seed is wrong for exactly these fields: it reflects the term's documented
*initial* value, not a function of whatever the restored sibling field
evolved to. Two worked examples, both logged separately from a plain seed
(naming the derived field):

- `mod_radcon.emis2` (speedy_shortwave/speedy_longwave's `-expm1`-based
  longwave layer emissivity, #571): a file from before it existed restores
  the evolved `tau2` it was introduced to pair with, and the migration
  derives `emis2 = 1 - tau2` from that restored value rather than seeding
  the class default ("fully emissive"), which would otherwise mismatch
  `tau2` for the one or two steps before the next radiation sub-step
  recomputes both together.
- The per-band direct/diffuse surface albedo quartet
  (`radiation.surface_albedo_{vis,nir}_{dir,dif}`, jax-gcm#959): a file from
  before the quartet existed carries only the broadband
  `surface_albedo_vis`/`_nir` pair, but which value each radiation backend's
  pre-quartet solve actually used it for is backend-specific — RRTMGP and
  the NN emulator blended both into one scalar for every band, while grey
  two-stream solved its two SW bands with the raw pair — so **the rule a
  backend-specific migration must follow is to ask the resumed model's own
  live term, never bake a fixed formula into `checkpoint.py`**: `fn` calls
  the destination model's composed radiation term (found generically by
  `category == "radiation"`, never a backend class name) through one method
  every radiation `PhysicsTerm` implements,
  `legacy_surface_albedo_quartet(vis, nir)`, and takes the matching element
  of what it returns. A resumed run's held radiation diagnostic therefore
  reads exactly as whichever backend is now composed would have published
  it before the quartet existed, until the next solve publishes a real one.

**Except where a slot is prognostic.** A term whose carry slot holds the
only copy of a physical quantity declares it in
`PhysicsTerm.prognostic_carry_slots`; JAM's cloud-borne aerosol phase
(`_jam_cloud_borne`) is the case, stored in the carry and in no dycore
tracer (#602). Seeding such a slot would invent mass and dropping it
would destroy mass, neither recoverable, so a restore that would have to
do either is refused. Both directions are covered: the destination
model's declaration protects a slot the file predates, and the file's own
recorded declaration protects one the reading composition no longer
carries. Every other slot in the tree today is a diagnostic — the
boundary-condition, cloud, aerosol-optics and `_prev_step` groups are
overwritten at the top of each step, TTE-TKE's prior-step TKE reseeds at
the ECHAM floor a cold start would use anyway, and the aerosol budget
gauge's lagged expectation is zero on a first step by construction.

The dycore state gets the same name matching but no filling or dropping:
its leaves are the prognostic state, which is never invented. A name
difference there means a different composition or backend and is refused.

**The humidity representation.** The Dinosaur semi-Lagrangian core stores
`tracers.specific_humidity` on the grid (`dycore.nodal_humidity`, the
default) or as spectral coefficients (`nodal_humidity: false`, and every
state written before the gridpoint default). The two have different shapes,
so the loader identifies which one a file holds by shape and converts it to
the destination model's representation
(`jcm.checkpoint._migrate_humidity_representation`), logged at INFO, in both
directions and for stamped and unstamped files alike:

* spectral → grid: `to_nodal`, clipped at 0. The spectral field rings
  slightly negative in the driest air, values the physics never saw
  (`verify_state` clips them), so the result is exactly the gridpoint
  humidity the donor's physics would have read next, and the carried copies
  of it (`_post_physics_state`, `_prev_step.specific_humidity`) stay
  consistent with it and are restored as they are.
* grid → spectral: `to_modal`, which changes the gridpoint values by what the
  truncation cannot hold. Those carried copies would then read that
  difference as one step of dynamics tendency, so the loader marks them
  "no previous step" (`_post_physics_state.valid = 0`, `_prev_step` humidity
  zero), which their consumers treat exactly as on the first step of a run.

No schema bump marks the change: the representation is recorded by the
array's shape, so an older jcm refuses a gridpoint-humidity file with its
ordinary shape error rather than misreading it, and a spectral-humidity file
stays readable everywhere.

## What is refused

* **A different grid or level count** — a shared name whose array shape
  differs. The error names the file and the leaf.
* **A different precision** — a shared name whose dtype differs (a float64
  pySES state is not a float32 one). Scalars are exempt: a bootstrapped
  template's `sim_time` is a Python float where a run leaves a 0-d float32
  array, and that pairing is exact either way.
* **A different physics composition or dycore backend** — a dycore-state
  name in one and not the other (a tracer added or removed).
* **A changed field set under a prognostic carry slot** — see the
  exception under "What migrates automatically".
* **A newer `schema_version`** than this build reads: a later schema may
  store values this version would silently misread.
* **An unstamped file** — anything written before this policy. See the
  next section for why, and for the explicit escape hatch.

Refusal is always a `ValueError` naming the file and, where there is one,
the offending leaf.
The alternative — restoring a state that deserializes cleanly but means
something else — surfaces as a NaN days later, far from the cause.

## Why an unstamped file is refused

PR #824 gave every mass mixing ratio one contract at the Dinosaur
boundary: the dimensionless kg/kg value, stored unscaled, because the
hybrid dynamics reads condensate directly in its virtual-temperature
loading term. Before that the bridge nondimensionalised the gridpoint
number as g/kg, i.e. scaled it by 1e-3 on the way in and by 1e3 on the
way out.

Feeding the same gridpoint state (`q = 8.0`, `qc = 1e-5`) through
`DinosaurDycore.initial_state` on either side of that change shows what
the *store* became:

| | stored `specific_humidity` | stored `qc` |
| --- | --- | --- |
| before #824 | 0.0284 | 1e-8 |
| since #824 | 28.36 | 1e-5 |

(Modal coefficients for the humidity column, nodal values for the
semi-Lagrangian `qc`; both rescale by exactly 1000.)

For a mass mixing-ratio tracer that settles it: the gridpoint value was
kg/kg on both sides, so a pre-#824 file holds a thousandth of the current
convention and needs ×1000. For `specific_humidity` it does not. #666
changed what the gridpoint number *means* in the same release: it was
g/kg in SPEEDY's self-consistent internals (so that package's store was
already the physical kg/kg value and must not be rescaled) and kg/kg in
ECHAM's (so that package's store was physical/1000 and must be). The
physics carry inherits the same split through
`_prev_step.specific_humidity`, which holds the gridpoint value.

The correct factor per leaf therefore depends on which package and which
generation wrote the file — and an unstamped file records neither. Nor can
it be dated: a file written between #824 and this policy is already in the
current convention and carries no stamp either. jcm does not guess between
those cases, so **pre-3.0 checkpoints are not resumable** and
`load_checkpoint` says so.

`load_checkpoint(..., unstamped_scale=...)` is the way through when the
caller *does* know how a file was written. It takes a `{leaf name: factor}`
mapping, applies it to exactly those arrays, logs each factor at INFO, and
rejects a name that is not a float leaf of this model rather than ignoring
it. `{}` is the meaningful assertion "this file needs no rescale", and the
refusal message lists this model's mass mixing-ratio leaves as the
candidates to decide about.

For a pre-#824 **ECHAM-family** donor that means the dycore's humidity
*and* every `nondimensionalize=True` tracer — condensate, and aerosol and
gas mass for a JAM composition — all by 1000, with the physics carry left
alone, because ECHAM's gridpoint values were already kg/kg:

```python
load_checkpoint(model, path, as_initial_condition=True, unstamped_scale={
    "tracers.specific_humidity": 1000.0,
    "tracers.qc": 1000.0,
    "tracers.qi": 1000.0,
    # ... every other nondimensionalize=True tracer the composition carries
})
```

A SPEEDY-family donor is the mirror image and is **not** written out here
as a recipe: by the table above its dycore humidity store was already the
physical value and must not be touched, while the gridpoint values its
carry holds moved from g/kg to kg/kg. Derive it from the table for the
composition in hand rather than copying the ECHAM one.

The same assertion reaches the `init=from_state` warm start as
`init.unstamped_scale` (entries spelled
`"tracers.specific_humidity=1000"`, because the leaf names contain dots
that a Hydra override cannot put in a dictionary key) — a
warm-start donor spun up with an earlier jcm is exactly the case. It is
deliberately *not* wired into `run.checkpoint_path`: resuming a campaign
whose own physics has changed underneath it is not something to make a
one-flag operation, and migrating the file once is explicit about what was
assumed.

## Writing, rotating and resuming a run's checkpoint

`run.checkpoint_path` makes the chunked loop (`jcm.runners.run_chunked`)
restartable: after every chunk that passes its health check the loop saves,
and a later launch of the same command continues from the file. The rules
below are what make a failed or killed save harmless and a lost checkpoint
loud.

**Cadence.** `run.checkpoint_every` (sim-days; 0, the default, is every
chunk) spaces the saves out. A save is due in three cases:

- at the first healthy chunk boundary past each multiple of it on the model
  clock, counted from the last save, so a multiple crossed by an unhealthy
  chunk is made up at the next healthy one;
- at the first healthy chunk of a fresh start, because until a checkpoint
  exists a relaunch is refused (see "No silent re-initialisation" below) and
  that window must stay one chunk long;
- at the run's last chunk, so a finished run leaves its end state.

The multiples are instants of the model clock, so a resumed run saves at the
same ones as an uninterrupted run; each attempt adds a save at its own
first chunk or end. The staged month and the `archive_ckpt_every` copies are
written only with a save and follow the same cadence.

Between saves the output files run ahead of the restart state. That is the
situation the loop already handles past an unhealthy chunk with
`run.bail_on_unhealthy=false`: a resume re-integrates from the checkpoint
and writes every chunk, snapshot and monthly file of those days again, from
the same trajectory (the same fields; the provenance attributes that record
wall time differ). This holds for a relaunch with the same configuration. A
relaunch that changes which files the run writes (another `chunk_days`,
`save_chunks=false`, fewer snapshot variables, a shorter run) leaves the
killed attempt's files for the days after the checkpoint in place under
their old names; that was already so for the one chunk after a checkpoint
and is now so for up to one cadence.

What the cadence costs is that re-integration, up to `checkpoint_every`
sim-days per kill, and a `.prev` that is one cadence older than the live
file. It also widens the loss when a run stops on an unhealthy chunk: the
last restartable state is the last save, not the last healthy chunk. With
`run.bail_on_unhealthy=false` and an unhealthy last chunk, which is not
checkpointed, every relaunch repeats up to one cadence where it used to
repeat one chunk.

**Write protocol.** `jcm.checkpoint.atomic_open` serialises to
`<path>.tmp` in the same directory, flushes and `fsync`s it, and only then
renames. With `keep_previous` (what the loop passes) the old file is renamed
to `<path>.prev` immediately before the final rename, never earlier. Every
writer of restart state goes through it: the checkpoint, the monthly
accumulator's `.monthly.new`, and the permanent `archive_ckpt_every` copies
(which nothing rotates away, so a copy cut short would otherwise sit there
looking permanent). A failure at any point, including a quota or disk-full
error from the write or the `fsync`, leaves `<path>` and `<path>.prev` as
they were and removes the partial `.tmp`, which would otherwise keep holding
the space whose absence caused the failure. Between the two renames only
`.prev` is a whole checkpoint; that two-syscall window is why the resume
reads it. A complete `.tmp` found after a kill is not trusted: nothing
validated it, and `.prev` costs one chunk (one `run.checkpoint_every`, if
that is set).

**Resume order.** The live file, then `.prev`. A WARNING from
`jcm.runners` names the file used and why the other was passed over. Only a
file that cannot be *decoded* (`jcm.checkpoint.CheckpointUnreadableError`:
empty, truncated, not a jcm payload) falls through, and an unreadable live
file is moved to `<path>.bad` so the next rotation cannot overwrite the good
`.prev` with it. A *readable* file this build refuses (another grid, physics
composition, precision or a newer schema, see above) raises as it always did,
because `.prev` is the same run's previous checkpoint and would be refused
alike; falling back would only resume an older state under a jcm that had just
said it could not read the newer one. If both files exist and neither decodes,
the run stops and names them. The monthly stream follows the clock the
restored file records: the resume takes whichever of `.monthly`,
`.monthly.new` and `.monthly.prev` is stamped with that clock. A save killed
between its two renames leaves `.prev` beside the `.monthly` that still
describes it (the new state is only staged, as `.monthly.new`); a live file
lost or undecodable after the monthly state was committed leaves `.monthly.prev`
as the match. No match is refused rather than guessed.

**No silent re-initialisation.** When nothing can be resumed, the loop
starts from `init`, which writes `{output_prefix}_day*.nc` over whatever is
there and rotates the next checkpoint over any remnant. In an empty directory
that is a first start. Next to this run's chunk files, monthly files,
`archive_ckpt_every` archives, or checkpoint remnants (`.bad`, `.tmp`, the
`.monthly*` companions; a readable `.prev` would have been resumed) it is a
restart whose checkpoint is gone,
and a scheduler that re-runs the same command on failure (a Kubernetes Job
with `restartPolicy: OnFailure`) would repeat it on every retry. The loop
therefore raises `RuntimeError` before integrating, listing what it found and
the two ways forward: put a checkpoint back (copy an archive), or point `run.output_prefix` and `run.checkpoint_path` at an empty directory.
There is no override flag; deleting the files is the explicit act. Without
`run.checkpoint_path` nothing could have been resumed and a re-run into the
same prefix remains an ordinary overwrite. A run killed after writing chunk 0
but before its first checkpoint completed is refused too, since nothing
distinguishes it from a lost checkpoint and clearing the directory is cheap
next to the alternative. That window is one chunk's host work whatever
`run.checkpoint_every` is: a fresh start checkpoints its first healthy
chunk.

The launchers that decide whether a directory is "fresh" read the same
files: `tools/release_validation` and the Derecho job generator treat `.prev`
as a checkpoint, because the resume now uses it.

## Bumping the schema

Bump `SCHEMA_VERSION` when a change alters what a stored value *means* —
units, sign, frame, layout — rather than which fields exist. Adding or
removing a physics-carry field needs no bump; name matching already
handles it.

For a bump:

1. Add the new version, with a one-line description, to the
   `SCHEMA_VERSION` docstring in `jcm/checkpoint.py`.
2. Write the migration as a step from the old version to the new one,
   keyed on the metadata the old file *does* carry (`dycore_tracers`'
   flags, `physics_fields`) — never on the destination model's identity,
   which describes the reader rather than the file.
3. If the change cannot be inverted from the file's own metadata, refuse
   that schema with an error that names what the reader would have to
   assume, and record the reasoning here.
4. Cover the migration in `jcm/checkpoint_test.py` by building a payload
   at the old schema and asserting both the migrated values and the INFO
   log.

## Related

* `jcm/checkpoint.py` — the implementation and the per-argument contract.
* `jcm.initial_states.checkpoint_state` — the same file read as a warm
  start with the clock reset, rather than as a resume.
* `docs/source/running_at_scale.rst` — the chunked/preemptible run loop
  that writes these files.
* `docs/source/science/dynamical_core.md` — the tracer contract at the
  Dinosaur boundary that the unit discussion above rests on.
