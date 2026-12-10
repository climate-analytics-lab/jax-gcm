# Boundary-condition and emissions data mirror

All jcm input data beyond the packaged T30/T63 starter files lives in the
Hugging Face dataset
[`climate-analytics-lab/jax-gcm-data`](https://huggingface.co/datasets/climate-analytics-lab/jax-gcm-data)
(issue #515). The mirror has two tiers:

**Tier A — grid-independent products** (`products/`), kept at each
source's native resolution so any future grid regrids from the highest
resolution available:

| product | resolution | source |
|---|---|---|
| `ceds_anthro.zarr` | 0.5°, monthly 1850–2023 | CEDS-CMIP-2025-04-18, summed over the 8 CEDS sectors into the three anthropogenic super-sectors, plus the residential (RCO) and energy (ENE) sectors on their own (M7 sizes them apart; each is already inside its super-sector) |
| `bb4cmip7.zarr` | 0.25°, monthly 1850–2023 | DRES BB4CMIP7-2-0 open burning |
| `era5_land_climo_2005-2014_0p25.nc` | 0.25°, 12-month | ERA5 monthly means (skt, stl1, swvl1-3, sd, fal, lsm) |
| `sso/sso_gmted2010_*.nc` | per grid | GMTED2010 30″ DEM, Lott & Miller (1997) statistics |
| `ham_biogenic_oc_aerocom2_t63_2000.nc` | T63, 12-month | HAM's AeroCom II biogenic OC (`emiss_biogenic`, year 2000), verbatim |
| `ham_input/` | — | HAM's Kazil–Lovejoy PARNUC table and O'Brien GCR ion-pair tables (the M7 core's `nsnucl = 2`), verbatim |

Both emissions stores carry PI (1850–1859) and PD (2005–2014) 12-month
climatology arrays alongside the transient series.

**Tier B — per-grid bundles** (`bundles/<grid>/`), the files the model
reads directly: `terrain.nc`, `forcing_{pi,pd}.nc`,
`emissions_{pi,pd}.nc`, `dms.nc`, the six `dust_*.nc` inputs (five Tegen,
plus the MSG-SEVIRI source map of HAM's `ndust = 5`),
`macv2_natural_aerosol.nc`, and per level count
(`<grid>_l{47,95}/`) `ozone_{pi,pd}.nc` and `oxidants_{pi,pd}.nc`.

**Yearly transient AMIP bundles** (issue #610) sit alongside the era
climatologies as one file per calendar year — download only the years
you run; a new year appends without rewriting history:
`forcing_amip/<year>.nc` (PCMDI-AMIP `tosbcs`/`siconcbcs` mid-month
SST/ice + repeated ERA5 land climatology + CR-CMIP global-annual-mean
CO2/CH4/N2O in ppmv), `emissions_amip/<year>.nc` (transient monthly
CEDS + BB4CMIP7), and `<grid>_l{47,95}/ozone_amip/<year>.nc` (FZJ
monthly ozone on model levels). Config uses a `{year}` pattern plus an
inclusive range, and mid-month boundary values need linear time
interpolation and an on-calendar start date:

```bash
python -m jcm.main forcing=amip forcing.years=[1979,1983] \
    run.start_time=1979-01-01 grid=echam_t63_l47_hybrid ...
```

Built with `python -m jcm.data.mirror.build_mirror --stage amip
--years 1950,2022` (source coverage 1870–2022; excluded from
`--stage all`).

**Yearly transient ERA5 bundles** (issue #629): `forcing_era5/<year>.nc`
prescribes *every* surface field — SST, sea ice, land temperature, soil
moisture, snow cover — from ERA5 on one land-sea mask, so land carries
real interannual variability and trend instead of the repeated
climatology in `forcing_amip`. Use `forcing=era5` for internally
consistent transient runs (land-aware calibration, AIMIP-style
integrations) and for years past PCMDI's 2022 endpoint; keep
`forcing=amip` where a protocol mandates PCMDI SSTs. SST/ice are
month-start boundary values built from 6-hourly analyses with the AIMIP
centred-window construction (which linear interpolation does *not*
reconstruct into exact monthly means — unlike PCMDI `tosbcs`; the
construction is stamped in the file attrs). Land monthly means are
blended `0.5·(prev+cur)` onto the same month-start axis; the `snowc`
ice-sheet mask and background albedo stay climatological so ice sheets
cannot flicker year-to-year. Built with `--stage era5-transient
--years 1978,2025` (buildable from 1941; land monthly means are reduced
from 6-hourly analyses outside the 1979–2022 pre-computed range; GHGs
are trend-extrapolated past 2022, stamped in the attrs). The span is the
AIMIP amip run's: 1978 so a run can start on 1 October 1978, and a 2025
file holding only the 1 January record (`era5_yearly.PARTIAL_YEARS`), the
closing sample `by_date_interp` needs to reach 31 December 2024. A partial
year's Tier A intermediates are rebuilt if their length no longer matches
`PARTIAL_YEARS`, so extending 2025 later is a constant change and a rerun.
Supported grids: `t63`, `t106`, `t127`, `t255` (Gaussian) and `ne30pg3`
(native columns, `terrain.nc` only — the pySES path interpolates the Gaussian
forcing files and uses the native CESM CEDS emissions product). `t127` and
`t255` are ECHAM's own T127/T255 grids (384×192 and 768×384) and are
**supported, not validated**: every climatological and static bundle above
exists for them, so `grid=echam_t{127,255}_l{47,95}_hybrid` resolves all of its
inputs, but they are not release-matrix members and nothing is tuned for them
(see {doc}`../science/configurations`). The yearly transient series
(`forcing_amip`, `emissions_amip`, `ozone_amip`, `forcing_era5`) are published
for `t63` and `t106` only — `TRANSIENT_GRIDS` in `build_mirror.py`, tracked
for the new grids in #888. The ne30pg3
`terrain.nc` is fully assembled: GMTED2010 SSO statistics, land fraction
from the CESM topo `LANDFRAC` (SSO zeroed below 10% land), and exact
GLL-node orography (`orog_gll` = `PHIS_gll`/g).

**MACv2 natural aerosol background** (`bundles/<grid>/macv2_natural_aerosol.nc`,
on the four Gaussian grids and, for this product alone, on `t31` and `t42`,
the grids of the SPEEDY-family configurations — `MACV2_ONLY_GRIDS` in
`build_mirror.py`; they are not published grids and hold no other bundle). MACv2-SP describes only the anthropogenic
increment of the aerosol column; this is the background it was designed to sit
on, the coarse mode (dust, sea salt) and pre-industrial fine mode of the MACv2
climatology the plumes were fitted to (Kinne 2019). ICON's `irad_aero = 18`
makes the same kind of pairing, reading the Kinne climatology for 1850 under
the plumes. Its
global annual-mean optical depth at 550 nm is 0.090 (coarse 0.058, fine
0.032). Each file holds, as twelve monthly means:

- `aod_`, `ssa_`, `asy_` for `sw_coarse` and `sw_fine` on
  `(month, band_sw, lat, lon)` and for `lw_coarse` on
  `(month, band_lw, lat, lon)`;
- `layer_fraction_coarse` and `layer_fraction_fine` on
  `(month, layer, lat, lon)`: the fraction of column optical depth in each of
  20 layers bounded by the `layer_bottom` / `layer_top` coordinates (metres
  above sea level);
- per band, `wavelength_*` (the source's nominal label) and
  `wavenumber_lower_*` / `wavenumber_upper_*` (RRTMG's limits);
- `source_surface_altitude`, the cell mean of the climatology's own surface.
  Layers below it can hold optical depth from lower source cells inside the
  cell, so it is not a floor for the fractions.

The bands are in the source's order, ascending wavelength, which is the
reverse of a wavenumber-ordered band list such as RRTMGP's; a reader maps on
the band limits, never on the index, and by spectral overlap where its own
band limits are not RRTMG's. `forcing.natural_aerosol_file=auto` resolves the
bundle for `Macv2NaturalAerosol`, which the `echam` and `echam-rrtmgp-2m`
packages compose after the plumes (see {doc}`../science/aerosol`). Its
manifest entry lists the two low-resolution grids as well as the published
ones (`"grids": "gaussian+macv2"` in `_MANIFEST_PRODUCTS`).

**MACv2-SP simple plumes are NOT on the mirror.** The Simple-Plumes
parameter file (SPv2.1, CMIP7; Fiedler & Azoulay 2025 — the CEDS-scaled
1850–2023 successor to Stevens et al. 2017 v1) is a single ~19 KB,
resolution-invariant file (plume geometry + `year_weight`/`ann_cycle`
scalings), so it ships **in the wheel** at
`jcm/data/bc/SPv2.1_18502023_CMIP7.nc` rather than being mirrored.
`forcing=macv2_sp` (i.e. `forcing.macv2_file=auto`) and
`ForcingData.from_bundles(aerosol="macv2sp")` both resolve it through
`jcm.forcing.packaged_macv2_path`; an explicit `forcing.macv2_file=/path`
overrides. Provenance + sha256 are in `jcm/data/mirror/SOURCES.md`
(source Zenodo <https://zenodo.org/records/15283189>).

## Fetching at runtime

Any boundary-file path in the Hydra config accepts an `hf://` prefix,
resolved through the local HF cache by `jcm.runners._resolve_data_path`.

**The online-aerosol emission inputs resolve themselves.** The
prescribed-emission keys (`emissions_file`, `dms_file`, `dust_file`,
`oxidants_file`, the other dust companions and `volcanic_file`) default to
`auto` (issue #640; the emissions bundle also carries CAM6 SOAG): when a prognostic-aerosol
(JAM) physics package is active, `auto` composes the per-grid present-day
bundle for the model grid at build time. So the documented-canonical run is
just the physics preset and the grid —

```bash
python -m jcm.main physics=echam-jam-aerocom grid=echam_t63_l47_hybrid
```

— which auto-resolves `bundles/t63/{emissions_pd,dms,dust}.nc`,
`bundles/t63_l47/oxidants_pd.nc` and (via `ozone_file: auto`)
`bundles/t63_l47/ozone_pd.nc`, exactly as the explicit nine-line form below
did. Prefetch the bundles on a node with internet first; a cold cache fails
loudly at build time, naming the missing `hf://` path and the fixes (prefetch,
a local path, or `forcing.<key>=null` to opt out). `auto` is the only
grid-portable mechanism — it composes the concrete per-grid bundle path itself,
so one config follows the grid without any user-facing path template. An
explicit path is taken verbatim; a `{year}` pattern is expanded per year for
`emissions_file` / `oxidants_file` (and the surface `file` / `ozone_file`), but
`dms_file` / `dust_file` are climatology-only single files — no transient
product is mirrored — and reject a `{year}` at build time.

`volcanic_file` defaults to `auto` too, and resolves the one grid-free
`products/volcanic_so2_cmip.nc` (volcanic SO₂ point sources, #1190) on every
grid, the pySES columns included: it is mapped onto the model's columns when
it loads rather than published per grid ({doc}`jam_volcanic_so2`).

The equivalent explicit form (any `*_file` still accepts an `hf://` path, and a
real-world SST/land file needs `terrain=from_file`/`terrain=auto` to match its
land-sea mask):

```bash
python -m jcm.main physics=echam-jam grid=echam_t63_l47_hybrid \
    terrain=from_file terrain.file=hf://bundles/t63/terrain.nc \
    forcing=from_file forcing.file=hf://bundles/t63/forcing_pd.nc \
    forcing.emissions_file=hf://bundles/t63/emissions_pd.nc \
    forcing.dms_file=hf://bundles/t63/dms.nc \
    forcing.dust_file=hf://bundles/t63/dust_potential_sources.nc \
    forcing.oxidants_file=hf://bundles/t63_l47/oxidants_pd.nc \
    forcing.ozone_file=hf://bundles/t63_l47/ozone_pd.nc
```

The pySES backend takes the native bundle directly —
`dycore.terrain_file=hf://bundles/ne30pg3/terrain.nc` samples the file
cells onto the physics columns by unit-sphere nearest neighbor and
takes GLL-node orography from the file's `orog_gll` (CESM topo
`PHIS_gll`), replacing the old packaged-T63 downscale. The bundle keeps
full pg3 resolution (48,600 cells) while pySES physics runs on pg2
columns (21,600), so the dycore's column-count warning is expected and
benign for this pairing. (`build_terrain`
refuses a file whose mean land fraction exceeds 0.9 — that is the
signature of a raw SSO product's DEM-validity placeholder `lsm`, which
would silently produce an all-land planet; see #596.) The same `hf://` forcing files
work there too (the column loader interpolates from any regular lon/lat
grid).

Programmatic access:

```python
from jcm.data.remote import bundle_file
terrain = bundle_file("t63", "terrain.nc")     # cached HF download
```

Fetch once on a node with internet; compute nodes then hit the cache.
`registry.json` at the dataset root records sha256 + size for every file.

### Pinned revision

Every mirror read resolves at one dataset commit: `MIRROR_REVISION` in
`jcm/data/remote.py`, or `JCM_MIRROR_REVISION` when set. The mirror is
republished in place, so without a pin a machine with a warm cache and one with
a cold cache would read different files from the same config. The Hugging Face
cache stores each file under the commit it was downloaded at, so only a copy at
the pinned commit is accepted, still with no network access once cached.

`JCM_MIRROR_REVISION` must be a full 40-hex commit sha. A branch such as `main`
is refused, because it moves: two jobs of one run could read different files
under it. The error prints the one-line `HfApi().dataset_info(...).sha` command
that resolves a branch to its current commit. Prefetch under the same value you
run with. A process reads one commit: it is fixed at the first mirror read, and
changing the override later in the same process raises.

The commit is part of a run's identity, and is recorded as such:

- **Provenance:** `data_mirror_revision` and its source (`pinned`/`env`) are
  written as `jcm_prov_*` attributes and in the sidecar, and enter the run
  hash.
- **Checkpoints** record it. A chunked resume at a different commit is
  refused unless `JCM_ALLOW_MIRROR_REVISION_CHANGE=1`.
- **Release validation:** `tools/release_validation/launch.py` writes it to
  `<rundir>/mirror_revision.json`, exports it into each job, and on `--resume`
  reuses the recorded commit; a different explicit one needs
  `--force-mirror-revision`.
- **Benchmarks:** `tools/benchmark.py` writes it to `result.json`,
  `report.md` and `run.log`.
- **Fixture bands** record it. The release-matrix regression fails a band file
  drawn at a different commit instead of comparing it.

Bumping the pin is a reviewed one-line change that alters every mirror input:
`build_mirror --stage upload` prints the new commit and the line to paste, and
bands drawn at the old commit are regenerated in the same PR.

## Hosted initial states

`bundles/<grid>_<levels>/init_states/` holds model states rather than
boundary conditions: `jcm.checkpoint.save_checkpoint` msgpack files a run can
warm-start from with `init=from_state init.file=hf://...`. They are hosted
rather than committed because they run from a few MB to several GB and are
regenerated whenever the physics they describe moves.

Three kinds live there today:

- **Warm states**, `<member>_v31_warm.msgpack`, one per supported-matrix
  member: the end state of a year at the member's release defaults, the
  starting point for a run of that member's release preset
  (`+configuration=<preset> init=from_state init.file=hf://bundles/<grid>_<levels>/init_states/<member>_v31_warm.msgpack`).
  A state holds the precision its year ran at, and a run must match it
  ({doc}`checkpoint_compatibility`): the MAM4 JAM members' are float32, and the M7
  member's, with its regression-fixture state, is float64, its core's
  default. M7 production runs are float32, and start from
  `echam-jam-m7-t63-l47_v31_warm_f32.msgpack`, the float64 state cast to
  float32 and nothing else ({doc}`jam_m7_configuration`, "Precision").
  Each ECHAM member's ends a 365-day year of its release preset on the
  physics of the revision it was written at, started from the member's previous hosted state
  (the JAM members' second such year or later: the first carries the spin-up
  of the SLIM buckets, which a state written before the SLIM land seeds from
  the forcing, and of the dust that follows them). A file is replaced in place
  when its member's year is rerun, so an earlier pin still reads the earlier
  state: the seven ECHAM states were last written at mirror
  revision `53803a0b` (the SLIM land and the surface, sea-ice and humidity
  changes of {doc}`jam_aerosol_retune`, "The structural refit"); the four
  1M and 2M states predate the MACv2 natural aerosol background that the
  pin `d1b5e09e` added to those members' presets, and are kept for
  3.1 by maintainer decision (2026-11-22; the pin `d2342a34`
  restores them over the #1208 warm states written in place at `6c46242b`): the regression bands are drawn
  from these same states, and rerunning them would move the pin and with it
  every band. Before that the
  three JAM ones at `8f31f1ef` (volcanic SO₂, #1190, and M7's
  biogenic-OC and residential/energy channels, #1188). Each
  has a `<state>.provenance.json` beside it (run, length, code, environment,
  ancestry), which is what `generate_stats` requires of an `init_state`, and
  each is the `init_state` its member's regression fixture below was drawn
  from.
- **Regression-fixture states**, `<member>_fixture_<digest>.msgpack`, one per
  supported-matrix member, written by
  `jcm.data.test.release_matrix.generate_stats` and consumed by the
  GPU-gated regression in `jcm/model_test.py`. Their *bands* stay in the
  repo (tens to a few hundred KB, so a change is reviewable as a diff);
  only the state is hosted. A member's band file and its state are a matched pair — the bands
  describe the window that follows that exact state — so they are regenerated
  together, one command per member:

  ```bash
  CUDA_VISIBLE_DEVICES=<idx> python -c "import os; os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'; from jcm.data.test.release_matrix.generate_stats import generate; generate('echam-1m-t63', out_dir='/scr/$USER/fixtures', init_state='/scr/$USER/states/echam-1m-t63_<tag>.msgpack')"
  ```

  `init_state` is the member's **warm state** — the end state of a full
  release-validation year on the release candidate's physics (the JAM members'
  second year or later; their first is the aerosol spin-up). The fixture is spun
  up 5 days from it, and the band file records the warm state's own provenance
  (`init_state_source`), which must sit beside the state as
  `<state>.provenance.json`; without `init_state` the spin-up starts from the
  preset's own init and the band file says so. Run it in a CI-parity environment (a fresh venv
  with `pip install -e ".[mam4]"` and the pinned CUDA jax — never a shared or
  long-lived one: bands drawn under a different jax-rrtmgp release fail a
  correct model across the whole column), and set the preallocation variable
  first: XLA reads it only when a backend first comes up, and a calling process
  that has already touched the device would otherwise hold 75 % of the card and
  starve the workers; `generate` refuses to run without it. See
  `tools/release_validation/README.md` for re-deriving bands on an
  already-published state.

  The resulting `<member>_fixture_<digest>.msgpack` is uploaded
  additively under the member's `init_states/` prefix, with the pin bumped to
  the upload's commit in the same PR as the bands. The digest in the name
  means a state is never republished under an older state's name. The band
  file records the exact path it was generated against.
- **Legacy states** from the #638 validation campaign
  (`echam_{1m,2m}_macsp_year2.msgpack`, `speedy_year1.msgpack`), kept only as
  provenance: they predate the checkpoint schema stamp, so they carry no field
  names, *and* they are structurally stale (an ECHAM T63L47 donor stores 118
  physics-carry arrays where the current model expects 146; 51 vs 56 for
  SPEEDY). `load_checkpoint` refuses a structural difference it cannot name
  rather than guessing; the warm states replace them.

`jcm.data.remote.fetch` resolves these at the pinned commit like any other
mirror file, so a warm cache needs no network and a cold cache on an
internet-less node fails with the prefetch instructions rather than a bare
error.

## Rebuilding the mirror

The builders live in `jcm/data/mirror/` (`jcm/data/mirror/SOURCES.md` is the
verified path inventory). They run on either of two sites, whose source roots
are declared once in `jcm/data/mirror/sites.py` (auto-detected, or
`JCM_MIRROR_SITE`):

- **NCAR Glade** holds every source except the ECHAM-HAMMOZ pool and the
  ECHAM-HAM emissions tree, so it can rebuild Tier A and every bundle except
  the dust inputs and the biogenic OC (see below).
- **DKRZ Levante** holds the CMIP7 input4MIPs tree and the ECHAM-HAMMOZ and
  ECHAM6 pools under `/pool/data`, but not the RDA ERA5 archive. It therefore
  does not rebuild Tier A: `--stage pull` fetches the published Tier A products
  (only the PI/PD climatology arrays of the emissions stores), so a new grid
  regrids from exactly the data the published grids were built from. The Lana DMS file and GMTED are downloaded once into
  `$JCM_MIRROR_ROOT/sources/`; the two WACCM CCMI REFC1 decade oxidant files
  are not on the public CESM inputdata server and are copied from Glade (the
  public `oxid_ozone_WACCM_CCMI_*_cycle` files are a different run, ccmi30
  1995–2004, and are not substitutes).

Neither site holds the ECHAM-HAM emissions tree, the source of the HAM biogenic
OC and nucleation tables (Tier A) and the MSG dust map. Both are built where it is (the UCSD devbox),
with `JCM_HAM_EMISSIONS_DIR` pointing at it and `JCM_MIRROR_ROOT` set, since
that machine falls back to Glade's site defaults:

```bash
JCM_HAM_EMISSIONS_DIR=/data/climate-analytics-lab-shared/ECHAM_emissions_v0006 \
JCM_MIRROR_ROOT=$HOME/hf_mirror \
python -m jcm.data.mirror.build_mirror --stage biogenic,dust-msg,ham-input,registry,upload
```

Elsewhere `--stage biogenic` fetches the published product, and `dust-msg` and
`ham-input` are not part of `--stage all`.

No site mounts the MACv2 climatology either. Its source is a public download,
MPI-M's `for_ICON` tree (`jcm.data.mirror.macv2.SOURCE_URL`), so the `macv2`
stage runs wherever a copy is, with `JCM_MACV2_DIR` pointing at it, and is not
part of `--stage all`:

```bash
JCM_MACV2_DIR=/path/to/MACv2_2018/for_ICON JCM_MIRROR_ROOT=/path/to/hf_mirror \
python -m jcm.data.mirror.build_mirror --stage macv2,registry,upload
```

`--grids` restricts every stage to a subset of the published grids, which is how
a grid is added without rebuilding or re-uploading the others. The t127/t255
bundles were built on Levante with

```bash
python -m jcm.data.mirror.build_mirror --grids t127,t255 \
    --stage pull,sso,ozone,aux,dust,bundles
python -m jcm.data.mirror.build_mirror --grids t106 --stage dust
python -m jcm.data.mirror.build_mirror --grids t106,t127,t255 --stage registry
```

and the port was checked by rebuilding the t63 SSO, ozone, oxidant, DMS,
terrain, forcing and emissions bundles the same way and comparing them with the
published Glade-built files (identical up to ~3e-8 relative, float round-off).
The t63/t106 emission bundles were then rebuilt with the exact conservative
remap — `--stage emissions` from the Levante input4MIPs tree (it replaces the
pulled climatology-only stores with full ones; their climatology arrays came
out identical to the published Tier A), then
`--grids t63,t106 --products emissions --stage bundles,amip`; `--products`
limits those stages to the named bundle products so unchanged files are not
republished. Any partial build — `--grids`, `--products`, or pulled Tier A —
stages no Tier A.

### What gets published

Only what this site's builds wrote. The upload tree is a long-lived working
copy that builds on another site never reach, so any file a build did not just
write may be older than the published one, and republishing it would revert
that. Each stage's writes into the upload tree are recorded in
`build/upload_ledger.json` (the files whose stat changed across the stage). A
stage that fails records nothing — the file it died writing may be truncated —
so rerun it over the same selection.

`--stage registry` takes the published `registry.json` at the mirror's current
tip and re-hashes only the ledger's files. It refuses any of them whose
published copy differs and was committed after the local file's content was
made — its mtime, since products under `build/` are staged into the upload
tree with their own; an undated copy, or one within five minutes, counts as
newer. Uploading would revert that copy: rebuild the file from the current
sources, or remove it from the ledger to keep the published copy. A site's own
earlier publish of the same bytes passes. A build whose Tier A was pulled is
also refused when the tip's Tier A differs from the pinned revision it pulled,
since its bundles were regridded from the replaced inputs. The mtime shows when
a file was made, not what it was made from: a bundle regridded today from
local inputs another site has since replaced passes. `--retire <globs>` on the
same run drops published files (a renamed product's old path); nothing else
ever leaves the mirror.

`--stage upload` commits exactly the files the registry hashed, at the state
it hashed them, starting from that tip commit. It uses batches within Hugging
Face's per-commit limits (25k LFS files, 1 GB of small files), each committed
on the previous one, then `registry.json` and the retirements last, so the
registry moves only once every file has landed. If the mirror moves in
between, the upload stops rather than overwriting it. Each landed batch is
recorded, so a rerun resumes after it, and the final commit sets the ledger
aside (`upload_ledger.<commit>.json`). Run one build invocation at a time per
mirror root: the ledger is per root, not per process.

The forcing bundles are rebuilt on Glade on a compute node (the builds and the
upload's hashing exceed the 10 GB login-node memory limit), with `amip` and
`era5-transient` as separate invocations because both read `--years` and their
published ranges differ:

```bash
M="python -m jcm.data.mirror.build_mirror"
$M --products forcing --stage bundles
$M --products forcing --stage amip --years 1950,2022
$M --stage era5-transient --years 1978,2025
$M --stage manifest,registry,upload
```

- `sso.py` — streams the GMTED2010 DEM in latitude strips, accumulating
  Lott–Miller gradient-tensor statistics onto Gaussian bins or, for
  ne30pg3, the Voronoi cells of the column centers (unit-sphere KDTree).
- `era5_land.py` — 12-month means over 2005–2014 of the RDA ERA5 monthly
  products.
- `ozone.py` + `jcm.data.bc.interpolate_ozone` — FZJ CMIP7 `vmro3`
  regridded horizontally then log-p interpolated to the ECHAM hybrid
  levels.
- `emissions.py` — CEDS sector sums and BB4CMIP7 fluxes streamed to zarr.
- `bundles.py` — per-grid assembly: bilinear for smooth fields,
  exact-overlap first-order conservative remapping for emission fluxes
  (`jcm.data.regridding.conservative_to_gaussian`; area means conserved to
  round-off on every grid), nearest-ocean fill for AMIP SST under land.
  Nearest-centre binning, used before, left whole latitude rows of T255
  empty (its 0.47° cells are finer than the 0.5° CEDS source) and carried
  1-3 % global-mean errors on t63/t106; those emission bundles were rebuilt
  with the exact scheme.
- `dust.py` — the MSG map (the `dust-msg` stage) from its one T63 file in the
  ECHAM-HAM emissions tree, and the five Tegen inputs (`dust`) from the
  ECHAM-HAMMOZ pool: native at
  T63, T127 and T255 (the T255 files are the older `v01_001` lineage, verified
  to be the same products where both lineages exist), exact-overlap
  conservative from the finest native file elsewhere (T106 from T255;
  T255 roughness is refined from T127, the one product HAMMOZ never shipped at
  T255, and says so in its attributes), and the region mask regenerated on every
  grid from the `setclonlatbox` recipe in the HAMMOZ file history, which
  reproduces the native T63/T127 masks cell for cell.
- `macv2.py` — the natural aerosol background from MPI-M's 1° MACv2 files.
  Those files label only latitude and longitude, so the builder writes the
  rest as coordinates: it reads the band order from each file's `ncecat`
  history and refuses a file whose order is not the one it labels, numbers the
  months, and carries the altitude layers' bounds. Every grid is remapped with
  the exact-overlap conservative scheme, so each band's global-mean optical
  depth is the source's to round-off (the build checks it). Single-scattering
  albedo, asymmetry and the layer fractions are intensive, and are remapped
  weighted by the optical depth they partition — the weights ICON uses to
  combine the two modes (`mo_bc_aeropt_kinne.f90::set_bc_aeropt_kinne`: sums of
  τ, τω and τωg). T127 and T255 are finer than the source and say so in their
  attributes.
- `registry.py` — hashes the files a build wrote onto the published registry.
- `build_mirror.py --stage upload` — commits the ledger to the HF dataset
  with retries (the xet backend has aborted large pushes with transient
  timeouts). Deliberately excluded from `--stage all` — publishing is
  explicit. It prints the commit it created; runs keep reading the pinned one
  until `MIRROR_REVISION` is bumped. Needs
  `hf auth login` with write access; run `python -m` from the repo
  checkout's own directory.

## Known caveats

- **T127/T255 terrain is GMTED-derived like every other grid.** ECHAM's own
  `T127GR15_jan_surf.nc` / `T255_jan_surf.nc` (in `/pool/data/ECHAM6`) carry
  a full SSO set too; they are used only as a cross-check of the GMTED
  statistics, so that every published grid derives its orography the same way.
- **PI SST/sea-ice is the 1870–1879 AMIP mean** — the earliest observed
  decade; no observational 1850 state exists.
- **Bundled oxidants come from the WACCM CCMI REFC1 decade
  climatologies** (`oxid_ozone_WACCM_CCMI_REFC1_*.f19_f19` under
  `atm/cam/ozone/`): all species incl. H2O2 on L66 with the full WACCM
  lid, decades 1850–2009 — so L95 mesospheric levels carry real values.
  PI uses the 1850s decade; PD uses 2000–2009 (the newest available).
  The CAM L26 transient remains available via
  `prep_jam_aux_inputs.py --oxid-source cam` when a specific year
  matters more than the lid.
- `soilw_am` is the SPEEDY soil-availability **fraction** in [0, 1],
  computed from ERA5 volumetric layers with the `jcm.data.bc.compile`
  formula (vegetation-gated deep layer, wilting/capacity thresholds);
  `snowc` is likewise the snow-cover fraction `min(1, sd/sd2sc)`. Both
  follow the packaged files' conventions exactly (see the `bundles.py`
  docstring).
- `soilw_rel` is a **second, independent** soil-moisture channel in the
  same forcing bundle, not a refinement of `soilw_am`: ECHAM's relative
  soil wetness `ws/wsmx = min(1, swvl1/θ_cap(slt))` — the ERA5 0–7 cm
  volumetric content over the HTESSEL field capacity of that cell's own
  soil type (Balsamo et al. 2009). That is the layer and the
  normalisation the Tegen dust saturation cut-off is defined against, so
  `DustEmissions` reads it and SPEEDY's land evaporation keeps
  `soilw_am`. It needs one extra ERA5 invariant, the soil-type code
  `slt` (`128_043_slt`), so a build tree whose Tier A `era5` product
  predates the channel must re-run `--stage era5` before `--stage
  bundles`. Forcing files without the channel still load — the dust term
  warns and falls back.
- **Land-surface convention.** Land-surface channels are conditional on
  part of the cell, and every regrid weights each by that part
  (`jcm.data.regridding.regrid_land_surface`: `interp(field·mask) /
  interp(mask)`, the plain value where the mask regrids to zero):

  | field | meaning | mask (weight) | writers | consumers |
  |---|---|---|---|---|
  | `lsm` | land share of the cell | — | builders (ERA5 `lsm`), converter (`SLF`), packaged T63 (terrain) | regrid weight; terrain `fmask` |
  | `glac` | glacier share of the land | land | builders (permanent-snow mask), converter (`GLAC`) | ECHAM albedo tile average; snow total and wetness (ECHAM and SPEEDY) |
  | `stl` | land-tile temperature (glacier included) | land | builders, converter | surface tiles, albedo ramps |
  | `soilw_am`, `soilw_rel` | soil wetness of the non-glacier land | non-glacier land | builders, converter | whole-land wetness `jcm.forcing.land_wetness`: ECHAM `g + (1 − g)·(s + (1 − s)·w)`, SPEEDY `g + (1 − g)·w` (its soil availability has no snow term); dust |
  | `forest` | forest share of the non-glacier land | non-glacier land | builders (ERA5 `cvh`), converter (`FOREST`) | land albedo, effective `(1 − glac)·forest` |
  | `snowc` | snow-covered share of the non-glacier land | non-glacier land | builders, converter | ECHAM albedo; total `glac + (1 − glac)·snowc` (`land_snow_cover`) for wetness, sublimation, dust, and as SPEEDY's whole-land snow cover |
  | `alb` | snow-free background albedo of the non-glacier land | non-glacier land | builders (min monthly ERA5 `fal`), converter (`ALB`) | ECHAM land albedo, non-glacier tile only; SPEEDY `alb0 + S·(albsn − alb0)` with the whole-land snow cover S, which is the same tile average (glacier at `albsn`) |

  The same helper runs in the builders (on ERA5's land points,
  `lsm > 0.5`), in the runtime spectral upsampler and in the pySES column
  sampler for any file that carries `lsm`; a file without `lsm` (the SPEEDY
  T30 climatology, bundles published before this) keeps the plain bilinear
  regrid. `forest` is the ERA5 invariant high-vegetation cover `cvh`,
  `glac` the same permanent-snow mask
  (ERA5 snow depth never below 0.1 m w.e. in the climatology) that zeroes
  `snowc`, so a cell's snow is either seasonal (`snowc`) or glacier
  (`glac`). These channels come from fields the Tier A `era5` product already
  carries, so re-running `--stage bundles` (and the transient stages)
  adds them without a new ERA5 download. Bundles built before the
  channels existed load with both `None`: no forest masking, and ice
  sheets take their ERA5 background albedo instead of the glacier ramp.
- The packaged T63 `orosig` was ≈0 everywhere; the GMTED-derived bundles
  supply a real mean-slope field, so SSO gravity-wave drag will behave
  differently (more drag) than with the packaged terrain. The gradient
  tensor is computed on 10′ block-mean topography (Lott & Miller's
  source resolution) — calibrated against the ECHAM T127 reference,
  where 30″ gradients give ~5× the reference σ and 10′ gives 1.16×
  with the best structural agreement (r = 0.84).

## Optional control-run land-temperature archive

An experiment may supply an optional companion archive through
`forcing.land_skin_temperature_file` (also accepted by
`ForcingData.from_bundles`). This is a control-run-specific input, not a
required member of the shared mirror bundles; existing bundles remain valid.
It uses `land_skin_temperature(time, lat, lon)` in kelvin on the model grid,
decoded Gregorian timestamps, linear date interpolation and strict coverage.
Local paths and `hf://` paths use the normal input resolver. The conversion
tool and fixed-SST/fixed-land-temperature experiment recipe are documented on
the {doc}`../science/surface` page. A repeating monthly/hourly climatology is
not inferred from a dated archive.
