# Supported configurations

A *configuration* is a named, one-command composition of the process choices
described in the rest of this document, selected on the CLI as

```bash
python -m jcm.main +configuration=<name>
```

The ``+`` prefix is required — ``configuration`` is not a member of the base
``defaults:`` list, so a bare ``configuration=<name>`` errors. Each configuration
lives as one yaml in ``jcm/config/configuration/`` and is the authoritative record
of what that run composes. This page is the HAM2-style "which option fills each
slot" index; follow the links into the process sections for the science of each
choice.

Every ECHAM spectral configuration shares the same validated stability recipe:
dry Jablonowski–Williamson init (``init=jw``, ``init.rh=0.0``), ECHAM's upper
sponge (``run=longrun`` → the zonal anomalies at the top level damped on 3 h — see
{doc}`dynamical_core` and {doc}`gravity_waves`), semi-Lagrangian off-centring 0.2,
and ``run.time_step=12`` min. An isothermal cold start NaNs within days at L47,
so these are not interchangeable with a bare ``grid=`` override.

## Which scheme fills each slot

Each column links to the process section that documents the scheme.

| package | [radiation](radiation.md) | [convection](convection.md) | [cloud fraction](clouds_microphysics.md) | [microphysics](clouds_microphysics.md) | [aerosol](aerosol.md) | [vert. diffusion](vertical_diffusion.md) | [surface](surface.md) | [gravity waves](gravity_waves.md) | [chemistry](chemistry.md) |
|---|---|---|---|---|---|---|---|---|---|
| **speedy** | SPEEDY SW/LW | SPEEDY | SPEEDY diagnostic | large-scale condensation | — | SPEEDY | SPEEDY bulk | — | — |
| **held_suarez** | Newtonian relaxation | — | — | — | — | — | Rayleigh friction | — | — |
| **echam** (1M) | RRTMGP | Tiedtke-Nordeng | Sundqvist | ECHAM 1-moment | MACv2-SP + MACv2 natural background | TTE-TKE | ECHAM multi-tile | Hines + Lott-Miller SSO | SimpleChemistry |
| **echam-rrtmgp-2m** | RRTMGP | Tiedtke-Nordeng | Sundqvist | Lohmann 2-moment | MACv2-SP + MACv2 natural background | TTE-TKE | ECHAM multi-tile | Hines + SSO | SimpleChemistry |
| **echam-emulated-2m** | NN emulator | Tiedtke-Nordeng | Sundqvist | Lohmann 2-moment | MACv2-SP | TTE-TKE | ECHAM multi-tile | Hines + SSO | SimpleChemistry |
| **echam-jam** | RRTMGP | Tiedtke-Nordeng | Sundqvist | Lohmann 2-moment | JAM modal (MAM4) | TTE-TKE + JAM tracer transport | ECHAM multi-tile | Hines + SSO | SimpleChemistry + JAM sulfur |
| **echam-jam-aerocom** | RRTMGP + aerosol-free fluxes | Tiedtke-Nordeng | Sundqvist | Lohmann 2-moment | JAM (+ AeroCom diagnostics incl. per-λ Mie optics) | TTE-TKE + JAM | ECHAM multi-tile | Hines + SSO | SimpleChemistry + JAM sulfur |
| **echam-jam-aerocom-optics** *(alias of the row above)* | RRTMGP + aerosol-free fluxes | Tiedtke-Nordeng | Sundqvist | Lohmann 2-moment | JAM (+ AeroCom diagnostics) | TTE-TKE + JAM | ECHAM multi-tile | Hines + SSO | SimpleChemistry + JAM sulfur |
| **echam-jam-m7** | RRTMGP (HAM Mie-table optics) | Tiedtke-Nordeng | Sundqvist | Lohmann 2-moment | JAM on the M7 (ECHAM-HAM) population, HAM activation | TTE-TKE + JAM | ECHAM multi-tile | Hines + SSO | SimpleChemistry + JAM sulfur |

The ``echam-jam*``/``echam-jam-m7`` packages are **factory-built** (``builder: echam_physics`` →
``echam_physics()`` + ``jam_aerosol_physics()``): the JAM aerosol chain is split
around the cloud term, which a flat term list cannot express. The JAM path owns
the aerosol slot itself and does not additionally run MACv2-SP; JAM online optics
provide the direct effect. Two further physics packages
(``echam-rrtmgp-2m-cosp``, ``echam-jam-aci``) add COSP satellite simulators and
are used directly via ``physics=`` rather than through a configuration.

## Tier 1a — release-validated

These eight configurations are in the release-validation matrix
(``tools/release_validation/matrix.yaml``): each is run for one full A100 year
with 5-day means and checked by ``health.py``.

| configuration | package | grid | dycore | Δt | forcing / ozone |
|---|---|---|---|---|---|
| ``speedy-t31`` | speedy | T31 L8, SPEEDY's sigma table | dinosaur | 30 min | packaged T63 SST (interpolated); ozone auto |
| ``t63-echam-1m`` | echam (1M) | T63 L47 hybrid | dinosaur | 12 min | T63 present-day; ozone auto |
| ``t106-echam-1m`` | echam (1M) | T106 L47 hybrid | dinosaur | 12 min | T106 present-day; ozone auto |
| ``t63-echam-2m`` | echam-rrtmgp-2m | T63 L47 hybrid | dinosaur | 12 min | T63 present-day; ozone auto |
| ``t106-echam-2m`` | echam-rrtmgp-2m | T106 L47 hybrid | dinosaur | 12 min | T106 present-day; ozone auto |
| ``ma-t63-l47`` | echam-jam | T63 L47 hybrid | dinosaur | 12 min | T63 present-day + level-matched ozone |
| ``ma-t63-l95`` | echam-jam | T63 L95 hybrid | dinosaur | 12 min | T63 present-day + level-matched ozone |
| ``t63-echam-jam`` | echam-jam-m7 | T63 L47 hybrid | dinosaur | 12 min, 1-day chunks | T63 present-day; ozone auto; HAM inputs from the mirror |

The ``speedy-t31`` row is the deliberate outlier: SPEEDY takes the default
``run`` group and ``init=isothermal``, because the dry-JW
init is an ECHAM spin-up device that NaNs SPEEDY within a chunk, and the ECHAM
upper sponge is not part of SPEEDY. Its ``run.time_step=30`` is the step the
Python ``Model`` takes for this physics on this grid (the physics' own stable
step, capped at 30 minutes), so the CLI and the Python API integrate, and are
calibrated at, the same step. Its grid is the Fortran model's hand-set
8-layer sigma table (``grid.vertical: speedy``), the levels the physics is
tuned on; on the CLI's equidistant ``sigma`` family SPEEDY fails the TOA gate
({doc}`../design/speedy_variable_levels`). It runs SPEEDY's slab land, as
``physics=speedy`` and the Python ``speedy_physics()`` do, and
carries SPEEDY parameters calibrated at T31 for coupled use: the clear-sky
longwave fitted to RRTMGP on the model's own columns
({doc}`../design/speedy_longwave_fit`), and the cloud, shortwave (with the
clear-sky backscatter ``refclr``), convection, condensation and surface-flux
parameters fitted around it against CERES, GPCP, ERA5, ESA-CCI and MERRA-2
({doc}`../design/speedy_retune`). ``physics=speedy`` and ``speedy_physics()``
keep SPEEDY's own parameter values.

``speedy-t42-l16`` is ``speedy-t31`` on a finer grid, and is not a member of the
release-validation matrix: T42 (``grid/speedy_t42_l16.yaml``), sixteen sigma layers with
28-47 hPa layers between about 60 and 250 hPa, and a stratosphere whose base is at
sigma 0.085 in the tropics and 0.2 at the poles (``physics.stratosphere``, a cos² blend
of ln sigma between 20 and 50 degrees; the tropopause is near sigma 0.1 in the tropics
and 0.3 at the poles, so one threshold cannot place the interface at both). Each choice
was measured against the T31L8 configuration with its parameters unchanged: the finer
horizontal grid lowers the pr, rlut, prw and ta_zm errors, the added layers lower the
ta_zm error at 100 and 250 hPa, and the latitude-dependent top removes most of the 100 hPa
error that a single threshold leaves at sixteen layers. The speedy-t31 parameters were
fitted at T31L8 and are inherited as the starting point of a refit, not as a calibration
of this grid. The diffusion filter keeps the T31 timescales; ECHAM's truncation-scaled
timescales (``dampth`` in setdyn.f90) gave larger errors at T42.

``t63-echam-jam`` (matrix member ``echam-jam-m7-t63-l47``), the default JAM
configuration, is the ECHAM-HAM M7 aerosol population (``M7_SPEC``) and
microphysics core on the same JAM harness as ``echam-jam``, mirroring
``t63-echam-jam-mam4``'s grid/init/terrain/forcing/run recipe except for
1-day chunks (5-day chunks exhaust a 40 GB A100), with the reference's Kazil–Lovejoy ion-mediated nucleation
(``nsnucl = 2``) and HAM's ``ndust = 5`` dust. Its regression fixture starts
from its hosted warm state. Its HAM inputs (the nucleation tables and the
MSG-SEVIRI dust-source map) come from the data mirror. See {doc}`aerosol`
("HAM M7 modal aerosol") and {doc}`../design/jam_m7_configuration` for exactly
what is and is not yet faithful.

## Tier 1b — configuration-group, benchmark-validated

These twelve compose and run, and each has a throughput/stability benchmark, but
they are not (yet) in the release matrix. They are runnable anywhere the data
mirror is reachable, except where noted.

- ``t63-echam-rrtmgp`` and ``t63-echam-rrtmgp-2m`` — the same physics as
  ``t63-echam-1m`` / ``t63-echam-2m`` respectively, differing only in data
  plumbing; present as historical benchmark ids for the same compositions.
- ``t63-echam-emulated-2m`` — the NN radiation emulator in the 2M composition
  (ships trained weights via ``weights_file: auto``).
- ``t63-echam-jam-mam4`` and ``t63-echam-jam-aerocom`` — the JAM aerosol package
  on the MAM4 population at T63 L47 (the same recipe as ``t63-echam-jam``
  above, on MAM4), the latter adding the AeroCom phase-4 diagnostics (including the
  per-species/per-mode spectral optics, which ``echam-jam-aerocom`` enables by
  default). ``t63-echam-jam-aerocom-optics`` is an **alias** for the same
  physics options, kept as a named entry point the benchmark presets reference.
- ``ma-t106-l47``, ``ma-t106-l95`` — the JAM middle-atmosphere sweep at T106.
- ``ma-t119-l47``, ``ma-t119-l95`` — T119; **no mirror bundle** exists, so terrain
  and level-matched ozone are machine-local, and these ship
  **prescribed-emission-free** — the four file-backed inputs are nulled, so only
  online Gong sea salt is active.
- ``ma-ne30-l47``, ``ma-ne30-l95`` — the JAM physics on the pySES CAM-SE ne30
  cubed sphere (``dycore=pyses_ne30l{47,95}``, ``run=pyses_year``,
  ``init=isothermal`` — pySES rejects JW). These configurations set the scalar
  ``physics.cu_lmfmid: false`` so the Tiedtke mid-level trigger does not demand an
  ``omega`` the pySES backend does not provide, and are runnable as shipped —
  but **prescribed-emission-free** apart from volcanic SO₂: ``forcing.*_file:
  auto`` resolves to nothing on the pySES path except the grid-free volcanic
  product, so only that and the file-independent online natural emissions
  (wind-driven Gong sea salt) are active; anthropogenic and DMS sulfur, dust and
  carbonaceous species stay at zero unless explicit on-grid
  ``forcing.emissions_file`` /
  ``dms_file`` / the five ``dust_*`` keys / ``oxidants_file`` overrides are
  supplied. See
  {doc}`../design/pyses_cam_se_dycore`.

**The land.** Every ECHAM preset takes ``physics.land_model``: ``slim`` (the
default, SLIM's buckets and soil column of {doc}`surface`, with
``forcing.slim_file: auto`` resolving to the mirror's dataset for the grid,
published for T63, T106, T127 and T255;
``physics.slim_land.<field>`` overrides its constants) or ``prescribed`` (the
prescribed-moisture JSBACH tile). The T106, T119 and ne30 configurations select
``prescribed`` (the T106 ones are calibrated and spun up on that land; the
T119 and ne30 grids have no SLIM dataset); ``echam-forced-flux``
cannot run SLIM.

## Tier 2 — composable but unvalidated

These compose and run but have no validation coverage; several have a known
scientific gap, so treat results with care:

- **The ECHAM term stack with idealized grey radiation** — not an ECHAM
  configuration: the grey two-stream is an idealized scheme with no ECHAM
  reference (see {doc}`radiation`), so ``echam_physics()`` does not offer it
  and the factory-built presets reject ``physics.radiation_scheme=grey``. It is
  composed only explicitly, as a term —
  ``echam_physics(radiation_scheme=GreyTwoStreamRadiation())`` — for idealized
  studies and cheap tests, and nothing validates it. With JAM the aerosol direct
  effect is still carried, through the broadband 550 nm-band profile
  ``JamOpticsTerm`` writes, at band-centre accuracy.
- **The ECHAM T127 and T255 grids** (``grid=echam_t{127,255}_l{47,95}_hybrid``;
  384×192 and 768×384, node-for-node ECHAM's ``T127GR15`` / ``T255`` grids,
  built with ``Grid.construct`` as T63 is) — *supported, not validated*. The
  data mirror carries every climatological and static input for them (terrain,
  present-day and pre-industrial SST/ice and land, emissions, DMS, the five dust
  inputs — native HAMMOZ files — ozone and oxidants at L47/L95), so the ``auto``
  and ``hf://bundles/t{127,255}/...`` inputs resolve exactly as at T63; the
  yearly AMIP/ERA5 transient series are not published for them (#888). Nothing
  is tuned for these grids: the physics runs with its T63-calibrated parameters
  (including the dust ``nduscale_reg``, see {doc}`aerosol`), horizontal
  diffusion takes ECHAM's tabulated T127/T255 e-folding times, and the time step
  must be chosen by the user — the validated 12 min is not expected to hold; the
  grid files suggest the advective-CFL scaling of the T106 step (≈10 min at
  T127, ≈5 min at T255) as a starting point. No named configuration composes
  them and they are not in the release matrix.
- **Untabulated hybrid level counts with ``diffusion=auto``** — the ECHAM
  ``lmidatm`` index tables exist only for L47/L95. A grid that names its own
  half-level table (``grid.level_table``) gets the ECHAM orders mapped onto it
  by pressure; a hybrid grid of any other level count *without* a table falls
  back to the uniform SPEEDY del² profile with a warning, which is not the ECHAM
  stability stack such a grid may need (see {doc}`dynamical_core`). A user table
  is not validated as a configuration: nothing is tuned for it, and the
  level-resolved ozone and oxidant inputs must be supplied on its levels.
- **The SLIM land** (``physics.land_model=slim``, the T63 default) — 30-day
  A/Bs and a 120-day spin-up on ``t63-echam-jam`` (M7); nothing is calibrated
  with it yet (see {doc}`surface`).
- **2M microphysics with no aerosol coupling** — runs on the SPA activation
  fallback; clouds are known thin and the magnitude is unvalidated.
- The COSP-instrumented packages (``echam-rrtmgp-2m-cosp``, ``echam-jam-aci``),
  the idealized ``held_suarez``, the ``echam-strong-conv`` example, and the
  ``amip`` / ``era5`` / ``init=era5`` bundles that no configuration selects.
- **``t63-jam-aod-5day``** (``echam-jam-aerocom-optics``, T63 L47) — a 5-day
  AOD-sensitivity diagnostic run that starts from a spun-up JAM donor
  (``init=from_state``; supply ``init.file`` and ``run.start_time``), not a
  climate configuration.
## Tier 3 — guarded or invalid

The model refuses these at build time rather than run something meaningless. Each
guard is a ``ValueError`` / ``RuntimeError`` in the file named:

- **JAM requires 2M microphysics** — ``jcm/physics/echam/echam_terms.py``
  (``echam_physics``): the JAM scavenging/resuspension terms read the 2M scheme's
  process-time ledger, which 1M does not publish.
- **AeroCom optics without JAM**, and **aerosol-free interval without RRTMGP** —
  same factory: the per-species optics and the aerosol-free fluxes both
  need the JAM population / RRTMGP optics to exist.
- **Unknown enum values** for ``radiation_scheme`` / ``cloud_scheme`` /
  ``aerosol_module`` / ``gw_scheme`` — same factory.
- **pySES + a dinosaur-specific init** (``jw`` / ``era5`` /
  ``balanced_isothermal``) or **pySES + nudging** — ``jcm/runners.py``: pySES
  initializes from its resting USSA-1976 state (``init=isothermal``) or a saved
  state, and nudging is dinosaur-only.
- **A SL-less dinosaur install** — ``jcm/dycore/dinosaur/dycore.py``
  (``_require_semi_lagrangian``): semi-Lagrangian is the default transport
  for every tracer-carrying configuration, so the backend requires the
  semi-Lagrangian dinosaur.
- **Physics that needs a dycore field the backend cannot provide** —
  ``jcm/model.py``: e.g. Tiedtke's ``cu_lmfmid`` mid-level trigger needs ``omega``,
  which pySES does not publish (hence ``cu_lmfmid: false`` in the ne30
  configurations).

There are also runnable-but-warned traps (JAM on an aquaplanet, MACv2-SP with the
default all-ones weights, transient forcing with present-day emissions,
untabulated ``diffusion=auto`` levels); these warn at startup rather than raise.
