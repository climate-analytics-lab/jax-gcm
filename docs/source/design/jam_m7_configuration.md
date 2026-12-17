# ECHAM-JAM M7 configuration

The `echam-jam-m7` preset runs jcm's ECHAM physics with an
aerosol population and microphysics that follow ECHAM6.3-HAM2.3 M7 rather than
CAM's MAM4. It is built on the same JAM harness as `echam-jam`: the harness is
core-agnostic (#461), so the configuration is a second population
(`M7_SPEC`), a second core (an adapter over the `m7-jax` package, installed as
the `jcm[m7]` extra), and a set of HAM-faithful process variants selected by
the preset. Nothing in the MAM4 configuration changes: every HAM variant is
either a new term or a switch whose default reproduces the current result bit
for bit.

The preset is named for what it is in jcm (ECHAM physics, the JAM harness, the
M7 population) rather than for HAM: HAM2.3 is the reference its baseline is
held to, and the configuration is expected to depart from it once that
baseline works.

This page records the design and the reasons for it. Status and validation
results live on jax-gcm#1017.

## Reference configuration

The reference is the ECHAM6.3-HAM2.3 r7492 example run
`setup_templates/run_examples/run_transient_echam6-hamm7`, with every switch
the template does not set taken from its namelist default in the source.

| switch | value | source |
|---|---|---|
| `nham_subm` | 2 (M7) | `mo_ham.f90` default |
| `nwater` | 1 (κ-Köhler lookup, `lut_kappa.nc`) | `mo_ham_m7ctl.f90:84` |
| `nsnucl` | 2 (Kazil–Lovejoy ion-mediated + neutral H2SO4/H2O) | `mo_ham_m7ctl.f90:89` |
| `nonucl` | 1 (organic activation nucleation, forest-scaled, in the PBL) | `mo_ham_m7ctl.f90:95` |
| `lscond`, `lscoag`, `lgcr` | on | `mo_ham.f90:208-212` |
| `nsolact` | from the calendar date | `mo_ham.f90:214` |
| `nsoa` | 0 (no SOA scheme; biogenic OC emitted as primary) | `mo_ham.f90:255` |
| `nseasalt` | 7 (Long et al. 2011 with the Sofiev 2011 SST correction) | template |
| `nwetdep` | 3 (size-dependent in-cloud nucleation + impaction, Croft below-cloud) | template |
| `ndrydep` | 2 (Ganzeveld/Slinn, interactive) | `mo_ham.f90:177` |
| `ndust` | 5 | `mo_ham.f90:189` |
| `npist` | 3 (Nightingale DMS piston velocity) | `mo_ham.f90:164` |
| `naerorad`, `nraddiag` | 1, 1 | template |
| `lcdnc_progn`, `nauto` | true, 2 | template |
| `ncd_activ` | 2 (ARG) | `setphys.f90:78` |
| `nactivpdf` | **1** (West et al. 2013 20-bin updraft PDF) — maintainer decision | template leaves the code default 0 (`setphys.f90:79`) |
| `nic_cirrus` | 2 (Kärcher–Lohmann) | `setphys.f90:80` |

The preset runs ARG over the West et al. (2013) 20-bin updraft PDF
(`nactivpdf = 1`). This deviates from the reference-run template, which leaves
`nactivpdf` at its code default 0 (a single characteristic updraft
`w_large + w_turb`); the maintainer chose the PDF on 2026-10-05.
`jam_nactivpdf: 0` selects the template's single updraft.

These further settings are deliberate, each recorded where it is set:

- **The r7492 lookup defects are corrected.** The preset's in-cloud
  impaction is the shared `incloud_impaction` lookup with its default `ham`
  variant, which corrects `cdroprad(6)` (0.0 where the 5 µm spacing implies
  30 µm; maintainer decision 2026-10-06), the swapped interpolation corners,
  the plate index above 50 µm and the aerosol-radius bracket. Its Croft
  below-cloud lookup is `below_cloud_lookup`'s `ham`, the bilinear interpolant
  of the tables (r7492 swaps the corners, removes nothing below 0.0032 mm/h
  and mis-brackets the aerosol radius). `jam_incloud_impaction=ham_r7492` and
  `jam_below_cloud_lookup=ham_r7492` reproduce r7492 for like-for-like
  comparisons.
- **Sea salt and dust are calibrated to jcm's winds and land.** The preset
  scales HAM's Long sea-salt source by 1.85 and HAM's regional dust threshold
  vector by 1.16, the v3.1 structural refit's values ({doc}`jam_aerosol_retune`,
  "The structural refit"; the release fit's 2.0 and 0.983 preceded the SLIM
  land, and the burden sweep that set the earlier 4.0 and 0.8 is *Dust and
  sea-salt calibration* below). The port's source functions match compiled
  HAM, but under jcm's weak surface winds (#1058) the unscaled sea-salt source
  leaves the burden several times below HAM's and AeroCom's, while SLIM's
  roughness and bucket-based dust gates raise the Saharan emission above
  AeroCom's at HAM's thresholds; the two scales absorb those errors. They are
  this population's, not the MAM4 configuration's (`SEASALT_SCALE_DEFAULT` on
  Gong, `NDUSCALE_JCM_T63_SCALE`), whose source function and lifetimes differ.
  The same fit set the preset's `w_sigma_min`, wet-removal scale, DMS flux
  scale, SLIM levers and its own cloud-cover set.
- **The warm-rain pair is fitted, not HAM's.** HAM tunes its warm
  autoconversion to its droplet floor (`mo_activ.f90::activ_initialize`:
  `ccraut` 10.6 at `cdnc_min_fixed` = 40 cm⁻³, 2.8 at 10). The preset takes the
  JAM hosts' floor, 10 cm⁻³, and its own `ccraut`, 19.8, fitted with net TOA
  as a target on four seasonal windows ({doc}`jam_aerosol_retune`, "The
  structural refit").
- **Convection takes HAM's pair for this activation.** `cprcon` 9e-4 and
  `entrpen` 2e-4 are what `mo_echam_conv_constants.f90` l.140-171 sets for
  T63 L47 with prognostic droplet number and Abdul-Razzak & Ghan activation;
  `ccsaut` stays the generic 95 rather than HAM's paired 900 by maintainer
  decision ({doc}`../science/convection`).

The template's run settings that belong to an ECHAM experiment rather than to
the aerosol model (L31, nudging, AMIP SST) are not part of the reference: the
preset runs jcm's T63L47 free-running configuration.

## The M7 population (`M7_SPEC`)

Seven log-normal modes (`mo_ham_m7ctl.f90:150-172`, `mo_ham.f90:320-321`,
`mo_ham_init.f90`). Tracer keys use HAM's two-letter class names in lower case:
`m_so4_ks`, `n_ki`, and so on.

| short | HAM class | σ_g | soluble | species | sediments (`lsed`) | activates (`lactivation`) | `csr_conv` | `caccso4` |
|---|---|---|---|---|---|---|---|---|
| `ns` | NS nucleation | 1.59 | yes | so4 | no | no | 0.20 | 1.0 |
| `ks` | KS Aitken | 1.59 | yes | so4 bc oc | no | yes | 0.60 | 1.0 |
| `as` | AS accumulation | 1.59 | yes | so4 bc oc ss du | yes | yes | 0.99 | 1.0 |
| `cs` | CS coarse | 2.0 | yes | so4 bc oc ss du | yes | yes | 0.99 | 1.0 |
| `ki` | KI Aitken | 1.59 | no | bc oc | no | no | 0.20 | 0.3 |
| `ai` | AI accumulation | 1.59 | no | du | yes | no | 0.40 | 0.3 |
| `ci` | CI coarse | 2.0 | no | du | yes | no | 0.40 | 0.3 |

Stratiform in-cloud fractions `csr_strat_wat/mix/ice` and the below-cloud
coefficients `cbcr`/`cbcs` (`mo_ham_m7ctl.f90:515-526`) are carried on the
spec for the `nwetdep = 1/2` variants.

**Size bounds.** M7's mode boundaries are dry *radii* `crdiv` = 0.0005, 0.005,
0.05, 0.5 µm (`mo_ham_m7ctl.f90:164`); the spec stores diameters, so
`dgnum_lo/dgnum_hi` are 1 nm–10 nm (NS), 10–100 nm (KS, KI), 0.1–1 µm (AS, AI)
and 1–10 µm (CS, CI). M7 has no coarse upper bound; 10 µm is the edge of HAM's
sea-salt and dust size integrations. `dgnum` is the geometric midpoint of the
bounds. These fields are harness geometry (emission windows, the placeholder
core, initial `_jam_state`), never M7 state: the core computes every mode's
radius from its own mass and number each step, and every M7 emission passes its
own HAM size (below), so `dgnum` is a fallback that the M7 preset never reaches.

**Species.** `M7_SPEC` carries its own `AerosolSpecies` with HAM's properties
(`mo_ham_species.f90:154-430`), so the global MAM4 `SPECIES` table is untouched:

| token | MW [g/mol] | ρ [kg/m³] | κ | electrolyte (`nion`) |
|---|---|---|---|---|
| `so4` | 96.0631 | 1841 | 0.60 | 2 |
| `bc` | 12.01 | 2000 | 0.0 | 0 |
| `oc` | 180.0 | 2000 | 0.06 | 0 |
| `ss` | 58.443 | 2165 | 1.0 | 2 |
| `du` | 250.0 | 2650 | 0.0 | 0 |

`oc` is a new token rather than a reuse of MAM4's `poa`: HAM's OC tracer holds
organic matter from primary sources and from biogenic emission alike
(`nsoa = 0`), and the M7 reference data and diagnostics name it `oc`. Every
harness lookup that needs a molar mass (aqueous sulfate, primary sulfate from
SO₂) reads it from the population, so the M7 sulfate is SO₄ at 96.06 g/mol while
the MAM4 value (115 g/mol, ammonium bisulfate) is unchanged. The release
statistics' sulfur-family budget does the same, reading the population from the
run's own `so4` tracers ({doc}`jam_regression`).

**Cloud-borne phase.** `cloud_borne = False`: HAM scavenges interstitial aerosol
by its activated fraction; there is no `mc_*`/`nc_*` phase.

## Core: `m7-jax` and the jcm adapter

The microphysics lives upstream in `reflective-org/M7-JAX` (Apache-2.0, with
the HAMMOZ Consortium's BSD-3 M7 Fortran it ports and is validated against
kept under its own notice) and is the `jcm[m7]` extra, installed from PyPI and
pinned exactly (`m7-jax==0.2.0`), as `jcm[mam4]` pins `mam4-jax`: the adapter
imports the core's process modules and its structure-of-arrays entry points,
which upstream does not version as public API. Version 0.2 widens the package
from pure sulfate to the full HAM M7 state.

The adapter calls `m7_jax.model.step_all_soa`, the cell-minor form of the
`m7` call: the 18 mass, 7 number and gas fields go in and come back as
separate `(nlev, *horiz)` arrays, so no trailing component axis is packed,
sliced or (on TPU) padded to the minor tile. The κ and Kazil–Lovejoy tables
are transposed and flattened once, at construction, into the core's working
dtype for 1-D gathers. Optional cell chunking is the shared JAM mechanism
({doc}`jam`, "Core execution"). The per-cell tables below describe one
cell's slice of those fields.

### Native state (per cell)

| field | shape | units | content |
|---|---|---|---|
| `mass` | (18,) | SO₄: molecules cm⁻³; others: µg m⁻³ | HAM `aerocomp` order: SO₄ NS KS AS CS; BC KS AS CS KI; OC KS AS CS KI; SS AS CS; DU AS CS AI CI |
| `number` | (7,) | cm⁻³ | NS KS AS CS KI AI CI |
| `h2so4` | () | molecules cm⁻³ | gas at the start of the step (`zgso4`) |

The units are M7's own (`mo_ham_subm.f90` `ham_subm_interface`): the core is a
direct port of `m7`, and keeping its units keeps every threshold (`cmin_aernl`,
`cmin_aerml`, `cminvol`, …) at its native value.

### Inputs the host supplies (per cell)

| input | units | jcm source |
|---|---|---|
| temperature, pressure | K, Pa | step-start state, `pressure_full` |
| relative humidity, **clear-sky** | 0–1 | `(q − q_s·c)/(1 − c)`, `c = min(c_cloud, 1 − 1e-10)` (in float32, where that cap rounds to 1, `1 − ε` with ε the float32 epsilon, so an overcast, exactly saturated cell is not `0/0`), `q_s` from ECHAM's Sonntag water table (`jcm.physics.thermodynamics`), clipped to [0, 1] (`mo_ham_subm.f90:~250`) |
| H2SO4 production | molecules cm⁻³ s⁻¹ | the running H2SO4 tendency of the step so far (gas chemistry + transport), `_tendency_run["tracers"]["g_h2so4"]` |
| cloud fraction | 0–1 | previous step's `clouds.cloud_fraction` (ECHAM's `paclc` at the M7 call is the previous cover) |
| ion-pair production rate | cm⁻³ s⁻¹ | GCR ionisation (`mo_ham_gcrion.f90`) computed in jcm, host-side as ECHAM computes it (`ham_subm_interface` calls `gcr_ionization` before `m7`), from the geomagnetic cut-off rigidity at the column's position, pressure, temperature and the solar activity of the model date |
| forest fraction | 0–1 | `ForcingData.forest_fraction` |
| in-PBL mask | bool | level index ≥ the PBL-top level, from the previous step's TTE-TKE PBL height (`nucl_activation`'s `jk ≥ int(ppbl)`) |
| time step | s | `_dt_seconds` |

Static options (compile-time): `nwater`, `nsnucl`, `nonucl`, `lscond`,
`lscoag`, selected from the factory via
`jam_microphysics_options` (e.g. `{nucleation_scheme: 2}`). Two M7 parameters are options
there too: `kappa_so4` (sulfate κ, M7 default 0.6: the core's κ-table water
uptake and the sulfate κ in `_jam_state`) and `n_so4_monolayers` (sulfate
layers needed to age an insoluble particle, `m7_coat`'s
`so4_coating_threshold`, default 1.0), e.g.
`++physics.jam_microphysics_options.kappa_so4=0.45`. The `ham_arg` activation
does not read κ (it uses the electrolyte `nion` and osmotic coefficient), so
`kappa_so4` leaves it unchanged. Tables passed
in, never read inside a traced function: the κ lookup (`lut_kappa.nc`,
shipped with `m7-jax`) and, for `nsnucl = 2` (the preset's default), the
Kazil–Lovejoy table and the GCR ion-pair tables — see the Data table below.
`nsnucl = 2` reads them from `$HAM_INPUT_DIR` when it is set, else from the
data mirror's Tier A `products/ham_input/`; with neither, construction raises,
naming both, rather than silently running `nsnucl = 1`.

### Outputs

The updated state plus, per mode, the wet count-median radius (all seven), the
dry count-median radius (soluble four; an insoluble mode's dry radius is its
radius), the particle density and the aerosol water (`mo_ham_subm.f90`
post-call block).

### Operator-split mapping

jcm sums every term's tendency computed against the step-start state; ECHAM
calls M7 on `pxtm1 + pxtte·Δt`, the state with every earlier process of the step
applied, and then overwrites `pxtte` so that the step ends at M7's result. The
adapter reproduces this exactly: it builds the M7 input from
`state + _tendency_run·Δt` (aerosol and number), passes the H2SO4 gas as its
step-start value with the accumulated H2SO4 tendency as the production rate
(ECHAM's `zgso4m1`/`zdgso4`), and returns `(x_M7 − (x₀ + run·Δt))/Δt`, so the
summed tendency over the step is `(x_M7 − x₀)/Δt`.

### Mass conversion

Sulfur is counted in molecules across the boundary: the H2SO4 gas tracer
(kg/kg of H2SO4, 98.08 g/mol) and the aerosol sulfate tracers (kg/kg of SO₄,
96.06 g/mol) are both converted to molecules cm⁻³ with their own molar mass, so
the conversion conserves sulfur exactly; other species convert to µg m⁻³ with
the air density, number to cm⁻³.

### `_jam_state`

`r_dry` = M7 dry radius for soluble modes and the radius for insoluble ones (as
`ham_subm_interface` fills `rdry`), `r_wet`, `rho` = particle density × 10³,
`mass` and `number` from the post-call state, and `kappa` = the volume-weighted
species κ of each mode, so the existing κ-based consumers (CAM ARG, the 2M
scheme's diagnostics) work unchanged on the M7 population.

### Precision

`m7-jax` passes its full test suite on jax 0.10.2, the line jcm validates
on, so the extra does not need a newer jax. The core runs in
float64 by default, as `mam4-jax` does, and that default reaches the whole
model: building the core sets the process's `jax_enable_x64` from
`M7_JAX_ENABLE_X64` (default `1`, or `0` on the Apple `mps` backend, which has
no float64; `ModalMicrophysicsTerm.configure_core_execution`),
so the dynamical core and every other term run in float64 with it. The core
reads only its own variable, never MAM4's `MAM4_JAX_ENABLE_X64`.
`M7_JAX_ENABLE_X64=0` runs the whole model in float32. A
`core_dtype="float32"` forward-only option (`M7_JAX_CORE_DTYPE=float32`)
instead runs only the core in float32, under a scoped
`jax.enable_x64(False)` with boundary casts, inside a float64 host.

**Production runs are float32 throughout.** Every launcher sets
`M7_JAX_ENABLE_X64=0` beside `MAM4_JAX_ENABLE_X64=0`
(`tools/release_validation/launch.py`, `tools/benchmark.py --f32` and the
Derecho and Kubernetes run skills), and a run's provenance records both. The
preset's levers were fitted in float64 ({doc}`jam_aerosol_retune`), and the
v3.1 release year, its hosted warm state and the member's regression fixture
are float64 too. A checkpoint's precision is not converted on load
({doc}`checkpoint_compatibility`), so a float32 run cannot start from them.
The data mirror therefore also hosts
`echam-jam-m7-t63-l47_v31_warm_f32.msgpack`, the warm state with every float64
array cast to float32 and nothing else changed (its provenance record names
the source by hash). It is the float32 warm start, and the float32 arms below
start from it.

A 30-day ensemble A/B puts float32 within weather noise of float64. All
members run the M7 preset from the hosted v3.1 warm state on 2000-12-31 at
jax-gcm `0b3bbe59` on an A100, in 5-day chunks. There are four float64
members, the control and three noise twins with gravity raised by 1, 2 and
3 ppm, and two float32 members, a control and one twin. A difference is given
in standard errors of the float64 ensemble, σ₆₄·√(1/4 + 1/2):

| global mean | days 5–10, f32 − f64 | 30 days, f32 − f64 |
|---|---|---|
| SO₄, BC, OC, sea-salt burden | ≤ 0.2 % (≤ 1.4 SE) | ≤ 1.3 % (≤ 0.6 SE) |
| dust burden | −8 % (−1.6 SE) | −12 % (−0.4 SE) |
| AOD (550 nm) | −0.2 % (−0.8 SE) | −1.1 % (−0.3 SE) |
| LWP / IWP | +0.2 % / 0.0 % | +1.3 % (+1.1 SE) / −0.1 % |
| precipitation | −0.1 % (−0.5 SE) | +0.4 % (+0.5 SE) |
| TOA SW up / LW up | +0.12 / −0.24 W m⁻² (+1.6 / −4.3 SE) | +0.32 / −0.14 W m⁻² (+0.9 / −0.4 SE) |
| net TOA | +0.12 W m⁻² (+2.1 SE) | −0.18 W m⁻² (−0.5 SE) |

The climate-impact gate asks for a global-mean burden, AOD, water path or
precipitation to move by 1 %, or a TOA flux by 0.5 W m⁻², by at least three
times the weather noise in days 5–10. Nothing does: only dust moves by 1 %,
at 1.6 SE, and the one resolved difference, −0.24 W m⁻² of outgoing
longwave, is half the flux threshold and gone from the 30-day mean. A run
with a float64 host and only the core in float32 passes the gate too. Its
largest days-5–10 moves are LWP −1.1 % (−1.7 SE) and TOA SW up
−0.36 W m⁻² (−3.7 SE, a single member's SE being σ₆₄·√(1/4 + 1)).

Dust needs the ensemble. A single dust storm doubles a member's 30-day dust
burden (members' days 20–25 range from 7 to 78 mg m⁻²), so one
control/treatment pair reads weather as a precision effect.

A float32 window from a float32 cast of the regression fixture's state stays
inside the member's float64 release bands, using at most 41 % of any band's
half-width (temperature). In 30-day benchmarks (2026-12) float32 ran 2.2×
faster than float64 on an A100-80GB and 5.4× faster on an RTX PRO 6000.

## HAM-faithful variants

Each is selectable and off by default; the M7 preset turns them on.

| process | HAM | jcm default (unchanged) | variant |
|---|---|---|---|
| activation | Köhler A/B from electrolyte species (`nion > 0`: SO₄, SS), ARG over KS AS CS, single updraft `w_large + w_turb` (`nactivpdf = 0`) or the 20-bin PDF; Lin–Leaitch as `ncd_activ = 1` | CAM ARG on κ | `ham_arg`, `ham_lin_leaitch` |
| optics | four Mie tables (SW/LW × fine/coarse σ), nearest-neighbour on HAM's axes, volume-mixed RI incl. water | Gauss–Hermite over jcm's Mie LUT | HAM-LUT `_mode_optics` backend on HAM's authentic tables (`$HAM_INPUT_DIR`), falling back to tables built with jcm's Mie kernel on HAM's axes |
| wet deposition | `nwetdep = 3` | CAM Slinn impaction + ledger | HAM nucleation + impaction scavenging, Croft below-cloud tables |
| aqueous sulfate | new SO₄ to AS/CS by number; CS with new number if both empty | single mode | number-weighted AS/CS split |
| emissions | sector-dependent sizes and modes (`mo_ham_m7_emissions.f90`) | per-species split at class geometry | per-sector policy on the population |
| sea salt | `nseasalt = 7` (Long + SST), AS/CS cut at 0.551 µm dry diameter | Gong (`nseasalt = 6`) | Long scheme |
| dust | BGC bin 1 → AI, bins 2–4 → CI, 16.1 µm cut | MAM4 windows | windows from the population |
| cirrus | `nic_cirrus = 2` Kärcher–Lohmann | `nic_cirrus = 1` | ported, fed by M7 `pascs/papnx/paprx/papsigx` |

## Reference numbers

Faithful means agreeing with compiled reference Fortran. The core is compared
against the native `m7` built from the BSD-3 sources that `m7-jax` ships. The
harness variants are compared against the unmodified r7492 routines compiled in
a scratch harness outside the repository (the `echam_hamfrz` precedent); only
the resulting numbers, with provenance, are committed under `jcm/data/test/`.

The SALSA-box copy of `m7_averageproperties` that `m7-jax` ships differs from
r7492 in one place: it takes the cube root of the insoluble-mode *density* as if
it were the mean particle volume, giving every insoluble mode a radius of about
0.57 cm. r7492 computes the radius from the volume. The `m7-jax` oracle restores
the r7492 text at build time, leaving the shipped file byte-identical to its
pinned hash, so the reference the port is held to is the reference
configuration's.

## Dust and sea-salt calibration

This sweep set the preset's earlier scales (sea salt 4.0, dust 0.8); the
preset now carries the v3.1 joint fit's ({doc}`jam_aerosol_retune`, "The v3.1
refit"), which fits them with the clouds rather than on the burdens alone.

Both sources are wind-driven, and jcm's T63 L47 surface winds are weak: 29 %
below ERA5 over the Sahara (#1058). With HAM's sources unscaled, a spun-up
April emits 193 Tg/yr of dust and 800 Tg/yr of sea salt, and the burdens are
3.7 and 3.1 mg/m². The references are HAM2.3's 1124 Tg/yr and 16.5 Tg
(32 mg/m²) of dust (Tegen et al. 2019, GMD 12, 1643, Table 3) and AeroCom's
37.6 mg/m² of dust and 14.7 mg/m² of sea salt (Textor et al. 2006). The two
scales below absorb that wind error, as the MAM4 configuration's do for its
population (`jam_aerosol_retune.md`).

**The sweep.** A 120-day spin-up of the preset from JW (2000-01-01), then six
50-day arms from its state at 2000-04-30, read over May 15 – June 19 (the first
15 days of each arm discarded). The arms used `nucleation_scheme = 1`, because
the Kazil–Lovejoy tables were not yet on the mirror; dust and sea salt do not
depend on it. This preset has no per-species optical depth, so the dust AOD is
the total AOD regressed on the dust burden over the four dust arms: a mass
extinction efficiency of 0.64 m²/g and a non-dust AOD of 0.063.

| dust threshold × | sea salt × | dust Tg/yr | dust mg/m² | dust lifetime d | dust AOD | sea salt Tg/yr | sea salt mg/m² | sea salt lifetime d | AOD |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 1 | 390 | 9.8 | 4.7 | 0.006 | 917 | 3.6 | 0.73 | 0.068 |
| 0.7 | 1 | 1838 | 48.8 | 4.9 | 0.031 | 973 | 3.8 | 0.73 | 0.095 |
| 0.485 | 1 | 11 244 | 353 | 5.9 | 0.225 | 980 | 4.2 | 0.79 | 0.290 |
| 0.35 | 1 | 18 534 | 560 | 5.6 | 0.356 | 1009 | 4.6 | 0.85 | 0.419 |
| 1.0 | 2 | 309 | 7.7 | 4.6 | — | 1831 | 7.1 | 0.72 | 0.089 |
| 1.0 | 5 | 390 | 10.4 | 5.0 | — | 4630 | 18.4 | 0.74 | 0.165 |

**Sea salt: 4.0.** The burden is linear in the scale, 3.69 mg/m² per unit, and
reaches the AeroCom mean at 4.0, with an emission near 3700 Tg/yr. The lifetime
(0.73 d) is longer than AeroCom's (0.48 d), so the emission is below AeroCom's
median (6280 Tg/yr) at the matched burden. Sea salt's seasonal cycle is weak, so
the window stands for the year: the warm 365-day years below carry
15.0–15.5 mg/m² at every dust scale.

**Dust: 0.8, fitted on annual means.** Dust emission is steeply nonlinear in
the threshold (the v3.0 MAM4 value, 0.485, emits ten times HAM2.3 here), and
unlike sea salt no window stands for its year. This configuration's dust has a
spring season (February–May) and a July one, with its minimum in
September–October, and the sweep's window falls at the end of the spring season
with a dust lifetime of 4.6–5.9 d against the year's 3.6–4.0. Across the years
below, the annual emission is 1.3–2.6 times the window's and the annual burden
0.8–1.8 times, the factor set by that year's weather, so the scale is fitted on
365-day years.

**The years.** One 365-day T63 L47 year per scale, each from the same warm
state: the day-365 state of a year at 0.7 (jcm 424e55c3, data mirror
8345178a), its clock reset to 2000-01-01, so every arm starts from the same
weather on the same calendar and the donor's dust clears in the first
fortnight. They ran jcm 95f3f2ed with the release member's settings, generated
by `tools/release_validation/launch.py --members echam-jam-m7-t63-l47 --days 365
--init <state> --suffix d0NN --extra physics.jam_dust_nduscale_scale=0.NN`, and
`aerosol_stats.py` scores each over its 73 five-day chunks. The noise twin
repeats the 0.7 arm with gravity raised by 1 ppm (`+constants.grav=9.81000981`),
which gives it independent weather. The dust AOD is the total AOD regressed on
the dust burden over the five warm years: a mass extinction efficiency of
0.79 m²/g on a non-dust AOD of 0.138 (residual 0.001). The three years at 0.7
from rest (JW, 2000-01-01: the reference member, its float32 twin, and its
twin on HAM's own Mie tables, whose AOD is therefore not comparable) are not on
the fit: their January emits a fifth of a warm January's dust while the model
spins up from rest, and their annual means read 10–30 % below the warm years at
the same scale.

| dust threshold × | start | dust Tg/yr | dust mg/m² | dust lifetime d | dust AOD | total AOD | sea salt mg/m² |
|---|---|---|---|---|---|---|---|
| 0.7 | warm | 2940 | 60.7 | 3.9 | 0.048 | 0.186 | 15.5 |
| 0.7, noise twin | warm | 3230 | 66.8 | 3.9 | 0.053 | 0.191 | 15.4 |
| 0.75 | warm | 2150 | 41.3 | 3.6 | 0.033 | 0.169 | 15.0 |
| **0.8** | warm | **1550** | **30.1** | 3.6 | **0.024** | 0.164 | 15.4 |
| 0.85 | warm | 1160 | 22.3 | 3.6 | 0.018 | 0.155 | 15.0 |
| 0.7 (three years) | rest | 2285–2669 | 48.6–54.8 | 3.8–4.0 | — | 0.166–0.169 | 14.0 |

Emission and burden fall exponentially in the scale, by a factor e for every
0.15 of it; the warm years scatter about the fit by 2 % in emission and 4 % in
burden, inside the weather noise below. The references cross it at 0.77
(AeroCom's 37.6 mg/m² burden), 0.79 (HAM2.3's 32 mg/m² burden and AeroCom's
median emission, 1640 Tg/yr) and 0.82 (ESA-CCI SLSTR's dust AOD, 0.0213), and
0.8 lies inside that span. HAM2.3's own emission, 1124 Tg/yr, would need 0.85:
the dust lifetime here (3.6 d) is shorter than HAM2.3's (16.5 Tg at
1124 Tg/yr, 5.4 d), so no scale reproduces HAM2.3's emission and burden
together, and the burden and AOD, which are what the radiation sees, decide.
The years at 0.75 and above pass every aerosol gate of `aerosol_stats.py`; the
warm years at 0.7 exceed the release band's 2600 Tg/yr and the 60 mg/m² dust
burden anchor.

**Noise.** Weather alone moves an annual mean by about 7 % (1σ). The three
years from rest spread by 8 % in emission and 6 % in burden (standard
deviation), and they also differ in core precision and Mie tables; the warm
twins differ by 10 % in both, which is √2 σ for a pair. At an e-folding of 0.15
in the scale that is ±0.01, so arms 0.05 apart are resolved, and 0.8 is within
one noise width of HAM2.3's burden and AeroCom's median emission and within
two of ESA-CCI's dust AOD.

## Data

| input | status |
|---|---|
| κ lookup `lut_kappa.nc` | shipped with `m7-jax` |
| Kazil–Lovejoy table `parnuc.15H2SO4.A0.total.nc` | HAMMOZ input pool; on the data mirror as Tier A `products/ham_input/` (the mirror's `ham-input` stage), or `$HAM_INPUT_DIR`; read outside any traced function and passed to the core like the κ table, stored as float64 numpy and rebuilt at the core's own working dtype per step (so it composes with the float32 forward core too). The preset defaults to `nsnucl = 2` (`jam_microphysics_options: {nucleation_scheme: 2}`); construction raises, naming both sources, if this table is unavailable — there is no silent fallback to `nsnucl = 1`. `physics.jam_microphysics_options.nucleation_scheme=1` opts into binary nucleation explicitly where this data is unavailable |
| GCR ion-pair tables `solmin.txt`/`solmax.txt` (ECHAM's own `gcr_ipr_solmin.txt`/`gcr_ipr_solmax.txt`, or README_GCR.txt's `SOLMIN.txt`/`SOLMAX.txt`) | HAMMOZ input pool, beside the Kazil table in `products/ham_input/` (as `gcr_ipr_solmin.txt`/`gcr_ipr_solmax.txt`) or `$HAM_INPUT_DIR`; read by jcm's GCR ionisation term (`gcr_ionisation.py`), dtype-generic like the Kazil table, same reason |
| Mie tables | HAM's authentic `lut_optical_properties_M7.nc`/`lut_optical_properties_lw_M7.nc` from `$HAM_INPUT_DIR`; without them, tables built by jcm's Mie kernel on HAM's axes (LW holding absorption), whose measured differences are recorded in `ham_mie_tables_test.py`. One variable selects both these and the nucleation tables above, so a `$HAM_INPUT_DIR` set for the nucleation tables at HAMMOZ's T63 input directory (which holds both) also switches the optics away from the built tables the dust and sea-salt scales were fitted with; on the 2026-10 release-matrix year that moved the total AOD by about 1 % |
| anthropogenic, biomass-burning emissions | jcm's CEDS/BB4CMIP bundle, sized by HAM's per-sector rules; the residential (`DOM`) and energy (`ENE`) sectors need separate channels, alongside the existing super-sector channels so the MAM4 inputs do not change. The mirror's bundles carry them (`emis_residential_*`, `emis_energy_*`); an emissions file without them sizes each super-sector as its parent class, with a logged warning |
| biogenic OC | HAM's own AeroCom II climatology (`emiss_aerocom_OC_monthly_2000`, on the mirror as `products/ham_biogenic_oc_aerocom2_t63_2000.nc`), read from an emissions product's `emis_biogenic_oc` channel; HAM's split: 35 % KI at 0.03 µm, 32.5 % KS and 32.5 % AS without number, no OM:OC factor (`nsoa = 0`). Every mirror emissions bundle carries the channel, regridded to its grid. The raw HAM file's `emiss_biogenic` is not read: an emissions file built outside the mirror needs the channel from `build_emissions_nc(..., biogenic_oc=load_biogenic_oc(path))`; without it the source is zero and the emissions term warns |
| volcanic SO₂ | `forcing.volcanic_file: auto` (#1190); the preset sets `jam_volcanic: true`, and its primary sulfate takes HAM's default sector sizes ({doc}`jam_volcanic_so2`) |
| oxidants, dust sources, DMS | jcm's existing inputs; the reference's `ndust = 5` additionally reads the MSG-SEVIRI Saharan dust-source-activation map (`forcing.dust_msg`, `mo_ham_dust.f90:685-747`), the mirror's `dust_msg_sources` bundle, which `t63-echam-jam` selects with `forcing.dust_msg_file: auto` |

## Default-path invariance

The MAM4 presets are calibrated (the v3.1 refit, {doc}`jam_aerosol_retune`) and frozen. Every change to a shared
harness module is behind the population (a field whose default reproduces the
MAM4 value) or a new term. Each pull request is checked three ways: the existing
test suite unchanged; a step-level comparison of the full saved state of the
placeholder and MAM4 JAM compositions (with and without cloud-borne aerosol,
with synthetic emissions on every sector) and the MACv2-SP 2M stack against the
pre-change code, which must agree in every bit; and the release-matrix
statistics.

## Secondary organic aerosol (`nsoa = 1`, selectable)

The preset keeps the reference template's `nsoa = 0`. With that setting, biogenic
SOA enters as a prescribed primary organic source (the AeroCom II biogenic OC
above). The interactive scheme of O'Donnell et al. (2011) is a selectable variant
(`mo_ham_soa.f90`, `mo_ham_soa_processes.f90`), not yet ported (#1115). `nsoa = 2` (volatility basis set)
exists only with SALSA and is out of scope.

| part | HAM | jcm |
|---|---|---|
| precursors | 11 gas tracers: α-pinene, t-β-ocimene, β-pinene, limonene, sabinene, myrcene, 3-carene, isoprene, toluene, xylene, benzene | gas tracers `g_<token>` |
| products | with `nsoalumping = 0` (default): 7 semi-volatile species (monoterpene SOA 1/2, isoprene SOA 1/2, toluene, xylene, benzene SOA). Each has a gas-phase tracer and an aerosol tracer in every class with `lsoainclass` (KS AS CS KI), plus 4 monoterpene/isoprene "total" tracers | the same tracers; `M7_SOA_SPEC` is the M7 population with the SOA species added to KS AS CS KI |
| chemistry | `soa2prod`: precursor oxidation by OH/O₃/NO₃ into products with fixed yields | prescribed oxidants (`PrescribedOxidants`) |
| partitioning | `soa_equi0`/`soa_equi1`, `soa_part`: absorptive gas–particle equilibrium (temperature-dependent Kp) over the organic mass of each class | a gas-chemistry-side term ahead of the core |
| microphysics | the `nsoa == 1` branches of `m7` (`m7_dconc`, `m7_delcoa`: SOA moves with its class) | `m7-jax`, a second upstream release |
| emissions | biogenic precursors online from MEGAN (`mo_hammoz_emi_biogenic.f90`: PFT emission factors, LAI, temperature, PAR; inputs `megan_*_T63.nc`); anthropogenic and fire aromatics, isoprene and terpenes from the inventory (`emi_spec_hammoz_default+isoa_transient_ham.txt`) | MEGAN term on jcm's land-surface fields; the inventory species as extra channels in the emissions bundle |

**Cost.** Tracer count is about 11 + 7 + 4 + 7 × 4 = 50 on top of the M7
preset's 25 aerosol and 4 gas tracers. Tracer transport dominates the dycore step
at T63L47, so the variant runs at roughly half the preset's speed.
