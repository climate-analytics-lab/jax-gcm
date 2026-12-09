# The JAM aerosol retune: what was tuned, against what, and what is left

The ECHAM hosts are calibrated against observations at T63 L47 (SPEEDY is out
of scope; L95 takes T63's values, and T106 the interpolated cover and HAM's
dust threshold, as in [Scope](#scope)). The values shipped are the v3.1
refit's ([below](#the-v31-refit)), which replaced the v3.0 calibration after
#1160, #1172 and #1178 moved the climate it was fitted on: **two sets of
cloud-cover defaults at T63**, one for the hosts whose droplet number is
prescribed (1M and 2M; fitted on the 2M host) and one for the hosts whose
droplets are activated from the JAM aerosol (JAM-MAM4 and JAM-M7, fitted
jointly); **a warm-autoconversion rate and a droplet floor for each 2M host**;
and **each aerosol population's activation updraft, dust threshold, sea-salt
and wet-removal scales**, fitted with them. The JAM-M7 host was then refitted
once more, on the tree that carries the SLIM land, the surface-flux fixes and
ECHAM-HAM's convection pair for its activation, with net TOA as a target
([The structural refit](#the-structural-refit)); its preset carries that
fit's values, including its own cover set, DMS flux scale and SLIM levers,
while the other hosts keep the v3.1 refit's. The sections from "Levers and
stages" to "Stage 2c on the liquid-cloud store" record how the v3.0 values were
set, on the v3.0 tree; the v3.1 refit supersedes their values. Every
convection and ice-microphysics default stays at its ECHAM value except the
M7 preset's `cprcon` and `entrpen`, which are ECHAM-HAM's for its pairing.

| default | value | where | basis |
|---|---|---|---|
| Sundqvist cover at T63, prescribed droplets: `crt`, `crs`, `nex`, `csatsc`, `cinv` | **0.677, 0.908, 1.01, 0.737, 0.275** (ECHAM's T63 row: 0.75, 0.975, 2, 0.7, 0.25) | `JCM_CALIBRATED_COVER_T63` in `jcm/physics/clouds/echam_cloud_defaults.py`; 1M, 2M | the 2M fit |
| Sundqvist cover at T63, JAM droplets | **0.727, 0.930, 1.14, 0.848, 0.265** | `JCM_CALIBRATED_COVER_T63_JAM`, same module; JAM-MAM4 | the joint fit |
| Sundqvist cover at T63, JAM-M7 | **0.780, 0.915, 1.02, 0.816, 0.173** | `clouds:` in `physics/echam-jam-m7.yaml` | the structural refit |
| warm autoconversion `ccraut` | **30** (JAM-MAM4), **19.8** (JAM-M7), **12.5** (simple-plume 2M) | `CloudParams2M.default` in `jcm/physics/clouds/lohmann_2m_params.py`; `physics/echam-jam-m7.yaml`; the simple-plume 2M physics presets | the joint fit (on its upper bound); the structural refit; the 2M fit |
| droplet floor `cdnc_min_fixed` | **10** cm⁻³ (JAM), **40** (simple-plume 2M) | `CloudParams2M.default`; the simple-plume presets | HAM's lower floor, after a runaway check; on the 2M host the floor sets most of the droplet number |
| MAM4 dust threshold scale, sea-salt scale | **0.85, 1.53** | `NDUSCALE_JCM_T63_SCALE` in `jcm/physics/aerosol/jam/emissions/dust.py`, `SEASALT_SCALE_DEFAULT` in `.../seasalt.py` | two equilibrated years on the SLIM land ("The structural refit"); the joint fit |
| MAM4 ARG `tke_factor`, wet-removal scale | **0.246, 1.22** | `physics/echam-jam.yaml` | the joint fit |
| M7 sea-salt scale, dust threshold scale, `w_sigma_min`, wet-removal scale | **1.85, 1.16, 0.0499, 1.59** | `physics/echam-jam-m7.yaml` | the structural refit |
| M7 DMS flux scale, SLIM `evap_res_scale`, `bucket_depth_scale` | **1.15, 1.01, 1.18** | `physics/echam-jam-m7.yaml` | the structural refit |
| M7 `cprcon`, `entrpen` | **9e-4, 2e-4** | `physics/echam-jam-m7.yaml` | ECHAM-HAM's pair for prognostic droplets with Abdul-Razzak & Ghan activation at T63 L47 ({doc}`../science/convection`) |
| every other convection and ice-microphysics field; the other hosts' DMS flux scale | unchanged | | structural, not parametric (convection, microphysics); a weak lever (DMS) |

The science statement of each aerosol value is in {doc}`../science/aerosol` and
of the cover values in {doc}`../science/clouds_microphysics`.

## Targets and the loss

The compared quantities are the monthly climatologies of the jcm-monitor
observation set (`obs/t63`), compared with the model's window mean on the same
grid:

| target | observation |
|---|---|
| SW and LW cloud radiative effect | CERES-EBAF Ed4.2.1, 2001-2020 |
| total cloud cover | ESA-CCI CLOUD v3.0 AVHRR-AMPM, 1997-2016 (the model side is `radiation.total_cloud_cover`, the cover the flux solve sees) |
| liquid water path | the same ESA-CCI product, ocean bands only |
| precipitation | GPCP v3.3, 2001-2020, as a zonal-mean pattern |
| total aerosol optical depth, 550 nm | ESA-CCI AEROSOL SU v4.21 (ATSR-2/AATSR), 1997-2011 |
| dust optical depth, 550 nm | ESA-CCI AEROSOL SLSTR SU v1.12, 2017-2022 |
| clear-sky OLR | CERES-EBAF; a monitor only |

Seven are scored and the clear-sky OLR is recorded with zero weight, which
makes eight compared fields and 26 loss terms for two windows. Each window is a
model integration from a warm state at a calendar position (January from
2000-12-31, July from 2001-06-29) and is evaluated after skipping its first
three days. A scored field contributes a **bias** term (the global mean) and a
**zonal** term (area-weighted 10-degree bands); precipitation and the liquid
water path contribute the zonal term only, and the precipitation bias is
reported, not penalised, because the global-mean precipitation bias is tied to
an evaporation deficit that no lever reaches.

**The error model.** The loss is half the sum of squared residuals, each
divided by the error of its block. A block's error is the larger of the
inter-annual standard deviation of that block's window-mean observation (from
per-year block series, so the spatial correlation inside a block is respected)
and a floor of a fraction of the field's global-mean magnitude: 5 % by default,
10 % for the LW CRE and 30 % for the liquid water path, which have no block
series. The floor keeps a block whose observed variability is nearly zero (a
dust-free band, polar night) from dividing a small misfit by a smaller error.
Every field carries equal total weight, split equally between its bias group
and its zonal group.

**The TOA gate.** The net top-of-atmosphere flux is not a target, because the
surface simplifications of the ECHAM hosts contaminate it. It enters as a
quadratic penalty on the amount by which the window-mean net flux departs from
the observed window-mean net flux by more than 10 W/m² (CERES is +8 W/m² in
January and -9 in July, so a gate on the flux itself would bind in one season).
A gate of that form binds only on a configuration that is far off, which is the
point: it stops a cloud lever from buying score with energy imbalance without
rewarding the compensation.

**Monitors.** Reported for every arm and never in the loss: the sulphate,
sea-salt and dust burdens, the sea-salt and dust lifetimes, the tropical 99.9th
percentile of precipitation (daily in the sweeps, 5-day means in the years)
relative to the control's, the global-mean
precipitation bias (land and ocean separately) and the clear-sky OLR bias.
Sulphate is read against a sanity band of 1.95-5.85 mg SO4/m² (the AeroCom
phase-I experiment-A mean, 3.90, plus or minus two standard deviations of the
model diversity; Textor et al. 2006). The band is a sanity check chosen for
this retune, not a range AeroCom publishes, and sulphate is deliberately not a
target.

**AeroCom reference values** (phase I, Textor et al. 2006, Table 10; the mean
and the median differ markedly for sea-salt emission):

| | dust | sea salt |
|---|---|---|
| emission, Tg/yr (mean / median) | 1840 / 1640 | 16 600 / 6280 |
| burden, mg/m² (mean / median) | 37.6 / 40.2 | 14.7 / 12.5 |
| residence time, d (mean / median) | 4.14 / 4.04 | 0.48 / 0.41 |

## The v3.1 refit

Three changes moved the climate the v3.0 values were fitted on: the 2M scheme's
cloud-base activation and convective-detrainment droplet number (#1160: on a
30-day January A/B, droplet-number burden +146 %, liquid water path +61 %, SW
CRE -14.5 W/m²), the TTE-TKE closure (#1172) and the surface-layer height
(#1178). With the v3.0 values on the v3.1 tree the JAM-MAM4 year has a net TOA
flux of -16.5 W/m², a SW CRE of -64.5 W/m² and 100 g/m² of liquid water path
(CERES +1.0 and -45.7; ESA-CCI 36), and JAM-M7's -12.5, -63.6 and 99 (table
below). Every ECHAM host was refitted on the January and July windows of that
tree.

**Droplet floor.** `cdnc_min_fixed` is 10 cm⁻³ on the hosts whose droplets
are activated from the JAM aerosol (HAM's lower floor, `mo_activ.f90`), and
stays 40 on the simple-plume 2M host. The runaway check came first: a 30-day
January A/B of 10 against 40 on the JAM host, with a noise twin, was NaN-free
over six chunks with no chunk-to-chunk growth in stratiform rain or liquid
water path; over days 5-10 the floor moved liquid water path by -3.7 % (twin
-0.08 %) and SW CRE by +0.86 W/m² (+0.04). On the 2M host the floor sets most
of the droplet number: 10 thins its January cloud (liquid water path 42 → 16
g/m², SW CRE -52 → -37 W/m²; loss 37.8 → 99.7), so it keeps 40.

**Method.** Derivative-free Gauss-Newton (JEM-Cal `GaussNewtonBackend`,
`examples/retune_joint.py`): a finite-difference Jacobian from one arm per
lever (a step of 0.15 of each lever's range in the fit's scaled coordinates,
logarithmic for the scales), then up to three Levenberg-Marquardt-damped trial
steps, stopping after two rejected trial batches. Arms are 30-day January and
July windows from warm states on the v3.1 tree, the first five days discarded.
The loss is the one above with three changes. The dust and sea-salt burdens
are bias targets (the AeroCom means, with Textor et al.'s model diversity, 40
and 54 %, as their errors) rather than monitors. Each entry's error is widened
in quadrature by the model's own weather noise in that entry, the larger of a
noise-twin estimate and the residual scatter of a log-linear model over 75
earlier arms. And the dust AOD error is at least 30 % of its global mean: the
six-year spread of SLSTR (8 %) understates it, its July "dust" at 50-70°N is
likely smoke, and the January dust terms are a few events.

**2M** (`echam-2m-t63`): the five cover parameters and `ccraut`, alone. One
accepted step, 31.7 → 28.4, then two trial batches no better.

**JAM-MAM4 and JAM-M7** share one cover set and `ccraut` in one joint problem,
each with its own aerosol levers: the activation updraft (MAM4's ARG
`tke_factor`, M7's HAM `w_sigma_min`), the dust threshold scale, the sea-salt
scale and one wet-removal scale over the stratiform in-cloud scavenging, the
Slinn below-cloud impaction efficiency and the convective in-plume scavenging
(on M7, whose HAM scheme takes stratiform below-cloud removal from the Croft
tables, the Slinn term is the convective share only). Each host's loss is scaled to the same total
weight, and M7's is doubled: it is the configuration the calibration is for.
The last fit accepted one step, 203.1 → 195.6, from its predecessor's point;
arms a small step apart then differed by up to 60 in M7's AOD and dust AOD
terms, more than any lever still moved, and the fit stopped.

**M7's own `ccraut`.** With one cloud set the two aerosol hosts sit either side
of CERES: over the January and July windows JAM-MAM4's net TOA flux is
6.6 / 2.2 W/m² below it and M7's 3.8 / 4.5 above, because activated MAM4
droplets hold more water (57 / 47 against 41 / 39 g/m² at the same levers). M7
was given its own `ccraut`, every other lever held. Its window-mean net TOA
flux is linear in ln(`ccraut`) (residual 0.12 W/m² over 11, 13, 15, 18 and 30)
and reaches CERES at 12.9; M7 ships 13. The cost is aerosol: slower
autoconversion rains out less, and M7's AOD rises from 0.135 / 0.140 to
0.145 / 0.150 (ESA-CCI 0.123 / 0.149), which is almost all of the rise in its
loss, 133.0 → 174.5; the cloud terms net to +1.5. M7's wet-removal scale could
offset it, but its AOD response in the Jacobians was below the window noise.

| default | 2M | JAM-MAM4 | JAM-M7 |
|---|---|---|---|
| cover `crt`, `crs`, `nex`, `csatsc`, `cinv` | 0.677, 0.908, 1.01, 0.737, 0.275 | 0.727, 0.930, 1.14, 0.848, 0.265 | as JAM-MAM4 |
| `ccraut` | 12.5 | 30 (upper bound) | 13 |
| `cdnc_min_fixed` [cm⁻³] | 40 | 10 | 10 |
| activation | — | `tke_factor` 0.246 | `w_sigma_min` 0.0552 |
| dust threshold scale | — | 0.720 | 0.983 |
| sea-salt scale | — | 1.53 | 2.0 (lower bound) |
| wet-removal scale | — | 1.22 | 1.10 |

Values are rounded to three figures, inside the windows' weather noise. Each
host has one lever on a bound of its searched range in the fit's scaled
coordinates, the adoption rule of Stage 2b (below): the 2M `nex` (1.0), JAM-MAM4's
`ccraut` (30: twice ECHAM's generic 15, and over ten times HAM's 2.8 at this
floor) and M7's sea-salt scale (2.0). The data do not bound those from that
side. The 1M host reads the 2M cover with no calibration of its own; T106 and
the cubed sphere read either set as described in {doc}`resolution_defaults`.

**Confirmation years.** 365 days from the January warm states, with exactly
the shipped parameters (the release presets build the same parameter record as
the years' overrides, leaf by leaf), scored with
`tools/release_validation/health.py` (every gate passes on every host) and on
the fit's windows of the year:

| annual global mean, v3.0 values → v3.1 | 2M | 1M | JAM-MAM4 | JAM-M7 | observed |
|---|---|---|---|---|---|
| net TOA flux [W/m²] | +0.6 → +3.3 | -6.4 → -2.7 | -16.5 → -1.6 | -12.5 → +2.2 | +1.0 (CERES-EBAF) |
| SW CRE [W/m²] | -49.4 → -46.4 | -47.8 → -42.9 | -64.5 → -48.7 | -63.6 → -48.0 | -45.7 (CERES-EBAF) |
| LW CRE [W/m²] | 27.4 → 26.9 | 19.2 → 18.1 | 28.3 → 26.8 | 30.9 → 28.0 | 27.9 (CERES-EBAF) |
| cloud cover | 0.68 → 0.65 | 0.60 → 0.57 | 0.69 → 0.62 | 0.75 → 0.70 | 0.63 (ESA-CCI) |
| liquid water path [g/m²] | 43 → 39 | 70 → 59 | 100 → 48 | 99 → 54 | 36 (ESA-CCI, ocean) |
| precipitation [mm/day] | 2.86 → 2.93 | 2.90 → 3.00 | 2.84 → 2.87 | 2.90 → 2.86 | 3.07 (GPCP) |
| AOD, 550 nm (v3.1) | | | 0.132 | 0.132 | 0.145 (ESA-CCI, 75 % coverage) |
| loss on the fit's windows of the year (at the fitted point) | 29.4 (28.4) | | 78.5 (62.7) | 155.7 (174.5) | |

"v3.0 values" is the first 365 days of each host's warm-state run, the v3.0
defaults on the v3.1 tree; cloud cover is the fit's field, the cover the
radiation sees. The M7 year's fitted point is the `ccraut` 13 window pair.

Each fitted host's annual net TOA flux is within 2.6 W/m² of CERES (the
unfitted 1M, 3.7), where the JAM hosts were 13.5-17.5 W/m² below it with the v3.0
values. The 2M flux moved away from CERES while its SW CRE moved toward it,
because its fit scores the cloud pattern and the TOA gate binds only beyond 10
W/m². The JAM-MAM4 year scores 78.5 against 62.7 at the fitted point: its July
matches (34.0 and 33.4), and its January is a dusty one (dust AOD 0.042
against 0.013 observed), the January dust noise that set the 30 % floor.
JAM-MAM4's dust burden and emission sit on AeroCom's (37.3 mg/m², 1630 Tg/yr;
37.6 and 1640) with a lifetime of 4.2 d, and M7's below them (27.8, 1340); the
sea-salt burden is 1.5 times AeroCom's mean on JAM-MAM4 (22.3 mg/m², which the
burden target's 54 % error allows) and 0.9 times on M7 (13.1). M7 holds the
most liquid water of the fitted hosts (54 g/m²): its own `ccraut` bought CERES
with slower rain-out.

**What the refit leaves.** JAM-MAM4's clouds are brighter than M7's at the same
cloud levers, which is what pinned the shared `ccraut` to its bound and gave M7
its own: the MAM4 population activates more droplets, 174 cm⁻³ at 900 hPa in
its year against M7's 115 although M7's slower autoconversion depletes its
droplets less (#1184). At the joint fit's starting point, ACSM sulphate read
with emissions of the observations' years (2016-22) was about twice observed
at SGP in July and 1.4-1.8 times at ENA on both hosts, and organics were 3-4
times low on M7 (no SOA from VOCs) and 2.8 times high on MAM4 at SGP in July.

## The structural refit

The v3.1 refit was fitted before four structural changes to the T63 ECHAM
hosts: the SLIM land ({doc}`../science/surface`, "The SLIM land"), the
free-convection exchange over open water and the ocean roughness constant
(#1147), the prognostic sea-ice surface temperature, and gridpoint humidity on
the semi-Lagrangian core (#954). On the JAM-M7 host they move the climate the
refit's values were fitted on: the year at the v3.1 values on the structural
tree has a net TOA flux of +2.1 W/m², a SW CRE of -57.6 W/m² and an LW CRE of
33.2 (CERES +1.0, -45.7, 27.9), a liquid water path of 70 g/m², a dust burden
of 85 mg/m² (the release band's ceiling is 60; SLIM's roughness raises the
Saharan 10 m wind by about a fifth and its bucket-based dust gates double the
emission) and an AOD of 0.25 against 0.145. The M7 host, the configuration the
calibration is for, was refitted on that tree; the 2M, 1M and JAM-MAM4 presets
keep the v3.1 refit's values and are not refitted for the structural changes,
with one exception, JAM-MAM4's dust threshold scale (below).

**Convection first.** A first refit on the structural tree (fit4: 14 levers,
the 13 below and `cprcon`, four windows, three accepted steps, 262 → 99)
passed every health gate and left a net TOA flux of +7.4 W/m², all of it a
clear-sky OLR deficit (261 against 268 W/m²; the CERES clear-sky product the
monitor carries is the cloud-free-sky `clr_c`, which reads about 2 W/m² above
the total-sky-weighted `clr_t`, jcm-monitor#7). The water-vapour budget of the
tropical 150-400 hPa layer put the deficit on convective detrainment: at
ECHAM6's `cprcon` 2.5e-4 the updraft converts 3-4 % of its condensate per
layer, carries about 10 mg/kg of ice to 250 hPa and detrains it, the 2M scheme
sublimates most of it on arrival, and the layer ends 1.4-1.5 times ERA5 in
specific humidity and 1-1.5 K warm. ECHAM-HAM sets a different pair for this
host's own pairing (`mo_echam_conv_constants.f90` l.140-171: prognostic
droplet number, T63 L47, Abdul-Razzak & Ghan activation): `cprcon` 9e-4,
`entrpen` 2e-4. A 30-day January A/B against a 1 ppm gravity twin moved the
layer's humidity by -18 % (twin 0.3 %), clear-sky OLR by +0.9 W/m² (0.1) and
net TOA by -2.6; the year at the fit4 centre with the pair (conf2) passes
every gate, brings the layer to 0.8-1.1 times ERA5, and lowers net TOA to +5.6
W/m² while shifting the aerosol (dust burden 45 → 33 mg/m², sulphate 6.8 →
6.1), so the pair became the preset's convection ({doc}`../science/convection`)
and every lever was refitted around it. The pair cools the layer 1.5-2.3 K
below ERA5 and leaves its relative humidity over ice 0.10-0.14 high; the cold
point above it is #1196.

**Method.** The v3.1 refit's Gauss-Newton driver with four 30-day windows
instead of two (January, April, July and October, the first five days
discarded), the same loss, noise model and bounds, and net TOA as a target:
the TOA gate's dead band is 1 W/m² and its scale 1 W/m² (`--toa-gate-limit 1
--toa-gate-scale 1`), so a window's net TOA within 1 W/m² of CERES costs
nothing and each W/m² beyond is one standard error, where the v3.1 refit's
gate bound only beyond 10. Thirteen levers, fitted jointly: the five cover
fields, `ccraut`, HAM's updraft floor `w_sigma_min`, the dust threshold,
sea-salt, wet-removal and DMS flux scales, and SLIM's evaporative-resistance
and bucket-depth scales.

The fit ran in two passes, because a year started on the pre-SLIM warm state
is not a year on an equilibrated land: SLIM seeds its buckets from the forcing
and they take most of the year to settle, and the year at the first pass's
centre carries a dust burden of 16 mg/m² from that start and 32 from its own
end state. The first pass took its windows from the conf2 year (January from
its end state, the others from its day 90, 180 and 270 states), started at
fit4's centre and accepted one step, 140.1 → 119.3, in 34 arms. The second
took them the same way from the year at the first pass's centre on the
equilibrated land (conf3b), started at that centre with the dust scale at
fit4's 1.08, and accepted two steps, 132.5 → 131.1 → 125.9 (January 33.4 →
31.1, April 34.5 → 32.9, July 32.2 → 33.0, October 32.3 → 28.9); a third
Jacobian and two damped trial batches were no better (132.0-138.5), 54 arms.
By term the second pass gains on net TOA (8.1 → 6.0 of the loss), dust AOD
(8.7 → 6.6), cover (26.9 → 25.4) and the two cloud radiative effects (34.0 →
32.5), and pays on total AOD (30.4 → 31.3). `nex` ends at 1.02, in effect on
its lower bound of 1.0, as the prescribed-droplet set's does (1.01); no other
lever is on a bound, the nearest being `w_sigma_min` (0.050 in 0.03-0.5) and
the DMS flux scale (1.15 in 0.5-1.25).

| default, JAM-M7 | v3.1 refit | structural refit |
|---|---|---|
| cover `crt`, `crs`, `nex`, `csatsc`, `cinv` | 0.727, 0.930, 1.14, 0.848, 0.265 (the shared JAM set) | 0.780, 0.915, 1.02, 0.816, 0.173 (`clouds:` in the preset) |
| `ccraut` | 13 | 19.8 |
| `w_sigma_min` | 0.0552 | 0.0499 |
| dust threshold scale | 0.983 | 1.16 |
| sea-salt scale | 2.0 (lower bound) | 1.85 |
| wet-removal scale | 1.10 | 1.59 |
| DMS flux scale | 1 | 1.15 |
| SLIM `evap_res_scale`, `bucket_depth_scale` | 1, 1 | 1.01, 1.18 |
| `cprcon`, `entrpen` | 2.5e-4, 1e-4 (ECHAM6) | 9e-4, 2e-4 (ECHAM-HAM) |

The preset carries the centre's values unrounded, so that it builds the
parameter record of the confirmation year leaf by leaf; the table rounds them.
The cover set is the M7 preset's own: `JCM_CALIBRATED_COVER_T63_JAM` keeps the
v3.1 refit's values for JAM-MAM4.

**Confirmation year.** 365 days from the end state of conf3b with exactly the
shipped parameters (conf4), scored with `tools/release_validation/health.py`
and on the monitor against the control year at the v3.1 values (ctl4) and the
year at the first pass's centre on the same land (conf3b):

| annual global mean | observed | v3.1 values (ctl4) | first pass (conf3b) | shipped (conf4) |
|---|---|---|---|---|
| net TOA flux [W/m²] | +1.0 (CERES-EBAF) | +2.1 | +4.0 | +3.4 |
| OLR [W/m²] | 240.4 | 227.6 | 234.3 | 234.3 |
| reflected SW [W/m²] | 99.0 | 110.6 | 102.1 | 102.6 |
| SW CRE [W/m²] | -45.7 | -57.6 | -50.6 | -51.1 |
| LW CRE [W/m²] | 27.9 | 33.2 | 27.2 | 27.3 |
| cloud cover, optical depth above the imager's threshold | 0.632 (ESA-CCI) | 0.602 | 0.555 | 0.558 |
| liquid water path [g/m²] | 36 (ESA-CCI, ocean) | 70 | 62 | 63 |
| ice water path [g/m²] | 53.5 | 47.9 | 44.7 | 44.3 |
| precipitation [mm/day] | 3.07 (GPCP) | 2.65 | 2.79 | 2.79 |
| precipitable water [kg/m²] | 24.5 | 26.3 | 25.4 | 25.5 |
| AOD, 550 nm, on the retrieval's coverage | 0.145 (ESA-CCI, 75 %) | 0.248 | 0.162 | 0.161 |
| dust AOD, 550 nm, same coverage | 0.021 | 0.080 | 0.029 | 0.019 |
| dust burden [mg/m²] | release band to 60 | 83.8 | 31.5 | 21.6 |
| dust emission [Tg/yr] | 1124, 1221 (HAM2.3) | 2843 | 1237 | 864 |
| sulphate, sea-salt burden [mg/m²] | | 7.1, 14.1 | 6.1, 10.7 | 6.2, 12.3 |
| droplet number at 900 hPa [cm⁻³] | | 123 | 117 | 121 |
| release health gates | | dust burden and emission fail | all pass | all pass |

Against the v3.1 values on the same tree the shipped preset moves the SW CRE
from -57.6 to -51.1 W/m², the LW CRE from 33.2 to 27.3, the OLR from 227.6 to
234.3, the AOD from 0.248 to 0.161 and the dust burden and emission from 84
mg/m² and 2843 Tg/yr, outside both release bands, to 22 and 864. Against the
first pass the second moves the net TOA flux from +4.0 to +3.4 W/m² and the
dust AOD from 0.029 to 0.019 (observed 0.021), and gives back 0.5 W/m² of SW
CRE and 1 g/m² of liquid water path. The sea-salt burden rises from 10.7 to
12.3 mg/m² with its scale (1.62 to 1.85); the other cloud and water rows move
by 1 % or less, in keeping with a fit that gained 5 % of its loss.

A single year's dust is set by a few events, so the two dust columns differ by
more than the levers moved them. conf3b's February carries 108 mg/m² and 35 %
of its year's emission, conf4's largest month is June at 55 mg/m², and without
its largest month each year carries 25 and 18.5 mg/m². The release burden-trend
gate reads -0.0028 per day in conf4 against its limit of 0.003 for the same
reason, a June maximum followed by the autumn minimum: dust has a lifetime of
4.7 days, and the soil wetness its emission gate reads has the same seasonal
cycle in both years and differs by 0.015 between them.

**What the structural refit leaves.** The net TOA flux is +3.4 W/m² against CERES' +1.0. It
is made of an OLR 6 W/m² low and a reflected shortwave 3.6 W/m² high: the
clear-sky OLR is 261.6 W/m² against the 268 of CERES' cloud-free-sky product
(about 266 on the total-sky-weighted basis, jcm-monitor#7), and the clouds are
too few and too bright (cover 0.56 against 0.63, liquid water path 63 g/m²
against 36, SW CRE 5.4 W/m² too strong), with `nex` on its bound, so the cover
levers have no room left to trade one for the other. Precipitation is 2.79
mm/day against 3.07 and the ice water path 44 g/m² against 53.5. The AOD is
0.161 against 0.145 with the dust AOD at the observed value, so the excess is
in the other species. The dust emission of a single year ranges over 864-1237
Tg/yr at nearly the same levers, around HAM2.3's 1124-1221.

**JAM-MAM4's dust threshold.** On the SLIM land an equilibrated
`echam-jam-t63-l47` year at the v3.1 refit's dust threshold scale, 0.720,
fails both dust gates: it emits 2703 Tg/yr and carries 98 mg/m² (the bands
end at 2600 and 60). The host is not refitted; its one changed default is
`NDUSCALE_JCM_T63_SCALE` = 0.85, read off two equilibrated annual years
rather than fitted, at which the release years emit 1614 Tg/yr with 55.5
mg/m² at T63 L47 and 1019 Tg/yr with 32.7 mg/m² at T63 L95 and pass every
gate ({doc}`../science/aerosol`, the dust emission entry). The L47 burden
stays 1.5 times AeroCom's at AeroCom's emission, the host's dust lifetime on
this tree being 6.1 d; that, and the host's AOD of 0.19 against 0.145, are
what a refit of JAM-MAM4 on the structural tree would address.

**The hosts not refitted.** The 365-day years of the other release members on
the structural tree, each at its v3.1 values (JAM-MAM4 with the dust scale
above), pass every release health gate. The values are those of
`tools/release_validation/health.py` (cover is the imager-detectable McICA
cover):

| member | net TOA [W/m²] | precipitation [mm/day] | cover | AOD |
|---|---|---|---|---|
| `echam-2m-t63` | +4.1 | 2.74 | 0.59 | 0.038 |
| `echam-2m-t106` | +5.8 | 2.95 | 0.57 | 0.037 |
| `echam-1m-t63` | -2.1 | 2.80 | 0.53 | 0.038 |
| `echam-1m-t106` | -0.6 | 3.00 | 0.50 | 0.037 |
| `echam-jam-t63-l47` | -1.8 | 2.64 | 0.58 | 0.190 |
| `echam-jam-t63-l95` | -1.9 | 2.64 | 0.57 | 0.167 |

The T106 members run the prescribed-moisture land (their presets select it),
so theirs is the response to the surface-exchange, sea-ice and humidity
changes alone.

The four non-JAM members' years are without the MACv2 natural aerosol
background that their packages compose by default. With it the net TOA is
about 1 W/m² lower than the table's (30-day January A/Bs at T63: -1.4 and
-1.3 W/m² in days 5-10, -1.0 and -0.8 over days 5-30, for the 1M and 2M), and
the cloud values are kept ({doc}`../science/aerosol`, "MACv2 natural aerosol
background"). The gate's AOD for these members is `macsp.od550aer`, the total
column: with the background it is 0.128 in the annual mean (the plumes' 0.038
of the table plus the background's 0.090).

## Levers and stages

| lever | hosts | range (times the default) |
|---|---|---|
| Tiedtke `entrpen`, `cprcon`, `tau` | all | 0.5-3, 0.5-2, 0.5-2 |
| `ccraut`, `ccsaut` (`ccsacl` on the 1M) | 1M, 2M, JAM (`ccsaut` only) | 0.5-2 |
| dust threshold scale | JAM | 0.5-2 of 0.5 (absolute 0.25-1); Stage 2c: absolute 0.2-0.6, and 0.3-1.0 on the liquid-cloud store |
| sea-salt scale | JAM | 0.5-2; Stage 2c: 1-4, and 2-8 on the liquid-cloud store |
| DMS flux scale | JAM | 0.5-1.25 |
| wet-removal scale: one lever over the stratiform in-cloud scale, the below-cloud scale and the convective in-plume scavenging scale together | JAM | 0.5-2 |

`cevapcu` is not a lever: it was inert in the trees of the early sweeps, and
once made live it was left out of the lever sets. Radiation, the land tile and
the surface emissivity are not levers of this retune, and neither are the
Sundqvist cloud-fraction parameters in Stages 1 to 3: ECHAM's per-truncation
values are fidelity, not tuning. The Sundqvist parameters are the levers of
Stage 2b, which has its own section below.

1. **Stage 1.** A 40-arm Sobol design over every lever of a host, 14-day arms
   scored on days 4-14, January and July. Output: a regression of each loss term
   and each physical response on the levers (standardised effects), the dropped
   levers, and a first optimum.
2. **Stage 2.** A 25-arm Gaussian-process expected-improvement search, 30-day
   arms, over the surviving levers of a host. On the JAM host the four aerosol
   levers only, with the convection and cloud levers frozen at their defaults:
   the loss on that host is dominated by the AOD terms, so the cloud levers are
   weakly constrained there (standardised effect on the loss 0.05-0.54 against
   3.21 for the dust scale in Stage 1), and the same cloud scheme is swept
   without aerosol on the 2M host.
3. **Stage 3.** A 365-day year, from the fixed-tree January state, of the
   selected configuration and of the control, scored on the Stage-2 windows of
   the year output and against the release gates.

Stage 2b is Stage 2 on the 2M host with the five Sundqvist cover parameters as
the only levers, and its own Stage-3 years. Stage 2c is Stage 2 on the JAM host
with the dust and sea-salt scales as the only levers and the Stage-2b cover set
held fixed. It was run twice: once on the cloud-borne aerosol store that
activated aerosol under any cloud (its Stage-3 year is `jam_cloud_ss4`), and
again on the store that holds aerosol in liquid cloud only, which is the shipped
one; its Stage-3 year, `fix1068_year_d`, was the v3.0 release configuration.

The sweeps and years reported here ran on dev 519f18e8, which carries the
semi-Lagrangian specific-humidity conservation fix (cubic vertical
interpolation and a mass fixer: without it the dynamics created about
0.23 mm/day of water and lost about 11 W/m² of energy), the wet-removal door
and the live `cevapcu`. Sweeps made on the earlier tree were not carried over:
the control year's net TOA flux is +6.3 W/m² on the fixed tree against +11.6 on
the earlier one, and the controls' losses changed by -123 (JAM), -23 (2M) and
+38 (1M). Two kinds of evidence below come from the earlier tree and are marked
as such: the 1M's Stage 2, and the structural review of the sweep arms
(regional dust AOD, the liquid fraction against temperature, the sulphur
budget), which was made on earlier-tree sweeps and not repeated on the fixed
tree.

## The JAM host

**Stage 1** (8 levers, 40 arms; control loss 481.8, best arm 280.4, -41.8 %).
Standardised effect on the loss across each lever's range:

| dust scale | sea-salt scale | `entrpen` | wet removal | `cprcon` | `tau` | `ccsaut` | DMS |
|---|---|---|---|---|---|---|---|
| +3.21 | -1.36 | +0.54 | +0.32 | +0.12 | +0.10 | +0.05 | +0.02 |

The dust scale is the only lever that moves the dust AOD (global standardised
effect -3.2 in both windows, at most 0.3 for any other) and the sea-salt scale
is the largest lever on the total AOD (+2.9 / +2.6 in January / July, against
-1.1 / -2.0 for dust and -1.0 / -0.9 for wet removal). The Stage-1 best
arm is not adopted: it moves `tau` onto its lower bound and `entrpen` to 2.4
times its default, and raises the tropical 99.9th percentile of precipitation to
1.44 times the control's, for a gain the AOD terms (not the cloud terms) supply.

**Stage 2** (4 aerosol levers, 25 arms; control loss 476.8, best observed arm
298.0, -37.5 %). The Gaussian process puts the dust scale sharply (unit-cube
length scale 0.29) and the sea-salt scale loosely (2.3), and the DMS and
wet-removal scales flat (3.0, the bound). Five of the 25 arms are within 3 % of
the best loss, and the surrogate's optimum (predicted loss 302.9, 1.6 % above
the best observed) lies at the same corner of the box as the best observed arm
(dust 0.3779 against 0.3791, sea salt 2, wet removal 0.5, DMS 0.74 against
0.77). That arm has the dust scale
at 0.379095663 (0.758 times the old default), the sea-salt scale on its upper
edge (2), the DMS scale at 0.77 and the wet-removal scale on its lower edge
(0.5).

**Stage 3** years, 365 days, T63 L47, scored on the Stage-2 windows. The loss
is read from the year's 5-day means on those windows; AOD and dust AOD are
12-month means; burdens, lifetimes, sulphate and net TOA flux are the health
statistics over the last 195 days of the record (the settled part); the dust
emission is the mean over all 73 saves (the sea-salt emission likewise: Gauss-Legendre
area weights on the saved `emi_du` and `emi_ss`).

| year | levers | loss on the Stage-2 windows | AOD 550 (obs 0.145) | dust AOD (0.0213) | SO4, ion basis (band 1.95-5.85) | sea-salt burden mg/m² (14.7) | dust burden mg/m² (37.6) | dust emission Tg/yr | net TOA W/m² |
|---|---|---|---|---|---|---|---|---|---|
| `control_prefix` | defaults, earlier tree | 543.6 | 0.057 | 0.0032 | 5.0 | 6.2 | 5.6 | | +11.6 (gate fails) |
| `control_fixed` | defaults | 469.6 | 0.059 | 0.0032 | 5.26 | 6.6 | 5.3 | 563 | +6.3 |
| `jam_b` | dust 0.379, sea salt x2, DMS x0.77, wet removal x0.5 | 304.8 (-35 %) | 0.110 | 0.0100 | 6.4 (out) | 20.8 (42 % over the mean) | 18.7 | 1602 | +5.6 |
| `jam_bw1` | dust 0.379, sea salt x2, DMS x0.77 | 353.0 (-25 %) | 0.086 | 0.0098 | 4.9 | 12.5 | 16.3 | 1667 | +6.1 |
| `jam_amean` | dust 0.45, sea salt x1.96, DMS x0.95, wet removal x1.88 | 407.2 (-13 %) | 0.075 | 0.0050 | 4.6 | 12.0 | 8.5 | 858 | +6.3 |
| `jam_rc` | the Stage-2 aerosol defaults on ECHAM's cover parameters: dust 0.379095663, sea salt x2, every other default | 377.6 (-20 %) | 0.082 | 0.0092 | 5.16 | 13.3 | 15.7 | 1629 | +6.2 |
| `jam_rc_cloud` | `jam_rc` with the Stage-2b cover set (see Stage 2b) | 461.1 (-2 %) | 0.052 | 0.0082 | 4.15 | 9.2 | 14.6 | 1645 | +2.1 (annual +3.2) |
| `jam_cloud_ss4` | the Stage-2b cover set, dust 0.344, sea salt x4, every other default (the first Stage 2c, on the cloud-borne store that activated aerosol under any cloud) | 325.8 (-31 %) | 0.074 | 0.0109 | 4.07 | 16.4 (12 % over the mean) | 20.9 | 2351 | +1.9 (annual +2.7) |

`jam_amean` is the best arm whose two-window mean sulphate lies in the band: an
informational alternative that reaches the band with wet removal at 1.88 times
its default, near the upper bound of its range. `jam_bw1` is the DMS x0.77
neighbour of `jam_rc`: the two differ only in DMS. `jam_rc`, `jam_rc_cloud`,
`jam_bw1`, `jam_b` and `jam_amean` are the evidence for the choice of the
v3.0 release configuration: the cover set with the two aerosol scales fitted
on it (`jam_cloud_ss4`, Stage 2c below). The years of the v3.0 scales, fitted
again on the liquid-cloud store, are in the second Stage-2c section.

**The aerosol-only year `jam_rc`.** It is the Stage-2 aerosol optimum, with DMS
and wet removal returned to their defaults, on ECHAM's cover parameters. It
lowers the loss by 92 against the
control (377.6 against 469.6), 79 % of the 117 that `jam_bw1` gains (353.0),
because DMS at its default gives back a little of the AOD; the annual mean net
TOA flux is
+7.14 W/m² against the control's 7.41 (CERES +0.99), and the 40-save gate value
+6.22. Sulphate stays inside the sanity band, at 5.16 mg SO4/m² against 4.93
with DMS x0.77 and 5.26 for the control (6.175 on the tracer basis, which is
ammonium bisulphate; the band is on the ion basis). The window monitors read
sea salt 14.7 mg/m², dust 16.0 mg/m², sulphate 5.37 (ion basis) and a tropical
99.9th percentile of precipitation at 0.954 of the control's. The cloud and
radiation fields do not move from the control (total cloud cover 0.461 offline,
SW CRE -42.3, LW CRE 25.3, outgoing SW 92.9 W/m², precipitation 2.40 mm/day).
Against the drift limit of 0.002 /day that the health recipe applies, dust
(+0.00018), POA (-0.00184) and sea salt (+0.0002) pass, and BC (+0.00267) and
sulphate (+0.00250) fail; both of those are inside the 0.003 /day limit for
whole-year records, and the budget residual is 0.0005 against 5 %. The
`cloud_cover` gate fails at 0.46 against a band of 0.5-0.9, as it does for the
control.

**Why not `jam_b`.** Its extra AOD is bought with the wet-removal scale on its
lower bound. That raises sulphate above the sanity band (6.4 against 5.85 mg
SO4/m²), the sea-salt burden to 42 % above the AeroCom mean (14.7) and the sea-salt
lifetime from 0.6 to 1.0 d, which is the burden guard working as intended: the
loss does not see burdens, so a lever that moves a burden the loss ignores is
accepted only where the burden stays plausible. `jam_bw1` returns the
wet-removal scale to 1 and keeps the other three aerosol levers at their
Stage-2 optimum; `jam_rc` then returns DMS to its default as well.

**Why DMS stays at its default.** DMS at 0.77 is a weak lever on the loss
(standardised effect +0.02 in Stage 1 and +0.23 in Stage 2, flat in the
surrogate), and
the decision rule for this release is fewer changes, each with a strong
reason. `jam_rc` is `jam_bw1` with DMS returned to its default, and its sulphate
stays in the band.

**The loss constrains the sea-salt scale from below only.** The optimum sat on
the upper bound of [0.5, 2] in Stage 1 (best arm 1.94) and in Stage 2, and on
the upper bound of [1, 4] in the first Stage 2c, where the 13 best of 20 arms
are at 3.996 or above; on the liquid-cloud store, over [2, 8], the loss is flat
in it. The scale acts on the loss through the total AOD, and the AOD deficit is
not a sea-salt deficit (the coarse-mode extinction per unit mass is at the low
end, about 1.7 m²/g), so the loss keeps asking for more sea salt past any
burden the AeroCom models carry. On ECHAM's cover parameters, at 2, the burden
is 13.3 mg/m² (AeroCom median 12.5, mean 14.7) and the emission 4148 Tg/yr; on
the Stage-2b cover set, at 4 (`jam_cloud_ss4`), 16.4 mg/m² and 8475 Tg/yr
(AeroCom median 6280, mean 16 600). The burden does not follow the scale alone,
because the lifetime is shorter on the cover set (0.39 d against 0.65 d in the
window monitors; 0.37 against 0.60 over the last 195 days). The shipped value
is therefore set on the burden, not the loss (the second Stage-2c section).

## The 1M and 2M defaults

Both were swept over the convection and microphysics levers and both are left
unchanged at those levers. (The Sundqvist cover that both read changes in
Stage 2b, below.)

**2M** (`echam-2m-t63`; Tiedtke `entrpen`, `cprcon`, `tau`, `ccraut`,
`ccsaut`). Stage 1: control 135.1, best 126.1 (-6.7 %). Stage 2: control 131.4,
best 116.6 (-11.2 %), with `entrpen`, `tau`, `ccraut` and `ccsaut` all on the
lower bound of 0.5 times the default and `cprcon` at 1.14. In the 30-day windows
of that arm the SW CRE goes from -43.2 / -41.4 to -46.8 / -45.0 W/m² (observed
-50.3 / -44.0), the liquid water path from 33.7 / 37.5 to 41.9 / 46.9 g/m², and
the total cover from 0.562 / 0.566 to 0.565 / 0.571 (observed 0.64 / 0.63):
brighter clouds from more water, not more cloud. Four of five levers on a bound
is a gradient that has not been bracketed, not an optimum. The cloud fraction is
set by the Sundqvist cover, which none of these levers touches, and that is the
case for Stage 2b.

**1M** (`echam-1m-t63`; the same Tiedtke levers, `ccraut`, `ccsaut`,
`ccsacl`). Stage 1 on the fixed tree: control 195.2, best 134.3 (-31.2 %) with
`cprcon` at 0.52 (the bound is 0.5) and `ccraut`, `ccsaut` at 0.61 and 0.64. The gain
is a global brightening: SW CRE from -37.6 / -34.9 to -44.3 / -41.7 W/m²,
cover from 0.503 / 0.489 to 0.524 / 0.517, liquid water path from 49.7 / 57.5
to 60.1 / 71.0 g/m². Every microphysics lever moves toward holding water
longer, which only helps because the control has too few clouds for its water.
Stage 2 ran on the earlier tree and, in the review of its best arm, gave the
same result at larger amplitude: liquid water path 62 / 80 g/m² against an
ESA-CCI 41 / 46 and 160-210 against about 55 in the Northern Hemisphere summer
midlatitudes, with land precipitation 15 % lower. Those figures are emulated
(a regression on the full-output Stage-1 arms, because the Stage-2 output
carries no liquid water path), good to about 30 %.

The loss carries a liquid-water-path term (ocean zonal) as a guard against this
compensation, and the optima still raise the global mean; the defaults stay
ECHAM's.

## Stage 2b: cloud fraction

Stages 1 and 2 showed that the cloud problem of the ECHAM hosts is the cloud
**fraction**, not its brightness: the 2M's radiation cover is 0.58 against 0.63
observed while its liquid water path is already above ESA-CCI, and the
convection and microphysics levers can only trade fraction against brightness
(above). The scheme that sets the fraction is the Sundqvist cover
(`SundqvistCloudFraction`), whose five parameters are ECHAM's own cover-tuning
knobs. They are read by the cover of the 1M, the 2M and the JAM-2M hosts alike.

**Levers.** Absolute ranges, because they are humidity thresholds and an
exponent, not scale factors. ECHAM's T63 row is the control.

| parameter | meaning | ECHAM T63 | swept range | adopted |
|---|---|---|---|---|
| `crt` | critical relative humidity aloft | 0.75 | 0.60-0.90 | **0.679016061** |
| `crs` | critical relative humidity at the surface | 0.975 | 0.90-0.995 | **0.9** (lower bound) |
| `nex` | exponent of the critical-RH profile | 2 | 1-4 | **1.84856084** |
| `csatsc` | stratocumulus saturation factor at an inversion | 0.7 | 0.50-1.00 | **0.948216414** |
| `cinv` | inversion stability threshold, fraction of g/cp | 0.25 | 0.10-0.50 | **0.213005383** |

`csecfrl` and `ccwmin` are not levers: they switch the ice phase and the
condensate threshold, they do not set the cover. ECHAM declares `nex` an
integer; the closure needs none (the profile
`crt + (crs - crt)·exp(1 - (p_s/p)^nex)` has a base of at least 1, so a real
exponent is continuous and differentiable, equals `crs` at the surface and
tends to `crt` aloft), and the sweep treated it as real.

**Sweep.** The 2M host (`echam-2m-t63`), Stage-2 recipe: 25 arms chosen by
Gaussian-process expected improvement, 30-day windows from 2000-12-31 and
2001-06-29 with the first three days skipped, the loss of the other stages
restricted to the fields a 2M host has (cloud cover, SW and LW CRE, liquid water
path, precipitation: 9 terms per window including the TOA gate; no AOD terms;
the clear-sky OLR is a zero-weight monitor). Control loss 130.9 (January 62.1, July 68.9); no arm failed. The
standardised effect on the loss across each range is +2.90 for `crs`, -0.98 for
`cinv`, +0.37 for `nex`, -0.18 for `csatsc` and +0.13 for `crt`; on the global
cover the two critical humidities are the levers (`crt` -3.0 / -2.6 and `crs`
-1.8 / -2.2 in January / July: lower is more cloud).

**The unconstrained optimum is on the edge of the box and is not adopted.** The
best of the 25 arms (loss 93.6, -28.5 %) and the surrogate's posterior-mean
optimum (predicted 93.3) sit at the same corner: `crs` 0.9 on its lower bound,
`nex` 3.96 (surrogate: 4) against an upper bound of 4, `cinv` 0.5 on its upper
bound (with `crt` 0.80 / 0.81 and `csatsc` 0.60 / 0.55 for the arm / the
surrogate). Four arms, the best included, lie within 3 % of that loss, all near
the same corner, and an optimum on a bound is where the search ran out of room,
not a value the data have located. The release rule is the one that
left the convection and microphysics defaults alone: a value on the edge of its
box is not adopted as a default. The adopted set is arm 9, the best of the
sweep's first 13 arms. Every one of the 25 arms with a lower loss has at least
two parameters within 5 % of their range of a bound; arm 9 has one (`crs`), so it
is the best arm that is interior in `crt`, `nex`, `csatsc` and `cinv` (arm 4,
loss 102.0, is interior in all five and within 0.2 of arm 9's loss; the
confirmation year was run on arm 9 and arm 4 has none):

| window mean (30 days) | observed | control | adopted | corner optimum |
|---|---|---|---|---|
| loss (January / July) | | 62.1 / 68.9 | 41.6 / 60.2 (101.8, -22.2 %) | 40.9 / 52.7 (93.6, -28.5 %) |
| total cover, radiation definition, January / July | 0.64 / 0.63 | 0.56 / 0.57 | 0.62 / 0.64 | 0.60 / 0.63 |
| SW CRE, W/m², January / July | -50.3 / -44.0 | -43.5 / -41.6 | -49.2 / -47.7 | -46.9 / -45.6 |
| LW CRE, W/m², January / July | 27.8 / 27.7 | 24.4 / 27.1 | 26.1 / 29.1 | 23.9 / 26.9 |
| liquid water path, g/m², January / July | | 34.1 / 37.7 | 41.4 / 47.1 | 39.1 / 44.4 |
| net TOA flux minus CERES, W/m², January / July | | 9.0 / 9.4 | 5.0 / 5.2 | 5.3 / 5.3 |

The sweep locates `crs`, `crt` and `nex` best (surrogate length scales 0.88,
0.77 and 0.98 of the unit cube) and `csatsc` and `cinv` weakly (length scales at
their bound of 3, standardised effects -0.18 and -0.98), so the adopted values of
those two are an arm's, not located optima; the adopted `csatsc` of 0.948 sits
close to 1, where the inversion enhancement vanishes.

The monitors do not move: the precipitation bias is -0.72 / -0.65 mm/day
against -0.71 / -0.67 for the control, the clear-sky OLR bias -7.6 / -9.2 W/m²
against -7.6 / -9.2, and the tropical 99.9th percentile of precipitation is
1.03 times the control's.

**One edge remains in the adopted set.** `crs` sits on its lower
bound of 0.90, below every value ECHAM6.3 uses (0.95 at T31 to 0.994 at T127),
so the data say it should be at least this low and do not locate it. Ranges below
0.90 were not run.

**Stage 3 years** (365 days, 2M host, T63 L47, from the fixed-tree January
state; annual means against the jcm-monitor climatologies; the loss is read on
the Stage-2 windows of the year output):

| year | cover parameters | gates | loss (control 131.9) | cover: gate / radiation (obs 0.63) | net TOA W/m² (CERES +1.0) | SW CRE (-45.7) | LW CRE (27.9) | reflected SW (99.0) | LWP g/m² (36.4) | precipitation mm/day (3.07) | p99.9 / control |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `2m_control` | ECHAM T63 | `cloud_cover` fails | 131.9 | 0.46 / 0.58 | +9.8 | -42.3 | 26.1 | 90.8 | 42.1 | 2.38 | 1.00 |
| **`2m_cloudi`** | **adopted** | all pass | **100.3 (-24 %)** | **0.51 / 0.65** | **+5.6** | **-48.3** | **28.2** | **96.9** | **49.6** | **2.40** | **0.97** |
| `2m_cloud` | corner optimum | all pass | 93.0 (-29 %) | 0.50 / 0.64 | +6.1 | -45.9 | 26.0 | 94.5 | 47.3 | 2.42 | 0.97 |
| `2m_a` | ECHAM T63 cover; the Stage-2 convection and microphysics corner, not adopted | `cloud_cover` fails | 113.0 | 0.46 / 0.59 | +8.1 | -45.6 | 27.8 | 94.1 | 51.3 | 2.38 | 0.88 |
| `1m_control_fixed` | ECHAM T63, **1M host** | `cloud_cover` fails | not run (no Stage-2 target cache for the 1M) | 0.42 / 0.52 | +5.8 (gate +4.2) | -35.5 | 14.9 | 84.2 | 61 | 2.45 | not computed |
| `1m_cloud` | adopted, **1M host** | `cloud_cover` fails (0.48); the rest pass | not run | 0.48 / 0.60 | -2.7 (gate -4.0) | -45.8 | 16.9 | 94.7 | 82 | 2.47 | not computed |
| `jam_rc_cloud` | the Stage-2 aerosol defaults (`jam_rc`) plus the adopted cover set, **JAM host** (own loss: control 469.6, `jam_rc` 377.6) | `cloud_cover` passes; BC and SO4 drift fail | 461.1 | 0.52 / 0.65 | +3.2 (`jam_rc` +7.1) | -49.0 | 27.3 | 98.6 | 57.1 (`jam_rc` 48.4) | 2.42 | 0.98 |

The adopted set raises the radiation cover by 0.07 and the cover the gate
measures from 0.46 to 0.51 (the gate's floor is 0.5, so it passes by 0.01; see
{doc}`cloud_cover_gate` for the two definitions), halves the TOA bias (+9.8 to
+5.6 W/m², CERES +1.0), brings the reflected SW to within 2.1 W/m² of CERES and
the LW CRE to within 0.3 W/m². What it costs: the SW CRE is 2.6 W/m² too strong
(-48.3 against -45.7, from 3.5 too weak), the liquid water path rises by 7.5 g/m²
over a control that is already above ESA-CCI, the near-surface temperature falls
by 0.2 K, and the all-sky OLR bias grows from -6.7 to -8.7 W/m² because the LW
CRE rises onto its observation while the clear-sky OLR, which is 7.5 to 9.5 W/m²
low (January / July) on every host, does not move. The corner optimum is the better fit by the
loss (93.0 against 100.3) and has the better SW CRE (-45.9) but a LW CRE 1.9
W/m² low, and its cover passes the gate by 0.003; it is not adopted because its
parameters sit on three bounds.

**What did not change:** precipitation (-0.67 mm/day against -0.69 for the
control), the clear-sky OLR bias (-7.5 / -9.2 W/m² against -7.6 / -9.2 in the
January / July windows), the tropical precipitation extremes (the 99.9th
percentile of 5-day means is 0.97 times the control's), and every convection
and microphysics default, which stay ECHAM's. The `jam_rc_cloud` row is the
JAM host and is discussed below.

**On the 1M host the set is a net gain with a larger liquid-water-path
overshoot.** `1m_cloud` is the 1M host (`echam-1m-t63`, from the fixed-tree
January state) with the adopted set applied through the Sundqvist term's parameters,
against `1m_control_fixed`. The cover rises by 0.06-0.08 on both definitions
(offline 0.42 to 0.48, radiation 0.52 to 0.60; observed 0.63), the SW CRE goes
from -35.5 to -45.8 W/m² (observed -45.7) and the reflected SW from 84.2 to 94.7
(99.0), the annual TOA bias changes sign and keeps its size (+5.8 to -2.7,
CERES +1.0; the gate statistic +4.2 to -4.0, inside the +-10 gate), and
precipitation does not move (2.45 to 2.47; observed 3.07). The cost is the liquid
water path, 61 to 82 g/m² (36 observed), the same brighter-not-more compensation
as on the 2M. The LW CRE rises only from 14.9 to 16.9 W/m² (27.9) because the
1M's ice is thin (22 to 24 g/m² against 54 observed), which is a microphysics
matter the cover does not reach. The offline `cloud_cover` gate still fails at
0.48: this tree writes no online cloud cover, and on the 2M the online value lies
between the offline overlap and the radiation cover, so the release gate on the
online field is expected to pass on the 1M too, to be confirmed by the
release-candidate year. There is no Stage-2 window loss for the 1M (its target
cache was never built); the annual means are the evidence.

**Part of the added cover is near-surface cloud, which the sweep's loss does not
see.** In 14 five-day means of the 2M years spaced 20 days apart over days
100-360 (area-weighted; the lowest model level selected by its coordinate,
`pressure_full / surface_pressure` = 0.996), the mean cloud fraction at the
lowest model level is 0.098 for `2m_control` and 0.172 for `2m_cloudi`
(0.158 for `2m_cloud`); at the second level 0.057 and 0.114; the area where the
lowest-level cover exceeds 0.5 doubles, from 5.8 % to 11.7 %. About half of the
change in the sum of the level-mean cloud fractions (0.21 of 0.45) lies in the
lowest five levels (sigma above 0.89), and the lowest-level cover rises in every
latitude band (tropics 0.02 to 0.07, mid-latitudes 0.15-0.18 to 0.23-0.29,
poles 0.18-0.26 to 0.26-0.34). The cause is the surface critical humidity: `crs`
0.9 against ECHAM's 0.975 lets a layer at a relative humidity between the two
carry cover. In the RCE testbed the lowest-level time-mean cover is 0.275
(ECHAM's constants: below 0.01) and the precipitation-to-evaporation ratio 0.926
(pinned above 0.93; {doc}`rce_testbed`). The loss of the sweep has no term on the
vertical placement of cloud, so this is not a quantity the calibration weighed.

**The set does not transfer cleanly to the JAM-2M host with the Stage-2 aerosol
scales.** `jam_rc_cloud` is the JAM-2M host with the Stage-2 aerosol defaults
(dust 0.379095663, sea salt x2) and the adopted cover set (365 days, from the
fixed January state), against `jam_rc`, the same host with those aerosol
defaults and ECHAM's cover parameters. On the 2M host the set passes
every gate and takes 4 W/m² off the TOA bias at the price of 7.5 g/m² of liquid
water path. On the JAM-2M host, whose droplet number comes from the interactive
aerosol, it over-brightens, and the extra cloud strips the aerosol the two Stage-2
scales were fitted to deliver:

| JAM host | window loss (control 469.6) | cover: gate / radiation (obs 0.63) | net TOA W/m² (CERES +1.0) | SW CRE (-45.7) | LW CRE (27.9) | reflected SW (99.0) | LWP g/m² (36.4) | AOD 550 (0.145) | sea-salt burden mg/m² | sea-salt lifetime d | SO4 AeroCom basis |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `control_fixed` | 469.6 (January 164.4, July 305.2) | 0.46 / 0.58 | +7.4 | -42.8 | 25.5 | 92.6 | 48.8 | 0.059 | 6.6 | 0.67 | 5.26 |
| `jam_rc` | 377.6 (136.5, 241.1) | 0.46 / 0.59 | +7.1 | -42.3 | 25.3 | 92.9 | 48.4 | 0.082 | 13.3 | 0.65 | 5.16 |
| `jam_rc_cloud` | **461.1** (130.4, 330.7) | 0.52 / 0.65 | +3.2 | -49.0 | 27.3 | 98.6 | 57.1 | 0.052 | 9.2 | 0.40 | 4.15 |

The cover gate passes (0.52 on the offline overlap, 0.65 as the radiation sees
it), the annual TOA flux falls by 4 W/m² and the reflected SW and the LW CRE sit
on CERES, but the SW CRE is 3.3 W/m² too strong, the liquid water path is 23 g/m²
above ESA-CCI (8.7 above `jam_rc`), and the larger cloud fraction increases wet
removal: the sea-salt burden falls from 13.3 to 9.2 mg/m² (lifetime 0.65 to
0.40 d), the total AOD from 0.082 to 0.052 (below the control's 0.059) and the
dust burden from 15.7 to 14.6 mg/m²; sulphate stays in the band. The loss of the
eight-target recipe is therefore worse than the aerosol-only configuration's:
461.1 against 377.6, with January better (130.4 against 136.5) and July much
worse (330.7 against 241.1; the July AOD bias term alone rises by 40). The drifts
of the record are +0.0032 /day for black carbon and +0.0026 /day for sulphate:
both fail the 0.002 /day limit of the documented recipe, and black carbon is also
above the 0.003 /day limit for whole-year records, while dust and POA pass; the
annual dust emission over the 73 saves is 1645 Tg/yr (the 200-day window of the
40-save recipe does not score it).

The cover set is tuned on a host whose droplet number is prescribed, and the
Stage-2 aerosol scales (dust threshold, sea-salt) were fitted on ECHAM's cover,
so the combination is a different configuration from either calibration. Stage
2c, below, re-fits the two aerosol scales on the cover set; the cover parameters
themselves were not re-fitted on the JAM host, so the v3.0 release
configuration was not a joint cloud-and-aerosol calibration.

## Stage 2c: the aerosol scales on the cover set

The Stage-2b cover set raises the cloud fraction, and on the JAM-2M host that
raises wet removal too: with the Stage-2 aerosol scales the sea-salt burden falls
from 13.3 to 9.2 mg/m² and the total AOD from 0.082 to 0.052 (`jam_rc_cloud`,
above). The two scales that act on the AOD, the dust threshold scale and the
sea-salt scale, are therefore fitted again with the cover set in place. The cover
parameters, the DMS and wet-removal scales and every convection and microphysics
field are held where they are.

This first Stage 2c ran on the cloud-borne aerosol store that activated aerosol
under any cloud, including ice cloud; the shipped store holds aerosol in liquid
cloud only ({doc}`jam_cloud_borne_ice_phase`), and the scales were fitted again
on it (the next section). The sweep, its result and its year are kept here
because they are the evidence that the cover set and the aerosol scales have to
be fitted together, and the comparison that the second sweep is read against.

**Sweep.** The JAM host (`echam-jam-t63-l47`), Stage-2 recipe, on the same tree
as Stage 2b: the control and 19 Gaussian-process expected-improvement arms, 30-day
windows from 2000-12-31 and 2001-06-29 with the first three days skipped, and the
same eight-target loss and monitors as the other JAM stages. The levers are the
dust threshold scale over 0.2-0.6 (absolute; the default of the sweeps is 0.5) and
the sea-salt scale over 1-4. The sea-salt range extends the earlier stages' upper
edge (2) by a factor of two: the Stage-2 optimum sat on that edge, and with the
cover set the sea-salt lifetime is shorter (0.40 d against 0.65 d, `jam_rc_cloud`
against `jam_rc`).

**Result.** The control (the cover set with dust 0.5 and sea salt 1) has loss 557.0
(January 194.0, July 363.0). The best arm, `arm-a9442ab888d2` (dust 0.343962,
sea salt 4), has 326.1 (120.7 and 205.5, -41 %). The 13 best arms, with losses
from 326 to 346, all have the sea-salt scale at 3.996 or above; the five best have
the dust scale in 0.340-0.353. The standardised effect of each lever on the loss
across its range is -1.88 for the sea-salt scale and -0.19 for the dust scale: the
sea-salt scale lowers the loss across its range and the optimum ends on the bound,
and the dust scale's near-zero net effect sits on top of large terms of opposite
sign (+6.0 on the July dust-AOD bias, -4.3 on the January dust-AOD zonal term),
which is what an interior optimum looks like. In the best arm's
windows (January / July; observed in brackets) the AOD is 0.083 / 0.074 (0.123 /
0.149) and the dust AOD 0.0104 / 0.0087 (0.0126 / 0.028); the SW CRE is
-50.2 / -48.7 (-50.3 / -44.0), the LW CRE 25.4 / 28.5 (27.8 / 27.7), the radiation
cover 0.62 / 0.64 (0.64 / 0.63) and the liquid water path 48.7 / 54.6 g/m²; the
monitors read sulphate 4.8 mg SO4/m² (ion basis), sea salt 18.1 mg/m², dust
19.6 mg/m², a sea-salt lifetime of 0.38 d and a dust lifetime of 1.4 d, and the
tropical 99.9th percentile of precipitation is 1.01 times the control's.

**The confirmation year, `jam_cloud_ss4`** (365 days, from the fixed-tree January
state, on the recipe of the other years; the cover set, dust 0.344 and sea salt 4):

| year | window loss (control 469.6) | cover: gate / radiation (obs 0.63) | net TOA W/m² (CERES +1.0): gate / annual | SW CRE (-45.7) | LW CRE (27.9) | reflected SW (99.0) | LWP g/m² (36.4) | AOD 550 (0.145) | dust AOD (0.0213) | sea-salt burden mg/m² (14.7) and lifetime d | drifts failing 0.002 /day |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `control_fixed` | 469.6 | 0.46 / 0.58 | +6.3 / +7.4 | -42.8 | 25.5 | 92.6 | 48.8 | 0.059 | 0.0032 | 6.6, 0.67 | dust, POA |
| `jam_rc` (Stage-2 scales, ECHAM cover) | 377.6 | 0.46 / 0.59 | +6.2 / +7.1 | -42.3 | 25.3 | 92.9 | 48.4 | 0.082 | 0.0092 | 13.3, 0.65 | BC, SO4 |
| `jam_rc_cloud` (Stage-2 scales, cover set) | 461.1 | 0.52 / 0.65 | +2.1 / +3.2 | -49.0 | 27.3 | 98.6 | 57.1 | 0.052 | 0.0082 | 9.2, 0.40 | BC, SO4 |
| **`jam_cloud_ss4`** (Stage-2c scales, cover set) | **325.8 (-31 %)** | **0.52 / 0.65** | **+1.9 / +2.7** | **-48.8** | **27.4** | **99.3** | **57.2** | **0.074** | **0.0109** | **16.4, 0.39** | **POA** |

The AOD is the 12-month mean of the monitor's `od550aer` (0.072 over the last 195
days, the window the health statistics use); the lifetimes are those of the
Stage-2 windows' monitors. The year has no NaN and passes the TOA,
precipitation (2.42 mm/day), near-surface temperature, AOD, burden, dynamics-residual
and cover gates (the cover gate on the offline overlap, 0.52 against a floor of
0.5); the BC (+0.0005 /day) and sulphate (+0.0012 /day) drifts pass, which they do
not in `jam_rc` (+0.0027 and +0.0025), and the POA drift (-0.0039 /day) fails the
0.002 /day limit of the 40-save recipe. That limit is the six-month line, which
reads the seasonal cycle as drift: the control year gives -0.0035 on it. On the
whole 360-day record, with the annual harmonic fitted jointly and the 0.003 /day
limit of whole-year records ({doc}`jam_regression`), every aerosol gate passes,
the POA slope at -0.0025 /day (the stationary years of that page range from
-0.0012 to -0.0023 for POA). A second year would give the year-over-year drift
that settles whether this configuration's POA has equilibrated; one was not run.
The annual D < 10 µm dust emission is 2351 Tg/yr, inside the release band, and
the sea-salt emission 8475 Tg/yr (AeroCom median 6280, mean 16 600), against 4148
for `jam_rc` and 4329 for `jam_rc_cloud` at a scale of 2.

**What the v3.0 release configuration gains over the aerosol-only year `jam_rc`:**
the net TOA flux falls from +7.1 to +2.7 W/m² annual (+6.2 to +1.9 on the gate
statistic), the cover gate passes (0.52 against 0.46), and the reflected SW and the
LW CRE sit on CERES (99.3 against 99.0; 27.4 against 27.9); the dust AOD rises from
0.0092 to 0.0109 and the dust burden from 15.7 to 20.9 mg/m², sulphate stays in
its band (4.07 mg SO4/m², ion basis, against 5.16), the BC and sulphate drifts pass,
and the loss is 325.8 against 377.6. **What it costs:** the SW CRE is 3.1 W/m² too
strong (-48.8 against -45.7), where it was 3.4 too weak; the liquid water path is
57.2 g/m² against 36.4 observed, 21 g/m² over (`jam_rc`: 48.4, 12 over); the AOD
is 0.074 against 0.145 observed, below `jam_rc`'s 0.082; the sea-salt source is
four times HAM's (8475 Tg/yr) with a burden 12 % above the AeroCom mean; and the
POA drift is above the limit of the short-record recipe. The loss falls
mainly in the AOD terms, not the cloud terms: against the control, by 38 on the
July dust-AOD bias term, 30 on the January one and 29 on the July total-AOD bias
term.

## Stage 2c on the liquid-cloud store: the v3.0 scales

The cloud-borne aerosol store now holds aerosol in liquid cloud only, with
ECHAM-HAM's liquid/ice split ({doc}`jam_cloud_borne_ice_phase`). On the earlier
store, which activated aerosol under any cloud, a 365-day year of the
`jam_cloud_ss4` configuration piled aerosol up in the Antarctic winter lower
stratosphere (about half of every aged mode's column above 300 hPa by day 215,
an annual sea-salt burden of 33 mg/m² against 14.7), which the 30-day windows
cannot see: the polar cap fills only after the vortex forms, around day 105.
The tree changed under the scales, in the store and in the circulation (the
global-mean zonal wind at 200 hPa is 15.0 m/s in the years below against 8.6
in `jam_cloud_ss4`, and the far-tail dust emission responds steeply to the
wind): with dust 0.344 and sea salt 4 on the liquid-cloud store
(`fix1068_default`) the dust burden is 94.1 mg/m² over the monitor's window
(AeroCom mean 37.6; 20.9 in `jam_cloud_ss4`), the dust lifetime 2.8 d (1.6),
the sea-salt burden 22.9 (14.7; 16.4) and the AOD 0.140. Both scales were
therefore fitted again.

**Sweep.** The Stage-2 recipe on the JAM host (`echam-jam-t63-l47`) at
9a123572, the tree with the liquid-cloud store: the control (0.344 / 4) and 19
Gaussian-process expected-improvement arms (seed 7), 30-day windows from
2000-12-31 and 2001-06-29 with the first three days skipped, over the dust
threshold scale [0.3, 1.0] and the sea-salt scale [2, 8]. The windows start from
states regenerated on the same tree (`jam_fix1068_state365`, the end of a
365-day year from the fixed-tree January state, and `jam_fix1068_state180`, its
day 180), because a state built on the earlier store carries a pulse of about
20 days of stratospheric sulphate into the new rule. Those states begin with
10-20 times the dust optical depth of the earlier January state, so the
windows' dust numbers are not comparable with the first Stage 2c's. All 20 arms
are finite.

**The loss does not set the scales.** The best arm under the loss rule (dust
0.727, sea salt 3.99; loss 203.6 against 7008 for the control, whose January
window carries a dust burden of 142 mg/m²) is a configuration with dust nearly
off: a two-window dust burden of 13-17 mg/m² against 37.6. The January window's
loss is dominated by the dust-AOD terms of a few dust events (the replicate
spread of the January dust burden is ±30 %), and the sea-salt scale is nearly
flat in the loss over [2, 8] (the quadratic surface is not convex, and its
bootstrap minimum sits on a box edge in 756 of 1000 resamples). Both scales
are therefore set on the AeroCom burdens, the monitors of the sweep, from fits
over the 20 arms:

- dust: log burden = a + b·d + c·d² + e·s on the two-window mean (R² 0.994)
  crosses 37.6 mg/m² at d = 0.522 (bootstrap 16-84 %: 0.518-0.527; 0.516-0.529
  for sea-salt scales 2.5-6, so the sea-salt scale does not enter);
- sea salt: burden = 0.65 + 5.44·s + 0.14·d mg/m² (R² 0.999) crosses 14.7 at
  s = 2.57 (2.566-2.569 for dust 0.4-0.6).

**The confirmation years**, 365 days from the fixed-tree January state on the
recipe of the other Stage-3 years, on the liquid-cloud store. The dust value is
matched on the **annual** burden, which is what AeroCom's 37.6 mg/m² is and
what the release matrix scores, and the two 30-day windows cannot give it: they
sample the dusty seasons (the year at 0.522 / 2.57, `fix1068_year_a`, reads
27.3 mg/m² over the year against the fit's 37.6 on the windows). Nor can the
monitor's window, the last 195 days of a year started from a dust-free state,
which excludes the spring dust season: matched on that window (34.1 mg/m² at
0.465, `fix1068_year_c`, from the sensitivity between `fix1068_year_a` and
`fix1068_default` there) the year reads 43.8 over the year, with March and May
at 87 and 98 mg/m², and emits 2715 Tg/yr, above the release band's upper edge
of 2600, which was kept at 1.11 times the earlier calibrated year because the
parent model's last-glacial-maximum emission is about 2700 in this size
window. The annual sensitivity between those two years (d ln B / d scale =
-8.3; the same with the spin-up month excluded) puts 37.6 at 0.483, and the
year at 0.485 / 2.57 (`fix1068_year_d`) confirms it: 36.2 mg/m² and 2270
Tg/yr. One year's annual dust burden carries the sampling noise of its dust
events (a 6 % spread between free-running members in the emission; ±30 % in
the January window burden), so the value is read from the three-year
sensitivity rather than from any one spring. Burdens, lifetimes and sulphate
are given on both the whole year (`aerosol_stats.py` over the 73 saves) and
the monitor's window (the last 195 days, the health statistics); AOD, cloud and
radiation are 12-month means; the emissions are the mean over all saves.

| 365 d | `fix1068_default` (0.344 / 4) | `fix1068_year_a` (0.522 / 2.57) | `fix1068_year_c` (0.465 / 2.57) | **`fix1068_year_d` (0.485 / 2.57)** | reference |
|---|---|---|---|---|---|
| dust burden mg/m², year / window | - / 94.1 | 27.3 / 24.6 | 43.8 / 34.1 | **36.2 / 29.9** | 37.6 (AeroCom mean), 40.2 (median) |
| dust burden by month, mg/m² | | 11, 18, 50, 36, 36, 30, 26, 26, 13, 27, 27, 30 | 13, 40, 87, 50, 98, 37, 38, 36, 17, 37, 35, 35 | **14, 32, 56, 61, 61, 40, 35, 29, 14, 22, 30, 35** | |
| dust emission Tg/yr, D < 10 µm | | 1702 | 2715 | **2270** | release band 400-2600; AeroCom 1840 / 1640 |
| dust lifetime d, year / window | - / 2.77 | 3.0 / 2.77 | 3.0 / 2.48 | **3.0 / 2.60** | 4.1 |
| dust AOD 550 | 0.045 | 0.0151 | 0.0247 | **0.0198** | 0.0213 |
| sea-salt burden mg/m², year / window | - / 22.9 | 14.4 / 14.9 | 14.5 / 15.0 | **14.5 / 15.0** | 14.7 (mean), 12.5 (median) |
| sea-salt lifetime d | 0.36 | 0.37 | 0.36 | **0.36** | 0.48 |
| sulphate mg SO4/m², ion basis, window | 3.96 | 4.05 | 4.02 | **3.99** | band 1.95-5.85 |
| AOD 550 | 0.140 | 0.091 | 0.101 | **0.096** | 0.145 |
| net TOA W/m², gate / annual | +5.4 / +6.9 | +5.9 / +7.2 | +6.0 / +7.3 | **+5.8 / +7.1** | CERES +1.0 |
| cover, gate / radiation | 0.51 / 0.67 | 0.50 / 0.66 | 0.51 / 0.67 | **0.51 / 0.67** | 0.63 (radiation) |
| SW CRE / LW CRE W/m² | -43.2 / 26.8 | -43.5 / 26.8 | -43.6 / 26.8 | **-43.8 / 26.9** | -45.7 / 27.9 |
| reflected SW W/m² | 95.5 | 94.7 | 94.9 | **95.1** | 99.0 |
| liquid water path g/m² | 42.9 | 42.8 | 43.1 | **43.2** | 36.4 |
| precipitation mm/day | 2.36 | 2.37 | 2.36 | **2.37** | 3.07 |
| sea salt above 300 hPa over the polar cap, mg/m² | 0.0 all year | 0.0 all year | 0.0 all year | **0.0 all year** | earlier store: 107-415 |

The two aerosol scales do not move the cloud and radiation fields: the four
years agree to 0.6 W/m² in the SW CRE and to 0.01 in the cover. Those fields
differ from `jam_cloud_ss4`'s (net TOA +7.1 against +2.7, cover 0.51 against
0.52 on the gate, liquid water path 43 against 57 g/m², reflected SW 95.1
against 99.3) because the tree changed between the two: the liquid-cloud store
itself, CAM6 secondary organic aerosol, the model-top treatment and the
log-pressure vertical interpolation of the semi-Lagrangian transport all
landed between them, and the cover set was not re-fitted.

**Gates.** On the 40-save recipe (the last 195 days) `fix1068_year_d` passes
every release gate except the POA and SOA drifts (-0.0050 and -0.0036 /day
against 0.002): the six-month line reads the burning-season cycle (POA 0.56 in
May, 1.90 in September, 1.03 in December, the same cycle as `jam_cloud_ss4`)
and the SOA spin-up from a state that carried none. Over the whole year, with
the annual harmonic fitted jointly and the 0.003 /day limit of whole-year
records ({doc}`jam_regression`): the dust emission (2270 Tg/yr, the gate that
the 40-save recipe leaves unscored, #1010), sea salt (+0.0005), sulphate
(-0.0019), SOA (+0.0010) and BC (-0.0025) pass; POA fails at -0.0032 (-0.0033
and -0.0034 in the years at 0.522 and 0.465: a property of the tree, not of
the two scales); dust fails at +0.0047 (+0.0043 and +0.0045 in those years),
because the years start from a nearly dust-free January state and the
one-harmonic fit reads the first month's spin-up (14 mg/m² in January, 32 in
February) as a trend. The year at 0.465 fails the dust emission band as well
(2715), which is the upper bracket of the value.

## What the calibration cannot reach

The remainder is structural: no lever of this retune closes it, and several of
the structural findings stand in the way of reading any further parametric gain
as real. The list was measured on the v3.0 tree and values; items marked
"earlier tree" come from the structural review of the earlier-tree sweeps. The
v3.1 refit's own remainder closes its section.

- **Clear-sky OLR is 8-10 W/m² below CERES on every host** (January -7.8,
  July -9.2 W/m² in `jam_cloud_ss4`; -7.6 and -9.3 on the 2M control, -8.6 and -9.6
  on the 1M control) and no lever moves it by more than 1 W/m². Part of the gap
  is CERES's clear-sky sampling; the split between sampling and model was not
  made.
- **Cloud cover.** With ECHAM's cover parameters, 0.58-0.59 as the radiation
  sees it (the mean of `radiation.total_cloud_cover`) and 0.46 on the offline
  maximum-random overlap of the daily-mean profile (the `cloud_cover` release
  gate, whose band is 0.5-0.9: it fails on the control year as on the JAM
  aerosol-only year), against 0.63 observed; Stage 2b's set closes this on the
  2M host (0.65 and 0.51) and passes the gate on the JAM-2M host (0.65 and 0.52,
  `jam_cloud_ss4`), where the SW CRE is 3.1 W/m² too strong (Stage 2c). The Southern Ocean (45-65S) is too clear on every host
  (0.58-0.69 against 0.85-0.88; earlier tree, ECHAM's cover parameters; not
  re-measured with the Stage-2b set). See {doc}`cloud_cover_gate` for the
  definitions.
- **Liquid water path compensates for the missing cover** on the 1M and 2M, as
  above, and is still high with Stage 2b's set (49.6 g/m² against 42.1 for the
  2M control and 36.4 observed; 57.2 on the JAM-2M host in `jam_cloud_ss4`, 48.4
  with ECHAM's cover parameters); the liquid fraction reaches one half at -6 to
  -11 °C on every host, where CALIPSO-type estimates put it near -20 °C, and no
  lever moves that by more than 1-2 K (earlier tree).
- **Dust.** The lifetime is 3.0 d against AeroCom's 4.1, which is deposition and
  size, and the regional source balance is wrong: in the best arm of the
  earlier-tree sweeps the modelled-to-observed regional dust AOD was 0.84
  (January) and 0.51 (July) over the Sahara and Sahel and 1.65 / 1.88 over
  Arabia, 3.9 / 1.1 over Asia and 4.1 / 0.38 over Australia. The shipped year's
  dust AOD is 0.93 of the observed (0.0198 against 0.0213) at an annual burden
  0.96 of the AeroCom mean, from an emission of 2270 Tg/yr, 3.5 times the
  parent model's converted budget; the threshold scale cannot repair a lifetime
  or a regional ratio, and the seasonal weighting of the burden it is matched
  on moves its value by 4 % (the second Stage-2c section).
- **Sea salt.** The burden (14.5 mg/m² annual, 15.0 over the monitor's window)
  is on the AeroCom mean (14.7; median 12.5) with a lifetime of 0.36 d (AeroCom
  0.48); the coarse-mode extinction per unit mass is at the low end (about
  1.7 m²/g), so the AOD deficit (0.101 against 0.145) is not a burden deficit
  and not sea salt's alone.
- **Sulphate** is set by its removal and its DMS source: the standardised
  effects on the January / July burden are -2.3 / -2.6 for the wet-removal
  scale and +1.8 / +0.9 for DMS in Stage 2, against -0.95 / -0.65 for dust and
  +0.4 / +0.3 for sea salt, and -2.8 / -2.6 for `entrpen` in Stage 1. The
  chemistry has no SO2 deposition, so essentially all emitted sulphur becomes
  sulphate (a conversion of 0.96-1.04 against about 0.6-0.7 in comparable
  models; earlier tree). That tree had no volcanic or SOA source; volcanic
  SO₂ is now emitted ({doc}`jam_volcanic_so2`).
- **Precipitation** is 0.65 mm/day below GPCP in the year (2.42 against 3.07),
  0.9-1.1 mm/day over the ocean and within 0.4 over land in the windows, with the
  latent heat flux about 16 W/m² below MERRA-2. The deficit tracks evaporation,
  not convection, and the levers can only change it by drying the atmosphere.

## Scope

- The dust scale applies at T63 with the `ndust = 4` preset only; every other
  resolution keeps HAM's 0.86, so T106 and the cubed sphere do not inherit it.
- The sea-salt scale has no resolution switch and applies at every resolution
  the JAM chain is composed at. It was calibrated at T63 L47 only. The L95 JAM
  member inherits both L47 values: the dust scale because it is a T63 value, and
  the sea-salt scale because it has no switch.
- The two cover sets apply at T63. Each was fitted at L47 and confirmed there
  in a 365-day year: the prescribed-droplet set on the 2M host, the JAM set on
  JAM-MAM4 and JAM-M7 together. The 1M host reads the prescribed-droplet set
  with no calibration of its own. T106 interpolates linearly in the truncation
  number between a set's T63 row and ECHAM's T127 row (untuned blends: `crs`
  0.966 / 0.973, `crt` 0.726 / 0.742, `csatsc` 0.712 / 0.749, `cinv` 0.258 /
  0.255 for the prescribed-droplet and JAM sets, and `nex` 2, the nearer
  truncation's integer), and a grid with no spectral truncation (the cubed
  sphere) takes the T63 row; neither was fitted (#1014). See
  {doc}`resolution_defaults`.
- The release-matrix regression bands of every member are drawn from the
  hosted `_v31_warm` states, which the data mirror keeps beside the fixture
  states the bands start from ({doc}`data_mirror`). SPEEDY's and the ECHAM 1M
  and 2M members' are the v3.1 states (the T63 members' from the confirmation
  years, the T106 members' from a year at the shipped values); the three JAM
  members' are a further year with volcanic SO₂ and, for M7, the biogenic-OC
  and residential/energy channels (#1188, #1190), without a refit.
- The release gate on the annual dust emission, `DUST_EMISSION_TG_PER_YR`, is
  400-2600 Tg/yr, set when the calibrated year emitted 2351 (3.7 times the
  converted parent budget of 642 and above the AeroCom means and medians, 1840
  and 1640 in the component intercomparison and 1123 in the 15-model dust
  intercomparison): 1.11 times that year, against a spread of about 6 % between
  free-running members, with the parent model's last-glacial-maximum run (5159
  Tg/yr in HAM's size window, about 2700 in this one) 4 % above the upper edge,
  which is why the band was not widened. The v3.0 year on the liquid-cloud
  store emitted 2270 Tg/yr at a lifetime of 3.0 d, 13 % below the upper edge;
  the year at 0.465, matched on the monitor's window, emitted 2715 and was above
  it, which is one reason the v3.0 dust scale was matched on the annual burden
  (the second Stage-2c section). The v3.1 confirmation years emit 1630 Tg/yr
  (JAM-MAM4, lifetime 4.2 d) and 1340 (JAM-M7, in HAM's size window), and the
  L95 year 1420, all inside the band. The gate is read on whole years, as in the release
  matrix; it is not scored by the documented `health.py --last-n 40` recipe,
  whose 200-day window is shorter than the 300 days it needs (#1010).

## Reproducing the numbers

Each number above is tied to a run label. The sweeps are the 40-arm Stage-1
and 25-arm Stage-2 ledgers of each host on dev 519f18e8 (JEM-Cal recipe v3.1;
observations from jcm-monitor); the years are the 365-day T63 L47 runs named in
the JAM table, scored with `tools/release_validation/health.py` and the
monitor's release recipe. Stage 2b is the 25-arm ledger of the 2M host on the
same tree with the five `cloud.*` levers, and the years `2m_control`,
`2m_cloudi`, `2m_cloud`, `2m_a` and `jam_rc_cloud`, on the same tree and recipe.
Stage 2c is the 20-arm ledger of the JAM host on the same tree (levers
`jam.dust_nduscale_scale` and `jam.seasalt_scale`, the five cover parameters
fixed), and the year `jam_cloud_ss4`; its repeat on the liquid-cloud store is
the 20-arm ledger on 9a123572 (JEM-Cal `retune_echam_v3.py --stage 2
--launcher traced`, seed 7, the regenerated January and July states) and the
years `fix1068_default`, `fix1068_year_a`, `fix1068_year_c` and
`fix1068_year_d`, scored with the same recipe and, for the whole-year
statistics, `aerosol_stats.py` over their 73 saves. The annual dust and
sea-salt emissions are
the chunk-duration-weighted mean of the saved `emi_du` and `emi_ss` with the
Gauss-Legendre area weights of `jcm.analysis.area_weights` times the Earth's
area (the same reduction `tools/release_validation/aerosol_stats.py` applies to
`emi_du`; applied to `jam_rc` it reproduces that year's 1629 and 4148 Tg/yr), and
the whole-record drift gates are `aerosol_stats.py` run over the 73 saves.
Shipped values are pinned by `dust_test.py`, `seasalt_test.py`,
`echam_terms_test.py` and `runners_test.py`, and the cover set by
`echam_cloud_defaults_test.py`, `parameters_test.py` and `runners_test.py`; the
dust-band anchors are in `aerosol_stats_test.py`.

The v3.1 refit ran on this release's parent tree with JEM-Cal 8c6c794
(`examples/retune_joint.py`, the Gauss-Newton backend), the jcm-monitor
observation set, data-mirror revision 8345178a and each host's January and
July warm states of the v3.0 values on that tree. Both fits bound `nex` to 1-6,
`ccraut` to 1-30, `crt` to 0.6-0.85 and `crs` to 0.85-0.995. The 2M fit is the
run `g_2m` (host `echam-2m-t63`, `cdnc_min_fixed` fixed at 40). The joint fit is
`g2` (hosts `echam-jam-t63-l47` and `echam-jam-m7-t63-l47`, losses normalised
per host and M7's weighted 2, `cdnc_min_fixed` fixed at 10), restarted from
its predecessor's accepted centre. M7's `ccraut` comes from window pairs at the
joint centre with only `ccraut` changed (11, 13, 15, 18 and the centre's 30),
fitted by least squares in ln(`ccraut`). The confirmation years are
`tools/release_validation/launch.py` runs of the four T63 hosts with the
shipped values as overrides (labels `mx_echam_<host>_v31c_conf`); their window
losses apply the joint fit's reducer and error model to days 6-30 and 186-210,
and their annual means are the interval-weighted global means of the 5-day
chunks with the fit's field definitions.

The structural refit ran on the campaign tree (jax-gcm `df70fbb0`, the
branch's physics with ECHAM-HAM's convection pair in the M7 preset) with the
same driver at JEM-Cal `f2b297f`, which adds `--toa-gate-limit` and
`--toa-gate-scale` (the v3 gate's 10 and 2 W/m² stay its defaults), the
jcm-monitor observation set and data-mirror revision 6d8e53ca. Its windows are
the M7 host's own. The first pass (the run `fit5`) takes January from the end
state of the conf2 year (the fit4 centre with the convection pair, started
from the hosted v3.1 M7 warm state on 2000-01-01) and April, July and October
from that year's day-90, 180 and 270 archives; the second (`fit6`) takes them
the same way from conf3b, the second of two consecutive years at the first
pass's centre (conf3 from the hosted v3.1 state, conf3b from conf3's end).
The noise file of both is the four-window twin's of the first structural fit
(neither the convection pair nor the land's spin-up changes a weather-noise
estimate). Both passes are `--shared` the 13 levers, `--fix
microphysics_2m.cdnc_min_fixed=10`, bounds 0.3-1.5 on the dust scale and 0.5-3
on the sea-salt scale, `--toa-gate-limit 1 --toa-gate-scale 1`,
`--gn-iterations 3`, 5-day chunks; `fit5` `--start`s at fit4's centre and
`fit6` at fit5's with the dust scale at fit4's. The confirmation year conf4
is the M7 preset as shipped, with no lever overrides, from conf3b's end state.
The fit's windows, conf4, and the M7 member's v3.1 release year and regression
bands all ran in float64, the M7 core's default (`M7_JAX_ENABLE_X64`).
Production runs the preset in float32, which a 30-day ensemble A/B puts within
weather noise of float64 ({doc}`jam_m7_configuration`, "Precision").
