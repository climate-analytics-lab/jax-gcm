# Aerosol

Aerosol in jcm comes from one of two places:

- **JAM**, the JAX Aerosol Module: an online, prognostic aerosol process
  harness (emissions, transport, chemistry, activation, ice nucleation,
  optics, deposition, scavenging) around a swappable microphysics core. Two
  populations ship on it, both release-validated at T63 L47:
  - **M7** (``physics=echam-jam-m7``; the default JAM configuration,
    ``+configuration=t63-echam-jam``) — ECHAM6.3-HAM2.3's seven-mode
    population and native M7 microphysics, with HAM's own activation,
    nucleation, emissions, dust and wet deposition: the HAM-faithful
    configuration. See [HAM M7 modal aerosol](#ham-m7-modal-aerosol) and
    {doc}`../design/jam_m7_configuration`.
  - **MAM4** (``physics=echam-jam``, ``+configuration=t63-echam-jam-mam4``) —
    the E3SM/CAM6 four-mode population and the MAM4-JAX core inside the same
    HAMMOZ-lineage harness, with an explicit cloud-borne aerosol phase (M7
    has none, like HAM). It costs about 0.7x M7 per simulated day at T63L47. See
    [JAM prognostic modal aerosol](#jam-prognostic-modal-aerosol) below.
- **MACv2-SP**, the prescribed simple plumes (Stevens et al. 2017): the
  default of the bare ``echam_physics()`` factory and of the non-aerosol
  presets, with an SPA droplet-number floor for 2M clouds. See
  [MACv2-SP simple plumes](#macv2-sp-simple-plumes). On RRTMGP the plumes sit
  on a prescribed natural background, the coarse mode and pre-industrial fine
  mode of the MACv2 climatology: see
  [MACv2 natural aerosol background](#macv2-natural-aerosol-background).

The JAM sections below describe the shared harness in the context of its
first population, MAM4, then what M7 adds or does differently. The
provenance here is deliberately hybrid, and several sites carried an
inherited reference label that does not match the code; this section records
the *true* reference and the deviations, which is the whole reason the living
document exists.

## JAM prognostic modal aerosol

**What we do.** JAM is an online, prognostic modal aerosol package. This
section describes its harness on the
**MAM4-MOM 4-mode** population (accumulation, Aitken, coarse, primary-carbon);
M7's seven-mode population is described in
[HAM M7 modal aerosol](#ham-m7-modal-aerosol). The
interstitial mass/number (``m_``/``n_``) and gas precursors (``g_``) are
carried as flat ``state.tracers`` keys; under MAM4 the cloud-borne mirrors
(``mc_``/``nc_``) live in the cross-step physics carry rather than the tracer
set (see the cloud-borne store below). It is assembled as an ordered
HAMMOZ-style ``PhysicsTerm`` chain by
``jcm/physics/aerosol/jam/jam_terms.py::jam_aerosol_physics`` and spliced into
``echam_physics``. The chain is: aerosol carry-slot seeder → cloud-borne carry
store → reset emission accumulators → natural emissions
(sea-salt, DMS, dust) + optional anthropogenic / pre-speciated → physics-side
vertical transport (turbulent diffusion of all tracers + convective transport of
interstitial/gas tracers) → prescribed oxidants + gas-phase sulfur chemistry
(producing the H₂SO₄/SOAG the core condenses the same step) →
**microphysics core** → optional online optics → ARG
activation → aerosol inputs to ice formation → sedimentation → dry deposition →
cloud-borne exchange → aqueous sulfur chemistry → wet scavenging. Diagnostics
thread in this call order, so custom compositions should preserve it.

The microphysics core is a swap point: ``"placeholder"`` (the bare-factory
default, keeping the Apache-2.0 core importable with no GPL dependency) is a
**κ-Köhler equilibrium** core with zero tendency that still exposes the real MAM4
mode/species geometry so the full harness runs end-to-end; ``"mam4_jax"`` is the
real MAM4-JAX box model (GPL-3.0, optional ``jcm[mam4]`` extra, imported lazily)
doing ``calcsize → wateruptake → amicphys`` (gas-aerosol exchange, rename, binary
H₂SO₄ nucleation, coagulation, carbonaceous ageing). Every process term reads
modal properties from the core's diagnostic and shares one population spec, and
all process parameters are differentiable ``@tree_math.struct`` leaves.

**What ECHAM/CAM/MAM4 does.** The population geometry is **E3SM/MAM4**, not
ESCOMP/CAM: mode names, ``nspec_amode``, ``lspectype_amode`` from
``modal_aero_data.F90``; σ_g and ``dgnum`` from ``rad_constituents.F90``
(MODAL_AERO_4MODE_MOM branch), cross-checked against the MAM4-JAX port
(``reflective-org/MAM4-JAX`` @ ``ccd872b``). Species density/κ from
``rad_constituents.F90``. The ``amicphys`` microphysics is E3SM
``modal_aero_amicphys.F90``; carbonaceous ageing is MAM4's
``mam_pcarbon_aging_1subarea``. The surrounding process chain (emissions,
deposition, scavenging, aqueous chemistry) follows the **ECHAM-HAMMOZ** lineage.
The JAM harness is therefore an **E3SM/MAM4 microphysics core inside a
HAMMOZ-lineage process harness**. That is the provenance rule for JAM: the MAM4
microphysics core is the only CAM-derived part, and every aerosol/model
interaction — convective transport and scavenging, wet and dry deposition,
emissions, activation coupling, optics coupling — follows ECHAM-HAM where
possible. The interactions that still take a CAM form are inventoried in #932.
See {doc}`../design/jam_carbon_aging`.

**Why we differ.**
- `science` — where MAM4 (E3SM) and HAM disagree on a coefficient (e.g. the
  carbon-ageing monolayer threshold: MAM4 ``amicphys`` = 3, HAM ``m7_coat`` = 1),
  the MAM4 value is the default and the parameter is exposed and differentiable.
- `compute` / `differentiability` — the MAM4-JAX core is float64 by default
  because its float32 reverse pass is non-finite upstream. Building it turns
  ``jax_enable_x64`` on for the whole model unless ``MAM4_JAX_ENABLE_X64=0``,
  which every forward-only production launcher sets, so production runs are
  float32 throughout; ``core_dtype="float32"`` instead scopes float32 to the
  core inside a float64 host. Gas tracers into the core are ``h2so4`` / ``soag`` only (SO₂/DMS
  oxidation is jcm-side).

- `differentiability` — an intensive property of an empty reservoir (a mode's
  radii, density and volume-weighted κ; a single-scattering albedo or asymmetry
  factor; an activated, scavenged or freezing-class fraction; a species share;
  an effective diameter; the Ångström exponent) is a constant in the derivative
  while its reservoir is below a named threshold, through
  ``jcm.guarded_math`` ({doc}`../design/finite_derivatives`). The value is
  the reference formulation's at every state. The thresholds are the scale at
  which the scheme itself treats the reservoir as absent: mode volume
  1e-24 m³ kg⁻¹ (about thirty 1.5 nm particles per kg of air, below any
  nucleation-mode population that takes part in growth or deposition) for the
  microphysics cores' diagnosed radii, diameters and dry density, 1e-18 m³ kg⁻¹
  (about 1.5e-15 kg/kg of material, six orders below a clean-air accumulation
  mode) for the volume-weighted κ and the optics' mixing, and mode number
  1e-3 kg⁻¹ (a thousand times M7's existence threshold); k-weighted volume 1e-26 m³ kg⁻¹ (that volume times the smallest
  imaginary index, 1e-8); layer or column optical depth 1e-8 for the albedo,
  asymmetry factor and Ångström exponent of the online optics, MACv2-SP,
  MACv2 natural and the AeroCom diagnostics; radius 1e-10 m (M7's existence
  radius) for optics and the AeroCom size cut; activating population 1e-3 m⁻³ (one particle per 1e3 m³ of air) for
  every activated, scavenged and freezing-class fraction, 1 m⁻³ for the ARG
  balance's number, an updraft-PDF weight of 1e-12 s m⁻¹, and 1/S²ₘₐₓ = 1e-4
  (a peak supersaturation of 100); in-cloud condensate or precipitation pool
  1e-10 kg/kg (HAMMOZ's ``zmin``), flux 1e-10 kg m⁻² s⁻¹, and total
  scavenging rate 1e-10 s⁻¹ for the removal shares and evaporated fractions;
  cloud-borne partition 1e-9 and cloud-borne sulfate 1e-15 kg/kg;
  freezing-class mass 1e-15 kg/kg; the dust emission's number integral
  ``Σ F/D³`` 1e-5 kg m⁻² s⁻¹ cm⁻³ (the integral of 1e-17 kg m⁻² s⁻¹ of 1 µm dust)
  and mean particle volume 1e-15 cm³ (a 0.1 µm particle) for its
  number-conserving diameter; AeroCom liquid fraction 1e-12 kg/kg. The M7
  core (``m7-jax``) holds the derivatives of its own kernels inside the
  package; at the pinned release its condensation sink, coagulation kernels and
  internal quotients still return non-finite derivatives in near-empty modes
  (#1278). The MAM4 adapter holds the input derivatives of nearly empty
  modes using the sum of both phases. Size and water uptake in dilute,
  populated modes can still amplify the tangent on a cold start of
  ``t63-echam-jam-mam4`` (#1279).

- `differentiability` — four derivatives of the M7 host are not the exact ones
  of the reference formulation; every value is. Two are holds of a quantity
  that is a ratio of trace amounts ({doc}`../design/surrogate_gradients`):
  the step-start radius of the nucleation mode's residents where they are
  under a tenth of the mode after the step's nucleation (``m7_dnum`` coagulates
  the new particles at that radius), and the radius of an insoluble mode at or
  below a tenth of its lower size bound (the insoluble modes are never
  repartitioned, ``m7_dconc`` acting on the soluble ones only, so a mode can
  keep number with a residue of mass). Two are table lookups that the
  reference reads at the nearest node, HAM's Mie tables
  (``mo_ham_rad.f90::ham_rad_fitplus``) and M7's kappa growth-factor table
  (``m7_kappa``): their exact derivative with respect to particle size,
  composition and humidity is zero, and the derivative used is the table's
  slope at the node read. With the exact derivatives the tangent of the
  optical depth to an SO2 emission scale is 0.4 of the ensemble
  finite-amplitude response over a week and the coarse-insoluble number
  tangent grows by 10⁷; with these it is 0.89 to 1.29 and the state tangent
  grows by 1.6 ({doc}`../design/bounded_multi_step_derivatives`). The MAM4
  host's optics interpolate their tables and need no such treatment.

**Status & known limitations.** Every shipped MAM4 configuration (``echam-jam``
and its AeroCom/ACI variants; ``echam-jam-m7`` pins ``m7_jax`` instead) pins
``jam_microphysics: mam4_jax`` (requiring ``jcm[mam4]``, MAM4-JAX 0.5.1), the
fixed-substep core through which ``jax.grad`` runs; ``mam4_jax_astem`` selects
CAM's adaptive ASTEM corrector, which conserves the organic budget in warm
evaporating cells but is forward-only (#1064).
The substep core's warm-cell evaporation limitation is described in
{doc}`../design/jam_soa_dust`. The
zero-tendency κ-Köhler placeholder is the bare-factory default and the
documented fallback when the GPL extra is unavailable. The core's cloudy ``amicphys``
sub-area is not ported upstream, so cloud-borne activation is the harness's job
(``ArgActivation`` / ``CloudBorneExchange``) and the core runs clear-sky. Aerosol
burdens and lifetimes of the shipped configuration, from its 365-day T63 L47
confirmation year ({doc}`../design/jam_aerosol_retune`, "The v3.1 refit"):
sulphate 5.8 mg SO4/m² (ion basis; AeroCom mean 3.9, sanity band 1.95-5.85)
with a 3.7 d lifetime (4.1), sea salt 22.3 mg/m² (AeroCom mean 14.7, median
12.5) and 0.89 d (0.48), BC a 4.2 d lifetime (7.1), dust 37.3 mg/m² (mean 37.6,
median 40.2) and 4.2 d (4.1); the total AOD is 0.132 against 0.145 observed
(ESA-CCI SU v4.21). Sulphate sits at the top of its sanity band, the leading
suspect for this host's bright clouds (#1184). See {doc}`../design/dinosaur_sl_jam_configuration`.

### Online aerosol optics

**What we do.** ``JamOpticsTerm`` (``jcm/physics/aerosol/jam/optics/optics_term.py``)
gives the modal population a direct radiative effect: per mode and radiation
band it forms a **volume-mixed complex refractive index** over the mode's dry
species plus its **hygroscopic water**, looks up Mie efficiencies at the wet
size parameter, integrates them over the mode's lognormal with an 8-node
Gauss–Hermite quadrature in ``ln r`` (σ_g preserved under growth), and sums
extinction across modes; single-scattering albedo and asymmetry are
extinction-/scattering-weighted. The water volume is
``V_w = V_dry·(g³ − 1)`` with the hygroscopic growth factor
``g = r_wet/r_dry``: each core grows a mode by applying one ratio to the whole
of it, so every radius scales by the same ``g`` and the wet third moment is
exactly ``g³`` times the dry one, whatever ``σ_g``. ``V_dry`` is the species
mass over density summed within the mode. Water's share of a mode's volume —
hence of its apportioned extinction, ``od550aerh2o`` — is therefore
``(g³ − 1)/g³``. Only the *ratio* of the two radii enters, so this holds
whether or not the core clips ``dg`` to a per-mode bound.

The size integral is normalized to ``V_dry + V_w`` rather than directly to
prognostic number. Dividing the integrated cross-section by the lognormal
third moment gives extinction per wet volume, which is multiplied by the
mass-derived wet volume. For consistent mass, number and radius this equals
the number-normalized result. With a clipped or lagged radius it preserves
the actual optical mass instead of representing a different aerosol burden.

**What ECHAM-HAM/MAM does.** HAM carries aerosol water as a per-mode tracer
and volume-mixes it with the mode's dry species before the optics lookup
(``mo_ham_rad.f90::ham_rad_refrac_volume``, the "Add aerosol water" block at
lines 277-298 summing ``zv = mass/density`` into the same ``znrsum``/
``znisum``/``zvsum`` as the dry species), then reports it as an optics
component of its own — ``zvcomp`` at ``ham_rad_diag`` lines 1898-1906,
apportioned by volume fraction at 1927-1933 and written to the
``TAU_COMP_WAT`` stream (``mo_ham_streams.f90:652``), which ``od550aerh2o``
mirrors.

CAM computes the same quantity per particle:
``modal_aero_wateruptake.F90::modal_aero_wateruptake_sub`` takes
``wetvol = (4/3)π·wetrad³`` and ``wtrvol = wetvol − dryvol`` (lines 596-598),
and ``qaerwat = ρ_w·naer·wtrvol`` (line 456). That is consistent because its
``dryrad`` is the dry **volume-mean** radius, defined by
``dryrad = (dryvol/((4/3)π))^(1/3)`` from the single-particle-mean ``dryvol``
(``modal_aero_calcsize.F90::modal_aero_calcdry``, lines 1565-1567), so
``naer·wtrvol`` telescopes to exactly ``V_dry·(g³ − 1)``. CAM's *number-median*
diameter is a separate quantity, ``dgncur_a = (drv/(dumfac·num))^(1/3)`` with
``dumfac = exp(4.5 ln²σ_g)·π/6`` (``modal_aero_calcsize.F90:549, 685``), and
the mode is grown by one ratio applied to it,
``dgncur_awet = dgncur_a·(wetrad/dryrad)`` (``modal_aero_wateruptake.F90:455``).

**Why we differ.** Faithful in the mixing rule and the lognormal integration;
the LUT-and-quadrature evaluation is a `compute` choice (Mie paid once at
construction, differentiable table interpolation per step). The mode-volume
form is stated explicitly because CAM's **per-particle** shape,
``N·(4/3)π·(r_wet³ − r_dry³)``, is *not* transferable to this code's radii:
CAM applies it to the volume-mean ``dryrad``, whereas ``r_dry`` here (and in
MAM4-JAX) is the **number-median** radius, defined through the third moment
``V = N·(π/6)·Dg³·exp(4.5 ln²σ_g)``. On those radii ``N·(4/3)π·r_dry³`` is not
``V_dry`` but ``V_dry·(dg_clip/dg_true)³/exp(4.5 ln²σ_g)``. Off a clip bound
that understates the water by ``exp(4.5 ln²σ_g)`` — 2.70 for σ_g = 1.6
(Aitken, primary carbon), 4.73 for σ_g = 1.8 (accumulation, coarse). On a clip
bound the factor moves either way: clipping down to ``dgnum_hi`` understates
further, while clipping up to ``dgnum_lo`` — more number than the mass
supports — can *overstate* the water instead. Either way the mixed index would
be wrong on these radii, which is why the volume form is the one used. It is
also identically zero where a mode holds no dry material, whatever ringing the
number field carries.

**Status & known limitations.** Spherical, homogeneously mixed particles: the
in-repo pathway has no core–shell treatment of black carbon, so BC's imaginary
index is smeared over the whole particle by the volume mixing rule above. An
alternative bulk-optics pathway — a core–shell treatment, or a neural emulator
of the mode integral — can be supplied out-of-tree against the per-mode seam
in {doc}`../design/jam_optics_mode_seam`; the volume mixing, size integral and
AeroCom apportionment above apply to any such pathway unchanged, since the
seam delegates only the mode-integrated optical question itself. Per-species
optics are an apportionment of the mixed mode's extinction, not a
decomposition — see {doc}`../design/aerosol_optics_diagnostics`.

**HAM's own Mie-table pathway (`HamLutOpticsTerm`, #1017).** A second,
in-tree backend against the same seam: rather than the 8-node Gauss–Hermite
quadrature above, it reproduces ECHAM-HAM's own `ham_rad_fitplus`
(`mo_ham_rad.f90:1264-1419`) — a **nearest-neighbour** read (no
interpolation; HAM's own `loint=.FALSE.`) of a table of Qext·x²/(4π) (SW) or
Qabs·x²/(4π) (LW — HAM's own LW tables hold **absorption**, matching
ECHAM's non-scattering LW solver, not extinction; see
`ham_mie_tables.py`'s module docstring) pre-integrated over the lognormal at
HAM's own σ_g (1.59 fine, 2.0 coarse), real refractive index and imaginary
refractive index, selected by whichever of HAM's two σ_g a mode's own
`geom_std_dev` is nearer to. `HamLutOpticsTerm` prefers HAM's authentic
`lut_optical_properties_M7.nc` / `lut_optical_properties_lw_M7.nc`, loaded
at construction (`ham_mie_tables.py::load_ham_mie_tables`, from
`ham_optics_tables_dir`/`jam_optics_tables_dir` or, by default, the
`HAM_INPUT_DIR` environment variable), and FALLS BACK to a built
approximation (`ham_mie_tables.py::default_ham_mie_tables`, this
repository's own Bohren–Huffman kernel, `optics/mie.py`, on HAM's own axes
— `mo_ham_rad_data.f90:95-102,420-433` — via the same 8-node Gauss–Hermite
lognormal quadrature `JamOpticsTerm`'s default backend runs per mode per
step, evaluated once per table point instead) when the authentic files are
not reachable: the real tables are a nice-to-have, not a hard requirement,
for a term that otherwise runs identically either way. Which table source
was actually used is logged once at construction and recorded on the
instance (`term.table_source`: `"authentic"`, `"jcm_built"` or
`"explicit"` for a test-injected table). The built approximation's LW
tables hold absorption, as HAM's do (its LW tables are absorption, not
extinction); the built tables disagree with the authentic ones at a level documented and measured
in `ham_mie_tables.py`'s and `ham_mie_tables_test.py`'s own docstrings
(`test_built_tables_vs_authentic_measured_tolerance`) — numerics from a
different Mie code and quadrature, not a definitional mismatch (the
small-x corner of every table agrees to ~1e-6 either way). The nucleation
mode carries no optics (HAM's `nrad(1)=0`, `mo_ham.f90:583-585`) — gated on
the population's own `ModalAerosolSpec.nucleation_mode` identity (M7's
`"ns"`), not on mode index 0: MAM4 has no nucleation mode at all (its own
mode 0 is accumulation) and leaves `nucleation_mode` unset, so this gate
never fires for it. Selected
via `jam_aerosol_physics(optics_backend="ham_lut")` /
`echam_physics(jam_optics_backend="ham_lut")` — the one in-tree exception to
the seam's "no registry" design, see
{doc}`../design/jam_optics_mode_seam`.

A species' imaginary refractive index at 550 nm can be set
(``species_ni_550``; ``physics.jam_optics_ni_550.<species>`` in a config). The
species' shortwave index, at every band and diagnostic wavelength, is
multiplied by ``target / k(550 nm)``, so the 550 nm value is exact and the
spectral shape is kept; the longwave index and the real part are unchanged. It
acts on the per-species table both backends volume-mix before their Mie step.
Under ``HamLutOpticsTerm`` the nearest-neighbour read steps by about 11 % in
the mode's mixed imaginary index, so the response is a staircase. Unset by
default.

The default optics preserve the mass response on a mode whose ``dg`` sits on
a size bound: at fixed geometry and composition, doubling mass doubles
optical depth before the existing layer cap, via the volume normalization
described above. Size bounds still limit the shape of the distribution;
volume normalization does not remove that limitation or refresh a radius
that lags the microphysics update. The MAM4-JAX core does adjust number in
``calcsize``; the placeholder is an equilibrium size diagnosis without that
tendency.

### Cloud-droplet activation (ARG)

**What we do.** Abdul-Razzak & Ghan (2000) closed-form maximum-supersaturation
activation for the log-normal modes, using the **κ-Köhler** critical
supersaturation with κ read from the MAM4 core's per-mode volume-weighted
hygroscopicity, and a single characteristic updraft ``w = √(tke_factor·TKE)``
from the previous step's TTE-TKE; ``tke_factor`` is 2/3 in the class (the
isotropic value) and **0.246** in the ``echam-jam`` preset. The droplet-growth coefficient uses CAM's local-state
transport coefficients — water-vapour diffusivity
``Dv = 2.11e-5·(1013.25 hPa/p)·(T/273 K)^1.94`` and dry-air conductivity
``Ka = (5.69 + 0.017·(T − 273 K))·4.186e-3`` W m⁻¹ K⁻¹ (Pruppacher & Klett 13.3,
13.18) — and the Kelvin coefficient is CAM's fixed ``aten`` (surface tension
0.076 N m⁻¹ at 273 K), so every mode's critical supersaturation is
level-independent. The saturation vapour pressure in the growth coefficient
is evaluated with the temperature held to CAM's saturation-table range,
127.16-375.16 K (``wv_saturation.F90`` ``tmin``/``tmax``): no liquid-water
activation happens outside it, and below about 80 K the float32 Magnus value
underflows and the closed form returns NaN. Two shape-coefficient variants are selectable: the MAM4 presets
(``echam-jam`` and its aerocom/aci children) pin ``ghosh2025`` (Ghosh et al.
2025, Eq. 5); ``arg2000`` (the original paper's) is the bare-factory default.
``echam-jam-m7`` uses HAM's own activation (``ham_arg``; see *HAM activation*
below).
(``jcm/physics/aerosol/jam/activation/arg.py``, ``arg_term.py``.)

Both activation terms, this one and ``HamActivation``, carry two multipliers
that default to 1. ``w_scale`` scales the activation vertical velocity before
the ``w_min`` floor; for HAM's updraft PDF it scales the centre and the width,
the width's floor included, so the PDF is that of the scaled velocity.
``aero_scale`` scales the activated droplet number where the term forms it.
The per-mode activated fractions the scavenging reads stay fractions of each
mode's own number; the freezing classes of the ice-nucleation term carry the
same factor as the droplet number, so the freezing fractions do not depend on
it.

**What ECHAM/CAM does.** This is CAM's ``ndrop.F90`` structure
(``activate_modal`` / ``maxsat``, f1/f2 shape factors, volume-weighted κ-mixing,
``√(2/3·TKE)`` single updraft, ``diff0``/``conduct0``/``aten``), fed genuine MAM4
modal properties. ECHAM-HAM's
``mo_ham_activ::ham_activ_abdulrazzak_ghan`` implements the same ARG closed form
but with a **van 't Hoff electrolyte "B" (soluble-ion) Köhler** hygroscopicity and
a ``0.7·√TKE`` updraft.

**Why we differ.**
- `science` (calibration) — the ``echam-jam`` preset's ``tke_factor`` of 0.246
  (a characteristic updraft 0.61 times the isotropic ``√(2/3·TKE)``) is a lever
  of the v3.1 joint fit ({doc}`../design/jam_aerosol_retune`, "The v3.1
  refit"): MAM4's activated droplets make wetter, brighter cloud than M7's at
  the same cloud levers, and a weaker updraft activates fewer of them.
- `science` — the transport coefficients follow the local T and p because the
  sea-level constants (2.11e-5 m² s⁻¹, 0.024 W m⁻¹ K⁻¹) under-state ``Dv`` aloft
  by up to ~2x and bias activation high, increasingly with altitude (~4 % at
  900 hPa, ~18 % at 500 hPa for a MAM4-like population at w = 0.3 m s⁻¹). The
  conductivity is CAM's dry-air form; HAM's ``mo_ham_activ`` adds a moist-air
  correction to ``Ka`` that the CAM port does not carry.
- `science` (provenance correction) — the true reference is **CAM ``ndrop.F90``**,
  not HAM. Because HAM uses κ-free electrolyte hygroscopicity, "fixing" jcm toward
  the historically-cited HAM would replace κ with ``B`` for the MAM4 modes and
  materially change the hygroscopicity of any dust- or BC-rich mode. The coupling
  is correct as written; the historical HAM citation was a mislabel corrected as
  part of this document.

**Status & known limitations.** The ``ghosh2025`` variant implements the Eq. 5
closed forms of Ghosh et al. (2025), GMD 18, 4899, for the accumulation-mode width:
``f = 0.0135·exp(2.367 σ)``, ``g = 1.1058 − 0.315 σ``, and the exponent
``p = −0.5073 + 1.5088 σ − 0.3699 σ²`` where ``ζ/η > 1`` (kinetically limited),
``p = 1.5`` otherwise. The width is clamped to the paper's fitted range
1.4–2.1, outside which the paper does not claim validity. Eq. 5 agrees with the
paper's Table 3 to within 0.015 in ``f`` and ``g`` and 0.005 in ``p`` (Table 3
is printed to two decimals). A negative
floor is applied before the number-weighted fraction to survive spectral ringing
on the cold-start aerosol field. The per-mode activated number is also HAM's
``nact_strat`` in the aerosol inputs to ice formation (next section).

### Aerosol inputs to ice formation

**What we do.** ``jcm/physics/aerosol/jam/ice_nucleation/`` computes the inputs
ECHAM-HAM's two-moment scheme gives its heterogeneous mixed-phase freezing,
``het_mxphase_freezing`` (see {doc}`clouds_microphysics`), and publishes them as
``freezing_aerosol``. ``ham_freezing.py::ham_freezing_aerosol`` is a port of
``mo_ham_freezing.f90`` (``get_aerofreez_nc``, ``aero_massvolratio``,
``aero_nc_surfw`` and the mixed-phase part of ``ham_IN_setup``):

- **immersion**, on the soluble classes: the droplets activated on a class hold
  its dust and black carbon, counted by surface weighting as
  ``(volume ratio of the species in the class)^(2/3)`` times the class's
  activated number, summed over the classes and divided by the activated CDNC
  (``fracdusol``, ``fracbcsol``);
- **contact**, on the insoluble classes: ``(mass ratio)^(2/3)`` times the class
  number, over the number of all insoluble classes (``fracduai``, ``fracduci``,
  ``fracbcinsol``), with the insoluble classes' wet radii.

Every fraction is ``min(n/(N + ε), 1)``. The activated number of a class is
ARG's activated fraction times the class number, so the classes sum to
``activated_cdnc``. A class's composition is its whole population, interstitial
plus cloud-borne.

The **MAM4 → HAM mapping** (``MAM4_FREEZING_CLASSES``) is:

- accumulation and coarse are HAM's soluble accumulation and coarse modes. MAM4
  emits dust into them and treats every particle as internally mixed, so they
  carry the aged dust and black carbon. MAM4's Aitken mode carries neither, so
  HAM's exclusion of the soluble Aitken black carbon changes nothing;
- primary carbon is HAM's insoluble Aitken mode (fresh, hydrophobic BC and OC),
  and the only insoluble class;
- MAM4 has no insoluble dust. Under MAM4 the dust contact inputs are therefore
  zero (under M7 contact freezing is active; see *Contact freezing under M7*), and
  because ECHAM disables black-carbon contact freezing, the MAM4 mixed-phase
  freezing is immersion freezing of dust- and BC-bearing droplets.

**What ECHAM/CAM does.** ECHAM-HAM's ``cloud_subm_1`` calls ``ham_IN_setup`` on
the M7 modes, where freshly emitted dust sits in the insoluble accumulation and
coarse modes and ages into the soluble ones; contact freezing therefore acts on
fresh dust. CAM computes its heterogeneous freezing rates on MAM dust and black
carbon from classical nucleation theory (``hetfrz_classnuc.F90``; Hoose et al.
2010, Wang et al. 2014), a different formulation.

**Why we differ.**
- `science` — MAM4 has no insoluble dust mode, so contact freezing, which HAM
  applies to fresh insoluble dust, has no population to act on. Adding a jcm-own
  insoluble share of the MAM4 dust would be a new aerosol parameterisation, not
  HAM's.
- `science` (deliberate) — masses are floored at zero before the ratios; HAM's
  tracers enter unfloored. Transport round-off negatives have no composition
  meaning.
- `science` (maintainer decision) — the JAM member aggregates ice with ECHAM's
  generic ``ccsaut = 95`` rather than ECHAM-HAM's retune to 900
  (``mo_activ.f90``, ``activ_initialize``). That retune belongs with HAM's own
  aerosol and its insoluble dust mode, which MAM4 does not reproduce. The JAM
  retune swept it over 0.5-2 times 95 and kept 95: its standardised effect on
  the loss was +0.05, against +3.21 for the dust scale
  ({doc}`../design/jam_aerosol_retune`).

**Status & known limitations.** The dust the population carries sets the
immersion freezing. In 10-day T63 January runs from a JAM state 10 days past a
cold start, two thirds of the cloudy 238–264 K cells hold less than
10⁻⁴ µg m⁻³ of dust (median 10⁻⁵ µg m⁻³), and the global dust burden is
2.8 Tg against ECHAM6.3-HAM2.3's 16.5 Tg (Tegen et al. 2019, *GMD* 12, 1643,
Table 3). The emission, 1000 Tg yr⁻¹ in the MAM4 size windows, is close to
HAM's 1124 Tg yr⁻¹, but the lifetime is 1.1 days against HAM's 5.3, and dry
removal (sedimentation plus surface deposition) takes 79 % of the sink against
HAM's 39 %. That removal belongs to the deposition, sedimentation and
wet-scavenging schemes (see *Emissions, deposition, sedimentation, wet
scavenging* above), which keep their present form for v3. ECHAM's immersion
rate's cooling is the large-scale vertical motion plus the turbulent updraft,
both of which reach the 2M scheme (see {doc}`clouds_microphysics`). The cirrus
inputs of ``ham_IN_setup`` -- the soluble aerosol number ``pascs``/``papnx``
(``ham_cirrus_aerosol``, sourced from a population's own
``ModalAerosolSpec.cirrus_aerosol_modes``, M7: soluble Aitken/accumulation/
coarse) and the Kärcher-Lohmann cirrus scheme itself
(``jcm/physics/clouds/lohmann_2m/cirrus.py``) that consumes them -- are now
computed for M7 (``nic_cirrus = 2``; see {doc}`clouds_microphysics`).
The ``ld_het = .TRUE.`` branch of ``ham_IN_setup`` (feeding ``ndusol_strat``
instead of ``papnx = ρ·pascs``) is not ported, for the same reason
``cirrus.py`` does not port ``XFRZHET``: ``lhetfreeze`` is an ``em_error``
unless ECHAM is compiled with ``-DWITH_LHET``. The ``nic_cirrus = 1`` cap
``zninucl`` is a separate, still-absent consumer of ``zascs`` (#1159).

The partition is compared with the compiled ``ham_IN_setup`` in
``ham_freezing_reference_test.py`` (exact on nine designed M7 cells); the MAM4
mapping, a hand-computed cell and the gradients are in
``ice_nucleation_test.py``. ``m7_freezing_chain_reference_test.py`` chains
``ham_freezing_aerosol`` to ``het_mxphase_freezing`` on one M7 cell
(``ham_IN_setup``'s own output fed straight to ``het_mxphase_freezing``,
rather than each routine's reference data choosing its inputs independently)
against the compiled Fortran run end to end, confirming contact freezing is
genuinely non-zero under M7 — not just finite — to 1e-8/1e-4 relative
(float64/float32); ``m7_chain_test.py`` repeats that check through the live,
scan-based composed-physics model with seeded dust tracers.

### Cloud-borne aerosol store

**What we do.** When cloud-borne aerosol is enabled, the in-droplet ``mc_*`` /
``nc_*`` phase lives in the **cross-step physics carry**, never in dycore tracers.
``jcm/physics/aerosol/jam/cloud_borne_store.py::CloudBorneCarryStore`` owns the
carry slot, guarantees a structurally stable pytree every step, and applies
turbulent vertical mixing of the carry with the same TTE-TKE coefficients the
interstitial tracers get. ``CloudBorneExchange`` cycles activation-transfer +
resuspension against the current cloud field.

The cloud-borne amount each pair relaxes toward is the **in-cloud activated
partition split between the liquid and ice phases**, as HAM splits the in-cloud
aerosol: ``f·(q_int + q_cb)`` with ``f = (1 − p_ice)·f_ARG + p_ice·f_ice``. The
ice share ``p_ice`` is that of the in-cloud condensate (``prep_wetdep_hydro``'s
``pice``, from the cloud scheme's process-time pool). ``f_ARG`` is the ARG
droplet-activation fraction of the liquid phase. ``f_ice`` is HAM's
aerosol-in-ice rule (``cloud_borne.py::ice_phase_fractions``): every ice crystal
holds one aerosol particle, and the crystals are filled from the largest
activatable mode down, so the number share of a mode is
``clip((ICNC − N of the larger modes)/N, 0, 1)``. The particles in the ice are
the largest of the mode, so the mass share is the log-normal mass tail beyond
the radius holding that number share. ICNC is the two-moment scheme's in-cloud
crystal number after this step's microphysics; the term refuses a host without
it (JAM is two-moment only).

Where the process ledger records no condensate, the ice share is that of the
cloud scheme's grid-mean condensate, so an ice cloud is never read as a droplet
cloud. The exchange records each reservoir's droplet-held share,
``(1 − p_ice)·f_ARG / f``, for the whole reservoir at the current condensate's
split: the aerosol sits in the hydrometeors the cell holds now, as HAM splits
its in-cloud aerosol by the current ``pice`` each step.

Wet deposition removes the droplet-held share at the per-step liquid
conversion ``c_wat`` and the crystal-held rest at the ice conversion
``c_ice`` (HAM's ``peffwat`` / ``peffice``), as HAM scavenges the two phases
apart — but, by default, each conversion is additionally weighted by
ECHAM-HAM's mode-wise stratiform fraction
(``mo_ham_wetdep.f90::get_icscavfrac`` ``kscavICtype = 2``, tabulated per M7
class and condensate regime): a mode's whole in-droplet or in-crystal
reservoir does not rain out in full just because it is in-droplet —
precipitation formation does not sweep out a proportionate share of the
in-cloud aerosol load. Aqueous sulfate forms on the droplet-held part
only, and counts as droplet-held in its reservoir's share, so it is
removed at the weighted ``c_wat``. A population without the explicit phase
is scavenged directly by the SAME temperature-regime table in place of
``f_ARG``/``f_ice`` — not multiplying them, replacing them —
``cf·[(1 − p_ice)·w_liq·c_wat + p_ice·w_ice·c_ice]``, with ``w_liq``/``w_ice``
substituting for the implicit treatment's own activated-fraction cap
(``f_ARG``/``f_ice`` themselves, under
``stratiform_nucleation="activated_fraction"``). A mode ARG never
activates at all (MAM4's primary carbon, M7's KI/AI/CI) has no ``f_ARG``
term to replace in the first place, so its interstitial aerosol reads the
same table unconditionally — whether or not the population carries an
explicit cloud-borne phase, since such a mode never populates one.
``physics.jam_stratiform_nucleation`` exposes the previous, uncapped
weighting (``f_ARG``/``f_ice`` alone, ``w_liq = w_ice = 1``) as
``"activated_fraction"`` for comparison — which has no such universal
per-mode fallback for a non-activating mode, so that alternative leaves
its interstitial aerosol with impaction removal only, as pre-#1080; see
{ref}`mode-wise stratiform nucleation fractions <jcm-stratiform-nucleation>`
for the mode mapping, the temperature-regime select and the measured
motivation.

The cloud fraction sets the relaxation rate. Under ice cloud with fewer
crystals than particles the partition is small, so the reservoir drains to the
interstitial phase on the resuspension timescale. Where the whole cover has
gone in the step, the microphysics' evaporation and formation ledger decides:
evaporated droplets release their aerosol, and rained- or snowed-out ones leave
it to wet deposition. The ledger is the sum of the liquid and ice evaporation,
so a mixed-phase cell that loses one phase releases a fraction of the whole
reservoir rather than of that phase's share. This is an accepted limitation:
the per-phase form was measured at +0.3–0.6 % of the global aerosol burdens
and +0.6 % AOD in a 30-day January A/B (design page
``jam_cloud_borne_ice_phase``), too small to carry its machinery.

**What ECHAM/CAM does.** This is CAM's ``qqcw``-in-``pbuf`` pattern (cloud-borne
aerosol in the physics buffer, not advected). ECHAM-HAM (M7/TOMAS-style,
implicit) has no explicit prognostic cloud-borne phase. It scavenges the
in-cloud aerosol split by ``pice`` into a water and an ice part
(``mo_ham_wetdep.f90::ham_wetdep``), each by its own nucleation-scavenging
fraction. With ``nwetdep = 3`` (``ic_scav_nuc``, the HAM2.3 reference setting)
the water part uses the activated fraction. The ice part uses the
one-particle-per-crystal fill described above: the crystal number over the
modal numbers of the soluble modes, coarse first, inverted through the
log-normal tail (``ham_m7_invertlogtail`` / ``ham_m7_logtail``). jcm's
partition is that split, applied to the explicit phase. CAM instead runs
``dropmixnuc`` on the liquid cloud fraction ``lcldn = cldn · qc / (qc + qi)``
(``microp_aero.F90``, the CAM5 behaviour CAM6 keeps without pre-existing ice):
no aerosol is held in ice cloud at all.

**Why we differ.**
- `compute` / `differentiability` / stability — a controlled 30-day A/B showed
  dycore-advected ``mc_*`` / ``nc_*`` mirrors went ~90%-of-cells negative under
  spectral advection at ~2.2× the carry cost, and even against a fair
  semi-Lagrangian baseline the carry agreed to a few percent at lower cost. The
  advected-tracer store was removed by decision (pySES is CAM-SE; CAM itself uses
  ``pbuf``; pySES is the most tracer-count-sensitive backend). The trade given up
  — resolved-scale advection of in-droplet aerosol — is one CAM accepts too. See
  {doc}`../design/dinosaur_sl_jam_configuration`.
- `science` — the ice phase follows HAM because the cloud-borne reservoir is
  neither advected nor sedimented. Filled by droplet activation under cirrus or
  the cold polar-vortex ice cloud (a few crystals per litre), it would collect
  the aerosol carried through the cloud and return it concentrated where the
  ice evaporated: thin, sharp layers at the ice-cloud level with no sink there,
  which the semi-Lagrangian transport then grows. The crystal count leaves such
  clouds next to empty. Convective anvils (thousands of crystals per litre)
  still take up the coarse and much of the accumulation mode, which their snow
  removes.
- CAM's liquid-only rule is the alternative, rejected for the anvils: with no
  aerosol taken up in ice, the aerosol convection detrains into tropical anvils
  is not scavenged there. It loads the tropical tropopause and lower
  stratosphere (sea salt reaching 60 hPa within days of a January start). See
  {doc}`../design/jam_cloud_borne_ice_phase`.
- `science` / `differentiability` — the conversions ``c_wat`` / ``c_ice``
  divide the step's formation ledger by the process-time pool floored at
  HAMMOZ's ``zmin = 1e-10`` (``incloud_scavenged_fractions``). Where the
  microphysics emptied the pool in the step, HAMMOZ's own conversion is 0;
  here a formation of at least ``zmin`` gives 1, because the condensate
  became precipitation and took its aerosol with it (see
  {doc}`../design/lohmann_2m_column_processes`). Below ``zmin`` the
  conversion falls linearly to 0, so a rounding remainder in the ledger
  (3e-26 kg/kg was measured) removes nothing. The in-cloud crystal number
  (``post_microphysics_icnc``) has 1e-3 per kg subtracted and is clipped at
  zero, so the remainder the microphysics leaves where it removed all the
  ice reads as no crystals. Its three readers (the ice share above,
  in-cloud crystal impaction, and HAM's ``ic_scav_nuc`` ice phase under
  ``scheme="ham"``) all see the shifted number, a negligible departure from
  HAM's unshifted ``pxtp1c(idt_icnc)``. Both conversions and the crystal
  number are continuous: no cell's whole cloud-borne store turns on whether
  a remainder is exactly zero. The ice share ``p_ice`` that weights the two
  conversions keeps HAMMOZ's switches at ``zmin``, which a remainder does
  not reach. The alternative, testing the remainders against zero, lets a
  1e-12 start perturbation flip such cells, and those flips were measured
  to set the noise floor of a 1-hour finite difference of global sulfate.

- `differentiability` / `compute` — ``ham_m7_invertlogtail`` is
  ``mo_ham_tools.f90`` lines 325-419 with the rational ``erf⁻¹`` of its header
  (lines 356-363). The Fortran's ``y = sqrt(-b + sqrt(b² - c))`` subtracts two
  numbers that agree to ``x²`` relative digits, which float32 cannot resolve for
  ``|xie|`` below about 5e-4 (the radius is lost and the root's slope is
  infinite). jcm evaluates the identical quantity as
  ``y = xie·sqrt(a·q / (b + s))`` with ``q = -log1p(-x²)/x²`` and
  ``s = sqrt(b² - c)`` wherever ``b > 0``, and keeps the direct form for
  ``b <= 0`` (``x²`` within 1e-4 of 1), where it does not cancel. The inversion
  is then accurate to about 1e-7 relative in float32 at every ``|xie| < 1``, odd
  in ``xie`` and analytic through zero with slope ``sqrt(π)/2``; ``xie >= 1``
  returns HAM's 500 µm critical radius.

**Status & known limitations.** HAM's in-cloud scavenged fraction is nucleation
*plus* impaction. This reservoir carries the nucleation half; the impaction of
the interstitial aerosol by droplets and crystals is the next section. The
mode-wise stratiform fraction above is independent of aerosol size and
activation state by construction (HAM's own simplification, not a jcm
shortcut) — a mode's whole population is weighted alike regardless of how
polluted or clean the cell is.

### In-cloud impaction scavenging

**What we do.** Cloud droplets and ice crystals collect interstitial aerosol
(``jcm/physics/aerosol/jam/wetdep/incloud_impaction.py``, applied by
``WetScavenging``). Per mode, moment and phase, a collected fraction comes from
ECHAM-HAM's collision tables (Croft et al. 2010):

- **Droplets.** ``F_w`` is ``SCAVDROPN`` (number) or ``SCAVDROPM`` (mass) at the
  droplet effective radius and the aerosol radius.
- **Ice.** ``F_i = 1 − exp(−10⁻⁶·K·ICNC·Δt)``. ``K`` is the collection kernel
  of a plate (cm³ s⁻¹) from ``SCAVICEPLATE`` at the crystal effective radius
  and the aerosol radius; ICNC is the in-cloud crystal number concentration
  (m⁻³).
- **Aerosol radius.** The wet count-median radius for number and the wet
  mass-median radius ``r·exp(3 ln²σ)`` for mass, capped at 50 µm.
- **Interpolation.** Bilinear in the two radii between the bracketing table
  nodes (HAM's ``scavcoef_bilinterp``), clamped at the table ends.
- **Inputs.** The radii are the two-moment scheme's own effective radii of the
  condensate it leaves (``reffl`` / ``reffi``), and ICNC its in-cloud crystal
  number after the microphysics. The term refuses a host without them.

The interstitial aerosol in the cloudy part of the box (the process cover
``cf`` times the grid mean, taking the interstitial aerosol as uniform across
clear and cloudy air, as the exchange does) is split between the phases by
``p_ice`` and removed with each phase's conversion:
``cf·[(1 − p_ice)·F_w·c_wat + p_ice·F_i·c_ice]`` per step. Every mode is
collected, insoluble ones included. ``physics.wetdep.incloud_scale`` scales it
with the rest of the in-cloud removal. The removed aerosol joins the
precipitation formed in the layer and is released below where that
precipitation evaporates, like the nucleation-scavenged aerosol. A population
without the explicit cloud-borne phase sums the two fractions per phase,
capped at one: ``min(1, f_ARG + F_w)`` and ``min(1, f_ice + F_i)``.

**What ECHAM/CAM does.** ECHAM-HAM with ``nwetdep = 3``
(``mo_ham_wetdep.f90::get_icscavfrac``) sums ``ic_scav_nuc`` and ``ic_scav_imp``
per phase and clips the sum to [0, 1]. ``ic_scav`` then removes ``pfrac·peff`` of
the phase's in-cloud tracer. ``ic_scav_imp`` reads the 2M ``reffl`` / ``reffi``
(``mo_activ``) and ``pxtp1c(idt_icnc)·ρ``. The tables are in
``mo_ham_wetdep_data.f90``; the interpolation is
``mo_ham_tools.f90::scavcoef_bilinterp``. CAM has no in-cloud impaction of
interstitial aerosol (``sol_facti = 0``).

**Why we differ.**
- `science` (decision) — four defects of the r7492 lookup are corrected:
  - ``cdroprad(6)`` reads 0 µm where the 5 µm droplet axis gives 30 µm;
  - ``ic_scav_imp`` fills the two off-diagonal interpolation corners
    transposed relative to ``scavcoef_bilinterp``, so the result is not an
    interpolation of the table;
  - above 50 µm the plate node pair is ``8 + ⌊reffi/50⌋`` on an axis spaced
    25 µm, so crystals of 50-150 µm extrapolate from a bracket that does not
    contain them;
  - the aerosol-radius pair comes from the axis's nominal ``2^(1/3)``
    spacing, while the table's nodes are that series rounded to four digits,
    so next to a node the pair is the neighbouring bracket and the fraction
    jumps there (up to ~6 % for crystals). The corrected pair brackets the
    axis itself; it changes 0.03-0.04 % of radii, by at most 4·10⁻⁴.

  With the corrections the lookup is the continuous piecewise-bilinear
  interpolant of the tables. On the real cells of the reference below, the
  corrected droplet fractions are 0.09-5 times and the crystal fractions
  0.2-13 times the r7492 ones (5th-95th percentiles). The node-6 fix does not
  act on them, since the model's droplets stay below 25 µm.
  ``physics.jam_incloud_impaction=ham_r7492`` reproduces the compiled r7492
  lookup.
- `science` — with the explicit cloud-borne phase, impaction collects the
  interstitial aerosol. The droplet- and crystal-held aerosol sits in the
  reservoir and is removed there in full at each phase's conversion. HAM has
  no such phase. It applies the impaction fraction to the whole in-cloud
  aerosol of the mode and caps nucleation plus impaction at one, with all of
  the in-cloud aerosol taken from a box-uniform total. The two forms differ on
  the impaction term by the in-hydrometeor share of the mode and by the
  cloud-borne aerosol outside the cloud cover. The share is small in ice cloud
  with fewer crystals than particles, where most of the collection happens
  (half to all of it, burden-weighted).
- `science` — the radii are the microphysics' own, which ``ic_scav_imp``
  reads. The radiation's radii (``clouds.r_eff_*``) come from the step-start
  condensate by the radiation's own ice law and are held between radiation
  steps.

**Status & known limitations.** In-cloud impaction is a minor sink at this
model's cloud radii and crystal numbers. Cloud droplets collect up to about 1 %
of a coarse mode's mass (99th percentile of ``F_w``), and in a step crystals
collect a burden-weighted 1-4·10⁻⁴ of the dust and accumulation-mode mass. As in
HAM there is no convective in-cloud impaction; convective in-cloud
scavenging is ``csr_conv`` in the plume. The tables are indexed by the collector
radius and the mode's median radius only, and jcm reads them for the MAM4 modes
as HAM reads them for M7's.

**Code pointers.**
- ``jcm/physics/aerosol/jam/wetdep/incloud_impaction.py`` —
  ``droplet_impaction_fraction``, ``crystal_impaction_fraction``,
  ``impaction_radius_um``, ``scavcoef_bilinterp``.
- ``jcm/physics/aerosol/jam/wetdep/incloud_impaction_tables.py`` — the tables.
- ``jcm/physics/aerosol/jam/wetdep/wetdep_term.py`` — ``WetScavenging``,
  ``incloud_effective_radii``.
- ``jcm/physics/clouds/lohmann_2m/scheme.py`` — ``Lohmann2MMicrophysics``,
  which publishes the radii.

**Validation evidence.** ``incloud_impaction_test.py`` compares every mode,
phase and moment with ``ic_scav_imp`` compiled from r7492, unmodified and with
the three corrections, on real T63 L47 cells and designed edge cells
(``jcm/data/test/echam_cloud_reference/hamimpaction_T63L47.npz``): the
fractions agree to round-off (largest difference 8·10⁻¹⁷). Its ``ham_r7492``
variant also reproduces a second compiled reference, the unmodified
``ic_scav → get_icscavfrac`` chain on 27 designed M7 cases with HAM's nucleation
scavenging (``icscavimp.npz``), to rtol 10⁻¹². The same file checks gradients
against central differences and their finiteness at the table edges.

On the first-step fields of the January and July T63 L47 states, impaction
alone removes, burden-weighted, coarse dust with an e-folding time of 26-27
years, accumulation-mode dust, sulfate and sea salt of 4-15 years, primary
carbon of 2-3 years and coarse sea salt of 200-340 days. Against JAM's dust
lifetime of 2.7 days and sea-salt lifetime of 0.37 days that is at most 0.2 % of
the removal.

30-day T63 L47 windows from the January and July states at the default levers,
with and without in-cloud impaction, show no change beyond the runs' chaotic
spread. The dust lifetime moves by −0.06 and +0.07 days (2.5 and 2.8 days
without), against an 8 % divergence of the dust emission between the two January
runs. The sea-salt lifetime moves by at most 0.01 days. TOA net radiation, cloud
cover, precipitation and the 200 hPa wind move by at most 0.25 W/m², 0.004,
0.02 mm/day and 0.04 m/s, and no non-finite value appears.

### Convective tracer transport + in-plume scavenging

**What we do.** ``jcm/physics/convection/tracer_transport.py::ConvectiveTracerTransport``
is a bulk entraining/detraining plume with compensating subsidence plus a mirrored
downdraft leg, driven by the mass-flux/entrainment profiles the Tiedtke term
publishes (carrying the scheme's rescale+cap ledger) — **one step lagged**: the
term sits before convection in the chain, so it reads the *previous* step's
plume profiles (and is a no-op on the first step, before any exist). Transient
aerosol–convection coupling therefore trails the driving convection by one
``dt``; the same lag applies to the in-plume scavenging below. Detrainment from plume
continuity; updraft concentration from an upward convex-mix scan; downdraft from
the mirror continuity + downward scan. Only interstitial + gas tracers are
transported. **This module's header is the gold-standard provenance-comment
example** the rest of the tree is measured against.

In-plume scavenging takes ECHAM-HAM's parameters, inputs and processes inside a
closed plume budget:

- **In-condensate fraction.** Each aerosol tracer carries HAMMOZ's convective
  in-droplet fraction ``csr_conv`` of its mode
  (``ConvTransportParameters.csr_conv``, differentiable, number and mass alike).
  That fraction of the aerosol entering the cloudy plume joins the condensate
  once, where it meets cloud — the whole plume at the first level holding
  condensate above HAMMOZ's ``zmin = 1e-10``, the air entrained at each such
  level above — and the ``1 − csr_conv`` outside the condensate rides the plume
  to the top. One scalar, ``ConvTransportParameters.conv_scav_scale`` (default
  1, which is HAMMOZ as written), multiplies every tracer's fraction before the
  plume budget clips it to at most one: a calibration lever on the convective
  in-plume scavenging as a whole, not an ECHAM-HAM quantity.
- **Removal.** Each cloudy level removes, from the share in the condensate of
  the air that continues through its top, the fraction of the plume
  condensate converted to precipitation there,
  ``ConvectionData.precip_efficiency``: HAMMOZ's ``peff = pmrateprecip/pmwc``,
  published by ``TiedtkeConvection`` from the ascent's condensate before and
  after conversion. The removal happens inside the ascent scan, so the plume
  carries the scavenged concentration up.
- **Release.** The removed aerosol falls with the convective precipitation; top
  to bottom, the running deposit loses ``ConvectionData.precip_evap_fraction``
  of itself to the environment at each level (HAMMOZ ``prevap``, the fraction
  of the falling precipitation that evaporates or sublimates there). What
  reaches the surface is the wet deposition (``_conv_scav_flux``, folded into
  ``wet_*`` by ``WetScavenging``). ``WetScavenging`` releases the aerosol its
  convective carrier washes out below cloud by the same ``prevap``, so each
  kilogram the convective precipitation carries is released once.

Within one layer, crossed by the updraft from its bottom interface to its top,
the order and the concentration each step sees are ECHAM-HAM's:

1. Entrainment and detrainment in flux form: the detrained air leaves at the
   concentration the plume brought into the layer, and the continuing flux
   carries ``M_k·x_k = M_{k+1}·x_{k+1} + E·q_env − D·x_{k+1}``
   (``mo_cuascent.f90:421-424``). Where continuity has a terminating layer
   detrain more than arrived, the excess is its own entrained air leaving at
   the environment's value.
2. The entrained aerosol of a layer holding condensate joins the condensate at
   ``csr_conv`` (the whole plume at the first such layer).
3. Conversion at the layer's top interface on the continuing flux ``pmfu(jk)``
   (``mo_cuascent.f90:446-462``) and removal of ``peff`` of the share in the
   condensate from that flux, ``zdep = pxtu·csr_conv·peff·pmfu(jk)``
   (``mo_ham_wetdep.f90:250, 325, 545-555``). Air detrained in the layer has
   seen none of it.
4. The continuing plume carries the scavenged concentration into the next
   layer.
5. The downdraft mixes in flux form the same way (``mo_cudescent.f90:293-296``)
   and removes nothing (``ham_wetdep`` changes ``pmfuxt`` only).
6. The removed aerosol falls with the precipitation and is released top to
   bottom by ``prevap`` (``mo_ham_wetdep.f90:329-373``).

The environment air a layer entrains is its own full-level value, where ECHAM
entrains the half-level ``pxtenh(jk+1)`` (the mean of the layer and the one
below): taking the layer's own air keeps each layer's exchange with the plume
local and positive.

The mode mapping (``jcm/physics/aerosol/jam/wetdep/convective_fractions.py``)
takes each MAM4 mode's value from the M7 class it corresponds to by solubility
and size (M7 boundaries at dry radii of 5 nm, 50 nm and 500 nm):

| JAM (MAM4) mode | M7 class | ``csr_conv`` | reason |
|---|---|---|---|
| accumulation (d 53-440 nm) | AS | 0.99 | soluble, accumulation size |
| coarse (d 1-4 µm) | CS | 0.99 | soluble, coarse size |
| Aitken (d 9-52 nm) | KS | 0.60 | soluble, Aitken size |
| primary carbon (d 10-100 nm) | KI | 0.20 | insoluble, Aitken size |

Under M7 no mapping is needed: each mode carries HAM's own ``csr_conv``
(NS 0.20, KS 0.60, AS 0.99, CS 0.99, KI 0.20, AI 0.40, CI 0.40;
``m7_data.py``), and the table above is consulted only for a mode whose own
``csr_conv`` is unset.

MAM4 carries dust and sea salt internally mixed in the soluble accumulation and
coarse modes, so they take 0.99.

The Tiedtke interface fields are on the scheme's half levels: ``pmwc`` is the
plume condensate at a layer's top interface before that layer's conversion and
``pmrateprecip`` the amount converted, both of the precipitating (continuing)
plume; where the smooth ascent test lets part of the flux overshoot, the
published efficiency is weighted by the precipitating share of the flux, which
recovers both hard limits of ECHAM's test. It equals
``pdmfup/(pdmfup + pmfu·plu)`` of the published ledger wherever both phases hold
more than ``zmin``.

Convective **below-cloud** (impaction) scavenging in
``jcm/physics/aerosol/jam/wetdep/wetdep_term.py::WetScavenging`` is driven by the
level-wise convective precipitation flux ``ConvectionData.precip_flux`` — the
total rain + snow entering each layer from above, i.e. generation above less the
sub-cloud evaporation already charged above, from the same ``cuflx`` budget that
produces the surface precipitation, and carrying the convective ledger's
per-column cap scaling. Because that profile is zero above the level where
convective precip first forms, it is itself the cloud-top confinement of the
convective washout; no separately diagnosed convective cloud top is needed.

That washout acts only in the fraction of the grid box the convective rain
falls through, HAMMOZ's **updraft area** ``f_cu = M_u / (ρ·w_u)``
(``wetdep_term.py::conv_precip_cover``): the updraft mass flux
``ConvectionData.mass_flux_up`` over the air density and an assumed in-cloud
updraft velocity ``w_u = 2 m/s`` (``WetDepParameters.conv_updraft_velocity``,
differentiable). Below the cloud base the mass flux is tapered as ECHAM
``cuflx`` tapers it — linearly in the air mass below the interface to zero at
the surface, squared for mid-level convection — so the shaft keeps its
footprint under the base; the taper is rebuilt from the layer masses because
``mass_flux_up`` publishes the plume profile alone. Each layer loses
``f_cu · (1 − exp(−Λ·Δt))`` of its interstitial aerosol to the convective
carrier (``conv_below_cloud_rate``), with ``Λ`` evaluated at the grid-mean
convective flux, so a step can take at most the covered fraction.

**What ECHAM/CAM does.** ECHAM transports every tracer through Tiedtke
(``cuxtte`` / ``mo_cuascn`` xt budgeting); CAM's ``convtran`` does the same;
HAMMOZ scavenges in convective cloud after the ascent
(``mo_cufluxdts.f90::cuflx`` → ``mo_submodel_interface.f90::cuflx_subm`` →
``mo_hammoz_wetdep.f90::wetdep_interface`` → ``mo_ham_wetdep.f90::ham_wetdep``
/ ``ic_scav``). ``mo_cuascent.f90::cuasc`` builds the updraft tracer ``pxtu``
by entrainment and detrainment alone (lines 421-424) and stores ``pmwc = plu``
and ``pmrateprecip = plu − zlnew`` (lines 459-460); ``cuflx`` splits both by the
updraft temperature (``zalpha``, lines 281-287) and forms the deviation flux
``pmfuxt − pmfu·pxtenh`` (line 217); ``prep_wetdep_hydro`` forms
``peffwat``/``peffice`` (lines 426-435) and ``prevap`` (lines 462-469);
``get_icscavfrac`` takes ``csr_conv(kmod)`` for convective cloud at every
temperature (``mo_ham_m7ctl.f90``: 0.20, 0.60, 0.99, 0.99, 0.20, 0.40, 0.40 for
NS, KS, AS, CS, KI, AI, CI); ``ic_scav`` removes ``pxtu·csr_conv·peff`` level by
level where the convective cloud cover is set (``kctop..kcbot``); and
``ham_wetdep`` releases ``prevap`` of the running deposit downward
(``zdxtevapic``, ``zdxtevapbc``). ``ham_wetdep`` then sets ``pmfuxt =
pxtp1c·pmfu`` (line 385), the scavenged total updraft flux in place of the
deviation flux, and ``cudtdq`` applies its divergence (``mo_cufluxdts.f90:689``).
``mo_tracer_processes.f90::xt_conv_massfix``, bracketing ``cumastr``, adds to
every level ``−|Δxt·Δp/g| / Σ|Δxt·Δp/g|`` times the column error
``Σ Δxt·Δp/g + pxtbound`` of the step's convective tendency ``Δxt`` against the
wet deposition ``pxtbound``; it does not enforce positivity. The downdraft is ECHAM
``cudlfs`` / ``cuddraf`` / CAM ``convtran``'s ``cond`` loop. The in-cloud and
below-cloud pathways are distinct sinks driven by different quantities in both
references — ECHAM ``xtwetdep`` and CAM ``wetdepa`` take the in-cloud rate from
the local condensate-to-precip conversion and the below-cloud rate from the
precipitation flux falling through the layer, never from the surface value. The
convective precipitation profile is ECHAM ``mo_cufluxdts.f90::cuflx``. The
liquid/ice phase of an in-plume quantity follows the plume: ``mo_cuascent.f90``
keys the updraft's own latent heat to ``ptu`` (``zalvs = MERGE(alv, als, ptu >
tmelt)``) and reserves the environment ``ptenh`` for environment quantities.
For the convective wet-deposition call (``cuflx_subm`` →
``mo_hammoz_wetdep.f90::wetdep_interface``), HAMMOZ's ``prep_wetdep_hydro``
sets the precipitating fraction to the updraft area
``pclceff = pmfu/(zwu·prhou)`` with ``zwu = 2`` m/s, on the ``pmfu`` that
``mo_cufluxdts.f90::cuflx`` has already filled below the cloud base
(``pmfu(jk) = pmfu(kcbot)·zzp``), and ``mo_ham_wetdep.f90::ham_wetdep``
removes ``pxtp10·pclc·(1 − exp(−Λ·Δt))`` from the ambient air with ``Λ`` from
``bc_rain`` at the grid-mean rain flux. CAM's ``wetdepa_v2`` partitions
differently: it rescales the rain rate to the precipitating area, so the area
cancels and its below-cloud term acts on the grid mean.

**Why we differ.**
- `science` (documented deviation) — the in-plume removal takes HAMMOZ's
  ``csr_conv``, ``peff`` and ``prevap`` inside a closed plume budget instead of
  HAMMOZ's bookkeeping. In HAMMOZ the environment tendency at level k is
  ``[F(k+1)·(1 − f(k+1)) − F(k)]/(Δp/g)`` with ``F = pmfu·pxtu`` unscavenged
  and ``f = csr_conv·peff``: the column total telescopes to the deposition,
  but the overwrite of the deviation flux drops the updraft's compensating
  subsidence for every wet-deposited tracer and each cloudy level pays for the
  removal at the level below with no bound on what it holds, so tracers go
  negative (and ``xt_conv_massfix``, which only restores the column total, has
  nothing to repair beyond round-off). In the release-validation column that
  form drives the soluble column burden to −0.4 of its seed within six hours;
  clipped at zero it deposits several times the seed a day, and it moves a
  tracer with no removal at all upward out of the boundary layer. Here the
  removal acts on the plume's own concentration and the share in the
  condensate is taken once, so the budget closes exactly and positively and
  no mass fixer is ported; offering the ``1 − csr_conv`` leftover to the fixed
  fraction again at every level would scavenge the part that stayed out of the
  droplets layer after layer, which HAMMOZ's non-compounding form does not do.
- `science` (documented deviation) — the downdraft **seeds the level of free
  sinking by entraining environment air** (exact column telescoping, matching
  CAM's "environment entrainment only, no transformation in the downdraft"),
  rather than ECHAM ``cudlfs``'s 50/50 updraft/wet-bulb-environment mix. When
  the transport term is composed, ``WetScavenging`` retires its own
  environment-profile convective in-cloud pathway to avoid double-counting.
- `science` (reference disagreement) — the convective carrier follows HAMMOZ's
  updraft-area footprint with ``Λ`` at the grid-mean flux; the stratiform
  carrier follows CAM's cancellation (see [aerosol removal](#aerosol-removal-below-cloud-scavenging-settling-and-the-removal-chain)).
  For the convective carrier the two references differ by the factor ``f_cu``
  (a few per cent). HAMMOZ's form is used because the updraft area is the
  footprint of the shaft and the in-plume sink already removes what is inside
  it; applying CAM's cancellation on top would double-count that in-plume
  removal. The ambient tracer scavenged is the
  grid-mean working copy, which stands in for HAMMOZ's environment value
  ``pxtenh`` to O(``f_cu``).
- `science` (documented deviation) — HAMMOZ zeroes below-cloud scavenging in
  any layer with stratiform cloud (``paclc ≥ 1e-10`` in ``ham_wetdep``). jcm
  does not gate the convective carrier on the stratiform cover: its stratiform
  carrier carries no cover at all, and gating one carrier on the other's cover
  would couple the two carriers, which jcm deliberately avoids.
- `compute` (documented deviation) — HAMMOZ's updraft area divides by the
  **updraft** density ``zrhou = p/(rd·ptu)``; ``ConvectionData`` publishes no
  updraft temperature, so the environment density stands in and ``f_cu`` is
  low by ``(T_u − T_env)/T_env``, under 2 % in the plume core.
- Faithful otherwise — the convective carrier flux, the in-cloud/below-cloud
  separation and the updraft-temperature phase split all follow the references
  above. Detrained condensate keeps the **environment** split instead, which is
  what ECHAM ``cudtdq`` uses for it.

**Status & known limitations.**
- Under HAMMOZ's form the convective washout is ``f_cu`` times the CAM form
  for ``Λ·Δt ≪ 1``. The CAM-consistent alternative — the in-shaft intensity
  ``R/f_cu`` inside the exponential, which reduces to CAM in that limit and
  still caps the per-step removal at ``f_cu`` — is a one-line change in
  ``conv_below_cloud_rate`` should validation call for it.
- The in-plume and transport pathways read the previous step's plume profiles
  (the one-``dt`` lag above). The below-cloud pathway does not: ``WetScavenging``
  runs after ``TiedtkeConvection`` in the ECHAM chain, so its convective
  precipitation flux and updraft-area footprint are the current step's.

### Emissions, deposition, sedimentation, wet scavenging

**What we do.** Natural emissions are faithful ports of the HAMMOZ schemes — Gong
(2003) sea-salt, Nightingale (2000) DMS, Tegen et al. (2002) dust — collapsed to
differentiable jittable forms. Gong sea salt is computed **online** from the 10 m
wind and open-water fraction, so it needs no input file; DMS reads a prescribed
seawater-concentration field and dust the five prescribed soil/source fields
below, and both are inert until those are supplied. A second sea-salt scheme,
Long et al. (2011) with the Sofiev et al. (2011) SST correction (HAM
``nseasalt=7``), is selectable with ``jam_seasalt_scheme="long"``
(``echam_physics``) / ``seasalt_scheme="long"`` (``jam_aerosol_physics``); unlike
Gong, its source function does not factorise into wind-only per-class constants
(the SST correction's shape varies with particle size), so it is evaluated per
bin against the actual SST field (``forcing.sea_surface_temperature``) every
call, and it ports HAM's own fixed two-class (accumulation, coarse) AS/CS split
rather than Gong's population-size-range partition — it therefore requires the
population's ``ss`` species to carry exactly two classes of different size, the
smaller taking the AS flux (MAM4's three, including an Aitken-mode sea-salt
tracer HAM's M7 configuration does not have, do not qualify). Its scale
defaults to 1, HAM's native source; Gong's calibration below does not carry
over, and the ``echam-jam-m7`` preset sets its own (below). Anthropogenic emissions are either bulk
super-sectors with in-model differentiable speciation or CAM6/MAM4-faithful
already-speciated per-tracer fields. Dry deposition
(``jcm/physics/aerosol/jam/drydep/``) is a resistance-in-series scheme over CAM's eleven land-cover classes with
the Zhang et al. (2001) surface-collection law, with a multiplier on the
surface-collection velocity of the accumulation modes
(``DryDepParameters.acc_scale``, 1 by default; settling is not scaled); sedimentation
(``sedimentation/``) is per-moment Stokes settling with Cunningham slip; wet
scavenging (``jcm/physics/aerosol/jam/wetdep/``) is in-cloud nucleation + in-cloud impaction +
below-cloud impaction + a **re-evaporation re-injection ledger** that returns carried aerosol to the
interstitial phase where precip evaporates, and it deliberately excludes the
sedimenting cloud-ice flux from the in-cloud carrier flux.

**What ECHAM/CAM does.** Deposition mirrors ``mo_hammoz_drydep`` /
Ganzeveld (Slinn & Slinn 1980); sedimentation ``mo_ham_sedimentation``; wet
scavenging ``mo_hammoz_wetdep`` / ``mo_ham_wetdep`` (``peffwat`` / ``peffice``
re-evaporation ledger).

**Why we differ.**
- `science` (calibration) — the Gong sea-salt source is scaled by **1.53**
  (``SEASALT_SCALE_DEFAULT``, ``physics.seasalt.scale``), where the Fortran
  applies none. HAM's unscaled function emits 2057 Tg/yr at T63 L47 against the
  AeroCom median of 6280 (mean 16 600). The scale is a lever of the v3.1 joint
  fit of the JAM hosts ({doc}`../design/jam_aerosol_retune`, "The v3.1
  refit"), whose loss reads it through the total AOD, the cloud radiative
  terms and the AeroCom sea-salt burden (14.7 mg/m², with the model diversity,
  54 %, as its error). The 365-day T63 L47 year at the shipped values has a
  sea-salt burden of 21.8 mg/m², 1.5 times the AeroCom mean, with a lifetime of
  0.85 d (AeroCom 0.48), and a total AOD of 0.19 against 0.145 observed. The
  scale is a T63 L47 calibration against this host's 10 m wind and its wet
  removal and is applied at every resolution, since no other has been
  validated.
- `science` (calibration) — the ``echam-jam-m7`` preset scales HAM's Long
  sea-salt source by **1.85** and HAM's regional dust threshold vector by
  **1.16**, where ECHAM-HAM applies neither. The port's source functions match
  compiled HAM, but under this host's weak surface winds (#1058) the unscaled
  sources leave M7's sea-salt burden several times below AeroCom's and
  HAM2.3's ({doc}`../design/jam_m7_configuration`, *Dust and sea-salt
  calibration*), while the SLIM land's roughness (a tenth of the vegetation
  height) and its bucket-based dust gates raise the Saharan emission above
  AeroCom's at HAM's thresholds, so the dust vector is scaled up. Both are
  levers of the v3.1 structural refit ({doc}`../design/jam_aerosol_retune`,
  "The structural refit"), inside their ranges. They are this population's
  values: MAM4's (1.53 on Gong, 0.85 on the dust vector) belong to a
  different source function and lifetimes.
- `science` (calibration) — one wet-removal scale multiplies the stratiform
  in-cloud scavenging (``physics.wetdep.incloud_scale``), the inertial-impaction
  efficiency of the Slinn below-cloud collection (``impact_scale``) and the
  convective in-plume scavenging (``physics.conv_transport.conv_scav_scale``)
  together, where ECHAM-HAM applies none: **1.22** in the ``echam-jam`` preset
  (the v3.1 release fit) and **1.59** in ``echam-jam-m7`` (the v3.1 structural
  refit). On
  ``echam-jam`` the Slinn collection carries both stratiform and convective
  below-cloud removal; on ``echam-jam-m7`` (``jam_wetdep_scheme: ham``) it
  carries the convective share only, since HAM's Croft tables, which tabulate
  the whole collection rate with no separable impaction term, carry the
  stratiform share unscaled. The class defaults stay 1,
  so a composition built without a preset removes at ECHAM-HAM's rates. The
  DMS flux scale (``physics.dms.flux_scale``) and every convection and ice
  microphysics field keep their ECHAM-HAM / ECHAM defaults: the v3.0 retune
  swept DMS and found it a weak lever (see the design page).
- `science` (provenance correction) — dry deposition is resistance-in-series
  over CAM's eleven land-cover classes (the official CAM land-use map,
  conservatively remapped at construction) with the Zhang et al. (2001)
  impaction, interception, diffusion and rebound law; ``r_a`` uses a neutral
  log-law (a Monin-Obukhov stability correction is a noted future refinement);
  the prognostic cloud-borne phase still uses aerosol-mode collection
  velocities. This replaced an earlier ocean-only law applied over deserts and
  vegetation; see {doc}`../design/jam_soa_dust` for the source, reference
  comparisons and measured limitations.

- `differentiability` — ``gaussian_injection_weights`` (the vertical profile of
  an emission injected at a height with a Gaussian width) normalises in the log
  domain: the column maximum of the exponent ``-z²/2`` is subtracted, as a
  constant in the derivative since the weights do not depend on it, before the
  exponential and the sum. The normaliser is then at least the thickness of the
  level nearest the injection height, and the weights' derivative is bounded by
  one over a layer thickness; the plain Gaussian sums to 1e-38..1e-19 over high
  terrain, where the derivative of the quotient overflows float32. The weights
  are the plain Gaussian's. When the Gaussian underflows in every layer (an
  injection height far outside the column) the whole emission goes to the level
  nearest that height, a test made on the unshifted sum.

**Code pointers (JAM).**
- ``jcm/physics/aerosol/jam/jam_terms.py`` — ``jam_aerosol_physics`` (the ordered
  chain and its options).
- ``jcm/physics/aerosol/jam/microphysics/`` — ``mam4_data.py`` (population),
  ``mam4_jax.py`` (real MAM4 core and its adaptive-ASTEM variant),
  ``m7_data.py`` / ``m7_jax.py`` (M7 population and core), ``placeholder.py``
  (κ-Köhler core); ``species.py``,
  ``gas_species.py``.
- ``jcm/physics/aerosol/jam/activation/`` — ``arg.py``, ``arg_term.py``.
- ``jcm/physics/aerosol/jam/cloud_borne_store.py``, ``cloud_borne.py``.
- ``jcm/physics/convection/tracer_transport.py`` — ``ConvectiveTracerTransport``.
- ``jcm/physics/aerosol/jam/emissions/`` (seasalt, dms, dust, anthropogenic,
  prescribed, volcanic); ``drydep/``; ``sedimentation/``;
  ``jcm/physics/aerosol/jam/wetdep/``; ``ice_nucleation/``;
  ``optics/optics_term.py``.

#### Sea-salt and DMS emission wind

**What we do.** Both schemes read a diagnosed **10 m** wind, not the lowest
model level: ``SeaSaltEmissions`` and ``DmsEmissions`` take
``VerticalDiffusionData.wind_10m`` (see
[vertical diffusion](vertical_diffusion.md)) through
``jcm/physics/aerosol/jam/emissions/surface_wind.py::wind_10m``. Emission terms
run before vertical diffusion in the ECHAM ordering, so the value is the
previous step's — ``vertical_diffusion`` is a declared cross-step carry slot,
the same one-step lag the dust term's ``u*`` takes.

On the first step of a cold start no surface layer has been diagnosed yet (the
carry slot is zero-filled), and both schemes fall back to the lowest level for
that step, publishing a per-column flag ``wind_10m_model_level`` — 1 where the
model level was used, 0 where the diagnosed wind was — which
``ResetEmissionFluxes`` zeroes every step alongside the emission fluxes. A
resumed run carries a real 10 m wind and never takes the fallback.

**What ECHAM/CAM does.** HAMMOZ passes ``vphysc%velo10m`` to both schemes
(``mo_vphysc.f90``); Gong (2003) is fitted to ``u10**3.41`` and Nightingale
et al. (2000) to a piston velocity in ``u10``.

**Why we differ.** We do not, for the wind. The fallback is a `compute`
consequence of the operator-split ordering — the surface layer is diagnosed
later in the step than the emissions that consume it — rather than a scheme
choice, and it is reported rather than hidden.

**Status & known limitations.** The three surface-flux terms behave
differently on step 1 of a cold start, deliberately: dust emits nothing (a
saltation threshold and a log law both calibrated to 10 m have no defensible
value on a ~33 m model-level wind, so ``DustEmissions`` zeroes exactly the
columns ``wind_10m`` flags), sea salt and DMS emit from the lowest level and
flag it, and the surface term has no step-1 case because it runs after vertical
diffusion. ``check_health`` reports the chunk-mean flag and fails a chunk only
on a *persistent* fallback (``chunk_idx > 0 and frac > 0.5``), because under
interval averaging the legitimate bootstrap step and a single defective step
mid-chunk give the same value; the per-step invariant is asserted in the unit
tests instead. A single-chunk run therefore degrades to report-only.

**Code pointers.**
- ``jcm/physics/aerosol/jam/emissions/surface_wind.py`` — ``wind_10m``,
  ``MODEL_LEVEL_WIND_KEY``.
- ``jcm/physics/aerosol/jam/emissions/seasalt.py`` — ``SeaSaltEmissions``.
- ``jcm/physics/aerosol/jam/emissions/dms.py`` — ``DmsEmissions``.
- ``jcm/physics/aerosol/jam/emissions/flux_diagnostic.py`` —
  ``ResetEmissionFluxes``, ``all_flux_keys``.
- ``jcm/diagnostics.py`` — ``check_health``.

**Validation evidence.** ``seasalt_test.py`` and ``dms_test.py`` pin the
reduction against the carry state per step and the flag per column;
``jcm/diagnostics_test.py`` pins the chunk-level rule. A 30-day T63L47
integration reduces sea-salt emission by 32 % and the DMS flux by 17 % against
the lowest-level wind, with the flag reading 1/480 on the first chunk and
exactly zero on every chunk thereafter.

#### Dust emission (Tegen / HAMMOZ)

**What we do.** A port of the MPI-BGC dust scheme as HAM2 configures it
(``ndust = 4``, the default; ``ndust = 5`` additionally gates the Sahara on
the MSG-SEVIRI dust-source-activation map, HAM's own reference-run choice —
`jam_dust_preset`, below). A 191-class soil size grid spanning 0.2-1262 µm carries a
Marticorena & Bergametti (1995) threshold friction velocity ``u*t(D)``; ``u*``
comes from the diagnosed **10 m wind** through the fixed log law
``u* = vk·U10/ln(1000 cm/z0)`` with ``z0 = ndurough = 0.001 cm``, not from the
vertical-diffusion scheme. Per soil texture, four lognormal populations give the
relative surface ``srel`` (which drives the flux) and the relative mass
``srelV`` (which drives the emitted spectrum); the saltation flux is
``srel·(1+R)²·(1−R)·cd·u*³·α`` with ``R = u*t·nduscale·utsc/(feff·u*)``, and every
class ``k > 1`` sandblasts over classes ``1…k`` weighted by ``srelV``. A cell is a
mixture: ``1 − psrc`` of it keeps its mapped Zobler/East-Asian textures with the
unmapped remainder as type 1 (coarse), and ``psrc`` becomes soil type 10
(100 % silt, α = 1e-5). Emission needs ``u* ≥ 21·nduscale/feff`` cm/s and
``pot_source > r_dust_lai``; the surviving flux is multiplied by ``pot_source``
again, by ``1 − snow_cover``, and zeroed where the relative soil wetness
``forcing.soilw_rel`` (soil water as a fraction of that soil's field capacity,
ECHAM's ``ws/wsmx``) exceeds 0.99.

The emitted spectrum is integrated onto MAM4's emission windows — accumulation
``0.1 ≤ D < 1 µm``, coarse ``1 ≤ D < 10 µm``, everything coarser discarded — with
the **number** taken from the flux-weighted effective diameter *within* each
window, ``D_eff = (Σ F / Σ F/D³)^(1/3)``, not from the mode's equilibrium
``dgnum``.

**What ECHAM/HAM does.** ``mo_ham_dust.f90`` (``set_dust_data``,
``bgc_dust_initialize``, ``bgc_dust_calc_emis``, ``bgc_read_annual_fields``,
``comp_nduscale_reg``) — Tegen et al. (2002), Marticorena & Bergametti (1995)
eqs. (5)-(7), (15), (17), (28)-(33), with Cheng et al. (2008)'s East-Asian
textures and the HAM2 selection of Zhang et al. (2012) §4.1.5. The module hands
out an 8-bin size-resolved flux; the bin-to-mode step lives outside it.

**Why we differ.**
- `science` (mode mapping) — HAM emits into M7's insoluble accumulation and
  coarse modes via an offline three-lognormal fit to the *global multi-annual
  mean* spectrum (Stier et al. 2005 §2.3.4). MAM4's modes are different
  (σ 1.80 vs 1.59/2.00), and the fit throws away the soil and wind dependence the
  scheme actually produces — the sub-micron mass fraction spans 0.00004 to 0.151
  across textures. We integrate the **online** spectrum over MAM4's windows
  instead. The window edges (0.1 / 1 / 10 µm) are MAM4's convention, so HAM's
  8-bin structure is deliberately *not* reproduced — only the underlying
  191-class spectrum is. The ≥ 10 µm remainder is discarded and nothing is
  renormalised; it is published per column as ``dust_supercoarse_flux``
  because it is large (0.11-0.75 of the total). HAM discards a remainder too,
  but at a **different edge**: ``ham_m7_dust_emissions`` puts tracer 1 into
  the insoluble accumulation mode and tracers 2-4 into the insoluble coarse
  mode, so everything below its tracer-4 edge of 15.887 µm is emitted and
  tracers 5-8 (to 1300 µm) never reach the aerosol. The 10-15.887 µm slice
  between the two conventions is what a budget comparison has to account for;
  it is measured under **The one scalar jcm calibrates** below.
- `data` (snow) — HAM multiplies by ``1 − cvs`` with ECHAM's ``physc`` snow-cover
  formula (a ``tanh`` in snow depth with orographic-σ damping, a canopy-snow
  substitute and ``cvs = 1`` on glaciers). jcm has no prognostic snow depth
  (``land.py`` still zeroes its tendency), so ``1 − snowc_am`` stands in.
  ``snowc_am`` is zero on permanent ice where ECHAM sets ``cvs = 1``, which is
  harmless because ``pot_source`` is zero there.
- `data` (soil moisture) — the ``ws/wsmx > 0.99`` cut-off is unconditional in
  every HAM preset, and jcm feeds it ``forcing.soilw_rel``: ERA5's 0-7 cm
  volumetric water content divided by the HTESSEL field capacity of that
  cell's own soil type (Balsamo et al. 2009), i.e. soil water as a fraction of
  field capacity — what ECHAM's ``ws/wsmx`` means. Normalising each texture by
  its own capacity is what makes 1 mean "saturated" on sand as well as on
  clay; one global constant would read a saturated desert sand
  (θ_cap = 0.244) as 0.70 and never fire the cut-off in the cells that emit.
  Two differences from ECHAM remain, stated rather than hidden: the layer is
  the 0-7 cm one that governs saltation rather than ECHAM's whole root-zone
  bucket, and the field is a **monthly climatology** where ECHAM's is
  prognostic, which averages away individual saturation events — over the T63
  cells that pass the vegetation gate the cut-off fires on 0.77 % of
  cell-months on the climatology against 2.19 % on individual ERA5 samples of
  the same decade. A forcing file that carries no such channel leaves the
  cut-off inert and logs that it has. ECHAM's own ``wsmx`` and an ECHAM ``ws``
  exist (``T63GR15_jan_surf.nc``, ``ic_land_soil_T63GR15_*.nc``; the
  ``T127GR15``/``T255`` ``jan_surf`` files carry both as well) and at T63 agree
  with this field on magnitude over the source cells (mean 0.238 against 0.245
  in January, spatial correlation 0.46), but that ``ws`` is a single initial
  condition with no time axis. ERA5 is used instead because it carries the
  seasonal cycle and derives identically on every published grid.
- `data` (resolution) — the HAMMOZ inputs are native at T63, T127 and T255
  (the ECHAM-HAMMOZ input pool; see {doc}`boundary_conditions`), and T106 is
  conservatively coarsened from the T255 files, so every published Gaussian grid
  carries a dust source at least as fine as its dynamics. The *tuning* has not
  followed: the ``ndust = 3`` resolution polynomial carries an explicit source
  warning that ``nduscale_reg`` must be re-tuned above T63 — which applies to
  jcm's T106, T127, T255 and ne30 configurations too, and T127/T255 are
  supported-but-untuned grids by design (see {doc}`configurations`). The
  regional ``ndust = 4`` vector is likewise set only at T63; every other
  resolution, the cubed sphere included, takes the Fortran's uniform
  ``CASE DEFAULT`` 0.86. The calibrated vector exists only at T63; the
  shipped T106, T119 and ne30 JAM configurations take that untuned 0.86. There are no ne30 dust products on the data mirror at
  all, so a shipped ne30 configuration runs with the dust emission term composed
  but inert — see {doc}`boundary_conditions` for what that means for the inputs
  and for the column sampling a hand-supplied file gets.

**Status & known limitations.**
- The **``U10 = 10 m/s`` texture switch is a hard step**: above it the
  preferential source keeps type 10's flux magnitude but emits type 11's clay
  spectrum, a ~3400x jump in sub-micron mass. It is ported as the step it is, so
  ``jax.grad`` sees zero through it and it will show up in any optimisation
  (#664). ``dust_test.py`` asserts the zero gradient deliberately.
- The `u*` pre-gate (`u* ≥ 21·nduscale/feff`) omits the East-Asian threshold
  multiplier `utsc`, exactly as the Fortran does, so a preset-4 Taklamakan cell
  (`r_dust_sf13 = 0.6`) is withheld until `U10 ≈ 7.6 m/s` even though its
  per-class threshold is cleared near 4.6 m/s. The gate is meant to be a cheap
  *necessary* condition and `utsc < 1` is where it stops being one — a latent
  inconsistency in HAM, reproduced rather than silently corrected.
- The sandblasting weights sum to slightly more than 1 (the Fortran's numerator
  includes class 1 while its denominator excludes it, ~3e-5): reproduced, not
  fixed.
- The soil-type file holds two **overlapping** partitions — global Zobler
  ``type2/3/4/6`` and Cheng's Chinese ``type13..17``, summing to 1.85 over the
  Gobi. Summing all nine drives the type-1 residual to −0.85 and the flux
  negative; ``k_dust_easo = 2`` (the default) replaces such cells with the
  East-Asian textures outright, ``= 1`` zeroes them, and ``= 0`` is the branch
  the source itself labels buggy.
- The Fécan et al. (1999) moisture correction and the satellite roughness map
  are both implemented but **off by default**, matching HAM2. With
  ``ndurough = 0.001 cm = z0s`` the drag partition ``feff`` is identically 1, so
  the roughness map is read and immediately overwritten exactly as the Fortran
  does. Fécan additionally needs a gravimetric water content jcm does not carry.
- ``nduscale_reg`` is HAM's only global tuning knob and it scales the
  *threshold*, so a larger value emits **less**. The default is the T63
  free-running vector ``(1.05, 1.45, 1.45, 1.05, 1.05, 1.05, 1.45, 1.05)``;
  ``DustParameters.preset(3)`` selects Stier et al. (2005) instead. HAM tunes
  that vector twice — ``(0.95, 1.25)`` for nudged simulations against
  ``(1.05, 1.45)`` free-running — and jcm carries both, selected by
  ``physics.jam_dust_nudged``. ``null`` (the shipped value in both the MAM4
  and the M7 preset) means "follow the run": ``runners.py::_resolve_nudging_dependent_physics`` fills it from
  ``nudging.enabled``, because the nudging term is appended after physics is
  composed and the dust term cannot otherwise see it. An explicit ``true`` or
  ``false`` wins.
- **``ndust = 5``: the MSG-SEVIRI Saharan override.** HAM's own reference run
  (`setup_templates/run_examples/run_transient_echam6-hamm7`) selects
  ``ndust = 5``, not 4: everywhere the Schepanski et al. (2007, GRL; 2012, RSE)
  MSG-SEVIRI dust-source-activation frequency (``forcing.dust_msg``, HAM's
  ``mat_msg``, in [0, 1]) is positive, the cell's Zobler/East-Asian soil
  mixture (``mat_s1..mat_s6``) is zeroed in favour of it: `0 < dust_msg < 0.01`
  zeroes the preferential source too (the cell emits nothing from this term),
  `dust_msg ≥ 0.01` forces the full preferential-source spectrum
  (``psrc = 1``). This override block (`mo_ham_dust.f90:685-740`) is
  wind- and soil-moisture-**independent** — it runs once, at annual-field
  read time — so it is validated once, against the compiled, unmodified
  Fortran, in `jcm/data/test/echam_cloud_reference/hamdustmsg.npz`
  (`dust_test.py::MSGSourceTest`); the shared saltation/threshold chain it
  feeds is `ndust = 4`'s own, unchanged. The override shares `ndust = 4`'s
  East-Asia soil replacement (`k_dust_easo = 2`) but runs AFTER it and does
  not special-case the interaction: a cell that is both East-Asian and
  MSG-active (geographically disjoint in practice — the map is Saharan) has
  its East-Asia-replaced residual zeroed by the MSG block while its
  East-Asian texture fractions themselves are untouched, which can drive the
  *reported* residual negative exactly as HAM's own literal
  `mat_s1 - mat_s2 - ... - mat_s17` arithmetic would — reproduced, not
  clipped. The MSG map is the mirror's `dust_msg_sources` bundle
  (`jcm/data/mirror/dust.py`). Only `ndust = 5` reads it, so
  `forcing.dust_msg_file` defaults to `null` and an `ndust = 5`
  configuration sets it to `auto` (as `t63-echam-jam` does).
- **The one scalar jcm calibrates.** ``NDUSCALE_JCM_T63_SCALE`` multiplies the
  whole ``ndust = 4`` T63 vector, and is exposed per run as
  ``physics.jam_dust_nduscale_scale``. It is one number rather than eight
  because HAM's eight regional parameters cannot be identified from a
  global-mean and a zonal-mean dust AOD: the regional *ratios* stay HAM's and
  only the level moves. ``ndust = 5`` shares ``ndust = 4``'s T63 regional
  vector bit-for-bit (`get_dust_namelist_defaults`'s ``CASE (4, 5)``), and the
  scale itself corrects a mismatch between jcm's simulated 10 m wind climate
  and the one HAM's vector was tuned against — a property of the host model,
  not of which soil-source variant is active. It is a calibration of the MAM4
  configuration's dust AOD with no counterpart in ECHAM-HAM, so the
  ``echam-jam-m7`` preset sets its own, 1.16, fitted with the rest of its
  structural refit (``ndust = 5`` shares the vector; see *Why we differ* under the emission
  schemes above). It applies at T63, the only resolution ``nduscale_reg`` is tuned at; a
  composition built at another resolution (the shipped T106, T119 and ne30
  JAM configurations included) keeps HAM's untuned ``0.86``.

  **The parent model's budget, converted to this port's size window,** is the
  reference the shipped value is read against. ECHAM6.3-HAM2.3 emits 1221 Tg/yr present-day and 923
  pre-industrial at T63 (Krätschmer et al. 2022, Clim. Past 18, 67, §3.1 and
  Table 2). That number is the mass that reaches the aerosol — the paper's
  emissions go "either into the insoluble accumulation mode (mmr 0.37 µm) or
  the insoluble coarse mode (mmr 1.75 µm)" and "emissions into the
  super-coarse mode are neglected" — which in the code is
  ``ham_m7_dust_emissions`` summing BGC-dust tracer 1 and tracers 2-4, i.e.
  every class below **15.887 µm**. (HAM's own ``flux_a10`` budget diagnostic
  selects the same four tracers: it keeps those whose ``dpk`` is under 10, and
  ``dpk`` is the geometric-mean *radius* of the tracer's bin, so its "< 10 µm"
  label is the one place HAM's published figure is loosely named.) The
  conversion to this port's D < 10 µm window is therefore a single slice: over
  the full T63 year, re-running the emission with the coarse window widened to
  15.887 µm puts **47.4 %** of HAM's window in 10-15.887 µm (49.7 % over
  N Africa, 48.1 % Middle East, 37.2 % Asia, 35.7 % N America). The
  HAM-equivalent D < 10 µm target is thus **1221 × 0.526 = 642 Tg/yr**
  present-day, and 485 pre-industrial.

  Two further points of reference, neither of them a like-for-like target.
  AeroCom phase I gives a median of 1123 Tg/yr across 15 models with a spread
  of roughly 500-4400 (Huneeus et al. 2011, ACP 11, 7781) and, in the
  component intercomparison, a median of 1640 (mean 1840) Tg/yr over 14 models
  (Textor et al. 2006, ACP 6, 1777, Table 10), but the members use different
  upper size cut-offs, so these measure inter-model spread rather than a value
  to hit. Kok et al. (2021, ACP 21, 8169, Table 1, "All source
  regions") put the AeroCom ensemble at 1.7 (1.2-3.1) × 10³ Tg/yr and their
  own observationally-constrained inverse model at **4.7 (3.4-9.1) × 10³
  Tg/yr** for dust with *geometric* diameter ≤ 20 µm. Their window is twice
  this one's and their central value is seven times HAM's converted budget,
  which is their point: models, this one included, carry far less coarse dust
  than the observations support. It is a statement about the size range being
  compared, not a bound this port can be scored against.

  The release gate ``DUST_EMISSION_TG_PER_YR`` is **400-2600 Tg/yr**. It
  spans the parent model's converted values (485 pre-industrial, 642
  present-day) and the shipped calibration's years: 1614 Tg/yr in the
  ``echam-jam-t63-l47`` release year and 1019 in the ``echam-jam-t63-l95``
  year. For the ``echam-jam-m7`` configuration the same statistic covers M7's
  own size window (its AI and CI modes, to the ``M7_CI_UM`` edge in
  ``jcm/physics/aerosol/jam/emissions/dust.py``), which is HAM's, so
  no window conversion applies: its references are the HAM2.3 budgets
  directly, 1124 Tg/yr (Tegen et al. 2019) and 1221 (Krätschmer et al. 2022),
  and its confirmation year emits 864 Tg/yr (1237 in the year before it on
  the same land, at nearly the same levers: a few events set a year's
  total). The upper edge is 1.6 times the
  JAM-MAM4 year, against a run-to-run spread of about 6 %; the band as a whole
  spans a factor of 6.5, which is why it is exempt from the regression tier.
  It is the check that dust has neither vanished (HAM's untuned threshold
  gives 5.7 Tg/yr here) nor run away (the same parent model's
  last-glacial-maximum run emits 5159 Tg/yr in HAM's own size window, about
  2700 in this one, 4 % above the upper edge, which is why the band is no
  wider).

  **The gate is scored on the run directory's whole trailing year, not on
  whatever window ``--last-n`` was asked to score.** The band's anchors are
  whole-year totals. A mean burden over a window that includes a cold start's
  dust-free spin-up months is biased low; this statistic integrates a
  whole-year flux and has no corresponding bias to correct for. Reading the statistic from a
  ``--last-n`` slice short of a year would therefore not make it more
  representative, only shorter; ``tools/release_validation/
  aerosol_stats.py``'s ``annual_window_bounds`` reads the run directory's
  last 365 days (or the whole directory, if it holds less) for this one
  statistic regardless of ``--last-n``, while the drift, ledger and burden
  statistics above keep reading whatever window was asked for. The reported
  statistic set carries this window's length alongside the statistic
  (``dust_window_days``, next to the ``record_days`` the drift/ledger window
  used), so a reader of ``health.py``'s JSON report or its printed table can
  tell the two windows apart rather than assuming they match.

  **The value is 0.85, set on the SLIM land.** The v3.1 joint fit of the JAM
  hosts ({doc}`../design/jam_aerosol_retune`, "The v3.1 refit") gave 0.720 on
  the prescribed-moisture land. SLIM's roughness (a tenth of the vegetation
  height) and its bucket-based gates raise the source-region wind and the
  emitting area, and an equilibrated ``echam-jam-t63-l47`` year at 0.720 emits
  2703 Tg/yr with a burden of 98 mg/m². Two equilibrated years (0.720, and
  0.80 with 1910 Tg/yr and 63 mg/m²) give an annual response log-linear in the
  scale, -4.3 per unit for the emission and -5.5 for the burden, and 0.85 puts
  the burden inside the release band at both vertical resolutions. The 365-day
  ``echam-jam-t63-l47`` year at it emits 1614 Tg/yr of D < 10 µm dust (AeroCom
  median 1640 at mixed size cut-offs; the parent model's converted budget is
  642) with a burden of 55.5 mg/m² (AeroCom mean 37.6, median 40.2) and a
  lifetime of 6.1 d (AeroCom 4.1); the ``echam-jam-t63-l95`` year emits 1019
  Tg/yr with 32.7 mg/m² and 5.9 d. At L47 the emission is AeroCom's and the
  burden is above it because the lifetime is long, which a threshold scale
  cannot move: the host's other levers keep the v3.1 fit's values and are not
  refitted on the SLIM land ({doc}`../design/jam_aerosol_retune`, "The
  structural refit"). The value rests on annual means because one season
  misjudges a threshold: from 0.720 to 0.80 the January emission rate falls by
  63 % and the annual emission by 29 %, the boreal spring and summer sources
  sitting further above their thresholds than January's. Emission
  samples the far tail of the wind distribution, so the scalar moves with the
  host's wind and cover climate and is fitted to a run of the current tree
  rather than inherited. What is left of
  the dust error is the regional source balance (in the review of the
  earlier-tree sweep arms that reached the observed global dust AOD, the
  modelled-to-observed regional dust AOD of the best arm was 0.84 in January
  and 0.51 in July over the Sahara/Sahel, 1.65 and 1.88 over Arabia, 3.9 and
  1.1 over Asia and 4.1 and 0.38 over Australia) and the season: against SLSTR
  the model is too dusty in January at 20-40°N and over Australia and too clean
  in July. A global scalar moves neither.

  The same scheme driven offline with ERA5 6-hourly 10 m winds regridded to
  T63 — every other input the model's own — gives 125 Tg/yr at 1.00, 421 at
  0.80, 1024 at 0.65 and 2540 at 0.50 annually, with April/annual running 1.05
  to 1.33. Two things follow. HAM's published threshold is ~5x short of the
  642 Tg/yr that is the parent model's own budget in this size window **even
  on a perfect wind field**, so the retune is required by the threshold and
  not only by a host-model wind bias. And jcm needs a lower multiplier than
  ERA5's winds would, because its wind tail is thinner: over the same T63 April
  source cells the two agree on the mean (3.98 m/s against 4.00) and diverge
  in the tail, 0.69 % of cell-samples above 7.62 m/s against ERA5's 4.41 %,
  and 0.003 % against 0.332 % above 10.52 m/s (the saltation onsets at
  ``nduscale`` 1.05 and 1.45). Both samples are instantaneous, over the
  cells that pass the vegetation gate; a time-mean wind cannot resolve an
  exceedance frequency at all, which is why a run that samples the wind saves
  ``vertical_diffusion.wind_10m`` through ``run.snapshot_variables`` rather
  than as a chunk mean.

- HAM's nudged/free-running split of ``nduscale_reg`` earns its keep in jcm
  too, which is why both vectors are carried. Holding the threshold fixed and
  changing only the nudging (at a threshold scale of 0.5), a 30-day member
  relaxed toward ERA5 emits 549 Tg/yr against 1158 free-running — while two
  free members differing only in start date give 1158 and 1085, a 6 % spread.
  The nudging signal is eight times that spread, and it acts through the wind
  the emission reads: the
  nudged member's 10 m wind over the source cells is weaker throughout
  (mean 3.60 m/s against 3.97, 18.1 % of samples above 4.93 m/s against
  27.5 %), even though ``nudging/era5.yaml`` relaxes winds only and excludes
  the two lowest levels. HAM's nudged vector is 0.905x its free-running one,
  i.e. a lower threshold and more emission — the same sign as this deficit.

**Code pointers.**
- ``jcm/physics/aerosol/jam/emissions/dust.py`` — ``DustEmissions``,
  ``DustParameters``, ``threshold_friction_velocity``,
  ``soil_size_distributions``, ``emission_weight_matrix``, ``SOIL_TABLE``,
  ``MIXTURE_ROWS``, ``DUST_SUPERCOARSE_KEY``.
- ``jcm/forcing.py`` — ``read_dust_source``, ``read_dust_preferential``,
  ``read_dust_soil_types``, ``read_dust_regions``, ``read_dust_roughness``,
  and the ``soilw_rel`` channel.
- ``jcm/forcing_assembly.py`` — ``_attach_dust``.
- ``jcm/data/mirror/dust.py`` — ``build_dust_product``;
  ``jcm/data/mirror/bundles.py`` — ``translate_land``, ``HTESSEL_THETA_CAP``.
- ``tools/release_validation/aerosol_stats.py`` —
  ``DUST_EMISSION_TG_PER_YR``, the release band on the annual budget.

**Validation evidence.** ``dust_test.py`` pins ``u*t`` at eight diameters
against MB95 (1091.08 cm/s at 0.2 µm to 66.30 at 1262 µm, minimum 20.4502 at
76.04 µm), the emission onset at ``U10 = 6.2377 m/s``, the single-class flux
chain (soil type 2, ``u* = 40 cm/s``, ``D = 20 µm`` → 4.4758e-10 g cm⁻² s⁻¹),
the matrix form of the sandblasting redistribution against a direct
transcription of the Fortran loops for all twelve mixture rows, the East-Asia
overlap guards, the region vector, the snow and saturation cut-offs, the
emitted ``D_eff`` (0.5698 / 1.9125 µm for a medium soil, against MAM4's own
0.310 / 5.64 µm), the gradients through α and ``nduscale_reg``, and the shipped
threshold scale (0.85).

#### Volcanic SO₂

**What we do.** Both JAM presets (``jam_volcanic``) emit two volcanic SO₂
sources from one grid-free product, ``forcing.volcanic_file``
(``products/volcanic_so2_cmip.nc``), whose point sources are mapped onto the
model's columns when the forcing loads. Each source's mass rate is divided by
the area of the cell it falls in, so the model's own global integral returns
the inventory's mass on any grid.

- **Continuous degassing** is the AeroCom continuous-degassing inventory
  (Dentener et al. 2006) as CESM2 builds it for CMIP6: 12.6 Tg S/yr (25.2 Tg
  SO₂/yr), constant in time. That is Diehl's ``volc_continuous`` (after Andres &
  Kasgnoc 1998) scaled ×2.6325 to include the non-SO₂ sulfur and Textor's ×1.5
  correction for an underestimate. CESM's build spreads each volcano evenly
  over the 500 m layers from two-thirds of its vent altitude up to the vent
  (0–10 km a.s.l.; mass-weighted mean 2.2 km). Each inventory layer is split
  over the model layers it overlaps in geopotential height a.s.l. A share below
  the model's smoothed surface goes into the lowest layer.
  - 2.5 % is emitted as primary sulfate, the share CESM's files carry as SO₄:
    by mass, MAM4's ``primary_split`` (half Aitken, half accumulation), and on
    M7 HAM's default sector class (half soluble Aitken at 30 nm, half soluble
    accumulation at 75 nm).
  - The rest goes to ``g_so2``.
- **Eruptions** are the CMIP7 ``utsvolcemis`` list (UOEXETER-CMIP-2-2-1; Aubry
  et al. 2026), 463 eruptions from 1750 to 2023, injected as the dataset paper
  recommends:
  - over the 24 hours of the eruption's UTC day;
  - in the column containing the volcano;
  - with the profile ``exp(−((z − H)/D)²)`` around the injection altitude
    ``H`` a.s.l. (``D`` the inventory's depth), integrated exactly over each
    layer.

  Eruptions emit SO₂ only. The model calendar picks each year's eruptions;
  ``forcing.volcanic_eruption_year`` instead replays one year's every model
  year.

The degassing and eruption scales and the primary-sulfate fraction are
differentiable parameters (``volcanic_params``), as are the forcing's injection
heights.

**What ECHAM/CAM does.** CESM2 reads the same degassing build as 3-D external
forcings, 97.5 % as SO₂ and 2.5 % as SO₄ in its ``a1``/``a2`` modes (with
the particle number of a single 0.134 µm size, where JAM uses each mode's own).
ECHAM-HAM reads the AeroCom volcanic inventory (Dentener et al. 2006),
continuous and explosive. The
AeroCom AP4-CTRL protocol asks models to inject SO₂ from Carn (2022) rather
than prescribe stratospheric aerosol; the CMIP7 list's satellite era is
Carn's MSVOLSO2L4.

**Why we differ.**
- `science` (inventory) — degassing reads CESM2's CMIP6 build of the AeroCom
  continuous inventory rather than HAM's own input files (maintainer decision,
  2026-11-02): the same AeroCom total, with CESM's vertical spread below each
  vent. It is the CMIP input that sits beside the CEDS and BB4CMIP7 emissions
  JAM reads.
- `science` (vertical placement) — CESM's layers are 500 m altitudes a.s.l.,
  which its file stores as the pressures ``1013.25·exp(−z/7600)`` hPa over a
  fixed surface. A volcano whose vent is below the model's surface at that cell
  emits into the lowest layer instead of being lost.
- `compute` — one point-source file serves every resolution and the pySES
  columns, and no daily eruption field is stored: the term selects the day's
  eruptions from ``forcing.solar``.

The design, the sources' magnitude and their measured effect on the aerosol
forcing are in {doc}`../design/jam_volcanic_so2`.

**Code pointers.**
- ``jcm/physics/aerosol/jam/emissions/volcanic.py`` — ``VolcanicEmissions``,
  ``VolcanicParameters``, ``layer_overlap_fractions``,
  ``gaussian_layer_fractions``.
- ``jcm/forcing.py`` — ``read_volcanic_emissions``, ``gaussian_grid_columns``;
  ``jcm/forcing_assembly.py`` — ``_attach_volcanic``;
  ``jcm/dycore/pyses/forcing.py`` — ``attach_jam_forcing``, and
  ``jcm/dycore/pyses/physics_grid.py`` — ``FVPhysicsGrid``, for pySES.
- ``jcm/data/mirror/volcanic.py`` — ``build_volcanic_product``.

### Aqueous sulfate chemistry: in-cloud SO₂ oxidation

**What we do.** ``AqueousSulfur``/``_aqueous_so4``
(``jcm/physics/aerosol/jam/chemistry/aqueous.py``) is a full port of
``mo_ham_chemistry.f90::ham_wet_chemistry`` (Feichter et al. 1996): both the
H₂O₂ and the O₃ oxidation pathways are integrated over ``niter=5``
sub-steps with the cloud-droplet pH solved each sub-step from the
sulfate/SO₂ charge balance. It runs in the post-cloud block, alongside wet
deposition, and is shared by every JAM composition (MAM4, M7 and the
placeholder core). Five of its module constants carry r7492's own
compiled values rather than a recomputed/rounded equivalent: the SO₂
Henry's-law pair (``_H_SO2_0, _H_SO2_ACT = 1.36, 4250.0`` —
``speclist(id_so2)%henry``, ``mo_ham_species.f90:181``; the dominant term in
the routine's sulfate yield), the gas constant (``_ZRGAS = 8.2e-2``,
``mo_ham_chemistry.f90:209``), Avogadro's number and its separately-rounded
``xtoc``/``ctox`` factor (``_AVO``/``_AVO_XTOC``,
``mo_physical_constants.f90:58``), and SO₂'s molar mass (``_MW_SO2 =
64.0643``, ``mo_ham.f90:310``). The routine's ``xtoc`` conversion for the
produced-sulfate mass consistently uses the ``mw_so4`` function parameter
below rather than a module constant.

**What ECHAM-HAM does.** ``mo_ham_chemistry.f90::ham_wet_chemistry``.

**Why we differ.** ``science`` — SO₄'s own molar mass is the population's
rather than one r7492 literal: jcm's MAM4-MOM value (115 g/mol, ``_MW_SO4``)
for MAM4, a jcm species-table choice and the one constant in the routine that
does not carry r7492's own value, and HAM's 96.0631 g/mol for M7.
``AqueousSulfur`` passes it as the ``mw_so4`` parameter from
``spec.species_props("so4")``, and the produced sulfate's ``xtoc`` conversion
uses the same value. The MAM4 value is a **deliberate choice on the
``echam-jam``/MAM4 default path** (maintainer decision 2026-10-06), not an
oversight.

**Status & known limitations.** ``_aqueous_so4`` matches the compiled,
unmodified ``ham_wet_chemistry`` at float64 rtol=1e-12 on every one of 16
designed reference cells (``jcm/data/test/echam_cloud_reference/
hamaqueous_M7.{npz,README.md}``), both as the bare kernel with M7's SO₄
molar mass and as the full ``AqueousSulfur`` term on ``M7_SPEC`` (HAM's
number-fraction AS/CS split included). That split puts the sulfate on
interstitial number, as HAM does, so it requires a population without an
explicit cloud-borne phase; ``AqueousSulfur`` refuses the combination.

**Code pointers.**
- ``jcm/physics/aerosol/jam/chemistry/aqueous.py`` — ``_aqueous_so4``,
  ``AqueousSulfur``.

**Validation evidence.**
``jcm/physics/aerosol/jam/chemistry/aqueous_hamaqueous_reference_test.py``.

### Aerosol removal: below-cloud scavenging, settling, and the removal chain

**What we do.** Below-cloud impaction is CAM's Slinn coefficient, not a
size-power law: ``Λ = sol_factb · Λ₁(D_wet) · R`` with ``R`` the precipitation
flux (kg m⁻² s⁻¹ ≡ mm s⁻¹) and ``Λ₁`` in 1/mm the collection-efficiency integral
``E = min(E_brown + E_intercept + E_impact, 1)`` over a raindrop spectrum and the
mode's lognormal, evaluated separately against number and volume weights so the
two moments carry their own coefficient. ``Λ₁`` is tabulated per mode over the wet/dry
diameter growth ratio and read back by differentiable log-linear
interpolation; the knob-independent part of the kernel is built once in
float64 and the knob-dependent completion is evaluated in the traced step,
so the two collection knobs below stay differentiable. ``sol_factb`` is a differentiable
parameter at CAM's namelist default 0.1 for interstitial aerosol and structurally
zero for the cloud-borne phase, which is in-droplet by definition. Two further
differentiable knobs sit on the collection integral itself — ``mu_water_air``
(Slinn's water/air viscosity ratio, 60) and ``impact_scale`` (a multiplier on
the inertial-impaction efficiency, 1) — because impaction is the least
constrained part of the scheme; both default to CAM as written. The stratiform
carrier is not cloud-weighted, because the swept precipitating volume cancels
against the in-precip-area rain rate. The interstitial aerosol in the cloud is
therefore collected by the falling precipitation and, as well, by the cloud
droplets and crystals (see [in-cloud impaction
scavenging](#in-cloud-impaction-scavenging)). ECHAM-HAM applies its own
below-cloud term to the clear part of the box only (``pxtp10·pclc``), so there
the cloudy interstitial aerosol meets one collector; in-cloud impaction is small
enough (see that section) that the overlap does not matter. The convective
carrier acts in HAMMOZ's updraft-area footprint (see [convective tracer
transport](#convective-tracer-transport--in-plume-scavenging)).

`WetScavenging(scheme="ham_below_cloud")` is an alternative to the CAM/Slinn
pathway above for the STRATIFORM carrier only: ECHAM-HAM r7492's own
`nwetdep=3` scheme, a bilinear lookup against Betty Croft's aerosol
size-dependent rain and snow collection tables (`mo_ham_wetdep.f90::bc_rain`/
`bc_snow`, `mo_ham_wetdep_data.f90`), weighted by the stratiform
precipitating-area fraction and the in-cloud rain/snow flux the cloud scheme
publishes on request (`configure_wetdep_hydro_diagnostics`). The convective
below-cloud pathway and every in-cloud pathway are unaffected by this
selector; see
{ref}`below-cloud scavenging <ham-below-cloud-scheme>`
for the scheme and its two reference-harness findings.

**Why we differ** (below-cloud rain lookup). `science` — two defects of r7492's
`bc_rain` lookup are corrected (`jam_below_cloud_lookup=ham`, the default;
`ham_r7492` reproduces the compiled routine). `bc_rain` fills the two
off-diagonal interpolation corners transposed relative to `scavcoef_bilinterp`,
as `ic_scav_imp` does, so the result is not an interpolation of the table and an
axis at its table end is not interpolated at all. Below ~0.0032 mm/h both
rain-rate indices clip to the zero-rain node, so the removal is 0 there instead
of following the interpolation to the first node (0.01 mm/h). The aerosol-radius
pair is the table's own bracket, as in the in-cloud lookup above. With the
corrections the rain lookup is the bilinear interpolant of the tables. Over
0.0004-3.6 mm/h and wet radii of 0.01-10 µm the corrected rate is 0.56-2.0 times
the r7492 one (5th-95th percentiles, median 0.96), and below 0.0032 mm/h it is
no longer 0. `bc_snow` reads one table row; only its radius pair changes.

`scheme="ham"` also replaces the stratiform in-cloud nucleation pathway with
ECHAM-HAM's own aerosol-size-dependent `ic_scav_nuc` (jax-gcm#1017): a per-mode
critical-radius inversion against the step's in-cloud droplet or crystal number,
for the three M7 soluble activating modes only. In-cloud impaction is the shared
`ic_scav_imp` of [in-cloud impaction scavenging](#in-cloud-impaction-scavenging)
under every selector, summed with the nucleation fraction per phase and capped at
one as `get_icscavfrac` does, so `scheme="ham"` with the default
`jam_incloud_impaction=ham` is HAM's full `nwetdep = 3`. `"ham_below_cloud"` is a
separate, narrower selector (below-cloud only). See
{ref}`HAM in-cloud nucleation scavenging <ham-nucleation-scavenging>` for the
formulas, the two supported activation pairings (HAM's own ARG or
Lin & Leaitch) and the validation scope.

The default `scheme="jcm"` instead weights its stratiform nucleation
removal (the explicit cloud-borne reservoir, or the implicit
activated-fraction treatment without one) by ECHAM-HAM's *mode-wise*
fraction — `get_icscavfrac`'s OTHER option, `kscavICtype = 2`, independent
of aerosol size or activation state — rather than `ic_scav_nuc`'s
size-dependent one; see [cloud-borne aerosol store](#cloud-borne-aerosol-store)
above and {ref}`mode-wise stratiform nucleation fractions
<jcm-stratiform-nucleation>` for the mapping and the motivating AeroCom
black-carbon finding. `stratiform_nucleation="activated_fraction"` keeps
the previous, uncapped weighting.

CAM's coarse-mode asphericity drag factor (0.8, Huang et al. 2020,
doi:10.1029/2019GL086592) reduces gravitational velocity for both number and
mass, including its contribution to the impaction Stokes number. As in CAM,
this applies to the internally mixed coarse mode, so the sea-salt response
must be validated alongside dust. It leaves the modal width and optical
shape unchanged.

Stokes settling and the Slinn quasi-laminar resistance are evaluated at the
**wet** particle's density, the mass-weighted mixture of dry material and
condensed water ``ρ_wet = (ρ_dry + (g³ − 1)·ρ_w)/g³`` with ``g`` the κ-Köhler
growth factor, so the density and the radius describe the same particle.

The three removal terms are **operator-split**: sedimentation, then dry
deposition, then wet scavenging, each acting on the working copy its predecessors
left, reconstructed from the running tendency the driver publishes on both its
whole-grid and column-vectorized hosts. The reconstruction folds in every term
already run in the step, not only the removal chain — emissions, convective
tracer transport, sulfur chemistry, the microphysics core and activation all
precede sedimentation in the chain — so aerosol emitted or formed this step is
present to be removed and aerosol convection has exported is not. Each term
removes at most what it sees, so the chain cannot remove more than the cell
holds.

``dry_<species>`` is the column-integrated settling **plus** turbulent/Brownian
surface removal, ``wet_<species>`` the scavenging net of re-evaporation; each term
integrates its own tendencies, so the ledger is the mass the terms actually took
rather than a separately-derived flux. The physics interface applies no
positivity cap to aerosol or gas tendencies: those carry conservative
redistributions and paired transfers, and a per-cell cap would clip one side of a
conserved pair and create column mass. Bounding removal where it is produced is
what makes a cap unnecessary.

**What ECHAM/CAM does.** The coefficient and its tabulation are CAM
``aero_model.F90::calc_1_impact_rate`` (Slinn collection efficiency; Marshall-Palmer-like
drop spectrum) with ``modal_aero_bcscavcoef_init`` / ``modal_aero_bcscavcoef_get``
(20 growth-ratio nodes spaced ``log(1.25)``, evaluated at 273.16 K / 750 hPa and
the mode's first-species material density, clamped below the grid and linearly
extrapolated above); the grid-mean rate is ``wetdep.F90::wetdepa_v2``'s
below-cloud term with ``sol_factb`` = ``sol_factb_interstitial``. Wet density is
CAM ``modal_aero_wateruptake``'s ``wetdens``, the density
``modal_aero_depvel_part`` pairs with the wet radius. Sequential application of
each removal process to an updated working copy is the ECHAM/CAM operator split.

**Why we differ.**
- `compute` — ``Λ₁`` is tabulated per mode at construction rather than evaluated
  per cell, exactly as CAM tabulates it: the integral is a 50×51 double sum whose
  per-cell evaluation would dominate the physics cost. The runtime lookup is the
  differentiable part.
- `science` (documented deviation) — two harmless departures from
  ``modal_aero_bcscavcoef_get``: the lookup always interpolates rather than
  short-circuiting a growth ratio within 1 % of unity to the base node, and there
  is no ``isprx`` precipitation mask because ``Λ ∝ R`` already vanishes without
  precipitation.
- `differentiability` — the operator split reconstructs the working copy from the
  driver's running tendency instead of mutating state mid-step, so the chain stays
  a pure function of the step-start state and its tendencies.

**Status & known limitations.** CAM's fallback when ``sol_factb_interstitial`` is
left unset — the mode's mass-weighted hygroscopicity — is not ported; the scalar
namelist default is used, which is the path every supported CAM configuration
takes. That fallback would give sea salt a solubility factor above one. The
operator split is order-dependent by construction; the order is the composed one.
Tracer vertical diffusion and convective transport still read the step-start
state in parallel, so their summed redistribution can leave a donor cell
negative. Nothing in physics removes that: the negative persists through the
dynamics step and is cleaned on the way back INTO physics by the dycore-side
``filters.MassConservingPositivity`` — a column-mass-conserving hole-filler, on
by default for JAM runs (``diffusion.tracer_positivity: auto``) and wired into
the dinosaur backend only. Under pySES, which floors water vapour alone, and
with the filter switched off, the negative simply persists and stays visible to
the mass-budget gauge. The filter is a guard at the boundary, not
positivity-preserving tracer transport. Ice
sedimenting to the surface as snow carries no aerosol removal, matching CAM,
which has no ice-phase aerosol scavenging.

**Code pointers.**
- ``jcm/physics/aerosol/jam/wetdep/impaction.py`` — ``impaction_scavenging_rates``
  (the Slinn integral), ``build_impaction_table``, ``bcscavcoef`` (the lookup).
- ``jcm/physics/aerosol/jam/wetdep/wetdep_term.py`` — ``below_cloud_rate``,
  ``conv_precip_cover``, ``conv_below_cloud_rate``, ``WetDepParameters``
  (``sol_factb``, ``conv_updraft_velocity``).
- ``jcm/physics/aerosol/jam/sedimentation/sedi_term.py`` — ``stokes_velocity``,
  ``moment_radius``.
- ``jcm/physics/aerosol/jam/drydep/resistances.py`` — ``deposition_velocity``.
- ``jcm/physics/aerosol/jam/microphysics/placeholder.py`` —
  ``equilibrium_modal_state`` (wet density from the κ-Köhler growth factor).
- ``jcm/physics/aerosol/jam/removal_split.py`` — ``split_view``.
- ``jcm/physics/composable_physics.py`` —
  ``ComposablePhysics._compute_tendencies_3d``,
  ``ComposablePhysics._compute_tendencies_columns`` (both publish the running
  tendency).
- ``jcm/physics/aerosol/jam/emissions/flux_diagnostic.py`` —
  ``accumulate_deposition_fluxes``.
- ``jcm/physics_interface.py`` — ``verify_tendencies``.

**Validation evidence.** ``impaction_scavenging_rates`` reproduces CAM's own
compiled ``calc_1_impact_rate`` to eight significant figures at eight
(diameter, σ, density) points, pinned in
``jcm/physics/aerosol/jam/wetdep/impaction_test.py`` (``CAM_REFERENCE``); the same
file pins the Greenfield minimum in 0.05–0.5 µm, saturation with size, and
``check_vjp``/``check_jvp`` on a size scale.
``jcm/physics/aerosol/jam/removal_split_test.py`` asserts the composed chain never
removes more than the cell holds and that ``dry_*`` + ``wet_*`` equals the chain's
interstitial + cloud-borne mass change.
``jcm/physics/aerosol/jam/microphysics/placeholder_test.py`` pins the wet-density
mixture against the κ-Köhler growth factor. A 30-day T63L47 A/B against the
un-fixed removal chain gives a sea-salt lifetime of 0.50 d (observed 0.4–1 d) and
a 32 % wet / 68 % dry+sedimentation pathway split against HAM's published ~30/70;
accumulation-mode sulfate and black carbon are unchanged, as expected for a mode
sitting in the Greenfield gap.

JAM microphysics, chemistry, removal, optics and ice nucleation consume the
sequential working aerosol population: earlier tracer tendencies are folded
into the step-start tracers, while cloud-borne updates are integrated once in
their carry. After MAM4 condensation, ageing and coagulation, the adapter
diagnoses the updated mass/number lognormal size relation and equilibrium water
for downstream removal and optics. It does not repeat the time-dependent
`calcsize` adjustment. `science` — mass, number and geometry must describe the
same population at each process; the reference relation is CAM
`modal_aero_calcsize`, with Köhler equilibrium from MAM4 `wateruptake`.
Separate `sed_du` and `turb_dry_du` diagnostics attribute the combined `dry_du`
loss to gravitational settling and turbulent surface collection. See
[SOA and dust design](../design/jam_soa_dust.md).

## HAM M7 modal aerosol

A second population on the same, core-agnostic JAM harness: ``echam-jam-m7``
(``jcm/config/physics/echam-jam-m7.yaml``) runs the ordered process chain
described above with ECHAM6.3-HAM2.3's own **M7** aerosol model instead of
CAM's MAM4 — a different population (``M7_SPEC``), a different microphysics
core, and a set of HAM-faithful process variants the preset turns on. The
harness, the emission/deposition/sedimentation/scavenging/transport
machinery and the activation→ice-nucleation coupling above are unchanged;
this section covers what M7 adds or does differently. Design and the full
reference table: {doc}`../design/jam_m7_configuration`.

### M7 population and core

**What we do.** ``M7_SPEC`` (``jcm/physics/aerosol/jam/microphysics/m7_data.py``)
is HAM's seven log-normal modes (NS, KS, AS, CS soluble; KI, AI, CI
insoluble), each with HAM's own σ_g (1.59 fine, 2.0 coarse), species
membership and ``csr_conv``/``caccso4``, and HAM's own species table (``so4`` at
96.0631 g/mol, not MAM4's 115 g/mol ammonium bisulfate; a new ``oc`` token
distinct from MAM4's ``poa``, since HAM's OC tracer holds primary and
biogenic organic matter alike with ``nsoa = 0``). ``cloud_borne = False``: HAM
scavenges interstitial aerosol by its activated fraction rather than
carrying an explicit cloud-borne phase. The microphysics is the complete
native ``m7`` call, through an adapter (``M7JaxMicrophysics``,
``jcm/physics/aerosol/jam/microphysics/m7_jax.py``) over the upstream
``m7-jax`` package (the ``jcm[m7]`` extra, ``m7-jax`` 0.2.0) —
``calcsize``-equivalent
sizing, κ-Köhler hydration against
the authentic ``lut_kappa.nc`` table, binary/ion-mediated nucleation,
coagulation and the cloud-free modal redistribution, all in M7's own units
(SO₄ in molecules cm⁻³, other species in µg m⁻³, number in cm⁻³) so every
HAM threshold (``cmin_aernl``, ``cmin_aerml``, …) stays at its native value. The
adapter reproduces ECHAM's operator-split call exactly: it builds M7's
input from ``state + running_tendency·Δt``, passes the H2SO4 gas at its
step-start value with the accumulated tendency as the production rate
(ECHAM's ``zgso4m1``/``zdgso4``), and returns ``(x_M7 − (x₀ + run·Δt))/Δt`` so the
step's summed tendency is ``(x_M7 − x₀)/Δt``.

**What ECHAM-HAM does.** ``mo_ham_m7ctl.f90`` (mode table), ``mo_ham.f90``
(species, ``nham_subm = HAM_M7``), ``mo_ham_subm.f90::ham_subm_interface`` (the
host↔core boundary this adapter reproduces).

**Why we differ.**
- ``science`` (reference correction, F1) — ``m7-jax``'s own SALSA-box copy of
  ``m7_averageproperties`` takes the cube root of an insoluble mode's
  *density* as if it were its mean particle volume (≈0.57 cm radius for
  every insoluble mode); r7492, the reference this preset is held to,
  computes the radius from the volume instead. The ``m7-jax`` build restores
  the r7492 text at build time (recorded in its own provenance), so the
  package stays byte-identical to its pinned hash and the reference the
  port is held to is r7492's, not the shipped default's.
- ``compute`` — both cores default to float64 and support an independent,
  opt-in ``core_dtype="float32"`` scoped-precision path (the M7 adapter's
  own, built correctly from the start under #1017's W1 task 3; MAM4's
  analogous option needed pull request 1071 to fix it). Before that fix,
  MAM4's casts back to the host dtype ran *inside* the scoped
  ``jax.enable_x64(False)`` block and so silently stayed float32 on a
  float64 host; both adapters now apply those casts after the block
  closes, so this is no longer a difference between them.
- ``compute`` — production runs of the M7 preset are float32 throughout:
  every launcher sets ``M7_JAX_ENABLE_X64=0``, the M7 core's own variable,
  beside MAM4's, and the core's float64 default is left for gradient work.
  The levers were fitted in float64, and a 30-day ensemble A/B from the v3.1
  warm state puts float32 within weather noise of float64 in every
  global-mean burden, AOD, water path, precipitation and TOA flux, at 2–5×
  the speed ({doc}`../design/jam_m7_configuration`, "Precision"). On JAX's
  ``mps`` backend, which has no float64, float32 is what an unset variable
  means for both cores.

**Status & known limitations.** The preset's reference configuration is
``nsnucl = 2`` (Kazil–Lovejoy ion-mediated nucleation, fed by GCR ionisation —
see below), selected through ``jam_microphysics_options:
{nucleation_scheme: 2}`` and validated against compiled reference Fortran at
float64 round-off. This is the *shipped default*: its PARNUC and O'Brien
tables come from the data mirror (its Tier A ``ham_input`` product) or, when set,
``HAM_INPUT_DIR``; construction raises, naming the missing directory or
file, rather than silently falling back. ``physics.jam_microphysics_options.nucleation_scheme=1``
opts into binary nucleation explicitly where that data is unavailable.

**Code pointers.**
- ``jcm/physics/aerosol/jam/microphysics/m7_data.py`` — ``M7_SPEC``,
  ``M7_FREEZING_ROLES``.
- ``jcm/physics/aerosol/jam/microphysics/m7_jax.py`` — ``M7JaxMicrophysics``.

### HAM activation: Köhler A/B, ARG, updraft PDF, Lin–Leaitch

**What we do.** ``HamActivation`` (``jcm/physics/aerosol/jam/activation/
ham_activation_term.py``) is HAM's own activation closed form, selected by
``jam_activation_scheme="ham_arg"`` and distinct from the CAM-faithful
``ArgActivation`` the MAM4 presets use: the Köhler ``A`` term uses the local
temperature and HAM's own moist-air-corrected thermal conductivity, and the
Köhler ``B`` term comes from each mode's electrolyte species (``nion``,
osmotic coefficient) rather than a precomputed κ — ``koehler_ab``
(``activation/ham_activation.py``). The ARG size-dependent shape closed form
on top of that Köhler pair is the same Abdul-Razzak & Ghan (2000) form the
CAM path uses (``ham_arg``). The updraft is HAM's own West et al. (2013)
20-bin velocity PDF (``ham_updraft``, ``nactivpdf = 1``) rather than a single
characteristic value; ``jam_nactivpdf: 0`` selects the single-updraft form
the reference-run template itself leaves as the code default. The PDF's width
is ``sqrt(2/3 TKE)`` floored at ``w_sigma_min``, HAM's 0.1 m/s
(``mo_activ.f90:69``) in the class and **0.0499** in the ``echam-jam-m7``
preset, a lever of the v3.1 structural refit
({doc}`../design/jam_aerosol_retune`, "The structural refit");
it is a differentiable ``HamActivationParameters`` field and the only tunable
the PDF reads; the single updraft reads ``w_min`` with
``fact_tke`` (ARG) or ``fact_tke_lin_leaitch``, and ``echam_physics`` flags an
override of a tunable the composed path never reads. HAM's own
rational-Chebyshev normal CDF (``ham_logtail`` → ``_m7_cumulative_normal``, a
port of ``m7_cumulative_normal``) stands in for ``jax.scipy.special.erf``.
Lin–Leaitch (``ncd_activ = 1``, ``lin_leaitch``) is a selectable simpler
alternative. The M7 preset turns ``ham_arg`` on with ``nactivpdf = 1`` — a
**maintainer decision** that deviates from the reference-run template
(which leaves the code default ``nactivpdf = 0``); ``jam_nactivpdf: 0``
recovers the template's single updraft.

**What ECHAM-HAM does.** ``mo_ham_activ.f90`` (``ham_activ_koehler_ab``,
``ham_activ_abdulrazzak_ghan``, ``ham_avail_activ_lin_leaitch``),
``mo_ham_tools.f90::ham_m7_logtail``, ``mo_ham_m7.f90::m7_cumulative_normal``,
``mo_activ.f90`` (``activ_updraft``, ``aero_activ_updraft_pdf``,
``activ_lin_leaitch``).

**Why we differ.**
- ``science`` (maintainer decision) — ``nactivpdf = 1`` (the 20-bin PDF) rather
  than the reference template's own code default 0, chosen 2026-10-05.
- ``compute`` / ``differentiability`` — reference physical constants (e.g.
  ``argas = 8.314472``) are HAM's own literals, not the live, overridable
  ``jcm.constants`` singleton: the compiled reference this module is held to
  (rtol ≤ 1e-12) was built against those exact literals, and mixing in
  ``jcm.constants`` would both break that tolerance and couple the comparison
  to unrelated calibration changes — the same reasoning as ``arg.py``'s own
  CAM literals.

**Status & known limitations.** Every field matches the compiled r7492
routines (20 designed M7 cells, ``jcm/data/test/echam_cloud_reference/
ham_activ_*``) at float64 round-off (≤6e-15 relative) or exactly; float32
agrees to a measured 4.8e-6 against a 1e-5 tolerance. Gradients are finite
on every reference cell and every normal-CDF branch.

**Code pointers.**
- ``jcm/physics/aerosol/jam/activation/ham_activation.py`` — ``koehler_ab``,
  ``ham_arg``, ``ham_logtail``, ``ham_updraft``, ``lin_leaitch``.
- ``jcm/physics/aerosol/jam/activation/ham_activation_term.py`` —
  ``HamActivation``, ``HamActivationParameters``.

### HAM per-sector primary emissions, and biogenic organic carbon

**What we do.** ``m7_sector_policy`` (``jcm/physics/aerosol/jam/emissions/
ham_sectors.py``) gives the population's own per-sector-class primary
emission targets: HAM's Fortran sector index collapses onto exactly three
size/mode classes — ``"fossil"`` (fossil-fuel-like surface/elevated sources;
BC/OC to the insoluble Aitken mode, primary SO₄ split 50/50 Aitken-soluble/
accumulation-soluble), ``"energy_ships"`` (energy stacks and shipping; SO₄
only, split 50/50 accumulation/coarse-soluble instead), and
``"biomass_like"`` (open/forest/agricultural fires and domestic/biofuel
combustion; BC/OC to HAM's biomass number-median radius, 65% of OC taken as
water-soluble into Aitken-soluble and the rest into the insoluble Aitken
mode — HAM's own ``zbb_wsoc_perc``). Each target is a ``SectorTarget`` of a
mass fraction and a number-median radius; HAM's mass→number conversion
(``zm2n = 3/(4π·ρ·(cmr·cmr2ram)³)``) is reproduced exactly by jcm's existing
monodisperse-diameter path once the number-median radius is converted to
the equivalent volume-mean diameter (``cmr_to_emission_diameter``).
``AnthropogenicEmissions`` reads this per-sector policy for a population that
declares one (M7) and keeps its existing per-species/class-geometry split
for one that does not (MAM4), so the MAM4 path does not change.

HAM's own ``biogenic`` sector class — 35% to the insoluble Aitken mode at
0.03 µm with number, 32.5% each to the Aitken-soluble and accumulation-
soluble modes without number, no OM:OC scaling (consistent with ``nsoa = 0``)
— and the mirror builder that sources it from HAM's own AeroCom II
biogenic-OC climatology (:func:`~jcm.data.mirror.emissions.load_biogenic_oc`,
``emis_biogenic_oc``) are in jcm (pull request 1035); the global-total cross-check is 19.06 Tg/yr against 19.1 Tg/yr
published (Dentener et al. 2006).

**What ECHAM-HAM does.** ``mo_ham_m7_emissions.f90``
(``ham_m7_init_emissions`` lines 90-262 for the number-median radii and
mass-to-number factors; ``ham_m7_emissions`` lines 564-646 for the
per-sector-class assignment; the biogenic class at lines 596-607).

**Why we differ.** Faithful, including one Fortran quirk reproduced rather
than corrected: ``"biomass_like"``'s SO₄ targets are textually identical to
``"fossil"``'s in the reference (``zm2n_s4ks_bb``/``zm2n_s4as_bb`` use the same
``cmr_sk``/``cmr_sa`` as the fossil radii, not a biomass-specific one, unlike
every other species) — this looks like an oversight in r7492, but it is
what the compiled code does.

**Status & known limitations.** The per-sector policy, biogenic-OC class
included, is active in the shipped configuration, which resolves the mirror's
emissions bundle (``forcing.emissions_file: auto``), and inert only without
one. The mirror's emissions bundles
carry ``emis_biogenic_oc`` and the residential/energy subset channels. An
emissions file without the subsets sizes each super-sector as its parent
class, and one without ``emis_biogenic_oc`` has no biogenic source; the
emissions term warns for both.

**Code pointers.**
- ``jcm/physics/aerosol/jam/emissions/ham_sectors.py`` — ``m7_sector_policy``,
  ``SectorTarget``, ``HamSectorPolicy``, ``cmr_to_emission_diameter``.

### Kazil–Lovejoy ion-mediated nucleation and GCR ionisation

**What we do.** ``nsnucl = 2`` nucleates H₂SO₄/H₂O both neutrally and on the
ions galactic cosmic rays produce — ``m7-jax``'s ``nucleation.kazil_lovejoy``,
a 5-D log-linear interpolation of the tabulated PARNUC formation-rate
lookup (``parnuc.15H2SO4.nc``, read outside any traced function and passed
to the core like the κ table), needs an ion-pair production rate as an
input alongside temperature, relative humidity, [H₂SO₄] and the H₂SO₄
condensation sink. jcm computes that rate host-side, as ECHAM does
(``ham_subm_interface`` calls ``gcr_ionization`` before ``m7``):
``jcm/physics/aerosol/jam/chemistry/gcr_ionisation.py::gcr_ion_pair_rate``
ports ``mo_ham_gcrion.f90::gcr_ionization``/``gcr_ionization_profile`` —
geomagnetic latitude (via a port of ``mo_geopack.f90``'s dipole-axis
``recalc``/``geo2mag``, reduced to only the degree-1 IGRF terms the rotation
needs, not the full spherical-harmonic field model ``recalc`` also serves),
the resulting vertical cutoff rigidity, and a 2-D (cutoff rigidity, mass
column density) interpolation of the O'Brien solar-min/max ion-pair tables
(``read_obrien_gcr_ipr``, the exact blocked text format of HAM's own
``gcr_ipr_solmin.txt``/``gcr_ipr_solmax.txt`` -- or the staged
distribution's ``solmin.txt``/``solmax.txt`` -- is read in). The
companion ``solar_activity`` is the cosine solar-cycle parameterisation
(``mo_ham_gcrion.f90::solar_activity``), fed the model's own calendar date
via two new raw-calendar-fact fields on ``jcm/forcing.py``'s ``SolarGeometry``
(``calendar_year``, ``day_of_year``) — the same date-derived-quantity pattern
every other date-dependent term reads from ``forcing.solar``, not ``DateData``
directly.

The mass-column-density conversion's gravitational acceleration deliberately
differs between the model path and the reference test: ``gcr_ion_pair_rate``
defaults to jcm's own ``c.grav`` (read dynamically, honouring a
``set_constants`` override), because the column mass it converts is the
model's own ``pressure/c.grav`` everywhere else too; the reference test below
passes r7492's literal ``9.80665`` instead, since it measures parity with the
compiled routine specifically.

**What ECHAM-HAM does.** ``mo_ham_gcrion.f90`` (whole module) and
``mo_geopack.f90`` (``recalc``, ``geo2mag``, ``vertical_cutoff_rigidity``) for GCR
ionisation; ``m7-jax``'s own ``nucleation.kazil_lovejoy`` for the PARNUC
interpolation, a port of ``mo_ham_m7_nucl.f90::nucl_kazil_lovejoy`` +
``ham_nucl_initialize``.

**Why we differ.** Faithful. The IGRF dipole axis is genuinely
date-dependent (it drifts over a model run), which the signature this was
sketched against omitted; ``gcr_ion_pair_rate`` takes ``year``/``day_of_year``
explicitly rather than freezing the axis at a reference epoch.

**Status & known limitations.** Both the PARNUC table and the O'Brien GCR
tables are on the data mirror (its Tier A ``ham_input`` product); ``HAM_INPUT_DIR``
overrides them. ``gcr_ion_pair_rate`` matches the
compiled, unmodified ``gcr_ionization`` (28 designed columns spanning every
latitude/longitude combination, 10 L47-like levels, 8 solar-activity/date
scenarios including dates outside the IGRF table's 1965-2010 range) at
float64 rtol=1e-12; ``m7-jax``'s ``kazil_lovejoy``/``nucleate_all``/``step_all`` at
``nsnucl=2`` match the compiled ``nucl_kazil_lovejoy``/``m7_nuck``/``m7`` at float64
round-off against the real PARNUC table, including its forward-only float32
core (#1017 task 6) — the Kazil table and the GCR ion-pair tables rebuild at
the core's own working dtype per step, the same rule the κ table follows.
``echam-jam-m7.yaml`` selects ``nucleation_scheme=2`` by default (as noted
under *M7 population and core* above); running it with neither the mirror
copy nor ``HAM_INPUT_DIR`` fails construction rather than silently falling
back to ``nsnucl = 1``.

**Code pointers.**
- ``jcm/physics/aerosol/jam/chemistry/gcr_ionisation.py`` —
  ``gcr_ion_pair_rate``, ``read_obrien_gcr_ipr``, ``solar_activity``, ``geo2mag``,
  ``vertical_cutoff_rigidity``.
- ``jcm/forcing.py`` — ``SolarGeometry``.
- ``jcm/date.py`` — ``day_of_year_elapsed``.

**Validation evidence.** ``jcm/physics/aerosol/jam/chemistry/
gcr_ionisation_test.py`` runs the full comparison against
``jcm/data/test/echam_cloud_reference/hamgcr.npz`` (built by a private
Fortran harness compiling the unmodified ``mo_ham_gcrion.f90`` +
``mo_geopack.f90`` against the real tables).

### Contact freezing under M7

**What we do.** M7's own class roles for the aerosol inputs to mixed-phase
freezing (``M7_FREEZING_ROLES`` on ``M7_SPEC``: soluble accumulation/coarse for
immersion, insoluble Aitken/accumulation/coarse for contact) are HAM's own
class set exactly, unlike MAM4's approximating map — see
[Aerosol inputs to ice formation](#aerosol-inputs-to-ice-formation) above
for the shared ``ham_freezing_aerosol`` partition both populations run
through. Unlike MAM4, which has no insoluble dust mode at all (so its
contact-freezing inputs are structurally zero), M7's insoluble accumulation
(AI) and coarse (CI) modes carry dust directly, so contact freezing under
M7 is genuinely active: Brownian contact on AI/CI dust gives a contact-ice
mixing ratio of about 3.6e-10 kg/kg in a seeded test column.

**What ECHAM-HAM does.** ``mo_ham_freezing.f90::ham_IN_setup``, as for MAM4
(see above); M7's own insoluble modes are exactly the dust-bearing classes
HAM's contact-freezing inputs expect.

**Why we differ.** Faithful — this is the one respect in which M7 needs no
approximating map at all, since its class set already matches HAM's.

**Status & known limitations.** ``ham_freezing_aerosol``'s M7 partition is
compared with the compiled ``ham_IN_setup`` directly (``jcm/data/test/
echam_cloud_reference/hamfrz_M7.npz``); the full chain — feeding that
partition into ``het_mxphase_freezing`` and comparing against the compiled
chain end to end — is verified by
``jcm/physics/aerosol/jam/ice_nucleation/m7_freezing_chain_reference_test.py``
(pull request 1034), confirming the non-zero contact-ice rate above against
the compiled chain at both float32 and float64.

### Status & known limitations (M7 preset, overall)

HAM optics (HAM's authentic Mie tables when ``HAM_INPUT_DIR`` holds them,
else jcm's own kernel built on HAM's axes) is already documented under
[Online aerosol optics](#online-aerosol-optics) above — ``jam_optics_backend
="ham_lut"`` applies to either population. Kärcher–Lohmann cirrus nucleation
(``nic_cirrus = 2``) runs on M7's soluble aerosol; see
[Aerosol inputs to ice formation](#aerosol-inputs-to-ice-formation). The
preset's wet deposition is HAM's ``nwetdep = 3`` (``jam_wetdep_scheme = ham``:
Croft below-cloud tables, ``ic_scav_nuc`` and ``ic_scav_imp``), documented under
[Aerosol removal](#aerosol-removal-below-cloud-scavenging-settling-and-the-removal-chain);
the 2M precipitation cover its below-cloud removal reads is now checked
directly against the compiled ECHAM reference: ``precip_formation_warm``/
``_cold`` (``mo_cloud_micro_2m.f90`` sections 7.1/7.2) match on every column,
level and step (pull request 1114), which also fixed a genuine defect the
comparison found — ``demott2010_inp``'s background coarse-aerosol floor
produced a nonzero DeMott INP number even for an explicit "no aerosol"
input, flipping a warm-rain gate ECHAM leaves on. A separate, unrelated
residual in the ICNC reaching some cells from sedimentation (not a
``precip_formation`` defect) was tracked and fixed under the now-closed
issue 1110.

## MACv2-SP simple plumes

**What we do.** A faithful port of MACv2-SP (Stevens et al. 2017): nine
anthropogenic plumes with rotated Gaussians and time weights, dz-weighted β
vertical profiles truncated at the orography, per-plume AOD-weighted optics per SW
band, and the Twomey factor from column plume AOD against a natural background.
This is the default aerosol-optics path (overwritten by JAM online optics when JAM
is composed). The companion **SPA** rule (``jcm/physics/aerosol/spa.py``, Lin et
al. 2025) turns MACv2-SP CCN into a 2M cloud-droplet floor — a sublinear
prescribed-aerosol activation source interchangeable with ARG.
(``jcm/physics/aerosol/macv2_sp.py::get_simple_aerosol``,
``macv2_sp_params.py::AerosolParameters``.)

**What ECHAM/CAM does.** MACv2-SP ``sp_aop_profile``
(``mo_simple_plumes_v1.f90``, Stevens et al. 2017), the standard CMIP6 simple-plume
anthropogenic aerosol forcing. SPA: Lin et al. (2025, ACP 25, 15105).

**Why we differ.** Faithful — no material deviation. SPA's CCN input is sourced
from the MACv2-SP plumes rather than a standalone climatology, and its fit
parameters are differentiable leaves for calibration.

**Status & known limitations.** Time weights default to perpetual-2005 amplitude
(no seasonal cycle) until the forcing supplies them; a smooth-cap option replaces
SPA's hard ``min`` for gradient calibration.

## MACv2 natural aerosol background

**What we do.** MACv2-SP describes the anthropogenic increment of the aerosol
column. ``Macv2NaturalAerosol`` adds what the plumes sit on: the coarse mode
(dust, sea salt) and the pre-industrial fine mode of the MACv2 climatology
(Kinne 2019), the climatology the plumes were fitted to. Its global annual-mean
optical depth at 550 nm is 0.090 (coarse 0.058, fine 0.032), against the
plumes' 0.038, for a total of 0.128. It is composed directly after
``Macv2SpAerosol`` in the ``echam`` (1M), ``echam-rrtmgp-2m`` and
``echam-rrtmgp-2m-cosp`` packages and by
``echam_physics()`` with the simple plumes on RRTMGP, and reads the per-grid
``macv2_natural_aerosol`` bundle through ``forcing.natural_aerosol_file``
(``auto`` by default; see {doc}`boundary_conditions`).
(``jcm/physics/aerosol/macv2_natural.py``, ``jcm/data/mirror/macv2.py``.)

- **Time.** Twelve monthly means, blended between mid-month anchors by the
  forcing's ``WRAP_YEAR`` selection (ECHAM's ``time_weights``). The fine mode
  is the pre-industrial one in every model year, so the anthropogenic part is
  the plumes' alone and is not counted twice.
- **Vertical.** The climatology gives, per mode, the fraction of the column
  optical depth in each of 20 height layers above sea level (500 m thick near
  the surface, to 20 km). A model layer takes the share of every climatology
  layer it overlaps in height, and the profile is renormalised to one over the
  model column, so the column optical depth is the climatology's whatever the
  model's orography or lid.
- **Shortwave.** The two modes are mixed with the plumes' optics as sums of τ,
  τω and τωg per band.
- **Longwave.** Coarse mode only, absorption only: τ(1 − ω) of the
  far-infrared optics, added as a non-scattering optical depth on the coarse
  mode's profile.
- **Bands.** The climatology is on RRTMG's 14 + 16 bands. Each RRTMGP band
  takes the climatology band whose limits contain its centre, which is
  one-to-one although the two band sets differ at four edges.
- **Twomey factor.** Unchanged: MACv2-SP normalises it with its own background
  optical depth (Stevens et al. 2017), and the climatology does not enter it.
- **Diagnostics.** ``natural_od550_coarse`` and ``natural_od550_fine`` are the
  two modes' column optical depths at 550 nm, and ``macsp.od550aer`` is the
  total column the radiation sees: the plumes' plus the two modes'.
  ``macsp.aod_anthropogenic`` is the plumes' alone.

**What ECHAM/CAM does.** ECHAM6 reads the Kinne climatology as its standard
tropospheric aerosol (``iaero = 3``, ``mo_aero_kinne.f90``: MAC-v1, Kinne et
al. 2013), and ICON pairs the same climatology read for 1850 with the simple
plumes (``irad_aero = 18``, ``mo_echam_phy_bcs.f90``,
``mo_bc_aeropt_kinne.f90::set_bc_aeropt_kinne``). Both sample a 40-level
extinction profile at each model layer's centre height and renormalise it over
the column; monthly means are blended with ``time_weights``; the longwave is
coarse-mode absorption.

**Why we differ.**
- `science` — the background is **MACv2**, not the MAC-v1 that ECHAM6 was built
  around: the plumes were fitted to MACv2's anthropogenic part, so its
  pre-industrial fine mode and coarse mode are the background that makes the
  sum the climatology the plumes approximate (Stevens et al. 2017, Table 7:
  0.124 in total, 0.030 of it anthropogenic).
- `science` — the vertical distribution uses the layer fractions MACv2 is
  published with and an exact height overlap, where the reference samples a
  pre-processed even-level profile at the layer centre. Both conserve the
  column by renormalising.
- `science` — the asymmetry sum is τωg, as in ICON. ECHAM6.3's
  ``set_aop_kinne`` carries a second factor of ω in it, an evident slip that
  is not followed.
- `compute` — the term costs one time blend and one vertical redistribution
  per step and no extra radiation solve.

**Status & known limitations.**
- The bundle exists on the mirror's Gaussian grids and on T31 and T42. On any
  other grid (T85, T119) ``auto`` resolves to no file, the term passes the
  plumes through, and the run logs a warning; a bundle for such a grid is one
  call to ``jcm.data.mirror.macv2.build_macv2_natural``.
- ``auto`` applies to real surfaces (``forcing.kind: from_file``). The
  climatology is geographic, so an idealised or aquaplanet run takes it only
  from an explicit path.
- ``echam-emulated-2m`` does not compose the term: its emulator was trained on
  the plumes' optics alone. The pySES column grids have no bundle, and the
  single-column runner builds no gridded forcing, so both run the plumes
  alone.
- Measured on ``t63-echam-1m`` and ``t63-echam-2m`` (30 days from the January
  warm state, days 5-10, background on against ``natural_aerosol_file: null``,
  each beside a 1 ppm gravity twin): clear-sky reflected shortwave at the top
  of the atmosphere +3.3 W m⁻² in both, all-sky +1.5 and +1.4; surface
  downward shortwave −3.7 and −3.5; clear-sky outgoing longwave −0.2 and −0.3;
  surface downward longwave +1.1; net at the top of the atmosphere −1.4 and
  −1.3 W m⁻², seven and eleven times the twins' drift (0.2 and 0.1). Over days
  5-30 the net change is −1.0 and −0.8 W m⁻². Cloud cover, precipitation and
  2 m temperature are unchanged beyond the twins.
- The cloud calibration of these packages is the v3.1 set
  ({doc}`../design/jam_aerosol_retune`, "The hosts not refitted"), fitted
  without the background and kept with it, so their net top-of-atmosphere
  balance sits about 1 W m⁻² below that page's table. For the 2M that is
  toward the observed +1.0 W m⁻² (CERES EBAF). For the 1M it is away from it,
  and the 1M's autoconversion rates cannot return it: in the same January
  window ``ccraut`` at 1.5 and 2 times ECHAM's 15 raises the net by 0.6 and
  0.9 W m⁻² (days 5-10; 0.7 and 0.6 over days 5-30, against a twin drift of
  0.4), and raising it with ``ccsaut`` removes ice from an ice water path that
  is already low (35 against an observed 53 g m⁻²). The 1M's balance is set by
  its cloud cover, which has no calibration of its own (#1014).

**Validation evidence.** ``jcm/physics/aerosol/macv2_natural_test.py`` (height
overlap, band mapping, mixing with the plumes, both hosts, no accumulation
across steps, gradients), ``jcm/forcing_assembly_test.py`` (bundle to forcing
to term, key resolution), ``jcm/data/mirror/macv2_test.py`` (the bundle
builder: conservation, labels, refusals).

**Validation evidence (aerosol).** JAM: ``jam_integration_test.py``,
``jam_phase0_test.py``, ``microphysics/mam4_jax_test.py``,
``microphysics/m7_jax_test.py``, ``microphysics/m7_data_test.py``,
``m7_chain_test.py``, and per-process
``*_test.py`` under each ``jam/`` sub-package. MACv2-SP / SPA:
``macv2_sp_test.py``, ``spa_test.py``, ``per_band_optics_test.py``. Design
references: {doc}`../design/jam_carbon_aging`,
{doc}`../design/dinosaur_sl_jam_configuration`,
{doc}`../design/aerosol_optics_diagnostics`,
{doc}`../design/aerocom_erfari_sampling`.

