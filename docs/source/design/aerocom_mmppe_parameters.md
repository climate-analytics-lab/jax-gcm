# Perturbed parameters of the AeroCom MMPPE

The AeroCom Phase 4 multi-model perturbed-parameter ensemble perturbs a list of
aerosol and cloud parameters one at a time and in a Latin hypercube. This page
records which of them are Hydra-settable for the JAM-M7 configuration
(`+configuration=t63-echam-jam`, physics preset `echam-jam-m7`), what each one
scales, and the choices made where the protocol's wording leaves one open.
Every parameter below defaults to the behaviour before it existed, bit for bit.

A key the preset's YAML does not declare needs the Hydra `+` prefix; `++` works
whether or not the preset declares it, so it is the safe spelling.

| protocol parameter | override | what it is |
|---|---|---|
| `rad_bc_ni`, `rad_oc_ni` | `++physics.jam_optics_ni_550.bc=<k>`, `++physics.jam_optics_ni_550.oc=<k>` | imaginary refractive index at 550 nm (absolute) |
| `activ_aero` | `++physics.activation.aero_scale=<f>` | scale on the activated droplet number |
| `activ_cwturb` | `++physics.activation.w_scale=<f>` | scale on the activation vertical velocity |
| `micro_ccraut_cdnc_expo` | `++physics.microphysics_2m.ccraut_cdnc_expo=<e>` | droplet-number exponent of the KK2000 autoconversion |
| `micro_ccraut_lwp_expo` | `++physics.microphysics_2m.ccraut_lwp_expo=<n>` | liquid-water exponent; sets `exm1_1` and `exp_1` together |
| `drydep_acc` | `++physics.drydep.acc_scale=<f>` | scale on the accumulation-mode dry deposition velocity |
| `chem_so2` | `++physics.sulfur_gas.so2_oh_scale=<f> ++physics.aqueous.rate_scale=<f>` | SO2 to sulfate, gas-phase and in-cloud, at one factor |

## Refractive index

`JamOpticsTerm` volume-mixes the per-species complex indices of
`refractive_index.py` into one index per mode, then hands the mode to a backend
that answers the Mie question. Both backends read that mixed index, so the
parameter acts on the species table before either of them. HAM's lookup tables
(`HamLutOpticsTerm`, the backend the M7 preset uses for radiation and for the
AeroCom optical diagnostics) have the real and imaginary index as lookup axes;
they are not regenerated for a different species index, and nothing about them
has to be rebuilt.

The species' shortwave imaginary index, at every SW band and at the 355 to
865 nm diagnostic wavelengths, is multiplied by `target / k(550 nm)`. That sets
the 550 nm value exactly and keeps the spectral shape, as the protocol asks for
a wavelength-dependent index. The longwave index and the real part are not
touched. `oc` is M7's organic carbon (MAM4's is `poa`); a species the
population does not carry is an error.

HAM's lookup is nearest-neighbour on a log grid of the mixed imaginary index
with 201 points between 1e-9 and 1, so its steps are about 11 %. The response
of mode absorption to a species' index is therefore a staircase in that
backend, and a species that contributes little to the mode's mixed index
(organic carbon beside black carbon) can leave the selected cell unchanged for
a small change. That is HAM's own behaviour, not something added here.

## Activation

`aero_scale` multiplies `cdncact` once where the activation term forms it, so
`activated_cdnc`, its alias `activation_potential` and the `activated_fraction`
derived from them carry the same factor. Their consumers (the 2M droplet
nucleation, the HAM freezing classes, the nucleation scavenging in wet
deposition) read the scaled number. The per-mode activated fractions in
`_jam_activation` are not scaled: they are fractions of each mode's own number,
are read by the scavenging and stay within 0 and 1. The factor is carried
beside them as `_jam_activation.number_scale`, and the freezing classes
multiply their per-class activated numbers by it: the dust and black-carbon
freezing fractions are ratios of a class's activated number to
`activated_cdnc`, so numerator and denominator carry the same factor and the
fractions do not depend on `aero_scale`. The scavenging forms its own ratio
of the (scaled) in-cloud droplet number to the (scaled) `activated_cdnc`, which
is already consistent.

`w_scale` multiplies the vertical velocity the activation uses. For ARG it is
applied to the characteristic updraft before the `w_min` floor, which for the
TKE-derived updraft is `tke_factor` times the square of the scale. For HAM's
updraft PDF it scales the whole distribution: its centre (`w_large`) and its
width `sigma_w`, the `w_sigma_min` floor included, so the PDF is that of the
scaled velocity. For the single updraft it scales the large-scale and
turbulent parts; the floor `w_min` stays an absolute bound.

## Warm-rain exponents

The KK2000 rate is `ccraut * 1350 * Nc**e_N * qc**n`, integrated over a step in
the closed form `qc * (1 - (1 + dt (n-1) A qc**(n-1))**(-1/(n-1)))`. The sink
integral needs `n - 1` (`exm1_1`) and `-1/(n-1)` (`exp_1`), so changing the
liquid-water exponent means setting both. `ccraut_lwp_expo` is a config-time
spelling that `with_field_overrides` expands into the two fields (a class
declares `expand_field_overrides` for that); giving it together with either of
them is an error. `ccraut_cdnc_expo` is an ordinary field.

## Dry deposition

`acc_scale` multiplies the surface-collection velocity of the modes whose name
starts with `accum` (MAM4 `accum`; M7 `accumulation_soluble` and
`accumulation_insoluble`) for both moments. Gravitational settling is the
sedimentation term's and is not scaled, although both land in the AeroCom
`dry_*` flux ledger.

## SO2 chemistry

`so2_oh_scale` multiplies the SO2 + OH rate constant of the gas-phase path;
the in-cloud path has its own `AqueousSulfurParameters.rate_scale`. The
protocol's single parameter sets both to the same factor. The in-cloud scale
multiplies the sulfate produced per step and does not cap it at the SO2 the
cell holds.
