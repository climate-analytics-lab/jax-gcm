# AeroCom aci-baseline and MMPPE: cloud, radiation and meteorology fields

The AeroCom phase-4 aci-baseline and MMPPE protocols ask for a set of cloud,
radiation and meteorology fields. Most are already written by the model under
jcm names; this page records, for each, where it comes from, and the few that
were added or cannot be written. The jcm field is converted to the protocol
name by `tools/aerocom_cmor.py`.

The aerosol-side fields (fine-mode AOD, 440-670 nm Angstrom exponent, 355 nm
extinction at eight heights, surface and 1 km concentrations, PM, organic and
water burdens, the `mmr*` fields, the `sed_*` / `turb_dry_*` split) are in
`jcm.physics.diagnostics.aerocom_mmppe`, in the same two groups. `mmppe` is
every 2-D field of both sides and `mmppe3d` every 3-D one (the aerosol `mmr*`
and `wa`). The `sed_*` / `turb_dry_*` split is tied to `mmppe`.

## What was added

| group | jcm field | protocol | notes |
| --- | --- | --- | --- |
| `mmppe` | `aerocom_lts1000` | `lts` | theta(700 hPa) - theta(1000 hPa), see below |
| `mmppe` | `aerocom_n_liq_layer` | `n_liq_layer` | contiguous runs of liquid cloud levels |
| `mmppe` | `aerocom_cbh` | `cbh` | base of the lowest liquid cloud level, above ground, m |
| `mmppe` | `aerocom_prc_rain`, `aerocom_prc_snow` | `prcr`, `prcs` | the convection scheme's own phase split |
| `mmppe3d` | `aerocom_wa` | `wa` | `-omega / (rho g)`, m s-1 |
| both | the aerosol-side fields | see `aerocom_mmppe` | pointer; listed in its docstring |
| COSP, `cosp_modis_extra` | `tautmodis` | `codmodis` | MODIS total cloud optical thickness, `cltmodis`-weighted |
| COSP, `cosp_modis_extra` | `clmodisice` | `clmodisice` | ice-topped optical thickness x cloud-top pressure histogram |

The groups are not in any preset's `aerocom_groups`; a run asks for them with
`physics.aerocom_groups=[cloud,column,plev,aerosol,nearsurface,mmppe,mmppe3d]`
and `physics.cosp_modis_extra=true`. `mmppe3d` switches the dycore omega
provider on, as `plev` does.

## Lower-tropospheric stability

Both protocols define `lts` as theta(700 hPa) - theta(1000 hPa). The
existing `aerocom_lts` uses theta at the lowest model level and is kept.
`aerocom_lts1000` forms theta = T (1e5 Pa / p)^kappa at the model levels
and interpolates it to each pressure linearly in log p. The protocols do not
say what to do in a column that does not reach the pressure. A column takes
the potential temperature of its lowest model level for that target; nothing
is extrapolated below ground. This matters for 1000 hPa whenever the surface
pressure is below 1000 hPa (high terrain, and ordinary low-pressure systems
over the ocean): there `aerocom_lts1000` equals `aerocom_lts` up to the
interpolation, and it is not the protocol's value.

## Liquid cloud layers and base

The protocols give no Fortran for `n_liq_layer` or `cbh`. A *liquid cloud
level* passes the cloud detection of the aci-baseline cloud-top code
(`cod > 0.3`, `f > 0.001`, on the same layer optical depth as
`aerocom_cod`) and has more than half of its condensate liquid. Unlike the
cloud-top sampler the count is not restricted to what is seen from above.
`n_liq_layer` counts vertically contiguous runs of liquid cloud levels.
`cbh` is the height of the interface under the lowest liquid cloud level above
the ground, 0 where there is no liquid cloud (fog on the ground also gives 0,
so mask with `n_liq_layer`). The phase threshold of one half is this
implementation's choice, not the protocols'.

### The ground in height-above-ground fields

`height_full` is the dycore geopotential over g, so it is measured from sea
level and contains the dycore's own truncated orography. The lowest interface
of `height_half` is not the ground: the moist-air term extrapolates it by half
the gap between the two lowest full levels, which puts it about 25 m below the
surface on both the L47 and L95 tables, wherever the column is. Neither is
`terrain.orog`, because the dycore integrates from the spectrally truncated
orography, which differs from the grid field by hundreds of metres over steep
terrain (T31 test: rms 155 m, maximum 1.35 km). Every height-above-ground
field (`ec355aer_<h>m`, `so4bl`, `ccn01bl`/`ccn03bl`, `cbh`) therefore takes
its ground from `aerocom_mmppe.ground_height`: the surface the geopotential
was built on, recovered from the lowest layer's hydrostatic step
`R alpha_N Tv_N` (Simmons-Burridge `alpha_N`, virtual temperature loaded by
the condensate, as `state_bridge` forms it). It reproduces a dinosaur
geopotential's orography to under 1 m on both tables. Where the lowest level
is itself the cloud (fog), `cbh` is the ground.

## Status of every cloud, radiation and meteorology field

"In output" means a field of the model output that can be converted without new
model code; conversions that are not a rename are noted.

### 3-D (MMPPE)

| protocol | name | status |
| --- | --- | --- |
| nmrcdnc | cloud droplet number mixing ratio | in output as `qnc` (kg-1, grid mean; 2-moment microphysics) |
| nmricnc | ice crystal number mixing ratio | in output as `qni` (same) |
| hur | relative humidity | in output as `relative_humidity` (fraction, w.r.t. liquid) |
| hus | specific humidity | in output as `specific_humidity` |
| cl | cloud area fraction | in output as `clouds.cloud_fraction` |
| cli, clw | cloud ice, water | in output as `clouds.qi`, `clouds.qc` (the step-start condensate, one step older than the saved tracers) |
| wa | upward air velocity | added as `aerocom_wa` |
| ta | air temperature | in output as `temperature` |

### 2-D, cloud

| protocol | name | status |
| --- | --- | --- |
| clt, lcc, icc | cloud, liquid, ice cover | in output as `aerocom_clt`, `aerocom_lcc`, `aerocom_icc` |
| cdnctop (cdnc) | droplet number at cloud top | `aerocom_cdnc` |
| reffclwtop (cdr) | droplet radius at cloud top | `aerocom_cdr` |
| reffclitop (icr) | ice radius at cloud top | `aerocom_icr` |
| ttop | cloud-top temperature | `aerocom_ttop` |
| n_liq_layer | liquid cloud layers | added as `aerocom_n_liq_layer` |
| cbh | liquid cloud base height | added as `aerocom_cbh` |
| cdncvi, icncvi | column droplet, ice number | `aerocom_cdnum`, `aerocom_icnum` |
| lwp, clivi | liquid, ice water path | `aerocom_lwp`, `aerocom_clivi` |
| cod, codclw, codcli | optical depth, liquid, ice | `aerocom_cod`, `aerocom_codliq`, `aerocom_codice` |
| wb | updraft at cloud base for activation | **not added**, see below |
| bldep | boundary-layer thickness | `vertical_diffusion.pbl_height` |
| lts | lower-tropospheric stability | added as `aerocom_lts1000` |
| pr | precipitation flux | `surface_exchange.precipitation` |
| prlr, prls | stratiform rain, snow | `clouds.precip_rain`, `clouds.precip_snow` |
| prcr, prcs | convective rain, snow | added as `aerocom_prc_rain`, `aerocom_prc_snow`. The existing `aerocom_prcr`/`aerocom_prcs` (nearsurface group) split the convective flux by the lowest-level temperature, not by the scheme's own snow, and give about half the snow (June: 1.2e-7 against 2.3e-7 kg m-2 s-1). Left unchanged; the conversion tool should map prcr/prcs from the new fields |

### 2-D, radiation and meteorology

| protocol | name | status |
| --- | --- | --- |
| rsdt | TOA incoming shortwave | `radiation.toa_sw_down` |
| rsut, rsutcs, rlut, rlutcs | TOA outgoing, all and clear sky | `radiation.toa_sw_up`, `toa_sw_up_clear`, `toa_lw_up`, `toa_lw_up_clear` |
| rsutaf, rsutcsaf, rlutaf, rlutcsaf | aerosol-free | `radiation.toa_sw_up_noa`, `toa_sw_up_clear_noa`, `toa_lw_up_noa`, `toa_lw_up_clear_noa` |
| rsds, rss, rls | surface shortwave down, net shortwave, net longwave | `radiation.surface_sw_down`; net is down minus up of `radiation.surface_*` |
| rsuscs, rsdscs | clear-sky surface shortwave | the surface interface of the 3-D `radiation.sw_flux_up_clear`, `sw_flux_down_clear`; no 2-D field |
| albsrfc | surface albedo | `aerocom_albedo` is zero at night, so its time mean is not the albedo (June smoke run: 0.070, against 0.133 from the ratio of the monthly means). Existing field left as it is: the conversion tool should use the ratio of the mean fluxes `radiation.surface_sw_up` / `surface_sw_down` |
| sftlf | land fraction | `surface_exchange.tile_fraction.2` (fraction) |
| prw | water vapour path | `aerocom_prw` |
| ua10m, va10m | 10 m wind | `aerocom_uas`, `aerocom_vas` |
| hfls, hfss | surface latent, sensible heat | `surface.latent_heat_flux`, `surface.sensible_heat_flux_dry` (the CMIP definition) |

### COSP (jax-cosp)

| protocol | name | status |
| --- | --- | --- |
| codmodis | MODIS total optical thickness | added as `tautmodis` with `cosp_modis_extra`; jax-cosp already returns it |
| clmodisice | ice-topped tau x CTP histogram | added with `cosp_modis_extra`; jax-cosp already returns it |
| clmodis, clmodisliquidReff, clmodisiceReff | histograms | `clmodis`, `lwpreffmodis`, `iwpreffmodis` |
| cltmodis, rsuscs, rsdscs | other ERFaci decomposition inputs | see above |
| parasolRefl | PARASOL reflectance | not available: jax-cosp has no reflectance simulator (jax-cosp issue 1) |

The time means of the MODIS fields follow the conventions of
`cosp_cloudsat` ("Time-mean safety"): divide by `cosp_sunlit`.

## Not written: `wb`

`wb` is the updraft velocity at cloud base used for activation. The M7
preset draws the activation updraft from the West et al. (2013) 20-bin
probability density (`jam_nactivpdf: 1`), so there is no single updraft, and
the activation term does not publish the one it used. The existing
`aerocom_wbase` is not this quantity: it is `0.7 sqrt(2 TKE)` at the lowest
cloudy level from the current step's TKE, with no large-scale term, while the
activation reads the previous step's TKE and adds `-omega / (rho g)`. Writing
`wb` needs a decision on its definition (the probability-weighted mean of the PDF bins, or
the characteristic `max(w_min, w_large + 0.7 sqrt(TKE))`) and the activation
term to publish it.
