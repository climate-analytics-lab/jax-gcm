# Per-field horizontal diffusion

`diffusion.field_scale.{temperature,vorticity,humidity,divergence}` multiply one
field's damping timescale at the truncation limit (on top of the global
`diffusion.scale`), and `diffusion.field_order.*` set one field's Laplacian
power. Vorticity and the spectral tracers share a single filter by default;
giving them different timescales or orders splits it
(`DiffusionFilter.q_timescale`, `q_order`). All-default settings keep one
filter, and a 30-day run is bit-identical (262 float variables) to a tree
without the keys. Tracers other than humidity are damped with humidity, as the
shared filter always did. Under semi-Lagrangian advection humidity is nodal and
is never diffused, so `humidity` has an effect only with the Eulerian core
(SPEEDY's choice).

Reference formulations: ECHAM `setdyn.f90` / `mo_hdiff.f90` (independent
vorticity, divergence, temperature and humidity diffusion); SPEEDY
`horizontal_diffusion.f90` (`npowhd = 4`, i.e. del^8, 2.4 h for vorticity,
temperature, divergence and humidity). The order override applies to the
uniform-order profile only; an ECHAM `lmidatm` profile fixes orders per level
and rejects it.

## What the fast SPEEDY T42 L16 configuration shows

Measured on three-year screens (2003-2005 scored) and 12-year windows
(2003-2014) of the fast configuration with its tuned lever set. Single
realisations; noise between a reference and its 1 ppm-gravity twin is 0.025 in
headline and 0.013 in `ta_zm` at screen length.

- The `ta_zm` gain of a weaker global damping sits in **vorticity** (factor 2:
  1.447 to 1.389, 3: 1.356, 5: 1.334 from 1.447) with global-mean OLR and
  reflected shortwave moving by under 0.6 W m-2. Divergence helps less (factor
  2: 1.413, OLR +0.5). Temperature alone does little (1.442).
- The TOA shift of the global factor comes from **humidity**: factor 2 on
  humidity alone moves OLR +1.45 and reflected SW -0.89 W m-2 and raises the
  `prw` error; factor 0.5 moves them the other way by 1.5 W m-2 and worsens
  every ranked error.
- A more selective operator at the same truncation-limit timescale (vorticity
  and temperature del^8, divergence del^4) gives most of the gain without any
  TOA shift (`ta_zm` 1.282 against 1.447 at the reference, OLR +0.3). SPEEDY's
  own setting (all del^8 at 2.4 h) does not help here (`ta_zm` 1.297 but `pr`
  and `prw` worse), and no run was unstable.
- Every `ta_zm` gain raised the `prw` error (2.46 to 2.5-2.6 at screen length,
  2.19 to 2.27-2.36 over 12 years), so the headline gain over the already
  diffusion-scaled reference is within noise over the full window.

The numbers and provenance are in the campaign report; they are specific to this
configuration and tuned levers.
