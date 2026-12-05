# The convection record

A convection term publishes one struct under the `"convection"` diagnostics
key, and every other term that needs to know what convection did reads fields
off it by name. The struct is the scheme's own: `TiedtkeConvection` publishes
`ConvectionData` (`jcm/physics/convection/tiedtke_nordeng/types.py`), and a
convection scheme from another package publishes whatever it has. So the
record is defined by the field names its consumers rely on, with their units
and frames, not by a class. This page is that definition, and
`jcm/physics/convection/record.py` is the code every consumer goes through.

The point is that a convection scheme can be swapped in from outside the tree,
`echam_physics().replace("convection", OtherConvection())`, and each consumer
either works, degrades in a way it states, or refuses with a message naming
the fields it is missing. None of them fails with an `AttributeError` when the
step is first traced, and none silently reads a convecting column as a
quiet one.

The record is a dataclass registered as a pytree (`tree_math.struct` or
`flax.struct.dataclass`, as every jcm struct is). It has to be: it rides the
cross-step carry for the consumers that read the previous step's, and
`Echam1MMicrophysics` amends its `ktype` with `dataclasses.replace`.

## Required fields

Every term that provides `"convection"` publishes these
(`record.REQUIRED_FIELDS`):

| Field | Shape | Units | Meaning |
| --- | --- | --- | --- |
| `precip_conv` | `(*horiz)` | kg m-2 s-1 | convective precipitation flux at the surface |
| `precip_conv_snow` | `(*horiz)` | kg m-2 s-1 | its snow part (zero for a scheme without a frozen precipitation phase) |

They are required because the surface water budget is closed from them:
`surface_rain_and_snow` (read by `EchamSurfaceExchange` and the SLIM land)
adds them to the stratiform rain and snow, and
`aerocom_cloud.convective_precipitation_split` splits them the same way.
`AerocomDiagnostics` reads only `precip_conv`, which it splits into rain and
snow by the lowest level's temperature. A record without them is refused by
all of those.

A field set to `None` counts as not published (jcm's own structs use `None`
for "not provided"), so a scheme may carry a field it fills only in some
configurations.

## Optional fields

A scheme publishes any of these it has a real value for. The names, units and
frames are `ConvectionData`'s (each field's comment there is the reference):

| Group | Fields | Frame |
| --- | --- | --- |
| Column type | `ktype` (int32: 0 none, 1 deep, 2 shallow, 3 mid-level; 4 shallow with liquid, set by the 1M cloud scheme) | per column |
| Plume geometry | `cloud_base`, `cloud_top` (int32 level indices) | **top-first** physics axis, 0 = model top, as every level index in the physics frame; a scheme that counts from the ground flips on publication. They mean something only where `ktype > 0`, and every consumer reads them together with `ktype`: `ConvectionData` fills non-convecting columns with 0, which is the model top |
| Plume mass fluxes | `mass_flux_up`, `mass_flux_down`, `entrain_up`, `entrain_down` | `(nlev, *horiz)`, kg m-2 s-1 |
| Plume water | `qc_conv`, `qi_conv`, `precip_flux`, `precip_formation`, `precip_efficiency`, `precip_evap_fraction` | `(nlev, *horiz)` |

A scheme that does not diagnose a quantity leaves the field out rather than
publishing a stand-in: a `ktype` invented for a scheme that does not classify
its columns would quietly move radiation's cloud inhomogeneity and the
Sundqvist stratocumulus guard.

## What each consumer does without them

A consumer's no-convection path (its `.get("convection")` returning `None`) is
written for a composition with no convection term. Whether it is also right
for a scheme that convects but does not publish some field decides which of
the two helpers the consumer uses.

**Degrade, with one logged warning** (`record.has_fields`), when the
fallback only changes a closure choice and leaves every budget consistent. It
is ECHAM's own reading on its first step, when no convection has been
diagnosed yet (`rtype = 0`), but in a convecting column it is still a
deviation, and the table says how large:

| Consumer | Reads | Without it | What that changes in a convecting column |
| --- | --- | --- | --- |
| `SundqvistCloudFraction` | `ktype` (previous step) | the stratocumulus enhancement is allowed in every column the surface allows | the enhancement ECHAM suppresses under convection is applied over convecting ocean: a lasting change to low cloud there |
| Radiation (`lagged_convection_type`) | `ktype` (previous step) | every column takes the non-convective liquid inhomogeneity `zinhoml1` | nothing at T63, T127 and T255, where `zinhoml1` and the convective `zinhoml3` are both 0.80; at T31 0.80 instead of 0.40 (`echam_cloud_optics_defaults.py`) |
| `Echam1MMicrophysics` | `ktype`, `cloud_top` | no column is re-typed shallow-with-liquid | radiation never takes the shallow-liquid factor `zinhoml2` |

Sundqvist and radiation test only `ktype == 0` (and radiation `== 4`), so a
scheme that marks its convecting columns with any of 1-3 restores both; the
deep/shallow/mid-level distinction matters only to the 1M re-typing, which
acts on `ktype == 2`.

**Refuse, at trace time** (`record.require_fields`). Reading the column as
quiet would silently drop a process or produce one quantity without its
partner:

| Consumer | Reads | Why it refuses |
| --- | --- | --- |
| `surface_rain_and_snow`, AeroCom precipitation | `precip_conv`, `precip_conv_snow` | the required fields: the surface water budget |
| `Lohmann2MMicrophysics` | `ktype`, `cloud_base` | detrained liquid would enter with no droplet number: the activation at the convective base is its only source |
| JAM wet deposition | `precip_evap_fraction`, `precip_flux`, `mass_flux_up`, `ktype`, `qc_conv`, `qi_conv`, `precip_formation` (unless scavenged in-plume) | convective scavenging would be switched off in convecting columns |
| `ConvectiveTracerTransport` | the four mass fluxes, and with `csr_conv` also `precip_efficiency`, `qc_conv`, `qi_conv`, `precip_evap_fraction` | the mass fluxes are the transport; tracers would stay in place |
| `CloudsatCosp` | `qc_conv`, `qi_conv`, `precip_conv` | the simulated radar would see convection as clear sky |

A scheme that publishes only the required fields therefore composes with the
1M ECHAM cloud stack and MACv2-SP aerosol, and not with 2M microphysics, JAM
aerosol or convective tracer transport until it publishes their fields.
`Lohmann2MMicrophysics` tests only `ktype > 0`, so for it too a `ktype` that
marks the convecting columns, with their `cloud_base`, is enough.

The checks are Python attribute tests on the struct, so they cost nothing
under `jit` and fire once, when the step is traced. The warnings are logged
once per consumer, record type and missing set, on the
`jcm.physics.convection.record` logger.

## Adding a consumer

Read the record through `record.require_fields` or `record.has_fields`, never
by bare attribute access, and decide which by the question above: is the
consumer's no-convection path right for a column that is convecting? Add the
consumer to the tables on this page.

## The boundary-layer level a convection scheme reads

Closures that pick their source parcel from the boundary layer need it as a
level, not a height. `TteTkeVerticalDiffusion` publishes ECHAM's `ihpbl` as
`vertical_diffusion.pbl_level` beside `pbl_height`: an int32 full-level
index on the top-first axis. The two are not interchangeable. `pbl_height` is
`min(50000 m2 s-2, pgeom1(ihpbl)) / g` (`vdiff.f90` l.761), capped because it
only feeds the convective velocity scale, and measured above the surface, while
`height_full` is above sea level; a level recovered from the height is wrong by
the orography and pins every deep layer to the cap. The cold-start seed is the
lowest level, a layer of no depth, not 0, which on this axis is the model top.
