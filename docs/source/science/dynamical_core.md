# Dynamical core

**What we do.** Dynamics run behind a backend-agnostic ``DynamicalCore``
protocol (``jcm/dycore/base.py::DynamicalCore``) that owns one dynamics step,
native tendency conversion, hyperdiffusion, spectral/remap filters and vertical
remapping. Two backends implement it. The shipped default is a spectral-transform
core wrapping the external ``dinosaur`` package
(``jcm/dycore/dinosaur/dycore.py::DinosaurDycore``): primitive equations on a
Gaussian grid, integrated by default with the two-time-level **semi-Lagrangian
semi-implicit Crank–Nicolson two-stage (RK2)** step
(``semi_lagrangian_crank_nicolson_rk2``, off-centred 0.2), on hybrid σ–p or
pure-σ vertical coordinates. Tracer-free physics that asks for it (SPEEDY)
runs the Eulerian spectral-transport core with the IMEX-RK SIL3 step instead
(see {doc}`../design/dinosaur_transport_selection`). The optional backend is the pySES CAM-SE spectral-element core on a
cubed sphere (``jcm/dycore/pyses/dycore.py::PysesCamSEDycore``,
``pip install jcm[pyses]``, registry name ``pyses_cam_se``), coupled to the
column physics through a pg2 finite-volume physics grid (see
{doc}`../design/pyses_cam_se_dycore`).

On the **dinosaur** backend tracer transport is **semi-Lagrangian** by default —
departure-point transport with a Bermejo–Staniforth quasi-monotone limiter,
cubic Lagrange interpolation in the horizontal and **4-point cubic Lagrange
interpolation in the vertical** (degraded to linear in the first and last
cells; ``dycore.sl_vertical_interpolation``). The trajectories are solved in
the reference σ; the vertical interpolation is done in its logarithm on hybrid
grids (log-pressure at the pure-pressure top) and in σ itself on sigma grids
(``dycore.sl_vertical_coordinate``; see
{doc}`../design/sl_vertical_interpolation`). The departure points are the
fixed point of an iteration (dinosaur's `departure_points_3d`) whose error
grows with the step; ``dycore.sl_departure_iterations`` (default 1, dinosaur's
warm-started single iteration) sets the count, to be raised when sweeping to
long time steps. The Eulerian core is meant for
physics that carries no extra tracers.
Every jcm extra tracer (aerosol mass/number, gases, cloud condensate) rides as
a *nodal* (gridpoint) tracer, and so does ``specific_humidity``
(``dycore.nodal_humidity``, default ``true``), as in ECHAM, whose humidity is a
gridpoint field moved by ``tpcore``. Humidity and the condensate species enter
the dynamics through the virtual temperature (below); for that coupling
Dinosaur projects them onto the spectral basis once per step, so the dynamics
sees their truncated fields while storage, transport and the physics
increments stay on the grid. Vorticity, divergence, temperature and surface
pressure are spectral, and a physics increment of temperature or wind is
projected onto the basis before it is added: the part the truncation cannot
hold is dropped, as in ECHAM, whose temperature is spectral too. A humidity
increment is added on the grid whole. Were it projected
(``nodal_humidity: false``, kept for comparison runs), the projection would
drop about half the grid-scale variance of each increment at T63, including
the drying under a raining column, which then keeps raining at the grid scale
and paints a stationary checkerboard into the convective precipitation and the
clouds; at T63L47 in January that arrangement has twice the grid-scale
precipitation variance, more than three times the share of zonal power beyond
the truncation, and 10 W/m² weaker shortwave cloud forcing than the gridpoint
one (see {doc}`../design/tracer_mass_conservation`). The **pySES** backend instead carries every declared tracer as a
pySES passive tracer in physical units — advected and vertically remapped by
the spectral-element dynamics itself (with sub-cycling for the tracer CFL) —
so transport differs between the backends by construction.

**Water and tracer mass.** Semi-Lagrangian transport is advective-form and
does not conserve ``∫ q·dp``, so after every SL step each transported water and
tracer species is rescaled by one global factor that restores its mass to the
post-physics, pre-transport value (the proportional fixer of Diamantakis &
Flemming 2014, ``jcm/dycore/dinosaur/dycore.py::DinosaurDycore.step``): the
nodal tracers (humidity, cloud condensate, number, aerosol, gases), each
after the local Bermejo–Conde correction (``dycore.local_mass_fixer``); a
modal humidity (``nodal_humidity: false``) gets the same proportional factor
on its coefficients (``dycore.humidity_mass_fixer``). The global water
budget therefore closes, ``P − E = −dPW/dt``. The Eulerian core is
flux-consistent and runs no fixer. A tracer declared
``TracerSpec(conserved=False)`` — one whose physics imposes a *value* (an
age-of-air clock, a tracer relaxed to a profile) rather than a mass budget — is
exempt from both stages: it is transported and quasi-monotone-limited like any
other nodal tracer, but neither the Bermejo–Conde correction nor the global
factor rescales it, since restoring its pre-transport mass would fight the
imposed value. Humidity is not a declared tracer and is always fixed. The
pySES backend runs no mass fixer, so the flag has no effect there. What each
fixer conserves, and the measured budgets, are in
{doc}`../design/tracer_mass_conservation`.

**The post-physics state.** ``DynamicalCore.after_physics_state`` returns the
gridpoint state the dynamics starts from, after the physics tendency is
applied: the dinosaur backend's ``state + dt·T(P)`` with its own spectral
projection ``T``, the pySES backend's lumped forcing add gathered back to the
pg2 columns, and ``x + dt·P`` for a backend that adds on the physics grid (the
protocol default). The model carries it one step for the tendency-driven cloud
schemes, whose dynamics increment is the next state minus it (see
{doc}`operator_splitting`). Because ``T(P) ≠ P`` for the modal fields, the
difference from ``x + dt·P`` is the part of the physics tendency the
truncation drops. In a spun-up T63L47 2M run that is 6.0–6.4 K/day rms in
temperature and 2.0–2.1 g/kg/day in humidity, against 7.6–7.7 K/day and
0.9–1.1 g/kg/day of true dynamics: a humidity increment reconstructed from
``x + dt·P`` would be dominated by it, and a temperature increment would be
of the same order as the dynamics.

**Moist coupling and the mass mixing-ratio contract.** On hybrid coordinates the
dynamics is moist: the virtual temperature is

```
Tv = T · (1 + (Rv/Rd − 1)·q − Σ q_condensate)
```

which drives the geopotential, the temperature adiabatic tendency and the
humidity vorticity/divergence corrections
(``SemiLagrangianPrimitiveEquationsHybrid`` with ``humidity_key`` and
``cloud_keys``, set in ``jcm/dycore/dinosaur/dycore.py::_build_transport``).
The **same** virtual temperature builds the geopotential handed to physics
(``jcm/dycore/dinosaur/state_bridge.py::dynamics_state_to_physics_state``), so
dynamics and physics see one thermodynamic state. This follows ECHAM6, which
uses ``ztv = t·(1 + vtmpc1·q − (xl + xi))`` in the dynamics
(``dyn.f90::ztv``) and the identical expression for the physics geopotential
(``physc.f90::ztvm1``).

The condensate set is whatever the active composition declares out of
``qc``/``qi``/``qr``/``qs`` (``state_bridge.py::CONDENSATE_TRACERS``). Including
prognostic rain and snow is a deliberate departure from ECHAM6, whose
one-moment scheme carries no prognostic precipitation: suspended precipitation
loads a column exactly as suspended cloud water does, and which hydrometeors a
scheme makes prognostic is largely a modelling convention rather than a
physical distinction. A composition carrying no condensate couples humidity
only.

Because the dynamics reads these tracers directly, every mass mixing ratio —
humidity, condensate, aerosol and gas mass — crosses the Dinosaur boundary as
the **dimensionless kg/kg value**, unscaled (``TracerSpec`` with
``nondimensionalize=True``, the default). Quantities that are not mixing
ratios (number concentrations per kg, volume mixing ratios) declare
``nondimensionalize=False`` and pass through untouched. A scaled store would
silently weaken the Tᵥ coupling by the scale factor while leaving every
linear operation — transport, filters, the modal round trip — unchanged, so
the contract is what makes the coupling correct rather than merely present.

On **pure-σ** coordinates (the SPEEDY configurations) Dinosaur exposes no
``humidity_key``, so that dynamics remains dry; only the geopotential handed to
physics carries the moisture and condensate terms.

Horizontal hyperdiffusion is configured by ``jcm/diffusion.py::DiffusionFilter``:
for hybrid L47/L95 grids the resolution-aware ``DiffusionFilter.auto`` selects the
ECHAM ``lmidatm`` level-dependent order profile (∇² near the model top grading to
∇⁶/∇⁸ below, base timescale from ``setdyn.f90``'s ``dampth``), which like ECHAM's
``hdiff`` under ``lmidatm`` leaves the zonal mean (m = 0) of vorticity, divergence
and temperature undiffused at every level. Humidity, as a nodal tracer, is not
hyperdiffused at all, as in ECHAM, whose ``hdiff`` acts on vorticity,
divergence and temperature only; any other grid gets the uniform default ∇²/∇⁴ profile on every wavenumber
(``DiffusionFilter.default``), with a warning for unrecognised hybrid grids
that name no level table (below). ECHAM's upper sponge (``uspnge``: implicit damping of
the zonal anomalies of u, v and T, the zonal mean untouched) is enabled via the
``run`` group (``jcm/config/run/longrun.yaml``: the top level, 3 h, as ECHAM's
lmidatm default; see {doc}`gravity_waves`). Resolutions T21–T425 are supported.

**Energy closure of the hyperdiffusion (SPEEDY host).** Two choices make the
filters of the SPEEDY host return what they take. First, the temperature and
humidity are diffused as SPEEDY diffuses them, corrected for orography
(``time_stepping.f90``: ``t + tcorh·tcorv``, ``q + qcorh·qcorv``): the
dycore adds the physics-supplied correction ``c`` to the field, diffuses
``x + c`` and removes ``c``
(``DinosaurDycore.step(..., diffusion_correction=c)``). The correction is
SPEEDY's: ``tcorh = γ·Φ_s/(1000 g)`` with γ = 6 K/km and ``Φ_s`` the
surface geopotential truncated at the model's resolution (SPEEDY's ``phis0``,
``TerrainData.phis0``), ``tcorv =
σ^(Rγ/1000g)``; ``qcorh = 0.7·(q_sat(T_s + tcorh, 1000 hPa) − q_sat(T_s,
p_s))`` with ``p_s`` the standard-atmosphere pressure of the ground and
``qcorv = σ³``; zero at the top level for ``T`` and the top two for ``q``
(``forcing.f90::set_forcing``, ``horizontal_diffusion.f90``;
``jcm/physics/forcing/speedy_forcing.py::diffusion_correction``). On σ
surfaces a mountain is a cold, dry anomaly, and diffusing it carries heat and
moisture up its slopes; the correction removes most of that contrast from
what is diffused. SPEEDY sets ``qcorh`` daily from its surface temperature
``fmask·stl_am + (1 − fmask)·sst_am``; jcm sets it every step from the
temperature the surface fluxes saw (``surface_flux.tsfc``, the same blend,
with the slab land's anomaly). Second, the kinetic energy the divergence and
vorticity diffusion removes is returned as heat where it is removed,
``ΔT = −ΔK/c_p`` with ``ΔK = (|v_after|² − |v_before|²)/2`` on the grid
(``DiffusionFilter.frictional_heating``; ``DinosaurDycore._add_frictional_heating``).
The part of the heating the truncation cannot hold (``ΔK`` is quadratic in
the winds) is returned as a uniform increment, so diffusion plus heating
leaves the global ``∫(c_p T + K) dp/g`` unchanged to round-off. The
temperature is diffused before the heating is added, so the heat is not
itself diffused. Unset, ``frictional_heating`` follows the physics
(``Physics.preferred_frictional_heating``): SPEEDY's forcing term asks for it,
so every SPEEDY host has it; the ECHAM hosts and Held–Suarez do not.

**Vertical coordinate: built-in and user hybrid tables.** A ``hybrid`` grid is
ECHAM's own L47 or L95 half-level table (``jcm/physics/echam/echam_levels.py::
get_echam_levels``, transcribed from the ``vct_a``/``vct_b`` of ECHAM initial
files: top of atmosphere first, ``a`` in Pa, ``b`` dimensionless, pressure
``a + b·ps``) unless the grid config names its own with ``grid.level_table``:
inline ``{a: [...], b: [...]}`` or a netCDF file carrying ``vct_a``/``vct_b``.
``hybrid_levels_from_table`` builds the coordinate through the same top-pressure
guard as the built-in tables and refuses what it cannot interpret without
guessing: unequal or too-short arrays, a table that is not top-first (rejected,
never flipped), one that does not end at ``a = 0, b = 1``, a normalised or
negative ``a``, a decreasing ``b``, and any table whose interface pressure fails
to increase downward at the reference surface pressure or anywhere in
50–110 kPa. ``grid.layers``, when also given, must equal ``len(a) - 1``.

The per-level ``lmidatm`` orders of ``mo_hdiff.f90::sudif`` are tabulated by
level *index* for ECHAM's grids, and those tables remain the answer for the
built-in L47/L95 (the transition levels sit at the pressures ``sudif``
annotates, which a test pins). A user table has no index table of its own, so
each of its levels takes the order of the ECHAM level nearest it in log
reference pressure (mid-level ``a_c + b_c·p0s1_bg``, 101325 Pa by default;
``jcm/diffusion.py::_orders_by_reference_pressure``). The orders are a property
of where in the column the damping is needed rather than of an index, so a
thinned troposphere or a coarsened mesosphere keeps the damping each
pressure range has in ECHAM, and a table cut from L95's interfaces gets, level
by level, the order of the L95 level it spans. The source profile is the
tabulated truncation nearest the run's in log space, as for the built-in grids;
where both L47 and L95 are tabulated at it (T63) the L95 profile is used, since
its 95 mid-levels resolve the transition pressures more finely and the two
profiles' transitions (``sudif``: L47 ≈ 0.23/1.22/2.96 hPa, L95 ≈
0.15/0.77/1.50 hPa) differ by under a factor of two. The zonal mean stays
undiffused, as for the built-in profiles. The wind-dependent ``damhih`` branch
of ``lmidatm`` is not ported for any table (see below).

The level-resolved boundary data (ozone, oxidants) are published per
``(grid, nlev)`` on the *built-in* tables and are mapped onto the model level
for level, with no vertical interpolation (the ozone loader checks the level
count and horizontal grid, the oxidant reader the count and, when the file
carries them, ``hyam``/``hybm``). A user table that happens to have 47 or 95
levels therefore must not receive those bundles. On the Dinosaur backend,
which is the one that takes a user table, every route (``auto``, an
explicit ``hf://bundles/...`` path as the ``ma-*`` configurations set, a
packaged or local file, ``ForcingData.from_bundles``) ends at one attach
function per input, which checks the data: a file that carries its vertical
coordinate (ozone: the mid-level ``level_a_pa``/``level_b`` written by
``interpolate_ozone``; oxidants: ``hyam``/``hybm``) is compared with the
model's and a mismatch raises, for built-in and user tables alike; a file with
none is refused on a user table when it is a published bundle, and accepted when
it is a local file, whose naming is the user's statement that it is on their
levels. The ``auto`` routes and ``from_bundles`` fail earlier, before any fetch.
The remedy is a file on the table's own levels
(``jcm.data.bc.interpolate_ozone.vertical_interp_log_p`` maps any pressure-level
field onto given pressures) or an opt-out (``forcing.ozone_file=analytic``,
``forcing.oxidants_file=null``). The pySES backend rejects ``grid.level_table``.

**What ECHAM/CAM does.** ECHAM6 (Stevens et al. 2013, *JAMES*) is a spectral-
transform core with leapfrog + semi-implicit correction and spectral (∇²ⁿ)
hyperdiffusion whose order varies by level under ``lmidatm``
(``mo_hdiff.f90::sudif``, timescale in ``setdyn.f90``). CAM-SE / CAM-FV3 (HOMME
spectral element; Lauritzen et al. 2018) use explicit RK dynamics with tensor
hyperviscosity and a ``nu_top`` Laplacian sponge on a cubed sphere, with a
separate finite-volume physics grid (pg2; Hannah et al. 2021). Both use hybrid
σ–p vertical coordinates.

**Why we differ.**
- `compute` — semi-Lagrangian is the default tracer transport; Eulerian
  spectral-transform transport of tracers rang negative on sharp emission
  sources and NaN'd the aerosol microphysics, so tracer-carrying
  configurations never default to it (forcing it warns). See
  {doc}`../design/dinosaur_sl_jam_configuration`.
- `compute` — tracer-free SPEEDY runs the Eulerian spectral core it was
  formulated on: it carries no tracer that needs the semi-Lagrangian core,
  its humidity is spectral there as in the SPEEDY model, and semi-Lagrangian
  costs ~4x the step on CPU. See
  {doc}`../design/dinosaur_transport_selection`.
- `science` — ECHAM6 transports humidity, cloud water/ice and tracers with
  the flux-form semi-Lagrangian ``tpcore`` (Lin & Rood 1996;
  ``mo_tpcore.f90::tpcore_tendencies``), which conserves their mass by
  construction. Dinosaur's semi-Lagrangian transport is advective-form, so jcm
  conserves water the way the IFS and ECHAM's own semi-Lagrangian option
  (``mo_semi_lagrangian.f90::mass_fixer``) do: an accurate interpolation plus
  a global mass fixer. The vertical interpolation is cubic (the IFS rule;
  Ritchie et al. 1995, IFS Documentation Cy48r1 Part III) because linear
  interpolation over-reads any convex profile at every departure point,
  whatever the sign of the vertical displacement: humidity is convex in σ, so
  linear vertical interpolation is a one-signed water source (+0.24 mm/day,
  ~9 % of precipitation, at T63L47), and temperature is concave, so it is an
  energy sink (~−11 W/m² in the dynamics alone). Each nodal tracer's
  (humidity included) local correction is the IFS's Bermejo &
  Conde (2002) weighting rather than ECHAM-SL's Rasch & Williamson (1990)
  one, with the same proportional form closing whatever residual it leaves;
  see {doc}`../design/tracer_mass_conservation`.
- `compute` — the vertical stage of the semi-Lagrangian interpolation uses
  the log of the reference σ on hybrid grids, not σ. ECHAM has no
  semi-Lagrangian dynamics to follow (its vertical advection is the
  Simmons & Burridge (1981) centred difference, ``dyn.f90``), and on the
  L47 top, whose levels are spaced geometrically, Lagrange weights in σ
  misread vertical advection (0.44 of it at the 1 Pa level and 1.37 at the
  4 Pa level for a profile linear in height) and amplify 2Δz structure under
  upwelling; in log-pressure the top levels are near-uniform. See
  {doc}`../design/sl_vertical_interpolation`.
- `science` — SPEEDY's momentum hyperdiffusion returns nothing of the kinetic
  energy it removes, and neither does ECHAM's ``hdiff``; jcm's SPEEDY host
  heats as CAM does (CAM-SE ``prim_advance_mod.F90::advance_hypervis``, the
  local ``0.5(|v_new|² − |v_old|²)/c_p``; CAM's Eulerian core adds its
  horizontal diffusion's kinetic-energy dissipation to the temperature in
  ``spegrd.F90``'s call of ``difcor``, which also corrects its T and q
  diffusion towards pressure surfaces, as SPEEDY's orographic correction
  does). Without it the host loses 1.42 W/m² of kinetic energy to
  the diffusion at T31L8 (0.65 divergence, 0.77 vorticity; 20-day January
  ledger, ``speedy-t31`` at a 30-minute step), 40 % of the energy-conservation
  error of the host. A deliberate deviation from SPEEDY for energy
  conservation; the ECHAM hosts keep ECHAM's ``hdiff``.
- `science` — the orographic correction of the T and q diffusion is SPEEDY's,
  ported for fidelity. Its effect on the energy budget: without it the
  temperature diffusion removes 0.72 W/m² and the humidity diffusion 0.11
  (diffusing raw fields on σ surfaces moves heat and moisture from high to
  low surface pressure, where it weighs more); with it they add 0.15 and 0.12.
  SPEEDY's corrections slightly over-correct both fields, and the humidity
  one makes the diffusion a water source of about 0.004 mm/day.
- `science` — ECHAM's ``hdiff`` damhih branch (a thousandfold diffusion at
  wavenumbers whose advective Courant number exceeds one, ``mo_hdiff.f90``)
  is not ported: it guards ECHAM's Eulerian leapfrog advection, and the
  semi-Lagrangian transport has no such Courant limit.
- `science` — ECHAM defines the ``lmidatm`` orders per level index on its own
  grids only. For a user hybrid table jcm maps them by reference pressure from
  the nearest tabulated truncation's L95 (else L47) profile, a choice of ours
  with no Fortran counterpart; on ECHAM's own grids the index tables are used
  unchanged.
- `compute` — the dinosaur backend integrates with a two-time-level
  semi-Lagrangian semi-implicit Crank–Nicolson RK2 step rather than ECHAM's
  three-time-level leapfrog + semi-implicit (both are semi-implicit; the
  time-level structure and SL transport are the real contrast); the pySES
  backend runs float64 dynamics with a float32 physics seam (the SE core
  needs x64).

**Status & known limitations.** The hybrid top layer's dynamics and physics
disagree on where that layer sits. Dinosaur's hydrostatic geopotential
integral (`Φ₁ = Φ₃/₂ + α₁ R Tᵥ₁`) and its matching vertical-advection term use
the Simmons & Burridge (1981) limit `α₁ = 1` for the top layer (the limit of
their formula as `p₁/₂ → 0`), where Simmons & Burridge, ECHAM
(``mo_hyb.f90::inihyb``, `ralpha(1) = rd·LOG(2.0)`) and the IFS use `α₁ = ln
2` — the same value Dinosaur's own nominal grid pressure
(`HybridCoordinates.a_centers`/`b_centers`, the arithmetic mean of the
bounding half-level pressures) already implies, and the value the physics
inherits from it. On jcm's L47/L95 ECHAM grids (`p₃/₂ ≈ 1.989 Pa` at a
1013.25 hPa reference surface pressure) this is `0.7318 Pa` (`α₁ = 1`) vs
`0.9946 Pa` (`α₁ = ln 2`) for the top full level — identical on both grids,
since they share the same top-layer thickness. A 12-step (~2.4 h), T21 CPU
check with both conventions run side by side from the same isothermal
initial state shows an immediate top-level geopotential offset of
`Φ₁(α₁=ln2) − Φ₁(α₁=1) ≈ −2.537×10⁴ m²/s²` (`ln 2` sits `~2.59 km` *lower*
than the shipped `α₁ = 1`, matching `(ln2 − 1)·R·Tᵥ₁ ≈ −2.54×10⁴ m²/s²`
analytically for the run's `Tᵥ₁ ≈ 288 K`) with
temperature still within integration noise at that point; a multi-day
T63L47 production run showed this growing, through several days of
dynamical/radiative feedback confined to the thin, nearly-isolated top
layer, into a 6–9 K warm bias there relative to the `α₁ = ln 2` convention,
with levels below unaffected to within 0.5 K. The two coefficient functions
this needs are module-private and called directly (not through `self`) by
several methods of both hybrid primitive-equations classes, so there is no
subclass hook jcm can use without vendoring Dinosaur internals; a
`top_layer_alpha` option is requested upstream
(`neuralgcm/dinosaur#149`). Each nodal tracer's mass is restored by a local
(Bermejo–Conde) correction at the sharp features where the quasi-monotone
limiter created it, before the global proportional fixer closes whatever
residual that correction's weights could not absorb (see
{doc}`../design/tracer_mass_conservation`). SPEEDY physics is generalised to arbitrary
vertical level counts; high-``nlev`` / high-truncation configurations need a
resolution-aware timestep to stay stable (see
{doc}`../design/speedy_variable_levels`). The ECHAM ``lmidatm`` hyperdiffusion
index tables exist only for L47/L95; a hybrid grid that names its own level
table is mapped from them by pressure, and a hybrid grid of any other level
count without a table falls back to the uniform default profile with a warning. The pySES backend's open production gap is that
multi-GPU sharding of the element and physics-column axes
is unreconciled (see {doc}`../design/pyses_cam_se_dycore`). Its precision seam
is float64 dynamics driving float32 physics by default
(``physics_dtype=float32``; ``ComposablePhysics`` pins tendency dtypes to the
working state), which the canonical ``pyses_ne30l47``/``l95`` configurations
rely on. The SPEEDY host's global energy budget closes to +0.37 W/m² (the
atmosphere gains that much more than its boundary fluxes deliver; 20-day
January ledger at T31L8, against −3.47 without the two choices above and the
surface-drag heating of {doc}`surface`): the orographically corrected T
and q diffusion +0.27, the Eulerian dynamics step and the global-mean
surface-pressure filter together +0.08, and the spectral projection of the
physics tendency +0.03. No global energy fixer closes the remainder. That
profile is not SPEEDY's own hyperdiffusion: ``DiffusionFilter.default`` damps
divergence with ∇² at 2 h and vorticity, humidity and temperature with ∇⁴ at
12–24 h, where SPEEDY applies ∇⁸ at 2.4 h to all of them (humidity with the
divergence coefficients) plus a ∇² stratospheric term and a 30-day drag on the
top level's zonal-mean flow (#1272).

**Code pointers.**
- ``jcm/dycore/base.py`` — ``DynamicalCore`` protocol (``initial_state``,
  ``step``, ``to_physics_state``, ``after_physics_state``, ``Predictions``).
- ``jcm/dycore/dinosaur/dycore.py`` — ``DinosaurDycore``,
  ``semi_lagrangian_available`` / ``_require_semi_lagrangian``,
  ``resolve_advection`` (transport selection), transport
  build (nodal tracers, ``DEFAULT_VERTICAL_INTERPOLATION``), filter build,
  the global mass fixers ``_fix_nodal_tracer_mass`` / ``_fix_humidity_mass``.
- ``jcm/dycore/dinosaur/tracer_mass_fixer.py`` — the local (Bermejo–Conde)
  nodal-tracer fixer (``bermejo_conde_correction``,
  ``BermejoCondeTracerTransport``).
- ``jcm/config/dycore/dinosaur.yaml`` — ``advection``,
  ``sl_vertical_interpolation``, ``sl_departure_iterations``, ``humidity_mass_fixer``, ``local_mass_fixer``,
  ``nodal_humidity``.
- ``jcm/checkpoint.py`` — ``_migrate_humidity_representation``: a state
  stored with the other humidity representation is converted on load.
- ``jcm/dycore/pyses/dycore.py`` — ``PysesCamSEDycore``.
- ``jcm/dycore/dinosaur/log_pressure_interpolation.py`` — the log-pressure
  vertical interpolation (``LogPressureSemiLagrangianHybrid`` / ``…Sigma``).
- ``jcm/diffusion.py`` — ``DiffusionFilter`` and its ``auto`` / ``echam_lmidatm``
  / ``default`` constructors; ``_ECHAM_LMIDATM_ORDERS``; ``diffuse_zonal_mean``;
  ``frictional_heating``.
- ``jcm/dycore/dinosaur/dycore.py`` — ``resolve_frictional_heating``,
  ``_add_frictional_heating``, ``_modal_diffusion_correction``, ``step``
  (which takes the physics' diffusion correction).
- ``jcm/physics/forcing/speedy_forcing.py`` — ``diffusion_correction`` (SPEEDY's
  orographic correction of the T and q diffusion).
- ``jcm/physics/speedy/speedy_terms.py`` — ``SpeedyForcing`` (supplies that
  correction and asks the dycore for the frictional heating).
- ``jcm/config/run/longrun.yaml`` — ECHAM upper sponge.

**Validation evidence.** ``jcm/dycore/dinosaur/dycore_test.py``,
``sharding_test.py``, ``state_bridge_test.py``,
``log_pressure_interpolation_test.py``;
``jcm/dycore/pyses/pyses_dycore_test.py``, ``physics_grid_test.py``,
``rrtmgp_x64_test.py``; ``jcm/dycore/base_test.py``; ``jcm/diffusion_test.py``.
Design references: {doc}`../design/sl_vertical_interpolation`,
{doc}`../design/tracer_mass_conservation`,
{doc}`../design/pyses_cam_se_dycore`,
{doc}`../design/speedy_variable_levels`,
{doc}`../design/dinosaur_sl_jam_configuration`.
