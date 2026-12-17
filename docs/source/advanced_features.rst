Advanced features
=================

:doc:`getting_started` covers building a model, running it and looking at the
output. This page collects the capabilities you reach for after that — each one
useful, none of them needed on day one.

The sections are independent; read the one you need. Every one of them opens
with what it is for, so you can tell from the first paragraph whether it is the
thing you were looking for.

.. contents::
   :local:
   :depth: 1


.. _overriding-constants:

Overriding physical constants
-----------------------------

Use this for a different planet, or for a sensitivity study on a constant
the physics treats as fixed. The important part is *when*: constants are
baked in at construction and trace time, so the override has to happen
before you build anything, and comparing several sets means separate
processes.

All shared physical constants live in a single source of truth,
:class:`jcm.constants.PhysicalConstants`, exposed as a process-global singleton.
Each quantity has exactly one canonical name (e.g. dry-air specific heat is
``cpd``, the dry-air gas constant ``rd``, the melting point ``tmelt``).
*Derived* quantities (``rd = akap·cpd``, ``cvd``, ``rgrav``, the ``vtmpc*``
coefficients) are computed on access, so they always stay consistent with the
base values.

.. note::

   jcm's default gravitational acceleration is ``grav = 9.81`` m/s² (the value
   the physics ports were tuned against), **not** the WMO standard 9.80665.
   When you compare a burden or mass budget against an external tool, weight
   with the *same* ``g`` the model used — read it from :mod:`jcm.constants`
   (``import jcm.constants as c; c.grav``) rather than hardcoding a literal.
   :mod:`jcm.analysis`'s column integrals already use the live singleton for
   exactly this reason.

To run with non-default constants — say for a different planet or a sensitivity
study — call :func:`jcm.constants.set_constants` **before constructing the
model**. Only *base* fields are set; derived constants follow automatically, and
both the dynamical core and the physics pick up the override:

.. code-block:: python

   import jcm.constants as c
   from jcm.model import Model
   from jcm.physics.speedy.speedy_coords import get_speedy_coords

   # Override base constants (derived values recompute automatically)
   c.set_constants(grav=9.80665, rearth=6.371229e6, cpd=1005.0)
   assert c.rd == c.akap * c.cpd     # derived value follows

   coords = get_speedy_coords(layers=8, spectral_truncation=31)
   model = Model(coords=coords)       # honours the override

The CLI exposes the same override through the ``constants`` config group
(``+constants.grav=9.80665``) — see :doc:`running_at_scale`.

.. note::

   The override is **process-global** and must be set *before* the model is
   constructed. Read constants by attribute access (``import jcm.constants as
   c; c.grav``) — a ``from jcm.constants import grav`` captures the value at
   import time and will not track later overrides.

.. warning::

   Set constants **once, at the start of the process, before building any
   model** — think of them as fixed for the run (hence *constants*), in contrast
   to calibratable scheme parameters which are threaded through the model as
   explicit, differentiable arguments.

   Constants are baked into a model at construction/trace time: the dynamical
   core reads the singleton when it is built, and physics functions read the
   current values when JAX first traces them. Because JAX caches compiled
   functions, calling :func:`~jcm.constants.set_constants` *after* a model has
   been built — or building a **second** model with different constants in the
   same process — is **not** guaranteed to take effect; already-traced/compiled
   code keeps the values it was first traced with. To compare several constant
   sets, run each in a **separate process** (e.g. a fresh interpreter or a
   separate CLI invocation).

Real dates and monthly interval means
-------------------------------------

``Model`` uses one real Gregorian clock. Set ``start_time`` when constructing
it, then supply either a fixed ``total_time`` (numeric days or a string such
as ``"24h"``) or an absolute ``end_time``. Months and years are not duration
aliases: use an endpoint when their varying lengths matter.

For monthly output, save daily interval means and aggregate their bounds:

.. code-block:: python

   model = Model(..., start_time="2000-01-01")
   daily = model.run(end_time="2001-01-01", save_interval="1D",
                     output_averages=True)
   monthly = daily.monthly_means()

The helper returns an xarray Dataset with duration-weighted means, bounds
and coverage. It rejects snapshots and intervals crossing month boundaries,
because their monthly means cannot be reconstructed from them after the
fact -- a daily grid from a non-midnight start, or any ``save_interval``
that does not evenly tile every month (5 days, say), will eventually
produce one. Observer datasets remain separate and retain their sampling
cadence.

For a run through ``run_chunked`` (the CLI's ``run.monthly_means=true``,
:ref:`monthly-means-cli`), that scheduling is automatic (#903): a
non-midnight start or a non-tiling ``save_interval`` is laid out as a
sequence of sub-runs rather than refused. Driving ``model.run``/
``model.resume`` directly, as above, build the same schedule with
:func:`jcm.temporal_aggregation.schedule_monthly_segments` and loop one call
per segment, using each segment's own ``save_interval_seconds`` (the
configured interval for a body segment, or that one shorter edge interval's
own duration); concatenate the resulting interval means before calling
``monthly_means()`` on the whole thing.

Categorical integer and boolean diagnostics have no defined arithmetic mean.
They are omitted from interval-mean primary output and named in the Dataset's
``omitted_interval_mean_variables`` attribute. Instantaneous output retains
them.

Long runs can feed each chunk's daily Dataset to
``jcm.temporal_aggregation.MonthlyMeanAccumulator.update``. Write any returned
completed months, then call ``finish()`` for the last, possibly partial month.
Its resumable state contains sums and valid durations per variable; it does
not retain a month of daily fields.

Output on constant pressure surfaces
-------------------------------------

Reach for this when an analysis wants fixed pressure levels (500 hPa
geopotential height, a 200 hPa wind map) rather than the model's native
sigma/hybrid levels -- comparing against reanalysis or another model's
pressure-level output, say. :func:`jcm.analysis.to_pressure_levels` converts
any already-saved (or in-memory) Dataset:

.. code-block:: python

   from jcm.analysis import to_pressure_levels

   ds = predictions.to_xarray()            # or xarray.open_dataset(...)
   on_plevs = to_pressure_levels(ds, [1000, 925, 850, 700, 500, 300, 200, 100, 50, 10])

Every ``level``-dimensioned field is log-pressure linearly interpolated from
the model's own ``pressure_full`` onto the given list of pressures (hPa, in
whatever order given); a point below that column's surface or above the
model lid comes back ``NaN`` rather than extrapolated. ``pressure_full``
itself (and ``pressure_thickness``) describe the sigma grid interpolated
*from* and are left alone -- everything else, including a field like
``height_full`` where "height on a pressure surface" is itself a standard
diagnostic, is converted.

The CLI's ``run.pressure_levels`` (null by default; see
:ref:`monthly-means-cli`'s neighbour in :doc:`running_at_scale`) applies the
same function to every file at save time instead, so a run need not be
re-run to get pressure-level output -- sigma output is the one the
in-memory ``ModelPredictions``/chunk/monthly/snapshot path always produces
first, and ``run.pressure_levels`` is purely a save-time conversion of it.

Long forcing time-series and chunked runs
-----------------------------------------

Reach for this when the forcing record is too large to hold in memory — a
multi-decade reanalysis, say. Running a year at a time keeps memory bounded
and lets you write output as you go. (This is about the *forcing*; chunking
the integration for preemptible jobs is a separate mechanism, in
:doc:`running_at_scale`.)

For multi-year forcing files, it's often convenient to run the model one
year at a time. This keeps memory bounded and lets you save output as you
go. Use ``xarray.Dataset.groupby('time.year')`` to slice the forcing,
then ``Model.run`` for the first year and ``Model.resume`` for subsequent
years to continue from the previous state:

.. code-block:: python

   import xarray as xr
   from jcm.forcing import ForcingData

   ds = xr.open_dataset('era5_1980_2010.nc')
   yearly_outputs = []

   year_iter = iter(ds.groupby('time.year'))

   year, year_ds = next(year_iter)
   model = Model(coords=coords, start_time=f'{year}-01-01')
   forcing = ForcingData.from_dataset(year_ds, coords=coords,
                                      align_mode='by_date')
   preds = model.run(forcing=forcing, save_interval='1 day',
                     end_time=f'{year + 1}-01-01')
   yearly_outputs.append(preds.to_xarray())

   for year, year_ds in year_iter:
       forcing = ForcingData.from_dataset(year_ds, coords=coords,
                                          align_mode='by_date')
       preds = model.resume(forcing=forcing, save_interval='1 day',
                            end_time=f'{year + 1}-01-01')
       yearly_outputs.append(preds.to_xarray())

   trajectory = xr.concat(yearly_outputs, dim='time')

A file's time alignment is always declared — ``wrap_year`` for a
climatology, ``by_date`` / ``by_date_interp`` for dated samples — because a
year of monthly data looks exactly like a climatology; ``auto`` resolves only
the data-mirror products, whose kind the mirror manifest records.
So is what a dated input does outside its time axis: each run (here, each
year's ``run`` / ``resume``) must lie inside the slice it is given, or the call
fails before compiling. Pass ``persist='hold'`` to the reader when holding the
end samples past the archive is the experiment you mean
(:doc:`design/forcing_time_semantics`).

xarray's lazy loading means each year's slice only pulls the data it
actually needs from disk, so this stays memory-efficient even for very
long forcing records. (The Hydra runner's chunked/checkpointed loop — see
:doc:`running_at_scale` — chunks the *integration* for preemptible runs,
but it builds the full ``ForcingData`` up front; for a forcing record too
large for memory, this manual per-year loop is the memory-efficient
pattern.)

Yearly forcing bundles
^^^^^^^^^^^^^^^^^^^^^^^

The transient AMIP boundary conditions ship as one file per year (download
only the years you run, append new years without rewriting history). A config
points at a ``{year}`` pattern plus an inclusive range;
:func:`jcm.forcing.expand_yearly_files` turns that into the concrete file list
that :meth:`~jcm.forcing.ForcingData.from_file` concatenates along ``time``:

.. code-block:: python

   from jcm.forcing import ForcingData, expand_yearly_files

   files = expand_yearly_files(
       'hf://bundles/t63/forcing_amip/{year}.nc',
       years=[1979, 1983],            # inclusive
       available=[1979, 2022],        # optional: product's source coverage
   )
   forcing = ForcingData.from_file(files, coords=coords,
                                   align_mode='by_date_interp')

Passing ``available`` widens the expansion by one year on each side (clipped to
coverage) so the mid-month samples bracket the run's start/end instead of
clamping for ~half a month. Requested years outside ``available`` raise, since
there is no file for them; ``persist='hold'`` reuses the edge-year file
instead (``forcing.persist=hold`` and its per-input siblings on the CLI). Non-pattern specs (plain paths, lists, ``None``)
pass through untouched, so a run can mix a yearly SST pattern with a static
dust climatology under one ``forcing.years`` range. When you hand-assemble a
:class:`~jcm.forcing.ForcingData` rather than loading a validated bundle,
:func:`jcm.forcing.validate_emissions_grid` and
:func:`jcm.forcing.validate_oxidant_levels` guard the grid/level layout the
physics expects.

Nudging the model toward an external state
-------------------------------------------

Use nudging when you want the model's large-scale circulation to track a
specific reality — comparing fields against observations on given dates, or
cutting internal variability out of a calibration run. It relaxes chosen
fields toward a reference dataset while leaving the physics free to respond.

The model can be relaxed toward an external reference state ("nudging")
to suppress internal variability that's unrelated to the question you're
asking — useful for comparing model fields to specific dates of
observations, or for reducing noise in calibration runs.

Nudging is implemented as a gridpoint-space ``PhysicsTerm``:

.. math::

   \frac{\mathrm{d}X}{\mathrm{d}t}\bigg|_\mathrm{nudge}
   = \frac{X_\mathrm{ref} - X}{\tau}

where ``X`` is a gridpoint wind or temperature field and ``τ`` is the
relaxation timescale.
The most common pattern is to nudge winds above the boundary layer and
let everything else evolve freely, so the model gets the right
synoptic-scale circulation while its physics still has the freedom to
respond.

To wire it manually against any reference dataset:

.. code-block:: python

   import xarray as xr
   from jcm.forcing import ForcingData
   from jcm.model import Model
   from jcm.nudging import NudgingTarget, NudgingConfig, with_nudging

   ref_ds = xr.open_dataset('era5_2010.nc')   # u, v, T on (time, lev, lat, lon)

   # The target is loaded straight off the netCDF in gridpoint space and
   # attached to forcing — it's just another per-step input. The Model
   # slices it inside ``forcing.select(date)`` like every other
   # time-varying leaf, so the nudging term never sees the date.
   target = NudgingTarget.from_dataset(ref_ds)
   forcing = ForcingData.from_file('boundary_conditions.nc', coords=coords,
                                   align_mode='wrap_year')
   forcing = forcing.replace(nudging_target=target)

   config = NudgingConfig.winds_only(
       nlev=coords.vertical.layers,
       tau_seconds=21600.0,        # 6 h relaxation
       pbl_levels=2,               # leave the bottom 2 levels free
   )

   nudged_physics = with_nudging(physics, config)
   nudged = Model(coords=coords, terrain=terrain, physics=nudged_physics)
   predictions = nudged.run(forcing=forcing, save_interval='1 day', total_time='30 days')

The reference data can be a single climatology (passed with
``time_var=None``) or a multi-year time series; the latter aligns
against the model's calendar through the same machinery the regular
forcing uses.

Nudging is dycore-agnostic — it's just another :class:`PhysicsTerm`,
producing a gridpoint :class:`PhysicsTendency` that the dycore consumes
through the standard physics-coupling path. The same setup works under
SPEEDY, ECHAM, or any other physics package, on any
:class:`DynamicalCore` backend. The whole setup is also available as a single
CLI flag (``nudging=era5``, pulling the run window from cloud ERA5) — see
:doc:`running_at_scale`.

.. note::
   ``NudgingTarget`` fields use the model-state units: winds in m/s,
   temperature in K, and specific humidity in **kg/kg**. ERA5 stores
   humidity in the same units, so pass it through without rescaling.

Composing extra terms: the upper sponge
----------------------------------------

This is the worked example of the composition API: adding a scheme to a
package is a ``+``. Reach for the sponge itself when a run rings or blows up
near the model lid, which is common on the high-top L47/L95 grids.

Because physics is *composable*, adding a scheme is just ``+``-ing a
:class:`~jcm.physics.physics_term.PhysicsTerm` onto the package. An
:class:`~jcm.physics.dissipation.UpperSponge` — ECHAM's ``uspnge``, which damps
the zonal anomalies of the winds and temperature at the top levels — absorbs
waves near a rigid model lid:

.. code-block:: python

   from jcm.physics.dissipation import UpperSponge
   from jcm.physics.echam.echam_terms import echam_physics

   physics = echam_physics() + UpperSponge()   # ECHAM: top level, 3 h
   model = Model(coords=coords, terrain=terrain, physics=physics)

The relaxation timescales that both the sponge and the nudging term use follow
a masked per-level ``1/tau`` profile; :func:`jcm.nudging.inv_tau_profile`
builds one from a dycore vertical coordinate (zeroing the boundary-layer
levels and everything above ``min_pressure_hpa``). See the
:mod:`jcm.nudging` and :mod:`jcm.physics.dissipation.upper_sponge` module
docstrings for the full set of knobs, and :doc:`design/composable_physics`
for the composition API (``+``, ``replace``, ``remove``).

Plugging in an out-of-tree aerosol-optics backend
-------------------------------------------------

Reach for this if you have your own Mie pathway — a neural emulator, or a
different quadrature — and want it inside the JAM aerosol chain without
forking the term. You implement one method; everything around it is reused.

The JAM aerosol optics delegate the one genuinely optical step — the
mode-integrated extinction, scattering and forward-scattering of a lognormal
mode at one wavelength — to an overridable ``_mode_optics`` hook on
``jcm.physics.aerosol.jam.optics.optics_term.JamOpticsTerm``. An
alternative Mie pathway (a neural emulator, say) is therefore a
``JamOpticsTerm`` subclass living in its own package, attached by category:

.. code-block:: python

   from jcm.physics.echam.echam_terms import echam_physics
   from some_optics_package import SomeOpticsTerm   # subclasses JamOpticsTerm

   physics = echam_physics(aerosol_module="jam").replace(
       "aerosol_optics", SomeOpticsTerm())
   model = Model(coords=coords, terrain=terrain, physics=physics)

``replace`` keeps the term's position in the validated JAM ordering and hands
the displaced term to the replacement's ``adopt_runtime_configuration``, so
settings the factory applied after composition — the radiation cadence the
optics gate rides, in particular — are carried over rather than silently reset
to constructor defaults.

Everything around the hook — the modal volumes, hygroscopic water, the
empty-mode mass gate, the SSA/asymmetry weighting, the AeroCom per-species
apportionment and the 550 nm column diagnostics — stays with the base class
and applies unchanged to any backend. The contract an override must satisfy
(finite values *and* derivatives on empty and degenerate modes, non-negative
extinction, no Python branching on traced values) is in
:doc:`design/jam_optics_mode_seam`.

Running on machine-specific kernels
-----------------------------------

Reach for this if jcm is too slow on your machine and a package of kernels for
it exists. Installing one is enough: ``Model`` uses it when it supports the
model. For Apple Silicon there is `jcm-metal
<https://github.com/climate-analytics-lab/jcm-metal>`_ (a prototype).
``run.backend=jax`` (``Model(run_backend="jax")``) goes back to the built-in
loop. To write such a package, see :doc:`design/run_backends`.

Changing a physics parameter between runs
-----------------------------------------

Physics parameters are compiled into a run as constants the first time the
physics runs (``Model._run_from_state`` takes the model as a static jit
argument), and each physics term's trace is cached with them. Editing a
parameter in place afterwards is therefore not reliably seen — not by later
runs of that model, and not by a new ``Model`` built on the same physics
object at the same grid — so a sweep that edits one physics object would
compute the first
value every time. Such an edit makes the next run raise a ``UserWarning``
naming the changed field (once per field, per model), and the run's provenance
record carries ``live_parameters_differ_from_compiled``. An edit made before
the physics first runs is simply the value it compiles with.

To run with a changed parameter, build the physics anew with it
(``speedy_physics(parameters=...)``, ``echam_physics(...)``) and a new
``Model`` from that. In a loop, build both inside one ``jax.jit`` so the
rebuild is traced once and the parameter is a traced value (which also makes
it differentiable):

.. code-block:: python

   import jax
   from jcm.model import Model
   from jcm.physics.speedy.params import Parameters
   from jcm.physics.speedy.speedy_terms import speedy_physics

   def mean_temperature(albsea):
       params = Parameters.default()
       params = params.replace(
           mod_radcon=params.mod_radcon.replace(albsea=albsea))
       model = Model(coords=coords, physics=speedy_physics(parameters=params))
       return model.run(save_interval=1.0, total_time=5.0).dynamics.temperature.mean()

   sweep = jax.jit(mean_temperature)
   values = [sweep(a) for a in (0.05, 0.07, 0.09)]   # one compilation

External steppers and transformed predictions
---------------------------------------------

Reach for this when something other than ``Model.run`` drives the
integration — a coupler, a custom stepper, or an optimisation loop that
steps the model itself. It is also what you need after any ``jax.tree``
operation on a trajectory, because a transformed ``ModelPredictions`` loses
the coordinate and physics objects ``to_xarray()`` depends on.

Couplers and custom steppers can obtain both initial pytrees without reading
private model attributes. The two builder methods are pure; they do not change
the state retained by ``model``:

.. code-block:: python

   state = model.initial_state()
   physics_carry = model.initial_physics_carry()
   run_state, predictions = model.run_from_state_with_carry(
       initial_state=state,
       initial_physics_state=physics_carry,
       initial_time=model.start_time,
       initial_step=0,
       forcing=forcing,
       total_time=1.0,
       save_interval=1.0,
   )

For the next window, pass ``run_state.dynamics``, ``run_state.physics``,
``run_state.time`` and ``run_state.step`` together. The exact clock is part
of the resumable state; do not reconstruct it from a floating elapsed counter.

``model.bootstrap_state()`` is the stateful alternative: it installs and
returns a matched ``(state, physics_carry)`` pair for a later ``resume()``.
The installed pair is available through the read-only ``model.dycore_state``
and ``model.physics_carry`` properties. Checkpoint readers replace both values
atomically through ``model.restore_state(state, physics_carry, time=..., step=...)``.
The complete installed state is available as ``model.run_state``.

``ModelPredictions`` deliberately drops coordinate and physics objects when it
crosses a JAX pytree boundary. Reattach that static context before converting a
transformed trajectory to xarray:

.. code-block:: python

   import jax

   transformed = jax.tree.map(lambda value: value, predictions)
   ds = transformed.with_context(model).to_xarray()

The rebuilt parameter record is labelled as a live-model read rather than a
trace-time claim. If observer or snapshot arrays were not pytree children, pass
their run-specific metadata explicitly to ``with_context``.

**A trajectory stacked over chunks.** A coupler that calls
``run_from_state_with_carry`` once per coupling step inside its own
``lax.scan`` gets a ``ModelPredictions`` whose every leaf has a leading chunk
axis — including the per-trajectory flag that says whether the frames are
interval means, which then holds one entry per chunk. Read it with
``predictions.is_interval_mean()``: it returns the flag when every chunk
agrees and raises ``ValueError`` when a stack mixes means with instantaneous
samples, which have no common time labelling. ``time_labels()`` works on the
stacked object directly and keeps the chunk axis. To serialize, merge the
chunk axis into the time axis and reattach the context:

.. code-block:: python

   _, stacked = jax.lax.scan(coupling_step, run_state, None, length=n_steps)
   stacked.is_interval_mean()            # one answer for the whole stack
   stacked.time_labels().shape           # (n_steps, frames_per_step)

   merged = jax.tree.map(
       lambda x: x.reshape((-1,) + x.shape[2:]) if x.ndim >= 2 else x, stacked)
   ds = merged.with_context(model).to_xarray()

**Converting through the dycore.** Each backend owns its trajectory
conversion, and ``ModelPredictions.to_xarray()`` delegates to
``model.dycore.to_xarray(predictions, labels, physics=...)``. The physics
names its own diagnostics (``jcm.predictions.physics_output_fields``, the one
flattening every output uses), and a ``Model`` binds its physics to its dycore
as ``dycore.output_physics``, so a direct call on ``model.dycore`` writes the
variables the model's output does. ``labels`` must be the exact ``datetime64``
labels from ``time_labels()``; they become the time axis as given.

Two related plumbing details, both of which bite only once you drive the
model yourself:

**Warm starts carry a physics carry.**
:func:`~jcm.initial_states.checkpoint_state` returns
``(state, physics_carry, donor_days)``. Unlike a checkpoint *resume* the
donor's elapsed-day count is discarded, so the clock starts at the model's
``start_time`` — that is what lets a hosted equilibrated state skip the
~9-month from-cold spin-up without inheriting the donor run's calendar. Pass
the carry through, or the run resets the radiation sub-cycle cache and
prior-step TKE at the seam:

.. code-block:: python

   from jcm.data.remote import fetch
   from jcm.initial_states import checkpoint_state

   # The model must be built as the state's preset was (here t63-echam-2m).
   state, physics_carry, _ = checkpoint_state(
       model, fetch('bundles/t63_l47/init_states/echam-2m-t63_v31_warm.msgpack'))
   predictions = model.run(
       initial_state=state, initial_physics_state=physics_carry,
       forcing=forcing, total_time='365 days', save_interval='1 day')

(Restoring a checkpoint to continue a preempted run of your own — keeping the
elapsed clock — is :func:`jcm.checkpoint.load_checkpoint`, in
:doc:`running_at_scale`.)

**Observers prepare sampling tables on the host.** When the window's exact
clock is traced under an outer jit, build tables first with
``model.prepare_observers(start_time, save_interval, total_time)`` and pass
them as ``observer_xs``. The tables and exact clock can then vary between
windows without making their values static compilation parameters.


Coupling to an external surface component
-----------------------------------------

Use this when an external ocean / sea-ice / land / wave model exchanges
fluxes with jcm — the coupled-model case where the surface fluxes are
computed once, outside the individual components.

Every physics package that resolves a surface publishes a
package-independent :class:`jcm.physics.surface.surface_exchange.SurfaceExchange`
struct under ``diagnostics["surface_exchange"]`` (SPEEDY and ECHAM do;
Held-Suarez opts out). It carries the net downward heat flux, sensible and
latent heat, evaporation, total precipitation, wind stress and the
near-surface wind, with one documented sign convention regardless of
package — so a coupler reads the same field names off any configuration
instead of special-casing each package's private diagnostics. Call
``physics.require_surface_exchange()`` once to fail fast if the composed
package publishes nothing.

The reverse direction — **forced mode** — has jcm accept externally
prescribed turbulent fluxes instead of computing its own. Select
``physics=speedy-forced-flux`` or ``physics=echam-forced-flux`` and supply
the fluxes through ``forcing.prescribed_surface_flux`` (a ``constants``
block for a uniform test field, or a ``file`` on the model grid); a coupler
driving jcm in Python sets the ``prescribed_*`` fields on ``ForcingData``
directly each coupling interval. Field names, units and signs are shared
with the published struct, so a coupler can feed back exactly what it read.
Prescribed fluxes need a forced-mode physics to consume them: supplied to an
interactive preset (``physics=speedy`` / ``echam``) they are rejected at
start rather than silently ignored.

A coupled ocean can feed its surface current back the same way:
``forcing.ocean_current`` (``constants`` or ``file``, same shape as
``prescribed_surface_flux`` above), or a coupler setting
``ForcingData.ocean_u``/``ocean_v`` directly. The ECHAM
``TteTkeVerticalDiffusion`` term reads it as the water-tile stress target
and publishes the current-relative open-water 10 m speed
(``surface_exchange.wind_speed_relative_to_current``, ECHAM's ``wind10w``);
a current supplied to a composition that cannot consume it (SPEEDY,
Held-Suarez) is likewise rejected at start.
See :doc:`design/surface_exchange` for the full contract.

Running the ECHAM-JAM M7 aerosol preset
---------------------------------------

The default JAM configuration, ``t63-echam-jam``, runs ECHAM6.3-HAM2.3's own
**M7** aerosol population and microphysics (seven log-normal modes, HAM's own
species properties and process variants); ``t63-echam-jam-mam4`` runs the
CAM-derived MAM4 population on the same harness instead. M7 is a
release-matrix member (``echam-jam-m7-t63-l47``) with its own regression
fixture; see
:doc:`science/aerosol` ("HAM M7 modal aerosol") and
:doc:`design/jam_m7_configuration` for exactly what is and is not yet
faithful.

The M7 microphysics core is a separate package, ``m7-jax``, installed as its
own extra:

.. code-block:: bash

   pip install jcm[m7]

.. code-block:: bash

   python -m jcm.main +configuration=t63-echam-jam

The preset runs the reference's ion-mediated nucleation (Kazil–Lovejoy,
``nsnucl = 2``), whose PARNUC and O'Brien ion-pair tables come from jcm's data
mirror like its other inputs. To use a local copy instead, set
``HAM_INPUT_DIR`` to a directory holding them (``parnuc.15H2SO4.nc`` or
``parnuc.15H2SO4.A0.total.nc``; ``gcr_ipr_solmin.txt``/``gcr_ipr_solmax.txt``,
or ``solmin.txt``/``solmax.txt``).

The κ-lookup table ships with the core, and the Mie optics tables build
in-process — unless ``HAM_INPUT_DIR`` also holds HAM's own
(``lut_optical_properties_M7.nc`` and ``lut_optical_properties_lw_M7.nc``, as
HAMMOZ's T63 input directory does). The run then uses those instead, a
different optics configuration from the one the preset's dust and sea-salt
scales were fitted with, so point ``HAM_INPUT_DIR`` at a directory holding only
the nucleation tables to change nothing else.

Multi-step gradients and the sensitivity check
----------------------------------------------

Use this when you need the derivative of a quantity after days of integration
with respect to a parameter, a boundary condition or an initial condition
(an emission inversion, a calibration, an SST sensitivity study), and want to
know whether the gradient is usable. :class:`jcm.sensitivity.Rollout` takes a
multi-step tangent or adjoint without holding the whole run's tape, and
the check compares the tangent with an ensemble finite difference.

.. code-block:: python

   import jax.numpy as jnp
   from jcm import sensitivity as S

   state, carry = model.bootstrap_state()
   rollout = S.Rollout(
       model, forcing,
       controls=S.forcing_offset("sea_surface_temperature"),    # theta = SST offset [K]
       objective=lambda x, c: {"olr": jnp.mean(c["radiation"].toa_lw_up)},
   )
   res = rollout.tangent(state, carry, jnp.float32(0.0), dtheta=jnp.float32(1.0),
                         n_steps=240, record_steps=[240])
   res.d_objective["olr"]     # d(OLR)/d(SST offset) after 240 steps

A parameter is a control through ``S.parameter_control(term, field)`` (or
``S.parameter_scale`` for a relative change); :meth:`~jcm.sensitivity.Rollout.adjoint`
gives the reverse-mode gradient of a summed per-step loss. At T63L47 with
RRTMGP radiation, set ``JCM_RRTMGP_COL_CHUNKS=8`` in the environment for the
adjoint: the radiation's reverse pass does not fit on one 80 GiB card without
it.

From the command line, the sensitivity check is a run mode:

.. code-block:: bash

   python -m jcm.main +configuration=t63-echam-2m run=sensitivity \
       sensitivity=sst-offset init=from_state init.file=<warm state>

It prints, for each objective and horizon (days 1, 3, 5, 7 by default),
the tangent, the ensemble-mean finite difference and whether the tangent is
informative, and writes the result as a netCDF file. The named files in
``jcm/config/sensitivity/`` cover an SST offset, convection and cloud
parameters, and sea-salt and SO2 emission scales.
``sensitivity.tangent.members=N`` takes the tangent on N ensemble members
and reports the median.
:doc:`design/multi_step_differentiation` defines "informative", explains why
a single-trajectory finite difference is not a reference, and covers detached
terms and fixed-meteorology runs.

Where to next
-------------

- :doc:`running_at_scale` — the same capabilities from the Hydra CLI, plus
  chunked production runs, multi-device parallelism and batch queues.
- :doc:`design` — how the pieces fit together, and the design notes behind
  each mechanism above.
- :doc:`api` — the full API reference.
