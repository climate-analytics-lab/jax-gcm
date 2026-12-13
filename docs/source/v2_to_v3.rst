v2 to v3 Migration Guide
========================

v3.0 is a deliberate major release: it changes public APIs, unit contracts,
configuration names and — in several places — the climate the model produces.
This guide covers what an existing v2 script, notebook, config or checkpoint
has to change, and what to expect from a run that changes nothing.

The baseline is **v2.0.1**, the last tagged release on ``main``. If you are
coming from v1, read :doc:`v1_to_v2` first.

.. contents::
   :local:
   :depth: 1

Read this first: the seven changes that silently alter results
--------------------------------------------------------------

Most items below fail loudly. These seven do not, so check them before
comparing any v3 number against a v2 one.

1. **Specific humidity is kg/kg everywhere** (:ref:`v3-q-units`). A v2-written
   state file read as-is gives an atmosphere 1000x too wet. (A v2 *checkpoint*
   is the safe case — it is refused outright, see
   :ref:`v3-checkpoints` — but only because it is unstamped; override that
   refusal carelessly and you get the same class of error.)
2. **Chemistry volume mixing ratios are ppmv, not ppbv**
   (:ref:`v3-chem-units`). Code that followed the old docstrings now supplies
   1000x too much ozone and methane.
3. **The dynamics is moist on hybrid levels** (:ref:`v3-moist-dynamics`) and
   **semi-Lagrangian tracer transport now has a mass fixer on by default**
   (:ref:`v3-mass-fixer`). Both change the climate of an unchanged
   configuration.
4. **A bare** ``echam_physics()`` **composes RRTMGP**, not the grey two-stream
   (:ref:`v3-echam-radiation`). A v2 script that relied on the factory default
   now runs the real ECHAM radiation — slower, and a different climate.
5. **The default cloud overlap is maximum-random, and the ECHAM 1M cloud
   scheme and cloud cover are ECHAM6.3's** (:ref:`v3-cloud-overlap`,
   :ref:`v3-echam-1m`). Nothing fails, and every ECHAM configuration's
   results change by more than the run-to-run spread: most in the ``echam``
   (1M) presets' net TOA radiation, cloud cover and liquid water path, less
   in the 2M and JAM presets. Cloud and radiation numbers from before this
   change, and any tuning of them, are not comparable.
6. **The ECHAM land evaporates in JSBACH's form and has a prognostic skin
   temperature** (:ref:`v3-echam-land`). The land temperature was the
   prescribed ERA5 soil climatology and its evaporation a beta factor on the
   full saturation deficit; both change every ECHAM configuration's surface
   fluxes, land precipitation and the circulation they drive.
7. **The sub-grid orographic drag acts on the low-level flow**
   (:ref:`v3-sso-nktopg`). It was removing twice the surface friction's
   westerly momentum; jets, the 850 hPa westerlies and the 500 hPa height
   gradient of every ECHAM configuration change.

Installation and dependencies
-----------------------------

.. code-block:: console

   $ pip install --upgrade jcm                # a normal release
   $ pip install "jcm==3.1.0"                 # or pin it

Minimum versions that changed, and why each floor is a floor rather than a
preference:

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Requirement
     - Minimum
     - Why
   * - ``dinosaur``
     - ``>= 1.5.0``
     - 1.4.0 added the semi-Lagrangian transport jcm now requires
       unconditionally; 1.5.0 fixes the hybrid-coordinate temperature equation
       (neuralgcm/dinosaur#144), which ECHAM's hybrid levels depend on.
   * - ``flax``
     - ``>= 0.12.1``
     - 0.12.1 added ``nnx.Variable.get_value()``, which jcm reads every
       parameter through. On exactly 0.12.0 the lookup falls through to the
       wrapped object and a ``Model`` fails to build.
   * - ``pyses`` (extra)
     - ``>= 0.1.3.1``
     - Earlier builds lower the spectral-element contractions to per-gridpoint
       GEMMs on GPU (1.4x slower, 1.8x the memory at ne30L47) and carry an
       upstream tracer-hyperviscosity bug on the ``quasi_uniform`` path every
       canonical ne30 configuration selects. **ne30 results produced with an
       older pyses should be treated as provisional.**

Public API changes
------------------

.. _v3-q-units:

Specific humidity is kg/kg on every interface
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``PhysicsState.specific_humidity`` is **kg/kg**,
``PhysicsTendency.specific_humidity`` is **kg/kg/s**, and serialized output
advertises the CF unit ``kg kg-1``. Before v3 the dynamics/physics bridge
tagged the field g/kg while ECHAM's schemes were kg/kg-native, so the stored
tracer was ``q/1000`` and the moisture term in the virtual temperature was
weakened by a factor of 1000. SPEEDY still works in g/kg internally, behind a
single adapter.

.. code-block:: python

   # v2: a nudging target or a hand-built state needed the g/kg conversion
   target = q_kgkg * 1000.0

   # v3: pass the physical value
   target = q_kgkg

Two **opposite** 1000x hazards follow, and they are easy to conflate:

* a **checkpoint** (``run.checkpoint_path``, msgpack) written by v2 holds the
  dycore-native value. On ECHAM that is physical/1000, so forcing such a file
  in without the ``x1000`` gives an atmosphere 1000x too **dry**. v3 refuses
  unstamped files precisely so this cannot happen by accident — see
  :ref:`v3-checkpoints`, and note the factor is ECHAM's, not SPEEDY's;
* a **netCDF** written by v2 and fed back as a gridpoint state holds g/kg.
  Read as kg/kg it is 1000x too **wet**.

The reliable tell is magnitude, not provenance: a near-surface
``specific_humidity`` above 0.1 is g/kg, because that value is impossible in
kg/kg.

.. _v3-chem-units:

Chemistry mixing ratios are ppmv
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``ChemistryData``, ``ChemistryState``, ``ChemistryTendencies`` and
``ChemistryParameters`` are **ppmv** (rates ppmv s⁻¹). The v2 docstrings said
ppbv while the RRTMGP boundary converted as if ppmv, so a caller who followed
the documentation arrived at gas optics 1000x high.

.. code-block:: python

   # v2 docstrings said ppbv, so a caller following them passed a ppbv value
   ozone_vmr = ozone_ppbv

   # v3: divide any value that followed the old ppbv documentation by 1000
   ozone_vmr = ozone_ppbv / 1000.0

   # on a struct you already hold, that is one replace:
   chem = chem.replace(ozone_vmr=chem.ozone_vmr / 1000.0)

Use the explicit ``ozone_mole_fraction()`` / ``methane_mole_fraction()``
helpers where a mol/mol value is wanted, rather than writing the ``1e-6``
yourself.

Model state, physics carry and the clock are public
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The private members external drivers were reaching into are now public
methods and properties.

.. list-table::
   :header-rows: 1
   :widths: 48 52

   * - v2
     - v3
   * - ``model._prepare_initial_dycore_state(...)``
     - ``model.initial_state(...)``
   * - ``model._build_initial_physics_carry()``
     - ``model.initial_physics_carry()``
   * - ``model._final_dycore_state``
     - ``model.dycore_state`` (property)
   * - ``model._final_physics_state``
     - ``model.physics_carry`` (property)
   * - ``model.bootstrap_state(...)`` returning ``None``
     - returns ``(dycore_state, physics_carry)``
   * - ``model._date_from_sim_time(t)``
     - ``model.date_from_sim_time(t)``

``_date_from_sim_time`` remains as a thin compatibility alias. It is slated for
removal, but the release it goes in is a maintainer decision rather than
something this guide can promise.

A zero-length round trip through ``run_from_state_with_carry`` purely to obtain
an initial state is no longer needed:

.. code-block:: python

   # v2
   state = model._prepare_initial_dycore_state()
   carry = model._build_initial_physics_carry()

   # v3
   state = model.initial_state()
   carry = model.initial_physics_carry()

Reattaching context after a JAX transform
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``ModelPredictions`` is a pytree whose non-array context (coords, physics,
dycore, observer metadata) cannot survive ``tree_map`` / ``scan`` / ``jit``.
In v2 the rebuilt object raised ``AttributeError`` inside ``to_xarray()`` and
silently lost ``observation_datasets()``, ``snapshot_dataset()`` and
``params``. v3 gives it a public repair:

.. code-block:: python

   # v2 (hand-rebuilt, and only coords + physics came back)
   ModelPredictions(predictions._predictions, model.coords, model.physics).to_xarray()

   # v3
   predictions.with_context(model).to_xarray()

The explicit ``with_context(coords, physics, ...)`` form is for custom drivers
that have no ``Model``. Parameters re-derived at this point are labelled as
such, so they cannot be mistaken for trace-time provenance.

One effective timestep
^^^^^^^^^^^^^^^^^^^^^^

``run.time_step`` (**minutes**) and ``dycore.dt_seconds`` (**seconds**) are
resolved by one helper: an explicit ``run.time_step`` wins, otherwise the built
model's step is used. Delegated configurations such as
``jcm/config/run/pyses_year.yaml`` set ``run.time_step: null`` deliberately and
the Model adopts the dycore's value.

What happens on a disagreement depends on which door you came in by, and the
difference matters:

* **Python API.** ``Model(dycore=..., time_step=...)`` with a step that
  disagrees with the dycore's ``dt_seconds`` **raises** ``ValueError``. The
  dycore bakes its step into its integrator at construction, so the Model
  cannot honour the other value; drop ``time_step=`` or rebuild the dycore.
* **Hydra, pySES.** ``run.time_step`` is **ignored with a warning** and the
  dycore's ``dt_seconds`` is used. It is not forwarded to ``Model`` at all.
  This is deliberate: ``run/default.yaml`` sets 12 minutes, so forwarding it
  would make ``dycore=pyses_ne30l47`` fail to build unless the user had also
  selected ``run=pyses_year`` — a value they never chose vetoing the group
  that owns the step. **So a pySES run that sets** ``run.time_step`` **does not
  change its timestep**; change ``dycore.dt_seconds`` instead, and watch for
  the ``pySES owns the timestep`` warning.

Either way, code that read ``float(cfg.run.time_step)`` directly must go
through the resolver, since that value is legitimately ``null``.

``Model(log_level=...)`` is removed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Passing it now raises ``TypeError``. Setting a level was never a property of a
model object: ``Model.__init__`` applied it to the ``jcm`` logger as a
construction side effect, resetting process-global verbosity.

.. code-block:: python

   # v2
   model = Model(coords=coords, log_level="CRITICAL")

   # v3 — configure the logger, as with any library
   import logging
   logging.getLogger("jcm").setLevel(logging.CRITICAL)

Related, and visible without any code change:

* ``import jcm`` no longer calls ``logging.basicConfig``. It installs no root
  handler and sets no format, so an application that configures logging keeps
  its own configuration — and one that silences logging now gets silence.
* ``run.log_level`` (default ``WARNING``) now actually takes effect. It
  previously did nothing in ``run.mode=prescribed`` and ``run.mode=scm``, and
  nothing before the model was built in ``full`` mode. **A default CLI run
  therefore prints less** than it did: the resolved ``ozone_file=auto``
  product, the JAX compilation-cache directory, the ERA5 store and the SCM
  column resolution are all INFO. Pass ``run.log_level=INFO`` to get them
  back. Numeric levels are accepted; an unrecognised level raises.
* **Single-column runs may select a different column.** ``run.column.lon_deg``
  is now folded onto the circle, so a negative value such as ``-120`` selects
  120°W rather than a column up to 180° away. A ``lat_deg`` outside
  ``[-90, 90]``, or a non-finite value, raises instead of being clamped to the
  polar-most row. A ``lon_deg`` already in ``[0, 360)`` is unchanged *except*
  within half a cell of 360°, which used to fall back to the last axis centre
  and now wraps to the first. A request the state file does not cover now
  raises too (:ref:`v3-scm-coverage`).

.. _v3-scm-coverage:

Single-column runs refuse a column the state file does not cover
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``select_column`` (``run.mode=scm``) used to run whatever column was nearest
the request, however far away: ``lat_deg=90`` on a ``lat = 20..80`` regional
file ran the 80°N row, and a single-column file ran its one column for any
request. It now raises ``ValueError`` naming the request, the file's coverage
and the distance to the nearest column. A request is covered when it lies
inside the file's axis span extended by half a grid cell at each end;
longitude wraps only when the file's longitudes close the circle, a latitude
end already within one row spacing of its pole reaches the pole, and a
length-1 axis covers only its own coordinate (to 1e-4°). **A global state
file — every file jcm writes — is unaffected.** To keep running a regional
or single-column file, request a point it covers; for a single-column file
that is its own ``lat``/``lon``:

.. code-block:: console

   # v2: silently ran the (71N, 190E) column
   $ python -m jcm.main run.mode=scm run.state_file=site.nc \
       run.column.lat_deg=-20 run.column.lon_deg=0

   # v3: request the column the file holds
   $ python -m jcm.main run.mode=scm run.state_file=site.nc \
       run.column.lat_deg=71 run.column.lon_deg=190

.. _v3-dycore-to-xarray:

``DynamicalCore.to_xarray`` keeps the exact time labels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``model.dycore.to_xarray(predictions, times)`` used to rewrite ``times`` into
an elapsed axis (``times - times[0]``) and failed on any real run's nested
physics diagnostics. It now takes the frames' exact ``datetime64`` labels,
keeps them as the time axis, and raises ``TypeError`` on a numeric axis; the
physics diagnostics are named as every jcm output names them, by the physics
that produced them (a ``Model`` binds its physics to its dycore, and
``physics=`` overrides it). The dataset is the one
``ModelPredictions.to_xarray()`` writes, before the time bounds, cell methods
and provenance it adds. ``ModelPredictions.to_xarray()`` is the public door
and delegates to the dycore itself, so code that called the dycore to
serialize a run's output should call it instead:

.. code-block:: python

   # v2: elapsed_days relabelled the frames from zero
   ds = model.dycore.to_xarray(raw_predictions, elapsed_days)

   # v3: the complete, CF-labelled file, on the run's own dates
   ds = model.run(...).to_xarray()

A backend implementing the protocol receives ``physics`` as a new
keyword-only argument (see :class:`jcm.dycore.base.DynamicalCore`).

.. _v3-new-warnings:

Two silent limitations now warn
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Neither changes a result; both used to give no sign at all.

* **A physics parameter edited in place after the physics has run.**
  Parameters are compiled into a run the first time the physics runs, so an
  in-place edit afterwards is not reliably seen by later runs, even of a new
  ``Model`` built on the same physics object at the same grid — a
  sensitivity loop that edits
  one physics object computes the first value every time. The next run now
  raises a ``UserWarning`` naming each changed field (once per field, per
  model). Build the physics anew with the changed value, and a ``Model`` from
  it; see :doc:`advanced_features` for the loop pattern.
* **PrescribedStateModel over physics with carry slots.** Each time is
  evaluated independently, so carried physics state — TTE-TKE turbulence,
  JAM's cloud-borne aerosol — is re-diagnosed from a cold start at every time
  (:ref:`v3-limitation-prescribed-carry`). Construction now warns once,
  naming the slots.

``set_constants`` now reaches the modules it promised
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Nine modules captured constants at import time and so ignored
``set_constants``: JAM activation, dry-deposition resistances, sedimentation,
JAM ice nucleation (whose successor, ECHAM-HAM's freezing inputs, reads no
constants), the WMO tropopause diagnostic, JAM aqueous chemistry, two
TTE-TKE modules and the emissions preparation tool. They now read the live
singleton.

**This changes results** for any run that overrides ``grav``, ``cpd``,
``m_air``, ``r_universal`` or ``ak`` and composes one of those terms: such a
run was previously computing with a mixed constant set. No magnitude is
quoted because none was measured.

Three capture forms are all now rejected by a lint-style test that AST-parses
every module:

.. code-block:: python

   # all three ignore a later set_constants()
   from jcm.constants import grav                 # value bound at import
   from jcm.constants import physical_constants   # stale singleton reference
   _MW_AIR = c.m_air * 1000.0                     # derived at import time
   def f(x, gravity=c.grav): ...                  # default evaluated at import

   # correct: read through the module on every use
   import jcm.constants as c

   def f(x, gravity=None):
       gravity = c.grav if gravity is None else gravity

Override before the model is built. A constant read inside a jitted term is
fixed at trace time, and constants internal to ``mam4-jax`` are outside jcm's
control.

``jcm.physics.thermodynamics`` is ECHAM's Sonntag (1990) saturation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The module's public functions keep their names and signatures and change
their values. ``saturation_vapor_pressure``, ``saturation_specific_humidity``
and ``saturation_specific_humidity_and_derivative`` evaluate the Sonntag
(1990) fit that ECHAM's lookup tables hold instead of the Tetens form. The
old values sat, relative to the new, up to 0.15 % off between 273 and 330 K,
1.3 % (ice) and 2.4 % (water) off between 238 and 273 K, and 8.4 % and 16 %
off between 200 and 238 K. Three further differences a caller will notice:

- ``phase="auto"`` is ECHAM's ``ua`` table, ice **at and below** ``tmelt``
  (previously water at ``tmelt``).
- ``qs`` is ECHAM's ``x/(1 − vtmpc1·x)`` with ``x = MIN(es·rd/rv/p, 0.5)``:
  the ratio is ``rd/rv`` (0.62196) rather than ``c.eps`` (0.622), and the cap
  applies to ``x`` rather than to ``qs``, so ``qs`` reaches
  ``0.5/(1 − 0.5·vtmpc1) ≈ 0.72`` at very low pressure rather than 0.5 (also
  for ``tiedtke_nordeng.cuadjtq.saturation_mixing_ratio``, which no longer
  clips). The derivative keeps ECHAM's slope under the cap instead of
  returning zero there.
- The Tetens constants ``C1ES``, ``C3LES``, ``C4LES``, ``C3IES`` and
  ``C4IES`` are gone from the module.

New functions: ``es_water``, ``es_ice``, ``es_ua``, ``ua_ice_phase``,
``dlnes_dT_water``, ``dlnes_dT_ice``, ``dlnes_dT_ua``, ``qsat_from_es`` and
``dqsat_dT_from_es``. The Tetens form lives on only for the schemes that
follow their own references, in ``jcm.physics.convection.saturation``
(Betts-Miller, and JAM's MAM4 humidity and ice nucleation), which no longer
carries the ``cuadjtq`` helpers or ``saturation_specific_humidity_and_derivative``:

.. code-block:: python

   # v2
   from jcm.physics.convection.saturation import cuadjtq_newton, saturation_mixing_ratio
   from jcm.physics.convection.tiedtke_nordeng.adjustment import cuadjtq
   # v3
   from jcm.physics.convection.tiedtke_nordeng.cuadjtq import (
       cuadjtq, cuadjtq_newton, saturation_mixing_ratio)

The three adjustments are one routine, ECHAM's ``mo_cuadjust.f90::cuadjtq``:
``cuadjtq_newton`` and ``cuadjtq_newton_evap`` are its ``kcall = 1`` and
``kcall = 2`` modes and take no ``n_refine`` argument, and the
``tiedtke_nordeng.adjustment`` module is gone. Each takes ECHAM's two steps,
a clipped first and one unclipped refinement, so a strongly supersaturated
parcel keeps ECHAM's residual below saturation (6e-5 of ``qs`` at 30 %
supersaturation and 290 K) rather than being iterated to it.

``jcm.physics.clouds.sundqvist.saturation_vapor_pressure_water`` and
``saturation_vapor_pressure_ice`` are removed; use ``thermodynamics.es_water``
and ``thermodynamics.es_ice``. ``sundqvist.saturation_specific_humidity``
keeps its signature and blends the two Sonntag fits. The Tetens
``saturation_vapor_pressure`` that ``tiedtke_nordeng.tiedtke_nordeng``
re-exported is gone; ECHAM convection's is ``thermodynamics.es_ua``.
``jcm.physics.surface.echam.AtmosphericForcing`` takes a required ``surface_pressure``
[Pa], the pressure the tile saturation divides by. See
:doc:`science/constants`.

ECHAM cloud parameters are built for the grid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The cloud cover's ``CloudParameters``, the 1M's ``MicrophysicsParameters`` and
the 2M's ``CloudParams2M`` (its ``cvtfall`` only) default to ECHAM6.3's values
for the run's spectral truncation (``mo_echam_cloud_params.f90::sucloud``),
interpolated between ECHAM's truncations, instead of T63's at every grid. Pass the grid when you build the
physics; without it you get the T63 defaults, and a term running on another
truncation warns once, naming both grids. The Hydra runner passes the grid
itself.

.. code-block:: python

   from jcm.physics.clouds.echam_1m import MicrophysicsParameters
   from jcm.physics.clouds.lohmann_2m_params import CloudParams2M
   from jcm.physics.clouds.sundqvist import CloudParameters
   from jcm.physics.echam.echam_terms import echam_physics

   echam_physics(coords=coords)                      # the grid's defaults
   CloudParameters.for_grid(coords, crs=0.99)        # grid defaults, crs overridden
   CloudParameters.default(truncation=127)           # keyword-only
   MicrophysicsParameters.default(truncation=127)    # cvtfall, csecfrl, clwprat
   CloudParams2M.default(truncation=127)             # cvtfall (the 2M's own)

An explicit ``Parameters`` object is used as given, so code that built its own
keeps its values; a field override (``echam_physics(clouds={"crs": 0.99})``,
``+physics.terms.sundqvist_cloud_fraction.params.crs=0.99`` on a term-list
preset, ``+physics.clouds.crs=0.99`` on a factory-built one) replaces that
field on top of the grid's defaults. See :doc:`design/resolution_defaults`.

The two classes changed shape:

- Both are flax dataclasses. Numeric fields are differentiable leaves; the
  fields that select a code path or configure only a derivative are static
  (``pytree_node=False``).
- ``CloudParameters`` no longer has ``inversion_z_max``, ``inversion_z_min``,
  ``cloud_top_pressure_pa``, ``epsilon``, ``t_mix_min``, ``t_mix_max``,
  ``smooth_inv_score`` or ``smooth_inv_depth`` (``CloudParameters.default``
  raises ``ValueError`` on one), and gains ``csecfrl`` and the static ``nadd``
  and ``defaults_truncation``. The inversion search levels ``jbmin``/``jbmax``
  are derived from the vertical grid and are not parameters.
- ``MicrophysicsParameters`` no longer has ``t_mix_min``, ``t_mix_max`` or
  ``d_epsilon``, and gains the leaves ``csecfrl`` and ``cthomi``.
  ``autoconversion_scheme`` and ``smooth_ccraut`` are static, as are the new
  ``autoconversion_twomey`` (on by default), ``defaults_truncation`` and the
  surrogate widths ``phase_switch_width``, ``phase_switch_ice_width``,
  ``ice_fall_speed_gradient_cutoff`` and ``contact_freezing_liquid_cutoff``
  (see :doc:`design/surrogate_gradients`). ``MicrophysicsParameters.default``
  sets a static field by keyword.

Direct callers of the scheme functions:

- ``echam_1m.cloud_microphysics_column_sweep`` takes ECHAM's arguments: the
  anchor (``temperature_m1``, ``specific_humidity_m1``, ``cloud_water_m1``,
  ``cloud_ice_m1``) and the increments over the step as separate arrays,
  plus ``pressure_thickness``, with the detrainment and the other optional
  inputs keyword-only. Build them with
  ``jcm.physics.clouds.cloud_inputs.cloud_scheme_inputs``.
- ``lohmann_2m.cloud_microphysics_2m`` takes the anchor first. Its leading
  arguments are now ``temperature_m1``, ``specific_humidity_m1``,
  ``pressure``, ``qc_m1``, ``qi_m1``, ``qnc_m1`` and ``qni_m1`` (ECHAM's
  ``ptm1``, ``pqm1``, ``pxlm1``, ``pxim1`` and the number tracers), and the
  increments over the step (``temperature_increment``,
  ``humidity_increment``, ``qc_increment``, ``qi_increment``,
  ``qnc_increment``, ``qni_increment``) follow ``params`` as optional
  arguments that default to zero, with ``detrained_qc``/``detrained_qi`` and
  ``freezing_aerosol`` after them. **An old positional call that passed the provisional state
  still runs**: that state is now read as the anchor and the omitted
  increments are zero, so the step's condensation is silently lost. Keyword
  callers fail loudly. Build the arguments with
  ``jcm.physics.clouds.cloud_inputs.cloud_scheme_inputs``.
- ``sundqvist.calculate_cloud_fraction`` is ECHAM's ``cover``: its arguments
  are now ``(temperature, specific_humidity, cloud_ice, pressure,
  surface_pressure, geopotential, config, inversion_range,
  enhance_allowed)``, with ``inversion_range`` = ECHAM's ``(jbmin, jbmax)``
  from ``echam_cloud_defaults.inversion_levels(coords)``. An old positional
  call (five to seven arguments) raises ``TypeError``.
- ``sundqvist.condensation_evaporation`` is removed; it had no caller in the
  ECHAM stacks. The Sundqvist saturation functions are covered in the
  Sonntag section above.

The post-physics state and the convective detrainment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ECHAM cloud schemes anchor on the previous step's post-physics state, so
the model carries it. Two additive interfaces serve that, and the convective
detrainment reaches both cloud schemes through one channel:

- ``DynamicalCore.after_physics_state(state, physics_tendency)`` returns the
  gridpoint state after the physics tendency and before the dynamics. The
  base class implements it as the gridpoint forward-Euler add; a backend
  whose ``step`` applies the tendency in another representation (a spectral
  projection, element nodes) overrides it with that application, as the
  Dinosaur and pySES backends do.
- A physics term that needs the anchor declares
  ``requires_post_physics_fields`` (a ``ClassVar`` tuple of field names); the
  composition then carries ``_post_physics_state`` with a ``valid`` flag.
  Read it through ``cloud_scheme_inputs`` rather than directly.
- A convection scheme that detrains condensate writes this step's rate to
  ``clouds.conv_detrainment_qc`` / ``conv_detrainment_qi`` [kg kg⁻¹ s⁻¹], as
  ``TiedtkeConvection`` does, and returns the same detrained condensate as
  part of its qc/qi tendency; the cloud schemes subtract ``dt × rate`` from
  the running condensate tendency and treat it as ECHAM's
  ``pxtecl``/``pxteci``, so a rate published without being in the returned
  tendency would leave a negative condensate increment. A scheme that does
  not write them (Betts-Miller) reads as no detrainment.

Checkpoints written without the slot restore with it seeded and
``valid = 0``; see :ref:`v3-checkpoints`.

Widened, not broken: ``vertical_interp_log_p``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``jcm.data.bc.interpolate_ozone.vertical_interp_log_p`` was documented as
field-generic but unpacked exactly four dimensions. It now honours that
contract for 2-D through 5-D input, validates the level count against axis 1
and requires a 1-D, strictly monotonic ``plev_source``. The parameter keeps its
published ``o3_source`` name and the result is bit-identical on 4-D input, so
**no migration is required** and shipped boundary-condition files do not move.
Only the ``Returns`` docstring changed: it no longer claims a fixed
``(time, nplev_target, lat, lon)`` shape.

The TTE-TKE vertical diffusion takes the cloud cover
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The interior stability and the surface layer's Richardson number weight the
saturated buoyancy by the cloud cover, so ``TteTkeVerticalDiffusion`` now
requires the ``clouds`` diagnostic (the Sundqvist cover that every packaged
ECHAM stack composes upstream of it; a hand-composed stack without a cover
term is refused at construction), ``VDiffState`` has a required
``cloud_fraction`` field, ``prepare_vertical_diffusion_state`` and
``vertical_diffusion_scheme`` take ``cloud_fraction`` after ``qi``, and
``compute_richardson_number`` takes the state instead of
``(u, v, temperature, height_full, height_half)``. See
:doc:`science/vertical_diffusion`.

Configuration changes
---------------------

``+experiment=`` is now ``+configuration=``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The packaged preset group was renamed, with **no compatibility alias group**:

.. code-block:: console

   $ python -m jcm.main +experiment=t63-echam-jam      # v2
   $ python -m jcm.main +configuration=t63-echam-jam   # v3

(From v3.1 ``t63-echam-jam`` runs the M7 population; the MAM4 configuration
these lines named is now ``t63-echam-jam-mam4``.)

The Python door moved with it — ``jcm.experiments`` → ``jcm.configurations``
(``load()``, ``available()``). A downstream project that composes the tree
through ``hydra.searchpath: [pkg://jcm.config]`` must also change
``+experiment@<node>=<name>`` to ``+configuration@<node>=<name>``; JAX-ESM
composes ``+experiment@atmosphere=<name>`` and has to move in the same cycle.

``+advection=`` is gone; ``dycore.advection`` replaces it
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Semi-Lagrangian is the Dinosaur backend's default transport, and the one the
automatic (physics-decided) choice always uses for tracer-carrying physics:
Eulerian spectral transport rang negative on sharp emission sources and NaN'd
the aerosol microphysics. An explicit Eulerian request with tracers is not an
error — it runs, but logs a warning. The top-level ``+advection=...`` config
group no longer exists, and the backend refuses to build on a dinosaur
without the SL classes, naming what to install.

The scheme is now ``DinosaurDycore(advection=...)`` / ``dycore.advection``,
default ``None`` / ``null`` = *the physics decides*. SPEEDY declares the
Eulerian spectral core it was formulated on (it carries no extra tracers,
and semi-Lagrangian costs ~4x its CPU step for nothing), so **SPEEDY runs
Eulerian exactly as in 2.x** with no code change. ECHAM, JAM, Held–Suarez and
any SPEEDY composition that adds tracers run semi-Lagrangian; an explicit
``eulerian`` with tracer-carrying physics runs but warns. See
:doc:`design/dinosaur_transport_selection`.

``diffusion.tracer_positivity`` is **not** gone. It survives as a
mass-conserving hole-filler at the dynamics-to-physics boundary, rather than
the positivity mechanism it had to be on the Eulerian path, and it still
resolves the same way:

* ``auto`` (the default) enables it **only** when the physics advects
  prognostic aerosol — that is, ``physics=echam-jam*``, where
  ``aerosol_module == "jam"``. Every other composition (``speedy``, ``echam``,
  ``echam-rrtmgp-2m``, ``held_suarez``, a custom term list) resolves ``auto``
  to **off**, so those runs stay bit-identical to a run without the filter.
* ``true`` / ``false`` force it on or off regardless.

**So do not blanket-delete** ``diffusion.tracer_positivity=true`` **from a v2
command line.** On a JAM command it is redundant — ``auto`` already enables it,
which is why the canonical configuration in
:doc:`design/dinosaur_sl_jam_configuration` no longer passes it. On any
**non-JAM** command dropping it *turns the filter off*, which is a real change
wherever a tracer reaches the boundary negative. Keep the explicit value there,
or delete it deliberately.

A shape consequence worth knowing if you index a dycore-native state: every
extra tracer is **nodal** (gridpoint-shaped) under semi-Lagrangian transport,
and so is ``specific_humidity`` (``dycore.nodal_humidity``, the default; it is
**modal** on the Eulerian core and with ``nodal_humidity: false``), while
vorticity, divergence, temperature and surface pressure are modal.

.. _v3-tiedtke-parameters:

Tiedtke: no CAPE trigger; the surrogate widths are renamed and static
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The Tiedtke-Nordeng scheme takes ECHAM's trigger, type, ascent-termination and
precipitation-onset decisions exactly, and each carries the derivative of a
logistic surrogate (see :ref:`v3-tiedtke-decisions`). ECHAM has no CAPE
trigger, so its parameters are gone, and the widths that used to smooth the
forward model now shape only the derivative. They are static fields of
``ConvectionParameters`` (``pytree_node=False``), so they are not optimised
and a gradient with respect to them does not exist:

.. list-table::
   :header-rows: 1
   :widths: 30 38 32

   * - v2 field
     - v3
     - Units
   * - ``trigger_cape``, ``smooth_trigger_j``
     - removed (ECHAM has no CAPE trigger)
     - –
   * - ``smooth_rh``
     - removed (no code read it)
     - –
   * - ``smooth_term_buoy``
     - ``ascent_buoyancy_width``, default 0
     - K (was m/s²)
   * - ``smooth_term_mf``
     - ``ascent_mass_flux_width``, default 2e-3
     - fraction of the cloud-base flux
   * - ``smooth_term_cond``
     - ``ascent_condensate_width``, default 0 (reference derivative)
     - kg/kg
   * - ``smooth_precip_pa``
     - ``precip_onset_width``, default 2000
     - Pa
   * - ``cu_dqcv_width``
     - ``deep_convergence_width``, default 0 (reference derivative)
     - kg m⁻² s⁻¹
   * - –
     - ``sub_cloud_supply_width`` (kg m⁻² s⁻¹) and
       ``cloud_base_excess_width`` (fraction of ``zdqmin``), new, default 0
       (reference derivative)
     - the ``zlo1`` gate
   * - –
     - ``cloud_base_interpolation``, default False
     - derivative of complete neighboring cloud-base columns
   * - –
     - ``lfs_interpolation``, default True
     - derivative through neighboring downdraft starts and their closures
   * - –
     - ``cape_buoyancy_width``, default 0.01 m/s²
     - LFC/EL window of the separate CAPE/CIN diagnostic

An override of a removed or renamed field is rejected with the list of valid
fields, from Hydra (``+physics.convection.trigger_cape=...``,
``physics.terms.tiedtke_convection.params.smooth_term_buoy=...``) and from
``ConvectionParameters.default(...)``. A tuning experiment that varied
``trigger_cape`` has no ECHAM counterpart to move to; the ECHAM parameters of
the trigger are ``cu_cminbuoy``/``cu_cmaxbuoy``/``cu_cbfac`` (the sub-grid
buoyancy excess ``zlift``) and the entrainment rates. Setting a width to zero
selects the reference derivative, which is zero across each decision.
Set ``lfs_interpolation=False`` as well to keep the downdraft-start index
fixed in derivatives (``cloud_base_interpolation`` is off by default).
Positive ``deep_convergence_width`` values blend
complete shallow and deep outputs, including their closures.
``ConvectionParameters`` is a ``flax.struct`` dataclass: ``.replace`` works
as before, while ``tree_math`` arithmetic on it (``params * 2``) does not.

``ConvectionParameters.cevapcu`` changes meaning. In v2 it was a linear rate
in the downdraft's pseudo-evaporation (default ``2.0e-5``); the v3 downdraft
evaporates by ECHAM's ``cuadjtq``, and ``cevapcu`` is the leading coefficient
of ECHAM's sub-cloud rain-evaporation profile (``iniphy.f90:87-89``), with
ECHAM's ``1.93e-6`` as the default. A v2 override does not carry over:
**a value on the old 2.0e-5 scale is 10.4 times ECHAM's profile**, so express
a scaling as the factor times ``1.93e-6``.

.. _v3-echam-radiation:

ECHAM composes RRTMGP from both doors; ``"grey"`` is rejected
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The grey two-stream radiation is an idealized scheme — in the same class as
Betts-Miller convection — with no ECHAM reference and no validation in an ECHAM
composition. v2 composed it into the ECHAM stack from both doors
(``physics=echam`` and a bare ``echam_physics()``). In v3 both compose RRTMGP.

On the CLI, ``physics=echam`` is the RRTMGP term list, so the separate
``echam-rrtmgp`` group was redundant and **was deleted**:

.. code-block:: console

   $ python -m jcm.main physics=echam-rrtmgp   # v2 — now a Hydra missing-config error
   $ python -m jcm.main physics=echam grid=echam_t63_l47_hybrid   # v3 — the same term list

(The ``+configuration=t63-echam-rrtmgp`` *configuration* preset is a different
group and still exists.) The factory-built presets (``echam-jam*``,
``echam-forced-flux``) reject ``physics.radiation_scheme=grey``.

In Python, ``echam_physics()`` defaults to ``radiation_scheme="rrtmgp"``; the
accepted strings are ``"rrtmgp"`` and ``"emulated"`` (the neural-network
emulator of RRTMGP, the fast option), and ``"grey"`` raises ``ValueError``.
A study that wants the idealized scheme in the ECHAM stack composes it
explicitly, as a term:

.. code-block:: python

   from jcm.physics.echam.echam_terms import echam_physics
   from jcm.physics.radiation.grey_two_stream import GreyTwoStreamRadiation

   echam_physics()                                           # RRTMGP
   echam_physics(radiation_scheme="grey")                    # v3: ValueError
   echam_physics(radiation_scheme=GreyTwoStreamRadiation())  # explicit, idealized

Radiation parameters go to the term's constructor
(``GreyTwoStreamRadiation(params=RadiationParameters.default(...))``); passing
``radiation=`` alongside a term instance is rejected, since the instance carries
its own. Tests that only need a cheap composition use
``jcm.physics.echam.testing.idealized_echam_physics``, which does exactly this.

JAM no longer composes MACv2-SP
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``echam_physics(aerosol_module="jam")`` no longer also builds
``Macv2SpAerosol``. MACv2-SP was a stopgap that filled the shared ``aerosol``
optics/Twomey slot before JAM had its own coupling; JAM now owns that slot
through an ``AerosolCarrySeeder`` and supplies the direct effect through
``JamOpticsTerm``, including the grey scheme's broadband 550 nm profile fields
so grey+JAM keeps a direct effect. With ``jam_optics=False`` the aerosol is
radiatively passive (all-zero optics) — a clean A/B control.
``aerosol_module="macv2sp"`` is unchanged and still the default.

**Breaking: JAM + the one-moment cloud scheme is rejected at compose time.**
``echam_physics(aerosol_module="jam", cloud_scheme="1m")`` raises. JAM's wet
scavenging keys to the process-time ledger the two-moment scheme publishes,
and the cover-keyed reconstruction that let 1M work was removed rather than
kept as an unvalidated path.

**Breaking: aerosol output variables are renamed into namespaces.** The
top-level ``aerosol_optical_depth`` key is removed — it collided with the
unrelated per-band ``RadiationInput`` field — and its value lives on as
``jam_optics.aod_550``. The internal ``aerosol`` struct that radiation and the
microphysics read by attribute is unchanged; only the output keys move.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - v2 output key
     - v3 output key
   * - ``aerosol.aod_total``
     - ``macsp.od550aer``
   * - ``aerosol.aod_anthropogenic``
     - ``macsp.aod_anthropogenic``
   * - ``aerosol.aod_background``
     - ``macsp.aod_background``
   * - ``aerosol.aod_profile``
     - ``macsp.aod_profile``
   * - ``aerosol.ssa_profile``
     - ``macsp.ssa_profile``
   * - ``aerosol.asy_profile``
     - ``macsp.asy_profile``
   * - ``aerosol.cdnc_factor``
     - ``macsp.cdnc_factor``
   * - ``aerosol.Nccn``
     - ``macsp.nccn``
   * - ``aerosol.angstrom``
     - ``macsp.angstrom``
   * - ``aerosol_optical_depth``
     - ``jam_optics.aod_550``

JAM's own column optics publish under ``jam_optics.*``
(``aod_550``, ``aod_profile``, ``ssa_profile``, ``asy_profile``, ``angstrom``,
plus ``aod_sw_per_band`` / ``aod_lw_per_band``). Note that
``jam_optics.aod_550`` is a band-centre approximation, distinct from the
Mie-based ``od550aer`` of the ``aerocom_optics`` pass.

.. _v3-align:

Forcing files must declare climatology or dated
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

v2's ``align: auto`` looked at a file's time axis and treated anything
spanning at most ~one year as a climatology, replaying it every model year. A
year of monthly samples from one real year looks exactly like a monthly
climatology, so a one-year transient archive was silently recycled. v3 does
not guess (#884): ``auto`` resolves only data-mirror and packaged products,
from the kind the mirror manifest records, and **raises for any other file**.

What now errors, and the one-line fix:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - v2 usage
     - v3 fix
   * - ``forcing.file=/my/sst_clim.nc`` (align left ``auto``)
     - add ``forcing.align=wrap_year`` (or ``by_date`` / ``by_date_interp``
       for dated samples)
   * - a user ``forcing.ozone_file`` / ``emissions_file`` / ``oxidants_file``
     - add ``forcing.ozone_align=...`` / ``forcing.emissions_align=...``
       (scalar, or one mode per list product) / ``forcing.oxidants_align=...``
   * - ``forcing.prescribed_surface_flux.file`` with a time axis
     - add ``forcing.prescribed_surface_flux.align=...``
   * - ``forcing.prescribed_surface_flux`` with an interactive physics preset
     - compose a forced-mode consumer (``physics=speedy-forced-flux`` /
       ``echam-forced-flux``); without one the block is rejected, never
       silently ignored
   * - ``ForcingData.from_dataset(ds)`` with a time axis
     - pass ``align_mode="wrap_year"`` (an in-memory dataset has no manifest
       identity, so ``auto`` always raises)
   * - ``ForcingData.from_file(path)`` / ``OzoneClimatology.from_file(path)``
       / ``read_anthropogenic_emissions(ds)`` / ``read_prescribed_aerosol_emissions(ds)``
       on a user file
     - pass ``align_mode=...``

``hf://`` mirror paths, their fetched Hugging Face cache files, and the files
packaged under ``jcm/data/bc`` (the SPEEDY T30 and T63 climatologies) keep
resolving under ``auto``; every shipped configuration and the ``amip`` /
``era5`` presets are unchanged. The declared mode is also checked: a
prescribed-flux file declared ``wrap_year`` must hold exactly twelve monthly
samples January to December, a declared ozone climatology must have twelve
months, and a date-aligned input must cover the run window
(:ref:`v3-persist`).

.. _v3-persist:

Dated inputs must cover the run, or declare a hold
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

v2 looked up a dated (``by_date`` / ``by_date_interp``) input by clamping to
its first or last sample outside its time axis, so a transient run past the
end of its SST, ozone, emission or oxidant archive quietly reused the final
record, and a ``{year}`` range past a product's ``available_years`` quietly
reused the edge-year file. v3 applies the #884 rule to that too: what an input
does outside its archive is **declared**, per input, never inferred.

Each dated input has a ``persist`` knob next to its ``align`` knob:
``forcing.persist`` (the surface file and the GHG series in it),
``forcing.ozone_persist``, ``forcing.emissions_persist`` (a scalar, or one
value per ``emissions_file`` product), ``forcing.oxidants_persist``,
``forcing.macv2_persist`` and ``forcing.prescribed_surface_flux.persist``. The
Python readers take the same ``persist=`` argument. There are two values:

* ``strict`` (the default): the input must cover the run window, or the run
  fails before it is compiled, and ``forcing.years`` outside the product's
  available years fails at build time before anything is fetched. Every entry
  point checks this: ``Model.run`` / ``resume`` / ``run_from_state``,
  ``PrescribedStateModel.run``, and the CLI and ``jcm.configurations.load``
  with the configured ``run.start_time`` + ``total_time`` window.
* ``hold``: holding the edge samples (and the edge-year file) past the archive
  is the intended experiment. jcm warns once, naming the input, its last
  covered date and the run end, and records the policy in the output
  provenance (``jcm_prov_dated_input_persistence``).

``wrap_year`` climatologies cover every date and are unaffected. The covered
span of an archive is its CF ``time_bnds`` when the reader has them, otherwise
one end-sample interval of slack at each end, so a Jan-1…Dec-1 or mid-month
monthly archive covers its calendar year
(:doc:`design/forcing_time_semantics`).

What now errors, and the fix:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - v2 usage
     - v3 fix
   * - a transient run past its archive's end (e.g. ``forcing=amip
       forcing.years=[2020,2024]``, or emissions ``{year}`` files ending 2022
       in a 2030 run)
     - cover the run with data, or declare the hold:
       ``forcing.persist=hold`` / ``forcing.ozone_persist=hold`` /
       ``forcing.emissions_persist=hold`` / ``forcing.oxidants_persist=hold``
   * - a dated file whose dates do not match ``run.start_time`` (e.g.
       ``forcing.years=[1979,1983]`` left on the default 2000 start)
     - set ``run.start_time`` to the period the file covers
   * - ``ForcingData.from_file`` / ``OzoneClimatology.from_file`` /
       ``read_anthropogenic_emissions`` / ``read_oxidant_vmr`` on a dated file
       used past its end from Python
     - pass ``persist="hold"`` (or ``ForcingData.from_bundles(...,
       persist="hold")``)
   * - ``forcing=macv2_sp`` in a year after the file's last real year (SPv2.1:
       2023; v2 forward-filled the trailing fill years)
     - ``forcing.macv2_persist=hold``

``forcing=era5`` declares ``ozone_persist: hold``: its surface files run to 2024
but the ozone bundles end in 2022, and holding 2022 ozone for 2023–24 is the
preset's stated choice. Its transient emissions, if you add them, stay
``strict``.

.. _v3-cloud-overlap:

Cloud overlap defaults to maximum-random
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``RadiationParameters.cloud_overlap`` defaults to maximum-random (code 1),
ECHAM6.3's default, instead of exponential overlap with a 2 km decorrelation
length (code 2). RRTMGP's McICA sampler draws it by ECHAM's rank rule, and
``radiation.total_cloud_cover`` follows it (ECHAM's ``cld_cvr`` in
expectation). The grey scheme's fluxes are the same under both rules; the
emulator's fluxes carry the overlap it was trained on (exponential, #881).
Over days 5-10 of ``t63-echam-1m`` the switch alone (measured at 82c2f294)
lowers that cover by 1.0 point and raises the net TOA radiation by 0.55 W/m²,
a small part of the cloud changes below. To keep exponential overlap:

.. code-block:: python

   from jcm.physics.radiation.radiation_types import (
       CLOUD_OVERLAP_EXPONENTIAL, RadiationParameters)

   RadiationParameters.default(cloud_overlap=CLOUD_OVERLAP_EXPONENTIAL,  # 2
                               cloud_decorrelation_km=2.0)

.. code-block:: console

   $ python -m jcm.main +configuration=t63-echam-1m \
       +physics.terms.rrtmgp_radiation.params.cloud_overlap=2    # term-list presets
   $ python -m jcm.main +configuration=t63-echam-jam \
       +physics.radiation.cloud_overlap=2                        # factory presets

Other config-surface changes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* **One run schema.** ``run/default.yaml`` is the complete base and
  ``longrun`` / ``smoke`` / ``pyses_year`` inherit from it, so
  ``run.checkpoint_path=...`` works on every run group without guessing
  between ``run.``, ``+run.`` and ``++run.``.
* **Emission inputs default to** ``auto``. ``physics=echam-jam* grid=...``
  alone now composes the per-grid emission bundles, resolving
  ``hf://bundles/<grid>/{emissions_pd,dms,dust}.nc`` plus level-matched
  oxidants at build time, the same convention ``ozone_file: auto`` already
  used. **The fetch is eager**, so a cold cache with no network fails at
  startup rather than mid-run. An explicit ``null`` still opts out.
* **MACv2-SP weights are a mandatory key** when you want real plumes:
  ``forcing=macv2_sp`` with ``forcing.macv2_sp_file=...``.
  ``MACv2.0-SP_v1.nc`` is not on the data mirror, and the default all-ones
  weights are a perpetual year 2005.
* **The emulated radiation scheme ships trained weights.**
  ``echam_physics(radiation_scheme="emulated")`` used to build random weights
  that NaN'd within a step; ``weights_file`` now defaults to ``"auto"``
  (packaged weights). An ``emulator_weights_file`` given for a non-emulated
  scheme is rejected.
* **The L40 vertical table is deleted.** Its truncated ``vct`` put the model
  top at 274 hPa. ``40`` is gone from both supported-count lists and
  ``get_echam_levels`` asserts a composed top below 1000 Pa.
* **2M aggregation and autoconversion defaults.** ``CloudParams2M.default()``
  uses ECHAM's generic ``ccsaut = 95``, as in v2; v3 development builds used
  ECHAM-HAM's 900. It also uses ECHAM-HAM's prognostic-CDNC ``ccraut = 10.6``
  instead of v2's 15. The ``echam-2m`` presets set 95 and 15 themselves, so
  only a 2M scheme built in Python without a preset, and the JAM members,
  see the ``ccraut`` change.
* **New config-trap warnings** (warnings, never errors) fire on: JAM with
  aquaplanet terrain; ``forcing=from_file`` with aquaplanet terrain; a
  prognostic aerosol module with every emission input explicitly nulled;
  MACv2-SP on default all-ones weights; and transient by-date forcing composed
  with present-day JAM emission bundles.

.. _v3-datetime:

One real datetime clock
-----------------------

Model time now follows Gregorian dates, including February 29, at whole-second
precision. Timezone-aware inputs are normalized to UTC; naive inputs use the
same timeline. Days contain 86,400 seconds; leap-second timestamps are not
supported. Replace
``start_date`` with ``start_time`` and remove the ``calendar`` argument.
Use exactly one of a fixed ``total_time`` or an absolute ``end_time``:

.. code-block:: python

   model = Model(..., start_time="2000-01-01")
   daily = model.run(forcing=forcing, end_time="2001-01-01",
                     save_interval="1D", output_averages=True)
   monthly = daily.monthly_means()

Numeric run durations remain days. Strings such as ``"6h"`` and ``"1D"``
are fixed durations; ``"1 month"`` and ``"1 year"`` are rejected because
months and years have different lengths. In Hydra, select an endpoint with
``run.total_time=null run.end_time=2001-01-01``.

Run and save durations must divide exactly into model steps, and the run must
contain complete save intervals. An interval mean is labelled at the midpoint
of its exact bounds, which may fall on a half second for an odd-length
interval (e.g. a 1 s step with ``save_interval="3 seconds"``).

Seasonal physics now evaluates January 1 at phase zero in every year. The v2
default instead inherited an epoch-dependent offset (seven days on
2000-01-01), so one-day ECHAM and longer climate fingerprints change even
though the physics equations do not. The ECHAM regression shift was isolated
by running the v3 integrator with the legacy phase before updating that
reference; see `issue #876 <https://github.com/climate-analytics-lab/jax-gcm/issues/876>`_.

Interval means include ``time_bounds`` and midpoint labels. Monthly means
weight each contributing interval by its duration; snapshots cannot be
converted into interval means after the run. Observers keep their own
sampling: this helper aggregates only the primary output stream. See
`issue #876 <https://github.com/climate-analytics-lab/jax-gcm/issues/876>`_
for the forcing and partial-month contracts.

Whether an input repeats every year or is dated is always declared
(:ref:`v3-align`); the clock decides what each declared mode selects. A
``wrap_year`` climatology is replayed on the real calendar: twelve records are
January to December, each held from the 1st of its month (#805); a 365/366
record table is a nominal-date daily climatology, where a 365-record table
holds February 28 on February 29 and March 1 still selects March 1; any other
length (e.g. MACv2-SP's weekly annual cycle) keeps equal fractions of the
actual year. A climatology's own stamps are read only for their month and day,
so idealised-calendar climatologies still load. Dated ``by_date`` /
``by_date_interp`` input is placed on the exact clock: no-leap dated inputs
retain their nominal date components, and ``by_date_interp`` interpolates
across the actual bracketing dates, including a missing leap day. Unsupported
transient 360-day and Julian axes are rejected at ingestion; preprocess those
explicitly with xarray. Every dated input must cover the run window, or
declare that holding its end samples is intended (:ref:`v3-persist`).

Coupled output must use the shared public conversion instead of multiplying
floating epoch days into nanoseconds:

.. code-block:: python

   from jcm.predictions import output_time_labels

   # exact_times is a jax_datetime.Datetime axis shared by the components.
   labels = output_time_labels(exact_times)
   ocean = ocean.assign_coords(time=labels)

The result is exact ``datetime64[ms]``; integer-second model labels are
preserved, and interval midpoints are exact to the millisecond: an
odd-length interval's midpoint falls on a half second and is represented
exactly (``ModelPredictions.time_labels`` and ``to_xarray`` compute it from
the exact bounds). Floating days-since-epoch input is rejected. The trajectory serializer uses
the same conversion, preventing tiny timestamp differences from expanding
an xarray merge into two interleaved axes (#862).

A saved run now includes its exact datetime and integer step count. External
couplers must preserve the complete ``RunState`` or pass ``time`` and ``step``
explicitly to ``restore_state``. Dycore ``sim_time`` alone is insufficient.
``run_from_state_with_carry`` now requires ``initial_time`` and
``initial_step`` and returns ``(RunState, ModelPredictions)``; continue with
all four fields of ``RunState`` (``dynamics``, ``physics``, ``time``, ``step``).
See :doc:`advanced_features` for a complete external-stepper example.
``run.mode=prescribed`` places each state at its own time. A dated state
file (every v3 output) supplies the first state's time itself, so
``run.start_time`` may be omitted; if it is set and differs, the config wins
with a warning naming both times. An older output whose ``time`` axis is
elapsed time carries no date and requires ``run.start_time``.
Checkpoints predating the exact clock can only be imported as initial
conditions (``as_initial_condition=True``), starting at the new model's
``start_time``. Unstamped files additionally require the unit assertion
explained below.

.. _v3-checkpoints:

Checkpoint compatibility
------------------------

.. warning::

   **A v2 checkpoint is refused by v3, by design.** It carries no
   ``schema_version`` stamp, and without one the loader cannot tell which unit
   convention its numbers follow — which matters because v3 changed that
   convention, and changed it *differently per physics package*. Rather than
   restore plausible-looking numbers that are wrong by a factor of 1000,
   ``load_checkpoint`` refuses and names the file.

The mechanism, and how to get a v2 state in anyway
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``save_checkpoint`` now stamps every file with ``schema_version``, the writing
``jcm`` version, and every state array **under its pytree name** rather than
its position. Matching on names is what makes ordinary upgrades survive: a
physics-carry field a newer jcm added is seeded from the freshly bootstrapped
carry, one it removed is dropped, both logged at INFO. **The struct-growth
breakage that invalidated every checkpoint in the 2.x line is therefore gone**
— that was reason (1) in earlier drafts of this guide and it no longer applies.

Still refused, because no automatic answer is safe:

* a different grid, level count, precision or physics composition — the file
  names the leaf;
* a changed field set under a carry slot a term declares **prognostic**
  (``PhysicsTerm.prognostic_carry_slots``). JAM's cloud-borne aerosol phase is
  the one case today: it lives only in the carry, so seeding it would invent
  mass and dropping it would destroy mass;
* **any unstamped file**, i.e. anything written before v3.

For that last case there is a deliberate escape hatch. You assert the file's
convention yourself, per leaf:

.. code-block:: python

   from jcm.checkpoint import load_checkpoint

   # a pre-#824 ECHAM donor: its stored mass mixing ratios are 1000x small
   load_checkpoint(model, path, as_initial_condition=True, unstamped_scale={
       "tracers.specific_humidity": 1000.0,
       "tracers.qc": 1000.0,
       "tracers.qi": 1000.0,
   })

   # or, having checked the file is already in the current convention:
   load_checkpoint(model, path, as_initial_condition=True, unstamped_scale={})

and, for a *fresh start from* a saved state, from the CLI through the ``init``
group:

.. code-block:: console

   $ python -m jcm.main init=from_state init.file=<path> \
       'init.unstamped_scale=["tracers.specific_humidity=1000","tracers.qc=1000"]'

An empty mapping asserts "already in the current convention"; a name that is
not a leaf of this model, or is not a floating-point leaf, is rejected rather
than silently ignored. Use it only when you know how the file was written.

.. warning::

   **A pre-3.0 campaign cannot be resumed from the command line.** This is a
   deliberate break, not an oversight: ``run.checkpoint_path`` has **no**
   rescale knob, and is not getting one. The hatch above is on the ``init``
   group and on the Python API only, so
   ``python -m jcm.main run.checkpoint_path=<pre-3.0 file>`` refuses and there
   is no override to add.

   You have two options:

   1. **Regenerate the state on 3.0** — the clean choice if the spin-up is
      affordable.
   2. **Launder the file once through Python**: load it with the assertion, then
      save it back out. The result is an ordinary stamped 3.0 checkpoint that
      the CLI resumes normally.

   .. code-block:: python

      from jcm.checkpoint import load_checkpoint, save_checkpoint

      model = ...                      # the same composition the donor used
      model.bootstrap_state()
      days = load_checkpoint(model, "old.msgpack", unstamped_scale={...})
      save_checkpoint(model, "migrated.msgpack", elapsed_days=days)

   ``save_checkpoint`` stamps whatever it writes, so ``migrated.msgpack``
   carries ``schema_version`` and loads with no assertion at all — verified
   end to end, including that the elapsed-day count survives the round trip, so
   the resumed run continues on the donor's clock rather than restarting it.

.. important::

   **The 1000x factor is ECHAM's, not SPEEDY's — do not copy the entries
   across.** Before v3 the bridge stored ``gridpoint_q x 1e-3``, while the
   *gridpoint* humidity itself was package-specific: ECHAM's schemes were
   kg/kg-native, so an ECHAM donor's store is physical/1000 and needs the
   ``x1000``; SPEEDY's were g/kg-native, so the two factors cancelled and a
   SPEEDY donor's store is **already physical**. Scaling a SPEEDY donor by 1000
   would be the same error in the opposite direction.

The full policy, the evidence behind it and the rule for bumping the schema
are in :doc:`design/checkpoint_compatibility`; the shipped
``jcm/config/init/from_state.yaml`` carries the same warning next to the knob.

What changed underneath
^^^^^^^^^^^^^^^^^^^^^^^

For reference, the two convention changes the stamp exists to disambiguate:

* **Gridpoint humidity** is kg/kg on every package (#666) — see
  :ref:`v3-q-units`. What the *dycore* stored for it changed with it, and
  differently per package, as above.
* **Mass mixing-ratio tracers** — cloud condensate, aerosol mass, gas mass —
  are stored unscaled in kg/kg rather than nondimensionalised (#824), so a
  pre-v3 file's values are 1000x smaller than the new convention. Tracers
  declaring ``nondimensionalize=False`` (number concentrations, volume mixing
  ratios) are unaffected.

If none of this applies to your situation, the simplest path is unchanged:
start from a fresh initial state, or from a gridpoint ``PhysicsState``, which
carries no dycore convention at all.

Science-changing fixes
----------------------

These change the climate of a configuration you did not otherwise touch.
Directions and magnitudes are quoted only where a measurement exists; where a
change was not quantified, this guide says so rather than estimating.

.. _v3-moist-dynamics:

Moist dynamics on hybrid levels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The geopotential handed to physics is now built from **virtual** temperature,
and the hybrid primitive equations carry the condensate loading too:
``Tv = T (1 + (Rv/Rd - 1) q - Σ q_condensate)``, following ECHAM6's
``dyn.f90::ztv`` and the identical expression for the physics geopotential in
``physc.f90::ztvm1``. The condensate set is whatever the composition declares
of ``qc``/``qi``/``qr``/``qs``; including prognostic rain and snow is a
deliberate departure from ECHAM6, whose one-moment scheme carries no
prognostic precipitation.

Measured at T21L47: with the coupling off, ``T`` and ``q`` are bit-identical
to the previous store and global condensate mass agrees to 1 part in 1e7. With
it on, **temperature responds by up to 0.37 K locally against a 0.26 K Tᵥ
deficit at peak condensate**. Pure-sigma (SPEEDY) configurations keep a dry
dynamics; only their physics geopotential changes.

.. _v3-mass-fixer:

A mass fixer on semi-Lagrangian transport, on by default
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Semi-Lagrangian transport was **creating** tracer mass: the quasi-monotone
limiter rectifies interpolation error, so clipping an undershoot can only add
mass. Measured over 90 days at T63L47 with ``echam-jam-aerocom``, dust gained
**+61 to +67 ng/m²/s, about 20% of its own emission flux**, steadily; sea
salt's entire net budget balance was the transport term.

v3 applies an ECMWF-style proportional mass fixer (Diamantakis & Flemming
2014) — one global rescaling factor per nodal tracer per step, clipped to
``[2/3, 1.5]``. Dust's transport term falls to **+0.02 to +0.15 ng/m²/s** and
every species closes to ±0.2 ng/m²/s. Because ``qc``/``qi`` also ride nodal
transport, **cloud-condensate advection becomes conserving too** — a
deliberate behaviour change, not a side effect. Opt out with:

.. code-block:: python

   from jcm.dycore.dinosaur import DinosaurDycore

   dycore = DinosaurDycore(
       coords=coords, terrain=terrain, dt_seconds=1800.0,
       sl_options={"mass_fixer": False},
   )

The same switch also turns off the fixer for ``specific_humidity``.
That fixer, together with cubic vertical interpolation, closes the global
water budget: before them semi-Lagrangian transport created 0.22–0.24 mm/day of
water, about 9 % of precipitation (see :doc:`design/tracer_mass_conservation`).

Per-species ``budget_mass_<sp>`` / ``budget_ptend_<sp>`` / ``budget_dyn_<sp>``
diagnostics and one greppable log line per species per chunk make the residual
visible.

ECHAM surface albedo follows ECHAM 6.3
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ECHAM land albedo was a constant 0.15 (visible) / 0.25 (near-IR)
everywhere, ice sheets included, and ignored the background albedo and snow
cover the forcing carries. It is now ECHAM 6.3's per-tile albedo (background
plus prescribed snow cover, forest masking and glaciers over land;
temperature-dependent sea ice; zenith-dependent open water; see
:doc:`science/surface`). Over a 5-day January ``t63-echam-1m`` run the global
planetary albedo rises **0.274 → 0.300-0.302** and TOA absorbed solar falls
**251.2 → 241.6-242.1 W/m²**; ice-sheet surface albedo goes **0.22 → 0.85** and
snow-covered Northern-Hemisphere land **0.22 → 0.50-0.64** (the range spans
bundles with and without the new forest map). Any tuning of the TOA balance
or shortwave cloud radiative effect done before this change absorbed that
bias and should be redone.

Code that built ``SurfaceOpticsParameters(land_albedo_vis=...)`` must move
the value to the new structure, e.g.
``SurfaceOpticsParameters(albedo=EchamSurfaceAlbedoParameters(snow_albedo_max=0.75))``;
the three emissivity fields keep their names, and their defaults are now
ECHAM's single ``cemiss = 0.996`` (:doc:`release_notes`).

Cloud droplets follow ECHAM
^^^^^^^^^^^^^^^^^^^^^^^^^^^

RRTMGP and the emulator form the droplet and crystal radii inside the
radiation call from the step's condensate and droplet/crystal number, as
ECHAM's ``cloud_optics`` does, instead of reading the microphysics' radius
one step late with an 11 µm fallback wherever it was missing; and the 1M
radiation and 1M autoconversion both see ECHAM's prescribed droplet profile
(fewer droplets than the uniform 100 cm⁻³ the 1M scheme used). Over days
5-10 of a ``t63-echam-1m`` A/B the global-mean TOA net rises by
**3.4 W/m²** (2.1 from the radius alone), almost all of it a weaker
shortwave cloud radiative effect (**+4.1 W/m²**), and the liquid water path
falls by **16 %** (32 % over ocean) as the autoconversion speeds up;
precipitation does not change. On ``t63-echam-2m`` the TOA net moves by less
than the run-to-run spread (0.1 W/m²). Ten days measure the immediate
effect, not a climate. Any tuning of the 1M cloud water or shortwave cloud
radiative effect done before this change should be redone. Code that passed
``MicrophysicsParameters.default(base_cdnc=...)`` must drop the argument;
direct callers of ``radiation_scheme_rrtmgp`` pass the radii from
``jcm.physics.radiation.cloud_optics.radiation_effective_radii``.

.. _v3-echam-1m:

The ECHAM 1M cloud scheme and cloud cover are ECHAM6.3's
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The 1M scheme is ECHAM6.3's ``mo_cloud.f90::cloud`` and the cover its
``mo_cover.f90::cover``, compared against the compiled Fortran process by
process (see the release notes). The change a v2 user will notice is that the
1M no longer relaxes partially cloudy cells toward the grid-mean saturation
every step: condensation follows the step's increments, the dynamics among
them, and ECHAM's binary ``lo2`` switch sets the phase instead of a linear
238-273 K blend. Radiation sees the cover only where there is condensate, and
the default overlap is maximum-random (above).

Over days 5-10 of ``t63-echam-1m`` from a spun-up state, against dev with the
Sonntag saturation (#965), the global net TOA radiation rises by
**6.3 W/m²** (shortwave cloud effect **+23.9**, longwave **−17.2 W/m²**), the
liquid water path falls from **111 to 70 g/m²**, total cloud cover
(``radiation.total_cloud_cover``) from **71 to 55 %**, and the supercooled
liquid fraction at 243-248 K from **0.72 to 0.10**; precipitation rises by
0.10 mm/day. The 2M and JAM presets move by **−0.8 / −0.7 W/m²** net TOA
with the cover **6.4 / 6.5 points** lower and the liquid water path
**+7.1 / +5.9 g/m²** higher, and precipitation within 0.007 mm/day.
Identical-physics runs spread by about 0.2 W/m². Ten days measure
the immediate response, not a climate. Any tuning of the 1M cloud water, the
cloud radiative effects or the mixed-phase partition done before this change
should be redone, and every configuration whose truncation is not T63 (the
shipped T106 and T119 members, whose values are interpolated between T63 and
T127, and T127 or T255 grids) now takes its truncation's cloud parameters.

.. _v3-echam-land:

The ECHAM land: JSBACH's evaporation form and a skin energy balance
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In v2 the ECHAM hosts' land surface temperature was ``forcing.stl_am``, ERA5's
top-soil-layer monthly climatology, and the land evaporated as
``ρ·C·w·(q_s − q_a)`` with ``w = soilw_am``. A dry, hot surface therefore
evaporated like a wet one and never cooled. In v3 the land is a
prescribed-moisture land: JSBACH's humidity factors (``cair``/``csat``) on the
prescribed soil moisture, and a skin temperature from the surface energy
balance, solved implicitly with the lowest level, over a soil held at
``stl_am`` (see :doc:`science/surface` and
:doc:`design/land_skin_energy_balance`). Nothing fails; every ECHAM climate
number changes. Any tuning done against the old land surface should be redone.
Over days 5-10 of the T63 presets the land evaporates about half as much, land
precipitation falls by 43-46 %, ocean precipitation rises by 8-11 %, and net
TOA radiation rises by about 4 W m⁻² as the land loses cloud. Land convection
now peaks in the early afternoon instead of at night. The box budgets and the
240-day numbers are in :doc:`design/land_skin_energy_balance`.

What a user has to know:

- **New outputs** on ``surface``: ``land_surface_temperature`` (prognostic,
  carried), the land budget (``land_net_radiation``,
  ``land_sensible_heat_flux``, ``land_latent_heat_flux``,
  ``ground_heat_flux``, ``snow_melt_heat_flux``, ``land_heat_storage``,
  ``land_evaporation``, ``land_energy_residual``), and the factors (``cair``,
  ``csat``, ``water_stress_factor``, ``bare_soil_humidity``,
  ``canopy_conductance``), and ``land_albedo_at_solve``, the land albedo of
  the last radiation solve. ``surface.surface_temperature`` over land is now
  the skin temperature, not ``stl_am``.
- **To keep a prescribed land temperature** (fixed-SST and fixed-land-
  temperature forcing runs), set ``land_temperature="prescribed"``, e.g.
  ``+physics.terms.tte_tke_vertical_diffusion.land_params.land_temperature=prescribed``:
  the skin is the forcing's ``stl_am`` every step, with the JSBACH evaporation
  form unchanged.
- **New parameters**: ``JsbachLandParameters`` held by
  ``TteTkeVerticalDiffusion(land_params=...)``. Set them from the term-list
  presets as ``+physics.terms.tte_tke_vertical_diffusion.land_params.leaf_area_index=5``,
  or from the factory-built presets as ``+physics.land_surface.leaf_area_index=5``.
- ``VDiffParameters.default()`` now derives ``tpfac2 = 1/tpfac1`` and
  ``tpfac3 = 1 − tpfac2`` exactly (they were 0.667/0.333). Keep the three
  consistent if you override ``tpfac1``.
- **Checkpoints** written before this change restore normally; the new carry
  fields are seeded and the skin starts from ``stl_am``.
- **Direct callers of the TTE-TKE solver** (not the term):
  ``vertical_diffusion_step`` returns ``(tendencies, surface_fluxes, land)``
  and takes ``surface_momentum=(C_m, u_s, v_s)`` and
  ``surface_tiles=SurfaceTiles(...)`` instead of ``surface_exchange``,
  ``surface_target`` and ``latent_heat_exchange``. ``setup_matrix_system`` takes
  ``surface_momentum``, and heat and moisture couple per tile through
  ``couple_surface_tiles``. ``prepare_vertical_diffusion_state`` accepts
  ``surface_cair``/``surface_csat`` (default: ``surface_wetness`` for both, the
  former behaviour).

.. _v3-sso-nktopg:

Sub-grid orographic drag uses the grid's ``nktopg``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``LottMillerSso`` takes ECHAM's ``nktopg`` from the model grid
(``echam_nktopg``, the ``mo_ssodrag.f90::sugwd`` rule: level 45 of L47, 93 of
L95) instead of the model top. That level bounds the low-level layer whose
wind, stability and density drive the drag; at the model top the layer was the
whole column, and the scheme removed twice as much westerly momentum as the
surface friction supplied. Every ``echam_physics`` package is affected.

Measured from the ``ma-t63-l47`` warm state, days 20-30 against ERA5 January:
200 hPa zonal wind bias −7.8 → −1.8 m/s, 850 hPa −4.3 → −0.6 m/s, 500 hPa
height RMSE 180 → 73 m. ``sso_drag`` no longer has a default ``nktopg``;
callers pass ``echam_nktopg(a_half, b_half)`` for their grid. It also no longer
takes ``land_fraction``: like ECHAM's ``ssodrag`` it does not scale the drag by
the land fraction, which the whole-cell descriptors already carry.

.. _v3-upper-sponge:

The upper sponge is ECHAM's ``uspnge``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``UpperSponge`` damps only the zonal anomalies (m ≠ 0) of u, v and T, with
ECHAM's implicit factor, and ``run=longrun`` uses ECHAM's profile: the top
level only, 3 h. The v2 sponge damped the full wind over ten levels and
relaxed T to 250 K; that absolute target is gone, so
``run.sponge.target_T_K=...`` overrides now fail, and the constructor no
longer accepts ``target_T_K``. Its defaults are ECHAM's
(``UpperSponge()`` is the ECHAM sponge). The stratospheric and mesospheric
zonal-mean winds strengthen; the troposphere is unchanged within noise.

.. _v3-model-top:

The model top: log-pressure SL interpolation, the lmidatm zonal mean, ozone to the lid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Three changes act above ~100 Pa on the L47/L95 hybrid grids:

- The semi-Lagrangian step interpolates in the log of the reference sigma on
  hybrid grids (``dycore.sl_vertical_coordinate``; ``sigma`` reproduces the
  earlier rule). The trajectories are unchanged. Interpolating in sigma on the
  geometrically spaced L47 top misread vertical advection and amplified 2Δz
  structure under upwelling: at the summer pole the coldest 1 Pa cells ran
  ~20 K too cold and the 4.3 Pa level ~20 K too warm, and some trajectories
  formed ice and a runaway humidity dipole at 1–11 Pa (see
  :doc:`design/sl_vertical_interpolation`).
- The ECHAM ``lmidatm`` hyperdiffusion profile no longer diffuses the zonal
  mean, as in ECHAM; ``diffusion.diffuse_zonal_mean`` (``true`` restores the
  earlier behaviour) and ``DiffusionFilter.diffuse_zonal_mean`` expose it.
- ``forcing.ozone_file: auto`` at T63L47 resolves the zonal mean of the FZJ
  CMIP7 present-day climatology (the same source as the ``ma-*`` presets'
  bundle) instead of a CAM6chem file held at its 4 hPa value up to the lid;
  the T63L47 presets on ``auto`` lose a 60-80 K mesospheric warm bias.
  ``jcm.data.bc.interpolate_ozone`` raises for a source that stops below the
  model top unless ``allow_top_clamp=True``.

Warm states spun up before these changes are out of balance at the top and
adjust within about a week: those of the ``ma-*`` presets (FZJ ozone) carry a
summer mesopause too cold at 1 Pa and too warm at 4.3 Pa (L47), those of the
T63L47 presets on ``auto`` (``t63-echam-1m``/``2m``/``rrtmgp``, the release
fixtures among them) a mesosphere 60-80 K too warm.

SPEEDY shortwave heating is applied every step
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Every release from v1.0.0 through v2.0.1 is affected, and so is the
configuration described in the GMD paper.** The shortwave heating tendency was
returned only on a radiation step and zeroed on the other two of every three,
while fluxes and diagnostics were still recomputed every step — so the output
looked self-consistent. v3 caches the tendency and replays it.

At T31/L8 the TOA-minus-surface residual falls from **39.2 to 2.9 W/m²**
(against 2.5 W/m² for ``nstrad=1``) and the mean atmospheric temperature rises
from **237.1 to 242.5 K**. Over a three-year realistic-Earth run the imbalance
goes **44.8 → 4.5 W/m²**, the atmosphere warms **5.6 K**, and global
precipitation falls **3.48 → 2.75 mm/day**. The run is also ~11% faster.

Cloud cover is reported under maximum-random overlap
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Total cloud cover was scored as a column maximum, which is only a lower bound.
v3 uses ECHAM's own maximum-random overlap (``aclcov``): the model computes it
every step from the final cloud fraction and saves it as
``clouds.total_cloud_cover``, which the release-validation gate scores, and
``jcm.analysis.total_cloud_cover(cloud_fraction, dim="level")`` applies the same
recurrence to a saved profile for output that does not carry the field (the
overlap of a saved *time-mean* profile usually reads lower than the online
cover). This is a change of **definition**, not of physics — the audit found no defect in the
cover itself. The offset measured between the two definitions is **+0.147 /
+0.148** on a two-moment year, **+0.124 / +0.128** on a one-moment year and
**+0.110 / +0.111** on a two-moment JAM 90-day segment and **+0.06** on two
settled post-#707 control years; the spread across the
three available definitions is about **0.27 to 0.30**. The validation band
moved with it, to 0.5-0.9 for ECHAM. SPEEDY keeps 0.4-0.8 under its own key,
because its RH-based column cover has no profile to overlap.

**If you are comparing pre-release cover numbers, establish which definition
produced them first.**

Convection: ECHAM's own trigger chain
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Two non-ECHAM proxies were replaced by the reference logic: ``cubasmc``
(mid-level trigger) and ``zdqcv`` (deep iff column moisture convergence
exceeds 1.1x the surface latent flux, with a 200 hPa depth demotion). The
cloud-base saturation adjustment became ECHAM's damped ``cuadjtq`` Newton step,
replacing one that **created up to 42% water**; the downdraft wet-bulb now
closes moist static energy to ~1e-2 J/kg where it had been broken by up to
5 kJ/kg. θᵥ variance is a real prognostic budget published as ``thv_sigma``.

Over a 3-day T63L47 A/B the convection-type partition (none/deep/shallow/mid)
moves **38/9/33/21% → 38/10/52/0.2%** and convective/large-scale precipitation
**0.90/0.23 → 0.35/0.52 mm/day**. Treat these as mechanism and stability
evidence, not climate validation.

``cubasmc`` needs ``omega`` as a declared dycore field. ``Model`` switches the
provider on automatically for a capable backend; on pySES, which has none, use
ECHAM's own ``cu_lmfmid=false`` switch (see
:ref:`v3-limitation-omega`).

.. _v3-tiedtke-decisions:

Convection: ECHAM's decisions, exactly
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Tiedtke-Nordeng decides as ECHAM6.3 does, in the value, where the 2.x scheme
smoothed the decisions themselves (#968): a surface plume convects where
``cubase`` finds a buoyant cloud base, the sub-cloud layer gains moisture and
the cloud-base parcel carries more water than its environment (``cumastr``'s
``zlo1`` gate), and the first ascent passes an interface above cloud base; the
ascent ends at the first interface whose test fails; deep and shallow are
ECHAM's moisture-convergence test; the precipitation onset is ECHAM's
``zdnoprc`` depth; there is no CAPE trigger. The seeds carry ECHAM's static
energy, the sub-cloud supply integrates the whole pre-convection moisture
tendency (dynamics included) with no evaporation floor, a downdraft whose
level of free sinking lies above the final top is cancelled, and a failed
first ascent leaves no surface plume for the second. On 758 columns the port
takes ECHAM6.3's decision on every one, and matches its fluxes and tendencies
to 2.1e-12 or better, when it runs with ECHAM's physical constants
(``cumastr_reference_test.py``). With jcm's own constants, whose ``rv`` is
now ECHAM's (:ref:`v3-rv`), 2 of those 758 decisions differ, through the
latent heats; see :doc:`science/convection`.

**This changes results for every ECHAM configuration.** The derivatives are
those of logistic surrogates, so a finite-difference check of the scheme
disagrees with AD near a decision, by design
(:doc:`design/surrogate_gradients`).

.. _v3-moist-stability:

ECHAM boundary-layer stability is moist and cloud-weighted
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The TTE-TKE vertical diffusion's interior Richardson number and TKE buoyancy
are ECHAM6.3's moist, cloud-weighted buoyancy, and the surface layer takes the
lowest level's cloud cover. Over a 10-day ``t63-echam-1m`` A/B the global-mean
PBL height rises 187 → 200 m, the total cloud cover falls 0.566 → 0.527 (low
cloud 0.332 → 0.290), the latent heat flux rises 65.2 → 67.1 W/m², the reflected
shortwave falls 102.9 → 98.6 W/m² and the unstable fraction of the interior
interfaces falls 3.0 % → 1.3 %. The 1-day ECHAM regression trajectory moves by 13 %
in specific humidity (normalized RMS). The full table is in the release notes.

.. _v3-rv:

The vapour gas constant is ECHAM's
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``jcm.constants.rv`` is 461.51 J/(kg K), ECHAM-6.3's value, where 2.x had
461.0. ``vtmpc1`` (0.6078), ``cvv`` and ``rd/rv`` (0.62196) follow from it;
``eps`` stays 0.622 and is not ``rd/rv``. Every configuration that reads
``rv`` changes slightly: the ECHAM schemes' saturation humidity and virtual
temperature, the moist dynamics of hybrid-level dinosaur and pySES runs, and
the physics geopotential of every dinosaur run, which is built from the
virtual temperature. SPEEDY's physics does not read ``rv``; its 1-day
regression trajectory moves by at most 1.6e-6 (normalized RMS), through that
geopotential. The magnitudes for the ECHAM presets are in the release notes.
To reproduce a 2.x run, set the old value before building the model:

.. code-block:: python

   import jcm.constants as c
   c.set_constants(rv=461.0)

Two-moment microphysics: the process chain is inside the column scan
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The whole two-moment chain now runs inside the vertical scan, so each level
consumes the precipitation state the levels above produced in the same step.
Two processes were previously **dead code**: accretion by rain from above and
snow riming both read never-declared ``qr``/``qs`` tracers that were
identically zero, and are now Marshall-Palmer inversions of the carry fluxes.
Three latent defects were fixed: the mean ice radius was receiving an effective
radius in microns where the volume-mean radius in metres belongs (``r³`` off by
1e18), ``zqrho`` was ``1/ρ`` instead of ``1.3/ρ``, and ``peta`` was receiving a
dimensionless saturation ratio where ECHAM's ζ belongs. The
condensation-derivative ``zdqsdt`` was stepping 1.0 K while keeping the
factor for ECHAM's 0.001 K lookup step: ``zqcon`` at 285 K goes from
**1/644 to 0.357**.

**Breaking within the term:** the Sundqvist bolt-on is removed and the
two-moment scheme owns saturation adjustment itself. **Output semantics
change:** the one-moment term now also performs ECHAM's ``paclc``
write-back, so ``clouds.cloud_fraction`` means the post-microphysics cover
under *both* schemes. ``alhf`` became a derived property (``alhs - alhc``),
shifting Tiedtke's melting heat by 0.3%.

JAM wet scavenging keys to the process-time ledger
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The in-cloud scavenging rate scaled with the **end-of-step** cloud cover, so a
cell whose condensate fully converted within one step (cover 0, condensate 0)
received **zero removal in exactly the step with the largest removal**; and the
cloud-borne reservoir drained on the resuspension timescale whenever cover read
zero, letting up to **86% of it escape scavenging at a 1800 s step**. v3 reads
the two-moment scheme's ``ScavengingLedger`` — formation rates, process-time
cover and the evaporation ledger — and computes HAMMOZ's
``prep_wetdep_hydro`` fractions from it, with resuspension keyed to evaporation
rather than to cover.

One deliberate deviation from the reference: ECHAM-HAM itself has the dead zone
(a fully-converting cell gets a zero fraction); jcm reads zero pool with
positive formation as a scavenged fraction of 1.

JAM hygroscopic water volume
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Aerosol water was computed from the number-median radius as if it were the
volume-mean, understating the water volume by **2.70x** at σ_g = 1.6 (Aitken,
primary carbon) and **4.73x** at σ_g = 1.8 (accumulation, coarse). The fix is a
number-free growth-ratio form, exact for the whole lognormal at any σ_g. In a
6-day single-column A/B, ``od550aer`` falls **8.3%** while ``od550_wat`` nearly
doubles (**x1.96**) and water's share of ``od550aer`` goes **0.239 → 0.509**;
``od550_so4`` falls 59% purely as re-apportionment, not as a sulfate change.

Also from the dependency floor, with no jcm-side change: **dinosaur 1.5.0
fixes the hybrid-coordinate temperature equation**, so results on ECHAM hybrid
levels differ from runs made with earlier dinosaur builds. Sigma-level runs are
unchanged.

.. _v3-support-matrix:

Support matrix
--------------

:doc:`science/configurations` is the authoritative, exhaustive roster of the
packaged configurations, tiered, with grid, timestep and forcing per row. This
table is the other cut through the same information — **backend against physics
package** — because that is the axis a v2 user is most likely to assume is
free.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - physics package
     - Dinosaur (semi-Lagrangian)
     - pySES CAM-SE (``jcm[pyses]``)
   * - ``speedy``
     - **Release-validated**, T31 L8 on SPEEDY's sigma table (``speedy-t31``);
       every gate passes on ``3.1.0rc1``
     - Composes and builds; no packaged configuration, never validated
   * - ``echam`` (1M)
     - **Release-validated**, T63 and T106 L47; every gate passes on
       ``3.1.0rc1``. Both read the cover set fitted on the 2M host at T63
       (interpolated toward ECHAM's T127 row at T106); neither has a fit of
       its own (#1014)
     - No packaged configuration; composes with ``cu_lmfmid`` on since
       #1175 (:ref:`v3-limitation-omega`)
   * - ``echam-rrtmgp-2m``
     - **Release-validated**, T63 and T106 L47; every gate passes on
       ``3.1.0rc1``. T106 reads a cover blend interpolated from the T63 fit,
       not a fit of its own (#1014)
     - No packaged configuration; composes with ``cu_lmfmid`` on since
       #1175 (:ref:`v3-limitation-omega`)
   * - ``echam-jam``
     - **Release-validated**, T63 L47 and T63 L95 (``ma-t63-l47``,
       ``ma-t63-l95``) on ``3.1.0rc1``: each cold year fails only the
       six-month burden-drift line, which reads the seasonal POA, SOA and dust
       sources as drift, and a warm-started second year passes every gate
       (:doc:`design/jam_regression`)
     - Benchmark-validated at ne30 L47/L95, with ``cu_lmfmid=false`` and
       prescribed-emission-free (below)
   * - ``echam-jam-m7``
     - **Release-validated** (matrix member), T63 L47 (``t63-echam-jam``) on
       ``3.1.0rc1``, the same way (its cold year fails the drift line on OC
       and dust only); with its regression fixture; needs ``jcm[m7]``
     - No packaged configuration
   * - ``echam-emulated-2m``
     - Benchmark-validated, T63 L47
     - No packaged configuration
   * - ``held_suarez``
     - Composes and builds; no packaged configuration
     - Composes and builds; no packaged configuration
   * - Betts-Miller / RCE
     - Python-only (``jcm.rce.rce_physics``); unit tests, no Hydra group
     - No packaged configuration
   * - Grey two-stream radiation (idealized)
     - Python-only, composed explicitly as a term (``jcm.rce``, cheap tests);
       unit tests, no Hydra group
     - No packaged configuration

Betts-Miller is the default convection of the single-column RCE layer
(``jcm.rce``), which is a Python entry point rather than a Hydra group: no
``physics=`` or ``+configuration=`` option composes it, and its coverage is the
``rce_test.py`` / ``betts_miller_test.py`` unit suites. The separate
``tools/release_validation/scm_check.py`` is **not** an RCE check despite
borrowing ``jcm.rce``'s column setup — it drives ECHAM+JAM with Tiedtke
convection on one prescribed column.

The grey two-stream radiation is likewise an idealized scheme with no Hydra
group: it is not an ECHAM radiation option (``echam_physics`` rejects
``radiation_scheme="grey"``, :ref:`v3-echam-radiation`) and is composed only
explicitly, as a ``GreyTwoStreamRadiation`` term.

"Release-validated" means a member of ``tools/release_validation/matrix.yaml``:
a full A100 year with 5-day means, scored by ``health.py`` against TOA net,
precipitation, cloud cover, near-surface temperature and AOD bands (plus the
JAM burden-drift and budget-residual gates). **All eight release-validated
members (``echam-jam-m7`` included) run on the Dinosaur backend.** "Benchmark-validated" means a
configuration-group preset exercised by ``tools/benchmark.py`` and long
campaign runs, but not scored by the release matrix.

Accepted limitations (proposed)
-------------------------------

Each item below is the shipped behaviour of v3.0, documented rather than
fixed. They are marked **documented limitation (proposed)** because the
decision to accept rather than fix each one is the maintainer's, recorded
against the release tracker (#831) — any of them can be flipped to a code fix
before the tag.

.. _v3-limitation-omega:

pySES publishes no ``omega``, so mid-level convection is off there
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

*Documented limitation (proposed) — #698.*

.. note::

   **Resolved after v3.0** (#1175): ``PysesCamSEDycore`` now has a
   ``compute_omega`` provider, which ``Model`` switches on automatically when
   the physics requires ``omega``, so ECHAM physics with ``cu_lmfmid`` on
   composes on pySES. The text below records the v3.0 behaviour.

pySES computes the vertical pressure velocity internally but does not publish
it, and ``PysesCamSEDycore`` has no ``compute_omega`` provider to switch on.
ECHAM's Tiedtke scheme declares ``omega`` whenever ``cu_lmfmid`` is true, which
is the reference default, so **model construction raises** — it does not warn
and does not silently substitute zero:

.. code-block:: text

   ValueError: The composed physics requires dycore-supplied fields ['omega'],
   but this backend provides none, and has no compute_<field> provider to
   switch on. ...

(As shipped, the ne30 configurations set ``compute_frontogenesis: false``, so
the message reads ``provides none``.) The escape hatch is ECHAM's own switch,
and **its spelling depends on the shape of the physics group**, because
``cu_lmfmid`` reaches the term by a different route in each:

.. code-block:: console

   # term-list groups (physics=echam, echam-rrtmgp-2m, ...)
   $ python -m jcm.main dycore=pyses_ne30l47 physics=echam-rrtmgp-2m run=pyses_year \
       physics.land_model=prescribed \
       +physics.terms.tiedtke_convection.params.cu_lmfmid=false

   # factory-built groups (physics=echam-jam*, i.e. builder: echam_physics)
   $ python -m jcm.main dycore=pyses_ne30l47 physics=echam-jam run=pyses_year \
       physics.land_model=prescribed \
       +physics.cu_lmfmid=false

The wrong spelling fails loudly rather than falling back to the default. The
packaged ``+configuration=ma-ne30-l{47,95}`` presets already set the right one.
From Python the door is ``ConvectionParameters.default(cu_lmfmid=False)``.

**The cost is physical, not procedural:** a run with the trigger off has no
elevated convection above a stable layer at all.

Only four PhysicsTerms are verified layout-agnostic
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

*Documented limitation (proposed) — #626.*

``ComposablePhysics`` is presented as host-agnostic — the same term running
unchanged on a whole ``(kx, ix, il)`` grid or a column-vectorized
``(kx, ncols)`` block. The dynamic audit (``jcm/physics/layout_audit_test.py``)
classifies all **62** shipped concrete terms, and behaviourally checks
grid-versus-column agreement for exactly **four**:

* ``AerocomDiagnostics``
* ``MoistAirColumnState``
* ``NudgingTerm``
* ``UpperSponge``

Eleven more are inert in the harness (they emit nothing on the audit's
environment, so a comparison would be vacuous) and the remaining 47 are not
audited. Two honest caveats: the audit **forces classification** but never
drives the 58 unchecked terms in both hosts, and the claim that column-only
terms "raise loudly on a 3-D state" is an assertion in a docstring, not
something the audit tests. The ``ClassVar``-declared-host proposal in #626 is
not implemented.

In practice: a non-lat/lon backend still needs the column-vectorized path, and
a term outside the list of four has not been shown to give the same answer in
both hosts.

The water positivity cap is a small artificial source
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

*Documented limitation (proposed) — #806.*

``verify_tendencies`` clamps a negative tendency at ``-max(q, 0)/dt`` for the
retained water fields, while TTE-TKE emits a conservative vertical
redistribution whose donor layer can be overdrawn by the summed operator-split
sinks. The donor is clamped, the receivers keep their gain, and column water
mass is created. The cap is kept because the moist physics downstream requires
``q >= 0``.

v3 makes it **measurable rather than invisible**, and nothing more: exact
stop-gradient ``applied - raw`` diagnostics per water field, their total, and —
for ECHAM-family physics, which publishes pressure thickness — a
pressure-weighted ``column_water_source`` in kg m⁻² s⁻¹. The documented
monitoring target is cumulative correction below **0.1% of cumulative
precipitation**; it is informational, not a runtime failure threshold.

Two gaps remain inside the instrumentation: ``verify_state``'s entry clip is
the same class of source and is **not** in the ledger, so the reported number
understates the total; and SPEEDY could publish ``column_water_source`` from
its own layer thicknesses but does not. Note also which tracers are in scope —
the cap covers ten names (the water fields plus ``qnc``/``qni`` and the three
VMRs) while the ledger covers only ``specific_humidity`` and
``qc``/``qi``/``qr``/``qs``. JAM aerosol and gas tracers are deliberately
**not** capped; their removal is bounded where it is produced.

.. _v3-limitation-prescribed-carry:

``PrescribedStateModel`` threads carried state sequentially (resolved)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

*Resolved — #623.*

At 3.0.0, ``PrescribedStateModel`` (``run.mode=prescribed``) evaluated every
state independently with a ``vmap``, passing no cross-step physics carry
(the limitation this page originally documented). A composition with
carry slots now threads them SEQUENTIALLY instead, with ``lax.scan``: each
state's physics genuinely sees the carry the physics produced diagnosing the
previous state, the way a live run does. What differs from a live run is
the seed — with no donor carry supplied
(``PrescribedStateModel.run(..., initial_physics_state=...)``), the carry
cold-starts at the FIRST state, so carry-dependent terms (TTE-TKE turbulence;
JAM's cloud-borne aerosol, whose only copy lives in the carry) are in a
spin-up for the first few times rather than inheriting a true prior state.
The two host-written step-lagged anchors (``_prev_step``,
``_post_physics_state``), whose consumers difference them against the next
state over one ``dt``, are threaded only between states exactly
``dt_seconds`` apart and reset to their cold template across any other gap,
so a daily-snapshot re-diagnosis reads "no known dynamics" in Tiedtke's
moisture-convergence gate and the cloud schemes' dynamics increment, as at
3.0.0, rather than a tendency inflated by ``gap / dt``.
A composition with no carry slots (Held-Suarez, SPEEDY) is unaffected: every
time was already independent of every other, so it keeps the ``vmap`` path.
See :doc:`running_at_scale` and the "Initial physics carry" section of
:doc:`design/operator_split_physics` for the current semantics.

No ne30 dust product; dust tuning is a T63 quantity
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

*Documented limitation (proposed) — the calibration half follows #808.*

The five HAMMOZ soil and source fields are published natively at T63, T127 and
T255 (the resolutions the ECHAM-HAMMOZ input pool ships), and T106 is
conservatively coarsened from the T255 files, so every Gaussian grid carries a
dust source at least as fine as its dynamics. The ``ndust = 3`` tuning
polynomial those maps feed is fitted only up to T63, and T127/T255 are
supported-but-untuned grids.

There is **no ne30 dust product at all**, so ``auto`` resolves to nothing on
the pySES backend: a shipped ``+configuration=ma-ne30-l{47,95}`` run has the
dust term composed but inert, leaving online Gong sea salt as its only aerosol
source. A file supplied by hand is sampled onto the physics columns —
continuous fields bilinearly, the categorical region mask nearest-neighbour.
See :doc:`science/boundary_conditions` and :doc:`science/aerosol`.

Validation gaps in the release matrix
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

*Documented limitation.*

The matrix runs every member on one A100, so the **T106 members' multi-GPU
mesh configurations have never been run for a full year**.

A ``FAIL`` from ``health.py`` is also a recorded verdict rather than
automatically a blocker: several members fail a gate by design until the
underlying calibration item is fixed, and the harness is designed to post the
table as-is.

Where to look next
------------------

* :doc:`release_notes` — the full v3.0.0 change list, including everything that
  is additive rather than breaking.
* :doc:`science/configurations` — the authoritative configuration roster and
  its tiers.
* :doc:`getting_started` and :doc:`running_at_scale` — the CLI, the config-group
  tree and the override semantics.
* :doc:`v1_to_v2` — if you are coming from v1.
