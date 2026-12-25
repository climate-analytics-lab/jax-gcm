Release Notes
=============

dev (unreleased)
----------------

New capabilities
^^^^^^^^^^^^^^^^

- **Other packages can supply the run loop for a particular machine.** A
  package that registers under the ``jcm.run_backends`` entry point is used
  automatically where it supports the model and the machine;
  ``run.backend=jax`` (``Model(run_backend="jax")``) keeps the built-in loop
  and ``run.backend=<name>`` requires that one. The output's provenance
  names the backend that ran. A run inside ``jax.grad`` or ``jax.jit`` uses
  the built-in loop, and raises if it requires another.
  The first is `jcm-metal
  <https://github.com/climate-analytics-lab/jcm-metal>`_, for Apple Silicon.
  See :doc:`design/run_backends`.
- **Multi-step derivatives have a supported API, and a run mode that checks
  them.** ``jcm.sensitivity.Rollout`` steps one compiled single-step program
  from Python, so a tangent or an adjoint over days costs one compile and
  bounded memory: ``.tangent`` carries a ``jax.jvp`` with a per-step record of
  the tangent's size and its first non-finite step, ``.adjoint`` reverses a
  stored trajectory one ``jax.vjp`` at a time. Physics parameters, forcing
  fields and the initial state are all traced arguments, so one program
  serves every control. ``ComposablePhysics(detach_terms=...)``
  (``physics.detach_terms``) removes whole terms from the derivative while
  their values are unchanged, and ``fixed_meteorology`` uses it to hold the
  meteorology fixed for a tracer-driven control. ``run=sensitivity
  sensitivity=<name>`` compares the tangent of area-mean objectives with the
  finite difference averaged over an initial-condition ensemble at each
  horizon and says whether it is informative, unresolved by the ensemble or
  non-finite; named controls cover an SST offset, a convection and a cloud
  parameter, and sea-salt and SO2 emission scales. See
  :doc:`design/multi_step_differentiation`.
- **RRTMGP fluxes can respond to cloud cover in a gradient.** The McICA cloud
  masks are constants to automatic differentiation, so the derivative of a
  flux with respect to cloud cover was the dilution of the in-cloud
  condensate alone, with the sign opposite to the model's response.
  ``RRTMGPRadiation(mcica_score_gradient=True)``
  (``physics.terms.rrtmgp_radiation.mcica_score_gradient=true`` on a
  term-list preset, ``physics.radiation_mcica_score_gradient=true`` on a
  factory preset) adds the likelihood-ratio term of the maximum-random
  sampling, per g-point with the clear-sky flux as baseline (``compute_cre``,
  the default; without it the term warns of a noisier estimate), so the gradient
  estimates the derivative of the flux expected over cloud draws. Forward
  values are unchanged and the option is off by default. On ``t63-echam-2m``
  the one-hour tangent of the global-mean TOA net shortwave and outgoing
  longwave to the Sundqvist critical humidity is 0.91 and 0.95 of the
  ensemble finite difference with it, and −0.60 and −0.41 without; after a
  day the shortwave ratio is 0.53, and beyond a day the estimator's sampling
  noise makes multi-day tangents worse, so it is a short-horizon tool.
  Construction raises for another overlap rule or a solve that is not
  column-minor. See :doc:`design/mcica_score_gradient`.
- **The sensitivity check can take its tangent on several ensemble members.**
  ``sensitivity.tangent.members=N`` runs a tangent from the initial state of
  each of the first N finite-difference members and reports the median, which a
  burst in one trajectory's tangent does not move. The dataset carries every
  member's tangent (``tangent_by_member``) and the number of members whose own
  tangent is informative (``single_informative``). Each extra member costs one
  more tangent rollout.
- **The sensitivity check can compare a fixed-meteorology tangent with a
  finite difference that pins the meteorology.**
  ``sensitivity.finite_difference.meteorology=fixed`` (with
  ``fixed_meteorology.keep_terms=all``, a non-empty ``keep_tracers`` and at
  least two members) overwrites every perturbed run's cut leaves with those of
  an unperturbed reference run after each step, which is the forward map whose
  derivative the fixed-meteorology tangent is (``jcm.sensitivity.pin_meteorology``,
  ``Rollout.primal_pinned``). Each tangent member is judged against its own
  member's pinned difference, and ``fd_nonlinearity`` reports the second
  difference over the first. The default ``free`` finite difference is
  unchanged. The dataset records the choice as ``fd_meteorology``.
- **The sea-salt sensitivity configuration runs sixteen free-running
  members.** ``sensitivity=seasalt-emission-scale`` needs them to resolve the
  cloud response of its stratocumulus box at days 3 and 5 (about 1.5 hours of
  A100 for the week-long check). It enforces the sea-salt burden and reports
  the three cloud objectives.
- **An objective of the sensitivity check can be reported but not enforced.**
  ``enforce: false`` with a ``known_gap`` naming the tracked reason keeps the
  objective in the table and the dataset but excludes it from
  ``acceptance.enforce``.
- **The sensitivity check reports tangent growth per state variable.** The
  state variables carry different units, so a single growth factor over the
  whole state is not meaningful. Each variable's tangent is measured against
  its own first horizon; the check reports the median over variables and names
  the fastest-growing one, and the dataset carries every variable's growth as
  ``tangent_growth_by_leaf``.
- **SPEEDY can run the SLIM land.** ``physics.land_model=slim`` on a SPEEDY
  preset (``speedy_physics(land_model="slim")``) replaces the slab land with
  SLIM's soil-water and snow buckets and ten-layer soil column, under
  SPEEDY's own surface exchange coefficients. The land evaporates from its
  buckets through SLIM's resistance form, takes SPEEDY's rain and snow
  (split by CLM5's temperature ramp, the conversion heat returned to the
  air) and closes its energy and water budgets to round-off.
  ``+physics.slim_land.albedo=speedy`` keeps SPEEDY's albedo form with the
  bucket's snow. The mirror now carries ``bundles/t31/slim.nc``, so
  ``forcing.slim_file=auto`` resolves on ``speedy-t31``. The slab stays the
  default.
- **``forcing=era5`` covers the AIMIP amip run, 1 October 1978 to
  31 December 2024.** The ``forcing_era5`` bundles now start in 1978 and
  end with a 2025 file holding only the 1 January record, so December 2024
  is interpolated towards January instead of held:
  ``forcing=era5 forcing.years=[1978,2024] run.start_time=1978-10-01``.
  Their SST and sea ice match the AIMIP Phase 1 forcing (Zenodo
  doi:10.5281/zenodo.17065758, version 2) to float precision at T63 and T106.
- **``forcing.land_climatology_file``** takes the land state (``stl``,
  ``soilw_am``, ``soilw_rel``, ``snowc``) from a 12-month climatology such as
  ``hf://bundles/t63/forcing_pd.nc`` and leaves SST and sea ice transient.
  A SPEEDY or ``land_model=prescribed`` run on ``forcing=era5`` reads the
  land state every step, so it needs this to be an AMIP experiment; the
  ECHAM presets' SLIM land does not. Also
  ``ForcingData.from_bundles(land_climatology_file=...)``.
- **A convection scheme from another package can replace Tiedtke-Nordeng.**
  ``echam_physics().replace("convection", OtherConvection())`` composes a
  term that publishes its own record under ``"convection"``. That record
  now has a written contract (design page *The convection record*,
  ``jcm.physics.convection.record``): the record is a dataclass pytree,
  ``precip_conv`` and ``precip_conv_snow`` are required, everything else is
  optional (a field set to ``None`` counts as absent), and level indices
  count from the model top. Consumers that previously assumed
  Tiedtke's ``ConvectionData`` now check for the fields they read. The
  Sundqvist stratocumulus guard, radiation's cloud-inhomogeneity choice and
  the 1M shallow re-typing read a record without ``ktype`` as
  non-convecting and log one warning. Lohmann 2M microphysics, JAM wet
  deposition, convective tracer transport and the CloudSat simulator raise
  a ``ValueError`` naming the missing fields, rather than an
  ``AttributeError`` or a silent no-convection reading. Nothing changes
  with ``TiedtkeConvection``, which publishes every field.
- **TTE-TKE publishes its boundary-layer level,**
  ``vertical_diffusion.pbl_level``: ECHAM's ``ihpbl`` as an int32 index
  counted from the model top, beside ``pbl_height``. Unlike the height it is
  not capped at 50000 m2 s-2 of geopotential, so a convection scheme that
  picks its source parcel from the boundary layer reads this rather than a
  level recovered from the height. It is a new carry field, so an older
  checkpoint resumes with the cold-start seed (the lowest level) until the
  first step. Integer level indices are left out of interval-mean output,
  as ``convection.cloud_base`` is.
- **Four new AeroCom diagnostic groups: ``aerosol_surface``, ``cloud_base``,
  ``aerosol_mmr`` and ``vertical_velocity``.** ``physics.aerocom_groups``
  accepts them; none is in a preset's list, and nothing is computed or
  published without them. All keys carry the ``aerocom_`` prefix.
  ``aerosol_surface`` (2-D) adds ``od550aer_fine`` (nucleation, Aitken and
  accumulation modes), ``ang440670aer``, ``ec355aer_<h>m`` (the 355 nm
  extinction coefficient at 20, 200, 500, 1000, 2000, 3500, 6000 and 10000 m
  above ground, linear in height, ready for ``run.snapshot_variables``),
  ``so4sf``, ``so4bl`` (1 km above ground), ``bcsf``, ``pm1sf``, ``pm2p5sf``,
  ``pm10sf`` (dry mass, aerodynamic cuts, the same treatment as the
  model-level ``aerocom_PM1``/``aerocom_PM10``), ``loadoa`` and
  ``loadaerh2o``. ``cloud_base`` (2-D) adds ``lts1000`` (theta(700 hPa) -
  theta(1000 hPa); ``aerocom_lts`` is unchanged), ``n_liq_layer`` and ``cbh``
  (liquid cloud layer count and base height above ground, on the cloud-top
  code's detection thresholds) and ``prc_rain``/``prc_snow`` (convective
  precipitation split by the convection scheme's own phase).
  ``aerosol_mmr`` (3-D) adds the model-level mass mixing ratios ``mmrso4``,
  ``mmrbc``, ``mmroa``, ``mmrdust``, ``mmrss`` and ``mmraerh2o`` (aerosol
  water, by the optics term's own growth-factor rule). ``vertical_velocity``
  (3-D) adds the upward air velocity ``wa`` and switches the dycore omega
  provider on. Two switches select further output, independent of the
  groups. ``physics.jam_split_deposition_fluxes=true`` (JAM only) publishes
  the settling flux ``sed_<species>`` and the surface-collection flux
  ``turb_dry_<species>`` separately for sulfate, black carbon, organics and
  sea salt; their sum is the existing ``dry_<species>``, which is unchanged
  (dust already had ``sed_du`` and ``turb_dry_du``).
  ``physics.cosp_modis_extra=true`` (with ``cosp_modis``) adds the MODIS total
  optical thickness ``tautmodis`` and the ice-topped CTP-tau histogram
  ``clmodisice``. The optics-derived aerosol fields need
  ``aerocom_optics=true`` and update at the radiation cadence. No existing
  output changes. jcm has no SO2 dry or wet deposition process, so ``dryso2``
  and ``wetso2`` are not produced, and the activation updraft at cloud base
  is not written because the M7 activation draws its updraft from a PDF and
  does not publish it.

- Added new hooks that downstream models had to patch ``jcm`` internals for
  (#1237); each is now a config key or a public argument, and every default
  leaves existing behaviour unchanged.

  - **A tracer can opt out of the semi-Lagrangian mass fixers.**
    ``TracerSpec(conserved=False)`` declares a tracer whose physics imposes a
    value (an age-of-air clock, a tracer relaxed to a profile). It is
    transported and limited like any other, but neither the local
    Bermejo-Conde fixer nor the global proportional one restores its
    pre-transport mass. Two terms declaring the same tracer must agree on the
    flag (:doc:`design/tracer_mass_conservation`).
  - **Choose which variables a run writes.** ``run.output_keep`` and
    ``run.output_drop`` (``output_keep=`` / ``output_drop=`` on ``Model.run``
    and ``Model.resume``) select the written variables. Unselected diagnostics
    and prognostics are pruned before the output accumulation, so they cost no
    device time or memory; the chunked health gate still computes the fields it
    reads. An unknown name raises before the integration starts. A selected run
    agrees with an unselected one to round-off, not bit for bit
    (:doc:`design/output_selection`).
  - **User-supplied hybrid level tables.** A hybrid grid can name its own
    half-level table with ``grid.level_table``: inline ``a``/``b`` coefficients
    or a netCDF file carrying ``vct_a``/``vct_b``. ECHAM's level-dependent
    hyperdiffusion orders are mapped onto it by reference pressure. A user
    table with 47 or 95 levels does not pull the built-in table's ozone or
    oxidant bundle: ``auto`` raises and says what to supply.
  - **A nudging top that follows latitude.** ``nudging.lat_top`` sets a
    tropical and a polar top pressure with a smooth blend between and a
    vertical taper, so one run can keep nudging the tropical upper troposphere
    while leaving the extratropical lowermost stratosphere free. ``null`` keeps
    the single ``min_pressure_hpa`` step (:doc:`design/era5_nudging`).
  - **Hines launch level as a pressure.** ``launch_pressure_hpa`` on
    ``HinesGwd`` (``hines_launch_pressure_hpa`` on ``echam_physics``) is
    resolved once to the nearest full level, for vertical tables where ECHAM's
    count of ten levels above the surface lands somewhere else. The count is
    now settable too (``launch_level``); the default is unchanged.
  - **Held-Suarez on the column-vectorized path.** ``HeldSuarez`` is
    broadcasting-native, so ``held_suarez_physics(vectorize_columns=True)``
    composes it with column-only terms. Whole-grid results are bit-identical.
  - **Small keys.** ``dycore.sl_departure_iterations`` sets the
    semi-Lagrangian departure-point iteration count (default 1), and
    ``run.health.max_q_gkg`` makes the health gate's humidity ceiling
    configurable (default 100 g/kg, ``null`` disables it).
  - **Drive JCM from a host process.** ``jcm.configurations.from_config``
    builds the model, forcing and ``run_kwargs`` from any composed config, a
    downstream overlay's included; ``load`` is now compose-then-``from_config``
    and takes an ``extra_config_dir``. ``jcm.nudging.window_forcing`` puts one
    segment's window of a host-resident nudging target on the device, the same
    call the chunked runner makes, so a caller alternating ``Model.run`` and
    ``Model.resume`` no longer carries the whole target there.
    ``runners.apply_log_level`` is public. A co-simulation host needs no
    ``runners._*`` call (:doc:`design/packaged_config_tree`).
  - **The ERA5 prefetch regrids in time chunks.** ``python -m jcm.data.era5``
    streams each chunk into the cache file, so its peak host memory follows the
    chunk (a 4 GiB working set by default, ``--time-chunk`` to change it) and
    not the window. Cache files and keys are unchanged.

- **ERA5 nudging targets after January 2023.** ``nudging=era5`` and
  ``init=era5`` read WeatherBench2, which stops on 10 January 2023. A run
  whose window ends later now takes the target from Google's public
  ARCO-ERA5 store (anonymous read) automatically, on the same 13 pressure
  levels and through the same regridding, so a date that both stores hold
  gives the same T63L47 target to interpolation rounding. Windows that end
  before that date still use WeatherBench2 and their cache files are
  unchanged. ``jcm.data.era5.dataset_on_model_grid`` and ``nudging_target``
  take ``source="auto"|"wb2"|"arco"``, and the prefetch command
  ``python -m jcm.data.era5`` takes ``--source``.

- **The COSP satellite diagnostics have gradients.** Every simulated cloud
  cover, histogram and occurrence frequency the COSP term publishes
  (``cltmodis``, ``clmodis``, ``cltisccp``, ``cltcalipso``, the CloudSat
  warm-rain frequencies, ...) is a count of subcolumns passing hard tests, so
  its derivative in the model state was exactly zero and a gradient-based
  calibration against a satellite cloud product had nothing to follow.
  ``jax-cosp`` now gives each of them the reference value with a surrogate
  derivative, including one in the model cloud fraction through the SCOPS
  subcolumn sampler, and the CALIPSO path of the term passes the sampler's
  weight on so the layered lidar covers and the scattering-ratio CFAD respond
  as the MODIS, ISCCP and radar diagnostics do. No output value changes. The
  gradient estimates the derivative of the expected diagnostic over SCOPS
  draws, so it differs from a finite difference of one run by design and
  carries sampling noise that averages down over gridpoints and time steps.
  Needs a ``jax-cosp`` with ``jcosp.surrogate``. See
  :doc:`design/surrogate_gradients`.

- **The AeroCom CMOR tool converts a whole run, and takes conventions from
  files.** ``tools/aerocom_cmor.py --run-prefix <run output prefix> --stream
  monthly|snapshots --year Y`` writes one compressed file per variable per
  year (time concatenated, ``time_bounds`` on the monthly stream), reading the
  3-hourly snapshot stream in memory-bounded passes; ``--every-hours N`` keeps
  the samples taken at hours divisible by N. ``--convention-file`` loads a
  YAML file (``load_convention``) that gives a protocol's file-name template
  (with ``--simulation`` and ``--member``), the names it uses for the default
  names, the quantities it forms from several model fields, the list of names
  it asks for (optionally restricting the output to them, and reporting the
  ones the stream does not provide), and notes for the report; the tool itself
  carries no protocol's tables. The snapshot files' underscored names
  (``radiation_toa_sw_up``) now convert, ``ang550865aer`` is mapped, 55 more
  model fields have default names (CCN, aerosol and cloud diagnostics, number
  mixing ratios, interface heights and pressures, per-species sedimentation),
  and every field of a stream is either converted or reported with a reason.
  ``albedo`` is no longer written under the default names: the model's field is
  zero at night, so its time mean is not an albedo (a convention can derive it
  from the mean fluxes).

- **Per-species emission scales and emitted sizes are settable from the command line.**
  Per-species scales for anthropogenic and biomass-burning SO2, BC and OC
  (``anthropogenic_{so2,bc,oc}_scale``, ``biomass_burning_{so2,bc,oc}_scale``),
  separate accumulation and coarse sea-salt scales (``accumulation_scale``,
  ``coarse_scale``, Long scheme), a linear dust flux scale (``flux_scale``) and
  the emitted BC/OC count median radius in nm for fossil and biomass burning
  (``fossil_fuel_cmr_nm``, ``biomass_burning_cmr_nm``, M7), set as
  ``++physics.anthropogenic_params.biomass_burning_oc_scale=2.0`` and so on. Each defaults to
  the current behaviour exactly: no output changes unless one is set. See
  :doc:`design/jam`.

- **Daily biomass-burning emissions beside monthly anthropogenic ones.** A
  second ``forcing.emissions_file`` product carrying
  ``emis_biomass_burning_{so2,bc,oc}`` on a daily time axis, read ``by_date``,
  is held per day while the anthropogenic product stays monthly. A chunked run
  now hands each chunk only the samples that bracket it for any emission stream
  sampled more often than weekly, through the same ``jcm.nudging.window_forcing``
  call as the nudging target, so a host stepping ``Model.run``/``Model.resume``
  gets both windowed by one call; monthly streams are unchanged. See :doc:`design/jam`.

- **A new AeroCom field for the activation updraft.** The ``nearsurface``
  group now also writes ``aerocom_wb_activ`` [m/s], the protocol's ``wb``: the
  PDF-weighted mean updraft over the positive bins the droplet activation
  integrates (its own weights, ``w_scale`` included, normalised by their sum),
  or the single characteristic updraft where the activation uses one, taken
  from the activation's own call of the step (the TKE it used, not the one
  the vertical diffusion has updated since), at the
  lowest cloudy level (zero without cloud), sampled like ``aerocom_wbase``.
  It is not ``aerocom_wbase`` (``0.7 sqrt(2 TKE)``, unchanged), and with HAM's
  updraft PDF (the ``echam-jam-m7`` preset) it is not the PDF centre
  ``-omega/(g rho) * w_scale`` either, which is signed. It is zero when no JAM
  activation term is composed and adds nothing when the AeroCom diagnostics
  are off. It can be listed in ``run.snapshot_variables`` like the other 2-D
  AeroCom fields.
  
- **AeroCom CCN and size-binned aerosol number diagnostics.** Two new
  ``physics.aerocom_groups`` entries, both off unless listed and computing
  nothing when absent. ``ccn3d`` gives the 3-D CCN number at supersaturation
  0.1, 0.3 and 0.5 % (``aerocom_ccn01``, ``aerocom_ccn03``, ``aerocom_ccn05``,
  m-3). ``ccn`` gives the same at the lowest level (``ccn01sf``,
  ``ccn03sf``, ``ccn05sf``), 1 km above the surface (``ccn01bl``,
  ``ccn03bl``), column-integrated (``ccn01vi``, ``ccn03vi``, m-2), and the
  dry-diameter-binned
  number at the lowest level (``conccn30_50sf``, ``conccn50_100sf``,
  ``conccn100_500sf``, ``conccn250_500sf``, ``conccn500_800sf``) and
  ``conccn150vi`` (D > 150 nm). CCN counts the interstitial particles of the
  activating modes above the Kohler critical dry size, using the HAM
  activation's own Kelvin and hygroscopicity coefficients at the local
  temperature. All keys carry the ``aerocom_`` prefix, work in monthly means
  and ``run.snapshot_variables`` (2-D ones), and are mapped by
  ``tools/aerocom_cmor.py``. Written for the M7 population; the MAM4 species
  have no HAM electrolyte entry beyond sulfate and sea salt.

- **``run.checkpoint_every``: checkpoint a chunked run less often than every
  chunk.** A number of sim-days; 0, the default, keeps a checkpoint after
  every healthy chunk. With a larger value the checkpoint and the pending
  month's state are written after a fresh start's first healthy chunk, at
  the first healthy chunk boundary past each multiple of it on the model
  clock, and always after the run's last chunk.
  Short chunks bound device memory, but with many output variables the
  restart state is the largest write of each chunk (20–25 s of the 32–36 s of
  host work per 1-day chunk in the T63L47 JAM-M7 AeroCom configuration), and
  on a busy host it alone can exceed the chunk's integration. A resume
  re-integrates from the last checkpoint, up to ``run.checkpoint_every``
  sim-days back, and (with the same configuration) writes the chunk,
  snapshot and monthly files of those days again with the same fields; a run
  that stops on an unhealthy chunk restarts from the last checkpoint, not
  the last healthy chunk. ``run.archive_ckpt_every`` copies are made
  at the first checkpoint past each multiple, so they follow the cadence.
  One difference without the option: an archive multiple crossed by an
  unhealthy chunk (``run.bail_on_unhealthy=false``) is now archived at the
  next checkpoint, where it used to be skipped. See
  :doc:`running_at_scale` and :doc:`design/checkpoint_compatibility`.

- **More JAM aerosol and warm-rain parameters are settable.** The imaginary
  refractive index of an aerosol species at 550 nm
  (``physics.jam_optics_ni_550.<species>``, both optics backends; the
  species' shortwave spectrum is scaled as a whole), a scale on the activated
  droplet number (``activation.aero_scale``) and on the activation vertical
  velocity (``activation.w_scale``, ARG and HAM's updraft PDF), the two
  exponents of the Khairoutdinov-Kogan autoconversion rate
  (``microphysics_2m.ccraut_cdnc_expo``, and ``ccraut_lwp_expo``, which sets
  ``exm1_1`` and ``exp_1`` together), a scale on accumulation-mode dry
  deposition (``drydep.acc_scale``) and one on the gas-phase SO2 + OH rate
  (``sulfur_gas.so2_oh_scale``). Every default leaves the model unchanged.

- **The M7 core's sulfate hygroscopicity and ageing coating are options.**
  ``jam_microphysics_options.kappa_so4`` sets the sulfate kappa of the core's
  water uptake (and of sulfate in the aerosol state a kappa-Koehler activation
  reads) and ``n_so4_monolayers`` the number of sulfate layers an insoluble
  particle needs to age into the soluble mode; for example
  ``++physics.jam_microphysics_options.kappa_so4=0.45`` and
  ``++physics.jam_microphysics_options.n_so4_monolayers=2.5`` on
  ``echam-jam-m7``. Unset they are M7's own 0.6 and 1.0 and nothing changes,
  bit for bit. The default ``ham_arg`` activation computes Koehler B from the
  electrolyte parameters, not kappa, so it does not respond to ``kappa_so4``.
  Needs an ``m7-jax`` whose ``step_all_soa`` takes ``sulfate_kappa`` and
  ``so4_coating_threshold`` (construction says so when it does not).

- **A CMOR writer, and one source table for both CMOR tools.**
  ``tools/cmor_writer.py`` converts JCM output files or a run directory into
  one CMOR variable per file (the ``Amon`` and ``day`` tables and the ``fx``
  fields ``sftlf`` and ``areacella``), named
  ``<var>_<table>_<model>_<experiment>_<member>_<grid>_<dates>.nc``. It knows
  no experiment: the variables, the pressure levels and the output directory
  are options. 3-D fields are interpolated to pressure levels (by default
  ``plev19`` monthly and ``plev8`` daily) with
  ``jcm.analysis.to_pressure_levels``; an input whose
  cadence does not fit the table is refused. Daily input that is not already
  calendar-day means (sub-daily, or day-long intervals that do not run from
  midnight to midnight) is aggregated to calendar days: with averaged input (``cell_methods: time: mean``) each
  interval is weighted by the time it spends in the day (so unequal intervals
  and intervals that cross midnight are apportioned correctly), with
  instantaneous input each sample counts in the day of its time stamp, days
  the input does not cover completely are left out, and ``tasmax``/``tasmin``
  are the extremes of the intervals or samples that touch the day. The
  column water vapour formed from the humidity profile is integrated at the
  input cadence and then averaged, and ``--start-year``/``--end-year`` select
  the days written, so a mean that crosses New Year still completes the days
  on either side of it.
  Instantaneous input already at the table's cadence is written with a
  warning, one sample per period not being its mean, and so are means for
  ``Amon`` whose intervals are not calendar months. ``tas``, ``uas``, ``vas`` and ``clt`` are the surface,
  vertical-diffusion and cloud schemes' own fields whether or not the AeroCom
  diagnostics term ran, and a run that carried the MODIS simulator also gets
  ``cltmodis``, its time mean corrected for night with ``cosp_sunlit``. The
  JCM-to-CMOR
  source table, CF standard names, file-name token check and the atomic
  NetCDF writer are in ``jcm/cmor_converter.py``, and ``tools/aerocom_cmor.py``
  takes them from there: the two tools resolve the 25 names they share from
  the same sources in the same order (the AeroCom converter alone puts the
  AeroCom diagnostics term's own 2 m temperature, 10 m wind and thresholded
  cloud cover ahead of them for its ``tas``, ``uas``, ``vas`` and ``clt``),
  the AeroCom converter can now also fill
  those names from the fallback fields a run without the usual ones carries,
  it converts ``geopotential`` to ``zg`` with the model's own ``c.grav``, and
  it no longer leaves a partly written file behind.

- **Multi-step derivatives of the ECHAM column physics stay bounded.** The
  closures and decisions whose linearisation amplifies a perturbation,
  although the forward model is stable, are differentiated differently by
  default: the TTE-TKE closure at the frozen trajectory state
  (``VDiffParameters.closure_state_derivative_scale``, default 0); the
  Sundqvist cover with its humidity and pressure dependence at half weight
  and its temperature dependence exact
  (``CloudParameters.state_derivative_scale``, default 0.5); and the five
  Tiedtke decisions that switch a whole plume on or off, and the cloud base,
  at their reference derivative (``sub_cloud_supply_width``,
  ``cloud_base_excess_width``, ``deep_convergence_width``,
  ``ascent_condensate_width`` and ``ascent_buoyancy_width`` 0,
  ``cloud_base_interpolation`` off). Forward values are bitwise unchanged and
  the two scales have a setting for the exact derivative. On ``t63-echam-2m``
  the sensitivity check finds every resolved response of global-mean cloud
  cover, water paths, column water vapour, outgoing longwave and
  precipitation to a cloud parameter, an SST offset and a convection
  parameter informative (right sign, within a factor of two of the ensemble
  finite difference) at 12, 24 and 36 h, and all but two at 48 h; on
  ``t63-echam-jam`` the cloud cover and liquid water path responses to the
  cloud parameter are informative through 24 h. With the exact derivatives
  and the plume surrogates the tangent of the liquid water path with respect
  to the cloud parameter exceeds the finite-difference response a hundredfold
  after 2 h. Beyond two days the derivative is limited by the two-moment
  microphysics. The shortwave response to cloud cover is not covered: the
  McICA sampling of cloud occurrence has no pathwise derivative.
  ``jcm.guarded_math.scale_derivative`` is the helper. See
  :doc:`design/bounded_multi_step_derivatives`.
- **Three more derivatives hold a factor that no step resolves.** The value is
  ECHAM's in each, and the held factor is cut from the derivative only where it
  is unresolved: the moist-static-energy ratio of the Tiedtke organized-detrainment
  cap ``zodmax`` where its numerator is under
  ``organized_detrainment_hold_gap`` (1e-5) of the cloud-base energy
  (``ConvectionParameters.organized_detrainment_cap_derivative``, default
  true); the fall speed applied to the ice entering a layer in two-moment
  sedimentation where the layer's own ice is under 1 % of resident plus
  incoming ice (``CloudParams2M.sediment_inflow_speed_held`` and
  ``sediment_inflow_hold_share``); and the snow mixing ratio in the riming and
  accretion rates below ``CloudParams2M.snow_collection_trace_hold`` (1e-8
  kg/kg). One-step column gains of 35 to 517 at the events that set them fall
  to 0.8-1.2. ``organized_detrainment_cap_derivative=false``,
  ``sediment_inflow_speed_held=false`` and ``snow_collection_trace_hold=0``
  give the exact derivatives. See :doc:`design/surrogate_gradients` and
  :doc:`design/bounded_multi_step_derivatives`.
- **Fixed meteorology keeps coupled tracers together, can keep every term,
  and is cut between steps.** A term declares the tracers it updates jointly
  (``PhysicsTerm.coupled_tracers()``; the modal aerosol microphysics declares
  its whole population), and ``fixed_meteorology`` keeps such a group whole
  once one member is kept (``close_coupled_tracers``, default true; the run
  log names the tracers added). Keeping part of an M7 mode is not the
  derivative of any forward model: with only the sulfur tracers kept, the
  sulfate response to an SO2 source left the finite difference after a day.
  ``keep_terms: all`` keeps every term, so only the cut between steps fixes
  the meteorology and the diagnostics of a step respond to that step's
  aerosol. ``Rollout`` now applies ``detach_state`` and ``detach_carry`` to
  the tangent (cotangent) in a program of their own between steps; the
  derivative is the same, and the differentiated step is the same compiled
  program with and without a cut, which removes a 250 s per step GPU slow
  path. See :doc:`design/multi_step_differentiation`.
- **Derivatives of the modal aerosol that follow finite changes.** Values are
  unchanged. HAM's Mie lookup and M7's kappa growth-factor lookup read the
  nearest table node, so their exact derivative with respect to particle size,
  composition and humidity is zero; they are now differentiated through the
  table's slope at the node read (``physics.jam_optics_interpolated_derivative``
  and the M7 option ``interpolated_growth_derivative``, both default true).
  The M7 adapter also holds, in the derivative only, the radius of the
  nucleation mode's residents where they are a trace beside the step's new
  particles (``resident_hold_share``, 0.1) and the radius of an insoluble
  mode emptied of its mass (``insoluble_residue_hold``, 0.1). Over a week at
  fixed meteorology the optical-depth tangent to an SO2 emission scale goes
  from 0.4 to 0.89-1.29 of the ensemble finite difference, and the growth of
  the state tangent from 8600 to 1.6. The M7 settings need an ``m7-jax``
  later than 0.2.0; with that release the adapter warns and uses the exact
  derivative for them, and the Mie derivative and the fixed-meteorology
  changes still apply. See :doc:`design/surrogate_gradients`.
- **The named sensitivity configurations state what they enforce.** The three
  two-moment configurations take the median over six tangent trajectories and
  the two aerosol ones run at fixed meteorology with every term kept, a
  finite-difference step of 0.5 and the median over three. Objectives whose
  tangent is not yet informative carry ``enforce: false`` with the reason.
  :doc:`design/bounded_multi_step_derivatives` has the week-long scores.
- **Two opt-in switches for two-moment ice sedimentation.**
  ``CloudParams2M.sediment_inflow_at_own_speed`` relaxes the ice falling into a
  layer at the fall speed of its own mean crystal mass, and
  ``sediment_mean_mass_cover_floor`` takes the cover in the layer's mean
  crystal mass no smaller than ``clc_min``. Both default to false, ECHAM's
  single speed per layer, so values are unchanged. With both on, the largest
  one-step spectral radius of the microphysics is about 8 instead of
  252-1755; a 30-day January A/B moves the days 5-10 liquid water path by
  +0.57 % and the top-of-atmosphere shortwave by +0.32 W m⁻², below the
  threshold for changing the default. See :doc:`science/clouds_microphysics`.
- **The cirrus homogeneous-freezing coefficient keeps float32 headroom in
  its derivative.** ``XFRZHOM``'s ``A3`` is one double-precision coefficient
  over ``p·T`` (``jcm/physics/clouds/lohmann_2m/cirrus.py``). Evaluated term
  by term its cgs denominator reaches 4e37, and the tangent of a partial
  product left the float32 range once a state tangent exceeded about a
  hundred times the state: a multi-step derivative on ``t63-echam-jam`` with
  the aerosol sinks detached turned non-finite after 15 h. The value agrees
  with the term-by-term one to 3e-7 relative. See
  :doc:`design/finite_derivatives`.
- **Gradients through the column physics stay finite at empty reservoirs.** A
  gradient through ECHAM-2M, JAM, RRTMGP-driven or COSP-diagnosed physics no
  longer contains an ``inf`` or ``nan`` local derivative at a state with an
  empty reservoir (an aerosol mode nothing has been emitted into, a clear cell,
  a laminar layer, a calm column). The two terms not yet covered are the
  external microphysics cores: the M7 core of ``t63-echam-jam``, whose
  derivatives are held inside the ``m7-jax`` package from the release after the
  pinned 0.2.0 (#1278), and the MAM4 core of ``t63-echam-jam-mam4``. Its
  adapter now holds empty-mode inputs in the derivative and keeps the two
  condensing gases with the aerosol modes under fixed meteorology. Dilute
  populated modes remain under investigation (#1279). Every other term of
  both hosts is covered. An intensive property of a reservoir
  below a named, physically motivated threshold (its single-scattering albedo,
  its effective radius, its activated fraction, a plume's static energy) is a
  constant in the derivative; the model's values are unchanged except where the
  previous float32 value was itself wrong (HAM's rational ``erf⁻¹`` near zero,
  the Hines ``q -> 0`` limit lane in float32, and a NaN turbulent kinetic
  energy, which now propagates instead of being read as zero), and each
  threshold is listed in the model description and in
  ``docs/source/design/finite_derivatives.md``. ``import jcm`` also gives
  ``x / y`` the derivative rule of jax 0.12.1 on every supported jax, which
  removes the float32 overflow of the older rule below ``|y| = 1e-19``.
  Scheme authors get the same guards as ``jcm.guarded_math``
  (``clamped_divide``, ``masked_divide``, ``guarded_sqrt``, ``guarded_hypot``,
  ``guarded_power``, ``guarded_log``), each returning the plain floored or
  masked expression with a derivative that is the true one above its ``hold``
  and zero at and below it.

Bug fixes
^^^^^^^^^

- **dinosaur's float32 GPU matmuls stay at ``Precision.HIGHEST`` on every
  jaxlib.** ``jcm.dycore.dinosaur.dot_precision`` applied that override only
  below jaxlib 0.11.2, which fixed the A100 defect it was written for
  (neuralgcm/dinosaur#147). On Hopper and newer GPUs (H100, Blackwell) a second
  XLA defect, present in every jaxlib tested from 0.10.2 to 0.12.1, makes
  dinosaur's ``BF16_BF16_F32_X6`` default wrong for single-level fields: XLA
  rounds the partial products to bf16 (openxla/xla#52822), leaving ~2e-3
  relative error in the inverse transform of log surface pressure. With the
  override lifted, a ``t63-echam-1m`` warm start on an RTX PRO 6000 Blackwell
  fell below 100 K with winds over 400 m/s within a simulated day, and was NaN
  by the second. Whether X6 is correct depends on the GPU as well as on the XLA
  release, and jcm cannot inspect the GPU at import (#859), so the override no
  longer depends on the jaxlib version. **Runs made on an H100 or newer GPU
  with jaxlib 0.11.2 or later should be repeated.** Runs on jaxlib 0.10.2 to
  0.11.1, which includes CI and every Python 3.11 install, are unchanged, and
  the A100 is not affected by the second defect.
  ``single_level_transform_error`` in ``dot_precision_test.py`` measures X6 on
  a given GPU.
- **Yearly forcing files built apart join without NaN padding.** Files of
  one product whose grid coordinates differ in the last bit (a newer
  library's Gaussian latitudes) were outer-joined by
  ``open_mfdataset(combine="by_coords")``, NaN-padding every field. Every
  yearly multi-file read (surface, emissions, oxidants and ozone) now puts
  each file on the first file's grid (``jcm.forcing.snap_to_grid``) when the
  coordinates agree to 1e-9; a different grid still raises.
- **Tiedtke column transitions use complete plume calculations** (#665, #1223).
  The static option ``cloud_base_interpolation=True`` makes cloud-base
  derivatives interpolate neighboring plume outputs at the dry parcel's
  saturation crossing, including each candidate's moisture budget, closure
  and heat/water ledger; it is off by default, which holds the base index
  fixed in the derivative.
  Downdraft-start interpolation likewise carries both candidate descents
  through their closures and final ledgers; ``lfs_interpolation=False``
  restores the fixed-start derivative. The separate CAPE/CIN diagnostic
  interpolates neighboring lifts and uses a smooth first-buoyant-layer
  LFC/EL window (``cape_buoyancy_width=0.01`` m/s², zero for the exact window).
  ``deep_convergence_width`` now defaults to zero, selecting the reference
  derivative of the type decision. The previous ``2e-7`` kg/m²/s logistic
  amplified the lagged humidity difference into large artificial gradients.
  A synthetic-column regression checks forward and reverse derivatives
  against finite differences while staying inside one regime. Forward
  physics values are unchanged. Explicit positive widths now blend complete
  shallow and deep column outputs, including their different closures;
  narrow widths can still amplify sensitivities. The other surrogate widths
  keep their defaults. The interpolants supply the derivatives of the
  extensive ledgers, and the division by the layer air mass is
  differentiated exactly, so the tangent water budget also closes under a
  surface-pressure perturbation. Cloud-base and type-interpolation tests
  check state and parameter derivatives and the water ledger without
  external data.
- **JAM wet deposition ignores rounding remainders** (#1221). An emptied
  in-cloud pool whose formation ledger was a rounding remainder
  (3e-26 kg/kg) got a scavenged fraction of 1, and a crystal-number
  remainder (1e-11 per kg) where the two-moment scheme removed all the ice
  gave modes an in-ice share, so whether a cell's whole cloud-borne store
  rained out or was released turned on whether a remainder was exactly
  zero. The fractions now divide by the pool floored at ``zmin = 1e-10``,
  so in an emptied pool a formation of at least ``zmin`` still removes
  everything and a remainder removes nothing. The crystal number has 1e-3
  per kg subtracted. Both are continuous. In a float64 T63L47 run from a January
  state, the 1-hour change in global sulfate burden from a 1e-12 start
  perturbation falls from 7.6e-11 to 5e-15 kg m⁻². The forward changes
  slightly: global sulfate +2e-4 and AOD +4e-4 relative after one hour,
  +7e-4 and +1.6e-3 after six.
- **Saved omega belongs to the saved state** (#1237). ``omega`` in the output
  was diagnosed from the state the last step started from, one time step
  behind the ``u``, ``v`` and ``T`` saved beside it. Snapshot frames are now
  re-diagnosed on the saved state and interval means are aligned to the same
  post-step states as the dynamics fields. The omega the physics reads is
  unchanged.
- **Tracer tendencies accumulate on the whole-grid physics path** (#1237).
  With ``vectorize_columns=False``, a term returning a tracer tendency raised
  a tree-structure error. ``PhysicsTendency`` now adds as a union over tracer
  keys, as the column-vectorized path already did.
- **Run provenance cannot stop a run** (#1237). A modified tracked binary or
  non-UTF-8 file crashed the git probe with ``UnicodeDecodeError``. The
  dirty-tree fingerprint is now hashed over git's raw bytes, and every probe
  that cannot produce its value records a ``<probe failed: ...>`` marker
  instead of raising. The fingerprint of a dirty tree, and so its
  ``run_hash``, differs from the one earlier versions recorded for the same
  tree (:doc:`design/run_provenance`).
- **Provenance keeps what a Python-built model recorded** (#1236). In a
  process that never called ``start_run()``, the first ``collect()`` emptied
  the input and fact registries, so they were missing from the output
  attributes, the sidecar and ``run_hash``. ``start_run()`` is now the only
  call that clears them.
- **Terrain SSO statistics on another grid are ignored, not loaded raw**
  (#1237). ``terrain.kind=from_file`` with a file coarser than the model grid
  interpolated the orography but kept the file's subgrid-orography fields at
  their own shape, which crashed Lott-Miller at the first step and was
  silently zeroed by the dust scheme. They are now dropped with a warning
  and derived from the interpolated orography, as ``TerrainData.from_file``
  does. A run with Lott-Miller drag still needs a terrain file built for its
  grid.
- **Hines warns where its default launch level does not exist** (#1237). On
  a grid with ten levels or fewer the default launch level falls off the top
  of the column and the scheme applies no drag. It now says so; results are
  unchanged.
- **McICA sub-columns are the same with ``jax_enable_x64`` on or off.** The
  rank draws are float32 in every precision mode. They were the session's
  default float, so a run with x64 enabled (importing ``mam4_jax`` enables it)
  sampled a different cloud stream from the same run without.
- **The global mean reduces only the horizontal axes** (#1233).
  ``jcm.analysis.global_mean`` used to reduce every dimension not on a list
  of known non-horizontal ones. That list missed the SLIM ``soil_layer`` and
  the per-band optics' ``sw_band``/``lw_band``, so a global mean of
  ``slim_land.soil_temperature`` averaged the ten soil layers into one
  number, and a ``*_sw_per_band`` field lost its spectrum. It now reduces by
  whitelist: a dimension whose coordinate carries CF ``axis`` ``X`` or ``Y``,
  which every backend's output has on ``lon`` and ``lat``, or, with no
  ``axis`` attribute, one named ``lon`` or ``lat``. Every other dimension is
  kept. A field on another horizontal layout names its dimensions with the
  new ``dims=`` argument (``global_mean(da, dims=("x", "y"))``), and a field
  with no horizontal dimension raises instead of being averaged over
  whatever it has. The release gates and regression bands average only
  ``lat``/``lon`` fields and are unchanged.

Performance
^^^^^^^^^^^

- **The JAM microphysics cores share one execution layer, with optional cell
  chunking.** ``M7JaxMicrophysics`` and ``Mam4JaxMicrophysics`` now run
  through ``ModalMicrophysicsTerm``'s shared precision scope, tracer fetch
  and ``_jam_state`` assembly. A new ``chunk_size`` option
  (``physics.jam_microphysics_options.chunk_size``, or the
  ``M7_JAX_CHUNK_SIZE``/``MAM4_JAX_CHUNK_SIZE``/``JAM_MICROPHYSICS_CHUNK_SIZE``
  environment variable) integrates the cells in fixed blocks under
  ``jax.lax.scan`` with ``jax.checkpoint``. That cuts a gradient's temporary
  device memory by roughly an order of magnitude, for a slower forward step,
  so it is off by default. The M7 core calls m7-jax's structure-of-arrays
  ``step_all_soa`` on separate per-component fields, and the MAM4 core builds
  its state in one stack instead of 45 full-grid scatters. Results change only
  by floating-point reassociation (:doc:`design/jam`, "Core execution").
  
- **The RRTMGP term solves all columns at once, column-minor.** With the
  default placement it hands jax-rrtmgp every column in the model's own
  ``(nlev, ncols)`` layout through ``RRTMGP.compute_heating_rate_zc``, with
  the McICA masks of every column drawn in one vertical scan
  (:func:`jcm.physics.radiation.mcica.generate_subcolumns_batch`) and passed
  as 1-byte booleans. The per-column scheme remains the solver for any other
  placement and for a column axis sharded over several CPU devices. Fluxes
  and heating rates agree with it to float32 rounding, gradients to what
  float32 resolves through their cancellations, and the sampled cloud covers
  bit for bit. On an A100 the T63L47 radiation call
  is about 10 % faster (98 to 89 ms) and compiles a quarter faster; the
  model day is unchanged within run-to-run noise, since radiation runs every
  two hours. On one many-core CPU device the call is 5x faster than the
  per-column solver's default blocks (2048 columns: 12.3 to 2.3 s). On TPU, ``column_block="auto"`` cuts the solve
  into 128-aligned blocks and the lowered program has no gathers or scatters.
  A column axis sharded over several GPUs or TPU chips is solved per device,
  with no collectives. See :doc:`design/rrtmgp_gpu_performance`.

- **A chunked run with many output variables is no longer host-bound.**
  The chunk loop fetches each chunk from the device once, as a whole
  (the new ``ModelPredictions.on_host``), before converting it; it used to
  convert device arrays, at one device operation per variable and one
  device-to-host transfer per later read, each queued behind the next
  chunk's integration. The monthly-mean stream's input conversion no longer
  rebuilds the Dataset once per variable, which was quadratic in the variable
  count. With the 1,472 variables of a T63L47 JAM-M7 run with the AeroCom
  diagnostics and COSP in 1-day chunks, a chunk's host work falls from
  91–99 s to 32–36 s on one A100, below the 45 s the chunk takes to
  integrate, so the run goes from 38 to 78 simulated days per hour. Output
  and restart files are unchanged, and so is ``to_xarray``. See
  :doc:`design/chunked_run_io_overlap`.

Dependencies
^^^^^^^^^^^^

- **The m7 extra installs from PyPI.** ``jcm[m7]`` pins ``m7-jax==0.2.0``, so
  ``pip install jcm[m7]`` is the whole install for the default JAM
  configuration (``t63-echam-jam``), and ``tools/ci/extras_preinstall.txt``
  no longer carries a GitHub commit for it.
  
- **The radiation term calls jax-rrtmgp's column-minor entry point,**
  ``RRTMGP.compute_heating_rate_zc`` (in the library since 0.8.0), and refuses
  to start on an older checkout with a message that names the release to
  install.

- **jax-rrtmgp 0.9.0 is the floor** (0.8.0 before). It gives
  ``compute_heating_rate_zc`` the cloud-pattern log-probability arguments
  that ``mcica_score_gradient`` passes, and makes the library's lookup-table
  cache safe for processes that start together. A call without those
  arguments returns 0.8.0's fluxes bit for bit, so the release-matrix bands
  drawn on 0.8.0 stand.

- **jax 0.12.1 is allowed again** (``jax>=0.10``, #1226). The nine fast
  tests it failed were fragile tests, not model changes. Five controls relied
  on division's reverse pass overflowing in float32, which 0.12.1 made
  overflow-safe; they now build that overflow explicitly
  (``jcm.testing.inverse_square_quotient``), and the guards they check are
  unchanged. The other four turned on float32 rounding: one ulp of 0.12.1's
  vectorized CPU ``log`` flipped the sign of a round-off remainder an
  ``echam_1m`` test column was tuned to land on, the column and block layouts
  differ by a ~1e-23 residue in ``zdxlcor``, and two finite-difference
  secants in the ``check_gradients`` self-test coincided (the checker rule
  behind that is #1264). From the same initial state, SPEEDY T31 runs and
  gradients on 0.12.1 match 0.12.0.1 to the level of a noise twin. 0.10.2
  remains the validated line.

- **On jaxlib 0.10 to 0.12.0.x, importing jcm turns off XLA:CPU's YNNPACK
  fusion.** On those releases a jitted ``dot`` against a broadcast operand,
  followed by a reduction, returns wrong values without an error once the
  output has 4096 elements (jax-ml/jax#41414, fixed in jaxlib 0.12.1): the
  upstream reproducer gives 4096 for 32768 on 0.10.2, 0.11.1 and 0.12.0.1.
  ``import jcm`` appends ``--xla_cpu_experimental_ynn_fusion_type=`` to
  ``XLA_FLAGS`` before any backend exists, so every ``dot`` takes XLA's
  ordinary CPU path. A value the caller already set is left alone, which is
  also the way to opt out, and a warning says when a backend existed first
  and the flag came too late. GPU programs never take this path. Python 3.11
  installs, CI among them, resolve jaxlib 0.10.2, so they now run CPU code
  with the fusion off (``jcm/_xla_cpu_ynn.py``).


Changed behaviour
^^^^^^^^^^^^^^^^^

- **JAM-M7 production runs are float32.** The release launcher, the Derecho
  and Kubernetes run skills and ``tools/benchmark.py --f32`` now set
  ``M7_JAX_ENABLE_X64=0`` beside ``MAM4_JAX_ENABLE_X64=0``. The M7 core reads
  only its own variable, so until now they ran M7 in float64, its default,
  and so did the 3.1 calibration and release year of
  ``echam-jam-m7-t63-l47``. A
  30-day ensemble A/B puts float32 within weather noise of float64 in every
  global-mean burden, AOD, water path, precipitation and TOA flux, and it
  stays inside the member's 3.1 release bands. It runs 2-5x faster. The core's
  own default stays float64. The hosted M7 warm state is float64, which a
  float32 run cannot load, so the data mirror adds
  ``echam-jam-m7-t63-l47_v31_warm_f32.msgpack``, the same state cast to
  float32, as the float32 warm start; the pin moves to the commit that adds
  it, which changes no other file. The M7 regression fixture stays float64,
  so the release regression runs with ``M7_JAX_ENABLE_X64=1``. A run's
  provenance now
  records ``M7_JAX_ENABLE_X64`` and ``M7_JAX_CORE_DTYPE``
  (:doc:`design/jam_m7_configuration`, "Precision").

- **The MACv2-SP total-column AOD output includes the natural background.**
  Where the MACv2 natural aerosol background is composed with the MACv2-SP
  plumes (by default in the ``echam`` 1M, ``echam-rrtmgp-2m`` and
  ``echam-rrtmgp-2m-cosp`` packages, and in ``echam_physics()`` with the
  simple plumes on RRTMGP), ``macsp.od550aer`` is the 550 nm optical depth
  of the column the radiation sees, plumes plus background: 0.128 in the
  global annual mean, where it was the plumes' 0.038 alone in 3.1. The
  plumes' own column stays available as ``macsp.aod_anthropogenic``, and the
  background's two modes as ``natural_od550_coarse`` and
  ``natural_od550_fine``. The release health gate reads ``macsp.od550aer``,
  so it now gates the total. No radiative flux changes: the field is
  diagnostic. The four non-JAM ECHAM release-matrix bands are redrawn for
  it. See the aerosol section of the model description.

v3.1.0 (2026-11-24)
-------------------

v3.1 makes the ECHAM-HAM M7 aerosol the default JAM configuration. It
recalibrates the T63 ECHAM hosts (#1164), makes SLIM the land of the T63 ECHAM
presets, and refits the M7 preset on that land, the corrected open-water and
sea-ice surfaces and gridpoint humidity. It adds the MACv2 natural aerosol
background to the non-JAM ECHAM packages and volcanic SO₂ to both JAM
presets, recalibrates SPEEDY with its slab land restored, and hosts a spun-up
initial state for every release configuration on the data mirror. Several of
these change the climate a configuration produces. All eight release-matrix
members pass their gates on ``3.1.0rc1``: each JAM member's cold year fails
only the six-month burden-drift line, which reads the seasonal biomass-burning
and dust sources as drift, and its warm-started second year passes every gate
(:doc:`design/jam_regression`).

Changed behaviour
^^^^^^^^^^^^^^^^^

- **The default JAM configuration now runs M7.** ``t63-echam-jam`` is the
  ECHAM-HAM M7 population (``physics=echam-jam-m7``); the MAM4 configuration
  it was in 3.0 is now ``t63-echam-jam-mam4``, unchanged. So
  ``+configuration=t63-echam-jam`` needs the ``jcm[m7]`` extra (m7-jax is not
  on PyPI yet: ``pip install "m7-jax @ git+https://github.com/reflective-org/M7-JAX.git@8fe0fa7496b86026523984d6c573c1555c86c90e"``
  first). Without it, building the configuration says exactly that, and names
  ``t63-echam-jam-mam4`` as the configuration whose extra installs from PyPI;
  a missing ``jcm[mam4]`` names its install line the same way. The
  ``physics=echam-jam`` preset, the ``ma-*`` sweep and the AeroCom variants
  stay MAM4. The benchmark preset ``t63-echam-jam`` follows the
  configuration, so compare a 3.0 ``t63-echam-jam`` number with
  ``t63-echam-jam-mam4``. On one A100-40GB at T63L47 (f32, 30 days,
  converged), M7 costs 31.8 s per simulated day (7.4 simulated years per
  day) against MAM4's 22.6 (10.5), 1.41x. The extra cost is in the M7
  physics, not tracer transport: both populations advect 25 aerosol
  tracers, and MAM4 also keeps 25 cloud-borne fields in the physics
  carry. The configuration runs 1-day chunks: ``run=longrun`` keeps a
  chunk's daily saves on the device, and five of them exhaust a 40 GB card
  with M7. Chunk length left MAM4's throughput unchanged (22.55 vs 22.60 s
  per simulated day at 5- and 1-day chunks).

New capabilities
^^^^^^^^^^^^^^^^

- **The v3.1 calibration of the T63 ECHAM hosts** (#1164). The 2M
  scheme's cloud-base and convective-detrainment droplet number (#1160), the
  TTE-TKE closure (#1172) and the surface-layer height (#1178) moved the
  climate the v3.0 values were fitted on: with them the JAM-MAM4 year had a net
  TOA flux of -16.5 W/m² and 100 g/m² of liquid water path. Each T63 host is
  refitted by derivative-free Gauss-Newton on 30-day January and July windows
  against CERES-EBAF, ESA-CCI cloud and aerosol, GPCP and the AeroCom dust and
  sea-salt burdens. The shipped values:

  - prescribed-droplet cover (1M, 2M; ``JCM_CALIBRATED_COVER_T63``) ``crt``,
    ``crs``, ``nex``, ``csatsc``, ``cinv`` = 0.677, 0.908, 1.01, 0.737, 0.275,
    with ``ccraut`` 12.5 and the 40 cm⁻³ droplet floor for a prescribed
    droplet number (``PRESCRIBED_DROPLET_WARM_RAIN_2M``: the simple-plume 2M
    presets, and ``echam_physics(cloud_scheme="2m")`` without JAM, which picks
    the pair by droplet source as it does the cover);
  - a separate JAM cover set, ``JCM_CALIBRATED_COVER_T63_JAM`` = 0.727, 0.930,
    1.14, 0.848, 0.265, which ``echam_physics(aerosol_module="jam")`` selects
    (``CloudParameters.default(jam_aerosol=True)``,
    ``echam_cloud_defaults(truncation, jam_aerosol=True)``), and the
    ``CloudParams2M`` defaults ``ccraut`` 30 and ``cdnc_min_fixed`` 10 cm⁻³
    (HAM's lower floor); the M7 preset overrides the cover set and ``ccraut``
    with its own (below);
  - JAM-MAM4: ARG ``tke_factor`` 0.246, dust threshold scale 0.720
    (``NDUSCALE_JCM_T63_SCALE``, raised to 0.85 for the SLIM land under
    "Changed physics"), sea-salt scale 1.53
    (``SEASALT_SCALE_DEFAULT``) and one wet-removal scale of 1.22 on
    ``wetdep.incloud_scale``, ``wetdep.impact_scale`` and
    ``conv_transport.conv_scav_scale``, set in ``physics/echam-jam.yaml`` (an
    override names them without Hydra's ``+``);
  - JAM-M7 (``physics/echam-jam-m7.yaml``): this fit's sea-salt scale 2.0,
    dust threshold scale 0.983, ``w_sigma_min`` 0.0552, wet-removal scale
    1.10 and ``ccraut`` 13 are replaced by the structural refit's values (the
    M7 entry under "Changed physics").

  On the tree it was fitted on, 365-day years of all four hosts pass every
  release health gate, with annual net TOA fluxes of -1.6 (JAM-MAM4), +2.2
  (JAM-M7), +3.3 (2M) and -2.7 W/m² (1M; CERES +1.0); the release's years, on
  the SLIM land and the surface and humidity changes, are in the M7 entry
  under "Changed physics". JAM-MAM4 activates more droplets than JAM-M7 at
  the same cloud levers, which holds its ``ccraut`` on the fit's upper bound
  (#1184).
  T106 and the cubed sphere take the new T63 sets as in
  :doc:`design/resolution_defaults`; the fits, years and reproduction are in
  :doc:`design/jam_aerosol_retune`.

- **SLIM land is the ECHAM presets' land** (``physics.land_model``, default
  ``slim``). SLIM, the Simple Land Interface Model (Laguë, Bonan and Swann
  2019), replaces the prescribed-moisture land tile with a water bucket, a snow
  bucket and a ten-layer soil temperature column under prescribed monthly
  surface properties (albedos, evaporative resistance and vegetation height
  from CLM5; bucket capacity; soil thermal properties; glacier mask), read from
  ``forcing.slim_file`` (``auto``: the mirror's ``bundles/<grid>/slim.nc``,
  published for T63, T106, T127 and T255). Its
  surface is solved with the lowest model level as the prescribed tile's is;
  the buckets take the step's rain and snow, which the convection now also
  splits by phase (``convection.precip_conv_snow``;
  ``surface_exchange.precip_rain``/``precip_snow`` are filled); the land
  roughness becomes a tenth of the vegetation height; and the JAM dust gates
  read the buckets. ``physics.slim_land.evap_res_scale`` and
  ``bucket_depth_scale`` are calibration levers. ``physics.land_model=prescribed``
  keeps the previous land, and the T106, T119 and ne30 configurations select
  it: the T106 ones because their cloud settings, warm states and regression
  bands are that land's, the T119 and ne30 ones because the mirror has no
  SLIM dataset for their grids. A hand-composed ECHAM run on a grid without
  one (``physics=echam grid=echam_t42_...``, a pySES mesh, the default T31
  grid) has no SLIM dataset to resolve and is refused
  until it names one in ``forcing.slim_file`` or adds
  ``physics.land_model=prescribed``. ``echam_physics()`` called from Python
  keeps ``land_model="prescribed"`` as its default (a bare ``ForcingData`` has
  no SLIM properties). A state without the SLIM land is seeded from the
  forcing. **This changes the climate of every T63 ECHAM configuration.** See
  :doc:`science/surface` ("The SLIM land") and
  :doc:`design/land_skin_energy_balance`.

- **Natural aerosol background under the MACv2-SP plumes.** The non-JAM ECHAM
  packages on RRTMGP (``echam``, ``echam-rrtmgp-2m``, ``echam-rrtmgp-2m-cosp``
  and ``echam_physics()`` with the simple plumes) now compose
  ``Macv2NaturalAerosol``, which adds the coarse mode (dust, sea salt) and
  pre-industrial fine mode of the MACv2 climatology (Kinne 2019) to the
  radiation's aerosol optics, shortwave and longwave. The data are a new mirror
  product, ``bundles/<grid>/macv2_natural_aerosol.nc`` (``--stage macv2``), on
  the four Gaussian grids and on T31 and T42, resolved by
  ``forcing.natural_aerosol_file`` (``auto`` by default; ``null`` restores the
  plumes alone). **This changes the radiation budget of those packages**: on
  ``t63-echam-1m`` and ``t63-echam-2m`` clear-sky reflected shortwave rises by
  3.3 W m⁻², all-sky by 1.5 and 1.4, and net top-of-atmosphere radiation falls
  by 1.4 and 1.3 W m⁻² (days 5-10 of 30-day January A/Bs; about 1 W m⁻² over
  the month), with cloud cover and precipitation unchanged beyond noise. The
  packages' cloud calibration and the Twomey factor are unchanged. See the
  aerosol section of the model description.

- **Volcanic SO₂ in both JAM presets** (#1190). ``echam-jam`` and
  ``echam-jam-m7`` now emit two volcanic sources (``jam_volcanic``):

  - **Continuous degassing.** The AeroCom inventory as CESM2 builds it for
    CMIP6, 12.6 Tg S/yr (25.2 Tg SO₂/yr) on its own altitude profile, 2.5 % of
    it as primary sulfate.
  - **Eruptions.** The CMIP7 ``utsvolcemis`` list, 1750–2023, injected over
    each eruption's day. AeroCom AP4 asks for these in place of prescribed
    stratospheric aerosol.

  Both come from one grid-free product, ``products/volcanic_so2_cmip.nc``
  (data-mirror revision ``90b40ab7``). It is read through the new
  ``forcing.volcanic_file`` (``auto``) and mapped onto any grid, pySES
  included; ``forcing.volcanic_eruption_year`` replays one year's eruptions
  every model year. **This changes the climate of every JAM configuration.**
  In the nudged M7 AP4 pair:

  - pre-industrial sulfate rises by two-thirds;
  - ERFaci weakens by about 0.1 W/m², the size of one month's noise;
  - present-day net TOA falls by 0.3–0.5 W/m².

  JAM-MAM4's v3.1 calibration was fitted without volcanic sulfur; the M7
  preset's structural refit (under "Changed physics") was fitted with it. See
  :doc:`design/jam_volcanic_so2`.

- **SPEEDY recalibrated for coupled use; its slab land is back.** SPEEDY
  runs its own slab land (``land_model.f90``, the reference default; the
  prescribed land absorbed 2.4 W/m² of the global mean) from every door --
  ``physics=speedy``, ``speedy-t31`` and the Python ``speedy_physics()`` build
  one composition, the slab being ``SpeedySurfaceFlux``'s default.
  ``speedy-t31`` also computes clear-sky fluxes, reads the shared solar constant, adds a
  clear-sky backscatter reflectance (``refclr``) and carries SPEEDY parameters
  calibrated at T31 with JEM-Cal, at a 30-minute step (the Python ``Model``'s
  own for this physics): the clear-sky longwave fitted to RRTMGP, and 29
  cloud, shortwave, convection, condensation and surface-flux parameters
  fitted around it against CERES, GPCP, ERA5, ESA-CCI and MERRA-2. Against
  those observations its net TOA flux is -0.6 W/m², OLR -1.4, reflected
  shortwave +1.8, surface downward shortwave -0.5 and precipitable water
  +0.3 kg/m² (reference SPEEDY: +4.1, -8.4, +5.9, +13.2, +4.3). SPEEDY now publishes the ``radiation.*`` TOA/surface fields, the
  cloud cover its shortwave sees, and ``pressure_full``/``pressure_thickness``.
  **This changes every SPEEDY climate over land, and every ``speedy-t31``
  climate.** ``land_model="prescribed"``
  (``+physics.terms.speedy_surface_flux.land_model=prescribed``) holds the
  land at the climatology as before. ``physics=speedy`` and
  ``speedy_physics()`` keep SPEEDY's reference parameters; the calibrated
  values are the ``speedy-t31`` configuration's. See
  :doc:`design/speedy_retune`.

- **SPEEDY's clear-sky longwave can be fitted to a reference.** The band
  fractions (``ModRadConParameters.fbco2_*``, ``fbwv1_*``, ``fbwv2_*``), the
  CO2-band absorptivity (``ablco2_ref``) and a new water-vapour continuum
  term in the window band (``ShortwaveRadiationParameters.ablwvc``) are
  differentiable parameters; every default is SPEEDY's value (the continuum
  off). Against RRTMGP on the columns of a ``speedy-t31`` calibrated with
  SPEEDY's own longwave form, that scheme's
  clear-sky OLR is 6.6 W/m² low and its clear-sky surface downward flux 18.6
  low; a joint fit brings both within 0.3 W/m² in the mean and about 3 W/m²
  RMS. ``speedy-t31`` carries the fitted values, with its other parameters
  calibrated around them. See :doc:`design/speedy_longwave_fit`.

- **Spun-up initial states for every release configuration** (#762). The
  data mirror hosts ``<member>_v31_warm.msgpack`` under
  ``bundles/<grid>_<levels>/init_states/`` for each of the eight
  release-matrix configurations (SPEEDY T31; ECHAM 1M and 2M at T63 and T106;
  JAM-MAM4 at T63L47 and T63L95; JAM-M7 at T63L47), each with a provenance
  record. ``+configuration=<preset> init=from_state
  init.file=hf://bundles/<grid>_<levels>/init_states/<member>_v31_warm.msgpack``
  starts a run from one instead of a months-long spin-up. Each of the seven
  ECHAM states is the end of a 365-day year of its release preset on this
  release's physics, started from the member's previous hosted state (the JAM
  members' second such year or later), written at mirror revision
  ``53803a0b``; the four 1M and 2M states predate the MACv2 natural aerosol
  background (above), which their presets compose. They ship as they are, by
  maintainer decision: a run started from one adjusts to the added aerosol,
  the regression bands are drawn from these same states, and rerunning them
  would move the mirror pin and with it every band. SPEEDY's is the end of a
  year at SPEEDY's reference parameters and prescribed land, from before the
  ``speedy-t31`` recalibration (above). A state file is replaced in place
  when its member's year is rerun, so an earlier pin still reads the earlier
  state. A state written before the SLIM land seeds its buckets from
  the forcing and spends most of its first year filling them, with a dust
  emission to match, so start a T63 ECHAM run from the hosted state rather
  than from an earlier one. The release-matrix regression bands of all eight
  (#943) start from fixture states spun up from these at ``53803a0b`` and are
  drawn at mirror revision ``d1b5e09e`` on jax-rrtmgp 0.8.0 (under
  "Dependencies"). The JAM-MAM4 bands carry the cloud-borne Aitken-mode masses
  as column burdens (``jam_cloud_borne.mc_<species>_ait_column``) instead of
  level by level: above the boundary layer those levels hold a handful of
  activation events and differ between identical runs by more than a band
  drawn from seven windows. For the same reason the regression bands the
  fringe levels of cloud water, cloud ice and the cloud-borne aerosol masses
  (those holding under 1 % of the profile peak) at 1 % of that peak. See
  :doc:`design/data_mirror` ("Hosted initial states").

- **The surface-exchange contract carries land/sea flux tiles and what a
  coupled sea ice reads.** SPEEDY now publishes its sea and land fluxes as the
  ``*_tile`` fields of ``SurfaceExchange`` (tile axis ``("sea", "land")``,
  fractions ``1 - fmask`` and ``fmask``; their weighted sum is the delivered
  grid mean), so a coupled land or ocean model on a partly-land cell can be
  forced with its own surface's flux, and the sea and land air those fluxes
  were computed against. Every publisher also fills five new guaranteed
  fields: ``downward_shortwave_flux`` and ``downward_longwave_flux``
  (incident), ``air_temperature`` and ``air_specific_humidity`` (at the new
  static ``air_reference``: SPEEDY's surface-layer air, ECHAM's lowest model
  level) and ``surface_pressure`` (jax-esm#141). The static ``tile_names``
  names each struct's tile axis, ``SurfaceExchange.tile(field, name)`` reads a
  tile by name, and ``validate()`` holds a tile sum to the rounding of its
  terms. SPEEDY's ``surface_flux`` gains ``q0``. A coupled sea-ice model hands
  SPEEDY its skin temperature through the optional
  ``ForcingData.sea_ice_temperature``, the field a forcing file's
  ``sea_ice_temperature`` variable fills (see the entry below).
  **Breaking** for code that builds a ``SurfaceExchange`` itself: the
  five fields and the ``air_reference`` keyword are required. See
  :doc:`design/surface_exchange`.

- **Virtual observers from the command line**: the top-level ``observers``
  config key attaches :mod:`jcm.observers` stations (inline or from a
  ``name, latitude, longitude[, altitude|pressure]`` CSV), tracks and
  solar-time swaths to a ``python -m jcm.main`` run, and each observer's
  per-timestep samples are written to ``<prefix>_day<N>_obs_<name>.nc`` per
  chunk (``<output stem>_obs_<name>.nc`` for a single-window run).
  ``TrackObserver.stations(names=...)`` labels the point axis with a
  ``station`` coordinate. See :doc:`design/observers`.

- **Water-tile stress and 10 m wind relative to the ocean current** (#915):
  ``ForcingData.ocean_u``/``ocean_v`` (reserved by #914) are now consumed by
  the ECHAM ``TteTkeVerticalDiffusion`` term — the momentum Robin row's
  surface target scales the current by the non-land fraction, matching
  ECHAM's own box-averaged ``vdiff.f90`` l.1355-1358, and a new
  ``surface_exchange.wind_speed_relative_to_current`` field publishes the
  water-tile-only current-relative 10 m speed (ECHAM's ``wind10w``). Wired
  via a new ``forcing.ocean_current`` Hydra block (``file`` or ``constants``,
  mirroring ``forcing.prescribed_surface_flux``) or directly by a Python
  coupler; a current supplied to a composition with no consuming term now
  raises at run start rather than being silently ignored. Inert by default
  (``None`` current, bit-identical to a run that never sets the fields). See
  :doc:`design/surface_exchange`.

- **EchamSurface publishes its 2 m diagnostics** (#1140):
  ``surface.temperature_2m`` / ``humidity_2m`` / ``dewpoint_2m`` /
  ``richardson_number`` / ``energy_balance_residual`` and the per-tile
  ``temperature_2m_tile`` / ``humidity_2m_tile`` — computed every step by
  ``compute_surface_diagnostics`` and previously discarded entirely (the
  sibling finding to #1118's ``surface.bulk_*``). The 2 m dew point's
  placeholder formula (``temp_2m - 20*(1 - q/0.01)``, no saturation-physics
  basis) is replaced by
  ``jcm.physics.convection.saturation.dewpoint_temperature``, the exact analytic inverse of the Tetens
  saturation law that module's constants are ECHAM's own (documented there
  as used "only to invert the 2 m dew point"), tested by round-tripping it
  through the forward saturation law over both the water and ice branches.
  Three fields of the underlying bundle (a second friction velocity, a
  hardcoded "100 m" PBL height, and an exact net-radiation duplicate) stay
  unpublished because a better or the only real version of each is already
  public elsewhere — see :doc:`science/surface`'s *Surface-layer
  diagnostics* section for which and why.

- **Opt-in, host-only progress bar** (#320): ``run.progress_bar=true``
  (CLI) ticks once per chunk, right after it returns; the same
  ``progress=True`` keyword on a direct ``Model.run``/``resume`` call
  shows the whole call as a single unit (0 -> 1). Uses ``tqdm`` if
  importable, else a plain fallback printer, never a hard dependency. Off
  by default and, when off, adds nothing to the compiled integration (see
  :mod:`jcm.progress`), so it cannot change a run's compilation or timing.
  Nothing reports from inside the jitted integration itself — that was
  tried and, across three rounds of review, found broken a different way
  each time, which is why it is host-only instead. See
  :doc:`running_at_scale`.

- **ECHAM-JAM M7 aerosol** (#1017): ``+configuration=t63-echam-jam``
  (``physics=echam-jam-m7``) runs the ECHAM6.3-HAM2.3 M7 population on the
  same harness, with the M7-JAX microphysics core as the ``jcm[m7]`` extra
  and HAM's own process variants, each validated against compiled HAM
  numbers: Kazil-Lovejoy ion-mediated nucleation driven by host-side GCR
  ionisation, Koehler A/B + ARG activation over the 20-bin updraft PDF, HAM's
  Mie-table optics, Long + Sofiev sea salt, HAM's per-sector emission sizing
  and its AeroCom-II biogenic OC source, the full
  ``nwetdep = 3`` wet deposition, M7 contact/immersion freezing,
  Kaercher-Lohmann cirrus (``nic_cirrus = 2``), and dust emission's
  ``ndust = 5`` (HAM's own reference-run choice: ``ndust = 4``'s Zobler/
  East-Asian mixture plus the MSG-SEVIRI Saharan dust-source-activation
  override, ``forcing.dust_msg``, from the mirror). The mirror's emissions
  bundles carry the residential/energy channels the sizing splits out and the
  ``emis_biogenic_oc`` channel (#1188, under "Bug fixes").
  Every variant is a new
  selector whose default leaves the MAM4 configurations bit for bit
  unchanged. Four settings deviate from the r7492 reference by maintainer
  decision: the updraft PDF (``nactivpdf = 1``), the corrected
  ``cdroprad(6) = 30`` µm in-cloud impaction axis, the warm-rain pair (a
  10 cm⁻³ droplet floor with its own ``ccraut`` of 19.8, where HAM pairs
  40 cm⁻³ with 10.6), and ``ccsaut``, which stays the generic 95 where HAM
  pairs its convection settings (``cprcon``, ``entrpen``, both adopted) with
  900. Its sea-salt source (1.85) and dust thresholds (1.16)
  are scaled for jcm's surface winds and land, fitted with the rest of its
  structural refit (the M7 entry under "Changed physics"). Its HAM inputs (the
  Kazil-Lovejoy and GCR nucleation tables, the MSG-SEVIRI dust map, the
  biogenic OC) are on the data mirror. The release statistics close its
  sulfur family in M7's own sulfate (SO4, 96.06 g/mol, where MAM4's ``so4``
  is ammonium bisulfate at 115 g/mol), read per chunk from the run's tracers,
  and close its ``oc`` on its own ledger. ``tools/jam_burden_report.py``'s
  sulfate lifetime converts the SO₂ source the same way, so a MAM4 run's
  reported ``so4`` lifetime is 16.5 % shorter than before (the tool converted
  at 96/64 for every population). See
  :doc:`design/jam_m7_configuration` and :doc:`design/jam_regression`.

- **The JAM dust door, closing #995**: ``+physics.dust.<field>=`` (e.g.
  ``+physics.dust.r_dust_umin=18.0``) on the factory-built JAM presets, the
  last of the twelve JAM process schemes to reach one. Its base object
  depends on the ``jam_dust_preset``/``jam_dust_nudged``/
  ``jam_dust_nduscale_scale`` flags and the run's own spectral truncation,
  not a bare class default like every other JAM door, so a mapping is
  layered on ``DustParameters.preset(...)`` built from those flags —
  they still choose the preset the mapping sits on top of. An explicit
  ``DustParameters`` object (the ``dust=`` argument of ``echam_physics``)
  is used as given, same as
  :class:`~jcm.physics.aerosol.jam.emissions.dust.DustEmissions` itself.

- **Monthly output no longer needs a hand-aligned run** (#903).
  ``run.monthly_means=true`` used to refuse any ``run.start_time`` /
  ``run.save_interval`` combination that did not already tile the calendar
  — a non-midnight start, or a save interval that does not evenly divide
  every month (5 days, say). The chunked runner now schedules such a run as
  a sequence of sub-runs instead: the configured ``save_interval`` for most
  of each month, and a single shorter *edge* sub-run (exactly one output
  interval) wherever a regular interval would otherwise cross the next
  midnight, a month start, or the run's end.
  :func:`jcm.temporal_aggregation.schedule_monthly_segments` builds (and
  validates) that schedule and is usable directly, without the chunked
  runner, by any other driver. Only a request with no valid schedule — an
  edge whose duration is not a whole number of model steps — is refused,
  still before any integration. This also fixes the ``run=longrun`` /
  ``run=pyses_year`` presets' ``run.monthly_means=true`` resuming on a
  5-day grid from a checkpoint that landed on, e.g., 31 December. See
  :ref:`monthly-means-cli`.

- **Output on constant pressure surfaces** (#258). ``run.pressure_levels``
  (null by default; sigma output unaffected) log-pressure linearly
  interpolates every ``level``-dimensioned field from the model's own
  ``pressure_full`` onto a fixed list of pressures (hPa) at save time —
  the plain run, each chunk, each monthly file and the snapshot stream
  alike. A point below that column's surface or above the model lid comes
  back ``NaN`` rather than extrapolated.
  :func:`jcm.analysis.to_pressure_levels` is the same conversion as a plain
  function on an already-saved or in-memory Dataset, so a sigma-level run
  does not need to be re-run to get pressure-level output. See
  :doc:`running_at_scale`'s "Constant pressure-surface output",
  :doc:`advanced_features` and
  ``docs/source/design/output_vertical_conventions.md``.

- **RRTMGP takes a per-band direct and diffuse surface albedo** (#959),
  rather than collapsing the surface scheme's visible/near-IR pair to one
  broadband value used for both the direct beam and diffuse light.
  ``EchamBoundaryConditions`` now publishes the real open-water Fresnel
  direct albedo alongside its diffuse albedo (previously averaged together
  as a stopgap); land and sea ice are unaffected (broadband, same value in
  both slots). ``RRTMGPRadiation`` maps the quartet to jax-rrtmgp 0.5.0's
  ``sfc_alb_dir``/``sfc_alb_dif`` by SW-band wavelength (ECHAM's
  ``mo_surface`` 0.7 um visible/near-IR split), read off jax-rrtmgp's own
  band table. **Changes the shortwave surface balance in every RRTMGP
  configuration**, most over ocean at low sun; the grey two-stream backend
  (one SW band) and the NN radiation emulator (trained on the broadband
  feature) are unaffected and keep publishing one value in every slot. See
  :doc:`science/radiation` and :doc:`science/surface`.

- **RRTMGP can take a host's own cloud effective radii** (#1135):
  ``RRTMGPRadiation(use_host_effective_radii=True)`` (or
  ``physics.radiation_use_host_effective_radii=true`` on a factory-built
  ``echam_physics()`` preset) reads ``clouds.r_eff_liq``/``r_eff_ice`` from
  the host instead of forming them from ``qnc``/``qni`` or ECHAM's
  prescribed profile — for a host (jax-les) that already has its own law
  for one or both radii, most commonly because it carries a droplet number
  but no ice-number tracer to drive jcm's own ``qnc``/``qni`` path. The
  radius is clamped to jax-rrtmgp's table range and zeroed where there is
  no in-cloud condensate, exactly as jcm's own radius is, so the two paths
  are interchangeable from the solve's point of view; the ice-radius law
  itself is entirely the host's choice. Default False, bit-identical to
  every prior release. See :doc:`science/radiation`.

- **Liquid and ice water paths as a satellite imager retrieves them.** With
  ``cosp_modis`` the COSP term publishes ``lwpcci`` and ``iwpcci``: the MODIS
  simulator's subcolumn retrievals under ESA Cloud_cci's definition (column
  optical depth times cloud-top effective radius, McGarragh et al. 2018,
  with every detected subcolumn booked to its cloud-top phase, so liquid
  beneath an ice top counts as ice), as all-sky means. Both are zero without
  daylight; divide a time mean by that of ``cosp_sunlit_cci`` for the mean
  over the daylight hours (the product's overpass-time sampling is not
  modelled). They are the fields to compare with satellite ``lwp`` and
  ``clivi``; the grid-mean ``clouds`` paths are not. Needs a ``jax-cosp``
  with ``jcosp.modis.imager``. See :doc:`science/clouds_microphysics`.

- **Faster RRTMGP radiation on GPUs (needs jax-rrtmgp >= 0.6.0).**
  ``t63-echam-rrtmgp`` on an A100 goes from 16.05 to about 9.1 s/sim-day (about
  43 %), and the RRTMGP call from 739 to 139 ms: the clear-sky (CRE) fluxes now
  share the all-sky solve's gas optics, the unrolled recurrences are fenced from
  XLA fusion (both in the library), and ``RRTMGPRadiation`` evaluates the gas
  optics of all g-points ahead of the spectral loop and runs the vertical
  recurrences as a ``lax.scan`` inside 64-g-point chunks. The first two leave the fluxes unchanged
  (longwave bit-identical, shortwave clear-sky within two float32 ulp); the
  last two agree to a few ulp (at most 12). Three new options with these
  defaults, ``gas_optics_mode="all_gpts"``, ``gpt_chunk=64`` and
  ``use_scan=True``, cost +4 GiB (T63L47) / +8 GiB (T63L95) of peak memory over
  the unrolled form and set from Hydra, on the term-composed presets as
  ``physics.terms.rrtmgp_radiation.gas_optics_mode=per_gpt`` and on the
  factory-built ones (``echam-jam``, ``echam-jam-m7``, ``echam-forced-flux``) as
  ``physics.radiation_gas_optics_mode=per_gpt``. A TPU user of the matmul table
  lookup should set ``per_gpt``. A new ``lw_solver=noscat`` option
  (``physics.terms.rrtmgp_radiation.lw_solver`` or
  ``physics.radiation_lw_solver``) selects RTE's no-scattering longwave solver,
  as ECHAM6 uses; it is not the default because it shifts the tuned energy
  balance. See :doc:`design/rrtmgp_gpu_performance`.

- **Convection type and depth survive time averaging.** The integer
  ``convection.ktype``/``cloud_top``/``cloud_base`` are dropped from
  interval-mean output, so the Tiedtke term now also publishes
  ``convection.deep_frequency``, ``shallow_frequency`` and
  ``midlevel_frequency`` (0/1 per step; the time mean is the frequency) and a
  deep plume's ``deep_top_pressure``/``deep_base_pressure`` [Pa] times the
  deep indicator (the time mean over that of ``deep_frequency`` is the mean
  deep cloud-top/base pressure). Five more 2-D fields in every ECHAM output
  file. See :doc:`science/convection` ("In-plume precipitation and the
  condensate reaching the anvil").

- **The AeroCom aerosol-free fluxes come out of the one radiation call (needs
  jax-rrtmgp >= 0.7.0).** ``aerosol_free_interval`` no longer runs a second
  RRTMGP solve with the aerosol optics zeroed: the library solves the
  aerosol-free twin of the all-sky and clear-sky problems inside the same
  g-point loop on the shared gas optics, so the exact diagnostic (``1``)
  costs +48 % per radiation call instead of +88 %
  (T63L47 ``echam-jam-aerocom``, A100). The twins are now the problem with no
  aerosol at all rather than with zeroed optics mixed in, which moves the
  ``*noa`` fluxes at float rounding; the simulation itself is unchanged. See
  :doc:`design/aerocom_erfari_sampling`.

- **Optional prescribed sea-ice surface temperature for the SPEEDY sea
  flux.** A surface forcing file may carry a ``sea_ice_temperature`` [K]
  variable (SPEEDY's ``tice_am``). The spectral and pySES readers load it,
  and the SPEEDY sea-surface flux blends it into the effective temperature
  ``tsea = SST + sice·(T_ice − SST)``. Its valid range is 180–275 K. A file
  without it, which is every packaged and data-mirror file, still uses
  ``T_ice = min(SST, 273.2 − 1.8 K)``, so existing runs are bit-identical.
  ``ForcingData.zeros``/``ones`` leave the field ``None``. See
  :doc:`science/surface`.

Corrected physics
^^^^^^^^^^^^^^^^^

- **SPEEDY's vertical-diffusion surrogate no longer destabilises a
  multi-day tangent** (#1167). With
  ``vertical_diffusion.mse_gate_smoothing > 0``, a column just below the
  shallow-convection switch (``dmse < 0``) with ``drh < 0`` took the
  derivative of a reversed shallow-convection flux, one the scheme never
  produces: each regime's flux was gated decision by decision
  (``smoothing.chain_gates``), and the shallow-convection flux ``∝ drh`` has
  the wrong sign where its own ``drh >= 0`` test fails. In the
  tangent-linear model that is a positive feedback on the bottom humidity.
  At 200 J/kg (T30 L8, parameters at the midpoint of a calibration's
  bounds) a 14-day whitened tangent grew 4–220× in one of six members, and
  52× over 7 days in another, while the forecast stayed bit-identical; at
  50–100 J/kg up to 7×10⁴-fold. Every 7- to 14-day tangent now stays
  within 4 % of the width-0 one: at 200–2000 J/kg in all seven members
  tested, and at 50–100 J/kg in those two.
  The lowest interface's moisture flux is now one surrogate
  (``speedy_vdiff._pbl_moisture_flux``): the two regimes crossfaded by a
  sigmoid in ``dmse``, so the derivative across the switch is the jump the
  flux makes, zero where neither regime carries a flux. Shallow
  convection's ``max(drh, 0)`` is a kink and takes a softplus under
  ``rh_gate_smoothing``; a sigmoid gate times ``drh`` reversed the flux
  below ``drh = 0`` the same way. Forward values are bit-identical at any
  width, and every width still defaults to 0. See
  :doc:`design/surrogate_gradients`.

- **The TTE-TKE vertical diffusion is ECHAM6.3's closure** (#996): Louis
  (1979) stability functions of the moist Richardson number in place of
  constant ``c_m = 0.4``/``c_h = 0.5``; Blackadar's mixing length with the
  Holtslag-Boville asymptote under a diagnosed boundary-layer extension
  (dynamic ``0.3·u*/f`` or convective) in place of ``0.1×`` a fixed 1000 m;
  the dissipation constant ``zsmn³ = 0.167`` (was 0.19); ECHAM's TKE
  transport coefficient and the Mailhot-Benoit surface TKE; TKE, the θᵥ
  variance and ``km``/``kh`` on the interfaces; heat diffused as the dry
  static energy (it was the temperature) with the dissipated kinetic energy
  returned as heat; ECHAM's ``ztkemin = 1e-10`` as the TKE floor
  (``VDiffParameters.totte_min``, was 0.01) and no clip on the exchange
  coefficients. Pinned against the compiled ``vdiff.f90`` to 7e-14
  (:doc:`design/tte_tke_closure`). New differentiable ``VDiffParameters``
  leaves: ``closure_h1``/``h2``/``m1``/``m2``/``m4``,
  ``mixing_length_asymptote``, ``pbl_dynamic_height_factor``,
  ``surface_tke_convective_factor``; and ECHAM's RCE switch
  ``VDiffParameters.lrce`` (default off; the RCE testbed turns it on).
  ``totte_min`` must be positive. ``vertical_diffusion.pbl_height`` is the
  boundary-layer extension's height. Checkpoint schema 4: an older file's
  TKE carry is moved onto the interface rows on load
  (:doc:`design/checkpoint_compatibility`).

- **SPEEDY's parameter plateaux get surrogate derivatives, and the
  convective-precipitation onset takes its derivative per unit mass flux.**
  Three more switches of the SPEEDY physics keep their reference values
  and take, at a positive width, the derivative of a named smooth function
  (``jcm.physics.speedy.smoothing``, the 3.0.0 convention; every default
  stays 0): the bottom-level condensation threshold ``max(rhref[-1],
  rhblsc)`` under ``condensation.bl_threshold_smoothing`` (an RH fraction)
  — below the profile's own value ``rhlsc − drhlsc·(1 − σ²)`` the parameter
  ``rhblsc`` has no effect on the model and its gradient is exactly zero, so
  a calibration that stepped it there was never pulled back; the ``±dtheta``
  clip of the bulk stability correction under
  ``surface_flux.stability_smoothing`` (K), whose clipped columns have
  exactly zero derivative in ``dtheta``; and the ``psa > psmin`` convection
  switch with its clipped mass-flux ramp under ``convection.psmin_smoothing``
  (normalised surface pressure), zero in ``psmin`` below the switch and
  above the cap (everywhere the surface pressure exceeds 900 hPa at the
  default). ``convection.precnv_smoothing`` is now a cloud-top moisture
  excess per unit cloud-base mass flux [g/kg], not a flux: the onset's
  smooth function is ``cbmf·softplus(unit_excess)``, because a switched-off
  plume sits exactly on the hinge's corner, where AD's tie rule gave its
  tangent half the plume's rain (in either sign of the excess); at width 0
  the corner now takes the plume's own rain yield, the reference's
  right-hand derivative, and a running plume keeps the reference
  derivative. Forward values are bit-identical to 3.0.0 at any width. See
  :doc:`design/surrogate_gradients`.

- **Water-tile momentum roughness is now wind-dependent (Charnock), not a
  fixed 0.1 mm (1e-4 m) constant** (#1118). ``TteTkeVerticalDiffusion``'s live water
  tile reads ``z0m = cchar·u*²/g`` (ECHAM's ``mo_surface_ocean.f90::
  update_z0_ocean``), with the differentiable ``VDiffParameters.cchar``
  leaf (a field with no consumer in 3.0.0) and ECHAM's 1.5e-5 m floor, from the
  PREVIOUS step's carried water-tile friction velocity — a one-step-lagged
  fixed point, since this step's roughness is itself an input to the
  exchange coefficients that produce this step's ``u*``. The water tile's
  heat roughness (the existing kB⁻¹ relation) is now wind-dependent through
  this live momentum roughness too; the ice and land tiles are unaffected
  (ECHAM fixes those too). The EchamSurface bulk-aerodynamic reference flux
  — computed every step and previously discarded entirely — is now
  published as the grid-mean diagnostics ``surface.bulk_sensible_heat_flux``
  / ``bulk_latent_heat_flux`` / ``bulk_evaporation`` / ``bulk_momentum_flux_u/v``.
  See :doc:`science/vertical_diffusion`'s *Water-tile momentum roughness*
  section.

- **The ECHAM-Louis surface layer's stable branch is now ECHAM6.3's own
  Louis (1979) form, not ICON/Mauritsen's** (#982).
  ``compute_surface_exchange_coefficients_echam_louis``'s ``Ri > 0`` branch
  previously used ICON's ``mo_turbulence_diag::sfc_exchange_coeff`` stable
  functions (Mauritsen et al. 2007); it now matches
  ``mo_surface_land.f90::precalc_land`` (confirmed identical in form in
  ``precalc_ocean``/``precalc_ice``) — ``cfm = cfn_m/(1 + 2cb·Ri/√(1+Ri))``,
  ``cfh = cfn_h/(1 + 2cb·Ri·√(1+Ri))``. Against ECHAM6.3's compiled
  ``precalc_land`` on 324 land columns, the stable branch previously gave
  ~1.5× the heat and ~2.1× the drag exchange at Ri ≈ 0.3; both now agree to
  round-off. Stable land/ice/water surface layers (nights, snow, high
  latitudes) are therefore less strongly coupled to the atmosphere than
  before this fix. The unstable branch is unchanged (already ECHAM's land/
  ice form to 0.1 %; the open-water tile takes ECHAM's own
  free-convection form, #1147, under "Bug fixes"). See
  :doc:`science/vertical_diffusion`.

- **ECHAM mid-month interpolation anchors for climatology forcing, default
  changed** (#902). Every 12-record ``wrap_year`` surface climatology
  (SST, sea ice, snow, soil) and the ozone / oxidant climatologies now
  reconstruct their annual cycle the way ECHAM does
  (``mo_time_control.f90::time_weights``): each record is the instant at
  its OWN month's mid-point, linearly blended with the previous or next
  month's record using the actual lengths of the months involved (leap
  February included), rather than held constant from the 1st of the
  month. The pre-#902 held-from-the-1st reconstruction moved the annual
  cycle about half a month early relative to both ECHAM and the
  monthly-mean meaning of the records. **This changes the climate of
  every run forced by one of these climatologies** — see
  :doc:`design/forcing_time_semantics`. The new ``forcing.monthly_anchors``
  knob (``mid_month``, the new default, or ``month_start``, the pre-#902
  behaviour) selects between them; AMIP transient bundles
  (``tosbcs``/``siconcbcs``/``ozone_amip``, already interpolated between
  their own mid-month stamps) are unaffected, and the interval-total
  emissions and Fortran-stepped Tegen dust-source/roughness climatologies
  stay held from the 1st regardless of the switch (interpolating an
  interval total would not preserve it; the dust scheme's own reference
  steps by calendar month).

- **The large-scale vertical velocity now reaches the cloud microphysics**
  (#705). ECHAM's host-supplied pressure velocity (``ω``, the dycore's
  ``omega`` field) previously reached neither the 1M nor the 2M scheme, so
  three ECHAM mechanisms ran on the turbulent updraft alone: the 2M's
  ``zvervx`` updraft for the Wegener-Bergeron-Findeisen and phase-choice
  gates, the heterogeneous mixed-phase freezing's immersion-cooling rate
  (``het_mxphase_freezing``), and the ``knvb``/``lonacc`` inversion-level
  exception that zeroes ``zauloc`` under subsidence (1M and 2M alike).
  ``ω`` now reaches all three, read opportunistically from
  ``diagnostics["_dycore_fields"]`` — live whenever the composition already
  requires it for another reason (chiefly ``physics.cu_lmfmid``, on by
  default), zero otherwise rather than refusing to construct, so the two
  existing 2M-on-pySES configurations (``ma-ne30-l47``/``ma-ne30-l95``,
  which already disable ``cu_lmfmid`` for lack of an omega provider,
  jax-gcm#698) are unaffected. **Changes the 2M scheme's default climate**:
  unlike the 1M, where ECHAM6.3 fixes ``cauloc = 0`` and the ``lonacc``
  exception is therefore inert, the 2M's own ``cauloc`` default is
  ECHAM-HAM's 3.0, so the exception is live in every 2M configuration (JAM,
  M7, MAM4 alike). See :doc:`science/clouds_microphysics`.

- **The Lohmann 2M scheme now activates droplets at cloud base and gives
  detrained convective liquid a droplet number** (#955). Previously CDNC
  was replenished only once it had already decayed to ``cdnc_min``
  (``update_in_cloud_water``'s ``cdnc <= cdnc_min`` re-trigger); a column
  whose CDNC was already above that floor could not respond to a larger
  aerosol-activated number at all — the gap behind a marine
  cloud-brightening sensitivity test seeing a very weak CDNC response to
  large sea-salt perturbations. ``stratiform_activation_at_cloud_base``
  (``mo_cloud_micro_2m.f90`` 742-782) now raises CDNC at the base of each
  cloud on four parcel-theory triggers (CDNC at the floor, growing liquid,
  growing cover, or water supersaturation) and copies the result up
  through the cloud; ``convective_detrainment_droplet_number`` (lines
  889-941) gives the convective detrained liquid a droplet number, the
  lesser of the activated number here and at the convective base,
  LWC-weighted into CDNC and never decreasing. **Changes the 2M scheme's
  default climate** wherever a cloud's CDNC sat above ``cdnc_min`` and one
  of the four triggers held — expected to raise CDNC (and so lower LWP
  through the KK2000 autoconversion's ``Nc^-1.79`` sensitivity) in
  freshly-forming and growing clouds specifically, which the pre-#955
  scheme could not reactivate. Cirrus nucleation (``zninucl``,
  ``nic_cirrus = 1``) remains absent, split out to its own, focused issue
  (#1159). See :doc:`science/clouds_microphysics` and
  :doc:`design/lohmann_2m_column_processes`.

Changed physics
^^^^^^^^^^^^^^^

- **Humidity is a gridpoint field on the semi-Lagrangian Dinosaur core**
  (``dycore.nodal_humidity``, default ``true``; closes #954). As in ECHAM,
  whose ``qm1`` is moved on the grid by ``tpcore`` and never hyperdiffused,
  ``specific_humidity`` is now a nodal semi-Lagrangian tracer under the nodal
  tracers' local and global mass fixers, and each physics increment of it is
  added whole instead of through its T63 projection. The projection dropped
  about half the grid-scale variance of every humidity increment, including
  the drying under raining columns, which painted a stationary checkerboard
  into the tropical precipitation, condensate and clouds. Over a January of
  ``t63-echam-jam`` (M7) the precipitation's share of zonal power beyond the
  truncation falls from 0.038 to 0.010 and its pattern correlation with GPCP
  rises from 0.67 to 0.70, but the cloud climate shifts (shortwave cloud
  forcing −53 → −63 W/m²): configurations calibrated with spectral humidity
  need recalibrating, and of the release presets only M7 is refitted (next
  entry). Checkpoints of either kind restore under both settings
  (converted on load); ``dycore.nodal_humidity=false`` restores the previous
  arrangement. The Eulerian core (SPEEDY) is unchanged. See
  :doc:`design/tracer_mass_conservation`.

- **The ECHAM-JAM M7 preset is refitted on this tree, with ECHAM-HAM's
  convection constants.** The SLIM land, the open-water and sea-ice surface
  changes and gridpoint humidity move the climate the v3.1 values were fitted
  on: the ``t63-echam-jam`` (M7) year at them has a shortwave cloud forcing of
  −57.6 W/m² (CERES −45.7), 70 g/m² of liquid water path and a dust burden of
  85 mg/m². ``physics/echam-jam-m7.yaml`` now sets the pair ECHAM-HAM uses
  for a prognostic droplet number at T63 L47 with Abdul-Razzak & Ghan
  activation, ``cprcon`` 9e-4 and ``entrpen`` 2e-4 (the other presets keep
  ECHAM6's 2.5e-4 and 1e-4), which dries the tropical upper troposphere from
  1.4-1.5 to 0.8-1.1 times ERA5, and thirteen levers fitted jointly around it
  on four seasonal 30-day windows with net TOA as a target: its own cover set
  (``clouds:`` ``crt``, ``crs``, ``nex``, ``csatsc``, ``cinv`` = 0.780, 0.915,
  1.02, 0.816, 0.173), ``ccraut`` 19.8, ``w_sigma_min`` 0.0499, dust threshold
  scale 1.16, sea-salt scale 1.85, wet-removal scale 1.59, DMS flux scale
  1.15, and SLIM's ``evap_res_scale`` 1.01 and ``bucket_depth_scale`` 1.18.
  The confirmation year of the shipped preset passes every release health
  gate, with a net TOA flux of +3.4 W/m² (CERES +1.0), a shortwave cloud
  forcing of −51.1 W/m² and a longwave one of 27.3 (27.9), 63 g/m² of liquid
  water path, an AOD of 0.161 on the retrieval's coverage (0.145), a dust
  burden of 22 mg/m² and a dust emission of 864 Tg/yr.
  The 2M, 1M and JAM-MAM4 presets keep the v3.1 values (JAM-MAM4 with the
  dust threshold scale below) and are not refitted for these changes: their
  years on this tree pass every release health gate, with net TOA fluxes of
  +4.1 (2M T63), +5.8 (2M T106), −2.1 (1M T63), −0.6 (1M T106) and −1.8 and
  −1.9 W/m² (JAM-MAM4 L47 and L95); the 1M and 2M years are without the
  MACv2 natural aerosol background, which lowers their net TOA by about
  1 W/m² (under "New capabilities"). See
  :doc:`design/jam_aerosol_retune` ("The structural refit") and
  :doc:`science/convection`.

- **JAM-MAM4's dust threshold scale is 0.85** (``NDUSCALE_JCM_T63_SCALE``;
  0.720 in the v3.1 calibration). SLIM's roughness and bucket-based dust
  gates raise the emission: an equilibrated ``echam-jam-t63-l47`` year at
  0.720 emits 2703 Tg/yr and carries 98 mg/m², outside both release bands. At 0.85 the release
  years emit 1614 Tg/yr with 55.5 mg/m² (L47) and 1019 Tg/yr with 32.7 mg/m²
  (L95; AeroCom 1640 and 37.6). The host's other levers are unchanged. See
  :doc:`science/aerosol` (the dust emission entry).

Performance
^^^^^^^^^^^

- **Per-step forcing lookup no longer scales with a dated axis's length**
  (#904). The installed ``jax_datetime`` 0.1.x ``searchsorted`` compared a
  query against every record of a dated (``by_date``/``by_date_interp``)
  time axis, so a multi-decade hourly forcing archive cost measurably more
  per step than a ~500-record monthly/yearly bundle. The lookup is now an
  exact O(log N) lexicographic ``(day, second-of-day)`` binary search (no
  ``jax_enable_x64`` dependency) — benchmarked within noise of the old
  ~500-record case even at 350,400 records with 10 forcing leaves. No
  change to any shipped configuration's results. (Sharing one lookup
  across leaves that carry an identical axis was attempted too, but does
  not survive ``forcing`` crossing the real ``jax.jit`` boundary as a
  dynamic argument — see ``docs/source/design/forcing_time_semantics.md``
  — and the search fix alone already meets the target.)

- **A chunked nudged run holds one chunk's nudging targets on the device,
  not the run's.** The ERA5 target (about 15 GB for a 6-hourly year at
  T63L47) went to the GPU whole and was carried through every chunk's
  compiled loop, which roughly doubled it in device memory: a year of
  6-hourly nudging could not fit a 40 GB A100 beside JAM with the AeroCom
  diagnostics. The target now stays in host memory and each chunk gets
  the samples that bracket it (:func:`jcm.nudging.window_target`), a fixed
  number per chunk so the compiled program is reused. The selected targets,
  and so the run, are unchanged.

Bug fixes
^^^^^^^^^

- **The model receives the full insolation (RRTMGP, grey and NN-emulator
  radiation).** With the default 2-hour radiation interval a column that was
  dark when radiation ran stayed dark until the next solve, so the monthly-mean
  incoming shortwave was 6 W/m² (1.8 %) low everywhere, with ~12 longitude
  stripes of the solve spacing, and the absorbed shortwave 3 to 4 W/m² low. The
  shortwave is now carried as ECHAM's transmissivities and rebuilt every step
  from the instantaneous sun, the solve being made at the interval midpoint at
  ECHAM's floored zenith. The tuned energy balance moves accordingly. Existing
  checkpoints load: the new ``radiation.<field>_trans`` leaves are derived from
  the stored shortwave (a column dark in the file gets a transmissivity at the
  next solve). See :doc:`science/radiation`.

- **Open water exchanges heat and moisture by free convection under light
  wind, as ECHAM6.3 does** (#1147). The ECHAM surface layer's unstable heat and
  moisture coefficient over open water is now ``precalc_ocean``'s own: the
  neutral coefficient times ``(1 + zcr^cgam)^(1/cgam)``, with ``zcr`` built
  from the surface-layer buoyancy (``cfreec = 1e-3``, ``cgam = 1.25``; the new
  ``VDiffParameters`` leaves ``free_convection_coefficient`` and
  ``free_convection_exponent``). Land and sea ice keep the Louis form. In a
  30-day January A/B of ``t63-echam-jam`` (M7) from the v3.1 warm state the
  open-water exchange coefficient rises by 4–8 % (most in the deep tropics),
  ocean evaporation by 2.4 % and the global liquid water path by 2.7 %.
  **This changes the climate of every ECHAM configuration.** See
  :doc:`science/vertical_diffusion`.

- **The sea-ice surface temperature is prognostic, as in ECHAM6.3.** The ECHAM
  hosts had pinned the ice tile at ``min(SST, ctfreez)`` = 271.38 K, so a cold
  winter atmosphere over the Arctic ice drew sensible and latent heat from a
  surface that could not cool. The ice surface now integrates ``s_sicetemp``'s
  balance (``mo_surface_ice.f90``): the net radiation, sensible and latent
  fluxes the ice tile exchanged this step, conduction through the ice
  (``alice/siced``, 2 m north and 1 m south of the equator, ``clsst.f90``) to
  the freezing water below, the heat capacity of a 5 cm ice layer, and a cap
  at 273.15 K. The temperature is carried in ``surface.ice_surface_temperature``
  (with ``ice_net_heat_flux``, ``ice_conductive_heat_flux`` and
  ``ice_melt_residual_flux``) and read by the ice albedo and the tile-weighted
  radiative temperature. There is no snow on the ice yet. Existing checkpoints
  load: the field starts at ``min(SST, ctfreez)``. See :doc:`science/surface`.

- **SPEEDY's upward longwave reflects the downward longwave off the surface.**
  The downward pass did not hand its band fluxes to the upward pass, which
  reflected ``1 - emisfc`` of whatever the shared array last held (the
  shortwave fluxes on a radiation step, the previous step's outgoing longwave
  otherwise). It now reflects the downward band fluxes, as ``speedy.f90`` does,
  and the column longwave budget closes. **This changes every SPEEDY
  climate:** in ``speedy-t31`` the clear-sky OLR falls by 0.7 W/m², the OLR by
  0.5 and the net TOA flux rises by 1.1 (one-year means; the weather noise is
  0.1).

- **The mirror's emissions bundles carry M7's biogenic OC and its
  residential/energy channels** (#1188). Every PD, PI and AMIP emissions
  bundle, on every grid, now has ``emis_biogenic_oc`` (HAM's AeroCom-II
  climatology, 19.06 Tg/yr) and ``emis_residential_*``/``emis_energy_*`` for
  SO2, BC and OC (mirror revision ``8a613eb2`` onward).
  Until now an M7 run on the mirror's inputs had no biogenic OC unless a
  separate product was listed in ``forcing.emissions_file``, and sized the
  residential and energy sectors as their super-sectors' parent class. The
  existing channels match the previous files to 7e-15. MAM4 reads none of the new channels.
  ``products/ceds_anthro.zarr`` carries the two sectors as well, so a bundle
  rebuilt from the mirror keeps them.

- **The JAM years with the new inputs** (#1188, #1190). On the v3.1 physics,
  a further year of each JAM release preset with volcanic SO₂ on (and, for
  M7, the bundles' new channels) has an annual net TOA flux, against the v3.1
  year before it, of −2.26 against −1.56 W/m² (JAM L47), −4.37 against
  −2.05 W/m² (JAM L95) and +0.70 against +2.18 W/m² (M7); these include
  year-to-year variability. Mirror revision ``8f31f1ef`` holds those years'
  end states; the release's warm states and bands are later ones (the
  spun-up initial states entry under "New capabilities"). In a same-start M7
  pair without volcanic SO₂, the biogenic OC raises the OC burden by a third
  and moves the net TOA flux by −0.2 W/m², within the fit's noise.

- **A JAM emissions file without the SOA precursor now warns.**
  MAM4's ``g_soag`` has no source but the emissions file, so a file without
  ``aero_emis_g_soag`` (an older bundle build, which has no pre-speciated
  field at all, or a hand-made subset) ran with no secondary organic aerosol
  and no message; the pre-speciated emission term now warns when the carried
  tracer has no field.

- **JAM's stratiform nucleation scavenging adopts ECHAM-HAM's mode-wise
  fraction in place of ARG's bare activated fraction** (#1080). The
  explicit cloud-borne reservoir (``spec.cloud_borne``) and the implicit
  activated-fraction treatment used without one previously rained out at
  the bare per-step liquid/ice conversion rate (weight 1) once aerosol
  activated into it; HAM's own reference formulation
  (``mo_ham_wetdep.f90::ic_scav``) always weights that conversion by a
  further scavenging fraction strictly less than 1. The new default,
  ``physics.jam_stratiform_nucleation="ham"``, reads ECHAM-HAM's
  mode-wise, temperature-regime fraction table
  (``get_icscavfrac``'s ``kscavICtype = 2``, ``mo_ham_m7ctl.f90:515-518``,
  ``jcm.physics.aerosol.jam.wetdep.stratiform_fractions``) as that weight,
  mapping MAM4's four modes onto the M7 class they correspond to (the same
  mapping already used for the convective fraction ``csr_conv``) and
  applying unconditionally to a non-activating mode's interstitial
  aerosol (MAM4's primary carbon, M7's KI/AI/CI), which has no activated
  fraction to weight in the first place. The previous, uncapped behaviour
  is kept as ``stratiform_nucleation="activated_fraction"`` for
  comparison; the M7 ``scheme="ham"`` wet-deposition path (ECHAM-HAM's
  own size-dependent ``ic_scav_nuc``) is unaffected. A 30-day January A/B
  moves the black-carbon lifetime by +2.4 % (days 5-10, 7.67 to 7.85 d) and
  +2.0 % (30-day mean, 6.43 to 6.56 d), with LWP +4.7 %, cloud droplet
  burden +5.3 % and SW CRE -1.6 W/m² over the same window; this
  is the right treatment on its own terms (HAM's own
  reference formulation, not a tuning choice), and is not expected to
  close JAM's gap to the AeroCom phase-I black-carbon lifetime median by
  itself, since the MAM4 core this change composes with does not
  represent mixing-state and ageing the way HAM's M7 does — that question
  is revisited once the HAM (M7) configuration (#1017) is tuned. See
  :doc:`design/jam_aerosol_removal`'s "Mode-wise stratiform nucleation
  fractions" section for the diagnostic, the mode mapping and the
  measured A/B.

- **The chunked-run health gate now catches an unforced core drifting to
  unphysical wind speeds or temperatures, not just a NaN** (#1145).
  ``jcm.diagnostics.check_health`` previously bounded temperature only at
  the absolute-blowup scale (``T_max > 500`` K) and had no wind-speed bound
  at all, so a dry core with no physics (or physics, such as SSO drag, that
  only ever removes energy/momentum) could drift arbitrarily far from any
  physical regime and still report every chunk ``OK`` — observed reaching
  ~520 m/s top-level winds (max 672) and ~467 K over two years at T63L95
  while Held-Suarez on the same core stays at 78 m/s / 314 K. Two new
  configurable ceilings, ``run.health.max_wind_speed`` (default 250 m/s)
  and ``run.health.max_temperature`` (default 400 K), fail the chunk the
  same way a NaN does; either may be set to ``null`` for a deliberately
  hot/windy experiment. See :doc:`running_at_scale`.

- **A sporadic netCDF ``PermissionError`` no longer truncates a chunked
  run outright** (#736). Derecho scratch filesystems occasionally refuse a
  chunk's netCDF write with ``EACCES``/``EPERM`` for no reproducible
  reason (observed three times across an August 2026 benchmark campaign,
  on different nodes and days); the write is now retried a few times with
  a short backoff before giving up, which would have saved all three runs.
  A permission failure that persists past the retry budget still raises,
  so a genuine permission problem is never masked.

- **The liquid droplet effective-radius law no longer overflows the
  float32 reverse pass for a trace of liquid over a near-floor droplet
  number** (#1130). ``cloud_utils.eff_liquid_droplet_radius`` (the Martin
  et al. 1994 / Lohmann preffl law, shared by the radiation and the
  2-moment microphysics) took the cube root of the quotient
  ``q·ρ / max(N, eps)``; for liquid as small as ~1e-22 kg/kg the combined
  derivative exceeds float32's range even at a droplet number orders of
  magnitude above the 1e-12 m⁻³ floor (``d/dN`` NaN at ``N = 0``, ``-inf``
  just above it). The cube root of the numerator and of the floored
  number are now taken separately — primal-identical to rounding
  (<= 2 ulp f32), finite everywhere. The same quotient-then-cube-root
  pattern, found by sweeping the rest of the cloud microphysics for it,
  is fixed the same way in ``lohmann_2m/precip.py``'s riming collection
  efficiency and ``lohmann_2m/deposition_freezing.py``'s contact-freezing
  droplet radius (the latter also gained a numerical floor on the droplet
  number it previously divided by unguarded); ``cloud_utils.
  eff_ice_crystal_radius`` and the ARG activation closed forms already
  fixed by #1109/#1113 were checked against the same failure and found
  already safe. See the PR for the full per-site verdict table.

- **The float32 dot-precision workaround understands dinosaur 1.5.1.**
  dinosaur 1.5.1 ships ``spherical_harmonic.FAST_TRANSFORM_DOT_ALGORITHM =
  None`` (defer to the float32 default: X6 on GPU, ``HIGHEST`` elsewhere)
  instead of 1.5.0's X3. ``jcm.dycore.dinosaur.dot_precision`` leaves that
  ``None`` alone, because on an affected jaxlib the float32 override already
  resolves the transforms to ``HIGHEST``, and its import-time test now checks
  the algorithm the transforms actually resolve to
  (``effective_transform_dot_algorithm``) rather than the module constant, so
  the fast suite passes against either dinosaur release.

- **A warm-started run (``init=from_state init.file=...``) now always
  records a content digest of its donor state in its provenance** (#937),
  without needing ``JCM_HASH_INPUTS=1``. Previously the donor file was
  recorded like any other boundary input — size + mtime, with a sha256
  only opt-in — which does not survive a copy to another machine and
  cannot tell two donor states apart once it no longer does. The donor
  state is a single file (not a multi-GB boundary-condition set), so
  ``jcm.runners._state_from_file`` now always hashes it
  (``jcm.provenance.record_input(..., force_hash=True)``); every other
  input's hashing stays opt-in. The digest folds into ``run_hash`` through
  the existing input-hashing path, so two runs differing only in their
  initial state now hash differently — a parameter-sweep arm is
  distinguishable from its control even after both run directories are
  copied off the machine that produced them.

- **SPEEDY's top-level relative humidity spike near the poles is fixed**
  (#407) **with a new public diagnostic, not by changing the physics
  input.** ``get_qsat`` (``jcm/physics/clouds/speedy_humidity.py``) is a
  verbatim port of speedy.f90's ``humidity.f90::get_qsat`` (Hatfield,
  Kucharski & Molteni) and, like the reference, floors neither the
  saturation specific humidity nor the ``rh = q / qsat`` ratio. At the
  model's top sigma layers in deep polar night, where temperature can fall
  to ~125-150 K, the ice-Tetens formula's saturation value collapses many
  orders of magnitude faster than the residual specific humidity there, so
  the ratio diverges — measured as high as 1.64e6 (164 million %) on the
  ``speedy-t31`` release-validation year, with 2% of polar top-level
  samples above 150%.

  That ratio, ``physics_data.humidity.rh``, is also a *physics input* —
  ``speedy_vdiff.py``, ``speedy_shortwave.py``'s cloud-top diagnosis (whose
  fixed-sigma interpolation is not confined to any one level on every
  SPEEDY vertical grid) and ``speedy_surface_flux.py`` all read it — so
  capping it in place, even restricted to specific levels, risks changing
  simulated clouds and fluxes on some configuration (caught by two rounds
  of Codex review). A third round then caught that publishing SPEEDY's own
  (sanity-capped) ratio under the name ``relative_humidity`` silently
  redefined an existing cross-package output contract: every other
  composition's ``relative_humidity`` is the water-only Bolton (1980) WMO
  definition ``MoistAirColumnState`` computes (what ``tools/aerocom_cmor.py``
  writes as CMIP ``hur``), documented in ``science/clouds_microphysics.md``
  and ``science/constants.md`` as unchanged by which physics produced it.

  The fix leaves ``humidity.rh`` exactly as the reference computes it and
  adds a ``relative_humidity`` diagnostic computed independently from the
  SAME shared Bolton formula (now factored out as
  :func:`~jcm.physics.diagnostics.moist_air_state.bolton_relative_humidity`)
  on SPEEDY's own pure-sigma pressure — mirroring the ``relative_humidity``
  / ``cover_relative_humidity`` split ECHAM's Sundqvist closure already
  uses for the identical reason, and giving a SPEEDY run's
  ``relative_humidity`` the same physical meaning as an ECHAM run's. That
  formula's own ``es`` floor (designed for exactly this cold, low-pressure
  regime) is what keeps the result bounded, with no SPEEDY-specific cap:
  a full ``speedy-t31`` year's maximum drops from 1.64e6 to 20.1 (2010%,
  8.7 at the top level specifically) — every existing output field,
  including ``humidity.rh`` and ``humidity.qsat`` themselves, is otherwise
  bit-for-bit unchanged; ``relative_humidity`` is the only new field, and
  it is the one to read going forward.

- **SPEEDY's ``radiation.surface_lw_down`` / ``surface_lw_up`` are the fluxes
  through the surface.** They carried SPEEDY's absorbed and emitted parts, each
  ``1 - emisfc`` of the downward flux (about 6.5 W/m²) below the same fields of
  the other backends and of CERES. ``surface_flux.rlds`` / ``rlus`` and the net
  flux are unchanged.

- **M7's clear-sky relative humidity is finite under full cloud cover in
  float32.** ``ham_subm_interface`` caps the cover at ``1 − 1e-10``, which
  rounds to exactly 1 in float32, so an overcast cell divided by zero: a NaN
  that entered the M7 state wherever the cell was also exactly saturated, and
  a NaN derivative in every overcast cell. The cap is now one float32 epsilon
  below 1 in float32; float64 keeps HAM's value bit for bit. Only the float32
  ``m7_jax`` path is affected.

- **An M7 run without a biogenic-OC channel now warns** (#1188). An absent
  ``emis_biogenic_oc`` reads as zero, which until now happened silently. The
  mirror's bundles carry the channel (entry above); the warning catches a
  user-supplied emissions file that lacks it.

- **The AeroCom aerosol diagnostics run on M7.** The ``aerosol`` group's
  N70/N100/PM integrals took MAM4's four modes whatever the population, so an
  M7 run with ``enable_aerocom`` stopped at start with "4 mode widths ... but
  the modal state carries 7 modes". ``echam_physics`` now hands
  ``AerocomDiagnostics`` the JAM core's own spec (``aerosol_spec``).
  ``tools/aerocom_cmor.py`` groups M7's ``oc`` optics into ``od550oa`` /
  ``abs550oa`` beside MAM4's three organic species, where they were dropped
  as unmapped.

- **Missing-input warnings report the run's own forcing.** The build traces
  every term once against an empty forcing to learn the diagnostics' shapes,
  and four checks ran inside that trace: the SOAG warning and the M7
  emission-channel warnings reported channels missing from no file at all,
  and the ``soilw_rel`` notice was logged on every ECHAM run whether or not
  its forcing had the field. Each now runs once, in the term's
  ``validate_forcing``, on the run's own forcing: the emission checks cover a
  run with no emissions file too, and the ``soilw_rel`` notice appears only
  when the forcing's ``soilw_am`` has values to stand in with.

- **A nudged M7 run uses HAM's nudged dust-threshold vector.** The M7 preset
  never declared ``jam_dust_nudged``, so it kept the free-running vector
  (1.05/1.45 at T63) under ``nudging=era5`` where HAM, and the MAM4 preset,
  switch to the nudged one (0.95/1.25). It now follows the run like MAM4's.
  The preset's dust threshold scale is fitted free-running.

- **Parameter-struct fields with no consumer, closing #999.** A repo-wide
  static scan (``jcm/parameter_fields_test.py``) found every ``*Parameters``
  field no non-test code reads by name — a documented, differentiable
  tunable with an exactly-zero gradient, the same defect
  ``ConvectionParameters.cevapcu`` had. Each is now wired to the
  formulation it names or removed:

  - ``VDiffParameters.totte_min`` is the floor on every TKE and θᵥ-variance
    bound (the closure and ``TteTkeVerticalDiffusion.__call__``) in place
    of bare literals; its default is ECHAM's ``ztkemin = 1e-10`` (the TTE-TKE
    closure entry above).
  - ``VDiffParameters.cchar`` sets the water tile's Charnock momentum
    roughness (#1118, above).

See "API changes" below for the fields that were removed instead.

Numerics and internals
^^^^^^^^^^^^^^^^^^^^^^

- **SPEEDY shortwave/longwave radiation uses the same float32-stable
  idioms as the grey two-stream solver** (#571): layer absorptivity/
  emissivity (previously formed as ``1 - exp(-optical_depth)``, which
  cancels for a thin or weakly-absorbing layer) now uses
  ``-expm1(-optical_depth)``, computed from the optical depth directly
  rather than reconstructed from the already-rounded transmissivity.
  Forward values are unchanged to float64 round-off; a dedicated
  float32-vs-float64 test pins the improvement across a thin-to-thick
  optical-depth sweep.
- **The grid-mean-to-in-cloud conversion is one shared function**
  (#615): ``jcm.physics.thermodynamics.grid_mean_to_in_cloud`` (with a new
  ``zero_threshold`` parameter) now backs both the 1M cloud scheme's
  in-cloud values and the radiation interface's
  ``mcica.in_cloud_path``, replacing inline copies of the same division.
  The JW initial-condition humidity profile
  (``jcm.initial_states.injectors``) now shares its saturation-vapour-
  pressure formula with the model's public Bolton relative-humidity
  diagnostic instead of carrying its own copy of the fit's constants.
  No forward values change.
- **A new** ``ModelPredictions.with_primal_times`` **method** (#306) restores
  a jvp/vjp tangent trajectory's timing metadata (``times``, ``time_bounds``,
  ``time_cell_method``) to the paired primal's, so
  ``tangent.with_primal_times(primal).with_context(model).to_xarray()``
  works on a tangent's physical fields (``with_context`` is still required:
  ``jax.jvp``/``jax.linearize`` strip host-side context from both outputs).
  ``Model._run_from_state`` also applies ``jax.lax.stop_gradient`` to these
  fields on the way out, since the model clock is never a quantity the
  physics depends on.

Dependencies
^^^^^^^^^^^^

- The ``m7`` extra depends on ``m7-jax`` by name, as ``cosp`` does on
  ``jax-cosp``, so the jcm wheel stays publishable on PyPI. m7-jax is not on
  PyPI yet, and every build of its release branch reports 0.2.0.dev0, so
  install the validated commit first, then ``pip install jcm[m7]``
  (:doc:`advanced_features` gives both lines).

- **The jax upper bound is gone.** ``requirements.txt`` required
  ``jax<0.11`` because flax 0.12.9 imports a ``jax.experimental.hijax``
  symbol that no jax ≥ 0.11 provides (#853); flax 0.12.10 fixed that, so
  the bound is now ``jax>=0.10`` (less 0.12.1, next entry) with
  ``flax!=0.12.9``, the one pair that cannot import. jcm passes the fast and
  slow suites on jax 0.12.0.1 with flax 0.12.12, and ``t63-echam-rrtmgp``
  runs 20 days clean on an A100, diverging from jax 0.10.2 no faster than a
  1-ppm noise twin. It is also
  about 15 % slower there (8.5–8.8 vs 9.5–10.3 compute s per simulated
  day), so 0.10.2 remains the validated and recommended line; CI, on
  Python 3.11, cannot resolve anything newer either way, and the GPU Docker
  image installs the 0.10 line.

- **jax 0.12.1 is excluded, as a stopgap** (``jax>=0.10,!=0.12.1.*``, which
  also excludes its ``0.12.1.x`` hotfixes). It fails nine fast tests that
  0.12.0 and 0.10.2 pass. Five are controls
  asserting that an unguarded division's reverse pass overflows in float32,
  which 0.12.1's rewritten division derivative no longer does; the guarded
  helpers they check still pass. The other four are float32 tolerances not
  yet diagnosed. The exclusion stays until #1226 resolves them.

- ``requirements.txt`` carries one reason-and-pointer line per pin; the
  history behind each pin lives in these notes and the design docs.

- **jax-rrtmgp 0.8.0 is the floor.** It is the version the release-matrix
  bands are drawn on. jcm's per-column call (one column at a time under
  ``vmap``) runs through 0.8.0's column-minor two-stream solve, which
  jax-rrtmgp tests against its level-minor solve to float32 rounding, so
  results are not bit for bit with 0.7.0; the three JAM members' bands,
  redrawn on it, sit within 0.62 of their 0.7.0 half-widths in every
  variable. (The four other ECHAM members moved further, from the MACv2
  natural aerosol above, which their previous bands predate.) On one A100
  it is no slower: 10.0 against 10.8 s per simulated day for
  ``t63-echam-rrtmgp``, 29.1 against 29.3 for ``t63-echam-jam`` (f32),
  interleaved on one card at jax 0.10.2.

API changes
^^^^^^^^^^^

- **#999 removed ten fields with no consumer** — layout selectors whose
  tile count already comes from array shapes, constants no thermodynamic
  scheme reads from ``SurfaceParameters``, and a band table the shortwave
  path never reads:

  - ``VDiffParameters.nsfc_type``, ``VDiffParameters.itop`` (ECHAM's
    hard-coded ``vdiff.f90`` loop bound, always 1; the vectorized JAX
    solve has no use for it).
  - ``SurfaceParameters.nsfc_type``.
  - ``SurfaceParameters.ml_depth``, ``rho_water``, ``cp_water`` (mixed-layer
    ocean): jcm's ocean surface temperature is a prescribed boundary
    condition, so there is no slab-ocean scheme for these to drive.
  - ``SurfaceParameters.rho_ice``, ``cp_ice``, ``conduct_ice`` (sea ice): the
    prognostic sea-ice surface temperature (under "Bug fixes") reads its own
    ``SeaIceTemperatureParameters`` instead.
  - ``RadiationParameters.sw_band_limits``: the grey scheme's shortwave
    path never reads it (it splits the TOA flux evenly across bands and
    derives its per-band wavelengths from the module-level
    ``constants.SW_BAND_LIMITS`` at import time, before any
    ``RadiationParameters`` exists) — unlike ``lw_band_limits``, which
    genuinely drives the Planck integration and is unaffected.

  Code constructing any of these classes with one of the removed keywords
  (``SurfaceParameters.default(nsfc_type=...)`` etc.) must drop it; every
  other keyword is unaffected.

v3.0.0 (2026-10-12)
-------------------

v3.0 is a deliberate major release. It makes **online interactive aerosol**
(JAM/MAM4) a working configuration end to end, adds the pySES CAM-SE
dynamical-core backend alongside a Dinosaur backend whose tracer transport is
semi-Lagrangian by default, and settles a set of unit, API and output
contracts that were inconsistent in the
2.x line. Several of those corrections change the climate a configuration
produces.

**Read the** :doc:`v2-to-v3 migration guide <v2_to_v3>` **before upgrading.** It carries the before/after
snippets, the checkpoint-compatibility rules, the support matrix and the list
of accepted limitations; this page is the change list.

Breaking changes
^^^^^^^^^^^^^^^^

Every item here requires a change to code, a config, a saved file, or a reader
of the output. :doc:`v2_to_v3` has the migration for each.

One exact Gregorian clock and real monthly output
"""""""""""""""""""""""""""""""""""""""""""""""""

- ``Model(start_time=...)`` replaces ``start_date`` and removes the
  ``calendar`` switch. Runs use exactly one ``total_time`` or absolute
  ``end_time``; a month/year ``run.total_time`` (``12 months``) is resolved
  against ``run.start_time`` into the exact end, while the fixed-duration APIs
  (``save_interval``, ``Model.run``) reject month/year aliases, and silently
  truncated intervals are rejected. The exact datetime and step counter travel with the resumable
  ``RunState`` and schema-2 checkpoints.
- ``wrap_year`` climatologies select by real calendar position: twelve
  monthly records switch at civil month boundaries, including leap years
  (#805), and 365/366-record tables select by nominal month/day. Noleap input
  dates preserve their nominal date components on the Gregorian clock (#449).
  Whether a file repeats annually is declared, never inferred (see the #884
  entry below).
- The chunked CLI streams calendar-month means (#901):
  ``run.monthly_means=true`` writes ``{output_prefix}_monthly_YYYY-MM.nc``
  independent of chunk length, with the pending month persisted and rotated
  with the checkpoint; ``run.save_chunks=false`` drops the per-chunk files.
  ``run=longrun`` and ``run=pyses_year`` now default to a calendar year
  (``12 months``) of daily means in 5-day chunks written only as monthly
  files — previously 365 days of 5-day means in 30-/10-day chunk files.
  A chunk's host work (output conversion, health check, netCDF, monthly
  and checkpoint writes) runs on a background thread while the next chunk
  integrates, and the monthly accumulator works on NumPy buffers in place;
  at T63L47 JAM this recipe runs at the integration's own speed (it was 22%
  slower with the host work in series). A bailing run now stops one chunk
  later; see :doc:`design/chunked_run_io_overlap`.
- ``ModelPredictions.monthly_means()`` reduces bounded interval means by
  real month; save daily means with ``output_averages=True`` first. Observer
  sampling stays independent. Exact shared ``output_time_labels`` replaces
  floating epoch-day conversion for coupled output (#862).
- SPEEDY seasonal phase follows the actual Gregorian year. This changes
  seasonal timing and requires climate validation; empirical local constants
  using 365 days do not define a separate clock. See :ref:`v3-datetime` and
  `issue #876 <https://github.com/climate-analytics-lab/jax-gcm/issues/876>`_
  for migration and release gates.

Checkpoints carry a schema stamp and migrate by field name
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- ``save_checkpoint`` now writes a ``schema_version`` stamp, the ``jcm``
  version and every state array under its pytree name, and
  ``load_checkpoint`` matches those names against the destination model: a
  physics-carry field a newer jcm added is seeded from the freshly
  bootstrapped carry, one it removed is dropped, both logged at INFO, so an
  upgrade that touches a diagnostic struct no longer invalidates a restart
  (#731). A grid, level-count, precision or physics-composition difference is
  still refused, naming the file and the leaf, as is a changed field set under
  a carry slot a term declares prognostic (``PhysicsTerm.prognostic_carry_slots``
  — JAM's cloud-borne aerosol phase, which nothing recomputes). **Breaking:** a checkpoint
  written before this release carries no stamp and is refused, because it does
  not record which unit convention its dycore state uses (#824 changed what a
  stored mass mixing ratio means, and #666 changed what a gridpoint humidity
  means, differently per physics package) — start from a fresh initial state,
  or assert the file's convention explicitly with
  ``load_checkpoint(..., unstamped_scale=..., as_initial_condition=True)`` /
  ``init.unstamped_scale``. Files predating schema 2 can supply initial
  conditions but cannot resume an exact v3 clock.
  The policy, its evidence and the rule for bumping the schema are in
  :doc:`design/checkpoint_compatibility`.

jcm configures no logging; ``Model(log_level=...)`` removed
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- **Breaking:** ``Model(log_level=...)`` is gone. It applied a level to the
  ``jcm`` logger, so building a model reconfigured logging for the whole
  process — resetting a verbosity the host application had chosen. A library
  emits records and leaves handlers and levels to whoever assembles the
  process; jcm now does only that. Code passing the argument raises
  ``TypeError`` and should set the level itself instead::

      logging.getLogger("jcm").setLevel(logging.CRITICAL)

- ``import jcm`` no longer calls ``logging.basicConfig``, so it installs no
  handler or format on your root logger. Warnings still reach an unconfigured
  program through Python's last-resort handler (WARNING and above, on stderr);
  to see INFO, configure logging as you would for any library. This never
  affected ``python -m jcm.main``, whose handlers come from Hydra's
  ``job_logging`` regardless.
- An application that silences logging now gets silence — jcm will not
  override it, which it previously did by design (#735). Findings that must
  survive a quiet application are recorded in the run's provenance instead,
  or raised as Python warnings rather than log records: the
  parameters-changed-after-compilation case #735 was about is a
  ``UserWarning`` and the ``live_parameters_differ_from_compiled`` provenance
  key.
- **A default CLI run prints less.** ``run.log_level`` (default ``WARNING``)
  now actually takes effect: previously it was applied only by
  ``Model.__init__``, so it did nothing at all in ``run.mode=prescribed`` and
  ``run.mode=scm``, nothing before the model was built in ``full``, and
  nothing for the four modules that logged to the root logger directly.
  Messages that used to appear regardless — the resolved ``ozone_file=auto``
  product, the JAX compilation-cache directory, the ERA5 store, the SCM
  column resolution — are INFO and now obey it. Use ``run.log_level=INFO``
  to restore them. It also now accepts a numeric level, and refuses an
  unrecognised one rather than silently running at ``WARNING``.
- ``SingleColumnModel`` column selection is fixed on both axes. A westward
  ``run.column.lon_deg`` (``-120`` for 120W) selected a column up to 180
  degrees away, because longitude was matched on the number line rather than
  the circle; requests near the 0/360 seam and above 360 were wrong too. A
  ``lat_deg`` outside [-90, 90] was silently clamped to the polar-most row
  and now raises, as does a non-finite coordinate. A ``lon_deg`` already in
  [0, 360) is unaffected **unless its nearest cell lies across the 0/360
  seam** — a request within half a cell of 360 used to fall back to the
  axis's last centre and now correctly wraps to its first, so such a run
  selects a different column than it did before.
- **Breaking:** a single-column request the state file does not cover is
  refused (#818). A regional or single-column file used to run its nearest
  column however far away (``lat_deg=90`` ran the 80°N row of a
  ``lat = 20..80`` file; a single-column file ran its one column for any
  request); ``select_column`` now raises, naming the request, the file's
  coverage and the distance to the nearest column. Coverage is the axis span
  extended by half a grid cell at each end, with longitude periodic only when
  the file's longitudes close the circle, a latitude end within one row
  spacing of its pole reaching the pole, and a length-1 axis covering only its
  own coordinate. Global files — what jcm writes — are unaffected. See
  :ref:`v3-scm-coverage`.

One trajectory conversion for every backend
"""""""""""""""""""""""""""""""""""""""""""

- ``DinosaurDycore.to_xarray`` converts a real run (#951): it failed on the
  nested physics diagnostics every run returns (``_prev_step``,
  ``water_positivity_correction``) and rewrote the exact ``datetime64``
  labels into an elapsed axis. It is now where the dinosaur trajectory
  conversion lives, ``ModelPredictions.to_xarray()`` delegates to the
  attached dycore for every backend, and the labels are kept as given; a
  numeric axis raises ``TypeError``.
- The physics names its own diagnostics, once, for every model trajectory
  output (``ModelPredictions.to_xarray()``, the chunked CLI's files and each
  backend's ``DynamicalCore.to_xarray``):
  ``jcm.predictions.physics_output_fields`` (the physics'
  ``data_struct_to_dict``) is used by the dinosaur and pySES conversions
  alike, and a trajectory fetched to the host with ``jax.device_get`` now
  writes the same variables (host arrays were dropped). The
  ``run.mode=prescribed`` output keeps its own minimal ``diag.*`` layout. **Breaking for protocol implementers:**
  ``DynamicalCore.to_xarray`` takes a keyword-only ``physics``, and a dycore
  carries the ``output_physics`` a ``Model`` binds to it at construction, so
  a direct ``model.dycore.to_xarray(...)`` names the variables the model's
  output does; a call with diagnostics and no physics to name them raises.
- **pySES output names physics diagnostics as the dinosaur output does.**
  It used to take each leaf's pytree path, which named SPEEDY's typed
  structs by position (``_condensation.0``, ``_shortwave_rad.10``) and wrote
  the ``_prev_step`` carry plumbing; it now writes ``condensation.dqlsc`` and
  the rest of the dinosaur names, drops what the dinosaur output drops
  (``_prev_step``, per-term withheld fields), applies per-term output renames,
  and splits multi-channel fields per channel. See :ref:`v3-dycore-to-xarray`.

Specific humidity has one kg/kg contract
""""""""""""""""""""""""""""""""""""""""

- **Breaking for direct SPEEDY-state and output consumers:**
  ``PhysicsState.specific_humidity`` is now kg/kg for every dycore and physics
  package, and ``PhysicsTendency.specific_humidity`` is kg/kg/s. Dinosaur stores
  that dimensionless mass fraction directly so its hybrid moist dynamics sees
  the physical humidity; pySES/ECHAM and raw ERA5 inputs are unchanged. The
  translated SPEEDY routines still calculate internally in g/kg behind a
  centralized adapter. Serialized ``specific_humidity`` now contains kg/kg
  and advertises the equivalent CF unit ``kg kg-1``. Remove any ``* 1000``
  conversion previously applied when
  constructing a nudging target, and divide old saved g/kg humidity values by
  1000 before supplying them as a new ``PhysicsState`` (#666).
- **Migration, both production resume paths.** A ``run.checkpoint_path``
  msgpack checkpoint stores the dycore-native humidity, which was
  physical/1000 before this release; resuming one without conversion gives a
  1000x too dry atmosphere with no error. An ``init=from_state`` netCDF stores
  g/kg, so reading it as kg/kg gives a 1000x too wet one. The ``units``
  attribute does not distinguish the two — output written since the CF
  metadata pass already advertises ``kg kg-1`` on g/kg values — but the
  magnitude does: a near-surface ``specific_humidity`` above 0.1 is g/kg, and
  is impossible in kg/kg.

``relative_humidity`` has one definition
""""""""""""""""""""""""""""""""""""""""

- **Breaking for readers of** ``relative_humidity`` **from ECHAM runs:** the
  saved field is now always ``MoistAirColumnState``'s water-saturation RH
  (``e/e_s,w``, WMO; what ``tools/aerocom_cmor.py`` writes as ``hur``) and
  carries CF ``standard_name = relative_humidity``. Previously the Sundqvist
  cloud-cover term overwrote it with its own ``q/q_s``, whose ``q_s`` switches
  to ice saturation where a cold cell holds cloud ice — up to ~25 % higher in
  icy cold cells, and discontinuous across the ice threshold. That closure
  humidity is now published separately as ``cover_relative_humidity``
  (#615).

``ChemistryData`` uses ppmv consistently
""""""""""""""""""""""""""""""""""""""""

- **Breaking for direct simple-chemistry callers:** ``ChemistryData``,
  ``ChemistryState``, ``ChemistryTendencies`` and ``ChemistryParameters`` now
  consistently use ppmv (and ppmv s⁻¹ for rates). The old documentation said
  ppbv even though ECHAM boundary conditions supplied ppmv and radiation
  treated the values as ppmv. Divide caller-provided values that followed the
  old ppbv documentation by 1000. Existing callers that supplied the actual
  ECHAM/RRTMGP ppmv convention are unchanged. Field-specific
  ``ozone_mole_fraction()`` / ``methane_mole_fraction()`` helpers make the
  conversion to gas-optics mol/mol explicit (#749).
- **Breaking for direct callers:** ``ChemistryParameters.ozone_stratosphere_coeff``
  is removed. The analytic ozone profile never read it, so it had an exactly
  zero gradient; drop it from any constructor call (#799).

Delegated timesteps have one effective value
""""""""""""""""""""""""""""""""""""""""""""

- Runner and profiling paths now resolve an explicit ``run.time_step`` in
  minutes or, when it is ``null``, adopt the built model/dycore timestep.
  A pySES configuration owns its timestep in ``dycore.dt_seconds``: on that
  Hydra path an explicit ``run.time_step`` is ignored with a warning rather
  than forwarded, so it cannot veto the group that owns the step (the Python
  API is the strict door — ``Model(dycore=..., time_step=...)`` raises on a
  disagreement). Prescribed-state runs, single-column runs, chunk budget
  tolerances
  and term profiles therefore use the same number of seconds as the model
  instead of raising on ``None``, silently falling back to 900 seconds, or
  reporting against a conflicting config value (#801).

Packaged config-tree contract; the ``experiment`` group is renamed
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- ``jcm/config`` **is now a documented public, packaged Hydra config tree**
  (#757). A downstream Hydra app reaches every jcm group through
  ``hydra.searchpath: [pkg://jcm.config]`` and can re-root a whole validated
  configuration under one of its own nodes with ``+configuration@<node>=<name>``.
  ``jcm/config/__init__.py`` was added so Hydra's ``pkg://`` provider reports the
  tree as available (a namespace-package ``jcm.config`` was read but flagged
  "not available"). The public group names, the load-bearing
  ``# @package _global_`` header plus absolute-override recipe style, and the
  rename policy are documented in :doc:`design/packaged_config_tree`. There is
  deliberately
  **no** back-compatibility alias group — the contract plus a release note plus
  a lockstep downstream update is the policy.
- **Breaking for searchpath users:** the ``experiment`` config group was
  renamed to ``configuration`` (the word "experiment" already means a *realized
  simulation* elsewhere in the project). The CLI is now ``+configuration=<name>``
  and the Python door is ``jcm.configurations`` (was ``jcm.experiments``). A
  downstream app composing jcm through ``pkg://jcm.config`` must change
  ``+experiment@<node>=<name>`` to ``+configuration@<node>=<name>``; JAX-ESM in
  particular composes ``+experiment@atmosphere=<name>`` and must update in the
  same release cycle.

The ECHAM factory composes RRTMGP; ``radiation_scheme="grey"`` is rejected
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- ``echam_physics()`` defaults to ``radiation_scheme="rrtmgp"`` and accepts
  exactly ``"rrtmgp"`` and ``"emulated"`` (the neural-network emulator of
  RRTMGP, the fast option) or a radiation ``PhysicsTerm`` instance (#918).
  **Breaking:** ``radiation_scheme="grey"`` raises ``ValueError``, and a bare
  ``echam_physics()`` — which used to compose the grey two-stream — now runs
  RRTMGP, silently changing the climate and cost of an unchanged script. The
  grey two-stream is an idealized scheme (like Betts-Miller convection) with no
  ECHAM reference and no validation in an ECHAM composition; it remains
  available as a scheme, composed explicitly with
  ``echam_physics(radiation_scheme=GreyTwoStreamRadiation())``. The
  factory-built Hydra presets reject ``physics.radiation_scheme=grey`` with the
  same message. A radiation term instance now drives the rest of the
  composition with its own parameters (the JAM optics cadence follows its
  ``radiation_interval``), and ``radiation=`` alongside an instance is
  rejected. Cheap tests compose the idealized stack through
  ``jcm.physics.echam.testing.idealized_echam_physics``. The package gradient
  harnesses, the ECHAM regression reference and the single-column JAM release
  check run RRTMGP. See :ref:`v3-echam-radiation`.

Forcing time alignment is declared, never inferred
""""""""""""""""""""""""""""""""""""""""""""""""""

- **``align: auto`` no longer guesses from a file's time axis** (#884). v2
  treated any file spanning at most ~one year as a climatology and replayed it
  every model year, so a one-year *transient* archive (a year of monthly SST,
  ozone, emissions or fluxes) was silently recycled. Now ``auto`` resolves
  only a data-mirror or packaged product, from the ``alignment`` the mirror
  manifest records (``climatology`` → ``wrap_year``, ``transient`` →
  ``by_date``; ``by_date_interp`` for transient ozone). **For any other file
  ``auto`` raises**, naming the knob to set. One rule covers every
  time-resolved input on both backends: ``forcing.align`` (SST/sea-ice file),
  the new ``forcing.ozone_align`` / ``forcing.emissions_align`` (a scalar, or
  one mode per ``emissions_file`` product) / ``forcing.oxidants_align``,
  ``forcing.prescribed_surface_flux.align``, and the Python readers'
  ``align_mode`` (``ForcingData.from_dataset`` has no file identity, so its
  ``auto`` always raises). **Fix:** declare the file's kind, e.g.
  ``forcing.align=wrap_year`` for a climatology or ``forcing.align=by_date``
  for dated samples. Every shipped configuration and the ``amip`` / ``era5``
  presets resolve unchanged. See :doc:`v2_to_v3`.
- **Every dated input must cover the run, or declare a hold** (#900). v2
  clamped a ``by_date`` / ``by_date_interp`` input to its first or last sample
  outside its time axis, and a ``{year}`` range past a product's
  ``available_years`` to the edge-year file, with no warning, so a transient
  run past its SST, ozone, emission or oxidant archive silently reused the
  last record. Each dated input now declares its out-of-range policy next to
  its alignment: ``forcing.persist`` / ``ozone_persist`` /
  ``emissions_persist`` / ``oxidants_persist`` / ``macv2_persist`` /
  ``prescribed_surface_flux.persist`` (and ``persist=`` on the Python
  readers and ``ForcingData.from_bundles``). The default ``strict`` checks
  every dated leaf against the run window at every entry point (the CLI with
  the configured window right after assembly, before compilation; ``Model.run``
  / ``resume`` / ``PrescribedStateModel.run`` with their exact windows), and
  rejects out-of-coverage ``forcing.years`` before fetching. ``hold`` holds the
  edge samples deliberately, warns once, and records the policy in the output
  provenance (``jcm_prov_dated_input_persistence``). ``forcing=era5`` declares
  ``ozone_persist: hold`` for its 2023–24 years. The MACv2-SP ``year_weight``
  axis now ends at the file's last real year instead of forward-filling the
  fill years. **Fix:** a transient run past its archive adds
  ``forcing.<input>_persist=hold`` (or covers the run with data). See
  :ref:`v3-persist`.

MACv2-SP removed from JAM; namespaced aerosol output
""""""""""""""""""""""""""""""""""""""""""""""""""""

- **MACv2-SP and JAM are now mutually exclusive aerosol sources** (#640).
  ``echam_physics(aerosol_module="jam")`` no longer also composes MACv2-SP
  (which was a stopgap for the shared ``aerosol`` optics/Twomey diagnostic
  before JAM had its own coupling). JAM now owns the ``aerosol`` slot through a
  minimal ``AerosolCarrySeeder`` and supplies the direct effect via
  ``JamOpticsTerm`` — including the grey two-stream scheme's broadband 550 nm
  profile fields, so grey+JAM keeps a direct effect. With ``jam_optics=False``
  the aerosol is radiatively passive (all-zero optics), a clean A/B control.
  MACv2-SP is unchanged for ``aerosol_module="macv2sp"``.
- **Activation fallback.** In the JAM path the 2M scheme falls back, where
  ARG's ``activated_cdnc`` is empty, to its own ECHAM-HAM minimum-CDNC floor
  (``cdnc_min_fixed`` = 40 cm⁻³, or the dynamic max-radius floor; #674) rather
  than the MACv2-SP SPA floor. The SPA floor remains the ``macv2sp`` + 2M path's
  Twomey link.
- **Breaking: aerosol output variables are renamed into explicit namespaces.**
  MACv2-SP's ``aerosol.*`` output moves to ``macsp.*`` with CF/AeroCom names
  where they exist (``aerosol.aod_total`` → ``macsp.od550aer``); JAM's column
  optics publish under ``jam_optics.*`` (``jam_optics.aod_550`` is the
  band-centre-approx column AOD, distinct from the Mie-based ``od550aer`` of the
  ``aerocom_optics`` pass). The top-level ``aerosol_optical_depth`` key — which
  collided with the unrelated per-band ``RadiationInput`` field — is **removed**;
  its value lives on as ``jam_optics.aod_550``. The internal ``aerosol`` struct
  that radiation and the microphysics read by attribute is unchanged; only the
  output keys move. ``tools/aerocom_cmor.py`` and
  ``tools/release_validation/health.py`` are updated for the new names.

One vertical direction in the output, and CF metadata
"""""""""""""""""""""""""""""""""""""""""""""""""""""

- **Breaking: interface variables are now written surface-first**, the same
  direction as the full-level fields (#710). Previously an output file ran its
  two vertical dimensions in *opposite* directions — ``level`` (mid-levels)
  surface-first, ``level_i`` (interfaces) TOA-first — with nothing in the file
  to say so. Every natural pairing of the two was therefore silently upside
  down: a heating rate computed from the saved radiative fluxes and compared
  against the saved temperature, or a tracer burden mass-weighted with
  ``diff(pressure_half)``, came out vertically reversed with a plausible
  magnitude and no error.
- **Anything reading** ``pressure_half``, ``height_half`` or the radiative
  fluxes (``radiation.lw_flux_up`` and friends) **gets the opposite order to
  before.** Code that compensated for the old mismatch must drop that
  compensation. There is no read-time shim: ``tools/jam_burden_report.py``
  used to detect the disagreement and flip Δp, and no longer does.
- **Old files are not converted and are not supported.** A pre-release
  trajectory is identifiable by ``level_i`` being a bare integer index with no
  attributes; a current one carries descending nominal sigma plus
  ``positive = "down"``. Re-run rather than re-read.
- ``level_interface`` **is gone**: the pyses backend now names its interface
  axis ``level_i``, matching the dinosaur backend, so a reader needs one name
  rather than two.
- **The file is now self-describing.** Both vertical axes are real coordinate
  variables holding nominal sigma (``a/p0 + b``) with CF ``standard_name``,
  ``units``, ``axis`` and ``positive``; the hybrid ``(a, b)`` tables travel
  with the file as the ``hybrid_a_full`` / ``hybrid_b_full`` /
  ``hybrid_a_half`` / ``hybrid_b_half`` coordinates so ``p = a + b·p_s`` is
  reproducible from the file alone, and CF ``formula_terms`` names them.
  ``lat``/``lon``/``time`` and the pressure, height and core prognostic
  variables gain standard names and units. Files are stamped
  ``Conventions = CF-1.11``.
- Observer profile curtains follow the same convention (their ``level`` axis
  was top-first with no coordinate values), and ``jcm.cf_metadata`` is now the
  single place any backend converts the physics-internal frame to the file
  frame. See ``docs/source/design/output_vertical_conventions.md``.
- **New diagnostic** ``pressure_thickness`` **[Pa]** — the per-layer Δp on the
  ``level`` axis, written by the ECHAM physics stacks. Mass-weight a ``level``
  field with ``(field * pressure_thickness / g).sum('level')`` instead of
  reconstructing Δp from ``pressure_half``, which invites the interface/
  mid-level alignment trap (a documented burden example silently evaluated to
  ``0.0``). Present wherever the moist-air prepare term runs; SPEEDY output
  does not carry it.
- **Reading states back is orientation-aware** (#741):
  ``jcm.utils.load_states_from_xarray`` detects a surface-first file from its
  ``level`` coordinate values and always returns the top-first physics frame —
  previously a trajectory file loaded through it came back vertically
  inverted. ``PrescribedStateModel`` output joins the file convention too
  (#739): its ``level`` axis was top-first under the same dim name every other
  product now guarantees is surface-first.
- **Physics diagnostics can carry their own CF metadata** (#740): a
  ``PhysicsTerm`` declares ``output_attrs`` (units, ``standard_name``,
  ``long_name``) for the output keys it provides, next to the code that
  computes them. The radiation flux and heating-rate set, the cloud
  diagnostics and the convection diagnostics now reach the file with units
  and CF standard names instead of empty attributes.

SPEEDY output flattening, hyperdiffusion coverage, and backlog fixes
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- **The CLI runs SPEEDY on SPEEDY's own sigma table.** ``grid=speedy_t31_l8``
  (the default grid, and the ``speedy-t31`` configuration) declares
  ``vertical: speedy``, a grid family that builds the Fortran model's hand-set
  8-layer table (half levels 0, 0.05, 0.14, 0.26, 0.42, 0.6, 0.77, 0.9, 1),
  the levels the physics is tuned on and the Python API's
  ``get_speedy_coords`` has always built. The CLI's ``sigma`` family is
  equidistant, and every CLI SPEEDY run had used it: until #1007 the physics
  took its vertical metrics from the native table while the dynamics ran on
  the equidistant grid (the water-budget leak #1007 closed), and with the
  metrics taken from the model grid SPEEDY on equidistant layers is a
  different, untuned model — net TOA flux −11 W/m² against the ±10 release
  gate, cloud cover 0.64, precipitation 3.06 mm/day in a T31L8 year, where
  the table gives +4.9, 0.59 and 2.80 and passes every gate. **Changes
  results** for every CLI SPEEDY run and for the ``speedy-t31`` matrix
  member; ``sigma`` stays the family of ``held_suarez_t31_l8``. See
  :doc:`design/speedy_variable_levels`.
- **SPEEDY surface fluxes are published as flat 2D maps** (#645, #328,
  #390). ``ustr``, ``vstr``, ``shf``, ``evap`` and ``rlus`` carried land,
  sea and area-weighted values in a trailing channel axis, so output files
  held ``surface_flux.shf.0/.1/.2``. Only the weighted grid mean ever
  reached the atmosphere, and ``hfluxn`` had no channel for it at all —
  ``hfluxn[:, :, 2]`` clamped to the sea value instead of raising, which a
  coupled run consumed as its grid-mean heat flux. Each of these is now a
  single 2D variable holding the grid mean: ``surface_flux.shf.2``
  **becomes** ``surface_flux.shf``, and the per-surface ``.0``/``.1``
  variables are gone. ``hfluxn`` gains the grid mean it never had. The
  merged values themselves are unchanged.

  A coupled surface model that was reading per-tile heat fluxes out of
  ``hfluxn``'s channels now needs them from its own land/ocean components
  rather than from the atmosphere's diagnostics.

  **Existing SPEEDY checkpoints will not load**, including the ``t31_l8``
  init state on the data mirror — the diagnostic struct changed shape.
  ``load_checkpoint`` now names the file and the reason instead of
  surfacing a bare leaf-count error. Regenerate the state, or pin the
  previous release.
- **Every SPEEDY output variable carries units and a description** (#390).
  The SPEEDY units table never reached output at all: the composable
  physics container defined no table, so all 67 variables shipped bare.
  Terms now declare their own table and the container gathers them, with
  a test that fails if a new diagnostic arrives without a row.
- **ECHAM hyperdiffusion now covers every hybrid grid, including L95**
  (#579). ``diffusion.kind=auto`` matched on ``layers == 47``, so the L95
  middle-atmosphere grids — which exist precisely to resolve the
  stratosphere — silently fell back to SPEEDY's uniform del² profile, and
  pinning an L47 profile on them failed with an opaque broadcast error.
  The ECHAM6.3 ``mo_hdiff.f90::sudif`` tables are now ported in full
  (T31L47, T63L47, **T63L95**, T127L95, T255L95) and the ``setdyn.f90``
  ``dampth`` timescales with them, selected per ``(truncation, layers)``.
  Truncations ECHAM does not tabulate borrow the nearest tabulated
  profile in log space and interpolate ``dampth`` along ECHAM's own
  slope. A hybrid grid that still finds no profile now warns instead of
  falling back silently, and a length-mismatched pin is rejected at build
  time with a message naming the config key and the grid.

  **This changes results on T85L47.** Its base timescale was a hard-coded
  3 h that did not sit on ECHAM's own T63→T127 slope; it is now derived
  as 3.63 h, so damping is slightly weaker. T63L47 — the tuned and
  validated target — is bit-identical, as is every SPEEDY and
  Held-Suarez configuration. T106/T119 at both level counts, and all L95
  grids, move from the SPEEDY uniform profile to their ECHAM profile.
- **Run provenance recorded in every output file** (#591): netCDF global
  attributes (``jcm_prov_*``) carry the git SHA/branch/dirty state of
  every imported editable library, precision flags and devices, the
  resolved boundary files actually opened (size+mtime; content sha256
  with ``JCM_HASH_INPUTS=1``), whether ozone was prescribed or analytic,
  and a single 12-hex run hash for at-a-glance "same setup" checks. A
  ``<output>.nc.provenance.json`` sidecar holds the fully composed
  Hydra config, and one log line at startup summarises SHAs / precision
  / ozone source.
- **Betts-Miller default shallow flavor is now** ``SHALLOWER`` (was
  Isca's nominal ``SIMP``, which zeroes the shallow branch and is always
  overridden in practice — #524). Runs using the default Betts-Miller
  configuration will now do non-precipitating shallow adjustment. The
  flip exposed and fixes a latent NaN reverse-mode gradient in the
  ``SHALLOWER`` boundary-layer division (masked-branch 0/0, the #558
  pattern), previously hidden by the ``SIMP`` default.
- Surface albedo/emissivity per surface type are differentiable
  parameters (``SurfaceOpticsParameters``, #347); defaults unchanged.
- ``TerrainData.from_file`` ignores SSO fields at a different resolution
  than the model grid (deriving them instead) rather than crashing later
  in physics (#578).
- The conservative regridder accepts rectilinear sources (1-D lon/lat
  axes + 2-D area, #533) and remaps them with the exact-overlap first-order
  conservative operator (CDO ``remapcon``'s scheme), exact at any resolution
  ratio; unstructured sources keep nearest-cell binning, but a target cell no
  source centre reaches takes the nearest source value instead of zero.
- **JAX persistent compilation cache on by default** (#592):
  ``$SCRATCH/jcm-jax-cache`` (else ``~/.cache/jcm/jax``), relocatable
  via ``JCM_CACHE_DIR``, disable with ``JCM_CACHE_DIR=off``. Entries
  are keyed on the compiled HLO, so code edits miss rather than
  wrongly hit; reruns of an already-compiled configuration skip the
  multi-minute compile entirely.
- SPEEDY outputs no longer carry the unexplained ``wvi_id`` /
  ``hsg_level`` dimensions (#391); channelized ``units_table.csv``
  entries now say what each channel is (#238); ``Model`` has a
  ``__repr__`` (#322); the JAX-gotchas guide is part of the Sphinx docs
  (#157).
- **A failed checkpoint save leaves the run resumable** (#1006). The chunked
  loop writes the new checkpoint beside the old one and renames it over
  ``run.checkpoint_path``, keeping the old as ``.prev`` only once the new is
  whole; a resume falls back to ``.prev`` (with a warning) when the live file
  is missing or undecodable. **Behaviour change:** a run with
  ``run.checkpoint_path`` that finds nothing to resume but finds its own chunk
  files, archives or checkpoint remnants in the directory now raises instead of
  re-initialising over them; restore a checkpoint or use an empty directory
  (:doc:`design/checkpoint_compatibility`).


New capabilities
^^^^^^^^^^^^^^^^

Headline capabilities of the 3.0 line, then the individual mechanisms.

Interactive aerosol (JAM)
"""""""""""""""""""""""""

- **End-to-end online aerosol.** Prescribed CEDS/biomass emissions plus
  interactive sea salt (Gong 2003), Tegen/HAMMOZ dust and DMS; the MAM4-JAX
  modal microphysics core (``pip install jcm[mam4]``); gas-phase and aqueous
  sulfur chemistry; ARG droplet activation; heterogeneous ice nucleation on
  dust and BC; dry deposition, sedimentation, and in-cloud and below-cloud wet
  scavenging keyed to the two-moment scheme's process-time ledger.
- **Dust emission** follows Tegen et al. (2002) as HAM2 configures it
  (``ndust = 4``), with the saltation threshold gated on relative soil
  wetness: ``forcing.soilw_rel`` carries soil water as a fraction of each
  cell's own field capacity (ERA5 ``swvl1`` over the HTESSEL capacity of its
  soil type), the quantity ECHAM's ``ws/wsmx > 0.99`` cut-off is defined
  against. The channel is optional — a forcing file without it leaves the
  cut-off inert and says so in the log — and the mirror's surface bundles
  carry it (#787). Because the flux lives in the far tail of the 10 m wind
  distribution, HAM's threshold vector is scaled for jcm's own winds by a
  single global multiplier, ``NDUSCALE_JCM_T63_SCALE`` (per run,
  ``physics.jam_dust_nduscale_scale``), set to **0.485** at T63 (set on the
  annual AeroCom dust burden by the aerosol retune, below, with the T63
  cloud-cover set in place); the
  regional ratios stay HAM's, and T106 and ne30 take the Fortran's uniform
  default since their inputs are interpolated from T63. A full
  ``echam-jam-t63-l47`` year emits 2270 Tg/yr of D < 10 µm dust, 3.5 times
  the 642 Tg/yr that the parent model's published budget becomes once
  converted to this window and above the AeroCom medians (1640; 1123
  in the 15-model dust intercomparison); the annual
  budget is a release-validation gate on any T63 run of 300 days or more
  (``DUST_EMISSION_TG_PER_YR``, 400-2600 Tg/yr; the calibrated year is 13 %
  below the upper edge) (#808).
- **The release configuration is the T63 cloud-cover set and two aerosol scales
  calibrated with it** (#682). The scales are the Gong sea-salt source, **2.57**
  (``physics.seasalt.scale``, from 1), and the dust threshold multiplier,
  **0.485** (``physics.jam_dust_nduscale_scale``, from 0.5). They come from a
  20-arm Gaussian-process sweep over exactly these two (30-day January and
  July windows) with the cover set of *The cloud-cover defaults at T63 are
  calibrated*, below, held fixed, on the tree whose cloud-borne aerosol store
  holds aerosol in liquid cloud only (*JAM cloud-borne aerosol in ice cloud
  follows ECHAM-HAM*, below), from states spun up on it. The sweep's loss
  (cloud radiative effects, cloud cover, precipitation, liquid water path and
  the ESA-CCI total and dust AOD, each against its inter-annual spread) sets
  neither scale: its minimum has dust nearly off (the January dust terms are a
  few dust events) and is flat in the sea-salt scale, so both are set on the
  AeroCom burdens the sweep monitors, as annual means. The fitted sea-salt
  burden crosses 14.7 mg/m² at 2.57. The fitted dust burden crosses 37.6 mg/m²
  at 0.522 on the two windows, which sample the dusty seasons, so 365-day
  years bracket the annual value (27.3 mg/m² at 0.522, 43.8 at 0.465) and put
  37.6 at 0.483; the year at 0.485 confirms it. Earlier fits had put the
  scales at 0.379095663 and 2 on ECHAM's cover parameters, and at 0.344 and 4
  on the cover set with the earlier store: the cover set's larger cloud
  fraction raises wet removal, and the store and the circulation changed the
  dust climate under the scales (at 0.344 and 4 the shipped tree's dust burden
  is 94 mg/m² over the last 195 days), so the scales are fitted on the tree
  that ships. The 365-day T63 L47 year of the release configuration: dust
  burden 36.2 mg/m² annual (AeroCom mean 37.6; 29.9 over the health
  statistics' window, the last 195 days, which excludes the spring dust
  season), dust AOD 0.0198 (observed 0.0213), sea-salt burden 14.5 / 15.0
  (14.7), sulphate 4.0 mg SO4/m² on the ion basis (band 1.95-5.85), total AOD
  0.096 (0.145), dust lifetime 3.0 d (4.1), sea-salt lifetime 0.36 d (0.48),
  and a dust emission of 2270 Tg/yr, inside the 400-2600 Tg/yr release band
  on the annual budget (the year at 0.465 emits 2715, above it, which is why
  the burden is matched as an annual mean; :doc:`design/jam_aerosol_retune`
  records all four years). The cloud and radiation fields, which the two
  scales do not move, are: net TOA +7.1 W/m² annual (+5.8 on the gate; CERES
  +1.0), cover 0.51 on the offline overlap and 0.67 as the radiation sees it
  (the ``cloud_cover`` gate passes), reflected SW 95.1 W/m² (observed 99.0),
  LW CRE 26.9 (27.9), SW CRE -43.8 (-45.7), liquid water path 43 g/m² (36),
  precipitation 2.37 mm/day (3.07). The POA drift is -0.0032 /day on the
  whole-year fit with the annual harmonic (limit 0.003) at every setting of
  the two scales on this tree, and the dust drift reads the first month's
  spin-up from the dust-free January state. On the 2M host
  the cover set takes the TOA bias from +9.8 to +5.6 W/m² and passes the same
  gate (0.51). The year's results are tabulated in
  :doc:`design/jam_aerosol_retune`. The DMS, wet-removal,
  convection and microphysics defaults are unchanged: the 1M and 2M levers
  were swept as well: the 2M's optimum
  sat on the lower edge of four of its five levers, the 1M's best arm took
  `cprcon` to the edge of its range, and both bought cloud radiative effect
  with liquid water path. What the calibration cannot fix is
  structural and is listed under *Known limitations*; the design page records
  the targets, the stages and the evidence.
- **Aerosol direct radiative effect from the modal population**: per-band Mie
  optics integrated over each mode's lognormal size distribution and fed to
  RRTMGP, with a broadband 550 nm path so the grey two-stream scheme keeps a
  direct effect. ``jam_optics=False`` makes the aerosol radiatively passive,
  which is a clean A/B control rather than a disabled feature.
- **JAM is composed through** ``physics=echam-jam*``, which is factory-built
  (``builder: echam_physics``) because the aerosol chain splits around the
  cloud term. It requires the two-moment cloud scheme; JAM with the one-moment
  scheme is rejected at compose time.

Dynamical cores and grids
"""""""""""""""""""""""""

- **New pySES CAM-SE backend** (:class:`jcm.dycore.pyses.PysesCamSEDycore`,
  ``pip install jcm[pyses]``): spectral elements on the cubed sphere, float64
  dynamics driving float32 column physics, coupled through a pg2
  finite-volume physics grid, with multi-GPU element sharding and a
  frontogenesis physics-fields provider. Selected from Hydra with
  ``dycore=pyses_ne30l{47,95}`` or the ``+configuration=ma-ne30-l{47,95}``
  presets. See :doc:`design/pyses_cam_se_dycore`.
- ``physics=speedy`` runs on the pySES backend (#797). Under pySES's
  float64-dynamics / float32-physics split the forcing and SPEEDY's cached
  vertical tables stay float64, so the ``lax.cond`` branches that recompute
  from them (the shortwave cloud and flux caches, the near-surface humidity
  blend) came out float64 against a float32 pass-through branch and the
  first physics step raised a ``TypeError``. The recomputed branches are
  pinned to their operand's dtypes (``jcm.utils.cast_like``), and the scatters
  that write those float64 values into float32 fields (lowest-level surface
  tendencies, longwave boundary temperatures, shortwave fluxes, large-scale
  condensation) cast explicitly, which JAX deprecates doing implicitly. Both
  are no-ops in an all-float32 or all-float64 run.
- **Semi-Lagrangian is the Dinosaur backend's default tracer transport.**
  Every extra tracer rides nodally with a Bermejo-Staniforth quasi-monotone
  limiter, so aerosol non-negativity is structural in transport rather than
  imposed afterwards. The top-level ``+advection`` switch is gone;
  ``dycore.advection`` (default ``null`` = the physics decides) selects the
  scheme; tracer-carrying physics defaults to semi-Lagrangian (an explicit
  Eulerian with tracers warns). Tracer-free
  SPEEDY declares the Eulerian core it was formulated on, so SPEEDY runs keep
  2.x transport and CPU speed (semi-Lagrangian cost ~4x the SPEEDY step on
  CPU) — see :doc:`design/dinosaur_transport_selection`. ``diffusion.tracer_positivity`` survives, defaulting to ``auto``
  (on for JAM), but only as a mass-conserving hole-filler at the
  dynamics-to-physics boundary — see
  :doc:`design/dinosaur_sl_jam_configuration`.
- **ECHAM6 middle-atmosphere L95 vertical table** (lid ~0.01 hPa) with
  T63/T106/T119 grid presets and matching ECHAM hyperdiffusion profiles, plus
  an ``ne30`` L95 dycore preset.
- **The Hydra** ``dycore`` **group selects the backend**, dispatched by
  ``jcm.runners.build_model``; a whole pySES run is one command.
- **ECHAM T127 and T255 grids** — *supported, not validated*.
  ``get_coords(spectral_truncation=127|255)`` builds ECHAM's own 384×192 /
  768×384 Gaussian grids (dinosaur has no ``Grid.T127``/``T255`` factory; they
  are constructed like T63), with ``grid=echam_t{127,255}_l{47,95}_hybrid``
  presets. Every climatological and static input is on the data mirror for
  them; they are outside the release matrix and nothing is tuned for them —
  see :doc:`science/configurations`.

Diagnostics and output
""""""""""""""""""""""

- **AeroCom phase-4 diagnostic suite** with CMOR post-processing
  (``tools/aerocom_cmor.py``), and the CALIPSO and MODIS satellite simulators
  alongside CloudSat, including COSP joint histograms (``clmodis`` tau/Reff,
  LWP+IWP/Reff, the lidar scattering-ratio CFAD and ISCCP). The 10 m wind
  ``uas``/``vas`` applies the vertical-diffusion term's stability-corrected
  10 m reduction, the one the surface-exchange contract's wind uses, to the
  post-physics lowest-level wind, so it shares the time level of the other
  AeroCom winds (#911).
- **AeroCom number and PM diagnostics take each mode's width from the aerosol
  spec**: ``aerocom_N70``/``aerocom_N100`` and ``aerocom_PM1``/``aerocom_PM10``
  integrate every mode with its own ``geom_std_dev``, and an explicit
  ``AerocomDiagnostics(mode_sigma_g=...)`` lists one width per mode in the order
  of the spec's modes. Values from earlier development builds used swapped
  Aitken/accumulation widths — about 7–8 % high in near-surface N70/N100 and
  about 16 % high in PM1 on a spun-up T63 JAM state; PM10 and the model state
  are unaffected (#917).
- **Virtual observation operators** — stations, tracks and solar-time swaths —
  sampled every model timestep, each producing its own output dataset. See
  :doc:`design/observers`.
- **Per-species, per-mode and per-wavelength aerosol optics**, microphysical
  process-rate and emission-flux diagnostics, and per-species aerosol
  mass-budget terms (``budget_mass_*`` / ``budget_ptend_*`` / ``budget_dyn_*``)
  that make the transport residual visible.
- ``tools/jam_burden_report.py`` reports column burdens against climatological
  anchors for any dycore and grid, with inferred per-species lifetimes from an
  emissions file.

Radiation, clouds and gravity waves
"""""""""""""""""""""""""""""""""""

- **Climatological ozone is the default** (``forcing.ozone_file: auto``). The
  analytic profile it replaces carried roughly 7.6x the climatological
  *tropospheric* ozone column and biased clear-sky OLR about 12 W/m² low. It
  is still selectable as ``forcing.ozone_file=analytic``; ``auto`` raises on a
  hybrid grid it cannot resolve rather than substituting it silently, and
  falls back with a warning only on sigma grids. T63 is the only grid whose
  climatology is packaged with the wheel; the others come from the data-mirror
  bundle.
- **New** ``radiation.total_cloud_cover`` **diagnostic**: cover as the McICA
  sub-columns see it, under the same overlap rule the flux solve integrates.
  Under the grey two-stream scheme it is the weight of the cloudy beam (the
  column's largest cover under maximum-random and exponential overlap), and
  the NN emulator publishes the analytic expectation of the McICA draw
  rather than sampling it.
  This is *not* the same number as ``clouds.total_cloud_cover`` below, which
  the release-validation gate scores — see :doc:`design/cloud_cover_gate`.
- **New** ``clouds.total_cloud_cover`` **diagnostic**: ECHAM's total cloud cover
  ``aclcov`` (``mo_cloud.f90`` section 10.2), the maximum-random overlap of the
  step's final cloud fraction, computed in the model every step. Under
  ``run.output_averages`` the saved frame is its time mean over the output
  interval, which is ECHAM's accumulation; the overlap of a saved *mean* profile
  (``jcm.analysis.total_cloud_cover``) is the offline approximation, usually lower, for
  output that lacks the field. The release-validation ``cloud_cover`` gate
  scores the online field when the file has it (and prints the observed
  reference beside it), and falls back to the offline overlap with a note when
  it does not. Checkpoints written before the field existed resume with it
  seeded to zero until the first step.
- **CAM spectral frontal gravity-wave drag**, selectable with
  ``gw_scheme="frontal"`` or ``gw_scheme="both"`` to run it alongside Hines.
- **Per-level precipitation flux profiles** and a CloudSat COSP warm-rain
  hook.

Coupling to an external surface component
"""""""""""""""""""""""""""""""""""""""""

- **A package-independent surface-exchange contract.** Every physics package
  that resolves a surface publishes a
  :class:`~jcm.physics.surface.surface_exchange.SurfaceExchange` struct under
  ``diagnostics["surface_exchange"]`` — net downward heat flux, sensible and
  latent heat, evaporation, total precipitation, wind stress, near-surface
  wind, and lowest-level air density / potential temperature, with one
  documented sign convention (turbulent fluxes positive up, net heat flux
  positive down). Grid-mean fields are guaranteed; per-tile and rain/snow-split
  fields are optional and absent (not zero) where a package cannot fill them
  faithfully. SPEEDY and ECHAM publish it; Held-Suarez opts out;
  ``ComposablePhysics.require_surface_exchange()`` fails a coupler fast at
  composition time (#754).
- **The near-surface wind vector on the contract.** ``SurfaceExchange``
  carries the eastward/northward wind ``wind_u``/``wind_v`` at the same
  reference as ``wind_speed``, which each package keeps as its own and names
  in the static ``wind_reference`` field and the netCDF attributes: ECHAM's
  stability-corrected 10 m wind (``"10m"``), SPEEDY's ``fwind0``-scaled
  lowest-level wind (``"lowest_level"``). ECHAM also fills the optional
  per-tile ``wind_u_tile``/``wind_v_tile``/``wind_speed_tile`` with
  ``tile_fraction`` (water, sea ice, land); ``SurfaceExchange.validate()``
  checks the vector and tile invariants. ``ForcingData.ocean_u``/``ocean_v``
  are reserved for a coupled ocean surface current but are **not yet used**:
  the vertical diffusion still takes the stress against a surface at rest
  (#911; implementation tracked in #915).
- **Forced surface mode.** ``physics=speedy-forced-flux`` /
  ``physics=echam-forced-flux`` deliver externally prescribed sensible-heat,
  evaporation and momentum fluxes in place of the package's own surface
  exchange, entering the same tendency pathways (SPEEDY's bottom-level source;
  ECHAM's ``TteTkeVerticalDiffusion(couple_surface=False)`` plus an explicit
  ``PrescribedSurfaceFlux`` term). Fluxes ride
  ``forcing.prescribed_surface_flux`` (a ``constants`` block or a grid file
  whose climatology-vs-dated alignment is declared by its ``align`` key) or the
  ``ForcingData.prescribed_*`` fields a coupler sets directly, in the
  published contract's units and signs (#301). Prescribed fluxes supplied to a
  composition with no forced-mode consumer are rejected rather than silently
  ignored, and a date-aligned flux archive must cover the run (its CF
  ``time_bnds`` when present). See :doc:`design/surface_exchange`.

Mechanisms
""""""""""

The individual public mechanisms behind the capabilities above.

JAM optics: a per-mode backend seam
"""""""""""""""""""""""""""""""""""

- ``JamOpticsTerm`` exposes the one genuinely optical step as a hook, so an
  out-of-tree Mie pathway is a subclass implementing ``_mode_optics`` rather
  than a fork of the whole term (#791). ``_map_bands`` and ``_build_mie_lut``
  are overridable alongside it, for a backend whose per-band intermediates
  are large or that never reads the built lookup table. ``ModeOpticsInputs``
  carries both normalisations — a column number per area and a total volume,
  with the ``col_factor`` that converts between them — because backends
  disagree about which one they predict. The hook returns optical depths
  rather than ``(k_ext, ssa, g)``, which keeps the base class from dividing
  by a possibly-zero number or volume. Compose one with
  ``echam_physics(aerosol_module="jam").replace("aerosol_optics", ...)``.
  The default pathway is untouched and its answers are unchanged; see
  :doc:`design/jam_optics_mode_seam`.

Public state and transformed-output contracts
"""""""""""""""""""""""""""""""""""""""""""""

- ``Model.initial_state()`` and ``Model.initial_physics_carry()`` return fresh
  dycore/carry pytrees for external steppers. ``bootstrap_state()`` now returns
  the pair it installs, ``dycore_state`` and ``physics_carry`` expose the
  resumable pair read-only, and checkpoint restore replaces both atomically
  (#755).
- ``ModelPredictions.with_context(model)`` reattaches the static coordinates,
  physics, dycore and observer metadata intentionally omitted at JAX pytree
  boundaries. The explicit ``with_context(coords, physics, ...)`` form supports
  custom drivers; re-derived live parameters are labelled so they cannot be
  mistaken for trace-time provenance (#756).
- ``ModelPredictions.is_interval_mean()`` is the public reading of whether a
  trajectory's frames are interval means (#907). A coupler scanning
  ``run_from_state_with_carry`` over chunks gets the per-trajectory flag
  stacked with every other leaf; the accessor returns it when the chunks
  agree and raises ``ValueError`` when a stack mixes means with
  instantaneous samples. ``time_labels()`` and ``to_xarray()`` read the flag
  through it, so a stacked trajectory labels directly (keeping its chunk
  axis) and serializes once the chunk axis is merged into time — no private
  field has to be rewritten. See :doc:`advanced_features`.

Public model clock conversion
"""""""""""""""""""""""""""""

- :meth:`jcm.model.Model.date_from_sim_time` is now the public, JIT-safe way
  to convert elapsed simulation seconds into the same :class:`jcm.date.DateData`
  used by forcing and physics. It documents the stop-gradient boundary,
  nearest-second date rounding and day rollover, and the independently
  timestep-derived ``model_step``. ``Model._date_from_sim_time`` remains a
  compatibility alias in 3.0 and is planned for removal in a later release
  (#758).

Scheme parameters on the factory-built presets
""""""""""""""""""""""""""""""""""""""""""""""

- The factory-built physics presets (``physics=echam-jam``,
  ``echam-forced-flux``) take per-scheme parameters from the command line,
  as the term-list presets always have (#933). The block is the
  ``echam_physics`` argument: ``+physics.convection.entrpen=4e-4``,
  ``+physics.radiation.cloud_inhomogeneity_liquid=0.7``. Each field is
  applied on top of the object the factory would otherwise build, so the
  factory's own choices for the other fields (the JAM radiation defaults,
  ``cu_lmfmid``) are kept. Both preset styles share one conversion
  (:func:`jcm.physics.physics_term.with_field_overrides`): an unknown field
  is an error listing the valid fields (on the term-list presets too, where
  it used to surface as a bare ``TypeError``), and numeric fields stay
  differentiable pytree leaves. A mapping for a scheme the composition does
  not include (``microphysics`` under ``cloud_scheme: 2m``, the MACv2-SP ``aerosol``
  under ``aerosol_module: jam``) and ``cu_lmfmid``
  set both as the scalar flag and in ``convection`` are rejected. In Python,
  ``echam_physics`` accepts the same mappings in place of ``Parameters``
  objects.
- The JAM sea-salt and DMS emission scales, the other calibration levers of
  the retune (#682), are reachable the same way: ``+physics.seasalt.scale=``
  (Gong sea salt) and ``+physics.dms.flux_scale=`` (Nightingale DMS) on the
  factory-built JAM presets, or ``seasalt=`` / ``dms=`` of ``echam_physics``,
  a mapping or a ``Parameters`` object. They need ``aerosol_module="jam"``
  and are rejected without it rather than ignored.
- The other JAM process schemes take their parameters the same way (#995),
  chiefly wet deposition, the retune's reserve lever on the aerosol burden:
  ``+physics.wetdep.incloud_scale=`` (the multiplier on stratiform in-cloud
  removal) and ``+physics.wetdep.impact_scale=`` (on the inertial-impaction
  efficiency of below-cloud removal). The convective in-plume scavenging,
  which the convective tracer transport owns, is scaled as a whole by
  ``+physics.conv_transport.conv_scav_scale=`` (default 1: HAMMOZ's per-mode
  ``csr_conv`` times the scale, at most one). The arguments of
  ``echam_physics`` are ``wetdep``, ``drydep``, ``sedimentation``,
  ``activation``, ``oxidants``, ``sulfur_gas``, ``aqueous``,
  ``cloud_borne_exchange``, ``tracer_diffusion``, ``conv_transport`` and
  ``anthropogenic_params``, each a mapping or a ``Parameters`` object, with
  the same rules as ``seasalt``: an unknown field is an error listing the
  valid ones, and an argument whose scheme is not composed is rejected
  (without ``aerosol_module="jam"``; ``anthropogenic_params`` without
  ``jam_anthropogenic``; ``cloud_borne_exchange`` without ``jam_cloud_borne``;
  ``conv_transport`` without ``jam_convective_transport``).
  A valid override of a field no run reads warns instead
  (``wetdep.conv_scav_ratio`` with convective tracer transport; the fallbacks
  ``oxidants.o3_fallback_vmr``, ``oxidants.cos_zenith_fallback``,
  ``activation.updraft_default`` and ``drydep.u_star_default``), and the
  ``oxidants`` proxies are read only when the run supplies no oxidant
  climatology (``forcing.oxidants_file``, ``auto`` by default).
  ``incloud_scale`` scales the stratiform in-cloud removal only. The dust
  parameters beyond the ``jam_dust_*`` flags have no such argument yet (#995).
- A numeric override takes the dtype and shape of the field it replaces, on
  both preset styles (:func:`jcm.physics.physics_term.with_field_overrides`).
  The 1M cloud scheme casts its parameters to the state's precision, so
  ``++physics.terms.echam_1m_microphysics.params.ccraut=20.0`` (likewise
  ``ccsaut`` and ``ccsacl``) stopped with ``AttributeError: 'float' object has
  no attribute 'astype'`` before the first step; the override is now the
  array its default is. A scalar field takes a number, a profile field a list
  of its length, and an integer or boolean field only a value it can
  represent. A value of another shape is an error naming the config key, never
  a broadcast (#682 retune pilot).

Provenance records the parameters
"""""""""""""""""""""""""""""""""

- **Every output now records the physics parameter values the run
  actually used** (#732). The composed Hydra config that #591 stamped is
  not the same thing: each scheme's ``params`` block is deliberately
  absent from the shipped yamls so unspecified fields fall back to
  ``Parameters.default()`` in code, meaning the config recorded the
  *overrides* and said nothing about the effective values, and a model
  built in Python or one whose parameters a calibration loop replaced
  had no config behind it at all. ``jcm_prov_params`` (with
  ``jcm_prov_params_sha``) now carries them, read off the *built*
  physics, keyed as ``<term>.<variable>.<field>``
  (``tiedtke_convection.params.entrpen``). Read it with
  ``jcm.provenance.read_params(ds.attrs)``, or off the predictions object
  as ``predictions.params``. Everything else about a run stays where it
  was: the term composition, dycore and resolution are already in the
  config record this sits beside.
- Both kinds of parameter variable are covered. An ``nnx.Param`` is
  recorded in full, including tuned arrays such as the MACv2-SP plume
  shapes. A plain ``nnx.Variable`` is recorded where it is knob-shaped
  (scalars, 0-d arrays, structs of those), because a parameter block
  holding a bool cannot be a ``Param`` — ``SpeedySurfaceFlux.surface_params``,
  ``EchamSurface.params`` and every Held-Suarez tuning constant are plain
  Variables — while the coordinate caches terms also hold as Variables
  stay out. Arrays over 64 elements (embedded NN weights) are summarized
  by shape, dtype and hash; values captured under ``jit``/``grad`` read
  ``"<traced>"``.
- **The record is captured at trace time, not from the live module.**
  ``Model._run_from_state`` is jitted with ``self`` static, so parameters
  are constants inside the compiled executable and changing one in place
  afterwards does not reach the computation. Reading the module at the
  handoff would therefore stamp a trajectory with values that never ran.
  Where the live values disagree with the compiled ones, the record
  reports the compiled ones and a ``live_parameters_differ_from_compiled``
  key says so (as does the warning below): that disagreement means an
  in-place parameter change may not have reached the run. Build the physics
  anew to change parameters.
- **An in-place parameter change after the physics has run now fails
  loudly** (#735). The change still does not reliably reach a later run —
  of that model, or of a new ``Model`` built on the same physics object at
  the same grid, since each checkpointed term's trace is cached — so the
  next such run raises a ``UserWarning`` before it starts, naming each
  changed field once per model; a sensitivity loop that edits one physics
  object therefore hears about it on its second iteration instead of
  returning a flat response. Where a new Model can reuse those traces, the
  first-compiled parameter record is the physics object's, so the record
  holds the values the traces were built with, flagged; a physics without
  per-term checkpointing (Held-Suarez), or a new grid, retraces with the
  live values and neither warns nor flags. An edit made before the physics
  first runs is simply the value it compiles with. Making edits take effect would need the
  parameters passed through the jit as traced arguments, a change to the
  compiled hot path; the supported loop builds the physics and the ``Model``
  inside one ``jax.jit`` (:doc:`advanced_features`).
- The record travels on the predictions object, so it reaches every
  output stream that object produces (trajectory, snapshots and the
  per-observer datasets), including a bare
  ``model.run(...).to_xarray().to_netcdf(...)`` that never touches the
  Hydra runners, and a later run cannot retroactively change an earlier
  one's record.
- ``jcm_prov_run_hash`` **values change**, because the parameters are now
  folded into the hash. They have to be: every member of a parameter
  sweep shares one code state, config and input set, so without them a
  sweep produced a single run hash for every member.

Transient AMIP forcing, ERA5 nudging and ERA5 initial states
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- **Historical (AMIP-style) runs from config** (#610): yearly transient
  bundles on the data mirror (``bundles/<grid>/forcing_amip/<year>.nc``
  with PCMDI-AMIP mid-month SST/sea-ice, ERA5 land climatology and
  CR-CMIP global-mean GHGs; matching ``emissions_amip`` and
  ``ozone_amip`` files), a ``forcing=amip`` preset
  (``forcing.years=[first,last]`` expands ``{year}`` patterns and
  concatenates along time), a ``run.start_date`` key so the model
  calendar lands on the forcing dates, and a ``by_date_interp``
  time-alignment mode that linearly interpolates between samples —
  required for the AMIP boundary (``tosbcs``) convention to reconstruct
  observed monthly means. Plain ``by_date`` series stay
  piecewise-constant.
- **ERA5 nudging and initial conditions from config** (#610):
  ``nudging=era5`` relaxes winds (optionally temperature) toward
  WeatherBench2's public cloud ERA5, windowed to the run dates,
  regridded to the model grid and cached locally (``jcm.data.era5``,
  ``pip install jcm[era5]``); ``init=era5`` starts from the ERA5 state
  at ``run.start_date``. Nudging is masked off above the WB2 stores'
  50 hPa top and below ``nudging.pbl_levels``. Prefetch CLI:
  ``python -m jcm.data.era5 --grid <grid> --start <d0> --end <d1>``.

Boundary-condition and emissions data mirror
""""""""""""""""""""""""""""""""""""""""""""

All boundary conditions and emissions now come from the Hugging Face
dataset ``climate-analytics-lab/jax-gcm-data`` (issue #515), buildable
end-to-end with ``python -m jcm.data.mirror.build_mirror`` and
reachable from any config path via the ``hf://`` prefix (see
``docs/source/design/data_mirror.md``). **Runs forced from the mirror
differ scientifically from the packaged/prepared files** — intended
corrections, listed here because they change climate:

- ``soilw_am`` and ``snowc`` are computed with the
  ``jcm.data.bc.compile`` fraction formulas from ERA5 sources. Land
  means move from 0.161 → 0.54 (soil availability) and 0.019 → 0.115
  (snow cover): the packaged climatology was systematically dry/
  snow-poor, consistent with a source-unit mismatch in its original
  derivation. Expect wetter land, more evaporation and stronger snow
  albedo.
- Anthropogenic emissions are sector-resolved: ``elevated_industrial``
  (CEDS ENE+IND, ~50 m injection — 81 % of anthropogenic SO2) and
  ``shipping`` are separate channels instead of being emitted at the
  surface.
- SSO fields derive from the GMTED2010 30″ DEM with the gradient tensor
  on 10′ block means (calibrated against the ECHAM T127 reference);
  the packaged T63 ``orosig`` was ≈0 everywhere, so SSO drag
  strengthens.
- Ozone is the CMIP7 FZJ product (real mesospheric decline), oxidants
  the WACCM CCMI full-lid decade climatologies (real H2O2 and
  mesospheric values; required for L95), dust erodibility the
  0.23×0.31° source, and the land mask is fractional (coastal cells and
  small islands retain orography).
- PI (1850s; SST/ice = 1870–1879 mean) and PD (2005–2014) eras ship for
  every product.
- The mirror publishes ``t127`` and ``t255`` bundles (terrain, PI/PD
  forcing, emissions, DMS, dust, and ozone/oxidants at L47/L95); the yearly
  transient series stay at ``t63``/``t106`` (#888). The five Tegen dust inputs
  now come from the ECHAM-HAMMOZ pool at every resolution it ships — native at
  T63, T127 and T255 — and the **t106 dust bundles change**: they are
  conservatively coarsened from the native T255 files instead of
  nearest-neighbour refined from T63 (area means now match T63 to round-off;
  RMS departure from a T127-derived reference drops ~3×), and the region mask
  is regenerated from HAMMOZ's own lon/lat-box recipe (566 of 51,200 T106
  cells change region along box edges). The builder runs on NCAR Glade or DKRZ
  Levante (``jcm/data/mirror/sites.py``) and adds a grid with ``--grids``
  without rebuilding the others.
- **The t63/t106 emission bundles change** (``emissions_{pi,pd}`` and every
  ``emissions_amip`` year): they are remapped with the exact-overlap
  conservative operator instead of nearest-centre binning, which carried
  1-3 % global-mean flux errors and misplaced point sources by a cell (up to
  ~55 % of a field's maximum locally). Global-mean fluxes now agree across
  every published grid to round-off; the release-validated T63 JAM
  configurations see correspondingly changed emissions.
- The native ne30pg3 terrain published as ``bundles/ne30pg3/sso.nc``
  carried a DEM-validity placeholder ``lsm`` (99.8 % land) instead of a
  land-sea mask; it is replaced by the assembled
  ``bundles/ne30pg3/terrain.nc`` (CESM ``LANDFRAC`` land fraction, exact
  GLL orography), and the pySES ``build_terrain`` now rejects any
  terrain file averaging >0.9 land as a placeholder (#596).
- Every mirror read is pinned to one dataset commit (``MIRROR_REVISION`` in
  ``jcm/data/remote.py``; ``JCM_MIRROR_REVISION=<commit sha>`` overrides it,
  and a branch name is refused). Two machines therefore no longer read
  different copies of a republished bundle depending on their caches. Runs,
  checkpoints, release-validation launches, benchmarks and fixture bands
  record the commit. The pin is the 2026-09-28 commit whose forcing bundles
  carry the land-surface convention below (``lsm``, ``forest``, ``glac``) on
  top of the conservatively remapped t63/t106 ``emissions_{pd,pi}``, so a
  cache holding earlier bundles re-fetches once; prefetch before running
  offline.

Importing jcm does not touch the GPU
""""""""""""""""""""""""""""""""""""

``import jcm`` — and importing any jcm module, including the physics packages
directly — no longer initialises a JAX backend (#859). Previously the SPEEDY
sigma tables on ``jcm``'s import chain were built as jax arrays at import, the
first device query of the process, so on a GPU host a bare ``import jcm``
brought up CUDA and, under JAX's default ``XLA_PYTHON_CLIENT_PREALLOCATE``,
claimed 75 % of the card (61,222 MiB of an 80 GB A100) in a process that might
never do device work — an orchestrator whose integrations run in subprocesses,
or a REPL inspecting output. The device is now first touched when a model or
physics term actually builds arrays. Module-level tables (the SPEEDY and
Held-Suarez sigma boundaries, the grey cloud-optics band tables, the TTE
Businger-Dyer roughness tables) are stored as Python floats and materialised
where used, and ``def`` defaults that were jax arrays are ``None`` or numpy
scalars. Two consequences: ``physical_constants.SIGMA_LAYER_BOUNDARIES`` and
``held_suarez.utils.DEFAULT_SIGMA_BOUNDARIES`` are now tuples of floats (use
``compute_sigma_boundaries(nlev)`` for an array), and the dtype of those tables
follows the ``jax_enable_x64`` setting in force when they are used rather than
whichever was in force at import. ``jcm/import_side_effects_test.py`` enforces
the property for every module.

ECHAM physics traces with 64-bit mode on
""""""""""""""""""""""""""""""""""""""""

With ``jax_enable_x64`` on, which importing ``mam4_jax`` does unless
``MAM4_JAX_ENABLE_X64=0`` is set, every ECHAM configuration failed at trace
time (#945). The Tiedtke no-convection state built its cloud-base and
cloud-top indices as int64 while the convecting branch returned int32.
Separately, the RRTMGP aerosol-free companion with
``aerosol_free_interval > 1`` returned float32 fluxes from the solve branch and
float64 fluxes from the hold branch. The convection indices are now int32 in
every branch. The companion's fluxes and fractions now keep the dtype of the
slots they fill. A fast test steps the composed package under x64, so CI covers
this without the ``mam4`` extra. The float32 forward result is bit-identical.

Reference-exact values with surrogate derivatives
"""""""""""""""""""""""""""""""""""""""""""""""""

- ``jcm.physics.surrogate_gradient.with_surrogate_gradient(exact, surrogate)``
  returns a function whose value is ``exact``'s, bit for bit, and whose
  derivatives in forward and reverse mode are those of ``surrogate``,
  obtained by differentiating ``surrogate`` itself rather than from a
  hand-written rule. A non-smooth point inside the range a scheme visits (a
  clip, a phase switch, a power law with an unbounded slope) keeps the
  reference value and still gives an optimiser a bounded, informative
  derivative. A surrogate's width is a static (``pytree_node=False``) field of
  the scheme's parameters, and a width of 0 selects the reference derivative.
  ``jcm.testing.check_surrogate_gradient`` checks such a function: its value
  equals ``exact``'s, its jvp and vjp equal ``surrogate``'s, and its two AD
  modes are adjoint. The ECHAM cover, the 1M scheme and the Tiedtke-Nordeng
  convection use it (see the corrected physics entries). See :doc:`design/surrogate_gradients`.
- **SPEEDY's switch widths are surrogate widths.** ``convection.trigger_smoothing``,
  ``convection.precnv_smoothing``, ``condensation.cap_smoothing``,
  ``shortwave_radiation.cover_smoothing``, ``surface_flux.evap_smoothing`` and
  ``vertical_diffusion.mse_gate_smoothing`` / ``rh_gate_smoothing`` no longer
  smooth the forward model (as they did in 3.0.0rc1): at any width the
  SPEEDY trigger, onsets, caps, clips and gates keep their reference values,
  and the width gives only their derivatives those of a smooth function
  (``jcm.physics.speedy.smoothing.surrogate_*``). The cloud cover's
  ``sqrt(precipitation)`` corner, whose reference slope is unbounded in
  drizzle, gets a bounded surrogate under ``cover_smoothing``. Every width
  still defaults to 0, the reference derivative, so a run that never set one
  is unchanged; a run that set one now integrates the reference model. The
  convective trigger's widened ``iptop`` activation, which existed only to
  make the smoothed value continuous, is gone.

JAM runs float32 physics under 64-bit mode without mixed-dtype scatters
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

With ``jax_enable_x64`` on and float32 physics (pySES, or any run that imports
``mam4_jax``), the float parameters are float64 while the state is float32, and
three JAM/ECHAM sites scattered float64 values into float32 tendencies — a JAX
``FutureWarning`` now and an error in later JAX releases (#770): the DMS
emission, the dry deposition of every deposited moment, and the ECHAM land
surface's soil heat tendency. Each value is now pinned to its operand's dtype.
A fast test traces the ECHAM+JAM package under x64 with ``FutureWarning`` as an
error. Results with x64 off are unchanged.

JAM activation and sulfur chemistry stay finite at extreme model-top temperatures
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

The ``ma-t63-l47`` model top can reach 50-70 K: 30-day windows of 3.0.0rc1
started from the 49c0724c warm states develop a grid-scale temperature
oscillation at 1-11 Pa over the Antarctic summer mesopause (70.6 K at 4 Pa
beside 315 K at 11 Pa in one captured run, 48.6 K in another). Two JAM closed
forms then returned NaN in float32, and the NaN reached every aerosol tracer
through the cloud-borne exchange and wet deposition at the next step and the
whole state within the day:

- The ARG activation evaluated its saturation vapour pressure (a Magnus fit) at
  any temperature. Below about 80 K that value underflows, the growth
  coefficient and ``gamma`` overflow, and the activated number and fraction
  were NaN. The saturation vapour pressure is now evaluated with the
  temperature held to CAM's saturation-table range, 127.16-375.16 K, and the
  activated number, mass and fractions are zero below that floor (no liquid
  solution exists there); results are bit-identical inside the range.
- The DMS+OH addition rate ``1.7e-42·exp(7810/T)·[O₂] / (1 + 5.5e-31·exp(7460/T)·[O₂])``
  overflowed its two exponentials separately: 0 below about 84 K and inf/inf =
  NaN near 50 K. It is now evaluated in log space, the same function to float32
  rounding at every temperature.

- The Sonntag (1990) fit held at ECHAM's 50 K table floor gives
  ``es ≈ 6e-41 Pa``, a float32 denormal that XLA flushes to zero on GPU, so
  the Sundqvist cover's ``q / qsat`` was inf or NaN at those columns. ``es``
  and the ECHAM-form ``qsat`` are now held at the dtype's smallest normal
  float; values above about 75 K are unchanged.

These remove the three non-finite producers found; the upper-level
instability that drives the model top to those temperatures (#1060) is not
addressed here.

Finite parameter gradients at degenerate inputs
"""""""""""""""""""""""""""""""""""""""""""""""

Several schemes returned a NaN derivative — with respect to the state or to a
tunable parameter — at an ordinary degenerate input, although their value was
fine (#663): JAM activation and ice nucleation at zero TKE (activation's
``tke_factor`` among them), JAM in-cloud sulfur chemistry in every clear-sky
cell, the TTE-TKE Businger-Dyer surface-layer option on a stable surface,
Lott-Miller SSO on an exactly calm column and just above its orography-std
floor, Hines' dissipation and diffusion coefficient (``spectrum_width_factor``
among the affected parameters), and RRTMGP with the sun exactly overhead.
Each is a guard on the branch its value discards, so forward results are
bit-identical. RRTMGP's ``cloud_decorrelation_km`` no longer blocks tracing the
radiation parameters. A slow test now differentiates every term's outputs with
respect to every float parameter of the ECHAM, ECHAM+JAM (2M), grey and SPEEDY
packages.

Finite gradients under ``jax.jit`` through the tracer mass fixer
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

``jax.jit`` of the ECHAM two-step ``d(mean T)/d(solar constant)`` with the 1M
cloud scheme returned NaN while the eager gradient was finite (#987). The
dycore's semi-Lagrangian tracer mass fixer rescales each tracer by
``target / current``, the ratio of its global mass before and after transport,
behind a mask that the totals are positive. The reverse rule of that quotient
needs ``current**-2``, which is ``inf`` in float32 below about 1.08e-19, far
above the mask's 1e-30. In a compiled program the 1M composition's ice
tendency in clear cells is a rounding residue (~1e-29 kg/kg/s; op-by-op
evaluation gives exactly zero) whose global total, ~3e-21, passes the mask, and
a zero cotangent times the ``inf`` was NaN over the whole dynamical state. The fixer, and the column hole-filler
``jcm.filters.mass_conserving_positivity`` (whose gradient was also NaN in any
column with no positive mass and ``inf`` in one holding only a residue), now
divide through ``jcm.filters.stable_quotient``: the plain quotient, with its
exact derivative evaluated without the square. Forward results are
bit-identical. The two-step gradient under ``jax.jit`` now agrees with the
eager one to float32 rounding (1.19573e-05 and 1.19572e-05) for both cloud
schemes.


Corrected physics
^^^^^^^^^^^^^^^^^

Fixes that change the climate of a configuration you did not otherwise touch.
:doc:`v2_to_v3` quotes the measured direction and magnitude for each, where one
was measured.

Sub-grid orographic drag acts on the low-level flow, not the whole column
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- The ECHAM configurations had jets about half their observed strength and
  net easterly low-level flow (measured in the 1M and JAM T63L47 years alike):
  a year had zonal wind 9 m/s at 200 hPa
  and −3.3 m/s at 850 hPa in the global mean (ERA5 15.6 and +1.0), the
  equator-to-60° 500 hPa height drop a quarter (NH) to a half (SH) of ERA5's,
  and no Southern Ocean trough. The Lott-Miller SSO drag ran with
  ``nktopg = 1``. In ECHAM ``nktopg`` is a grid level that ``sugwd`` sets
  (level 45 of L47) and ``orosetup`` applies as ``kknu = MIN(kknu, nktopg)``,
  a floor on the depth of the low-level layer; at 1 every such layer reached
  the model top, so the "incident" wind, stability and density were column
  means. The scheme then removed 0.052 N/m² of westerly momentum (area mean of
  the column force × cos φ; the surface friction torque was 0.026), with
  column forces up to 10 N/m² and drag of −12 m/s/day at 300 hPa over the
  mountains, and the atmosphere settled into net surface easterlies to balance
  it. ``LottMillerSso`` now takes ``nktopg`` from the model grid
  (``echam_nktopg``), and ``sso_drag`` requires it. The port then reproduces
  the compiled ECHAM ``ssodrag`` on real T63L47 columns to round-off.
- **Changes results** in every configuration that composes ``LottMillerSso``
  (all ``echam_physics`` packages). From the ``ma-t63-l47`` warm state, days
  20-30 against ERA5 January: 200 hPa wind bias −7.8 → −1.8 m/s (RMSE 16.4 →
  9.5), 850 hPa −4.3 → −0.6 m/s (RMSE 6.9 → 4.4), 500 hPa height RMSE 180 →
  73 m; the NH subtropical jet reaches 46 m/s at 30°N (ERA5 44). Warm states
  spun up before this change are out of angular-momentum balance and adjust
  over about four weeks.
- ``sso_drag`` no longer multiplies the drag by the cell's land fraction.
  ``mo_ssortns.f90::ssodrag`` takes no land mask: the sub-grid descriptors are
  statistics over the whole cell with its ocean part at zero elevation, so a
  coastal cell's land fraction is already in them. The ``land_fraction``
  argument is removed. **Changes results** in coastal cells only.

The upper sponge is ECHAM's
"""""""""""""""""""""""""""

- ``UpperSponge`` damped the full (u, v) over the top ten levels of
  ``run=longrun`` (down to 5.2 hPa, 1.5 h at the top) and relaxed T toward an
  absolute 250 K. ECHAM's ``uspnge`` (``mo_upper_sponge.f90``) damps only the
  m ≠ 0 part of vorticity, divergence and temperature, at the top level, with
  ``spdrag = 0.926e-4`` s⁻¹ (3 h) applied implicitly. The term now does exactly
  that in grid-point space (implicit damping of the zonal anomalies of u, v and
  T), ``run=longrun`` uses ECHAM's single-level 3 h profile, and the term's
  defaults are ECHAM's. The absolute target is removed (``run.sponge.target_T_K``
  is no longer a key); ``timescale_h``/``enspodi`` default to null, meaning
  ECHAM's values. The sponge refuses a non-lon-lat grid, and the pySES backend
  refuses a positive ``run.sponge.levels`` (it has ``dycore.lid_sponge``).
- **Changes results** above ~5 hPa in every ``run=longrun`` configuration: the
  zonal-mean stratospheric and mesospheric jets are no longer damped (30 days
  from the ``ma-t63-l47`` warm state: 1 hPa wind at 40°N 21 → 39 m/s, SH
  summer easterlies −9 → −28 m/s; tropospheric scores unchanged). The dry-JW
  cold start, which the absolute target had been added for, runs without it:
  60 days at ``ma-t63-l47``, 150 days at ``t63-echam-1m`` and 30 days at
  ``ma-t63-l95`` finished without a NaN, the top-level temperature settling at
  150-210 K (JAM, L47 and L95) and 230-260 K (1M) instead of being held at
  250 K.

The semi-Lagrangian step conserves water
""""""""""""""""""""""""""""""""""""""""

Every semi-Lagrangian run created water in its dynamics. The global budget of
the ECHAM packages (1M, 2M, JAM) had ``P − E + dPW/dt = +0.22`` to
``+0.24`` mm/day, about 9 % of precipitation, with the physics applying
exactly the evaporation and precipitation it reports. The source was the
transport of ``specific_humidity``:

- Its vertical interpolation at the departure points was linear, which
  over-reads a convex profile whatever the direction of the motion.
- Unlike the nodal tracers, humidity had no mass fixer.

The Dinosaur backend now does two things under semi-Lagrangian transport:

- **Cubic vertical interpolation.** It interpolates in the vertical with
  4-point cubic Lagrange, linear in the first and last cells (the IFS rule;
  ``dycore.sl_vertical_interpolation``, default ``null`` = cubic, linear on
  grids with fewer than four levels).
- **A humidity mass fixer.** It restores the global mass of humidity to its
  post-physics, pre-transport value every step with the proportional fixer
  the nodal tracers already had (``dycore.humidity_mass_fixer``, default
  ``true``).

The water source at T63L47 falls from +0.236 to 0 mm/day (+0.001 from the
cubic interpolation alone). The same interpolation transports temperature;
with linear interpolation the dynamics alone lost about 11 W/m² of energy,
which cubic removes, so expect a warmer atmosphere. Expect precipitation that
no longer exceeds evaporation, and a retune of anything calibrated against
the old balance. The Eulerian core (SPEEDY) is unchanged and bit-identical.
See :doc:`design/tracer_mass_conservation`.

The semi-Lagrangian step interpolates in log-pressure at the model top
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- On hybrid grids the vertical stage of the semi-Lagrangian interpolation is
  done in the log of the reference sigma (``dycore.sl_vertical_coordinate``,
  default ``null`` = ``log_pressure`` on hybrid grids, ``sigma`` on sigma
  grids); the trajectories are still solved in sigma. At the pure-pressure
  top of the L47 grid the levels are spaced geometrically (1.0, 4.3, 11.1,
  23.1 Pa), and Lagrange weights in sigma there misread vertical advection —
  0.44, 1.37 and 1.16 of the exact displacement at the 1.0, 4.3 and 11.1 Pa
  levels for a profile linear in height — and amplify 2Δz structure under
  steady upwelling (a 2Δz pattern grew 1.5x in five days at 2 cm/s; it now
  decays to 0.06). Under the summer-mesosphere upwelling that cooled the
  1 Pa level and warmed the 4 Pa level: from the ``ma-t63-l47`` January warm
  state the coldest 1 Pa cells reached 136 K by day 11, ice formed at 1–4 Pa,
  and a humidity dipole (up to 1e-2 kg/kg at 1 Pa over −2e-3 below) followed:
  the start of the per-trajectory failures of #1060.
- **Changes results** above ~100 Pa on the L47 grid, and at the lid level of
  the L95 grid (whose cubic cells are stable in either rule but whose linear
  top cell under-read by 0.63); the troposphere, where ``ln s ≈ s − 1``, is
  essentially unchanged. From the same day-8 January
  state the summer polar cap holds 161–169 K at 1 Pa, 196 K at 4.3 Pa and
  224 K at 11 Pa (was 164, 217 and 221 K, with ice from day 9). See
  :doc:`design/sl_vertical_interpolation`.

The semi-Lagrangian nodal tracers get a local mass fixer
""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- Every nodal tracer (cloud condensate, number, aerosol, gases) restored its
  global mass with one proportional factor per step. With the quasi-monotone
  limiter, clipping the cubic interpolant's undershoot beside a sharp,
  near-zero minimum only ever adds mass, so the limiter's creation is
  one-signed wherever a tracer is patchy (cirrus, a cold model top, aerosol
  near a source); the proportional factor then took that mass back in
  proportion to the tracer everywhere, draining whatever smooth, large-mass
  region the same species happened to hold elsewhere even though that
  region's own transport was essentially exact.
- The Dinosaur backend now applies the IFS's local (Bermejo & Conde 2002,
  MWR 130, 423; Diamantakis & Flemming 2014, Eqs. 5-6) fixer inside the
  semi-Lagrangian transport step itself, ahead of the existing proportional
  one: it removes the mass error where the high-order (quasi-cubic,
  quasi-monotone) solution departs from a low-order (linear, unlimited)
  interpolation of the same input field along the same departure points —
  at the sharp features that produced it, not everywhere in proportion to
  the tracer (``dycore.local_mass_fixer``, default ``true``;
  ``jcm/dycore/dinosaur/tracer_mass_fixer.py``). The proportional fixer
  still runs afterwards, now closing only the small remainder this
  correction's own weights could not absorb plus the pressure change
  between the transport and the end of the step.
- On a short CPU case (two T21 grids, one SL step from the dycore's own
  random-seeded rest-atmosphere-plus-noise state), a patchy species' limiter
  creation reaches ~2 %/step after a few steps of wind spin-up — the same
  order as the 0.44 %/step (``qi``) and 0.22 %/step (coarse sea salt)
  measured on a real T63L47 JAM state — and the local fixer reduces the
  residual left for the proportional pass by roughly 40-50 % at those early
  steps, while a smooth, large-mass species in the same composition (whose
  own high- and low-order interpolants already agree almost everywhere) has
  its residual drop to round-off. The Eulerian core (SPEEDY) is unchanged
  and bit-identical. See :doc:`design/tracer_mass_conservation`.

ECHAM middle-atmosphere hyperdiffusion leaves the zonal mean alone
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- ``DiffusionFilter.echam_lmidatm`` — what ``diffusion.kind=auto`` selects on
  the L47/L95 hybrid grids — no longer diffuses the zonal-mean (m = 0)
  coefficients, at any level, as ECHAM's ``hdiff`` does under ``lmidatm``
  (``mo_hdiff.f90``; ``diffusion.diffuse_zonal_mean``, default ``null`` = the
  profile's choice). The ∇² of the top levels was smoothing the zonal-mean
  jets and temperature of the mesosphere. **Changes results** at the top
  levels of every L47/L95 configuration (small: the summer-cap temperature
  within 1 K and the jet within 2 m/s over the first four days). The SPEEDY
  default is unchanged. ECHAM's other ``lmidatm`` branch, the Courant-number
  damping ``damhih``, guards Eulerian leapfrog advection and is not ported.

The packaged T63L47 ozone declines through the mesosphere
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- ``forcing.ozone_file: auto`` resolves the packaged
  ``jcm/data/bc/t63/ozone.nc`` at T63L47. It was a CAM6chem climatology whose
  source stops near 4 hPa, held constant above it, so the top nine L47 levels
  carried 7.4 ppmv up to the 1 Pa lid (the FZJ CMIP7 bundle the ``ma-*``
  presets name has 0.19 ppmv there). It is now the zonal mean of that bundle
  (FZJ CMIP7 2005–2014), so every T63L47 preset carries one ozone profile;
  ``interpolate_ozone`` refuses a source that stops below the model top
  (``allow_top_clamp`` to clamp on purpose).
- **Changes results** in ``t63-echam-1m``, ``t63-echam-2m``,
  ``t63-echam-rrtmgp`` and the other T63L47 presets left on ``auto``: their
  mesosphere was 60-80 K warmer than the JAM member's (#1029). From the
  January warm state, the JAM preset run with the old file held its summer
  polar cap at 229 K (1 Pa) and 297 K (4.3 Pa) where the bundle gives 164 K
  and 217 K; the 2M preset with the bundle gives 160 K and 218 K. The
  stratospheric maximum is about 10 % lower in the FZJ climatology than in
  CAM6chem.

ECHAM surface albedo and frozen-surface saturation
""""""""""""""""""""""""""""""""""""""""""""""""""

- The ECHAM surface albedo now follows ECHAM 6.3 tile by tile instead of fixed
  per-type constants (#672). Land is JSBACH's broadband scheme
  (``update_land_surface_fast``): the snow-free background ``alb``, brightened
  by the prescribed ``snowc`` snow cover towards a temperature-dependent snow
  albedo (0.4 at the melting point to 0.8 five kelvin below), snow masked by
  forest, and a glacier albedo (0.75-0.85) on ice sheets — where the constant
  0.15/0.25 used to put Antarctica and Greenland at ~0.2. Sea ice is
  ``update_albedo_ice``, effectively its cold bare-ice 0.75 while the ice
  temperature is prescribed at ``min(SST, ctfreez)``; open water carries ECHAM's
  zenith-angle-dependent direct-beam albedo with the 0.07 diffuse albedo.
  Over a 5-day January ``t63-echam-1m`` A/B the global planetary albedo rises
  **0.274 → 0.300-0.302** and the absorbed solar radiation at TOA falls by
  **9.1-9.6 W/m²** (ice sheets 0.22 → 0.85 surface albedo; snow-covered NH land
  0.22 → 0.50-0.64). See :doc:`science/surface`.
- The surface saturation humidity of every ECHAM tile (and of the
  lowest-level air in the surface-layer Richardson number) is taken over ice
  at and below the melting point and over water above, as ECHAM's ``tlucua`` table
  does, instead of the Sundqvist mixed-phase blend; the latent heat in the
  surface-layer buoyancy switches with the air temperature. The reported
  latent heat flux is ``alhs·E`` over sea ice and carries the sublimation share
  of the snow-covered fraction over land, and snow-covered land evaporates at
  the potential rate (JSBACH's land wetness ``s + (1 − s)·w``).
- New optional static forcing fields ``forest`` and ``glac``
  (``ForcingData.forest_fraction`` / ``glacier_fraction``) carry the land
  cover the land albedo reads; the bundle builders write them from ERA5
  ``cvh`` and the permanent-snow mask, and every published forcing bundle
  carries them from the pinned mirror commit on. A bundle without them loads
  with both ``None`` (no forest masking; ice sheets keep their ERA5
  background albedo of ≈0.8). ``snowc`` is the snow-covered
  fraction of the non-glacier land, so the snow-covered share of the land
  is ``glac + (1 − glac)·snowc`` (``jcm.forcing.land_snow_cover``, also
  read by the JAM dust snow gate). Forcing files now also carry ``lsm``, the
  land share, and every regrid of the land-surface channels (bundle
  builders, runtime upsampler, pySES column sampler) weights each by the
  part of the cell it describes — ``glac`` and ``stl`` by the land,
  ``forest``, ``snowc``, ``alb`` and the soil wetness by the non-glacier
  land — so
  coastal and ice-margin cells are no longer diluted by their ocean or
  glacier neighbours. On pySES this changes the coastal columns of every
  run on the packaged T63 forcing. SPEEDY reads the same fields through the
  same helpers (``jcm.forcing.land_snow_cover`` / ``land_wetness``): with a
  glacier map its land tile counts the glacier as fully snow covered and
  fully wet; without one (the T30 climatology) nothing changes.
- The radiation solves with the surface albedo and emissivity of its solve
  step and publishes those in ``radiation.surface_*``, held between solves,
  so the published albedo, reflected flux and heating stay one solve's
  under ``radiation_interval`` sub-stepping.
- **Breaking:** ``SurfaceOpticsParameters`` holds the albedo constants in a
  nested ``EchamSurfaceAlbedoParameters`` (``albedo=``) and keeps only the
  three emissivities at the top level; the six ``*_albedo_vis``/``*_albedo_nir``
  fields are gone. The packaged ``jcm/data/bc/t63/forcing.nc`` — the pySES
  backend's default forcing — stores ``snowc`` as the jcm cover fraction
  ``min(1, SWE/sd2sc)`` with a seasonal cycle (the data-mirror ERA5 monthly
  climatology, zero on glaciers) where it held one January ECHAM snow water
  equivalent in metres for every month, and gains ``forest``/``glac`` from
  the ECHAM surface file. Everything reading ``snowc`` from that file sees
  the change: the ECHAM albedo and land latent heat, the JAM dust snow gate,
  and SPEEDY's snow albedo if pointed at it.

ECHAM boundary-layer stability is moist and cloud-weighted
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- The TTE-TKE vertical diffusion forms the interior Richardson number and the
  buoyancy term of its TKE budget from ECHAM6.3's one ``zbuoy``
  (``vdiff.f90`` l.658-700, 777-799): the liquid-water potential temperature
  and total water of the adjacent levels, averaged to the interface by layer
  mass and weighted by the interface's cloud cover with the ``ua``-table
  saturation humidity, over the squared shear floored at ECHAM's
  ``zepshr = 1e-5``. A saturated cloudy layer mixes on its moist-adiabatic
  stability; the humidity enters even where there is no cloud. The surface
  layer's bulk Richardson number takes the lowest level's cover into the same
  multipliers on every tile (``precalc_land``/``_ocean``/``_ice``). **Changes
  results** for every ECHAM configuration. A 10-day ``t63-echam-1m`` A/B from
  the spun-up state (``dev`` at 40701518, 40 instantaneous snapshots each):
  the interior stability alone moves most of it, the surface layer's cover
  very little (PBL height 200.3 against 200.5 m, lowest-level condensate 53.7
  against 54.4 mg/kg).

  ==============================================  =============  =============
  global mean, days 0-10                          before         after        
  ==============================================  =============  =============
  PBL height (m)                                  186.7          200.3        
  total cloud cover                               0.566          0.527        
  low cloud cover (below 680 hPa)                 0.332          0.290        
  lowest-level cloud cover                        0.176          0.158        
  lowest-level condensate (mg/kg)                 57.8           53.7         
  latent heat flux (W/m²)                         65.2           67.1         
  sensible heat flux (W/m²)                       23.4           23.4         
  convective / stratiform precipitation (mm/d)    1.96 / 0.65    2.01 / 0.63  
  TOA shortwave reflected (W/m²)                  102.9          98.6         
  outgoing longwave (W/m²)                        246.0          246.6        
  unstable interior interfaces                    3.0 %          1.3 %        
  ==============================================  =============  =============

  The larger mixing leaves the model columns less unstable: in the lowest six
  interfaces the unstable fraction falls from 21.6 % to 9.8 %. The ECHAM 1-day
  T21L16 trajectory moves by 13 % (normalized RMS) in specific humidity, 1.5 %
  in ``v``, 1.1 % in ``u`` and 0.03 % in temperature, almost all of it the
  humidity in the Richardson number rather than the cloud weighting. The
  whole-model RCE column evaporates 1.20 mm/d instead of 1.01 and its TOA net
  falls from 47.9 to 38.4 W/m² (days 40-80); its bounds are re-derived in
  :doc:`design/rce_testbed`. See :doc:`science/vertical_diffusion`.
- **API:** ``TteTkeVerticalDiffusion`` requires the ``clouds`` diagnostic,
  ``VDiffState.cloud_fraction`` is required, ``prepare_vertical_diffusion_state``
  and ``vertical_diffusion_scheme`` take ``cloud_fraction`` after ``qi``, and
  ``compute_richardson_number`` takes the state; see :doc:`v2_to_v3`.

Moist dynamics: condensate loading and one tracer contract
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- The hybrid dynamical core's virtual temperature now carries condensate
  loading as well as moisture,
  ``Tv = T (1 + (Rv/Rd - 1) q - sum(q_condensate))``, and the geopotential
  handed to physics is built from that same virtual temperature. This matches
  ECHAM6 (``dyn.f90::ztv`` and ``physc.f90::ztvm1``). The condensate set is
  whatever the active composition declares out of ``qc``/``qi``/``qr``/``qs``;
  including prognostic rain and snow is a deliberate departure from ECHAM6,
  which carries no prognostic precipitation. Pure-sigma (SPEEDY)
  configurations keep a dry dynamics — only their physics geopotential
  changes.
- **Breaking for dycore-native saved state:** every mass mixing-ratio tracer
  (cloud condensate, aerosol mass, gas mass) now crosses the Dinosaur boundary
  as the dimensionless kg/kg value rather than being nondimensionalised as
  g/kg, the same contract specific humidity received above. The dynamics reads
  condensate directly for the loading term, so a scaled store would suppress
  it by 1000x. Values in a checkpoint written before this release are 1000x
  smaller than the new convention; multiply them by 1000, or start from a
  gridpoint ``PhysicsState``, which is unaffected. Tracers declaring
  ``nondimensionalize=False`` (number concentrations, VMRs) are unchanged.
  The rescale is behaviourally neutral on its own — transport, filters and the
  modal round trip are all linear in the tracer.

``set_constants`` reaches the JAM and tropopause modules
""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- ``jcm.constants.set_constants(...)`` now propagates into the JAM aerosol
  activation, sedimentation, dry-deposition, ice-nucleation and
  aqueous-chemistry schemes, the TTE-TKE vertical-diffusion closure, the
  emissions preparation step and the WMO-tropopause diagnostic. All of these
  captured constants at import time — as a value import, as a reference to the
  singleton object, or by evaluating ``c.<name>`` in a module-level constant or
  a default argument — and so silently kept Earth values while the rest of the
  model used the override (#772). A run with a non-default ``grav``, ``cpd``,
  ``m_air``, ``r_universal`` or ``ak`` composing any of those terms therefore
  **changes results**: it was computing with a mixed constant set before.
  Overrides must still be applied before the model is built (a constant read
  inside a jitted term is fixed when that term is traced), and constants
  internal to ``mam4-jax`` remain outside jcm's control.

ARG activation with local-state transport coefficients
""""""""""""""""""""""""""""""""""""""""""""""""""""""

- ARG droplet activation uses CAM ``ndrop.F90``'s temperature- and
  pressure-dependent vapour diffusivity and air conductivity, and CAM's fixed
  Kelvin coefficient, in place of sea-level constants that over-activated by
  ~4 % at 900 hPa rising to ~18 % at 500 hPa. **Changes results** for every
  JAM configuration (fewer activated droplets aloft) (#679).

Convective-type cloud inhomogeneity
"""""""""""""""""""""""""""""""""""

- The radiation's liquid cloud inhomogeneity now follows the previous step's
  convective type, as in ECHAM ``mo_cloud_optics.f90``: 0.8 without
  convection and for deep/shallow/mid-level convection, 0.4 in shallow
  columns whose liquid sits below the convective cloud top (``ktype = 4``,
  which the 1M cloud scheme sets from ECHAM's ``clwprat`` test). The ice
  factor is separate: 0.8, except 0.7 in the JAM composition (ECHAM-HAM's
  2M + ARG value). **Changes results** for 1M configurations (thinner
  trade-cumulus liquid optically, a weaker SW cloud radiative effect there)
  and for JAM (optically thinner ice cloud); the other 2M configurations are
  unchanged, since ECHAM's 2M scheme never re-types.
  **Breaking for direct callers:** ``RadiationParameters.cloud_inhomogeneity``
  is replaced by ``cloud_inhomogeneity_liquid``,
  ``cloud_inhomogeneity_liquid_convective``,
  ``cloud_inhomogeneity_liquid_shallow`` and ``cloud_inhomogeneity_ice``.
  ``convection.cloud_top``/``cloud_base`` now carry the updraft's level
  indices (top-first physics axis) instead of zeros (#870).

Cloud droplets: effective radii from the current state, one 1M droplet number
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- RRTMGP and the NN emulator form the droplet and crystal effective radii
  inside the radiation call from the step's in-cloud condensate and
  droplet/crystal number, as ECHAM's ``mo_cloud_optics.f90::cloud_optics``
  does, clamped to the RRTMGP table range (2.5-21.5 µm droplets, 5-90 µm
  crystals). The radii used to reach radiation one step late through the
  ``clouds`` carry, with 0 meaning "not provided" and an 11 µm / Moss-Foot
  fallback substituted per cell, so a cell that turned cloudy between steps
  radiated with the fallback (#929). The 2M configurations (SPA and JAM) use
  the prognostic ``qnc``/``qni`` with the Peng & Lohmann breadth factor and
  the Lohmann (2008) plate crystal radius; the 1M configurations the Martin
  et al. continental/maritime breadth factor and the Moss/Foot crystal radius.
- The 1M droplet number, for the radiation and for the 1M autoconversion
  alike, is ECHAM's prescribed ``acdnc`` (80 cm⁻³ over sea, 180 cm⁻³ over
  land below 800 hPa, falling to 20 cm⁻³ aloft) times the MACv2-SP Twomey
  factor, from one shared call (``cloud_utils.prescribed_droplet_number``).
  The 1M autoconversion used a uniform 100 cm⁻³ × Twomey factor (#936). The
  Twomey factor stays on the autoconversion, which MPI-ESM1.2 does not do
  (#932).
- **Changes results.** Over days 5-10 of a ``t63-echam-1m`` A/B the two
  changes together raise the global-mean TOA net by **3.4 W/m²**
  (radiation alone: 2.1): reflected SW −4.1 W/m², SW cloud radiative effect
  +4.1, LW cloud radiative effect −0.6, OLR +0.7 W/m², liquid water path
  **−9.0 g/m² (−16 %; −32 % over ocean)**, cloud cover −0.35 %, precipitation
  unchanged. Fewer droplets make larger droplets for the radiation and a
  faster Beheng autoconversion. On ``t63-echam-2m`` the radius change moves
  TOA net by less than the 0.1 W/m² run-to-run spread (OLR +0.18 W/m², LW
  cloud radiative effect −0.19 W/m²). ``clouds.r_eff_liq`` /
  ``clouds.r_eff_ice`` are now written by the radiation term (the radii it
  used; 0 where the phase is absent) rather than by the microphysics. The
  COSP simulators and the AeroCom cloud diagnostics, which read the
  post-microphysics condensate, form the radii of that condensate with the
  same law (``cloud_optics.post_physics_effective_radii``) instead of
  reading ``clouds.r_eff_*``.
- **Breaking:** ``MicrophysicsParameters.base_cdnc`` and
  ``resolve_effective_radii`` are removed, and ``radiation_scheme_rrtmgp`` /
  ``radiation_scheme_emulated`` require ``r_eff_liq_um`` / ``r_eff_ice_um``
  (form them with ``jcm.physics.radiation.cloud_optics.radiation_effective_radii``).

RCE initial state seeds a mixed sub-cloud layer
"""""""""""""""""""""""""""""""""""""""""""""""

- ``jcm.rce.rce_initial_state`` now seeds a dry-adiabatic, well-mixed
  sub-cloud layer below ``mixed_layer_top_m`` (default 800 m). This changes
  results for any RCE case composing ``TiedtkeConvection``: ECHAM's ``cubase``
  trigger finds no cloud base at all in a sounding running at ``lapse_rate``
  to the surface. Pass ``mixed_layer_top_m=0.0`` to restore the previous
  profile; see :doc:`design/convective_trigger_soundings` for the reasoning.

The whole-model RCE testbed runs RRTMGP
"""""""""""""""""""""""""""""""""""""""

- ``rce_test.py::TestRceWholeModelTiedtke`` now integrates ``echam_physics()``
  with RRTMGP (it ran the idealized grey scheme, whose atmosphere cools by
  7 W/m² and whose lowest level fogs under the ECHAM 1M) and pins the
  column's equilibrium from seven trajectories (six perturbed by 1e-4 K of
  initial noise) and up to four 40-day windows: P/E 0.958-1.001, Tiedtke in
  0.98 of the steps, column water steady to 0.05 mm/d, a clear lowest level. No public API changes; see
  :doc:`design/rce_testbed` for the configuration, the bounds and their
  provenance. The column is finite for the 200 days run under jax-rrtmgp
  0.5.0 and is overcast (total cloud cover 1.0).

Grey two-stream shortwave conserves energy
""""""""""""""""""""""""""""""""""""""""""

- The grey scheme's shortwave now delta-scales its optical properties
  (delta-Eddington, Joseph et al. 1976), scatters the direct beam into the
  diffuse streams with the exact two-stream source solution (Meador & Weaver
  1980; Toon et al. 1989) and joins the layers with the adding method, as the
  RRTMGP solver does. Before, the scattered part of the direct beam was dropped
  wherever a forward-scattering cloud met a high sun, and the missing flux was
  booked as absorption: a thick non-absorbing cloud reflected nothing and heated
  instead. A ``tau = 82`` liquid cloud under an overhead sun now reflects 88 %
  of the incident flux (4e-36 before), and with no absorption the column closes
  its energy budget to float32 round-off (#855). **Changes results** for every
  configuration on the grey radiation (the ``echam_physics()`` default): cloudy
  columns reflect far more and heat far less in the shortwave. The
  ``echam_t21l16_1day`` composable-physics reference is regenerated.
  ``layer_reflectance_transmittance``'s ``T_dir`` is now the diffusely
  transmitted fraction of the beam; the unscattered ``exp(-tau/mu0)`` is no
  longer included.
- New diagnostic ``convection.precip_floor_source`` [kg m-2 s-1]: the water
  the Tiedtke scheme creates where ``cuflx`` floors a negative convective rain
  flux, i.e. where the downdraft takes up more rain than the re-run updraft
  generates. ECHAM behaves the same way; the floor is kept and its source
  tracked (#912). A column water budget closes as
  ``E - P + precip_floor_source``. The grey RCE column reaches this regime
  once its clouds reflect, at ~0.06-0.09 mm/d.

JAM cloud-borne aerosol in ice cloud follows ECHAM-HAM
""""""""""""""""""""""""""""""""""""""""""""""""""""""

- The JAM cloud-borne exchange activated aerosol into its cloud-borne phase by
  ARG droplet activation under any cloud, including cirrus and the 198 K ice
  cloud of the austral-winter polar vortex. That phase is neither advected nor
  sedimented. The upper-level ice cloud swept the aerosol out of the air
  passing through it and released it as thin, concentrated layers where the ice
  evaporated. The semi-Lagrangian limiter then grew those layers, with mass
  taken from the boundary layer by the global fixer (#1062).
- From the January state on dev, sea salt above 300 hPa reached 30-230 mg/m²
  at 40-60°S and 12-300 mg/m² over the polar cap by days 40-140. Once the
  vortex formed, about half of every aged mode's global column sat above
  300 hPa.
- The in-cloud aerosol is now split between liquid and ice by the ice share of
  the condensate, as ECHAM-HAM splits it (``mo_ham_wetdep.f90``,
  ``nwetdep = 3``):

  - the liquid part is ARG activation;
  - the ice part is HAM's ``ic_scav_nuc`` rule, one aerosol particle per ice
    crystal, largest mode first, using the two-moment scheme's crystal number.

- Crystal-poor cirrus and vortex ice now hold next to nothing. Their reservoir
  drains to the interstitial phase. Crystal-rich convective anvils still take
  up the coarse and much of the accumulation mode for their snow to remove.
- Wet deposition removes the droplet-held part at the liquid conversion and
  the crystal-held part at the ice conversion. Aqueous sulfate forms on the
  droplet-held cloud-borne number only and is removed with the droplet-held
  part.
- Over 155 days from the January state, polar-cap sea salt above 300 hPa stays
  at or below 0.1 mg/m² and the #1027 jets and vortex are kept.
- A run started from a warm state built before this change carries a
  spin-up pulse of aerosol into the tropical tropopause and lower
  stratosphere, gone after about 50 days. Calibration windows should start
  from states spun up under the new rule. See
  :doc:`design/jam_cloud_borne_ice_phase` (#1066).

JAM in-cloud impaction scavenging follows ECHAM-HAM
"""""""""""""""""""""""""""""""""""""""""""""""""""

- JAM's stratiform in-cloud removal was nucleation scavenging only. Cloud
  droplets and ice crystals now also collect interstitial aerosol by
  impaction, ECHAM-HAM's ``ic_scav_imp`` (``nwetdep = 3``, Croft et al.
  2010). The droplet and plate collision tables are read at the two-moment
  scheme's droplet and crystal effective radii and its crystal number, and
  the collected aerosol is removed with each phase's condensate-to-precipitation
  conversion.
- Three defects of the r7492 lookup are corrected: droplet-axis node 6 reads
  0 µm instead of 30 µm, the two off-diagonal interpolation corners are
  swapped, and above 50 µm the plate index brackets the wrong nodes.
  ``physics.jam_incloud_impaction=ham_r7492`` keeps the compiled r7492 lookup;
  ``none`` turns in-cloud impaction off.
- The two-moment microphysics publishes its own in-cloud droplet and crystal
  effective radii as the output fields ``reffl`` and ``reffi`` (µm).
- It is a minor sink. Impaction alone removes coarse dust on a timescale of
  decades and coarse sea salt of 200-340 days, at most 0.2 % of their
  removal. In 30-day January and July windows the dust lifetime moved by
  −0.06 and +0.07 days, within the runs' chaotic spread. See the in-cloud
  impaction section of :doc:`science/aerosol` (#1067).

Convective scavenging follows ECHAM-HAM
"""""""""""""""""""""""""""""""""""""""

- The convective tracer transport's in-plume scavenging takes ECHAM-HAM's
  parameters, inputs and processes. Each aerosol mode carries HAMMOZ's
  convective in-droplet fraction ``csr_conv`` of the M7 class it corresponds
  to (accumulation 0.99, coarse 0.99, Aitken 0.60, primary carbon 0.20;
  dust and sea salt, carried in MAM4's soluble modes, take 0.99). That share
  joins the condensate once where the aerosol meets cloud; each cloudy level
  removes from it HAMMOZ's precipitation efficiency ``peff =
  pmrateprecip/pmwc``; and the removed aerosol is released where the
  convective precipitation evaporates (``prevap``), as is the aerosol the
  convective carrier washes out below cloud. HAMMOZ's own bookkeeping
  (removal from the unscavenged updraft concentration, the total-flux
  overwrite and ``xt_conv_massfix``) is not ported: it drops the
  compensating subsidence and drives tracers negative, where the closed
  plume budget used here conserves exactly and stays positive; see
  :doc:`science/aerosol`. ``TiedtkeConvection`` publishes the two new
  interface fields ``convection.precip_efficiency`` and
  ``convection.precip_evap_fraction``. **Changes results** for every JAM
  configuration with convective transport: soluble aerosol reaches the
  convective outflow at about 1 % of its boundary-layer concentration
  instead of ~10⁻⁵ (``scm_check.py`` failed "soluble also lofted but less",
  #923), fresh primary carbon is now scavenged in convective cloud (it was
  not), and Aitken-mode aerosol is scavenged less (#928). **Breaking for
  direct callers:** ``ConvTransportParameters.scav_ratio`` is replaced by
  the per-tracer ``csr_conv``, ``ConvectiveTracerTransport``'s
  ``scav_weights`` by ``csr_conv``, and ``convective_tracer_tendency``
  takes ``csr_conv``, ``precip_efficiency``, ``plume_condensate`` and
  ``evap_fraction``.

Lohmann 2M utility fields are ECHAM's
"""""""""""""""""""""""""""""""""""""

- Four fields of the two-moment cloud scheme now follow ECHAM6.3-HAM2.3
  (#942). The snow Reynolds number of riming divides by the viscosity of air
  ``pviscos`` (``mo_cloud_utils.f90``, line 132) instead of the thermal
  conductivity of air, which was ~1400 times larger and held the collection
  efficiency of droplets by snow at its 0.01 floor; it is now ~0.8. The ice
  fall-speed factor is ``paaa = (p/30000)^-0.178·(T/233)^-0.394`` (line 129)
  instead of ``(1.3/ρ)^0.4``, so cloud ice falls 30-35 % slower aloft. The
  turbulent updraft of the phase and Wegener-Bergeron-Findeisen criteria is
  ``100·fact_tke·√TKE``, zero at the lowest level
  (``mo_cloud_micro_2m.f90``, lines 814-815), instead of ``√(2·TKE)``. The
  threshold's ice radius is ``0.9·r_eff``
  (``effective_2_volmean_radius_param_Schuman_2011``) instead of the plate
  radius ECHAM uses only for aggregation, which was up to three times
  smaller. **Changes results** for every 2M configuration, including JAM.
  Over days 5-10 of ``t63-echam-2m`` runs restarted from a 30-day spin-up of
  the preset, global liquid water path falls from 60.6 to 41.0 g/m² (the
  supercooled part from 42.7 to 23.8), ice water path rises from 2.95 to
  3.4 g/m², large-scale snowfall rises 2.6-fold, total cloud cover falls by
  3.4 points, the shortwave cloud effect weakens by 7.5 W/m² and the
  longwave one by 3.6 W/m², and net TOA radiation rises by 3.7 W/m². The
  riming viscosity accounts for most of the liquid and snowfall change. Ten
  days measure the immediate response, not a new climate; the release-matrix
  bands of the ``echam-2m`` and ``echam-jam`` members shift accordingly. See
  :doc:`science/clouds_microphysics`.

Lohmann 2M detrained ice carries ECHAM's crystal number
"""""""""""""""""""""""""""""""""""""""""""""""""""""""

- Convectively detrained condensate in the two-moment cloud scheme follows
  ECHAM6.3-HAM2.3's section-1 and section-4 rules (#941). Detrained ice
  carries the crystal number ``znidetr`` at the temperature-parameterised
  radius ``zrid`` (``mo_cloud_micro_2m.f90``, lines 945-983) and joins the
  cell after that step's ice sedimentation (lines 1227-1252), instead of
  arriving without crystals and sedimenting at the old number in the same
  step. The whole detrained condensate is split into ice and liquid by the
  Wegener-Bergeron-Findeisen criterion ``lo2``, with the fusion-heat
  correction (lines 1276-1317), instead of the Tiedtke split at the melting
  point. The ICNC diagnosis inverts the ice mass at ``zrid`` instead of the
  radius of the existing ice (line 1511). The number-tracer tendencies are
  taken against the unclipped tracers (lines 1780-1781, 3625-3628), so an
  out-of-range crystal or droplet number no longer persists from step to
  step.
- The DeMott (2010) INP number is converted from standard to ambient air
  density, and mixed-phase freezing creates no more crystals than there are
  droplets. (Under JAM the mixed-phase freezing is now ECHAM-HAM's; see the
  next entry.)
- **New output:** ``clouds.conv_detrainment_qc`` and
  ``clouds.conv_detrainment_qi`` [kg kg⁻¹ s⁻¹], the condensate the Tiedtke
  scheme detrains each step, in its own phase split.

- ``demott2010_inp`` takes the ambient air density as a third positional
  argument.
- **Changes results** for every 2M configuration, including JAM. Over days
  5-10 of ``t63-echam-2m`` runs restarted from a 30-day spin-up, global ice
  water path rises from 3.4 to 27.1 g/m² (observed about 27), the longwave
  cloud effect from 14.1 to 24.4 W/m², the shortwave one strengthens from
  -38.8 to -44.7 W/m², liquid water path falls from 41.2 to 30.5 g/m², and
  net TOA radiation rises by 4.0 W/m². Under JAM (``ma-t63-l47``, ten days
  from a cold-started state) ice water path rises from 1.2 to 6.8 g/m², the
  longwave cloud effect from 14.0 to 17.2 W/m², and the mixed-phase
  condensate stays mostly liquid. Glaciation remains too warm, cold ice
  cloud holds too many crystals, and liquid water path lies below the
  observed range; the retune left these defaults unchanged
  (:doc:`design/jam_aerosol_retune`). The release-matrix bands of the
  ``echam-2m`` and ``echam-jam`` members shift accordingly. See
  :doc:`science/clouds_microphysics`.

ECHAM physics saturation is ECHAM's Sonntag (1990)
""""""""""""""""""""""""""""""""""""""""""""""""""

- Every ECHAM scheme takes its saturation vapour pressure from
  ``jcm.physics.thermodynamics``, which evaluates the Sonntag (1990) fit
  ECHAM's lookup tables hold, with the table ECHAM reads at each site
  (#956): ice at and below the melting point and water above (``ua``) for
  Tiedtke-Nordeng convection, the TTE-TKE vertical diffusion, the surface
  tiles and the 2M ice saturations; water at all temperatures (``uaw``) for
  the 1M rain evaporation and the 2M water saturations; ECHAM's ``lo2``
  choice between the two for the cloud cover and the 2M condensation. The
  1M's condensation takes the same ``lo2`` choice (see the 1M entry
  below). The Tetens forms it replaces were up to 0.15 % off between 273
  and 330 K, 1.2-2.4 % between 238 and 273 K and 8-16 % between 200 and
  238 K. ``qs`` is ECHAM's ``x/(1 − vtmpc1·x)`` with
  ``x = MIN(es·rd/rv/p, 0.5)``, so the ratio is ``rd/rv`` (0.62196),
  consistent with ``vtmpc1``, rather than ``c.eps``.
- Tiedtke-Nordeng's saturation adjustment is ECHAM's ``cuadjtq`` (#957): one
  Newton step clipped by ``kcall``, then one unclipped refinement where the
  first step moved. It matches ECHAM's compiled routine to rounding.
- **Changes results** for every ECHAM configuration. Evaluated term by term
  on one saved T63 state, the diagnosed cloud fraction of levels colder than
  238 K, where the ice fit now sits 1.3-9 % above the old one, falls from
  2.2 % to 0.8 % (1M preset) and from 3.1 % to 2.4 % (2M preset); the cloud
  microphysics tendencies move by 10 % (1M) and 18 % (2M) RMS, 32-48 % below
  238 K, the convection's by 15 % and the vertical diffusion's moisture
  tendency by 0.6 %. Over days 5-10 of ``t63-echam-1m`` / ``t63-echam-2m``
  runs restarted from 30-day spin-ups of each preset, the global net TOA
  radiation goes from −10.26 to −9.71 / 8.62 to 8.79 W/m², the shortwave
  cloud effect from −78.4 to −76.5 / −38.5 to −38.1 W/m², the longwave one
  from 34.6 to 33.1 / 13.7 to 13.3 W/m², liquid water path from 129.9 to
  127.1 / 41.0 to 40.5 g/m², ice water path from 16.6 to 16.1 / 3.51 to
  3.57 g/m², total cloud cover from 71.6 to 71.0 / 66.0 to 65.9 %, and
  precipitation from 2.52 to 2.53 mm/day (1M; the 2M's stays at 2.66);
  humidity at
  200 hPa rises by 2 / 3 % (by 2.4 / 3.3 % in the tropics), and no
  band-mean upper-tropospheric temperature (90-60-30° bands) moves by more
  than 0.07 K. Rebuilds of this change that differ only at the 1e-4 level
  spread by 0.3 / 0.06 W/m² in net TOA radiation over the same window,
  which is the noise of these numbers. Ten days measure the immediate
  response, not a new climate; the release-matrix bands of every ECHAM
  member shift (#943). These numbers compare dev at ``f3780690``, before the
  cloud-droplet (#929, #936) and detrained-ice (#941) entries above, with this
  change at ``b56ceebf`` (term by term, and the 1M runs) and at ``5ad09de1``
  (the 2M runs).
- Unchanged, bit for bit: SPEEDY, Held-Suarez, Betts-Miller and the RCE
  testbed, JAM's ARG activation, MAM4 humidity and ice nucleation, the public
  relative-humidity diagnostic, the AeroCom diagnostics and the initial-state
  injectors.
- **Breaking:** ``jcm.physics.convection.tiedtke_nordeng.adjustment`` is
  removed; ``cuadjtq``, ``cuadjtq_newton`` and ``cuadjtq_newton_evap`` live in
  ``tiedtke_nordeng.cuadjtq``, the last two without ``n_refine``.
  ``convection.saturation`` no longer carries the ``cuadjtq`` helpers or
  ``saturation_specific_humidity_and_derivative``,
  ``tiedtke_nordeng.tiedtke_nordeng`` no longer re-exports a Tetens
  ``saturation_vapor_pressure``, ``thermodynamics`` drops its Tetens
  constants, and ``clouds.sundqvist`` its two ``saturation_vapor_pressure_*``
  functions; ``surface.echam.AtmosphericForcing`` takes a required
  ``surface_pressure``.
  See :doc:`v2_to_v3` and :doc:`science/constants`.

The ECHAM 1M cloud scheme is ECHAM6.3's ``cloud``
"""""""""""""""""""""""""""""""""""""""""""""""""

- ``Echam1MMicrophysics`` runs ECHAM6.3's ``mo_cloud.f90::cloud`` (r7492)
  section by section, in ECHAM's order, at every level of one top-down
  column sweep (#940). Its condensation is driven by the step's increments,
  ``zqcdif = (Δq − Δq_sat)·paclc`` with the cloudy part saturated at the
  anchor (``mo_cloud.f90`` l.696-750), so partial cloud evaporates only where
  the increments dry it, not by a relaxation of the grid mean toward
  saturation. ``lo2`` is ECHAM's binary phase switch, evaluated at
  ``ptm1 + ptte·dt`` with the sedimented ice and again in section 5.4
  (l.647-650, 763-764); it selects the latent heat, the ice or water
  saturation and the phase of new condensate. The sweep carries snow
  sublimation (l.442-507), homogeneous freezing of cloud water at and below
  ``cthomi`` (l.821-828), Bigg and contact freezing (l.832-885, #939), a
  clear cell that gains condensate acting as cloudy for the microphysics
  (l.800-810), the whole-box supersaturation check (l.754-784), the
  precipitating-fraction reset to the local cover (l.1129, 1177) and the
  return of condensate below ``ccwmin`` to vapour with the cover write-back
  (l.1264-1288). Melt, snow sublimation and rain evaporation are evaluated at
  the anchor, before condensation as in ECHAM, with ECHAM's caps, and
  sedimenting ice keeps ECHAM's ``EPSILON`` floor (l.583). The section-5
  bounds and phase split are shared with the 2M
  (``cloud_utils.sundqvist_condensation``) in the 2M's operation order. See
  :doc:`science/clouds_microphysics`.
- **Compared with the compiled Fortran.**
  ``jcm/physics/clouds/echam_fortran_reference_test.py`` runs jcm against
  numbers from ECHAM6.3's own routine, with its code unmodified and its
  saturation lookup tables replaced by the analytic formula they tabulate (the
  two agree to 3e-11 of each column's scale), compiled in a local harness (the
  ECHAM source is not in this repository), under ECHAM's constants. Every
  output passes on 42 designed and sampled columns, at T63 in float64 (41
  columns in float32; one tests exact melting point thresholds) under ECHAM's
  Sonntag saturation and under jcm's Tetens as a variant kept for localising
  disagreements, and at T31, T127 and T255 in float64. The 73 locals the
  harness records are compared under Sonntag at T63, in float64 and float32.
  Everything passes except three float32 locals recorded in
  ``jcm/data/test/echam_cloud_reference/known_gaps.json`` as strict expected
  failures: two Bigg/contact columns whose 4e-10 kg m⁻² s⁻¹ trace snow flux
  carries 0.4 % float32 error, and one 1.7e-16 melt remainder that flips a
  ``zclcpre`` test. Those columns pass in float64, and their float32 outputs
  pass.
- Where ECHAM's value is not smooth inside the range the model visits, it is
  kept exactly and the derivative is that of a named smooth surrogate (see
  *Reference-exact values with surrogate derivatives* under New capabilities):
  ``lo2``, the melt of cloud ice above ``tmelt``, the
  freezing of cloud water at ``cthomi``, the ice fall speed (a C1 parabola
  below 1e-7 kg m⁻³, superseding #887), the contact-freezing radius and the
  KK2000 gate. The widths are static fields of ``MicrophysicsParameters``; a
  width of 0 selects the reference derivative. The clear-cell test, the
  ``zclcpre`` reset, the ``ccwmin`` correction and the ``ub`` branch keep the
  reference derivative.
- ``MicrophysicsParameters`` is a flax dataclass. Its numeric fields, now
  including ``csecfrl`` and ``cthomi``, are differentiable leaves;
  ``cvtfall``, ``csecfrl`` and ``clwprat`` default to their truncation's
  values (entry below); ``autoconversion_scheme``, ``autoconversion_twomey``
  (on, as the droplet entry above describes) and the surrogate widths are
  static. **Breaking:** ``t_mix_min``, ``t_mix_max`` and ``d_epsilon`` are
  removed, ``smooth_ccraut`` and ``autoconversion_scheme`` are static, and
  ``cloud_microphysics_column_sweep`` takes the anchor and the increments as
  separate arguments. See :doc:`v2_to_v3`.
- **Changes results** for every 1M configuration. Over days 5-10 of
  ``t63-echam-1m`` runs restarted from a 30-day spin-up, the changes of this
  entry and of the cover, inputs and overlap entries below together (jcm
  66b0d11d against dev with #965 (7e14ec2f)) move the global net TOA
  radiation from −5.63 to +0.68 W/m²: the shortwave cloud effect weakens from
  −71.12 to −47.22 W/m² and the longwave one from 31.98 to 14.80 W/m²
  (OLR +17.56 W/m²). Liquid water path falls from 111.0 to 69.80 g/m²
  (−48.5 g/m² over ocean) and the liquid held below 273.15 K from 75.71 to
  23.81 g/m²; ice water path rises from 16.12 to 18.70 g/m². The supercooled
  liquid fraction of the condensate falls from 0.817 to 0.400 at 253-258 K
  and from 0.723 to 0.100 at 243-248 K. Total cloud cover
  (``radiation.total_cloud_cover``) falls from 70.53 to 55.25 %,
  precipitation rises from 2.545 to 2.645 mm/day (convective +0.132,
  large-scale −0.032 mm/day), column water vapour falls by 0.81 kg/m², and at
  300 hPa the humidity falls by 16 % and the temperature by 0.89 K. The
  lowest model level does not fog: its mean cover falls from 0.195 to 0.169.
  Runs of identical physics from the same state spread by at most
  0.19 W/m² in net TOA radiation, 0.30 W/m² in either cloud effect,
  0.9 g/m² in liquid water path, 0.26 % in cover and 0.006 mm/day in
  precipitation, which is the noise of these numbers. The branch members ran
  on one devbox host (NVIDIA A100 80GB PCIe, jax 0.10.2) because no Nautilus
  A100 could be scheduled, from the same spin-up checkpoints, overrides and
  package pins as the controls, which ran on Nautilus SXM4 nodes under jax
  0.10.1, so the spread, measured within one node type and jax version, does
  not strictly cover that boundary; the same configuration at the previous
  head (82c2f294, run on Nautilus) differs from these members by less than
  the spread for the 1M (the area with lowest-level cover above 0.9 apart)
  and by a few per cent for the 2M and JAM (2M in-cloud crystal number
  −1.9 %, large-scale precipitation +1.2-1.7 %), which bounds it. Ten days measure the immediate response, not a new
  climate; the release-matrix bands of every ECHAM member are regenerated
  after this change (#943).

The ECHAM cloud cover is ECHAM6.3's ``cover``; radiation masks it by condensate
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- ``SundqvistCloudFraction`` computes ECHAM6.3's ``mo_cover.f90::cover``
  (#940). The cover is ECHAM's exact ``1 − sqrt(1 − b0)`` with ``b0`` clipped
  to ``[0, 1]`` (``mo_cover.f90`` l.249-251): exactly 0 at or below the
  critical humidity and exactly 1 at saturation. The stratocumulus
  enhancement uses ECHAM's inversion search, from the lowest level up to
  ``jbmin``, enhancing only at or above ``jbmax`` (l.164-207, 234-247), with
  ``jbmin``/``jbmax`` derived from the model's own levels by ``sucloud``'s
  rule (``mo_echam_cloud_params.f90`` l.132-162; 40/45 on L47, 88/93 on L95).
  There is no stratospheric cutoff: ECHAM computes the cover at every level
  (``ktdia = 1``, ``physc.f90`` l.444). The derivatives of the clip and of the
  inversion stability test are those of named surrogates (``smooth_b0``,
  ``smooth_inv_thr``, static; 0 selects the reference derivative); the
  choice of inversion level keeps its zero derivative. The cover reads the
  state the physics receives, where ECHAM's reads the previous time level
  (``physc.f90`` l.543-548); :doc:`science/clouds_microphysics` records the
  difference.
- **Radiation sees the cover only where there is condensate**, as ECHAM's
  does (``mo_radiation.f90`` l.428-434): ``cloud_data.radiation_cloud_fields``,
  which RRTMGP, the grey two-stream and the emulator read, returns the
  step-start ``qc``/``qi`` clipped at zero and the cover zeroed where neither
  phase is positive. ``clouds.cloud_fraction`` itself is unchanged; COSP masks
  its cover with the condensate it is given.
- Compared with the compiled Fortran on 25 cover columns: all pass at T63 in
  float64 and float32 under Sonntag and Tetens saturation, and at T31, T127
  and T255 in float64.
- **Breaking:** ``CloudParameters`` is a flax dataclass built for a
  truncation (``CloudParameters.default(truncation=...)``,
  ``CloudParameters.for_grid(coords)``); ``inversion_z_max``,
  ``inversion_z_min``, ``cloud_top_pressure_pa``, ``epsilon``, ``t_mix_min``,
  ``t_mix_max``, ``smooth_inv_score`` and ``smooth_inv_depth`` are removed,
  ``csecfrl`` and ``nadd`` are added, and
  ``sundqvist.condensation_evaporation``, which had no production caller, is
  gone. See :doc:`v2_to_v3`.
- **Changes results** for every ECHAM configuration (measured with the 1M
  entry above and the inputs entry below).

The cloud schemes take ECHAM's anchor, increments and detrainment
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- The 1M and the Lohmann 2M receive the inputs of ECHAM's tendency-driven
  cloud routines (``physc.f90`` l.1073-1081; ``mo_cloud.f90`` l.706-730) from
  one helper, ``jcm.physics.clouds.cloud_inputs.cloud_scheme_inputs``: the
  anchor ``ptm1``/``pqm1``/``pxlm1``/``pxim1`` is the previous step's
  post-physics state; the increment is the dynamics of the last step plus
  ``dt`` times the running tendency of every term composed before the cloud
  scheme (radiation, vertical diffusion with its condensate change, the
  surface, convection); and the convective detrainment arrives by itself, as
  ECHAM's ``pxtecl``/``pxteci``, from ``clouds.conv_detrainment_qc`` /
  ``conv_detrainment_qi``. Large-scale ascent and cloud-top radiative cooling
  therefore condense in a partly cloudy cell in the step they happen. See
  :doc:`design/operator_split_physics`.
- ``DynamicalCore.after_physics_state(state, physics_tendency)`` returns the
  gridpoint state after the physics tendency and before the dynamics.
  ``Model`` records it each step in the physics carry slot
  ``_post_physics_state``, with a ``valid`` flag, when a composed term
  declares ``requires_post_physics_fields``, as the 1M and 2M terms do.
  Dinosaur applies the tendency through the same spectral projection its
  ``step`` uses; pySES adds the lumped forcing of its coupling step, which
  under ``lump_all`` and ``hybrid`` coupling (the shipped ne30 presets) forms
  every field of the anchor, so the GLL projection residual is not counted as
  dynamics in the temperature increment; the base class's default is the
  gridpoint forward-Euler add. Where no valid anchor exists
  (the first step, a checkpoint written before the slot, the single-column
  and RCE hosts) the anchor is the state the physics receives and the
  dynamics increment is zero.
- The 2M's air density is ECHAM's ``papm1/(rd·ptvm1)`` at the anchor, the
  virtual density (``mo_cloud_micro_2m.f90`` l.578), as the 1M's is, instead
  of the dry density of the state the term received; the layer depth that
  goes with it keeps the layer mass. The per-m³ quantities of the 2M and JAM
  presets (water contents, number concentrations, autoconversion,
  sedimentation) change by about 1 % at 15 g/kg humidity.
- Checkpoints written before the slot existed restore with it seeded from
  the fresh carry and ``valid = 0`` (logged at INFO), and the carried anchor
  applies from the next step, with no schema change
  (:doc:`design/checkpoint_compatibility`).
- The term order is unchanged. Gravity-wave and orographic drag run after
  the cloud scheme, so their heating (at most 0.03 K/day in the troposphere
  at T63) reaches it through the anchor one step later; ECHAM runs them
  before ``cloud`` (``physc.f90`` l.835-884). The upper sponge, which has no
  counterpart in ``physc``, also runs after the scheme and is part of the
  anchor.
- **Changes results** for every 2M configuration, including JAM, together
  with the cover entry above and the overlap entry below. Over days 5-10 of
  ``t63-echam-2m`` / ``t63-echam-jam`` runs restarted from 30-day spin-ups
  (jcm 66b0d11d against dev with #965 (7e14ec2f), measured as for the 1M
  above), the global net TOA radiation falls by 0.83 / 0.68 W/m² (shortwave
  cloud effect −0.77 / −0.53, longwave +0.07 / −0.04 W/m²), total cloud cover
  (``radiation.total_cloud_cover``) falls from 66.65 to 60.24 % / 68.42 to
  61.93 %, liquid water path rises from 33.60 to 40.70 g/m² / 44.17 to
  50.04 g/m², ice water path changes by −0.18 / +0.12 g/m² (of 26.9 / 8.8),
  in-cloud droplet number falls by 1.4 / 1.9 cm⁻³, the in-cloud crystal
  number changes by −19 / +28 L⁻¹ (of 1079 / 590), and precipitation moves
  by at most 0.007 mm/day. The supercooled liquid fraction of the 2M rises by
  up to 0.08 (at 253-268 K). The lowest model level does not fog: its mean
  cover falls from 0.162 to 0.145 / 0.159 to 0.143. The 2M's longwave cloud
  effect, OLR and large-scale precipitation and JAM's longwave cloud effect
  and total precipitation are within the spread of identical-physics runs
  (0.13 and 0.16 W/m², 0.005 and 0.006 mm/day); the other changes are
  outside it. The JAM numbers were measured before the JAM mixed-phase
  freezing entry below, which also changes JAM; the combination was not
  re-measured.

Default cloud overlap is maximum-random, sampled by ECHAM's rule
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- ``RadiationParameters.cloud_overlap`` defaults to maximum-random (code 1,
  ``CLOUD_OVERLAP_MAXIMUM_RANDOM``), ECHAM6.3's default (``i_overlap = 1``,
  ``mo_radiation_parameters.f90`` l.71), instead of exponential overlap with
  a 2 km decorrelation length, which ECHAM's sampler does not offer. The
  McICA sampler draws it with the rank rule of ECHAM's
  ``mo_cld_sampling.f90::sample_cld_state`` (l.66-83): a sub-column keeps its
  rank only where it is cloudy in the adjacent level, so adjacent cloudy
  layers overlap maximally and layers separated by clear air overlap
  randomly, including across a layer with cover but no condensate (entry
  above). ECHAM runs the chain top-down on its surface-first column and jcm
  bottom-up on its top-first one; the two give every sub-column cloud
  pattern the same probability. Its expected
  total cover is ECHAM's ``cld_cvr`` (``mo_radiation.f90`` l.436-442), which
  is what the emulator's ``radiation.total_cloud_cover`` reports; RRTMGP
  reports the cover of its drawn sub-columns.
- **Changes results** for every RRTMGP configuration. The grey two-stream
  weights its cloudy beam by the column's largest cover under both
  maximum-random and exponential overlap, so its fluxes do not change with
  this default; the emulator's fluxes carry the overlap of their training
  labels, so only its total-cover diagnostic changes. Exponential overlap
  remains available as ``cloud_overlap=2`` (``CLOUD_OVERLAP_EXPONENTIAL``,
  with ``cloud_decorrelation_km``).
- Measured at fixed branch physics over the same days 5-10 (the branch at
  82c2f294 rerun with ``cloud_overlap=2``; 66b0d11d keeps the same default),
  the switch lowers total cloud cover by
  1.02 / 0.55 / 0.94 points and raises the net TOA radiation by
  0.55 / 0.22 / 0.35 W/m² in ``t63-echam-1m`` / ``t63-echam-2m`` /
  ``t63-echam-jam``, through a weaker shortwave cloud effect (+0.84 / +0.45 /
  +0.63 W/m²); the 2M's TOA change is at the 0.19 W/m² spread of
  identical-physics runs. Liquid water path, the lowest-level cover and
  precipitation stay within that spread, except JAM's large-scale
  precipitation (−0.010 mm/d, 1.8 times the largest spread), and part of the
  cover change is by construction, since ``radiation.total_cloud_cover`` is the sampled cover
  under the rule in use. The switch is a small part of the changes the 1M and
  inputs entries above measure: it is 7 / 9 / 14 % of their fall in total
  cover, so at least 85 % of that fall comes from the rest.
- The packaged NN radiation emulator was trained on RRTMGP fluxes under
  exponential overlap at 2 km. Under the maximum-random default its
  ``radiation.total_cloud_cover`` follows the configured rule while its
  fluxes keep the training overlap, until it is retrained (#881).

ECHAM cloud parameters default to their truncation's values
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- The cloud cover's ``crs``, ``crt``, ``nex``, ``csatsc``, ``cinv``,
  ``csecfrl`` and ``nadd``, the 1M's ``cvtfall``, ``csecfrl`` and
  ``clwprat`` and the 2M's ``cvtfall`` take ECHAM6.3's per-truncation values
  (``mo_echam_cloud_params.f90::sucloud`` l.198-237; at T63 the cover's ``crs``,
  ``crt``, ``nex``, ``csatsc`` and ``cinv`` are jcm's calibrated values, next
  entry) for the run's grid,
  chosen when the physics is built: by ``echam_physics(coords=...)``, and by
  both Hydra doors, which give the physics the grid (the factory presets
  receive ``coords``; the term-list presets build each term's parameters with
  ``jcm.physics.resolution_defaults.default_parameters``; the pySES door
  builds the physics the model runs with its dycore's grid). Without a grid the
  defaults are the T63 values. They remain differentiable parameters: an
  explicit ``Parameters`` object is used as given, and a field override
  replaces its field on top of the grid's defaults.
- Between ECHAM's truncations (T31, T63, T127, T255) the values are
  interpolated linearly in the truncation number, and integer fields take the
  nearer truncation's value. T106, which ECHAM does not support, gets the
  untuned blend of the T63 row (with the calibrated cover values) and ECHAM's
  T127 row: ``crs = 0.963156``, ``crt = 0.726708``, ``csatsc = 0.781446``,
  ``cinv = 0.237861``, ``cvtfall = 2.8359375``, ``csecfrl = 8.359375e-6``,
  ECHAM's ``nex = 2`` and T63's ``nadd`` and ``clwprat``. Outside T31-T255 the
  end row is held,
  and a grid without a spectral truncation (pySES) takes the T63 row; both
  warn once. A term whose factory-built defaults were made for another grid
  than the one it runs on warns once, naming both.
- **Changes results** at every truncation but T63 (T63 changes through the
  calibration in the next entry), including the ``t106-echam-1m`` and
  ``t106-echam-2m`` members. See :doc:`design/resolution_defaults`.

The cloud-cover defaults at T63 are calibrated
""""""""""""""""""""""""""""""""""""""""""""""

- The Sundqvist cover's ``crt``, ``crs``, ``nex``, ``csatsc`` and ``cinv`` are
  **0.679016061, 0.9, 1.84856084, 0.948216414 and 0.213005383** at T63
  (ECHAM6.3: 0.75, 0.975, 2, 0.7 and 0.25), for the 1M, 2M and JAM-2M hosts
  alike. They are the interior arm of a 25-arm Gaussian-process search over
  exactly these five parameters on the 2M host (30-day windows against the
  jcm-monitor climatologies), confirmed in a 365-day T63 L47 year. Against the
  same year with ECHAM's values, the radiation cover rises from 0.58 to 0.65
  (observed 0.63), the cover the ``cloud_cover`` release gate measures from 0.46
  (a failure) to 0.51 (a pass; the floor is 0.5), the net TOA flux falls from
  +9.8 to +5.6 W/m² (CERES +1.0), the reflected SW rises from 90.8 to
  96.9 W/m² (99.0) and the LW CRE from 26.1 to 28.2 (27.9). The cost is a SW
  CRE 2.6 W/m² too strong (-48.3 against -45.7), 7.5 g/m² more liquid water
  path (49.6, ESA-CCI 36.4), cloud at the lowest model level that rises from a
  mean cover of 0.10 to 0.17 (about half of the added cloud lies in the lowest
  five levels), a near-surface temperature 0.2 K lower and an
  all-sky OLR bias of -8.7 against -6.7 W/m² (the clear-sky OLR bias, -7.5 to
  -9.5 W/m², does not move). Precipitation and the tropical precipitation
  extremes are unchanged. The sweep's unconstrained optimum sat on the edges of
  its box (``nex`` 3.96 of 4, ``cinv`` 0.5 of 0.5, ``crs`` 0.9) and was not
  adopted; the adopted ``crs`` is itself on its lower bound of 0.9, below every
  ECHAM value. The non-integer ``nex`` is admissible: the critical-humidity
  profile is continuous in it. The 1M host reads the set without a calibration
  of its own; its 365-day year gains cover (offline 0.42 to 0.48, radiation 0.52
  to 0.60), takes the SW CRE from -35.5 to -45.8 W/m² (observed -45.7) and the
  annual TOA flux from +5.8 to -2.7 W/m² (CERES +1.0), and pays with liquid water
  path (61 to 82 g/m², ESA-CCI 36). T106 and the cubed sphere read the set
  without a calibration or year of their own (#1014).
- **On the JAM-2M host the cover set and the aerosol scales are one
  calibration.** On the 2M host the set passes every gate; on the JAM-2M host,
  whose droplet number comes from the interactive aerosol, the same set with the
  aerosol scales fitted on ECHAM's cover parameters (dust 0.379095663, sea salt 2)
  over-brightens and strips aerosol. That year passes the cover gate
  (0.52 offline, 0.65 radiation) and its annual TOA flux is +3.2 W/m² (+7.1
  without the set), but its SW CRE is 3.3 W/m² too strong (-49.0), its liquid water
  path is 57 g/m² (48 without it; ESA-CCI 36), and the larger cloud fraction
  increases wet removal: the sea-salt burden falls from 13.3 to 9.2 mg/m²
  (lifetime 0.65 to 0.40 d), the total AOD from 0.082 to 0.052 (the control's
  0.059) and the dust burden from 15.7 to 14.6 mg/m², while sulphate stays in the
  AeroCom band (4.15 mg/m², ion basis). The loss of the eight-target recipe is
  461.1, worse than the aerosol-only configuration's 377.6 (January better, July
  much worse), and the black-carbon (+0.0032 /day) and sulphate (+0.0026 /day)
  drifts of the year fail the recipe's 0.002 /day limit, black carbon also the
  0.003 /day limit for whole-year records. The shipped aerosol scales are the
  ones fitted with this set in place (dust 0.485, sea salt 2.57, in the entry on
  the aerosol defaults above); the cover parameters themselves were not
  re-fitted on the JAM host.
- **Changes results** on every ECHAM host at T63 (cloud cover, cloud radiative
  effect, TOA balance, surface temperature), and at T106 and on the cubed
  sphere, which take the T63 row or interpolate from it. ECHAM's constants are
  one override away: ``+physics.clouds.crt=0.75`` (and ``crs``, ``nex``,
  ``csatsc``, ``cinv``) on the factory-built presets, or
  ``++physics.terms.sundqvist_cloud_fraction.params.crt=0.75`` on the
  term-list presets. The release-matrix bands of the ECHAM members shift
  accordingly and are regenerated with the release candidate.

JAM mixed-phase freezing follows ECHAM-HAM
""""""""""""""""""""""""""""""""""""""""""

- Under JAM, supercooled cloud water freezes at ECHAM-HAM's rates:
  Brownian contact freezing on insoluble dust and Lohmann & Diehl (2006)
  immersion freezing of droplets holding dust or black carbon
  (``mo_cloud_micro_2m.f90::het_mxphase_freezing``, lines 2675-2840),
  instead of jcm's closure that raised the crystal number to an INP number.
  The immersion rate follows the cooling of the turbulent updraft; the
  large-scale vertical velocity is not plumbed yet (#705) and in 10-day T63
  runs would change the rate by 0.5 %.
- JAM's ``IceNucleation`` term computes the dust and black-carbon fractions
  of the activated droplets and of the insoluble aerosol that ECHAM-HAM's
  ``ham_IN_setup`` passes to that routine, from the MAM4 modes, and
  publishes them as ``freezing_aerosol``. MAM4 has no insoluble dust, so
  contact freezing is zero under JAM. Both routines are compared with the
  compiled ECHAM6.3-HAM2.3 source on designed columns
  (``cloud2m_frz_T63L47.npz``, ``hamfrz_M7.npz``).
- **Removed:** the Niemand (2012) and jcm Lohmann-Diehl INP schemes of the
  JAM ice term with their ``IceNucleationParameters``, the
  ``jam_ice_scheme`` argument of ``echam_physics`` and the ``ice_scheme`` /
  ``ice_nucleation_params`` arguments of ``jam_aerosol_physics``, and the
  ``ice_nuclei`` / ``ice_nuclei_deposition`` outputs of JAM. The Niemand INP
  followed Niemand et al. (2012) correctly; it sat four orders of magnitude
  below DeMott because most mixed-phase clouds held almost no dust.
- **New output:** ``freezing_aerosol.*`` (the eight HAM freezing inputs);
  ``CloudParams2M`` gains the differentiable ``immersion_coefficient_dust``
  (32.3) and ``immersion_coefficient_bc`` (2.91e-3).
- ``CloudParams2M.default()`` sets the ice aggregation coefficient
  ``ccsaut`` to ECHAM's generic 95 (``mo_echam_cloud_params.f90``) instead of
  ECHAM-HAM's 900, and the JAM members take it. ECHAM-HAM's 900
  (``mo_activ.f90``) is a retune for HAM's own aerosol and
  its insoluble dust mode, which MAM4 does not reproduce. The value is a
  swept lever of the retune and keeps 95 (:doc:`design/jam_aerosol_retune`).
  ``ccraut`` keeps ECHAM-HAM's 10.6: it
  acts on droplets from AR&G activation, which JAM runs. The 2M presets
  already set 95 and 15, so the ``echam-2m`` members are unchanged; a 2M
  scheme built in Python without a preset gets 95 instead of 900 (see
  :doc:`v2_to_v3`).
- **Changes results** for the JAM members. Days 5-10 of 10-day
  ``t63-echam-jam`` runs from a state ten days past a cold start (T63L47,
  January), with dev at ``2dc609fd`` against this change at ``2366def6``:

  ============================================  ==============  ==============
  quantity                                      before          after
  ============================================  ==============  ==============
  ice / liquid water path [g/m²]                7.00 / 44.6     22.3 / 40.7
  supercooled liquid water path [g/m²]          27.9            22.1
  supercooled mass fraction, 238-243 K          0.52            0.19
  supercooled mass fraction, 253-258 K          0.83            0.48
  cloud cover [%]                               57.4            56.5
  longwave / shortwave cloud effect [W/m²]      19.66 / -38.33  23.34 / -44.42
  net TOA radiation [W/m²]                      5.94            3.26
  ============================================  ==============  ==============

  Most of the change is ``ccsaut``. The freezing rates alone, measured with
  ``ccsaut = 900`` before the Sonntag entry above, moved the ice water path
  by +0.2 g/m², the liquid water path by -2.5 g/m² and the supercooled
  fraction at 238-243 K from 0.52 to 0.45. The run-to-run noise of these
  runs is about 0.75 g/m² in liquid water path and 0.3 W/m² in the cloud
  effects. The aerosol-free 2M path is unchanged: bit-identical on CPU at
  fixed parameters, and on the GPU the ``t63-echam-2m`` member differs from
  two runs of the unchanged code by less than the run-to-run noise (ice
  water path 27.8 against 28.0 and 27.5 g/m², before the Sonntag entry).
  The release-matrix bands of the ``echam-jam`` members shift and are
  regenerated with #943.
- JAM's dust is removed about five times faster than ECHAM-HAM's. This is a
  finding for the maintainer and is not changed here. Measured over five
  January days, the burden is 2.8 Tg and the lifetime 1.1 days, with 79 %
  of the removal dry. ECHAM6.3-HAM2.3 has 16.5 Tg, 5.3 days and 39 % dry
  (Tegen et al. 2019). The emission is comparable. This also limits the JAM
  immersion freezing.

  See :doc:`science/clouds_microphysics` and :doc:`science/aerosol`.

The ECHAM land evaporates in JSBACH's form and closes a skin energy balance
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- The ECHAM hosts' land tile is a prescribed-moisture land (#979). Its
  moisture flux carries JSBACH's humidity factors,
  ``ρ·C·(csat·q_s − cair·q_a)`` (``mo_soil.f90::update_soil``). Bare soil
  evaporates only while ``h·q_s`` exceeds the air humidity, with ``h`` from the
  upper layer's fill (``calc_relative_humidity_upper`` of the bundle's
  ``soilw_rel``, ECHAM6.3's 5-layer path). The forest fraction transpires
  through ECHAM3's canopy conductance (evaluated every step from the absorbed
  PAR, leaf area index 4), limited by JSBACH's water stress between the wilting
  (0.35) and critical (0.75) fractions of ``soilw_am``. Snow and glacier
  evaporate at the potential rate. The beta form it replaces,
  ``cair = csat = soilw_am``, let a dry 307 K soil evaporate like a wet one.
- The land skin temperature is prognostic. It is solved each step from
  ``C_s·dT_s/dt = Rn − SH − LH − G`` with ECHAM's ``update_surfacetemp``,
  coupled implicitly to the lowest level. ``G = Λ·(T_s − stl_am)`` flows into a
  soil at the prescribed ERA5 temperature, which until now *was* the land
  temperature. ``C_s`` and ``Λ`` are JSBACH's top-layer capacity and
  conductance; snow grades the layer by depth, and snow or glacier holds the
  skin at the melting point. The skin is what the radiation, the land albedo,
  the surface saturation and the surface-layer stability see. Between
  radiation calls the surface longwave is re-emitted at it and the change
  heats the lowest level, which the convection and cloud schemes after it see
  (ECHAM's ``radheat``), and the land absorbs the held downward shortwave
  through the land albedo of the last radiation solve
  (``surface.land_albedo_at_solve``).
- Heat and moisture couple to the surface tile by tile through ECHAM's
  Richtmyer–Morton relations (``richtmyer_land``/``_ocean``/``_ice``, then
  ``blend_zq_zt``). Each tile's flux is taken against its own lowest-level
  value, which changes the fluxes of mixed coastal and sea-ice cells by a few
  per cent; pure cells are unchanged. ``VDiffParameters`` defaults
  ``tpfac2``/``tpfac3`` to ECHAM's exact ``1/tpfac1`` and ``1 − 1/tpfac1``
  (they were 0.667/0.333).
- **Compared with the compiled Fortran.**
  ``jcm/physics/surface/echam/jsbach_land_test.py`` reproduces, in float64 at
  round-off and on 324 land columns plus scans through every switch, the
  outputs of ECHAM6.3 / JSBACH's own ``richtmyer_land``,
  ``update_surfacetemp``, ``update_soiltemp``, ``unstressed_canopy_cond_par``,
  the relative-humidity and stress functions, and ``update_soil``'s
  humidity-factor block (``jcm/data/test/echam_land_reference``, compiled
  unmodified in a local harness).
- The bare-soil, dew, water-stress and melt switches keep ECHAM's values and
  take the derivatives of named smooth surrogates; the widths are static
  fields of ``JsbachLandParameters``.
- **New parameters.** ``JsbachLandParameters`` (wilting and critical
  fractions, leaf area index, canopy constants, PAR fraction, soil, snow and
  ice thermal constants, critical snow depth) are differentiable leaves of
  ``TteTkeVerticalDiffusion(land_params=...)``, set from the CLI as
  ``+physics.terms.tte_tke_vertical_diffusion.land_params.<field>=...``.
  ``land_temperature="prescribed"`` holds the land skin at the forcing's land
  temperature with the same evaporation form and coupling, for the
  fixed-SST and fixed-land-temperature effective-radiative-forcing method of
  Andrews et al. (2021). **New outputs** on ``surface``:
  ``land_surface_temperature``, the land tile's ``land_net_radiation``,
  ``land_sensible_heat_flux``, ``land_latent_heat_flux``,
  ``ground_heat_flux``, ``snow_melt_heat_flux``, ``land_heat_storage`` and
  ``land_evaporation``, which close ``Rn = SH + LH + G + melt + storage``,
  ``land_energy_residual`` (``Rn − SH − LH``, the open budget of a prescribed
  skin), and ``cair``, ``csat``, ``water_stress_factor``,
  ``bare_soil_humidity``, ``canopy_conductance`` and ``land_albedo_at_solve``.
- A checkpoint written before this change restores with the skin seeded from
  ``stl_am`` and the land albedo of the last solve unset, which the land
  balance replaces with the current step's until the radiation next solves
  (the new carry fields migrate by name).
- A run's first step from a cold start has no land evaporation, as in ECHAM
  (``init_surface`` sets ``zcair = zcsat = 0``); a restored carry is
  unaffected.
- **Changes results** for every ECHAM configuration. Over days 5-10 of T63
  members against the prescribed land: net TOA radiation +4.1 W m⁻² (1M and
  2M) and +3.7 (JAM), land latent heat about halved (1M 62 → 33 W m⁻²), land
  precipitation −43 to −46 % and ocean precipitation +8 to +11 %, with less
  land cloud. Over 240 days of ``t63-echam-1m``, the spring surface surplus
  ``H + LH − Rn`` of the Sahel, Mexican plateau and India falls from 157, 102
  and 347 to 17, 33 and 30 W m⁻², land precipitation between 40°S and 40°N
  from 6.83 to 3.66 mm d⁻¹ (GPCP 2.74), and land convective rain moves from a
  02 h to a 14 h local-time maximum as the land heats its boundary layer by
  day. The numbers and box tables are in
  :doc:`design/land_skin_energy_balance`. See :doc:`science/surface`.
- **Retune items.** Net TOA radiation rises by 4-5.5 W m⁻² with the drier,
  less cloudy land (7.47 W m⁻² over days 30-240 of the 1M run, inside the
  release gate's 10 W m⁻²). JAM's dust emission falls by 34 % (1741 → 1154
  Tg yr⁻¹, burden −19 %) because the 10 m wind and friction velocity over the
  sources fall by 11 %, so the dust calibration ``jam_dust_nduscale_scale``,
  set against the prescribed land's winds, needs redoing on this surface, and
  with it the dust-borne ice nuclei. The aerosol retune
  (:doc:`design/jam_aerosol_retune`) redoes the dust scale on this surface;
  nothing is retuned in this entry.


ECHAM surface emissivity is ECHAM's cemiss
""""""""""""""""""""""""""""""""""""""""""

- The ECHAM hosts' surface longwave emissivity is ECHAM6.3's single
  ``cemiss = 0.996`` (``mo_radiation_parameters.f90``) for land, open water
  and sea ice, where jcm had 0.95, 0.98 and 0.95 (a grid-box 0.970 on the
  packaged T63 land-sea mask). ``SurfaceOpticsParameters.land_emissivity`` /
  ``ocean_emissivity`` / ``seaice_emissivity`` and the standalone tile-flux
  reference's ``SurfaceParameters.emissivity`` (0.99; ``EchamSurface``
  discards its results) all default to
  ``surface_types.ECHAM_SURFACE_EMISSIVITY``. The radiation's surface
  boundary, the land skin balance and the longwave re-emission read it, as
  ECHAM's radiation, ``land_rad`` and ``update_surfacetemp`` read ``cemiss``.
  The three per-tile values stay separate differentiable leaves. See
  :doc:`science/surface`.
- **Changes results** for every ECHAM configuration, in the direction of more
  surface longwave cooling: a higher emissivity raises the emission
  ``ε·σ·T⁴`` by more than the absorbed downward longwave ``ε·LW↓``, because
  the surface is warmer than the sky's effective temperature. Days 5-10 of
  10-day ``t63-echam-1m`` runs from a spun-up state (T63L47, January,
  instantaneous 6-hourly snapshots, one run per arm), with dev at
  ``f1f0df1e`` against this change at ``610ebed0``:

  ====================================  ===============  ===============
  quantity [W/m² unless stated]         before           after
  ====================================  ===============  ===============
  grid-box emissivity                   0.9703           0.9960
  surface longwave down / up            327.0 / 389.9    326.7 / 391.3
  surface net longwave (down - up)      -62.9            -64.6
  surface net longwave, land            -60.1            -62.6
  land net radiation                    38.9             36.5
  land sensible / latent heat           28.0 / 32.5      27.3 / 32.2
  land skin temperature [K]             276.15           275.95
  net TOA radiation                     -6.38            -6.98
  outgoing longwave radiation           243.2            244.1
  precipitation, global / land [mm/d]   2.314 / 1.993    2.332 / 1.976
  ====================================  ===============  ===============

  The surface longwave change is the emissivity's: ``Δε·(σT⁴ − LW↓)`` on the
  control's own fields is 1.7 globally and 2.8 over land (``Δε`` is 0.026 and
  0.045), against 1.7 and 2.5 in the runs. The runs were not repeated, so the
  run-to-run noise of the turbulent fluxes, skin temperature and
  precipitation is not measured and their changes (a few tenths of W/m² or of
  a kelvin) are not read as an effect.
- **Retune item.** Net TOA radiation falls by 0.6 W/m² and the outgoing
  longwave rises by 0.9. This is the control of the #682 retune: it is
  adopted first so that no tuning absorbs the old emissivity.


Tiedtke-Nordeng takes ECHAM's decisions
"""""""""""""""""""""""""""""""""""""""

- The Tiedtke-Nordeng scheme decides whether a column convects, which plume
  it carries, where the plume stops and where it rains exactly as ECHAM6.3's
  ``cumastr``/``cuasc`` do (#968). The ascent ends at the first interface
  whose test fails (the ``klab = 0`` latch, ``mo_cuascent.f90:294``) instead
  of letting a sigmoid-weighted fraction of the plume climb on; a plume that
  passes no interface above a cloud base at ``klevm1`` leaves the column
  non-convective; the precipitation onset is ECHAM's ``zdnoprc`` switch, at
  the land depth on land columns (land fraction 0.5 or more, ECHAM's default
  binary land-sea mask). There is no CAPE trigger:
  a surface plume needs ``cumastr``'s ``zlo1`` gate, a sub-cloud layer that
  gains moisture and a cloud-base parcel wetter than its environment, and
  its first-guess flux is ``zdqpbl/(g·zqumqe)`` of the whole pre-convection
  moisture tendency, dynamics included, with no floor at the surface
  evaporation. Deep and shallow are ECHAM's moisture-convergence test. The
  ``cubase`` and ``cubasmc`` seeds carry ECHAM's static energy (the
  ``cubase`` parcel is about 0.13 K colder per g/kg of humidity drop between
  the lowest two levels), a failed first ascent leaves no surface plume for
  the second, and a downdraft whose level of free sinking lies above the
  final plume's top is cancelled, as in ``cuflx``.
- The dynamics part of that moisture tendency is the received humidity
  minus the dycore's post-physics humidity of the previous step
  (``_post_physics_state``), not ``(q − q_prev)/dt`` minus the previous
  physics tendency. The Dinosaur core carries humidity spectrally and adds
  only the projection of the physics tendency, so the second form read the
  discarded part (all of its 2Δx content) as convergence where convection
  had just dried a column: a grid-scale positive feedback through ``zdqpbl``
  that stippled the convective precipitation. On a 30-day warm-started
  ``ma-t63-l47`` run the zonal power of the mean convective precipitation
  above wavenumber 64 (30°S-30°N) falls from 8.5 % to 5.0 % of the total
  and its Laplacian RMS by 22 % (tropical ocean) to 31 % (extratropics),
  while the global mean changes by 2 %. Hosts without a dynamical core keep the ``_prev_step``
  form, which is exact where the tendency is applied on the grid.
- Each decision's derivative is that of a logistic surrogate
  (``tiedtke_nordeng/switches.py``, :doc:`design/surrogate_gradients`); the
  value does not depend on the widths.
- ECHAM6.3's compiled convection, run on 758 columns (states of the
  whole-model RCE column in its earlier grey-radiation configuration,
  and the same states under a synthetic ascent, convergence or divergence
  that exercise the mid-level and deep plumes and the ``zlo1`` gate), is the reference
  (``jcm/data/test/echam_cumastr_reference``): with ECHAM's physical
  constants jcm takes its decision on every column and matches its cloud-base
  flux, precipitation and tendencies to 2.1e-12 or better. With jcm's own
  constants, whose ``rv`` is ECHAM's (next entry), 2 of the 758 decisions
  differ, through the latent heats; on that column's days
  40-80 states the port, in float32, convects in 15.1 % of the steps and
  ECHAM in 15.0 %.
- **Breaking:** ``ConvectionParameters`` loses ``trigger_cape``,
  ``smooth_trigger_j`` and ``smooth_rh``; ``smooth_term_buoy``,
  ``smooth_term_mf``, ``smooth_term_cond``, ``smooth_precip_pa`` and
  ``cu_dqcv_width`` become the static surrogate widths
  ``ascent_buoyancy_width`` (now in K), ``ascent_mass_flux_width``,
  ``ascent_condensate_width``, ``precip_onset_width`` and
  ``deep_convergence_width``, joined by ``sub_cloud_supply_width`` and
  ``cloud_base_excess_width``; ``ConvectionParameters`` is a ``flax.struct``
  dataclass; ``flux_tendencies.mass_flux_closure_blend`` is removed. See
  :ref:`v3-tiedtke-parameters`.
- **Breaking (value):** ``ConvectionParameters.cevapcu`` is the leading
  coefficient of ECHAM's sub-cloud rain-evaporation profile
  (``iniphy.f90:87-89``) and scales the whole profile; its default is ECHAM's
  ``1.93e-6`` (v2: ``2.0e-5``, a linear rate in the downdraft's
  pseudo-evaporation, which ECHAM's ``cuadjtq`` replaces). A value on the old
  scale is 10.4 times ECHAM's. ``convective_precip_fluxes`` takes it as
  ``cevapcu_coefficient``. See :ref:`v3-tiedtke-parameters`. A test now fails
  any ``*Parameters`` field that no code reads
  (``jcm/parameter_fields_test.py``); the twelve other such fields found are
  tracked in #999.
- **Changes results** for every ECHAM configuration. Over days 5-10 of
  ``t63-echam-1m`` / ``t63-echam-2m`` runs restarted from 30-day spin-ups
  (against the same physics with the 2.x decisions), the exact decisions
  move the global net TOA radiation by −1.80 / −0.43 W/m² and the shortwave
  cloud effect by −2.08 / −0.13 W/m², and lower precipitation by 0.040 /
  0.046 mm/day (convective 0.033 / 0.029); the area with more than 1 mm/day
  of convective precipitation shrinks from 26.3 to 24.3 % / 26.5 to 24.8 %,
  the humidity at 300 hPa falls by 2.8 / 2.9 % and the liquid held below
  273.15 K by 2.4 / 0.5 g/m² (table below, with the vapour gas constant of
  the next entry). The run-to-run spread of these numbers is 0.19 W/m² in
  net TOA radiation and 0.006 mm/day in precipitation (1M entry above). Both
  runs stay finite, with the sub-cloud supply carrying the lagged dynamics
  and no evaporation floor. In that grey-radiation column, Tiedtke convects
  in 15.1 % of the days 40-80 steps and its precipitation is 2.4 % of
  0.31 mm/d.

.. list-table:: Global means over days 5-10, ``t63-echam-1m`` / ``t63-echam-2m`` from 30-day spin-ups
   :header-rows: 1
   :stub-columns: 1

   * - Quantity
     - 1M control
     - 1M switches
     - 1M switches + rv
     - 2M control
     - 2M switches
     - 2M switches + rv
   * - net TOA radiation (W/m²)
     - 0.68
     - -1.13
     - -1.25
     - 8.93
     - 8.50
     - 8.51
   * - SW cloud effect (W/m²)
     - -47.22
     - -49.30
     - -49.42
     - -50.88
     - -51.01
     - -51.05
   * - LW cloud effect (W/m²)
     - 14.80
     - 15.04
     - 15.06
     - 26.78
     - 26.36
     - 26.43
   * - OLR (W/m²)
     - 246.80
     - 246.52
     - 246.51
     - 234.87
     - 235.16
     - 235.11
   * - liquid water path (g/m²)
     - 69.80
     - 70.11
     - 70.77
     - 40.70
     - 41.15
     - 41.10
   * - liquid below 273.15 K (g/m²)
     - 23.81
     - 21.40
     - 21.80
     - 19.23
     - 18.76
     - 18.70
   * - ice water path (g/m²)
     - 18.70
     - 18.99
     - 18.99
     - 26.69
     - 26.73
     - 26.87
   * - cloud cover (%)
     - 55.25
     - 55.93
     - 56.03
     - 60.24
     - 60.12
     - 60.30
   * - precipitation (mm/day)
     - 2.645
     - 2.605
     - 2.599
     - 2.586
     - 2.540
     - 2.546
   * - convective (mm/day)
     - 2.045
     - 2.012
     - 2.010
     - 1.932
     - 1.903
     - 1.903
   * - large-scale (mm/day)
     - 0.600
     - 0.593
     - 0.589
     - 0.653
     - 0.637
     - 0.643
   * - area, convective > 1 mm/day (%)
     - 26.3
     - 24.3
     - 24.5
     - 26.5
     - 24.8
     - 24.9
   * - column water vapour (kg/m²)
     - 25.05
     - 24.86
     - 24.84
     - 24.92
     - 24.75
     - 24.73
   * - q at 300 hPa (mg/kg)
     - 314
     - 305
     - 304
     - 351
     - 341
     - 340
   * - T at 300 hPa (K)
     - 239.44
     - 239.18
     - 239.18
     - 240.06
     - 239.84
     - 239.83

The vapour gas constant is ECHAM's
"""""""""""""""""""""""""""""""""""

- ``jcm.constants.rv`` is ECHAM-6.3's 461.51 J/(kg K)
  (``mo_physical_constants``), from 461.0 (#968). ``vtmpc1`` (0.6078),
  ``cvv`` and ``rd/rv`` (0.62196) follow; ``eps`` stays 0.622, a field
  separate from ``rd/rv``. With it Tiedtke-Nordeng takes ECHAM6.3's decision
  on 756 of the 758 reference columns under jcm's constants, against 688 at
  461.0: its trigger and ascent tests are thresholds whose marginal outcomes
  follow the saturation humidity and buoyancy that ``rv`` sets.
- **Changes results**, slightly, for every configuration that reads ``rv``:
  every ECHAM configuration (saturation humidity and virtual temperature in
  the convection, vertical diffusion, surface and cloud schemes; the moist
  dynamics of the hybrid-level dinosaur and of the pySES dycore), and the
  physics geopotential, which every dinosaur configuration builds from the
  virtual temperature. SPEEDY's physics reads its own constants, not ``rv``;
  it sees ``rv`` only through that geopotential (and the surface air density
  it publishes), and its 1-day regression trajectory moves by at most 1.6e-6
  (normalized RMS). Over days 5-10 of the runs above, ``rv`` moves the
  global net TOA radiation by −0.13 / +0.01 W/m² and precipitation by
  −0.006 / +0.006 mm/day (table above), within the run-to-run spread.
  ``set_constants(rv=461.0)`` restores the 2.x value.

Sub-grid orographic drag never accelerates the wind
"""""""""""""""""""""""""""""""""""""""""""""""""""

- ``t63-echam-1m`` went 100 % NaN within three to five 12-minute steps on CPU, from a
  cold or a warm start, while the same commit was healthy on a GPU (#981). The
  Lott-Miller SSO energy cap (``mo_ssortns.f90::orodrag``, ``IF (zdis < 0)``) tested a
  difference of nearly equal squares, which is rounding noise at every level the
  drag does not touch. XLA:CPU evaluated that test differently in each of the
  places it was read, so a level the drag did not touch could be rescaled with a
  placeholder denominator and accelerated by 0.3-2.5 m/s² (a 32 m/s level to over
  400 m/s within one 12-minute step) over the Himalaya and Andes. The cap is now ``u*·min(1, |u|/|u*|)``,
  branch-free, with the kinetic-energy change formed from the wind increment.
  ``jax_enable_x64`` did not cure it, since the same mechanism acts in float64.
- **Changes results** only at round-off: it is ECHAM's rescale in exact arithmetic.
  The frictional heating at a level the drag does not touch is now exactly zero
  rather than ~1e-11 K/s of either sign, and no level can gain kinetic energy. CPU
  runs of ``t63-echam-1m`` that diverged now integrate; a GPU's result is unchanged
  to round-off. See ``JAX_gotchas.md`` for how to recognise this class of
  failure.


Radiation derivatives are finite for cloud in the lowest layer and for negligible condensate
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- The derivative of the radiation was non-finite, with finite fluxes, in two
  cloud states: cloud in the lowest model layer (the RRTMGP library's halo cells
  repeated the surface layer's cloud paths, giving a cloudy below-surface cell
  at the library's extrapolated temperature) and cloud of negligible but nonzero
  condensate, whose optical depth is a nonzero float32 below about ``1e-19`` and
  whose reciprocal square, in the divisions by the optical depth that both the
  RRTMGP and the grey scheme make, overflows. The halo cells now hold no cloud,
  and both schemes pass no cloud below an in-cloud path of ``1e-11 kg/m²``
  (``1e-8 g/m²``, far below any radiative relevance). See
  :doc:`science/radiation`.
- **Changes results** only in derivatives: the fluxes and heating rates of the
  replayed single columns of ``term_gradients_test.py`` are bit-identical.

In-cloud aqueous sulfate chemistry used five constants that differ from r7492
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- ``_aqueous_so4`` (``chemistry/aqueous.py``, shared by every JAM/MAM4
  composition) read the SO₂ Henry's-law pair, the gas constant, Avogadro's
  number and its separately-rounded ``xtoc``/``ctox`` factor, and SO₂'s molar
  mass from jcm's own constants/species tables rather than the compiled
  ECHAM6.3-HAM2.3 r7492 values. The Henry pair alone (``1.23, 3020.0`` vs
  r7492's ``1.36, 4250.0``, ``mo_ham_species.f90:181``) drove a -9% to -52%
  disagreement in produced sulfate across 16 designed reference cells
  (``jcm/data/test/echam_cloud_reference/hamaqueous_M7.npz``); the other four
  account for the remaining <2.3% once the Henry pair alone is patched. All
  five are now ``_aqueous_so4``'s own module constants at r7492's values
  (#1031); ``_aqueous_so4`` matches the compiled, unmodified
  ``ham_wet_chemistry`` at float64 rtol=1e-12 on every reference cell. See
  :doc:`science/aerosol`.
- **Changes results** in every configuration that composes JAM (MAM4 and the
  placeholder core alike): in-cloud SO₄ production and burden move by the
  magnitude above. The standard default-path bitid probe (a short, dry
  6-step aquaplanet spin-up) shows no difference, because no in-cloud liquid
  water has formed yet for the term to act on; see the pull request closing
  #1031 for a longer comparison's measured change.

The 2M cold-precipitation guards used float32 epsilon at every precision
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- ``precip_formation_cold``'s ice-number self-collection/break-up guard
  (``zsprn1``) and riming droplet-number-loss guard (``psacln``) divided by a
  quantity floored at ``params.eps`` (the scheme's own float32 machine
  epsilon) at every precision, where ``mo_cloud_micro_2m.f90`` uses
  ``EPSILON(1._dp)`` (``mo_cloud_utils.f90:27``) — correct by coincidence at
  float32 (``params.eps`` already equals float32's own epsilon) but far too
  large a floor at float64. Both guards now read the floor from the call's
  own working dtype (``jnp.finfo(dtype).eps``), reproducing r7492 exactly at
  float64 while staying a meaningful floor at float32 (#1039). The
  self-collection guard also now floors the pre-aggregation ice content at
  this epsilon rather than at zero, matching r7492's own
  ``zxibold = MAX(pxib,eps)`` (previously computed but unused in jcm's
  port). See :doc:`science/clouds_microphysics`.
- **Changes results** at float64 away from the cold-precipitation guards'
  own low-ice regime: measured on a representative 6-column case, the
  self-collection guard changes ``psprn`` by up to 0.24% (median 0.09%) and
  the riming guard changes ``psacln`` by up to 0.24% (median 0.12%). It
  ALSO changes float32 results, for ice/liquid content between ``cqtmin``
  (1e-12, the gate both guards sit behind) and float32's own epsilon
  (~1.19e-7) — a gap that only exists at float32, since ``cqtmin`` sits far
  above float64's epsilon (~2.2e-16): flooring the pre-aggregation ice at
  ``eps32`` there (rather than at zero, the pre-#1039 behaviour) moves
  ``psprn``, e.g. ``in_cloud_ice = 1e-8`` by a factor of ``~0.54``. Caught
  in review (an earlier draft of this entry claimed the float32 default
  path was bit-identical); see
  ``lohmann_2m_test.py::test_precip_formation_cold_eps_guards_track_working_dtype``.

Known limitations
^^^^^^^^^^^^^^^^^

Behaviour that ships as documented rather than fixed. Each is an accepted
limitation recorded against the release tracker (#831); :ref:`the migration
guide <v3-support-matrix>` carries the full list with the evidence behind each
verdict.

Positivity corrections are an explicit water-budget source
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

- The final physics-interface positivity cap remains in place for water vapor,
  cloud liquid/ice, rain and snow. When summed operator-split sinks overdraw a
  layer, this safety cap can create a small artificial water source; this is an
  accepted known limitation for this release, not a conservative
  redistribution scheme. ``water_positivity_correction`` diagnostics now
  report the exact stop-gradient ``applied - raw`` tendency for specific
  humidity and every water field declared by the active composition, plus
  their total. ECHAM-family compositions, which publish
  ``pressure_thickness``, additionally report
  ``column_water_source`` in kg m\ :sup:`-2`\  s\ :sup:`-1`; SPEEDY does not
  claim a pressure-weighted source because it has no pressure-thickness
  diagnostic (#806).
- Full-model and single-column drivers now return and integrate the same
  verified tendency, and the cross-step humidity carry records that applied
  value. For release monitoring, cumulative positivity correction should be
  negligible relative to cumulative precipitation, with an informational
  target below 0.1%. This target is not yet a runtime failure threshold;
  conservative vertical redistribution is deferred to a separately validated
  physics change.
- Explicit SCM humidity nudging retains a separate non-negativity guard for
  aggressive ``dt/tau`` configurations. Because nudging is user-configured
  outside the physics tendency, any truncation there is not included in the
  physics positivity-correction diagnostics.
- The ``thermo_run`` and Tiedtke ``clouds.qc``/``qi`` floors keep those
  inter-term condensate views non-negative for the terms that read them
  (JAM's aqueous chemistry, the COSP and AeroCom diagnostics); the cloud
  schemes take their condensate from ``cloud_scheme_inputs`` instead. The
  floors can influence what those terms compute but do not directly update
  the prognostic state, so they are intentionally outside the reported
  interface correction; the diagnostics quantify the final positivity cap
  only.

Accepted limitations (proposed)
"""""""""""""""""""""""""""""""

- **Three release-matrix members miss a gate on the release tree, by a
  documented margin** (maintainer decision 2026-10-12; the gate floors are
  unchanged). The offline cloud-cover gate (maximum-random overlap of the
  daily-mean profile, floor 0.5) reads 0.4953 on ``echam-2m-t63`` and 0.47
  on ``echam-1m-t63``, where the cover the radiation sees is 0.65 and 0.61
  against 0.63 observed: the calibrated cover set was fitted on the 2M host
  and the 1M host reads it without a calibration of its own, and the tree
  moved the offline statistic by one hundredth after the fit. ``echam-2m-t106``
  reads a net TOA flux of +10.2 W/m² against the ±10 band and an offline cover
  of 0.45, and ``echam-1m-t106`` an offline cover of 0.42 (TOA +4.3, inside
  the band), because the T63 cover set is interpolated toward ECHAM's T127
  row at T106 and that blend is untuned (#1014). Every other gate of these
  members passes (NaN, precipitation, near-surface temperature, AOD, and the
  TOA band on three of the four); ``speedy-t31`` passes every gate on the
  ``3.0.0rc3`` tag, and ``echam-jam-t63-l47`` lands on the burdens its
  defaults were set to.
- **pySES publishes no** ``omega``, so ECHAM's mid-level convection trigger
  cannot run on that backend. Model construction **raises** rather than
  substituting zero; the reference's own ``cu_lmfmid=false`` switch is the
  escape hatch, and its spelling depends on whether the physics group is
  term-list or factory-built. A run with the trigger off has no elevated
  convection above a stable layer at all (#698).
- **Only four PhysicsTerms are verified layout-agnostic.** The dynamic audit
  classifies all 62 shipped terms but behaviourally compares grid against
  column hosts for ``AerocomDiagnostics``, ``MoistAirColumnState``,
  ``NudgingTerm`` and ``UpperSponge`` only. The composability claim is
  narrower than it reads (#626).
- **There is no ne30 dust product.** The HAMMOZ dust inputs are native at
  T63, T127 and T255 (T106 conservatively derived), but nothing is published
  on the cubed sphere, so a shipped ne30 configuration has the dust term
  composed but inert. The emission calibration is a T63 quantity, which is
  the resolution every shipped JAM configuration runs at; online aerosol on
  the cubed sphere is separate work. See :doc:`science/boundary_conditions`.
- **The release-validation matrix has two gaps**: the T106 members' multi-GPU
  mesh configurations have never been run for a full year, and the
  ``echam-jam-t63-l95`` year on the release tree reached day 310 of 365 before
  a cluster storage outage interrupted it (its gates are read at that point;
  the member's regression band is the previous one). The 1M T63 and JAM L47
  warm-start comparator years were interrupted the same way at about day
  200; the cold years of every member and the 2M T63 comparator completed
  (#638, #943).
- **PrescribedStateModel re-diagnoses carried state from a cold start.** Each
  time is evaluated independently, so TTE-TKE turbulence takes its spin-up
  value and JAM's carry-stored cloud-borne aerosol is an empty reservoir at
  every re-diagnosed time; construction warns once, naming the slots. Read a
  saved run's own ``jam_cloud_borne.*`` output instead; threading the carry
  is left for after v3.0 (#623, :ref:`v3-limitation-prescribed-carry`).

Regression fixtures follow the supported matrix
"""""""""""""""""""""""""""""""""""""""""""""""


- The GPU-gated climatology regression is now
  ``test_release_matrix_default_statistics``, one sub-test per member of
  ``tools/release_validation/matrix.yaml``, each built through that member's
  **validated preset** rather than a composition written for the test.
  Per-member bands live in ``jcm/data/test/release_matrix/`` (tens to a few
  hundred KB, so a change is reviewable as a diff); the init state each member resumes from is
  hosted on the data mirror under ``bundles/<grid>_<levels>/init_states/`` and
  fetched cache-first. A member's bands and its state are regenerated together
  by ``jcm.data.test.release_matrix.generate_stats.generate(<member>)`` — they
  describe the same window and are only meaningful as a pair. Set
  ``JCM_FIXTURE_STATE_DIR`` to validate freshly generated states before
  publishing them.
- Every band is an **area-weighted global mean** (per level for 3-D fields),
  weighted by the grid's own Gauss-Legendre quadrature weights through
  :func:`jcm.analysis.global_mean`, not an arithmetic mean over latitude
  rings, which would over-weight the small polar rings. Generation and the
  regression's own check share the one reduction.
- Band widths are floored so a regression band can never be narrower than
  the computation's own noise, and never so wide it cannot fail. Each band is
  ``3 * std`` of the daily global means, widened (widest wins) by four
  floors: a few float32 ULP of the field magnitude (``1e-6 * |mean|``, ~8 ULP,
  so the bit-reproducible pure-a ``pressure_full`` levels get a few-ULP band);
  ``1e-6 * max|mean|`` over the variable's **own** profile, for the near-zero
  tail (humidity and condensate aloft) — scaled per variable because a single
  absolute floor sized for humidity would be wider than every aerosol mass
  signal (global means of 1e-10 to 3e-9 kg/kg); ``1e-30``, which pins a
  species with no source in the window to exactly zero, so a source appearing
  for it fails; and ``3 x <var>.noise``, the measured peak-to-peak spread of
  the same window across independent repeats in separate processes. The JAM
  members measure ``noise`` from six repeats, the others from three
  (``REPRODUCIBILITY_REPEATS``).
- Each member is banded on its defining prognostic state, not just core
  meteorology: ``qc``/``qi`` and the MACv2-SP or JAM aerosol optical depth for
  every ECHAM member, and for the JAM members every interstitial and
  cloud-borne aerosol mass and the precursor gases. Number concentrations are
  banded as mass-weighted **column integrals** (``qnc_column``,
  ``qni_column``, and for JAM ``n_total_column`` summed over modes and both
  phases), each layer weighted by its air mass ``dp/g`` — not by
  ``air_density * layer_thickness``, whose thickness is floored at 10 m for
  the physics that divides by it and so overstates thin layers; per-level numbers are not banded, because
  near-threshold activation and nucleation cells make them jump between runs
  of identical code.
- Every reduction behind a band propagates NaN, on both the generating and the
  checking side: a run that goes non-finite in even one cell fails its member
  as non-finite (and ``generate`` refuses to write bands from it), rather than
  averaging the surviving cells into a plausible mean.
- Each band file records the environment its bands were drawn under
  (``bands_environment``: python, jax, jax-rrtmgp, dinosaur, flax, mam4-jax,
  ...), the one its init state was spun up under
  (``init_state_environment``) and its ``reproducibility_repeats``. Bands must
  be generated in a CI-parity environment: bands drawn under a different
  jax-rrtmgp release fail a correct model across the whole column.

Calibration and capability gaps
"""""""""""""""""""""""""""""""

- **The calibration is two emission scales and one cloud-cover set; what is left
  is structural.** Measured before the optics correction below in the retune's 365-day
  T63 L47 JAM year and, for the
  1M and 2M, its control windows (:doc:`design/jam_aerosol_retune` has the
  evidence; the dust regional balance and the sulphur budget are from the
  review of its earlier-tree sweeps): clear-sky OLR is 8 to
  10 W/m² below CERES on every ECHAM host and no swept lever moves it by more
  than 1 W/m²; with ECHAM's cover parameters total cloud cover is 0.58 to 0.59
  as the radiation sees it and 0.46 on the offline maximum-random overlap,
  against 0.63 observed (the calibrated T63 cover set brings the 2M host to 0.65
  and 0.51, with liquid water path 7.5 g/m² higher, and the JAM-2M host to 0.65
  and 0.52 with a SW CRE 3.1 W/m² too strong and 57 g/m² of liquid water path),
  and the 1M and 2M
  convection and microphysics optima buy cloud radiative effect with liquid
  water path instead of cover; dust lifetime is 1.6 d against AeroCom's 4.1 and the regional dust
  source balance is wrong, so dust AOD stays at about half of the observed
  (0.0109 against 0.0213);
  the sea-salt burden is 12 % above the AeroCom mean (from a source four times
  HAM's) yet its coarse-mode extinction per unit mass is low, and total AOD is
  0.074 against 0.145 (0.072 over the last 195 days of the year); sulphate
  is governed by wet removal and its DMS source, and there is no SO2
  deposition; and global-mean precipitation is 0.7 mm/day below GPCP (0.9 to
  1.1 over the ocean).
  See :doc:`design/jam_aerosol_retune` for the evidence.
- **AOD optics now preserve aerosol mass at clipped modal sizes.** The
  lognormal Mie integral is normalized to mass-derived wet volume, as in CAM,
  rather than to potentially inconsistent modal number and radius (#823).
  At fixed geometry and composition, extinction scales with aerosol mass.
  **AOD still needs a matched optical comparison before calibration.** The dry
  sulfate optical surrogate now uses a representative real refractive index
  of 1.473 over 0.3–1 µm, consistent with the ammonium bisulfate represented
  by this species (115 g/mol); modal water
  dilution is applied separately. With ``aerocom_optics=true``,
  ``od550dryaer`` and ``od550dry_mode_<mode>`` evaluate the same aerosol
  population without water. Wet minus dry AOD measures humidity enhancement;
  ``od550_wat`` is instead a volume-based share of wet extinction. The
  species shares divided by dry species burdens are not complete ambient
  species mass extinction efficiencies. SOA precursor production remains
  zero in configurations without a precursor inventory. Default JAM runs
  now load CAM6 VOC-derived SOAG from the HF emissions bundles, averaged
  over matching PD (2005–2014) or PI (1850–1859) source periods. Nitrate is absent from this MAM4
  population, and dust source/size/removal require calibration. These
  limitations cannot be diagnosed as a single hygroscopicity deficit from
  the component split. See :doc:`design/aerosol_optics_diagnostics` and
  `issue #1030 <https://github.com/climate-analytics-lab/jax-gcm/issues/1030>`_.
- **CAM6 SOA and sequential aerosol coupling.** Default JAM uses released
  MAM4-JAX 0.5.1 with reversible fine-mode partitioning and aerosol wet/dry
  removal on the fixed-substep core, which ``jax.grad`` differentiates;
  ``physics.jam_microphysics=mam4_jax_astem`` selects CAM's ASTEM corrector,
  which conserves the organic budget during evaporation but whose adaptive
  solve is forward-only (the substep core's warm-cell closure gap is #1064).
  SOAG is included
  in HF emissions bundles rather than packaged in the wheel, and the
  separate JAM+SOA configuration is removed. The official source already includes VOC yields and
  the CAM source multiplier; neither is applied again. Turbulent mixing and
  convection now include fresh emissions before removal, microphysics reads
  the current population, and optics uses matching mass and geometry.
  ``sed_du`` and ``turb_dry_du`` separate gravitational and turbulent dust
  surface losses. These changes address distinct missing-source and coupling
  defects; a short run does not establish equilibrium burdens or annual AOD.
  See :doc:`design/jam_soa_dust` for source provenance, validation and the
  measured lifetime and AOD responses.
- **Dust surface removal now depends on land cover.** CAM's eleven-class
  collection law and prescribed vegetation map replace the ocean collection
  law previously used on land. Dry-surface rebound, impaction, interception
  and the settling resistance cross term follow CAM; coarse-mode drag also
  uses CAM's asphericity correction. Dust emission parameters and mode width remain
  fixed. Short matched tests increase the diagnosed dust lifetime; the mixed
  coarse-mode changes also increase sea-salt burden. The host retains its
  neutral aerodynamic resistance and aerosol-mode cloud-borne velocity;
  this change does not port CAM's entire surface-layer calculation. Annual
  AOD and the dust/sea-salt climatology still require release validation.
- **Cloud-borne aerosol is closed as a cycle but not as a full process set**
  (#602 is closed). Interstitial and cloud-borne mass and number exchange on
  activation and evaporation, wet and dry deposition drain the in-droplet
  phase, and aqueous sulfate is produced into the cloud-borne modes. Still
  outstanding: convective processing of the cloud-borne phase (CAM's
  ``aero_convproc`` analogue), no resolved-scale advection of the carry (a
  trade CAM makes too), no cloud-borne sedimentation, and in-droplet mass is
  invisible to the interstitial-only aerosol optics.
- **Aerosol-convection coupling trails by one step.** The two physics-side
  tracer transport terms read the previous step's published profiles, so
  aerosol transport lags the convection driving it by one ``dt``.
- **Middle-atmosphere memory.** T63L95 fits one 40 GB A100; T106L95 does not
  and needs a 4-GPU mesh there. ne30L95 does not fit a single 80 GB A100
  either and needs a memory reduction rather than a faster backend (#595).
- **Betts-Miller is a Python-only entry point.** It is the default convection
  of the single-column RCE layer (``jcm.rce``), which no ``physics=`` or
  ``+configuration=`` group composes, and its coverage is the ``rce_test.py`` /
  ``betts_miller_test.py`` unit suites rather than the release-validation
  matrix.

:ref:`The migration guide <v3-support-matrix>` carries the support matrix and
the evidence behind each accepted-limitation verdict.


Dependencies
^^^^^^^^^^^^


dinosaur is pinned to a release
"""""""""""""""""""""""""""""""

- ``requirements.txt`` requires ``dinosaur>=1.5.0`` instead of the
  semi-Lagrangian development branch, so jcm can be published to PyPI again.
  1.5.0 also fixes the hybrid-coordinate temperature equation
  (neuralgcm/dinosaur#144), so results on ECHAM hybrid levels differ from
  runs made with earlier dinosaur builds; sigma-level runs are unchanged.
- jcm runs dinosaur's float32 GPU matmuls at ``Precision.HIGHEST`` instead of
  1.5.0's bfloat16-emulation defaults. On jaxlib < 0.11.2, an XLA miscompile
  of the default corrupts the inverse transform of log surface pressure, and
  hybrid-level GPU runs drift mass from the northern to the southern
  hemisphere within weeks (a −116 hPa NH−SH surface-pressure asymmetry on a
  Held-Suarez aquaplanet, ~938 hPa at 40–60°N with ECHAM physics). The
  3-pass default used with ``spmd_mesh`` also visibly alters the solution on
  GPU. **GPU runs made with dinosaur 1.5.0 before this fix should be
  repeated**; CPU runs are unaffected. The cost is +2 % per simulated day
  single-device and +8 % with SPMD on a dycore-only case
  (neuralgcm/dinosaur#147).

Other floors that are floors for a reason:

- ``flax>=0.12.1``. That release added ``nnx.Variable.get_value()``, which jcm
  reads every parameter through; on exactly 0.12.0 the lookup falls through to
  the wrapped object and a ``Model`` fails to build.
- ``pyses>=0.1.3.1`` for the optional CAM-SE backend. Earlier builds lower the
  spectral-element contractions to per-gridpoint GEMMs on GPU (1.4x slower,
  1.8x the device memory at ne30L47) and carry an upstream
  tracer-hyperviscosity bug active on the ``quasi_uniform`` path every
  canonical ne30 configuration selects. **ne30 results produced with an older
  pyses should be treated as provisional** (#599).
- The ``cosp`` extra depends on ``jax-cosp`` by name. PyPI refuses any
  distribution whose metadata carries a direct-URL dependency, so the
  earlier ``jax-cosp @ git+https://...`` form made the jcm wheel itself
  unpublishable (the 3.0.0rc1 and rc2 uploads were rejected for it). jax-cosp
  is not on PyPI yet: install it from GitHub first
  (``pip install "jax-cosp @ git+https://github.com/climate-analytics-lab/jax-cosp.git"``),
  then ``pip install jcm[cosp]``. The core install and every other extra are
  PyPI-resolvable.

v2.0.0b1
--------

This is the first beta for the v2.0 release line. It is intended for early
users who want the new ECHAM/RRTMGP workflow, composable physics API, and
pluggable dynamical-core interface before the stable v2.0.0 tag.

Install the beta explicitly:

.. code-block:: console

   $ pip install "jcm==2.0.0b1"

Because ``2.0.0b1`` is a Python pre-release, normal ``pip install --upgrade
jcm`` users will continue to receive the latest stable release unless they opt
in with ``--pre`` or an exact version pin.

Highlights
^^^^^^^^^^

- Added the :class:`jcm.dycore.base.DynamicalCore` protocol and moved Dinosaur
  behind the shipped :class:`jcm.dycore.dinosaur.DinosaurDycore` backend.
- Refreshed the v2 documentation around dycore ownership, operator-split
  physics, composable physics, and the ECHAM target configuration.
- Made ECHAM the beta target for climate-quality integrations, especially
  ``physics=echam-rrtmgp grid=echam_t63_l47_hybrid``.
- Added persistent checkpoint/resume support for long and preemptible runs.
- Added ozone climatology forcing for ECHAM-RRTMGP.
- Consolidated shared physical constants behind
  :mod:`jcm.constants`, with runtime overrides via
  :func:`jcm.constants.set_constants` before model construction.
- Stabilized ECHAM cloud, convection, vertical diffusion, gravity-wave,
  aerosol, and surface-process wiring for the T63L47 beta target.
- Updated the Python package version to the canonical PEP 440 pre-release
  string ``2.0.0b1``.

Beta Fixes
^^^^^^^^^^

- ``echam_physics(radiation_scheme="rrtmgp")`` now configures the enclosing
  ``ComposablePhysics.band_config`` for RRTMGP bands, matching the Hydra
  runner path and avoiding broadband aerosol optics in Python-created RRTMGP
  compositions.
- Example notebooks were checked for v2 API drift; the ECHAM demo now uses
  ``predictions.to_xarray()``, ``Model(coords=..., terrain=...)``, and
  ``Parameters.float_zeros()``.

Known Beta Caveats
^^^^^^^^^^^^^^^^^^

- The pluggable dycore interface is present, but the shipped production backend
  remains Dinosaur. The Hydra CLI currently selects Dinosaur explicitly.
- Column-vectorized ECHAM physics still assumes a two-dimensional horizontal
  layout. Non-lat/lon dycores need an adapter or flattening step before using
  the shipped column physics packages.
- The beta is intended for named early users and API feedback. Pin the exact
  beta version in user environments and update deliberately between beta tags.
