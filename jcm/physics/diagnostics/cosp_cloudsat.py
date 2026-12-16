"""CloudSat satellite-simulator diagnostic (COSP warm-rain hook).

Feeds the ECHAM physics state into the external ``jcosp`` package (a JAX
translation of the COSP v2 CloudSat/Quickbeam radar simulator,
https://github.com/climate-analytics-lab/jax-cosp) and surfaces the
Mülmenstädt et al. (2020, doi:10.1126/sciadv.aaz6433) warm-rain occurrence
flags plus CloudSat 2C-PRECIP-COLUMN-style diagnostics as model output. The
climatological warm-rain fraction — the aerosol–cloud-interaction
calibration target of that paper — is ``<warm_rain>/(<warm_rain> +
<cold_rain>)`` computed from the *time-averaged* flags.

Input mapping (and its documented approximations):

* Cloud fraction, gridbox-mean qc/qi and the per-level large-scale rain and
  snow flux profiles come from the ``"clouds"`` CloudData. jcm's Tiedtke
  scheme detrains convective condensate into the same qc/qi fields and no
  separate convective cloud fraction exists, so ALL cloud is presented to
  SCOPS as large-scale (``conv_frac = 0``). This differs from ECHAM-COSP,
  which passes convective cloud separately; revisit if a convective cloud
  fraction diagnostic is ever added.
* Convective precipitation: only the surface flux ``precip_conv`` is
  available from the convection scheme. It is spread uniformly over the
  levels at/below the convective condensate top (where ``qc_conv + qi_conv``
  first becomes nonzero), split rain/snow by the local melting point. This
  is an explicitly-labelled stopgap until Tiedtke's internal per-level flux
  profiles are threaded out; it primarily affects the convective-precip
  radar signal, not the stratiform warm-rain target.
* The physics frame is already TOA-first (level 0 = model top), matching
  jcosp's convention — no vertical flip.
* jcosp's subcolumn sampling is stochastic (SCOPS); the key is derived
  deterministically from the configured seed and the surface-pressure field,
  so a given model state always produces the same subcolumns (mirroring
  COSP's own pressure-based seeding) without any cross-step carry.

The CALIPSO and MODIS simulators (``enable_calipso`` / ``enable_modis``)
run on the SAME SCOPS realization as the radar, which is how COSP itself is
wired: one subcolumn draw feeds every simulator, so the instruments see a
mutually consistent cloud field and the (expensive) sampling is paid once.
They provide the CFMIP diagnostics the AeroCom phase-4 ACI and IMO2020
protocols request (jax-gcm#581):

* CALIPSO ``cltcalipso`` / ``cllcalipso`` / ``clmcalipso`` / ``clhcalipso``
  from ``lidar_optics`` -> ``lidar_subcolumn`` -> ``lidar_column``;
* MODIS ``cltmodis`` / ``clwmodis`` / ``climodis`` / ``tauwmodis`` /
  ``tauimodis`` / ``reffclwmodis`` / ``reffclimodis``.

The joint histograms those simulators compute anyway are emitted too
(jax-gcm#597), flattened to a trailing bin-channel axis that the output
layer expands to ``<name>.<i>`` fields (the ``cosp_precip_cover`` pattern;
``tools/aerocom_cmor.py`` reassembles them into properly-binned CF files):

* MODIS ``clmodis`` (tau x CTP), ``jpdftaureliqmodis`` /
  ``jpdftaureicemodis`` (tau x Reff) and the LWP/IWP x Reff pair
  (``lwpreffmodis`` / ``iwpreffmodis``, Pincus et al. 2023);
* CALIPSO ``cfadLidarsr532`` (scattering ratio x height);
* ISCCP ``clisccp`` (tau x CTP) and ``cltisccp``, via ``enable_isccp``:
  the ICARUS simulator on the same SCOPS realization, with the 10.5-um
  cloud emissivity derived from the condensate paths
  (1 - exp(-k W), Stephens 1978 liquid / Ebert & Curry 1992 ice).

Bin-axis order in the flattened channel is C-order (tau-major for the
tau x CTP histograms); the CTP axis is surface-first, as the jcosp
drivers emit it (matching cosp.F90's output flip).

``parasolRefl`` is NOT available: jax-cosp carries the PARASOL optical-depth
inputs (``tau_sfc_liq``/``tau_sfc_ice``) but no reflectance simulator, so
that one AeroCom field needs upstream work.

Time-mean safety under ``output_averages`` (jax-gcm#1079)
-----------------------------------------------------------

Every field above is written per-step into the ``diagnostics`` dict, which
``output_averages`` accumulates with a plain arithmetic mean
(``jcm.model.integrate``). A plain mean is only the right quantity for an
UNCONDITIONAL per-gridbox mean; three product families here are
CONDITIONAL means (over a subset of steps or subcolumns), so they each carry
a companion field the post-processor (``tools/aerocom_cmor.py``) divides by
to recover the CFMIP/CMIP-defined quantity. All three companions are emitted
unconditionally alongside their field (not just under ``output_averages``),
so the same post-processing recipe is correct whether a file holds time
means or instantaneous snapshots:

* **CALIPSO layer covers** (``cltcalipso``/``cllcalipso``/``clmcalipso``/
  ``clhcalipso``): each is already a mean over that layer's VALID
  subcolumns (jcosp's ``nsublayer`` of ``ncolumns``, ``R_UNDEF`` where
  ``nsublayer == 0`` -- every subcolumn fully attenuated from above before
  reaching it). GOCCP's own averaging POOLS profiles --
  ``sum(ncld)/sum(nsublayer)`` over every contributing step, not a plain
  average of each step's already-divided fraction -- so the field is
  stored pre-multiplied by ``nsublayer/ncolumns`` (recomputed from the
  per-subcolumn scattering ratio jcosp does expose, ``col.sr``, since the
  count itself is not in jcosp's public API) and that same weight is
  emitted as the ``<name>_n`` companion; dividing the time mean of the
  field by the time mean of its companion gives exactly the pooled
  estimate (``ncolumns`` cancels).
* **MODIS/ISCCP sunlit products** (``cltmodis``/``clwmodis``/``climodis``/
  ``cltisccp`` and the joint histograms ``clmodis``/``jpdftaureliqmodis``/
  ``jpdftaureicemodis``/``lwpreffmodis``/``iwpreffmodis``/``clisccp``): these
  simulators retrieve nothing at night (``sunlit = radiation.cos_zenith > 0``,
  not the cached shortwave flux -- see ``__call__``), so
  jcosp reports 0 there; CFMIP/CMIP define them as DAYTIME means, not
  all-steps means. A single shared companion, ``cosp_sunlit`` (1 day / 0
  night), is emitted whenever MODIS or ISCCP is enabled; dividing a field's
  time mean by ``cosp_sunlit``'s recovers the daytime mean. (CALIPSO's
  lidar is active, not passive, so its products need no such correction.)
* **MODIS in-cloud means** (``tauwmodis``/``reffclwmodis``/``lwpmodis`` and
  the ice equivalents ``tauimodis``/``reffclimodis``/``iwpmodis``): jcosp
  forms these as ``mean_or_undef(..., n_wat)``/``n_ice`` — means over only
  the liquid-/ice-detected pixels, 0 where none exist (night, or no cloud
  of that phase). A plain time mean is then biased by how OFTEN such pixels
  occurred, not the in-cloud value itself. Per the CMIP convention (stated
  explicitly for ``reffclwmodis``, applied here to every field jcosp forms
  the same way), the per-step value is stored pre-multiplied by the
  matching cloud fraction (``clwmodis``/``climodis``) rather than emitted
  bare; the in-cloud mean is recovered as
  ``mean(tauwmodis) / mean(clwmodis)`` (etc.). This ratio needs no further
  ``cosp_sunlit`` correction of its own: ``clwmodis``/``climodis`` are
  already 0 at night, so night steps contribute zero weight on both sides
  of the division automatically. This is a genuine change to what the raw
  ``tauwmodis``/``reffclwmodis``/``lwpmodis``/``tauimodis``/
  ``reffclimodis``/``iwpmodis`` fields mean (weighted products, not bare
  in-cloud means) — intentional, so the one post-processing recipe is
  correct for both averaged and instantaneous output.

* **Cloud_cci water paths** (``lwpcci``/``iwpcci``, with MODIS): the same
  MODIS subcolumn retrievals turned into the liquid and ice water paths of
  ESA Cloud_cci's CC4CL retrieval (``jcosp.modis.imager``: its conversion
  constants and optical-depth limit, and its two-phase rule, under which
  every detected subcolumn is booked to liquid or ice by its cloud-top
  phase). They are ALL-SKY grid-box means -- clear subcolumns and those of
  the other phase count as zero, the convention of the product's
  ``lwp_allsky``/``iwp_allsky`` -- so they need no cloud-fraction weight,
  only the daytime one. CC4CL's "day" is a solar zenith angle below 80
  degrees, narrower than ``cosp_sunlit``, so they are zeroed outside it and
  carry their own companion ``cosp_sunlit_cci``; the mean over the daylight
  hours is ``mean(lwpcci) / mean(cosp_sunlit_cci)``. That is every daylight
  step, where the product samples them at its satellites' overpass times;
  the overpass sampling is not modelled. These, not the cloud scheme's
  grid-mean paths, are what to set beside satellite ``lwp``/``clivi``.

COST — these are expensive and are OFF BY DEFAULT for that reason.
Measured at T63L47 on an A100 against the same run with no COSP at all:

    radar only (enable_cosp)            +4.5 %
    radar + MODIS                      +12.8 %
    radar + CALIPSO                    +20.1 %
    radar + MODIS + CALIPSO            +20.4 %

Two things worth knowing. The subcolumn sampling is shared, so MODIS is
nearly free once CALIPSO is paying for the lidar optics (+20.1 -> +20.4 %);
enable both together rather than separately. And CALIPSO is the expensive
one — it builds its own 532 nm optics per subcolumn and regrids onto the
40 x 480 m statistical grid, which the radar path does not do. At ~20 %
this exceeds the ~10 % budget for routinely-on diagnostics, so it is
intended for the AeroCom ACI / IMO2020 runs specifically, not for general
production. ``ncolumns`` trades sampling noise against cost roughly
linearly if a cheaper compromise is wanted.

The jcosp dependency is imported lazily so jcm works without it; install
jax-cosp from GitHub (it is not on PyPI yet) and then the extra:
``pip install "jax-cosp @ git+https://github.com/climate-analytics-lab/jax-cosp.git"``,
``pip install jcm[cosp]``.
"""

from typing import ClassVar

import jax
import jax.numpy as jnp
from flax import nnx

import jcm.constants as c
from jcm.forcing import ForcingData
from jcm.guarded_math import clamped_divide
from jcm.physics.clouds.cloud_data import condensate_masked_cover
from jcm.physics.convection import record as convection_record
from jcm.physics.diagnostics.aerocom import _post_physics_tracer
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics.radiation.cloud_optics import post_physics_effective_radii
from jcm.physics_interface import PhysicsState, PhysicsTendency
from jcm.terrain import TerrainData


def _post_micro_condensate(clouds, diagnostics):
    """Post-microphysics ``(qc, qi)`` for the satellite simulators.

    ``CloudData.qc``/``.qi`` are the STEP-START condensate: the microphysics
    returns its effect as a tendency (operator splitting), so the CloudData
    struct still holds the pre-microphysics values when this term runs. The
    post-microphysics condensate is published on the running ``thermo_run``
    view instead. Using CloudData directly makes every satellite product
    disagree with the saved tracer state whenever microphysics has a non-zero
    tendency — which is essentially always.

    Falls back to CloudData when ``thermo_run`` carries no condensate (a
    configuration without the 1M/2M schemes), so this stays a Python-level
    structural choice and cannot vary between scan steps.
    """
    tr = diagnostics.get("thermo_run") or {}
    qc, qi = tr.get("qc"), tr.get("qi")
    return (clouds.qc if qc is None else qc,
            clouds.qi if qi is None else qi)


# Cloud-particle effective radius [m] at and below which the layer optical depth
# is a constant in the derivative: 1 um is below the smallest cloud droplet or
# ice crystal radius the radiation clamps to (2.5 um), so a smaller value is the
# radius of an empty layer rather than of a particle.
_CLOUD_RADIUS_HOLD_M = 1.0e-6


def _layer_optical_depth(r_eff_liq_um, r_eff_ice_um, pressure_half, qc, qi):
    """Gridbox-mean 0.67 um layer cloud optical depth for the MODIS optics.

    Geometric-optics limit ``tau = 3 W / (2 rho r_eff)`` with ``W`` the layer
    condensate path — the same large-size-parameter form the MODIS simulator
    assumes for its retrievals. The radii [um] are those of ``qc``/``qi``
    (``post_physics_effective_radii``). They are floored so a
    condensate-free layer (r_eff = 0) cannot divide by zero; the guard is
    reached only where the numerator is zero too, or the cover is below
    ~1e-12 and the layer has no cloudy sub-column.
    """
    dm = jnp.diff(pressure_half, axis=0) / c.grav
    # The denominators are ``rho * r`` [kg m-2]; the floor is the 1e-9 m radius
    # and the derivative is held below ``_CLOUD_RADIUS_HOLD_M``, under which the
    # radius is no cloud particle's (the radius of an empty layer is 0).
    tau_liq = clamped_divide(
        1.5 * qc * dm, 1000.0 * (r_eff_liq_um * 1e-6),
        floor=1000.0 * 1e-9, hold=1000.0 * _CLOUD_RADIUS_HOLD_M)
    tau_ice = clamped_divide(
        1.5 * qi * dm, 917.0 * (r_eff_ice_um * 1e-6),
        floor=917.0 * 1e-9, hold=917.0 * _CLOUD_RADIUS_HOLD_M)
    return tau_liq + tau_ice


def _lw_emissivity(qc, qi, pressure_half):
    """Gridbox-mean 10.5-um cloud emissivity per layer, for ISCCP.

    The standard COSP host-side closure: ``dem = 1 - exp(-(k_l W_l + k_i
    W_i))`` on the layer condensate paths, with broadband-window mass
    absorption coefficients (diffusivity folded in) of 0.158 m2 g-1 for
    liquid (Stephens 1978) and 0.0735 m2 g-1 for ice (Ebert & Curry 1992,
    mid-size crystals). jcm's radiation does not expose a per-layer LW
    cloud emissivity, so this is derived here the way the ECHAM and CAM
    COSP interfaces derive theirs; the ISCCP CTP retrieval is sensitive
    to it only through the partial-emissivity adjustment of thin cloud.
    """
    dm = jnp.diff(pressure_half, axis=0) / c.grav
    k_liq = 158.0   # m2/kg
    k_ice = 73.5    # m2/kg
    return 1.0 - jnp.exp(-(k_liq * qc * dm + k_ice * qi * dm))


def _flat_hist(hist):
    """Flatten a (nb1, nb2, ncols) joint histogram to (ncols, nb1*nb2).

    The leading ncols axis and trailing flat bin-channel axis are what the
    output layer's multi-channel expansion expects (it emits one 2-D field
    per channel, ``<name>.<i>``); the C-order flattening (bin1-major) is
    what ``tools/aerocom_cmor.py`` inverts when it reassembles the binned
    file.
    """
    nb1, nb2 = hist.shape[0], hist.shape[1]
    return jnp.moveaxis(hist, -1, 0).reshape(hist.shape[-1], nb1 * nb2)


# Values at or below this are the COSP R_UNDEF missing-data sentinel.
_R_UNDEF_THRESHOLD = -1e20


def _defined(x):
    """Map COSP R_UNDEF sentinels (dark / cloud-free retrievals) to zero.

    Emitting the huge negative sentinel would poison time averages; these
    are grid-box means the protocol explicitly does NOT divide by cloud
    cover, so a cloud-free (or night) box legitimately contributes zero.

    This alone is only correct for fields CFMIP defines as unconditional
    grid-box means. The CALIPSO layer covers and the MODIS/ISCCP sunlit
    products are CONDITIONAL means (over valid profiles / daytime steps
    respectively) and need the companion fields documented in the module
    docstring's "Time-mean safety" section (jax-gcm#1079) in addition to
    this zeroing.
    """
    return jnp.where(x > _R_UNDEF_THRESHOLD, x, 0.0)


class CloudsatCosp(PhysicsTerm):
    """CloudSat radar simulator + warm-rain classification diagnostic.

    Runs downstream of the cloud microphysics (category ``diagnostics``) and
    writes per-gridpoint occurrence fractions over ``ncolumns`` stochastic
    subcolumns:

    - ``cosp_warm_rain`` / ``cosp_cold_rain``: subcolumn fraction whose max
      reflectivity exceeds 0 dBZe with a liquid / ice-topped source layer;
    - ``cosp_warm_drizzle`` / ``cosp_cold_drizzle``: same for the
      (-15, 0] dBZe drizzle regime;
    - ``cosp_pia``: mean path-integrated attenuation (dB);
    - ``cosp_precip_cover``: (ncols, 10) CloudSat precipitation-class cover.

    All are plain arrays, so ``output_averages`` accumulates them into the
    climatology the Mülmenstädt et al. (2015) satellite target is defined on.
    """

    name: ClassVar[str] = "cloudsat_cosp"
    category: ClassVar[str] = "diagnostics"
    # ``pressure_half`` is read unconditionally in ``__call__`` — layer mass
    # for the optical-depth integral, and passed straight to the simulators —
    # so it belongs here. An undeclared unconditional read is exactly what
    # ``requires_audit_test`` exists to catch.
    # ``air_density`` and, on the 1-moment law, ``aerosol`` feed
    # ``post_physics_effective_radii`` (the radii of the condensate the
    # simulators read); every ``echam_physics`` composition carries both.
    requires: ClassVar[tuple[str, ...]] = (
        "clouds", "convection", "pressure_full", "pressure_half",
        "height_full", "height_half", "air_density", "aerosol")
    # Static key set: the diagnostics dict is part of the scan carry, so
    # every enabled simulator must publish the same keys on every step.
    provides: ClassVar[tuple[str, ...]] = (
        "cosp_warm_rain",
        # CALIPSO (enable_calipso). The "_n" companions are the time-mean
        # validity weight each cover needs (jax-gcm#1079; module docstring).
        "cltcalipso", "cllcalipso", "clmcalipso", "clhcalipso",
        "cltcalipso_n", "cllcalipso_n", "clmcalipso_n", "clhcalipso_n",
        "cfadLidarsr532",
        # MODIS (enable_modis). tauwmodis/reffclwmodis/lwpmodis (and the ice
        # equivalents) are cloud-fraction-weighted products, not bare
        # in-cloud means (jax-gcm#1079).
        "cltmodis", "clwmodis", "climodis", "tauwmodis", "tauimodis",
        "reffclwmodis", "reffclimodis", "lwpmodis", "iwpmodis",
        "clmodis", "jpdftaureliqmodis", "jpdftaureicemodis",
        "lwpreffmodis", "iwpreffmodis",
        # MODIS extras (enable_modis and modis_extra): the total optical
        # thickness, weighted by ``cltmodis`` like ``tauwmodis`` is by
        # ``clwmodis``, and the ice-topped tau x CTP histogram.
        "tautmodis", "clmodisice",
        # Cloud_cci water paths from the MODIS retrievals (enable_modis),
        # all-sky and zero outside their own daylight companion.
        "lwpcci", "iwpcci", "cosp_sunlit_cci",
        # ISCCP (enable_isccp)
        "clisccp", "cltisccp",
        # Shared MODIS/ISCCP daytime-mean companion (enable_modis or
        # enable_isccp; jax-gcm#1079).
        "cosp_sunlit",
    )
    # All three same-step: this term runs downstream of the microphysics,
    # convection, radiation and surface terms (class docstring), so
    # ``"radiation"``, ``"surface"`` and ``"thermo_run"`` are always fresh
    # when present; read via ``.get()`` only so this diagnostic also
    # composes without one of them (jax-gcm#673).
    optional_requires: ClassVar[tuple[str, ...]] = (
        "radiation", "surface", "thermo_run",
    )

    def __init__(self, ncolumns: int = 40, overlap: int = 3, seed: int = 0,
                 lut_path=None, enable_calipso: bool = False,
                 enable_modis: bool = False, enable_isccp: bool = False,
                 isccp_emsfc_lw: float = 0.98, modis_extra: bool = False):
        """Configure the simulator; loads the radar Z-scale LUT eagerly.

        ncolumns trades subcolumn sampling noise against cost (COSP's
        canonical value is 100; the flags are time-averaged climatologies,
        so a smaller in-line value is acceptable and cheaper). ``lut_path``
        overrides the packaged 94-GHz single-moment table.
        """
        try:
            import jcosp  # noqa: F401
        except ImportError as err:
            raise ImportError(
                "CloudsatCosp requires the jax-cosp package, which is not on "
                "PyPI yet: pip install \"jax-cosp @ git+https://github.com/"
                "climate-analytics-lab/jax-cosp.git\", then pip install "
                "jcm[cosp]") from err
        import importlib.resources

        from jcosp.radar.optics import load_lut

        if lut_path is None:
            lut_path = (importlib.resources.files("jcosp") / "data"
                        / "quickbeam_lut_94GHz_1M.npz")
        # nnx.data marks the LUT arrays as pytree data on the module.
        self._lut = nnx.data(load_lut(lut_path))
        self.ncolumns = int(ncolumns)
        self.overlap = int(overlap)
        self.seed = int(seed)
        # Static flags (Python branches at trace time), so an unused
        # simulator costs nothing rather than being masked out.
        self.enable_calipso = bool(enable_calipso)
        self.enable_modis = bool(enable_modis)
        self.enable_isccp = bool(enable_isccp)
        # ``tautmodis`` and ``clmodisice`` are only written on request, since
        # the histogram adds 49 output fields to every MODIS run.
        self.modis_extra = bool(modis_extra) and self.enable_modis
        self.isccp_emsfc_lw = float(isccp_emsfc_lw)

    def __call__(
        self,
        state: PhysicsState,
        diagnostics: dict,
        forcing: ForcingData,
        terrain: TerrainData,
    ) -> tuple[PhysicsTendency, dict]:
        """Simulate CloudSat reflectivity and classify warm/cold rain."""
        from jcosp import config as jconfig
        from jcosp.simulator import (
            CloudsatInputs, simulate_cloudsat, simulate_cloudsat_modis)

        clouds = diagnostics["clouds"]
        # Every simulator below sees the SAME post-microphysics condensate as
        # the saved tracer state (see _post_micro_condensate). Bound here,
        # before any consumer, so the radar and imager cannot diverge.
        qc_pm, qi_pm = _post_micro_condensate(clouds, diagnostics)
        conv = diagnostics["convection"]
        # The simulated radar sees convective condensate and precipitation;
        # without them it would report convecting columns as clear.
        convection_record.require_fields(
            conv, ("qc_conv", "qi_conv", "precip_conv"),
            consumer="CloudsatCosp (convective condensate and precipitation)")
        # Use the running thermodynamic state (advanced by radiation, vdiff
        # and convection — the state the cloud microphysics actually saw) so
        # the simulated radar is thermodynamically consistent with the cloud
        # and flux fields; fall back to the step-start state when no
        # upstream term seeded it (Codex review on PR #562).
        thermo_run = diagnostics.get("thermo_run")
        if thermo_run is None:
            temperature = state.temperature
            specific_humidity = state.specific_humidity
        else:
            temperature = thermo_run["temperature"]
            specific_humidity = thermo_run["specific_humidity"]
        nlev, ncols = temperature.shape

        # Effective radii of the condensate every simulator below reads, not
        # the radiation's (``clouds.r_eff_*``, formed from the step-start
        # condensate before the microphysics ran): a layer the microphysics
        # filled after the radiation solve would otherwise carry condensate
        # with a radius of 0. See ``post_physics_effective_radii``.
        prognostic = "qnc" in state.tracers and "qni" in state.tracers
        number_tracers = ((_post_physics_tracer(state, diagnostics, "qnc"),
                           _post_physics_tracer(state, diagnostics, "qni"))
                          if prognostic else None)
        r_liq_um, r_ice_um = post_physics_effective_radii(
            state, diagnostics, forcing, terrain, qc_pm, qi_pm,
            clouds.cloud_fraction, temperature,
            number_tracers=number_tracers)

        # Convective surface precip spread below the convective condensate
        # top (stopgap; see module docstring). The mask is 1 from the first
        # level (from the top) with convective condensate down to the
        # surface, and empty for columns without convective condensate.
        conv_cond = conv.qc_conv + conv.qi_conv
        below_top = jnp.cumsum((conv_cond > 0.0).astype(state.temperature.dtype),
                               axis=0) > 0.0
        conv_flux = conv.precip_conv[None, :] * below_top
        frozen = temperature < c.tmelt
        fl_ccrain = jnp.where(frozen, 0.0, conv_flux)
        fl_ccsnow = jnp.where(frozen, conv_flux, 0.0)

        # Cloud effective radii (um -> m); zero means "PSD defaults" and the
        # remaining hydrometeor slots always use the PSD defaults.
        reff = jnp.zeros((nlev, ncols, jconfig.N_HYDRO),
                         dtype=temperature.dtype)
        reff = reff.at[..., jconfig.I_LSCLIQ].set(r_liq_um * 1e-6)
        reff = reff.at[..., jconfig.I_LSCICE].set(r_ice_um * 1e-6)

        inputs = CloudsatInputs(
            pressure=diagnostics["pressure_full"],
            temperature=temperature,
            specific_humidity=specific_humidity,
            zfull=diagnostics["height_full"],
            # jcosp wants each layer's bottom interface; height_half holds
            # the nlev+1 interfaces top-first.
            zhalf=diagnostics["height_half"][1:],
            # ECHAM hands COSP the cover its radiation used (``cosp_f3d =
            # cld_frc``, mo_psrad_interface.f90 l.414): the step-start cover
            # masked to cells with condensate (mo_radiation.f90 l.433-434).
            # This term simulates the post-physics state instead, so it
            # applies ECHAM's mask to the post-microphysics cover with the
            # post-physics condensate it is given.
            cloud_frac=condensate_masked_cover(
                clouds.cloud_fraction, qc_pm, qi_pm),
            conv_frac=jnp.zeros_like(clouds.cloud_fraction),
            mr_lsliq=qc_pm,
            mr_lsice=qi_pm,
            mr_ccliq=jnp.zeros_like(clouds.qc),
            mr_ccice=jnp.zeros_like(clouds.qc),
            fl_lsrain=clouds.rain_flux,
            fl_lssnow=clouds.snow_flux,
            fl_lsgrpl=jnp.zeros_like(clouds.rain_flux),
            fl_ccrain=fl_ccrain,
            fl_ccsnow=fl_ccsnow,
            land=jnp.reshape(terrain.fmask, (-1,)),
            surfelev=jnp.reshape(terrain.orog, (-1,)),
            # Near-surface air temperature proxy (no 2-m diagnostic in the
            # physics state); only steers the land-point precip-flag path.
            t2m=temperature[-1],
            reff=reff,
        )

        # Deterministic subcolumn key from the seed and the surface-pressure
        # field: same state -> same subcolumns, different steps -> fresh
        # draws (COSP itself seeds SCOPS from surface pressure).
        ps_hash = jnp.sum(
            (state.normalized_surface_pressure * 1e5).astype(jnp.int32))
        key = jax.random.fold_in(jax.random.PRNGKey(self.seed), ps_hash)

        p_half = diagnostics["pressure_half"]

        isccp_out = None
        sunlit = None
        if self.enable_modis or self.enable_isccp:
            # One SCOPS draw feeds radar, imager and ISCCP together (COSP's
            # own wiring), so the subcolumn sampling is paid once. MODIS
            # needs the gridbox-mean 0.67 um layer optical depths of
            # stratiform and convective cloud; jcm detrains convective
            # condensate into the same qc/qi fields and carries no separate
            # convective cloud, so all of it is presented as stratiform
            # (matching the conv_frac = 0 choice above). ISCCP additionally
            # needs the 10.5-um cloud emissivity (derived from the same
            # condensate, see _lw_emissivity), the skin temperature and a
            # day mask; its boxptop also completes the MODIS low-cloud CTP
            # substitution, exactly as in cosp.F90.
            dtau_s = _layer_optical_depth(r_liq_um, r_ice_um, p_half, qc_pm, qi_pm)
            dtau_c = jnp.zeros_like(dtau_s)
            # The day mask gates BOTH simulators' column stage (jcosp always
            # threads ``sunlit`` into ``modis.simulate_modis`` inside
            # ``simulate_cloudsat_modis``, not just the ISCCP branch), so it
            # is computed here whenever either is enabled -- previously this
            # was computed only under ``enable_isccp``, which left MODIS
            # retrieving at night (jcosp's "sunlit everywhere" default for
            # ``sunlit=None``) whenever ISCCP was off (jax-gcm#1079).
            #
            # Read ``radiation.cos_zenith``: it is the CURRENT solar geometry,
            # refreshed on every call (``RadiationData``'s docstring), which is
            # exactly what the day mask needs. (``toa_sw_down`` is the current
            # insolation too, but the zenith is the quantity the mask is about.)
            rad = diagnostics.get("radiation")
            cos_zenith = getattr(rad, "cos_zenith", None)
            sunlit = None if cos_zenith is None else (cos_zenith > 0.0)
            isccp_kwargs = {}
            if self.enable_isccp:
                sfc = diagnostics.get("surface")
                skt = getattr(sfc, "surface_temperature", None)
                if skt is None:
                    skt = temperature[-1]  # lowest-layer T as skin proxy
                isccp_kwargs = dict(
                    run_isccp=True,
                    dem_s=_lw_emissivity(qc_pm, qi_pm, p_half),
                    dem_c=jnp.zeros_like(dtau_c),
                    skt=skt, emsfc_lw=self.isccp_emsfc_lw)
            joint = simulate_cloudsat_modis(
                inputs, self._lut, dtau_s, dtau_c, p_half, key=key,
                ncolumns=self.ncolumns, overlap=self.overlap, sunlit=sunlit,
                **isccp_kwargs)
            # ``ModisOutputs`` wraps optics/subcolumn/column; the column
            # stage holds the gridbox statistics AeroCom asks for. MODIS
            # fields are only EMITTED when enable_modis, even though the
            # joint driver computes them whenever ISCCP runs.
            out = joint.cloudsat
            modis_out = joint.modis.column if self.enable_modis else None
            modis_sub = joint.modis.subcolumn
            isccp_out = joint.isccp.column if self.enable_isccp else None
        else:
            out = simulate_cloudsat(inputs, self._lut, key=key,
                                    ncolumns=self.ncolumns,
                                    overlap=self.overlap)
            modis_out = None

        extra: dict = {}
        if modis_out is not None:
            # jcosp reports the MODIS cloud fractions in percent and the
            # AeroCom/CFMIP request is a fraction, so convert here rather
            # than leaving a factor of 100 for the post-processor.
            clwmodis = _defined(modis_out.cf_liquid) * 0.01
            climodis = _defined(modis_out.cf_ice) * 0.01
            extra.update({
                "cltmodis": _defined(modis_out.cf_total) * 0.01,
                "clwmodis": clwmodis,
                "climodis": climodis,
                # tau/reff/lwp/iwp are jcosp in-cloud means
                # (mean_or_undef(..., n_wat)/n_ice): 0 wherever no
                # liquid/ice pixel was detected (night or no cloud of that
                # phase), so a plain time mean would be biased by HOW OFTEN
                # such a pixel occurred rather than report the in-cloud
                # value. Stored pre-weighted by the matching cloud fraction
                # (CMIP convention) so dividing the time mean by
                # clwmodis'/climodis' time mean recovers the in-cloud mean;
                # see the module docstring's "Time-mean safety" section
                # (jax-gcm#1079) -- this also makes the ratio self-correcting
                # for the night-zeroing below, with no separate
                # ``cosp_sunlit`` division needed for these six fields.
                "tauwmodis": _defined(modis_out.tau_liquid) * clwmodis,
                "tauimodis": _defined(modis_out.tau_ice) * climodis,
                "reffclwmodis": _defined(modis_out.size_liquid) * clwmodis,
                "reffclimodis": _defined(modis_out.size_ice) * climodis,
                "lwpmodis": _defined(modis_out.lwp) * clwmodis,
                "iwpmodis": _defined(modis_out.iwp) * climodis,
                # Joint histograms (jax-gcm#597), percent -> fraction like
                # the scalar covers; accumulating the per-step fields gives
                # the time-MEAN histogram, which is what CFMIP expects
                # (after the ``cosp_sunlit`` daytime correction below).
                "clmodis": _flat_hist(_defined(modis_out.tau_vs_ctp)) * 0.01,
                "jpdftaureliqmodis":
                    _flat_hist(_defined(modis_out.tau_vs_reff_liq)) * 0.01,
                "jpdftaureicemodis":
                    _flat_hist(_defined(modis_out.tau_vs_reff_ice)) * 0.01,
                "lwpreffmodis":
                    _flat_hist(_defined(modis_out.lwp_vs_reff_liq)) * 0.01,
                "iwpreffmodis":
                    _flat_hist(_defined(modis_out.iwp_vs_reff_ice)) * 0.01,
            })
            if self.modis_extra:
                # Total optical thickness: jcosp's mean over ALL detected
                # cloudy subcolumns, stored cloud-fraction weighted like the
                # phase-resolved ``tauwmodis``/``tauimodis`` (so the time-mean
                # ratio with ``cltmodis`` is the in-cloud mean). The ice-topped
                # tau x CTP histogram has the layout and the percent -> fraction
                # conversion of ``clmodis``, and needs the same ``cosp_sunlit``
                # daytime correction.
                extra["tautmodis"] = (_defined(modis_out.tau_total)
                                      * extra["cltmodis"])
                extra["clmodisice"] = (
                    _flat_hist(_defined(modis_out.tau_vs_ctp_ice)) * 0.01)
            # Cloud_cci's water paths from the same subcolumn retrievals
            # (module docstring, "Cloud_cci water paths"). The subcolumn
            # stage is not day-masked by jcosp (only the column stage is),
            # so the retrieval's own daylight limit is applied here; with no
            # radiation diagnostic every point counts as day, as for
            # ``cosp_sunlit``.
            from jcosp.modis.imager import (
                CLOUD_CCI, CLOUD_CCI_MIN_COS_ZENITH, imager_water_paths)
            lwpcci, iwpcci = imager_water_paths(modis_sub, CLOUD_CCI)
            day_cci = (
                jnp.ones((ncols,), dtype=temperature.dtype)
                if cos_zenith is None
                else (cos_zenith > CLOUD_CCI_MIN_COS_ZENITH).astype(
                    temperature.dtype))
            extra.update({
                "lwpcci": lwpcci.astype(temperature.dtype) * day_cci,
                "iwpcci": iwpcci.astype(temperature.dtype) * day_cci,
                "cosp_sunlit_cci": day_cci,
            })

        if isccp_out is not None:
            extra.update({
                "clisccp": _flat_hist(_defined(isccp_out.fq_isccp)) * 0.01,
                "cltisccp": _defined(isccp_out.totalcldarea) * 0.01,
            })

        if self.enable_modis or self.enable_isccp:
            # Shared daytime-mean companion for every MODIS/ISCCP field
            # above that is zeroed at night (cltmodis/clwmodis/climodis/
            # cltisccp and the clmodis/jpdftaure*/lwpreffmodis/iwpreffmodis/
            # clisccp histograms); CFMIP defines those as DAYTIME means, so
            # dividing their time mean by this companion's recovers it
            # (jax-gcm#1079). ``sunlit is None`` means no radiation
            # diagnostic was available (jcosp then treats every point as
            # sunlit, see the computation above), so the companion is all
            # ones -- dividing by it is then a no-op, matching the
            # pre-existing (all-steps) behaviour.
            extra["cosp_sunlit"] = (
                jnp.ones((ncols,), dtype=temperature.dtype) if sunlit is None
                else sunlit.astype(temperature.dtype))

        if self.enable_calipso:
            extra.update(self._calipso(inputs, out, (r_liq_um, r_ice_um),
                                       p_half, temperature, diagnostics))

        zero_tendencies = PhysicsTendency.zeros(state.temperature.shape)
        return zero_tendencies, {
            **diagnostics,
            "cosp_warm_rain": out.warm_rain.warm_rain,
            "cosp_cold_rain": out.warm_rain.cold_rain,
            "cosp_warm_drizzle": out.warm_rain.warm_drizzle,
            "cosp_cold_drizzle": out.warm_rain.cold_drizzle,
            "cosp_pia": out.pia,
            # (ncols, nclass) so the single ncols axis leads and the class
            # axis expands to cosp_precip_cover.0..9 in the output.
            "cosp_precip_cover": out.precip_cover.T,
            **extra,
        }

    def _calipso(self, inputs, cs, radii_um, p_half, temperature, diagnostics):
        """CALIPSO layered cloud cover on the radar's SCOPS realization.

        Reuses ``cs.frac_out``/``cs.prec_frac`` so the lidar sees exactly the
        cloud field the radar saw. ``distribute_hydrometeors`` converts the
        gridbox means into the in-cloud subcolumn mixing ratios the lidar
        optics expect; the four hydrometeor slots the lidar reads are
        large-scale and convective liquid/ice.

        Reusing the realization means reusing its sampling derivative too:
        ``cs.subcolumn_weight`` is jcosp's per-subcolumn weight (value
        exactly one, derivative of the log-probability of that subcolumn's
        cloud profile under SCOPS), and it is the only route by which a
        count of subcolumns responds to the cloud fraction. The joint
        driver threads it through the radar, MODIS and ISCCP itself; this
        path calls the column stage directly, so it passes the weight to
        every statistic over subcolumns formed here. No value depends on it.
        """
        from jcosp import config as jconfig
        from jcosp import surrogate
        from jcosp.inputs import distribute_hydrometeors
        from jcosp.lidar.diagnostics import lidar_column
        from jcosp.lidar.optics import lidar_optics
        from jcosp.lidar.simulator import lidar_subcolumn
        from jcosp.stats import change_vertical_grid

        r_liq_um, r_ice_um = radii_um

        sub = distribute_hydrometeors(
            cs.frac_out, cs.prec_frac, inputs.pressure, inputs.temperature,
            inputs.mr_lsliq, inputs.mr_lsice, inputs.mr_ccliq, inputs.mr_ccice,
            inputs.fl_lsrain, inputs.fl_lssnow, inputs.fl_lsgrpl,
            inputs.fl_ccrain, inputs.fl_ccsnow, reff_in=inputs.reff,
            weights=cs.subcolumn_weight)

        optics = lidar_optics(
            q_lsliq=sub.mr_hydro[..., jconfig.I_LSCLIQ],
            q_lsice=sub.mr_hydro[..., jconfig.I_LSCICE],
            q_cvliq=sub.mr_hydro[..., jconfig.I_CVCLIQ],
            q_cvice=sub.mr_hydro[..., jconfig.I_CVCICE],
            # NOTE the convention differs from the radar path above: the
            # radar reads reff == 0 as "use the PSD defaults", whereas
            # ``lidar_optics`` reads radius <= 0 as "this class is absent
            # from the volume" and returns no particle backscatter. The
            # large-scale radii are formed from the condensate the lidar
            # reads (``post_physics_effective_radii``), so they are positive
            # wherever that condensate sits in resolved cover; the
            # convective classes carry no condensate here and a radius of 0.
            ls_radliq=r_liq_um * 1e-6,
            ls_radice=r_ice_um * 1e-6,
            cv_radliq=jnp.zeros_like(r_liq_um),
            cv_radice=jnp.zeros_like(r_ice_um),
            pressure=inputs.pressure, pressure_half=p_half,
            temperature=inputs.temperature)

        sc = lidar_subcolumn(
            optics.beta_mol, optics.tau_mol, optics.betatot, optics.tautot,
            optics.betatot_ice, optics.tautot_ice,
            optics.betatot_liq, optics.tautot_liq)

        # The widths of the thresholds' derivatives (jcosp's defaults), named
        # here because the count recomputed below has to use the same one
        # ``lidar_column`` does.
        smoothing = surrogate.DEFAULT_SMOOTHING
        col = lidar_column(
            sc.pnorm, sc.pmol, sc.pnorm_perp,
            # COSP passes the LOWER interface of each layer as the category
            # pressure (phalf(2:nlev+1)); p_half is TOA-first with nlev+1
            # entries, so that is everything below the model top.
            p_half[1:], inputs.temperature,
            # zhalf is each layer's BOTTOM interface, (nlev,) — the same
            # slice the radar inputs take from the (nlev+1) half-level
            # array, not the full interface profile.
            diagnostics["height_full"], diagnostics["height_half"][1:],
            weights=cs.subcolumn_weight, smoothing=smoothing)

        # cldlayer is (4, *batch) = low / mid / high / total, in percent,
        # each already a mean over that category's VALID subcolumns
        # (nsublayer of them, out of ncolumns) -- carrying jcosp's R_UNDEF
        # sentinel where nsublayer == 0 (every subcolumn fully attenuated
        # from above before reaching the category; GOCCP's convention is to
        # exclude that profile from the mean, not count it as clear).
        #
        # GOCCP's own time/space averaging POOLS profiles --
        # sum(ncld)/sum(nsublayer) over every contributing profile -- not a
        # plain average of each profile's already-divided fraction, which
        # would give a step where only 1 of ncolumns subcolumns had signal
        # the same weight as one where all of them did (Codex review on
        # this PR). jcosp's public API does not return nsublayer directly
        # (``lidar_column`` only returns the already-divided ``cldlayer``),
        # so it is recomputed here from the per-subcolumn scattering ratio
        # it DOES return (``col.sr``) using only jcosp's PUBLIC pieces: the
        # same regridder (``change_vertical_grid``) ``lidar_column`` uses
        # internally to build the category pressure, and the same public
        # threshold/pressure-boundary constants ``cldfrac`` categorizes
        # with -- not a reimplementation of any private algorithm, just
        # calling the public regridder with the same inputs it already got.
        pplay_r = change_vertical_grid(
            diagnostics["height_full"], diagnostics["height_half"][1:],
            p_half[1:][:, None], jconfig.VGRID_ZL, jconfig.VGRID_ZU)[:, 0]
        # A 0/1 gate with the comparison's value and, as inside
        # ``lidar_column``, a logistic step's derivative (R_UNDEF is far
        # below the threshold: gate 0, no slope).
        srok = surrogate.gt(
            col.sr, jconfig.CALIPSO_S_ATT,
            smoothing.scattering_ratio * jconfig.CALIPSO_S_ATT)
        high_z = (pplay_r > 0.0) & (pplay_r < jconfig.CALIPSO_HIGH_CLOUD_PMAX)
        mid_z = ((pplay_r >= jconfig.CALIPSO_HIGH_CLOUD_PMAX)
                & (pplay_r < jconfig.CALIPSO_MID_CLOUD_PMAX))
        low_z = ~(high_z | mid_z)
        cats = jnp.stack([low_z, mid_z, high_z, jnp.ones_like(low_z)])
        ncolumns = col.sr.shape[1]
        # (4, *batch): per category, how many of ncolumns subcolumns had a
        # usable signal anywhere in it (jcosp's "nsublayer"). Each
        # subcolumn is counted with its weight, so the count carries the
        # same sampling derivative as the ``cldlayer`` it multiplies.
        nsublayer = jnp.stack([
            jnp.sum(cs.subcolumn_weight
                    * surrogate.any_of(srok * cat[:, None], axis=0), axis=0)
            for cat in cats
        ]).astype(col.cldlayer.dtype)
        valid_frac = nsublayer / ncolumns
        # Pre-multiplying by valid_frac (rather than emitting it as a bare
        # 0/1 flag) makes the ratio tools/aerocom_cmor.py forms --
        # mean(cllcalipso)/mean(cllcalipso_n) -- equal to
        # sum(cldlayer_t * nsublayer_t)/sum(nsublayer_t), the exact GOCCP
        # pooled estimate (ncolumns cancels, since it is the same constant
        # at every step this term runs). _defined() still zeros the
        # sentinel first (valid_frac is independently already 0 wherever
        # cldlayer is R_UNDEF -- nsublayer == 0 iff cldlayer == R_UNDEF --
        # so this is defence-in-depth, not load-bearing).
        frac = _defined(col.cldlayer) * 0.01
        weighted = frac * valid_frac
        low, mid, high, total = weighted[0], weighted[1], weighted[2], weighted[3]
        low_n, mid_n, high_n, total_n = (
            valid_frac[0], valid_frac[1], valid_frac[2], valid_frac[3])
        # The scattering-ratio CFAD is already a fraction (of subcolumns,
        # per height bin); flatten (SR_BINS, nvgrid, ncols) to the
        # channel-expansion layout like the other joint histograms. CALIPSO
        # is an active instrument (unlike MODIS/ISCCP), so none of this
        # needs a ``cosp_sunlit``-style day/night correction.
        extra_cfad = {"cfadLidarsr532": _flat_hist(col.cfad_sr)}
        return {**extra_cfad,
                "cllcalipso": low, "clmcalipso": mid,
                "clhcalipso": high, "cltcalipso": total,
                "cllcalipso_n": low_n, "clmcalipso_n": mid_n,
                "clhcalipso_n": high_n, "cltcalipso_n": total_n}
