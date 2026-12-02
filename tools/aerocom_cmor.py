"""Post-process JCM output into AeroCom phase-4 submission files.

Reads the netCDF a JCM run writes and emits **one variable per file** under
the AeroCom naming convention, with CMOR variable names and units.

    python tools/aerocom_cmor.py run_day30.nc --model JCM-v2 \
        --experiment AP4-CTRL-PD-NudClim --period 2010 --out submission/

Filename convention (aci-baseline / imo2020 form)::

    aerocom_<ModelName>_<ExperimentName>_<VariableName>_<VertCoord>_<Period>_<Freq>.nc

AP4-CTRL uses a phase-4 variant with ``aerocom4_`` and the simulation name
folded into the experiment field; pass ``--convention aerocom4`` for that.

``<ModelName>`` may not contain underscores (use ``-``) and is capped at 20
characters — enforced here rather than discovered at submission.

Vertical orientation
--------------------
JCM writes output **surface-first** (level index 0 is the surface; see
CLAUDE.md). This script does not reorder levels by default, because the
protocol specifies the *coordinate type* (``ModelLevel``/``Surface``/
``Column``/``TOA``) rather than an ordering, and models submit on their
native grid. Pass ``--flip-levels`` to write TOA-first if your AeroCom
contact asks for it, and record the choice in the submission notes.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import xarray as xr

# jcm name -> (CMOR name, units, vertical coordinate type, scale, offset)
#
# ``scale``/``offset`` convert jcm units to the units AeroCom requests.
# Only variables JCM actually writes are listed; the remaining requested
# fields need model-side work (see jax-gcm#581).
NAME_MAP: dict[str, tuple[str, str, str, float, float]] = {
    # --- radiative fluxes (TOA / surface) ---
    "radiation.toa_lw_up": ("rlut", "W m-2", "TOA", 1.0, 0.0),
    "radiation.toa_lw_up_clear": ("rlutcs", "W m-2", "TOA", 1.0, 0.0),
    "radiation.toa_sw_up": ("rsut", "W m-2", "TOA", 1.0, 0.0),
    "radiation.toa_sw_up_clear": ("rsutcs", "W m-2", "TOA", 1.0, 0.0),
    "radiation.toa_sw_down": ("rsdt", "W m-2", "TOA", 1.0, 0.0),
    "radiation.surface_sw_down": ("rsds", "W m-2", "Surface", 1.0, 0.0),
    "radiation.surface_lw_down": ("rlds", "W m-2", "Surface", 1.0, 0.0),
    "radiation.surface_sw_up": ("rsus", "W m-2", "Surface", 1.0, 0.0),
    "radiation.surface_lw_up": ("rlus", "W m-2", "Surface", 1.0, 0.0),
    # --- turbulent fluxes ---
    "surface.latent_heat_flux": ("hfls", "W m-2", "Surface", 1.0, 0.0),
    "surface.sensible_heat_flux": ("hfss", "W m-2", "Surface", 1.0, 0.0),
    # CMIP's hfss is the dry-cp sensible heat; ECHAM's own ``ahfs`` above
    # carries the evaporated vapour's enthalpy. Later entries win, so the
    # dry flux replaces it when the run saved it.
    "surface.sensible_heat_flux_dry": ("hfss", "W m-2", "Surface", 1.0, 0.0),
    # --- basic state ---
    "surface_pressure": ("ps", "Pa", "Surface", 1.0, 0.0),
    "surface.surface_temperature": ("ts", "K", "Surface", 1.0, 0.0),
    "temperature": ("ta", "K", "ModelLevel", 1.0, 0.0),
    "specific_humidity": ("hus", "kg kg-1", "ModelLevel", 1.0, 0.0),
    "relative_humidity": ("hur", "%", "ModelLevel", 100.0, 0.0),
    "u_wind": ("ua", "m s-1", "ModelLevel", 1.0, 0.0),
    "v_wind": ("va", "m s-1", "ModelLevel", 1.0, 0.0),
    "pressure_full": ("pfull", "Pa", "ModelLevel", 1.0, 0.0),
    # ``height_full`` is already geopotential HEIGHT in metres. jcm also
    # writes ``geopotential`` in m2/s2 (see the dynamics units table); it
    # is mapped with the explicit 1/g conversion so a run that only saved
    # the potential still produces a correct ``zg``. When both are
    # present the height wins (dict order below, resolved in convert()).
    "geopotential": ("zg", "m", "ModelLevel", 1.0 / 9.80665, 0.0),
    "height_full": ("zg", "m", "ModelLevel", 1.0, 0.0),
    "air_density": ("rho", "kg m-3", "ModelLevel", 1.0, 0.0),
    "layer_thickness": ("dzhalf", "m", "ModelLevel", 1.0, 0.0),
    # --- clouds ---
    "radiation.total_cloud_cover": ("clt", "1", "Column", 1.0, 0.0),
    "clouds.cloud_fraction": ("cl", "1", "ModelLevel", 1.0, 0.0),
    "qc": ("clw", "kg kg-1", "ModelLevel", 1.0, 0.0),
    "qi": ("cli", "kg kg-1", "ModelLevel", 1.0, 0.0),
    # CloudData.droplet_number's convention differs by scheme (grid-mean
    # under 2M, in-cloud under 1M; #1053) and AerocomDiagnostics already
    # resolves that into a single grid-mean volumetric profile for the
    # CMOR writer, so map that rather than the raw CloudData field.
    "aerocom_cdnc3d": ("cdnc3d", "m-3", "ModelLevel", 1.0, 0.0),
    # The radii of the saved condensate (clw/cli above), in metres, which
    # AerocomDiagnostics forms with the radiation's law. ``clouds.r_eff_*``
    # are the radiation's radii of the step-start condensate, held between
    # radiation solves, so they are not mapped.
    "aerocom_cdr3d": ("cdr3d", "m", "ModelLevel", 1.0, 0.0),
    "aerocom_icr3d": ("icr3d", "m", "ModelLevel", 1.0, 0.0),
    # --- precipitation ---
    "clouds.precip_rain": ("prlr", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "clouds.precip_snow": ("prls", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "convection.precip_conv": ("prc", "kg m-2 s-1", "Surface", 1.0, 0.0),
    # --- aerosol optics ---
    # Column AOD at ~550 nm: MACv2-SP publishes it as ``macsp.od550aer``; JAM
    # (without the aerocom_optics Mie pass) as the band-centre-approx
    # ``jam_optics.aod_550`` (#640). Either maps to od550aer; the exact-
    # wavelength ``od550aer`` diagnostic below supersedes both when present
    # (later entries win in ``convert``).
    "macsp.od550aer": ("od550aer", "1", "Column", 1.0, 0.0),
    "jam_optics.aod_550": ("od550aer", "1", "Column", 1.0, 0.0),
    # --- CFMIP satellite simulators (jax-gcm#581) ---
    # CALIPSO and MODIS cloud products. jcm already emits these under their
    # CMOR names, so the mapping is mostly identity — but without an entry
    # here ``convert`` drops them into ``skipped``, and the advertised
    # echam-jam-aci run would produce the diagnostics and then no submission
    # files for them. Cloud FRACTIONS are stored as 0-1 fractions and CMOR
    # wants percent, hence the x100; the MODIS effective radii are metres in
    # jcosp and CMOR wants metres, so those pass through.
    "cltcalipso": ("cltcalipso", "%", "Column", 100.0, 0.0),
    "cllcalipso": ("cllcalipso", "%", "Column", 100.0, 0.0),
    "clmcalipso": ("clmcalipso", "%", "Column", 100.0, 0.0),
    "clhcalipso": ("clhcalipso", "%", "Column", 100.0, 0.0),
    "cltmodis": ("cltmodis", "%", "Column", 100.0, 0.0),
    "clwmodis": ("clwmodis", "%", "Column", 100.0, 0.0),
    "climodis": ("climodis", "%", "Column", 100.0, 0.0),
    "tauwmodis": ("tauwmodis", "1", "Column", 1.0, 0.0),
    "tauimodis": ("tauimodis", "1", "Column", 1.0, 0.0),
    "reffclwmodis": ("reffclwmodis", "m", "Column", 1.0, 0.0),
    "reffclimodis": ("reffclimodis", "m", "Column", 1.0, 0.0),
    "lwpmodis": ("lwpmodis", "kg m-2", "Column", 1.0, 0.0),
    "iwpmodis": ("iwpmodis", "kg m-2", "Column", 1.0, 0.0),
    # CloudSat warm-rain occurrence: the ACI calibration target of
    # Muelmenstaedt et al. (2020). Not a CMIP variable, kept under its own
    # name so the submission still carries it.
    "cosp_warm_rain": ("cospwarmrain", "1", "Column", 1.0, 0.0),
    # ISCCP total cloud area (tau >= 0.3), stored as a fraction like the
    # other simulator covers; CMIP wants percent. The clisccp histogram is
    # reassembled separately (see _HISTOGRAMS below).
    "cltisccp": ("cltisccp", "%", "Column", 100.0, 0.0),
    # --- spectral aerosol optics (jax-gcm#584) ---
    # These come from the diagnostic Mie pass at the OBSERVATION
    # wavelengths, so ``od550aer`` here is at exactly 550 nm. It is listed
    # after ``macsp.od550aer`` / ``jam_optics.aod_550`` (band-centre AODs)
    # deliberately: later entries win, so the exact-wavelength field
    # supersedes the band-centre one when a run has both.
    "od550aer": ("od550aer", "1", "Column", 1.0, 0.0),
    "abs550aer": ("abs550aer", "1", "Column", 1.0, 0.0),
    "od355aer": ("od355aer", "1", "Column", 1.0, 0.0),
    "od440aer": ("od440aer", "1", "Column", 1.0, 0.0),
    "od670aer": ("od670aer", "1", "Column", 1.0, 0.0),
    "od865aer": ("od865aer", "1", "Column", 1.0, 0.0),
    "ssa440aer": ("ssa440aer", "1", "Column", 1.0, 0.0),
    "ang4487aer": ("ang4487aer", "1", "Column", 1.0, 0.0),
    "aerindex": ("aerindex", "1", "Column", 1.0, 0.0),
    "ec355aer": ("ec355aer", "m-1", "ModelLevel", 1.0, 0.0),
    # Column Angstrom exponent: MACv2-SP's plume value or JAM's 550/865 band
    # ratio (#640). ``ang550865aer`` from the aerocom_optics Mie pass, when
    # present, is the higher-fidelity field.
    "macsp.angstrom": ("angstrm", "1", "Column", 1.0, 0.0),
    "jam_optics.angstrom": ("angstrm", "1", "Column", 1.0, 0.0),
    # --- microphysical process rates (jax-gcm#585), column-integrated ---
    "autoconv": ("autoconv", "kg m-2 s-1", "Column", 1.0, 0.0),
    "accretn": ("accretn", "kg m-2 s-1", "Column", 1.0, 0.0),
    "wbf": ("wbf", "kg m-2 s-1", "Column", 1.0, 0.0),
    # --- emission fluxes, summed per species over all emitting terms ---
    "emi_so2": ("emi_so2", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "emi_so4": ("emi_so4", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "emi_bc": ("emi_bc", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "emi_oc": ("emi_oc", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "emi_poa": ("emi_poa", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "emi_soa": ("emi_soa", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "emi_ss": ("emi_ss", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "emi_du": ("emi_du", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "emi_moa": ("emi_moa", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "emi_dms": ("emi_dms", "kg m-2 s-1", "Surface", 1.0, 0.0),
    # --- aerosol-free (noa) radiation, jax-gcm#583 ---
    "radiation.toa_sw_up_noa": ("rsutnoa", "W m-2", "TOA", 1.0, 0.0),
    "radiation.toa_lw_up_noa": ("rlutnoa", "W m-2", "TOA", 1.0, 0.0),
    "radiation.toa_sw_up_clear_noa": ("rsutcsnoa", "W m-2", "TOA", 1.0, 0.0),
    "radiation.toa_lw_up_clear_noa": ("rlutcsnoa", "W m-2", "TOA", 1.0, 0.0),
    # --- near-surface / column meteorology (jax-gcm#581 residuals) ---
    "aerocom_tas": ("tas", "K", "Surface", 1.0, 0.0),
    "aerocom_uas": ("uas", "m s-1", "Surface", 1.0, 0.0),
    "aerocom_vas": ("vas", "m s-1", "Surface", 1.0, 0.0),
    "aerocom_dew2": ("dew2", "K", "Surface", 1.0, 0.0),
    "aerocom_psl": ("psl", "Pa", "Surface", 1.0, 0.0),
    "aerocom_prsn": ("prsn", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "aerocom_prcr": ("prcr", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "aerocom_prcs": ("prcs", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "aerocom_wbase": ("wbase", "m s-1", "Surface", 1.0, 0.0),
    "aerocom_ptp": ("ptp", "Pa", "Surface", 1.0, 0.0),
    # --- biomass-burning emission splits (MMPPE) ---
    "emi_bb_so2": ("emi_bb_so2", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "emi_bb_bc": ("emi_bb_bc", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "emi_bb_oc": ("emi_bb_oc", "kg m-2 s-1", "Surface", 1.0, 0.0),
    # --- boundary layer ---
    "vertical_diffusion.pbl_height": ("hdtcbl", "m", "Surface", 1.0, 0.0),
    # --- AerocomDiagnostics term output ---
    "aerocom_clt": ("clt", "1", "Column", 1.0, 0.0),
    "aerocom_ttop": ("ttop", "K", "Column", 1.0, 0.0),
    "aerocom_cdr": ("cdr", "m", "Column", 1.0, 0.0),
    "aerocom_icr": ("icr", "m", "Column", 1.0, 0.0),
    "aerocom_cdnc": ("cdnc", "m-3", "Column", 1.0, 0.0),
    "aerocom_lcc": ("lcc", "1", "Column", 1.0, 0.0),
    "aerocom_icc": ("icc", "1", "Column", 1.0, 0.0),
    "aerocom_cod": ("cod", "1", "Column", 1.0, 0.0),
    "aerocom_codliq": ("codliq", "1", "Column", 1.0, 0.0),
    "aerocom_codice": ("codice", "1", "Column", 1.0, 0.0),
    "aerocom_lwp": ("lwp", "kg m-2", "Column", 1.0, 0.0),
    "aerocom_iwp": ("iwp", "kg m-2", "Column", 1.0, 0.0),
    "aerocom_cllvi": ("cllvi", "kg m-2", "Column", 1.0, 0.0),
    "aerocom_clivi": ("clivi", "kg m-2", "Column", 1.0, 0.0),
    "aerocom_prw": ("prw", "kg m-2", "Column", 1.0, 0.0),
    "aerocom_cdnum": ("cdnum", "m-2", "Column", 1.0, 0.0),
    "aerocom_icnum": ("icnum", "m-2", "Column", 1.0, 0.0),
    "aerocom_albedo": ("albedo", "1", "Column", 1.0, 0.0),
    "aerocom_lts": ("lts", "K", "Surface", 1.0, 0.0),
    # 2-D fields on pressure surfaces: none of the AeroCom vertical-
    # coordinate words fits a 200 hPa wind exactly; "Column" (a 2-D field
    # characterising the column) is the least wrong, and "Surface" would be
    # actively misleading. Recorded in the submission notes.
    "aerocom_u200": ("u200", "m s-1", "Column", 1.0, 0.0),
    "aerocom_v200": ("v200", "m s-1", "Column", 1.0, 0.0),
    "aerocom_u700": ("u700", "m s-1", "Column", 1.0, 0.0),
    "aerocom_v700": ("v700", "m s-1", "Column", 1.0, 0.0),
    "aerocom_w500": ("w500", "Pa s-1", "Column", 1.0, 0.0),
    "aerocom_w700": ("w700", "Pa s-1", "Column", 1.0, 0.0),
    "aerocom_wap": ("wap", "Pa s-1", "ModelLevel", 1.0, 0.0),
    "aerocom_N70": ("N70", "m-3", "ModelLevel", 1.0, 0.0),
    "aerocom_N100": ("N100", "m-3", "ModelLevel", 1.0, 0.0),
    "aerocom_PM1": ("PM1", "kg m-3", "ModelLevel", 1.0, 0.0),
    "aerocom_PM10": ("PM10", "kg m-3", "ModelLevel", 1.0, 0.0),
    # CCN at fixed supersaturation and dry-diameter-binned number (groups
    # ``ccn3d`` / ``ccn``); see jcm/physics/diagnostics/aerocom.py.
    "aerocom_ccn01": ("ccn01", "m-3", "ModelLevel", 1.0, 0.0),
    "aerocom_ccn03": ("ccn03", "m-3", "ModelLevel", 1.0, 0.0),
    "aerocom_ccn05": ("ccn05", "m-3", "ModelLevel", 1.0, 0.0),
    "aerocom_ccn01sf": ("ccn01sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_ccn03sf": ("ccn03sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_ccn05sf": ("ccn05sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_ccn01bl": ("ccn01bl", "m-3", "Surface", 1.0, 0.0),
    "aerocom_ccn03bl": ("ccn03bl", "m-3", "Surface", 1.0, 0.0),
    "aerocom_ccn01vi": ("ccn01vi", "m-2", "Column", 1.0, 0.0),
    "aerocom_ccn03vi": ("ccn03vi", "m-2", "Column", 1.0, 0.0),
    "aerocom_conccn30_50sf": ("conccn30_50sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_conccn50_100sf": ("conccn50_100sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_conccn100_500sf": ("conccn100_500sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_conccn250_500sf": ("conccn250_500sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_conccn500_800sf": ("conccn500_800sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_conccn150vi": ("conccn150vi", "m-2", "Column", 1.0, 0.0),
}

# Deposition fluxes (dry_* from sedimentation, wet_* from scavenging),
# written under AeroCom's dry<spec>/wet<spec> convention.
DEPOSITION_SPECIES = ("so4", "bc", "oc", "poa", "soa", "ss", "du", "moa")


def _collect_deposition(ds: xr.Dataset) -> dict[str, xr.DataArray]:
    out: dict[str, xr.DataArray] = {}
    for spec in DEPOSITION_SPECIES:
        for kind in ("dry", "wet"):
            src = f"{kind}_{spec}"
            if src in ds.data_vars:
                out[f"{kind}{spec}"] = ds[src]
    return out


# Column burdens arrive pre-summed per species from AerocomDiagnostics
# (interstitial + cloud-borne + gas), so the writer only renames them.
BURDEN_SPECIES = ("so4", "bc", "oc", "poa", "soa", "ss", "du", "moa",
                  "dms", "so2", "h2so4", "soag")


# CF standard names for the subset where the mapping is unambiguous. The
# short CMOR id is NOT a CF standard name, so anything absent here simply
# gets no ``standard_name`` attribute (which is optional) rather than a
# guessed one that a CF checker would reject.
CF_STANDARD_NAMES = {
    "wap": "lagrangian_tendency_of_air_pressure",
    "w500": "lagrangian_tendency_of_air_pressure",
    "w700": "lagrangian_tendency_of_air_pressure",
    "ta": "air_temperature",
    "ps": "surface_air_pressure",
    "ts": "surface_temperature",
    "hus": "specific_humidity",
    "hur": "relative_humidity",
    "ua": "eastward_wind",
    "va": "northward_wind",
    "zg": "geopotential_height",
    "rho": "air_density",
    "clt": "cloud_area_fraction",
    "cl": "cloud_area_fraction_in_atmosphere_layer",
    "clw": "mass_fraction_of_cloud_liquid_water_in_air",
    "cli": "mass_fraction_of_cloud_ice_in_air",
    "lwp": "atmosphere_mass_content_of_cloud_liquid_water",
    "iwp": "atmosphere_mass_content_of_cloud_ice",
    "prw": "atmosphere_mass_content_of_water_vapor",
    "rlut": "toa_outgoing_longwave_flux",
    "rlutcs": "toa_outgoing_longwave_flux_assuming_clear_sky",
    "rsut": "toa_outgoing_shortwave_flux",
    "rsutcs": "toa_outgoing_shortwave_flux_assuming_clear_sky",
    "rsdt": "toa_incoming_shortwave_flux",
    "rsds": "surface_downwelling_shortwave_flux_in_air",
    "rsus": "surface_upwelling_shortwave_flux_in_air",
    "rlds": "surface_downwelling_longwave_flux_in_air",
    "rlus": "surface_upwelling_longwave_flux_in_air",
    "hfls": "surface_upward_latent_heat_flux",
    "hfss": "surface_upward_sensible_heat_flux",
    "cltcalipso": "cloud_area_fraction",
    "cllcalipso": "cloud_area_fraction_in_atmosphere_layer",
    "clmcalipso": "cloud_area_fraction_in_atmosphere_layer",
    "clhcalipso": "cloud_area_fraction_in_atmosphere_layer",
    "cltmodis": "cloud_area_fraction",
    "cltisccp": "cloud_area_fraction",
    "tas": "air_temperature",
    "uas": "eastward_wind",
    "vas": "northward_wind",
    "dew2": "dew_point_temperature",
    "psl": "air_pressure_at_mean_sea_level",
    "prsn": "snowfall_flux",
    "ptp": "tropopause_air_pressure",
    "rsutnoa": "toa_outgoing_shortwave_flux",
    "rlutnoa": "toa_outgoing_longwave_flux",
    "clwmodis": "liquid_water_cloud_area_fraction",
    "climodis": "ice_cloud_area_fraction",
    "tauwmodis": "atmosphere_optical_thickness_due_to_cloud",
    "tauimodis": "atmosphere_optical_thickness_due_to_cloud",
    "reffclwmodis": "effective_radius_of_cloud_liquid_water_particles",
    "reffclimodis": "effective_radius_of_cloud_ice_particles",
    "lwpmodis": "atmosphere_mass_content_of_cloud_liquid_water",
    "iwpmodis": "atmosphere_mass_content_of_cloud_ice",
    "od550aer": "atmosphere_optical_thickness_due_to_ambient_aerosol_particles",
    "abs550aer": "atmosphere_absorption_optical_thickness_due_to_ambient_aerosol_particles",
    "od550so4": "atmosphere_optical_thickness_due_to_sulfate_ambient_aerosol_particles",
    "od550bc": "atmosphere_optical_thickness_due_to_black_carbon_ambient_aerosol_particles",
    "od550oa": "atmosphere_optical_thickness_due_to_particulate_organic_matter_ambient_aerosol_particles",
    "od550ss": "atmosphere_optical_thickness_due_to_sea_salt_ambient_aerosol_particles",
    "od550dust": "atmosphere_optical_thickness_due_to_dust_ambient_aerosol_particles",
    "od550aerh2o": "atmosphere_optical_thickness_due_to_water_in_ambient_aerosol_particles",
    "ec355aer": "volume_extinction_coefficient_in_air_due_to_ambient_aerosol_particles",
    "ang4487aer": "angstrom_exponent_of_ambient_aerosol_in_air",
}

VALID_VERT = ("Surface", "TOA", "Column", "ModelLevel")


def _check_model_name(name: str) -> str:
    if "_" in name:
        raise SystemExit(
            f"--model {name!r}: underscores are not allowed in <ModelName> "
            "(AeroCom convention); use '-' instead.")
    if len(name) > 20:
        raise SystemExit(
            f"--model {name!r}: <ModelName> is capped at 20 characters "
            f"(got {len(name)}).")
    return name


def _filename(convention, model, experiment, var, vert, period, freq):
    if convention == "aerocom4":
        # phase-4 form: aerocom4_<Model>_<Exp>-<Sim>_<Var>_<Vert>_<Year>_<Freq>.nc
        return f"aerocom4_{model}_{experiment}_{var}_{vert}_{period}_{freq}.nc"
    return f"aerocom_{model}_{experiment}_{var}_{vert}_{period}_{freq}.nc"


def _collect_burdens(ds: xr.Dataset) -> dict[str, xr.DataArray]:
    """Rename the per-species column burdens to their CMOR names."""
    out: dict[str, xr.DataArray] = {}
    for spec in BURDEN_SPECIES:
        src = f"aerocom_burden_{spec}"
        if src in ds.data_vars:
            out[f"burden_{spec}"] = ds[src]
    return out


# COSP joint histograms: emitted by the model as flattened bin channels
# ``<name>.<i>`` (the output layer's multi-channel expansion), reassembled
# here into properly-binned variables with CF bounds. Bin tables mirror
# jcosp/config.py (cosp_config.F90 / Pincus et al. 2023) and are
# cross-checked against the live jcosp values by
# ``CmorWriterTest.test_histogram_bins_match_jcosp``. Axis order of the
# flat channel is C-order, first axis major; the CTP axes are
# surface-first, as the jcosp drivers emit them (cosp.F90's output flip).
_TAU_CENTERS = [0.15, 0.80, 2.45, 6.5, 16.2, 41.5, 100.0]
_TAU_EDGES = [0.0, 0.3, 1.3, 3.6, 9.4, 23.0, 60.0, 10000.0]
_CTP_CENTERS_PA = [90000.0, 74000.0, 62000.0, 50000.0, 37500.0, 24500.0, 9000.0]
_CTP_EDGES_PA = [100000.0, 80000.0, 68000.0, 56000.0, 44000.0, 31000.0,
                 18000.0, 0.0]
_REFF_LIQ_EDGES = [0.0, 4.0e-6, 8e-6, 1.0e-5, 1.25e-5, 1.5e-5, 2.0e-5,
                   3.0e-5, 1.0e-2]
_REFF_ICE_EDGES = [0.0, 5.0e-6, 1.0e-5, 2.0e-5, 3.0e-5, 4.0e-5, 5.0e-5,
                   6.0e-5, 1.0e-2]
_LWP_EDGES = [0.0, 0.01, 0.03, 0.06, 0.10, 0.15, 0.25, 20.0]
_IWP_EDGES = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 1.00, 20.0]
# CALIPSO SR CFAD: 15 scattering-ratio bins x 40 height levels (480 m).
# SR edges are cosp_config.F90's calipso_histBsct (-1 is the "no signal"
# floor; 999 the physical SR cap).
_SR_EDGES = [-1.0, 0.01, 1.2, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 30.0,
             40.0, 50.0, 60.0, 80.0, 999.0]
_CFAD_NLEV, _CFAD_DZ = 40, 480.0


def _centers(edges):
    return [0.5 * (a + b) for a, b in zip(edges[:-1], edges[1:])]


# name -> (dim1 name, centers1, edges1, dim2 name, centers2, edges2,
#          units, scale, standard_name or None)
_HISTOGRAMS = {
    "clmodis": ("tau", _TAU_CENTERS, _TAU_EDGES,
                "plev7", _CTP_CENTERS_PA, _CTP_EDGES_PA,
                "%", 100.0, "cloud_area_fraction_in_atmosphere_layer"),
    "clisccp": ("tau", _TAU_CENTERS, _TAU_EDGES,
                "plev7", _CTP_CENTERS_PA, _CTP_EDGES_PA,
                "%", 100.0, "cloud_area_fraction_in_atmosphere_layer"),
    "jpdftaureliqmodis": ("tau", _TAU_CENTERS, _TAU_EDGES,
                          "effectiveRadiusLiq", _centers(_REFF_LIQ_EDGES),
                          _REFF_LIQ_EDGES, "%", 100.0, None),
    "jpdftaureicemodis": ("tau", _TAU_CENTERS, _TAU_EDGES,
                          "effectiveRadiusIce", _centers(_REFF_ICE_EDGES),
                          _REFF_ICE_EDGES, "%", 100.0, None),
    "lwpreffmodis": ("lwp", _centers(_LWP_EDGES), _LWP_EDGES,
                     "effectiveRadiusLiq", _centers(_REFF_LIQ_EDGES),
                     _REFF_LIQ_EDGES, "%", 100.0, None),
    "iwpreffmodis": ("iwp", _centers(_IWP_EDGES), _IWP_EDGES,
                     "effectiveRadiusIce", _centers(_REFF_ICE_EDGES),
                     _REFF_ICE_EDGES, "%", 100.0, None),
    "cfadLidarsr532": ("scatratio", _centers(_SR_EDGES), _SR_EDGES,
                       "alt40", [(_CFAD_NLEV - 1 - i) * _CFAD_DZ + _CFAD_DZ / 2
                                 for i in range(_CFAD_NLEV)], None,
                       "1", 1.0,
                       "histogram_of_backscattering_ratio_over_height_above_reference_ellipsoid"),
}


def _collect_histograms(ds: xr.Dataset) -> tuple[dict[str, xr.Dataset], set[str]]:
    """Reassemble flattened ``<name>.<i>`` histogram channels.

    Returns per-histogram single-variable Datasets (the variable plus its
    bin coordinates and CF ``bounds`` variables) and the set of source
    channel names consumed, so the skipped-variables report stays honest.
    """
    out: dict[str, xr.Dataset] = {}
    consumed: set[str] = set()
    for name, (d1, c1, e1, d2, c2, e2, units, scale, std) in _HISTOGRAMS.items():
        n1, n2 = len(c1), len(c2)
        srcs = [f"{name}.{i}" for i in range(n1 * n2)]
        if not all(v in ds.data_vars for v in srcs):
            continue
        channels = xr.concat([ds[v] for v in srcs], dim="__bin__")
        stacked = channels.data.reshape((n1, n2) + channels.shape[1:]) * scale
        da = xr.DataArray(
            stacked,
            dims=(d1, d2) + tuple(channels.dims[1:]),
            coords={d1: c1, d2: c2,
                    **{k: v for k, v in channels.coords.items()
                       if k in channels.dims}},
            name=name,
        )
        attrs = {"units": units, "long_name": name}
        if std is not None:
            attrs["standard_name"] = std
        pieces = {name: da}
        for dim, edges in ((d1, e1), (d2, e2)):
            if edges is None:
                continue
            bounds = [[a, b] for a, b in zip(edges[:-1], edges[1:])]
            pieces[f"{dim}_bnds"] = xr.DataArray(
                bounds, dims=(dim, "bnds"), name=f"{dim}_bnds")
            da.coords[dim].attrs["bounds"] = f"{dim}_bnds"
        da.attrs.update(attrs)
        out[name] = xr.Dataset(pieces)
        consumed.update(srcs)
    return out, consumed


# jcm species -> AeroCom component suffix. The organic species (MAM4's
# primary, secondary and marine; M7's single ``oc``) are reported as one
# ``oa`` component, which is what the protocol asks for; the raw per-species
# fields stay in the model output if a finer split is wanted.
_OPTICS_COMPONENT = {
    "so4": "so4", "bc": "bc", "du": "dust", "ss": "ss", "wat": "aerh2o",
    "poa": "oa", "soa": "oa", "moa": "oa", "oc": "oa",
}


def _collect_optics(ds: xr.Dataset) -> tuple[dict[str, xr.DataArray], set[str]]:
    """Group the per-species optics into AeroCom components (jax-gcm#584).

    Several jcm species map to one AeroCom component, so contributions are
    SUMMED rather than overwritten. Per-mode fields are passed through
    under their own names — they are a JAM extra, not part of the protocol,
    but they are what makes a size-resolved AOD evaluation possible.

    Also returns the set of SOURCE variable names consumed, so ``convert``
    can keep them out of the "had no AeroCom mapping" report — that report
    is the coverage-gap watchdog, and it must not list variables that were
    in fact written.
    """
    out: dict[str, xr.DataArray] = {}
    consumed: set[str] = set()
    for var in ds.data_vars:
        for prefix in ("od550_", "abs550_"):
            if not str(var).startswith(prefix):
                continue
            rest = str(var)[len(prefix):]
            if rest.startswith("mode_"):
                out[str(var)] = ds[var]
                consumed.add(str(var))
                break
            comp = _OPTICS_COMPONENT.get(rest)
            if comp is None:
                break
            name = f"{prefix[:-1]}{comp}"
            out[name] = out[name] + ds[var] if name in out else ds[var]
            consumed.add(str(var))
            break
    return out, consumed


# --- COSP time-mean safety (jax-gcm#1079) ---------------------------------
#
# ``CloudsatCosp`` emits several conditional-mean products that a plain
# ``output_averages`` time mean does not recover correctly; it ALSO emits a
# companion field alongside each one (see
# ``jcm/physics/diagnostics/cosp_cloudsat.py``'s "Time-mean safety"
# docstring section) that lets this post-processor divide the time mean of
# the field by the time mean of its companion and get the CFMIP/CMIP
# quantity back. This holds whether the input file carries time means or
# instantaneous snapshots -- the companions are emitted unconditionally.

# CALIPSO layer cover -> its validity-count companion ("1 where the lidar
# had a usable signal in that layer, 0 where jcosp's R_UNDEF" -- GOCCP
# excludes the latter from the mean).
_CALIPSO_VALID_COMPANION = {
    "cltcalipso": "cltcalipso_n", "cllcalipso": "cllcalipso_n",
    "clmcalipso": "clmcalipso_n", "clhcalipso": "clhcalipso_n",
}

# MODIS/ISCCP scalar products that are zero at night and need the shared
# ``cosp_sunlit`` daytime-mean companion.
_SUNLIT_SCALARS = ("cltmodis", "clwmodis", "climodis", "cltisccp")

# MODIS/ISCCP joint histograms needing the same ``cosp_sunlit`` correction,
# applied per flattened ``<name>.<i>`` channel before histogram reassembly.
_SUNLIT_HISTOGRAMS = ("clmodis", "jpdftaureliqmodis", "jpdftaureicemodis",
                      "lwpreffmodis", "iwpreffmodis", "clisccp")

# MODIS in-cloud means -> the cloud-fraction companion they were stored
# pre-weighted by (CMIP convention: reffclwmodis is weighted by clwmodis so
# the RATIO is the in-cloud mean; jcosp forms tauwmodis/lwpmodis the same
# way -- same n_wat/n_ice denominator -- so the same treatment applies).
# This ratio needs no further ``cosp_sunlit`` division: clwmodis/climodis
# are themselves already 0 at night, so night steps contribute zero weight
# on both sides of the ratio automatically. ``cosp_sunlit``'s PRESENCE is
# still required before applying this ratio at all (see
# ``_apply_time_mean_safety``): clwmodis/climodis are not new fields --
# they existed, unweighted, before jax-gcm#1079 too -- so their presence
# alone cannot distinguish a pre-fix file (where ``name`` is still a bare
# in-cloud mean) from a post-fix one.
_INCLOUD_WEIGHT = {
    "tauwmodis": "clwmodis", "reffclwmodis": "clwmodis", "lwpmodis": "clwmodis",
    "tauimodis": "climodis", "reffclimodis": "climodis", "iwpmodis": "climodis",
}

# Below this, a companion's time mean is treated as "never valid/sunlit/
# cloudy" rather than divided into (0/~0 would otherwise blow up to noise).
_COMPANION_EPS = 1e-9


def _safe_ratio(num: xr.DataArray, den: xr.DataArray) -> xr.DataArray:
    """``num / den``, NaN (genuinely undefined) wherever ``den`` is ~0."""
    return num / den.where(den > _COMPANION_EPS)


def _warn_missing_companion(name: str, companion: str) -> None:
    print(
        f"WARNING tools/aerocom_cmor.py: {name!r} has no {companion!r} "
        f"time-mean-safety companion (jax-gcm#1079) -- this looks like "
        f"output from before that fix. Writing the UNCORRECTED time mean, "
        f"which may be biased (CALIPSO layer covers: too low when "
        f"sometimes fully attenuated; MODIS/ISCCP: too low by the sunlit "
        f"fraction; MODIS in-cloud means: biased by cloud-pixel "
        f"occurrence). Regenerate from a model built after jax-gcm#1079 "
        f"for a correct submission.",
        file=sys.stderr)


def _apply_time_mean_safety(ds: xr.Dataset) -> xr.Dataset:
    """Recover the CFMIP/CMIP-defined COSP means using jcm's #1079 companions.

    Returns a shallow copy of ``ds`` with the affected source variables
    REPLACED by their corrected values, so the rest of ``convert`` (the
    plain ``NAME_MAP`` scale/offset loop, histogram reassembly) needs no
    further change -- it only ever sees already-correct fields. A source
    variable missing its companion (pre-#1079 output) is passed through
    unmodified with a loud warning rather than refused outright, so an old
    file remains usable with its known, documented bias.
    """
    out = ds.copy()

    for name, companion in _CALIPSO_VALID_COMPANION.items():
        if name not in ds.data_vars:
            continue
        if companion not in ds.data_vars:
            _warn_missing_companion(name, companion)
            continue
        out[name] = _safe_ratio(ds[name], ds[companion])

    sunlit = ds.get("cosp_sunlit")
    sunlit_needed = [n for n in _SUNLIT_SCALARS if n in ds.data_vars]
    sunlit_needed += [n for n in _SUNLIT_HISTOGRAMS
                      if f"{n}.0" in ds.data_vars]
    if sunlit is None:
        for name in sunlit_needed:
            _warn_missing_companion(name, "cosp_sunlit")
    else:
        for name in _SUNLIT_SCALARS:
            if name in ds.data_vars:
                out[name] = _safe_ratio(ds[name], sunlit)
        for hist_name in _SUNLIT_HISTOGRAMS:
            i = 0
            while f"{hist_name}.{i}" in ds.data_vars:
                ch = f"{hist_name}.{i}"
                out[ch] = _safe_ratio(ds[ch], sunlit)
                i += 1

    for name, weight in _INCLOUD_WEIGHT.items():
        if name not in ds.data_vars:
            continue
        # ``clwmodis``/``climodis`` are NOT a valid "new format" marker on
        # their own: they existed, unchanged, before jax-gcm#1079 too, so a
        # pre-#1079 file where ``name`` is still a bare in-cloud mean also
        # has ``weight`` present -- dividing it would silently inflate a
        # historical mean instead of falling back (Codex review on this
        # PR). ``cosp_sunlit`` IS a genuinely new field: the term only ever
        # emits it (and only ever emits the pre-weighted form of ``name``)
        # together, both gated on ``enable_modis or enable_isccp``, so its
        # presence reliably distinguishes the two formats.
        if sunlit is None:
            _warn_missing_companion(name, "cosp_sunlit (new-format marker)")
            continue
        if weight not in ds.data_vars:
            _warn_missing_companion(name, weight)
            continue
        # Deliberately divides by the UNCORRECTED ``clwmodis``/``climodis``
        # (``ds[weight]``, not the sunlit-corrected ``out[weight]``) -- see
        # the module docstring note above.
        out[name] = _safe_ratio(ds[name], ds[weight])

    return out


def convert(
    ds: xr.Dataset,
    model: str,
    experiment: str,
    period: str,
    freq: str,
    outdir: pathlib.Path,
    convention: str = "aerocom",
    flip_levels: bool = False,
    dry_run: bool = False,
    na_aliases: bool = False,
) -> tuple[list[str], list[str]]:
    """Write one file per mapped variable; return (written, skipped)."""
    outdir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # Recover the CFMIP/CMIP-defined COSP means from jcm's #1079 companions
    # BEFORE anything below looks at the affected source variables, so the
    # rest of this function (the NAME_MAP loop, histogram reassembly) only
    # ever sees already-correct fields.
    ds = _apply_time_mean_safety(ds)

    candidates: dict[str, tuple[xr.DataArray, str, str]] = {}
    for src, (cmor, units, vert, scale, offset) in NAME_MAP.items():
        if src not in ds.data_vars:
            continue
        # Later entries win, so a directly-available field (e.g.
        # height_full for zg) overrides a converted one (geopotential/g).
        da = ds[src] * scale + offset
        candidates[cmor] = (da, units, vert)
    for name, da in _collect_burdens(ds).items():
        candidates[name] = (da, "kg m-2", "Column")
    optics_vars, optics_srcs = _collect_optics(ds)
    for name, da in optics_vars.items():
        candidates[name] = (da, "1", "Column")
    hist_dsets, hist_srcs = _collect_histograms(ds)
    for name, da in _collect_deposition(ds).items():
        candidates[name] = (da, "kg m-2 s-1", "Surface")
    if na_aliases:
        # MMPPE names the aerosol-free fluxes *_na where aci/imo2020 use
        # *noa; same fields, second set of files.
        for noa, na in (("rsutnoa", "rsut_na"), ("rlutnoa", "rlut_na"),
                        ("rsutcsnoa", "rsutcs_na"), ("rlutcsnoa", "rlutcs_na")):
            if noa in candidates:
                candidates[na] = candidates[noa]

    for cmor, (da, units, vert) in sorted(candidates.items()):
        assert vert in VALID_VERT, vert
        if flip_levels and "level" in da.dims:
            da = da.isel(level=slice(None, None, -1))
        da = da.rename(cmor)
        # ``standard_name`` must be a real CF standard name, not the short
        # CMOR id (``ta`` is not a standard name; ``air_temperature`` is), or
        # a CF checker rejects the file. Omitted where we do not have a
        # verified mapping rather than guessed.
        attrs = {"units": units, "long_name": cmor,
                 "comment": ("Produced by tools/aerocom_cmor.py from JCM "
                             "output; see jax-gcm#581 for coverage.")}
        if cmor in CF_STANDARD_NAMES:
            attrs["standard_name"] = CF_STANDARD_NAMES[cmor]
        da.attrs.update(attrs)
        fname = _filename(convention, model, experiment, cmor, vert, period, freq)
        if not dry_run:
            out = xr.Dataset({cmor: da})
            out.attrs.update(
                model_id=model, experiment_id=experiment, frequency=freq,
                vertical_coordinate_type=vert,
                level_order=("TOA-first" if flip_levels else "surface-first"),
            )
            out.to_netcdf(outdir / fname)
        written.append(fname)

    # Joint histograms are whole Datasets (variable + bin bounds), written
    # outside the DataArray loop above.
    for name, hds in sorted(hist_dsets.items()):
        fname = _filename(convention, model, experiment, name, "Column",
                          period, freq)
        if not dry_run:
            hds.attrs.update(
                model_id=model, experiment_id=experiment, frequency=freq,
                vertical_coordinate_type="Column",
            )
            hds.to_netcdf(outdir / fname)
        written.append(fname)

    mapped_srcs = {s for s in NAME_MAP if s in ds.data_vars}
    dep_srcs = {f"{k}_{sp}" for sp in DEPOSITION_SPECIES
                for k in ("dry", "wet")}
    # The #1079 companions are consumed above (as divisors), not written
    # under their own name, but they are NOT a coverage gap -- excluded so
    # the skipped-report stays a genuine "no AeroCom mapping" list.
    companion_srcs = (set(_CALIPSO_VALID_COMPANION.values())
                     | {"cosp_sunlit"}) & set(ds.data_vars)
    skipped = sorted(set(ds.data_vars) - mapped_srcs - optics_srcs - hist_srcs
                     - dep_srcs - companion_srcs
                     - {f"aerocom_burden_{sp}" for sp in BURDEN_SPECIES})
    return written, skipped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=pathlib.Path, help="JCM output netCDF")
    ap.add_argument("--model", required=True,
                    help="<ModelName>: no underscores, <=20 chars")
    ap.add_argument("--experiment", required=True,
                    help="e.g. all_2000, CTRL, 20shp, AP4-CTRL-PD-NudClim")
    ap.add_argument("--period", required=True, help="e.g. 2010")
    ap.add_argument("--freq", default="monthly",
                    choices=["timeinvariant", "hourly", "3hourly", "daily", "monthly"])
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("aerocom_submit"))
    ap.add_argument("--convention", default="aerocom", choices=["aerocom", "aerocom4"])
    ap.add_argument("--flip-levels", action="store_true",
                    help="write TOA-first instead of JCM's native surface-first")
    ap.add_argument("--na-aliases", action="store_true",
                    help="also write the MMPPE *_na names for the "
                         "aerosol-free fluxes (same data as *noa)")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be written without writing")
    args = ap.parse_args(argv)

    _check_model_name(args.model)
    ds = xr.open_dataset(args.input, decode_times=False)
    written, skipped = convert(
        ds, args.model, args.experiment, args.period, args.freq, args.out,
        convention=args.convention, flip_levels=args.flip_levels,
        dry_run=args.dry_run, na_aliases=args.na_aliases)

    print(f"{'would write' if args.dry_run else 'wrote'} {len(written)} "
          f"variable file(s) to {args.out}")
    for f in written:
        print("  ", f)
    if skipped:
        print(f"\n{len(skipped)} JCM variable(s) had no AeroCom mapping "
              "(expected — most are internal diagnostics):")
        print("   " + ", ".join(skipped[:15])
              + (" ..." if len(skipped) > 15 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
