r"""Post-process JCM output into AeroCom-style submission files.

Reads the netCDF a JCM run writes and emits **one variable per file** under
the AeroCom naming convention, with CMOR variable names and units.

    python tools/aerocom_cmor.py run_day30.nc --model JCM-v2 \
        --experiment AP4-CTRL-PD-NudClim --period 2010 --out submission/

Filename convention (aci-baseline / imo2020 form)::

    aerocom_<ModelName>_<ExperimentName>_<VariableName>_<VertCoord>_<Period>_<Freq>.nc

AP4-CTRL uses a phase-4 variant with ``aerocom4_`` and the simulation name
folded into the experiment field; pass ``--convention aerocom4`` for that.

Whole runs
----------
A submission wants one variable per file per YEAR, not one file per input.
Give the run's output prefix (or its directory) and the stream::

    python tools/aerocom_cmor.py --run-prefix $RUN/name --stream monthly \
        --year 2010 --model JCM-v3 --experiment AP4-CTRL \
        --simulation PD-NudClim --convention aerocom4 --out submission/

``monthly`` reads the ``*_monthly_YYYY-MM.nc`` means (``time_bounds`` kept);
``snapshots`` reads the ``*_dayN_snapshots.nc`` instantaneous samples, in
passes of ``--batch-gb`` so a year of them is never in memory at once.
``--every-hours N`` keeps the samples taken at hours divisible by N (the
frequency word of the file name follows).  Samples are assigned to years by
their time stamp (post-step stamps: the last sample of 31 December is 00:00 of
1 January and belongs to the next year).  Output is float32, zlib-compressed.
The run's report lists every field that was not written as such, with the
reason, and the variables a convention file lists that the stream does not
provide.

Convention files
----------------
The default names above are one table (``NAME_MAP``).  A protocol that names
or combines fields differently is described by a YAML *convention file* given
with ``--convention-file`` (see ``load_convention``), which can carry:

* ``filename``: the file-name template over ``{model}``, ``{experiment}``,
  ``{simulation}``, ``{member}``, ``{var}``, ``{vert}``, ``{period}`` and
  ``{freq}``; a ``[...]`` group is dropped when a field inside it is empty;
* recipe tables keyed by the default name of a quantity: ``renames`` (one name
  or several), ``sums``, ``ratios``, ``diffs``, ``iface0``, ``lowest``,
  ``hist_aliases``, ``units`` and ``dry_split``;
* ``variables``: the names the protocol lists, each with optional ``freqs`` and
  ``units``; with ``only_listed: true`` only those are written (``--all-mapped``
  overrides) and the report names the listed ones the stream did not produce;
* ``notes`` (why a listed name is not produced) and ``caveats`` (text for the
  ``comment`` attribute of a file).

A model variable that the default table already maps needs at most one line
in a convention file to be named for a protocol; a new model variable is one
row in ``NAME_MAP``.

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
import dataclasses
import functools
import operator
import pathlib
import re
import string
import sys
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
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
    # Interface (half-level) height and pressure; the vertical dimension is
    # ``level_i`` (one longer than ``level``).
    "height_half": ("zhalf", "m", "ModelLevel", 1.0, 0.0),
    "pressure_half": ("phalf", "Pa", "ModelLevel", 1.0, 0.0),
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
    "ang550865aer": ("angstrm", "1", "Column", 1.0, 0.0),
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
    # sedimentation alone (dust is the only species jcm splits out)
    "sed_du": ("seddust", "kg m-2 s-1", "Surface", 1.0, 0.0),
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
    # --- biomass-burning emission splits ---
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
    # ``aerocom_albedo`` is deliberately NOT mapped: the model's field is 0 at
    # night, so its time mean is not an albedo.  A convention that wants an
    # albedo derives it from the mean fluxes (a ``ratios`` recipe).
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
    # --- fields added by the CCN, aerosol and cloud branches -------------
    # Later rows win, so a model-provided field supersedes the earlier,
    # cruder one for the same name.  Absent fields cost nothing.
    # CCN (groups ccn, ccn3d).  The default spellings are ccn0.1bl and
    # colccn.1; a convention that spells them otherwise renames them.
    "aerocom_ccn01": ("ccn01", "m-3", "ModelLevel", 1.0, 0.0),
    "aerocom_ccn03": ("ccn03", "m-3", "ModelLevel", 1.0, 0.0),
    "aerocom_ccn05": ("ccn05", "m-3", "ModelLevel", 1.0, 0.0),
    "aerocom_ccn01sf": ("ccn01sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_ccn03sf": ("ccn03sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_ccn05sf": ("ccn05sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_ccn01bl": ("ccn0.1bl", "m-3", "CustomLevel", 1.0, 0.0),
    "aerocom_ccn03bl": ("ccn0.3bl", "m-3", "CustomLevel", 1.0, 0.0),
    "aerocom_ccn01vi": ("colccn.1", "m-2", "Column", 1.0, 0.0),
    "aerocom_ccn03vi": ("colccn.3", "m-2", "Column", 1.0, 0.0),
    "aerocom_conccn30_50sf": ("conccn30_50sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_conccn50_100sf": ("conccn50_100sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_conccn100_500sf": ("conccn100_500sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_conccn250_500sf": ("conccn250_500sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_conccn500_800sf": ("conccn500_800sf", "m-3", "Surface", 1.0, 0.0),
    "aerocom_conccn150vi": ("conccn150vi", "m-2", "Column", 1.0, 0.0),
    # aerosol (diagnostic groups mmppe, mmppe3d)
    "aerocom_od550aer_fine": ("od550aer_fine", "1", "Column", 1.0, 0.0),
    "aerocom_ang440670aer": ("angstrm440_670", "1", "Column", 1.0, 0.0),
    "aerocom_so4sf": ("so4sf", "kg m-3", "Surface", 1.0, 0.0),
    "aerocom_so4bl": ("so4bl", "kg m-3", "CustomLevel", 1.0, 0.0),
    "aerocom_bcsf": ("bcsf", "kg m-3", "Surface", 1.0, 0.0),
    "aerocom_pm1sf": ("pm1sf", "kg m-3", "Surface", 1.0, 0.0),
    "aerocom_pm2p5sf": ("pm2p5sf", "kg m-3", "Surface", 1.0, 0.0),
    "aerocom_pm10sf": ("pm10sf", "kg m-3", "Surface", 1.0, 0.0),
    "aerocom_loadoa": ("loadoa", "kg m-2", "Column", 1.0, 0.0),
    "aerocom_loadaerh2o": ("loadaerh2o", "kg m-2", "Column", 1.0, 0.0),
    "aerocom_mmrso4": ("mmrso4", "kg kg-1", "ModelLevel", 1.0, 0.0),
    "aerocom_mmrbc": ("mmrbc", "kg kg-1", "ModelLevel", 1.0, 0.0),
    "aerocom_mmroa": ("mmroa", "kg kg-1", "ModelLevel", 1.0, 0.0),
    "aerocom_mmrdust": ("mmrdust", "kg kg-1", "ModelLevel", 1.0, 0.0),
    "aerocom_mmrss": ("mmrss", "kg kg-1", "ModelLevel", 1.0, 0.0),
    "aerocom_mmraerh2o": ("mmraerh2o", "kg kg-1", "ModelLevel", 1.0, 0.0),
    # the gas tracers are mass mixing ratios (their column integral matches
    # aerocom_burden_dms / _so2)
    "g_dms": ("mmrdms", "kg kg-1", "ModelLevel", 1.0, 0.0),
    "g_so2": ("mmrso2", "kg kg-1", "ModelLevel", 1.0, 0.0),
    "sed_so4": ("sedso4", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "sed_bc": ("sedbc", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "sed_ss": ("sedss", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "sed_oc": ("sedoc", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "sed_poa": ("sedpoa", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "sed_soa": ("sedsoa", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "sed_moa": ("sedmoa", "kg m-2 s-1", "Surface", 1.0, 0.0),
    # cloud (diagnostic groups mmppe, mmppe3d; COSP extras behind cosp_modis_extra)
    "aerocom_lts1000": ("lts", "K", "Surface", 1.0, 0.0),
    "aerocom_n_liq_layer": ("n_liq_layer", "1", "Column", 1.0, 0.0),
    "aerocom_cbh": ("cbh", "m", "Surface", 1.0, 0.0),
    "aerocom_prc_rain": ("prcr", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "aerocom_prc_snow": ("prcs", "kg m-2 s-1", "Surface", 1.0, 0.0),
    "aerocom_wa": ("wa", "m s-1", "ModelLevel", 1.0, 0.0),
    "tautmodis": ("tautmodis", "1", "Column", 1.0, 0.0),
    # grid-mean droplet / ice number mixing ratio
    "qnc": ("nmrcdnc", "kg-1", "ModelLevel", 1.0, 0.0),
    "qni": ("nmricnc", "kg-1", "ModelLevel", 1.0, 0.0),
    # land tile fraction (tile 2: surface_type "land" in the output attributes)
    "surface_exchange.tile_fraction.2": ("sftlf", "%", "Surface", 100.0, 0.0),
}

# 2-D fields at fixed heights above ground, written as ONE file with a
# ``height`` dimension (a reduced-level 3-D field, vertical word CustomLevel).
HEIGHT_STACKS: dict[str, tuple[str, tuple[int, ...], str]] = {
    "ec355aer": ("aerocom_ec355aer_{h}m",
                 (20, 200, 500, 1000, 2000, 3500, 6000, 10000), "m-1"),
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

VALID_VERT = ("Surface", "TOA", "Column", "ModelLevel", "CustomLevel")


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
    "clmodisice": ("tau", _TAU_CENTERS, _TAU_EDGES,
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
                      "lwpreffmodis", "iwpreffmodis", "clisccp", "clmodisice")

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
    # total-cloud MODIS optical thickness is weighted by the total cover
    "tautmodis": "cltmodis",
}

# Below this, a companion's time mean is treated as "never valid/sunlit/
# cloudy" rather than divided into (0/~0 would otherwise blow up to noise).
_COMPANION_EPS = 1e-9


def _safe_ratio(num: xr.DataArray, den: xr.DataArray) -> xr.DataArray:
    """``num / den``, NaN (genuinely undefined) wherever ``den`` is ~0."""
    return num / den.where(den > _COMPANION_EPS)


_QUIET_COMPANION_WARNINGS = False


def _warn_missing_companion(name: str, companion: str) -> None:
    if _QUIET_COMPANION_WARNINGS:
        return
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




# --- naming conventions ----------------------------------------------------
#
# The default table (``NAME_MAP``) gives each model field one CMOR-style name.
# A *convention* describes how a protocol differs: the file-name form, the
# names it gives the same quantities, the quantities it forms from several
# model fields, and the names it lists.  Two conventions are built in (the two
# file-name forms ``aerocom`` and ``aerocom4``, with the default names); any
# other is a YAML file read by ``load_convention``.
#
# The recipe tables are keyed by the name the default table gives a quantity,
# so a new model variable is ONE ROW in ``NAME_MAP`` plus, where a protocol
# names it differently, one line in that protocol's ``renames``.  A value of
# ``renames`` may be several names, in which case the same data is written
# under each of them.

_FILENAME_FIELDS = ("model", "experiment", "simulation", "member", "var", "vert",
                    "period", "freq")
_FORM_AEROCOM = "aerocom_{model}_{experiment}_{var}_{vert}_{period}_{freq}.nc"
# the simulation name is folded into the experiment field when given
_FORM_AEROCOM4 = ("aerocom4_{model}_{experiment}[-{simulation}]_{var}_{vert}_"
                  "{period}_{freq}.nc")

_OPTIONAL_GROUP = re.compile(r"\[([^\[\]]*)\]")


class ConventionError(ValueError):
    """A convention file is malformed; the message names the offending key."""


_CONVENTION_KEYS = (
    "name", "filename", "vert_words", "member_pattern", "member_default",
    "renames", "sums", "ratios", "diffs", "iface0", "lowest", "hist_aliases",
    "units", "dry_split", "only_listed", "variables", "default_freqs",
    "notes", "caveats", "caveats_single_file")


def _is_str(x) -> bool:
    return isinstance(x, str) and x != ""


def _build_convention(raw: dict, source: str) -> dict:
    """Validate a convention mapping and return it in the form ``_plan`` reads.

    Every error names the offending key (``renames.uas``, ``variables[3]``).
    """
    def bad(key, msg):
        raise ConventionError(f"{source}: {key}: {msg}")

    def mapping(key, v):
        if not isinstance(v, dict):
            bad(key, f"expected a mapping, got {type(v).__name__}")
        return v

    def record(key, v, required, optional=()):
        v = mapping(key, v)
        for k in v:
            if k not in required and k not in optional:
                bad(f"{key}.{k}", f"unknown key (allowed: "
                    f"{', '.join(sorted((*required, *optional)))})")
        for k in required:
            if k not in v:
                bad(key, f"missing {k!r}")
        return v

    def text(key, v):
        if not _is_str(v):
            bad(key, f"expected a non-empty string, got {v!r}")
        return v

    def vert(key, v):
        if v not in VALID_VERT:
            bad(key, f"{v!r} is not a vertical word (one of {', '.join(VALID_VERT)})")
        return v

    def flag(key, v):
        if not isinstance(v, bool):
            bad(key, f"expected true or false, got {v!r}")
        return v

    def str_list(key, v):
        if not isinstance(v, (list, tuple)) or not v:
            bad(key, "expected a non-empty list of strings")
        return tuple(text(f"{key}[{i}]", x) for i, x in enumerate(v))

    for k in raw:
        if k not in _CONVENTION_KEYS:
            bad(k, f"unknown key (allowed: {', '.join(_CONVENTION_KEYS)})")

    conv: dict = {"name": text("name", raw.get("name", source))}
    # ---- file name ----
    template = text("filename", raw.get("filename", _FORM_AEROCOM))
    bare = _OPTIONAL_GROUP.sub(lambda m: m.group(1), template)
    if "[" in bare or "]" in bare:
        bad("filename", "unbalanced or nested [...] group")
    try:
        parsed = list(string.Formatter().parse(bare))
    except ValueError as e:
        bad("filename", str(e))
    for _lit, field, spec, conversion in parsed:
        if field is None:
            continue
        if field not in _FILENAME_FIELDS:
            bad("filename", f"unknown field {{{field}}} (allowed: "
                f"{', '.join(_FILENAME_FIELDS)})")
        if spec or conversion:
            bad("filename", f"{{{field}}} takes no format specifier")
    if "var" not in [f for _, f, _, _ in parsed]:
        bad("filename", "must contain {var}")
    if not template.endswith(".nc"):
        bad("filename", "must end in .nc")
    conv["filename"] = template
    vw = mapping("vert_words", raw.get("vert_words", {}))
    for k, v in vw.items():
        vert(f"vert_words.{k}", k)
        text(f"vert_words.{k}", v)
    conv["vert_words"] = dict(vw)

    # ---- ensemble member ----
    pattern = raw.get("member_pattern")
    if pattern is not None:
        text("member_pattern", pattern)
        try:
            re.compile(pattern)
        except re.error as e:
            bad("member_pattern", f"not a regular expression: {e}")
    default = raw.get("member_default")
    if default is not None:
        text("member_default", default)
        if pattern is not None and not re.fullmatch(pattern, default):
            bad("member_default", f"{default!r} does not match member_pattern")
    conv["member_pattern"], conv["member_default"] = pattern, default

    # ---- recipes ----
    renames: dict[str, tuple[str, ...]] = {}
    for k, v in mapping("renames", raw.get("renames", {})).items():
        text(f"renames.{k}", k)
        renames[k] = (str_list(f"renames.{k}", v) if isinstance(v, (list, tuple))
                      else (text(f"renames.{k}", v),))
    owner: dict[str, str] = {}
    for k, targets in renames.items():
        if len(set(targets)) != len(targets):
            bad(f"renames.{k}", "lists the same name twice")
        for t in targets:
            if t in owner:
                bad(f"renames.{k}", f"{t!r} is also a target of renames.{owner[t]}")
            owner[t] = k
    conv["renames"] = renames

    created: dict[str, str] = {}

    def create(name, key):
        if name in created:
            bad(key, f"name {name!r} is also created by {created[name]}")
        created[name] = key

    sums = {}
    for k, v in mapping("sums", raw.get("sums", {})).items():
        key = f"sums.{k}"
        v = record(key, v, ("sources", "units", "vert"), ("require_all",))
        create(k, key)
        sums[k] = (str_list(f"{key}.sources", v["sources"]),
                   flag(f"{key}.require_all", v.get("require_all", True)),
                   text(f"{key}.units", v["units"]), vert(f"{key}.vert", v["vert"]))
    conv["sums"] = sums

    ratios = {}
    for k, v in mapping("ratios", raw.get("ratios", {})).items():
        key = f"ratios.{k}"
        v = record(key, v, ("num", "den", "units", "vert"), ("eps",))
        create(k, key)
        eps = v.get("eps")
        if eps is not None and (isinstance(eps, bool) or not isinstance(eps, (int, float))
                                or eps <= 0):
            bad(f"{key}.eps", "expected a positive number")
        ratios[k] = (text(f"{key}.num", v["num"]), text(f"{key}.den", v["den"]),
                     text(f"{key}.units", v["units"]), vert(f"{key}.vert", v["vert"]),
                     None if eps is None else float(eps))
    conv["ratios"] = ratios

    diffs = {}
    for k, v in mapping("diffs", raw.get("diffs", {})).items():
        key = f"diffs.{k}"
        v = record(key, v, ("a", "b", "units", "vert"))
        create(k, key)
        diffs[k] = (text(f"{key}.a", v["a"]), text(f"{key}.b", v["b"]),
                    text(f"{key}.units", v["units"]), vert(f"{key}.vert", v["vert"]))
    conv["diffs"] = diffs

    iface0 = {}
    for k, v in mapping("iface0", raw.get("iface0", {})).items():
        key = f"iface0.{k}"
        v = record(key, v, ("source", "units"))
        create(k, key)
        iface0[k] = (text(f"{key}.source", v["source"]), text(f"{key}.units", v["units"]))
    conv["iface0"] = iface0

    lowest = {}
    for k, v in mapping("lowest", raw.get("lowest", {})).items():
        key = f"lowest.{k}"
        v = record(key, v, ("source", "units", "vert"))
        create(k, key)
        lowest[k] = (text(f"{key}.source", v["source"]), text(f"{key}.units", v["units"]),
                     vert(f"{key}.vert", v["vert"]))
    conv["lowest"] = lowest

    aliases = {}
    for k, v in mapping("hist_aliases", raw.get("hist_aliases", {})).items():
        text(f"hist_aliases.{k}", k)
        create(text(f"hist_aliases.{k}", v), f"hist_aliases.{k}")
        if v == k:
            bad(f"hist_aliases.{k}", "an alias must differ from the histogram's name")
        aliases[k] = v
    conv["hist_aliases"] = aliases

    unit_rows = {}
    for k, v in mapping("units", raw.get("units", {})).items():
        key = f"units.{k}"
        v = record(key, v, ("units", "factor"))
        f = v["factor"]
        if isinstance(f, bool) or not isinstance(f, (int, float)):
            bad(f"{key}.factor", "expected a number")
        unit_rows[k] = (text(f"{key}.units", v["units"]), float(f))
    conv["units"] = unit_rows

    split = raw.get("dry_split")
    conv["dry_split"] = None if split is None else text("dry_split", split)

    # ---- the protocol's list ----
    variables: dict[str, tuple[tuple[str, ...] | None, str | None]] = {}
    vlist = raw.get("variables", [])
    if not isinstance(vlist, list):
        bad("variables", "expected a list")
    for i, v in enumerate(vlist):
        key = f"variables[{i}]"
        v = record(key, v, ("name",), ("freqs", "units"))
        name = text(f"{key}.name", v["name"])
        if name in variables:
            bad(key, f"duplicate name {name!r}")
        units = v.get("units")
        if units is not None and not isinstance(units, str):
            bad(f"{key}.units", f"expected a string, got {units!r}")
        variables[name] = (str_list(f"{key}.freqs", v["freqs"]) if "freqs" in v else None,
                           units)
    conv["variables"] = variables
    default_freqs = raw.get("default_freqs")
    conv["default_freqs"] = (None if default_freqs is None
                             else str_list("default_freqs", default_freqs))
    only = flag("only_listed", raw.get("only_listed", False))
    if only and not variables:
        bad("only_listed", "needs a non-empty 'variables' list")
    conv["only_listed"] = only
    for table in ("notes", "caveats"):
        t = mapping(table, raw.get(table, {}))
        for k, v in t.items():
            text(f"{table}.{k}", k)
            text(f"{table}.{k}", v)
        conv[table] = dict(t)
    conv["caveats_single_file"] = flag("caveats_single_file",
                                       raw.get("caveats_single_file", True))
    return conv


def load_convention(path) -> dict:
    """Read and validate a YAML convention file.

    Returns the dict ``CONVENTIONS`` entries have, which every function that
    takes a ``convention`` accepts in place of a built-in name.  Raises
    ``ConventionError`` naming the offending key for an unknown key, a
    malformed recipe, or two recipes that create the same name.

    Keys (all optional; a file with none is the ``aerocom`` form with the
    default names):

    ``name``
        label used in messages (default: the file's name).
    ``filename``
        template over ``{model} {experiment} {simulation} {member} {var}
        {vert} {period} {freq}``; ``[...]`` is dropped when a field inside it
        is empty; ``{simulation}`` and ``{member}`` outside one are required.
    ``vert_words``
        ``{TOA: Column}``: the word the file name carries for a vertical
        coordinate type.
    ``member_pattern`` / ``member_default``
        regular expression ``--member`` must fully match, and its default.
    ``renames``
        default name -> name or list of names.
    ``sums``
        name -> ``{sources: [default names], require_all: bool, units, vert}``;
        formed when the run has no field of that name.
    ``ratios``
        name -> ``{num, den, units, vert, eps}`` (``eps``: the result is
        missing where ``|den| <= eps``); same precedence as ``sums``.
    ``diffs``
        name -> ``{a, b, units, vert}``: ``a - b``.
    ``iface0``
        name -> ``{source, units}``: the surface interface of a 3-D interface
        field.
    ``lowest``
        name -> ``{source, units, vert}``: the lowest model level of a 3-D
        field.
    ``hist_aliases``
        COSP histogram name -> second name it is also written under.
    ``units``
        final name -> ``{units, factor}`` applied after renaming.
    ``dry_split``
        prefix of the model's separately saved dry deposition (preferred over
        the combined ``dry_<species>`` where present).
    ``variables``
        list of ``{name, freqs, units}``: the protocol's names.  ``freqs`` are
        file-name frequency words (``monthly``, ``6hourly``); ``units`` is the
        protocol's unit string, kept for reference.
    ``default_freqs``
        ``freqs`` of a listed name that has none.
    ``only_listed``
        write only the listed names (``--all-mapped`` overrides).
    ``notes`` / ``caveats``
        name -> why a listed name is not produced (shown in the report); name
        -> text appended to the ``comment`` attribute of its file.
    ``caveats_single_file``
        attach the caveats in single-file mode too (default true).
    """
    try:
        import yaml
    except ImportError as e:
        raise ConventionError("reading a convention file needs PyYAML") from e
    p = pathlib.Path(path)
    try:
        raw = yaml.safe_load(p.read_text())
    except (OSError, yaml.YAMLError) as e:
        raise ConventionError(f"{p}: cannot read: {e}") from e
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConventionError(f"{p}: expected a mapping at the top level")
    raw.setdefault("name", p.stem)
    return _build_convention(raw, str(p))


CONVENTIONS: dict[str, dict] = {
    # the aci-baseline / imo2020 file-name form, default names
    "aerocom": _build_convention(
        {"name": "aerocom", "filename": _FORM_AEROCOM,
         "caveats_single_file": False}, "aerocom"),
    # the phase-4 file-name form, default names
    "aerocom4": _build_convention(
        {"name": "aerocom4", "filename": _FORM_AEROCOM4}, "aerocom4"),
}


def _resolve_convention(convention) -> dict:
    """Return a built-in convention by name, or pass a loaded one through."""
    if isinstance(convention, dict):
        return convention
    try:
        return CONVENTIONS[convention]
    except KeyError:
        raise SystemExit(f"unknown convention {convention!r}; built in: "
                         f"{', '.join(sorted(CONVENTIONS))} (or --convention-file)")


def listed_names(convention, freq: str | None = None) -> set[str]:
    """Names the convention's ``variables`` list asks for.

    With ``freq`` (a file-name frequency word) only the names listed at that
    frequency; a name with no ``freqs`` of its own takes ``default_freqs``, and
    with neither it is listed at every frequency.
    """
    conv = _resolve_convention(convention)
    out = set()
    for name, (freqs, _units) in conv["variables"].items():
        eff = freqs if freqs is not None else conv["default_freqs"]
        if freq is None or eff is None or freq in eff:
            out.add(name)
    return out


def _listed_freqs(conv: dict) -> set[str] | None:
    """Frequencies at which the list names anything; None if unrestricted."""
    out: set[str] = set()
    for freqs, _u in conv["variables"].values():
        eff = freqs if freqs is not None else conv["default_freqs"]
        if eff is None:
            return None
        out |= set(eff)
    return out


def _required_fields(conv: dict) -> set[str]:
    """Fields of the file name outside any optional ``[...]`` group."""
    outside = _OPTIONAL_GROUP.sub("", conv["filename"])
    return {f for _, f, _, _ in string.Formatter().parse(outside) if f}


def _resolve_member(conv: dict, member: str | None) -> str | None:
    """``member`` or the convention's default, checked against its pattern."""
    member = member or conv["member_default"]
    if member is not None and conv["member_pattern"] and not re.fullmatch(
            conv["member_pattern"], member):
        raise SystemExit(f"--member {member!r}: convention {conv['name']!r} "
                         f"expects {conv['member_pattern']!r}")
    return member


def _require_fields(conv: dict, simulation, member) -> None:
    """Refuse early when the file name needs a field the caller did not give."""
    need = _required_fields(conv)
    for field, value, flag in (("simulation", simulation, "--simulation"),
                               ("member", member, "--member")):
        if field in need and not value:
            raise SystemExit(f"convention {conv['name']!r}: the file name needs "
                             f"{{{field}}}; give {flag}")


def _filename(convention, model, experiment, var, vert, period, freq,
              simulation=None, member=None):
    conv = _resolve_convention(convention)
    vals = {"model": model, "experiment": experiment,
            "simulation": simulation or "",
            "member": member or conv["member_default"] or "", "var": var,
            "vert": conv["vert_words"].get(vert, vert), "period": period,
            "freq": freq}

    def group(m):
        inner = m.group(1)
        fields = [f for _, f, _, _ in string.Formatter().parse(inner) if f]
        return inner.format(**vals) if all(vals[f] for f in fields) else ""

    return _OPTIONAL_GROUP.sub(group, conv["filename"]).format(**vals)


# What a default name means where the protocol's definition and jcm's differ
# or were assumed.  Appended to the ``comment`` attribute of the file; a
# convention's own ``caveats`` take precedence for the names it gives.
CAVEATS: dict[str, str] = {
    "dryso4": "jcm dry deposition = sedimentation + turbulent dry deposition "
              "(the protocol separates sed*)",
    "drybc": "jcm dry deposition = sedimentation + turbulent dry deposition",
    "dryss": "jcm dry deposition = sedimentation + turbulent dry deposition",
    "lts": "theta(700 hPa) - theta(lowest model level), not theta(1000 hPa)",
    "od550aer_fine": "sum of the ns+ks+as+ki+ai mode optical depths",
    "nmrcdnc": "grid-mean droplet number concentration / air density",
    "wbase": "NOT the activation updraft: 0.7*sqrt(2*TKE) at the lowest "
             "cloudy level",
    "w500": "Pa s-1 (the AeroCom aci text says hPa s-1)",
    "w700": "Pa s-1 (the AeroCom aci text says hPa s-1)",
}

# Fields that are in the model output on purpose and have no AeroCom name.
# The first block is consumed (as a divisor) rather than written.
NO_AEROCOM_NAME: dict[str, str] = {
    **{f"{n}_n": "valid-subcolumn companion, consumed by the COSP time-mean "
                 "correction (jax-gcm#1079)"
       for n in ("cltcalipso", "cllcalipso", "clmcalipso", "clhcalipso")},
    "cosp_sunlit": "daytime companion, consumed by the COSP time-mean "
                   "correction (jax-gcm#1079)",
}


# --- the plan: which files a dataset yields, as functions of the dataset ---

_RESTORE_HISTS = re.compile(r"(.+)_(\d+)$")


def _dotted_names() -> dict[str, str]:
    return {k.replace(".", "_"): k for k in NAME_MAP if "." in k}


def _restore_dotted(ds: xr.Dataset) -> xr.Dataset:
    """Undo netCDF-name sanitising in the snapshot files.

    The snapshot writer names fields with underscores where the monthly files
    (and ``NAME_MAP``) carry dots, e.g. ``radiation_toa_sw_up``.  Rename those
    back to the dotted key so one table serves both streams.
    """
    table = _dotted_names()
    rename: dict[str, str] = {}
    for v in ds.data_vars:
        v = str(v)
        if v in table and table[v] not in ds.data_vars:
            rename[v] = table[v]
            continue
        m = _RESTORE_HISTS.fullmatch(v)
        if m and m.group(1) in _HISTOGRAMS and f"{m.group(1)}.{m.group(2)}" not in ds.data_vars:
            rename[v] = f"{m.group(1)}.{m.group(2)}"
    return ds.rename(rename) if rename else ds


@dataclasses.dataclass
class Output:
    name: str
    fn: Callable[[xr.Dataset], xr.DataArray | xr.Dataset]
    units: str
    vert: str
    srcs: tuple[str, ...] = ()
    is_hist: bool = False
    # sources of the same quantity that this one replaced (later rows win)
    superseded: tuple[str, ...] = ()
    # what the report line and the file's comment say about where the data
    # came from (model field used, or tool-side fallback derivation)
    note: str = ""
    # None: use CAVEATS[name]; "": no caveat (the note says it all)
    caveat: str | None = None


def _memo(fn):
    """One-entry cache keyed on the dataset object (group collectors)."""
    cache: dict = {}

    def inner(ds):
        if cache.get("id") is not ds:
            cache["id"], cache["val"] = ds, fn(ds)
        return cache["val"]
    return inner


def _optics_sources(consumed: set[str]) -> dict[str, tuple[str, ...]]:
    out: dict[str, list[str]] = {}
    for v in sorted(consumed):
        for prefix in ("od550_", "abs550_"):
            if v.startswith(prefix):
                rest = v[len(prefix):]
                name = v if rest.startswith("mode_") else \
                    f"{prefix[:-1]}{_OPTICS_COMPONENT[rest]}"
                out.setdefault(name, []).append(v)
    return {k: tuple(v) for k, v in out.items()}


def _plan(ds: xr.Dataset, convention="aerocom", na_aliases: bool = False,
          only_listed: bool | None = None) -> tuple[dict[str, Output], set[str]]:
    """Decide which output files ``ds`` yields, without writing any.

    Only the *presence* of variables in ``ds`` matters; each ``Output.fn`` is
    evaluated later against a dataset with the same variables (the next month
    or day).  ``only_listed`` None takes the convention's own setting.
    Returns the outputs by final name and the set of source variables
    consumed.
    """
    conv = _resolve_convention(convention)
    cands: dict[str, Output] = {}
    for src, (cmor, units, vert, scale, offset) in NAME_MAP.items():
        if src not in ds.data_vars:
            continue
        # Later entries win (see the NAME_MAP note on height_full / zg).
        prev = cands.get(cmor)
        cands[cmor] = Output(
            cmor, lambda d, s=src, sc=scale, o=offset: d[s] * sc + o,
            units, vert, (src,),
            superseded=prev.srcs + prev.superseded if prev else ())
    burden = _memo(_collect_burdens)
    for name in _collect_burdens(ds):
        cands[name] = Output(name, lambda d, n=name: burden(d)[n], "kg m-2",
                             "Column", (f"aerocom_{name}",))
    optics = _memo(lambda d: _collect_optics(d)[0])
    optics_vars, optics_srcs = _collect_optics(ds)
    osrc = _optics_sources(optics_srcs)
    for name in optics_vars:
        cands[name] = Output(name, lambda d, n=name: optics(d)[n], "1",
                             "Column", osrc.get(name, ()))
    dep = _memo(_collect_deposition)
    for name in _collect_deposition(ds):
        kind, spec = name[:3], name[3:]
        cands[name] = Output(name, lambda d, n=name: dep(d)[n],
                             "kg m-2 s-1", "Surface",
                             (f"{'dry' if kind == 'dry' else 'wet'}_{spec}",))
    if na_aliases:
        for noa, na in (("rsutnoa", "rsut_na"), ("rlutnoa", "rlut_na"),
                        ("rsutcsnoa", "rsutcs_na"), ("rlutcsnoa", "rlutcs_na")):
            if noa in cands:
                cands[na] = cands[noa]

    # cloud-base height is 0 where there is no liquid cloud layer: missing
    if "cbh" in cands and "n_liq_layer" in cands:
        base, nl = cands["cbh"], cands["n_liq_layer"]
        cands["cbh"] = dataclasses.replace(
            base, fn=lambda d, b=base.fn, n=nl.fn: b(d).where(n(d) > 0),
            note="missing where n_liq_layer is 0 (in a time mean, where the "
                 "mean n_liq_layer is 0)")

    # the model's turbulent dry deposition proper, where it is split out
    if conv["dry_split"]:
        for sp in DEPOSITION_SPECIES:
            src = f"{conv['dry_split']}{sp}"
            if src in ds.data_vars:
                prev = cands.get(f"dry{sp}")
                cands[f"dry{sp}"] = Output(
                    f"dry{sp}", lambda d, s_=src: d[s_], "kg m-2 s-1",
                    "Surface", (src,),
                    superseded=prev.srcs + prev.superseded if prev else (),
                    note=f"{src} used (dry deposition proper); the combined "
                         f"dry_{sp} (sedimentation + turbulent) was not",
                    caveat="")

    # derived: sums of species and ratios, from the default-named
    # candidates.  A field the model provides under the final name is
    # preferred and the derivation is not applied.
    def _provided(final: str) -> bool:
        if final not in cands:
            return False
        cands[final] = dataclasses.replace(
            cands[final],
            note=f"model field {cands[final].srcs[0]} used; the tool's "
                 "derivation was not applied")
        return True

    for final, (sources, require_all, units, vert) in conv["sums"].items():
        if _provided(final):
            continue
        have = [s for s in sources if s in cands]
        if not have or (require_all and len(have) < len(sources)):
            continue
        cands[final] = Output(
            final,
            lambda d, h=tuple(have): functools.reduce(
                operator.add, [cands[s].fn(d) for s in h]),
            units, vert, tuple(x for s in have for x in cands[s].srcs),
            note="derived by the tool as the sum of " + ", ".join(have)
                 + " (model field absent)")
    for final, (num, den, units, vert, eps) in conv["ratios"].items():
        if _provided(final):
            continue
        if num in cands and den in cands:
            def _ratio(d, n=num, m=den, e=eps):
                top, bot = cands[n].fn(d), cands[m].fn(d)
                return top / (bot if e is None else bot.where(abs(bot) > e))
            cands[final] = Output(
                final, _ratio, units, vert, cands[num].srcs + cands[den].srcs,
                note=f"derived by the tool as {num} / {den} (model field "
                     "absent)" + ("" if eps is None else
                                  f"; missing where |{den}| <= {eps:g}"))
    for final, (a, b, units, vert) in conv.get("diffs", {}).items():
        if final not in cands and a in cands and b in cands:
            cands[final] = Output(
                final, lambda d, x=a, y=b: cands[x].fn(d) - cands[y].fn(d),
                units, vert, cands[a].srcs + cands[b].srcs,
                note=f"derived by the tool as {a} - {b} (positive downward)")
    for final, (src, units) in conv.get("iface0", {}).items():
        if final not in cands and src in ds.data_vars:
            cands[final] = Output(
                final, lambda d, s_=src: d[s_].isel(level_i=0, drop=True),
                units, "Surface", (src,),
                note=f"surface interface (level_i 0) of {src}")
    for final, (src, units, vert) in conv["lowest"].items():
        if _provided(final):
            continue
        if src in cands:
            cands[final] = Output(
                final,
                lambda d, n=src: cands[n].fn(d).isel(level=0, drop=True),
                units, vert, cands[src].srcs,
                note=f"derived by the tool as the lowest level of {src} "
                     "(model field absent)")

    # rename (possibly to several names), then units
    outs: dict[str, Output] = {}
    for name, o in cands.items():
        targets = conv["renames"].get(name, name)
        if isinstance(targets, str):
            targets = (targets,)
        for t in targets:
            prev = outs.get(t)
            outs[t] = dataclasses.replace(
                o, name=t,
                superseded=(o.superseded + prev.srcs + prev.superseded
                            if prev else o.superseded))
    for t, (units, factor) in conv["units"].items():
        if t in outs:
            o = outs[t]
            outs[t] = dataclasses.replace(
                o, units=units,
                fn=lambda d, f=o.fn, k=factor: f(d) * k)

    for name, (pattern, heights, units) in HEIGHT_STACKS.items():
        srcs = tuple(pattern.format(h=h) for h in heights)
        if name not in outs and all(x in ds.data_vars for x in srcs):
            outs[name] = Output(
                name,
                lambda d, sr=srcs, hh=heights: xr.concat(
                    [d[x] for x in sr], dim=pd.Index(hh, name="height",
                                                     dtype="float64")),
                units, "CustomLevel", srcs)

    hist, hist_srcs = _collect_histograms(ds)
    histm = _memo(lambda d: _collect_histograms(d)[0])
    for name in hist:
        outs[name] = Output(name, lambda d, n=name: histm(d)[n], "", "Column",
                            (name,), is_hist=True)

    def _alias(d, a_, b_):
        h = histm(d)[a_].rename({a_: b_})
        h[b_] = h[b_].assign_attrs(long_name=b_)
        return h

    for src, alias in conv.get("hist_aliases", {}).items():
        if src in hist:
            outs[alias] = Output(
                alias, lambda d, a_=src, b_=alias: _alias(d, a_, b_),
                "", "Column", (src,), is_hist=True)

    if only_listed is None:
        only_listed = conv["only_listed"]
    if only_listed and conv["variables"]:
        keep = listed_names(conv)
        outs = {k: v for k, v in outs.items() if k in keep}

    consumed = (set(optics_srcs) | hist_srcs
                | {f"{k}_{sp}" for sp in DEPOSITION_SPECIES for k in ("dry", "wet")}
                | {f"aerocom_burden_{sp}" for sp in BURDEN_SPECIES})
    return outs, consumed


def _attrs_for(name: str, units: str, vert: str, stream: str | None,
               caveats: bool = True, note: str = "",
               caveat: str | None = None, conv: dict | None = None) -> dict:
    attrs = {"units": units, "long_name": name,
             "comment": ("Produced by tools/aerocom_cmor.py from JCM "
                         "output; see jax-gcm#581 for coverage.")}
    parts = [note] if note else []
    own = conv["caveats"] if conv else {}
    if caveats and caveat is None and (name in own or name in CAVEATS):
        parts.append(own.get(name, CAVEATS.get(name)))
    elif caveats and caveat:
        parts.append(caveat)
    if parts:
        attrs["comment"] += " Note: " + "; ".join(parts) + "."
    if name in CF_STANDARD_NAMES:
        attrs["standard_name"] = CF_STANDARD_NAMES[name]
    if stream:
        attrs["cell_methods"] = ("time: point" if stream == "snapshots"
                                 else "time: mean")
    return attrs


def field_report(names, convention="aerocom") -> dict[str, str]:
    """Say what happens to every variable name in a stream.

    Values: ``"-> <final names>"`` for converted fields, ``"consumed: ..."`` /
    ``"no AeroCom name: ..."`` with the reason, or ``"UNMAPPED"``.
    """
    names = [str(n) for n in names]
    dummy = _restore_dotted(xr.Dataset({n: ((), 0.0) for n in names}))
    original = dict(zip(map(str, dummy.data_vars), names))
    outs, consumed = _plan(dummy, convention, only_listed=False)
    used: dict[str, list[str]] = {}
    shadowed: dict[str, list[str]] = {}
    for o in outs.values():
        for s in o.srcs:
            used.setdefault(s, []).append(o.name)
        for s in o.superseded:
            shadowed.setdefault(s, []).append(o.name)
    rep: dict[str, str] = {}
    for n in map(str, dummy.data_vars):
        if n in used:
            rep[original[n]] = "-> " + ", ".join(sorted(set(used[n])))
        elif n in shadowed:
            rep[original[n]] = ("superseded: same quantity as "
                                + ", ".join(sorted(set(shadowed[n]))))
        elif n in NO_AEROCOM_NAME:
            rep[original[n]] = (
                "consumed: " if n.endswith("_n") or n == "cosp_sunlit"
                else "no AeroCom name: ") + NO_AEROCOM_NAME[n]
        elif n in consumed:
            rep[original[n]] = "consumed"
        else:
            rep[original[n]] = "UNMAPPED"
    return rep


def convert(
    ds: xr.Dataset,
    model: str,
    experiment: str,
    period: str,
    freq: str,
    outdir: pathlib.Path,
    convention="aerocom",
    flip_levels: bool = False,
    dry_run: bool = False,
    na_aliases: bool = False,
    simulation: str | None = None,
    member: str | None = None,
    only_listed: bool | None = None,
) -> tuple[list[str], list[str]]:
    """Write one file per mapped variable; return (written, skipped).

    ``convention`` is a built-in name or a dict from ``load_convention``.
    """
    conv = _resolve_convention(convention)
    member = _resolve_member(conv, member)
    _require_fields(conv, simulation, member)
    outdir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    ds = _restore_dotted(ds)
    # Recover the CFMIP/CMIP-defined COSP means from jcm's #1079 companions
    # BEFORE anything below looks at the affected source variables, so the
    # rest of this function (the NAME_MAP loop, histogram reassembly) only
    # ever sees already-correct fields.
    ds = _apply_time_mean_safety(ds)

    outs, consumed = _plan(ds, conv, na_aliases, only_listed)
    for cmor, o in sorted((k, v) for k, v in outs.items() if not v.is_hist):
        assert o.vert in VALID_VERT, o.vert
        da = o.fn(ds)
        if flip_levels:
            da = _flip_vertical(da)
        da = da.rename(cmor)
        # ``standard_name`` must be a real CF standard name, not the short
        # CMOR id (``ta`` is not a standard name; ``air_temperature`` is), or
        # a CF checker rejects the file. Omitted where we do not have a
        # verified mapping rather than guessed.
        da.attrs.update(_attrs_for(cmor, o.units, o.vert, None,
                                   caveats=conv["caveats_single_file"],
                                   note=o.note, caveat=o.caveat, conv=conv))
        fname = _filename(conv, model, experiment, cmor, o.vert, period,
                          freq, simulation, member)
        if not dry_run:
            out = xr.Dataset({cmor: da})
            out.attrs.update(
                model_id=model, experiment_id=experiment, frequency=freq,
                vertical_coordinate_type=o.vert,
                level_order=("TOA-first" if flip_levels else "surface-first"),
            )
            out.to_netcdf(outdir / fname)
        written.append(fname)

    # Joint histograms are whole Datasets (variable + bin bounds), written
    # outside the DataArray loop above.
    for name, o in sorted((k, v) for k, v in outs.items() if v.is_hist):
        hds = o.fn(ds)
        fname = _filename(conv, model, experiment, name, "Column",
                          period, freq, simulation, member)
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
    _, optics_srcs = _collect_optics(ds)
    _, hist_srcs = _collect_histograms(ds)
    skipped = sorted(set(map(str, ds.data_vars)) - mapped_srcs - optics_srcs
                     - hist_srcs - dep_srcs - companion_srcs
                     - {x for o in outs.values() for x in o.srcs
                        if o.name == "ec355aer" and o.vert == "CustomLevel"}
                     - {f"aerocom_burden_{sp}" for sp in BURDEN_SPECIES})
    return written, skipped


# --- whole-run mode: one file per variable per year ------------------------

_MONTHLY_RE = re.compile(r"_monthly_(\d{4})-(\d{2})\.nc$")
# jcm.runners writes every chunk-stream file as ``_day{elapsed_days:.12g}``
# (``_day30``, ``_day0.5``, ``_day1.25``; ``g`` switches to ``1e+12`` only
# beyond 12 digits), so the suffix is a general non-negative decimal and is
# ordered by its numeric value, never as an integer or a string.
_DAY_NUM = r"(\d+(?:\.\d+)?(?:e[+-]?\d+)?)"
_SNAP_RE = re.compile(rf"_day{_DAY_NUM}_snapshots\.nc$")


def _freq_word(stream: str, every_hours: int | None) -> str:
    """Return the frequency word of the file name for a stream and subsampling."""
    if stream == "monthly":
        return "monthly"
    if every_hours is None:
        return "3hourly"      # the snapshot stream's own cadence
    return {1: "hourly", 24: "daily"}.get(every_hours, f"{every_hours}hourly")


def list_stream_files(prefix: str | pathlib.Path, stream: str) -> list[pathlib.Path]:
    """Files of one stream for a run given by output prefix (or directory)."""
    p = pathlib.Path(prefix)
    if p.is_dir():
        base, stem = p, ""
    else:
        base, stem = p.parent, p.name
    if stream == "monthly":
        files = [f for f in base.glob(f"{stem}*_monthly_*.nc")
                 if _MONTHLY_RE.search(f.name)]
        return sorted(files, key=lambda f: _MONTHLY_RE.search(f.name).groups())
    files = [f for f in base.glob(f"{stem}*_snapshots.nc")
             if _SNAP_RE.search(f.name)]
    return sorted(files, key=lambda f: float(_SNAP_RE.search(f.name).group(1)))


def _flip_vertical(da):
    """Reverse every vertical axis the array carries, by dimension name.

    Output is surface-first on both ``level`` (mid-levels) and ``level_i``
    (interfaces; ``pressure_half``/``height_half``) (see
    docs/source/design/output_vertical_conventions.md), so a TOA-first file
    must reverse both or interface profiles disagree with the level profiles
    they are paired with.  ``isel`` reverses the coordinate values with the
    data, and ``positive`` (the direction the coordinate *values* increase)
    is unchanged by storage order.
    """
    for dim in ("level", "level_i"):
        if dim in da.dims:
            da = da.isel({dim: slice(None, None, -1)})
    return da


def _stream_gaps(stream: str, per_file: list[pd.DatetimeIndex]) -> list[str]:
    """Describe every break in a stream's time axis (empty when contiguous).

    Files are in model-day order, so a missing, truncated or unreadable file
    shows up as a step bigger than the stream's own cadence (snapshots: the
    smallest step seen; monthly: one calendar month) or as a non-increasing
    step (a duplicated chunk).  Without this a year assembled from an
    incomplete stream would be written without comment.
    """
    t = per_file[0].append(per_file[1:]) if len(per_file) > 1 else per_file[0]
    out = []
    if stream == "monthly":
        m = np.asarray(t.year * 12 + t.month)
        for i in np.flatnonzero(np.diff(m) != 1):
            out.append(f"month {t[i]:%Y-%m} is followed by {t[i + 1]:%Y-%m}")
        return out
    if len(t) < 2:
        return out
    dt = np.diff(t.values)
    step = dt[dt > np.timedelta64(0)].min() if (dt > np.timedelta64(0)).any() else None
    for i in np.flatnonzero((dt <= np.timedelta64(0)) | (dt != step)):
        out.append(f"sample {t[i]} is followed by {t[i + 1]} "
                   f"(cadence {pd.Timedelta(step)})")
    return out


def _time_name(ds: xr.Dataset) -> str:
    return "snap_time" if "snap_time" in ds.dims else "time"


def _open_stream_file(path, tsel=None):
    ds = xr.open_dataset(path)
    ds = ds.rename({_time_name(ds): "time"}) if _time_name(ds) != "time" else ds
    if tsel is not None:
        ds = ds.isel(time=tsel)
    return _restore_dotted(ds)


def _floatify(da):
    return da.astype("float32") if da.dtype.kind == "f" else da


def _standardise(da: xr.DataArray) -> xr.DataArray:
    return _floatify(da).transpose("time", ..., "lat", "lon", missing_dims="ignore")


@dataclasses.dataclass
class RunReport:
    files_in: int
    samples: int
    fields_in: int
    written: list[str]
    skipped: dict[str, str]
    not_produced: list[str]
    dropped_samples: int = 0
    notes: list[str] = dataclasses.field(default_factory=list)
    gaps: list[str] = dataclasses.field(default_factory=list)


def convert_run(
    prefix, stream: str, model: str, experiment: str, year: int,
    outdir: pathlib.Path, convention="aerocom4",
    simulation: str | None = None, member: str | None = None,
    every_hours: int | None = None, flip_levels: bool = False,
    only_listed: bool | None = None, only: set[str] | None = None,
    complevel: int = 4, batch_gb: float = 6.0, dry_run: bool = False,
    na_aliases: bool = False, max_files: int | None = None,
) -> RunReport:
    """One file per variable for ``year`` from a run's whole stream.

    ``stream`` is ``"monthly"`` (12 files of monthly means) or ``"snapshots"``
    (one file per model day of instantaneous samples).  Variables are written
    in batches sized by ``batch_gb`` so a year of 3-hourly snapshots is never
    in memory at once; each batch reads the stream once.  ``every_hours`` (a
    divisor of 24) keeps the snapshots taken at hours divisible by it.
    ``convention`` is a built-in name or a dict from ``load_convention``.
    """
    global _QUIET_COMPANION_WARNINGS
    conv = _resolve_convention(convention)
    member = _resolve_member(conv, member)
    _require_fields(conv, simulation, member)
    if every_hours is not None:
        if stream != "snapshots":
            raise SystemExit("--every-hours subsamples the snapshots stream")
        if every_hours < 1 or 24 % every_hours:
            raise SystemExit(f"--every-hours {every_hours}: must divide 24")
    outdir.mkdir(parents=True, exist_ok=True)
    files = list_stream_files(prefix, stream)
    if max_files:
        files = files[:max_files]
    if not files:
        raise SystemExit(f"no {stream} files found for {prefix}")

    # which samples of which file belong to the year (and the every-N-hours set)
    selected: list[tuple[pathlib.Path, np.ndarray]] = []
    dropped = 0
    all_times: list[pd.DatetimeIndex] = []
    for f in files:
        with xr.open_dataset(f) as d:
            t = d[_time_name(d)].values
        tt = pd.DatetimeIndex(t)
        all_times.append(tt)
        mask = tt.year == year
        dropped += int((~mask).sum())
        if every_hours:
            mask &= (tt.hour % every_hours == 0) & (tt.minute == 0)
        if mask.any():
            selected.append((f, np.flatnonzero(mask)))
    if not selected:
        raise SystemExit(f"no samples dated {year} in {len(files)} {stream} file(s)")
    nsamp = sum(len(ix) for _, ix in selected)
    gaps = _stream_gaps(stream, all_times)
    for g in gaps:
        warnings.warn(f"{stream} stream is not contiguous: {g}; the {year} "
                      "files will be SHORT (missing samples are not filled)",
                      stacklevel=2)
    freq = _freq_word(stream, every_hours)
    # a convention whose list is restricted by frequency has nothing to write
    # at a frequency it never lists, which is a wrong --every-hours, not an
    # empty submission
    listed = _listed_freqs(conv)
    if conv["only_listed"] and listed is not None and freq not in listed:
        raise SystemExit(f"convention {conv['name']!r} lists variables at "
                         f"{', '.join(sorted(listed))} only, not {freq} "
                         "(--every-hours)")

    _QUIET_COMPANION_WARNINGS = False
    try:
        ds0 = _apply_time_mean_safety(_open_stream_file(selected[0][0], selected[0][1][:1]))
        _QUIET_COMPANION_WARNINGS = True
        outs, _consumed = _plan(ds0, conv, na_aliases, only_listed)
        field_names = [str(v) for v in ds0.data_vars]
        # the listed names are per frequency (the monthly files carry some
        # the 6-hourly samples do not).  That is part of restricting to the
        # list, so --all-mapped (only_listed=False) skips it exactly as
        # single-file mode does; ``_plan`` resolves None to the convention's
        # own setting.
        if conv["only_listed"] and only_listed is not False:
            want = listed_names(conv, freq)
            outs = {k: v for k, v in outs.items() if k in want}
        if only:
            outs = {k: v for k, v in outs.items() if k in only}
        # size of one sample of each output, for batching
        per_sample = {}
        for name, o in outs.items():
            res = o.fn(ds0)
            if isinstance(res, xr.Dataset):
                per_sample[name] = sum(v.size for v in res.data_vars.values()) * 4
            else:
                per_sample[name] = res.size * 4
        batches: list[list[str]] = [[]]
        used = 0.0
        for name in sorted(outs):
            need = per_sample[name] * nsamp
            if batches[-1] and used + need > batch_gb * 1e9:
                batches.append([])
                used = 0.0
            batches[-1].append(name)
            used += need

        written: list[str] = []
        if not dry_run:
            for batch in batches:
                chunks: dict[str, list] = {n: [] for n in batch}
                bounds: list = []
                for path, idx in selected:
                    ds = _apply_time_mean_safety(_open_stream_file(path, idx))
                    if stream == "monthly" and "time_bounds" in ds:
                        bounds.append(ds["time_bounds"].load())
                    for n in batch:
                        res = outs[n].fn(ds)
                        res = (res.map(_standardise) if isinstance(res, xr.Dataset)
                               else _standardise(res)).load()
                        chunks[n].append(res)
                    ds.close()
                for n in batch:
                    o = outs[n]
                    pieces = chunks.pop(n)
                    if isinstance(pieces[0], xr.Dataset):
                        data = xr.concat(pieces, "time", data_vars="minimal",
                                         coords="minimal", compat="override")
                    else:
                        data = xr.concat(pieces, "time", coords="minimal",
                                         compat="override").rename(n)
                    if flip_levels:
                        data = _flip_vertical(data)
                    vert = "Column" if (o.is_hist) else o.vert
                    if isinstance(data, xr.DataArray):
                        data.attrs.update(_attrs_for(n, o.units, vert, stream,
                                                      note=o.note, caveat=o.caveat,
                                                      conv=conv))
                        out = data.to_dataset()
                    else:
                        out = data
                    if bounds:
                        out["time_bounds"] = xr.concat(bounds, "time")
                        out["time"].attrs["bounds"] = "time_bounds"
                    _finish_and_write(
                        out, n, vert, stream, freq, model, experiment, year,
                        outdir, conv, simulation, member, complevel,
                        flip_levels, ds0.attrs, len(selected))
                    written.append(_filename(conv, model, experiment, n,
                                             vert, str(year), freq, simulation,
                                             member))
        else:
            written = [_filename(conv, model, experiment, n,
                                 "Column" if outs[n].is_hist else outs[n].vert,
                                 str(year), freq, simulation, member)
                       for n in sorted(outs)]
        report = field_report(field_names, conv)
        produced = set(outs)
        # the names the convention lists at this stream's frequency that the
        # stream did not provide
        missing = sorted(listed_names(conv, freq) - produced)
        skipped = {k: v for k, v in report.items() if not v.startswith("->")}
        ds0.close()
    finally:
        _QUIET_COMPANION_WARNINGS = False
    notes = sorted(f"{n}: {o.note}" for n, o in outs.items() if o.note)
    return RunReport(len(selected), nsamp, len(field_names), sorted(written),
                     skipped, missing, dropped, notes, gaps)


def _finish_and_write(out, name, vert, stream, freq, model, experiment, year,
                      outdir, conv, simulation, member, complevel,
                      flip_levels, src_attrs, nfiles):
    for dim, units, std in (("lat", "degrees_north", "latitude"),
                            ("lon", "degrees_east", "longitude")):
        if dim in out.coords:
            out[dim].attrs.update(units=units, standard_name=std, axis="Y" if dim == "lat" else "X")
    out["time"].attrs.update(standard_name="time", axis="T")
    if "height" in out.coords:
        out["height"].attrs.update(units="m", positive="up", axis="Z",
                                   long_name="height above ground level")
    out.attrs.update(
        Conventions="CF-1.8", model_id=model, experiment_id=experiment,
        simulation_id=simulation or "", frequency=freq,
        vertical_coordinate_type=vert,
        level_order=("TOA-first" if flip_levels else "surface-first"),
        source_stream=stream, source_files=int(nfiles),
        sampling=("instantaneous" if stream == "snapshots" else "monthly mean"),
        **{k: v for k, v in src_attrs.items()
           if k in ("jcm_prov_run_hash", "jcm_prov_config_sha",
                    "jcm_prov_params_sha", "jcm_prov_created")})
    if "member" in _required_fields(conv):
        out.attrs["ensemble_id"] = member
    enc = {}
    for v in out.data_vars:
        e = {"zlib": True, "complevel": complevel, "shuffle": True}
        if out[v].dtype.kind == "f":
            e["dtype"] = "float32"
        if "time" in out[v].dims and v != "time_bounds":
            e["chunksizes"] = tuple(1 if d == "time" else out.sizes[d]
                                    for d in out[v].dims)
        enc[v] = e
    # time and its bounds share one explicit encoding (CF), not xarray's guess
    tenc = ({"units": f"days since {year}-01-01 00:00:00", "dtype": "float64"}
            if stream == "monthly" else
            {"units": f"hours since {year}-01-01 00:00:00", "dtype": "int64"})
    enc["time"] = dict(tenc)
    if "time_bounds" in out:
        enc["time_bounds"] = {**tenc, "zlib": False}
    fname = _filename(conv, model, experiment, name, vert, str(year),
                      freq, simulation, member)
    out.to_netcdf(outdir / fname, encoding=enc, unlimited_dims=["time"])


def _check_name(label: str, value: str) -> str:
    if "_" in value:
        raise SystemExit(f"{label} {value!r}: underscores are not allowed "
                         "(they separate the filename fields); use '-'.")
    return value


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=pathlib.Path, nargs="?",
                    help="JCM output netCDF (single-file mode)")
    ap.add_argument("--run-prefix", type=pathlib.Path,
                    help="whole-run mode: output prefix (or directory) of a "
                         "run; writes one file per variable per --year")
    ap.add_argument("--stream", choices=["monthly", "snapshots"],
                    help="whole-run mode: which files of the run to read")
    ap.add_argument("--year", type=int, help="whole-run mode: calendar year")
    ap.add_argument("--simulation", help="<SimulationName>, e.g. PD-NudClim; "
                    "where it goes in the file name is the convention's "
                    "(aerocom4 joins it to the experiment with '-')")
    ap.add_argument("--member", help="ensemble member id, e.g. ens001, for a "
                    "convention whose file name has a {member} field")
    ap.add_argument("--every-hours", type=int, metavar="N",
                    help="snapshots stream: keep the samples taken at hours "
                         "divisible by N (a divisor of 24); the file-name "
                         "frequency word follows (6 -> 6hourly)")
    ap.add_argument("--all-mapped", action="store_true",
                    help="also write mapped variables a convention with "
                         "only_listed does not list")
    ap.add_argument("--only", help="comma-separated output names to write")
    ap.add_argument("--max-files", type=int,
                    help="whole-run mode: use only the first N files of the "
                         "stream (smoke tests)")
    ap.add_argument("--complevel", type=int, default=4)
    ap.add_argument("--batch-gb", type=float, default=6.0,
                    help="memory budget per pass over the stream")
    ap.add_argument("--model", required=True,
                    help="<ModelName>: no underscores, <=20 chars")
    ap.add_argument("--experiment", required=True,
                    help="e.g. all_2000, CTRL, 20shp, AP4-CTRL-PD-NudClim")
    ap.add_argument("--period", help="e.g. 2010 (single-file mode)")
    ap.add_argument("--freq", default="monthly",
                    choices=["timeinvariant", "hourly", "3hourly", "6hourly",
                             "daily", "monthly"])
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("aerocom_submit"))
    ap.add_argument("--convention", default="aerocom",
                    choices=sorted(CONVENTIONS),
                    help="built-in file-name form with the default names")
    ap.add_argument("--convention-file", type=pathlib.Path,
                    help="YAML convention (file-name form, names, variable "
                         "list) instead of --convention; see load_convention")
    ap.add_argument("--flip-levels", action="store_true",
                    help="write TOA-first instead of JCM's native surface-first")
    ap.add_argument("--na-aliases", action="store_true",
                    help="also write the MMPPE *_na names for the "
                         "aerosol-free fluxes (same data as *noa)")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be written without writing")
    args = ap.parse_args(argv)

    _check_model_name(args.model)
    only_listed = False if args.all_mapped else None
    if args.convention_file:
        try:
            conv = load_convention(args.convention_file)
        except ConventionError as e:
            raise SystemExit(str(e))
    else:
        conv = CONVENTIONS[args.convention]
    if args.run_prefix:
        if not (args.stream and args.year):
            ap.error("--run-prefix needs --stream and --year")
        _check_name("--experiment", args.experiment)
        for label, value in (("--simulation", args.simulation),
                             ("--member", args.member)):
            if value:
                _check_name(label, value)
        rep = convert_run(
            args.run_prefix, args.stream, args.model, args.experiment,
            args.year, args.out, conv, args.simulation,
            args.member, args.every_hours, args.flip_levels, only_listed,
            set(args.only.split(",")) if args.only else None, args.complevel,
            args.batch_gb, args.dry_run, args.na_aliases, args.max_files)
        for g in rep.gaps:
            print(f"WARNING: non-contiguous {args.stream} stream: {g}",
                  file=sys.stderr)
        print(f"{'would write' if args.dry_run else 'wrote'} {len(rep.written)} "
              f"file(s) to {args.out}: {rep.fields_in} fields in, "
              f"{rep.files_in} input file(s), {rep.samples} samples "
              f"({rep.dropped_samples} outside {args.year} dropped)")
        for f in rep.written:
            print("  ", f)
        explicit = {k: v for k, v in rep.skipped.items() if v != "UNMAPPED"
                    and v != "consumed"}
        unmapped = sorted(k for k, v in rep.skipped.items() if v == "UNMAPPED")
        if explicit:
            print(f"\n{len(explicit)} field(s) not written as such:")
            for k, v in sorted(explicit.items()):
                print(f"   {k}: {v}")
        if unmapped:
            print(f"\n{len(unmapped)} field(s) with no AeroCom mapping "
                  "(internal diagnostics unless listed in the protocol):")
            print("   " + ", ".join(unmapped[:40])
                  + (" ..." if len(unmapped) > 40 else ""))
        if rep.notes:
            print(f"\n{len(rep.notes)} output(s) with a data-source note "
                  "(also in each file's comment attribute):")
            for n in rep.notes:
                print("   " + n)
        if rep.not_produced:
            print(f"\n{len(rep.not_produced)} protocol variable(s) not produced "
                  "from this stream:")
            print("   " + ", ".join(
                n + (f" ({conv['notes'][n]})" if n in conv["notes"] else "")
                for n in rep.not_produced))
        return 0

    if not args.input or not args.period:
        ap.error("single-file mode needs INPUT and --period "
                 "(or use --run-prefix --stream --year)")
    ds = xr.open_dataset(args.input, decode_times=False)
    written, skipped = convert(
        ds, args.model, args.experiment, args.period, args.freq, args.out,
        convention=conv, flip_levels=args.flip_levels,
        dry_run=args.dry_run, na_aliases=args.na_aliases,
        simulation=args.simulation, member=args.member,
        only_listed=only_listed)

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
