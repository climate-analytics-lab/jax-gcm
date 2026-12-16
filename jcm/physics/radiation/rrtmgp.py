"""RRTMGP-based radiation scheme for ECHAM physics.

This module integrates jax-rrtmgp with ICON's radiation interface, handling:
- Location-specific solar geometry via jax_solar (OrbitalTime,
  direct_solar_irradiance, get_solar_sin_altitude)
- ICON vertical ordering (TOA->surface) vs RRTMGP (surface->TOA) conversion
- Halo management (temperature NaN-padded for RRTMGP fill; others edge-filled)
- Stretched grid mapping for non-uniform vertical coordinates
- Unit conversions and cloud effective radii from ICON functions
- Output conversion to ICON's RadiationTendencies and RadiationData formats

Key entry point: ``radiation_scheme_rrtmgp`` -- ICON-signature drop-in
replacement for the grey ``radiation_scheme``.

"""

from pathlib import Path
from typing import Tuple, Optional
import functools
import warnings

import logging

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.coords_util import column_lat_lon
from jax import lax

from jax_solar import OrbitalTime, direct_solar_irradiance, get_solar_sin_altitude
from jcm.physics.chemistry.simple_chemistry import ppmv_to_mole_fraction
from jcm.physics.clouds.cloud_data import radiation_cloud_fields
from jcm.physics.radiation.radiation_types import (
    CLEAR_SKY_KEYS,
    RADIATION_OUTPUT_ATTRS,
    RadiationParameters,
    RadiationTendencies,
    RadiationData,
)
from jcm.physics.radiation.grey_two_stream.radiation_scheme import prepare_radiation_state
from jcm.physics.radiation.mcica import (
    generate_subcolumns_batch,
    column_key,
    effective_cloud_fraction,
    effective_cloud_fraction_with_mask_gradient,
    generate_subcolumns,
    in_cloud_condensate,
    in_cloud_condensate_with_mask_gradient,
    optically_thick_cover,
    resolvable_path,
    _alpha_from_overlap,
    _default_key_words,
)
from jcm.physics.radiation import _mcica_metal
from jcm.physics.radiation.radiation_types import (
    cloud_overlap_name,
    lagged_convection_type,
    liquid_inhomogeneity,
)
from jcm.physics.radiation.cloud_optics import (
    host_effective_radii,
    radiation_effective_radii,
)
import jcm.constants as c
from jcm.utils import has_tracer

import rrtmgp
from rrtmgp.config import radiative_transfer
from rrtmgp import stretched_grid_util
from rrtmgp.rrtmgp import RRTMGP


# ---------------------------------------------------------------------------
# Module-level RRTMGP instance (created once at import time)
# ---------------------------------------------------------------------------
_GLOBAL_RRTMGP_INSTANCE = None


logger = logging.getLogger(__name__)


def _greenhouse_gas_mole_fractions(chemistry, forcing):
    """Convert jcm's field-specific ppmv inputs to RRTMGP mol/mol values."""
    return (
        chemistry.ozone_mole_fraction(),
        chemistry.methane_mole_fraction(),
        ppmv_to_mole_fraction(forcing.co2_vmr),
        ppmv_to_mole_fraction(forcing.n2o_vmr),
    )


def _ensure_rrtmgp():
    """Lazily initialise the global RRTMGP instance on first use."""
    global _GLOBAL_RRTMGP_INSTANCE
    if _GLOBAL_RRTMGP_INSTANCE is not None:
        return _GLOBAL_RRTMGP_INSTANCE

    rrtmgp_root = Path(rrtmgp.__path__[0])
    rrtmgp_data_path = rrtmgp_root / "optics" / "rrtmgp_data"
    test_data_path = rrtmgp_root / "optics" / "test_data"

    if not hasattr(RRTMGP, "compute_heating_rate_zc"):
        raise RuntimeError(
            "the installed jax-rrtmgp has no column-minor solve "
            "(RRTMGP.compute_heating_rate_zc), which jcm's RRTMGP term "
            "calls. Install a current release:\n"
            "    pip install 'jax-rrtmgp>=0.8.0'\n"
            "and remove any older jax-rrtmgp checkout from PYTHONPATH.")
    # Constructed under scoped x64-off so the lookup tables load float32 even
    # on x64 hosts (pySES / MAM4-JAX) — see the compute_heating_rate call in
    # ``radiation_scheme_rrtmgp`` for the full rationale.
    with warnings.catch_warnings(), jax.enable_x64(False):
        warnings.simplefilter("ignore")
        _GLOBAL_RRTMGP_INSTANCE = RRTMGP(
            radiative_transfer_cfg=radiative_transfer.RadiativeTransfer(
                optics=radiative_transfer.OpticsParameters(
                    optics=radiative_transfer.RRTMOptics(
                        longwave_nc_filepath=str(
                            rrtmgp_data_path / "rrtmgp-gas-lw-g128.nc"
                        ),
                        shortwave_nc_filepath=str(
                            rrtmgp_data_path / "rrtmgp-gas-sw-g112.nc"
                        ),
                        cloud_longwave_nc_filepath=str(
                            rrtmgp_data_path / "cloudysky_lw.nc"
                        ),
                        cloud_shortwave_nc_filepath=str(
                            rrtmgp_data_path / "cloudysky_sw.nc"
                        ),
                    )
                ),
                atmospheric_state_cfg=radiative_transfer.AtmosphericStateCfg(
                    sfc_emis=0.98,
                    sfc_alb=0.07,
                    zenith=1.0,
                    irrad=1361.0,
                    toa_flux_lw=0.0,
                    vmr_global_mean_filepath=str(
                        test_data_path / "vmr_global_means.json"
                    ),
                ),
                save_lw_sw_heating_rates=True,
            ),
            dz=1.0,  # placeholder -- actual dz comes via stretched-grid map
            diagnostic_fields=(
                "surf_lw_flux_down_2d_xy",
                "surf_lw_flux_up_2d_xy",
                "surf_sw_flux_down_2d_xy",
                "surf_sw_flux_up_2d_xy",
                "toa_sw_flux_incoming_2d_xy",
                "toa_sw_flux_outgoing_2d_xy",
                "toa_lw_flux_outgoing_2d_xy",
                # Emitted only when ``compute_cre`` asks the library for the
                # clear-sky fluxes (``clear_sky_fluxes=True``).
                "toa_sw_flux_outgoing_clearsky_2d_xy",
                "toa_lw_flux_outgoing_clearsky_2d_xy",
                # Emitted only when the aerosol-free companion is asked for
                # (``aerosol_free_fluxes=True``; the clear-sky pair needs
                # ``compute_cre`` too). The AeroCom ``*noa`` fluxes.
                "toa_sw_flux_outgoing_aerosolfree_2d_xy",
                "toa_lw_flux_outgoing_aerosolfree_2d_xy",
                "toa_sw_flux_outgoing_aerosolfree_clearsky_2d_xy",
                "toa_lw_flux_outgoing_aerosolfree_clearsky_2d_xy",
            ),
        )
    return _GLOBAL_RRTMGP_INSTANCE


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _to_3d_with_nan_halo(
    arr_1d: jnp.ndarray, nlev: int, halo: int = 1
) -> jnp.ndarray:
    """Convert 1D profile to 3D (1,1,nz+2*halo) with NaN halos (for temperature).

    The halo buffer is pinned to the profile's dtype: a dtype-less
    ``jnp.full`` defaults to float64 under ``jax_enable_x64`` (which pySES /
    MAM4-JAX hosts turn on process-wide), and a float64 temperature meeting
    the float32 ``vmr_fields`` inside the library's gas-optics ``lax.cond``
    branches is a trace-time TypeError — every other padder here already
    pins ``dtype=arr_1d.dtype``.
    """
    pad = jnp.full((halo,), jnp.nan, dtype=arr_1d.dtype)
    return jnp.concatenate([pad, arr_1d, pad], axis=0).reshape(
        1, 1, nlev + 2 * halo,
    )


def _to_3d_with_filled_halo(
    arr_1d: jnp.ndarray, nlev: int, halo: int = 1
) -> jnp.ndarray:
    """Convert 1D profile to 3D (1,1,nz+2*halo) with edge-filled halos."""
    bot = jnp.repeat(arr_1d[:1], halo)
    top = jnp.repeat(arr_1d[-1:], halo)
    return jnp.concatenate([bot, arr_1d, top], axis=0).reshape(
        1, 1, nlev + 2 * halo,
    )


def _to_3d_pressure_halo(
    pressure_1d: jnp.ndarray,
    dp_bottom: jnp.ndarray,
    dp_top: jnp.ndarray,
    nlev: int,
    halo: int = 1,
) -> jnp.ndarray:
    """Halo-pad the pressure profile so boundary-layer Δp comes out EXACT.

    jax-rrtmgp computes layer thickness with the centered difference
    ``dp[k] = 0.5·|p[k+1] − p[k−1]|``, so the halo values fully determine
    the Δp the heating rate sees in the top and bottom layers. Rather than
    approximating them (edge fill halves the Δp of a uniform grid; linear
    extrapolation ``2p[0] − p[1]`` is exact only for uniform spacing and
    on the hybrid L47 grid is ~75 % too thick at the surface and goes
    NEGATIVE at the log-spaced top), set the halo so the centered
    difference reproduces the model's TRUE half-level layer thickness:

        0.5·|p[k∓1] − halo| = Δp_true  →  halo = p[1] + 2·Δp_bottom
                                          halo = p[-2] − 2·Δp_top

    with ``Δp_bottom`` / ``Δp_top`` taken from ``pressure_interfaces``
    (``pressure_1d`` is surface→TOA here, so index 0 is the surface).
    The tiny positive floor on the top halo only binds if the top layer
    is thicker than half the distance to the level below — genuinely
    pathological — and keeps downstream log-pressure interpolation finite.
    """
    bot_val = jnp.asarray(
        pressure_1d[1] + 2.0 * dp_bottom, dtype=pressure_1d.dtype,
    )
    top_val = jnp.asarray(
        jnp.maximum(pressure_1d[-2] - 2.0 * dp_top, 1e-3 * pressure_1d[-1]),
        dtype=pressure_1d.dtype,
    )
    bot = jnp.broadcast_to(bot_val, (halo,))
    top = jnp.broadcast_to(top_val, (halo,))
    return jnp.concatenate([bot, pressure_1d, top], axis=0).reshape(
        1, 1, nlev + 2 * halo,
    )


def _to_4d_per_gpoint(
    per_gpt_2d: jnp.ndarray, nlev: int, halo: int = 1,
) -> jnp.ndarray:
    """Halo-pad ``[n_gpt, nlev]`` → ``[n_gpt, 1, 1, nlev + 2*halo]``.

    Per-gpoint analogue of :func:`_to_3d_with_filled_halo` for the McICA
    cloud-path inputs to the rrtmgp library, which indexes into the leading
    g-point axis inside its g-point loop. The halo cells hold no cloud: the
    library discards them, and a halo cell that repeated a cloudy surface or
    top layer carries the library's extrapolated halo temperature into a
    cloudy optical-depth computation whose derivative is not finite, although
    the fluxes are identical (measured: the lowest layer cloudy, the fluxes
    equal and the 19 non-finite derivative leaves of the term gone).
    """
    n_gpt = per_gpt_2d.shape[0]
    pad = jnp.zeros((n_gpt, halo), dtype=per_gpt_2d.dtype)
    return jnp.concatenate([pad, per_gpt_2d, pad], axis=1).reshape(
        n_gpt, 1, 1, nlev + 2 * halo,
    )


def _reverse_if_needed(pressure: jnp.ndarray) -> jnp.ndarray:
    """Return True if pressure increases with index (needs reversal for RRTMGP)."""
    return pressure[0] < pressure[-1]


#: Cached per-SW-band near-IR mask (jax-gcm#959), built once from the live
#: ``rrtmgp_instance``'s own band table -- see ``_sw_band_is_nir_mask``.
_SW_BAND_IS_NIR: Optional[np.ndarray] = None


def _sw_band_containing(rrtmgp_instance, wavelength_nm: float) -> int:
    """Index of the SW gas-optics band whose wavenumber range holds ``wavelength_nm``.

    Read off jax-rrtmgp's own band table (``bnd_lims_wn``, cm^-1) rather than
    a hardcoded index, like :func:`_sw_band_is_nir_mask`. At 550 nm
    (18182 cm^-1) this is the 16000-22650 cm^-1 band, the 11th of the 14
    RRTMGP SW bands (zero-based index 10).
    """
    wn = 1.0e7 / wavelength_nm
    lims = np.asarray(rrtmgp_instance.optics_lib.gas_optics_sw.bnd_lims_wn)
    hit = np.nonzero((lims[:, 0] <= wn) & (wn < lims[:, 1]))[0]
    if hit.size != 1:
        raise ValueError(
            f"{wavelength_nm} nm ({wn:.0f} cm^-1) is not in exactly one SW band"
        )
    return int(hit[0])


#: Wavelength at which the thresholded cloud cover evaluates the cloud optical
#: depth: the visible reference wavelength of cloud-mask and simulator
#: optical-depth thresholds.
COVER_TAU_WAVELENGTH_NM = 550.0


def _visible_cloud_optical_depth(
    rrtmgp_instance,
    r_eff_liq_um, r_eff_ice_um,
    in_cloud_liq_path, in_cloud_ice_path,
) -> jnp.ndarray:
    """Per-layer in-cloud liquid + ice extinction optical depth at 550 nm.

    Evaluated with the SAME jax-rrtmgp cloud-optics lookup the flux solve
    applies per g-point (``cloud_properties_fn`` for the band holding
    550 nm), on the same in-cloud paths and effective radii, once per layer
    rather than per g-point: a g-point's cloud path is ``mask * path``, so
    the optical depth of a sub-column is the mask-weighted sum of these
    per-layer values. This is the extinction optical depth BEFORE the solver's
    delta scaling (which removes forward-scattered energy for the two-stream
    transport) and WITHOUT the sub-grid inhomogeneity factors: a detector
    sees the physical optical depth, not the albedo-bias correction.

    Inputs and output are TOA-first profiles, ``(nlev,)`` or ``(nlev, nc)``;
    effective radii in um.
    """
    ibnd = _sw_band_containing(rrtmgp_instance, COVER_TAU_WAVELENGTH_NM)
    props = rrtmgp_instance.optics_lib.cloud_properties_fn(ibnd, is_lw=False)
    f32 = lambda a: jnp.asarray(a).astype(jnp.float32)  # noqa: E731
    with jax.enable_x64(False):
        out = props(
            f32(r_eff_liq_um) * 1e-6, f32(in_cloud_liq_path),
            f32(r_eff_ice_um) * 1e-6, f32(in_cloud_ice_path),
        )
    return out["optical_depth"]


def _sw_band_is_nir_mask(rrtmgp_instance) -> np.ndarray:
    """Return a ``(n_bnd_sw,)`` NumPy bool mask: True where the SW band is NIR.

    ECHAM's ``mo_surface`` hands the shortwave radiation a visible and a
    near-infrared surface albedo and applies the visible one below 0.7 um
    and the near-infrared one above it -- the TOA solar spectrum's split
    about that wavelength (the same split the RRTMGP wrapper's broadband
    blend, ``0.46*vis + 0.54*nir``, approximates with one value). This
    builds the per-band equivalent directly from jax-rrtmgp's own SW
    gas-optics band table (``bnd_lims_wn``, cm^-1 wavenumber limits) rather
    than a hardcoded band count or index list, so a change to the
    underlying k-distribution's band structure (e.g. a different
    ``*-gas-sw-g*.nc`` file) is picked up automatically. Band center
    wavelength follows ``band_config.py``'s own convention (``1e4 /
    (0.5*(wn_lo+wn_hi))`` in micrometres here, vs. that module's
    nanometres).

    A NumPy array, not a JAX one: ``bnd_lims_wn`` is a static table loaded at
    library-construction time, and the mask is used to build
    ``jnp.where(mask, nir, vis)`` per column, where NumPy broadcasts against
    the traced per-column scalars exactly as a JAX array would, with no
    tracing overhead for a value that can never change mid-run. Cached at
    module scope (keyed implicitly on the one process-global RRTMGP
    instance, ``_ensure_rrtmgp``) rather than recomputed every call.
    """
    global _SW_BAND_IS_NIR
    if _SW_BAND_IS_NIR is None:
        wn = np.asarray(rrtmgp_instance.optics_lib.gas_optics_sw.bnd_lims_wn)
        center_um = 1.0e4 / (0.5 * (wn[:, 0] + wn[:, 1]))
        _SW_BAND_IS_NIR = center_um > 0.7
    return _SW_BAND_IS_NIR


def _per_band_surface_albedo(
    vis: jnp.ndarray, nir: jnp.ndarray, nir_mask: np.ndarray,
) -> jnp.ndarray:
    """Per-column ``(vis, nir)`` scalars -> a ``(n_bnd_sw,)`` per-band spectrum.

    Every band below 0.7 um (``nir_mask`` False) takes ``vis``; every band at
    or above it takes ``nir`` (:func:`_sw_band_is_nir_mask`). Used for both
    the direct-beam and the diffuse albedo, so the two share the same band
    map applied to different (vis, nir) inputs.
    """
    return jnp.where(nir_mask, nir, vis)


def _flux_profiles(
    rrtmgp_data: dict, needs_reversal: jnp.ndarray, sky: str = "",
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return ``(sw_up, sw_down, lw_up, lw_down)`` interface profiles, ICON order.

    RRTMGP emits ``(1, ngpt, nlev+1)``; the g-point axis is summed out
    here — before the per-column vmap bundles the result — so the
    diagnostic stays ``(ncols, nlev+1)`` instead of blowing up to
    ``(ncols, nlev+1, ngpt)`` (ngpt is 128 LW / 112 SW, a ~120x memory
    saving), then flipped back to the caller's TOA-first ordering.

    Shared by the all-sky and clear-sky fluxes so both land on identical
    g-point handling and vertical orientation and can be differenced. ``sky``
    is ``""`` for the all-sky profiles and ``"clearsky_"`` for the clear-sky
    ones, which the library returns under ``sw_flux_up_clearsky_full`` etc.
    """
    flip = lambda a: a[::-1]  # noqa: E731
    identity = lambda a: a  # noqa: E731
    profiles = tuple(
        lax.cond(
            needs_reversal, flip, identity,
            rrtmgp_data[key][0, :, :].sum(axis=0),
        )
        for key in (f"sw_flux_up_{sky}full", f"sw_flux_down_{sky}full",
                    f"lw_flux_up_{sky}full", f"lw_flux_down_{sky}full")
    )
    return profiles


# ---------------------------------------------------------------------------
# Data conversion: ICON -> RRTMGP
# ---------------------------------------------------------------------------

def prepare_rrtmgp_data(
    icon_data,
    layer_thickness: jnp.ndarray,
    surface_temperature: jnp.ndarray,
    r_eff_liq_um: jnp.ndarray,
    r_eff_ice_um: jnp.ndarray,
) -> dict:
    """Convert ICON RadiationState to RRTMGP input dict.

    Handles vertical ordering, halo padding, stretched-grid mapping,
    water-variable conversions, and cloud effective radii.

    Args:
        icon_data: RadiationState with TOA-first profiles.
        layer_thickness: geometric layer thickness (m), TOA-first.
        surface_temperature: scalar surface temperature (K).
        r_eff_liq_um / r_eff_ice_um: droplet / crystal effective radius
            (um), TOA-first (nlev,), used as given: the RRTMGP term forms
            them from the current state
            (:func:`~jcm.physics.radiation.cloud_optics.radiation_effective_radii`).
            The library clips both to its lookup-table range internally
            (radius for liquid, ``2 r`` as diameter for ice), so a clear
            layer's 0 is a valid input: it has no condensate path to weight.

    """
    nlev = icon_data.temperature.shape[0]
    halo = 1

    to3d_nan = lambda a: _to_3d_with_nan_halo(a, nlev, halo)  # noqa: E731
    to3d_fill = lambda a: _to_3d_with_filled_halo(a, nlev, halo)  # noqa: E731

    rho = icon_data.pressure / (c.rd * icon_data.temperature)

    # Vertical ordering: ICON is TOA->surface, RRTMGP expects surface->TOA
    needs_reversal = _reverse_if_needed(icon_data.pressure)
    flip = lambda a: a[::-1]  # noqa: E731
    identity = lambda a: a  # noqa: E731

    layer_thickness = lax.cond(needs_reversal, flip, identity, layer_thickness)
    rho = lax.cond(needs_reversal, flip, identity, rho)
    temperature_1d = lax.cond(needs_reversal, flip, identity, icon_data.temperature)
    pressure_1d = lax.cond(needs_reversal, flip, identity, icon_data.pressure)
    # Surface-first half-level pressures, for the exact boundary-layer Δp
    # the pressure halo must encode (see _to_3d_pressure_halo).
    interfaces_1d = lax.cond(
        needs_reversal, flip, identity, icon_data.pressure_interfaces,
    )
    dp_bottom = interfaces_1d[0] - interfaces_1d[1]
    dp_top = interfaces_1d[-2] - interfaces_1d[-1]
    cwp_1d = lax.cond(needs_reversal, flip, identity, icon_data.cloud_water_path)
    cip_1d = lax.cond(needs_reversal, flip, identity, icon_data.cloud_ice_path)
    r_eff_liq_um = lax.cond(needs_reversal, flip, identity, r_eff_liq_um)
    r_eff_ice_um = lax.cond(needs_reversal, flip, identity, r_eff_ice_um)

    # Stretched-grid mapping for non-uniform vertical coordinates
    layer_thickness_3d = to3d_fill(layer_thickness)
    sg_map = {
        stretched_grid_util.hc_key(2): layer_thickness_3d,
        stretched_grid_util.hf_key(2): layer_thickness_3d,
    }

    # Cloud paths -> mixing ratios
    cloud_water_mixing = cwp_1d / (rho * layer_thickness)
    cloud_ice_mixing = cip_1d / (rho * layer_thickness)
    total_condensate = cloud_water_mixing + cloud_ice_mixing

    # The library wants q_t as a SPECIFIC humidity: it forms the vapour
    # mixing ratio itself as (q_t - q_c)/(1 - q_t). Reconstructing q from
    # h2o_vmr instead returned q/(1-q) -- because the grey scheme's
    # `h2o_vmr = q/(1-q)*1.608` and `1.608*eps = 1.0002` cancel -- so the
    # 1/(1-q) was applied twice and the H2O VMR reaching gas optics was
    # +2.1% at q = 20 g/kg (#678). Pass the specific humidity straight
    # through instead of round-tripping the grey convention.
    h2o_specific = lax.cond(
        needs_reversal, flip, identity, icon_data.specific_humidity,
    )
    total_water = h2o_specific + total_condensate

    # Cloud effective radii, microns -> metres (the library's unit).
    cloud_r_eff_liq = r_eff_liq_um * 1e-6
    cloud_r_eff_ice = r_eff_ice_um * 1e-6

    return {
        "rho_xxc": to3d_fill(rho),
        "q_t": to3d_fill(total_water),
        "q_liq": to3d_fill(cloud_water_mixing),
        "q_ice": to3d_fill(cloud_ice_mixing),
        "q_c": to3d_fill(total_condensate),
        "cloud_r_eff_liq": to3d_fill(cloud_r_eff_liq),
        "cloud_r_eff_ice": to3d_fill(cloud_r_eff_ice),
        "temperature": to3d_nan(temperature_1d),
        "sfc_temperature": jnp.reshape(surface_temperature, (1, 1)),
        # Pressure halo encodes the model's exact half-level boundary-layer
        # thicknesses — see _to_3d_pressure_halo (edge fill / linear
        # extrapolation both misstate boundary Δp on the hybrid grid).
        "p_ref_xxc": _to_3d_pressure_halo(
            pressure_1d, dp_bottom, dp_top, nlev, halo,
        ),
        "sg_map": sg_map,
    }


# ---------------------------------------------------------------------------
# Data conversion: RRTMGP -> ICON
# ---------------------------------------------------------------------------

def prepare_icon_data(
    rrtmgp_data: dict,
    icon_data,
    surface_albedo_vis: jnp.ndarray,
    surface_albedo_nir: jnp.ndarray,
    surface_emissivity: jnp.ndarray,
    surface_albedo_vis_dir: jnp.ndarray,
    surface_albedo_vis_dif: jnp.ndarray,
    surface_albedo_nir_dir: jnp.ndarray,
    surface_albedo_nir_dif: jnp.ndarray,
) -> Tuple[RadiationTendencies, RadiationData]:
    """Convert RRTMGP output dict back to ICON RadiationTendencies/RadiationData.

    ``surface_albedo_{vis,nir}_{dir,dif}`` (jax-gcm#959) are the per-band
    direct/diffuse quartet the solve actually used (``sfc_alb_dir``/
    ``sfc_alb_dif``, reduced back to the vis/nir pair for the published
    diagnostic, the same way ``surface_albedo_vis``/``_nir`` already publish
    the broadband value the solve used).
    """
    halo = 1
    nlev = icon_data.temperature.shape[0]
    cos_zenith = icon_data.cos_zenith[0]

    # Extract heating rates (strip halos)
    total_heating = rrtmgp_data["rad_heat_src"][0, 0, halo : halo + nlev]
    lw_heating = rrtmgp_data["rad_heat_lw_3d"][0, 0, halo : halo + nlev]
    sw_heating = rrtmgp_data["rad_heat_sw_3d"][0, 0, halo : halo + nlev]

    # Reverse back to ICON order if we reversed going in
    needs_reversal = _reverse_if_needed(icon_data.pressure)
    flip = lambda a: a[::-1]  # noqa: E731
    identity = lambda a: a  # noqa: E731

    total_heating = lax.cond(needs_reversal, flip, identity, total_heating)
    lw_heating = lax.cond(needs_reversal, flip, identity, lw_heating)
    sw_heating = lax.cond(needs_reversal, flip, identity, sw_heating)

    tendencies = RadiationTendencies(
        temperature_tendency=total_heating,
        longwave_heating=lw_heating,
        shortwave_heating=sw_heating,
    )

    # Surface / TOA flux diagnostics
    surf_sw_down = rrtmgp_data["surf_sw_flux_down_2d_xy"][0, 0]
    surf_sw_up = rrtmgp_data["surf_sw_flux_up_2d_xy"][0, 0]
    surf_lw_down = rrtmgp_data["surf_lw_flux_down_2d_xy"][0, 0]
    surf_lw_up = rrtmgp_data["surf_lw_flux_up_2d_xy"][0, 0]
    toa_sw_down = rrtmgp_data["toa_sw_flux_incoming_2d_xy"][0, 0]
    toa_sw_up = rrtmgp_data["toa_sw_flux_outgoing_2d_xy"][0, 0]
    toa_lw_up = rrtmgp_data["toa_lw_flux_outgoing_2d_xy"][0, 0]

    # Full flux profiles: g-points summed out and flipped back to ICON
    # order (see _flux_profiles). No consumer wants the per-gpoint detail.
    sw_flux_up, sw_flux_down, lw_flux_up, lw_flux_down = _flux_profiles(
        rrtmgp_data, needs_reversal,
    )

    diagnostics = RadiationData(
        # Match the grey scheme's shape convention so the downstream
        # vmap+squeeze(-1) in apply_radiation_rrtmgp resolves to (ncols,).
        # Grey emits cos_zenith with a trailing newaxis but passes the
        # surface scalars through bare; replicate exactly so the cached
        # branch in `_radiation_with_caching` matches our shape.
        cos_zenith=jnp.atleast_1d(cos_zenith),
        surface_albedo_vis=surface_albedo_vis,
        surface_albedo_nir=surface_albedo_nir,
        surface_emissivity=surface_emissivity,
        surface_albedo_vis_dir=surface_albedo_vis_dir,
        surface_albedo_vis_dif=surface_albedo_vis_dif,
        surface_albedo_nir_dir=surface_albedo_nir_dir,
        surface_albedo_nir_dif=surface_albedo_nir_dif,
        sw_flux_up=sw_flux_up,
        sw_flux_down=sw_flux_down,
        sw_heating_rate=sw_heating,
        lw_flux_up=lw_flux_up,
        lw_flux_down=lw_flux_down,
        lw_heating_rate=lw_heating,
        # Clear-sky profiles come from a separate solve the caller runs;
        # zero placeholders here, overwritten via ``.copy(...)`` below.
        sw_flux_up_clear=jnp.zeros_like(sw_flux_up),
        sw_flux_down_clear=jnp.zeros_like(sw_flux_down),
        lw_flux_up_clear=jnp.zeros_like(lw_flux_up),
        lw_flux_down_clear=jnp.zeros_like(lw_flux_down),
        surface_sw_down=surf_sw_down,
        surface_lw_down=surf_lw_down,
        surface_sw_up=surf_sw_up,
        surface_lw_up=surf_lw_up,
        toa_sw_up=toa_sw_up,
        toa_lw_up=toa_lw_up,
        toa_sw_down=toa_sw_down,
        # The all-sky values come from the blended rrtmgp_data dict;
        # the caller (``radiation_scheme_rrtmgp``) overwrites the
        # clear-sky fields below with the actual clear-beam values via
        # ``.copy(...)``. Zero placeholders here keep the tree-shape
        # consistent in case someone calls ``prepare_icon_data``
        # outside the beam-split context.
        toa_sw_up_clear=jnp.zeros_like(toa_sw_up),
        toa_lw_up_clear=jnp.zeros_like(toa_lw_up),
        toa_sw_up_noa=jnp.zeros_like(toa_sw_up),
        toa_lw_up_noa=jnp.zeros_like(toa_sw_up),
        toa_sw_up_clear_noa=jnp.zeros_like(toa_sw_up),
        noa_frac_toa_sw_up=jnp.zeros_like(toa_sw_up),
        noa_frac_toa_lw_up=jnp.zeros_like(toa_sw_up),
        noa_frac_toa_sw_up_clear=jnp.zeros_like(toa_sw_up),
        noa_frac_toa_lw_up_clear=jnp.zeros_like(toa_sw_up),
        toa_lw_up_clear_noa=jnp.zeros_like(toa_sw_up),
        total_cloud_cover=jnp.zeros_like(toa_sw_up),
        total_cloud_cover_tau=jnp.zeros_like(toa_sw_up),
        # Placeholder: this low-level helper never sees the cloud effective
        # radii (``radiation_scheme_rrtmgp``'s caller forms them from the
        # state, this function only assembles the library's flux output).
        # Both of this function's actual callers overwrite it immediately --
        # ``radiation_scheme_rrtmgp`` via its own ``diagnostics.copy(...)``
        # below (populated from its ``r_eff_liq_um``/``r_eff_ice_um``
        # arguments, the exact radii that call used, matching
        # ``radiation_scheme_emulated``'s identical pattern), and
        # ``RRTMGPRadiation._compute_full`` a second time on its own, final
        # ``RadiationData`` -- so the zero here is never read back by
        # anything, exactly like the clear-sky placeholders above.
        r_eff_liq_at_solve=jnp.zeros_like(sw_heating),
        r_eff_ice_at_solve=jnp.zeros_like(sw_heating),
        # ``step`` is owned by the enclosing ``RRTMGPRadiation`` carry —
        # the standalone scheme emits 0 and the term bumps the counter
        # after its compute-vs-cache cond.
        step=jnp.int32(0),
    )
    return tendencies, diagnostics


# ---------------------------------------------------------------------------
# Main entry point (ICON-compatible signature)
# ---------------------------------------------------------------------------


@jax.custom_jvp
def _zenith_from_mu0(mu0: jnp.ndarray) -> jnp.ndarray:
    """Return arccos(mu0) on [0, 1], with the overhead sun moved off zenith 0.

    See ``_solar_zenith_angle``. At mu0 = 1 the value is an angle whose cosine
    is still exactly 1 in mu0's dtype (half the square root of machine
    epsilon), so ``cos`` of it reproduces mu0 bit for bit; below 1 it is
    ``arccos`` itself.
    """
    below = mu0 < 1.0
    overhead = 0.5 * jnp.sqrt(jnp.finfo(jnp.result_type(mu0)).eps)
    return jnp.where(below, jnp.arccos(jnp.where(below, mu0, 0.0)), overhead)


@_zenith_from_mu0.defjvp
def _zenith_from_mu0_jvp(primals, tangents):
    # d(arccos mu)/dmu = -1/sin(arccos mu): arccos's own derivative wherever
    # mu0 < 1, and at the overhead value (sin > 0) the one that makes
    # d cos(zenith)/d mu0 exactly 1.
    (mu0,), (dmu0,) = primals, tangents
    zenith = _zenith_from_mu0(mu0)
    return zenith, -dmu0 / jnp.sin(zenith)


def _solar_zenith_angle(cos_zenith: jnp.ndarray) -> jnp.ndarray:
    """Return the solar zenith angle [rad] for ``cos_zenith``, clipped to [0, 1].

    Night columns (cos_zenith < 0) map to pi/2, where the library's mu0 = 0
    zeroes the direct beam.

    The library only ever uses cos(zenith), so what matters is the round
    trip mu0 -> zenith -> cos. Plain ``arccos`` breaks it at mu0 = 1, the sun
    overhead, which a float32 cos_zenith reaches anywhere within ~0.02
    degrees of the subsolar point: its derivative is infinite there and AD
    multiplies sin(0) = 0 by it, a NaN derivative with respect to the solar
    geometry. Zeroing that derivative instead would silently drop a real
    one, because inside the rounding band cos_zenith is below its maximum and
    still moves with the geometry. ``_zenith_from_mu0`` keeps the round trip
    the identity in value and in derivative: at mu0 = 1 it returns an angle
    whose cosine is exactly 1 in the working dtype, with the analytic
    derivative -1/sin(zenith). The upper clip is a ``where`` rather than a
    ``minimum``: at exactly 1 a ``minimum`` ties and would halve the
    derivative.
    """
    mu0 = jnp.maximum(cos_zenith, 0.0)
    mu0 = jnp.where(mu0 > 1.0, 1.0, mu0)
    return _zenith_from_mu0(mu0)


# Three performance options of the jax-rrtmgp solve, none of which changes the
# physics: where the gas optics is evaluated (``gas_optics_mode``), how many
# g-points its spectral loop solves per iteration (``gpt_chunk``), and whether
# the vertical recurrences run as a ``lax.scan`` over levels (``use_scan``)
# instead of an unrolled chain. ``all_gpts`` computes the gas absorption, Planck
# fraction and Rayleigh optical depth of every g-point in one pass ahead of the
# loop, with each k-table read a row gather over the g-points; ``per_gpt``
# computes them inside the loop one g-point (or chunk) at a time.
#
# The jcm defaults are the measured optimum on an A100 at T63L47
# (``t63-echam-rrtmgp``, one radiation call): 739 ms with a separate clear-sky
# solve, unrolled and ``per_gpt``; 350 ms with the clear sky shared and the
# recurrences fenced (both in the library); 202 ms with ``all_gpts`` and
# ``gpt_chunk=4``; 139 ms with the scan at ``gpt_chunk=64``, ~9.1 s/sim-day
# end to end. A scan
# step is a kernel over ``gpt_chunk`` x columns elements, so scanning loses at
# small chunks (each step is a launch) and wins once the chunk is large enough
# to amortise it, which needs the gas optics out of the loop. The price is
# memory: peak 12.5 GiB at T63L47 (+4.0 over the unrolled form) and 24.6 GiB at
# T63L95 (+8.0), inside a 40 GB card; ``gpt_chunk=16`` is the no-extra-memory
# setting (156.6 ms). The scanned and unrolled programs differ by at most 12
# float32 ulp on the fluxes (XLA fusion / FMA contraction), and the G=64 minimum
# is a property of the compiled program, to be re-measured when XLA or the
# library changes. The library's own defaults stay ``per_gpt`` / 1 /
# ``use_scan=False``, so a caller that does not opt in keeps the program it
# always had. See ``docs/source/design/rrtmgp_gpu_performance.md``.
GAS_OPTICS_MODES = ("per_gpt", "all_gpts")
DEFAULT_GAS_OPTICS_MODE = "all_gpts"
DEFAULT_GPT_CHUNK = 64
DEFAULT_USE_SCAN = True
# TPU v5e T63L47 measurements (#1218): 8 g-points take 109.3 ms per
# 9216-column block versus 130.9 ms at 16; two blocks take 222.9 vs 265.9 ms.
# Eight divides 128/112 and 256/224 without tail padding and halves the
# (nz, chunk, nc) scratch memory of 16. The library still applies its VMEM cap.
DEFAULT_TPU_GPT_CHUNK = 8


def _check_library_options(
    gas_optics_mode: str, gpt_chunk: int, use_scan: bool,
) -> tuple[int, bool]:
    """Validate the static library options; return ``(gpt_chunk, use_scan)``.

    All three select the traced program, so a bad value is rejected where the
    term is built rather than at the first trace.
    """
    if gas_optics_mode not in GAS_OPTICS_MODES:
        raise ValueError(
            f"gas_optics_mode must be one of {GAS_OPTICS_MODES}, "
            f"got {gas_optics_mode!r}.")
    if isinstance(gpt_chunk, bool) or int(gpt_chunk) != gpt_chunk or gpt_chunk < 1:
        raise ValueError(
            f"gpt_chunk must be a positive integer, got {gpt_chunk!r}.")
    if not isinstance(use_scan, (bool, np.bool_)):
        raise ValueError(f"use_scan must be a bool, got {use_scan!r}.")
    return int(gpt_chunk), bool(use_scan)


def radiation_scheme_rrtmgp(
    temperature: jnp.ndarray,
    specific_humidity: jnp.ndarray,
    pressure_levels: jnp.ndarray,
    pressure_interfaces: jnp.ndarray,
    layer_thickness: jnp.ndarray,
    air_density: jnp.ndarray,
    cloud_water: jnp.ndarray,
    cloud_ice: jnp.ndarray,
    cloud_fraction: jnp.ndarray,
    surface_temperature: jnp.ndarray,
    surface_albedo_vis: jnp.ndarray,
    surface_albedo_nir: jnp.ndarray,
    surface_emissivity: jnp.ndarray,
    solar,
    latitude: float,
    longitude: float,
    parameters: RadiationParameters,
    aerosol_data,
    column_index: jnp.ndarray = np.int32(0),  # numpy, not jnp: a jax default is built at import (#859)
    model_step: jnp.ndarray = np.int32(0),  # numpy, not jnp: a jax default is built at import (#859)
    base_seed: int = 0,
    compute_cre: bool = True,
    ozone_vmr: Optional[jnp.ndarray] = None,
    co2_vmr: Optional[jnp.ndarray] = None,
    ch4_vmr: Optional[jnp.ndarray] = None,
    n2o_vmr: Optional[jnp.ndarray] = None,
    r_eff_liq_um: Optional[jnp.ndarray] = None,
    r_eff_ice_um: Optional[jnp.ndarray] = None,
    convection_type: jnp.ndarray = np.int32(0),  # numpy, not jnp: a jax default is built at import (#859)
    cloud_fraction_raw: Optional[jnp.ndarray] = None,
    # New optional parameters go at the END of the signature (mirroring the
    # jax-rrtmgp convention noted beside the library call below) so every
    # existing positional/kwarg caller keeps its bindings.
    surface_albedo_vis_dir: Optional[jnp.ndarray] = None,
    surface_albedo_vis_dif: Optional[jnp.ndarray] = None,
    surface_albedo_nir_dir: Optional[jnp.ndarray] = None,
    surface_albedo_nir_dif: Optional[jnp.ndarray] = None,
    lw_solver: str = "two_stream",
    gas_optics_mode: str = DEFAULT_GAS_OPTICS_MODE,
    gpt_chunk: int = DEFAULT_GPT_CHUNK,
    use_scan: bool = DEFAULT_USE_SCAN,
    solve_geometry: bool = False,
    aerosol_free: bool = False,
) -> Tuple[RadiationTendencies, RadiationData]:
    """RRTMGP radiation scheme — canonical McICA partial-cloud treatment.

    Partial-cloud handling: full McICA via the per-g-point cloud-path
    hook in the upstream rrtmgp library. ``mcica.generate_subcolumns``
    builds one stochastic binary cloud profile per g-point (LW and SW
    treated separately because their g-point counts differ); each
    g-point's RRTMGP solve sees only that sub-column's cloud condensate.
    Averaging across g-points naturally recovers the overlap-aware
    fluxes — at one RRTMGP call per radiation step rather than the
    previous 2-call beam-split's two.

    When ``compute_cre`` is True the same RRTMGP call also returns the
    cloud-free fluxes (``clear_sky_fluxes=True``), which populate
    ``toa_{sw,lw}_up_clear`` for the cloud radiative effect diagnostic,
    plus the full ``{sw,lw}_flux_{up,down}_clear`` interface profiles used
    as NN emulator training labels. The library solves the clear sky inside
    the all-sky g-point loop, sharing the gas optics and Planck sources
    (the bulk of a g-point's cost), so it costs well under a second McICA
    call; disable it (e.g. for production runs that only need the all-sky
    fluxes) to drop even that.

    Args (additions over the previous beam-split signature):
        column_index: integer global index of the column being computed,
            used to seed the stochastic sub-column generator
            deterministically. Vmapped over the column axis upstream.
        model_step: scalar integer model step, also folded into the
            McICA seed so reruns are bit-exact reproducible.
        base_seed: term-level Python integer seed that the column +
            step indices fold into.
        compute_cre: if True, also take the clear-sky fluxes from the
            RRTMGP solve and populate ``toa_{sw,lw}_up_clear`` and the
            ``{sw,lw}_flux_{up,down}_clear`` profiles on the returned
            ``RadiationData``.
        r_eff_liq_um / r_eff_ice_um: droplet / crystal effective radii (um,
            TOA-first (nlev,)), REQUIRED despite the keyword default (the
            positional order predates them). The RRTMGP term forms them from
            the current step's state with ECHAM's
            ``mo_cloud_optics.f90::cloud_optics`` laws
            (:func:`~jcm.physics.radiation.cloud_optics.radiation_effective_radii`);
            they are used exactly as given, with no substitution.
        convection_type: the column's (previous-step) ECHAM ``ktype``, which
            selects the liquid inhomogeneity factor (see
            :func:`~jcm.physics.radiation.radiation_types.liquid_inhomogeneity`).
            0 (no convection) when not supplied.
        surface_albedo_vis_dir / _vis_dif / _nir_dir / _nir_dif: the per-band
            direct-beam / diffuse surface albedo quartet (jax-gcm#959),
            e.g. the open-water Fresnel direct albedo vs. its diffuse
            albedo (``jcm.physics.surface.echam.albedo.ocean_albedo``).
            Mapped to jax-rrtmgp 0.5.0's per-SW-band ``sfc_alb_dir``/
            ``sfc_alb_dif`` by wavelength (:func:`_sw_band_is_nir_mask`:
            bands below 0.7 um take the visible value, at or above it the
            near-infrared one, ECHAM's ``mo_surface`` split). ``None``
            (the default, every call site predating #959) falls back to
            the BLENDED BROADBAND scalar (``0.46*vis + 0.54*nir``) in all
            four slots -- not the raw ``vis``/``nir`` pair, which would
            give an unintended per-band split whenever ``vis != nir`` --
            reproducing today's single-albedo behaviour exactly, which is
            also the #959 regression pin (bit-identical fluxes whether
            ``vis == nir`` or not, as long as no quartet is passed).
        cloud_fraction_raw: the cover BEFORE ECHAM's condensate mask was
            applied to it (``cloud_fraction`` is the masked cover; see
            ``cloud_data.condensate_masked_cover``). Used only for the
            DERIVATIVE of the in-cloud condensate and the McICA cover with
            respect to condensate in a covered-but-empty cell (#973) — the
            forward computation is unaffected either way. ``None`` (the
            default, every call site predating #973) selects the PLAIN
            (zero-derivative-at-the-mask) functions outright, rather than
            substituting ``cloud_fraction`` for it: the ``_with_mask_gradient``
            surrogates divide by ``max(raw_cloud_fraction, eps)`` ungated, so
            passing the (zero, at a masked cell) masked value AS the raw one
            would not reproduce the plain functions' hard zero -- it would
            divide by ``eps`` instead, a large SPURIOUS derivative. Omitting
            the argument avoids that trap by skipping the surrogate
            entirely.
        solve_geometry: True when called by the radiation TERM, which stores
            the shortwave as transmissivities and re-applies the real sun
            every step (:func:`jcm.physics.radiation.apply_insolation`): the
            zenith is then ECHAM's solve zenith, curvature-corrected and
            floored at 0.1 (:func:`~jcm.physics.radiation.echam_solve_cos_zenith`),
            so night columns carry a finite transmissivity. False (default)
            keeps the geometric zenith, with night columns at zero flux, for a
            standalone call that reports the physical flux of ``solar``.
            Static.
        lw_solver: the library's longwave transport, ``"two_stream"`` (the
            default) or ``"noscat"`` (RTE's absorption-only solver; see
            :class:`RRTMGPRadiation`). Static: it selects the traced program.
        gas_optics_mode / gpt_chunk / use_scan: jax-rrtmgp's gas-optics
            placement, g-points per spectral-loop iteration and scanned
            vertical recurrences (see :class:`RRTMGPRadiation`). Static; they
            change the compiled program, not the physics.
        aerosol_free: also solve the aerosol-free twin of every problem (the
            all-sky one, and the clear-sky one under ``compute_cre``) inside
            the same library call and publish their TOA fluxes as
            ``toa_{sw,lw}_up_noa`` / ``toa_{sw,lw}_up_clear_noa`` (the
            AeroCom ``*noa`` diagnostics, jax-gcm#583). Static. The twins
            are the same gas optics, Planck sources and McICA cloud draw
            with no aerosol optics mixed in; the slots are zero when False.

    """
    if r_eff_liq_um is None or r_eff_ice_um is None:
        raise TypeError(
            "radiation_scheme_rrtmgp needs r_eff_liq_um and r_eff_ice_um: "
            "form them from the state with "
            "jcm.physics.radiation.cloud_optics.radiation_effective_radii "
            "(there is no fallback radius)."
        )

    # Solar geometry via jax_solar. `solar` is a `jcm.forcing.SolarGeometry`
    # precomputed by the Model; the radiation scheme stays date-free.
    orbital_time = OrbitalTime(
        orbital_phase=solar.orbital_phase,
        synodic_phase=solar.synodic_phase,
    )
    # ``irrad`` must be the NORMAL-INCIDENCE (distance-corrected) solar
    # irradiance: jax-rrtmgp applies the cosine factor itself in the
    # direct-beam boundary condition (flux_down_direct_bc = irrad · µ0).
    # ``jax_solar.radiation_flux`` already includes ·µ0 (it returns flux on
    # a horizontal surface), so passing it here multiplied the cosine in
    # TWICE — TOA insolation ∝ µ0², a ~110 W/m² global-mean SW deficit
    # (hemispheric mean S0/6 instead of S0/4).
    direct_irradiance = direct_solar_irradiance(
        solar.orbital_phase, parameters.solar_constant
    )
    sin_altitude = get_solar_sin_altitude(orbital_time, longitude, latitude)
    cos_zenith = sin_altitude  # cos(zenith) = sin(altitude)
    if solve_geometry:
        cos_zenith = echam_solve_cos_zenith(cos_zenith)

    # In-cloud condensate (grid-mean / cf) is what each cloudy
    # sub-column sees; the binary McICA mask then re-imposes a
    # cloud-or-clear partitioning per g-point. ``in_cloud_path`` already
    # zeros the (essentially) clear cells (cf <= 2*eps; ECHAM mo_psrad).
    #
    # This is the PHYSICAL in-cloud condensate: the effective radii the caller
    # passes were formed from exactly this quantity (``in_cloud_condensate``
    # is shared with ``radiation_effective_radii``), and it is the condensate
    # ``q_c`` used in the vapour-VMR maths, so the sub-grid inhomogeneity
    # factor must NOT be baked in here -- that would shrink the inferred
    # crystal and partly undo the reduction (#678). The inhomogeneity factor
    # (ECHAM ``mo_cloud_optics.f90``: ``ztau = ztol*zinhoml + ztoi*zinhomi``)
    # is passed to jax-rrtmgp as ``cloud_tau_scale_liq``/``_ice`` alongside
    # the UNSCALED per-gpoint paths (``in_cloud_{lwp,ipath}_lib`` below, the
    # ``lib_in`` dict further down) rather than baked into those paths here,
    # so the library weights ssa/asymmetry by the unscaled per-phase τ as
    # ECHAM does (#958).
    #
    # Only the NaN guard (``_MAX_IN_CLOUD_CONDENSATE``) is applied: a *thin*
    # but resolved cloud (cf ~ 0.01-0.05) carrying large grid-mean condensate
    # yields a huge in-cloud water (grid_mean / cf) whose extreme optical depth
    # NaNs the two-stream solver. The cap = 10 g/kg is the high end of realistic
    # in-cloud water, so genuine clouds are untouched and only the pathological
    # inflation is clipped. It is a one-sided guard, NOT an inhomogeneity
    # scaling -- measured on T63L47 it binds in ~0.003% of cloudy cells (#678).
    # ``_with_mask_gradient``: forward value identical to the plain
    # ``in_cloud_condensate``/``effective_cloud_fraction`` (ECHAM's exact
    # condensate mask); derivative is the one-sided "if a trace of
    # condensate appeared it would radiate at the RAW diagnosed cover"
    # sensitivity, using ``cloud_fraction_raw`` (#973). ``cloud_fraction_raw
    # is None`` is a Python-level (trace-time) choice between the two
    # function pairs, not a value substitution -- see the argument's
    # docstring for why a substitution would be wrong.
    if cloud_fraction_raw is None:
        cloud_water_in_cloud = in_cloud_condensate(
            cloud_water, cloud_fraction, eps=parameters.cld_frac_min)
        cloud_ice_in_cloud = in_cloud_condensate(
            cloud_ice, cloud_fraction, eps=parameters.cld_frac_min)
    else:
        cloud_water_in_cloud = in_cloud_condensate_with_mask_gradient(
            cloud_water, cloud_fraction, cloud_fraction_raw,
            eps=parameters.cld_frac_min)
        cloud_ice_in_cloud = in_cloud_condensate_with_mask_gradient(
            cloud_ice, cloud_fraction, cloud_fraction_raw,
            eps=parameters.cld_frac_min)

    # The clear-cell threshold ``in_cloud_path`` uses to zero the condensate
    # (cf <= 2*cld_frac_min) must also gate the McICA sampler and the cover
    # diagnostic below: a cell whose in-cloud condensate was zeroed is
    # optically empty, so it must not be reported as cover nor bridge
    # maximum-random overlap through an empty layer (ECHAM ties condensate and
    # the icldlyr cloud flag together on the same test; see
    # ``effective_cloud_fraction``).
    if cloud_fraction_raw is None:
        cloud_fraction_rad = effective_cloud_fraction(
            cloud_fraction, eps=parameters.cld_frac_min,
        )
    else:
        cloud_fraction_rad = effective_cloud_fraction_with_mask_gradient(
            cloud_fraction, cloud_fraction_raw, eps=parameters.cld_frac_min,
        )

    icon_state = prepare_radiation_state(
        temperature=temperature,
        specific_humidity=specific_humidity,
        pressure_levels=pressure_levels,
        pressure_interfaces=pressure_interfaces,
        layer_thickness=layer_thickness,
        air_density=air_density,
        cloud_water=cloud_water_in_cloud,
        cloud_ice=cloud_ice_in_cloud,
        cloud_fraction=cloud_fraction_rad,
        cos_zenith=cos_zenith,
        ozone_vmr=ozone_vmr,
    )

    # Stochastic sub-column generation (LW / SW use separate keys
    # because their g-point counts and resulting masks differ).
    rrtmgp_instance = _ensure_rrtmgp()
    n_gpt_lw = rrtmgp_instance.optics_lib.n_gpt_lw
    n_gpt_sw = rrtmgp_instance.optics_lib.n_gpt_sw

    # Frozen-step option for calibration: with mcica_freeze_step != 0
    # the mask key stops depending on the model step (see
    # RadiationParameters.mcica_freeze_step).
    model_step_eff = jnp.where(
        parameters.mcica_freeze_step != 0.0,
        jnp.zeros_like(model_step),
        model_step,
    )
    col_key = column_key(
        jax.random.PRNGKey(base_seed),
        model_step=model_step_eff, column_index=column_index,
    )
    key_lw, key_sw = jax.random.split(col_key)
    overlap_str = cloud_overlap_name(int(parameters.cloud_overlap))
    # The decorrelation length stays an array: the sampler only uses it in
    # ``exp(-dz / L)``, and a Python ``float()`` here would make every
    # derivative with respect to the radiation parameters raise
    # (ConcretizationTypeError) instead of returning one. Its own derivative
    # here is zero — it reaches the fluxes only through the McICA draw's
    # ``y < alpha`` comparison — so it traces rather than calibrates; the
    # emulator's analytic expected cover does carry a derivative. The overlap
    # rule is an integer code that selects a code path, read as a Python int.
    decorrelation_km = parameters.cloud_decorrelation_km

    masks_lw = generate_subcolumns(
        cloud_fraction_rad, layer_thickness,
        n_subcols=n_gpt_lw, overlap=overlap_str,
        decorrelation_km=decorrelation_km, key=key_lw,
    )    # [n_gpt_lw, nlev], TOA-first
    masks_sw = generate_subcolumns(
        cloud_fraction_rad, layer_thickness,
        n_subcols=n_gpt_sw, overlap=overlap_str,
        decorrelation_km=decorrelation_km, key=key_sw,
    )    # [n_gpt_sw, nlev], TOA-first

    # Fraction of sub-columns (LW+SW draws pooled) with any cloudy layer.
    total_cloud_cover = (
        jnp.sum(jnp.any(masks_lw, axis=1)) + jnp.sum(jnp.any(masks_sw, axis=1))
    ) / (n_gpt_lw + n_gpt_sw)

    # Detection-thresholded cover of the SAME sub-columns: the fraction whose
    # column cloud optical depth at 550 nm exceeds ``tau_threshold``. Built
    # from the library's own cloud-optics lookup on the solve's in-cloud paths
    # and radii (one lookup per layer, not per g-point), so it adds no solver
    # work and feeds nothing back into the fluxes.
    tau_layer = _visible_cloud_optical_depth(
        rrtmgp_instance, r_eff_liq_um, r_eff_ice_um,
        resolvable_path(icon_state.cloud_water_path),
        resolvable_path(icon_state.cloud_ice_path),
    )
    total_cloud_cover_tau = optically_thick_cover(
        jnp.concatenate([masks_lw, masks_sw], axis=0), tau_layer,
        parameters.tau_threshold,
    )

    # Per-gpoint cloud paths in surface-first convention (the library's
    # internal expectation, see the flip in ``prepare_rrtmgp_data``).
    needs_reversal = _reverse_if_needed(icon_state.pressure)
    flip_per_gpt = lambda a: a[:, ::-1]  # noqa: E731
    identity = lambda a: a  # noqa: E731

    masks_lw_lib = lax.cond(
        needs_reversal, flip_per_gpt, identity, masks_lw,
    )
    masks_sw_lib = lax.cond(
        needs_reversal, flip_per_gpt, identity, masks_sw,
    )
    # Per-gpoint condensate paths carry the cloud optical depth (τ ∝ path at the
    # effective radius formed from the PHYSICAL in-cloud condensate). ECHAM's
    # sub-grid inhomogeneity factors scale the per-PHASE optical depth
    # (``mo_cloud_optics.f90``: ``ztau = ztol*zinhoml + ztoi*zinhomi``,
    # ``l_variable_inhoml = .FALSE.``) and then weight the combined ssa/asymmetry
    # by the UNSCALED ``ztol``/``ztoi``. jax-rrtmgp 0.5.0 exposes exactly that:
    # ``cloud_tau_scale_liq``/``_ice`` on ``compute_heating_rate`` (passed below),
    # applied after its own table lookup with ssa/asymmetry weighted by the
    # unscaled per-phase τ. So the paths handed to the library here are the
    # PHYSICAL (unscaled) per-phase paths -- scaling them ourselves, as a
    # pre-#958 version of this function did, would hand the library an
    # already-scaled τ that it would then weight ssa/asymmetry by directly,
    # recreating the same bug these two factors differ (shallow-convective
    # ``ktype == 4`` columns) that passing the factors separately fixes. The
    # liquid factor follows the column's convective type (``zinhoml`` 1/2/3,
    # :func:`liquid_inhomogeneity`); the ice factor is ``zinhomi``. Both are
    # per-COLUMN scalars (not per-level), so no orientation flip or halo
    # padding applies to them -- only the per-level paths below need it.
    zinhoml = liquid_inhomogeneity(convection_type, parameters)
    zinhomi = parameters.cloud_inhomogeneity_ice
    # The floor applies to the PHYSICAL (pre-scaling) path the library
    # receives: #958 moved the ECHAM inhomogeneity scaling from here into the
    # library's own ``cloud_tau_scale_{liq,ice}`` arguments, so this floor no
    # longer sees the scaled path. zinhoml/zinhomi are O(0.4-0.85) (never
    # below 0.4), so the floor's effective threshold on the SCALED path moves
    # by under a factor of ~2.5x either way -- far inside the "~9 orders of
    # magnitude of margin" the floor already has (see
    # ``mcica.NEGLIGIBLE_CLOUD_PATH_KG_M2``), so no recalibration is needed.
    in_cloud_lwp_lib = resolvable_path(lax.cond(
        needs_reversal, lambda a: a[::-1], identity,
        icon_state.cloud_water_path,
    ))
    in_cloud_ipath_lib = resolvable_path(lax.cond(
        needs_reversal, lambda a: a[::-1], identity,
        icon_state.cloud_ice_path,
    ))

    # Per-g-point path = mask * in-cloud path, as a plain product. A
    # surrogate on this product (making a covered-but-empty cell's
    # contribution carry a non-vanishing derivative, matching
    # ``in_cloud_condensate_with_mask_gradient`` above) was tried and
    # measured NOT to reach the flux: jax-rrtmgp 0.5.0's own cloud optics
    # (``rrtmgp.optics.cloud_optics``) multiplies this path by
    # ``smooth_ops.smooth_gate(path, 0, 2*EPSILON)``, a C1 smoothstep whose
    # VALUE AND FIRST DERIVATIVE are both exactly 0 at ``path = 0`` (by
    # construction, so the gate has no slope discontinuity at either end of
    # its ramp). ``d(path * gate(path))/dpath|_{path=0} = gate(0) + 0 =
    # 0``, for ANY tangent on ``path`` -- confirmed empirically: feeding this
    # exact function a non-vanishing tangent here still measures a zero
    # ``jax.grad`` of the flux, while the SAME column one ULP off the
    # degenerate point already has a large finite gradient. Closing this
    # needs jax-rrtmgp's gate itself to carry a one-sided slope at its
    # lower edge, which is outside jcm's RRTMGP backend; see jax-gcm#1093
    # (filed from #973) for the measurement and the upstream ask.
    nlev = icon_state.temperature.shape[0]
    halo = 1
    cpl_lw_4d = _to_4d_per_gpoint(
        masks_lw_lib * in_cloud_lwp_lib[jnp.newaxis, :], nlev, halo,
    )
    cpi_lw_4d = _to_4d_per_gpoint(
        masks_lw_lib * in_cloud_ipath_lib[jnp.newaxis, :], nlev, halo,
    )
    cpl_sw_4d = _to_4d_per_gpoint(
        masks_sw_lib * in_cloud_lwp_lib[jnp.newaxis, :], nlev, halo,
    )
    cpi_sw_4d = _to_4d_per_gpoint(
        masks_sw_lib * in_cloud_ipath_lib[jnp.newaxis, :], nlev, halo,
    )

    rrtmgp_input = prepare_rrtmgp_data(
        icon_state, layer_thickness, surface_temperature,
        r_eff_liq_um=r_eff_liq_um, r_eff_ice_um=r_eff_ice_um,
    )
    # The broadcast q_liq / q_ice are shadowed by the per-gpoint
    # arrays inside the g-point loop, so set them to zero. The clear-
    # sky branch (no per-gpoint args, just q_liq=0/q_ice=0) gives the
    # all-clear fluxes used for CRE.
    #
    # q_t must drop the condensate along with q_c: the library derives the
    # water-vapour VMR as (q_t − q_c)/(1 − q_t), so zeroing q_c while q_t
    # keeps ``vapor + in-cloud condensate`` makes gas optics absorb on the
    # condensate as if it were vapour — in every g-point (the cloud is
    # already represented by the per-gpoint McICA paths) and, worse, in the
    # clear-sky CRE call. Vapour-only q_t leaves the condensate's radiative
    # effect entirely to the cloud-optics paths.
    zero_3d = jnp.zeros_like(rrtmgp_input["q_liq"])
    rrtmgp_input["q_t"] = rrtmgp_input["q_t"] - rrtmgp_input["q_c"]
    rrtmgp_input["q_liq"] = zero_3d
    rrtmgp_input["q_ice"] = zero_3d
    rrtmgp_input["q_c"] = zero_3d

    # Per-cell gas concentrations (#483 + jax-rrtmgp PR #4). The library
    # merges this dict over the sounding-based defaults before calling
    # gas optics; ``h2o`` is always overridden internally from ``q_t``.
    # Each profile is shaped (1, 1, nz+2*halo) to match the rest of
    # rrtmgp_input.
    #
    # ORIENTATION: the library frame is surface-first (z index 0 = bottom;
    # see the flips in ``prepare_rrtmgp_data``), while jcm physics columns
    # are TOA-first. Every per-level profile handed to the library below
    # (gas VMRs and per-band aerosol) must flip under the SAME
    # ``needs_reversal`` as temperature/pressure/clouds. These two groups
    # previously skipped the flip: the chemistry ozone profile entered gas
    # optics upside down, and the per-band aerosol landed with its
    # surface-concentrated tau at the model top — the resulting spurious
    # top-level LW cooling from JAM's dust/BC LW bands grew a 2-grid
    # oscillation at 1 Pa that NaN'd coupled JAM runs by day ~10 (and the
    # same inversion put MACv2-SP's SW tau at the top of every RRTMGP run).
    flip_profile = lambda a: a[::-1]  # noqa: E731
    flip_per_band = lambda a: a[:, ::-1]  # noqa: E731
    identity_fn = lambda a: a  # noqa: E731

    def _oriented(profile_1d: jnp.ndarray) -> jnp.ndarray:
        """TOA-first (nlev,) profile → library surface-first orientation."""
        return lax.cond(needs_reversal, flip_profile, identity_fn, profile_1d)

    def _oriented_per_band(arr_2d: jnp.ndarray) -> jnp.ndarray:
        """TOA-first (n_bnd, nlev) → library surface-first orientation."""
        return lax.cond(needs_reversal, flip_per_band, identity_fn, arr_2d)

    halo = 1
    nlev = icon_state.temperature.shape[0]
    vmr_fields: dict[str, jnp.ndarray] = {}
    if ozone_vmr is not None:
        # ``ozone_vmr`` arrives as a (nlev,) TOA-first profile in mole
        # fraction; reorient before halo-padding.
        vmr_fields["o3"] = _to_3d_with_filled_halo(
            _oriented(ozone_vmr), nlev, halo,
        )
    if co2_vmr is not None:
        vmr_fields["co2"] = _to_3d_with_filled_halo(
            _oriented(jnp.broadcast_to(co2_vmr, (nlev,))), nlev, halo,
        )
    if ch4_vmr is not None:
        # CH4 is a real profile (methane-oxidation chemistry), not a
        # scalar — it needs the reorientation too.
        vmr_fields["ch4"] = _to_3d_with_filled_halo(
            _oriented(jnp.broadcast_to(ch4_vmr, (nlev,))), nlev, halo,
        )
    if n2o_vmr is not None:
        # Prescribed from ``forcing.n2o_vmr``; overrides RRTMGP's
        # ``vmr_global_means.json`` fallback for N2O.
        vmr_fields["n2o"] = _to_3d_with_filled_halo(
            _oriented(jnp.broadcast_to(n2o_vmr, (nlev,))), nlev, halo,
        )

    # Per-SW-band aerosol optics (Stevens 2017 wavelength scaling, jax-
    # rrtmgp PR #4). Each per-band field arrives as (n_bnd_sw, nlev)
    # from the column-vmap; reshape to (n_bnd_sw, 1, 1, nlev+2*halo)
    # for ``compute_heating_rate``. The longwave bundle follows below; the
    # plumes themselves have no longwave optics
    # (``mo_bc_aeropt_splumes.f90``).
    def _to_4d_per_band(arr_2d: jnp.ndarray) -> jnp.ndarray:
        """TOA-first (n_bnd, nlev) → (n_bnd, 1, 1, nlev+2*halo), library frame.

        Reorients to the library's surface-first z axis first, then
        edge-fills the halos (halo 0 = below-surface copy of the surface
        layer, halo -1 = above-top copy of the top layer).
        """
        arr_2d = _oriented_per_band(arr_2d)
        n_bnd = arr_2d.shape[0]
        out = jnp.zeros((n_bnd, 1, 1, nlev + 2 * halo), dtype=arr_2d.dtype)
        out = out.at[:, 0, 0, halo:halo + nlev].set(arr_2d)
        out = out.at[:, 0, 0, 0].set(arr_2d[:, 0])
        out = out.at[:, 0, 0, -1].set(arr_2d[:, -1])
        return out

    aerosol_optics_sw: Optional[dict[str, jnp.ndarray]] = None
    if hasattr(aerosol_data, "aod_sw_per_band"):
        aerosol_optics_sw = {
            "optical_depth":   _to_4d_per_band(aerosol_data.aod_sw_per_band),
            "ssa":             _to_4d_per_band(aerosol_data.ssa_sw_per_band),
            "asymmetry_factor": _to_4d_per_band(aerosol_data.asy_sw_per_band),
        }

    # Per-LW-band aerosol optics: the JAM online-aerosol optics term (#495)
    # or the MACv2 natural background's coarse-mode absorption. The slot
    # carries the radiation's longwave bands whenever it has any, so the
    # bundle is passed (holding zeros for the plumes alone) and is ``None``
    # only for a host with no longwave bands.
    aerosol_optics_lw: Optional[dict[str, jnp.ndarray]] = None
    if (hasattr(aerosol_data, "aod_lw_per_band")
            and aerosol_data.aod_lw_per_band.shape[0] > 0):
        aerosol_optics_lw = {
            "optical_depth":   _to_4d_per_band(aerosol_data.aod_lw_per_band),
            "ssa":             _to_4d_per_band(aerosol_data.ssa_lw_per_band),
            "asymmetry_factor": _to_4d_per_band(aerosol_data.asy_lw_per_band),
        }

    # Night columns are handled by the zenith clip (µ0 = 0 zeroes the direct
    # beam); the irradiance itself is strictly positive by construction.
    zenith_angle = _solar_zenith_angle(cos_zenith)
    irrad_val = direct_irradiance

    # Per-column surface boundary condition (jax-rrtmgp >= 0.2.1 hook —
    # previously the hardcoded AtmosphericStateCfg scalars 0.07/0.98 were
    # used for every column, severing the ice-albedo feedback and leaving
    # the column solve inconsistent with the surface scheme's absorbed
    # SW·(1−albedo_tile)). ``sfc_alb_broadband`` blends the surface scheme's
    # vis/nir pair with the ~0.46/0.54 split of the TOA solar spectrum about
    # 0.7 um; it is kept and passed as ``sfc_alb``, the library's broadband
    # fallback for a call that supplies no per-band albedo.
    #
    # jax-rrtmgp 0.5.0 also takes per-band direct and diffuse albedos
    # (``sfc_alb_dir``/``sfc_alb_dif``, jax-gcm#959): every band below
    # 0.7 um takes the visible value, every band at or above it the
    # near-infrared one (ECHAM's ``mo_surface`` split), read off
    # jax-rrtmgp's own SW band table rather than a hardcoded band count
    # (:func:`_sw_band_is_nir_mask`). The direct-beam and diffuse arrays
    # differ only over open water, whose Fresnel direct albedo is not its
    # diffuse albedo (``jcm.physics.surface.echam.albedo.ocean_albedo``);
    # land and sea ice repeat the same value in both. Absent inputs (every
    # call site predating #959) fall back to the BROADBAND BLEND
    # (``sfc_alb_broadband``) in all four slots -- not the raw vis/nir pair.
    # Falling back to raw vis/nir and then running them through the SAME
    # per-band split as a real quartet would give every band below 0.7 um
    # the visible value and every band at/above it the near-infrared one,
    # which is a per-band albedo an existing caller with vis != nir never
    # asked for and never saw before #959 (caught by Codex review: the
    # regression tests only exercised vis == nir, which hid this because
    # broadband == vis == nir there). Seeding every omitted slot from the
    # SAME blended scalar instead makes the per-band split below collapse
    # back to one uniform value across every band, for both beams --
    # exactly today's single-albedo behaviour, verified bit-identical to
    # the plain ``sfc_alb``-only call by
    # ``TestRRTMGPPerBandSurfaceAlbedo::test_vis_equal_nir_and_dir_equal_dif_matches_broadband_bit_for_bit``.
    sfc_alb_broadband = 0.46 * surface_albedo_vis + 0.54 * surface_albedo_nir
    if surface_albedo_vis_dir is None:
        surface_albedo_vis_dir = sfc_alb_broadband
    if surface_albedo_vis_dif is None:
        surface_albedo_vis_dif = sfc_alb_broadband
    if surface_albedo_nir_dir is None:
        surface_albedo_nir_dir = sfc_alb_broadband
    if surface_albedo_nir_dif is None:
        surface_albedo_nir_dif = sfc_alb_broadband
    nir_mask = _sw_band_is_nir_mask(rrtmgp_instance)
    sfc_alb_dir = _per_band_surface_albedo(
        surface_albedo_vis_dir, surface_albedo_nir_dir, nir_mask)
    sfc_alb_dif = _per_band_surface_albedo(
        surface_albedo_vis_dif, surface_albedo_nir_dif, nir_mask)

    # The library call is float32 end-to-end regardless of the host's x64
    # state, in two coordinated steps (either alone is insufficient — the
    # first two derecho pySES JAM smoke runs failed on each half separately):
    #
    # 1. Every floating leaf crossing the library boundary is cast to
    #    float32. On ``jax_enable_x64`` hosts (pySES CAM-SE, MAM4-JAX)
    #    float64 leaks into *some* of these upstream (hybrid pressure
    #    tables, solar-geometry scalars), and one mixed-dtype leaf is a
    #    trace-time TypeError inside the library's gas-optics ``lax.cond``
    #    branches.
    # 2. The call itself runs under a scoped ``jax.enable_x64(False)``
    #    context so the library's own dtype-less internals (``jnp.float_``
    #    gas tables in ``get_vmr``, dtype-less literals) also come out
    #    float32 instead of float64.
    #
    # Together they reproduce exactly the float32 radiation the scheme is
    # validated with on non-x64 hosts, without touching the host's global
    # flag (upstream issue class: runs/UPSTREAM_ISSUE_jax-rrtmgp.md).
    def _f32_leaves(tree):
        return jax.tree_util.tree_map(
            lambda x: (x.astype(jnp.float32)
                       if isinstance(x, jnp.ndarray)
                       and jnp.issubdtype(x.dtype, jnp.floating) else x),
            tree,
        )

    lib_in = _f32_leaves(dict(
        zenith=zenith_angle, irrad=irrad_val,
        sfc_alb=sfc_alb_broadband, sfc_emis=surface_emissivity,
        sfc_alb_dir=sfc_alb_dir, sfc_alb_dif=sfc_alb_dif,
        cloud_path_liq_lw_per_gpt=cpl_lw_4d,
        cloud_path_ice_lw_per_gpt=cpi_lw_4d,
        cloud_path_liq_sw_per_gpt=cpl_sw_4d,
        cloud_path_ice_sw_per_gpt=cpi_sw_4d,
        vmr_fields=vmr_fields or None,
        aerosol_optics_sw=aerosol_optics_sw,
        aerosol_optics_lw=aerosol_optics_lw,
        # ECHAM's sub-grid inhomogeneity factors (#958): passed to the
        # library instead of pre-scaling the paths above, so it weights
        # ssa/asymmetry by the UNSCALED per-phase τ (``zinhoml``/``zinhomi``
        # are per-column scalars; see the comment above ``in_cloud_lwp_lib``).
        cloud_tau_scale_liq=zinhoml,
        cloud_tau_scale_ice=zinhomi,
        **rrtmgp_input,
    ))
    # ``compute_cre`` is a Python bool, so whether the library is asked for the
    # clear-sky fluxes is decided at trace time.
    # ``aerosol_free`` likewise: it asks the same call for the aerosol-free
    # twin of every problem it solves (the AeroCom ``*noa`` fluxes, jax-gcm#583).
    with jax.enable_x64(False):
        rrtmgp_output = rrtmgp_instance.compute_heating_rate(
            **lib_in, clear_sky_fluxes=compute_cre, lw_solver=lw_solver,
            gas_optics_mode=gas_optics_mode, gpt_chunk=gpt_chunk,
            use_scan=use_scan, aerosol_free_fluxes=aerosol_free,
        )

    # Aerosol-free (``*noa``) TOA fluxes: the all-sky and clear-sky problems
    # solved once more with no aerosol optics mixed in, inside the same
    # g-point loop (shared gas optics, Planck sources and cloud mix-in; only
    # the cell properties and the transport are repeated). The cloud field is
    # the same McICA draw by construction, so the difference to the fluxes
    # with aerosol is the instantaneous aerosol radiative effect (the ERFari
    # numerator), not an aerosol-cloud response. The clear-sky pair exists
    # only with ``compute_cre``; the slots are zero otherwise, as the
    # clear-sky fluxes themselves are.
    toa_sw_up_all = rrtmgp_output["toa_sw_flux_outgoing_2d_xy"][0, 0]
    if aerosol_free:
        toa_sw_up_noa = rrtmgp_output[
            "toa_sw_flux_outgoing_aerosolfree_2d_xy"][0, 0]
        toa_lw_up_noa = rrtmgp_output[
            "toa_lw_flux_outgoing_aerosolfree_2d_xy"][0, 0]
    else:
        toa_sw_up_noa = toa_lw_up_noa = jnp.zeros_like(toa_sw_up_all)
    if aerosol_free and compute_cre:
        toa_sw_up_clear_noa = rrtmgp_output[
            "toa_sw_flux_outgoing_aerosolfree_clearsky_2d_xy"][0, 0]
        toa_lw_up_clear_noa = rrtmgp_output[
            "toa_lw_flux_outgoing_aerosolfree_clearsky_2d_xy"][0, 0]
    else:
        toa_sw_up_clear_noa = toa_lw_up_clear_noa = jnp.zeros_like(
            toa_sw_up_all)

    # Optional clear-sky fluxes for the cloud radiative effect: the cloud-free
    # atmosphere, solved by the library inside the all-sky g-point loop so the
    # gas optics are computed once.
    # Aerosols are intentionally included on the clear-sky branch — CMIP
    # convention is that "clear-sky" means cloud-free, aerosols included — and
    # the clear-sky solve sees the same inputs minus the cloud condensate.
    if compute_cre:
        toa_sw_up_clear = (
            rrtmgp_output["toa_sw_flux_outgoing_clearsky_2d_xy"][0, 0]
        )
        toa_lw_up_clear = (
            rrtmgp_output["toa_lw_flux_outgoing_clearsky_2d_xy"][0, 0]
        )
        # Same g-point sum and vertical flip as the all-sky profiles, so
        # the clear-sky and all-sky interfaces line up element-wise.
        (sw_flux_up_clear, sw_flux_down_clear,
         lw_flux_up_clear, lw_flux_down_clear) = _flux_profiles(
            rrtmgp_output, _reverse_if_needed(icon_state.pressure),
            sky="clearsky_",
        )
    else:
        toa_sw_up_clear = jnp.zeros_like(
            rrtmgp_output["toa_sw_flux_outgoing_2d_xy"][0, 0],
        )
        toa_lw_up_clear = jnp.zeros_like(
            rrtmgp_output["toa_lw_flux_outgoing_2d_xy"][0, 0],
        )
        # (nlev+1,) zeros in the library's own dtype: one g-point slice of
        # the all-sky output has the shape and dtype of a summed profile.
        sw_flux_up_clear = jnp.zeros_like(
            rrtmgp_output["sw_flux_up_full"][0, 0, :],
        )
        sw_flux_down_clear = jnp.zeros_like(sw_flux_up_clear)
        lw_flux_up_clear = jnp.zeros_like(
            rrtmgp_output["lw_flux_up_full"][0, 0, :],
        )
        lw_flux_down_clear = jnp.zeros_like(lw_flux_up_clear)

    tendencies, diagnostics = prepare_icon_data(
        rrtmgp_output, icon_state,
        surface_albedo_vis, surface_albedo_nir, surface_emissivity,
        surface_albedo_vis_dir, surface_albedo_vis_dif,
        surface_albedo_nir_dir, surface_albedo_nir_dif,
    )
    diagnostics = diagnostics.copy(
        toa_sw_up_clear=toa_sw_up_clear,
        toa_lw_up_clear=toa_lw_up_clear,
        toa_sw_up_noa=toa_sw_up_noa,
        toa_lw_up_noa=toa_lw_up_noa,
        toa_sw_up_clear_noa=toa_sw_up_clear_noa,
        toa_lw_up_clear_noa=toa_lw_up_clear_noa,
        sw_flux_up_clear=sw_flux_up_clear,
        sw_flux_down_clear=sw_flux_down_clear,
        lw_flux_up_clear=lw_flux_up_clear,
        lw_flux_down_clear=lw_flux_down_clear,
        total_cloud_cover=total_cloud_cover,
        total_cloud_cover_tau=total_cloud_cover_tau,
        # The radii THIS call actually used -- its own ``r_eff_liq_um``/
        # ``r_eff_ice_um`` arguments, TOA-first and never reoriented by
        # ``prepare_rrtmgp_data`` (that flip is local to that function; see
        # its docstring) -- so they line up with ``sw_heating``'s ICON
        # orientation without any further flip. ``prepare_icon_data``
        # itself cannot fill these (it never receives the radii), hence the
        # zero placeholder there; populating them here, as
        # ``radiation_scheme_emulated`` already does for its own call,
        # keeps every direct caller of this canonical, ICON-signature
        # function correct -- e.g. ``tools/radiation_emulator/
        # generate_training_data.py``, which calls it directly rather than
        # through ``RRTMGPRadiation`` (jax-gcm#1135 review finding: this
        # function returned zeros here even though the term wrapper's own
        # final ``RadiationData`` always overwrote them again downstream).
        r_eff_liq_at_solve=r_eff_liq_um,
        r_eff_ice_at_solve=r_eff_ice_um,
    )
    return tendencies, diagnostics


# ---------------------------------------------------------------------------
# Composable physics term wrapper
# ---------------------------------------------------------------------------

from typing import ClassVar  # noqa: E402

from flax import nnx  # noqa: E402

from jcm.forcing import ForcingData  # noqa: E402
from jcm.physics.physics_term import PhysicsTerm  # noqa: E402
from jcm.physics.radiation import (  # noqa: E402
    _CACHED_SW_FIELDS,
    SURFACE_OPTICS_KEY,
    cached_radiation_tendency,
    apply_insolation,
    current_cos_zenith,
    echam_solve_cos_zenith,
    solve_solar_geometry,
    sw_solve_to_transmissivity,
    hold_land_albedo,
    radiation_should_compute,
    surface_optics_bands_for_solve,
    surface_optics_for_solve,
)
from jcm.physics.resolution_defaults import check_defaults_grid  # noqa: E402
from jcm.physics_interface import PhysicsState, PhysicsTendency  # noqa: E402
from jcm.terrain import TerrainData  # noqa: E402


def _column_vector_rrtmgp(value: jnp.ndarray, ncols: int) -> jnp.ndarray:
    """Return a vmapped scalar diagnostic as one value per column."""
    return jnp.reshape(value, (ncols,))



def _col_minor_prep_impl(
    temperature,
    specific_humidity,
    pressure_levels,
    pressure_interfaces,
    layer_thickness,
    air_density,
    cloud_water,
    cloud_ice,
    cloud_fraction,
    surface_temperature,
    surface_albedo_vis,
    surface_albedo_nir,
    surface_emissivity,
    solar,
    latitude,
    longitude,
    parameters: RadiationParameters,
    aerosol_sw,
    aerosol_lw,
    column_index,
    model_step,
    ozone_vmr,
    co2_vmr,
    ch4_vmr,
    n2o_vmr,
    r_eff_liq_um,
    r_eff_ice_um,
    convection_type,
    cloud_fraction_raw,
    surface_albedo_vis_dir,
    surface_albedo_vis_dif,
    surface_albedo_nir_dir,
    surface_albedo_nir_dif,
    *,
    overlap_str: str,
    base_seed: int,
    solve_geometry: bool,
    skip_mcica: bool = False,
    sw_window_solar=None,
    sw_window_dt=None,
    sw_window_steps: int = 0,
):
    nlev, nc = temperature.shape
    halo = 1
    rrtmgp_instance = _ensure_rrtmgp()
    n_gpt_lw = rrtmgp_instance.optics_lib.n_gpt_lw
    n_gpt_sw = rrtmgp_instance.optics_lib.n_gpt_sw

    orbital_time = OrbitalTime(
        orbital_phase=solar.orbital_phase,
        synodic_phase=solar.synodic_phase,
    )
    direct_irradiance = direct_solar_irradiance(
        solar.orbital_phase, parameters.solar_constant,
    )
    cos_zenith = get_solar_sin_altitude(orbital_time, longitude, latitude)
    if solve_geometry:
        cos_zenith = echam_solve_cos_zenith(cos_zenith)

    if cloud_fraction_raw is None:
        cloud_water_in_cloud = in_cloud_condensate(
            cloud_water, cloud_fraction, eps=parameters.cld_frac_min,
        )
        cloud_ice_in_cloud = in_cloud_condensate(
            cloud_ice, cloud_fraction, eps=parameters.cld_frac_min,
        )
        cloud_fraction_rad = effective_cloud_fraction(
            cloud_fraction, eps=parameters.cld_frac_min,
        )
    else:
        cloud_water_in_cloud = in_cloud_condensate_with_mask_gradient(
            cloud_water, cloud_fraction, cloud_fraction_raw,
            eps=parameters.cld_frac_min,
        )
        cloud_ice_in_cloud = in_cloud_condensate_with_mask_gradient(
            cloud_ice, cloud_fraction, cloud_fraction_raw,
            eps=parameters.cld_frac_min,
        )
        cloud_fraction_rad = effective_cloud_fraction_with_mask_gradient(
            cloud_fraction, cloud_fraction_raw, eps=parameters.cld_frac_min,
        )

    q_clipped = jnp.clip(specific_humidity, 0.0, 0.99)
    cloud_water_path = (
        jnp.maximum(cloud_water_in_cloud, 0.0) * air_density * layer_thickness
    )
    cloud_ice_path = (
        jnp.maximum(cloud_ice_in_cloud, 0.0) * air_density * layer_thickness
    )

    # McICA seed contract: the scalar radiation step counter and the per-column
    # index drive the draw through ``mcica.column_key``, so every column gets its
    # own stream and a new one each radiation call. The counter lives on the
    # radiation carry slot and is advanced in ``__call__`` after the
    # compute-vs-cache cond. With ``mcica_freeze_step != 0`` (a calibration
    # option, see ``RadiationParameters.mcica_freeze_step``) the mask key stops
    # depending on the model step.
    model_step_eff = jnp.where(
        parameters.mcica_freeze_step != 0.0,
        jnp.zeros_like(model_step),
        model_step,
    )
    base_key = jax.random.PRNGKey(base_seed)
    col_keys = jax.vmap(
        lambda col_i: column_key(
            base_key, model_step=model_step_eff, column_index=col_i,
        )
    )(column_index)
    split_keys = jax.vmap(jax.random.split)(col_keys)
    keys_lw, keys_sw = split_keys[:, 0], split_keys[:, 1]

    decorrelation_km = parameters.cloud_decorrelation_km
    cover_dtype = cloud_fraction_rad.dtype
    tau_layer = _visible_cloud_optical_depth(
        rrtmgp_instance, r_eff_liq_um, r_eff_ice_um,
        resolvable_path(cloud_water_path),
        resolvable_path(cloud_ice_path),
    )
    needs_rev = pressure_levels[0, :] < pressure_levels[-1, :]

    def _orient_zc(arr: jnp.ndarray) -> jnp.ndarray:
        return jnp.where(needs_rev[jnp.newaxis, :], arr[::-1, :], arr)

    def _orient_zgc(arr: jnp.ndarray) -> jnp.ndarray:
        return jnp.where(
            needs_rev[jnp.newaxis, jnp.newaxis, :], arr[::-1, :, :], arr,
        )

    def _orient_bzc(arr: jnp.ndarray) -> jnp.ndarray:
        return jnp.where(
            needs_rev[jnp.newaxis, jnp.newaxis, :], arr[:, ::-1, :], arr,
        )

    def _zc_nan_halo(arr_2d: jnp.ndarray) -> jnp.ndarray:
        pad = jnp.full((halo, nc), jnp.nan, dtype=arr_2d.dtype)
        return jnp.concatenate([pad, arr_2d, pad], axis=0)

    def _zc_fill_halo(arr_2d: jnp.ndarray) -> jnp.ndarray:
        return jnp.concatenate([arr_2d[:1, :], arr_2d, arr_2d[-1:, :]], axis=0)

    def _zc_pressure_halo(
        p_2d: jnp.ndarray, dp_bot: jnp.ndarray, dp_top: jnp.ndarray,
    ) -> jnp.ndarray:
        bot = (p_2d[1, :] + 2.0 * dp_bot)[jnp.newaxis, :]
        top = jnp.maximum(
            p_2d[-2, :] - 2.0 * dp_top,
            1e-3 * p_2d[-1, :],
        )[jnp.newaxis, :]
        return jnp.concatenate([bot, p_2d, top], axis=0)

    # Boolean masks, ``(nlev, n_gpt, nc)`` and TOA-first: the library applies
    # them to the band-level cloud optics itself (``cloud_mask_*_per_gpt``), so
    # no per-g-point float condensate tensor is ever formed here. With
    # ``skip_mcica`` the masks are not drawn in this function: the Metal McICA
    # kernel draws them from the same keys, overlap and cloud fraction (handed
    # over in ``mcica_defer``) and returns the same cloud covers.
    if skip_mcica:
        w_lw = _default_key_words(keys_lw)
        w_sw = _default_key_words(keys_sw)
        assert w_lw is not None and w_sw is not None
        keys_u32 = jnp.stack([w_lw[0], w_lw[1], w_sw[0], w_sw[1]], axis=0)
        alpha_mcica = (
            _alpha_from_overlap(
                cloud_fraction_rad, layer_thickness, overlap_str, decorrelation_km,
            ).astype(jnp.float32)
            if overlap_str != "maximum_random"
            else None
        )
        mcica_defer = (
            cloud_fraction_rad.astype(jnp.float32),
            alpha_mcica,
            tau_layer.astype(jnp.float32),
            keys_u32,
        )
        masks_lw_lib = None
        masks_sw_lib = None
        total_cloud_cover = None
        total_cloud_cover_tau = None
    else:
        mcica_defer = None
        masks_lw = generate_subcolumns_batch(
            cloud_fraction_rad, layer_thickness,
            n_subcols=n_gpt_lw, overlap=overlap_str,
            decorrelation_km=decorrelation_km, keys=keys_lw,
        )
        masks_sw = generate_subcolumns_batch(
            cloud_fraction_rad, layer_thickness,
            n_subcols=n_gpt_sw, overlap=overlap_str,
            decorrelation_km=decorrelation_km, keys=keys_sw,
        )
        total_cloud_cover = (
            jnp.sum(jnp.any(masks_lw, axis=0).astype(cover_dtype), axis=0)
            + jnp.sum(jnp.any(masks_sw, axis=0).astype(cover_dtype), axis=0)
        ) / (n_gpt_lw + n_gpt_sw)
        tau_3d = tau_layer[:, jnp.newaxis, :]
        zero_tau = jnp.zeros((), dtype=tau_layer.dtype)
        col_tau_lw = jnp.sum(jnp.where(masks_lw, tau_3d, zero_tau), axis=0)
        col_tau_sw = jnp.sum(jnp.where(masks_sw, tau_3d, zero_tau), axis=0)
        total_cloud_cover_tau = (
            jnp.sum((col_tau_lw > parameters.tau_threshold).astype(tau_layer.dtype), axis=0)
            + jnp.sum((col_tau_sw > parameters.tau_threshold).astype(tau_layer.dtype), axis=0)
        ) / (n_gpt_lw + n_gpt_sw)
        masks_lw_lib = _orient_zgc(masks_lw)
        masks_sw_lib = _orient_zgc(masks_sw)

    zinhoml = liquid_inhomogeneity(convection_type, parameters)[jnp.newaxis, :]
    zinhomi = parameters.cloud_inhomogeneity_ice

    cwp_oriented = _orient_zc(cloud_water_path)
    cip_oriented = _orient_zc(cloud_ice_path)
    in_cloud_lwp_lib = resolvable_path(cwp_oriented)
    in_cloud_ipath_lib = resolvable_path(cip_oriented)

    cloud_lib_kwargs = dict(
        cloud_path_liq=in_cloud_lwp_lib,
        cloud_path_ice=in_cloud_ipath_lib,
        cloud_mask_lw_per_gpt=masks_lw_lib,
        cloud_mask_sw_per_gpt=masks_sw_lib,
    )

    rho_in = pressure_levels / (c.rd * temperature)
    dz_lib = _orient_zc(layer_thickness)
    rho_lib = _orient_zc(rho_in)
    temp_lib = _orient_zc(temperature)
    pres_lib = _orient_zc(pressure_levels)
    iface_lib = _orient_zc(pressure_interfaces)
    dp_bottom = iface_lib[0, :] - iface_lib[1, :]
    dp_top = iface_lib[-2, :] - iface_lib[-1, :]
    reff_liq_lib = _orient_zc(r_eff_liq_um) * 1e-6
    reff_ice_lib = _orient_zc(r_eff_ice_um) * 1e-6
    h2o_lib = _orient_zc(q_clipped)

    cloud_water_mixing = cwp_oriented / (rho_lib * dz_lib)
    cloud_ice_mixing = cip_oriented / (rho_lib * dz_lib)
    total_condensate = cloud_water_mixing + cloud_ice_mixing
    total_water = h2o_lib + total_condensate

    q_t_zc = _zc_fill_halo(total_water) - _zc_fill_halo(total_condensate)

    rrtmgp_input = {
        "q_t": q_t_zc,
        "cloud_r_eff_liq": reff_liq_lib,
        "cloud_r_eff_ice": reff_ice_lib,
        "temperature": _zc_nan_halo(temp_lib),
        "sfc_temperature": surface_temperature,
        "p_ref_zc": _zc_pressure_halo(pres_lib, dp_bottom, dp_top),
    }

    # The term always supplies all four gases as ``(nlev, nc)`` profiles.
    vmr_fields = {
        gas: _zc_fill_halo(_orient_zc(vmr))
        for gas, vmr in (("o3", ozone_vmr), ("co2", co2_vmr),
                         ("ch4", ch4_vmr), ("n2o", n2o_vmr))
    }

    aerosol_optics_sw: Optional[dict[str, jnp.ndarray]] = None
    if aerosol_sw is not None:
        aerosol_optics_sw = {
            k: _orient_bzc(v) for k, v in aerosol_sw.items()
        }

    aerosol_optics_lw: Optional[dict[str, jnp.ndarray]] = None
    if aerosol_lw is not None:
        aerosol_optics_lw = {
            k: _orient_bzc(v) for k, v in aerosol_lw.items()
        }

    zenith_1d = _solar_zenith_angle(cos_zenith)
    if (
        sw_window_steps > 0
        and sw_window_solar is not None
        and sw_window_dt is not None
    ):
        s_idx = jnp.arange(sw_window_steps, dtype=jnp.float32)[:, jnp.newaxis]
        dt_off = s_idx * jnp.asarray(sw_window_dt, jnp.float32)
        two_pi = jnp.float32(2.0 * np.pi)
        syn_w = (
            jnp.asarray(sw_window_solar.synodic_phase, jnp.float32)
            + two_pi * dt_off / jnp.float32(86400.0)
        )
        orb_w = (
            jnp.asarray(sw_window_solar.orbital_phase, jnp.float32)
            + two_pi * dt_off / jnp.float32(86400.0 * 365.25)
        )
        mu_w = get_solar_sin_altitude(
            OrbitalTime(orb_w, syn_w),
            jnp.asarray(longitude, jnp.float32)[jnp.newaxis, :],
            jnp.asarray(latitude, jnp.float32)[jnp.newaxis, :],
        )
        # A column whose sun stays below the horizon at every replay step of the
        # window has zero shortwave at each of them, so its solve is skipped by
        # presenting it as night (zenith = pi/2). Columns that see the sun at
        # any step keep their solve-time zenith.
        all_dark = jnp.max(mu_w, axis=0) <= jnp.float32(-1.0e-3)
        zenith_1d = jnp.where(all_dark, jnp.float32(0.5 * np.pi), zenith_1d)
    sfc_alb_broadband = 0.46 * surface_albedo_vis + 0.54 * surface_albedo_nir
    vis_dir = (
        sfc_alb_broadband if surface_albedo_vis_dir is None
        else surface_albedo_vis_dir
    )
    vis_dif = (
        sfc_alb_broadband if surface_albedo_vis_dif is None
        else surface_albedo_vis_dif
    )
    nir_dir = (
        sfc_alb_broadband if surface_albedo_nir_dir is None
        else surface_albedo_nir_dir
    )
    nir_dif = (
        sfc_alb_broadband if surface_albedo_nir_dif is None
        else surface_albedo_nir_dif
    )
    nir_mask = _sw_band_is_nir_mask(rrtmgp_instance)[:, jnp.newaxis]
    sfc_alb_dir = jnp.where(
        nir_mask, nir_dir[jnp.newaxis, :], vis_dir[jnp.newaxis, :],
    )
    sfc_alb_dif = jnp.where(
        nir_mask, nir_dif[jnp.newaxis, :], vis_dif[jnp.newaxis, :],
    )

    def _f32_leaves(tree):
        return jax.tree_util.tree_map(
            lambda x: (x.astype(jnp.float32)
                       if isinstance(x, jnp.ndarray)
                       and jnp.issubdtype(x.dtype, jnp.floating) else x),
            tree,
        )

    lib_in = _f32_leaves(dict(
        zenith=zenith_1d,
        irrad=direct_irradiance,
        sfc_alb=sfc_alb_broadband,
        sfc_emis=surface_emissivity,
        sfc_alb_dir=sfc_alb_dir,
        sfc_alb_dif=sfc_alb_dif,
        vmr_fields=vmr_fields,
        aerosol_optics_sw=aerosol_optics_sw,
        aerosol_optics_lw=aerosol_optics_lw,
        cloud_tau_scale_liq=zinhoml,
        cloud_tau_scale_ice=zinhomi,
        **cloud_lib_kwargs,
        **rrtmgp_input,
    ))
    if skip_mcica:
        return lib_in, needs_rev, cos_zenith, mcica_defer
    return lib_in, needs_rev, cos_zenith, total_cloud_cover, total_cloud_cover_tau


_col_minor_prep_jit = functools.partial(
    jax.jit,
    static_argnames=(
        "overlap_str",
        "base_seed",
        "solve_geometry",
        "skip_mcica",
        "sw_window_steps",
    ),
)(_col_minor_prep_impl)


def _col_minor_post_impl(
    rrtmgp_output,
    needs_rev,
    cos_zenith,
    surface_albedo_vis,
    surface_albedo_nir,
    surface_emissivity,
    surface_albedo_vis_dir,
    surface_albedo_vis_dif,
    surface_albedo_nir_dir,
    surface_albedo_nir_dif,
    total_cloud_cover,
    total_cloud_cover_tau,
    r_eff_liq_um,
    r_eff_ice_um,
    *,
    nlev: int,
    nc: int,
    compute_cre: bool,
    aerosol_free: bool,
):
    halo = 1

    def _orient_zc(arr: jnp.ndarray) -> jnp.ndarray:
        return jnp.where(needs_rev[jnp.newaxis, :], arr[::-1, :], arr)

    def _zc_flux_profiles(sky: str = ""):
        return tuple(
            _orient_zc(rrtmgp_output[key])
            for key in (
                f"sw_flux_up_{sky}full",
                f"sw_flux_down_{sky}full",
                f"lw_flux_up_{sky}full",
                f"lw_flux_down_{sky}full",
            )
        )

    total_heating = _orient_zc(rrtmgp_output["rad_heat_src"][halo:halo + nlev, :])
    lw_heating = _orient_zc(rrtmgp_output["rad_heat_lw_3d"][halo:halo + nlev, :])
    sw_heating = _orient_zc(rrtmgp_output["rad_heat_sw_3d"][halo:halo + nlev, :])

    tendencies = RadiationTendencies(
        temperature_tendency=total_heating,
        longwave_heating=lw_heating,
        shortwave_heating=sw_heating,
    )

    surf_sw_down = rrtmgp_output["surf_sw_flux_down_2d_xy"]
    surf_sw_up = rrtmgp_output["surf_sw_flux_up_2d_xy"]
    surf_lw_down = rrtmgp_output["surf_lw_flux_down_2d_xy"]
    surf_lw_up = rrtmgp_output["surf_lw_flux_up_2d_xy"]
    toa_sw_down = rrtmgp_output["toa_sw_flux_incoming_2d_xy"]
    toa_sw_up = rrtmgp_output["toa_sw_flux_outgoing_2d_xy"]
    toa_lw_up = rrtmgp_output["toa_lw_flux_outgoing_2d_xy"]

    sw_flux_up, sw_flux_down, lw_flux_up, lw_flux_down = _zc_flux_profiles()

    if aerosol_free:
        toa_sw_up_noa = rrtmgp_output["toa_sw_flux_outgoing_aerosolfree_2d_xy"]
        toa_lw_up_noa = rrtmgp_output["toa_lw_flux_outgoing_aerosolfree_2d_xy"]
    else:
        toa_sw_up_noa = toa_lw_up_noa = jnp.zeros_like(toa_sw_up)

    if aerosol_free and compute_cre:
        toa_sw_up_clear_noa = rrtmgp_output[
            "toa_sw_flux_outgoing_aerosolfree_clearsky_2d_xy"
        ]
        toa_lw_up_clear_noa = rrtmgp_output[
            "toa_lw_flux_outgoing_aerosolfree_clearsky_2d_xy"
        ]
    else:
        toa_sw_up_clear_noa = toa_lw_up_clear_noa = jnp.zeros_like(toa_sw_up)

    if compute_cre:
        toa_sw_up_clear = rrtmgp_output["toa_sw_flux_outgoing_clearsky_2d_xy"]
        toa_lw_up_clear = rrtmgp_output["toa_lw_flux_outgoing_clearsky_2d_xy"]
        (sw_flux_up_clear, sw_flux_down_clear,
         lw_flux_up_clear, lw_flux_down_clear) = _zc_flux_profiles(
            sky="clearsky_",
        )
    else:
        toa_sw_up_clear = jnp.zeros_like(toa_sw_up)
        toa_lw_up_clear = jnp.zeros_like(toa_lw_up)
        sw_flux_up_clear = jnp.zeros_like(sw_flux_up)
        sw_flux_down_clear = jnp.zeros_like(sw_flux_down)
        lw_flux_up_clear = jnp.zeros_like(lw_flux_up)
        lw_flux_down_clear = jnp.zeros_like(lw_flux_down)

    broadband_for_pub = 0.46 * surface_albedo_vis + 0.54 * surface_albedo_nir
    pub_vis_dir = (
        broadband_for_pub if surface_albedo_vis_dir is None
        else surface_albedo_vis_dir
    )
    pub_vis_dif = (
        broadband_for_pub if surface_albedo_vis_dif is None
        else surface_albedo_vis_dif
    )
    pub_nir_dir = (
        broadband_for_pub if surface_albedo_nir_dir is None
        else surface_albedo_nir_dir
    )
    pub_nir_dif = (
        broadband_for_pub if surface_albedo_nir_dif is None
        else surface_albedo_nir_dif
    )

    zero_col = jnp.zeros_like(toa_sw_up)
    diagnostics = RadiationData(
        cos_zenith=cos_zenith,
        surface_albedo_vis=surface_albedo_vis,
        surface_albedo_nir=surface_albedo_nir,
        surface_emissivity=surface_emissivity,
        surface_albedo_vis_dir=pub_vis_dir,
        surface_albedo_vis_dif=pub_vis_dif,
        surface_albedo_nir_dir=pub_nir_dir,
        surface_albedo_nir_dif=pub_nir_dif,
        sw_flux_up=sw_flux_up,
        sw_flux_down=sw_flux_down,
        sw_heating_rate=sw_heating,
        lw_flux_up=lw_flux_up,
        lw_flux_down=lw_flux_down,
        lw_heating_rate=lw_heating,
        sw_flux_up_clear=sw_flux_up_clear,
        sw_flux_down_clear=sw_flux_down_clear,
        lw_flux_up_clear=lw_flux_up_clear,
        lw_flux_down_clear=lw_flux_down_clear,
        surface_sw_down=surf_sw_down,
        surface_lw_down=surf_lw_down,
        surface_sw_up=surf_sw_up,
        surface_lw_up=surf_lw_up,
        toa_sw_up=toa_sw_up,
        toa_lw_up=toa_lw_up,
        toa_sw_down=toa_sw_down,
        toa_sw_up_clear=toa_sw_up_clear,
        toa_lw_up_clear=toa_lw_up_clear,
        toa_sw_up_noa=toa_sw_up_noa,
        toa_lw_up_noa=toa_lw_up_noa,
        toa_sw_up_clear_noa=toa_sw_up_clear_noa,
        toa_lw_up_clear_noa=toa_lw_up_clear_noa,
        noa_frac_toa_sw_up=zero_col,
        noa_frac_toa_lw_up=zero_col,
        noa_frac_toa_sw_up_clear=zero_col,
        noa_frac_toa_lw_up_clear=zero_col,
        total_cloud_cover=total_cloud_cover,
        total_cloud_cover_tau=total_cloud_cover_tau,
        r_eff_liq_at_solve=r_eff_liq_um,
        r_eff_ice_at_solve=r_eff_ice_um,
        step=jnp.zeros((nc,), dtype=jnp.int32),
    )
    return tendencies, diagnostics


_col_minor_post_jit = functools.partial(
    jax.jit, static_argnames=("nlev", "nc", "compute_cre", "aerosol_free")
)(_col_minor_post_impl)


_sw_solve_to_transmissivity_jit = jax.jit(sw_solve_to_transmissivity)


_RAD_SCALAR_CACHE: dict[int, tuple[object, float]] = {}


def _cached_rad_scalar_f(obj: object) -> float:
    if isinstance(obj, (int, float, np.number)):
        return float(obj)
    key = id(obj)
    cached = _RAD_SCALAR_CACHE.get(key)
    if cached is not None and cached[0] is obj:
        return cached[1]
    val = float(np.asarray(obj))
    if len(_RAD_SCALAR_CACHE) >= 16:
        _RAD_SCALAR_CACHE.clear()
    _RAD_SCALAR_CACHE[key] = (obj, val)
    return val


_SW_HEAT_IDX = _CACHED_SW_FIELDS.index("sw_heating_rate")


@functools.partial(jax.jit, static_argnames=("sw_dtype", "temp_dtype"))
def _replay_sw_only_add_t_jit(
    acc_t,
    lw_heating_rate,
    sw_trans_tup,
    prev_step,
    solar,
    lons,
    lats,
    solar_constant,
    *,
    sw_dtype,
    temp_dtype,
):
    mu_now = jnp.maximum(current_cos_zenith(solar, lons, lats), 0.0).astype(
        sw_dtype
    )
    inc = (
        direct_solar_irradiance(solar.orbital_phase, solar_constant).astype(
            sw_dtype
        )
        * mu_now
    )
    scaled_tup = tuple(tr * inc for tr in sw_trans_tup)
    new_acc_t = acc_t + (scaled_tup[_SW_HEAT_IDX] + lw_heating_rate).astype(
        temp_dtype
    )
    return new_acc_t, prev_step + 1, mu_now, inc, scaled_tup


def _replay_radiation_add_t(
    acc_t,
    new_radiation,
    prev_step,
    clouds_in,
    r_eff_liq,
    r_eff_ice,
    solar,
    lons,
    lats,
    solar_constant,
    *,
    temp_dtype,
):
    sw_trans_tup = tuple(
        getattr(new_radiation, f"{nm}_trans") for nm in _CACHED_SW_FIELDS
    )
    new_acc_t, step_next, mu_now, inc, scaled_tup = _replay_sw_only_add_t_jit(
        acc_t,
        new_radiation.lw_heating_rate,
        sw_trans_tup,
        prev_step,
        solar,
        lons,
        lats,
        solar_constant,
        sw_dtype=new_radiation.toa_sw_down.dtype,
        temp_dtype=temp_dtype,
    )
    sw_updates = dict(zip(_CACHED_SW_FIELDS, scaled_tup))
    new_radiation = new_radiation.copy(
        step=step_next,
        cos_zenith=mu_now,
        toa_sw_down=inc,
        **sw_updates,
    )
    clouds = clouds_in.copy(
        toa_sw_up_all=new_radiation.toa_sw_up,
        toa_sw_up_clear=new_radiation.toa_sw_up_clear,
        toa_lw_up_all=new_radiation.toa_lw_up,
        toa_lw_up_clear=new_radiation.toa_lw_up_clear,
        r_eff_liq=r_eff_liq,
        r_eff_ice=r_eff_ice,
    )
    return new_acc_t, new_radiation, clouds


@functools.partial(jax.jit, static_argnames=("temp_shape", "temp_dtype"))
def _replay_radiation_step_jit(
    new_radiation,
    prev_step,
    clouds_in,
    r_eff_liq,
    r_eff_ice,
    solar,
    lons,
    lats,
    solar_constant,
    *,
    temp_shape: tuple[int, ...],
    temp_dtype,
):
    new_radiation = apply_insolation(
        new_radiation, solar, lons, lats, solar_constant,
    )
    tendency = cached_radiation_tendency(new_radiation, temp_shape)
    tendency = jax.tree.map(lambda t: t.astype(temp_dtype), tendency)
    new_radiation = new_radiation.copy(step=prev_step + 1)
    clouds = clouds_in.copy(
        toa_sw_up_all=new_radiation.toa_sw_up,
        toa_sw_up_clear=new_radiation.toa_sw_up_clear,
        toa_lw_up_all=new_radiation.toa_lw_up,
        toa_lw_up_clear=new_radiation.toa_lw_up_clear,
        r_eff_liq=r_eff_liq,
        r_eff_ice=r_eff_ice,
    )
    return tendency, new_radiation, clouds


@functools.partial(
    jax.jit,
    static_argnames=("nlev", "ncols", "use_host_radii", "n_bnd_sw", "n_bnd_lw"),
)
def _term_col_minor_prep_jit(
    state,
    sub_diag,
    forcing,
    terrain,
    params,
    *,
    nlev: int,
    ncols: int,
    use_host_radii: bool,
    n_bnd_sw: int,
    n_bnd_lw: int,
):
    # The solve is made at the middle of the radiation interval, as ECHAM does
    # (``solve_solar_geometry``); every step's own sun is re-applied to the
    # transmissivities it yields (``apply_insolation``).
    solar = solve_solar_geometry(forcing.solar, sub_diag["_dt_seconds"], params)
    column_indices = jnp.arange(ncols, dtype=jnp.int32)
    cloud_water, cloud_ice, cloud_fraction = radiation_cloud_fields(
        state, sub_diag,
    )
    # The cover BEFORE ``radiation_cloud_fields``'s condensate mask, for the
    # mask's derivative only (#973) -- the SAME diagnosed cover
    # ``radiation_cloud_fields`` itself reads to build the masked
    # ``cloud_fraction`` above.
    cloud_fraction_raw = sub_diag["clouds"].cloud_fraction
    # Droplet and crystal effective radii from THIS step's state, formed the way
    # ECHAM's radiation forms them inside its own call
    # (mo_cloud_optics.f90::cloud_optics); see ``radiation_effective_radii`` for
    # the inputs and their time levels. ``use_host_radii`` is a static argument,
    # so this ``if`` is a genuine trace-time branch: a host (jax-les,
    # jax-gcm#1135) supplies its own radii on ``diagnostics["clouds"]`` instead
    # of letting jcm form them from qnc/qni or the prescribed profile.
    if use_host_radii:
        r_eff_liq_um, r_eff_ice_um = host_effective_radii(
            sub_diag["clouds"],
            cloud_water, cloud_ice, cloud_fraction, params.cld_frac_min,
            cloud_fraction_raw=cloud_fraction_raw,
        )
    else:
        r_eff_liq_um, r_eff_ice_um = radiation_effective_radii(
            state, sub_diag, forcing, terrain,
            cloud_water, cloud_ice, cloud_fraction, params.cld_frac_min,
            cloud_fraction_raw=cloud_fraction_raw,
        )
    # Greenhouse-gas sourcing (all converted ppmv -> mole fraction here):
    #   O3, CH4  <- the chemistry diagnostic (O3 analytic/climatology; CH4
    #               forcing-seeded then evolved by the methane-loss scheme)
    #   CO2, N2O <- prescribed forcings read straight from ForcingData
    # Radiation never reads a GHG concentration from its own parameters, and
    # never lets a value be silently redeclared.
    ozone_vmr, ch4_vmr, co2_vmr, n2o_vmr = _greenhouse_gas_mole_fractions(
        sub_diag["chemistry"], forcing,
    )
    surface_temperature_col = sub_diag["surface"].surface_temperature.reshape(ncols)
    (
        surface_albedo_vis_col,
        surface_albedo_nir_col,
        surface_emissivity_col,
    ) = surface_optics_for_solve(sub_diag, ncols)
    # Per-band direct/diffuse quartet (jax-gcm#959): falls back to the broadband
    # pair in both slots when the boundary-condition term published no quartet
    # (see ``surface_optics_bands_for_solve``).
    (
        surface_albedo_vis_dir_col,
        surface_albedo_vis_dif_col,
        surface_albedo_nir_dir_col,
        surface_albedo_nir_dif_col,
    ) = surface_optics_bands_for_solve(sub_diag, ncols)
    # The per-band aerosol optics are already ``(n_bnd, nlev, ncols)``; the
    # column-minor solve keeps the term's own ``(nlev, ncols)`` layout.
    aerosol_in = sub_diag["aerosol"]
    aerosol_sw = dict(
        optical_depth=aerosol_in.aod_sw_per_band.reshape(n_bnd_sw, nlev, ncols),
        ssa=aerosol_in.ssa_sw_per_band.reshape(n_bnd_sw, nlev, ncols),
        asymmetry_factor=aerosol_in.asy_sw_per_band.reshape(n_bnd_sw, nlev, ncols),
    )
    aerosol_lw = (
        dict(
            optical_depth=aerosol_in.aod_lw_per_band.reshape(n_bnd_lw, nlev, ncols),
            ssa=aerosol_in.ssa_lw_per_band.reshape(n_bnd_lw, nlev, ncols),
            asymmetry_factor=aerosol_in.asy_lw_per_band.reshape(n_bnd_lw, nlev, ncols),
        )
        if n_bnd_lw > 0
        else None
    )
    # Previous step's convective type: selects the liquid inhomogeneity factor
    # (ECHAM radiation reads the lagged rtype).
    conv_type = lagged_convection_type(sub_diag, ncols)
    return (
        solar,
        column_indices,
        cloud_water,
        cloud_ice,
        cloud_fraction,
        cloud_fraction_raw,
        r_eff_liq_um,
        r_eff_ice_um,
        ozone_vmr,
        jnp.broadcast_to(co2_vmr, (nlev, ncols)),
        jnp.broadcast_to(ch4_vmr, (nlev, ncols)),
        jnp.broadcast_to(n2o_vmr, (nlev, ncols)),
        surface_temperature_col,
        surface_albedo_vis_col,
        surface_albedo_nir_col,
        surface_emissivity_col,
        surface_albedo_vis_dir_col,
        surface_albedo_vis_dif_col,
        surface_albedo_nir_dir_col,
        surface_albedo_nir_dif_col,
        aerosol_sw,
        aerosol_lw,
        conv_type,
    )


def _rrtmgp_has_metal_kernels() -> bool:
    """Return True when ``jax-rrtmgp`` ships ``rrtmgp.rte.metal_kernels``."""
    import rrtmgp.rte as _rte

    mk = getattr(_rte, "metal_kernels", None)
    return mk is not None and bool(mk.is_available())


def _radiation_col_minor_rrtmgp(
    temperature: jnp.ndarray,
    specific_humidity: jnp.ndarray,
    pressure_levels: jnp.ndarray,
    pressure_interfaces: jnp.ndarray,
    layer_thickness: jnp.ndarray,
    air_density: jnp.ndarray,
    cloud_water: jnp.ndarray,
    cloud_ice: jnp.ndarray,
    cloud_fraction: jnp.ndarray,
    surface_temperature: jnp.ndarray,
    surface_albedo_vis: jnp.ndarray,
    surface_albedo_nir: jnp.ndarray,
    surface_emissivity: jnp.ndarray,
    solar,
    latitude: jnp.ndarray,
    longitude: jnp.ndarray,
    parameters: RadiationParameters,
    aerosol_sw: Optional[dict[str, jnp.ndarray]],
    aerosol_lw: Optional[dict[str, jnp.ndarray]],
    column_index: jnp.ndarray,
    model_step: jnp.ndarray,
    base_seed: int,
    compute_cre: bool,
    ozone_vmr: jnp.ndarray,
    co2_vmr: jnp.ndarray,
    ch4_vmr: jnp.ndarray,
    n2o_vmr: jnp.ndarray,
    r_eff_liq_um: jnp.ndarray,
    r_eff_ice_um: jnp.ndarray,
    convection_type: jnp.ndarray,
    cloud_fraction_raw: Optional[jnp.ndarray],
    surface_albedo_vis_dir: Optional[jnp.ndarray],
    surface_albedo_vis_dif: Optional[jnp.ndarray],
    surface_albedo_nir_dir: Optional[jnp.ndarray],
    surface_albedo_nir_dif: Optional[jnp.ndarray],
    *,
    lw_solver: str = "two_stream",
    gpt_chunk: int = DEFAULT_GPT_CHUNK,
    solve_geometry: bool = False,
    aerosol_free: bool = False,
    sw_window_solar=None,
    sw_window_dt=None,
    sw_window_steps: int = 0,
) -> Tuple[RadiationTendencies, RadiationData]:
    """All columns at once, in the host's own ``(nlev, nc)`` layout.

    The same physics as :func:`radiation_scheme_rrtmgp` mapped over columns --
    identical McICA draws, cloud inputs, orientation handling and published
    diagnostics; the fluxes agree to float32 rounding
    (``rrtmgp_test.py::TestRRTMGPColumnMinor``) -- through the library's
    column-minor entry point ``RRTMGP.compute_heating_rate_zc``. Profiles are
    ``(nlev, nc)``, per-band aerosol ``(n_bnd, nlev, nc)``, surface fields
    ``(nc,)``; nothing is transposed to a column-leading layout and no
    ``(1, 1, nlev + 2)`` halo box is built per column.

    Why a second entry point rather than a ``vmap`` of the first: keeping the
    column axis contiguous and last is what lets the vertical recurrences and
    table lookups vectorise across columns (the minor axis is the SIMD / TPU
    lane axis), and the McICA masks stay 1-byte booleans the library applies
    to band-level cloud optics instead of four float ``(n_gpt, nlev)`` tensors
    per column. Measured in ``docs/source/design/rrtmgp_gpu_performance.md``.

    The library solves this layout with the gas optics ahead of a scanned
    spectral loop only, so the term uses it for ``gas_optics_mode="all_gpts"``
    with ``use_scan=True`` and falls back to the per-column scheme otherwise.
    The two functions must be changed together: a physics change made in one
    and not the other is caught by that equivalence test.
    """
    nlev, nc = temperature.shape
    rrtmgp_instance = _ensure_rrtmgp()
    overlap_str = cloud_overlap_name(int(parameters.cloud_overlap))
    # The Metal McICA kernel reads its inputs as host buffers, so it (and the
    # jitted prep/post that feed it) runs only when no input is traced.
    use_mps_jit = jax.default_backend() == "mps" and not has_tracer(
        temperature, specific_humidity, pressure_levels, pressure_interfaces,
        layer_thickness, air_density, cloud_water, cloud_ice, cloud_fraction,
        surface_temperature, surface_albedo_vis, surface_albedo_nir,
        surface_emissivity, solar, latitude, longitude, parameters,
        aerosol_sw, aerosol_lw, column_index, model_step, ozone_vmr,
        r_eff_liq_um, r_eff_ice_um, convection_type, cloud_fraction_raw,
        surface_albedo_vis_dir, surface_albedo_vis_dif,
        surface_albedo_nir_dir, surface_albedo_nir_dif, sw_window_solar,
        sw_window_dt,
    )
    use_metal_mcica = (
        use_mps_jit
        and _mcica_metal.is_available()
        and jax.config.jax_threefry_partitionable
        and jax.random.key_impl(jax.random.PRNGKey(base_seed)) == "threefry2x32"
    )
    prep_fn = _col_minor_prep_jit if use_mps_jit else _col_minor_prep_impl
    post_fn = _col_minor_post_jit if use_mps_jit else _col_minor_post_impl

    if use_metal_mcica:
        lib_in, needs_rev, cos_zenith, mcica_defer = prep_fn(
            temperature, specific_humidity, pressure_levels,
            pressure_interfaces, layer_thickness, air_density,
            cloud_water, cloud_ice, cloud_fraction,
            surface_temperature, surface_albedo_vis, surface_albedo_nir,
            surface_emissivity, solar, latitude, longitude,
            parameters, aerosol_sw, aerosol_lw, column_index, model_step,
            ozone_vmr, co2_vmr, ch4_vmr, n2o_vmr,
            r_eff_liq_um, r_eff_ice_um, convection_type, cloud_fraction_raw,
            surface_albedo_vis_dir, surface_albedo_vis_dif,
            surface_albedo_nir_dir, surface_albedo_nir_dif,
            overlap_str=overlap_str, base_seed=base_seed,
            solve_geometry=solve_geometry, skip_mcica=True,
            sw_window_solar=sw_window_solar,
            sw_window_dt=sw_window_dt,
            sw_window_steps=sw_window_steps,
        )
        cf_rad_f32, alpha_mcica, tau_f32, keys_u32 = mcica_defer
        (
            mask_lw_mx,
            mask_sw_mx,
            total_cloud_cover,
            total_cloud_cover_tau,
        ) = _mcica_metal.generate_mcica_masks_mlx(
            cloud_fraction_rad=cf_rad_f32,
            alpha=alpha_mcica,
            tau_layer=tau_f32,
            needs_rev=needs_rev,
            keys_u32=keys_u32,
            n_gpt_lw=rrtmgp_instance.optics_lib.n_gpt_lw,
            n_gpt_sw=rrtmgp_instance.optics_lib.n_gpt_sw,
            is_max_rand=(overlap_str == "maximum_random"),
            tau_threshold=_cached_rad_scalar_f(parameters.tau_threshold),
            out_dtype=cloud_fraction.dtype,
        )
        if (
            lw_solver == "two_stream"
            and 1 <= nlev <= 128
            and _rrtmgp_has_metal_kernels()
        ):
            mask_lw_arg = mask_lw_mx
            mask_sw_arg = mask_sw_mx
        else:
            mps_dev = jax.devices("mps")[0]
            mask_lw_arg = jax.device_put(
                np.array(mask_lw_mx, copy=False).view(np.bool_), mps_dev
            )
            mask_sw_arg = jax.device_put(
                np.array(mask_sw_mx, copy=False).view(np.bool_), mps_dev
            )
        lib_in = {
            **lib_in,
            "cloud_mask_lw_per_gpt": mask_lw_arg,
            "cloud_mask_sw_per_gpt": mask_sw_arg,
        }
    else:
        lib_in, needs_rev, cos_zenith, total_cloud_cover, total_cloud_cover_tau = (
            prep_fn(
                temperature, specific_humidity, pressure_levels,
                pressure_interfaces, layer_thickness, air_density,
                cloud_water, cloud_ice, cloud_fraction,
                surface_temperature, surface_albedo_vis, surface_albedo_nir,
                surface_emissivity, solar, latitude, longitude,
                parameters, aerosol_sw, aerosol_lw, column_index, model_step,
                ozone_vmr, co2_vmr, ch4_vmr, n2o_vmr,
                r_eff_liq_um, r_eff_ice_um, convection_type, cloud_fraction_raw,
                surface_albedo_vis_dir, surface_albedo_vis_dif,
                surface_albedo_nir_dir, surface_albedo_nir_dif,
                overlap_str=overlap_str, base_seed=base_seed,
                solve_geometry=solve_geometry,
                sw_window_solar=sw_window_solar,
                sw_window_dt=sw_window_dt,
                sw_window_steps=sw_window_steps,
            )
        )
    with jax.enable_x64(False):
        rrtmgp_output = rrtmgp_instance.compute_heating_rate_zc(
            **lib_in, clear_sky_fluxes=compute_cre, lw_solver=lw_solver,
            gpt_chunk=gpt_chunk, aerosol_free_fluxes=aerosol_free,
        )
    return post_fn(
        rrtmgp_output, needs_rev, cos_zenith,
        surface_albedo_vis, surface_albedo_nir, surface_emissivity,
        surface_albedo_vis_dir, surface_albedo_vis_dif,
        surface_albedo_nir_dir, surface_albedo_nir_dif,
        total_cloud_cover, total_cloud_cover_tau,
        r_eff_liq_um, r_eff_ice_um,
        nlev=nlev, nc=nc, compute_cre=compute_cre, aerosol_free=aerosol_free,
    )


#: Columns per device per scan step that ``column_block="auto"`` uses on CPU
#: (see :func:`resolve_column_block`).
CPU_COLUMN_BLOCK = 8
#: Scan steps ``column_block="auto"`` aims for on TPU (:func:`tpu_column_steps`).
TPU_COLUMN_STEPS = 2
#: Default of ``RRTMGPRadiation(column_block=...)``.
DEFAULT_COLUMN_BLOCK = "auto"


def _check_column_block(column_block):
    """Validate the static ``column_block`` option; return it unchanged."""
    if column_block is None or column_block == "auto":
        return column_block
    if (isinstance(column_block, bool) or not isinstance(column_block, (int, np.integer))
            or column_block < 1):
        raise ValueError(
            "column_block must be a positive integer, None or 'auto', got "
            f"{column_block!r}.")
    return int(column_block)


def resolve_column_block(column_block, ncols: int, n_shards: int = 1,
                         on_cpu: bool = False) -> int | None:
    """Columns solved per device per scan step, or ``None`` for one vmap.

    ``column_block`` is ``None`` (one vmap over every column), an integer B, or
    ``"auto"``: B = :data:`CPU_COLUMN_BLOCK` when the columns are on CPU
    devices (``on_cpu``), ``None`` otherwise -- an accelerator wants the whole
    batch in one kernel, so the GPU program is the single vmap.

    ``ncols`` is the global column count and ``n_shards`` the number of devices
    the column axis is split over, so each device holds ``ncols // n_shards``
    columns (``n_shards`` is taken as 1 if it does not divide ``ncols``). The
    scan steps tile that per-device count exactly, so B is lowered to the
    largest divisor of it that is <= B (a prime per-device count, which no
    block size > 1 divides, therefore gives B = 1: correct, if slow). When the
    resulting block is the whole per-device count there is nothing to scan and
    the result is ``None``.
    """
    if column_block == "auto":
        column_block = CPU_COLUMN_BLOCK if on_cpu else None
    if column_block is None:
        return None
    per_device = ncols // n_shards if ncols % n_shards == 0 else ncols
    block = next(d for d in range(min(int(column_block), per_device), 0, -1)
                 if per_device % d == 0)
    return None if block == per_device else block


def _split_columns(x, n_shards: int, steps: int):
    """Lay out a ``(ncols, ...)`` array as scan steps over column blocks.

    ``n_shards == 1``: ``(steps, B, ...)``, step ``i`` holding the contiguous
    columns ``[i*B, (i+1)*B)``. ``n_shards > 1``: ``(steps, n_shards, B, ...)``,
    where ``[:, d]`` is the slice of device ``d``'s own contiguous column
    range. The column axis of a sharded array is split contiguously over the
    devices, so viewing it as ``(n_shards, steps, B)`` keeps the ``n_shards``
    axis aligned with the sharding and moving ``steps`` to the front makes
    every scan step take ``B`` columns from EACH device. Mapping contiguous
    blocks of the global axis instead would put each block on one device and
    the scan would run the devices one after another.
    """
    # The block size is spelled out, not left to ``-1``: a zero-size leaf (the
    # ``(ncols, 0, nlev)`` longwave aerosol of a run without LW bands) gives
    # reshape nothing to infer it from.
    block = x.shape[0] // (n_shards * steps)
    if n_shards == 1:
        return x.reshape(steps, block, *x.shape[1:])
    return x.reshape(n_shards, steps, block, *x.shape[1:]).swapaxes(0, 1)


def _merge_columns(x, n_shards: int, ncols: int):
    """Inverse of :func:`_split_columns` for an array of per-step results."""
    if n_shards == 1:
        return x.reshape(ncols, *x.shape[2:])
    return x.swapaxes(0, 1).reshape(ncols, *x.shape[3:])


def _maybe_chunked_vmap(fn, in_axes, *, column_block=None, n_shards: int = 1,
                        on_cpu: bool = False):
    """``jax.vmap`` over columns, optionally as a scan over column blocks.

    Three programs, one layout (:func:`_split_columns`):

    * one ``jax.vmap`` over every column;
    * ``column_block`` (see :func:`resolve_column_block`): a ``lax.map`` whose
      every step solves a block of columns -- B per device when the column axis
      is sharded over ``n_shards`` devices. On CPU the solve is bound by cache,
      not flops, and the working set of a step is ``n_gpt x block x nlev``, so
      a small block keeps it resident
      (``docs/source/design/rrtmgp_cpu_performance.md``);
    * ``JCM_RRTMGP_COL_CHUNKS=n``: ``n`` steps, each a ``jax.checkpoint``-ed
      block, for the reverse pass's memory (below).

    ``JCM_RRTMGP_COL_CHUNKS`` (n > 1) wins when both are set: it is the explicit
    memory request, and its guarantee (peak falls like ``1/n``) is a property
    of the step count it names, which a per-device block size does not fix.

    The forward's per-column working set is small, so on an accelerator a
    single vmap over every column is both fastest and well within memory. The
    *backward* is a different matter: the reverse pass holds the per-g-point
    profiles of every column live at once (arrays of ``(ncols, n_gpt,
    nlev+2)``), so its peak grows linearly with the column count and reaches
    hundreds of GiB at T63L47 -- far past a single 80 GiB device -- while
    T21L47 needs only ~19 GiB. The placement of the gas optics sets the
    constant: XLA's backward scratch at T63L47 is 334 GiB for
    ``per_gpt``/1/unrolled, 183 GiB for ``all_gpts``/4/unrolled and 271 GiB for
    the jcm default ``all_gpts``/64/scanned (18.6, 10.2 and 15.1 MiB per
    column; ``docs/source/design/rrtmgp_gpu_performance.md``).

    ``JCM_RRTMGP_COL_CHUNKS=n`` splits the columns into ``n`` steps and maps a
    ``jax.checkpoint``-ed vmap over them, so the backward materializes one
    block's intermediates at a time and recomputes the rest. Peak falls roughly
    like ``1/n`` at the cost of one extra forward evaluation of radiation. With
    a sharded column axis each step still takes its columns from every device,
    so ``ncols`` must be divisible by ``n_shards * n``. With both unset the
    result is the original single vmap exactly.
    """
    import os

    n_chunks = int(os.environ.get("JCM_RRTMGP_COL_CHUNKS", "0"))
    vmapped = jax.vmap(fn, in_axes=in_axes, out_axes=(0, 0))

    def run(*args):
        first = next(a for a, ax in zip(args, in_axes) if ax == 0)
        ncols = jax.tree_util.tree_leaves(first)[0].shape[0]
        shards = n_shards if ncols % n_shards == 0 else 1
        if n_chunks > 1:
            steps, remat = n_chunks, True
            if ncols % (shards * steps):
                raise ValueError(
                    f"{ncols} columns over {shards} device(s) is not divisible "
                    f"by {n_chunks} chunks per device")
        else:
            block = resolve_column_block(column_block, ncols, shards, on_cpu)
            if block is None:
                return vmapped(*args)
            steps, remat = ncols // (shards * block), False

        step = vmapped if shards == 1 else jax.vmap(
            vmapped, in_axes=in_axes, out_axes=(0, 0))
        return _map_column_blocks(
            step, args, in_axes, remat=remat,
            split=functools.partial(_split_columns, n_shards=shards, steps=steps),
            merge=functools.partial(_merge_columns, n_shards=shards, ncols=ncols))

    return run


def _map_column_blocks(step, args, in_axes, *, split, merge, remat: bool):
    """``lax.map`` ``step`` over column blocks of the mapped arguments.

    ``in_axes`` marks an argument as mapped over columns (not ``None``) or
    passed whole to every step (``None``); ``split`` lays a mapped array out
    with the scan steps leading and ``merge`` undoes it on the results.
    ``remat`` wraps the step in ``jax.checkpoint`` so a reverse pass holds one
    block's intermediates at a time.
    """
    # Mapped arguments may be pytrees (the aerosol struct), so split with
    # tree_map rather than assuming an array.
    mapped = [
        jax.tree_util.tree_map(split, a)
        for a, ax in zip(args, in_axes) if ax is not None
    ]
    static = [a for a, ax in zip(args, in_axes) if ax is None]

    def body(block):
        block = list(block)
        rebuilt, statics = [], list(static)
        for ax in in_axes:
            rebuilt.append(block.pop(0) if ax is not None else statics.pop(0))
        return step(*rebuilt)

    tend, diag = lax.map(jax.checkpoint(body) if remat else body, tuple(mapped))
    return jax.tree_util.tree_map(merge, (tend, diag))


def tpu_column_steps(ncols: int) -> int:
    """Scan steps ``column_block="auto"`` splits ``ncols`` columns into on TPU.

    The column-minor solve keeps the columns on the minor (128-lane) axis, so
    a block must stay a multiple of 128 columns to fill the physical tiles.
    :data:`TPU_COLUMN_STEPS` blocks of at least 256 such columns bound the
    ``all_gpts`` gas-optics scratch to one block's (T63: two blocks of 9216),
    for a 16 GiB chip; a column count that cannot be split that way is solved
    in one step.
    """
    k = TPU_COLUMN_STEPS
    if ncols >= k * 256 and ncols % k == 0 and (ncols // k) % 128 == 0:
        return k
    return 1


def _split_trailing_columns(x, n_shards: int, steps: int):
    """:func:`_split_columns` for a column-minor ``(..., ncols)`` array.

    Returns ``(steps, n_shards, ..., B)`` -- ``(steps, ..., B)`` when
    ``n_shards == 1`` -- where device ``d``'s ``B`` columns of step ``s`` are
    its contiguous columns ``s * B`` to ``(s + 1) * B``. The device axis is a
    separate leading axis, never merged into the column axis, because the
    solve is mapped over it (:func:`_maybe_blocked_col_minor`).
    """
    lead, block = x.shape[:-1], x.shape[-1] // (n_shards * steps)
    nl = len(lead)
    x = jnp.moveaxis(x.reshape(*lead, n_shards, steps, block),
                     (nl + 1, nl), (0, 1))
    return x if n_shards > 1 else x[:, 0]


def _merge_trailing_columns(x, n_shards: int, ncols: int):
    """Inverse of :func:`_split_trailing_columns` for per-step results."""
    if n_shards == 1:
        x = x[:, jnp.newaxis]
    nl = x.ndim - 3
    x = jnp.moveaxis(x, (0, 1), (nl + 1, nl))
    return x.reshape(*x.shape[:nl], ncols)


def _maybe_blocked_col_minor(fn, in_axes, *, column_block=None,
                             n_shards: int = 1, platform: str = "gpu"):
    """Column-minor counterpart of :func:`_maybe_chunked_vmap`.

    ``fn`` solves every column it is handed at once, columns on the trailing
    axis of each mapped argument (``in_axes`` not ``None``). The block layout
    and its precedence are :func:`_maybe_chunked_vmap`'s: ``JCM_RRTMGP_COL_CHUNKS``
    first (checkpointed steps, for the reverse pass's memory), then
    ``column_block``. ``"auto"`` is :func:`tpu_column_steps` steps on TPU and
    one solve of all columns elsewhere: unlike the per-column vmap, this solve
    is fastest unblocked on a many-core CPU device (2048 columns x 47 levels:
    2.25 s unblocked, 2.39 s at B = 128, 8.3 s at B = 8;
    ``docs/source/design/rrtmgp_gpu_performance.md``).
    The TPU steps are checkpointed, so a gradient through them is bounded by
    one block as well.

    A column axis sharded over ``n_shards`` devices is split into a leading
    device axis and ``fn`` is ``vmap``-ed over it, so each device solves its
    own columns column-minor. Handing ``fn`` the sharded trailing axis
    directly instead lets XLA's SPMD partitioner all-gather the library's
    gas-optics indices and transposes over the columns, so every device would
    repeat the whole grid's table lookups;
    ``rrtmgp_column_block_test.py::TwoDeviceColumnBlockTest`` asserts the
    program has no collectives.
    """
    import os

    n_chunks = int(os.environ.get("JCM_RRTMGP_COL_CHUNKS", "0"))
    # Over the leading device axis of :func:`_split_trailing_columns`.
    device_axes = tuple(None if ax is None else 0 for ax in in_axes)

    def run(*args):
        first = next(a for a, ax in zip(args, in_axes) if ax is not None)
        ncols = jax.tree_util.tree_leaves(first)[0].shape[-1]
        shards = n_shards if ncols % n_shards == 0 else 1
        if n_chunks > 1:
            steps, remat = n_chunks, True
            if ncols % (shards * steps):
                raise ValueError(
                    f"{ncols} columns over {shards} device(s) is not divisible "
                    f"by {n_chunks} chunks per device")
        elif column_block == "auto" and platform == "tpu":
            steps, remat = tpu_column_steps(ncols // shards), True
        else:
            block = resolve_column_block(
                None if column_block == "auto" else column_block, ncols, shards)
            steps = 1 if block is None else ncols // (shards * block)
            remat = False
        if steps == 1 and shards == 1:
            return fn(*args)
        solve = fn if shards == 1 else jax.vmap(fn, in_axes=device_axes)
        split = functools.partial(
            _split_trailing_columns, n_shards=shards, steps=steps)
        merge = functools.partial(
            _merge_trailing_columns, n_shards=shards, ncols=ncols)
        if steps == 1:
            blocks = [
                a if ax is None else jax.tree_util.tree_map(
                    lambda x: split(x)[0], a)
                for a, ax in zip(args, in_axes)
            ]
            return jax.tree_util.tree_map(
                lambda y: merge(y[jnp.newaxis]), solve(*blocks))
        return _map_column_blocks(
            solve, args, in_axes, remat=remat, split=split, merge=merge)

    return run


# The *noa spacing helpers live in ``aerosol_free`` so echam_physics() can
# validate the setting for emulated and custom-term configs too, without importing
# this module and its RRTMGP tables.
from jcm.physics.radiation.aerosol_free import (  # noqa: E402
    NOA_KEYS,
    check_cadence_precesses,
    hold_all,
    resolve_aerosol_free_interval,
    update_effect_fraction,
)

__all__ = ["RRTMGPRadiation", "LW_SOLVERS", "GAS_OPTICS_MODES",
           "resolve_column_block", "tpu_column_steps"]

# The library's longwave transports (``rrtmgp.rte.two_stream.LW_SOLVERS``),
# listed here so a misspelt name fails at term construction rather than at
# the first trace.
LW_SOLVERS = ("two_stream", "noscat")


class RRTMGPRadiation(PhysicsTerm):
    """RRTMGP full-spectrum radiation as a composable PhysicsTerm.

    Two solvers share one set of physics. With the default library options
    (``gas_optics_mode="all_gpts"``, ``use_scan=True``, ``gpt_chunk > 1``) all
    columns are solved together in the term's own ``(nlev, ncols)`` layout
    (:func:`_radiation_col_minor_rrtmgp`): the column axis stays contiguous and
    last through McICA, the gas optics and the vertical recurrences, which is
    what vectorises on every backend and what fills a TPU's 128-lane tiles.
    Any other placement, and a column axis sharded over several CPU devices,
    is a ``jax.vmap`` of the per-column :func:`radiation_scheme_rrtmgp`. How
    either is cut into column blocks is ``column_block`` (default ``"auto"``):
    one solve of all columns on a GPU, 128-aligned blocks on TPU that bound
    the gas-optics scratch, and for the per-column solver on CPU a scan over
    small blocks strided across the mesh devices. See
    ``docs/source/design/rrtmgp_gpu_performance.md`` and
    ``docs/source/design/rrtmgp_cpu_performance.md``.

    The **reverse pass** is different: it holds per-g-point profiles of every
    column live at once, so its peak memory grows linearly with the column
    count (measured with ``jax.grad`` over a 2-step rollout: ~19 GiB at
    T21L47, ~77 GiB at T31L47, ~171 GiB at T63L47), and XLA's own
    rematerialization pass cannot reduce it. For gradient-based calibration at
    T63L47 set the environment variable ``JCM_RRTMGP_COL_CHUNKS`` (for example
    to ``8``: the per-column solver's backward then peaks at 15 GiB and takes
    1.2 s per call with ``all_gpts``/64/scanned, 26 GiB and 7.5 s with
    ``per_gpt``; the column-minor solver's backward has not been measured);
    see :func:`_maybe_chunked_vmap`. Its blocks are strided across the devices of a
    sharded column axis, like ``column_block``'s, and it takes precedence over
    ``column_block``. Unset, the column loop is the one ``column_block``
    selects and forward-only runs are unaffected.

    Reads pressure / height / density from the moist-air diagnostics
    dict, cloud fraction from ``diagnostics["clouds"]`` and
    pre-cloud-step cloud water / ice from state tracers, ozone / CO2 from
    ``"chemistry"``, aerosol from ``"aerosol"``, surface temperature
    from the legacy ``"surface"`` key, and surface albedos /
    emissivity from the public ``"radiation"`` key. Caches its own
    heating rates across radiation sub-steps via the previous step's
    ``RadiationData`` in ``diagnostics["radiation"]``.

    The cloud effective radii are formed inside the term from the current
    step's state (``radiation_effective_radii``: step-start condensate, the
    2M number tracers or ECHAM's prescribed droplet profile, the land mask),
    as ECHAM's radiation forms them inside ``cloud_optics``. The term
    publishes them as the diagnostic ``clouds.r_eff_liq`` /
    ``clouds.r_eff_ice`` (um, 0 where a phase is absent), which it never
    reads back -- UNLESS constructed with ``use_host_effective_radii=True``
    (jax-gcm#1135), in which case the term reads them from the host's
    ``clouds.r_eff_liq`` / ``clouds.r_eff_ice`` instead of forming them
    itself; see :func:`~jcm.physics.radiation.cloud_optics.host_effective_radii`
    and the constructor docstring.
    """

    name: ClassVar[str] = "rrtmgp_radiation"
    category: ClassVar[str] = "radiation"
    requires: ClassVar[tuple[str, ...]] = (
        "pressure_full", "pressure_half", "layer_thickness",
        "air_density", "chemistry", "aerosol",
        "radiation", "surface", "clouds",
    )
    provides: ClassVar[tuple[str, ...]] = ("radiation", "clouds")
    # CF/units metadata for the ``radiation.*`` output fields (#740).
    output_attrs: ClassVar[dict[str, dict[str, str]]] = RADIATION_OUTPUT_ATTRS

    def __init__(
        self,
        params: RadiationParameters | None = None,
        base_seed: int = 0,
        compute_cre: bool = True,
        aerosol_free_interval: int | None = None,
        use_host_effective_radii: bool = False,
        *,
        params_are_defaults: bool = False,
        lw_solver: str = "two_stream",
        gas_optics_mode: str = DEFAULT_GAS_OPTICS_MODE,
        gpt_chunk: int = DEFAULT_GPT_CHUNK,
        use_scan: bool = DEFAULT_USE_SCAN,
        column_block: int | str | None = DEFAULT_COLUMN_BLOCK,
    ):
        """Hold the scheme-native :class:`RadiationParameters`.

        Args:
            params: scheme-native ``RadiationParameters``.
            base_seed: McICA PRNG base seed. The generator folds this
                with ``model_step`` and the per-column index, so the
                same ``base_seed`` always produces the same stochastic
                sub-columns for a given run — bit-exact reruns.
            compute_cre: if True (default), also take the clear-sky
                fluxes from the RRTMGP solve (the library solves them inside
                the all-sky g-point loop, on the shared gas optics) and
                populate ``toa_{sw,lw}_up_clear`` for the cloud radiative
                effect diagnostic. Set False to drop that transport when CRE
                isn't needed.
            aerosol_free_interval: radiation steps between aerosol-free
                companion solves, producing the AeroCom ``*noa`` fluxes
                that ERFari is diagnosed from (jax-gcm#583). ``None``
                (default) means no ``*noa`` fluxes at all; ``1`` is the
                exact reference: the twins are solved inside the one
                radiation call on the shared gas optics, +48 % per
                call at T63L47 on an A100 (``aerosol_free`` in
                ``radiation_scheme_rrtmgp``); ``N > 1`` runs the companion every Nth
                step and holds the aerosol effect in between — a monotonic
                dial, cheaper and less accurate as N grows. The SIMULATION
                is unchanged to float32 rounding at every N: the fluxes
                with aerosol come out of a program that also solves the
                twins, which XLA fuses differently, so they differ from a
                run without the diagnostic by rounding (3e-4 W/m2 on a
                shortwave flux of ~500, 1e-7 K/s in the heating, one CPU
                column), and with N > 1 the companion calls run that
                program while the others run the plain one. It was
                bit-identical when the companion was a second solve; a
                fence does not restore that (XLA's CPU backend drops
                optimization barriers before fusion), so the diagnostic is
                a rounding-level perturbation of the trajectory, as any
                other change of the compiled program is. Only the
                diagnostic is approximated by N. N > 1 logs a warning quoting the measured
                error, since the choice is not recoverable from the output
                files afterwards.
            use_host_effective_radii: if True, read the droplet / crystal
                effective radii from the host's ``diagnostics["clouds"]
                .r_eff_liq`` / ``.r_eff_ice`` (um) instead of forming them
                from the current state's ``qnc``/``qni`` or ECHAM's
                prescribed profile (jax-gcm#1135, for jax-les: its liquid
                radius follows jcm's own
                ``cloud_utils.eff_liquid_droplet_radius`` +
                ``breadth_factor`` law from its prescribed/prognostic
                droplet number, and it has no ice-number tracer to drive
                the ``qnc``/``qni`` path at all). Default False, matching
                every prior release's behaviour exactly (bit-identical;
                see ``rrtmgp_test.py::TestRRTMGPHostEffectiveRadii
                .test_flag_off_matches_default_behaviour``).

                This is a CONSTRUCTOR flag, not a ``RadiationParameters``
                field, deliberately: ``RadiationParameters`` is a
                ``tree_math.struct``, which (unlike ``flax.struct
                .dataclass``) has no ``pytree_node=False`` mechanism, so a
                boolean held there would be a genuine pytree leaf that
                ``jax.jit`` traces into a 0-d array -- exactly the kind of
                value a Python ``if`` cannot branch on, defeating the point
                of a trace-time code-path selector (see
                ``RadiationParameters.defaults_truncation``'s docstring for
                the same constraint). A plain constructor attribute (this
                class's existing pattern for ``compute_cre`` and
                ``aerosol_free_interval``) IS genuinely static: it never
                becomes a pytree leaf, so ``_compute_full`` branches on it
                with an ordinary ``if`` with no retrace per call.

                An explicit flag was chosen over silently preferring
                ``clouds.r_eff_liq``/``r_eff_ice`` whenever they happen to be
                non-default: every jcm composition that writes them (RRTMGP
                itself, on the very step before this one) would then feed
                its own last-published radius back into itself the next
                solve, silently changing every existing run's results the
                moment it is composed -- the issue names both forms and
                rejects the silent one for exactly this reason.

                Fails loudly (``ValueError``, from
                :func:`~jcm.physics.radiation.cloud_optics.host_effective_radii`)
                if the host's ``clouds`` diagnostic lacks ``r_eff_liq``/
                ``r_eff_ice`` entirely, naming the actual remedy (construct
                with ``use_host_effective_radii=False``, or publish the
                fields) rather than a bare attribute-access traceback. Since
                the flag is a static, trace-time selector, this check runs
                on every ``__call__`` regardless of whether that particular
                step ends up solving or replaying a cached step
                (``jax.lax.cond`` traces both branches to build the
                conditional, and this branch is part of the trace whenever
                the flag is on) -- it cannot be silently skipped by landing
                on a cached step. It cannot detect a host that supplies the
                attributes but never actually fills them: the unfilled
                ``CloudData.zeros()`` default reads as the table's SMALLEST
                radius wherever condensate is present (the clamp raises any
                value at or below the lower bound up to it, 0 included), the
                most optically potent size, not an inert "cloud-free" one --
                a documented limit of the structural check, not an oversight
                (see :func:`~jcm.physics.radiation.cloud_optics.host_effective_radii`'s
                docstring).

                The radius is clamped to jax-rrtmgp's table range and
                zeroed where this term's own in-cloud condensate test finds
                no condensate, exactly the clamp
                :func:`~jcm.physics.radiation.cloud_optics.echam_cloud_effective_radii`
                applies to its own radius -- so the two paths are
                interchangeable from the RRTMGP solve's point of view. The
                ICE radius law is entirely the host's choice: with no
                ice-number tracer there is no ECHAM counterpart for jcm to
                defer to, so this flag does not second-guess it beyond that
                shared clamp.
            params_are_defaults: ``True`` when ``params`` are resolution
                defaults built by ``echam_physics()`` (with or without field
                overrides) rather than an object the caller supplied
                directly. Only then does :meth:`cache_coords` warn if they
                were built for another grid's truncation (#974), the same
                contract as ``SundqvistCloudFraction``.
            lw_solver: the longwave transport of the library solve.
                ``"two_stream"`` (default) is jax-rrtmgp's two-stream solver,
                which scatters cloud and aerosol. ``"noscat"`` is RTE's
                absorption-only solver (``lw_solver_noscat_oneangle``: one
                angle, secant 1/0.6096748751; cloud and aerosol enter through
                ``tau (1 - ssa)``), which is what ECHAM6's
                ``mo_lrtm_solver.f90`` does. It also solves the clear-sky
                (CRE) fluxes. The shortwave is unaffected. Selectable, not the
                default; see ``docs/source/science/radiation.md``.
            gas_optics_mode: where jax-rrtmgp evaluates the gas optics:
                ``"all_gpts"`` (default) for every g-point in one pass ahead of
                its spectral loop, ``"per_gpt"`` inside the loop. Changes no
                physics (the fluxes agree to a few float32 ulp, from XLA
                fusion). Default and ``gpt_chunk`` are the measured A100
                optimum; see the comment above :data:`GAS_OPTICS_MODES`.
            gpt_chunk: g-points the library solves per spectral-loop iteration
                (default 64, with ``use_scan``; 1 is the library's own default
                and the smallest memory footprint, 16 the largest chunk that
                adds no memory on A100). On TPU, the configured default of 64
                selects :data:`DEFAULT_TPU_GPT_CHUNK` (8); other values pass
                through unchanged. Changes no physics.
            use_scan: run the vertical recurrences as a ``lax.scan`` over
                levels (default True) instead of an unrolled chain. Together
                with ``gpt_chunk=64`` and ``gas_optics_mode="all_gpts"`` this is
                the measured A100 optimum, at +4 GiB (T63L47) / +8 GiB (T63L95)
                of peak memory over the unrolled form; the fluxes differ by at
                most 12 float32 ulp. On TPU the default chunk is 8, and the
                library's column-minor solve also caps larger chunks to what
                fits the chip's vector memory; see :data:`DEFAULT_TPU_GPT_CHUNK`.
            column_block: how the column solve is laid out; static, not a
                pytree leaf, and no effect on the physics (fluxes agree with
                the single solve to float32 rounding). An integer B solves B
                columns per device per scan step (a ``lax.map`` over blocks);
                ``None`` solves all columns in one step; ``"auto"`` (default)
                depends on the solver and the platform. For the column-minor
                solver it is one step, except on TPU, where it is
                :func:`tpu_column_steps` 128-aligned blocks. For the
                per-column solver it is B = 8 when the columns are on CPU
                devices and one ``jax.vmap`` otherwise. The platform is that of
                the model's SPMD mesh devices when one is configured
                (:meth:`cache_coords`), else ``jax.default_backend()``
                at trace time. On CPU a per-column solve is bound by cache, not
                flops: a step's working set is ``n_gpt x columns x nlev``, and
                8 columns keeps it resident (T63L47, 24 CPU devices: 9.1 s ->
                2.8 s per call; ``docs/source/design/rrtmgp_cpu_performance.md``).
                With a sharded column axis the blocks are strided across the
                devices -- each step takes B columns from every device, so the
                devices run concurrently; contiguous blocks would serialise
                them. The per-device column count must be tiled exactly, so B
                is lowered to its largest divisor <= B, and when that is the
                whole per-device count the single vmap is used. The
                ``JCM_RRTMGP_COL_CHUNKS`` memory option (see
                :func:`_maybe_chunked_vmap`) takes precedence when set.
                ``gpt_chunk`` keeps its A100-tuned default of 64 on CPU: 16 is
                faster in a standalone solve but not measurably so in the model.

        """
        self._params_user_supplied = (params is not None
                                      and not params_are_defaults)
        self.params = nnx.Param(params or RadiationParameters.default())
        # Plain Python attributes — these are static-at-trace-time so
        # the McICA seeding and the CRE branch fold into ``__call__``
        # without an extra pytree leaf.
        self._base_seed = int(base_seed)
        self._compute_cre = bool(compute_cre)
        self._use_host_effective_radii = bool(use_host_effective_radii)
        if lw_solver not in LW_SOLVERS:
            raise ValueError(
                f"lw_solver must be one of {LW_SOLVERS}, got {lw_solver!r}.")
        # Static at trace time: it selects which transport program is built.
        self._lw_solver = lw_solver
        # Static at trace time, like ``lw_solver``: both select the program.
        self._gas_optics_mode = gas_optics_mode
        self._gpt_chunk, self._use_scan = _check_library_options(
            gas_optics_mode, gpt_chunk, use_scan)
        # Static at trace time: it selects the column-loop program. The mesh
        # facts are filled by ``cache_coords`` (no mesh: one shard, and the
        # platform is read from the default backend when the solve is traced).
        self._column_block = _check_column_block(column_block)
        self._column_shards = 1
        self._column_platform = None
        # AeroCom *noa fluxes (jax-gcm#583): the aerosol-free twin of each
        # problem, solved inside the one radiation call on the shared gas
        # optics (``radiation_scheme_rrtmgp(aerosol_free=True)``). What is
        # repeated per g-point is the cell properties and the transport, so
        # the companion costs a fraction of a solve rather than a second one;
        # still a cost, so opt-in only.
        #
        # Validated through the shared helper, which echam_physics() also
        # calls so any other radiation scheme is held to the same contract
        # rather than silently ignoring the argument.
        interval = resolve_aerosol_free_interval(aerosol_free_interval)
        # A cadence locked to the solar day never samples some columns in
        # daylight; see check_cadence_precesses.
        check_cadence_precesses(
            interval, (params or RadiationParameters.default())
            .radiation_interval)
        self._aerosol_free = interval is not None
        # Between companions the aerosol EFFECT is held, not the raw
        # aerosol-free flux: the effect varies slowly, the flux does not,
        # and holding the flux would leave rsut and rsutnoa sampling
        # different step sets (measured at 0.04-0.14 W/m2 for a 2x
        # subsample — the same size as the error this is meant to avoid).
        # The twins' transports are paid on every Nth call instead of
        # every call.
        self._aerosol_free_interval = interval or 1
        self._coords_cached = False
        # Eagerly create the global RRTMGP instance now (loads netCDF
        # gas-optics + cloud-optics tables). Otherwise the first jit
        # trace of ``__call__`` triggers ``optics_factory`` from inside
        # the traced scope, and the lookup-table jnp arrays created by
        # ``load_data`` leak as ``UnexpectedTracerError`` — fatal for
        # ``output_averages=True`` runs in particular. Doing it here
        # forces a single non-traced load at term-construction time.
        _ensure_rrtmgp()

    def legacy_surface_albedo_quartet(self, vis, nir):
        """``(vis, nir)`` -> the ``(vis_dir, vis_dif, nir_dir, nir_dif)`` this
        backend would have published for them before the quartet existed
        (jax-gcm#959's checkpoint migration, ``jcm.checkpoint._DERIVED_ON_MIGRATION``).

        RRTMGP's pre-#959 surface boundary condition was a single BLENDED
        broadband scalar (``0.46*vis + 0.54*nir``, ``sfc_alb_broadband`` in
        :func:`radiation_scheme_rrtmgp`) applied to every band, both beams
        -- a fresh solve's own ``RadiationData`` still publishes exactly
        this blend in all four quartet slots whenever the per-band
        direct/diffuse inputs are omitted (see that function's ``None``
        fallback). A migrated pre-#959 carry must match, not grey two-
        stream's raw-pair convention (Codex review on PR #1125).
        """
        blend = 0.46 * vis + 0.54 * nir
        return blend, blend, blend, blend

    def legacy_effective_radii_at_solve(self, r_eff_liq, r_eff_ice):
        """``(r_eff_liq, r_eff_ice)`` -> the ``(r_eff_liq_at_solve,
        r_eff_ice_at_solve)`` this backend would have held before the
        dedicated carry existed (jax-gcm#1135's checkpoint migration,
        ``jcm.checkpoint._DERIVED_ON_MIGRATION``).

        Before this PR added the dedicated carry, RRTMGP's ``__call__``
        already published the solve's own radius onto
        ``clouds.r_eff_liq``/``r_eff_ice`` every step (the
        ``clouds_in.copy(...)`` below) and no host-radii door existed to
        write anything else there, so the two were always identical -- the
        checkpoint migration this method serves simply carries that
        identity forward rather than guessing a formula.
        """
        return r_eff_liq, r_eff_ice

    def withheld_output_keys(self) -> tuple[str, ...]:
        """Hide the ``*noa`` and clear-sky slots when no companion solve runs.

        ``RadiationData`` carries the aerosol-free and clear-sky slots in
        every configuration. With a diagnostic off they stay at their
        zero default, and publishing that turns a downstream ERFari
        (``rsut - rsutnoa``) into the entire all-sky flux — ~240 W/m2
        rather than ~-1 — in a file that otherwise looks valid
        (jax-gcm#647). Absent is honest; present-and-zero is not.

        The same trap applies to the clear-sky fluxes without
        ``compute_cre``: a zero clear-sky flux reads as a CRE equal to
        the whole all-sky flux, and as an all-zero training label for
        anything fitted against these fields.
        """
        withheld = () if self._aerosol_free else tuple(
            f"radiation.{k}_noa" for k in NOA_KEYS
        ) + tuple(
            # The persisted ratios are placeholders too without the
            # companion solve; a published 0 reads as "aerosol removes
            # the entire flux" through the fraction-based ERFari path.
            f"radiation.noa_frac_{k}" for k in NOA_KEYS
        )
        if not self._compute_cre:
            withheld += tuple(f"radiation.{k}" for k in CLEAR_SKY_KEYS)
            if self._aerosol_free:
                # The clear-sky twins exist only with ``compute_cre``: with
                # the companion on but the clear sky off, those two slots
                # and their carried fractions are the same zero
                # placeholders, and a published zero rsutcsnoa reads as a
                # clear-sky ERFari equal to the whole clear-sky flux.
                withheld += tuple(
                    f"radiation.{k}_noa" for k in NOA_KEYS if "clear" in k
                ) + tuple(
                    f"radiation.noa_frac_{k}" for k in NOA_KEYS if "clear" in k
                )
            # __call__ mirrors the clear-sky TOA fluxes onto the clouds
            # sub-struct for CRE diagnostics; without the companion solve
            # those mirrors are the same zero placeholders (the all-sky
            # mirrors stay — they are real).
            withheld += ("clouds.toa_sw_up_clear", "clouds.toa_lw_up_clear")
        return withheld

    def cache_coords(self, coords) -> None:
        """Cache per-column lat/lon (deg); check the parameters' grid.

        The grid check (#974) mirrors ``SundqvistCloudFraction.cache_coords``:
        only warns, and only for resolution-defaulted parameters (never one
        the caller supplied directly), since the parameter pytree was fixed
        at construction and is not re-resolved here.
        """
        lat, lon = column_lat_lon(coords.horizontal)
        self._lats = nnx.Variable(lat * 180.0 / jnp.pi)
        self._lons = nnx.Variable(lon * 180.0 / jnp.pi)
        self._coords_cached = True
        # The mesh the column axis is sharded over decides how the column
        # blocks are strided (``_maybe_chunked_vmap``) and whether "auto"
        # means CPU. Imported here: composable_physics imports this module's
        # package at load time.
        from jcm.physics.composable_physics import flattened_column_shard_count
        self._column_shards, self._column_platform = (
            flattened_column_shard_count(coords))
        if not self._params_user_supplied:
            check_defaults_grid(
                type(self).__name__,
                self.params.get_value().defaults_truncation, coords)

    def __call__(
        self,
        state: PhysicsState,
        diagnostics: dict,
        forcing: ForcingData,
        terrain: TerrainData,
    ) -> tuple[PhysicsTendency, dict]:
        """Compute or reuse cached RRTMGP heating rates."""
        params = self.params.get_value()
        radiation = diagnostics["radiation"]
        clouds_in = diagnostics["clouds"]
        # The published radii are a DIAGNOSTIC of the radius this term
        # radiated with, never an input to it: a solve forms its radii from
        # the current state (``radiation_effective_radii``, or the host's
        # own law under ``use_host_effective_radii=True``), and a cached
        # step reports the radii of the solve its heating came from.
        #
        # That "last solve" value is read from ``radiation.r_eff_liq_at_solve``
        # / ``r_eff_ice_at_solve`` (the radiation term's OWN carry,
        # ``RadiationData``), never from ``clouds_in.r_eff_liq``/``r_eff_ice``:
        # in host mode a host writes a FRESH, un-clamped radius to the
        # ``clouds`` diagnostic every step as ITS OWN input channel,
        # regardless of whether this term is solving this step, so that
        # field no longer reliably holds "the last solve's own output"
        # (jax-gcm#1135 review finding). In the default (non-host) path
        # these two sources always agree -- nothing else ever writes
        # ``clouds.r_eff_liq``/``r_eff_ice`` -- so reading the dedicated
        # carry instead changes nothing there; it only fixes host mode.
        radii_at_last_solve = (radiation.r_eff_liq_at_solve,
                               radiation.r_eff_ice_at_solve)

        def _compute():
            _tend, rad, radii = self._compute_full(
                state, diagnostics, forcing, terrain, params)
            # Pin the compute branch to the carry's leaf dtypes: under
            # jax_enable_x64 (e.g. driving this scheme from a float64
            # dycore with float32 physics state) some strong table
            # constants promote a subset of the freshly-computed leaves
            # to float64, and the two lax.cond branches would fail to
            # type-check against the uniform-dtype cached carry.
            rad = jax.tree.map(lambda n, o: n.astype(o.dtype), rad, radiation)
            radii = jax.tree.map(
                lambda n, o: n.reshape(o.shape).astype(o.dtype),
                radii, radii_at_last_solve)
            return rad, radii

        def _use_cached():
            return radiation, radii_at_last_solve

        solved = radiation_should_compute(diagnostics, params)
        if jax.default_backend() == "mps" and not has_tracer(
            solved, state, diagnostics, forcing, params,
        ):
            if self._use_host_effective_radii and (
                not hasattr(clouds_in, "r_eff_liq")
                or not hasattr(clouds_in, "r_eff_ice")
            ):
                host_effective_radii(
                    clouds_in,
                    state.temperature,
                    state.temperature,
                    state.temperature,
                    params.cld_frac_min,
                )
            solved_bool = bool(solved)
            new_radiation, (r_eff_liq, r_eff_ice) = (
                _compute() if solved_bool else _use_cached()
            )
            tendency, new_radiation, clouds = _replay_radiation_step_jit(
                new_radiation,
                radiation.step,
                clouds_in,
                r_eff_liq,
                r_eff_ice,
                forcing.solar,
                self._lons.get_value(),
                self._lats.get_value(),
                params.solar_constant,
                temp_shape=state.temperature.shape,
                temp_dtype=state.temperature.dtype,
            )
            return tendency, hold_land_albedo(
                {**diagnostics, "radiation": new_radiation, "clouds": clouds},
                solved_bool,
            )
        new_radiation, (r_eff_liq, r_eff_ice) = jax.lax.cond(
            solved, _compute, _use_cached,
        )
        # The shortwave of EVERY step, solve or replay, is the carried
        # transmissivity times the sun of this step (ECHAM ``zi0 * trsol``),
        # and the heating the temperature tendency applies is rebuilt from it
        # the same way -- one contract, no per-branch tendency.
        new_radiation = apply_insolation(
            new_radiation, forcing.solar, self._lons.get_value(),
            self._lats.get_value(), params.solar_constant)
        tendency = cached_radiation_tendency(
            new_radiation, state.temperature.shape)
        tendency = jax.tree.map(
            lambda t: t.astype(state.temperature.dtype), tendency)
        # Advance the radiation-local step counter on every call (both
        # compute and cached paths). The McICA seed in ``_compute_full``
        # folds this counter in for per-(step, column) reproducibility,
        # so the increment must happen even on cached steps to keep the
        # sub-column sequence aligned with the chosen sub-stepping cadence.
        new_radiation = new_radiation.copy(step=radiation.step + 1)
        # Mirror the all-sky and clear-sky TOA fluxes onto the
        # ``"clouds"`` sub-struct for cloud-radiative-effect diagnostics.
        clouds = clouds_in.copy(
            toa_sw_up_all=new_radiation.toa_sw_up,
            toa_sw_up_clear=new_radiation.toa_sw_up_clear,
            toa_lw_up_all=new_radiation.toa_lw_up,
            toa_lw_up_clear=new_radiation.toa_lw_up_clear,
            r_eff_liq=r_eff_liq,
            r_eff_ice=r_eff_ice,
        )
        return tendency, hold_land_albedo({
            **diagnostics, "radiation": new_radiation, "clouds": clouds,
        }, solved)

    def _compute_full(
        self,
        state,
        diagnostics,
        forcing,
        terrain,
        params,
        *,
        sw_window_steps: int = 0,
    ):
        """Run the full RRTMGP scheme.

        Returns ``(tendency, RadiationData, (r_eff_liq_um, r_eff_ice_um))``,
        the radii ``(nlev, ncols)`` being the ones the solve used.
        """
        nlev, ncols = state.temperature.shape

        latitudes = self._lats.get_value()
        longitudes = self._lons.get_value()
        # Scalar radiation step counter + per-column index drive the McICA seed
        # via ``mcica.column_key`` inside the solve (see
        # ``_col_minor_prep_impl`` / ``radiation_scheme_rrtmgp``). The counter
        # lives on the radiation carry slot, advanced in ``__call__`` after the
        # compute-vs-cache cond.
        model_step = diagnostics["radiation"].step
        aerosol_in = diagnostics["aerosol"]
        n_bnd_sw = aerosol_in.aod_sw_per_band.shape[0]
        n_bnd_lw = aerosol_in.aod_lw_per_band.shape[0]
        base_seed = self._base_seed
        compute_cre = self._compute_cre
        # Where the columns live decides the layout defaults below: the mesh's
        # platform when the model is sharded, else the default backend.
        platform = self._column_platform or jax.default_backend()
        gpt_chunk = self._gpt_chunk
        if platform == "tpu" and gpt_chunk == DEFAULT_GPT_CHUNK:
            gpt_chunk = DEFAULT_TPU_GPT_CHUNK
        # The library's column-minor entry point places the gas optics ahead of
        # a scanned, chunked spectral loop; any other placement the user selects
        # is solved by the per-column scheme. So is a column axis sharded over
        # several CPU devices: there the per-column blocks of ``column_block``
        # are the measured optimum
        # (``docs/source/design/rrtmgp_cpu_performance.md``) and the
        # column-minor solve has not been measured.
        column_minor = (
            self._gas_optics_mode == "all_gpts" and self._use_scan
            and gpt_chunk > 1
            and not (platform == "cpu" and self._column_shards > 1))

        # On Metal the host-side prep (cloud fields, radii, gases, surface
        # optics) is one jitted function, ``_term_col_minor_prep_jit``, and the
        # solve is the column-minor one, ``sw_window_steps`` letting it skip
        # columns that stay dark for the whole radiation window. Traced inputs
        # (gradients, an outer jit) take the general path below.
        use_mps_prep = (
            column_minor
            and jax.default_backend() == "mps"
            and not has_tracer(state, diagnostics, forcing, params)
        )
        if use_mps_prep:
            if self._use_host_effective_radii and (
                not hasattr(diagnostics["clouds"], "r_eff_liq")
                or not hasattr(diagnostics["clouds"], "r_eff_ice")
            ):
                host_effective_radii(
                    diagnostics["clouds"],
                    state.temperature, state.temperature, state.temperature,
                    params.cld_frac_min,
                )
            sub_diag = {
                k: diagnostics[k]
                for k in (
                    "_dt_seconds", "pressure_full", "air_density",
                    "clouds", "chemistry", "surface", "radiation",
                    "aerosol", "land", "convection", SURFACE_OPTICS_KEY,
                )
                if k in diagnostics
            }
            (
                solar, column_indices, cloud_water, cloud_ice, cloud_fraction,
                cloud_fraction_raw, r_eff_liq_um, r_eff_ice_um,
                ozone_vmr, co2_3d, ch4_3d, n2o_3d,
                surface_temperature_col, surface_albedo_vis_col,
                surface_albedo_nir_col, surface_emissivity_col,
                surface_albedo_vis_dir_col, surface_albedo_vis_dif_col,
                surface_albedo_nir_dir_col, surface_albedo_nir_dif_col,
                aerosol_sw, aerosol_lw, conv_type,
            ) = _term_col_minor_prep_jit(
                state, sub_diag, forcing, terrain, params,
                nlev=nlev, ncols=ncols,
                use_host_radii=self._use_host_effective_radii,
                n_bnd_sw=n_bnd_sw, n_bnd_lw=n_bnd_lw,
            )
            # ``lw_solver`` and ``gpt_chunk`` are static configuration bound by
            # keyword, not mapped operands, so they stay out of ``_in_axes``.
            scheme = functools.partial(
                _radiation_col_minor_rrtmgp,
                lw_solver=self._lw_solver,
                gpt_chunk=gpt_chunk,
                solve_geometry=True,
                sw_window_solar=forcing.solar,
                sw_window_dt=diagnostics["_dt_seconds"],
                sw_window_steps=sw_window_steps,
            )
            # Mapped over the trailing column axis, or passed whole (None).
            _in_axes = (
                -1, -1, -1, -1, -1,
                -1, -1, -1, -1,
                -1, -1, -1, -1,
                None, -1, -1,          # solar, latitude, longitude
                None, -1, -1,          # params, aerosol_sw, aerosol_lw
                -1, None, None, None,  # col_index, model_step, base_seed, cre
                -1, -1, -1, -1,        # ozone_vmr, co2_vmr, ch4_vmr, n2o_vmr
                -1, -1,                # r_eff_liq_um, r_eff_ice_um
                -1,                    # convection_type
                -1,                    # cloud_fraction_raw
                -1, -1, -1, -1,        # per-band albedo dir/dif quartet (#959)
            )
            solve_args = (
                state.temperature, state.specific_humidity,
                diagnostics["pressure_full"], diagnostics["pressure_half"],
                diagnostics["layer_thickness"], diagnostics["air_density"],
                cloud_water, cloud_ice, cloud_fraction,
                surface_temperature_col, surface_albedo_vis_col,
                surface_albedo_nir_col, surface_emissivity_col,
                solar, latitudes, longitudes,
                params, aerosol_sw, aerosol_lw, column_indices,
                model_step, base_seed, compute_cre,
                ozone_vmr, co2_3d, ch4_3d, n2o_3d,
                r_eff_liq_um, r_eff_ice_um,
                conv_type,
                cloud_fraction_raw,
                surface_albedo_vis_dir_col, surface_albedo_vis_dif_col,
                surface_albedo_nir_dir_col, surface_albedo_nir_dif_col,
            )

            def _solve(aerosol_free: bool):
                """Run the column solve, with or without the aerosol-free twins."""
                return _maybe_blocked_col_minor(
                    functools.partial(scheme, aerosol_free=aerosol_free),
                    _in_axes, column_block=self._column_block,
                    n_shards=self._column_shards, platform=platform,
                )(*solve_args)

            # Profiles come back ``(nlev, ncols)`` already.
            _prof = lambda a: a  # noqa: E731
        else:
            # The solve is made at the middle of the radiation interval, as ECHAM
            # does (``solve_solar_geometry``); every step's own sun is re-applied
            # to the transmissivities it yields (``apply_insolation``).
            solar = solve_solar_geometry(
                forcing.solar, diagnostics["_dt_seconds"], params)
            column_indices = jnp.arange(ncols, dtype=jnp.int32)

            cloud_water, cloud_ice, cloud_fraction = radiation_cloud_fields(
                state, diagnostics,
            )
            # The cover BEFORE ``radiation_cloud_fields``'s condensate mask, for
            # the mask's derivative only (#973) -- the SAME diagnosed cover
            # ``radiation_cloud_fields`` itself reads to build the masked
            # ``cloud_fraction`` above.
            cloud_fraction_raw = diagnostics["clouds"].cloud_fraction
            # Droplet and crystal effective radii from THIS step's state, formed
            # the way ECHAM's radiation forms them inside its own call
            # (mo_cloud_optics.f90::cloud_optics); see radiation_effective_radii
            # for the inputs and their time levels.
            # ``self._use_host_effective_radii`` is a plain constructor
            # attribute (never a pytree leaf, see its docstring), so this ``if``
            # is a genuine trace-time branch, not a per-call dispatch: a host
            # (jax-les, jax-gcm#1135) supplies its own radii on
            # ``diagnostics["clouds"]`` instead of letting jcm form them from
            # qnc/qni or the prescribed profile.
            if self._use_host_effective_radii:
                r_eff_liq_um, r_eff_ice_um = host_effective_radii(
                    diagnostics["clouds"],
                    cloud_water, cloud_ice, cloud_fraction, params.cld_frac_min,
                    cloud_fraction_raw=cloud_fraction_raw,
                )
            else:
                r_eff_liq_um, r_eff_ice_um = radiation_effective_radii(
                    state, diagnostics, forcing, terrain,
                    cloud_water, cloud_ice, cloud_fraction, params.cld_frac_min,
                    cloud_fraction_raw=cloud_fraction_raw,
                )

            # Greenhouse-gas sourcing (all converted ppmv -> mole fraction here):
            #   O3, CH4  <- the chemistry diagnostic (O3 analytic/climatology; CH4
            #               forcing-seeded then evolved by the methane-loss scheme)
            #   CO2, N2O <- prescribed forcings read straight from ForcingData
            # Radiation never reads a GHG concentration from its own parameters,
            # and never lets a value be silently redeclared.
            chemistry = diagnostics["chemistry"]
            ozone_vmr, ch4_vmr, co2_vmr, n2o_vmr = (
                _greenhouse_gas_mole_fractions(chemistry, forcing)
            )

            surface_temperature_col = (
                diagnostics["surface"].surface_temperature.reshape(ncols)
            )
            (surface_albedo_vis_col, surface_albedo_nir_col,
             surface_emissivity_col) = surface_optics_for_solve(diagnostics, ncols)
            # Per-band direct/diffuse quartet (jax-gcm#959): falls back to the
            # broadband pair in both slots when the boundary-condition term
            # published no quartet (see ``surface_optics_bands_for_solve``).
            (surface_albedo_vis_dir_col, surface_albedo_vis_dif_col,
             surface_albedo_nir_dir_col,
             surface_albedo_nir_dif_col) = surface_optics_bands_for_solve(
                diagnostics, ncols)

            if column_minor:
                # Everything stays in the term's own ``(nlev, ncols)`` layout;
                # the per-band aerosol optics are already
                # ``(n_bnd, nlev, ncols)``.
                def _per_band(arr, n_bnd):
                    return arr.reshape(n_bnd, nlev, ncols)

                aerosol_sw = dict(
                    optical_depth=_per_band(aerosol_in.aod_sw_per_band, n_bnd_sw),
                    ssa=_per_band(aerosol_in.ssa_sw_per_band, n_bnd_sw),
                    asymmetry_factor=_per_band(
                        aerosol_in.asy_sw_per_band, n_bnd_sw),
                )
                aerosol_lw = dict(
                    optical_depth=_per_band(aerosol_in.aod_lw_per_band, n_bnd_lw),
                    ssa=_per_band(aerosol_in.ssa_lw_per_band, n_bnd_lw),
                    asymmetry_factor=_per_band(
                        aerosol_in.asy_lw_per_band, n_bnd_lw),
                ) if n_bnd_lw > 0 else None
                scheme = functools.partial(
                    _radiation_col_minor_rrtmgp, lw_solver=self._lw_solver,
                    gpt_chunk=gpt_chunk, solve_geometry=True)
                # Mapped over the trailing column axis, or passed whole (None).
                _in_axes = (
                    -1, -1, -1, -1, -1,
                    -1, -1, -1, -1,
                    -1, -1, -1, -1,
                    None, -1, -1,          # solar, latitude, longitude
                    None, -1, -1,          # params, aerosol_sw, aerosol_lw
                    -1, None, None, None,  # col_index, model_step, base_seed, cre
                    -1, -1, -1, -1,        # ozone_vmr, co2_vmr, ch4_vmr, n2o_vmr
                    -1, -1,                # r_eff_liq_um, r_eff_ice_um
                    -1,                    # convection_type
                    -1,                    # cloud_fraction_raw
                    -1, -1, -1, -1,        # per-band albedo dir/dif quartet (#959)
                )
                solve_args = (
                    state.temperature, state.specific_humidity,
                    diagnostics["pressure_full"], diagnostics["pressure_half"],
                    diagnostics["layer_thickness"], diagnostics["air_density"],
                    cloud_water, cloud_ice, cloud_fraction,
                    surface_temperature_col, surface_albedo_vis_col,
                    surface_albedo_nir_col, surface_emissivity_col,
                    solar, latitudes, longitudes,
                    params, aerosol_sw, aerosol_lw, column_indices,
                    model_step, base_seed, compute_cre,
                    ozone_vmr,
                    jnp.broadcast_to(co2_vmr, (nlev, ncols)),
                    jnp.broadcast_to(ch4_vmr, (nlev, ncols)),
                    jnp.broadcast_to(n2o_vmr, (nlev, ncols)),
                    r_eff_liq_um, r_eff_ice_um,
                    # Previous step's convective type: selects the liquid
                    # inhomogeneity factor (ECHAM radiation reads the lagged
                    # rtype).
                    lagged_convection_type(diagnostics, ncols),
                    cloud_fraction_raw,
                    surface_albedo_vis_dir_col, surface_albedo_vis_dif_col,
                    surface_albedo_nir_dir_col, surface_albedo_nir_dif_col,
                )

                def _solve(aerosol_free: bool):
                    """Run the column solve, with or without the aerosol-free twins."""
                    return _maybe_blocked_col_minor(
                        functools.partial(scheme, aerosol_free=aerosol_free),
                        _in_axes, column_block=self._column_block,
                        n_shards=self._column_shards, platform=platform,
                    )(*solve_args)

                # Profiles come back ``(nlev, ncols)`` already.
                _prof = lambda a: a  # noqa: E731
            else:
                # Per-SW-band fields are ``(n_bnd_sw, nlev, ncols)`` from
                # MACv2-SP; transpose to ``(ncols, n_bnd_sw, nlev)`` so the
                # column axis is leading (vmap-friendly).
                def _per_band_to_col(arr, n_bnd):
                    """(n_bnd, nlev, ncols) → (ncols, n_bnd, nlev) for the column vmap."""
                    return arr.reshape(n_bnd, nlev, ncols).transpose(2, 0, 1)

                aerosol_for_vmap = aerosol_in.copy(
                    aod_profile=aerosol_in.aod_profile.reshape(nlev, ncols).T,
                    ssa_profile=aerosol_in.ssa_profile.reshape(nlev, ncols).T,
                    asy_profile=aerosol_in.asy_profile.reshape(nlev, ncols).T,
                    cdnc_factor=aerosol_in.cdnc_factor.reshape(ncols),
                    aod_total=aerosol_in.aod_total.reshape(ncols),
                    aod_anthropogenic=aerosol_in.aod_anthropogenic.reshape(ncols),
                    aod_background=aerosol_in.aod_background.reshape(ncols),
                    angstrom=aerosol_in.angstrom.reshape(ncols),
                    aod_sw_per_band=_per_band_to_col(aerosol_in.aod_sw_per_band, n_bnd_sw),
                    ssa_sw_per_band=_per_band_to_col(aerosol_in.ssa_sw_per_band, n_bnd_sw),
                    asy_sw_per_band=_per_band_to_col(aerosol_in.asy_sw_per_band, n_bnd_sw),
                    aod_lw_per_band=_per_band_to_col(aerosol_in.aod_lw_per_band, n_bnd_lw),
                    ssa_lw_per_band=_per_band_to_col(aerosol_in.ssa_lw_per_band, n_bnd_lw),
                    asy_lw_per_band=_per_band_to_col(aerosol_in.asy_lw_per_band, n_bnd_lw),
                )

                # Column-leading inputs for the vmap. The jax-rrtmgp #8 fix
                # keeps the gas-optics tables shared operands under the column
                # vmap, so the per-column working set is tiny (~1.5 GB at
                # T63L47) and no chunking is needed: radiation vmaps over
                # columns like the rest of the physics. ``aerosol_for_vmap`` is
                # already column-leading; add Nccn.
                def lev_to_col(a):
                    """(nlev, ncols) → (ncols, nlev) for the leading column vmap."""
                    return a.T

                aerosol_col = aerosol_for_vmap.copy(Nccn=aerosol_in.Nccn.reshape(ncols))

                cols = dict(
                    temperature=lev_to_col(state.temperature),
                    specific_humidity=lev_to_col(state.specific_humidity),
                    pressure_full=lev_to_col(diagnostics["pressure_full"]),
                    pressure_half=lev_to_col(diagnostics["pressure_half"]),
                    layer_thickness=lev_to_col(diagnostics["layer_thickness"]),
                    air_density=lev_to_col(diagnostics["air_density"]),
                    cloud_water=lev_to_col(cloud_water),
                    cloud_ice=lev_to_col(cloud_ice),
                    cloud_fraction=lev_to_col(cloud_fraction),
                    cloud_fraction_raw=lev_to_col(cloud_fraction_raw),
                    surface_temperature=surface_temperature_col,
                    surface_albedo_vis=surface_albedo_vis_col,
                    surface_albedo_nir=surface_albedo_nir_col,
                    surface_emissivity=surface_emissivity_col,
                    surface_albedo_vis_dir=surface_albedo_vis_dir_col,
                    surface_albedo_vis_dif=surface_albedo_vis_dif_col,
                    surface_albedo_nir_dir=surface_albedo_nir_dir_col,
                    surface_albedo_nir_dif=surface_albedo_nir_dif_col,
                    latitudes=latitudes,
                    longitudes=longitudes,
                    aerosol=aerosol_col,
                    column_indices=column_indices,
                    ozone_vmr=lev_to_col(ozone_vmr),
                    co2_vmr=lev_to_col(jnp.broadcast_to(co2_vmr, (nlev, ncols))),
                    ch4_vmr=lev_to_col(jnp.broadcast_to(ch4_vmr, (nlev, ncols))),
                    n2o_vmr=lev_to_col(jnp.broadcast_to(n2o_vmr, (nlev, ncols))),
                    r_eff_liq_um=lev_to_col(r_eff_liq_um),
                    r_eff_ice_um=lev_to_col(r_eff_ice_um),
                    # Previous step's convective type: selects the liquid
                    # inhomogeneity factor (ECHAM radiation reads the lagged
                    # rtype).
                    convection_type=lagged_convection_type(diagnostics, ncols),
                )

                # A day/night split (solve the dark ~half LW-only, skip its
                # shortwave) is bit-identical but ~25 % slower at T63L47 on
                # CUDA/CPU: with the gas-optics gather fixed the SW solve is no
                # longer the bottleneck, so the gather/scatter outweighs the
                # skipped work. All columns are therefore solved together, as one
                # vmap or in column blocks (``column_block``). The Metal path
                # (``sw_window_steps``, mps only) does skip columns that stay
                # dark for the whole radiation window; that is exact, because
                # their shortwave is zero at every replay step.
                # ``lw_solver``, ``gas_optics_mode``, ``gpt_chunk`` and
                # ``use_scan`` are bound by keyword rather than threaded through
                # ``_in_axes``: they are static configuration, not mapped
                # operands.
                scheme = functools.partial(
                    radiation_scheme_rrtmgp, lw_solver=self._lw_solver,
                    gas_optics_mode=self._gas_optics_mode,
                    gpt_chunk=gpt_chunk, use_scan=self._use_scan,
                    solve_geometry=True)
                _in_axes = (
                    0, 0, 0, 0, 0,
                    0, 0, 0, 0,
                    0, 0, 0, 0,
                    None, 0, 0,
                    None, 0,
                    0, None, None, None,  # col_index, model_step, base_seed, cre
                    0, 0, 0, 0,          # ozone_vmr, co2_vmr, ch4_vmr, n2o_vmr
                    0, 0,                # r_eff_liq_um, r_eff_ice_um
                    0,                   # convection_type
                    0,                   # cloud_fraction_raw
                    0, 0, 0, 0,          # per-band albedo dir/dif quartet (#959)
                )
                solve_args = (
                    cols["temperature"], cols["specific_humidity"],
                    cols["pressure_full"], cols["pressure_half"],
                    cols["layer_thickness"], cols["air_density"],
                    cols["cloud_water"], cols["cloud_ice"], cols["cloud_fraction"],
                    cols["surface_temperature"], cols["surface_albedo_vis"],
                    cols["surface_albedo_nir"], cols["surface_emissivity"],
                    solar, cols["latitudes"], cols["longitudes"],
                    params, cols["aerosol"], cols["column_indices"],
                    model_step, base_seed, compute_cre,
                    cols["ozone_vmr"], cols["co2_vmr"], cols["ch4_vmr"], cols["n2o_vmr"],
                    cols["r_eff_liq_um"], cols["r_eff_ice_um"],
                    cols["convection_type"],
                    cols["cloud_fraction_raw"],
                    cols["surface_albedo_vis_dir"], cols["surface_albedo_vis_dif"],
                    cols["surface_albedo_nir_dir"], cols["surface_albedo_nir_dif"],
                )

                def _solve(aerosol_free: bool):
                    """Run the column solve, with or without the aerosol-free twins."""
                    return _maybe_chunked_vmap(
                        functools.partial(scheme, aerosol_free=aerosol_free), _in_axes,
                        column_block=self._column_block, n_shards=self._column_shards,
                        on_cpu=platform == "cpu",
                    )(*solve_args)

                # The vmapped profiles are column-leading ``(ncols, nlev)``.
                _prof = lambda a: a.T  # noqa: E731

        # AeroCom *noa fluxes (jax-gcm#583) come out of the same solve as the
        # all-sky ones (``radiation_scheme_rrtmgp(aerosol_free=True)``: the
        # library solves the aerosol-free twins in the same g-point loop).
        # With a companion interval N > 1 the solve WITH the twins runs on
        # every Nth radiation call and the plain solve on the others, under a
        # ``lax.cond`` so only one runs per step; both programs are compiled.
        # Between companions the aerosol EFFECT is held as a fraction of the
        # all-sky flux (see below).
        if self._aerosol_free and self._aerosol_free_interval > 1:
            dt_s = diagnostics["_dt_seconds"]
            spc = jnp.where(
                params.radiation_interval > 0,
                jnp.int32(jnp.round(params.radiation_interval / dt_s)),
                jnp.int32(1),
            )
            rad_call = model_step // spc
            is_companion = jnp.mod(rad_call, self._aerosol_free_interval) == 0
            if (
                jax.default_backend() == "mps"
                and not isinstance(is_companion, jax.core.Tracer)
            ):
                tendencies_vmapped, diagnostics_vmapped = (
                    _solve(True) if bool(is_companion) else _solve(False)
                )
            else:
                tendencies_vmapped, diagnostics_vmapped = jax.lax.cond(
                    is_companion, lambda: _solve(True), lambda: _solve(False),
                )
        else:
            tendencies_vmapped, diagnostics_vmapped = _solve(self._aerosol_free)

        _fresh_toa = dict(
            toa_sw_up=_column_vector_rrtmgp(diagnostics_vmapped.toa_sw_up, ncols),
            toa_lw_up=_column_vector_rrtmgp(diagnostics_vmapped.toa_lw_up, ncols),
            toa_sw_up_clear=_column_vector_rrtmgp(
                diagnostics_vmapped.toa_sw_up_clear, ncols),
            toa_lw_up_clear=_column_vector_rrtmgp(
                diagnostics_vmapped.toa_lw_up_clear, ncols),
        )

        if self._aerosol_free:
            all_sky = _fresh_toa
            _KEYS = NOA_KEYS
            _FRAC_FIELDS = tuple(f"noa_frac_{k}" for k in _KEYS)
            # The twins of this call, from the solve above: the solved values
            # on a companion step, zeros on a held one.
            solved = tuple(
                _column_vector_rrtmgp(getattr(diagnostics_vmapped, f"{k}_noa"),
                                      ncols)
                for k in _KEYS)

            if self._aerosol_free_interval > 1:
                # Between companions carry the aerosol EFFECT forward and apply
                # it to the FRESH all-sky flux, so the pair always refers to
                # the same state and rsut/rsutnoa never sample different step
                # sets.
                fresh = tuple(_fresh_toa[k] for k in _KEYS)
                prev_frac = tuple(getattr(diagnostics["radiation"], f)
                                  for f in _FRAC_FIELDS)

                # The two branches must return identical dtypes, and mixing
                # the solve's flux dtype with the carried fraction's dtype
                # (which differ under jax_enable_x64: the solve returns the
                # fluxes in its own working precision, the fraction slot is
                # whatever the carry holds) promotes in one branch only. So
                # each *noa flux is pinned to the dtype of the fresh all-sky
                # flux it stands in for, and each fraction to the dtype of
                # its carried slot.
                def _companion():
                    """Take the solved twins; refresh the stored fraction."""
                    fracs = [
                        update_effect_fraction(_fresh_toa[k], noa_v,
                                               prev_frac[i]
                                               ).astype(prev_frac[i].dtype)
                        for i, (k, noa_v) in enumerate(zip(_KEYS, solved))
                    ]
                    vals = tuple(v.astype(f.dtype)
                                 for v, f in zip(solved, fresh))
                    return vals, tuple(fracs)

                def _held():
                    """Re-apply the stored fraction to the fresh all-sky flux.

                    The fraction passes through untouched, which is why it is
                    carried explicitly: deriving it back out of the flux slots
                    fails once those slots are zero, and a companion landing
                    on a dark column would then report no aerosol effect for
                    the rest of the interval — including after sunrise.
                    """
                    held = hold_all(fresh, prev_frac)
                    return (tuple(h.astype(f.dtype) for h, f in zip(held, fresh)),
                            prev_frac)

                if (
                    jax.default_backend() == "mps"
                    and not isinstance(is_companion, jax.core.Tracer)
                ):
                    noa_vals, new_frac = (
                        _companion() if bool(is_companion) else _held()
                    )
                else:
                    noa_vals, new_frac = jax.lax.cond(
                        is_companion, _companion, _held,
                    )
                frac_out = dict(zip(_FRAC_FIELDS, new_frac))
            else:
                noa_vals = solved
                # Only `paired` carries a fraction; every other mode
                # solves fresh, so leave the slots at zero.
                frac_out = {f: jnp.zeros((ncols,))
                            for f in (f"noa_frac_{k}" for k in NOA_KEYS)}

            noa = {f"{k}_noa": v for k, v in zip(_KEYS, noa_vals)}
            noa.update(frac_out)
        else:
            all_sky = _fresh_toa
            zero_col = jnp.zeros((ncols,))
            noa = dict(
                toa_sw_up_noa=zero_col, toa_lw_up_noa=zero_col,
                toa_sw_up_clear_noa=zero_col, toa_lw_up_clear_noa=zero_col,
                **{f"noa_frac_{k}": zero_col for k in NOA_KEYS},
            )

        # The solve has already summed over g-points, so a flux profile is
        # one value per column and interface; ``_prof`` brings it to
        # ``(nlev+1, ncols)`` from whichever layout the solver returned (DO
        # NOT use the grey path's transpose+sum, there is no band axis left).
        rad_out = RadiationData(
            **noa,
            cos_zenith=_column_vector_rrtmgp(diagnostics_vmapped.cos_zenith, ncols),
            surface_albedo_vis=_column_vector_rrtmgp(
                diagnostics_vmapped.surface_albedo_vis, ncols,
            ),
            surface_albedo_nir=_column_vector_rrtmgp(
                diagnostics_vmapped.surface_albedo_nir, ncols,
            ),
            surface_emissivity=_column_vector_rrtmgp(
                diagnostics_vmapped.surface_emissivity, ncols,
            ),
            surface_albedo_vis_dir=_column_vector_rrtmgp(
                diagnostics_vmapped.surface_albedo_vis_dir, ncols,
            ),
            surface_albedo_vis_dif=_column_vector_rrtmgp(
                diagnostics_vmapped.surface_albedo_vis_dif, ncols,
            ),
            surface_albedo_nir_dir=_column_vector_rrtmgp(
                diagnostics_vmapped.surface_albedo_nir_dir, ncols,
            ),
            surface_albedo_nir_dif=_column_vector_rrtmgp(
                diagnostics_vmapped.surface_albedo_nir_dif, ncols,
            ),
            sw_flux_up=_prof(diagnostics_vmapped.sw_flux_up),
            sw_flux_down=_prof(diagnostics_vmapped.sw_flux_down),
            sw_heating_rate=_prof(tendencies_vmapped.shortwave_heating),
            lw_flux_up=_prof(diagnostics_vmapped.lw_flux_up),
            lw_flux_down=_prof(diagnostics_vmapped.lw_flux_down),
            lw_heating_rate=_prof(tendencies_vmapped.longwave_heating),
            sw_flux_up_clear=_prof(diagnostics_vmapped.sw_flux_up_clear),
            sw_flux_down_clear=_prof(diagnostics_vmapped.sw_flux_down_clear),
            lw_flux_up_clear=_prof(diagnostics_vmapped.lw_flux_up_clear),
            lw_flux_down_clear=_prof(diagnostics_vmapped.lw_flux_down_clear),
            surface_sw_down=_column_vector_rrtmgp(
                diagnostics_vmapped.surface_sw_down, ncols,
            ),
            surface_lw_down=_column_vector_rrtmgp(
                diagnostics_vmapped.surface_lw_down, ncols,
            ),
            surface_sw_up=_column_vector_rrtmgp(
                diagnostics_vmapped.surface_sw_up, ncols,
            ),
            surface_lw_up=_column_vector_rrtmgp(
                diagnostics_vmapped.surface_lw_up, ncols,
            ),
            **all_sky,
            toa_sw_down=_column_vector_rrtmgp(
                diagnostics_vmapped.toa_sw_down, ncols,
            ),
            total_cloud_cover=_column_vector_rrtmgp(
                diagnostics_vmapped.total_cloud_cover, ncols,
            ),
            total_cloud_cover_tau=_column_vector_rrtmgp(
                diagnostics_vmapped.total_cloud_cover_tau, ncols,
            ),
            # The radii THIS solve actually used (fresh from the state, or
            # the host, depending on ``use_host_effective_radii`` --
            # ``r_eff_liq_um``/``r_eff_ice_um`` are already the exact
            # values ``__call__`` publishes as ``clouds.r_eff_liq``/
            # ``r_eff_ice`` on this solve). Stored on the carry so a LATER
            # cached step can report them without re-reading
            # ``clouds.r_eff_liq``/``r_eff_ice`` -- a host may be writing
            # fresh, unclamped values there every step regardless of
            # whether this term is solving (jax-gcm#1135 review finding).
            r_eff_liq_at_solve=r_eff_liq_um,
            r_eff_ice_at_solve=r_eff_ice_um,
            # Placeholder — the enclosing ``__call__`` overwrites
            # ``step`` after the compute-vs-cache cond.
            step=jnp.int32(0),
        )

        tendency = PhysicsTendency(
            u_wind=jnp.zeros((nlev, ncols)),
            v_wind=jnp.zeros((nlev, ncols)),
            temperature=_prof(tendencies_vmapped.temperature_tendency),
            specific_humidity=jnp.zeros((nlev, ncols)),
            tracers={},
        )
        trans_fn = (
            _sw_solve_to_transmissivity_jit
            if (
                jax.default_backend() == "mps"
                and not isinstance(state.temperature, jax.core.Tracer)
            )
            else sw_solve_to_transmissivity
        )
        return tendency, trans_fn(rad_out), (
            r_eff_liq_um, r_eff_ice_um)

    def _call_mps_mlx(
        self,
        *,
        vec_state,
        state_tr_mx,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        acc_tr_mx,
        stale_in_jax,
        mlx_ctx,
        tr_idx_map,
        dyn_diag,
        dt_seconds,
        forcing,
        terrain,
        mps_dev,
    ):
        """Stall-free MPS entrypoint using host-tracked ``rad_step_int``."""
        del state_tr_mx, stale_in_jax, tr_idx_map, mps_dev
        if vec_state.temperature.ndim != 2:
            return None
        params = self.params.get_value()
        radiation = dyn_diag["radiation"]
        clouds_in = dyn_diag["clouds"]
        radii_at_last_solve = (
            radiation.r_eff_liq_at_solve,
            radiation.r_eff_ice_at_solve,
        )
        if self._use_host_effective_radii and (
            not hasattr(clouds_in, "r_eff_liq")
            or not hasattr(clouds_in, "r_eff_ice")
        ):
            host_effective_radii(
                clouds_in,
                vec_state.temperature,
                vec_state.temperature,
                vec_state.temperature,
                params.cld_frac_min,
            )

        rs_host = mlx_ctx.get("rad_step_int")
        interval_f = _cached_rad_scalar_f(params.radiation_interval)
        if rs_host is not None:
            spc = (
                int(round(interval_f / float(dt_seconds)))
                if interval_f > 0.0
                else 1
            )
            solved_bool = (int(rs_host) % spc == 0) if spc > 0 else bool(
                radiation_should_compute(
                    {**dyn_diag, "_dt_seconds": jnp.asarray(dt_seconds, jnp.float32)},
                    params,
                )
            )
        else:
            solved_bool = bool(
                radiation_should_compute(
                    {**dyn_diag, "_dt_seconds": jnp.asarray(dt_seconds, jnp.float32)},
                    params,
                )
            )

        if solved_bool:
            sub_diag = {
                **dyn_diag,
                "_dt_seconds": jnp.asarray(dt_seconds, jnp.float32),
            }
            sw_win_steps = 0
            if rs_host is not None:
                sub_diag["radiation"] = radiation.copy(
                    step=jnp.int32(int(rs_host))
                )
                sw_win_steps = max(1, spc)
                if self._aerosol_free and self._aerosol_free_interval > 1:
                    sw_win_steps *= int(self._aerosol_free_interval)
            _tend, rad, radii = self._compute_full(
                vec_state,
                sub_diag,
                forcing,
                terrain,
                params,
                sw_window_steps=sw_win_steps,
            )
            new_radiation = jax.tree.map(
                lambda n, o: n.astype(o.dtype), rad, radiation
            )
            r_eff_liq, r_eff_ice = jax.tree.map(
                lambda n, o: n.reshape(o.shape).astype(o.dtype),
                radii,
                radii_at_last_solve,
            )
        else:
            new_radiation = radiation
            r_eff_liq, r_eff_ice = radii_at_last_solve

        new_acc_t, new_radiation, clouds = _replay_radiation_add_t(
            acc_t,
            new_radiation,
            radiation.step,
            clouds_in,
            r_eff_liq,
            r_eff_ice,
            forcing.solar,
            self._lons.get_value(),
            self._lats.get_value(),
            params.solar_constant,
            temp_dtype=vec_state.temperature.dtype,
        )
        out_diag = hold_land_albedo(
            {**dyn_diag, "radiation": new_radiation, "clouds": clouds},
            solved_bool,
        )
        return acc_u, acc_v, new_acc_t, acc_q, acc_tr_mx, out_diag
