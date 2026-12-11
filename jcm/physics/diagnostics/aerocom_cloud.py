"""AeroCom cloud-base, stability and vertical-velocity diagnostics.

The ``cloud_base`` (2-D) and ``vertical_velocity`` (3-D) groups of
:class:`~jcm.physics.diagnostics.aerocom.AerocomDiagnostics`: cloud-base and
stability fields that the base groups of :mod:`jcm.physics.diagnostics.aerocom`
do not write. Neither is in any preset's group list; a run asks for them with
``physics.aerocom_groups=[..., cloud_base, vertical_velocity]``. Everything is
a pure function of the post-physics state, emitted as a grid-box mean or an
instantaneous value like the rest of the term. The aerosol-side groups are in
:mod:`jcm.physics.diagnostics.aerocom_aerosol`.

Fields (all keys carry the ``aerocom_`` prefix):

``cloud_base`` group (2-D, usable in ``run.snapshot_variables``):

* ``lts1000``: theta(700 hPa) - theta(1000 hPa), see :func:`lts_700_1000`.
  ``aerocom_lts`` (theta at the lowest model level) is a different quantity
  and is still written by the ``plev`` group.
* ``n_liq_layer`` and ``cbh``: the number of liquid cloud layers and the
  liquid cloud base height above ground, see :func:`liquid_cloud_layers`.
* ``prc_rain`` / ``prc_snow``: the convective precipitation split by the
  convection scheme's own phase (``convection.precip_conv_snow``), which is
  what the surface-exchange contract and ``surface_exchange.precipitation``
  use, see :func:`convective_precipitation_split`. ``aerocom_prcr`` /
  ``aerocom_prcs`` of the ``nearsurface`` group split the same flux by the
  lowest-level temperature instead and are left as they were.

``vertical_velocity`` group (3-D, model levels):

* ``wa``: upward air velocity, ``-omega / (rho g)``, see
  :func:`upward_air_velocity`.

The frame is the physics-internal one: TOA-first, vertical on axis 0
(see the module docstring of :mod:`jcm.physics.diagnostics.aerocom`).
"""

import jax.numpy as jnp

import jcm.constants as c
from jcm.guarded_math import masked_divide
from jcm.physics.convection import record as convection_record

# The helpers of ``aerocom`` are imported inside the functions: that module
# imports this one at class-definition time for ``PROVIDES``/``OUTPUT_ATTRS``.

# A layer counts as a LIQUID cloud layer when at least this share of its
# condensate is liquid (``qc / (qc + qi)``, the ``phase3d`` the cloud-top
# sampler weights by). A discrete layer count needs a threshold where the
# cloud-top sampler weights each layer by the continuous phase; one half is
# the plain majority, so a mixed-phase layer is booked to the phase that holds
# most of its condensate.
LIQUID_PHASE_THRESHOLD = 0.5

# Reference pressures of the lower-tropospheric stability [Pa].
_P_LTS_UPPER = 70000.0
_P_LTS_LOWER = 100000.0

# Reference pressure of the potential temperature [Pa]; the model's own,
# the one ``aerocom_lts`` already uses.
_P_THETA = 100000.0


# Condensate mixing ratio [kg/kg] below which the liquid share is a constant in
# the derivative: the ratio of two vanishing reservoirs carries a ``1 / total``
# factor, and 1e-12 kg/kg is a thousandth of the faintest cloud water the
# AeroCom cloud products report.
_LIQUID_FRACTION_HOLD = 1.0e-12


def liquid_fraction(qc: jnp.ndarray, qi: jnp.ndarray) -> jnp.ndarray:
    """Liquid share of the cloud condensate, ``qc / (qc + qi)`` [1].

    0 where there is no condensate. Same definition and guard as the
    ``phase3d`` of the cloud group (the floor sits outside the window where
    the division's reverse-mode derivative underflows; see
    ``_MIN_CONDENSATE``).
    """
    from jcm.physics.diagnostics.aerocom import _MIN_CONDENSATE
    total = qc + qi
    return masked_divide(qc, total, floor=_MIN_CONDENSATE,
                         hold=_LIQUID_FRACTION_HOLD, fill=0.0)


def liquid_cloud_layers(
    cod3d: jnp.ndarray,
    f3d: jnp.ndarray,
    phase3d: jnp.ndarray,
    z_half: jnp.ndarray | None = None,
    z_ground: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Count the liquid cloud layers and find the liquid cloud base height.

    A model level is a *liquid cloud level* when it passes the cloud
    detection of the cloud-top sampler, ``cod3d > THRES_COD`` and
    ``f3d > THRES_CLD`` (0.3 and 0.001), and is liquid-dominated
    (``phase3d > LIQUID_PHASE_THRESHOLD``). Unlike the cloud-top sampler,
    the count is not limited to the cloud seen from above: a layer under a
    thicker cloud still counts.

    ``n_liq_layer`` is the number of vertically contiguous runs of liquid
    cloud levels: two liquid cloud levels with a level that is not a liquid
    cloud between them are two layers, a liquid cloud filling three adjacent
    levels is one.

    ``cbh`` is the height above the ground of the base of the lowest liquid
    cloud level, taken at the half level (interface) under that level, so it
    is the geometric base of the cloud-bearing layer, not its mid-point. The
    ground is ``z_ground`` (``aerocom_aerosol.ground_height``): the lowest
    interface of ``z_half`` is an extrapolation that sits below the ground,
    so the base of a cloud filling the lowest level is the ground itself and
    the other bases are measured from it. Columns with no liquid cloud level
    get 0 (a fog layer on the ground also has base 0: use
    ``n_liq_layer == 0`` to mask cloud-free columns).

    Args:
        cod3d: layer cloud optical depth (liquid + ice), ``(nlev, *horiz)``,
            TOA-first.
        f3d: cloud fraction, same shape.
        phase3d: liquid share of the condensate, same shape.
        z_half: geopotential height of the ``nlev + 1`` interfaces [m],
            TOA-first. ``None`` gives ``cbh = 0``.
        z_ground: ground elevation in the same height frame, ``(*horiz)``;
            ``None`` takes ``z_half[-1]``.

    Returns:
        ``(n_liq_layer, cbh)``, each ``(*horiz)`` and of the dtype of
        ``f3d``; ``cbh`` in metres.

    """
    from jcm.physics.diagnostics.aerocom import THRES_CLD, THRES_COD
    dtype = f3d.dtype
    liquid = ((cod3d > THRES_COD) & (f3d > THRES_CLD)
              & (phase3d > LIQUID_PHASE_THRESHOLD))
    # A layer starts where the level above (index k - 1, TOA-first) is not
    # a liquid cloud level; the model top has no level above it.
    above = jnp.concatenate([jnp.zeros_like(liquid[:1]), liquid[:-1]], axis=0)
    n_layers = jnp.sum(liquid & ~above, axis=0).astype(dtype)

    if z_half is None:
        return n_layers, jnp.zeros_like(n_layers)
    nlev = f3d.shape[0]
    has_cloud = jnp.any(liquid, axis=0)
    # Lowest liquid cloud level: flip, argmax finds the first True, unflip.
    k_low = nlev - 1 - jnp.argmax(liquid[::-1], axis=0)
    z_base = jnp.take_along_axis(z_half, (k_low + 1)[None, ...], axis=0)[0]
    if z_ground is None:
        z_ground = z_half[-1]
    else:
        z_base = jnp.where(k_low == nlev - 1, z_ground, z_base)
    cbh = jnp.where(has_cloud, z_base - z_ground, 0.0).astype(dtype)
    return n_layers, cbh


def lts_700_1000(temperature: jnp.ndarray, pressure_full: jnp.ndarray) -> jnp.ndarray:
    """Lower-tropospheric stability, theta(700 hPa) - theta(1000 hPa) [K].

    ``theta = T (1e5 Pa / p)^kappa`` with the model's own kappa, formed at
    the model levels and interpolated to the two pressures linearly in
    ``log p``.

    A column whose pressure range does not reach a target (700 hPa over high
    terrain, 1000 hPa wherever the surface pressure is below 1000 hPa, which
    includes ordinary low-pressure systems over the ocean) takes the
    potential temperature of its lowest model level for that target:
    nothing is extrapolated below the ground. Where the surface pressure is
    below 1000 hPa the value is therefore theta(700 hPa) - theta(lowest
    level), the quantity ``aerocom_lts`` forms everywhere, rather than the
    value at the fixed 1000 hPa level.

    Args:
        temperature: ``(nlev, *horiz)``, TOA-first.
        pressure_full: full-level pressure [Pa], same shape.

    """
    from jcm.physics.diagnostics.aerocom import _interp_to_pressure
    theta = temperature * (_P_THETA / pressure_full) ** c.akap
    theta_700 = _interp_to_pressure(theta, pressure_full, _P_LTS_UPPER)
    theta_1000 = _interp_to_pressure(theta, pressure_full, _P_LTS_LOWER)
    return theta_700 - theta_1000


def convective_precipitation_split(
    convection, shape: tuple[int, ...], dtype,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Convective rain and snow at the surface, ``(prcr, prcs)`` [kg m-2 s-1].

    The convection scheme's own phase split: snow is
    ``convection.precip_conv_snow`` and rain is the rest of
    ``convection.precip_conv``. Together with the stratiform rain and snow
    (``clouds.precip_rain`` / ``clouds.precip_snow``) they sum to the total
    precipitation ``surface_exchange.precipitation``. Zero where the composition has no
    convection term.

    Args:
        convection: the ``"convection"`` diagnostic, or ``None``.
        shape: horizontal shape of the zero fill.
        dtype: dtype of the zero fill.

    """
    if convection is None:
        zero = jnp.zeros(shape, dtype)
        return zero, zero
    convection_record.require_fields(
        convection, convection_record.REQUIRED_FIELDS,
        consumer="AeroCom's convective rain/snow split (prcr/prcs)")
    prc = jnp.reshape(convection.precip_conv, shape)
    snow = jnp.reshape(convection.precip_conv_snow, shape)
    return prc - snow, snow


def upward_air_velocity(omega: jnp.ndarray, air_density: jnp.ndarray) -> jnp.ndarray:
    """Upward air velocity ``wa = -omega / (rho g)`` [m s-1].

    The hydrostatic conversion of the pressure velocity (positive
    descending) the dycore's omega provider supplies, the one the
    activation scheme's large-scale updraft uses.
    """
    return -omega / (air_density * c.grav)


def cloud_base_group(state, diagnostics, clouds, temperature, p_half, p_full,
                qc, qi, r_liq_m, r_ice_m) -> dict:
    """Compute the 2-D ``cloud_base`` group: LTS, liquid layers and base, convective split.

    ``qc``/``qi``/``r_liq_m``/``r_ice_m`` are the post-physics condensate and
    the effective radii of it, as the cloud group takes them, so the layer
    count sees the same optical depths as ``aerocom_cod``.
    """
    from jcm.physics.diagnostics.aerocom import (
        _cloud_optical_depth, _post_physics)
    from jcm.physics.diagnostics.aerocom_aerosol import ground_height
    horiz = state.temperature.shape[1:]
    dtype = temperature.dtype
    out = {}

    tau_liq, tau_ice = _cloud_optical_depth(qc, qi, r_liq_m, r_ice_m, p_half)
    n_layers, cbh = liquid_cloud_layers(
        tau_liq + tau_ice, clouds.cloud_fraction, liquid_fraction(qc, qi),
        diagnostics.get("height_half"), ground_height(state, diagnostics))
    out["aerocom_n_liq_layer"] = n_layers
    out["aerocom_cbh"] = cbh

    # Post-physics temperature, like every other field of the term.
    out["aerocom_lts1000"] = lts_700_1000(
        _post_physics(state, diagnostics, "temperature"), p_full)

    prcr, prcs = convective_precipitation_split(
        diagnostics.get("convection"), horiz, dtype)
    out["aerocom_prc_rain"] = prcr
    out["aerocom_prc_snow"] = prcs
    return out


def vertical_velocity_group(diagnostics, p_full) -> dict:
    """Compute the 3-D ``vertical_velocity`` group: ``wa``.

    Zero-filled when the dycore omega provider is off (the key set must not
    change with the configuration; ``runners._want_omega`` switches the
    provider on for this group).
    """
    omega = (diagnostics.get("_dycore_fields") or {}).get("omega")
    rho = diagnostics.get("air_density")
    if omega is None or rho is None:
        return {"aerocom_wa": jnp.zeros(p_full.shape, dtype=p_full.dtype)}
    return {"aerocom_wa": upward_air_velocity(omega, rho)}


#: Every key the cloud-side fields publish (for ``AerocomDiagnostics.provides``).
PROVIDES: tuple[str, ...] = (
    "aerocom_lts1000", "aerocom_n_liq_layer", "aerocom_cbh",
    "aerocom_prc_rain", "aerocom_prc_snow", "aerocom_wa")

#: Units and long names, stamped by ``jcm.predictions._apply_term_output_attrs``.
OUTPUT_ATTRS: dict[str, dict[str, str]] = {
    "aerocom_lts1000": {
        "units": "K",
        "long_name": "lower tropospheric stability, theta(700 hPa) - "
                     "theta(1000 hPa) (lowest-level theta where the column "
                     "does not reach the pressure)"},
    "aerocom_n_liq_layer": {
        "units": "1",
        "long_name": "number of vertically contiguous liquid cloud layers"},
    "aerocom_cbh": {
        "units": "m",
        "long_name": "liquid cloud base height above ground (0 where "
                     "n_liq_layer is 0)"},
    "aerocom_prc_rain": {
        "units": "kg m-2 s-1",
        "long_name": "convective rainfall flux at the surface"},
    "aerocom_prc_snow": {
        "units": "kg m-2 s-1",
        "long_name": "convective snowfall flux at the surface"},
    "aerocom_wa": {
        "units": "m s-1", "standard_name": "upward_air_velocity",
        "long_name": "upward air velocity, -omega / (rho g)"},
}
