"""AeroCom aci-baseline / MMPPE cloud, radiation and meteorology fields.

The aerosol-side fields of the same groups are in
:mod:`jcm.physics.diagnostics.aerocom_aerosol`.

The extra cloud-side fields the two protocols request that the base groups of
:mod:`jcm.physics.diagnostics.aerocom` do not already write. They are
computed by the ``mmppe`` (2-D) and ``mmppe3d`` (3-D) groups of
:class:`~jcm.physics.diagnostics.aerocom.AerocomDiagnostics`, which are not
in any preset's group list: a run asks for them with
``physics.aerocom_groups=[..., mmppe, mmppe3d]``. Everything is a pure
function of the post-physics state, emitted as a grid-box mean or an
instantaneous value like the rest of the term.

Fields (jcm name -> protocol name)
----------------------------------
``mmppe`` group (2-D, usable in ``run.snapshot_variables``):

* ``aerocom_lts1000`` -> ``lts``: theta(700 hPa) - theta(1000 hPa), the
  protocols' definition. ``aerocom_lts`` (theta at the lowest model level)
  is unchanged and still written by the ``plev`` group.
* ``aerocom_n_liq_layer`` -> ``n_liq_layer`` and ``aerocom_cbh`` -> ``cbh``:
  see :func:`liquid_cloud_layers`.
* ``aerocom_prc_rain`` / ``aerocom_prc_snow`` -> ``prcr`` / ``prcs``: the
  convective precipitation split by the convection scheme's own phase
  (``convection.precip_conv_snow``), which is what the surface-exchange
  contract and ``surface_exchange.precipitation`` use. ``aerocom_prcr`` /
  ``aerocom_prcs`` of the ``nearsurface`` group split the same flux by the
  lowest-level temperature instead and are left as they were.

``mmppe3d`` group (3-D, model levels):

* ``aerocom_wa`` -> ``wa``: upward air velocity, ``-omega / (rho g)``.

Protocol fields that need nothing new, and the ones that cannot be written
here, are tabulated in ``docs/source/design/aerocom_cloud_diagnostics.md``.

The frame is the physics-internal one: TOA-first, vertical on axis 0
(see the module docstring of :mod:`jcm.physics.diagnostics.aerocom`).
"""

import jax.numpy as jnp

import jcm.constants as c

# The helpers of ``aerocom`` are imported inside the functions: that module
# imports this one at class-definition time for ``PROVIDES``/``OUTPUT_ATTRS``.

# A layer counts as a LIQUID cloud layer when at least this share of its
# condensate is liquid (``qc / (qc + qi)``, the ``phase3d`` the cloud-top
# sampler weights by). The protocols fix no threshold for a discrete layer
# count (the cloud-top Fortran weights each layer by the continuous phase);
# one half is the plain majority, so a mixed-phase layer is booked to the
# phase that holds most of its condensate.
LIQUID_PHASE_THRESHOLD = 0.5

# Reference pressures of the lower-tropospheric stability [Pa].
_P_LTS_UPPER = 70000.0
_P_LTS_LOWER = 100000.0

# Reference pressure of the potential temperature [Pa]; the model's own,
# the one ``aerocom_lts`` already uses.
_P_THETA = 100000.0


def liquid_fraction(qc: jnp.ndarray, qi: jnp.ndarray) -> jnp.ndarray:
    """Liquid share of the cloud condensate, ``qc / (qc + qi)`` [1].

    0 where there is no condensate. Same definition and guard as the
    ``phase3d`` of the cloud group (the floor sits outside the window where
    the division's reverse-mode derivative underflows; see
    ``_MIN_CONDENSATE``).
    """
    from jcm.physics.diagnostics.aerocom import _MIN_CONDENSATE
    total = qc + qi
    has_cond = total > _MIN_CONDENSATE
    return jnp.where(has_cond, qc / jnp.where(has_cond, total, 1.0), 0.0)


def liquid_cloud_layers(
    cod3d: jnp.ndarray,
    f3d: jnp.ndarray,
    phase3d: jnp.ndarray,
    z_half: jnp.ndarray | None = None,
    z_ground: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Count the liquid cloud layers and find the liquid cloud base height.

    A model level is a *liquid cloud level* when it passes the cloud
    detection of the aci-baseline cloud-top code, ``cod3d > THRES_COD`` and
    ``f3d > THRES_CLD`` (0.3 and 0.001), and is liquid-dominated
    (``phase3d > LIQUID_PHASE_THRESHOLD``). The protocols give the base and
    layer-count diagnostics no Fortran of their own, so the same thresholds
    are used. Unlike the cloud-top sampler, the count is not limited to the
    cloud seen from above: a layer under a thicker cloud still counts.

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

    The definition of both protocols (aci-baseline ``lts``, MMPPE ``lts``).
    ``theta = T (1e5 Pa / p)^kappa`` with the model's own kappa, formed at
    the model levels and interpolated to the two pressures linearly in
    ``log p``.

    A column whose pressure range does not reach a target (700 hPa over high
    terrain, 1000 hPa wherever the surface pressure is below 1000 hPa, which
    includes ordinary low-pressure systems over the ocean) takes the
    potential temperature of its lowest model level for that target. The
    protocols say nothing on that case, and nothing is extrapolated below the
    ground. The value is therefore not the protocol's where the surface
    pressure is below 1000 hPa: there it is theta(700 hPa) - theta(lowest
    level), the quantity ``aerocom_lts`` forms everywhere.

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
    (``clouds.precip_rain`` / ``clouds.precip_snow``, MMPPE ``prlr`` /
    ``prls``) they sum to the total precipitation ``pr``
    (``surface_exchange.precipitation``). Zero where the composition has no
    convection term.

    Args:
        convection: the ``"convection"`` diagnostic, or ``None``.
        shape: horizontal shape of the zero fill.
        dtype: dtype of the zero fill.

    """
    prc = getattr(convection, "precip_conv", None)
    snow = getattr(convection, "precip_conv_snow", None)
    if prc is None:
        zero = jnp.zeros(shape, dtype)
        return zero, zero
    prc = jnp.reshape(prc, shape)
    snow = jnp.zeros(shape, dtype) if snow is None else jnp.reshape(snow, shape)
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
    """Compute the 2-D ``mmppe`` group: LTS, liquid layers and base, convective split.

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
    """Compute the 3-D ``mmppe3d`` group: ``wa``.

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
