"""AeroCom aerosol diagnostics: the ``aerosol_surface`` and ``aerosol_mmr`` groups.

Aerosol quantities that no other :class:`~jcm.physics.diagnostics.aerocom.
AerocomDiagnostics` group carries: near-surface and fixed-height
concentrations, fine-mode and spectral optical properties, organic and
aerosol-water burdens, and the 3-D species mass mixing ratios. They are pure
functions of the post-physics state and of keys that upstream terms already
publish, dispatched from the ``aerosol_surface`` (2-D fields) and
``aerosol_mmr`` (3-D model-level fields) groups of that term. Off unless
``physics.aerocom_groups`` lists the group; nothing here runs otherwise.
The cloud-side groups are in :mod:`jcm.physics.diagnostics.aerocom_cloud`.

Fields (all keys carry the ``aerocom_`` prefix):

2-D, group ``aerosol_surface``
    ``od550aer_fine`` (nucleation + Aitken + accumulation modes),
    ``ang440670aer``, ``ec355aer_<h>m`` for ``h`` = 20, 200, 500, 1000, 2000,
    3500, 6000 and 10000 m above ground, ``so4sf``/``so4bl``/``bcsf``,
    ``pm1sf``/``pm2p5sf``/``pm10sf``, ``loadoa``, ``loadaerh2o``.
3-D (model levels), group ``aerosol_mmr``
    ``mmrso4``, ``mmrbc``, ``mmroa``, ``mmrdust``, ``mmrss``, ``mmraerh2o``.

Conventions, stated once
------------------------
* Vertical frame: TOA-first, as everywhere in the physics (see
  ``aerocom.py``). Heights above ground are ``height_full`` minus the
  ground elevation recovered by :func:`ground_height` (not the extrapolated
  ``height_half[-1]``, which sits about 25 m below the ground; the other
  consumers of that interface are tracked in #1259). Interpolation is linear
  in height; targets below the lowest full level or above the highest take
  the nearest layer value rather than extrapolating.
* Mass concentrations are mixing ratio times air density, from the
  post-physics tracers (as the burdens are). ``so4`` etc. are the species
  totals the burdens use (interstitial + cloud-borne). Dry mass: aerosol
  water is never included, except in the explicit ``aerh2o`` fields.
* ``oa`` is every organic tracer the population carries (``oc``, ``poa``,
  ``soa``, ``moa``): M7 holds its organics as ``oc``, MAM4 splits them.
* PM cuts are AERODYNAMIC diameters, with the same lognormal treatment as the
  model-level ``aerocom_PM1`` / ``aerocom_PM10`` of the ``aerosol`` group
  (mass below the cut from each mode's mass-median diameter, Hatch-Choate
  shift, ``sqrt(rho_p / 1000)`` density factor, no slip correction), on dry
  mass and interstitial aerosol only. ``pm10sf``/``pm1sf`` equal the lowest
  level of those fields.
* Aerosol water mass follows the optics term's own rule: per mode
  ``V_dry (g^3 - 1) rho_w`` with ``g = r_wet / r_dry``, which is exact for
  the lognormal when both radii scale together (see ``optics_term.py``).
  Interstitial aerosol only.
* ``od550aer_fine``, ``ang440670aer`` and ``ec355aer_<h>m`` need
  ``aerocom_optics=true`` (they are formed from its published fields, so they
  update at the radiation cadence like those); without it they are zero.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

import jcm.constants as c
from jcm.guarded_math import guarded_log, held_below

# Aerosol optical depth [-] below which the Angstrom exponent is zero, and
# below which it is held constant in the derivative (a column that scatters
# less than 1e-8 of the light has no measurable spectral slope).
_AOD_FLOOR = 1.0e-30
_AOD_HOLD = 1.0e-8

# Geometric diameter [m] at and below which a mode's size is that of an empty
# mode, a constant in the derivative of the lognormal cut-off fraction (0.1 nm
# is below any aerosol particle).
DIAMETER_HOLD = 1.0e-10

# Heights [m above ground level] of the ``ec355aer_<h>m`` fields.
EC355_HEIGHTS_M: tuple[int, ...] = (20, 200, 500, 1000, 2000, 3500, 6000, 10000)

# Height of the "bl" fields [m above ground level].
BL_HEIGHT_M = 1000.0

# Modes that make up the "fine mode": nucleation, Aitken and
# accumulation, soluble or not. M7 shorts first; MAM4's accumulation, Aitken
# and primary-carbon modes (all sub-micron by construction) follow. Coarse
# modes (M7 ``cs``/``ci``, MAM4 ``cor``) are deliberately absent.
FINE_MODES: frozenset[str] = frozenset(
    {"ns", "ks", "as", "ki", "ai", "acc", "ait", "pcm"})

# PM aerodynamic cuts [m].
PM_CUTS_M = {"pm1sf": 1.0e-6, "pm2p5sf": 2.5e-6, "pm10sf": 10.0e-6}

_ORGANIC = ("oc", "poa", "soa", "moa")
_MMR_SPECIES = {"so4": ("so4",), "bc": ("bc",), "oa": _ORGANIC,
                "du": ("du",), "ss": ("ss",)}
_RHO_WATER = 1000.0

_UNITS = {
    "od550aer_fine": ("1", "aerosol optical depth at 550 nm of the "
                      "nucleation, Aitken and accumulation modes"),
    "ang440670aer": ("1", "Angstrom exponent of the aerosol optical depth, "
                     "440-670 nm"),
    "so4sf": ("kg m-3", "dry sulfate mass concentration at the lowest "
              "model level"),
    "so4bl": ("kg m-3", "dry sulfate mass concentration 1 km above the "
              "surface"),
    "bcsf": ("kg m-3", "black carbon mass concentration at the lowest "
             "model level"),
    "pm1sf": ("kg m-3", "dry PM1 (aerodynamic) mass concentration at the "
              "lowest model level"),
    "pm2p5sf": ("kg m-3", "dry PM2.5 (aerodynamic) mass concentration at the "
                "lowest model level"),
    "pm10sf": ("kg m-3", "dry PM10 (aerodynamic) mass concentration at the "
               "lowest model level"),
    "loadoa": ("kg m-2", "atmospheric burden of organic matter"),
    "loadaerh2o": ("kg m-2", "atmospheric burden of aerosol water"),
    "mmrso4": ("kg kg-1", "mass mixing ratio of sulfate"),
    "mmrbc": ("kg kg-1", "mass mixing ratio of black carbon"),
    "mmroa": ("kg kg-1", "mass mixing ratio of organic matter"),
    "mmrdust": ("kg kg-1", "mass mixing ratio of dust"),
    "mmrss": ("kg kg-1", "mass mixing ratio of sea salt"),
    "mmraerh2o": ("kg kg-1", "mass mixing ratio of aerosol water"),
    **{f"ec355aer_{h}m": ("m-1", f"aerosol extinction coefficient at 355 nm "
                          f"{h} m above ground")
       for h in EC355_HEIGHTS_M},
}

MMR_3D_KEYS: tuple[str, ...] = (
    "aerocom_mmrso4", "aerocom_mmrbc", "aerocom_mmroa", "aerocom_mmrdust",
    "aerocom_mmrss", "aerocom_mmraerh2o")

#: Every key the group publishes (static, for ``AerocomDiagnostics.provides``).
PROVIDES: tuple[str, ...] = tuple(f"aerocom_{k}" for k in _UNITS)

#: ``output_attrs`` for those keys.
OUTPUT_ATTRS: dict[str, dict[str, str]] = {
    f"aerocom_{k}": {"units": u, "long_name": n} for k, (u, n) in _UNITS.items()}


def ground_height(state, diagnostics):
    """Elevation of the ground in the geopotential height frame [m], ``(*horiz)``.

    ``height_full`` is the dycore geopotential over g, so it is measured from
    sea level and carries the dycore's own (spectrally truncated) orography.
    ``height_half[-1]`` is not the ground: ``MoistAirColumnState`` builds it
    by extrapolating half the gap between the two lowest full levels, which
    puts it about 25 m below the surface on both the L47 and L95 tables,
    wherever the column is (the other consumers of that interface are
    tracked in #1259). ``terrain.orog`` is not it either, because the dycore
    integrates from the truncated modal orography, which differs from the
    grid field by hundreds of metres over steep terrain (T31: rms 155 m,
    maximum 1.35 km). The ground is therefore recovered from the
    hydrostatic step the dycore integrates, the Simmons-Burridge lowest-layer
    relation ``Phi_N = Phi_s + R alpha_N Tv_N`` with
    ``alpha_N = 1 - (p_{N-1/2} / dp_N) ln(p_s / p_{N-1/2})`` and the virtual
    temperature loaded by condensate (``state_bridge`` forms it the same way),
    so ``z_full[-1] - R alpha_N Tv_N / g`` is the surface the geopotential
    was built on (it reproduces a dinosaur geopotential's orography to under
    1 m on both vertical tables). Every height-above-ground field (``ec355aer_<h>m``,
    ``so4bl``, ``ccn01bl``/``ccn03bl``, ``cbh``) takes its ground from here.

    Returns ``None`` when the diagnostics carry no ``height_full`` or
    ``pressure_half`` (a host without the moist-air term).
    """
    z_full = diagnostics.get("height_full")
    p_half = diagnostics.get("pressure_half")
    if z_full is None or p_half is None:
        return None
    from jcm.dycore.dinosaur.state_bridge import _condensate_loading
    p_s, p_up = p_half[-1], p_half[-2]
    alpha = 1.0 - (p_up / (p_s - p_up)) * jnp.log(p_s / p_up)
    clouds = _condensate_loading(
        {k: v[-1] for k, v in (getattr(state, "tracers", None) or {}).items()
         if k in ("qc", "qi", "qr", "qs") and jnp.ndim(v) >= 1})
    loading = 0.0 if clouds is None else clouds
    tv = state.temperature[-1] * (
        1.0 + c.vtmpc1 * state.specific_humidity[-1] - loading)
    return z_full[-1] - c.rd * alpha * tv / c.grav


def height_above_ground(state, diagnostics):
    """``(nlev, *horiz)`` full-level height above the ground [m], or ``None``."""
    z_ground = ground_height(state, diagnostics)
    if z_ground is None:
        return None
    return diagnostics["height_full"] - z_ground


def interp_height_agl(field, z_agl, target_m):
    """Interpolate a model-level field to ``target_m`` metres above ground.

    ``field`` and ``z_agl`` are ``(nlev, *horiz)``, TOA-first (so ``z_agl``
    decreases with the level index). Linear in height between the two layers
    that bracket the target; a target below the lowest layer centre or above
    the highest returns the nearest layer's value.
    """
    nlev = z_agl.shape[0]
    target = jnp.asarray(target_m, dtype=z_agl.dtype)
    # TOA-first: layers whose centre lies above the target come first.
    above = (z_agl > target).astype(jnp.int32)
    k_up = jnp.clip(jnp.sum(above, axis=0) - 1, 0, nlev - 2)
    take = lambda arr, k: jnp.take_along_axis(arr, k[None, ...], axis=0)[0]
    z_up, z_dn = take(z_agl, k_up), take(z_agl, k_up + 1)
    f_up, f_dn = take(field, k_up), take(field, k_up + 1)
    dz = z_up - z_dn
    ok = dz > 0.0
    w = jnp.where(ok, (z_up - target) / jnp.where(ok, dz, 1.0), 0.0)
    w = jnp.clip(w, 0.0, 1.0)
    return f_up + w * (f_dn - f_up)


def _species_mmr(state, diagnostics, species, zero3):
    """Total mixing ratio [kg/kg] of one or more species, post-physics.

    The same tracer selection as the burdens in ``_aerosol_group``:
    interstitial ``m_<sp>_*``, cloud-borne ``mc_<sp>_*`` (tracer or
    carry-stored) and, for gases, ``g_<sp>``.
    """
    from jcm.physics.aerosol.jam.cloud_borne_store import CARRY_KEY
    from jcm.physics.diagnostics.aerocom import _post_physics_tracer
    tracers = getattr(state, "tracers", None) or {}
    cb_carry = diagnostics.get(CARRY_KEY) or {}
    total = zero3
    for sp in species:
        for tname, raw in tracers.items():
            if jnp.ndim(raw) < 1:
                continue
            if (tname.startswith((f"m_{sp}_", f"mc_{sp}_")) or tname == f"g_{sp}"):
                total = total + _post_physics_tracer(state, diagnostics, tname)
        for tname, raw in cb_carry.items():
            if tname.startswith(f"mc_{sp}_"):
                total = total + raw
    return total


def _mode_dry_mass(state, diagnostics, spec, mode):
    """Post-physics interstitial dry mass mixing ratio of one mode, or None."""
    from jcm.physics.aerosol.jam import mass_name
    from jcm.physics.diagnostics.aerocom import _post_physics_tracer
    parts = [_post_physics_tracer(state, diagnostics, mass_name(sp, mode.short))
             for sp in mode.species]
    parts = [x for x in parts if x is not None]
    return sum(parts) if parts else None


def aerosol_water_mmr(state, diagnostics, spec, jam, zero3):
    """Aerosol water mixing ratio [kg/kg]: ``rho_w V_dry (g^3 - 1)`` per mode."""
    from jcm.physics.aerosol.jam import mass_name
    from jcm.physics.aerosol.jam.optics.optics_term import _MIN_DRY_RADIUS
    from jcm.physics.diagnostics.aerocom import _post_physics_tracer
    total = zero3
    for i, mode in enumerate(spec.modes):
        v_dry = zero3
        for sp in mode.species:
            m = _post_physics_tracer(state, diagnostics, mass_name(sp, mode.short))
            if m is not None:
                v_dry = v_dry + jnp.maximum(m, 0.0) / spec.species_props(sp).density
        r_dry = jam.r_dry[i]
        grown = jnp.where(r_dry > _MIN_DRY_RADIUS,
                          (jam.r_wet[i] / jnp.maximum(r_dry, _MIN_DRY_RADIUS)) ** 3,
                          1.0)
        total = total + _RHO_WATER * v_dry * jnp.maximum(grown - 1.0, 0.0)
    return total


def pm_surface_mass(state, diagnostics, spec, jam, sigmas, cut_m, level=-1):
    """Dry aerodynamic-cut mass mixing ratio [kg/kg] at one model level.

    Same arithmetic as the PM1/PM10 of ``AerocomDiagnostics._aerosol_group``
    (see the module docstring), evaluated on a single level.
    """
    total = None
    for m, mode in enumerate(spec.modes):
        mass = _mode_dry_mass(state, diagnostics, spec, mode)
        if mass is None:
            continue
        sg = jnp.asarray(sigmas[m])
        d_g_mass = 2.0 * jam.r_dry[m, level] * jnp.exp(3.0 * jnp.log(sg) ** 2)
        rho_p = jnp.maximum(jam.rho[m, level], 1.0)
        d_g_mass = d_g_mass * jnp.sqrt(rho_p / 1000.0)
        mass = mass[level]
        valid = (d_g_mass > 0.0) & (mass > 0.0)
        d_safe = jnp.where(valid, d_g_mass, 1.0)
        d_safe = held_below(d_safe, DIAMETER_HOLD)
        z = jnp.log(cut_m / d_safe) / (jnp.sqrt(2.0) * jnp.log(sg))
        frac = 0.5 * (1.0 + jax.scipy.special.erf(z))
        mm = jnp.where(valid, mass * frac, 0.0)
        total = mm if total is None else total + mm
    return total


def aerosol_mmr_group(term, state, diagnostics, p_half) -> dict:
    """Compute the 3-D ``aerosol_mmr`` fields: the ``mmr*`` set."""
    from jcm.physics.aerosol.jam.microphysics.mam4_data import MAM4_SPEC
    nlev = p_half.shape[0] - 1
    zero3 = jnp.zeros((nlev,) + tuple(p_half.shape[1:]), dtype=p_half.dtype)
    spec = term._jam_spec or MAM4_SPEC
    jam = diagnostics.get("_jam_state")
    out = {f"aerocom_mmr{k}": _species_mmr(state, diagnostics, sp, zero3)
           for k, sp in (("so4", ("so4",)), ("bc", ("bc",)), ("oa", _ORGANIC),
                         ("dust", ("du",)), ("ss", ("ss",)))}
    out["aerocom_mmraerh2o"] = (
        zero3 if jam is None
        else aerosol_water_mmr(state, diagnostics, spec, jam, zero3))
    return out


def aerosol_surface_group(term, state, diagnostics, p_half) -> dict:
    """Compute the 2-D ``aerosol_surface`` fields for ``term`` (an ``AerocomDiagnostics``)."""
    from jcm.physics.aerosol.jam.microphysics.mam4_data import MAM4_SPEC
    out: dict[str, jnp.ndarray] = {}
    nlev = p_half.shape[0] - 1
    horiz = p_half.shape[1:]
    dtype = p_half.dtype
    zero2 = jnp.zeros(horiz, dtype=dtype)
    zero3 = jnp.zeros((nlev,) + tuple(horiz), dtype=dtype)
    spec = term._jam_spec or MAM4_SPEC
    jam = diagnostics.get("_jam_state")
    rho_air = diagnostics.get("air_density")
    dm = jnp.diff(p_half, axis=0) / c.grav

    # ---- optics-derived 2-D fields (aerocom_optics) -------------------
    fine = zero2
    for mode in spec.modes:
        if mode.short in FINE_MODES:
            fine = fine + diagnostics.get(f"od550_mode_{mode.short}", zero2)
    out["aerocom_od550aer_fine"] = fine
    od440 = diagnostics.get("od440aer", zero2)
    od670 = diagnostics.get("od670aer", zero2)
    from math import log
    # Aerosol-free columns have od = 0. The logs hold their derivative below
    # ``_AOD_HOLD`` (``guarded_log``), and the exponent is a difference of logs
    # rather than the log of a ratio: a floored ratio's derivative carries
    # 1/od, which overflows in float32 (JAX_gotchas.md).
    both = (od440 > _AOD_FLOOR) & (od670 > _AOD_FLOOR)
    log_od440 = guarded_log(od440, floor=_AOD_FLOOR, hold=_AOD_HOLD)
    log_od670 = guarded_log(od670, floor=_AOD_FLOOR, hold=_AOD_HOLD)
    out["aerocom_ang440670aer"] = jnp.where(
        both, -(log_od440 - log_od670) / log(440.0 / 670.0), 0.0)

    # ---- geometry ------------------------------------------------------
    z_agl = height_above_ground(state, diagnostics)

    ec = diagnostics.get("ec355aer")
    for h in EC355_HEIGHTS_M:
        out[f"aerocom_ec355aer_{h}m"] = (
            zero2 if ec is None or z_agl is None
            else interp_height_agl(ec, z_agl, float(h)))

    # ---- species mixing ratios, concentrations, burdens ----------------
    mmr = {k: _species_mmr(state, diagnostics, sp, zero3)
           for k, sp in _MMR_SPECIES.items()}
    out["aerocom_loadoa"] = jnp.sum(mmr["oa"] * dm, axis=0)

    water = (zero3 if jam is None
             else aerosol_water_mmr(state, diagnostics, spec, jam, zero3))
    out["aerocom_loadaerh2o"] = jnp.sum(water * dm, axis=0)

    conc = (lambda x: x * rho_air) if rho_air is not None else (lambda x: x * 0.0)
    so4_c, bc_c = conc(mmr["so4"]), conc(mmr["bc"])
    out["aerocom_so4sf"] = so4_c[-1]
    out["aerocom_bcsf"] = bc_c[-1]
    out["aerocom_so4bl"] = (
        zero2 if z_agl is None else interp_height_agl(so4_c, z_agl, BL_HEIGHT_M))

    # ---- particulate matter at the lowest level -------------------------
    if jam is None or rho_air is None:
        for k in PM_CUTS_M:
            out[f"aerocom_{k}"] = zero2
    else:
        sigmas = (term.mode_sigma_g if term.mode_sigma_g is not None
                  else tuple(float(m.geom_std_dev) for m in spec.modes))
        for k, cut in PM_CUTS_M.items():
            pm = pm_surface_mass(state, diagnostics, spec, jam, sigmas, cut)
            out[f"aerocom_{k}"] = zero2 if pm is None else pm * rho_air[-1]
    return out
