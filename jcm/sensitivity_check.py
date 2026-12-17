"""The sensitivity check: a multi-step tangent against an ensemble finite difference.

Users differentiate multi-day runs (emission inversion, parameter
calibration, SST sensitivity, online training). A finite difference along one
trajectory is not a reference beyond a few hours: a perturbation of the control
is entangled with the growth of weather noise, so the difference quotient of a
single pair of runs measures the noise as much as the response. The reference
used here is the *ensemble-mean* central finite difference
``(J(theta + h d) - J(theta - h d)) / 2h`` over members that differ only by a
tiny initial-condition perturbation. Noise averages out of the mean, and the
spread across members gives its standard error.

A tangent (:meth:`jcm.sensitivity.Rollout.tangent`) is **informative** at a
horizon when

* the ensemble mean is *resolved*: ``|mean| >= noise_multiple * stderr``
  (3 by default), and
* the tangent is finite, has the same sign as the mean, and lies within a
  ``factor`` (2 by default) of it: ``1/factor <= tangent / mean <= factor``.

At a horizon where the mean is not resolved the response is not measurable by
the ensemble and the check reports it as such; it is neither a pass nor a
failure. This module holds all of the logic (objective and control builders,
the initial-condition ensemble, :func:`run_check`, the verdict arithmetic and
the result table); the Hydra run mode ``run=sensitivity`` is a thin adapter
over it (``jcm.runners._run_sensitivity``).

Conventions
-----------
* Physics columns are the lon-major ravel of the ``(nlon, nlat)`` nodal grid;
  a per-column diagnostic of shape ``(nlon, nlat)`` or ``(ncols,)`` is
  accepted and ravelled the same way.
* Area means use the Gaussian weights of ``model.coords.horizontal``
  (normalised to sum 1); a box mean divides by the weight inside the box.
* Longitudes in boxes are degrees east; negative values (west) are accepted.
* Radiation-derived carry diagnostics (TOA fluxes, cloud cover from the
  radiation solve) are those of the last radiation solve, so they change in
  steps every ``radiation_interval``; the tangent, the finite differences and
  the twin see the same staircase.
"""
from __future__ import annotations

import dataclasses
import logging
from typing import Any, Callable, Mapping, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from jcm import sensitivity as S

logger = logging.getLogger(__name__)

__all__ = [
    "Grid", "grid_geometry", "resolve_path", "carry_mean", "tracer_burden",
    "column_water_vapour", "precipitation_rate", "objectives_from_specs",
    "objective_enforcement",
    "validate_objective", "perturb_initial_state", "Control", "build_control",
    "require_live_control",
    "Verdict", "verdict", "SensitivityCheckResult", "run_check",
    "OBJECTIVE_KINDS", "CONTROL_KINDS",
]

SECONDS_PER_DAY = 86400.0

#: ECHAM carry diagnostics summed by :func:`precipitation_rate`: large-scale
#: rain and snow and convective rain and snow [kg m-2 s-1].
ECHAM_PRECIPITATION = ("clouds.precip_rain", "clouds.precip_snow",
                       "convection.precip_conv", "convection.precip_conv_snow")


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Grid:
    """Horizontal geometry of the physics columns.

    Attributes
    ----------
    nlon, nlat : int
        Nodal grid shape.
    lon_deg, lat_deg : numpy.ndarray
        Longitudes (0..360) and latitudes (ascending), 1-D.
    area_weights : numpy.ndarray
        ``(ncols,)`` Gaussian weights, summing to 1, in lon-major column order.

    """

    nlon: int
    nlat: int
    lon_deg: np.ndarray
    lat_deg: np.ndarray
    area_weights: np.ndarray

    @property
    def ncols(self) -> int:
        """Number of physics columns."""
        return self.nlon * self.nlat

    def box_mask(self, box: Sequence[float]) -> np.ndarray:
        """``(ncols,)`` 0/1 float32 mask of the columns inside a lat/lon box.

        Parameters
        ----------
        box : sequence of 4 floats
            ``(lat_min, lat_max, lon_min, lon_max)`` in degrees; longitudes are
            degrees east and may be negative. A box whose ``lon_min`` is east
            of ``lon_max`` (after wrapping to 0..360) crosses the prime
            meridian.

        Returns
        -------
        numpy.ndarray
            Column mask.

        Raises
        ------
        ValueError
            If the box is malformed or contains no column.

        """
        if len(box) != 4:
            raise ValueError("box must be [lat_min, lat_max, lon_min, lon_max]; "
                             f"got {list(box)!r}.")
        lat_min, lat_max, lon_min, lon_max = (float(b) for b in box)
        if lat_min > lat_max:
            raise ValueError(f"box lat_min {lat_min} exceeds lat_max {lat_max}.")
        lo, hi = lon_min % 360.0, lon_max % 360.0
        if lon_max - lon_min >= 360.0:
            m_lon = np.ones_like(self.lon_deg, dtype=bool)
        elif lo <= hi:
            m_lon = (self.lon_deg >= lo) & (self.lon_deg <= hi)
        else:
            m_lon = (self.lon_deg >= lo) | (self.lon_deg <= hi)
        m_lat = (self.lat_deg >= lat_min) & (self.lat_deg <= lat_max)
        mask = (m_lon[:, None] & m_lat[None, :]).astype(np.float32).ravel()
        if mask.sum() == 0:
            raise ValueError(f"box {list(box)} contains no model column.")
        return mask

    def nodal_mask(self, box: Sequence[float]) -> np.ndarray:
        """:meth:`box_mask` reshaped to ``(nlon, nlat)`` (for forcing fields)."""
        return self.box_mask(box).reshape(self.nlon, self.nlat)


def grid_geometry(coords) -> Grid:
    """Geometry of the physics columns of a coordinate system.

    Parameters
    ----------
    coords
        ``model.coords``; its ``horizontal`` supplies ``nodal_shape``,
        ``longitudes`` and ``latitudes`` (radians).

    Returns
    -------
    Grid

    """
    h = coords.horizontal
    nlon, nlat = (int(n) for n in h.nodal_shape)
    lon = np.degrees(np.asarray(h.longitudes)).ravel()
    lat = np.degrees(np.asarray(h.latitudes)).ravel()
    _, w = np.polynomial.legendre.leggauss(nlat)
    # leggauss nodes ascend in sin(latitude); put each weight on its latitude.
    order = np.argsort(np.sin(np.radians(lat)))
    wlat = np.empty(nlat)
    wlat[order] = w
    area = np.broadcast_to(wlat[None, :], (nlon, nlat)).ravel()
    return Grid(nlon, nlat, np.mod(lon, 360.0), lat, area / area.sum())


# ---------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------


def _keys_of(obj) -> list:
    if isinstance(obj, Mapping):
        return sorted(str(k) for k in obj)
    if dataclasses.is_dataclass(obj):
        return sorted(f.name for f in dataclasses.fields(obj))
    return sorted(k for k in dir(obj) if not k.startswith("__"))


def resolve_path(carry, path: str):
    """Value at a dotted path into the physics carry.

    Each segment is a dict key or an attribute, so ``radiation.toa_lw_up`` reads
    ``carry["radiation"].toa_lw_up`` and ``_jam_optics.aod_550`` reads
    ``carry["_jam_optics"]["aod_550"]``.

    Parameters
    ----------
    carry
        The physics carry (a dict of diagnostics).
    path : str
        Dotted path.

    Returns
    -------
    The leaf value.

    Raises
    ------
    ValueError
        If a segment does not exist; the message names the keys available at
        that level (a carry key that is absent usually means the preset does
        not compose the term that produces it).

    """
    node, walked = carry, []
    for seg in path.split("."):
        if isinstance(node, Mapping) and seg in node:
            node = node[seg]
        elif not isinstance(node, Mapping) and hasattr(node, seg):
            node = getattr(node, seg)
        else:
            where = "the physics carry" if not walked else \
                f"carry path {'.'.join(walked)!r}"
            raise ValueError(
                f"{where} has no entry {seg!r} (while resolving {path!r}); "
                f"available: {_keys_of(node)}. The diagnostic is produced by a "
                "physics term the selected preset may not compose.")
        walked.append(seg)
    return node


def _columns(value, grid: Grid, what: str):
    """``value`` as a ``(ncols,)`` float array (lon-major ravel)."""
    a = jnp.asarray(value)
    if a.size != grid.ncols:
        raise ValueError(
            f"{what} has shape {tuple(a.shape)}, which is not a per-column "
            f"field of the {grid.nlon}x{grid.nlat} grid ({grid.ncols} columns).")
    return jnp.ravel(a)


def _weights(grid: Grid, box):
    """``(weights, normalisation)`` for a global (``box=None``) or box mean."""
    w = jnp.asarray(grid.area_weights, jnp.float32)
    if box is None:
        return w, 1.0
    m = jnp.asarray(grid.box_mask(box))
    return w * m, jnp.sum(w * m)


def _as_paths(path) -> tuple:
    return (path,) if isinstance(path, str) else tuple(path)


def carry_mean(grid: Grid, path, *, box=None, scale: float = 1.0) -> Callable:
    """Objective: area-weighted mean of a per-column carry diagnostic.

    Parameters
    ----------
    grid : Grid
    path : str or sequence of str
        Dotted path(s) into the carry (see :func:`resolve_path`); several paths
        are summed before the mean (e.g. the components of a flux), and a path
        with a leading ``-`` is subtracted (a net flux is
        ``["radiation.toa_sw_down", "-radiation.toa_sw_up"]``).
    box : sequence of 4 floats, optional
        ``(lat_min, lat_max, lon_min, lon_max)``; ``None`` is the global mean.
    scale : float
        Multiplies the mean (unit conversion).

    Returns
    -------
    callable
        ``fn(state, carry) -> scalar``.

    """
    paths = _as_paths(path)
    w, norm = _weights(grid, box)

    # A leading "-" on a path subtracts it (net flux = down - up).
    signed = [(-1.0 if p.startswith("-") else 1.0, p.lstrip("-")) for p in paths]

    def fn(state, carry):
        f = sum(sign * _columns(resolve_path(carry, p), grid, p)
                for sign, p in signed)
        return scale * jnp.sum(w * f) / norm
    return fn


def _tracer_field(model, state, name: str):
    """``(nlev, ncols)`` mixing ratio of a dycore tracer, by name."""
    ps = model.dycore.to_physics_state(state)
    tracers = dict(getattr(ps, "tracers", None) or {})
    if name == "specific_humidity" and name not in tracers:
        q = ps.specific_humidity
    elif name in tracers:
        q = tracers[name]
    else:
        raise ValueError(
            f"Tracer {name!r} is not carried by this model; available: "
            f"{sorted(tracers) + ['specific_humidity']}. Aerosol and cloud "
            "tracers exist only in the presets that compose their schemes.")
    return q.reshape(q.shape[0], -1)


def _layer_mass(carry):
    """``(nlev, ncols)`` air mass per unit area [kg m-2] of each layer."""
    if "air_density" in carry and "layer_thickness" in carry:
        m = carry["air_density"] * carry["layer_thickness"]
    elif "pressure_thickness" in carry:
        import jcm.constants as c
        m = carry["pressure_thickness"] / c.grav
    else:
        raise ValueError(
            "The physics carry has neither (air_density, layer_thickness) nor "
            f"pressure_thickness to weight a column integral; it has "
            f"{sorted(carry)}.")
    return m.reshape(m.shape[0], -1)


def _column_integral(q, carry):
    return jnp.sum(q * _layer_mass(carry), axis=0)


def tracer_burden(model, grid: Grid, tracers: Sequence[str], *, box=None,
                  scale: float = 1.0) -> Callable:
    """Objective: area mean of the column burden of tracers [kg m-2].

    The burden is the sum over levels of mixing ratio x air density x layer
    thickness (read from the carry), summed over the listed tracers.

    Parameters
    ----------
    model : jcm.model.Model
        Supplies the dycore projection to gridpoint tracers.
    grid : Grid
    tracers : sequence of str
        Dycore tracer names.
    box, scale
        As :func:`carry_mean`.

    Returns
    -------
    callable
        ``fn(state, carry) -> scalar``.

    """
    tracers = tuple(tracers)
    if not tracers:
        raise ValueError("tracer_burden needs at least one tracer.")
    w, norm = _weights(grid, box)

    def fn(state, carry):
        col = sum(_column_integral(_tracer_field(model, state, n), carry)
                  for n in tracers)
        return scale * jnp.sum(w * col) / norm
    return fn


def column_water_vapour(model, grid: Grid, *, box=None, scale: float = 1.0
                        ) -> Callable:
    """Objective: area mean of the column water vapour [kg m-2].

    Parameters
    ----------
    model, grid, box, scale
        As :func:`tracer_burden`.

    Returns
    -------
    callable
        ``fn(state, carry) -> scalar``.

    """
    w, norm = _weights(grid, box)

    def fn(state, carry):
        q = model.dycore.to_physics_state(state).specific_humidity
        col = _column_integral(q.reshape(q.shape[0], -1), carry)
        return scale * jnp.sum(w * col) / norm
    return fn


def precipitation_rate(grid: Grid, *, components=ECHAM_PRECIPITATION, box=None,
                       scale: float = SECONDS_PER_DAY) -> Callable:
    """Objective: area mean of the total precipitation rate [mm day-1].

    Parameters
    ----------
    grid : Grid
    components : sequence of str
        Dotted carry paths of the precipitation fluxes [kg m-2 s-1] to sum;
        the default is ECHAM's large-scale and convective rain and snow.
    box : sequence of 4 floats, optional
    scale : float
        Flux to rate conversion (default seconds per day, so mm/day).

    Returns
    -------
    callable
        ``fn(state, carry) -> scalar``.

    """
    return carry_mean(grid, components, box=box, scale=scale)


def _need(spec: Mapping, key: str, kind: str):
    if key not in spec or spec[key] is None:
        raise ValueError(f"objective {spec.get('name')!r} of kind {kind!r} "
                         f"needs the key {key!r}.")
    return spec[key]


def _enforcement(spec: Mapping) -> tuple[bool, str]:
    """``(enforce, known_gap)`` of an objective spec, validated.

    An objective that is known not to be informative for a tracked reason stays
    in the table so the gap stays visible, but must not fail an enforced run.
    The two keys are therefore tied together: a gap that is still enforced
    contradicts itself, and an exemption without a reason cannot be audited.
    """
    name = spec.get("name")
    enforce = spec.get("enforce", True)
    gap = spec.get("known_gap")
    if not isinstance(enforce, (bool, np.bool_)):
        raise ValueError(f"objective {name!r}: enforce must be true or false; "
                         f"got {enforce!r}.")
    if gap is not None and not isinstance(gap, str):
        raise ValueError(f"objective {name!r}: known_gap must be a string; "
                         f"got {gap!r}.")
    gap = gap or ""
    if gap.strip() and enforce:
        raise ValueError(f"objective {name!r} has a known_gap but is still "
                         "enforced; set enforce: false.")
    if not enforce and not gap.strip():
        raise ValueError(f"objective {name!r} is not enforced; an exemption "
                         "needs a non-empty known_gap saying why.")
    return bool(enforce), gap.strip()


def objective_enforcement(specs: Sequence[Mapping]
                          ) -> tuple[dict[str, bool], dict[str, str]]:
    """Per-name ``enforce`` flags and ``known_gap`` texts of objective specs.

    Keyed by name because the engine orders objectives by the key order of the
    dict the objective returns (sorted), not by the order of the specs.

    Parameters
    ----------
    specs : sequence of mapping
        Objective specifications, as for :func:`objectives_from_specs`.

    Returns
    -------
    enforce, known_gaps : dict
        ``name -> bool`` (default True) and ``name -> str`` (default ``""``),
        for :func:`run_check`.

    Raises
    ------
    ValueError
        If ``known_gap`` is given without ``enforce: false``, or
        ``enforce: false`` without a non-empty ``known_gap``.

    """
    pairs = {spec.get("name"): _enforcement(spec) for spec in specs}
    return ({n: e for n, (e, _) in pairs.items()},
            {n: g for n, (_, g) in pairs.items()})


#: Objective kinds accepted by :func:`objectives_from_specs`.
OBJECTIVE_KINDS = ("carry_mean", "tracer_burden", "column_water_vapour",
                   "precipitation")


def objectives_from_specs(model, grid: Grid, specs: Sequence[Mapping]
                          ) -> Callable:
    """Build ``objective(state, carry) -> {name: scalar}`` from plain dicts.

    Each spec has ``name``, ``kind`` (one of :data:`OBJECTIVE_KINDS`) and the
    keys of the matching builder: ``carry_mean`` takes ``path``;
    ``tracer_burden`` takes ``tracers``; ``precipitation`` takes an optional
    ``components`` list; all take optional ``box`` and ``scale``, and an
    optional ``enforce`` (default true) with ``known_gap`` (see
    :func:`objective_enforcement`).

    Parameters
    ----------
    model : jcm.model.Model
    grid : Grid
    specs : sequence of mapping
        Objective specifications.

    Returns
    -------
    callable
        The objective, suitable for :class:`jcm.sensitivity.Rollout`.

    Raises
    ------
    ValueError
        On an empty list, an unknown kind, a missing key, a duplicate name or
        an inconsistent ``enforce``/``known_gap`` pair.

    """
    if not specs:
        raise ValueError("No objectives: list at least one.")
    fns: dict[str, Callable] = {}
    for spec in specs:
        name, kind = spec.get("name"), spec.get("kind")
        if not name:
            raise ValueError(f"every objective needs a name; got {dict(spec)!r}.")
        if name in fns:
            raise ValueError(f"duplicate objective name {name!r}.")
        if kind not in OBJECTIVE_KINDS:
            raise ValueError(f"objective {name!r} has unknown kind {kind!r}; "
                             f"valid kinds: {list(OBJECTIVE_KINDS)}.")
        _enforcement(spec)
        box, scale = spec.get("box"), spec.get("scale")
        if kind == "carry_mean":
            fn = carry_mean(grid, _need(spec, "path", kind), box=box,
                            scale=1.0 if scale is None else float(scale))
        elif kind == "tracer_burden":
            fn = tracer_burden(model, grid, _need(spec, "tracers", kind), box=box,
                               scale=1.0 if scale is None else float(scale))
        elif kind == "column_water_vapour":
            fn = column_water_vapour(model, grid, box=box,
                                     scale=1.0 if scale is None else float(scale))
        else:
            fn = precipitation_rate(
                grid, components=spec.get("components") or ECHAM_PRECIPITATION,
                box=box, scale=SECONDS_PER_DAY if scale is None else float(scale))
        fns[name] = fn

    def objective(state, carry):
        return {n: jnp.asarray(f(state, carry), jnp.float32)
                for n, f in fns.items()}
    return objective


def validate_objective(objective: Callable, state, carry) -> list[str]:
    """Trace ``objective`` once (no computation) and return its names.

    A path that is absent from the carry, a tracer the model does not carry or
    a non-scalar result raises a :class:`ValueError` naming the problem here,
    before any rollout is compiled.

    Parameters
    ----------
    objective : callable
    state, carry
        An initial state and carry of the model.

    Returns
    -------
    list of str
        Objective names.

    """
    shapes = jax.eval_shape(objective, state, carry)
    bad = [n for n, s in shapes.items() if tuple(s.shape) != ()]
    if bad:
        raise ValueError(f"objectives must be scalars; {bad} are not.")
    return list(shapes)


# ---------------------------------------------------------------------------
# Initial-condition ensemble
# ---------------------------------------------------------------------------


def perturb_initial_state(model, state, seed: int, *, amplitude: float = 1e-6,
                          reference_temperature: float = 250.0):
    """Add nodal white noise, spectrally truncated, to the temperature.

    The noise has standard deviation ``amplitude * reference_temperature`` (K):
    ``1e-6`` of a typical 250 K air temperature is 2.5e-4 K, small enough to be
    a pure weather-noise seed and large enough to be resolved in float32.

    The perturbation is defined on the dinosaur state's modal
    ``temperature_variation`` through the horizontal grid's ``to_nodal`` /
    ``to_modal``. The :class:`jcm.dycore.base.DynamicalCore` protocol has no
    state-perturbation hook.

    Parameters
    ----------
    model : jcm.model.Model
    state
        Dycore state (dinosaur ``State``).
    seed : int
        Seed of the noise.
    amplitude : float
        Relative amplitude.
    reference_temperature : float
        Temperature [K] the amplitude is relative to.

    Returns
    -------
    The perturbed state.

    Raises
    ------
    NotImplementedError
        For a dycore state without a modal ``temperature_variation``; the
        backend must supply a state perturbation (a ``DynamicalCore`` hook) to
        run an ensemble.

    """
    horizontal = model.coords.horizontal
    tv = getattr(state, "temperature_variation", None)
    if tv is None or not hasattr(horizontal, "to_nodal") \
            or not hasattr(horizontal, "to_modal"):
        raise NotImplementedError(
            "The initial-condition ensemble perturbs the dinosaur state's modal "
            "temperature_variation; this dycore state "
            f"({type(state).__name__}) has none. A DynamicalCore backend needs "
            "a state-perturbation hook before it can run the sensitivity check "
            "with members > 1 (or pass perturb= to run_check).")
    nodal = horizontal.to_nodal(tv)
    noise = jax.random.normal(jax.random.PRNGKey(seed), nodal.shape, nodal.dtype)
    new = tv + horizontal.to_modal(amplitude * reference_temperature * noise)
    return state.replace(temperature_variation=new.astype(tv.dtype))


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------

#: Control kinds accepted by :func:`build_control`.
CONTROL_KINDS = ("forcing_offset", "forcing_scale", "parameter")


class Control(NamedTuple):
    """A control and the point it is differentiated at.

    Attributes
    ----------
    fn : callable
        ``controls(theta, values, forcing) -> (values, forcing)``.
    theta : array
        Base value of the control (0 for an offset, 1 for a relative scale, the
        parameter's own value for an absolute parameter).
    direction : array
        Unit direction the tangent and the finite differences are taken along.
    description : str
        One line for the log.

    """

    fn: Callable
    theta: Any
    direction: Any
    description: str


def build_control(spec: Mapping, grid: Grid, binding_values: Mapping
                  ) -> Control:
    """Build a control from a plain mapping.

    ``kind`` selects the form (:data:`CONTROL_KINDS`):

    * ``forcing_offset``: adds ``theta`` to the forcing field ``field`` (at
      ``box`` only if given); ``theta = 0`` is the unperturbed run.
    * ``forcing_scale``: multiplies the forcing field (or, for a dict-valued
      field such as ``anthropogenic_emissions``, the entries ``keys``) by
      ``1 + (theta - 1) * mask``; ``theta = 1`` is the unperturbed run.
    * ``parameter``: differentiates the numeric field ``field`` of the
      parameter struct of term ``term`` (``attribute`` if the term holds
      several). With ``relative: true`` ``theta`` is a multiplier of the base
      value (1 is unperturbed, and a finite-difference step of 0.01 is a 1 %
      change), optionally over ``box`` (the scalar tunable becomes a column
      field); otherwise ``theta`` is the value itself.

    Parameters
    ----------
    spec : mapping
        The control block.
    grid : Grid
        For box masks.
    binding_values : mapping
        ``ParameterBinding.values`` of the physics (to read base values and to
        report the available terms on an error).

    Returns
    -------
    Control

    Raises
    ------
    ValueError
        On an unknown kind or a missing or inconsistent key.

    """
    kind = spec.get("kind")
    if kind not in CONTROL_KINDS:
        raise ValueError(f"control.kind must be one of {list(CONTROL_KINDS)}; "
                         f"got {kind!r}.")
    field, box = spec.get("field"), spec.get("box")
    if not field:
        raise ValueError(f"control.kind={kind!r} needs control.field.")
    mask = None if box is None else grid.nodal_mask(box)
    where = "" if box is None else f" over box {list(box)}"
    one = jnp.float32(1.0)

    if kind == "forcing_offset":
        if spec.get("keys"):
            raise ValueError("control.keys applies to forcing_scale only.")
        return Control(S.forcing_offset(field, mask), jnp.float32(0.0), one,
                       f"offset of forcing.{field}{where}")
    if kind == "forcing_scale":
        keys = spec.get("keys")
        fn = (S.forcing_scale_entries(field, keys, mask) if keys
              else S.forcing_scale(field, mask))
        what = f"{field}[{', '.join(keys)}]" if keys else field
        return Control(fn, one, one, f"relative scale of forcing.{what}{where}")

    term, attribute = spec.get("term"), spec.get("attribute")
    if not term:
        raise ValueError("control.kind='parameter' needs control.term.")
    relative = bool(spec.get("relative", False))
    if box is not None and not relative:
        raise ValueError("control.box on a parameter needs relative: true (the "
                         "regional change is a scale of the base value).")
    # Validate the address now: a wrong term or field names the options.
    base = S.get_parameter(binding_values, term, field, attribute=attribute)
    if relative:
        fn = S.parameter_scale(term, field, mask=None if mask is None
                               else mask.reshape(-1), attribute=attribute)
        return Control(fn, one, one,
                       f"relative scale of parameter {term}.{field}{where}")
    theta = jnp.asarray(base, jnp.float32)
    return Control(S.parameter_control(term, field, attribute=attribute), theta,
                   jnp.ones_like(theta), f"parameter {term}.{field}")


def require_live_control(spec: Mapping, detach_terms) -> None:
    """Refuse a parameter control whose term is cut from the derivative.

    A detached term's outputs carry no derivative with respect to its own
    parameters (:func:`jcm.physics.composable_physics.ComposablePhysics`
    ``detach_terms``), so the tangent of such a control is identically zero
    and the check would report every pair as a wrong gradient.

    Parameters
    ----------
    spec : Mapping
        The ``sensitivity.control`` configuration.
    detach_terms : iterable of str
        Names of the terms the rollout's physics detaches.

    Raises
    ------
    ValueError
        If ``spec`` is a parameter control on one of ``detach_terms``.

    """
    term = spec.get("term")
    if spec.get("kind") == "parameter" and term in tuple(detach_terms):
        raise ValueError(
            f"control.term={term!r} is cut from the derivative (it is in "
            "physics.detach_terms, or missing from "
            "sensitivity.fixed_meteorology.keep_terms), so the tangent with "
            "respect to its parameters is identically zero. Keep the term.")


# ---------------------------------------------------------------------------
# Verdict arithmetic
# ---------------------------------------------------------------------------


class Verdict(NamedTuple):
    """Per (objective, horizon) outcome of :func:`verdict`.

    Attributes
    ----------
    fd_mean, noise : numpy.ndarray
        Ensemble-mean finite difference and its noise estimate (the standard
        error across members; for one member the twin estimate, NaN if none).
    resolved : numpy.ndarray
        ``|fd_mean| >= noise_multiple * noise`` and finite and non-zero.
    ratio : numpy.ndarray
        ``tangent / fd_mean``.
    informative : numpy.ndarray
        Resolved, finite, same sign and ``1/factor <= ratio <= factor``.

    """

    fd_mean: np.ndarray
    noise: np.ndarray
    resolved: np.ndarray
    ratio: np.ndarray
    informative: np.ndarray


def verdict(tangent, fd, *, factor: float = 2.0, noise_multiple: float = 3.0,
            twin_diff=None) -> Verdict:
    """Decide whether tangents are informative against ensemble finite differences.

    Pure arithmetic on arrays; every operation broadcasts over trailing axes.

    With ``M >= 2`` members the noise is the standard error of the member
    finite differences, ``std(fd, ddof=1) / sqrt(M)``. With one member the
    noise is ``twin_diff`` (if given), the finite-difference-equivalent
    spread of a twin run, and the entry is unresolved without it.

    Parameters
    ----------
    tangent : array_like
        Tangent, shape ``S``.
    fd : array_like
        Member finite differences, shape ``(M,) + S``.
    factor : float
        The tangent must lie within ``[mean / factor, mean * factor]``.
    noise_multiple : float
        The mean is resolved if ``|mean| >= noise_multiple * noise``.
    twin_diff : array_like, optional
        Noise estimate in finite-difference units for ``M == 1``.

    Returns
    -------
    Verdict

    """
    tangent = np.asarray(tangent, dtype=float)
    fd = np.asarray(fd, dtype=float)
    members = fd.shape[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = fd.mean(axis=0)  # NaN if any member is non-finite
        if members >= 2:
            noise = fd.std(axis=0, ddof=1) / np.sqrt(members)
        elif twin_diff is not None:
            noise = np.abs(np.broadcast_to(np.asarray(twin_diff, float),
                                           mean.shape)).copy()
        else:
            noise = np.full(mean.shape, np.nan)
        resolved = (np.isfinite(mean) & np.isfinite(noise) & (mean != 0)
                    & (np.abs(mean) >= noise_multiple * noise))
        ratio = tangent / mean
        informative = _within_band(resolved, tangent, mean, factor)
    return Verdict(mean, noise, resolved, ratio, informative)


def _within_band(resolved, tangent, reference, factor: float):
    """Apply the informative rule: resolved, finite, same sign, ratio in band.

    The single definition of the rule, applied by :func:`verdict` to the
    tangent against the ensemble-mean finite difference and by
    :func:`run_check` to the paired comparison of the pinned reference.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = tangent / reference
        return (resolved & np.isfinite(tangent) & (tangent * reference > 0)
                & (ratio >= 1.0 / factor) & (ratio <= factor))


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


#: The finite differences :func:`run_check` can compare the tangent with.
FD_METEOROLOGY = ("free", "fixed")

_FD_REFERENCE_TEXT = {
    "free": "reference: free-running finite difference (contains the "
            "response through the meteorology)",
    "fixed": "reference: finite difference with the meteorology pinned to the "
             "unperturbed run after every step (leaves out the response "
             "through the meteorology); ratio = median over paired members of "
             "tangent / the same member's pinned difference",
}


@dataclasses.dataclass
class SensitivityCheckResult:
    """Outcome of :func:`run_check`.

    Array attributes are indexed ``[objective, horizon]`` or
    ``[objective, horizon, member]``.

    Attributes
    ----------
    objectives : tuple of str
        Objective names (in the order jax returns a dict, i.e. sorted).
    horizons_steps : numpy.ndarray
        Horizons in steps (counted from 1).
    dt_seconds : float
        Model time step, so ``horizons_steps * dt_seconds`` is the horizon.
    value : numpy.ndarray
        Objective of the unperturbed member-0 run.
    tangent : numpy.ndarray
        Tangent along ``direction``: the median over the tangent members that
        are finite at the horizon. NaN where fewer than ``ceil(n / 2)`` of the
        ``n`` tangent members reached the horizon finite, so a median is never
        formed from a minority.
    tangent_by_member : numpy.ndarray
        ``(objective, horizon, tangent_member)``: each tangent member's own
        tangent, NaN where it did not reach the horizon.
    single_informative : numpy.ndarray
        ``(objective, horizon)`` integer count of the tangent members whose own
        tangent passes the informative test of :func:`verdict` (same factor
        band and sign, against the same ensemble-mean finite difference);
        zero where the pair is not resolved.
    fd : numpy.ndarray
        Central finite difference of each member.
    twin : numpy.ndarray
        Unperturbed objective of each member (midpoint of its two finite-
        difference runs).
    fd_mean, fd_stderr, twin_spread, ratio : numpy.ndarray
        Ensemble-mean finite difference, its noise estimate, the standard
        deviation of ``twin`` across members, and ``tangent / fd_mean``.
    resolved, informative : numpy.ndarray
        Boolean verdicts, see :func:`verdict`.
    first_nonfinite_step : int
        Earliest step, over the tangent members, at which a tangent state had
        a non-finite entry, or -1.
    tangent_growth : numpy.ndarray
        Per horizon, the median over the dycore-state leaves of
        ``tangent_growth_by_leaf``; NaN where the tangent did not reach the
        horizon.
    state_leaves : tuple of str
        Names of the dycore-state leaves, the rows of
        ``tangent_growth_by_leaf``.
    tangent_growth_by_leaf : numpy.ndarray
        ``(state leaf, horizon)``: RMS of each state leaf's tangent relative
        to that leaf's own RMS at the first horizon. The leaves have different
        units (a number concentration per kilogram is ten or more decades
        above a mixing ratio), so each is normalised by itself and no sum over
        leaves is formed: an unscaled sum reports only the leaf with the
        largest numbers. Each tangent member is normalised by its own first
        horizon and the entry is the median over the members; NaN for a leaf
        that no member has a growth for (zero at the first horizon, or the
        horizon not reached).
    members : int
        Ensemble size.
    tangent_members : int
        Number of ensemble members a tangent was taken on.
    fd_step, factor, noise_multiple : float
        The settings used.
    fd_meteorology : str
        ``"free"`` or ``"fixed"``: which finite difference the ratios are
        against, see :func:`run_check`. With ``"fixed"`` the ratio is paired:
        the median over the tangent members of each member's tangent over its
        own pinned difference, ``informative`` applies the rule of
        :func:`verdict` to it (``resolved`` is still the ensemble of pinned
        differences against ``noise_multiple`` standard errors), and
        ``single_informative`` counts the members informative against their
        own difference.
    fd_nonlinearity : numpy.ndarray
        ``(objective, horizon)``: the median over members of
        ``|J+ - 2 J0 + J-| / |J+ - J-|`` (``J0`` the reference run at the
        unperturbed control), the second difference over the first; 0 means
        the response is linear over +-``fd_step``. NaN where the first
        difference is zero, and everywhere with ``"free"``, which has no run
        at the unperturbed control.
    enforced : numpy.ndarray
        Boolean, one per objective; ``failures`` lists only the pairs of
        enforced objectives. All true when not given.
    known_gaps : tuple of str
        One per objective; the tracked reason an unenforced objective is
        exempt, empty for an enforced one.

    """

    objectives: tuple
    horizons_steps: np.ndarray
    dt_seconds: float
    value: np.ndarray
    tangent: np.ndarray
    tangent_by_member: np.ndarray
    single_informative: np.ndarray
    fd: np.ndarray
    twin: np.ndarray
    fd_mean: np.ndarray
    fd_stderr: np.ndarray
    twin_spread: np.ndarray
    ratio: np.ndarray
    resolved: np.ndarray
    informative: np.ndarray
    first_nonfinite_step: int
    tangent_growth: np.ndarray
    state_leaves: tuple
    tangent_growth_by_leaf: np.ndarray
    members: int
    tangent_members: int
    fd_step: float
    factor: float
    noise_multiple: float
    enforced: np.ndarray | None = None
    known_gaps: tuple | None = None
    fd_meteorology: str = "free"
    fd_nonlinearity: np.ndarray | None = None

    def __post_init__(self):
        """Default to every objective enforced, and check the lengths."""
        if self.fd_meteorology not in FD_METEOROLOGY:
            raise ValueError(f"fd_meteorology must be one of {FD_METEOROLOGY}, "
                             f"got {self.fd_meteorology!r}.")
        n = len(self.objectives)
        if self.fd_nonlinearity is None:
            self.fd_nonlinearity = np.full(np.shape(self.tangent), np.nan)
        self.enforced = (np.ones(n, bool) if self.enforced is None
                         else np.asarray(self.enforced, bool))
        self.known_gaps = (("",) * n if self.known_gaps is None
                           else tuple(self.known_gaps))
        if self.enforced.shape != (n,) or len(self.known_gaps) != n:
            raise ValueError("enforced and known_gaps need one entry per "
                             f"objective ({n}).")

    @property
    def horizons_days(self) -> np.ndarray:
        """Horizons in days."""
        return self.horizons_steps * self.dt_seconds / SECONDS_PER_DAY

    def tangent_nonfinite(self) -> np.ndarray:
        """``[objective, horizon]`` mask of tangents that are not finite."""
        return ~np.isfinite(self.tangent)

    def failures(self, *, include_unenforced: bool = False
                 ) -> list[tuple[str, float]]:
        """``(objective, horizon in days)`` pairs that fail the check.

        A pair fails when its ensemble mean is resolved but the tangent is not
        informative, or when its tangent is not finite. Unresolved pairs do
        not fail. Objectives marked as not enforced (a known gap) are left out
        unless ``include_unenforced`` is true.
        """
        bad = (self.resolved & ~self.informative) | self.tangent_nonfinite()
        if not include_unenforced:
            bad = bad & self.enforced[:, None]
        days = self.horizons_days
        return [(self.objectives[i], float(days[j]))
                for i, j in zip(*np.nonzero(bad))]

    def to_dataset(self) -> xr.Dataset:
        """Return the result as an ``xarray.Dataset``.

        Dimensions ``objective``, ``horizon`` (steps, with the coordinate
        ``horizon_days``), ``member`` and ``tangent_member``; scalars are
        attributes.
        """
        oh, ohm = ("objective", "horizon"), ("objective", "horizon", "member")
        coords = {"objective": list(self.objectives),
                  "horizon": self.horizons_steps,
                  "horizon_days": ("horizon", self.horizons_days),
                  "member": np.arange(self.members),
                  "tangent_member": np.arange(self.tangent_members)}
        data = {
            "value": (oh, self.value), "tangent": (oh, self.tangent),
            "tangent_by_member": (("objective", "horizon", "tangent_member"),
                                  self.tangent_by_member),
            "fd": (ohm, self.fd), "twin": (ohm, self.twin),
            "fd_mean": (oh, self.fd_mean), "fd_stderr": (oh, self.fd_stderr),
            "twin_spread": (oh, self.twin_spread), "ratio": (oh, self.ratio),
            # netCDF has no boolean type; the verdicts are stored as int8.
            "resolved": (oh, self.resolved.astype(np.int8)),
            "informative": (oh, self.informative.astype(np.int8)),
            "single_informative": (oh, self.single_informative.astype(np.int8)),
            "enforced": (("objective",), self.enforced.astype(np.int8)),
            "known_gap": (("objective",),
                          np.array(self.known_gaps, dtype=str)),
            "fd_nonlinearity": (oh, self.fd_nonlinearity, {"long_name": (
                "second difference over the first difference of the "
                "finite-difference runs, median over members: "
                "|J+ - 2 J0 + J-| / |J+ - J-|; 0 means the response is linear "
                "over +-fd_step; NaN without a run at the unperturbed control "
                "(fd_meteorology free)")}),
            "tangent_growth": (("horizon",), self.tangent_growth),
            "tangent_growth_by_leaf": (("state_leaf", "horizon"),
                                       self.tangent_growth_by_leaf),
        }
        coords["state_leaf"] = list(self.state_leaves)
        return xr.Dataset(data, coords=coords, attrs={
            "first_nonfinite_step": int(self.first_nonfinite_step),
            "tangent_members": int(self.tangent_members),
            "dt_seconds": float(self.dt_seconds),
            "fd_step": float(self.fd_step), "factor": float(self.factor),
            "noise_multiple": float(self.noise_multiple),
            "fd_meteorology": self.fd_meteorology,
            "description": ("tangent (median over tangent_members "
                            "trajectories) versus ensemble-mean central finite "
                            "difference; informative = resolved, same sign, "
                            "ratio within factor"),
        })

    def summary(self) -> str:
        """Fixed-width table of every objective and horizon for the log."""
        many = self.tangent_members > 1
        fixed = self.fd_meteorology == "fixed"
        head = (f"{'objective':<28}{'day':>7}{'value':>13}{'tangent':>13}"
                f"{'fd mean':>13}{'stderr':>12}{'ratio':>8}"
                + (f"{'k/N':>6}" if many else "")
                + (f"{'nonlin':>9}" if fixed else "") + "  verdict")
        lines = [head, "-" * len(head)]
        lines.insert(0, _FD_REFERENCE_TEXT[self.fd_meteorology])
        if many:
            lines.insert(0, f"tangent: median over {self.tangent_members} "
                            "ensemble members; k/N = members informative on "
                            "their own")
        for i, name in enumerate(self.objectives):
            for j, day in enumerate(self.horizons_days):
                if not np.isfinite(self.tangent[i, j]):
                    word = "TANGENT NON-FINITE"
                elif self.informative[i, j]:
                    word = "informative"
                elif self.resolved[i, j]:
                    word = "NOT INFORMATIVE"
                else:
                    word = "unresolved"
                lines.append(
                    f"{name:<28}{day:>7.3f}{self.value[i, j]:>13.5g}"
                    f"{self.tangent[i, j]:>13.5g}{self.fd_mean[i, j]:>13.5g}"
                    f"{self.fd_stderr[i, j]:>12.3g}{self.ratio[i, j]:>8.2f}"
                    + (f"{f'{int(self.single_informative[i, j])}/{self.tangent_members}':>6}"
                       if many else "")
                    + (f"{self.fd_nonlinearity[i, j]:>9.2g}" if fixed else "")
                    + f"  {word}"
                    + ("" if self.enforced[i] else " (not enforced)"))
        n_res = int(self.resolved.sum())
        lines.append("-" * len(head))
        first = (self.first_nonfinite_step if self.first_nonfinite_step >= 0
                 else "none")
        lines.append(
            f"members={self.members}  fd_step={self.fd_step:g}  "
            f"informative {int(self.informative.sum())} of {n_res} resolved "
            f"({self.informative.size} objective-horizon pairs); "
            f"first non-finite tangent step: {first}")
        growth = ", ".join(f"{d:g} d: {g:.3g}" for d, g in
                           zip(self.horizons_days, self.tangent_growth))
        lines.append("state tangent RMS growth vs first horizon, median over "
                     f"state leaves: {growth}")
        by_leaf = self.tangent_growth_by_leaf
        if by_leaf.size and np.isfinite(by_leaf[:, -1]).any():
            # The leaf that grew most by the last horizon names where an
            # amplifier acts, which the median is built not to show.
            i = int(np.nanargmax(by_leaf[:, -1]))
            worst = ", ".join(f"{d:g} d: {g:.3g}" for d, g in
                              zip(self.horizons_days, by_leaf[i]))
            lines.append(f"largest growth, {self.state_leaves[i]}: {worst}")
        lines.extend(f"{name}: not enforced, {gap}" for name, gap, on in
                     zip(self.objectives, self.known_gaps, self.enforced)
                     if not on)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------


def _at(steps_have: np.ndarray, values: np.ndarray, steps_want: np.ndarray):
    """``values`` (indexed by ``steps_have``) at ``steps_want``, NaN if absent."""
    out = np.full(len(steps_want), np.nan)
    for j, s in enumerate(steps_want):
        hit = np.nonzero(steps_have == s)[0]
        if hit.size:
            out[j] = values[hit[0]]
    return out


def _shift(theta, direction, h: float):
    return jax.tree_util.tree_map(
        lambda t, d: jnp.asarray(t) + h * jnp.asarray(d, jnp.asarray(t).dtype),
        theta, direction)


def _state_growth(res, horizons: np.ndarray) -> tuple[tuple, np.ndarray]:
    """Per state leaf, tangent RMS at each horizon relative to the first.

    Returns the leaf names and a ``(leaf, horizon)`` array. Each leaf is
    normalised by its own RMS at the first horizon, because the leaves carry
    different units; the entry is NaN where the horizon was not reached or
    the leaf's tangent is zero or non-finite at the first horizon.
    """
    idx = [i for i, n in enumerate(res.leaf_names) if n.startswith("state")]
    names = tuple(res.leaf_names[i] for i in idx)
    out = np.full((len(idx), len(horizons)), np.nan)
    if not idx or res.monitor.shape[0] == 0:
        return names, out
    for row, i in enumerate(idx):
        g = _at(res.steps_run, res.monitor[:, i, 1].astype(float), horizons)
        if np.isfinite(g[0]) and g[0] > 0:
            out[row] = g / g[0]
    return names, out


def _median_growth(by_leaf: np.ndarray) -> np.ndarray:
    """Median over leaves of the per-leaf growth, NaN where no leaf has one."""
    out = np.full(by_leaf.shape[1], np.nan)
    for j in range(by_leaf.shape[1]):
        col = by_leaf[:, j]
        col = col[np.isfinite(col)]
        if col.size:
            out[j] = np.median(col)
    return out


def _median_over_members(by_member: np.ndarray) -> np.ndarray:
    """Median over the last axis of the finite members, NaN for a minority.

    An entry is NaN unless at least ``ceil(n / 2)`` of the ``n`` members are
    finite there, so that a median is never formed from a minority of the
    members (a tangent that reached the horizon on one trajectory of six says
    little about the typical one).
    """
    n = by_member.shape[-1]
    finite = np.isfinite(by_member)
    out = np.full(by_member.shape[:-1], np.nan)
    for idx in np.ndindex(*out.shape):
        col = by_member[idx][finite[idx]]
        if col.size and col.size >= -(-n // 2):
            out[idx] = np.median(col)
    return out


def _median_over_members_any(by_member: np.ndarray) -> np.ndarray:
    """Median over the last axis ignoring NaN members, NaN if none is finite."""
    out = np.full(by_member.shape[:-1], np.nan)
    for idx in np.ndindex(*out.shape):
        col = by_member[idx]
        col = col[np.isfinite(col)]
        if col.size:
            out[idx] = np.median(col)
    return out


def run_check(rollout, state, carry, theta, direction, *, horizons_steps,
              fd_step: float, members: int = 4, amplitude: float = 1e-6,
              seed: int = 0, factor: float = 2.0, noise_multiple: float = 3.0,
              start_time=None, start_step: int = 0,
              perturb: Callable | None = None,
              tangent_members: int = 1, enforce: Mapping | None = None,
              known_gaps: Mapping | None = None,
              fd_meteorology: str = "free") -> SensitivityCheckResult:
    """Compare a multi-step tangent with the ensemble finite difference.

    One tangent rollout along ``direction`` on each of the first
    ``tangent_members`` members, from the initial state that member's finite
    differences start from (each stops at its first non-finite step, which is
    recorded; the finite differences carry on). The reported tangent is the
    median over those members: the tangent of one trajectory can be dominated
    by a single column for a few steps, at a time that differs between
    trajectories that differ by round-off, and a median over trajectories
    discards that where a mean does not. For each member ``m`` two primal rollouts at ``theta +- fd_step * direction``
    from the initial state of member ``m`` (member 0 unperturbed, the others
    with the initial-condition noise of :func:`perturb_initial_state`). The
    objective of the unperturbed run of each member (the noise twin) is the
    midpoint of its two finite-difference runs, equal to the objective at
    ``theta`` up to the curvature term of order ``fd_step ** 2``, far below the
    weather noise it measures. With a single member, one extra primal rollout
    from a perturbed initial state provides the twin that the resolution test
    needs.

    Parameters
    ----------
    rollout : jcm.sensitivity.Rollout
        Built with ``controls`` and an ``objective``.
    state, carry
        Initial dycore state and physics carry (member 0).
    theta, direction
        Base control value and the direction to differentiate along (same
        structure), see :func:`build_control`.
    horizons_steps : sequence of int
        Horizons in steps, counted from 1.
    fd_step : float
        Finite-difference step ``h`` along ``direction``, in the units of
        ``theta`` (a fraction for a relative control).
    members : int
        Ensemble size (at least 1; 2 or more give a standard error).
    amplitude, seed : float, int
        Initial-condition noise amplitude (relative to 250 K) and base seed;
        member ``m`` uses ``seed + m``.
    factor, noise_multiple : float
        Acceptance settings, see :func:`verdict`.
    start_time, start_step
        As :meth:`jcm.sensitivity.Rollout.primal`.
    perturb : callable, optional
        ``perturb(state, member_seed) -> state`` replacing the default
        initial-condition perturbation (for a dycore whose state
        :func:`perturb_initial_state` does not support).
    tangent_members : int
        Number of members (the first ones) a tangent is taken on, from 1 to
        ``members``; each costs one more tangent rollout.
    enforce, known_gaps : mapping, optional
        ``name -> bool`` and ``name -> str`` from
        :func:`objective_enforcement`. Keyed by name because the result orders
        objectives as the objective function returns them (sorted). Objectives
        not named are enforced with no gap; a name the objective does not
        return is an error.

    fd_meteorology : {"free", "fixed"}
        The finite difference the tangent is compared with. ``"free"`` runs
        the perturbed model as it is, so the difference contains the response
        through the meteorology. ``"fixed"`` computes each member's pair with
        :meth:`jcm.sensitivity.Rollout.primal_pinned`, pinned after every step
        to that member's own unperturbed run from the same initial state: the
        finite-amplitude counterpart of a fixed-meteorology tangent
        (:func:`jcm.sensitivity.fixed_meteorology` with ``keep_terms="all"``),
        which the free difference is not. It costs three primal rollouts per
        member instead of two (the reference is stepped once, alongside the
        pair), and since the dycore state is shared by the pair it resolves
        with fewer members. It requires the ``rollout`` to have been built
        with the functions of :func:`jcm.sensitivity.pin_meteorology` and at
        least two members: the noise of a single member would come from a
        free-running twin, the weather noise this mode removes. A tangent
        member and the pinned difference of the same member share their
        trajectory, so the ratio is paired (see
        :class:`SensitivityCheckResult`), and ``fd_nonlinearity`` reports the
        size of the finite-amplitude error from the reference run. An
        objective whose pinned difference is exactly zero at every horizon and
        member is logged as not depending on the kept tracers.

    Returns
    -------
    SensitivityCheckResult

    Raises
    ------
    ValueError
        If ``members < 1``, ``tangent_members`` is outside ``1..members``,
        ``fd_step`` is zero, the horizons are invalid, or ``fd_meteorology`` is
        not ``"free"`` or ``"fixed"`` (or is ``"fixed"`` on a rollout without
        pin functions, or with fewer than two members).

    """
    if fd_meteorology not in FD_METEOROLOGY:
        raise ValueError(f"fd_meteorology must be one of {FD_METEOROLOGY}, "
                         f"got {fd_meteorology!r}.")
    if fd_meteorology == "fixed" and (rollout._pin_state is None
                                      or rollout._pin_carry is None):
        raise ValueError(
            "fd_meteorology='fixed' needs a Rollout built with pin_state and "
            "pin_carry (jcm.sensitivity.pin_meteorology).")
    if fd_meteorology == "fixed" and members < 2:
        raise ValueError(
            "fd_meteorology='fixed' needs at least 2 members: with one the "
            "noise would be taken from a free-running twin, the weather noise "
            "that the pinned difference does not have, and every pair would "
            "come out unresolved.")
    if members < 1:
        raise ValueError("members must be at least 1.")
    if not 1 <= tangent_members <= members:
        raise ValueError(
            f"tangent_members must be between 1 and members ({members}), "
            f"got {tangent_members}.")
    if fd_step == 0:
        raise ValueError("fd_step must be non-zero.")
    horizons = np.unique(np.asarray(list(horizons_steps), dtype=int))
    if horizons.size == 0 or horizons[0] < 1:
        raise ValueError("horizons_steps must be positive step counts.")
    n_steps = int(horizons[-1])
    if perturb is None:
        def perturb(x, s):
            return perturb_initial_state(rollout.model, x, s, amplitude=amplitude)
    kw = dict(n_steps=n_steps, record_steps=horizons, start_time=start_time,
              start_step=start_step)

    # Each member's initial state is built once, for both its tangent and its
    # finite differences.
    initial = {0: state}

    def initial_state(m):
        if m not in initial:
            initial[m] = perturb(state, seed + m)
        return initial[m]

    names = None
    by_member, firsts, growths = [], [], []
    for m in range(tangent_members):
        logger.info("sensitivity check: tangent, member %d of %d (%d steps)",
                    m + 1, tangent_members, n_steps)
        tan = rollout.tangent(initial_state(m), carry, theta, dtheta=direction,
                              stop_on_nonfinite=True, **kw)
        names = tuple(tan.objective)
        if m == 0:
            value = np.stack([_at(tan.steps, tan.objective[n], horizons)
                              for n in names])
        by_member.append(np.stack([_at(tan.steps, tan.d_objective[n], horizons)
                                   for n in names]))
        bad = tan.first_nonfinite_step()
        if bad is not None:
            firsts.append(int(bad))
        state_leaves, growth = _state_growth(tan, horizons)
        growths.append(growth)
    tangent_by_member = np.stack(by_member, axis=2)
    tangent = _median_over_members(tangent_by_member)
    first_bad = min(firsts) if firsts else -1
    growth_by_leaf = np.full_like(growths[0], np.nan)
    for idx in np.ndindex(*growth_by_leaf.shape):
        col = np.array([g[idx] for g in growths])
        col = col[np.isfinite(col)]
        if col.size:
            growth_by_leaf[idx] = np.median(col)

    theta_p, theta_m = _shift(theta, direction, fd_step), \
        _shift(theta, direction, -fd_step)
    nO, nH = len(names), len(horizons)
    enforce, known_gaps = dict(enforce or {}), dict(known_gaps or {})
    unknown = (set(enforce) | set(known_gaps)) - set(names)
    if unknown:
        raise ValueError(f"enforce/known_gaps name objectives {sorted(unknown)} "
                         f"that the objective does not return ({list(names)}).")
    fd = np.full((nO, nH, members), np.nan)
    twin = np.full((nO, nH, members), np.nan)
    second = np.full((nO, nH, members), np.nan)
    for m in range(members):
        logger.info("sensitivity check: finite differences, member %d of %d",
                    m + 1, members)
        x0 = initial_state(m)
        if fd_meteorology == "fixed":
            j0, jp, jm = rollout.primal_pinned(
                x0, carry, (theta_p, theta_m), theta, **kw)
        else:
            jp = rollout.primal(x0, carry, theta_p, **kw)
            jm = rollout.primal(x0, carry, theta_m, **kw)
        for i, n in enumerate(names):
            fd[i, :, m] = (jp.objective[n] - jm.objective[n]) / (2.0 * fd_step)
            twin[i, :, m] = 0.5 * (jp.objective[n] + jm.objective[n])
            if fd_meteorology == "fixed":
                with np.errstate(invalid="ignore", divide="ignore"):
                    first = np.abs(jp.objective[n] - jm.objective[n])
                    second[i, :, m] = np.where(
                        first > 0, np.abs(jp.objective[n] - 2.0 * j0.objective[n]
                                          + jm.objective[n]) / first, np.nan)
    if fd_meteorology == "fixed":
        for i, n in enumerate(names):
            if not np.any(fd[i] != 0.0):
                logger.warning(
                    "sensitivity check: objective %s does not depend on the "
                    "kept tracers at fixed meteorology (its pinned difference "
                    "is exactly zero at every horizon and member).", n)
    # Member 0's value where the tangent did not reach: its twin.
    value = np.where(np.isfinite(value), value, twin[:, :, 0])

    twin_diff = None
    if members == 1:
        logger.info("sensitivity check: single member, extra twin rollout")
        jt = rollout.primal(initial_state(1), carry, theta, **kw)
        # Noise on a central difference is ~ |dJ| / (2 h) for a pair of runs
        # that differ by dJ at the same control.
        twin_diff = np.stack([
            np.abs(jt.objective[n] - twin[i, :, 0]) / (2.0 * abs(fd_step))
            for i, n in enumerate(names)])
    v = verdict(tangent, np.moveaxis(fd, 2, 0), factor=factor,
                noise_multiple=noise_multiple, twin_diff=twin_diff)
    fd_members = np.moveaxis(fd, 2, 0)
    ratio, informative = v.ratio, v.informative
    # Each member's own tangent through the same arithmetic as the median's.
    single = np.zeros((nO, nH), dtype=int)
    if fd_meteorology == "fixed":
        # A tangent member and the pinned difference of the same member share
        # their trajectory, so the like-for-like statistic is paired: each
        # member's tangent over its own difference. The rule is the one of
        # ``verdict`` applied to that ratio (against 1), and ``resolved``
        # stays that of the ensemble of pinned differences.
        with np.errstate(invalid="ignore", divide="ignore"):
            paired = tangent_by_member / fd[:, :, :tangent_members]
        ratio = _median_over_members(paired)
        informative = _within_band(v.resolved, ratio, 1.0, factor)
        for k in range(tangent_members):
            single += _within_band(v.resolved, paired[:, :, k], 1.0, factor)
    else:
        for k in range(tangent_members):
            single += verdict(tangent_by_member[:, :, k], fd_members,
                              factor=factor, noise_multiple=noise_multiple,
                              twin_diff=twin_diff).informative
    nonlin = _median_over_members_any(second)
    with np.errstate(invalid="ignore"):
        spread = twin.std(axis=2, ddof=1) if members > 1 else np.zeros((nO, nH))
    return SensitivityCheckResult(
        objectives=names, horizons_steps=horizons,
        dt_seconds=float(rollout._dt), value=value, tangent=tangent,
        tangent_by_member=tangent_by_member, single_informative=single, fd=fd,
        twin=twin, fd_mean=v.fd_mean, fd_stderr=v.noise, twin_spread=spread,
        ratio=ratio, resolved=v.resolved, informative=informative,
        first_nonfinite_step=first_bad,
        tangent_growth=_median_growth(growth_by_leaf),
        state_leaves=state_leaves, tangent_growth_by_leaf=growth_by_leaf,
        members=members, tangent_members=tangent_members,
        fd_step=float(fd_step),
        factor=float(factor), noise_multiple=float(noise_multiple),
        enforced=np.array([enforce.get(n, True) for n in names], bool),
        known_gaps=tuple(known_gaps.get(n, "") for n in names),
        fd_meteorology=fd_meteorology, fd_nonlinearity=nonlin)
