"""Newtonian relaxation toward an external reference state.

Implements nudging as a composable :class:`PhysicsTerm`. The relaxation
tendency ``dX/dt = inv_tau · (X_ref − X)`` is computed in gridpoint
space on the physics-facing :class:`PhysicsState`, returned as a
:class:`PhysicsTendency`, and folded into the same forward-Euler op-split
add the rest of the physics stack uses. The dycore stays nudging-free.

The reference target rides on :class:`ForcingData` like every other
per-step input: the user assembles a :class:`NudgingTarget` (static or
:class:`TimeSeries`-backed) and attaches it via
``forcing.copy(nudging_target=target)``. The Model slices it per step
inside ``forcing.select(date)`` so :class:`NudgingTerm` only
ever sees an already-current target — physics never touches the date.

Per-variable, per-level relaxation timescales are configurable so the
common case ("nudge winds above the PBL") is expressible without
subclassing.

Implemented as a :class:`PhysicsTerm`, it stays physics-agnostic — any
dycore that satisfies the :class:`DynamicalCore` protocol gets nudging for
free, without transforming the relaxation tendency into any one dycore's
modal space.

Reference: Krishnamurti et al. (1991), *Tellus 43AB*, 53–81.
"""

from __future__ import annotations

from typing import ClassVar, Optional

import jax
import jax.numpy as jnp
import numpy as np
import tree_math
from flax import nnx, struct

from jcm.forcing import (
    ForcingData, BY_DATE, WRAP_YEAR, TimeSeries, _host_epoch_seconds,
    make_time_series)
from jcm.physics.composable_physics import ComposablePhysics
from jcm.physics.coords_util import column_lat_lon, reference_pressure_pa
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics_interface import PhysicsState, PhysicsTendency
from jcm.terrain import TerrainData


# ---------------------------------------------------------------------------
# Reference fields
# ---------------------------------------------------------------------------


@tree_math.struct
class NudgingTarget:
    """Gridpoint reference fields the relaxation drives the state toward.

    All fields use the :class:`PhysicsState` conventions: ``u_wind`` and
    ``v_wind`` in m/s, ``temperature`` in K, and ``specific_humidity`` in
    kg/kg. Raw ERA5 specific humidity is already in the canonical unit and
    must not be rescaled. Fields are on the ``(nlev, *horizontal_shape)`` layout via
    ``coords.horizontal.nodal_shape``. Each leaf can be a bare
    ``jnp.ndarray`` (static target) or a :class:`jcm.forcing.TimeSeries`
    leaf with a leading time axis that ``select(date)`` slices
    per step.

    Use :meth:`from_dataset` to build one from an xarray Dataset of
    nodal (lat / lon / level) reference fields.
    """

    u_wind: jnp.ndarray
    v_wind: jnp.ndarray
    temperature: jnp.ndarray
    # Optional, and last so a three-argument construction still works. None
    # means "no humidity reference", which is the pre-existing behaviour: the
    # relaxation leaves specific humidity alone. Bias-correction training is
    # what needs it, and it pairs with a non-zero `inv_tau_humidity`.
    specific_humidity: jnp.ndarray = None

    @classmethod
    def from_dataset(cls, ds, *,
                     u_var: str = "u", v_var: str = "v",
                     T_var: str = "T", q_var: str = "q",
                     time_var: Optional[str] = "time",
                     persist: str = "strict") -> "NudgingTarget":
        """Build a :class:`NudgingTarget` from an xarray Dataset.

        Args:
            ds: ``xarray.Dataset`` carrying ``u``, ``v``, ``T`` and
                optionally ``q`` (or names overridden by the ``*_var``
                kwargs). Each is expected with axes
                ``(time, lev, lat, lon)``; time is optional (see
                ``time_var``). Loaded verbatim onto the model grid;
                regridding is the user's responsibility before loading.
            u_var, v_var, T_var, q_var: netCDF variable names. ``q_var``
                may be absent, in which case ``specific_humidity`` stays
                ``None``, the "no humidity reference" sentinel, and the
                relaxation leaves humidity alone.
            time_var: Time coord name. ``None`` for static (climatology)
                reference data.
            persist: ``"strict"`` (default) | ``"hold"`` — the declared
                out-of-range policy of a time-varying target: a run outside
                its time axis fails at start under ``"strict"``
                (:func:`jcm.forcing.check_forcing_coverage`, #900), and
                ``"hold"`` declares holding the end samples intended.

        Returns:
            A :class:`NudgingTarget` ready to attach to a
            :class:`NudgingTerm`.

        """
        import numpy as np
        from jcm.forcing import _time_axis_from_ds

        is_time_varying = time_var is not None and time_var in ds.coords

        def to_jax(name):
            return jnp.asarray(np.asarray(ds[name].values))

        u = to_jax(u_var)
        v = to_jax(v_var)
        T = to_jax(T_var)
        # Humidity is optional, and its absence has to survive as ``None``:
        # that is the sentinel the tendency reads as "no humidity reference".
        # Substituting zeros turns "leave humidity alone" into "relax toward a
        # bone-dry atmosphere" the moment the target meets a non-zero
        # ``inv_tau_humidity``, which is exactly what
        # ``NudgingConfig.temp_humidity`` sets on every level.
        q = to_jax(q_var) if q_var in ds else None

        if is_time_varying:
            times = _time_axis_from_ds(ds.rename({time_var: "time"}))

            def ts(a):
                return make_time_series(a, times, align_mode=BY_DATE,
                                        persist=persist)

            return cls(u_wind=ts(u), v_wind=ts(v), temperature=ts(T),
                       specific_humidity=None if q is None else ts(q))
        return cls(u_wind=u, v_wind=v, temperature=T, specific_humidity=q)


def _dated(leaf) -> bool:
    return isinstance(leaf, TimeSeries) and int(leaf.align_mode) != WRAP_YEAR


def _dated_leaves(target: NudgingTarget) -> list:
    import jax
    return [x for x in jax.tree_util.tree_leaves(
        target, is_leaf=lambda x: isinstance(x, TimeSeries)) if _dated(x)]


def samples_per_span(target: NudgingTarget, span_seconds: float) -> int | None:
    """Return how many samples a dated target needs for any ``span_seconds``.

    The sample at or before the window's start, every sample inside it, and
    one past its end for an interpolating leaf: at most
    ``ceil(span / spacing) + 2`` at the finest spacing of any dated leaf.
    ``None`` when no leaf is dated.
    """
    import numpy as np
    leaves = _dated_leaves(target)
    if not leaves:
        return None
    spacings = [np.diff(_host_epoch_seconds(x.times)) for x in leaves]
    spacing = min((int(d.min()) for d in spacings if d.size), default=None)
    if spacing is None:
        return max(x.values.shape[0] for x in leaves)
    return int(np.ceil(span_seconds / spacing)) + 2


def finest_dated_spacing(tree) -> int | None:
    """Return the finest sample spacing [s] of any dated leaf in ``tree``.

    ``tree`` is any pytree holding :class:`TimeSeries` leaves (a
    :class:`NudgingTarget`, or the ``anthropogenic_emissions`` mapping).
    ``None`` when no leaf is dated or no dated leaf has two samples.
    """
    import numpy as np
    spacings = [int(np.diff(_host_epoch_seconds(x.times)).min())
                for x in _dated_leaves(tree) if x.values.shape[0] > 1]
    return min(spacings, default=None)


def window_target(target: NudgingTarget, start_seconds: int,
                  n_samples: int) -> NudgingTarget:
    """Return ``n_samples`` samples of each dated leaf from ``start_seconds`` on.

    A chunk of a long run needs only the samples that bracket it, so the
    chunked runner hands each chunk this window instead of the run's whole
    target: the window, not the year, is what the compiled loop carries on the
    device. The window starts at the last sample at or before
    ``start_seconds`` (seconds since 1970-01-01), so it selects exactly what
    the full series would over ``samples_per_span``'s span, and a fixed
    ``n_samples`` keeps every window one shape, so the compiled program is
    reused. Static and ``WRAP_YEAR`` leaves are returned whole.
    """
    import jax
    import numpy as np

    def cut(leaf):
        if not _dated(leaf):
            return leaf
        t = _host_epoch_seconds(leaf.times)
        if t.size <= n_samples:
            return leaf
        i0 = max(int(np.searchsorted(t, start_seconds, side="right")) - 1, 0)
        i0 = min(i0, t.size - n_samples)
        sl = slice(i0, i0 + n_samples)
        return TimeSeries(values=leaf.values[sl], times=leaf.times[sl],
                          align_mode=leaf.align_mode, persist=leaf.persist,
                          anchors=leaf.anchors)

    return jax.tree_util.tree_map(
        cut, target, is_leaf=lambda x: isinstance(x, TimeSeries))


def _epoch_seconds(when) -> int:
    """Exact integer seconds since 1970-01-01 of ``when``.

    ``when`` is an int/float count of epoch seconds, a ``jax_datetime``
    ``Datetime`` (what ``Model.start_time`` is), or anything numpy reads as a
    datetime (``datetime.datetime``, ``numpy.datetime64``, ``pandas.Timestamp``).
    """
    import numpy as np
    if isinstance(when, (int, float, np.integer, np.floating)):
        return int(when)
    if hasattr(when, "delta"):
        return int(_host_epoch_seconds(when))
    return int(np.datetime64(when, "s").astype(np.int64))


#: A dated emission stream sampled more often than this [s] is windowed per
#: segment alongside the nudging target; coarser (monthly) streams are left
#: whole, as their year of samples is small.
EMISSION_WINDOW_BELOW_SECONDS = 7 * 86400


def window_forcing(forcing, start, span_seconds: float, *, n_samples=None):
    """Return ``forcing`` with its dated streams cut to one segment's window.

    A host that steps the model itself (``Model.run`` then repeated
    ``Model.resume``) keeps the whole nudging target, and any sub-weekly
    emission stream (daily fire emissions), in host memory and calls this
    before each call, so only the samples that segment can look up are on the
    device. :func:`jcm.runners.run_chunked` windows each chunk through this
    same function, so a segmented run and a chunked run see identical samples.

    Both streams are cut by the same rule, so one call serves both: a
    separate emission helper would force every stepping host to remember to
    call it and to pass it the same ``start`` and ``span_seconds``.

    The window is :func:`samples_per_span` samples long (the segment, plus the
    sample at or before its start and one past its end for an interpolating
    leaf) and starts at the last sample at or before ``start``
    (:func:`window_target`). Its length depends only on ``span_seconds`` and
    the stream's spacing, never on ``start``, so every segment of one length
    has one shape and the compiled program is reused. A window that would run
    past the end of the series is clamped to end there, and a ``persist="hold"``
    leaf then holds its last sample as the whole series would. The nudging
    target is windowed whatever its spacing; the
    ``forcing.anthropogenic_emissions`` mapping only when its finest dated
    spacing is below :data:`EMISSION_WINDOW_BELOW_SECONDS` (monthly streams
    go whole).

    Args:
        forcing: a :class:`~jcm.forcing.ForcingData`.
        start: the segment's start: epoch seconds, a ``jax_datetime``
            ``Datetime`` (e.g. ``model.start_time``), or a
            ``datetime``/``numpy.datetime64``.
        span_seconds: the longest segment this call will integrate, in
            seconds. A host that integrates a fixed segment passes that length
            every time.
        n_samples: override the nudging target's window length (default
            :func:`samples_per_span` of ``span_seconds``).

    Returns:
        ``forcing`` with the windowed streams moved to the device; ``forcing``
        itself when it has neither a windowable target nor a sub-weekly dated
        emission stream.

    """
    import jax
    import jax.numpy as jnp
    start_s = _epoch_seconds(start)
    changes = {}
    target = getattr(forcing, "nudging_target", None)
    if target is not None:
        n = (samples_per_span(target, span_seconds)
             if n_samples is None else n_samples)
        if n is not None:
            changes["nudging_target"] = jax.tree_util.tree_map(
                jnp.asarray, window_target(target, start_s, n))
    emis = getattr(forcing, "anthropogenic_emissions", None)
    spacing = None if not emis else finest_dated_spacing(emis)
    if spacing is not None and spacing < EMISSION_WINDOW_BELOW_SECONDS:
        n_emis = samples_per_span(emis, span_seconds)
        changes["anthropogenic_emissions"] = jax.tree_util.tree_map(
            jnp.asarray, window_target(emis, start_s, n_emis))
    return forcing.copy(**changes) if changes else forcing


# ---------------------------------------------------------------------------
# What to nudge, with what timescale
# ---------------------------------------------------------------------------


@tree_math.struct
class NudgingConfig:
    """Per-variable, per-level inverse relaxation timescales (1 / s).

    All values are dimensional (per second). Zero entries mean "no nudging"
    for that variable / level, which is how the common "winds above the PBL
    only" pattern is expressed: ``inv_tau_wind`` non-zero from the free
    troposphere upwards, zero below, with ``inv_tau_temperature`` and
    ``inv_tau_humidity`` zero everywhere.

    Wind nudging applies symmetrically to ``u_wind`` and ``v_wind`` (one
    inverse-timescale profile covers both). Surface-pressure nudging is
    deliberately not supported through the physics path: the dycore
    advances surface pressure via the continuity equation, and a ps
    nudging tendency would require extending :class:`PhysicsTendency` with
    a ``normalized_surface_pressure`` field. Add it only when a concrete
    use case lands.
    """

    inv_tau_wind: jnp.ndarray         # (nlev,) applied to both u and v
    inv_tau_temperature: jnp.ndarray  # (nlev,)
    # Optional, and last, so a wind/temperature config still takes two
    # arguments. None means humidity is not relaxed, which is what this module
    # did before humidity became configurable.
    inv_tau_humidity: jnp.ndarray = None  # (nlev,) applied to specific humidity

    @classmethod
    def winds_only(cls, nlev: int, *, tau_seconds: float = 21600.0,
                   pbl_levels: int = 0) -> "NudgingConfig":
        """Nudge winds everywhere except the bottom ``pbl_levels`` layers.

        Args:
            nlev: Number of vertical levels.
            tau_seconds: Relaxation timescale in seconds (default 6 h).
            pbl_levels: Number of levels at the bottom of the column
                (highest sigma) where wind nudging is suppressed. Default
                0 (nudge all levels).

        """
        inv_tau = 1.0 / float(tau_seconds)
        # Convention: level 0 is TOA, level nlev-1 is the surface.
        mask = jnp.ones(nlev).at[nlev - pbl_levels:].set(0.0) if pbl_levels else jnp.ones(nlev)
        return cls(
            inv_tau_wind=inv_tau * mask,
            inv_tau_temperature=jnp.zeros(nlev),
            inv_tau_humidity=jnp.zeros(nlev),
        )

    @classmethod
    def temp_humidity(cls, nlev: int, *, tau_seconds: float = 21600.0) -> "NudgingConfig":
        """Nudge temperature and specific humidity on every level, winds free.

        The complement of :meth:`winds_only`: it constrains the
        thermodynamic state and leaves the circulation free to respond. The
        tendencies such a run records are the supervised target a learned
        correction term can be fitted to.

        Args:
            nlev: Number of vertical levels.
            tau_seconds: Relaxation timescale in seconds (default 6 h),
                shared by temperature and humidity.

        """
        inv_tau = 1.0 / float(tau_seconds)
        ones = jnp.ones(nlev)
        return cls(
            inv_tau_wind=jnp.zeros(nlev),
            inv_tau_temperature=inv_tau * ones,
            inv_tau_humidity=inv_tau * ones,
        )


def inv_tau_profile(vertical, *, tau_hours: float = 6.0,
                    min_pressure_hpa: float = 60.0,
                    pbl_levels: int = 0):
    """Per-level inverse-timescale profile for Newtonian relaxation.

    One ``1/tau`` value masked to zero (a) in the bottom ``pbl_levels``
    layers, and (b) above ``min_pressure_hpa`` — the WB2 ERA5 stores
    stop at 50 hPa, and values above that clamp, so relaxing the
    stratosphere toward them would drag it to 50-hPa winds.

    ``vertical`` is a dycore vertical-coordinate object; hybrid coordinates
    (``a_centers``/``b_centers``) and sigma coordinates (``centers``) are
    both handled by evaluating reference mid-level pressures at the standard
    surface pressure (:func:`jcm.physics.coords_util.reference_pressure_pa`).

    Returns the ``(nlev,)`` inverse-timescale array (per second).
    """
    p_ref = reference_pressure_pa(vertical)
    nlev = p_ref.size
    mask = np.ones(nlev)
    mask[p_ref < float(min_pressure_hpa) * 100.0] = 0.0
    pbl = int(pbl_levels)
    if pbl > 0:
        mask[nlev - pbl:] = 0.0
    return mask / (float(tau_hours) * 3600.0)


# ---------------------------------------------------------------------------
# Latitude-dependent top of the nudged region
# ---------------------------------------------------------------------------


@struct.dataclass
class LatTop:
    """Top of the nudged region as a function of latitude, with a taper.

    One global pressure cannot serve both the tropics and the extratropics:
    the tropopause sits near 100 hPa at the equator and near 300 hPa at the
    poles, so a step at 150 hPa nudges the extratropical lowermost
    stratosphere, while a step at 400 hPa stops nudging the tropical upper
    troposphere. The top pressure is therefore

    * ``p_tropical_hpa`` for ``|lat| <= lat_tropical_deg``,
    * ``p_polar_hpa`` for ``|lat| >= lat_polar_deg``,
    * between, a blend in ``log p`` with a ``cos^2`` weight in latitude
      (``w_trop = cos^2(pi/2 (|lat| - lat_tropical_deg)
      / (lat_polar_deg - lat_tropical_deg))``,
      ``ln p_top = w_trop ln p_tropical + (1 - w_trop) ln p_polar``),

    symmetric about the equator. The nudging weight of a level of reference
    pressure ``p`` in a column at latitude ``lat`` is

    ``w = clip(log10(p / p_top(lat)) / taper_decades, 0, 1)``

    so it is 0 above the top and rises linearly in ``log10 p`` to 1 a distance
    ``taper_decades`` below it, instead of a step (``taper_decades = 0`` is the
    step). ``w`` multiplies every nudged variable's inverse timescale.

    The weight is a function of the level's *reference* pressure
    (:func:`reference_pressure_pa`, as ``min_pressure_hpa`` uses) and the
    column's latitude. It is a fixed climatological proxy and does **not**
    follow the instantaneous tropopause of the simulated column.

    ``min_pressure_hpa`` remains a hard floor above which nothing is nudged
    (the WeatherBench2 13-level stores clamp above 50 hPa), applied on top of
    this weight; :meth:`validate` rejects a floor that would sit below either
    top and silently become the binding cut.

    Attributes:
        p_tropical_hpa: Top pressure (hPa) equatorward of ``lat_tropical_deg``.
        p_polar_hpa: Top pressure (hPa) poleward of ``lat_polar_deg``.
        lat_tropical_deg: Latitude (degrees, >= 0) equatorward of which the
            top is ``p_tropical_hpa``.
        lat_polar_deg: Latitude (degrees) poleward of which the top is
            ``p_polar_hpa``; must exceed ``lat_tropical_deg``.
        taper_decades: Vertical taper width in decades of ``log10 p``
            (0 is a hard step).

    """

    p_tropical_hpa: jnp.ndarray = 150.0
    p_polar_hpa: jnp.ndarray = 400.0
    lat_tropical_deg: jnp.ndarray = 20.0
    lat_polar_deg: jnp.ndarray = 35.0
    taper_decades: jnp.ndarray = 0.1

    @classmethod
    def from_mapping(cls, mapping, *, min_pressure_hpa=None) -> "LatTop":
        """Build and validate from a ``nudging.lat_top`` mapping.

        Unknown keys raise, so a misspelt key cannot silently fall back to a
        default profile.
        """
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(
                f"nudging.lat_top: unknown key(s) {unknown}; known keys are "
                f"{sorted(known)}")
        lat_top = cls(**{k: float(mapping[k]) for k in known if k in mapping})
        lat_top.validate(min_pressure_hpa=min_pressure_hpa)
        return lat_top

    def validate(self, *, min_pressure_hpa=None) -> None:
        """Raise ``ValueError`` for an unusable profile.

        Checks concrete values only: a profile whose leaves are being traced
        (a term rebuilt inside ``jax.grad`` with respect to one of them) has
        no values to compare and is returned unchecked.
        """
        leaves = (self.p_tropical_hpa, self.p_polar_hpa, self.lat_tropical_deg,
                  self.lat_polar_deg, self.taper_decades)
        if any(isinstance(leaf, jax.core.Tracer) for leaf in leaves):
            return
        p_t, p_p = float(self.p_tropical_hpa), float(self.p_polar_hpa)
        l_t, l_p = float(self.lat_tropical_deg), float(self.lat_polar_deg)
        width = float(self.taper_decades)
        if not (p_t > 0.0 and p_p > 0.0):
            raise ValueError(
                f"nudging.lat_top: p_tropical_hpa ({p_t}) and p_polar_hpa "
                f"({p_p}) must be positive")
        if width < 0.0:
            raise ValueError(
                f"nudging.lat_top.taper_decades ({width}) must be >= 0")
        if not (0.0 <= l_t < l_p <= 90.0):
            raise ValueError(
                "nudging.lat_top requires 0 <= lat_tropical_deg < "
                f"lat_polar_deg <= 90, got {l_t} and {l_p}")
        if min_pressure_hpa is not None and float(min_pressure_hpa) > min(p_t, p_p):
            raise ValueError(
                f"nudging.min_pressure_hpa ({float(min_pressure_hpa)}) is a hard "
                "floor and lies below the lat_top top "
                f"(min of {p_t} and {p_p} hPa), so it would override the "
                "latitude profile; set it to or above the smallest lat_top "
                "pressure (the floor is only meant to guard the clamped "
                "levels above the reanalysis store)")

    def top_hpa(self, lat_deg):
        """Top-of-nudging pressure (hPa) at latitude ``lat_deg`` (degrees)."""
        a = jnp.abs(lat_deg)
        span = self.lat_polar_deg - self.lat_tropical_deg
        w_trop = jnp.where(
            a <= self.lat_tropical_deg, 1.0,
            jnp.where(a >= self.lat_polar_deg, 0.0,
                      jnp.cos(0.5 * jnp.pi * (a - self.lat_tropical_deg) / span) ** 2))
        return jnp.exp(w_trop * jnp.log(self.p_tropical_hpa)
                       + (1.0 - w_trop) * jnp.log(self.p_polar_hpa))

    def weight(self, p_ref_hpa, lat_deg):
        """Nudging weight in ``[0, 1]``, shape ``(nlev,) + lat_deg.shape``.

        Args:
            p_ref_hpa: ``(nlev,)`` reference pressures (hPa), level on axis 0.
            lat_deg: Column latitudes (degrees), any shape.

        """
        lat_deg = jnp.asarray(lat_deg)
        p = jnp.asarray(p_ref_hpa).reshape((-1,) + (1,) * lat_deg.ndim)
        d = jnp.log10(p) - jnp.log10(self.top_hpa(lat_deg))[None]
        # A zero-width taper is the hard step: floor the width so ``d / width``
        # saturates to 0 or 1 instead of dividing 0 by 0.
        width = jnp.maximum(self.taper_decades, 1e-12)
        return jnp.clip(d / width, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Tendency helper (split out so unit tests can call it without a Model)
# ---------------------------------------------------------------------------


def nudging_tendency(state: PhysicsState, target: NudgingTarget,
                     config: NudgingConfig,
                     nodal_shape: tuple | None = None,
                     weight=None) -> PhysicsTendency:
    """Newtonian relaxation tendency in gridpoint space.

    ``dX/dt = inv_tau * (X_ref - X)`` per relaxed variable. Variables with
    zero ``inv_tau`` get zero tendency, so temperature, winds, and specific
    humidity are each nudged only where their ``inv_tau`` profile is
    non-zero. Tracers are never nudged; the tendency carries zeros for them
    so the :class:`PhysicsTendency` pytree shape matches the state's tracer
    dict.

    Args:
        state: Current gridpoint state.
        target: Reference fields. Call ``target.select(date)`` *before*
            this for time-varying references.
        config: Per-variable inverse-tau profiles.
        nodal_shape: The model's nodal ``(nlon, nlat)``, needed only to
            flatten a nodal target onto a column-vectorised state.
        weight: Optional per-column weight multiplying every inverse
            timescale, ``(nlev, ncols)`` (reshaped row-major to the state's
            layout; the :class:`LatTop` profile). ``None`` is plain relaxation.

    Returns:
        A :class:`PhysicsTendency` with the relaxation tendencies. Caller
        is responsible for converting it to the dycore's native tendency
        representation if needed.

    """
    # Broadcasting-native, per the column-physics convention: level profile on
    # axis 0, with as many trailing singleton axes as the state has horizontal
    # axes. A hard-coded ``[:, None, None]`` assumes a (nlev, nlon, nlat) host
    # and fails the moment ``ComposablePhysics`` runs with
    # ``vectorize_columns=True`` and hands this term (nlev, ncols).
    def _profile(p):
        return p.reshape((-1,) + (1,) * (state.temperature.ndim - 1))

    inv_tau_wind = _profile(config.inv_tau_wind)
    inv_tau_temp = _profile(config.inv_tau_temperature)
    inv_tau_q = (None if config.inv_tau_humidity is None
                 else _profile(config.inv_tau_humidity))
    if weight is not None:
        weight = weight.reshape(state.temperature.shape)
        inv_tau_wind = inv_tau_wind * weight
        inv_tau_temp = inv_tau_temp * weight
        inv_tau_q = None if inv_tau_q is None else inv_tau_q * weight

    # The target is assembled on the dycore's nodal (nlev, nlon, nlat) grid,
    # but under column vectorisation the state arriving here has already been
    # flattened to (nlev, nlon*nlat) by the same row-major reshape
    # ``ComposablePhysics`` applies, so one target serves either host.
    def _match(ref, like):
        if ref.shape == like.shape:
            return ref
        # ONLY the nodal -> column-vectorised transition is reshaped:
        # (nlev, nlon, nlat) -> (nlev, nlon*nlat), same leading level axis.
        # Element count alone is NOT sufficient grounds: a target stored
        # (nlev, nlat, nlon) has the same size — and the same axis product —
        # but needs a TRANSPOSE, and a row-major reshape would quietly nudge
        # every column toward the wrong reference values instead of failing.
        # Distinguishing the two needs the model's actual (nlon, nlat), which
        # only ``cache_coords`` knows, so the term passes it in.
        if like.ndim == 2 and ref.ndim == 3 and ref.shape[0] == like.shape[0]:
            if nodal_shape is None:
                raise ValueError(
                    f"cannot safely flatten a nudging target {ref.shape} onto "
                    f"a column-vectorised state {like.shape} without the "
                    "model's nodal shape — the target's horizontal axes could "
                    "be either (nlon, nlat) or (nlat, nlon) and the two need "
                    "different treatment. Call cache_coords on the term (the "
                    "Model does this), or pass nodal_shape explicitly."
                )
            if tuple(ref.shape[1:]) != tuple(nodal_shape):
                hint = (" — the axes are a permutation of the model's, so the "
                        "target looks TRANSPOSED"
                        if sorted(ref.shape[1:]) == sorted(nodal_shape) else "")
                raise ValueError(
                    f"nudging target horizontal axes {tuple(ref.shape[1:])} "
                    f"are incompatible with the state: model grid is "
                    f"{tuple(nodal_shape)}{hint}. Build the target on the "
                    "model's nodal (nlon, nlat) grid; this code will not "
                    "guess an axis order."
                )
            return ref.reshape(like.shape)
        raise ValueError(
            f"nudging target shape {ref.shape} is incompatible with the "
            f"state's {like.shape}. The target must be on the model's nodal "
            "grid (nlev, nlon, nlat); the only layout change applied here is "
            "the nodal -> column flatten ComposablePhysics performs."
        )

    u_t = inv_tau_wind * (_match(target.u_wind, state.u_wind) - state.u_wind)
    v_t = inv_tau_wind * (_match(target.v_wind, state.v_wind) - state.v_wind)
    T_t = inv_tau_temp * (
        _match(target.temperature, state.temperature) - state.temperature)
    # No humidity reference, or no humidity timescale, relaxes nothing. That
    # matches the wind/temperature-only behaviour this module had before
    # humidity became configurable. Both are checked on the Python object
    # rather than traced: each is either present for the whole run or absent
    # for the whole run.
    if target.specific_humidity is None or config.inv_tau_humidity is None:
        q_t = jnp.zeros_like(state.specific_humidity)
    else:
        q_t = inv_tau_q * (
            _match(target.specific_humidity, state.specific_humidity)
            - state.specific_humidity)
    tracer_zeros = {name: jnp.zeros_like(t) for name, t in state.tracers.items()}

    return PhysicsTendency(
        u_wind=u_t, v_wind=v_t, temperature=T_t,
        specific_humidity=q_t, tracers=tracer_zeros,
    )


# ---------------------------------------------------------------------------
# Composable PhysicsTerm
# ---------------------------------------------------------------------------


class NudgingTerm(PhysicsTerm):
    """Composable Newtonian-relaxation physics term.

    Holds only the :class:`NudgingConfig` (timescales). The reference
    target rides on :class:`ForcingData` and the Model has already
    sliced it for the current step by the time this term is invoked, so
    :class:`NudgingTerm` never sees the date.

    Drop it into any ``ComposablePhysics`` term list and attach the
    target to forcing::

        physics = speedy_physics() + NudgingTerm(config)
        forcing = forcing.copy(nudging_target=target)
        model.run(forcing=forcing)

    A ``NudgingTerm`` whose ``forcing.nudging_target`` is ``None`` emits a
    zero tendency — that's the right behaviour when the user adds the
    term but hasn't (yet) wired a target into forcing.
    """

    name: ClassVar[str] = "nudging"
    category: ClassVar[str] = "nudging"

    # ``config`` is a tree_math struct of JAX arrays — annotate with
    # ``nnx.data`` so flax's pytree machinery traverses it.
    config: NudgingConfig = nnx.data(None)
    lat_top: Optional[LatTop] = nnx.data(None)

    def cache_coords(self, coords) -> None:
        """Remember the model's nodal (nlon, nlat).

        Needed to tell a correctly-oriented target from a transposed one when
        flattening onto a column-vectorised state — see ``nudging_tendency``.
        """
        self._nodal_shape = tuple(coords.horizontal.nodal_shape)
        if self.lat_top is not None:
            # The geometry the weight is a function of, in the
            # layout-agnostic per-column form every horizontally-aware term
            # caches. The weight itself is evaluated from ``lat_top`` at each
            # call, not stored here: ``lat_top`` is a pytree of leaves, and a
            # weight frozen at build time would give those leaves a silently
            # zero gradient.
            lat_rad, _ = column_lat_lon(coords.horizontal)
            self._lat_deg = nnx.Variable(jnp.rad2deg(lat_rad))
            self._p_ref_hpa = nnx.Variable(
                jnp.asarray(reference_pressure_pa(coords.vertical)) / 100.0)

    def __init__(self, config: NudgingConfig, lat_top: Optional[LatTop] = None):
        """Initialise the term with the relaxation timescales.

        Args:
            config: Per-variable, per-level inverse timescales.
            lat_top: Optional :class:`LatTop`; ``None`` leaves the per-level
                profile in ``config`` as the only vertical structure.

        """
        self.config = config
        if lat_top is not None:
            lat_top.validate()
        self.lat_top = lat_top

    def __call__(self, state: PhysicsState, diagnostics: dict,
                 forcing: ForcingData, terrain: TerrainData):
        """Compute the per-step relaxation tendency.

        Reads ``forcing.nudging_target`` (already sliced by the Model via
        ``forcing.select(date)``). If no target is wired,
        emits zero — keeping the term inert until forcing is set up.
        """
        target = getattr(forcing, "nudging_target", None)
        if target is None:
            zero = jnp.zeros_like(state.temperature)
            tend = PhysicsTendency(
                u_wind=zero, v_wind=zero, temperature=zero,
                specific_humidity=zero,
                tracers={name: jnp.zeros_like(t) for name, t in state.tracers.items()},
            )
            return tend, diagnostics
        # (nlev, ncols); ``nudging_tendency`` reshapes it row-major to the
        # state's layout, which serves the whole-grid and column-vectorised
        # hosts alike.
        weight = (None if self.lat_top is None else self.lat_top.weight(
            self._p_ref_hpa.get_value(), self._lat_deg.get_value()))
        return nudging_tendency(
            state, target, self.config,
            nodal_shape=getattr(self, "_nodal_shape", None),
            weight=weight,
        ), diagnostics


# ---------------------------------------------------------------------------
# Convenience helper for the common "free-running physics + nudging" case
# ---------------------------------------------------------------------------


def with_nudging(physics, config: NudgingConfig,
                 lat_top: Optional[LatTop] = None):
    """Return ``physics`` extended with a :class:`NudgingTerm`.

    Equivalent to ``physics + NudgingTerm(config)`` for any
    :class:`ComposablePhysics`. Discoverable as a paired helper with the
    forcing-side ``forcing.copy(nudging_target=target)`` — the canonical
    way to wire nudging is "add the term to physics; attach the target
    to forcing". ``lat_top`` is forwarded to :class:`NudgingTerm`.
    """
    if not isinstance(physics, ComposablePhysics):
        raise TypeError(
            f"with_nudging expects a ComposablePhysics, got {type(physics).__name__}"
        )
    return physics + NudgingTerm(config, lat_top=lat_top)
