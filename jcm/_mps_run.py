"""Concrete Apple Silicon Metal execution loop for ``Model``.

Executes the operator-split time-integration loop on concrete ``float32``
arrays when ``jax.default_backend() == "mps"`` and ``model.physics`` uses
staged Metal kernels, avoiding monolithic whole-scan StableHLO compilation
while preserving identical clock, carry, averaging, snapshot, observer, and
output-selection semantics to ``Model._run_from_state``.
"""

from __future__ import annotations

import dataclasses
from functools import partial
import logging
from typing import Any
import weakref

import jax
import jax.numpy as jnp
from jax.tree_util import tree_flatten, tree_map
import jax_datetime as jdt
import numpy as np

import jcm.constants as physical_constants
from jcm.date import SECONDS_PER_DAY, DateData, parse_duration_seconds
from jcm.dycore.base import Predictions
from jcm.forcing import (
    MID_MONTH,
    MONTH_START,
    WRAP_YEAR,
    ForcingData,
    TimeSeries,
    _echam_time_weights,
    _select_time_series,
    _solar_from_date,
)
from jcm.output_selection import (
    OutputSelection,
    make_physics_pruner,
    select_dynamics,
)
from jcm.physics._mps_staged import (
    compute_tendencies_columns_mps,
    get_needed_state_tr_indices,
    has_mps_metal_terms,
)
from jcm.physics_interface import (
    POST_PHYSICS_STATE_KEY,
    _ICE_WATER_TRACERS,
    _LIQUID_WATER_TRACERS,
    _NON_NEGATIVE_TRACERS,
    _WATER_MASS_TRACERS,
    PhysicsState,
    finalize_physics_tendencies_and_carry,
    record_post_physics_anchor,
    verify_state,
)
from jcm.utils import has_tracer

logger = logging.getLogger(__name__)

# Per-model jitted closures. The builders read the model through
# ``weakref.proxy`` once their entry is keyed: a closure holding the model
# itself would keep its own key alive, and the entry (with every compiled
# function and table it captures) would outlive the model.
_MODEL_BRIDGE_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_MODEL_MLX_LOOP_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_MODEL_EMPTY_DIAG_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_MODEL_FRAME_FN_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# The selector of the most recent forcing, as ``(weakref(forcing), dt_seconds,
# work_dtype, selector)``. One entry: a run uses one forcing object at a time,
# and a forcing that changes per chunk (windowed nudging or emissions, or
# ``Model.resume(forcing=None)`` building a fresh default each call) must not
# keep every earlier window's tables alive on the device.
_FORCING_SELECTOR_SLOT: tuple[Any, ...] | None = None
_DIAG_FLUSH_JIT_CACHE: dict[tuple, Any] = {}
_DIAG_FINAL_JIT_CACHE: dict[tuple, Any] = {}
_STEP_FORCING_JIT_CACHE: dict[int, Any] = {}
_BRACKET_SLICE_JIT_CACHE: dict[tuple[int, int], Any] = {}
# The last bracket sliced, as ``(tables, n_month_start, bracket, slices)``, so a
# new selector over the very same table arrays (a forcing re-wrapped per chunk)
# reuses it. The tables are held, not their ids, so a freed table's id can never
# match, and the month-start count is compared because the same arrays split
# differently between month-start and mid-month tables slice differently.
_LAST_FORCING_BRACKET: tuple[Any, ...] | None = None
_MLX_CACHE_CONFIGURED = False

_DAYS_IN_MONTH_HOST = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _ensure_mlx_cache_limit() -> None:
    global _MLX_CACHE_CONFIGURED  # noqa: PLW0603
    if _MLX_CACHE_CONFIGURED:
        return
    _MLX_CACHE_CONFIGURED = True
    try:
        import mlx.core as mx

        if mx.metal.is_available():
            dev_info_fn = getattr(mx, "device_info", mx.metal.device_info)
            info = dev_info_fn()
            mem_bytes = int(info.get("memory_size", 8 * 1024 * 1024 * 1024))
            limit = min(
                max(int(mem_bytes * 0.14), 512 * 1024 * 1024),
                int(2.25 * 1024 * 1024 * 1024),
            )
            mx.set_cache_limit(limit)
    except Exception:  # noqa: BLE001
        pass


def can_use_mps_run(
    model: Any,
    initial_state: Any,
    initial_physics_state: Any,
    initial_time: Any,
    initial_step: Any,
    forcing: Any,
    observer_xs: Any,
) -> bool:
    """Return True when ``model`` should execute the concrete MPS loop.

    The loop exists to keep the Metal column physics and the Metal
    semi-Lagrangian transport on one MLX stream, so it needs MLX's Metal
    runtime and a semi-Lagrangian :class:`DinosaurDycore`; any other
    composition keeps :meth:`Model._run_from_state`.
    """
    from flax import nnx
    from jcm.dycore.dinosaur.dycore import SEMI_LAGRANGIAN, DinosaurDycore
    from jcm.model import _ambient_explicit_axis
    from jcm.physics import _mps_staged
    from jcm.physics.physics_term import PhysicsTerm

    if (
        jax.default_backend() != "mps"
        or not _mps_staged._MLX_AVAILABLE
        or not isinstance(model.dycore, DinosaurDycore)
        or model.dycore.advection != SEMI_LAGRANGIAN
        or _ambient_explicit_axis() is not None
        or not has_mps_metal_terms(model.physics)
        or any(
            type(t).diffusion_correction is not PhysicsTerm.diffusion_correction
            for t in getattr(model.physics, "terms", ())
        )
    ):
        return False
    param_state = (
        nnx.state(model.physics, nnx.Param)
        if isinstance(model.physics, nnx.Module)
        else None
    )
    if has_tracer(
        (
            initial_state,
            initial_physics_state,
            initial_time,
            initial_step,
            forcing,
            observer_xs,
            param_state,
        )
    ):
        return False
    work_dtype = getattr(model.dycore, "physics_dtype", None)
    if work_dtype is None:
        work_dtype = jnp.zeros(()).dtype
    return jnp.dtype(work_dtype) == jnp.float32


def _build_surgical_tendency_verifier(physics: Any, dt_float: float):
    """Build a small ``@jax.jit`` verifier that leaves ``raw_carry`` leaves untouched."""
    from jcm.physics.composable_physics import ComposablePhysics

    if not isinstance(physics, ComposablePhysics):
        return None

    declared_tracers = frozenset(spec.name for spec in physics.required_tracers())
    cache: dict[tuple[tuple[str, ...], tuple[int, ...], bool], Any] = {}

    def verify(pstate_clamped: PhysicsState, raw_tendency: Any, raw_carry: dict):
        nonneg_names = tuple(
            nm
            for nm in raw_tendency.tracers
            if nm in _NON_NEGATIVE_TRACERS and nm in pstate_clamped.tracers
        )
        prev_step = raw_carry.get("_prev_step")
        ref = (
            prev_step.get("q_tendency")
            if isinstance(prev_step, dict)
            else raw_tendency.specific_humidity
        )
        ref_shape = tuple(ref.shape)
        p_thick = raw_carry.get("pressure_thickness")
        has_p_thick = p_thick is not None
        key = (nonneg_names, ref_shape, has_p_thick)
        jit_fn = cache.get(key)
        if jit_fn is None:
            @jax.jit
            def jit_fn(q_state, nn_state_tup, raw_t, raw_q, nn_tend_tup, p_thk):
                qpos = jnp.maximum(q_state, 0.0)
                inv_dt = 1.0 / dt_float
                capped_dq = jnp.maximum(raw_q, -qpos * inv_dt)
                capped_nn = tuple(
                    jnp.maximum(
                        nn_tend_tup[i],
                        -jnp.maximum(nn_state_tup[i], 0.0) * inv_dt,
                    )
                    for i in range(len(nonneg_names))
                )
                zeros = jnp.zeros_like(raw_q)
                liq_corr = sum(
                    (
                        capped_nn[i] - nn_tend_tup[i]
                        for i, nm in enumerate(nonneg_names)
                        if nm in _LIQUID_WATER_TRACERS
                    ),
                    zeros,
                )
                ice_corr = sum(
                    (
                        capped_nn[i] - nn_tend_tup[i]
                        for i, nm in enumerate(nonneg_names)
                        if nm in _ICE_WATER_TRACERS
                    ),
                    zeros,
                )
                cond_corr = liq_corr + ice_corr
                avail = qpos * inv_dt + capped_dq
                safe_corr = jnp.where(cond_corr > 0.0, cond_corr, 1.0)
                charge_frac = jnp.where(
                    cond_corr > 0.0, jnp.clip(avail / safe_corr, 0.0, 1.0), 0.0
                )
                charge = charge_frac * cond_corr
                app_dq = jnp.maximum(capped_dq - charge, -qpos * inv_dt)
                heating = (
                    charge_frac
                    * (
                        physical_constants.alhc * liq_corr
                        + physical_constants.alhs * ice_corr
                    )
                    / physical_constants.cpd
                )
                app_dt = raw_t + heating

                corr_diag = {
                    "specific_humidity_tendency": jnp.reshape(
                        app_dq - raw_q, ref_shape
                    )
                }
                for i, nm in enumerate(nonneg_names):
                    if nm in _WATER_MASS_TRACERS and nm in declared_tracers:
                        corr_diag[f"{nm}_tendency"] = jnp.reshape(
                            capped_nn[i] - nn_tend_tup[i], ref_shape
                        )
                tot = sum(
                    corr_diag.values(), jnp.zeros(ref_shape, dtype=raw_q.dtype)
                )
                corr_diag["total_water_tendency"] = tot
                if has_p_thick:
                    corr_diag["column_water_source"] = jnp.sum(
                        jnp.reshape(tot, p_thk.shape)
                        * p_thk
                        / physical_constants.grav,
                        axis=0,
                    )
                q_tend_diag = jnp.reshape(app_dq, ref_shape)
                capped_water_col = jnp.stack(
                    [jnp.reshape(app_dq, (raw_q.shape[0], -1))]
                    + [
                        jnp.reshape(capped_nn[i], (raw_q.shape[0], -1))
                        for i in range(len(nonneg_names))
                    ],
                    axis=0,
                )
                return (
                    app_dt,
                    app_dq,
                    capped_nn,
                    capped_water_col,
                    corr_diag,
                    q_tend_diag,
                )

            cache[key] = jit_fn

        nn_state_tup = tuple(pstate_clamped.tracers[nm] for nm in nonneg_names)
        nn_tend_tup = tuple(raw_tendency.tracers[nm] for nm in nonneg_names)
        (
            app_dt,
            app_dq,
            capped_nn,
            capped_water_col,
            corr_diag,
            q_tend_diag,
        ) = jit_fn(
            pstate_clamped.specific_humidity,
            nn_state_tup,
            raw_tendency.temperature,
            raw_tendency.specific_humidity,
            nn_tend_tup,
            p_thick,
        )
        new_tracers = {
            **raw_tendency.tracers,
            **{nm: capped_nn[i] for i, nm in enumerate(nonneg_names)},
        }
        applied = raw_tendency.copy(
            temperature=app_dt,
            specific_humidity=app_dq,
            tracers=new_tracers,
        )
        new_carry = {**raw_carry, "water_positivity_correction": corr_diag}
        if isinstance(prev_step, dict):
            new_carry["_prev_step"] = {**prev_step, "q_tendency": q_tend_diag}
        return applied, new_carry, nonneg_names, capped_water_col

    return verify


def _build_surgical_post_anchor(model: Any, dt_float: float):
    """Build a minimal post-physics anchor updater without full-state round-trips."""
    from jcm.physics.composable_physics import ComposablePhysics

    physics = model.physics
    if not model._post_physics_fields or not isinstance(physics, ComposablePhysics):
        return None

    slot_names = physics._slot_names()
    vec_cols = bool(physics.vectorize_columns)

    try:
        from dinosaur.scales import units
        from jcm.dycore.dinosaur.dycore import DinosaurDycore, SEMI_LAGRANGIAN
    except Exception:  # noqa: BLE001
        DinosaurDycore = ()  # type: ignore[assignment]
        SEMI_LAGRANGIAN = ""

    dycore = model.dycore
    if (
        isinstance(dycore, DinosaurDycore)
        and dycore._advection == SEMI_LAGRANGIAN
        and all(
            nm == "temperature" or nm in dycore._nodal_tracers
            for nm in slot_names
        )
    ):
        specs = dycore._physics_specs
        nd_rate = float(
            specs.nondimensionalize(1.0 * units.dimensionless / units.second)
        )
        dim_val = float(specs.dimensionalize(1.0, units.dimensionless).m)
        dt_dy = float(dycore._dt)
        eq = dycore._primitive
        grid = eq.coords.horizontal
        tr_slot_names = tuple(
            nm for nm in slot_names if nm not in ("temperature", "specific_humidity")
        )

        @jax.jit
        def _anchor_dino_jit(
            temp_var_modal,
            q_raw,
            tr_raw_tup,
            t_tend,
            q_tend,
            tr_tend_tup,
        ):
            t_after = (
                grid.to_nodal(temp_var_modal + dycore._dt * grid.to_modal(t_tend))
                + eq.reference_temperature[:, jnp.newaxis, jnp.newaxis]
            )
            q_after = jnp.maximum(
                (q_raw + (dt_dy * nd_rate) * q_tend) * dim_val, 0.0
            )
            tr_after = []
            for i, nm in enumerate(tr_slot_names):
                spec = dycore.tracer_specs.get(nm)
                if spec is not None and not spec.nondimensionalize:
                    v = tr_raw_tup[i] + dt_dy * tr_tend_tup[i]
                else:
                    v = (tr_raw_tup[i] + (dt_dy * nd_rate) * tr_tend_tup[i]) * dim_val
                if nm in _NON_NEGATIVE_TRACERS:
                    v = jnp.maximum(v, 0.0)
                tr_after.append(v)
            if vec_cols:
                nlev = t_after.shape[0]
                t_after = t_after.reshape(nlev, -1)
                q_after = q_after.reshape(nlev, -1)
                tr_after = [v.reshape(nlev, -1) for v in tr_after]
            slot_tr = {nm: tr_after[i] for i, nm in enumerate(tr_slot_names)}
            return {
                "temperature": t_after,
                "specific_humidity": q_after,
                "tracers": slot_tr,
                "valid": jnp.ones((), dtype=t_after.dtype),
            }

        def record_fn(x, pstate_clamped, phys_tend, carry):
            del pstate_clamped
            slot = _anchor_dino_jit(
                x.temperature_variation,
                x.tracers["specific_humidity"],
                tuple(x.tracers[nm] for nm in tr_slot_names),
                phys_tend.temperature,
                phys_tend.specific_humidity,
                tuple(phys_tend.tracers[nm] for nm in tr_slot_names),
            )
            return {**carry, POST_PHYSICS_STATE_KEY: slot}

        return record_fn

    @jax.jit
    def _fallback_anchor_jit(x, pstate_clamped, phys_tend, slot_template):
        dummy_carry = {POST_PHYSICS_STATE_KEY: slot_template}
        out = record_post_physics_anchor(
            physics,
            dummy_carry,
            pstate_clamped,
            phys_tend,
            dt_float,
            after_physics_state_fn=partial(dycore.after_physics_state, x),
        )
        return out[POST_PHYSICS_STATE_KEY]

    def record_fallback(x, pstate_clamped, phys_tend, carry):
        slot = _fallback_anchor_jit(
            x, pstate_clamped, phys_tend, carry[POST_PHYSICS_STATE_KEY]
        )
        return {**carry, POST_PHYSICS_STATE_KEY: slot}

    return record_fallback


def _get_model_bridges(model: Any):
    bridges = _MODEL_BRIDGE_CACHE.get(model)
    if bridges is not None:
        return bridges
    owner = model
    model = weakref.proxy(model)

    dt_float = float(model.dt_si.m)
    has_dycore_fields = bool(model._dycore_field_names)
    has_post_anchor = bool(model._post_physics_fields)

    @jax.jit
    def project_state_fn(x):
        pstate_raw = model.dycore.to_physics_state(x)
        extra = (
            model.dycore.physics_fields(x, pstate_raw)
            if has_dycore_fields
            else {}
        )
        pstate_clamped = verify_state(pstate_raw)
        return pstate_clamped, extra

    surgical_verifier = _build_surgical_tendency_verifier(model.physics, dt_float)
    surgical_anchor = (
        _build_surgical_post_anchor(model, dt_float)
        if has_post_anchor
        else None
    )

    if surgical_verifier is not None:
        def finalize_step_fn(x, pstate_clamped, raw_tendency, raw_carry):
            phys_tend, new_carry, _, _ = surgical_verifier(
                pstate_clamped, raw_tendency, raw_carry
            )
            if surgical_anchor is not None:
                new_carry = surgical_anchor(
                    x, pstate_clamped, phys_tend, new_carry
                )
            return phys_tend, new_carry
    else:
        @jax.jit
        def finalize_step_fn(x, pstate_clamped, raw_tendency, raw_carry):
            physics_tendency, new_physics_state = (
                finalize_physics_tendencies_and_carry(
                    pstate_clamped,
                    raw_tendency,
                    raw_carry,
                    dt_float,
                    model.physics,
                )
            )
            if has_post_anchor:
                new_physics_state = record_post_physics_anchor(
                    model.physics,
                    new_physics_state,
                    pstate_clamped,
                    physics_tendency,
                    dt_float,
                    after_physics_state_fn=partial(
                        model.dycore.after_physics_state, x
                    ),
                )
            return physics_tendency, new_physics_state

    bridges = (project_state_fn, finalize_step_fn)
    _MODEL_BRIDGE_CACHE[owner] = bridges
    return bridges


def _resolve_snap(diag: dict, name: str):
    if "." in name:
        head, _, attr = name.partition(".")
        return getattr(diag[head], attr)
    return diag[name]


_CUM_DAYS_NO_LEAP_HOST = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)


def _solar_host_from_clock(days: int, seconds: int) -> tuple[int, int, float]:
    """Return ``(calendar_year, day_of_year, tyear_f32)`` matching ``_solar_from_date``."""
    jdn = days + 2440588
    l = jdn + 68569  # noqa: E741
    n = (4 * l) // 146097
    l = l - (146097 * n + 3) // 4  # noqa: E741
    i = (4000 * (l + 1)) // 1461001
    l = l - (1461 * i) // 4 + 31  # noqa: E741
    j = (80 * l) // 2447
    day = l - (2447 * j) // 80
    l = j // 11  # noqa: E741
    month = j + 2 - 12 * l
    year = 100 * (n - 49) + i + l
    is_leap = ((year % 4 == 0) and (year % 100 != 0)) or (year % 400 == 0)
    doy_0 = (
        _CUM_DAYS_NO_LEAP_HOST[month - 1]
        + (1 if (is_leap and month >= 3) else 0)
        + (day - 1)
    )
    frac_day = seconds / float(SECONDS_PER_DAY)
    days_in_yr = 366.0 if is_leap else 365.0
    tyear_f = float(np.float32((doy_0 + frac_day) / days_in_yr))
    return int(year), int(doy_0 + 1), tyear_f


def _gregorian_bracket_host(days: int, seconds: int) -> tuple[int, int]:
    """Return 0-based ``(idx_cur, idx_other)`` matching ``_echam_time_weights``."""
    jdn = days + 2440588
    l = jdn + 68569  # noqa: E741
    n = (4 * l) // 146097
    l = l - (146097 * n + 3) // 4  # noqa: E741
    i = (4000 * (l + 1)) // 1461001
    l = l - (1461 * i) // 4 + 31  # noqa: E741
    j = (80 * l) // 2447
    day = l - (2447 * j) // 80
    l = j // 11  # noqa: E741
    month = j + 2 - 12 * l
    year = 100 * (n - 49) + i + l
    is_leap = ((year % 4 == 0) and (year % 100 != 0)) or (year % 400 == 0)
    dim = 29 if (month == 2 and is_leap) else _DAYS_IN_MONTH_HOST[month - 1]
    before_mid = ((day - 1) * SECONDS_PER_DAY + seconds) <= (
        dim * (SECONDS_PER_DAY // 2)
    )
    idx_cur = month - 1
    if before_mid:
        idx_other = 11 if month == 1 else month - 2
    else:
        idx_other = 0 if month == 12 else month
    return idx_cur, idx_other


def _get_bracket_slice_jit(n_ms: int, n_mid: int):
    key = (n_ms, n_mid)
    fn = _BRACKET_SLICE_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    @jax.jit
    def _slice_fn(ms_tables, mid_tables, idx_cur, idx_other):
        ms_vals = tuple(t[idx_cur] for t in ms_tables)
        mid_cur = tuple(t[idx_cur] for t in mid_tables)
        mid_other = tuple(t[idx_other] for t in mid_tables)
        return ms_vals, mid_cur, mid_other

    _BRACKET_SLICE_JIT_CACHE[key] = _slice_fn
    return _slice_fn


def _get_step_forcing_jit(dt_seconds: int):
    fn = _STEP_FORCING_JIT_CACHE.get(dt_seconds)
    if fn is not None:
        return fn

    @jax.jit
    def _step_fn(clock, step_count, mid_cur, mid_other, dyn_ts):
        date = DateData(clock, step_count, dt_seconds)
        if mid_cur:
            _, wgt_cur, wgt_other = _echam_time_weights(date)
            blended = tuple(
                wgt_cur * rc + wgt_other * ro
                for rc, ro in zip(mid_cur, mid_other)
            )
        else:
            blended = ()
        dyn_vals = tuple(_select_time_series(ts, date) for ts in dyn_ts)
        solar = _solar_from_date(date)
        clock_next = clock + jdt.Timedelta(seconds=jnp.int32(dt_seconds))
        step_next = step_count + jnp.int32(1)
        return blended, dyn_vals, solar, clock_next, step_next

    _STEP_FORCING_JIT_CACHE[dt_seconds] = _step_fn
    return _step_fn


class _MpsForcingSelector:
    """Host-bracketed ``ForcingData.select`` equivalent for concrete MPS runs.

    Slices 12-month ``WRAP_YEAR`` ``TimeSeries`` tables once per half-month
    bracket instead of executing five ``jnp.take`` gathers per 4-D table on
    every model step, while keeping ``_echam_time_weights``, ``_solar_from_date``,
    and any date-aligned/non-monthly ``TimeSeries`` leaves identical to
    ``ForcingData.select``.
    """

    def __init__(self, forcing: ForcingData, dt_seconds: int):
        self.dt_seconds = dt_seconds
        leaves, self.treedef = tree_flatten(
            forcing, is_leaf=lambda x: isinstance(x, TimeSeries)
        )
        self.base_leaves = list(leaves)
        self.ms_indices: list[int] = []
        ms_tables: list[Any] = []
        self.mid_indices: list[int] = []
        mid_tables: list[Any] = []
        self.dyn_indices: list[int] = []
        dyn_ts: list[TimeSeries] = []

        for idx, leaf in enumerate(leaves):
            if not isinstance(leaf, TimeSeries):
                continue
            n_time = int(leaf.values.shape[0])
            if n_time == 0:
                self.base_leaves[idx] = leaf.values
                continue
            align_code = int(np.asarray(leaf.align_mode))
            if n_time == 12 and align_code == WRAP_YEAR:
                # Anchors mean something only for a 12-record climatology;
                # ``None`` selects the month-start hold, as
                # ``forcing._select_time_series`` reads it.
                anchors_code = (
                    MONTH_START
                    if leaf.anchors is None
                    else int(np.asarray(leaf.anchors))
                )
                if anchors_code == MID_MONTH:
                    self.mid_indices.append(idx)
                    mid_tables.append(leaf.values)
                else:
                    self.ms_indices.append(idx)
                    ms_tables.append(leaf.values)
            else:
                self.dyn_indices.append(idx)
                dyn_ts.append(leaf)

        self.ms_tables = tuple(ms_tables)
        self.mid_tables = tuple(mid_tables)
        self.dyn_ts = tuple(dyn_ts)
        self.tables = self.ms_tables + self.mid_tables
        self.slice_jit = (
            _get_bracket_slice_jit(len(self.ms_tables), len(self.mid_tables))
            if (self.ms_tables or self.mid_tables)
            else None
        )
        self.step_jit = _get_step_forcing_jit(dt_seconds)
        self.cached_bracket: tuple[int, int] | None = None
        self.mid_cur: tuple[Any, ...] = ()
        self.mid_other: tuple[Any, ...] = ()

    def _ensure_bracket(self, days: int, seconds: int) -> None:
        global _LAST_FORCING_BRACKET  # noqa: PLW0603
        if self.slice_jit is None:
            return
        bracket = _gregorian_bracket_host(days, seconds)
        if bracket == self.cached_bracket:
            return
        idx_cur, idx_other = bracket
        if (
            _LAST_FORCING_BRACKET is not None
            and len(_LAST_FORCING_BRACKET[0]) == len(self.tables)
            and all(
                a is b for a, b in zip(_LAST_FORCING_BRACKET[0], self.tables)
            )
            and _LAST_FORCING_BRACKET[1] == len(self.ms_tables)
            and _LAST_FORCING_BRACKET[2] == bracket
        ):
            ms_vals, self.mid_cur, self.mid_other = _LAST_FORCING_BRACKET[3]
        else:
            ms_vals, self.mid_cur, self.mid_other = self.slice_jit(
                self.ms_tables,
                self.mid_tables,
                jnp.int32(idx_cur),
                jnp.int32(idx_other),
            )
            _LAST_FORCING_BRACKET = (
                self.tables,
                len(self.ms_tables),
                bracket,
                (ms_vals, self.mid_cur, self.mid_other),
            )
        for leaf_idx, val in zip(self.ms_indices, ms_vals):
            self.base_leaves[leaf_idx] = val
        self.cached_bracket = bracket

    def step(
        self,
        clock: jdt.Datetime,
        step_count: Any,
        days_host: int,
        seconds_host: int,
    ):
        self._ensure_bracket(days_host, seconds_host)
        blended, dyn_vals, solar, clock_next, step_next = self.step_jit(
            clock, step_count, self.mid_cur, self.mid_other, self.dyn_ts
        )
        step_leaves = list(self.base_leaves)
        for leaf_idx, val in zip(self.mid_indices, blended):
            step_leaves[leaf_idx] = val
        for leaf_idx, val in zip(self.dyn_indices, dyn_vals):
            step_leaves[leaf_idx] = val
        forcing_now = self.treedef.unflatten(step_leaves).copy(solar=solar)
        return forcing_now, clock_next, step_next


def _get_cached_forcing_selector(
    forcing: ForcingData, dt_seconds: int, work_dtype: Any
) -> _MpsForcingSelector:
    global _FORCING_SELECTOR_SLOT  # noqa: PLW0603
    slot = _FORCING_SELECTOR_SLOT
    if (
        slot is not None
        and slot[0]() is forcing
        and slot[1] == dt_seconds
        and slot[2] == work_dtype
    ):
        return slot[3]

    flat_leaves = jax.tree_util.tree_leaves(forcing)
    needs_cast = any(
        hasattr(a, "dtype")
        and jnp.issubdtype(a.dtype, jnp.floating)
        and a.dtype != work_dtype
        for a in flat_leaves
    )
    forcing_f32 = (
        tree_map(
            lambda a: (
                a.astype(work_dtype)
                if (
                    hasattr(a, "dtype")
                    and jnp.issubdtype(a.dtype, jnp.floating)
                    and a.dtype != work_dtype
                )
                else a
            ),
            forcing,
        )
        if needs_cast
        else forcing
    )
    selector = _MpsForcingSelector(forcing_f32, dt_seconds)
    try:
        _FORCING_SELECTOR_SLOT = (
            weakref.ref(forcing), dt_seconds, work_dtype, selector
        )
    except TypeError:
        _FORCING_SELECTOR_SLOT = None
    return selector


def _get_diag_flush_jit(has_acc_mask: tuple[bool, ...], is_one_mask: tuple[bool, ...]):
    key = (has_acc_mask, is_one_mask)
    fn = _DIAG_FLUSH_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    if all(is_one_mask):

        @jax.jit
        def _flush_ones(accs, vals):
            return tuple(
                (accs[idx] + vals[idx]) if has_acc else vals[idx]
                for idx, has_acc in enumerate(has_acc_mask)
            )

        _DIAG_FLUSH_JIT_CACHE[key] = _flush_ones
        return _flush_ones

    @jax.jit
    def _flush(accs, vals, cnts_f32):
        out = []
        for idx, (has_acc, is_one) in enumerate(zip(has_acc_mask, is_one_mask)):
            term = vals[idx] if is_one else (vals[idx] * cnts_f32[idx])
            out.append((accs[idx] + term) if has_acc else term)
        return tuple(out)

    _DIAG_FLUSH_JIT_CACHE[key] = _flush
    return _flush


def _get_diag_finalize_jit(
    has_acc_mask: tuple[bool, ...], is_full_mask: tuple[bool, ...]
):
    key = (has_acc_mask, is_full_mask)
    fn = _DIAG_FINAL_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    @jax.jit
    def _finalize(accs, vals, cnts_f32, inv_n_f32):
        out = []
        for idx, (has_acc, is_full) in enumerate(
            zip(has_acc_mask, is_full_mask)
        ):
            if not has_acc and is_full:
                out.append(vals[idx])
            else:
                term = vals[idx] * cnts_f32[idx]
                tot = (accs[idx] + term) if has_acc else term
                out.append(tot * inv_n_f32)
        return tuple(out)

    _DIAG_FINAL_JIT_CACHE[key] = _finalize
    return _finalize


_UNPACK_SLICES_CACHE: dict[int, Any] = {}


def _get_unpack_slices_jit(n_ch: int):
    fn = _UNPACK_SLICES_CACHE.get(n_ch)
    if fn is None:

        @jax.jit
        def _unpack(arr):
            return tuple(arr[k] for k in range(n_ch))

        _UNPACK_SLICES_CACHE[n_ch] = _unpack
        fn = _unpack
    return fn


def _apply_mlx_out3d_accum(
    avg_diag: Any,
    mlx_out3d_accum: dict[str, Any],
    inner_steps: int,
    mps_dev: Any,
) -> Any:
    """Materialize MLX-accumulated pure-output 3-D diagnostics once per frame."""
    if not mlx_out3d_accum or not isinstance(avg_diag, dict):
        return avg_diag
    import mlx.core as mx

    inv_n = np.float32(1.0 / float(inner_steps))
    mean_mx: dict[str, Any] = {
        k: v * inv_n for k, v in mlx_out3d_accum.items()
    }
    mx.eval(*mean_mx.values())
    out = dict(avg_diag)

    ice_mx = mean_mx.get("ice_nuc")
    if ice_mx is not None:
        from jcm.physics.aerosol.jam.ice_nucleation._ice_nuc_metal import (
            _get_unpack_jit,
        )

        n_ice = int(ice_mx.shape[0])
        ice_j = jax.device_put(np.array(ice_mx, copy=False), mps_dev)
        fa_avg, papnx_avg = _get_unpack_jit(n_ice == 9)(ice_j)
        if "freezing_aerosol" in out and out["freezing_aerosol"] is not None:
            cur_fa = out["freezing_aerosol"]
            fa_repl = {
                f.name: getattr(fa_avg, f.name)
                for f in dataclasses.fields(cur_fa)
                if getattr(cur_fa, f.name) is not None
            }
            out["freezing_aerosol"] = dataclasses.replace(cur_fa, **fa_repl)
        if papnx_avg is not None and "cirrus_aerosol_number" in out:
            out["cirrus_aerosol_number"] = papnx_avg

    cld_mx = mean_mx.get("cld_tail")
    if cld_mx is not None:
        n_cld = int(cld_mx.shape[0])
        cld_j = jax.device_put(np.array(cld_mx, copy=False), mps_dev)
        slices = _get_unpack_slices_jit(n_cld)(cld_j)
        if "clouds" in out and out["clouds"] is not None:
            cur_c = out["clouds"]
            cld_map = (
                ("rain_flux", slices[0]),
                ("snow_flux", slices[1]),
                ("precip_formation_rate", slices[2]),
                ("precip_evaporation_rate", slices[3]),
                ("incloud_liquid", slices[4]),
                ("incloud_ice", slices[5]),
                ("incloud_rain_formation", slices[6]),
                ("incloud_snow_formation", slices[7]),
                ("incloud_riming", slices[8]),
                ("process_cloud_fraction", slices[9]),
                ("condensate_evaporation_rate", slices[10]),
                ("qnc_prev", slices[16]),
                ("qni_prev", slices[17]),
            )
            c_repl = {
                nm: val
                for nm, val in cld_map
                if getattr(cur_c, nm, None) is not None
            }
            if c_repl:
                out["clouds"] = dataclasses.replace(cur_c, **c_repl)
        for key_nm, pos in (
            ("reffl", 11),
            ("reffi", 12),
            ("precip_cover", 13),
            ("pfrain", 14),
            ("pfsnow", 15),
        ):
            if key_nm in out and out[key_nm] is not None:
                out[key_nm] = slices[pos]

    ox_mx = mean_mx.get("oxidants")
    if ox_mx is not None and "oxidants" in out and out["oxidants"] is not None:
        ox_j = jax.device_put(np.array(ox_mx, copy=False), mps_dev)
        ox_slices = _get_unpack_slices_jit(4)(ox_j)
        cur_ox = out["oxidants"]
        ox_repl = {
            nm: val
            for nm, val in (
                ("oh", ox_slices[0]),
                ("no3", ox_slices[1]),
                ("o3", ox_slices[2]),
                ("h2o2", ox_slices[3]),
            )
            if getattr(cur_ox, nm, None) is not None
        }
        if ox_repl:
            out["oxidants"] = dataclasses.replace(cur_ox, **ox_repl)

    act_mx = mean_mx.get("act_3d")
    if act_mx is not None:
        act_j = jax.device_put(np.array(act_mx, copy=False), mps_dev)
        act_slices = _get_unpack_slices_jit(2)(act_j)
        for key_nm, slc in (
            ("activated_cdnc", act_slices[0]),
            ("activation_potential", act_slices[0]),
            ("activated_fraction", act_slices[1]),
        ):
            if key_nm in out and out[key_nm] is not None:
                tmpl = out[key_nm]
                out[key_nm] = slc.reshape(tmpl.shape).astype(tmpl.dtype)

    vdiff_mx = mean_mx.get("vdiff_3d")
    if vdiff_mx is None and "vdiff_2a" in mean_mx and "vdiff_2b" in mean_mx:
        vdiff_mx = mx.concatenate(
            [mean_mx["vdiff_2a"], mean_mx["vdiff_2b"]], axis=0
        )
        mx.eval(vdiff_mx)
    if (
        vdiff_mx is not None
        and "vertical_diffusion" in out
        and out["vertical_diffusion"] is not None
    ):
        cur_vd = out["vertical_diffusion"]
        vd_j = jax.device_put(np.array(vdiff_mx, copy=False), mps_dev)
        vd_slices = _get_unpack_slices_jit(4)(vd_j)
        vd_repl = {
            nm: slc.reshape(getattr(cur_vd, nm).shape).astype(
                getattr(cur_vd, nm).dtype
            )
            for nm, slc in (
                ("tke", vd_slices[0]),
                ("thv_variance", vd_slices[1]),
                ("km", vd_slices[2]),
                ("kh", vd_slices[3]),
            )
            if getattr(cur_vd, nm, None) is not None
        }
        thvs_mx = mean_mx.get("vdiff_thvsig_1d")
        if (
            thvs_mx is not None
            and getattr(cur_vd, "thv_sigma", None) is not None
        ):
            tmpl_s = cur_vd.thv_sigma
            thvs_j = jax.device_put(np.array(thvs_mx[0], copy=False), mps_dev)
            vd_repl["thv_sigma"] = thvs_j.reshape(tmpl_s.shape).astype(
                tmpl_s.dtype
            )
        if vd_repl:
            out["vertical_diffusion"] = dataclasses.replace(cur_vd, **vd_repl)

    conv_mx = mean_mx.get("conv_3d")
    if conv_mx is None and "conv_3d_raw16" in mean_mx:
        conv_mx = mx.take(
            mean_mx["conv_3d_raw16"],
            mx.array([6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 2, 3], dtype=mx.int32),
            axis=0,
        )
        mx.eval(conv_mx)
    if (
        conv_mx is not None
        and "convection" in out
        and out["convection"] is not None
    ):
        conv_j = jax.device_put(np.array(conv_mx, copy=False), mps_dev)
        c_slices = _get_unpack_slices_jit(int(conv_mx.shape[0]))(conv_j)
        cur_cv = out["convection"]
        cv_map = (
            ("mass_flux_up", c_slices[0]),
            ("mass_flux_down", c_slices[1]),
            ("entrain_up", c_slices[2]),
            ("entrain_down", c_slices[3]),
            ("precip_flux", c_slices[4]),
            ("precip_formation", c_slices[5]),
            ("qc_conv", c_slices[6]),
            ("qi_conv", c_slices[7]),
            ("precip_efficiency", c_slices[8]),
            ("precip_evap_fraction", c_slices[9]),
            ("heating_rate", c_slices[10]),
            ("moistening_rate", c_slices[11]),
        )
        cv_repl = {
            nm: val
            for nm, val in cv_map
            if getattr(cur_cv, nm, None) is not None
        }
        if cv_repl:
            out["convection"] = dataclasses.replace(cur_cv, **cv_repl)

    emi_1d_mx = mean_mx.get("emi_1d")
    if emi_1d_mx is not None:
        from jcm.physics.aerosol.jam.emissions._emissions_metal import (
            EMI_DEFER_KEYS,
        )

        emi_j = jax.device_put(np.array(emi_1d_mx, copy=False), mps_dev)
        emi_slices = _get_unpack_slices_jit(int(emi_1d_mx.shape[0]))(emi_j)
        for pos, key_nm in enumerate(EMI_DEFER_KEYS):
            if key_nm in out and out[key_nm] is not None:
                tmpl = out[key_nm]
                out[key_nm] = emi_slices[pos].reshape(tmpl.shape).astype(tmpl.dtype)

    dry_1d_mx = mean_mx.get("dry_1d")
    if dry_1d_mx is not None:
        from jcm.physics.aerosol.jam.emissions._emissions_metal import (
            DRY_DEFER_KEYS,
        )

        dry_j = jax.device_put(np.array(dry_1d_mx, copy=False), mps_dev)
        dry_slices = _get_unpack_slices_jit(int(dry_1d_mx.shape[0]))(dry_j)
        for pos, key_nm in enumerate(DRY_DEFER_KEYS):
            if key_nm in out and out[key_nm] is not None:
                tmpl = out[key_nm]
                out[key_nm] = dry_slices[pos].reshape(tmpl.shape).astype(tmpl.dtype)

    wet_1d_mx = mean_mx.get("wet_1d")
    if wet_1d_mx is not None:
        from jcm.physics.aerosol.jam.emissions._emissions_metal import (
            WET_DEFER_KEYS,
        )

        wet_j = jax.device_put(np.array(wet_1d_mx, copy=False), mps_dev)
        wet_slices = _get_unpack_slices_jit(int(wet_1d_mx.shape[0]))(wet_j)
        for pos, key_nm in enumerate(WET_DEFER_KEYS):
            if key_nm in out and out[key_nm] is not None:
                tmpl = out[key_nm]
                out[key_nm] = wet_slices[pos].reshape(tmpl.shape).astype(tmpl.dtype)

    cscav_mx = mean_mx.get("conv_scav_1d")
    if (
        cscav_mx is not None
        and "_conv_scav_flux" in out
        and isinstance(out["_conv_scav_flux"], dict)
        and out["_conv_scav_flux"]
    ):
        cur_cs = out["_conv_scav_flux"]
        n_cs = int(cscav_mx.shape[0])
        if len(cur_cs) == n_cs:
            cs_j = jax.device_put(np.array(cscav_mx, copy=False), mps_dev)
            cs_slices = _get_unpack_slices_jit(n_cs)(cs_j)
            out["_conv_scav_flux"] = {
                sk: cs_slices[pos].reshape(sv.shape).astype(sv.dtype)
                for pos, (sk, sv) in enumerate(cur_cs.items())
            }
    return out


class _MpsDiagAccumulator:
    """Run-length coalesced frame accumulator for physics diagnostics.

    Cached sub-trees (e.g. LW radiation fluxes and Mie aerosol optics on
    non-radiation steps) retain the exact same ``jax.Array`` object across
    consecutive inner steps; coalescing ``k`` identical references into a
    single ``k * array`` (and a zero-op pass-through when ``k == inner_steps``)
    avoids launching hundreds of redundant 3-D elementwise additions per step.
    """

    def __init__(
        self,
        prune_fn,
        select_fn,
        inner_steps: int,
        placeholder_ids: frozenset[int] = frozenset(),
    ):
        self.prune_fn = prune_fn
        self.select_fn = select_fn
        self.inner_steps = inner_steps
        self.placeholder_ids = placeholder_ids
        self.treedef: Any = None
        self.is_inexact: tuple[bool, ...] = ()
        self.cur_leaves: list[Any] = []
        self.counts: list[int] = []
        self.acc_leaves: list[Any] = []

    def add(self, ps_next: Any) -> None:
        from jcm.model import _without_unsaved_carry_slots

        pruned = self.prune_fn(_without_unsaved_carry_slots(ps_next))
        if self.select_fn is not None:
            pruned = self.select_fn(pruned)
        leaves, treedef = tree_flatten(pruned)

        if self.treedef is None:
            self.treedef = treedef
            self.is_inexact = tuple(
                bool(hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.inexact))
                for x in leaves
            )
            self.cur_leaves = list(leaves)
            self.counts = [1] * len(leaves)
            self.acc_leaves = [None] * len(leaves)
            return

        changed_idx: list[int] = []
        has_acc_list: list[bool] = []
        is_one_list: list[bool] = []
        cnts_list: list[float] = []
        accs_in: list[Any] = []
        vals_in: list[Any] = []

        for idx, new_leaf in enumerate(leaves):
            if not self.is_inexact[idx]:
                self.cur_leaves[idx] = new_leaf
                continue
            if (
                new_leaf is self.cur_leaves[idx]
                or id(self.cur_leaves[idx]) in self.placeholder_ids
            ):
                self.counts[idx] += 1
            else:
                acc_prev = self.acc_leaves[idx]
                cnt_v = self.counts[idx]
                changed_idx.append(idx)
                has_acc_list.append(acc_prev is not None)
                is_one_list.append(cnt_v == 1)
                cnts_list.append(float(cnt_v))
                accs_in.append(acc_prev)
                vals_in.append(self.cur_leaves[idx])
                self.cur_leaves[idx] = new_leaf
                self.counts[idx] = 1

        if changed_idx:
            has_acc_tup = tuple(has_acc_list)
            is_one_tup = tuple(is_one_list)
            flush_fn = _get_diag_flush_jit(has_acc_tup, is_one_tup)
            if all(is_one_tup):
                updated = flush_fn(tuple(accs_in), tuple(vals_in))
            else:
                cnts_j = jnp.asarray(cnts_list, dtype=jnp.float32)
                updated = flush_fn(tuple(accs_in), tuple(vals_in), cnts_j)
            for pos, idx in enumerate(changed_idx):
                self.acc_leaves[idx] = updated[pos]

    def finalize(self) -> Any:
        inexact_idx: list[int] = []
        has_acc_list: list[bool] = []
        is_full_list: list[bool] = []
        cnts_list: list[float] = []
        accs_in: list[Any] = []
        vals_in: list[Any] = []

        for idx, is_flt in enumerate(self.is_inexact):
            if not is_flt:
                continue
            acc_prev = self.acc_leaves[idx]
            cnt_v = self.counts[idx]
            inexact_idx.append(idx)
            has_acc_list.append(acc_prev is not None)
            is_full_list.append(cnt_v == self.inner_steps)
            cnts_list.append(float(cnt_v))
            accs_in.append(acc_prev)
            vals_in.append(self.cur_leaves[idx])

        out_leaves = list(self.cur_leaves)
        if inexact_idx:
            cnts_j = jnp.asarray(cnts_list, dtype=jnp.float32)
            inv_n_j = jnp.asarray(1.0 / float(self.inner_steps), dtype=jnp.float32)
            final_vals = _get_diag_finalize_jit(
                tuple(has_acc_list), tuple(is_full_list)
            )(tuple(accs_in), tuple(vals_in), cnts_j, inv_n_j)
            for pos, idx in enumerate(inexact_idx):
                out_leaves[idx] = final_vals[pos]
        return self.treedef.unflatten(out_leaves)


def _make_excluded_accum_pruner(physics: Any, template: Any):
    """Strip carry-only and output-excluded fields before frame accumulation."""
    from jcm.physics.composable_physics import ComposablePhysics

    if not isinstance(physics, ComposablePhysics) or not isinstance(
        template, dict
    ):
        return lambda state: state

    drop_top = (
        physics._INTERNAL_DIAGNOSTIC_KEYS
        | physics._EXCLUDED_OUTPUT_KEYS
        | physics._UNFLATTENED_DICTS
    )
    excluded_sub = physics._EXCLUDED_OUTPUT_KEYS | physics._term_withheld_keys
    plan: dict[str, Any] = {}
    for key, val in template.items():
        if key in drop_top:
            plan[key] = "drop"
        elif dataclasses.is_dataclass(val):
            out_key = key.lstrip("_") if key.startswith("_") else key
            null_fields = tuple(
                f.name
                for f in dataclasses.fields(val)
                if f"{out_key}.{f.name}" in excluded_sub
                and getattr(val, f.name) is not None
            )
            if null_fields:
                plan[key] = null_fields

    if not plan:
        return lambda state: state

    def _prune(state):
        if not isinstance(state, dict):
            return state
        out = {}
        for key, val in state.items():
            action = plan.get(key)
            if action is None:
                out[key] = val
            elif action == "drop":
                continue
            else:
                out[key] = dataclasses.replace(
                    val, **{fn: None for fn in action}
                )
        return out

    return _prune


def _get_empty_diagnostics(model: Any):
    empty = _MODEL_EMPTY_DIAG_CACHE.get(model)
    if empty is None:
        empty = model.physics.get_empty_data(model.coords)
        _MODEL_EMPTY_DIAG_CACHE[model] = empty
    return empty


def _get_frame_fns(
    model: Any,
    initial_state: Any,
    initial_physics_state: Any,
    output_averages: bool,
    inner_steps: int,
    output_selection: OutputSelection,
):
    from jcm.model import _without_unsaved_carry_slots

    per_model = _MODEL_FRAME_FN_CACHE.get(model)
    if per_model is None:
        per_model = {}
        _MODEL_FRAME_FN_CACHE[model] = per_model

    key = (output_averages, inner_steps, output_selection)
    cached = per_model.get(key)
    if cached is not None:
        return cached

    empty_diagnostics = _get_empty_diagnostics(model)
    model = weakref.proxy(model)
    prune_excluded = _make_excluded_accum_pruner(model.physics, empty_diagnostics)

    select_physics = None
    if not output_selection.is_default:
        nodal_shape = tuple(
            jax.eval_shape(
                model.dycore.to_physics_state, initial_state
            ).u_wind.shape
        )
        select_physics = make_physics_pruner(
            model.physics,
            output_selection,
            prune_excluded(_without_unsaved_carry_slots(initial_physics_state)),
            nodal_shape,
        )
    selection = None if output_selection.is_default else output_selection

    @jax.jit
    def stack_frames_1_fn(frame0, midpoint0, bounds0):
        preds = tree_map(lambda x: jnp.expand_dims(x, axis=0), frame0)
        times = tree_map(
            lambda x: jax.lax.stop_gradient(jnp.expand_dims(x, axis=0)),
            midpoint0,
        )
        t_bounds = tree_map(
            lambda x: jax.lax.stop_gradient(jnp.expand_dims(x, axis=0)),
            bounds0,
        )
        return preds.replace(times=times, time_bounds=t_bounds)

    @jax.jit
    def stack_frames_multi_fn(frames, midpoints, bounds_list):
        preds = tree_map(lambda *xs: jnp.stack(xs, axis=0), *frames)
        times = tree_map(
            lambda *xs: jax.lax.stop_gradient(jnp.stack(xs, axis=0)),
            *midpoints,
        )
        t_bounds = tree_map(
            lambda *xs: jax.lax.stop_gradient(jnp.stack(xs, axis=0)),
            *bounds_list,
        )
        return preds.replace(times=times, time_bounds=t_bounds)

    def stack_frames_fn(frames, midpoints, bounds_list):
        if len(frames) == 1:
            return stack_frames_1_fn(frames[0], midpoints[0], bounds_list[0])
        return stack_frames_multi_fn(frames, midpoints, bounds_list)

    if output_averages:

        @jax.jit
        def init_accum_fn(pstate0):
            dyn0 = (
                select_dynamics(pstate0, selection)
                if selection is not None
                else pstate0
            )
            return tree_map(jnp.zeros_like, dyn0)

        @jax.jit
        def accum_dyn_step_fn(x_sum, pstate_next):
            dyn_next = (
                select_dynamics(pstate_next, selection)
                if selection is not None
                else pstate_next
            )
            return tree_map(lambda a, b: a + b, x_sum, dyn_next)

        @jax.jit
        def finalize_frame_avg_fn(x_sum, avg_diag, extra_start, extra_end):
            avg_dyn = tree_map(lambda s: s / inner_steps, x_sum)
            if isinstance(avg_diag, dict):
                updates = {}
                for name in model._STATE_DIAGNOSED_OUTPUTS:
                    if name in extra_end and name in avg_diag:
                        updates[name] = avg_diag[name] + (
                            (extra_end[name] - extra_start[name]) / inner_steps
                        ).reshape(avg_diag[name].shape).astype(
                            avg_diag[name].dtype
                        )
                if updates:
                    avg_diag = {**avg_diag, **updates}
            return avg_dyn, avg_diag

        out = (
            init_accum_fn,
            accum_dyn_step_fn,
            finalize_frame_avg_fn,
            (prune_excluded, select_physics),
            stack_frames_fn,
        )
    else:
        @jax.jit
        def finalize_frame_snap_fn(pstate_final, ps_final, extra_final):
            ps_clean = _without_unsaved_carry_slots(ps_final)
            if isinstance(ps_clean, dict):
                updates = {}
                for name in model._STATE_DIAGNOSED_OUTPUTS:
                    if name in extra_final and name in ps_clean:
                        updates[name] = (
                            extra_final[name]
                            .reshape(ps_clean[name].shape)
                            .astype(ps_clean[name].dtype)
                        )
                if updates:
                    ps_clean = {**ps_clean, **updates}
            dyn_out = (
                select_dynamics(pstate_final, selection)
                if selection is not None
                else pstate_final
            )
            if selection is not None and select_physics is not None:
                ps_clean = select_physics(ps_clean)
            return dyn_out, ps_clean

        out = (None, None, None, finalize_frame_snap_fn, stack_frames_fn)

    per_model[key] = out
    return out


def _get_mlx_cross_step_bundle(model: Any, initial_state: Any):
    """Build MLX-resident cross-step nodal-tracer helpers when supported."""
    from jcm.physics.composable_physics import ComposablePhysics

    if not isinstance(model.physics, ComposablePhysics):
        return None
    if not (
        getattr(model.physics, "vectorize_columns", False)
        and getattr(model.physics, "_column_state_sharding", None) is None
        and has_mps_metal_terms(model.physics)
    ):
        return None
    if not hasattr(initial_state, "tracers") or not isinstance(
        initial_state.tracers, dict
    ):
        return None
    if "specific_humidity" not in initial_state.tracers:
        return None

    try:
        import mlx.core as mx
        from jcm.dycore.dinosaur import _sl_metal
        from jcm.dycore.dinosaur._sl_fast import build_mps_mlx_step_bundle
        from jcm.dycore.dinosaur.dycore import SEMI_LAGRANGIAN, DinosaurDycore
        from jcm.dycore.dinosaur.state_bridge import (
            CONDENSATE_TRACERS,
            dynamics_state_to_physics_state,
        )
    except Exception:  # noqa: BLE001
        return None

    if (
        not isinstance(model.dycore, DinosaurDycore)
        or model.dycore.advection != SEMI_LAGRANGIAN
        or not _sl_metal.is_available()
    ):
        return None

    tracer_keys = tuple(
        k for k in initial_state.tracers if k != "specific_humidity"
    )
    per_model = _MODEL_MLX_LOOP_CACHE.get(model)
    if per_model is None:
        per_model = {}
        _MODEL_MLX_LOOP_CACHE[model] = per_model
    if tracer_keys in per_model:
        return per_model[tracer_keys]
    model = weakref.proxy(model)

    dycore_bundle = build_mps_mlx_step_bundle(model.dycore, tracer_keys)
    if dycore_bundle is None:
        per_model[tracer_keys] = None
        return None

    q_sample = initial_state.tracers["specific_humidity"]
    if q_sample.ndim != 3 or q_sample.dtype != jnp.float32:
        per_model[tracer_keys] = None
        return None

    nlev, nlon, nlat = (int(d) for d in q_sample.shape)
    ncols = nlon * nlat
    n_tr = len(tracer_keys)
    canon_names = ("specific_humidity",) + tracer_keys
    n_nodal = len(canon_names)
    canon_idx_map = {nm: i for i, nm in enumerate(canon_names)}
    tr_idx_map = {nm: i for i, nm in enumerate(tracer_keys)}

    nonneg_tr_indices = tuple(
        i for i, nm in enumerate(tracer_keys) if nm in _NON_NEGATIVE_TRACERS
    )
    nonneg_tr_names = tuple(tracer_keys[i] for i in nonneg_tr_indices)
    capped_canon_indices = (0,) + tuple(1 + i for i in nonneg_tr_indices)
    nonneg_canon_mask = tuple(
        1 if nm in _NON_NEGATIVE_TRACERS else 0 for nm in canon_names
    )

    coupled_names = dycore_bundle["coupled_names"]
    has_post_anchor = bool(model._post_physics_fields)
    slot_names = model.physics._slot_names() if has_post_anchor else ()
    slot_tr_names = tuple(
        nm for nm in slot_names if nm not in ("temperature", "specific_humidity")
    )
    sync_x0_list = list(coupled_names)
    if has_post_anchor:
        for nm in ("specific_humidity",) + slot_tr_names:
            if nm not in sync_x0_list:
                sync_x0_list.append(nm)
    sync_x0_names = tuple(sync_x0_list)
    sync_x0_canon_indices = tuple(canon_idx_map[nm] for nm in sync_x0_names)
    coupled_pos_in_x0 = tuple(sync_x0_names.index(nm) for nm in coupled_names)
    q_pos_in_x0 = (
        sync_x0_names.index("specific_humidity") if has_post_anchor else 0
    )
    slot_tr_pos_in_x0 = tuple(
        sync_x0_names.index(nm) for nm in slot_tr_names
    )

    cond_names = tuple(nm for nm in CONDENSATE_TRACERS if nm in tr_idx_map)
    raw_coupled_canon_indices = (0,) + tuple(
        1 + tr_idx_map[nm] for nm in cond_names
    )
    has_mcp = bool(dycore_bundle["has_mcp"])
    base_sync_tr_set = set(nonneg_tr_indices)

    dt_float = float(model.dt_si.m)
    has_dycore_fields = bool(model._dycore_field_names)
    surgical_verifier = _build_surgical_tendency_verifier(
        model.physics, dt_float
    )
    assert surgical_verifier is not None

    @jax.jit
    def pack_init_tracers_jit(x):
        return jnp.stack(
            [x.tracers[nm].reshape(nlev, ncols) for nm in canon_names], axis=0
        )

    @jax.jit
    def unpack_final_tracers_jit(x_modal, x_raw_col):
        tr_dict = {
            canon_names[i]: x_raw_col[i].reshape(nlev, nlon, nlat)
            for i in range(n_nodal)
        }
        return x_modal.replace(tracers=tr_dict)

    @jax.jit
    def build_post_slot_jit(x0_sync_3d, post_temp_col):
        q_col = jnp.maximum(x0_sync_3d[q_pos_in_x0], 0.0).reshape(nlev, ncols)
        slot_tr = {}
        for nm, pos in zip(slot_tr_names, slot_tr_pos_in_x0):
            v = x0_sync_3d[pos]
            if nm in _NON_NEGATIVE_TRACERS:
                v = jnp.maximum(v, 0.0)
            slot_tr[nm] = v.reshape(nlev, ncols)
        return {
            "temperature": post_temp_col,
            "specific_humidity": q_col,
            "tracers": slot_tr,
            "valid": jnp.ones((), dtype=post_temp_col.dtype),
        }

    @jax.jit
    def unpack_coupled_x0_jit(arr_3d):
        return tuple(arr_3d[pos] for pos in range(len(coupled_pos_in_x0)))

    need_jax_post_slot = any(
        getattr(t, "name", "") == "echam_1m_microphysics"
        or (
            getattr(t, "name", "") == "lohmann_2m_microphysics"
            and hasattr(t, "params")
            and int(t.params.get_value().nic_cirrus) != 2
        )
        for t in model.physics.terms
    )

    from dinosaur import spherical_harmonic as _sh
    from dinosaur.hybrid_coordinates import HybridCoordinates as _HybridCoords
    from dinosaur.scales import units as _d_units

    _P0_PA = physical_constants.p0

    _eq_p = model.dycore._primitive
    _grid_p = _eq_p.coords.horizontal
    _use_fast_proj = (
        isinstance(_eq_p.coords.vertical, _HybridCoords)
        and _grid_p.spmd_mesh is None
        and set(model._dycore_field_names) <= {"omega"}
    )
    if _use_fast_proj:
        _sht_inv_p = _grid_p.spherical_harmonics.inverse_transform
        _want_omega_p = "omega" in model._dycore_field_names
        _tril_inc_p = jnp.tril(jnp.ones((nlev, nlev), dtype=jnp.float32))
        _triu_exc_p = jnp.triu(jnp.ones((nlev, nlev), dtype=jnp.float32), k=1)
        _inv_cos_p = jnp.asarray(1.0 / _grid_p.cos_lat, dtype=jnp.float32)
        _sec2_p = jnp.asarray(
            _eq_p.nondim_coords.horizontal.sec2_lat, dtype=jnp.float32
        )
        _orog_geo_p = jnp.asarray(
            _grid_p.to_nodal(_eq_p.orography)
            * _eq_p.physics_specs.gravity_acceleration,
            dtype=jnp.float32,
        )
        _t_ref_p = jnp.asarray(_eq_p.reference_temperature, dtype=jnp.float32)[
            :, None, None
        ]
        _r_dry_p = np.float32(_eq_p.physics_specs.R)
        _rv_m1_p = np.float32(
            _eq_p.physics_specs.R_vapor / _eq_p.physics_specs.R - 1.0
        )
        _q_scale_p = np.float32(
            _eq_p.physics_specs.dimensionalize(1.0, _d_units.dimensionless).m
        )
        _inv_p0_p = np.float32(
            1.0 / _eq_p.physics_specs.nondimensionalize(_P0_PA * _d_units.pascal)
        )
        _omega_scale_p = np.float32(
            model.dycore._physics_specs.dimensionalize(
                1.0, _d_units.pascal / _d_units.second
            ).m
        )
        _lev_p = _eq_p.nondim_levels
        _a_bnd_p = jnp.asarray(_lev_p.a_boundaries, dtype=jnp.float32)[
            :, None, None
        ]
        _b_bnd_p = jnp.asarray(_lev_p.b_boundaries, dtype=jnp.float32)[
            :, None, None
        ]
        _b_full_p = 0.5 * (_b_bnd_p[:-1] + _b_bnd_p[1:])
        _db_lvl_p = jnp.asarray(_lev_p.sigma_thickness, dtype=jnp.float32)[
            :, None, None
        ]
        _n_cond_p = len(cond_names)

        @jax.jit
        def project_notr_jit(x_modal, raw_coupled_col):
            u_cos_c, v_cos_c = _sh.get_cos_lat_vector(
                x_modal.vorticity, x_modal.divergence, _grid_p, clip=True
            )
            if _want_omega_p:
                u_cos_u, v_cos_u = _sh.get_cos_lat_vector(
                    x_modal.vorticity, x_modal.divergence, _grid_p, clip=False
                )
                grad_lps_m = _grid_p.cos_lat_grad(
                    x_modal.log_surface_pressure, clip=False
                )
                n_all = _sht_inv_p(
                    jnp.concatenate(
                        [
                            x_modal.divergence,
                            x_modal.temperature_variation,
                            u_cos_c,
                            v_cos_c,
                            u_cos_u,
                            v_cos_u,
                            x_modal.log_surface_pressure,
                            grad_lps_m[0],
                            grad_lps_m[1],
                        ],
                        axis=0,
                    )
                )
                n3 = n_all[: 6 * nlev].reshape(6, nlev, nlon, nlat)
                n2 = n_all[6 * nlev :]
                div_n, t_var_n = n3[0], n3[1]
                u_n = n3[2] * _inv_cos_p
                v_n = n3[3] * _inv_cos_p
                u_cos_raw_n, v_cos_raw_n = n3[4], n3[5]
                sp = jnp.exp(n2[0:1])
            else:
                n_all = _sht_inv_p(
                    jnp.concatenate(
                        [
                            x_modal.temperature_variation,
                            u_cos_c,
                            v_cos_c,
                            x_modal.log_surface_pressure,
                        ],
                        axis=0,
                    )
                )
                n3 = n_all[: 3 * nlev].reshape(3, nlev, nlon, nlat)
                t_var_n = n3[0]
                u_n = n3[1] * _inv_cos_p
                v_n = n3[2] * _inv_cos_p
                sp = jnp.exp(n_all[3 * nlev :])

            q_raw = raw_coupled_col[0].reshape(nlev, nlon, nlat)
            if _n_cond_p > 0:
                cld_tot = raw_coupled_col[1].reshape(nlev, nlon, nlat)
                for pos in range(1, _n_cond_p):
                    cld_tot = cld_tot + raw_coupled_col[1 + pos].reshape(
                        nlev, nlon, nlat
                    )
            else:
                cld_tot = 0.0

            p_half = _a_bnd_p + _b_bnd_p * sp
            dp = p_half[1:] - p_half[:-1]
            p_lo = jnp.maximum(p_half[:-1], 1e-6 * sp)
            p_hi = jnp.maximum(p_half[1:], 1e-6 * sp)
            log_p_rat = jnp.log(p_hi / p_lo)
            alpha_k = 1.0 - (p_half[:-1] / dp) * log_p_rat

            full_t = t_var_n + _t_ref_p
            tv = full_t * (1.0 + _rv_m1_p * q_raw - cld_tot)
            wt_tv = tv * log_p_rat
            phi = _orog_geo_p + _r_dry_p * (
                jnp.einsum("ij,jxy->ixy", _triu_exc_p, wt_tv) + alpha_k * tv
            )
            nsp = jnp.squeeze(sp, axis=0) * _inv_p0_p
            q_pos = jnp.maximum(q_raw * _q_scale_p, 0.0)
            pstate_notr = PhysicsState(
                u_wind=u_n,
                v_wind=v_n,
                temperature=full_t,
                specific_humidity=q_pos,
                geopotential=phi,
                normalized_surface_pressure=nsp,
                tracers={},
            )
            if _want_omega_p:
                udg = (
                    u_cos_raw_n * n2[1:2] + v_cos_raw_n * n2[2:3]
                ) * _sec2_p
                div_v_dp = dp * div_n + _db_lvl_p * sp * udg
                sum_d = jnp.sum(div_v_dp, axis=0, keepdims=True)
                cum_d = jnp.einsum("ij,jxy->ixy", _tril_inc_p, div_v_dp)
                m_flux = (
                    -jnp.pad(cum_d, ((1, 0), (0, 0), (0, 0)))
                    + _b_bnd_p * sum_d
                )
                omega = (
                    _b_full_p * sp * udg
                    - _b_full_p * sum_d
                    + 0.5 * (m_flux[:-1] + m_flux[1:])
                ) * _omega_scale_p
                extra = {"omega": omega}
            else:
                extra = {}
            z_col = jnp.zeros((nlev, ncols), dtype=full_t.dtype)
            return pstate_notr, extra, z_col
    else:

        @jax.jit
        def project_notr_jit(x_modal, raw_coupled_col):
            coupled_proj = {
                "specific_humidity": raw_coupled_col[0].reshape(
                    nlev, nlon, nlat
                ),
                **{
                    nm: raw_coupled_col[1 + pos].reshape(nlev, nlon, nlat)
                    for pos, nm in enumerate(cond_names)
                },
            }
            x_proj = x_modal.replace(tracers=coupled_proj)
            pstate_raw = dynamics_state_to_physics_state(
                x_proj,
                model.dycore._primitive,
                tracer_specs=model.dycore.tracer_specs,
                nodal_tracers=model.dycore._nodal_tracers,
            )
            pstate_raw = model.dycore.coords.with_physics_sharding(pstate_raw)
            extra = (
                model.dycore.physics_fields(x_proj, pstate_raw)
                if has_dycore_fields
                else {}
            )
            pstate_notr = pstate_raw.copy(
                specific_humidity=jnp.maximum(
                    pstate_raw.specific_humidity, 0.0
                ),
                tracers={},
            )
            z_col = jnp.zeros(
                (nlev, ncols), dtype=pstate_notr.temperature.dtype
            )
            return pstate_notr, extra, z_col

    unpack_sync_cache: dict[tuple[int, ...], Any] = {}

    def get_unpack_sync_fn(sync_tr_indices: tuple[int, ...]):
        fn = unpack_sync_cache.get(sync_tr_indices)
        if fn is not None:
            return fn
        pos_map = {tr_i: pos for pos, tr_i in enumerate(sync_tr_indices)}
        nn_pos = tuple(pos_map[i] for i in nonneg_tr_indices)
        n_sync = len(sync_tr_indices)

        @jax.jit
        def _unpack(sync_tr_col):
            sync_cols = tuple(sync_tr_col[k] for k in range(n_sync))
            nn_3d = tuple(
                sync_tr_col[pos].reshape(nlev, nlon, nlat) for pos in nn_pos
            )
            return sync_cols, nn_3d

        unpack_sync_cache[sync_tr_indices] = _unpack
        return _unpack

    frame_mlx_cache: dict[tuple[int, OutputSelection, bool], Any] = {}

    def get_mlx_frame_fns(
        inner_steps: int,
        output_selection: OutputSelection,
        output_averages: bool,
    ):
        fkey = (inner_steps, output_selection, output_averages)
        cached = frame_mlx_cache.get(fkey)
        if cached is not None:
            return cached
        selection = None if output_selection.is_default else output_selection

        @jax.jit
        def init_notr_sum(pstate_notr):
            return (
                jnp.zeros_like(pstate_notr.u_wind),
                jnp.zeros_like(pstate_notr.v_wind),
                jnp.zeros_like(pstate_notr.temperature),
                jnp.zeros_like(pstate_notr.geopotential),
                jnp.zeros_like(pstate_notr.normalized_surface_pressure),
            )

        @jax.jit
        def accum_notr_step(s_tup, pstate_notr):
            return (
                s_tup[0] + pstate_notr.u_wind,
                s_tup[1] + pstate_notr.v_wind,
                s_tup[2] + pstate_notr.temperature,
                s_tup[3] + pstate_notr.geopotential,
                s_tup[4] + pstate_notr.normalized_surface_pressure,
            )

        inv_n = 1.0 / float(inner_steps)

        @jax.jit
        def _finalize_dyn_jit(s_tup, avg_tr_col):
            full_avg = PhysicsState(
                u_wind=s_tup[0] * inv_n,
                v_wind=s_tup[1] * inv_n,
                temperature=s_tup[2] * inv_n,
                specific_humidity=avg_tr_col[0].reshape(nlev, nlon, nlat),
                geopotential=s_tup[3] * inv_n,
                normalized_surface_pressure=s_tup[4] * inv_n,
                tracers={
                    tracer_keys[i]: avg_tr_col[i + 1].reshape(nlev, nlon, nlat)
                    for i in range(n_tr)
                },
            )
            return (
                select_dynamics(full_avg, selection)
                if selection is not None
                else full_avg
            )

        def finalize_avg_mlx(
            s_tup, avg_tr_col, avg_diag, extra_start, extra_end
        ):
            avg_dyn = _finalize_dyn_jit(s_tup, avg_tr_col)
            if isinstance(avg_diag, dict):
                updates = {}
                for name in model._STATE_DIAGNOSED_OUTPUTS:
                    if name in extra_end and name in avg_diag:
                        updates[name] = avg_diag[name] + (
                            (extra_end[name] - extra_start[name]) * inv_n
                        ).reshape(avg_diag[name].shape).astype(
                            avg_diag[name].dtype
                        )
                if updates:
                    avg_diag = {**avg_diag, **updates}
            return avg_dyn, avg_diag

        @jax.jit
        def build_snap_pstate(pstate_notr, state_tr_col):
            return pstate_notr.copy(
                tracers={
                    tracer_keys[i]: state_tr_col[i].reshape(nlev, nlon, nlat)
                    for i in range(n_tr)
                },
            )

        res = (init_notr_sum, accum_notr_step, finalize_avg_mlx, build_snap_pstate)
        frame_mlx_cache[fkey] = res
        return res

    bundle = {
        "mx": mx,
        "sl_metal": _sl_metal,
        "dycore_bundle": dycore_bundle,
        "nlev": nlev,
        "nlon": nlon,
        "nlat": nlat,
        "ncols": ncols,
        "n_tr": n_tr,
        "n_nodal": n_nodal,
        "tracer_keys": tracer_keys,
        "tr_idx_map": tr_idx_map,
        "nonneg_tr_indices": nonneg_tr_indices,
        "nonneg_tr_names": nonneg_tr_names,
        "capped_canon_indices": capped_canon_indices,
        "nonneg_canon_mask": nonneg_canon_mask,
        "has_mcp": has_mcp,
        "raw_coupled_canon_indices": raw_coupled_canon_indices,
        "sync_x0_names": sync_x0_names,
        "sync_x0_canon_indices": sync_x0_canon_indices,
        "coupled_pos_in_x0": coupled_pos_in_x0,
        "has_post_anchor": has_post_anchor,
        "need_jax_post_slot": need_jax_post_slot,
        "base_sync_tr_set": base_sync_tr_set,
        "dt_float": dt_float,
        "surgical_verifier": surgical_verifier,
        "pack_init_tracers_jit": pack_init_tracers_jit,
        "unpack_final_tracers_jit": unpack_final_tracers_jit,
        "build_post_slot_jit": build_post_slot_jit,
        "unpack_coupled_x0_jit": unpack_coupled_x0_jit,
        "project_notr_jit": project_notr_jit,
        "get_unpack_sync_fn": get_unpack_sync_fn,
        "get_mlx_frame_fns": get_mlx_frame_fns,
    }
    per_model[tracer_keys] = bundle
    return bundle


def run_from_state_mps(
    model: Any,
    initial_state: Any,
    initial_physics_state: Any,
    initial_time: jdt.Datetime,
    initial_step: Any,
    forcing: ForcingData,
    save_interval=10.0,
    total_time=120.0,
    output_averages: bool = False,
    observer_xs=(),
    snapshot_stride: int = 0,
    snapshot_fields: tuple[str, ...] = (),
    output_selection: OutputSelection = OutputSelection(),
):
    """Execute ``Model._run_from_state`` via staged Metal calls on MPS."""
    from jcm.model import (
        _compile_signature,
        _datetime_pair,
        _first_compiled_params,
    )

    _ensure_mlx_cache_limit()
    dt_seconds = int(model.dt_si.m)
    save_seconds = parse_duration_seconds(save_interval)
    total_seconds = parse_duration_seconds(total_time)
    if save_seconds % dt_seconds:
        raise ValueError(
            f"save_interval ({save_seconds} s) must be exactly divisible "
            f"by the model timestep ({dt_seconds} s)."
        )
    if total_seconds % save_seconds:
        raise ValueError(
            f"total_time ({total_seconds} s) must be exactly divisible "
            f"by save_interval ({save_seconds} s)."
        )
    inner_steps = save_seconds // dt_seconds
    outer_steps = total_seconds // save_seconds

    have_snapshots = snapshot_stride > 0 and len(snapshot_fields) > 0
    if have_snapshots:
        if not output_averages:
            raise ValueError(
                "snapshot_fields need output_averages=True; the snapshot "
                "path is already instantaneous at save_interval."
            )
        if inner_steps % snapshot_stride:
            raise ValueError(
                f"snapshot stride {snapshot_stride} must divide the "
                f"{inner_steps} inner steps per save interval."
            )
        empty_diagnostics = _get_empty_diagnostics(model)
        for name in snapshot_fields:
            tmpl = _resolve_snap(empty_diagnostics, name)
            if tmpl.ndim not in (1, 2):
                raise ValueError(
                    f"snapshot field {name!r} has shape {tmpl.shape}; only "
                    "2-D horizontal fields are snapshot-able — 3-D fields "
                    "at 3-hourly cadence belong in a dedicated run."
                )

    work_dtype = jnp.zeros(()).dtype
    have_observers = bool(model.observers)
    observe_step_jit = None
    if have_observers:
        observers = model.observers

        @jax.jit
        def observe_step_jit(ps_next, obs_x_step):
            return tuple(
                obs.sample(ps_next, ox)
                for obs, ox in zip(observers, obs_x_step)
            )

    project_state_fn, finalize_step_fn = _get_model_bridges(
        model
    )
    forcing_selector = _get_cached_forcing_selector(
        forcing, dt_seconds, work_dtype
    )
    (
        init_accum_fn,
        accum_dyn_step_fn,
        finalize_frame_avg_fn,
        avg_or_snap_aux,
        stack_frames_fn,
    ) = _get_frame_fns(
        model,
        initial_state,
        initial_physics_state,
        output_averages,
        inner_steps,
        output_selection,
    )

    x = initial_state
    ps = initial_physics_state
    clock = initial_time
    days_host = int(np.asarray(clock.delta.days))
    seconds_host = int(np.asarray(clock.delta.seconds))
    step_count = jnp.asarray(initial_step, dtype=jnp.int32)

    pred_frames = []
    midpoint_frames = []
    bounds_frames = []
    obs_list = [] if have_observers else None
    snap_dict_lists: dict[str, list] = (
        {nm: [] for nm in snapshot_fields} if have_snapshots else {}
    )

    # Ids of the placeholder leaves whose real values the MLX loop accumulates
    # itself; the eager loop below has none, but passes the set all the same.
    mlx_ph_ids: frozenset[int] = frozenset()
    mlx_loop = _get_mlx_cross_step_bundle(model, x)
    if mlx_loop is not None:
        mx = mlx_loop["mx"]
        sl_metal = mlx_loop["sl_metal"]
        dy_b = mlx_loop["dycore_bundle"]
        nlev = mlx_loop["nlev"]
        nlon = mlx_loop["nlon"]
        nlat = mlx_loop["nlat"]
        ncols = mlx_loop["ncols"]
        n_tr = mlx_loop["n_tr"]
        n_nodal = mlx_loop["n_nodal"]
        tracer_keys = mlx_loop["tracer_keys"]
        tr_idx_map = mlx_loop["tr_idx_map"]
        nonneg_tr_indices = mlx_loop["nonneg_tr_indices"]
        nonneg_tr_names = mlx_loop["nonneg_tr_names"]
        capped_canon_indices = mlx_loop["capped_canon_indices"]
        nonneg_canon_mask = mlx_loop["nonneg_canon_mask"]
        has_mcp = mlx_loop["has_mcp"]
        raw_coupled_canon_indices = mlx_loop["raw_coupled_canon_indices"]
        sync_x0_canon_indices = mlx_loop["sync_x0_canon_indices"]
        coupled_pos_in_x0 = mlx_loop["coupled_pos_in_x0"]
        has_post_anchor = mlx_loop["has_post_anchor"]
        base_sync_tr_set = mlx_loop["base_sync_tr_set"]
        dt_float = mlx_loop["dt_float"]
        surgical_verifier = mlx_loop["surgical_verifier"]
        project_notr_jit = mlx_loop["project_notr_jit"]
        get_unpack_sync_fn = mlx_loop["get_unpack_sync_fn"]
        build_post_slot_jit = mlx_loop["build_post_slot_jit"]
        (
            init_notr_sum_fn,
            accum_notr_step_fn,
            finalize_avg_mlx_fn,
            build_snap_pstate_fn,
        ) = mlx_loop["get_mlx_frame_fns"](
            inner_steps, output_selection, output_averages
        )
        mps_dev = jax.devices("mps")[0]

        def _resolve_sync_tr() -> tuple[int, ...]:
            needed_tr = get_needed_state_tr_indices(model.physics, tracer_keys)
            if needed_tr is None:
                return tuple(range(n_tr))
            return tuple(sorted(base_sync_tr_set | set(needed_tr)))

        def _build_state_tr_tup(
            sync_tr_idx: tuple[int, ...],
            sync_cols: tuple[jax.Array, ...],
            z_col: jax.Array,
        ) -> tuple[jax.Array, ...]:
            arrs = [z_col] * n_tr
            for pos, tr_i in enumerate(sync_tr_idx):
                arrs[tr_i] = sync_cols[pos]
            return tuple(arrs)

        x_modal = x.replace(tracers={})
        x_raw_init_j = mlx_loop["pack_init_tracers_jit"](x)
        dp_init_j = (
            dy_b["column_weight_fn"](x_modal) if has_mcp else None
        )
        x_raw_mx = mx.from_dlpack(np.array(x_raw_init_j, copy=False))
        del x_raw_init_j

        sync_tr_idx = _resolve_sync_tr()
        state_tr_mx, raw_coupled_mx, sync_tr_mx = sl_metal.init_clean_nodal_mlx(
            x_raw_mx,
            dp_init_j,
            nonneg_canon_mask=nonneg_canon_mask,
            has_mcp=has_mcp,
            raw_coupled_canon_indices=raw_coupled_canon_indices,
            sync_tr_indices=sync_tr_idx,
        )
        eval_init = [x_raw_mx, state_tr_mx, raw_coupled_mx]
        if sync_tr_mx is not None:
            eval_init.append(sync_tr_mx)
        mx.eval(*eval_init)

        raw_coupled_j = jax.device_put(
            np.array(raw_coupled_mx, copy=False), mps_dev
        )
        pstate_notr, extra, z_col = project_notr_jit(x_modal, raw_coupled_j)
        if sync_tr_mx is not None:
            sync_tr_j = jax.device_put(
                np.array(sync_tr_mx, copy=False), mps_dev
            )
            sync_cols, nn_3d_tup = get_unpack_sync_fn(sync_tr_idx)(sync_tr_j)
        else:
            sync_cols, nn_3d_tup = (), ()
        state_tr_tup = _build_state_tr_tup(sync_tr_idx, sync_cols, z_col)

        use_mlx_out3d_defer = (
            output_averages and not have_snapshots and not have_observers
        )
        mlx_out3d_placeholders: dict[str, Any] | None = None
        if use_mlx_out3d_defer:
            from jcm.physics.clouds.lohmann_2m.types import (
                HeterogeneousFreezingAerosol,
            )

            ph_3d = jnp.zeros_like(z_col)
            ph_1d = jnp.zeros_like(z_col[0])
            mlx_ph_ids = frozenset({id(ph_3d), id(ph_1d)})
            mlx_out3d_placeholders = {
                "cld_3d": ph_3d,
                "cld_1d": ph_1d,
                "freezing_aerosol": HeterogeneousFreezingAerosol(
                    *(ph_3d for _ in range(8))
                ),
                "cirrus_aerosol_number": ph_3d,
            }

        global_step_idx = 0
        prev_conv_raw_mx = None
        prev_kh_mx = None
        prev_tke_thv_mx = None
        prev_x0_sync_mx = None
        prev_post_temp_mx = None
        prev_post_valid = False
        sync_x0_names = mlx_loop["sync_x0_names"]
        x0_pos_map = {nm: i for i, nm in enumerate(sync_x0_names)}
        unpack_coupled_x0_jit = mlx_loop["unpack_coupled_x0_jit"]
        coupled_only_contiguous = coupled_pos_in_x0 == tuple(
            range(len(coupled_pos_in_x0))
        )
        need_jax_post_slot = mlx_loop["need_jax_post_slot"] or (
            not use_mlx_out3d_defer
        )
        rad_step_host: int | None = None
        if isinstance(ps, dict):
            rad_init = ps.get("radiation")
            if rad_init is not None and hasattr(rad_init, "step"):
                rs_v = rad_init.step
                rad_step_host = (
                    int(rs_v)
                    if isinstance(rs_v, (int, np.integer))
                    else int(np.asarray(rs_v).reshape(-1)[0])
                )
            vd_init = ps.get("vertical_diffusion")
            if vd_init is not None:
                prev_tke_thv_mx = mx.stack(
                    [
                        mx.array(
                            np.array(vd_init.tke, copy=False)
                            .reshape(nlev, ncols)
                            .astype(np.float32, copy=False)
                        ),
                        mx.array(
                            np.array(vd_init.thv_variance, copy=False)
                            .reshape(nlev, ncols)
                            .astype(np.float32, copy=False)
                        ),
                    ],
                    axis=0,
                )
                prev_kh_mx = mx.array(
                    np.array(vd_init.kh, copy=False)
                    .reshape(nlev, ncols)
                    .astype(np.float32, copy=False)
                )
                mx.eval(prev_tke_thv_mx, prev_kh_mx)
            if has_post_anchor and POST_PHYSICS_STATE_KEY in ps:
                pps_init = ps[POST_PHYSICS_STATE_KEY]
                pps_v = pps_init["valid"]
                pps_valid_f = (
                    float(pps_v)
                    if isinstance(pps_v, (bool, int, float, np.number, np.bool_))
                    else float(np.asarray(pps_v))
                )
                if pps_valid_f > 0.5:
                    prev_post_valid = True
                    prev_post_temp_mx = mx.array(
                        np.array(pps_init["temperature"], copy=False)
                        .reshape(nlev, ncols)
                        .astype(np.float32, copy=False)
                    )
                    if sync_x0_names:
                        s_rows = [
                            mx.array(
                                np.array(
                                    pps_init["specific_humidity"]
                                    if nm == "specific_humidity"
                                    else pps_init["tracers"][nm],
                                    copy=False,
                                )
                                .reshape(nlev, ncols)
                                .astype(np.float32, copy=False)
                            )
                            for nm in sync_x0_names
                        ]
                        prev_x0_sync_mx = mx.stack(s_rows, axis=0)
                        mx.eval(prev_post_temp_mx, prev_x0_sync_mx)
                    else:
                        mx.eval(prev_post_temp_mx)

        post_slot_stub = None
        if has_post_anchor and not need_jax_post_slot:
            slot_names_stub = model.physics._slot_names()
            post_slot_stub = {
                "temperature": z_col,
                "specific_humidity": z_col,
                "tracers": {
                    nm: z_col
                    for nm in slot_names_stub
                    if nm not in ("temperature", "specific_humidity")
                },
                "valid": jnp.ones((), dtype=z_col.dtype),
            }

        for outer_idx in range(outer_steps):
            interval_start = clock
            extra_start = extra
            diag_acc = None
            x_sum_notr = None
            x_tr_sum_mx = None
            mlx_out3d_accum: dict[str, Any] | None = (
                {} if use_mlx_out3d_defer else None
            )
            if output_averages:
                x_sum_notr = init_notr_sum_fn(pstate_notr)
                x_tr_sum_mx = mx.zeros((n_nodal, nlev, ncols), dtype=mx.float32)
                mx.eval(x_tr_sum_mx)
                prune_excluded_fn, select_physics_fn = avg_or_snap_aux
                diag_acc = _MpsDiagAccumulator(
                    prune_excluded_fn,
                    select_physics_fn,
                    inner_steps,
                    placeholder_ids=mlx_ph_ids,
                )

            for i_inner in range(inner_steps):
                solar_host = _solar_host_from_clock(days_host, seconds_host)
                forcing_now, clock_next, step_next = forcing_selector.step(
                    clock, step_count, days_host, seconds_host
                )
                days_host, seconds_host = divmod(
                    days_host * SECONDS_PER_DAY + seconds_host + dt_seconds,
                    SECONDS_PER_DAY,
                )
                ps_in = (
                    {**ps, "_dycore_fields": extra}
                    if model._dycore_field_names
                    else ps
                )
                is_final_step = (
                    outer_idx == outer_steps - 1 and i_inner == inner_steps - 1
                )
                mlx_bridge = {
                    "tracer_keys": tracer_keys,
                    "tr_idx_map": tr_idx_map,
                    "state_tr_mx": state_tr_mx,
                    "state_tr_tup": state_tr_tup,
                    "nonneg_tr_indices": nonneg_tr_indices,
                    "prev_conv_raw_mx": prev_conv_raw_mx,
                    "prev_kh_mx": prev_kh_mx,
                    "prev_tke_thv_mx": prev_tke_thv_mx,
                    "prev_x0_sync_mx": prev_x0_sync_mx,
                    "prev_post_temp_mx": prev_post_temp_mx,
                    "prev_post_valid": prev_post_valid,
                    "x0_pos_map": x0_pos_map,
                    "rad_step_int": rad_step_host,
                    "solar_host": solar_host,
                    "materialize_final_carry": is_final_step,
                }
                if rad_step_host is not None:
                    rad_step_host += 1
                if mlx_out3d_accum is not None:
                    mlx_bridge["mlx_out3d_accum"] = mlx_out3d_accum
                    mlx_bridge["mlx_out3d_placeholders"] = (
                        mlx_out3d_placeholders
                    )
                tend_partial, acc_tr_mx, raw_carry = (
                    compute_tendencies_columns_mps(
                        model.physics,
                        pstate_notr,
                        forcing_now,
                        model.terrain,
                        ps_in,
                        mlx_bridge=mlx_bridge,
                    )
                )
                prev_conv_raw_mx = mlx_bridge.get("next_conv_raw_mx")
                prev_kh_mx = mlx_bridge.get("next_kh_mx")
                prev_tke_thv_mx = mlx_bridge.get(
                    "next_tke_thv_mx", prev_tke_thv_mx
                )
                pstate_verify = pstate_notr.copy(
                    tracers={
                        nonneg_tr_names[i]: nn_3d_tup[i]
                        for i in range(len(nonneg_tr_names))
                    }
                )
                app_tend, ps_next, _, capped_water_col = surgical_verifier(
                    pstate_verify, tend_partial, raw_carry
                )
                capped_water_mx = mx.from_dlpack(
                    np.array(capped_water_col, copy=False)
                )
                x0_s2_mx, x0_sync_mx = sl_metal.advance_x0_nodal_mlx(
                    x_raw_mx,
                    acc_tr_mx,
                    capped_water_mx,
                    dt_f=dt_float,
                    capped_canon_indices=capped_canon_indices,
                    canon_to_stage2_perm=dy_b["canon_to_stage2_perm"],
                    sync_x0_canon_indices=sync_x0_canon_indices,
                    nlev=nlev,
                    nlon=nlon,
                    nlat=nlat,
                )
                del acc_tr_mx, capped_water_mx
                want_full_sync_j = has_post_anchor and (
                    is_final_step or need_jax_post_slot
                )
                if x0_sync_mx is not None:
                    if (
                        not want_full_sync_j
                        and coupled_only_contiguous
                        and len(coupled_pos_in_x0) > 0
                    ):
                        coupled_sub_mx = x0_sync_mx[: len(coupled_pos_in_x0)]
                        mx.eval(x0_s2_mx, x0_sync_mx, coupled_sub_mx)
                        x0_sync_j = None
                        coupled_j = jax.device_put(
                            np.array(coupled_sub_mx, copy=False), mps_dev
                        )
                        coupled_x0_tup = unpack_coupled_x0_jit(coupled_j)
                    else:
                        mx.eval(x0_s2_mx, x0_sync_mx)
                        x0_sync_j = jax.device_put(
                            np.array(x0_sync_mx, copy=False), mps_dev
                        )
                        if coupled_only_contiguous and len(coupled_pos_in_x0) > 0:
                            coupled_x0_tup = unpack_coupled_x0_jit(x0_sync_j)
                        else:
                            coupled_x0_tup = tuple(
                                x0_sync_j[pos] for pos in coupled_pos_in_x0
                            )
                else:
                    mx.eval(x0_s2_mx)
                    x0_sync_j = None
                    coupled_x0_tup = ()

                (
                    next_m,
                    w_new,
                    dp_new,
                    combined_mx,
                    glob_tar_mx,
                    post_temp_col,
                ) = dy_b["step_mlx"](
                    x_modal,
                    app_tend.u_wind,
                    app_tend.v_wind,
                    app_tend.temperature,
                    x0_s2_mx,
                    coupled_x0_tup,
                    want_post_temp=has_post_anchor,
                )
                del x0_s2_mx
                if has_post_anchor:
                    prev_post_valid = True
                    prev_post_temp_mx = mx.from_dlpack(
                        np.array(post_temp_col, copy=False)
                    )
                    if x0_sync_mx is not None and sync_x0_names:
                        prev_x0_sync_mx = x0_sync_mx.reshape(
                            len(sync_x0_names), nlev, ncols
                        )
                    if want_full_sync_j:
                        post_slot = build_post_slot_jit(
                            x0_sync_j, post_temp_col
                        )
                        ps_next = {**ps_next, POST_PHYSICS_STATE_KEY: post_slot}
                    else:
                        ps_next = {
                            **ps_next,
                            POST_PHYSICS_STATE_KEY: post_slot_stub,
                        }

                sync_tr_idx = _resolve_sync_tr()
                (
                    x_raw_mx,
                    state_tr_mx,
                    x_tr_sum_mx,
                    raw_coupled_mx,
                    sync_tr_mx,
                ) = sl_metal.finish_step_nodal_mlx(
                    combined_mx,
                    glob_tar_mx,
                    w_new,
                    dp_new,
                    n_dyn=dy_b["n_dyn"],
                    n_nolow=dy_b["n_nolow"],
                    canon_to_stage2_perm=dy_b["canon_to_stage2_perm"],
                    nonneg_canon_mask=nonneg_canon_mask,
                    has_mcp=has_mcp,
                    raw_coupled_canon_indices=raw_coupled_canon_indices,
                    sync_tr_indices=sync_tr_idx,
                    x_tr_sum_mx=x_tr_sum_mx if output_averages else None,
                )
                del combined_mx
                eval_end = [x_raw_mx, state_tr_mx, raw_coupled_mx]
                if x_tr_sum_mx is not None:
                    eval_end.append(x_tr_sum_mx)
                if sync_tr_mx is not None:
                    eval_end.append(sync_tr_mx)
                mx.eval(*eval_end)

                raw_coupled_j = jax.device_put(
                    np.array(raw_coupled_mx, copy=False), mps_dev
                )
                pstate_notr, extra, z_col = project_notr_jit(
                    next_m, raw_coupled_j
                )
                if sync_tr_mx is not None:
                    sync_tr_j = jax.device_put(
                        np.array(sync_tr_mx, copy=False), mps_dev
                    )
                    sync_cols, nn_3d_tup = get_unpack_sync_fn(sync_tr_idx)(
                        sync_tr_j
                    )
                else:
                    sync_cols, nn_3d_tup = (), ()
                state_tr_tup = _build_state_tr_tup(
                    sync_tr_idx, sync_cols, z_col
                )

                if output_averages:
                    x_sum_notr = accum_notr_step_fn(x_sum_notr, pstate_notr)
                    diag_acc.add(ps_next)
                    if (
                        have_snapshots
                        and ((i_inner + 1) % snapshot_stride) == 0
                    ):
                        for nm in snapshot_fields:
                            val = _resolve_snap(ps_next, nm)
                            snap_dict_lists[nm].append(
                                val.astype(
                                    jnp.result_type(val.dtype, jnp.float32)
                                )
                            )

                if have_observers:
                    obs_x_step = tree_map(
                        lambda a, idx=global_step_idx: a[idx], observer_xs
                    )
                    obs_list.append(observe_step_jit(ps_next, obs_x_step))

                x_modal = next_m
                ps = ps_next
                clock = clock_next
                step_count = step_next
                global_step_idx += 1

            if output_averages:
                avg_tr_mx = x_tr_sum_mx * np.float32(1.0 / float(inner_steps))
                mx.eval(avg_tr_mx)
                avg_tr_j = jax.device_put(
                    np.array(avg_tr_mx, copy=False), mps_dev
                )
                del avg_tr_mx, x_tr_sum_mx
                avg_diag_raw = diag_acc.finalize()
                avg_dyn, avg_diag = finalize_avg_mlx_fn(
                    x_sum_notr, avg_tr_j, avg_diag_raw, extra_start, extra
                )
                if mlx_out3d_accum:
                    avg_diag = _apply_mlx_out3d_accum(
                        avg_diag, mlx_out3d_accum, inner_steps, mps_dev
                    )
                pred_frames.append(
                    Predictions(dynamics=avg_dyn, physics=avg_diag, times=None)
                )
                midpoint_offset = inner_steps * dt_seconds // 2
                midpoint_days, midpoint_seconds = divmod(
                    midpoint_offset, SECONDS_PER_DAY
                )
                midpoint = interval_start + jdt.Timedelta(
                    days=jnp.int32(midpoint_days),
                    seconds=jnp.int32(midpoint_seconds),
                )
            else:
                mx.eval(state_tr_mx)
                state_tr_j = jax.device_put(
                    np.array(state_tr_mx, copy=False), mps_dev
                )
                pstate_snap = build_snap_pstate_fn(pstate_notr, state_tr_j)
                snap_dyn, snap_diag = avg_or_snap_aux(pstate_snap, ps, extra)
                pred_frames.append(
                    Predictions(
                        dynamics=snap_dyn, physics=snap_diag, times=None
                    )
                )
                midpoint = clock

            midpoint_frames.append(midpoint)
            bounds_frames.append(_datetime_pair(interval_start, clock))

        mx.eval(x_raw_mx)
        x_raw_final_j = jax.device_put(np.array(x_raw_mx, copy=False), mps_dev)
        x = mlx_loop["unpack_final_tracers_jit"](x_modal, x_raw_final_j)
        del x_raw_mx, state_tr_mx
    else:
        pstate_clamped, extra = project_state_fn(x)
        global_step_idx = 0
        prev_conv_raw_mx = None
        prev_kh_mx = None
        for outer_idx in range(outer_steps):
            interval_start = clock
            extra_start = extra
            diag_acc = None
            if output_averages:
                x_sum = init_accum_fn(pstate_clamped)
                prune_excluded_fn, select_physics_fn = avg_or_snap_aux
                diag_acc = _MpsDiagAccumulator(
                    prune_excluded_fn,
                    select_physics_fn,
                    inner_steps,
                    placeholder_ids=mlx_ph_ids,
                )

            for i_inner in range(inner_steps):
                forcing_now, clock_next, step_next = forcing_selector.step(
                    clock, step_count, days_host, seconds_host
                )
                days_host, seconds_host = divmod(
                    days_host * SECONDS_PER_DAY + seconds_host + dt_seconds,
                    SECONDS_PER_DAY,
                )
                ps_in = (
                    {**ps, "_dycore_fields": extra}
                    if model._dycore_field_names
                    else ps
                )
                raw_tend, raw_carry = model.physics.compute_tendencies(
                    pstate_clamped,
                    forcing_now,
                    model.terrain,
                    prev_physics_data=ps_in,
                )
                phys_tend, ps_next = finalize_step_fn(
                    x, pstate_clamped, raw_tend, raw_carry
                )
                x_next = model.dycore.step(x, phys_tend)
                pstate_next, extra_next = project_state_fn(x_next)

                if output_averages:
                    x_sum = accum_dyn_step_fn(x_sum, pstate_next)
                    diag_acc.add(ps_next)
                    if (
                        have_snapshots
                        and ((i_inner + 1) % snapshot_stride) == 0
                    ):
                        for nm in snapshot_fields:
                            val = _resolve_snap(ps_next, nm)
                            snap_dict_lists[nm].append(
                                val.astype(
                                    jnp.result_type(val.dtype, jnp.float32)
                                )
                            )

                if have_observers:
                    obs_x_step = tree_map(
                        lambda a, idx=global_step_idx: a[idx], observer_xs
                    )
                    obs_list.append(observe_step_jit(ps_next, obs_x_step))

                x = x_next
                ps = ps_next
                clock = clock_next
                step_count = step_next
                pstate_clamped = pstate_next
                extra = extra_next
                global_step_idx += 1

            if output_averages:
                avg_diag_raw = diag_acc.finalize()
                avg_dyn, avg_diag = finalize_frame_avg_fn(
                    x_sum, avg_diag_raw, extra_start, extra
                )
                pred_frames.append(
                    Predictions(dynamics=avg_dyn, physics=avg_diag, times=None)
                )
                midpoint_offset = inner_steps * dt_seconds // 2
                midpoint_days, midpoint_seconds = divmod(
                    midpoint_offset, SECONDS_PER_DAY
                )
                midpoint = interval_start + jdt.Timedelta(
                    days=jnp.int32(midpoint_days),
                    seconds=jnp.int32(midpoint_seconds),
                )
            else:
                snap_dyn, snap_diag = avg_or_snap_aux(
                    pstate_clamped, ps, extra
                )
                pred_frames.append(
                    Predictions(
                        dynamics=snap_dyn, physics=snap_diag, times=None
                    )
                )
                midpoint = clock

            midpoint_frames.append(midpoint)
            bounds_frames.append(_datetime_pair(interval_start, clock))

    predictions = stack_frames_fn(pred_frames, midpoint_frames, bounds_frames)
    observations = (
        tree_map(lambda *xs: jnp.stack(xs, axis=0), *obs_list)
        if have_observers
        else None
    )
    snapshots = (
        {
            nm: jnp.stack(vals, axis=0)
            for nm, vals in snap_dict_lists.items()
        }
        if have_snapshots
        else {}
    )

    if model._traced_params is None:
        try:
            model._traced_params = _first_compiled_params(
                model.physics, _compile_signature(model), record=True
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "provenance: trace-time parameter capture failed",
                exc_info=True,
            )
            model._traced_params = {}

    for _lf in reversed(jax.tree_util.tree_leaves(predictions)):
        if hasattr(_lf, "size") and getattr(_lf, "size", 0) > 0 and hasattr(_lf, "dtype"):
            _ = np.asarray(_lf.reshape(-1)[:1])
            break

    return (x, ps, clock, step_count, predictions, observations, snapshots)
