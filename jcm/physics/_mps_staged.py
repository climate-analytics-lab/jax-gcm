"""Staged Apple Silicon Metal execution for column-vectorized ComposablePhysics.

Partitions a term list into fused ``@jax.jit`` pure-JAX blocks interleaved with
concrete Metal-accelerated terms, holding step-start tracers and accumulated
tracer tendencies in MLX GPU memory across Metal aerosol/transport stages
(eliminating repeated 33-tracer ``jnp.stack``/unpack kernels and JAX<->MLX
transfers) while syncing only the minimal tracer subset read or modified by
intervening pure-JAX blocks via ``Jaxpr`` dataflow analysis. Traced calls
(``jax.jit``, ``jax.grad``, ``jax.vmap``, ``jax.eval_shape``) bypass this module
and execute the standard pure-JAX loop.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from jcm.forcing import ForcingData
from jcm.physics.budget_gauge import CARRY_KEY as _BUDGET_CARRY_KEY, gauge_aerosol_budget
from jcm.physics_interface import (
    POST_PHYSICS_STATE_KEY,
    _NON_NEGATIVE_TRACERS,
    PhysicsState,
    PhysicsTendency,
)
from jcm.terrain import TerrainData

try:
    import mlx.core as mx

    _MLX_AVAILABLE = bool(mx.metal.is_available())
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]
    _MLX_AVAILABLE = False

MPS_METAL_TERM_NAMES: frozenset[str] = frozenset({
    "aerosol_carry_seeder",
    "reset_emission_fluxes",
    "jam_seasalt_emissions",
    "jam_dms_emissions",
    "jam_dust_emissions",
    "jam_anthropogenic_emissions",
    "jam_volcanic_emissions",
    "tracer_vertical_diffusion",
    "convective_tracer_transport",
    "jam_prescribed_oxidants",
    "jam_sulfur_gas_chemistry",
    "jam_m7_jax_microphysics",
    "jam_optics",
    "ham_activation",
    "jam_ice_nucleation",
    "jam_sedimentation",
    "jam_dry_deposition",
    "rrtmgp_radiation",
    "tte_tke_vertical_diffusion",
    "tiedtke_convection",
    "lohmann_2m_microphysics",
    "jam_aqueous_sulfur",
    "jam_wet_deposition",
    "hines_gwd",
    "lott_miller_sso",
})

_DEFERRED_EMISSION_TERMS: frozenset[str] = frozenset({
    "reset_emission_fluxes",
    "jam_seasalt_emissions",
    "jam_dms_emissions",
    "jam_dust_emissions",
    "jam_anthropogenic_emissions",
    "jam_volcanic_emissions",
})

_NO_TENDENCY_RUN_TERMS: frozenset[str] = frozenset({
    "jam_prescribed_oxidants",
    "rrtmgp_radiation",
    "tiedtke_convection",
    "hines_gwd",
    "lott_miller_sso",
})

_SUBSET_TENDENCY_RUN_TERMS: dict[str, tuple[str, ...]] = {
    "tte_tke_vertical_diffusion": ("qc", "qi"),
    "lohmann_2m_microphysics": ("qc", "qi", "qnc", "qni"),
}

_ENTRY_CACHE: dict[tuple, Any] = {}
_BLOCK_CACHE: dict[tuple, tuple[Any, tuple[int, ...], tuple[int, ...]]] = {}
_BLOCK_STATE_READS: dict[tuple, tuple[int, ...]] = {}
_EXIT_CACHE: dict[tuple, Any] = {}
_PLAN_CACHE: dict[tuple, list] = {}
_PHYSICS_META_CACHE: dict[tuple, tuple] = {}
_SPLIT_TERMS_CACHE: dict[tuple, tuple] = {}
_MLX_KERN_CACHE: dict[tuple, Any] = {}
_BUDGET_SPEC_CACHE: dict[tuple[str, ...], tuple[tuple[str, ...], tuple[tuple[int, ...], ...]]] = {}
_BUDGET_FINISH_CACHE: dict[tuple[tuple[str, ...], bool], Any] = {}

_EXTRA_METAL_PREP_TRACERS: frozenset[str] = _NON_NEGATIVE_TRACERS | frozenset({
    "n2o_vmr",
    "cfc11_vmr",
    "cfc12_vmr",
    "o2_vmr",
})

_MLX_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def has_any_tracer(tree: Any) -> bool:
    """Return True if any leaf of ``tree`` is a JAX Tracer."""
    return any(
        isinstance(leaf, jax.core.Tracer)
        for leaf in jax.tree_util.tree_leaves(tree)
    )


def has_mps_metal_terms(physics: Any) -> bool:
    """Return True when ``physics`` is a column-vectorized composition with Metal terms."""
    if not getattr(physics, "vectorize_columns", False):
        return False
    if getattr(physics, "_column_state_sharding", None) is not None:
        return False
    return any(
        getattr(t, "name", "") in MPS_METAL_TERM_NAMES
        for t in getattr(physics, "terms", ())
    )


def can_use_mps_staged(
    physics: Any,
    state: PhysicsState,
    forcing: ForcingData,
    terrain: TerrainData,
    prev_physics_data: Any,
) -> bool:
    """Return True when concrete float32 MPS staged execution is applicable."""
    if (
        not _MLX_AVAILABLE
        or jax.default_backend() != "mps"
        or not has_mps_metal_terms(physics)
        or isinstance(state.temperature, jax.core.Tracer)
        or getattr(getattr(state.temperature, "device", None), "platform", None) != "mps"
        or state.temperature.dtype != jnp.float32
        or state.temperature.ndim != 3
    ):
        return False
    param_state = nnx.state(physics, nnx.Param)
    return not has_any_tracer(
        (state, forcing, terrain, prev_physics_data, param_state)
    )


def jax_to_mx(arr_j: Any) -> Any:
    """Zero-copy wrap a contiguous Unified-Memory ``jax.Array`` into MLX via DLPack."""
    a = np.array(arr_j, copy=False)
    if a.flags.c_contiguous and a.dtype in (np.float32, np.int32, np.uint8):
        return mx.from_dlpack(a)
    return mx.array(a)


def get_col_diag_mlx(
    mlx_ctx: dict[str, Any], dyn_diag: dict[str, Any], key: str
) -> Any:
    """Return cached MLX view of per-step column diagnostic ``dyn_diag[key]``."""
    cache = mlx_ctx.setdefault("_col_diag_mx", {})
    arr_j = dyn_diag[key]
    cached = cache.get(key)
    if cached is not None and cached[0] is arr_j:
        return cached[1]
    arr_mx = jax_to_mx(arr_j)
    cache[key] = (arr_j, arr_mx)
    return arr_mx


def gather_working_tracers_mlx(
    state_tr_mx: Any,
    acc_tr_mx: Any,
    idx_tuple: tuple[int, ...],
    dt_f: float,
    *,
    floor_zero: bool = True,
) -> Any:
    """Build ``(len(idx_tuple), nlev, ncols)`` working tracer stack in MLX."""
    _, nlev, ncols = state_tr_mx.shape
    ncell = nlev * ncols
    k_len = len(idx_tuple)
    key = ("gather_work_v2", idx_tuple, floor_zero)
    kern = _MLX_KERN_CACHE.get(key)
    if kern is None:
        idx_c = "{" + ", ".join(str(i) for i in idx_tuple) + "}"
        expr = "max(v, 0.0f)" if floor_zero else "v"
        hdr = _MLX_HEADER + f"constant int IDX_MAP[{k_len}] = {idx_c};\n"
        src = f"""
            const int K_LEN = {k_len};
            uint tid = thread_position_in_grid.x;
            uint ncell = uint(meta_i[0]);
            if (tid >= uint(K_LEN) * ncell) return;
            uint k = tid / ncell;
            uint c = tid % ncell;
            uint src = uint(IDX_MAP[k]) * ncell + c;
            float dt = dt_arr[0];
            float v = state_tr[src] + dt * acc_tr[src];
            out[tid] = {expr};
        """
        ktag = abs(hash(key)) & 0xFFFFF
        kern = mx.fast.metal_kernel(
            name=f"mps_gather_work_v2_k{k_len}_f{int(floor_zero)}_{ktag}",
            input_names=["meta_i", "dt_arr", "state_tr", "acc_tr"],
            output_names=["out"],
            header=hdr,
            source=src,
        )
        _MLX_KERN_CACHE[key] = kern

    total = k_len * ncell
    gx = ((total + 255) // 256) * 256
    meta_i = mx.array([ncell], dtype=mx.int32)
    dt_arr = mx.array([float(dt_f)], dtype=mx.float32)
    (out_mx,) = kern(
        inputs=[meta_i, dt_arr, state_tr_mx, acc_tr_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(k_len, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    return out_mx


def gather_m7_tracers_mlx(
    state_tr_mx: Any,
    acc_tr_mx: Any,
    aer_idx: tuple[int, ...],
    h2_idx: int,
    dt_f: float,
) -> Any:
    """Build M7's ``(n_aer + 2, nlev, ncols)`` input stack directly in MLX."""
    _, nlev, ncols = state_tr_mx.shape
    ncell = nlev * ncols
    n_aer = len(aer_idx)
    k_tot = n_aer + 2
    key = ("gather_m7_v2", aer_idx, h2_idx)
    kern = _MLX_KERN_CACHE.get(key)
    if kern is None:
        aer_c = "{" + ", ".join(str(i) for i in aer_idx) + "}"
        hdr = _MLX_HEADER + f"constant int AER_MAP[{n_aer}] = {aer_c};\n"
        src = f"""
            const int N_AER = {n_aer};
            const int K_TOT = {k_tot};
            const int H2_IDX = {h2_idx};
            uint tid = thread_position_in_grid.x;
            uint ncell = uint(meta_i[0]);
            if (tid >= uint(K_TOT) * ncell) return;
            uint k = tid / ncell;
            uint c = tid % ncell;
            float dt = dt_arr[0];
            if (int(k) < N_AER) {{
                uint src = uint(AER_MAP[k]) * ncell + c;
                out[tid] = max(state_tr[src] + dt * acc_tr[src], 0.0f);
            }} else if (int(k) == N_AER) {{
                out[tid] = max(state_tr[uint(H2_IDX) * ncell + c], 0.0f);
            }} else {{
                out[tid] = acc_tr[uint(H2_IDX) * ncell + c];
            }}
        """
        ktag = abs(hash(key)) & 0xFFFFF
        kern = mx.fast.metal_kernel(
            name=f"mps_gather_m7_v2_k{k_tot}_{ktag}",
            input_names=["meta_i", "dt_arr", "state_tr", "acc_tr"],
            output_names=["out"],
            header=hdr,
            source=src,
        )
        _MLX_KERN_CACHE[key] = kern

    total = k_tot * ncell
    gx = ((total + 255) // 256) * 256
    meta_i = mx.array([ncell], dtype=mx.int32)
    dt_arr = mx.array([float(dt_f)], dtype=mx.float32)
    (out_mx,) = kern(
        inputs=[meta_i, dt_arr, state_tr_mx, acc_tr_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(k_tot, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    return out_mx


def accum_tracer_dq_mlx(
    acc_tr_mx: Any,
    dq_mx: Any,
    idx_tuple: tuple[int, ...],
) -> Any:
    """Add ``dq_mx[pos]`` onto ``acc_tr_mx[idx_tuple[pos]]`` without atomics."""
    if not idx_tuple:
        return acc_tr_mx
    n_tr, nlev, ncols = acc_tr_mx.shape
    ncell = nlev * ncols
    key = ("accum_dq_v2", n_tr, idx_tuple)
    kern = _MLX_KERN_CACHE.get(key)
    if kern is None:
        pos_map = [-1] * n_tr
        for pos, idx in enumerate(idx_tuple):
            pos_map[idx] = pos
        pos_c = "{" + ", ".join(str(p) for p in pos_map) + "}"
        hdr = _MLX_HEADER + f"constant int POS_MAP[{n_tr}] = {pos_c};\n"
        src = f"""
            const int N_TR = {n_tr};
            uint tid = thread_position_in_grid.x;
            uint ncell = uint(meta_i[0]);
            if (tid >= uint(N_TR) * ncell) return;
            uint tr = tid / ncell;
            uint c = tid % ncell;
            int pos = POS_MAP[tr];
            float base = acc_in[tid];
            out[tid] = (pos >= 0) ? (base + dq_in[uint(pos) * ncell + c]) : base;
        """
        ktag = abs(hash(key)) & 0xFFFFF
        kern = mx.fast.metal_kernel(
            name=f"mps_accum_dq_v2_n{n_tr}_k{len(idx_tuple)}_{ktag}",
            input_names=["meta_i", "acc_in", "dq_in"],
            output_names=["out"],
            header=hdr,
            source=src,
        )
        _MLX_KERN_CACHE[key] = kern

    total = n_tr * ncell
    gx = ((total + 255) // 256) * 256
    meta_i = mx.array([ncell], dtype=mx.int32)
    (out_mx,) = kern(
        inputs=[meta_i, acc_tr_mx, dq_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_tr, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    return out_mx


def accum_surface_dq_mlx(
    acc_tr_mx: Any,
    sfc_dq_mx: Any,
    idx_tuple: tuple[int, ...],
) -> Any:
    """Add 1-D bottom-layer ``sfc_dq_mx[pos, col]`` onto ``acc_tr_mx[idx, -1, col]``."""
    if not idx_tuple:
        return acc_tr_mx
    n_tr, nlev, ncols = acc_tr_mx.shape
    ncell = nlev * ncols
    key = ("accum_sfc_dq_v2", n_tr, nlev, idx_tuple)
    kern = _MLX_KERN_CACHE.get(key)
    if kern is None:
        pos_map = [-1] * n_tr
        for pos, idx in enumerate(idx_tuple):
            pos_map[idx] = pos
        pos_c = "{" + ", ".join(str(p) for p in pos_map) + "}"
        hdr = _MLX_HEADER + f"constant int POS_MAP[{n_tr}] = {pos_c};\n"
        src = f"""
            const int N_TR = {n_tr};
            const int NLEV = {nlev};
            uint tid = thread_position_in_grid.x;
            uint ncols = uint(meta_i[0]);
            uint ncell = uint(NLEV) * ncols;
            if (tid >= uint(N_TR) * ncell) return;
            uint tr = tid / ncell;
            uint rem = tid % ncell;
            uint lev = rem / ncols;
            int pos = POS_MAP[tr];
            float base = acc_in[tid];
            if (pos >= 0 && int(lev) == (NLEV - 1)) {{
                uint col = rem % ncols;
                out[tid] = base + sfc_dq[uint(pos) * ncols + col];
            }} else {{
                out[tid] = base;
            }}
        """
        ktag = abs(hash(key)) & 0xFFFFF
        kern = mx.fast.metal_kernel(
            name=f"mps_accum_sfc_dq_v2_n{n_tr}_l{nlev}_k{len(idx_tuple)}_{ktag}",
            input_names=["meta_i", "acc_in", "sfc_dq"],
            output_names=["out"],
            header=hdr,
            source=src,
        )
        _MLX_KERN_CACHE[key] = kern

    total = n_tr * ncell
    gx = ((total + 255) // 256) * 256
    meta_i = mx.array([ncols], dtype=mx.int32)
    (out_mx,) = kern(
        inputs=[meta_i, acc_tr_mx, sfc_dq_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_tr, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    return out_mx


def _gather_slices_mlx(src_mx: Any, idx_tuple: tuple[int, ...]) -> Any:
    _, nlev, ncols = src_mx.shape
    ncell = nlev * ncols
    k_len = len(idx_tuple)
    key = ("gather_slices_v2", idx_tuple)
    kern = _MLX_KERN_CACHE.get(key)
    if kern is None:
        idx_c = "{" + ", ".join(str(i) for i in idx_tuple) + "}"
        hdr = _MLX_HEADER + f"constant int IDX_MAP[{k_len}] = {idx_c};\n"
        src = f"""
            const int K_LEN = {k_len};
            uint tid = thread_position_in_grid.x;
            uint ncell = uint(meta_i[0]);
            if (tid >= uint(K_LEN) * ncell) return;
            uint k = tid / ncell;
            uint c = tid % ncell;
            out[tid] = src_in[uint(IDX_MAP[k]) * ncell + c];
        """
        ktag = abs(hash(key)) & 0xFFFFF
        kern = mx.fast.metal_kernel(
            name=f"mps_gather_slices_v2_k{k_len}_{ktag}",
            input_names=["meta_i", "src_in"],
            output_names=["out"],
            header=hdr,
            source=src,
        )
        _MLX_KERN_CACHE[key] = kern

    total = k_len * ncell
    gx = ((total + 255) // 256) * 256
    meta_i = mx.array([ncell], dtype=mx.int32)
    (out_mx,) = kern(
        inputs=[meta_i, src_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(k_len, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    return out_mx


def _sync_jax_slices_from_mlx(
    acc_tr_mx: Any,
    acc_tr_list: list[jax.Array],
    stale_in_jax: set[int],
    needed_indices: tuple[int, ...],
    mps_dev: Any,
) -> None:
    to_sync = tuple(i for i in needed_indices if i in stale_in_jax)
    if not to_sync:
        return
    sub_mx = _gather_slices_mlx(acc_tr_mx, to_sync)
    mx.eval(sub_mx)
    sub_j = jax.device_put(np.array(sub_mx, copy=False), mps_dev)
    for pos, idx in enumerate(to_sync):
        acc_tr_list[idx] = sub_j[pos]
        stale_in_jax.discard(idx)


@functools.lru_cache(maxsize=64)
def _get_stack_deltas_jit(k_len: int):
    @jax.jit
    def _stack(deltas: tuple[jax.Array, ...]):
        return jnp.stack(deltas, axis=0)

    return _stack


def _apply_jax_deltas_to_mlx(
    acc_tr_mx: Any,
    stale_in_jax: set[int],
    mod_indices: tuple[int, ...],
    deltas: tuple[jax.Array, ...],
) -> Any:
    if not mod_indices:
        return acc_tr_mx
    if len(deltas) == 1:
        d_mx = mx.array(np.array(deltas[0], copy=False))[None]
    else:
        stacked_j = _get_stack_deltas_jit(len(deltas))(deltas)
        d_mx = mx.array(np.array(stacked_j, copy=False))
    acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, d_mx, mod_indices)
    stale_in_jax.update(mod_indices)
    return acc_tr_mx


def _get_stage_plan(physics: Any) -> list:
    terms = list(physics.terms)
    key = tuple(id(t) for t in terms)
    cached = _PLAN_CACHE.get(key)
    if cached is not None:
        return cached

    stages: list = []
    i = 0
    n = len(terms)
    while i < n:
        t = terms[i]
        t_name = getattr(t, "name", "")
        if (
            i + 1 < n
            and t_name == "tracer_vertical_diffusion"
            and getattr(terms[i + 1], "name", "") == "convective_tracer_transport"
        ):
            stages.append(("vdiff_conv_pair", t, terms[i + 1]))
            i += 2
        elif t_name in MPS_METAL_TERM_NAMES:
            stages.append(("metal", t))
            i += 1
        else:
            block = [t]
            i += 1
            while i < n and getattr(terms[i], "name", "") not in MPS_METAL_TERM_NAMES:
                block.append(terms[i])
                i += 1
            stages.append(("jax_block", tuple(block)))

    _PLAN_CACHE[key] = stages
    return stages


def _is_zero_atom(v: Any, zero_var_ids: set[int]) -> bool:
    if hasattr(v, "val"):
        return bool(np.all(np.asarray(v.val) == 0))
    return id(v) in zero_var_ids


def _compile_pruned_runner(
    raw_fn,
    sample_args: tuple[Any, ...],
    *,
    acc_tr_arg_pos: int | None = None,
    state_tr_arg_pos: int | None = None,
    n_tracers: int = 0,
):
    """Trace ``raw_fn`` once and compile a DCE-pruned ``@jax.jit`` runner."""
    closed, out_shapes = jax.make_jaxpr(raw_fn, return_shape=True)(*sample_args)
    jpr = closed.jaxpr
    consts = closed.consts

    zero_var_ids: set[int] = set()
    for eq in jpr.eqns:
        pname = eq.primitive.name
        if (
            pname
            in (
                "broadcast_in_dim",
                "reshape",
                "squeeze",
                "convert_element_type",
                "stop_gradient",
            )
            and len(eq.invars) == 1
            and len(eq.outvars) == 1
            and _is_zero_atom(eq.invars[0], zero_var_ids)
        ):
            zero_var_ids.add(id(eq.outvars[0]))
        elif (
            pname in ("add", "sub")
            and len(eq.invars) == 2
            and len(eq.outvars) == 1
            and _is_zero_atom(eq.invars[0], zero_var_ids)
            and _is_zero_atom(eq.invars[1], zero_var_ids)
        ):
            zero_var_ids.add(id(eq.outvars[0]))
        elif (
            pname == "mul"
            and len(eq.invars) == 2
            and len(eq.outvars) == 1
            and (
                _is_zero_atom(eq.invars[0], zero_var_ids)
                or _is_zero_atom(eq.invars[1], zero_var_ids)
            )
        ):
            zero_var_ids.add(id(eq.outvars[0]))

    elided_out_indices: set[int] = set()
    if acc_tr_arg_pos is not None and isinstance(out_shapes, tuple) and len(out_shapes) == 6:
        cur_u_s, cur_v_s, cur_t_s, cur_q_s, delta_tr_s, out_diag_s = out_shapes
        leaf_pos = len(
            jax.tree_util.tree_leaves((cur_u_s, cur_v_s, cur_t_s, cur_q_s))
        )
        new_delta_s = []
        for item in delta_tr_s:
            if item is None:
                new_delta_s.append(None)
            else:
                ov = jpr.outvars[leaf_pos]
                if _is_zero_atom(ov, zero_var_ids):
                    elided_out_indices.add(leaf_pos)
                    new_delta_s.append(None)
                else:
                    new_delta_s.append(item)
                leaf_pos += 1
        if elided_out_indices:
            out_shapes = (
                cur_u_s,
                cur_v_s,
                cur_t_s,
                cur_q_s,
                tuple(new_delta_s),
                out_diag_s,
            )

    _, out_tree = jax.tree_util.tree_flatten(out_shapes)
    active_outvars = [
        ov for idx, ov in enumerate(jpr.outvars) if idx not in elided_out_indices
    ]

    in_map = {id(v): idx for idx, v in enumerate(jpr.invars)}
    comp_out_list: list[int] = []
    pass_out_list: list[tuple[int, int]] = []
    for out_idx, ov in enumerate(active_outvars):
        src_idx = in_map.get(id(ov))
        if src_idx is not None:
            pass_out_list.append((out_idx, src_idx))
        else:
            comp_out_list.append(out_idx)

    comp_out = tuple(comp_out_list)
    pass_out = tuple(pass_out_list)
    n_out = len(active_outvars)

    live_ids = {
        id(active_outvars[j])
        for j in comp_out
        if not hasattr(active_outvars[j], "val")
    }
    kept_eqns_rev = []
    for eq in reversed(jpr.eqns):
        if any(id(ov) in live_ids for ov in eq.outvars):
            kept_eqns_rev.append(eq)
            for iv in eq.invars:
                if not hasattr(iv, "val"):
                    live_ids.add(id(iv))
    kept_eqns = list(reversed(kept_eqns_rev))

    kept_in = tuple(
        idx for idx, v in enumerate(jpr.invars) if id(v) in live_ids
    )
    const_ids = {id(c) for c in jpr.constvars}
    kept_const_indices = tuple(
        idx for idx, cv in enumerate(jpr.constvars) if id(cv) in live_ids
    )
    del const_ids

    read_acc_tr_indices: tuple[int, ...] = ()
    if acc_tr_arg_pos is not None and n_tracers > 0:
        acc_offset = sum(
            len(jax.tree_util.tree_leaves(a))
            for a in sample_args[:acc_tr_arg_pos]
        )
        read_acc_tr_indices = tuple(
            idx - acc_offset
            for idx in kept_in
            if acc_offset <= idx < acc_offset + n_tracers
        )

    read_state_tr_indices: tuple[int, ...] = ()
    if state_tr_arg_pos is not None and n_tracers > 0:
        st_offset = sum(
            len(jax.tree_util.tree_leaves(a))
            for a in sample_args[:state_tr_arg_pos]
        )
        read_state_tr_indices = tuple(
            idx - st_offset
            for idx in kept_in
            if st_offset <= idx < st_offset + n_tracers
        )

    if comp_out:
        slim_consts = [consts[i] for i in kept_const_indices]
        jpr_slim = jpr.replace(
            constvars=[jpr.constvars[i] for i in kept_const_indices],
            invars=[jpr.invars[i] for i in kept_in],
            outvars=[active_outvars[j] for j in comp_out],
            eqns=kept_eqns,
        )
        slim_jit = jax.jit(
            lambda *xs: jax.core.eval_jaxpr(jpr_slim, slim_consts, *xs)
        )
    else:
        slim_jit = None

    def _runner(*args):
        flat_in, _ = jax.tree_util.tree_flatten(args)
        flat_out = [None] * n_out
        if slim_jit is not None:
            res_comp = slim_jit(*(flat_in[i] for i in kept_in))
            for pos, out_idx in enumerate(comp_out):
                flat_out[out_idx] = res_comp[pos]
        for out_idx, src_idx in pass_out:
            flat_out[out_idx] = flat_in[src_idx]
        return jax.tree_util.tree_unflatten(out_tree, flat_out)

    if acc_tr_arg_pos is not None:
        return _runner, read_acc_tr_indices, read_state_tr_indices
    return _runner


def _get_entry_prep_jit(
    nlev: int,
    nlon: int,
    nlat: int,
    tracer_keys: tuple[str, ...],
    has_dycore_fields: bool,
):
    key = (nlev, nlon, nlat, tracer_keys, has_dycore_fields)
    fn = _ENTRY_CACHE.get(key)
    if fn is not None:
        return fn

    ncols = nlon * nlat

    @jax.jit
    def _entry(state: PhysicsState, dycore_fields: Any):
        u_col = state.u_wind.reshape(nlev, ncols)
        v_col = state.v_wind.reshape(nlev, ncols)
        t_col = state.temperature.reshape(nlev, ncols)
        q_col = state.specific_humidity.reshape(nlev, ncols)
        geo_col = state.geopotential.reshape(nlev, ncols)
        nsp_col = state.normalized_surface_pressure.reshape(ncols)
        state_tr_tup = tuple(
            state.tracers[nm].reshape(nlev, ncols) for nm in tracer_keys
        )
        state_tr_stack = (
            jnp.stack(state_tr_tup, axis=0)
            if tracer_keys
            else jnp.zeros((0, nlev, ncols), dtype=t_col.dtype)
        )
        tr_cols = {nm: state_tr_tup[i] for i, nm in enumerate(tracer_keys)}
        vec_state = PhysicsState(
            u_wind=u_col,
            v_wind=v_col,
            temperature=t_col,
            specific_humidity=q_col,
            geopotential=geo_col,
            normalized_surface_pressure=nsp_col,
            tracers=tr_cols,
        )
        vec_state_notr = PhysicsState(
            u_wind=u_col,
            v_wind=v_col,
            temperature=t_col,
            specific_humidity=q_col,
            geopotential=geo_col,
            normalized_surface_pressure=nsp_col,
            tracers={},
        )
        z = jnp.zeros((nlev, ncols), dtype=t_col.dtype)

        if has_dycore_fields:
            def _to_cols(x):
                if (
                    hasattr(x, "ndim")
                    and x.ndim >= 2
                    and x.shape[-2:] == (nlon, nlat)
                ):
                    return x.reshape(x.shape[:-2] + (ncols,))
                return x

            dycore_cols = jax.tree_util.tree_map(_to_cols, dycore_fields)
        else:
            dycore_cols = None
        return (
            vec_state,
            vec_state_notr,
            state_tr_tup,
            state_tr_stack,
            z,
            dycore_cols,
        )

    _ENTRY_CACHE[key] = _entry
    return _entry


def _get_entry_prep_notr_jit(
    nlev: int,
    nlon: int,
    nlat: int,
    has_dycore_fields: bool,
):
    key = ("notr", nlev, nlon, nlat, has_dycore_fields)
    fn = _ENTRY_CACHE.get(key)
    if fn is not None:
        return fn

    ncols = nlon * nlat

    @jax.jit
    def _entry_notr(state_notr: PhysicsState, dycore_fields: Any):
        u_col = state_notr.u_wind.reshape(nlev, ncols)
        v_col = state_notr.v_wind.reshape(nlev, ncols)
        t_col = state_notr.temperature.reshape(nlev, ncols)
        q_col = state_notr.specific_humidity.reshape(nlev, ncols)
        geo_col = state_notr.geopotential.reshape(nlev, ncols)
        nsp_col = state_notr.normalized_surface_pressure.reshape(ncols)
        vec_state_notr = PhysicsState(
            u_wind=u_col,
            v_wind=v_col,
            temperature=t_col,
            specific_humidity=q_col,
            geopotential=geo_col,
            normalized_surface_pressure=nsp_col,
            tracers={},
        )
        z = jnp.zeros((nlev, ncols), dtype=t_col.dtype)
        if has_dycore_fields:
            def _to_cols(x):
                if (
                    hasattr(x, "ndim")
                    and x.ndim >= 2
                    and x.shape[-2:] == (nlon, nlat)
                ):
                    return x.reshape(x.shape[:-2] + (ncols,))
                return x

            dycore_cols = jax.tree_util.tree_map(_to_cols, dycore_fields)
        else:
            dycore_cols = None
        return vec_state_notr, z, dycore_cols

    _ENTRY_CACHE[key] = _entry_notr
    return _entry_notr


def get_needed_state_tr_indices(
    physics: Any, tracer_keys: tuple[str, ...]
) -> tuple[int, ...] | None:
    """Return sorted ``tracer_keys`` indices read in JAX across ``physics``, or ``None`` if uncompiled."""
    needed: set[int] = {
        i
        for i, nm in enumerate(tracer_keys)
        if nm in _EXTRA_METAL_PREP_TRACERS
    }
    stages = _get_stage_plan(physics)
    for stage in stages:
        if stage[0] != "jax_block":
            continue
        block_ids = tuple(id(t) for t in stage[1])
        sub_key = (block_ids, tracer_keys)
        st_reads = _BLOCK_STATE_READS.get(sub_key)
        if st_reads is None:
            return None
        needed.update(st_reads)
    return tuple(sorted(needed))


def _get_budget_spec(
    tracer_keys: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[tuple[int, ...], ...]]:
    cached = _BUDGET_SPEC_CACHE.get(tracer_keys)
    if cached is not None:
        return cached
    from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
        DEPOSITED_SPECIES,
        _species_of,
    )

    tr_map = {nm: i for i, nm in enumerate(tracer_keys)}
    by_sp: dict[str, list[int]] = {}
    for nm in tracer_keys:
        if not nm.startswith("m_"):
            continue
        sp = _species_of(nm)
        if sp in DEPOSITED_SPECIES:
            by_sp.setdefault(sp, []).append(tr_map[nm])
    sp_names = tuple(sorted(by_sp.keys()))
    sp_groups = tuple(tuple(by_sp[sp]) for sp in sp_names)
    res = (sp_names, sp_groups)
    _BUDGET_SPEC_CACHE[tracer_keys] = res
    return res


def _run_aerosol_budget_mlx(
    diag: dict[str, Any],
    state_tr_mx: Any,
    acc_tr_mx: Any,
    tracer_keys: tuple[str, ...],
    dt_seconds: float,
    mps_dev: Any,
    mlx_ctx: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Any | None]:
    """Compute ``gauge_aerosol_budget`` column integrals in MLX without 33-tracer JAX copies."""
    rho = diag.get("air_density")
    dz = diag.get("layer_thickness")
    if rho is None or dz is None or not tracer_keys:
        return diag, None
    sp_names, sp_groups = _get_budget_spec(tracer_keys)
    if not sp_names:
        return diag, None

    _, nlev, ncols = state_tr_mx.shape
    n_sp = len(sp_names)
    key = ("budget_col_v1", nlev, sp_groups)
    kern = _MLX_KERN_CACHE.get(key)
    if kern is None:
        lines = []
        for s_idx, grp in enumerate(sp_groups):
            lines.append(f"float m_{s_idx} = 0.0f; float p_{s_idx} = 0.0f;")
        loop_lines = [
            "for (int lev = 0; lev < NLEV; ++lev) {",
            "    uint cell = uint(lev) * ncols + col;",
            "    float dm = rho[cell] * dz[cell];",
        ]
        for s_idx, grp in enumerate(sp_groups):
            m_terms = " + ".join(f"state_tr[{gi}u * ncell + cell]" for gi in grp)
            p_terms = " + ".join(f"acc_tr[{gi}u * ncell + cell]" for gi in grp)
            loop_lines.append(f"    m_{s_idx} += ({m_terms}) * dm;")
            loop_lines.append(f"    p_{s_idx} += ({p_terms}) * dm;")
        loop_lines.append("}")
        store_lines = []
        for s_idx in range(n_sp):
            store_lines.append(f"mp_out[{2 * s_idx}u * ncols + col] = m_{s_idx};")
            store_lines.append(f"mp_out[{2 * s_idx + 1}u * ncols + col] = p_{s_idx};")
        src = (
            f"const int NLEV = {nlev};\n"
            "uint col = thread_position_in_grid.x;\n"
            "uint ncols = uint(meta_i[0]);\n"
            "if (col >= ncols) return;\n"
            "uint ncell = uint(NLEV) * ncols;\n"
            + "\n".join(lines)
            + "\n"
            + "\n".join(loop_lines)
            + "\n"
            + "\n".join(store_lines)
        )
        kern = mx.fast.metal_kernel(
            name=f"mps_budget_col_l{nlev}_s{n_sp}",
            input_names=["meta_i", "rho", "dz", "state_tr", "acc_tr"],
            output_names=["mp_out"],
            header=_MLX_HEADER,
            source=src,
        )
        _MLX_KERN_CACHE[key] = kern

    rho_mx = (
        get_col_diag_mlx(mlx_ctx, diag, "air_density")
        if mlx_ctx is not None
        else mx.array(np.array(rho, copy=False))
    )
    dz_mx = (
        get_col_diag_mlx(mlx_ctx, diag, "layer_thickness")
        if mlx_ctx is not None
        else mx.array(np.array(dz, copy=False))
    )
    meta_i = mx.array([ncols], dtype=mx.int32)
    gx = ((ncols + 255) // 256) * 256
    (mp_mx,) = kern(
        inputs=[meta_i, rho_mx, dz_mx, state_tr_mx, acc_tr_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(2 * n_sp, ncols)],
        output_dtypes=[mx.float32],
    )
    return (sp_names, mp_mx), mps_dev


def _finish_aerosol_budget_jax(
    diag: dict[str, Any],
    sp_names: tuple[str, ...],
    mp_j: jax.Array,
    dt_seconds: float,
) -> dict[str, Any]:
    prev_expected = diag.get(_BUDGET_CARRY_KEY)
    has_prev = isinstance(prev_expected, dict) and all(
        sp in prev_expected for sp in sp_names
    )
    f_key = (sp_names, has_prev)
    fin_fn = _BUDGET_FINISH_CACHE.get(f_key)
    if fin_fn is None:
        @jax.jit
        def fin_fn(mp_arr, prev_exp, dt_f):
            valid = (
                prev_exp.get("_valid", jnp.float32(0.0)) * jnp.float32(1.0)
                if has_prev
                else jnp.float32(0.0)
            )
            inv_dt = 1.0 / dt_f
            updates = {}
            expected = {}
            for idx, sp in enumerate(sp_names):
                mass = mp_arr[2 * idx]
                ptend = mp_arr[2 * idx + 1]
                updates[f"budget_mass_{sp}"] = mass
                updates[f"budget_ptend_{sp}"] = ptend
                if has_prev:
                    updates[f"budget_dyn_{sp}"] = (
                        valid * (mass - prev_exp[sp]) * inv_dt
                    )
                else:
                    updates[f"budget_dyn_{sp}"] = jnp.zeros_like(mass)
                expected[sp] = mass + dt_f * ptend
            expected["_valid"] = jnp.ones((), dtype=mp_arr.dtype)
            return updates, expected

        _BUDGET_FINISH_CACHE[f_key] = fin_fn

    updates, expected = fin_fn(
        mp_j, prev_expected if has_prev else None, jnp.float32(dt_seconds)
    )
    return {**diag, **updates, _BUDGET_CARRY_KEY: expected}


@functools.lru_cache(maxsize=16)
def _get_exit_reshape_partial_jit(
    nlev: int, nlon: int, nlat: int, k_nonneg: int
):
    @jax.jit
    def _reshape(acc_u, acc_v, acc_t, acc_q, nonneg_stack):
        u3 = acc_u.reshape(nlev, nlon, nlat)
        v3 = acc_v.reshape(nlev, nlon, nlat)
        t3 = acc_t.reshape(nlev, nlon, nlat)
        q3 = acc_q.reshape(nlev, nlon, nlat)
        nn_tup = tuple(
            nonneg_stack[i].reshape(nlev, nlon, nlat) for i in range(k_nonneg)
        )
        return u3, v3, t3, q3, nn_tup

    return _reshape


def _split_block_terms(block_terms: tuple[Any, ...]):
    block_ids = tuple(id(t) for t in block_terms)
    cached = _SPLIT_TERMS_CACHE.get(block_ids)
    if cached is not None:
        return cached
    specs = []
    is_nnx = []
    mod_states = []
    for t in block_terms:
        if isinstance(t, nnx.Module):
            gdef, mstate = nnx.split(t)
            specs.append(gdef)
            is_nnx.append(True)
            mod_states.append(mstate)
        else:
            specs.append(t)
            is_nnx.append(False)
            mod_states.append(None)
    res = (block_ids, tuple(specs), tuple(is_nnx), tuple(mod_states))
    _SPLIT_TERMS_CACHE[block_ids] = res
    return res


def _finalize_inside_jit(
    vec_state: PhysicsState,
    acc_u: jax.Array,
    acc_v: jax.Array,
    acc_t: jax.Array,
    acc_q: jax.Array,
    acc_tracers: dict[str, jax.Array],
    diag: dict,
    dt_seconds: float,
    nlev: int,
    nlon: int,
    nlat: int,
    slot_names: tuple[str, ...],
    step_local_keys: frozenset[str],
    internal_keys: frozenset[str],
):
    diag = {
        **diag,
        "_prev_step": {
            "specific_humidity": vec_state.specific_humidity,
            "q_tendency": acc_q,
        },
    }
    diag = gauge_aerosol_budget(diag, vec_state, acc_tracers, dt_seconds)
    tendencies = PhysicsTendency(
        u_wind=acc_u.reshape(nlev, nlon, nlat),
        v_wind=acc_v.reshape(nlev, nlon, nlat),
        temperature=acc_t.reshape(nlev, nlon, nlat),
        specific_humidity=acc_q.reshape(nlev, nlon, nlat),
        tracers={
            nm: fld.reshape(nlev, nlon, nlat)
            for nm, fld in acc_tracers.items()
        },
    )
    if slot_names and POST_PHYSICS_STATE_KEY not in diag:
        like = vec_state.temperature
        fields = {nm: jnp.zeros_like(like) for nm in slot_names}
        slot_tr = {
            nm: val
            for nm, val in fields.items()
            if nm not in ("temperature", "specific_humidity")
        }
        diag[POST_PHYSICS_STATE_KEY] = {
            "temperature": fields["temperature"],
            "specific_humidity": fields["specific_humidity"],
            "tracers": slot_tr,
            "valid": jnp.zeros((), dtype=like.dtype),
        }

    drop_keys = step_local_keys | internal_keys
    clean_diag = {k: v for k, v in diag.items() if k not in drop_keys}
    working = vec_state.temperature.dtype

    def _pin(x):
        if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating):
            return x.astype(working)
        return x

    return jax.tree.map(_pin, tendencies), jax.tree.map(_pin, clean_diag)


def _get_or_compile_jax_block(
    block_ids: tuple[int, ...],
    specs: tuple[Any, ...],
    is_nnx: tuple[bool, ...],
    tracer_keys: tuple[str, ...],
    dt_seconds: float,
    band_config: Any,
    in_treedef: Any,
    sample_args: tuple[Any, ...] | None,
) -> tuple[Any, tuple[int, ...]] | None:
    key = (
        block_ids,
        is_nnx,
        tracer_keys,
        dt_seconds,
        band_config,
        in_treedef,
    )
    cached = _BLOCK_CACHE.get(key)
    if cached is not None or sample_args is None:
        return cached

    def _raw_block(
        mod_states,
        vec_state_notr: PhysicsState,
        state_tr_tup: tuple[jax.Array, ...],
        acc_u: jax.Array,
        acc_v: jax.Array,
        acc_t: jax.Array,
        acc_q: jax.Array,
        acc_tr_tup: tuple[jax.Array, ...],
        dyn_diag: dict,
        forcing: ForcingData,
        terrain: TerrainData,
    ):
        state_tracers = {
            nm: state_tr_tup[i] for i, nm in enumerate(tracer_keys)
        }
        vstate = vec_state_notr.copy(tracers=state_tracers)
        delta_tr: dict[str, jax.Array | None] = {nm: None for nm in tracer_keys}
        cur_u, cur_v, cur_t, cur_q = acc_u, acc_v, acc_t, acc_q
        diag = {
            **dyn_diag,
            "_dt_seconds": dt_seconds,
            "_band_config": band_config,
        }
        for idx_t, spec_t in enumerate(specs):
            run_tracers = {
                nm: (
                    acc_tr_tup[i]
                    if delta_tr[nm] is None
                    else acc_tr_tup[i] + delta_tr[nm]
                )
                for i, nm in enumerate(tracer_keys)
            }
            diag["_tendency_run"] = {
                "u_wind": cur_u,
                "v_wind": cur_v,
                "temperature": cur_t,
                "specific_humidity": cur_q,
                "tracers": run_tracers,
            }
            term_fn = (
                nnx.merge(spec_t, mod_states[idx_t])
                if is_nnx[idx_t]
                else spec_t
            )
            tend, diag = term_fn(vstate, diag, forcing, terrain)
            for nm, td in tend.tracers.items():
                if nm in delta_tr:
                    prev_d = delta_tr[nm]
                    delta_tr[nm] = td if prev_d is None else (prev_d + td)
            cur_u = cur_u + tend.u_wind
            cur_v = cur_v + tend.v_wind
            cur_t = cur_t + tend.temperature
            cur_q = cur_q + tend.specific_humidity

        delta_tr_tup = tuple(delta_tr[nm] for nm in tracer_keys)
        out_diag = {
            k: v
            for k, v in diag.items()
            if k not in ("_dt_seconds", "_band_config", "_tendency_run")
        }
        return (
            cur_u,
            cur_v,
            cur_t,
            cur_q,
            delta_tr_tup,
            out_diag,
        )

    compiled = _compile_pruned_runner(
        _raw_block,
        sample_args,
        acc_tr_arg_pos=7,
        state_tr_arg_pos=2,
        n_tracers=len(tracer_keys),
    )
    _BLOCK_CACHE[key] = compiled
    _BLOCK_STATE_READS[(block_ids, tracer_keys)] = compiled[2]
    return compiled


def _run_exit_only_pruned(
    tracer_keys: tuple[str, ...],
    dt_seconds: float,
    nlev: int,
    nlon: int,
    nlat: int,
    slot_names: tuple[str, ...],
    step_local_keys: frozenset[str],
    internal_keys: frozenset[str],
    call_args: tuple[Any, ...],
):
    in_treedef = jax.tree_util.tree_structure(call_args)
    key = (
        tracer_keys,
        dt_seconds,
        nlev,
        nlon,
        nlat,
        slot_names,
        step_local_keys,
        internal_keys,
        in_treedef,
    )
    runner = _EXIT_CACHE.get(key)
    if runner is None:
        def _raw_exit(
            vec_state_notr: PhysicsState,
            state_tr_tup: tuple[jax.Array, ...],
            acc_u: jax.Array,
            acc_v: jax.Array,
            acc_t: jax.Array,
            acc_q: jax.Array,
            acc_tr_stack: jax.Array,
            dyn_diag: dict,
        ):
            vstate = vec_state_notr.copy(
                tracers={nm: state_tr_tup[i] for i, nm in enumerate(tracer_keys)}
            )
            acc_tracers = {nm: acc_tr_stack[i] for i, nm in enumerate(tracer_keys)}
            return _finalize_inside_jit(
                vstate,
                acc_u,
                acc_v,
                acc_t,
                acc_q,
                acc_tracers,
                dyn_diag,
                dt_seconds,
                nlev,
                nlon,
                nlat,
                slot_names,
                step_local_keys,
                internal_keys,
            )

        runner = _compile_pruned_runner(_raw_exit, call_args)
        _EXIT_CACHE[key] = runner

    return runner(*call_args)


@functools.lru_cache(maxsize=8)
def _get_accum_main_jit():
    @jax.jit
    def _accum(acc_u, acc_v, acc_t, acc_q, du, dv, dt_arr, dq):
        return acc_u + du, acc_v + dv, acc_t + dt_arr, acc_q + dq

    return _accum


def _run_metal_term(
    term: Any,
    vec_state: PhysicsState,
    state_tr_tup: tuple[jax.Array, ...],
    state_tr_mx: Any,
    acc_u: jax.Array,
    acc_v: jax.Array,
    acc_t: jax.Array,
    acc_q: jax.Array,
    acc_tr_list: list[jax.Array],
    acc_tr_mx: Any,
    stale_in_jax: set[int],
    mlx_ctx: dict[str, Any],
    tracer_keys: tuple[str, ...],
    tr_idx_map: dict[str, int],
    dyn_diag: dict,
    dt_seconds: float,
    band_config: Any,
    forcing: ForcingData,
    terrain: TerrainData,
    mps_dev: Any,
):
    mlx_fn = getattr(term, "_call_mps_mlx", None)
    if mlx_fn is not None:
        res = mlx_fn(
            vec_state=vec_state,
            state_tr_mx=state_tr_mx,
            acc_u=acc_u,
            acc_v=acc_v,
            acc_t=acc_t,
            acc_q=acc_q,
            acc_tr_mx=acc_tr_mx,
            stale_in_jax=stale_in_jax,
            mlx_ctx=mlx_ctx,
            tr_idx_map=tr_idx_map,
            dyn_diag=dyn_diag,
            dt_seconds=dt_seconds,
            forcing=forcing,
            terrain=terrain,
            mps_dev=mps_dev,
        )
        if res is not None:
            return res

    if mlx_ctx.get("pending_qc_qi_dq_mx") is not None:
        p_qci = mlx_ctx.pop("pending_qc_qi_dq_mx")
        p_qci_idx = mlx_ctx.pop("pending_qc_qi_idx")
        acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, p_qci, p_qci_idx)
        stale_in_jax.update(p_qci_idx)
        mlx_ctx["acc_tr_is_zero"] = False

    t_name = getattr(term, "name", "")
    if t_name in _NO_TENDENCY_RUN_TERMS:
        run_tr = {}
    elif t_name in _SUBSET_TENDENCY_RUN_TERMS:
        sub_names = _SUBSET_TENDENCY_RUN_TERMS[t_name]
        needed_idx = tuple(tr_idx_map[nm] for nm in sub_names if nm in tr_idx_map)
        _sync_jax_slices_from_mlx(
            acc_tr_mx, acc_tr_list, stale_in_jax, needed_idx, mps_dev
        )
        run_tr = {
            nm: acc_tr_list[tr_idx_map[nm]]
            for nm in sub_names
            if nm in tr_idx_map
        }
    else:
        all_idx = tuple(range(len(tracer_keys)))
        _sync_jax_slices_from_mlx(
            acc_tr_mx, acc_tr_list, stale_in_jax, all_idx, mps_dev
        )
        run_tr = {nm: acc_tr_list[i] for i, nm in enumerate(tracer_keys)}

    diag_in = {
        **dyn_diag,
        "_dt_seconds": dt_seconds,
        "_band_config": band_config,
        "_tendency_run": {
            "u_wind": acc_u,
            "v_wind": acc_v,
            "temperature": acc_t,
            "specific_humidity": acc_q,
            "tracers": run_tr,
        },
    }
    tend, diag_out = term(vec_state, diag_in, forcing, terrain)
    acc_u, acc_v, acc_t, acc_q = _get_accum_main_jit()(
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        tend.u_wind,
        tend.v_wind,
        tend.temperature,
        tend.specific_humidity,
    )
    present = tuple(
        (nm, tr_idx_map[nm]) for nm in tend.tracers if nm in tr_idx_map
    )
    if present:
        indices = tuple(idx for _, idx in present)
        deltas = tuple(tend.tracers[nm] for nm, _ in present)
        acc_tr_mx = _apply_jax_deltas_to_mlx(
            acc_tr_mx, stale_in_jax, indices, deltas
        )
    clean_diag = {
        k: v
        for k, v in diag_out.items()
        if k not in ("_dt_seconds", "_band_config", "_tendency_run")
    }
    return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, clean_diag


def compute_tendencies_columns_mps(
    physics: Any,
    state: PhysicsState,
    forcing: ForcingData,
    terrain: TerrainData,
    prev_physics_data: Any = None,
    *,
    mlx_bridge: dict[str, Any] | None = None,
):
    """Execute column-vectorized physics via fused JIT blocks + MLX-resident tracers."""
    nlev, nlon, nlat = state.temperature.shape
    ncols = nlon * nlat
    mps_dev = jax.devices("mps")[0]

    dyn_diag: dict[str, Any] = {}
    if prev_physics_data is not None:
        for k, v in prev_physics_data.items():
            if k not in ("_dt_seconds", "_band_config", "_tendency_run"):
                dyn_diag[k] = v

    has_dycore = "_dycore_fields" in dyn_diag
    dycore_raw = dyn_diag.pop("_dycore_fields", None)

    if mlx_bridge is not None:
        tracer_keys = mlx_bridge["tracer_keys"]
        n_tr = len(tracer_keys)
        tr_idx_map = mlx_bridge["tr_idx_map"]
        state_tr_mx = mlx_bridge["state_tr_mx"]
        state_tr_tup = mlx_bridge["state_tr_tup"]
        vec_state_notr, z, dycore_cols = _get_entry_prep_notr_jit(
            nlev, nlon, nlat, has_dycore
        )(state, dycore_raw)
        vec_state = vec_state_notr.copy(
            tracers={nm: state_tr_tup[i] for i, nm in enumerate(tracer_keys)}
        )
        acc_tr_mx = (
            mx.zeros((n_tr, nlev, ncols), dtype=mx.float32)
            if n_tr > 0
            else mx.zeros((0, nlev, ncols), dtype=mx.float32)
        )
    else:
        tracer_keys = tuple(state.tracers.keys())
        n_tr = len(tracer_keys)
        tr_idx_map = {nm: i for i, nm in enumerate(tracer_keys)}
        (
            vec_state,
            vec_state_notr,
            state_tr_tup,
            state_tr_stack,
            z,
            dycore_cols,
        ) = _get_entry_prep_jit(nlev, nlon, nlat, tracer_keys, has_dycore)(
            state, dycore_raw
        )
        if n_tr > 0:
            state_tr_mx = mx.array(np.array(state_tr_stack, copy=False))
            acc_tr_mx = mx.zeros((n_tr, nlev, ncols), dtype=mx.float32)
        else:
            state_tr_mx = mx.zeros((0, nlev, ncols), dtype=mx.float32)
            acc_tr_mx = mx.zeros((0, nlev, ncols), dtype=mx.float32)
        del state_tr_stack

    acc_u = z
    acc_v = z
    acc_t = z
    acc_q = z
    acc_tr_list = [z] * n_tr

    stale_in_jax: set[int] = set()
    term_ids_key = tuple(id(t) for t in physics.terms)
    nic_val = None
    for t in physics.terms:
        if getattr(t, "name", "") == "lohmann_2m_microphysics" and hasattr(t, "params"):
            nic_raw = t.params.get_value().nic_cirrus
            nic_val = nic_raw if isinstance(nic_raw, int) else int(nic_raw)
            break
    meta_cache_key = (term_ids_key, nic_val, physics.band_config)
    cached_meta = _PHYSICS_META_CACHE.get(meta_cache_key)
    if cached_meta is None:
        jam_jax_readers = tuple(
            getattr(t, "name", "")
            for t in physics.terms
            if "_jam_state" in getattr(t, "requires", ())
            and getattr(t, "name", "") not in MPS_METAL_TERM_NAMES
        )
        act_jax_readers = tuple(
            getattr(t, "name", "")
            for t in physics.terms
            if "_jam_activation" in getattr(t, "requires", ())
            and getattr(t, "name", "") not in MPS_METAL_TERM_NAMES
        )
        _act_cell_keys = frozenset({
            "activated_cdnc",
            "activation_potential",
            "activated_fraction",
            "_activation_updraft_mean",
        })
        act_cell_jax_readers_list: list[str] = []
        for t in physics.terms:
            tn = getattr(t, "name", "")
            if tn not in MPS_METAL_TERM_NAMES:
                t_reqs = set(getattr(t, "requires", ())) | set(
                    getattr(t, "optional_requires", ())
                )
                if t_reqs & _act_cell_keys:
                    act_cell_jax_readers_list.append(tn)
            elif tn == "jam_wet_deposition":
                if (
                    getattr(t, "scheme", "ham") != "ham"
                    and getattr(t, "_stratiform_nucleation", "ham") != "ham"
                ) or (
                    getattr(t, "scheme", "ham") == "ham"
                    and getattr(t, "_nucleation_activation", "ham_arg") != "ham_arg"
                ):
                    act_cell_jax_readers_list.append(tn)
            elif tn == "lohmann_2m_microphysics":
                if nic_val is not None and nic_val != 2:
                    act_cell_jax_readers_list.append(tn)

        seen_conv = False
        conv_jax_readers_list: list[str] = []
        thermo_post_conv_readers_list: list[str] = []
        term_names_seq = [getattr(t, "name", "") for t in physics.terms]
        fuse_hines_into_sso = any(
            term_names_seq[i] == "hines_gwd"
            and term_names_seq[i + 1] == "lott_miller_sso"
            for i in range(len(term_names_seq) - 1)
        )
        for t in physics.terms:
            tn = getattr(t, "name", "")
            if tn == "tiedtke_convection":
                seen_conv = True
                continue
            if not seen_conv:
                continue
            reqs = tuple(getattr(t, "requires", ())) + tuple(
                getattr(t, "optional_requires", ())
            )
            if "thermo_run" in reqs:
                thermo_post_conv_readers_list.append(tn)
            if tn in (
                "lohmann_2m_microphysics",
                "jam_wet_deposition",
                "slim_land",
                "echam_surface_exchange",
            ):
                continue
            if "convection" in reqs:
                conv_jax_readers_list.append(tn)

        vdiff_3d_jax_readers_list: list[str] = []
        for t in physics.terms:
            tn = getattr(t, "name", "")
            if tn in MPS_METAL_TERM_NAMES or tn in (
                "echam_surface",
                "echam_surface_exchange",
            ):
                continue
            t_reqs = set(getattr(t, "requires", ())) | set(
                getattr(t, "optional_requires", ())
            )
            if "vertical_diffusion" in t_reqs:
                vdiff_3d_jax_readers_list.append(tn)

        static_ctx_base = {
            "jam_jax_readers": jam_jax_readers,
            "act_jax_readers": act_jax_readers,
            "act_cell_jax_readers": tuple(act_cell_jax_readers_list),
            "vdiff_3d_jax_readers": tuple(vdiff_3d_jax_readers_list),
            "conv_jax_readers": tuple(conv_jax_readers_list),
            "skip_post_conv_thermo": not bool(thermo_post_conv_readers_list),
            "fuse_hines_into_sso": fuse_hines_into_sso,
            "band_config": physics.band_config,
        }
        slot_names_c = (
            physics._slot_names() if physics.post_physics_fields() else ()
        )
        stages_c = _get_stage_plan(physics)
        cached_meta = (
            static_ctx_base,
            slot_names_c,
            physics._STEP_LOCAL_KEYS,
            physics._INTERNAL_DIAGNOSTIC_KEYS,
            stages_c,
        )
        if len(_PHYSICS_META_CACHE) >= 16:
            _PHYSICS_META_CACHE.clear()
        _PHYSICS_META_CACHE[meta_cache_key] = cached_meta

    static_ctx_base, slot_names, step_local_keys, internal_keys, stages = cached_meta
    mlx_ctx: dict[str, Any] = {
        **static_ctx_base,
        "acc_tr_is_zero": True,
    }
    if mlx_bridge is not None:
        for bk in (
            "mlx_out3d_accum",
            "mlx_out3d_placeholders",
            "prev_conv_raw_mx",
            "prev_kh_mx",
            "prev_tke_thv_mx",
            "prev_x0_sync_mx",
            "prev_post_temp_mx",
            "prev_post_valid",
            "x0_pos_map",
            "rad_step_int",
            "solar_host",
            "materialize_final_carry",
        ):
            if bk in mlx_bridge and mlx_bridge[bk] is not None:
                mlx_ctx[bk] = mlx_bridge[bk]
        if "prev_tke_thv_mx" in mlx_ctx:
            mlx_ctx["tke_mx"] = mlx_ctx["prev_tke_thv_mx"][0]

    if has_dycore:
        dyn_diag["_dycore_fields"] = dycore_cols

    dt_seconds = float(physics.dt_seconds)
    band_config = physics.band_config

    for stage in stages:
        kind = stage[0]
        if mlx_ctx.get("pending_gwd_d3_mx") is not None and not (
            kind == "metal"
            and getattr(stage[1], "name", "") == "lott_miller_sso"
        ):
            from jcm.physics.gravity_waves.hines import _hines_metal

            p_d3 = mlx_ctx.pop("pending_gwd_d3_mx")
            d3_mx = mx.stack([p_d3[0], p_d3[1], p_d3[2]], axis=0)
            mx.eval(d3_mx)
            d3_j = jax.device_put(np.array(d3_mx, copy=False), mps_dev)
            acc_u, acc_v, acc_t = _hines_metal._get_hines_add3_jit()(
                acc_u, acc_v, acc_t, d3_j
            )
        if mlx_ctx.get("emi_pending", False) and not (
            kind == "metal"
            and getattr(stage[1], "name", "") in _DEFERRED_EMISSION_TERMS
        ):
            from jcm.physics.aerosol.jam.emissions._emissions_metal import (
                flush_pending_emissions_mlx,
            )

            acc_tr_mx, dyn_diag = flush_pending_emissions_mlx(
                acc_tr_mx, stale_in_jax, mlx_ctx, dyn_diag, mps_dev
            )
        if mlx_ctx.get("pending_qc_qi_dq_mx") is not None and not (
            (
                kind == "metal"
                and getattr(stage[1], "name", "")
                in ("tiedtke_convection", "lohmann_2m_microphysics")
            )
            or (
                kind == "jax_block"
                and all(
                    getattr(bt, "name", "") == "echam_surface"
                    for bt in stage[1]
                )
            )
        ):
            p_qci = mlx_ctx.pop("pending_qc_qi_dq_mx")
            p_qci_idx = mlx_ctx.pop("pending_qc_qi_idx")
            acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, p_qci, p_qci_idx)
            stale_in_jax.update(p_qci_idx)
            mlx_ctx["acc_tr_is_zero"] = False
        if kind == "jax_block":
            block_ids, specs, is_nnx, mod_states = _split_block_terms(stage[1])
            probe_args = (
                mod_states,
                vec_state_notr,
                state_tr_tup,
                acc_u,
                acc_v,
                acc_t,
                acc_q,
                tuple(acc_tr_list),
                dyn_diag,
                forcing,
                terrain,
            )
            in_treedef = jax.tree_util.tree_structure(probe_args)
            cached = _get_or_compile_jax_block(
                block_ids=block_ids,
                specs=specs,
                is_nnx=is_nnx,
                tracer_keys=tracer_keys,
                dt_seconds=dt_seconds,
                band_config=band_config,
                in_treedef=in_treedef,
                sample_args=None,
            )
            if cached is None:
                if stale_in_jax:
                    _sync_jax_slices_from_mlx(
                        acc_tr_mx,
                        acc_tr_list,
                        stale_in_jax,
                        tuple(sorted(stale_in_jax)),
                        mps_dev,
                    )
                sample_args = (
                    mod_states,
                    vec_state_notr,
                    state_tr_tup,
                    acc_u,
                    acc_v,
                    acc_t,
                    acc_q,
                    tuple(acc_tr_list),
                    dyn_diag,
                    forcing,
                    terrain,
                )
                cached = _get_or_compile_jax_block(
                    block_ids=block_ids,
                    specs=specs,
                    is_nnx=is_nnx,
                    tracer_keys=tracer_keys,
                    dt_seconds=dt_seconds,
                    band_config=band_config,
                    in_treedef=in_treedef,
                    sample_args=sample_args,
                )
                assert cached is not None
                runner, read_indices, _ = cached
                call_args = sample_args
            else:
                runner, read_indices, _ = cached
                if read_indices and stale_in_jax:
                    _sync_jax_slices_from_mlx(
                        acc_tr_mx,
                        acc_tr_list,
                        stale_in_jax,
                        read_indices,
                        mps_dev,
                    )
                call_args = (
                    mod_states,
                    vec_state_notr,
                    state_tr_tup,
                    acc_u,
                    acc_v,
                    acc_t,
                    acc_q,
                    tuple(acc_tr_list),
                    dyn_diag,
                    forcing,
                    terrain,
                )

            acc_u, acc_v, acc_t, acc_q, delta_tr_tup, dyn_diag = runner(*call_args)
            mod_pairs = tuple(
                (idx, d) for idx, d in enumerate(delta_tr_tup) if d is not None
            )
            if mod_pairs:
                acc_tr_mx = _apply_jax_deltas_to_mlx(
                    acc_tr_mx,
                    stale_in_jax,
                    tuple(idx for idx, _ in mod_pairs),
                    tuple(d for _, d in mod_pairs),
                )
                mlx_ctx["acc_tr_is_zero"] = False
        elif kind == "vdiff_conv_pair":
            vdiff_term, conv_term = stage[1], stage[2]
            mlx_pair_fn = getattr(conv_term, "run_vdiff_and_conv_mps_mlx", None)
            fused_res = (
                mlx_pair_fn(
                    vdiff_term=vdiff_term,
                    vec_state=vec_state,
                    state_tr_mx=state_tr_mx,
                    acc_u=acc_u,
                    acc_v=acc_v,
                    acc_t=acc_t,
                    acc_q=acc_q,
                    acc_tr_mx=acc_tr_mx,
                    stale_in_jax=stale_in_jax,
                    tr_idx_map=tr_idx_map,
                    dyn_diag=dyn_diag,
                    dt_seconds=dt_seconds,
                    mps_dev=mps_dev,
                    mlx_ctx=mlx_ctx,
                )
                if mlx_pair_fn is not None
                else None
            )
            if fused_res is not None:
                prev_acc = acc_tr_mx
                acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag = fused_res
                if acc_tr_mx is not prev_acc:
                    mlx_ctx["acc_tr_is_zero"] = False
            else:
                prev_acc = acc_tr_mx
                acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag = _run_metal_term(
                    vdiff_term,
                    vec_state,
                    state_tr_tup,
                    state_tr_mx,
                    acc_u,
                    acc_v,
                    acc_t,
                    acc_q,
                    acc_tr_list,
                    acc_tr_mx,
                    stale_in_jax,
                    mlx_ctx,
                    tracer_keys,
                    tr_idx_map,
                    dyn_diag,
                    dt_seconds,
                    band_config,
                    forcing,
                    terrain,
                    mps_dev,
                )
                acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag = _run_metal_term(
                    conv_term,
                    vec_state,
                    state_tr_tup,
                    state_tr_mx,
                    acc_u,
                    acc_v,
                    acc_t,
                    acc_q,
                    acc_tr_list,
                    acc_tr_mx,
                    stale_in_jax,
                    mlx_ctx,
                    tracer_keys,
                    tr_idx_map,
                    dyn_diag,
                    dt_seconds,
                    band_config,
                    forcing,
                    terrain,
                    mps_dev,
                )
                if acc_tr_mx is not prev_acc:
                    mlx_ctx["acc_tr_is_zero"] = False
        else:
            prev_acc = acc_tr_mx
            acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag = _run_metal_term(
                stage[1],
                vec_state,
                state_tr_tup,
                state_tr_mx,
                acc_u,
                acc_v,
                acc_t,
                acc_q,
                acc_tr_list,
                acc_tr_mx,
                stale_in_jax,
                mlx_ctx,
                tracer_keys,
                tr_idx_map,
                dyn_diag,
                dt_seconds,
                band_config,
                forcing,
                terrain,
                mps_dev,
            )
            if acc_tr_mx is not prev_acc:
                mlx_ctx["acc_tr_is_zero"] = False

    if mlx_ctx.get("pending_gwd_d3_mx") is not None:
        from jcm.physics.gravity_waves.hines import _hines_metal

        p_d3 = mlx_ctx.pop("pending_gwd_d3_mx")
        d3_mx = mx.stack([p_d3[0], p_d3[1], p_d3[2]], axis=0)
        mx.eval(d3_mx)
        d3_j = jax.device_put(np.array(d3_mx, copy=False), mps_dev)
        acc_u, acc_v, acc_t = _hines_metal._get_hines_add3_jit()(
            acc_u, acc_v, acc_t, d3_j
        )
    if mlx_ctx.get("emi_pending", False):
        from jcm.physics.aerosol.jam.emissions._emissions_metal import (
            flush_pending_emissions_mlx,
        )

        acc_tr_mx, dyn_diag = flush_pending_emissions_mlx(
            acc_tr_mx, stale_in_jax, mlx_ctx, dyn_diag, mps_dev
        )
    if mlx_ctx.get("pending_qc_qi_dq_mx") is not None:
        p_qci = mlx_ctx.pop("pending_qc_qi_dq_mx")
        p_qci_idx = mlx_ctx.pop("pending_qc_qi_idx")
        acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, p_qci, p_qci_idx)
        stale_in_jax.update(p_qci_idx)
        mlx_ctx["acc_tr_is_zero"] = False

    if mlx_bridge is not None:
        if "next_conv_raw_mx" in mlx_ctx:
            mlx_bridge["next_conv_raw_mx"] = mlx_ctx["next_conv_raw_mx"]
        if "next_kh_mx" in mlx_ctx:
            mlx_bridge["next_kh_mx"] = mlx_ctx["next_kh_mx"]
        if "next_tke_thv_mx" in mlx_ctx:
            mlx_bridge["next_tke_thv_mx"] = mlx_ctx["next_tke_thv_mx"]
        nonneg_tr_indices: tuple[int, ...] = mlx_bridge["nonneg_tr_indices"]
        budget_info, _ = _run_aerosol_budget_mlx(
            dyn_diag,
            state_tr_mx,
            acc_tr_mx,
            tracer_keys,
            dt_seconds,
            mps_dev,
            mlx_ctx=mlx_ctx,
        )
        nonneg_mx = (
            _gather_slices_mlx(acc_tr_mx, nonneg_tr_indices)
            if nonneg_tr_indices
            else None
        )
        eval_items = [acc_tr_mx]
        if "next_conv_raw_mx" in mlx_ctx:
            eval_items.append(mlx_ctx["next_conv_raw_mx"])
        if "next_kh_mx" in mlx_ctx:
            eval_items.append(mlx_ctx["next_kh_mx"])
        if "next_tke_thv_mx" in mlx_ctx:
            eval_items.append(mlx_ctx["next_tke_thv_mx"])
        mlx_out3d_end = mlx_ctx.get("mlx_out3d_accum")
        if mlx_out3d_end:
            eval_items.extend(mlx_out3d_end.values())
        if isinstance(budget_info, tuple):
            eval_items.append(budget_info[1])
        if nonneg_mx is not None:
            eval_items.append(nonneg_mx)
        mx.eval(*eval_items)

        if isinstance(budget_info, tuple):
            sp_names, mp_mx = budget_info
            mp_j = jax.device_put(np.array(mp_mx, copy=False), mps_dev)
            dyn_diag = _finish_aerosol_budget_jax(
                dyn_diag, sp_names, mp_j, dt_seconds
            )
        nonneg_j = (
            jax.device_put(np.array(nonneg_mx, copy=False), mps_dev)
            if nonneg_mx is not None
            else jnp.zeros((0, nlev, ncols), dtype=z.dtype)
        )
        u3, v3, t3, q3, nn_tup = _get_exit_reshape_partial_jit(
            nlev, nlon, nlat, len(nonneg_tr_indices)
        )(acc_u, acc_v, acc_t, acc_q, nonneg_j)
        nonneg_tends = {
            tracer_keys[idx]: nn_tup[pos]
            for pos, idx in enumerate(nonneg_tr_indices)
        }
        tend_partial = PhysicsTendency(
            u_wind=u3,
            v_wind=v3,
            temperature=t3,
            specific_humidity=q3,
            tracers=nonneg_tends,
        )
        dyn_diag = {
            **dyn_diag,
            "_prev_step": {
                "specific_humidity": vec_state_notr.specific_humidity,
                "q_tendency": acc_q,
            },
        }
        if slot_names and POST_PHYSICS_STATE_KEY not in dyn_diag:
            slot_tr = {
                nm: z
                for nm in slot_names
                if nm not in ("temperature", "specific_humidity")
            }
            dyn_diag[POST_PHYSICS_STATE_KEY] = {
                "temperature": z,
                "specific_humidity": z,
                "tracers": slot_tr,
                "valid": jnp.zeros((), dtype=z.dtype),
            }
        drop_keys = step_local_keys | internal_keys
        clean_diag = {k: v for k, v in dyn_diag.items() if k not in drop_keys}
        return tend_partial, acc_tr_mx, clean_diag

    if n_tr > 0:
        mx.eval(acc_tr_mx)
        acc_tr_stack_j = jax.device_put(np.array(acc_tr_mx, copy=False), mps_dev)
    else:
        acc_tr_stack_j = jnp.zeros((0, nlev, ncols), dtype=z.dtype)

    exit_args = (
        vec_state_notr,
        state_tr_tup,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        acc_tr_stack_j,
        dyn_diag,
    )
    return _run_exit_only_pruned(
        tracer_keys=tracer_keys,
        dt_seconds=dt_seconds,
        nlev=nlev,
        nlon=nlon,
        nlat=nlat,
        slot_names=slot_names,
        step_local_keys=step_local_keys,
        internal_keys=internal_keys,
        call_args=exit_args,
    )
