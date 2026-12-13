"""Coalesced Apple Silicon Metal kernels for JAM prescribed oxidants and sulfur chemistry.

Accelerates ``PrescribedOxidants``, ``SulfurGasChemistry``, and ``AqueousSulfur``
on ``jax-mps`` + ``mlx`` without JAX<->MLX tracer transfers. Traced calls
(``jax.jit``, ``jax.grad``, ``jax.vmap``) bypass this module and execute the
pure-JAX implementations.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import jcm.constants as c
from jcm.physics.aerosol.jam.chemistry.oxidants import OxidantField
from jcm.physics.aerosol.jam.gas_species import GAS_SPECIES

try:
    import mlx.core as mx

    _MLX_AVAILABLE = bool(mx.metal.is_available())
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]
    _MLX_AVAILABLE = False

_KERNEL_CACHE: dict[Any, Any] = {}
_OX_VMR_CACHE: list[Any] = [None, None]  # [(oh, no3, o3, h2o2), vmr_4_mx]
_UNPACK_OX_FN: Any = None

_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline float phi_decay_f32(float x) {
    float ax = abs(x);
    if (ax < 0.25f) {
        float p = -1.0f / 720.0f;
        p = fma(p, x, 1.0f / 120.0f);
        p = fma(p, x, -1.0f / 24.0f);
        p = fma(p, x, 1.0f / 6.0f);
        p = fma(p, x, -0.5f);
        p = fma(p, x, 1.0f);
        return p;
    }
    if (x > 88.0f) return 1.0f / x;
    return (1.0f - exp(-x)) / x;
}

inline float neg_expm1_neg_f32(float x) {
    if (x <= 0.0f) return 0.0f;
    if (x < 0.25f) {
        float p = 1.0f / 5040.0f;
        p = fma(p, x, -1.0f / 720.0f);
        p = fma(p, x, 1.0f / 120.0f);
        p = fma(p, x, -1.0f / 24.0f);
        p = fma(p, x, 1.0f / 6.0f);
        p = fma(p, x, -0.5f);
        p = fma(p, x, 1.0f);
        return x * p;
    }
    if (x > 88.0f) return 1.0f;
    return 1.0f - exp(-x);
}
"""

_CONV_DMS_SO2 = float(
    GAS_SPECIES["so2"].molar_mass / GAS_SPECIES["dms"].molar_mass
)
_CONV_DMS_H2SO4 = float(
    GAS_SPECIES["h2so4"].molar_mass / GAS_SPECIES["dms"].molar_mass
)
_CONV_SO2_H2SO4 = float(
    GAS_SPECIES["h2so4"].molar_mass / GAS_SPECIES["so2"].molar_mass
)
_LN_DMS_OH_ADD_A = float(math.log(1.7e-42))
_LN_DMS_OH_ADD_DEN_A = float(math.log(5.5e-31))


def is_available() -> bool:
    """Return True when the MLX Metal runtime is available."""
    return _MLX_AVAILABLE


def _get_unpack_ox_jit():
    global _UNPACK_OX_FN  # noqa: PLW0603
    if _UNPACK_OX_FN is None:

        @jax.jit
        def _unpack(ox_4):
            return OxidantField(
                oh=ox_4[0], no3=ox_4[1], o3=ox_4[2], h2o2=ox_4[3]
            )

        _UNPACK_OX_FN = _unpack
    return _UNPACK_OX_FN


@jax.jit
def _pack_tp_jit(temperature, pressure):
    return jnp.stack(
        [
            jnp.asarray(temperature, dtype=jnp.float32),
            jnp.asarray(pressure, dtype=jnp.float32),
        ],
        axis=0,
    )


@jax.jit
def _pack_vmr4_jit(oh, no3, o3, h2o2, nlev: int, ncols: int):
    return jnp.stack(
        [
            jnp.reshape(jnp.asarray(oh, dtype=jnp.float32), (nlev, ncols)),
            jnp.reshape(jnp.asarray(no3, dtype=jnp.float32), (nlev, ncols)),
            jnp.reshape(jnp.asarray(o3, dtype=jnp.float32), (nlev, ncols)),
            jnp.reshape(jnp.asarray(h2o2, dtype=jnp.float32), (nlev, ncols)),
        ],
        axis=0,
    )


_PACK_VM4_CACHE: dict[tuple[int, int], Any] = {}


def _get_pack_vmr4(nlev: int, ncols: int):
    key = (nlev, ncols)
    fn = _PACK_VM4_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _fn(oh, no3, o3, h2o2):
            return jnp.stack(
                [
                    jnp.reshape(jnp.asarray(oh, jnp.float32), (nlev, ncols)),
                    jnp.reshape(jnp.asarray(no3, jnp.float32), (nlev, ncols)),
                    jnp.reshape(jnp.asarray(o3, jnp.float32), (nlev, ncols)),
                    jnp.reshape(jnp.asarray(h2o2, jnp.float32), (nlev, ncols)),
                ],
                axis=0,
            )

        _PACK_VM4_CACHE[key] = _fn
        fn = _fn
    return fn


def _get_ox_vmr_kernel():
    key = ("ox_vmr",)
    kern = _KERNEL_CACHE.get(key)
    if kern is None:
        src = """
            uint idx = thread_position_in_grid.x;
            uint ncell = uint(meta_i[0]);
            if (idx >= ncell) return;
            float inv_kb_cm3 = params_f[0];
            float t = tp_in[0 * ncell + idx];
            float p = tp_in[1 * ncell + idx];
            float n_air = (p * inv_kb_cm3) / t;
            ox_out[0 * ncell + idx] = max(vmr_in[0 * ncell + idx], 0.0f) * n_air;
            ox_out[1 * ncell + idx] = max(vmr_in[1 * ncell + idx], 0.0f) * n_air;
            ox_out[2 * ncell + idx] = max(vmr_in[2 * ncell + idx], 0.0f) * n_air;
            ox_out[3 * ncell + idx] = max(vmr_in[3 * ncell + idx], 0.0f) * n_air;
        """
        kern = mx.fast.metal_kernel(
            name="jam_ox_from_vmr",
            input_names=["meta_i", "params_f", "tp_in", "vmr_in"],
            output_names=["ox_out"],
            header=_HEADER,
            source=src,
        )
        _KERNEL_CACHE[key] = kern
    return kern


def _get_ox_proxy_kernel(has_chem: int, has_rad: int):
    key = ("ox_proxy", has_chem, has_rad)
    kern = _KERNEL_CACHE.get(key)
    if kern is None:
        o3_expr = (
            "o3_in[idx]" if has_chem else "params_f[4]"
        )
        cosz_expr = (
            "cosz_in[idx % ncols]" if has_rad else "params_f[5]"
        )
        src = f"""
            uint idx = thread_position_in_grid.x;
            uint ncell = uint(meta_i[0]);
            uint ncols = uint(meta_i[1]);
            if (idx >= ncell) return;

            float inv_kb_cm3 = params_f[0];
            float oh_ref = params_f[1];
            float h2o2_ref = params_f[2];
            float no3_ref = params_f[3];

            float t = tp_in[0 * ncell + idx];
            float p = tp_in[1 * ncell + idx];
            float n_air = (p * inv_kb_cm3) / t;

            float o3_vmr_ppmv = {o3_expr};
            float o3_mf = max(o3_vmr_ppmv * 1.0e-6f, 0.0f);
            float n_o3 = max(o3_mf * n_air, 0.0f);
            float cosz = clamp({cosz_expr}, 0.0f, 1.0f);
            float o3_ratio = clamp(o3_mf / 4.0e-8f, 0.0f, 5.0f);
            float p_weight = clamp(p / 1.0e5f, 0.0f, 1.0f);

            float oh = max(oh_ref * cosz * o3_ratio, 0.0f);
            float n_h2o2 = max(h2o2_ref * p_weight * n_air, 0.0f);
            float n_no3 = max(no3_ref * (1.0f - cosz) * o3_ratio * n_air, 0.0f);

            ox_out[0 * ncell + idx] = oh;
            ox_out[1 * ncell + idx] = n_no3;
            ox_out[2 * ncell + idx] = n_o3;
            ox_out[3 * ncell + idx] = n_h2o2;
        """
        in_names = ["meta_i", "params_f", "tp_in"]
        if has_chem:
            in_names.append("o3_in")
        if has_rad:
            in_names.append("cosz_in")
        kern = mx.fast.metal_kernel(
            name=f"jam_ox_proxy_c{has_chem}_r{has_rad}",
            input_names=in_names,
            output_names=["ox_out"],
            header=_HEADER,
            source=src,
        )
        _KERNEL_CACHE[key] = kern
    return kern


_SULFUR_PARAM_CACHE: dict[tuple[Any, ...], tuple[tuple[Any, ...], Any]] = {}


def _scalar_f(x: Any) -> float:
    if isinstance(x, (bool, int, float, np.number, np.bool_)):
        return float(x)
    return float(np.asarray(x))


def _cached_sulfur_pack(tag: Any, refs: tuple[Any, ...], build_fn: Any) -> Any:
    key = (tag, *(id(v) for v in refs))
    cached = _SULFUR_PARAM_CACHE.get(key)
    if cached is not None and all(a is b for a, b in zip(cached[0], refs)):
        return cached[1]
    val = build_fn()
    if len(_SULFUR_PARAM_CACHE) >= 16:
        _SULFUR_PARAM_CACHE.clear()
    _SULFUR_PARAM_CACHE[key] = (refs, val)
    return val


def run_oxidants_mlx(
    *,
    term: Any,
    vec_state: Any,
    mlx_ctx: dict[str, Any],
    dyn_diag: dict[str, Any],
    forcing: Any,
    mps_dev: Any,
):
    """Evaluate ``PrescribedOxidants`` in MLX and stash ``ox_mx`` + ``tp_mx``."""
    temperature = vec_state.temperature
    if temperature.ndim != 2 or temperature.dtype != jnp.float32:
        return None
    nlev, ncols = (int(d) for d in temperature.shape)
    ncell = nlev * ncols

    from jcm.physics._mps_staged import jax_to_mx

    tp_mx = mlx_ctx.get("tp_mx")
    if tp_mx is None:
        tp_j = _pack_tp_jit(temperature, dyn_diag["pressure_full"])
        tp_mx = jax_to_mx(tp_j)
        mlx_ctx["tp_mx"] = tp_mx

    inv_kb_cm3 = float(1.0e-6 / c.ak)
    ox_vmr = getattr(forcing, "oxidant_vmr", None) if forcing is not None else None
    gx = ((ncell + 255) // 256) * 256

    if ox_vmr is not None:
        cur_refs = (
            ox_vmr["oh"],
            ox_vmr["no3"],
            ox_vmr["o3"],
            ox_vmr["h2o2"],
        )
        prev_refs = _OX_VMR_CACHE[0]
        if (
            prev_refs is not None
            and cur_refs[0] is prev_refs[0]
            and cur_refs[1] is prev_refs[1]
            and cur_refs[2] is prev_refs[2]
            and cur_refs[3] is prev_refs[3]
        ):
            vmr_mx = _OX_VMR_CACHE[1]
        else:
            vmr_j = _get_pack_vmr4(nlev, ncols)(*cur_refs)
            vmr_mx = jax_to_mx(vmr_j)
            mx.eval(vmr_mx)
            _OX_VMR_CACHE[0] = cur_refs
            _OX_VMR_CACHE[1] = vmr_mx

        kern = _get_ox_vmr_kernel()
        meta_i = mx.array([ncell], dtype=mx.int32)
        params_f = mx.array([inv_kb_cm3], dtype=mx.float32)
        (ox_mx,) = kern(
            inputs=[meta_i, params_f, tp_mx, vmr_mx],
            grid=(gx, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(4, nlev, ncols)],
            output_dtypes=[mx.float32],
        )
    else:
        params = term.params.get_value()
        chem = dyn_diag.get("chemistry")
        rad = dyn_diag.get("radiation")
        has_chem = 1 if chem is not None else 0
        has_rad = 1 if rad is not None else 0
        kern = _get_ox_proxy_kernel(has_chem, has_rad)
        meta_i = mx.array([ncell, ncols], dtype=mx.int32)

        def _build_ox_pf():
            arr = mx.array(
                [
                    inv_kb_cm3,
                    _scalar_f(params.oh_ref),
                    _scalar_f(params.h2o2_ref_vmr),
                    _scalar_f(params.no3_ref_vmr),
                    _scalar_f(params.o3_fallback_vmr) * 1.0e6,
                    _scalar_f(params.cos_zenith_fallback),
                ],
                dtype=mx.float32,
            )
            mx.eval(arr)
            return arr

        params_f = _cached_sulfur_pack(
            ("ox_proxy", inv_kb_cm3),
            (
                params.oh_ref,
                params.h2o2_ref_vmr,
                params.no3_ref_vmr,
                params.o3_fallback_vmr,
                params.cos_zenith_fallback,
                c.physical_constants,
            ),
            _build_ox_pf,
        )
        inputs = [meta_i, params_f, tp_mx]
        if has_chem:
            inputs.append(jax_to_mx(chem.ozone_vmr))
        if has_rad:
            inputs.append(jax_to_mx(rad.cos_zenith).reshape(ncols))
        (ox_mx,) = kern(
            inputs=inputs,
            grid=(gx, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(4, nlev, ncols)],
            output_dtypes=[mx.float32],
        )

    mlx_ctx["ox_mx"] = ox_mx
    mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
    if mlx_out3d_accum is not None:
        prev_ox = mlx_out3d_accum.get("oxidants")
        mlx_out3d_accum["oxidants"] = (
            ox_mx if prev_ox is None else (prev_ox + ox_mx)
        )
        ph = mlx_ctx.get("mlx_out3d_placeholders", {}).get("cld_3d")
        if ph is not None:
            ox_field = OxidantField(oh=ph, no3=ph, o3=ph, h2o2=ph)
            return {**dyn_diag, "oxidants": ox_field}

    mx.eval(ox_mx)
    ox_j = jax.device_put(np.array(ox_mx, copy=False), mps_dev)
    ox_field = _get_unpack_ox_jit()(ox_j)
    return {**dyn_diag, "oxidants": ox_field}


def _get_sulfur_gas_kernel(
    n_tr: int,
    dms_idx: int,
    so2_idx: int,
    h2_idx: int,
    soag_idx: int,
):
    key = ("sulfur_gas", n_tr, dms_idx, so2_idx, h2_idx, soag_idx)
    kern = _KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    src = f"""
        const int DMS_IDX = {dms_idx};
        const int SO2_IDX = {so2_idx};
        const int H2_IDX = {h2_idx};
        const int SOAG_IDX = {soag_idx};
        const float CONV_DMS_SO2 = {_CONV_DMS_SO2:.9e}f;
        const float CONV_DMS_H2SO4 = {_CONV_DMS_H2SO4:.9e}f;
        const float CONV_SO2_H2SO4 = {_CONV_SO2_H2SO4:.9e}f;
        const float LN_ADD_A = {_LN_DMS_OH_ADD_A:.9e}f;
        const float LN_ADD_DEN_A = {_LN_DMS_OH_ADD_DEN_A:.9e}f;
        const float LOG10_E = 0.4342944819032518f;

        uint idx = thread_position_in_grid.x;
        uint ncell = uint(meta_i[0]);
        if (idx >= ncell) return;

        float dt = params_f[0];
        float inv_dt = 1.0f / dt;
        float inv_kb_cm3 = params_f[1];
        float soag_prod = params_f[2];
        float so2_oh_scale = params_f[3];

        float dms = state_tr[uint(DMS_IDX) * ncell + idx] + dt * acc_in[uint(DMS_IDX) * ncell + idx];
        float so2 = state_tr[uint(SO2_IDX) * ncell + idx] + dt * acc_in[uint(SO2_IDX) * ncell + idx];
        float t = tp_in[0 * ncell + idx];
        float p = tp_in[1 * ncell + idx];
        float oh = ox_in[0 * ncell + idx];
        float no3 = ox_in[1 * ncell + idx];

        float n_air = (p * inv_kb_cm3) / t;
        float ln_o2 = log(0.21f * n_air);
        float k1 = 9.6e-12f * exp(-234.0f / t);
        float xd = LN_ADD_DEN_A + 7460.0f / t + ln_o2;
        float log_den = max(0.0f, xd) + log(1.0f + exp(-abs(xd)));
        float k2 = exp(LN_ADD_A + 7810.0f / t + ln_o2 - log_den);

        float k_oh = (k1 + k2) * oh;
        float k_no3 = 1.9e-13f * exp(520.0f / t) * no3;
        float k_dms = k_oh + k_no3;
        float f_so2 = (k1 + 0.75f * k2) / max(k1 + k2, 1.0e-30f);

        float phi_dms = phi_decay_f32(k_dms * dt);
        float dms_lost_oh = dms * k_oh * dt * phi_dms;
        float dms_lost_no3 = dms * k_no3 * dt * phi_dms;
        float dms_lost = dms_lost_oh + dms_lost_no3;

        float so2_from_dms = (dms_lost_oh * f_so2 + dms_lost_no3) * CONV_DMS_SO2;
        float h2so4_from_dms = dms_lost_oh * (1.0f - f_so2) * CONV_DMS_H2SO4;

        float k0 = 4.0e-31f * pow(t / 300.0f, -3.3f);
        float hil = max(k0 * n_air / 2.0e-12f, 1.0e-30f);
        float lg10 = log(hil) * LOG10_E;
        float expo = 1.0f / (1.0f + lg10 * lg10);
        float k_so2 = (k0 * n_air / (1.0f + hil)) * pow(0.45f, expo) * oh * so2_oh_scale;

        float so2_avail = so2 + so2_from_dms;
        float so2_lost = so2_avail * neg_expm1_neg_f32(k_so2 * dt);
        float h2so4_from_so2 = so2_lost * CONV_SO2_H2SO4;

        dq_out[0 * ncell + idx] = -dms_lost * inv_dt;
        dq_out[1 * ncell + idx] = (so2_from_dms - so2_lost) * inv_dt;
        dq_out[2 * ncell + idx] = (h2so4_from_dms + h2so4_from_so2) * inv_dt;
        if (SOAG_IDX >= 0) {{
            dq_out[3 * ncell + idx] = soag_prod * clamp(p / 1.0e5f, 0.0f, 1.0f);
        }}
    """
    kern = mx.fast.metal_kernel(
        name=f"jam_sulfur_gas_n{n_tr}_s{1 if soag_idx >= 0 else 0}",
        input_names=["meta_i", "params_f", "state_tr", "acc_in", "tp_in", "ox_in"],
        output_names=["dq_out"],
        header=_HEADER,
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def run_sulfur_gas_mlx(
    *,
    term: Any,
    vec_state: Any,
    state_tr_mx: Any,
    acc_tr_mx: Any,
    stale_in_jax: set[int],
    mlx_ctx: dict[str, Any],
    tr_idx_map: dict[str, int],
    dyn_diag: dict[str, Any],
    dt_seconds: float,
):
    """Evaluate ``SulfurGasChemistry`` in MLX and update ``acc_tr_mx``."""
    if vec_state.temperature.ndim != 2 or vec_state.temperature.dtype != jnp.float32:
        return None
    if not all(nm in tr_idx_map for nm in ("g_dms", "g_so2", "g_h2so4")):
        return None

    from jcm.physics._mps_staged import accum_tracer_dq_mlx, jax_to_mx

    n_tr, nlev, ncols = state_tr_mx.shape
    ncell = nlev * ncols

    tp_mx = mlx_ctx.get("tp_mx")
    if tp_mx is None:
        tp_j = _pack_tp_jit(vec_state.temperature, dyn_diag["pressure_full"])
        tp_mx = jax_to_mx(tp_j)
        mlx_ctx["tp_mx"] = tp_mx

    ox_mx = mlx_ctx.get("ox_mx")
    if ox_mx is None:
        ox = dyn_diag["oxidants"]
        ox_j = _get_pack_vmr4(nlev, ncols)(ox.oh, ox.no3, ox.o3, ox.h2o2)
        ox_mx = jax_to_mx(ox_j)

    params = term.params.get_value()
    dt_f = float(dt_seconds)

    def _build_sg_pf():
        sp_v = _scalar_f(params.soag_production)
        sc_v = _scalar_f(params.so2_oh_scale)
        arr = mx.array(
            [dt_f, float(1.0e-6 / c.ak), sp_v, sc_v],
            dtype=mx.float32,
        )
        mx.eval(arr)
        return sp_v, arr

    soag_prod, params_f = _cached_sulfur_pack(
        ("sg", dt_f),
        (params.soag_production, params.so2_oh_scale, c.physical_constants),
        _build_sg_pf,
    )
    dms_idx = tr_idx_map["g_dms"]
    so2_idx = tr_idx_map["g_so2"]
    h2_idx = tr_idx_map["g_h2so4"]
    has_soag = "g_soag" in tr_idx_map and soag_prod != 0.0
    soag_idx = tr_idx_map["g_soag"] if has_soag else -1
    n_out = 4 if has_soag else 3

    kern = _get_sulfur_gas_kernel(n_tr, dms_idx, so2_idx, h2_idx, soag_idx)
    meta_i = mx.array([ncell], dtype=mx.int32)
    gx = ((ncell + 255) // 256) * 256
    (dq_mx,) = kern(
        inputs=[meta_i, params_f, state_tr_mx, acc_tr_mx, tp_mx, ox_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_out, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    upd_idx = (
        (dms_idx, so2_idx, h2_idx, soag_idx)
        if has_soag
        else (dms_idx, so2_idx, h2_idx)
    )
    acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, dq_mx, upd_idx)
    stale_in_jax.update(upd_idx)
    return acc_tr_mx


def _get_aqueous_kernel(
    *,
    is_simple: bool,
    has_aq_pair: bool,
    so2_idx: int,
    ph_so4_indices: tuple[int, ...],
    as_num_idx: int,
    cs_num_idx: int,
):
    key = (
        "aqueous",
        is_simple,
        has_aq_pair,
        so2_idx,
        ph_so4_indices,
        as_num_idx,
        cs_num_idx,
    )
    kern = _KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    ph_sum_terms = " + ".join(
        f"(state_tr[{idx}u * ncell + idx] + dt * acc_in[{idx}u * ncell + idx])"
        for idx in ph_so4_indices
    )
    if is_simple:
        chem_body = """
            float rho_s = max(rho, 1.0e-5f);
            float n_air = rho_s * 6.022e20f / mw_air;
            float h2o2_mf = h2o2 / max(n_air, 1.0e-30f);
            float h2o2_as_so2 = h2o2_mf * (64.0643f / mw_air);
            float so2_ox = min(so2_pos, h2o2_as_so2);
            dso4 = rate_scale * so2_ox * conv_so2_so4;
        """
    else:
        chem_body = f"""
            float so4_tot = max({ph_sum_terms}, 0.0f);
            float rho_s = max(rho, 1.0e-5f);
            float qtp1 = 1.0f / temp - (1.0f / 298.0f);
            float lwcl = max(lwc_incloud * rho_s * 1.0e-6f, 1.0e-30f);
            float lwcv = lwc_incloud * rho_s * 1.0e-3f;
            float fac1 = 1.0f / (lwcl * 6.02214179e23f);

            float hp0 = 2.5e-6f + so4_tot * 1000.0f / (max(lwc_incloud, 1.0e-30f) * mw_so4);
            float rk = 8.0e4f * exp(-3650.0f * qtp1) / (0.1f + hp0);
            float rke = rk * fac1;
            float h_so2 = 1.36f * exp(4250.0f * qtp1);
            float pfac = 8.2e-2f * lwcv * temp;
            float p_so2 = h_so2 * pfac;
            float f_so2 = p_so2 / (1.0f + p_so2);
            float h_h2o2 = 9.7e4f * exp(6600.0f * qtp1);
            float p_h2o2 = h_h2o2 * pfac;
            float f_h2o2 = p_h2o2 / (1.0f + p_h2o2);
            float rkh2o2 = rke * f_so2 * f_h2o2;

            float e1 = 1.1e-2f * exp(2300.0f * qtp1);
            float e3 = 1.2e-2f * exp(2010.0f * qtp1);
            float za = p_so2;
            float inv_1pza = 1.0f / (1.0f + za);
            float a21 = 4.39e11f * exp(-4131.0f / temp);
            float a22 = 2.56e3f * exp(-926.0f / temp);
            float ph_o3 = e1 * pfac;
            float f_o3 = ph_o3 / (1.0f + ph_o3);

            float so2m = so2_pos * (rho_s * (6.022e20f / 64.0643f));
            float so4m = so4_tot * (rho_s * 6.022e20f / mw_so4);
            float h2o2m = h2o2;
            float zdt = dt * 0.2f;

            #pragma clang loop unroll(full)
            for (int it = 0; it < 5; ++it) {{
                float q_h = rkh2o2 * h2o2m;
                float so2mh = so2m * exp(-q_h * zdt);
                float dso2h = so2m - so2mh;
                h2o2m = max(h2o2m - dso2h, 0.0f);
                so4m += dso2h;

                float so2l = so2mh * fac1;
                float so4l = so4m * fac1;
                float zb = 2.5e-6f + so4l;
                float zp = 0.5f * ((za * e3 - zb - za * zb) * inv_1pza);
                float zq = -za * e3 * (zb + so2l) * inv_1pza;
                float hp = -zp + sqrt(max(zp * zp - zq, 0.0f));
                float qhp = 1.0f / max(hp, 1.0e-30f);

                float a2 = (a21 + a22 * qhp) * fac1;
                float p_so2b = za * (1.0f + e3 * qhp);
                float f_so2b = p_so2b / (1.0f + p_so2b);
                float q_o = o3 * a2 * f_o3 * f_so2b;
                float so2mo = so2mh * exp(-q_o * zdt);
                so4m += (so2mh - so2mo);
                so2m = so2mo;
            }}
            float so2_rem = so2m * (64.0643f / (6.022e20f * rho_s));
            float dso2tot = clamp(so2_pos - so2_rem, 0.0f, so2_pos);
            dso4 = rate_scale * dso2tot * conv_so2_so4;
        """

    if has_aq_pair:
        split_body = f"""
            float n_as = max(state_tr[{as_num_idx}u * ncell + idx] + dt * acc_in[{as_num_idx}u * ncell + idx], 0.0f);
            float n_cs = max(state_tr[{cs_num_idx}u * ncell + idx] + dt * acc_in[{cs_num_idx}u * ncell + idx], 0.0f);
            bool has_as = (n_as >= 1.0e-3f);
            bool has_cs = (n_cs >= 1.0e-3f);
            bool both = has_as && has_cs;
            float frac_as = both ? (n_as / (n_as + n_cs)) : (has_as ? 1.0f : 0.0f);
            dq_out[0 * ncell + idx] = so2_rate;
            dq_out[1 * ncell + idx] = so4_rate * frac_as;
            dq_out[2 * ncell + idx] = so4_rate * (1.0f - frac_as);
            dq_out[3 * ncell + idx] = ((!has_as) && (!has_cs)) ? (so4_rate * inv_cs_mass) : 0.0f;
        """
    else:
        split_body = """
            dq_out[0 * ncell + idx] = so2_rate;
            dq_out[1 * ncell + idx] = so4_rate;
        """

    n_out = 4 if has_aq_pair else 2
    zero_inactive = "\n            ".join(
        f"dq_out[{k} * ncell + idx] = 0.0f;" for k in range(n_out)
    )

    src = f"""
        uint idx = thread_position_in_grid.x;
        uint ncell = uint(meta_i[0]);
        int cf_stride_ch = meta_i[1];
        if (idx >= ncell) return;

        float cf = clamp(cf_src[uint(cf_stride_ch) * ncell + idx], 0.0f, 1.0f);
        float cf_safe = max(cf, 1.0e-3f);
        float lwc_incloud = max(qc_in[idx], 0.0f) / cf_safe;
        if (!(cf > 0.0f && lwc_incloud > 1.0e-7f)) {{
            {zero_inactive}
            return;
        }}

        float dt = params_f[0];
        float inv_dt = 1.0f / dt;
        float rate_scale = params_f[1];
        float mw_so4 = params_f[2];
        float conv_so2_so4 = params_f[3];
        float conv_so4_so2 = params_f[4];
        float mw_air = params_f[5];
        float inv_cs_mass = params_f[6];

        float so2_pos = max(state_tr[{so2_idx}u * ncell + idx] + dt * acc_in[{so2_idx}u * ncell + idx], 0.0f);
        float temp = tp_in[0 * ncell + idx];
        float rho = rho_in[idx];
        float o3 = max(ox_in[2 * ncell + idx], 0.0f);
        float h2o2 = max(ox_in[3 * ncell + idx], 0.0f);

        float dso4 = 0.0f;
        {chem_body}

        float so4_rate = cf * dso4 * inv_dt;
        float so2_rate = -so4_rate * conv_so4_so2;
        {split_body}
    """
    kern = mx.fast.metal_kernel(
        name=f"jam_aqueous_s{int(is_simple)}_p{int(has_aq_pair)}",
        input_names=[
            "meta_i",
            "params_f",
            "state_tr",
            "acc_in",
            "tp_in",
            "rho_in",
            "ox_in",
            "cf_src",
            "qc_in",
        ],
        output_names=["dq_out"],
        header=_HEADER,
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def run_aqueous_sulfur_mlx(
    *,
    term: Any,
    vec_state: Any,
    state_tr_mx: Any,
    acc_tr_mx: Any,
    stale_in_jax: set[int],
    mlx_ctx: dict[str, Any],
    tr_idx_map: dict[str, int],
    dyn_diag: dict[str, Any],
    dt_seconds: float,
):
    """Evaluate ``AqueousSulfur`` in MLX when ``spec.cloud_borne`` is False."""
    from jcm.physics.aerosol.jam.cloud_borne_store import carry_mode
    from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name

    if (
        vec_state.temperature.ndim != 2
        or vec_state.temperature.dtype != jnp.float32
        or term._spec.cloud_borne
        or carry_mode(term._spec)
        or "g_so2" not in tr_idx_map
    ):
        return None

    ph_names = tuple(mass_name("so4", m) for m in term._ph_modes)
    if not all(nm in tr_idx_map for nm in ph_names):
        return None

    has_aq_pair = term._aqueous_modes is not None
    if has_aq_pair:
        as_short, cs_short = term._aqueous_modes
        req_out = (
            "g_so2",
            mass_name("so4", as_short),
            mass_name("so4", cs_short),
            number_name(cs_short),
        )
        num_names = (number_name(as_short), number_name(cs_short))
        if not all(nm in tr_idx_map for nm in (*req_out, *num_names)):
            return None
        as_num_idx = tr_idx_map[num_names[0]]
        cs_num_idx = tr_idx_map[num_names[1]]
    else:
        fb_nm = mass_name("so4", term._fallback_interstitial)
        if fb_nm not in tr_idx_map:
            return None
        req_out = ("g_so2", fb_nm)
        as_num_idx = -1
        cs_num_idx = -1

    from jcm.physics._mps_staged import accum_tracer_dq_mlx, jax_to_mx

    _, nlev, ncols = state_tr_mx.shape
    ncell = nlev * ncols

    tp_mx = mlx_ctx.get("tp_mx")
    if tp_mx is None:
        tp_j = _pack_tp_jit(vec_state.temperature, dyn_diag["pressure_full"])
        tp_mx = jax_to_mx(tp_j)
        mlx_ctx["tp_mx"] = tp_mx

    rho_mx = mlx_ctx.get("air_density_mx")
    if rho_mx is None:
        rho_mx = jax_to_mx(dyn_diag["air_density"])
        mlx_ctx["air_density_mx"] = rho_mx

    ox_mx = mlx_ctx.get("ox_mx")
    if ox_mx is None:
        ox = dyn_diag["oxidants"]
        ox_j = _get_pack_vmr4(nlev, ncols)(ox.oh, ox.no3, ox.o3, ox.h2o2)
        ox_mx = jax_to_mx(ox_j)

    clouds = dyn_diag["clouds"]
    cld_out3d_mx = mlx_ctx.get("cld_out3d_mx")
    if cld_out3d_mx is not None:
        cf_src_mx = cld_out3d_mx
        cf_ch = 6
    else:
        cf_src_mx = jax_to_mx(clouds.cloud_fraction)[None]
        cf_ch = 0
    qc_mx = jax_to_mx(clouds.qc)

    params = term.params.get_value()
    inv_cs_mass = float(1.0 / (3.25e-15 * (term._mw_so4 / 32.0655)))
    dt_f = float(dt_seconds)

    kern = _get_aqueous_kernel(
        is_simple=(term._scheme == "simple"),
        has_aq_pair=has_aq_pair,
        so2_idx=tr_idx_map["g_so2"],
        ph_so4_indices=tuple(tr_idx_map[nm] for nm in ph_names),
        as_num_idx=as_num_idx,
        cs_num_idx=cs_num_idx,
    )
    meta_i = mx.array([ncell, cf_ch], dtype=mx.int32)

    def _build_aq_pf():
        rs_v = _scalar_f(params.rate_scale)
        arr = mx.array(
            [
                dt_f,
                rs_v,
                float(term._mw_so4),
                float(term._conv_so2_so4),
                float(term._conv_so4_so2),
                float(c.m_air * 1000.0),
                inv_cs_mass,
            ],
            dtype=mx.float32,
        )
        mx.eval(arr)
        return arr

    params_f = _cached_sulfur_pack(
        (
            "aq",
            dt_f,
            float(term._mw_so4),
            float(term._conv_so2_so4),
            float(term._conv_so4_so2),
            inv_cs_mass,
        ),
        (params.rate_scale, c.physical_constants),
        _build_aq_pf,
    )
    gx = ((ncell + 255) // 256) * 256
    (dq_mx,) = kern(
        inputs=[
            meta_i,
            params_f,
            state_tr_mx,
            acc_tr_mx,
            tp_mx,
            rho_mx,
            ox_mx,
            cf_src_mx,
            qc_mx,
        ],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(len(req_out), nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    upd_idx = tuple(tr_idx_map[nm] for nm in req_out)
    acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, dq_mx, upd_idx)
    stale_in_jax.update(upd_idx)
    return acc_tr_mx
