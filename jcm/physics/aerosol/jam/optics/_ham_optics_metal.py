"""Coalesced Apple Silicon Metal kernel for HAM nearest-neighbour Mie-LUT optics.

Fuses per-mode dry/hygroscopic volume computation, per-band volume-mixed complex
refractive index `(m_n, m_k)`, nearest-neighbour 3-D Mie table lookup
(`ham_rad_fitplus` on `sw_fine`, `sw_coarse`, `lw_fine`, `lw_coarse`), dry-mass
gating, mode summation, SSA/asymmetry clamping, lid pressure masking, and layer
optical-depth capping across all SW and LW radiation bands (`1` thread per cell
looping over bands in registers).

Eliminates ~180 separate 3-D `Gather` dispatches and ~30 per-band `vmap` buffer
allocations on `jax-mps`. Used only for concrete (non-traced) float32 forward
execution on `mps` when `optics_diagnostics=False`; traced and diagnostic calls
use `JamOpticsTerm._compute_fields` unchanged.
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

try:
    import mlx.core as mx

    _MLX_AVAILABLE = bool(mx.metal.is_available())
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]
    _MLX_AVAILABLE = False

_KERNEL_CACHE: dict[tuple[int, int, int], Any] = {}
_LUT_CACHE: dict[int, tuple[object, Any, Any, Any, Any, Any]] = {}


def is_available() -> bool:
    """Return True when the MLX Metal runtime is available."""
    return _MLX_AVAILABLE


def _get_lut_mx(ham_packed: Any, ham_tables: Any):
    key = id(ham_packed)
    cached = _LUT_CACHE.get(key)
    if cached is not None and cached[0] is ham_packed:
        return cached[1:]

    sw_f = np.asarray(ham_packed["sw_fine"], dtype=np.float32).reshape(-1)
    sw_c = np.asarray(ham_packed["sw_coarse"], dtype=np.float32).reshape(-1)
    lw_f = np.asarray(ham_packed["lw_fine"], dtype=np.float32).reshape(-1)
    lw_c = np.asarray(ham_packed["lw_coarse"], dtype=np.float32).reshape(-1)

    bounds_rows = []
    for tname in ("sw_fine", "sw_coarse", "lw_fine", "lw_coarse"):
        lut = ham_tables[tname]
        s0, s1, s2 = lut.q_ext.shape
        bounds_rows.append(
            np.array(
                [
                    float(lut.x_min),
                    float(lut.x_max),
                    float(lut.log_x_min),
                    float(lut.log_x_max),
                    float(lut.nr_min),
                    float(lut.nr_max),
                    float(lut.inc_nr),
                    float(lut.ni_min),
                    float(lut.ni_max),
                    float(lut.log_ni_min),
                    float(lut.inc_ni),
                    float(s0),
                    float(s1),
                    float(s2),
                ],
                dtype=np.float32,
            )
        )
    bounds_mx = mx.array(np.concatenate(bounds_rows, axis=0))
    sw_f_mx = mx.array(sw_f)
    sw_c_mx = mx.array(sw_c)
    lw_f_mx = mx.array(lw_f)
    lw_c_mx = mx.array(lw_c)
    mx.eval(bounds_mx, sw_f_mx, sw_c_mx, lw_f_mx, lw_c_mx)
    _LUT_CACHE[key] = (ham_packed, bounds_mx, sw_f_mx, sw_c_mx, lw_f_mx, lw_c_mx)
    return bounds_mx, sw_f_mx, sw_c_mx, lw_f_mx, lw_c_mx


def _get_optics_kernel(n_modes: int, n_sw: int, n_lw: int, n_mass_tr: int):
    key = (n_modes, n_sw, n_lw, n_mass_tr)
    kern = _KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    src = f"""
        const int N_MODES = {n_modes};
        const int N_SW = {n_sw};
        const int N_LW = {n_lw};
        const int N_MASS_TR = {n_mass_tr};
        const float TWO_PI = 6.283185307179586f;
        const float MIN_DRY_R = 1.0e-12f;
        const float TINY_V = 1.0e-30f;
        const float AER_RAD_PMIN = 200.0f;
        const float MAX_LAYER_TAU = 1.0f;

        uint c_idx = thread_position_in_grid.x;
        uint ncell = uint(meta_i[0]);
        if (c_idx >= ncell) return;
        int has_pfull = meta_i[1];

        float col_fac = env_in[0 * ncell + c_idx];
        float keep_f = 1.0f;
        if (has_pfull != 0) {{
            keep_f = (env_in[1 * ncell + c_idx] > AER_RAD_PMIN) ? 1.0f : 0.0f;
        }}

        float vol_tr[N_MASS_TR];
        #pragma clang loop unroll(full)
        for (int t = 0; t < N_MASS_TR; ++t) {{
            vol_tr[t] = mass_tr[uint(t) * ncell + c_idx] * tr_inv_dens[t];
        }}

        float r_w[N_MODES];
        float log_2pi_rw[N_MODES];
        float num_area[N_MODES];
        float v_wat[N_MODES];
        float v_tot[N_MODES];
        bool ok_v[N_MODES];
        bool gate_m[N_MODES];

        #pragma clang loop unroll(full)
        for (int m = 0; m < N_MODES; ++m) {{
            float rw = r_wet_in[uint(m) * ncell + c_idx];
            float rd = r_dry_in[uint(m) * ncell + c_idx];
            float na = max(num_in[uint(m) * ncell + c_idx], 0.0f) * col_fac;
            int t_start = mode_tr_range[m * 4 + 0];
            int t_end = mode_tr_range[m * 4 + 1];
            float v_dry = 0.0f;
            for (int t = t_start; t < t_end; ++t) {{
                v_dry += vol_tr[t];
            }}
            float ratio = rw / max(rd, MIN_DRY_R);
            float g3 = (rd > MIN_DRY_R) ? (ratio * ratio * ratio) : 1.0f;
            float vw = v_dry * max(g3 - 1.0f, 0.0f);
            float vt = v_dry + vw;
            r_w[m] = rw;
            log_2pi_rw[m] = log(max(TWO_PI * rw, TINY_V));
            num_area[m] = na;
            v_wat[m] = vw;
            v_tot[m] = vt;
            ok_v[m] = (vt > TINY_V);
            gate_m[m] = (v_dry > 1.0e-24f);
        }}

        auto lookup_lut = [&](
            int lut_id, float rw, float l2prw, float lam, float log_lam,
            float mr, float mi,
            thread float& q_norm, thread float& ssa_o, thread float& g_o
        ) {{
            const device float* b = lut_bounds + lut_id * 14;
            float x_min = b[0], x_max = b[1], lx_min = b[2], lx_max = b[3];
            float nr_min = b[4], nr_max = b[5], inc_nr = b[6];
            float ni_min = b[7], ni_max = b[8], lni_min = b[9], inc_ni = b[10];
            int s0 = int(b[11]), s1 = int(b[12]), s2 = int(b[13]);

            float x = TWO_PI * rw / lam;
            bool in_rng = (x >= x_min) && (x <= x_max)
                       && (mr >= nr_min) && (mr <= nr_max)
                       && (mi >= ni_min) && (mi <= ni_max);
            if (!in_rng) {{
                q_norm = 0.0f; ssa_o = 0.0f; g_o = 0.0f;
                return;
            }}
            float slx = l2prw - log_lam;
            int ndis = clamp(int(floor(max((slx - lx_min) / (lx_max - lx_min) * float(s0 - 1), 0.0f) + 0.5f)), 0, s0 - 2);
            int nnr = clamp(int(floor(max((mr - nr_min) / inc_nr, 0.0f) + 0.5f)), 0, s1 - 2);
            int nni = clamp(int(floor(max((log(mi) - lni_min) / inc_ni, 0.0f) + 0.5f)), 0, s2 - 2);
            uint fidx = uint((ndis * s1 + nnr) * s2 + nni);
            if (lut_id == 0) {{
                uint i3 = fidx * 3u;
                q_norm = sw_fine[i3 + 0u];
                ssa_o = sw_fine[i3 + 1u];
                g_o = sw_fine[i3 + 2u];
            }} else if (lut_id == 1) {{
                uint i3 = fidx * 3u;
                q_norm = sw_coarse[i3 + 0u];
                ssa_o = sw_coarse[i3 + 1u];
                g_o = sw_coarse[i3 + 2u];
            }} else if (lut_id == 2) {{
                q_norm = lw_fine[fidx];
                ssa_o = 0.0f; g_o = 0.0f;
            }} else {{
                q_norm = lw_coarse[fidx];
                ssa_o = 0.0f; g_o = 0.0f;
            }}
        }};

        // SW bands: ri_sw layout is [band * (n_sp_all * 2) + sp_idx * 2 + (0:n, 1:k)], sp 0 = h2o.
        int n_sp_stride = meta_i[2] * 2;
        for (int b = 0; b < N_SW; ++b) {{
            float lam = sw_lam[b * 2 + 0];
            float log_lam = sw_lam[b * 2 + 1];
            float lam2 = lam * lam;
            const device float* ri_b = ri_sw + b * n_sp_stride;
            float nw = ri_b[0], kw = ri_b[1];

            float aod = 0.0f, scat = 0.0f, gscat = 0.0f;
            #pragma clang loop unroll(full)
            for (int m = 0; m < N_MODES; ++m) {{
                int is_active_mode = mode_tr_range[m * 4 + 2];
                int is_fine = mode_tr_range[m * 4 + 3];
                if (is_active_mode != 0 && gate_m[m]) {{
                    float vn = v_wat[m] * nw;
                    float vk = v_wat[m] * kw;
                    int t_start = mode_tr_range[m * 4 + 0];
                    int t_end = mode_tr_range[m * 4 + 1];
                    for (int t = t_start; t < t_end; ++t) {{
                        int sp_i = tr_sp_idx[t] * 2;
                        vn += vol_tr[t] * ri_b[sp_i + 0];
                        vk += vol_tr[t] * ri_b[sp_i + 1];
                    }}
                    float mr = ok_v[m] ? (vn / v_tot[m]) : 1.5f;
                    float mi = ok_v[m] ? (vk / v_tot[m]) : 1.0e-8f;
                    float qn, ss, gg;
                    lookup_lut(is_fine != 0 ? 0 : 1, r_w[m], log_2pi_rw[m], lam, log_lam, mr, mi, qn, ss, gg);
                    float tau_m = num_area[m] * qn * lam2;
                    float sc_m = tau_m * ss;
                    aod += tau_m;
                    scat += sc_m;
                    gscat += sc_m * gg;
                }}
            }}
            float ssa_b = clamp(scat / max(aod, TINY_V), 0.0f, 1.0f);
            float asy_b = clamp(gscat / max(scat, TINY_V), -1.0f, 1.0f);
            float aod_f = min(aod * keep_f, MAX_LAYER_TAU);
            sw_out[uint((0 * N_SW + b)) * ncell + c_idx] = aod_f;
            sw_out[uint((1 * N_SW + b)) * ncell + c_idx] = ssa_b;
            sw_out[uint((2 * N_SW + b)) * ncell + c_idx] = asy_b;
        }}

        // LW bands: absorption only (ssa_lw = asy_lw = 0).
        for (int b = 0; b < N_LW; ++b) {{
            float lam = lw_lam[b * 2 + 0];
            float log_lam = lw_lam[b * 2 + 1];
            float lam2 = lam * lam;
            const device float* ri_b = ri_lw + b * n_sp_stride;
            float nw = ri_b[0], kw = ri_b[1];

            float aod = 0.0f;
            #pragma clang loop unroll(full)
            for (int m = 0; m < N_MODES; ++m) {{
                int is_active_mode = mode_tr_range[m * 4 + 2];
                int is_fine = mode_tr_range[m * 4 + 3];
                if (is_active_mode != 0 && gate_m[m]) {{
                    float vn = v_wat[m] * nw;
                    float vk = v_wat[m] * kw;
                    int t_start = mode_tr_range[m * 4 + 0];
                    int t_end = mode_tr_range[m * 4 + 1];
                    for (int t = t_start; t < t_end; ++t) {{
                        int sp_i = tr_sp_idx[t] * 2;
                        vn += vol_tr[t] * ri_b[sp_i + 0];
                        vk += vol_tr[t] * ri_b[sp_i + 1];
                    }}
                    float mr = ok_v[m] ? (vn / v_tot[m]) : 1.5f;
                    float mi = ok_v[m] ? (vk / v_tot[m]) : 1.0e-8f;
                    float qn, ss, gg;
                    lookup_lut(is_fine != 0 ? 2 : 3, r_w[m], log_2pi_rw[m], lam, log_lam, mr, mi, qn, ss, gg);
                    aod += num_area[m] * qn * lam2;
                }}
            }}
            lw_aod_out[uint(b) * ncell + c_idx] = min(aod * keep_f, MAX_LAYER_TAU);
        }}
    """
    kern = mx.fast.metal_kernel(
        name=f"ham_lut_optics_m{n_modes}_sw{n_sw}_lw{n_lw}_t{n_mass_tr}",
        input_names=[
            "meta_i",
            "mode_tr_range",
            "tr_sp_idx",
            "tr_inv_dens",
            "sw_lam",
            "lw_lam",
            "ri_sw",
            "ri_lw",
            "lut_bounds",
            "sw_fine",
            "sw_coarse",
            "lw_fine",
            "lw_coarse",
            "mass_tr",
            "r_wet_in",
            "r_dry_in",
            "num_in",
            "env_in",
        ],
        output_names=["sw_out", "lw_aod_out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def run_ham_lut_optics_metal(
    *,
    mass_tr: jax.Array,
    r_wet: jax.Array,
    r_dry: jax.Array,
    number: jax.Array,
    env_in: jax.Array,
    has_pfull: bool,
    ham_packed: Any,
    ham_tables: Any,
    static_meta: dict[str, Any],
) -> tuple[jax.Array, jax.Array]:
    """Run fused SW+LW HAM Mie LUT optics on Metal."""
    n_modes, nlev, ncols = r_wet.shape
    ncell = nlev * ncols
    n_sw = static_meta["n_sw"]
    n_lw = static_meta["n_lw"]
    n_mass_tr = static_meta["n_mass_tr"]

    bounds_mx, sw_f_mx, sw_c_mx, lw_f_mx, lw_c_mx = _get_lut_mx(
        ham_packed, ham_tables
    )
    meta_i = mx.array(
        [ncell, 1 if has_pfull else 0, static_meta["n_sp_all"]],
        dtype=mx.int32,
    )

    mass_mx = (
        mass_tr
        if isinstance(mass_tr, mx.array)
        else mx.array(np.array(mass_tr, copy=False))
    )
    rw_mx = (
        r_wet
        if isinstance(r_wet, mx.array)
        else mx.array(np.array(r_wet, copy=False))
    )
    rd_mx = (
        r_dry
        if isinstance(r_dry, mx.array)
        else mx.array(np.array(r_dry, copy=False))
    )
    num_mx = (
        number
        if isinstance(number, mx.array)
        else mx.array(np.array(number, copy=False))
    )
    env_mx = (
        env_in
        if isinstance(env_in, mx.array)
        else mx.array(np.array(env_in, copy=False))
    )

    kern = _get_optics_kernel(n_modes, n_sw, n_lw, n_mass_tr)
    gx = ((ncell + 127) // 128) * 128
    sw_mx, lw_aod_mx = kern(
        inputs=[
            meta_i,
            static_meta["mode_tr_range_mx"],
            static_meta["tr_sp_idx_mx"],
            static_meta["tr_inv_dens_mx"],
            static_meta["sw_lam_mx"],
            static_meta["lw_lam_mx"],
            static_meta["ri_sw_mx"],
            static_meta["ri_lw_mx"],
            bounds_mx,
            sw_f_mx,
            sw_c_mx,
            lw_f_mx,
            lw_c_mx,
            mass_mx,
            rw_mx,
            rd_mx,
            num_mx,
            env_mx,
        ],
        grid=(gx, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(3, n_sw, nlev, ncols), (n_lw, nlev, ncols)],
        output_dtypes=[mx.float32, mx.float32],
    )
    mx.eval(sw_mx, lw_aod_mx)
    return (
        jax.device_put(np.array(sw_mx, copy=False)),
        jax.device_put(np.array(lw_aod_mx, copy=False)),
    )
