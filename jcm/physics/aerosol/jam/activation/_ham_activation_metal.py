"""Coalesced Apple Silicon Metal kernel for HAM-ARG aerosol activation.

Fuses `ham_updraft`, `ham_updraft_mean`, and `ham_arg_fractions` across all
updraft velocity PDF bins (`jw = 0 .. n_w - 1`) in GPU registers (`1` thread per
grid cell), avoiding `O(n_w * n_cells)` intermediate global memory allocations
(`~70 MB` per tensor at T63L47 with 20 PDF bins) and evaluating only the taken
Cody rational-Chebyshev branch in `_m7_cumulative_normal`.

Used only for concrete (non-traced) forward execution on `mps`; `@jax.jit`,
`jax.grad`, and non-Metal backends use pure JAX in `ham_activation.py`.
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

_KERNEL_CACHE: dict[int, Any] = {}

_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline float m7_ccum_f32(float x) {
    const float ZEPS = 2.22044605e-16f;
    const float CN_EPS = 1.11022302e-16f;
    float y = fabs(x);
    if (y > 14.0f) {
        return (x > 0.0f) ? 0.0f : 1.0f;
    }
    float ccum;
    if (y <= 0.66291f) {
        float xsq = (x * x > CN_EPS) ? (x * x) : 0.0f;
        float xnum = 6.56823379e-2f * xsq;
        float xden = xsq;
        xnum = fma(xnum + 2.23525204e0f, xsq, 0.0f);
        xden = fma(xden + 4.72025819e1f, xsq, 0.0f);
        xnum = fma(xnum + 1.61028231e2f, xsq, 0.0f);
        xden = fma(xden + 9.76098552e2f, xsq, 0.0f);
        xnum = fma(xnum + 1.06768949e3f, xsq, 0.0f);
        xden = fma(xden + 1.02609322e4f, xsq, 0.0f);
        float central = x * (xnum + 1.81549813e4f) / (xden + 4.55077893e4f);
        ccum = 0.5f - central;
    } else if (y <= 5.656854248f) {
        float xnum = 1.07655768e-8f * y;
        float xden = y;
        xnum = (xnum + 3.98941512e-1f) * y; xden = (xden + 2.22666880e1f) * y;
        xnum = (xnum + 8.88314979e0f) * y;  xden = (xden + 2.35387902e2f) * y;
        xnum = (xnum + 9.35066561e1f) * y;  xden = (xden + 1.51937760e3f) * y;
        xnum = (xnum + 5.97270276e2f) * y;  xden = (xden + 6.48555830e3f) * y;
        xnum = (xnum + 2.49453759e3f) * y;  xden = (xden + 1.86155716e4f) * y;
        xnum = (xnum + 6.84819045e3f) * y;  xden = (xden + 3.49009527e4f) * y;
        xnum = (xnum + 1.16026514e4f) * y;  xden = (xden + 3.89120033e4f) * y;
        float fraction = (xnum + 9.84271484e3f) / (xden + 1.96854297e4f);
        float truncated = trunc(y * 16.0f) * 0.0625f;
        float delta = (y - truncated) * (y + truncated);
        float tail = exp(-truncated * truncated * 0.5f) * exp(-delta * 0.5f) * fraction;
        ccum = (x > 0.0f) ? tail : (1.0f - tail);
    } else {
        float xsq = 1.0f / (x * x);
        float xnum = 2.30734418e-2f * xsq;
        float xden = xsq;
        xnum = (xnum + 2.15898534e-1f) * xsq; xden = (xden + 1.28426010e0f) * xsq;
        xnum = (xnum + 1.27401161e-1f) * xsq; xden = (xden + 4.68238212e-1f) * xsq;
        xnum = (xnum + 2.22352779e-2f) * xsq; xden = (xden + 6.59881379e-2f) * xsq;
        xnum = (xnum + 1.42161919e-3f) * xsq; xden = (xden + 3.78239633e-3f) * xsq;
        float fraction = xsq * (xnum + 2.91128750e-5f) / (xden + 7.29751555e-5f);
        fraction = (3.98942280e-1f - fraction) / y;
        float truncated = trunc(x * 16.0f) * 0.0625f;
        float delta = (x - truncated) * (x + truncated);
        float tail = exp(-truncated * truncated * 0.5f) * exp(-delta * 0.5f) * fraction;
        ccum = (x > 0.0f) ? tail : (1.0f - tail);
    }
    return (ccum < ZEPS) ? 0.0f : ccum;
}

inline float ham_logtail_f32(float r_dry, float rc, float ln_sig, float mass_factor) {
    const float ZEPS = 2.22044605e-16f;
    if (!(r_dry > ZEPS)) {
        return 0.0f;
    }
    if (!(rc > ZEPS)) {
        return 1.0f;
    }
    float cmr = r_dry * mass_factor;
    float zt = (log(rc) - log(cmr)) / ln_sig;
    return m7_ccum_f32(zt);
}
"""


def is_available() -> bool:
    """Return True when the MLX Metal runtime is available."""
    return _MLX_AVAILABLE


def has_tracer(*trees: Any) -> bool:
    """Return True if any leaf in `trees` is a JAX Tracer."""
    for tree in trees:
        if tree is None:
            continue
        for leaf in jax.tree_util.tree_leaves(tree):
            if isinstance(leaf, jax.core.Tracer):
                return True
    return False


def _get_ham_arg_kernel(n_act: int, n_modes: int, active_indices: tuple[int, ...]):
    key = (n_act, n_modes, active_indices)
    kern = _KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    inactive_indices = tuple(i for i in range(n_modes) if i not in active_indices)
    act_idx_str = ", ".join(str(i) for i in active_indices)
    zero_inact_lines = "\n".join(
        f"        frac_out[(0 * N_MODES + {i}) * n_cells + idx] = 0.0f;\n"
        f"        frac_out[(1 * N_MODES + {i}) * n_cells + idx] = 0.0f;"
        for i in inactive_indices
    )

    src = f"""
        const int K_ACT = {n_act};
        const int N_MODES = {n_modes};
        const int ACT_IDX[K_ACT] = {{{act_idx_str}}};
        uint idx = thread_position_in_grid.x;
        uint n_cells = uint(meta_i[0]);
        if (idx >= n_cells) return;

        int is_pdf = meta_i[1];
        int n_w = meta_i[2];

        const float ZEPS = 2.22044605e-16f;
        const float RGAS = 8.314472f;
        const float AMW = 18.0154e-3f;
        const float AMD = 28.970e-3f;
        const float GRAV = 9.80665f;
        const float CPD = 1004.64f;
        const float RHOH2O = 1000.0f;
        const float ALV = 2.5008e6f;
        const float TMELT = 273.15f;
        const float CTHOMI = 238.15f;
        const float PI = 3.14159265358979323846f;
        const float INV_SQRT_2PI = 0.3989422804f;

        float w_min = params_f[0];
        float fact_tke = params_f[1];
        float w_sigma_min = params_f[2];
        float w_scale = params_f[3];
        float aero_scale = params_f[4];

        float t = cell_in[0 * n_cells + idx];
        float p = cell_in[1 * n_cells + idx];
        float q = cell_in[2 * n_cells + idx];
        float esw = cell_in[3 * n_cells + idx];
        float tke = cell_in[4 * n_cells + idx];
        float omega = cell_in[5 * n_cells + idx];
        float rho = cell_in[6 * n_cells + idx];

        float tke_nonneg = max(tke, 0.0f);
        bool scale_ok = (w_scale > 0.0f);
        float eff_scale = (is_pdf != 0) ? (scale_ok ? w_scale : 1.0f) : w_scale;

        float w_large = (-omega / (GRAV * rho)) * eff_scale;
        float w_single = 0.0f;
        float sigma_w = 1.0f;
        float bin_width = 0.0f;

        if (is_pdf == 0) {{
            float sqrt_tke = (tke_nonneg > 0.0f) ? sqrt(tke_nonneg) : 0.0f;
            float w_turb = fact_tke * sqrt_tke * w_scale;
            w_single = max(w_min, w_large + w_turb);
        }} else {{
            float sqrt_23tke = (tke_nonneg > 0.0f) ? sqrt((2.0f / 3.0f) * tke_nonneg) : 0.0f;
            sigma_w = max(w_sigma_min, sqrt_23tke) * eff_scale;
            bin_width = 4.0f * sigma_w / float(n_w);
        }}

        // Updraft mean (always computed even when outer_ok is false).
        float updraft_mean = 0.0f;
        if (is_pdf == 0) {{
            updraft_mean = w_single;
        }} else if (scale_ok) {{
            float w_sum = 0.0f;
            float wt_sum = 0.0f;
            float inv_sig = INV_SQRT_2PI / sigma_w;
            float inv_2sig2 = 0.5f / (sigma_w * sigma_w);
            for (int jw = 0; jw < n_w; ++jw) {{
                float wj = (float(jw) + 0.5f) * bin_width;
                float diff = wj - w_large;
                float pw = inv_sig * exp(-diff * diff * inv_2sig2);
                if (wj > ZEPS) {{
                    w_sum += wj * pw;
                    wt_sum += pw;
                }}
            }}
            updraft_mean = (wt_sum > 0.0f) ? (w_sum / wt_sum) : 0.0f;
        }}

        float r_m[K_ACT];
        float n_m[K_ACT];
        float a_m[K_ACT];
        float b_m[K_ACT];
        float n_total = 0.0f;
        for (int m = 0; m < K_ACT; ++m) {{
            r_m[m] = mode_in[(0 * K_ACT + m) * n_cells + idx];
            n_m[m] = mode_in[(1 * K_ACT + m) * n_cells + idx];
            a_m[m] = mode_in[(2 * K_ACT + m) * n_cells + idx];
            b_m[m] = mode_in[(3 * K_ACT + m) * n_cells + idx];
            n_total += n_m[m];
        }}

        bool outer_ok = ((n_w > 1) || ((is_pdf == 0 ? w_single : (scale_ok ? 0.5f * bin_width : 0.0f)) > ZEPS))
                        && (q > ZEPS) && (t > CTHOMI);
        if (is_pdf != 0 && !scale_ok) {{
            // With w_scale <= 0 on PDF path, w and pwpdf are zeroed -> bot == 0 -> all fractions 0.
            outer_ok = false;
        }}

        if (!outer_ok) {{
            cell_out[0 * n_cells + idx] = 0.0f;
            cell_out[1 * n_cells + idx] = 0.0f;
            cell_out[2 * n_cells + idx] = updraft_mean;
            for (int m = 0; m < N_MODES; ++m) {{
                frac_out[(0 * N_MODES + m) * n_cells + idx] = 0.0f;
                frac_out[(1 * N_MODES + m) * n_cells + idx] = 0.0f;
            }}
            return;
        }}

        float zdif = 0.211e-4f * pow(t / TMELT, 1.94f) * (101325.0f / p);
        float zxv = q * (AMD / AMW);
        float zka = (5.69f + 0.017f * (t - 273.15f)) * 1.0e-5f;
        float zkv = (3.78f + 0.020f * (t - 273.15f)) * 1.0e-5f;
        float zk = zka * (1.0f - (1.17f - 1.02f * zkv / zka) * zxv) * 418.68f;

        float zgrowth = 1.0f / (
            (RHOH2O * RGAS * t) / (esw * zdif * AMW)
            + (ALV * RHOH2O / (zk * t)) * (ALV * AMW / (RGAS * t) - 1.0f)
        );
        float zalpha = (GRAV * AMW * ALV) / (CPD * RGAS * t * t) - (GRAV * AMD) / (RGAS * t);
        float zgamma = (RGAS * t) / (esw * AMW) + (AMW * ALV * ALV) / (CPD * p * AMD * t);
        float denom_gamma = 2.0f * PI * RHOH2O * zgamma;
        float alpha_over_g = zalpha / zgrowth;

        bool mask1[K_ACT];
        float sm_m[K_ACT];
        float sm_safe[K_ACT];
        float inv_sm2[K_ACT];
        float inv_denom_n[K_ACT];
        float ln_sig[K_ACT];
        float f_co[K_ACT];
        float g_co[K_ACT];
        float mass_fac[K_ACT];
        float top_num[K_ACT];
        float top_mass[K_ACT];

        for (int m = 0; m < K_ACT; ++m) {{
            ln_sig[m] = mode_consts[m * 4 + 0];
            f_co[m] = mode_consts[m * 4 + 1];
            g_co[m] = mode_consts[m * 4 + 2];
            mass_fac[m] = mode_consts[m * 4 + 3];
            top_num[m] = 0.0f;
            top_mass[m] = 0.0f;

            bool ok_m = (n_m[m] > ZEPS) && (r_m[m] > 1.0e-9f) && (a_m[m] > ZEPS) && (b_m[m] > ZEPS);
            mask1[m] = ok_m;
            if (ok_m) {{
                float ratio_ar = a_m[m] / (3.0f * r_m[m]);
                float sm = (2.0f / sqrt(b_m[m])) * ratio_ar * sqrt(ratio_ar);
                sm_m[m] = sm;
                sm_safe[m] = sm;
                inv_sm2[m] = 1.0f / (sm * sm);
                inv_denom_n[m] = 1.0f / (denom_gamma * n_m[m]);
            }} else {{
                sm_m[m] = 0.0f;
                sm_safe[m] = 1.0f;
                inv_sm2[m] = 1.0f;
                inv_denom_n[m] = 0.0f;
            }}
        }}

        float bot = 0.0f;
        float inv_sig = (is_pdf != 0) ? (INV_SQRT_2PI / sigma_w) : 1.0f;
        float inv_2sig2 = (is_pdf != 0) ? (0.5f / (sigma_w * sigma_w)) : 0.0f;

        for (int jw = 0; jw < n_w; ++jw) {{
            float wj;
            float pw;
            if (is_pdf == 0) {{
                wj = w_single;
                pw = 1.0f;
            }} else {{
                wj = (float(jw) + 0.5f) * bin_width;
                float diff = wj - w_large;
                pw = inv_sig * exp(-diff * diff * inv_2sig2);
            }}
            bot += pw;

            float aw = alpha_over_g * wj;
            float sqrt_aw = (aw > 0.0f) ? sqrt(aw) : 0.0f;
            float aw_pow15 = aw * sqrt_aw;
            bool pw_ok = (wj > ZEPS);

            float inv_smax2 = 0.0f;
            if (pw_ok) {{
                for (int m = 0; m < K_ACT; ++m) {{
                    if (mask1[m]) {{
                        float zxi = (2.0f / 3.0f) * a_m[m] * sqrt_aw;
                        float zeta = aw_pow15 * inv_denom_n[m];
                        float zeta_safe = (zeta > ZEPS) ? zeta : 1.0f;
                        float r1 = zxi / zeta_safe;
                        float t1 = f_co[m] * r1 * sqrt(max(r1, 0.0f));
                        float z3 = zeta + 3.0f * zxi;
                        float z3_safe = (z3 > ZEPS) ? z3 : 1.0f;
                        float r2 = (sm_safe[m] * sm_safe[m]) / z3_safe;
                        float r2_pos = max(r2, 0.0f);
                        float t2 = g_co[m] * sqrt(r2_pos * sqrt(r2_pos));
                        inv_smax2 += (t1 + t2) * inv_sm2[m];
                    }}
                }}
            }}

            bool smax_ok = (inv_smax2 > ZEPS);
            float smax = smax_ok ? rsqrt(inv_smax2) : 0.0f;

            for (int m = 0; m < K_ACT; ++m) {{
                bool mask2 = smax_ok && (sm_m[m] > ZEPS) && mask1[m];
                float rc = mask2 ? (r_m[m] * pow(sm_safe[m] / smax, 2.0f / 3.0f)) : 1.0f;
                float fn = ham_logtail_f32(r_m[m], rc, ln_sig[m], 1.0f);
                float fm = ham_logtail_f32(r_m[m], rc, ln_sig[m], mass_fac[m]);
                top_num[m] += fn * pw;
                top_mass[m] += fm * pw;
            }}
        }}

        bool bot_ok_num = (bot > ZEPS);
        bool bot_ok_mass = (bot > 0.0f);
        float cdnc_raw = 0.0f;
{zero_inact_lines}
        for (int m = 0; m < K_ACT; ++m) {{
            float nf = bot_ok_num ? (top_num[m] / bot) : 0.0f;
            float mf = bot_ok_mass ? (top_mass[m] / bot) : 0.0f;
            int out_m = ACT_IDX[m];
            frac_out[(0 * N_MODES + out_m) * n_cells + idx] = nf;
            frac_out[(1 * N_MODES + out_m) * n_cells + idx] = mf;
            cdnc_raw += nf * n_m[m];
        }}
        float cdncact = cdnc_raw * aero_scale;
        float act_frac = (n_total > 0.0f) ? (cdncact / n_total) : 0.0f;
        cell_out[0 * n_cells + idx] = cdncact;
        cell_out[1 * n_cells + idx] = act_frac;
        cell_out[2 * n_cells + idx] = updraft_mean;
    """
    kern = mx.fast.metal_kernel(
        name=f"ham_arg_pdf_k{n_act}_m{n_modes}",
        input_names=["meta_i", "params_f", "mode_consts", "cell_in", "mode_in"],
        output_names=["cell_out", "frac_out"],
        header=_HEADER,
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def run_ham_arg_metal(
    *,
    cell_stack: jax.Array,
    mode_stack: jax.Array,
    cell_shape: tuple[int, ...],
    w_min: jax.Array | float,
    fact_tke: jax.Array | float,
    w_sigma_min: jax.Array | float,
    w_scale: jax.Array | float,
    aero_scale: jax.Array | float,
    n_modes: int,
    active_indices: tuple[int, ...],
    sigma_g: tuple[float, ...],
    cmedr2mmedr: tuple[float, ...],
    n_pdf_bins: int | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Execute HAM-ARG activation on Metal and return JAX arrays."""
    n_cells = int(np.prod(cell_shape))
    n_act = len(active_indices)

    is_pdf = 0 if n_pdf_bins is None else 1
    n_w = 1 if n_pdf_bins is None else int(n_pdf_bins)
    meta_i = mx.array([n_cells, is_pdf, n_w], dtype=mx.int32)
    params_f = mx.array(
        [
            float(w_min),
            float(fact_tke),
            float(w_sigma_min),
            float(w_scale),
            float(aero_scale),
        ],
        dtype=mx.float32,
    )
    m_consts = []
    for idx in active_indices:
        lns = float(np.log(sigma_g[idx]))
        m_consts.extend(
            [
                lns,
                float(0.5 * np.exp(2.5 * lns * lns)),
                float(1.0 + 0.25 * lns),
                float(cmedr2mmedr[idx]),
            ]
        )
    mode_consts_mx = mx.array(m_consts, dtype=mx.float32)

    cell_in_mx = (
        cell_stack
        if isinstance(cell_stack, mx.array)
        else mx.array(np.asarray(cell_stack))
    )
    mode_in_mx = (
        mode_stack
        if isinstance(mode_stack, mx.array)
        else mx.array(np.asarray(mode_stack))
    )

    kern = _get_ham_arg_kernel(n_act, n_modes, active_indices)
    gx = ((n_cells + 255) // 256) * 256
    cell_out_mx, frac_out_mx = kern(
        inputs=[meta_i, params_f, mode_consts_mx, cell_in_mx, mode_in_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(3, n_cells), (2, n_modes, n_cells)],
        output_dtypes=[mx.float32, mx.float32],
    )
    mx.eval(cell_out_mx, frac_out_mx)

    cell_out_j = jax.device_put(np.array(cell_out_mx, copy=False)).reshape(
        (3,) + cell_shape
    )
    frac_out_j = jax.device_put(np.array(frac_out_mx, copy=False)).reshape(
        (2, n_modes) + cell_shape
    )
    return (
        cell_out_j[0],
        cell_out_j[1],
        cell_out_j[2],
        frac_out_j[0],
        frac_out_j[1],
    )


_KOEHLER_KERN_CACHE: dict[tuple, Any] = {}


def build_koehler_mode_stack_mlx(
    *,
    state_tr_mx: Any,
    acc_tr_mx: Any,
    jam_mx: Any,
    cell_in_mx: Any,
    dt_f: float,
    active_indices: tuple[int, ...],
    mode_sp_specs: tuple[tuple[tuple[int, float, float], ...], ...],
) -> Any:
    """Compute ``(4, n_act, n_cells)`` ``(r_dry, num_vol, A, B)`` directly in MLX."""
    _, nlev, ncols = state_tr_mx.shape
    n_cells = nlev * ncols
    n_act = len(active_indices)
    key = (active_indices, mode_sp_specs)
    kern = _KOEHLER_KERN_CACHE.get(key)
    if kern is None:
        blocks = []
        for pos, (m_idx, sp_list) in enumerate(
            zip(active_indices, mode_sp_specs, strict=True)
        ):
            lines = [
                f"float r_d = jam_in[(0 * N_MODES + {m_idx}) * n_cells + idx];",
                f"float n_v = jam_in[(5 * N_MODES + {m_idx}) * n_cells + idx] * rho;",
                "float msum = 0.0f;",
            ]
            for sp_i, (tr_idx, _, _) in enumerate(sp_list):
                lines.append(
                    f"float m_{sp_i} = max(state_tr[{tr_idx}u * n_cells + idx] + dt * acc_tr[{tr_idx}u * n_cells + idx], 0.0f);"
                )
                lines.append(f"msum += m_{sp_i};")
            lines.append("bool has_m = (msum > ZEPS);")
            lines.append("float inv_msum = has_m ? (1.0f / msum) : 0.0f;")
            lines.append("float sumtop = 0.0f;")
            lines.append("float sumbot = 0.0f;")
            for sp_i, (_, top_coef, inv_dens) in enumerate(sp_list):
                if top_coef > 0.0:
                    lines.append(
                        f"float mf_{sp_i} = m_{sp_i} * inv_msum;"
                        f" sumtop += m_{sp_i} * {top_coef:.9e}f * mf_{sp_i};"
                        f" sumbot += m_{sp_i} * {inv_dens:.9e}f;"
                    )
            lines.extend(
                [
                    "bool ok_b = (sumbot > ZEPS);",
                    "float b_val = ok_b ? ((AMW * sumtop) / (RHOH2O * sumbot)) : 0.0f;",
                    "float a_val = ok_b ? (A_FAC / temp) : 0.0f;",
                    f"mode_out[(0 * K_ACT + {pos}) * n_cells + idx] = r_d;",
                    f"mode_out[(1 * K_ACT + {pos}) * n_cells + idx] = n_v;",
                    f"mode_out[(2 * K_ACT + {pos}) * n_cells + idx] = a_val;",
                    f"mode_out[(3 * K_ACT + {pos}) * n_cells + idx] = b_val;",
                ]
            )
            blocks.append("{\n            " + "\n            ".join(lines) + "\n        }")

        body = "\n        ".join(blocks)
        src = f"""
            const int K_ACT = {n_act};
            const int N_MODES = int(meta_k[1]);
            const float ZEPS = 2.22044605e-16f;
            const float AMW = 18.0154e-3f;
            const float RHOH2O = 1000.0f;
            const float A_FAC = 2.0f * 75.0e-3f * 18.0154e-3f / (1000.0f * 8.314472f);

            uint idx = thread_position_in_grid.x;
            uint n_cells = uint(meta_k[0]);
            if (idx >= n_cells) return;

            float dt = dt_arr[0];
            float temp = cell_in[0u * n_cells + idx];
            float rho  = cell_in[6u * n_cells + idx];

            {body}
        """
        kern = mx.fast.metal_kernel(
            name=f"ham_koehler_mode_k{n_act}",
            input_names=["meta_k", "dt_arr", "state_tr", "acc_tr", "jam_in", "cell_in"],
            output_names=["mode_out"],
            header="#include <metal_stdlib>\nusing namespace metal;\n",
            source=src,
        )
        _KOEHLER_KERN_CACHE[key] = kern

    n_modes = int(jam_mx.shape[1])
    gx = ((n_cells + 255) // 256) * 256
    meta_k = mx.array([n_cells, n_modes], dtype=mx.int32)
    dt_arr = mx.array([float(dt_f)], dtype=mx.float32)
    (mode_out_mx,) = kern(
        inputs=[meta_k, dt_arr, state_tr_mx, acc_tr_mx, jam_mx, cell_in_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(4, n_act, n_cells)],
        output_dtypes=[mx.float32],
    )
    return mode_out_mx


_ACT_PARAM_CACHE: dict[tuple[Any, ...], tuple[tuple[Any, ...], Any, Any, float, Any, Any]] = {}


def _scalar_f(x: Any) -> float:
    if isinstance(x, (bool, int, float, np.number, np.bool_)):
        return float(x)
    return float(np.asarray(x))


def run_ham_arg_mlx(
    *,
    cell_in_mx: Any,
    mode_in_mx: Any,
    cell_shape: tuple[int, ...],
    w_min: jax.Array | float,
    fact_tke: jax.Array | float,
    w_sigma_min: jax.Array | float,
    w_scale: jax.Array | float,
    aero_scale: jax.Array | float,
    n_modes: int,
    active_indices: tuple[int, ...],
    sigma_g: tuple[float, ...],
    cmedr2mmedr: tuple[float, ...],
    n_pdf_bins: int | None,
    mps_dev: Any,
    need_jax_frac: bool = True,
    mlx_out3d_accum: dict[str, Any] | None = None,
    defer_jax_cell: bool = False,
    ph_3d: Any = None,
):
    """Run HAM-ARG PDF kernel on MLX inputs and return ``(JAX outputs..., frac_3d_mx)``."""
    n_cells = int(np.prod(cell_shape))
    n_act = len(active_indices)
    is_pdf = 0 if n_pdf_bins is None else 1
    n_w = 1 if n_pdf_bins is None else int(n_pdf_bins)
    meta_i = mx.array([n_cells, is_pdf, n_w], dtype=mx.int32)
    refs = (w_min, fact_tke, w_sigma_min, w_scale, aero_scale)
    pkey = (
        n_modes,
        active_indices,
        sigma_g,
        cmedr2mmedr,
        *(id(v) for v in refs),
    )
    pcached = _ACT_PARAM_CACHE.get(pkey)
    if pcached is not None and all(a is b for a, b in zip(pcached[0], refs)):
        params_f, mode_consts_mx, scale_f, scale_j, z_frac = pcached[1:]
    else:
        scale_f = _scalar_f(aero_scale)
        params_f = mx.array(
            [
                _scalar_f(w_min),
                _scalar_f(fact_tke),
                _scalar_f(w_sigma_min),
                _scalar_f(w_scale),
                scale_f,
            ],
            dtype=mx.float32,
        )
        m_consts = []
        for idx in active_indices:
            lns = float(np.log(sigma_g[idx]))
            m_consts.extend(
                [
                    lns,
                    float(0.5 * np.exp(2.5 * lns * lns)),
                    float(1.0 + 0.25 * lns),
                    float(cmedr2mmedr[idx]),
                ]
            )
        mode_consts_mx = mx.array(m_consts, dtype=mx.float32)
        mx.eval(params_f, mode_consts_mx)
        scale_j = jax.device_put(np.float32(scale_f), mps_dev)
        z_frac = jax.device_put(
            np.zeros((n_modes, 1, 1), dtype=np.float32), mps_dev
        )
        if len(_ACT_PARAM_CACHE) >= 8:
            _ACT_PARAM_CACHE.clear()
        _ACT_PARAM_CACHE[pkey] = (
            refs,
            params_f,
            mode_consts_mx,
            scale_f,
            scale_j,
            z_frac,
        )
    kern = _get_ham_arg_kernel(n_act, n_modes, active_indices)
    gx = ((n_cells + 255) // 256) * 256
    cell_out_mx, frac_out_mx = kern(
        inputs=[meta_i, params_f, mode_consts_mx, cell_in_mx, mode_in_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(3, n_cells), (2, n_modes, n_cells)],
        output_dtypes=[mx.float32, mx.float32],
    )
    frac_3d_mx = frac_out_mx.reshape((2, n_modes) + cell_shape)
    cdncact_mx = cell_out_mx[0].reshape(cell_shape)
    if mlx_out3d_accum is not None:
        act_2_mx = cell_out_mx[0:2].reshape((2,) + cell_shape)
        prev_act = mlx_out3d_accum.get("act_3d")
        mlx_out3d_accum["act_3d"] = (
            act_2_mx if prev_act is None else (prev_act + act_2_mx)
        )
    if defer_jax_cell and not need_jax_frac and ph_3d is not None:
        return (
            ph_3d,
            ph_3d,
            ph_3d,
            z_frac,
            z_frac,
            frac_3d_mx,
            cdncact_mx,
            scale_f,
            scale_j,
        )
    mx.eval(cell_out_mx, frac_3d_mx)
    cell_out_j = jax.device_put(
        np.array(cell_out_mx, copy=False), mps_dev
    )
    c0_j, c1_j, c2_j = _unpack_cell3_jit(cell_out_j, cell_shape)
    if need_jax_frac:
        frac_out_j = jax.device_put(np.array(frac_3d_mx, copy=False), mps_dev)
        n_frac_j, m_frac_j = _unpack_frac2_jit(frac_out_j)
    else:
        n_frac_j = m_frac_j = z_frac
    return (
        c0_j,
        c1_j,
        c2_j,
        n_frac_j,
        m_frac_j,
        frac_3d_mx,
        cdncact_mx,
        scale_f,
        scale_j,
    )


def _unpack_cell3_jit(cell_out_j, cell_shape: tuple[int, ...]):
    fn = _KOEHLER_KERN_CACHE.get(("unpack_c3", cell_shape))
    if fn is None:

        @jax.jit
        def _fn(arr):
            r = arr.reshape((3,) + cell_shape)
            return r[0], r[1], r[2]

        _KOEHLER_KERN_CACHE[("unpack_c3", cell_shape)] = _fn
        fn = _fn
    return fn(cell_out_j)


@jax.jit
def _unpack_frac2_jit(frac_out_j):
    return frac_out_j[0], frac_out_j[1]
