"""Coalesced Apple Silicon Metal kernel for Hines (1997) non-orographic GWD.

Executes one GPU thread per atmospheric column (`ncols`), fusing the
Brunt-Vaisala profile and log-sigma smoother, 8-azimuth wind projection,
upward Doppler-spread cutoff-wavenumber sweep, multi-pass 1-2-1 vertical
smoother, momentum-flux divergence, and wave-dissipation heating in a single
Metal dispatch without `(ncols, nlev)` transposes or `unroll=47` XLA scans.

Used only for concrete `float32` forward execution on `mps`; traced calls
(`jax.jit`, `jax.grad`, `jax.vmap`) and non-Metal backends execute pure JAX.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jcm import constants as _c

try:
    import mlx.core as mx

    _MLX_AVAILABLE = bool(mx.metal.is_available())
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]
    _MLX_AVAILABLE = False

_HINES_KERNEL_CACHE: dict[tuple[int, int, int], Any] = {}
_HINES_PREP_CACHE: dict[int, Any] = {}
_HINES_POST_CACHE: dict[int, Any] = {}

_HINES_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline float sqrt_dead_f32(float x) {
    return (x <= 0.0f) ? 0.0f : sqrt(x);
}

inline float cbrt_pos_f32(float x) {
    return (x <= 0.0f) ? 0.0f : powr(x, 1.0f / 3.0f);
}

inline void project_winds_8_f32(
    float u_in, float v_in,
    thread float& az0, thread float& az1, thread float& az2, thread float& az3,
    thread float& az4, thread float& az5, thread float& az6, thread float& az7
) {
    const float UMIN = 0.001f;
    const float COS_PI_4 = 0.7071067811865475244f;
    float u = (fabs(u_in) < UMIN) ? copysign(UMIN, u_in) : u_in;
    float v = (fabs(v_in) < UMIN) ? copysign(UMIN, v_in) : v_in;
    float vpu = v + u;
    vpu = (fabs(vpu) < UMIN) ? copysign(UMIN, vpu) : vpu;
    float vmu = v - u;
    vmu = (fabs(vmu) < UMIN) ? copysign(UMIN, vmu) : vmu;
    az0 = u;
    az1 = COS_PI_4 * vpu;
    az2 = v;
    az3 = COS_PI_4 * vmu;
    az4 = -az0;
    az5 = -az1;
    az6 = -az2;
    az7 = -az3;
}

inline void rms_8_f32(
    float s0, float s1, float s2, float s3,
    float s4, float s5, float s6, float s7,
    thread float& sigma_t,
    thread float& sa0, thread float& sa1, thread float& sa2, thread float& sa3
) {
    float sum_odd = (s0 + s2 + s4 + s6) * 0.5f;
    float sum_even = (s1 + s3 + s5 + s7) * 0.5f;
    sa0 = sqrt_dead_f32(s0 + s4 + sum_even);
    sa1 = sqrt_dead_f32(s1 + s5 + sum_odd);
    sa2 = sqrt_dead_f32(s2 + s6 + sum_even);
    sa3 = sqrt_dead_f32(s3 + s7 + sum_odd);
    sigma_t = sqrt_dead_f32(s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7);
}

inline float trial_cutoff_f32(float bv_launch, float denom, float running_min) {
    if (denom == 0.0f) return running_min;
    float trial = bv_launch / denom;
    if ((trial > 0.0f) && (trial < running_min)) {
        return trial;
    }
    return running_min;
}

inline float hines_integral_slope1_f32(
    float az_w, float m_a, float inv_bvfb, float m_min
) {
    if (m_a <= m_min) return 0.0f;
    float q_a = az_w * inv_bvfb;
    float qm = q_a * m_a;
    float qmm = q_a * m_min;
    bool use_taylor = (fabs(qm) < 0.01f) || (fabs(q_a) < 1.0f);
    float integral;
    if (use_taylor) {
        if (fabs(q_a) < 1.0e-30f) {
            integral = 0.5f * (m_a * m_a - m_min * m_min);
        } else {
            const float ONE_THIRD = 1.0f / 3.0f;
            float poly_qm = qm * qm * (0.5f + qm * (ONE_THIRD + qm * (0.25f + qm * 0.2f)));
            float poly_qmm = qmm * qmm * (0.5f + qmm * (ONE_THIRD + qmm * (0.25f + qmm * 0.2f)));
            integral = (poly_qm - poly_qmm) / (q_a * q_a);
        }
    } else {
        float one_m_qm = max(1.0f - qm, 1.0e-37f);
        float one_m_qmm = max(1.0f - qmm, 1.0e-37f);
        integral = -(log(one_m_qm) - (1.0f - qm) - log(one_m_qmm) + (1.0f - qmm)) / (q_a * q_a);
    }
    return max(integral, 0.0f);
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


def can_use_hines_metal(
    state: Any,
    diagnostics: dict,
    params: Any,
    launch_level: int,
) -> bool:
    """Return True when concrete float32 Metal Hines execution is applicable."""
    if not _MLX_AVAILABLE or jax.default_backend() != "mps":
        return False
    t = state.temperature
    if (
        isinstance(t, jax.core.Tracer)
        or t.dtype != jnp.float32
        or t.ndim != 2
    ):
        return False
    nlev = int(t.shape[0])
    launch_idx = nlev - int(launch_level) - 1
    if launch_idx <= 0 or launch_idx >= nlev - 1 or nlev > 128:
        return False
    return not has_tracer(
        state.u_wind,
        state.v_wind,
        diagnostics.get("pressure_full"),
        diagnostics.get("pressure_half"),
        diagnostics.get("air_density"),
        params,
    )


def _get_hines_kernel(nlev: int, launch_idx: int, smoothing_passes: int):
    key = (nlev, launch_idx, smoothing_passes)
    kern = _HINES_KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    n_top = launch_idx + 1
    # Coalesced global workspace layout `(24, n_top, ncols)`:
    #   slot 0       : bv_freq[0..launch_idx]
    #   slots 1..8   : m_alpha ping A (8 azimuths)
    #   slots 9..16  : m_alpha ping B (8 azimuths)
    #   slot 17      : sigma_t ping A
    #   slot 18      : sigma_t ping B
    #   slots 19..22 : sa0..sa3 (4 symmetric azimuth pairs, unsmoothed)
    #   slot 23      : alive flag (1.0f if unsmoothed sigma_t > 1e-30 else 0.0f)
    src = f"""
        const int NLEV = {nlev};
        const int LAUNCH_IDX = {launch_idx};
        const int N_TOP = {n_top};
        const int SMOOTH_PASSES = {smoothing_passes};
        const float COS_PI_4 = 0.7071067811865475244f;

        uint col = thread_position_in_grid.x;
        uint ncols = uint(ncols_arr[0]);
        if (col >= ncols) return;

        float rms_launch = params_f[0];
        float k_horiz = params_f[1];
        float m_min = params_f[2];
        float compute_heating = params_f[3];
        float f_amp = params_f[4];
        float f_width = params_f[5];
        float f_mol = params_f[6];
        float f_heat = params_f[7];
        float smooth_coeff = params_f[8];
        float rd = params_f[9];
        float cpd = params_f[10];
        float grav = params_f[11];
        float rgocp = rd / cpd;
        float inv_grav = 1.0f / grav;
        float inv_cpd = 1.0f / cpd;

        uint n_ws = uint(N_TOP) * ncols;
        #define WS(slot, lev) ws[uint(slot) * n_ws + uint(lev) * ncols + col]

        // 1. Brunt-Vaisala frequency + single-pass log-sigma smoother.
        float psfc = p_half[uint(NLEV) * ncols + col];
        float inv_psfc = 1.0f / psfc;
        float sig_prev = p_full[col] * inv_psfc;
        float pik_prev = pow(max(sig_prev, 1.0e-30f), rgocp);
        float t_prev = temp_in[col];

        float bvf_cur = 0.0f;
        float bv_launch = 0.0f;
        for (int k = 1; k < NLEV; ++k) {{
            uint idx_k = uint(k) * ncols + col;
            float sig_k = p_full[idx_k] * inv_psfc;
            float pik_k = pow(max(sig_k, 1.0e-30f), rgocp);
            float t_k = temp_in[idx_k];
            float dT_dsig = (t_k / pik_k - t_prev / pik_prev) / (sig_k - sig_prev);
            dT_dsig = min(dT_dsig, -5.0f / sig_k) * pik_k;
            float bvf2 = max(-dT_dsig * sig_k / rd, 0.0f);
            float bvf_raw = sqrt(bvf2) * grav / t_k;
            float ratio = 5.0f * log(sig_k / sig_prev);
            if (k == 1) {{
                bvf_cur = bvf_raw;
                WS(0, 0) = bvf_cur;
            }}
            bvf_cur = (bvf_cur + ratio * bvf_raw) / (1.0f + ratio);
            if (k <= LAUNCH_IDX) {{
                WS(0, k) = bvf_cur;
            }}
            if (k == LAUNCH_IDX) {{
                bv_launch = bvf_cur;
            }}
            sig_prev = sig_k;
            pik_prev = pik_k;
            t_prev = t_k;
        }}

        // 2. Launch-level setup.
        uint launch_cell = uint(LAUNCH_IDX) * ncols + col;
        float rho_launch = rho_in[launch_cell];
        float u_launch = u_in[launch_cell];
        float v_launch = v_in[launch_cell];
        float inv_bvfb = 1.0f / bv_launch;

        float sq_launch = (rms_launch * rms_launch) * 0.125f;
        float st_cur, sa0, sa1, sa2, sa3;
        rms_8_f32(
            sq_launch, sq_launch, sq_launch, sq_launch,
            sq_launch, sq_launch, sq_launch, sq_launch,
            st_cur, sa0, sa1, sa2, sa3
        );
        float denom_l0 = f_amp * sa0 + f_width * st_cur;
        float m_l0 = (denom_l0 > 0.0f) ? (bv_launch / denom_l0) : m_min;
        float m_diff_sq = m_l0 * m_l0 - m_min * m_min;
        float spec_amp = (sq_launch > 0.0f && m_diff_sq != 0.0f)
            ? (2.0f * sq_launch / m_diff_sq)
            : 0.0f;

        WS(1, LAUNCH_IDX) = m_l0; WS(2, LAUNCH_IDX) = m_l0;
        WS(3, LAUNCH_IDX) = m_l0; WS(4, LAUNCH_IDX) = m_l0;
        WS(5, LAUNCH_IDX) = m_l0; WS(6, LAUNCH_IDX) = m_l0;
        WS(7, LAUNCH_IDX) = m_l0; WS(8, LAUNCH_IDX) = m_l0;
        WS(17, LAUNCH_IDX) = st_cur;
        WS(19, LAUNCH_IDX) = sa0; WS(20, LAUNCH_IDX) = sa1;
        WS(21, LAUNCH_IDX) = sa2; WS(22, LAUNCH_IDX) = sa3;
        WS(23, LAUNCH_IDX) = (st_cur > 1.0e-30f) ? 1.0f : 0.0f;

        // 3. Upward Doppler-spread sweep from LAUNCH_IDX - 1 down to 0.
        float m_run0 = m_l0, m_run1 = m_l0, m_run2 = m_l0, m_run3 = m_l0;
        float m_run4 = m_l0, m_run5 = m_l0, m_run6 = m_l0, m_run7 = m_l0;
        bool do0 = true, do1 = true, do2 = true, do3 = true;
        bool do4 = true, do5 = true, do6 = true, do7 = true;
        const float VISC_CONST = 1.5e-5f;

        for (int l = LAUNCH_IDX - 1; l >= 0; --l) {{
            uint c_l = uint(l) * ncols + col;
            float bvf_l = WS(0, l);
            float rho_l = rho_in[c_l];
            float u_rel = u_in[c_l] - u_launch;
            float v_rel = v_in[c_l] - v_launch;

            float az0, az1, az2, az3, az4, az5, az6, az7;
            project_winds_8_f32(u_rel, v_rel, az0, az1, az2, az3, az4, az5, az6, az7);

            float n_over_m_turb = f_width * st_cur;
            float n_over_m_mol = cbrt_pos_f32(bvf_l * k_horiz / VISC_CONST) / f_mol;
            float n_over_m = ((n_over_m_turb <= 0.0f) || (bvf_l / n_over_m_turb >= n_over_m_mol))
                ? (bvf_l / n_over_m_mol)
                : n_over_m_turb;

            float m0 = do0 ? max(trial_cutoff_f32(bv_launch, f_amp * sa0 + n_over_m + az0, m_run0), m_min) : m_min;
            float m1 = do1 ? max(trial_cutoff_f32(bv_launch, f_amp * sa1 + n_over_m + az1, m_run1), m_min) : m_min;
            float m2 = do2 ? max(trial_cutoff_f32(bv_launch, f_amp * sa2 + n_over_m + az2, m_run2), m_min) : m_min;
            float m3 = do3 ? max(trial_cutoff_f32(bv_launch, f_amp * sa3 + n_over_m + az3, m_run3), m_min) : m_min;
            float m4 = do4 ? max(trial_cutoff_f32(bv_launch, f_amp * sa0 + n_over_m + az4, m_run4), m_min) : m_min;
            float m5 = do5 ? max(trial_cutoff_f32(bv_launch, f_amp * sa1 + n_over_m + az5, m_run5), m_min) : m_min;
            float m6 = do6 ? max(trial_cutoff_f32(bv_launch, f_amp * sa2 + n_over_m + az6, m_run6), m_min) : m_min;
            float m7 = do7 ? max(trial_cutoff_f32(bv_launch, f_amp * sa3 + n_over_m + az7, m_run7), m_min) : m_min;

            m_run0 = min(m_run0, m0); m_run1 = min(m_run1, m1);
            m_run2 = min(m_run2, m2); m_run3 = min(m_run3, m3);
            m_run4 = min(m_run4, m4); m_run5 = min(m_run5, m5);
            m_run6 = min(m_run6, m6); m_run7 = min(m_run7, m7);

            float i0 = hines_integral_slope1_f32(az0, m0, inv_bvfb, m_min);
            float i1 = hines_integral_slope1_f32(az1, m1, inv_bvfb, m_min);
            float i2 = hines_integral_slope1_f32(az2, m2, inv_bvfb, m_min);
            float i3 = hines_integral_slope1_f32(az3, m3, inv_bvfb, m_min);
            float i4 = hines_integral_slope1_f32(az4, m4, inv_bvfb, m_min);
            float i5 = hines_integral_slope1_f32(az5, m5, inv_bvfb, m_min);
            float i6 = hines_integral_slope1_f32(az6, m6, inv_bvfb, m_min);
            float i7 = hines_integral_slope1_f32(az7, m7, inv_bvfb, m_min);

            do0 = do0 && (m0 > m_min); do1 = do1 && (m1 > m_min);
            do2 = do2 && (m2 > m_min); do3 = do3 && (m3 > m_min);
            do4 = do4 && (m4 > m_min); do5 = do5 && (m5 > m_min);
            do6 = do6 && (m6 > m_min); do7 = do7 && (m7 > m_min);

            float scale_sq = ((rho_launch / rho_l) * (bvf_l * inv_bvfb)) * spec_amp;
            rms_8_f32(
                scale_sq * i0, scale_sq * i1, scale_sq * i2, scale_sq * i3,
                scale_sq * i4, scale_sq * i5, scale_sq * i6, scale_sq * i7,
                st_cur, sa0, sa1, sa2, sa3
            );

            WS(1, l) = m0; WS(2, l) = m1; WS(3, l) = m2; WS(4, l) = m3;
            WS(5, l) = m4; WS(6, l) = m5; WS(7, l) = m6; WS(8, l) = m7;
            WS(17, l) = st_cur;
            WS(19, l) = sa0; WS(20, l) = sa1; WS(21, l) = sa2; WS(22, l) = sa3;
            WS(23, l) = (st_cur > 1.0e-30f) ? 1.0f : 0.0f;
        }}

        // 4. Multi-pass 1-smooth_coeff-1 vertical smoother on [1 .. LAUNCH_IDX - 1].
        if (SMOOTH_PASSES > 0 && LAUNCH_IDX > 1) {{
            float inv_sum_wts = 1.0f / (smooth_coeff + 2.0f);
            for (int p = 0; p < SMOOTH_PASSES; ++p) {{
                bool even_p = ((p & 1) == 0);
                int m_src = even_p ? 1 : 9;
                int m_dst = even_p ? 9 : 1;
                int s_src = even_p ? 17 : 18;
                int s_dst = even_p ? 18 : 17;
                if (p == 0) {{
                    #pragma clang loop unroll(full)
                    for (int a = 0; a < 8; ++a) {{
                        WS(m_dst + a, 0) = WS(m_src + a, 0);
                        WS(m_dst + a, LAUNCH_IDX) = WS(m_src + a, LAUNCH_IDX);
                    }}
                    WS(s_dst, 0) = WS(s_src, 0);
                    WS(s_dst, LAUNCH_IDX) = WS(s_src, LAUNCH_IDX);
                }}
                for (int l = 1; l < LAUNCH_IDX; ++l) {{
                    #pragma clang loop unroll(full)
                    for (int a = 0; a < 8; ++a) {{
                        WS(m_dst + a, l) = (
                            WS(m_src + a, l - 1)
                            + smooth_coeff * WS(m_src + a, l)
                            + WS(m_src + a, l + 1)
                        ) * inv_sum_wts;
                    }}
                    WS(s_dst, l) = (
                        WS(s_src, l - 1)
                        + smooth_coeff * WS(s_src, l)
                        + WS(s_src, l + 1)
                    ) * inv_sum_wts;
                }}
            }}
        }}
        int m_fin = ((SMOOTH_PASSES > 0) && (LAUNCH_IDX > 1) && ((SMOOTH_PASSES & 1) == 1)) ? 9 : 1;
        int s_fin = ((SMOOTH_PASSES > 0) && (LAUNCH_IDX > 1) && ((SMOOTH_PASSES & 1) == 1)) ? 18 : 17;

        // 5. Flux, momentum drag, and heating from l = 0 .. NLEV - 1.
        float flux_scale = spec_amp * k_horiz * rho_launch;
        float lm_quirk = (
            p_half[uint(LAUNCH_IDX + 2) * ncols + col]
            - p_half[uint(LAUNCH_IDX + 1) * ncols + col]
        ) * inv_grav;
        float inv_lm_quirk = 1.0f / lm_quirk;
        bool do_heat = (compute_heating > 0.5f);

        float prev_f0 = 0.0f, prev_f1 = 0.0f, prev_f2 = 0.0f, prev_f3 = 0.0f;
        float prev_f4 = 0.0f, prev_f5 = 0.0f, prev_f6 = 0.0f, prev_f7 = 0.0f;
        float prev_fu = 0.0f, prev_fv = 0.0f;

        for (int l = 0; l <= LAUNCH_IDX; ++l) {{
            uint c_l = uint(l) * ncols + col;
            float lm_l = (p_half[uint(l + 1) * ncols + col] - p_half[c_l]) * inv_grav;
            float inv_lm_l = 1.0f / lm_l;

            float f0 = flux_scale * (WS(m_fin + 0, l) - m_min);
            float f1 = flux_scale * (WS(m_fin + 1, l) - m_min);
            float f2 = flux_scale * (WS(m_fin + 2, l) - m_min);
            float f3 = flux_scale * (WS(m_fin + 3, l) - m_min);
            float f4 = flux_scale * (WS(m_fin + 4, l) - m_min);
            float f5 = flux_scale * (WS(m_fin + 5, l) - m_min);
            float f6 = flux_scale * (WS(m_fin + 6, l) - m_min);
            float f7 = flux_scale * (WS(m_fin + 7, l) - m_min);

            float fu = f0 - f4 + COS_PI_4 * (f1 - f3 - f5 + f7);
            float fv = f2 - f6 + COS_PI_4 * (f1 + f3 - f5 - f7);

            float drag_u = (l == 0) ? (fu * inv_lm_l) : (-(prev_fu - fu) * inv_lm_l);
            float drag_v = (l == 0) ? (fv * inv_lm_l) : (-(prev_fv - fv) * inv_lm_l);
            du_out[c_l] = drag_u;
            dv_out[c_l] = drag_v;

            float dt_val = 0.0f;
            if (do_heat && (WS(23, l) > 0.5f)) {{
                float bvf_l = WS(0, l);
                float st_sm = WS(s_fin, l);
                float cutoff_mol = cbrt_pos_f32(bvf_l * k_horiz / VISC_CONST) / f_mol;
                bool turb_lim = (f_width * st_sm * cutoff_mol) > bvf_l;
                float cutoff_eff = turb_lim
                    ? min(bvf_l / (f_width * st_sm), cutoff_mol)
                    : cutoff_mol;
                float base_fac = bvf_l / max(cutoff_eff, 1.0e-30f);
                float fac0 = f_amp * WS(19, l) + base_fac;
                float fac1 = f_amp * WS(20, l) + base_fac;
                float fac2 = f_amp * WS(21, l) + base_fac;
                float fac3 = f_amp * WS(22, l) + base_fac;

                float sum_dfdz;
                if (l == 0) {{
                    sum_dfdz = -(
                        (f0 + f4) * fac0
                        + (f1 + f5) * fac1
                        + (f2 + f6) * fac2
                        + (f3 + f7) * fac3
                    ) * inv_lm_quirk;
                }} else {{
                    sum_dfdz = (
                        ((prev_f0 - f0) + (prev_f4 - f4)) * fac0
                        + ((prev_f1 - f1) + (prev_f5 - f5)) * fac1
                        + ((prev_f2 - f2) + (prev_f6 - f6)) * fac2
                        + ((prev_f3 - f3) + (prev_f7 - f7)) * fac3
                    ) * inv_lm_l;
                }}
                dt_val = (-f_heat * sum_dfdz) * inv_cpd;
            }}
            dt_out[c_l] = dt_val;

            prev_f0 = f0; prev_f1 = f1; prev_f2 = f2; prev_f3 = f3;
            prev_f4 = f4; prev_f5 = f5; prev_f6 = f6; prev_f7 = f7;
            prev_fu = fu; prev_fv = fv;
        }}

        for (int l = LAUNCH_IDX + 1; l < NLEV; ++l) {{
            uint c_l = uint(l) * ncols + col;
            du_out[c_l] = 0.0f;
            dv_out[c_l] = 0.0f;
            dt_out[c_l] = 0.0f;
        }}
        #undef WS
    """
    kern = mx.fast.metal_kernel(
        name=f"hines_gwd_l{nlev}_i{launch_idx}_s{smoothing_passes}",
        input_names=[
            "ncols_arr",
            "params_f",
            "p_full",
            "p_half",
            "rho_in",
            "temp_in",
            "u_in",
            "v_in",
        ],
        output_names=["du_out", "dv_out", "dt_out", "ws"],
        header=_HINES_HEADER,
        source=src,
    )
    _HINES_KERNEL_CACHE[key] = kern
    return kern


def _get_hines_prep_jit():
    fn = _HINES_PREP_CACHE.get(0)
    if fn is not None:
        return fn

    @jax.jit
    def _prep(params):
        return jnp.stack(
            [
                jnp.asarray(params.rms_launch_wind, dtype=jnp.float32),
                jnp.asarray(params.typical_horizontal_wavenumber, dtype=jnp.float32),
                jnp.asarray(params.min_vertical_wavenumber, dtype=jnp.float32),
                jnp.asarray(params.compute_heating, dtype=jnp.float32),
                jnp.asarray(params.wave_amplitude_factor, dtype=jnp.float32),
                jnp.asarray(params.spectrum_width_factor, dtype=jnp.float32),
                jnp.asarray(params.mol_diffusion_factor, dtype=jnp.float32),
                jnp.asarray(params.heating_efficiency, dtype=jnp.float32),
                jnp.asarray(params.smoothing_coeff, dtype=jnp.float32),
                jnp.asarray(_c.rd, dtype=jnp.float32),
                jnp.asarray(_c.cpd, dtype=jnp.float32),
                jnp.asarray(_c.grav, dtype=jnp.float32),
            ],
            axis=0,
        )

    _HINES_PREP_CACHE[0] = _prep
    return _prep


def _get_hines_add_jit():
    fn = _HINES_POST_CACHE.get(0)
    if fn is not None:
        return fn

    @jax.jit
    def _add(acc_u, acc_v, acc_t, du, dv, dt_temp):
        return acc_u + du, acc_v + dv, acc_t + dt_temp

    _HINES_POST_CACHE[0] = _add
    return _add


def _get_hines_add3_jit():
    fn = _HINES_POST_CACHE.get(1)
    if fn is not None:
        return fn

    @jax.jit
    def _add3(acc_u, acc_v, acc_t, d3):
        return acc_u + d3[0], acc_v + d3[1], acc_t + d3[2]

    _HINES_POST_CACHE[1] = _add3
    return _add3


def _as_f32_mx(x: Any):
    if isinstance(x, mx.array):
        return x if x.dtype == mx.float32 else x.astype(mx.float32)
    arr = np.array(x, copy=False)
    if arr.flags.c_contiguous and arr.dtype == np.float32:
        return mx.from_dlpack(arr)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    return mx.array(arr)


def _scalar_float(x: Any) -> float:
    if isinstance(x, (bool, int, float, np.number, np.bool_)):
        return float(x)
    return float(np.asarray(x))


_HINES_PARAMS_MX_CACHE: dict[tuple[Any, ...], tuple[tuple[Any, ...], Any]] = {}


def _get_hines_params_mx(params: Any):
    raw_refs = (
        params.rms_launch_wind,
        params.typical_horizontal_wavenumber,
        params.min_vertical_wavenumber,
        params.compute_heating,
        params.wave_amplitude_factor,
        params.spectrum_width_factor,
        params.mol_diffusion_factor,
        params.heating_efficiency,
        params.smoothing_coeff,
        _c.physical_constants,
    )
    key = tuple(id(v) for v in raw_refs)
    cached = _HINES_PARAMS_MX_CACHE.get(key)
    if cached is not None and all(a is b for a, b in zip(cached[0], raw_refs)):
        return cached[1]
    arr_mx = mx.array(
        [
            _scalar_float(params.rms_launch_wind),
            _scalar_float(params.typical_horizontal_wavenumber),
            _scalar_float(params.min_vertical_wavenumber),
            _scalar_float(params.compute_heating),
            _scalar_float(params.wave_amplitude_factor),
            _scalar_float(params.spectrum_width_factor),
            _scalar_float(params.mol_diffusion_factor),
            _scalar_float(params.heating_efficiency),
            _scalar_float(params.smoothing_coeff),
            float(_c.rd),
            float(_c.cpd),
            float(_c.grav),
        ],
        dtype=mx.float32,
    )
    mx.eval(arr_mx)
    if len(_HINES_PARAMS_MX_CACHE) >= 8:
        _HINES_PARAMS_MX_CACHE.clear()
    _HINES_PARAMS_MX_CACHE[key] = (raw_refs, arr_mx)
    return arr_mx


def run_hines_mlx(
    *,
    p_full_mx: Any,
    p_half_mx: Any,
    rho_mx: Any,
    temp_mx: Any,
    u_mx: Any,
    v_mx: Any,
    params: Any,
    launch_level: int,
    smoothing_passes: int = 5,
) -> tuple[Any, Any, Any]:
    """Launch Hines GWD Metal kernel on MLX-resident arrays (no mid-step eval)."""
    nlev, ncols = (int(d) for d in temp_mx.shape)
    launch_idx = nlev - int(launch_level) - 1
    n_top = launch_idx + 1
    ncols_mx = mx.array([ncols], dtype=mx.int32)
    params_mx = _get_hines_params_mx(params)
    kern = _get_hines_kernel(nlev, launch_idx, smoothing_passes)
    gx = ((ncols + 63) // 64) * 64
    du_mx, dv_mx, dt_mx, _ = kern(
        inputs=[
            ncols_mx,
            params_mx,
            _as_f32_mx(p_full_mx),
            _as_f32_mx(p_half_mx),
            _as_f32_mx(rho_mx),
            _as_f32_mx(temp_mx),
            _as_f32_mx(u_mx),
            _as_f32_mx(v_mx),
        ],
        grid=(gx, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[
            (nlev, ncols),
            (nlev, ncols),
            (nlev, ncols),
            (24, n_top, ncols),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
    )
    return du_mx, dv_mx, dt_mx


def run_hines_metal_arrays(
    *,
    pressure_full: jax.Array,
    pressure_half: jax.Array,
    air_density: jax.Array,
    temperature: jax.Array,
    u_wind: jax.Array,
    v_wind: jax.Array,
    params: Any,
    launch_level: int,
    smoothing_passes: int = 5,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run Hines GWD on `(nlev, ncols)` float32 arrays and return `(du, dv, dT)`."""
    du_mx, dv_mx, dt_mx = run_hines_mlx(
        p_full_mx=_as_f32_mx(pressure_full),
        p_half_mx=_as_f32_mx(pressure_half),
        rho_mx=_as_f32_mx(air_density),
        temp_mx=_as_f32_mx(temperature),
        u_mx=_as_f32_mx(u_wind),
        v_mx=_as_f32_mx(v_wind),
        params=params,
        launch_level=launch_level,
        smoothing_passes=smoothing_passes,
    )
    mx.eval(du_mx, dv_mx, dt_mx)
    return (
        jax.device_put(np.array(du_mx, copy=False)),
        jax.device_put(np.array(dv_mx, copy=False)),
        jax.device_put(np.array(dt_mx, copy=False)),
    )
