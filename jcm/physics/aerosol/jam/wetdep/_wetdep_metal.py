"""Coalesced Apple Silicon Metal kernels for wet-deposition rates & re-evaporation.

Fuses:
1. Per-`(mode, moment)` scavenging rate evaluation (`bcscavcoef` Slinn growth
   lookup, Croft below-cloud rain/snow bilinear tables, `ic_scav_imp` droplet
   and ice-plate impaction tables, `ic_scav_nuc` lognormal tail inversion, and
   exponential removal + pathway shares) across all aerosol modes in registers
   with all static lookup tables (`~19 KB`) resident in Metal L1 cache.
2. Top-down stratiform (`reinjection_budget`) and convective (`release_scavenged`)
   precipitation re-evaporation sweeps across all interstitial tracers (`1`
   thread per `(tracer, column)`, contiguous along `column`) with zero 3-D
   `moveaxis` transposes and zero intermediate host transfers.

Used only for concrete (non-traced) forward execution on `mps`; `@jax.jit`,
`jax.grad`, and non-Metal backends use pure JAX in `wetdep_term.py`.
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from jcm.physics.aerosol.jam.wetdep.ham_below_cloud import default_croft_tables
from jcm.physics.aerosol.jam.wetdep.incloud_impaction_tables import (
    CAERORAD_UM,
    CDROPRAD_UM,
    CDROPRAD_UM_R7492,
    CPLATERAD_UM,
    SCAVDROPM,
    SCAVDROPN,
    SCAVICEPLATE,
)

try:
    import mlx.core as mx

    _MLX_AVAILABLE = bool(mx.metal.is_available())
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]
    _MLX_AVAILABLE = False

_REINJECT_KERNEL_CACHE: dict[int, Any] = {}
_SLOTS_KERNEL_CACHE: dict[int, Any] = {}
_FUSED_COL_KERNEL_CACHE: dict[tuple, Any] = {}
_BUILD_ENV_KERNEL_CACHE: dict[tuple[int, int, int], Any] = {}
_STATIC_TABLES_MX: tuple[Any, ...] | None = None


def _as_f32_mx(arr: Any) -> Any:
    if isinstance(arr, mx.array):
        return arr if arr.dtype == mx.float32 else arr.astype(mx.float32)
    a = np.array(arr, copy=False)
    if a.flags.c_contiguous and a.dtype == np.float32:
        return mx.from_dlpack(a)
    if a.dtype != np.float32:
        a = a.astype(np.float32)
    return mx.array(a)

_SLOTS_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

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

inline float neg_log1p_neg_f32(float f) {
    if (f <= 0.0f) return 0.0f;
    if (f < 0.25f) {
        float p = 1.0f / 12.0f;
        p = fma(p, f, 1.0f / 11.0f);
        p = fma(p, f, 1.0f / 10.0f);
        p = fma(p, f, 1.0f / 9.0f);
        p = fma(p, f, 1.0f / 8.0f);
        p = fma(p, f, 1.0f / 7.0f);
        p = fma(p, f, 1.0f / 6.0f);
        p = fma(p, f, 1.0f / 5.0f);
        p = fma(p, f, 1.0f / 4.0f);
        p = fma(p, f, 1.0f / 3.0f);
        p = fma(p, f, 0.5f);
        p = fma(p, f, 1.0f);
        return f * p;
    }
    return -log(1.0f - f);
}

inline float frac_to_rate_f32(float frac, float inv_dt) {
    const float FRAC_CAP = 1.0f - 1.0e-6f;
    float f = clamp(frac, 0.0f, FRAC_CAP);
    return neg_log1p_neg_f32(f) * inv_dt;
}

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
        xnum = (xnum + 2.23525204e0f) * xsq;
        xden = (xden + 4.72025819e1f) * xsq;
        xnum = (xnum + 1.61028231e2f) * xsq;
        xden = (xden + 9.76098552e2f) * xsq;
        xnum = (xnum + 1.06768949e3f) * xsq;
        xden = (xden + 1.02609322e4f) * xsq;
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

inline float ham_logtail_f32(float r_base, float rc, float ln_sig, float mass_factor) {
    const float ZEPS = 2.22044605e-16f;
    if (!(r_base > ZEPS)) return 0.0f;
    if (!(rc > ZEPS)) return 1.0f;
    float cmr = r_base * mass_factor;
    float zt = (log(rc) - log(cmr)) / ln_sig;
    return m7_ccum_f32(zt);
}

inline float ham_m7_invertlogtail_f32(float cmr, float xie, float sigmaln) {
    const float PI_F = 3.14159265358979323846f;
    const float A_RCP = (3.0f * PI_F * (4.0f - PI_F)) / (8.0f * (PI_F - 3.0f));
    const float SQRT2 = 1.4142135623730950488f;
    if (xie >= 1.0f) return 500.0e-6f;
    if (!(fabs(xie) < 1.0f)) return 0.0f;
    float x2 = xie * xie;
    float log1mx2 = log(1.0f - x2);
    float b = (2.0f / PI_F) * A_RCP + 0.5f * log1mx2;
    float c = log1mx2 * A_RCP;
    float y = sqrt(max(-b + sqrt(max(b * b - c, 0.0f)), 0.0f));
    if (xie < 0.0f) y = -y;
    return exp(SQRT2 * sigmaln * y) * cmr;
}

inline void aerosol_bins_f32(
    float mr_um, const device float* nodes, int r7492, thread int& i1, thread int& i2
) {
    const float ZEPS = 2.22044605e-16f;
    if (!(mr_um > ZEPS)) {
        i1 = 0;
        i2 = 0;
        return;
    }
    if (r7492 == 0) {
        int lo = -1;
        int hi = 61;
        for (int s = 0; s < 6; ++s) {
            int mid = clamp((lo + hi) >> 1, 0, 60);
            if (mr_um >= nodes[mid]) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        i1 = clamp(lo, 0, 59);
        i2 = i1 + 1;
    } else {
        float z = floor(3.0f * (log(1.0e4f * mr_um) / 0.6931471805599453f) + 1.0f);
        i1 = int(clamp(z, 0.0f, 60.0f));
        i2 = int(clamp(z + 1.0f, 0.0f, 60.0f));
    }
}

inline float bilinterp_f32(
    float x, float y, float x1, float x2, float y1, float y2,
    float q11, float q12, float q21, float q22
) {
    bool same_x = (x1 == x2);
    bool same_y = (y1 == y2);
    if (same_x && same_y) return q11;
    if (same_x) {
        float dy = y2 - y1;
        return ((y2 - y) / dy) * q21 + ((y - y1) / dy) * q22;
    }
    float dx = x2 - x1;
    float wx1 = (x2 - x) / dx;
    float wx2 = (x - x1) / dx;
    if (same_y) {
        return wx1 * q11 + wx2 * q21;
    }
    float dy = y2 - y1;
    float wy1 = (y2 - y) / dy;
    float wy2 = (y - y1) / dy;
    return wy1 * (wx1 * q11 + wx2 * q21) + wy2 * (wx1 * q12 + wx2 * q22);
}

inline float interp2d_table_f32(
    const device float* tab, const device float* xa, const device float* ya,
    float x, float y, int i1, int i2, int j1, int j2, int r7492
) {
    int r1 = i1 * 61;
    int r2 = i2 * 61;
    float q11 = tab[r1 + j1];
    float q22 = tab[r2 + j2];
    float q12 = (r7492 != 0) ? tab[r2 + j1] : tab[r1 + j2];
    float q21 = (r7492 != 0) ? tab[r1 + j2] : tab[r2 + j1];
    return bilinterp_f32(x, y, xa[i1], xa[i2], ya[j1], ya[j2], q11, q12, q21, q22);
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


def _get_static_tables_mx():
    global _STATIC_TABLES_MX
    if _STATIC_TABLES_MX is not None:
        return _STATIC_TABLES_MX
    croft = default_croft_tables()
    croft_crain = np.asarray(croft.crainrate, dtype=np.float32)
    croft_caero = np.asarray(croft.caerorad, dtype=np.float32)
    croft_bcrn = np.asarray(croft.cscavbcrn, dtype=np.float32).reshape(-1)
    croft_bcrm = np.asarray(croft.cscavbcrm, dtype=np.float32).reshape(-1)
    croft_snow = np.asarray(croft.csnowcolleff[1], dtype=np.float32).reshape(-1)

    imp_caero = np.asarray(CAERORAD_UM, dtype=np.float32)
    imp_cdrop_ham = np.asarray(CDROPRAD_UM, dtype=np.float32)
    imp_cdrop_r7492 = np.asarray(CDROPRAD_UM_R7492, dtype=np.float32)
    imp_cplate = np.asarray(CPLATERAD_UM, dtype=np.float32)
    imp_dropn = np.asarray(SCAVDROPN, dtype=np.float32).reshape(-1)
    imp_dropm = np.asarray(SCAVDROPM, dtype=np.float32).reshape(-1)
    imp_plate = np.asarray(SCAVICEPLATE, dtype=np.float32).reshape(-1)

    # Pack all 1-D/2-D static tables into one flat MLX float32 buffer (`~19.2 KB`)
    # so the kernel signature stays compact and L1-cache friendly.
    # Offsets:
    #   0..10       : croft_crain (10)
    #   10..71      : croft_caero (61)
    #   71..681     : croft_bcrn (610)
    #   681..1291   : croft_bcrm (610)
    #   1291..1352  : croft_snow (61)
    #   1352..1413  : imp_caero (61)
    #   1413..1424  : imp_cdrop_ham (11)
    #   1424..1435  : imp_cdrop_r7492 (11)
    #   1435..1470  : imp_cplate (35)
    #   1470..2080  : imp_dropn (610)
    #   2080..2690  : imp_dropm (610)
    #   2690..4825  : imp_plate (2135)
    packed = np.concatenate(
        [
            croft_crain,
            croft_caero,
            croft_bcrn,
            croft_bcrm,
            croft_snow,
            imp_caero,
            imp_cdrop_ham,
            imp_cdrop_r7492,
            imp_cplate,
            imp_dropn,
            imp_dropm,
            imp_plate,
        ],
        axis=0,
    )
    packed_mx = mx.array(packed, dtype=mx.float32)
    mx.eval(packed_mx)
    _STATIC_TABLES_MX = (packed_mx,)
    return _STATIC_TABLES_MX


def _get_wetdep_slots_kernel(n_modes: int):
    kern = _SLOTS_KERNEL_CACHE.get(n_modes)
    if kern is not None:
        return kern

    src = f"""
        const int N_MODES = {n_modes};
        const float ZEPS = 2.22044605e-16f;
        const float ZEPS_MASS = 1.0e-30f;
        const float INV_DLN_DG = 4.4814201177245515f; // 1 / log(1.25)
        const float SNOW_SCALE = 0.6f / 0.027f;
        const float RATE_FLOOR = 1.0e-15f;

        uint c_idx = thread_position_in_grid.x;
        uint ncell = uint(meta_i[0]);
        if (c_idx >= ncell) return;

        int scheme_id = meta_i[1];
        int bc_r7492 = meta_i[2];
        int imp_mode = meta_i[3];
        int strat_nuc_mode = meta_i[4];
        int has_jam_act = meta_i[5];
        int ks_q_idx = meta_i[6];
        int as_q_idx = meta_i[7];
        int cs_q_idx = meta_i[8];
        uint n_slots = uint(meta_i[9]);

        float dt = params_f[0];
        float inv_dt = 1.0f / dt;
        float incloud_scale = params_f[1];
        float sol_factb = params_f[2];
        float tmelt = params_f[3];
        float cthomi = params_f[4];

        const device float* croft_crain = static_tab + 0;
        const device float* croft_caero = static_tab + 10;
        const device float* croft_bcrn = static_tab + 71;
        const device float* croft_bcrm = static_tab + 681;
        const device float* croft_snow = static_tab + 1291;
        const device float* imp_caero = static_tab + 1352;
        const device float* imp_cdrop_ham = static_tab + 1413;
        const device float* imp_cdrop_r7492 = static_tab + 1424;
        const device float* imp_cplate = static_tab + 1435;
        const device float* imp_dropn = static_tab + 1470;
        const device float* imp_dropm = static_tab + 2080;
        const device float* imp_plate = static_tab + 2690;

        float flux_in = cell_env[3 * ncell + c_idx];
        float conv_flux_in = max(cell_env[4 * ncell + c_idx], 0.0f);
        float conv_cover = cell_env[5 * ncell + c_idx];
        float rate_conv_ic = cell_env[6 * ncell + c_idx];
        float f_wat = cell_env[7 * ncell + c_idx];
        float f_ice = cell_env[8 * ncell + c_idx];
        float pice = cell_env[9 * ncell + c_idx];
        float cf_proc = cell_env[10 * ncell + c_idx];
        float pfrain = cell_env[11 * ncell + c_idx];
        float pfsnow = cell_env[12 * ncell + c_idx];
        float precip_cover = cell_env[13 * ncell + c_idx];
        float reffl = cell_env[14 * ncell + c_idx];
        float reffi = cell_env[15 * ncell + c_idx];
        float icnc = cell_env[16 * ncell + c_idx];
        float temp = cell_env[17 * ncell + c_idx];
        float rho = cell_env[18 * ncell + c_idx];
        float cdnc_ic = cell_env[19 * ncell + c_idx];
        float nuc_na = cell_env[20 * ncell + c_idx];
        float cf_tot = cell_env[21 * ncell + c_idx];
        float fallback_form_base = cell_env[22 * ncell + c_idx];

        int rx1 = 0, rx2 = 0;
        if (scheme_id != 0 && pfrain > 0.0f) {{
            float frac = floor(2.0f * log10(3600.0f * pfrain) + 5.0f);
            float upper = (bc_r7492 != 0) ? (frac + 1.0f) : (max(frac, 0.0f) + 1.0f);
            rx1 = int(clamp(frac, 0.0f, 9.0f));
            rx2 = int(clamp(upper, 0.0f, 9.0f));
        }}

        int di1 = 0, di2 = 0, pi1 = 0, pi2 = 0;
        int imp_r7492 = (imp_mode == 2) ? 1 : 0;
        float icnc_m3 = icnc * rho;
        const device float* cdrop_axis = (imp_r7492 != 0) ? imp_cdrop_r7492 : imp_cdrop_ham;
        if (imp_mode != 0) {{
            if (reffl > ZEPS) {{
                float fd = floor(reffl / 5.0f);
                di1 = int(clamp(fd, 0.0f, 9.0f));
                di2 = int(clamp(fd + 1.0f, 0.0f, 9.0f));
            }}
            if (icnc_m3 >= ZEPS) {{
                float pstep = (imp_r7492 != 0) ? 50.0f : 25.0f;
                if (reffi >= 50.0f) {{
                    float gp = floor(reffi / pstep);
                    pi1 = int(clamp(8.0f + gp, 0.0f, 34.0f));
                    pi2 = int(clamp(9.0f + gp, 0.0f, 34.0f));
                }} else if (reffi >= 1.0f) {{
                    float fp = floor(reffi / 5.0f);
                    pi1 = int(clamp(fp, 0.0f, 10.0f));
                    pi2 = int(clamp(fp + 1.0f, 0.0f, 10.0f));
                }}
            }}
        }}

        float icnc_ic = 0.0f, n_ks = 0.0f, n_as = 0.0f, n_cs = 0.0f;
        if (scheme_id == 2) {{
            icnc_ic = icnc * cf_tot;
            n_ks = (ks_q_idx >= 0) ? (q_in[uint(ks_q_idx) * ncell + c_idx] * cf_tot) : 0.0f;
            n_as = (as_q_idx >= 0) ? (q_in[uint(as_q_idx) * ncell + c_idx] * cf_tot) : 0.0f;
            n_cs = (cs_q_idx >= 0) ? (q_in[uint(cs_q_idx) * ncell + c_idx] * cf_tot) : 0.0f;
        }}

        bool is_mixed = (temp <= tmelt) && (temp > cthomi);
        bool is_cold = (temp <= cthomi);

        for (int m = 0; m < N_MODES; ++m) {{
            int m8 = m * 8;
            float dgnum = mode_meta_f[m8 + 0];
            float cmedr = mode_meta_f[m8 + 1];
            float ln_sig = mode_meta_f[m8 + 2];
            bool can_act = (mode_meta_f[m8 + 3] > 0.5f);
            float csr_wat = mode_meta_f[m8 + 5];
            float csr_mix = mode_meta_f[m8 + 6];
            float csr_ice = mode_meta_f[m8 + 7];

            int role_id = mode_roles_i[m * 3 + 0];
            int num_slot = mode_roles_i[m * 3 + 1];
            int mass_slot = mode_roles_i[m * 3 + 2];

            float r_w = r_wet[uint(m) * ncell + c_idx];

            // Slinn impaction lookup (20-node log-linear growth grid).
            float ratio_g = max(2.0f * r_w, 1.0e-12f) / dgnum;
            float xg = max(log(ratio_g) * INV_DLN_DG, -7.0f);
            float j_fl = clamp(floor(xg), -7.0f, 11.0f);
            int idx_g = int(j_fl) + 7;
            float fg = xg - j_fl;
            int base_ln_n = (m * 2 + 0) * 20 + idx_g;
            int base_ln_v = (m * 2 + 1) * 20 + idx_g;
            float coef_num = exp(ln_table[base_ln_n] + fg * (ln_table[base_ln_n + 1] - ln_table[base_ln_n]));
            float coef_mass = exp(ln_table[base_ln_v] + fg * (ln_table[base_ln_v + 1] - ln_table[base_ln_v]));

            float below_strat_num, below_strat_mass;
            if (scheme_id != 0) {{
                float mr_num_um = min(r_w, 50.0e-6f) * 1.0e6f;
                float mr_mass_um = min(r_w * cmedr, 50.0e-6f) * 1.0e6f;
                int bn1, bn2, bm1, bm2;
                aerosol_bins_f32(mr_num_um, croft_caero, bc_r7492, bn1, bn2);
                aerosol_bins_f32(mr_mass_um, croft_caero, bc_r7492, bm1, bm2);
                float sfrain_n = interp2d_table_f32(
                    croft_bcrn, croft_crain, croft_caero, pfrain, mr_num_um, rx1, rx2, bn1, bn2, bc_r7492
                );
                float sfrain_m = interp2d_table_f32(
                    croft_bcrm, croft_crain, croft_caero, pfrain, mr_mass_um, rx1, rx2, bm1, bm2, bc_r7492
                );
                float sfsnow_n = 0.0f;
                float sfsnow_m = 0.0f;
                if (pfsnow > ZEPS) {{
                    float eff_n = bilinterp_f32(
                        0.0f, mr_num_um, 1.0f, 1.0f, croft_caero[bn1], croft_caero[bn2],
                        croft_snow[bn1], croft_snow[bn2], croft_snow[bn1], croft_snow[bn2]
                    );
                    float eff_m = bilinterp_f32(
                        0.0f, mr_mass_um, 1.0f, 1.0f, croft_caero[bm1], croft_caero[bm2],
                        croft_snow[bm1], croft_snow[bm2], croft_snow[bm1], croft_snow[bm2]
                    );
                    sfsnow_n = SNOW_SCALE * pfsnow * eff_n;
                    sfsnow_m = SNOW_SCALE * pfsnow * eff_m;
                }}
                float rem_n = neg_expm1_neg_f32((sfrain_n + sfsnow_n) * dt);
                float rem_m = neg_expm1_neg_f32((sfrain_m + sfsnow_m) * dt);
                below_strat_num = frac_to_rate_f32(precip_cover * rem_n, inv_dt);
                below_strat_mass = frac_to_rate_f32(precip_cover * rem_m, inv_dt);
            }} else {{
                float f_pos = max(flux_in, 0.0f);
                below_strat_num = sol_factb * coef_num * f_pos;
                below_strat_mass = sol_factb * coef_mass * f_pos;
            }}

            float rem_cv_n = neg_expm1_neg_f32(sol_factb * coef_num * conv_flux_in * dt);
            float rem_cv_m = neg_expm1_neg_f32(sol_factb * coef_mass * conv_flux_in * dt);
            float below_conv_num = frac_to_rate_f32(conv_cover * rem_cv_n, inv_dt);
            float below_conv_mass = frac_to_rate_f32(conv_cover * rem_cv_m, inv_dt);

            float imp_nw = 0.0f, imp_ni = 0.0f, imp_mw = 0.0f, imp_mi = 0.0f;
            if (imp_mode != 0) {{
                float mr_num_um = min(r_w, 50.0e-6f) * 1.0e6f;
                float mr_mass_um = min(r_w * cmedr, 50.0e-6f) * 1.0e6f;
                int in1, in2, im1, im2;
                aerosol_bins_f32(mr_num_um, imp_caero, imp_r7492, in1, in2);
                aerosol_bins_f32(mr_mass_um, imp_caero, imp_r7492, im1, im2);
                imp_nw = clamp(interp2d_table_f32(
                    imp_dropn, cdrop_axis, imp_caero, reffl, mr_num_um, di1, di2, in1, in2, imp_r7492
                ), 0.0f, 1.0f);
                imp_mw = clamp(interp2d_table_f32(
                    imp_dropm, cdrop_axis, imp_caero, reffl, mr_mass_um, di1, di2, im1, im2, imp_r7492
                ), 0.0f, 1.0f);
                float kern_n = max(interp2d_table_f32(
                    imp_plate, imp_cplate, imp_caero, reffi, mr_num_um, pi1, pi2, in1, in2, imp_r7492
                ), 0.0f);
                float kern_m = max(interp2d_table_f32(
                    imp_plate, imp_cplate, imp_caero, reffi, mr_mass_um, pi1, pi2, im1, im2, imp_r7492
                ), 0.0f);
                imp_ni = clamp(neg_expm1_neg_f32(kern_n * 1.0e-6f * icnc_m3 * dt), 0.0f, 1.0f);
                imp_mi = clamp(neg_expm1_neg_f32(kern_m * 1.0e-6f * icnc_m3 * dt), 0.0f, 1.0f);
            }}

            float form_num = 0.0f;
            float form_mass = 0.0f;
            float conv_num = below_conv_num;
            float conv_mass = below_conv_mass;
            float pwat = 1.0f - pice;

            if (can_act) {{
                conv_num += rate_conv_ic;
                conv_mass += rate_conv_ic;
                if (scheme_id == 2) {{
                    float fn_w = 0.0f, fm_w = 0.0f, fn_i = 0.0f, fm_i = 0.0f;
                    if (role_id > 0) {{
                        float rad_m = nuc_rad[uint(m) * ncell + c_idx];
                        float nfrac_m = nuc_frac[uint(m) * ncell + c_idx];
                        bool ok_w = (cdnc_ic > ZEPS_MASS) && (nuc_na > ZEPS);
                        float xie_w = ok_w
                            ? (1.0f - 2.0f * clamp((cdnc_ic * rho * nfrac_m) / nuc_na, 0.0f, 1.0f))
                            : 1.0f;
                        float ratio_i = 0.0f;
                        if (role_id == 3) {{
                            ratio_i = (n_cs > ZEPS) ? (icnc_ic / n_cs) : 0.0f;
                        }} else if (role_id == 2) {{
                            ratio_i = (n_as > ZEPS) ? (max(icnc_ic - n_cs, 0.0f) / n_as) : 0.0f;
                        }} else if (role_id == 1) {{
                            ratio_i = (n_ks > ZEPS) ? (max(icnc_ic - n_cs - n_as, 0.0f) / n_ks) : 0.0f;
                        }}
                        float xie_i = (icnc_ic > ZEPS_MASS)
                            ? (1.0f - 2.0f * clamp(ratio_i, 0.0f, 1.0f))
                            : 1.0f;
                        float rc_w = ham_m7_invertlogtail_f32(rad_m, xie_w, ln_sig);
                        fn_w = clamp(ham_logtail_f32(rad_m, rc_w, ln_sig, 1.0f), 0.0f, 1.0f);
                        fm_w = clamp(ham_logtail_f32(rad_m, rc_w, ln_sig, cmedr), 0.0f, 1.0f);
                        float rc_i = ham_m7_invertlogtail_f32(rad_m, xie_i, ln_sig);
                        fn_i = clamp(ham_logtail_f32(rad_m, rc_i, ln_sig, 1.0f), 0.0f, 1.0f);
                        fm_i = clamp(ham_logtail_f32(rad_m, rc_i, ln_sig, cmedr), 0.0f, 1.0f);
                    }}
                    float fl_n = (imp_mode != 0) ? min(fn_w + imp_nw, 1.0f) : fn_w;
                    float fi_n = (imp_mode != 0) ? min(fn_i + imp_ni, 1.0f) : fn_i;
                    float fl_m = (imp_mode != 0) ? min(fm_w + imp_mw, 1.0f) : fm_w;
                    float fi_m = (imp_mode != 0) ? min(fm_i + imp_mi, 1.0f) : fm_i;
                    form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_n * f_wat + pice * fi_n * f_ice), inv_dt);
                    form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_m * f_wat + pice * fi_m * f_ice), inv_dt);
                }} else if (strat_nuc_mode == 0) {{
                    float fl_reg = is_mixed ? csr_mix : csr_wat;
                    float fi_reg = is_cold ? csr_ice : (is_mixed ? csr_mix : csr_wat);
                    float fl_n = (imp_mode != 0) ? min(fl_reg + imp_nw, 1.0f) : fl_reg;
                    float fi_n = (imp_mode != 0) ? min(fi_reg + imp_ni, 1.0f) : fi_reg;
                    float fl_m = (imp_mode != 0) ? min(fl_reg + imp_mw, 1.0f) : fl_reg;
                    float fi_m = (imp_mode != 0) ? min(fi_reg + imp_mi, 1.0f) : fi_reg;
                    form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_n * f_wat + pice * fi_n * f_ice), inv_dt);
                    form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_m * f_wat + pice * fi_m * f_ice), inv_dt);
                }} else if (has_jam_act != 0) {{
                    float nl_n = alt_nuc[uint(0 * N_MODES + m) * ncell + c_idx];
                    float nl_m = alt_nuc[uint(1 * N_MODES + m) * ncell + c_idx];
                    float ni_n = alt_nuc[uint(2 * N_MODES + m) * ncell + c_idx];
                    float ni_m = alt_nuc[uint(3 * N_MODES + m) * ncell + c_idx];
                    float fl_n = (imp_mode != 0) ? min(nl_n + imp_nw, 1.0f) : nl_n;
                    float fi_n = (imp_mode != 0) ? min(ni_n + imp_ni, 1.0f) : ni_n;
                    float fl_m = (imp_mode != 0) ? min(nl_m + imp_mw, 1.0f) : nl_m;
                    float fi_m = (imp_mode != 0) ? min(ni_m + imp_mi, 1.0f) : ni_m;
                    form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_n * f_wat + pice * fi_n * f_ice), inv_dt);
                    form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_m * f_wat + pice * fi_m * f_ice), inv_dt);
                }} else {{
                    form_num = fallback_form_base;
                    form_mass = fallback_form_base;
                    if (imp_mode != 0) {{
                        form_num += incloud_scale * frac_to_rate_f32(cf_proc * (pwat * imp_nw * f_wat + pice * imp_ni * f_ice), inv_dt);
                        form_mass += incloud_scale * frac_to_rate_f32(cf_proc * (pwat * imp_mw * f_wat + pice * imp_mi * f_ice), inv_dt);
                    }}
                }}
            }} else if (scheme_id != 2 && strat_nuc_mode == 0) {{
                float fl_reg = is_mixed ? csr_mix : csr_wat;
                float fi_reg = is_cold ? csr_ice : (is_mixed ? csr_mix : csr_wat);
                float fl_n = (imp_mode != 0) ? min(fl_reg + imp_nw, 1.0f) : fl_reg;
                float fi_n = (imp_mode != 0) ? min(fi_reg + imp_ni, 1.0f) : fi_reg;
                float fl_m = (imp_mode != 0) ? min(fl_reg + imp_mw, 1.0f) : fl_reg;
                float fi_m = (imp_mode != 0) ? min(fi_reg + imp_mi, 1.0f) : fi_reg;
                form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_n * f_wat + pice * fi_n * f_ice), inv_dt);
                form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_m * f_wat + pice * fi_m * f_ice), inv_dt);
            }} else if (imp_mode != 0) {{
                form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * imp_nw * f_wat + pice * imp_ni * f_ice), inv_dt);
                form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * imp_mw * f_wat + pice * imp_mi * f_ice), inv_dt);
            }}

            // Write number slot.
            {{
                float b_u = max(below_strat_num, 0.0f);
                float f_u = max(form_num, 0.0f);
                float c_u = max(conv_num, 0.0f);
                float rate_u = b_u + f_u + c_u;
                float rem_f = neg_expm1_neg_f32(rate_u * dt);
                bool live_u = (rate_u > RATE_FLOOR);
                float inv_r = live_u ? (1.0f / rate_u) : 0.0f;
                uint sb = uint(num_slot) * ncell + c_idx;
                slot_rates[0 * n_slots * ncell + sb] = rem_f;
                slot_rates[1 * n_slots * ncell + sb] = live_u ? (b_u * inv_r) : 0.0f;
                slot_rates[2 * n_slots * ncell + sb] = live_u ? (f_u * inv_r) : 0.0f;
                slot_rates[3 * n_slots * ncell + sb] = live_u ? (c_u * inv_r) : 0.0f;
            }}

            // Write mass slot if present.
            if (mass_slot >= 0) {{
                float b_u = max(below_strat_mass, 0.0f);
                float f_u = max(form_mass, 0.0f);
                float c_u = max(conv_mass, 0.0f);
                float rate_u = b_u + f_u + c_u;
                float rem_f = neg_expm1_neg_f32(rate_u * dt);
                bool live_u = (rate_u > RATE_FLOOR);
                float inv_r = live_u ? (1.0f / rate_u) : 0.0f;
                uint sb = uint(mass_slot) * ncell + c_idx;
                slot_rates[0 * n_slots * ncell + sb] = rem_f;
                slot_rates[1 * n_slots * ncell + sb] = live_u ? (b_u * inv_r) : 0.0f;
                slot_rates[2 * n_slots * ncell + sb] = live_u ? (f_u * inv_r) : 0.0f;
                slot_rates[3 * n_slots * ncell + sb] = live_u ? (c_u * inv_r) : 0.0f;
            }}
        }}
    """
    kern = mx.fast.metal_kernel(
        name=f"wetdep_slots_m{n_modes}",
        input_names=[
            "meta_i",
            "params_f",
            "mode_meta_f",
            "mode_roles_i",
            "static_tab",
            "ln_table",
            "cell_env",
            "r_wet",
            "nuc_rad",
            "nuc_frac",
            "alt_nuc",
            "q_in",
        ],
        output_names=["slot_rates"],
        header=_SLOTS_HEADER,
        source=src,
    )
    _SLOTS_KERNEL_CACHE[n_modes] = kern
    return kern


def _get_wetdep_reinject_kernel(nlev: int):
    kern = _REINJECT_KERNEL_CACHE.get(nlev)
    if kern is not None:
        return kern

    src = f"""
        const int NLEV = {nlev};
        uint tid = thread_position_in_grid.x;
        uint k_tot = uint(meta_i[0]);
        uint ncols = uint(meta_i[1]);
        uint n_slots = uint(meta_i[2]);
        uint total_threads = k_tot * ncols;
        if (tid >= total_threads) return;

        uint k_tr = tid / ncols;
        uint col = tid % ncols;
        uint slot = uint(slot_idx[k_tr]);
        uint ncell = uint(NLEV) * ncols;
        float inv_dt = inv_dt_arr[0];

        float carried_strat = 0.0f;
        float carried_conv = 0.0f;

        for (int lev = 0; lev < NLEV; ++lev) {{
            uint c_idx = uint(lev) * ncols + col;
            uint q_idx = (k_tr * uint(NLEV) + uint(lev)) * ncols + col;
            uint s_base = slot * ncell + c_idx;

            float q_val = max(q_in[q_idx], 0.0f);
            float rem_frac = slot_rates[0 * n_slots * ncell + s_base];
            float sh_b = slot_rates[1 * n_slots * ncell + s_base];
            float sh_f = slot_rates[2 * n_slots * ncell + s_base];
            float sh_c = slot_rates[3 * n_slots * ncell + s_base];

            float dm_k = env_in[0 * ncell + c_idx];
            float evap_s = env_in[1 * ncell + c_idx];
            float evap_c = env_in[2 * ncell + c_idx];

            float dq_k = -(rem_frac * q_val) * inv_dt;
            float rem_flux = -dq_k * dm_k;

            float incoming = carried_strat + rem_flux * sh_b;
            float rel_strat = incoming * evap_s;
            carried_strat = incoming - rel_strat + rem_flux * sh_f;

            float tot_conv = carried_conv + rem_flux * sh_c;
            float rel_conv = tot_conv * evap_c;
            carried_conv = tot_conv - rel_conv;

            dq_out[q_idx] = dq_k + (rel_strat + rel_conv) / dm_k;
        }}
    """
    kern = mx.fast.metal_kernel(
        name=f"wetdep_reinject_l{nlev}",
        input_names=["meta_i", "inv_dt_arr", "slot_idx", "q_in", "slot_rates", "env_in"],
        output_names=["dq_out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
    )
    _REINJECT_KERNEL_CACHE[nlev] = kern
    return kern


def run_wetdep_reinject_metal(
    q_stack: jax.Array,
    slot_rates: jax.Array,
    slot_idx: tuple[int, ...],
    env_stack: jax.Array,
    dt: float,
) -> jax.Array:
    """Run fused wet-deposition removal + stratiform/convective re-evaporation."""
    k_tot, nlev, ncols = q_stack.shape
    n_slots = slot_rates.shape[1]
    meta_i = mx.array([k_tot, ncols, n_slots], dtype=mx.int32)
    inv_dt_mx = mx.array([1.0 / float(dt)], dtype=mx.float32)
    slot_idx_mx = mx.array(list(slot_idx), dtype=mx.int32)

    q_mx = mx.array(np.asarray(q_stack))
    rates_mx = mx.array(np.asarray(slot_rates))
    env_mx = mx.array(np.asarray(env_stack))

    kern = _get_wetdep_reinject_kernel(nlev)
    total_threads = k_tot * ncols
    gx = ((total_threads + 255) // 256) * 256
    (dq_mx,) = kern(
        inputs=[meta_i, inv_dt_mx, slot_idx_mx, q_mx, rates_mx, env_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(k_tot, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    mx.eval(dq_mx)
    return jax.device_put(np.array(dq_mx, copy=False))


def _get_wetdep_fused_col_kernel(
    n_modes: int,
    n_slots: int,
    k_tot: int,
    nlev: int,
    mode_roles_i: tuple[int, ...],
    slot_idx: tuple[int, ...],
):
    key = (n_modes, n_slots, k_tot, nlev, mode_roles_i, slot_idx)
    kern = _FUSED_COL_KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    carry_decls = "\n        ".join(
        f"float cs_{k} = 0.0f, cc_{k} = 0.0f, dep_{k} = 0.0f;"
        for k in range(k_tot)
    )
    slot_decls = "\n            ".join(
        f"float s_rem_{s} = 0.0f, s_shb_{s} = 0.0f, s_shf_{s} = 0.0f, s_shc_{s} = 0.0f;"
        for s in range(n_slots)
    )

    mode_blocks = []
    for m in range(n_modes):
        role_id = int(mode_roles_i[m * 3 + 0])
        num_slot = int(mode_roles_i[m * 3 + 1])
        mass_slot = int(mode_roles_i[m * 3 + 2])
        mass_write = ""
        if mass_slot >= 0:
            mass_write = f"""
                {{
                    float b_u = max(below_strat_mass, 0.0f);
                    float f_u = max(form_mass, 0.0f);
                    float c_u = max(conv_mass, 0.0f);
                    float rate_u = b_u + f_u + c_u;
                    s_rem_{mass_slot} = neg_expm1_neg_f32(rate_u * dt);
                    bool live_u = (rate_u > RATE_FLOOR);
                    float inv_r = live_u ? (1.0f / rate_u) : 0.0f;
                    s_shb_{mass_slot} = live_u ? (b_u * inv_r) : 0.0f;
                    s_shf_{mass_slot} = live_u ? (f_u * inv_r) : 0.0f;
                    s_shc_{mass_slot} = live_u ? (c_u * inv_r) : 0.0f;
                }}"""
        mode_blocks.append(f"""
            {{
                const int m = {m};
                const int role_id = {role_id};
                const int m8 = {m * 8};
                float dgnum = mode_meta_f[m8 + 0];
                float cmedr = mode_meta_f[m8 + 1];
                float ln_sig = mode_meta_f[m8 + 2];
                bool can_act = (mode_meta_f[m8 + 3] > 0.5f);
                float csr_wat = mode_meta_f[m8 + 5];
                float csr_mix = mode_meta_f[m8 + 6];
                float csr_ice = mode_meta_f[m8 + 7];

                float r_w = r_wet[{m}u * ncell + c_idx];
                float ratio_g = max(2.0f * r_w, 1.0e-12f) / dgnum;
                float xg = max(log(ratio_g) * INV_DLN_DG, -7.0f);
                float j_fl = clamp(floor(xg), -7.0f, 11.0f);
                int idx_g = int(j_fl) + 7;
                float fg = xg - j_fl;
                int base_ln_n = {(m * 2 + 0) * 20} + idx_g;
                int base_ln_v = {(m * 2 + 1) * 20} + idx_g;
                float coef_num = exp(ln_table[base_ln_n] + fg * (ln_table[base_ln_n + 1] - ln_table[base_ln_n]));
                float coef_mass = exp(ln_table[base_ln_v] + fg * (ln_table[base_ln_v + 1] - ln_table[base_ln_v]));

                float below_strat_num, below_strat_mass;
                if (scheme_id != 0) {{
                    float mr_num_um = min(r_w, 50.0e-6f) * 1.0e6f;
                    float mr_mass_um = min(r_w * cmedr, 50.0e-6f) * 1.0e6f;
                    int bn1, bn2, bm1, bm2;
                    aerosol_bins_f32(mr_num_um, croft_caero, bc_r7492, bn1, bn2);
                    aerosol_bins_f32(mr_mass_um, croft_caero, bc_r7492, bm1, bm2);
                    float sfrain_n = interp2d_table_f32(
                        croft_bcrn, croft_crain, croft_caero, pfrain, mr_num_um, rx1, rx2, bn1, bn2, bc_r7492
                    );
                    float sfrain_m = interp2d_table_f32(
                        croft_bcrm, croft_crain, croft_caero, pfrain, mr_mass_um, rx1, rx2, bm1, bm2, bc_r7492
                    );
                    float sfsnow_n = 0.0f;
                    float sfsnow_m = 0.0f;
                    if (pfsnow > ZEPS) {{
                        float eff_n = bilinterp_f32(
                            0.0f, mr_num_um, 1.0f, 1.0f, croft_caero[bn1], croft_caero[bn2],
                            croft_snow[bn1], croft_snow[bn2], croft_snow[bn1], croft_snow[bn2]
                        );
                        float eff_m = bilinterp_f32(
                            0.0f, mr_mass_um, 1.0f, 1.0f, croft_caero[bm1], croft_caero[bm2],
                            croft_snow[bm1], croft_snow[bm2], croft_snow[bm1], croft_snow[bm2]
                        );
                        sfsnow_n = SNOW_SCALE * pfsnow * eff_n;
                        sfsnow_m = SNOW_SCALE * pfsnow * eff_m;
                    }}
                    float rem_n = neg_expm1_neg_f32((sfrain_n + sfsnow_n) * dt);
                    float rem_m = neg_expm1_neg_f32((sfrain_m + sfsnow_m) * dt);
                    below_strat_num = frac_to_rate_f32(precip_cover * rem_n, inv_dt);
                    below_strat_mass = frac_to_rate_f32(precip_cover * rem_m, inv_dt);
                }} else {{
                    float f_pos = max(flux_in, 0.0f);
                    below_strat_num = sol_factb * coef_num * f_pos;
                    below_strat_mass = sol_factb * coef_mass * f_pos;
                }}

                float rem_cv_n = neg_expm1_neg_f32(sol_factb * coef_num * conv_flux_in * dt);
                float rem_cv_m = neg_expm1_neg_f32(sol_factb * coef_mass * conv_flux_in * dt);
                float below_conv_num = frac_to_rate_f32(conv_cover * rem_cv_n, inv_dt);
                float below_conv_mass = frac_to_rate_f32(conv_cover * rem_cv_m, inv_dt);

                float imp_nw = 0.0f, imp_ni = 0.0f, imp_mw = 0.0f, imp_mi = 0.0f;
                if (imp_mode != 0) {{
                    float mr_num_um = min(r_w, 50.0e-6f) * 1.0e6f;
                    float mr_mass_um = min(r_w * cmedr, 50.0e-6f) * 1.0e6f;
                    int in1, in2, im1, im2;
                    aerosol_bins_f32(mr_num_um, imp_caero, imp_r7492, in1, in2);
                    aerosol_bins_f32(mr_mass_um, imp_caero, imp_r7492, im1, im2);
                    imp_nw = clamp(interp2d_table_f32(
                        imp_dropn, cdrop_axis, imp_caero, reffl, mr_num_um, di1, di2, in1, in2, imp_r7492
                    ), 0.0f, 1.0f);
                    imp_mw = clamp(interp2d_table_f32(
                        imp_dropm, cdrop_axis, imp_caero, reffl, mr_mass_um, di1, di2, im1, im2, imp_r7492
                    ), 0.0f, 1.0f);
                    float kern_n = max(interp2d_table_f32(
                        imp_plate, imp_cplate, imp_caero, reffi, mr_num_um, pi1, pi2, in1, in2, imp_r7492
                    ), 0.0f);
                    float kern_m = max(interp2d_table_f32(
                        imp_plate, imp_cplate, imp_caero, reffi, mr_mass_um, pi1, pi2, im1, im2, imp_r7492
                    ), 0.0f);
                    imp_ni = clamp(neg_expm1_neg_f32(kern_n * 1.0e-6f * icnc_m3 * dt), 0.0f, 1.0f);
                    imp_mi = clamp(neg_expm1_neg_f32(kern_m * 1.0e-6f * icnc_m3 * dt), 0.0f, 1.0f);
                }}

                float form_num = 0.0f;
                float form_mass = 0.0f;
                float conv_num = below_conv_num;
                float conv_mass = below_conv_mass;
                float pwat = 1.0f - pice;

                if (can_act) {{
                    conv_num += rate_conv_ic;
                    conv_mass += rate_conv_ic;
                    if (scheme_id == 2) {{
                        float fn_w = 0.0f, fm_w = 0.0f, fn_i = 0.0f, fm_i = 0.0f;
                        if (role_id > 0) {{
                            float rad_m = nuc_rad[{m}u * ncell + c_idx];
                            float nfrac_m = nuc_frac[{m}u * ncell + c_idx];
                            bool ok_w = (cdnc_ic > ZEPS_MASS) && (nuc_na > ZEPS);
                            float xie_w = ok_w
                                ? (1.0f - 2.0f * clamp((cdnc_ic * rho * nfrac_m) / nuc_na, 0.0f, 1.0f))
                                : 1.0f;
                            float ratio_i = 0.0f;
                            if (role_id == 3) {{
                                ratio_i = (n_cs > ZEPS) ? (icnc_ic / n_cs) : 0.0f;
                            }} else if (role_id == 2) {{
                                ratio_i = (n_as > ZEPS) ? (max(icnc_ic - n_cs, 0.0f) / n_as) : 0.0f;
                            }} else if (role_id == 1) {{
                                ratio_i = (n_ks > ZEPS) ? (max(icnc_ic - n_cs - n_as, 0.0f) / n_ks) : 0.0f;
                            }}
                            float xie_i = (icnc_ic > ZEPS_MASS)
                                ? (1.0f - 2.0f * clamp(ratio_i, 0.0f, 1.0f))
                                : 1.0f;
                            float rc_w = ham_m7_invertlogtail_f32(rad_m, xie_w, ln_sig);
                            fn_w = clamp(ham_logtail_f32(rad_m, rc_w, ln_sig, 1.0f), 0.0f, 1.0f);
                            fm_w = clamp(ham_logtail_f32(rad_m, rc_w, ln_sig, cmedr), 0.0f, 1.0f);
                            float rc_i = ham_m7_invertlogtail_f32(rad_m, xie_i, ln_sig);
                            fn_i = clamp(ham_logtail_f32(rad_m, rc_i, ln_sig, 1.0f), 0.0f, 1.0f);
                            fm_i = clamp(ham_logtail_f32(rad_m, rc_i, ln_sig, cmedr), 0.0f, 1.0f);
                        }}
                        float fl_n = (imp_mode != 0) ? min(fn_w + imp_nw, 1.0f) : fn_w;
                        float fi_n = (imp_mode != 0) ? min(fn_i + imp_ni, 1.0f) : fn_i;
                        float fl_m = (imp_mode != 0) ? min(fm_w + imp_mw, 1.0f) : fm_w;
                        float fi_m = (imp_mode != 0) ? min(fm_i + imp_mi, 1.0f) : fm_i;
                        form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_n * f_wat + pice * fi_n * f_ice), inv_dt);
                        form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_m * f_wat + pice * fi_m * f_ice), inv_dt);
                    }} else if (strat_nuc_mode == 0) {{
                        float fl_reg = is_mixed ? csr_mix : csr_wat;
                        float fi_reg = is_cold ? csr_ice : (is_mixed ? csr_mix : csr_wat);
                        float fl_n = (imp_mode != 0) ? min(fl_reg + imp_nw, 1.0f) : fl_reg;
                        float fi_n = (imp_mode != 0) ? min(fi_reg + imp_ni, 1.0f) : fi_reg;
                        float fl_m = (imp_mode != 0) ? min(fl_reg + imp_mw, 1.0f) : fl_reg;
                        float fi_m = (imp_mode != 0) ? min(fi_reg + imp_mi, 1.0f) : fi_reg;
                        form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_n * f_wat + pice * fi_n * f_ice), inv_dt);
                        form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_m * f_wat + pice * fi_m * f_ice), inv_dt);
                    }} else if (has_jam_act != 0) {{
                        float nl_n = alt_nuc[uint(0 * N_MODES + m) * ncell + c_idx];
                        float nl_m = alt_nuc[uint(1 * N_MODES + m) * ncell + c_idx];
                        float ni_n = alt_nuc[uint(2 * N_MODES + m) * ncell + c_idx];
                        float ni_m = alt_nuc[uint(3 * N_MODES + m) * ncell + c_idx];
                        float fl_n = (imp_mode != 0) ? min(nl_n + imp_nw, 1.0f) : nl_n;
                        float fi_n = (imp_mode != 0) ? min(ni_n + imp_ni, 1.0f) : ni_n;
                        float fl_m = (imp_mode != 0) ? min(nl_m + imp_mw, 1.0f) : nl_m;
                        float fi_m = (imp_mode != 0) ? min(ni_m + imp_mi, 1.0f) : ni_m;
                        form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_n * f_wat + pice * fi_n * f_ice), inv_dt);
                        form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_m * f_wat + pice * fi_m * f_ice), inv_dt);
                    }} else {{
                        form_num = fallback_form_base;
                        form_mass = fallback_form_base;
                        if (imp_mode != 0) {{
                            form_num += incloud_scale * frac_to_rate_f32(cf_proc * (pwat * imp_nw * f_wat + pice * imp_ni * f_ice), inv_dt);
                            form_mass += incloud_scale * frac_to_rate_f32(cf_proc * (pwat * imp_mw * f_wat + pice * imp_mi * f_ice), inv_dt);
                        }}
                    }}
                }} else if (scheme_id != 2 && strat_nuc_mode == 0) {{
                    float fl_reg = is_mixed ? csr_mix : csr_wat;
                    float fi_reg = is_cold ? csr_ice : (is_mixed ? csr_mix : csr_wat);
                    float fl_n = (imp_mode != 0) ? min(fl_reg + imp_nw, 1.0f) : fl_reg;
                    float fi_n = (imp_mode != 0) ? min(fi_reg + imp_ni, 1.0f) : fi_reg;
                    float fl_m = (imp_mode != 0) ? min(fl_reg + imp_mw, 1.0f) : fl_reg;
                    float fi_m = (imp_mode != 0) ? min(fi_reg + imp_mi, 1.0f) : fi_reg;
                    form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_n * f_wat + pice * fi_n * f_ice), inv_dt);
                    form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_m * f_wat + pice * fi_m * f_ice), inv_dt);
                }} else if (imp_mode != 0) {{
                    form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * imp_nw * f_wat + pice * imp_ni * f_ice), inv_dt);
                    form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * imp_mw * f_wat + pice * imp_mi * f_ice), inv_dt);
                }}

                {{
                    float b_u = max(below_strat_num, 0.0f);
                    float f_u = max(form_num, 0.0f);
                    float c_u = max(conv_num, 0.0f);
                    float rate_u = b_u + f_u + c_u;
                    s_rem_{num_slot} = neg_expm1_neg_f32(rate_u * dt);
                    bool live_u = (rate_u > RATE_FLOOR);
                    float inv_r = live_u ? (1.0f / rate_u) : 0.0f;
                    s_shb_{num_slot} = live_u ? (b_u * inv_r) : 0.0f;
                    s_shf_{num_slot} = live_u ? (f_u * inv_r) : 0.0f;
                    s_shc_{num_slot} = live_u ? (c_u * inv_r) : 0.0f;
                }}{mass_write}
            }}""")

    tracer_updates = []
    dep_writes = []
    for k_tr in range(k_tot):
        s = int(slot_idx[k_tr])
        tracer_updates.append(f"""
            {{
                uint q_idx = {k_tr}u * ncell + c_idx;
                float q_val = max(q_in[q_idx], 0.0f);
                float dq_k = -(s_rem_{s} * q_val) * inv_dt;
                float rem_flux = -dq_k * dm_k;
                float incoming = cs_{k_tr} + rem_flux * s_shb_{s};
                float rel_s = incoming * evap_s;
                cs_{k_tr} = incoming - rel_s + rem_flux * s_shf_{s};
                float tot_c = cc_{k_tr} + rem_flux * s_shc_{s};
                float rel_c = tot_c * evap_c;
                cc_{k_tr} = tot_c - rel_c;
                float dq_tot = dq_k + (rel_s + rel_c) * inv_dm_k;
                dq_out[q_idx] = dq_tot;
                dep_{k_tr} -= dq_tot * dm_k;
            }}""")
        dep_writes.append(f"dep_flux_out[{k_tr}u * ncols + col] = dep_{k_tr};")

    modes_src = "\n".join(mode_blocks)
    tracers_src = "\n".join(tracer_updates)
    dep_writes_src = "\n        ".join(dep_writes)

    src = f"""
        const int N_MODES = {n_modes};
        const int NLEV = {nlev};
        const float ZEPS = 2.22044605e-16f;
        const float ZEPS_MASS = 1.0e-30f;
        const float FLUX_FLOOR = 1.0e-20f;
        const float INV_DLN_DG = 4.4814201177245515f;
        const float SNOW_SCALE = 0.6f / 0.027f;
        const float RATE_FLOOR = 1.0e-15f;

        uint col = thread_position_in_grid.x;
        uint ncols = uint(meta_i[0]);
        if (col >= ncols) return;
        uint ncell = uint(NLEV) * ncols;

        int scheme_id = meta_i[1];
        int bc_r7492 = meta_i[2];
        int imp_mode = meta_i[3];
        int strat_nuc_mode = meta_i[4];
        int has_jam_act = meta_i[5];
        int ks_q_idx = meta_i[6];
        int as_q_idx = meta_i[7];
        int cs_q_idx = meta_i[8];

        float dt = params_f[0];
        float inv_dt = 1.0f / dt;
        float incloud_scale = params_f[1];
        float sol_factb = params_f[2];
        float tmelt = params_f[3];
        float cthomi = params_f[4];

        const device float* croft_crain = static_tab + 0;
        const device float* croft_caero = static_tab + 10;
        const device float* croft_bcrn = static_tab + 71;
        const device float* croft_bcrm = static_tab + 681;
        const device float* croft_snow = static_tab + 1291;
        const device float* imp_caero = static_tab + 1352;
        const device float* imp_cdrop_ham = static_tab + 1413;
        const device float* imp_cdrop_r7492 = static_tab + 1424;
        const device float* imp_cplate = static_tab + 1435;
        const device float* imp_dropn = static_tab + 1470;
        const device float* imp_dropm = static_tab + 2080;
        const device float* imp_plate = static_tab + 2690;

        int imp_r7492 = (imp_mode == 2) ? 1 : 0;
        const device float* cdrop_axis = (imp_r7492 != 0) ? imp_cdrop_r7492 : imp_cdrop_ham;

        float raw_strat_cum = 0.0f;
        float prev_strat_flux = 0.0f;
        {carry_decls}

        for (int lev = 0; lev < NLEV; ++lev) {{
            uint c_idx = uint(lev) * ncols + col;

            float dm_k = cell_env[0 * ncell + c_idx];
            float inv_dm_k = 1.0f / dm_k;
            float p_form_dm = cell_env[1 * ncell + c_idx];
            float evap_c = cell_env[2 * ncell + c_idx];
            float p_evap_dm = cell_env[3 * ncell + c_idx];

            float flux_in = prev_strat_flux;
            raw_strat_cum += (p_form_dm - p_evap_dm);
            prev_strat_flux = max(raw_strat_cum, 0.0f);
            float evap_s = (flux_in > FLUX_FLOOR)
                ? clamp(p_evap_dm / max(flux_in, FLUX_FLOOR), 0.0f, 1.0f)
                : 0.0f;

            float conv_flux_in = max(cell_env[4 * ncell + c_idx], 0.0f);
            float conv_cover = cell_env[5 * ncell + c_idx];
            float rate_conv_ic = cell_env[6 * ncell + c_idx];
            float f_wat = cell_env[7 * ncell + c_idx];
            float f_ice = cell_env[8 * ncell + c_idx];
            float pice = cell_env[9 * ncell + c_idx];
            float cf_proc = cell_env[10 * ncell + c_idx];
            float pfrain = cell_env[11 * ncell + c_idx];
            float pfsnow = cell_env[12 * ncell + c_idx];
            float precip_cover = cell_env[13 * ncell + c_idx];
            float reffl = cell_env[14 * ncell + c_idx];
            float reffi = cell_env[15 * ncell + c_idx];
            float icnc = cell_env[16 * ncell + c_idx];
            float temp = cell_env[17 * ncell + c_idx];
            float rho = cell_env[18 * ncell + c_idx];
            float cdnc_ic = cell_env[19 * ncell + c_idx];
            float nuc_na = cell_env[20 * ncell + c_idx];
            float cf_tot = cell_env[21 * ncell + c_idx];
            float fallback_form_base = cell_env[22 * ncell + c_idx];

            int rx1 = 0, rx2 = 0;
            if (scheme_id != 0 && pfrain > 0.0f) {{
                float frac = floor(2.0f * log10(3600.0f * pfrain) + 5.0f);
                float upper = (bc_r7492 != 0) ? (frac + 1.0f) : (max(frac, 0.0f) + 1.0f);
                rx1 = int(clamp(frac, 0.0f, 9.0f));
                rx2 = int(clamp(upper, 0.0f, 9.0f));
            }}

            int di1 = 0, di2 = 0, pi1 = 0, pi2 = 0;
            float icnc_m3 = icnc * rho;
            if (imp_mode != 0) {{
                if (reffl > ZEPS) {{
                    float fd = floor(reffl / 5.0f);
                    di1 = int(clamp(fd, 0.0f, 9.0f));
                    di2 = int(clamp(fd + 1.0f, 0.0f, 9.0f));
                }}
                if (icnc_m3 >= ZEPS) {{
                    float pstep = (imp_r7492 != 0) ? 50.0f : 25.0f;
                    if (reffi >= 50.0f) {{
                        float gp = floor(reffi / pstep);
                        pi1 = int(clamp(8.0f + gp, 0.0f, 34.0f));
                        pi2 = int(clamp(9.0f + gp, 0.0f, 34.0f));
                    }} else if (reffi >= 1.0f) {{
                        float fp = floor(reffi / 5.0f);
                        pi1 = int(clamp(fp, 0.0f, 10.0f));
                        pi2 = int(clamp(fp + 1.0f, 0.0f, 10.0f));
                    }}
                }}
            }}

            float icnc_ic = 0.0f, n_ks = 0.0f, n_as = 0.0f, n_cs = 0.0f;
            if (scheme_id == 2) {{
                icnc_ic = icnc * cf_tot;
                n_ks = (ks_q_idx >= 0) ? (q_in[uint(ks_q_idx) * ncell + c_idx] * cf_tot) : 0.0f;
                n_as = (as_q_idx >= 0) ? (q_in[uint(as_q_idx) * ncell + c_idx] * cf_tot) : 0.0f;
                n_cs = (cs_q_idx >= 0) ? (q_in[uint(cs_q_idx) * ncell + c_idx] * cf_tot) : 0.0f;
            }}

            bool is_mixed = (temp <= tmelt) && (temp > cthomi);
            bool is_cold = (temp <= cthomi);

            {slot_decls}
            {modes_src}
            {tracers_src}
        }}

        {dep_writes_src}
    """
    kern = mx.fast.metal_kernel(
        name=f"wetdep_fused_col_m{n_modes}_k{k_tot}_l{nlev}",
        input_names=[
            "meta_i",
            "params_f",
            "mode_meta_f",
            "static_tab",
            "ln_table",
            "cell_env",
            "r_wet",
            "nuc_rad",
            "nuc_frac",
            "alt_nuc",
            "q_in",
        ],
        output_names=["dq_out", "dep_flux_out"],
        header=_SLOTS_HEADER,
        source=src,
    )
    _FUSED_COL_KERNEL_CACHE[key] = kern
    return kern


def run_wetdep_full_metal(
    *,
    q_stack: Any,
    cell_env: jax.Array,
    r_wet: jax.Array,
    nuc_rad: jax.Array,
    nuc_frac: jax.Array,
    alt_nuc: jax.Array,
    ln_table: jax.Array,
    params_f: jax.Array,
    mode_meta_f: jax.Array,
    mode_roles_i: tuple[int, ...],
    slot_idx: tuple[int, ...],
    meta_flags: tuple[int, ...],
    n_modes: int,
    n_slots: int,
    return_mx: bool = False,
) -> tuple[Any, jax.Array]:
    """Evaluate per-mode scavenging, re-evaporation, and column deposition in one pass."""
    k_tot, nlev, ncols = q_stack.shape

    (static_tab_mx,) = _get_static_tables_mx()
    meta_mx = mx.array([ncols, *meta_flags], dtype=mx.int32)
    params_f_mx = (
        params_f if isinstance(params_f, mx.array) else _as_f32_mx(params_f)
    )
    mode_meta_mx = (
        mode_meta_f
        if isinstance(mode_meta_f, mx.array)
        else _as_f32_mx(mode_meta_f)
    )
    ln_table_mx = (
        ln_table if isinstance(ln_table, mx.array) else _as_f32_mx(ln_table)
    )

    q_mx = _as_f32_mx(q_stack)
    cell_env_mx = _as_f32_mx(cell_env)
    r_wet_mx = _as_f32_mx(r_wet)
    nuc_rad_mx = _as_f32_mx(nuc_rad)
    nuc_frac_mx = _as_f32_mx(nuc_frac)
    alt_nuc_mx = _as_f32_mx(alt_nuc)

    fused_kern = _get_wetdep_fused_col_kernel(
        n_modes, n_slots, k_tot, nlev, mode_roles_i, slot_idx
    )
    gx_cols = ((ncols + 255) // 256) * 256
    dq_mx, dep_flux_mx = fused_kern(
        inputs=[
            meta_mx,
            params_f_mx,
            mode_meta_mx,
            static_tab_mx,
            ln_table_mx,
            cell_env_mx,
            r_wet_mx,
            nuc_rad_mx,
            nuc_frac_mx,
            alt_nuc_mx,
            q_mx,
        ],
        grid=(gx_cols, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(k_tot, nlev, ncols), (k_tot, ncols)],
        output_dtypes=[mx.float32, mx.float32],
    )
    mx.eval(dq_mx, dep_flux_mx)
    dep_flux_jax = jax.device_put(np.array(dep_flux_mx, copy=False))
    if return_mx:
        return dq_mx, dep_flux_jax
    return jax.device_put(np.array(dq_mx, copy=False)), dep_flux_jax


def build_wetdep_cell_env_mlx(
    *,
    jax_env_j: jax.Array,
    cld_out3d_mx: Any,
    q_cloud_mx: Any,
    rho_mx: Any,
    cdncact_mx: Any,
    dt_f: float,
    scheme_id: int,
    imp_mode: int,
    has_rate_conv_ic: int,
) -> Any:
    """Assemble the 23-channel `cell_env` directly in MLX from `cld_out3d_mx`."""
    _, nlev, ncols = cld_out3d_mx.shape
    ncell = nlev * ncols
    key = (int(scheme_id), int(imp_mode), int(has_rate_conv_ic))
    kern = _BUILD_ENV_KERNEL_CACHE.get(key)
    if kern is None:
        src = f"""
            const int SCHEME_ID = {int(scheme_id)};
            const int IMP_MODE = {int(imp_mode)};
            const int HAS_CONV_IC = {int(has_rate_conv_ic)};
            const float LEDGER_MIN = 1.0e-10f;
            const float NUM_FLOOR = 1.0e-3f;

            uint idx = thread_position_in_grid.x;
            uint ncell = uint(meta_i[0]);
            if (idx >= ncell) return;

            float dt = dt_buf[0];
            float temp = jax_env[0 * ncell + idx];
            float dz = jax_env[1 * ncell + idx];
            float qc_g = max(jax_env[2 * ncell + idx], 0.0f);
            float qi_g = max(jax_env[3 * ncell + idx], 0.0f);
            float conv_evap = jax_env[4 * ncell + idx];
            float conv_flux = jax_env[5 * ncell + idx];
            float conv_cover = jax_env[6 * ncell + idx];
            float rate_conv_ic = (HAS_CONV_IC != 0) ? jax_env[7 * ncell + idx] : 0.0f;

            float rho = rho_in[idx];
            float dm = rho * dz;
            float p_form_dm = max(cld_out3d[9 * ncell + idx], 0.0f) * dm;
            float p_evap_dm = max(cld_out3d[10 * ncell + idx], 0.0f) * dm;

            float il = max(cld_out3d[11 * ncell + idx], 0.0f);
            float ii = max(cld_out3d[12 * ncell + idx], 0.0f);
            float form_wat = max(cld_out3d[13 * ncell + idx] + cld_out3d[15 * ncell + idx], 0.0f) * dt;
            float form_ice = max(cld_out3d[14 * ncell + idx], 0.0f) * dt;
            float f_wat = clamp(form_wat / max(il, LEDGER_MIN), 0.0f, 1.0f);
            float f_ice = clamp(form_ice / max(ii, LEDGER_MIN), 0.0f, 1.0f);
            float pool = il + ii;
            float form = form_wat + form_ice;
            float pice_led = (pool > LEDGER_MIN)
                ? (ii / max(pool, LEDGER_MIN))
                : ((form > LEDGER_MIN) ? (form_ice / max(form, LEDGER_MIN)) : 0.0f);
            bool has_ledger = (pool > LEDGER_MIN) || (form > LEDGER_MIN);
            float cond_g = qc_g + qi_g;
            float pice_cond = (cond_g > LEDGER_MIN) ? (qi_g / cond_g) : 0.0f;
            float pice = has_ledger ? pice_led : pice_cond;

            float cf_proc = clamp(cld_out3d[16 * ncell + idx], 0.0f, 1.0f);
            float pfrain = (SCHEME_ID != 0) ? cld_out3d[21 * ncell + idx] : 0.0f;
            float pfsnow = (SCHEME_ID != 0) ? cld_out3d[22 * ncell + idx] : 0.0f;
            float precip_cover = (SCHEME_ID != 0)
                ? clamp(cld_out3d[20 * ncell + idx], 0.0f, 1.0f)
                : 0.0f;
            float reffl = (IMP_MODE != 0) ? cld_out3d[18 * ncell + idx] : 0.0f;
            float reffi = (IMP_MODE != 0) ? cld_out3d[19 * ncell + idx] : 0.0f;
            float icnc = max(q_cloud[0 * ncell + idx] - NUM_FLOOR, 0.0f);

            float cf_tot = 0.0f;
            float cdnc_ic = 0.0f;
            float nuc_na = 0.0f;
            if (SCHEME_ID == 2) {{
                cf_tot = cld_out3d[6 * ncell + idx];
                cdnc_ic = max(q_cloud[1 * ncell + idx], 0.0f) * cf_tot;
                nuc_na = cdncact_in[idx];
            }}

            cell_env[0 * ncell + idx] = dm;
            cell_env[1 * ncell + idx] = p_form_dm;
            cell_env[2 * ncell + idx] = conv_evap;
            cell_env[3 * ncell + idx] = p_evap_dm;
            cell_env[4 * ncell + idx] = conv_flux;
            cell_env[5 * ncell + idx] = conv_cover;
            cell_env[6 * ncell + idx] = rate_conv_ic;
            cell_env[7 * ncell + idx] = f_wat;
            cell_env[8 * ncell + idx] = f_ice;
            cell_env[9 * ncell + idx] = pice;
            cell_env[10 * ncell + idx] = cf_proc;
            cell_env[11 * ncell + idx] = pfrain;
            cell_env[12 * ncell + idx] = pfsnow;
            cell_env[13 * ncell + idx] = precip_cover;
            cell_env[14 * ncell + idx] = reffl;
            cell_env[15 * ncell + idx] = reffi;
            cell_env[16 * ncell + idx] = icnc;
            cell_env[17 * ncell + idx] = temp;
            cell_env[18 * ncell + idx] = rho;
            cell_env[19 * ncell + idx] = cdnc_ic;
            cell_env[20 * ncell + idx] = nuc_na;
            cell_env[21 * ncell + idx] = cf_tot;
            cell_env[22 * ncell + idx] = 0.0f;
        """
        kern = mx.fast.metal_kernel(
            name=f"wetdep_build_env_s{scheme_id}_i{imp_mode}_c{has_rate_conv_ic}",
            input_names=[
                "meta_i",
                "dt_buf",
                "jax_env",
                "cld_out3d",
                "q_cloud",
                "rho_in",
                "cdncact_in",
            ],
            output_names=["cell_env"],
            header=_SLOTS_HEADER,
            source=src,
        )
        _BUILD_ENV_KERNEL_CACHE[key] = kern

    jax_env_mx = _as_f32_mx(jax_env_j)
    meta_i = mx.array([ncell], dtype=mx.int32)
    dt_buf = mx.array([float(dt_f)], dtype=mx.float32)
    cdnc_arg = rho_mx if cdncact_mx is None else cdncact_mx
    gx = ((ncell + 255) // 256) * 256
    (cell_env_mx,) = kern(
        inputs=[
            meta_i,
            dt_buf,
            jax_env_mx,
            cld_out3d_mx,
            q_cloud_mx,
            rho_mx,
            cdnc_arg,
        ],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(23, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    return cell_env_mx


def build_wetdep_cell_env_direct_mlx(
    *,
    tp_mx: Any,
    dz_mx: Any,
    rho_mx: Any,
    qc_qi_mx: Any,
    cld_out3d_mx: Any,
    state_tr_mx: Any,
    acc_tr_mx: Any,
    qni_idx: int,
    qnc_idx: int,
    cdncact_mx: Any,
    conv_out3d_mx: Any,
    conv_ktype_mx: Any,
    dt_f: float,
    updraft_vel_f: float,
    conv_scav_ratio_f: float,
    scheme_id: int,
    imp_mode: int,
    has_conv: bool,
    has_rate_conv_ic: bool,
) -> Any:
    """Build all 23 ``cell_env`` channels (with ``flux_in`` & ``evap_s``) in MLX."""
    _, nlev, ncols = cld_out3d_mx.shape
    key = (
        "direct_env_col",
        int(nlev),
        int(scheme_id),
        int(imp_mode),
        bool(has_conv),
        bool(has_rate_conv_ic),
        int(qni_idx),
        int(qnc_idx),
    )
    kern = _BUILD_ENV_KERNEL_CACHE.get(key)
    if kern is None:
        if has_conv:
            bottom_up_src = """
                int kbase = -1;
                float mfu_base = 0.0f;
                float mass_below_run = 0.0f;
                float mass_below_base = 0.0f;
                for (int lev = NLEV - 1; lev >= 0; --lev) {
                    uint idx = uint(lev) * ncols + col;
                    float dm = rho_in[idx] * dz_in[idx];
                    mass_below_run += dm;
                    cell_env[0u * ncell + idx] = dm;
                    cell_env[5u * ncell + idx] = mass_below_run;
                    float mfu = max(conv_out3d[6u * ncell + idx], 0.0f);
                    if (kbase < 0 && mfu > 0.0f) {
                        kbase = lev;
                        mfu_base = mfu;
                        mass_below_base = mass_below_run;
                    }
                }
                int ktype_col = conv_ktype[col];
                float inv_mb_base = 1.0f / max(mass_below_base, 1.0e-12f);
            """
            conv_ic_expr = (
                """
                    float pform_c = max(conv_out3d[11u * ncell + idx], 0.0f) / dm;
                    float qcond_c = conv_out3d[12u * ncell + idx] + conv_out3d[13u * ncell + idx];
                    rate_conv_ic = (qcond_c > 1.0e-12f)
                        ? (conv_scav_ratio * pform_c / max(qcond_c, 1.0e-30f))
                        : 0.0f;
                """
                if has_rate_conv_ic
                else "rate_conv_ic = 0.0f;"
            )
            conv_lev_src = f"""
                float conv_evap = clamp(conv_out3d[15u * ncell + idx], 0.0f, 1.0f);
                float conv_flux = conv_out3d[10u * ncell + idx];
                float mb_k = cell_env[5u * ncell + idx];
                float zzp = mb_k * inv_mb_base;
                if (ktype_col == 3) zzp *= zzp;
                float mfu_raw = max(conv_out3d[6u * ncell + idx], 0.0f);
                float mfu_eff = (lev > kbase && kbase >= 0) ? (mfu_base * zzp) : mfu_raw;
                float conv_cover = clamp(mfu_eff / (w_u_safe * rho), 0.0f, 1.0f);
                float rate_conv_ic;
                {conv_ic_expr}
            """
        else:
            bottom_up_src = ""
            conv_lev_src = """
                float conv_evap = 0.0f;
                float conv_flux = 0.0f;
                float conv_cover = 0.0f;
                float rate_conv_ic = 0.0f;
            """

        cdnc_src = (
            f"""
                cf_tot = cld_out3d[6u * ncell + idx];
                float qnc_w = state_tr[{qnc_idx}u * ncell + idx] + dt * acc_tr[{qnc_idx}u * ncell + idx];
                cdnc_ic = max(qnc_w, 0.0f) * cf_tot;
                nuc_na = cdncact_in[idx];
            """
            if scheme_id == 2
            else ""
        )

        src = f"""
            const int NLEV = {int(nlev)};
            const int SCHEME_ID = {int(scheme_id)};
            const int IMP_MODE = {int(imp_mode)};
            const float LEDGER_MIN = 1.0e-10f;
            const float NUM_FLOOR = 1.0e-3f;
            const float FLUX_FLOOR = 1.0e-15f;

            uint col = thread_position_in_grid.x;
            uint ncols = uint(meta_i[0]);
            if (col >= ncols) return;
            uint ncell = uint(NLEV) * ncols;

            float dt = env_params[0];
            float w_u_safe = max(env_params[1], 0.01f);
            float conv_scav_ratio = env_params[2];

            {bottom_up_src}

            float raw_strat_cum = 0.0f;
            float prev_strat_flux = 0.0f;

            for (int lev = 0; lev < NLEV; ++lev) {{
                uint idx = uint(lev) * ncols + col;
                float rho = rho_in[idx];
                float dm = {"cell_env[0u * ncell + idx]" if has_conv else "(rho * dz_in[idx])"};
                {"cell_env[0u * ncell + idx] = dm;" if not has_conv else ""}

                float p_form_dm = max(cld_out3d[9u * ncell + idx], 0.0f) * dm;
                float p_evap_dm = max(cld_out3d[10u * ncell + idx], 0.0f) * dm;
                float flux_in = prev_strat_flux;
                raw_strat_cum += (p_form_dm - p_evap_dm);
                prev_strat_flux = max(raw_strat_cum, 0.0f);
                float evap_s = (flux_in > FLUX_FLOOR)
                    ? clamp(p_evap_dm / max(flux_in, FLUX_FLOOR), 0.0f, 1.0f)
                    : 0.0f;

                {conv_lev_src}

                float qc_g = max(qc_qi_in[0u * ncell + idx], 0.0f);
                float qi_g = max(qc_qi_in[1u * ncell + idx], 0.0f);
                float il = max(cld_out3d[11u * ncell + idx], 0.0f);
                float ii = max(cld_out3d[12u * ncell + idx], 0.0f);
                float form_wat = max(cld_out3d[13u * ncell + idx] + cld_out3d[15u * ncell + idx], 0.0f) * dt;
                float form_ice = max(cld_out3d[14u * ncell + idx], 0.0f) * dt;
                float f_wat = clamp(form_wat / max(il, LEDGER_MIN), 0.0f, 1.0f);
                float f_ice = clamp(form_ice / max(ii, LEDGER_MIN), 0.0f, 1.0f);
                float pool = il + ii;
                float form = form_wat + form_ice;
                float pice_led = (pool > LEDGER_MIN)
                    ? (ii / max(pool, LEDGER_MIN))
                    : ((form > LEDGER_MIN) ? (form_ice / max(form, LEDGER_MIN)) : 0.0f);
                bool has_ledger = (pool > LEDGER_MIN) || (form > LEDGER_MIN);
                float cond_g = qc_g + qi_g;
                float pice_cond = (cond_g > LEDGER_MIN) ? (qi_g / cond_g) : 0.0f;
                float pice = has_ledger ? pice_led : pice_cond;

                float cf_proc = clamp(cld_out3d[16u * ncell + idx], 0.0f, 1.0f);
                float pfrain = (SCHEME_ID != 0) ? cld_out3d[21u * ncell + idx] : 0.0f;
                float pfsnow = (SCHEME_ID != 0) ? cld_out3d[22u * ncell + idx] : 0.0f;
                float precip_cover = (SCHEME_ID != 0)
                    ? clamp(cld_out3d[20u * ncell + idx], 0.0f, 1.0f)
                    : 0.0f;
                float reffl = (IMP_MODE != 0) ? cld_out3d[18u * ncell + idx] : 0.0f;
                float reffi = (IMP_MODE != 0) ? cld_out3d[19u * ncell + idx] : 0.0f;
                float qni_w = state_tr[{qni_idx}u * ncell + idx] + dt * acc_tr[{qni_idx}u * ncell + idx];
                float icnc = max(qni_w - NUM_FLOOR, 0.0f);
                float temp = tp_in[idx];

                float cf_tot = 0.0f;
                float cdnc_ic = 0.0f;
                float nuc_na = 0.0f;
                {cdnc_src}

                cell_env[1u * ncell + idx] = evap_s;
                cell_env[2u * ncell + idx] = conv_evap;
                cell_env[3u * ncell + idx] = flux_in;
                cell_env[4u * ncell + idx] = conv_flux;
                cell_env[5u * ncell + idx] = conv_cover;
                cell_env[6u * ncell + idx] = rate_conv_ic;
                cell_env[7u * ncell + idx] = f_wat;
                cell_env[8u * ncell + idx] = f_ice;
                cell_env[9u * ncell + idx] = pice;
                cell_env[10u * ncell + idx] = cf_proc;
                cell_env[11u * ncell + idx] = pfrain;
                cell_env[12u * ncell + idx] = pfsnow;
                cell_env[13u * ncell + idx] = precip_cover;
                cell_env[14u * ncell + idx] = reffl;
                cell_env[15u * ncell + idx] = reffi;
                cell_env[16u * ncell + idx] = icnc;
                cell_env[17u * ncell + idx] = temp;
                cell_env[18u * ncell + idx] = rho;
                cell_env[19u * ncell + idx] = cdnc_ic;
                cell_env[20u * ncell + idx] = nuc_na;
                cell_env[21u * ncell + idx] = cf_tot;
                cell_env[22u * ncell + idx] = 0.0f;
            }}
        """
        in_names = [
            "meta_i",
            "env_params",
            "tp_in",
            "dz_in",
            "rho_in",
            "qc_qi_in",
            "cld_out3d",
            "state_tr",
            "acc_tr",
        ]
        if scheme_id == 2:
            in_names.append("cdncact_in")
        if has_conv:
            in_names.extend(["conv_out3d", "conv_ktype"])
        kern = mx.fast.metal_kernel(
            name=f"wetdep_env_direct_l{int(nlev)}_s{int(scheme_id)}_i{int(imp_mode)}_c{int(has_conv)}_r{int(has_rate_conv_ic)}",
            input_names=in_names,
            output_names=["cell_env"],
            header=_SLOTS_HEADER,
            source=src,
        )
        _BUILD_ENV_KERNEL_CACHE[key] = kern

    meta_i = mx.array([int(ncols)], dtype=mx.int32)
    env_params = mx.array(
        [float(dt_f), float(updraft_vel_f), float(conv_scav_ratio_f)],
        dtype=mx.float32,
    )
    inputs = [
        meta_i,
        env_params,
        tp_mx,
        dz_mx,
        rho_mx,
        qc_qi_mx,
        cld_out3d_mx,
        state_tr_mx,
        acc_tr_mx,
    ]
    if scheme_id == 2:
        inputs.append(cdncact_mx)
    if has_conv:
        inputs.extend([conv_out3d_mx, conv_ktype_mx])
    gx = ((int(ncols) + 63) // 64) * 64
    (cell_env_mx,) = kern(
        inputs=inputs,
        grid=(gx, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(23, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    return cell_env_mx


def _get_wetdep_slots_state_kernel(n_modes: int):
    key = ("slots_state", n_modes)
    kern = _SLOTS_KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    src = f"""
        const int N_MODES = {n_modes};
        const float ZEPS = 2.22044605e-16f;
        const float ZEPS_MASS = 1.0e-30f;
        const float INV_DLN_DG = 4.4814201177245515f;
        const float SNOW_SCALE = 0.6f / 0.027f;
        const float RATE_FLOOR = 1.0e-15f;

        uint c_idx = thread_position_in_grid.x;
        uint ncell = uint(meta_i[0]);
        if (c_idx >= ncell) return;

        int scheme_id = meta_i[1];
        int bc_r7492 = meta_i[2];
        int imp_mode = meta_i[3];
        int strat_nuc_mode = meta_i[4];
        int has_jam_act = meta_i[5];
        int ks_tr = meta_i[6];
        int as_tr = meta_i[7];
        int cs_tr = meta_i[8];
        uint n_slots = uint(meta_i[9]);

        float dt = params_f[0];
        float inv_dt = 1.0f / dt;
        float incloud_scale = params_f[1];
        float sol_factb = params_f[2];
        float tmelt = params_f[3];
        float cthomi = params_f[4];

        const device float* croft_crain = static_tab + 0;
        const device float* croft_caero = static_tab + 10;
        const device float* croft_bcrn = static_tab + 71;
        const device float* croft_bcrm = static_tab + 681;
        const device float* croft_snow = static_tab + 1291;
        const device float* imp_caero = static_tab + 1352;
        const device float* imp_cdrop_ham = static_tab + 1413;
        const device float* imp_cdrop_r7492 = static_tab + 1424;
        const device float* imp_cplate = static_tab + 1435;
        const device float* imp_dropn = static_tab + 1470;
        const device float* imp_dropm = static_tab + 2080;
        const device float* imp_plate = static_tab + 2690;

        float flux_in = cell_env[3u * ncell + c_idx];
        float conv_flux_in = max(cell_env[4u * ncell + c_idx], 0.0f);
        float conv_cover = cell_env[5u * ncell + c_idx];
        float rate_conv_ic = cell_env[6u * ncell + c_idx];
        float f_wat = cell_env[7u * ncell + c_idx];
        float f_ice = cell_env[8u * ncell + c_idx];
        float pice = cell_env[9u * ncell + c_idx];
        float cf_proc = cell_env[10u * ncell + c_idx];
        float pfrain = cell_env[11u * ncell + c_idx];
        float pfsnow = cell_env[12u * ncell + c_idx];
        float precip_cover = cell_env[13u * ncell + c_idx];
        float reffl = cell_env[14u * ncell + c_idx];
        float reffi = cell_env[15u * ncell + c_idx];
        float icnc = cell_env[16u * ncell + c_idx];
        float temp = cell_env[17u * ncell + c_idx];
        float rho = cell_env[18u * ncell + c_idx];
        float cdnc_ic = cell_env[19u * ncell + c_idx];
        float nuc_na = cell_env[20u * ncell + c_idx];
        float cf_tot = cell_env[21u * ncell + c_idx];
        float fallback_form_base = cell_env[22u * ncell + c_idx];

        bool has_below_strat = (scheme_id != 0)
            ? ((precip_cover > 0.0f) && ((pfrain > 0.0f) || (pfsnow > ZEPS)))
            : (flux_in > 0.0f);
        bool has_below_conv = (conv_cover > 0.0f) && (conv_flux_in > 0.0f);
        bool has_form = ((incloud_scale > 0.0f) && (cf_proc > 0.0f) && ((f_wat > 0.0f) || (f_ice > 0.0f)))
            || (fallback_form_base > 0.0f);
        if (!has_below_strat && !has_below_conv && !(rate_conv_ic > 0.0f) && !has_form) {{
            for (uint s = 0u; s < n_slots; ++s) {{
                uint sb = s * ncell + c_idx;
                slot_rates[0u * n_slots * ncell + sb] = 0.0f;
                slot_rates[1u * n_slots * ncell + sb] = -1.0f;
                slot_rates[2u * n_slots * ncell + sb] = 0.0f;
            }}
            return;
        }}

        int rx1 = 0, rx2 = 0;
        if (scheme_id != 0 && has_below_strat && pfrain > 0.0f) {{
            float frac = floor(2.0f * log10(3600.0f * pfrain) + 5.0f);
            float upper = (bc_r7492 != 0) ? (frac + 1.0f) : (max(frac, 0.0f) + 1.0f);
            rx1 = int(clamp(frac, 0.0f, 9.0f));
            rx2 = int(clamp(upper, 0.0f, 9.0f));
        }}

        int di1 = 0, di2 = 0, pi1 = 0, pi2 = 0;
        int imp_r7492 = (imp_mode == 2) ? 1 : 0;
        float icnc_m3 = icnc * rho;
        const device float* cdrop_axis = (imp_r7492 != 0) ? imp_cdrop_r7492 : imp_cdrop_ham;
        if (has_form && imp_mode != 0) {{
            if (reffl > ZEPS) {{
                float fd = floor(reffl / 5.0f);
                di1 = int(clamp(fd, 0.0f, 9.0f));
                di2 = int(clamp(fd + 1.0f, 0.0f, 9.0f));
            }}
            if (icnc_m3 >= ZEPS) {{
                float pstep = (imp_r7492 != 0) ? 50.0f : 25.0f;
                if (reffi >= 50.0f) {{
                    float gp = floor(reffi / pstep);
                    pi1 = int(clamp(8.0f + gp, 0.0f, 34.0f));
                    pi2 = int(clamp(9.0f + gp, 0.0f, 34.0f));
                }} else if (reffi >= 1.0f) {{
                    float fp = floor(reffi / 5.0f);
                    pi1 = int(clamp(fp, 0.0f, 10.0f));
                    pi2 = int(clamp(fp + 1.0f, 0.0f, 10.0f));
                }}
            }}
        }}

        float icnc_ic = 0.0f, n_ks = 0.0f, n_as = 0.0f, n_cs = 0.0f;
        if (has_form && scheme_id == 2) {{
            icnc_ic = icnc * cf_tot;
            n_ks = (ks_tr >= 0) ? (max(state_tr[uint(ks_tr) * ncell + c_idx] + dt * acc_tr[uint(ks_tr) * ncell + c_idx], 0.0f) * cf_tot) : 0.0f;
            n_as = (as_tr >= 0) ? (max(state_tr[uint(as_tr) * ncell + c_idx] + dt * acc_tr[uint(as_tr) * ncell + c_idx], 0.0f) * cf_tot) : 0.0f;
            n_cs = (cs_tr >= 0) ? (max(state_tr[uint(cs_tr) * ncell + c_idx] + dt * acc_tr[uint(cs_tr) * ncell + c_idx], 0.0f) * cf_tot) : 0.0f;
        }}

        bool is_mixed = (temp <= tmelt) && (temp > cthomi);
        bool is_cold = (temp <= cthomi);

        for (int m = 0; m < N_MODES; ++m) {{
            int m8 = m * 8;
            float dgnum = mode_meta_f[m8 + 0];
            float cmedr = mode_meta_f[m8 + 1];
            float ln_sig = mode_meta_f[m8 + 2];
            bool can_act = (mode_meta_f[m8 + 3] > 0.5f);
            float csr_wat = mode_meta_f[m8 + 5];
            float csr_mix = mode_meta_f[m8 + 6];
            float csr_ice = mode_meta_f[m8 + 7];

            int role_id = mode_roles_i[m * 3 + 0];
            int num_slot = mode_roles_i[m * 3 + 1];
            int mass_slot = mode_roles_i[m * 3 + 2];

            float r_w = r_wet[uint(m) * ncell + c_idx];
            float coef_num = 0.0f, coef_mass = 0.0f;
            if (has_below_conv || (scheme_id == 0 && has_below_strat)) {{
                float ratio_g = max(2.0f * r_w, 1.0e-12f) / dgnum;
                float xg = max(log(ratio_g) * INV_DLN_DG, -7.0f);
                float j_fl = clamp(floor(xg), -7.0f, 11.0f);
                int idx_g = int(j_fl) + 7;
                float fg = xg - j_fl;
                int base_ln_n = (m * 2 + 0) * 20 + idx_g;
                int base_ln_v = (m * 2 + 1) * 20 + idx_g;
                coef_num = exp(ln_table[base_ln_n] + fg * (ln_table[base_ln_n + 1] - ln_table[base_ln_n]));
                coef_mass = exp(ln_table[base_ln_v] + fg * (ln_table[base_ln_v + 1] - ln_table[base_ln_v]));
            }}

            float below_strat_num = 0.0f, below_strat_mass = 0.0f;
            if (has_below_strat) {{
                if (scheme_id != 0) {{
                    float mr_num_um = min(r_w, 50.0e-6f) * 1.0e6f;
                    float mr_mass_um = min(r_w * cmedr, 50.0e-6f) * 1.0e6f;
                    int bn1, bn2, bm1, bm2;
                    aerosol_bins_f32(mr_num_um, croft_caero, bc_r7492, bn1, bn2);
                    aerosol_bins_f32(mr_mass_um, croft_caero, bc_r7492, bm1, bm2);
                    float sfrain_n = (pfrain > 0.0f) ? interp2d_table_f32(
                        croft_bcrn, croft_crain, croft_caero, pfrain, mr_num_um, rx1, rx2, bn1, bn2, bc_r7492
                    ) : 0.0f;
                    float sfrain_m = (pfrain > 0.0f) ? interp2d_table_f32(
                        croft_bcrm, croft_crain, croft_caero, pfrain, mr_mass_um, rx1, rx2, bm1, bm2, bc_r7492
                    ) : 0.0f;
                    float sfsnow_n = 0.0f;
                    float sfsnow_m = 0.0f;
                    if (pfsnow > ZEPS) {{
                        float eff_n = bilinterp_f32(
                            0.0f, mr_num_um, 1.0f, 1.0f, croft_caero[bn1], croft_caero[bn2],
                            croft_snow[bn1], croft_snow[bn2], croft_snow[bn1], croft_snow[bn2]
                        );
                        float eff_m = bilinterp_f32(
                            0.0f, mr_mass_um, 1.0f, 1.0f, croft_caero[bm1], croft_caero[bm2],
                            croft_snow[bm1], croft_snow[bm2], croft_snow[bm1], croft_snow[bm2]
                        );
                        sfsnow_n = SNOW_SCALE * pfsnow * eff_n;
                        sfsnow_m = SNOW_SCALE * pfsnow * eff_m;
                    }}
                    float rem_n = neg_expm1_neg_f32((sfrain_n + sfsnow_n) * dt);
                    float rem_m = neg_expm1_neg_f32((sfrain_m + sfsnow_m) * dt);
                    below_strat_num = frac_to_rate_f32(precip_cover * rem_n, inv_dt);
                    below_strat_mass = frac_to_rate_f32(precip_cover * rem_m, inv_dt);
                }} else {{
                    float f_pos = max(flux_in, 0.0f);
                    below_strat_num = sol_factb * coef_num * f_pos;
                    below_strat_mass = sol_factb * coef_mass * f_pos;
                }}
            }}

            float below_conv_num = 0.0f, below_conv_mass = 0.0f;
            if (has_below_conv) {{
                float rem_cv_n = neg_expm1_neg_f32(sol_factb * coef_num * conv_flux_in * dt);
                float rem_cv_m = neg_expm1_neg_f32(sol_factb * coef_mass * conv_flux_in * dt);
                below_conv_num = frac_to_rate_f32(conv_cover * rem_cv_n, inv_dt);
                below_conv_mass = frac_to_rate_f32(conv_cover * rem_cv_m, inv_dt);
            }}

            float form_num = 0.0f;
            float form_mass = 0.0f;
            float conv_num = below_conv_num;
            float conv_mass = below_conv_mass;
            if (can_act) {{
                conv_num += rate_conv_ic;
                conv_mass += rate_conv_ic;
            }}

            if (has_form) {{
                float imp_nw = 0.0f, imp_ni = 0.0f, imp_mw = 0.0f, imp_mi = 0.0f;
                if (imp_mode != 0) {{
                    float mr_num_um = min(r_w, 50.0e-6f) * 1.0e6f;
                    float mr_mass_um = min(r_w * cmedr, 50.0e-6f) * 1.0e6f;
                    int in1, in2, im1, im2;
                    aerosol_bins_f32(mr_num_um, imp_caero, imp_r7492, in1, in2);
                    aerosol_bins_f32(mr_mass_um, imp_caero, imp_r7492, im1, im2);
                    imp_nw = clamp(interp2d_table_f32(
                        imp_dropn, cdrop_axis, imp_caero, reffl, mr_num_um, di1, di2, in1, in2, imp_r7492
                    ), 0.0f, 1.0f);
                    imp_mw = clamp(interp2d_table_f32(
                        imp_dropm, cdrop_axis, imp_caero, reffl, mr_mass_um, di1, di2, im1, im2, imp_r7492
                    ), 0.0f, 1.0f);
                    float kern_n = max(interp2d_table_f32(
                        imp_plate, imp_cplate, imp_caero, reffi, mr_num_um, pi1, pi2, in1, in2, imp_r7492
                    ), 0.0f);
                    float kern_m = max(interp2d_table_f32(
                        imp_plate, imp_cplate, imp_caero, reffi, mr_mass_um, pi1, pi2, im1, im2, imp_r7492
                    ), 0.0f);
                    imp_ni = clamp(neg_expm1_neg_f32(kern_n * 1.0e-6f * icnc_m3 * dt), 0.0f, 1.0f);
                    imp_mi = clamp(neg_expm1_neg_f32(kern_m * 1.0e-6f * icnc_m3 * dt), 0.0f, 1.0f);
                }}

                float pwat = 1.0f - pice;
                if (can_act) {{
                    if (scheme_id == 2) {{
                        float fn_w = 0.0f, fm_w = 0.0f, fn_i = 0.0f, fm_i = 0.0f;
                        if (role_id > 0) {{
                            float rad_m = nuc_rad[uint(m) * ncell + c_idx];
                            float nfrac_m = nuc_frac[uint(m) * ncell + c_idx];
                            bool ok_w = (cdnc_ic > ZEPS_MASS) && (nuc_na > ZEPS);
                            float xie_w = ok_w
                                ? (1.0f - 2.0f * clamp((cdnc_ic * rho * nfrac_m) / nuc_na, 0.0f, 1.0f))
                                : 1.0f;
                            float ratio_i = 0.0f;
                            if (role_id == 3) {{
                                ratio_i = (n_cs > ZEPS) ? (icnc_ic / n_cs) : 0.0f;
                            }} else if (role_id == 2) {{
                                ratio_i = (n_as > ZEPS) ? (max(icnc_ic - n_cs, 0.0f) / n_as) : 0.0f;
                            }} else if (role_id == 1) {{
                                ratio_i = (n_ks > ZEPS) ? (max(icnc_ic - n_cs - n_as, 0.0f) / n_ks) : 0.0f;
                            }}
                            float xie_i = (icnc_ic > ZEPS_MASS)
                                ? (1.0f - 2.0f * clamp(ratio_i, 0.0f, 1.0f))
                                : 1.0f;
                            float rc_w = ham_m7_invertlogtail_f32(rad_m, xie_w, ln_sig);
                            fn_w = clamp(ham_logtail_f32(rad_m, rc_w, ln_sig, 1.0f), 0.0f, 1.0f);
                            fm_w = clamp(ham_logtail_f32(rad_m, rc_w, ln_sig, cmedr), 0.0f, 1.0f);
                            float rc_i = ham_m7_invertlogtail_f32(rad_m, xie_i, ln_sig);
                            fn_i = clamp(ham_logtail_f32(rad_m, rc_i, ln_sig, 1.0f), 0.0f, 1.0f);
                            fm_i = clamp(ham_logtail_f32(rad_m, rc_i, ln_sig, cmedr), 0.0f, 1.0f);
                        }}
                        float fl_n = (imp_mode != 0) ? min(fn_w + imp_nw, 1.0f) : fn_w;
                        float fi_n = (imp_mode != 0) ? min(fn_i + imp_ni, 1.0f) : fn_i;
                        float fl_m = (imp_mode != 0) ? min(fm_w + imp_mw, 1.0f) : fm_w;
                        float fi_m = (imp_mode != 0) ? min(fm_i + imp_mi, 1.0f) : fi_m;
                        form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_n * f_wat + pice * fi_n * f_ice), inv_dt);
                        form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_m * f_wat + pice * fi_m * f_ice), inv_dt);
                    }} else if (strat_nuc_mode == 0) {{
                        float fl_reg = is_mixed ? csr_mix : csr_wat;
                        float fi_reg = is_cold ? csr_ice : (is_mixed ? csr_mix : csr_wat);
                        float fl_n = (imp_mode != 0) ? min(fl_reg + imp_nw, 1.0f) : fl_reg;
                        float fi_n = (imp_mode != 0) ? min(fi_reg + imp_ni, 1.0f) : fi_reg;
                        float fl_m = (imp_mode != 0) ? min(fl_reg + imp_mw, 1.0f) : fl_reg;
                        float fi_m = (imp_mode != 0) ? min(fi_reg + imp_mi, 1.0f) : fi_reg;
                        form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_n * f_wat + pice * fi_n * f_ice), inv_dt);
                        form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_m * f_wat + pice * fi_m * f_ice), inv_dt);
                    }} else if (has_jam_act != 0) {{
                        float nl_n = alt_nuc[uint(0 * N_MODES + m) * ncell + c_idx];
                        float nl_m = alt_nuc[uint(1 * N_MODES + m) * ncell + c_idx];
                        float ni_n = alt_nuc[uint(2 * N_MODES + m) * ncell + c_idx];
                        float ni_m = alt_nuc[uint(3 * N_MODES + m) * ncell + c_idx];
                        float fl_n = (imp_mode != 0) ? min(nl_n + imp_nw, 1.0f) : nl_n;
                        float fi_n = (imp_mode != 0) ? min(ni_n + imp_ni, 1.0f) : ni_n;
                        float fl_m = (imp_mode != 0) ? min(nl_m + imp_mw, 1.0f) : nl_m;
                        float fi_m = (imp_mode != 0) ? min(ni_m + imp_mi, 1.0f) : ni_m;
                        form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_n * f_wat + pice * fi_n * f_ice), inv_dt);
                        form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_m * f_wat + pice * fi_m * f_ice), inv_dt);
                    }} else {{
                        form_num = fallback_form_base;
                        form_mass = fallback_form_base;
                        if (imp_mode != 0) {{
                            form_num += incloud_scale * frac_to_rate_f32(cf_proc * (pwat * imp_nw * f_wat + pice * imp_ni * f_ice), inv_dt);
                            form_mass += incloud_scale * frac_to_rate_f32(cf_proc * (pwat * imp_mw * f_wat + pice * imp_mi * f_ice), inv_dt);
                        }}
                    }}
                }} else if (scheme_id != 2 && strat_nuc_mode == 0) {{
                    float fl_reg = is_mixed ? csr_mix : csr_wat;
                    float fi_reg = is_cold ? csr_ice : (is_mixed ? csr_mix : csr_wat);
                    float fl_n = (imp_mode != 0) ? min(fl_reg + imp_nw, 1.0f) : fl_reg;
                    float fi_n = (imp_mode != 0) ? min(fi_reg + imp_ni, 1.0f) : fi_reg;
                    float fl_m = (imp_mode != 0) ? min(fl_reg + imp_mw, 1.0f) : fl_reg;
                    float fi_m = (imp_mode != 0) ? min(fi_reg + imp_mi, 1.0f) : fi_reg;
                    form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_n * f_wat + pice * fi_n * f_ice), inv_dt);
                    form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * fl_m * f_wat + pice * fi_m * f_ice), inv_dt);
                }} else if (imp_mode != 0) {{
                    form_num = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * imp_nw * f_wat + pice * imp_ni * f_ice), inv_dt);
                    form_mass = incloud_scale * frac_to_rate_f32(cf_proc * (pwat * imp_mw * f_wat + pice * imp_mi * f_ice), inv_dt);
                }}
            }}

            {{
                float b_u = max(below_strat_num, 0.0f);
                float f_u = max(form_num, 0.0f);
                float c_u = max(conv_num, 0.0f);
                float rate_u = b_u + f_u + c_u;
                float rem_f = neg_expm1_neg_f32(rate_u * dt);
                bool live_u = (rate_u > RATE_FLOOR);
                float inv_r = live_u ? (1.0f / rate_u) : 0.0f;
                uint sb = uint(num_slot) * ncell + c_idx;
                slot_rates[0u * n_slots * ncell + sb] = rem_f;
                slot_rates[1u * n_slots * ncell + sb] = live_u ? (b_u * inv_r) : -1.0f;
                slot_rates[2u * n_slots * ncell + sb] = live_u ? (f_u * inv_r) : 0.0f;
            }}
            if (mass_slot >= 0) {{
                float b_u = max(below_strat_mass, 0.0f);
                float f_u = max(form_mass, 0.0f);
                float c_u = max(conv_mass, 0.0f);
                float rate_u = b_u + f_u + c_u;
                float rem_f = neg_expm1_neg_f32(rate_u * dt);
                bool live_u = (rate_u > RATE_FLOOR);
                float inv_r = live_u ? (1.0f / rate_u) : 0.0f;
                uint sb = uint(mass_slot) * ncell + c_idx;
                slot_rates[0u * n_slots * ncell + sb] = rem_f;
                slot_rates[1u * n_slots * ncell + sb] = live_u ? (b_u * inv_r) : -1.0f;
                slot_rates[2u * n_slots * ncell + sb] = live_u ? (f_u * inv_r) : 0.0f;
            }}
        }}
    """
    kern = mx.fast.metal_kernel(
        name=f"wetdep_slots_state_v2_m{n_modes}",
        input_names=[
            "meta_i",
            "params_f",
            "mode_meta_f",
            "mode_roles_i",
            "static_tab",
            "ln_table",
            "cell_env",
            "r_wet",
            "nuc_rad",
            "nuc_frac",
            "alt_nuc",
            "state_tr",
            "acc_tr",
        ],
        output_names=["slot_rates"],
        header=_SLOTS_HEADER,
        source=src,
    )
    _SLOTS_KERNEL_CACHE[key] = kern
    return kern


def _get_wetdep_reinject_accum_kernel(
    nlev: int,
    n_tr_all: int,
    mps_idx: tuple[int, ...],
    slot_idx: tuple[int, ...],
):
    key = ("reinject_accum_v3", nlev, n_tr_all, mps_idx, slot_idx)
    kern = _REINJECT_KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    pos_map = [-1] * n_tr_all
    slot_map = [-1] * n_tr_all
    for pos, tr_i in enumerate(mps_idx):
        pos_map[tr_i] = pos
        slot_map[tr_i] = int(slot_idx[pos])
    pos_c = "{" + ", ".join(str(p) for p in pos_map) + "}"
    slot_c = "{" + ", ".join(str(s) for s in slot_map) + "}"
    re_hdr = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"constant int POS_MAP[{int(n_tr_all)}] = {pos_c};\n"
        f"constant int SLOT_MAP[{int(n_tr_all)}] = {slot_c};\n"
    )

    src = f"""
        const int NLEV = {int(nlev)};
        const int N_TR_ALL = {int(n_tr_all)};

        uint gid_x = thread_position_in_grid.x;
        uint tile_y = thread_position_in_grid.y;
        uint tr_all = gid_x >> 9;
        uint col = (tile_y << 9) + (gid_x & 511u);
        uint ncols = uint(meta_i[0]);
        uint n_slots = uint(meta_i[1]);
        if (col >= ncols || tr_all >= uint(N_TR_ALL)) return;

        uint ncell = uint(NLEV) * ncols;
        uint tr_base = tr_all * ncell + col;
        int pos = POS_MAP[tr_all];
        if (pos < 0) {{
            for (int lev = 0; lev < NLEV; ++lev) {{
                uint off = tr_base + uint(lev) * ncols;
                acc_out[off] = acc_in[off];
            }}
            return;
        }}

        uint slot = uint(SLOT_MAP[tr_all]);
        float dt = params_f[0];
        float inv_dt = 1.0f / dt;
        float carried_strat = 0.0f;
        float carried_conv = 0.0f;
        float dep_acc = 0.0f;

        for (int lev = 0; lev < NLEV; ++lev) {{
            uint c_idx = uint(lev) * ncols + col;
            uint q_idx = tr_base + uint(lev) * ncols;
            uint s_base = slot * ncell + c_idx;

            float acc_old = acc_in[q_idx];
            float rem_frac = slot_rates[0u * n_slots * ncell + s_base];
            if (rem_frac == 0.0f && carried_strat == 0.0f && carried_conv == 0.0f) {{
                acc_out[q_idx] = acc_old;
                continue;
            }}
            float q_val = max(state_tr[q_idx] + dt * acc_old, 0.0f);
            float sh_b_raw = slot_rates[1u * n_slots * ncell + s_base];
            float sh_b = max(sh_b_raw, 0.0f);
            float sh_f = slot_rates[2u * n_slots * ncell + s_base];
            float sh_c = (sh_b_raw < 0.0f) ? 0.0f : max(1.0f - sh_b - sh_f, 0.0f);

            float dm_k = cell_env[0u * ncell + c_idx];
            float evap_s = cell_env[1u * ncell + c_idx];
            float evap_c = cell_env[2u * ncell + c_idx];

            float dq_k = -(rem_frac * q_val) * inv_dt;
            float rem_flux = -dq_k * dm_k;

            float incoming = carried_strat + rem_flux * sh_b;
            float rel_strat = incoming * evap_s;
            carried_strat = incoming - rel_strat + rem_flux * sh_f;

            float tot_conv = carried_conv + rem_flux * sh_c;
            float rel_conv = tot_conv * evap_c;
            carried_conv = tot_conv - rel_conv;

            float dq_tot = dq_k + (rel_strat + rel_conv) / dm_k;
            acc_out[q_idx] = acc_old + dq_tot;
            dep_acc -= dq_tot * dm_k;
        }}
        dep_flux_out[uint(pos) * ncols + col] = dep_acc;
    """
    ktag = abs(hash(key)) & 0xFFFFF
    kern = mx.fast.metal_kernel(
        name=f"wetdep_reinject_accum_v3_l{int(nlev)}_n{int(n_tr_all)}_k{len(mps_idx)}_{ktag}",
        input_names=["meta_i", "params_f", "state_tr", "acc_in", "slot_rates", "cell_env"],
        output_names=["acc_out", "dep_flux_out"],
        header=re_hdr,
        source=src,
    )
    _REINJECT_KERNEL_CACHE[key] = kern
    return kern


def run_wetdep_two_pass_mlx(
    *,
    state_tr_mx: Any,
    acc_tr_mx: Any,
    mps_idx: tuple[int, ...],
    ks_as_cs_tr_idx: tuple[int, int, int],
    cell_env_mx: Any,
    r_wet_mx: Any,
    nuc_rad_mx: Any,
    nuc_frac_mx: Any,
    alt_nuc_mx: Any,
    ln_table: Any,
    params_f: Any,
    mode_meta_f: Any,
    mode_roles_i: tuple[int, ...],
    slot_idx: tuple[int, ...],
    meta_flags: tuple[int, ...],
    n_modes: int,
    n_slots: int,
    mps_dev: Any,
    return_mx_flux: bool = False,
) -> tuple[Any, Any]:
    """Run spill-free 2-pass wet scavenging directly on ``(state_tr_mx, acc_tr_mx)``."""
    n_tr_all, nlev, ncols = state_tr_mx.shape
    ncell = nlev * ncols
    (static_tab_mx,) = _get_static_tables_mx()

    meta_slots = mx.array(
        [
            ncell,
            meta_flags[0],
            meta_flags[1],
            meta_flags[2],
            meta_flags[3],
            meta_flags[4],
            ks_as_cs_tr_idx[0],
            ks_as_cs_tr_idx[1],
            ks_as_cs_tr_idx[2],
            n_slots,
        ],
        dtype=mx.int32,
    )
    params_f_mx = (
        params_f if isinstance(params_f, mx.array) else _as_f32_mx(params_f)
    )
    mode_meta_mx = (
        mode_meta_f
        if isinstance(mode_meta_f, mx.array)
        else _as_f32_mx(mode_meta_f)
    )
    ln_table_mx = (
        ln_table if isinstance(ln_table, mx.array) else _as_f32_mx(ln_table)
    )
    roles_mx = mx.array(list(mode_roles_i), dtype=mx.int32)

    slots_kern = _get_wetdep_slots_state_kernel(n_modes)
    gx_cell = ((ncell + 63) // 64) * 64
    (slot_rates_mx,) = slots_kern(
        inputs=[
            meta_slots,
            params_f_mx,
            mode_meta_mx,
            roles_mx,
            static_tab_mx,
            ln_table_mx,
            cell_env_mx,
            r_wet_mx,
            nuc_rad_mx,
            nuc_frac_mx,
            alt_nuc_mx,
            state_tr_mx,
            acc_tr_mx,
        ],
        grid=(gx_cell, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(3, n_slots, nlev, ncols)],
        output_dtypes=[mx.float32],
    )

    reinject_kern = _get_wetdep_reinject_accum_kernel(
        nlev, n_tr_all, mps_idx, slot_idx
    )
    meta_re = mx.array([int(ncols), int(n_slots)], dtype=mx.int32)
    n_col_tiles = (int(ncols) + 511) // 512
    acc_out_mx, dep_flux_mx = reinject_kern(
        inputs=[
            meta_re,
            params_f_mx,
            state_tr_mx,
            acc_tr_mx,
            slot_rates_mx,
            cell_env_mx,
        ],
        grid=(int(n_tr_all) * 512, n_col_tiles, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(n_tr_all, nlev, ncols), (len(mps_idx), ncols)],
        output_dtypes=[mx.float32, mx.float32],
    )
    if return_mx_flux:
        return acc_out_mx, dep_flux_mx
    mx.eval(acc_out_mx, dep_flux_mx)
    dep_flux_jax = jax.device_put(np.array(dep_flux_mx, copy=False), mps_dev)
    return acc_out_mx, dep_flux_jax
