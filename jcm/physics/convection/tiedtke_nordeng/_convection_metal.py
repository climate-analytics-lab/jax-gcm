"""Coalesced Apple Silicon Metal column kernel for Tiedtke-Nordeng convection.

Executes the full ECHAM6.3 `cumastr` mass-flux convection scheme (`cuini`,
`cubase`, `cubasmc`, first `cuasc` ascent, `cudlfs` + `cuddraf` downdraft,
Nordeng CAPE / shallow moisture re-closure, second `cuasc` ascent, `cuflx`
3-pass precipitation & sub-cloud Kessler evaporation, `cudtdq`, and `cududv`)
in a single Metal dispatch (`1` thread per column = `ncols` threads) directly
on native `(nlev, ncols)` layout:

- Non-convecting columns (`conv_type == 0`, ~75-85% of global columns) exit
  immediately after the half-level trigger check without running the two
  updraft ascents, downdraft descent, or precipitation budget.
- Stores per-column half-level working arrays in a GPU-resident coalesced
  `(N_WS, nlev, ncols)` workspace (`stride = ncols`) so every thread uses
  zero `thread`-space stack arrays (`0` DRAM stack spills) and 100% stride-1
  coalesced memory transactions across SIMD groups.
- Used only for concrete (non-traced) float32 forward execution on the `mps`
  backend; `@jax.jit`, `jax.grad`, `vmap`, and float64 calls execute the pure
  JAX `tiedtke_nordeng_convection` path unchanged.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import jcm.constants as c
from .types import ConvectionParameters

try:
    import mlx.core as mx

    _MLX_AVAILABLE = bool(mx.metal.is_available())
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]
    _MLX_AVAILABLE = False

_KERNEL_CACHE: dict[tuple[int, int, int], Any] = {}

_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

constant float FLT_MIN_NORM = 1.17549435e-38f;

inline float es_water_f32(float temperature) {
    float t = clamp(temperature, 50.0f, 400.0f);
    float ln_es = (-6096.9385f / t + 21.2409642f
                   - 2.711193f * 0.01f * t
                   + 1.673952f * 1.0e-5f * t * t
                   + 2.433502f * log(t));
    return max(exp(ln_es), FLT_MIN_NORM);
}

inline float dlnes_water_f32(float temperature) {
    if (temperature < 50.0f || temperature > 400.0f) return 0.0f;
    float t = temperature;
    return 6096.9385f / (t * t) - 2.711193f * 0.01f + 1.673952f * 2.0e-5f * t + 2.433502f / t;
}

inline float es_ice_f32(float temperature) {
    float t = clamp(temperature, 50.0f, 400.0f);
    float ln_es = (-6024.5282f / t + 29.32707f
                   + 1.0613868f * 0.01f * t
                   - 1.3198825f * 1.0e-5f * t * t
                   - 0.49382577f * log(t));
    return max(exp(ln_es), FLT_MIN_NORM);
}

inline float dlnes_ice_f32(float temperature) {
    if (temperature < 50.0f || temperature > 400.0f) return 0.0f;
    float t = temperature;
    return 6024.5282f / (t * t) + 1.0613868f * 0.01f - 1.3198825f * 2.0e-5f * t - 0.49382577f / t;
}

inline float es_ua_f32(float temperature, float c_tmelt) {
    return (temperature <= c_tmelt) ? es_ice_f32(temperature) : es_water_f32(temperature);
}

inline float dlnes_ua_f32(float temperature, float c_tmelt) {
    return (temperature <= c_tmelt) ? dlnes_ice_f32(temperature) : dlnes_water_f32(temperature);
}

inline float qsat_ua_f32(
    float temperature, float pressure, float rd_over_rv, float c_vtmpc1, float c_tmelt
) {
    float es = es_ua_f32(temperature, c_tmelt);
    float x = max(min(es * rd_over_rv / max(pressure, 1.0e-3f), 0.5f), FLT_MIN_NORM);
    return x / (1.0f - c_vtmpc1 * x);
}

inline void qsat_and_dqsdt_ua_f32(
    float temperature, float pressure, float rd_over_rv, float c_vtmpc1, float c_tmelt,
    thread float& qs, thread float& dqs_dt
) {
    float es = es_ua_f32(temperature, c_tmelt);
    float dlnes = dlnes_ua_f32(temperature, c_tmelt);
    float k = rd_over_rv / max(pressure, 1.0e-3f);
    float esk = es * k;
    bool uncapped = esk < 0.5f;
    float x = uncapped ? esk : 0.5f;
    qs = max(x, FLT_MIN_NORM) / (1.0f - c_vtmpc1 * max(x, FLT_MIN_NORM));
    float zcor = 1.0f / (1.0f - c_vtmpc1 * x);
    float x_over_es = uncapped ? k : (0.5f / es);
    dqs_dt = zcor * zcor * (es * dlnes) * x_over_es;
}

inline void cuadjtq_f32(
    float temperature, float q_in, float pressure, int kcall,
    float rd_over_rv, float c_vtmpc1, float c_tmelt, float c_alhc, float c_alhs, float c_cpd,
    thread float& t_out, thread float& q_out, thread float& cond_out
) {
    float l_cp1 = ((temperature <= c_tmelt) ? c_alhs : c_alhc) / c_cpd;
    float qs1, dqs1;
    qsat_and_dqsdt_ua_f32(temperature, pressure, rd_over_rv, c_vtmpc1, c_tmelt, qs1, dqs1);
    float cond1 = (q_in - qs1) / (1.0f + l_cp1 * dqs1);
    if (kcall == 1) cond1 = max(cond1, 0.0f);
    else if (kcall == 2) cond1 = min(cond1, 0.0f);
    float t1 = temperature + l_cp1 * cond1;
    float q1 = q_in - cond1;
    if (cond1 != 0.0f) {
        float l_cp2 = ((t1 <= c_tmelt) ? c_alhs : c_alhc) / c_cpd;
        float qs2, dqs2;
        qsat_and_dqsdt_ua_f32(t1, pressure, rd_over_rv, c_vtmpc1, c_tmelt, qs2, dqs2);
        float cond2 = (q1 - qs2) / (1.0f + l_cp2 * dqs2);
        t1 += l_cp2 * cond2;
        q1 -= cond2;
    }
    t_out = t1;
    q_out = q1;
    cond_out = q_in - q1;
}

inline void cuadjtq_newton_f32(
    float temperature, float total_water, float pressure,
    float rd_over_rv, float c_vtmpc1, float c_tmelt, float c_alhc, float c_alhs, float c_cpd,
    thread float& t_adj, thread float& vapour, thread float& liquid
) {
    float rem;
    cuadjtq_f32(
        temperature, total_water, pressure, 1,
        rd_over_rv, c_vtmpc1, c_tmelt, c_alhc, c_alhs, c_cpd,
        t_adj, vapour, rem
    );
    liquid = (vapour < total_water) ? rem : 0.0f;
}

inline float ham_peff_f32(float lu_pre, float lu_post, float tu, float c_tmelt) {
    if (!(lu_pre > 1.0e-10f)) return 0.0f;
    float tc = tu - c_tmelt;
    float zalpha = (tc < 0.0f)
        ? (0.0059f + (1.0f - 0.0059f) * exp(-0.003102f * tc * tc))
        : 1.0f;
    float ratio = clamp((lu_pre - lu_post) / lu_pre, 0.0f, 1.0f);
    float wt = ((zalpha * lu_pre > 1.0e-10f) ? zalpha : 0.0f)
             + (((1.0f - zalpha) * lu_pre > 1.0e-10f) ? (1.0f - zalpha) : 0.0f);
    return ratio * wt;
}
"""


def is_available() -> bool:
    """Return True when the MLX Metal runtime is available."""
    return _MLX_AVAILABLE


def _as_f32_mx(x: Any):
    if isinstance(x, mx.array):
        return x if x.dtype == mx.float32 else x.astype(mx.float32)
    arr = np.array(x, copy=False)
    if arr.flags.c_contiguous and arr.dtype == np.float32:
        return mx.from_dlpack(arr)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    return mx.array(arr)


def _get_conv_kernel(
    nlev: int,
    use_updraft_cover: int,
    conservative_dd: int,
    direct_mlx: int = 0,
):
    key = (nlev, use_updraft_cover, conservative_dd, direct_mlx)
    kern = _KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    if direct_mlx != 0:
        header_in_src = """
        uint ncols = uint(meta_i[0]);
        if (col >= ncols) return;
        int qc_idx_m = meta_i[1];
        int qi_idx_m = meta_i[2];
        int q_sync_pos = meta_i[3];
        int use_post_flag = meta_i[4];
        """
        in3d_src = """
        float inv_dt_in3d = 1.0f / dt;
        auto IN3D = [&](int slot, int k) -> float {
            uint ck = uint(k) * ncols + col;
            switch (slot) {
                case 0: return t_env_in[ck];
                case 1: return q_in[ck] + dt * qv_tend_in[ck];
                case 2: return tp_in[1u * plane + ck];
                case 3: return u_in[ck];
                case 4: return v_in[ck];
                case 5: return state_tr[uint(qc_idx_m) * plane + ck];
                case 6: return state_tr[uint(qi_idx_m) * plane + ck];
                case 7: {
                    float qte_d = (use_post_flag != 0)
                        ? ((q_in[ck] - max(prev_sync[uint(q_sync_pos) * plane + ck], 0.0f)) * inv_dt_in3d)
                        : 0.0f;
                    return qv_tend_in[ck] + qte_d;
                }
                case 8: return omega_in[ck];
                default: return q_in[ck];
            }
        };
        """
        in_names = [
            "t_env_in",
            "tp_in",
            "q_in",
            "u_in",
            "v_in",
            "state_tr",
            "qv_tend_in",
            "omega_in",
            "prev_sync",
            "paph_in",
            "in_col",
            "params_f",
            "meta_i",
        ]
    else:
        header_in_src = """
        uint ncols = uint(ncols_buf[0]);
        if (col >= ncols) return;
        """
        in3d_src = """
        auto IN3D = [&](int slot, int k) -> float {
            return in_3d[uint(slot) * plane + uint(k) * ncols + col];
        };
        """
        in_names = ["in_3d", "paph_in", "in_col", "params_f", "ncols_buf"]

    # Workspace ws_3d slots (22, nlev, ncols):
    #  0: dp, 1: geo, 2: geoh, 3: tenh, 4: qenh, 5: qsenh, 6: qsen, 7: cpcu,
    #  8: hhatt, 9: pqte, 10: tu, 11: qu, 12: lu, 13: mfu, 14: pdmfup,
    # 15: plude, 16: uu, 17: vu, 18: td, 19: qd, 20: ud, 21: vd
    # Plus out_3d slots (16, nlev, ncols) reused for dmfen_up (8), dmfen_dn (9),
    # mfd (7), peff (14), pdmfdp (temp in 0), rain_lev (temp in 1), snow_lev (temp in 2),
    # zdrfl (temp in 3), zpsubcl_sav (temp in 4) before final cudtdq/cududv write!
    src = f"""
        const int NLEV = {nlev};
        const int USE_UP_COV = {use_updraft_cover};
        const int CONS_DD = {conservative_dd};

        uint col = thread_position_in_grid.x;
        {header_in_src}
        uint plane = uint(NLEV) * ncols;

        // Unpack ConvectionParameters + live jcm.constants from params_f[36].
        float dt = params_f[0];
        float p_entrpen = params_f[1];
        float p_entrscv = params_f[2];
        float p_entrmid = params_f[3];
        float p_centrmax = params_f[4];
        float p_tau = params_f[5];
        float p_cmfcmax = params_f[6];
        float p_cmfcmin = params_f[7];
        float p_cprcon = params_f[8];
        float p_dnoprc_ocn = params_f[9];
        float p_dnoprc_lnd = params_f[10];
        float p_cevapcu = params_f[11];
        float p_up_vel = params_f[12];
        float p_cmfctop = params_f[13];
        float p_mfub1_min = params_f[14];
        float p_cmfdeps = params_f[15];
        float p_entrdd = params_f[16];
        float p_cminbuoy = params_f[17];
        float p_cmaxbuoy = params_f[18];
        float p_cbfac = params_f[19];
        float p_mid_rh = params_f[20];
        float p_mid_zmin = params_f[21];
        float p_mid_ptop = params_f[22];
        bool p_lmfdudv = (params_f[23] > 0.5f);
        bool p_lmfmid = (params_f[24] > 0.5f);

        float c_alhc = params_f[25];
        float c_alhs = params_f[26];
        float c_alhf = params_f[27];
        float c_cpd = params_f[28];
        float c_cpv = params_f[29];
        float c_rd = params_f[30];
        float c_rv = params_f[31];
        float c_vtmpc1 = params_f[32];
        float c_vtmpc2 = params_f[33];
        float c_tmelt = params_f[34];
        float c_grav = params_f[35];

        float rd_over_rv = c_rd / c_rv;
        float inv_grav = 1.0f / c_grav;

        // Access helpers for coalesced (nlev, ncols) buffers.
        {in3d_src}
        auto PAPH = [&](int k) -> float {{
            return paph_in[uint(k) * ncols + col];
        }};
        auto WS_R = [&](int slot, int k) -> float {{
            return ws_out[uint(slot) * plane + uint(k) * ncols + col];
        }};
        auto WS_W = [&](int slot, int k, float v) {{
            ws_out[uint(slot) * plane + uint(k) * ncols + col] = v;
        }};
        auto OUT_R = [&](int slot, int k) -> float {{
            return out_3d[uint(slot) * plane + uint(k) * ncols + col];
        }};
        auto OUT_W = [&](int slot, int k, float v) {{
            out_3d[uint(slot) * plane + uint(k) * ncols + col] = v;
        }};

        // in_3d slots (10, nlev, ncols):
        //  0: T_env, 1: q_env, 2: p_full, 3: u_wind, 4: v_wind,
        //  5: qc, 6: qi, 7: pqte_in, 8: omega, 9: q_m1
        // in_col slots (3, ncols):
        //  0: land_fraction, 1: moisture_supply, 2: thvsig
        float land_frac = in_col[0 * ncols + col];
        float moist_sup = in_col[1 * ncols + col];
        float thvsig = in_col[2 * ncols + col];
        float sfc_evap = max(moist_sup, 0.0f);
        float zlift = min(clamp(thvsig * p_cbfac, p_cminbuoy, p_cmaxbuoy), 1.0f);

        auto cp_m_fn = [&](int k) -> float {{
            return c_cpd + (c_cpv - c_cpd) * max(IN3D(9, k), 0.0f);
        }};

        // ------------------------------------------------------------------
        // 1. Build cuini half-level environment (top-first, 0 .. NLEV-1).
        // ------------------------------------------------------------------
        float below_geo = 0.0f;
        for (int k = NLEV - 1; k >= 0; --k) {{
            float p_top = PAPH(k);
            float p_bot = PAPH(k + 1);
            float dp_k = p_bot - p_top;
            WS_W(0, k, dp_k);
            float tk = IN3D(0, k);
            float qk = IN3D(1, k);
            float xk = max(IN3D(5, k) + IN3D(6, k), 0.0f);
            float tv_k = tk * (1.0f + c_vtmpc1 * qk - xk);
            float lnp = (p_top > 0.0f) ? log(p_bot / p_top) : 0.0f;
            float dgeo = c_rd * tv_k * lnp;
            float geoh_bot = below_geo;
            below_geo += dgeo;
            float alpha = (p_top <= 0.0f)
                ? log(2.0f)
                : (1.0f - (p_top / ((dp_k > 0.0f) ? dp_k : 1.0f)) * lnp);
            float geo_k = geoh_bot + c_rd * tv_k * alpha;
            WS_W(1, k, geo_k);
            WS_W(2, k, (k == 0) ? geo_k : below_geo);
        }}

        for (int k = 0; k < NLEV; ++k) {{
            float cpk = cp_m_fn(k);
            float cpcu_k = (k == 0) ? cpk : (0.5f * (cpk + cp_m_fn(k - 1)));
            WS_W(7, k, cpcu_k);
            float qsen_k = qsat_ua_f32(IN3D(0, k), IN3D(2, k), rd_over_rv, c_vtmpc1, c_tmelt);
            WS_W(6, k, qsen_k);
        }}

        // Boundary k = 0:
        WS_W(3, 0, IN3D(0, 0));
        WS_W(4, 0, IN3D(1, 0));
        WS_W(5, 0, WS_R(6, 0));

        // Interior interfaces m = 0 .. NLEV-2 -> interface k_if = m + 1:
        for (int m = 0; m <= NLEV - 2; ++m) {{
            int k_if = m + 1;
            float dse_m = cp_m_fn(m) * IN3D(0, m) + WS_R(1, m);
            float dse_mp1 = cp_m_fn(m + 1) * IN3D(0, m + 1) + WS_R(1, m + 1);
            float geoh_if = WS_R(2, k_if);
            float cpcu_if = WS_R(7, k_if);
            float tenh_int = (max(dse_m, dse_mp1) - geoh_if) / cpcu_if;
            float qsen_m = WS_R(6, m);
            float tenh_adj, qsenh_int, dmy_c;
            cuadjtq_f32(
                tenh_int, qsen_m, PAPH(k_if), 0,
                rd_over_rv, c_vtmpc1, c_tmelt, c_alhc, c_alhs, c_cpd,
                tenh_adj, qsenh_int, dmy_c
            );
            WS_W(5, k_if, qsenh_int);
            if (k_if < NLEV - 1) {{
                float q_m = IN3D(1, m);
                float qenh_int = max(min(q_m, qsen_m) + (qsenh_int - qsen_m), 0.0f);
                WS_W(3, k_if, tenh_adj);
                WS_W(4, k_if, qenh_int);
            }} else {{
                float dse_bot = dse_mp1;
                WS_W(3, NLEV - 1, (dse_bot - geoh_if) / cp_m_fn(NLEV - 1));
                WS_W(4, NLEV - 1, IN3D(1, NLEV - 1));
            }}
        }}

        // Bottom-up DSE running max on tenh[1 .. NLEV-1]:
        float sh_run = WS_R(7, NLEV - 1) * WS_R(3, NLEV - 1) + WS_R(2, NLEV - 1);
        for (int k = NLEV - 2; k >= 1; --k) {{
            float cpcu_k = WS_R(7, k);
            float geoh_k = WS_R(2, k);
            float sh_k = cpcu_k * WS_R(3, k) + geoh_k;
            sh_run = max(sh_run, sh_k);
            WS_W(3, k, (sh_run - geoh_k) / cpcu_k);
        }}

        // ------------------------------------------------------------------
        // 2. Plume triggers: cubase (surface) and cubasmc (mid-level).
        // ------------------------------------------------------------------
        float seed_s_cb = WS_R(7, NLEV - 1) * WS_R(3, NLEV - 1) + WS_R(2, NLEV - 1);
        float q_parc_cb = WS_R(4, NLEV - 1);
        bool has_cb_sfc = false;
        int kcbot_sfc = NLEV - 2;
        for (int k = NLEV - 2; k >= 1; --k) {{
            float t_dry = (seed_s_cb - WS_R(2, k)) / WS_R(7, k);
            float pt, pq, pl;
            cuadjtq_newton_f32(
                t_dry, q_parc_cb, PAPH(k),
                rd_over_rv, c_vtmpc1, c_tmelt, c_alhc, c_alhs, c_cpd,
                pt, pq, pl
            );
            float tv_e = WS_R(3, k) * (1.0f + c_vtmpc1 * WS_R(4, k));
            if (pl > 0.0f) {{
                float buoy_m = pt * (1.0f + c_vtmpc1 * pq - pl) - tv_e + zlift;
                if (buoy_m > 0.0f) {{
                    has_cb_sfc = true;
                    kcbot_sfc = k;
                }}
                break;
            }} else {{
                float buoy_d = t_dry * (1.0f + c_vtmpc1 * q_parc_cb) - tv_e + zlift;
                if (!(buoy_d > 0.0f)) {{
                    break;
                }}
            }}
        }}

        int kctop0_no_cb = 0;
        for (int k = NLEV - 1; k >= 0; --k) {{
            if (PAPH(k) < 4.0e4f) {{
                kctop0_no_cb = k;
                break;
            }}
        }}

        bool has_mid_base = false;
        int midlev_base = NLEV - 2;
        if (p_lmfmid) {{
            for (int k = NLEV - 3; k >= 0; --k) {{
                if (k < kctop0_no_cb) break;
                float q_k = IN3D(1, k);
                float w_k = IN3D(8, k);
                float geoh_k = WS_R(2, k);
                float p_k = IN3D(2, k);
                if ((q_k > p_mid_rh * WS_R(6, k))
                    && (w_k < 0.0f)
                    && (geoh_k * inv_grav > p_mid_zmin)
                    && (p_k > p_mid_ptop)) {{
                    float cpk = cp_m_fn(k);
                    float dse_k = cpk * IN3D(0, k) + WS_R(1, k);
                    float geoh_kp1 = WS_R(2, k + 1);
                    float t_seed = (dse_k - geoh_kp1) / cpk;
                    float e_seed = cp_m_fn(k + 1) * t_seed + geoh_kp1;
                    float t_lift = (e_seed - geoh_k) / WS_R(7, k);
                    float pt, pq, pl;
                    cuadjtq_newton_f32(
                        t_lift, q_k, PAPH(k),
                        rd_over_rv, c_vtmpc1, c_tmelt, c_alhc, c_alhs, c_cpd,
                        pt, pq, pl
                    );
                    float buoy = (pt * (1.0f + c_vtmpc1 * pq - pl)
                                  - WS_R(3, k) * (1.0f + c_vtmpc1 * WS_R(4, k))
                                  + zlift);
                    if ((pl > 0.0f) && (buoy > 0.0f)) {{
                        has_mid_base = true;
                        midlev_base = k;
                        break;
                    }}
                }}
            }}
        }}

        // Moisture budget integrals zdqcv and zdqpbl.
        float zdqcv = 0.0f;
        float zdqpbl = 0.0f;
        for (int k = 0; k < NLEV; ++k) {{
            float pqte_k = IN3D(7, k);
            WS_W(9, k, pqte_k);
            float m_k = WS_R(0, k) * inv_grav;
            float term = pqte_k * m_k;
            zdqcv += term;
            if (k >= kcbot_sfc) zdqpbl += term;
        }}
        float zhelp = 1.1f * sfc_evap;

        float tu_cb0, qu_cb0, lu_cb0;
        cuadjtq_newton_f32(
            (seed_s_cb - WS_R(2, kcbot_sfc)) / WS_R(7, kcbot_sfc),
            q_parc_cb, PAPH(kcbot_sfc),
            rd_over_rv, c_vtmpc1, c_tmelt, c_alhc, c_alhs, c_cpd,
            tu_cb0, qu_cb0, lu_cb0
        );
        float qenh_cbsfc = WS_R(4, kcbot_sfc);
        float zqumqe = qu_cb0 + lu_cb0 - qenh_cbsfc;
        float zdqmin = max(0.01f * qenh_cbsfc, 1.0e-10f);
        bool zlo1_ok = (zdqpbl > 0.0f) && (zqumqe > zdqmin);
        bool cubase_on = has_cb_sfc && zlo1_ok;
        bool use_midlev = (!cubase_on) && has_mid_base;
        int cloud_base = use_midlev ? midlev_base : kcbot_sfc;
        bool has_cloud_base = has_cb_sfc || use_midlev;

        float w_deep_0 = ((zdqcv - zhelp) > 0.0f) ? 1.0f : 0.0f;
        float w_mid_0 = use_midlev ? 1.0f : 0.0f;
        float tw0 = (1.0f - w_mid_0) * w_deep_0;
        float tw1 = (1.0f - w_mid_0) * (1.0f - w_deep_0);
        float tw2 = w_mid_0;
        int conv_type = 0;
        if (has_cloud_base) {{
            if (tw0 >= tw1 && tw0 >= tw2) conv_type = 1;
            else if (tw1 >= tw2) conv_type = 2;
            else conv_type = 3;
        }}

        auto zero_column_outputs = [&](int kb_out, int kt_out) {{
            for (int s = 0; s < 16; ++s) {{
                for (int k = 0; k < NLEV; ++k) {{
                    OUT_W(s, k, 0.0f);
                }}
            }}
            for (int s = 0; s < 9; ++s) {{
                out_2d[uint(s) * ncols + col] = 0.0f;
            }}
            out_i32[0 * ncols + col] = 0;
            out_i32[1 * ncols + col] = kb_out;
            out_i32[2 * ncols + col] = kt_out;
        }};

        if (conv_type == 0) {{
            zero_column_outputs(NLEV - 1, 0);
            return;
        }}

        // ------------------------------------------------------------------
        // 3. Active convection column: klwmin, first-guess flux, ictop0, khmin.
        // ------------------------------------------------------------------
        float om_min = INFINITY;
        int klwmin = NLEV - 1;
        for (int k = NLEV - 1; k >= 2; --k) {{
            float wk = IN3D(8, k);
            if (wk < om_min) {{
                om_min = wk;
                if (wk < 0.0f) klwmin = k;
            }}
        }}
        if (!(om_min < 0.0f)) klwmin = NLEV - 1;

        float tu_cb, qu_cb, lu_cb;
        cuadjtq_newton_f32(
            (seed_s_cb - WS_R(2, cloud_base)) / WS_R(7, cloud_base),
            q_parc_cb, PAPH(cloud_base),
            rd_over_rv, c_vtmpc1, c_tmelt, c_alhc, c_alhs, c_cpd,
            tu_cb, qu_cb, lu_cb
        );
        float mf_moist = clamp(zdqpbl / max(zqumqe, zdqmin), p_cmfcmin, p_cmfcmax);
        float mf_fb = clamp(0.01f, p_cmfcmin, p_cmfcmax);
        float mass_flux_base = zlo1_ok ? mf_moist : mf_fb;
        if (use_midlev) {{
            mass_flux_base = clamp(-IN3D(8, cloud_base) * inv_grav, p_cmfcmin, p_cmfcmax);
        }}
        float mfu_cfl_max = (WS_R(0, max(cloud_base - 1, 0)) * inv_grav) / dt;
        mass_flux_base = min(mass_flux_base, mfu_cfl_max);

        // Compute hhatt[0 .. NLEV-1] in WS slot 8.
        for (int k = 0; k < NLEV; ++k) {{
            float tenh_k = WS_R(3, k);
            float qenh_k = WS_R(4, k);
            float qsenh_k = WS_R(5, k);
            float cpcu_k = WS_R(7, k);
            float geoh_k = WS_R(2, k);
            float zalvs = (tenh_k > c_tmelt) ? c_alhc : c_alhs;
            float zhsat = cpcu_k * tenh_k + geoh_k + zalvs * qsenh_k;
            float pk_h = max(PAPH(k), 1.0f);
            float dmy_qs, dqsdt;
            qsat_and_dqsdt_ua_f32(tenh_k, pk_h, rd_over_rv, c_vtmpc1, c_tmelt, dmy_qs, dqsdt);
            float zes = es_ua_f32(tenh_k, c_tmelt) * rd_over_rv / pk_h;
            float zgam = (zalvs / ((zes >= 0.4f) ? c_cpd : cpcu_k)) * dqsdt;
            float zzz = cpcu_k * tenh_k * c_vtmpc1;
            float hh = zhsat - ((zzz + zgam * zzz) / (1.0f + zgam * zzz / zalvs)) * max(qsenh_k - qenh_k, 0.0f);
            WS_W(8, k, hh);
        }}

        float zalvs_cb = (tu_cb > c_tmelt) ? c_alhc : c_alhs;
        float hcbase_0 = WS_R(7, cloud_base) * tu_cb + WS_R(2, cloud_base) + zalvs_cb * qu_cb;
        int ictop0 = cloud_base - 1;
        for (int k = 2; k <= min(NLEV - 2, cloud_base - 2); ++k) {{
            if (WS_R(8, k) < hcbase_0) {{
                ictop0 = k;
                break;
            }}
        }}

        // mse_minimum_level -> khmin.
        float zhmin_acc = 0.0f;
        int khmin = cloud_base;
        bool khmin_found = false;
        float geoh_cb0 = WS_R(2, cloud_base);
        for (int k = cloud_base - 1; k >= max(ictop0, 1); --k) {{
            int up = k - 1;
            float tenh_k = WS_R(3, k);
            float qenh_k = WS_R(4, k);
            float qsenh_k = WS_R(5, k);
            float zalvs = (tenh_k > c_tmelt) ? c_alhc : c_alhs;
            float zroi = c_rd * tenh_k * (1.0f + c_vtmpc1 * qenh_k) / max(PAPH(k), 1.0f);
            float zdz = WS_R(0, up) * zroi * inv_grav;
            float za2 = WS_R(1, up) - WS_R(1, k);
            float za1 = (cp_m_fn(up) * IN3D(0, up) - cp_m_fn(k) * IN3D(0, k)
                         + zalvs * (IN3D(1, up) - IN3D(1, k)) + za2) * c_grav;
            float zdhdz = za1 / za2;
            float zdepth = WS_R(2, k) - geoh_cb0;
            float zfac = sqrt(1.0f + zdepth / (25.0f * c_grav));
            zhmin_acc += zfac * zdz * zdhdz;
            float zrh = -zalvs * (qsenh_k - qenh_k) * zfac;
            if (!khmin_found && (zrh < zhmin_acc)) {{
                khmin_found = true;
                khmin = k;
            }}
        }}
        khmin = max(khmin, ictop0);

        float zdnoprc_col = (land_frac >= 0.5f) ? p_dnoprc_lnd : p_dnoprc_ocn;
        int kctop0_first = use_midlev ? kctop0_no_cb : ictop0;

        // Reusable updraft runner writing WS slots 10..17 and OUT slots 8 (dmfen_up), 14 (peff).
        auto run_updraft = [&](
            int kbase_u, int kctop0_u, int ktype_u, float mfub_u,
            float w_dp, float w_sh, float w_md,
            thread int& out_kctop, thread float& out_ldcum_w
        ) {{
            bool is_mid = (ktype_u == 3);
            int kseed = is_mid ? (kbase_u + 1) : kbase_u;
            int kseed_safe = min(kseed, NLEV - 1);

            float tu_cb_u, qu_cb_u, lu_cb_u;
            cuadjtq_newton_f32(
                (seed_s_cb - WS_R(2, kbase_u)) / WS_R(7, kbase_u),
                q_parc_cb, PAPH(kbase_u),
                rd_over_rv, c_vtmpc1, c_tmelt, c_alhc, c_alhs, c_cpd,
                tu_cb_u, qu_cb_u, lu_cb_u
            );
            int kb_cl = min(kbase_u, NLEV - 2);
            float cp_kb = cp_m_fn(kb_cl);
            float t_mid = ((cp_kb * IN3D(0, kb_cl) + WS_R(1, kb_cl)) - WS_R(2, kb_cl + 1)) / cp_kb;
            float tu_seed = is_mid ? t_mid : tu_cb_u;
            float qu_seed = is_mid ? IN3D(1, kbase_u) : qu_cb_u;
            float lu_seed = is_mid ? 0.0f : lu_cb_u;
            float cp_seed = is_mid ? cp_m_fn(kseed_safe) : WS_R(7, kseed_safe);

            float sum_dp = 0.0f, sum_u = 0.0f, sum_v = 0.0f;
            for (int k = kbase_u; k < NLEV; ++k) {{
                float dpk = WS_R(0, k);
                sum_dp += dpk;
                sum_u += dpk * IN3D(3, k);
                sum_v += dpk * IN3D(4, k);
            }}
            float inv_sdp = 1.0f / max(sum_dp, 1.0e-6f);
            float uu_seed = is_mid ? IN3D(3, kbase_u) : (sum_u * inv_sdp);
            float vu_seed = is_mid ? IN3D(4, kbase_u) : (sum_v * inv_sdp);

            float tenh_sd = WS_R(3, kseed_safe);
            float buoy_seed = (c_grav * (tu_seed - tenh_sd) / tenh_sd
                               + c_grav * c_vtmpc1 * (qu_seed - WS_R(4, kseed_safe)));

            float zbuoy_sub = 0.0f;
            if (!is_mid) {{
                for (int k = kbase_u + 1; k <= NLEV - 2; ++k) {{
                    float zdz_ab = (WS_R(1, k - 1) - WS_R(1, k)) * inv_grav;
                    float t_s = (seed_s_cb - WS_R(2, k)) / WS_R(7, k);
                    float tenh_k = WS_R(3, k);
                    float zbz = max(
                        c_grav * (t_s - tenh_k) / tenh_k + c_grav * c_vtmpc1 * (q_parc_cb - WS_R(4, k)),
                        0.0f
                    );
                    zbuoy_sub += zbz * zdz_ab;
                }}
            }}
            float zbuoy_init = is_mid ? 0.0f : (buoy_seed + zbuoy_sub);

            float p_base = PAPH(kbase_u);
            float zpmid = 0.5f * (p_base + PAPH(kctop0_u));
            int iklwmin = max(klwmin, kctop0_u + 2);
            float zalvs_cbu = (tu_cb_u > c_tmelt) ? c_alhc : c_alhs;
            float hcbase_u = WS_R(7, kbase_u) * tu_cb_u + WS_R(2, kbase_u) + zalvs_cbu * qu_cb_u;
            float geoh_kct0 = WS_R(2, kctop0_u);
            float geoh_khm = WS_R(2, khmin);
            float ztmzk = (geoh_kct0 - geoh_khm) * inv_grav;
            float entr_blend = max(w_dp * p_entrpen + w_sh * p_entrscv + w_md * p_entrmid, 0.0f);

            // Initialize carry from k = NLEV-1 initial slot.
            auto init_vals = [&](
                int k, thread float& t_ik, thread float& q_ik, thread float& l_ik,
                thread float& m_ik, thread float& b_ik, thread float& u_ik, thread float& v_ik
            ) {{
                if (k == kseed_safe) {{
                    t_ik = tu_seed; q_ik = qu_seed; l_ik = lu_seed;
                    m_ik = mfub_u; b_ik = buoy_seed - c_grav * lu_seed;
                    u_ik = uu_seed; v_ik = vu_seed;
                }} else {{
                    t_ik = WS_R(3, k); q_ik = WS_R(4, k); l_ik = 0.0f;
                    m_ik = 0.0f; b_ik = 0.0f; u_ik = 0.0f; v_ik = 0.0f;
                }}
            }};

            float tu_b, qu_b, lu_b, mfu_b, buoy_b, uu_b, vu_b;
            init_vals(NLEV - 1, tu_b, qu_b, lu_b, mfu_b, buoy_b, uu_b, vu_b);
            float zbuoy_acc = zbuoy_init;
            float zmfuu = mfub_u * uu_seed;
            float zmfuv = mfub_u * vu_seed;
            float ov_cond = 0.0f;
            int kctop_c = is_mid ? (NLEV - 2) : kbase_u;
            bool alive = true;
            float first_test = 0.0f;

            for (int k = NLEV - 1; k >= 0; --k) {{
                float tu_ik, qu_ik, lu_ik, mfu_ik, buoy_ik, uu_ik, vu_ik;
                init_vals(k, tu_ik, qu_ik, lu_ik, mfu_ik, buoy_ik, uu_ik, vu_ik);
                bool should_comp = (k >= 1) && (k < kseed) && alive;
                if (!should_comp) {{
                    WS_W(10, k, tu_ik);
                    WS_W(11, k, qu_ik);
                    WS_W(12, k, (is_mid && (k == kseed)) ? 0.0f : lu_ik);
                    WS_W(13, k, (is_mid && (k == kseed)) ? 0.0f : mfu_ik);
                    WS_W(14, k, 0.0f);
                    WS_W(15, k, ov_cond);
                    WS_W(16, k, uu_ik);
                    WS_W(17, k, vu_ik);
                    OUT_W(8, k, 0.0f);
                    OUT_W(14, k, 0.0f);
                    tu_b = tu_ik; qu_b = qu_ik; mfu_b = mfu_ik; lu_b = lu_ik;
                    uu_b = uu_ik; vu_b = vu_ik; buoy_b = buoy_ik;
                    ov_cond = 0.0f;
                }} else {{
                    int kp1 = min(k + 1, NLEV - 1);
                    float tenh_k = WS_R(3, k);
                    float qenh_k = WS_R(4, k);
                    float paph_k = PAPH(k);
                    float geoh_k = WS_R(2, k);
                    float cpcu_k = WS_R(7, k);

                    float tenh_bk = WS_R(3, kp1);
                    float qenh_bk = WS_R(4, kp1);
                    float qsenh_bk = WS_R(5, kp1);
                    float geoh_bk = WS_R(2, kp1);
                    float cpcu_bk = WS_R(7, kp1);
                    float cp_plume_bk = (kp1 == kseed_safe) ? cp_seed : cpcu_bk;
                    float hhatt_bk = WS_R(8, kp1);

                    float zrrho = c_rd * tenh_bk * (1.0f + c_vtmpc1 * qenh_bk) / PAPH(k + 1);
                    float dp_k = WS_R(0, k);
                    float dzp = dp_k * zrrho * inv_grav;
                    float geoh_bel = (k + 1 < NLEV) ? WS_R(2, k + 1) : 0.0f;
                    float dzg = (geoh_k - geoh_bel) * inv_grav;
                    float geo_bel = WS_R(1, kp1);
                    float t_bel = IN3D(0, kp1);
                    float zdz_k = max((WS_R(1, k) - geo_bel) * inv_grav, 1.0f);
                    float zdrodz = (-log(IN3D(0, k) / t_bel) / zdz_k
                                    - c_grav / (c_rd * tenh_bk * (1.0f + c_vtmpc1 * qenh_bk)));
                    float mfmax_k = WS_R(0, k - 1) / (c_grav * dt);

                    bool icond1 = paph_k > zpmid;
                    bool icond2 = (p_base - paph_k) <= 2.0e4f;
                    bool bel_klw = k >= iklwmin;
                    bool icond3 = qenh_bk > 1.0e-5f;
                    float gate_k = (w_dp * ((bel_klw || icond1) ? 1.0f : 0.0f)
                                    + w_sh * ((icond2 || icond1) ? 1.0f : 0.0f)
                                    + w_md * (bel_klw ? 1.0f : 0.0f));
                    float zent_on = w_md * ((bel_klw && icond3) ? 1.0f : 0.0f);
                    float zent_rate = max(WS_R(9, k), 0.0f) / (icond3 ? qenh_bk : 1.0f);

                    float org_rate = 0.0f;
                    if ((k <= khmin) && (k >= kctop0_u) && (khmin > kctop0_u)) {{
                        float zzmzk = (geoh_k - geoh_khm) * inv_grav;
                        float zarg = 3.1415f * clamp(zzmzk / ztmzk, 0.0f, 1.0f) * 0.5f;
                        org_rate = min(tan(zarg) * 3.1415f * 0.5f / ztmzk, p_centrmax);
                    }}

                    float s_b = cp_plume_bk * tu_b + geoh_bk;
                    float s_e = cpcu_bk * tenh_bk + geoh_bk;
                    bool mixes = k < kbase_u;

                    float zentr = entr_blend * mfu_b * dzp;
                    float zdmfde = mixes ? zentr : 0.0f;
                    float zmfb = max(mfu_b, p_cmfcmin);
                    float zentest = min(p_centrmax, zent_rate / (zmfb * zrrho));
                    float zdmfen = mixes ? (zentr * gate_k + zent_on * zentest * zmfb * dzp) : 0.0f;

                    float zmftest = mfu_b + zdmfen - zdmfde;
                    zdmfen = max(zdmfen - max(zmftest - mfmax_k, 0.0f), 0.0f);
                    zdmfde = min(zdmfde, 0.75f * mfu_b);
                    float mfu_turb = mfu_b + zdmfen - zdmfde;

                    float zbuoyz = max(buoy_b, 0.0f);
                    float zbuoy_new = zbuoy_acc + zbuoyz * zdz_k;
                    float zoentr_fr = clamp(zbuoyz * 0.5f / (1.0f + zbuoy_new) + zdrodz, 0.0f, p_centrmax);
                    float zoentr = mixes ? (w_dp * zoentr_fr * dzg * mfu_b) : 0.0f;
                    float zodetr_raw = mixes ? (org_rate * mfu_b * dzp) : 0.0f;
                    zmftest = mfu_turb + zoentr - w_dp * zodetr_raw;
                    zoentr = max(zoentr - max(zmftest - mfmax_k, 0.0f), 0.0f);

                    float zalvs_u = (tu_b > c_tmelt) ? c_alhc : c_alhs;
                    float zmse = cpcu_bk * tu_b + zalvs_u * qu_b + geoh_bk;
                    float znevn = (geoh_kct0 - geoh_bk) * (zmse - hhatt_bk) * inv_grav;
                    if (znevn <= 0.0f) znevn = 1.0f;
                    float zodmax = max((hcbase_u - zmse) / znevn * dzg * mfu_b, 0.0f);
                    float zodetr = (mixes && (k <= khmin)) ? min(zodetr_raw, zodmax) : zodetr_raw;
                    zodetr = w_dp * min(zodetr, 0.75f * mfu_turb);
                    float mfu_new = mfu_turb + zoentr - zodetr;
                    float mfu_div = max(mfu_new, p_cmfcmin);

                    float zalvs_e = (tenh_bk > c_tmelt) ? c_alhc : c_alhs;
                    float zga = zalvs_e * qsenh_bk / (c_rv * tenh_bk * tenh_bk);
                    float zdt = (lu_b - c_vtmpc1 * (qsenh_bk - qenh_bk)) / (1.0f / tenh_bk + c_vtmpc1 * zga);
                    float zscod = max(cpcu_bk * tenh_bk + geoh_bk + cpcu_bk * zdt, 0.0f);
                    float zqcod = max(qsenh_bk + zga * zdt, 0.0f);
                    float ent = zdmfen + zoentr;
                    float s_flux = mfu_b * s_b + ent * s_e - zdmfde * s_b - zodetr * zscod;
                    float q_flux = mfu_b * qu_b + ent * qenh_bk - zdmfde * qu_b - zodetr * zqcod;
                    float l_flux = mfu_b * lu_b - (zdmfde + zodetr) * lu_b;
                    float plude_mix = lu_b * (zdmfde + zodetr);
                    float t_mix = clamp((s_flux / mfu_div - geoh_k) / cpcu_k, 100.0f, 400.0f);
                    float q_mix = q_flux / mfu_div;
                    float l_mix = l_flux / mfu_div;

                    float tu_new, qu_new, cond;
                    cuadjtq_newton_f32(
                        t_mix, q_mix, max(paph_k, 1.0f),
                        rd_over_rv, c_vtmpc1, c_tmelt, c_alhc, c_alhs, c_cpd,
                        tu_new, qu_new, cond
                    );
                    float lu_new = l_mix + cond;

                    float zbuo = (tu_new * (1.0f + c_vtmpc1 * qu_new - lu_new)
                                  - tenh_k * (1.0f + c_vtmpc1 * qenh_k)
                                  + ((is_mid && (k == kbase_u)) ? zlift : 0.0f));
                    bool asc_ok = (k >= kctop0_u) && (k >= 2)
                        && (cond > 0.0f) && (zbuo > 0.0f) && (mfu_new >= 0.01f * mfub_u);
                    float s = asc_ok ? 1.0f : 0.0f;

                    float pzone_w = ((p_base - paph_k) >= zdnoprc_col) ? 1.0f : 0.0f;
                    float lu_after = lu_new / (1.0f + p_cprcon * pzone_w * c_grav * dzg);
                    float pdmfup_k = s * max((lu_new - lu_after) * mfu_new, 0.0f);

                    float ov = (1.0f - s) * p_cmfctop * mfu_b;
                    float mfa_k = s * mfu_new;
                    float mfu_k = mfa_k + ov;
                    float mfu_k_div = max(mfu_k, p_cmfcmin);
                    float lu_pub = (mfa_k * lu_after + ov * lu_new) / mfu_k_div;
                    float peff_k = (mfu_k > 0.0f)
                        ? (ham_peff_f32(lu_new, lu_after, tu_new, c_tmelt) * mfa_k / mfu_k_div)
                        : 0.0f;
                    float plude_k = s * plude_mix + (1.0f - s) * (1.0f - p_cmfctop) * mfu_b * lu_b;

                    float zdmfde_m = zdmfde + zodetr;
                    bool no_entr = ent <= 0.0f;
                    float zz = (w_dp + w_md) * (no_entr ? 3.0f : 2.0f)
                             + w_sh * (no_entr ? 1.0f : 0.0f);
                    float zdmfeu = ent + zz * zdmfde_m;
                    float zdmfdu = min(zdmfde_m + zz * zdmfde_m, 0.75f * mfu_b);
                    float zmfuu_new = zmfuu + zdmfeu * IN3D(3, k) - zdmfdu * uu_b;
                    float zmfuv_new = zmfuv + zdmfeu * IN3D(4, k) - zdmfdu * vu_b;
                    float uu_a = (mfu_new > 0.0f) ? (zmfuu_new / mfu_div) : uu_b;
                    float vu_a = (mfu_new > 0.0f) ? (zmfuv_new / mfu_div) : vu_b;
                    float uu_pub = (mfu_k > 0.0f) ? ((mfa_k * uu_a + ov * uu_b) / mfu_k_div) : uu_a;
                    float vu_pub = (mfu_k > 0.0f) ? ((mfa_k * vu_a + ov * vu_b) / mfu_k_div) : vu_a;

                    float zbuoyz_here = (c_grav * (tu_new - tenh_k) / tenh_k
                                         + c_grav * c_vtmpc1 * (qu_new - qenh_k)
                                         - c_grav * lu_after);

                    WS_W(10, k, tu_new);
                    WS_W(11, k, qu_new);
                    WS_W(12, k, (is_mid && (k == kseed)) ? 0.0f : lu_pub);
                    WS_W(13, k, (is_mid && (k == kseed)) ? 0.0f : mfu_k);
                    WS_W(14, k, pdmfup_k);
                    WS_W(15, k, ov_cond + plude_k);
                    WS_W(16, k, uu_pub);
                    WS_W(17, k, vu_pub);
                    OUT_W(8, k, ent);
                    OUT_W(14, k, peff_k);

                    if (asc_ok) kctop_c = k;
                    if (k == (kseed - 1)) first_test = s;
                    tu_b = tu_new; qu_b = qu_new; mfu_b = mfa_k; lu_b = lu_after;
                    uu_b = uu_a; vu_b = vu_a; buoy_b = zbuoyz_here;
                    zbuoy_acc = zbuoy_new;
                    zmfuu = zmfuu_new * s;
                    zmfuv = zmfuv_new * s;
                    ov_cond = ov * lu_new;
                    alive = asc_ok;
                }}
            }}
            out_kctop = kctop_c;
            float ldcum_ex = (kctop_c != (NLEV - 2)) ? 1.0f : 0.0f;
            out_ldcum_w = ((!is_mid) && (kbase_u == (NLEV - 2))) ? first_test : ldcum_ex;
        }};

        // 4. First ascent.
        int actual_ktop = NLEV - 2;
        float first_ldcum_w = 0.0f;
        run_updraft(cloud_base, kctop0_first, conv_type, mass_flux_base, tw0, tw1, tw2, actual_ktop, first_ldcum_w);
        bool ldcum_first = (actual_ktop != (NLEV - 2));

        float zpbmpt = PAPH(cloud_base) - PAPH(actual_ktop);
        int conv_type_final = (ldcum_first && (conv_type == 1) && (zpbmpt < 2.0e4f)) ? 2 : conv_type;

        float precip_rate_1 = 0.0f;
        if (ldcum_first) {{
            for (int k = 0; k < NLEV; ++k) precip_rate_1 += WS_R(14, k);
        }}

        // 5. Downdraft (cudlfs + cuddraf): writes WS 18..21, OUT 7 (mfd), OUT 9 (dmfen_dn), OUT 0 (pdmfdp temp).
        int lfs = actual_ktop;
        bool has_lfs = false;
        float zmftop = -p_cmfdeps * mass_flux_base;
        if (precip_rate_1 > 0.0f) {{
            for (int j = 2; j <= NLEV - 4; ++j) {{
                if (j > actual_ktop && j < cloud_base) {{
                    float tenh_j = WS_R(3, j);
                    float qenh_j = WS_R(4, j);
                    float twb, qwb, dmy_c;
                    cuadjtq_f32(
                        tenh_j, qenh_j, PAPH(j), 2,
                        rd_over_rv, c_vtmpc1, c_tmelt, c_alhc, c_alhs, c_cpd,
                        twb, qwb, dmy_c
                    );
                    float t_mix = 0.5f * (WS_R(10, j) + twb);
                    float q_mix = 0.5f * (WS_R(11, j) + qwb);
                    float zbuo = (t_mix * (1.0f + c_vtmpc1 * q_mix)
                                  - tenh_j * (1.0f + c_vtmpc1 * qenh_j));
                    float zcond = qenh_j - qwb;
                    if ((zbuo < 0.0f) && (precip_rate_1 > 10.0f * zmftop * zcond)) {{
                        has_lfs = true;
                        lfs = j;
                        break;
                    }}
                }}
            }}
        }}

        float twb_lfs, qwb_lfs, dmy_clfs;
        cuadjtq_f32(
            WS_R(3, lfs), WS_R(4, lfs), PAPH(lfs), 2,
            rd_over_rv, c_vtmpc1, c_tmelt, c_alhc, c_alhs, c_cpd,
            twb_lfs, qwb_lfs, dmy_clfs
        );
        float zcond0 = WS_R(4, lfs) - qwb_lfs;
        float mfd_seed = has_lfs ? zmftop : 0.0f;
        float pdmfdp_seed = -0.5f * mfd_seed * zcond0;
        int above_lfs = max(lfs - 1, 0);
        int itopde = NLEV - 3;
        float ps = PAPH(NLEV);
        float taper_depth = max(ps - PAPH(itopde), 1.0e-6f);

        for (int j = 0; j < NLEV; ++j) {{
            OUT_W(0, j, (j == above_lfs) ? pdmfdp_seed : 0.0f);
            OUT_W(9, j, 0.0f);
        }}

        auto dd_init_vals = [&](
            int j, thread float& td_ij, thread float& qd_ij, thread float& mfd_ij,
            thread float& ud_ij, thread float& vd_ij
        ) {{
            if (j == lfs) {{
                td_ij = has_lfs ? (0.5f * (WS_R(10, lfs) + twb_lfs)) : WS_R(3, lfs);
                qd_ij = has_lfs ? (0.5f * (WS_R(11, lfs) + qwb_lfs)) : WS_R(4, lfs);
                mfd_ij = mfd_seed;
                ud_ij = 0.5f * (WS_R(16, lfs) + IN3D(3, above_lfs));
                vd_ij = 0.5f * (WS_R(17, lfs) + IN3D(4, above_lfs));
            }} else {{
                td_ij = WS_R(3, j);
                qd_ij = WS_R(4, j);
                mfd_ij = 0.0f;
                ud_ij = 0.0f;
                vd_ij = 0.0f;
            }}
        }};

        float td_a, qd_a, mfd_a, ud_a, vd_a;
        dd_init_vals(0, td_a, qd_a, mfd_a, ud_a, vd_a);
        float mfd_itopde = (itopde == lfs) ? mfd_seed : 0.0f;
        float rain_dd = precip_rate_1 + pdmfdp_seed;

        for (int j = 0; j < NLEV; ++j) {{
            float td_ij, qd_ij, mfd_ij, ud_ij, vd_ij;
            dd_init_vals(j, td_ij, qd_ij, mfd_ij, ud_ij, vd_ij);
            bool dd_act = has_lfs && (j > lfs) && (j >= 2) && (mfd_a < 0.0f);
            float td_o, qd_o, mfd_o, ud_o, vd_o;
            if (!dd_act) {{
                td_o = td_ij; qd_o = qd_ij; mfd_o = mfd_ij; ud_o = ud_ij; vd_o = vd_ij;
            }} else {{
                int up = j - 1;
                float tenh_a = WS_R(3, up);
                float qenh_a = WS_R(4, up);
                float geoh_a = WS_R(2, up);
                float cpcu_a = WS_R(7, up);
                float dp_a = WS_R(0, up);
                float zentr = (p_entrdd * mfd_a * c_rd * tenh_a / (c_grav * max(PAPH(up), 1.0f))) * dp_a;
                bool in_tap = j > itopde;
                float zdmfen = in_tap ? 0.0f : zentr;
                float zdmfde = in_tap ? (mfd_itopde * dp_a / taper_depth) : zentr;
                float mfd_new = mfd_a + zdmfen - zdmfde;
                float s_a = cpcu_a * td_a + geoh_a;
                float s_e = cpcu_a * tenh_a + geoh_a;
                float div = min(-p_cmfcmin, mfd_new);
                float s_new = (mfd_a * s_a + zdmfen * s_e - zdmfde * s_a) / div;
                float q_new = (mfd_a * qd_a + zdmfen * qenh_a - zdmfde * qd_a) / div;
                float tenh_j = WS_R(3, j);
                float qenh_j = WS_R(4, j);
                float td_new = clamp((s_new - WS_R(2, j)) / WS_R(7, j), 100.0f, 400.0f);
                float td_adj, qd_adj, zcond;
                cuadjtq_f32(
                    td_new, q_new, max(PAPH(j), 1.0f), 2,
                    rd_over_rv, c_vtmpc1, c_tmelt, c_alhc, c_alhs, c_cpd,
                    td_adj, qd_adj, zcond
                );
                float zbuo = (td_adj * (1.0f + c_vtmpc1 * qd_adj)
                              - tenh_j * (1.0f + c_vtmpc1 * qenh_j));
                bool keep = (zbuo < 0.0f) && ((rain_dd - mfd_new * zcond) > 0.0f);
                mfd_o = keep ? mfd_new : 0.0f;
                float zdmfdp = -mfd_o * zcond;
                ud_o = keep ? ((mfd_a * ud_a + zdmfen * IN3D(3, up) - zdmfde * ud_a) / div) : ud_ij;
                vd_o = keep ? ((mfd_a * vd_a + zdmfen * IN3D(4, up) - zdmfde * vd_a) / div) : vd_ij;
                td_o = td_adj;
                qd_o = qd_adj;
                rain_dd += zdmfdp;
                OUT_W(0, up, zdmfdp);
                OUT_W(9, up, keep ? (-zdmfen) : 0.0f);
            }}
            if (j == itopde) mfd_itopde = mfd_o;
            WS_W(18, j, td_o);
            WS_W(19, j, qd_o);
            OUT_W(7, j, mfd_o);
            WS_W(20, j, ud_o);
            WS_W(21, j, vd_o);
            td_a = td_o; qd_a = qd_o; mfd_a = mfd_o; ud_a = ud_o; vd_a = vd_o;
        }}

        // 6. Nordeng CAPE closure / shallow moisture re-closure + second ascent.
        float zheat = 0.0f;
        float zcape_pl = 0.0f;
        for (int k = actual_ktop + 1; k <= cloud_base; ++k) {{
            if (k >= 0 && k < NLEV) {{
                int up = max(k - 1, 0);
                float tenh_k = WS_R(3, k);
                float qenh_k = WS_R(4, k);
                float zroi = c_rd * tenh_k * (1.0f + c_vtmpc1 * qenh_k) / max(PAPH(k), 1.0f);
                float zdz = WS_R(0, up) * zroi * inv_grav;
                float net_mf = WS_R(13, k) + OUT_R(7, k);
                zheat += (((IN3D(0, up) - IN3D(0, k) + c_grav * zdz / WS_R(7, k)) / tenh_k
                           + c_vtmpc1 * (IN3D(1, up) - IN3D(1, k)))
                          * (c_grav * net_mf) * zroi);
                zcape_pl += (c_grav * (WS_R(10, k) - tenh_k) / tenh_k
                             + c_grav * c_vtmpc1 * (WS_R(11, k) - qenh_k)
                             - c_grav * WS_R(12, k)) * zdz;
            }}
        }}
        float zmfub = max(mass_flux_base, p_cmfcmin);
        float zmfub1 = min(max(zcape_pl * zmfub / (max(zheat, 1.0e-10f) * p_tau), p_mfub1_min), mfu_cfl_max);

        float mfd_ikb = OUT_R(7, cloud_base);
        float zeps = (mfd_ikb < 0.0f) ? p_cmfdeps : 0.0f;
        float qenh_ikb = WS_R(4, cloud_base);
        float zqumqe_sh = (WS_R(11, cloud_base) + WS_R(12, cloud_base)
                           - zeps * WS_R(19, cloud_base)
                           - (1.0f - zeps) * qenh_ikb);
        float zdqmin_sh = max(0.01f * qenh_ikb, 1.0e-10f);
        float zdqpbl_g = zdqpbl * c_grav;
        float zmfub1_sh = ((zdqpbl_g > 0.0f) && (zqumqe_sh > zdqmin_sh) && (zmfub < mfu_cfl_max))
            ? (zdqpbl_g / (c_grav * max(zqumqe_sh, zdqmin_sh)))
            : zmfub;
        if (!(fabs(zmfub1_sh - zmfub) < 0.2f * zmfub)) zmfub1_sh = zmfub;
        zmfub1_sh = min(zmfub1_sh, min(mfu_cfl_max, p_cmfcmax));

        float rescale = 1.0f;
        if (conv_type_final == 1) rescale = zmfub1 / zmfub;
        else if (conv_type_final == 2) rescale = zmfub1_sh / zmfub;

        bool demoted = (conv_type == 1) && (conv_type_final == 2);
        float fw0 = demoted ? 0.0f : tw0;
        float fw1 = demoted ? (tw0 + tw1) : tw1;
        float fw2 = tw2;

        bool switch_mid = cubase_on && (!ldcum_first) && has_mid_base;
        int base_final = switch_mid ? midlev_base : cloud_base;
        int type_final = switch_mid ? 3 : conv_type_final;
        if (switch_mid) {{
            fw0 = 0.0f; fw1 = 0.0f; fw2 = 1.0f;
        }}
        float mfub_mid = min(
            clamp(-IN3D(8, midlev_base) * inv_grav, p_cmfcmin, p_cmfcmax),
            (WS_R(0, max(midlev_base - 1, 0)) * inv_grav) / dt
        );
        float mfub_final = switch_mid ? mfub_mid : (mass_flux_base * rescale);
        int kctop0_final = ldcum_first ? actual_ktop : kctop0_no_cb;

        int final_ktop = NLEV - 2;
        float second_ldcum_w = 0.0f;
        run_updraft(base_final, kctop0_final, type_final, mfub_final, fw0, fw1, fw2, final_ktop, second_ldcum_w);

        float ldcum_w = 0.0f;
        if (switch_mid) ldcum_w = second_ldcum_w;
        else if (use_midlev) ldcum_w = first_ldcum_w * second_ldcum_w;
        else ldcum_w = (zlo1_ok ? 1.0f : 0.0f) * first_ldcum_w * second_ldcum_w;
        bool ldcum = ldcum_w > 0.5f;

        if (!ldcum) {{
            zero_column_outputs(base_final, final_ktop);
            return;
        }}

        float dd_scale = (ldcum_first && (lfs >= final_ktop)) ? rescale : 0.0f;
        for (int k = 0; k < NLEV; ++k) {{
            OUT_W(7, k, OUT_R(7, k) * dd_scale);
            OUT_W(0, k, OUT_R(0, k) * dd_scale);
            OUT_W(9, k, OUT_R(9, k) * dd_scale);
        }}

        // ------------------------------------------------------------------
        // 7. cuflx 3-pass precipitation budget + cudtdq + cududv.
        //    Temp slots in out_3d: 0=pdmfdp_adj, 1=rain_lev, 2=snow_lev,
        //    3=zdrfl, 4=pdpmel (overwritten by dtedt/dqdt/dudt/dvdt/dqc_dt).
        // ------------------------------------------------------------------
        float zcons1_p = c_cpd / (c_alhf * c_grav * dt);
        float zcons2_p = 1.0f / (c_grav * dt);
        float ztmelp2 = c_tmelt + 2.0f;

        auto run_part = [&](thread float& prfl_o, thread float& psfl_o) {{
            float zr = 0.0f, zs = 0.0f;
            for (int k = 0; k < NLEV; ++k) {{
                float gen = WS_R(14, k) + OUT_R(0, k);
                float tk = IN3D(0, k);
                float qk = IN3D(1, k);
                float dpk = WS_R(0, k);
                bool warm = tk > c_tmelt;
                if (warm) zr += gen; else zs += gen;
                float zfac = zcons1_p * (1.0f + c_vtmpc2 * qk) * dpk;
                float zsnmlt = (warm && (zs > 0.0f)) ? min(zs, zfac * max(tk - ztmelp2, 0.0f)) : 0.0f;
                zs -= zsnmlt;
                zr += zsnmlt;
                OUT_W(4, k, zsnmlt);
                OUT_W(1, k, zr);
                OUT_W(2, k, zs);
            }}
            prfl_o = zr;
            psfl_o = zs;
        }};

        float prfl, psfl;
        run_part(prfl, psfl);

        if (CONS_DD != 0) {{
            float def_r = max(-prfl, 0.0f);
            float def_s = max(-psfl, 0.0f);
            if ((def_r > 0.0f) || (def_s > 0.0f)) {{
                float rem_r = def_r, rem_s = def_s;
                for (int k = NLEV - 1; k >= 0; --k) {{
                    float pdm = OUT_R(0, k);
                    float upt = -min(pdm, 0.0f);
                    bool warm = IN3D(0, k) > c_tmelt;
                    float fg = 0.0f;
                    if (warm) {{
                        fg = min(rem_r, upt);
                        rem_r -= fg;
                    }} else {{
                        fg = min(rem_s, upt);
                        rem_s -= fg;
                    }}
                    OUT_W(0, k, pdm + fg);
                }}
                run_part(prfl, psfl);
            }}
        }}

        float floor_source = max(-prfl, 0.0f) + max(-psfl, 0.0f);
        prfl = max(prfl, 0.0f);
        psfl = max(psfl, 0.0f);

        // Build updraft_area_cover parameters if USE_UP_COV.
        int kb_cov = -1;
        float mfu_base_cov = 0.0f;
        float mass_below_base_cov = 0.0f;
        if (USE_UP_COV != 0) {{
            for (int k = NLEV - 1; k >= 0; --k) {{
                if (WS_R(13, k) > 0.0f) {{
                    kb_cov = k;
                    mfu_base_cov = WS_R(13, k);
                    break;
                }}
            }}
            int take_cov = max(kb_cov, 0);
            for (int j = take_cov; j < NLEV; ++j) {{
                mass_below_base_cov += WS_R(0, j) * inv_grav;
            }}
        }}

        // Pass 2: sub-cloud Kessler evaporation.
        float zpsubcl = prfl + psfl;
        float zrsum = zpsubcl;
        float p_surf = max(ps, 1.0f);
        float w_u_safe = max(p_up_vel, 0.01f);
        // Running mass_below for updraft_area_cover: total column mass first.
        float mass_below_run = 0.0f;
        if (USE_UP_COV != 0) {{
            for (int k = 0; k < NLEV; ++k) mass_below_run += WS_R(0, k) * inv_grav;
        }}

        for (int k = 0; k < NLEV; ++k) {{
            float dpk = WS_R(0, k);
            float mk = dpk * inv_grav;
            float cov_k = 0.05f;
            if (USE_UP_COV != 0) {{
                float zzp_c = mass_below_run / max(mass_below_base_cov, 1.0e-30f);
                if (type_final == 3) zzp_c = zzp_c * zzp_c;
                float mfu_eff = ((k > kb_cov) && (kb_cov >= 0))
                    ? (mfu_base_cov * zzp_c)
                    : max(WS_R(13, k), 0.0f);
                float tu_k = WS_R(10, k);
                float t_rho = (tu_k > 1.0f) ? tu_k : IN3D(0, k);
                float rho_u = IN3D(2, k) / (c_rd * t_rho);
                cov_k = mfu_eff / (w_u_safe * rho_u);
                mass_below_run -= mk;
            }}
            float zps_sav = zpsubcl;
            bool has_shaft = cov_k > 1.0e-12f;
            bool ev_act = (k >= base_final) && (zpsubcl > 1.0e-20f) && has_shaft;
            float zdrfl = 0.0f;
            if (ev_act) {{
                float qs_k = WS_R(6, k);
                float q_k = IN3D(1, k);
                float eta_k = clamp(IN3D(2, k) / p_surf, 1.0e-4f, 1.0f);
                float cevap_k = p_cevapcu * 261.0f * sqrt((1.0e3f / (38.3f * 0.293f)) * sqrt(eta_k)) * 0.5f * inv_grav;
                float r_root = max(0.0f, sqrt(max(max(zpsubcl, 0.0f) / cov_k, 1.0e-30f))
                                         - cevap_k * dpk * max(qs_k - q_k, 0.0f));
                float zrnew = (r_root * r_root) * cov_k;
                float zrmin = zpsubcl - cov_k * max(0.8f * qs_k - q_k, 0.0f) * zcons2_p * dpk;
                float zrfln = max(max(zrnew, zrmin), 0.0f);
                zdrfl = min(0.0f, zrfln - zpsubcl);
                zpsubcl = zrfln;
            }}
            OUT_W(3, k, zdrfl);
            float zdpevap = -zdrfl;
            float evap_lev = (zps_sav > 1.0e-20f) ? (zdpevap * zrsum / zps_sav) : 0.0f;
            float zfprec = OUT_R(1, k) + OUT_R(2, k);
            float ev_frac = (zfprec > 1.0e-10f) ? clamp(evap_lev / zfprec, 0.0f, 1.0f) : 0.0f;
            OUT_W(15, k, ev_frac);
        }}

        float zdpevap_tot = zpsubcl - zrsum;
        float inv_zr = (zrsum > 1.0e-20f) ? (1.0f / zrsum) : 0.0f;
        float rain_sfc = max(prfl + zdpevap_tot * prfl * inv_zr, 0.0f);
        float snow_sfc = max(psfl + zdpevap_tot * psfl * inv_zr, 0.0f);

        // precip_flux (OUT slot 10) + precip_formation (OUT slot 11) + qc_conv/qi_conv (12, 13).
        float cum_zdrfl = 0.0f;
        float prev_flux_bot = 0.0f;
        for (int k = 0; k < NLEV; ++k) {{
            OUT_W(10, k, prev_flux_bot);
            cum_zdrfl += OUT_R(3, k);
            prev_flux_bot = max(max(OUT_R(1, k), 0.0f) + max(OUT_R(2, k), 0.0f) + cum_zdrfl, 0.0f);

            float pdmfup_raw = WS_R(14, k);
            OUT_W(11, k, max(pdmfup_raw, 0.0f));
            float mfu_k = WS_R(13, k);
            float lu_in_pl = (mfu_k > 0.0f) ? WS_R(12, k) : 0.0f;
            bool pl_liq = WS_R(10, k) > c_tmelt;
            OUT_W(12, k, pl_liq ? lu_in_pl : 0.0f);
            OUT_W(13, k, pl_liq ? 0.0f : lu_in_pl);
        }}

        // Sub-cloud taper factor helper zzp(k) relative to base_final.
        float p_base_fin = PAPH(base_final);
        float denom_tap = max(ps - p_base_fin, 1.0e-30f);
        auto taper_zzp = [&](int k) -> float {{
            float zzp = (ps - PAPH(k)) / denom_tap;
            return (type_final == 3) ? (zzp * zzp) : zzp;
        }};

        float mfu_kb = WS_R(13, base_final);
        float cpcu_kb = WS_R(7, base_final);
        float pmfus_kb = mfu_kb * cpcu_kb * (WS_R(10, base_final) - WS_R(3, base_final));
        float pmfuq_kb = mfu_kb * (WS_R(11, base_final) - WS_R(4, base_final));
        float pmful_kb = mfu_kb * WS_R(12, base_final);

        auto eval_fluxes = [&](
            int k, thread float& fs, thread float& fq, thread float& fl,
            thread float& alv_fl, thread float& fds, thread float& fdq
        ) {{
            if (k >= NLEV) {{
                fs = 0.0f; fq = 0.0f; fl = 0.0f; alv_fl = 0.0f; fds = 0.0f; fdq = 0.0f;
                return;
            }}
            float tenh_k = WS_R(3, k);
            float qenh_k = WS_R(4, k);
            float cpcu_k = WS_R(7, k);
            if (k > base_final) {{
                float zzp = taper_zzp(k);
                fs = pmfus_kb * zzp;
                fq = pmfuq_kb * zzp;
                fl = pmful_kb * zzp;
            }} else {{
                float mfu_k = WS_R(13, k);
                fs = mfu_k * cpcu_k * (WS_R(10, k) - tenh_k);
                fq = mfu_k * (WS_R(11, k) - qenh_k);
                fl = mfu_k * WS_R(12, k);
            }}
            alv_fl = ((tenh_k > c_tmelt) ? c_alhc : c_alhs) * fl;
            float mfd_k = OUT_R(7, k);
            fds = mfd_k * cpcu_k * (WS_R(18, k) - tenh_k);
            fdq = mfd_k * (WS_R(19, k) - qenh_k);
        }};

        // Momentum fluxes helper (with top copy k=0 <- k=1 and sub-cloud taper).
        auto raw_mom = [&](int k, thread float& fuu, thread float& fuv, thread float& fdu, thread float& fdv) {{
            int kk = (k == 0) ? 1 : k;
            int up = max(kk - 1, 0);
            float u_up = IN3D(3, up);
            float v_up = IN3D(4, up);
            float mfu_k = WS_R(13, kk);
            float mfd_k = OUT_R(7, kk);
            fuu = mfu_k * (WS_R(16, kk) - u_up);
            fuv = mfu_k * (WS_R(17, kk) - v_up);
            fdu = mfd_k * (WS_R(20, kk) - u_up);
            fdv = mfd_k * (WS_R(21, kk) - v_up);
        }};
        float fuu_kb, fuv_kb, fdu_kb, fdv_kb;
        raw_mom(base_final, fuu_kb, fuv_kb, fdu_kb, fdv_kb);
        auto eval_mom = [&](int k, thread float& mu, thread float& mv) {{
            if (k >= NLEV) {{ mu = 0.0f; mv = 0.0f; return; }}
            float fuu, fuv, fdu, fdv;
            if (k > base_final) {{
                float zzp = taper_zzp(k);
                fuu = fuu_kb * zzp; fuv = fuv_kb * zzp;
                fdu = fdu_kb * zzp; fdv = fdv_kb * zzp;
            }} else {{
                raw_mom(k, fuu, fuv, fdu, fdv);
            }}
            mu = fuu + fdu;
            mv = fuv + fdv;
        }};

        float fs_k, fq_k, fl_k, afl_k, fds_k, fdq_k;
        eval_fluxes(0, fs_k, fq_k, fl_k, afl_k, fds_k, fdq_k);
        float mu_k = 0.0f, mv_k = 0.0f;
        if (p_lmfdudv) eval_mom(0, mu_k, mv_k);

        for (int k = 0; k < NLEV; ++k) {{
            float fs_n, fq_n, fl_n, afl_n, fds_n, fdq_n;
            eval_fluxes(k + 1, fs_n, fq_n, fl_n, afl_n, fds_n, fdq_n);

            float mass_k = WS_R(0, k) * inv_grav;
            float tk = IN3D(0, k);
            bool warm_k = tk > c_tmelt;
            float zalv = warm_k ? c_alhc : c_alhs;
            float plude_k = WS_R(15, k);
            float pdmfup_adj_k = WS_R(14, k) + OUT_R(3, k);
            float pdmfdp_adj_k = OUT_R(0, k);
            float pdpmel_k = OUT_R(4, k);

            float ledger_src = plude_k + pdmfup_adj_k + pdmfdp_adj_k;
            float heat = ((fs_n - fs_k) + (fds_n - fds_k) - c_alhf * pdpmel_k
                          - (afl_n - afl_k) + zalv * ledger_src);
            float dtedt_k = heat / (cp_m_fn(k) * mass_k);
            float dqdt_k = ((fq_n - fq_k) + (fdq_n - fdq_k) + (fl_n - fl_k) - ledger_src) / mass_k;
            float dqc_k = warm_k ? (plude_k / mass_k) : 0.0f;
            float dqi_k = warm_k ? 0.0f : (plude_k / mass_k);

            float dudt_k = 0.0f, dvdt_k = 0.0f;
            if (p_lmfdudv) {{
                float mu_n, mv_n;
                eval_mom(k + 1, mu_n, mv_n);
                dudt_k = (mu_n - mu_k) / mass_k;
                dvdt_k = (mv_n - mv_k) / mass_k;
                mu_k = mu_n; mv_k = mv_n;
            }}

            float mfu_tap_k = (k > base_final) ? (mfu_kb * taper_zzp(k)) : WS_R(13, k);

            OUT_W(0, k, dudt_k);
            OUT_W(1, k, dvdt_k);
            OUT_W(2, k, dtedt_k);
            OUT_W(3, k, dqdt_k);
            OUT_W(4, k, dqc_k);
            OUT_W(5, k, dqi_k);
            OUT_W(6, k, mfu_tap_k);

            fs_k = fs_n; fq_k = fq_n; fl_k = fl_n;
            afl_k = afl_n; fds_k = fds_n; fdq_k = fdq_n;
        }}

        float deep_ind = (type_final == 1) ? 1.0f : 0.0f;
        int kt_cl = clamp(final_ktop, 0, NLEV);
        int kb_cl2 = clamp(base_final, 0, NLEV);
        out_2d[0 * ncols + col] = rain_sfc + snow_sfc;
        out_2d[1 * ncols + col] = snow_sfc;
        out_2d[2 * ncols + col] = floor_source;
        out_2d[3 * ncols + col] = deep_ind;
        out_2d[4 * ncols + col] = (type_final == 2) ? 1.0f : 0.0f;
        out_2d[5 * ncols + col] = (type_final == 3) ? 1.0f : 0.0f;
        out_2d[6 * ncols + col] = deep_ind * PAPH(kt_cl);
        out_2d[7 * ncols + col] = deep_ind * PAPH(kb_cl2);
        out_2d[8 * ncols + col] = 0.0f; // cape placeholder

        out_i32[0 * ncols + col] = type_final;
        out_i32[1 * ncols + col] = base_final;
        out_i32[2 * ncols + col] = final_ktop;
    """
    kern = mx.fast.metal_kernel(
        name=f"tiedtke_conv_l{nlev}_u{use_updraft_cover}_c{conservative_dd}_d{direct_mlx}",
        input_names=in_names,
        output_names=["out_3d", "out_2d", "out_i32", "ws_out"],
        header=_HEADER,
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def pack_params_f(dt: Any, params: ConvectionParameters) -> jnp.ndarray:
    """Pack `dt`, `ConvectionParameters`, and `jcm.constants` into `(36,)` float32."""
    return jnp.stack(
        [
            jnp.asarray(dt, jnp.float32),
            jnp.asarray(params.entrpen, jnp.float32),
            jnp.asarray(params.entrscv, jnp.float32),
            jnp.asarray(params.entrmid, jnp.float32),
            jnp.asarray(params.cu_centrmax, jnp.float32),
            jnp.asarray(params.tau, jnp.float32),
            jnp.asarray(params.cmfcmax, jnp.float32),
            jnp.asarray(params.cmfcmin, jnp.float32),
            jnp.asarray(params.cprcon, jnp.float32),
            jnp.asarray(params.cu_dnoprc_ocean, jnp.float32),
            jnp.asarray(params.cu_dnoprc_land, jnp.float32),
            jnp.asarray(params.cevapcu, jnp.float32),
            jnp.asarray(params.cu_updraft_velocity, jnp.float32),
            jnp.asarray(params.cu_cmfctop, jnp.float32),
            jnp.asarray(params.cu_mfub1_min, jnp.float32),
            jnp.asarray(params.cmfdeps, jnp.float32),
            jnp.asarray(params.entrdd, jnp.float32),
            jnp.asarray(params.cu_cminbuoy, jnp.float32),
            jnp.asarray(params.cu_cmaxbuoy, jnp.float32),
            jnp.asarray(params.cu_cbfac, jnp.float32),
            jnp.asarray(params.cu_midlev_rh, jnp.float32),
            jnp.asarray(params.cu_midlev_zmin, jnp.float32),
            jnp.asarray(params.cu_midlev_ptop, jnp.float32),
            jnp.asarray(params.lmfdudv, jnp.float32),
            jnp.asarray(params.cu_lmfmid, jnp.float32),
            jnp.float32(c.alhc),
            jnp.float32(c.alhs),
            jnp.float32(c.alhf),
            jnp.float32(c.cpd),
            jnp.float32(c.cpv),
            jnp.float32(c.rd),
            jnp.float32(c.rv),
            jnp.float32(c.vtmpc1),
            jnp.float32(c.vtmpc2),
            jnp.float32(c.tmelt),
            jnp.float32(c.grav),
        ],
        axis=0,
    )


def run_tiedtke_convection_metal(
    in_3d: Any,
    paph_in: Any,
    in_col: Any,
    params_f: Any,
    *,
    use_updraft_cover: bool,
    conservative_downdraft: bool,
):
    """Execute the fused Tiedtke-Nordeng column convection scheme on Metal."""
    _, nlev, ncols = in_3d.shape
    kern = _get_conv_kernel(
        int(nlev),
        1 if use_updraft_cover else 0,
        1 if conservative_downdraft else 0,
    )
    in_3d_mx = _as_f32_mx(in_3d)
    paph_mx = _as_f32_mx(paph_in)
    in_col_mx = _as_f32_mx(in_col)
    params_mx = _as_f32_mx(params_f)
    ncols_mx = mx.array(np.array([ncols], dtype=np.int32))

    tg = 64 if ncols >= 64 else 32
    grid_x = ((ncols + tg - 1) // tg) * tg
    out_3d_mx, out_2d_mx, out_i32_mx, _ws_mx = kern(
        inputs=[in_3d_mx, paph_mx, in_col_mx, params_mx, ncols_mx],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(16, nlev, ncols), (9, ncols), (3, ncols), (22, nlev, ncols)],
        output_dtypes=[mx.float32, mx.float32, mx.int32, mx.float32],
    )
    # Only evaluate the 3 real output buffers (ws_out stays GPU-temporary!).
    mx.eval(out_3d_mx, out_2d_mx, out_i32_mx)
    mps_dev = jax.devices("mps")[0]
    return (
        jax.device_put(np.array(out_3d_mx, copy=False), mps_dev),
        jax.device_put(np.array(out_2d_mx, copy=False), mps_dev),
        jax.device_put(np.array(out_i32_mx, copy=False), mps_dev),
    )


def run_tiedtke_convection_mlx(
    in_3d: Any,
    paph_in: Any,
    in_col: Any,
    params_f: Any,
    *,
    use_updraft_cover: bool,
    conservative_downdraft: bool,
):
    """Execute the Tiedtke-Nordeng Metal kernel and return raw MLX output buffers."""
    _, nlev, ncols = in_3d.shape
    kern = _get_conv_kernel(
        int(nlev),
        1 if use_updraft_cover else 0,
        1 if conservative_downdraft else 0,
    )
    in_3d_mx = _as_f32_mx(in_3d)
    paph_mx = _as_f32_mx(paph_in)
    in_col_mx = _as_f32_mx(in_col)
    params_mx = _as_f32_mx(params_f)
    ncols_mx = mx.array([int(ncols)], dtype=mx.int32)

    tg = 64 if ncols >= 64 else 32
    grid_x = ((ncols + tg - 1) // tg) * tg
    out_3d_mx, out_2d_mx, out_i32_mx, _ws_mx = kern(
        inputs=[in_3d_mx, paph_mx, in_col_mx, params_mx, ncols_mx],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(16, nlev, ncols), (9, ncols), (3, ncols), (22, nlev, ncols)],
        output_dtypes=[mx.float32, mx.float32, mx.int32, mx.float32],
    )
    return out_3d_mx, out_2d_mx, out_i32_mx


_CONV_FMASK_CACHE: dict[tuple[int, int], tuple[Any, Any]] = {}


def _get_fmask_mx(fmask: Any, ncols: int):
    key = (id(fmask), ncols)
    cached = _CONV_FMASK_CACHE.get(key)
    if cached is not None and cached[0] is fmask:
        return cached[1]
    arr_mx = mx.array(
        np.array(fmask, copy=False).reshape(ncols).astype(np.float32, copy=False)
    )
    mx.eval(arr_mx)
    if len(_CONV_FMASK_CACHE) >= 8:
        _CONV_FMASK_CACHE.clear()
    _CONV_FMASK_CACHE[key] = (fmask, arr_mx)
    return arr_mx


def _scalar_float(x: Any) -> float:
    if isinstance(x, (bool, int, float, np.number, np.bool_)):
        return float(x)
    return float(np.asarray(x))


def _scalar_bool(x: Any) -> bool:
    if isinstance(x, (bool, int, float, np.number, np.bool_)):
        return bool(x)
    return bool(np.asarray(x))


_CONV_PARAMS_MX_CACHE: dict[tuple[Any, ...], tuple[tuple[Any, ...], Any]] = {}


def pack_params_f_mlx(dt_f: float, params: ConvectionParameters):
    """Pack `dt`, `ConvectionParameters`, and `jcm.constants` directly into MLX."""
    dt_val = float(dt_f)
    raw_refs = (
        params.entrpen,
        params.entrscv,
        params.entrmid,
        params.cu_centrmax,
        params.tau,
        params.cmfcmax,
        params.cmfcmin,
        params.cprcon,
        params.cu_dnoprc_ocean,
        params.cu_dnoprc_land,
        params.cevapcu,
        params.cu_updraft_velocity,
        params.cu_cmfctop,
        params.cu_mfub1_min,
        params.cmfdeps,
        params.entrdd,
        params.cu_cminbuoy,
        params.cu_cmaxbuoy,
        params.cu_cbfac,
        params.cu_midlev_rh,
        params.cu_midlev_zmin,
        params.cu_midlev_ptop,
        params.lmfdudv,
        params.cu_lmfmid,
        c.physical_constants,
    )
    key = (dt_val, *(id(v) for v in raw_refs))
    cached = _CONV_PARAMS_MX_CACHE.get(key)
    if cached is not None and all(a is b for a, b in zip(cached[0], raw_refs)):
        return cached[1]
    vals = [
        dt_val,
        _scalar_float(params.entrpen),
        _scalar_float(params.entrscv),
        _scalar_float(params.entrmid),
        _scalar_float(params.cu_centrmax),
        _scalar_float(params.tau),
        _scalar_float(params.cmfcmax),
        _scalar_float(params.cmfcmin),
        _scalar_float(params.cprcon),
        _scalar_float(params.cu_dnoprc_ocean),
        _scalar_float(params.cu_dnoprc_land),
        _scalar_float(params.cevapcu),
        _scalar_float(params.cu_updraft_velocity),
        _scalar_float(params.cu_cmfctop),
        _scalar_float(params.cu_mfub1_min),
        _scalar_float(params.cmfdeps),
        _scalar_float(params.entrdd),
        _scalar_float(params.cu_cminbuoy),
        _scalar_float(params.cu_cmaxbuoy),
        _scalar_float(params.cu_cbfac),
        _scalar_float(params.cu_midlev_rh),
        _scalar_float(params.cu_midlev_zmin),
        _scalar_float(params.cu_midlev_ptop),
        1.0 if _scalar_bool(params.lmfdudv) else 0.0,
        1.0 if _scalar_bool(params.cu_lmfmid) else 0.0,
        float(c.alhc),
        float(c.alhs),
        float(c.alhf),
        float(c.cpd),
        float(c.cpv),
        float(c.rd),
        float(c.rv),
        float(c.vtmpc1),
        float(c.vtmpc2),
        float(c.tmelt),
        float(c.grav),
    ]
    arr_mx = mx.array(vals, dtype=mx.float32)
    mx.eval(arr_mx)
    if len(_CONV_PARAMS_MX_CACHE) >= 8:
        _CONV_PARAMS_MX_CACHE.clear()
    _CONV_PARAMS_MX_CACHE[key] = (raw_refs, arr_mx)
    return arr_mx


def run_tiedtke_convection_direct_mlx(
    *,
    t_env_mx: Any,
    tp_mx: Any,
    q_mx: Any,
    u_mx: Any,
    v_mx: Any,
    state_tr_mx: Any,
    qv_tend_mx: Any,
    omega_mx: Any,
    prev_sync_mx: Any,
    paph_mx: Any,
    fmask: Any,
    moist_sup_mx: Any,
    thvsig_mx: Any,
    dt_f: float,
    params: ConvectionParameters,
    qc_idx: int,
    qi_idx: int,
    q_sync_pos: int,
    use_post: bool,
    use_updraft_cover: bool,
    conservative_downdraft: bool,
):
    """Run Tiedtke-Nordeng Metal kernel directly on MLX-resident arrays."""
    nlev, ncols = (int(d) for d in q_mx.shape)
    kern = _get_conv_kernel(
        nlev,
        1 if use_updraft_cover else 0,
        1 if conservative_downdraft else 0,
        1,
    )
    land_frac_mx = _get_fmask_mx(fmask, ncols)
    in_col_mx = mx.stack([land_frac_mx, moist_sup_mx, thvsig_mx], axis=0)
    params_mx = pack_params_f_mlx(dt_f, params)
    meta_i = mx.array(
        [ncols, int(qc_idx), int(qi_idx), int(q_sync_pos), 1 if use_post else 0],
        dtype=mx.int32,
    )
    if prev_sync_mx is None:
        prev_sync_mx = mx.zeros((1,), dtype=mx.float32)

    tg = 64 if ncols >= 64 else 32
    grid_x = ((ncols + tg - 1) // tg) * tg
    out_3d_mx, out_2d_mx, out_i32_mx, _ws_mx = kern(
        inputs=[
            _as_f32_mx(t_env_mx),
            tp_mx,
            q_mx,
            u_mx,
            v_mx,
            state_tr_mx,
            qv_tend_mx,
            omega_mx,
            prev_sync_mx,
            paph_mx,
            in_col_mx,
            params_mx,
            meta_i,
        ],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[
            (16, nlev, ncols),
            (9, ncols),
            (3, ncols),
            (22, nlev, ncols),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.int32, mx.float32],
    )
    return out_3d_mx, out_2d_mx, out_i32_mx
