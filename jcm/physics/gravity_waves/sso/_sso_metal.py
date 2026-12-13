"""Coalesced Apple Silicon Metal kernel for Lott & Miller (1997) SSO drag.

Executes one GPU thread per atmospheric column (`ncols`), fast-exiting on
inactive ocean/flat columns (`>75%` of Earth's surface) and fusing `_orosetup`,
`_gwstress`, `_gwprofil`, `_orodrag`, and `_energy_conserving_cap` in a single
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

_SSO_KERNEL_CACHE: dict[tuple[int, int, int], Any] = {}
_SSO_PREP_CACHE: dict[int, Any] = {}
_SSO_POST_CACHE: dict[int, Any] = {}

_SSO_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline float safe_denom_f32(float x, float floor_val) {
    if (fabs(x) < floor_val) {
        return (x < 0.0f) ? -floor_val : floor_val;
    }
    return x;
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


def can_use_sso_metal(
    temperature: Any,
    u_wind: Any,
    v_wind: Any,
    pressure_full: Any,
    pressure_half: Any,
    height_full: Any,
    terrain: Any,
    params: Any,
    dt: Any,
) -> bool:
    """Return True when concrete float32 Metal SSO execution is applicable."""
    if not _MLX_AVAILABLE or jax.default_backend() != "mps":
        return False
    if (
        isinstance(temperature, jax.core.Tracer)
        or temperature.dtype != jnp.float32
        or temperature.ndim != 2
    ):
        return False
    nlev = int(temperature.shape[0])
    if nlev < 4 or nlev > 128:
        return False
    return not has_tracer(
        u_wind,
        v_wind,
        pressure_full,
        pressure_half,
        height_full,
        terrain.orog,
        terrain.orostd,
        terrain.orosig,
        terrain.orogam,
        terrain.orothe,
        terrain.oropic,
        terrain.oroval,
        params,
        dt,
    )


def _get_sso_kernel(
    nlev: int,
    nktopg: int,
    ntop: int = 1,
    pack_d3: bool = False,
    has_prev: bool = False,
):
    key = (nlev, nktopg, ntop, pack_d3, has_prev)
    kern = _SSO_KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    nlevp1 = nlev + 1
    ilevh = nlev // 3
    ilevh_idx = ilevh - 1
    nktopg_m1 = nktopg - 1
    ntop_m1 = ntop - 1

    if pack_d3:
        if has_prev:
            zero_store = """
                d3_out[0 * ncell + ck] = prev_du[ck];
                d3_out[1 * ncell + ck] = prev_dv[ck];
                d3_out[2 * ncell + ck] = prev_dt[ck];
            """
            fin_store = """
                d3_out[0 * ncell + ck] = prev_du[ck] + zdudt + (uk + zdu) * corr;
                d3_out[1 * ncell + ck] = prev_dv[ck] + zdvdt + (vk + zdv) * corr;
                d3_out[2 * ncell + ck] = prev_dt[ck] + (max(-gain, 0.0f) * inv_dt) * inv_cpd;
            """
        else:
            zero_store = """
                d3_out[0 * ncell + ck] = 0.0f;
                d3_out[1 * ncell + ck] = 0.0f;
                d3_out[2 * ncell + ck] = 0.0f;
            """
            fin_store = """
                d3_out[0 * ncell + ck] = zdudt + (uk + zdu) * corr;
                d3_out[1 * ncell + ck] = zdvdt + (vk + zdv) * corr;
                d3_out[2 * ncell + ck] = (max(-gain, 0.0f) * inv_dt) * inv_cpd;
            """
        ncell_decl = "uint ncell = uint(NLEV) * ncols;"
    else:
        zero_store = """
                du_out[ck] = 0.0f;
                dv_out[ck] = 0.0f;
                dt_out[ck] = 0.0f;
        """
        fin_store = """
                du_out[ck] = zdudt + (uk + zdu) * corr;
                dv_out[ck] = zdvdt + (vk + zdv) * corr;
                dt_out[ck] = (max(-gain, 0.0f) * inv_dt) * inv_cpd;
        """
        ncell_decl = ""

    # Coalesced workspace `(6, nlev + 1, ncols)`:
    #   slot 0: prho
    #   slot 1: pstab
    #   slot 2: pvph
    #   slot 3: pri
    #   slot 4: ptau
    #   slot 5: inc_arr (1..nlev-2)
    src = f"""
        const int NLEV = {nlev};
        const int NLEVP1 = {nlevp1};
        const int ILEVH_IDX = {ilevh_idx};
        const int NKTOPG_M1 = {nktopg_m1};
        const int NTOP_M1 = {ntop_m1};

        const float CRIT_FROUDE = 0.5f;
        const float CRIT_RI = 0.25f;
        const float TRAPPED_FRAC = 1.0f;
        const float MIN_BV = 1.0e-4f;
        const float MIN_ANISO = 1.0e-5f;
        const float MIN_WIND = 0.10f;
        const float MIN_STD = 1.0e-6f;
        const float MIN_SPEED2 = 1.0e-18f;
        const float PI_F = 3.14159265358979323846f;
        const float DEG2RAD = PI_F / 180.0f;
        const float HALF_PI = 0.5f * PI_F;

        uint col = thread_position_in_grid.x;
        uint ncols = uint(ncols_arr[0]);
        if (col >= ncols) return;
        {ncell_decl}

        float pmea = orog_in[0 * ncols + col];
        float pstd = orog_in[1 * ncols + col];
        float psig = orog_in[2 * ncols + col];
        float pgam = orog_in[3 * ncols + col];
        float pthe = orog_in[4 * ncols + col];
        float ppic = orog_in[5 * ncols + col];
        float pval = orog_in[6 * ncols + col];

        float dt = params_f[0];
        float min_peak_diff = params_f[1];
        float min_std_thr = params_f[2];
        float gkdrag = params_f[3];
        float gkwake = params_f[4];
        float rd = params_f[5];
        float cpd = params_f[6];
        float grav = params_f[7];
        float inv_grav = 1.0f / grav;
        float inv_cpd = 1.0f / cpd;
        float inv_dt = 1.0f / dt;

        if (!(((ppic - pmea) > min_peak_diff) && (pstd > min_std_thr))) {{
            for (int k = 0; k < NLEV; ++k) {{
                uint ck = uint(k) * ncols + col;
                {zero_store}
            }}
            return;
        }}

        uint n_ws = uint(NLEVP1) * ncols;
        #define WS(slot, h) ws[uint(slot) * n_ws + uint(h) * ncols + col]

        // 1. Locate kknu and kknu2.
        float th1 = ppic - pval;
        float th2 = ppic - pmea;
        int kknu = NLEV - 1;
        int kknu2 = NLEV - 1;
        bool any1 = false, any2 = false;
        bool ab1_ilev = false, ab2_ilev = false;
        for (int k = 0; k < NLEV; ++k) {{
            float h_ag = h_full[uint(k) * ncols + col] - pmea;
            if (h_ag > th1) {{
                kknu = k;
                any1 = true;
                if (k == ILEVH_IDX) ab1_ilev = true;
            }}
            if (h_ag > th2) {{
                kknu2 = k;
                any2 = true;
                if (k == ILEVH_IDX) ab2_ilev = true;
            }}
        }}
        if (!any1) kknu = NLEV - 1;
        if (!ab1_ilev) kknu = ILEVH_IDX;
        kknu = min(kknu, NKTOPG_M1);

        if (!any2) kknu2 = NLEV - 1;
        if (!ab2_ilev) kknu2 = ILEVH_IDX;
        kknu2 = min(kknu2, NKTOPG_M1);

        // 2. Half-level density & stability + low-level mass-weighted averages.
        WS(0, 0) = 0.0f;
        WS(1, 0) = 0.0f;
        for (int h = 1; h < NLEV; ++h) {{
            uint ch = uint(h) * ncols + col;
            uint chm1 = uint(h - 1) * ncols + col;
            float zdp_h = p_full[ch] - p_full[chm1];
            float t_h = temp_in[ch];
            float t_hm1 = temp_in[chm1];
            float t_sum = t_h + t_hm1;
            float rho_h = 2.0f * p_half[ch] / (rd * t_sum);
            float stab_h = (2.0f * grav * grav / (cpd * t_sum))
                * (1.0f - cpd * rho_h * (t_h - t_hm1) / zdp_h);
            WS(0, h) = rho_h;
            WS(1, h) = max(stab_h, MIN_BV);
        }}

        int low_start = max(kknu2, ILEVH_IDX);
        float zmair = 0.0f, sum_u = 0.0f, sum_v = 0.0f, sum_stab = 0.0f, sum_rho = 0.0f;
        for (int k = low_start; k < NLEV; ++k) {{
            uint ck = uint(k) * ncols + col;
            float pm_k = (p_half[uint(k + 1) * ncols + col] - p_half[ck]) * inv_grav;
            zmair += pm_k;
            sum_u += u_in[ck] * pm_k;
            sum_v += v_in[ck] * pm_k;
            sum_stab += WS(1, k) * pm_k;
            sum_rho += WS(0, k) * pm_k;
        }}
        float inv_zmair = 1.0f / zmair;
        float pulow = sum_u * inv_zmair;
        float pvlow = sum_v * inv_zmair;
        float pstab_sfc = sum_stab * inv_zmair;
        float prho_sfc = sum_rho * inv_zmair;
        WS(0, NLEV) = prho_sfc;
        WS(1, NLEV) = pstab_sfc;

        float znorm = sqrt(max(pulow * pulow + pvlow * pvlow, MIN_WIND * MIN_WIND));
        float pvph_sfc = znorm;

        // 3. Anisotropy, wave-stress orientation, projected half-level wind & Ri.
        float pgam_safe = max(pgam, MIN_ANISO);
        float zu = ((pulow > -MIN_WIND) && (pulow < MIN_WIND)) ? (pulow + 2.0f * MIN_WIND) : pulow;
        float psi_sfc = pthe * DEG2RAD - atan(pvlow / zu);
        float zb = 1.0f - 0.18f * pgam_safe - 0.04f * pgam_safe * pgam_safe;
        float zc = 0.48f * pgam_safe + 0.30f * pgam_safe * pgam_safe;
        float sin_ps = sin(psi_sfc);
        float cos_ps = cos(psi_sfc);
        float pd1 = zb - (zb - zc) * sin_ps * sin_ps;
        float pd2 = (zb - zc) * sin_ps * cos_ps;
        float pdmod = sqrt(max(pd1 * pd1 + pd2 * pd2, 1.0e-30f));
        float inv_znpd = 1.0f / (znorm * pdmod);

        float u0 = u_in[col];
        float v0 = v_in[col];
        float zvpf_prev = ((pulow * u0 + pvlow * v0) * pd1 + (-pvlow * u0 + pulow * v0) * pd2) * inv_znpd;
        WS(2, 0) = 0.0f;
        WS(3, 0) = 0.0f;
        int kcrit_idx = 0;

        for (int h = 1; h < NLEV; ++h) {{
            uint ch = uint(h) * ncols + col;
            uint chm1 = uint(h - 1) * ncols + col;
            float uh = u_in[ch];
            float vh = v_in[ch];
            float zvpf_h = ((pulow * uh + pvlow * vh) * pd1 + (-pvlow * uh + pulow * vh) * pd2) * inv_znpd;
            float ph_m1 = p_full[chm1];
            float ph_cur = p_full[ch];
            float paph_h = p_half[ch];
            float zdp_h = ph_cur - ph_m1;
            float pvph_raw = ((paph_h - ph_m1) * zvpf_h + (ph_cur - paph_h) * zvpf_prev) / zdp_h;
            if ((h < NLEV - 1) && (pvph_raw < MIN_WIND)) {{
                kcrit_idx = h;
            }}
            WS(2, h) = max(pvph_raw, MIN_WIND);
            float zdwind = max(fabs(zvpf_h - zvpf_prev), MIN_WIND);
            float r_term = zdp_h / (grav * WS(0, h) * zdwind);
            WS(3, h) = max(WS(1, h) * r_term * r_term, CRIT_RI);
            zvpf_prev = zvpf_h;
        }}
        WS(2, NLEV) = pvph_sfc;
        WS(3, NLEV) = 9999.0f;

        // 4. kkenvh (forward 1..NLEV-2) & kkcrith (reverse NLEV-2..1).
        float pnu_cur = 0.0f;
        int kkenvh = NLEV - 1;
        float inv_znorm = 1.0f / znorm;
        for (int k = 1; k < NLEV - 1; ++k) {{
            uint ck = uint(k) * ncols + col;
            float pm_k = (p_half[uint(k + 1) * ncols + col] - p_half[ck]) * inv_grav;
            float zwd = (pulow * u_in[ck] + pvlow * v_in[ck]) * inv_znorm;
            float zwind = sqrt(max(zwd * zwd, MIN_WIND * MIN_WIND));
            float zstabm = sqrt(max(WS(1, k), MIN_BV));
            float zstabp = sqrt(max(WS(1, k + 1), MIN_BV));
            float inc_raw = pm_k * 0.5f * (zstabp / WS(0, k + 1) + zstabm / WS(0, k)) / zwind;
            WS(5, k) = inc_raw;
            if (k >= kknu) {{
                float pnu_next = pnu_cur + inc_raw;
                if ((pnu_cur <= CRIT_FROUDE) && (pnu_next > CRIT_FROUDE) && (kkenvh == NLEV - 1)) {{
                    kkenvh = k;
                }}
                pnu_cur = pnu_next;
            }}
        }}

        float znup_cur = 0.0f;
        int kkcrith = NLEV - 1;
        for (int k = NLEV - 2; k >= 1; --k) {{
            float znup_next = znup_cur + WS(5, k);
            if ((znup_cur <= HALF_PI) && (znup_next > HALF_PI) && (kkcrith == NLEV - 1)) {{
                kkcrith = k;
            }}
            znup_cur = znup_next;
        }}
        kkcrith = max(min(kkcrith, kknu), 2 * ILEVH_IDX + 1);
        if (kcrit_idx >= kkcrith) {{
            kcrit_idx = 0;
        }}

        // 5. Surface stress & vertical profile + saturation sweep.
        float pstab_sfc_safe = max(pstab_sfc, MIN_BV);
        float sqrt_stab_sfc = sqrt(pstab_sfc_safe);
        float zeff_full = ppic - pval;
        float zeff = (kkenvh < NLEV - 1)
            ? min(CRIT_FROUDE * pvph_sfc / sqrt_stab_sfc, zeff_full)
            : zeff_full;
        float zoro = psig * pdmod / (4.0f * safe_denom_f32(pstd, MIN_STD));
        float zoro_safe = safe_denom_f32(zoro, MIN_ANISO);
        float ptau0 = gkdrag * prho_sfc * zoro * pvph_sfc * sqrt_stab_sfc * zeff * zeff;

        float paph_sfc = p_half[uint(NLEV) * ncols + col];
        float paph_kc = p_half[uint(kkcrith) * ncols + col];
        float zdelpt = safe_denom_f32(paph_kc - paph_sfc, 1.0f);

        WS(4, 0) = 0.0f;
        float ptau_hp1 = ptau0;
        for (int h = NLEV; h >= 1; --h) {{
            float ptau_init_h = (h > kkcrith)
                ? (ptau0 + (p_half[uint(h) * ncols + col] - paph_sfc) / zdelpt * (TRAPPED_FRAC * ptau0 - ptau0))
                : (TRAPPED_FRAC * ptau0);
            float ptau_final_h = ptau_init_h;
            if (h < kkcrith) {{
                if ((ptau_hp1 < MIN_ANISO) || (h <= kcrit_idx)) {{
                    ptau_final_h = 0.0f;
                }} else {{
                    float prho_h = WS(0, h);
                    float pstab_h = WS(1, h);
                    float pvph_h = WS(2, h);
                    float pri_h = WS(3, h);
                    float stab_safe = max(pstab_h, MIN_BV);
                    float znorm_h = prho_h * sqrt(stab_safe) * pvph_h;
                    float zdz2 = ptau_init_h / max(znorm_h, MIN_BV) / zoro_safe;
                    float zsqr = sqrt(max(pri_h, 1.0e-30f));
                    float zalfa = sqrt(max(pstab_h * zdz2, 0.0f)) / safe_denom_f32(pvph_h, MIN_WIND);
                    float denom_riw = 1.0f + zalfa * zsqr;
                    float zriw = pri_h * (1.0f - zalfa) / (denom_riw * denom_riw);
                    float ptau_uncapped = ptau_init_h;
                    if (zriw < CRIT_RI) {{
                        float inv_rc = 1.0f / CRIT_RI;
                        float zdel = 4.0f / zsqr * inv_rc + inv_rc * inv_rc + 4.0f * inv_rc;
                        float zb_s = inv_rc + 2.0f / zsqr;
                        float zalpha = 0.5f * (-zb_s + sqrt(max(zdel, 0.0f)));
                        float zdz2n = (pvph_h * zalpha) * (pvph_h * zalpha) / stab_safe;
                        ptau_uncapped = znorm_h * zdz2n * zoro;
                    }}
                    ptau_final_h = min(ptau_uncapped, ptau_hp1);
                }}
            }}
            WS(4, h) = ptau_final_h;
            ptau_hp1 = ptau_final_h;
        }}

        float ztau_kc = WS(4, kkcrith);
        float ztau_sfc = WS(4, NLEV);
        float inv_dp_kc = 1.0f / safe_denom_f32(paph_kc - paph_sfc, 1.0f);
        for (int h = kkcrith + 1; h < NLEV; ++h) {{
            WS(4, h) = ztau_sfc + (p_half[uint(h) * ncols + col] - paph_sfc) * inv_dp_kc * (ztau_kc - ztau_sfc);
        }}
        if (NTOP_M1 > 0) {{
            float ztau_top = WS(4, NTOP_M1);
            for (int h = 0; h < NTOP_M1; ++h) {{
                WS(4, h) = ztau_top;
            }}
        }}

        // 6. Wave-drag + blocked-flow drag + energy-conserving cap.
        int kkenvh_safe = max(kkenvh, 1);
        float hg_kks = h_full[uint(kkenvh_safe) * ncols + col] - pmea;
        float hg_kksm1 = h_full[uint(kkenvh_safe - 1) * ncols + col] - pmea;
        float hg_bot = h_full[uint(NLEV - 1) * ncols + col] - pmea;
        float inv_dep_denom = 1.0f / safe_denom_f32(hg_kks - hg_bot, 1.0f);

        float pvph_sfc_safe = safe_denom_f32(pvph_sfc, MIN_WIND);
        float pdmod_safe = safe_denom_f32(pdmod, MIN_ANISO);
        float proj_u = (pulow * pd1 - pvlow * pd2) / pdmod_safe;
        float proj_v = (pvlow * pd1 + pulow * pd2) / pdmod_safe;
        float zconb = 2.0f * dt * gkwake * psig / (4.0f * safe_denom_f32(pstd, MIN_STD));
        bool use_wave = (gkdrag != 0.0f);
        bool has_wake = (gkwake != 0.0f);

        for (int k = 0; k < NLEV; ++k) {{
            uint ck = uint(k) * ncols + col;
            float uk = u_in[ck];
            float vk = v_in[ck];
            float pm_k = (p_half[uint(k + 1) * ncols + col] - p_half[ck]) * inv_grav;

            float zdudt = 0.0f;
            float zdvdt = 0.0f;
            if (has_wake && (k > kkenvh)) {{
                float pzdep = ((k >= kkenvh) && (kkenvh != NLEV - 1) && (k >= ILEVH_IDX))
                    ? ((hg_kksm1 - (h_full[ck] - pmea)) * inv_dep_denom)
                    : 0.0f;
                float zu_k = ((uk > -MIN_WIND) && (uk < MIN_WIND)) ? (uk + 2.0f * MIN_WIND) : uk;
                float ppsi_k = pthe * DEG2RAD - atan(vk / zu_k);
                float cp = cos(ppsi_k);
                float sp = sin(ppsi_k);
                float cp2 = cp * cp;
                float sp2 = sp * sp;
                float zzd1 = zb * cp2 + zc * sp2;
                float ratio = (cp2 + pgam_safe * sp2) / (pgam_safe * cp2 + sp2);
                float zabsv = 0.5f * sqrt(max(uk * uk + vk * vk, 1.0e-30f));
                float zbet = max(0.0f, 2.0f - 1.0f / ratio) * zconb * pzdep * zzd1 * zabsv;
                float b_fac = -inv_dt * zbet / (1.0f + zbet);
                zdudt = uk * b_fac;
                zdvdt = vk * b_fac;
            }} else if (use_wave) {{
                float ztemp = -(WS(4, k + 1) - WS(4, k)) / (pvph_sfc_safe * pm_k);
                float du_w = proj_u * ztemp;
                float dv_w = proj_v * ztemp;
                float zforc = sqrt(max(du_w * du_w + dv_w * dv_w, 1.0e-30f));
                float ztend = sqrt(max(uk * uk + vk * vk, 1.0e-30f)) * inv_dt;
                float fac = (zforc >= 0.25f * ztend)
                    ? (0.25f * ztend / max(zforc, 1.0e-30f))
                    : 1.0f;
                zdudt = du_w * fac;
                zdvdt = dv_w * fac;
            }}

            float zdu = dt * zdudt;
            float zdv = dt * zdvdt;
            float gain = 0.5f * (zdu * (2.0f * uk + zdu) + zdv * (2.0f * vk + zdv));
            float gain_pos = max(gain, 0.0f);
            float speed2_old = uk * uk + vk * vk;
            float zred = sqrt(max(
                speed2_old / max(speed2_old + 2.0f * gain_pos, MIN_SPEED2),
                1.0e-30f
            ));
            float corr = (zred - 1.0f) * inv_dt;
            {fin_store}
        }}
        #undef WS
    """
    in_names = [
        "ncols_arr",
        "params_f",
        "p_full",
        "p_half",
        "h_full",
        "temp_in",
        "u_in",
        "v_in",
        "orog_in",
    ] + (["prev_du", "prev_dv", "prev_dt"] if (pack_d3 and has_prev) else [])
    out_names = ["d3_out", "ws"] if pack_d3 else ["du_out", "dv_out", "dt_out", "ws"]
    kern = mx.fast.metal_kernel(
        name=f"lott_miller_sso_l{nlev}_k{nktopg}_t{ntop}_d{int(pack_d3)}_p{int(has_prev)}",
        input_names=in_names,
        output_names=out_names,
        header=_SSO_HEADER,
        source=src,
    )
    _SSO_KERNEL_CACHE[key] = kern
    return kern


def _get_sso_prep_jit():
    fn = _SSO_PREP_CACHE.get(0)
    if fn is not None:
        return fn

    @jax.jit
    def _prep(
        dt,
        params,
        orog,
        orostd,
        orosig,
        orogam,
        orothe,
        oropic,
        oroval,
    ):
        params_f = jnp.stack(
            [
                jnp.asarray(dt, dtype=jnp.float32),
                jnp.asarray(params.min_peak_minus_mean_elevation, dtype=jnp.float32),
                jnp.asarray(params.min_orog_std, dtype=jnp.float32),
                jnp.asarray(params.wave_drag_coeff, dtype=jnp.float32),
                jnp.asarray(params.blocked_flow_drag_coeff, dtype=jnp.float32),
                jnp.asarray(_c.rd, dtype=jnp.float32),
                jnp.asarray(_c.cpd, dtype=jnp.float32),
                jnp.asarray(_c.grav, dtype=jnp.float32),
            ],
            axis=0,
        )
        orog_stack = jnp.stack(
            [
                orog.reshape(-1),
                orostd.reshape(-1),
                orosig.reshape(-1),
                orogam.reshape(-1),
                orothe.reshape(-1),
                oropic.reshape(-1),
                oroval.reshape(-1),
            ],
            axis=0,
        ).astype(jnp.float32)
        return params_f, orog_stack

    _SSO_PREP_CACHE[0] = _prep
    return _prep


def _get_sso_add_jit():
    fn = _SSO_POST_CACHE.get(0)
    if fn is not None:
        return fn

    @jax.jit
    def _add(acc_u, acc_v, acc_t, du, dv, dt_temp):
        return acc_u + du, acc_v + dv, acc_t + dt_temp

    _SSO_POST_CACHE[0] = _add
    return _add


def _get_sso_add3_jit():
    fn = _SSO_POST_CACHE.get(1)
    if fn is not None:
        return fn

    @jax.jit
    def _add3(acc_u, acc_v, acc_t, d3):
        return acc_u + d3[0], acc_v + d3[1], acc_t + d3[2]

    _SSO_POST_CACHE[1] = _add3
    return _add3


_SSO_OROG_CACHE: dict[tuple[int, ...], tuple[Any, Any]] = {}


def _as_f32_mx(x: Any):
    if isinstance(x, mx.array):
        return x if x.dtype == mx.float32 else x.astype(mx.float32)
    arr = np.array(x, copy=False)
    if arr.flags.c_contiguous and arr.dtype == np.float32:
        return mx.from_dlpack(arr)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    return mx.array(arr)


def _get_orog_mx(terrain: Any, ncols: int):
    leaves = (
        terrain.orog,
        terrain.orostd,
        terrain.orosig,
        terrain.orogam,
        terrain.orothe,
        terrain.oropic,
        terrain.oroval,
    )
    sig = tuple(id(x) for x in leaves) + (ncols,)
    cached = _SSO_OROG_CACHE.get(sig)
    if cached is not None and cached[0] == leaves:
        return cached[1]
    rows = [
        np.array(x, copy=False).reshape(ncols).astype(np.float32, copy=False)
        for x in leaves
    ]
    orog_mx = mx.array(np.stack(rows, axis=0))
    mx.eval(orog_mx)
    if len(_SSO_OROG_CACHE) >= 8:
        _SSO_OROG_CACHE.clear()
    _SSO_OROG_CACHE[sig] = (leaves, orog_mx)
    return orog_mx


def _scalar_float(x: Any) -> float:
    if isinstance(x, (bool, int, float, np.number, np.bool_)):
        return float(x)
    return float(np.asarray(x))


_SSO_PARAMS_MX_CACHE: dict[tuple[Any, ...], tuple[tuple[Any, ...], Any]] = {}


def _get_sso_params_mx(dt_f: float, params: Any):
    dt_val = float(dt_f)
    raw_refs = (
        params.min_peak_minus_mean_elevation,
        params.min_orog_std,
        params.wave_drag_coeff,
        params.blocked_flow_drag_coeff,
        _c.physical_constants,
    )
    key = (dt_val, *(id(v) for v in raw_refs))
    cached = _SSO_PARAMS_MX_CACHE.get(key)
    if cached is not None and all(a is b for a, b in zip(cached[0], raw_refs)):
        return cached[1]
    arr_mx = mx.array(
        [
            dt_val,
            _scalar_float(params.min_peak_minus_mean_elevation),
            _scalar_float(params.min_orog_std),
            _scalar_float(params.wave_drag_coeff),
            _scalar_float(params.blocked_flow_drag_coeff),
            float(_c.rd),
            float(_c.cpd),
            float(_c.grav),
        ],
        dtype=mx.float32,
    )
    mx.eval(arr_mx)
    if len(_SSO_PARAMS_MX_CACHE) >= 8:
        _SSO_PARAMS_MX_CACHE.clear()
    _SSO_PARAMS_MX_CACHE[key] = (raw_refs, arr_mx)
    return arr_mx


def run_sso_mlx(
    *,
    dt_f: float,
    p_full_mx: Any,
    p_half_mx: Any,
    h_full_mx: Any,
    temp_mx: Any,
    u_mx: Any,
    v_mx: Any,
    terrain: Any,
    params: Any,
    nktopg: int,
    ntop: int = 1,
    prev_d3_mx: tuple[Any, Any, Any] | None = None,
    return_d3: bool = False,
) -> Any:
    """Launch Lott-Miller SSO Metal kernel on MLX-resident arrays (no mid-step eval)."""
    nlev, ncols = (int(d) for d in temp_mx.shape)
    ncols_mx = mx.array([ncols], dtype=mx.int32)
    params_mx = _get_sso_params_mx(dt_f, params)
    orog_mx = _get_orog_mx(terrain, ncols)
    has_prev = prev_d3_mx is not None
    kern = _get_sso_kernel(
        nlev, int(nktopg), int(ntop), pack_d3=return_d3, has_prev=has_prev
    )
    gx = ((ncols + 63) // 64) * 64
    inputs = [
        ncols_mx,
        params_mx,
        _as_f32_mx(p_full_mx),
        _as_f32_mx(p_half_mx),
        _as_f32_mx(h_full_mx),
        _as_f32_mx(temp_mx),
        _as_f32_mx(u_mx),
        _as_f32_mx(v_mx),
        orog_mx,
    ]
    if return_d3:
        if has_prev:
            assert prev_d3_mx is not None
            inputs.extend([prev_d3_mx[0], prev_d3_mx[1], prev_d3_mx[2]])
        d3_mx, _ = kern(
            inputs=inputs,
            grid=(gx, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(3, nlev, ncols), (6, nlev + 1, ncols)],
            output_dtypes=[mx.float32, mx.float32],
        )
        return d3_mx
    du_mx, dv_mx, dt_mx, _ = kern(
        inputs=inputs,
        grid=(gx, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[
            (nlev, ncols),
            (nlev, ncols),
            (nlev, ncols),
            (6, nlev + 1, ncols),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
    )
    return du_mx, dv_mx, dt_mx


def run_sso_metal_arrays(
    *,
    dt: Any,
    pressure_full: jax.Array,
    pressure_half: jax.Array,
    height_full: jax.Array,
    temperature: jax.Array,
    u_wind: jax.Array,
    v_wind: jax.Array,
    terrain: Any,
    params: Any,
    nktopg: int,
    ntop: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run Lott-Miller SSO drag on `(nlev, ncols)` float32 arrays."""
    du_mx, dv_mx, dt_mx = run_sso_mlx(
        dt_f=_scalar_float(dt),
        p_full_mx=_as_f32_mx(pressure_full),
        p_half_mx=_as_f32_mx(pressure_half),
        h_full_mx=_as_f32_mx(height_full),
        temp_mx=_as_f32_mx(temperature),
        u_mx=_as_f32_mx(u_wind),
        v_mx=_as_f32_mx(v_wind),
        terrain=terrain,
        params=params,
        nktopg=nktopg,
        ntop=ntop,
    )
    mx.eval(du_mx, dv_mx, dt_mx)
    return (
        jax.device_put(np.array(du_mx, copy=False)),
        jax.device_put(np.array(dv_mx, copy=False)),
        jax.device_put(np.array(dt_mx, copy=False)),
    )
