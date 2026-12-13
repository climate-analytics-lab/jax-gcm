"""Coalesced Apple Silicon Metal kernel for convective tracer transport.

Fuses the upward plume ascent scan (`ascend`), top-down precipitation
re-evaporation scan (`release_scavenged`), downward downdraft scan (`descend`),
and compensating environmental subsidence into a single coalesced Metal kernel
(`1` thread per `(tracer, column)`, contiguous along `column`) with zero 3-D
`moveaxis` transposes and zero thread-local stack spills.

Used only for concrete (non-traced) forward execution on `mps`; `@jax.jit`,
`jax.grad`, and non-Metal backends use pure JAX in `tracer_transport.py`.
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

_KERNEL_CACHE: dict[Any, Any] = {}
MAX_NLEV = 128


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


def _get_conv_tracer_kernel(nlev: int):
    kern = _KERNEL_CACHE.get(nlev)
    if kern is not None:
        return kern

    src = f"""
        const int NLEV = {nlev};
        const float MF_FLOOR = 1.0e-10f;

        uint tid = thread_position_in_grid.x;
        uint tx = thread_position_in_threadgroup.x;
        threadgroup float sh_rem[NLEV * 32];

        uint k_tot = uint(meta_i[0]);
        uint ncols = uint(meta_i[1]);
        int has_evap = meta_i[2];
        uint total_threads = k_tot * ncols;
        if (tid >= total_threads) return;

        uint k_tr = tid / ncols;
        uint col = tid % ncols;
        uint q_base = k_tr * uint(NLEV) * ncols + col;

        if (col_active[col] == 0) {{
            for (int lev = 0; lev < NLEV; ++lev) {{
                dq_out[q_base + uint(lev) * ncols] = 0.0f;
            }}
            scav_out[k_tr * ncols + col] = 0.0f;
            return;
        }}

        uint ncell = uint(NLEV) * ncols;
        float w_k = w_csr[k_tr];

        float act_b = 0.0f;
        float inact_b = 0.0f;
        float fresh_b = q[q_base + uint(NLEV - 1) * ncols];

        for (int lev = NLEV - 1; lev >= 0; --lev) {{
            #pragma clang fp contract(off)
            uint c_idx = uint(lev) * ncols + col;
            uint q_idx = q_base + uint(lev) * ncols;
            float m_k = ledger[0 * ncell + c_idx];
            float m_below_k = ledger[1 * ncell + c_idx];
            float e_k = ledger[2 * ncell + c_idx];
            float d_k = ledger[3 * ncell + c_idx];
            float frac_k = ledger[8 * ncell + c_idx];
            int is_cloudy = cloudy[c_idx];
            float q_k = q[q_idx];

            float d_in = min(d_k, m_below_k);
            float d_env = d_k - d_in;
            float x_b = act_b + inact_b + fresh_b;
            dq_out[q_idx] = d_in * x_b + d_env * q_k;

            bool live = (m_k > MF_FLOOR);
            float denom_up = max(m_k, MF_FLOOR);
            float keep = precise::divide(m_below_k - d_in, denom_up);
            float ent = precise::divide(e_k - d_env, denom_up);

            float act = live ? (keep * act_b) : 0.0f;
            float inact = live ? (keep * inact_b) : 0.0f;
            float fresh = live ? (keep * fresh_b + ent * q_k) : q_k;

            if (is_cloudy != 0) {{
                act += w_k * fresh;
                inact += (1.0f - w_k) * fresh;
                fresh = 0.0f;
            }}
            float removed_c = live ? (frac_k * max(act, 0.0f)) : 0.0f;
            act -= removed_c;
            sh_rem[lev * 32 + int(tx)] = m_k * removed_c;

            act_b = act;
            inact_b = inact;
            fresh_b = fresh;
        }}

        float q_dn_above = q[q_base];
        float scav_run = 0.0f;
        float q_prev = q_dn_above;

        for (int lev = 0; lev < NLEV; ++lev) {{
            #pragma clang fp contract(off)
            uint c_idx = uint(lev) * ncols + col;
            uint q_idx = q_base + uint(lev) * ncols;
            float q_k = q[q_idx];
            float q_next = (lev + 1 < NLEV)
                ? q[q_base + uint(lev + 1) * ncols]
                : q_k;

            float m_k = ledger[0 * ncell + c_idx];
            float m_below_k = ledger[1 * ncell + c_idx];
            float e_up_k = ledger[2 * ncell + c_idx];
            float md_in_k = ledger[4 * ncell + c_idx];
            float md_out_k = ledger[5 * ncell + c_idx];
            float e_dn_k = ledger[6 * ncell + c_idx];
            float d_dn_k = ledger[7 * ncell + c_idx];
            float evap_k = ledger[9 * ncell + c_idx];
            float dm_k = dm[c_idx];

            float released_k = 0.0f;
            scav_run += sh_rem[lev * 32 + int(tx)];
            if (has_evap != 0) {{
                released_k = evap_k * scav_run;
                scav_run -= released_k;
            }}

            float d_in = min(d_dn_k, md_in_k);
            float d_env = d_dn_k - d_in;
            float det_dn_k = d_in * q_dn_above + d_env * q_k;
            bool live_dn = (md_out_k > MF_FLOOR);
            float denom_dn = max(md_out_k, MF_FLOOR);
            q_dn_above = live_dn
                ? (precise::divide(md_in_k - d_in, denom_dn) * q_dn_above
                   + precise::divide(e_dn_k - d_env, denom_dn) * q_k)
                : q_k;

            float det_up_k = dq_out[q_idx];
            float num = det_up_k
                - e_up_k * q_k
                + m_k * q_prev
                - m_below_k * q_k
                + det_dn_k
                - e_dn_k * q_k
                + md_out_k * q_next
                - md_in_k * q_k
                + released_k;
            dq_out[q_idx] = num / dm_k;
            q_prev = q_k;
        }}
        scav_out[k_tr * ncols + col] = scav_run;
    """
    kern = mx.fast.metal_kernel(
        name=f"conv_tracer_v3_l{nlev}",
        input_names=["meta_i", "q", "ledger", "dm", "cloudy", "col_active", "w_csr"],
        output_names=["dq_out", "scav_out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
    )
    _KERNEL_CACHE[nlev] = kern
    return kern


def build_conv_ledger_mlx(
    raw_conv_mx: Any,
    rho_mx: Any,
    dz_mx: Any,
    *,
    dt_f: float,
    tscale_f: float,
    has_csr: bool,
) -> tuple[Any, Any, Any, Any]:
    """Build ``(ledger_mx, dm_mx, cloudy_mx, col_active_mx)`` per column in Metal."""
    _, nlev, ncols = raw_conv_mx.shape
    key = ("ledger_v1", int(nlev), bool(has_csr))
    kern = _KERNEL_CACHE.get(key)
    if kern is None:
        src = f"""
            const int NLEV = {int(nlev)};
            const int HAS_CSR = {1 if has_csr else 0};
            const float MF_FLOOR = 1.0e-10f;
            const float COND_MIN = 1.0e-10f;

            uint col = thread_position_in_grid.x;
            uint ncols = uint(meta_i[0]);
            if (col >= ncols) return;
            uint ncell = uint(NLEV) * ncols;
            float dt = params_f[0];
            float tscale = params_f[1];

            float max_courant = 0.0f;
            for (int lev = 0; lev < NLEV; ++lev) {{
                uint c = uint(lev) * ncols + col;
                float dm_k = rho_in[c] * dz_in[c];
                dm_out[c] = dm_k;

                float mfu_k = (lev == 0) ? 0.0f : max(tscale * raw_conv[0u * ncell + c], 0.0f);
                float mfu_bel = (lev + 1 < NLEV)
                    ? max(tscale * raw_conv[0u * ncell + uint(lev + 1) * ncols + col], 0.0f)
                    : 0.0f;
                float ent_raw = max(tscale * raw_conv[1u * ncell + c], 0.0f);
                float delta_u = mfu_k - mfu_bel;
                float det_u = max(ent_raw - delta_u, 0.0f);
                float ent_u = det_u + delta_u;

                float md_in_k = max(-tscale * raw_conv[2u * ncell + c], 0.0f);
                float md_out_k = (lev + 1 < NLEV)
                    ? max(-tscale * raw_conv[2u * ncell + uint(lev + 1) * ncols + col], 0.0f)
                    : 0.0f;
                float edn_raw = max(tscale * raw_conv[3u * ncell + c], 0.0f);
                float delta_d = md_out_k - md_in_k;
                float det_d = max(edn_raw - delta_d, 0.0f);
                float ent_d = det_d + delta_d;

                float cour_k = (ent_u + mfu_bel + ent_d + md_in_k) * dt / dm_k;
                max_courant = max(max_courant, cour_k);
            }}

            float c_scale = min(1.0f, 1.0f / max(max_courant, 1.0f));
            int any_active = 0;

            for (int lev = 0; lev < NLEV; ++lev) {{
                uint c = uint(lev) * ncols + col;
                float mfu_k = ((lev == 0) ? 0.0f : max(tscale * raw_conv[0u * ncell + c], 0.0f)) * c_scale;
                float mfu_bel = ((lev + 1 < NLEV)
                    ? max(tscale * raw_conv[0u * ncell + uint(lev + 1) * ncols + col], 0.0f)
                    : 0.0f) * c_scale;
                float ent_raw = max(tscale * raw_conv[1u * ncell + c], 0.0f) * c_scale;
                float delta_u = mfu_k - mfu_bel;
                float det_u = max(ent_raw - delta_u, 0.0f);
                float ent_u = det_u + delta_u;

                float md_in_k = max(-tscale * raw_conv[2u * ncell + c], 0.0f) * c_scale;
                float md_out_k = ((lev + 1 < NLEV)
                    ? max(-tscale * raw_conv[2u * ncell + uint(lev + 1) * ncols + col], 0.0f)
                    : 0.0f) * c_scale;
                float edn_raw = max(tscale * raw_conv[3u * ncell + c], 0.0f) * c_scale;
                float delta_d = md_out_k - md_in_k;
                float det_d = max(edn_raw - delta_d, 0.0f);
                float ent_d = det_d + delta_d;

                if (mfu_k > 0.0f || ent_u > 0.0f || md_in_k > 0.0f || ent_d > 0.0f) {{
                    any_active = 1;
                }}

                bool live_up = (mfu_k > MF_FLOOR);
                float base_frac = 0.0f;
                float evap_f = 0.0f;
                int cld = 0;
                if (HAS_CSR != 0) {{
                    if (live_up) {{
                        base_frac = clamp(raw_conv[4u * ncell + c], 0.0f, 1.0f);
                        if (raw_conv[5u * ncell + c] > COND_MIN) cld = 1;
                    }}
                    evap_f = clamp(raw_conv[6u * ncell + c], 0.0f, 1.0f);
                }}

                ledger_out[0u * ncell + c] = mfu_k;
                ledger_out[1u * ncell + c] = mfu_bel;
                ledger_out[2u * ncell + c] = ent_u;
                ledger_out[3u * ncell + c] = det_u;
                ledger_out[4u * ncell + c] = md_in_k;
                ledger_out[5u * ncell + c] = md_out_k;
                ledger_out[6u * ncell + c] = ent_d;
                ledger_out[7u * ncell + c] = det_d;
                ledger_out[8u * ncell + c] = base_frac;
                ledger_out[9u * ncell + c] = evap_f;
                cloudy_out[c] = cld;
            }}
            col_active_out[col] = any_active;
        """
        kern = mx.fast.metal_kernel(
            name=f"conv_ledger_l{int(nlev)}_c{int(has_csr)}",
            input_names=["meta_i", "params_f", "raw_conv", "rho_in", "dz_in"],
            output_names=["ledger_out", "dm_out", "cloudy_out", "col_active_out"],
            header="#include <metal_stdlib>\nusing namespace metal;\n",
            source=src,
        )
        _KERNEL_CACHE[key] = kern

    meta_i = mx.array([ncols], dtype=mx.int32)
    params_f = mx.array([float(dt_f), float(tscale_f)], dtype=mx.float32)
    gx = ((ncols + 255) // 256) * 256
    ledger_mx, dm_mx, cloudy_mx, col_act_mx = kern(
        inputs=[meta_i, params_f, raw_conv_mx, rho_mx, dz_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (10, nlev, ncols),
            (nlev, ncols),
            (nlev, ncols),
            (ncols,),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.int32, mx.int32],
    )
    return ledger_mx, dm_mx, cloudy_mx, col_act_mx


def run_conv_tracer_from_mx(
    q_mx: Any,
    ledger_mx: Any,
    dm_mx: Any,
    cloudy_mx: Any,
    col_act_mx: Any,
    w_mx: Any,
    has_evap: bool,
) -> tuple[Any, Any]:
    """Run fused convective tracer transport on already-MLX-resident buffers."""
    k_tot, nlev, ncols = q_mx.shape
    meta_i = mx.array([k_tot, ncols, 1 if has_evap else 0], dtype=mx.int32)
    kern = _get_conv_tracer_kernel(int(nlev))
    total_threads = k_tot * ncols
    gx = ((total_threads + 31) // 32) * 32
    dq_mx, scav_mx = kern(
        inputs=[meta_i, q_mx, ledger_mx, dm_mx, cloudy_mx, col_act_mx, w_mx],
        grid=(gx, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(k_tot, nlev, ncols), (k_tot, ncols)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return dq_mx, scav_mx


def run_conv_tracer_mlx(
    q_mx: Any,
    ledger: jax.Array,
    dm: jax.Array,
    cloudy_i32: jax.Array,
    col_active_i32: jax.Array,
    w_csr: jax.Array,
    has_evap: bool,
) -> tuple[Any, Any]:
    """Run fused convective tracer transport on an MLX tracer stack ``q_mx``."""
    ledger_mx = mx.array(np.array(ledger, copy=False))
    dm_mx = mx.array(np.array(dm, copy=False))
    cloudy_mx = mx.array(np.array(cloudy_i32, copy=False))
    col_act_mx = mx.array(np.array(col_active_i32, copy=False))
    w_mx = mx.array(np.array(w_csr, copy=False))
    return run_conv_tracer_from_mx(
        q_mx, ledger_mx, dm_mx, cloudy_mx, col_act_mx, w_mx, has_evap
    )


def run_conv_tracer_metal(
    q: jax.Array,
    ledger: jax.Array,
    dm: jax.Array,
    cloudy_i32: jax.Array,
    col_active_i32: jax.Array,
    w_csr: jax.Array,
    has_evap: bool,
) -> tuple[jax.Array, jax.Array]:
    """Run fused convective tracer transport on Metal."""
    q_mx = mx.array(np.asarray(q))
    dq_mx, scav_mx = run_conv_tracer_mlx(
        q_mx, ledger, dm, cloudy_i32, col_active_i32, w_csr, has_evap
    )
    mx.eval(dq_mx, scav_mx)
    return (
        jax.device_put(np.array(dq_mx, copy=False)),
        jax.device_put(np.array(scav_mx, copy=False)),
    )


def _get_fused_vdiff_conv_kernels(
    nlev: int,
    n_tr_all: int,
    idx_tuple: tuple[int, ...],
    has_csr: bool,
    raw_nch: int,
):
    setup_key = ("vdiff_conv_setup_v3", nlev, has_csr, raw_nch)
    setup_kern = _KERNEL_CACHE.get(setup_key)
    if setup_kern is None:
        if raw_nch >= 16:
            c_mfu, c_eu, c_mfd, c_ed = 6, 8, 7, 9
            c_peff, c_evap = 14, 15
            cond_expr = "(raw_conv[12u * ncell + c] + raw_conv[13u * ncell + c])"
        elif raw_nch >= 8:
            c_mfu, c_eu, c_mfd, c_ed = 0, 1, 2, 3
            c_peff, c_evap = 4, 7
            cond_expr = "(raw_conv[5u * ncell + c] + raw_conv[6u * ncell + c])"
        else:
            c_mfu, c_eu, c_mfd, c_ed = 0, 1, 2, 3
            c_peff, c_evap = 4, 6
            cond_expr = "raw_conv[5u * ncell + c]"
        setup_src = f"""
            const int NLEV = {int(nlev)};
            const int HAS_CSR = {1 if has_csr else 0};
            const float MF_FLOOR = 1.0e-10f;
            const float COND_MIN = 1.0e-10f;

            uint col = thread_position_in_grid.x;
            uint tx = thread_position_in_threadgroup.x;
            threadgroup float sh_dm[NLEV * 64];

            uint ncols = uint(meta_i[0]);
            if (col >= ncols) return;
            uint ncell = uint(NLEV) * ncols;
            float dt = params_f[0];
            float diff_scale = params_f[1];
            float tscale = params_f[2];

            float c_prev = 0.0f;
            float rho_curr = rho_in[col];
            float dz_curr = dz_in[col];
            float g_up = 0.0f;
            float max_courant = 0.0f;

            for (int lev = 0; lev < NLEV; ++lev) {{
                uint c = uint(lev) * ncols + col;
                float g_dn = 0.0f;
                float rho_next = 0.0f;
                float dz_next = 0.0f;
                if (lev < (NLEV - 1)) {{
                    uint c_n = uint(lev + 1) * ncols + col;
                    rho_next = rho_in[c_n];
                    dz_next = dz_in[c_n];
                    float kh_k = diff_scale * max(kh_in[c], 0.0f);
                    float rho_int = 0.5f * (rho_curr + rho_next);
                    float dz_int = 0.5f * (dz_curr + dz_next);
                    g_dn = rho_int * kh_k / dz_int;
                }}
                float dm_k = rho_curr * dz_curr;
                sh_dm[lev * 64 + int(tx)] = dm_k;
                float dm_safe = max(dm_k, 1.0e-3f);
                float alpha = dt * g_up / dm_safe;
                float gamma = dt * g_dn / dm_safe;
                float a_k = -alpha;
                float b_k = 1.0f + alpha + gamma;
                float c_k = -gamma;
                float inv_denom = 1.0f / (b_k - a_k * c_prev);
                float c_new = c_k * inv_denom;
                vdiff_lu[0u * ncell + c] = a_k * inv_denom;
                vdiff_lu[1u * ncell + c] = inv_denom;
                vdiff_lu[2u * ncell + c] = c_new;
                c_prev = c_new;
                g_up = g_dn;
                rho_curr = rho_next;
                dz_curr = dz_next;

                float mfu_k = (lev == 0) ? 0.0f : max(tscale * raw_conv[{c_mfu}u * ncell + c], 0.0f);
                float mfu_bel = (lev + 1 < NLEV)
                    ? max(tscale * raw_conv[{c_mfu}u * ncell + uint(lev + 1) * ncols + col], 0.0f)
                    : 0.0f;
                float ent_raw = max(tscale * raw_conv[{c_eu}u * ncell + c], 0.0f);
                float delta_u = mfu_k - mfu_bel;
                float det_u = max(ent_raw - delta_u, 0.0f);
                float ent_u = det_u + delta_u;

                float md_in_k = max(-tscale * raw_conv[{c_mfd}u * ncell + c], 0.0f);
                float md_out_k = (lev + 1 < NLEV)
                    ? max(-tscale * raw_conv[{c_mfd}u * ncell + uint(lev + 1) * ncols + col], 0.0f)
                    : 0.0f;
                float edn_raw = max(tscale * raw_conv[{c_ed}u * ncell + c], 0.0f);
                float delta_d = md_out_k - md_in_k;
                float det_d = max(edn_raw - delta_d, 0.0f);
                float ent_d = det_d + delta_d;

                float cour_k = (ent_u + mfu_bel + ent_d + md_in_k) * dt / dm_k;
                max_courant = max(max_courant, cour_k);
            }}

            float c_scale = min(1.0f, 1.0f / max(max_courant, 1.0f));
            int any_active = 0;

            for (int lev = 0; lev < NLEV; ++lev) {{
                uint c = uint(lev) * ncols + col;
                float mfu_k = ((lev == 0) ? 0.0f : max(tscale * raw_conv[{c_mfu}u * ncell + c], 0.0f)) * c_scale;
                float mfu_bel = ((lev + 1 < NLEV)
                    ? max(tscale * raw_conv[{c_mfu}u * ncell + uint(lev + 1) * ncols + col], 0.0f)
                    : 0.0f) * c_scale;
                float ent_raw = max(tscale * raw_conv[{c_eu}u * ncell + c], 0.0f) * c_scale;
                float delta_u = mfu_k - mfu_bel;
                float det_u = max(ent_raw - delta_u, 0.0f);
                float ent_u = det_u + delta_u;

                float md_in_k = max(-tscale * raw_conv[{c_mfd}u * ncell + c], 0.0f) * c_scale;
                float md_out_k = ((lev + 1 < NLEV)
                    ? max(-tscale * raw_conv[{c_mfd}u * ncell + uint(lev + 1) * ncols + col], 0.0f)
                    : 0.0f) * c_scale;
                float edn_raw = max(tscale * raw_conv[{c_ed}u * ncell + c], 0.0f) * c_scale;
                float delta_d = md_out_k - md_in_k;
                float det_d = max(edn_raw - delta_d, 0.0f);
                float ent_d = det_d + delta_d;

                if (mfu_k > 0.0f || ent_u > 0.0f || md_in_k > 0.0f || ent_d > 0.0f) {{
                    any_active = 1;
                }}

                bool live_up = (mfu_k > MF_FLOOR);
                float d_u_in = min(det_u, mfu_bel);
                float d_u_env = det_u - d_u_in;
                float denom_up = max(mfu_k, MF_FLOOR);
                float keep_u = live_up ? precise::divide(mfu_bel - d_u_in, denom_up) : 0.0f;
                float ent_u_c = live_up ? precise::divide(ent_u - d_u_env, denom_up) : 1.0f;

                bool live_dn = (md_out_k > MF_FLOOR);
                float d_d_in = min(det_d, md_in_k);
                float d_d_env = det_d - d_d_in;
                float denom_dn = max(md_out_k, MF_FLOOR);
                float keep_d = live_dn ? precise::divide(md_in_k - d_d_in, denom_dn) : 0.0f;
                float ent_d_c = live_dn ? precise::divide(ent_d - d_d_env, denom_dn) : 1.0f;

                float base_frac = 0.0f;
                float evap_f = 0.0f;
                uchar cld = 0u;
                if (HAS_CSR != 0) {{
                    if (live_up) {{
                        base_frac = clamp(raw_conv[{c_peff}u * ncell + c], 0.0f, 1.0f);
                        if ({cond_expr} > COND_MIN) cld = 1u;
                    }}
                    evap_f = clamp(raw_conv[{c_evap}u * ncell + c], 0.0f, 1.0f);
                }}

                float dm_k = sh_dm[lev * 64 + int(tx)];
                ledger_out[0u * ncell + c] = mfu_k;
                ledger_out[1u * ncell + c] = d_u_in;
                ledger_out[2u * ncell + c] = d_u_env;
                ledger_out[3u * ncell + c] = keep_u;
                ledger_out[4u * ncell + c] = ent_u_c;
                ledger_out[5u * ncell + c] = base_frac;
                ledger_out[6u * ncell + c] = d_d_in;
                ledger_out[7u * ncell + c] = d_d_env;
                ledger_out[8u * ncell + c] = keep_d;
                ledger_out[9u * ncell + c] = ent_d_c;
                ledger_out[10u * ncell + c] = md_out_k;
                ledger_out[11u * ncell + c] = ent_u + mfu_bel + ent_d + md_in_k;
                ledger_out[12u * ncell + c] = evap_f;
                ledger_out[13u * ncell + c] = precise::divide(1.0f, dm_k);
                cloudy_out[c] = cld;
            }}
            col_active_out[col] = any_active;
        """
        setup_kern = mx.fast.metal_kernel(
            name=f"vdiff_conv_setup_v3_l{int(nlev)}_c{int(has_csr)}_r{int(raw_nch)}",
            input_names=["meta_i", "params_f", "kh_in", "rho_in", "dz_in", "raw_conv"],
            output_names=["vdiff_lu", "ledger_out", "cloudy_out", "col_active_out"],
            header="#include <metal_stdlib>\nusing namespace metal;\n",
            source=setup_src,
        )
        _KERNEL_CACHE[setup_key] = setup_kern

    tg_x = 8
    tg_y = 4 if nlev <= 64 else 2
    tg_tot = tg_x * tg_y
    sweep_key = ("vdiff_conv_sweep_v5", nlev, n_tr_all, idx_tuple, has_csr, tg_x, tg_y)
    sweep_kern = _KERNEL_CACHE.get(sweep_key)
    if sweep_kern is None:
        pos_map = [-1] * n_tr_all
        for pos, tr_i in enumerate(idx_tuple):
            pos_map[tr_i] = pos
        pos_c = "{" + ", ".join(str(p) for p in pos_map) + "}"
        sweep_hdr = (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            f"constant int POS_MAP[{int(n_tr_all)}] = {pos_c};\n"
        )
        sweep_src = f"""
            const int NLEV = {int(nlev)};
            const int TG_X = {int(tg_x)};
            const int TG_TOT = {int(tg_tot)};
            const int N_TR_ALL = {int(n_tr_all)};
            const int HAS_EVAP = {1 if has_csr else 0};

            uint col = thread_position_in_grid.x;
            uint tr_all = thread_position_in_grid.y;
            uint tx = thread_position_in_threadgroup.x;
            uint ty = thread_position_in_threadgroup.y;
            threadgroup float sh_q1[NLEV * TG_TOT];
            threadgroup float sh_rem[NLEV * TG_TOT];

            uint ncols = uint(meta_i[0]);
            if (col >= ncols || tr_all >= uint(N_TR_ALL)) return;

            uint ncell = uint(NLEV) * ncols;
            uint tr_base = tr_all * ncell + col;
            int pos = POS_MAP[tr_all];
            if (pos < 0) {{
                for (int k = 0; k < NLEV; ++k) {{
                    uint off = tr_base + uint(k) * ncols;
                    acc_out[off] = acc_in[off];
                }}
                return;
            }}

            float dt = params_f[0];
            float inv_dt = 1.0f / dt;
            int lane = int(ty) * TG_X + int(tx);

            float d_prev = 0.0f;
            for (int k = 0; k < NLEV; ++k) {{
                uint c_idx = uint(k) * ncols + col;
                uint q_idx = tr_base + uint(k) * ncols;
                float q0_k = state_tr[q_idx] + dt * acc_in[q_idx];
                float a_inv = vdiff_lu[0u * ncell + c_idx];
                float inv_d = vdiff_lu[1u * ncell + c_idx];
                float d_new = q0_k * inv_d - a_inv * d_prev;
                sh_q1[k * TG_TOT + lane] = d_new;
                d_prev = d_new;
            }}

            float x_next = 0.0f;
            for (int k = NLEV - 1; k >= 0; --k) {{
                uint c_idx = uint(k) * ncols + col;
                float c_m = vdiff_lu[2u * ncell + c_idx];
                int s_idx = k * TG_TOT + lane;
                float x_k = sh_q1[s_idx] - c_m * x_next;
                sh_q1[s_idx] = x_k;
                x_next = x_k;
            }}

            if (col_active[col] == 0) {{
                for (int k = 0; k < NLEV; ++k) {{
                    uint q_idx = tr_base + uint(k) * ncols;
                    float acc_old = acc_in[q_idx];
                    float q0_k = state_tr[q_idx] + dt * acc_old;
                    acc_out[q_idx] = acc_old + (sh_q1[k * TG_TOT + lane] - q0_k) * inv_dt;
                }}
                scav_out[uint(pos) * ncols + col] = 0.0f;
                return;
            }}

            float w_k = w_csr[pos];
            float om_w_k = 1.0f - w_k;
            float act_b = 0.0f;
            float inact_b = 0.0f;
            float fresh_b = sh_q1[(NLEV - 1) * TG_TOT + lane];

            for (int lev = NLEV - 1; lev >= 0; --lev) {{
                uint c_idx = uint(lev) * ncols + col;
                uint q_idx = tr_base + uint(lev) * ncols;
                float m_k = ledger[0u * ncell + c_idx];
                float d_in = ledger[1u * ncell + c_idx];
                float d_env = ledger[2u * ncell + c_idx];
                float keep = ledger[3u * ncell + c_idx];
                float ent = ledger[4u * ncell + c_idx];
                float frac_k = ledger[5u * ncell + c_idx];
                uchar is_cloudy = cloudy[c_idx];
                float q_k = sh_q1[lev * TG_TOT + lane];

                float x_b = act_b + inact_b + fresh_b;
                acc_out[q_idx] = d_in * x_b + d_env * q_k;

                float act = keep * act_b;
                float inact = keep * inact_b;
                float fresh = keep * fresh_b + ent * q_k;

                if (is_cloudy != 0u) {{
                    act += w_k * fresh;
                    inact += om_w_k * fresh;
                    fresh = 0.0f;
                }}
                float removed_c = frac_k * max(act, 0.0f);
                act -= removed_c;
                sh_rem[lev * TG_TOT + lane] = m_k * removed_c;

                act_b = act;
                inact_b = inact;
                fresh_b = fresh;
            }}

            float q_dn_above = sh_q1[lane];
            float scav_run = 0.0f;
            float q_prev = q_dn_above;

            for (int lev = 0; lev < NLEV; ++lev) {{
                uint c_idx = uint(lev) * ncols + col;
                uint q_idx = tr_base + uint(lev) * ncols;
                float q_k = sh_q1[lev * TG_TOT + lane];
                float q_next = (lev + 1 < NLEV) ? sh_q1[(lev + 1) * TG_TOT + lane] : q_k;

                float m_k = ledger[0u * ncell + c_idx];
                float d_in = ledger[6u * ncell + c_idx];
                float d_env = ledger[7u * ncell + c_idx];
                float keep_dn = ledger[8u * ncell + c_idx];
                float ent_dn = ledger[9u * ncell + c_idx];
                float md_out_k = ledger[10u * ncell + c_idx];
                float sink_tot_k = ledger[11u * ncell + c_idx];
                float evap_k = ledger[12u * ncell + c_idx];
                float inv_dm_k = ledger[13u * ncell + c_idx];

                float released_k = 0.0f;
                scav_run += sh_rem[lev * TG_TOT + lane];
                if (HAS_EVAP != 0) {{
                    released_k = evap_k * scav_run;
                    scav_run -= released_k;
                }}

                float det_dn_k = d_in * q_dn_above + d_env * q_k;
                q_dn_above = keep_dn * q_dn_above + ent_dn * q_k;

                float det_up_k = acc_out[q_idx];
                float num = det_up_k
                    + m_k * q_prev
                    + det_dn_k
                    + md_out_k * q_next
                    - sink_tot_k * q_k
                    + released_k;
                float acc_old = acc_in[q_idx];
                float q0_k = state_tr[q_idx] + dt * acc_old;
                acc_out[q_idx] = acc_old + (q_k - q0_k) * inv_dt + num * inv_dm_k;
                q_prev = q_k;
            }}
            scav_out[uint(pos) * ncols + col] = scav_run;
        """
        ktag = abs(hash(sweep_key)) & 0xFFFFF
        sweep_kern = mx.fast.metal_kernel(
            name=f"vdiff_conv_sweep_v5_l{int(nlev)}_n{int(n_tr_all)}_k{len(idx_tuple)}_e{int(has_csr)}_{ktag}",
            input_names=[
                "meta_i",
                "params_f",
                "state_tr",
                "acc_in",
                "vdiff_lu",
                "ledger",
                "cloudy",
                "col_active",
                "w_csr",
            ],
            output_names=["acc_out", "scav_out"],
            header=sweep_hdr,
            source=sweep_src,
        )
        _KERNEL_CACHE[sweep_key] = sweep_kern

    return setup_kern, sweep_kern


def run_vdiff_and_conv_fused_mlx(
    *,
    state_tr_mx: Any,
    acc_tr_mx: Any,
    idx_tuple: tuple[int, ...],
    kh_mx: Any,
    rho_mx: Any,
    dz_mx: Any,
    raw_conv_mx: Any,
    w_mx: Any,
    dt_f: float,
    diff_scale: float,
    tscale_f: float,
    has_csr: bool,
) -> tuple[Any, Any]:
    """Run fused tracer vertical diffusion + convective transport + acc_tr update."""
    n_tr_all, nlev, ncols = state_tr_mx.shape
    raw_nch = int(raw_conv_mx.shape[0])
    setup_kern, sweep_kern = _get_fused_vdiff_conv_kernels(
        int(nlev), int(n_tr_all), idx_tuple, bool(has_csr), raw_nch
    )
    meta_i = mx.array([int(ncols)], dtype=mx.int32)
    params_f = mx.array(
        [float(dt_f), float(diff_scale), float(tscale_f)], dtype=mx.float32
    )
    gx_col = ((int(ncols) + 63) // 64) * 64
    vdiff_lu, ledger_mx, cloudy_mx, col_act_mx = setup_kern(
        inputs=[meta_i, params_f, kh_mx, rho_mx, dz_mx, raw_conv_mx],
        grid=(gx_col, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[
            (3, nlev, ncols),
            (14, nlev, ncols),
            (nlev, ncols),
            (ncols,),
        ],
        output_dtypes=[
            mx.float32,
            mx.float32,
            mx.uint8,
            mx.int32,
        ],
    )
    tg_x = 8
    tg_y = 4 if int(nlev) <= 64 else 2
    gx_sweep = ((int(ncols) + tg_x - 1) // tg_x) * tg_x
    gy_sweep = ((int(n_tr_all) + tg_y - 1) // tg_y) * tg_y
    (acc_out_mx, scav_mx) = sweep_kern(
        inputs=[
            meta_i,
            params_f,
            state_tr_mx,
            acc_tr_mx,
            vdiff_lu,
            ledger_mx,
            cloudy_mx,
            col_act_mx,
            w_mx,
        ],
        grid=(gx_sweep, gy_sweep, 1),
        threadgroup=(tg_x, tg_y, 1),
        output_shapes=[(n_tr_all, nlev, ncols), (len(idx_tuple), ncols)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return acc_out_mx, scav_mx
