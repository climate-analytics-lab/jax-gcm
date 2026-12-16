"""Coalesced Apple Silicon Metal kernel for McICA sub-column generation & cloud cover.

Fuses 20-round ``threefry2x32`` PRNG key splitting, uniform variate generation,
vertical overlap rank-chain recurrence (``maximum_random``, ``exponential``, and
``random``), surface-first ``uint8`` mask orientation, and ``total_cloud_cover`` /
``total_cloud_cover_tau`` column diagnostics into a single register-resident Metal
kernel (``32`` contiguous columns per SIMD-group, ``zero`` global intermediate
buffers).

The masks match ``mcica.generate_subcolumns_batch`` bit-for-bit on default
partitionable ``threefry2x32`` keys. The cover diagnostics are counts over
the same masks divided by the sub-column total, as the JAX path does; the
column optical-depth sum for ``total_cloud_cover_tau`` is accumulated level by
level here, so a column within a few ulps of the threshold may round the other
way. The kernel keeps the ``(nlev, n_gpt, ncols)`` ``uint8`` masks
directly in MLX GPU memory for ``rrtmgp.rte.metal_kernels``. Used only for
concrete (non-traced) forward calls on ``mps``; traced or non-Metal calls use
``mcica.generate_subcolumns_batch`` unchanged.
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

_KERNEL_CACHE: dict[tuple[int, int, int, bool], Any] = {}

_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline uint rotl32_u(uint x, uint shift) {
    return (x << shift) | (x >> (32u - shift));
}

inline void threefry2x32_20(
    uint k0, uint k1, uint c0, uint c1,
    thread uint& out0, thread uint& out1
) {
    uint ks0 = k0;
    uint ks1 = k1;
    uint ks2 = (k0 ^ k1) ^ 0x1BD11BDAu;

    uint x0 = c0 + ks0;
    uint x1 = c1 + ks1;

    // Round 0..3 (even rotations: 13, 15, 26, 6) + key injection 1
    x0 += x1; x1 = rotl32_u(x1, 13u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1, 15u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1, 26u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1,  6u) ^ x0;
    x0 += ks1; x1 += ks2 + 1u;

    // Round 4..7 (odd rotations: 17, 29, 16, 24) + key injection 2
    x0 += x1; x1 = rotl32_u(x1, 17u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1, 29u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1, 16u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1, 24u) ^ x0;
    x0 += ks2; x1 += ks0 + 2u;

    // Round 8..11 (even rotations) + key injection 3
    x0 += x1; x1 = rotl32_u(x1, 13u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1, 15u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1, 26u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1,  6u) ^ x0;
    x0 += ks0; x1 += ks1 + 3u;

    // Round 12..15 (odd rotations) + key injection 4
    x0 += x1; x1 = rotl32_u(x1, 17u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1, 29u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1, 16u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1, 24u) ^ x0;
    x0 += ks1; x1 += ks2 + 4u;

    // Round 16..19 (even rotations) + key injection 5
    x0 += x1; x1 = rotl32_u(x1, 13u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1, 15u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1, 26u) ^ x0;
    x0 += x1; x1 = rotl32_u(x1,  6u) ^ x0;
    x0 += ks2; x1 += ks0 + 5u;

    out0 = x0;
    out1 = x1;
}

inline float uniform_at_f32(uint k0, uint k1, uint idx) {
    uint b0, b1;
    threefry2x32_20(k0, k1, 0u, idx, b0, b1);
    uint mantissa = (b0 ^ b1) >> 9u;
    return float(mantissa) * 1.1920928955078125e-7f;
}
"""


def is_available() -> bool:
    """Return True when the MLX Metal runtime is available."""
    return _MLX_AVAILABLE


def _as_mx(arr: Any, dtype: Any = None) -> Any:
    a = np.array(arr, copy=False)
    if dtype is not None and a.dtype != dtype:
        a = a.astype(dtype)
    return mx.array(a)


def _get_mcica_kernel(
    nlev: int, n_gpt_lw: int, n_gpt_sw: int, is_max_rand: bool
):
    key = (nlev, n_gpt_lw, n_gpt_sw, is_max_rand)
    kern = _KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    n_tot = n_gpt_lw + n_gpt_sw
    s_block = 8
    src = f"""
        const int NLEV = {nlev};
        const int N_LW = {n_gpt_lw};
        const int N_SW = {n_gpt_sw};
        const int N_TOT = {n_tot};
        const int S_BLOCK = {s_block};
        const bool IS_MAX_RAND = {"true" if is_max_rand else "false"};

        uint c = thread_position_in_grid.x;
        uint tx = thread_position_in_threadgroup.x;
        uint ty = thread_position_in_threadgroup.y;
        uint ncols = uint(meta_i[0]);
        float tau_thresh = params_f[0];

        threadgroup uchar tg_has_cld[32];
        if (ty == 0u) {{
            uchar has_c = 0u;
            if (c < ncols) {{
                for (int k = 0; k < NLEV; ++k) {{
                    if (cf_rad[uint(k) * ncols + c] > 0.0f) {{
                        has_c = 1u;
                        break;
                    }}
                }}
            }}
            tg_has_cld[tx] = has_c;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // A clear column writes all-zero masks and draws nothing. It must not
        // ``return`` here: every thread of the threadgroup has to reach the
        // ``threadgroup_barrier`` below (MSL makes a barrier some threads skip
        // undefined), so it falls through with zero counts instead.
        bool clear_col = (c < ncols) && (tg_has_cld[tx] == 0u);
        if (clear_col) {{
            for (int s = int(ty); s < N_TOT; s += S_BLOCK) {{
                if (s < N_LW) {{
                    for (int k = 0; k < NLEV; ++k) {{
                        mask_lw_out[uint(k * N_LW + s) * ncols + c] = 0u;
                    }}
                }} else {{
                    int g_sw = s - N_LW;
                    for (int k = 0; k < NLEV; ++k) {{
                        mask_sw_out[uint(k * N_SW + g_sw) * ncols + c] = 0u;
                    }}
                }}
            }}
        }}

        uint cld_cnt = 0u;
        uint tau_cnt = 0u;
        if (c < ncols && !clear_col) {{
            bool rev = (needs_rev[c] != 0u);
            uint k0_l = keys_u32[0u * ncols + c];
            uint k1_l = keys_u32[1u * ncols + c];
            uint k0_s = keys_u32[2u * ncols + c];
            uint k1_s = keys_u32[3u * ncols + c];

            for (int s = int(ty); s < N_TOT; s += S_BLOCK) {{
                bool is_sw = (s >= N_LW);
                uint g = uint(is_sw ? (s - N_LW) : s);
                uint sub0, sub1, uk0, uk1;
                if (!is_sw) {{
                    threefry2x32_20(k0_l, k1_l, 0u, g, sub0, sub1);
                }} else {{
                    threefry2x32_20(k0_s, k1_s, 0u, g, sub0, sub1);
                }}
                threefry2x32_20(sub0, sub1, 0u, 0u, uk0, uk1);

                bool any_cld = false;
                float col_tau = 0.0f;

                if (IS_MAX_RAND) {{
                    int k_bot = NLEV - 1;
                    float cf_below = cf_rad[uint(k_bot) * ncols + c];
                    float r_curr = uniform_at_f32(uk0, uk1, uint(k_bot));
                    bool cld_b = (r_curr < cf_below);
                    int k_out_b = rev ? 0 : k_bot;
                    if (!is_sw) {{
                        mask_lw_out[uint(k_out_b * N_LW + int(g)) * ncols + c] = cld_b ? 1u : 0u;
                    }} else {{
                        mask_sw_out[uint(k_out_b * N_SW + int(g)) * ncols + c] = cld_b ? 1u : 0u;
                    }}
                    if (cld_b) {{
                        any_cld = true;
                        col_tau += tau_layer[uint(k_bot) * ncols + c];
                    }}

                    for (int k = NLEV - 2; k >= 0; --k) {{
                        if (!(r_curr < cf_below)) {{
                            float u_k = uniform_at_f32(uk0, uk1, uint(k));
                            float clr_span = 1.0f - cf_below;
                            float prod = u_k * clr_span;
                            r_curr = cf_below + prod;
                        }}
                        float cf_k = cf_rad[uint(k) * ncols + c];
                        bool cld = (r_curr < cf_k);
                        int k_out = rev ? (NLEV - 1 - k) : k;
                        if (!is_sw) {{
                            mask_lw_out[uint(k_out * N_LW + int(g)) * ncols + c] = cld ? 1u : 0u;
                        }} else {{
                            mask_sw_out[uint(k_out * N_SW + int(g)) * ncols + c] = cld ? 1u : 0u;
                        }}
                        if (cld) {{
                            any_cld = true;
                            col_tau += tau_layer[uint(k) * ncols + c];
                        }}
                        cf_below = cf_k;
                    }}
                }} else {{
                    uint yk0, yk1;
                    threefry2x32_20(sub0, sub1, 0u, 1u, yk0, yk1);
                    float r_curr = uniform_at_f32(uk0, uk1, 0u);
                    float cf_0 = cf_rad[c];
                    bool cld_0 = (r_curr < cf_0);
                    int k_out_0 = rev ? (NLEV - 1) : 0;
                    if (!is_sw) {{
                        mask_lw_out[uint(k_out_0 * N_LW + int(g)) * ncols + c] = cld_0 ? 1u : 0u;
                    }} else {{
                        mask_sw_out[uint(k_out_0 * N_SW + int(g)) * ncols + c] = cld_0 ? 1u : 0u;
                    }}
                    if (cld_0) {{
                        any_cld = true;
                        col_tau += tau_layer[c];
                    }}

                    for (int k = 1; k < NLEV; ++k) {{
                        float a_k = alpha_in[uint(k - 1) * ncols + c];
                        float y_k = uniform_at_f32(yk0, yk1, uint(k - 1));
                        if (!(y_k < a_k)) {{
                            r_curr = uniform_at_f32(uk0, uk1, uint(k));
                        }}
                        float cf_k = cf_rad[uint(k) * ncols + c];
                        bool cld = (r_curr < cf_k);
                        int k_out = rev ? (NLEV - 1 - k) : k;
                        if (!is_sw) {{
                            mask_lw_out[uint(k_out * N_LW + int(g)) * ncols + c] = cld ? 1u : 0u;
                        }} else {{
                            mask_sw_out[uint(k_out * N_SW + int(g)) * ncols + c] = cld ? 1u : 0u;
                        }}
                        if (cld) {{
                            any_cld = true;
                            col_tau += tau_layer[uint(k) * ncols + c];
                        }}
                    }}
                }}

                if (any_cld) cld_cnt += 1u;
                if (col_tau > tau_thresh) tau_cnt += 1u;
            }}
        }}

        threadgroup uint sh_cnt[S_BLOCK][2][33];
        sh_cnt[ty][0][tx] = cld_cnt;
        sh_cnt[ty][1][tx] = tau_cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ty == 0u && c < ncols) {{
            uint sum_c = 0u;
            uint sum_t = 0u;
            #pragma clang loop unroll(full)
            for (int j = 0; j < S_BLOCK; ++j) {{
                sum_c += sh_cnt[j][0][tx];
                sum_t += sh_cnt[j][1][tx];
            }}
            // ``count / N`` like the JAX path's ``mean``; ``count * (1/N)``
            // differs from it by an ulp for most counts.
            tcc_out[c] = float(sum_c) / float(N_TOT);
            tcc_tau_out[c] = float(sum_t) / float(N_TOT);
        }}
    """
    kern = mx.fast.metal_kernel(
        name=f"mcica_fused_l{nlev}_lw{n_gpt_lw}_sw{n_gpt_sw}_mr{int(is_max_rand)}",
        input_names=[
            "meta_i",
            "params_f",
            "cf_rad",
            "alpha_in",
            "tau_layer",
            "needs_rev",
            "keys_u32",
        ],
        output_names=["mask_lw_out", "mask_sw_out", "tcc_out", "tcc_tau_out"],
        header=_HEADER,
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def generate_mcica_masks_mlx(
    *,
    cloud_fraction_rad: jax.Array,
    alpha: jax.Array | None,
    tau_layer: jax.Array,
    needs_rev: jax.Array,
    keys_u32: jax.Array,
    n_gpt_lw: int,
    n_gpt_sw: int,
    is_max_rand: bool,
    tau_threshold: float,
    out_dtype: Any,
) -> tuple[Any, Any, jax.Array, jax.Array]:
    """Generate oriented MLX ``uint8`` LW/SW masks + JAX cloud-cover diagnostics."""
    nlev, ncols = cloud_fraction_rad.shape
    meta_i = mx.array([ncols], dtype=mx.int32)
    params_f = mx.array([float(tau_threshold)], dtype=mx.float32)

    cf_mx = _as_mx(cloud_fraction_rad, np.float32)
    alpha_mx = (
        _as_mx(alpha, np.float32)
        if (alpha is not None and not is_max_rand)
        else mx.zeros((1,), dtype=mx.float32)
    )
    tau_mx = _as_mx(tau_layer, np.float32)
    rev_mx = _as_mx(needs_rev, np.uint8)
    keys_mx = _as_mx(keys_u32, np.uint32)

    kern = _get_mcica_kernel(int(nlev), int(n_gpt_lw), int(n_gpt_sw), bool(is_max_rand))
    gx = ((ncols + 31) // 32) * 32
    mask_lw_mx, mask_sw_mx, tcc_mx, tcc_tau_mx = kern(
        inputs=[meta_i, params_f, cf_mx, alpha_mx, tau_mx, rev_mx, keys_mx],
        grid=(gx, 8, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[
            (nlev, n_gpt_lw, ncols),
            (nlev, n_gpt_sw, ncols),
            (ncols,),
            (ncols,),
        ],
        output_dtypes=[mx.uint8, mx.uint8, mx.float32, mx.float32],
    )
    mx.eval(mask_lw_mx, mask_sw_mx, tcc_mx, tcc_tau_mx)
    mps_dev = jax.devices("mps")[0]
    tcc_j = jax.device_put(np.array(tcc_mx, copy=False), mps_dev).astype(out_dtype)
    tcc_tau_j = jax.device_put(np.array(tcc_tau_mx, copy=False), mps_dev).astype(out_dtype)
    return mask_lw_mx, mask_sw_mx, tcc_j, tcc_tau_j
