"""Coalesced Apple Silicon Metal kernel for backward-Euler tracer vertical diffusion.

Solves the zero-flux flux-form Thomas tridiagonal system across `(K, nlev, ncols)`
with `1` GPU thread per `(tracer, col)` (`128`-wide SIMD-coalesced across `ncols`),
keeping the `nlev` modified super-diagonal coefficients in unrolled registers
(`0` DRAM stack spills, `0` `(K, nlev, ncols) <-> (nlev, K, ncols)` transposes).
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


def get_tracer_vdiff_kernel(nlev: int):
    """Compile (or fetch cached) coalesced Thomas tridiagonal solver for `nlev`."""
    kern = _KERNEL_CACHE.get(nlev)
    if kern is not None:
        return kern

    src = f"""
        const int NLEV = {nlev};
        uint col = thread_position_in_grid.x;
        uint tr = thread_position_in_grid.y;
        uint ncols = uint(dims[0]);
        uint ntr = uint(dims[1]);
        if (col >= ncols || tr >= ntr) return;

        float dt = params_f[0];
        float diff_scale = params_f[1];
        float inv_dt = 1.0f / dt;
        uint plane = uint(NLEV) * ncols;
        uint tr_off = tr * plane;

        // env_in: (3, NLEV, ncols) = [kh_raw, air_density, layer_thickness]
        float c_mod[NLEV];
        float c_prev = 0.0f;
        float d_prev = 0.0f;

        float rho_curr = env_in[1 * plane + 0 * ncols + col];
        float dz_curr = env_in[2 * plane + 0 * ncols + col];
        float g_up = 0.0f;

        #pragma clang loop unroll(full)
        for (int k = 0; k < NLEV; ++k) {{
            uint idx = uint(k) * ncols + col;
            float g_dn = 0.0f;
            float rho_next = 0.0f;
            float dz_next = 0.0f;
            if (k < (NLEV - 1)) {{
                uint idx_n = uint(k + 1) * ncols + col;
                rho_next = env_in[1 * plane + idx_n];
                dz_next = env_in[2 * plane + idx_n];
                float kh_k = diff_scale * max(env_in[0 * plane + idx], 0.0f);
                float rho_int = 0.5f * (rho_curr + rho_next);
                float dz_int = 0.5f * (dz_curr + dz_next);
                g_dn = rho_int * kh_k / dz_int;
            }}
            float dm_safe = max(rho_curr * dz_curr, 1.0e-3f);
            float alpha = dt * g_up / dm_safe;
            float gamma = dt * g_dn / dm_safe;
            float a_k = -alpha;
            float b_k = 1.0f + alpha + gamma;
            float c_k = -gamma;

            float q_k = q_in[tr_off + idx];
            float denom = b_k - a_k * c_prev;
            float c_new = c_k / denom;
            float d_new = (q_k - a_k * d_prev) / denom;
            c_mod[k] = c_new;
            if (k < (NLEV - 1)) {{
                dq_out[tr_off + idx] = d_new;
            }}
            c_prev = c_new;
            d_prev = d_new;
            g_up = g_dn;
            rho_curr = rho_next;
            dz_curr = dz_next;
        }}

        // Backward sweep: at k = NLEV - 1, x_k = d_prev.
        float x_next = 0.0f;
        #pragma clang loop unroll(full)
        for (int k = NLEV - 1; k >= 0; --k) {{
            uint idx = uint(k) * ncols + col;
            float d_k = (k == (NLEV - 1)) ? d_prev : dq_out[tr_off + idx];
            float x_k = d_k - c_mod[k] * x_next;
            float q_k = q_in[tr_off + idx];
            dq_out[tr_off + idx] = (x_k - q_k) * inv_dt;
            x_next = x_k;
        }}
    """
    kern = mx.fast.metal_kernel(
        name=f"tracer_vdiff_l{nlev}",
        input_names=["q_in", "env_in", "params_f", "dims"],
        output_names=["dq_out"],
        header=_HEADER,
        source=src,
    )
    _KERNEL_CACHE[nlev] = kern
    return kern


def run_tracer_vdiff_mlx(q_mx: Any, env_mx: Any, params_mx: Any):
    """Run the Thomas tridiagonal solver on MLX arrays, returning `dq_mx`."""
    ntr, nlev, ncols = q_mx.shape
    kern = get_tracer_vdiff_kernel(int(nlev))
    dims_mx = mx.array(np.array([ncols, ntr], dtype=np.int32))
    tg_x = 128 if ncols >= 128 else 32
    gx = ((ncols + tg_x - 1) // tg_x) * tg_x
    (dq_mx,) = kern(
        inputs=[q_mx, env_mx, params_mx, dims_mx],
        grid=(gx, ntr, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(ntr, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    return dq_mx


def run_tracer_vdiff_metal(q_in: Any, env_in: Any, params_f: Any):
    """Run `TracerVerticalDiffusion` on Metal and return a JAX MPS `(K, nlev, ncols)` array."""
    dq_mx = run_tracer_vdiff_mlx(
        _as_f32_mx(q_in), _as_f32_mx(env_in), _as_f32_mx(params_f)
    )
    mx.eval(dq_mx)
    return jax.device_put(np.asarray(dq_mx), jax.devices("mps")[0])
