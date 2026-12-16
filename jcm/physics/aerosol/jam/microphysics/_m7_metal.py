"""Coalesced Apple Silicon Metal kernel for ECHAM-HAM M7 aerosol microphysics.

Fuses the host unit conversions (`m7_jax.interface`), full 18-component / 7-mode
`step_all_soa` core (`average_properties`, `kappa_hydration`, `condensation_sink`,
`produce_and_condense`, `vehkamaeki` / `kazil_lovejoy` + organic nucleation,
`dnum_all` coagulation & monolayer coating, `repartition_all` mode transfer, and
final `kappa_hydration`), inverse unit conversions, and `JamAerosolState`
assembly into a single register-resident Metal kernel (`1` thread per cell).

Eliminates ~80 separate 3-D `Gather` dispatches (`lut_kappa` + 32-corner PARNUC)
and 33 `OptimizationBarrier` kernel splits across `(nlev, ncols)` on `jax-mps`
without modifying the upstream `m7_jax` package. Used only for concrete
(non-traced) float32 forward execution on `mps`; `@jax.jit`, `jax.grad`,
chunked, and float64 calls use `m7_jax.model.step_all_soa` unchanged.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import jax
import numpy as np

try:
    import mlx.core as mx

    _MLX_AVAILABLE = bool(mx.metal.is_available())
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]
    _MLX_AVAILABLE = False

_KERNEL_CACHE: dict[tuple, Any] = {}
_KAPPA_TABLE_CACHE: dict[int, tuple[object, Any]] = {}
_KAZIL_TABLE_CACHE: dict[int, tuple[object, Any, Any, tuple[int, ...]]] = {}
_GCR_TABLE_CACHE: dict[int, tuple[object, np.ndarray, Any]] = {}
# Keyed by ``id`` of the column lat/lon and the cutoff-rigidity table, so each
# entry holds those objects too and is reused only while they are the ones
# keyed: a freed array's id can be reused by a different grid.
_GCR_HORIZ_CACHE: dict[tuple, tuple[Any, Any, Any, Any, Any]] = {}
_ONE_D_MX_CACHE: dict[tuple[str, int], tuple[object, int, Any]] = {}
_SPEC_PROPS_CACHE: dict[bytes, Any] = {}

_HEADER = r"""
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

inline float x_plus_expm1_neg_f32(float x) {
    // x + expm1(-x) = x - (1 - exp(-x)) >= 0 for x >= 0.
    if (x <= 0.0f) return 0.0f;
    if (x < 0.25f) {
        float p = -1.0f / 5040.0f;
        p = fma(p, x, 1.0f / 720.0f);
        p = fma(p, x, -1.0f / 120.0f);
        p = fma(p, x, 1.0f / 24.0f);
        p = fma(p, x, -1.0f / 6.0f);
        p = fma(p, x, 0.5f);
        return (x * x) * p;
    }
    return x - neg_expm1_neg_f32(x);
}

inline float cbrt_pos_f32(float x) {
    if (!(x > 0.0f)) return 0.0f;
    if (x < 1.0e-20f) {
        return 1.0e-10f * pow(x * 1.0e30f, 1.0f / 3.0f);
    }
    return pow(x, 1.0f / 3.0f);
}

inline int nearest_idx_f32(float val, int n, float lo, float hi) {
    float pos = float(n - 1) * (clamp(val, lo, hi) - lo) / (hi - lo);
    return int(floor(pos + 0.5f));
}

inline int bracket_axis_f32(const device float* axis, int n, float val) {
    // Binary search matching jnp.clip(jnp.searchsorted(axis, val, side='right') - 1, 0, n - 2)
    int idx = 0;
    int step = 1;
    while ((step << 1) <= n) step <<= 1;
    for (; step > 0; step >>= 1) {
        int cand = idx + step;
        if (cand <= n && axis[cand - 1] <= val) {
            idx = cand;
        }
    }
    return clamp(idx - 1, 0, n - 2);
}

inline float m7_cdf_f32(float arg) {
    const float EPS_DP = 2.22044605e-16f;
    const float HALF_EPS = 1.11022302e-16f;
    float x = clamp(arg, -40.0f, 40.0f);
    float y = fabs(x);
    if (y > 14.0f) {
        return (x > 0.0f) ? 1.0f : 0.0f;
    }
    float cdf;
    if (y <= 0.66291f) {
        float sq = (y > HALF_EPS) ? (x * x) : 0.0f;
        float num = 0.0656823379f * sq;
        float den = sq;
        num = (num + 2.23525204f) * sq;   den = (den + 47.2025819f) * sq;
        num = (num + 161.028231f) * sq;   den = (den + 976.098552f) * sq;
        num = (num + 1067.68949f) * sq;   den = (den + 10260.9322f) * sq;
        float central = x * (num + 18154.9813f) / (den + 45507.7893f);
        cdf = 0.5f + central;
    } else if (y <= 5.656854248f) {
        float num = 1.07655768e-8f * y;
        float den = y;
        num = (num + 0.398941512f) * y;   den = (den + 22.2666880f) * y;
        num = (num + 8.88314979f) * y;    den = (den + 235.387902f) * y;
        num = (num + 93.5066561f) * y;    den = (den + 1519.37760f) * y;
        num = (num + 597.270276f) * y;    den = (den + 6485.55830f) * y;
        num = (num + 2494.53759f) * y;    den = (den + 18615.5716f) * y;
        num = (num + 6848.19045f) * y;    den = (den + 34900.9527f) * y;
        num = (num + 11602.6514f) * y;    den = (den + 38912.0033f) * y;
        float frac = (num + 9842.71484f) / (den + 19685.4297f);
        float tr = trunc(y * 16.0f) * 0.0625f;
        float dlt = (y - tr) * (y + tr);
        float tail = exp(-tr * tr * 0.5f) * exp(-dlt * 0.5f) * frac;
        cdf = (x > 0.0f) ? (1.0f - tail) : tail;
    } else {
        float sq = 1.0f / (x * x);
        float num = 0.0230734418f * sq;
        float den = sq;
        num = (num + 0.215898534f) * sq;  den = (den + 1.28426010f) * sq;
        num = (num + 0.127401161f) * sq;  den = (den + 0.468238212f) * sq;
        num = (num + 0.0222352779f) * sq; den = (den + 0.0659881379f) * sq;
        num = (num + 0.00142161919f) * sq; den = (den + 0.00378239633f) * sq;
        float frac = sq * (num + 2.91128750e-5f) / (den + 7.29751555e-5f);
        frac = (0.398942280f - frac) / y;
        float tr = trunc(x * 16.0f) * 0.0625f;
        float dlt = (x - tr) * (x + tr);
        float tail = exp(-tr * tr * 0.5f) * exp(-dlt * 0.5f) * frac;
        cdf = (x > 0.0f) ? (1.0f - tail) : tail;
    }
    return (cdf < EPS_DP) ? 0.0f : cdf;
}

inline void vehkamaeki_f32(
    float temp_k, float rh, float gas_cm3, thread float& rate, thread float& cluster
) {
    float zt = clamp(temp_k, 190.15f, 300.15f);
    float zrh = clamp(rh, 1.0e-4f, 1.0f);
    float zrhoa = clamp(gas_cm3, 1.0e4f, 1.0e11f);
    float zt2 = zt * zt;
    float zt3 = zt2 * zt;
    float zlogrh = log(zrh);
    float zlogrh2 = zlogrh * zlogrh;
    float zlogrh3 = zlogrh2 * zlogrh;
    float zlogrhoa = log(zrhoa);
    float zlogrhoa2 = zlogrhoa * zlogrhoa;
    float zlogrhoa3 = zlogrhoa2 * zlogrhoa;
    float x = (0.74099672f - 0.0026637857f * zt
        + 0.0020104788f * zlogrh - 0.00018328941f * zt * zlogrh
        + 0.0015740725f * zlogrh2 - 0.000017905891f * zt * zlogrh2
        + 0.00018440274f * zlogrh3 - 1.5034523e-6f * zt * zlogrh3
        - 0.0034999784f * zlogrhoa + 0.000050402169f * zt * zlogrhoa);
    float zix = 1.0f / x;
    float zjnuc = (0.14309016f + 2.2195637f * zt - 0.027391061f * zt2 + 0.000072281072f * zt3
        + 5.9182226f * zix
        + 0.11748866f * zlogrh + 0.46253150f * zt * zlogrh - 0.011805911f * zt2 * zlogrh
        + 0.000040419649f * zt3 * zlogrh + (15.796286f * zlogrh) * zix
        - 0.21555395f * zlogrh2 - 0.081026919f * zt * zlogrh2 + 0.0014358084f * zt2 * zlogrh2
        - 4.7757969e-6f * zt3 * zlogrh2 - (2.9129741f * zlogrh2) * zix
        - 3.5885579f * zlogrh3 + 0.049507953f * zt * zlogrh3 - 0.00021381951f * zt2 * zlogrh3
        + 3.1080051e-7f * zt3 * zlogrh3 - (0.029333327f * zlogrh3) * zix
        + 1.1459838f * zlogrhoa - 0.60079562f * zt * zlogrhoa + 0.0086424473f * zt2 * zlogrhoa
        - 0.000022894673f * zt3 * zlogrhoa - (8.4498451f * zlogrhoa) * zix
        + 2.1585484f * zlogrh * zlogrhoa + 0.080812141f * zt * zlogrh * zlogrhoa
        - 0.00040738153f * zt2 * zlogrh * zlogrhoa - 4.0195726e-7f * zt3 * zlogrh * zlogrhoa
        + (0.72132559f * zlogrh * zlogrhoa) * zix
        + 1.6240985f * zlogrh2 * zlogrhoa - 0.016010621f * zt * zlogrh2 * zlogrhoa
        + 0.000037712390f * zt2 * zlogrh2 * zlogrhoa + 3.2179426e-8f * zt3 * zlogrh2 * zlogrhoa
        - (0.011325508f * zlogrh2 * zlogrhoa) * zix
        + 9.7168171f * zlogrhoa2 - 0.11504786f * zt * zlogrhoa2 + 0.00015709825f * zt2 * zlogrhoa2
        + 4.0091447e-7f * zt3 * zlogrhoa2 + (0.71185979f * zlogrhoa2) * zix
        - 1.0561058f * zlogrh * zlogrhoa2 + 0.0090337758f * zt * zlogrh * zlogrhoa2
        - 0.000019841674f * zt2 * zlogrh * zlogrhoa2 + 2.4604782e-8f * zt3 * zlogrh * zlogrhoa2
        - (0.057908729f * zlogrh * zlogrhoa2) * zix
        - 0.14871197f * zlogrhoa3 + 0.0028350821f * zt * zlogrhoa3 - 9.2461883e-6f * zt2 * zlogrhoa3
        + 5.0042677e-9f * zt3 * zlogrhoa3 - (0.012708051f * zlogrhoa3) * zix);
    zjnuc = exp(clamp(zjnuc, -88.0f, 88.0f));
    float zntot = (-0.0029541251f - 0.097683426f * zt + 0.0010248479f * zt2 - 2.1864597e-6f * zt3
        - 0.10171657f * zix
        - 0.0020506403f * zlogrh - 0.0075850414f * zt * zlogrh + 0.00019265397f * zt2 * zlogrh
        - 6.7042972e-7f * zt3 * zlogrh - (0.25577448f * zlogrh) * zix
        + 0.0032230766f * zlogrh2 + 0.00085263663f * zt * zlogrh2 - 0.000015475714f * zt2 * zlogrh2
        + 5.6666084e-8f * zt3 * zlogrh2 + (0.033844374f * zlogrh2) * zix
        + 0.047432268f * zlogrh3 - 0.00062510422f * zt * zlogrh3 + 2.6506633e-6f * zt2 * zlogrh3
        - 3.6747108e-9f * zt3 * zlogrh3 - (0.00026725108f * zlogrh3) * zix
        - 0.012521085f * zlogrhoa + 0.0058065505f * zt * zlogrhoa - 0.00010167353f * zt2 * zlogrhoa
        + 2.8819462e-7f * zt3 * zlogrhoa + (0.094224338f * zlogrhoa) * zix
        - 0.038545959f * zlogrh * zlogrhoa - 0.00067231563f * zt * zlogrh * zlogrhoa
        + 2.6028849e-6f * zt2 * zlogrh * zlogrhoa + 1.1941637e-8f * zt3 * zlogrh * zlogrhoa
        - (0.0085151535f * zlogrh * zlogrhoa) * zix
        - 0.018374885f * zlogrh2 * zlogrhoa + 0.00017207236f * zt * zlogrh2 * zlogrhoa
        - 3.7176580e-7f * zt2 * zlogrh2 * zlogrhoa - 5.1487460e-10f * zt3 * zlogrh2 * zlogrhoa
        + (0.00026866021f * zlogrh2 * zlogrhoa) * zix
        - 0.061997397f * zlogrhoa2 + 0.00090695805f * zt * zlogrhoa2 - 9.1172793e-7f * zt2 * zlogrhoa2
        - 5.3679634e-9f * zt3 * zlogrhoa2 - (0.0077423434f * zlogrhoa2) * zix
        + 0.012182710f * zlogrh * zlogrhoa2 - 0.00010664996f * zt * zlogrh * zlogrhoa2
        + 2.5345987e-7f * zt2 * zlogrh * zlogrhoa2 - 3.6351865e-10f * zt3 * zlogrh * zlogrhoa2
        + (0.00061006509f * zlogrh * zlogrhoa2) * zix
        + 0.00032018367f * zlogrhoa3 - 0.000017476171f * zt * zlogrhoa3 + 6.0650377e-8f * zt2 * zlogrhoa3
        - 1.4217717e-11f * zt3 * zlogrhoa3 + (0.00013575099f * zlogrhoa3) * zix);
    zntot = exp(clamp(zntot, -88.0f, 88.0f));
    float r = ((zjnuc < 1.0e-7f) || (zntot < 4.0f)) ? 0.0f : min(zjnuc, 1.0e10f);
    rate = r;
    cluster = zntot * x;
}

inline void decay_no_source_f32(
    float total, float a, float b, float dt,
    thread float& out_new, thread float& out_intra, thread float& out_inter
) {
    const float ZMIN_COAG = 1.0e-15f;
    float intra_bot = 1.0f + total * a * dt;
    float intra_new = total / intra_bot;
    float intra_loss_ns = total * (total * a * dt) / intra_bot;
    bool inter = (b >= ZMIN_COAG);
    float new_val, tot_loss;
    if (inter) {
        float exp_b = exp(-b * dt);
        float growth = neg_expm1_neg_f32(b * dt);
        float inter_bot = total * a * growth + b;
        new_val = min((b * total * exp_b) / inter_bot, total);
        tot_loss = (total * growth * (total * a + b)) / inter_bot;
    } else {
        new_val = intra_new;
        tot_loss = intra_loss_ns;
    }
    float intra_rate = total * total * a;
    float inter_rate = total * b;
    float rate = intra_rate + inter_rate;
    if (inter && rate != 0.0f) {
        out_intra = (tot_loss * intra_rate) / rate;
        out_inter = (tot_loss * inter_rate) / rate;
    } else {
        out_intra = tot_loss;
        out_inter = 0.0f;
    }
    out_new = new_val;
}

inline void decay_with_source_f32(
    float total, float initial, float a, float b, float formed, float dt,
    thread float& out_new, thread float& out_intra, thread float& out_inter
) {
    const float ZMIN_COAG = 1.0e-15f;
    float ns_new, ns_intra, ns_inter;
    decay_no_source_f32(total, a, b, dt, ns_new, ns_intra, ns_inter);
    float source = formed / dt;
    if (!(source >= 1.0f)) {
        out_new = ns_new;
        out_intra = ns_intra;
        out_inter = ns_inter;
        return;
    }
    bool inter = (b >= ZMIN_COAG);
    float new_val;
    if (inter) {
        float rad = sqrt(b * b + 4.0f * a * source);
        float f2 = 2.0f * a * initial + b;
        float rad_exp = exp(-rad * dt);
        float rad_gr = neg_expm1_neg_f32(rad * dt);
        float rad_ex = (4.0f * a * source) / (rad + b);
        float top = initial * (2.0f * rad_exp * rad + rad_gr * rad_ex) + 2.0f * source * rad_gr;
        float with_inter = top / ((1.0f + rad_exp) * rad + rad_gr * f2);
        new_val = min(with_inter, total);
    } else {
        float safe_a = (a != 0.0f) ? a : 1.0f;
        float r1 = sqrt(source / safe_a);
        if (initial == r1) {
            new_val = NAN;
        } else {
            float exp_i = exp(-r1 * 2.0f * a * dt);
            float offset = initial - r1;
            float ratio = (initial + r1) / offset;
            float bot = (2.0f * r1) / offset + neg_expm1_neg_f32(r1 * 2.0f * a * dt);
            float with_intra = (bot < ZMIN_COAG) ? total : ((r1 * (ratio + exp_i)) / bot);
            new_val = min(with_intra, total);
        }
    }
    float tot_loss = total - new_val;
    float intra_rate = total * total * a;
    float inter_rate = total * b;
    float rate = intra_rate + inter_rate;
    if (inter && rate != 0.0f) {
        out_intra = (tot_loss * intra_rate) / rate;
        out_inter = (tot_loss * inter_rate) / rate;
    } else {
        out_intra = tot_loss;
        out_inter = 0.0f;
    }
    out_new = new_val;
}
"""


def is_available() -> bool:
    """Return True when the MLX Metal runtime is available."""
    return _MLX_AVAILABLE


def _get_kappa_mx(kappa_flat_jax: Any) -> Any:
    key = id(kappa_flat_jax)
    cached = _KAPPA_TABLE_CACHE.get(key)
    if cached is not None and cached[0] is kappa_flat_jax:
        return cached[1]
    arr_np = np.asarray(kappa_flat_jax)
    if arr_np.dtype != np.float32:
        arr_np = arr_np.astype(np.float32)
    arr_mx = mx.array(arr_np)
    mx.eval(arr_mx)
    _KAPPA_TABLE_CACHE[key] = (kappa_flat_jax, arr_mx)
    return arr_mx


def _get_kazil_mx(
    kazil_axes: Any, kazil_flat: Any
) -> tuple[Any, Any, tuple[int, ...]]:
    if kazil_flat is None:
        dummy = mx.zeros((1,), dtype=mx.float32)
        mx.eval(dummy)
        return dummy, dummy, (0, 0, 0, 0, 0)
    key = id(kazil_flat)
    cached = _KAZIL_TABLE_CACHE.get(key)
    if cached is not None and cached[0] is kazil_flat:
        return cached[1], cached[2], cached[3]
    axes_np = [np.asarray(ax, dtype=np.float32).reshape(-1) for ax in kazil_axes]
    lens = tuple(int(a.size) for a in axes_np)
    axes_mx = mx.array(np.concatenate(axes_np, axis=0))
    flat_np = np.asarray(kazil_flat)
    if flat_np.dtype != np.float32:
        flat_np = flat_np.astype(np.float32)
    flat_mx = mx.array(flat_np)
    mx.eval(axes_mx, flat_mx)
    _KAZIL_TABLE_CACHE[key] = (kazil_flat, axes_mx, flat_mx, lens)
    return axes_mx, flat_mx, lens


def _m7_common_decls(coag_on: int, cond_on: int, nuc_scheme: int, org_scheme: int) -> str:
    return f"""
        const int COAG_ON = {coag_on};
        const int COND_ON = {cond_on};
        const int NUC_SCHEME = {nuc_scheme};
        const int ORG_SCHEME = {org_scheme};

        const float PI_F = 3.14159265358979323846f;
        const float FOUR_PI_3 = 4.1887902047863905f;
        const float HAM_AVO = 6.022e20f;
        const float SO4_UNITFAC = 1.5951650317973351e-22f; // 96.0631 / 6.02214179e23
        const float ZFACSO4M = 1.6285468429663130e-22f;    // 98.0734 / 6.02214179e23
        const float ZFACSO4V = 8.8459904560907830e-23f;    // ZFACSO4M / 1.841
        const float CRIT_MOL = 5.9190520066385810f;
        const float CMIN_AERNL = 1.0e-10f;
        const float CMIN_AERML = 1.0e-15f;
        const float CMINVOL = 1.0e-23f;
        const float CMINRAD = 1.0e-8f;
        const float CMINRHO = 1.0e-10f;
        const float CEPSSEC = 1.0e-25f;
        const float ZMIN_COAG = 1.0000000036274937e-15f;
        const float EPS_DP = 2.220446049250313e-16f;
        const float METER_PER_CM = 0.009999999776482582f;
        const float TINY_M7_VOL = 1.0e-40f;

        const float CMR2RAM[7] = {{
            1.3806768593529442f, 1.3806768593529442f, 1.3806768593529442f, 2.0558297153248497f,
            1.3806768593529442f, 1.3806768593529442f, 2.0558297153248497f
        }};
        const float RAM2CMR[7] = {{
            0.7242824367090872f, 0.7242824367090872f, 0.7242824367090872f, 0.4864216099931147f,
            0.7242824367090872f, 0.7242824367090872f, 0.4864216099931147f
        }};
        const float CMR2RAS_INSOL[3] = {{
            1.2399229465545132f, 1.2399229465545132f, 1.6168066722416745f
        }};
        const float SIGMA_LOG[3] = {{
            0.4637340162321402f, 0.4637340162321402f, 0.4637340162321402f
        }};
        const float MODE_BOUNDS[4] = {{ 0.0005e-4f, 0.005e-4f, 0.05e-4f, 0.5e-4f }};
        const float ACCOM[7] = {{ 1.0f, 1.0f, 1.0f, 1.0f, 0.3f, 0.3f, 0.3f }};
        const int COMP_MODE[18] = {{ 0,1,2,3, 1,2,3,4, 1,2,3,4, 2,3, 2,3,5,6 }};
        const int COMP_SPEC[18] = {{ 0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3, 4,4,4,4 }};
        const float SP_CDENS[5] = {{ 1.841f, 2.0f, 2.0f, 2.165f, 2.65f }};
    """


def _m7_core_body() -> str:
    return """
        float rho_avo = rho * HAM_AVO;
        float oth_to_nat = rho * 1.0e9f;
        float num_to_nat = rho * 1.0e-6f;

        float mass[18];
        float num[7];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) mass[j] = (mass_mmr_in[j] * rho * HAM_AVO) / mw_so4_g;
        #pragma clang loop unroll(full)
        for (int j = 4; j < 18; ++j) mass[j] = (mass_mmr_in[j] * rho) * 1.0e9f;
        #pragma clang loop unroll(full)
        for (int m = 0; m < 7; ++m) num[m] = (num_mmr_in[m] * rho) * 1.0e-6f;
        float gas = (h2so4_0 * rho * HAM_AVO) / mw_h2so4_g;
        float prod = (h2so4_run * rho * HAM_AVO) / mw_h2so4_g;

        // Kappa table (it, ih) cell offset.
        int it_k = nearest_idx_f32(temp, n_t, t_lo, t_hi);
        float f_step = rh_1 - rh_0;
        float comp_rh = (rh_2 - rh_1) / f_step;
        float idx_rh_f = ceil(log(1.0f - (1.0f - comp_rh) * (rh - rh_0) / f_step) / log(comp_rh));
        int ih_k = int(clamp(idx_rh_f, 1.0f, float(n_rh))) - 1;
        uint th_offset = uint(it_k * n_rh + ih_k) * uint(n_r * n_k);

        auto eval_pttn = [&](const thread float* ms, const thread float* nm, thread float* pttn) {{
            #pragma clang loop unroll(full)
            for (int j = 0; j < 18; ++j) {{
                int md = COMP_MODE[j];
                float ufac = (j < 4) ? 1.0f : 1.0e-12f;
                bool act = (nm[md] > CMIN_AERNL) && (ms[j] > CMIN_AERML);
                float fb = (j == 0) ? CRIT_MOL : 0.0f;
                pttn[j] = max(act ? ((ufac * ms[j]) / nm[md]) : fb, 0.0f);
            }}
        }};

        auto eval_insol = [&](
            const thread float* pttn, const thread float* nm,
            const thread float* prev_r, const thread float* prev_d,
            thread float* r_out, thread float* d_out
        ) {{
            // KI (mode 4): components 7 (BC), 11 (OC)
            {{
                float m_sum = pttn[7] + pttn[11];
                float v_sum = pttn[7] / SP_CDENS[1] + pttn[11] / SP_CDENS[2];
                bool act = (nm[4] > CMIN_AERNL) && (v_sum > CMINVOL);
                r_out[0] = act ? (RAM2CMR[4] * cbrt_pos_f32(v_sum / FOUR_PI_3)) : prev_r[0];
                d_out[0] = act ? (m_sum / v_sum) : prev_d[0];
            }}
            // AI (mode 5): component 16 (DU)
            {{
                float m_sum = pttn[16];
                float v_sum = pttn[16] / SP_CDENS[4];
                bool act = (nm[5] > CMIN_AERNL) && (v_sum > CMINVOL);
                r_out[1] = act ? (RAM2CMR[5] * cbrt_pos_f32(v_sum / FOUR_PI_3)) : prev_r[1];
                d_out[1] = act ? (m_sum / v_sum) : prev_d[1];
            }}
            // CI (mode 6): component 17 (DU)
            {{
                float m_sum = pttn[17];
                float v_sum = pttn[17] / SP_CDENS[4];
                bool act = (nm[6] > CMIN_AERNL) && (v_sum > CMINVOL);
                r_out[2] = act ? (RAM2CMR[6] * cbrt_pos_f32(v_sum / FOUR_PI_3)) : prev_r[2];
                d_out[2] = act ? (m_sum / v_sum) : prev_d[2];
            }}
        }};

        auto soluble_sums = [&](
            const thread float* pttn, int mode,
            thread float& d_mass, thread float& d_vol, thread float& k_vol
        ) {{
            d_mass = 0.0f; d_vol = 0.0f; k_vol = 0.0f;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 18; ++j) {{
                if (COMP_MODE[j] == mode) {{
                    int sp = COMP_SPEC[j];
                    float mj = ((sp == 0) ? SO4_UNITFAC : 1.0f) * pttn[j];
                    float vj = mj / SP_CDENS[sp];
                    d_mass += mj;
                    d_vol += vj;
                    k_vol += sp_kap_core[sp] * vj;
                }}
            }}
        }};

        auto eval_hydration = [&](
            const thread float* pttn, const thread float* r_ins, const thread float* d_ins,
            thread float* dry4, thread float* wet7, thread float* dens7
        ) {{
            #pragma clang loop unroll(full)
            for (int mode = 0; mode < 4; ++mode) {{
                float dm_s, dv_s, kv_s;
                soluble_sums(pttn, mode, dm_s, dv_s, kv_s);
                float dry_m = RAM2CMR[mode] * cbrt_pos_f32(dv_s / FOUR_PI_3);
                float kap_m = kv_s / (dv_s + CEPSSEC);
                bool act_m = (dry_m > CMINRAD);
                float safe_m = act_m ? dry_m : CMINRAD;
                int ik_m = nearest_idx_f32(kap_m, n_k, k_lo, k_hi);
                int ir_m = nearest_idx_f32(log(METER_PER_CM * safe_m), n_r, r_log_lo, r_log_hi);
                float gf = kappa_growth[th_offset + uint(ir_m * n_k + ik_m)];
                float wet_m = safe_m * gf;
                float cmr_s = CMR2RAM[mode] * safe_m;
                float cmr_w = CMR2RAM[mode] * wet_m;
                float dry_pv = FOUR_PI_3 * (cmr_s * cmr_s * cmr_s);
                float wet_pv = FOUR_PI_3 * (cmr_w * cmr_w * cmr_w);
                float w_mass = wet_pv - dry_pv;
                float dn_m = (dm_s + w_mass) / wet_pv;
                dry4[mode] = dry_m;
                wet7[mode] = act_m ? wet_m : dry_m;
                dens7[mode] = act_m ? dn_m : 1.0f;
            }}
            wet7[4] = r_ins[0]; wet7[5] = r_ins[1]; wet7[6] = r_ins[2];
            dens7[4] = d_ins[0]; dens7[5] = d_ins[1]; dens7[6] = d_ins[2];
        }};

        // 1. Initial properties & hydration.
        float pttn1[18];
        float zero3[3] = {{ 0.0f, 0.0f, 0.0f }};
        float r_ins1[3], d_ins1[3];
        float dry1[4], wet1[7], dens1[7];
        eval_pttn(mass, num, pttn1);
        eval_insol(pttn1, num, zero3, zero3, r_ins1, d_ins1);
        eval_hydration(pttn1, r_ins1, d_ins1, dry1, wet1, dens1);

        // 2. Condensation sink & H2SO4 production/condensation.
        float sink = 0.0f;
        float insol_so4[3] = {{ 0.0f, 0.0f, 0.0f }};
        if (COND_ON != 0) {{
            float tr_ratio = temp / 298.15f;
            float diff_g = 0.073f * (1000.0f / (press * 0.01f)) * (tr_ratio * sqrt(tr_ratio));
            float vel_g = sqrt(8.0f * 8.314e7f * temp / PI_F / 98.0734f);
            float mp = 8.0f * diff_g / PI_F / vel_g;
            float mp2 = mp * mp;
            float fpi_d = 4.0f * PI_F * diff_g;
            float fd = 4.0f * diff_g;
            float msink[7];
            #pragma clang loop unroll(full)
            for (int m = 0; m < 7; ++m) {{
                float rm = wet1[m];
                if (rm > 0.0f) {{
                    float r_p_mp = rm + mp;
                    float r2_mp2 = rm * rm + mp2;
                    float tdist = ((r_p_mp * r_p_mp * r_p_mp - r2_mp2 * sqrt(r2_mp2))
                                   / (3.0f * rm * mp)) - rm;
                    float mod_m = (fpi_d * rm) / (fd / (vel_g * rm * ACCOM[m]) + rm / (rm + tdist));
                    msink[m] = mod_m * num[m];
                }} else {{
                    msink[m] = 0.0f;
                }}
                sink += msink[m];
            }}
            if (sink > 1.0e-10f) {{
                float exp_s = sink * dt;
                float gr_s = neg_expm1_neg_f32(exp_s);
                float p_over_k = prod / sink;
                float unclamped = gas * exp(-exp_s) + p_over_k * gr_s;
                float clear_fin = max(unclamped, 0.0f);
                float clear_cond = (1.0f - cloud) * (
                    (unclamped < 0.0f)
                        ? (gas + prod * dt)
                        : (gas * gr_s + p_over_k * x_plus_expm1_neg_f32(exp_s))
                );
                float cloudy_cond = cloud * (gas + prod * dt);
                float dep[7];
                #pragma clang loop unroll(full)
                for (int m = 0; m < 7; ++m) dep[m] = (msink[m] / sink) * clear_cond;
                const int PREC[7] = {{ 3, 2, 1, 0, 6, 5, 4 }};
                bool rem_c = true;
                #pragma clang loop unroll(full)
                for (int k = 0; k < 7; ++k) {{
                    int idx_p = PREC[k];
                    if (rem_c && msink[idx_p] > 0.0f) {{
                        dep[idx_p] += cloudy_cond;
                        rem_c = false;
                    }}
                }}
                gas = (1.0f - cloud) * clear_fin;
                mass[0] += dep[0]; mass[1] += dep[1]; mass[2] += dep[2]; mass[3] += dep[3];
                insol_so4[0] = dep[4]; insol_so4[1] = dep[5]; insol_so4[2] = dep[6];
            }} else {{
                gas = gas + dt * prod;
            }}
        }}

        // 3. Nucleation (H2SO4/H2O + organic).
        float new_number = 0.0f;
        float delta[18];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 18; ++j) delta[j] = 0.0f;

        if (NUC_SCHEME != 0 || ORG_SCHEME != 0) {{
            float clear_gas = (cloud >= 1.0f) ? 0.0f : ((cloud <= 0.0f) ? gas : (gas / (1.0f - cloud)));
            float snrate = 0.0f, sns = 0.0f;
            if (NUC_SCHEME == 1) {{
                vehkamaeki_f32(temp, rh, clear_gas, snrate, sns);
            }} else if (NUC_SCHEME == 2) {{
                int kl_nt = meta_i[9];
                int kl_nr = meta_i[10];
                int kl_nh = meta_i[11];
                int kl_ni = meta_i[12];
                int kl_nc = meta_i[13];
                const device float* ax_t = kl_axes;
                const device float* ax_r = ax_t + kl_nt;
                const device float* ax_h = ax_r + kl_nr;
                const device float* ax_i = ax_h + kl_nh;
                const device float* ax_c = ax_i + kl_ni;

                float zrh_pct = rh * 100.0f;
                bool set_zero = (temp > ax_t[kl_nt - 1])
                    || (zrh_pct < ax_r[0])
                    || (clear_gas < ax_h[0]);
                sns = 15.0f;
                if (!set_zero) {{
                    float zt_c = clamp(temp, ax_t[0], ax_t[kl_nt - 1]);
                    float zr_c = clamp(zrh_pct, ax_r[0], ax_r[kl_nr - 1]);
                    float zh_c = clamp(clear_gas, ax_h[0], ax_h[kl_nh - 1]);
                    float zi_c = clamp(ipr, ax_i[0], ax_i[kl_ni - 1]);
                    float zc_c = clamp(sink, ax_c[0], ax_c[kl_nc - 1]);

                    int it0 = bracket_axis_f32(ax_t, kl_nt, zt_c);
                    int ir0 = bracket_axis_f32(ax_r, kl_nr, zr_c);
                    int ih0 = bracket_axis_f32(ax_h, kl_nh, zh_c);
                    int ii0 = bracket_axis_f32(ax_i, kl_ni, zi_c);
                    int ic0 = bracket_axis_f32(ax_c, kl_nc, zc_c);

                    float zv = (zt_c - ax_t[it0]) / (ax_t[it0 + 1] - ax_t[it0]);
                    float zw = (zr_c - ax_r[ir0]) / (ax_r[ir0 + 1] - ax_r[ir0]);
                    float zx = (zh_c - ax_h[ih0]) / (ax_h[ih0 + 1] - ax_h[ih0]);
                    float zy = (zi_c - ax_i[ii0]) / (ax_i[ii0 + 1] - ax_i[ii0]);
                    float zz = (zc_c - ax_c[ic0]) / (ax_c[ic0 + 1] - ax_c[ic0]);

                    float zv_ = zv - 1.0f, zw_ = zw - 1.0f, zx_ = zx - 1.0f, zy_ = zy - 1.0f, zz_ = zz - 1.0f;
                    float zvw = zv * zw, zvw_ = zv * zw_, zv_w = zv_ * zw, zv_w_ = zv_ * zw_;
                    float zxy = zx * zy, zxy_ = zx * zy_, zx_y = zx_ * zy, zx_y_ = zx_ * zy_;
                    float zxyz = zxy * zz, zxyz_ = zxy * zz_;
                    float zxy_z = zxy_ * zz, zxy_z_ = zxy_ * zz_;
                    float zx_yz = zx_y * zz, zx_yz_ = zx_y * zz_;
                    float zx_y_z = zx_y_ * zz, zx_y_z_ = zx_y_ * zz_;

                    uint o_i = uint(kl_nc);
                    uint o_h = uint(kl_ni) * o_i;
                    uint o_r = uint(kl_nh) * o_h;
                    uint o_t = uint(kl_nr) * o_r;
                    uint base = uint(it0) * o_t + uint(ir0) * o_r + uint(ih0) * o_h + uint(ii0) * o_i + uint(ic0);
                    uint o_tr = o_t + o_r;
                    uint o_hi = o_h + o_i;

                    float ppfr =
                        - (zv_w_ * zx_y_z_) * kl_pfr[base]
                        + (zv_w_ * zx_y_z)  * kl_pfr[base + 1]
                        + (zv_w_ * zx_yz_)  * kl_pfr[base + o_i]
                        - (zv_w_ * zx_yz)   * kl_pfr[base + o_i + 1]
                        + (zv_w_ * zxy_z_)  * kl_pfr[base + o_h]
                        - (zv_w_ * zxy_z)   * kl_pfr[base + o_h + 1]
                        - (zv_w_ * zxyz_)   * kl_pfr[base + o_hi]
                        + (zv_w_ * zxyz)    * kl_pfr[base + o_hi + 1]
                        + (zv_w  * zx_y_z_) * kl_pfr[base + o_r]
                        - (zv_w  * zx_y_z)  * kl_pfr[base + o_r + 1]
                        - (zv_w  * zx_yz_)  * kl_pfr[base + o_r + o_i]
                        + (zv_w  * zx_yz)   * kl_pfr[base + o_r + o_i + 1]
                        - (zv_w  * zxy_z_)  * kl_pfr[base + o_r + o_h]
                        + (zv_w  * zxy_z)   * kl_pfr[base + o_r + o_h + 1]
                        + (zv_w  * zxyz_)   * kl_pfr[base + o_r + o_hi]
                        - (zv_w  * zxyz)    * kl_pfr[base + o_r + o_hi + 1]
                        + (zvw_  * zx_y_z_) * kl_pfr[base + o_t]
                        - (zvw_  * zx_y_z)  * kl_pfr[base + o_t + 1]
                        - (zvw_  * zx_yz_)  * kl_pfr[base + o_t + o_i]
                        + (zvw_  * zx_yz)   * kl_pfr[base + o_t + o_i + 1]
                        - (zvw_  * zxy_z_)  * kl_pfr[base + o_t + o_h]
                        + (zvw_  * zxy_z)   * kl_pfr[base + o_t + o_h + 1]
                        + (zvw_  * zxyz_)   * kl_pfr[base + o_t + o_hi]
                        - (zvw_  * zxyz)    * kl_pfr[base + o_t + o_hi + 1]
                        - (zvw   * zx_y_z_) * kl_pfr[base + o_tr]
                        + (zvw   * zx_y_z)  * kl_pfr[base + o_tr + 1]
                        + (zvw   * zx_yz_)  * kl_pfr[base + o_tr + o_i]
                        - (zvw   * zx_yz)   * kl_pfr[base + o_tr + o_i + 1]
                        + (zvw   * zxy_z_)  * kl_pfr[base + o_tr + o_h]
                        - (zvw   * zxy_z)   * kl_pfr[base + o_tr + o_h + 1]
                        - (zvw   * zxyz_)   * kl_pfr[base + o_tr + o_hi]
                        + (zvw   * zxyz)    * kl_pfr[base + o_tr + o_hi + 1];
                    snrate = exp(ppfr);
                }}
            }}
            float onrate = 0.0f, ons = 0.0f;
            if (ORG_SCHEME == 1 && in_pbl) {{
                onrate = 1.0e-6f * clear_gas * forest;
                ons = 1.0f;
            }} else if (ORG_SCHEME == 2 && in_pbl) {{
                onrate = 3.86e-13f * clear_gas * clear_gas * forest;
                ons = 2.0f;
            }}
            float tot_rate = snrate + onrate;
            if (tot_rate > EPS_DP) {{
                float loss = sns * snrate + ons * onrate;
                float consumed = (dt * loss) / (1.0f + dt * sink);
                float clear_fin = min(max(clear_gas - consumed, 0.0f), clear_gas);
                float dlt_g = min(max(consumed, 0.0f), clear_gas) * (1.0f - cloud);
                float outside = (cloud >= 1.0f) ? gas : ((cloud <= 0.0f) ? (gas * cloud) : 0.0f);
                gas = outside + clear_fin * (1.0f - cloud);
                new_number = (dlt_g * tot_rate) / loss;
                delta[0] = dlt_g;
            }}
        }}

        // 4. Coagulation & monolayer coating (_dnum_all_soa).
        if (NUC_SCHEME != 0 || ORG_SCHEME != 0 || COAG_ON != 0) {{
            float crtcst[3];
            #pragma clang loop unroll(full)
            for (int m_i = 0; m_i < 3; ++m_i) {{
                float ras = wet1[4 + m_i] * CMR2RAS_INSOL[m_i];
                crtcst[m_i] = (4.0f * PI_F * ras * ras) / 2.39e-15f * coat_thresh;
            }}

            float zso4_5, zso4_6, zso4_7, basis_5;
            if (COAG_ON != 0) {{
                float fpath = 2.251e-3f * temp / press;
                float visc = 1.827e-4f * pow(temp / 291.15f, 0.74f);
                float therm = (1.38e-16f / (6.0f * PI_F)) * temp / visc;
                float vel_num = (8.0f * 1.38e-16f / PI_F) * temp;
                const float SQRT2 = 1.41421356f;

                bool act_c[7];
                float r_c[7], vsq_c[7], diff_c[7], jsq_c[7];
                #pragma clang loop unroll(full)
                for (int m = 0; m < 7; ++m) {{
                    bool ac = (num[m] > CMIN_AERNL) && (wet1[m] > CMINRAD) && (dens1[m] > CMINRHO);
                    act_c[m] = ac;
                    float rm = ac ? wet1[m] : 1.0f;
                    float rhm = ac ? dens1[m] : 1.0f;
                    float vm = FOUR_PI_3 * (rm * rm * rm);
                    float vqm = vel_num / (vm * rhm);
                    float kn = 0.5f * fpath / rm;
                    float dm_c = therm * (1.0f + kn * 2.492f + kn * 0.84f * exp(-0.43f / kn)) / rm;
                    float dist = (8.0f / PI_F) * dm_c / sqrt(vqm);
                    float diam = 2.0f * rm;
                    float d_p_d = diam + dist;
                    float d2_d2 = diam * diam + dist * dist;
                    float jmp = (((d_p_d * d_p_d * d_p_d - d2_d2 * sqrt(d2_d2))
                                  / (6.0f * rm * dist)) - diam) * SQRT2;
                    r_c[m] = rm; vsq_c[m] = vqm; diff_c[m] = dm_c; jsq_c[m] = jmp * jmp;
                }}

                const int PAIRS_I[16] = {{ 0,0,0,0,0,0,0, 1,1,1,1,1,1, 2,2, 4 }};
                const int PAIRS_J[16] = {{ 0,1,2,3,4,5,6, 1,2,3,4,5,6, 2,4, 4 }};
                float k_coa[16];
                #pragma clang loop unroll(full)
                for (int p = 0; p < 16; ++p) {{
                    int pi = PAIRS_I[p], pj = PAIRS_J[p];
                    if (act_c[pi] && act_c[pj]) {{
                        float av_r = EPS_DP + 0.5f * (r_c[pi] + r_c[pj]);
                        float vel_p = sqrt(vsq_c[pi] + vsq_c[pj]);
                        float av_d = 0.5f * (diff_c[pi] + diff_c[pj]);
                        float jmp_p = sqrt(jsq_c[pi] + jsq_c[pj]);
                        float cont = (16.0f * PI_F) * av_d * av_r;
                        float res = 4.0f * av_d / (vel_p * av_r) + av_r / (av_r + 0.5f * jmp_p);
                        k_coa[p] = cont / res;
                    }} else {{
                        k_coa[p] = 0.0f;
                    }}
                }}

                float a0 = 0.5f * k_coa[0], a1 = 0.5f * k_coa[7], a2 = 0.5f * k_coa[13], a4 = 0.5f * k_coa[15];
                float f1[6];
                float b1 = 0.0f;
                #pragma clang loop unroll(full)
                for (int idx = 0; idx < 6; ++idx) {{
                    f1[idx] = k_coa[1 + idx] * num[1 + idx];
                    b1 += f1[idx];
                }}
                float f2_1 = k_coa[8] * num[2], f2_2 = k_coa[9] * num[3], f2_4 = k_coa[11] * num[5], f2_5 = k_coa[12] * num[6];
                float f5_1 = k_coa[10] * num[1], f5_2 = k_coa[14] * num[2];
                float b2 = f2_1 + f2_2 + f2_4 + f2_5;
                float b5 = f5_1 + f5_2;

                float sb1 = (b1 > 0.0f) ? b1 : 1.0f;
                float sb2 = (b2 > 0.0f) ? b2 : 1.0f;
                float sb5 = (b5 > 0.0f) ? b5 : 1.0f;
                float pbf1[6];
                #pragma clang loop unroll(full)
                for (int idx = 0; idx < 6; ++idx) pbf1[idx] = f1[idx] / sb1;
                float pbf2_1 = f2_1 / sb2, pbf2_2 = f2_2 / sb2, pbf2_4 = f2_4 / sb2, pbf2_5 = f2_5 / sb2;
                float pbf5_1 = f5_1 / sb5, pbf5_2 = f5_2 / sb5;

                // Section 1: KI (mode 4)
                float num4 = num[4];
                bool gate4 = (num4 > CMIN_AERNL) && ((a4 >= ZMIN_COAG) || (b5 >= ZMIN_COAG));
                float new4, intra4, inter4;
                decay_no_source_f32(num4, a4, b5, dt, new4, intra4, inter4);
                float zanli4 = gate4 ? inter4 : 0.0f;
                float zansq4 = gate4 ? intra4 : 0.0f;
                float zaernt4 = gate4 ? new4 : num4;
                float ki_fac = zaernt4 + zansq4;
                if (gate4) {{
                    mass[7] = ki_fac * pttn1[7] * 1.0e12f;
                    mass[11] = ki_fac * pttn1[11] * 1.0e12f;
                    num[4] = zaernt4;
                    delta[4] = pbf5_1 * zanli4 * pttn1[7] * 1.0e12f;
                    delta[8] = pbf5_1 * zanli4 * pttn1[11] * 1.0e12f;
                    delta[5] = pbf5_2 * zanli4 * pttn1[7] * 1.0e12f;
                    delta[9] = pbf5_2 * zanli4 * pttn1[11] * 1.0e12f;
                }}

                // Section 2: NS, KS, AS
                float zansum0 = num[0] + new_number;
                float za4sum0 = mass[0] + delta[0];
                bool suff0 = (zansum0 > CMIN_AERNL);
                bool gate0 = suff0 && ((a0 >= ZMIN_COAG) || (b1 >= ZMIN_COAG));
                float za4av0 = suff0 ? (za4sum0 / zansum0) : 0.0f;
                float new0, intra0, inter0;
                decay_with_source_f32(zansum0, num[0], a0, b1, new_number, dt, new0, intra0, inter0);
                float zaernt0 = gate0 ? new0 : zansum0;
                float zansq0 = gate0 ? intra0 : 0.0f;
                float zanli0 = gate0 ? inter0 : 0.0f;

                float zansum1 = num[1];
                bool suff1 = (zansum1 > CMIN_AERNL);
                bool gate1 = suff1 && ((a1 >= ZMIN_COAG) || (b2 >= ZMIN_COAG));
                float za4av1 = suff1 ? (mass[1] / zansum1) : 0.0f;
                float new1, intra1, inter1;
                decay_no_source_f32(zansum1, a1, b2, dt, new1, intra1, inter1);
                float zaernt1 = gate1 ? new1 : zansum1;
                float zansq1 = gate1 ? intra1 : 0.0f;
                float zanli1 = gate1 ? inter1 : 0.0f;

                float zansum2 = num[2];
                bool suff2 = (zansum2 > CMIN_AERNL);
                bool gate2 = suff2 && (a2 >= ZMIN_COAG);
                float za4av2 = suff2 ? (mass[2] / zansum2) : 0.0f;
                float ib2 = 1.0f + zansum2 * a2 * dt;
                float new2 = zansum2 / ib2;
                float intra2 = zansum2 * (zansum2 * a2 * dt) / ib2;
                float zaernt2 = gate2 ? new2 : zansum2;
                float zansq2 = gate2 ? intra2 : 0.0f;

                // 2.2.3 mixed coagulation correction
                float zaerni = num[4] + num[5] + num[6];
                float zaerns = zansum0 + num[1];
                float ztotn = zaerns + zaerni;
                if ((zanli0 > 0.0f) && (zaerns > zaerni) && (zaerni > EPS_DP)) {{
                    float a0dt = a0 * dt;
                    float pair_m = 2.0f * zaerni / (2.0f + a0dt * zaerni);
                    float sol_m = a0dt * zaerns / (2.0f + a0dt * zaerns);
                    float tot_m = (4.0f + a0dt * ztotn) / (2.0f + a0dt * ztotn);
                    float zanytnm = min((zaerni > 1.0f) ? (sol_m * pair_m * tot_m) : pair_m, zaerni);
                    float aml5 = (num[4] / zaerni) * zanytnm * crtcst[0];
                    float aml6 = (num[5] / zaerni) * zanytnm * crtcst[1];
                    float aml7 = (num[6] / zaerni) * zanytnm * crtcst[2];
                    float ztloss = 0.0f;
                    if (za4av0 > 0.0f) {{
                        ztloss = min((aml5 + aml6 + aml7) / za4av0, zansq0 * 0.95f);
                    }}
                    float den_mix = zanli0 + ztloss;
                    if (den_mix != 0.0f) {{
                        float ofac = zanli0 / den_mix;
                        float nfac = ztloss / den_mix;
                        float p1_s[6] = {{
                            pbf1[0] * ofac,
                            pbf1[1] * ofac,
                            pbf1[2] * ofac,
                            pbf1[3] * ofac + (nfac * num[4]) / zaerni,
                            pbf1[4] * ofac + (nfac * num[5]) / zaerni,
                            pbf1[5] * ofac + (nfac * num[6]) / zaerni
                        }};
                        float zbftot = p1_s[0] + p1_s[1] + p1_s[2] + p1_s[3] + p1_s[4] + p1_s[5];
                        bool has_zb = fabs(zbftot) > EPS_DP;
                        #pragma clang loop unroll(full)
                        for (int idx = 0; idx < 6; ++idx) {{
                            pbf1[idx] = has_zb ? (p1_s[idx] / zbftot) : 0.0f;
                        }}
                    }}
                    zanli0 += ztloss;
                    zansq0 -= ztloss;
                }}

                if (suff0) {{
                    mass[0] = gate0 ? ((zaernt0 + zansq0) * za4av0) : za4sum0;
                    num[0] = gate0 ? zaernt0 : zansum0;
                }}
                if (gate1) {{
                    float s1 = zaernt1 + zansq1;
                    mass[1] = s1 * za4av1;
                    num[1] = zaernt1;
                    mass[4] = (s1 * 1.0e12f) * pttn1[4];
                    mass[8] = (s1 * 1.0e12f) * pttn1[8];
                }}
                if (gate2) {{
                    float s2 = zaernt2 + zansq2;
                    mass[2] = s2 * za4av2;
                    num[2] = zaernt2;
                    mass[5] = (s2 * 1.0e12f) * pttn1[5];
                    mass[9] = (s2 * 1.0e12f) * pttn1[9];
                }}
                if (gate0) {{
                    delta[1] = (pbf1[0] + pbf1[3]) * zanli0 * za4av0;
                    delta[2] = (pbf1[1] + pbf1[4]) * zanli0 * za4av0;
                    delta[3] = (pbf1[2] + pbf1[5]) * zanli0 * za4av0;
                }}
                if (gate1) {{
                    float zbcm = pttn1[4] * zanli1 * 1.0e12f;
                    float zocm = pttn1[8] * zanli1 * 1.0e12f;
                    float f_as = pbf2_1 + pbf2_4;
                    float f_cs = pbf2_2 + pbf2_5;
                    delta[2] += f_as * zanli1 * za4av1;
                    delta[5] += f_as * zbcm;
                    delta[9] += f_as * zocm;
                    delta[3] += f_cs * zanli1 * za4av1;
                    delta[6] += f_cs * zbcm;
                    delta[10] += f_cs * zocm;
                }}
                zso4_5 = zanli0 * pbf1[3] * za4av0 + insol_so4[0];
                zso4_6 = zanli0 * pbf1[4] * za4av0 + zanli1 * pbf2_4 * za4av1 + insol_so4[1];
                zso4_7 = zanli0 * pbf1[5] * za4av0 + zanli1 * pbf2_5 * za4av1 + insol_so4[2];
                basis_5 = gate4 ? ki_fac : num[4];
            }} else {{
                float zansum0 = num[0] + new_number;
                float za4sum0 = mass[0] + delta[0];
                if (zansum0 > CMIN_AERNL) {{
                    mass[0] = za4sum0;
                    num[0] = zansum0;
                }}
                zso4_5 = insol_so4[0]; zso4_6 = insol_so4[1]; zso4_7 = insol_so4[2];
                basis_5 = num[4];
            }}

            // m7_concoag ageing
            float zc5 = ((num[4] >= CMIN_AERNL) && (crtcst[0] > EPS_DP)) ? min(num[4], zso4_5 / crtcst[0]) : 0.0f;
            float zc6 = ((num[5] >= CMIN_AERNL) && (crtcst[1] > EPS_DP)) ? min(num[5], zso4_6 / crtcst[1]) : 0.0f;
            float zc7 = ((num[6] >= CMIN_AERNL) && (crtcst[2] > EPS_DP)) ? min(num[6], zso4_7 / crtcst[2]) : 0.0f;
            float basis_6 = num[5], basis_7 = num[6];
            num[1] += zc5; num[4] -= zc5;
            num[2] += zc6; num[5] -= zc6;
            num[3] += zc7; num[6] -= zc7;

            delta[1] += insol_so4[0];
            if (pttn1[7] > 0.0f)  mass[7]  = (basis_5 - zc5) * pttn1[7]  * 1.0e12f;
            if (pttn1[11] > 0.0f) mass[11] = (basis_5 - zc5) * pttn1[11] * 1.0e12f;
            delta[4] += zc5 * 1.0e12f * pttn1[7];
            delta[8] += zc5 * 1.0e12f * pttn1[11];

            delta[2] += insol_so4[1];
            if (pttn1[16] > 0.0f) mass[16] = (basis_6 - zc6) * pttn1[16] * 1.0e12f;
            delta[14] += zc6 * 1.0e12f * pttn1[16];

            delta[3] += insol_so4[2];
            if (pttn1[17] > 0.0f) mass[17] = (basis_7 - zc7) * pttn1[17] * 1.0e12f;
            delta[15] += zc7 * 1.0e12f * pttn1[17];

            const int SEC4_MASK[18] = {{ 0,1,1,1, 1,1,1,1, 1,1,1,1, 0,0, 1,1,1,1 }};
            #pragma clang loop unroll(full)
            for (int j = 0; j < 18; ++j) {{
                if (SEC4_MASK[j] != 0) mass[j] += delta[j];
            }}
        }}

        // 5. Upward modal redistribution (_repartition_all_soa).
        if (COND_ON != 0 || COAG_ON != 0) {{
            float pttn_mid[18];
            eval_pttn(mass, num, pttn_mid);
            float fn_stay[3], fm_stay[3], fn_lv[3], fm_lv[3];
            #pragma clang loop unroll(full)
            for (int md = 0; md < 3; ++md) {{
                float dm_s, dv_s, kv_s;
                soluble_sums(pttn_mid, md, dm_s, dv_s, kv_s);
                float r_dry_mid = RAM2CMR[md] * cbrt_pos_f32(dv_s / FOUR_PI_3);

                float tot_m = 0.0f, tot_v = 0.0f;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 18; ++j) {{
                    if (COMP_MODE[j] == md) {{
                        int sp = COMP_SPEC[j];
                        float mf = (sp == 0) ? ZFACSO4M : 1.0e-12f;
                        float vf = (sp == 0) ? ZFACSO4V : (1.0e-12f / SP_CDENS[sp]);
                        tot_m += mf * mass[j];
                        tot_v += vf * mass[j];
                    }}
                }}
                float lower = MODE_BOUNDS[md], upper = MODE_BOUNDS[md + 1];
                float avg_r = sqrt(lower * upper) * CMR2RAM[md];
                float nm_v = num[md];
                bool act_r = (nm_v > CMIN_AERNL) && (r_dry_mid > CMINRAD) && (tot_v > 0.0f);
                float dens_r = act_r ? (tot_m / tot_v) : 0.0f;
                float pmass = act_r ? (tot_m / nm_v) : 0.0f;
                float tmass = FOUR_PI_3 * (avg_r * avg_r * avg_r) * dens_r;
                float umass = FOUR_PI_3 * (upper * upper * upper) * dens_r;
                act_r = act_r && (pmass > tmass);

                float stay_n = 1.0f, stay_m = 1.0f;
                if (act_r) {{
                    float z = log(upper / r_dry_mid) / SIGMA_LOG[md];
                    float cdf = m7_cdf_f32(z);
                    stay_n = (r_dry_mid > upper * 10.0f) ? 0.0f : ((cdf > EPS_DP) ? cdf : 1.0f);
                    float tr_n = (1.0f - stay_n) * nm_v;
                    if (tot_m > 0.0f && nm_v > 0.0f && tr_n > 0.0f) {{
                        float rem_m = max(stay_n * nm_v * tmass, 0.0f);
                        float tr_m = tot_m - rem_m;
                        stay_m = rem_m / tot_m;
                        if ((tr_m / tr_n) < umass) {{
                            stay_n = 1.0f - (tr_m / umass) / nm_v;
                        }}
                    }} else {{
                        stay_n = 1.0f;
                        stay_m = 1.0f;
                    }}
                }}
                fn_stay[md] = stay_n; fm_stay[md] = stay_m;
                fn_lv[md] = 1.0f - stay_n; fm_lv[md] = 1.0f - stay_m;
            }}
            float n0_o = num[0], n1_o = num[1], n2_o = num[2], n3_o = num[3];
            num[0] = n0_o * fn_stay[0];
            num[1] = n1_o * fn_stay[1] + n0_o * fn_lv[0];
            num[2] = n2_o * fn_stay[2] + n1_o * fn_lv[1];
            num[3] = n3_o + n2_o * fn_lv[2];

            const int SRC_OF[18] = {{ -1, 0, 1, 2,  -1, 4, 5, -1,  -1, 8, 9, -1,  -1, 12,  -1, 14, -1, -1 }};
            float m_orig[18];
            #pragma clang loop unroll(full)
            for (int j = 0; j < 18; ++j) m_orig[j] = mass[j];
            #pragma clang loop unroll(full)
            for (int j = 0; j < 18; ++j) {{
                int md = COMP_MODE[j];
                float v = (md < 3) ? (m_orig[j] * fm_stay[md]) : m_orig[j];
                int src = SRC_OF[j];
                if (src >= 0) {{
                    v += m_orig[src] * fm_lv[COMP_MODE[src]];
                }}
                mass[j] = v;
            }}
        }}

        // 6. Final properties & hydration.
        float pttn_fin[18], r_ins_fin[3], d_ins_fin[3], dry_fin[4], wet_fin[7], dens_fin[7];
        eval_pttn(mass, num, pttn_fin);
        eval_insol(pttn_fin, num, r_ins1, d_ins1, r_ins_fin, d_ins_fin);
        eval_hydration(pttn_fin, r_ins_fin, d_ins_fin, dry_fin, wet_fin, dens_fin);

        float new_mass_mmr[18];
        float new_num_mmr[7];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {{
            new_mass_mmr[j] = (mass[j] * mw_so4_g) / rho_avo;
        }}
        #pragma clang loop unroll(full)
        for (int j = 4; j < 18; ++j) {{
            new_mass_mmr[j] = mass[j] / oth_to_nat;
        }}
        #pragma clang loop unroll(full)
        for (int m = 0; m < 7; ++m) {{
            new_num_mmr[m] = num[m] / num_to_nat;
        }}
        float new_h2so4 = (gas * mw_h2so4_g) / rho_avo;

        // JamAerosolState: (r_dry, r_wet, rho, kappa, mass, number), each (7, ncell).
        #pragma clang loop unroll(full)
        for (int m = 0; m < 7; ++m) {{
            float w_m = wet_fin[m] * 1.0e-2f;
            float d_m = (m < 4) ? (dry_fin[m] * 1.0e-2f) : w_m;
            float rh_m = dens_fin[m] * 1.0e3f;
            float tot_mm = 0.0f, tot_vv = 0.0f, vk_sum = 0.0f;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 18; ++j) {{
                if (COMP_MODE[j] == m) {{
                    int sp = COMP_SPEC[j];
                    float dens_si = spec_props[sp];
                    float hyg_si = spec_props[5 + sp];
                    float mj = new_mass_mmr[j];
                    float vj = mj / dens_si;
                    tot_mm += mj;
                    tot_vv += vj;
                    vk_sum += vj * hyg_si;
                }}
            }}
            float kap_si = (tot_vv > TINY_M7_VOL) ? (vk_sum / tot_vv) : 0.0f;
            jam_out[uint((0 * 7 + m)) * ncell + c_idx] = d_m;
            jam_out[uint((1 * 7 + m)) * ncell + c_idx] = w_m;
            jam_out[uint((2 * 7 + m)) * ncell + c_idx] = rh_m;
            jam_out[uint((3 * 7 + m)) * ncell + c_idx] = kap_si;
            jam_out[uint((4 * 7 + m)) * ncell + c_idx] = tot_mm;
            jam_out[uint((5 * 7 + m)) * ncell + c_idx] = new_num_mmr[m];
        }}
    """.replace("{{", "{").replace("}}", "}")


def _get_m7_kernel(coag_on: int, cond_on: int, nuc_scheme: int, org_scheme: int):
    key = ("m7_standalone", coag_on, cond_on, nuc_scheme, org_scheme)
    kern = _KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    src = (
        _m7_common_decls(coag_on, cond_on, nuc_scheme, org_scheme)
        + """
        uint c_idx = thread_position_in_grid.x;
        uint ncell = uint(meta_i[0]);
        if (c_idx >= ncell) return;

        int n_r = meta_i[1];
        int n_t = meta_i[2];
        int n_rh = meta_i[3];
        int n_k = meta_i[4];

        float dt = params_f[0];
        float inv_dt = 1.0f / dt;
        float mw_so4_g = params_f[1];
        float mw_h2so4_g = params_f[2];
        float so4_kappa_core = params_f[3];
        float coat_thresh = params_f[4];
        float r_log_lo = params_f[5];
        float r_log_hi = params_f[6];
        float t_lo = params_f[7];
        float t_hi = params_f[8];
        float k_lo = params_f[9];
        float k_hi = params_f[10];
        float rh_0 = params_f[11];
        float rh_1 = params_f[12];
        float rh_2 = params_f[13];

        float sp_kap_core[5] = { so4_kappa_core, 0.0f, 0.06f, 1.0f, 0.0f };

        float rho = env_in[0 * ncell + c_idx];
        float temp = env_in[1 * ncell + c_idx];
        float press = env_in[2 * ncell + c_idx];
        float rh = env_in[3 * ncell + c_idx];
        float cloud = env_in[4 * ncell + c_idx];
        float forest = env_in[5 * ncell + c_idx];
        bool in_pbl = (env_in[6 * ncell + c_idx] > 0.5f);
        float ipr = env_in[7 * ncell + c_idx];

        float mass_mmr_in[18];
        float num_mmr_in[7];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 18; ++j) {
            mass_mmr_in[j] = tr_in[uint(j) * ncell + c_idx];
        }
        #pragma clang loop unroll(full)
        for (int m = 0; m < 7; ++m) {
            num_mmr_in[m] = tr_in[uint(18 + m) * ncell + c_idx];
        }
        float h2so4_0 = tr_in[25 * ncell + c_idx];
        float h2so4_run = tr_in[26 * ncell + c_idx];
        """
        + _m7_core_body()
        + """
        #pragma clang loop unroll(full)
        for (int j = 0; j < 18; ++j) {
            tend_out[uint(j) * ncell + c_idx] = (new_mass_mmr[j] - mass_mmr_in[j]) * inv_dt;
        }
        #pragma clang loop unroll(full)
        for (int m = 0; m < 7; ++m) {
            tend_out[uint(18 + m) * ncell + c_idx] = (new_num_mmr[m] - num_mmr_in[m]) * inv_dt;
        }
        tend_out[25 * ncell + c_idx] = (new_h2so4 - h2so4_0) * inv_dt - h2so4_run;
        """
    )
    kern = mx.fast.metal_kernel(
        name=f"m7_step_c{coag_on}_d{cond_on}_n{nuc_scheme}_o{org_scheme}",
        input_names=[
            "meta_i",
            "params_f",
            "spec_props",
            "tr_in",
            "env_in",
            "kappa_growth",
            "kl_axes",
            "kl_pfr",
        ],
        output_names=["tend_out", "jam_out"],
        header=_HEADER,
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def _get_spec_props_mx(spec_props_np: np.ndarray) -> Any:
    b = spec_props_np.tobytes()
    cached = _SPEC_PROPS_CACHE.get(b)
    if cached is not None:
        return cached
    arr_mx = mx.array(spec_props_np.astype(np.float32, copy=False))
    mx.eval(arr_mx)
    _SPEC_PROPS_CACHE[b] = arr_mx
    return arr_mx


def _get_1d_static_mx(tag: str, obj: Any, ncols: int) -> Any:
    key = (tag, ncols)
    cached = _ONE_D_MX_CACHE.get(key)
    if cached is not None and cached[0] is obj and cached[1] == ncols:
        return cached[2]
    np_a = np.array(obj, copy=False).reshape(ncols)
    if np_a.dtype != np.float32:
        np_a = np_a.astype(np.float32)
    arr_mx = mx.array(np_a)
    mx.eval(arr_mx)
    _ONE_D_MX_CACHE[key] = (obj, ncols, arr_mx)
    return arr_mx


def _get_gcr_table_mx(gcr_table: Any) -> tuple[np.ndarray, Any]:
    gid = id(gcr_table)
    cached = _GCR_TABLE_CACHE.get(gid)
    if cached is not None and cached[0] is gcr_table:
        return cached[1], cached[2]
    vcr_np = np.asarray(gcr_table[0], dtype=np.float32).reshape(-1)
    mcd_np = np.asarray(gcr_table[1], dtype=np.float32).reshape(-1)
    smin_np = np.asarray(gcr_table[2], dtype=np.float32).reshape(-1)
    smax_np = np.asarray(gcr_table[3], dtype=np.float32).reshape(-1)
    packed_mx = mx.array(np.concatenate([mcd_np, smin_np, smax_np], axis=0))
    mx.eval(packed_mx)
    _GCR_TABLE_CACHE[gid] = (gcr_table, vcr_np, packed_mx)
    return vcr_np, packed_mx


def _get_gcr_horiz_mx(
    lat_in: Any,
    lon_in: Any,
    year_f: float,
    doy_f: float,
    vcr_np: np.ndarray,
    ncols: int,
) -> tuple[Any, Any]:
    key = (id(lat_in), id(lon_in), id(vcr_np), ncols, float(year_f), float(doy_f))
    cached = _GCR_HORIZ_CACHE.get(key)
    if (
        cached is not None
        and cached[0] is lat_in
        and cached[1] is lon_in
        and cached[2] is vcr_np
    ):
        return cached[3], cached[4]

    epoch_years = np.array(
        (1965.0, 1970.0, 1975.0, 1980.0, 1985.0, 1990.0, 1995.0, 2000.0, 2005.0),
        dtype=np.float32,
    )
    g2_tab = np.array(
        (-30334.0, -30220.0, -30100.0, -29992.0, -29873.0, -29775.0, -29692.0, -29619.4, -29556.8),
        dtype=np.float32,
    )
    g3_tab = np.array(
        (-2119.0, -2068.0, -2013.0, -1956.0, -1905.0, -1848.0, -1784.0, -1728.2, -1671.8),
        dtype=np.float32,
    )
    h3_tab = np.array(
        (5776.0, 5737.0, 5675.0, 5604.0, 5500.0, 5406.0, 5306.0, 5186.1, 5080.0),
        dtype=np.float32,
    )
    iy = np.float32(np.clip(np.float32(year_f), 1965.0, 2010.0))
    t_ep = np.float32(iy + (np.float32(doy_f) - np.float32(1.0)) / np.float32(365.25))
    bucket = int(np.clip(np.floor((iy - np.float32(1965.0)) / np.float32(5.0)), 0, 7))
    f2 = np.float32((t_ep - epoch_years[bucket]) / np.float32(5.0))
    f1 = np.float32(np.float32(1.0) - f2)
    if iy >= np.float32(2005.0):
        dt_ep = np.float32(t_ep - np.float32(2005.0))
        g2 = np.float32(g2_tab[-1] + np.float32(8.8) * dt_ep)
        g3 = np.float32(g3_tab[-1] + np.float32(10.8) * dt_ep)
        h3 = np.float32(h3_tab[-1] + np.float32(-21.3) * dt_ep)
    else:
        g2 = np.float32(g2_tab[bucket] * f1 + g2_tab[bucket + 1] * f2)
        g3 = np.float32(g3_tab[bucket] * f1 + g3_tab[bucket + 1] * f2)
        h3 = np.float32(h3_tab[bucket] * f1 + h3_tab[bucket + 1] * f2)

    g10 = np.float32(-g2)
    g11 = g3
    h11 = h3
    sq = np.float32(g11 * g11 + h11 * h11)
    sqq = np.float32(np.sqrt(sq))
    sqr = np.float32(np.sqrt(g10 * g10 + sq))
    sl0 = np.float32(-h11 / sqq)
    cl0 = np.float32(-g11 / sqq)
    st0 = np.float32(sqq / sqr)
    ct0 = np.float32(g10 / sqr)
    stcl = np.float32(st0 * cl0)
    stsl = np.float32(st0 * sl0)
    ctsl = np.float32(ct0 * sl0)
    ctcl = np.float32(ct0 * cl0)

    lat_rad = np.array(lat_in, copy=False).reshape(ncols).astype(np.float32, copy=False)
    lon_rad = np.array(lon_in, copy=False).reshape(ncols).astype(np.float32, copy=False)
    pi32 = np.float32(np.pi)
    lat_deg = lat_rad * np.float32(180.0 / np.pi)
    lon_deg = lon_rad * np.float32(180.0 / np.pi)
    theta = pi32 * (np.float32(0.5) - lat_deg / np.float32(180.0))
    phi = pi32 * lon_deg / np.float32(180.0)
    sq_th = np.sin(theta)
    xgeo = sq_th * np.cos(phi)
    ygeo = sq_th * np.sin(phi)
    zgeo = np.cos(theta)
    xmag = xgeo * ctcl + ygeo * ctsl - zgeo * st0
    ymag = ygeo * cl0 - xgeo * sl0
    zmag = xgeo * stcl + ygeo * stsl + zgeo * ct0
    sq2 = xmag * xmag + ymag * ymag
    on_axis = sq2 == np.float32(0.0)
    sq2_safe = np.where(on_axis, np.float32(1.0), sq2)
    mag_theta = np.where(
        on_axis,
        np.where(zmag < np.float32(0.0), pi32, np.float32(0.0)),
        np.arctan2(np.sqrt(sq2_safe), zmag),
    )
    mag_lat = np.float32(180.0) * (np.float32(0.5) - mag_theta / pi32)
    cos_m = np.cos(pi32 * mag_lat / np.float32(180.0))
    cos_m2 = cos_m * cos_m
    zvcr = np.float32(14.9) * (cos_m2 * cos_m2)
    zvcr = np.clip(zvcr, vcr_np[0], vcr_np[-1])
    ivcr0 = np.clip(
        np.searchsorted(vcr_np, zvcr, side="right") - 1, 0, len(vcr_np) - 2
    ).astype(np.int32)
    zv = ((zvcr - vcr_np[ivcr0]) / (vcr_np[ivcr0 + 1] - vcr_np[ivcr0])).astype(
        np.float32
    )
    ivcr0_mx = mx.array(ivcr0)
    zv_mx = mx.array(zv)
    mx.eval(ivcr0_mx, zv_mx)
    if len(_GCR_HORIZ_CACHE) >= 8:
        _GCR_HORIZ_CACHE.clear()
    _GCR_HORIZ_CACHE[key] = (lat_in, lon_in, vcr_np, ivcr0_mx, zv_mx)
    return ivcr0_mx, zv_mx


def _m7_pbl_1d_mlx(
    *,
    tp_mx: Any,
    q_mx: Any,
    geop_mx: Any,
    coriolis_1d_mx: Any,
    ustar_1d_mx: Any | None,
    orog_1d_mx: Any | None,
    grav_f: float,
    cpd_f: float,
    vtmpc2_f: float,
) -> Any:
    nlev, ncols = (int(d) for d in q_mx.shape)
    has_vdiff = ustar_1d_mx is not None
    has_orog = orog_1d_mx is not None
    key = ("m7_pbl_1d", nlev, has_vdiff, has_orog)
    kern = _KERNEL_CACHE.get(key)
    if kern is None:
        in_names = ["meta_i", "params_pbl", "tp_in", "q_in", "geop_in", "coriolis_1d"]
        if has_vdiff:
            in_names.append("ustar_1d")
        if has_orog:
            in_names.append("orog_1d")
        orog_expr = "(grav * orog_1d[col])" if has_orog else "0.0f"
        ustar_expr = "ustar_1d[col]" if has_vdiff else "0.0f"
        src = f"""
            const int NLEV = {nlev};
            uint col = thread_position_in_grid.x;
            uint ncols = uint(meta_i[0]);
            if (col >= ncols) return;

            float grav = params_pbl[0];
            float inv_grav = 1.0f / grav;
            float cpd = params_pbl[1];
            float vtmpc2 = params_pbl[2];

            float orog_g = {orog_expr};
            float ustar = {ustar_expr};
            float zcor = max(fabs(coriolis_1d[col]), 5.0e-5f);

            uint bot = uint(NLEV - 1) * ncols + col;
            float geop_bot = geop_in[bot] - orog_g;
            float dse_bot = geop_bot + tp_in[bot] * cpd * (1.0f + vtmpc2 * q_in[bot]);
            float h_top = (geop_in[col] - orog_g) * inv_grav;
            float zhdyn = min(h_top, 0.3f * ustar / zcor);

            int ihpblc = 0;
            int ihpbld = 0;
            for (int k = 0; k < NLEV - 1; ++k) {{
                uint idx = uint(k) * ncols + col;
                float gk = geop_in[idx] - orog_g;
                float dsek = gk + tp_in[idx] * cpd * (1.0f + vtmpc2 * q_in[idx]);
                float hk = gk * inv_grav;
                int jk = k + 1;
                if (dsek - dse_bot > 0.0f) ihpblc = jk;
                if (hk - zhdyn >= 0.0f) ihpbld = jk;
            }}
            if (ihpblc == 0) ihpblc = NLEV;
            if (ihpbld == 0) ihpbld = NLEV;
            ihpbl_out[col] = min(ihpblc, ihpbld);
        """
        kern = mx.fast.metal_kernel(
            name=f"m7_pbl_1d_l{nlev}_v{int(has_vdiff)}_o{int(has_orog)}",
            input_names=in_names,
            output_names=["ihpbl_out"],
            header="#include <metal_stdlib>\nusing namespace metal;\n",
            source=src,
        )
        _KERNEL_CACHE[key] = kern

    inputs: list[Any] = [
        mx.array([ncols], dtype=mx.int32),
        mx.array([grav_f, cpd_f, vtmpc2_f], dtype=mx.float32),
        tp_mx,
        q_mx,
        geop_mx,
        coriolis_1d_mx,
    ]
    if has_vdiff:
        inputs.append(ustar_1d_mx)
    if has_orog:
        inputs.append(orog_1d_mx)
    gx = ((ncols + 255) // 256) * 256
    (ihpbl_mx,) = kern(
        inputs=inputs,
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(ncols,)],
        output_dtypes=[mx.int32],
    )
    return ihpbl_mx


def _get_m7_fused_kernel(
    *,
    coag_on: int,
    cond_on: int,
    nuc_scheme: int,
    org_scheme: int,
    n_tr_all: int,
    aer_idx: tuple[int, ...],
    h2_idx: int,
    has_clouds: bool,
    has_forest: bool,
):
    key = (
        "m7_fused_v1",
        coag_on,
        cond_on,
        nuc_scheme,
        org_scheme,
        n_tr_all,
        aer_idx,
        h2_idx,
        has_clouds,
        has_forest,
    )
    kern = _KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    m7_set = set(aer_idx) | {h2_idx}
    other_idx = tuple(i for i in range(n_tr_all) if i not in m7_set)
    aer_c = "{" + ", ".join(str(i) for i in aer_idx) + "}"
    other_c = (
        "{" + ", ".join(str(i) for i in other_idx) + "}"
        if other_idx
        else "{0}"
    )
    hdr_m7 = (
        _HEADER
        + f"\nconstant int AER_TR[25] = {aer_c};\n"
        + f"constant int OTHER_TR[{max(len(other_idx), 1)}] = {other_c};\n"
    )

    in_names = [
        "meta_i",
        "params_f",
        "spec_props",
        "state_tr",
        "acc_in",
        "tp_in",
        "q_in",
        "rho_in",
        "ihpbl_1d",
        "kappa_growth",
        "kl_axes",
        "kl_pfr",
    ]
    if has_clouds:
        in_names.append("cloud_in")
    if has_forest:
        in_names.append("forest_1d")
    if nuc_scheme == 2:
        in_names.extend(["gcr_tab", "gcr_ivcr0", "gcr_zv"])

    cloud_expr = "clamp(cloud_in[c_idx], 0.0f, 1.0f)" if has_clouds else "0.0f"
    forest_expr = "forest_1d[col]" if has_forest else "0.0f"

    if nuc_scheme == 2:
        ipr_code = """
        float grav = params_f[16];
        float psolact = params_f[17];
        const device float* mcd_tab = gcr_tab;
        const device float* ipr_min = gcr_tab + 110;
        const device float* ipr_max = gcr_tab + 1760;
        float press_hpa = press * 0.01f;
        float zmcd = clamp(10.0f * press_hpa / grav, mcd_tab[0], mcd_tab[109]);
        int lo_m = 0, hi_m = 110;
        #pragma clang loop unroll(full)
        for (int s_m = 0; s_m < 7; ++s_m) {
            int mid_m = (lo_m + hi_m) >> 1;
            int mc_m = min(mid_m, 109);
            if ((mid_m < 110) && (zmcd >= mcd_tab[mc_m])) {
                lo_m = mid_m + 1;
            } else {
                hi_m = mid_m;
            }
        }
        int imcd0 = clamp(lo_m - 1, 0, 108);
        int imcd1 = imcd0 + 1;
        float zw_g = (zmcd - mcd_tab[imcd0]) / (mcd_tab[imcd1] - mcd_tab[imcd0]);
        int ivcr0 = gcr_ivcr0[col];
        int ivcr1 = ivcr0 + 1;
        float zv_g = gcr_zv[col];
        int g00 = ivcr0 * 110 + imcd0;
        int g01 = ivcr0 * 110 + imcd1;
        int g10 = ivcr1 * 110 + imcd0;
        int g11 = ivcr1 * 110 + imcd1;
        float gw00 = (zv_g - 1.0f) * (zw_g - 1.0f);
        float gw01 = zw_g - zv_g * zw_g;
        float gw10 = zv_g - zv_g * zw_g;
        float gw11 = zv_g * zw_g;
        float ipr_smin = gw00 * ipr_min[g00] + gw01 * ipr_min[g01] + gw10 * ipr_min[g10] + gw11 * ipr_min[g11];
        float ipr_smax = gw00 * ipr_max[g00] + gw01 * ipr_max[g01] + gw10 * ipr_max[g10] + gw11 * ipr_max[g11];
        float ipr = 0.5f * ((1.0f - psolact) * ipr_smin + (1.0f + psolact) * ipr_smax)
                    * press_hpa / 1013.25f * 273.15f / temp;
        """
    else:
        ipr_code = "float ipr = 0.0f;"

    other_copy_code = (
        f"""
        #pragma clang loop unroll(full)
        for (int u = 0; u < {len(other_idx)}; ++u) {{
            uint o_off = uint(OTHER_TR[u]) * ncell + c_idx;
            acc_out[o_off] = acc_in[o_off];
        }}
        """
        if other_idx
        else ""
    )

    src = (
        _m7_common_decls(coag_on, cond_on, nuc_scheme, org_scheme)
        + f"""
        const int H2_TR = {h2_idx};

        uint c_idx = thread_position_in_grid.x;
        uint ncell = uint(meta_i[0]);
        if (c_idx >= ncell) return;
        uint ncols = uint(meta_i[1]);
        uint lev = c_idx / ncols;
        uint col = c_idx % ncols;

        int n_r = meta_i[2];
        int n_t = meta_i[3];
        int n_rh = meta_i[4];
        int n_k = meta_i[5];

        float dt = params_f[0];
        float inv_dt = 1.0f / dt;
        float mw_so4_g = params_f[1];
        float mw_h2so4_g = params_f[2];
        float so4_kappa_core = params_f[3];
        float coat_thresh = params_f[4];
        float r_log_lo = params_f[5];
        float r_log_hi = params_f[6];
        float t_lo = params_f[7];
        float t_hi = params_f[8];
        float k_lo = params_f[9];
        float k_hi = params_f[10];
        float rh_0 = params_f[11];
        float rh_1 = params_f[12];
        float rh_2 = params_f[13];
        float rd_over_rv = params_f[14];
        float vtmpc1 = params_f[15];

        float sp_kap_core[5] = {{ so4_kappa_core, 0.0f, 0.06f, 1.0f, 0.0f }};

        float rho = rho_in[c_idx];
        float temp = tp_in[c_idx];
        float press = tp_in[ncell + c_idx];
        float q_v = q_in[c_idx];
        float cloud = {cloud_expr};
        float forest = {forest_expr};
        bool in_pbl = (int(lev) + 1) >= ihpbl_1d[col];

        float t_clip = clamp(temp, 50.0f, 400.0f);
        float ln_es = -6096.9385f / t_clip + 21.2409642f - 0.02711193f * t_clip
                      + 1.673952e-5f * t_clip * t_clip + 2.433502f * log(t_clip);
        float es_w = max(exp(ln_es), 1.17549435e-38f);
        float x_qs = max(min(es_w * rd_over_rv / max(press, 1.0e-3f), 0.5f), 1.17549435e-38f);
        float qs_w = x_qs / (1.0f - vtmpc1 * x_qs);
        const float CC_CAP = 1.0f - 5.96046448e-8f;
        float cc_m = min(cloud, CC_CAP);
        float q_amb = max(0.0f, (q_v - qs_w * cc_m) / (1.0f - cc_m));
        float rh = clamp(q_amb / qs_w, 0.0f, 1.0f);

        {ipr_code}

        float mass_mmr_in[18];
        float num_mmr_in[7];
        float acc_aer_old[25];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 18; ++j) {{
            uint off_j = uint(AER_TR[j]) * ncell + c_idx;
            float a_old = acc_in[off_j];
            acc_aer_old[j] = a_old;
            mass_mmr_in[j] = max(state_tr[off_j] + dt * a_old, 0.0f);
        }}
        #pragma clang loop unroll(full)
        for (int m = 0; m < 7; ++m) {{
            uint off_m = uint(AER_TR[18 + m]) * ncell + c_idx;
            float a_old = acc_in[off_m];
            acc_aer_old[18 + m] = a_old;
            num_mmr_in[m] = max(state_tr[off_m] + dt * a_old, 0.0f);
        }}
        uint h2_off = uint(H2_TR) * ncell + c_idx;
        float h2so4_0 = max(state_tr[h2_off], 0.0f);
        float h2so4_run = acc_in[h2_off];
        """
        + _m7_core_body()
        + f"""
        #pragma clang loop unroll(full)
        for (int j = 0; j < 18; ++j) {{
            acc_out[uint(AER_TR[j]) * ncell + c_idx] = acc_aer_old[j] + (new_mass_mmr[j] - mass_mmr_in[j]) * inv_dt;
        }}
        #pragma clang loop unroll(full)
        for (int m = 0; m < 7; ++m) {{
            acc_out[uint(AER_TR[18 + m]) * ncell + c_idx] = acc_aer_old[18 + m] + (new_num_mmr[m] - num_mmr_in[m]) * inv_dt;
        }}
        acc_out[h2_off] = h2so4_run + ((new_h2so4 - h2so4_0) * inv_dt - h2so4_run);
        {other_copy_code}
        """
    )
    digest = hashlib.md5(repr(key).encode()).hexdigest()[:10]
    kern = mx.fast.metal_kernel(
        name=f"m7_fused_{digest}",
        input_names=in_names,
        output_names=["acc_out", "jam_out"],
        header=hdr_m7,
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def run_m7_step_fused_mlx(
    *,
    state_tr_mx: Any,
    acc_tr_mx: Any,
    aer_idx: tuple[int, ...],
    h2_idx: int,
    tp_mx: Any,
    q_mx: Any,
    geop_mx: Any,
    rho_mx: Any,
    cloud_mx: Any | None,
    ustar_in: Any | None,
    orog_in: Any | None,
    forest_in: Any | None,
    coriolis_in: Any,
    lat_in: Any | None,
    lon_in: Any | None,
    solar_in: Any | None,
    gcr_table_in: Any | None,
    dt_f: float,
    mw_so4_g: float,
    mw_h2so4_g: float,
    so4_kappa_core: float,
    coat_thresh: float,
    kappa_bounds: tuple[float, ...],
    spec_props_np: np.ndarray,
    kappa_growth_flat: Any,
    kappa_dims: tuple[int, int, int, int],
    kazil_axes: Any,
    kazil_flat: Any,
    coag_on: bool,
    cond_on: bool,
    nuc_scheme: int,
    org_scheme: int,
    thermo_consts: tuple[float, float, float, float, float],
    solar_host: tuple[int, int, float] | None = None,
) -> tuple[Any, Any]:
    """Run M7 env-prep + tracer gather + M7 core + tendency accum in MLX."""
    n_tr_all, nlev, ncols = (int(d) for d in state_tr_mx.shape)
    ncell = nlev * ncols
    grav_f, cpd_f, vtmpc2_f, rd_over_rv_f, vtmpc1_f = thermo_consts

    coriolis_mx = _get_1d_static_mx("coriolis", coriolis_in, ncols)
    orog_mx = (
        _get_1d_static_mx("orog", orog_in, ncols) if orog_in is not None else None
    )
    forest_mx = (
        _get_1d_static_mx("forest", forest_in, ncols)
        if forest_in is not None
        else None
    )
    ustar_mx = (
        mx.array(np.array(ustar_in, copy=False).reshape(ncols).astype(np.float32, copy=False))
        if ustar_in is not None
        else None
    )

    ihpbl_mx = _m7_pbl_1d_mlx(
        tp_mx=tp_mx,
        q_mx=q_mx,
        geop_mx=geop_mx,
        coriolis_1d_mx=coriolis_mx,
        ustar_1d_mx=ustar_mx,
        orog_1d_mx=orog_mx,
        grav_f=grav_f,
        cpd_f=cpd_f,
        vtmpc2_f=vtmpc2_f,
    )

    if nuc_scheme == 2:
        assert gcr_table_in is not None
        if solar_host is not None:
            year_f = float(solar_host[0])
            doy_f = float(solar_host[1])
            tyear_f = float(solar_host[2])
        else:
            assert solar_in is not None
            year_f = float(np.asarray(solar_in.calendar_year))
            doy_f = float(np.asarray(solar_in.day_of_year))
            tyear_f = float(np.asarray(solar_in.tyear))
        psolact_f = math.cos(2.0 * math.pi * (1991.0 - (year_f + tyear_f)) / 11.0)
        vcr_np, gcr_tab_mx = _get_gcr_table_mx(gcr_table_in)
        gcr_ivcr0_mx, gcr_zv_mx = _get_gcr_horiz_mx(
            lat_in, lon_in, year_f, doy_f, vcr_np, ncols
        )
    else:
        psolact_f = 0.0
        gcr_tab_mx = gcr_ivcr0_mx = gcr_zv_mx = None

    kappa_mx = _get_kappa_mx(kappa_growth_flat)
    kl_axes_mx, kl_pfr_mx, kl_lens = _get_kazil_mx(kazil_axes, kazil_flat)
    spec_mx = _get_spec_props_mx(spec_props_np)

    c_on = 1 if coag_on else 0
    d_on = 1 if cond_on else 0
    has_clouds = cloud_mx is not None
    has_forest = forest_mx is not None

    meta_i = mx.array(
        [
            ncell,
            ncols,
            *kappa_dims,
            c_on,
            d_on,
            int(nuc_scheme),
            int(org_scheme),
            *kl_lens,
        ],
        dtype=mx.int32,
    )
    params_mx = mx.array(
        [
            float(dt_f),
            float(mw_so4_g),
            float(mw_h2so4_g),
            float(so4_kappa_core),
            float(coat_thresh),
            *(float(v) for v in kappa_bounds),
            float(rd_over_rv_f),
            float(vtmpc1_f),
            float(grav_f),
            float(psolact_f),
        ],
        dtype=mx.float32,
    )

    kern = _get_m7_fused_kernel(
        coag_on=c_on,
        cond_on=d_on,
        nuc_scheme=int(nuc_scheme),
        org_scheme=int(org_scheme),
        n_tr_all=n_tr_all,
        aer_idx=aer_idx,
        h2_idx=h2_idx,
        has_clouds=has_clouds,
        has_forest=has_forest,
    )
    inputs: list[Any] = [
        meta_i,
        params_mx,
        spec_mx,
        state_tr_mx,
        acc_tr_mx,
        tp_mx,
        q_mx,
        rho_mx,
        ihpbl_mx,
        kappa_mx,
        kl_axes_mx,
        kl_pfr_mx,
    ]
    if has_clouds:
        inputs.append(cloud_mx)
    if has_forest:
        inputs.append(forest_mx)
    if int(nuc_scheme) == 2:
        inputs.extend([gcr_tab_mx, gcr_ivcr0_mx, gcr_zv_mx])

    gx = ((ncell + 127) // 128) * 128
    acc_out_mx, jam_mx = kern(
        inputs=inputs,
        grid=(gx, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tr_all, nlev, ncols), (6, 7, nlev, ncols)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return acc_out_mx, jam_mx


def run_m7_step_mlx(
    *,
    tr_mx: Any,
    env_in: jax.Array,
    params_f: jax.Array,
    spec_props_np: np.ndarray,
    kappa_growth_flat: jax.Array,
    kappa_dims: tuple[int, int, int, int],
    kazil_axes: Any,
    kazil_flat: Any,
    coag_on: bool,
    cond_on: bool,
    nuc_scheme: int,
    org_scheme: int,
) -> tuple[Any, Any]:
    """Run fused M7 step on an MLX tracer stack and return MLX ``(tend_mx, jam_mx)``."""
    _, nlev, ncols = tr_mx.shape
    ncell = nlev * ncols

    kappa_mx = _get_kappa_mx(kappa_growth_flat)
    kl_axes_mx, kl_pfr_mx, kl_lens = _get_kazil_mx(kazil_axes, kazil_flat)

    c_on = 1 if coag_on else 0
    d_on = 1 if cond_on else 0
    meta_i = mx.array(
        [
            ncell,
            *kappa_dims,
            c_on,
            d_on,
            int(nuc_scheme),
            int(org_scheme),
            *kl_lens,
            0,
            0,
        ],
        dtype=mx.int32,
    )
    from jcm.physics._mps_staged import jax_to_mx

    params_mx = jax_to_mx(params_f)
    spec_mx = mx.array(spec_props_np)
    env_mx = jax_to_mx(env_in)

    kern = _get_m7_kernel(c_on, d_on, int(nuc_scheme), int(org_scheme))
    gx = ((ncell + 63) // 64) * 64
    tend_mx, jam_mx = kern(
        inputs=[
            meta_i,
            params_mx,
            spec_mx,
            tr_mx,
            env_mx,
            kappa_mx,
            kl_axes_mx,
            kl_pfr_mx,
        ],
        grid=(gx, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(26, nlev, ncols), (6, 7, nlev, ncols)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return tend_mx, jam_mx


def run_m7_step_metal(
    *,
    tr_in: jax.Array,
    env_in: jax.Array,
    params_f: jax.Array,
    spec_props_np: np.ndarray,
    kappa_growth_flat: jax.Array,
    kappa_dims: tuple[int, int, int, int],
    kazil_axes: Any,
    kazil_flat: Any,
    coag_on: bool,
    cond_on: bool,
    nuc_scheme: int,
    org_scheme: int,
) -> tuple[jax.Array, jax.Array]:
    """Run fused M7 step + JamAerosolState assembly on Metal."""
    tr_mx = mx.array(np.array(tr_in, copy=False))
    tend_mx, jam_mx = run_m7_step_mlx(
        tr_mx=tr_mx,
        env_in=env_in,
        params_f=params_f,
        spec_props_np=spec_props_np,
        kappa_growth_flat=kappa_growth_flat,
        kappa_dims=kappa_dims,
        kazil_axes=kazil_axes,
        kazil_flat=kazil_flat,
        coag_on=coag_on,
        cond_on=cond_on,
        nuc_scheme=nuc_scheme,
        org_scheme=org_scheme,
    )
    mx.eval(tend_mx, jam_mx)
    return (
        jax.device_put(np.array(tend_mx, copy=False)),
        jax.device_put(np.array(jam_mx, copy=False)),
    )
