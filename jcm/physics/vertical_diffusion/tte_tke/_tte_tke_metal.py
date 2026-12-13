"""Coalesced Apple Silicon Metal solver for ECHAM TTE-TKE vertical diffusion.

Replaces the `(ncol, nlev)` transposed `unroll=46` 8-variable `lax.scan`
tridiagonal forward/backward sweeps in `matrix_solver.py` with two stride-1
coalesced `(nlev, ncols)` Metal kernels (`vdiff_thomas_fwd` and
`vdiff_thomas_bwd`) that eliminate only the 4 distinct tridiagonal matrices
(`momentum`, `heat/moisture/hydrometeor`, `tke`, `thv_var`) in registers while
keeping `cp` and `dp` resident in MLX GPU memory across the vectorized
`couple_surface_tiles` boundary solve (preserving JSBACH, SLIM, sea-ice, and
ocean-current surface coupling).

Used only for concrete `float32` forward execution on `mps`; traced calls
(`jax.jit`, `jax.grad`, `jax.vmap`) and non-Metal backends execute pure JAX.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import jcm.constants as c
from jcm.forcing import ForcingData, land_snow_cover
from jcm.physics.diagnostics.moist_air_state import advance_thermo_run
from jcm.physics.radiation import SURFACE_OPTICS_KEY
from jcm.physics.surface.echam import albedo as albedo_scheme, jsbach_land
from jcm.physics.surface.echam.albedo import EchamSurfaceAlbedoParameters
from jcm.physics.surface.echam.ocean import compute_ocean_roughness
from jcm.physics.surface.echam.sea_ice_temperature import (
    carried_ice_temperature,
    ice_thickness,
    update_ice_surface_temperature,
)
from jcm.physics.surface.slim import slim_land
from jcm.physics.surface.slim.slim_term import (
    SLIM_LAND_KEY,
    SlimLandData,
    column_properties as slim_column_properties,
    resolve_state as slim_resolve_state,
)
from jcm.physics.thermodynamics import (
    saturation_specific_humidity,
    saturation_specific_humidity_and_derivative,
)
from jcm.physics.vertical_diffusion.tte_tke.closure import (
    interior_closure,
    surface_tke_boundary,
)
from jcm.physics.vertical_diffusion.tte_tke.matrix_solver import (
    _surface_air_density,
    couple_surface_tiles,
)
from jcm.physics.vertical_diffusion.tte_tke.moist_buoyancy import (
    cloud_weighted_buoyancy_multipliers,
    richardson_number,
)
from jcm.physics.vertical_diffusion.tte_tke.turbulence_coefficients import (
    compute_turbulence_diagnostics,
    tile_effective_wind,
)
from jcm.physics.vertical_diffusion.tte_tke.vertical_diffusion_types import (
    LandBalanceInputs,
    SlimColumnInputs,
    SurfaceTiles,
    VDiffMatrixSystem,
    VDiffSurfaceFluxes,
    VerticalDiffusionData,
)
from jcm.physics_interface import PhysicsTendency

try:
    import mlx.core as mx

    _MLX_AVAILABLE = bool(mx.metal.is_available())
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]
    _MLX_AVAILABLE = False

_FWD_KERNEL_CACHE: dict[int, Any] = {}
_BWD_KERNEL_CACHE: dict[int, Any] = {}
_CLOSURE_MLX_CACHE: dict[int, Any] = {}
_FWD_MLX_CACHE: dict[int, Any] = {}
_BWD_MLX_CACHE: dict[int, Any] = {}
_PREP_JIT_CACHE: dict[tuple, Any] = {}
_PREP_SFC_JIT_CACHE: dict[tuple, Any] = {}
_COUPLE_JIT_CACHE: dict[tuple, Any] = {}
_POST_JIT_CACHE: dict[tuple, Any] = {}
_POST_SFC_JIT_CACHE: dict[tuple, Any] = {}

_VDIFF_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline float safe_pivot_f32(float x) {
    const float EPS = 1.0e-20f;
    if (fabs(x) > EPS) return x;
    return (x < 0.0f) ? -EPS : EPS;
}

inline float qsat_ua_f32(
    float temp, float press, float tmelt, float rd_over_rv, float vtmpc1
) {
    float t = clamp(temp, 50.0f, 400.0f);
    float ln_es;
    if (temp <= tmelt) {
        ln_es = -6024.5282f / t + 29.32707f + 0.010613868f * t
                - 1.3198825e-5f * (t * t) - 0.49382577f * log(t);
    } else {
        ln_es = -6096.9385f / t + 21.2409642f - 0.02711193f * t
                + 1.673952e-5f * (t * t) + 2.433502f * log(t);
    }
    float es = max(exp(ln_es), 1.17549435e-38f);
    float x = clamp(es * rd_over_rv / max(press, 1.0e-3f), 1.17549435e-38f, 0.5f);
    return x / (1.0f - vtmpc1 * x);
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


def can_use_tte_tke_metal(
    term: Any,
    state: Any,
    diagnostics: dict,
    forcing: Any,
    terrain: Any,
) -> bool:
    """Return True when concrete float32 Metal TTE-TKE execution is applicable."""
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
    if nlev < 3 or nlev > 128:
        return False
    return not has_tracer(
        state,
        diagnostics.get("pressure_full"),
        diagnostics.get("pressure_half"),
        diagnostics.get("height_full"),
        diagnostics.get("height_half"),
        diagnostics.get("surface"),
        diagnostics.get("clouds"),
        diagnostics.get("vertical_diffusion"),
        diagnostics.get("radiation"),
        diagnostics.get(SURFACE_OPTICS_KEY),
        diagnostics.get(SLIM_LAND_KEY),
        forcing,
        terrain,
        term.params.get_value(),
        term.land_params.get_value(),
        term.ice_params.get_value(),
        None if term.slim_params is None else term.slim_params.get_value(),
    )


def _get_fwd_kernel(nlev: int):
    kern = _FWD_KERNEL_CACHE.get(nlev)
    if kern is not None:
        return kern

    nlevm1 = nlev - 1
    src = f"""
        const int NLEV = {nlev};
        const int NLEVM1 = {nlevm1};

        uint col = thread_position_in_grid.x;
        uint ncols = uint(meta_i[0]);
        if (col >= ncols) return;

        float dt = params_f[0];
        float tpfac1 = params_f[1];
        float tpfac2 = params_f[2];
        float dt_fac = dt * tpfac1;

        uint ncell = uint(NLEV) * ncols;
        uint ncell_m1 = uint(NLEVM1) * ncols;

        float k_sfc_mom = sfc_mom_in[0 * ncols + col];
        float u_s = sfc_mom_in[1 * ncols + col];
        float v_s = sfc_mom_in[2 * ncols + col];

        float cp0 = 0.0f, cp1 = 0.0f, cp2 = 0.0f, cp3 = 0.0f;
        float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
        float dp4 = 0.0f, dp5 = 0.0f, dp6 = 0.0f, dp7 = 0.0f;

        float gm0_prev = 0.0f, gm1_prev = 0.0f;
        float mtke_prev = 0.0f, mthv_prev = 0.0f;
        float piv_m1_last = 1.0f;

        float ph_upper = p_half[col];
        float pf_cur = p_full[col];
        float ctke_cur = dt_fac * cond_in[2 * ncell + col];
        float cthv_cur = dt_fac * cond_in[3 * ncell + col];

        for (int k = 0; k < NLEV; ++k) {{
            uint ck = uint(k) * ncols + col;
            float ph_lower = p_half[uint(k + 1) * ncols + col];
            float inv_dp = 1.0f / (ph_lower - ph_upper);

            float gm0_cur = (k < NLEVM1) ? (dt_fac * cond_in[0 * ncell + ck]) : 0.0f;
            float gm1_cur = (k < NLEVM1) ? (dt_fac * cond_in[1 * ncell + ck]) : 0.0f;

            float a_m0 = (k == 0) ? 0.0f : (-gm0_prev * inv_dp);
            float c_m0 = (k < NLEVM1) ? (-gm0_cur * inv_dp) : 0.0f;
            float b_m0 = 1.0f - a_m0 - c_m0 + ((k == NLEVM1) ? k_sfc_mom : 0.0f);

            float a_m1 = (k == 0) ? 0.0f : (-gm1_prev * inv_dp);
            float c_m1 = (k < NLEVM1) ? (-gm1_cur * inv_dp) : 0.0f;
            float b_m1 = 1.0f - a_m1 - c_m1;

            float a_m4 = 0.0f, c_m4 = 0.0f, b_m4 = 1.0f;
            float a_m5 = 0.0f, c_m5 = 0.0f, b_m5 = 1.0f;
            if (k < NLEVM1) {{
                uint ckp1 = uint(k + 1) * ncols + col;
                float pf_next = p_full[ckp1];
                float inv_dpm = 1.0f / (pf_next - pf_cur);
                float ctke_next = dt_fac * cond_in[2 * ncell + ckp1];
                float cthv_next = dt_fac * cond_in[3 * ncell + ckp1];
                float mtke_cur = 0.5f * (ctke_cur + ctke_next);
                float mthv_cur = 0.5f * (cthv_cur + cthv_next);

                a_m4 = (k == 0) ? 0.0f : (-mtke_prev * inv_dpm);
                c_m4 = -mtke_cur * inv_dpm;
                b_m4 = 1.0f - a_m4 - c_m4;

                a_m5 = (k == 0) ? 0.0f : (-mthv_prev * inv_dpm);
                c_m5 = -mthv_cur * inv_dpm;
                b_m5 = 1.0f - a_m5 - c_m5;

                mtke_prev = mtke_cur;
                mthv_prev = mthv_cur;
                pf_cur = pf_next;
                ctke_cur = ctke_next;
                cthv_cur = cthv_next;
            }}

            float d0 = tpfac2 * vars_in[0 * ncell + ck];
            float d1 = tpfac2 * vars_in[1 * ncell + ck];
            if (k == NLEVM1) {{
                d0 += tpfac2 * k_sfc_mom * u_s;
                d1 += tpfac2 * k_sfc_mom * v_s;
            }}
            float d2 = tpfac2 * vars_in[2 * ncell + ck];
            float d3 = tpfac2 * vars_in[3 * ncell + ck];
            float d4 = tpfac2 * vars_in[4 * ncell + ck];
            float d5 = tpfac2 * vars_in[5 * ncell + ck];
            float d6 = tpfac2 * vars_in[6 * ncell + ck];
            float d7 = tpfac2 * vars_in[7 * ncell + ck];

            float piv0 = safe_pivot_f32((k == 0) ? b_m0 : (b_m0 - a_m0 * cp0));
            float piv1 = safe_pivot_f32((k == 0) ? b_m1 : (b_m1 - a_m1 * cp1));
            float piv2 = safe_pivot_f32((k == 0) ? b_m4 : (b_m4 - a_m4 * cp2));
            float piv3 = safe_pivot_f32((k == 0) ? b_m5 : (b_m5 - a_m5 * cp3));

            float inv_piv0 = 1.0f / piv0;
            float inv_piv1 = 1.0f / piv1;
            float inv_piv2 = 1.0f / piv2;
            float inv_piv3 = 1.0f / piv3;

            dp0 = ((k == 0) ? d0 : (d0 - a_m0 * dp0)) * inv_piv0;
            dp1 = ((k == 0) ? d1 : (d1 - a_m0 * dp1)) * inv_piv0;
            dp2 = ((k == 0) ? d2 : (d2 - a_m1 * dp2)) * inv_piv1;
            dp3 = ((k == 0) ? d3 : (d3 - a_m1 * dp3)) * inv_piv1;
            dp4 = ((k == 0) ? d4 : (d4 - a_m1 * dp4)) * inv_piv1;
            dp5 = ((k == 0) ? d5 : (d5 - a_m1 * dp5)) * inv_piv1;
            dp6 = ((k == 0) ? d6 : (d6 - a_m4 * dp6)) * inv_piv2;
            dp7 = ((k == 0) ? d7 : (d7 - a_m5 * dp7)) * inv_piv3;

            dp_out[0 * ncell + ck] = dp0;
            dp_out[1 * ncell + ck] = dp1;
            dp_out[2 * ncell + ck] = dp2;
            dp_out[3 * ncell + ck] = dp3;
            dp_out[4 * ncell + ck] = dp4;
            dp_out[5 * ncell + ck] = dp5;
            dp_out[6 * ncell + ck] = dp6;
            dp_out[7 * ncell + ck] = dp7;

            if (k < NLEVM1) {{
                cp0 = c_m0 * inv_piv0;
                cp1 = c_m1 * inv_piv1;
                cp2 = c_m4 * inv_piv2;
                cp3 = c_m5 * inv_piv3;
                cp_out[0 * ncell_m1 + ck] = cp0;
                cp_out[1 * ncell_m1 + ck] = cp1;
                cp_out[2 * ncell_m1 + ck] = cp2;
                cp_out[3 * ncell_m1 + ck] = cp3;
            }} else {{
                piv_m1_last = piv1;
            }}

            gm0_prev = gm0_cur;
            gm1_prev = gm1_cur;
            ph_upper = ph_lower;
        }}

        elim_tq_out[0 * ncols + col] = dp2;
        elim_tq_out[1 * ncols + col] = dp3;
        elim_tq_out[2 * ncols + col] = piv_m1_last;
    """
    kern = mx.fast.metal_kernel(
        name=f"vdiff_thomas_fwd_l{nlev}",
        input_names=[
            "meta_i",
            "params_f",
            "p_half",
            "p_full",
            "cond_in",
            "vars_in",
            "sfc_mom_in",
        ],
        output_names=["cp_out", "dp_out", "elim_tq_out"],
        header=_VDIFF_HEADER,
        source=src,
    )
    _FWD_KERNEL_CACHE[nlev] = kern
    return kern


def _get_bwd_kernel(nlev: int):
    kern = _BWD_KERNEL_CACHE.get(nlev)
    if kern is not None:
        return kern

    nlevm1 = nlev - 1
    src = f"""
        const int NLEV = {nlev};
        const int NLEVM1 = {nlevm1};

        uint col = thread_position_in_grid.x;
        uint ncols = uint(meta_i[0]);
        if (col >= ncols) return;
        int couple_flag = meta_i[1];

        float dt = params_f[0];
        float inv_dt = 1.0f / dt;
        float tpfac1 = params_f[1];
        float tpfac2 = params_f[2];
        float tpfac3 = params_f[3];
        float tpfac4 = 1.0f + tpfac3;
        float totte_min = params_f[4];
        float inv_cpd = 1.0f / params_f[5];
        float vtmpc2 = params_f[6];

        uint ncell = uint(NLEV) * ncols;
        uint ncell_m1 = uint(NLEVM1) * ncols;

        float u_s = sfc_mom_in[1 * ncols + col];
        float v_s = sfc_mom_in[2 * ncols + col];
        float rho_cmom = sfc_mom_in[3 * ncols + col];

        uint c_bot = uint(NLEVM1) * ncols + col;
        float bb0 = dp_in[0 * ncell + c_bot];
        float bb1 = dp_in[1 * ncell + c_bot];
        float bb2 = (couple_flag != 0) ? sfc_mom_in[7 * ncols + col] : dp_in[2 * ncell + c_bot];
        float bb3 = (couple_flag != 0) ? sfc_mom_in[8 * ncols + col] : dp_in[3 * ncell + c_bot];
        float bb4 = dp_in[4 * ncell + c_bot];
        float bb5 = dp_in[5 * ncell + c_bot];
        float bb6 = dp_in[6 * ncell + c_bot];
        float bb7 = dp_in[7 * ncell + c_bot];

        stress_out[0 * ncols + col] = (couple_flag != 0)
            ? (rho_cmom * tpfac1 * (bb0 - tpfac2 * u_s))
            : 0.0f;
        stress_out[1 * ncols + col] = (couple_flag != 0)
            ? (rho_cmom * tpfac1 * (bb1 - tpfac2 * v_s))
            : 0.0f;

        for (int k = NLEVM1; k >= 0; --k) {{
            uint ck = uint(k) * ncols + col;
            if (k < NLEVM1) {{
                float cp0 = cp_in[0 * ncell_m1 + ck];
                float cp1 = cp_in[1 * ncell_m1 + ck];
                float cp2 = cp_in[2 * ncell_m1 + ck];
                float cp3 = cp_in[3 * ncell_m1 + ck];
                bb0 = dp_in[0 * ncell + ck] - cp0 * bb0;
                bb1 = dp_in[1 * ncell + ck] - cp0 * bb1;
                bb2 = dp_in[2 * ncell + ck] - cp1 * bb2;
                bb3 = dp_in[3 * ncell + ck] - cp1 * bb3;
                bb4 = dp_in[4 * ncell + ck] - cp1 * bb4;
                bb5 = dp_in[5 * ncell + ck] - cp1 * bb5;
                bb6 = dp_in[6 * ncell + ck] - cp2 * bb6;
                bb7 = dp_in[7 * ncell + ck] - cp3 * bb7;
            }}

            float u_old = vars_in[0 * ncell + ck];
            float v_old = vars_in[1 * ncell + ck];
            float x_old = vars_in[2 * ncell + ck];
            float qv_old = vars_in[3 * ncell + ck];
            float qc_old = vars_in[4 * ncell + ck];
            float qi_old = vars_in[5 * ncell + ck];
            float tke_post = vars_in[6 * ncell + ck];
            float thv_post = vars_in[7 * ncell + ck];
            float t_old = temp_in[ck];

            float u_new = bb0 + tpfac3 * u_old;
            float v_new = bb1 + tpfac3 * v_old;
            float dissip = 0.5f * (
                (tpfac2 * u_old - bb0) * (tpfac4 * u_old + bb0)
                + (tpfac2 * v_old - bb1) * (tpfac4 * v_old + bb1)
            );
            float x_new = bb2 + tpfac3 * x_old;
            float moist = 1.0f + vtmpc2 * qv_old;
            float t_new = t_old + (x_new - x_old + dissip * inv_cpd) / moist;
            float qv_new = bb3 + tpfac3 * qv_old;
            float qc_new = bb4 + tpfac3 * qc_old;
            float qi_new = bb5 + tpfac3 * qi_old;
            float tke_new = max(bb6 + tpfac3 * tke_post, totte_min);
            float thv_new = max(bb7 + tpfac3 * thv_post, totte_min);

            tend_out[0 * ncell + ck] = (u_new - u_old) * inv_dt;
            tend_out[1 * ncell + ck] = (v_new - v_old) * inv_dt;
            tend_out[2 * ncell + ck] = (t_new - t_old) * inv_dt;
            tend_out[3 * ncell + ck] = (qv_new - qv_old) * inv_dt;
            tend_out[4 * ncell + ck] = (qc_new - qc_old) * inv_dt;
            tend_out[5 * ncell + ck] = (qi_new - qi_old) * inv_dt;
            tke_thv_out[0 * ncell + ck] = tke_new;
            if (k == NLEVM1 - 1) {{
                tke_thv_out[1 * ncell + ck] = thv_new;
                tke_thv_out[1 * ncell + c_bot] = thv_new;
            }} else if (k < NLEVM1 - 1) {{
                tke_thv_out[1 * ncell + ck] = thv_new;
            }}
        }}
    """
    kern = mx.fast.metal_kernel(
        name=f"vdiff_thomas_bwd_l{nlev}",
        input_names=[
            "meta_i",
            "params_f",
            "cp_in",
            "dp_in",
            "vars_in",
            "temp_in",
            "sfc_mom_in",
            "bot_tq_in",
        ],
        output_names=["tend_out", "tke_thv_out", "stress_out"],
        header=_VDIFF_HEADER,
        source=src,
    )
    _BWD_KERNEL_CACHE[nlev] = kern
    return kern


def _get_closure_mlx_kernel(nlev: int):
    kern = _CLOSURE_MLX_CACHE.get(nlev)
    if kern is not None:
        return kern

    nlevm1 = nlev - 1
    src = f"""
        const int NLEV = {nlev};
        const int NLEVM1 = {nlevm1};

        uint col = thread_position_in_grid.x;
        uint ncols = uint(meta_i[0]);
        if (col >= ncols) return;

        int lrce_flag = meta_i[1];
        uint qc_off = uint(meta_i[2]) * uint(NLEV) * ncols;
        uint qi_off = uint(meta_i[3]) * uint(NLEV) * ncols;

        float dt = params_c[0];
        float clam = params_c[1];
        float pbl_dyn_fac = params_c[2];
        float louis_cb = params_c[3];
        float louis_cc = params_c[4];
        float shn = params_c[5];
        float smn = params_c[6];
        float da1 = params_c[7];
        float totte_min = params_c[8];
        float p0_ref = params_c[9];
        float rd = params_c[10];
        float rv = params_c[11];
        float cpd = params_c[12];
        float vtmpc1 = params_c[13];
        float vtmpc2 = params_c[14];
        float alhc = params_c[15];
        float alhs = params_c[16];
        float tmelt = params_c[17];
        float grav = params_c[18];
        float karman = params_c[19];

        float tpfac1 = params_c[20];
        float tpfac2 = params_c[21];
        float dt_fac = dt * tpfac1;

        float kappa = rd / cpd;
        float rv_over_rd = rv / rd;
        float rd_over_rv = rd / rv;
        float cons2 = 0.5f * karman / grav;

        uint ncell = uint(NLEV) * ncols;
        uint ncell_m1 = uint(NLEVM1) * ncols;
        uint c_bot = uint(NLEVM1) * ncols + col;

        float t_bot = tp_in[0 * ncell + c_bot];
        float pf_bot = tp_in[1 * ncell + c_bot];
        float qv_bot = qv_in[c_bot];
        float qc_bot = state_tr[qc_off + c_bot];
        float qi_bot = state_tr[qi_off + c_bot];
        float qx_bot = qc_bot + qi_bot;
        float tv_bot = t_bot * (1.0f + vtmpc1 * qv_bot - qx_bot);
        float ph_m2 = p_half[uint(NLEVM1) * ncols + col];
        float ph_m1 = p_half[uint(NLEV) * ncols + col];
        float alpha_bot = 1.0f - (ph_m2 / (ph_m1 - ph_m2)) * log(ph_m1 / ph_m2);
        float geo_bot = geop_in[c_bot];
        float geo_sfc = geo_bot - rd * alpha_bot * tv_bot;
        float pgeom_bot = geo_bot - geo_sfc;
        float dse_bot = pgeom_bot + t_bot * cpd * (1.0f + vtmpc2 * qv_bot);

        float pgeom_top = geop_in[col] - geo_sfc;
        float ustar_raw = ustar_cor[0 * ncols + col];
        float ustar_p = (ustar_raw > 0.0f) ? ustar_raw : 1.0f;
        float corr = max(fabs(ustar_cor[1 * ncols + col]), 5.0e-5f);
        float zhdyn = min(pgeom_top / grav, pbl_dyn_fac * ustar_p / corr);

        int ihpblc = -1;
        int ihpbld = 0;
        for (int k = 0; k < NLEVM1; ++k) {{
            uint ck = uint(k) * ncols + col;
            float t_k = tp_in[0 * ncell + ck];
            float qv_k = qv_in[ck];
            float pgeom_k = geop_in[ck] - geo_sfc;
            float dse_k = pgeom_k + t_k * cpd * (1.0f + vtmpc2 * qv_k);
            if (dse_k - dse_bot > 0.0f) ihpblc = k;
            if ((pgeom_k / grav) - zhdyn >= 0.0f) ihpbld = k;
        }}
        if (ihpblc < 0) ihpblc = NLEVM1;
        int ihpbl = (lrce_flag != 0) ? ihpblc : min(ihpblc, ihpbld);
        float phi_pbl = geop_in[uint(ihpbl) * ncols + col] - geo_sfc;
        float zghabl = min(50000.0f, phi_pbl);

        pbl_out[0 * ncols + col] = zghabl;
        pbl_out[1 * ncols + col] = float(ihpbl);
        pbl_out[2 * ncols + col] = pgeom_bot;
        pbl_out[3 * ncols + col] = prev_tke_thv[0 * ncell + c_bot];
        pbl_out[4 * ncols + col] = prev_tke_thv[1 * ncell + c_bot];
        pbl_out[5 * ncols + col] = u_in[c_bot];
        pbl_out[6 * ncols + col] = v_in[c_bot];
        pbl_out[7 * ncols + col] = t_bot;
        pbl_out[8 * ncols + col] = qv_bot;
        pbl_out[9 * ncols + col] = qc_bot;
        pbl_out[10 * ncols + col] = qi_bot;
        pbl_out[11 * ncols + col] = cf_in[c_bot];
        pbl_out[12 * ncols + col] = pf_bot;
        pbl_out[13 * ncols + col] = ph_m2;
        pbl_out[14 * ncols + col] = ph_m1;
        pbl_out[15 * ncols + col] = geo_bot;

        float u0 = u_in[col];
        float v0 = v_in[col];
        float t0 = tp_in[0 * ncell + col];
        float pf0 = tp_in[1 * ncell + col];
        float qv0 = qv_in[col];
        float qc0 = state_tr[qc_off + col];
        float qi0 = state_tr[qi_off + col];
        float cf0 = cf_in[col];
        float geo0 = geop_in[col];
        float ph0 = p_half[col];
        float ph1 = p_half[ncols + col];

        float qx0 = qc0 + qi0;
        float theta0 = t0 * pow(p0_ref / pf0, kappa);
        float tv0 = t0 * (1.0f + vtmpc1 * qv0 - qx0);
        float thv0 = theta0 * (1.0f + vtmpc1 * qv0 - qx0);
        float lat0 = (t0 >= tmelt) ? alhc : alhs;
        float theta_l0 = theta0 - (lat0 / cpd) * (theta0 / t0) * qx0;
        float qs0 = qsat_ua_f32(t0, pf0, tmelt, rd_over_rv, vtmpc1);
        float pgeom0 = geo0 - geo_sfc;

        float s0 = t0 * (1.0f + vtmpc2 * qv0) + pgeom0 / cpd;
        vars_out[0 * ncell + col] = u0;
        vars_out[1 * ncell + col] = v0;
        vars_out[2 * ncell + col] = s0;
        vars_out[3 * ncell + col] = qv0;
        vars_out[4 * ncell + col] = qc0;
        vars_out[5 * ncell + col] = qi0;

        float cp1_elim = 0.0f;
        float dp2_elim = 0.0f;
        float dp3_elim = 0.0f;
        float gm1_prev = 0.0f;

        for (int k = 0; k < NLEVM1; ++k) {{
            uint ck = uint(k) * ncols + col;
            uint ckp1 = uint(k + 1) * ncols + col;

            float u1 = u_in[ckp1];
            float v1 = v_in[ckp1];
            float t1 = tp_in[0 * ncell + ckp1];
            float pf1 = tp_in[1 * ncell + ckp1];
            float qv1 = qv_in[ckp1];
            float qc1 = state_tr[qc_off + ckp1];
            float qi1 = state_tr[qi_off + ckp1];
            float cf1 = cf_in[ckp1];
            float geo1 = geop_in[ckp1];
            float ph2 = p_half[uint(k + 2) * ncols + col];

            float qx1 = qc1 + qi1;
            float theta1 = t1 * pow(p0_ref / pf1, kappa);
            float tv1 = t1 * (1.0f + vtmpc1 * qv1 - qx1);
            float thv1 = theta1 * (1.0f + vtmpc1 * qv1 - qx1);
            float lat1 = (t1 >= tmelt) ? alhc : alhs;
            float theta_l1 = theta1 - (lat1 / cpd) * (theta1 / t1) * qx1;
            float qs1 = qsat_ua_f32(t1, pf1, tmelt, rd_over_rv, vtmpc1);
            float pgeom1_nx = geo1 - geo_sfc;

            float s1 = t1 * (1.0f + vtmpc2 * qv1) + pgeom1_nx / cpd;
            vars_out[0 * ncell + ckp1] = u1;
            vars_out[1 * ncell + ckp1] = v1;
            vars_out[2 * ncell + ckp1] = s1;
            vars_out[3 * ncell + ckp1] = qv1;
            vars_out[4 * ncell + ckp1] = qc1;
            vars_out[5 * ncell + ckp1] = qi1;

            float ph_den = ph0 - ph2;
            float w_up = (ph0 - ph1) / ph_den;
            float w_dn = (ph1 - ph2) / ph_den;

            float lat_m = w_up * lat0 + w_dn * lat1;
            float t_m = w_up * t0 + w_dn * t1;
            float qt_m = (w_up * qx0 + w_dn * qx1) + (w_up * qv0 + w_dn * qv1);
            float qs_m = w_up * qs0 + w_dn * qs1;
            float cf_m = w_up * cf0 + w_dn * cf1;
            float theta_m = w_up * theta0 + w_dn * theta1;
            float thv_m = w_up * thv0 + w_dn * thv1;

            float t_safe = max(t_m, 100.0f);
            float fux = lat_m / (cpd * t_safe);
            float fox = lat_m / (rd * t_safe);
            float mult1 = 1.0f + vtmpc1 * qt_m;
            float mult2 = fux * mult1 - rv_over_rd;
            float mult3 = (rd_over_rv * fox * qs_m) / (1.0f + rd_over_rv * fux * fox * qs_m);
            float mult5 = mult1 - mult2 * mult3;
            float mult4 = fux * mult5 - 1.0f;
            float dus1 = cf_m * mult5 + (1.0f - cf_m) * mult1;
            float dus2 = cf_m * mult4 + (1.0f - cf_m) * vtmpc1;

            float zhh = geo0 - geo1;
            float gz = grav / zhh;
            float teldif = (theta_l0 - theta_l1) * gz;
            float qddif = ((qv0 + qx0) - (qv1 + qx1)) * gz;
            float buoy = (teldif * dus1 + theta_m * dus2 * qddif) * grav / thv_m;
            float du = u0 - u1;
            float dv = v0 - v1;
            float shear = (du * du + dv * dv) * (gz * gz);
            float ri = buoy / max(shear, 1.0e-5f);

            float lam = 1.0f + (clam - 1.0f) * exp(1.0f - pgeom0 / phi_pbl);
            float cons23 = (k >= ihpbl) ? (cons2 / clam) : (cons2 / lam);
            float two_geo = pgeom0 + pgeom1_nx;
            float zmix = cons2 * two_geo / (1.0f + cons23 * two_geo);

            float zsm, zsh;
            if (ri < 0.0f) {{
                float cbrt_rat = pow(max(pgeom0 / pgeom1_nx, 0.0f), 1.0f / 3.0f) - 1.0f;
                float ratio_d = cbrt_rat / (pgeom0 - pgeom1_nx);
                float shape = (ratio_d * ratio_d * ratio_d) / pgeom1_nx;
                float ucf = 1.0f / (
                    1.0f + 3.0f * louis_cb * louis_cc * grav * grav * zmix * zmix
                    * sqrt(max(fabs(ri) * shape, 0.0f))
                );
                zsh = shn * (1.0f - 3.0f * louis_cb * ri * ucf) * zmix;
                zsm = smn * (1.0f - 2.0f * louis_cb * ri * ucf) * zmix;
            }} else {{
                float root = sqrt(1.0f + ri);
                zsh = shn / (1.0f + 2.0f * louis_cb * ri * root) * zmix;
                zsm = smn / (1.0f + 2.0f * louis_cb * ri / root) * zmix;
            }}

            float prev_tke_k = prev_tke_thv[0 * ncell + ck];
            float prev_var_k = prev_tke_thv[1 * ncell + ck];
            bool cold = (prev_tke_k <= 0.0f);
            float tke_in = cold ? 1.0e-4f : prev_tke_k;
            float zzb = shear * zsm - buoy * zsh;
            float zdisl = da1 * zmix / dt;
            float sq_old = (tke_in > 0.0f) ? sqrt(tke_in) : 0.0f;
            float zktest = 1.0f + (zzb * dt + 2.0f * sq_old) / zdisl;
            float tke_new;
            if (zktest > 1.0f) {{
                float r_grow = zdisl * (sqrt(zktest) - 1.0f);
                tke_new = max(totte_min, r_grow * r_grow);
            }} else {{
                tke_new = totte_min;
            }}
            float var_in = (prev_var_k <= 0.0f) ? 1.0e-4f : prev_var_k;
            float tke_sqrt = sqrt(max(totte_min, cold ? tke_new : prev_tke_k));
            float zalf = ph1 / (0.5f * (tv0 + tv1) * zhh * rd);
            float km_k = zsm * tke_sqrt;
            float kh_k = zsh * tke_sqrt;
            float g2alf = grav * grav * zalf;
            float rescale = sqrt(tke_new) / tke_sqrt;

            float thv_grad = (thv0 - thv1) * gz;
            float prod = 2.0f * zsh * tke_sqrt * (thv_grad * thv_grad);
            float diss = var_in * tke_sqrt / (da1 * zmix);
            float var_new = max(totte_min, var_in + (prod - diss) * dt);

            float g2alf_kh = g2alf * kh_k;
            cond_int_out[0 * ncell_m1 + ck] = g2alf * km_k;
            cond_int_out[1 * ncell_m1 + ck] = g2alf_kh;
            cond_int_out[2 * ncell_m1 + ck] = g2alf * km_k * rescale;
            cond_int_out[3 * ncell_m1 + ck] = g2alf_kh * rescale;

            float inv_dp_k = 1.0f / (ph1 - ph0);
            float gm1_cur = dt_fac * g2alf_kh;
            float a_m1 = (k == 0) ? 0.0f : (-gm1_prev * inv_dp_k);
            float c_m1 = -gm1_cur * inv_dp_k;
            float b_m1 = 1.0f - a_m1 - c_m1;
            float piv1 = safe_pivot_f32((k == 0) ? b_m1 : (b_m1 - a_m1 * cp1_elim));
            float inv_piv1 = 1.0f / piv1;
            float d2_k = tpfac2 * s0;
            float d3_k = tpfac2 * qv0;
            dp2_elim = ((k == 0) ? d2_k : (d2_k - a_m1 * dp2_elim)) * inv_piv1;
            dp3_elim = ((k == 0) ? d3_k : (d3_k - a_m1 * dp3_elim)) * inv_piv1;
            cp1_elim = c_m1 * inv_piv1;
            gm1_prev = gm1_cur;

            vars_out[6 * ncell + ck] = tke_new;
            vars_out[7 * ncell + ck] = var_new;
            if (k == NLEVM1 - 1) {{
                vars_out[6 * ncell + ckp1] = 0.0f;
                vars_out[7 * ncell + ckp1] = var_new;
            }}
            km_kh_out[0 * ncell + ck] = km_k;
            km_kh_out[1 * ncell + ck] = kh_k;

            u0 = u1; v0 = v1; t0 = t1; pf0 = pf1; qv0 = qv1; s0 = s1;
            qc0 = qc1; qi0 = qi1; cf0 = cf1; geo0 = geo1;
            ph0 = ph1; ph1 = ph2;
            qx0 = qx1; theta0 = theta1; tv0 = tv1; thv0 = thv1;
            lat0 = lat1; theta_l0 = theta_l1; qs0 = qs1; pgeom0 = pgeom1_nx;
        }}
        float inv_dp_last = 1.0f / (ph1 - ph0);
        float a_m1_last = -gm1_prev * inv_dp_last;
        float b_m1_last = 1.0f - a_m1_last;
        float piv_m1_last = safe_pivot_f32(b_m1_last - a_m1_last * cp1_elim);
        float inv_piv1_last = 1.0f / piv_m1_last;
        dp2_elim = (tpfac2 * s0 - a_m1_last * dp2_elim) * inv_piv1_last;
        dp3_elim = (tpfac2 * qv0 - a_m1_last * dp3_elim) * inv_piv1_last;
        pbl_out[16 * ncols + col] = dp2_elim;
        pbl_out[17 * ncols + col] = dp3_elim;
        pbl_out[18 * ncols + col] = piv_m1_last;

        km_kh_out[0 * ncell + c_bot] = 0.0f;
        km_kh_out[1 * ncell + c_bot] = 0.0f;
    """
    kern = mx.fast.metal_kernel(
        name=f"vdiff_interior_closure_v2_l{nlev}",
        input_names=[
            "meta_i",
            "params_c",
            "u_in",
            "v_in",
            "tp_in",
            "qv_in",
            "geop_in",
            "state_tr",
            "cf_in",
            "p_half",
            "prev_tke_thv",
            "ustar_cor",
        ],
        output_names=["cond_int_out", "vars_out", "km_kh_out", "pbl_out"],
        header=_VDIFF_HEADER,
        source=src,
    )
    _CLOSURE_MLX_CACHE[nlev] = kern
    return kern


def _get_fwd_mlx_kernel(nlev: int):
    kern = _FWD_MLX_CACHE.get(nlev)
    if kern is not None:
        return kern

    nlevm1 = nlev - 1
    src = f"""
        const int NLEV = {nlev};
        const int NLEVM1 = {nlevm1};

        uint col = thread_position_in_grid.x;
        uint ncols = uint(meta_i[0]);
        if (col >= ncols) return;

        float dt = params_f[0];
        float tpfac1 = params_f[1];
        float tpfac2 = params_f[2];
        float dt_fac = dt * tpfac1;

        uint ncell = uint(NLEV) * ncols;
        uint ncell_m1 = uint(NLEVM1) * ncols;

        float k_sfc_mom = sfc_mom_in[0 * ncols + col];
        float u_s = sfc_mom_in[1 * ncols + col];
        float v_s = sfc_mom_in[2 * ncols + col];
        float ctke_sfc = dt_fac * sfc_mom_in[4 * ncols + col];
        float cthv_sfc = dt_fac * sfc_mom_in[5 * ncols + col];
        float tke_sfc = sfc_mom_in[6 * ncols + col];

        float cp0 = 0.0f, cp1 = 0.0f, cp2 = 0.0f, cp3 = 0.0f;
        float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
        float dp4 = 0.0f, dp5 = 0.0f, dp6 = 0.0f, dp7 = 0.0f;

        float gm0_prev = 0.0f, gm1_prev = 0.0f;
        float mtke_prev = 0.0f, mthv_prev = 0.0f;
        float piv_m1_last = 1.0f;

        float ph_upper = p_half[col];
        float pf_cur = tp_in[1 * ncell + col];
        float ctke_cur = dt_fac * cond_int[2 * ncell_m1 + col];
        float cthv_cur = dt_fac * cond_int[3 * ncell_m1 + col];

        for (int k = 0; k < NLEV; ++k) {{
            uint ck = uint(k) * ncols + col;
            float ph_lower = p_half[uint(k + 1) * ncols + col];
            float inv_dp = 1.0f / (ph_lower - ph_upper);

            float gm0_cur = (k < NLEVM1) ? (dt_fac * cond_int[0 * ncell_m1 + ck]) : 0.0f;
            float gm1_cur = (k < NLEVM1) ? (dt_fac * cond_int[1 * ncell_m1 + ck]) : 0.0f;

            float a_m0 = (k == 0) ? 0.0f : (-gm0_prev * inv_dp);
            float c_m0 = (k < NLEVM1) ? (-gm0_cur * inv_dp) : 0.0f;
            float b_m0 = 1.0f - a_m0 - c_m0 + ((k == NLEVM1) ? k_sfc_mom : 0.0f);

            float a_m1 = (k == 0) ? 0.0f : (-gm1_prev * inv_dp);
            float c_m1 = (k < NLEVM1) ? (-gm1_cur * inv_dp) : 0.0f;
            float b_m1 = 1.0f - a_m1 - c_m1;

            float a_m4 = 0.0f, c_m4 = 0.0f, b_m4 = 1.0f;
            float a_m5 = 0.0f, c_m5 = 0.0f, b_m5 = 1.0f;
            if (k < NLEVM1) {{
                uint ckp1 = uint(k + 1) * ncols + col;
                float pf_next = tp_in[1 * ncell + ckp1];
                float inv_dpm = 1.0f / (pf_next - pf_cur);
                float ctke_next = (k + 1 < NLEVM1)
                    ? (dt_fac * cond_int[2 * ncell_m1 + ckp1])
                    : ctke_sfc;
                float cthv_next = (k + 1 < NLEVM1)
                    ? (dt_fac * cond_int[3 * ncell_m1 + ckp1])
                    : cthv_sfc;
                float mtke_cur = 0.5f * (ctke_cur + ctke_next);
                float mthv_cur = 0.5f * (cthv_cur + cthv_next);

                a_m4 = (k == 0) ? 0.0f : (-mtke_prev * inv_dpm);
                c_m4 = -mtke_cur * inv_dpm;
                b_m4 = 1.0f - a_m4 - c_m4;

                a_m5 = (k == 0) ? 0.0f : (-mthv_prev * inv_dpm);
                c_m5 = -mthv_cur * inv_dpm;
                b_m5 = 1.0f - a_m5 - c_m5;

                mtke_prev = mtke_cur;
                mthv_prev = mthv_cur;
                pf_cur = pf_next;
                ctke_cur = ctke_next;
                cthv_cur = cthv_next;
            }}

            float d0 = tpfac2 * vars_in[0 * ncell + ck];
            float d1 = tpfac2 * vars_in[1 * ncell + ck];
            if (k == NLEVM1) {{
                d0 += tpfac2 * k_sfc_mom * u_s;
                d1 += tpfac2 * k_sfc_mom * v_s;
            }}
            float d2 = tpfac2 * vars_in[2 * ncell + ck];
            float d3 = tpfac2 * vars_in[3 * ncell + ck];
            float d4 = tpfac2 * vars_in[4 * ncell + ck];
            float d5 = tpfac2 * vars_in[5 * ncell + ck];
            float d6 = tpfac2 * ((k == NLEVM1) ? tke_sfc : vars_in[6 * ncell + ck]);
            float d7 = tpfac2 * vars_in[7 * ncell + ck];

            float piv0 = safe_pivot_f32((k == 0) ? b_m0 : (b_m0 - a_m0 * cp0));
            float piv1 = safe_pivot_f32((k == 0) ? b_m1 : (b_m1 - a_m1 * cp1));
            float piv2 = safe_pivot_f32((k == 0) ? b_m4 : (b_m4 - a_m4 * cp2));
            float piv3 = safe_pivot_f32((k == 0) ? b_m5 : (b_m5 - a_m5 * cp3));

            float inv_piv0 = 1.0f / piv0;
            float inv_piv1 = 1.0f / piv1;
            float inv_piv2 = 1.0f / piv2;
            float inv_piv3 = 1.0f / piv3;

            dp0 = ((k == 0) ? d0 : (d0 - a_m0 * dp0)) * inv_piv0;
            dp1 = ((k == 0) ? d1 : (d1 - a_m0 * dp1)) * inv_piv0;
            dp2 = ((k == 0) ? d2 : (d2 - a_m1 * dp2)) * inv_piv1;
            dp3 = ((k == 0) ? d3 : (d3 - a_m1 * dp3)) * inv_piv1;
            dp4 = ((k == 0) ? d4 : (d4 - a_m1 * dp4)) * inv_piv1;
            dp5 = ((k == 0) ? d5 : (d5 - a_m1 * dp5)) * inv_piv1;
            dp6 = ((k == 0) ? d6 : (d6 - a_m4 * dp6)) * inv_piv2;
            dp7 = ((k == 0) ? d7 : (d7 - a_m5 * dp7)) * inv_piv3;

            dp_out[0 * ncell + ck] = dp0;
            dp_out[1 * ncell + ck] = dp1;
            dp_out[2 * ncell + ck] = dp2;
            dp_out[3 * ncell + ck] = dp3;
            dp_out[4 * ncell + ck] = dp4;
            dp_out[5 * ncell + ck] = dp5;
            dp_out[6 * ncell + ck] = dp6;
            dp_out[7 * ncell + ck] = dp7;

            if (k < NLEVM1) {{
                cp0 = c_m0 * inv_piv0;
                cp1 = c_m1 * inv_piv1;
                cp2 = c_m4 * inv_piv2;
                cp3 = c_m5 * inv_piv3;
                cp_out[0 * ncell_m1 + ck] = cp0;
                cp_out[1 * ncell_m1 + ck] = cp1;
                cp_out[2 * ncell_m1 + ck] = cp2;
                cp_out[3 * ncell_m1 + ck] = cp3;
            }} else {{
                piv_m1_last = piv1;
            }}

            gm0_prev = gm0_cur;
            gm1_prev = gm1_cur;
            ph_upper = ph_lower;
        }}
        (void)piv_m1_last;
    """
    kern = mx.fast.metal_kernel(
        name=f"vdiff_thomas_fwd_mlx_v2_l{nlev}",
        input_names=[
            "meta_i",
            "params_f",
            "p_half",
            "tp_in",
            "cond_int",
            "vars_in",
            "sfc_mom_in",
        ],
        output_names=["cp_out", "dp_out"],
        header=_VDIFF_HEADER,
        source=src,
    )
    _FWD_MLX_CACHE[nlev] = kern
    return kern


def _get_bwd_mlx_kernel(nlev: int):
    kern = _BWD_MLX_CACHE.get(nlev)
    if kern is not None:
        return kern

    nlevm1 = nlev - 1
    src = f"""
        const int NLEV = {nlev};
        const int NLEVM1 = {nlevm1};

        uint col = thread_position_in_grid.x;
        uint ncols = uint(meta_i[0]);
        if (col >= ncols) return;
        int couple_flag = meta_i[1];

        float dt = params_f[0];
        float inv_dt = 1.0f / dt;
        float tpfac1 = params_f[1];
        float tpfac2 = params_f[2];
        float tpfac3 = params_f[3];
        float tpfac4 = 1.0f + tpfac3;
        float totte_min = params_f[4];
        float inv_cpd = 1.0f / params_f[5];
        float vtmpc2 = params_f[6];

        uint ncell = uint(NLEV) * ncols;
        uint ncell_m1 = uint(NLEVM1) * ncols;

        float u_s = sfc_mom_in[1 * ncols + col];
        float v_s = sfc_mom_in[2 * ncols + col];
        float rho_cmom = sfc_mom_in[3 * ncols + col];
        float tke_sfc = sfc_mom_in[6 * ncols + col];

        uint c_bot = uint(NLEVM1) * ncols + col;
        float bb0 = dp_in[0 * ncell + c_bot];
        float bb1 = dp_in[1 * ncell + c_bot];
        float bb2 = (couple_flag != 0) ? sfc_mom_in[7 * ncols + col] : dp_in[2 * ncell + c_bot];
        float bb3 = (couple_flag != 0) ? sfc_mom_in[8 * ncols + col] : dp_in[3 * ncell + c_bot];
        float bb4 = dp_in[4 * ncell + c_bot];
        float bb5 = dp_in[5 * ncell + c_bot];
        float bb6 = dp_in[6 * ncell + c_bot];
        float bb7 = dp_in[7 * ncell + c_bot];

        stress_out[0 * ncols + col] = (couple_flag != 0)
            ? (rho_cmom * tpfac1 * (bb0 - tpfac2 * u_s))
            : 0.0f;
        stress_out[1 * ncols + col] = (couple_flag != 0)
            ? (rho_cmom * tpfac1 * (bb1 - tpfac2 * v_s))
            : 0.0f;

        for (int k = NLEVM1; k >= 0; --k) {{
            uint ck = uint(k) * ncols + col;
            if (k < NLEVM1) {{
                float cp0 = cp_in[0 * ncell_m1 + ck];
                float cp1 = cp_in[1 * ncell_m1 + ck];
                float cp2 = cp_in[2 * ncell_m1 + ck];
                float cp3 = cp_in[3 * ncell_m1 + ck];
                bb0 = dp_in[0 * ncell + ck] - cp0 * bb0;
                bb1 = dp_in[1 * ncell + ck] - cp0 * bb1;
                bb2 = dp_in[2 * ncell + ck] - cp1 * bb2;
                bb3 = dp_in[3 * ncell + ck] - cp1 * bb3;
                bb4 = dp_in[4 * ncell + ck] - cp1 * bb4;
                bb5 = dp_in[5 * ncell + ck] - cp1 * bb5;
                bb6 = dp_in[6 * ncell + ck] - cp2 * bb6;
                bb7 = dp_in[7 * ncell + ck] - cp3 * bb7;
            }}

            float u_old = vars_in[0 * ncell + ck];
            float v_old = vars_in[1 * ncell + ck];
            float x_old = vars_in[2 * ncell + ck];
            float qv_old = vars_in[3 * ncell + ck];
            float qc_old = vars_in[4 * ncell + ck];
            float qi_old = vars_in[5 * ncell + ck];
            float tke_post = (k == NLEVM1) ? tke_sfc : vars_in[6 * ncell + ck];
            float thv_post = vars_in[7 * ncell + ck];
            float t_old = tp_in[0 * ncell + ck];

            float u_new = bb0 + tpfac3 * u_old;
            float v_new = bb1 + tpfac3 * v_old;
            float dissip = 0.5f * (
                (tpfac2 * u_old - bb0) * (tpfac4 * u_old + bb0)
                + (tpfac2 * v_old - bb1) * (tpfac4 * v_old + bb1)
            );
            float x_new = bb2 + tpfac3 * x_old;
            float moist = 1.0f + vtmpc2 * qv_old;
            float t_new = t_old + (x_new - x_old + dissip * inv_cpd) / moist;
            float qv_new = bb3 + tpfac3 * qv_old;
            float qc_new = bb4 + tpfac3 * qc_old;
            float qi_new = bb5 + tpfac3 * qi_old;
            float tke_new = max(bb6 + tpfac3 * tke_post, totte_min);
            float thv_new = max(bb7 + tpfac3 * thv_post, totte_min);

            tend_out[0 * ncell + ck] = (u_new - u_old) * inv_dt;
            tend_out[1 * ncell + ck] = (v_new - v_old) * inv_dt;
            tend_out[2 * ncell + ck] = (t_new - t_old) * inv_dt;
            tend_out[3 * ncell + ck] = (qv_new - qv_old) * inv_dt;
            tend_out[4 * ncell + ck] = (qc_new - qc_old) * inv_dt;
            tend_out[5 * ncell + ck] = (qi_new - qi_old) * inv_dt;
            tke_thv_out[0 * ncell + ck] = tke_new;
            if (k == NLEVM1 - 1) {{
                tke_thv_out[1 * ncell + ck] = thv_new;
                tke_thv_out[1 * ncell + c_bot] = thv_new;
                thvsig_out[0 * ncols + col] = sqrt(thv_new);
            }} else if (k < NLEVM1 - 1) {{
                tke_thv_out[1 * ncell + ck] = thv_new;
            }}
        }}
    """
    kern = mx.fast.metal_kernel(
        name=f"vdiff_thomas_bwd_mlx_v2_l{nlev}",
        input_names=[
            "meta_i",
            "params_f",
            "cp_in",
            "dp_in",
            "vars_in",
            "tp_in",
            "sfc_mom_in",
        ],
        output_names=["tend_out", "tke_thv_out", "stress_out", "thvsig_out"],
        header=_VDIFF_HEADER,
        source=src,
    )
    _BWD_MLX_CACHE[nlev] = kern
    return kern


def _get_prep_jit(
    couple_surface: bool,
    land_mode: str,
    prescribed_land: bool,
    has_radiation: bool,
    has_optics_land: bool,
    has_optics_ice: bool,
    has_coriolis: bool,
    has_glacier: bool,
    has_forest: bool,
    has_soilw_rel: bool,
    has_land_skin_forcing: bool,
    has_ocean_u: bool,
    has_ocean_v: bool,
    has_carried_land: bool,
    has_carried_ice: bool,
    has_solve_albedo: bool,
    has_ice_solve_albedo: bool,
):
    key = (
        couple_surface,
        land_mode,
        prescribed_land,
        has_radiation,
        has_optics_land,
        has_optics_ice,
        has_coriolis,
        has_glacier,
        has_forest,
        has_soilw_rel,
        has_land_skin_forcing,
        has_ocean_u,
        has_ocean_v,
        has_carried_land,
        has_carried_ice,
        has_solve_albedo,
        has_ice_solve_albedo,
    )
    fn = _PREP_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    from jcm.physics.forcing.echam_boundary_conditions import (
        SurfaceOpticsParameters,
    )
    from jcm.physics.vertical_diffusion.tte_tke.vertical_diffusion import (
        _lowest_virtual_potential_temperature,
        _tile_virtual_potential_temperature,
        prepare_vertical_diffusion_state,
    )

    use_slim = land_mode == "slim"

    @jax.jit
    def _prep(
        u_wind,
        v_wind,
        temperature,
        qv,
        geopotential,
        qc,
        qi,
        cloud_fraction,
        pressure_full,
        pressure_half,
        height_full,
        height_half,
        prev_vdiff,
        surface_in,
        rad_sw_down,
        rad_lw_down,
        optics,
        slim_carry,
        forcing: ForcingData,
        fmask,
        coriolis_in,
        dt,
        params,
        land_p,
        ice_p,
        slim_p,
    ):
        nlev, ncols = temperature.shape
        nsfc_type = 3
        tke = prev_vdiff.tke.reshape(nlev, ncols)
        thv_variance = prev_vdiff.thv_variance.reshape(nlev, ncols)
        coriolis = coriolis_in if has_coriolis else None

        land_fraction = fmask.reshape(ncols)
        sea_ice_fraction = jnp.clip(
            forcing.sice_am.reshape(ncols), 0.0, 1.0 - land_fraction
        )
        water_fraction = 1.0 - land_fraction - sea_ice_fraction
        surface_fraction = jnp.stack(
            [water_fraction, sea_ice_fraction, land_fraction], axis=1
        )

        sst_col = forcing.sea_surface_temperature.reshape(ncols)
        stl_col = forcing.stl_am.reshape(ncols)

        slim_data = slim_props = None
        if use_slim:
            slim_props = slim_column_properties(forcing, ncols, slim_p)
            slim_data = slim_resolve_state(
                slim_carry, forcing, slim_props, ncols, slim_p
            )
            land_temp_col = slim_data.soil_temperature[0]
        elif prescribed_land:
            src_skin = (
                forcing.land_skin_temperature
                if has_land_skin_forcing
                else forcing.stl_am
            )
            land_temp_col = src_skin.reshape(ncols)
        elif not has_carried_land:
            land_temp_col = stl_col
        else:
            carried = surface_in.land_surface_temperature.reshape(ncols)
            land_temp_col = jnp.where(carried > 0.0, carried, stl_col)

        carried_ice = (
            surface_in.ice_surface_temperature.reshape(ncols)
            if has_carried_ice
            else None
        )
        ice_temp_col = carried_ice_temperature(
            carried_ice, sst_col, sea_ice_fraction, ice_p
        )
        surface_temperature = jnp.stack(
            [sst_col, ice_temp_col, land_temp_col], axis=1
        )

        prev_u_star_tile = jnp.asarray(
            prev_vdiff.surface_friction_velocity_tile
        ).reshape(ncols, nsfc_type)
        z0_water_momentum = compute_ocean_roughness(
            prev_u_star_tile[:, 0], cchar=params.cchar
        )
        if use_slim:
            z0_land_momentum = (
                slim_p.momentum_roughness_fraction * slim_props["roughness"]
            ).astype(z0_water_momentum.dtype)
        else:
            z0_land_momentum = jnp.full(ncols, 0.01, dtype=temperature.dtype)
        roughness = jnp.stack(
            [
                z0_water_momentum,
                jnp.full(ncols, 1e-3, dtype=temperature.dtype),
                z0_land_momentum,
            ],
            axis=1,
        )
        z0_water = roughness[:, 0] * jnp.exp(
            2.0 - 86.276 * roughness[:, 0] ** 0.375
        )
        z0_ice = roughness[:, 1]
        z0_land = (
            slim_p.heat_roughness_fraction * roughness[:, 2]
            if use_slim
            else roughness[:, 2]
        )
        roughness_heat = jnp.stack([z0_water, z0_ice, z0_land], axis=1)

        zeros = jnp.zeros(ncols, dtype=temperature.dtype)
        glac_col = (
            forcing.glacier_fraction.reshape(ncols) if has_glacier else zeros
        )
        snowc_col = jnp.clip(forcing.snowc_am.reshape(ncols), 0.0, 1.0)
        snow_col = land_snow_cover(snowc_col, glac_col)

        w_root = jnp.clip(forcing.soilw_am.reshape(ncols), 0.0, 1.0)
        w_upper = jnp.clip(
            (
                forcing.soilw_rel if has_soilw_rel else forcing.soilw_am
            ).reshape(ncols),
            0.0,
            1.0,
        )
        veg_col = (
            jnp.clip(forcing.forest_fraction.reshape(ncols), 0.0, 1.0)
            if has_forest
            else zeros
        )
        sw_down = rad_sw_down.reshape(ncols) if has_radiation else zeros
        lw_down = rad_lw_down.reshape(ncols) if has_radiation else zeros
        if has_optics_land:
            land_albedo = optics["land_albedo"].reshape(ncols)
            land_emissivity = optics["land_emissivity"].reshape(ncols)
        else:
            land_albedo = jnp.clip(
                jnp.asarray(forcing.alb0).reshape(ncols), 0.0, 1.0
            )
            land_emissivity = jnp.full(
                ncols,
                SurfaceOpticsParameters().land_emissivity,
                dtype=temperature.dtype,
            )
        if has_solve_albedo:
            solve_alb = surface_in.land_albedo_at_solve.reshape(ncols)
            land_albedo = jnp.where(solve_alb > 0.0, solve_alb, land_albedo)
        land_sw_net = sw_down * (1.0 - land_albedo)

        if has_optics_ice:
            ice_albedo = optics["ice_albedo"].reshape(ncols)
            ice_emissivity = optics["ice_emissivity"].reshape(ncols)
        else:
            ice_albedo = albedo_scheme.sea_ice_albedo(
                ice_temp_col, EchamSurfaceAlbedoParameters()
            )
            ice_emissivity = jnp.full(
                ncols,
                SurfaceOpticsParameters().seaice_emissivity,
                dtype=temperature.dtype,
            )
        if has_ice_solve_albedo:
            ice_solve_alb = surface_in.ice_albedo_at_solve.reshape(ncols)
            ice_albedo = jnp.where(
                ice_solve_alb > 0.0, ice_solve_alb, ice_albedo
            )
        ice_sw_net = sw_down * (1.0 - ice_albedo)

        canopy_conductance = jsbach_land.unstressed_canopy_conductance(
            land_p.leaf_area_index, land_p.par_fraction * land_sw_net, land_p
        )
        prev_exchange = jnp.asarray(
            prev_vdiff.surface_exchange_heat
        ).reshape(ncols, nsfc_type)
        p_sfc = pressure_half[-1].reshape(ncols)
        q_sat_land = saturation_specific_humidity(land_temp_col, p_sfc)
        bare_h = jsbach_land.bare_soil_relative_humidity(w_upper)
        cair_land, csat_land, stress = jsbach_land.humidity_factors(
            bare_h,
            w_root,
            snowc_col,
            glac_col,
            veg_col,
            canopy_conductance,
            prev_exchange[:, 2],
            qv[-1].reshape(ncols),
            q_sat_land,
            land_p,
        )
        cold_start = prev_exchange[:, 2] <= 0.0
        cair_land = jnp.where(cold_start, 0.0, cair_land)
        csat_land = jnp.where(cold_start, 0.0, csat_land)

        slim_inputs = None
        if use_slim:
            glacier = slim_props["glc_mask"]
            beta = slim_land.bucket_beta(
                slim_data.water, slim_props["bucketdepth"], slim_p
            )
            snow_on = slim_land.snow_indicator(slim_data.snow, glacier, slim_p)
            beta_eff = snow_on + (1.0 - snow_on) * beta
            factor = jnp.where(
                cold_start,
                beta_eff,
                slim_land.evaporation_factor(
                    beta,
                    snow_on,
                    prev_exchange[:, 2],
                    slim_props["evap_res"],
                    slim_p,
                ),
            )
            cair_land = csat_land = factor
            stress = beta
            bare_h = jnp.zeros_like(bare_h)
            canopy_conductance = jnp.zeros_like(canopy_conductance)
            z, dz, zh, max_water = slim_land.soil_layer_geometry(slim_p)
            _, cv, tkh = slim_land.soil_thermal_properties(
                slim_props["soil_tk_1d"],
                slim_props["soil_cv_1d"],
                slim_props["glc_tk_1d"],
                slim_props["glc_cv_1d"],
                glacier,
                z,
                zh,
            )
            dtype_s = temperature.dtype
            slim_inputs = SlimColumnInputs(
                soil_temperature=slim_data.soil_temperature.astype(dtype_s),
                soil_ice=slim_data.soil_ice.astype(dtype_s),
                heat_capacity=cv.astype(dtype_s),
                interface_conductivity=tkh.astype(dtype_s),
                depth=z.astype(dtype_s),
                thickness=dz.astype(dtype_s),
                max_water=max_water.astype(dtype_s),
                snow=slim_data.snow,
                glacier=glacier,
                beta_effective=beta_eff,
                snow_on=snow_on,
                evaporative_resistance=slim_props["evap_res"],
                available_water=jnp.where(
                    glacier > 0.5, jnp.inf, slim_data.water + slim_data.snow
                ),
                params=slim_p,
            )

        dtype = temperature.dtype
        cair_land, csat_land, stress, bare_h, canopy_conductance = (
            x.astype(dtype)
            for x in (
                cair_land,
                csat_land,
                stress,
                bare_h,
                canopy_conductance,
            )
        )
        ones = jnp.ones(ncols, dtype)
        surface_cair = jnp.stack([ones, ones, cair_land], axis=1)
        surface_csat = jnp.stack([ones, ones, csat_land], axis=1)

        land_inputs = None
        if couple_surface and has_radiation:
            heat_capacity, conductance = (
                x.astype(dtype)
                for x in jsbach_land.top_layer_thermal_properties(
                    snowc_col, glac_col, land_p
                )
            )
            melt_capped = (glac_col > 0.0) | (
                (1.0 - glac_col)
                * snowc_col
                * land_p.full_cover_snow_water_equivalent
                > land_p.critical_snow_depth
            )
            _, dqs_land = saturation_specific_humidity_and_derivative(
                land_temp_col, p_sfc
            )
            land_inputs = LandBalanceInputs(
                temperature=land_temp_col,
                soil_temperature=stl_col,
                saturation_slope=dqs_land,
                net_shortwave=land_sw_net,
                longwave_down=lw_down,
                emissivity=land_emissivity,
                heat_capacity=heat_capacity,
                conductance=conductance,
                melt_capped=melt_capped,
                params=land_p,
                slim=slim_inputs,
            )

        land_sublimation = (
            snow_col
            if slim_inputs is None
            else (slim_inputs.snow_on * csat_land).astype(snow_col.dtype)
        )
        surface_sublimation_fraction = jnp.stack(
            [zeros, ones, land_sublimation], axis=1
        )
        ocean_u = forcing.ocean_u.reshape(ncols) if has_ocean_u else zeros
        ocean_v = forcing.ocean_v.reshape(ncols) if has_ocean_v else zeros

        ph_sfc = jnp.stack([pressure_half[-2], pressure_half[-1]], axis=1)
        hh_sfc = jnp.stack([height_half[-2], height_half[-1]], axis=1)
        vdiff_state_sfc = prepare_vertical_diffusion_state(
            u=u_wind[-1].reshape(ncols, 1),
            v=v_wind[-1].reshape(ncols, 1),
            temperature=temperature[-1].reshape(ncols, 1),
            qv=qv[-1].reshape(ncols, 1),
            qc=qc[-1].reshape(ncols, 1),
            qi=qi[-1].reshape(ncols, 1),
            cloud_fraction=cloud_fraction[-1].reshape(ncols, 1),
            pressure_full=pressure_full[-1].reshape(ncols, 1),
            pressure_half=ph_sfc,
            geopotential=geopotential[-1].reshape(ncols, 1),
            height_full=height_full[-1].reshape(ncols, 1),
            height_half=hh_sfc,
            surface_temperature=surface_temperature,
            surface_fraction=surface_fraction,
            roughness_length=roughness,
            roughness_heat=roughness_heat,
            surface_wetness=surface_csat,
            surface_sublimation_fraction=surface_sublimation_fraction,
            surface_cair=surface_cair,
            surface_csat=surface_csat,
            ocean_u=ocean_u,
            ocean_v=ocean_v,
            tke=tke[-1].reshape(ncols, 1),
            thv_variance=thv_variance[-1].reshape(ncols, 1),
            friction_velocity=jnp.asarray(
                prev_vdiff.surface_friction_velocity
            ).reshape(ncols),
            coriolis=coriolis,
        )

        # Compute interior buoyancy, shear, and Richardson number directly on
        # native (nlev, ncols) layout without any 3-D (ncols, nlev) transposes.
        qx = qc + qi
        theta = temperature * (c.p0 / pressure_full) ** (c.rd / c.cpd)
        theta_v = theta * (1.0 + c.vtmpc1 * qv - qx)
        latent = jnp.where(temperature >= c.tmelt, c.alhc, c.alhs)
        theta_l = theta - (latent / c.cpd) * theta / temperature * qx
        qs = saturation_specific_humidity(temperature, pressure_full)
        ph_den = pressure_half[:-2] - pressure_half[2:]
        w_up = (pressure_half[:-2] - pressure_half[1:-1]) / ph_den
        w_dn = (pressure_half[1:-1] - pressure_half[2:]) / ph_den

        def _mid(fld):
            return w_up * fld[:-1] + w_dn * fld[1:]

        zhh = geopotential[:-1] - geopotential[1:]
        qs_mid = _mid(qs)
        dus1, dus2 = cloud_weighted_buoyancy_multipliers(
            _mid(latent),
            _mid(temperature),
            _mid(qx) + _mid(qv),
            qs_mid,
            _mid(cloud_fraction),
        )
        q_total = qv + qx
        teldif = (theta_l[:-1] - theta_l[1:]) / zhh * c.grav
        qddif = (q_total[:-1] - q_total[1:]) / zhh * c.grav
        buoyancy_lvl = (
            (teldif * dus1 + _mid(theta) * dus2 * qddif) * c.grav / _mid(theta_v)
        )
        shear_lvl = (
            (u_wind[:-1] - u_wind[1:]) ** 2 + (v_wind[:-1] - v_wind[1:]) ** 2
        ) * (c.grav / zhh) ** 2
        ri_lvl = richardson_number(buoyancy_lvl, shear_lvl)

        u_star_prev = jnp.where(
            vdiff_state_sfc.friction_velocity > 0.0,
            vdiff_state_sfc.friction_velocity,
            1.0,
        )
        cor_col = zeros if coriolis is None else coriolis

        closure = interior_closure(
            temperature=temperature,
            qv=qv,
            qc=qc,
            qi=qi,
            pressure_full=pressure_full,
            pressure_half=pressure_half,
            geopotential=geopotential,
            buoyancy=buoyancy_lvl,
            shear=shear_lvl,
            ri=ri_lvl,
            prev_tke=tke[:-1],
            prev_thv_variance=thv_variance[:-1],
            friction_velocity=u_star_prev,
            coriolis=cor_col,
            dt=dt,
            params=params,
        )
        zero_row_lvl = jnp.zeros((1, ncols), dtype=dtype)
        km_lvl = jnp.concatenate([closure.km, zero_row_lvl], axis=0)
        kh_lvl = jnp.concatenate([closure.kh, zero_row_lvl], axis=0)
        dummy_col_1 = zeros.reshape(ncols, 1)

        diag_turb = compute_turbulence_diagnostics(
            vdiff_state_sfc,
            params,
            dummy_col_1,
            dummy_col_1,
            dummy_col_1,
            boundary_layer_height=closure.pbl.geopotential / c.grav,
            boundary_layer_level=closure.pbl.level,
            richardson_number=dummy_col_1,
            mixing_length=dummy_col_1,
        )

        rho_s = _surface_air_density(vdiff_state_sfc)
        u_tile_eff, v_tile_eff = tile_effective_wind(vdiff_state_sfc)
        wind_speed_tile_eff = jnp.sqrt(
            jnp.maximum(u_tile_eff**2 + v_tile_eff**2, 1.0e-30)
        )
        tke_surface = surface_tke_boundary(
            momentum_exchange=diag_turb.surface_exchange_momentum,
            heat_exchange=diag_turb.surface_exchange_heat,
            wind_speed=wind_speed_tile_eff,
            thv_surface=_tile_virtual_potential_temperature(vdiff_state_sfc),
            thv_air=_lowest_virtual_potential_temperature(vdiff_state_sfc),
            fraction=surface_fraction,
            pbl_geopotential=closure.pbl.geopotential,
            lowest_geopotential=closure.geopotential_above_surface[-1],
            params=params,
        )
        g_rho = c.grav * rho_s
        cond_mom_lvl = jnp.concatenate(
            [closure.conductance_momentum, zero_row_lvl], axis=0
        )
        cond_heat_lvl = jnp.concatenate(
            [closure.conductance_heat, zero_row_lvl], axis=0
        )
        cond_tke_lvl = jnp.concatenate(
            [
                closure.conductance_tke,
                (
                    g_rho
                    * jnp.sum(
                        surface_fraction * diag_turb.surface_exchange_momentum,
                        axis=1,
                    )
                )[None, :],
            ],
            axis=0,
        )
        cond_thv_lvl = jnp.concatenate(
            [
                closure.conductance_thv,
                (
                    g_rho
                    * jnp.sum(
                        surface_fraction * diag_turb.surface_exchange_heat,
                        axis=1,
                    )
                )[None, :],
            ],
            axis=0,
        )
        cond_stack = jnp.stack(
            [cond_mom_lvl, cond_heat_lvl, cond_tke_lvl, cond_thv_lvl], axis=0
        )

        post_tke_lvl = jnp.concatenate(
            [closure.tke, tke_surface[None, :]], axis=0
        )
        post_thv_lvl = jnp.concatenate(
            [closure.thv_variance, closure.thv_variance[-1:]], axis=0
        )
        heat_var_lvl = (
            temperature * (1.0 + c.vtmpc2 * qv)
            + closure.geopotential_above_surface / c.cpd
        )
        vars_stack = jnp.stack(
            [
                u_wind,
                v_wind,
                heat_var_lvl,
                qv,
                qc,
                qi,
                post_tke_lvl,
                post_thv_lvl,
            ],
            axis=0,
        )

        if couple_surface:
            c_mom = jnp.sum(
                surface_fraction * diag_turb.surface_exchange_momentum, axis=1
            )
            non_land_fraction = 1.0 - land_fraction
            u_s = ocean_u * non_land_fraction
            v_s = ocean_v * non_land_fraction
            dp_bot = pressure_half[-1] - pressure_half[-2]
            k_sfc_mom = dt * params.tpfac1 * rho_s * c_mom * c.grav / dp_bot
            rho_cmom = rho_s * c_mom
            qsat_tiles = saturation_specific_humidity(
                surface_temperature, p_sfc[:, None]
            )
            surface_tiles = SurfaceTiles(
                fraction=surface_fraction,
                exchange_heat=diag_turb.surface_exchange_heat,
                exchange_moisture=diag_turb.surface_exchange_moisture,
                cair=jnp.clip(surface_cair, 0.0, 1.0),
                csat=jnp.clip(surface_csat, 0.0, 1.0),
                temperature=surface_temperature,
                saturation_humidity=qsat_tiles,
                sublimation_fraction=surface_sublimation_fraction,
                land=land_inputs,
            )
        else:
            k_sfc_mom = u_s = v_s = rho_cmom = zeros
            surface_tiles = None

        sfc_mom_stack = jnp.stack([k_sfc_mom, u_s, v_s, rho_cmom], axis=0)
        params_f = jnp.stack(
            [
                jnp.asarray(dt, dtype=jnp.float32),
                jnp.asarray(params.tpfac1, dtype=jnp.float32),
                jnp.asarray(params.tpfac2, dtype=jnp.float32),
                jnp.asarray(params.tpfac3, dtype=jnp.float32),
                jnp.asarray(params.totte_min, dtype=jnp.float32),
                jnp.asarray(c.cpd, dtype=jnp.float32),
                jnp.asarray(c.vtmpc2, dtype=jnp.float32),
            ],
            axis=0,
        )

        aux = (
            vdiff_state_sfc,
            surface_tiles,
            diag_turb,
            km_lvl,
            kh_lvl,
            surface_fraction,
            sea_ice_fraction,
            ice_temp_col,
            ice_sw_net,
            ice_emissivity,
            lw_down,
            land_temp_col,
            stl_col,
            cair_land,
            csat_land,
            stress,
            bare_h,
            canopy_conductance,
            slim_data,
            z0_land_momentum,
        )
        return (
            cond_stack,
            vars_stack,
            sfc_mom_stack,
            params_f,
            aux,
        )

    _PREP_JIT_CACHE[key] = _prep
    return _prep


def _get_couple_jit():
    fn = _COUPLE_JIT_CACHE.get(0)
    if fn is not None:
        return fn

    dummy_sys = VDiffMatrixSystem(None, None, None, None, None)

    @jax.jit
    def _couple(vdiff_state, params, dt, surface_tiles, elim_tq):
        dp_t_bot = elim_tq[0][:, None]
        dp_q_bot = elim_tq[1][:, None]
        den_tq = elim_tq[2]
        eliminated_tq = (None, dp_t_bot, den_tq, None, dp_q_bot, den_tq)
        bot_t, bot_q, fluxes, land_out = couple_surface_tiles(
            vdiff_state,
            params,
            dummy_sys,
            dt,
            surface_tiles,
            eliminated_tq=eliminated_tq,
            skip_backsub=True,
        )
        bot_tq = jnp.stack([bot_t, bot_q], axis=0)
        return bot_tq, fluxes, land_out

    _COUPLE_JIT_CACHE[0] = _couple
    return _couple


def _get_post_jit(
    couple_surface: bool,
    has_radiation: bool,
    prescribed_land: bool,
    use_slim: bool,
    has_northern: bool,
    stacked_mode: bool,
    mlx_mode: bool = False,
    need_thermo_qci: bool = True,
):
    key = (
        couple_surface,
        has_radiation,
        prescribed_land,
        use_slim,
        has_northern,
        stacked_mode,
        mlx_mode,
        need_thermo_qci,
    )
    fn = _POST_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    @jax.jit
    def _post(
        tend_stack,
        tke_thv_stack,
        stress_stack,
        fluxes_dict,
        land_out,
        prev_vdiff,
        surface_in,
        diag_turb,
        km_lvl,
        kh_lvl,
        surface_fraction,
        sea_ice_fraction,
        ice_temp_col,
        ice_sw_net,
        ice_emissivity,
        lw_down,
        land_temp_col,
        stl_col,
        cair_land,
        csat_land,
        stress,
        bare_h,
        canopy_conductance,
        slim_data,
        z0_land_momentum,
        northern_in,
        ice_p,
        dt,
        thermo_diag,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        acc_qc,
        acc_qi,
    ):
        u_tend = tend_stack[0]
        v_tend = tend_stack[1]
        temp_tend = tend_stack[2]
        qv_tend = tend_stack[3]
        if mlx_mode and not need_thermo_qci:
            qc_tend = None
            qi_tend = None
        else:
            qc_tend = tend_stack[4]
            qi_tend = tend_stack[5]
        new_tke = tke_thv_stack[0]
        new_thv_var = tke_thv_stack[1]
        new_thv_sigma = jnp.sqrt(new_thv_var[-2])

        ncols = ice_temp_col.shape[0]
        zeros = jnp.zeros(ncols, dtype=ice_temp_col.dtype)
        stress_u = stress_stack[0]
        stress_v = stress_stack[1]

        if couple_surface:
            sfc_fluxes = VDiffSurfaceFluxes(
                stress_u=stress_u, stress_v=stress_v, **fluxes_dict
            )
        else:
            sfc_fluxes = VDiffSurfaceFluxes(
                stress_u=zeros,
                stress_v=zeros,
                evaporation=zeros,
                sensible_heat=zeros,
                sensible_heat_dry=zeros,
                latent_heat=zeros,
            )

        vdiff_out = prev_vdiff.copy(
            tke=new_tke,
            thv_variance=new_thv_var,
            thv_sigma=new_thv_sigma,
            km=km_lvl,
            kh=kh_lvl,
            qv_tendency=qv_tend,
            surface_exchange_heat=diag_turb.surface_exchange_heat,
            surface_exchange_moisture=diag_turb.surface_exchange_moisture,
            surface_exchange_momentum=diag_turb.surface_exchange_momentum,
            pbl_height=diag_turb.boundary_layer_height,
            pbl_level=diag_turb.boundary_layer_level,
            surface_friction_velocity=diag_turb.friction_velocity,
            surface_friction_velocity_tile=diag_turb.surface_friction_velocity_tile,
            wind_10m=diag_turb.wind_10m,
            wind_10m_u=diag_turb.wind_10m_u,
            wind_10m_v=diag_turb.wind_10m_v,
            wind_10m_reduction=diag_turb.wind_10m_reduction,
            heat_2m_reduction=diag_turb.heat_2m_reduction,
            wind_10m_tile=diag_turb.wind_10m_tile,
            wind_10m_u_tile=diag_turb.wind_10m_u_tile,
            wind_10m_v_tile=diag_turb.wind_10m_v_tile,
            wind_10m_current_relative=diag_turb.wind_10m_current_relative,
            surface_fraction=surface_fraction,
            surface_evaporation=sfc_fluxes.evaporation,
            surface_sensible_heat=sfc_fluxes.sensible_heat,
            surface_sensible_heat_dry=sfc_fluxes.sensible_heat_dry,
            surface_latent_heat=sfc_fluxes.latent_heat,
            surface_stress_u=sfc_fluxes.stress_u,
            surface_stress_v=sfc_fluxes.stress_v,
        )

        thermo_next = advance_thermo_run(
            thermo_diag,
            dt,
            d_temperature=temp_tend,
            d_specific_humidity=qv_tend,
            d_qc=qc_tend,
            d_qi=qi_tend,
        )

        if couple_surface and has_radiation:
            ice_net_flux = (
                ice_sw_net
                + ice_emissivity * lw_down
                - ice_emissivity * c.sbc * ice_temp_col**4
                - sfc_fluxes.sensible_heat_tile[:, 1]
                - sfc_fluxes.latent_heat_tile[:, 1]
            )
            northern = (
                northern_in if has_northern else jnp.ones(ncols, dtype=bool)
            )
            ice_new, ice_conduction, ice_melt = update_ice_surface_temperature(
                ice_temp_col,
                ice_net_flux,
                ice_thickness(northern, ice_p),
                dt,
                ice_p,
            )
            has_ice = sea_ice_fraction > 0.0
            ice_new = jnp.where(has_ice, ice_new, ice_temp_col).astype(
                ice_temp_col.dtype
            )
            ice_balance = dict(
                ice_net_heat_flux=jnp.where(has_ice, ice_net_flux, 0.0),
                ice_conductive_heat_flux=jnp.where(
                    has_ice, ice_conduction, 0.0
                ),
                ice_melt_residual_flux=jnp.where(has_ice, ice_melt, 0.0),
            )
        else:
            ice_new = ice_temp_col
            ice_balance = dict(
                ice_net_heat_flux=zeros,
                ice_conductive_heat_flux=zeros,
                ice_melt_residual_flux=zeros,
            )

        if land_out is None:
            balance = {
                name: zeros
                for name in (
                    "land_net_radiation",
                    "land_sensible_heat_flux",
                    "land_latent_heat_flux",
                    "ground_heat_flux",
                    "snow_melt_heat_flux",
                    "land_heat_storage",
                    "land_evaporation",
                    "land_energy_residual",
                )
            }
            new_land_temperature = (
                land_temp_col if prescribed_land else stl_col
            )
        else:
            balance = dict(
                land_net_radiation=land_out.net_radiation,
                land_sensible_heat_flux=land_out.sensible_heat_flux,
                land_latent_heat_flux=land_out.latent_heat_flux,
                ground_heat_flux=land_out.ground_heat_flux,
                snow_melt_heat_flux=land_out.melt_heat_flux,
                land_heat_storage=land_out.heat_storage,
                land_evaporation=land_out.evaporation,
                land_energy_residual=land_out.energy_residual,
            )
            new_land_temperature = land_out.temperature

        slim_new = None
        if use_slim:
            land_area_e = zeros if land_out is None else land_out.evaporation
            if land_out is not None and land_out.slim is not None:
                so = land_out.slim
                cair_land = csat_land = so.evaporation_factor
                slim_new = slim_data.copy(
                    soil_temperature=so.soil_temperature,
                    soil_ice=so.soil_ice,
                    snow_melt=so.snow_melt,
                    melt_heat_flux=so.melt_heat_flux,
                    phase_change_heat_flux=so.phase_change_heat_flux,
                    soil_heat_flux=so.soil_heat_flux,
                    evaporation=land_area_e,
                    beta=stress,
                    evaporation_factor=so.evaporation_factor,
                    roughness_length_momentum=z0_land_momentum,
                )
            else:
                slim_new = slim_data.copy(
                    snow_melt=zeros,
                    melt_heat_flux=zeros,
                    phase_change_heat_flux=zeros,
                    soil_heat_flux=zeros,
                    evaporation=land_area_e,
                    beta=stress,
                    evaporation_factor=csat_land,
                    roughness_length_momentum=z0_land_momentum,
                )
            new_land_temperature = slim_new.soil_temperature[0]

        surface_out = surface_in.copy(
            land_surface_temperature=new_land_temperature,
            ice_surface_temperature=ice_new,
            **ice_balance,
            cair=cair_land,
            csat=csat_land,
            water_stress_factor=stress,
            bare_soil_humidity=bare_h,
            canopy_conductance=canopy_conductance,
            **balance,
        )

        if mlx_mode:
            return (
                acc_u + u_tend,
                acc_v + v_tend,
                acc_t + temp_tend,
                acc_q + qv_tend,
                vdiff_out,
                surface_out,
                slim_new,
                thermo_next.get("thermo_run"),
            )
        if stacked_mode:
            return (
                acc_u + u_tend,
                acc_v + v_tend,
                acc_t + temp_tend,
                acc_q + qv_tend,
                acc_qc + qc_tend,
                acc_qi + qi_tend,
                vdiff_out,
                surface_out,
                slim_new,
                thermo_next.get("thermo_run"),
            )
        tendency = PhysicsTendency(
            u_wind=u_tend,
            v_wind=v_tend,
            temperature=temp_tend,
            specific_humidity=qv_tend,
            tracers={"qc": qc_tend, "qi": qi_tend},
        )
        return (
            tendency,
            vdiff_out,
            surface_out,
            slim_new,
            thermo_next.get("thermo_run"),
        )

    _POST_JIT_CACHE[key] = _post
    return _post


def _execute_core(
    term: Any,
    u_wind: jax.Array,
    v_wind: jax.Array,
    temperature: jax.Array,
    qv: jax.Array,
    geopotential: jax.Array,
    qc: jax.Array,
    qi: jax.Array,
    diagnostics: dict,
    forcing: ForcingData,
    terrain: Any,
    dt: Any,
    return_tend_mx: bool = False,
    need_jax_qci: bool = False,
):
    nlev, ncols = temperature.shape
    params = term.params.get_value()
    land_p = term.land_params.get_value()
    ice_p = term.ice_params.get_value()
    slim_p = None if term.slim_params is None else term.slim_params.get_value()
    prescribed_land = (
        jsbach_land.check_land_temperature_mode(land_p) == "prescribed"
    )

    pressure_full = diagnostics["pressure_full"]
    pressure_half = diagnostics["pressure_half"]
    height_full = diagnostics["height_full"]
    height_half = diagnostics["height_half"]
    prev_vdiff = diagnostics.get(
        "vertical_diffusion", VerticalDiffusionData.zeros((ncols,), nlev)
    )
    surface_in = diagnostics["surface"]
    radiation = diagnostics.get("radiation")
    optics = diagnostics.get(SURFACE_OPTICS_KEY)
    cor_var = getattr(term, "_coriolis", None)
    coriolis = None if cor_var is None else cor_var.get_value()
    north_var = getattr(term, "_northern", None)
    northern = None if north_var is None else north_var.get_value()

    use_slim = slim_p is not None
    slim_carry = None
    if use_slim:
        slim_carry = diagnostics.get(SLIM_LAND_KEY)
        if slim_carry is None:
            slim_carry = SlimLandData.zeros((ncols,))

    prep_fn = _get_prep_jit(
        couple_surface=bool(term.couple_surface),
        land_mode=term.land_model,
        prescribed_land=prescribed_land,
        has_radiation=radiation is not None,
        has_optics_land=bool(optics is not None and "land_albedo" in optics),
        has_optics_ice=bool(optics is not None and "ice_albedo" in optics),
        has_coriolis=coriolis is not None,
        has_glacier=forcing.glacier_fraction is not None,
        has_forest=forcing.forest_fraction is not None,
        has_soilw_rel=forcing.soilw_rel is not None,
        has_land_skin_forcing=forcing.land_skin_temperature is not None,
        has_ocean_u=forcing.ocean_u is not None,
        has_ocean_v=forcing.ocean_v is not None,
        has_carried_land=getattr(surface_in, "land_surface_temperature", None)
        is not None,
        has_carried_ice=getattr(surface_in, "ice_surface_temperature", None)
        is not None,
        has_solve_albedo=getattr(surface_in, "land_albedo_at_solve", None)
        is not None,
        has_ice_solve_albedo=getattr(surface_in, "ice_albedo_at_solve", None)
        is not None,
    )

    dt_f32 = jnp.asarray(dt, dtype=jnp.float32)
    rad_sw_down = None if radiation is None else radiation.surface_sw_down
    rad_lw_down = None if radiation is None else radiation.surface_lw_down
    forcing_lite = ForcingData(
        alb0=forcing.alb0,
        sice_am=forcing.sice_am,
        snowc_am=forcing.snowc_am,
        soilw_am=forcing.soilw_am,
        soilw_rel=forcing.soilw_rel,
        forest_fraction=forcing.forest_fraction,
        glacier_fraction=forcing.glacier_fraction,
        stl_am=forcing.stl_am,
        sea_surface_temperature=forcing.sea_surface_temperature,
        co2_vmr=None,
        ch4_vmr=None,
        n2o_vmr=None,
        aerosol_year_weight=None,
        aerosol_ann_cycle=None,
        solar=None,
        ozone_climatology=None,
        ocean_u=forcing.ocean_u,
        ocean_v=forcing.ocean_v,
        land_skin_temperature=forcing.land_skin_temperature,
        slim_properties=forcing.slim_properties,
    )
    cond_stack, vars_stack, sfc_mom_stack, params_f, aux = prep_fn(
        u_wind,
        v_wind,
        temperature,
        qv,
        geopotential,
        qc,
        qi,
        diagnostics["clouds"].cloud_fraction,
        pressure_full,
        pressure_half,
        height_full,
        height_half,
        prev_vdiff,
        surface_in,
        rad_sw_down,
        rad_lw_down,
        optics,
        slim_carry,
        forcing_lite,
        terrain.fmask,
        coriolis,
        dt_f32,
        params,
        land_p,
        ice_p,
        slim_p,
    )

    from jcm.physics._mps_staged import jax_to_mx

    couple_flag = 1 if term.couple_surface else 0
    meta_mx = mx.array([ncols, couple_flag], dtype=mx.int32)
    params_mx = jax_to_mx(params_f)
    p_half_mx = jax_to_mx(pressure_half)
    p_full_mx = jax_to_mx(pressure_full)
    cond_mx = jax_to_mx(cond_stack)
    vars_mx = jax_to_mx(vars_stack)
    sfc_mom_mx = jax_to_mx(sfc_mom_stack)
    temp_mx = jax_to_mx(temperature)

    fwd_kern = _get_fwd_kernel(nlev)
    gx = ((ncols + 255) // 256) * 256
    cp_mx, dp_mx, elim_tq_mx = fwd_kern(
        inputs=[
            meta_mx,
            params_mx,
            p_half_mx,
            p_full_mx,
            cond_mx,
            vars_mx,
            sfc_mom_mx,
        ],
        grid=(gx, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(4, nlev - 1, ncols), (8, nlev, ncols), (3, ncols)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )

    vdiff_state = aux[0]
    surface_tiles = aux[1]
    if term.couple_surface:
        mx.eval(elim_tq_mx)
        elim_tq_jax = jax.device_put(np.array(elim_tq_mx, copy=False))
        bot_tq_jax, fluxes_dict, land_out = _get_couple_jit()(
            vdiff_state, params, dt_f32, surface_tiles, elim_tq_jax
        )
        bot_tq_mx = jax_to_mx(bot_tq_jax)
    else:
        bot_tq_mx = mx.zeros((2, ncols), dtype=mx.float32)
        fluxes_dict = None
        land_out = None

    bwd_kern = _get_bwd_kernel(nlev)
    tend_mx, tke_thv_mx, stress_mx = bwd_kern(
        inputs=[
            meta_mx,
            params_mx,
            cp_mx,
            dp_mx,
            vars_mx,
            temp_mx,
            sfc_mom_mx,
            bot_tq_mx,
        ],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(6, nlev, ncols), (2, nlev, ncols), (2, ncols)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    if return_tend_mx and not need_jax_qci:
        tend4_mx = tend_mx[:4]
        mx.eval(tend_mx, tend4_mx, tke_thv_mx, stress_mx)
        tend_jax = jax.device_put(np.array(tend4_mx, copy=False))
    else:
        mx.eval(tend_mx, tke_thv_mx, stress_mx)
        tend_jax = jax.device_put(np.array(tend_mx, copy=False))
    tke_thv_jax = jax.device_put(np.array(tke_thv_mx, copy=False))
    stress_jax = jax.device_put(np.array(stress_mx, copy=False))

    return (
        (tend_jax, tend_mx) if return_tend_mx else tend_jax,
        tke_thv_jax,
        stress_jax,
        fluxes_dict,
        land_out,
        prev_vdiff,
        surface_in,
        aux,
        northern,
        ice_p,
        dt_f32,
        prescribed_land,
        use_slim,
        radiation is not None,
    )


def run_tte_tke_term_metal(
    term: Any,
    state: Any,
    diagnostics: dict,
    forcing: ForcingData,
    terrain: Any,
):
    """Execute `TteTkeVerticalDiffusion.__call__` via coalesced Metal Thomas kernels."""
    zeros_3d = jnp.zeros_like(state.temperature)
    qc = state.tracers.get("qc", zeros_3d)
    qi = state.tracers.get("qi", zeros_3d)
    dt = diagnostics["_dt_seconds"]

    (
        tend_jax,
        tke_thv_jax,
        stress_jax,
        fluxes_dict,
        land_out,
        prev_vdiff,
        surface_in,
        aux,
        northern,
        ice_p,
        dt_f32,
        prescribed_land,
        use_slim,
        has_radiation,
    ) = _execute_core(
        term,
        state.u_wind,
        state.v_wind,
        state.temperature,
        state.specific_humidity,
        state.geopotential,
        qc,
        qi,
        diagnostics,
        forcing,
        terrain,
        dt,
    )

    thermo_sub = (
        {"thermo_run": diagnostics["thermo_run"]}
        if "thermo_run" in diagnostics
        else {}
    )
    post_fn = _get_post_jit(
        couple_surface=bool(term.couple_surface),
        has_radiation=has_radiation,
        prescribed_land=prescribed_land,
        use_slim=use_slim,
        has_northern=northern is not None,
        stacked_mode=False,
    )
    tendency, vdiff_out, surface_out, slim_new, thermo_run_out = post_fn(
        tend_jax,
        tke_thv_jax,
        stress_jax,
        fluxes_dict,
        land_out,
        prev_vdiff,
        surface_in,
        *aux[2:],
        northern,
        ice_p,
        dt_f32,
        thermo_sub,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    out_diag = {
        **diagnostics,
        "vertical_diffusion": vdiff_out,
        "surface": surface_out,
    }
    if thermo_run_out is not None:
        out_diag["thermo_run"] = thermo_run_out
    if use_slim and slim_new is not None:
        out_diag[SLIM_LAND_KEY] = slim_new
    return tendency, out_diag


def run_tte_tke_mps_stacked(
    term: Any,
    vec_state: Any,
    state_tr_tup: tuple,
    acc_u: jax.Array,
    acc_v: jax.Array,
    acc_t: jax.Array,
    acc_q: jax.Array,
    acc_tr_list: list,
    tr_idx_map: dict[str, int],
    dyn_diag: dict,
    dt_seconds: float,
    forcing: ForcingData,
    terrain: Any,
):
    """Execute `TteTkeVerticalDiffusion._call_mps_stacked` on Metal."""
    if "qc" not in tr_idx_map or "qi" not in tr_idx_map:
        return None
    if not can_use_tte_tke_metal(term, vec_state, dyn_diag, forcing, terrain):
        return None

    qc_idx = tr_idx_map["qc"]
    qi_idx = tr_idx_map["qi"]
    qc = state_tr_tup[qc_idx]
    qi = state_tr_tup[qi_idx]

    (
        tend_jax,
        tke_thv_jax,
        stress_jax,
        fluxes_dict,
        land_out,
        prev_vdiff,
        surface_in,
        aux,
        northern,
        ice_p,
        dt_f32,
        prescribed_land,
        use_slim,
        has_radiation,
    ) = _execute_core(
        term,
        vec_state.u_wind,
        vec_state.v_wind,
        vec_state.temperature,
        vec_state.specific_humidity,
        vec_state.geopotential,
        qc,
        qi,
        dyn_diag,
        forcing,
        terrain,
        dt_seconds,
    )

    thermo_sub = (
        {"thermo_run": dyn_diag["thermo_run"]}
        if "thermo_run" in dyn_diag
        else {}
    )
    post_fn = _get_post_jit(
        couple_surface=bool(term.couple_surface),
        has_radiation=has_radiation,
        prescribed_land=prescribed_land,
        use_slim=use_slim,
        has_northern=northern is not None,
        stacked_mode=True,
    )
    (
        new_u,
        new_v,
        new_t,
        new_q,
        new_qc,
        new_qi,
        vdiff_out,
        surface_out,
        slim_new,
        thermo_run_out,
    ) = post_fn(
        tend_jax,
        tke_thv_jax,
        stress_jax,
        fluxes_dict,
        land_out,
        prev_vdiff,
        surface_in,
        *aux[2:],
        northern,
        ice_p,
        dt_f32,
        thermo_sub,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        acc_tr_list[qc_idx],
        acc_tr_list[qi_idx],
    )
    acc_tr_list[qc_idx] = new_qc
    acc_tr_list[qi_idx] = new_qi
    out_diag = {
        **dyn_diag,
        "vertical_diffusion": vdiff_out,
        "surface": surface_out,
    }
    if thermo_run_out is not None:
        out_diag["thermo_run"] = thermo_run_out
    if use_slim and slim_new is not None:
        out_diag[SLIM_LAND_KEY] = slim_new
    return new_u, new_v, new_t, new_q, acc_tr_list, out_diag


_CORIOLIS_MX_CACHE: dict[tuple[int, int], tuple[Any, Any]] = {}


def _get_coriolis_1d_mx(coriolis: Any, ncols: int):
    if coriolis is None:
        key = (0, ncols)
        cached = _CORIOLIS_MX_CACHE.get(key)
        if cached is not None:
            return cached[1]
        arr_mx = mx.zeros((ncols,), dtype=mx.float32)
        mx.eval(arr_mx)
        _CORIOLIS_MX_CACHE[key] = (None, arr_mx)
        return arr_mx
    key = (id(coriolis), ncols)
    cached = _CORIOLIS_MX_CACHE.get(key)
    if cached is not None and cached[0] is coriolis:
        return cached[1]
    arr_mx = mx.array(
        np.array(coriolis, copy=False).reshape(ncols).astype(np.float32, copy=False)
    )
    mx.eval(arr_mx)
    if len(_CORIOLIS_MX_CACHE) >= 8:
        _CORIOLIS_MX_CACHE.clear()
    _CORIOLIS_MX_CACHE[key] = (coriolis, arr_mx)
    return arr_mx


def _get_prep_sfc_jit(
    couple_surface: bool,
    land_mode: str,
    prescribed_land: bool,
    has_radiation: bool,
    has_optics_land: bool,
    has_optics_ice: bool,
    has_coriolis: bool,
    has_northern: bool,
    has_glacier: bool,
    has_forest: bool,
    has_soilw_rel: bool,
    has_land_skin_forcing: bool,
    has_ocean_u: bool,
    has_ocean_v: bool,
    has_carried_land: bool,
    has_carried_ice: bool,
    has_solve_albedo: bool,
    has_ice_solve_albedo: bool,
):
    key = (
        couple_surface,
        land_mode,
        prescribed_land,
        has_radiation,
        has_optics_land,
        has_optics_ice,
        has_coriolis,
        has_northern,
        has_glacier,
        has_forest,
        has_soilw_rel,
        has_land_skin_forcing,
        has_ocean_u,
        has_ocean_v,
        has_carried_land,
        has_carried_ice,
        has_solve_albedo,
        has_ice_solve_albedo,
    )
    fn = _PREP_SFC_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    from jcm.physics.forcing.echam_boundary_conditions import (
        SurfaceOpticsParameters,
    )
    from jcm.physics.vertical_diffusion.tte_tke.vertical_diffusion import (
        _lowest_virtual_potential_temperature,
        _tile_virtual_potential_temperature,
        prepare_vertical_diffusion_state,
    )

    use_slim = land_mode == "slim"
    dummy_sys = VDiffMatrixSystem(None, None, None, None, None)

    @jax.jit
    def _prep_sfc(
        pbl_16,
        prev_ustar_tile_in,
        prev_exch_heat_in,
        prev_ustar_in,
        surface_in,
        rad_sw_down,
        rad_lw_down,
        optics,
        slim_carry,
        forcing: ForcingData,
        fmask,
        coriolis_in,
        northern_in,
        dt,
        params,
        land_p,
        ice_p,
        slim_p,
    ):
        ncols = pbl_16.shape[1]
        dtype = pbl_16.dtype
        nsfc_type = 3
        coriolis = coriolis_in if has_coriolis else None

        pbl_geo = pbl_16[0]
        pbl_lvl = pbl_16[1].astype(jnp.int32)
        pgeom_bot = pbl_16[2]
        tke_bot = pbl_16[3]
        thv_bot = pbl_16[4]
        u_bot = pbl_16[5]
        v_bot = pbl_16[6]
        t_bot = pbl_16[7]
        qv_bot = pbl_16[8]
        qc_bot = pbl_16[9]
        qi_bot = pbl_16[10]
        cf_bot = pbl_16[11]
        pf_bot = pbl_16[12]
        ph_m2 = pbl_16[13]
        ph_m1 = pbl_16[14]
        geo_bot = pbl_16[15]

        land_fraction = fmask.reshape(ncols)
        sea_ice_fraction = jnp.clip(
            forcing.sice_am.reshape(ncols), 0.0, 1.0 - land_fraction
        )
        water_fraction = 1.0 - land_fraction - sea_ice_fraction
        surface_fraction = jnp.stack(
            [water_fraction, sea_ice_fraction, land_fraction], axis=1
        )

        sst_col = forcing.sea_surface_temperature.reshape(ncols)
        stl_col = forcing.stl_am.reshape(ncols)

        slim_data = slim_props = None
        if use_slim:
            slim_props = slim_column_properties(forcing, ncols, slim_p)
            slim_data = slim_resolve_state(
                slim_carry, forcing, slim_props, ncols, slim_p
            )
            land_temp_col = slim_data.soil_temperature[0]
        elif prescribed_land:
            src_skin = (
                forcing.land_skin_temperature
                if has_land_skin_forcing
                else forcing.stl_am
            )
            land_temp_col = src_skin.reshape(ncols)
        elif not has_carried_land:
            land_temp_col = stl_col
        else:
            carried = surface_in.land_surface_temperature.reshape(ncols)
            land_temp_col = jnp.where(carried > 0.0, carried, stl_col)

        carried_ice = (
            surface_in.ice_surface_temperature.reshape(ncols)
            if has_carried_ice
            else None
        )
        ice_temp_col = carried_ice_temperature(
            carried_ice, sst_col, sea_ice_fraction, ice_p
        )
        surface_temperature = jnp.stack(
            [sst_col, ice_temp_col, land_temp_col], axis=1
        )

        prev_u_star_tile = jnp.asarray(prev_ustar_tile_in).reshape(
            ncols, nsfc_type
        )
        z0_water_momentum = compute_ocean_roughness(
            prev_u_star_tile[:, 0], cchar=params.cchar
        )
        if use_slim:
            z0_land_momentum = (
                slim_p.momentum_roughness_fraction * slim_props["roughness"]
            ).astype(z0_water_momentum.dtype)
        else:
            z0_land_momentum = jnp.full(ncols, 0.01, dtype=dtype)
        roughness = jnp.stack(
            [
                z0_water_momentum,
                jnp.full(ncols, 1e-3, dtype=dtype),
                z0_land_momentum,
            ],
            axis=1,
        )
        z0_water = roughness[:, 0] * jnp.exp(
            2.0 - 86.276 * roughness[:, 0] ** 0.375
        )
        z0_ice = roughness[:, 1]
        z0_land = (
            slim_p.heat_roughness_fraction * roughness[:, 2]
            if use_slim
            else roughness[:, 2]
        )
        roughness_heat = jnp.stack([z0_water, z0_ice, z0_land], axis=1)

        zeros = jnp.zeros(ncols, dtype=dtype)
        glac_col = (
            forcing.glacier_fraction.reshape(ncols) if has_glacier else zeros
        )
        snowc_col = jnp.clip(forcing.snowc_am.reshape(ncols), 0.0, 1.0)
        snow_col = land_snow_cover(snowc_col, glac_col)

        w_root = jnp.clip(forcing.soilw_am.reshape(ncols), 0.0, 1.0)
        w_upper = jnp.clip(
            (
                forcing.soilw_rel if has_soilw_rel else forcing.soilw_am
            ).reshape(ncols),
            0.0,
            1.0,
        )
        veg_col = (
            jnp.clip(forcing.forest_fraction.reshape(ncols), 0.0, 1.0)
            if has_forest
            else zeros
        )
        sw_down = rad_sw_down.reshape(ncols) if has_radiation else zeros
        lw_down = rad_lw_down.reshape(ncols) if has_radiation else zeros
        if has_optics_land:
            land_albedo = optics["land_albedo"].reshape(ncols)
            land_emissivity = optics["land_emissivity"].reshape(ncols)
        else:
            land_albedo = jnp.clip(
                jnp.asarray(forcing.alb0).reshape(ncols), 0.0, 1.0
            )
            land_emissivity = jnp.full(
                ncols,
                SurfaceOpticsParameters().land_emissivity,
                dtype=dtype,
            )
        if has_solve_albedo:
            solve_alb = surface_in.land_albedo_at_solve.reshape(ncols)
            land_albedo = jnp.where(solve_alb > 0.0, solve_alb, land_albedo)
        land_sw_net = sw_down * (1.0 - land_albedo)

        if has_optics_ice:
            ice_albedo = optics["ice_albedo"].reshape(ncols)
            ice_emissivity = optics["ice_emissivity"].reshape(ncols)
        else:
            ice_albedo = albedo_scheme.sea_ice_albedo(
                ice_temp_col, EchamSurfaceAlbedoParameters()
            )
            ice_emissivity = jnp.full(
                ncols,
                SurfaceOpticsParameters().seaice_emissivity,
                dtype=dtype,
            )
        if has_ice_solve_albedo:
            ice_solve_alb = surface_in.ice_albedo_at_solve.reshape(ncols)
            ice_albedo = jnp.where(
                ice_solve_alb > 0.0, ice_solve_alb, ice_albedo
            )
        ice_sw_net = sw_down * (1.0 - ice_albedo)

        prev_exchange = jnp.asarray(prev_exch_heat_in).reshape(ncols, nsfc_type)
        cold_start = prev_exchange[:, 2] <= 0.0

        slim_inputs = None
        if use_slim:
            glacier = slim_props["glc_mask"]
            beta = slim_land.bucket_beta(
                slim_data.water, slim_props["bucketdepth"], slim_p
            )
            snow_on = slim_land.snow_indicator(slim_data.snow, glacier, slim_p)
            beta_eff = snow_on + (1.0 - snow_on) * beta
            factor = jnp.where(
                cold_start,
                beta_eff,
                slim_land.evaporation_factor(
                    beta,
                    snow_on,
                    prev_exchange[:, 2],
                    slim_props["evap_res"],
                    slim_p,
                ),
            )
            cair_land = csat_land = factor
            stress = beta
            bare_h = zeros
            canopy_conductance = zeros
            z, dz, zh, max_water = slim_land.soil_layer_geometry(slim_p)
            _, cv, tkh = slim_land.soil_thermal_properties(
                slim_props["soil_tk_1d"],
                slim_props["soil_cv_1d"],
                slim_props["glc_tk_1d"],
                slim_props["glc_cv_1d"],
                glacier,
                z,
                zh,
            )
            slim_inputs = SlimColumnInputs(
                soil_temperature=slim_data.soil_temperature.astype(dtype),
                soil_ice=slim_data.soil_ice.astype(dtype),
                heat_capacity=cv.astype(dtype),
                interface_conductivity=tkh.astype(dtype),
                depth=z.astype(dtype),
                thickness=dz.astype(dtype),
                max_water=max_water.astype(dtype),
                snow=slim_data.snow,
                glacier=glacier,
                beta_effective=beta_eff,
                snow_on=snow_on,
                evaporative_resistance=slim_props["evap_res"],
                available_water=jnp.where(
                    glacier > 0.5, jnp.inf, slim_data.water + slim_data.snow
                ),
                params=slim_p,
            )
        else:
            canopy_conductance = jsbach_land.unstressed_canopy_conductance(
                land_p.leaf_area_index, land_p.par_fraction * land_sw_net, land_p
            )
            q_sat_land = saturation_specific_humidity(land_temp_col, ph_m1)
            bare_h = jsbach_land.bare_soil_relative_humidity(w_upper)
            cair_land, csat_land, stress = jsbach_land.humidity_factors(
                bare_h,
                w_root,
                snowc_col,
                glac_col,
                veg_col,
                canopy_conductance,
                prev_exchange[:, 2],
                qv_bot,
                q_sat_land,
                land_p,
            )
            cair_land = jnp.where(cold_start, 0.0, cair_land)
            csat_land = jnp.where(cold_start, 0.0, csat_land)

        p_sfc = ph_m1

        cair_land, csat_land, stress, bare_h, canopy_conductance = (
            x.astype(dtype)
            for x in (
                cair_land,
                csat_land,
                stress,
                bare_h,
                canopy_conductance,
            )
        )
        ones = jnp.ones(ncols, dtype)
        surface_cair = jnp.stack([ones, ones, cair_land], axis=1)
        surface_csat = jnp.stack([ones, ones, csat_land], axis=1)

        land_inputs = None
        if couple_surface and has_radiation:
            heat_capacity, conductance = (
                x.astype(dtype)
                for x in jsbach_land.top_layer_thermal_properties(
                    snowc_col, glac_col, land_p
                )
            )
            melt_capped = (glac_col > 0.0) | (
                (1.0 - glac_col)
                * snowc_col
                * land_p.full_cover_snow_water_equivalent
                > land_p.critical_snow_depth
            )
            _, dqs_land = saturation_specific_humidity_and_derivative(
                land_temp_col, p_sfc
            )
            land_inputs = LandBalanceInputs(
                temperature=land_temp_col,
                soil_temperature=stl_col,
                saturation_slope=dqs_land,
                net_shortwave=land_sw_net,
                longwave_down=lw_down,
                emissivity=land_emissivity,
                heat_capacity=heat_capacity,
                conductance=conductance,
                melt_capped=melt_capped,
                params=land_p,
                slim=slim_inputs,
            )

        land_sublimation = (
            snow_col
            if slim_inputs is None
            else (slim_inputs.snow_on * csat_land).astype(snow_col.dtype)
        )
        surface_sublimation_fraction = jnp.stack(
            [zeros, ones, land_sublimation], axis=1
        )
        ocean_u = forcing.ocean_u.reshape(ncols) if has_ocean_u else zeros
        ocean_v = forcing.ocean_v.reshape(ncols) if has_ocean_v else zeros

        ph_sfc = jnp.stack([ph_m2, ph_m1], axis=1)
        dummy_col_1 = zeros.reshape(ncols, 1)
        hh_sfc = jnp.zeros((ncols, 2), dtype=dtype)
        vdiff_state_sfc = prepare_vertical_diffusion_state(
            u=u_bot.reshape(ncols, 1),
            v=v_bot.reshape(ncols, 1),
            temperature=t_bot.reshape(ncols, 1),
            qv=qv_bot.reshape(ncols, 1),
            qc=qc_bot.reshape(ncols, 1),
            qi=qi_bot.reshape(ncols, 1),
            cloud_fraction=cf_bot.reshape(ncols, 1),
            pressure_full=pf_bot.reshape(ncols, 1),
            pressure_half=ph_sfc,
            geopotential=geo_bot.reshape(ncols, 1),
            height_full=dummy_col_1,
            height_half=hh_sfc,
            surface_temperature=surface_temperature,
            surface_fraction=surface_fraction,
            roughness_length=roughness,
            roughness_heat=roughness_heat,
            surface_wetness=surface_csat,
            surface_sublimation_fraction=surface_sublimation_fraction,
            surface_cair=surface_cair,
            surface_csat=surface_csat,
            ocean_u=ocean_u,
            ocean_v=ocean_v,
            tke=tke_bot.reshape(ncols, 1),
            thv_variance=thv_bot.reshape(ncols, 1),
            friction_velocity=jnp.asarray(prev_ustar_in).reshape(ncols),
            coriolis=coriolis,
        )

        diag_turb = compute_turbulence_diagnostics(
            vdiff_state_sfc,
            params,
            dummy_col_1,
            dummy_col_1,
            dummy_col_1,
            boundary_layer_height=pbl_geo / c.grav,
            boundary_layer_level=pbl_lvl,
            richardson_number=dummy_col_1,
            mixing_length=dummy_col_1,
        )

        rho_s = _surface_air_density(vdiff_state_sfc)
        u_tile_eff, v_tile_eff = tile_effective_wind(vdiff_state_sfc)
        wind_speed_tile_eff = jnp.sqrt(
            jnp.maximum(u_tile_eff**2 + v_tile_eff**2, 1.0e-30)
        )
        tke_surface = surface_tke_boundary(
            momentum_exchange=diag_turb.surface_exchange_momentum,
            heat_exchange=diag_turb.surface_exchange_heat,
            wind_speed=wind_speed_tile_eff,
            thv_surface=_tile_virtual_potential_temperature(vdiff_state_sfc),
            thv_air=_lowest_virtual_potential_temperature(vdiff_state_sfc),
            fraction=surface_fraction,
            pbl_geopotential=pbl_geo,
            lowest_geopotential=pgeom_bot,
            params=params,
        )
        g_rho = c.grav * rho_s
        c_mom_box = jnp.sum(
            surface_fraction * diag_turb.surface_exchange_momentum, axis=1
        )
        c_heat_box = jnp.sum(
            surface_fraction * diag_turb.surface_exchange_heat, axis=1
        )
        cond_tke_sfc = g_rho * c_mom_box
        cond_thv_sfc = g_rho * c_heat_box

        if couple_surface:
            non_land_fraction = 1.0 - land_fraction
            u_s = ocean_u * non_land_fraction
            v_s = ocean_v * non_land_fraction
            dp_bot = ph_m1 - ph_m2
            k_sfc_mom = dt * params.tpfac1 * rho_s * c_mom_box * c.grav / dp_bot
            rho_cmom = rho_s * c_mom_box
            qsat_tiles = saturation_specific_humidity(
                surface_temperature, p_sfc[:, None]
            )
            surface_tiles = SurfaceTiles(
                fraction=surface_fraction,
                exchange_heat=diag_turb.surface_exchange_heat,
                exchange_moisture=diag_turb.surface_exchange_moisture,
                cair=jnp.clip(surface_cair, 0.0, 1.0),
                csat=jnp.clip(surface_csat, 0.0, 1.0),
                temperature=surface_temperature,
                saturation_humidity=qsat_tiles,
                sublimation_fraction=surface_sublimation_fraction,
                land=land_inputs,
            )
            eliminated_tq = (
                None,
                pbl_16[16][:, None],
                pbl_16[18],
                None,
                pbl_16[17][:, None],
                pbl_16[18],
            )
            bot_t, bot_q, fluxes_dict, land_out = couple_surface_tiles(
                vdiff_state_sfc,
                params,
                dummy_sys,
                dt,
                surface_tiles,
                eliminated_tq=eliminated_tq,
                skip_backsub=True,
            )
        else:
            k_sfc_mom = u_s = v_s = rho_cmom = bot_t = bot_q = zeros
            fluxes_dict = None
            land_out = None

        if couple_surface and has_radiation:
            ice_net_flux = (
                ice_sw_net
                + ice_emissivity * lw_down
                - ice_emissivity * c.sbc * ice_temp_col**4
                - fluxes_dict["sensible_heat_tile"][:, 1]
                - fluxes_dict["latent_heat_tile"][:, 1]
            )
            northern = (
                northern_in if has_northern else jnp.ones(ncols, dtype=bool)
            )
            ice_new, ice_conduction, ice_melt = update_ice_surface_temperature(
                ice_temp_col,
                ice_net_flux,
                ice_thickness(northern, ice_p),
                dt,
                ice_p,
            )
            has_ice = sea_ice_fraction > 0.0
            ice_new = jnp.where(has_ice, ice_new, ice_temp_col).astype(
                ice_temp_col.dtype
            )
            ice_balance = dict(
                ice_net_heat_flux=jnp.where(has_ice, ice_net_flux, 0.0),
                ice_conductive_heat_flux=jnp.where(
                    has_ice, ice_conduction, 0.0
                ),
                ice_melt_residual_flux=jnp.where(has_ice, ice_melt, 0.0),
            )
        else:
            ice_new = ice_temp_col
            ice_balance = dict(
                ice_net_heat_flux=zeros,
                ice_conductive_heat_flux=zeros,
                ice_melt_residual_flux=zeros,
            )

        if land_out is None:
            balance = {
                name: zeros
                for name in (
                    "land_net_radiation",
                    "land_sensible_heat_flux",
                    "land_latent_heat_flux",
                    "ground_heat_flux",
                    "snow_melt_heat_flux",
                    "land_heat_storage",
                    "land_evaporation",
                    "land_energy_residual",
                )
            }
            new_land_temperature = (
                land_temp_col if prescribed_land else stl_col
            )
        else:
            balance = dict(
                land_net_radiation=land_out.net_radiation,
                land_sensible_heat_flux=land_out.sensible_heat_flux,
                land_latent_heat_flux=land_out.latent_heat_flux,
                ground_heat_flux=land_out.ground_heat_flux,
                snow_melt_heat_flux=land_out.melt_heat_flux,
                land_heat_storage=land_out.heat_storage,
                land_evaporation=land_out.evaporation,
                land_energy_residual=land_out.energy_residual,
            )
            new_land_temperature = land_out.temperature

        slim_new = None
        if use_slim:
            land_area_e = zeros if land_out is None else land_out.evaporation
            if land_out is not None and land_out.slim is not None:
                so = land_out.slim
                cair_land = csat_land = so.evaporation_factor
                slim_new = slim_data.copy(
                    soil_temperature=so.soil_temperature,
                    soil_ice=so.soil_ice,
                    snow_melt=so.snow_melt,
                    melt_heat_flux=so.melt_heat_flux,
                    phase_change_heat_flux=so.phase_change_heat_flux,
                    soil_heat_flux=so.soil_heat_flux,
                    evaporation=land_area_e,
                    beta=stress,
                    evaporation_factor=so.evaporation_factor,
                    roughness_length_momentum=z0_land_momentum,
                )
            else:
                slim_new = slim_data.copy(
                    snow_melt=zeros,
                    melt_heat_flux=zeros,
                    phase_change_heat_flux=zeros,
                    soil_heat_flux=zeros,
                    evaporation=land_area_e,
                    beta=stress,
                    evaporation_factor=csat_land,
                    roughness_length_momentum=z0_land_momentum,
                )
            new_land_temperature = slim_new.soil_temperature[0]

        surface_out = surface_in.copy(
            land_surface_temperature=new_land_temperature,
            ice_surface_temperature=ice_new,
            **ice_balance,
            cair=cair_land,
            csat=csat_land,
            water_stress_factor=stress,
            bare_soil_humidity=bare_h,
            canopy_conductance=canopy_conductance,
            **balance,
        )

        sfc_pack_9 = jnp.stack(
            [
                k_sfc_mom,
                u_s,
                v_s,
                rho_cmom,
                cond_tke_sfc,
                cond_thv_sfc,
                tke_surface,
                bot_t,
                bot_q,
            ],
            axis=0,
        )
        aux_sfc = (
            diag_turb,
            surface_fraction,
            fluxes_dict,
            surface_out,
            slim_new,
        )
        return sfc_pack_9, aux_sfc

    _PREP_SFC_JIT_CACHE[key] = _prep_sfc
    return _prep_sfc


def _get_post_sfc_jit(
    couple_surface: bool,
    need_thermo_qci: bool,
    defer_3d: bool,
):
    key = (
        couple_surface,
        need_thermo_qci,
        defer_3d,
    )
    fn = _POST_SFC_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    @jax.jit
    def _post_sfc(
        tend_stack,
        vd4_or_none,
        stress_stack,
        dt,
        thermo_diag,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
    ):
        u_tend = tend_stack[0]
        v_tend = tend_stack[1]
        temp_tend = tend_stack[2]
        qv_tend = tend_stack[3]
        if need_thermo_qci:
            qc_tend = tend_stack[4]
            qi_tend = tend_stack[5]
        else:
            qc_tend = None
            qi_tend = None

        ncols = stress_stack.shape[1]
        if couple_surface:
            stress_u = stress_stack[0]
            stress_v = stress_stack[1]
            zeros = None
        else:
            zeros = jnp.zeros(ncols, dtype=stress_stack.dtype)
            stress_u = zeros
            stress_v = zeros

        vd_slices = (
            None
            if defer_3d
            else (
                vd4_or_none[0],
                vd4_or_none[1],
                vd4_or_none[2],
                vd4_or_none[3],
            )
        )

        thermo_next = advance_thermo_run(
            thermo_diag,
            dt,
            d_temperature=temp_tend,
            d_specific_humidity=qv_tend,
            d_qc=qc_tend,
            d_qi=qi_tend,
        )
        return (
            acc_u + u_tend,
            acc_v + v_tend,
            acc_t + temp_tend,
            acc_q + qv_tend,
            qv_tend,
            stress_u,
            stress_v,
            zeros,
            vd_slices,
            thermo_next.get("thermo_run"),
        )

    _POST_SFC_JIT_CACHE[key] = _post_sfc
    return _post_sfc


def _scalar_float(x: Any) -> float:
    if isinstance(x, (bool, int, float, np.number, np.bool_)):
        return float(x)
    return float(np.asarray(x))


def _scalar_bool(x: Any) -> bool:
    if isinstance(x, (bool, int, float, np.number, np.bool_)):
        return bool(x)
    return bool(np.asarray(x))


_VDIFF_PARAMS_MX_CACHE: dict[tuple[Any, ...], tuple[tuple[Any, ...], Any, Any, int]] = {}


def _get_vdiff_params_mx(dt_f: float, params: Any) -> tuple[Any, Any, int]:
    raw_refs = (
        params.lrce,
        params.closure_h1,
        params.closure_h2,
        params.closure_m1,
        params.closure_m2,
        params.closure_m4,
        params.totte_min,
        params.mixing_length_asymptote,
        params.pbl_dynamic_height_factor,
        params.louis_cb,
        params.louis_cc,
        params.tpfac1,
        params.tpfac2,
        params.tpfac3,
        c.physical_constants,
    )
    key = (dt_f, *(id(v) for v in raw_refs))
    cached = _VDIFF_PARAMS_MX_CACHE.get(key)
    if cached is not None and all(a is b for a, b in zip(cached[0], raw_refs)):
        return cached[1], cached[2], cached[3]
    lrce_flag = 1 if _scalar_bool(params.lrce) else 0
    shn = (
        _scalar_float(params.closure_h1)
        * _scalar_float(params.closure_h2)
        * float(np.sqrt(2.0))
    )
    smn = (
        shn
        * _scalar_float(params.closure_m1)
        * _scalar_float(params.closure_m2)
        / _scalar_float(params.closure_m4)
    )
    da1 = 1.0 / (smn * smn * smn)
    totte_min_f = _scalar_float(params.totte_min)
    params_c_mx = mx.array(
        [
            dt_f,
            _scalar_float(params.mixing_length_asymptote),
            _scalar_float(params.pbl_dynamic_height_factor),
            _scalar_float(params.louis_cb),
            _scalar_float(params.louis_cc),
            shn,
            smn,
            da1,
            totte_min_f,
            float(c.p0),
            float(c.rd),
            float(c.rv),
            float(c.cpd),
            float(c.vtmpc1),
            float(c.vtmpc2),
            float(c.alhc),
            float(c.alhs),
            float(c.tmelt),
            float(c.grav),
            float(c.karman_const),
            _scalar_float(params.tpfac1),
            _scalar_float(params.tpfac2),
        ],
        dtype=mx.float32,
    )
    params_mx = mx.array(
        [
            dt_f,
            _scalar_float(params.tpfac1),
            _scalar_float(params.tpfac2),
            _scalar_float(params.tpfac3),
            totte_min_f,
            float(c.cpd),
            float(c.vtmpc2),
        ],
        dtype=mx.float32,
    )
    mx.eval(params_c_mx, params_mx)
    if len(_VDIFF_PARAMS_MX_CACHE) >= 8:
        _VDIFF_PARAMS_MX_CACHE.clear()
    _VDIFF_PARAMS_MX_CACHE[key] = (raw_refs, params_c_mx, params_mx, lrce_flag)
    return params_c_mx, params_mx, lrce_flag


def run_tte_tke_mps_mlx(
    term: Any,
    vec_state: Any,
    state_tr_mx: Any,
    acc_u: jax.Array,
    acc_v: jax.Array,
    acc_t: jax.Array,
    acc_q: jax.Array,
    acc_tr_mx: Any,
    stale_in_jax: set[int],
    tr_idx_map: dict[str, int],
    dyn_diag: dict,
    dt_seconds: float,
    forcing: ForcingData,
    terrain: Any,
    mps_dev: Any,
    mlx_ctx: dict[str, Any] | None = None,
):
    """Execute `TteTkeVerticalDiffusion._call_mps_mlx` with MLX-resident 3-D closure."""
    if "qc" not in tr_idx_map or "qi" not in tr_idx_map:
        return None
    if not can_use_tte_tke_metal(term, vec_state, dyn_diag, forcing, terrain):
        return None

    from jcm.physics._mps_staged import (
        accum_tracer_dq_mlx,
        get_col_diag_mlx,
        jax_to_mx,
    )

    qc_idx = tr_idx_map["qc"]
    qi_idx = tr_idx_map["qi"]
    if mlx_ctx is None:
        mlx_ctx = {}

    nlev, ncols = (int(d) for d in vec_state.temperature.shape)
    params = term.params.get_value()
    land_p = term.land_params.get_value()
    ice_p = term.ice_params.get_value()
    slim_p = None if term.slim_params is None else term.slim_params.get_value()
    prescribed_land = (
        jsbach_land.check_land_temperature_mode(land_p) == "prescribed"
    )
    prev_vdiff = dyn_diag.get(
        "vertical_diffusion", VerticalDiffusionData.zeros((ncols,), nlev)
    )
    surface_in = dyn_diag["surface"]
    radiation = dyn_diag.get("radiation")
    has_radiation = radiation is not None
    optics = dyn_diag.get(SURFACE_OPTICS_KEY)
    cor_var = getattr(term, "_coriolis", None)
    coriolis = None if cor_var is None else cor_var.get_value()
    north_var = getattr(term, "_northern", None)
    northern = None if north_var is None else north_var.get_value()
    use_slim = slim_p is not None
    slim_carry = None
    if use_slim:
        slim_carry = dyn_diag.get(SLIM_LAND_KEY)
        if slim_carry is None:
            slim_carry = SlimLandData.zeros((ncols,))

    uv_mx = mlx_ctx.get("uv_wind_mx")
    if uv_mx is None:
        uv_mx = (
            jax_to_mx(vec_state.u_wind),
            jax_to_mx(vec_state.v_wind),
        )
        mlx_ctx["uv_wind_mx"] = uv_mx
    tp_mx = mlx_ctx.get("tp_mx")
    if tp_mx is None:
        tp_mx = mx.stack(
            [
                jax_to_mx(vec_state.temperature),
                get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_full"),
            ],
            axis=0,
        )
        mlx_ctx["tp_mx"] = tp_mx
    qv_mx = mlx_ctx.get("q_mx")
    if qv_mx is None:
        qv_mx = jax_to_mx(vec_state.specific_humidity)
        mlx_ctx["q_mx"] = qv_mx
    geop_mx = mlx_ctx.get("geop_mx")
    if geop_mx is None:
        geop_mx = jax_to_mx(vec_state.geopotential)
        mlx_ctx["geop_mx"] = geop_mx
    cf_mx = mlx_ctx.get("cf_mx")
    if cf_mx is None:
        cf_mx = jax_to_mx(dyn_diag["clouds"].cloud_fraction)
        mlx_ctx["cf_mx"] = cf_mx
    p_half_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_half")

    prev_tke_thv_mx = mlx_ctx.get("prev_tke_thv_mx")
    if prev_tke_thv_mx is None:
        prev_tke_thv_mx = mx.stack(
            [
                jax_to_mx(prev_vdiff.tke).reshape(nlev, ncols).astype(mx.float32),
                jax_to_mx(prev_vdiff.thv_variance).reshape(nlev, ncols).astype(mx.float32),
            ],
            axis=0,
        )

    ustar_1d_mx = jax_to_mx(prev_vdiff.surface_friction_velocity).reshape(ncols)
    if ustar_1d_mx.dtype != mx.float32:
        ustar_1d_mx = ustar_1d_mx.astype(mx.float32)
    cor_1d_mx = _get_coriolis_1d_mx(coriolis, ncols)
    ustar_cor_mx = mx.stack([ustar_1d_mx, cor_1d_mx], axis=0)

    dt_f = float(dt_seconds)
    params_c_mx, params_mx, lrce_flag = _get_vdiff_params_mx(dt_f, params)
    meta_c_mx = mx.array(
        [ncols, lrce_flag, qc_idx, qi_idx], dtype=mx.int32
    )
    gx = ((ncols + 63) // 64) * 64
    cond_int_mx, vars_mx, km_kh_mx, pbl_19_mx = _get_closure_mlx_kernel(nlev)(
        inputs=[
            meta_c_mx,
            params_c_mx,
            uv_mx[0],
            uv_mx[1],
            tp_mx,
            qv_mx,
            geop_mx,
            state_tr_mx,
            cf_mx,
            p_half_mx,
            prev_tke_thv_mx,
            ustar_cor_mx,
        ],
        grid=(gx, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[
            (4, nlev - 1, ncols),
            (8, nlev, ncols),
            (2, nlev, ncols),
            (19, ncols),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
    )
    mx.eval(pbl_19_mx)
    pbl_19_j = jax.device_put(np.array(pbl_19_mx, copy=False), mps_dev)

    dt_f32 = jnp.asarray(dt_f, dtype=jnp.float32)
    rad_sw_down = None if radiation is None else radiation.surface_sw_down
    rad_lw_down = None if radiation is None else radiation.surface_lw_down
    forcing_lite = ForcingData(
        alb0=forcing.alb0,
        sice_am=forcing.sice_am,
        snowc_am=forcing.snowc_am,
        soilw_am=forcing.soilw_am,
        soilw_rel=forcing.soilw_rel,
        forest_fraction=forcing.forest_fraction,
        glacier_fraction=forcing.glacier_fraction,
        stl_am=forcing.stl_am,
        sea_surface_temperature=forcing.sea_surface_temperature,
        co2_vmr=None,
        ch4_vmr=None,
        n2o_vmr=None,
        aerosol_year_weight=None,
        aerosol_ann_cycle=None,
        solar=None,
        ozone_climatology=None,
        ocean_u=forcing.ocean_u,
        ocean_v=forcing.ocean_v,
        land_skin_temperature=forcing.land_skin_temperature,
        slim_properties=forcing.slim_properties,
    )
    prep_sfc_fn = _get_prep_sfc_jit(
        couple_surface=bool(term.couple_surface),
        land_mode=term.land_model,
        prescribed_land=prescribed_land,
        has_radiation=has_radiation,
        has_optics_land=bool(optics is not None and "land_albedo" in optics),
        has_optics_ice=bool(optics is not None and "ice_albedo" in optics),
        has_coriolis=coriolis is not None,
        has_northern=northern is not None,
        has_glacier=forcing.glacier_fraction is not None,
        has_forest=forcing.forest_fraction is not None,
        has_soilw_rel=forcing.soilw_rel is not None,
        has_land_skin_forcing=forcing.land_skin_temperature is not None,
        has_ocean_u=forcing.ocean_u is not None,
        has_ocean_v=forcing.ocean_v is not None,
        has_carried_land=getattr(surface_in, "land_surface_temperature", None)
        is not None,
        has_carried_ice=getattr(surface_in, "ice_surface_temperature", None)
        is not None,
        has_solve_albedo=getattr(surface_in, "land_albedo_at_solve", None)
        is not None,
        has_ice_solve_albedo=getattr(surface_in, "ice_albedo_at_solve", None)
        is not None,
    )
    sfc_pack_9_j, aux_sfc = prep_sfc_fn(
        pbl_19_j,
        prev_vdiff.surface_friction_velocity_tile,
        prev_vdiff.surface_exchange_heat,
        prev_vdiff.surface_friction_velocity,
        surface_in,
        rad_sw_down,
        rad_lw_down,
        optics,
        slim_carry,
        forcing_lite,
        terrain.fmask,
        coriolis,
        northern,
        dt_f32,
        params,
        land_p,
        ice_p,
        slim_p,
    )
    sfc_mom_mx = jax_to_mx(sfc_pack_9_j)

    couple_flag = 1 if term.couple_surface else 0
    meta_mx = mx.array([ncols, couple_flag], dtype=mx.int32)
    cp_mx, dp_mx = _get_fwd_mlx_kernel(nlev)(
        inputs=[
            meta_mx,
            params_mx,
            p_half_mx,
            tp_mx,
            cond_int_mx,
            vars_mx,
            sfc_mom_mx,
        ],
        grid=(gx, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(4, nlev - 1, ncols), (8, nlev, ncols)],
        output_dtypes=[mx.float32, mx.float32],
    )

    tend_mx, tke_thv_mx, stress_mx, thvsig_mx = _get_bwd_mlx_kernel(nlev)(
        inputs=[
            meta_mx,
            params_mx,
            cp_mx,
            dp_mx,
            vars_mx,
            tp_mx,
            sfc_mom_mx,
        ],
        grid=(gx, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[
            (6, nlev, ncols),
            (2, nlev, ncols),
            (2, ncols),
            (1, ncols),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
    )

    qci_idx = (qc_idx, qi_idx)
    prev_pend = mlx_ctx.get("pending_qc_qi_dq_mx")
    if prev_pend is not None and mlx_ctx.get("pending_qc_qi_idx") == qci_idx:
        mlx_ctx["pending_qc_qi_dq_mx"] = prev_pend + tend_mx[4:6]
    else:
        if prev_pend is not None:
            p_idx = mlx_ctx.pop("pending_qc_qi_idx")
            acc_tr_mx = accum_tracer_dq_mlx(
                acc_tr_mx, mlx_ctx.pop("pending_qc_qi_dq_mx"), p_idx
            )
            stale_in_jax.update(p_idx)
            mlx_ctx["acc_tr_is_zero"] = False
        mlx_ctx["pending_qc_qi_dq_mx"] = tend_mx[4:6]
        mlx_ctx["pending_qc_qi_idx"] = qci_idx

    mlx_ctx["next_kh_mx"] = km_kh_mx[1]
    mlx_ctx["next_tke_thv_mx"] = tke_thv_mx
    mlx_ctx["tke_mx"] = tke_thv_mx[0]
    mlx_ctx["vdiff_qv_tend_mx"] = tend_mx[3]
    mlx_ctx["vdiff_thvsig_mx"] = thvsig_mx[0]

    mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
    vdiff_4_mx = None
    if mlx_out3d_accum is not None:
        prev_2a = mlx_out3d_accum.get("vdiff_2a")
        mlx_out3d_accum["vdiff_2a"] = (
            tke_thv_mx if prev_2a is None else (prev_2a + tke_thv_mx)
        )
        prev_2b = mlx_out3d_accum.get("vdiff_2b")
        mlx_out3d_accum["vdiff_2b"] = (
            km_kh_mx if prev_2b is None else (prev_2b + km_kh_mx)
        )
        prev_ts = mlx_out3d_accum.get("vdiff_thvsig_1d")
        mlx_out3d_accum["vdiff_thvsig_1d"] = (
            thvsig_mx if prev_ts is None else (prev_ts + thvsig_mx)
        )

    need_thermo_qci = not bool(mlx_ctx.get("skip_post_conv_thermo", False))
    ph_dict = mlx_ctx.get("mlx_out3d_placeholders", {})
    ph_3d = ph_dict.get("cld_3d")
    ph_1d = ph_dict.get("cld_1d")
    defer_3d = (
        mlx_out3d_accum is not None
        and not mlx_ctx.get("vdiff_3d_jax_readers")
        and not mlx_ctx.get("materialize_final_carry", False)
        and ph_3d is not None
    )
    tend_sub_mx = tend_mx if need_thermo_qci else tend_mx[:4]
    if defer_3d:
        mx.eval(tend_sub_mx, stress_mx)
        tend_jax = jax.device_put(np.array(tend_sub_mx, copy=False), mps_dev)
        stress_jax = jax.device_put(np.array(stress_mx, copy=False), mps_dev)
        vd4_or_ph = ph_3d
        thvsig_or_none = ph_3d[0] if ph_1d is None else ph_1d
    else:
        if vdiff_4_mx is None:
            vdiff_4_mx = mx.concatenate([tke_thv_mx, km_kh_mx], axis=0)
        mx.eval(tend_sub_mx, vdiff_4_mx, stress_mx, thvsig_mx)
        tend_jax = jax.device_put(np.array(tend_sub_mx, copy=False), mps_dev)
        vd4_or_ph = jax.device_put(np.array(vdiff_4_mx, copy=False), mps_dev)
        stress_jax = jax.device_put(np.array(stress_mx, copy=False), mps_dev)
        thvsig_or_none = jax.device_put(
            np.array(thvsig_mx[0], copy=False), mps_dev
        )

    tr_in = dyn_diag.get("thermo_run")
    if tr_in is not None:
        if need_thermo_qci:
            thermo_sub = {"thermo_run": tr_in}
        else:
            thermo_sub = {
                "thermo_run": {
                    "temperature": tr_in["temperature"],
                    "specific_humidity": tr_in["specific_humidity"],
                }
            }
    else:
        thermo_sub = {}

    diag_turb, surface_fraction, fluxes_dict, surface_out, slim_new = aux_sfc
    post_sfc_fn = _get_post_sfc_jit(
        couple_surface=bool(term.couple_surface),
        need_thermo_qci=need_thermo_qci,
        defer_3d=defer_3d,
    )
    (
        new_u,
        new_v,
        new_t,
        new_q,
        qv_tend,
        stress_u,
        stress_v,
        zeros_1d,
        vd_slices,
        thermo_run_out,
    ) = post_sfc_fn(
        tend_jax,
        None if defer_3d else vd4_or_ph,
        stress_jax,
        dt_f32,
        thermo_sub,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
    )
    if term.couple_surface:
        sfc_fluxes = VDiffSurfaceFluxes(
            stress_u=stress_u, stress_v=stress_v, **fluxes_dict
        )
    else:
        sfc_fluxes = VDiffSurfaceFluxes(
            stress_u=stress_u,
            stress_v=stress_v,
            evaporation=zeros_1d,
            sensible_heat=zeros_1d,
            sensible_heat_dry=zeros_1d,
            latent_heat=zeros_1d,
        )
    if defer_3d:
        tke_out = vd4_or_ph
        thv_out = vd4_or_ph
        km_out = vd4_or_ph
        kh_out = vd4_or_ph
    else:
        tke_out, thv_out, km_out, kh_out = vd_slices
    vdiff_out = VerticalDiffusionData(
        km=km_out,
        kh=kh_out,
        surface_exchange_heat=diag_turb.surface_exchange_heat,
        surface_exchange_moisture=diag_turb.surface_exchange_moisture,
        surface_exchange_momentum=diag_turb.surface_exchange_momentum,
        tke=tke_out,
        thv_variance=thv_out,
        thv_sigma=thvsig_or_none,
        qv_tendency=qv_tend,
        pbl_height=diag_turb.boundary_layer_height,
        pbl_level=diag_turb.boundary_layer_level,
        surface_friction_velocity=diag_turb.friction_velocity,
        monin_obukhov_length=prev_vdiff.monin_obukhov_length,
        surface_friction_velocity_tile=diag_turb.surface_friction_velocity_tile,
        wind_10m=diag_turb.wind_10m,
        wind_10m_u=diag_turb.wind_10m_u,
        wind_10m_v=diag_turb.wind_10m_v,
        wind_10m_reduction=diag_turb.wind_10m_reduction,
        heat_2m_reduction=diag_turb.heat_2m_reduction,
        wind_10m_tile=diag_turb.wind_10m_tile,
        wind_10m_u_tile=diag_turb.wind_10m_u_tile,
        wind_10m_v_tile=diag_turb.wind_10m_v_tile,
        wind_10m_current_relative=diag_turb.wind_10m_current_relative,
        surface_fraction=surface_fraction,
        surface_evaporation=sfc_fluxes.evaporation,
        surface_sensible_heat=sfc_fluxes.sensible_heat,
        surface_sensible_heat_dry=sfc_fluxes.sensible_heat_dry,
        surface_latent_heat=sfc_fluxes.latent_heat,
        surface_stress_u=sfc_fluxes.stress_u,
        surface_stress_v=sfc_fluxes.stress_v,
    )
    out_diag = {
        **dyn_diag,
        "vertical_diffusion": vdiff_out,
        "surface": surface_out,
    }
    if thermo_run_out is not None:
        out_diag["thermo_run"] = thermo_run_out
    if use_slim and slim_new is not None:
        out_diag[SLIM_LAND_KEY] = slim_new
    return new_u, new_v, new_t, new_q, acc_tr_mx, out_diag
