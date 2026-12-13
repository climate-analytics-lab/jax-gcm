"""Coalesced Apple Silicon Metal kernels for 3-D semi-Lagrangian trajectories & transport.

On Apple Silicon (`mps`), `mlx::core::compile` treats `Gather` as a fusion
barrier, so 3-D departure-point trajectory gathers and 64-corner 3-D cubic
gathers across 33 tracers in pure JAX write gigabytes of intermediate tensors.

This module fuses:
  1. 3-D midpoint trajectory iteration (`dep_3d_metal`): trilinear wind &
     `sigma_dot` evaluation with cross-pole halo handling on the fly, outputting
     both raw trajectory `(dep_cart, dep_sigma_raw)` and `ln(s)`-mapped
     interpolation coordinates in a single register pass.
  2. Single-wave 3-D cubic + Bermejo-Staniforth quasi-monotone + trilinear
     `q_low` gather (`sl_cubic_3d`), computing the 16-point horizontal stencil
     addresses and Lagrange weights once per 32 arrival cells in bank-conflict-
     free threadgroup SRAM (`(32, 8, 1)`) and streaming across all fields.
  3. Two-pass coalesced Metal Bermejo-Conde local mass fixer (`bc_stats` +
     `bc_apply`) with optional fused global reference-mass reduction (`w_ref`),
     eliminating intermediate 4-D tensor allocations and `concatenate` copies.

Used only for concrete (non-traced) evaluations on `mps`; `@jax.jit` and
`jax.grad` callers use `_sl_fast.py`.
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
from dinosaur import semi_lagrangian, spherical_harmonic

try:
    import mlx.core as mx

    _MLX_AVAILABLE = bool(mx.metal.is_available())
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]
    _MLX_AVAILABLE = False

_SL_KERNEL_CACHE: dict[tuple[Any, ...], Any] = {}
_DEP_KERNEL_CACHE: dict[tuple[Any, ...], Any] = {}
_BC_KERNEL_CACHE: dict[tuple[Any, ...], Any] = {}
_GRID_CONST_CACHE: dict[tuple[int, int, bytes], Any] = {}
_ARRIVAL_CACHE: dict[tuple[int, int, bytes], Any] = {}
_ARRIVAL_BASIS_CACHE: dict[tuple[int, int, bytes], Any] = {}
_MASS_META_CACHE: dict[tuple[int, int, bytes, bytes], tuple[Any, Any, Any]] = {}
_STATIC_META_CACHE: dict[tuple[Any, ...], Any] = {}


def _get_cached_1d_f32_mx(arr_np: np.ndarray) -> Any:
    a = _as_f32_np(arr_np).reshape(-1)
    key = ("1d_f32", a.shape, a.tobytes())
    cached = _STATIC_META_CACHE.get(key)
    if cached is not None:
        return cached
    out = mx.array(a)
    mx.eval(out)
    _STATIC_META_CACHE[key] = out
    return out


def _get_cached_ints_mx(vals: tuple[int, ...]) -> Any:
    key = ("ints", vals)
    cached = _STATIC_META_CACHE.get(key)
    if cached is not None:
        return cached
    out = mx.array(list(vals), dtype=mx.int32)
    mx.eval(out)
    _STATIC_META_CACHE[key] = out
    return out


def _get_cached_flts_mx(vals: tuple[float, ...]) -> Any:
    key = ("flts", vals)
    cached = _STATIC_META_CACHE.get(key)
    if cached is not None:
        return cached
    out = mx.array(list(vals), dtype=mx.float32)
    mx.eval(out)
    _STATIC_META_CACHE[key] = out
    return out


def _as_f32_np(arr: Any) -> np.ndarray:
    a = np.asarray(arr)
    return a if a.dtype == np.float32 else a.astype(np.float32)


def _as_f32_mx(arr: Any) -> Any:
    a = np.array(arr, copy=False)
    if a.dtype != np.float32:
        a = a.astype(np.float32)
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a)
    return mx.from_dlpack(a)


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


def _get_grid_phi_mx(grid: spherical_harmonic.Grid) -> tuple[Any, float, float]:
    phi_ext = semi_lagrangian._latitude_halo_axis(grid).astype(np.float32)
    key = (grid.longitude_nodes, grid.latitude_nodes, phi_ext.tobytes())
    cached = _GRID_CONST_CACHE.get(key)
    if cached is not None:
        return cached
    phi_mx = mx.array(phi_ext)
    mx.eval(phi_mx)
    lon0 = float(grid.nodal_axes[0][0])
    dlon = float(2.0 * np.pi / grid.longitude_nodes)
    res = (phi_mx, lon0, dlon)
    _GRID_CONST_CACHE[key] = res
    return res


def _get_arrival_2d_mx(grid: spherical_harmonic.Grid) -> Any:
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    lon_2d = np.broadcast_to(
        np.asarray(lon_mesh, dtype=np.float64),
        (grid.longitude_nodes, grid.latitude_nodes),
    )
    slat_2d = np.broadcast_to(
        np.asarray(sin_lat_mesh, dtype=np.float64),
        (grid.longitude_nodes, grid.latitude_nodes),
    )
    key = (grid.longitude_nodes, grid.latitude_nodes, slat_2d.tobytes())
    cached = _ARRIVAL_CACHE.get(key)
    if cached is not None:
        return cached
    clat_2d = np.sqrt(np.maximum(1.0 - slat_2d * slat_2d, 0.0))
    arr_np = np.stack(
        [clat_2d * np.cos(lon_2d), clat_2d * np.sin(lon_2d), slat_2d], axis=0
    ).astype(np.float32)
    arr_mx = mx.array(arr_np.reshape(3, -1))
    mx.eval(arr_mx)
    _ARRIVAL_CACHE[key] = arr_mx
    return arr_mx


def _get_arrival_basis_mx(grid: spherical_harmonic.Grid) -> Any:
    """Return cached ``(7, nlon*nlat)`` arrival basis ``[ax, ay, az, sin_lon, cos_lon, cos_lat, inv_cos_lat]``."""
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    lon_2d = np.broadcast_to(
        np.asarray(lon_mesh, dtype=np.float64),
        (grid.longitude_nodes, grid.latitude_nodes),
    )
    slat_2d = np.broadcast_to(
        np.asarray(sin_lat_mesh, dtype=np.float64),
        (grid.longitude_nodes, grid.latitude_nodes),
    )
    key = (grid.longitude_nodes, grid.latitude_nodes, slat_2d.tobytes())
    cached = _ARRIVAL_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    clat_2d = np.sqrt(np.maximum(1.0 - slat_2d * slat_2d, 0.0))
    slon_2d = np.sin(lon_2d)
    clon_2d = np.cos(lon_2d)
    inv_clat_2d = np.broadcast_to(
        1.0 / np.asarray(grid.cos_lat, dtype=np.float64),
        (grid.longitude_nodes, grid.latitude_nodes),
    )
    basis_np = np.stack(
        [
            clat_2d * clon_2d,
            clat_2d * slon_2d,
            slat_2d,
            slon_2d,
            clon_2d,
            clat_2d,
            inv_clat_2d,
        ],
        axis=0,
    ).astype(np.float32)
    basis_mx = mx.array(basis_np.reshape(7, -1))
    mx.eval(basis_mx)
    _ARRIVAL_BASIS_CACHE[key] = basis_mx
    return basis_mx


def build_mass_meta_mlx(coords: Any) -> tuple[Any, Any, Any]:
    """Return cached MLX ``(da_1d, db_1d, qw_2d)`` for 2-D ``sp`` mass weights."""
    from dinosaur.hybrid_coordinates import HybridCoordinates

    vert = coords.vertical
    if isinstance(vert, HybridCoordinates):
        a = np.asarray(vert.a_boundaries, dtype=np.float32)
        b = np.asarray(vert.b_boundaries, dtype=np.float32)
        da = (a[1:] - a[:-1]).astype(np.float32)
        db = (b[1:] - b[:-1]).astype(np.float32)
    else:
        sig = np.asarray(vert.boundaries, dtype=np.float32)
        da = np.zeros((sig.shape[0] - 1,), dtype=np.float32)
        db = (sig[1:] - sig[:-1]).astype(np.float32)
    nlon = coords.horizontal.longitude_nodes
    nlat = coords.horizontal.latitude_nodes
    qw = (
        np.broadcast_to(
            np.asarray(coords.horizontal.quadrature_weights, dtype=np.float32),
            (nlon, nlat),
        )
        .reshape(nlon * nlat)
        .astype(np.float32)
    )
    key = (nlon, nlat, da.tobytes(), db.tobytes())
    cached = _MASS_META_CACHE.get(key)
    if cached is not None:
        return cached
    da_mx = mx.array(da)
    db_mx = mx.array(db)
    qw_mx = mx.array(qw)
    mx.eval(da_mx, db_mx, qw_mx)
    res = (da_mx, db_mx, qw_mx)
    _MASS_META_CACHE[key] = res
    return res


def project_dyn_arrival_mlx(
    high_mx: Any,
    dep_cart_mx: Any,
    grid: spherical_harmonic.Grid,
    *,
    n_keep_in: int,
    rotate: bool = True,
    planetary_rotation_rate: float | None = None,
    scale_inv_cos_lat: bool = False,
) -> Any:
    """Parallel-transport ``high_mx[0:3]`` to arrival ``(u, v)`` and pack ``high_mx[3:n_keep_in]``."""
    _, nlev, nlon, nlat = high_mx.shape
    nh = nlon * nlat
    ncell = nlev * nh
    n_out = n_keep_in - 1
    has_rot_rate = planetary_rotation_rate is not None
    key = (
        "proj_dyn_arr_v2",
        n_keep_in,
        nh,
        bool(rotate),
        has_rot_rate,
        bool(scale_inv_cos_lat),
    )
    kern = _DEP_KERNEL_CACHE.get(key)
    if kern is None:
        rot_pre = (
            "float sc_rot = rot_arr[0]; wx -= sc_rot * ry; wy += sc_rot * rx;"
            if has_rot_rate
            else ""
        )
        rot_post = (
            "wax += sc_rot * ay; way -= sc_rot * ax;"
            if has_rot_rate
            else ""
        )
        if rotate:
            pt_code = """
                float cos_ang = rx * ax + ry * ay + rz * az;
                float cx = rx + ax;
                float cy = ry + ay;
                float cz = rz + az;
                float c_dot_w = (cx * wx + cy * wy + cz * wz) / (1.0f + cos_ang);
                float two_r_w = 2.0f * (rx * wx + ry * wy + rz * wz);
                float wax = wx - c_dot_w * cx + two_r_w * ax;
                float way = wy - c_dot_w * cy + two_r_w * ay;
                float waz = wz - c_dot_w * cz + two_r_w * az;
            """
        else:
            pt_code = "float wax = wx, way = wy, waz = wz;"
        scale_code = (
            "float icl = basis[6 * NH + h]; u_d *= icl; v_d *= icl;"
            if scale_inv_cos_lat
            else ""
        )
        copy_lines = "\n".join(
            f"proj_out[{k - 1} * ncell + int(cell)] = high_in[{k} * ncell + int(cell)];"
            for k in range(3, n_keep_in)
        )
        src = f"""
            const int NH = {nh};
            uint cell = thread_position_in_grid.x;
            int ncell = meta_i[0];
            if (int(cell) >= ncell) return;
            int h = int(cell) % NH;

            float ax = basis[0 * NH + h];
            float ay = basis[1 * NH + h];
            float az = basis[2 * NH + h];
            float slon = basis[3 * NH + h];
            float clon = basis[4 * NH + h];
            float clat = basis[5 * NH + h];

            float rx = dep_cart[0 * ncell + int(cell)];
            float ry = dep_cart[1 * ncell + int(cell)];
            float rz = dep_cart[2 * ncell + int(cell)];

            float wx = high_in[0 * ncell + int(cell)];
            float wy = high_in[1 * ncell + int(cell)];
            float wz = high_in[2 * ncell + int(cell)];

            {rot_pre}
            {pt_code}
            {rot_post}

            float u_d = -wax * slon + way * clon;
            float v_d = -wax * az * clon - way * az * slon + waz * clat;
            {scale_code}
            proj_out[0 * ncell + int(cell)] = u_d;
            proj_out[1 * ncell + int(cell)] = v_d;
            {copy_lines}
        """
        kern = mx.fast.metal_kernel(
            name=f"sl_proj_dyn_v2_n{nh}_k{n_keep_in}_r{int(rotate)}_p{int(has_rot_rate)}_s{int(scale_inv_cos_lat)}",
            input_names=["meta_i", "rot_arr", "basis", "dep_cart", "high_in"],
            output_names=["proj_out"],
            source=src,
        )
        _DEP_KERNEL_CACHE[key] = kern

    basis_mx = _get_arrival_basis_mx(grid)
    rot_scale = (
        float(2.0 * float(planetary_rotation_rate) * float(grid.radius))
        if has_rot_rate
        else 0.0
    )
    meta_i = mx.array([ncell, nh], dtype=mx.int32)
    rot_arr = mx.array([rot_scale], dtype=mx.float32)
    gx = ((ncell + 255) // 256) * 256
    (proj_mx,) = kern(
        inputs=[meta_i, rot_arr, basis_mx, dep_cart_mx, high_mx],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_out, nlev, nlon, nlat)],
        output_dtypes=[mx.float32],
    )
    return proj_mx


def _get_dep_3d_kernel(nlev: int, nlon: int, nlat: int, iterations: int):
    key = ("dep_3d", nlev, nlon, nlat, iterations)
    kern = _DEP_KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    nlat_ext = nlat + 4
    nh = nlon * nlat
    ncell = nlev * nh
    nbnd = nlev + 1
    phi_step_init = 1 << (nlat_ext.bit_length() - 1)
    c_step_init = 1 << (nlev.bit_length() - 1)
    b_step_init = 1 << (nbnd.bit_length() - 1)

    src = f"""
        const int NLEV = {nlev};
        const int NLON = {nlon};
        const int NLAT = {nlat};
        const int NLAT_EXT = {nlat_ext};
        const int NH = {nh};
        const int NCELL = {ncell};
        const int NBND = {nbnd};
        const int HALF_LON = {nlon // 2};
        const int ITERS = {iterations};

        uint cell = thread_position_in_grid.x;
        if (int(cell) >= NCELL) return;

        int has_init = meta_i[0];
        int use_log_p = meta_i[1];
        float lon0 = meta_f[0];
        float dlon = meta_f[1];
        float dt = meta_f[2];
        float ang_dt = meta_f[3];
        const float two_pi = 6.283185307179586f;

        int k_lev = int(cell) / NH;
        int h_idx = int(cell) % NH;

        float ax = arrival_2d[0 * NH + h_idx];
        float ay = arrival_2d[1 * NH + h_idx];
        float az = arrival_2d[2 * NH + h_idx];
        float sig_arr = centers[k_lev];

        float dx, dy, dz, dsig;
        if (has_init != 0) {{
            dx = init_cart[0 * NCELL + int(cell)];
            dy = init_cart[1 * NCELL + int(cell)];
            dz = init_cart[2 * NCELL + int(cell)];
            dsig = init_sig[int(cell)];
        }} else {{
            dx = ax;
            dy = ay;
            dz = az;
            dsig = sig_arr;
        }}

        auto map_pole = [](int je, thread int& phys_j, thread int& flip) {{
            if (je < 2) {{
                phys_j = 1 - je;
                flip = HALF_LON;
            }} else if (je < 2 + NLAT) {{
                phys_j = je - 2;
                flip = 0;
            }} else {{
                phys_j = 2 * NLAT + 1 - je;
                flip = HALF_LON;
            }}
        }};

        for (int it = 0; it < ITERS; ++it) {{
            float mx_c = 0.5f * (ax + dx);
            float my_c = 0.5f * (ay + dy);
            float mz_c = 0.5f * (az + dz);
            float inv_m = 1.0f / metal::sqrt(mx_c * mx_c + my_c * my_c + mz_c * mz_c);
            mx_c *= inv_m;
            my_c *= inv_m;
            mz_c *= inv_m;

            float sig_mid = 0.5f * (sig_arr + dsig);

            float lon = metal::atan2(my_c, mx_c);
            lon = lon - two_pi * metal::floor(lon / two_pi);
            if (lon < 0.0f) lon += two_pi;
            if (lon >= two_pi) lon -= two_pi;

            float sin_lat = metal::clamp(mz_c, -1.0f, 1.0f);
            float cos_lat = metal::sqrt(metal::max(1.0f - sin_lat * sin_lat, 1e-12f));
            float phi = metal::atan2(sin_lat, cos_lat);

            int lon_cell = int(metal::floor((lon - lon0) / dlon));
            float wx1 = (lon - (float(lon_cell) * dlon + lon0)) / dlon;
            float wx0 = 1.0f - wx1;
            int li0 = lon_cell % NLON;
            if (li0 < 0) li0 += NLON;
            int li1 = (li0 + 1 == NLON) ? 0 : (li0 + 1);

            int idx_p = 0;
            for (int step = {phi_step_init}; step > 0; step >>= 1) {{
                int cand = idx_p + step;
                if (cand <= NLAT_EXT && phi_ext[cand - 1] <= phi) idx_p = cand;
            }}
            int lat_cell = metal::clamp(idx_p - 1, 0, NLAT_EXT - 2);
            float y0 = phi_ext[lat_cell];
            float y1 = phi_ext[lat_cell + 1];
            float wy1 = (phi - y0) / (y1 - y0);
            float wy0 = 1.0f - wy1;

            int pj0, fl0, pj1, fl1;
            map_pole(lat_cell, pj0, fl0);
            map_pole(lat_cell + 1, pj1, fl1);

            int h00 = ((li0 + fl0 >= NLON) ? (li0 + fl0 - NLON) : (li0 + fl0)) * NLAT + pj0;
            int h01 = ((li0 + fl1 >= NLON) ? (li0 + fl1 - NLON) : (li0 + fl1)) * NLAT + pj1;
            int h10 = ((li1 + fl0 >= NLON) ? (li1 + fl0 - NLON) : (li1 + fl0)) * NLAT + pj0;
            int h11 = ((li1 + fl1 >= NLON) ? (li1 + fl1 - NLON) : (li1 + fl1)) * NLAT + pj1;
            float w00 = wx0 * wy0;
            float w01 = wx0 * wy1;
            float w10 = wx1 * wy0;
            float w11 = wx1 * wy1;

            // Vertical linear bracket on centers for wind_3d (3 channels).
            float sig_c = metal::clamp(sig_mid, centers[0], centers[NLEV - 1]);
            int idx_c = 0;
            for (int step = {c_step_init}; step > 0; step >>= 1) {{
                int cand = idx_c + step;
                if (cand <= NLEV && centers[cand - 1] <= sig_c) idx_c = cand;
            }}
            int lc = metal::clamp(idx_c - 1, 0, NLEV - 2);
            float wzc1 = (sig_c - centers[lc]) / (centers[lc + 1] - centers[lc]);
            float wzc0 = 1.0f - wzc1;

            float w_mid[3];
            int base_c0 = lc * NH;
            int base_c1 = (lc + 1) * NH;
            #pragma clang loop unroll(full)
            for (int ch = 0; ch < 3; ++ch) {{
                int ch_off = ch * NCELL;
                float hz0 = w00 * wind_3d[ch_off + base_c0 + h00]
                          + w01 * wind_3d[ch_off + base_c0 + h01]
                          + w10 * wind_3d[ch_off + base_c0 + h10]
                          + w11 * wind_3d[ch_off + base_c0 + h11];
                float hz1 = w00 * wind_3d[ch_off + base_c1 + h00]
                          + w01 * wind_3d[ch_off + base_c1 + h01]
                          + w10 * wind_3d[ch_off + base_c1 + h10]
                          + w11 * wind_3d[ch_off + base_c1 + h11];
                w_mid[ch] = wzc0 * hz0 + wzc1 * hz1;
            }}

            // Vertical linear bracket on boundaries for sigma_dot (NLEV + 1 levels).
            float sig_b = metal::clamp(sig_mid, boundaries[0], boundaries[NBND - 1]);
            int idx_b = 0;
            for (int step = {b_step_init}; step > 0; step >>= 1) {{
                int cand = idx_b + step;
                if (cand <= NBND && boundaries[cand - 1] <= sig_b) idx_b = cand;
            }}
            int lb = metal::clamp(idx_b - 1, 0, NBND - 2);
            float wzb1 = (sig_b - boundaries[lb]) / (boundaries[lb + 1] - boundaries[lb]);
            float wzb0 = 1.0f - wzb1;
            int base_b0 = lb * NH;
            int base_b1 = (lb + 1) * NH;
            float sb0 = w00 * sigma_dot[base_b0 + h00]
                      + w01 * sigma_dot[base_b0 + h01]
                      + w10 * sigma_dot[base_b0 + h10]
                      + w11 * sigma_dot[base_b0 + h11];
            float sb1 = w00 * sigma_dot[base_b1 + h00]
                      + w01 * sigma_dot[base_b1 + h01]
                      + w10 * sigma_dot[base_b1 + h10]
                      + w11 * sigma_dot[base_b1 + h11];
            float sdot_mid = wzb0 * sb0 + wzb1 * sb1;

            float rx = ax - ang_dt * w_mid[0];
            float ry = ay - ang_dt * w_mid[1];
            float rz = az - ang_dt * w_mid[2];
            float inv_r = 1.0f / metal::sqrt(rx * rx + ry * ry + rz * rz);
            dx = rx * inv_r;
            dy = ry * inv_r;
            dz = rz * inv_r;
            dsig = metal::clamp(sig_arr - dt * sdot_mid, centers[0], centers[NLEV - 1]);
        }}

        dep_cart_out[0 * NCELL + int(cell)] = dx;
        dep_cart_out[1 * NCELL + int(cell)] = dy;
        dep_cart_out[2 * NCELL + int(cell)] = dz;
        dep_sig_raw_out[int(cell)] = dsig;
        dep_sig_interp_out[int(cell)] = (use_log_p != 0) ? metal::log(dsig) : dsig;
    """
    kern = mx.fast.metal_kernel(
        name=f"dep_3d_{nlev}_{nlon}_{nlat}_it{iterations}",
        input_names=[
            "meta_i",
            "meta_f",
            "arrival_2d",
            "phi_ext",
            "centers",
            "boundaries",
            "wind_3d",
            "sigma_dot",
            "init_cart",
            "init_sig",
        ],
        output_names=["dep_cart_out", "dep_sig_raw_out", "dep_sig_interp_out"],
        source=src,
    )
    _DEP_KERNEL_CACHE[key] = kern
    return kern


def _get_cubic_3d_kernel(nlev: int, nlon: int, nlat: int, ty_dim: int = 8):
    key = ("sl_cubic_3d_v5", nlev, nlon, nlat, ty_dim)
    if key in _SL_KERNEL_CACHE:
        return _SL_KERNEL_CACHE[key]

    nlat_ext = nlat + 4
    ncell = nlev * nlon * nlat
    phi_step_init = 1 << (nlat_ext.bit_length() - 1)
    lev_step_init = 1 << (nlev.bit_length() - 1)

    src = f"""
        uint cell = thread_position_in_grid.x;
        uint tx = thread_position_in_threadgroup.x;
        uint ty = thread_position_in_threadgroup.y;

        const int NLEV = {nlev};
        const int NLON = {nlon};
        const int NLAT = {nlat};
        const int NLAT_EXT = {nlat_ext};
        const int NCELL = {ncell};
        const int HALF_LON = {nlon // 2};
        const int STRIDE_Z = NLON * NLAT;

        int B_TOT = meta_i[0];
        int N_UNLIM = meta_i[1];
        int N_NOLOW = meta_i[2];
        int T_REF_CH = meta_i[3];
        int N_DYN = meta_i[4];

        // Stride-33 bank-conflict-free shared stencil tables for 32 arrival cells.
        threadgroup int   sh_h_off[16][33];
        threadgroup int   sh_contig[33];
        threadgroup int   sh_lev_off[4][33];
        threadgroup int   sh_bkt_off[33];
        threadgroup float sh_lon_w[4][33];
        threadgroup float sh_lat_w[4][33];
        threadgroup float sh_lev_w[4][33];
        threadgroup float sh_lin_xw[2][33];
        threadgroup float sh_lin_yw[2][33];
        threadgroup float sh_frac[33];
        threadgroup float sh_ref_k[4][33];
        threadgroup float sh_ref_dep[33];

        auto lagrange4 = [](float x, thread const float* nd, thread float* w) {{
            #pragma clang loop unroll(full)
            for (int m = 0; m < 4; ++m) {{
                float p = 1.0f;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {{
                    if (j != m) p *= (x - nd[j]) / (nd[m] - nd[j]);
                }}
                w[m] = p;
            }}
        }};

        if (ty == 0 && int(cell) < NCELL) {{
            float rx = dep_cart[0 * NCELL + int(cell)];
            float ry = dep_cart[1 * NCELL + int(cell)];
            float rz = dep_cart[2 * NCELL + int(cell)];
            float sig = dep_sigma[int(cell)];

            float lon0 = meta_f[0];
            float dlon = meta_f[1];
            float two_pi = 6.283185307179586f;
            float lon = metal::atan2(ry, rx);
            lon = lon - two_pi * metal::floor(lon / two_pi);
            if (lon < 0.0f) lon += two_pi;
            if (lon >= two_pi) lon -= two_pi;

            float sin_lat = metal::clamp(rz, -1.0f, 1.0f);
            float cos_lat = metal::sqrt(metal::max(1.0f - sin_lat * sin_lat, 1e-12f));
            float phi = metal::atan2(sin_lat, cos_lat);

            int lon_cell = int(metal::floor((lon - lon0) / dlon));
            int lon_idx[4];
            float x_nd[4], x_w[4];
            #pragma clang loop unroll(full)
            for (int m = 0; m < 4; ++m) {{
                int st = lon_cell + (m - 1);
                x_nd[m] = float(st) * dlon + lon0;
                int wrapped = st % NLON;
                if (wrapped < 0) wrapped += NLON;
                lon_idx[m] = wrapped;
            }}
            lagrange4(lon, x_nd, x_w);
            #pragma clang loop unroll(full)
            for (int m = 0; m < 4; ++m) sh_lon_w[m][tx] = x_w[m];
            float fx = (lon - x_nd[1]) / (x_nd[2] - x_nd[1]);
            sh_lin_xw[0][tx] = 1.0f - fx;
            sh_lin_xw[1][tx] = fx;

            int idx_p = 0;
            for (int step = {phi_step_init}; step > 0; step >>= 1) {{
                int cand = idx_p + step;
                if (cand <= NLAT_EXT && phi_ext[cand - 1] <= phi) idx_p = cand;
            }}
            int lat_cell = metal::clamp(idx_p - 1, 1, NLAT_EXT - 3);
            int lat_phys[4], lat_flip[4];
            float y_nd[4], y_w[4];
            #pragma clang loop unroll(full)
            for (int m = 0; m < 4; ++m) {{
                int je = lat_cell + (m - 1);
                y_nd[m] = phi_ext[je];
                int phys_j, flip;
                if (je < 2) {{
                    phys_j = 1 - je;
                    flip = HALF_LON;
                }} else if (je < 2 + NLAT) {{
                    phys_j = je - 2;
                    flip = 0;
                }} else {{
                    phys_j = 2 * NLAT + 1 - je;
                    flip = HALF_LON;
                }}
                lat_phys[m] = phys_j;
                lat_flip[m] = flip;
            }}
            lagrange4(phi, y_nd, y_w);
            #pragma clang loop unroll(full)
            for (int m = 0; m < 4; ++m) sh_lat_w[m][tx] = y_w[m];
            float fy = (phi - y_nd[1]) / (y_nd[2] - y_nd[1]);
            sh_lin_yw[0][tx] = 1.0f - fy;
            sh_lin_yw[1][tx] = fy;

            sh_contig[tx] = (
                lat_flip[0] == 0 && lat_flip[1] == 0
                && lat_flip[2] == 0 && lat_flip[3] == 0
            ) ? 1 : 0;
            #pragma clang loop unroll(full)
            for (int kx = 0; kx < 4; ++kx) {{
                int li = lon_idx[kx];
                #pragma clang loop unroll(full)
                for (int ky = 0; ky < 4; ++ky) {{
                    int eff_lon = li + lat_flip[ky];
                    if (eff_lon >= NLON) eff_lon -= NLON;
                    sh_h_off[kx * 4 + ky][tx] = eff_lon * NLAT + lat_phys[ky];
                }}
            }}

            float sig_c = metal::clamp(sig, sigma_nodes[0], sigma_nodes[NLEV - 1]);
            int idx_z = 0;
            for (int step = {lev_step_init}; step > 0; step >>= 1) {{
                int cand = idx_z + step;
                if (cand <= NLEV && sigma_nodes[cand - 1] <= sig_c) idx_z = cand;
            }}
            int lev_cell = metal::clamp(idx_z - 1, 0, NLEV - 2);
            float below = sigma_nodes[lev_cell];
            float above = sigma_nodes[lev_cell + 1];
            float frac = (sig_c - below) / (above - below);
            int start_z = metal::clamp(lev_cell - 1, 0, NLEV - 4);
            int bkt = lev_cell - start_z;
            sh_bkt_off[tx] = bkt;
            sh_frac[tx] = frac;

            float z_nd[4], z_w[4];
            #pragma clang loop unroll(full)
            for (int m = 0; m < 4; ++m) {{
                int lk = start_z + m;
                sh_lev_off[m][tx] = lk * STRIDE_Z;
                z_nd[m] = sigma_nodes[lk];
            }}
            if (lev_cell == 0 || lev_cell == NLEV - 2) {{
                #pragma clang loop unroll(full)
                for (int m = 0; m < 4; ++m) z_w[m] = 0.0f;
                z_w[bkt] = 1.0f - frac;
                z_w[bkt + 1] = frac;
            }} else {{
                lagrange4(sig_c, z_nd, z_w);
            }}
            float rdep = 0.0f;
            #pragma clang loop unroll(full)
            for (int m = 0; m < 4; ++m) {{
                sh_lev_w[m][tx] = z_w[m];
                float rk = ref_temp[start_z + m];
                sh_ref_k[m][tx] = rk;
                rdep += z_w[m] * rk;
            }}
            sh_ref_dep[tx] = rdep;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(cell) >= NCELL) return;

        int bkt = sh_bkt_off[tx];
        bool is_contig = (sh_contig[tx] != 0);
        float frac = sh_frac[tx];
        float lxw0 = sh_lin_xw[0][tx], lxw1 = sh_lin_xw[1][tx];
        float lyw0 = sh_lin_yw[0][tx], lyw1 = sh_lin_yw[1][tx];
        float wx0 = sh_lon_w[0][tx], wx1 = sh_lon_w[1][tx], wx2 = sh_lon_w[2][tx], wx3 = sh_lon_w[3][tx];
        float wy0 = sh_lat_w[0][tx], wy1 = sh_lat_w[1][tx], wy2 = sh_lat_w[2][tx], wy3 = sh_lat_w[3][tx];
        float4 wy_v = float4(wy0, wy1, wy2, wy3);
        int lo0 = sh_lev_off[0][tx], lo1 = sh_lev_off[1][tx], lo2 = sh_lev_off[2][tx], lo3 = sh_lev_off[3][tx];
        float wz0 = sh_lev_w[0][tx], wz1 = sh_lev_w[1][tx], wz2 = sh_lev_w[2][tx], wz3 = sh_lev_w[3][tx];
        int hb0 = sh_h_off[0][tx], hb1 = sh_h_off[4][tx], hb2 = sh_h_off[8][tx], hb3 = sh_h_off[12][tx];

        for (int b = int(ty); b < B_TOT; b += {ty_dim}) {{
            bool is_mono = (b >= N_UNLIM);
            bool need_low = (b >= N_NOLOW);
            bool use_ref = is_mono && (b == T_REF_CH);

            int b_local = (b < N_DYN) ? b : (b - N_DYN);
            int base_field = b_local * NCELL;
            device const float* f_base = ((b < N_DYN) ? fields : fields_nodal) + base_field;
            float acc_high = 0.0f;
            float acc_low = 0.0f;
            float c_min = 1e38f;
            float c_max = -1e38f;

            int lo_arr[4] = {{lo0, lo1, lo2, lo3}};
            float wz_arr[4] = {{wz0, wz1, wz2, wz3}};

            #pragma clang loop unroll(full)
            for (int kz = 0; kz < 4; ++kz) {{
                device const float* z_ptr = f_base + lo_arr[kz];
                float wz = wz_arr[kz];
                float r_kz = use_ref ? sh_ref_k[kz][tx] : 0.0f;
                bool in_bkt = (kz == bkt) || (kz == bkt + 1);
                float w_lz = (kz == bkt) ? (1.0f - frac) : ((kz == bkt + 1) ? frac : 0.0f);

                float ys0, ys1, ys2, ys3;
                float v11, v12, v21, v22;
                if (is_contig) {{
                    float4 r0 = float4(*(device const packed_float4*)(z_ptr + hb0));
                    float4 r1 = float4(*(device const packed_float4*)(z_ptr + hb1));
                    float4 r2 = float4(*(device const packed_float4*)(z_ptr + hb2));
                    float4 r3 = float4(*(device const packed_float4*)(z_ptr + hb3));
                    ys0 = wy0 * r0.x + wy1 * r0.y + wy2 * r0.z + wy3 * r0.w;
                    ys1 = wy0 * r1.x + wy1 * r1.y + wy2 * r1.z + wy3 * r1.w;
                    ys2 = wy0 * r2.x + wy1 * r2.y + wy2 * r2.z + wy3 * r2.w;
                    ys3 = wy0 * r3.x + wy1 * r3.y + wy2 * r3.z + wy3 * r3.w;
                    v11 = r1.y; v12 = r1.z;
                    v21 = r2.y; v22 = r2.z;
                }} else {{
                    float v00 = z_ptr[sh_h_off[0][tx]];
                    float v01 = z_ptr[sh_h_off[1][tx]];
                    float v02 = z_ptr[sh_h_off[2][tx]];
                    float v03 = z_ptr[sh_h_off[3][tx]];
                    ys0 = wy0 * v00 + wy1 * v01 + wy2 * v02 + wy3 * v03;

                    float v10 = z_ptr[sh_h_off[4][tx]];
                    v11 = z_ptr[sh_h_off[5][tx]];
                    v12 = z_ptr[sh_h_off[6][tx]];
                    float v13 = z_ptr[sh_h_off[7][tx]];
                    ys1 = wy0 * v10 + wy1 * v11 + wy2 * v12 + wy3 * v13;

                    float v20 = z_ptr[sh_h_off[8][tx]];
                    v21 = z_ptr[sh_h_off[9][tx]];
                    v22 = z_ptr[sh_h_off[10][tx]];
                    float v23 = z_ptr[sh_h_off[11][tx]];
                    ys2 = wy0 * v20 + wy1 * v21 + wy2 * v22 + wy3 * v23;

                    float v30 = z_ptr[sh_h_off[12][tx]];
                    float v31 = z_ptr[sh_h_off[13][tx]];
                    float v32 = z_ptr[sh_h_off[14][tx]];
                    float v33 = z_ptr[sh_h_off[15][tx]];
                    ys3 = wy0 * v30 + wy1 * v31 + wy2 * v32 + wy3 * v33;
                }}
                (void)wy_v;

                float hz_high = wx0 * ys0 + wx1 * ys1 + wx2 * ys2 + wx3 * ys3;
                acc_high += wz * hz_high;

                if (in_bkt) {{
                    if (is_mono) {{
                        float lo = metal::min(metal::min(v11, v12), metal::min(v21, v22)) + r_kz;
                        float hi = metal::max(metal::max(v11, v12), metal::max(v21, v22)) + r_kz;
                        c_min = metal::min(c_min, lo);
                        c_max = metal::max(c_max, hi);
                    }}
                    if (need_low) {{
                        float hz_l = lxw0 * (lyw0 * v11 + lyw1 * v12)
                                   + lxw1 * (lyw0 * v21 + lyw1 * v22);
                        acc_low += w_lz * hz_l;
                    }}
                }}
            }}

            if (is_mono) {{
                if (use_ref) {{
                    float rdep = sh_ref_dep[tx];
                    acc_high = metal::clamp(acc_high + rdep, c_min, c_max) - rdep;
                }} else {{
                    acc_high = metal::clamp(acc_high, c_min, c_max);
                }}
            }}
            out_high[b * NCELL + int(cell)] = acc_high;
            if (need_low) {{
                out_low[(b - N_NOLOW) * NCELL + int(cell)] = acc_low;
            }}
        }}
    """

    kern = mx.fast.metal_kernel(
        name=f"sl_cubic_3d_v5_{nlev}_{nlon}_{nlat}_t{ty_dim}",
        input_names=[
            "meta_i",
            "meta_f",
            "phi_ext",
            "sigma_nodes",
            "ref_temp",
            "dep_cart",
            "dep_sigma",
            "fields",
            "fields_nodal",
        ],
        output_names=["out_high", "out_low"],
        source=src,
    )
    _SL_KERNEL_CACHE[key] = kern
    return kern


def _get_bc_kernels(has_w_ref: bool, use_2d_sp: bool = False):
    key = ("bc_v3", has_w_ref, use_2d_sp)
    cached = _BC_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    n_stat = 5 if has_w_ref else 4
    if use_2d_sp:
        nh_decl = "int NH = meta_i[4];"
        mi_mo_code = """
                int lev = c / NH;
                int h = c % NH;
                float da = da_1d[lev];
                float db = db_1d[lev];
                float qw = qw_2d[h];
                float mi = (da + db * m_in[h]) * qw;
                float mo = (da + db * m_out[h]) * qw;
        """
        w_ref_stmt = (
            "acc_glob += q_in[qin_off] * ((da + db * w_ref[h]) * qw);"
            if has_w_ref
            else ""
        )
        stats_in_names = [
            "meta_i",
            "q_in",
            "out_high",
            "out_low",
            "m_in",
            "m_out",
            "w_ref",
            "da_1d",
            "db_1d",
            "qw_2d",
        ]
    else:
        nh_decl = ""
        mi_mo_code = """
                float mi = m_in[c];
                float mo = m_out[c];
        """
        w_ref_stmt = (
            "acc_glob += q_in[qin_off] * w_ref[c];" if has_w_ref else ""
        )
        stats_in_names = [
            "meta_i",
            "q_in",
            "out_high",
            "out_low",
            "m_in",
            "m_out",
            "w_ref",
        ]
    w_ref_store = (
        "part_out[out_base + 4] = sg;" if has_w_ref else ""
    )
    w_ref_reduce = (
        "float sg = metal::simd_sum(acc_glob);" if has_w_ref else ""
    )

    stats_src = f"""
        uint tx = thread_position_in_threadgroup.x;
        uint ty = thread_position_in_threadgroup.y;
        uint tg_x = threadgroup_position_in_grid.x;

        int NCELL = meta_i[0];
        int N_NOLOW = meta_i[1];
        int N_LOW = meta_i[2];
        int QIN_NOLOW = meta_i[3];
        {nh_decl}
        const int TILE_CELLS = 2048;
        int cell_start = int(tg_x) * TILE_CELLS;
        int cell_end = metal::min(cell_start + TILE_CELLS, NCELL);

        for (int k = int(ty); k < N_LOW; k += 8) {{
            int q_base = (N_NOLOW + k) * NCELL;
            int qin_base = (QIN_NOLOW + k) * NCELL;
            int ql_base = k * NCELL;
            float acc_tar = 0.0f;
            float acc_cur = 0.0f;
            float acc_pos = 0.0f;
            float acc_neg = 0.0f;
            float acc_glob = 0.0f;

            for (int c = cell_start + int(tx); c < cell_end; c += 32) {{
                int q_off = q_base + c;
                int qin_off = qin_base + c;
                float qh = out_high[q_off];
                float ql = out_low[ql_base + c];
                {mi_mo_code}
                float diff = qh - ql;
                acc_tar += q_in[qin_off] * mi;
                acc_cur += qh * mo;
                acc_pos += metal::max(diff, 0.0f) * mo;
                acc_neg += metal::max(-diff, 0.0f) * mo;
                {w_ref_stmt}
            }}

            float st = metal::simd_sum(acc_tar);
            float sc = metal::simd_sum(acc_cur);
            float sp = metal::simd_sum(acc_pos);
            float sn = metal::simd_sum(acc_neg);
            {w_ref_reduce}

            if (tx == 0) {{
                int out_base = (int(tg_x) * N_LOW + k) * {n_stat};
                part_out[out_base + 0] = st;
                part_out[out_base + 1] = sc;
                part_out[out_base + 2] = sp;
                part_out[out_base + 3] = sn;
                {w_ref_store}
            }}
        }}
    """
    stats_kern = mx.fast.metal_kernel(
        name=f"sl_bc_stats_w{int(has_w_ref)}_s{int(use_2d_sp)}",
        input_names=stats_in_names,
        output_names=["part_out"],
        source=stats_src,
    )

    apply_src = """
        uint cell = thread_position_in_grid.x;
        uint ty = thread_position_in_threadgroup.y;

        int NCELL = meta_i[0];
        int N_NOLOW = meta_i[1];
        int N_LOW = meta_i[2];
        int B_TOT = N_NOLOW + N_LOW;
        if (int(cell) >= NCELL) return;

        for (int b = int(ty); b < B_TOT; b += 8) {
            int h_off = b * NCELL + int(cell);
            float qh = out_high[h_off];
            if (b < N_NOLOW) {
                combined_out[h_off] = qh;
            } else {
                int k = b - N_NOLOW;
                float ql = out_low[k * NCELL + int(cell)];
                float sgn = sign_lam[k * 2 + 0];
                float lam = sign_lam[k * 2 + 1];
                float gap = metal::max(sgn * (qh - ql), 0.0f);
                float corr = metal::min(lam * gap, gap);
                combined_out[h_off] = qh - sgn * corr;
            }
        }
    """
    apply_kern = mx.fast.metal_kernel(
        name="sl_bc_apply_v1",
        input_names=["meta_i", "out_high", "out_low", "sign_lam"],
        output_names=["combined_out"],
        source=apply_src,
    )
    res = (stats_kern, apply_kern)
    _BC_KERNEL_CACHE[key] = res
    return res


def _run_bc_metal(
    q_in_mx: Any,
    out_high_mx: Any,
    out_low_mx: Any,
    m_in_mx: Any,
    m_out_mx: Any,
    w_ref_mx: Any | None,
    *,
    n_nolow: int,
    n_low: int,
    q_in_nolow_off: int | None = None,
    mass_meta_mx: tuple[Any, Any, Any] | None = None,
    skip_apply: bool = False,
) -> tuple[Any, Any | None]:
    b_tot, nlev, nlon, nlat = out_high_mx.shape
    nh = nlon * nlat
    ncell = nlev * nh
    has_w_ref = w_ref_mx is not None
    use_2d_sp = mass_meta_mx is not None and m_in_mx.size == nh
    n_stat = 5 if has_w_ref else 4
    n_tiles = (ncell + 2047) // 2048
    qin_off = n_nolow if q_in_nolow_off is None else q_in_nolow_off

    stats_kern, apply_kern = _get_bc_kernels(has_w_ref, use_2d_sp)
    meta_bc = _get_cached_ints_mx((ncell, n_nolow, n_low, qin_off, nh))
    dummy_mx = _get_cached_flts_mx((0.0,))

    stats_inputs = [
        meta_bc,
        q_in_mx,
        out_high_mx,
        out_low_mx,
        m_in_mx,
        m_out_mx,
        w_ref_mx if has_w_ref else dummy_mx,
    ]
    if use_2d_sp:
        assert mass_meta_mx is not None
        stats_inputs.extend(mass_meta_mx)

    (part_out,) = stats_kern(
        inputs=stats_inputs,
        grid=(n_tiles * 32, 8, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(n_tiles, n_low, n_stat)],
        output_dtypes=[mx.float32],
    )
    sums = mx.sum(part_out, axis=0)
    s_tar = sums[:, 0]
    s_cur = sums[:, 1]
    s_pos = sums[:, 2]
    s_neg = sums[:, 3]
    glob_tar_mx = sums[:, 4] if has_w_ref else None

    excess = s_cur - s_tar
    pos_mask = excess >= 0.0
    sgn = mx.where(pos_mask, 1.0, -1.0)
    cap = mx.where(pos_mask, s_pos, s_neg)
    ok = cap > 1.0e-30
    lam = mx.clip(
        mx.where(ok, (excess * sgn) / mx.where(ok, cap, 1.0), 0.0),
        0.0,
        1.0,
    )
    sign_lam = mx.stack([sgn, lam], axis=1)

    if skip_apply:
        return (out_high_mx, out_low_mx, sign_lam, mass_meta_mx), glob_tar_mx

    gx_apply = ((ncell + 31) // 32) * 32
    (combined_mx,) = apply_kern(
        inputs=[meta_bc, out_high_mx, out_low_mx, sign_lam],
        grid=(gx_apply, 8, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(b_tot, nlev, nlon, nlat)],
        output_dtypes=[mx.float32],
    )
    return combined_mx, glob_tar_mx


def _get_glob_cur_kernel(from_bc_pack: bool = False, use_2d_sp: bool = False):
    key = ("glob_cur_v2", from_bc_pack, use_2d_sp)
    kern = _BC_KERNEL_CACHE.get(key)
    if kern is not None:
        return kern

    in_names = ["meta_i"]
    if from_bc_pack:
        in_names.extend(["out_high", "out_low", "sign_lam"])
        k_head = """
            int ql_base = k * NCELL;
            float sgn = sign_lam[k * 2 + 0];
            float lam = sign_lam[k * 2 + 1];
        """
        val_expr = """
                float qh = out_high[q_base + c];
                float ql = out_low[ql_base + c];
                float gap = metal::max(sgn * (qh - ql), 0.0f);
                float val = qh - sgn * metal::min(lam * gap, gap);
        """
    else:
        in_names.append("combined_in")
        k_head = ""
        val_expr = "float val = combined_in[q_base + c];"

    in_names.append("w_new")
    if use_2d_sp:
        in_names.extend(["da_1d", "db_1d", "qw_2d"])
        nh_decl = "int NH = meta_i[3];"
        w_expr = """
                int lev = c / NH;
                int h = c % NH;
                float wn = (da_1d[lev] + db_1d[lev] * w_new[h]) * qw_2d[h];
        """
    else:
        nh_decl = ""
        w_expr = "float wn = w_new[c];"

    src = f"""
        uint tx = thread_position_in_threadgroup.x;
        uint ty = thread_position_in_threadgroup.y;
        uint tg_x = threadgroup_position_in_grid.x;

        int NCELL = meta_i[0];
        int N_NOLOW = meta_i[1];
        int N_LOW = meta_i[2];
        {nh_decl}
        const int TILE_CELLS = 2048;
        int cell_start = int(tg_x) * TILE_CELLS;
        int cell_end = metal::min(cell_start + TILE_CELLS, NCELL);

        for (int k = int(ty); k < N_LOW; k += 8) {{
            int q_base = (N_NOLOW + k) * NCELL;
            {k_head}
            float acc = 0.0f;
            for (int c = cell_start + int(tx); c < cell_end; c += 32) {{
                {val_expr}
                {w_expr}
                acc += val * wn;
            }}
            float sc = metal::simd_sum(acc);
            if (tx == 0) {{
                part_cur[int(tg_x) * N_LOW + k] = sc;
            }}
        }}
    """
    kern = mx.fast.metal_kernel(
        name=f"sl_glob_cur_v2_b{int(from_bc_pack)}_s{int(use_2d_sp)}",
        input_names=in_names,
        output_names=["part_cur"],
        source=src,
    )
    _BC_KERNEL_CACHE[key] = kern
    return kern


def _compute_global_scales_mlx(
    combined_mx: Any,
    glob_tar_mx: Any,
    w_new_mx: Any,
    *,
    ncell: int,
    n_nolow: int,
    n_low: int,
    nh: int = 0,
    mass_meta_mx: tuple[Any, Any, Any] | None = None,
):
    n_tiles = (ncell + 2047) // 2048
    from_bc_pack = isinstance(combined_mx, tuple)
    use_2d_sp = mass_meta_mx is not None and nh > 0 and w_new_mx.size == nh
    cur_kern = _get_glob_cur_kernel(from_bc_pack, use_2d_sp)
    meta_i = _get_cached_ints_mx((ncell, n_nolow, n_low, nh))
    inputs: list[Any] = [meta_i]
    if from_bc_pack:
        out_high_mx, out_low_mx, sign_lam_mx, _ = combined_mx
        inputs.extend([out_high_mx, out_low_mx, sign_lam_mx])
    else:
        inputs.append(combined_mx)
    inputs.append(w_new_mx)
    if use_2d_sp:
        assert mass_meta_mx is not None
        inputs.extend(mass_meta_mx)
    (part_cur,) = cur_kern(
        inputs=inputs,
        grid=(n_tiles * 32, 8, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(n_tiles, n_low)],
        output_dtypes=[mx.float32],
    )
    currents = mx.sum(part_cur, axis=0)
    ok = (currents > 1.0e-30) & (glob_tar_mx > 1.0e-30)
    return mx.where(
        ok,
        mx.clip(glob_tar_mx / mx.where(ok, currents, 1.0), 2.0 / 3.0, 1.5),
        1.0,
    )


def apply_global_mass_fixer_mlx(
    combined_mx: Any,
    glob_tar_mx: Any,
    w_new_jax: jax.Array,
    *,
    n_dyn: int,
    n_nolow: int,
) -> Any:
    """Scale conserved nodal tracers in MLX and return ``(n_nodal, nlev, nlon, nlat)``."""
    b_tot, nlev, nlon, nlat = combined_mx.shape
    ncell = nlev * nlon * nlat
    n_nodal = b_tot - n_dyn
    n_low = b_tot - n_nolow
    if n_low <= 0 or glob_tar_mx is None:
        return combined_mx[n_dyn:]

    w_new_mx = _as_f32_mx(w_new_jax)
    scales_mx = _compute_global_scales_mlx(
        combined_mx,
        glob_tar_mx,
        w_new_mx,
        ncell=ncell,
        n_nolow=n_nolow,
        n_low=n_low,
    )
    key = ("glob_scale_nodal_v1",)
    scale_kern = _BC_KERNEL_CACHE.get(key)
    if scale_kern is None:
        src = """
            uint cell = thread_position_in_grid.x;
            uint ty = thread_position_in_threadgroup.y;
            int NCELL = meta_i[0];
            int N_DYN = meta_i[1];
            int N_NOLOW = meta_i[2];
            int N_NODAL = meta_i[3];
            if (int(cell) >= NCELL) return;
            for (int j = int(ty); j < N_NODAL; j += 8) {
                int b = N_DYN + j;
                float v = combined_in[b * NCELL + int(cell)];
                if (b >= N_NOLOW) {
                    v *= scales[b - N_NOLOW];
                }
                nodal_out[j * NCELL + int(cell)] = v;
            }
        """
        scale_kern = mx.fast.metal_kernel(
            name="sl_glob_scale_nodal_v1",
            input_names=["meta_i", "combined_in", "scales"],
            output_names=["nodal_out"],
            source=src,
        )
        _BC_KERNEL_CACHE[key] = scale_kern

    meta_s = mx.array([ncell, n_dyn, n_nolow, n_nodal], dtype=mx.int32)
    gx = ((ncell + 31) // 32) * 32
    (nodal_out_mx,) = scale_kern(
        inputs=[meta_s, combined_mx, scales_mx],
        grid=(gx, 8, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(n_nodal, nlev, nlon, nlat)],
        output_dtypes=[mx.float32],
    )
    return nodal_out_mx


def advance_x0_nodal_mlx(
    x_raw_mx: Any,
    acc_tr_mx: Any,
    capped_water_mx: Any,
    *,
    dt_f: float,
    capped_canon_indices: tuple[int, ...],
    canon_to_stage2_perm: tuple[int, ...],
    sync_x0_canon_indices: tuple[int, ...],
    nlev: int,
    nlon: int,
    nlat: int,
) -> tuple[Any, Any]:
    """Compute ``x0 = x_raw + dt * tend`` in MLX in Stage-2 order plus JAX sync slices."""
    n_nodal = len(canon_to_stage2_perm)
    n_sync = len(sync_x0_canon_indices)
    ncell = nlev * nlon * nlat
    key = (
        "adv_x0_v2",
        n_nodal,
        capped_canon_indices,
        canon_to_stage2_perm,
        sync_x0_canon_indices,
    )
    kern = _BC_KERNEL_CACHE.get(key)
    if kern is None:
        cap_pos = [-1] * n_nodal
        for pos, c_idx in enumerate(capped_canon_indices):
            cap_pos[c_idx] = pos
        cap_c = "{" + ", ".join(str(p) for p in cap_pos) + "}"
        s2_to_canon = [0] * n_nodal
        for c_idx, s2_idx in enumerate(canon_to_stage2_perm):
            s2_to_canon[s2_idx] = c_idx
        s2_c = "{" + ", ".join(str(c) for c in s2_to_canon) + "}"
        sync_pos_by_c = [-1] * n_nodal
        for sk, c_idx in enumerate(sync_x0_canon_indices):
            sync_pos_by_c[c_idx] = sk
        sync_c = "{" + ", ".join(str(p) for p in sync_pos_by_c) + "}"
        adv_hdr = f"""
            constant int CAP_POS[{n_nodal}] = {cap_c};
            constant int S2_TO_CANON[{n_nodal}] = {s2_c};
            constant int SYNC_POS_BY_C[{n_nodal}] = {sync_c};
        """
        src = f"""
            const int N_NODAL = {n_nodal};
            const int N_SYNC = {n_sync};

            uint cell = thread_position_in_grid.x;
            uint ty = thread_position_in_threadgroup.y;
            int NCELL = meta_i[0];
            if (int(cell) >= NCELL) return;
            float dt = dt_arr[0];

            for (int s2 = int(ty); s2 < N_NODAL; s2 += 8) {{
                int c_idx = S2_TO_CANON[s2];
                int cp = CAP_POS[c_idx];
                float tend = (cp >= 0)
                    ? capped_water[cp * NCELL + int(cell)]
                    : acc_tr[(c_idx - 1) * NCELL + int(cell)];
                float x0_val = x_raw[c_idx * NCELL + int(cell)] + dt * tend;
                x0_stage2[s2 * NCELL + int(cell)] = x0_val;
                if (N_SYNC > 0) {{
                    int sk = SYNC_POS_BY_C[c_idx];
                    if (sk >= 0) {{
                        x0_sync[sk * NCELL + int(cell)] = x0_val;
                    }}
                }}
            }}
        """
        ktag = abs(hash(key)) & 0xFFFFF
        kern = mx.fast.metal_kernel(
            name=f"sl_adv_x0_v2_n{n_nodal}_s{n_sync}_{ktag}",
            input_names=["meta_i", "dt_arr", "x_raw", "acc_tr", "capped_water"],
            output_names=["x0_stage2", "x0_sync"],
            header=adv_hdr,
            source=src,
        )
        _BC_KERNEL_CACHE[key] = kern

    meta_i = _get_cached_ints_mx((ncell,))
    dt_arr = _get_cached_flts_mx((float(dt_f),))
    gx = ((ncell + 31) // 32) * 32
    sync_shape = (
        (n_sync, nlev, nlon, nlat) if n_sync > 0 else (1,)
    )
    x0_s2_mx, x0_sync_mx = kern(
        inputs=[meta_i, dt_arr, x_raw_mx, acc_tr_mx, capped_water_mx],
        grid=(gx, 8, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(n_nodal, nlev, nlon, nlat), sync_shape],
        output_dtypes=[mx.float32, mx.float32],
    )
    return x0_s2_mx, (x0_sync_mx if n_sync > 0 else None)


def init_clean_nodal_mlx(
    x_raw_mx: Any,
    dp_jax: jax.Array | None,
    *,
    nonneg_canon_mask: tuple[int, ...],
    has_mcp: bool,
    raw_coupled_canon_indices: tuple[int, ...],
    sync_tr_indices: tuple[int, ...],
) -> tuple[Any, Any, Any]:
    """Clean/clamp initial MLX nodal tracers (with optional ``MassConservingPositivity``)."""
    n_nodal, nlev, ncols = x_raw_mx.shape
    n_extra = n_nodal - 1
    n_rc = len(raw_coupled_canon_indices)
    n_sync = len(sync_tr_indices)
    dp_mx = _as_f32_mx(dp_jax).reshape(nlev, ncols) if (has_mcp and dp_jax is not None) else mx.ones((nlev, ncols), dtype=mx.float32)

    key = (
        "init_clean_v2",
        nlev,
        n_nodal,
        has_mcp,
        nonneg_canon_mask,
        raw_coupled_canon_indices,
        sync_tr_indices,
    )
    kern = _BC_KERNEL_CACHE.get(key)
    if kern is None:
        nn_c = "{" + ", ".join(str(m) for m in nonneg_canon_mask) + "}"
        rc_c = "{" + ", ".join(str(i) for i in raw_coupled_canon_indices) + "}"
        sync_pos = [-1] * n_nodal
        for pos, tr_i in enumerate(sync_tr_indices):
            sync_pos[1 + tr_i] = pos
        sp_c = "{" + ", ".join(str(p) for p in sync_pos) + "}"
        init_hdr = f"""
            constant int NN_MASK[{n_nodal}] = {nn_c};
            constant int RC_IDX[{max(n_rc, 1)}] = {rc_c if n_rc > 0 else "{0}"};
            constant int SYNC_POS[{n_nodal}] = {sp_c};
        """
        src = f"""
            const int NLEV = {nlev};
            const int N_NODAL = {n_nodal};
            const int N_RC = {n_rc};
            const int HAS_MCP = {1 if has_mcp else 0};

            uint col = thread_position_in_grid.x;
            uint ty = thread_position_in_threadgroup.y;
            int NCOLS = meta_i[0];
            if (int(col) >= NCOLS) return;
            int NCELL = NLEV * NCOLS;

            for (int rk = int(ty); rk < N_RC; rk += 8) {{
                int c_idx = RC_IDX[rk];
                for (int lev = 0; lev < NLEV; ++lev) {{
                    int cell = lev * NCOLS + int(col);
                    raw_coupled_out[rk * NCELL + cell] = x_raw[c_idx * NCELL + cell];
                }}
            }}

            for (int c_idx = 1 + int(ty); c_idx < N_NODAL; c_idx += 8) {{
                int sp = SYNC_POS[c_idx];
                float scale = 1.0f;
                if (HAS_MCP != 0) {{
                    float m_tot = 0.0f;
                    float m_clip = 0.0f;
                    for (int lev = 0; lev < NLEV; ++lev) {{
                        int cell = lev * NCOLS + int(col);
                        float v = x_raw[c_idx * NCELL + cell];
                        float dpk = dp_in[cell];
                        m_tot += dpk * v;
                        m_clip += dpk * metal::max(v, 0.0f);
                    }}
                    scale = (m_clip > 0.0f) ? (metal::max(m_tot, 0.0f) / m_clip) : 0.0f;
                }}
                for (int lev = 0; lev < NLEV; ++lev) {{
                    int cell = lev * NCOLS + int(col);
                    float v = x_raw[c_idx * NCELL + cell];
                    float vc;
                    if (HAS_MCP != 0) {{
                        vc = metal::max(v, 0.0f) * scale;
                    }} else {{
                        vc = (NN_MASK[c_idx] != 0) ? metal::max(v, 0.0f) : v;
                    }}
                    state_tr_out[(c_idx - 1) * NCELL + cell] = vc;
                    if (sp >= 0) {{
                        sync_tr_out[sp * NCELL + cell] = vc;
                    }}
                }}
            }}
        """
        ktag = abs(hash(key)) & 0xFFFFF
        kern = mx.fast.metal_kernel(
            name=f"sl_init_clean_v2_l{nlev}_n{n_nodal}_m{int(has_mcp)}_s{n_sync}_{ktag}",
            input_names=["meta_i", "x_raw", "dp_in"],
            output_names=["state_tr_out", "raw_coupled_out", "sync_tr_out"],
            header=init_hdr,
            source=src,
        )
        _BC_KERNEL_CACHE[key] = kern

    meta_i = _get_cached_ints_mx((ncols,))
    gx = ((ncols + 31) // 32) * 32
    tr_shape = (n_extra, nlev, ncols) if n_extra > 0 else (1,)
    sync_shape = (n_sync, nlev, ncols) if n_sync > 0 else (1,)
    st_out, rc_out, sy_out = kern(
        inputs=[meta_i, x_raw_mx, dp_mx],
        grid=(gx, 8, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[tr_shape, (n_rc, nlev, ncols), sync_shape],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return (
        st_out if n_extra > 0 else mx.zeros((0, nlev, ncols), dtype=mx.float32),
        rc_out,
        sy_out if n_sync > 0 else None,
    )


def finish_step_nodal_mlx(
    combined_mx: Any,
    glob_tar_mx: Any | None,
    w_new_jax: jax.Array | None,
    dp_jax: jax.Array | None,
    *,
    n_dyn: int,
    n_nolow: int,
    canon_to_stage2_perm: tuple[int, ...],
    nonneg_canon_mask: tuple[int, ...],
    has_mcp: bool,
    raw_coupled_canon_indices: tuple[int, ...],
    sync_tr_indices: tuple[int, ...],
    x_tr_sum_mx: Any | None = None,
) -> tuple[Any, Any, Any | None, Any, Any | None]:
    """Scale conserved tracers, apply ``MassConservingPositivity`` + clamp, accumulate, and slice."""
    from_bc_pack = isinstance(combined_mx, tuple)
    if from_bc_pack:
        out_high_mx, out_low_mx, sign_lam_mx, mass_meta_mx = combined_mx
        b_tot, nlev, nlon, nlat = out_high_mx.shape
    else:
        out_high_mx = out_low_mx = sign_lam_mx = mass_meta_mx = None
        b_tot, nlev, nlon, nlat = combined_mx.shape

    ncols = nlon * nlat
    ncell = nlev * ncols
    n_nodal = b_tot - n_dyn
    n_extra = n_nodal - 1
    n_low = b_tot - n_nolow
    has_glob = n_low > 0 and glob_tar_mx is not None and w_new_jax is not None
    has_accum = x_tr_sum_mx is not None
    n_rc = len(raw_coupled_canon_indices)
    n_sync = len(sync_tr_indices)

    w_new_mx = _as_f32_mx(w_new_jax) if has_glob else None
    if has_glob:
        assert w_new_mx is not None
        scales_mx = _compute_global_scales_mlx(
            combined_mx,
            glob_tar_mx,
            w_new_mx,
            ncell=ncell,
            n_nolow=n_nolow,
            n_low=n_low,
            nh=ncols,
            mass_meta_mx=mass_meta_mx,
        )
    else:
        scales_mx = mx.ones((max(n_low, 1),), dtype=mx.float32)

    if has_mcp and dp_jax is not None:
        if dp_jax is w_new_jax and w_new_mx is not None:
            dp_mx = w_new_mx
        else:
            dp_mx = _as_f32_mx(dp_jax)
        use_2d_dp = mass_meta_mx is not None and dp_mx.size == ncols
        dp_mx = dp_mx.reshape(ncols) if use_2d_dp else dp_mx.reshape(nlev, ncols)
    else:
        use_2d_dp = False
        dp_mx = mx.ones((nlev, ncols), dtype=mx.float32)

    key = (
        "finish_nodal_v5",
        nlev,
        n_dyn,
        n_nolow,
        n_nodal,
        from_bc_pack,
        use_2d_dp,
        has_glob,
        has_mcp,
        has_accum,
        canon_to_stage2_perm,
        nonneg_canon_mask,
        raw_coupled_canon_indices,
        sync_tr_indices,
    )
    kern = _BC_KERNEL_CACHE.get(key)
    if kern is None:
        c2s_c = "{" + ", ".join(str(p) for p in canon_to_stage2_perm) + "}"
        nn_c = "{" + ", ".join(str(m) for m in nonneg_canon_mask) + "}"
        rc_pos = [-1] * n_nodal
        for pos, c_idx in enumerate(raw_coupled_canon_indices):
            rc_pos[c_idx] = pos
        rc_c = "{" + ", ".join(str(p) for p in rc_pos) + "}"
        sync_pos = [-1] * n_nodal
        for pos, tr_i in enumerate(sync_tr_indices):
            sync_pos[1 + tr_i] = pos
        sp_c = "{" + ", ".join(str(p) for p in sync_pos) + "}"
        fin_hdr = f"""
            constant int C2S[{n_nodal}] = {c2s_c};
            constant int NN_MASK[{n_nodal}] = {nn_c};
            constant int RC_POS[{n_nodal}] = {rc_c};
            constant int SYNC_POS[{n_nodal}] = {sp_c};
        """

        accum_stmt = (
            "sum_out[c_off + cell] = sum_in[c_off + cell] + vc;"
            if has_accum
            else ""
        )
        if from_bc_pack:
            bc_head = """
                int k_low = b - N_NOLOW;
                int ql_off = (k_low >= 0) ? (k_low * NCELL) : 0;
                float sgn = (k_low >= 0) ? sign_lam[k_low * 2 + 0] : 0.0f;
                float lam = (k_low >= 0) ? sign_lam[k_low * 2 + 1] : 0.0f;
            """
            read_v_code = """
                    float qh = out_high[b_off + cell];
                    float raw_v;
                    if (k_low >= 0) {
                        float ql = out_low[ql_off + cell];
                        float gap = metal::max(sgn * (qh - ql), 0.0f);
                        raw_v = qh - sgn * metal::min(lam * gap, gap);
                    } else {
                        raw_v = qh;
                    }
                    float v = raw_v * g_scale;
            """
        else:
            bc_head = ""
            read_v_code = "float v = combined_in[b_off + cell] * g_scale;"

        if use_2d_dp:
            sp_col_decl = "float sp_col = dp_in[int(col)];"
            dpk_expr = "float dpk = da_1d[lev] + db_1d[lev] * sp_col;"
        else:
            sp_col_decl = ""
            dpk_expr = "float dpk = dp_in[cell];"

        src = f"""
            const int NLEV = {nlev};
            const int N_DYN = {n_dyn};
            const int N_NOLOW = {n_nolow};
            const int N_NODAL = {n_nodal};
            const int HAS_GLOB = {1 if has_glob else 0};
            const int HAS_MCP = {1 if has_mcp else 0};

            uint col = thread_position_in_grid.x;
            uint tx = thread_position_in_threadgroup.x;
            int c_idx = int(thread_position_in_grid.y);
            int NCOLS = meta_i[0];
            if (int(col) >= NCOLS || c_idx >= N_NODAL) return;
            int NCELL = NLEV * NCOLS;
            {sp_col_decl}

            threadgroup float sh_v[NLEV * 64];

            {{
                int b = N_DYN + C2S[c_idx];
                float g_scale = (HAS_GLOB != 0 && b >= N_NOLOW)
                    ? scales[b - N_NOLOW]
                    : 1.0f;
                int b_off = b * NCELL;
                int c_off = c_idx * NCELL;
                int rcp = RC_POS[c_idx];
                int sp = SYNC_POS[c_idx];
                {bc_head}

                float m_tot = 0.0f;
                float m_clip = 0.0f;
                for (int lev = 0; lev < NLEV; ++lev) {{
                    int cell = lev * NCOLS + int(col);
                    {read_v_code}
                    sh_v[lev * 64 + int(tx)] = v;
                    if (HAS_MCP != 0 && c_idx > 0) {{
                        {dpk_expr}
                        m_tot += dpk * v;
                        m_clip += dpk * metal::max(v, 0.0f);
                    }}
                }}
                float mcp_scale = (HAS_MCP != 0 && c_idx > 0)
                    ? ((m_clip > 0.0f) ? (metal::max(m_tot, 0.0f) / m_clip) : 0.0f)
                    : 1.0f;

                for (int lev = 0; lev < NLEV; ++lev) {{
                    int cell = lev * NCOLS + int(col);
                    float v = sh_v[lev * 64 + int(tx)];
                    x_raw_out[c_off + cell] = v;
                    if (rcp >= 0) {{
                        raw_coupled_out[rcp * NCELL + cell] = v;
                    }}
                    float vc;
                    if (HAS_MCP != 0 && c_idx > 0) {{
                        vc = metal::max(v, 0.0f) * mcp_scale;
                    }} else {{
                        vc = (NN_MASK[c_idx] != 0) ? metal::max(v, 0.0f) : v;
                    }}
                    if (c_idx > 0) {{
                        state_tr_out[(c_idx - 1) * NCELL + cell] = vc;
                    }}
                    if (sp >= 0) {{
                        sync_tr_out[sp * NCELL + cell] = vc;
                    }}
                    {accum_stmt}
                }}
            }}
        """
        in_names = ["meta_i"]
        if from_bc_pack:
            in_names.extend(["out_high", "out_low", "sign_lam"])
        else:
            in_names.append("combined_in")
        in_names.extend(["scales", "dp_in"])
        if use_2d_dp:
            in_names.extend(["da_1d", "db_1d"])
        if has_accum:
            in_names.append("sum_in")
        out_names = [
            "x_raw_out",
            "state_tr_out",
            "raw_coupled_out",
            "sync_tr_out",
        ] + (["sum_out"] if has_accum else [])
        ktag = abs(hash(key)) & 0xFFFFF
        kern = mx.fast.metal_kernel(
            name=(
                f"sl_finish_v5_l{nlev}_n{n_nodal}_b{int(from_bc_pack)}_"
                f"d{int(use_2d_dp)}_g{int(has_glob)}_m{int(has_mcp)}_"
                f"a{int(has_accum)}_s{n_sync}_{ktag}"
            ),
            input_names=in_names,
            output_names=out_names,
            header=fin_hdr,
            source=src,
        )
        _BC_KERNEL_CACHE[key] = kern

    meta_i = _get_cached_ints_mx((ncols,))
    gx = ((ncols + 63) // 64) * 64
    tr_shape = (n_extra, nlev, ncols) if n_extra > 0 else (1,)
    sync_shape = (n_sync, nlev, ncols) if n_sync > 0 else (1,)
    inputs: list[Any] = [meta_i]
    if from_bc_pack:
        inputs.extend([out_high_mx, out_low_mx, sign_lam_mx])
    else:
        inputs.append(combined_mx)
    inputs.extend([scales_mx, dp_mx])
    if use_2d_dp:
        assert mass_meta_mx is not None
        inputs.extend([mass_meta_mx[0], mass_meta_mx[1]])
    if has_accum:
        inputs.append(x_tr_sum_mx)
    out_shapes = [
        (n_nodal, nlev, ncols),
        tr_shape,
        (n_rc, nlev, ncols),
        sync_shape,
    ] + ([(n_nodal, nlev, ncols)] if has_accum else [])
    out_dtypes = [mx.float32] * len(out_shapes)
    outs = kern(
        inputs=inputs,
        grid=(gx, n_nodal, 1),
        threadgroup=(64, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    x_raw_out = outs[0]
    state_tr_out = (
        outs[1]
        if n_extra > 0
        else mx.zeros((0, nlev, ncols), dtype=mx.float32)
    )
    raw_coupled_out = outs[2]
    sync_tr_out = outs[3] if n_sync > 0 else None
    sum_out = outs[4] if has_accum else None
    return x_raw_out, state_tr_out, sum_out, raw_coupled_out, sync_tr_out


def _run_cubic_from_mx(
    fields_mx: Any,
    dep_cart_mx: Any,
    dep_sig_mx: Any,
    grid: spherical_harmonic.Grid,
    sigma_nodes_np: np.ndarray,
    *,
    n_unlim: int,
    n_nolow: int,
    ref_temp_np: np.ndarray | None,
    t_ref_channel: int,
    m_in_jax: jax.Array | None,
    m_out_jax: jax.Array | None,
    w_ref_jax: jax.Array | None = None,
    nodal_fields_mx: Any | None = None,
    mass_meta_mx: tuple[Any, Any, Any] | None = None,
    skip_bc_apply: bool = False,
):
    n_dyn, nlev, nlon, nlat = fields_mx.shape
    n_nodal = int(nodal_fields_mx.shape[0]) if nodal_fields_mx is not None else 0
    b_tot = n_dyn + n_nodal
    ncell = nlev * nlon * nlat
    n_low = max(b_tot - n_nolow, 0)

    phi_mx, lon0, dlon = _get_grid_phi_mx(grid)
    sig_mx = _get_cached_1d_f32_mx(sigma_nodes_np)
    if ref_temp_np is not None:
        ref_mx = _get_cached_1d_f32_mx(ref_temp_np)
    else:
        ref_mx = _get_cached_1d_f32_mx(np.zeros((nlev,), dtype=np.float32))

    meta_i = _get_cached_ints_mx((b_tot, n_unlim, n_nolow, t_ref_channel, n_dyn))
    meta_f = _get_cached_flts_mx((float(lon0), float(dlon)))
    nodal_in = (
        nodal_fields_mx.reshape(n_nodal, nlev, nlon, nlat)
        if nodal_fields_mx is not None
        else fields_mx
    )

    ty_dim = 8
    kern = _get_cubic_3d_kernel(nlev, nlon, nlat, ty_dim)
    gx = ((ncell + 31) // 32) * 32
    low_elems = max(n_low * ncell, 1)

    out_high_mx, out_low_mx = kern(
        inputs=[
            meta_i,
            meta_f,
            phi_mx,
            sig_mx,
            ref_mx,
            dep_cart_mx,
            dep_sig_mx,
            fields_mx,
            nodal_in,
        ],
        grid=(gx, ty_dim, 1),
        threadgroup=(32, ty_dim, 1),
        output_shapes=[(b_tot, nlev, nlon, nlat), (low_elems,)],
        output_dtypes=[mx.float32, mx.float32],
    )
    if n_low > 0:
        if m_in_jax is not None and m_out_jax is not None:
            m_in_mx = _as_f32_mx(m_in_jax)
            m_out_mx = _as_f32_mx(m_out_jax)
            w_ref_mx = _as_f32_mx(w_ref_jax) if w_ref_jax is not None else None
            if nodal_fields_mx is not None and n_nolow >= n_dyn:
                q_src_mx = nodal_in
                qin_off = n_nolow - n_dyn
            else:
                q_src_mx = fields_mx
                qin_off = n_nolow
            combined_mx, glob_tar_mx = _run_bc_metal(
                q_src_mx,
                out_high_mx,
                out_low_mx,
                m_in_mx,
                m_out_mx,
                w_ref_mx,
                n_nolow=n_nolow,
                n_low=n_low,
                q_in_nolow_off=qin_off,
                mass_meta_mx=mass_meta_mx,
                skip_apply=skip_bc_apply,
            )
            del out_high_mx, out_low_mx
            return combined_mx, None, glob_tar_mx
        return out_high_mx, out_low_mx.reshape(n_low, nlev, nlon, nlat), None
    return out_high_mx, None, None


def interp_3d_cubic_metal(
    fields_jax: jax.Array,
    dep_cart_jax: jax.Array,
    dep_sigma_jax: jax.Array,
    grid: spherical_harmonic.Grid,
    sigma_nodes_np: np.ndarray,
    *,
    n_unlim: int,
    n_nolow: int,
    ref_temp_np: np.ndarray | None = None,
    t_ref_channel: int = -1,
    m_in_jax: jax.Array | None = None,
    m_out_jax: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    """Run fused Metal 3-D cubic + quasi-monotone + trilinear `q_low` gather."""
    dep_cart_mx = _as_f32_mx(dep_cart_jax)
    dep_sig_mx = _as_f32_mx(dep_sigma_jax)
    fields_mx = _as_f32_mx(fields_jax)
    high_mx, low_mx, _ = _run_cubic_from_mx(
        fields_mx,
        dep_cart_mx,
        dep_sig_mx,
        grid,
        sigma_nodes_np,
        n_unlim=n_unlim,
        n_nolow=n_nolow,
        ref_temp_np=ref_temp_np,
        t_ref_channel=t_ref_channel,
        m_in_jax=m_in_jax,
        m_out_jax=m_out_jax,
    )
    mps_dev = jax.devices("mps")[0]
    if low_mx is not None:
        mx.eval(high_mx, low_mx)
        return (
            jax.device_put(np.array(high_mx, copy=False), mps_dev),
            jax.device_put(np.array(low_mx, copy=False), mps_dev),
        )
    mx.eval(high_mx)
    return jax.device_put(np.array(high_mx, copy=False), mps_dev), None


def dep_and_interp_3d_metal(
    fields_jax: jax.Array,
    wind_3d_jax: jax.Array,
    sigma_dot_jax: jax.Array,
    grid: spherical_harmonic.Grid,
    *,
    dt: float,
    iterations: int,
    raw_centers_np: np.ndarray,
    raw_boundaries_np: np.ndarray,
    interp_centers_np: np.ndarray,
    use_log_p: bool,
    n_unlim: int,
    n_nolow: int,
    ref_temp_np: np.ndarray | None = None,
    t_ref_channel: int = -1,
    m_in_jax: jax.Array | None = None,
    m_out_jax: jax.Array | None = None,
    w_ref_jax: jax.Array | None = None,
    init_dep_cart_mx: Any = None,
    init_dep_sig_mx: Any = None,
    want_raw_dep_mx: bool = False,
    nodal_fields_mx: Any = None,
    return_combined_mx: bool = False,
    project_wind: bool = False,
    planetary_rotation_rate: float | None = None,
    scale_inv_cos_lat: bool = False,
    mass_meta_mx: tuple[Any, Any, Any] | None = None,
    return_bc_pack: bool = False,
) -> tuple[jax.Array, jax.Array | None, Any, Any, Any]:
    """Run fused 3-D departure solve + 3-D cubic SL + BC mass fixer in one MLX pass."""
    n_dyn, nlev, nlon, nlat = fields_jax.shape
    ncell = nlev * nlon * nlat

    phi_mx, lon0, dlon = _get_grid_phi_mx(grid)
    arr2d_mx = _get_arrival_2d_mx(grid)
    centers_mx = _get_cached_1d_f32_mx(raw_centers_np)
    bounds_mx = _get_cached_1d_f32_mx(raw_boundaries_np)

    has_init = init_dep_cart_mx is not None and init_dep_sig_mx is not None
    dummy_mx = _get_cached_flts_mx((0.0,))
    meta_dep_i = _get_cached_ints_mx(
        (1 if has_init else 0, 1 if use_log_p else 0)
    )
    meta_dep_f = _get_cached_flts_mx(
        (float(lon0), float(dlon), float(dt), float(dt) / float(grid.radius))
    )

    wind_mx = _as_f32_mx(wind_3d_jax)
    sdot_mx = _as_f32_mx(sigma_dot_jax)
    fields_mx = _as_f32_mx(fields_jax)

    dep_kern = _get_dep_3d_kernel(nlev, nlon, nlat, iterations)
    gx_dep = ((ncell + 255) // 256) * 256
    dep_cart_mx, dep_sig_raw_mx, dep_sig_interp_mx = dep_kern(
        inputs=[
            meta_dep_i,
            meta_dep_f,
            arr2d_mx,
            phi_mx,
            centers_mx,
            bounds_mx,
            wind_mx,
            sdot_mx,
            init_dep_cart_mx if has_init else dummy_mx,
            init_dep_sig_mx if has_init else dummy_mx,
        ],
        grid=(gx_dep, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (3, nlev, nlon, nlat),
            (nlev, nlon, nlat),
            (nlev, nlon, nlat),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )

    high_mx, _, glob_tar_mx = _run_cubic_from_mx(
        fields_mx,
        dep_cart_mx,
        dep_sig_interp_mx,
        grid,
        interp_centers_np,
        n_unlim=n_unlim,
        n_nolow=n_nolow,
        ref_temp_np=ref_temp_np,
        t_ref_channel=t_ref_channel,
        m_in_jax=m_in_jax,
        m_out_jax=m_out_jax,
        w_ref_jax=w_ref_jax,
        nodal_fields_mx=nodal_fields_mx,
        mass_meta_mx=mass_meta_mx,
        skip_bc_apply=return_bc_pack,
    )
    del fields_mx, wind_mx, sdot_mx, dep_sig_interp_mx
    mps_dev = jax.devices("mps")[0]

    if return_combined_mx:
        raw_high_for_dyn = high_mx[0] if isinstance(high_mx, tuple) else high_mx
        if project_wind:
            high_dyn_mx = project_dyn_arrival_mlx(
                raw_high_for_dyn,
                dep_cart_mx,
                grid,
                n_keep_in=n_dyn,
                rotate=True,
                planetary_rotation_rate=planetary_rotation_rate,
                scale_inv_cos_lat=scale_inv_cos_lat,
            )
            eval_list = [high_dyn_mx]
        else:
            high_dyn_mx = raw_high_for_dyn[:n_dyn]
            eval_list = [high_dyn_mx, dep_cart_mx]
        if isinstance(high_mx, tuple):
            eval_list.extend([high_mx[0], high_mx[1], high_mx[2]])
        else:
            eval_list.append(high_mx)
        if want_raw_dep_mx:
            eval_list.extend([dep_cart_mx, dep_sig_raw_mx])
        if glob_tar_mx is not None:
            eval_list.append(glob_tar_mx)
        mx.eval(*eval_list)
        high_dyn_j = jax.device_put(np.array(high_dyn_mx, copy=False), mps_dev)
        dep_cart_j = (
            None
            if project_wind
            else jax.device_put(np.array(dep_cart_mx, copy=False), mps_dev)
        )
        return (
            high_dyn_j,
            dep_cart_j,
            high_mx,
            dep_sig_raw_mx if want_raw_dep_mx else None,
            glob_tar_mx,
        )

    if project_wind:
        proj_mx = project_dyn_arrival_mlx(
            high_mx,
            dep_cart_mx,
            grid,
            n_keep_in=int(high_mx.shape[0]),
            rotate=True,
            planetary_rotation_rate=planetary_rotation_rate,
            scale_inv_cos_lat=scale_inv_cos_lat,
        )
        eval_list = [proj_mx]
        if want_raw_dep_mx:
            eval_list.extend([dep_cart_mx, dep_sig_raw_mx])
        if glob_tar_mx is not None:
            eval_list.append(glob_tar_mx)
        mx.eval(*eval_list)
        proj_j = jax.device_put(np.array(proj_mx, copy=False), mps_dev)
        glob_tar_j = (
            jax.device_put(np.array(glob_tar_mx, copy=False), mps_dev)
            if glob_tar_mx is not None
            else None
        )
        return (
            proj_j,
            None,
            dep_cart_mx if want_raw_dep_mx else None,
            dep_sig_raw_mx if want_raw_dep_mx else None,
            glob_tar_j,
        )

    eval_list = [high_mx, dep_cart_mx]
    if want_raw_dep_mx:
        eval_list.append(dep_sig_raw_mx)
    if glob_tar_mx is not None:
        eval_list.append(glob_tar_mx)
    mx.eval(*eval_list)

    high_j = jax.device_put(np.array(high_mx, copy=False), mps_dev)
    dep_cart_j = jax.device_put(np.array(dep_cart_mx, copy=False), mps_dev)
    glob_tar_j = (
        jax.device_put(np.array(glob_tar_mx, copy=False), mps_dev)
        if glob_tar_mx is not None
        else None
    )
    return (
        high_j,
        dep_cart_j,
        dep_cart_mx if want_raw_dep_mx else None,
        dep_sig_raw_mx if want_raw_dep_mx else None,
        glob_tar_j,
    )
