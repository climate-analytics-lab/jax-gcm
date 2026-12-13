"""Vectorized, zero-WhileLoop semi-Lagrangian departure, interpolation, and mass fixers.

Used on Apple Silicon Metal (`mps`) where `jnp.searchsorted` lowers to a
host-synchronized `WhileLoopPrimitive` and Dinosaur's per-tracer `@jax.jit`
`interpolate_3d` calls recompute identical 3-D stencils and materialize
hundreds of megabytes of 6-D `(nlev, nlon, nlat, 4, 4, 4)` gather tensors.

Key invariants preserved to float32 precision (and bit-identical on stencils):
1. Static power-of-2 binary search `_searchsorted_right_static` reproduces
   `jnp.searchsorted(..., side='right')` with zero `WhileLoopPrimitive`s.
2. Horizontal and vertical Lagrange stencils are computed once per RK2 stage
   and shared across `(u, v, T')` and all nodal tracers.
3. The Bermejo-Conde low-order trilinear interpolant `q_low` reuses the exact
   `2 x 2 x 2` inner bracketing-cell corners already gathered for the cubic
   interpolant and quasi-monotone limiter, requiring zero extra gathers.
4. In Crank-Nicolson RK2 Stage 1 (`x_star`), only tracers coupled to
   `nodal_velocities` or `nonadvective_terms` (`humidity_key` and `cloud_keys`)
   are transported; uncoupled passive tracers on `x_star` are unread before
   Stage 2 recomputes all tracers from `x0`.
"""

from __future__ import annotations

from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
from dinosaur import primitive_equations, semi_lagrangian, spherical_harmonic
from jcm.dycore.dinosaur import _sl_metal
from jcm.filters import stable_quotient


def _searchsorted_right_static(
    sorted_1d_np: np.ndarray, x: jnp.ndarray
) -> jnp.ndarray:
    """Branchless `jnp.searchsorted(sorted_1d_np, x, side='right')`."""
    n = int(sorted_1d_np.shape[0])
    tbl = jnp.asarray(sorted_1d_np, dtype=x.dtype)
    idx = jnp.zeros(x.shape, dtype=jnp.int32)
    step = 1 << (n.bit_length() - 1)
    while step > 0:
        cand = idx + step
        in_b = cand <= n
        val = tbl[jnp.minimum(cand - 1, n - 1)]
        idx = jnp.where(in_b & (val <= x), cand, idx)
        step >>= 1
    return idx


def _horizontal_stencil_fast(
    grid: spherical_harmonic.Grid,
    lon: jnp.ndarray,
    sin_lat: jnp.ndarray,
    order: str,
    *,
    want_linear_subweights: bool = False,
):
    """Compute horizontal Lagrange stencil without `jnp.searchsorted`."""
    offsets = semi_lagrangian._stencil_offsets(order)
    lon = jnp.asarray(lon)
    sin_lat = jnp.clip(jnp.asarray(sin_lat), -1.0, 1.0)
    cos_lat = jnp.sqrt(jnp.maximum(1.0 - jnp.square(sin_lat), 1e-12))
    phi = jnp.arctan2(sin_lat, cos_lat)

    longitudes = grid.nodal_axes[0]
    lon_spacing = 2.0 * np.pi / grid.longitude_nodes
    lon_cell = jnp.floor((lon - longitudes[0]) / lon_spacing).astype(jnp.int32)
    lon_stencil = lon_cell[..., jnp.newaxis] + offsets
    lon_nodes = lon_stencil * lon_spacing + longitudes[0]
    lon_weights = semi_lagrangian._lagrange_weights(lon, lon_nodes)
    lon_index = lon_stencil % grid.longitude_nodes

    phi_extended = semi_lagrangian._latitude_halo_axis(grid)
    lat_cell = _searchsorted_right_static(phi_extended, phi) - 1
    lat_cell = jnp.clip(
        lat_cell, -offsets[0], phi_extended.size - 1 - offsets[-1]
    )
    lat_stencil = lat_cell[..., jnp.newaxis] + offsets
    lat_nodes = jnp.asarray(phi_extended, dtype=phi.dtype)[lat_stencil]
    lat_weights = semi_lagrangian._lagrange_weights(phi, lat_nodes)

    stencil = semi_lagrangian._HorizontalStencil(
        lon_index=lon_index,
        lat_index=lat_stencil,
        lon_weights=lon_weights,
        lat_weights=lat_weights,
        extended_latitude_size=phi_extended.size,
    )
    if not want_linear_subweights:
        return stencil, None, None
    cell = semi_lagrangian._linear_cell_slice(order)
    lin_lon_w = semi_lagrangian._lagrange_weights(lon, lon_nodes[..., cell])
    lin_lat_w = semi_lagrangian._lagrange_weights(phi, lat_nodes[..., cell])
    return stencil, lin_lon_w, lin_lat_w


def _vertical_stencil_fast(
    sigma: jnp.ndarray,
    sigma_nodes_np: np.ndarray,
    vertical_order: str,
):
    """Compute vertical Lagrange stencil without `jnp.searchsorted`."""
    sigma_nodes_np = np.asarray(sigma_nodes_np)
    num_levels = sigma_nodes_np.shape[0]
    sigma_nodes = jnp.asarray(sigma_nodes_np, dtype=sigma.dtype)
    sigma = jnp.clip(jnp.asarray(sigma), sigma_nodes[0], sigma_nodes[-1])
    level_cell = _searchsorted_right_static(sigma_nodes_np, sigma) - 1
    level_cell = jnp.clip(level_cell, 0, num_levels - 2)
    below = sigma_nodes[level_cell]
    above = sigma_nodes[level_cell + 1]
    fraction = (sigma - below) / (above - below)
    if vertical_order == "linear":
        level_weights = jnp.stack([1.0 - fraction, fraction], axis=-1)
        level_index = level_cell[..., jnp.newaxis] + np.arange(2, dtype=np.int32)
        bracket_offset = jnp.zeros_like(level_cell)
        return level_index, level_weights, bracket_offset, fraction
    start = jnp.clip(level_cell - 1, 0, num_levels - 4)
    level_index = start[..., jnp.newaxis] + np.arange(4, dtype=np.int32)
    cubic_weights = semi_lagrangian._lagrange_weights(
        sigma, sigma_nodes[level_index]
    )
    bracket_offset = level_cell - start
    linear_weights = (1.0 - fraction)[..., jnp.newaxis] * jax.nn.one_hot(
        bracket_offset, 4, dtype=cubic_weights.dtype
    ) + fraction[..., jnp.newaxis] * jax.nn.one_hot(
        bracket_offset + 1, 4, dtype=cubic_weights.dtype
    )
    boundary_cell = (level_cell == 0) | (level_cell == num_levels - 2)
    level_weights = jnp.where(
        boundary_cell[..., jnp.newaxis], linear_weights, cubic_weights
    )
    return level_index, level_weights, bracket_offset, fraction


def _trilinear_pack(
    fields_b: jnp.ndarray,
    grid: spherical_harmonic.Grid,
    h_stencil: semi_lagrangian._HorizontalStencil,
    lev_idx: jnp.ndarray,
    lev_w: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate 3-D trilinear interpolation on `(B, nlev_src, nlon, nlat)`."""
    ext = semi_lagrangian._extend_with_pole_halo(fields_b, grid)
    nlat_ext = ext.shape[-1]
    nlon = grid.longitude_nodes
    b_dim = fields_b.shape[0]
    flat_src = jnp.moveaxis(ext, 0, -1).reshape(-1, b_dim)
    stride_z = nlon * nlat_ext

    acc = jnp.zeros(lev_idx.shape[:-1] + (b_dim,), dtype=fields_b.dtype)
    for kz in range(2):
        base_z = lev_idx[..., kz] * stride_z
        wz = lev_w[..., kz : kz + 1]
        hz = jnp.zeros_like(acc)
        for kx in range(2):
            base_zx = base_z + h_stencil.lon_index[..., kx] * nlat_ext
            wx = h_stencil.lon_weights[..., kx : kx + 1]
            v0 = flat_src[base_zx + h_stencil.lat_index[..., 0]]
            v1 = flat_src[base_zx + h_stencil.lat_index[..., 1]]
            wy0 = h_stencil.lat_weights[..., 0:1]
            wy1 = h_stencil.lat_weights[..., 1:2]
            hz = hz + wx * (wy0 * v0 + wy1 * v1)
        acc = acc + wz * hz
    return jnp.moveaxis(acc, -1, 0)


def _bilinear_pack_2d(
    fields_b: jnp.ndarray,
    grid: spherical_harmonic.Grid,
    h_stencil: semi_lagrangian._HorizontalStencil,
) -> jnp.ndarray:
    """Evaluate 2-D bilinear interpolation across `(B, [levels,] nlon, nlat)`."""
    ext = semi_lagrangian._extend_with_pole_halo(fields_b, grid)
    nlat_ext = ext.shape[-1]
    nlon = grid.longitude_nodes
    b_dim = fields_b.shape[0]
    has_lev = fields_b.ndim == 4
    if has_lev:
        nlev = fields_b.shape[1]
        flat_src = jnp.moveaxis(ext, 0, -1).reshape(-1, b_dim)
        lev_base = (
            jnp.arange(nlev, dtype=jnp.int32)[:, None, None] * (nlon * nlat_ext)
        )
    else:
        flat_src = jnp.moveaxis(ext, 0, -1).reshape(-1, b_dim)
        lev_base = 0

    acc = jnp.zeros(
        h_stencil.lon_index.shape[:-1] + (b_dim,), dtype=fields_b.dtype
    )
    for kx in range(2):
        base_x = lev_base + h_stencil.lon_index[..., kx] * nlat_ext
        wx = h_stencil.lon_weights[..., kx : kx + 1]
        v0 = flat_src[base_x + h_stencil.lat_index[..., 0]]
        v1 = flat_src[base_x + h_stencil.lat_index[..., 1]]
        wy0 = h_stencil.lat_weights[..., 0:1]
        wy1 = h_stencil.lat_weights[..., 1:2]
        acc = acc + wx * (wy0 * v0 + wy1 * v1)
    return jnp.moveaxis(acc, -1, 0)


def fast_departure_points(
    equation,
    velocities,
    dt: float,
    initial_guess,
    vertical_nodes: semi_lagrangian.VerticalNodes,
) -> primitive_equations.PrimitiveDeparturePoints:
    """Compute 3-D and 2-D departure points without inner `@jax.jit` or `WhileOp`s."""
    coords = equation.coords
    grid = coords.horizontal
    iterations = equation.departure_iterations
    centers = np.asarray(vertical_nodes.centers)
    boundaries = np.asarray(vertical_nodes.boundaries)

    u = jnp.asarray(velocities.u)
    v = jnp.asarray(velocities.v)
    sigma_dot = jnp.asarray(velocities.sigma_dot)
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    arrival_3d = semi_lagrangian.lon_lat_to_cartesian(
        jnp.broadcast_to(lon_mesh, u.shape),
        jnp.broadcast_to(sin_lat_mesh, u.shape),
    )
    sigma_arrival = jnp.broadcast_to(
        jnp.asarray(centers, dtype=u.dtype)[:, jnp.newaxis, jnp.newaxis], u.shape
    )
    wind_3d = semi_lagrangian.cartesian_wind(u, v, lon_mesh, sin_lat_mesh)
    angular_dt = dt / grid.radius

    if initial_guess is None:
        dep_cart = arrival_3d
        dep_sigma = sigma_arrival
    else:
        dep_cart = initial_guess.full.cartesian
        dep_sigma = initial_guess.full.sigma

    for _ in range(iterations):
        midpoint = semi_lagrangian._normalize(0.5 * (arrival_3d + dep_cart))
        sigma_mid = 0.5 * (sigma_arrival + dep_sigma)
        lon_mid, sin_lat_mid = semi_lagrangian.cartesian_to_lon_sin_lat(midpoint)
        h_st, _, _ = _horizontal_stencil_fast(grid, lon_mid, sin_lat_mid, "linear")
        lev_c, lw_c, _, _ = _vertical_stencil_fast(sigma_mid, centers, "linear")
        lev_b, lw_b, _, _ = _vertical_stencil_fast(sigma_mid, boundaries, "linear")
        wind_mid = _trilinear_pack(wind_3d, grid, h_st, lev_c, lw_c)
        sdot_mid = _trilinear_pack(
            sigma_dot[jnp.newaxis], grid, h_st, lev_b, lw_b
        )[0]
        dep_cart = semi_lagrangian._normalize(arrival_3d - angular_dt * wind_mid)
        dep_sigma = jnp.clip(
            sigma_arrival - dt * sdot_mid,
            float(centers[0]),
            float(centers[-1]),
        )

    u_mean = jnp.asarray(velocities.u_mean)
    v_mean = jnp.asarray(velocities.v_mean)
    arrival_2d = semi_lagrangian.lon_lat_to_cartesian(
        jnp.broadcast_to(lon_mesh, u_mean.shape),
        jnp.broadcast_to(sin_lat_mesh, u_mean.shape),
    )
    wind_2d = semi_lagrangian.cartesian_wind(u_mean, v_mean, lon_mesh, sin_lat_mesh)
    dep_2d = (
        arrival_2d if initial_guess is None else initial_guess.horizontal.cartesian
    )
    for _ in range(iterations):
        mid_2d = semi_lagrangian._normalize(0.5 * (arrival_2d + dep_2d))
        lon_2d, slat_2d = semi_lagrangian.cartesian_to_lon_sin_lat(mid_2d)
        h_st2, _, _ = _horizontal_stencil_fast(grid, lon_2d, slat_2d, "linear")
        w_mid2 = _bilinear_pack_2d(wind_2d, grid, h_st2)
        dep_2d = semi_lagrangian._normalize(arrival_2d - angular_dt * w_mid2)

    return primitive_equations.PrimitiveDeparturePoints(
        full=semi_lagrangian.DeparturePoints(cartesian=dep_cart, sigma=dep_sigma),
        horizontal=semi_lagrangian.DeparturePoints(cartesian=dep_2d, sigma=None),
    )


def _interp_2d_single(
    field: jnp.ndarray,
    grid: spherical_harmonic.Grid,
    lon: jnp.ndarray,
    sin_lat: jnp.ndarray,
    order: str,
    monotone: bool,
) -> jnp.ndarray:
    """Interpolate a 2-D or single-layer `[1, lon, lat]` field without `WhileOp`."""
    has_lead = field.ndim == 3
    f2d = field[0] if has_lead else field
    p_lon = lon[0] if has_lead else lon
    p_slat = sin_lat[0] if has_lead else sin_lat
    h_st, _, _ = _horizontal_stencil_fast(grid, p_lon, p_slat, order)
    res = semi_lagrangian._interpolate_horizontal(
        f2d, grid, h_st, order, "quasi_monotone" if monotone else None
    )
    return res[jnp.newaxis] if has_lead else res


def _interp_3d_pack(
    fields_b: jnp.ndarray,
    grid: spherical_harmonic.Grid,
    h_st: semi_lagrangian._HorizontalStencil,
    lin_lon_w: jnp.ndarray | None,
    lin_lat_w: jnp.ndarray | None,
    lev_idx: jnp.ndarray,
    lev_w: jnp.ndarray,
    bracket_offset: jnp.ndarray,
    fraction: jnp.ndarray,
    *,
    h_order: str,
    v_order: str,
    monotone: bool,
    need_low: bool,
    ref_last_channel: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray | None]:
    """Streamed 3-D interpolation of `(B, nlev, nlon, nlat)` sharing one stencil."""
    ext = semi_lagrangian._extend_with_pole_halo(fields_b, grid)
    nlat_ext = ext.shape[-1]
    nlon = grid.longitude_nodes
    b_dim = fields_b.shape[0]
    flat_src = jnp.moveaxis(ext, 0, -1).reshape(-1, b_dim)
    stride_z = nlon * nlat_ext

    nx_s = 4 if h_order == "cubic" else 2
    nz_s = 4 if v_order == "cubic" else 2
    cell_start = 1 if h_order == "cubic" else 0

    out_shape = lev_idx.shape[:-1] + (b_dim,)
    acc_high = jnp.zeros(out_shape, dtype=fields_b.dtype)
    acc_low = jnp.zeros(out_shape, dtype=fields_b.dtype) if need_low else None
    c_min = jnp.full(out_shape, jnp.inf, dtype=fields_b.dtype) if monotone else None
    c_max = jnp.full(out_shape, -jnp.inf, dtype=fields_b.dtype) if monotone else None

    ref_vec = None
    ref_dep = None
    if monotone and ref_last_channel is not None:
        ref_1d = jnp.asarray(ref_last_channel, dtype=fields_b.dtype)
        ref_at_k = ref_1d[lev_idx]
        ref_dep = (lev_w * ref_at_k).sum(axis=-1)
        ref_mask = jnp.arange(b_dim) == (b_dim - 1)
        ref_vec = (ref_at_k, ref_mask)

    lat_w_exp = h_st.lat_weights[..., jnp.newaxis]
    if need_low:
        assert lin_lon_w is not None and lin_lat_w is not None
        lin_lat_w0 = lin_lat_w[..., 0:1]
        lin_lat_w1 = lin_lat_w[..., 1:2]

    for kz in range(nz_s):
        base_z = lev_idx[..., kz] * stride_z
        wz = lev_w[..., kz : kz + 1]
        hz_high = jnp.zeros_like(acc_high)
        hz_low = jnp.zeros_like(acc_high) if need_low else None
        kz_min = jnp.full_like(acc_high, jnp.inf) if monotone else None
        kz_max = jnp.full_like(acc_high, -jnp.inf) if monotone else None

        for kx in range(nx_s):
            base_zx = base_z + h_st.lon_index[..., kx] * nlat_ext
            idx_y = base_zx[..., jnp.newaxis] + h_st.lat_index
            vals_y = flat_src[idx_y]  # (..., ny_s, B)
            wx = h_st.lon_weights[..., kx : kx + 1]
            hz_high = hz_high + wx * (vals_y * lat_w_exp).sum(axis=-2)

            if (monotone or need_low) and (cell_start <= kx < cell_start + 2):
                v_c0 = vals_y[..., cell_start, :]
                v_c1 = vals_y[..., cell_start + 1, :]
                if monotone:
                    cur_min = jnp.minimum(v_c0, v_c1)
                    cur_max = jnp.maximum(v_c0, v_c1)
                    if ref_vec is not None:
                        r_kz = ref_vec[0][..., kz : kz + 1]
                        add_r = jnp.where(ref_vec[1], r_kz, 0.0)
                        cur_min = cur_min + add_r
                        cur_max = cur_max + add_r
                    kz_min = jnp.minimum(kz_min, cur_min)
                    kz_max = jnp.maximum(kz_max, cur_max)
                if need_low:
                    lx_idx = kx - cell_start
                    lwx = lin_lon_w[..., lx_idx : lx_idx + 1]
                    hz_low = hz_low + lwx * (lin_lat_w0 * v_c0 + lin_lat_w1 * v_c1)

        acc_high = acc_high + wz * hz_high
        if monotone:
            in_bkt = (bracket_offset == kz) | ((bracket_offset + 1) == kz)
            in_bkt_e = in_bkt[..., jnp.newaxis]
            c_min = jnp.where(in_bkt_e, jnp.minimum(c_min, kz_min), c_min)
            c_max = jnp.where(in_bkt_e, jnp.maximum(c_max, kz_max), c_max)
        if need_low:
            w_lz = jnp.where(
                bracket_offset == kz,
                1.0 - fraction,
                jnp.where((bracket_offset + 1) == kz, fraction, 0.0),
            )[..., jnp.newaxis]
            acc_low = acc_low + w_lz * hz_low

    if monotone:
        if ref_dep is not None:
            add_dep = jnp.where(ref_vec[1], ref_dep[..., jnp.newaxis], 0.0)
            acc_high = jnp.clip(acc_high + add_dep, c_min, c_max) - add_dep
        else:
            acc_high = jnp.clip(acc_high, c_min, c_max)

    high_out = jnp.moveaxis(acc_high, -1, 0)
    low_out = jnp.moveaxis(acc_low, -1, 0) if need_low else None
    return high_out, low_out


def bermejo_conde_correction_batch(
    q_high: jnp.ndarray,
    q_low: jnp.ndarray,
    target_mass: jnp.ndarray,
    cell_mass: jnp.ndarray,
    beta: float = 1.0,
    tiny_weight: float = 1.0e-30,
) -> jnp.ndarray:
    """Vectorized Bermejo-Conde local mass fixer across `(K, nlev, nlon, nlat)`."""
    cm = cell_mass[jnp.newaxis]
    excess = jnp.sum(q_high * cm, axis=(1, 2, 3)) - target_mass
    sign = jnp.where(excess >= 0.0, 1.0, -1.0)
    sign_4d = sign[:, None, None, None]
    gap = jnp.maximum(sign_4d * (q_high - q_low), 0.0)
    w = gap if beta == 1.0 else gap ** beta
    capacity = jnp.sum(w * cm, axis=(1, 2, 3))
    ok = capacity > tiny_weight
    lam = jnp.where(
        ok,
        stable_quotient(excess * sign, jnp.where(ok, capacity, 1.0)),
        0.0,
    )
    lam = jnp.clip(lam, 0.0, 1.0)[:, None, None, None]
    correction = jnp.minimum(lam * w, gap)
    return q_high - sign_4d * correction


_TRACER_PACK_SIZE = 11


def fast_semi_lagrangian_transport(
    equation,
    state,
    departure,
    *,
    active_nodal_tracers: frozenset[str] | None = None,
):
    """Shared-stencil semi-Lagrangian transport + fused Bermejo-Conde fixer."""
    from jcm.dycore.dinosaur.tracer_mass_fixer import cell_air_mass

    grid = equation.coords.horizontal
    dep, v_nodes = equation._tracer_interpolation_geometry(departure)
    centers_np = np.asarray(v_nodes.centers)

    h_order = equation.interpolation_order
    v_order = equation.vertical_interpolation_order
    do_local_fixer = bool(getattr(equation, "local_mass_fixer", False))
    fixed_names_cfg = getattr(equation, "mass_fixed_tracers", None)
    fixed_set = (
        set(equation.nodal_tracers)
        if fixed_names_cfg is None
        else set(fixed_names_cfg)
    )

    nodal_all = [n for n in equation.nodal_tracers if n in state.tracers]
    if active_nodal_tracers is not None:
        nodal_active = [n for n in nodal_all if n in active_nodal_tracers]
        nodal_passthrough = {
            n: state.tracers[n] for n in nodal_all if n not in active_nodal_tracers
        }
    else:
        nodal_active = nodal_all
        nodal_passthrough = {}

    conserved_active = (
        [n for n in nodal_active if n in fixed_set] if do_local_fixer else []
    )
    conserved_set = set(conserved_active)
    unconserved_active = [n for n in nodal_active if n not in conserved_set]

    modal_names = [
        n for n in state.tracers if n not in equation.nodal_tracers
    ]
    use_metal_cubic = (
        _sl_metal.is_available()
        and h_order == "cubic"
        and v_order == "cubic"
        and (bool(equation.monotone_tracers) or not (nodal_active or modal_names))
        and not _sl_metal.has_tracer(state, departure)
    )
    if use_metal_cubic:
        u, v = spherical_harmonic.vor_div_to_uv_nodal(
            grid, state.vorticity, state.divergence, clip=False
        )
        lon_mesh, sin_lat_mesh = grid.nodal_mesh
        wind_cart = semi_lagrangian.cartesian_wind(u, v, lon_mesh, sin_lat_mesh)
        t_var_nodal = grid.to_nodal(state.temperature_variation)
        parts = [wind_cart, t_var_nodal[jnp.newaxis]]
        if modal_names:
            parts.append(
                jnp.stack([grid.to_nodal(state.tracers[n]) for n in modal_names])
            )
        if unconserved_active:
            parts.append(jnp.stack([state.tracers[n] for n in unconserved_active]))
        q_in_all = (
            jnp.stack([state.tracers[n] for n in conserved_active])
            if conserved_active
            else None
        )
        if q_in_all is not None:
            parts.append(q_in_all)
        fields_all = jnp.concatenate(parts, axis=0)

        mono_dyn = bool(equation.monotone_dynamics)
        n_unlim = 0 if mono_dyn else 4
        n_nolow = 4 + len(modal_names) + len(unconserved_active)
        high_all, low_all = _sl_metal.interp_3d_cubic_metal(
            fields_all,
            dep.full.cartesian,
            dep.full.sigma,
            grid,
            centers_np,
            n_unlim=n_unlim,
            n_nolow=n_nolow,
            ref_temp_np=(
                np.asarray(equation.reference_temperature) if mono_dyn else None
            ),
            t_ref_channel=3 if mono_dyn else -1,
        )
        u_dep, v_dep = semi_lagrangian._finish_wind_transport(
            high_all[:3],
            dep.full,
            grid,
            rotate=True,
            planetary_rotation_rate=equation._planetary_rotation_rate,
        )
        vorticity, divergence = spherical_harmonic.uv_nodal_to_vor_div_modal(
            grid, u_dep, v_dep, clip=False
        )
        t_var_out = high_all[3]

        log_sp_nodal = grid.to_nodal(state.log_surface_pressure)
        if equation.terrain_smoothed_log_sp:
            correction = grid.to_nodal(
                primitive_equations._log_sp_terrain_correction_modal(equation)
            )
            log_sp_nodal = log_sp_nodal + correction
        dep2_lon, dep2_slat = semi_lagrangian.cartesian_to_lon_sin_lat(
            dep.horizontal.cartesian
        )
        log_sp_out = _interp_2d_single(
            log_sp_nodal, grid, dep2_lon, dep2_slat, h_order, mono_dyn
        )
        if equation.terrain_smoothed_log_sp:
            log_sp_out = log_sp_out - correction
        log_sp_modal = grid.clip_wavenumbers(grid.to_modal(log_sp_out))

        off = 4
        modal_tracers_out = {}
        for i, n in enumerate(modal_names):
            modal_tracers_out[n] = grid.to_modal(high_all[off + i])
        off += len(modal_names)

        transported = primitive_equations.State(
            vorticity=vorticity,
            divergence=divergence,
            temperature_variation=grid.to_modal(t_var_out),
            log_surface_pressure=log_sp_modal,
            tracers=modal_tracers_out,
            sim_time=state.sim_time,
        )
        transported = grid.clip_wavenumbers(transported)

        nodal_out: dict[str, jnp.ndarray] = dict(nodal_passthrough)
        for i, n in enumerate(unconserved_active):
            nodal_out[n] = high_all[off + i]
        off += len(unconserved_active)

        if conserved_active:
            assert q_in_all is not None and low_all is not None
            q_high_all = high_all[off:]
            m_in = cell_air_mass(
                equation.coords, grid.to_nodal(state.log_surface_pressure)
            )
            m_out = cell_air_mass(
                equation.coords, grid.to_nodal(transported.log_surface_pressure)
            )
            targets = jnp.sum(q_in_all * m_in[jnp.newaxis], axis=(1, 2, 3))
            q_fixed = bermejo_conde_correction_batch(
                q_high_all, low_all, targets, m_out
            )
            for i, n in enumerate(conserved_active):
                nodal_out[n] = q_fixed[i]
        return transported.replace(tracers={**transported.tracers, **nodal_out})

    need_linear_sub = bool(conserved_active)
    dep_lon, dep_slat = semi_lagrangian.cartesian_to_lon_sin_lat(
        dep.full.cartesian
    )
    h_st, lin_lon_w, lin_lat_w = _horizontal_stencil_fast(
        grid, dep_lon, dep_slat, h_order, want_linear_subweights=need_linear_sub
    )
    lev_idx, lev_w, bracket_offset, fraction = _vertical_stencil_fast(
        dep.full.sigma, centers_np, v_order
    )

    # 1. Dynamics 3-D pack: 3 Cartesian wind components + nodal T'
    u, v = spherical_harmonic.vor_div_to_uv_nodal(
        grid, state.vorticity, state.divergence, clip=False
    )
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    wind_cart = semi_lagrangian.cartesian_wind(u, v, lon_mesh, sin_lat_mesh)
    t_var_nodal = grid.to_nodal(state.temperature_variation)
    dyn_pack = jnp.concatenate(
        [wind_cart, t_var_nodal[jnp.newaxis]], axis=0
    )
    dyn_interp, _ = _interp_3d_pack(
        dyn_pack,
        grid,
        h_st,
        None,
        None,
        lev_idx,
        lev_w,
        bracket_offset,
        fraction,
        h_order=h_order,
        v_order=v_order,
        monotone=bool(equation.monotone_dynamics),
        need_low=False,
        ref_last_channel=(
            equation.reference_temperature
            if equation.monotone_dynamics
            else None
        ),
    )
    u_dep, v_dep = semi_lagrangian._finish_wind_transport(
        dyn_interp[:3],
        dep.full,
        grid,
        rotate=True,
        planetary_rotation_rate=equation._planetary_rotation_rate,
    )
    vorticity, divergence = spherical_harmonic.uv_nodal_to_vor_div_modal(
        grid, u_dep, v_dep, clip=False
    )
    t_var_out = dyn_interp[3]

    # 2. Surface pressure 2-D transport
    log_sp_nodal = grid.to_nodal(state.log_surface_pressure)
    if equation.terrain_smoothed_log_sp:
        correction = grid.to_nodal(
            primitive_equations._log_sp_terrain_correction_modal(equation)
        )
        log_sp_nodal = log_sp_nodal + correction
    dep2_lon, dep2_slat = semi_lagrangian.cartesian_to_lon_sin_lat(
        dep.horizontal.cartesian
    )
    log_sp_out = _interp_2d_single(
        log_sp_nodal,
        grid,
        dep2_lon,
        dep2_slat,
        h_order,
        bool(equation.monotone_dynamics),
    )
    if equation.terrain_smoothed_log_sp:
        log_sp_out = log_sp_out - correction
    log_sp_modal = grid.clip_wavenumbers(grid.to_modal(log_sp_out))

    # 3. Modal tracers (when nodal_humidity=False or custom modal tracers exist)
    modal_names = [
        n for n in state.tracers if n not in equation.nodal_tracers
    ]
    modal_tracers_out = {}
    if modal_names:
        m_stack = jnp.stack([grid.to_nodal(state.tracers[n]) for n in modal_names])
        m_high, _ = _interp_3d_pack(
            m_stack,
            grid,
            h_st,
            None,
            None,
            lev_idx,
            lev_w,
            bracket_offset,
            fraction,
            h_order=h_order,
            v_order=v_order,
            monotone=bool(equation.monotone_tracers),
            need_low=False,
        )
        for i, n in enumerate(modal_names):
            modal_tracers_out[n] = grid.to_modal(m_high[i])

    transported = primitive_equations.State(
        vorticity=vorticity,
        divergence=divergence,
        temperature_variation=grid.to_modal(t_var_out),
        log_surface_pressure=log_sp_modal,
        tracers=modal_tracers_out,
        sim_time=state.sim_time,
    )
    transported = grid.clip_wavenumbers(transported)

    # 4. Nodal tracers in SLC/cache-friendly packs + vectorized Bermejo-Conde
    nodal_out: dict[str, jnp.ndarray] = dict(nodal_passthrough)
    if unconserved_active:
        u_stack = jnp.stack([state.tracers[n] for n in unconserved_active])
        u_high, _ = _interp_3d_pack(
            u_stack,
            grid,
            h_st,
            None,
            None,
            lev_idx,
            lev_w,
            bracket_offset,
            fraction,
            h_order=h_order,
            v_order=v_order,
            monotone=bool(equation.monotone_tracers),
            need_low=False,
        )
        for i, n in enumerate(unconserved_active):
            nodal_out[n] = u_high[i]

    if conserved_active:
        q_in_all = jnp.stack([state.tracers[n] for n in conserved_active])
        high_parts = []
        low_parts = []
        for s0 in range(0, len(conserved_active), _TRACER_PACK_SIZE):
            s1 = min(s0 + _TRACER_PACK_SIZE, len(conserved_active))
            hp, lp = _interp_3d_pack(
                q_in_all[s0:s1],
                grid,
                h_st,
                lin_lon_w,
                lin_lat_w,
                lev_idx,
                lev_w,
                bracket_offset,
                fraction,
                h_order=h_order,
                v_order=v_order,
                monotone=bool(equation.monotone_tracers),
                need_low=True,
            )
            high_parts.append(hp)
            low_parts.append(lp)
        q_high_all = (
            jnp.concatenate(high_parts, axis=0)
            if len(high_parts) > 1
            else high_parts[0]
        )
        q_low_all = (
            jnp.concatenate(low_parts, axis=0)
            if len(low_parts) > 1
            else low_parts[0]
        )
        m_in = cell_air_mass(
            equation.coords, grid.to_nodal(state.log_surface_pressure)
        )
        m_out = cell_air_mass(
            equation.coords, grid.to_nodal(transported.log_surface_pressure)
        )
        targets = jnp.sum(q_in_all * m_in[jnp.newaxis], axis=(1, 2, 3))
        q_fixed = bermejo_conde_correction_batch(
            q_high_all, q_low_all, targets, m_out
        )
        for i, n in enumerate(conserved_active):
            nodal_out[n] = q_fixed[i]

    return transported.replace(tracers={**transported.tracers, **nodal_out})


def _prep_metal_transport(
    equation,
    modal_state,
    nodal_tracers_dict: dict[str, jnp.ndarray],
    departure,
    active_nodal_tracers: frozenset[str] | None,
):
    """Fused JAX prep before `interp_3d_cubic_metal` (runs inside `@jax.jit`)."""
    from jcm.dycore.dinosaur.tracer_mass_fixer import cell_air_mass

    grid = equation.coords.horizontal
    dep, _ = equation._tracer_interpolation_geometry(departure)
    h_order = equation.interpolation_order
    mono_dyn = bool(equation.monotone_dynamics)

    do_local_fixer = bool(getattr(equation, "local_mass_fixer", False))
    fixed_names_cfg = getattr(equation, "mass_fixed_tracers", None)
    fixed_set = (
        set(equation.nodal_tracers)
        if fixed_names_cfg is None
        else set(fixed_names_cfg)
    )
    nodal_all = [n for n in equation.nodal_tracers if n in nodal_tracers_dict]
    if active_nodal_tracers is not None:
        nodal_active = [n for n in nodal_all if n in active_nodal_tracers]
    else:
        nodal_active = nodal_all
    conserved_active = (
        [n for n in nodal_active if n in fixed_set] if do_local_fixer else []
    )
    conserved_set = set(conserved_active)
    unconserved_active = [n for n in nodal_active if n not in conserved_set]
    modal_names = list(modal_state.tracers.keys())

    u, v = spherical_harmonic.vor_div_to_uv_nodal(
        grid, modal_state.vorticity, modal_state.divergence, clip=False
    )
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    wind_cart = semi_lagrangian.cartesian_wind(u, v, lon_mesh, sin_lat_mesh)
    t_var_nodal = grid.to_nodal(modal_state.temperature_variation)
    parts = [wind_cart, t_var_nodal[jnp.newaxis]]
    if modal_names:
        parts.append(
            jnp.stack([grid.to_nodal(modal_state.tracers[n]) for n in modal_names])
        )
    if unconserved_active:
        parts.append(
            jnp.stack([nodal_tracers_dict[n] for n in unconserved_active])
        )
    if conserved_active:
        parts.append(
            jnp.stack([nodal_tracers_dict[n] for n in conserved_active])
        )
    fields_all = jnp.concatenate(parts, axis=0)

    log_sp_nodal_in = grid.to_nodal(modal_state.log_surface_pressure)
    log_sp_nodal = log_sp_nodal_in
    if equation.terrain_smoothed_log_sp:
        correction = grid.to_nodal(
            primitive_equations._log_sp_terrain_correction_modal(equation)
        )
        log_sp_nodal = log_sp_nodal + correction
    dep2_lon, dep2_slat = semi_lagrangian.cartesian_to_lon_sin_lat(
        dep.horizontal.cartesian
    )
    log_sp_out = _interp_2d_single(
        log_sp_nodal, grid, dep2_lon, dep2_slat, h_order, mono_dyn
    )
    if equation.terrain_smoothed_log_sp:
        log_sp_out = log_sp_out - correction
    log_sp_modal = grid.clip_wavenumbers(grid.to_modal(log_sp_out))

    if conserved_active:
        m_in = cell_air_mass(equation.coords, log_sp_nodal_in)
        m_out = cell_air_mass(equation.coords, grid.to_nodal(log_sp_modal))
    else:
        m_in = None
        m_out = None

    return (
        fields_all,
        dep.full.cartesian,
        dep.full.sigma,
        log_sp_modal,
        m_in,
        m_out,
    )


def _finish_metal_transport(
    equation,
    modal_state_template,
    nodal_tracers_in: dict[str, jnp.ndarray],
    dep_full_cart: jnp.ndarray,
    dep_full_sigma: jnp.ndarray,
    log_sp_modal: jnp.ndarray,
    high_all: jnp.ndarray,
    active_nodal_tracers: frozenset[str] | None,
):
    """Fused JAX post-step after `interp_3d_cubic_metal` (with MLX BC applied)."""
    grid = equation.coords.horizontal
    do_local_fixer = bool(getattr(equation, "local_mass_fixer", False))
    fixed_names_cfg = getattr(equation, "mass_fixed_tracers", None)
    fixed_set = (
        set(equation.nodal_tracers)
        if fixed_names_cfg is None
        else set(fixed_names_cfg)
    )
    nodal_all = [n for n in equation.nodal_tracers if n in nodal_tracers_in]
    if active_nodal_tracers is not None:
        nodal_active = [n for n in nodal_all if n in active_nodal_tracers]
        nodal_passthrough = {
            n: nodal_tracers_in[n]
            for n in nodal_all
            if n not in active_nodal_tracers
        }
    else:
        nodal_active = nodal_all
        nodal_passthrough = {}
    conserved_active = (
        [n for n in nodal_active if n in fixed_set] if do_local_fixer else []
    )
    conserved_set = set(conserved_active)
    unconserved_active = [n for n in nodal_active if n not in conserved_set]
    modal_names = list(modal_state_template.tracers.keys())

    dep_full = semi_lagrangian.DeparturePoints(
        cartesian=dep_full_cart, sigma=dep_full_sigma
    )
    u_dep, v_dep = semi_lagrangian._finish_wind_transport(
        high_all[:3],
        dep_full,
        grid,
        rotate=True,
        planetary_rotation_rate=equation._planetary_rotation_rate,
    )
    vorticity, divergence = spherical_harmonic.uv_nodal_to_vor_div_modal(
        grid, u_dep, v_dep, clip=False
    )
    t_var_out = high_all[3]

    off = 4
    modal_tracers_out = {}
    for i, n in enumerate(modal_names):
        modal_tracers_out[n] = grid.to_modal(high_all[off + i])
    off += len(modal_names)

    transported_modal = primitive_equations.State(
        vorticity=vorticity,
        divergence=divergence,
        temperature_variation=grid.to_modal(t_var_out),
        log_surface_pressure=log_sp_modal,
        tracers=modal_tracers_out,
        sim_time=modal_state_template.sim_time,
    )
    transported_modal = grid.clip_wavenumbers(transported_modal)

    nodal_out: dict[str, jnp.ndarray] = dict(nodal_passthrough)
    for i, n in enumerate(unconserved_active):
        nodal_out[n] = high_all[off + i]
    off += len(unconserved_active)
    for i, n in enumerate(conserved_active):
        nodal_out[n] = high_all[off + i]
    return transported_modal, nodal_out


def _departure_2d_fast(
    equation,
    velocities,
    dt: float,
    init_dep_2d: jnp.ndarray | None,
) -> jnp.ndarray:
    """Solve only the 2-D surface-pressure horizontal departure points."""
    grid = equation.coords.horizontal
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    u_mean = jnp.asarray(velocities.u_mean)
    v_mean = jnp.asarray(velocities.v_mean)
    arrival_2d = semi_lagrangian.lon_lat_to_cartesian(
        jnp.broadcast_to(lon_mesh, u_mean.shape),
        jnp.broadcast_to(sin_lat_mesh, u_mean.shape),
    )
    wind_2d = semi_lagrangian.cartesian_wind(
        u_mean, v_mean, lon_mesh, sin_lat_mesh
    )
    angular_dt = dt / grid.radius
    dep_2d = arrival_2d if init_dep_2d is None else init_dep_2d
    for _ in range(equation.departure_iterations):
        mid_2d = semi_lagrangian._normalize(0.5 * (arrival_2d + dep_2d))
        lon_2d, slat_2d = semi_lagrangian.cartesian_to_lon_sin_lat(mid_2d)
        h_st2, _, _ = _horizontal_stencil_fast(grid, lon_2d, slat_2d, "linear")
        w_mid2 = _bilinear_pack_2d(wind_2d, grid, h_st2)
        dep_2d = semi_lagrangian._normalize(arrival_2d - angular_dt * w_mid2)
    return dep_2d


def _prep_metal_transport_2d(
    equation,
    modal_state,
    nodal_tracers_dict: dict[str, jnp.ndarray],
    dep_2d_cart: jnp.ndarray,
    active_nodal_tracers: frozenset[str] | None,
):
    """Fused JAX prep before `dep_and_interp_3d_metal` (zero 3-D gathers)."""
    from jcm.dycore.dinosaur.tracer_mass_fixer import cell_air_mass

    grid = equation.coords.horizontal
    h_order = equation.interpolation_order
    mono_dyn = bool(equation.monotone_dynamics)

    do_local_fixer = bool(getattr(equation, "local_mass_fixer", False))
    fixed_names_cfg = getattr(equation, "mass_fixed_tracers", None)
    fixed_set = (
        set(equation.nodal_tracers)
        if fixed_names_cfg is None
        else set(fixed_names_cfg)
    )
    nodal_all = [n for n in equation.nodal_tracers if n in nodal_tracers_dict]
    if active_nodal_tracers is not None:
        nodal_active = [n for n in nodal_all if n in active_nodal_tracers]
    else:
        nodal_active = nodal_all
    conserved_active = (
        [n for n in nodal_active if n in fixed_set] if do_local_fixer else []
    )
    conserved_set = set(conserved_active)
    unconserved_active = [n for n in nodal_active if n not in conserved_set]
    modal_names = list(modal_state.tracers.keys())

    u, v = spherical_harmonic.vor_div_to_uv_nodal(
        grid, modal_state.vorticity, modal_state.divergence, clip=False
    )
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    wind_cart = semi_lagrangian.cartesian_wind(u, v, lon_mesh, sin_lat_mesh)
    t_var_nodal = grid.to_nodal(modal_state.temperature_variation)
    parts = [wind_cart, t_var_nodal[jnp.newaxis]]
    if modal_names:
        parts.append(
            jnp.stack([grid.to_nodal(modal_state.tracers[n]) for n in modal_names])
        )
    if unconserved_active:
        parts.append(
            jnp.stack([nodal_tracers_dict[n] for n in unconserved_active])
        )
    if conserved_active:
        parts.append(
            jnp.stack([nodal_tracers_dict[n] for n in conserved_active])
        )
    fields_all = jnp.concatenate(parts, axis=0)

    log_sp_nodal_in = grid.to_nodal(modal_state.log_surface_pressure)
    log_sp_nodal = log_sp_nodal_in
    if equation.terrain_smoothed_log_sp:
        correction = grid.to_nodal(
            primitive_equations._log_sp_terrain_correction_modal(equation)
        )
        log_sp_nodal = log_sp_nodal + correction
    dep2_lon, dep2_slat = semi_lagrangian.cartesian_to_lon_sin_lat(dep_2d_cart)
    log_sp_out = _interp_2d_single(
        log_sp_nodal, grid, dep2_lon, dep2_slat, h_order, mono_dyn
    )
    if equation.terrain_smoothed_log_sp:
        log_sp_out = log_sp_out - correction
    log_sp_modal = grid.clip_wavenumbers(grid.to_modal(log_sp_out))

    if conserved_active:
        m_in = cell_air_mass(equation.coords, log_sp_nodal_in)
        m_out = cell_air_mass(equation.coords, grid.to_nodal(log_sp_modal))
    else:
        m_in = None
        m_out = None

    return fields_all, log_sp_modal, m_in, m_out


def _prep_metal_transport_2d_dyn_only(
    equation,
    modal_state,
    dep_2d_cart: jnp.ndarray,
    *,
    need_mass: bool,
):
    """Fused JAX prep of only the dynamical/modal fields before MLX Stage 2."""
    from jcm.dycore.dinosaur.tracer_mass_fixer import cell_air_mass

    grid = equation.coords.horizontal
    h_order = equation.interpolation_order
    mono_dyn = bool(equation.monotone_dynamics)
    modal_names = list(modal_state.tracers.keys())

    u, v = spherical_harmonic.vor_div_to_uv_nodal(
        grid, modal_state.vorticity, modal_state.divergence, clip=False
    )
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    wind_cart = semi_lagrangian.cartesian_wind(u, v, lon_mesh, sin_lat_mesh)
    t_var_nodal = grid.to_nodal(modal_state.temperature_variation)
    parts = [wind_cart, t_var_nodal[jnp.newaxis]]
    if modal_names:
        parts.append(
            jnp.stack(
                [grid.to_nodal(modal_state.tracers[n]) for n in modal_names]
            )
        )
    fields_dyn = jnp.concatenate(parts, axis=0)

    log_sp_nodal_in = grid.to_nodal(modal_state.log_surface_pressure)
    log_sp_nodal = log_sp_nodal_in
    if equation.terrain_smoothed_log_sp:
        correction = grid.to_nodal(
            primitive_equations._log_sp_terrain_correction_modal(equation)
        )
        log_sp_nodal = log_sp_nodal + correction
    dep2_lon, dep2_slat = semi_lagrangian.cartesian_to_lon_sin_lat(dep_2d_cart)
    log_sp_out = _interp_2d_single(
        log_sp_nodal, grid, dep2_lon, dep2_slat, h_order, mono_dyn
    )
    if equation.terrain_smoothed_log_sp:
        log_sp_out = log_sp_out - correction
    log_sp_modal = grid.clip_wavenumbers(grid.to_modal(log_sp_out))

    if need_mass:
        m_in = cell_air_mass(equation.coords, log_sp_nodal_in)
        m_out = cell_air_mass(equation.coords, grid.to_nodal(log_sp_modal))
    else:
        m_in = None
        m_out = None

    return fields_dyn, log_sp_modal, m_in, m_out


def build_mps_concrete_step_fn(dycore):
    """Build 3-JIT + 2-Metal-pass step closure for concrete `DinosaurDycore.step`."""
    from jcm.dycore.dinosaur.dycore import _proportional_mass_scale
    from jcm.dycore.dinosaur.log_pressure_interpolation import (
        _LogPressureVerticalInterpolation,
    )

    eq = dycore._primitive
    if not (
        _sl_metal.is_available()
        and eq.interpolation_order == "cubic"
        and eq.vertical_interpolation_order == "cubic"
        and (bool(eq.monotone_tracers) or not eq.nodal_tracers)
    ):
        return None

    dt = dycore._dt
    alpha = (0.5 + dycore.off_centering) * dt
    beta = (0.5 - dycore.off_centering) * dt
    grid = eq.coords.horizontal
    lon_mesh, sin_lat_mesh = grid.nodal_mesh

    raw_v_nodes = (
        eq._reference_vertical_nodes
        if hasattr(eq, "_reference_vertical_nodes")
        else eq._vertical_nodes
    )
    raw_centers_np = np.asarray(raw_v_nodes.centers)
    raw_boundaries_np = np.asarray(raw_v_nodes.boundaries)
    use_log_p = isinstance(eq, _LogPressureVerticalInterpolation)

    _, v_nodes = eq._tracer_interpolation_geometry(
        primitive_equations.PrimitiveDeparturePoints(
            full=semi_lagrangian.DeparturePoints(
                cartesian=jnp.ones((3, 1)), sigma=jnp.ones((1,))
            ),
            horizontal=semi_lagrangian.DeparturePoints(
                cartesian=jnp.ones((3, 1)), sigma=None
            ),
        )
    )
    interp_centers_np = np.asarray(v_nodes.centers)
    mono_dyn = bool(eq.monotone_dynamics)
    ref_np = np.asarray(eq.reference_temperature) if mono_dyn else None
    t_ref_ch = 3 if mono_dyn else -1
    n_unlim = 0 if mono_dyn else 4
    dep_iters = int(eq.departure_iterations)

    coupled = frozenset(
        k for k in (eq.humidity_key, *(eq.cloud_keys or ())) if k is not None
    )
    nodal_set = frozenset(eq.nodal_tracers)
    do_lf = bool(getattr(eq, "local_mass_fixer", False))
    do_global_fixer = bool(
        dycore._nodal_tracers and dycore._sl_options.get("mass_fixer", True)
    )
    do_hum_fixer = bool(dycore.humidity_mass_fixer and not dycore.nodal_humidity)
    quad_w = jnp.asarray(dycore.coords.horizontal.quadrature_weights)
    dummy_sig = jnp.zeros((1,), dtype=jnp.float32)
    tmap = jax.tree_util.tree_map

    def _split_modal_nodal(st):
        m_tr = {k: v for k, v in st.tracers.items() if k not in nodal_set}
        n_tr = {k: v for k, v in st.tracers.items() if k in nodal_set}
        return st.replace(tracers=m_tr), n_tr

    def _nolow_count(state_tracers_keys, active_set):
        nodal_all = [n for n in eq.nodal_tracers if n in state_tracers_keys]
        nodal_act = (
            [n for n in nodal_all if n in active_set]
            if active_set is not None
            else nodal_all
        )
        fixed_cfg = getattr(eq, "mass_fixed_tracers", None)
        fixed_set = (
            set(eq.nodal_tracers) if fixed_cfg is None else set(fixed_cfg)
        )
        cons = [n for n in nodal_act if n in fixed_set] if do_lf else []
        uncons = [n for n in nodal_act if n not in set(cons)]
        modals = [n for n in state_tracers_keys if n not in eq.nodal_tracers]
        return 4 + len(modals) + len(uncons)

    @jax.jit
    def _pre_stage1(state, physics_tendency):
        x0 = dycore._apply_physics_tendency(state, physics_tendency)
        w_ref = (
            dycore._nodal_tracer_column_weight(x0) * quad_w
            if do_global_fixer
            else None
        )
        x0_for_hum = x0 if do_hum_fixer else None
        x0_m, x0_nodal = _split_modal_nodal(x0)
        coupled_nodal = {k: v for k, v in x0_nodal.items() if k in coupled}
        x0_for_n = x0_m.replace(tracers={**x0_m.tracers, **coupled_nodal})
        n0 = eq.nonadvective_terms(x0_for_n)
        n0_m, _ = _split_modal_nodal(n0)
        l0_m = eq.implicit_terms(x0_m)
        v0 = eq.nodal_velocities(x0_m)
        wind0_3d = semi_lagrangian.cartesian_wind(
            v0.u, v0.v, lon_mesh, sin_lat_mesh
        )
        dep1_2d = _departure_2d_fast(eq, v0, dt, None)
        bkt1_m = tmap(
            lambda x, lin, n: x + beta * lin + dt * n, x0_m, l0_m, n0_m
        )
        bkt2_m = tmap(lambda x, lin, n: x + beta * (lin + n), x0_m, l0_m, n0_m)
        prep1 = _prep_metal_transport_2d(
            eq, bkt1_m, coupled_nodal, dep1_2d, coupled
        )
        return (
            x0_for_hum,
            w_ref,
            x0_nodal,
            v0,
            wind0_3d,
            dep1_2d,
            bkt1_m,
            bkt2_m,
            prep1,
        )

    @jax.jit
    def _mid_stage(
        x0_nodal, v0, dep1_2d, bkt1_m, bkt2_m, dep1_cart, lps1, high1
    ):
        coupled_nodal = {k: v for k, v in x0_nodal.items() if k in coupled}
        tr1_m, tr1_nodal = _finish_metal_transport(
            eq, bkt1_m, coupled_nodal, dep1_cart, dummy_sig, lps1, high1, coupled
        )
        x_star_m = eq.implicit_inverse(tr1_m, alpha)
        v_star = eq.nodal_velocities(x_star_m)
        v_mid = tmap(lambda a, b: 0.5 * (a + b), v0, v_star)
        wind_mid_3d = semi_lagrangian.cartesian_wind(
            v_mid.u, v_mid.v, lon_mesh, sin_lat_mesh
        )
        dep2_2d = _departure_2d_fast(eq, v_mid, dt, dep1_2d)
        x_star_for_n = x_star_m.replace(
            tracers={**x_star_m.tracers, **tr1_nodal}
        )
        n_star_m, _ = _split_modal_nodal(eq.nonadvective_terms(x_star_for_n))
        prep2 = _prep_metal_transport_2d(eq, bkt2_m, x0_nodal, dep2_2d, None)
        return n_star_m, wind_mid_3d, v_mid.sigma_dot, prep2

    @partial(jax.jit, static_argnames=("need_w_new",))
    def _post_stage2_dyn(
        state_in_m,
        bkt2_m,
        n_star_m,
        dep2_cart,
        lps2,
        high2_dyn,
        need_w_new: bool,
    ):
        dep_full = semi_lagrangian.DeparturePoints(
            cartesian=dep2_cart, sigma=dummy_sig
        )
        u_dep, v_dep = semi_lagrangian._finish_wind_transport(
            high2_dyn[:3],
            dep_full,
            grid,
            rotate=True,
            planetary_rotation_rate=eq._planetary_rotation_rate,
        )
        vorticity, divergence = spherical_harmonic.uv_nodal_to_vor_div_modal(
            grid, u_dep, v_dep, clip=False
        )
        t_var_out = high2_dyn[3]

        modal_names = list(bkt2_m.tracers.keys())
        off = 4
        modal_tracers_out = {}
        for i, n in enumerate(modal_names):
            modal_tracers_out[n] = grid.to_modal(high2_dyn[off + i])

        tr2_m = primitive_equations.State(
            vorticity=vorticity,
            divergence=divergence,
            temperature_variation=grid.to_modal(t_var_out),
            log_surface_pressure=lps2,
            tracers=modal_tracers_out,
            sim_time=bkt2_m.sim_time,
        )
        tr2_m = grid.clip_wavenumbers(tr2_m)
        combined_m = tmap(lambda t, n: t + alpha * n, tr2_m, n_star_m)
        next_m = eq.implicit_inverse(combined_m, alpha)
        for f in dycore._filters:
            next_m = f(state_in_m, next_m)
        w_new = (
            (dycore._nodal_tracer_column_weight(next_m) * quad_w)
            if need_w_new
            else None
        )
        return next_m, w_new

    @jax.jit
    def _post_stage2(
        state_in_m,
        x0_for_hum,
        w_ref,
        x0_nodal,
        bkt2_m,
        n_star_m,
        glob_targets,
        dep2_cart,
        lps2,
        high2,
    ):
        dep_full = semi_lagrangian.DeparturePoints(
            cartesian=dep2_cart, sigma=dummy_sig
        )
        u_dep, v_dep = semi_lagrangian._finish_wind_transport(
            high2[:3],
            dep_full,
            grid,
            rotate=True,
            planetary_rotation_rate=eq._planetary_rotation_rate,
        )
        vorticity, divergence = spherical_harmonic.uv_nodal_to_vor_div_modal(
            grid, u_dep, v_dep, clip=False
        )
        t_var_out = high2[3]

        modal_names = list(bkt2_m.tracers.keys())
        off = 4
        modal_tracers_out = {}
        for i, n in enumerate(modal_names):
            modal_tracers_out[n] = grid.to_modal(high2[off + i])
        off += len(modal_names)

        tr2_m = primitive_equations.State(
            vorticity=vorticity,
            divergence=divergence,
            temperature_variation=grid.to_modal(t_var_out),
            log_surface_pressure=lps2,
            tracers=modal_tracers_out,
            sim_time=bkt2_m.sim_time,
        )
        tr2_m = grid.clip_wavenumbers(tr2_m)
        combined_m = tmap(lambda t, n: t + alpha * n, tr2_m, n_star_m)
        next_m = eq.implicit_inverse(combined_m, alpha)
        for f in dycore._filters:
            next_m = f(state_in_m, next_m)

        fixed_cfg = getattr(eq, "mass_fixed_tracers", None)
        fixed_set = (
            set(eq.nodal_tracers) if fixed_cfg is None else set(fixed_cfg)
        )
        nodal_all = [n for n in eq.nodal_tracers if n in x0_nodal]
        conserved_active = (
            [n for n in nodal_all if n in fixed_set] if do_lf else []
        )
        conserved_set = set(conserved_active)
        unconserved_active = [n for n in nodal_all if n not in conserved_set]

        nodal_out: dict[str, jnp.ndarray] = {}
        for i, n in enumerate(unconserved_active):
            nodal_out[n] = high2[off + i]
        off += len(unconserved_active)

        if do_global_fixer and do_lf and conserved_active:
            w_new = dycore._nodal_tracer_column_weight(next_m) * quad_w
            q_new_s = high2[off:]
            currents = jnp.sum(q_new_s * w_new[jnp.newaxis], axis=(1, 2, 3))
            scales = _proportional_mass_scale(
                glob_targets, currents, q_new_s.dtype
            )
            q_scaled = q_new_s * scales[:, None, None, None]
            for i, n in enumerate(conserved_active):
                nodal_out[n] = q_scaled[i]
            state_next = next_m.replace(
                tracers={**next_m.tracers, **nodal_out}
            )
        else:
            for i, n in enumerate(conserved_active):
                nodal_out[n] = high2[off + i]
            state_next = next_m.replace(
                tracers={**next_m.tracers, **nodal_out}
            )
            if do_global_fixer:
                x0_tmp = state_in_m.replace(
                    log_surface_pressure=lps2, tracers=x0_nodal
                )
                w_new = dycore._nodal_tracer_column_weight(state_next) * quad_w
                names_fix = [
                    n for n in dycore.mass_fixed_tracers if n in state_next.tracers
                ]
                if names_fix:
                    q_ref_s = jnp.stack([x0_tmp.tracers[n] for n in names_fix])
                    q_new_s = jnp.stack([state_next.tracers[n] for n in names_fix])
                    targets = jnp.sum(
                        q_ref_s * w_ref[jnp.newaxis], axis=(1, 2, 3)
                    )
                    currents = jnp.sum(
                        q_new_s * w_new[jnp.newaxis], axis=(1, 2, 3)
                    )
                    scales = _proportional_mass_scale(
                        targets, currents, q_new_s.dtype
                    )
                    q_scaled = q_new_s * scales[:, None, None, None]
                    state_next = state_next.replace(
                        tracers={
                            **state_next.tracers,
                            **{n: q_scaled[i] for i, n in enumerate(names_fix)},
                        }
                    )

        if do_hum_fixer:
            state_next = dycore._fix_humidity_mass(x0_for_hum, state_next)
        return state_next

    def _run_step(state, physics_tendency):
        t_keys = tuple(state.tracers.keys())
        n_nl1 = _nolow_count(
            tuple(k for k in t_keys if (k not in nodal_set) or (k in coupled)),
            coupled,
        )
        n_nl2 = _nolow_count(t_keys, None)

        (
            x0_for_hum,
            w_ref,
            x0_nodal,
            v0,
            wind0_3d,
            dep1_2d,
            bkt1_m,
            bkt2_m,
            prep1,
        ) = _pre_stage1(state, physics_tendency)
        f1, lps1, min1, mout1 = prep1
        high1, dc1, dc1_mx, ds1_mx, _ = _sl_metal.dep_and_interp_3d_metal(
            f1,
            wind0_3d,
            v0.sigma_dot,
            grid,
            dt=dt,
            iterations=dep_iters,
            raw_centers_np=raw_centers_np,
            raw_boundaries_np=raw_boundaries_np,
            interp_centers_np=interp_centers_np,
            use_log_p=use_log_p,
            n_unlim=n_unlim,
            n_nolow=n_nl1,
            ref_temp_np=ref_np,
            t_ref_channel=t_ref_ch,
            m_in_jax=min1,
            m_out_jax=mout1,
            want_raw_dep_mx=True,
        )

        n_star_m, wind_mid_3d, sdot_mid, prep2 = _mid_stage(
            x0_nodal, v0, dep1_2d, bkt1_m, bkt2_m, dc1, lps1, high1
        )
        f2, lps2, min2, mout2 = prep2
        state_in_m, _ = _split_modal_nodal(state)
        use_mlx_glob = bool(
            do_global_fixer
            and do_lf
            and not do_hum_fixer
            and len(x0_nodal) > 0
        )
        if use_mlx_glob:
            n_dyn = 4 + len(bkt2_m.tracers)
            (
                high2_dyn,
                dc2,
                combined_mx,
                _,
                glob_tar_mx,
            ) = _sl_metal.dep_and_interp_3d_metal(
                f2,
                wind_mid_3d,
                sdot_mid,
                grid,
                dt=dt,
                iterations=dep_iters,
                raw_centers_np=raw_centers_np,
                raw_boundaries_np=raw_boundaries_np,
                interp_centers_np=interp_centers_np,
                use_log_p=use_log_p,
                n_unlim=n_unlim,
                n_nolow=n_nl2,
                ref_temp_np=ref_np,
                t_ref_channel=t_ref_ch,
                m_in_jax=min2,
                m_out_jax=mout2,
                w_ref_jax=w_ref,
                init_dep_cart_mx=dc1_mx,
                init_dep_sig_mx=ds1_mx,
                want_raw_dep_mx=False,
                return_combined_mx=True,
            )
            del f2
            # Trim high2_dyn inside MLX before _post_stage2_dyn only needs [:n_dyn]
            next_m, w_new = _post_stage2_dyn(
                state_in_m, bkt2_m, n_star_m, dc2, lps2, high2_dyn[:n_dyn], True
            )
            nodal_fixed_mx = _sl_metal.apply_global_mass_fixer_mlx(
                combined_mx,
                glob_tar_mx,
                w_new,
                n_dyn=n_dyn,
                n_nolow=n_nl2,
            )
            del combined_mx
            import mlx.core as mx

            mx.eval(nodal_fixed_mx)
            mps_dev = jax.devices("mps")[0]
            nodal_fixed_j = jax.device_put(
                np.array(nodal_fixed_mx, copy=False), mps_dev
            )
            fixed_cfg = getattr(eq, "mass_fixed_tracers", None)
            fixed_set = (
                set(eq.nodal_tracers) if fixed_cfg is None else set(fixed_cfg)
            )
            nodal_all = [n for n in eq.nodal_tracers if n in x0_nodal]
            conserved_active = [n for n in nodal_all if n in fixed_set]
            conserved_set = set(conserved_active)
            unconserved_active = [
                n for n in nodal_all if n not in conserved_set
            ]
            s2_names = unconserved_active + conserved_active
            nodal_out = {n: nodal_fixed_j[i] for i, n in enumerate(s2_names)}
            return next_m.replace(tracers={**next_m.tracers, **nodal_out})

        high2, dc2, _, _, glob_targets = _sl_metal.dep_and_interp_3d_metal(
            f2,
            wind_mid_3d,
            sdot_mid,
            grid,
            dt=dt,
            iterations=dep_iters,
            raw_centers_np=raw_centers_np,
            raw_boundaries_np=raw_boundaries_np,
            interp_centers_np=interp_centers_np,
            use_log_p=use_log_p,
            n_unlim=n_unlim,
            n_nolow=n_nl2,
            ref_temp_np=ref_np,
            t_ref_channel=t_ref_ch,
            m_in_jax=min2,
            m_out_jax=mout2,
            w_ref_jax=w_ref if (do_global_fixer and do_lf) else None,
            init_dep_cart_mx=dc1_mx,
            init_dep_sig_mx=ds1_mx,
            want_raw_dep_mx=False,
        )
        del f2
        x0_nodal_post = (
            {k: None for k in x0_nodal}
            if (do_global_fixer and do_lf) or not do_global_fixer
            else x0_nodal
        )

        return _post_stage2(
            state_in_m,
            x0_for_hum,
            None if (do_global_fixer and do_lf) else w_ref,
            x0_nodal_post,
            bkt2_m,
            n_star_m,
            glob_targets,
            dc2,
            lps2,
            high2,
        )

    return _run_step


def build_mps_mlx_step_bundle(dycore, tracer_keys: tuple[str, ...]):
    """Build MLX-resident nodal-tracer dycore step bundle for ``run_from_state_mps``."""
    from dinosaur.scales import units
    from jcm.dycore.dinosaur.log_pressure_interpolation import (
        _LogPressureVerticalInterpolation,
    )
    from jcm.filters import MassConservingPositivity

    eq = dycore._primitive
    has_mcp = isinstance(dycore.tracer_filter, MassConservingPositivity)
    if not (
        _sl_metal.is_available()
        and eq.interpolation_order == "cubic"
        and eq.vertical_interpolation_order == "cubic"
        and bool(eq.monotone_tracers)
        and dycore.nodal_humidity
        and (dycore.tracer_filter is None or has_mcp)
    ):
        return None

    canon_names = ("specific_humidity",) + tuple(tracer_keys)
    nodal_set = frozenset(eq.nodal_tracers)
    if set(canon_names) != set(nodal_set):
        return None

    do_lf = bool(getattr(eq, "local_mass_fixer", False))
    do_global_fixer = bool(
        dycore._nodal_tracers and dycore._sl_options.get("mass_fixer", True)
    )
    if do_global_fixer and not do_lf:
        return None

    specs = dycore._physics_specs
    nd_dim = float(specs.nondimensionalize(1.0 * units.dimensionless))
    dim_dim = float(specs.dimensionalize(1.0, units.dimensionless).m)
    nd_rate = float(
        specs.nondimensionalize(1.0 * units.dimensionless / units.second)
    )
    dt = float(dycore._dt)
    if (
        abs(nd_dim - 1.0) > 1e-12
        or abs(dim_dim - 1.0) > 1e-12
        or abs(dt * nd_rate - dycore.dt_seconds) > 1e-9
        or abs(dt - dycore.dt_seconds) > 1e-9
    ):
        return None

    alpha = (0.5 + dycore.off_centering) * dt
    beta = (0.5 - dycore.off_centering) * dt
    grid = eq.coords.horizontal
    lon_mesh, sin_lat_mesh = grid.nodal_mesh

    raw_v_nodes = (
        eq._reference_vertical_nodes
        if hasattr(eq, "_reference_vertical_nodes")
        else eq._vertical_nodes
    )
    raw_centers_np = np.asarray(raw_v_nodes.centers)
    raw_boundaries_np = np.asarray(raw_v_nodes.boundaries)
    use_log_p = isinstance(eq, _LogPressureVerticalInterpolation)

    _, v_nodes = eq._tracer_interpolation_geometry(
        primitive_equations.PrimitiveDeparturePoints(
            full=semi_lagrangian.DeparturePoints(
                cartesian=jnp.ones((3, 1)), sigma=jnp.ones((1,))
            ),
            horizontal=semi_lagrangian.DeparturePoints(
                cartesian=jnp.ones((3, 1)), sigma=None
            ),
        )
    )
    interp_centers_np = np.asarray(v_nodes.centers)
    mono_dyn = bool(eq.monotone_dynamics)
    ref_np = np.asarray(eq.reference_temperature) if mono_dyn else None
    t_ref_ch = 3 if mono_dyn else -1
    n_unlim = 0 if mono_dyn else 4
    dep_iters = int(eq.departure_iterations)

    coupled = frozenset(
        k for k in (eq.humidity_key, *(eq.cloud_keys or ())) if k is not None
    )
    coupled_names = tuple(n for n in canon_names if n in coupled)
    quad_w = jnp.asarray(dycore.coords.horizontal.quadrature_weights)
    tmap = jax.tree_util.tree_map

    fixed_cfg = getattr(eq, "mass_fixed_tracers", None)
    fixed_set = set(eq.nodal_tracers) if fixed_cfg is None else set(fixed_cfg)
    nodal_all = [n for n in eq.nodal_tracers if n in nodal_set]
    conserved_active = [n for n in nodal_all if n in fixed_set] if do_lf else []
    conserved_set = set(conserved_active)
    unconserved_active = [n for n in nodal_all if n not in conserved_set]
    stage2_names = tuple(unconserved_active + conserved_active)
    s2_map = {n: i for i, n in enumerate(stage2_names)}
    canon_to_stage2_perm = tuple(s2_map[n] for n in canon_names)

    n_nl1_list_uncons = [
        n
        for n in nodal_all
        if (n in coupled) and not (do_lf and (n in fixed_set))
    ]
    n_nl1 = 4 + len(n_nl1_list_uncons)
    n_nl2 = 4 + len(unconserved_active)
    need_stage2_mass = bool(conserved_active)
    need_w_new = bool(do_global_fixer and conserved_active)
    rot_rate_val = eq._planetary_rotation_rate

    use_fast_hybrid = (
        isinstance(eq, primitive_equations.PrimitiveEquationsHybrid)
        and grid.spmd_mesh is None
    )
    use_2d_mass = bool(use_fast_hybrid and need_stage2_mass)
    mass_meta_mx = (
        _sl_metal.build_mass_meta_mlx(dycore.coords) if use_2d_mass else None
    )
    if use_fast_hybrid:
        sht_fwd = grid.spherical_harmonics.transform
        sht_inv = grid.spherical_harmonics.inverse_transform
        nlev_h = eq.nondim_levels.layers
        levels_h = eq.nondim_levels
        tril_inc = jnp.tril(jnp.ones((nlev_h, nlev_h), dtype=jnp.float32))
        triu_exc = jnp.triu(jnp.ones((nlev_h, nlev_h), dtype=jnp.float32), k=1)
        a_bnd = jnp.asarray(levels_h.a_boundaries, dtype=jnp.float32)[
            :, None, None
        ]
        b_bnd = jnp.asarray(levels_h.b_boundaries, dtype=jnp.float32)[
            :, None, None
        ]
        da_lvl = jnp.asarray(levels_h.pressure_thickness, dtype=jnp.float32)[
            :, None, None
        ]
        db_lvl = jnp.asarray(levels_h.sigma_thickness, dtype=jnp.float32)[
            :, None, None
        ]
        db_1d = jnp.asarray(levels_h.sigma_thickness, dtype=jnp.float32)
        delta_nodes = jnp.asarray(
            np.diff(eq._reference_vertical_nodes.centers), dtype=jnp.float32
        )[:, None, None]
        sec2_lat = jnp.asarray(
            eq.nondim_coords.horizontal.sec2_lat, dtype=jnp.float32
        )
        inv_cos_lat = jnp.asarray(1.0 / grid.cos_lat, dtype=jnp.float32)
        coriolis_p = (
            jnp.asarray(eq.coriolis_parameter, dtype=jnp.float32)
            if eq.coriolis_mode == "explicit"
            else None
        )
        t_ref_3d = jnp.asarray(eq.T_ref, dtype=jnp.float32)
        non_uniform_t_ref = np.unique(np.asarray(eq.T_ref).ravel()).size > 1
        r_dry = np.float32(eq.physics_specs.R)
        kappa_h = np.float32(eq.physics_specs.kappa)
        inv_ps_ref = np.float32(1.0 / float(eq.p_s_ref))
        rv_m1 = np.float32(eq.physics_specs.R_vapor / eq.physics_specs.R - 1.0)
        cpv_m1 = np.float32(
            eq.physics_specs.Cp_vapor / eq.physics_specs.Cp - 1.0
        )
        orog_tend_m = jnp.asarray(eq.orography_tendency(), dtype=jnp.float32)
        pgf_ref_lin = jnp.asarray(
            primitive_equations._get_pgf_lps_coefficient_numpy(
                eq.reference_temperature,
                eq.p_s_ref,
                levels_h,
                eq.physics_specs.R,
            ),
            dtype=jnp.float32,
        )[:, None, None]
        geo_w_lin = jnp.asarray(
            primitive_equations.get_geopotential_weights_hybrid(
                levels_h, eq.physics_specs.R, p_s_ref=eq.p_s_ref
            ),
            dtype=jnp.float32,
        )
        has_terr_smooth = bool(eq.terrain_smoothed_log_sp)
        if has_terr_smooth:
            terr_corr_m = primitive_equations._log_sp_terrain_correction_modal(
                eq
            )
            nodal_terr_corr = jnp.asarray(
                grid.to_nodal(terr_corr_m), dtype=jnp.float32
            )
            tg_u_m, tg_v_m = grid.cos_lat_grad(terr_corr_m, clip=False)
            tg_nodal = sht_inv(
                jnp.stack(
                    [
                        jnp.squeeze(tg_u_m) if tg_u_m.ndim == 3 else tg_u_m,
                        jnp.squeeze(tg_v_m) if tg_v_m.ndim == 3 else tg_v_m,
                    ],
                    axis=0,
                )
            )
            terr_grad_u_n = tg_nodal[0:1]
            terr_grad_v_n = tg_nodal[1:2]
        else:
            nodal_terr_corr = None
            terr_grad_u_n = None
            terr_grad_v_n = None

        inv_alpha_f32 = jnp.asarray(
            np.linalg.inv(
                primitive_equations._get_implicit_term_matrix_hybrid(
                    alpha,
                    eq.nondim_coords,
                    eq.reference_temperature,
                    eq.physics_specs.kappa,
                    eq.physics_specs.R,
                    eq.p_s_ref,
                )
            ),
            dtype=jnp.float32,
        )
        hum_key = eq.humidity_key
        cld_keys_h = tuple(
            k for k in (eq.cloud_keys or ()) if k in coupled_names
        )
        has_q_h = hum_key is not None and hum_key in coupled_names
        has_qc_h = len(cld_keys_h) > 0

        def _fast_implicit_inv(st_m):
            vec_m = jnp.concatenate(
                [
                    st_m.divergence,
                    st_m.temperature_variation,
                    st_m.log_surface_pressure,
                ],
                axis=0,
            )
            inv_out = jnp.einsum("lgh,hml->gml", inv_alpha_f32, vec_m)
            return primitive_equations.State(
                st_m.vorticity,
                inv_out[:nlev_h],
                inv_out[nlev_h : 2 * nlev_h],
                inv_out[2 * nlev_h :],
                tracers={},
                sim_time=st_m.sim_time,
            )

        def _fast_nonadv_and_vel(st_m, q_m, qcond_m):
            u_cos_m, v_cos_m = spherical_harmonic.get_cos_lat_vector(
                st_m.vorticity, st_m.divergence, grid, clip=False
            )
            grad_lps_u_m, grad_lps_v_m = grid.cos_lat_grad(
                st_m.log_surface_pressure, clip=False
            )
            m3_list = [
                st_m.divergence,
                st_m.temperature_variation,
                u_cos_m,
                v_cos_m,
            ]
            if has_q_h:
                m3_list.append(q_m)
            if has_qc_h:
                m3_list.append(qcond_m)
            n_3d_blocks = len(m3_list)
            n_3d_layers = n_3d_blocks * nlev_h
            n_all = sht_inv(
                jnp.concatenate(
                    [*m3_list, st_m.log_surface_pressure, grad_lps_u_m, grad_lps_v_m],
                    axis=0,
                )
            )
            n3 = n_all[:n_3d_layers].reshape(
                n_3d_blocks, nlev_h, n_all.shape[1], n_all.shape[2]
            )
            n2 = n_all[n_3d_layers:]
            div_n, t_var_n, u_cos_n, v_cos_n = n3[0], n3[1], n3[2], n3[3]
            pos_c = 4
            q_n = n3[pos_c] if has_q_h else None
            pos_c += int(has_q_h)
            qcond_n = n3[pos_c] if has_qc_h else None

            sp_n = jnp.exp(n2[0:1])
            grad_lps_u_n = n2[1:2]
            grad_lps_v_n = n2[2:3]

            p_half = a_bnd + b_bnd * sp_n
            dp = p_half[1:] - p_half[:-1]
            p_lo = jnp.maximum(p_half[:-1], 1e-6 * sp_n)
            p_hi = jnp.maximum(p_half[1:], 1e-6 * sp_n)
            log_p_rat = jnp.log(p_hi / p_lo)
            alpha_k = 1.0 - (p_half[:-1] / dp) * log_p_rat

            udg = (u_cos_n * grad_lps_u_n + v_cos_n * grad_lps_v_n) * sec2_lat
            d_k = dp * div_n + db_lvl * sp_n * udg
            sum_d = jnp.sum(d_k, axis=0, keepdims=True)
            cum_d = jnp.einsum("ij,jxy->ixy", tril_inc, d_k)
            mass_flux_full = (
                -jnp.pad(cum_d, ((1, 0), (0, 0), (0, 0))) + b_bnd * sum_d
            )

            u_vel = u_cos_n * inv_cos_lat
            v_vel = v_cos_n * inv_cos_lat
            p_centers = 0.5 * (p_half[1:] + p_half[:-1])
            interior_rate = (
                mass_flux_full[1:-1]
                * delta_nodes
                / (p_centers[1:] - p_centers[:-1])
            )
            sigma_dot = jnp.pad(interior_rate, ((1, 1), (0, 0), (0, 0)))
            u_mean = jnp.einsum("h,hml->ml", db_1d, u_vel)[jnp.newaxis, ...]
            v_mean = jnp.einsum("h,hml->ml", db_1d, v_vel)[jnp.newaxis, ...]
            vel = primitive_equations.NodalVelocities(
                u=u_vel,
                v=v_vel,
                sigma_dot=sigma_dot,
                u_mean=u_mean,
                v_mean=v_mean,
            )

            if coriolis_p is not None:
                nodal_vor_u = -v_cos_n * coriolis_p * sec2_lat
                nodal_vor_v = u_cos_n * coriolis_p * sec2_lat
            else:
                nodal_vor_u = 0.0
                nodal_vor_v = 0.0

            full_t = t_ref_3d + t_var_n
            tv_adj = 1.0
            if has_q_h:
                tv_adj = tv_adj + rv_m1 * q_n
            if has_qc_h:
                tv_adj = tv_adj - qcond_n
            dp_safe = jnp.maximum(dp, 1e-6 * sp_n)
            vert_w_psg = log_p_rat * b_bnd[:-1] + alpha_k * db_lvl
            pgf_coeff = (
                (r_dry * full_t / dp_safe) * vert_w_psg * sp_n * tv_adj
                - pgf_ref_lin
            )
            comb_u_n = nodal_vor_u + pgf_coeff * grad_lps_u_n * sec2_lat
            comb_v_n = nodal_vor_v + pgf_coeff * grad_lps_v_n * sec2_lat

            tv_full = full_t * tv_adj
            wt_tv = tv_full * log_p_rat
            geo_diff_full_n = r_dry * (
                jnp.einsum("ij,jxy->ixy", triu_exc, wt_tv) + alpha_k * tv_full
            )

            dT_ref_n = (
                eq._vertical_tendency(
                    mass_flux_full, t_ref_3d, pressure_thickness=dp
                )
                if non_uniform_t_ref
                else 0.0
            )
            v_dot_grad_ln_p = udg * sp_n * vert_w_psg / dp
            omega_over_p = (
                v_dot_grad_ln_p
                - (log_p_rat * (cum_d - d_k) + alpha_k * d_k) / dp
            )
            t_moist = (
                full_t * ((1.0 + rv_m1 * q_n) / (1.0 + cpv_m1 * q_n))
                if has_q_h
                else full_t
            )
            dT_dt_n = dT_ref_n + kappa_h * t_moist * omega_over_p

            log_sp_res_n = -jnp.sum(
                div_n * da_lvl * (1.0 / sp_n - inv_ps_ref), axis=0
            )
            if has_terr_smooth:
                u_dot_terr = (
                    u_cos_n * terr_grad_u_n + v_cos_n * terr_grad_v_n
                ) * sec2_lat
                terr_mean_n = jnp.einsum("h,hml->ml", db_1d, u_dot_terr)
                lps_rhs_n = (log_sp_res_n + terr_mean_n)[jnp.newaxis, ...]
            else:
                lps_rhs_n = log_sp_res_n[jnp.newaxis, ...]

            m_all_fwd = sht_fwd(
                jnp.concatenate(
                    [comb_u_n, comb_v_n, dT_dt_n, geo_diff_full_n, lps_rhs_n],
                    axis=0,
                )
            )
            m_out3 = m_all_fwd[: 4 * nlev_h].reshape(
                4, nlev_h, m_all_fwd.shape[1], m_all_fwd.shape[2]
            )
            lps_dot = m_all_fwd[4 * nlev_h :]
            vor_dot = -grid.curl_cos_lat((m_out3[0], m_out3[1]), clip=False)
            div_dot = -grid.div_cos_lat((m_out3[0], m_out3[1]), clip=False)
            geo_lin_m = jnp.einsum(
                "gh,hml->gml", geo_w_lin, st_m.temperature_variation
            )
            geo_res_m = -grid.laplacian(m_out3[3] - geo_lin_m)
            t_var_dot = m_out3[2] + eq._implicit_temperature_complement(st_m)
            n_m = grid.clip_wavenumbers(
                primitive_equations.State(
                    vorticity=vor_dot,
                    divergence=div_dot + orog_tend_m + geo_res_m,
                    temperature_variation=t_var_dot,
                    log_surface_pressure=lps_dot,
                    tracers={},
                    sim_time=None if st_m.sim_time is None else 1.0,
                )
            )
            return n_m, vel, dp, t_var_n, sp_n[0]

        def _fast_prep_transport(bkt_m, nodal_dict, dep2d, active_set, dyn_only: bool):
            from jcm.dycore.dinosaur.tracer_mass_fixer import cell_air_mass

            u_cos_b, v_cos_b = spherical_harmonic.get_cos_lat_vector(
                bkt_m.vorticity, bkt_m.divergence, grid, clip=False
            )
            n_b_all = sht_inv(
                jnp.concatenate(
                    [
                        u_cos_b,
                        v_cos_b,
                        bkt_m.temperature_variation,
                        bkt_m.log_surface_pressure,
                    ],
                    axis=0,
                )
            )
            n3_b = n_b_all[: 3 * nlev_h].reshape(
                3, nlev_h, n_b_all.shape[1], n_b_all.shape[2]
            )
            lps_in_n = n_b_all[3 * nlev_h :]
            u_b = n3_b[0] * inv_cos_lat
            v_b = n3_b[1] * inv_cos_lat
            wind_cart = semi_lagrangian.cartesian_wind(
                u_b, v_b, lon_mesh, sin_lat_mesh
            )
            parts = [wind_cart, n3_b[2:3]]
            if not dyn_only:
                n_act = [n for n in nodal_all if n in active_set]
                cons_a = [n for n in n_act if n in fixed_set] if do_lf else []
                uncons_a = [n for n in n_act if n not in set(cons_a)]
                if uncons_a:
                    parts.append(jnp.stack([nodal_dict[n] for n in uncons_a]))
                if cons_a:
                    parts.append(jnp.stack([nodal_dict[n] for n in cons_a]))
                want_m = bool(cons_a)
            else:
                want_m = need_stage2_mass
            fields_out = jnp.concatenate(parts, axis=0)

            lps_tr = (
                (lps_in_n + nodal_terr_corr) if has_terr_smooth else lps_in_n
            )
            dep2_lon, dep2_slat = semi_lagrangian.cartesian_to_lon_sin_lat(
                dep2d
            )
            lps_out = _interp_2d_single(
                lps_tr,
                grid,
                dep2_lon,
                dep2_slat,
                eq.interpolation_order,
                mono_dyn,
            )
            if has_terr_smooth:
                lps_out = lps_out - nodal_terr_corr
            lps_modal = grid.clip_wavenumbers(sht_fwd(lps_out))
            if want_m:
                if use_2d_mass:
                    m_in = jnp.exp(lps_in_n[0])
                    m_out = jnp.exp(sht_inv(lps_modal)[0])
                else:
                    m_in = cell_air_mass(eq.coords, lps_in_n)
                    m_out = cell_air_mass(eq.coords, sht_inv(lps_modal))
            else:
                m_in = None
                m_out = None
            return fields_out, lps_modal, m_in, m_out

    @partial(jax.jit, static_argnames=("want_post_temp",))
    def pre_stage1_fn(
        state_m,
        u_tend,
        v_tend,
        t_tend,
        coupled_x0_tup: tuple[jax.Array, ...],
        want_post_temp: bool,
    ):
        coupled_nodal = {
            nm: coupled_x0_tup[i] for i, nm in enumerate(coupled_names)
        }
        if use_fast_hybrid:
            fwd_list = [u_tend * inv_cos_lat, v_tend * inv_cos_lat, t_tend]
            if has_q_h:
                fwd_list.append(coupled_nodal[hum_key])
            if has_qc_h:
                qc_sum = coupled_nodal[cld_keys_h[0]]
                for ck in cld_keys_h[1:]:
                    qc_sum = qc_sum + coupled_nodal[ck]
                fwd_list.append(qc_sum)
            m_in = sht_fwd(jnp.stack(fwd_list, axis=0))
            vor_t = grid.curl_cos_lat((m_in[0], m_in[1]), clip=True)
            div_t = grid.div_cos_lat((m_in[0], m_in[1]), clip=True)
            t_t = m_in[2]
            pos_m = 3
            q_m0 = m_in[pos_m] if has_q_h else None
            pos_m += int(has_q_h)
            qc_m0 = m_in[pos_m] if has_qc_h else None

            dyn_tend_m = primitive_equations.State(
                vor_t,
                div_t,
                t_t,
                jnp.zeros_like(t_t[:1, ...]),
                sim_time=0.0,
                tracers={},
            )
            x0_m = state_m + dycore._dt * dyn_tend_m
            n0_m, v0, dp0, t_var0_n, sp0_2d = _fast_nonadv_and_vel(
                x0_m, q_m0, qc_m0
            )
            w_ref = (
                (sp0_2d if use_2d_mass else (dp0 * quad_w))
                if need_w_new
                else None
            )
            l0_m = eq.implicit_terms(x0_m)
            wind0_3d = semi_lagrangian.cartesian_wind(
                v0.u, v0.v, lon_mesh, sin_lat_mesh
            )
            dep1_2d = _departure_2d_fast(eq, v0, dt, None)
            bkt1_m = tmap(
                lambda x, lin, n: x + beta * lin + dt * n, x0_m, l0_m, n0_m
            )
            bkt2_m = tmap(
                lambda x, lin, n: x + beta * (lin + n), x0_m, l0_m, n0_m
            )
            prep1 = _fast_prep_transport(
                bkt1_m, coupled_nodal, dep1_2d, coupled, dyn_only=False
            )
            post_temp_col = (
                (t_var0_n + t_ref_3d).reshape(u_tend.shape[0], -1)
                if want_post_temp
                else None
            )
            return (
                w_ref,
                coupled_nodal,
                v0,
                wind0_3d,
                dep1_2d,
                bkt1_m,
                bkt2_m,
                prep1,
                post_temp_col,
            )
        vor_t, div_t = spherical_harmonic.uv_nodal_to_vor_div_modal(
            grid, u_tend, v_tend
        )
        t_t = grid.to_modal(t_tend)
        dyn_tend_m = primitive_equations.State(
            vor_t,
            div_t,
            t_t,
            jnp.zeros_like(t_t[:1, ...]),
            sim_time=0.0,
            tracers={},
        )
        x0_m = state_m + dycore._dt * dyn_tend_m
        w_ref = (
            dycore._nodal_tracer_column_weight(x0_m) * quad_w
            if need_w_new
            else None
        )
        x0_for_n = x0_m.replace(tracers=coupled_nodal)
        n0_m = eq.nonadvective_terms(x0_for_n).replace(tracers={})
        l0_m = eq.implicit_terms(x0_m)
        v0 = eq.nodal_velocities(x0_m)
        wind0_3d = semi_lagrangian.cartesian_wind(
            v0.u, v0.v, lon_mesh, sin_lat_mesh
        )
        dep1_2d = _departure_2d_fast(eq, v0, dt, None)
        bkt1_m = tmap(
            lambda x, lin, n: x + beta * lin + dt * n, x0_m, l0_m, n0_m
        )
        bkt2_m = tmap(
            lambda x, lin, n: x + beta * (lin + n), x0_m, l0_m, n0_m
        )
        prep1 = _prep_metal_transport_2d(
            eq, bkt1_m, coupled_nodal, dep1_2d, coupled
        )
        post_temp_col = (
            (
                grid.to_nodal(x0_m.temperature_variation)
                + eq.reference_temperature[:, jnp.newaxis, jnp.newaxis]
            ).reshape(u_tend.shape[0], -1)
            if want_post_temp
            else None
        )
        return (
            w_ref,
            coupled_nodal,
            v0,
            wind0_3d,
            dep1_2d,
            bkt1_m,
            bkt2_m,
            prep1,
            post_temp_col,
        )

    @jax.jit
    def mid_stage_fn(
        coupled_nodal, v0, dep1_2d, bkt1_m, bkt2_m, lps1, proj1
    ):
        if use_fast_hybrid:
            n_act1 = [n for n in nodal_all if n in coupled]
            cons_1 = [n for n in n_act1 if n in fixed_set] if do_lf else []
            uncons_1 = [n for n in n_act1 if n not in set(cons_1)]
            tr1_nodal = {}
            off1 = 3
            for i, n in enumerate(uncons_1):
                tr1_nodal[n] = proj1[off1 + i]
            off1 += len(uncons_1)
            for i, n in enumerate(cons_1):
                tr1_nodal[n] = proj1[off1 + i]

            fwd1 = [proj1[0], proj1[1], proj1[2]]
            if has_q_h:
                fwd1.append(tr1_nodal[hum_key])
            if has_qc_h:
                qcs1 = tr1_nodal[cld_keys_h[0]]
                for ck in cld_keys_h[1:]:
                    qcs1 = qcs1 + tr1_nodal[ck]
                fwd1.append(qcs1)
            m1_all = sht_fwd(jnp.stack(fwd1, axis=0))
            vor1 = grid.curl_cos_lat((m1_all[0], m1_all[1]), clip=False)
            div1 = grid.div_cos_lat((m1_all[0], m1_all[1]), clip=False)
            tr1_m = grid.clip_wavenumbers(
                primitive_equations.State(
                    vorticity=vor1,
                    divergence=div1,
                    temperature_variation=m1_all[2],
                    log_surface_pressure=lps1,
                    tracers={},
                    sim_time=bkt1_m.sim_time,
                )
            )
            pm1 = 3
            q_ms = m1_all[pm1] if has_q_h else None
            pm1 += int(has_q_h)
            qc_ms = m1_all[pm1] if has_qc_h else None

            x_star_m = _fast_implicit_inv(tr1_m)
            n_star_m, v_star, _, _, _ = _fast_nonadv_and_vel(
                x_star_m, q_ms, qc_ms
            )
            v_mid = tmap(lambda a, b: 0.5 * (a + b), v0, v_star)
            wind_mid_3d = semi_lagrangian.cartesian_wind(
                v_mid.u, v_mid.v, lon_mesh, sin_lat_mesh
            )
            dep2_2d = _departure_2d_fast(eq, v_mid, dt, dep1_2d)
            prep2_dyn = _fast_prep_transport(
                bkt2_m, {}, dep2_2d, None, dyn_only=True
            )
            return n_star_m, wind_mid_3d, v_mid.sigma_dot, prep2_dyn

        n_act1 = [n for n in nodal_all if n in coupled]
        cons_1 = [n for n in n_act1 if n in fixed_set] if do_lf else []
        uncons_1 = [n for n in n_act1 if n not in set(cons_1)]
        tr1_nodal = {
            n: coupled_nodal[n] for n in coupled_nodal if n not in coupled
        }
        off1 = 3
        for i, n in enumerate(uncons_1):
            tr1_nodal[n] = proj1[off1 + i]
        off1 += len(uncons_1)
        for i, n in enumerate(cons_1):
            tr1_nodal[n] = proj1[off1 + i]
        vor1, div1 = spherical_harmonic.uv_nodal_to_vor_div_modal(
            grid, proj1[0], proj1[1], clip=False
        )
        tr1_m = grid.clip_wavenumbers(
            primitive_equations.State(
                vorticity=vor1,
                divergence=div1,
                temperature_variation=grid.to_modal(proj1[2]),
                log_surface_pressure=lps1,
                tracers={},
                sim_time=bkt1_m.sim_time,
            )
        )
        x_star_m = eq.implicit_inverse(tr1_m, alpha)
        v_star = eq.nodal_velocities(x_star_m)
        v_mid = tmap(lambda a, b: 0.5 * (a + b), v0, v_star)
        wind_mid_3d = semi_lagrangian.cartesian_wind(
            v_mid.u, v_mid.v, lon_mesh, sin_lat_mesh
        )
        dep2_2d = _departure_2d_fast(eq, v_mid, dt, dep1_2d)
        x_star_for_n = x_star_m.replace(tracers=tr1_nodal)
        n_star_m = eq.nonadvective_terms(x_star_for_n).replace(tracers={})
        prep2_dyn = _prep_metal_transport_2d_dyn_only(
            eq, bkt2_m, dep2_2d, need_mass=need_stage2_mass
        )
        return n_star_m, wind_mid_3d, v_mid.sigma_dot, prep2_dyn

    @jax.jit
    def post_stage2_fn(state_in_m, bkt2_m, n_star_m, lps2, proj2_dyn):
        if use_fast_hybrid:
            m2_all = sht_fwd(proj2_dyn)
            vorticity = grid.curl_cos_lat((m2_all[0], m2_all[1]), clip=False)
            divergence = grid.div_cos_lat((m2_all[0], m2_all[1]), clip=False)
            tr2_m = grid.clip_wavenumbers(
                primitive_equations.State(
                    vorticity=vorticity,
                    divergence=divergence,
                    temperature_variation=m2_all[2],
                    log_surface_pressure=lps2,
                    tracers={},
                    sim_time=bkt2_m.sim_time,
                )
            )
            combined_m = tmap(lambda t, n: t + alpha * n, tr2_m, n_star_m)
            next_m = _fast_implicit_inv(combined_m)
            for f in dycore._filters:
                next_m = f(state_in_m, next_m)
            if use_2d_mass:
                sp_new = (
                    jnp.exp(sht_inv(next_m.log_surface_pressure)[0])
                    if (need_w_new or has_mcp)
                    else None
                )
                w_new = sp_new if need_w_new else None
                dp_new = sp_new if has_mcp else None
            else:
                dp_new = (
                    (
                        da_lvl
                        + db_lvl * jnp.exp(sht_inv(next_m.log_surface_pressure))
                    )
                    if (need_w_new or has_mcp)
                    else None
                )
                w_new = (dp_new * quad_w) if need_w_new else None
            return next_m, w_new, dp_new

        vorticity, divergence = spherical_harmonic.uv_nodal_to_vor_div_modal(
            grid, proj2_dyn[0], proj2_dyn[1], clip=False
        )
        t_var_out = proj2_dyn[2]
        tr2_m = primitive_equations.State(
            vorticity=vorticity,
            divergence=divergence,
            temperature_variation=grid.to_modal(t_var_out),
            log_surface_pressure=lps2,
            tracers={},
            sim_time=bkt2_m.sim_time,
        )
        tr2_m = grid.clip_wavenumbers(tr2_m)
        combined_m = tmap(lambda t, n: t + alpha * n, tr2_m, n_star_m)
        next_m = eq.implicit_inverse(combined_m, alpha)
        for f in dycore._filters:
            next_m = f(state_in_m, next_m)
        dp_new = (
            dycore._nodal_tracer_column_weight(next_m)
            if (need_w_new or has_mcp)
            else None
        )
        w_new = (dp_new * quad_w) if need_w_new else None
        return next_m, w_new, dp_new

    @jax.jit
    def column_weight_fn(state_in_m):
        return dycore._nodal_tracer_column_weight(state_in_m)

    def step_mlx(
        state_m,
        u_tend,
        v_tend,
        t_tend,
        x0_stage2_mx,
        coupled_x0_tup: tuple[jax.Array, ...],
        *,
        want_post_temp: bool,
    ):
        (
            w_ref,
            coupled_nodal,
            v0,
            wind0_3d,
            dep1_2d,
            bkt1_m,
            bkt2_m,
            prep1,
            post_temp_col,
        ) = pre_stage1_fn(
            state_m, u_tend, v_tend, t_tend, coupled_x0_tup, want_post_temp
        )
        f1, lps1, min1, mout1 = prep1
        proj1, _, dc1_mx, ds1_mx, _ = _sl_metal.dep_and_interp_3d_metal(
            f1,
            wind0_3d,
            v0.sigma_dot,
            grid,
            dt=dt,
            iterations=dep_iters,
            raw_centers_np=raw_centers_np,
            raw_boundaries_np=raw_boundaries_np,
            interp_centers_np=interp_centers_np,
            use_log_p=use_log_p,
            n_unlim=n_unlim,
            n_nolow=n_nl1,
            ref_temp_np=ref_np,
            t_ref_channel=t_ref_ch,
            m_in_jax=min1,
            m_out_jax=mout1,
            want_raw_dep_mx=True,
            project_wind=True,
            planetary_rotation_rate=rot_rate_val,
            scale_inv_cos_lat=use_fast_hybrid,
            mass_meta_mx=mass_meta_mx,
        )
        n_star_m, wind_mid_3d, sdot_mid, prep2_dyn = mid_stage_fn(
            coupled_nodal, v0, dep1_2d, bkt1_m, bkt2_m, lps1, proj1
        )
        f2_dyn, lps2, min2, mout2 = prep2_dyn
        (
            proj2_dyn,
            _,
            combined_mx,
            _,
            glob_tar_mx,
        ) = _sl_metal.dep_and_interp_3d_metal(
            f2_dyn,
            wind_mid_3d,
            sdot_mid,
            grid,
            dt=dt,
            iterations=dep_iters,
            raw_centers_np=raw_centers_np,
            raw_boundaries_np=raw_boundaries_np,
            interp_centers_np=interp_centers_np,
            use_log_p=use_log_p,
            n_unlim=n_unlim,
            n_nolow=n_nl2,
            ref_temp_np=ref_np,
            t_ref_channel=t_ref_ch,
            m_in_jax=min2,
            m_out_jax=mout2,
            w_ref_jax=w_ref,
            init_dep_cart_mx=dc1_mx,
            init_dep_sig_mx=ds1_mx,
            want_raw_dep_mx=False,
            nodal_fields_mx=x0_stage2_mx,
            return_combined_mx=True,
            project_wind=True,
            planetary_rotation_rate=rot_rate_val,
            scale_inv_cos_lat=use_fast_hybrid,
            mass_meta_mx=mass_meta_mx,
            return_bc_pack=use_2d_mass,
        )
        next_m, w_new, dp_new = post_stage2_fn(
            state_m, bkt2_m, n_star_m, lps2, proj2_dyn
        )
        return next_m, w_new, dp_new, combined_mx, glob_tar_mx, post_temp_col

    return {
        "canon_names": canon_names,
        "coupled_names": coupled_names,
        "canon_to_stage2_perm": canon_to_stage2_perm,
        "has_mcp": has_mcp,
        "n_dyn": 4,
        "n_nolow": n_nl2,
        "step_mlx": step_mlx,
        "column_weight_fn": column_weight_fn,
    }
