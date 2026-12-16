"""Apple Silicon MLX/Metal acceleration for JAM aerosol emission terms.

Computes 1-D surface and super-sector fluxes in MLX (with a 1-thread-per-column
Metal saltation/sandblasting kernel for Tegen/MB95 dust that skips inactive
columns, and unique-column compaction for volcanic degassing/eruptions) and
flushes all pending emission tendencies onto ``acc_tr_mx`` in a single
coalesced 1-thread-per-column Metal pass.
"""

from __future__ import annotations

import functools
import hashlib
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jcm.forcing import land_snow_cover
from jcm.physics.aerosol.jam.emissions.distributors import particle_mean_mass
from jcm.physics.aerosol.jam.emissions.dust import (
    ALPHA_COL,
    CD,
    DUST_SALTATION_GATE_KEY,
    DUST_SUPERCOARSE_KEY,
    DUST_WETNESS_KEY,
    EAST_ASIA_INDEX,
    HIGH_WIND_MS,
    MIXTURE_ROWS,
    N_REGIONS,
    SOIL_TYPE_VARS,
    VK,
    WRES_COL,
    ZZ,
    _CQSNCR,
    _SNOW_EPS,
    _SNOW_SIGFAC,
    _relative_soil_wetness,
    _require_companions,
    emission_weight_matrix,
    soil_size_distributions,
    threshold_friction_velocity,
)
from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
    BB_SPECIES,
    DEPOSITED_SPECIES,
    EMITTED_SPECIES,
    SPLIT_SPECIES,
    _species_of,
)
from jcm.physics.aerosol.jam.emissions.ham_sectors import (
    SECTOR_ROUTING,
    cmr_to_emission_diameter,
)
from jcm.physics.aerosol.jam.emissions.injection import _MIN_THICKNESS
from jcm.physics.aerosol.jam.emissions.seasalt import (
    _LONG_P0,
    _LONG_SST_ANCHORS,
)
from jcm.physics.aerosol.jam.emissions.sectors import (
    OM_OC_RATIO,
    SUPER_SECTORS,
)
from jcm.physics.aerosol.jam.emissions.surface_wind import MODEL_LEVEL_WIND_KEY
from jcm.physics.aerosol.jam.tracer_layout import (
    gas_name,
    mass_name,
    number_name,
)
from jcm.physics.surface.slim.slim_term import (
    MISSING_PROPERTIES_MESSAGE,
    SLIM_LAND_KEY,
    SNOW_COVER_SWE,
)

try:
    import mlx.core as mx

    _MLX_AVAILABLE = bool(mx.metal.is_available())
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]
    _MLX_AVAILABLE = False

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
_CMH_TO_MS = 0.01 / 3600.0

EMI_DEFER_KEYS: tuple[str, ...] = (
    *(f"emi_{s}" for s in EMITTED_SPECIES),
    *(f"emi_bb_{s}" for s in BB_SPECIES),
    MODEL_LEVEL_WIND_KEY,
    DUST_SUPERCOARSE_KEY,
    DUST_WETNESS_KEY,
    DUST_SALTATION_GATE_KEY,
)
DRY_DEFER_KEYS: tuple[str, ...] = (
    *(f"dry_{s}" for s in DEPOSITED_SPECIES),
    "sed_du",
    "turb_dry_du",
    *(f"sed_{s}" for s in SPLIT_SPECIES),
    *(f"turb_dry_{s}" for s in SPLIT_SPECIES),
)
WET_DEFER_KEYS: tuple[str, ...] = tuple(f"wet_{s}" for s in DEPOSITED_SPECIES)

_KERN_CACHE: dict[tuple, Any] = {}
_ZERO_1D_JAX_CACHE: dict[tuple[int, Any], jax.Array] = {}
_ONE_FIELD_MX_CACHE: dict[str, tuple[Any, int, Any]] = {}
_DUST_PARAM_CACHE: dict[tuple, tuple[Any, Any, Any, Any]] = {}
_DUST_STATIC_CACHE: dict[int, tuple] = {}
_VOLC_GROUP_CACHE: dict[int, tuple] = {}
# Each entry holds the band-sum array it was built from: a freed array's id
# can be reused by another term's.
_SEASALT_BS_CACHE: dict[int, tuple[Any, Any]] = {}


def _get_zero_1d_jax(ncols: int, mps_dev: Any) -> jax.Array:
    key = (ncols, mps_dev)
    cached = _ZERO_1D_JAX_CACHE.get(key)
    if cached is None:
        cached = jax.device_put(np.zeros((ncols,), dtype=np.float32), mps_dev)
        _ZERO_1D_JAX_CACHE[key] = cached
    return cached


def _elem_size(x: Any) -> int:
    return int(x.size) if hasattr(x, "size") else int(np.size(x))


@functools.lru_cache(maxsize=32)
def _get_stack_1d_jit(k_len: int):
    @jax.jit
    def _stk(arrs: tuple[jax.Array, ...]):
        return jnp.stack([jnp.ravel(a).astype(jnp.float32) for a in arrs], axis=0)

    return _stk


@functools.lru_cache(maxsize=32)
def _get_unpack_1d_jit(k_len: int):
    @jax.jit
    def _unpk(stk: jax.Array):
        return tuple(stk[i] for i in range(k_len))

    return _unpk


def _col_1d_mx(
    slot_tag: str,
    arr_like: Any,
    ncols: int,
    default: float = 0.0,
) -> Any:
    if arr_like is None:
        return mx.full((ncols,), float(default), dtype=mx.float32)
    cached = _ONE_FIELD_MX_CACHE.get(slot_tag)
    if cached is not None and cached[0] is arr_like and cached[1] == ncols:
        return cached[2]
    if _elem_size(arr_like) != ncols:
        return mx.full((ncols,), float(default), dtype=mx.float32)
    np_a = np.array(arr_like, copy=False).reshape(ncols)
    if np_a.dtype != np.float32:
        np_a = np_a.astype(np.float32)
    mx_a = mx.array(np_a)
    _ONE_FIELD_MX_CACHE[slot_tag] = (arr_like, ncols, mx_a)
    return mx_a


def _get_wind_10m_mlx(
    vec_state: Any,
    dyn_diag: dict[str, Any],
    mlx_ctx: dict[str, Any],
    ncols: int,
) -> tuple[Any, Any]:
    cached = mlx_ctx.get("_emi_wind10m")
    if cached is not None:
        return cached
    from jcm.physics._mps_staged import jax_to_mx

    uv_mx = mlx_ctx.get("uv_wind_mx")
    if uv_mx is None:
        uv_mx = (jax_to_mx(vec_state.u_wind), jax_to_mx(vec_state.v_wind))
        mlx_ctx["uv_wind_mx"] = uv_mx
    u_bot = uv_mx[0][-1].reshape(ncols)
    v_bot = uv_mx[1][-1].reshape(ncols)
    lowest = mx.sqrt(mx.maximum(u_bot * u_bot + v_bot * v_bot, 1.0e-30))
    vdiff = dyn_diag.get("vertical_diffusion")
    speed_10m = getattr(vdiff, "wind_10m", None) if vdiff is not None else None
    if speed_10m is None:
        res = (lowest, mx.ones((ncols,), dtype=mx.float32))
    else:
        sp_mx = jax_to_mx(speed_10m).reshape(ncols)
        if sp_mx.dtype != mx.float32:
            sp_mx = sp_mx.astype(mx.float32)
        unset = sp_mx <= 0.0
        res = (mx.where(unset, lowest, sp_mx), unset.astype(mx.float32))
    mlx_ctx["_emi_wind10m"] = res
    return res


def _ensure_emi_state(
    mlx_ctx: dict[str, Any],
    dyn_diag: dict[str, Any],
    ncols: int,
) -> dict[str, Any]:
    diag_mx: dict[str, Any] = mlx_ctx.setdefault("_emi_diag_1d_mx", {})
    if not mlx_ctx.get("_emi_species_seeded", False):
        reset_done = bool(mlx_ctx.get("_emi_reset_done", False))
        z_mx = mx.zeros((ncols,), dtype=mx.float32)
        for sp in EMITTED_SPECIES:
            k = f"emi_{sp}"
            if k not in diag_mx:
                if reset_done:
                    diag_mx[k] = z_mx
                else:
                    prev = dyn_diag.get(k)
                    if prev is None:
                        diag_mx[k] = z_mx
                    else:
                        diag_mx[k] = _col_1d_mx(f"prev_{k}", prev, ncols, 0.0)
        mlx_ctx["_emi_species_seeded"] = True
    mlx_ctx["emi_pending"] = True
    return diag_mx


def _add_emi_species_mlx(
    mlx_ctx: dict[str, Any],
    dyn_diag: dict[str, Any],
    species: str,
    flux_1d_mx: Any,
    ncols: int,
) -> None:
    diag_mx = _ensure_emi_state(mlx_ctx, dyn_diag, ncols)
    key = f"emi_{species}"
    diag_mx[key] = diag_mx[key] + flux_1d_mx


def _update_wind_flag_mlx(
    mlx_ctx: dict[str, Any],
    dyn_diag: dict[str, Any],
    from_ml_mx: Any,
    ncols: int,
) -> None:
    diag_mx = _ensure_emi_state(mlx_ctx, dyn_diag, ncols)
    prev_mx = diag_mx.get(MODEL_LEVEL_WIND_KEY)
    if prev_mx is None:
        if mlx_ctx.get("_emi_reset_done", False):
            diag_mx[MODEL_LEVEL_WIND_KEY] = from_ml_mx
            return
        prev_j = dyn_diag.get(MODEL_LEVEL_WIND_KEY)
        if prev_j is None:
            diag_mx[MODEL_LEVEL_WIND_KEY] = from_ml_mx
            return
        prev_mx = _col_1d_mx("prev_wml", prev_j, ncols, 0.0)
    diag_mx[MODEL_LEVEL_WIND_KEY] = mx.maximum(prev_mx, from_ml_mx)


def _queue_sfc_flux_mlx(
    mlx_ctx: dict[str, Any],
    tr_idx_map: dict[str, int],
    tr_name: str,
    flux_1d_mx: Any,
) -> None:
    idx = tr_idx_map.get(tr_name)
    if idx is None:
        return
    sfc_map: dict[int, Any] = mlx_ctx.setdefault("_emi_sfc_map", {})
    prev = sfc_map.get(idx)
    sfc_map[idx] = flux_1d_mx if prev is None else (prev + flux_1d_mx)


def run_reset_emission_fluxes_mlx(
    term: Any,
    vec_state: Any,
    acc_u: jax.Array,
    acc_v: jax.Array,
    acc_t: jax.Array,
    acc_q: jax.Array,
    acc_tr_mx: Any,
    stale_in_jax: set[int],
    mlx_ctx: dict[str, Any],
    dyn_diag: dict[str, Any],
    mps_dev: Any,
):
    """Reset per-step ``emi_*`` / ``dry_*`` / ``wet_*`` diagnostics in O(1)."""
    if mlx_ctx.get("emi_pending", False):
        acc_tr_mx, dyn_diag = flush_pending_emissions_mlx(
            acc_tr_mx, stale_in_jax, mlx_ctx, dyn_diag, mps_dev
        )
    ncols = int(vec_state.temperature.shape[1])
    z_j = _get_zero_1d_jax(ncols, mps_dev)
    reset_updates = {k: z_j for k in term._keys}
    for dk in (DUST_SUPERCOARSE_KEY, DUST_WETNESS_KEY, DUST_SALTATION_GATE_KEY):
        if dk in dyn_diag:
            reset_updates[dk] = z_j
    out_diag = {**dyn_diag, **reset_updates}
    mlx_ctx["_emi_diag_1d_mx"] = {}
    mlx_ctx["_emi_species_seeded"] = False
    mlx_ctx["_emi_reset_done"] = True
    mlx_ctx["flux_reset_done"] = True
    return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, out_diag


_EMI_SCALAR_CACHE: dict[tuple[Any, ...], tuple[tuple[Any, ...], Any]] = {}


def _scalar_f(x: Any) -> float:
    if isinstance(x, (bool, int, float, np.number, np.bool_)):
        return float(x)
    return float(np.asarray(x))


def _cached_emi_pack(tag: str, refs: tuple[Any, ...], build_fn: Any) -> Any:
    key = (tag, *(id(v) for v in refs))
    cached = _EMI_SCALAR_CACHE.get(key)
    if cached is not None and all(a is b for a, b in zip(cached[0], refs)):
        return cached[1]
    val = build_fn()
    if len(_EMI_SCALAR_CACHE) >= 32:
        _EMI_SCALAR_CACHE.clear()
    _EMI_SCALAR_CACHE[key] = (refs, val)
    return val


def run_seasalt_emissions_mlx(
    term: Any,
    vec_state: Any,
    acc_u: jax.Array,
    acc_v: jax.Array,
    acc_t: jax.Array,
    acc_q: jax.Array,
    acc_tr_mx: Any,
    mlx_ctx: dict[str, Any],
    tr_idx_map: dict[str, int],
    dyn_diag: dict[str, Any],
    forcing: Any,
    terrain: Any,
):
    """Queue 1-D Gong or Long sea-salt surface fluxes in MLX."""
    ncols = int(vec_state.temperature.shape[1])
    p = term.params.get_value()
    u10_mx, from_ml_mx = _get_wind_10m_mlx(vec_state, dyn_diag, mlx_ctx, ncols)

    fm = getattr(terrain, "fmask", None) if terrain is not None else None
    land_mx = mx.clip(_col_1d_mx("ss_fmask", fm, ncols, 0.0), 0.0, 1.0)
    sice = getattr(forcing, "sice_am", None) if forcing is not None else None
    sice_mx = mx.clip(_col_1d_mx("ss_sice", sice, ncols, 0.0), 0.0, 1.0)
    frac_mx = (1.0 - land_mx) * (1.0 - sice_mx)
    seafrac_mx = mx.where(land_mx > 0.5, 0.0, mx.clip(frac_mx, 0.0, 1.0))

    ss_mass_tot = None
    if term._scheme == "gong":
        scale_f, wexp_f = _cached_emi_pack(
            "ss_gong",
            (p.scale, p.wind_exponent),
            lambda: (_scalar_f(p.scale), _scalar_f(p.wind_exponent)),
        )
        wind_mx = scale_f * (u10_mx ** wexp_f) * seafrac_mx
        for short, (mass_fac, numb_fac) in term._fac.items():
            m_flx = float(mass_fac) * wind_mx
            n_flx = float(numb_fac) * wind_mx
            _queue_sfc_flux_mlx(mlx_ctx, tr_idx_map, mass_name("ss", short), m_flx)
            _queue_sfc_flux_mlx(mlx_ctx, tr_idx_map, number_name(short), n_flx)
            ss_mass_tot = m_flx if ss_mass_tot is None else (ss_mass_tot + m_flx)
    else:
        scale_f, wexp_l, acc_sc, cor_sc = _cached_emi_pack(
            "ss_long",
            (p.scale, p.wind_exponent_long, p.accumulation_scale, p.coarse_scale),
            lambda: (
                _scalar_f(p.scale),
                _scalar_f(p.wind_exponent_long),
                _scalar_f(p.accumulation_scale),
                _scalar_f(p.coarse_scale),
            ),
        )
        sst_mx = _col_1d_mx(
            "ss_sst",
            getattr(forcing, "sea_surface_temperature", None),
            ncols,
            288.0,
        )
        band_sums = term._long_band_sums
        bs_cached = _SEASALT_BS_CACHE.get(id(band_sums))
        if bs_cached is not None and bs_cached[0] is band_sums:
            bs_mx = bs_cached[1]
        else:
            bs_mx = mx.array(np.asarray(band_sums, dtype=np.float32))
            _SEASALT_BS_CACHE[id(band_sums)] = (band_sums, bs_mx)
        t1, t2, t3, t4 = _LONG_SST_ANCHORS
        sst_row = sst_mx[None, :]
        b1 = (bs_mx[:, 0, 0:1] * (t2 - sst_row) + bs_mx[:, 0, 1:2] * (sst_row - t1)) * (1.0 / 7.0)
        b2 = (bs_mx[:, 1, 0:1] * (t3 - sst_row) + bs_mx[:, 1, 1:2] * (sst_row - t2)) * 0.1
        b3 = (bs_mx[:, 2, 0:1] * (t4 - sst_row) + bs_mx[:, 2, 1:2] * (sst_row - t3)) * 0.1
        m1 = (sst_mx <= t2)[None, :]
        m2 = ((sst_mx > t2) & (sst_mx <= t3))[None, :]
        m3 = (sst_mx > t3)[None, :]
        wf_sf = (float(_LONG_P0) * (u10_mx ** wexp_l) * seafrac_mx)[None, :]
        tot = (mx.where(m1, b1, 0.0) + mx.where(m2, b2, 0.0) + mx.where(m3, b3, 0.0)) * wf_sf
        accum_short, coarse_short = (c.short for c in term._long_classes)
        sc_a = scale_f * acc_sc
        sc_c = scale_f * cor_sc
        m_as = sc_a * tot[2]
        n_as = sc_a * tot[0]
        m_cs = sc_c * tot[3]
        n_cs = sc_c * tot[1]
        _queue_sfc_flux_mlx(mlx_ctx, tr_idx_map, mass_name("ss", accum_short), m_as)
        _queue_sfc_flux_mlx(mlx_ctx, tr_idx_map, number_name(accum_short), n_as)
        _queue_sfc_flux_mlx(mlx_ctx, tr_idx_map, mass_name("ss", coarse_short), m_cs)
        _queue_sfc_flux_mlx(mlx_ctx, tr_idx_map, number_name(coarse_short), n_cs)
        ss_mass_tot = m_as + m_cs

    if ss_mass_tot is not None:
        _add_emi_species_mlx(mlx_ctx, dyn_diag, "ss", ss_mass_tot, ncols)
    else:
        _ensure_emi_state(mlx_ctx, dyn_diag, ncols)
    _update_wind_flag_mlx(mlx_ctx, dyn_diag, from_ml_mx, ncols)
    return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag


def run_dms_emissions_mlx(
    term: Any,
    vec_state: Any,
    acc_u: jax.Array,
    acc_v: jax.Array,
    acc_t: jax.Array,
    acc_q: jax.Array,
    acc_tr_mx: Any,
    mlx_ctx: dict[str, Any],
    tr_idx_map: dict[str, int],
    dyn_diag: dict[str, Any],
    forcing: Any,
    terrain: Any,
):
    """Queue 1-D Nightingale (2000) oceanic DMS surface flux in MLX."""
    ncols = int(vec_state.temperature.shape[1])
    p = term.params.get_value()
    fscale = _cached_emi_pack("dms", (p.flux_scale,), lambda: _scalar_f(p.flux_scale))
    u10_mx, from_ml_mx = _get_wind_10m_mlx(vec_state, dyn_diag, mlx_ctx, ncols)

    dms_raw = getattr(forcing, "dms_seawater", None) if forcing is not None else None
    if dms_raw is None or _elem_size(dms_raw) != ncols:
        _ensure_emi_state(mlx_ctx, dyn_diag, ncols)
        _update_wind_flag_mlx(mlx_ctx, dyn_diag, from_ml_mx, ncols)
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag

    sst_mx = _col_1d_mx(
        "dms_sst",
        getattr(forcing, "sea_surface_temperature", None),
        ncols,
        288.0,
    )
    dms_sea_mx = _col_1d_mx("dms_sea", dms_raw, ncols, 0.0)
    fm = getattr(terrain, "fmask", None) if terrain is not None else None
    land_mx = mx.clip(_col_1d_mx("ss_fmask", fm, ncols, 0.0), 0.0, 1.0)
    seafrac_mx = mx.where(land_mx > 0.5, 0.0, 1.0 - land_mx)

    tc = mx.clip(sst_mx - 273.15, -2.0, 35.0)
    sc = 3652.047271 - 246.99 * tc + (8.536397 - 0.124397 * tc) * (tc * tc)
    kw_cmh = (0.222 * u10_mx + 0.333) * u10_mx
    vp = kw_cmh * mx.rsqrt(sc * (1.0 / 660.0)) * float(_CMH_TO_MS)
    flux_dms = fscale * vp * dms_sea_mx * seafrac_mx

    _queue_sfc_flux_mlx(mlx_ctx, tr_idx_map, gas_name("dms"), flux_dms)
    _add_emi_species_mlx(mlx_ctx, dyn_diag, "dms", flux_dms, ncols)
    _update_wind_flag_mlx(mlx_ctx, dyn_diag, from_ml_mx, ncols)
    return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag


def _get_dust_param_tables_mlx(term: Any, p: Any) -> tuple[Any, Any, Any, Any]:
    fast_refs = (
        p.soil_table,
        p.a_rnolds,
        p.b_rnolds,
        p.x_rnolds,
        p.d_thrsld,
        p.uth_coeff,
    )
    fast_key = (term._accum_um, term._coarse_um, *(id(v) for v in fast_refs))
    fast_hit = _DUST_PARAM_CACHE.get(fast_key)
    if fast_hit is not None and all(a is b for a, b in zip(fast_hit[0], fast_refs)):
        return fast_hit[1]

    st_np = np.asarray(p.soil_table, dtype=np.float32)
    a_rn = _scalar_f(p.a_rnolds)
    b_rn = _scalar_f(p.b_rnolds)
    x_rn = _scalar_f(p.x_rnolds)
    d_th = _scalar_f(p.d_thrsld)
    u_cf = _scalar_f(p.uth_coeff)
    key = (
        term._accum_um,
        term._coarse_um,
        st_np.tobytes(),
        a_rn,
        b_rn,
        x_rn,
        d_th,
        u_cf,
    )
    cached = _DUST_PARAM_CACHE.get(key)
    if cached is not None:
        _DUST_PARAM_CACHE[fast_key] = (fast_refs, cached)
        return cached

    d = jnp.asarray(term._diameters, dtype=jnp.float32)
    st_j = jnp.asarray(st_np)
    srel, srel_v, su_srel_v = soil_size_distributions(st_j, d)
    wm_j = emission_weight_matrix(
        srel, srel_v, su_srel_v, d, term._accum_um, term._coarse_um
    )
    alpha_np = np.array(
        [st_np[jf - 1, ALPHA_COL] for jf, _ in MIXTURE_ROWS], dtype=np.float32
    )
    uth_j = threshold_friction_velocity(d, a_rn, b_rn, x_rn, d_th, u_cf)
    wres_np = np.array(
        [st_np[jf - 1, WRES_COL] * 100.0 for jf, _ in MIXTURE_ROWS],
        dtype=np.float32,
    )
    res = (
        mx.array(np.asarray(wm_j, dtype=np.float32)),       # (12, 5, 191)
        mx.array(alpha_np),                                 # (12,)
        mx.array(np.asarray(uth_j, dtype=np.float32)),      # (191,)
        mx.array(wres_np),                                  # (12,)
    )
    mx.eval(*res)
    _DUST_PARAM_CACHE[key] = res
    _DUST_PARAM_CACHE[fast_key] = (fast_refs, res)
    return res


def _get_dust_static_fields_mlx(
    term: Any,
    forcing: Any,
    ncols: int,
    p: Any,
) -> tuple[Any, Any, Any, Any]:
    """Build or reuse ``(row10_mx, psrc_mx, nduscale_mx, utsc_mx)`` in MLX."""
    types = getattr(forcing, "dust_soil_types", None)
    pref = getattr(forcing, "dust_preferential", None)
    regs = getattr(forcing, "dust_regions", None)
    msg = getattr(forcing, "dust_msg", None) if p.use_msg_source else None

    type_objs = tuple(types.get(nm) for nm in SOIL_TYPE_VARS) if types is not None else ()
    tid = id(term)
    cached = _DUST_STATIC_CACHE.get(tid)
    if (
        cached is not None
        and cached[0] == ncols
        and cached[1] is pref
        and cached[2] is regs
        and cached[3] is msg
        and len(cached[4]) == len(type_objs)
        and all(a is b for a, b in zip(cached[4], type_objs))
        and len(cached) >= 8
        and cached[7][0] is p.nduscale_reg
        and cached[7][1] is p.threshold_scale
        and cached[5][:2] == (p.east_asia, p.use_msg_source)
    ):
        return cached[6]

    ndu_np = np.asarray(p.nduscale_reg, dtype=np.float32)
    thr_np = np.asarray(p.threshold_scale, dtype=np.float32)
    if (
        cached is not None
        and cached[0] == ncols
        and cached[1] is pref
        and cached[2] is regs
        and cached[3] is msg
        and len(cached[4]) == len(type_objs)
        and all(a is b for a, b in zip(cached[4], type_objs))
        and cached[5] == (p.east_asia, p.use_msg_source, ndu_np.tobytes(), thr_np.tobytes())
    ):
        return cached[6]

    frac_np = {
        nm: (
            np.asarray(types[nm], dtype=np.float32).reshape(ncols)
            if types is not None and nm in types and np.size(types[nm]) == ncols
            else np.zeros((ncols,), dtype=np.float32)
        )
        for nm in SOIL_TYPE_VARS
    }
    psrc = np.clip(
        np.asarray(pref, dtype=np.float32).reshape(ncols)
        if pref is not None and np.size(pref) == ncols
        else np.zeros((ncols,), dtype=np.float32),
        0.0,
        1.0,
    )
    east = [frac_np[f"type{i}"] for i in EAST_ASIA_INDEX]
    global_types = [frac_np[f"type{i}"] for i in (2, 3, 4, 6)]
    east_total = sum(east)
    base = np.ones((ncols,), dtype=np.float32)
    if p.east_asia == 1:
        east = [np.zeros((ncols,), dtype=np.float32) for _ in east]
    elif p.east_asia == 2:
        replaced = east_total > 0.0
        base = np.where(replaced, east_total, base)
        global_types = [np.where(replaced, np.float32(0.0), f) for f in global_types]
        psrc = np.where(replaced, np.float32(0.0), psrc)
    if p.use_msg_source:
        msg_np = np.clip(
            np.asarray(msg, dtype=np.float32).reshape(ncols), 0.0, 1.0
        )
        active = msg_np > 0.0
        strong = msg_np >= 0.01
        base = np.where(active, np.float32(0.0), base)
        global_types = [np.where(active, np.float32(0.0), f) for f in global_types]
        psrc = np.where(strong, np.float32(1.0), np.where(active, np.float32(0.0), psrc))
    residual = base - sum(global_types) - sum(east)
    land = np.float32(1.0) - psrc
    row10 = np.stack(
        [land * residual]
        + [land * f for f in global_types]
        + [land * f for f in east],
        axis=0,
    ).astype(np.float32, copy=False)  # (10, ncols)

    utsc = np.ones((ncols,), dtype=np.float32)
    for slot, index in enumerate(EAST_ASIA_INDEX):
        utsc = np.where(frac_np[f"type{index}"] > 0.0, thr_np[slot], utsc)

    if regs is None or np.size(regs) != ncols:
        nduscale = np.full((ncols,), ndu_np[0], dtype=np.float32)
    else:
        reg_r = np.round(np.asarray(regs, dtype=np.float32).reshape(ncols))
        nduscale = np.zeros((ncols,), dtype=np.float32)
        for r in range(N_REGIONS):
            nduscale = nduscale + ndu_np[r] * (reg_r == (r + 1)).astype(np.float32)
        nduscale = np.where(nduscale > 0.0, nduscale, ndu_np[0])

    out_mx = (
        mx.array(row10),
        mx.array(psrc.astype(np.float32, copy=False)),
        mx.array(nduscale.astype(np.float32, copy=False)),
        mx.array(utsc.astype(np.float32, copy=False)),
    )
    _DUST_STATIC_CACHE[tid] = (
        ncols,
        pref,
        regs,
        msg,
        type_objs,
        (p.east_asia, p.use_msg_source, ndu_np.tobytes(), thr_np.tobytes()),
        out_mx,
        (p.nduscale_reg, p.threshold_scale),
    )
    return out_mx


def _slim_dust_gates_mlx(
    slim: Any,
    forcing: Any,
    terrain: Any,
    ncols: int,
) -> tuple[Any, Any]:
    props = getattr(forcing, "slim_properties", None)
    if props is None:
        raise ValueError(MISSING_PROPERTIES_MESSAGE)
    glc_mx = _col_1d_mx("slim_glc", props["glc_mask"], ncols, 0.0)
    bdepth_mx = _col_1d_mx("slim_bdepth", props["bucketdepth"], ncols, 0.0)
    soilw_mx = mx.clip(_col_1d_mx("slim_soilw", forcing.soilw_am, ncols, 0.0), 0.0, 1.0)
    snowc_mx = mx.clip(_col_1d_mx("slim_snowc", forcing.snowc_am, ncols, 0.0), 0.0, 1.0)
    orostd_raw = getattr(terrain, "orostd", None) if terrain is not None else None
    orostd_mx = _col_1d_mx("slim_oro", orostd_raw, ncols, 0.0)

    from jcm.physics._mps_staged import jax_to_mx

    t0_mx = jax_to_mx(slim.soil_temperature).reshape(-1, ncols)[0]
    unset = t0_mx <= 0.0
    water_in = jax_to_mx(slim.water).reshape(ncols)
    snow_in = jax_to_mx(slim.snow).reshape(ncols)
    cap_in = jax_to_mx(slim.bucket_capacity).reshape(ncols)

    water = mx.where(unset, soilw_mx * bdepth_mx, water_in)
    snow_bkt = mx.where(unset, snowc_mx * float(SNOW_COVER_SWE), snow_in)
    cap = mx.where(cap_in > 0.0, cap_in, bdepth_mx)
    wetness = mx.clip(water / mx.where(cap > 0.0, cap, 1.0), 0.0, 1.0)

    sn_mm = mx.maximum(snow_bkt, 0.0)
    snowy = sn_mm > 0.0
    sn_safe = mx.where(snowy, sn_mm, 1.0)
    sigh = mx.sqrt(
        sn_safe / (sn_safe + float(_SNOW_EPS) + float(_SNOW_SIGFAC) * orostd_mx)
    )
    cover = mx.where(
        snowy, float(_CQSNCR) * mx.tanh(sn_safe * 0.1) * sigh, 0.0
    )
    glacier = glc_mx > 0.5
    return mx.where(glacier, 1.0, cover), mx.where(glacier, 1.0, wetness)


def _get_dust_saltation_kern(fecan: bool, fixed_num: bool, use_z0_map: bool):
    key = ("dust_salt_v1", fecan, fixed_num, use_z0_map)
    kern = _KERN_CACHE.get(key)
    if kern is not None:
        return kern

    z0_expr = "z0_arr[col]" if use_z0_map else "params_f[0]"
    if fecan:
        salt_loop = """
            float w_pct = wet_v * 100.0f;
            float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f, m4 = 0.0f;
            float inv_u_fac = (nduscale[col] * utsc[col]) / (safe_feff * u_star);
            float cd_u3 = CD_C * u_star * u_star * u_star;
            for (int r = 0; r < 12; ++r) {
                float wr = rw_r[r] * alpha[r];
                if (wr == 0.0f) continue;
                float exc = w_pct - wres[r];
                float wet_f = (exc > 0.0f) ? sqrt(1.0f + 1.21f * pow(exc, 0.68f)) : 1.0f;
                float r_fac = wet_f * inv_u_fac;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
                int base_wm = r * 5 * 191;
                for (int k = 0; k < 191; ++k) {
                    float rat = uth[k] * r_fac;
                    if (rat >= 1.0f) continue;
                    float op = 1.0f + rat;
                    float bk = op * op * (1.0f - rat) * cd_u3;
                    a0 += wm[base_wm + k] * bk;
                    a1 += wm[base_wm + 191 + k] * bk;
                    a2 += wm[base_wm + 382 + k] * bk;
                    a3 += wm[base_wm + 573 + k] * bk;
                    a4 += wm[base_wm + 764 + k] * bk;
                }
                m0 += a0 * wr;
                m1 += a1 * wr;
                m2 += a2 * wr;
                m3 += a3 * wr;
                m4 += a4 * wr;
            }
        """
    else:
        salt_loop = """
            float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f, m4 = 0.0f;
            float r_fac = (nduscale[col] * utsc[col]) / (safe_feff * u_star);
            float cd_u3 = CD_C * u_star * u_star * u_star;
            for (int r = 0; r < 12; ++r) {
                float wr = rw_r[r] * alpha[r];
                if (wr == 0.0f) continue;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
                int base_wm = r * 5 * 191;
                for (int k = 0; k < 191; ++k) {
                    float rat = uth[k] * r_fac;
                    if (rat >= 1.0f) continue;
                    float op = 1.0f + rat;
                    float bk = op * op * (1.0f - rat) * cd_u3;
                    a0 += wm[base_wm + k] * bk;
                    a1 += wm[base_wm + 191 + k] * bk;
                    a2 += wm[base_wm + 382 + k] * bk;
                    a3 += wm[base_wm + 573 + k] * bk;
                    a4 += wm[base_wm + 764 + k] * bk;
                }
                m0 += a0 * wr;
                m1 += a1 * wr;
                m2 += a2 * wr;
                m3 += a3 * wr;
                m4 += a4 * wr;
            }
        """

    if fixed_num:
        num_code = """
            float n_acc = mass_acc * params_f[8];
            float n_cor = mass_cor * params_f[9];
        """
    else:
        num_code = """
            float num_acc_i = m1 * scale_v;
            float num_cor_i = m3 * scale_v;
            float d_acc = (num_acc_i > 0.0f) ? (pow(mass_acc / num_acc_i, 1.0f / 3.0f) * 1.0e-2f) : params_f[8];
            float d_cor = (num_cor_i > 0.0f) ? (pow(mass_cor / num_cor_i, 1.0f / 3.0f) * 1.0e-2f) : params_f[9];
            float pi6_rho = params_f[10];
            float n_acc = mass_acc / (pi6_rho * d_acc * d_acc * d_acc);
            float n_cor = mass_cor / (pi6_rho * d_cor * d_cor * d_cor);
        """

    in_names = [
        "meta_i",
        "params_f",
        "u10",
        "pot",
        "snow",
        "wetness",
        "row10",
        "psrc",
        "nduscale",
        "utsc",
        "wm",
        "alpha",
        "uth",
    ]
    if fecan:
        in_names.append("wres")
    if use_z0_map:
        in_names.append("z0_arr")

    src = f"""
        const float VK_100 = {float(VK * 100.0):.8f}f;
        const float ZZ_C = {float(ZZ):.8f}f;
        const float CD_C = {float(CD):.10e}f;
        const float HIGH_W = {float(HIGH_WIND_MS):.6f}f;
        uint col = thread_position_in_grid.x;
        uint ncols = uint(meta_i[0]);
        if (col >= ncols) return;

        float z0 = {z0_expr};
        float z0s = params_f[1];
        float inv_feff_den = params_f[2];
        float umin = params_f[3];
        float lai_gate = params_f[4];
        float w0 = params_f[5];
        float flux_scale = params_f[6];

        float u10_v = u10[col];
        float pot_v = pot[col];
        float snow_v = snow[col];
        float wet_v = wetness[col];

        float feff = clamp(1.0f - log(z0 / z0s) * inv_feff_den, 0.0f, 1.0f);
        float u_star = VK_100 * u10_v / log(ZZ_C / z0);
        float safe_feff = (feff > 0.0f) ? feff : 1.0f;

        bool active = (feff > 0.0f)
                   && (u_star > 0.0f)
                   && (u_star >= umin * nduscale[col] / safe_feff)
                   && (pot_v > lai_gate);

        if (!active) {{
            out_buf[0u * ncols + col] = 0.0f;
            out_buf[1u * ncols + col] = 0.0f;
            out_buf[2u * ncols + col] = 0.0f;
            out_buf[3u * ncols + col] = 0.0f;
            out_buf[4u * ncols + col] = 0.0f;
            out_buf[5u * ncols + col] = wet_v;
            out_buf[6u * ncols + col] = 0.0f;
            return;
        }}

        float rw_r[12];
        for (int r = 0; r < 10; ++r) {{
            rw_r[r] = row10[uint(r) * ncols + col];
        }}
        float psrc_v = psrc[col];
        bool is_high = u10_v > HIGH_W;
        rw_r[10] = is_high ? 0.0f : psrc_v;
        rw_r[11] = is_high ? psrc_v : 0.0f;

        {salt_loop}

        float dry_scale = 10.0f * (1.0f - snow_v) * pot_v;
        float scale_v = ((wet_v <= w0) ? dry_scale : 0.0f) * flux_scale;
        float mass_acc = m0 * scale_v;
        float mass_cor = m2 * scale_v;
        float mass_all = m4 * scale_v;
        float gate_v = (m4 * dry_scale > 0.0f) ? 1.0f : 0.0f;

        {num_code}

        out_buf[0u * ncols + col] = mass_acc;
        out_buf[1u * ncols + col] = mass_cor;
        out_buf[2u * ncols + col] = n_acc;
        out_buf[3u * ncols + col] = n_cor;
        out_buf[4u * ncols + col] = mass_all - mass_acc - mass_cor;
        out_buf[5u * ncols + col] = wet_v;
        out_buf[6u * ncols + col] = gate_v;
    """
    kern = mx.fast.metal_kernel(
        name=f"jam_dust_salt_f{int(fecan)}_n{int(fixed_num)}_z{int(use_z0_map)}",
        input_names=in_names,
        output_names=["out_buf"],
        header=_HEADER,
        source=src,
    )
    _KERN_CACHE[key] = kern
    return kern


def run_dust_emissions_mlx(
    term: Any,
    vec_state: Any,
    acc_u: jax.Array,
    acc_v: jax.Array,
    acc_t: jax.Array,
    acc_q: jax.Array,
    acc_tr_mx: Any,
    mlx_ctx: dict[str, Any],
    tr_idx_map: dict[str, int],
    dyn_diag: dict[str, Any],
    forcing: Any,
    terrain: Any,
):
    """Run Tegen/HAMMOZ dust saltation + sandblasting in a 1-thread/col Metal kernel."""
    ncols = int(vec_state.temperature.shape[1])
    p = term.params.get_value()
    u10_mx, from_ml_mx = _get_wind_10m_mlx(vec_state, dyn_diag, mlx_ctx, ncols)

    has_source = (
        forcing is not None and getattr(forcing, "dust_source", None) is not None
    )
    diag_mx = _ensure_emi_state(mlx_ctx, dyn_diag, ncols)
    _update_wind_flag_mlx(mlx_ctx, dyn_diag, from_ml_mx, ncols)
    if not has_source:
        z_mx = mx.zeros((ncols,), dtype=mx.float32)
        diag_mx[DUST_SUPERCOARSE_KEY] = z_mx
        diag_mx[DUST_WETNESS_KEY] = z_mx
        diag_mx[DUST_SALTATION_GATE_KEY] = z_mx
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag

    _require_companions(forcing, ncols, p)
    u10_dust = mx.where(from_ml_mx > 0.0, 0.0, mx.maximum(u10_mx, 0.0))
    pot_mx = mx.clip(_col_1d_mx("dust_pot", forcing.dust_source, ncols, 0.0), 0.0, 1.0)

    slim = dyn_diag.get(SLIM_LAND_KEY)
    if slim is not None and getattr(forcing, "slim_properties", None) is not None:
        snow_mx, wetness_mx = _slim_dust_gates_mlx(slim, forcing, terrain, ncols)
    else:
        glacier_raw = getattr(forcing, "glacier_fraction", None)
        snowc_j = jnp.ravel(forcing.snowc_am) if getattr(forcing, "snowc_am", None) is not None and jnp.size(forcing.snowc_am) == ncols else jnp.zeros((ncols,))
        glc_j = None if glacier_raw is None or jnp.size(glacier_raw) != ncols else jnp.ravel(glacier_raw)
        snow_j = land_snow_cover(snowc_j, glc_j)
        snow_mx = mx.array(np.array(snow_j, copy=False)).reshape(ncols)
        w_raw = getattr(forcing, "soilw_rel", None)
        if w_raw is None or _elem_size(w_raw) != ncols:
            _relative_soil_wetness(forcing, ncols)
            wetness_mx = mx.zeros((ncols,), dtype=mx.float32)
        else:
            wetness_mx = mx.clip(_col_1d_mx("dust_wrel", w_raw, ncols, 0.0), 0.0, 1.0)

    wm_mx, alpha_mx, uth_mx, wres_mx = _get_dust_param_tables_mlx(term, p)
    row10_mx, psrc_mx, nduscale_mx, utsc_mx = _get_dust_static_fields_mlx(
        term, forcing, ncols, p
    )

    use_z0_map = bool(p.use_roughness_map)
    fixed_num = term._fixed_number_factor is not None
    if fixed_num:
        p8, p9 = float(term._fixed_number_factor[0]), float(term._fixed_number_factor[1])
        p10 = 0.0
    else:
        p8 = math.sqrt(term._accum_um[0] * term._accum_um[1]) * 1.0e-6
        p9 = math.sqrt(term._coarse_um[0] * term._coarse_um[1]) * 1.0e-6
        p10 = float(term._spec.species_props("du").density) * (math.pi / 6.0)

    def _build_dust_p():
        z0s_v = _scalar_f(p.r_dust_z0s)
        aeff_v = _scalar_f(p.aeff)
        xeff_v = _scalar_f(p.xeff)
        inv_den = 1.0 / math.log(aeff_v * ((xeff_v / z0s_v) ** 0.8))
        z0_c = _scalar_f(p.ndurough)
        z0min_v = _scalar_f(p.r_dust_z0min) if use_z0_map else 0.0
        scz0_v = _scalar_f(p.r_dust_scz0) if use_z0_map else 1.0
        pf_mx = mx.array(
            [
                z0_c,
                z0s_v,
                inv_den,
                _scalar_f(p.r_dust_umin),
                _scalar_f(p.r_dust_lai),
                _scalar_f(p.w0),
                _scalar_f(p.flux_scale),
                0.0,
                p8,
                p9,
                p10,
            ],
            dtype=mx.float32,
        )
        mx.eval(pf_mx)
        return pf_mx, z0min_v, scz0_v

    params_f, z0min, scz0 = _cached_emi_pack(
        f"dust_p_{int(use_z0_map)}_{p8}_{p9}_{p10}",
        (
            p.r_dust_z0s,
            p.aeff,
            p.xeff,
            p.ndurough,
            p.r_dust_umin,
            p.r_dust_lai,
            p.w0,
            p.flux_scale,
            *(
                (p.r_dust_z0min, p.r_dust_scz0)
                if use_z0_map
                else ()
            ),
        ),
        _build_dust_p,
    )
    if use_z0_map:
        supplied = getattr(forcing, "dust_roughness", None) if forcing is not None else None
        if supplied is None or _elem_size(supplied) != ncols:
            raise ValueError(
                "DustParameters.use_roughness_map is set (ndust=2) but "
                "forcing.dust_roughness is missing or the wrong shape."
            )
        z0_arr_mx = mx.maximum(_col_1d_mx("dust_z0", supplied, ncols, z0min), z0min) * scz0
    else:
        z0_arr_mx = None
    meta_i = mx.array([ncols], dtype=mx.int32)
    kern = _get_dust_saltation_kern(bool(p.fecan_moisture), fixed_num, use_z0_map)
    inputs = [
        meta_i,
        params_f,
        u10_dust,
        pot_mx,
        snow_mx,
        wetness_mx,
        row10_mx,
        psrc_mx,
        nduscale_mx,
        utsc_mx,
        wm_mx,
        alpha_mx,
        uth_mx,
    ]
    if p.fecan_moisture:
        inputs.append(wres_mx)
    if use_z0_map:
        assert z0_arr_mx is not None
        inputs.append(z0_arr_mx)

    gx = ((ncols + 255) // 256) * 256
    (out_buf,) = kern(
        inputs=inputs,
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(7, ncols)],
        output_dtypes=[mx.float32],
    )

    m_acc = out_buf[0]
    m_cor = out_buf[1]
    n_acc = out_buf[2]
    n_cor = out_buf[3]
    _queue_sfc_flux_mlx(mlx_ctx, tr_idx_map, mass_name("du", term._accum.short), m_acc)
    _queue_sfc_flux_mlx(mlx_ctx, tr_idx_map, mass_name("du", term._coarse.short), m_cor)
    _queue_sfc_flux_mlx(mlx_ctx, tr_idx_map, number_name(term._accum.short), n_acc)
    _queue_sfc_flux_mlx(mlx_ctx, tr_idx_map, number_name(term._coarse.short), n_cor)

    _add_emi_species_mlx(mlx_ctx, dyn_diag, "du", m_acc + m_cor, ncols)
    diag_mx[DUST_SUPERCOARSE_KEY] = out_buf[4]
    diag_mx[DUST_WETNESS_KEY] = out_buf[5]
    diag_mx[DUST_SALTATION_GATE_KEY] = out_buf[6]
    return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag


def run_anthropogenic_emissions_mlx(
    term: Any,
    vec_state: Any,
    acc_u: jax.Array,
    acc_v: jax.Array,
    acc_t: jax.Array,
    acc_q: jax.Array,
    acc_tr_mx: Any,
    stale_in_jax: set[int],
    mlx_ctx: dict[str, Any],
    tr_idx_map: dict[str, int],
    dyn_diag: dict[str, Any],
    forcing: Any,
    mps_dev: Any,
):
    """Prepare 1-D anthropogenic + biomass-burning + biogenic fluxes in MLX."""
    if mlx_ctx.get("_emi_anthro_pack") is not None:
        acc_tr_mx, dyn_diag = flush_pending_emissions_mlx(
            acc_tr_mx, stale_in_jax, mlx_ctx, dyn_diag, mps_dev
        )
    ncols = int(vec_state.temperature.shape[1])
    diag_mx = _ensure_emi_state(mlx_ctx, dyn_diag, ncols)
    p = term.params.get_value()

    emis_dict = (
        getattr(forcing, "anthropogenic_emissions", None)
        if forcing is not None
        else None
    )
    flx_mx_map: dict[str, Any] = {}
    if emis_dict:
        valid_ch: list[str] = []
        valid_jax: list[Any] = []
        for ch_k, ch_v in emis_dict.items():
            if ch_v is not None and _elem_size(ch_v) == ncols:
                if isinstance(ch_v, jax.Array):
                    valid_ch.append(ch_k)
                    valid_jax.append(ch_v)
                else:
                    flx_mx_map[ch_k] = _col_1d_mx(f"ant_{ch_k}", ch_v, ncols, 0.0)
        if valid_jax:
            if len(valid_jax) == 1:
                flx_mx_map[valid_ch[0]] = _col_1d_mx(
                    f"ant_{valid_ch[0]}", valid_jax[0], ncols, 0.0
                )
            else:
                from jcm.physics._mps_staged import jax_to_mx

                stk_j = _get_stack_1d_jit(len(valid_jax))(tuple(valid_jax))
                stk_mx = jax_to_mx(stk_j)
                for idx_c, ch_k in enumerate(valid_ch):
                    flx_mx_map[ch_k] = stk_mx[idx_c]

    def _flx(ch_name: str):
        return flx_mx_map.get(ch_name)

    def _build_ant_p():
        sf = _scalar_f(p.scale)
        ih = tuple(float(x) for x in np.asarray(p.injection_height, dtype=np.float32).ravel())
        isig = tuple(float(x) for x in np.asarray(p.injection_thickness, dtype=np.float32).ravel())
        sfr = tuple(float(x) for x in np.asarray(p.so4_primary_fraction, dtype=np.float32).ravel())
        asc = {
            "so2": _scalar_f(p.anthropogenic_so2_scale),
            "bc": _scalar_f(p.anthropogenic_bc_scale),
            "oc": _scalar_f(p.anthropogenic_oc_scale),
        }
        bsc = {
            "so2": _scalar_f(p.biomass_burning_so2_scale),
            "bc": _scalar_f(p.biomass_burning_bc_scale),
            "oc": _scalar_f(p.biomass_burning_oc_scale),
        }
        ns_map: dict[tuple[str, str], float | None] = {}
        if term._sector_policy is not None:
            seen_cls: set[str] = set()
            for _, (mc, sub) in SECTOR_ROUTING.items():
                seen_cls.add(mc)
                if sub is not None:
                    seen_cls.add(sub[1])
            for sp_k in ("so4", "bc", "oc"):
                for cl_k in seen_cls:
                    ns_v = term._cmr_number_scale(p, sp_k, cl_k)
                    ns_map[(sp_k, cl_k)] = None if ns_v is None else _scalar_f(ns_v)
        return sf, ih, isig, sfr, asc, bsc, ns_map

    ant_leaves = tuple(jax.tree_util.tree_leaves(p))
    scale_f, inj_h_np, inj_s_np, so4_fr_np, ant_sc, bb_sc, ns_cached_map = (
        _cached_emi_pack(f"anthro_{id(term)}", ant_leaves, _build_ant_p)
    )

    prof_heights: list[float] = []
    prof_sigmas: list[float] = []
    prof_tr_dicts: list[dict[int, Any]] = []
    sp_emi_accum: dict[str, Any] = {}

    def _rec_mass(p_dict: dict[int, Any], t_name: str, flx_mx: Any) -> None:
        sp = _species_of(t_name)
        if sp is not None:
            prev_s = sp_emi_accum.get(sp)
            sp_emi_accum[sp] = flx_mx if prev_s is None else (prev_s + flx_mx)
        t_idx = tr_idx_map.get(t_name)
        if t_idx is not None:
            prev_t = p_dict.get(t_idx)
            p_dict[t_idx] = flx_mx if prev_t is None else (prev_t + flx_mx)

    def _emit_ham_cls(
        p_dict: dict[int, Any],
        species: str,
        flx_mx: Any | None,
        ham_class: str,
        num_scale: float | None,
    ) -> None:
        if flx_mx is None:
            return
        density = float(term._spec.species_props(species).density)
        for target in term._sector_policy.targets[ham_class].get(species, ()):
            mode = term._spec.mode(target.mode)
            m_flx = flx_mx * float(target.mass_fraction)
            _rec_mass(p_dict, mass_name(species, mode.short), m_flx)
            if target.has_number:
                diam = cmr_to_emission_diameter(target.cmr_m, mode.geom_std_dev)
                m_p = float(
                    particle_mean_mass(mode, density, emission_diameter=diam)
                )
                n_fac = (1.0 / m_p) * (1.0 if num_scale is None else num_scale)
                _rec_mass(p_dict, number_name(mode.short), m_flx * n_fac)

    z_1d = mx.zeros((ncols,), dtype=mx.float32)
    emi_bb_mx: dict[str, Any] = {}

    for i, sector in enumerate(SUPER_SECTORS):
        sp_sc = bb_sc if sector == "biomass_burning" else ant_sc
        raw_so2 = _flx(f"emis_{sector}_so2")
        raw_bc = _flx(f"emis_{sector}_bc")
        raw_oc = _flx(f"emis_{sector}_oc")

        so2 = None if raw_so2 is None else (raw_so2 * (scale_f * sp_sc["so2"]))
        bc = None if raw_bc is None else (raw_bc * (scale_f * sp_sc["bc"]))
        oc = None if raw_oc is None else (raw_oc * (scale_f * sp_sc["oc"]))

        if sector == "biomass_burning":
            emi_bb_mx = {
                "so2": z_1d if so2 is None else so2,
                "bc": z_1d if bc is None else bc,
                "oc": z_1d if oc is None else oc,
            }

        p_dict: dict[int, Any] = {}
        frac = float(so4_fr_np[i])
        so4_mass = (
            None
            if so2 is None
            else (so2 * (frac * float(term._so2_to_so4_mass)))
        )
        if so2 is not None:
            _rec_mass(p_dict, gas_name("so2"), so2 * (1.0 - frac))

        if term._sector_policy is None:
            if so4_mass is not None:
                dens = float(term._spec.species_props("so4").density)
                for mode, mf in term._spec.primary_split("so4"):
                    mf_v = so4_mass * float(mf)
                    _rec_mass(p_dict, mass_name("so4", mode.short), mf_v)
                    _rec_mass(
                        p_dict,
                        number_name(mode.short),
                        mf_v * float(mode.number_factor / dens),
                    )
            if bc is not None:
                dens = float(term._spec.species_props("bc").density)
                for mode, mf in term._spec.primary_split("bc"):
                    mf_v = bc * float(mf)
                    _rec_mass(p_dict, mass_name("bc", mode.short), mf_v)
                    _rec_mass(
                        p_dict,
                        number_name(mode.short),
                        mf_v * float(mode.number_factor / dens),
                    )
            if oc is not None:
                dens = float(term._spec.species_props("poa").density)
                for mode, mf in term._spec.primary_split("poa"):
                    mf_v = oc * float(OM_OC_RATIO * mf)
                    _rec_mass(p_dict, mass_name("poa", mode.short), mf_v)
                    _rec_mass(
                        p_dict,
                        number_name(mode.short),
                        mf_v * float(mode.number_factor / dens),
                    )
        else:
            main_class, subset = SECTOR_ROUTING[sector]
            om_oc = float(term._sector_policy.om_oc)
            for species, flx_v, sc_mult in (
                ("so4", so4_mass, 1.0),
                ("bc", bc, 1.0),
                ("oc", oc, om_oc),
            ):
                main_flx = (
                    None
                    if flx_v is None
                    else (flx_v if sc_mult == 1.0 else flx_v * sc_mult)
                )
                sub_flx, sub_cls = None, None
                if subset is not None:
                    sub_name, sub_cls = subset
                    ch_sp = "so2" if species == "so4" else species
                    sub_raw_v = _flx(f"emis_{sub_name}_{ch_sp}")
                    if sub_raw_v is not None:
                        scaled_sub = sub_raw_v * (scale_f * sp_sc[ch_sp])
                        if species == "so4":
                            scaled_sub = scaled_sub * (
                                frac * float(term._so2_to_so4_mass)
                            )
                        sub_flx = (
                            scaled_sub
                            if sc_mult == 1.0
                            else (scaled_sub * sc_mult)
                        )
                        main_flx = (
                            (-sub_flx)
                            if main_flx is None
                            else (main_flx - sub_flx)
                        )
                _emit_ham_cls(
                    p_dict,
                    species,
                    main_flx,
                    main_class,
                    ns_cached_map.get((species, main_class)),
                )
                if sub_flx is not None and sub_cls is not None:
                    _emit_ham_cls(
                        p_dict,
                        species,
                        sub_flx,
                        sub_cls,
                        ns_cached_map.get((species, sub_cls)),
                    )

        if p_dict:
            prof_heights.append(float(inj_h_np[i]))
            prof_sigmas.append(max(float(inj_s_np[i]), float(_MIN_THICKNESS)))
            prof_tr_dicts.append(p_dict)

    if (
        term._sector_policy is not None
        and "biogenic" in term._sector_policy.targets
    ):
        bg_raw = _flx("emis_biogenic_oc")
        if bg_raw is not None:
            bg_dict: dict[int, Any] = {}
            _emit_ham_cls(bg_dict, "oc", bg_raw * scale_f, "biogenic", None)
            if bg_dict:
                prof_heights.append(0.0)
                prof_sigmas.append(float(_MIN_THICKNESS))
                prof_tr_dicts.append(bg_dict)

    for sp, flx_s in sp_emi_accum.items():
        _add_emi_species_mlx(mlx_ctx, dyn_diag, sp, flx_s, ncols)

    for spc, flx_bb in emi_bb_mx.items():
        k_bb = f"emi_bb_{spc}"
        prev_bb = diag_mx.get(k_bb)
        if prev_bb is None:
            if mlx_ctx.get("_emi_reset_done", False):
                diag_mx[k_bb] = flx_bb
            else:
                pj = dyn_diag.get(k_bb)
                diag_mx[k_bb] = (
                    flx_bb
                    if pj is None
                    else (_col_1d_mx(f"prev_{k_bb}", pj, ncols, 0.0) + flx_bb)
                )
        else:
            diag_mx[k_bb] = prev_bb + flx_bb

    if prof_tr_dicts:
        pairs: list[tuple[int, int]] = []
        vecs: list[Any] = []
        for s_idx, pd in enumerate(prof_tr_dicts):
            for t_idx in sorted(pd.keys()):
                pairs.append((s_idx, t_idx))
                vecs.append(pd[t_idx])
        flux_stack_mx = mx.stack(vecs, axis=0)  # (n_pairs, ncols)
        mlx_ctx["_emi_anthro_pack"] = (
            tuple(prof_heights),
            tuple(prof_sigmas),
            tuple(pairs),
            flux_stack_mx,
        )

    return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag


def _get_volc_group_cache(volc: dict[str, Any], ncols: int) -> tuple:
    d_cell_raw = volc["degassing_cell"]
    e_cell_raw = volc["eruption_cell"]
    d_flx_raw = volc["degassing_flux"]
    vid = id(d_cell_raw) ^ id(e_cell_raw) ^ id(d_flx_raw)
    cached = _VOLC_GROUP_CACHE.get(vid)
    if (
        cached is not None
        and cached[0] is d_cell_raw
        and cached[1] is e_cell_raw
        and cached[2] is d_flx_raw
        and cached[3] == ncols
    ):
        return cached[4]

    d_cell_np = np.asarray(d_cell_raw, dtype=np.int32).reshape(-1)
    d_flux_np = np.asarray(d_flx_raw, dtype=np.float32)  # (n_d, nsrc)
    alt_np = np.asarray(volc["degassing_altitude_interface"], dtype=np.float32).reshape(-1)
    u_d_cols, inv_d = np.unique(d_cell_np, return_inverse=True)
    n_u_d = int(u_d_cols.shape[0])
    nsrc = int(d_flux_np.shape[1]) if d_flux_np.ndim == 2 else 0
    u_d_flux = np.zeros((nsrc, n_u_d), dtype=np.float32)
    if n_u_d > 0 and nsrc > 0:
        np.add.at(u_d_flux.T, inv_d, d_flux_np)

    d_slot_np = np.full((ncols,), -1, dtype=np.int32)
    d_slot_np[u_d_cols] = np.arange(n_u_d, dtype=np.int32)

    e_day_np = np.asarray(volc["eruption_day"], dtype=np.int32).reshape(-1)
    e_yr_np = np.asarray(volc["eruption_year"], dtype=np.int32).reshape(-1)
    e_cell_np = np.asarray(e_cell_raw, dtype=np.int32).reshape(-1)
    e_h_np = np.asarray(volc["eruption_height"], dtype=np.float32).reshape(-1)
    e_dep_np = np.asarray(volc["eruption_depth"], dtype=np.float32).reshape(-1)
    e_flx_np = np.asarray(volc["eruption_flux"], dtype=np.float32).reshape(-1)

    data = (
        u_d_cols,
        mx.array(u_d_cols),
        mx.array(u_d_flux),  # (nsrc, n_u_d)
        mx.array(alt_np),
        mx.array(d_slot_np),
        d_slot_np,
        e_day_np,
        e_yr_np,
        e_cell_np,
        e_h_np,
        e_dep_np,
        e_flx_np,
    )
    _VOLC_GROUP_CACHE[vid] = (d_cell_raw, e_cell_raw, d_flx_raw, ncols, data)
    return data


def run_volcanic_emissions_mlx(
    term: Any,
    vec_state: Any,
    acc_u: jax.Array,
    acc_v: jax.Array,
    acc_t: jax.Array,
    acc_q: jax.Array,
    acc_tr_mx: Any,
    stale_in_jax: set[int],
    mlx_ctx: dict[str, Any],
    tr_idx_map: dict[str, int],
    dyn_diag: dict[str, Any],
    forcing: Any,
    mps_dev: Any,
):
    """Compute volcanic degassing + active daily eruptions on compact unique columns."""
    from jcm.physics._mps_staged import get_col_diag_mlx

    if mlx_ctx.get("_emi_volc_pack") is not None:
        acc_tr_mx, dyn_diag = flush_pending_emissions_mlx(
            acc_tr_mx, stale_in_jax, mlx_ctx, dyn_diag, mps_dev
        )
    nlev, ncols = vec_state.temperature.shape
    _ensure_emi_state(mlx_ctx, dyn_diag, ncols)
    volc = (
        getattr(forcing, "volcanic_emissions", None)
        if forcing is not None
        else None
    )
    if volc is None:
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag

    p = term.params.get_value()
    d_scale, e_scale, frac = _cached_emi_pack(
        "volc",
        (p.degassing_scale, p.eruption_scale, p.so4_primary_fraction),
        lambda: (
            _scalar_f(p.degassing_scale),
            _scalar_f(p.eruption_scale),
            _scalar_f(p.so4_primary_fraction),
        ),
    )

    (
        u_d_cols_np,
        u_d_cols_mx,
        u_d_flux_mx,
        alt_mx,
        d_slot_mx,
        d_slot_np,
        e_day_np,
        e_yr_np,
        e_cell_np,
        e_h_np,
        e_dep_np,
        e_flx_np,
    ) = _get_volc_group_cache(volc, ncols)

    z_half_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "height_half").reshape(
        nlev + 1, ncols
    )

    n_u_d = int(u_d_cols_np.shape[0])
    if n_u_d > 0:
        zh_d = mx.take(z_half_mx, u_d_cols_mx, axis=1)  # (nlev+1, n_u_d)
        top = zh_d[:-1, None, :]
        bot = zh_d[1:, None, :]
        lo = alt_mx[None, :-1, None]
        hi = alt_mx[None, 1:, None]
        thick = hi - lo
        ov = mx.maximum(mx.minimum(top, hi) - mx.maximum(bot, lo), 0.0) / thick
        lo2, hi2, thick2 = lo[0], hi[0], thick[0]
        below = mx.maximum(mx.minimum(zh_d[-1:, :], hi2) - lo2, 0.0) / thick2
        above = mx.maximum(hi2 - mx.maximum(zh_d[0:1, :], lo2), 0.0) / thick2
        deg_mid = mx.sum(ov * u_d_flux_mx[None, :, :], axis=1)  # (nlev, n_u_d)
        add_top = mx.sum(above * u_d_flux_mx, axis=0, keepdims=True)
        add_bot = mx.sum(below * u_d_flux_mx, axis=0, keepdims=True)
        degas_u = d_scale * mx.concatenate(
            [deg_mid[0:1] + add_top, deg_mid[1:-1], deg_mid[-1:] + add_bot],
            axis=0,
        )
    else:
        degas_u = mx.zeros((nlev, 0), dtype=mx.float32)

    solar_host = mlx_ctx.get("solar_host")
    if solar_host is not None:
        s_yr, s_day, _ = solar_host
    else:
        solar = forcing.solar
        s_day = int(_scalar_f(solar.day_of_year))
        s_yr = int(_scalar_f(solar.calendar_year))
    act_mask = (e_day_np == s_day) & ((e_yr_np < 0) | (e_yr_np == s_yr))
    act_idx = np.flatnonzero(act_mask)

    if act_idx.size == 0:
        if n_u_d == 0:
            return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag
        v_slot_mx = d_slot_mx
        degas_all_mx = degas_u
        erupt_all_mx = None
        col_deg_sum = mx.sum(degas_u, axis=0)  # (n_u_d,)
        deg_1d_mx = mx.where(
            d_slot_mx >= 0,
            mx.take(col_deg_sum, mx.maximum(d_slot_mx, 0)),
            0.0,
        )
        erp_1d_mx = None
    else:
        act_cells = e_cell_np[act_idx]
        u_all_cols = np.union1d(u_d_cols_np, act_cells).astype(np.int32)
        n_u_all = int(u_all_cols.shape[0])
        v_slot_np = np.full((ncols,), -1, dtype=np.int32)
        v_slot_np[u_all_cols] = np.arange(n_u_all, dtype=np.int32)
        v_slot_mx = mx.array(v_slot_np)

        if n_u_d == n_u_all:
            degas_all_mx = degas_u
        elif n_u_d > 0:
            d_in_all = np.searchsorted(u_all_cols, u_d_cols_np)
            mx.eval(degas_u)
            deg_np = np.zeros((nlev, n_u_all), dtype=np.float32)
            deg_np[:, d_in_all] = np.array(degas_u, copy=False)
            degas_all_mx = mx.array(deg_np)
        else:
            degas_all_mx = mx.zeros((nlev, n_u_all), dtype=mx.float32)

        zh_e = mx.take(z_half_mx, mx.array(act_cells), axis=1)
        cent_mx = mx.array(e_h_np[act_idx])
        dep_mx = mx.array(e_dep_np[act_idx])
        rate_mx = mx.array(e_flx_np[act_idx] * e_scale)
        cdf = 0.5 * mx.erf((zh_e - cent_mx[None, :]) / dep_mx[None, :])
        fr = cdf[:-1] - cdf[1:]
        prof_e = mx.concatenate(
            [
                fr[0:1] + (0.5 - cdf[0:1]),
                fr[1:-1],
                fr[-1:] + (cdf[-1:] + 0.5),
            ],
            axis=0,
        ) * rate_mx[None, :]  # (nlev, n_act)
        mx.eval(degas_all_mx, prof_e)
        erp_np = np.zeros((nlev, n_u_all), dtype=np.float32)
        e_in_all = np.searchsorted(u_all_cols, act_cells)
        np.add.at(erp_np.T, e_in_all, np.array(prof_e, copy=False).T)
        erupt_all_mx = mx.array(erp_np)

        deg_1d = np.zeros((ncols,), dtype=np.float32)
        deg_1d[u_all_cols] = np.sum(np.array(degas_all_mx, copy=False), axis=0)
        erp_1d = np.zeros((ncols,), dtype=np.float32)
        erp_1d[u_all_cols] = np.sum(erp_np, axis=0)
        deg_1d_mx = mx.array(deg_1d)
        erp_1d_mx = mx.array(erp_1d)

    so4_targets_raw = term._sulfate_targets()
    so4_tot_mass_frac = sum(float(mf) for _, mf, _ in so4_targets_raw)
    so2_to_so4 = float(term._so2_to_so4_mass)

    so2_col_mx = float(1.0 - frac) * deg_1d_mx
    if erp_1d_mx is not None:
        so2_col_mx = so2_col_mx + erp_1d_mx
    so4_col_mx = float(frac * so2_to_so4 * so4_tot_mass_frac) * deg_1d_mx
    _add_emi_species_mlx(mlx_ctx, dyn_diag, "so2", so2_col_mx, ncols)
    _add_emi_species_mlx(mlx_ctx, dyn_diag, "so4", so4_col_mx, ncols)

    volc_tr_factors: dict[int, tuple[float, float]] = {}
    g_so2_idx = tr_idx_map.get(gas_name("so2"))
    if g_so2_idx is not None:
        volc_tr_factors[g_so2_idx] = (1.0 - frac, 1.0)
    base_so4_fac = frac * so2_to_so4
    for mode, mf, mp in so4_targets_raw:
        m_fac = base_so4_fac * float(mf)
        n_fac = m_fac / float(mp)
        for t_nm, fv in (
            (mass_name("so4", mode.short), m_fac),
            (number_name(mode.short), n_fac),
        ):
            ti = tr_idx_map.get(t_nm)
            if ti is not None:
                prev_f = volc_tr_factors.get(ti, (0.0, 0.0))
                volc_tr_factors[ti] = (prev_f[0] + fv, prev_f[1])

    if volc_tr_factors:
        mlx_ctx["_emi_volc_pack"] = (
            v_slot_mx,
            degas_all_mx,
            erupt_all_mx,
            tuple(sorted(volc_tr_factors.items())),
        )
    return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag


def _get_flush_emissions_kern(
    n_tr: int,
    nlev: int,
    is_zero: bool,
    sfc_tr_indices: tuple[int, ...],
    n_prof: int,
    anthro_pairs: tuple[tuple[int, int], ...],
    has_volc: bool,
    has_erupt: bool,
    volc_specs: tuple[tuple[int, float, float], ...],
):
    key = (
        "flush_emi_v1",
        n_tr,
        nlev,
        is_zero,
        sfc_tr_indices,
        n_prof,
        anthro_pairs,
        has_volc,
        has_erupt,
        volc_specs,
    )
    kern = _KERN_CACHE.get(key)
    if kern is not None:
        return kern

    sfc_pos_of = {ti: pos for pos, ti in enumerate(sfc_tr_indices)}
    anthro_by_tr: dict[int, list[tuple[int, int]]] = {}
    for pair_pos, (s_idx, ti) in enumerate(anthro_pairs):
        anthro_by_tr.setdefault(ti, []).append((s_idx, pair_pos))
    volc_of = {ti: (df, ef) for ti, df, ef in volc_specs}

    in_names = ["meta_i", "rho", "dz"]
    if not is_zero:
        in_names.append("acc_in")
    if sfc_tr_indices:
        in_names.append("sfc_flux")
    if n_prof > 0:
        in_names.extend(["height_full", "prof_hs", "anthro_flux"])
    if has_volc:
        in_names.extend(["volc_slot", "volc_degas"])
        if has_erupt:
            in_names.append("volc_erupt")

    lines = [
        f"const int NLEV = {nlev};",
        "uint col = thread_position_in_grid.x;",
        "uint ncols = uint(meta_i[0]);",
        "if (col >= ncols) return;",
        "uint ncell = uint(NLEV) * ncols;",
    ]

    if n_prof > 0:
        for s in range(n_prof):
            lines.append(
                f"float h_{s} = prof_hs[{2 * s}]; "
                f"float inv_sig_{s} = prof_hs[{2 * s + 1}]; "
                f"float tot_{s} = 0.0f; float bdiff_{s} = 1.0e38f; int blev_{s} = 0;"
            )
        lines.append("for (int lev = 0; lev < NLEV; ++lev) {")
        lines.append("    uint cell = uint(lev) * ncols + col;")
        lines.append("    float hf = height_full[cell];")
        lines.append("    float dzk = dz[cell];")
        for s in range(n_prof):
            lines.append(f"    float df_{s} = fabs(hf - h_{s});")
            lines.append(
                f"    if (df_{s} < bdiff_{s}) {{ bdiff_{s} = df_{s}; blev_{s} = lev; }}"
            )
            lines.append(f"    float zs_{s} = (hf - h_{s}) * inv_sig_{s};")
            lines.append(f"    tot_{s} += exp(-0.5f * zs_{s} * zs_{s}) * dzk;")
        lines.append("}")
        for s in range(n_prof):
            lines.append(
                f"float inv_tot_{s} = (tot_{s} > 0.0f) ? (1.0f / tot_{s}) : 0.0f;"
            )

    if has_volc:
        lines.append("int vslot = volc_slot[col];")
        lines.append("uint n_u_volc = uint(meta_i[1]);")

    lines.append("for (int lev = 0; lev < NLEV; ++lev) {")
    lines.append("    uint cell = uint(lev) * ncols + col;")
    lines.append("    float dzk = dz[cell];")
    lines.append("    float inv_dm = 1.0f / (rho[cell] * dzk);")
    if n_prof > 0:
        lines.append("    float hf = height_full[cell];")
        for s in range(n_prof):
            lines.append(f"    float zs_{s} = (hf - h_{s}) * inv_sig_{s};")
            lines.append(
                f"    float w_{s} = (tot_{s} > 0.0f) "
                f"? (exp(-0.5f * zs_{s} * zs_{s}) * dzk * inv_tot_{s}) "
                f": ((lev == blev_{s}) ? 1.0f : 0.0f);"
            )
    if has_volc:
        lines.append(
            "    float v_deg = (vslot >= 0) ? volc_degas[uint(lev) * n_u_volc + uint(vslot)] : 0.0f;"
        )
        if has_erupt:
            lines.append(
                "    float v_erp = (vslot >= 0) ? volc_erupt[uint(lev) * n_u_volc + uint(vslot)] : 0.0f;"
            )

    for ti in range(n_tr):
        terms: list[str] = []
        for s_idx, p_pos in anthro_by_tr.get(ti, ()):
            terms.append(f"w_{s_idx} * anthro_flux[{p_pos}u * ncols + col]")
        if ti in volc_of:
            df, ef = volc_of[ti]
            if df != 0.0:
                terms.append(f"{df:.9e}f * v_deg")
            if has_erupt and ef != 0.0:
                terms.append(f"{ef:.9e}f * v_erp")

        has_sfc_t = ti in sfc_pos_of
        s_pos = sfc_pos_of.get(ti, 0)
        idx_expr = f"{ti}u * ncell + cell"

        if not terms and not has_sfc_t:
            if is_zero:
                lines.append(f"    acc_out[{idx_expr}] = 0.0f;")
            else:
                lines.append(f"    acc_out[{idx_expr}] = acc_in[{idx_expr}];")
            continue

        flx_expr = " + ".join(terms) if terms else "0.0f"
        if has_sfc_t:
            if terms:
                flx_expr = (
                    f"(({flx_expr}) + ((lev == (NLEV - 1)) ? sfc_flux[{s_pos}u * ncols + col] : 0.0f))"
                )
            else:
                flx_expr = (
                    f"((lev == (NLEV - 1)) ? sfc_flux[{s_pos}u * ncols + col] : 0.0f)"
                )
        dq_expr = f"({flx_expr}) * inv_dm"
        if is_zero:
            lines.append(f"    acc_out[{idx_expr}] = {dq_expr};")
        else:
            lines.append(f"    acc_out[{idx_expr}] = acc_in[{idx_expr}] + {dq_expr};")

    lines.append("}")
    src = "\n".join(lines)
    digest = hashlib.md5(repr(key).encode()).hexdigest()[:12]
    kern = mx.fast.metal_kernel(
        name=f"jam_flush_emi_{digest}",
        input_names=in_names,
        output_names=["acc_out"],
        header=_HEADER,
        source=src,
    )
    _KERN_CACHE[key] = kern
    return kern


def flush_pending_emissions_mlx(
    acc_tr_mx: Any,
    stale_in_jax: set[int],
    mlx_ctx: dict[str, Any],
    dyn_diag: dict[str, Any],
    mps_dev: Any,
) -> tuple[Any, dict[str, Any]]:
    """Flush all queued MLX emission tendencies and 1-D diagnostics in one pass."""
    from jcm.physics._mps_staged import get_col_diag_mlx

    if not mlx_ctx.pop("emi_pending", False):
        return acc_tr_mx, dyn_diag

    sfc_map: dict[int, Any] = mlx_ctx.pop("_emi_sfc_map", {})
    anthro_pack = mlx_ctx.pop("_emi_anthro_pack", None)
    volc_pack = mlx_ctx.pop("_emi_volc_pack", None)
    diag_mx: dict[str, Any] = mlx_ctx.pop("_emi_diag_1d_mx", {})
    mlx_ctx.pop("_emi_species_seeded", None)
    reset_done = bool(mlx_ctx.pop("_emi_reset_done", False))

    n_tr, nlev, ncols = acc_tr_mx.shape
    has_any_tr = bool(sfc_map or anthro_pack is not None or volc_pack is not None)

    if has_any_tr and n_tr > 0:
        is_zero = bool(mlx_ctx.get("acc_tr_is_zero", False))
        rho_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")
        dz_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "layer_thickness")

        sfc_indices = tuple(sorted(sfc_map.keys()))
        sfc_stack_mx = (
            mx.stack([sfc_map[i] for i in sfc_indices], axis=0)
            if sfc_indices
            else None
        )

        if anthro_pack is not None:
            prof_h, prof_s, anthro_pairs, anthro_flux_mx = anthro_pack
            n_prof = len(prof_h)
            hs_list: list[float] = []
            for h_v, s_v in zip(prof_h, prof_s):
                hs_list.extend([float(h_v), 1.0 / float(s_v)])
            prof_hs_mx = mx.array(hs_list, dtype=mx.float32)
            hf_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "height_full")
        else:
            n_prof = 0
            anthro_pairs = ()
            prof_hs_mx = None
            anthro_flux_mx = None
            hf_mx = None

        if volc_pack is not None:
            v_slot_mx, degas_mx, erupt_mx, volc_items = volc_pack
            has_volc = True
            has_erupt = erupt_mx is not None
            n_u_volc = int(degas_mx.shape[1])
            volc_specs = tuple((ti, df, ef) for ti, (df, ef) in volc_items)
        else:
            has_volc = False
            has_erupt = False
            n_u_volc = 0
            volc_specs = ()
            v_slot_mx = None
            degas_mx = None
            erupt_mx = None

        kern = _get_flush_emissions_kern(
            n_tr=n_tr,
            nlev=nlev,
            is_zero=is_zero,
            sfc_tr_indices=sfc_indices,
            n_prof=n_prof,
            anthro_pairs=anthro_pairs,
            has_volc=has_volc,
            has_erupt=has_erupt,
            volc_specs=volc_specs,
        )
        inputs: list[Any] = [
            mx.array([ncols, n_u_volc], dtype=mx.int32),
            rho_mx,
            dz_mx,
        ]
        if not is_zero:
            inputs.append(acc_tr_mx)
        if sfc_stack_mx is not None:
            inputs.append(sfc_stack_mx)
        if n_prof > 0:
            inputs.extend([hf_mx, prof_hs_mx, anthro_flux_mx])
        if has_volc:
            inputs.extend([v_slot_mx, degas_mx])
            if has_erupt:
                inputs.append(erupt_mx)

        gx = ((ncols + 255) // 256) * 256
        (acc_tr_mx,) = kern(
            inputs=inputs,
            grid=(gx, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_tr, nlev, ncols)],
            output_dtypes=[mx.float32],
        )
        mlx_ctx["acc_tr_is_zero"] = False

        touched: set[int] = set(sfc_indices)
        touched.update(ti for _, ti in anthro_pairs)
        touched.update(ti for ti, _, _ in volc_specs)
        stale_in_jax.update(touched)

    if diag_mx:
        mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
        if reset_done and mlx_out3d_accum is not None:
            z_mx = mx.zeros((ncols,), dtype=mx.float32)
            emi_18_mx = mx.stack(
                [diag_mx.get(k, z_mx) for k in EMI_DEFER_KEYS], axis=0
            )
            prev_emi = mlx_out3d_accum.get("emi_1d")
            mlx_out3d_accum["emi_1d"] = (
                emi_18_mx if prev_emi is None else (prev_emi + emi_18_mx)
            )
            if not mlx_ctx.get("materialize_final_carry", False):
                return acc_tr_mx, dyn_diag
        d_keys = tuple(diag_mx.keys())
        d_stack_mx = mx.stack([diag_mx[k] for k in d_keys], axis=0)
        mx.eval(d_stack_mx)
        d_stack_j = jax.device_put(np.array(d_stack_mx, copy=False), mps_dev)
        unpacked_j = _get_unpack_1d_jit(len(d_keys))(d_stack_j)
        updates = {k: unpacked_j[idx] for idx, k in enumerate(d_keys)}
        dyn_diag = {**dyn_diag, **updates}

    return acc_tr_mx, dyn_diag
