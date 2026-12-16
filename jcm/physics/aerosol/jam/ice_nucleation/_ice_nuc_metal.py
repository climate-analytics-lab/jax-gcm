"""Coalesced Apple Silicon Metal kernel for ECHAM-HAM aerosol ice-nucleation setup.

Computes the eight ``HeterogeneousFreezingAerosol`` fields plus ``cirrus_aerosol_number``
(``papnx``) directly on MLX-resident tracers, ``_jam_state`` (``r_wet``, ``number``),
and ``_jam_activation`` (``number_frac``, ``cdncact``, ``air_density``) with zero
JAX<->MLX copies of the 7-mode aerosol state or 19 aerosol tracers.
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from jcm.physics.aerosol.jam.ice_nucleation.ham_freezing import HamFreezingClasses
from jcm.physics.aerosol.jam.population import ModalAerosolSpec
from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name
from jcm.physics.clouds.lohmann_2m.types import HeterogeneousFreezingAerosol

try:
    import mlx.core as mx

    _MLX_AVAILABLE = bool(mx.metal.is_available())
except Exception:  # noqa: BLE001
    mx = None  # type: ignore[assignment]
    _MLX_AVAILABLE = False

_KERNEL_CACHE: dict[tuple, Any] = {}
_UNPACK_CACHE: dict[bool, Any] = {}
_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def is_available() -> bool:
    """Return True when the MLX Metal runtime is available."""
    return _MLX_AVAILABLE


def _get_unpack_jit(has_cirrus: bool):
    fn = _UNPACK_CACHE.get(has_cirrus)
    if fn is not None:
        return fn

    @jax.jit
    def _unpack(out_j):
        fa = HeterogeneousFreezingAerosol(
            dust_soluble=out_j[0],
            dust_insoluble_accumulation=out_j[1],
            dust_insoluble_coarse=out_j[2],
            bc_soluble=out_j[3],
            bc_insoluble=out_j[4],
            wet_radius_insoluble_aitken=out_j[5],
            wet_radius_insoluble_accumulation=out_j[6],
            wet_radius_insoluble_coarse=out_j[7],
        )
        papnx = out_j[8] if has_cirrus else None
        return fa, papnx

    _UNPACK_CACHE[has_cirrus] = _unpack
    return _unpack


def _build_kernel_source(
    spec: ModalAerosolSpec,
    classes: HamFreezingClasses,
    tr_idx_map: dict[str, int],
) -> tuple[str, int]:
    has_cirrus = spec.cirrus_aerosol_modes is not None
    n_out = 9 if has_cirrus else 8
    mode_idx = {m.short: i for i, m in enumerate(spec.modes)}

    lines = [
        "const float ZEPS = 2.22044605e-16f;",
        "uint c = thread_position_in_grid.x;",
        "uint ncell = uint(meta_i[0]);",
        "if (c >= ncell) return;",
        "float dt = params_f[0];",
        "float num_scale = params_f[1];",
        "float rho = rho_in[c];",
        "float cdnc = cdnc_in[c];",
        "auto rd_wtr = [&](uint ti) -> float {",
        "    uint off = ti * ncell + c;",
        "    return max(state_tr[off] + dt * acc_tr[off], 0.0f);",
        "};",
        "auto frac_fn = [&](float n, float tot) -> float {",
        "    float den = tot + ZEPS;",
        "    return (n < den) ? (n / den) : 1.0f;",
        "};",
        "float n_du_sol = 0.0f;",
        "float n_bc_sol = 0.0f;",
    ]

    for short in classes.soluble:
        m = spec.mode(short)
        mi = mode_idx[short]
        has_du = "du" in m.species
        has_bc = "bc" in m.species
        if not (has_du or has_bc):
            continue
        lines.append("{")
        lines.append(
            f"    float act_n = num_frac[{mi}u * ncell + c] * max(jam_mx[(5u * {len(spec.modes)}u + {mi}u) * ncell + c], 0.0f) * rho * num_scale;"
        )
        den_terms = []
        for sp in m.species:
            ti = tr_idx_map[mass_name(sp, short)]
            w_val = 1000.0 / float(spec.species_props(sp).density)
            lines.append(f"    float m_{sp} = {w_val:.9e}f * rd_wtr({ti}u);")
            den_terms.append(f"m_{sp}")
        lines.append(f"    float den = {' + '.join(den_terms)};")
        if has_du:
            lines.append("    float r_du = (den > ZEPS) ? (m_du / den) : 0.0f;")
            lines.append(
                "    if (r_du >= ZEPS) n_du_sol += powr(r_du, 2.0f / 3.0f) * act_n;"
            )
        if has_bc:
            lines.append("    float r_bc = (den > ZEPS) ? (m_bc / den) : 0.0f;")
            lines.append(
                "    if (r_bc >= ZEPS) n_bc_sol += powr(r_bc, 2.0f / 3.0f) * act_n;"
            )
        lines.append("}")

    lines.append("float n_insol = 0.0f;")
    insol_num_vars: dict[str, str] = {}
    for m in spec.modes:
        if not m.soluble:
            ti = tr_idx_map[number_name(m.short)]
            vname = f"num_{m.short}"
            insol_num_vars[m.short] = vname
            lines.append(f"float {vname} = rd_wtr({ti}u);")
            lines.append(f"n_insol += {vname} * rho;")

    def emit_insol(var_out: str, short: str | None, target_sp: str) -> None:
        if short is None or target_sp not in spec.mode(short).species:
            lines.append(f"float {var_out} = 0.0f;")
            return
        m = spec.mode(short)
        lines.append(f"float {var_out} = 0.0f;")
        lines.append("{")
        den_terms = []
        for sp in m.species:
            ti = tr_idx_map[mass_name(sp, short)]
            lines.append(f"    float m_{sp} = rd_wtr({ti}u);")
            den_terms.append(f"m_{sp}")
        lines.append(f"    float den = {' + '.join(den_terms)};")
        lines.append(
            f"    float r_sp = (den > ZEPS) ? (m_{target_sp} / den) : 0.0f;"
        )
        lines.append(
            f"    if (r_sp >= ZEPS) {var_out} = powr(r_sp, 2.0f / 3.0f) * {insol_num_vars[short]} * rho;"
        )
        lines.append("}")

    emit_insol("n_bc_ki", classes.insoluble_aitken, "bc")
    emit_insol("n_du_ai", classes.insoluble_accumulation, "du")
    emit_insol("n_du_ci", classes.insoluble_coarse, "du")

    n_modes = len(spec.modes)

    def rwet_expr(short: str | None) -> str:
        if short is None:
            return "0.0f"
        mi = mode_idx[short]
        return f"jam_mx[(1u * {n_modes}u + {mi}u) * ncell + c]"

    lines.extend(
        [
            "out_ice[0u * ncell + c] = frac_fn(n_du_sol, cdnc);",
            "out_ice[1u * ncell + c] = frac_fn(n_du_ai, n_insol);",
            "out_ice[2u * ncell + c] = frac_fn(n_du_ci, n_insol);",
            "out_ice[3u * ncell + c] = frac_fn(n_bc_sol, cdnc);",
            "out_ice[4u * ncell + c] = frac_fn(n_bc_ki, n_insol);",
            f"out_ice[5u * ncell + c] = {rwet_expr(classes.insoluble_aitken)};",
            f"out_ice[6u * ncell + c] = {rwet_expr(classes.insoluble_accumulation)};",
            f"out_ice[7u * ncell + c] = {rwet_expr(classes.insoluble_coarse)};",
        ]
    )
    if has_cirrus:
        c_terms = [
            f"max(jam_mx[(5u * {n_modes}u + {mode_idx[sh]}u) * ncell + c], 0.0f)"
            for sh in (spec.cirrus_aerosol_modes or ())
        ]
        c_sum = " + ".join(c_terms) if c_terms else "0.0f"
        lines.append(f"float pascs = max({c_sum}, 1.0e7f);")
        lines.append("out_ice[8u * ncell + c] = rho * pascs;")

    return "\n".join(lines), n_out


def run_ice_nucleation_mlx(
    *,
    spec: ModalAerosolSpec,
    classes: HamFreezingClasses,
    tr_idx_map: dict[str, int],
    state_tr_mx: Any,
    acc_tr_mx: Any,
    jam_mx: Any,
    num_frac_mx: Any,
    rho_mx: Any,
    cdnc_mx: Any,
    dt_f: float,
    num_scale_f: float,
    mps_dev: Any,
    skip_jax_unpack: bool = False,
) -> tuple[Any, HeterogeneousFreezingAerosol | None, jax.Array | None]:
    """Run ``IceNucleation`` in MLX and return ``(out_ice_mx, freezing_aerosol, papnx)``."""
    _, nlev, ncols = state_tr_mx.shape
    ncell = nlev * ncols
    tr_sig = tuple(sorted(tr_idx_map.items()))
    # Each entry holds the spec it was built from: a freed spec's id can be
    # reused by another population, whose kernel source differs.
    key = (id(spec), classes, tr_sig)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None and cached[0] is not spec:
        cached = None
    if cached is None:
        src, n_out = _build_kernel_source(spec, classes, tr_idx_map)
        kern = mx.fast.metal_kernel(
            name=f"jam_ice_nuc_m{len(spec.modes)}_o{n_out}",
            input_names=[
                "meta_i",
                "params_f",
                "state_tr",
                "acc_tr",
                "jam_mx",
                "num_frac",
                "rho_in",
                "cdnc_in",
            ],
            output_names=["out_ice"],
            header=_HEADER,
            source=src,
        )
        cached = (spec, kern, n_out)
        _KERNEL_CACHE[key] = cached
    _, kern, n_out = cached

    meta_i = mx.array([ncell], dtype=mx.int32)
    params_f = mx.array([float(dt_f), float(num_scale_f)], dtype=mx.float32)
    gx = ((ncell + 255) // 256) * 256
    (out_ice_mx,) = kern(
        inputs=[
            meta_i,
            params_f,
            state_tr_mx,
            acc_tr_mx,
            jam_mx,
            num_frac_mx,
            rho_mx,
            cdnc_mx,
        ],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_out, nlev, ncols)],
        output_dtypes=[mx.float32],
    )
    if skip_jax_unpack:
        return out_ice_mx, None, None

    mx.eval(out_ice_mx)
    out_j = jax.device_put(np.array(out_ice_mx, copy=False), mps_dev)
    fa, papnx = _get_unpack_jit(n_out == 9)(out_j)
    return out_ice_mx, fa, papnx
