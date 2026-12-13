"""``TracerVerticalDiffusion`` — implicit turbulent mixing of tracers.

ECHAM's vdiff diffuses every tracer with the heat exchange coefficient
(``cfh``, the ``pxtte`` update in ``mo_vdiff_solver``) and CAM likewise
diffuses all constituents; jcm's TTE-TKE term solves only its fixed
8-variable block (u, v, T, q, qc, qi, TKE, TTE), so until now nothing in
the physics mixed aerosol or gas tracers vertically at all — the dycore
was the sole transporter (#602 item 2). This term closes that gap
generically: an unconditionally stable backward-Euler diffusion of an
explicit tracer list, using the ``kh`` exchange-coefficient profile the
TTE-TKE term publishes in the ``vertical_diffusion`` diagnostic.

Default ECHAM tracer transport precedes vertical diffusion, so it reads
the previous step's kh profile from the carry. A composition without vdiff can supply a
carry profile; a zero profile makes this term a no-op. Boundaries are
zero-flux: the surface exchange is dry
deposition's job, and emission injection is the emission terms' job, so
this term is pure interior mixing and conserves each tracer's column mass
exactly.

The solve is one batched Thomas algorithm over the stacked tracers (two
``lax.scan`` sweeps over levels), so cost is independent of how many
tracers ride along.
"""

from __future__ import annotations

import functools
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import tree_math
from flax import nnx

from jcm.physics.physics_term import PhysicsTerm
from jcm.physics_interface import PhysicsTendency, working_tracers

#: Physical floor on the layer mass [kg/m²] in divisions (a 1e-3 kg/m²
#: layer is far thinner than any real grid); keeps the guarded-division
#: VJPs clear of the float32 squared-underflow window.
_DM_FLOOR = 1.0e-3


@functools.lru_cache(maxsize=8)
def _get_vdiff_prep_jit(tracer_names: tuple[str, ...]):
    @jax.jit
    def _prep(state_tracers, run_tracers, temp_ref, kh, rho, dz, dt):
        z = jnp.zeros_like(temp_ref)
        qs = []
        for nm in tracer_names:
            base = state_tracers.get(nm, z)
            rt = run_tracers.get(nm) if run_tracers is not None else None
            if rt is not None and jnp.ndim(rt) == jnp.ndim(base):
                qs.append(base + dt * rt)
            else:
                qs.append(base)
        q = jnp.stack(qs, axis=0)
        env = jnp.stack([kh, rho, dz], axis=0)
        return q, env

    return _prep


@functools.lru_cache(maxsize=8)
def _get_vdiff_unpack_jit(tracer_names: tuple[str, ...]):
    @jax.jit
    def _unpack(dq, temp_ref):
        z = jnp.zeros_like(temp_ref)
        tends = {nm: dq[i] for i, nm in enumerate(tracer_names)}
        return z, tends

    return _unpack


@functools.lru_cache(maxsize=8)
def _get_vdiff_stacked_prep_jit(k_len: int):
    @jax.jit
    def _prep(state_sub_tup, acc_sub_tup, kh, rho, dz, dt):
        q = jnp.stack(
            [state_sub_tup[k] + dt * acc_sub_tup[k] for k in range(k_len)],
            axis=0,
        )
        env = jnp.stack([kh, rho, dz], axis=0)
        return q, env

    return _prep


@functools.lru_cache(maxsize=8)
def _get_vdiff_stacked_add_jit(k_len: int):
    @jax.jit
    def _add(acc_sub_tup, dq):
        return tuple(acc_sub_tup[k] + dq[k] for k in range(k_len))

    return _add


@jax.jit
def _vdiff_env_only_jit(kh, rho, dz):
    return jnp.stack([kh, rho, dz], axis=0)


@tree_math.struct
class TracerDiffusionParameters:
    """Tunable knob for tracer turbulent mixing (differentiable)."""

    diffusion_scale: jnp.ndarray   # multiplies the exchange coefficient

    @classmethod
    def default(cls) -> "TracerDiffusionParameters":
        return cls(diffusion_scale=jnp.asarray(1.0))


def diffuse_tracers_implicit(
    q: jnp.ndarray,             # (K, nlev, ncols) tracer stack
    kh: jnp.ndarray,            # (nlev, ncols) interface exchange coefficient [m²/s]
    air_density: jnp.ndarray,   # (nlev, ncols)
    layer_thickness: jnp.ndarray,  # (nlev, ncols) [m]
    dt: jnp.ndarray,
) -> jnp.ndarray:
    """Backward-Euler vertical diffusion of a tracer stack.

    ``kh`` is laid out as the TTE-TKE term publishes it
    (``VerticalDiffusionData.kh``): row ``k`` is the interface *below* full
    level ``k`` (between levels ``k`` and ``k + 1``, as ECHAM keeps ``zcfh``)
    and the last row, the surface's, is not read. Interface conductances
    ``g = ρ·K/Δz`` [kg/m²/s] take that interface's ``K`` and the arithmetic
    means of the two layers' density and thickness; zero-flux at top and
    bottom. The implicit
    operator is in flux form, so each tracer's column integral
    ``Σ q·ρ·Δz`` is conserved to solver round-off for ANY ``K·Δt``, and
    the solution is positivity-preserving (an M-matrix). Returns the
    post-diffusion stack.
    """
    dm = air_density * layer_thickness
    k_int = kh[:-1]
    rho_int = 0.5 * (air_density[:-1] + air_density[1:])
    dz_int = 0.5 * (layer_thickness[:-1] + layer_thickness[1:])
    g_int = rho_int * k_int / dz_int                     # (nlev-1, ncols)

    zero_row = jnp.zeros_like(g_int[:1])
    g_up = jnp.concatenate([zero_row, g_int], axis=0)    # g_{k-1/2}
    g_dn = jnp.concatenate([g_int, zero_row], axis=0)    # g_{k+1/2}
    dm_safe = jnp.maximum(dm, _DM_FLOOR)
    alpha = dt * g_up / dm_safe
    gamma = dt * g_dn / dm_safe

    a = -alpha                       # sub-diagonal (coupling to k-1)
    b = 1.0 + alpha + gamma          # diagonal
    c = -gamma                       # super-diagonal (coupling to k+1)

    # Thomas forward sweep over levels; carries are the modified
    # super-diagonal (ncols,) and RHS (K, ncols).
    def forward(carry, xs):
        c_prev, d_prev = carry
        a_k, b_k, c_k, d_k = xs
        denom = b_k - a_k * c_prev
        c_new = c_k / denom
        d_new = (d_k - a_k[jnp.newaxis] * d_prev) / denom[jnp.newaxis]
        return (c_new, d_new), (c_new, d_new)

    d0 = jnp.moveaxis(q, 1, 0)                            # (nlev, K, ncols)
    _unroll = max(a.shape[0], 1) if jax.default_backend() == "mps" else 1
    (_, _), (c_mod, d_mod) = jax.lax.scan(
        forward,
        (jnp.zeros_like(a[0]), jnp.zeros_like(d0[0])),
        (a, b, c, d0),
        unroll=_unroll,
    )

    def backward(x_next, xs):
        c_k, d_k = xs
        x_k = d_k - c_k[jnp.newaxis] * x_next
        return x_k, x_k

    _, x_rev = jax.lax.scan(
        backward,
        jnp.zeros_like(d0[0]),
        (c_mod, d_mod),
        reverse=True,
        unroll=_unroll,
    )
    return jnp.moveaxis(x_rev, 0, 1)                      # (K, nlev, ncols)


class TracerVerticalDiffusion(PhysicsTerm):
    """Implicit turbulent vertical mixing of an explicit tracer list."""

    name: ClassVar[str] = "tracer_vertical_diffusion"
    category: ClassVar[str] = "tracer_transport"
    requires: ClassVar[tuple[str, ...]] = (
        "air_density", "layer_thickness",
    )
    provides: ClassVar[tuple[str, ...]] = ()
    # ``"vertical_diffusion"``: a DELIBERATE cross-step read, documented in
    # the module docstring above ("Default ECHAM tracer transport precedes
    # vertical diffusion, so it reads the previous step's kh profile from
    # the carry") — this term runs upstream of ``TteTkeVerticalDiffusion``
    # in the default ``echam_physics`` order (jax-gcm#673).
    optional_requires: ClassVar[tuple[str, ...]] = ("vertical_diffusion",)

    def __init__(
        self,
        tracer_names: tuple[str, ...],
        params: TracerDiffusionParameters | None = None,
    ):
        """Hold the tracer list and params."""
        if not tracer_names:
            raise ValueError(
                "TracerVerticalDiffusion needs a non-empty tracer list."
            )
        self._tracer_names = tuple(tracer_names)
        self.params = nnx.Param(
            params or TracerDiffusionParameters.default()
        )

    def _call_mps_concrete(
        self, state, diagnostics, vd: Any, params: TracerDiffusionParameters
    ):
        from jcm.physics.vertical_diffusion import _tracer_vdiff_metal

        if vd is None:
            zeros = jnp.zeros_like(state.temperature)
            tracer_tends = {nm: zeros for nm in self._tracer_names}
            tendency = PhysicsTendency(
                u_wind=zeros,
                v_wind=zeros,
                temperature=zeros,
                specific_humidity=zeros,
                tracers=tracer_tends,
            )
            return tendency, diagnostics

        dt = float(diagnostics.get("_dt_seconds", 1800.0))
        diff_scale = float(np.asarray(params.diffusion_scale))
        run = diagnostics.get("_tendency_run")
        run_tracers = run.get("tracers") if isinstance(run, dict) else None

        q_in, env_in = _get_vdiff_prep_jit(self._tracer_names)(
            state.tracers,
            run_tracers,
            state.temperature,
            vd.kh,
            diagnostics["air_density"],
            diagnostics["layer_thickness"],
            jnp.float32(dt),
        )
        params_f = np.array([dt, diff_scale], dtype=np.float32)
        dq = _tracer_vdiff_metal.run_tracer_vdiff_metal(q_in, env_in, params_f)
        zeros, tracer_tends = _get_vdiff_unpack_jit(self._tracer_names)(
            dq, state.temperature
        )
        tendency = PhysicsTendency(
            u_wind=zeros,
            v_wind=zeros,
            temperature=zeros,
            specific_humidity=zeros,
            tracers=tracer_tends,
        )
        return tendency, diagnostics

    def _call_mps_stacked(
        self,
        vec_state,
        state_tr_tup,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        acc_tr_list,
        tracer_keys: tuple[str, ...],
        tr_idx_map: dict[str, int],
        dyn_diag: dict,
        dt_seconds: float,
        band_config: Any,
        forcing,
        terrain,
    ):
        del vec_state, tracer_keys, band_config, forcing, terrain
        vd = dyn_diag.get("vertical_diffusion")
        if vd is None or not all(nm in tr_idx_map for nm in self._tracer_names):
            return None
        from jcm.physics.vertical_diffusion import _tracer_vdiff_metal

        if not _tracer_vdiff_metal.is_available():
            return None

        params = self.params.get_value()
        idx_tuple = tuple(tr_idx_map[nm] for nm in self._tracer_names)
        k_len = len(idx_tuple)
        state_sub = tuple(state_tr_tup[i] for i in idx_tuple)
        acc_sub = tuple(acc_tr_list[i] for i in idx_tuple)
        dt_f = float(dt_seconds)
        diff_scale = float(np.asarray(params.diffusion_scale))
        q_in, env_in = _get_vdiff_stacked_prep_jit(k_len)(
            state_sub,
            acc_sub,
            vd.kh,
            dyn_diag["air_density"],
            dyn_diag["layer_thickness"],
            jnp.float32(dt_f),
        )
        params_f = np.array([dt_f, diff_scale], dtype=np.float32)
        dq = _tracer_vdiff_metal.run_tracer_vdiff_metal(q_in, env_in, params_f)
        new_sub = _get_vdiff_stacked_add_jit(k_len)(acc_sub, dq)
        for pos, i in enumerate(idx_tuple):
            acc_tr_list[i] = new_sub[pos]
        return acc_u, acc_v, acc_t, acc_q, acc_tr_list, dyn_diag

    def _call_mps_mlx(
        self,
        *,
        vec_state,
        state_tr_mx,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        acc_tr_mx,
        stale_in_jax,
        mlx_ctx,
        tr_idx_map,
        dyn_diag,
        dt_seconds,
        forcing,
        terrain,
        mps_dev,
    ):
        del vec_state, mlx_ctx, forcing, terrain, mps_dev
        vd = dyn_diag.get("vertical_diffusion")
        if vd is None or not all(nm in tr_idx_map for nm in self._tracer_names):
            return None
        from jcm.physics.vertical_diffusion import _tracer_vdiff_metal

        if not _tracer_vdiff_metal.is_available():
            return None
        import mlx.core as mx
        from jcm.physics._mps_staged import (
            accum_tracer_dq_mlx,
            gather_working_tracers_mlx,
        )

        params = self.params.get_value()
        idx_tuple = tuple(tr_idx_map[nm] for nm in self._tracer_names)
        dt_f = float(dt_seconds)
        diff_scale = float(np.asarray(params.diffusion_scale))
        env_in = _vdiff_env_only_jit(
            vd.kh, dyn_diag["air_density"], dyn_diag["layer_thickness"]
        )
        q_mx = gather_working_tracers_mlx(
            state_tr_mx, acc_tr_mx, idx_tuple, dt_f, floor_zero=False
        )
        env_mx = _tracer_vdiff_metal._as_f32_mx(env_in)
        params_mx = mx.array(np.array([dt_f, diff_scale], dtype=np.float32))
        dq_mx = _tracer_vdiff_metal.run_tracer_vdiff_mlx(q_mx, env_mx, params_mx)
        acc_tr_mx = accum_tracer_dq_mlx(acc_tr_mx, dq_mx, idx_tuple)
        stale_in_jax.update(idx_tuple)
        mx.eval(acc_tr_mx)
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag

    def __call__(self, state, diagnostics, forcing, terrain):
        params = self.params.get_value()
        vd = diagnostics.get("vertical_diffusion")
        if (
            jax.default_backend() == "mps"
            and not isinstance(state.temperature, jax.core.Tracer)
            and state.temperature.dtype == jnp.float32
            and state.temperature.ndim == 2
            and not any(
                isinstance(x, jax.core.Tracer)
                for x in jax.tree_util.tree_leaves(
                    (
                        state,
                        params,
                        vd.kh if vd is not None else None,
                        diagnostics.get("air_density"),
                        diagnostics.get("layer_thickness"),
                        diagnostics.get("_dt_seconds"),
                    )
                )
            )
        ):
            from jcm.physics.vertical_diffusion import _tracer_vdiff_metal

            if _tracer_vdiff_metal.is_available():
                return self._call_mps_concrete(state, diagnostics, vd, params)

        zeros = jnp.zeros_like(state.temperature)
        if vd is None:
            # First step / no vdiff scheme composed: nothing to mix with.
            tracer_tends = {nm: zeros for nm in self._tracer_names}
        else:
            dt = diagnostics.get("_dt_seconds", 1800.0)
            # Surface emissions precede mixing. Mix their current-step mass
            # before removal, as ECHAM's vdiff surface-source RHS does.
            view = working_tracers(state, diagnostics)
            q = jnp.stack([
                view.get(nm, zeros) for nm in self._tracer_names
            ])
            q_new = diffuse_tracers_implicit(
                q,
                params.diffusion_scale * jnp.maximum(vd.kh, 0.0),
                diagnostics["air_density"],
                diagnostics["layer_thickness"],
                dt,
            )
            dq = (q_new - q) / dt
            tracer_tends = {
                nm: dq[k] for k, nm in enumerate(self._tracer_names)
            }

        tendency = PhysicsTendency(
            u_wind=jnp.zeros_like(state.u_wind),
            v_wind=jnp.zeros_like(state.v_wind),
            temperature=jnp.zeros_like(state.temperature),
            specific_humidity=jnp.zeros_like(state.specific_humidity),
            tracers=tracer_tends,
        )
        return tendency, diagnostics
