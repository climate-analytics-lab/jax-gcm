"""``SlinnDryDeposition`` — turbulent/Brownian dry removal at the surface.

Per-mode non-gravitational deposition velocity (resistance-in-series) applied
to the aerosol in the lowest model layer, published into the AeroCom
``dry_*`` ledger alongside gravitational settling. The friction velocity is
read from the ``vertical_diffusion`` diagnostic's ``surface_friction_velocity``,
which the TTE-TKE term derives from the unified surface momentum exchange
coefficient (u*² = |U|·⟨CM·|U|⟩), so it is consistent with the surface stress
and the vdiff damping. Default ECHAM aerosol removal precedes vertical
diffusion, so it reads the previous step's friction velocity from the carry.
A fallback allows the standalone column harness without vertical diffusion. The aerodynamic resistance uses a neutral log-law; a
Monin-Obukhov stability correction is a future refinement (the diagnostic does
not yet carry a usable surface ``L``).

Mirrors ``mo_hammoz_drydep``.
"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import jax
import jax.numpy as jnp
import tree_math
from flax import nnx

from jcm.physics.aerosol.jam.drydep.resistances import deposition_velocity
from jcm.physics.aerosol.jam.cloud_borne_store import (
    CARRY_KEY,
    carry_mode,
    mirror_names,
)
from jcm.physics.aerosol.jam.microphysics.mam4_data import MAM4_SPEC
from jcm.physics.aerosol.jam.population import ModalAerosolSpec
from jcm.physics.aerosol.jam.sedimentation.sedi_term import stokes_velocity
from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics_interface import PhysicsTendency


_DRYDEP_PARAM_CACHE: dict[tuple[int, ...], tuple[tuple[object, ...], tuple[float, float, float, float]]] = {}


def _get_drydep_scalars(params: object) -> tuple[float, float, float, float]:
    import numpy as np

    refs = (params.u_star_default, params.z_ref, params.z0, params.acc_scale)  # type: ignore[attr-defined]
    key = tuple(id(v) for v in refs)
    cached = _DRYDEP_PARAM_CACHE.get(key)
    if cached is not None and all(a is b for a, b in zip(cached[0], refs)):
        return cached[1]

    def _sf(x: object) -> float:
        return (
            float(x)
            if isinstance(x, (int, float, np.number))
            else float(np.asarray(x))
        )

    vals = (_sf(refs[0]), _sf(refs[1]), _sf(refs[2]), _sf(refs[3]))
    if len(_DRYDEP_PARAM_CACHE) >= 8:
        _DRYDEP_PARAM_CACHE.clear()
    _DRYDEP_PARAM_CACHE[key] = (refs, vals)
    return vals


@tree_math.struct
class DryDepParameters:
    """Tunable knobs for dry deposition (differentiable)."""

    z_ref: jnp.ndarray            # reference height [m]
    z0: jnp.ndarray               # roughness length [m]
    u_star_default: jnp.ndarray   # fallback friction velocity [m/s]
    # Multiplies the surface-collection (non-gravitational) deposition
    # velocity of the accumulation modes -- the ones whose ``AerosolMode.name``
    # starts with ``"accum"`` (MAM4 ``accum``; M7 ``accumulation_soluble`` and
    # ``accumulation_insoluble``) -- for both moments and both phases. It does
    # NOT touch gravitational settling, which is ``StokesSedimentation``'s,
    # nor the other modes.
    acc_scale: jnp.ndarray = dataclasses.field(
        default_factory=lambda: jnp.asarray(1.0))

    @classmethod
    def default(cls) -> "DryDepParameters":
        return cls(
            z_ref=jnp.asarray(10.0),
            z0=jnp.asarray(1.0e-4),
            u_star_default=jnp.asarray(0.3),
            acc_scale=jnp.asarray(1.0),
        )


class SlinnDryDeposition(PhysicsTerm):
    """Surface dry deposition of interstitial aerosol tracers."""

    name: ClassVar[str] = "jam_dry_deposition"
    category: ClassVar[str] = "aerosol_drydep"
    requires: ClassVar[tuple[str, ...]] = (
        "_jam_state", "air_density", "layer_thickness", "pressure_full",
    )
    provides: ClassVar[tuple[str, ...]] = ()
    # Read in ``_u_star`` (module docstring): a cross-step read of last
    # step's TTE-TKE friction velocity -- this term runs in the pre-cloud
    # aerosol block, upstream of ``TteTkeVerticalDiffusion`` in the default
    # ``echam_physics`` order; falls back to a neutral-drag estimate when
    # absent (``_u_star``'s ``else`` branch).
    optional_requires: ClassVar[tuple[str, ...]] = ("vertical_diffusion",)

    def __init__(
        self,
        params: DryDepParameters | None = None,
        *,
        spec: ModalAerosolSpec | None = None,
        split_fluxes: bool = False,
    ):
        """Hold params and the population.

        ``split_fluxes`` also publishes the per-species surface-collection
        flux ``turb_dry_<species>``, the part of ``dry_<species>`` that is
        not gravitational settling (``echam_physics(
        jam_split_deposition_fluxes=...)``); off, nothing extra is published.
        """
        self.params = nnx.Param(params or DryDepParameters.default())
        self._spec = spec or MAM4_SPEC
        self._split_fluxes = bool(split_fluxes)
        if carry_mode(self._spec):
            # In carry mode the store term must run upstream each step
            # (name-set fixing + vertical mixing); requiring its key makes
            # _validate_ordering enforce that, instead of apply_updates
            # silently seeding an unmixed, unmanaged dict.
            self.requires = (*type(self).requires, CARRY_KEY)

    def _u_star(self, diagnostics, ncols, params):
        if "vertical_diffusion" in diagnostics:
            return diagnostics["vertical_diffusion"].surface_friction_velocity
        return jnp.full((ncols,), params.u_star_default)

    def _velocity(self, r, v_grav, u_star, t, p, rho, *, mode, moment, params, terrain):
        return deposition_velocity(
            r, v_grav, u_star, t, p, rho,
            geom_std_dev=mode.geom_std_dev, moment=moment,
            z_ref=params.z_ref, z0=params.z0,
        )

    def __call__(self, state, diagnostics, forcing, terrain):
        params = self.params.get_value()
        aer = diagnostics["_jam_state"]
        air_density = diagnostics["air_density"]
        dz = diagnostics["layer_thickness"]
        pressure = diagnostics["pressure_full"]
        temperature = state.temperature
        nlev, ncols = temperature.shape

        dt = diagnostics.get("_dt_seconds", 1800.0)
        u_star = self._u_star(diagnostics, ncols, params)        # (ncols,)
        t_sfc = temperature[-1]
        p_sfc = pressure[-1]
        rho_sfc = air_density[-1]
        dz_sfc = dz[-1]

        # ``state.tracers`` is empty during ``Model.get_empty_data``'s
        # structural probe; fall back to zeros there (real runs have every
        # declared tracer seeded).
        zeros = jnp.zeros_like(state.temperature)
        zero_sfc = jnp.zeros_like(t_sfc)
        dm_sfc = rho_sfc * dz_sfc
        is_carry = carry_mode(self._spec)
        cb_set = frozenset(mirror_names(self._spec)) if is_carry else frozenset()
        cb_carry = dict(diagnostics.get(CARRY_KEY) or {}) if is_carry else {}
        run = diagnostics.get("_tendency_run")
        run_tr = (run.get("tracers") or {}) if isinstance(run, dict) else {}

        # Operator splitting at the bottom layer only: evaluate ``q[-1]`` in 1-D
        # rather than materialising 3-D ``split_view`` and 3-D flux integrals.
        def _q_sfc_and_dtype(nm: str):
            if is_carry and nm in cb_set:
                base = cb_carry.get(nm)
                if base is None:
                    return zero_sfc, temperature.dtype
                return jnp.maximum(base[-1], 0.0), base.dtype
            base = state.tracers.get(nm)
            base_sfc = zero_sfc if base is None else base[-1]
            q_dt = temperature.dtype if base is None else base.dtype
            r_tr = run_tr.get(nm)
            if r_tr is not None:
                base_sfc = base_sfc + dt * r_tr[-1]
            return jnp.maximum(base_sfc, 0.0), q_dt

        from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
            DEPOSITED_SPECIES,
            SPLIT_SPECIES,
            _species_of,
        )
        sp_totals: dict[str, jnp.ndarray] = {}
        turb_dry_du = jnp.zeros_like(air_density[0])
        tracer_tends: dict[str, jnp.ndarray] = {}
        for i, mode in enumerate(self._spec.modes):
            r_sfc = aer.r_wet[i, -1]
            # Number and mass ride different moments of the mode, so both the
            # settling and the size-dependent Brownian/impaction terms differ
            # between them. CAM calls its deposition-velocity routine once per
            # moment for exactly this reason (``aero_model.F90:740-747``,
            # ``jvlc=1`` number / ``jvlc=2`` mass).
            removed_frac_by_moment = {}
            for moment in (0, 3):
                v_grav = stokes_velocity(
                    r_sfc, aer.rho[i, -1], t_sfc, p_sfc,
                    geom_std_dev=mode.geom_std_dev, moment=moment,
                    aspherical=mode.short == "cor",
                )
                v_dep = self._velocity(
                    r_sfc, v_grav, u_star, t_sfc, p_sfc, rho_sfc,
                    mode=mode, moment=moment, params=params, terrain=terrain,
                )
                if mode.name.startswith("accum"):
                    v_dep = v_dep * params.acc_scale.astype(v_dep.dtype)
                loss_rate = v_dep / dz_sfc  # [1/s] applied to bottom layer
                removed_frac_by_moment[moment] = -jnp.expm1(-loss_rate * dt)

            named_moments = [(0, number_name(mode.short))] + [
                (3, mass_name(sp, mode.short)) for sp in mode.species
            ]
            if self._spec.cloud_borne:
                named_moments += [
                    (0, number_name(mode.short, cloud_borne=True))
                ] + [
                    (3, mass_name(sp, mode.short, cloud_borne=True))
                    for sp in mode.species
                ]
            for moment, nm in named_moments:
                q_sfc, q_dtype = _q_sfc_and_dtype(nm)
                tend_sfc = (-(removed_frac_by_moment[moment] * q_sfc) / dt).astype(q_dtype)
                flx_sfc = -(tend_sfc * dm_sfc)
                sp = _species_of(nm)
                if sp is not None and sp in DEPOSITED_SPECIES:
                    sp_totals[sp] = (
                        sp_totals[sp] + flx_sfc if sp in sp_totals else flx_sfc
                    )
                if nm.startswith(("m_du_", "mc_du_")):
                    turb_dry_du = turb_dry_du + flx_sfc

                if is_carry and nm in cb_set:
                    prev_cb = cb_carry.get(nm)
                    if prev_cb is None:
                        prev_cb = jnp.zeros_like(zeros, dtype=q_dtype)
                    cb_carry[nm] = prev_cb.at[-1].add(dt * tend_sfc)
                else:
                    tracer_tends[nm] = jnp.zeros_like(zeros, dtype=q_dtype).at[-1].set(
                        tend_sfc
                    )

        out_diag = dict(diagnostics)
        if is_carry:
            out_diag[CARRY_KEY] = cb_carry

        tendency = PhysicsTendency(
            u_wind=jnp.zeros_like(state.u_wind),
            v_wind=jnp.zeros_like(state.v_wind),
            temperature=jnp.zeros_like(state.temperature),
            specific_humidity=jnp.zeros_like(state.specific_humidity),
            tracers=tracer_tends,
        )
        zero_2d = jnp.zeros_like(air_density[0])
        for sp in DEPOSITED_SPECIES:
            dkey = f"dry_{sp}"
            prev = out_diag.get(dkey)
            if prev is None:
                prev = zero_2d
            out_diag[dkey] = prev + sp_totals.get(sp, zero_2d)
        if self._split_fluxes:
            for sp in SPLIT_SPECIES:
                tkey = f"turb_dry_{sp}"
                prev = out_diag.get(tkey)
                if prev is None:
                    prev = zero_2d
                out_diag[tkey] = prev + sp_totals.get(sp, zero_2d)
        out_diag["turb_dry_du"] = turb_dry_du
        return tendency, out_diag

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
        del forcing
        jam_mx = mlx_ctx.get("jam_mx")
        if (
            type(self) not in (SlinnDryDeposition, CAMDryDeposition)
            or self._spec.cloud_borne
            or carry_mode(self._spec)
            or jam_mx is None
            or vec_state.temperature.ndim != 2
        ):
            return None

        dry_names: list[str] = []
        for mode in self._spec.modes:
            dry_names.append(number_name(mode.short))
            for sp in mode.species:
                dry_names.append(mass_name(sp, mode.short))
        if not dry_names or not all(nm in tr_idx_map for nm in dry_names):
            return None

        import mlx.core as mx
        import numpy as np
        from jcm.physics._mps_staged import (
            accum_surface_dq_mlx,
            get_col_diag_mlx,
            jax_to_mx,
        )
        from jcm.physics.aerosol.jam.emissions._emissions_metal import (
            DRY_DEFER_KEYS,
            _get_unpack_1d_jit,
        )
        from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
            DEPOSITED_SPECIES,
            SPLIT_SPECIES,
        )

        dt_f = float(dt_seconds)
        ncols = int(state_tr_mx.shape[2])
        dry_idx = tuple(tr_idx_map[nm] for nm in dry_names)
        params = self.params.get_value()

        tp_mx = mlx_ctx.get("tp_mx")
        if tp_mx is not None:
            t_sfc = tp_mx[0, -1, :]
            p_sfc = tp_mx[1, -1, :]
        else:
            t_sfc = jax_to_mx(vec_state.temperature)[-1, :]
            p_sfc = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_full")[-1, :]
        rho_sfc = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")[-1, :]
        dz_sfc = get_col_diag_mlx(mlx_ctx, dyn_diag, "layer_thickness")[-1, :]

        u_star_def_f, z_ref_f, z0_f, acc_scale_f = _get_drydep_scalars(params)
        vdiff = dyn_diag.get("vertical_diffusion")
        if vdiff is not None:
            u_star = jax_to_mx(vdiff.surface_friction_velocity).reshape(ncols)
            if u_star.dtype != mx.float32:
                u_star = u_star.astype(mx.float32)
        else:
            u_star = mx.full((ncols,), u_star_def_f, dtype=mx.float32)

        is_cam = isinstance(self, CAMDryDeposition)
        if is_cam:
            frac_raw = self._fractions.get_value()
            fmask_in = getattr(terrain, "fmask", None)
            frac_cache = getattr(self, "_mps_frac_mx_cache", None)
            if (
                frac_cache is not None
                and frac_cache[0] is frac_raw
                and frac_cache[1] is fmask_in
                and frac_cache[2] == ncols
            ):
                frac_mx = frac_cache[3]
            else:
                frac_np = np.asarray(frac_raw, dtype=np.float32)
                if fmask_in is not None and bool(
                    np.all(np.array(fmask_in, copy=False) == 0)
                ):
                    frac_np = np.broadcast_to(
                        np.eye(11, dtype=np.float32)[6, :, None], (11, ncols)
                    ).copy()
                elif frac_np.shape[1] == 1 and ncols > 1:
                    frac_np = np.broadcast_to(frac_np, (11, ncols)).copy()
                frac_mx = mx.array(frac_np)
                mx.eval(frac_mx)
                object.__setattr__(
                    self,
                    "_mps_frac_mx_cache",
                    (frac_raw, fmask_in, ncols, frac_mx),
                )
        else:
            frac_mx = None

        tend_sfc_mx, dry_24_mx = _run_drydep_sfc_kern_mlx(
            spec=self._spec,
            is_cam=is_cam,
            split_fluxes=bool(self._split_fluxes),
            dry_idx=dry_idx,
            dry_names=tuple(dry_names),
            state_tr_mx=state_tr_mx,
            acc_tr_mx=acc_tr_mx,
            jam_mx=jam_mx,
            t_sfc=t_sfc,
            p_sfc=p_sfc,
            rho_sfc=rho_sfc,
            dz_sfc=dz_sfc,
            u_star=u_star,
            frac_mx=frac_mx,
            dt_f=dt_f,
            z_ref_f=z_ref_f,
            z0_f=z0_f,
            acc_scale_f=acc_scale_f,
        )
        acc_tr_mx = accum_surface_dq_mlx(acc_tr_mx, tend_sfc_mx, dry_idx)
        stale_in_jax.update(dry_idx)

        z_1d_mx = mx.zeros((ncols,), dtype=mx.float32)
        present_dry_keys: set[str] = {f"dry_{sp}" for sp in DEPOSITED_SPECIES} | {
            "turb_dry_du"
        }
        if self._split_fluxes:
            present_dry_keys.update(f"turb_dry_{sp}" for sp in SPLIT_SPECIES)

        mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
        if bool(mlx_ctx.get("flux_reset_done", False)) and mlx_out3d_accum is not None:
            prev_dry = mlx_out3d_accum.get("dry_1d")
            mlx_out3d_accum["dry_1d"] = (
                dry_24_mx if prev_dry is None else (prev_dry + dry_24_mx)
            )
            if not mlx_ctx.get("materialize_final_carry", False):
                return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag
            sedi_map = mlx_ctx.pop("_sedi_final_map_mx", {})
            sedi_24_mx = (
                mx.stack([sedi_map.get(k, z_1d_mx) for k in DRY_DEFER_KEYS], axis=0)
                if sedi_map
                else mx.zeros_like(dry_24_mx)
            )
            comb_mx = sedi_24_mx + dry_24_mx
            mx.eval(acc_tr_mx, comb_mx)
            comb_j = jax.device_put(np.array(comb_mx, copy=False), mps_dev)
            comb_tup = _get_unpack_1d_jit(len(DRY_DEFER_KEYS))(comb_j)
            present_keys = set(sedi_map.keys()) | present_dry_keys
            flux_updates = {
                k: comb_tup[idx_k]
                for idx_k, k in enumerate(DRY_DEFER_KEYS)
                if k in present_keys
            }
            return (
                acc_u,
                acc_v,
                acc_t,
                acc_q,
                acc_tr_mx,
                {**dyn_diag, **flux_updates},
            )

        mx.eval(acc_tr_mx, dry_24_mx)
        upd_j = jax.device_put(np.array(dry_24_mx, copy=False), mps_dev)
        upd_tup = _get_unpack_1d_jit(len(DRY_DEFER_KEYS))(upd_j)
        flux_updates = {}
        for idx_k, k in enumerate(DRY_DEFER_KEYS):
            if k not in present_dry_keys:
                continue
            if k == "turb_dry_du":
                flux_updates[k] = upd_tup[idx_k]
            else:
                prev_j = dyn_diag.get(k)
                flux_updates[k] = (
                    upd_tup[idx_k] if prev_j is None else (prev_j + upd_tup[idx_k])
                )
        return (
            acc_u,
            acc_v,
            acc_t,
            acc_q,
            acc_tr_mx,
            {**dyn_diag, **flux_updates},
        )


_DRYDEP_SFC_CACHE: dict[tuple, object] = {}


def _run_drydep_sfc_kern_mlx(
    *,
    spec: ModalAerosolSpec,
    is_cam: bool,
    split_fluxes: bool,
    dry_idx: tuple[int, ...],
    dry_names: tuple[str, ...],
    state_tr_mx,
    acc_tr_mx,
    jam_mx,
    t_sfc,
    p_sfc,
    rho_sfc,
    dz_sfc,
    u_star,
    frac_mx,
    dt_f: float,
    z_ref_f: float,
    z0_f: float,
    acc_scale_f: float,
):
    import hashlib
    import math
    import mlx.core as mx
    import jcm.constants as c
    from jcm.physics.aerosol.jam.emissions._emissions_metal import DRY_DEFER_KEYS
    from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
        DEPOSITED_SPECIES,
        SPLIT_SPECIES,
        _species_of,
    )

    _, nlev, ncols = (int(d) for d in state_tr_mx.shape)
    n_modes = len(spec.modes)
    k_dry = len(dry_idx)
    mfp_c = math.sqrt(math.pi * float(c.r_universal) / (2.0 * float(c.m_air)))
    grav_f = float(c.grav)
    ak_6pi = float(c.ak / (6.0 * math.pi))

    key = (
        "drydep_kern_v1",
        id(spec),
        nlev,
        n_modes,
        is_cam,
        split_fluxes,
        dry_idx,
        dry_names,
        mfp_c,
        grav_f,
        ak_6pi,
    )
    kern = _DRYDEP_SFC_CACHE.get(key)
    if kern is None:
        key_pos = {k: idx for idx, k in enumerate(DRY_DEFER_KEYS)}
        acc_exprs: dict[int, list[str]] = {}
        mode_lines: list[str] = []
        pos = 0
        for i_m, mode in enumerate(spec.modes):
            ln_s = math.log(float(mode.geom_std_dev))
            rf3 = math.exp(3.0 * ln_s * ln_s)
            sdrag = 0.8 if mode.short == "cor" else 1.0
            v_fac = (2.0 * grav_f / 9.0) * math.exp(2.0 * ln_s * ln_s) * sdrag
            is_acc_m = mode.name.startswith("accum")
            m_lines = [
                f"float r_b_{i_m} = min(jam_in[uint((1 * {n_modes} + {i_m}) * NLEV + (NLEV - 1)) * ncols + col], 25.0e-6f);",
                f"float rhop_{i_m} = jam_in[uint((2 * {n_modes} + {i_m}) * NLEV + (NLEV - 1)) * ncols + col];",
            ]
            for mom, r_fac in ((0, 1.0), (3, rf3)):
                tag = f"{i_m}_{mom}"
                m_lines.append(f"float r_{tag} = r_b_{i_m} * {r_fac:.9e}f;")
                m_lines.append(f"float rs_{tag} = max(r_{tag}, 1.0e-10f);")
                m_lines.append(f"float kn_{tag} = mfp / rs_{tag};")
                m_lines.append(
                    f"float cc_{tag} = 1.0f + kn_{tag} * (1.257f + 0.4f * exp(-1.1f / max(kn_{tag}, 1.0e-12f)));"
                )
                m_lines.append(
                    f"float vg_{tag} = {v_fac:.9e}f * rhop_{i_m} * (r_{tag} * r_{tag}) * cc_{tag} * inv_mu;"
                )
                m_lines.append(
                    f"float diff_{tag} = ({ak_6pi:.9e}f * t_s * cc_{tag}) / (mu * rs_{tag});"
                )
                m_lines.append(f"float sc_{tag} = nu / diff_{tag};")
                if is_cam:
                    m_lines.append(
                        f"float vdep_{tag} = cam_vdep(rs_{tag}, r_{tag}, vg_{tag}, sc_{tag}, u_c, nu, ra, frac_in, col, ncols, {grav_f:.9e}f);"
                    )
                else:
                    m_lines.append(
                        f"float st_{tag} = vg_{tag} * (u_c * u_c) / ({grav_f:.9e}f * nu);"
                    )
                    m_lines.append(
                        f"float cond_{tag} = u_c * (rsqrt(sc_{tag}) + pow(10.0f, -3.0f / max(st_{tag}, 1.0e-6f)));"
                    )
                    m_lines.append(f"float rb_{tag} = 1.0f / max(cond_{tag}, 1.0e-12f);")
                    m_lines.append(f"float vdep_{tag} = 1.0f / (ra + rb_{tag});")
                if is_acc_m:
                    m_lines.append(f"vdep_{tag} *= acc_scale;")
                m_lines.append(f"float ldt_{tag} = max((vdep_{tag} / dz_s) * dt, 0.0f);")
                m_lines.append(
                    f"float rem_{tag} = (ldt_{tag} < 0.01f) ? (ldt_{tag} * (1.0f - ldt_{tag} * (0.5f - ldt_{tag} * (1.0f / 6.0f)))) : (1.0f - exp(-ldt_{tag}));"
                )

            entries = [(0, number_name(mode.short))] + [
                (3, mass_name(sp, mode.short)) for sp in mode.species
            ]
            for mom, nm in entries:
                tag = f"{i_m}_{mom}"
                tr_i = dry_idx[pos]
                m_lines.append(
                    f"float q_{pos} = max(state_tr[{tr_i}u * ncell + bot_c] + dt * acc_tr[{tr_i}u * ncell + bot_c], 0.0f);"
                )
                m_lines.append(f"float tnd_{pos} = -(rem_{tag} * q_{pos}) * inv_dt;")
                m_lines.append(f"tend_out[{pos}u * ncols + col] = tnd_{pos};")
                sp = _species_of(nm)
                is_du = nm.startswith(("m_du_", "mc_du_"))
                if (sp is not None and sp in DEPOSITED_SPECIES) or is_du:
                    m_lines.append(f"float flx_{pos} = -(tnd_{pos} * dm_s);")
                    if sp is not None and sp in DEPOSITED_SPECIES:
                        acc_exprs.setdefault(key_pos[f"dry_{sp}"], []).append(
                            f"flx_{pos}"
                        )
                        if split_fluxes and sp in SPLIT_SPECIES:
                            acc_exprs.setdefault(
                                key_pos[f"turb_dry_{sp}"], []
                            ).append(f"flx_{pos}")
                    if is_du:
                        acc_exprs.setdefault(key_pos["turb_dry_du"], []).append(
                            f"flx_{pos}"
                        )
                pos += 1
            mode_lines.extend(m_lines)

        dry_writes = []
        for row_i in range(len(DRY_DEFER_KEYS)):
            terms = acc_exprs.get(row_i)
            expr = (" + ".join(terms)) if terms else "0.0f"
            dry_writes.append(f"dry_out[{row_i}u * ncols + col] = {expr};")

        cam_helper = """
        inline float cam_vdep(
            float r_safe, float r_m, float vg, float sc, float u_c, float nu, float ra,
            const device float* frac_in, uint col, uint ncols, float grav
        ) {
            const float GAMMA[11] = {0.56f, 0.54f, 0.54f, 0.56f, 0.56f, 0.56f, 0.50f, 0.54f, 0.54f, 0.54f, 0.54f};
            const float ALPHA[11] = {1.5f, 1.2f, 1.2f, 0.8f, 1.0f, 0.8f, 100.0f, 50.0f, 2.0f, 1.2f, 50.0f};
            const float COLL[11] = {0.01f, 0.0035f, 0.0035f, 0.0051f, 0.002f, 0.005f, -1.0f, -1.0f, 0.01f, 0.0035f, -1.0f};
            const int WET[11] = {0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0};
            float sum_v = 0.0f;
            float st_wat = vg * (u_c * u_c) / (grav * nu);
            for (int c_i = 0; c_i < 11; ++c_i) {
                float fr = frac_in[uint(c_i) * ncols + col];
                if (fr == 0.0f) continue;
                bool hc = COLL[c_i] > 0.0f;
                float pc = max(COLL[c_i], 1.0e-12f);
                float st = hc ? ((vg * u_c) / (grav * pc)) : st_wat;
                float interc = hc ? (2.0f * (r_m / pc) * (r_m / pc)) : 0.0f;
                float imp_r = st / (ALPHA[c_i] + st);
                float imp = imp_r * imp_r;
                float stick = (WET[c_i] != 0) ? 1.0f : max(exp(-sqrt(max(st, 1.0e-30f))), 1.0e-10f);
                float rb = 1.0f / max(3.0f * u_c * stick * (pow(sc, -GAMMA[c_i]) + interc + imp), 1.0e-12f);
                sum_v += fr / (ra + rb + ra * rb * vg);
            }
            return sum_v;
        }
        """ if is_cam else ""

        in_names = [
            "meta_i",
            "params_f",
            "state_tr",
            "acc_tr",
            "jam_in",
            "t_in",
            "p_in",
            "rho_in",
            "dz_in",
            "ustar_in",
        ] + (["frac_in"] if is_cam else [])

        body_s = "\n        ".join(mode_lines + dry_writes)
        src = f"""
            const int NLEV = {nlev};
            uint col = thread_position_in_grid.x;
            uint ncols = uint(meta_i[0]);
            if (col >= ncols) return;

            uint ncell = uint(NLEV) * ncols;
            uint bot_c = uint(NLEV - 1) * ncols + col;

            float dt = params_f[0];
            float inv_dt = 1.0f / dt;
            float log_zr_k = params_f[1];
            float acc_scale = params_f[2];

            float t_s = t_in[col];
            float p_s = p_in[col];
            float rho_s = rho_in[col];
            float dz_s = dz_in[col];
            float dm_s = rho_s * dz_s;
            float u_c = max(ustar_in[col], 1.0e-3f);
            float ra = log_zr_k / u_c;

            float sq_t = sqrt(t_s);
            float mu = 1.458e-6f * (t_s * sq_t) / (t_s + 110.4f);
            float inv_mu = 1.0f / mu;
            float nu = mu / rho_s;
            float mfp = (mu / p_s) * ({mfp_c:.9e}f * sq_t);

            {body_s}
        """
        digest = hashlib.md5(repr(key).encode()).hexdigest()[:10]
        kern = mx.fast.metal_kernel(
            name=f"jam_drydep_sfc_{digest}",
            input_names=in_names,
            output_names=["tend_out", "dry_out"],
            header="#include <metal_stdlib>\nusing namespace metal;\n" + cam_helper,
            source=src,
        )
        _DRYDEP_SFC_CACHE[key] = kern

    inputs = [
        mx.array([ncols], dtype=mx.int32),
        mx.array(
            [dt_f, float(math.log(z_ref_f / z0_f) / 0.4), acc_scale_f],
            dtype=mx.float32,
        ),
        state_tr_mx,
        acc_tr_mx,
        jam_mx,
        t_sfc,
        p_sfc,
        rho_sfc,
        dz_sfc,
        u_star,
    ] + ([frac_mx] if is_cam else [])
    gx = ((ncols + 255) // 256) * 256
    return kern(
        inputs=inputs,
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(k_dry, ncols), (len(DRY_DEFER_KEYS), ncols)],
        output_dtypes=[mx.float32, mx.float32],
    )


def _get_drydep_sfc_jit(
    *,
    spec: ModalAerosolSpec,
    is_cam: bool,
    split_fluxes: bool,
    has_vdiff: bool,
    has_fmask: bool,
    dry_idx: tuple[int, ...],
    dry_names: tuple[str, ...],
):
    key = (
        id(spec),
        is_cam,
        split_fluxes,
        has_vdiff,
        has_fmask,
        dry_idx,
        dry_names,
    )
    fn = _DRYDEP_SFC_CACHE.get(key)
    if fn is not None:
        return fn

    from jcm.physics.aerosol.jam.drydep.resistances import (
        cam_collection_velocity,
    )
    from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
        DEPOSITED_SPECIES,
        SPLIT_SPECIES,
        _species_of,
    )

    @jax.jit
    def _run_sfc(
        params,
        fractions_in,
        fmask_in,
        q_sfc_all,
        jam_sfc_2x7,
        temperature,
        pressure_full,
        air_density,
        dz,
        u_star_in,
        dt,
        prev_fluxes,
    ):
        rho_sfc = air_density[-1]
        dz_sfc = dz[-1]
        dm_sfc = rho_sfc * dz_sfc
        t_sfc = temperature[-1]
        p_sfc = pressure_full[-1]
        u_star = (
            u_star_in
            if has_vdiff
            else jnp.full((rho_sfc.shape[0],), params.u_star_default)
        )

        if is_cam:
            fractions = (
                jnp.where(
                    jnp.all(fmask_in == 0),
                    jnp.eye(11, dtype=fractions_in.dtype)[6, :, None],
                    fractions_in,
                )
                if has_fmask
                else fractions_in
            )
        else:
            fractions = None

        r_wet_sfc = jam_sfc_2x7[0]
        rho_p_sfc = jam_sfc_2x7[1]
        tend_rows = []
        sp_totals = {}
        turb_dry_du = jnp.zeros_like(rho_sfc)
        pos = 0
        for i, mode in enumerate(spec.modes):
            r_sfc = r_wet_sfc[i]
            rho_p = rho_p_sfc[i]
            rem_by_mom = {}
            for moment in (0, 3):
                v_grav = stokes_velocity(
                    r_sfc,
                    rho_p,
                    t_sfc,
                    p_sfc,
                    geom_std_dev=mode.geom_std_dev,
                    moment=moment,
                    aspherical=mode.short == "cor",
                )
                if is_cam:
                    v_dep = cam_collection_velocity(
                        r_sfc,
                        v_grav,
                        u_star,
                        t_sfc,
                        p_sfc,
                        rho_sfc,
                        fractions,
                        geom_std_dev=mode.geom_std_dev,
                        moment=moment,
                        z_ref=params.z_ref,
                        z0=params.z0,
                    )
                else:
                    v_dep = deposition_velocity(
                        r_sfc,
                        v_grav,
                        u_star,
                        t_sfc,
                        p_sfc,
                        rho_sfc,
                        geom_std_dev=mode.geom_std_dev,
                        moment=moment,
                        z_ref=params.z_ref,
                        z0=params.z0,
                    )
                if mode.name.startswith("accum"):
                    v_dep = v_dep * params.acc_scale.astype(v_dep.dtype)
                rem_by_mom[moment] = -jnp.expm1(-(v_dep / dz_sfc) * dt)

            entries = [(0, number_name(mode.short))] + [
                (3, mass_name(sp, mode.short)) for sp in mode.species
            ]
            for moment, nm in entries:
                q_sfc = q_sfc_all[dry_idx[pos]]
                pos += 1
                tend_sfc = -(rem_by_mom[moment] * q_sfc) / dt
                tend_rows.append(tend_sfc)
                flx_sfc = -(tend_sfc * dm_sfc)
                sp = _species_of(nm)
                if sp is not None and sp in DEPOSITED_SPECIES:
                    sp_totals[sp] = (
                        sp_totals[sp] + flx_sfc if sp in sp_totals else flx_sfc
                    )
                if nm.startswith(("m_du_", "mc_du_")):
                    turb_dry_du = turb_dry_du + flx_sfc

        tend_stack = jnp.stack(tend_rows, axis=0)
        zero_2d = jnp.zeros_like(rho_sfc)
        out = dict(prev_fluxes)
        for sp in DEPOSITED_SPECIES:
            dkey = f"dry_{sp}"
            out[dkey] = out.get(dkey, zero_2d) + sp_totals.get(sp, zero_2d)
        if split_fluxes:
            for sp in SPLIT_SPECIES:
                tkey = f"turb_dry_{sp}"
                out[tkey] = out.get(tkey, zero_2d) + sp_totals.get(sp, zero_2d)
        out["turb_dry_du"] = turb_dry_du
        return tend_stack, out

    _DRYDEP_SFC_CACHE[key] = _run_sfc
    return _run_sfc


class CAMDryDeposition(SlinnDryDeposition):
    """CAM land-cover collection with the host's neutral surface resistance.

    All eleven source classes are prescribed, conservatively remapped to
    the model grid at construction. Aquaplanet terrain explicitly selects
    all water. This is surface collection only; settling remains separate.
    """

    def __init__(self, params: DryDepParameters | None = None, *,
                 spec: ModalAerosolSpec | None = None,
                 split_fluxes: bool = False):
        """Hold host resistance parameters and coordinate-dependent cover."""
        super().__init__(params, spec=spec, split_fluxes=split_fluxes)
        self._fractions = nnx.Variable(jnp.eye(11)[6, :, None])

    def cache_coords(self, coords):
        from pathlib import Path
        import numpy as np
        import xarray as xr
        from jcm.data.regridding import build_regridder, nearest_index
        path = Path(__file__).resolve().parents[4] / "data/bc/cam_landuse.nc"
        with xr.open_dataset(path) as ds:
            horizontal = coords.horizontal
            lon = np.asarray(horizontal.longitudes)
            lat = np.asarray(horizontal.latitudes)
            # A column and point-grid host have geographic coordinates but
            # no global quadrature or rectilinear cell edges. Never request
            # those attributes just to select a local inventory mixture.
            if (getattr(horizontal, "total_wavenumbers", None) is not None
                    and lon.ndim == lat.ndim == 1 and min(lon.size, lat.size) > 1):
                remap = build_regridder(ds.lon.values, ds.lat.values,
                                       np.ones((ds.sizes["lat"], ds.sizes["lon"])), lon, lat)
                fractions = remap(ds.fraction_landuse.values).reshape(11, -1)
            else:
                # Point-grid hosts have no rectilinear cell edges. Use the
                # nearest inventory class mixture at each physical point.
                sx, sy = np.meshgrid(ds.lon.values, ds.lat.values)
                index = nearest_index(sy.ravel(), sx.ravel(),
                                      np.rad2deg(lat).ravel(), np.rad2deg(lon).ravel())
                fractions = ds.fraction_landuse.values.reshape(11, -1)[:, index]
        # CAM normalizes AFTER remapping, because the raw inventory's PFT
        # and lake/wetland/urban cover can overlap. Normalizing each source
        # cell first would change the coarse-grid area-weighted mixture.
        fractions /= fractions.sum(axis=0, keepdims=True)
        self._fractions = nnx.Variable(jnp.asarray(fractions, dtype=jnp.float32))

    def _velocity(self, r, v_grav, u_star, t, p, rho, *, mode, moment, params, terrain):
        from jcm.physics.aerosol.jam.drydep.resistances import cam_collection_velocity
        fractions = self._fractions.get_value()
        # The prescribed land-use map is the CAM input, independent of the
        # dynamical terrain. A flat all-ocean experiment must not inherit it.
        mask = getattr(terrain, "fmask", None)
        if mask is not None:
            fractions = jnp.where(jnp.all(mask == 0), jnp.eye(11)[6, :, None], fractions)
        return cam_collection_velocity(
            r, v_grav, u_star, t, p, rho, fractions,
            geom_std_dev=mode.geom_std_dev, moment=moment,
            z_ref=params.z_ref, z0=params.z0,
        )
