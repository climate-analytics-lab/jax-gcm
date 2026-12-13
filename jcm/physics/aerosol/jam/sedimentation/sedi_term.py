"""``StokesSedimentation`` — gravitational settling of interstitial aerosol.

Stokes settling velocity per mode (with Cunningham slip correction) from the
``_jam_state`` wet radius and particle density, transported between vertical
layers by a donor-cell (first-order upwind) scheme. Mass leaving the lowest
layer is the sedimentation flux to the surface (a sink from the column).
Cloud-borne tracers do not sediment here — they follow the hydrometeors.

Mirrors ``mo_hammoz_sedimentation`` / ``mo_ham_sedimentation``.
"""

from __future__ import annotations

import math
from typing import ClassVar

import jax
import jax.numpy as jnp
import tree_math
from flax import nnx

from jcm.physics.aerosol.jam.microphysics.mam4_data import MAM4_SPEC
from jcm.physics.aerosol.jam.population import ModalAerosolSpec
from jcm.physics.aerosol.jam.removal_split import split_view
from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics_interface import PhysicsTendency

# Constants are read through the module alias and never bound with
# ``from jcm.constants import grav``: a from-import captures the float at
# import time, so a later ``set_constants`` override (another planet, a
# sensitivity study, gradient calibration) would silently never reach this
# scheme while the dynamics used the new value (#772).
import jcm.constants as c


_SEDI_SCALE_CACHE: dict[int, tuple[object, float]] = {}


def _get_sedi_vel_scale_f(vs_obj: object) -> float:
    import numpy as np

    key = id(vs_obj)
    cached = _SEDI_SCALE_CACHE.get(key)
    if cached is not None and cached[0] is vs_obj:
        return cached[1]
    val = (
        float(vs_obj)
        if isinstance(vs_obj, (int, float, np.number))
        else float(np.asarray(vs_obj))
    )
    if len(_SEDI_SCALE_CACHE) >= 8:
        _SEDI_SCALE_CACHE.clear()
    _SEDI_SCALE_CACHE[key] = (vs_obj, val)
    return val


@tree_math.struct
class SedParameters:
    """Tunable knobs for sedimentation (differentiable)."""

    velocity_scale: jnp.ndarray   # multiplies the settling velocity

    @classmethod
    def default(cls) -> "SedParameters":
        return cls(velocity_scale=jnp.asarray(1.0))


def air_viscosity(temperature: jnp.ndarray) -> jnp.ndarray:
    """Dynamic viscosity of air [Pa·s] (Sutherland's law)."""
    return 1.458e-6 * temperature ** 1.5 / (temperature + 110.4)


# Upper bound on the settling radius [m]. HAMMOZ ``mo_ham_sedimentation``
# (lines 178–191) caps the count/mass median *diameter* at 50 µm before the
# Stokes velocity so a runaway κ-Köhler wet-growth tail (sea salt at high RH)
# can't drive an unphysically large fall speed. 50 µm diameter → 25 µm radius.
_R_WET_MAX = 25.0e-6


def moment_radius(
    r_wet: jnp.ndarray, *, geom_std_dev: float, moment: int
) -> jnp.ndarray:
    """Radius representing ``moment`` of a lognormal mode [m].

    Every size-dependent removal process — settling, Brownian diffusion,
    impaction — has to be evaluated at the radius carrying the moment being
    removed, or the mass moment inherits the number moment's rate. CAM
    computes this once per moment and uses it throughout
    (``aero_model.F90:1577``, ``radius_moment``).

    ``r_wet`` is the number-median radius, so ``moment=0`` returns it
    unchanged and ``moment=3`` returns the volume/mass-median radius. The
    cap is applied first, matching CAM's ``min(50e-6, radius_part)``.
    """
    return jnp.minimum(r_wet, _R_WET_MAX) * math.exp(
        moment * math.log(geom_std_dev) ** 2)


def stokes_velocity(
    r_wet: jnp.ndarray,
    rho_p: jnp.ndarray,
    temperature: jnp.ndarray,
    pressure: jnp.ndarray,
    *,
    geom_std_dev: float,
    moment: int,
    aspherical: bool = False,
) -> jnp.ndarray:
    """Bulk Stokes settling velocity [m/s] of one lognormal mode.

    ``v = (2 g ρ_p r² C_c) / (9 μ)`` is the single-particle velocity. A mode
    is a distribution, not a particle, so the velocity that transports a
    given moment of it is the velocity at that moment's median radius:
    ``moment=0`` for the number mixing ratio, ``moment=3`` for mass. Since
    ``v ∝ r²`` the two differ by ``exp(6 ln²σ)`` — a factor of 8 at σ = 1.8 —
    so settling mass at the count-median velocity leaves the sink an order of
    magnitude too weak. The shortfall also grows as particles grow, which
    suppresses the ``r²`` feedback that should arrest their growth.

    Mirrors CAM's ``modal_aero_depvel_part`` (``aero_model.F90:1577-1596``):
    the moment-median radius, plus ``dispersion`` — the moment-independent
    broadening of the bulk velocity over the distribution's width. jcm's
    ``r_wet`` is the number-median radius where CAM passes the volume-mean
    one, so CAM's ``exp((moment-1.5)·ln²σ)`` becomes ``exp(moment·ln²σ)``.

    Args:
        r_wet: Wet number-median radius [m], optionally with a leading mode
            axis. Capped at :data:`_R_WET_MAX` before the moment scaling.
        rho_p: Wet particle density [kg/m³].
        temperature: Air temperature [K].
        pressure: Air pressure [Pa].
        geom_std_dev: Geometric standard deviation of the mode.
        moment: Moment the velocity transports — 0 for number, 3 for mass.
        aspherical: CAM's coarse-mode drag correction (0.8), based on
            Huang et al. (2020), doi:10.1029/2019GL086592. Both moments
            retain their lognormal weighting; the radius is unchanged.

    Returns:
        Settling velocity [m/s], positive downward.

    """
    ln_sigma = math.log(geom_std_dev)
    r = moment_radius(r_wet, geom_std_dev=geom_std_dev, moment=moment)
    mu = air_viscosity(temperature)
    # Mean free path λ = (μ/p)·√(π R* T / (2 M_a)), R* the universal constant.
    mfp = (mu / pressure) * jnp.sqrt(
        jnp.pi * c.r_universal * temperature / (2.0 * c.m_air)
    )
    kn = mfp / jnp.maximum(r, 1.0e-10)
    cunningham = 1.0 + kn * (1.257 + 0.4 * jnp.exp(-1.1 / jnp.maximum(kn, 1e-12)))
    # CAM aero_model.F90 modal_aero_depvel_part applies this to its
    # internally mixed coarse mode, including dust and sea spray.
    shape_drag = 0.8 if aspherical else 1.0
    return ((2.0 * c.grav * rho_p * r ** 2 * cunningham) / (9.0 * mu)
            * math.exp(2.0 * ln_sigma ** 2) * shape_drag)


def sediment_column(
    q: jnp.ndarray,        # (nlev, ncols) mixing ratio
    velocity: jnp.ndarray, # (nlev, ncols) downward settling velocity [m/s]
    air_density: jnp.ndarray,
    layer_thickness: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Donor-cell vertical sedimentation tendency.

    Level 0 is the top of the atmosphere; settling moves mass to increasing
    level index. Returns ``(dq_dt, surface_flux)`` where ``surface_flux`` is
    the mass mixing-ratio flux out of the lowest layer [kg/m²/s].
    """
    flux = air_density * velocity * q           # downward flux at layer base
    # Flux entering each layer = flux out of the layer above (0 at the top).
    flux_in = jnp.concatenate(
        [jnp.zeros_like(flux[:1]), flux[:-1]], axis=0
    )
    dq_dt = (flux_in - flux) / (air_density * layer_thickness)
    return dq_dt, flux[-1]


class StokesSedimentation(PhysicsTerm):
    """Per-mode gravitational settling of interstitial aerosol tracers."""

    name: ClassVar[str] = "jam_sedimentation"
    category: ClassVar[str] = "aerosol_sedimentation"
    requires: ClassVar[tuple[str, ...]] = (
        "_jam_state", "air_density", "layer_thickness", "pressure_full",
    )
    provides: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        params: SedParameters | None = None,
        *,
        spec: ModalAerosolSpec | None = None,
        split_fluxes: bool = False,
    ):
        """Hold params and the population.

        ``split_fluxes`` also publishes the per-species settling flux
        ``sed_<species>``, the settling part of ``dry_<species>``
        (``echam_physics(jam_split_deposition_fluxes=...)``); off, nothing
        extra is computed or published.
        """
        self.params = nnx.Param(params or SedParameters.default())
        self._spec = spec or MAM4_SPEC
        self._split_fluxes = bool(split_fluxes)

    def __call__(self, state, diagnostics, forcing, terrain):
        params = self.params.get_value()
        aer = diagnostics["_jam_state"]
        air_density = diagnostics["air_density"]
        dz = diagnostics["layer_thickness"]
        pressure = diagnostics["pressure_full"]
        temperature = state.temperature
        # Model timestep for the CFL velocity cap below (injected by
        # ComposablePhysics; default mirrors the SPEEDY fallback elsewhere).
        dt = diagnostics.get("_dt_seconds", 1800.0)

        # Gather every interstitial tracer to settle and the (per-mode)
        # settling velocity that transports it, then run the donor-cell
        # transport once over the whole stack so XLA batches it (rather than
        # emitting an unrolled op per tracer). ``state.tracers`` is empty
        # during ``Model.get_empty_data``'s structural probe, so fall back to
        # zeros there (real runs have every declared tracer seeded).
        zeros = jnp.zeros_like(state.temperature)
        # Operator splitting: settle what the terms already run this step
        # left behind (see ``removal_split``).
        view = split_view(self._spec, state, diagnostics)
        names: list[str] = []
        q_list: list[jnp.ndarray] = []
        v_list: list[jnp.ndarray] = []
        for i, mode in enumerate(self._spec.modes):
            if not mode.sediments:
                continue
            # Number and mass ride different moments of the same mode, so
            # they settle at different speeds (see stokes_velocity).
            v_by_moment = {
                moment: params.velocity_scale * stokes_velocity(
                    aer.r_wet[i], aer.rho[i], temperature, pressure,
                    geom_std_dev=mode.geom_std_dev, moment=moment,
                    aspherical=mode.short == "cor",
                )
                for moment in (0, 3)
            }
            # CFL cap: an explicit donor-cell step is only stable for a Courant
            # number ≤ 1, i.e. a particle may fall at most one layer per step.
            # Without this, coarse-mode sea salt at high near-surface RH (large
            # wet radius → large Stokes velocity, worst over the high-wind
            # Southern Ocean) drives the Courant number past 1 and the explicit
            # scheme explodes in a single step (33 orders of magnitude),
            # poisoning the aerosol → activation → cloud → dynamics chain.
            # Mirrors HAMMOZ ``mo_ham_sedimentation`` L228:
            # ``zvsedi = MIN(zvsedi, pdz/time_step_len)``. With Courant ≤ 1 the
            # donor-cell flux out of a layer cannot exceed its content, so the
            # tracers also stay non-negative (HAMMOZ's L235 flux limiter). The
            # mass velocity is the larger of the two, so it is the one that
            # reaches the cap first — for the coarse mode, routinely.
            v_by_moment = {m: jnp.minimum(v, dz / dt) for m, v in v_by_moment.items()}
            for moment, nm in (
                [(0, number_name(mode.short))]
                + [(3, mass_name(sp, mode.short)) for sp in mode.species]
            ):
                names.append(nm)
                v = v_by_moment[moment]
                # Floored at 0: donor-cell settling of a negative
                # (ringing) value transports negative mass downward and
                # deposits it (see the wetdep note).
                q_list.append(jnp.maximum(view.get(nm, zeros), 0.0))
                v_list.append(v)

        q_stack = jnp.stack(q_list)            # (K, nlev, ncols)
        v_stack = jnp.stack(v_list)            # (K, nlev, ncols)
        dq_stack, surf_flux = jax.vmap(
            sediment_column, in_axes=(0, 0, None, None),
        )(q_stack, v_stack, air_density, dz)
        tracer_tends = {nm: dq_stack[k] for k, nm in enumerate(names)}

        tendency = PhysicsTendency(
            u_wind=jnp.zeros_like(state.u_wind),
            v_wind=jnp.zeros_like(state.v_wind),
            temperature=jnp.zeros_like(state.temperature),
            specific_humidity=jnp.zeros_like(state.specific_humidity),
            tracers=tracer_tends,
        )
        # AeroCom deposition fluxes (jax-gcm#581): by telescoping flux
        # conservation in ``sediment_column``, ``surf_flux[k] == flux[-1]`` is
        # identically ``-sum_lev(dq_dt * rho * dz)``, avoiding 3-D column sums.
        from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
            DEPOSITED_SPECIES,
            SPLIT_SPECIES,
            _species_of,
        )
        horiz = air_density.shape[1:]
        f_dtype = air_density.dtype
        zero_2d = jnp.zeros(horiz, dtype=f_dtype)
        sp_totals: dict[str, jnp.ndarray] = {}
        sed_du = zero_2d
        for k, nm in enumerate(names):
            sf_k = surf_flux[k]
            sp = _species_of(nm)
            if sp is not None and sp in DEPOSITED_SPECIES:
                sp_totals[sp] = sp_totals[sp] + sf_k if sp in sp_totals else sf_k
            if nm.startswith(("m_du_", "mc_du_")):
                sed_du = sed_du + sf_k

        out_diag = dict(diagnostics)
        for sp in DEPOSITED_SPECIES:
            dkey = f"dry_{sp}"
            prev = out_diag.get(dkey)
            if prev is None:
                prev = zero_2d
            out_diag[dkey] = prev + sp_totals.get(sp, zero_2d)
        if self._split_fluxes:
            for sp in SPLIT_SPECIES:
                skey = f"sed_{sp}"
                prev = out_diag.get(skey)
                if prev is None:
                    prev = zero_2d
                out_diag[skey] = prev + sp_totals.get(sp, zero_2d)
        out_diag["sed_du"] = sed_du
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
        del forcing, terrain
        jam_mx = mlx_ctx.get("jam_mx")
        if (
            self._spec.cloud_borne
            or jam_mx is None
            or vec_state.temperature.ndim != 2
            or vec_state.temperature.shape[0] > 128
        ):
            return None

        sed_modes: list[tuple[int, float, bool, tuple[tuple[int, str], ...]]] = []
        sed_names: list[str] = []
        for idx_m, mode in enumerate(self._spec.modes):
            if not mode.sediments:
                continue
            entries = [(0, number_name(mode.short))] + [
                (3, mass_name(sp, mode.short)) for sp in mode.species
            ]
            for _, nm in entries:
                if nm not in tr_idx_map:
                    return None
                sed_names.append(nm)
            sed_modes.append(
                (
                    idx_m,
                    float(mode.geom_std_dev),
                    mode.short == "cor",
                    tuple((mom, tr_idx_map[nm]) for mom, nm in entries),
                )
            )
        if not sed_names:
            return None

        import mlx.core as mx
        import numpy as np
        from jcm.physics._mps_staged import get_col_diag_mlx, jax_to_mx

        params = self.params.get_value()
        dt_f = float(dt_seconds)
        vel_scale_f = _get_sedi_vel_scale_f(params.velocity_scale)
        tp_mx = mlx_ctx.get("tp_mx")
        if tp_mx is None:
            t_mx = jax_to_mx(vec_state.temperature)
            p_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_full")
            tp_mx = mx.stack([t_mx, p_mx], axis=0)
            mlx_ctx["tp_mx"] = tp_mx
        rho_a_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")
        dz_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "layer_thickness")
        acc_tr_mx, surf_flux_mx = _run_stokes_sedi_mlx(
            state_tr_mx=state_tr_mx,
            acc_tr_mx=acc_tr_mx,
            r_wet_mx=jam_mx[1],
            rho_p_mx=jam_mx[2],
            tp_mx=tp_mx,
            rho_a_mx=rho_a_mx,
            dz_mx=dz_mx,
            dt_f=dt_f,
            vel_scale_f=vel_scale_f,
            sed_modes=tuple(sed_modes),
            k_sed=len(sed_names),
        )
        sed_idx = tuple(tr_idx_map[nm] for nm in sed_names)
        stale_in_jax.update(sed_idx)

        mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
        if bool(mlx_ctx.get("flux_reset_done", False)) and mlx_out3d_accum is not None:
            from jcm.physics.aerosol.jam.emissions._emissions_metal import (
                DRY_DEFER_KEYS,
                _get_unpack_1d_jit,
            )
            from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
                DEPOSITED_SPECIES,
                SPLIT_SPECIES,
                _species_of,
            )

            ncols = int(state_tr_mx.shape[2])
            z_1d_mx = mx.zeros((ncols,), dtype=mx.float32)
            sp_tot_mx: dict[str, object] = {}
            sed_du_mx = z_1d_mx
            for k_i, nm in enumerate(sed_names):
                sf_k = surf_flux_mx[k_i]
                sp = _species_of(nm)
                if sp is not None and sp in DEPOSITED_SPECIES:
                    prev_s = sp_tot_mx.get(sp)
                    sp_tot_mx[sp] = sf_k if prev_s is None else (prev_s + sf_k)
                if nm.startswith(("m_du_", "mc_du_")):
                    sed_du_mx = sed_du_mx + sf_k

            row_map = {
                f"dry_{sp}": sp_tot_mx.get(sp, z_1d_mx)
                for sp in DEPOSITED_SPECIES
            }
            row_map["sed_du"] = sed_du_mx
            if self._split_fluxes:
                for sp in SPLIT_SPECIES:
                    row_map[f"sed_{sp}"] = sp_tot_mx.get(sp, z_1d_mx)
            dry_24_mx = mx.stack(
                [row_map.get(k, z_1d_mx) for k in DRY_DEFER_KEYS], axis=0
            )
            prev_dry = mlx_out3d_accum.get("dry_1d")
            mlx_out3d_accum["dry_1d"] = (
                dry_24_mx if prev_dry is None else (prev_dry + dry_24_mx)
            )
            if not mlx_ctx.get("materialize_final_carry", False):
                return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag
            mlx_ctx["_sedi_final_map_mx"] = row_map
            mx.eval(acc_tr_mx, dry_24_mx)
            dry_j = jax.device_put(np.array(dry_24_mx, copy=False), mps_dev)
            dry_tup = _get_unpack_1d_jit(len(DRY_DEFER_KEYS))(dry_j)
            flux_updates = {
                k: dry_tup[pos]
                for pos, k in enumerate(DRY_DEFER_KEYS)
                if k in row_map
            }
            return (
                acc_u,
                acc_v,
                acc_t,
                acc_q,
                acc_tr_mx,
                {**dyn_diag, **flux_updates},
            )

        mx.eval(acc_tr_mx, surf_flux_mx)
        surf_flux_j = jax.device_put(np.array(surf_flux_mx, copy=False), mps_dev)
        flux_updates = _get_sedi_flux_post_jit(
            tuple(sed_names), self._split_fluxes
        )(
            surf_flux_j,
            {
                k: dyn_diag[k]
                for k in dyn_diag
                if k.startswith(("dry_", "sed_"))
            },
        )
        return (
            acc_u,
            acc_v,
            acc_t,
            acc_q,
            acc_tr_mx,
            {**dyn_diag, **flux_updates},
        )


_SEDI_MLX_CACHE: dict[tuple, object] = {}
_SEDI_POST_CACHE: dict[tuple, object] = {}


@jax.jit
def _sedi_env_prep_jit(temperature, pressure, air_density, dz):
    return jnp.stack([temperature, pressure, air_density, dz], axis=0)


def _run_stokes_sedi_mlx(
    *,
    state_tr_mx,
    acc_tr_mx,
    r_wet_mx,
    rho_p_mx,
    tp_mx,
    rho_a_mx,
    dz_mx,
    dt_f: float,
    vel_scale_f: float,
    sed_modes: tuple,
    k_sed: int,
):
    import mlx.core as mx

    n_tr_all, nlev, ncols = (int(d) for d in state_tr_mx.shape)
    mfp_const = math.sqrt(math.pi * float(c.r_universal) / (2.0 * float(c.m_air)))
    grav_f = float(c.grav)
    key = ("sedi_v2", n_tr_all, nlev, k_sed, sed_modes, mfp_const, grav_f)
    kern = _SEDI_MLX_CACHE.get(key)
    if kern is None:
        fp_decls = [f"float fp_{p} = 0.0f;" for p in range(k_sed)]
        sed_tr_set: set[int] = set()
        mode_blocks = []
        pos = 0
        for idx_m, gsd, is_cor, entries in sed_modes:
            ln_s = math.log(gsd)
            rf3 = math.exp(3.0 * ln_s * ln_s)
            sdrag = 0.8 if is_cor else 1.0
            v_fac = (2.0 * grav_f / 9.0) * math.exp(2.0 * ln_s * ln_s) * sdrag
            lines = [
                f"float rw = min(r_wet[uint({idx_m} * NLEV + k) * ncols + col], 25.0e-6f);",
                f"float rhop = rho_p[uint({idx_m} * NLEV + k) * ncols + col];",
                "float r0 = rw;",
                "float kn0 = mfp / max(r0, 1.0e-10f);",
                "float cunn0 = 1.0f + kn0 * (1.257f + 0.4f * exp(-1.1f / max(kn0, 1.0e-12f)));",
                f"float v0 = min(vel_scale * {v_fac:.9e}f * rhop * r0 * r0 * cunn0 * inv_mu, v_cap);",
                f"float r3 = rw * {rf3:.9e}f;",
                "float kn3 = mfp / max(r3, 1.0e-10f);",
                "float cunn3 = 1.0f + kn3 * (1.257f + 0.4f * exp(-1.1f / max(kn3, 1.0e-12f)));",
                f"float v3 = min(vel_scale * {v_fac:.9e}f * rhop * r3 * r3 * cunn3 * inv_mu, v_cap);",
            ]
            for mom, tr_idx in entries:
                sed_tr_set.add(int(tr_idx))
                v_var = "v0" if mom == 0 else "v3"
                lines.append(f"float a_old_{pos} = acc_tr[{tr_idx}u * ncell + ck];")
                lines.append(
                    f"float q_{pos} = max(state_tr[{tr_idx}u * ncell + ck] + dt * a_old_{pos}, 0.0f);"
                )
                lines.append(f"float flx_{pos} = rho_a * {v_var} * q_{pos};")
                lines.append(
                    f"acc_out[{tr_idx}u * ncell + ck] = a_old_{pos} + (fp_{pos} - flx_{pos}) * inv_dm;"
                )
                lines.append(f"fp_{pos} = flx_{pos};")
                pos += 1
            mode_blocks.append("{\n                " + "\n                ".join(lines) + "\n            }")

        other_lines = [
            f"acc_out[{ti}u * ncell + ck] = acc_tr[{ti}u * ncell + ck];"
            for ti in range(n_tr_all)
            if ti not in sed_tr_set
        ]
        surf_writes = [
            f"surf_out[{p}u * ncols + col] = fp_{p};" for p in range(k_sed)
        ]
        decls_s = "\n        ".join(fp_decls)
        modes_s = "\n            ".join(mode_blocks + other_lines)
        surf_s = "\n        ".join(surf_writes)
        src = f"""
            const int NLEV = {nlev};
            uint col = thread_position_in_grid.x;
            uint ncols = uint(meta_i[0]);
            if (col >= ncols) return;

            uint ncell = uint(NLEV) * ncols;
            float dt = params_f[0];
            float inv_dt = 1.0f / dt;
            float vel_scale = params_f[1];
            {decls_s}

            for (int k = 0; k < NLEV; ++k) {{
                uint ck = uint(k) * ncols + col;
                float temp = tp_in[ck];
                float pres = tp_in[ncell + ck];
                float rho_a = rho_in[ck];
                float dz = dz_in[ck];

                float sq_t = sqrt(temp);
                float mu = 1.458e-6f * (temp * sq_t) / (temp + 110.4f);
                float inv_mu = 1.0f / mu;
                float mfp = (mu / pres) * ({mfp_const:.9e}f * sq_t);
                float v_cap = dz * inv_dt;
                float inv_dm = 1.0f / (rho_a * dz);

                {modes_s}
            }}
            {surf_s}
        """
        kern = mx.fast.metal_kernel(
            name=f"stokes_sedi_col_v2_n{n_tr_all}_l{nlev}_k{k_sed}",
            input_names=[
                "meta_i",
                "params_f",
                "state_tr",
                "acc_tr",
                "r_wet",
                "rho_p",
                "tp_in",
                "rho_in",
                "dz_in",
            ],
            output_names=["acc_out", "surf_out"],
            header="#include <metal_stdlib>\nusing namespace metal;\n",
            source=src,
        )
        _SEDI_MLX_CACHE[key] = kern

    gx = ((ncols + 255) // 256) * 256
    meta_i = mx.array([ncols], dtype=mx.int32)
    params_f = mx.array([dt_f, vel_scale_f], dtype=mx.float32)
    return kern(
        inputs=[
            meta_i,
            params_f,
            state_tr_mx,
            acc_tr_mx,
            r_wet_mx,
            rho_p_mx,
            tp_mx,
            rho_a_mx,
            dz_mx,
        ],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_tr_all, nlev, ncols), (k_sed, ncols)],
        output_dtypes=[mx.float32, mx.float32],
    )


def _get_sedi_flux_post_jit(names: tuple[str, ...], split_fluxes: bool):
    key = (names, split_fluxes)
    fn = _SEDI_POST_CACHE.get(key)
    if fn is not None:
        return fn

    from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
        DEPOSITED_SPECIES,
        SPLIT_SPECIES,
        _species_of,
    )

    sp_idx = {
        sp: tuple(k for k, nm in enumerate(names) if _species_of(nm) == sp)
        for sp in DEPOSITED_SPECIES
    }
    du_idx = tuple(
        k for k, nm in enumerate(names) if nm.startswith(("m_du_", "mc_du_"))
    )

    @jax.jit
    def _post(surf_flux, prev_fluxes):
        zero_2d = jnp.zeros(surf_flux.shape[1:], dtype=surf_flux.dtype)
        sp_totals = {}
        for sp, idxs in sp_idx.items():
            if idxs:
                acc = surf_flux[idxs[0]]
                for i in idxs[1:]:
                    acc = acc + surf_flux[i]
                sp_totals[sp] = acc
        sed_du = zero_2d
        for i in du_idx:
            sed_du = sed_du + surf_flux[i]
        out = dict(prev_fluxes)
        for sp in DEPOSITED_SPECIES:
            dkey = f"dry_{sp}"
            out[dkey] = out.get(dkey, zero_2d) + sp_totals.get(sp, zero_2d)
        if split_fluxes:
            for sp in SPLIT_SPECIES:
                skey = f"sed_{sp}"
                out[skey] = out.get(skey, zero_2d) + sp_totals.get(sp, zero_2d)
        out["sed_du"] = sed_du
        return out

    _SEDI_POST_CACHE[key] = _post
    return _post
