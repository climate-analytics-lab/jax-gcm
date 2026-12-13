"""``HamLutOpticsTerm``: HAM-faithful nearest-neighbour Mie-table optics (#1017).

Implements the ``_mode_optics``/``_build_mie_lut`` seam of
:class:`~jcm.physics.aerosol.jam.optics.optics_term.JamOpticsTerm`
(``docs/source/design/jam_optics_mode_seam.md``) with the ECHAM-HAM M7
lookup-table pathway: per mode, a nearest-neighbour read of one of HAM's own
four Mie tables (:mod:`ham_mie_tables`) at this mode's volume-mixed
refractive index and size parameter, rather than the default's on-the-fly
Gauss-Hermite quadrature over jcm's own Bohren-Huffman LUT.

What this backend reuses from the base class, unchanged: the volume mixing
of species (+ hygroscopic water) into one effective refractive index per
mode (``inputs.m_n``/``inputs.m_k``), via JCM'S OWN per-species refractive
index tables (``refractive_index.py``). HAM's own per-species-per-band
refractive index table (``mo_ham_rad_data.f90:198-416``) is NOT used here
-- wiring that in (replacing ``refractive_index_at`` for this backend, or
teaching it HAM's 32-wavelength grid) is a separate, later step; this
backend answers "how does a HAM-style Mie *table lookup* turn a refractive
index and size parameter into optics", not "what is HAM's own refractive
index".
"""

from __future__ import annotations

import logging
import math
import os

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from jcm.physics.aerosol.jam.optics import _ham_optics_metal
from jcm.physics.aerosol.jam.optics.ham_mie_tables import (
    HamRadLUT,
    default_ham_mie_tables,
    load_ham_mie_tables,
)
from jcm.physics.aerosol.jam.optics.optics_term import JamOpticsTerm, _TINY
from jcm.physics.aerosol.jam.tracer_layout import mass_name

logger = logging.getLogger(__name__)


class HamLutOpticsTerm(JamOpticsTerm):
    """HAM M7's own nearest-neighbour Mie-table optics, as a ``_mode_optics`` backend."""

    def __init__(self, *, tables_dir: str | os.PathLike | None = None,
                 tables: dict[str, HamRadLUT] | None = None, **kwargs):
        """Pick HAM's authentic tables, or jcm's own built fallback, now --

        outside any traced function. Held as module data (pytree leaves
        passed into the compiled step), never created lazily inside
        ``__call__``.

        Parameters
        ----------
        tables_dir
            Directory holding HAM's own ``lut_optical_properties_M7.nc`` /
            ``lut_optical_properties_lw_M7.nc``; defaults to the
            ``HAM_INPUT_DIR`` environment variable (see
            :func:`ham_mie_tables.load_ham_mie_tables`). Ignored when
            ``tables`` is given directly. When neither this nor
            ``HAM_INPUT_DIR`` resolves to a directory holding both files,
            this term falls back to :func:`ham_mie_tables.
            default_ham_mie_tables` (jcm's own built approximation -- see
            ``ham_mie_tables.py``'s module docstring for the measured
            differences) rather than raising: the authentic files are a
            nice-to-have, not a hard requirement, for a term that otherwise
            runs identically either way.
        tables
            Pre-built tables, bypassing both the file load and the fallback
            entirely. For tests that exercise this term's OWN logic (mode
            selection, gradients, the nucleation-mode gate) and want a
            specific, deterministic table regardless of ``HAM_INPUT_DIR``'s
            ambient state. No production config passes this.

        ``self.table_source`` records which path was used --
        ``"authentic"``, ``"jcm_built"`` or ``"explicit"`` -- logged once
        here and readable afterwards by tests or a preset's own reporting.

        """
        super().__init__(**kwargs)
        # The spec names its nucleation class by name or short; resolve it to
        # the short the per-mode inputs carry (a name the spec lacks raises).
        nucleation = self._spec.nucleation_mode
        self._nucleation_short = (None if nucleation is None
                                  else self._spec.mode(nucleation).short)
        if tables is not None:
            self.table_source = "explicit"
        else:
            try:
                tables = load_ham_mie_tables(tables_dir)
                self.table_source = "authentic"
            except FileNotFoundError as exc:
                logger.info(
                    "HamLutOpticsTerm: HAM's authentic Mie LUT files are not "
                    "available (%s); falling back to jcm's own built "
                    "approximation (ham_mie_tables.default_ham_mie_tables; "
                    "see that module's docstring for the measured "
                    "differences against HAM's real tables).", exc)
                tables = default_ham_mie_tables()
                self.table_source = "jcm_built"
        logger.info("HamLutOpticsTerm: using %s Mie tables.", self.table_source)
        self._ham_tables = nnx.data({
            name: jax.tree_util.tree_map(jnp.asarray, lut)
            for name, lut in tables.items()})
        # Pre-flatten Mie LUTs into 1-D (LW) or (N_flat, 3) (SW) contiguous
        # device arrays so per-mode lookups execute a single 1-D gather.
        packed = {}
        for name, lut in self._ham_tables.items():
            if lut.sw:
                packed[name] = jnp.stack(
                    (lut.q_ext.reshape(-1), lut.ssa.reshape(-1), lut.g.reshape(-1)),
                    axis=-1,
                )
            else:
                packed[name] = lut.q_ext.reshape(-1)
        self._ham_packed = nnx.data(packed)

    def _build_mie_lut(self):
        """Skip the default Gauss-Hermite LUT: unused by this backend."""
        return None

    def _mode_optics(self, inputs):
        """Per-mode (tau, tau_scat, tau_scat_g) via HAM's own table lookup.

        Mode activity (``mo_ham.f90``'s ``nrad`` default, ``:583-585``):
        the nucleation mode carries no optics at all, matching HAM's
        ``nrad(1)=0``; every other mode gets SW+LW. Gated on the mode's own
        identity -- ``self._spec.nucleation_mode`` (``inputs.mode.short``,
        static -- an ordinary branch on the seam's own static config), NOT
        ``inputs.mode_index == 0``: mode 0 is HAM's nucleation class only
        for an M7-shaped population (:data:`m7_data.M7_SPEC` sets
        ``nucleation_mode="ns"`` and lists it first); a population with no
        such class at all (every MAM4 population, including the default
        placeholder core) leaves ``nucleation_mode`` at its default
        ``None``, so this gate never fires and MAM4's own mode 0
        (accumulation) keeps its optics. See
        ``population.ModalAerosolSpec.nucleation_mode``'s docstring.
        Table pair (fine/coarse) selected by whichever of HAM's own
        sigma=1.59/2.0 the mode's actual ``geom_std_dev`` is closer to --
        exact for an M7-shaped population (whose modes ARE 1.59/2.0, see
        ``ham_lut_optics_term_test.py``'s ``m7_spec``), an approximation for
        any other (e.g. MAM4's 1.6/1.8).

        ``tau = N_column * Qext * pi * r^2 = num_per_area * q_norm *
        wavelength_m**2`` (``mo_ham_rad.f90:973-976,1070,1085,1219,1234`` --
        see ``ham_mie_tables``'s module docstring for the normalisation
        derivation); ``tau_scat = tau*ssa``, ``tau_scat_g = tau*ssa*g``, so
        the base class's extinction-/scattering-weighted aggregation across
        modes reproduces HAM's own tau-weighted SSA/g reconstruction
        (``mo_ham_rad.f90:1110-1124``) without this method doing it itself.
        """
        zeros = jnp.zeros_like(inputs.r_wet)
        if inputs.mode.short == self._nucleation_short:
            return zeros, zeros, zeros
        fine = abs(inputs.mode.geom_std_dev - 1.59) <= abs(inputs.mode.geom_std_dev - 2.00)
        if inputs.is_sw:
            table_key = "sw_fine" if fine else "sw_coarse"
        else:
            table_key = "lw_fine" if fine else "lw_coarse"
        lut = self._ham_tables[table_key]
        packed = self._ham_packed[table_key]

        x = 2.0 * math.pi * inputs.r_wet / inputs.wavelength_m
        mr = inputs.m_n
        mi = inputs.m_k
        in_range = (
            (x >= lut.x_min) & (x <= lut.x_max)
            & (mr >= lut.nr_min) & (mr <= lut.nr_max)
            & (mi >= lut.ni_min) & (mi <= lut.ni_max)
        )
        if inputs.log_2pi_rwet is not None:
            safe_log_x = jnp.where(
                in_range,
                inputs.log_2pi_rwet - jnp.log(inputs.wavelength_m),
                lut.log_x_min,
            )
        else:
            safe_x = jnp.where(in_range, x, lut.x_min)
            safe_log_x = jnp.log(safe_x)
        safe_mi = jnp.where(in_range, mi, lut.ni_min)
        ndis = jnp.clip(
            jnp.floor(jnp.maximum(
                (safe_log_x - lut.log_x_min)
                / (lut.log_x_max - lut.log_x_min) * (lut.q_ext.shape[0] - 1),
                0.0,
            ) + 0.5),
            0, lut.q_ext.shape[0] - 2,
        ).astype(jnp.int32)
        nnr = jnp.clip(
            jnp.floor(jnp.maximum((mr - lut.nr_min) / lut.inc_nr, 0.0) + 0.5),
            0, lut.q_ext.shape[1] - 2,
        ).astype(jnp.int32)
        nni = jnp.clip(
            jnp.floor(jnp.maximum((jnp.log(safe_mi) - lut.log_ni_min) / lut.inc_ni, 0.0) + 0.5),
            0, lut.q_ext.shape[2] - 2,
        ).astype(jnp.int32)
        flat_idx = (ndis * lut.q_ext.shape[1] + nnr) * lut.q_ext.shape[2] + nni

        if lut.sw:
            vals = packed[flat_idx]
            q_norm = jnp.where(in_range, vals[..., 0], 0.0)
            ssa = jnp.where(in_range, vals[..., 1], 0.0)
            g = jnp.where(in_range, vals[..., 2], 0.0)
        else:
            q_norm = jnp.where(in_range, packed[flat_idx], 0.0)
            ssa = zeros
            g = zeros

        tau = inputs.num_per_area * q_norm * inputs.wavelength_m ** 2
        return tau, tau * ssa, tau * ssa * g

    def _compute_fields_mps_concrete(self, state, diagnostics) -> dict:
        if (
            self._optics_diagnostics
            or self._spec.cloud_borne
            or state.temperature.ndim != 2
            or state.temperature.dtype != jnp.float32
            or not _ham_optics_metal.is_available()
            or self._cache is None
            or self._cache.sw_nm.size == 0
            or self._cache.lw_nm.size == 0
        ):
            return self._compute_fields(state, diagnostics)

        static_meta = _get_ham_optics_static_meta(
            self._cache, self._spec, self._nucleation_short
        )
        mass_names = static_meta["mass_names"]
        has_pfull = diagnostics.get("pressure_full") is not None
        state_tr = {
            k: state.tracers[k] for k in mass_names if k in state.tracers
        }
        raw_run = (diagnostics.get("_tendency_run") or {}).get("tracers", {})
        run_tr = {k: raw_run[k] for k in mass_names if k in raw_run}
        dt = jnp.asarray(diagnostics.get("_dt_seconds", 0.0), jnp.float32)

        mass_tr, env_in = _get_ham_optics_prep_jit(mass_names, has_pfull)(
            state.temperature,
            state_tr,
            run_tr,
            dt,
            diagnostics["air_density"],
            diagnostics["layer_thickness"],
            diagnostics.get("pressure_full"),
        )
        aer = diagnostics["_jam_state"]
        sw_out, lw_aod_out = _ham_optics_metal.run_ham_lut_optics_metal(
            mass_tr=mass_tr,
            r_wet=aer.r_wet,
            r_dry=aer.r_dry,
            number=aer.number,
            env_in=env_in,
            has_pfull=has_pfull,
            ham_packed=self._ham_packed,
            ham_tables=self._ham_tables,
            static_meta=static_meta,
        )
        c = self._cache
        return _get_ham_optics_post_jit(
            c.aod_band_idx,
            c.ang_band_idx,
            c.aod_band_nm,
            c.ang_band_nm,
        )(sw_out, lw_aod_out)

    def _call_mps_stacked(
        self,
        vec_state,
        state_tr_tup,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        acc_tr_list,
        tracer_keys,
        tr_idx_map,
        dyn_diag,
        dt_seconds,
        band_config,
        forcing,
        terrain,
    ):
        del tracer_keys, band_config, forcing, terrain
        cached = dyn_diag.get("_jam_optics")
        if (
            self._optics_diagnostics
            or self._spec.cloud_borne
            or vec_state.temperature.ndim != 2
            or not _ham_optics_metal.is_available()
            or self._cache is None
            or self._cache.sw_nm.size == 0
            or self._cache.lw_nm.size == 0
            or self._radiation_interval_s is None
            or cached is None
            or "radiation" not in dyn_diag
        ):
            return None

        steps_per_call = max(int(round(self._radiation_interval_s / dt_seconds)), 1)
        rad_step = int(np.asarray(dyn_diag["radiation"].step))
        should_compute = (rad_step % steps_per_call) == 0

        if should_compute:
            static_meta = _get_ham_optics_static_meta(
                self._cache, self._spec, self._nucleation_short
            )
            mass_names = static_meta["mass_names"]
            if not all(nm in tr_idx_map for nm in mass_names):
                return None
            mass_idx = tuple(tr_idx_map[nm] for nm in mass_names)
            state_sub = tuple(state_tr_tup[i] for i in mass_idx)
            acc_sub = tuple(acc_tr_list[i] for i in mass_idx)
            has_pfull = dyn_diag.get("pressure_full") is not None
            mass_tr, env_in = _get_ham_optics_stacked_prep_jit(
                len(mass_idx), has_pfull
            )(
                state_sub,
                acc_sub,
                jnp.asarray(dt_seconds, jnp.float32),
                dyn_diag["air_density"],
                dyn_diag["layer_thickness"],
                dyn_diag.get("pressure_full"),
            )
            aer = dyn_diag["_jam_state"]
            sw_out, lw_aod_out = _ham_optics_metal.run_ham_lut_optics_metal(
                mass_tr=mass_tr,
                r_wet=aer.r_wet,
                r_dry=aer.r_dry,
                number=aer.number,
                env_in=env_in,
                has_pfull=has_pfull,
                ham_packed=self._ham_packed,
                ham_tables=self._ham_tables,
                static_meta=static_meta,
            )
            c = self._cache
            fresh = _get_ham_optics_post_jit(
                c.aod_band_idx,
                c.ang_band_idx,
                c.aod_band_nm,
                c.ang_band_nm,
            )(sw_out, lw_aod_out)
            fields = jax.tree.map(lambda n, o: n.astype(o.dtype), fresh, cached)
        else:
            fields = cached

        new_aerosol = dyn_diag["aerosol"].copy(
            **{
                k: v
                for k, v in fields.items()
                if k not in ("aod_550", "_optics_diag")
            }
        )
        out_diag = {
            **dyn_diag,
            "aerosol": new_aerosol,
            "_jam_optics": fields,
        }
        return acc_u, acc_v, acc_t, acc_q, acc_tr_list, out_diag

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
        del stale_in_jax, forcing, terrain, mps_dev
        cached = dyn_diag.get("_jam_optics")
        if (
            self._optics_diagnostics
            or self._spec.cloud_borne
            or vec_state.temperature.ndim != 2
            or not _ham_optics_metal.is_available()
            or self._cache is None
            or self._cache.sw_nm.size == 0
            or self._cache.lw_nm.size == 0
            or self._radiation_interval_s is None
            or cached is None
            or "radiation" not in dyn_diag
        ):
            return None

        steps_per_call = max(int(round(self._radiation_interval_s / dt_seconds)), 1)
        rs_host = mlx_ctx.get("rad_step_int")
        if rs_host is not None:
            rad_step = int(rs_host)
        else:
            rs_v = dyn_diag["radiation"].step
            rad_step = (
                int(rs_v)
                if isinstance(rs_v, int)
                else int(np.asarray(rs_v).reshape(-1)[0])
            )
        should_compute = (rad_step % steps_per_call) == 0

        if should_compute:
            import mlx.core as mx

            static_meta = _get_ham_optics_static_meta(
                self._cache, self._spec, self._nucleation_short
            )
            mass_names = static_meta["mass_names"]
            if not all(nm in tr_idx_map for nm in mass_names):
                return None
            from jcm.physics._mps_staged import (
                gather_working_tracers_mlx,
                get_col_diag_mlx,
            )

            mass_idx = tuple(tr_idx_map[nm] for nm in mass_names)
            mass_mx = gather_working_tracers_mlx(
                state_tr_mx, acc_tr_mx, mass_idx, float(dt_seconds), floor_zero=True
            )
            has_pfull = dyn_diag.get("pressure_full") is not None
            rho_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")
            dz_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "layer_thickness")
            col_fac_mx = rho_mx * dz_mx
            if has_pfull:
                tp_mx = mlx_ctx.get("tp_mx")
                pf_mx = (
                    tp_mx[1]
                    if tp_mx is not None
                    else get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_full")
                )
                env_in = mx.stack([col_fac_mx, pf_mx], axis=0)
            else:
                env_in = col_fac_mx[None]
            jam_mx = mlx_ctx.get("jam_mx")
            if jam_mx is not None:
                r_dry_in = jam_mx[0]
                r_wet_in = jam_mx[1]
                num_in = jam_mx[5]
            else:
                aer = dyn_diag["_jam_state"]
                r_dry_in = aer.r_dry
                r_wet_in = aer.r_wet
                num_in = aer.number
            sw_out, lw_aod_out = _ham_optics_metal.run_ham_lut_optics_metal(
                mass_tr=mass_mx,
                r_wet=r_wet_in,
                r_dry=r_dry_in,
                number=num_in,
                env_in=env_in,
                has_pfull=has_pfull,
                ham_packed=self._ham_packed,
                ham_tables=self._ham_tables,
                static_meta=static_meta,
            )
            c = self._cache
            fresh = _get_ham_optics_post_jit(
                c.aod_band_idx,
                c.ang_band_idx,
                c.aod_band_nm,
                c.ang_band_nm,
            )(sw_out, lw_aod_out)
            fields = jax.tree.map(lambda n, o: n.astype(o.dtype), fresh, cached)
        else:
            fields = cached

        new_aerosol = dyn_diag["aerosol"].copy(
            **{
                k: v
                for k, v in fields.items()
                if k not in ("aod_550", "_optics_diag")
            }
        )
        out_diag = {
            **dyn_diag,
            "aerosol": new_aerosol,
            "_jam_optics": fields,
        }
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, out_diag


_HAM_OPTICS_META_CACHE: dict[tuple, dict] = {}
_HAM_OPTICS_PREP_CACHE: dict[tuple, object] = {}
_HAM_OPTICS_POST_CACHE: dict[tuple, object] = {}


def _get_ham_optics_static_meta(cache, spec, nucleation_short):
    key = (id(cache), id(spec), nucleation_short)
    cached = _HAM_OPTICS_META_CACHE.get(key)
    if cached is not None:
        return cached

    import mlx.core as mx

    all_sp = ["h2o", *sorted({sp for m in spec.modes for sp in m.species})]
    sp_to_idx = {sp: idx for idx, sp in enumerate(all_sp)}

    mass_names: list[str] = []
    tr_sp_idx: list[int] = []
    tr_inv_dens: list[float] = []
    mode_tr_range: list[int] = []

    for mode in spec.modes:
        t0 = len(mass_names)
        for sp in mode.species:
            mass_names.append(mass_name(sp, mode.short))
            tr_sp_idx.append(sp_to_idx[sp])
            tr_inv_dens.append(1.0 / float(spec.species_props(sp).density))
        t1 = len(mass_names)
        is_act = 0 if mode.short == nucleation_short else 1
        is_fine = (
            1
            if abs(mode.geom_std_dev - 1.59) <= abs(mode.geom_std_dev - 2.00)
            else 0
        )
        mode_tr_range.extend((t0, t1, is_act, is_fine))

    sw_m = np.asarray(cache.sw_nm, dtype=np.float32) * np.float32(1.0e-9)
    lw_m = np.asarray(cache.lw_nm, dtype=np.float32) * np.float32(1.0e-9)
    sw_lam_np = np.stack([sw_m, np.log(sw_m)], axis=-1).reshape(-1)
    lw_lam_np = np.stack([lw_m, np.log(lw_m)], axis=-1).reshape(-1)

    n_sw = int(sw_m.size)
    n_lw = int(lw_m.size)
    n_sp_all = len(all_sp)

    ri_sw_np = np.zeros((n_sw, n_sp_all, 2), dtype=np.float32)
    ri_lw_np = np.zeros((n_lw, n_sp_all, 2), dtype=np.float32)
    for sp, idx in sp_to_idx.items():
        nsw, ksw = cache.ri_sw[sp]
        nlw, klw = cache.ri_lw[sp]
        ri_sw_np[:, idx, 0] = np.asarray(nsw, dtype=np.float32)
        ri_sw_np[:, idx, 1] = np.asarray(ksw, dtype=np.float32)
        ri_lw_np[:, idx, 0] = np.asarray(nlw, dtype=np.float32)
        ri_lw_np[:, idx, 1] = np.asarray(klw, dtype=np.float32)

    meta = {
        "n_sw": n_sw,
        "n_lw": n_lw,
        "n_sp_all": n_sp_all,
        "n_mass_tr": len(mass_names),
        "mass_names": tuple(mass_names),
        "mode_tr_range_mx": mx.array(mode_tr_range, dtype=mx.int32),
        "tr_sp_idx_mx": mx.array(tr_sp_idx, dtype=mx.int32),
        "tr_inv_dens_mx": mx.array(tr_inv_dens, dtype=mx.float32),
        "sw_lam_mx": mx.array(sw_lam_np, dtype=mx.float32),
        "lw_lam_mx": mx.array(lw_lam_np, dtype=mx.float32),
        "ri_sw_mx": mx.array(ri_sw_np.reshape(-1), dtype=mx.float32),
        "ri_lw_mx": mx.array(ri_lw_np.reshape(-1), dtype=mx.float32),
    }
    mx.eval(
        meta["mode_tr_range_mx"],
        meta["tr_sp_idx_mx"],
        meta["tr_inv_dens_mx"],
        meta["sw_lam_mx"],
        meta["lw_lam_mx"],
        meta["ri_sw_mx"],
        meta["ri_lw_mx"],
    )
    _HAM_OPTICS_META_CACHE[key] = meta
    return meta


def _get_ham_optics_prep_jit(mass_names: tuple[str, ...], has_pfull: bool):
    key = (mass_names, has_pfull)
    fn = _HAM_OPTICS_PREP_CACHE.get(key)
    if fn is not None:
        return fn

    @jax.jit
    def _prep(temp_like, state_tr, run_tr, dt, air_density, dz, p_full):
        zeros = jnp.zeros_like(temp_like)
        mass_tr = jnp.stack(
            [
                jnp.maximum(
                    state_tr.get(nm, zeros) + dt * run_tr.get(nm, zeros), 0.0
                )
                for nm in mass_names
            ],
            axis=0,
        )
        col_fac = air_density * dz
        env_in = (
            jnp.stack([col_fac, p_full], axis=0)
            if has_pfull
            else col_fac[jnp.newaxis]
        )
        return mass_tr, env_in

    _HAM_OPTICS_PREP_CACHE[key] = _prep
    return _prep


_HAM_OPTICS_STACKED_PREP_CACHE: dict[tuple, object] = {}


def _get_ham_optics_env_prep_jit(has_pfull: bool):
    key = ("env_only", has_pfull)
    fn = _HAM_OPTICS_STACKED_PREP_CACHE.get(key)
    if fn is not None:
        return fn

    @jax.jit
    def _prep(air_density, dz, p_full):
        col_fac = air_density * dz
        return (
            jnp.stack([col_fac, p_full], axis=0)
            if has_pfull
            else col_fac[jnp.newaxis]
        )

    _HAM_OPTICS_STACKED_PREP_CACHE[key] = _prep
    return _prep


def _get_ham_optics_stacked_prep_jit(n_mass: int, has_pfull: bool):
    key = (n_mass, has_pfull)
    fn = _HAM_OPTICS_STACKED_PREP_CACHE.get(key)
    if fn is not None:
        return fn

    @jax.jit
    def _prep(state_sub, acc_sub, dt, air_density, dz, p_full):
        mass_tr = jnp.stack(
            [jnp.maximum(state_sub[k] + dt * acc_sub[k], 0.0) for k in range(n_mass)],
            axis=0,
        )
        col_fac = air_density * dz
        env_in = (
            jnp.stack([col_fac, p_full], axis=0)
            if has_pfull
            else col_fac[jnp.newaxis]
        )
        return mass_tr, env_in

    _HAM_OPTICS_STACKED_PREP_CACHE[key] = _prep
    return _prep


def _get_ham_optics_post_jit(
    aod_band_idx: int,
    ang_band_idx: int,
    aod_band_nm: float,
    ang_band_nm: float,
):
    key = (aod_band_idx, ang_band_idx, aod_band_nm, ang_band_nm)
    fn = _HAM_OPTICS_POST_CACHE.get(key)
    if fn is not None:
        return fn

    @jax.jit
    def _post(sw_out, lw_aod_out):
        aod_sw = sw_out[0]
        ssa_sw = sw_out[1]
        asy_sw = sw_out[2]
        aod_lw = lw_aod_out
        zeros_lw = jnp.zeros_like(aod_lw)
        aod_profile = aod_sw[aod_band_idx]
        ssa_profile = ssa_sw[aod_band_idx]
        asy_profile = asy_sw[aod_band_idx]
        aod_550 = jnp.maximum(jnp.sum(aod_profile, axis=0), 0.0)
        if ang_band_idx != aod_band_idx:
            od_b = jnp.maximum(jnp.sum(aod_sw[ang_band_idx], axis=0), 0.0)
            both = (aod_550 > _TINY) & (od_b > _TINY)
            ratio = jnp.maximum(aod_550, _TINY) / jnp.maximum(od_b, _TINY)
            lam_ratio = math.log(aod_band_nm / ang_band_nm)
            angstrom = jnp.where(both, -jnp.log(ratio) / lam_ratio, 1.5)
        else:
            angstrom = jnp.full_like(aod_550, 1.5)
        return {
            "aod_sw_per_band": aod_sw,
            "ssa_sw_per_band": ssa_sw,
            "asy_sw_per_band": asy_sw,
            "aod_lw_per_band": aod_lw,
            "ssa_lw_per_band": zeros_lw,
            "asy_lw_per_band": zeros_lw,
            "aod_profile": aod_profile,
            "ssa_profile": ssa_profile,
            "asy_profile": asy_profile,
            "angstrom": angstrom,
            "aod_550": aod_550,
        }

    _HAM_OPTICS_POST_CACHE[key] = _post
    return _post
