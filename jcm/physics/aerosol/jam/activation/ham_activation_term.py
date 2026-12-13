"""``HamActivation`` -- ECHAM-HAM M7 activation as a composable PhysicsTerm.

Wraps :mod:`ham_activation`'s pure functions the way ``arg_term.py`` wraps
``arg.py``: reads the per-mode dry/wet radius and number from the
``_jam_state`` diagnostic (the M7 core's output, same convention
:class:`~jcm.physics.aerosol.jam.activation.arg_term.ArgActivation` uses),
and publishes exactly the keys that term publishes (``activated_cdnc``,
``activation_potential``, ``activated_fraction``, ``_jam_activation``), so
the two activation sources stay interchangeable downstream (cloud-borne
exchange, #602). ``activation_potential`` is a plain alias of
``activated_cdnc`` (jax-gcm#1160): HAM's ``cdncact`` is never
cloud-fraction-weighted (no ``paclc``/``cloud_fraction`` enters this
module), so it already IS the activation potential
`Lohmann2MMicrophysics`'s section-1 droplet-number sources need — see
``arg_term.py``'s identical alias and its docstring for why.

Not wired into ``jam_terms.py``/``echam_terms.py`` here (#1017 task split --
the lead integrates it into the ``echam-jam-m7`` preset).
"""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import tree_math
from flax import nnx

from jcm.physics.aerosol.jam.activation import _ham_activation_metal

from jcm.physics.aerosol.jam.activation.arg_term import (
    UPDRAFT_MEAN_KEY,
    JamActivationData,
)
from jcm.physics.aerosol.jam.activation.ham_activation import (
    HAM_ELECTROLYTE,
    LL_CRCUT_STRAT,
    PDF_DEFAULT_BINS,
    W_SIGMA_MIN,
    ZEPS,
    ham_arg_fractions,
    ham_logtail,
    ham_updraft,
    ham_updraft_mean,
    koehler_ab,
    lin_leaitch,
    mode_col,
)
from jcm.physics.aerosol.jam.population import ModalAerosolSpec
from jcm.physics.aerosol.jam.removal_split import split_view
from jcm.physics.aerosol.jam.tracer_layout import mass_name
from jcm.physics.aerosol.jam.wetdep.ham_nucleation import (
    nucleation_scavenged_fraction,
)
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics.thermodynamics import saturation_vapor_pressure
from jcm.physics_interface import PhysicsTendency


@tree_math.struct
class HamActivationParameters:
    """Tunable knobs for HAM activation (differentiable)."""

    # mo_activ.f90:68: the module default, never overridden by the
    # reference template's namelist.
    w_min: jnp.ndarray
    # mo_cloud_utils.f90:77 (#345): the ARG turbulent-velocity prefactor.
    fact_tke: jnp.ndarray
    # mo_activ.f90:124 (#345): activ_updraft's OWN correction when
    # ncd_activ == 1 (Lin & Leaitch) -- a different prefactor, not a
    # fallback, see ham_activation.py's ham_updraft docstring.
    fact_tke_lin_leaitch: jnp.ndarray
    # mo_activ.f90:69: the floor on the updraft PDF's width sqrt(2/3 TKE),
    # the only tunable the PDF path (nactivpdf != 0) reads.
    w_sigma_min: jnp.ndarray
    # Multiplies the vertical velocity the
    # activation sees (see :func:`~ham_activation.ham_updraft`). Not a HAM
    # parameter; 1 is HAM.
    w_scale: jnp.ndarray = dataclasses.field(
        default_factory=lambda: jnp.asarray(1.0))
    # Multiplies the activated droplet number
    # this term publishes (``activated_cdnc``, ``activation_potential`` and the
    # ``activated_fraction`` derived from them), once, where it is formed.
    # The per-mode activated fractions in ``_jam_activation`` are not scaled:
    # they are fractions of a mode's own number and stay in [0, 1]; the factor
    # itself rides along as ``_jam_activation.number_scale``. Not a HAM
    # parameter; 1 is HAM.
    aero_scale: jnp.ndarray = dataclasses.field(
        default_factory=lambda: jnp.asarray(1.0))

    @classmethod
    def default(cls) -> "HamActivationParameters":
        return cls(
            w_min=jnp.asarray(0.0),
            fact_tke=jnp.asarray(0.7),
            fact_tke_lin_leaitch=jnp.asarray(1.33),
            w_sigma_min=jnp.asarray(W_SIGMA_MIN),
            w_scale=jnp.asarray(1.0),
            aero_scale=jnp.asarray(1.0),
        )


_METAL_PREP_CACHE: dict[tuple, object] = {}


def _get_ham_arg_metal_prep_jit(
    spec,
    active_indices: tuple[int, ...],
    activating_mass_names: tuple[str, ...],
):
    """Return cached `@jax.jit` prep closure (`koehler_ab` + `esw` + stack)."""
    cache_key = (id(spec), active_indices, activating_mass_names)
    fn = _METAL_PREP_CACHE.get(cache_key)
    if fn is not None:
        return fn

    @jax.jit
    def _prep(
        state_temp,
        state_q,
        state_tracers,
        tend_run_tracers,
        dt_seconds,
        r_dry,
        aer_number,
        air_density,
        pressure,
        tke,
        omega,
    ):
        cell_shape = state_temp.shape
        n_cells = int(np.prod(cell_shape))
        n_act = len(active_indices)
        sub_diag = {
            "_dt_seconds": dt_seconds,
            "_tendency_run": {"tracers": tend_run_tracers},
        }

        class _MinState:
            def __init__(self, temp, tracers):
                self.temperature = temp
                self.tracers = tracers

        view = split_view(
            spec,
            _MinState(state_temp, state_tracers),
            sub_diag,
            names=activating_mass_names,
        )
        mass = {}
        for mode in spec.modes:
            if not mode.can_activate:
                continue
            for sp in mode.species:
                key = mass_name(sp, mode.short)
                if key in view:
                    mass[(sp, mode.short)] = view[key]

        a_coef, b_coef = koehler_ab(spec, mass, state_temp)
        number_vol = aer_number * air_density[jnp.newaxis, ...]
        esw = saturation_vapor_pressure(state_temp, phase="water")

        r_act = jnp.stack([r_dry[i] for i in active_indices], axis=0)
        n_act_arr = jnp.stack([number_vol[i] for i in active_indices], axis=0)
        a_act = jnp.stack([a_coef[i] for i in active_indices], axis=0)
        b_act = jnp.stack([b_coef[i] for i in active_indices], axis=0)

        cell_stack = jnp.stack(
            [
                state_temp,
                pressure,
                state_q,
                esw,
                jnp.broadcast_to(tke, cell_shape),
                jnp.broadcast_to(omega, cell_shape),
                air_density,
            ],
            axis=0,
        ).reshape(7, n_cells)
        mode_stack = jnp.stack([r_act, n_act_arr, a_act, b_act], axis=0).reshape(
            4, n_act, n_cells
        )
        return cell_stack, mode_stack

    _METAL_PREP_CACHE[cache_key] = _prep
    return _prep


_METAL_STACKED_PREP_CACHE: dict[tuple, object] = {}


@jax.jit
def _ham_arg_cell_prep_jit(state_temp, state_q, air_density, pressure, tke, omega):
    cell_shape = state_temp.shape
    n_cells = cell_shape[0] * cell_shape[1]
    esw = saturation_vapor_pressure(state_temp, phase="water")
    return jnp.stack(
        [
            state_temp,
            pressure,
            state_q,
            esw,
            jnp.broadcast_to(tke, cell_shape),
            jnp.broadcast_to(omega, cell_shape),
            air_density,
        ],
        axis=0,
    ).reshape(7, n_cells)


def _get_ham_arg_stacked_prep_jit(
    spec: ModalAerosolSpec,
    active_indices: tuple[int, ...],
    activating_mass_names: tuple[str, ...],
    present_pairs: tuple[tuple[str, int], ...],
):
    key = (id(spec), active_indices, activating_mass_names, present_pairs)
    fn = _METAL_STACKED_PREP_CACHE.get(key)
    if fn is not None:
        return fn

    inner_prep = _get_ham_arg_metal_prep_jit(
        spec, active_indices, activating_mass_names
    )

    @jax.jit
    def _prep_stacked(
        state_temp,
        state_q,
        state_tr_stack,
        acc_tr_stack,
        dt_seconds,
        r_dry,
        aer_number,
        air_density,
        pressure,
        tke,
        omega,
    ):
        state_tr = {nm: state_tr_stack[idx] for nm, idx in present_pairs}
        run_tr = {nm: acc_tr_stack[idx] for nm, idx in present_pairs}
        return inner_prep(
            state_temp,
            state_q,
            state_tr,
            run_tr,
            dt_seconds,
            r_dry,
            aer_number,
            air_density,
            pressure,
            tke,
            omega,
        )

    _METAL_STACKED_PREP_CACHE[key] = _prep_stacked
    return _prep_stacked


class HamActivation(PhysicsTerm):
    """ECHAM-HAM M7 activation: ARG (default) or Lin & Leaitch."""

    name: ClassVar[str] = "ham_activation"
    category: ClassVar[str] = "aerosol_activation"
    requires: ClassVar[tuple[str, ...]] = (
        "_jam_state", "pressure_full", "air_density",
    )
    provides: ClassVar[tuple[str, ...]] = (
        "activated_cdnc", "activation_potential", "activated_fraction",
        "_jam_activation", UPDRAFT_MEAN_KEY,
    )
    # The large-scale omega the updraft needs (mo_activ.f90's
    # ``pvervel``) -- a genuine dycore requirement, unconditional (unlike
    # tiedtke_convection's omega, which only some configurations need).
    requires_dycore_fields: ClassVar[tuple[str, ...]] = ("omega",)
    # Read in ``_tke``: last step's TTE-TKE, a cross-step read (this term
    # runs in the pre-cloud aerosol block, upstream of
    # ``TteTkeVerticalDiffusion``), zero TKE when no TKE scheme is composed.
    optional_requires: ClassVar[tuple[str, ...]] = ("vertical_diffusion",)

    def __init__(
        self,
        spec: ModalAerosolSpec,
        params: HamActivationParameters | None = None,
        *,
        scheme: str = "arg",
        nactivpdf: int = 0,
    ):
        """Hold the params, the M7 population, and the two static selectors.

        Args:
            spec: the M7 population (``ModalAerosolSpec``); ``_jam_state``'s
                mode axis is assumed to be in ``spec.modes`` order, the same
                assumption ``ArgActivation`` makes.
            params: differentiable tunables; defaults to HAM's own values.
            scheme: ``"arg"`` (HAM's Abdul-Razzak & Ghan, ``ncd_activ = 2``,
                the reference preset) or ``"lin_leaitch"`` (``ncd_activ =
                1``). A static Python string, resolved at compose time.
            nactivpdf: HAM's own switch (``setphys.f90:79``): ``0`` (the
                reference preset) runs the single characteristic updraft;
                any other int runs the West et al. (2013) PDF with that
                many bins (``abs(nactivpdf)``; ``1`` -- the only value the
                template or any known namelist sets when the PDF is on --
                means :data:`~ham_activation.PDF_DEFAULT_BINS` = 20, exactly
                as ``mo_activ.f90``'s ``activ_initialize`` resolves it).
                ``lin_leaitch`` ignores the PDF: HAM's ``setphys.f90``
                enforces ``nw = 1`` whenever ``ncd_activ = 1``, so this
                constructor does not even look at ``nactivpdf`` for that
                scheme.

        """
        self.params = nnx.Param(params or HamActivationParameters.default())
        self._spec = spec
        if scheme not in ("arg", "lin_leaitch"):
            raise ValueError(f"Unknown HAM activation scheme {scheme!r}.")
        self._scheme = scheme
        self._nactivpdf = int(nactivpdf)
        self._sigma_g = tuple(m.geom_std_dev for m in spec.modes)
        self._can_activate = tuple(bool(m.can_activate) for m in spec.modes)
        self._active_indices = tuple(
            i for i, flag in enumerate(self._can_activate) if flag
        )
        self._activating_mass_names = tuple(
            mass_name(sp, m.short)
            for m in spec.modes if m.can_activate
            for sp in m.species
        )
        # mo_ham_m7ctl.f90:419: the count-to-mass-median-radius ratio, used
        # below only to give ARG a per-mode MASS-activated fraction (see
        # __call__'s docstring note) -- ham_activ_abdulrazzak_ghan itself
        # never calls ham_m7_logtail's mass branch.
        self._cmedr2mmedr = tuple(
            float(jnp.exp(3.0 * jnp.log(s) ** 2)) for s in self._sigma_g
        )

    def _n_pdf_bins(self):
        # activ_initialize's SELECT CASE(ABS(nactivpdf)): 1 is the default
        # 20-bin PDF, any other non-zero value its own bin count.
        n = abs(self._nactivpdf)
        if n == 0:
            return None
        if n == 1:
            return PDF_DEFAULT_BINS
        return n

    def _tke(self, diagnostics, shape):
        """Previous-step TKE, the same optional access ``ArgActivation``
        uses (no term provides ``updraft_velocity`` directly here: HAM's own
        ``activ_updraft`` always derives the updraft from TKE + omega).
        """
        if "vertical_diffusion" in diagnostics:
            return diagnostics["vertical_diffusion"].tke
        return jnp.zeros(shape)

    def updraft_mean(self, diagnostics, tke, omega, air_density):
        """Mean updraft [m/s] over the bins this term's activation integrates.

        The same call and arguments as ``__call__`` makes to
        :func:`~ham_activation.ham_updraft`, reduced by
        :func:`~ham_activation.ham_updraft_mean`: the PDF-weighted mean of
        the positive bins for ``nactivpdf != 0``, the single updraft
        otherwise and for Lin & Leaitch. ``__call__`` evaluates it on the
        very inputs it gives ``ham_updraft`` and publishes it under
        :data:`UPDRAFT_MEAN_KEY` for the AeroCom ``wb_activ`` diagnostic;
        ``diagnostics`` is unused here (it keeps the signature common with
        ``ArgActivation``).
        """
        params = self.params.get_value()
        if self._scheme == "lin_leaitch":
            return ham_updraft_mean(
                tke, omega, air_density, params.w_min,
                params.fact_tke_lin_leaitch, n_pdf_bins=None,
                w_scale=params.w_scale)
        return ham_updraft_mean(
            tke, omega, air_density, params.w_min, params.fact_tke,
            n_pdf_bins=self._n_pdf_bins(), w_sigma_min=params.w_sigma_min,
            w_scale=params.w_scale)

    def _mass_view(self, state, diagnostics):
        """Per-(species, mode) mass mixing ratios from the operator-split
        tracer view (``split_view``).

        ``removal_split.split_view`` reconstructs the tracer values as every
        earlier term this step already left them (step-start state plus the
        running tendency ``_tendency_run`` times ``dt``) -- the same "working
        copy" ECHAM's own operator splitting hands each process. Köhler B
        depends on each mode's instantaneous electrolyte mass fractions, so
        using the split view (rather than the bare step-start state) means a
        new-this-step sulfate condensation event changes the activation
        Köhler coefficients within the same step it occurs in, as ECHAM's
        sequential call order does. (The dry radius / number instead come
        from ``_jam_state``, the M7 core's own per-step output -- the same
        source ``ArgActivation`` reads them from.)
        """
        view = split_view(
            self._spec, state, diagnostics, names=self._activating_mass_names
        )
        mass = {}
        for mode in self._spec.modes:
            if not mode.can_activate:
                continue
            for sp in mode.species:
                key = mass_name(sp, mode.short)
                if key in view:
                    mass[(sp, mode.short)] = view[key]
        return mass

    def __call__(self, state, diagnostics, forcing, terrain):
        params = self.params.get_value()
        spec = self._spec
        aer = diagnostics["_jam_state"]
        air_density = diagnostics["air_density"]
        pressure = diagnostics["pressure_full"]
        tke = self._tke(diagnostics, state.temperature.shape)
        omega = diagnostics.get("_dycore_fields", {}).get(
            "omega", jnp.zeros_like(state.temperature))

        if (
            self._scheme == "arg"
            and self._active_indices
            and jax.default_backend() == "mps"
            and _ham_activation_metal.is_available()
            and state.temperature.dtype == jnp.float32
            and not _ham_activation_metal.has_tracer(
                state, aer, air_density, pressure, tke, omega, params
            )
        ):
            state_tr = {
                k: state.tracers[k]
                for k in self._activating_mass_names
                if k in state.tracers
            }
            raw_run = (diagnostics.get("_tendency_run") or {}).get("tracers", {})
            run_tr = {
                k: raw_run[k]
                for k in self._activating_mass_names
                if k in raw_run
            }
            dt_sec = diagnostics.get("_dt_seconds", 0.0)
            prep_fn = _get_ham_arg_metal_prep_jit(
                spec, self._active_indices, self._activating_mass_names
            )
            cell_stack, mode_stack = prep_fn(
                state.temperature,
                state.specific_humidity,
                state_tr,
                run_tr,
                dt_sec,
                aer.r_dry,
                aer.number,
                air_density,
                pressure,
                tke,
                omega,
            )
            scale = params.aero_scale.astype(jnp.float32)
            (
                cdncact,
                activated_fraction,
                updraft_mean,
                number_frac,
                mass_frac,
            ) = _ham_activation_metal.run_ham_arg_metal(
                cell_stack=cell_stack,
                mode_stack=mode_stack,
                cell_shape=state.temperature.shape,
                w_min=params.w_min,
                fact_tke=params.fact_tke,
                w_sigma_min=params.w_sigma_min,
                w_scale=params.w_scale,
                aero_scale=scale,
                n_modes=len(spec.modes),
                active_indices=self._active_indices,
                sigma_g=self._sigma_g,
                cmedr2mmedr=self._cmedr2mmedr,
                n_pdf_bins=self._n_pdf_bins(),
            )
            tendency = PhysicsTendency.zeros(state.temperature.shape)
            return tendency, {
                **diagnostics,
                "activated_cdnc": cdncact,
                "activation_potential": cdncact,
                "activated_fraction": activated_fraction,
                "_jam_activation": JamActivationData(
                    number_frac=number_frac,
                    mass_frac=mass_frac,
                    number_scale=scale,
                ),
                UPDRAFT_MEAN_KEY: updraft_mean,
            }

        sigma_g = jnp.asarray(self._sigma_g)
        can_activate = jnp.asarray(self._can_activate)
        number_vol = aer.number * air_density[jnp.newaxis, ...]

        mass = self._mass_view(state, diagnostics)
        a_coef, b_coef = koehler_ab(spec, mass, state.temperature)

        # Broadcasting-native: never assume a fixed horizontal/level rank.
        # ``_jam_state`` fields are (n_modes, *cell); read the cell rank off
        # ``number_vol`` (one less axis than it) so every per-mode static
        # array (can_activate, sigma_g, cmedr2mmedr, ...) reshapes to
        # whatever ``*cell`` actually is -- a single column, a vectorized
        # block of columns, or a whole (nlev, ix, il) grid alike.
        ndim_cell = number_vol.ndim - 1
        can_activate_col = mode_col(can_activate, ndim_cell)

        if self._scheme == "lin_leaitch":
            # setphys.f90 enforces nw = 1 for ncd_activ = 1 (Lin & Leaitch
            # never uses the updraft PDF): mo_activ.f90:120-125's OWN
            # turbulent-velocity correction (1.33 vs 0.7) applies here.
            w, _ = ham_updraft(tke, omega, air_density, params.w_min,
                                params.fact_tke_lin_leaitch, n_pdf_bins=None,
                                w_scale=params.w_scale)
            updraft_mean = jnp.broadcast_to(w[0], state.temperature.shape)
            # convective-cut outputs (na_cv, cdncact_cv) are not part of
            # this term's contract -- only the stratiform pair is used.
            na, _na_cv, cdncact, _cdncact_cv = lin_leaitch(
                number_vol, can_activate, aer.r_wet, sigma_g, w[0],
            )
            n_total = jnp.sum(jnp.where(can_activate_col, number_vol, 0.0), axis=0)
            ratio = jnp.where(na > 0.0, cdncact / jnp.where(na > 0.0, na, 1.0), 0.0)
            ln_sigma = mode_col(jnp.log(sigma_g), ndim_cell)
            cut_frac = ham_logtail(
                aer.r_wet, jnp.full_like(aer.r_wet, LL_CRCUT_STRAT), ln_sigma,
            )
            # Per-mode split that EXACTLY reproduces cdncact when summed
            # against number_vol (Sigma cut_frac*number_vol = na by
            # construction, so scaling by cdncact/na preserves the total):
            # Lin & Leaitch has no native per-mode output (mo_activ.f90's
            # formula acts on the POOLED available number), so this is this
            # term's own, documented decomposition -- not a Fortran output.
            # Flagged for lead review: there is no second, independent, more
            # "correct" partition to check it against.
            number_frac = jnp.where(can_activate_col, cut_frac * ratio, 0.0)
            # Lin & Leaitch activates number only. The activated particles are
            # taken as each mode's largest, as HAM's ic_scav_nuc takes them for
            # this scheme (mo_ham_wetdep.f90:779-794): the mass share is the
            # mass tail beyond the radius whose number tail is number_frac.
            cmedr2mmedr = mode_col(jnp.asarray(self._cmedr2mmedr), ndim_cell)
            _, mass_tail = nucleation_scavenged_fraction(
                1.0 - 2.0 * number_frac, aer.r_wet, ln_sigma, cmedr2mmedr)
            mass_frac = jnp.where(can_activate_col, mass_tail, 0.0)
        else:
            n_pdf_bins = self._n_pdf_bins()
            if n_pdf_bins is None:
                w, pwpdf = ham_updraft(
                    tke, omega, air_density, params.w_min, params.fact_tke,
                    n_pdf_bins=None, w_sigma_min=params.w_sigma_min,
                    w_scale=params.w_scale,
                )
                updraft_mean = jnp.broadcast_to(w[0], state.temperature.shape)
            else:
                w_scale_arr = jnp.asarray(params.w_scale, dtype=jnp.asarray(tke).dtype)
                scale_ok = w_scale_arr > 0.0
                w_safe, pwpdf_safe = ham_updraft(
                    tke, omega, air_density, params.w_min, params.fact_tke,
                    n_pdf_bins=n_pdf_bins, w_sigma_min=params.w_sigma_min,
                    w_scale=jnp.where(scale_ok, w_scale_arr, 1.0),
                )
                weight = jnp.where(w_safe > ZEPS, pwpdf_safe, 0.0)
                total = jnp.sum(weight, axis=0)
                ok = scale_ok & (total > 0.0)
                updraft_mean = jnp.broadcast_to(
                    jnp.where(
                        ok,
                        jnp.sum(w_safe * weight, axis=0) / jnp.where(ok, total, 1.0),
                        0.0,
                    ),
                    state.temperature.shape,
                )
                w = jnp.where(scale_ok, w_safe, 0.0)
                pwpdf = jnp.where(scale_ok, pwpdf_safe, 0.0)
            esw = saturation_vapor_pressure(state.temperature, phase="water")
            cdncact, number_frac, mass_frac = ham_arg_fractions(
                aer.r_dry,
                number_vol,
                a_coef,
                b_coef,
                self._active_indices,
                self._sigma_g,
                self._cmedr2mmedr,
                w,
                pwpdf,
                state.temperature,
                pressure,
                state.specific_humidity,
                esw,
            )
            n_total = jnp.zeros_like(cdncact)
            for idx in self._active_indices:
                n_total = n_total + number_vol[idx]

        # ``aero_scale``: the one place the activated number is scaled; the
        # published keys below and the fraction derived from it all read it.
        scale = params.aero_scale.astype(cdncact.dtype)
        cdncact = cdncact * scale
        activated_fraction = jnp.where(
            n_total > 0.0, cdncact / jnp.where(n_total > 0.0, n_total, 1.0), 0.0)

        tendency = PhysicsTendency.zeros(state.temperature.shape)
        return tendency, {
            **diagnostics,
            "activated_cdnc": cdncact,
            # Alias, not a second computation (jax-gcm#1160): HAM's own
            # ``cdncact`` never has cloud_fraction baked in, so it already
            # IS the activation potential — see the module docstring.
            "activation_potential": cdncact,
            "activated_fraction": activated_fraction,
            "_jam_activation": JamActivationData(
                number_frac=number_frac, mass_frac=mass_frac,
                number_scale=scale,
            ),
            UPDRAFT_MEAN_KEY: updraft_mean,
        }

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
        if (
            self._scheme != "arg"
            or not self._active_indices
            or not _ham_activation_metal.is_available()
        ):
            return None
        params = self.params.get_value()
        aer = dyn_diag["_jam_state"]
        air_density = dyn_diag["air_density"]
        pressure = dyn_diag["pressure_full"]
        tke = self._tke(dyn_diag, vec_state.temperature.shape)
        omega = dyn_diag.get("_dycore_fields", {}).get(
            "omega", jnp.zeros_like(vec_state.temperature)
        )
        state_tr = {
            nm: state_tr_tup[tr_idx_map[nm]]
            for nm in self._activating_mass_names
            if nm in tr_idx_map
        }
        run_tr = {
            nm: acc_tr_list[tr_idx_map[nm]]
            for nm in self._activating_mass_names
            if nm in tr_idx_map
        }
        prep_fn = _get_ham_arg_metal_prep_jit(
            self._spec,
            self._active_indices,
            self._activating_mass_names,
        )
        cell_stack, mode_stack = prep_fn(
            vec_state.temperature,
            vec_state.specific_humidity,
            state_tr,
            run_tr,
            jnp.float32(dt_seconds),
            aer.r_dry,
            aer.number,
            air_density,
            pressure,
            tke,
            omega,
        )
        scale = params.aero_scale.astype(jnp.float32)
        (
            cdncact,
            activated_fraction,
            updraft_mean,
            number_frac,
            mass_frac,
        ) = _ham_activation_metal.run_ham_arg_metal(
            cell_stack=cell_stack,
            mode_stack=mode_stack,
            cell_shape=vec_state.temperature.shape,
            w_min=params.w_min,
            fact_tke=params.fact_tke,
            w_sigma_min=params.w_sigma_min,
            w_scale=params.w_scale,
            aero_scale=scale,
            n_modes=len(self._spec.modes),
            active_indices=self._active_indices,
            sigma_g=self._sigma_g,
            cmedr2mmedr=self._cmedr2mmedr,
            n_pdf_bins=self._n_pdf_bins(),
        )
        out_diag = {
            **dyn_diag,
            "activated_cdnc": cdncact,
            "activation_potential": cdncact,
            "activated_fraction": activated_fraction,
            "_jam_activation": JamActivationData(
                number_frac=number_frac,
                mass_frac=mass_frac,
                number_scale=scale,
            ),
            UPDRAFT_MEAN_KEY: updraft_mean,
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
        del stale_in_jax, forcing, terrain
        jam_mx = mlx_ctx.get("jam_mx")
        if (
            self._scheme != "arg"
            or not self._active_indices
            or self._spec.cloud_borne
            or vec_state.temperature.ndim != 2
            or jam_mx is None
            or not _ham_activation_metal.is_available()
            or not all(nm in tr_idx_map for nm in self._activating_mass_names)
        ):
            return None
        import mlx.core as mx
        import numpy as np
        from jcm.physics._mps_staged import get_col_diag_mlx, jax_to_mx

        params = self.params.get_value()
        cell_shape = vec_state.temperature.shape
        n_cells = int(cell_shape[0]) * int(cell_shape[1])

        tp_mx = mlx_ctx.get("tp_mx")
        if tp_mx is not None:
            t_mx = tp_mx[0].reshape(n_cells)
            p_mx = tp_mx[1].reshape(n_cells)
        else:
            t_mx = mx.array(np.array(vec_state.temperature, copy=False)).reshape(
                n_cells
            )
            p_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_full").reshape(
                n_cells
            )
        q_mx = mlx_ctx.get("q_mx")
        if q_mx is None:
            q_mx = mx.array(
                np.array(vec_state.specific_humidity, copy=False)
            )
            mlx_ctx["q_mx"] = q_mx
        q_flat_mx = q_mx.reshape(n_cells)
        rho_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")
        rho_flat_mx = rho_mx.reshape(n_cells)

        tke_mx = mlx_ctx.get("tke_mx")
        if tke_mx is None:
            if "vertical_diffusion" in dyn_diag:
                tke_mx = jax_to_mx(dyn_diag["vertical_diffusion"].tke).reshape(
                    n_cells
                )
            else:
                tke_mx = mx.zeros((n_cells,), dtype=mx.float32)
        else:
            tke_mx = tke_mx.reshape(n_cells)

        omega_j = dyn_diag.get("_dycore_fields", {}).get("omega")
        if omega_j is not None:
            omega_mx = mlx_ctx.get("omega_mx")
            if omega_mx is None:
                omega_mx = jax_to_mx(omega_j)
                mlx_ctx["omega_mx"] = omega_mx
            omega_flat_mx = omega_mx.reshape(n_cells)
        else:
            omega_flat_mx = mx.zeros((n_cells,), dtype=mx.float32)

        t_clip = mx.clip(t_mx, 50.0, 400.0)
        ln_esw = (
            -6096.9385 / t_clip
            + 21.2409642
            - 0.02711193 * t_clip
            + 1.673952e-5 * (t_clip * t_clip)
            + 2.433502 * mx.log(t_clip)
        )
        esw_flat_mx = mx.maximum(mx.exp(ln_esw), 1.17549435e-38)
        cell_in_mx = mx.stack(
            [
                t_mx,
                p_mx,
                q_flat_mx,
                esw_flat_mx,
                tke_mx,
                omega_flat_mx,
                rho_flat_mx,
            ],
            axis=0,
        )

        mode_sp_specs = []
        for idx_m in self._active_indices:
            mode = self._spec.modes[idx_m]
            sp_entries = []
            for sp in mode.species:
                nm = mass_name(sp, mode.short)
                nion, osm = HAM_ELECTROLYTE.get(sp, (0, 0.0))
                props = self._spec.species_props(sp)
                top_coef = (
                    float(nion * osm / props.molar_mass) if nion > 0 else 0.0
                )
                inv_dens = float(1.0 / props.density) if nion > 0 else 0.0
                sp_entries.append((tr_idx_map[nm], top_coef, inv_dens))
            mode_sp_specs.append(tuple(sp_entries))

        mode_in_mx = _ham_activation_metal.build_koehler_mode_stack_mlx(
            state_tr_mx=state_tr_mx,
            acc_tr_mx=acc_tr_mx,
            jam_mx=jam_mx,
            cell_in_mx=cell_in_mx,
            dt_f=float(dt_seconds),
            active_indices=self._active_indices,
            mode_sp_specs=tuple(mode_sp_specs),
        )
        need_jax_frac = mlx_ctx.get("act_jax_readers") != ()
        mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
        ph_3d = mlx_ctx.get("mlx_out3d_placeholders", {}).get("cld_3d")
        defer_jax_cell = (
            mlx_out3d_accum is not None
            and not need_jax_frac
            and not mlx_ctx.get("act_cell_jax_readers")
            and not mlx_ctx.get("materialize_final_carry", False)
            and ph_3d is not None
        )
        (
            cdncact,
            activated_fraction,
            updraft_mean,
            number_frac,
            mass_frac,
            frac_3d_mx,
            cdncact_mx,
            scale_f,
            scale_j,
        ) = _ham_activation_metal.run_ham_arg_mlx(
            cell_in_mx=cell_in_mx,
            mode_in_mx=mode_in_mx,
            cell_shape=vec_state.temperature.shape,
            w_min=params.w_min,
            fact_tke=params.fact_tke,
            w_sigma_min=params.w_sigma_min,
            w_scale=params.w_scale,
            aero_scale=params.aero_scale,
            n_modes=len(self._spec.modes),
            active_indices=self._active_indices,
            sigma_g=self._sigma_g,
            cmedr2mmedr=self._cmedr2mmedr,
            n_pdf_bins=self._n_pdf_bins(),
            mps_dev=mps_dev,
            need_jax_frac=need_jax_frac,
            mlx_out3d_accum=mlx_out3d_accum,
            defer_jax_cell=defer_jax_cell,
            ph_3d=ph_3d,
        )
        mlx_ctx["jam_act_frac_mx"] = frac_3d_mx
        mlx_ctx["cdncact_mx"] = cdncact_mx
        mlx_ctx["act_number_scale"] = scale_f
        out_diag = {
            **dyn_diag,
            "activated_cdnc": cdncact,
            "activation_potential": cdncact,
            "activated_fraction": activated_fraction,
            "_jam_activation": JamActivationData(
                number_frac=number_frac,
                mass_frac=mass_frac,
                number_scale=scale_j,
            ),
            UPDRAFT_MEAN_KEY: updraft_mean,
        }
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, out_diag
