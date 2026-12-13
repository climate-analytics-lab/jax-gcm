"""``IceNucleation``: ECHAM-HAM's aerosol inputs to mixed-phase freezing (#953).

Computes, from the prognostic JAM population, the eight fields
``mo_ham_freezing.f90::ham_IN_setup`` hands to the two-moment cloud scheme's
heterogeneous mixed-phase freezing (``het_mxphase_freezing``): the dust and
black-carbon fractions of the activated droplets (immersion) and of the
insoluble aerosol (contact), and the insoluble-mode wet radii. They are
published as ``freezing_aerosol``; the 2M scheme then freezes supercooled
cloud water at ECHAM-HAM's contact and immersion rates instead of its
aerosol-free DeMott (2010) closure. The partition and the MAM4 -> HAM class
mapping are in :mod:`jcm.physics.aerosol.jam.ice_nucleation.ham_freezing`.

Runs after ``ArgActivation`` (its per-mode activated fraction gives HAM's
``nact_strat``) in the JAM block ahead of the cloud microphysics.
"""

from __future__ import annotations

from typing import ClassVar

import jax.numpy as jnp

from jcm.physics.aerosol.jam.removal_split import split_view
from jcm.physics.aerosol.jam.ice_nucleation.ham_freezing import (
    MAM4_FREEZING_CLASSES,
    HamFreezingClasses,
    ham_cirrus_aerosol,
    ham_freezing_aerosol,
)
from jcm.physics.aerosol.jam.microphysics.mam4_data import MAM4_SPEC
from jcm.physics.aerosol.jam.population import ModalAerosolSpec
from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics_interface import PhysicsTendency

_FRACTION = {"units": "1"}
FREEZING_AEROSOL_OUTPUT_ATTRS: dict[str, dict[str, str]] = {
    "freezing_aerosol.dust_soluble": {
        **_FRACTION,
        "long_name": "dust fraction of activated droplets (immersion freezing, HAM pfracdusol)"},
    "freezing_aerosol.dust_insoluble_accumulation": {
        **_FRACTION,
        "long_name": "insoluble accumulation dust fraction of insoluble aerosol (HAM pfracduai)"},
    "freezing_aerosol.dust_insoluble_coarse": {
        **_FRACTION,
        "long_name": "insoluble coarse dust fraction of insoluble aerosol (HAM pfracduci)"},
    "freezing_aerosol.bc_soluble": {
        **_FRACTION,
        "long_name": "black-carbon fraction of activated droplets (immersion freezing, HAM pfracbcsol)"},
    "freezing_aerosol.bc_insoluble": {
        **_FRACTION,
        "long_name": "black-carbon fraction of insoluble aerosol (HAM pfracbcinsol)"},
    "freezing_aerosol.wet_radius_insoluble_aitken": {
        "units": "m", "long_name": "wet radius of the insoluble Aitken class (HAM prwetki)"},
    "freezing_aerosol.wet_radius_insoluble_accumulation": {
        "units": "m", "long_name": "wet radius of the insoluble accumulation class (HAM prwetai)"},
    "freezing_aerosol.wet_radius_insoluble_coarse": {
        "units": "m", "long_name": "wet radius of the insoluble coarse class (HAM prwetci)"},
}


class IceNucleation(PhysicsTerm):
    """HAM's mixed-phase freezing inputs from the JAM population."""

    name: ClassVar[str] = "jam_ice_nucleation"
    category: ClassVar[str] = "aerosol_ice_nucleation"
    requires: ClassVar[tuple[str, ...]] = (
        "air_density", "_jam_state", "_jam_activation", "activated_cdnc",
    )
    provides: ClassVar[tuple[str, ...]] = ("freezing_aerosol",)
    output_attrs: ClassVar[dict[str, dict[str, str]]] = FREEZING_AEROSOL_OUTPUT_ATTRS

    def __init__(
        self,
        *,
        spec: ModalAerosolSpec | None = None,
        classes: HamFreezingClasses | None = None,
    ):
        """Hold the population and its HAM freezing-class mapping.

        ``classes`` defaults to the population's own ``spec.freezing_roles``
        when it sets one (M7), else the MAM4 mapping; a population with other
        class names and no ``freezing_roles`` of its own must say explicitly
        which of its classes play HAM's roles.
        """
        self._spec = spec or MAM4_SPEC
        self._classes = classes or self._spec.freezing_roles or MAM4_FREEZING_CLASSES
        known = set(self._spec.mode_shorts)
        named = set(self._classes.soluble) | {
            s for s in (self._classes.insoluble_aitken,
                        self._classes.insoluble_accumulation,
                        self._classes.insoluble_coarse) if s is not None}
        if not named <= known:
            raise ValueError(
                f"HAM freezing classes {sorted(named - known)} are not classes of "
                f"the population {sorted(known)}; pass classes= to name the "
                "population's own classes.")
        self._classes.validate(self._spec)

    def __call__(self, state, diagnostics, forcing, terrain):
        spec = self._spec
        rho = diagnostics["air_density"]
        aer = diagnostics["_jam_state"]
        act = diagnostics["_jam_activation"]
        view = split_view(spec, state, diagnostics)
        zeros = jnp.zeros_like(rho)

        def tracer(name):
            return view.get(name, zeros)

        classes = self._classes
        named = set(classes.soluble) | {
            s for s in (classes.insoluble_aitken, classes.insoluble_accumulation,
                        classes.insoluble_coarse) if s is not None}
        # Composition of a class: its interstitial plus cloud-borne mass,
        # floored at zero. HAM takes the composition, the activation and the
        # insoluble number from one time level (pxtm1). Here the composition
        # and the insoluble number are the step-start tracers, while the
        # activated number and the wet radii are the core's post-step state
        # that ARG activates from (``_jam_state``), so the activated classes
        # sum to the ``activated_cdnc`` the 2M scheme receives. The core's
        # aging and condensation within the step shift the ratios by that
        # step's increment only.
        masses = {}
        for short in named:
            for sp in spec.mode(short).species:
                masses[(sp, short)] = jnp.maximum(
                    tracer(mass_name(sp, short))
                    + tracer(mass_name(sp, short, cloud_borne=True)), 0.0)
        cirrus_modes = spec.cirrus_aerosol_modes or ()
        number, wet_radius, activated, cirrus_number = {}, {}, {}, {}
        for i, mode in enumerate(spec.modes):
            if not mode.soluble:
                number[mode.short] = jnp.maximum(
                    tracer(number_name(mode.short))
                    + tracer(number_name(mode.short, cloud_borne=True)), 0.0)
            wet_radius[mode.short] = aer.r_wet[i]
            # HAM's nact_strat: ARG's activated fraction of the class times the
            # number ARG activated it from (floored at 0 as ARG floors it), so
            # the classes sum to ``activated_cdnc``. ``number_scale`` is the
            # ``aero_scale`` factor the activation term put on
            # ``activated_cdnc``; applying it here keeps the classes summing
            # to that CDNC, so the freezing fractions (class number over
            # ``activated_cdnc``) do not depend on it.
            activated[mode.short] = (
                act.number_frac[i] * jnp.maximum(aer.number[i], 0.0) * rho
                * act.number_scale)
            if mode.short in cirrus_modes:
                # ham_cirrus_aerosol's pascs wants HAM's own post-step value
                # (pxtm1 + pxtte*ztmst, mo_ham_freezing.f90:130) -- the SAME
                # core post-step number ``activated`` above already uses, not
                # the step-start interstitial tracer ``number`` (above) uses
                # for the mixed-phase fractions (see ham_cirrus_aerosol's
                # docstring).
                cirrus_number[mode.short] = jnp.maximum(aer.number[i], 0.0)

        freezing = ham_freezing_aerosol(
            spec, classes, masses, number, activated, wet_radius, rho,
            diagnostics["activated_cdnc"],
        )
        tendency = PhysicsTendency.zeros(state.temperature.shape)
        diagnostics = {**diagnostics, "freezing_aerosol": freezing}
        if spec.cirrus_aerosol_modes is not None:
            _pascs, papnx, _paprx = ham_cirrus_aerosol(
                spec, cirrus_number, wet_radius[spec.accumulation_mode], rho)
            diagnostics = {**diagnostics, "cirrus_aerosol_number": papnx}
        return tendency, diagnostics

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
        spec = self._spec
        if spec.cloud_borne or vec_state.temperature.ndim != 2:
            return None
        jam_mx = mlx_ctx.get("jam_mx")
        act_frac_mx = mlx_ctx.get("jam_act_frac_mx")
        if jam_mx is None or act_frac_mx is None:
            return None
        from jcm.physics.aerosol.jam.ice_nucleation import _ice_nuc_metal

        if not _ice_nuc_metal.is_available():
            return None

        classes = self._classes
        named = set(classes.soluble) | {
            s
            for s in (
                classes.insoluble_aitken,
                classes.insoluble_accumulation,
                classes.insoluble_coarse,
            )
            if s is not None
        }
        needed_tr = [
            mass_name(sp, short)
            for short in named
            for sp in spec.mode(short).species
        ] + [number_name(m.short) for m in spec.modes if not m.soluble]
        if not all(nm in tr_idx_map for nm in needed_tr):
            return None

        import mlx.core as mx
        import numpy as np

        rho_mx = mlx_ctx.get("air_density_mx")
        if rho_mx is None:
            rho_mx = mx.array(np.array(dyn_diag["air_density"], copy=False))
            mlx_ctx["air_density_mx"] = rho_mx
        cdnc_mx = mlx_ctx.get("cdncact_mx")
        if cdnc_mx is None:
            cdnc_mx = mx.array(np.array(dyn_diag["activated_cdnc"], copy=False))
        num_scale_f = float(mlx_ctx.get("act_number_scale", 1.0))

        mlx_out3d_accum = mlx_ctx.get("mlx_out3d_accum")
        defer_out = mlx_out3d_accum is not None

        out_ice_mx, fa, papnx = _ice_nuc_metal.run_ice_nucleation_mlx(
            spec=spec,
            classes=classes,
            tr_idx_map=tr_idx_map,
            state_tr_mx=state_tr_mx,
            acc_tr_mx=acc_tr_mx,
            jam_mx=jam_mx,
            num_frac_mx=act_frac_mx[0],
            rho_mx=rho_mx,
            cdnc_mx=cdnc_mx,
            dt_f=float(dt_seconds),
            num_scale_f=num_scale_f,
            mps_dev=mps_dev,
            skip_jax_unpack=defer_out,
        )
        mlx_ctx["ice_nuc_mx"] = out_ice_mx
        if defer_out:
            prev_acc = mlx_out3d_accum.get("ice_nuc")
            mlx_out3d_accum["ice_nuc"] = (
                out_ice_mx if prev_acc is None else (prev_acc + out_ice_mx)
            )
            ph = mlx_ctx.get("mlx_out3d_placeholders", {})
            fa_ph = ph.get("freezing_aerosol") or dyn_diag.get("freezing_aerosol")
            out_diag = {**dyn_diag, "freezing_aerosol": fa_ph}
            if spec.cirrus_aerosol_modes is not None:
                pap_ph = ph.get("cirrus_aerosol_number")
                if pap_ph is None:
                    pap_ph = dyn_diag.get("cirrus_aerosol_number")
                out_diag["cirrus_aerosol_number"] = pap_ph
            return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, out_diag

        out_diag = {**dyn_diag, "freezing_aerosol": fa}
        if papnx is not None:
            out_diag["cirrus_aerosol_number"] = papnx
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, out_diag
