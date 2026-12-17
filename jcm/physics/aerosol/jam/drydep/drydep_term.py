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
    # absent (``_u_star``'s ``else`` branch). The cloud-borne carry
    # (``CARRY_KEY``) is read only when the population carries a cloud-borne
    # phase; ``__init__`` then adds it to the instance's ``requires``, which
    # ``_validate_ordering`` enforces.
    optional_requires: ClassVar[tuple[str, ...]] = (
        "vertical_diffusion", CARRY_KEY,
    )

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

        # Operator splitting: deposit what sedimentation left, not the
        # step-start state (see ``removal_split``). Deposition acts on the
        # bottom layer only, so only the working value of ``q[-1]`` is formed
        # (the value ``split_view`` gives for that layer), and the flux
        # integrals reduce to that one layer: no 3-D view or 3-D column sums.
        #  * Interstitial tracers: the step-start value plus ``dt`` times the
        #    running tendency of the terms already run this step
        #    (``_tendency_run``).
        #  * Cloud-borne tracers (``CARRY_KEY``): the removal terms integrate
        #    them sequentially in the carry, so the carry already holds what the
        #    earlier terms left and no tendency is added.
        # Both are floored at 0: removal on a negative (ringing) value would
        # inject mass (see the wetdep note).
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
            # A scalar leaf is a structural-probe placeholder, not a tendency
            # (``working_tracers`` skips it the same way).
            if base is not None and r_tr is not None and jnp.ndim(r_tr) == jnp.ndim(base):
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
                # Implicit (exponential) removal over the step, bounded to
                # ≤100% of the layer's mass: q(t+dt) = q·exp(-loss_rate·dt).
                # An explicit ``-loss_rate·q`` step overshoots into a
                # sign-flipped runaway when ``loss_rate·dt > 1`` (large
                # deposition velocity for the coarse mode over a thin surface
                # layer) — the same instability that NaNs wet deposition.
                # ``1 - exp(-x)`` is unconditionally stable for any x ≥ 0.
                removed_frac_by_moment[moment] = -jnp.expm1(-loss_rate * dt)

            named_moments = [(0, number_name(mode.short))] + [
                (3, mass_name(sp, mode.short)) for sp in mode.species
            ]
            # A prognostic cloud-borne phase (#602) deposits too — CAM's
            # ``aero_model_drydep`` treatment, using the mode's interstitial
            # deposition velocity (CAM's droplet-resolved ``jvlc=3,4``
            # velocities are a refinement). Small next to wet removal, but it
            # keeps a surface-layer cloud from becoming a sink-less corner.
            if self._spec.cloud_borne:
                named_moments += [
                    (0, number_name(mode.short, cloud_borne=True))
                ] + [
                    (3, mass_name(sp, mode.short, cloud_borne=True))
                    for sp in mode.species
                ]
            for moment, nm in named_moments:
                q_sfc, q_dtype = _q_sfc_and_dtype(nm)
                # The removed fraction carries the float64 parameters under
                # x64 (pySES runs float32 physics there), so the tendency is
                # pinned to the tracer's dtype before the scatter (#770).
                tend_sfc = (-(removed_frac_by_moment[moment] * q_sfc) / dt).astype(q_dtype)
                # AeroCom deposition fluxes (jax-gcm#581): turbulent/Brownian
                # dry removal belongs in ``dry_*`` alongside gravitational
                # settling. The flux is the column integral of the removal
                # tendency, which for a bottom-layer-only sink is
                # ``-tend * rho * dz`` of that layer. Cloud-borne removals go
                # into the carry rather than the tendency, so they are
                # accumulated here explicitly.
                flx_sfc = -(tend_sfc * dm_sfc)
                sp = _species_of(nm)
                if sp is not None and sp in DEPOSITED_SPECIES:
                    sp_totals[sp] = (
                        sp_totals[sp] + flx_sfc if sp in sp_totals else flx_sfc
                    )
                # Separate the dust dry sinks so lifetime changes can be
                # attributed to settling versus surface collection rather than
                # to their sum.
                if nm.startswith(("m_du_", "mc_du_")):
                    turb_dry_du = turb_dry_du + flx_sfc

                # Cloud-borne removals are integrated into the carry (rate *
                # dt, as ``cloud_borne_store.apply_updates`` does); only
                # interstitial removals leave as a tendency.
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
