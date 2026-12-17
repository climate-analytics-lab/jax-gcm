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
        # AeroCom deposition fluxes (jax-gcm#581): the column integral of the
        # removal tendency, accumulated onto the per-step-reset keys. The donor
        # cell telescopes (what leaves a layer enters the one below), so that
        # integral is exactly the flux out of the lowest layer,
        # ``surf_flux[k] == -sum_lev(dq_dt * rho * dz)``, without 3-D column sums.
        from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
            DEPOSITED_SPECIES,
            SPLIT_SPECIES,
            _species_of,
        )
        horiz = air_density.shape[1:]
        f_dtype = air_density.dtype
        zero_2d = jnp.zeros(horiz, dtype=f_dtype)
        sp_totals: dict[str, jnp.ndarray] = {}
        # Separate the dust dry sinks so lifetime changes can be attributed
        # to settling versus surface collection rather than to their sum.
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
