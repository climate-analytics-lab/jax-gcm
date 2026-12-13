"""``PrescribedOxidants`` — prescribed oxidant fields for the JAM sulfur chemistry.

The gas-phase (DMS+OH/NO₃, SO₂+OH) and aqueous (SO₂+H₂O₂/O₃) sulfur oxidation
need OH, NO₃, O₃ and H₂O₂. Two sources are supported:

**File-based climatology** (preferred): when ``forcing.oxidant_vmr`` is
populated (``forcing.oxidants_file`` in the Hydra config, loaded by
``jcm.forcing.read_oxidant_vmr`` — e.g. the HAMMOZ/MACC
``ham_oxidants_monthly_T63L47_macc.nc``), the four species arrive as monthly
mole-fraction fields already on the model levels. The VMR → molec cm⁻³
conversion needs the instantaneous T and p, which only this term has, so the
forcing keeps VMR and :func:`oxidant_field_from_vmr` converts here.

**Analytic interim proxies** (fallback, issue #496): when no climatology is
supplied the fields are *derived from fields jcm already carries* so the chain
runs and is testable without new input data:

* **O₃** — reused from ``diagnostics["chemistry"].ozone_vmr`` (the
  ``SimpleChemistry`` ozone field; mole-fraction = ``ozone_vmr·1e-6``, matching
  RRTMGP's convention). Falls back to a fixed tropospheric value.
* **OH** — daytime photochemical proxy ``∝ cos(zenith)·[O₃]`` (O(¹D)+H₂O source
  scales with O₃ photolysis), reusing ``diagnostics["radiation"].cos_zenith``.
* **H₂O₂** — a reservoir species (multi-day lifetime); a boundary-layer-weighted
  prescribed profile (not the instantaneous cos-zenith).
* **NO₃** — nighttime oxidant ``∝ (1−cos zenith)·[O₃]``.

Chemistry + radiation run **after** the JAM block in ``echam_physics``, so both
are read from the **previous step's carry** with a fallback (the pattern ARG
uses for ``vertical_diffusion``); on the first step the fallbacks apply.

All scales are differentiable :class:`OxidantParameters` so the interim fields
can be calibrated and later swapped for a real climatology. Output number
densities are in **molec cm⁻³** (the unit gas-kinetic rate constants expect).
"""

from __future__ import annotations

from typing import ClassVar

import jax.numpy as jnp
import tree_math
from flax import nnx

import jcm.constants as c
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics_interface import PhysicsTendency

# Reference mole fractions for the proxy scalings.
_O3_REF = 4.0e-8        # 40 ppbv — typical tropospheric O₃
_P_REF = 1.0e5          # Pa — surface pressure scale for BL weighting


@tree_math.struct
class OxidantField:
    """Prescribed oxidant number densities [molec cm⁻³], ``(nlev, ncols)``."""

    oh: jnp.ndarray      # hydroxyl radical
    no3: jnp.ndarray     # nitrate radical (night)
    o3: jnp.ndarray      # ozone
    h2o2: jnp.ndarray    # hydrogen peroxide


@tree_math.struct
class OxidantParameters:
    """Tunable scales for the interim oxidant proxies (differentiable)."""

    oh_ref: jnp.ndarray        # peak daytime OH [molec cm⁻³]
    h2o2_ref_vmr: jnp.ndarray  # surface H₂O₂ mole fraction
    no3_ref_vmr: jnp.ndarray   # nighttime NO₃ mole fraction
    o3_fallback_vmr: jnp.ndarray   # O₃ mole fraction when chemistry absent
    cos_zenith_fallback: jnp.ndarray  # cos(SZA) when radiation absent

    @classmethod
    def default(cls) -> "OxidantParameters":
        return cls(
            oh_ref=jnp.asarray(2.5e6),
            h2o2_ref_vmr=jnp.asarray(5.0e-10),   # 0.5 ppbv
            no3_ref_vmr=jnp.asarray(1.0e-12),    # 1 pptv
            o3_fallback_vmr=jnp.asarray(4.0e-8),  # 40 ppbv
            cos_zenith_fallback=jnp.asarray(0.25),
        )


def air_number_density(temperature: jnp.ndarray,
                       pressure: jnp.ndarray) -> jnp.ndarray:
    """Air number density [molec cm⁻³] from the ideal gas law ``n = P/(k_B T)``.

    Written as ``(P * (1e-6/k_B)) / T`` rather than ``P / (k_B T) * 1e-6``
    (#971, found while fixing an unrelated DMS gradient that turned out to
    trace here): the reverse pass of a division by ``k_B·T`` needs
    ``(k_B·T)**2``, and ``k_B·T`` is ~1e-21 to ~4e-21 over the *entire*
    atmospheric temperature range (200-320 K), so its square is always
    below float32's smallest normal and XLA flushes it to 0 -- this is
    `JAX_gotchas.md` class 4's own canonical example
    (``(h·c)/(k·T)``), transplanted to a quantity every JAM gas-phase rate
    reads. ``d(n_air)/dT`` was therefore ``-inf`` at *every* ordinary
    temperature, not an edge case. Folding ``1e-6/k_B`` into the numerator
    makes the differentiated denominator ``T`` itself (``T**2`` ~ 1e4-1e5,
    nowhere near underflow); the value is unchanged to float32 rounding.
    """
    return (pressure * (1.0e-6 / c.ak)) / temperature


def oxidant_field(
    temperature: jnp.ndarray,
    pressure: jnp.ndarray,
    o3_vmr_ppmv: jnp.ndarray,
    cos_zenith: jnp.ndarray,
    params: OxidantParameters,
) -> OxidantField:
    """Build the interim oxidant number densities (see module docstring).

    Args:
        temperature: ``(nlev, ncols)`` [K].
        pressure: ``(nlev, ncols)`` [Pa].
        o3_vmr_ppmv: ozone, in the ``SimpleChemistry`` ppmv-style unit
            (mole fraction = ``·1e-6``); ``(nlev, ncols)``.
        cos_zenith: cosine solar zenith angle, broadcast to ``(nlev, ncols)``.
        params: tunable scales.

    """
    n_air = air_number_density(temperature, pressure)
    o3_molefrac = jnp.maximum(o3_vmr_ppmv * 1.0e-6, 0.0)
    n_o3 = o3_molefrac * n_air
    cosz = jnp.clip(cos_zenith, 0.0, 1.0)
    o3_ratio = jnp.clip(o3_molefrac / _O3_REF, 0.0, 5.0)
    p_weight = jnp.clip(pressure / _P_REF, 0.0, 1.0)

    # OH: daytime photochemical proxy ∝ cos(zenith)·[O₃ relative to typical].
    oh = params.oh_ref * cosz * o3_ratio

    # H₂O₂: reservoir; boundary-layer-weighted prescribed mole fraction.
    n_h2o2 = params.h2o2_ref_vmr * p_weight * n_air

    # NO₃: nighttime, O₃-scaled.
    n_no3 = params.no3_ref_vmr * (1.0 - cosz) * o3_ratio * n_air

    return OxidantField(
        oh=jnp.maximum(oh, 0.0),
        no3=jnp.maximum(n_no3, 0.0),
        o3=jnp.maximum(n_o3, 0.0),
        h2o2=jnp.maximum(n_h2o2, 0.0),
    )


def oxidant_field_from_vmr(
    temperature: jnp.ndarray,
    pressure: jnp.ndarray,
    vmr: dict,
) -> OxidantField:
    """Build oxidant number densities from prescribed mole fractions.

    Args:
        temperature: ``(nlev, ncols)`` [K].
        pressure: ``(nlev, ncols)`` [Pa].
        vmr: mapping with keys ``oh``/``no3``/``o3``/``h2o2`` of mole-fraction
            fields [mole/mole] on the model levels (``forcing.oxidant_vmr``
            after ``select(date)``). Each field may arrive as ``(nlev, ncols)``
            or ``(nlev, lon, lat)`` depending on whether the physics host runs
            column-vectorized; it is reshaped to ``temperature``'s shape, which
            raises at trace time on a size mismatch (the loader validates the
            grid, so a mismatch is a wiring bug — never silently zero).

    Returns:
        :class:`OxidantField` in molec cm⁻³ (the unit the gas-kinetic and
        aqueous rate expressions consume).

    """
    n_air = air_number_density(temperature, pressure)

    def n_of(name):
        v = jnp.reshape(jnp.asarray(vmr[name]), temperature.shape)
        return jnp.maximum(v, 0.0) * n_air

    return OxidantField(
        oh=n_of("oh"), no3=n_of("no3"), o3=n_of("o3"), h2o2=n_of("h2o2"),
    )


class PrescribedOxidants(PhysicsTerm):
    """Write the ``oxidants`` diagnostic for the sulfur chemistry.

    Uses the prescribed climatology from ``forcing.oxidant_vmr`` when present;
    otherwise falls back to the analytic interim proxies (module docstring).
    """

    name: ClassVar[str] = "jam_prescribed_oxidants"
    category: ClassVar[str] = "aerosol_oxidants"
    requires: ClassVar[tuple[str, ...]] = ("pressure_full",)
    provides: ClassVar[tuple[str, ...]] = ("oxidants",)
    # ``"chemistry"`` (real O3) and ``"radiation"`` (real cos(SZA)) are read
    # OPTIONALLY (module docstring): this term runs before both in the
    # default ``echam_physics`` order, so when they ARE present the value
    # is last step's, which is fine for a slowly-varying climatological
    # input; when a composition carries neither (or on the first step) the
    # ``o3_fallback_vmr``/``cos_zenith_fallback`` params take over. Both
    # patterns (cross-step lag and composition-optional) are deliberate,
    # not an accidental stale read (jax-gcm#673).
    optional_requires: ClassVar[tuple[str, ...]] = ("chemistry", "radiation")

    def __init__(self, params: OxidantParameters | None = None):
        """Hold the (differentiable) oxidant scales."""
        self.params = nnx.Param(params or OxidantParameters.default())

    def __call__(self, state, diagnostics, forcing, terrain):
        params = self.params.get_value()
        temperature = state.temperature
        pressure = diagnostics["pressure_full"]

        # Prefer the prescribed climatology. Presence of ``oxidant_vmr`` is
        # pytree *structure* (set once at forcing build time), so this Python
        # branch is resolved at trace time — no lax.cond needed.
        ox_vmr = (
            getattr(forcing, "oxidant_vmr", None) if forcing is not None
            else None
        )
        if ox_vmr is not None:
            field = oxidant_field_from_vmr(temperature, pressure, ox_vmr)
            tendency = PhysicsTendency.zeros(temperature.shape)
            return tendency, {**diagnostics, "oxidants": field}

        # O₃ and solar geometry are produced *after* the aerosol block, so read
        # them from the previous-step carry; fall back on step 1 / the probe.
        chemistry = diagnostics.get("chemistry")
        o3_vmr = (
            chemistry.ozone_vmr if chemistry is not None
            else jnp.full_like(temperature, params.o3_fallback_vmr * 1.0e6)
        )
        radiation = diagnostics.get("radiation")
        cosz = (
            jnp.broadcast_to(radiation.cos_zenith, temperature.shape)
            if radiation is not None
            else jnp.full_like(temperature, params.cos_zenith_fallback)
        )

        field = oxidant_field(temperature, pressure, o3_vmr, cosz, params)
        tendency = PhysicsTendency.zeros(temperature.shape)
        return tendency, {**diagnostics, "oxidants": field}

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
        del state_tr_mx, stale_in_jax, tr_idx_map, dt_seconds, terrain
        from . import _sulfur_metal

        if not _sulfur_metal.is_available():
            return None
        out_diag = _sulfur_metal.run_oxidants_mlx(
            term=self,
            vec_state=vec_state,
            mlx_ctx=mlx_ctx,
            dyn_diag=dyn_diag,
            forcing=forcing,
            mps_dev=mps_dev,
        )
        if out_diag is None:
            return None
        return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, out_diag
