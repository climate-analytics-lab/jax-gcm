"""``SulfurGasChemistry`` — gas-phase DMS/SO₂ oxidation feeding MAM4 (#496).

Port of ECHAM-HAM's ``mo_ham_chemistry.f90::ham_gas_chemistry`` (the
prescribed-oxidant HAM sulfur scheme), with one adaptation for the MAM4-JAX
coupling: where HAM converts SO₂+OH (and the DMS "MSA" branch) **directly** to
particulate SO₄, here those route to **gas-phase H₂SO₄** (``g_h2so4``) so the
MAM4 core does the gas→particle step (condensation + nucleation).

Reactions (rate constants verbatim from HAM, cm³ molec⁻¹ s⁻¹):

* DMS + OH (abstraction)  ``k1 = 9.6e-12·exp(-234/T)``
* DMS + OH (addition)     ``k2 = 1.7e-42·exp(7810/T)·[O₂] / (1 + 5.5e-31·exp(7460/T)·[O₂])``
  → branch ``f_so2 = (k1 + 0.75·k2)/(k1+k2)`` to SO₂; the rest to H₂SO₄ (MSA-as-sulfate).
* DMS + NO₃               ``k3 = 1.9e-13·exp(520/T)`` → SO₂  (night)
* SO₂ + OH + M            Troe ``k0=4.0e-31·(T/300)^-3.3``, ``k∞=2.0e-12``, ``Fc=0.45`` → H₂SO₄

Day/night is handled continuously through the oxidant fields themselves
(:mod:`oxidants` gives OH ∝ cos(zenith), NO₃ ∝ 1−cos(zenith)). Each precursor is
integrated over the physics step with a stable exponential decay. Sulfur is
conserved atom-for-atom (DMS→SO₂→H₂SO₄ each carry one S).

SOAG production defaults to zero here. The CAM6 prescribed VOC-yield source
is supplied through the emissions reader (``jcm.data.emissions.cam6_soa``),
not through the historical uniform boundary-layer production stub.
"""

from __future__ import annotations

import dataclasses
import math
from typing import ClassVar

import jax.numpy as jnp
import tree_math
from flax import nnx

from jcm.physics.aerosol.jam.chemistry.oxidants import air_number_density
from jcm.physics.aerosol.jam.gas_species import GAS_SPECIES, SULFUR_GASES
from jcm.physics.aerosol.jam.tracer_layout import gas_name, gas_tracer_specs
from jcm.physics.physics_term import PhysicsTerm, TracerSpec
from jcm.physics_interface import PhysicsTendency

# Molar-mass conversion factors (mass mixing ratio), from the gas table.
_M_DMS = GAS_SPECIES["dms"].molar_mass
_M_SO2 = GAS_SPECIES["so2"].molar_mass
_M_H2SO4 = GAS_SPECIES["h2so4"].molar_mass
_CONV_DMS_SO2 = _M_SO2 / _M_DMS
_CONV_DMS_H2SO4 = _M_H2SO4 / _M_DMS
_CONV_SO2_H2SO4 = _M_H2SO4 / _M_SO2

_TINY = 1.0e-30
_P_REF = 1.0e5   # Pa — BL weighting for the interim SOAG source

# --- Gas-phase oxidation rate-constant coefficients -----------------------
# These are *empirical* Arrhenius / Troe parameters from the laboratory
# kinetics literature (JPL/DeMore & IUPAC/Atkinson evaluations), reproduced
# verbatim from ECHAM-HAM (``mo_ham_chemistry.f90``). They are measured
# reaction coefficients — **not** physical constants — so they cannot be
# derived from :mod:`jcm.constants`; they are the fixed published values.
# Arrhenius form k = A·exp(−Ea/RT), written here as A·exp(±C/T) with C = Ea/R.

# DMS + OH (Atkinson). Two channels:
#   H-abstraction:  k1 = 9.6e-12·exp(−234/T)
#   OH-addition:    k2 = 1.7e-42·exp(7810/T)·[O₂] / (1 + 5.5e-31·exp(7460/T)·[O₂])
_DMS_OH_ABS_A, _DMS_OH_ABS_C = 9.6e-12, 234.0
_DMS_OH_ADD_A, _DMS_OH_ADD_C = 1.7e-42, 7810.0
_DMS_OH_ADD_DEN_A, _DMS_OH_ADD_DEN_C = 5.5e-31, 7460.0
# 1.7e-42 underflows float32, so its log is folded into the exponent below.
_LN_DMS_OH_ADD_A = math.log(_DMS_OH_ADD_A)
_LN_DMS_OH_ADD_DEN_A = math.log(_DMS_OH_ADD_DEN_A)
_O2_FRAC = 0.21   # molar fraction of O₂ in air

# SO₂ + OH + M → HSO₃ (→ H₂SO₄), Troe termolecular (JPL):
#   k0 = k0_300·(T/300)^−n (low-P limit), k_inf (high-P limit), Fc broadening.
_SO2_OH_K0_300, _SO2_OH_K0_N = 4.0e-31, 3.3
_SO2_OH_KINF = 2.0e-12
_SO2_OH_FC = 0.45   # Troe broadening factor (measured, not a tuning knob)

# DMS + NO₃ → HNO₃ + products (night), Atkinson:  k3 = 1.9e-13·exp(520/T)
_DMS_NO3_A, _DMS_NO3_C = 1.9e-13, 520.0


def _k_dms_oh(t: jnp.ndarray, n_air: jnp.ndarray):
    """DMS+OH abstraction (k1) and addition (k2) rates [cm³ molec⁻¹ s⁻¹].

    ``k2 = A·exp(C/T)·[O₂] / (1 + B·exp(D/T)·[O₂])`` is evaluated in log
    space, ``exp(ln A + C/T + ln[O₂] − softplus(ln B + D/T + ln[O₂]))``: the
    same function, but the two exponentials overflow float32 separately below
    about 84 K (where the plain quotient became 0, then inf/inf = NaN near
    50 K), and the log form has no intermediate that can.
    """
    ln_o2 = jnp.log(_O2_FRAC * n_air)
    k1 = _DMS_OH_ABS_A * jnp.exp(-_DMS_OH_ABS_C / t)
    log_den = jnp.logaddexp(0.0, _LN_DMS_OH_ADD_DEN_A + _DMS_OH_ADD_DEN_C / t + ln_o2)
    k2 = jnp.exp(_LN_DMS_OH_ADD_A + _DMS_OH_ADD_C / t + ln_o2 - log_den)
    return k1, k2


def _k_so2_oh(t: jnp.ndarray, n_air: jnp.ndarray) -> jnp.ndarray:
    """SO₂+OH+M termolecular (Troe) rate [cm³ molec⁻¹ s⁻¹]."""
    k0 = _SO2_OH_K0_300 * (t / 300.0) ** (-_SO2_OH_K0_N)
    hil = jnp.maximum(k0 * n_air / _SO2_OH_KINF, _TINY)
    expo = 1.0 / (1.0 + jnp.log10(hil) ** 2)
    return k0 * n_air / (1.0 + hil) * _SO2_OH_FC ** expo


def _k_dms_no3(t: jnp.ndarray) -> jnp.ndarray:
    """DMS+NO₃ rate [cm³ molec⁻¹ s⁻¹]."""
    return _DMS_NO3_A * jnp.exp(_DMS_NO3_C / t)


#: Below this, evaluate ``_stable_phi`` by its Taylor series rather than
#: the ``expm1``/``x`` quotient form -- not because the quotient's VALUE is
#: inaccurate there (``expm1`` is itself accurate near 0), but because its
#: derivative, formed by the autodiff quotient rule, needs ``1/x`` and
#: ``1/x**2`` terms that partially cancel; the series has no such term. At
#: ``x = 1e-4`` the next series term (``x**4/120``) is ~1e-20, far below
#: float32 precision, so the two branches agree to rounding at the
#: boundary.
_PHI_SMALL_X = 1.0e-4


def _stable_phi(x: jnp.ndarray) -> jnp.ndarray:
    """``(1 - exp(-x)) / x``, continued through its ``x -> 0`` limit of 1.

    This is a genuine removable singularity, not a masked branch: the
    two-sided limit of ``(1-exp(-x))/x`` as ``x -> 0`` is exactly 1 with
    derivative exactly ``-1/2`` from both sides, so the Taylor branch below
    is the *same* analytic function as the quotient branch, evaluated in
    its convergent series near 0 instead of as a quotient whose derivative
    needs ``1/x**2``. Used so the DMS loss split (below) never forms a
    branching *fraction* of two rates that can simultaneously vanish.
    """
    small = jnp.abs(x) < _PHI_SMALL_X
    safe_x = jnp.where(small, 1.0, x)
    quotient = -jnp.expm1(-safe_x) / safe_x
    series = 1.0 - x / 2.0 + x ** 2 / 6.0 - x ** 3 / 24.0
    return jnp.where(small, series, quotient)


@tree_math.struct
class SulfurGasParameters:
    """Tunable knobs for the gas-phase sulfur chemistry (differentiable)."""

    soag_production: jnp.ndarray   # prescribed SOAG source [kg/kg/s], BL-weighted
    # Multiplies the SO2 + OH rate constant (SO2 -> H2SO4, the gas-phase
    # SO2 -> sulfate path). The in-cloud path has its own scale,
    # ``AqueousSulfurParameters.rate_scale``; scaling all SO2 oxidation means
    # setting both. 1 is the published rate. The DMS oxidation rates are not
    # scaled.
    so2_oh_scale: jnp.ndarray = dataclasses.field(
        default_factory=lambda: jnp.asarray(1.0))

    @classmethod
    def default(cls) -> "SulfurGasParameters":
        # 0 by default: jcm has no biogenic VOC chemistry yet, so any
        # nonzero value here is an unopposed global SOA source. The
        # previous 2e-15 "interim" default (~0.9 mg SOA/m²/day column-
        # integrated) was the sole SOA source in every JAM run and, being
        # ~5× the total sulfur source with only weak accumulation-mode
        # removal against it, drove multi-hundred-mg/m² SOA burdens that
        # in turn distorted sulfate removal (jax-gcm#654). Until real
        # biogenic emissions land, JAM carries zero SOA unless a run
        # opts in explicitly.
        return cls(soag_production=jnp.asarray(0.0),
                   so2_oh_scale=jnp.asarray(1.0))


def sulfur_gas_tendencies(
    dms: jnp.ndarray,
    so2: jnp.ndarray,
    temperature: jnp.ndarray,
    pressure: jnp.ndarray,
    oh: jnp.ndarray,
    no3: jnp.ndarray,
    dt: jnp.ndarray,
    soag_production: jnp.ndarray,
    so2_oh_scale: jnp.ndarray | float = 1.0,
) -> dict[str, jnp.ndarray]:
    """Per-tracer gas-phase tendencies [kg/kg/s] for the sulfur chain.

    ``dms``/``so2`` are mass mixing ratios [kg/kg]; ``oh``/``no3`` number
    densities [molec cm⁻³]. Returns tendencies keyed by gas tracer name.
    """
    n_air = air_number_density(temperature, pressure)
    k1, k2 = _k_dms_oh(temperature, n_air)
    k_oh = (k1 + k2) * oh            # DMS+OH first-order loss [1/s]
    k_no3 = _k_dms_no3(temperature) * no3
    k_dms = k_oh + k_no3
    f_so2 = (k1 + 0.75 * k2) / jnp.maximum(k1 + k2, _TINY)  # OH→SO2 branch

    # DMS loss (exponential over dt), split by channel. Each channel's loss
    # is dms*k_i*dt*phi(k_dms*dt): algebraically identical to the combined
    # loss dms*(1-exp(-k_dms*dt)) times the instantaneous branching ratio
    # k_i/k_dms (both channels decay at the SAME combined rate, so that
    # ratio integrates to exactly this over dt), but written so the
    # branching fraction k_i/k_dms is never formed as an intermediate.
    #
    # A first fix (#971) double-`where`d the fraction itself
    # (`k_oh/max(k_dms,_TINY)`, 0 where `k_dms==0`): that made the VALUE
    # correct (both channels are 0 when k_dms=0) but made `has_loss`'s
    # constant branch carry a zero *derivative*, so d(dms_lost_oh)/d(oh) at
    # oh=no3=0 came out 0 -- wrong, because an infinitesimal OH perturbation
    # immediately produces OH-channel loss (the true one-sided limit is
    # dms*dt*d(k_oh)/d(oh), via phi(0)=1). Caught in review, PR #1113.
    # `_stable_phi` has no such branch: it is the SAME smooth function on
    # both sides of k_dms*dt=0 (a removable singularity, not a masked
    # discontinuity), so both the value and every derivative are exact.
    phi_dms = _stable_phi(k_dms * dt)
    dms_lost_oh = dms * k_oh * dt * phi_dms
    dms_lost_no3 = dms * k_no3 * dt * phi_dms
    dms_lost = dms_lost_oh + dms_lost_no3

    so2_from_dms = (dms_lost_oh * f_so2 + dms_lost_no3) * _CONV_DMS_SO2
    h2so4_from_dms = dms_lost_oh * (1.0 - f_so2) * _CONV_DMS_H2SO4

    # SO2 + OH → H2SO4 (acts on SO2 plus the fresh DMS-derived SO2).
    k_so2 = _k_so2_oh(temperature, n_air) * oh * so2_oh_scale
    so2_avail = so2 + so2_from_dms
    so2_lost = so2_avail * (1.0 - jnp.exp(-k_so2 * dt))
    h2so4_from_so2 = so2_lost * _CONV_SO2_H2SO4

    # Interim SOAG source: boundary-layer-weighted prescribed production.
    soag_src = soag_production * jnp.clip(pressure / _P_REF, 0.0, 1.0)

    return {
        gas_name("dms"): -dms_lost / dt,
        gas_name("so2"): (so2_from_dms - so2_lost) / dt,
        gas_name("h2so4"): (h2so4_from_dms + h2so4_from_so2) / dt,
        gas_name("soag"): soag_src,
    }


class SulfurGasChemistry(PhysicsTerm):
    """Gas-phase DMS/SO₂ oxidation → SO₂/H₂SO₄/SOAG, fed to the MAM4 core."""

    name: ClassVar[str] = "jam_sulfur_gas_chemistry"
    category: ClassVar[str] = "aerosol_gas_chemistry"
    requires: ClassVar[tuple[str, ...]] = ("oxidants", "pressure_full")
    provides: ClassVar[tuple[str, ...]] = ()

    def __init__(self, params: SulfurGasParameters | None = None):
        """Hold the (differentiable) chemistry knobs."""
        self.params = nnx.Param(params or SulfurGasParameters.default())

    def required_tracers(self) -> tuple[TracerSpec, ...]:  # type: ignore[override]
        """Declare the four prognostic gas-phase precursor tracers."""
        return gas_tracer_specs(SULFUR_GASES)

    def __call__(self, state, diagnostics, forcing, terrain):
        from jcm.physics.aerosol.jam.removal_split import split_view

        params = self.params.get_value()
        view = split_view(None, state, diagnostics)
        zeros = jnp.zeros_like(state.temperature)
        ox = diagnostics["oxidants"]
        dt = jnp.asarray(diagnostics["_dt_seconds"], state.temperature.dtype)

        tends = sulfur_gas_tendencies(
            dms=view.get(gas_name("dms"), zeros),
            so2=view.get(gas_name("so2"), zeros),
            temperature=state.temperature,
            pressure=diagnostics["pressure_full"],
            oh=ox.oh,
            no3=ox.no3,
            dt=dt,
            soag_production=params.soag_production,
            so2_oh_scale=params.so2_oh_scale.astype(state.temperature.dtype),
        )

        tendency = PhysicsTendency(
            u_wind=jnp.zeros_like(state.u_wind),
            v_wind=jnp.zeros_like(state.v_wind),
            temperature=jnp.zeros_like(state.temperature),
            specific_humidity=jnp.zeros_like(state.specific_humidity),
            tracers=tends,
        )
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
        del forcing, terrain, mps_dev
        from . import _sulfur_metal

        if not _sulfur_metal.is_available():
            return None
        new_acc_tr_mx = _sulfur_metal.run_sulfur_gas_mlx(
            term=self,
            vec_state=vec_state,
            state_tr_mx=state_tr_mx,
            acc_tr_mx=acc_tr_mx,
            stale_in_jax=stale_in_jax,
            mlx_ctx=mlx_ctx,
            tr_idx_map=tr_idx_map,
            dyn_diag=dyn_diag,
            dt_seconds=dt_seconds,
        )
        if new_acc_tr_mx is None:
            return None
        return acc_u, acc_v, acc_t, acc_q, new_acc_tr_mx, dyn_diag
