"""``AqueousSulfur`` — in-cloud SO₂ oxidation to cloud-borne sulfate (#496).

Full port of ECHAM-HAM's ``mo_ham_chemistry.f90::ham_wet_chemistry`` (Feichter
et al. 1996 aqueous sulfur chemistry), with **no simplification** of the
kinetics: both the H₂O₂ and the O₃ pathways are integrated over ``niter=5``
sub-steps, and the cloud-droplet pH (H⁺) is solved each sub-step from the
sulfate/SO₂ charge balance (the quadratic in :func:`_aqueous_so4`), so the
pH-dependent SO₂+O₃ rate uses the evolving acidity rather than a fixed pH.

Rate/Henry constants are verbatim from HAM (``zhpbase``, ``ze1k/ze1h`` for O₃
Henry, ``ze3k/ze3h`` for the SO₂ first dissociation, the SO₂ Henry coefficient,
``za21/za22`` for the two SO₂+O₃ channels, the SO₂+H₂O₂ rate
``8e4·exp(-3650·(1/T−1/298))/(0.1+[H⁺])``). The in-cloud liquid water and the
``molec cm⁻³ ↔ mass-mixing-ratio`` conversions (``xtoc``/``ctox``) follow HAM.

Adaptations for jcm/MAM4:
* Oxidants (H₂O₂, O₃) arrive from the :mod:`oxidants` diagnostic already in
  molec cm⁻³, so HAM's mmr→concentration step is skipped.
* Product sulfate goes to the **cloud-borne** accumulation/coarse mass
  (``mc_so4_acc``/``mc_so4_cor``), split by their cloud-borne number fraction —
  HAM's ``ms4as``/``ms4cs`` distribution. SO₂ (``g_so2``) is consumed.
* Sulfate molar mass is read from the population at construction
  (``spec.species_props("so4").molar_mass``), consistently in both the pH
  and the produced mass — MAM4-MOM's ammonium bisulfate (115 g/mol) by
  default, M7's SO₄ (96.0631 g/mol, ``mo_ham.f90:311``) when ``spec`` is
  :data:`M7_SPEC`.
* H₂O₂ is a prescribed oxidant. It is depleted *within* the ``niter``
  sub-stepping (so the within-step H₂O₂-limitation of SO₂ oxidation is
  respected) and reset to the prescribed field each step — this matches
  ECHAM-HAM's offline-oxidant behaviour: ``ham_wet_chemistry`` likewise
  discards the depleted H₂O₂ after its loop, and only a coupled MOZ-style
  prognostic H₂O₂ budget (out of scope) would persist it across steps.

Runs in the **post-cloud** block (needs the current step's cloud water /
fraction), alongside wet deposition.

A lightweight alternative is available via ``scheme="simple"``
(:func:`_simple_aqueous_so4`): H₂O₂-limited stoichiometric oxidation with no
Henry's law, pH or O₃ path. CAM's ``mo_setsox`` is *not* simpler than the full
port here (it solves a 20-iteration electroneutrality pH including NH₃/HNO₃/CO₂),
so this reduced scheme — not a CAM port — is the simple option.
"""

from __future__ import annotations

from typing import ClassVar

import jax.numpy as jnp
import tree_math
from flax import nnx

from jcm.physics.aerosol.jam.cloud_borne_store import (
    CARRY_KEY,
    LIQUID_SHARE_KEY,
    apply_updates,
    carry_mode,
    mirror_names,
)
from jcm.physics.aerosol.jam.microphysics.mam4_data import MAM4_SPEC
from jcm.physics.aerosol.jam.removal_split import split_view
from jcm.physics.aerosol.jam.population import ModalAerosolSpec
from jcm.physics.aerosol.jam.species import SPECIES
from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics_interface import PhysicsTendency
import jcm.constants as c

# --- HAM constants (mo_ham_chemistry.f90) ---------------------------------
_NITER = 5
_ZHPBASE = 2.5e-6          # background H+ [mol/l]
_ZE1K, _ZE1H = 1.1e-2, 2300.0   # O3 Henry
_ZE3K, _ZE3H = 1.2e-2, 2010.0   # SO2 first dissociation
_ZQ298 = 1.0 / 298.0
_ZLWCMIN = 1.0e-7         # in-cloud LWC threshold [kg/kg]
# SO2 Henry's-law (H0 [mol/l/atm], activation [K]) — HAMMOZ
# speclist(id_so2)%henry, mo_ham_species.f90:181 (jax-gcm#1031).
_H_SO2_0, _H_SO2_ACT = 1.36, 4250.0

# Every constant below this point, down to _MW_SO2, is r7492's own literal
# rather than derived from jcm's live, overridable ``jcm.constants``
# singleton or species tables (jax-gcm#1031): the fidelity target is the
# exact Fortran value HAM hardcodes, which a derived-and-so-recomputable
# quantity would not reproduce bit for bit even when it is numerically
# close — the same reasoning ``activation/ham_activation.py`` uses for its
# own CAM/HAM literals (e.g. ``argas = 8.314472``).
_ZRGAS = 8.2e-2            # gas constant [l.atm/mol/K], mo_ham_chemistry.f90:209
_AVO = 6.02214179e23       # Avogadro's number [1/mol], mo_physical_constants.f90:58
# xtoc/ctox's own molec-cm⁻³<->mass fold: a SEPARATELY rounded literal in
# mo_ham_chemistry.f90, not ``_AVO·1e-3`` even at full precision.
_AVO_XTOC = 6.022e20

# Molar masses in g/mol (HAM works in grams).
_MW_SO2 = 64.0643          # mo_ham.f90:310 (r7492's own rounding, jax-gcm#1031;
                           # jcm's GAS_SPECIES["so2"] value, 64.0648, is a
                           # different rounding of the same quantity).
# jcm's own MAM4-MOM ammonium-bisulfate SO4 species choice (SPECIES["so4"]),
# NOT a HAM literal -- r7492's own SO4 is 96.0631 g/mol (M7's value, see the
# ``mw_so4``/``conv_so2_so4`` parameters below), and changing jcm's MAM4
# species table is outside jax-gcm#1031's scope.
_MW_SO4 = SPECIES["so4"].molar_mass * 1000.0             # 115.0
_CONV_SO2_SO4_MASS = _MW_SO4 / _MW_SO2

# HAM's coarse-mode-SO4-particle mass and the molar mass of elemental sulfur,
# both needed only by the ``aqueous_sulfate_modes`` empty-fallback below
# (mo_ham_chemistry.f90:166, mo_ham.f90:309).
_ZSO4_MASSC = 3.25e-15   # kg of SO4 per coarse-mode particle
_MW_S = 32.0655          # g/mol (HAM works in grams here)
# HAM's empty-both-modes number-mixing-ratio threshold (mo_ham_chemistry.f90:
# 443 et seq.), in the same units as the interstitial number tracers (kg⁻¹).
_ZEPS_NUMBER = 1.0e-3

_TINY = 1.0e-30
_NC_MIN = 1.0      # cloud-borne number [kg⁻¹] below which a mode hosts no droplets
# Cloud-borne sulfate [kg/kg] below which a reservoir's droplet-held share is
# left as the exchange recorded it. Far below any sulfate that matters, and
# large enough that its square stays a normal float32, so the discarded
# branch's division cotangent cannot form 0/0 (the double-where NaN class).
_CB_SO4_MIN = 1.0e-18

# Air density floor [kg/m^3] (#971, aqueous.py:219's scanned site, plus the
# same root cause at ``_aqueous_so4``'s own two unguarded ``rho`` divisions:
# ``lwcl``'s downstream reciprocal and the final ``so2_rem`` mass conversion
# have NO floor at all today, so ``rho = 0`` gives a literal ``x/0`` — not
# just an infinite derivative but a NaN *value*. The dycore never produces
# an exactly-zero air density (even the model's coldest captured top, ~4 Pa
# at 70 K, is ~2e-4 kg/m^3), so this floor changes no real column; it only
# keeps an all-zero test/cold-start state finite. 1e-5 is ~20x below that
# realistic minimum and, via ``lwcl = lwc*rho*1e-6`` with the caller's own
# ``lwc`` floor (``_ZLWCMIN`` = 1e-7), keeps ``lwcl`` >= 1e-18 -- safely
# above float32's ~1.08e-19 derivative bound (`JAX_gotchas.md` class 4).
_RHO_MIN = 1.0e-5


def _mw_air() -> float:
    """Molar mass of dry air in g/mol (HAM works in grams), ~28.96.

    Unlike the constants above, this one legitimately tracks a
    ``set_constants`` override (#772): it is read only by the *simple*
    aqueous scheme (:func:`_simple_aqueous_so4`), which is jcm's own
    reduced alternative, not a literal transcription of a HAM routine.
    """
    return c.m_air * 1000.0


def _aqueous_so4(so2, so4, h2o2, o3, lwc, rho, temperature, dt,
                 mw_so4: float = _MW_SO4,
                 conv_so2_so4: float = _CONV_SO2_SO4_MASS):
    """In-cloud SO₂ oxidised to sulfate over ``niter`` sub-steps [kg/kg].

    All faithful to ``ham_wet_chemistry``, at r7492's own literals
    throughout (jax-gcm#1031). ``so2``/``so4`` are in-cloud mass mixing
    ratios [kg/kg]; ``h2o2``/``o3`` number densities [molec cm⁻³]; ``lwc``
    the in-cloud liquid water [kg/kg]; ``rho`` air density [kg m⁻³].
    ``mw_so4``/``conv_so2_so4`` are the population's own SO₄ molar mass
    [g/mol] and the SO₂->SO₄ mass-conversion factor derived from it
    (:class:`AqueousSulfur` computes both from ``spec.species_props("so4")``
    at construction; M7's is HAM's 96.0631 g/mol); the defaults reproduce
    jcm's MAM4 value (:data:`_MW_SO4`). Returns the SO₄ mass produced
    (mmr); SO₂ consumed = that / ``conv_so2_so4``.
    """
    # See `_RHO_MIN`: this floor is what keeps `lwcl`'s reciprocal (`fac1`)
    # and the final `so2_rem` mass conversion below finite/defined at an
    # all-zero (never physically produced) air density; every real column
    # is far above it, so the value is unchanged there.
    rho = jnp.maximum(rho, _RHO_MIN)
    qtp1 = 1.0 / temperature - _ZQ298
    lwcl = jnp.maximum(lwc * rho * 1.0e-6, _TINY)   # [l-water/cm^3-air]
    lwcv = lwc * rho * 1.0e-3                        # liquid volume fraction
    # molec/cm^3(air) -> mol/l(water): HAM ``zfac1 = 1/(zlwcl·avo)``.
    fac1 = 1.0 / (lwcl * _AVO)

    # --- SO2 + H2O2 effective rate (pH from initial sulfate) ---
    hp0 = _ZHPBASE + so4 * 1000.0 / (jnp.maximum(lwc, _TINY) * mw_so4)
    rk = 8.0e4 * jnp.exp(-3650.0 * qtp1) / (0.1 + hp0)
    rke = rk / (lwcl * _AVO)
    h_so2 = _H_SO2_0 * jnp.exp(_H_SO2_ACT * qtp1)
    pfac = _ZRGAS * lwcv * temperature
    p_so2 = h_so2 * pfac
    f_so2 = p_so2 / (1.0 + p_so2)
    h_h2o2 = 9.7e4 * jnp.exp(6600.0 * qtp1)
    p_h2o2 = h_h2o2 * pfac
    f_h2o2 = p_h2o2 / (1.0 + p_h2o2)
    rkh2o2 = rke * f_so2 * f_h2o2

    # --- O3-path constants ---
    e1 = _ZE1K * jnp.exp(_ZE1H * qtp1)
    e3 = _ZE3K * jnp.exp(_ZE3H * qtp1)
    za = h_so2 * _ZRGAS * temperature * lwcv
    a21 = 4.39e11 * jnp.exp(-4131.0 / temperature)
    a22 = 2.56e3 * jnp.exp(-926.0 / temperature)
    ph_o3 = e1 * _ZRGAS * temperature * lwcv
    f_o3 = ph_o3 / (1.0 + ph_o3)

    # HAM's xtoc(x,y) = x*avo_xtoc/y, inlined so both conversions and the
    # final ctox below all use the SAME _AVO_XTOC. so4m/hp0 use the
    # mw_so4 PARAMETER (not the module's own _MW_SO4) so a caller asking
    # for a different SO4 species (the reference test, M7's 96.0631) gets
    # a self-consistent result throughout -- mo_ham_chemistry.f90:216 uses
    # the same mw_so4 for both the pH calculation and this conversion.
    so2m = so2 * (rho * _AVO_XTOC / _MW_SO2)
    so4m = so4 * (rho * _AVO_XTOC / mw_so4)
    h2o2m = h2o2
    zdt = dt / _NITER

    for _ in range(_NITER):
        # H2O2 oxidation.
        q = rkh2o2 * h2o2m
        so2mh = so2m * jnp.exp(-q * zdt)
        dso2h = so2m - so2mh
        h2o2m = jnp.maximum(h2o2m - dso2h, 0.0)
        so4m = so4m + dso2h
        # pH from the SO2/sulfate charge balance (quadratic in H+).
        so2l = so2mh * fac1
        so4l = so4m * fac1
        zb = _ZHPBASE + so4l
        zp = (za * e3 - zb - za * zb) / (1.0 + za)
        zq = -za * e3 * (zb + so2l) / (1.0 + za)
        zp = 0.5 * zp
        hp = -zp + jnp.sqrt(jnp.maximum(zp * zp - zq, 0.0))
        qhp = 1.0 / jnp.maximum(hp, _TINY)
        # SO2 + O3, pH-dependent.
        a2 = (a21 + a22 * qhp) * fac1
        heneff = 1.0 + e3 * qhp
        p_so2b = za * heneff
        f_so2b = p_so2b / (1.0 + p_so2b)
        rko3 = a2 * f_o3 * f_so2b
        q = o3 * rko3
        so2mo = so2mh * jnp.exp(-q * zdt)
        so4m = so4m + (so2mh - so2mo)
        so2m = so2mo

    # ctox: molec/cm3 -> mmr is mw/(avo_xtoc·rho); SO2 remaining as mmr.
    so2_rem = so2m * (_MW_SO2 / (_AVO_XTOC * rho))
    dso2tot = jnp.clip(so2 - so2_rem, 0.0, so2)
    return dso2tot * conv_so2_so4


def _simple_aqueous_so4(so2, h2o2, rho, conv_so2_so4: float = _CONV_SO2_SO4_MASS):
    """H₂O₂-limited fast in-cloud oxidation — the simple scheme.

    Assumes ``SO₂(aq) + H₂O₂(aq) → S(VI)`` goes to completion within the step,
    limited by whichever of SO₂/H₂O₂ is scarcer (1:1 stoichiometry) — no
    Henry's-law partitioning, no pH, no O₃ path. ``so2`` is a mass mixing ratio
    [kg/kg], ``h2o2`` a number density [molec cm⁻³], ``rho`` air density
    [kg m⁻³]. Returns the in-cloud SO₄ mass produced [kg/kg]; the term applies
    the cloud-fraction weighting and the S-conserving SO₂ sink. ``conv_so2_so4``
    is the population's own SO₂->SO₄ mass factor (see :func:`_aqueous_so4`).
    """
    # See `_RHO_MIN`: `n_air` is directly proportional to `rho`, so an
    # all-zero (never physically produced) air density makes it exactly 0
    # too, and `h2o2 / jnp.maximum(n_air, _TINY)`'s reverse pass then needs
    # `_TINY`'s square, which underflows float32 (#971) -- flooring `rho`
    # itself raises the effective `n_air` floor to ~2e14 molec/cm^3, far
    # above the bound, with no effect on any real (far denser) column.
    rho = jnp.maximum(rho, _RHO_MIN)
    n_air = rho * _AVO_XTOC / _mw_air()               # molec/cm³
    h2o2_molefrac = h2o2 / jnp.maximum(n_air, _TINY)
    # SO₂ mass an equal number of moles of H₂O₂ can oxidise (1:1).
    h2o2_as_so2 = h2o2_molefrac * (_MW_SO2 / _mw_air())
    so2_oxidised = jnp.minimum(jnp.maximum(so2, 0.0), h2o2_as_so2)
    return so2_oxidised * conv_so2_so4


@tree_math.struct
class AqueousSulfurParameters:
    """Tunable knob for the aqueous oxidation (differentiable)."""

    rate_scale: jnp.ndarray   # multiplies the in-cloud SO4 production

    @classmethod
    def default(cls) -> "AqueousSulfurParameters":
        return cls(rate_scale=jnp.asarray(1.0))


class AqueousSulfur(PhysicsTerm):
    """In-cloud SO₂ + H₂O₂/O₃ oxidation → cloud-borne sulfate.

    ``scheme="full"`` (default) runs the complete HAM ``ham_wet_chemistry``
    port (Henry's law + per-sub-step pH + H₂O₂ and O₃ paths). ``scheme="simple"``
    runs the lightweight H₂O₂-limited approximation (:func:`_simple_aqueous_so4`):
    stoichiometric SO₂+H₂O₂ with no Henry/pH/O₃ — cheaper and easier to reason
    about, capturing the dominant in-cloud pathway.

    ``spec.aqueous_sulfate_modes`` (``None`` for every MAM4 population) turns
    on HAM's own restricted sum/split: the pH-setting sulfate and the
    produced-sulfate destination are both just the named two classes (M7's
    AS/CS), by their INTERSTITIAL number fraction rather than a cloud-borne
    one — faithful to ``ham_wet_chemistry`` for a population with no
    cloud-borne phase (``spec.cloud_borne=False``). Otherwise the existing
    cloud-borne-fraction split (``spec.cloud_borne=True``) or single-mode
    interstitial fallback runs unchanged.
    """

    name: ClassVar[str] = "jam_aqueous_sulfur"
    category: ClassVar[str] = "aerosol_aqueous_chemistry"
    requires: ClassVar[tuple[str, ...]] = (
        "oxidants", "clouds", "air_density",
    )
    provides: ClassVar[tuple[str, ...]] = ()
    # ``LIQUID_SHARE_KEY`` (the droplet-held share) is written by
    # ``CloudBorneExchange``, which runs immediately before this term in
    # the post-cloud JAM block ONLY when the population prognoses a
    # cloud-borne phase (``spec.cloud_borne``); same-step fresh when
    # present, and gracefully absent (``or {}``) otherwise.
    optional_requires: ClassVar[tuple[str, ...]] = (LIQUID_SHARE_KEY,)

    def __init__(
        self,
        params: AqueousSulfurParameters | None = None,
        *,
        spec: ModalAerosolSpec | None = None,
        scheme: str = "full",
    ):
        """Hold params, the population, and the aqueous scheme."""
        self.params = nnx.Param(params or AqueousSulfurParameters.default())
        self._spec = spec or MAM4_SPEC
        if scheme not in ("full", "simple"):
            raise ValueError(
                f"Unknown aqueous scheme {scheme!r}; choose 'full' or 'simple'."
            )
        self._scheme = scheme
        # SO4's molar mass from the POPULATION (same expression as the
        # module-level MAM4 default above, so the two are bit-identical for
        # MAM4 and diverge only where the population's own so4 differs, e.g.
        # M7's 96.0631 g/mol vs MAM4-MOM's 115 g/mol ammonium bisulfate).
        self._mw_so4 = self._spec.species_props("so4").molar_mass * 1000.0
        self._conv_so2_so4 = self._mw_so4 / _MW_SO2
        # The S-conserving SO2 sink below divides the OTHER way round
        # (``_MW_SO2/_MW_SO4``, not ``1/self._conv_so2_so4``): computed as
        # its own ratio so the MAM4 default stays bit-identical (a reciprocal
        # of a quotient is not bit-identical to the quotient computed
        # directly, per CLAUDE.md's "no reordering arithmetic" rule).
        self._conv_so4_so2 = _MW_SO2 / self._mw_so4
        # Modes carrying sulfate that can host cloud-borne SO4 (accum, coarse).
        self._so4_modes = tuple(
            m.short for m in self._spec.modes if "so4" in m.species
        )
        # HAM restricts both the pH-setting sulfate sum and the product split
        # to exactly these classes (``ham_wet_chemistry``'s AS/CS; see the
        # module docstring); ``None`` (every MAM4 population) keeps today's
        # single population-wide sum/cloud-borne-fraction split below.
        self._aqueous_modes = self._spec.aqueous_sulfate_modes
        if self._aqueous_modes is not None:
            if len(self._aqueous_modes) != 2:
                raise ValueError(
                    "aqueous_sulfate_modes must name exactly two classes "
                    "(HAM's AS/CS pair in ham_wet_chemistry's branch "
                    f"structure); got {self._aqueous_modes!r}."
                )
            if self._spec.cloud_borne:
                # HAM's split acts on a population without a cloud-borne phase:
                # with one, the sulfate forms in the cloud-borne reservoirs.
                raise ValueError(
                    "aqueous_sulfate_modes (HAM's AS/CS split of the produced "
                    "sulfate onto interstitial number) needs a population "
                    "without an explicit cloud-borne phase, as in HAM; this "
                    "spec carries one. Compose without it "
                    "(echam_physics(jam_cloud_borne=False), M7's own setting).")
        # The pH-setting sulfate sum (``zso4`` in ham_wet_chemistry, lines
        # ~203/288): restricted to ``aqueous_sulfate_modes`` when set, else
        # today's whole-population sum (``self._so4_modes``, unchanged).
        self._ph_modes = self._aqueous_modes or self._so4_modes
        # Fallback destination for sulfate produced where no cloud-borne
        # number exists: the INTERSTITIAL accumulation mode. HAM assigns this
        # droplet sulfate to the cloud-borne coarse mode (Seinfeld & Pandis
        # 1998) — but that is only safe alongside cloud-borne cycling. With
        # ``spec.cloud_borne`` the cycle now exists (#602: the exchange term
        # populates ``nc_*`` and wet/dry deposition drain ``mc_*``), so the
        # HAM number-fraction split above is live and this fallback covers
        # only spin-up cells; before the cycle existed the HAM assignment
        # made ``mc_so4_cor`` a sourced, sink-less reservoir (the first
        # online-emission ne30 year grew it linearly ~0.7 mg/m²/day).
        # Without a prognostic cloud-borne phase the whole production lands
        # here — the "immediate detrainment" treatment; transport, optics
        # and both deposition pathways all act on it.
        self._fallback_interstitial = (
            "acc" if "acc" in self._so4_modes else self._so4_modes[0]
        )
        if carry_mode(self._spec):
            # In carry mode the store term must run upstream each step
            # (name-set fixing + vertical mixing); requiring its key makes
            # _validate_ordering enforce that, instead of apply_updates
            # silently seeding an unmixed, unmanaged dict.
            self.requires = (*type(self).requires, CARRY_KEY)

    def _add_droplet_sulfate_to_share(self, diagnostics, share, view,
                                      tracer_tends, dt, zeros):
        """Count this step's aqueous sulfate as droplet-held in the share.

        The exchange records each reservoir's droplet-held mass share before
        this term runs, and wet deposition removes that share at the liquid
        conversion and the rest at the ice conversion. Sulfate formed here is
        formed in droplets, so each cloud-borne sulfate reservoir's share
        becomes ``(s·m + Δm)/(m + Δm)``: the fresh mass follows the liquid
        conversion, the crystal-held part of the old mass the ice one.
        Reservoirs the exchange recorded no share for keep wet deposition's
        own fallback.
        """
        updated = dict(share)
        for m in self._so4_modes:
            nm = mass_name("so4", m, cloud_borne=True)
            if nm not in share:
                continue
            old = jnp.maximum(view.get(nm, zeros), 0.0)
            fresh = jnp.maximum(tracer_tends[nm], 0.0) * dt
            total = old + fresh
            mixed = (share[nm] * old + fresh) / jnp.maximum(total, _CB_SO4_MIN)
            updated[nm] = jnp.where(total > _CB_SO4_MIN, mixed, share[nm])
        if not updated:
            return diagnostics
        return {**diagnostics, LIQUID_SHARE_KEY: updated}

    def __call__(self, state, diagnostics, forcing, terrain):
        params = self.params.get_value()
        zeros = jnp.zeros_like(state.temperature)
        ox = diagnostics["oxidants"]
        clouds = diagnostics["clouds"]
        rho = diagnostics["air_density"]
        dt = jnp.asarray(diagnostics["_dt_seconds"], state.temperature.dtype)

        cloud_fraction = jnp.clip(clouds.cloud_fraction, 0.0, 1.0)
        # In-cloud liquid water (grid-mean qc divided by the cloudy fraction).
        cf_safe = jnp.maximum(cloud_fraction, 1.0e-3)
        lwc_incloud = jnp.maximum(clouds.qc, 0.0) / cf_safe
        active = (cloud_fraction > 0.0) & (lwc_incloud > _ZLWCMIN)

        # Operator-split read: SO2 this step's gas-phase oxidation already
        # consumed is gone, so the two sinks cannot oversubscribe the gas
        # and leave their sulfate products unmatched.
        view = split_view(self._spec, state, diagnostics)
        so2 = view.get("g_so2", zeros)
        so4_total = sum(
            view.get(mass_name("so4", m), zeros)
            for m in self._ph_modes
        )

        if self._scheme == "simple":
            dso4 = params.rate_scale * _simple_aqueous_so4(
                so2=jnp.maximum(so2, 0.0),
                h2o2=jnp.maximum(ox.h2o2, 0.0), rho=rho,
                conv_so2_so4=self._conv_so2_so4,
            )
        else:
            # The chemistry is evaluated everywhere and kept only where
            # ``active``, so in a cloud-free cell it runs on the LWC it
            # would discard. At LWC = 0 its initial pH divides by the
            # ``_TINY`` floor, and that quotient's derivative (``1/den**2``,
            # far below float32's range) is infinite: the ``where`` below
            # multiplies it by its zero cotangent, which in every clear-sky
            # cell — the usual state — makes the derivative with respect to
            # cloud water NaN. Handing the discarded evaluation the smallest
            # LWC the scheme counts as cloud keeps it inside the range the
            # HAM formulas are written for (the double-where on the argument,
            # as the ``zxrp1_base`` guard in ``clouds/echam_1m.py`` does it);
            # active cells see their own LWC, so the value is the same.
            lwc_active = jnp.where(active, lwc_incloud, _ZLWCMIN)
            dso4 = params.rate_scale * _aqueous_so4(
                so2=jnp.maximum(so2, 0.0),
                so4=jnp.maximum(so4_total, 0.0),
                h2o2=jnp.maximum(ox.h2o2, 0.0),
                o3=jnp.maximum(ox.o3, 0.0),
                lwc=lwc_active,
                rho=rho,
                temperature=state.temperature,
                dt=dt,
                mw_so4=self._mw_so4,
                conv_so2_so4=self._conv_so2_so4,
            )
        dso4 = jnp.where(active, dso4, 0.0)

        # Grid-mean rates: produced sulfate is in-cloud, so weight by the
        # cloudy area fraction.
        so4_rate = cloud_fraction * dso4 / dt
        so2_rate = -so4_rate * self._conv_so4_so2   # S-conserving SO2 sink

        # Distribute the cloud-borne sulfate over the sulfate modes by their
        # cloud-borne number fraction (HAM ms4as/ms4cs split). Where a cell
        # has no cloud-borne number (spin-up, or a cloud the exchange term
        # has not yet populated) the production goes to INTERSTITIAL
        # accumulation-mode sulfate instead (see ``_fallback_interstitial``
        # in ``__init__`` for why this deviates from HAM's cloud-borne-coarse
        # assignment). The cloud-borne fractions plus the fallback branch
        # always sum to 1, so the produced sulfate exactly matches the SO2
        # sink. Without a prognostic cloud-borne phase (#602) the whole
        # production is interstitial by construction — the compose-time
        # branch below, so no dead ``mc_*`` tendencies are emitted.
        tracer_tends: dict[str, jnp.ndarray] = {"g_so2": so2_rate}
        if self._aqueous_modes is not None:
            # HAM's own split (``ham_wet_chemistry``, lines ~433-477): the
            # produced sulfate is distributed over the population's two
            # ``aqueous_sulfate_modes`` (AS/CS for M7) by their INTERSTITIAL
            # number fraction — M7 has no cloud-borne phase, so this is the
            # population's OWN number tracers, not a cloud-borne mirror.
            # Four branches collapse to one ``frac0`` (AS's share): both
            # classes "present" (number >= 1e-3 kg⁻¹, HAM's own threshold,
            # lines 443/453/459/470) splits by number; only one present sends
            # the whole production there; neither present ALSO sends it all
            # to CS (lines 470-472) but additionally seeds new CS number from
            # the mass (lines 476-477, the active, non-commented-out form):
            # ``Δn_cs = Δm_so4 / (zso4massc[kg] * (M_SO4/M_S))``, HAM's
            # coarse-mode-particle mass 3.25e-15 kg and M_S = 32.0655 g/mol
            # converting a mass increment into a particle-count increment.
            as_short, cs_short = self._aqueous_modes
            n_as = jnp.maximum(view.get(number_name(as_short), zeros), 0.0)
            n_cs = jnp.maximum(view.get(number_name(cs_short), zeros), 0.0)
            has_as = n_as >= _ZEPS_NUMBER
            has_cs = n_cs >= _ZEPS_NUMBER
            both = has_as & has_cs
            denom = jnp.where(both, n_as + n_cs, 1.0)
            frac_as = jnp.where(both, n_as / denom, jnp.where(has_as, 1.0, 0.0))
            tracer_tends[mass_name("so4", as_short)] = so4_rate * frac_as
            tracer_tends[mass_name("so4", cs_short)] = so4_rate * (1.0 - frac_as)
            neither = (~has_as) & (~has_cs)
            new_n_cs = so4_rate / (_ZSO4_MASSC * (self._mw_so4 / _MW_S))
            tracer_tends[number_name(cs_short)] = jnp.where(neither, new_n_cs, 0.0)
        elif self._spec.cloud_borne:
            # The droplet-held part of each mode's cloud-borne number: the
            # crystal-held rest hosts no aqueous chemistry (the exchange
            # records the split; an all-droplet reservoir without it).
            share = diagnostics.get(LIQUID_SHARE_KEY) or {}
            nc = {
                m: jnp.maximum(
                    view.get(number_name(m, cloud_borne=True), zeros), 0.0,
                ) * share.get(number_name(m, cloud_borne=True), 1.0)
                for m in self._so4_modes
            }
            nc_sum = sum(nc.values())
            has_number = nc_sum > _NC_MIN
            # Floor at _NC_MIN (1 kg⁻¹), not a tiny epsilon: below the floor
            # the ``where`` selects the fallback branch anyway, and a tiny
            # floor reopens the squared-underflow VJP window — the division
            # cotangent forms nc/nc_safe², which underflows to 0/0 for
            # 0 < nc_sum < ~1e-19 in float32 (the double-where NaN class).
            nc_safe = jnp.maximum(nc_sum, _NC_MIN)
            for m in self._so4_modes:
                frac = jnp.where(has_number, nc[m] / nc_safe, 0.0)
                tracer_tends[mass_name("so4", m, cloud_borne=True)] = (
                    so4_rate * frac
                )
            diagnostics = self._add_droplet_sulfate_to_share(
                diagnostics, share, view, tracer_tends, dt, zeros)
            # Interstitial fallback carries the full production where no
            # droplet population exists (m_so4_* keys are disjoint from the
            # mc_* ones above, so this is a fresh entry, not an accumulation).
            tracer_tends[mass_name("so4", self._fallback_interstitial)] = (
                jnp.where(has_number, 0.0, so4_rate)
            )
        else:
            tracer_tends[mass_name("so4", self._fallback_interstitial)] = (
                so4_rate
            )

        if carry_mode(self._spec):
            cb_updates = {
                nm: tracer_tends.pop(nm)
                for nm in mirror_names(self._spec) if nm in tracer_tends
            }
            diagnostics, passthrough = apply_updates(
                self._spec, diagnostics, cb_updates, dt,
            )
            tracer_tends.update(passthrough)

        tendency = PhysicsTendency(
            u_wind=jnp.zeros_like(state.u_wind),
            v_wind=jnp.zeros_like(state.v_wind),
            temperature=jnp.zeros_like(state.temperature),
            specific_humidity=jnp.zeros_like(state.specific_humidity),
            tracers=tracer_tends,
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
        new_acc_tr_mx = _sulfur_metal.run_aqueous_sulfur_mlx(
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
