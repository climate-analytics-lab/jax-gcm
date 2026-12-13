"""Ice sources and number bookkeeping of the Lohmann 2M scheme (#941).

The rules ECHAM6.3-HAM2.3 applies to convectively detrained condensate and
to the ice crystal number, which the 2M column function carries alongside
the rest of ``mo_cloud_micro_2m.f90`` (F below):

- detrained ice is not sedimented in the step it arrives (F 1227-1248);
- it carries its own crystal number ``znidetr`` at the temperature-
  parameterised radius ``zrid`` (F 945-982, 1251-1252);
- ``zrid`` is also the radius of the ICNC diagnosis (F 1511, 2616);
- the section-4 phase criterion ``lo2`` re-splits the detrained condensate,
  with the matching latent-heat correction (F 1276-1317);
- the number tendencies are taken against the raw step-start tracers
  (F 1781, 3625-3628);

plus jcm's own aerosol-free closures: the maximum of an external INP and
DeMott (2010), DeMott per standard litre converted to ambient density, and
the mixed-phase freezing substitute capped by the droplets available. (Under
JAM section 6.2 is ECHAM-HAM's rates instead; see
``lohmann_2m_freezing_reference_test.py``.)

Kept apart from ``lohmann_2m_test.py`` (already ~3000 lines) so the #941
contract reads as one unit; the column water/enthalpy budgets with
detrainment present extend the conservation classes there.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jcm.constants as c
from jcm.physics import thermodynamics
from jcm.testing import check_gradients

from .cloud_utils import (
    detrained_ice_crystal_number,
    ice_volume_mean_radius_from_temperature,
    latent_heat_over_cp,
    turbulent_updraft_velocity,
)
from .lohmann_2m import cloud_microphysics_2m, demott2010_inp
from .lohmann_2m import scheme as scheme_mod
from .lohmann_2m.deposition_freezing import _demott_n_aer_power_surrogate
from .lohmann_2m_params import AerosolFreeFreezing, CloudParams2M

_P = CloudParams2M.default()
# ECHAM's own aerosol-free mode (``lccnclim``) is ``_P``'s default since
# #1149; the DeMott (2010) floor this module's ``TestInpFloor`` and
# ``TestDeMottAmbientDensity`` exercise is now reached only through the
# explicit ``AerosolFreeFreezing.DEMOTT`` opt-in.
_DEMOTT_P = _P.replace(aerosol_free_freezing=AerosolFreeFreezing.DEMOTT)
DT = 900.0


def _qsat(T, p, phase):
    qs, _ = thermodynamics.saturation_specific_humidity_and_derivative(
        T, p, phase=phase)
    return qs


def _anchor_and_increments(T, q, qc, qi, T_m1=None, q_m1=None, qc_m1=None,
                           qi_m1=None, det_qc=None, det_qi=None):
    """Return the column function's anchor, increments and detrainment of a column.

    The columns here name the provisional state ``T``/``q``/``qc``/``qi``,
    whose condensate holds this step's detrainment ``det_qc``/``det_qi``, and,
    where it differs, the anchor ``T_m1``/``q_m1``/``qc_m1``/``qi_m1``
    (default: the provisional state less the detrainment). The increments are
    the provisional state less the anchor, and less the detrainment for the
    condensate, ECHAM's ``ztmst·ptte`` ... ``ztmst·pxite``.
    """
    zeros = jnp.zeros_like(T)
    det_qc = zeros if det_qc is None else det_qc
    det_qi = zeros if det_qi is None else det_qi
    T_m1 = T if T_m1 is None else T_m1
    q_m1 = q if q_m1 is None else q_m1
    qc_m1 = qc - det_qc if qc_m1 is None else qc_m1
    qi_m1 = qi - det_qi if qi_m1 is None else qi_m1
    anchor = (T_m1, q_m1, qc_m1, qi_m1)
    increments = dict(
        temperature_increment=T - T_m1, humidity_increment=q - q_m1,
        qc_increment=(qc - qc_m1) - det_qc, qi_increment=(qi - qi_m1) - det_qi,
        detrained_qc=det_qc, detrained_qi=det_qi)
    return anchor, increments


def _run(col, params=_P, dt=DT):
    """Call the column function on a dict of named inputs."""
    n = col["T"].shape[0]
    zeros = jnp.zeros(n)
    (T_m1, q_m1, qc_m1, qi_m1), increments = _anchor_and_increments(
        col["T"], col["q"], col["qc"], col["qi"],
        **{k: col[k] for k in ("T_m1", "q_m1", "qc_m1", "qi_m1",
                               "det_qc", "det_qi") if k in col})
    return cloud_microphysics_2m(
        T_m1, q_m1, col["p"], qc_m1, qi_m1,
        col.get("qnc", zeros), col.get("qni", zeros),
        col["cf"], col["rho"], col.get("dz", jnp.full(n, 500.0)),
        col.get("tke", zeros), col.get("act", jnp.full(n, 5e7)),
        col.get("inp", zeros), zeros, dt, params, **increments,
    )


def _tendency_outputs(out):
    """Return the differentiable outputs a gradient check contracts against."""
    t = out[0]
    return (t.dtedt, t.dqdt, t.dqcdt, t.dqidt, t.dqncdt, t.dqnidt,
            out[1], out[2])


def _end_state(col, out, dt=DT):
    """End-of-step (T, q, qc, qi) the host would hold after this step."""
    t = out[0]
    return (col["T"] + dt * t.dtedt, col["q"] + dt * t.dqdt,
            col["qc"] + dt * t.dqcdt, col["qi"] + dt * t.dqidt)


def assert_column_budgets_close(name, col, out):
    """Column water and moist enthalpy close against the surface fluxes.

    Water: Σ ρ·dz·(dq + dqc + dqi)/dt + rain + snow = 0. Enthalpy:
    Σ ρ·dz·(cp·dT − Lv·dqc − Ls·dqi)/dt = Lv·rain + Ls·snow, with the moist
    cp the scheme converts latent heat with, evaluated at the step-start
    humidity (#706). Both bounds are relative to the gross movement.
    """
    t, rain, snow = out[0], float(out[1]), float(out[2])
    n = col["T"].shape[0]
    mass = np.asarray(col["rho"] * col.get("dz", jnp.full(n, 500.0)))
    q_anchor = np.asarray(col.get("q_m1", col["q"]))
    cp = c.cpd + (c.cpv - c.cpd) * np.maximum(q_anchor, 0.0)

    dw = np.asarray(t.dqdt + t.dqcdt + t.dqidt)
    gross_w = float(np.sum((np.abs(np.asarray(t.dqdt))
                            + np.abs(np.asarray(t.dqcdt))
                            + np.abs(np.asarray(t.dqidt))) * mass))
    gross_w += abs(rain + snow)
    resid_w = float(np.sum(dw * mass) + rain + snow)
    assert gross_w > 0.0, f"{name}: column did nothing"
    assert abs(resid_w) < max(1e-5 * gross_w, 1e-12), (
        f"{name}: water open by {resid_w:.3e} (gross {gross_w:.3e})")

    heating = mass * cp * np.asarray(t.dtedt)
    dE = float(np.sum(heating - mass * c.alhc * np.asarray(t.dqcdt)
                      - mass * c.alhs * np.asarray(t.dqidt)))
    boundary = c.alhc * rain + c.alhs * snow
    gross_e = float(np.sum(np.abs(heating))) + abs(boundary)
    assert gross_e > 1.0, f"{name}: no heating — fixture is vacuous"
    assert abs(dE - boundary) < 1e-5 * gross_e, (
        f"{name}: enthalpy open by {dE - boundary:+.3e} W/m² "
        f"(gross {gross_e:.3e})")


def _spy(monkeypatch, module, name, pick):
    """Wrap ``module.name`` and record ``pick(args, kwargs, out)`` per call."""
    records = []
    original = getattr(module, name)

    def wrapper(*args, **kwargs):
        out = original(*args, **kwargs)
        jax.debug.callback(
            lambda *vals: records.append([np.asarray(v) for v in vals]),
            *pick(args, kwargs, out))
        return out

    monkeypatch.setattr(module, name, wrapper)
    return records


def _level_of(rho_column, rho):
    """Level index of a recorded air density (each level's is distinct)."""
    k = int(np.argmin(np.abs(np.asarray(rho_column) - rho)))
    np.testing.assert_allclose(rho_column[k], rho, rtol=1e-6)
    return k


# ---------------------------------------------------------------------------
# zrid and znidetr
# ---------------------------------------------------------------------------


class TestIceRadiusFromTemperature:
    """ECHAM ``zrid`` (F 945-956), in metres."""

    def test_values_against_the_formula(self):
        T = np.array([300.0, 273.15, 253.0, 233.0, 220.0, 200.0])
        got = np.asarray(ice_volume_mean_radius_from_temperature(
            jnp.asarray(T, dtype=jnp.float32), _P))
        r_eff = np.maximum(
            23.2 * np.exp(0.015 * np.minimum(T - 273.15, 0.0)), 1.0)
        expected = np.maximum(1e-6, 0.9e-6 * r_eff)
        np.testing.assert_allclose(got, expected, rtol=1e-6)
        # ECHAM's own values from the compiled reference (micrometres).
        np.testing.assert_allclose(
            got * 1e6, [20.88, 20.88, 15.43, 11.43, 9.41, 6.97], rtol=1e-3)
        assert np.all(np.diff(got[1:]) < 0.0)


class TestDetrainedIceCrystalNumber:
    """ECHAM ``znidetr`` (F 958-982) and its gates."""

    @staticmethod
    def _call(detr=1e-5, T=250.0, lo2_2d=True, cf=0.5, rho=0.6):
        arr = lambda v: jnp.array([v], dtype=jnp.float32)  # noqa: E731
        T = arr(T)
        zrid = ice_volume_mean_radius_from_temperature(T, _P)
        return float(detrained_ice_crystal_number(
            arr(detr), T, jnp.array([lo2_2d]), arr(cf), arr(rho), zrid,
            _P)[0]), float(zrid[0])

    def test_one_level_formula(self):
        got, zrid = self._call()
        expected = (0.9 * 0.5e-2 ** 2.475 * 1000.0 / 8.253e-3
                    * 0.6 * 1e-5 / (0.5 * zrid ** 2.475))
        np.testing.assert_allclose(got, expected, rtol=1e-5)
        # A physical number of detrained crystals, 1e5-1e7 /m^3.
        assert 1e5 < got < 1e7

    def test_echam_reference_values(self):
        """Crystals per kg of in-cloud detrained condensate, from ECHAM.

        ``znidetr / (ρ·zxtec/paclc)`` is a function of temperature alone;
        the compiled ECHAM routine gives 5.04e11 /kg at 225 K and 1.66e11 /kg
        at 255 K.
        """
        for T, per_kg in ((225.0, 5.04e11), (255.0, 1.66e11)):
            got, _ = self._call(detr=1e-5, T=T, lo2_2d=True, cf=0.5, rho=0.6)
            # The reference values carry three significant figures.
            np.testing.assert_allclose(got / (0.6 * 1e-5 / 0.5), per_kg,
                                       rtol=5e-3)

    def test_gates(self):
        cqtmin = float(_P.cqtmin)
        # Warm: no detrained ice number however much is detrained.
        assert self._call(T=275.0)[0] == cqtmin
        assert self._call(T=float(_P.tmelt))[0] == cqtmin
        # Mixed phase with lo2_2d false: none (the condensate goes liquid).
        assert self._call(T=250.0, lo2_2d=False)[0] == cqtmin
        # Mixed phase with lo2_2d true, and below cthomi regardless of it.
        assert self._call(T=250.0, lo2_2d=True)[0] > 1e3
        assert self._call(T=230.0, lo2_2d=False)[0] > 1e3
        # No cover beyond clc_min, or nothing detrained: the cqtmin floor.
        assert self._call(cf=float(_P.clc_min))[0] == cqtmin
        assert self._call(cf=0.0)[0] == cqtmin
        assert self._call(detr=0.0)[0] == cqtmin

    def test_number_joins_after_sedimentation_capped_at_icemax(
            self, monkeypatch):
        """``picnc = min(picnc_sedimented + znidetr, icemax)`` (F 1251-1252).

        Records the ICNC sedimentation returns and the number the NEXT
        consumer downstream receives, per level: the difference is exactly
        ``znidetr``, until the sum reaches ``icemax``.

        #972/#1110/#1116 moved ``melt_in_cloud_ice`` (split out of the old
        ``melting_snow_and_ice``) to run BEFORE sedimentation, matching
        ECHAM's own order (F 1176 precedes F 1227-1232) — it now receives
        the PRE-sedimentation, PRE-znidetr ICNC (``icnc0``), not the value
        this test pins. ``update_in_cloud_water`` (section 5.5, F 1511) is
        the first call after sedimentation that still takes the joined and
        capped number, so it is the one to spy on now.
        """
        n = 6
        T = jnp.full(n, 228.0)                       # below cthomi
        p = jnp.linspace(2.5e4, 4e4, n)
        rho = p / (287.0 * T)
        det = jnp.array([0.0, 2e-6, 2e-5, 2e-4, 2e-3, 0.0])
        col = dict(T=T, q=_qsat(T, p, "ice"), p=p, rho=rho,
                   cf=jnp.full(n, 0.5), qc=jnp.zeros(n), qi=det,
                   qi_m1=jnp.zeros(n), qc_m1=jnp.zeros(n),
                   det_qi=det, det_qc=jnp.zeros(n))
        sedi = _spy(monkeypatch, scheme_mod, "sedimentation_ice",
                    lambda a, k, out: (a[3], out[1]))
        # icnc_sedi (post-sedimentation + znidetr + zninucl, capped at
        # icemax) is update_in_cloud_water's 14th positional argument
        # (index 13: ...t_m1_k, ll_cc, icnc_sedi, ...).
        uicw = _spy(monkeypatch, scheme_mod, "update_in_cloud_water",
                    lambda a, k, out: (a[13],))
        _run(col)
        zrid = ice_volume_mean_radius_from_temperature(T, _P)
        lo2_2d = jnp.zeros(n, dtype=bool)            # irrelevant below cthomi
        znidetr = np.asarray(detrained_ice_crystal_number(
            det, T, lo2_2d, col["cf"], rho, zrid, _P))
        assert len(sedi) == n and len(uicw) == n
        seen = []
        for (rho_k, icnc_sed), (icnc_joined,) in zip(sedi, uicw):
            k = _level_of(rho, float(rho_k))
            expected = min(float(icnc_sed) + znidetr[k], float(_P.icemax))
            np.testing.assert_allclose(float(icnc_joined), expected,
                                       rtol=1e-5)
            seen.append(float(icnc_joined))
        assert max(seen) == pytest.approx(float(_P.icemax))  # the cap binds
        assert min(seen) < 1e3                                # and not always


# ---------------------------------------------------------------------------
# The section-1 criterion lo2_2d and the entry floor it depends on
# ---------------------------------------------------------------------------


class TestSectionOneCriterion:
    """``lo2_2d = 0.01·zvervx < zvervmax`` on the pre-detrainment state (F 858-885).

    Its inputs are the ice present before this step's detrainment,
    ``max(pxim1 + ztmst·pxite, 0)`` (F 859-860), and the step-start crystal
    number floored at ``cqtmin`` (F 604-605).
    """

    def test_inputs_are_the_pre_detrainment_ice_and_floored_number(
            self, monkeypatch):
        n = 8
        T = jnp.array([236.0, 245.0, 250.0, 255.0, 258.0, 260.0, 262.0,
                       265.0])
        p = jnp.linspace(3e4, 6.5e4, n)
        rho = p / (287.0 * T)
        qi_m1 = jnp.array([0.0, 2e-6, 1e-5, 0.0, 5e-6, 3e-6, 1e-5, 2e-6])
        # The pure upstream increment; at level 4 it takes more than the
        # step-start ice, which the criterion must see as no ice at all.
        dqi_up = jnp.array([0.0, 1e-6, -2e-6, 0.0, -8e-6, 0.0, 4e-6, 0.0])
        det_qi = jnp.array([0.0, 3e-6, 1e-5, 2e-5, 5e-6, 0.0, 2e-6, 1e-5])
        qni = jnp.array([-50.0, 0.0, 2e3, 0.0, 1e4, -1.0, 3e2, 50.0])
        cf = jnp.array([0.5, 0.3, 0.8, 0.6, 0.005, 0.7, 0.9, 0.4])
        tke = jnp.array([0.2, 0.0, 0.2, 0.0, 0.2, 0.05, 0.0, 0.2])
        col = dict(T=T, q=_qsat(T, p, "ice"), p=p, rho=rho, cf=cf, tke=tke,
                   qc=jnp.zeros(n), qc_m1=jnp.zeros(n), det_qc=jnp.zeros(n),
                   qi_m1=qi_m1, det_qi=det_qi, qi=qi_m1 + dqi_up + det_qi,
                   qni=qni)
        vmax = _spy(monkeypatch, scheme_mod, "threshold_vert_vel",
                    lambda a, k, out: (k["icnc"], k["ice_radius"], out))
        crit = _spy(monkeypatch, scheme_mod, "detrained_ice_crystal_number",
                    lambda a, k, out: (a[2],))
        _run(col)
        # The section-1 call is the one on whole columns; the sweep's
        # per-level calls (section 4, WBF) are on scalars.
        sec1 = [r for r in vmax if r[0].ndim == 1]
        assert len(sec1) == 1 and len(crit) == 1
        icnc, radius, zvervmax = sec1[0]

        icnc0 = np.maximum(np.asarray(qni * rho), float(_P.cqtmin))
        np.testing.assert_allclose(icnc, icnc0, rtol=1e-6)
        assert np.all(icnc > 0.0)

        def schumann(ice):
            ice_gm3 = (1000.0 * ice * rho
                       / jnp.maximum(cf, float(_P.clc_min)))
            return np.asarray(scheme_mod.ice_volume_mean_radius_schumann(
                ice_gm3, jnp.asarray(icnc0, jnp.float32), _P))

        pre = schumann(jnp.maximum(qi_m1 + dqi_up, 0.0))
        np.testing.assert_allclose(radius, pre, rtol=1e-6)
        # ...and not the radius of the ice including this step's detrainment.
        post = schumann(qi_m1 + dqi_up + det_qi)
        assert np.any(np.abs(post - pre) > 1e-3 * pre)

        updraft = np.asarray(turbulent_updraft_velocity(tke, _P))
        lo2_2d = crit[0][0]
        np.testing.assert_array_equal(lo2_2d, 0.01 * updraft < zvervmax)
        assert lo2_2d.any() and not lo2_2d.all()

    @pytest.mark.parametrize("where", ["quiescent", "lowest level"])
    def test_ice_free_cell_keeps_the_detrained_crystal_number(
            self, monkeypatch, where):
        """At zero updraft an ice-free cell passes ``lo2_2d`` (F 815, 885).

        With no crystals and no ice the threshold updraft is set by the
        cqtmin floor, so it is tiny but positive, and a zero updraft (no
        TKE, or the lowest level, where ECHAM zeroes the turbulent term)
        is below it: ``ll_cv`` holds and the detrained ice arrives with
        its crystal number. A 0 floor would make the threshold exactly 0,
        fail the strict test, and leave the ice number-less. A raw tracer
        of 0 and one of cqtmin/ρ are the same state after the floor.
        """
        n = 8
        k = 3 if where == "quiescent" else n - 1
        T = jnp.full(n, 258.0)
        p = jnp.linspace(4e4, 7e4, n)
        rho = p / (287.0 * T)
        det = jnp.zeros(n).at[k].set(2e-5)
        col = dict(T=T, q=0.98 * _qsat(T, p, "water"), p=p, rho=rho,
                   cf=jnp.full(n, 0.6),
                   tke=jnp.full(n, 0.0 if where == "quiescent" else 0.5),
                   qc=jnp.zeros(n), qc_m1=jnp.zeros(n), det_qc=jnp.zeros(n),
                   qi=det, qi_m1=jnp.zeros(n), det_qi=det)
        crit = _spy(monkeypatch, scheme_mod, "detrained_ice_crystal_number",
                    lambda a, k_, out: (a[2], out))

        at_zero = dict(col, qni=jnp.zeros(n))
        out_zero = _run(at_zero)
        lo2_2d, znidetr = crit[-1]
        assert bool(lo2_2d[k]), "ice-free cell failed lo2_2d at zero updraft"
        zrid = ice_volume_mean_radius_from_temperature(T, _P)
        expected = float(detrained_ice_crystal_number(
            det, T, jnp.ones(n, dtype=bool), col["cf"], rho, zrid, _P)[k])
        np.testing.assert_allclose(float(znidetr[k]), expected, rtol=1e-5)
        assert expected > 1e5

        icnc_end = np.asarray((at_zero["qni"] + DT * out_zero[0].dqnidt)
                              * rho)
        # The cold chain removes crystals, nothing here adds any: the end
        # ICNC is a sizeable fraction of the detrained number.
        assert 0.05 * expected < icnc_end[k] <= 1.0001 * expected, (
            icnc_end[k], expected)

        at_cqtmin = dict(col, qni=float(_P.cqtmin) / rho)
        out_cqtmin = _run(at_cqtmin)
        for x, y in zip(_end_state(at_zero, out_zero),
                        _end_state(at_cqtmin, out_cqtmin)):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y),
                                       rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(
            icnc_end,
            np.asarray((at_cqtmin["qni"] + DT * out_cqtmin[0].dqnidt) * rho),
            rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# ICE-1: detrained ice is not sedimented this step
# ---------------------------------------------------------------------------


class TestDetrainedIceIsNotSedimented:
    """Sedimentation sees ``pxim1 + ztmst·pxite`` only (F 1227-1248)."""

    N = 8
    K = 3

    def _column(self, where):
        n, k = self.N, self.K
        T = jnp.full(n, 225.0)
        p = jnp.linspace(2e4, 3.5e4, n)
        rho = p / (287.0 * T)
        mass = jnp.zeros(n).at[k].set(2e-4)
        col = dict(T=T, q=_qsat(T, p, "ice"), p=p, rho=rho,
                   cf=jnp.zeros(n).at[k].set(1.0),
                   qc=jnp.zeros(n), qc_m1=jnp.zeros(n),
                   det_qc=jnp.zeros(n), qi=mass)
        if where == "detrained":
            col.update(qi_m1=jnp.zeros(n), det_qi=mass, qni=jnp.zeros(n))
        else:
            # The same mass carried from the step start as a few large
            # crystals, which do fall.
            col.update(qi_m1=mass, det_qi=jnp.zeros(n),
                       qni=jnp.where(mass > 0, 2e3, 0.0))
        return col

    def _flux_out_of_level(self, monkeypatch, col):
        records = _spy(monkeypatch, scheme_mod, "sedimentation_ice",
                       lambda a, k, out: (a[3], out[2]))
        out = _run(col)
        for rho_k, flux in records:
            if _level_of(col["rho"], float(rho_k)) == self.K:
                return float(flux), out
        raise AssertionError("level not recorded")

    def test_detrained_ice_does_not_fall_this_step(self, monkeypatch):
        col = self._column("detrained")
        flux, out = self._flux_out_of_level(monkeypatch, col)
        assert flux == 0.0, f"detrained ice sedimented: flux {flux:.3e}"
        _, _, _, qi_end = _end_state(col, out)
        # Full cover (no clear-sky share), ice saturation (no deposition):
        # the level keeps the detrained mass up to the scheme's own sinks.
        assert float(qi_end[self.K]) > 0.5 * float(col["det_qi"][self.K])
        # Nothing reaches the levels below through sedimentation.
        assert float(jnp.max(jnp.abs(out[0].dqidt[self.K + 1:]))) < 1e-12
        assert_column_budgets_close("detrained ice", col, out)

    def test_carried_ice_does_fall(self, monkeypatch):
        col = self._column("carried")
        flux, out = self._flux_out_of_level(monkeypatch, col)
        assert flux > 1e-7, "carried ice did not sediment — fixture is off"
        _, _, _, qi_end = _end_state(col, out)
        detrained_end = _end_state(
            self._column("detrained"), _run(self._column("detrained")))[3]
        assert float(qi_end[self.K]) < float(detrained_end[self.K])


# ---------------------------------------------------------------------------
# ICE-2: zrid is the radius of the ICNC diagnosis
# ---------------------------------------------------------------------------


class TestIcncDiagnosisRadius:
    """``update_in_cloud_water`` inverts ice mass at ``zrid`` (F 1511, 2616)."""

    def test_echam_reference_value(self):
        """ECHAM diagnoses 2.98e5 /m³ at 200 K from 1.44e-6 kg/kg, ρ = 0.271."""
        from .lohmann_2m import update_in_cloud_water
        one = lambda v: jnp.array([v], dtype=jnp.float32)  # noqa: E731
        T = one(200.0)
        _, icnc, *_ = update_in_cloud_water(
            aerosol_number_available=one(1.6e4), activated_cdnc=one(0.0),
            condensation_rate=one(0.0), deposition_rate=one(0.0),
            tompkins_genti=one(0.0), tompkins_gentl=one(0.0),
            newly_formed_ice=one(0.0), specific_humidity_tmp=one(1e-6),
            sat_spec_humidity_tmp=one(1e-6), air_density=one(0.271),
            ice_radius_mean=ice_volume_mean_radius_from_temperature(T, _P),
            temp_prev=T, cloud_flag=jnp.array([True]),
            ice_crystal_number=one(0.0), nucleation_rate=one(0.0),
            droplet_number=one(0.0), cloud_fraction=one(1.0),
            cloud_ice_in_cloud=one(1.44e-6), cloud_liquid_in_cloud=one(0.0),
            dt=jnp.float32(DT), params=_P)
        np.testing.assert_allclose(float(icnc[0]), 2.98e5, rtol=5e-3)

    def test_number_less_ice_is_diagnosed_at_zrid(self, monkeypatch):
        n = 6
        T = jnp.linspace(215.0, 250.0, n)
        p = jnp.linspace(2e4, 4.5e4, n)
        rho = p / (287.0 * T)
        qi = jnp.full(n, 5e-6)
        col = dict(T=T, q=_qsat(T, p, "ice"), p=p, rho=rho,
                   cf=jnp.full(n, 1.0), qc=jnp.zeros(n), qi=qi,
                   qni=jnp.zeros(n))                 # ice mass, no crystals
        records = _spy(
            monkeypatch, scheme_mod, "update_in_cloud_water",
            # (rho, prid, icnc in, in-cloud ice out, icnc out)
            lambda a, k, out: (a[9], a[10], a[13], out[5], out[1]))
        _run(col)
        zrid = np.asarray(ice_volume_mean_radius_from_temperature(T, _P),
                          dtype=np.float64)
        diagnosed = 0
        for rho_k, prid, icnc_in, qib, icnc_out in records:
            k = _level_of(rho, float(rho_k))
            np.testing.assert_allclose(float(prid), zrid[k], rtol=1e-6)
            if float(icnc_in) <= float(_P.icemin) and float(qib) > 1e-12:
                formula = (0.75 * float(rho_k) * float(qib)
                           / (np.pi * float(_P.rhoice) * zrid[k] ** 3))
                expected = max(min(formula, float(_P.icemax)),
                               float(_P.icemin))
                np.testing.assert_allclose(float(icnc_out), expected,
                                           rtol=1e-4)
                diagnosed += 1
        assert diagnosed >= n // 2, f"only {diagnosed} levels diagnosed"


# ---------------------------------------------------------------------------
# ICE-4: the detrained condensate is re-split by lo2
# ---------------------------------------------------------------------------


class TestDetrainmentPhaseSplit:
    """``zxtec`` goes to ice where ``lo2`` holds, liquid elsewhere (F 1301-1317).

    The re-split makes the scheme's result independent of how the
    convection scheme split the condensate, PROVIDED the provisional
    temperature carries the latent heat of that split (convection heats ice
    with Ls, liquid with Lv). Each test runs the same detrainment both ways
    and requires identical end states — which pins the reclassification
    and its fusion-heat correction together, exactly.
    """

    N = 8
    K = 3
    D = 2e-5

    def _pair(self, T_value, tke):
        n = self.N
        T = jnp.full(n, T_value)
        p = jnp.linspace(4e4, 7e4, n)
        rho = p / (287.0 * T)
        q = 0.98 * _qsat(T, p, "water")
        lvdcp, lsdcp = latent_heat_over_cp(q)
        d = jnp.zeros(n).at[self.K].set(self.D)
        base = dict(p=p, rho=rho, q=q, q_m1=q, T_m1=T, cf=jnp.full(n, 0.6),
                    tke=jnp.full(n, tke), qc_m1=jnp.zeros(n),
                    qi_m1=jnp.zeros(n))
        as_ice = dict(base, T=T + (lsdcp - lvdcp) * d, qc=jnp.zeros(n),
                      qi=d, det_qc=jnp.zeros(n), det_qi=d)
        as_liquid = dict(base, T=T, qc=d, qi=jnp.zeros(n), det_qc=d,
                         det_qi=jnp.zeros(n))
        return as_ice, as_liquid, (lsdcp - lvdcp)

    def _assert_same_end_state(self, a, out_a, b, out_b):
        # The tolerances are float32 round-off of the provisional
        # temperature (one ulp at 250 K is 1.5e-5 K, which the saturation
        # adjustment turns into ~1e-10 kg/kg); a missing or wrong fusion-heat
        # correction shifts T by (Ls−Lv)/cp·D ≈ 7e-3 K.
        for name, x, y, tol in zip(
                ("T", "q", "qc", "qi"), _end_state(a, out_a),
                _end_state(b, out_b), (1e-4, 2e-9, 2e-9, 2e-9)):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y),
                                       atol=tol, rtol=0, err_msg=name)
        np.testing.assert_allclose(float(out_a[1] + out_a[2]),
                                   float(out_b[1] + out_b[2]),
                                   rtol=1e-5, atol=1e-12)

    def test_below_cthomi_detrained_liquid_ends_as_ice(self):
        as_ice, as_liquid, _ = self._pair(230.0, tke=0.5)
        out_i, out_l = _run(as_ice), _run(as_liquid)
        self._assert_same_end_state(as_ice, out_i, as_liquid, out_l)
        _, _, qc_end, qi_end = _end_state(as_liquid, out_l)
        assert abs(float(qc_end[self.K])) < 1e-12, "liquid survived < cthomi"
        assert float(qi_end[self.K]) > 0.3 * self.D
        assert_column_budgets_close("liquid→ice", as_liquid, out_l)
        assert_column_budgets_close("ice kept", as_ice, out_i)

    def test_mixed_phase_without_lo2_detrained_ice_ends_as_liquid(self):
        # Turbulent (TKE > 0) and crystal-free: the updraft exceeds the
        # Korolev/Mazin threshold, so lo2 is false and the ice is liquid.
        as_ice, as_liquid, fusion_over_cp = self._pair(258.0, tke=0.5)
        out_i, out_l = _run(as_ice), _run(as_liquid)
        self._assert_same_end_state(as_ice, out_i, as_liquid, out_l)
        _, _, qc_end, qi_end = _end_state(as_ice, out_i)
        assert float(qc_end[self.K]) > 0.3 * self.D, "ice not made liquid"
        assert abs(float(qi_end[self.K])) < 1e-12
        # The reclassified mass ``move = D`` carries −(Ls−Lv)/cp·move/dt:
        # it is the whole difference between the two temperature tendencies.
        diff = np.asarray(out_i[0].dtedt - out_l[0].dtedt)
        expected = -np.asarray(fusion_over_cp) * self.D / DT
        np.testing.assert_allclose(diff[self.K], expected[self.K],
                                   rtol=1e-3)
        np.testing.assert_allclose(np.delete(diff, self.K), 0.0, atol=1e-9)
        assert_column_budgets_close("ice→liquid", as_ice, out_i)
        assert_column_budgets_close("liquid kept", as_liquid, out_l)

    def test_mixed_phase_with_lo2_detrained_liquid_ends_as_ice(self):
        # Quiescent (TKE = 0): the updraft never exceeds the threshold, so
        # lo2 holds and the condensate is ice.
        as_ice, as_liquid, _ = self._pair(258.0, tke=0.0)
        out_i, out_l = _run(as_ice), _run(as_liquid)
        self._assert_same_end_state(as_ice, out_i, as_liquid, out_l)
        _, _, qc_end, qi_end = _end_state(as_liquid, out_l)
        assert abs(float(qc_end[self.K])) < 1e-12
        assert float(qi_end[self.K]) > 0.3 * self.D
        assert_column_budgets_close("mixed liquid→ice", as_liquid, out_l)


class TestSupersaturationCorrectionSeesDetrainedIce:
    """Section 5.4 receives the lo2 ice part of the detrainment (F 1490, 2361).

    ECHAM passes ``zxite = MERGE(zxtec, 0, lo2)`` (F 1309) as the tendency
    argument of ``mixed_phase_deposition_and_corrections``, which adds
    ``ztmst·pxite`` to the post-sedimentation ice for its own phase test
    (F 2361-2362).
    """

    @staticmethod
    def _records_by_level(records, rho):
        return {_level_of(rho, float(r[0])): r for r in records}

    def test_argument_is_the_ice_part_per_second(self, monkeypatch):
        n = 6
        T = jnp.array([230.0, 280.0, 258.0, 258.0, 250.0, 270.0])
        p = jnp.linspace(3e4, 8e4, n)
        rho = p / (287.0 * T)
        # Below cthomi (ice), warm (liquid), mixed and turbulent without
        # crystals (liquid), mixed and quiescent (ice), then none.
        det_qc = jnp.array([1e-5, 1e-5, 0.0, 2e-5, 0.0, 0.0])
        det_qi = jnp.array([5e-6, 0.0, 2e-5, 0.0, 0.0, 0.0])
        tke = jnp.array([0.3, 0.3, 5.0, 0.0, 0.3, 0.3])
        col = dict(T=T, q=0.95 * _qsat(T, p, "water"), p=p, rho=rho,
                   cf=jnp.full(n, 0.6), tke=tke,
                   qc=det_qc, qc_m1=jnp.zeros(n), det_qc=det_qc,
                   qi=det_qi, qi_m1=jnp.zeros(n), det_qi=det_qi)
        records = _spy(monkeypatch, scheme_mod,
                       "mixed_phase_deposition_and_corrections",
                       lambda a, k, out: (a[12], a[16]))
        _run(col)
        got = self._records_by_level(records, rho)
        assert sorted(got) == list(range(n))
        is_ice = np.array([True, False, False, True, False, False])
        expected = np.where(is_ice, np.asarray(det_qc + det_qi) / DT, 0.0)
        np.testing.assert_allclose([float(got[k][1]) for k in range(n)],
                                   expected, rtol=1e-6, atol=0.0)

    def test_detrained_ice_decides_the_phase_of_the_correction(
            self, monkeypatch):
        """A cell where the routine's own lo2 rests on the detrained ice.

        The step-start temperature is just below cthomi, so the section-4
        lo2 is ice and the detrained ice goes to ice; the provisional
        temperature is above cthomi, so the routine's lo2 falls to the
        updraft test, whose threshold grows with the ice it is given. The
        updraft sits between the thresholds with and without the detrained
        ice: with it (ECHAM's input) the cell's ice supersaturation
        deposits; without it the routine takes the liquid branch, which
        leaves ice-supersaturated vapour alone.
        """
        n, k, D = 6, 2, 1e-6
        T_m1 = jnp.full(n, 237.9)
        dT = 1.0
        p = jnp.linspace(2.5e4, 4e4, n)
        rho = p / (287.0 * T_m1)
        qs, dqs = thermodynamics.saturation_specific_humidity_and_derivative(
            T_m1, p, phase="ice")
        det = jnp.zeros(n).at[k].set(D)
        col = dict(T=T_m1 + dT, T_m1=T_m1, q=1.15 * qs + dqs * dT,
                   q_m1=1.15 * qs, p=p, rho=rho, cf=jnp.full(n, 0.9),
                   tke=jnp.full(n, 0.3),
                   qc=jnp.zeros(n), qc_m1=jnp.zeros(n), det_qc=jnp.zeros(n),
                   qi=det, qi_m1=jnp.zeros(n), det_qi=det)
        assert float(T_m1[k]) < float(_P.cthomi) < float(col["T"][k])
        records = _spy(monkeypatch, scheme_mod,
                       "mixed_phase_deposition_and_corrections",
                       # (rho, pxite, updraft, threshold, deposition)
                       lambda a, k_, out: (a[12], a[16], a[17], out[5],
                                           out[1]))
        out_with = _run(col)
        _, pxite, verv, vmax_with, dep_with = self._records_by_level(
            records, rho)[k]
        np.testing.assert_allclose(float(pxite), D / DT, rtol=1e-6)

        records.clear()
        spied = scheme_mod.mixed_phase_deposition_and_corrections

        def without_detrained_ice(*args, **kwargs):
            args = list(args)
            args[16] = jnp.zeros_like(args[16])
            return spied(*args, **kwargs)

        monkeypatch.setattr(scheme_mod,
                            "mixed_phase_deposition_and_corrections",
                            without_detrained_ice)
        out_without = _run(col)
        _, _, _, vmax_without, dep_without = self._records_by_level(
            records, rho)[k]

        # The fixture: the updraft lies between the two thresholds.
        assert float(vmax_without) < 0.01 * float(verv) < float(vmax_with)
        # With the detrained ice the supersaturation deposits (tens of
        # micrograms per kg); without it almost nothing does.
        assert float(dep_with) > 1e-5
        assert float(dep_without) < 1e-2 * float(dep_with)
        gained = DT * float(out_with[0].dqidt[k] - out_without[0].dqidt[k])
        assert gained > 0.5 * float(dep_with)
        assert_column_budgets_close("5.4 with detrained ice", col, out_with)


# ---------------------------------------------------------------------------
# ICE-5: number tendencies against the raw tracers
# ---------------------------------------------------------------------------


class TestNumberTendencyAgainstRawTracer:
    """``pxtte = (n/ρ − pxtm1)/ztmst`` with the RAW ``pxtm1`` (F 1781, 3625).

    The entry floor at ``cqtmin`` (F 600-605) shapes the working numbers
    only, so the end-of-step tracer ``raw + dt·tendency`` is the scheme's
    own number: a negative raw tracer ends exactly where a zero one does.
    There is no upper bound on entry (ECHAM has none, F 600-605): ICNC is
    capped at ``icemax`` once the detrained number has joined it (F 1252),
    and CDNC is not capped at all.
    """

    N = 8

    def _column(self, qni, qnc):
        n = self.N
        T = jnp.linspace(240.0, 275.0, n)
        p = jnp.linspace(4e4, 8e4, n)
        rho = p / (287.0 * T)
        qc = jnp.array([0, 3e-4, 3e-4, 3e-4, 3e-4, 3e-4, 0, 0], jnp.float32)
        qi = jnp.array([1e-5, 1e-5, 1e-5, 1e-5, 0, 0, 0, 1e-5], jnp.float32)
        return dict(T=T, q=0.95 * _qsat(T, p, "water"), p=p, rho=rho,
                    qc=qc, qi=qi, cf=jnp.where(qc + qi > 0, 0.7, 0.0),
                    qni=jnp.asarray(qni, jnp.float32),
                    qnc=jnp.asarray(qnc, jnp.float32),
                    tke=jnp.full(n, 0.3))

    @staticmethod
    def _end(col, out, name):
        tend = out[0].dqnidt if name == "qni" else out[0].dqncdt
        return np.asarray(col[name] + DT * tend, dtype=np.float64)

    def test_negative_raw_tracer_ends_where_zero_does(self):
        qni_raw = [-5e3, 1e4, -1.0, 5e4, 2.0, -7.0, -3.0, 1e3]
        qnc_raw = [1e7, -3e6, 5e7, -1.0, 3e7, 2.0, -4e5, 1e6]
        raw = self._column(qni_raw, qnc_raw)
        floored = self._column(np.maximum(qni_raw, 0.0),
                               np.maximum(qnc_raw, 0.0))
        out_raw, out_floored = _run(raw), _run(floored)
        for name in ("qni", "qnc"):
            end_raw = self._end(raw, out_raw, name)
            end_floored = self._end(floored, out_floored, name)
            # Float32 round-off of raw + dt·(n/ρ − raw)/dt, relative to the
            # raw magnitude; the defect this pins leaves the whole floor
            # residual (the negative raw value) in the tracer.
            scale = (np.maximum(np.abs(np.asarray(raw[name])),
                                np.abs(end_floored)) + 1.0)
            assert np.all(np.abs(end_raw - end_floored) <= 1e-5 * scale), (
                name, end_raw, end_floored)
            assert np.all(end_raw >= -1e-5 * scale), (name, end_raw)
        # Where the ccwmin repair empties the ice (returned to vapour), the
        # number goes with it, whatever the raw tracer held.
        end_ni = self._end(raw, out_raw, "qni")
        end_qi = np.asarray(raw["qi"] + DT * out_raw[0].dqidt)
        repaired = np.abs(end_qi) < 1e-12
        assert repaired.sum() >= 2, "no repaired level — fixture is off"
        np.testing.assert_allclose(end_ni[repaired], 0.0,
                                   atol=1e-5 * float(np.max(np.abs(qni_raw))))

    def test_no_entry_cap_icnc_capped_after_detrained_number(self):
        rho = np.asarray(self._column(np.zeros(self.N), np.zeros(self.N))["rho"])
        qni_raw = np.full(self.N, 1e3)
        qnc_raw = np.full(self.N, 5e7)
        qni_raw[1] = 3.0 * float(_P.icemax) / rho[1]   # ice + liquid level
        qnc_raw[5] = 3.0e11 / rho[5]                   # liquid-only level
        col = self._column(qni_raw, qnc_raw)
        out = _run(col)
        icnc_end = self._end(col, out, "qni") * rho
        cdnc_end = self._end(col, out, "qnc") * rho
        # ICNC: from 3·icemax, capped at icemax once the detrained number
        # has joined (F 1252); the cold chain then only removes crystals.
        assert icnc_end[1] <= float(_P.icemax) * 1.0001
        # CDNC: ECHAM has no cap, so 3e11 /m³ survives the step (warm rain
        # barely touches so many droplets); an entry cap would end it at
        # or below 1e11.
        assert cdnc_end[5] > 1.5e11


# ---------------------------------------------------------------------------
# ICE-6, DeMott density, the freezing substitute's number cap
# ---------------------------------------------------------------------------


def _supercooled_liquid_column(n=8):
    """Mixed-phase deck, turbulent so WBF stays shut.

    The deck holds ice mass above ``ccwmin`` but only ~70 crystals/m³, fewer
    than DeMott's ~300 at 256 K: the heterogeneous-freezing substitute then
    creates crystals, and they survive the step (in an ice-free deck the few
    hundred frozen droplets weigh less than ``ccwmin`` and the negative-mass
    repair removes them again).
    """
    T = jnp.full(n, 256.0)
    p = jnp.linspace(4e4, 7e4, n)
    rho = p / (287.0 * T)
    qc = jnp.zeros(n).at[2:6].set(3e-4)
    deck = qc > 0
    return dict(T=T, q=_qsat(T, p, "water"), p=p, rho=rho, qc=qc,
                qi=jnp.where(deck, 3e-5, 0.0), cf=jnp.where(deck, 0.8, 0.0),
                qnc=jnp.where(deck, 5e7, 0.0), qni=jnp.where(deck, 100.0, 0.0),
                tke=jnp.full(n, 5.0))


def _outputs_equal(out_a, out_b):
    for x, y in zip(jax.tree.leaves(out_a[0]), jax.tree.leaves(out_b[0])):
        if not np.array_equal(np.asarray(x), np.asarray(y)):
            return False
    return float(out_a[1]) == float(out_b[1]) and float(out_a[2]) == float(out_b[2])


class TestInpFloor:
    """``n_inp = max(ice_nuclei, DeMott)`` of the ``AerosolFreeFreezing.DEMOTT`` closure.

    ``ice_nuclei`` is that closure's optional external INP (no in-tree term
    publishes it since JAM moved to ECHAM-HAM's rates); DeMott stays the
    floor. Since #1149 made ``lccnclim`` the aerosol-free DEFAULT, every
    call here uses ``_DEMOTT_P`` (an explicit ``AerosolFreeFreezing.DEMOTT``
    override) to keep exercising this closure at all -- ``ice_nuclei`` and
    ``n_aer_coarse`` are read only inside it (``lccnclim`` ignores both).
    """

    def test_tiny_online_inp_leaves_the_demott_floor(self):
        col = _supercooled_liquid_column()
        base = _run(col, params=_DEMOTT_P)
        tiny = _run(dict(col, inp=jnp.where(col["qc"] > 0, 1e-3, 0.0)), params=_DEMOTT_P)
        assert _outputs_equal(base, tiny), (
            "a tiny external INP switched the DeMott floor off")
        # ...and the floor is doing something here: fewer coarse aerosol
        # (a smaller DeMott INP) makes fewer crystals.
        cleaner = _run(col, params=_DEMOTT_P.replace(n_aer_coarse=0.01))
        fewer = float(jnp.sum((base[0].dqnidt - cleaner[0].dqnidt)
                              * col["rho"]))
        assert fewer > 0.0, "the DeMott floor is inactive in this fixture"

    def test_large_online_inp_wins(self):
        col = _supercooled_liquid_column()
        base = _run(col, params=_DEMOTT_P)
        large = _run(dict(col, inp=jnp.where(col["qc"] > 0, 1e5, 0.0)), params=_DEMOTT_P)
        extra = float(jnp.sum((large[0].dqnidt - base[0].dqnidt) * col["rho"]))
        assert extra > 0.0, "a large external INP did not raise the ICNC"

    def test_floor_gradient_matches_a_central_difference(self):
        """d/d n_aer_coarse where the DeMott floor sets the new crystals."""
        col = _supercooled_liquid_column()
        # ECHAM's droplet floor, the fixture's regime: reactivation holds three of
        # the deck's four cells (33-42 cm^-3) at it. At the JAM default of 10 no
        # finite-difference step of this column is clean enough to check against.
        p = _DEMOTT_P.replace(cdnc_min_fixed=40.0)

        def f(n_aer_coarse):
            return _tendency_outputs(
                _run(col, params=p.replace(n_aer_coarse=n_aer_coarse)))

        grad = jax.grad(lambda x: jnp.sum(f(x)[5] ** 2))(p.n_aer_coarse)
        assert bool(jnp.isfinite(grad)) and float(grad) != 0.0
        check_gradients(f, (p.n_aer_coarse,), rtol=1e-2, seed=0,
                        adjoint_rtol=1e-3)


class TestDeMottAmbientDensity:
    """DeMott (2010) is per standard litre; the scheme needs ambient m^-3."""

    def test_density_scaling(self):
        T = jnp.array([260.0, 250.0, 240.0], dtype=jnp.float32)
        rho_stp = 101350.0 / (c.rd * 273.15)
        at_stp = np.asarray(demott2010_inp(T, 0.5, rho_stp))
        d_t = 273.16 - np.asarray(T, dtype=np.float64)
        per_std_litre = 5.94e-5 * d_t ** 3.33 * 0.5 ** (0.0264 * d_t + 0.0033)
        np.testing.assert_allclose(at_stp, 1e3 * per_std_litre, rtol=1e-5)
        half = np.asarray(demott2010_inp(T, 0.5, 0.5 * rho_stp))
        np.testing.assert_allclose(half, 0.5 * at_stp, rtol=1e-6)

    def test_zero_aerosol_gives_exactly_zero_inp(self):
        """``n_aer_coarse_cm3=0`` is "no background aerosol", not 0.01 cm^-3.

        Before jax-gcm#1087's fix this used ``jnp.maximum(n_aer_coarse_cm3,
        0.01)``, so an explicit "no aerosol" call still produced a nonzero
        INP number (the mechanism behind the issue's `detrainment_mixed_lo2_
        false` discrepancy: a CDNC-exactly-at-the-activation-floor cell got
        nudged a few hundred m^-3 below the floor by this spurious freezing,
        flipping the downstream warm-rain gate).
        """
        T = jnp.array([260.0, 250.0, 240.0, 230.0], dtype=jnp.float32)
        rho_stp = 101350.0 / (c.rd * 273.15)
        zero = np.asarray(demott2010_inp(T, 0.0, rho_stp))
        np.testing.assert_array_equal(zero, 0.0)

        grad = jax.grad(
            lambda n: jnp.sum(demott2010_inp(T, n, rho_stp) ** 2))(0.0)
        assert bool(jnp.isfinite(grad))

    def test_demott_gradient_is_one_consistent_surrogates(self):
        """#1087's gradient fix, settled (PR #1114, threads 4273269231,
        4273566890, 4273897189). Two Codex rounds tried bounding the
        singular ``n_aer_coarse`` slope while keeping ``exponent``'s (hence
        temperature's) exact, first with a double-where (round 1: fixed
        n=0 but not the open neighbourhood above it) then with a DIFFERENT
        surrogate per argument (round 2: exact ``exponent`` + bounded ``n``
        is provably not the gradient of any single function -- pinning
        ``d/d(exponent) = n**exponent*log(n)`` forces the surrogate to be
        ``n**exponent`` itself wherever that holds, whose ``d/dn`` is then
        the very unbounded slope being bounded away from). The actual fix
        is ONE surrogate, split by region instead of by argument:

        (i)   n <= 0: the primal is identically 0 for every temperature
              (0**exponent == 0), so BOTH partials are exactly 0 there --
              not an approximation, the function genuinely does not vary;
        (ii)  0 < n: ``max(n, floor)**exponent``, one function, so both
              its ``n`` and ``exponent`` partials come from the SAME
              surrogate and the result is honestly integrable (symmetric
              Hessian, order-independent repeated ``jax.grad``) rather
              than merely finite.

        Checked at x64 (the n-neighbourhood divergence this guards against
        is a float64-magnitude story; float32 saturates and hides it).
        """
        with jax.enable_x64():
            T = jnp.array(255.0, dtype=jnp.float64)   # mixed-phase, active range
            rho = jnp.array(0.8, dtype=jnp.float64)
            rho_stp = 101350.0 / (c.rd * 273.15)
            delta_T = 273.16 - float(T)
            exponent = 0.0264 * delta_T + 0.0033
            prefactor = 5.94e-5 * delta_T ** 3.33 * 1e3 * float(rho) / rho_stp
            n_floor = 0.01
            dn_bound = abs(exponent * n_floor ** (exponent - 1.0) * prefactor)

            def f(temperature, n):
                return demott2010_inp(temperature, n, rho)

            # (iv) primal exact everywhere: n**exponent above 0 (via the
            # same prefactor demott2010_inp itself assembles), identically
            # 0 at and below 0.
            for n_val in (0.0, 1e-30, 1e-12, 1e-6, n_floor, 1.0):
                n = jnp.array(n_val, dtype=jnp.float64)
                val = f(T, n)
                expected = prefactor * n_val ** exponent if n_val > 0.0 else 0.0
                assert float(val) == pytest.approx(expected, rel=1e-9), n_val

            # (i) n = 0: BOTH partials exactly 0 (the single surrogate's
            # own n>0 mask makes this exact, not merely small).
            grad_T0, grad_n0 = jax.grad(f, argnums=(0, 1))(T, jnp.array(0.0))
            assert float(grad_T0) == 0.0
            assert float(grad_n0) == 0.0

            # (ii) 0 < n < floor: both partials are the ONE surrogate's --
            # not the exact formula's own (which would be unbounded in n,
            # or correct-but-inconsistent in exponent: the thing round 2
            # proved impossible to have both of at once). d/dn stays
            # within the same bound as before. The surrogate's own
            # d/d(exponent) at any sub-floor n is ``floor**exponent *
            # log(floor)`` (NOT the exact formula's ``n**exponent *
            # log(n)``) -- checked directly on the surrogate, since
            # demott2010_inp's own full d/dT also carries the OUTER
            # prefactor's ordinary (n-dependent-through-the-VALUE, not
            # the slope) chain-rule term and so is not this quantity by
            # itself; the surrogate is what jax-gcm#1087's third round is
            # actually about.
            for n_val in (1e-30, 1e-12, 1e-6):
                n = jnp.array(n_val, dtype=jnp.float64)
                grad_T, grad_n = jax.grad(f, argnums=(0, 1))(T, n)
                assert bool(jnp.isfinite(grad_T)) and bool(jnp.isfinite(grad_n))
                assert abs(float(grad_n)) <= dn_bound * (1.0 + 1e-9), n_val

                d_surrogate_d_exponent = jax.grad(
                    lambda e: _demott_n_aer_power_surrogate(n, e))(exponent)
                expected = n_floor ** exponent * float(jnp.log(n_floor))
                np.testing.assert_allclose(
                    d_surrogate_d_exponent, expected, rtol=1e-9, err_msg=n_val)

            # (iii) Hessian symmetry (sub-floor and above-floor): genuine
            # proof this is one function's gradient, not two glued together.
            for n_val in (1e-6, 1.0):
                n = jnp.array(n_val, dtype=jnp.float64)
                hess = jax.hessian(f, argnums=(0, 1))(T, n)
                d2_Tn, d2_nT = float(hess[0][1]), float(hess[1][0])
                np.testing.assert_allclose(d2_Tn, d2_nT, rtol=1e-10, atol=1e-30,
                                            err_msg=n_val)


class TestFreezingSubstituteNumberCap:
    """New crystals cannot exceed the droplets available."""

    def test_inp_beyond_the_droplet_number_changes_nothing(self):
        col = _supercooled_liquid_column()
        deck = col["qc"] > 0
        a = _run(dict(col, inp=jnp.where(deck, 1e9, 0.0)))
        b = _run(dict(col, inp=jnp.where(deck, 1e12, 0.0)))
        assert _outputs_equal(a, b), (
            "INP above CDNC kept adding crystals")
        # The deck froze, and it holds no more crystals than it had droplets.
        assert float(jnp.sum(a[0].dqcdt * col["rho"])) < 0.0
        # The droplets available to freeze: the start CDNC raised by
        # activation (``act``, 50 /cm³ in ``_run``) and floored at the fixed
        # minimum (40 /cm³).
        icnc_end = np.asarray((col["qni"] + DT * a[0].dqnidt) * col["rho"])
        icnc_start = np.asarray(col["qni"] * col["rho"])
        cdnc_avail = np.maximum.reduce([
            np.asarray(col["qnc"] * col["rho"]), np.full(icnc_end.shape, 5e7),
            np.full(icnc_end.shape, 1e6 * float(_P.cdnc_min_fixed))])
        deck = np.asarray(deck)
        assert np.all(icnc_end[deck]
                      <= 1.0001 * (cdnc_avail + icnc_start)[deck])


# ---------------------------------------------------------------------------
# Gradients and shapes
# ---------------------------------------------------------------------------


class TestIceSourceGradients:
    """AD through zrid, znidetr, the DeMott floor and the raw-tracer tendency.

    The column carries condensate, cover and detrainment at every level, off
    the scheme's exact-zero switches (see ``TestSchemeGradients2M``), cold
    enough that detrained ice keeps its number (ll_cv) and with a
    liquid-bearing, crystal-poor layer where the DeMott floor is active.
    """

    NLEV = 12

    def _column(self):
        n = self.NLEV
        T = jnp.linspace(222.0, 262.0, n)
        p = jnp.linspace(2.0e4, 6.5e4, n)
        rho = p / (287.0 * T)
        q = 0.97 * _qsat(T, p, "ice")
        qi_m1 = jnp.full(n, 4.1e-6).at[2:6].set(6.3e-5)
        qc_m1 = jnp.full(n, 2.3e-6).at[8:11].set(2.1e-4)
        det_qi = jnp.full(n, 3.3e-6).at[3:7].set(1.7e-5)
        det_qc = jnp.full(n, 1.1e-7)
        return dict(
            T=T + 0.2, T_m1=T, q=q, q_m1=q, p=p, rho=rho,
            qc_m1=qc_m1, qi_m1=qi_m1, det_qc=det_qc, det_qi=det_qi,
            qc=qc_m1 + det_qc, qi=qi_m1 + det_qi,
            qnc=5.3e7 * qc_m1 / 2.1e-4 + 1.0e6,
            qni=jnp.full(n, 3.1e3).at[2:6].set(2.2e4).at[8:11].set(40.0),
            cf=jnp.full(n, 0.21).at[2:7].set(0.62).at[8:11].set(0.71),
            tke=jnp.full(n, 0.13),
        )

    def _fn(self, col):
        # Central differences measure the forward model's slope, so the
        # sedimentation derivative is the exact one here, not the surrogate.
        def f(conv_effr2mvr, n_aer_coarse, det_qi, qni):
            params = _P.replace(conv_effr2mvr=conv_effr2mvr,
                                n_aer_coarse=n_aer_coarse,
                                sediment_surrogate_derivative=False)
            c2 = dict(col, det_qi=det_qi, qi=col["qi_m1"] + det_qi, qni=qni)
            return _tendency_outputs(_run(c2, params=params))
        return f

    def _args(self, col):
        return (_P.conv_effr2mvr, _P.n_aer_coarse, col["det_qi"], col["qni"])

    @pytest.mark.parametrize("seed", [0, 5])
    def test_gradients_match_a_central_difference(self, seed):
        col = self._column()
        check_gradients(self._fn(col), self._args(col), rtol=1e-2,
                        seed=seed, adjoint_rtol=1e-3)

    def test_new_inputs_carry_live_finite_gradients(self):
        col = self._column()
        f = self._fn(col)
        grads = jax.grad(
            lambda *a: sum(jnp.sum(x ** 2) for x in f(*a)),
            argnums=(0, 1, 2, 3))(*self._args(col))
        for name, g in zip(("conv_effr2mvr", "n_aer_coarse", "det_qi", "qni"),
                           grads):
            assert bool(jnp.all(jnp.isfinite(g))), name
            # This column's crystals (detrained, and sedimented in from the
            # ice aloft) outnumber the DeMott INP everywhere, so the floor
            # is legitimately inactive here; TestInpFloor pins its gradient.
            if name != "n_aer_coarse":
                assert bool(jnp.any(g != 0.0)), f"d/d{name} is zero"

    def test_gradients_finite_at_degenerate_points(self):
        base = self._column()
        n = self.NLEV
        zeros = jnp.zeros(n)
        for label, over in (
                ("no detrainment", dict(det_qi=zeros, det_qc=zeros)),
                ("zero raw number", dict(qni=zeros)),
                ("negative raw number", dict(qni=jnp.full(n, -50.0))),
                ("clear column", dict(cf=zeros)),
        ):
            col = dict(base, **over)
            f = self._fn(col)
            args = (_P.conv_effr2mvr, _P.n_aer_coarse, col["det_qi"],
                    col["qni"])
            grads = jax.grad(
                lambda *a: sum(jnp.sum(x ** 2) for x in f(*a)),
                argnums=(0, 1, 2, 3))(*args)
            for g in grads:
                assert bool(jnp.all(jnp.isfinite(g))), label


class TestColumnAndVmapAgree:
    """A ``(kx,)`` column and a vmapped batch agree per column."""

    def test_vmap_matches_single_columns(self):
        g = TestIceSourceGradients()
        cols = [g._column(), dict(g._column(), tke=jnp.full(g.NLEV, 0.9)),
                dict(g._column(), det_qi=jnp.zeros(g.NLEV),
                     qi=g._column()["qi_m1"])]
        keys = ("T", "q", "p", "qc", "qi", "qnc", "qni", "cf", "rho", "tke",
                "T_m1", "q_m1", "qc_m1", "qi_m1", "det_qc", "det_qi")
        stacked = {k: jnp.stack([col[k] for col in cols], axis=0)
                   for k in keys}
        n = g.NLEV

        def one(T, q, p, qc, qi, qnc, qni, cf, rho, tke, T_m1, q_m1,
                qc_m1, qi_m1, det_qc, det_qi):
            anchor, increments = _anchor_and_increments(
                T, q, qc, qi, T_m1, q_m1, qc_m1, qi_m1, det_qc, det_qi)
            return cloud_microphysics_2m(
                anchor[0], anchor[1], p, anchor[2], anchor[3], qnc, qni, cf,
                rho, jnp.full(n, 500.0), tke,
                jnp.full(n, 5e7), jnp.zeros(n), jnp.zeros(n), DT, _P,
                **increments)

        batched = jax.vmap(one)(*(stacked[k] for k in keys))
        for i, col in enumerate(cols):
            single = _run(col)
            for x, y in zip(jax.tree.leaves(single),
                            jax.tree.leaves(batched)):
                np.testing.assert_allclose(np.asarray(y)[i], np.asarray(x),
                                           rtol=1e-5, atol=1e-12)


# ---------------------------------------------------------------------------
# The term wrapper
# ---------------------------------------------------------------------------


class TestTermPassesDetrainment:
    """``Lohmann2MMicrophysics`` hands ``clouds.conv_detrainment_*`` to the scheme.

    The convection term returns its detrained condensate as its qc/qi
    tendency, so it sits in the running tendency ``_tendency_run``, adds it
    to ``clouds.qc/qi``, and publishes the two parts as kg/kg/s. A turbulent,
    crystal-free mixed-phase column receives detrained ICE at one level: the
    term must pass ``dt·conv_detrainment_*`` to the column function as the
    detrainment, out of the increments (the tendencies equal a direct call
    with those arguments, and differ from one with the same ice as an
    increment), and the scheme's lo2 criterion must reclassify the ice as
    liquid.
    """

    NLEV, NCOLS, K, D, DT = 8, 3, 3, 2e-5, 900.0

    def _inputs(self):
        from types import SimpleNamespace

        from jcm.physics.aerosol.aerosol_types import AerosolData
        from jcm.physics.clouds.cloud_data import CloudData
        from jcm.physics_interface import PhysicsState

        nlev, ncols = self.NLEV, self.NCOLS
        shape = (nlev, ncols)
        p_col = jnp.linspace(4e4, 7e4, nlev)
        t_col = jnp.full(nlev, 258.0)
        q_col = 0.98 * _qsat(t_col, p_col, "water")
        col = lambda v: v[:, None] * jnp.ones((1, ncols))  # noqa: E731
        pressure, temperature, humidity = col(p_col), col(t_col), col(q_col)
        rate_qi = jnp.zeros(shape).at[self.K].set(self.D / self.DT)
        clouds = CloudData.zeros((ncols,), nlev).copy(
            cloud_fraction=jnp.full(shape, 0.6),
            qc=jnp.zeros(shape), qi=rate_qi * self.DT,
            conv_detrainment_qc=jnp.zeros(shape),
            conv_detrainment_qi=rate_qi,
        )
        state = PhysicsState.zeros(
            shape, temperature=temperature, specific_humidity=humidity,
            tracers={"qc": jnp.zeros(shape), "qi": jnp.zeros(shape),
                     "qnc": jnp.zeros(shape), "qni": jnp.zeros(shape)})
        zeros = jnp.zeros(shape)
        diagnostics = {
            "_dt_seconds": self.DT,
            "pressure_full": pressure,
            "air_density": pressure / (287.05 * temperature),
            "layer_thickness": jnp.full(shape, 500.0),
            "clouds": clouds,
            "aerosol": AerosolData.zeros((ncols,), nlev),
            "vertical_diffusion": SimpleNamespace(tke=jnp.full(shape, 0.5)),
            # The running tendency after the convection term: its detrained
            # ice is its qi tendency, nothing else moves.
            "_tendency_run": {
                "u_wind": zeros, "v_wind": zeros,
                "temperature": zeros, "specific_humidity": zeros,
                "tracers": {"qc": zeros, "qi": rate_qi,
                            "qnc": zeros, "qni": zeros},
            },
        }
        return state, diagnostics

    def _direct(self, state, diagnostics, with_detrainment):
        """Run the column function on the term's inputs, the ice as detrainment or not.

        The anchor is the received state (no carried post-physics state) and
        the only change since it is the convection term's ice; without the
        detrainment arguments that ice is an upstream increment instead. The
        air density is ECHAM's ``papm1/(rd·ptvm1)`` at the anchor, as the term
        forms it, with the layer depth that keeps the diagnostics' layer mass.
        """
        clouds = diagnostics["clouds"]
        n = self.NLEV
        virtual_temperature = state.temperature * (
            1.0 + c.vtmpc1 * state.specific_humidity
            - (state.tracers["qc"] + state.tracers["qi"]))
        rho = diagnostics["pressure_full"] / (c.rd * virtual_temperature)
        dz = (diagnostics["air_density"] * diagnostics["layer_thickness"]) / rho
        outs = []
        for j in range(self.NCOLS):
            detr_qc = self.DT * clouds.conv_detrainment_qc[:, j]
            detr_qi = self.DT * clouds.conv_detrainment_qi[:, j]
            if with_detrainment:
                kwargs = dict(detrained_qc=detr_qc, detrained_qi=detr_qi)
            else:
                kwargs = dict(qc_increment=detr_qc, qi_increment=detr_qi)
            outs.append(cloud_microphysics_2m(
                state.temperature[:, j], state.specific_humidity[:, j],
                diagnostics["pressure_full"][:, j],
                state.tracers["qc"][:, j], state.tracers["qi"][:, j],
                jnp.zeros(n), jnp.zeros(n),
                clouds.cloud_fraction[:, j], rho[:, j], dz[:, j],
                diagnostics["vertical_diffusion"].tke[:, j],
                jnp.zeros(n), jnp.zeros(n), jnp.zeros(n), self.DT, _P,
                **kwargs)[0])
        return outs

    def test_detrainment_reaches_the_scheme_and_is_reclassified(self):
        from jcm.physics.clouds.lohmann_2m import Lohmann2MMicrophysics

        state, diagnostics = self._inputs()
        tendency, _ = Lohmann2MMicrophysics()(state, diagnostics, None, None)
        with_d = self._direct(state, diagnostics, with_detrainment=True)
        without_d = self._direct(state, diagnostics, with_detrainment=False)
        for j in range(self.NCOLS):
            for name, term, direct in (
                    ("qi", tendency.tracers["qi"], with_d[j].dqidt),
                    ("qc", tendency.tracers["qc"], with_d[j].dqcdt),
                    ("T", tendency.temperature, with_d[j].dtedt)):
                np.testing.assert_allclose(np.asarray(term[:, j]),
                                           np.asarray(direct), rtol=1e-5,
                                           atol=1e-12, err_msg=name)
            # As an upstream increment the same ice would be sedimented and
            # kept as ice.
            gap = float(jnp.abs(tendency.tracers["qc"][self.K, j]
                                - without_d[j].dqcdt[self.K]))
            assert gap > 0.1 * self.D / self.DT, gap
        # The host's end state (provisional clouds.qi + dt·tendency): the
        # detrained ice is liquid now, none of it left as ice.
        clouds = diagnostics["clouds"]
        qi_end = clouds.qi + self.DT * tendency.tracers["qi"]
        qc_end = clouds.qc + self.DT * tendency.tracers["qc"]
        assert float(jnp.max(jnp.abs(qi_end[self.K]))) < 1e-12
        assert float(jnp.min(qc_end[self.K])) > 0.3 * self.D
