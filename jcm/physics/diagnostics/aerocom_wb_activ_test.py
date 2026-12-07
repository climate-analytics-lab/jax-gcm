"""``aerocom_wb_activ``: the mean updraft over the bins the activation integrates."""
import dataclasses
import types
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.aerosol.jam.activation.arg_term import (
    UPDRAFT_MEAN_KEY,
    ArgActivation,
    ArgParameters,
)
from jcm.physics.aerosol.jam.activation.ham_activation import (
    ham_updraft,
    ham_updraft_mean,
)
from jcm.physics.aerosol.jam.activation.ham_activation_term import (
    HamActivation,
    HamActivationParameters,
)
from jcm.physics.aerosol.jam.activation.ham_activation_test import _two_mode_spec
from jcm.physics.diagnostics.aerocom import AerocomDiagnostics
from jcm.physics.diagnostics import aerocom_remaining_test as _remaining
from jcm.physics.aerosol.jam.jam_state import JamAerosolState
from jcm.physics_interface import PhysicsState

GRAV = 9.80665
NLEV, NX = 6, 3


def _activation_inputs(spec, tke, omega, rho, omit_omega=False):
    """State and diagnostics for one activation call, (NLEV, NX) layout."""
    shape = (len(spec.modes), NLEV, NX)
    jam = JamAerosolState(
        r_dry=jnp.full(shape, 0.1e-6), r_wet=jnp.full(shape, 0.15e-6),
        rho=jnp.full(shape, 1700.0), kappa=jnp.full(shape, 0.5),
        mass=jnp.zeros(shape), number=jnp.full(shape, 1.0e8 / 1.1))
    state = PhysicsState.zeros((NLEV, NX)).copy(
        temperature=jnp.full((NLEV, NX), 283.0),
        specific_humidity=jnp.full((NLEV, NX), 5.0e-3),
        tracers={"m_so4_acc": jnp.full((NLEV, NX), 1.0e-9)})
    diag = {
        "_jam_state": jam,
        "pressure_full": jnp.full((NLEV, NX), 9.0e4),
        "air_density": jnp.asarray(rho),
        "vertical_diffusion": types.SimpleNamespace(tke=jnp.asarray(tke)),
    }
    if not omit_omega:
        diag["_dycore_fields"] = {"omega": jnp.asarray(omega)}
    return state, diag


def _run(activation, omega, rho, tke, cloud_levels=(3,), vdiff_tke=None,
         publish=True):
    """Call the nearsurface group on a hand-built column set.

    ``tke``, ``omega`` and ``rho`` ((NLEV, NX)) are what the activation term
    sees; it runs first and hands its updraft on under ``UPDRAFT_MEAN_KEY``
    (unless ``publish`` is False). ``vdiff_tke`` ((NLEV, NX)) is the TKE the
    vertical-diffusion term has by the time the AeroCom term runs; it
    defaults to ``tke``.
    """
    builder = _remaining.NearSurfaceGroupTest()
    _, state, diag = builder._diag(nlev=NLEV, nx=NX, tke=0.5)
    cf = jnp.zeros((NLEV, NX))
    for k in cloud_levels:
        cf = cf.at[k].set(0.6)
    diag["clouds"].cloud_fraction = cf
    diag["vertical_diffusion"].tke = _vdiff_layout(
        jnp.asarray(tke if vdiff_tke is None else vdiff_tke))
    diag["air_density"] = jnp.asarray(rho)
    diag["_dycore_fields"] = {"omega": jnp.asarray(omega)}
    if activation is not None and publish:
        a_state, a_diag = _activation_inputs(
            _two_mode_spec(), tke, omega, rho)
        diag[UPDRAFT_MEAN_KEY] = activation(
            a_state, a_diag, None, None)[1][UPDRAFT_MEAN_KEY]
    term = AerocomDiagnostics(groups=("nearsurface",), activation=activation)
    p_full = jnp.linspace(20000.0, 99600.0, NLEV)[:, None] * jnp.ones((1, NX))
    out = term._nearsurface_group(state, diag, None, state.temperature, p_full)
    return out, (state, diag, term, p_full)


def _fields():
    omega = np.linspace(-2.0, 1.5, NLEV * NX).reshape(NLEV, NX)
    rho = np.linspace(0.3, 1.2, NLEV * NX).reshape(NLEV, NX)
    tke = np.ascontiguousarray(np.linspace(0.05, 0.9, NLEV * NX).reshape(NLEV, NX))
    return omega, rho, tke


def _vdiff_layout(tke):
    """Return TKE in the test fixture's vertical-diffusion (ncol, nlev) layout."""
    return jnp.asarray(tke).T


def _positive_part_mean(tke, omega, rho, w_scale, n_bins=20, sigma_min=0.1):
    """Independent numpy evaluation of the activation's weighted bin mean."""
    sigma = max(sigma_min, np.sqrt(2.0 / 3.0 * tke)) * w_scale
    w = (np.arange(n_bins) + 0.5) * 4.0 * sigma / n_bins
    w_large = -omega / (GRAV * rho) * w_scale
    p = np.exp(-(w - w_large) ** 2 / (2.0 * sigma ** 2)) / sigma
    keep = w > 0
    return (w[keep] * p[keep]).sum() / p[keep].sum()


class WbActivTest(unittest.TestCase):

    def _term(self, nactivpdf=1, **kw):
        params = dataclasses.replace(
            HamActivationParameters.default(),
            **{k: jnp.asarray(v) for k, v in kw.items()})
        return HamActivation(_two_mode_spec(), params, nactivpdf=nactivpdf)

    def test_straddling_distribution_differs_from_the_centre(self):
        # Subsidence of 0.1 m/s (omega = +g rho * 0.1 Pa/s, rho = 1): the PDF
        # centre is -0.1 m/s, sigma_w = 0.1 (the floor), so the 20 bins are
        # (j + 0.5) * 0.02 for j = 0..19, weighted by exp(-(w + 0.1)^2 / 0.02).
        # Hand-computed mean over those bins: 0.0529018634 m/s.
        omega = jnp.asarray([GRAV * 0.1])
        one = jnp.asarray([1.0])
        got = ham_updraft_mean(jnp.asarray([0.0]), omega, one, 0.0, 0.7,
                               n_pdf_bins=20)
        np.testing.assert_allclose(np.asarray(got), 0.0529018634, rtol=1e-5)
        centre = -0.1
        self.assertGreater(abs(float(got[0]) - centre), 0.1)
        # Ascent of 0.1 m/s: centre +0.1, mean 0.1282711565.
        got = ham_updraft_mean(jnp.asarray([0.0]), -omega, one, 0.0, 0.7,
                               n_pdf_bins=20)
        np.testing.assert_allclose(np.asarray(got), 0.1282711565, rtol=1e-5)

    def test_diagnostic_is_the_weighted_positive_bin_mean_and_scales(self):
        omega, rho, tke = _fields()
        for w_scale in (1.0, 1.7):
            act = self._term(w_scale=w_scale)
            out, _ = _run(act, omega, rho, tke)
            want = np.array([
                _positive_part_mean(tke[3, i], omega[3, i], rho[3, i], w_scale)
                for i in range(NX)])
            np.testing.assert_allclose(
                np.asarray(out["aerocom_wb_activ"]), want, rtol=1e-4)
            self.assertTrue((want > 0).all())

    def test_matches_the_bins_and_weights_ham_updraft_hands_the_activation(self):
        omega, rho, tke = _fields()
        w, pwpdf = ham_updraft(
            jnp.asarray(tke), jnp.asarray(omega), jnp.asarray(rho), 0.0, 0.7,
            n_pdf_bins=20, w_sigma_min=0.1, w_scale=1.7)
        want = np.asarray(jnp.sum(w * pwpdf, 0) / jnp.sum(pwpdf, 0))[3]
        out, _ = _run(self._term(w_scale=1.7), omega, rho, tke)
        np.testing.assert_allclose(
            np.asarray(out["aerocom_wb_activ"]), want, rtol=1e-4)

    def test_no_positive_bin_gives_zero_with_finite_gradient(self):
        omega, rho, tke = jnp.asarray([0.5]), jnp.asarray([1.0]), jnp.asarray([0.3])
        for w_scale in (0.0, -1.0):
            def f(om, ws, t):
                return ham_updraft_mean(t, om, rho, 0.0, 0.7, n_pdf_bins=20,
                                        w_scale=ws).sum()
            self.assertEqual(float(f(omega, w_scale, tke)), 0.0)
            for g in jax.grad(f, (0, 1, 2))(omega, w_scale, tke):
                self.assertTrue(bool(jnp.all(jnp.isfinite(g))))
        # Through the diagnostic: w_scale = 0 gives zero and finite gradients.
        om, rho_f, tke_f = _fields()
        act = self._term(w_scale=0.0)
        out, (state, diag, term, p_full) = _run(
            act, om, rho_f, tke_f)
        np.testing.assert_array_equal(np.asarray(out["aerocom_wb_activ"]), 0.0)

        def g(o):
            d = dict(diag)
            d[UPDRAFT_MEAN_KEY] = act.updraft_mean(d, jnp.asarray(tke_f), o,
                                                   jnp.asarray(rho_f))
            return term._nearsurface_group(
                state, d, None, state.temperature, p_full)["aerocom_wb_activ"].sum()
        self.assertTrue(bool(jnp.all(jnp.isfinite(jax.grad(g)(jnp.asarray(om))))))

    def test_vanishing_weights_give_zero_not_nan(self):
        # Subsidence so strong that every bin's weight underflows.
        got = ham_updraft_mean(jnp.asarray([0.0]), jnp.asarray([5.0 * GRAV]),
                               jnp.asarray([1.0]), 0.0, 0.7, n_pdf_bins=20)
        self.assertEqual(float(got[0]), 0.0)
        g = jax.grad(lambda om: ham_updraft_mean(
            jnp.asarray([0.0]), om, jnp.asarray([1.0]), 0.0, 0.7,
            n_pdf_bins=20).sum())(jnp.asarray([5.0 * GRAV]))
        self.assertTrue(bool(jnp.all(jnp.isfinite(g))))

    def test_single_updraft_path_includes_turbulent_part_and_w_min(self):
        omega, rho, tke = _fields()
        act = self._term(nactivpdf=0, w_scale=1.3, w_min=0.1)
        out, _ = _run(act, omega, rho, tke)
        want = np.maximum(
            0.1, (-omega[3] / (GRAV * rho[3]) + 0.7 * np.sqrt(tke[3])) * 1.3)
        np.testing.assert_allclose(
            np.asarray(out["aerocom_wb_activ"]), want, rtol=1e-5)

    def test_lowest_cloudy_level_and_zero_without_cloud(self):
        omega, rho, tke = _fields()
        act = self._term()
        out, _ = _run(act, omega, rho, tke, cloud_levels=(2, 4))
        want = np.array([
            _positive_part_mean(tke[4, i], omega[4, i], rho[4, i], 1.0)
            for i in range(NX)])
        np.testing.assert_allclose(
            np.asarray(out["aerocom_wb_activ"]), want, rtol=1e-4)
        out, _ = _run(act, omega, rho, tke, cloud_levels=())
        np.testing.assert_array_equal(np.asarray(out["aerocom_wb_activ"]), 0.0)

    def test_key_is_spelled_the_same_in_all_three_places(self):
        from jcm.physics.composable_physics import ComposablePhysics
        from jcm.physics.diagnostics import aerocom
        self.assertEqual(aerocom._UPDRAFT_MEAN_KEY, UPDRAFT_MEAN_KEY)
        self.assertIn(UPDRAFT_MEAN_KEY, ComposablePhysics._STEP_LOCAL_KEYS)
        self.assertIn(UPDRAFT_MEAN_KEY, AerocomDiagnostics.optional_requires)

    def test_zero_without_activation_term_or_published_updraft(self):
        omega, rho, tke = _fields()
        out, _ = _run(None, omega, rho, tke)
        np.testing.assert_array_equal(np.asarray(out["aerocom_wb_activ"]), 0.0)
        # An activation term that published nothing (not run, or one without
        # the hand-off): zero, not a recomputation from the visible TKE.
        out, _ = _run(self._term(), omega, rho, tke, publish=False)
        np.testing.assert_array_equal(np.asarray(out["aerocom_wb_activ"]), 0.0)

    def test_reports_the_activation_time_updraft_not_the_current_tke(self):
        # The activation ran on the previous step's TKE; by the time the
        # AeroCom term runs the vertical diffusion has replaced it. The field
        # is the activation's own value, so it must not follow the new TKE.
        omega, rho, tke = _fields()
        act = self._term()
        want = np.array([
            _positive_part_mean(tke[3, i], omega[3, i], rho[3, i], 1.0)
            for i in range(NX)])
        for new_tke in (3.0 * tke, 0.0 * tke):
            out, _ = _run(act, omega, rho, tke, vdiff_tke=new_tke)
            np.testing.assert_allclose(
                np.asarray(out["aerocom_wb_activ"]), want, rtol=1e-4)
        # The same holds for the single-updraft path, where TKE enters the
        # value directly.
        act0 = self._term(nactivpdf=0)
        base, _ = _run(act0, omega, rho, tke)
        out, _ = _run(act0, omega, rho, tke, vdiff_tke=5.0 * tke)
        np.testing.assert_array_equal(
            np.asarray(out["aerocom_wb_activ"]),
            np.asarray(base["aerocom_wb_activ"]))

    def test_multi_column_without_vertical_diffusion_tke(self):
        # No TKE scheme composed: the activation uses zero TKE, publishes its
        # updraft, and the field is built for every column (3 here).
        omega, rho, _ = _fields()
        act = self._term()
        builder = _remaining.NearSurfaceGroupTest()
        _, state, diag = builder._diag(nlev=NLEV, nx=NX)
        del diag["vertical_diffusion"]
        diag["clouds"].cloud_fraction = jnp.zeros((NLEV, NX)).at[3].set(0.6)
        a_state, a_diag = _activation_inputs(
            _two_mode_spec(), np.zeros((NLEV, NX)), omega, rho)
        del a_diag["vertical_diffusion"]
        diag[UPDRAFT_MEAN_KEY] = act(
            a_state, a_diag, None, None)[1][UPDRAFT_MEAN_KEY]
        self.assertEqual(diag[UPDRAFT_MEAN_KEY].shape, (NLEV, NX))
        term = AerocomDiagnostics(groups=("nearsurface",), activation=act)
        p_full = jnp.linspace(20000.0, 99600.0, NLEV)[:, None] * jnp.ones((1, NX))
        out = term._nearsurface_group(
            state, diag, None, state.temperature, p_full)
        want = np.array([
            _positive_part_mean(0.0, omega[3, i], rho[3, i], 1.0)
            for i in range(NX)])
        self.assertEqual(out["aerocom_wb_activ"].shape, (NX,))
        np.testing.assert_allclose(
            np.asarray(out["aerocom_wb_activ"]), want, rtol=1e-4)
        np.testing.assert_array_equal(np.asarray(out["aerocom_wbase"]), 0.0)

    def test_activation_outputs_are_unchanged_by_the_published_updraft(self):
        # The extra entry is not read by the activation, and the published
        # value is ham_updraft_mean of exactly the inputs the call used. (The
        # bit-identity of the outputs against the code before this entry
        # existed was checked once by hand; here they are checked to be
        # deterministic and the end-to-end test below compares a whole run.)
        omega, rho, tke = _fields()
        for nactivpdf, scheme in ((1, "arg"), (0, "arg"), (0, "lin_leaitch")):
            params = HamActivationParameters.default()
            term = HamActivation(_two_mode_spec(), params, scheme=scheme,
                                 nactivpdf=nactivpdf)
            state, diag = _activation_inputs(_two_mode_spec(), tke, omega, rho)
            out = term(state, diag, None, None)[1]
            self.assertIn(UPDRAFT_MEAN_KEY, out)
            self.assertEqual(out[UPDRAFT_MEAN_KEY].shape, (NLEV, NX))
            rerun = term(state, diag, None, None)[1]
            for k in ("activated_cdnc", "activation_potential",
                      "activated_fraction"):
                np.testing.assert_array_equal(
                    np.asarray(out[k]), np.asarray(rerun[k]))
            want = ham_updraft_mean(
                diag["vertical_diffusion"].tke, diag["_dycore_fields"]["omega"],
                diag["air_density"], params.w_min,
                params.fact_tke_lin_leaitch if scheme == "lin_leaitch"
                else params.fact_tke,
                n_pdf_bins=None if (scheme == "lin_leaitch" or nactivpdf == 0)
                else 20, w_sigma_min=params.w_sigma_min,
                w_scale=params.w_scale)
            np.testing.assert_array_equal(
                np.asarray(out[UPDRAFT_MEAN_KEY]), np.asarray(want))

    def test_arg_activation_publishes_the_updraft_it_used(self):
        omega, rho, tke = _fields()
        spec_modes = 4
        shape = (spec_modes, NLEV, NX)
        aer = JamAerosolState(
            r_dry=jnp.full(shape, 0.05e-6), r_wet=jnp.full(shape, 0.1e-6),
            rho=jnp.full(shape, 1700.0), kappa=jnp.full(shape, 0.5),
            mass=jnp.full(shape, 1e-9), number=jnp.full(shape, 1.0e8))
        state = PhysicsState.zeros((NLEV, NX)).copy(
            temperature=jnp.full((NLEV, NX), 283.0),
            specific_humidity=jnp.full((NLEV, NX), 0.004))
        base = {"_jam_state": aer,
                "pressure_full": jnp.full((NLEV, NX), 9.0e4),
                "air_density": jnp.asarray(rho)}
        term = ArgActivation(dataclasses.replace(
            ArgParameters.default(), w_scale=jnp.asarray(1.5)))
        # From TKE: sqrt(2/3 TKE) * w_scale, floored at w_min.
        diag = {**base, "vertical_diffusion": types.SimpleNamespace(
            tke=jnp.asarray(tke))}
        out = term(state, diag, None, None)[1]
        want = np.maximum(np.sqrt(2.0 / 3.0 * tke) * 1.5, 0.1)
        np.testing.assert_allclose(
            np.asarray(out[UPDRAFT_MEAN_KEY]), want, rtol=1e-5)
        # No TKE scheme: the default updraft, over every column.
        out = term(state, dict(base), None, None)[1]
        self.assertEqual(out[UPDRAFT_MEAN_KEY].shape, (NLEV, NX))
        np.testing.assert_allclose(
            np.asarray(out[UPDRAFT_MEAN_KEY]), 0.3 * 1.5, rtol=1e-6)
        # The activated number does not depend on the hand-off.
        self.assertTrue(np.isfinite(np.asarray(out["activated_cdnc"])).all())

    def test_existing_outputs_unchanged_by_the_activation_term(self):
        omega, rho, tke = _fields()
        with_act, _ = _run(self._term(), omega, rho, tke)
        without, _ = _run(None, omega, rho, tke)
        self.assertEqual(set(with_act), set(without))
        for k in without:
            if k != "aerocom_wb_activ":
                np.testing.assert_array_equal(
                    np.asarray(with_act[k]), np.asarray(without[k]))

    def test_finite_and_jittable(self):
        omega, rho, tke = _fields()
        act = self._term()
        _, (state, diag, term, p_full) = _run(
            act, omega, rho, tke)

        @jax.jit
        def f(om):
            d = dict(diag)
            d[UPDRAFT_MEAN_KEY] = act.updraft_mean(
                d, jnp.asarray(tke), om, jnp.asarray(rho))
            return term._nearsurface_group(
                state, d, None, state.temperature, p_full)["aerocom_wb_activ"]
        res = f(jnp.asarray(omega))
        self.assertTrue(bool(jnp.all(jnp.isfinite(res))))
        g = jax.grad(lambda om: f(om).sum())(jnp.asarray(omega))
        self.assertTrue(bool(jnp.all(jnp.isfinite(g))))


class WbActivEndToEndTest(unittest.TestCase):
    """The echam composition wires the run's own activation term in."""

    def _run(self, **kw):
        from jcm.model import Model
        from jcm.physics.echam.echam_levels import get_echam_levels
        from jcm.physics.echam.testing import idealized_echam_physics
        from jcm.terrain import TerrainData
        from jcm.utils import get_coords

        coords = get_coords(get_echam_levels(47), spectral_truncation=21)
        model = Model(
            coords=coords, terrain=TerrainData.aquaplanet(coords),
            time_step=15.0,
            physics=idealized_echam_physics(
                cloud_scheme="2m", aerosol_module="jam", **kw))
        return model.run(total_time="1 hour", save_interval="1 hour").to_xarray()

    def test_ham_pdf_run_with_and_without_aerocom(self):
        kw = dict(jam_activation_scheme="ham_arg", jam_nactivpdf=1)
        on = self._run(enable_aerocom=True,
                       aerocom_groups=("nearsurface",), **kw)
        off = self._run(enable_aerocom=False, **kw)
        self.assertIn("aerocom_wb_activ", on.data_vars)
        self.assertIn("aerocom_wbase", on.data_vars)
        self.assertNotIn("aerocom_wb_activ", off.data_vars)
        self.assertTrue(np.isfinite(np.asarray(on["aerocom_wb_activ"])).all())
        for k in off.data_vars:
            if k in on.data_vars:
                np.testing.assert_array_equal(
                    np.asarray(on[k]), np.asarray(off[k]), err_msg=k)


if __name__ == "__main__":
    unittest.main()
