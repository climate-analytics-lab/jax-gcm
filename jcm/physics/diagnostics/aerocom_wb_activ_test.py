"""``aerocom_wb_activ``: the mean updraft over the bins the activation integrates."""
import dataclasses
import unittest

import jax
import jax.numpy as jnp
import numpy as np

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

GRAV = 9.80665
NLEV, NX = 6, 3


def _run(activation, omega, rho, tke, cloud_levels=(3,), omit_omega=False):
    """Call the nearsurface group on a hand-built column set."""
    builder = _remaining.NearSurfaceGroupTest()
    _, state, diag = builder._diag(nlev=NLEV, nx=NX, tke=0.5)
    cf = jnp.zeros((NLEV, NX))
    for k in cloud_levels:
        cf = cf.at[k].set(0.6)
    diag["clouds"].cloud_fraction = cf
    diag["vertical_diffusion"].tke = jnp.asarray(tke)
    diag["air_density"] = jnp.asarray(rho)
    if not omit_omega:
        diag["_dycore_fields"] = {"omega": jnp.asarray(omega)}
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
    """Return TKE in the vertical-diffusion term's (ncol, nlev) layout."""
    return tke.T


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
            out, _ = _run(act, omega, rho, _vdiff_layout(tke))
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
        out, _ = _run(self._term(w_scale=1.7), omega, rho, _vdiff_layout(tke))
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
            act, om, rho_f, _vdiff_layout(tke_f))
        np.testing.assert_array_equal(np.asarray(out["aerocom_wb_activ"]), 0.0)

        def g(o):
            d = dict(diag)
            d["_dycore_fields"] = {"omega": o}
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
        out, _ = _run(act, omega, rho, _vdiff_layout(tke))
        want = np.maximum(
            0.1, (-omega[3] / (GRAV * rho[3]) + 0.7 * np.sqrt(tke[3])) * 1.3)
        np.testing.assert_allclose(
            np.asarray(out["aerocom_wb_activ"]), want, rtol=1e-5)

    def test_lowest_cloudy_level_and_zero_without_cloud(self):
        omega, rho, tke = _fields()
        act = self._term()
        out, _ = _run(act, omega, rho, _vdiff_layout(tke), cloud_levels=(2, 4))
        want = np.array([
            _positive_part_mean(tke[4, i], omega[4, i], rho[4, i], 1.0)
            for i in range(NX)])
        np.testing.assert_allclose(
            np.asarray(out["aerocom_wb_activ"]), want, rtol=1e-4)
        out, _ = _run(act, omega, rho, _vdiff_layout(tke), cloud_levels=())
        np.testing.assert_array_equal(np.asarray(out["aerocom_wb_activ"]), 0.0)

    def test_zero_without_activation_term_or_omega(self):
        omega, rho, tke = _fields()
        out, _ = _run(None, omega, rho, _vdiff_layout(tke))
        np.testing.assert_array_equal(np.asarray(out["aerocom_wb_activ"]), 0.0)
        out, _ = _run(self._term(), omega, rho, _vdiff_layout(tke),
                      omit_omega=True)
        np.testing.assert_array_equal(np.asarray(out["aerocom_wb_activ"]), 0.0)

    def test_existing_outputs_unchanged_by_the_activation_term(self):
        omega, rho, tke = _fields()
        with_act, _ = _run(self._term(), omega, rho, _vdiff_layout(tke))
        without, _ = _run(None, omega, rho, _vdiff_layout(tke))
        self.assertEqual(set(with_act), set(without))
        for k in without:
            if k != "aerocom_wb_activ":
                np.testing.assert_array_equal(
                    np.asarray(with_act[k]), np.asarray(without[k]))

    def test_finite_and_jittable(self):
        omega, rho, tke = _fields()
        act = self._term()
        _, (state, diag, term, p_full) = _run(
            act, omega, rho, _vdiff_layout(tke))

        @jax.jit
        def f(om):
            d = dict(diag)
            d["_dycore_fields"] = {"omega": om}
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
