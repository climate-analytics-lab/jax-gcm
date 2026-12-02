"""``activ_aero`` and ``activ_cwturb``: the two AeroCom MMPPE activation scales.

``aero_scale`` multiplies the activated number the activation term publishes,
once. ``w_scale`` multiplies the vertical velocity it activates with: for ARG
the same as scaling ``tke_factor`` by its square, for HAM's updraft PDF the
whole distribution (centre and width). Both default to 1 and then change
nothing.
"""
import dataclasses
import types
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.aerosol.jam import MAM4_SPEC
from jcm.physics.aerosol.jam.activation.arg_term import ArgActivation, ArgParameters
from jcm.physics.aerosol.jam.activation.ham_activation import W_SIGMA_MIN, ham_updraft
from jcm.physics.aerosol.jam.activation.ham_activation_term import (
    HamActivation,
    HamActivationParameters,
)
from jcm.physics.aerosol.jam.activation.ham_activation_test import _two_mode_spec
from jcm.physics.aerosol.jam.jam_state import JamAerosolState
from jcm.physics_interface import PhysicsState

NLEV, NCOLS = 3, 2


def _ham_inputs(tke=0.3, omega=-5.0):
    spec = _two_mode_spec()
    shape = (len(spec.modes), NLEV, NCOLS)
    jam = JamAerosolState(
        r_dry=jnp.full(shape, 0.1e-6), r_wet=jnp.full(shape, 0.15e-6),
        rho=jnp.full(shape, 1700.0), kappa=jnp.full(shape, 0.5),
        mass=jnp.zeros(shape), number=jnp.full(shape, 1.0e8 / 1.1))
    state = PhysicsState.zeros((NLEV, NCOLS)).copy(
        temperature=jnp.full((NLEV, NCOLS), 283.0),
        specific_humidity=jnp.full((NLEV, NCOLS), 5.0e-3),
        tracers={"m_so4_acc": jnp.full((NLEV, NCOLS), 1.0e-9)})
    diag = {
        "_jam_state": jam,
        "pressure_full": jnp.full((NLEV, NCOLS), 9.0e4),
        "air_density": jnp.full((NLEV, NCOLS), 1.1),
        "_dycore_fields": {"omega": jnp.full((NLEV, NCOLS), omega)},
        "vertical_diffusion": types.SimpleNamespace(
            tke=jnp.full((NLEV, NCOLS), tke)),
    }
    return spec, state, diag


def _ham_run(nactivpdf, scheme="arg", tke=0.3, omega=-5.0, **param_changes):
    spec, state, diag = _ham_inputs(tke, omega)
    params = dataclasses.replace(
        HamActivationParameters.default(),
        **{k: jnp.asarray(v) for k, v in param_changes.items()})
    term = HamActivation(spec, params, scheme=scheme, nactivpdf=nactivpdf)
    return term(state, diag, None, None)[1]


def _arg_run(**param_changes):
    from jcm.physics.aerosol.jam.jam_state import JamAerosolState as S
    n_modes = MAM4_SPEC.n_modes()
    shape = (n_modes, NLEV, NCOLS)
    aer = S(r_dry=jnp.full(shape, 0.05e-6), r_wet=jnp.full(shape, 0.1e-6),
            rho=jnp.full(shape, 1700.0), kappa=jnp.full(shape, 0.5),
            mass=jnp.full(shape, 1e-9), number=jnp.full(shape, 1.0e8))
    state = PhysicsState.zeros((NLEV, NCOLS)).copy(
        temperature=jnp.full((NLEV, NCOLS), 283.0),
        specific_humidity=jnp.full((NLEV, NCOLS), 0.004))
    diag = {"_jam_state": aer,
            "pressure_full": jnp.full((NLEV, NCOLS), 9.0e4),
            "air_density": jnp.full((NLEV, NCOLS), 1.1),
            "vertical_diffusion": types.SimpleNamespace(
                tke=jnp.full((NLEV, NCOLS), 0.3))}
    params = dataclasses.replace(
        ArgParameters.default(),
        **{k: jnp.asarray(v) for k, v in param_changes.items()})
    return ArgActivation(params)(state, diag, None, None)[1]


class ArgScalesTest(unittest.TestCase):
    def test_defaults_are_one(self):
        p = ArgParameters.default()
        self.assertEqual(float(p.w_scale), 1.0)
        self.assertEqual(float(p.aero_scale), 1.0)

    def test_aero_scale_multiplies_activated_number_once(self):
        base = _arg_run()
        for f in (0.75, 1.25):
            out = _arg_run(aero_scale=f)
            np.testing.assert_allclose(out["activated_cdnc"],
                                       f * base["activated_cdnc"], rtol=1e-6)
            # The alias is the same array, not scaled a second time.
            np.testing.assert_array_equal(out["activation_potential"],
                                          out["activated_cdnc"])
            np.testing.assert_allclose(out["activated_fraction"],
                                       f * base["activated_fraction"], rtol=1e-6)
            # The per-mode fractions the scavenging reads are untouched.
            np.testing.assert_array_equal(out["_jam_activation"].number_frac,
                                          base["_jam_activation"].number_frac)

    def test_w_scale_is_tke_factor_times_f_squared(self):
        f = 0.6
        by_w = _arg_run(w_scale=f)
        by_tke = _arg_run(tke_factor=(2.0 / 3.0) * f * f)
        np.testing.assert_allclose(by_w["activated_cdnc"],
                                   by_tke["activated_cdnc"], rtol=1e-5)

    def test_w_scale_sign(self):
        base = _arg_run()["activated_cdnc"]
        self.assertTrue(bool(jnp.all(_arg_run(w_scale=0.6)["activated_cdnc"] < base)))
        self.assertTrue(bool(jnp.all(_arg_run(w_scale=1.6)["activated_cdnc"] > base)))


class HamScalesTest(unittest.TestCase):
    def test_defaults_are_one(self):
        p = HamActivationParameters.default()
        self.assertEqual(float(p.w_scale), 1.0)
        self.assertEqual(float(p.aero_scale), 1.0)

    def test_ham_updraft_default_scale_is_identity(self):
        args = (jnp.asarray([0.0, 0.3]), jnp.asarray([5.0, -5.0]),
                jnp.asarray([1.1, 1.1]), 0.0, 0.7)
        for bins in (None, 20):
            w0, p0 = ham_updraft(*args, n_pdf_bins=bins)
            w1, p1 = ham_updraft(*args, n_pdf_bins=bins, w_scale=1.0)
            np.testing.assert_array_equal(w0, w1)
            np.testing.assert_array_equal(p0, p1)

    def test_aero_scale_multiplies_activated_number_once(self):
        for nactivpdf, scheme in ((1, "arg"), (0, "arg"), (0, "lin_leaitch")):
            base = _ham_run(nactivpdf, scheme)
            out = _ham_run(nactivpdf, scheme, aero_scale=1.25)
            np.testing.assert_allclose(out["activated_cdnc"],
                                       1.25 * base["activated_cdnc"], rtol=1e-6)
            np.testing.assert_array_equal(out["activation_potential"],
                                          out["activated_cdnc"])
            np.testing.assert_allclose(out["activated_fraction"],
                                       1.25 * base["activated_fraction"],
                                       rtol=1e-6)
            np.testing.assert_array_equal(out["_jam_activation"].number_frac,
                                          base["_jam_activation"].number_frac)

    def test_w_scale_scales_the_whole_pdf_centre_and_width(self):
        """The PDF of ``f*w``: centre ``f*w_large``, width ``f*sigma_w`` with
        its floor, so it equals running with omega and sqrt(TKE) scaled by f
        and the floor by f.
        """
        f = 0.5
        by_scale = _ham_run(1, w_scale=f)
        by_inputs = _ham_run(1, tke=0.3 * f * f, omega=-5.0 * f,
                             w_sigma_min=W_SIGMA_MIN * f)
        np.testing.assert_allclose(by_scale["activated_cdnc"],
                                   by_inputs["activated_cdnc"], rtol=1e-5)

    def test_w_scale_single_updraft_scales_large_scale_and_turbulent_parts(self):
        f = 1.4
        by_scale = _ham_run(0, w_scale=f)
        by_inputs = _ham_run(0, tke=0.3 * f * f, omega=-5.0 * f)
        np.testing.assert_allclose(by_scale["activated_cdnc"],
                                   by_inputs["activated_cdnc"], rtol=1e-5)

    def test_w_scale_sign(self):
        for nactivpdf in (0, 1):
            base = _ham_run(nactivpdf)["activated_cdnc"]
            lo = _ham_run(nactivpdf, w_scale=0.3)["activated_cdnc"]
            hi = _ham_run(nactivpdf, w_scale=3.0)["activated_cdnc"]
            self.assertTrue(bool(jnp.all(lo < base)), nactivpdf)
            self.assertTrue(bool(jnp.all(hi > base)), nactivpdf)

    def test_gradient_wrt_scales_is_finite(self):
        spec, state, diag = _ham_inputs()

        def total(w_scale, aero_scale):
            params = dataclasses.replace(
                HamActivationParameters.default(), w_scale=w_scale,
                aero_scale=aero_scale)
            term = HamActivation(spec, params, scheme="arg", nactivpdf=1)
            return jnp.sum(term(state, diag, None, None)[1]["activated_cdnc"])

        g = jax.grad(total, argnums=(0, 1))(jnp.asarray(1.0), jnp.asarray(1.0))
        self.assertTrue(all(np.isfinite(float(x)) for x in g))


def _freezing_after_activation(activation, aero_scale):
    """Return ``(diagnostics, freezing inputs)`` for a MAM4 cell activated by
    ``activation`` ("arg", "ham_arg" or "lin_leaitch") at ``aero_scale``.
    """
    from jcm.physics.aerosol.jam.ice_nucleation.ice_nucleation_test import (
        _term_inputs,
    )
    from jcm.physics.aerosol.jam.ice_nucleation.ice_term import IceNucleation
    state, diag = _term_inputs()
    shape = state.temperature.shape
    n_modes = MAM4_SPEC.n_modes()
    mshape = (n_modes,) + shape
    aer = diag["_jam_state"].copy(
        r_dry=jnp.full(mshape, 0.05e-6), r_wet=jnp.full(mshape, 0.1e-6),
        rho=jnp.full(mshape, 1700.0), kappa=jnp.full(mshape, 0.5),
        number=jnp.full(mshape, 1.0e8))
    state = state.copy(specific_humidity=jnp.full(shape, 0.004),
                       temperature=jnp.full(shape, 283.0))
    diag = {**diag, "_jam_state": aer,
            "pressure_full": jnp.full(shape, 9.0e4),
            "_dycore_fields": {"omega": jnp.full(shape, -1.0)},
            "vertical_diffusion": types.SimpleNamespace(tke=jnp.full(shape, 0.3))}
    if activation == "arg":
        params = dataclasses.replace(ArgParameters.default(),
                                     aero_scale=jnp.asarray(aero_scale))
        term = ArgActivation(params)
    else:
        params = dataclasses.replace(HamActivationParameters.default(),
                                     aero_scale=jnp.asarray(aero_scale))
        term = HamActivation(MAM4_SPEC, params, scheme=(
            "lin_leaitch" if activation == "lin_leaitch" else "arg"), nactivpdf=0)
    _, diag = term(state, diag, None, None)
    _, out = IceNucleation()(state, diag, None, None)
    return diag, out["freezing_aerosol"]


class FreezingFractionsIndependentOfActivationScaleTest(unittest.TestCase):
    """The freezing fractions are class activated number over ``activated_cdnc``;
    ``aero_scale`` scales both, so it must not move them.
    """

    def test_fractions_do_not_depend_on_aero_scale(self):
        for activation in ("arg", "ham_arg", "lin_leaitch"):
            d1, f1 = _freezing_after_activation(activation, 1.0)
            d2, f2 = _freezing_after_activation(activation, 0.75)
            np.testing.assert_allclose(d2["activated_cdnc"],
                                       0.75 * d1["activated_cdnc"], rtol=1e-6)
            self.assertGreater(float(jnp.max(f1.dust_soluble)), 0.0, activation)
            for name in ("dust_soluble", "bc_soluble", "bc_insoluble",
                         "dust_insoluble_accumulation",
                         "dust_insoluble_coarse"):
                np.testing.assert_allclose(
                    getattr(f2, name), getattr(f1, name), rtol=1e-5,
                    err_msg=f"{activation}:{name}")

    def test_unit_scale_leaves_number_scale_at_one(self):
        for activation in ("arg", "ham_arg"):
            d, _ = _freezing_after_activation(activation, 1.0)
            self.assertEqual(float(d["_jam_activation"].number_scale), 1.0)


if __name__ == "__main__":
    unittest.main()
