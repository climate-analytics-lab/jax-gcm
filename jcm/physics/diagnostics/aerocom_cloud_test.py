"""Tests for the cloud_base / vertical_velocity fields of ``aerocom_cloud``.

Known-answer tests on constructed columns, plus one short end-to-end run of
the term inside the ECHAM stack.
"""
import unittest
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

import jcm.constants as c
from jcm.physics.diagnostics import aerocom_cloud as mm
from jcm.physics.diagnostics.aerocom import AerocomDiagnostics


def _columns(levels: dict[int, float], nlev=10, nx=1):
    """Build a TOA-first ``(nlev, nx)`` field, ``levels`` mapping index -> value."""
    arr = np.zeros((nlev, nx))
    for k, v in levels.items():
        arr[k] = v
    return jnp.asarray(arr)


class LiquidCloudLayersTest(unittest.TestCase):
    NLEV = 10

    def _z_half(self, nx=1):
        # Interfaces 0..NLEV from the top: 10 km at the top down to 0 at the
        # ground, 1 km per layer, so the interface under level k (k = 0 the
        # uppermost) sits at (NLEV - 1 - k) km.
        z = np.linspace(self.NLEV * 1000.0, 0.0, self.NLEV + 1)
        return jnp.asarray(z[:, None] * np.ones((1, nx)))

    def _call(self, cod, f, phase, z_half=True):
        return mm.liquid_cloud_layers(
            cod, f, phase, self._z_half(cod.shape[1]) if z_half else None)

    def test_two_separated_liquid_layers(self):
        cod = _columns({3: 2.0, 7: 1.0})
        f = _columns({3: 0.5, 7: 0.4})
        n, cbh = self._call(cod, f, jnp.ones_like(cod))
        self.assertEqual(float(n[0]), 2.0)
        # The lowest cloud is level 7; the interface under it is 2 km up.
        self.assertAlmostEqual(float(cbh[0]), 2000.0, places=3)

    def test_adjacent_levels_are_one_layer(self):
        cod = _columns({4: 1.0, 5: 1.0, 6: 1.0})
        f = _columns({4: 0.3, 5: 0.9, 6: 0.3})
        n, cbh = self._call(cod, f, jnp.ones_like(cod))
        self.assertEqual(float(n[0]), 1.0)
        self.assertAlmostEqual(float(cbh[0]), 3000.0, places=3)

    def test_clear_column_is_zero(self):
        z = jnp.zeros((self.NLEV, 1))
        n, cbh = self._call(z, z, z)
        self.assertEqual(float(n[0]), 0.0)
        self.assertEqual(float(cbh[0]), 0.0)

    def test_cloud_detection_uses_the_cloud_top_thresholds(self):
        """Below 0.3 optical depth or 0.001 cover a layer is not a cloud."""
        one = jnp.ones((self.NLEV, 1))
        for cod, f in ((0.29, 0.5), (1.0, 0.0009)):
            n, _ = self._call(_columns({5: cod}), _columns({5: f}), one)
            self.assertEqual(float(n[0]), 0.0, (cod, f))
        n, _ = self._call(_columns({5: 0.31}), _columns({5: 0.0011}), one)
        self.assertEqual(float(n[0]), 1.0)

    def test_phase_decides_whether_a_layer_is_liquid(self):
        cod = _columns({5: 2.0})
        f = _columns({5: 0.5})
        for phase, want in ((0.0, 0.0), (0.4, 0.0), (0.5, 0.0),
                            (0.6, 1.0), (1.0, 1.0)):
            n, _ = self._call(cod, f, _columns({5: phase}))
            self.assertEqual(float(n[0]), want, phase)

    def test_ice_layer_between_two_liquid_layers_separates_them(self):
        cod = _columns({2: 1.0, 3: 1.0, 4: 1.0})
        f = _columns({2: 0.5, 3: 0.5, 4: 0.5})
        phase = _columns({2: 1.0, 3: 0.0, 4: 1.0})
        n, cbh = self._call(cod, f, phase)
        self.assertEqual(float(n[0]), 2.0)
        self.assertAlmostEqual(float(cbh[0]), 5000.0, places=3)

    def test_cbh_is_above_the_ground_not_sea_level(self):
        """The ground is the lowest interface, so orography drops out."""
        cod = _columns({7: 1.0})
        f = _columns({7: 0.5})
        z_half = self._z_half() + 1500.0   # a column 1.5 km up
        _, cbh = mm.liquid_cloud_layers(cod, f, jnp.ones_like(cod), z_half)
        self.assertAlmostEqual(float(cbh[0]), 2000.0, places=3)

    def test_cbh_uses_the_given_ground_not_the_extrapolated_interface(self):
        """The bottom interface of ``z_half`` lies below the ground."""
        z_half = self._z_half() + 1500.0
        z_half = z_half.at[-1].add(-25.0)          # extrapolated, 25 m low
        z_ground = jnp.full((1,), 1500.0)
        cod = _columns({7: 1.0})
        f = _columns({7: 0.5})
        _, cbh = mm.liquid_cloud_layers(
            cod, f, jnp.ones_like(cod), z_half, z_ground)
        self.assertAlmostEqual(float(cbh[0]), 2000.0, places=3)
        # Fog on the ground: the base is the ground, not 25 m below it.
        cod = _columns({9: 1.0})
        f = _columns({9: 0.5})
        _, cbh = mm.liquid_cloud_layers(
            cod, f, jnp.ones_like(cod), z_half, z_ground)
        self.assertAlmostEqual(float(cbh[0]), 0.0, places=3)

    def test_columns_are_independent(self):
        cod = jnp.concatenate([_columns({3: 1.0, 7: 1.0}),
                               _columns({5: 1.0}), _columns({})], axis=1)
        f = jnp.where(cod > 0, 0.5, 0.0)
        n, cbh = self._call(cod, f, jnp.ones_like(cod))
        np.testing.assert_array_equal(np.asarray(n), [2.0, 1.0, 0.0])
        np.testing.assert_allclose(np.asarray(cbh), [2000.0, 4000.0, 0.0])

    def test_without_heights_the_count_is_still_returned(self):
        cod = _columns({3: 1.0, 7: 1.0})
        f = jnp.where(cod > 0, 0.5, 0.0)
        n, cbh = self._call(cod, f, jnp.ones_like(cod), z_half=False)
        self.assertEqual(float(n[0]), 2.0)
        self.assertEqual(float(cbh[0]), 0.0)

    def test_jit(self):
        cod = _columns({3: 1.0, 7: 1.0})
        f = jnp.where(cod > 0, 0.5, 0.0)
        n, cbh = jax.jit(mm.liquid_cloud_layers)(
            cod, f, jnp.ones_like(cod), self._z_half())
        self.assertEqual(float(n[0]), 2.0)


class Lts700And1000Test(unittest.TestCase):
    P = np.array([5e3, 2e4, 4e4, 6e4, 7.5e4, 8.5e4, 9.4e4, 10.1e4, 10.2e4])

    def _column(self, theta, p=None):
        p = self.P if p is None else p
        t = theta * (p / 1e5) ** c.akap
        return jnp.asarray(t[:, None]), jnp.asarray(p[:, None])

    def test_isentropic_column_is_neutral(self):
        t, p = self._column(np.full_like(self.P, 300.0))
        np.testing.assert_allclose(np.asarray(mm.lts_700_1000(t, p)), 0.0,
                                   atol=1e-3)

    def test_theta_linear_in_log_pressure_gives_the_exact_difference(self):
        """Theta = 290 + a ln(p/1e5): theta(700) - theta(1000) = a ln 0.7."""
        a = 12.0
        t, p = self._column(290.0 + a * np.log(self.P / 1e5))
        got = float(mm.lts_700_1000(t, p)[0])
        self.assertAlmostEqual(got, a * np.log(0.7), places=2)

    def test_surface_below_1000_hpa_uses_the_lowest_level(self):
        """No extrapolation below ground: theta(1000) is the lowest level's."""
        p = np.array([5e3, 2e4, 4e4, 6e4, 7.5e4, 8.5e4, 9.4e4, 9.8e4])
        theta = 290.0 + 12.0 * np.log(p / 1e5)
        t, pj = self._column(theta, p)
        got = float(mm.lts_700_1000(t, pj)[0])
        want = 290.0 + 12.0 * np.log(0.7) - theta[-1]
        self.assertAlmostEqual(got, want, places=2)

    def test_surface_above_1000_hpa_interpolates_to_1000(self):
        """The 1000 hPa value is in-column there, not the lowest level."""
        theta = 290.0 + 12.0 * np.log(self.P / 1e5)
        t, p = self._column(theta)
        low = float(mm.lts_700_1000(t, p)[0])
        # Distinct from the lowest-level (1020 hPa) difference.
        self.assertNotAlmostEqual(
            low, 290.0 + 12.0 * np.log(0.7) - theta[-1], places=1)


class PrecipitationSplitTest(unittest.TestCase):
    def test_four_components_sum_to_pr(self):
        """Prlr + prls + prcr + prcs = surface_exchange.precipitation."""
        from jcm.physics.surface.echam.surface_exchange_publisher import (
            surface_rain_and_snow)
        nx = 4
        clouds = SimpleNamespace(
            precip_rain=jnp.asarray([1e-5, 0.0, 3e-5, 2e-6]),
            precip_snow=jnp.asarray([0.0, 4e-6, 1e-6, 2e-6]))
        conv = SimpleNamespace(
            precip_conv=jnp.asarray([2e-5, 3e-5, 0.0, 5e-6]),
            precip_conv_snow=jnp.asarray([5e-6, 3e-5, 0.0, 0.0]))
        prcr, prcs = mm.convective_precipitation_split(conv, (nx,), jnp.float32)
        rain, snow = surface_rain_and_snow(clouds, conv, nx)
        pr = rain + snow
        total = clouds.precip_rain + clouds.precip_snow + prcr + prcs
        np.testing.assert_allclose(np.asarray(total), np.asarray(pr),
                                   rtol=1e-6)
        np.testing.assert_allclose(np.asarray(prcs),
                                   np.asarray(conv.precip_conv_snow))
        np.testing.assert_allclose(np.asarray(prcr),
                                   [1.5e-5, 0.0, 0.0, 5e-6], rtol=1e-6)

    def test_no_convection_term_gives_zeros(self):
        prcr, prcs = mm.convective_precipitation_split(None, (3,), jnp.float32)
        np.testing.assert_array_equal(np.asarray(prcr), np.zeros(3))
        np.testing.assert_array_equal(np.asarray(prcs), np.zeros(3))


class UpwardAirVelocityTest(unittest.TestCase):
    def test_ascent_is_positive(self):
        rho = jnp.asarray([1.0, 0.5])
        omega = jnp.asarray([-1.0, 0.25])   # Pa/s, negative = ascending
        wa = mm.upward_air_velocity(omega, rho)
        np.testing.assert_allclose(
            np.asarray(wa), [1.0 / c.grav, -0.25 / (0.5 * c.grav)], rtol=1e-6)

    def test_group_without_omega_is_zero_filled_at_full_shape(self):
        p = jnp.ones((5, 3))
        out = mm.vertical_velocity_group({}, p)
        self.assertEqual(out["aerocom_wa"].shape, p.shape)
        self.assertEqual(float(jnp.abs(out["aerocom_wa"]).max()), 0.0)

    def test_group_uses_the_dycore_omega(self):
        p = jnp.ones((5, 3))
        out = mm.vertical_velocity_group(
            {"_dycore_fields": {"omega": -jnp.ones((5, 3))},
             "air_density": jnp.ones((5, 3))}, p)
        np.testing.assert_allclose(np.asarray(out["aerocom_wa"]), 1.0 / c.grav,
                                   rtol=1e-6)


class ColumnIntegralTest(unittest.TestCase):
    def test_cdnum_is_the_mass_weighted_sum_of_qnc(self):
        """The column droplet number (the column droplet number ``cdnum``) is sum(qnc dp/g)."""
        nlev, nx = 6, 2
        term = AerocomDiagnostics(groups=("column",))
        p_half = jnp.linspace(0.0, 1e5, nlev + 1)[:, None] * jnp.ones((1, nx))
        qnc = jnp.asarray(np.random.default_rng(0).uniform(1e6, 1e8, (nlev, nx)))
        state = SimpleNamespace(
            specific_humidity=jnp.zeros((nlev, nx)), tracers={})
        out = term._column_group(state, {}, p_half, qnc, qnc)
        want = np.sum(np.asarray(qnc) * np.diff(np.asarray(p_half), axis=0)
                      / c.grav, axis=0)
        np.testing.assert_allclose(np.asarray(out["aerocom_cdnum"]), want,
                                   rtol=1e-6)


class GroupWiringTest(unittest.TestCase):
    def test_groups_are_known_and_off_by_default(self):
        AerocomDiagnostics(groups=("cloud_base", "vertical_velocity"))
        for preset in ("echam-jam-aerocom.yaml",):
            import pathlib
            import re
            text = (pathlib.Path(__file__).parents[2] / "config" / "physics"
                    / preset).read_text()
            m = re.search(r"^aerocom_groups:\s*\[(.*)\]", text, re.M)
            for g in ("cloud_base", "vertical_velocity"):
                self.assertNotIn(g, m.group(1))

    def test_every_new_key_is_declared_and_attributed(self):
        keys = {"aerocom_lts1000", "aerocom_n_liq_layer", "aerocom_cbh",
                "aerocom_prc_rain", "aerocom_prc_snow", "aerocom_wa"}
        self.assertTrue(keys <= set(AerocomDiagnostics.provides))
        self.assertTrue(keys <= set(AerocomDiagnostics.output_attrs))

    def test_runner_switches_omega_on_for_the_vertical_velocity_group(self):
        from omegaconf import OmegaConf

        from jcm.runners import _want_omega
        cfg = OmegaConf.create({"physics": {
            "enable_aerocom": True, "aerocom_groups": ["vertical_velocity"]}})
        self.assertTrue(_want_omega(cfg))
        cfg = OmegaConf.create({"physics": {
            "enable_aerocom": True, "aerocom_groups": ["cloud_base"]}})
        self.assertFalse(_want_omega(cfg))


class EndToEndTest(unittest.TestCase):
    """The groups inside a short run of the ECHAM stack."""

    CLOUD_BASE = ("aerocom_lts1000", "aerocom_n_liq_layer", "aerocom_cbh",
                  "aerocom_prc_rain", "aerocom_prc_snow")

    @staticmethod
    def _run(groups):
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
                cloud_scheme="2m", enable_aerocom=True, diagnose_omega=True,
                aerocom_groups=groups))
        return model.run(total_time="1 hour", save_interval="1 hour").to_xarray()

    def test_cloud_base_group_alone(self):
        """Every cloud_base field is produced, finite and bounded; nothing else."""
        ds = self._run(("cloud_base",))
        for key in self.CLOUD_BASE:
            self.assertIn(key, ds.data_vars)
            self.assertTrue(np.isfinite(np.asarray(ds[key])).all(), key)
        self.assertNotIn("aerocom_wa", ds.data_vars)
        self.assertNotIn("aerocom_cod", ds.data_vars)    # the cloud group
        self.assertEqual(ds["aerocom_lts1000"].attrs["units"], "K")
        n = np.asarray(ds["aerocom_n_liq_layer"])
        self.assertGreaterEqual(n.min(), 0.0)
        cbh = np.asarray(ds["aerocom_cbh"])
        self.assertGreaterEqual(cbh.min(), 0.0)
        self.assertTrue((cbh[n == 0] == 0.0).all())

    def test_vertical_velocity_group_alone(self):
        ds = self._run(("vertical_velocity",))
        wa = np.asarray(ds["aerocom_wa"])
        self.assertEqual(ds["aerocom_wa"].ndim, 4)
        self.assertTrue(np.isfinite(wa).all())
        self.assertGreater(np.abs(wa).max(), 0.0)
        for key in self.CLOUD_BASE:
            self.assertNotIn(key, ds.data_vars)


if __name__ == "__main__":
    unittest.main()


class LiquidFractionDerivativeTest(unittest.TestCase):
    """The liquid share of a near-empty cloud has a held derivative."""

    def test_finite_and_equal_to_the_plain_quotient(self):
        from jcm.physics.diagnostics.aerocom import _MIN_CONDENSATE

        def plain(qc, qi):
            total = qc + qi
            has = total > _MIN_CONDENSATE
            return jnp.where(has, qc / jnp.where(has, total, 1.0), 0.0)

        for v in (0.0, 1e-38, 1e-30, 1e-25, 1e-19, 1e-12, 1e-6):
            qc = jnp.full((4,), v, jnp.float32)
            qi = jnp.full((4,), 2 * v, jnp.float32)
            np.testing.assert_array_equal(
                np.asarray(jax.jit(mm.liquid_fraction)(qc, qi)),
                np.asarray(jax.jit(plain)(qc, qi)))
            ones = (jnp.ones_like(qc), jnp.ones_like(qi))
            _, tangent = jax.jit(
                lambda a, b: jax.jvp(mm.liquid_fraction, (a, b), ones))(qc, qi)
            out, vjp = jax.vjp(mm.liquid_fraction, qc, qi)
            cot = jax.jit(vjp)(jnp.ones_like(out))
            for leaf in (tangent, *cot):
                self.assertTrue(bool(jnp.isfinite(leaf).all()), v)
            if 3 * v <= 1e-12:  # total condensate at the hold
                self.assertEqual(float(jnp.abs(tangent).max()), 0.0, v)
        # Above the hold the derivative is the quotient's: d/dqc = qi/total^2.
        qc, qi = jnp.float32(1e-6), jnp.float32(3e-6)
        d = jax.grad(mm.liquid_fraction)(qc, qi)
        np.testing.assert_allclose(float(d), 3e-6 / (4e-6) ** 2, rtol=1e-4)
