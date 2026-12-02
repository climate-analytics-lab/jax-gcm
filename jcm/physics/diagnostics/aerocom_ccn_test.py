"""Tests for the CCN / size-binned aerosol number diagnostics (AeroCom)."""

import dataclasses
import unittest

import jax.numpy as jnp
import numpy as np

from jcm.physics.aerosol.jam import mass_name, number_name
from jcm.physics.aerosol.jam.jam_state import JamAerosolState
from jcm.physics.aerosol.jam.microphysics.m7_data import M7_SPEC
from jcm.physics.diagnostics.aerocom import (
    _CCN_OUTPUT_ATTRS,
    _CCN_PROVIDES,
    _SIZE_BINS_M,
    AerocomDiagnostics,
    _ccn_critical_diameter,
    _number_between,
    _sample_at_height_agl,
)

NLEV, NCOL = 4, 2
RHO = 1.2


def _one_mode_spec(short="acc"):
    """M7 accumulation-soluble mode alone (sulfate, activating)."""
    mode = next(m for m in M7_SPEC.modes if m.short == "as")
    return dataclasses.replace(M7_SPEC, modes=(mode,)), mode


def _setup(spec, number=3.0e8, r_dry=60e-9, mass_per_particle_kg=None, t=288.0):
    """Synthetic modal state: one entry per mode, identical on every cell."""
    n_m = len(spec.modes)
    shape = (n_m, NLEV, NCOL)
    num = jnp.full(shape, number)
    r = jnp.full(shape, r_dry)
    # Pure sulfate: mass per kg of air = N * 4/3 pi r^3 rho_so4 (density 1800).
    mass = number * (4.0 / 3.0) * np.pi * r_dry ** 3 * 1800.0
    jam = JamAerosolState(r_dry=r, r_wet=r, rho=jnp.full(shape, 1800.0),
                          kappa=jnp.full(shape, 0.5), mass=jnp.full(shape, mass),
                          number=num)
    tracers = {}
    for m, mode in enumerate(spec.modes):
        tracers[number_name(mode.short)] = num[m]
        for sp in mode.species:
            tracers[mass_name(sp, mode.short)] = jnp.full(
                (NLEV, NCOL), mass if sp == "so4" else 0.0)

    class _State:
        pass
    st = _State()
    st.tracers = tracers
    st.temperature = jnp.full((NLEV, NCOL), t)
    st.specific_humidity = jnp.zeros((NLEV, NCOL))
    p_half = jnp.linspace(1000.0, 101000.0, NLEV + 1)[:, None] * jnp.ones((1, NCOL))
    diag = {"_jam_state": jam, "air_density": jnp.full((NLEV, NCOL), RHO),
            "pressure_half": p_half}
    return st, diag, p_half


def _run(term, st, diag, p_half, want_2d=True, want_3d=True):
    return term._ccn_group(st, diag, p_half, want_2d, want_3d)


class CcnTest(unittest.TestCase):

    def test_high_and_low_supersaturation_limits_and_monotonic(self):
        spec, _ = _one_mode_spec()
        st, diag, p_half = _setup(spec)
        term = AerocomDiagnostics(groups=("ccn3d",), aerosol_spec=spec)
        total = 3.0e8 * RHO
        # S so high the critical size is ~0 -> every soluble particle counts;
        # S so low the critical size is metres -> none.
        for s, expect in ((1e3, total), (1e-12, 0.0)):
            import jcm.physics.diagnostics.aerocom as mod
            old = dict(mod._CCN_SUPERSATURATIONS)
            mod._CCN_SUPERSATURATIONS.clear()
            mod._CCN_SUPERSATURATIONS.update({"01": s, "03": s, "05": s})
            try:
                out = _run(term, st, diag, p_half, want_2d=False)
            finally:
                mod._CCN_SUPERSATURATIONS.clear()
                mod._CCN_SUPERSATURATIONS.update(old)
            np.testing.assert_allclose(np.asarray(out["aerocom_ccn03"]), expect,
                                       rtol=1e-5, atol=1e-3 * total * (expect == 0))
        out = _run(term, st, diag, p_half, want_2d=False)
        c1, c3, c5 = (np.asarray(out[f"aerocom_ccn{t}"]) for t in ("01", "03", "05"))
        self.assertTrue((c1 <= c3).all() and (c3 <= c5).all())
        self.assertTrue((c1 < c5).all())
        self.assertTrue((c5 <= total * (1 + 1e-6)).all())

    def test_matches_hand_computation(self):
        from math import erfc, log, sqrt
        spec, mode = _one_mode_spec()
        st, diag, p_half = _setup(spec)
        out = _run(AerocomDiagnostics(groups=("ccn3d",), aerosol_spec=spec),
                   st, diag, p_half, want_2d=False)
        # B for pure sulfate (nion 2, osm 1): Mw*nion/(rho_w) / (M_so4/rho_so4)
        props = spec.species_props("so4")
        b = 18.0154e-3 * 2.0 * 1.0 / props.molar_mass / (1000.0 / props.density)
        a = 2 * 75e-3 * 18.0154e-3 / (1000.0 * 8.314472 * 288.0)
        s = 0.003
        d_crit = 2.0 * (4 * a ** 3 / (27 * b * s ** 2)) ** (1 / 3)
        frac = 0.5 * erfc(log(d_crit / 120e-9) / (sqrt(2) * log(mode.geom_std_dev)))
        np.testing.assert_allclose(np.asarray(out["aerocom_ccn03"]),
                                   3.0e8 * frac * RHO, rtol=2e-3)
        # Plausible critical size: 40-120 nm at S = 0.3 %.
        self.assertTrue(40e-9 < d_crit < 120e-9)

    def test_non_activating_modes_contribute_nothing(self):
        spec = M7_SPEC
        st, diag, p_half = _setup(spec)
        out = _run(AerocomDiagnostics(groups=("ccn3d",), aerosol_spec=spec),
                   st, diag, p_half, want_2d=False)
        # Only AS/CS/KS (can_activate) carry B; the other modes carry no mass
        # of an electrolyte here (mass only for "so4"), insoluble modes have
        # no so4 species -> the total is bounded by the activating modes.
        act = sum(1 for m in spec.modes if m.can_activate)
        self.assertLessEqual(float(out["aerocom_ccn05"].max()),
                             act * 3.0e8 * RHO * (1 + 1e-6))

    def test_size_bins_sum_to_total(self):
        spec = M7_SPEC
        st, diag, p_half = _setup(spec, r_dry=80e-9)
        out = _run(AerocomDiagnostics(groups=("ccn",), aerosol_spec=spec),
                   st, diag, p_half, want_3d=False)
        n_modes = len(spec.modes)
        # Bins 30-50, 50-100, 100-500 are contiguous; add the open ends.
        sig = [m.geom_std_dev for m in spec.modes]
        r = jnp.full((), 80e-9)
        n = jnp.full((), 3.0e8)
        below30 = sum(float(n) - float(_number_between(n, r, jnp.asarray(s), 30e-9))
                      for s in sig)
        above500 = sum(float(_number_between(n, r, jnp.asarray(s), 500e-9)) for s in sig)
        covered = sum(np.asarray(out[k])[0] for k in
                      ("aerocom_conccn30_50sf", "aerocom_conccn50_100sf",
                       "aerocom_conccn100_500sf")) / RHO
        np.testing.assert_allclose(covered + below30 + above500, n_modes * 3.0e8,
                                   rtol=1e-5)
        # 250-500 lies inside 100-500; 500-800 inside >500.
        self.assertTrue((np.asarray(out["aerocom_conccn250_500sf"])
                         <= np.asarray(out["aerocom_conccn100_500sf"])).all())
        # Column D > 150 nm: dp/g integral of the per-kg number.
        d150 = sum(float(_number_between(n, r, jnp.asarray(s), 150e-9)) for s in sig)
        col = d150 * float(p_half[-1, 0] - p_half[0, 0]) / 9.80665
        np.testing.assert_allclose(np.asarray(out["aerocom_conccn150vi"])[0], col,
                                   rtol=2e-3)  # float32 column sum

    def test_column_is_mass_integral_of_per_kg_ccn(self):
        spec, _ = _one_mode_spec()
        st, diag, p_half = _setup(spec)
        out = _run(AerocomDiagnostics(groups=("ccn", "ccn3d"), aerosol_spec=spec),
                   st, diag, p_half)
        dm = np.diff(np.asarray(p_half[:, 0])) / 9.80665
        expect = (np.asarray(out["aerocom_ccn03"])[:, 0] / RHO * dm).sum()
        np.testing.assert_allclose(np.asarray(out["aerocom_ccn03vi"])[0], expect,
                                   rtol=2e-3)  # float32 column sum
        np.testing.assert_allclose(np.asarray(out["aerocom_ccn03sf"]),
                                   np.asarray(out["aerocom_ccn03"])[-1], rtol=1e-6)

    def test_group_gating_and_fallback(self):
        spec, _ = _one_mode_spec()
        st, diag, p_half = _setup(spec)
        term = AerocomDiagnostics(groups=("ccn",), aerosol_spec=spec)
        out = _run(term, st, diag, p_half, want_3d=False)
        self.assertFalse(any(k in out for k in ("aerocom_ccn01", "aerocom_ccn03")))
        self.assertIn("aerocom_ccn05sf", out)
        # Without JAM: static zero-filled keys with the right ranks.
        out0 = term._ccn_group(st, {"air_density": diag["air_density"]}, p_half,
                               True, True)
        self.assertEqual(set(out0), set(_CCN_PROVIDES))
        self.assertEqual(out0["aerocom_ccn03"].shape, (NLEV, NCOL))
        self.assertEqual(out0["aerocom_ccn03sf"].shape, (NCOL,))
        self.assertEqual(set(_SIZE_BINS_M) - set(out0), set())

    def test_unselected_groups_compute_nothing(self):
        # With neither group selected, __call__ never reaches _ccn_group.
        term = AerocomDiagnostics(groups=("aerosol",))
        self.assertNotIn("ccn", term.groups)
        self.assertNotIn("ccn3d", term.groups)
        with self.assertRaises(ValueError):
            AerocomDiagnostics(groups=("ccn4d",))

    def test_critical_diameter_scaling(self):
        a = jnp.asarray(1.1e-9)
        b = jnp.asarray(0.6)
        d1, v = _ccn_critical_diameter(a, b, 0.001)
        d3, _ = _ccn_critical_diameter(a, b, 0.003)
        self.assertTrue(bool(v))
        # D_crit ~ S^(-2/3)
        np.testing.assert_allclose(float(d1 / d3), 3.0 ** (2.0 / 3.0), rtol=1e-6)
        _, v0 = _ccn_critical_diameter(a, jnp.asarray(0.0), 0.003)
        self.assertFalse(bool(v0))


class HeightSamplingTest(unittest.TestCase):

    def test_picks_the_right_level_on_a_known_column(self):
        # TOA-first full-level heights above ground: 5000, 2000, 900, 300, 50.
        z = jnp.asarray([5000.0, 2000.0, 900.0, 300.0, 50.0])[:, None]
        z = jnp.concatenate([z, z * 1.5], axis=1)      # 2nd column taller
        f = jnp.asarray([5.0, 4.0, 3.0, 2.0, 1.0])[:, None] * jnp.ones((1, 2))
        got = np.asarray(_sample_at_height_agl(f, z, 1000.0))
        # Column 0: 1000 m between 2000 (4) and 900 (3): 3 + 100/1100.
        np.testing.assert_allclose(got[0], 3.0 + 100.0 / 1100.0, rtol=1e-6)
        # Column 1: levels 7500, 3000, 1350, 450, 75; 1000 between 1350 (3) and 450 (2).
        np.testing.assert_allclose(got[1], 2.0 + (1000 - 450) / 900.0, rtol=1e-6)
        # Exactly on a level.
        np.testing.assert_allclose(
            np.asarray(_sample_at_height_agl(f, z, 300.0))[0], 2.0, rtol=1e-6)
        # Below the lowest / above the highest level: nearest level.
        np.testing.assert_allclose(
            np.asarray(_sample_at_height_agl(f, z, 10.0))[0], 1.0, rtol=1e-6)
        np.testing.assert_allclose(
            np.asarray(_sample_at_height_agl(f, z, 1e5))[0], 5.0, rtol=1e-6)

    def test_bl_field_uses_heights_from_the_diagnostics(self):
        spec, _ = _one_mode_spec()
        st, diag, p_half = _setup(spec)
        z_full = jnp.asarray([8000.0, 3000.0, 1200.0, 100.0])[:, None] * jnp.ones((1, NCOL))
        z_half = jnp.asarray([10000.0, 5000.0, 2000.0, 600.0, 0.0])[:, None] * jnp.ones((1, NCOL))
        diag = {**diag, "height_full": z_full, "height_half": z_half}
        out = _run(AerocomDiagnostics(groups=("ccn", "ccn3d"), aerosol_spec=spec),
                   st, diag, p_half)
        c = np.asarray(out["aerocom_ccn03"])
        # Identical columns in the synthetic state -> bl equals the common value.
        np.testing.assert_allclose(np.asarray(out["aerocom_ccn03bl"]), c[0], rtol=1e-5)


class OutputAttrsTest(unittest.TestCase):

    def test_every_key_has_units_and_long_name(self):
        for k in _CCN_PROVIDES:
            self.assertIn(k, _CCN_OUTPUT_ATTRS, k)
            self.assertIn(k, AerocomDiagnostics.output_attrs, k)
            a = AerocomDiagnostics.output_attrs[k]
            self.assertTrue(a["units"] and a["long_name"], k)
        self.assertEqual(AerocomDiagnostics.output_attrs["aerocom_ccn03vi"]["units"], "m-2")
        self.assertEqual(AerocomDiagnostics.output_attrs["aerocom_ccn03sf"]["units"], "m-3")
        self.assertIn("0.3 %", AerocomDiagnostics.output_attrs["aerocom_ccn03bl"]["long_name"])
        self.assertIn("dry diameter 30 to 50 nm",
                      AerocomDiagnostics.output_attrs["aerocom_conccn30_50sf"]["long_name"])
