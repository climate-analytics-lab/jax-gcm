"""Tests for the AeroCom MMPPE aerosol group (``aerocom_mmppe``)."""

import unittest

import jax.numpy as jnp
import numpy as np
import pytest

import jcm.constants as c
from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
    DEPOSITED_SPECIES,
    ResetEmissionFluxes,
    accumulate_deposition_fluxes,
    all_flux_keys,
    split_flux_keys,
)
from jcm.physics.aerosol.jam.jam_state import JamAerosolState
from jcm.physics.aerosol.jam.microphysics.m7_data import M7_SPEC
from jcm.physics.diagnostics.aerocom import AerocomDiagnostics
from jcm.physics.diagnostics.aerocom_mmppe import (
    EC355_HEIGHTS_M,
    PM_CUTS_M,
    interp_height_agl,
    mmppe3d_group,
    mmppe_group,
)

NLEV, NCOL = 6, 2


class _State:
    def __init__(self, tracers):
        self.tracers = tracers


def _column(values):
    return jnp.asarray(values, dtype=jnp.float32)[:, None] * jnp.ones((1, NCOL))


def _scene():
    """Build a synthetic M7 column: simple geometry, seeded tracers."""
    p_half = jnp.linspace(2000.0, 101000.0, NLEV + 1)[:, None] * jnp.ones((1, NCOL))
    # TOA-first heights: 8 km layers down to the ground, surface half-level 0 m.
    z_half = _column(np.linspace(10000.0, 0.0, NLEV + 1))
    z_full = 0.5 * (z_half[1:] + z_half[:-1])
    rho = _column(np.linspace(0.05, 1.2, NLEV))
    rng = np.random.default_rng(0)
    tracers = {}
    for mode in M7_SPEC.modes:
        for sp in mode.species:
            tracers[f"m_{sp}_{mode.short}"] = jnp.asarray(
                rng.uniform(1e-11, 1e-9, (NLEV, NCOL)), dtype=jnp.float32)
    shape = (len(M7_SPEC.modes), NLEV, NCOL)
    r = jnp.asarray(rng.uniform(2e-8, 6e-7, shape), dtype=jnp.float32)
    jam = JamAerosolState(
        r_dry=r, r_wet=1.6 * r, rho=jnp.full(shape, 1700.0),
        kappa=jnp.full(shape, 0.5), mass=jnp.full(shape, 1e-9),
        number=jnp.full(shape, 1e8))
    od = {f"od550_mode_{m.short}": jnp.asarray(rng.uniform(0.0, 0.1, NCOL))
          for m in M7_SPEC.modes}
    diagnostics = {
        "_jam_state": jam, "air_density": rho, "height_full": z_full,
        "height_half": z_half, "ec355aer": 1e-6 * (1.0 + z_full / 1000.0),
        "od440aer": jnp.asarray([0.30, 0.0]), "od670aer": jnp.asarray([0.15, 0.1]),
        **od,
    }
    return p_half, _State(tracers), diagnostics, z_full


def _term(groups=("mmppe",)):
    return AerocomDiagnostics(groups=groups, aerosol_spec=M7_SPEC)


class HeightInterpolationTest(unittest.TestCase):
    def test_linear_profile_is_exact_and_clamped(self):
        z_agl = _column([9000.0, 5000.0, 2500.0, 1000.0, 300.0, 50.0])
        field = 3.0 + 0.002 * z_agl          # linear in height
        for h in (100.0, 200.0, 500.0, 1000.0, 2000.0, 3500.0, 6000.0):
            got = np.asarray(interp_height_agl(field, z_agl, h))
            np.testing.assert_allclose(got, 3.0 + 0.002 * h, rtol=1e-5, err_msg=str(h))
        # Above the highest / below the lowest centre: nearest layer value.
        np.testing.assert_allclose(
            np.asarray(interp_height_agl(field, z_agl, 10000.0)), field[0], rtol=1e-6)
        np.testing.assert_allclose(
            np.asarray(interp_height_agl(field, z_agl, 20.0)), field[-1], rtol=1e-6)

    def test_a_level_value_is_returned_at_that_level(self):
        z_agl = _column([9000.0, 5000.0, 2500.0, 1000.0, 300.0, 50.0])
        field = _column([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
        np.testing.assert_allclose(
            np.asarray(interp_height_agl(field, z_agl, 1000.0)), 8.0, rtol=1e-6)


class MmppeGroupTest(unittest.TestCase):
    def setUp(self):
        self.p_half, self.state, self.diag, self.z_full = _scene()
        self.out2d = mmppe_group(_term(), self.state, self.diag, self.p_half)
        self.out3d = mmppe3d_group(_term(), self.state, self.diag, self.p_half)
        self.out = {**self.out2d, **self.out3d}

    def test_the_two_groups_split_the_keys_by_rank(self):
        from jcm.physics.diagnostics.aerocom_mmppe import MMR_3D_KEYS
        self.assertEqual(set(self.out3d), set(MMR_3D_KEYS))
        self.assertFalse(set(self.out2d) & set(MMR_3D_KEYS))

    def test_every_provided_key_is_emitted_with_the_right_rank(self):
        from jcm.physics.diagnostics.aerocom_mmppe import MMR_3D_KEYS, PROVIDES
        self.assertEqual(set(self.out), set(PROVIDES))
        for k, v in self.out.items():
            expect = (NLEV, NCOL) if k in MMR_3D_KEYS else (NCOL,)
            self.assertEqual(v.shape, expect, k)
            self.assertTrue(np.isfinite(np.asarray(v)).all(), k)

    def test_fine_plus_coarse_modes_equal_the_total(self):
        total = sum(self.diag[f"od550_mode_{m.short}"] for m in M7_SPEC.modes)
        got = (self.out["aerocom_od550aer_fine"] + self.diag["od550_mode_cs"]
               + self.diag["od550_mode_ci"])
        np.testing.assert_allclose(np.asarray(got), np.asarray(total), rtol=1e-6)

    def test_angstrom_recovers_a_power_law_and_is_zero_without_aerosol(self):
        alpha = 1.3
        diag = dict(self.diag)
        diag["od440aer"] = jnp.asarray([0.4 * (440 / 550) ** -alpha, 0.0])
        diag["od670aer"] = jnp.asarray([0.4 * (670 / 550) ** -alpha, 0.0])
        out = mmppe_group(_term(), self.state, diag, self.p_half)
        np.testing.assert_allclose(
            np.asarray(out["aerocom_ang440670aer"]), [alpha, 0.0], rtol=1e-5)

    def test_extinction_heights_follow_the_profile(self):
        # ec = 1e-6 (1 + z_full/1000) with z above ground = z_full here
        # (the surface half-level is 0 m).
        for h in EC355_HEIGHTS_M:
            got = np.asarray(self.out[f"aerocom_ec355aer_{h}m"])
            lo, hi = float(self.z_full[-1, 0]), float(self.z_full[0, 0])
            hc = min(max(float(h), lo), hi)
            np.testing.assert_allclose(got, 1e-6 * (1.0 + hc / 1000.0),
                                       rtol=1e-4, err_msg=str(h))

    def test_burdens_are_the_mass_weighted_column_integrals(self):
        dm = np.diff(np.asarray(self.p_half), axis=0) / c.grav
        for spec, key in (("oa", "oa"), ("aerh2o", "aerh2o")):
            mmr = np.asarray(self.out[f"aerocom_mmr{spec}"])
            np.testing.assert_allclose(
                np.asarray(self.out[f"aerocom_load{key}"]),
                (mmr * dm).sum(0), rtol=1e-5)

    def test_oa_is_the_sum_of_the_organic_tracers(self):
        expect = sum(np.asarray(v) for k, v in self.state.tracers.items()
                     if k.startswith("m_oc_"))
        np.testing.assert_allclose(
            np.asarray(self.out["aerocom_mmroa"]), expect, rtol=1e-5)

    def test_surface_concentrations(self):
        rho = np.asarray(self.diag["air_density"])
        so4 = sum(np.asarray(v) for k, v in self.state.tracers.items()
                  if k.startswith("m_so4_"))
        bc = sum(np.asarray(v) for k, v in self.state.tracers.items()
                 if k.startswith("m_bc_"))
        np.testing.assert_allclose(np.asarray(self.out["aerocom_so4sf"]),
                                   (so4 * rho)[-1], rtol=1e-5)
        np.testing.assert_allclose(np.asarray(self.out["aerocom_bcsf"]),
                                   (bc * rho)[-1], rtol=1e-5)
        # 1 km above ground, by hand from the two bracketing layers.
        z = np.asarray(self.z_full)[:, 0]
        c_so4 = (so4 * rho)[:, 0]
        k = int(np.sum(z > 1000.0)) - 1
        w = (z[k] - 1000.0) / (z[k] - z[k + 1])
        np.testing.assert_allclose(
            np.asarray(self.out["aerocom_so4bl"])[0],
            c_so4[k] + w * (c_so4[k + 1] - c_so4[k]), rtol=1e-4)

    def test_pm_ordering_and_agreement_with_the_model_level_fields(self):
        pm1, pm25, pm10 = (np.asarray(self.out[f"aerocom_{k}"])
                           for k in ("pm1sf", "pm2p5sf", "pm10sf"))
        self.assertTrue((pm10 >= pm25).all() and (pm25 >= pm1).all())
        self.assertTrue((pm10 > pm1).any())
        self.assertEqual(set(PM_CUTS_M), {"pm1sf", "pm2p5sf", "pm10sf"})
        ref = AerocomDiagnostics(groups=("aerosol",), aerosol_spec=M7_SPEC
                                 )._aerosol_group(self.state, self.diag, self.p_half)
        np.testing.assert_allclose(pm1, np.asarray(ref["aerocom_PM1"])[-1], rtol=1e-5)
        np.testing.assert_allclose(pm10, np.asarray(ref["aerocom_PM10"])[-1], rtol=1e-5)

    def test_burden_agrees_with_the_aerosol_group(self):
        ref = AerocomDiagnostics(groups=("aerosol",), aerosol_spec=M7_SPEC
                                 )._aerosol_group(self.state, self.diag, self.p_half)
        dm = np.diff(np.asarray(self.p_half), axis=0) / c.grav
        np.testing.assert_allclose(
            (np.asarray(self.out["aerocom_mmrso4"]) * dm).sum(0),
            np.asarray(ref["aerocom_burden_so4"]), rtol=1e-5)
        np.testing.assert_allclose(
            np.asarray(self.out["aerocom_loadoa"]),
            np.asarray(ref["aerocom_burden_oc"]), rtol=1e-5)

    def test_aerosol_water_for_one_mode(self):
        """Water = rho_w * V_dry * (g^3 - 1) for a single, hand-built mode."""
        from jcm.physics.aerosol.jam.tracer_layout import mass_name
        tracers = {mass_name("so4", "ns"): jnp.full((NLEV, NCOL), 1.841e-9)}
        r = jnp.zeros((7, NLEV, NCOL)).at[0].set(1e-8)
        jam = self.diag["_jam_state"].copy(r_dry=r, r_wet=2.0 * r)
        diag = {**self.diag, "_jam_state": jam}
        out = mmppe3d_group(_term(), _State(tracers), diag, self.p_half)
        v_dry = 1.841e-9 / M7_SPEC.species_props("so4").density
        np.testing.assert_allclose(
            np.asarray(out["aerocom_mmraerh2o"]), 1000.0 * v_dry * 7.0, rtol=1e-5)

    def test_without_jam_or_optics_fields_everything_is_zero_and_finite(self):
        p_half, state, diag, _ = _scene()
        for k in ("_jam_state", "ec355aer", "od440aer", "od670aer"):
            diag.pop(k)
        out = {**mmppe_group(_term(), state, diag, p_half),
               **mmppe3d_group(_term(), state, diag, p_half)}
        for k in ("aerocom_mmraerh2o", "aerocom_pm10sf", "aerocom_ec355aer_20m",
                  "aerocom_ang440670aer"):
            self.assertFalse(np.asarray(out[k]).any(), k)


class GroupSelectionTest(unittest.TestCase):
    def test_group_is_known_and_off_by_default(self):
        for g in ("mmppe", "mmppe3d"):
            self.assertIn(g, AerocomDiagnostics.ALL_GROUPS)
            self.assertNotIn(g, AerocomDiagnostics().groups)

    def test_off_means_no_deposition_split_keys(self):
        self.assertEqual(set(all_flux_keys()) & set(split_flux_keys()), set())
        self.assertEqual(set(ResetEmissionFluxes().provides), set(all_flux_keys()))
        reset = ResetEmissionFluxes(split_deposition=True)
        self.assertEqual(set(reset.provides),
                         set(all_flux_keys()) | set(split_flux_keys()))
        self.assertEqual(set(reset.output_attrs) >= set(split_flux_keys()), True)

    def test_factory_switches_the_split_on_only_with_the_group(self):
        from jcm.physics.echam.echam_terms import echam_physics
        kw = dict(aerosol_module="jam", cloud_scheme="2m",
                  jam_microphysics="m7_placeholder", jam_cloud_borne=False,
                  enable_aerocom=True)

        def split_on(groups):
            phys = echam_physics(aerocom_groups=groups, **kw)
            reset = next(t for t in phys.terms if isinstance(t, ResetEmissionFluxes))
            return set(split_flux_keys()) <= set(reset.provides)

        self.assertFalse(split_on(["aerosol"]))
        self.assertTrue(split_on(["aerosol", "mmppe"]))


class DepositionSplitTest(unittest.TestCase):
    def test_sed_plus_turb_dry_is_dry_on_the_same_tendencies(self):
        rho = jnp.full((4, 3), 1.0)
        dz = jnp.full((4, 3), 100.0)
        tend = {"m_so4_as": -jnp.ones((4, 3)) * 1e-12,
                "m_bc_ks": -jnp.ones((4, 3)) * 2e-12,
                "m_du_ai": -jnp.ones((4, 3)) * 3e-12}
        d = {}
        for kind in ("dry", "sed"):
            d = accumulate_deposition_fluxes(d, tend, rho, dz, kind=kind)
        d = accumulate_deposition_fluxes(d, {k: 0.5 * v for k, v in tend.items()},
                                         rho, dz, kind="turb_dry")
        self.assertNotIn("sed_du", d)           # dust keeps its own keys
        np.testing.assert_allclose(np.asarray(d["sed_so4"]), 4e-10, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(d["turb_dry_bc"]), 4e-10, rtol=1e-5)
        with self.assertRaises(ValueError):
            accumulate_deposition_fluxes(d, tend, rho, dz, kind="nope")
        self.assertEqual(set(DEPOSITED_SPECIES) - {"du"},
                         {k[4:] for k in split_flux_keys() if k.startswith("sed_")})


@pytest.mark.slow
class MmppeEndToEndTest(unittest.TestCase):
    """The group and the split inside a real (tiny) M7 step."""

    @classmethod
    def setUpClass(cls):
        from jcm.model import Model
        from jcm.physics.aerosol.jam.emissions.distributors import particle_mean_mass
        from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name
        from jcm.physics.echam.testing import idealized_echam_physics
        from jcm.terrain import TerrainData
        from jcm.utils import get_coords

        coords = get_coords(np.linspace(0, 1, 9), spectral_truncation=21)
        model = Model(
            coords=coords, time_step=30, terrain=TerrainData.aquaplanet(coords),
            physics=idealized_echam_physics(
                aerosol_module="jam", cloud_scheme="2m",
                jam_microphysics="m7_placeholder", jam_cloud_borne=False,
                enable_aerocom=True, aerocom_optics=True,
                aerocom_groups=("aerosol", "mmppe", "mmppe3d")))
        st = model.dycore.to_physics_state(
            model.initial_state(physics_state=None, random_seed=0))
        tr = dict(st.tracers)
        mmr = {"so4": 2e-10, "bc": 3e-11, "oc": 1e-10, "ss": 1e-9, "du": 5e-10}
        for mode in M7_SPEC.modes:
            tot = 0.0
            for sp in mode.species:
                v = mmr[sp] * (3 if mode.short in ("cs", "ci") else 1)
                tr[mass_name(sp, mode.short)] = jnp.full_like(
                    tr[mass_name(sp, mode.short)], v)
                tot += v
            dens = np.mean([M7_SPEC.species_props(sp).density for sp in mode.species])
            tr[number_name(mode.short)] = jnp.full_like(
                tr[number_name(mode.short)], tot / particle_mean_mass(mode, dens))
        pred = model.run(initial_state=st.copy(tracers=tr),
                         save_interval=0.125, total_time=0.125)
        cls.ds = pred.to_xarray()

    def _a(self, k):
        return np.asarray(self.ds[k])

    def test_all_new_fields_are_present_and_finite(self):
        from jcm.physics.diagnostics.aerocom_mmppe import PROVIDES
        for k in PROVIDES:
            self.assertIn(k, self.ds.data_vars)
            self.assertTrue(np.isfinite(self._a(k)).all(), k)

    def test_optical_depth_modes_sum_to_the_total(self):
        fine = self._a("aerocom_od550aer_fine")
        total = self._a("od550aer")
        coarse = self._a("od550_mode_cs") + self._a("od550_mode_ci")
        np.testing.assert_allclose(fine + coarse, total, rtol=1e-4, atol=1e-9)
        np.testing.assert_allclose(
            sum(self._a(f"od550_mode_{m.short}") for m in M7_SPEC.modes),
            total, rtol=1e-4, atol=1e-9)

    def test_sedimentation_plus_surface_collection_is_the_combined_flux(self):
        for sp in ("so4", "bc", "oc", "ss"):
            np.testing.assert_allclose(
                self._a(f"sed_{sp}") + self._a(f"turb_dry_{sp}"),
                self._a(f"dry_{sp}"), rtol=1e-4, atol=1e-20, err_msg=sp)
        np.testing.assert_allclose(self._a("sed_du") + self._a("turb_dry_du"),
                                   self._a("dry_du"), rtol=1e-4, atol=1e-20)
        self.assertGreater(float(self._a("sed_ss").max()), 0.0)

    def test_pm_ordering_in_the_model(self):
        pm1, pm25, pm10 = (self._a(f"aerocom_{k}") for k in
                           ("pm1sf", "pm2p5sf", "pm10sf"))
        self.assertTrue((pm10 >= pm25 - 1e-30).all() and (pm25 >= pm1 - 1e-30).all())
        self.assertGreater(float(pm10.max()), 0.0)
