"""Tests for the AeroCom aerosol_surface / aerosol_mmr groups (``aerocom_aerosol``)."""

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
from jcm.physics.diagnostics.aerocom_aerosol import (
    EC355_HEIGHTS_M,
    PM_CUTS_M,
    interp_height_agl,
    aerosol_mmr_group,
    aerosol_surface_group,
)

NLEV, NCOL = 6, 2


#: Elevation of the synthetic ground above sea level [m]. ``height_full`` is
#: measured from sea level, so a test that reads heights above ground only
#: passes when the ground is taken from the state and not from the
#: ``height_half`` surface (which the scene places 25 m below it).
GROUND_M = 500.0


class _State:
    def __init__(self, tracers, temperature=None, specific_humidity=None):
        self.tracers = tracers
        self.temperature = temperature
        self.specific_humidity = specific_humidity


def _column(values):
    return jnp.asarray(values, dtype=jnp.float32)[:, None] * jnp.ones((1, NCOL))


def _scene():
    """Build a synthetic M7 column: simple geometry, seeded tracers."""
    p_half = jnp.linspace(2000.0, 101000.0, NLEV + 1)[:, None] * jnp.ones((1, NCOL))
    # TOA-first heights above ground: even layers down to the ground. The
    # published heights are above sea level (ground at GROUND_M) and the
    # extrapolated surface interface of ``MoistAirColumnState`` sits 25 m
    # below the ground, so neither is the ground by construction.
    z_half = _column(np.linspace(10000.0, 0.0, NLEV + 1))
    z_full = 0.5 * (z_half[1:] + z_half[:-1])
    # Temperature of the lowest level such that the hydrostatic step from the
    # ground to it (``ground_height``) spans exactly ``z_full[-1]``.
    p_up, p_s = p_half[-2], p_half[-1]
    alpha = 1.0 - (p_up / (p_s - p_up)) * jnp.log(p_s / p_up)
    t_low = z_full[-1] * c.grav / (c.rd * alpha)
    temperature = jnp.full((NLEV, NCOL), 250.0).at[-1].set(t_low)
    humidity = jnp.zeros((NLEV, NCOL))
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
        "_jam_state": jam, "air_density": rho,
        "height_full": z_full + GROUND_M, "pressure_half": p_half,
        "height_half": z_half + GROUND_M - 25.0, "ec355aer": 1e-6 * (1.0 + z_full / 1000.0),
        "od440aer": jnp.asarray([0.30, 0.0]), "od670aer": jnp.asarray([0.15, 0.1]),
        **od,
    }
    return p_half, _State(tracers, temperature, humidity), diagnostics, z_full


def _term(groups=("aerosol_surface",)):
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


class AerosolGroupsTest(unittest.TestCase):
    def setUp(self):
        self.p_half, self.state, self.diag, self.z_full = _scene()
        self.out2d = aerosol_surface_group(_term(), self.state, self.diag, self.p_half)
        self.out3d = aerosol_mmr_group(_term(), self.state, self.diag, self.p_half)
        self.out = {**self.out2d, **self.out3d}

    def test_the_two_groups_split_the_keys_by_rank(self):
        from jcm.physics.diagnostics.aerocom_aerosol import MMR_3D_KEYS
        self.assertEqual(set(self.out3d), set(MMR_3D_KEYS))
        self.assertFalse(set(self.out2d) & set(MMR_3D_KEYS))

    def test_every_provided_key_is_emitted_with_the_right_rank(self):
        from jcm.physics.diagnostics.aerocom_aerosol import MMR_3D_KEYS, PROVIDES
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
        out = aerosol_surface_group(_term(), self.state, diag, self.p_half)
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
        out = aerosol_mmr_group(_term(), _State(tracers), diag, self.p_half)
        v_dry = 1.841e-9 / M7_SPEC.species_props("so4").density
        np.testing.assert_allclose(
            np.asarray(out["aerocom_mmraerh2o"]), 1000.0 * v_dry * 7.0, rtol=1e-5)

    def test_without_jam_or_optics_fields_everything_is_zero_and_finite(self):
        p_half, state, diag, _ = _scene()
        for k in ("_jam_state", "ec355aer", "od440aer", "od670aer"):
            diag.pop(k)
        out = {**aerosol_surface_group(_term(), state, diag, p_half),
               **aerosol_mmr_group(_term(), state, diag, p_half)}
        for k in ("aerocom_mmraerh2o", "aerocom_pm10sf", "aerocom_ec355aer_20m",
                  "aerocom_ang440670aer"):
            self.assertFalse(np.asarray(out[k]).any(), k)


class GroupSelectionTest(unittest.TestCase):
    def test_group_is_known_and_off_by_default(self):
        for g in ("aerosol_surface", "aerosol_mmr"):
            self.assertIn(g, AerocomDiagnostics.ALL_GROUPS)
            self.assertNotIn(g, AerocomDiagnostics().groups)

    def test_off_means_no_deposition_split_keys(self):
        self.assertEqual(set(all_flux_keys()) & set(split_flux_keys()), set())
        self.assertEqual(set(ResetEmissionFluxes().provides), set(all_flux_keys()))
        reset = ResetEmissionFluxes(split_deposition=True)
        self.assertEqual(set(reset.provides),
                         set(all_flux_keys()) | set(split_flux_keys()))
        self.assertEqual(set(reset.output_attrs) >= set(split_flux_keys()), True)


class DepositionSplitSwitchTest(unittest.TestCase):
    """``echam_physics(jam_split_deposition_fluxes=...)`` is its own switch."""

    KW = dict(aerosol_module="jam", cloud_scheme="2m",
              jam_microphysics="m7_placeholder", jam_cloud_borne=False)

    def _terms(self, **kw):
        from jcm.physics.aerosol.jam.drydep.drydep_term import CAMDryDeposition
        from jcm.physics.aerosol.jam.sedimentation.sedi_term import (
            StokesSedimentation)
        from jcm.physics.echam.echam_terms import echam_physics
        phys = echam_physics(**self.KW, **kw)
        return tuple(next(t for t in phys.terms if isinstance(t, cls))
                     for cls in (ResetEmissionFluxes, StokesSedimentation,
                                 CAMDryDeposition))

    def test_the_argument_reaches_the_three_terms(self):
        reset, sedi, dry = self._terms(jam_split_deposition_fluxes=True)
        self.assertTrue(set(split_flux_keys()) <= set(reset.provides))
        self.assertTrue(sedi._split_fluxes)
        self.assertTrue(dry._split_fluxes)

    def test_default_publishes_no_extra_key(self):
        reset, sedi, dry = self._terms()
        self.assertEqual(set(reset.provides), set(all_flux_keys()))
        self.assertFalse(set(split_flux_keys()) & set(reset.provides))
        self.assertFalse(sedi._split_fluxes)
        self.assertFalse(dry._split_fluxes)

    def test_no_aerocom_group_is_involved(self):
        """The split is tied to no diagnostics group."""
        reset, _, _ = self._terms(
            jam_split_deposition_fluxes=True, enable_aerocom=True,
            aerocom_groups=["aerosol"])
        self.assertTrue(set(split_flux_keys()) <= set(reset.provides))

    def test_needs_jam(self):
        from jcm.physics.echam.echam_terms import echam_physics
        with self.assertRaisesRegex(ValueError, "jam_split_deposition_fluxes"):
            echam_physics(aerosol_module="macv2sp",
                          jam_split_deposition_fluxes=True)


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
class AerosolGroupsEndToEndTest(unittest.TestCase):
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
                jam_split_deposition_fluxes=True,
                aerocom_groups=("aerosol", "aerosol_surface", "aerosol_mmr")))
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
        from jcm.physics.diagnostics.aerocom_aerosol import PROVIDES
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


class AngstromGradientTest(unittest.TestCase):
    """The Angstrom exponent is differentiable in float32 at and near zero depth."""

    def setUp(self):
        self.p_half, self.state, self.diag, _ = _scene()

    def _angstrom(self, od440, od670):
        diag = {**self.diag, "od440aer": od440, "od670aer": od670}
        return aerosol_surface_group(_term(), self.state, diag, self.p_half)[
            "aerocom_ang440670aer"].sum()

    def test_gradients_are_finite_for_an_aerosol_free_column(self):
        import jax
        grad = jax.grad(self._angstrom, argnums=(0, 1))
        for depth in (0.0, 1e-25, 1e-31):
            od = jnp.full((NCOL,), depth, dtype=jnp.float32)
            g440, g670 = grad(od, od)
            self.assertTrue(bool(jnp.isfinite(g440).all()), depth)
            self.assertTrue(bool(jnp.isfinite(g670).all()), depth)
        # Masked columns carry no sensitivity.
        np.testing.assert_array_equal(np.asarray(g440), 0.0)

    def test_gradient_matches_the_analytic_derivative_and_finite_differences(self):
        import jax
        from math import log
        od440 = jnp.asarray([0.30, 0.12], dtype=jnp.float32)
        od670 = jnp.asarray([0.15, 0.09], dtype=jnp.float32)
        g440, g670 = jax.grad(self._angstrom, argnums=(0, 1))(od440, od670)
        k = log(440.0 / 670.0)
        np.testing.assert_allclose(
            np.asarray(g440), -1.0 / (np.asarray(od440) * k), rtol=1e-5)
        np.testing.assert_allclose(
            np.asarray(g670), 1.0 / (np.asarray(od670) * k), rtol=1e-5)
        eps = 1e-3
        fd = (self._angstrom(od440 * (1 + eps), od670)
              - self._angstrom(od440 * (1 - eps), od670)) / (2 * eps)
        np.testing.assert_allclose(
            float(fd), float((g440 * od440).sum()), rtol=1e-3)


class GroundHeightTest(unittest.TestCase):
    """``ground_height`` recovers the surface the dycore geopotential was built on."""

    @staticmethod
    def _diagnostics(nlev, orog_m, ps):
        from dinosaur.primitive_equations import get_geopotential_on_hybrid

        from jcm.physics.diagnostics.moist_air_state import MoistAirColumnState
        from jcm.physics.echam.echam_levels import get_echam_levels
        from jcm.physics_interface import PhysicsState
        from jcm.utils import get_coords
        hc = get_echam_levels(nlev)
        coords = get_coords(hc, spectral_truncation=21)
        ncol = len(orog_m)
        lev = np.linspace(0.0, 1.0, nlev)[:, None, None] * np.ones((1, ncol, 1))
        t = jnp.asarray(215.0 + 75.0 * lev, dtype=jnp.float32)
        q = jnp.asarray(0.015 * lev ** 3, dtype=jnp.float32)
        ps = jnp.asarray(ps, dtype=jnp.float32)[:, None]
        phi = get_geopotential_on_hybrid(
            t, ps[None], q, None,
            nodal_orography=jnp.asarray(orog_m, dtype=jnp.float32)[:, None],
            coordinates=hc, gravity_acceleration=c.grav,
            ideal_gas_constant=c.rd,
            water_vapor_gas_constant=(1.0 + c.vtmpc1) * c.rd)
        state = PhysicsState(
            u_wind=jnp.zeros_like(t), v_wind=jnp.zeros_like(t), temperature=t,
            specific_humidity=q, geopotential=phi,
            normalized_surface_pressure=ps / c.p0)
        term = MoistAirColumnState()
        term.cache_coords(coords)
        _, diagnostics = term(state, {}, None, None)
        return state, diagnostics

    def test_ground_is_recovered_on_l47_and_l95_at_sea_level_and_over_a_plateau(self):
        from jcm.physics.diagnostics.aerocom_aerosol import (
            ground_height,
            height_above_ground,
        )
        orog = np.array([0.0, 3000.0])
        for nlev in (47, 95):
            state, diag = self._diagnostics(nlev, orog, [101325.0, 70000.0])
            ground = np.asarray(ground_height(state, diag))[:, 0]
            np.testing.assert_allclose(ground, orog, atol=1.0, err_msg=str(nlev))
            # The extrapolated bottom interface is the wrong origin: it lies
            # 20-30 m below the ground, the offset every height above ground
            # would otherwise carry.
            offset = ground - np.asarray(diag["height_half"][-1])[:, 0]
            self.assertTrue(((offset > 20.0) & (offset < 30.0)).all(), offset)
            agl = np.asarray(height_above_ground(state, diag))
            self.assertTrue((agl[-1] > 0.0).all() and (agl[-1] < 60.0).all())

    def test_a_height_field_is_sampled_at_the_target_height_above_ground(self):
        from jcm.physics.diagnostics.aerocom_aerosol import (
            height_above_ground,
            interp_height_agl,
        )
        state, diag = self._diagnostics(47, np.array([0.0, 3000.0]),
                                        [101325.0, 70000.0])
        agl = height_above_ground(state, diag)
        for h in (200.0, 1000.0, 3500.0):
            got = np.asarray(interp_height_agl(agl, agl, h))
            np.testing.assert_allclose(got, h, rtol=1e-6)


class AerosolFreeColumnGradientTest(unittest.TestCase):
    def test_every_2d_field_has_a_finite_gradient_in_an_aerosol_free_column(self):
        import jax
        p_half, state, diag, _ = _scene()
        jam = diag["_jam_state"]
        diag["_jam_state"] = jam.copy(
            r_dry=jnp.zeros_like(jam.r_dry), r_wet=jnp.zeros_like(jam.r_wet),
            number=jnp.zeros_like(jam.number))
        tracers = {k: jnp.zeros_like(v) for k, v in state.tracers.items()}
        optics = {"od440aer": jnp.zeros((NCOL,)), "od670aer": jnp.zeros((NCOL,)),
                  "ec355aer": jnp.zeros((NLEV, NCOL))}

        def total(tr, od):
            st = _State(tr, state.temperature, state.specific_humidity)
            out = aerosol_surface_group(_term(), st, {**diag, **od}, p_half)
            return sum(jnp.sum(v) for v in out.values())

        grads = jax.grad(total, argnums=(0, 1))(tracers, optics)
        for leaf in jax.tree_util.tree_leaves(grads):
            self.assertTrue(bool(jnp.isfinite(leaf).all()))
