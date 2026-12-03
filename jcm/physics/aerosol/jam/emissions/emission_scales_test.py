"""Per-species emission scales and emitted sizes on the M7 population.

``anthropogenic_*_scale`` / ``biomass_burning_*_scale`` (per-species,
per-super-sector-group scales), ``fossil_fuel_cmr_nm`` /
``biomass_burning_cmr_nm`` (emitted count median radius), ``accumulation_scale`` /
``coarse_scale`` (per-class sea salt) and ``flux_scale`` (linear dust flux scale).
Each test checks that 1 (or the default size) changes nothing bit for bit,
that 2 changes exactly the targeted flux and nothing else, and for sizes that
mass is unchanged and number moves by the expected ratio.
"""

import os
import types
import unittest
from unittest import mock

import jax.numpy as jnp
import numpy as np

from jcm.physics.aerosol.jam.emissions.anthropogenic import (
    AnthropogenicEmissions,
    EmissionParameters,
)
from jcm.physics.aerosol.jam.emissions.anthropogenic_test import _setup
from jcm.physics.aerosol.jam.emissions.dust import DustEmissions
from jcm.physics.aerosol.jam.emissions.dust_test import _inputs as _dust_inputs
from jcm.physics.aerosol.jam.emissions.seasalt import (
    SeaSaltEmissions,
    SeaSaltParameters,
)
from jcm.physics.aerosol.jam.emissions.seasalt_long_reference_test import (
    _two_class_ss_spec,
)
from jcm.physics.aerosol.jam.microphysics.m7_data import M7_SPEC
from jcm.physics.aerosol.jam.tracer_layout import mass_name, number_name
from jcm.physics_interface import PhysicsState

_ANT = ("surface_combustion", "elevated_industrial", "shipping")
_SUBSETS = {"surface_combustion": "residential", "elevated_industrial": "energy"}
_SPECIES = ("so2", "bc", "oc")


def _scale_field(group, species):
    """Name of the per-species scale of ``group`` (``"ant"`` or ``"bb"``)."""
    prefix = "anthropogenic" if group == "ant" else "biomass_burning"
    return f"{prefix}_{species}_scale"
_F = {"so2": 2.0e-9, "bc": 1.0e-9, "oc": 3.0e-9}


def _channels(groups, species):
    """``{channel: flux}`` for the given sector groups and species.

    ``groups`` is ``"ant"``, ``"bb"``, ``"bg"`` (biogenic OC) or a combination
    in a tuple; subset channels (residential, energy) are included for the
    anthropogenic group, at a quarter of the parent flux.
    """
    out = {}
    for g in groups:
        for sp in species:
            if g == "ant":
                for k, sector in enumerate(_ANT):
                    out[f"emis_{sector}_{sp}"] = _F[sp] * (1.0 + 0.3 * k)
                    if sector in _SUBSETS:
                        out[f"emis_{_SUBSETS[sector]}_{sp}"] = (
                            0.25 * _F[sp] * (1.0 + 0.3 * k))
            elif g == "bb":
                out[f"emis_biomass_burning_{sp}"] = 1.7 * _F[sp]
            elif g == "bg" and sp == "oc":
                out["emis_biogenic_oc"] = 0.9 * _F[sp]
    return out


def _run(channels, **overrides):
    params = EmissionParameters.default()
    if overrides:
        params = type(params)(
            **{**params.__dict__, **{k: jnp.asarray(v) for k, v in overrides.items()}})
    state, diagnostics, forcing = _setup(**channels)
    tend, _ = AnthropogenicEmissions(params=params, spec=M7_SPEC)(
        state, diagnostics, forcing, None)
    return {k: np.asarray(v) for k, v in tend.tracers.items()}


def _everything():
    return _channels(("ant", "bb", "bg"), _SPECIES)


def _same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


class AnthropogenicScaleTest(unittest.TestCase):
    def test_defaults_are_unity_and_nominal_sizes(self):
        p = EmissionParameters.default()
        for g in ("ant", "bb"):
            for sp in _SPECIES:
                self.assertEqual(float(getattr(p, _scale_field(g, sp))), 1.0)
        self.assertEqual(float(p.fossil_fuel_cmr_nm), 30.0)
        self.assertEqual(float(p.biomass_burning_cmr_nm), 75.0)

    def test_unit_scale_reproduces_the_default_bit_for_bit(self):
        full = _everything()
        ref = _run(full)
        ones = {_scale_field(g, sp): 1.0 for g in ("ant", "bb") for sp in _SPECIES}
        self.assertTrue(_same(ref, _run(full, **ones, fossil_fuel_cmr_nm=30.0, biomass_burning_cmr_nm=75.0)))

    def test_scale_of_two_doubles_only_the_targeted_group_and_species(self):
        full = _everything()
        ref = _run(full)
        for group in ("ant", "bb"):
            for sp in _SPECIES:
                with self.subTest(group=group, species=sp):
                    target = _channels((group,), (sp,))
                    rest = {k: v for k, v in full.items() if k not in target}
                    t_target = _run(target)
                    t_rest = _run(rest)
                    got = _run(full, **{_scale_field(group, sp): 2.0})
                    touched = 0
                    for name, val in got.items():
                        if np.any(t_target[name] != 0.0):
                            touched += 1
                            np.testing.assert_allclose(
                                val, t_rest[name] + 2.0 * t_target[name],
                                rtol=1e-5, atol=0.0)
                        else:
                            # not fed by the targeted channels: untouched bitwise
                            np.testing.assert_array_equal(val, ref[name])
                    self.assertGreater(touched, 0)

    def test_primary_sulfate_follows_the_so2_scale_and_biogenic_oc_is_in_neither(self):
        # SO2 only: gas SO2 and primary sulfate both double.
        so2 = _channels(("bb",), ("so2",))
        a, b = _run(so2), _run(so2, biomass_burning_so2_scale=2.0)
        for name in a:
            np.testing.assert_allclose(b[name], 2.0 * a[name], rtol=1e-6)
        # Biogenic OC alone: no per-species scale moves it.
        bg = _channels(("bg",), ("oc",))
        ref = _run(bg)
        self.assertGreater(sum(float(v.sum()) for v in ref.values()), 0.0)
        every = {_scale_field(g, sp): 2.0 for g in ("ant", "bb") for sp in _SPECIES}
        self.assertTrue(_same(ref, _run(bg, **every)))

    def test_residential_and_energy_subsets_follow_their_parent_group(self):
        # A subset channel is part of the anthropogenic group: the ant BC
        # scale must double the whole BC arriving through surface_combustion
        # + residential (mass is the same, only its size class differs).
        ch = {"emis_surface_combustion_bc": 4.0e-9, "emis_residential_bc": 1.0e-9}
        a, b = _run(ch), _run(ch, anthropogenic_bc_scale=2.0)
        for name in a:
            np.testing.assert_allclose(b[name], 2.0 * a[name], rtol=1e-6)
        c = _run(ch, biomass_burning_bc_scale=2.0)     # the bb scale does not touch it
        self.assertTrue(_same(a, c))


class EmittedSizeTest(unittest.TestCase):
    def _check(self, ch, kw, ratio, resized_numbers):
        ref, got = _run(ch), _run(ch, **kw)
        for name in ref:
            if name in resized_numbers:
                np.testing.assert_allclose(got[name], ratio * ref[name], rtol=1e-5)
                self.assertTrue(np.any(ref[name] != 0.0), name)
            else:
                np.testing.assert_array_equal(got[name], ref[name], err_msg=name)

    def _number_names(self, ch):
        return {number_name(m.short) for m in M7_SPEC.modes}

    def test_fossil_size_changes_number_not_mass(self):
        ch = {"emis_surface_combustion_bc": 2e-9, "emis_surface_combustion_oc": 3e-9,
              "emis_shipping_bc": 1e-9, "emis_elevated_industrial_oc": 1e-9}
        # BC/OC fossil go to insoluble Aitken: only that number is resized.
        for cmr, ratio in ((60.0, 1.0 / 8.0), (15.0, 8.0), (45.0, (30.0 / 45.0) ** 3)):
            with self.subTest(cmr=cmr):
                self._check(ch, {"fossil_fuel_cmr_nm": cmr}, ratio, {number_name("ki")})
        # the biomass size does not move fossil carbon
        self.assertTrue(_same(_run(ch), _run(ch, biomass_burning_cmr_nm=250.0)))

    def test_biomass_size_changes_number_not_mass(self):
        ch = _channels(("bb",), ("bc", "oc"))
        # BB BC -> ki; BB OC -> ki (35 %) and ks (65 %), all with number.
        resized = {number_name("ki"), number_name("ks")}
        for cmr, ratio in ((150.0, 1.0 / 8.0), (25.0, 27.0)):
            with self.subTest(cmr=cmr):
                self._check(ch, {"biomass_burning_cmr_nm": cmr}, ratio, resized)
        self.assertTrue(_same(_run(ch), _run(ch, fossil_fuel_cmr_nm=60.0)))

    def test_residential_subset_takes_the_biomass_size_not_the_fossil_one(self):
        ki = number_name("ki")
        main = {"emis_surface_combustion_bc": 3.0e-9}
        both = {**main, "emis_residential_bc": 1.0e-9}
        # fossil share = 2e-9, residential share = 1e-9 (biomass size)
        n_fossil = _run({"emis_surface_combustion_bc": 2.0e-9})[ki]
        n_res = _run({"emis_surface_combustion_bc": 1.0e-9,
                      "emis_residential_bc": 1.0e-9})[ki]
        got = _run(both, fossil_fuel_cmr_nm=60.0)[ki]
        np.testing.assert_allclose(got, n_fossil / 8.0 + n_res, rtol=1e-5)
        got = _run(both, biomass_burning_cmr_nm=150.0)[ki]
        np.testing.assert_allclose(got, n_fossil + n_res / 8.0, rtol=1e-5)

    def test_primary_sulfate_and_biogenic_oc_are_not_resized(self):
        ch = {**_channels(("ant", "bb"), ("so2",)), **_channels(("bg",), ("oc",))}
        self.assertTrue(_same(_run(ch), _run(ch, fossil_fuel_cmr_nm=60.0, biomass_burning_cmr_nm=150.0)))


def _long_run(params, wind=9.0):
    spec = _two_class_ss_spec(2165.0)
    term = SeaSaltEmissions(params=params, spec=spec, scheme="long")
    state = PhysicsState.zeros((2, 3)).copy(
        temperature=jnp.full((2, 3), 285.0), u_wind=jnp.full((2, 3), wind))
    diagnostics = {"air_density": jnp.full((2, 3), 1.2),
                   "layer_thickness": jnp.full((2, 3), 100.0)}
    terrain = types.SimpleNamespace(fmask=jnp.zeros((3,)))
    forcing = types.SimpleNamespace(
        sice_am=jnp.zeros((3,)),
        sea_surface_temperature=jnp.asarray([285.0, 292.0, 275.0]))
    tend, _ = term(state, diagnostics, forcing, terrain)
    return {k: np.asarray(v) for k, v in tend.tracers.items()}


class SeaSaltPerModeTest(unittest.TestCase):
    def _p(self, **kw):
        base = SeaSaltParameters.default("long")
        return type(base)(**{**base.__dict__, **{k: jnp.asarray(v) for k, v in kw.items()}})

    def test_unit_scale_is_bit_for_bit_and_two_doubles_one_class(self):
        ref = _long_run(SeaSaltParameters.default("long"))
        self.assertTrue(_same(ref, _long_run(self._p(accumulation_scale=1.0, coarse_scale=1.0))))
        for kw, doubled in ((dict(accumulation_scale=2.0), "acc"), (dict(coarse_scale=2.0), "cor")):
            got = _long_run(self._p(**kw))
            own = {mass_name("ss", doubled), number_name(doubled)}
            self.assertEqual(set(got), {mass_name("ss", "acc"), number_name("acc"),
                                        mass_name("ss", "cor"), number_name("cor")})
            for name, val in got.items():
                if name in own:
                    np.testing.assert_array_equal(val, 2.0 * ref[name], err_msg=name)
                    self.assertTrue(np.any(val != 0.0))
                else:
                    np.testing.assert_array_equal(val, ref[name], err_msg=name)

    def test_gong_refuses_a_per_mode_scale(self):
        with self.assertRaises(ValueError):
            SeaSaltEmissions(params=self._p(accumulation_scale=2.0), scheme="gong")
        SeaSaltEmissions(params=SeaSaltParameters.default("gong"), scheme="gong")


class DustLinearScaleTest(unittest.TestCase):
    def _tend(self, **overrides):
        term = DustEmissions(field_overrides=overrides or None)
        tend, diags = term(*_dust_inputs(u10=12.0))
        return ({k: np.asarray(v) for k, v in tend.tracers.items()}, diags)

    def test_unit_scale_is_bit_for_bit_and_two_doubles_everything(self):
        ref, rdiag = self._tend()
        self.assertTrue(any(np.any(v != 0.0) for v in ref.values()))
        one, _ = self._tend(flux_scale=1.0)
        self.assertTrue(_same(ref, one))
        two, ddiag = self._tend(flux_scale=2.0)
        for name in ref:
            np.testing.assert_array_equal(two[name], 2.0 * ref[name], err_msg=name)
        from jcm.physics.aerosol.jam.emissions.dust import DUST_SUPERCOARSE_KEY
        np.testing.assert_array_equal(
            np.asarray(ddiag[DUST_SUPERCOARSE_KEY]),
            2.0 * np.asarray(rdiag[DUST_SUPERCOARSE_KEY]))

    def test_dust_emission_on_the_m7_population(self):
        term = DustEmissions(spec=M7_SPEC, ndust=5, field_overrides={"flux_scale": 2.0})
        ref = DustEmissions(spec=M7_SPEC, ndust=5)
        # same inputs as the MAM4-population tests, M7 policy path
        a, _ = ref(*_dust_inputs(u10=12.0, msg=1.0))
        b, _ = term(*_dust_inputs(u10=12.0, msg=1.0))
        for name in a.tracers:
            np.testing.assert_array_equal(np.asarray(b.tracers[name]),
                                          2.0 * np.asarray(a.tracers[name]))


class HydraCompositionTest(unittest.TestCase):
    """Every override composes on the JAM-M7 preset and reaches its term.

    The m7-jax core is replaced by ``m7_placeholder`` (its tables and the
    installed core's version are irrelevant to the emission terms), which
    keeps the M7 population and so the M7 sector policy.
    """

    _BASE = ["physics.jam_microphysics=m7_placeholder",
             "~physics.jam_microphysics_options"]

    def _build(self, overrides):
        from jcm import configurations, runners
        from jcm.configurations_test import _t63l47_coords
        cfg = configurations._compose("t63-echam-jam", self._BASE + overrides)
        with mock.patch.dict(os.environ):
            os.environ.pop("HAM_INPUT_DIR", None)
            physics = runners.build_physics(cfg, _t63l47_coords())
        return {t.name: t for t in physics.terms}

    def test_overrides_compose_and_reach_the_terms(self):
        ov = [f"++physics.anthropogenic_params.{_scale_field(g, sp)}=2.0"
              for g in ("ant", "bb") for sp in _SPECIES]
        ov += ["++physics.anthropogenic_params.fossil_fuel_cmr_nm=45.0",
               "++physics.anthropogenic_params.biomass_burning_cmr_nm=250.0",
               "++physics.seasalt.accumulation_scale=0.5",
               "++physics.seasalt.coarse_scale=3.0",
               "++physics.dust.flux_scale=2.0",
               "++physics.seasalt.wind_exponent_long=4.114"]
        terms = self._build(ov)
        ap = terms["jam_anthropogenic_emissions"].params.get_value()
        for g in ("ant", "bb"):
            for sp in _SPECIES:
                self.assertEqual(float(getattr(ap, _scale_field(g, sp))), 2.0)
        self.assertEqual(float(ap.fossil_fuel_cmr_nm), 45.0)
        self.assertEqual(float(ap.biomass_burning_cmr_nm), 250.0)
        ss = terms["jam_seasalt_emissions"].params.get_value()
        self.assertEqual(float(ss.accumulation_scale), 0.5)
        self.assertEqual(float(ss.coarse_scale), 3.0)
        self.assertAlmostEqual(float(ss.wind_exponent_long), 4.114, places=5)
        self.assertAlmostEqual(float(ss.scale), 1.85040662, places=6)  # preset kept
        self.assertEqual(
            float(terms["jam_dust_emissions"].field_overrides["flux_scale"]
                  if hasattr(terms["jam_dust_emissions"], "field_overrides")
                  else terms["jam_dust_emissions"]._field_overrides["flux_scale"]), 2.0)
        self.assertIsNotNone(terms["jam_anthropogenic_emissions"]._sector_policy)

    def test_defaults_on_the_preset_are_the_neutral_values(self):
        terms = self._build([])
        ap = terms["jam_anthropogenic_emissions"].params.get_value()
        ss = terms["jam_seasalt_emissions"].params.get_value()
        for g in ("ant", "bb"):
            for sp in _SPECIES:
                self.assertEqual(float(getattr(ap, _scale_field(g, sp))), 1.0)
        self.assertEqual((float(ap.fossil_fuel_cmr_nm), float(ap.biomass_burning_cmr_nm)), (30.0, 75.0))
        self.assertEqual((float(ss.accumulation_scale), float(ss.coarse_scale)), (1.0, 1.0))
        self.assertAlmostEqual(float(ss.wind_exponent_long), 3.74, places=5)

    def test_a_typo_in_a_field_name_is_an_error(self):
        with self.assertRaises(ValueError):
            self._build(["++physics.anthropogenic_params.anthropogenic_so3_scale=2.0"])

    def test_composed_term_doubles_the_flux(self):
        ref = self._build([])["jam_anthropogenic_emissions"]
        two = self._build(["++physics.anthropogenic_params.biomass_burning_oc_scale=2.0"])[
            "jam_anthropogenic_emissions"]
        state, diagnostics, forcing = _setup(emis_biomass_burning_oc=3e-9)
        a, _ = ref(state, diagnostics, forcing, None)
        b, _ = two(state, diagnostics, forcing, None)
        for name, v in a.tracers.items():
            np.testing.assert_allclose(np.asarray(b.tracers[name]),
                                       2.0 * np.asarray(v), rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
