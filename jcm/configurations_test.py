"""Tests for the recipe door ``jcm.configurations`` (issue #751).

Deliberately imports neither ``hydra`` nor ``omegaconf`` at module top level: the
door hides them, so a caller (and this test) needs only ``jcm.configurations``. A
meta-test below enforces that on this file's own AST.
"""

import ast
import contextlib
import unittest
from pathlib import Path
import os
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from jcm import configurations, forcing_assembly, runners
from jcm.forcing import ForcingData
from jcm.physics.surface.slim import properties as slim_properties
from jcm.terrain import TerrainData


def _t63l47_coords():
    from jcm.physics.echam.echam_levels import get_echam_levels
    from jcm.utils import get_coords
    return get_coords(vertical_coords=get_echam_levels(47),
                      spectral_truncation=63)


def _term_names(model):
    return [type(t).__name__ for t in model.physics.terms]


class TestConfigurationsDoor(unittest.TestCase):
    def test_available_lists_names_and_summaries(self):
        av = configurations.available()
        self.assertIn("speedy-t31", av)
        self.assertIn("t63-echam-jam", av)
        # The one-line summary is the yaml's first human comment.
        self.assertIn("SPEEDY", av["speedy-t31"])
        self.assertTrue(all(isinstance(v, str) for v in av.values()))

    def test_unknown_name_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown configuration"):
            configurations.load("does-not-exist")

    def test_monthly_anchors_override_composes(self):
        """``forcing.monthly_anchors`` (#902) must be declared on the shipped
        forcing groups, not just read with a Python-side default — otherwise
        the documented override ``forcing.monthly_anchors=month_start`` fails
        at Hydra composition ("Key 'monthly_anchors' is not in struct")
        before jcm.forcing_assembly ever sees it.
        """
        exp = configurations.load(
            "speedy-t31",
            **{"terrain": "aquaplanet", "forcing": "default",
               "forcing.monthly_anchors": "month_start",
               "run.total_time": 1.0, "run.save_interval": 1.0})
        self.assertEqual(exp.config["forcing"]["monthly_anchors"], "month_start")

    def test_load_speedy_builds_and_hides_hydra(self):
        # Cheap real build (SPEEDY needs no network); aquaplanet/default keep it
        # offline. Exercises load()'s whole build path + the isothermal init
        # branch, and asserts no DictConfig leaks out.
        exp = configurations.load(
            "speedy-t31", **{"terrain": "aquaplanet", "forcing": "default",
                             "run.total_time": 2.0, "run.save_interval": 1.0})
        from jcm.model import Model
        self.assertIsInstance(exp.model, Model)
        self.assertIsInstance(exp.config, dict)
        self.assertEqual(exp.run_kwargs["total_time"], 2.0)
        # isothermal init supplies no initial_state.
        self.assertNotIn("initial_state", exp.run_kwargs)
        # No omegaconf container survives on the returned surface.
        self.assertNotIn("DictConfig", type(exp.config).__name__)
        self.assertIs(exp.run_kwargs["forcing"], exp.forcing)

    def test_load_applies_constants_override_before_build(self):
        # F1: a `+constants.*` override must reach the process-global singleton
        # the dycore reads at construction — not just sit in `.config`. Restore
        # the singleton in finally since set_constants is process-global.
        import jcm.constants as c
        saved = c.physical_constants
        try:
            exp = configurations.load(
                "speedy-t31",
                **{"terrain": "aquaplanet", "forcing": "default",
                   "run.total_time": 1.0, "run.save_interval": 1.0,
                   "+constants.grav": 1.62})
            # The build saw the override: the live singleton (and its derived
            # rgrav) carry it, and the recorded config agrees.
            self.assertAlmostEqual(c.grav, 1.62)
            self.assertAlmostEqual(c.rgrav, 1.0 / 1.62)
            self.assertAlmostEqual(exp.config["constants"]["grav"], 1.62)
        finally:
            c.set_constants(saved)

    def test_load_restores_host_hydra_context(self):
        # F3: load() composes through an internal Hydra context that clears the
        # global singleton on exit. A host application that has its OWN Hydra
        # initialised must still find it composable afterwards — hydra imported
        # lazily here to keep this file's top level hydra-free (meta-test below).
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        with initialize_config_dir(version_base=None,
                                   config_dir=str(configurations.CONFIG_DIR)):
            self.assertTrue(GlobalHydra.instance().is_initialized())
            configurations.load(
                "speedy-t31",
                **{"terrain": "aquaplanet", "forcing": "default",
                   "run.total_time": 1.0, "run.save_interval": 1.0})
            # The host's context survived load(): still initialised and it
            # composes without raising.
            self.assertTrue(GlobalHydra.instance().is_initialized())
            self.assertIsNotNone(compose(config_name="config"))

    def test_override_str_quotes_hydra_grammar_values(self):
        # F2: a string value carrying Hydra grammar characters (comma, '=',
        # braces — ordinary in paths/filenames) must compose back verbatim
        # instead of being read as list/sweep/assignment syntax. Parse each
        # emitted token with Hydra's own parser and assert it round-trips.
        from hydra.core.override_parser.overrides_parser import OverridesParser

        parser = OverridesParser.create()
        for value in ("/tmp/a,b", "prefix=tag", "/out/{run}/x", "it's",
                      "plain/path"):
            tok = configurations._override_str("run.output_prefix", value)
            self.assertEqual(parser.parse_overrides([tok])[0].value(), value)
        # None -> null; non-string scalars stay unquoted (keep their type).
        self.assertEqual(configurations._override_str("run.output_averages", None),
                         "run.output_averages=null")
        self.assertEqual(configurations._override_str("run.total_time", 10),
                         "run.total_time=10")

    def test_override_grammar_value_composes(self):
        # F2: the escape hatch survives a real compose, not just token parsing.
        cfg = configurations._compose(
            "speedy-t31",
            [configurations._override_str("run.output_prefix", "/tmp/a,b={c}=z")])
        self.assertEqual(cfg.run.output_prefix, "/tmp/a,b={c}=z")

    def test_duration_string_overrides_pass_through(self):
        # F3: Model.run parses duration strings ("1 day"/"12 hours") via
        # parse_duration_days, so load() must pass them through, not float()-cast
        # (which would ValueError and break door<->CLI equivalence).
        from jcm.date import parse_duration_days

        exp = configurations.load(
            "speedy-t31",
            **{"terrain": "aquaplanet", "forcing": "default",
               "run.total_time": "1 day", "run.save_interval": "12 hours"})
        self.assertEqual(exp.run_kwargs["total_time"], "1 day")
        self.assertEqual(exp.run_kwargs["save_interval"], "12 hours")
        self.assertEqual(parse_duration_days(exp.run_kwargs["total_time"]), 1.0)
        self.assertAlmostEqual(
            parse_duration_days(exp.run_kwargs["save_interval"]), 0.5)

    def test_end_time_override_passes_through(self):
        exp = configurations.load(
            "speedy-t31",
            **{"terrain": "aquaplanet", "forcing": "default",
               "run.total_time": None, "run.end_time": "2001-01-01"})
        self.assertIsNone(exp.run_kwargs["total_time"])
        self.assertEqual(exp.run_kwargs["end_time"], "2001-01-01")

    def test_module_imports_no_hydra_or_omegaconf_at_top_level(self):
        # The door's whole point: a caller (this file) never imports hydra.
        tree = ast.parse(Path(__file__).read_text())
        banned = {"hydra", "omegaconf"}
        top_level = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_level += [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level.append(node.module.split(".")[0])
        self.assertFalse(banned & set(top_level),
                         f"top-level imports leak hydra/omegaconf: {top_level}")


_TINY = {"terrain": "aquaplanet", "forcing": "default",
         "run.total_time": 1.0, "run.save_interval": 1.0}


class TestFromConfig(unittest.TestCase):
    """``from_config``: the engine ``load`` is a thin adapter over."""

    def test_load_is_compose_then_from_config(self):
        exp = configurations.load("speedy-t31", **_TINY)
        cfg = configurations._compose(
            "speedy-t31", [configurations._override_str(k, v)
                           for k, v in _TINY.items()])
        for source in (cfg, exp.config):          # DictConfig and plain dict
            again = configurations.from_config(source, name="speedy-t31")
            self.assertEqual(again.name, exp.name)
            self.assertEqual(again.config, exp.config)
            self.assertEqual(_term_names(again.model), _term_names(exp.model))
            self.assertEqual(
                {k: v for k, v in again.run_kwargs.items() if k != "forcing"},
                {k: v for k, v in exp.run_kwargs.items() if k != "forcing"})
            jax.tree_util.tree_map(np.testing.assert_array_equal,
                                   again.forcing, exp.forcing)

    def test_input_config_is_not_modified(self):
        import copy
        cfg = copy.deepcopy(configurations.load("speedy-t31", **_TINY).config)
        before = copy.deepcopy(cfg)
        configurations.from_config(cfg)
        self.assertEqual(cfg, before)

    def test_default_name_and_extra_sections_are_kept(self):
        cfg = dict(configurations.load("speedy-t31", **_TINY).config)
        cfg["coupler"] = {"anything": [1, 2]}      # a downstream's own group
        exp = configurations.from_config(cfg)
        self.assertEqual(exp.name, "custom")
        self.assertEqual(exp.config["coupler"], {"anything": [1, 2]})

    def test_missing_required_keys_fail_clearly(self):
        cfg = dict(configurations.load("speedy-t31", **_TINY).config)
        cfg.pop("terrain")
        cfg["run"] = {k: v for k, v in cfg["run"].items() if k != "total_time"}
        with self.assertRaisesRegex(ValueError, "terrain.*run.total_time \\(or run.end_time\\)"):
            configurations.from_config(cfg)

    def test_process_global_steps_are_opt_in(self):
        import logging
        cfg = dict(configurations.load("speedy-t31", **_TINY).config)
        cfg["run"] = {**cfg["run"], "log_level": "ERROR"}
        logger = logging.getLogger("jcm")
        saved = logger.level
        try:
            logger.setLevel(logging.DEBUG)
            with mock.patch.object(runners, "maybe_enable_compilation_cache") as cache:
                configurations.from_config(cfg)
                self.assertEqual(logger.level, logging.DEBUG)
                cache.assert_not_called()
                configurations.from_config(
                    cfg, apply_log_level=True, enable_compilation_cache=True)
                self.assertEqual(logger.level, logging.ERROR)
                cache.assert_called_once_with()
        finally:
            logger.setLevel(saved)

    def test_private_names_remain_aliases(self):
        self.assertIs(runners._apply_log_level, runners.apply_log_level)

    def test_extra_config_dir_composes_with_jcm_groups(self):
        import tempfile

        # A directory name with a space and a comma: both are ordinary in
        # paths and both would break a percent-encoded or unquoted entry.
        with tempfile.TemporaryDirectory(suffix=" my, conf") as tmp:
            (Path(tmp) / "configuration").mkdir()
            (Path(tmp) / "configuration" / "my-overlay.yaml").write_text(
                "# @package _global_\n"
                "defaults:\n"
                "  - override /physics: speedy\n"
                "  - override /grid: speedy_t31_l8\n"
                "  - override /terrain: aquaplanet\n"
                "  - override /forcing: default\n"
                "coupler: {tag: mine}\n")
            exp = configurations.load("my-overlay", extra_config_dir=tmp,
                                      **{"run.total_time": 1.0,
                                         "run.save_interval": 1.0})
        self.assertEqual(exp.name, "my-overlay")
        self.assertEqual(exp.config["coupler"], {"tag": "mine"})
        self.assertEqual(exp.config["grid"]["spectral_truncation"], 31)

    def test_nudging_target_comes_back_host_resident(self):
        # The door hands ``Model.run`` the whole target as numpy leaves (the
        # device only ever sees a ``window_forcing`` window); a synthetic
        # target stands in for the ERA5 download.
        from jcm.nudging import NudgingTarget
        dev = jnp.ones((8, 96, 48), jnp.float32)
        target = NudgingTarget(u_wind=dev, v_wind=dev, temperature=dev)
        with mock.patch("jcm.data.era5.nudging_target", return_value=target):
            exp = configurations.load("speedy-t31", nudging="era5", **_TINY)
        self.assertIsInstance(exp.forcing.nudging_target.u_wind, np.ndarray)
        self.assertIs(exp.run_kwargs["forcing"], exp.forcing)


# The coupler config a downstream Hydra app writes: it reaches jcm's groups
# through ``pkg://jcm.config`` and mounts them under its own ``atmosphere`` node
# (selecting each jcm group by name), so a re-rooted recipe has targets to
# override. This is exactly how JAX-ESM composes the atmosphere component.
_FOREIGN_COUPLER_CONFIG = """\
defaults:
  - _self_
  - physics@atmosphere.physics: speedy
  - grid@atmosphere.grid: speedy_t31_l8
  - dycore@atmosphere.dycore: dinosaur
  - run@atmosphere.run: default
  - init@atmosphere.init: isothermal
  - terrain@atmosphere.terrain: aquaplanet
  - forcing@atmosphere.forcing: default
  - nudging@atmosphere.nudging: none
  - diffusion@atmosphere.diffusion: default

hydra:
  searchpath:
    - pkg://jcm.config

coupler:
  name: demo
"""


class TestPackagedConfigSearchpath(unittest.TestCase):
    """#757 contract: ``jcm/config`` is a public packaged Hydra tree a *foreign*
    app composes via ``hydra.searchpath: [pkg://jcm.config]``, and the recipe
    yamls' ``# @package _global_`` + absolute ``override /<group>`` style lets
    ``+configuration@<node>=<name>`` re-root a whole validated configuration
    under that node. A refactor breaking either property fails here, not in a
    downstream release.
    """

    def test_foreign_app_reroots_configuration_via_pkg_searchpath(self):
        # hydra/omegaconf stay lazy so this file's top level remains hydra-free
        # (guarded by test_module_imports_no_hydra_or_omegaconf_at_top_level).
        import importlib.resources as resources
        import tempfile

        from hydra import compose, initialize_config_dir

        # pkg://jcm.config must resolve to the tree under test; a shadowing
        # sibling editable install (a multi-checkout dev-box artifact) points it
        # at a different tree, so skip rather than assert against the wrong one.
        served = {p.name for p in resources.files("jcm.config").iterdir()}
        if "configuration" not in served:
            self.skipTest("pkg://jcm.config resolves to a shadowing install")

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "config.yaml").write_text(_FOREIGN_COUPLER_CONFIG)
            with initialize_config_dir(version_base=None, config_dir=d):
                cfg = compose(config_name="config",
                              overrides=["+configuration@atmosphere=speedy-t31"],
                              return_hydra_config=True)

        # The coupler's own top-level schema survives the jcm composition.
        self.assertEqual(cfg.coupler.name, "demo")
        # Re-rooting landed the whole speedy-t31 recipe under `atmosphere`: its
        # grid, 30-min step, and terrain/forcing file overrides all nest there.
        atm = cfg.atmosphere
        self.assertEqual(atm.grid.layers, 8)
        self.assertEqual(atm.grid.vertical, "speedy")
        self.assertEqual(atm.run.time_step, 30)
        self.assertEqual(atm.terrain.file, "hf://bundles/t63/terrain.nc")
        self.assertEqual(atm.forcing.file, "hf://bundles/t63/forcing_pd.nc")
        # The searchpath served the jcm groups by name and the recipe re-rooted:
        # the physics preset, grid and the recipe choice all report under it.
        choices = cfg.hydra.runtime.choices
        self.assertEqual(choices["physics@atmosphere.physics"], "speedy")
        self.assertEqual(choices["grid@atmosphere.grid"], "speedy_t31_l8")
        self.assertEqual(choices["configuration@atmosphere"], "speedy-t31")


def _patched_engine(shape):
    """Network-free stand-ins so both doors traverse the same patched engine.

    Terrain is forced to aquaplanet (identical for both builds, so model
    equivalence is unaffected) because the forcing ``open_dataset`` stub
    would otherwise starve the terrain load. The bundled CAM land-cover
    inventory stays real: its construction is part of the JAM recipe.
    """
    real_open_dataset = xr.open_dataset

    def open_forcing_stub(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).name == "cam_landuse.nc":
            return real_open_dataset(path, *args, **kwargs)
        return xr.Dataset()

    base = ForcingData.zeros(shape)
    return [
        # Engine-side resolvers: both doors run through forcing_assembly, so
        # one patch there reaches each build identically.
        mock.patch.object(forcing_assembly, "_resolve_data_path",
                          side_effect=lambda p: p),
        mock.patch.object(forcing_assembly, "_resolve_auto_ozone",
                          return_value=None),
        mock.patch.object(runners, "build_terrain",
                          side_effect=lambda cfg, c: TerrainData.aquaplanet(c)),
        mock.patch.object(ForcingData, "from_file", return_value=base),
        mock.patch("xarray.open_dataset", side_effect=open_forcing_stub),
        mock.patch("jcm.forcing.read_anthropogenic_emissions",
                   return_value={"emis_so2_ant": jnp.ones(shape)}),
        mock.patch("jcm.forcing.read_prescribed_aerosol_emissions",
                   return_value=None),
        mock.patch("jcm.forcing.validate_emissions_grid"),
        mock.patch("jcm.forcing.read_dms_seawater", return_value=jnp.ones(shape)),
        mock.patch("jcm.forcing.read_dust_source", return_value=jnp.ones(shape)),
        mock.patch("jcm.forcing.read_dust_preferential",
                   return_value=jnp.ones(shape)),
        mock.patch("jcm.forcing.read_dust_soil_types",
                   return_value={"type2": jnp.ones(shape)}),
        mock.patch("jcm.forcing.read_dust_regions", return_value=jnp.ones(shape)),
        mock.patch("jcm.forcing.read_dust_roughness", return_value=jnp.ones(shape)),
        mock.patch("jcm.forcing.read_dust_msg_source", return_value=jnp.ones(shape)),
        mock.patch("jcm.forcing.read_volcanic_emissions",
                   return_value={"degassing_flux": jnp.ones((1, 1))}),
        mock.patch("jcm.forcing.read_oxidant_vmr",
                   return_value={"oh": jnp.ones((1, *shape))}),
        mock.patch("jcm.forcing.validate_oxidant_levels"),
        # The 1M/2M presets compose the MACv2 natural background, whose
        # bundle (forcing.natural_aerosol_file=auto) would likewise be read
        # through the stubbed open_dataset and come back empty.
        mock.patch("jcm.forcing.read_natural_aerosol",
                   return_value={"aod_sw_coarse": jnp.ones((12, 14, *shape))}),
        # The ECHAM presets' default land is SLIM, whose property file
        # (forcing.slim_file=auto) would be read through the stubbed
        # open_dataset above and come back empty.
        mock.patch("jcm.physics.surface.slim.properties.read_slim_properties",
                   return_value={name: jnp.ones(shape) for name in
                                 slim_properties.MONTHLY_FIELDS
                                 + slim_properties.STATIC_FIELDS}),
    ]


@pytest.mark.slow
class TestConfigurationsAcceptance(unittest.TestCase):
    """#751 acceptance: the Python door reproduces the CLI composition."""

    def setUp(self):
        # JAM's mam4 term flips jax_enable_x64 on at construction; snapshot the
        # flag so tearDown restores jcm's default float32 for sibling tests.
        self._x64 = jax.config.read("jax_enable_x64")

    def tearDown(self):
        jax.config.update("jax_enable_x64", self._x64)

    def _assert_door_matches_cli(self, name, overrides=None):
        """Both doors build the same patched engine; assert they agree."""
        coords = _t63l47_coords()
        shape = tuple(int(x) for x in coords.horizontal.nodal_shape)
        with contextlib.ExitStack() as stack:
            for p in _patched_engine(shape):
                stack.enter_context(p)
            overrides = dict(overrides or {})
            exp = configurations.load(name, **overrides)
            # The CLI composition, built through the same runners the door uses.
            cfg = configurations._compose(
                name, [f"{k}={v}" for k, v in overrides.items()])
            ref_model = runners.build_model(cfg)
            ref_forcing = runners.build_forcing(
                cfg, ref_model.coords,
                dycore=getattr(ref_model, "dycore", None))

        # Model equivalence: same coords, physics term names, and timestep.
        self.assertEqual(exp.model.coords.nodal_shape, ref_model.coords.nodal_shape)
        self.assertEqual(_term_names(exp.model), _term_names(ref_model))
        self.assertEqual(float(exp.model.dt_si.m), float(ref_model.dt_si.m))
        # Forcing equivalence: pytree-equal leaf for leaf.
        la = jax.tree_util.tree_leaves(exp.forcing)
        lb = jax.tree_util.tree_leaves(ref_forcing)
        self.assertEqual(len(la), len(lb))
        for x, y in zip(la, lb):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        # The jw recipe's init is applied, ready for model.run(**run_kwargs).
        self.assertIn("initial_state", exp.run_kwargs)

    def test_rrtmgp_load_equivalent_to_cli_composition(self):
        # No-optional-deps sibling so door<->CLI equivalence keeps running in CI
        # (the JAM variant below skips there without the mam4-jax extra).
        self._assert_door_matches_cli("t63-echam-rrtmgp")

    @pytest.mark.requires_extra("mam4")
    def test_jam_load_equivalent_to_cli_composition(self):
        # JAM composes the optional mam4-jax microphysics, so this runs where
        # the GPL extra is installed (the extras-tests CI job) and skips in the
        # default jobs, which install none.
        self._assert_door_matches_cli("t63-echam-jam-mam4")

    @pytest.mark.requires_extra("m7")
    def test_jam_m7_load_equivalent_to_cli_composition(self):
        # The echam-jam-m7 preset composes the optional m7-jax core (#1017).
        # Its default nsnucl=2 reads HAM's nucleation tables (the mirror, or
        # $HAM_INPUT_DIR), and this test stubs xarray.open_dataset for the
        # whole engine, so it
        # composes the documented data-free variant (binary nucleation, jcm's
        # own Mie tables) - equivalence of the two doors is what is tested.
        # forcing.dust_msg_file stays at the shipped "auto": the staged MSG
        # bundle resolves offline and read_dust_msg_source is mocked above.
        with mock.patch.dict(os.environ):
            os.environ.pop("HAM_INPUT_DIR", None)
            self._assert_door_matches_cli(
                "t63-echam-jam",
                {"physics.jam_microphysics_options.nucleation_scheme": 1})

    @pytest.mark.requires_extra("m7")
    def test_jam_m7_kappa_and_coating_overrides_reach_the_core(self):
        """The M7 core's sulfate kappa and coating options are Hydra-settable.

        ``++physics.jam_microphysics_options.kappa_so4=X`` (sulfate kappa) and
        ``...n_so4_monolayers=X`` (ageing coating layers) merge into the
        preset's options mapping, which keeps ``nucleation_scheme`` as given.
        """
        import inspect

        from m7_jax.model import step_all_soa

        if {"sulfate_kappa", "so4_coating_threshold"} - set(
                inspect.signature(step_all_soa).parameters):
            # xfail, not skip: the extras job fails any skip of a marked test.
            pytest.xfail("step_all_soa has no sulfate_kappa/so4_coating_threshold yet")
        with mock.patch.dict(os.environ):
            os.environ.pop("HAM_INPUT_DIR", None)
            cfg = configurations._compose(
                "t63-echam-jam",
                ["physics.jam_microphysics_options.nucleation_scheme=1",
                 "++physics.jam_microphysics_options.kappa_so4=0.45",
                 "++physics.jam_microphysics_options.n_so4_monolayers=2.5"])
            physics = runners.build_physics(cfg, _t63l47_coords())
        core = next(t for t in physics.terms if t.name == "jam_m7_jax_microphysics")
        self.assertEqual(core._sulfate_kwargs,
                         {"sulfate_kappa": 0.45, "so4_coating_threshold": 2.5})
        self.assertEqual(core._options["nucleation_scheme"], 1)

    @pytest.mark.requires_extra("m7")
    def test_jam_m7_preset_carries_its_reference_settings(self):
        """The preset builds HAM's switches, not the MAM4 calibrations.

        Sea salt, dust, activation, wet removal and warm autoconversion carry
        this population's own calibration on the SLIM land (1.85 on HAM's Long
        source, 1.157 on its dust thresholds, ``w_sigma_min`` 0.0499, one
        wet-removal scale of 1.587, ``ccraut`` 19.8; the values and their fit
        are in docs/source/design/jam_aerosol_retune.md, "The structural
        refit"), not the MAM4 configuration's (SEASALT_SCALE_DEFAULT,
        NDUSCALE_JCM_T63_SCALE, the CloudParams2M default), wet deposition is
        the full nwetdep=3 scheme with the corrected cdroprad(6) = 30 um axis,
        cirrus is nic_cirrus=2, and the convection carries HAM's pair for this
        pairing (``cprcon`` 9e-4, ``entrpen`` 2e-4).
        """
        cfg = configurations._compose(
            "t63-echam-jam",
            ["physics.jam_microphysics_options.nucleation_scheme=1"])
        with mock.patch.dict(os.environ):
            os.environ.pop("HAM_INPUT_DIR", None)
            physics = runners.build_physics(cfg, _t63l47_coords())

        def term(name):
            return next(t for t in physics.terms if t.name == name)

        def params(name):
            return term(name).params.get_value()

        self.assertAlmostEqual(
            float(params("jam_seasalt_emissions").scale), 1.85040662, places=6)
        # DustEmissions keeps its preset as (ndust, nudged, nduscale_scale):
        # HAM's ndust=5 with jcm's MAM4 multiplier off.
        self.assertEqual(term("jam_dust_emissions")._preset[0], 5)
        self.assertAlmostEqual(
            float(term("jam_dust_emissions")._preset[2]), 1.1574521, places=6)
        self.assertAlmostEqual(
            float(params("ham_activation").w_sigma_min), 0.049941278, places=7)
        wet = term("jam_wet_deposition")
        self.assertEqual(wet.scheme, "ham")
        self.assertEqual(wet._incloud_impaction, "ham")
        self.assertEqual(wet._below_cloud_lookup, "ham")
        for value in (params("jam_wet_deposition").incloud_scale,
                      params("jam_wet_deposition").impact_scale,
                      params("convective_tracer_transport").conv_scav_scale):
            self.assertAlmostEqual(float(value), 1.5868195, places=6)
        cloud = next(t for t in physics.terms
                     if hasattr(t, "params")
                     and hasattr(t.params.get_value(), "nic_cirrus"))
        self.assertEqual(cloud.params.get_value().nic_cirrus, 2)
        self.assertAlmostEqual(
            float(cloud.params.get_value().ccraut), 19.8456116, places=5)
        self.assertEqual(float(cloud.params.get_value().cdnc_min_fixed), 10.0)
        conv = next(t for t in physics.terms
                    if hasattr(t, "params")
                    and hasattr(t.params.get_value(), "cprcon"))
        self.assertAlmostEqual(float(conv.params.get_value().cprcon), 9e-4, places=9)
        self.assertAlmostEqual(float(conv.params.get_value().entrpen), 2e-4, places=9)


@pytest.mark.slow
class TestConfigurationsSmoke(unittest.TestCase):
    def test_end_time_run_kwargs_stop_at_configured_endpoint(self):
        exp = configurations.load(
            "speedy-t31",
            **{"terrain": "aquaplanet", "forcing": "default",
               "run.total_time": None,
               "run.end_time": "2000-01-01T00:30:00",
               "run.save_interval": "30 minutes"})
        ds = exp.model.run(**exp.run_kwargs).to_xarray()
        self.assertEqual(ds.time.values[-1],
                         np.datetime64("2000-01-01T00:30:00"))
        self.assertTrue(bool(np.isfinite(ds.temperature.values).all()))

    def test_speedy_run_kwargs_produce_finite_output(self):
        # No mocks: SPEEDY needs no network. Run one save interval and confirm
        # model.run accepts **run_kwargs and yields finite output.
        exp = configurations.load(
            "speedy-t31", **{"terrain": "aquaplanet", "forcing": "default",
                             "run.total_time": 1.0, "run.save_interval": 1.0})
        preds = exp.model.run(**exp.run_kwargs)
        ds = preds.to_xarray()
        self.assertTrue(bool(np.isfinite(ds.temperature.values).all()))


# ---------------------------------------------------------------------------
# #884: every shipped configuration declares or manifest-resolves its alignment
# ---------------------------------------------------------------------------

#: (value key, align key, transient mode) for every time-resolved forcing input
#: that goes through :func:`jcm.forcing.resolve_align`.
_ALIGNED_INPUTS = (
    ("file", "align", "by_date"),
    ("ozone_file", "ozone_align", "by_date_interp"),
    ("emissions_file", "emissions_align", "by_date"),
    ("oxidants_file", "oxidants_align", "by_date"),
)


def _aligned_specs(forcing_cfg):
    """Yield ``(key, spec, paths, transient)`` for each configured input.

    ``auto`` input VALUES resolve to the key's manifest ``auto`` product at
    build time; its path template stands in for the fetched file (only the
    template decides the kind), so this needs no network.
    """
    from jcm.data import mirror_manifest as mm
    man = mm.load_manifest()
    for key, align_key, transient in _ALIGNED_INPUTS:
        if key == "file" and forcing_cfg.get("kind") != "from_file":
            continue
        value = forcing_cfg.get(key, None)
        if value in (None, "", "null", "none", "analytic"):
            continue
        if value == "auto":
            product = mm.product_for_key(man, key)
            value = "hf://" + mm.product(man, product)["path"].replace(
                "{grid}", "t63").replace("{nlev}", "47")
        values = list(value) if not isinstance(value, str) else [value]
        spec = forcing_cfg.get(align_key, "auto")
        specs = (list(spec) if not isinstance(spec, str) else
                 [spec] * len(values))
        for v, sp in zip(values, specs):
            yield key, str(sp), v, transient


@pytest.mark.parametrize("preset", [None, "amip", "era5"])
@pytest.mark.parametrize("name", sorted(configurations.available()))
def test_shipped_configuration_time_alignment_resolves(name, preset):
    """No shipped configuration (alone, or with a transient forcing preset)
    reaches the #884 "auto cannot resolve" error: each time-resolved input is
    either a manifest product or declares its mode.
    """
    from jcm.forcing import resolve_align
    overrides = [] if preset is None else [f"forcing={preset}",
                                           "forcing.years=[2000,2000]"]
    cfg = configurations._compose(name, overrides)
    checked = 0
    for key, spec, value, transient in _aligned_specs(cfg.forcing):
        resolve_align(spec, paths=value, config_key=f"forcing.{key}",
                      transient=transient)
        checked += 1
    assert checked >= 1, f"{name}: no time-resolved input was checked"


if __name__ == "__main__":
    unittest.main()
