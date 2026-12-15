"""Unit tests for ``jcm.runners`` and the Hydra config groups.

Verifies that each config-group combination resolves to a sensible model and
that a short integration step runs without raising. Kept deliberately cheap
so it can run in the regular pytest sweep — we do not test the full ECHAM
T85x47 grid here.
"""

import logging
import os
import types
import unittest
from pathlib import Path
from unittest import mock

import jax
import numpy as np
import pytest
import xarray as xr
from hydra import compose, initialize_config_dir

# Path/auto resolution lives in the forcing-side engine; tests stub it THERE
# so the stub reaches every caller (both doors + the pySES branch internals).
from jcm import forcing_assembly
from jcm.physics.aerosol.jam.emissions.seasalt import SEASALT_SCALE_DEFAULT
from jcm.runners import (
    build_coords,
    build_diffusion,
    build_model,
    build_physics,
    build_terrain,
    build_tracer_filter,
    configure_host_device_count,
    guard_emulator_ghg_forcing,
    resolve_effective_time_step_seconds,
    run,
)


CONFIG_DIR = str(Path(__file__).parent / "config")


#: A stand-in ``(dataset, states)`` for ``_load_states_from_cfg``: one state
#: (so no time axis is needed) with the leading-axis shape the runner reads.
_ONE_STATE_FILE = (xr.Dataset(), types.SimpleNamespace(u_wind=np.zeros((1,))))


def _compose(overrides=None):
    overrides = overrides or []
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        return compose(config_name="config", overrides=overrides)


# The four prescribed-emission keys default to ``auto`` (the per-grid HF bundle
# when a JAM package is active — issue #640). Emission-path unit tests run
# offline on grids the mirror does not carry, so they null the keys they don't
# provide to stay hermetic; a specific ``forcing.<key>=<path>`` listed *after*
# these wins. Prepend with ``[*_NULL_EMISSIONS, ...]``.
_NULL_EMISSIONS = (
    "forcing.emissions_file=null", "forcing.dms_file=null",
    "forcing.dust_file=null", "forcing.oxidants_file=null",
    "forcing.volcanic_file=null",
)


class TestEffectiveTimeStepResolution(unittest.TestCase):
    """One config/model contract supplies every runner timestep (#801)."""

    def test_built_model_takes_precedence_over_an_explicit_config_value(self):
        """A built integrator is authoritative; the config cannot outvote it.

        A diagnostic that quoted the config value here would describe a run
        that is not happening — the pySES failure mode of #801.
        """
        import types

        cfg = _compose(["run.time_step=7.5"])
        model = types.SimpleNamespace(
            dt_si=types.SimpleNamespace(m=1800.0),
        )
        self.assertEqual(
            resolve_effective_time_step_seconds(cfg, model), 1800.0,
        )

    def test_explicit_minutes_used_when_nothing_is_built(self):
        cfg = _compose(["run.time_step=7.5"])
        self.assertEqual(resolve_effective_time_step_seconds(cfg), 450.0)

    def test_null_falls_back_to_the_pyses_dycore_group(self):
        """The pySES group owns its step, so no build is needed to read it."""
        cfg = _compose(["dycore=pyses_ne30l47", "run.time_step=null"])
        self.assertEqual(resolve_effective_time_step_seconds(cfg), 900.0)

    def test_null_does_not_read_dt_seconds_from_a_dinosaur_config(self):
        """The dinosaur group derives dt_seconds FROM run.time_step.

        Treating it as an independent owner would resolve a stale number, so
        the fallback is gated on the backend that genuinely owns its step.
        """
        from omegaconf import open_dict

        cfg = _compose(["run.time_step=null"])
        with open_dict(cfg):
            cfg.dycore.dt_seconds = 4242.0
        with self.assertRaises(ValueError):
            resolve_effective_time_step_seconds(cfg)

    def test_explicit_zero_is_not_treated_as_delegation(self):
        cfg = _compose(["run.time_step=0"])
        self.assertEqual(resolve_effective_time_step_seconds(cfg), 0.0)

    def test_null_delegates_to_built_model(self):
        import types

        cfg = _compose(["run.time_step=null"])
        model = types.SimpleNamespace(
            dt_si=types.SimpleNamespace(m=1800.0),
        )
        self.assertEqual(
            resolve_effective_time_step_seconds(cfg, model), 1800.0,
        )

    def test_null_accepts_a_built_dycore(self):
        import types

        cfg = _compose(["run.time_step=null"])
        dycore = types.SimpleNamespace(dt_seconds=900.0)
        self.assertEqual(
            resolve_effective_time_step_seconds(cfg, dycore), 900.0,
        )

    def test_null_without_an_owner_raises_a_contract_error(self):
        cfg = _compose(["run.time_step=null"])
        with self.assertRaisesRegex(ValueError, "owns a timestep"):
            resolve_effective_time_step_seconds(cfg)

    def _build_pyses_with_mocks(self, cfg):
        from jcm.runners import _build_pyses_model

        physics = mock.MagicMock()
        physics.required_tracers.return_value = ()
        dycore = mock.MagicMock()
        dycore.dt_seconds = 900.0
        expected = object()

        with mock.patch("jcm.runners.build_physics", return_value=physics), \
                mock.patch(
                    "jcm.dycore.pyses.PysesCamSEDycore",
                    return_value=dycore,
                ), \
                mock.patch("jcm.runners._pyses_lid_sponge_term"), \
                mock.patch("jcm.runners.Model", return_value=expected) as model:
            result = _build_pyses_model(cfg)
        self.assertIs(result, expected)
        return model

    def test_pyses_never_forwards_a_runner_timestep_to_model(self):
        """The dycore owns the step; run.time_step must not veto the build.

        ``run/default.yaml`` sets 12 minutes, so forwarding it would make
        ``dycore=pyses_ne30l47`` fail construction unless the user also
        selected ``run=pyses_year`` — a value they never chose overriding the
        group that owns it.
        """
        for overrides in (
            ["dycore=pyses_ne30l47"],                      # default run group
            ["dycore=pyses_ne30l47", "run.time_step=30"],  # explicit conflict
            ["dycore=pyses_ne30l47", "run.time_step=null"],
        ):
            with self.subTest(overrides=overrides):
                model = self._build_pyses_with_mocks(_compose(overrides))
                self.assertNotIn("time_step", model.call_args.kwargs)

    def test_pyses_builds_the_model_physics_with_the_dycore_grid(self):
        """Both Hydra doors give the physics the grid the model runs on.

        The dycore needs the physics' tracer declarations, so the physics is
        built once without the grid for those, and the physics the model runs
        is built with ``dycore.coords``.
        """
        from jcm.runners import _build_pyses_model

        cfg = _compose(["dycore=pyses_ne30l47"])
        first = mock.MagicMock()
        first.required_tracers.return_value = ()
        on_grid = mock.MagicMock()
        dycore = mock.MagicMock()
        dycore.dt_seconds = 900.0
        with mock.patch("jcm.runners.build_physics",
                        side_effect=[first, on_grid]) as build, \
                mock.patch("jcm.dycore.pyses.PysesCamSEDycore",
                           return_value=dycore), \
                mock.patch("jcm.runners._pyses_lid_sponge_term"), \
                mock.patch("jcm.runners.Model") as model:
            _build_pyses_model(cfg)
        self.assertEqual(build.call_count, 2)
        self.assertEqual(build.call_args_list[0].args, (cfg,))
        self.assertEqual(build.call_args_list[1].args, (cfg, dycore.coords))
        # The model runs the grid-built physics (plus the lid sponge), never
        # the tracer-declaration build.
        on_grid.__add__.assert_called_once()
        first.__add__.assert_not_called()
        self.assertIs(model.call_args.kwargs["physics"],
                      on_grid.__add__.return_value)

    def test_pyses_warns_when_the_runner_value_disagrees(self):
        """A conflicting value is ignored loudly, not silently."""
        cfg = _compose(["dycore=pyses_ne30l47", "run.time_step=30"])
        with self.assertLogs("jcm.runners", level="WARNING") as logs:
            self._build_pyses_with_mocks(cfg)
        joined = "\n".join(logs.output)
        self.assertIn("pySES owns the timestep", joined)
        self.assertIn("900.0", joined)

    def test_pyses_is_quiet_when_the_runner_value_agrees(self):
        cfg = _compose(["dycore=pyses_ne30l47", "run.time_step=15"])
        with mock.patch("jcm.runners.logger") as log:
            self._build_pyses_with_mocks(cfg)
        log.warning.assert_not_called()


class TestTracerPositivityResolution(unittest.TestCase):
    """``diffusion.tracer_positivity`` resolution in build_tracer_filter.

    ``auto`` (the default) turns the mass-conserving positivity filter on only
    when the physics advects prognostic aerosol tracers (aerosol_module==jam),
    so aerosol-emission runs get the ringing fix by default while non-aerosol
    runs stay bit-identical; explicit true/false always wins.
    """

    def test_auto_on_for_prognostic_aerosol(self):
        self.assertIsNotNone(build_tracer_filter(_compose(["physics=echam-jam"])))

    def test_echam_jam_declares_the_wet_scavenging_lookups(self):
        """The HAM lookup selectors override without Hydra's ``+`` syntax."""
        for preset in ("echam-jam", "echam-jam-m7"):
            cfg = _compose([f"physics={preset}",
                            "physics.jam_below_cloud_lookup=ham_r7492",
                            "physics.jam_incloud_impaction=ham_r7492"])
            self.assertEqual(cfg.physics.jam_below_cloud_lookup, "ham_r7492")
            self.assertEqual(cfg.physics.jam_incloud_impaction, "ham_r7492")

    def test_auto_off_for_diagnostic_aerosol(self):
        # echam term-list preset uses diagnostic MACv2-SP → no advected aerosol.
        self.assertIsNone(build_tracer_filter(_compose(["physics=echam"])))

    def test_auto_off_without_aerosol(self):
        self.assertIsNone(build_tracer_filter(_compose(["physics=held_suarez"])))

    def test_explicit_false_overrides_auto(self):
        self.assertIsNone(build_tracer_filter(
            _compose(["physics=echam-jam", "diffusion.tracer_positivity=false"])))

    def test_explicit_true_overrides_auto(self):
        self.assertIsNotNone(build_tracer_filter(
            _compose(["physics=echam", "diffusion.tracer_positivity=true"])))


class TestAdvectionResolution(unittest.TestCase):
    """``dycore.advection`` reaches the dinosaur dycore through build_model.

    ``null`` (the default) lets the physics decide — SPEEDY declares the
    Eulerian core; everything else resolves semi-Lagrangian — and an explicit
    value wins (an explicit Eulerian with tracer-carrying physics only warns,
    #521). Aquaplanet/default forcing keeps the builds offline.
    """

    _OFFLINE = ["terrain=aquaplanet", "forcing=default"]

    def _advection(self, overrides):
        return build_model(_compose([*self._OFFLINE, *overrides])).dycore.advection

    def test_default_config_is_null(self):
        self.assertIsNone(_compose().dycore.advection)

    def test_speedy_resolves_eulerian(self):
        self.assertEqual(self._advection(["physics=speedy"]), "eulerian")

    def test_explicit_semi_lagrangian_wins_for_speedy(self):
        self.assertEqual(
            self._advection(["physics=speedy", "dycore.advection=semi_lagrangian"]),
            "semi_lagrangian")

    def test_held_suarez_resolves_semi_lagrangian(self):
        self.assertEqual(self._advection(["physics=held_suarez"]), "semi_lagrangian")

    def test_explicit_eulerian_warns_for_tracer_physics(self):
        with self.assertLogs("jcm.dycore.dinosaur.dycore", "WARNING"):
            self.assertEqual(
                self._advection(["physics=echam", "dycore.advection=eulerian"]),
                "eulerian")


class TestSlTransportOptions(unittest.TestCase):
    """The dycore group's SL transport options reach dinosaur through build_model.

    ``dycore.sl_vertical_interpolation`` (null = the dycore default, cubic),
    ``dycore.humidity_mass_fixer`` (default on) and ``dycore.local_mass_fixer``
    (default on) govern the water/tracer budget of the semi-Lagrangian step;
    see docs/source/design/tracer_mass_conservation.md. Held–Suarez resolves
    semi-Lagrangian; aquaplanet/default forcing keeps the builds offline.
    """

    _OFFLINE = ["terrain=aquaplanet", "forcing=default", "physics=held_suarez"]

    def _dycore(self, overrides=()):
        return build_model(_compose([*self._OFFLINE, *overrides])).dycore

    def test_default_is_cubic_with_the_humidity_fixer(self):
        dycore = self._dycore()
        self.assertEqual(dycore.primitive.vertical_interpolation_order, "cubic")
        self.assertTrue(dycore.humidity_mass_fixer)
        self.assertTrue(dycore.local_mass_fixer)

    def test_linear_reaches_the_primitive(self):
        dycore = self._dycore(["dycore.sl_vertical_interpolation=linear"])
        self.assertEqual(dycore.primitive.vertical_interpolation_order, "linear")

    def test_the_humidity_fixer_can_be_switched_off(self):
        dycore = self._dycore(["dycore.humidity_mass_fixer=false"])
        self.assertFalse(dycore.humidity_mass_fixer)

    def test_the_local_mass_fixer_can_be_switched_off(self):
        dycore = self._dycore(["dycore.local_mass_fixer=false"])
        self.assertFalse(dycore.local_mass_fixer)
        # local_mass_fixer is read at _build_transport() time (#1062), unlike
        # humidity_mass_fixer which the step() wrapper reads every step: the
        # door must actually reach the primitive's own flag, not just the
        # dycore-level property.
        self.assertFalse(dycore.primitive.local_mass_fixer)

    def test_an_unknown_order_is_rejected(self):
        with self.assertRaises(ValueError):
            self._dycore(["dycore.sl_vertical_interpolation=quintic"])

    def test_departure_iterations_default_is_dinosaurs(self):
        dycore = self._dycore()
        self.assertEqual(dycore.primitive.departure_iterations, 1)
        self.assertEqual(dycore._sl_options["departure_iterations"], 1)

    def test_departure_iterations_reaches_the_primitive(self):
        dycore = self._dycore(["dycore.sl_departure_iterations=3"])
        self.assertEqual(dycore.primitive.departure_iterations, 3)

    def test_invalid_departure_iterations_are_rejected(self):
        for bad in ("0", "-2", "1.5", "true", "abc"):
            with self.subTest(bad=bad), self.assertRaisesRegex(
                    ValueError, "sl_departure_iterations"):
                self._dycore([f"dycore.sl_departure_iterations={bad}"])


class TestConfigComposition(unittest.TestCase):
    def test_default_compose(self):
        cfg = _compose()
        self.assertIn("speedy_convection", cfg.physics.terms)
        self.assertEqual(cfg.grid.vertical, "speedy")
        self.assertEqual(cfg.grid.layers, 8)
        self.assertEqual(cfg.run.time_step, 12)
        self.assertEqual(cfg.init.kind, "isothermal")
        self.assertEqual(cfg.terrain.kind, "aquaplanet")
        self.assertEqual(cfg.forcing.kind, "default")
        self.assertEqual(float(cfg.diffusion.scale), 1.0)

    def test_echam_compose(self):
        cfg = _compose([
            "physics=echam",
            "grid=echam_t42_l8_sigma",
        ])
        # The echam preset composes the ECHAM radiation (RRTMGP); the grey
        # two-stream is an idealized scheme, not ECHAM physics.
        self.assertIn("rrtmgp_radiation", cfg.physics.terms)
        self.assertNotIn("grey_two_stream_radiation", cfg.physics.terms)
        self.assertIn("tiedtke_convection", cfg.physics.terms)
        self.assertEqual(cfg.grid.vertical, "sigma")

    def test_held_suarez_compose(self):
        cfg = _compose([
            "physics=held_suarez",
            "grid=held_suarez_t31_l8",
        ])
        self.assertIn("held_suarez", cfg.physics.terms)

    def test_run_smoke_overrides(self):
        cfg = _compose(["run=smoke"])
        self.assertEqual(cfg.run.total_time, 1)
        self.assertEqual(cfg.run.save_interval, 1)

    def test_run_groups_share_one_schema(self):
        # ``run/default.yaml`` is the complete base schema and the other run
        # groups inherit it (``defaults: [default, _self_]``), so every run
        # group must expose exactly the same set of keys (#640 smell 3).
        keysets = {name: set(_compose([f"run={name}"]).run.keys())
                   for name in ("default", "longrun", "smoke", "pyses_year")}
        base = keysets["default"]
        for name, keys in keysets.items():
            self.assertEqual(keys, base, f"run={name} key set diverged")

    def test_run_key_override_needs_no_plus(self):
        # Because the schema is complete, formerly-per-group keys can be set on
        # any run group without a ``+`` (previously ``run=longrun`` had no
        # ``checkpoint_path`` and required ``+run.checkpoint_path=...``).
        cfg = _compose(["run=longrun", "run.checkpoint_path=/tmp/x.ckpt"])
        self.assertEqual(cfg.run.checkpoint_path, "/tmp/x.ckpt")
        # ``bail_on_unhealthy`` is now universal and defaults to the runner's
        # historical implicit default (True) on every group.
        self.assertTrue(cfg.run.bail_on_unhealthy)
        self.assertTrue(_compose(["run=default"]).run.bail_on_unhealthy)

    def test_init_jw_compose(self):
        cfg = _compose(["init=jw"])
        self.assertEqual(cfg.init.kind, "jw")

    def test_health_ceiling_defaults_and_override(self):
        # #1145: the health-gate ceilings default to values no validated
        # configuration trips, and are overridable like any other run key
        # (no ``+`` prefix needed, since ``run/default.yaml`` is the complete
        # schema).
        cfg = _compose(["run=default"])
        self.assertEqual(cfg.run.health.max_wind_speed, 250.0)
        self.assertEqual(cfg.run.health.max_temperature, 400.0)
        self.assertEqual(cfg.run.health.max_q_gkg, 100.0)
        cfg = _compose([
            "run.health.max_wind_speed=300.0",
            "run.health.max_temperature=null",
            "run.health.max_q_gkg=null",
        ])
        self.assertIsNone(cfg.run.health.max_q_gkg)
        self.assertEqual(cfg.run.health.max_wind_speed, 300.0)
        self.assertIsNone(cfg.run.health.max_temperature)


class TestConfigurationGroup(unittest.TestCase):
    """The ``configuration`` group promotes each validated benchmark preset to a
    first-class ``python -m jcm.main +configuration=<name>`` composition (#640
    smell 2), so users get a validated configuration instead of a cold start.
    """

    CONFIGURATION_DIR = Path(__file__).parent / "config" / "configuration"

    def _compose_hydra(self, name):
        # ``return_hydra_config`` exposes ``cfg.hydra.runtime.choices`` so we
        # can assert which group option each configuration selected.
        with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
            return compose(config_name="config",
                           overrides=[f"+configuration={name}"],
                           return_hydra_config=True)

    def test_every_configuration_composes(self):
        names = sorted(p.stem for p in self.CONFIGURATION_DIR.glob("*.yaml"))
        self.assertTrue(names, "configuration group is empty")
        for name in names:
            with self.subTest(configuration=name):
                cfg = self._compose_hydra(name)
                self.assertIn("physics", cfg.hydra.runtime.choices)
                # The run schema is complete, so ``time_step`` always exists.
                self.assertIn("time_step", cfg.run)

    def test_load_bearing_values(self):
        cases = {
            "speedy-t31": dict(physics="speedy", grid="speedy_t31_l8",
                               init="isothermal", run="default", time_step=30),
            "speedy-t42-l16": dict(physics="speedy", grid="speedy_t42_l16",
                                   init="isothermal", run="default",
                                   time_step=30),
            "t63-echam-jam": dict(physics="echam-jam-m7",
                                  grid="echam_t63_l47_hybrid", init="jw",
                                  run="longrun", time_step=12),
            "t63-echam-jam-mam4": dict(physics="echam-jam",
                                       grid="echam_t63_l47_hybrid", init="jw",
                                       run="longrun", time_step=12),
            "ma-t63-l95": dict(physics="echam-jam",
                               grid="echam_t63_l95_hybrid", init="jw",
                               run="longrun", time_step=12),
        }
        for name, want in cases.items():
            with self.subTest(configuration=name):
                cfg = self._compose_hydra(name)
                ch = cfg.hydra.runtime.choices
                self.assertEqual(ch["physics"], want["physics"])
                self.assertEqual(ch["grid"], want["grid"])
                self.assertEqual(cfg.init.kind, want["init"])
                self.assertEqual(ch["run"], want["run"])
                self.assertEqual(cfg.run.time_step, want["time_step"])
        # M7's memory ceiling on a 40 GB card: longrun's five daily saves per
        # chunk do not fit (t63-echam-jam.yaml).
        self.assertEqual(self._compose_hydra("t63-echam-jam").run.chunk_days, 1)

    def test_echam_configurations_use_dry_jw_and_sl_offcentering(self):
        # The L47 stability recipe: fully-dry JW init + SL off-centering.
        cfg = self._compose_hydra("t63-echam-rrtmgp")
        self.assertEqual(cfg.init.kind, "jw")
        self.assertEqual(cfg.init.rh, 0.0)
        self.assertEqual(cfg.sl_off_centering, 0.2)

    def test_pyses_configuration_keeps_isothermal_and_no_timestep(self):
        # pySES rejects the dinosaur JW init and adopts the dycore dt_seconds,
        # so its configurations override neither init nor run.time_step.
        cfg = self._compose_hydra("ma-ne30-l47")
        self.assertEqual(cfg.hydra.runtime.choices["dycore"], "pyses_ne30l47")
        self.assertEqual(cfg.init.kind, "isothermal")
        self.assertIsNone(cfg.run.time_step)

    # Every record the SPEEDY preset hands a term that carries the four stratosphere
    # fields; the shortwave term holds two (its own and the shared longwave record).
    _STRAT_HOLDERS = (
        ("speedy_forcing", "mod_radcon_params"),
        ("speedy_convection", "params"),
        ("speedy_clouds", "params"),
        ("speedy_shortwave_radiation", "sw_params"),
        ("speedy_shortwave_radiation", "mod_radcon_params"),
        ("speedy_downward_longwave", "mod_radcon_params"),
        ("speedy_surface_flux", "mod_radcon_params"),
        ("speedy_upward_longwave", "mod_radcon_params"),
        ("speedy_vertical_diffusion", "params"),
    )
    _STRAT_FIELDS = ("strat_sigma_tropical", "strat_sigma_polar",
                     "lat_tropical_deg", "lat_polar_deg")

    def _strat_values(self, overrides):
        by_name = {t.name: t for t in build_physics(_compose(overrides)).terms}
        return {
            (term, attr): tuple(
                float(getattr(getattr(by_name[term], attr).get_value(), f))
                for f in self._STRAT_FIELDS)
            for term, attr in self._STRAT_HOLDERS}

    def test_stratosphere_group_defaults_are_the_single_threshold(self):
        vals = self._strat_values(["physics=speedy"])
        self.assertEqual(set(vals.values()), {(float(np.float32(0.2)),) * 2 + (20.0, 50.0)})

    def test_stratosphere_group_feeds_every_holder(self):
        # One group of four keys reaches every record that carries the fields, so
        # the longwave's cooling and the shortwave's spreading cannot disagree.
        vals = self._strat_values([
            "physics=speedy", "physics.stratosphere.sigma_tropical=0.085",
            "physics.stratosphere.sigma_polar=0.25",
            "physics.stratosphere.lat_tropical_deg=15",
            "physics.stratosphere.lat_polar_deg=60"])
        self.assertEqual(len(vals), len(self._STRAT_HOLDERS))
        self.assertEqual(set(vals.values()),
                         {(float(np.float32(0.085)), 0.25, 15.0, 60.0)})

    def test_speedy_t42_l16_configuration(self):
        cfg = _compose(["+configuration=speedy-t42-l16"])
        self.assertEqual(cfg.grid.spectral_truncation, 42)
        self.assertEqual(cfg.grid.layers, 16)
        self.assertEqual(len(cfg.grid.sigma_half_levels), 17)
        self.assertEqual(cfg.run.time_step, 30)
        self.assertEqual(
            (cfg.physics.stratosphere.sigma_tropical,
             cfg.physics.stratosphere.sigma_polar,
             cfg.physics.stratosphere.lat_tropical_deg,
             cfg.physics.stratosphere.lat_polar_deg),
            (0.085, 0.2, 20.0, 50.0))
        # speedy-t31's fitted parameters are inherited unchanged.
        self.assertEqual(
            cfg.physics.terms.speedy_clouds.sw_params.refclr, 0.07588)

    def test_speedy_configuration_builds_model(self):
        # Cheap model-construction smoke on the smallest configuration. The big
        # JAM/pySES configurations are deliberately NOT built here (too expensive
        # and network-dependent); terrain/forcing are overridden to aquaplanet
        # so the build needs no boundary-file fetch.
        cfg = _compose(["+configuration=speedy-t31",
                        "terrain=aquaplanet", "forcing=default"])
        model = build_model(cfg)
        self.assertIsNotNone(model)



class TestBuilders(unittest.TestCase):
    def test_build_coords_speedy(self):
        cfg = _compose()
        coords = build_coords(cfg)
        self.assertEqual(coords.horizontal.nodal_shape, (96, 48))
        # The default grid is SPEEDY's own 8-layer table, the levels the
        # physics is tuned on and the Python API's get_speedy_coords builds;
        # an equidistant grid changes the T31L8 climate (net TOA -15 W/m2).
        from jcm.physics.speedy.speedy_coords import get_speedy_coords
        np.testing.assert_allclose(
            np.asarray(coords.vertical.boundaries),
            [0.0, 0.05, 0.14, 0.26, 0.42, 0.6, 0.77, 0.9, 1.0], atol=1e-7)
        np.testing.assert_allclose(
            np.asarray(coords.vertical.boundaries),
            np.asarray(get_speedy_coords().vertical.boundaries))

    def test_build_coords_speedy_explicit_half_levels(self):
        # ``grid.sigma_half_levels`` replaces the built-in table; the layer
        # count must agree with it and the table must run 0 -> 1.
        cfg = _compose(["grid.layers=10",
                        "grid.sigma_half_levels=[0,0.05,0.085,0.12,0.17,0.26,"
                        "0.42,0.6,0.77,0.9,1]"])
        coords = build_coords(cfg)
        self.assertEqual(coords.vertical.layers, 10)
        np.testing.assert_allclose(
            np.asarray(coords.vertical.boundaries)[[1, 2, 5]],
            [0.05, 0.085, 0.26], atol=1e-7)
        with self.assertRaisesRegex(ValueError, "layers"):
            build_coords(_compose(["grid.sigma_half_levels=[0,0.5,1]"]))
        with self.assertRaisesRegex(ValueError, "strictly"):
            build_coords(_compose(["grid.layers=2",
                                   "grid.sigma_half_levels=[0,0.9,0.5]"]))

    def test_build_coords_sigma_family_is_equidistant(self):
        # ``vertical: sigma`` stays the equidistant family for physics that
        # does not depend on the spacing (Held-Suarez).
        cfg = _compose(["grid=held_suarez_t31_l8"])
        coords = build_coords(cfg)
        np.testing.assert_allclose(
            np.asarray(coords.vertical.boundaries), np.linspace(0.0, 1.0, 9),
            atol=1e-7)

    def test_build_coords_rejects_unknown_family(self):
        cfg = _compose(["grid.vertical=stretched"])
        with self.assertRaisesRegex(ValueError, "stretched"):
            build_coords(cfg)

    def test_build_coords_echam_sigma(self):
        cfg = _compose(["grid=echam_t42_l8_sigma"])
        coords = build_coords(cfg)
        self.assertEqual(coords.horizontal.nodal_shape, (128, 64))

    def test_build_physics_speedy(self):
        cfg = _compose()
        physics = build_physics(cfg)
        self.assertIsNotNone(physics)

    def test_build_physics_held_suarez(self):
        cfg = _compose(["physics=held_suarez", "grid=held_suarez_t31_l8"])
        physics = build_physics(cfg)
        self.assertIsNotNone(physics)

    def test_build_physics_param_overrides(self):
        # Override a per-term parameter via the new
        # ``physics.terms.<term>.params.<field>=...`` CLI path.
        cfg = _compose([
            "physics=echam",
            "grid=echam_t42_l8_sigma",
            "++physics.terms.tiedtke_convection.params.entrpen=4e-4",
        ])
        physics = build_physics(cfg)
        convection_term = next(
            t for t in physics.terms if t.category == "convection"
        )
        self.assertAlmostEqual(
            float(convection_term.params.get_value().entrpen), 4e-4,
        )

    def test_build_physics_rrtmgp_lw_solver_override(self):
        # The library longwave transport is a plain term kwarg: settable
        # without the Hydra ``+`` prefix, and the preset default is unchanged.
        def radiation_term(overrides):
            physics = build_physics(_compose(
                ["physics=echam", "grid=echam_t42_l8_sigma", *overrides]))
            return next(t for t in physics.terms if t.category == "radiation")

        self.assertEqual(radiation_term([])._lw_solver, "two_stream")
        self.assertEqual(
            radiation_term(
                ["physics.terms.rrtmgp_radiation.lw_solver=noscat"]
            )._lw_solver,
            "noscat")
        with self.assertRaisesRegex(ValueError, "lw_solver"):
            radiation_term(["physics.terms.rrtmgp_radiation.lw_solver=nope"])

    def test_build_physics_rrtmgp_library_options_override(self):
        # ``gas_optics_mode`` / ``gpt_chunk`` are plain term kwargs, like
        # ``lw_solver``: the preset carries the measured-optimum defaults and
        # both are settable from Hydra without the ``+`` prefix.
        def radiation_term(overrides):
            physics = build_physics(_compose(
                ["physics=echam", "grid=echam_t42_l8_sigma", *overrides]))
            return next(t for t in physics.terms if t.category == "radiation")

        default = radiation_term([])
        self.assertEqual(
            (default._gas_optics_mode, default._gpt_chunk, default._use_scan,
             default._column_block),
            ("all_gpts", 64, True, "auto"))
        tuned = radiation_term([
            "physics.terms.rrtmgp_radiation.gas_optics_mode=per_gpt",
            "physics.terms.rrtmgp_radiation.gpt_chunk=8",
            "physics.terms.rrtmgp_radiation.use_scan=false"])
        self.assertEqual(
            (tuned._gas_optics_mode, tuned._gpt_chunk, tuned._use_scan),
            ("per_gpt", 8, False))
        with self.assertRaisesRegex(ValueError, "gas_optics_mode"):
            radiation_term(
                ["physics.terms.rrtmgp_radiation.gas_optics_mode=nope"])
        with self.assertRaisesRegex(ValueError, "gpt_chunk"):
            radiation_term(["physics.terms.rrtmgp_radiation.gpt_chunk=0"])

    def test_build_term_runs_param_validate_on_overrides(self):
        # The Hydra override door (``_build_term``) builds Parameters via
        # ``default()`` then re-constructs with the YAML overrides applied,
        # bypassing ``default()``'s guard. It must re-run the ``validate``
        # hook so a legacy ccraut-as-KK2000-threshold config (#674) still
        # fails loudly rather than silently ignoring the override.
        from jcm.runners import _build_term

        entry = {
            "_target_": "jcm.physics.clouds.echam_1m.Echam1MMicrophysics",
            "params": {"autoconversion_scheme": 1, "ccraut": 1e-3},
        }
        with pytest.raises(ValueError, match="ccraut_kk_threshold"):
            _build_term("echam_1m_microphysics", entry)

    def test_build_term_accepts_legit_kk2000_override(self):
        # The migrated KK2000 config (dedicated threshold field) passes the
        # same door.
        from jcm.runners import _build_term

        entry = {
            "_target_": "jcm.physics.clouds.echam_1m.Echam1MMicrophysics",
            "params": {"autoconversion_scheme": 1, "ccraut_kk_threshold": 1e-3},
        }
        term = _build_term("echam_1m_microphysics", entry)
        params = term.params.get_value()
        self.assertEqual(
            int(params.autoconversion_scheme),
            params.SCHEME_KK2000,
        )
        self.assertAlmostEqual(float(params.ccraut_kk_threshold), 1e-3)

    def test_build_term_accepts_scheme_string_aliases(self):
        # The documented ``"beheng"`` / ``"kk2000"`` string aliases must
        # survive the Hydra override door: ``_build_term`` reconstructs the
        # Parameters class directly (not via ``default()``), so the class
        # normalizes the alias to its canonical int in ``__post_init__`` —
        # otherwise ``validate``'s ``int("beheng")`` would crash and the
        # dispatch would compare a string to an int (#674).
        from jcm.runners import _build_term

        for alias, expected in (("beheng", 0), ("kk2000", 1)):
            entry = {
                "_target_": "jcm.physics.clouds.echam_1m.Echam1MMicrophysics",
                "params": {"autoconversion_scheme": alias},
            }
            params = _build_term(
                "echam_1m_microphysics", entry).params.get_value()
            self.assertEqual(int(params.autoconversion_scheme), expected)

    def test_build_term_migration_guard_fires_for_kk2000_string_alias(self):
        # The legacy-ccraut guard must fire under the STRING form of kk2000
        # exactly as it does under the int form (#674).
        from jcm.runners import _build_term

        entry = {
            "_target_": "jcm.physics.clouds.echam_1m.Echam1MMicrophysics",
            "params": {"autoconversion_scheme": "kk2000", "ccraut": 1e-3},
        }
        with pytest.raises(ValueError, match="ccraut_kk_threshold"):
            _build_term("echam_1m_microphysics", entry)

    def test_build_term_accepts_vdiff_scheme_string_aliases(self):
        # Companion to autoconversion_scheme: VDiffParameters'
        # ``surface_layer_scheme`` carries the same documented string aliases
        # and must likewise normalize to the canonical int through the Hydra
        # override door, or its ``lax.cond`` dispatch silently mis-selects
        # (#674).
        from jcm.runners import _build_term

        for alias, expected in (("businger_dyer", 0), ("echam_louis", 1)):
            entry = {
                "_target_": (
                    "jcm.physics.vertical_diffusion.tte_tke."
                    "vertical_diffusion.TteTkeVerticalDiffusion"
                ),
                "params": {"surface_layer_scheme": alias},
            }
            params = _build_term(
                "vertical_diffusion", entry).params.get_value()
            self.assertEqual(int(params.surface_layer_scheme), expected)

    def test_build_physics_curated_preset(self):
        # The echam-strong-conv preset bumps entrpen via the same
        # term-list pipeline.
        cfg = _compose([
            "physics=echam-strong-conv",
            "grid=echam_t42_l8_sigma",
        ])
        physics = build_physics(cfg)
        convection_term = next(
            t for t in physics.terms if t.category == "convection"
        )
        self.assertAlmostEqual(
            float(convection_term.params.get_value().entrpen), 4e-4,
        )

    def test_build_physics_swap_radiation_via_preset(self):
        # The echam-rrtmgp-2m preset composes rrtmgp_radiation in the
        # same logical slot as the base echam preset (the standalone
        # echam-rrtmgp preset was removed once physics=echam became
        # identical to it).
        cfg = _compose([
            "physics=echam-rrtmgp-2m",
            "grid=echam_t42_l8_sigma",
        ])
        physics = build_physics(cfg)
        rad_term = next(
            t for t in physics.terms if t.category == "radiation"
        )
        self.assertEqual(rad_term.name, "rrtmgp_radiation")

    def test_build_terrain_aquaplanet(self):
        cfg = _compose()
        coords = build_coords(cfg)
        terrain = build_terrain(cfg, coords)
        self.assertIsNotNone(terrain.orog)

    def test_build_terrain_takes_the_fmask_threshold_from_the_config(self):
        """``terrain.fmask_threshold`` reaches the mask the model is built on."""
        import xarray as xr
        from importlib import resources
        from jcm.terrain import DEFAULT_FMASK_THRESHOLD
        path = str(resources.files('jcm.data.bc.t30.clim') / 'terrain.nc')
        # ``interpolate=false``: the file is on the model grid, and only
        # unresampled is its mask reproduced cell for cell.
        base = ["physics=speedy", "grid=speedy_t31_l8", "terrain=from_file",
                f"terrain.file={path}", "terrain.interpolate=false"]
        with xr.open_dataset(path) as ds:
            raw = ds['lsm'].values

        def small_land(fmask):
            fmask = np.asarray(fmask)
            return int(((fmask > 0.0) & (fmask <= DEFAULT_FMASK_THRESHOLD)).sum())

        self.assertGreater(small_land(raw), 0)

        cfg = _compose(base)
        # The group states the default, so the key is settable without ``+``
        # and reads the same as the terrain module's.
        self.assertEqual(cfg.terrain.fmask_threshold, DEFAULT_FMASK_THRESHOLD)
        coords = build_coords(cfg)

        self.assertEqual(small_land(build_terrain(cfg, coords).fmask), 0)
        kept = build_terrain(_compose([*base, "terrain.fmask_threshold=0"]), coords)
        np.testing.assert_array_equal(np.asarray(kept.fmask), raw)
        # ``null`` is the default, not "no rounding".
        unset = build_terrain(
            _compose([*base, "terrain.fmask_threshold=null"]), coords)
        self.assertEqual(small_land(unset.fmask), 0)
        # The enveloped loader reads the same key (it always resamples, so
        # the count is not the file's; that slivers survive at all is the
        # point).
        enveloped = [*base, "terrain.kind=from_file_enveloped"]
        self.assertEqual(
            small_land(build_terrain(_compose(enveloped), coords).fmask), 0)
        self.assertGreater(small_land(build_terrain(
            _compose([*enveloped, "terrain.fmask_threshold=0"]), coords).fmask), 0)

    def test_auto_terrain_declares_the_fmask_threshold(self):
        """``terrain=auto`` carries the same key at the same default."""
        from jcm.terrain import DEFAULT_FMASK_THRESHOLD
        cfg = _compose(["terrain=auto"])
        self.assertEqual(cfg.terrain.fmask_threshold, DEFAULT_FMASK_THRESHOLD)

    def test_build_diffusion_scaled(self):
        cfg = _compose(["diffusion=strong"])
        diffusion = build_diffusion(cfg)
        from jcm.diffusion import DiffusionFilter
        base = DiffusionFilter.default()
        self.assertAlmostEqual(
            float(diffusion.div_timescale),
            float(base.div_timescale) * 0.5,
        )

    def test_build_diffusion_field_scale(self):
        from jcm.diffusion import DiffusionFilter
        base = DiffusionFilter.default()
        cfg = _compose(["diffusion=default", "diffusion.scale=1.5",
                        "diffusion.field_scale.temperature=2.0",
                        "diffusion.field_scale.humidity=3.0"])
        d = build_diffusion(cfg)
        self.assertAlmostEqual(float(d.temp_timescale),
                               float(base.temp_timescale) * 3.0)
        self.assertAlmostEqual(float(d.vor_q_timescale),
                               float(base.vor_q_timescale) * 1.5)
        self.assertAlmostEqual(float(d.q_timescale),
                               float(base.vor_q_timescale) * 4.5)
        self.assertAlmostEqual(float(d.div_timescale),
                               float(base.div_timescale) * 1.5)

    def test_build_diffusion_field_order(self):
        cfg = _compose(["diffusion=default", "diffusion.field_order.divergence=2",
                        "diffusion.field_order.vorticity=4"])
        d = build_diffusion(cfg)
        self.assertEqual((int(d.div_order), int(d.vor_q_order),
                          int(d.q_order), int(d.temp_order)), (2, 4, 2, 2))

    def test_build_diffusion_default_field_scale_is_identity(self):
        cfg = _compose(["diffusion=default"])
        self.assertIsNone(build_diffusion(cfg).q_timescale)

    def test_build_model_held_suarez(self):
        cfg = _compose([
            "physics=held_suarez",
            "grid=held_suarez_t31_l8",
            "run.time_step=180",
        ])
        model = build_model(cfg)
        self.assertEqual(model.coords.horizontal.nodal_shape, (96, 48))


class TestAttachOzonePreservesAquaplanetSST(unittest.TestCase):
    """Regression test for #484 codex P1.

    With ``forcing.kind == default`` and ``ozone_file`` set, the
    attach-ozone helper must keep the aquaplanet cos²-latitude SST
    profile from ``default_forcing(...)`` rather than swap it for the
    uniform 288.15 K placeholder that ``ForcingData.zeros`` would yield.
    """

    def test_default_forcing_with_ozone_keeps_cos2_sst(self):
        import tempfile
        import xarray as xr
        from jcm.forcing import default_forcing
        from jcm.runners import build_coords, build_forcing

        cfg = _compose(["physics=echam", "grid=echam_t42_l8_sigma"])
        coords = build_coords(cfg)
        nlon, nlat = coords.horizontal.nodal_shape
        nlev = coords.nodal_shape[0]

        # Synthetic 12-month ozone file in the (time, level, lat, lon)
        # layout that ``OzoneClimatology.from_file`` expects. Lat/lon
        # coords match the model grid (degrees from radians) so the
        # loader's coordinate-value check passes.
        model_lat_deg = np.asarray(coords.horizontal.latitudes) * 180.0 / np.pi
        model_lon_deg = np.asarray(coords.horizontal.longitudes) * 180.0 / np.pi
        with tempfile.TemporaryDirectory() as tmp:
            ozone_path = Path(tmp) / "ozone.nc"
            xr.Dataset(
                {"O3": (
                    ("time", "level", "lat", "lon"),
                    np.full((12, nlev, nlat, nlon), 1e-6, dtype=np.float32),
                )},
                coords={
                    "time": np.arange(12),
                    "level": np.arange(nlev, dtype=np.int32),
                    "lat": model_lat_deg,
                    "lon": model_lon_deg,
                },
            ).to_netcdf(ozone_path)
            cfg.forcing.kind = "default"
            cfg.forcing.ozone_file = str(ozone_path)
            cfg.forcing.ozone_align = "wrap_year"

            forcing_with_ozone = build_forcing(cfg, coords)

        baseline = default_forcing(coords.horizontal)
        np.testing.assert_array_equal(
            np.asarray(forcing_with_ozone.sea_surface_temperature),
            np.asarray(baseline.sea_surface_temperature),
        )


class TestRunLogLevel(unittest.TestCase):
    """``run.log_level`` must reach jcm's loggers in every run mode (#815).

    ``runners`` is the only layer that sets a level — jcm the library sets
    none — so ``run()`` applying it before the mode dispatch is what makes
    the knob mean the same thing everywhere. It used to be applied by
    ``Model.__init__``, and only ``full`` builds a ``Model``, so it did
    nothing at all in ``prescribed`` and ``scm``: the ``jcm`` logger stayed
    NOTSET and deferred to the root level Hydra's job logging sets (INFO),
    the opposite of what a user asking for WARNING wants.
    """

    def _level_seen_by(self, mode, requested):
        """Level on the ``jcm`` logger when ``run`` dispatches to ``mode``.

        The mode's runner is stubbed out, so this asserts the level is in
        place *before* dispatch — which is what makes it mode-independent,
        rather than a property of whatever each runner happens to build.
        """
        from jcm import runners

        cfg = _compose()
        # Set on the composed config rather than as a Hydra override: the
        # override grammar parses ``run.log_level=50`` to an int either way,
        # so an override string could not exercise the numeric-*string* path.
        cfg.run.log_level = requested
        cfg.run.mode = mode
        seen = {}

        def _capture(*args, **kwargs):
            seen["level"] = logging.getLogger("jcm").level
            return None

        target = {"full": "_run_full", "prescribed": "_run_prescribed",
                  "scm": "_run_scm"}[mode]
        with mock.patch.object(runners, target, _capture):
            runners.run(cfg)
        return seen["level"]

    def test_every_mode_applies_the_requested_level(self):
        for mode in ("full", "prescribed", "scm"):
            for requested, expected in (("WARNING", logging.WARNING),
                                        ("CRITICAL", logging.CRITICAL),
                                        ("INFO", logging.INFO)):
                with self.subTest(mode=mode, log_level=requested):
                    self.assertEqual(
                        self._level_seen_by(mode, requested), expected)

    def test_a_numeric_level_is_taken_as_is(self):
        """The Python door spells this as an int, so the config may too.

        The string spelling is not hypothetical: an interpolation such as
        ``${oc.env:JCM_LOG_LEVEL,WARNING}`` always resolves to ``str``, as
        does a shell-quoted CLI override.
        """
        for requested in (50, "50"):
            with self.subTest(requested=requested):
                self.assertEqual(
                    self._level_seen_by("scm", requested), logging.CRITICAL)

    def test_a_missing_level_uses_the_documented_default(self):
        """A hand-rolled ``run`` group must not die before the run starts."""
        from jcm import runners

        cfg = _compose()
        cfg.run.mode = "scm"
        del cfg.run.log_level
        seen = {}
        with mock.patch.object(
                runners, "_run_scm",
                lambda *a, **k: seen.update(
                    level=logging.getLogger("jcm").level)):
            runners.run(cfg)
        self.assertEqual(seen["level"], logging.WARNING)

    def test_the_config_applies_even_with_a_supplied_model(self):
        """``run(cfg, model=...)`` applies the config's level regardless.

        ``run()`` is the only caller of ``_apply_log_level``, so this pins
        that its own call covers the pre-built-model path too, and that a
        level the caller had already set is superseded by the config, which
        is what describes the run.
        """
        from jcm import runners

        logging.getLogger("jcm").setLevel(logging.DEBUG)   # a caller's own choice
        cfg = _compose()
        cfg.run.log_level = "CRITICAL"
        seen = {}
        with mock.patch.object(
                runners, "_run_full",
                lambda *a, **k: seen.update(
                    level=logging.getLogger("jcm").level)):
            runners.run(cfg, model=object())
        self.assertEqual(seen["level"], logging.CRITICAL)

    def test_the_python_door_leaves_the_callers_level_alone(self):
        """Only the CLI configures logging — ``build_model`` must not.

        ``jcm.configurations.load`` is a documented library API and reaches
        ``build_model``, so applying the config's level there would put jcm
        back to reconfiguring logging for a host application that never
        asked for a CLI run (found by review on #819). ``run()`` is the CLI's
        own entry point and is the only place that may.
        """
        from jcm import runners

        cfg = _compose()
        cfg.run.log_level = "CRITICAL"
        logging.getLogger("jcm").setLevel(logging.DEBUG)   # the caller's choice

        from jcm.dycore.dinosaur import dycore as dinosaur_dycore
        with mock.patch.object(dinosaur_dycore, "DinosaurDycore",
                               side_effect=RuntimeError("stop here")):
            with self.assertRaises(RuntimeError):
                runners.build_model(cfg)

        self.assertEqual(logging.getLogger("jcm").level, logging.DEBUG)

    def test_an_unrecognised_level_is_refused(self):
        """A typo must not silently run the job at some other verbosity."""
        with self.assertRaisesRegex(ValueError, "not a logging level"):
            self._level_seen_by("scm", "warnign")


class TestAutoOzoneDefault(unittest.TestCase):
    """``forcing.ozone_file: auto`` — packaged per-grid climatology default.

    The analytic ozone fallback carries ~7.6× the climatological ozone
    column (linear tropospheric ramp) and biases clear-sky OLR ~12 W/m²
    low; ``auto`` makes the packaged climatology the default wherever one
    matching the grid ships, and degrades loudly (warning) elsewhere.
    """

    def test_auto_resolves_t63_and_loads(self):
        from jcm.runners import _resolve_auto_ozone, build_forcing

        cfg = _compose(["physics=echam", "grid=echam_t63_l47_hybrid",
                        # The land is not under test; the SLIM bundle is a network file.
                        "physics.land_model=prescribed"])
        coords = build_coords(cfg)
        path = _resolve_auto_ozone(coords)
        self.assertIsNotNone(path)
        self.assertTrue(path.endswith(os.path.join("t63", "ozone.nc")), path)

        cfg.forcing.kind = "default"
        cfg.forcing.ozone_file = "auto"
        forcing = build_forcing(cfg, coords)
        clim = forcing.ozone_climatology
        self.assertTrue(bool(clim.is_loaded()))
        o3 = np.asarray(clim.o3_ppmv.values)
        # Climatological, not the analytic ramp: physical ppmv bounds with a
        # genuine stratospheric peak.
        self.assertGreater(float(o3.max()), 1.0)
        self.assertLess(float(o3.max()), 20.0)
        self.assertGreater(float(o3.min()), 0.0)

    def test_auto_miss_warns_and_falls_back_on_a_sigma_grid(self):
        """A sigma grid is the one case ``auto`` may still degrade.

        Every ozone product is on hybrid-level pressures, so there is no
        product a sigma run could have been expected to configure.
        """
        from jcm.runners import build_forcing

        cfg = _compose(["physics=echam", "grid=echam_t42_l8_sigma"])
        coords = build_coords(cfg)
        cfg.forcing.kind = "default"
        cfg.forcing.ozone_file = "auto"
        with self.assertLogs(level="WARNING") as logs:
            forcing = build_forcing(cfg, coords)
        self.assertTrue(any("ANALYTIC ozone" in m for m in logs.output))
        # ``kind: default`` with no attachments returns None (aquaplanet
        # built later); either way no ozone climatology must be loaded.
        if forcing is not None:
            self.assertFalse(bool(forcing.ozone_climatology.is_loaded()))

    def test_auto_raises_when_no_product_exists_for_the_grid(self):
        """A hybrid grid with no ozone product must refuse, not degrade.

        ``terrain.kind=auto`` already raises for the same reason: a silently
        substituted climatology (~7.6x the tropospheric ozone column) produces
        a run that completes and reports healthy with invalid radiation (#774).
        """
        from unittest import mock

        from jcm.runners import _resolve_auto_ozone

        # T85 hybrid: no packaged bc/*/ozone.nc matches and the mirror
        # publishes no t85 ozone. The fetch is still attempted
        # (the manifest's grid list can lag what is staged) and fails.
        cfg = _compose(["physics=echam", "grid=echam_t85_l47_hybrid"])
        coords = build_coords(cfg)
        with mock.patch("jcm.data.remote.fetch",
                        side_effect=FileNotFoundError("no such bundle")):
            with self.assertRaises(FileNotFoundError) as ctx:
                _resolve_auto_ozone(coords)
        message = str(ctx.exception)
        self.assertIn("interpolate_ozone", message)
        self.assertIn("analytic", message)

    def test_auto_distinguishes_a_transport_failure(self):
        """A published bundle that will not fetch is a cache problem.

        The remedy differs from a missing product, so the two must not share
        one message — a cold cache on an offline compute node is entirely
        recoverable and used to degrade silently.
        """
        from unittest import mock

        from jcm.runners import _resolve_auto_ozone

        cfg = _compose(["physics=echam", "grid=echam_t106_l47_hybrid"])
        coords = build_coords(cfg)
        with mock.patch("jcm.data.remote.fetch",
                        side_effect=FileNotFoundError("not in the cache")):
            with self.assertRaises(RuntimeError) as ctx:
                _resolve_auto_ozone(coords)
        message = str(ctx.exception)
        self.assertIn("transport failure", message)
        self.assertIn("cache", message)

    def test_analytic_is_an_explicit_opt_in(self):
        """``ozone_file=analytic`` takes the analytic profile deliberately."""
        from jcm.runners import build_forcing

        cfg = _compose(["physics=echam", "grid=echam_t63_l47_hybrid",
                        # The land is not under test; the SLIM bundle is a network file.
                        "physics.land_model=prescribed"])
        coords = build_coords(cfg)
        cfg.forcing.kind = "default"
        cfg.forcing.ozone_file = "analytic"
        forcing = build_forcing(cfg, coords)
        if forcing is not None:
            self.assertFalse(bool(forcing.ozone_climatology.is_loaded()))


class TestEmissionsConfig(unittest.TestCase):
    """CLI/config plumbing for prescribed aerosol emissions (#498)."""

    def _coords(self):
        from jcm.runners import build_coords
        return build_coords(_compose(["physics=echam", "grid=echam_t42_l8_sigma"]))

    def _write(self, tmp, data_vars, nlon, nlat, lev=False):
        import xarray as xr
        coords = {"lon": np.linspace(0, 360, nlon, endpoint=False),
                  "lat": np.linspace(-87, 87, nlat), "time": np.arange(12)}
        if lev:
            coords["lev"] = np.arange(4)
        path = Path(tmp) / "emis.nc"
        xr.Dataset(data_vars, coords=coords).to_netcdf(path)
        return str(path)

    def test_echam_jam_factory_includes_emission_terms(self):
        # Exercise the factory-build path and emission-term wiring with the
        # placeholder JAM core — the preset's mam4_jax default needs the
        # optional ``jcm[mam4]`` extra that the base CI image doesn't carry;
        # the wiring under test is independent of it.
        from jcm.runners import build_physics
        cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam", "grid=echam_t42_l8_sigma",
                        "physics.jam_microphysics=placeholder"])
        names = [t.name for t in build_physics(cfg).terms]
        self.assertIn("jam_anthropogenic_emissions", names)
        self.assertIn("jam_prescribed_aerosol_emissions", names)

    def test_unknown_physics_key_raises(self):
        # A typo'd factory kwarg must fail loudly, not silently fall back
        # to the default it was trying to override (Codex on #624).
        from omegaconf import open_dict
        from jcm.runners import build_physics
        cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam", "grid=echam_t42_l8_sigma"])
        with open_dict(cfg):
            cfg.physics.cloud_sheme = "2m"      # sic
        with self.assertRaisesRegex(ValueError, "cloud_sheme"):
            build_physics(cfg)

    def test_grey_radiation_override_is_rejected(self):
        # The factory-built presets forward radiation_scheme to
        # echam_physics(), so the CLI route to grey must fail with the
        # factory's own explanation: grey is an idealized scheme, not ECHAM
        # physics (#918).
        from jcm.runners import build_physics
        cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam",
                        "grid=echam_t42_l8_sigma",
                        "physics.jam_microphysics=placeholder",
                        "physics.radiation_scheme=grey"])
        with self.assertRaisesRegex(ValueError,
                                    "idealized scheme, not ECHAM physics"):
            build_physics(cfg)
        cfg = _compose(["physics=echam-forced-flux",
                        "grid=echam_t42_l8_sigma",
                        "physics.radiation_scheme=grey"])
        with self.assertRaisesRegex(ValueError,
                                    "idealized scheme, not ECHAM physics"):
            build_physics(cfg)

    def test_unknown_builder_raises(self):
        from jcm.runners import build_physics
        cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam", "grid=echam_t42_l8_sigma"])
        cfg.physics.builder = "not_a_factory"
        with self.assertRaisesRegex(ValueError, "Unknown physics.builder"):
            build_physics(cfg)

    def test_bulk_file_autoroutes_to_anthropogenic(self):
        import tempfile
        from jcm.runners import build_forcing
        coords = self._coords()
        nlon, nlat = coords.horizontal.nodal_shape
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, {"emis_surface_combustion_bc":
                                  (("lon", "lat", "time"),
                                   np.full((nlon, nlat, 12), 1e-11))}, nlon, nlat)
            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam", "grid=echam_t42_l8_sigma",
                            f"forcing.emissions_file={p}",
                            "forcing.emissions_align=wrap_year"])
            f = build_forcing(cfg, coords)
        self.assertIn("emis_surface_combustion_bc", f.anthropogenic_emissions)
        self.assertIsNone(f.prescribed_aerosol_emissions)

    def test_speciated_file_autoroutes_to_prescribed(self):
        import tempfile
        from jcm.runners import build_forcing
        coords = self._coords()
        nlon, nlat = coords.horizontal.nodal_shape
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, {"aero_emis_m_so4_acc":
                                  (("lon", "lat", "time"),
                                   np.full((nlon, nlat, 12), 1e-11))}, nlon, nlat)
            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam", "grid=echam_t42_l8_sigma",
                            f"forcing.emissions_file={p}",
                            "forcing.emissions_align=wrap_year"])
            f = build_forcing(cfg, coords)
        self.assertIn("m_so4_acc", f.prescribed_aerosol_emissions)
        self.assertIsNone(f.anthropogenic_emissions)

    def test_multiple_files_merge_disjoint_channels(self):
        # A list of files (e.g. anthropogenic + biomass burning) is merged by
        # coords; channels from both end up on the forcing.
        import tempfile
        import xarray as xr
        from jcm.runners import build_forcing
        coords = self._coords()
        nlon, nlat = coords.horizontal.nodal_shape
        with tempfile.TemporaryDirectory() as tmp:
            base = {"lon": np.linspace(0, 360, nlon, endpoint=False),
                    "lat": np.linspace(-87, 87, nlat), "time": np.arange(12)}
            p1 = Path(tmp) / "anthro.nc"
            p2 = Path(tmp) / "bb.nc"
            xr.Dataset({"emis_surface_combustion_bc":
                        (("lon", "lat", "time"),
                         np.full((nlon, nlat, 12), 1e-11))},
                       coords=base).to_netcdf(p1)
            xr.Dataset({"emis_biomass_burning_bc":
                        (("lon", "lat", "time"),
                         np.full((nlon, nlat, 12), 2e-11))},
                       coords=base).to_netcdf(p2)
            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam", "grid=echam_t42_l8_sigma",
                            f"forcing.emissions_file=[{p1},{p2}]",
                            "forcing.emissions_align=wrap_year"])
            f = build_forcing(cfg, coords)
        self.assertIn("emis_surface_combustion_bc", f.anthropogenic_emissions)
        self.assertIn("emis_biomass_burning_bc", f.anthropogenic_emissions)

    def test_duplicate_variable_across_products_raises(self):
        # F1: two products claiming the SAME emission variable is ambiguous —
        # `dict.update` would silently keep the last (double-counting the
        # moment someone lists overlapping bundles). Reject with a build-time
        # error naming the colliding variable and BOTH products.
        import tempfile
        import xarray as xr
        from jcm.runners import build_forcing
        coords = self._coords()
        nlon, nlat = coords.horizontal.nodal_shape
        with tempfile.TemporaryDirectory() as tmp:
            base = {"lon": np.linspace(0, 360, nlon, endpoint=False),
                    "lat": np.linspace(-87, 87, nlat), "time": np.arange(12)}
            p1 = Path(tmp) / "prod_a.nc"
            p2 = Path(tmp) / "prod_b.nc"
            xr.Dataset({"emis_surface_combustion_bc":
                        (("lon", "lat", "time"),
                         np.full((nlon, nlat, 12), 1e-11))},
                       coords=base).to_netcdf(p1)
            xr.Dataset({"emis_surface_combustion_bc":
                        (("lon", "lat", "time"),
                         np.full((nlon, nlat, 12), 2e-11))},
                       coords=base).to_netcdf(p2)
            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam",
                            "grid=echam_t42_l8_sigma",
                            f"forcing.emissions_file=[{p1},{p2}]",
                            "forcing.emissions_align=wrap_year"])
            with self.assertRaises(ValueError) as ctx:
                build_forcing(cfg, coords)
        msg = str(ctx.exception)
        self.assertIn("emis_surface_combustion_bc", msg)
        self.assertIn(str(p1), msg)
        self.assertIn(str(p2), msg)

    def test_duplicate_speciated_variable_across_products_raises(self):
        # Same disjoint-merge guard on the pre-speciated (aero_emis_*) channel.
        import tempfile
        import xarray as xr
        from jcm.runners import build_forcing
        coords = self._coords()
        nlon, nlat = coords.horizontal.nodal_shape
        with tempfile.TemporaryDirectory() as tmp:
            base = {"lon": np.linspace(0, 360, nlon, endpoint=False),
                    "lat": np.linspace(-87, 87, nlat), "time": np.arange(12)}
            p1 = Path(tmp) / "spec_a.nc"
            p2 = Path(tmp) / "spec_b.nc"
            for p in (p1, p2):
                xr.Dataset({"aero_emis_m_so4_acc":
                            (("lon", "lat", "time"),
                             np.full((nlon, nlat, 12), 1e-11))},
                           coords=base).to_netcdf(p)
            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam",
                            "grid=echam_t42_l8_sigma",
                            f"forcing.emissions_file=[{p1},{p2}]",
                            "forcing.emissions_align=wrap_year"])
            with self.assertRaises(ValueError) as ctx:
                build_forcing(cfg, coords)
        msg = str(ctx.exception)
        self.assertIn("m_so4_acc", msg)
        self.assertIn(str(p1), msg)
        self.assertIn(str(p2), msg)

    def test_mixed_transient_and_climatology_products_align_independently(self):
        # Codex P1 (round 3): a list mixing a {year} transient product with a
        # non-pattern time-bearing climatology must NOT feed one by-coords
        # merge — disjoint/incompatible time axes would either NaN-fill the
        # non-overlapping steps or clash (integer month vs datetime). Each
        # element is now its own product, opened and time-aligned on its own,
        # and their per-variable TimeSeries leaves merge into one ForcingData
        # keeping distinct alignments.
        import tempfile

        import jax_datetime as jdt
        import xarray as xr
        from omegaconf import open_dict

        from jcm.date import DateData
        from jcm.forcing import BY_DATE, WRAP_YEAR, TimeSeries
        from jcm.runners import build_forcing
        coords = self._coords()
        nlon, nlat = coords.horizontal.nodal_shape
        base = {"lon": np.linspace(0, 360, nlon, endpoint=False),
                "lat": np.linspace(-87, 87, nlat)}
        with tempfile.TemporaryDirectory() as tmp:
            # Transient biomass-burning product: one file per year, 12 monthly
            # datetime steps each; value encodes year*100 + month so the
            # sampled slice is identifiable.
            for yr in (2000, 2001):
                times = np.array([np.datetime64(f"{yr}-{m:02d}-15")
                                  for m in range(1, 13)])
                vals = np.stack([np.full((nlon, nlat), yr * 100 + m)
                                 for m in range(12)])
                xr.Dataset(
                    {"emis_biomass_burning_bc": (("time", "lon", "lat"), vals)},
                    coords={**base, "time": times},
                ).to_netcdf(Path(tmp) / f"bb_{yr}.nc")
            # Climatology product: 12-month, INTEGER month axis — the exact
            # integer-month-vs-datetime mix a single by-coords merge clashes on.
            cvals = np.stack([np.full((nlon, nlat), 10.0 + m)
                              for m in range(12)])
            anthro_path = Path(tmp) / "anthro.nc"
            xr.Dataset(
                {"emis_surface_combustion_bc": (("time", "lon", "lat"), cvals)},
                coords={**base, "time": np.arange(12)},
            ).to_netcdf(anthro_path)

            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam",
                            "grid=echam_t42_l8_sigma"])
            with open_dict(cfg):
                cfg.forcing.emissions_file = [str(Path(tmp) / "bb_{year}.nc"),
                                              str(anthro_path)]
                # User files: each product declares its own mode (#884).
                cfg.forcing.emissions_align = ["by_date", "wrap_year"]
                cfg.forcing.years = [2000, 2001]
            f = build_forcing(cfg, coords)

        em = f.anthropogenic_emissions
        self.assertIn("emis_biomass_burning_bc", em)
        self.assertIn("emis_surface_combustion_bc", em)
        bb, an = em["emis_biomass_burning_bc"], em["emis_surface_combustion_bc"]
        self.assertIsInstance(bb, TimeSeries)
        self.assertIsInstance(an, TimeSeries)
        # Independent alignment: transient BY_DATE over 24 months, climatology
        # WRAP_YEAR over 12 — not one shared axis.
        self.assertEqual(int(bb.align_mode), BY_DATE)
        self.assertEqual(bb.values.shape[0], 24)
        self.assertEqual(int(an.align_mode), WRAP_YEAR)
        self.assertEqual(an.values.shape[0], 12)
        # No NaN fill (the outer-join corruption mode).
        self.assertFalse(bool(np.isnan(np.asarray(bb.values)).any()))
        self.assertFalse(bool(np.isnan(np.asarray(an.values)).any()))
        # Both sampled correctly at a mid-year date: 2001-07 → bb month index 6
        # of 2001 (200106) and climatology month index 6 (16).
        date = DateData.set_date(
            model_time=jdt.Datetime.from_pydatetime(
                jdt.to_datetime("2001-07-15")))
        sel = f.select(date).anthropogenic_emissions
        self.assertAlmostEqual(
            float(np.asarray(sel["emis_biomass_burning_bc"])[0, 0]), 200106.0)
        self.assertAlmostEqual(
            float(np.asarray(sel["emis_surface_combustion_bc"])[0, 0]), 16.0)

    def test_all_transient_list_products_load_by_date(self):
        # A list of *only* transient {year} products keeps working: each is its
        # own multi-year BY_DATE product and all variables merge.
        import tempfile

        import xarray as xr
        from omegaconf import open_dict

        from jcm.forcing import BY_DATE, TimeSeries
        from jcm.runners import build_forcing
        coords = self._coords()
        nlon, nlat = coords.horizontal.nodal_shape
        base = {"lon": np.linspace(0, 360, nlon, endpoint=False),
                "lat": np.linspace(-87, 87, nlat)}
        with tempfile.TemporaryDirectory() as tmp:
            for stem, var in (("bb", "emis_biomass_burning_bc"),
                              ("an", "emis_surface_combustion_bc")):
                for yr in (2000, 2001):
                    times = np.array([np.datetime64(f"{yr}-{m:02d}-15")
                                      for m in range(1, 13)])
                    vals = np.full((12, nlon, nlat), 1e-11)
                    xr.Dataset({var: (("time", "lon", "lat"), vals)},
                               coords={**base, "time": times}).to_netcdf(
                        Path(tmp) / f"{stem}_{yr}.nc")
            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam",
                            "grid=echam_t42_l8_sigma"])
            with open_dict(cfg):
                cfg.forcing.emissions_file = [str(Path(tmp) / "bb_{year}.nc"),
                                              str(Path(tmp) / "an_{year}.nc")]
                cfg.forcing.emissions_align = "by_date"
                cfg.forcing.years = [2000, 2001]
            f = build_forcing(cfg, coords)
        em = f.anthropogenic_emissions
        for var in ("emis_biomass_burning_bc", "emis_surface_combustion_bc"):
            self.assertIsInstance(em[var], TimeSeries)
            self.assertEqual(int(em[var].align_mode), BY_DATE)
            self.assertEqual(em[var].values.shape[0], 24)

    def test_static_user_file_loads_under_auto(self):
        # Codex #877 P2: a user emissions file whose fields have no time axis
        # needs no alignment, so the default ``emissions_align=auto`` must not
        # reject it (alignment is resolved only for a timed product).
        import tempfile

        import xarray as xr
        from jcm.forcing import TimeSeries
        from jcm.runners import build_forcing
        coords = self._coords()
        nlon, nlat = coords.horizontal.nodal_shape
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "static.nc"
            xr.Dataset(
                {"emis_surface_combustion_bc": (("lon", "lat"),
                                                np.full((nlon, nlat), 1e-11))},
                coords={"lon": np.linspace(0, 360, nlon, endpoint=False),
                        "lat": np.linspace(-87, 87, nlat)},
            ).to_netcdf(p)
            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam",
                            "grid=echam_t42_l8_sigma",
                            f"forcing.emissions_file={p}"])
            f = build_forcing(cfg, coords)
        leaf = f.anthropogenic_emissions["emis_surface_combustion_bc"]
        self.assertNotIsInstance(leaf, TimeSeries)
        self.assertTrue(np.allclose(np.asarray(leaf), 1e-11))

    def test_user_file_align_auto_raises_naming_the_knob(self):
        # #884: a user emission file is not a mirror product, so ``auto``
        # cannot resolve its time alignment and must raise, not guess.
        import tempfile
        from jcm.runners import build_forcing
        coords = self._coords()
        nlon, nlat = coords.horizontal.nodal_shape
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, {"emis_surface_combustion_bc":
                                  (("lon", "lat", "time"),
                                   np.full((nlon, nlat, 12), 1e-11))}, nlon, nlat)
            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam",
                            "grid=echam_t42_l8_sigma",
                            f"forcing.emissions_file={p}"])
            with self.assertRaisesRegex(ValueError,
                                        "forcing.emissions_align=auto"):
                build_forcing(cfg, coords)

    def test_per_product_align_list_must_match_products(self):
        import tempfile
        from jcm.runners import build_forcing
        coords = self._coords()
        nlon, nlat = coords.horizontal.nodal_shape
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, {"emis_surface_combustion_bc":
                                  (("lon", "lat", "time"),
                                   np.full((nlon, nlat, 12), 1e-11))}, nlon, nlat)
            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam",
                            "grid=echam_t42_l8_sigma",
                            f"forcing.emissions_file={p}",
                            "forcing.emissions_align=[wrap_year,by_date]"])
            with self.assertRaisesRegex(ValueError, "one mode per product"):
                build_forcing(cfg, coords)

    def test_user_surface_file_align_auto_raises(self):
        # The SST/sea-ice boundary file follows the same rule: a user copy of
        # even a packaged climatology must declare ``forcing.align``.
        import shutil
        import tempfile
        from importlib import resources
        from jcm.runners import build_forcing
        src = resources.files("jcm.data.bc.t30.clim") / "forcing.nc"
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "forcing.nc"
            shutil.copy(str(src), dst)
            cfg = _compose(["forcing=from_file", f"forcing.file={dst}"])
            from jcm.runners import build_coords
            coords = build_coords(cfg)
            with self.assertRaisesRegex(ValueError, "forcing.align=auto"):
                build_forcing(cfg, coords)
            # Declared, it loads.
            cfg = _compose(["forcing=from_file", f"forcing.file={dst}",
                            "forcing.align=wrap_year"])
            self.assertIsNotNone(build_forcing(cfg, coords))

    def test_grid_mismatch_raises(self):
        import tempfile
        from jcm.runners import build_forcing
        coords = self._coords()
        nlon, nlat = coords.horizontal.nodal_shape
        with tempfile.TemporaryDirectory() as tmp:
            # Wrong horizontal shape — must raise, not silently zero.
            p = self._write(tmp, {"emis_surface_combustion_bc":
                                  (("lon", "lat", "time"),
                                   np.full((nlon + 2, nlat, 12), 1e-11))},
                            nlon + 2, nlat)
            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam", "grid=echam_t42_l8_sigma",
                            f"forcing.emissions_file={p}",
                            "forcing.emissions_align=wrap_year"])
            with self.assertRaisesRegex(ValueError, "model grid"):
                build_forcing(cfg, coords)

    def test_file_without_emission_vars_raises(self):
        import tempfile
        from jcm.runners import build_forcing
        coords = self._coords()
        nlon, nlat = coords.horizontal.nodal_shape
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write(tmp, {"sst": (("lon", "lat", "time"),
                                          np.zeros((nlon, nlat, 12)))}, nlon, nlat)
            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam", "grid=echam_t42_l8_sigma",
                            f"forcing.emissions_file={p}",
                            "forcing.emissions_align=wrap_year"])
            with self.assertRaisesRegex(ValueError, "no emissions variables"):
                build_forcing(cfg, coords)


class TestNaturalForcingFilesConfig(unittest.TestCase):
    """CLI/config plumbing for the DMS / dust / oxidant climatology hooks.

    Synthetic HAMMOZ-layout files (``(time[, mlev], lat, lon)``, descending
    latitude) on the T42 grid verify that a Hydra cfg with ``dms_file`` /
    ``dust_file`` / ``oxidants_file`` populates the corresponding forcing
    fields nonzero, and that grid mismatches raise instead of silently
    zeroing the emissions.
    """

    def _coords(self):
        from jcm.runners import build_coords
        return build_coords(
            _compose(["physics=echam", "grid=echam_t42_l8_sigma"])
        )

    def _model_latlon(self, coords):
        lat = np.asarray(coords.horizontal.latitudes) * 180.0 / np.pi
        lon = np.asarray(coords.horizontal.longitudes) * 180.0 / np.pi
        return lat, lon

    def _write_files(self, tmp, coords, lat_offset=0.0, nlev=None):
        """Write tiny synthetic DMS/dust/oxidant files in the HAMMOZ layout."""
        import xarray as xr
        lat, lon = self._model_latlon(coords)
        lat = lat[::-1] + lat_offset          # descending (N→S), file style
        nlat, nlon = lat.size, lon.size
        nlev = nlev if nlev is not None else coords.nodal_shape[0]
        time = np.array([f"2000-{m:02d}-15" for m in range(1, 13)],
                        dtype="datetime64[ns]")
        base = {"time": time, "lat": lat, "lon": lon}

        dms = Path(tmp) / "dms.nc"
        xr.Dataset(
            {"DMS_sea": (("time", "lat", "lon"),
                         np.full((12, nlat, nlon), 2.0),
                         {"units": "nanomol l-1"})},
            coords=base,
        ).to_netcdf(dms)

        dust = Path(tmp) / "dust.nc"
        xr.Dataset(
            {"pot_source": (("time", "lat", "lon"),
                            np.full((12, nlat, nlon), 1.5),
                            {"units": "1."})},
            coords=base,
        ).to_netcdf(dust)

        ox = Path(tmp) / "oxidants.nc"
        ox_vars = {
            v: (("time", "mlev", "lat", "lon"),
                np.full((12, nlev, nlat, nlon), 1.0e-9),
                {"units": "mole mole-1"})
            for v in ("OH_VMR_avrg", "NO3_VMR_avrg", "O3_VMR_avrg",
                      "H2O2_VMR_avrg")
        }
        ox_vars["hybm"] = (("mlev",), np.linspace(0.0, 1.0, nlev))
        xr.Dataset(
            ox_vars, coords={**base, "mlev": np.arange(nlev)},
        ).to_netcdf(ox)

        # The Tegen scheme's three mandatory static companions (#802).
        static = {"lat": lat, "lon": lon}
        pref = Path(tmp) / "dust_pref.nc"
        xr.Dataset({"source": (("lat", "lon"), np.full((nlat, nlon), 0.2))},
                   coords=static).to_netcdf(pref)
        soils = Path(tmp) / "dust_soils.nc"
        xr.Dataset(
            {f"type{i}": (("lat", "lon"),
                          np.full((nlat, nlon), 0.2 if i in (2, 3, 4, 6) else 0.0))
             for i in (2, 3, 4, 6, 13, 14, 15, 16, 17)},
            coords=static).to_netcdf(soils)
        regions = Path(tmp) / "dust_regions.nc"
        xr.Dataset(
            {"regions": (("lat", "lon"), np.full((nlat, nlon), 4.0))},
            coords=static).to_netcdf(regions)
        return (str(dms), str(dust), str(ox),
                [f"forcing.dust_preferential_file={pref}",
                 f"forcing.dust_soil_types_file={soils}",
                 f"forcing.dust_regions_file={regions}",
                 "forcing.dust_roughness_file=null"])

    def test_cfg_populates_all_three_fields_nonzero(self):
        import tempfile
        from jcm.forcing import WRAP_YEAR, TimeSeries
        from jcm.runners import build_forcing
        coords = self._coords()
        with tempfile.TemporaryDirectory() as tmp:
            dms, dust, ox, companions = self._write_files(tmp, coords)
            cfg = _compose([
                *_NULL_EMISSIONS,
                "physics=echam-jam", "grid=echam_t42_l8_sigma",
                f"forcing.dms_file={dms}",
                f"forcing.dust_file={dust}",
                *companions,
                f"forcing.oxidants_file={ox}",
                "forcing.oxidants_align=wrap_year",
            ])
            f = build_forcing(cfg, coords)
        nlon, nlat = coords.horizontal.nodal_shape
        nlev = coords.nodal_shape[0]
        for leaf, shape in [
            (f.dms_seawater, (12, nlon, nlat)),
            (f.dust_source, (12, nlon, nlat)),
            (f.oxidant_vmr["oh"], (12, nlev, nlon, nlat)),
            (f.oxidant_vmr["o3"], (12, nlev, nlon, nlat)),
        ]:
            self.assertIsInstance(leaf, TimeSeries)
            self.assertEqual(int(leaf.align_mode), WRAP_YEAR)
            self.assertEqual(leaf.values.shape, shape)
            self.assertGreater(float(np.abs(np.asarray(leaf.values)).min()),
                               0.0)
        # DMS converted nmol/L → kg/m³; dust clipped to 1.
        self.assertAlmostEqual(float(f.dms_seawater.values[0, 0, 0]),
                               2.0 * 6.21324e-8, places=12)
        self.assertEqual(float(f.dust_source.values.max()), 1.0)
        # kind=default parent keeps the aquaplanet cos²-lat SST profile.
        from jcm.forcing import default_forcing
        np.testing.assert_array_equal(
            np.asarray(f.sea_surface_temperature),
            np.asarray(default_forcing(coords.horizontal)
                       .sea_surface_temperature),
        )

    def test_null_paths_are_noops(self):
        from jcm.runners import build_forcing
        coords = self._coords()
        cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam", "grid=echam_t42_l8_sigma"])
        f = build_forcing(cfg, coords)
        # No files → no forcing at all (kind: default returns None).
        self.assertIsNone(f)

    def test_lat_mismatch_raises(self):
        import tempfile
        from jcm.runners import build_forcing
        coords = self._coords()
        with tempfile.TemporaryDirectory() as tmp:
            dms, _, _, _ = self._write_files(tmp, coords, lat_offset=3.0)
            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam", "grid=echam_t42_l8_sigma",
                            f"forcing.dms_file={dms}"])
            with self.assertRaisesRegex(ValueError, "latitudes"):
                build_forcing(cfg, coords)

    def test_year_pattern_in_dms_dust_rejected_loudly(self):
        # F3 (round 12): dms/dust are climatology-only single files — no
        # transient product is mirrored and their WRAP_YEAR readers do not
        # expand {year}. A {year} pattern must fail loudly at build time,
        # naming the contract, not reach xr.open_dataset as a literal-brace
        # file-not-found. (A bare `{` is Hydra override syntax, so the value
        # is double-quoted for Hydra to keep the literal braces.)
        from jcm.runners import build_forcing
        coords = self._coords()
        for key in ("dms_file", "dust_file"):
            with self.subTest(key):
                cfg = _compose([
                    *_NULL_EMISSIONS, "physics=echam-jam",
                    "grid=echam_t42_l8_sigma",
                    f'forcing.{key}="/x/{{year}}.nc"'])
                with self.assertRaisesRegex(
                        ValueError, rf"{key}.*climatology-only"):
                    build_forcing(cfg, coords)
        # The volcanic product holds every year in one file (#1190).
        cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam",
                        "grid=echam_t42_l8_sigma",
                        'forcing.volcanic_file="/x/{year}.nc"'])
        with self.assertRaisesRegex(ValueError, "volcanic_file.*every year"):
            build_forcing(cfg, coords)

    def test_oxidant_level_mismatch_raises(self):
        import tempfile
        from jcm.runners import build_forcing
        coords = self._coords()
        with tempfile.TemporaryDirectory() as tmp:
            _, _, ox, _ = self._write_files(tmp, coords,
                                         nlev=coords.nodal_shape[0] + 3)
            cfg = _compose([*_NULL_EMISSIONS, "physics=echam-jam", "grid=echam_t42_l8_sigma",
                            f"forcing.oxidants_file={ox}",
                            "forcing.oxidants_align=wrap_year"])
            with self.assertRaisesRegex(ValueError, "levels"):
                build_forcing(cfg, coords)


class TestEndToEnd(unittest.TestCase):
    """Tiny end-to-end runs at T31/L8.

    Kept fast so the push CI exercises the full ``runners.run`` +
    ``Model.run`` path.
    """

    def test_run_held_suarez_smoke(self):
        cfg = _compose([
            "physics=held_suarez",
            "grid=held_suarez_t31_l8",
            "run=smoke",
            "run.time_step=180",
            "run.total_time=2",
            "run.save_interval=1",
        ])
        predictions = run(cfg)
        self.assertEqual(predictions.dynamics.u_wind.shape[0], 2)

    def test_run_speedy_default_smoke(self):
        cfg = _compose([
            "run.time_step=720",
            "run.total_time=2",
            "run.save_interval=1",
        ])
        predictions = run(cfg)
        self.assertEqual(predictions.dynamics.u_wind.shape[0], 2)

    def test_run_held_suarez_jw_and_balanced_inits(self):
        # The non-chunked ``init.kind`` dispatch: jw and balanced_isothermal
        # must go through inject + ``Model.resume`` (not ``Model.run``).
        for init in ("jw", "balanced_isothermal"):
            cfg = _compose([
                "physics=held_suarez",
                "grid=held_suarez_t31_l8",
                f"init={init}" if init == "jw" else "init=balanced_isothermal",
                "run.time_step=180",
                "run.total_time=1",
                "run.save_interval=1",
            ])
            predictions = run(cfg)
            T = np.asarray(predictions.dynamics.temperature)
            self.assertTrue(np.isfinite(T).all(), f"init={init} produced NaNs")


class TestModeDispatch(unittest.TestCase):
    """Cover the ``run.mode = chunked / prescribed / scm`` dispatch paths."""

    def test_chunked_run_writes_per_chunk_netcdfs(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _compose([
                "physics=held_suarez",
                "grid=held_suarez_t31_l8",
                "run.time_step=180",
                "run.total_time=2",
                "run.save_interval=1",
                "run.chunk_days=1",
                f"run.output_prefix={tmpdir}/chunk",
            ])
            preds = run(cfg)
            # ``run_chunked`` returns a list of per-chunk health reports.
            self.assertIsInstance(preds, list)
            self.assertGreaterEqual(len(preds), 1)
            self.assertTrue(any(Path(tmpdir).glob("chunk_day*.nc")))

    def test_chunked_run_resumes_from_checkpoint(self):
        """``cfg.run.checkpoint_path`` makes a chunked run resumable.

        Drives ``run_chunked`` once for 1 of 2 chunks, then re-invokes
        with the same ``checkpoint_path`` and ``total_time=2`` and
        verifies the second invocation only steps the remaining chunk.
        """
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = f"{tmpdir}/run.ckpt"
            base_overrides = [
                "physics=held_suarez",
                "grid=held_suarez_t31_l8",
                "run.time_step=180",
                "run.save_interval=1",
                "run.chunk_days=1",
                f"run.output_prefix={tmpdir}/chunk",
                f"run.checkpoint_path={ckpt_path}",
            ]

            # First invocation: run only the first chunk (1 day total).
            cfg1 = _compose(base_overrides + ["run.total_time=1"])
            reports1 = run(cfg1)
            self.assertEqual(len(reports1), 1)
            self.assertTrue(Path(ckpt_path).exists())

            # The file carries the schema stamp, which is what lets a later
            # jcm migrate a changed carry field set rather than reject the
            # whole checkpoint (#731).
            import flax.serialization

            from jcm.checkpoint import SCHEMA_VERSION

            day1 = flax.serialization.msgpack_restore(
                Path(ckpt_path).read_bytes())
            self.assertEqual(int(day1["schema_version"]), SCHEMA_VERSION)
            self.assertAlmostEqual(float(day1["elapsed_days"]), 1.0)

            # Second invocation: total 2 days, but the first chunk
            # should be skipped because the checkpoint records day=1.
            cfg2 = _compose(base_overrides + ["run.total_time=2"])
            reports2 = run(cfg2)
            self.assertEqual(len(reports2), 1, "should run only the remaining chunk")
            self.assertAlmostEqual(reports2[0]["elapsed_days"], 2.0, places=5)

            # That chunk rotated the day-1 checkpoint to ``.prev`` instead of
            # overwriting the only restartable state.
            prev = Path(f"{ckpt_path}.prev")
            self.assertTrue(prev.exists())
            rotated = flax.serialization.msgpack_restore(prev.read_bytes())
            self.assertAlmostEqual(float(rotated["elapsed_days"]), 1.0)
            current = flax.serialization.msgpack_restore(
                Path(ckpt_path).read_bytes())
            self.assertAlmostEqual(float(current["elapsed_days"]), 2.0)

    def test_chunked_budget_uses_model_timestep(self):
        """The budget floor uses the step that advanced the model (#801)."""
        import tempfile
        import types

        from jcm.runners import run_chunked

        class _Dataset:
            def __init__(self):
                self.attrs = {}

            def to_netcdf(self, _path):
                pass

        for configured in ("null", "7"):
            with self.subTest(configured_time_step=configured):
                dataset = _Dataset()
                predictions = types.SimpleNamespace(
                    _predictions={},
                    params=None,
                    to_xarray=lambda: dataset,
                )
                predictions.on_host = lambda: predictions
                import jax_datetime as jdt
                model = types.SimpleNamespace(
                    dt_si=types.SimpleNamespace(m=1800.0),
                    start_time=jdt.to_datetime("2000-01-01"),
                    run_state=types.SimpleNamespace(time=jdt.to_datetime("2000-01-02")),
                    run=mock.Mock(return_value=predictions),
                )
                cfg = _compose([
                    f"run.time_step={configured}",
                    "run.total_time=1",
                    "run.save_interval=1",
                ])

                with tempfile.TemporaryDirectory() as tmpdir, \
                        mock.patch("jcm.diagnostics.check_health",
                                   return_value=(True, {})), \
                        mock.patch("jcm.diagnostics.print_report"), \
                        mock.patch("jcm.diagnostics.aerosol_budget_report",
                                   return_value=[]) as budget, \
                        mock.patch("jcm.runners.provenance.attrs",
                                   return_value={}), \
                        mock.patch("jcm.runners.provenance.write_sidecar"):
                    run_chunked(
                        cfg,
                        chunk_days=1,
                        output_prefix=f"{tmpdir}/chunk",
                        model=model,
                        forcing=object(),
                    )

                budget.assert_called_once_with(dataset, 1800.0)

    def test_chunked_run_passes_health_ceilings_from_cfg(self):
        """#1145: ``run.health.*`` reaches ``check_health`` as kwargs.

        ``run.default`` normally supplies 250.0/400.0; here they are
        overridden on the CLI to confirm ``run_chunked`` reads the *live*
        config rather than hardcoding the module defaults a second time.
        """
        import tempfile
        import types

        from jcm.runners import run_chunked

        class _Dataset:
            attrs = {}

            def to_netcdf(self, _path):
                pass

        predictions = types.SimpleNamespace(
            _predictions={}, params=None, to_xarray=lambda: _Dataset())
        predictions.on_host = lambda: predictions
        import jax_datetime as jdt
        model = types.SimpleNamespace(
            dt_si=types.SimpleNamespace(m=1800.0),
            start_time=jdt.to_datetime("2000-01-01"),
            run_state=types.SimpleNamespace(time=jdt.to_datetime("2000-01-02")),
            run=mock.Mock(return_value=predictions),
        )
        cfg = _compose([
            "run.total_time=1", "run.save_interval=1",
            "run.health.max_wind_speed=99.0",
            "run.health.max_temperature=null",
            "run.health.max_q_gkg=250.0",
        ])
        with tempfile.TemporaryDirectory() as tmpdir, \
                mock.patch("jcm.diagnostics.check_health",
                           return_value=(True, {})) as health, \
                mock.patch("jcm.diagnostics.print_report"), \
                mock.patch("jcm.diagnostics.aerosol_budget_report",
                           return_value=[]), \
                mock.patch("jcm.runners.provenance.attrs", return_value={}), \
                mock.patch("jcm.runners.provenance.write_sidecar"):
            run_chunked(cfg, chunk_days=1, output_prefix=f"{tmpdir}/chunk",
                        model=model, forcing=object())
        self.assertEqual(health.call_args.kwargs["max_wind_speed"], 99.0)
        self.assertIsNone(health.call_args.kwargs["max_temperature"])
        self.assertEqual(health.call_args.kwargs["max_q_gkg"], 250.0)

    def test_chunked_schedule_is_exact_seconds_to_a_sub_day_endpoint(self):
        """365 d + 1 h in 30-day chunks lands exactly on the end_time.

        Float-day bookkeeping made the final remainder 5.041666666666686 d,
        which no longer parses as whole seconds and aborted the run.
        """
        import tempfile

        import jax_datetime as jdt

        from jcm.date import parse_duration_seconds
        from jcm.runners import run_chunked

        class _Dataset:
            attrs = {}

            def to_netcdf(self, _path):
                pass

        predictions = types.SimpleNamespace(
            _predictions={}, params=None, to_xarray=lambda: _Dataset())
        predictions.on_host = lambda: predictions
        start = jdt.to_datetime("2001-01-01")
        state = types.SimpleNamespace(time=start)
        chunks = []

        def advance(**kwargs):
            seconds = parse_duration_seconds(kwargs["total_time"])
            chunks.append(seconds)
            state.time = state.time + jdt.Timedelta(
                days=seconds // 86400, seconds=seconds % 86400)
            return predictions

        model = types.SimpleNamespace(
            dt_si=types.SimpleNamespace(m=1800.0), start_time=start,
            run_state=state, run=mock.Mock(side_effect=advance),
            resume=mock.Mock(side_effect=advance))
        cfg = _compose(["run.total_time=null",
                        "run.end_time=2002-01-01T01:00:00",
                        "run.save_interval=1h"])
        with tempfile.TemporaryDirectory() as tmpdir, \
                mock.patch("jcm.diagnostics.check_health",
                           return_value=(True, {})), \
                mock.patch("jcm.diagnostics.print_report"), \
                mock.patch("jcm.diagnostics.aerosol_budget_report",
                           return_value=[]), \
                mock.patch("jcm.runners.provenance.attrs", return_value={}), \
                mock.patch("jcm.runners.provenance.write_sidecar"):
            run_chunked(cfg, chunk_days=30, output_prefix=f"{tmpdir}/c",
                        model=model, forcing=object())
        self.assertEqual(chunks, [30 * 86400] * 12 + [5 * 86400 + 3600])
        self.assertEqual(
            np.asarray(state.time.to_datetime64()).astype("datetime64[s]"),
            np.datetime64("2002-01-01T01:00:00", "s"))

        # A duration that is not whole seconds is still refused up front.
        bad = _compose(["run.total_time=0.1234567", "run.save_interval=1"])
        with self.assertRaisesRegex(ValueError, "whole-second"):
            run_chunked(bad, chunk_days=30, output_prefix="unused",
                        model=model, forcing=object())

    def test_prescribed_mode_resolves_a_delegated_timestep_without_building(self):
        """A delegating backend's step is read from its config group.

        The physics-only driver has no dycore of its own, but constructing a
        whole ne30L47 core just to read ``dt_seconds`` is not the way to get
        one.
        """
        from jcm.runners import _run_prescribed

        # A single state with no time axis carries no date: start_time is
        # required for it (see TestPrescribedStartTime).
        cfg = _compose(["dycore=pyses_ne30l47", "run.time_step=null",
                        "run.start_time=2000-01-01"])
        expected = object()

        with mock.patch("jcm.runners.build_model") as build, \
                mock.patch("jcm.runners.build_coords", return_value=object()), \
                mock.patch("jcm.runners.build_physics", return_value=object()), \
                mock.patch("jcm.runners.build_terrain", return_value=object()), \
                mock.patch("jcm.runners.build_forcing", return_value=object()), \
                mock.patch("jcm.runners.guard_emulator_ghg_forcing"), \
                mock.patch("jcm.runners.warn_on_config_traps"), \
                mock.patch("jcm.runners._load_states_from_cfg",
                           return_value=_ONE_STATE_FILE), \
                mock.patch(
                    "jcm.prescribed_state_model.PrescribedStateModel",
                ) as prescribed_cls:
            prescribed_cls.return_value.run.return_value = expected
            result = _run_prescribed(cfg)

        build.assert_not_called()
        self.assertIs(result, expected)
        self.assertEqual(
            prescribed_cls.call_args.kwargs["dt_seconds"], 900.0,
        )

    def test_prescribed_mode_prefers_a_supplied_model_over_the_config(self):
        """When the caller already built the model, it owns the step."""
        import types

        from jcm.runners import _run_prescribed

        cfg = _compose(["run.time_step=12", "run.start_time=2000-01-01"])
        owner = types.SimpleNamespace(dt_si=types.SimpleNamespace(m=1800.0))
        expected = object()

        with mock.patch("jcm.runners.build_model") as build, \
                mock.patch("jcm.runners.build_coords", return_value=object()), \
                mock.patch("jcm.runners.build_physics", return_value=object()), \
                mock.patch("jcm.runners.build_terrain", return_value=object()), \
                mock.patch("jcm.runners.build_forcing", return_value=object()), \
                mock.patch("jcm.runners.guard_emulator_ghg_forcing"), \
                mock.patch("jcm.runners.warn_on_config_traps"), \
                mock.patch("jcm.runners._load_states_from_cfg",
                           return_value=_ONE_STATE_FILE), \
                mock.patch(
                    "jcm.prescribed_state_model.PrescribedStateModel",
                ) as prescribed_cls:
            prescribed_cls.return_value.run.return_value = expected
            result = _run_prescribed(cfg, owner)

        build.assert_not_called()
        self.assertIs(result, expected)
        self.assertEqual(
            prescribed_cls.call_args.kwargs["dt_seconds"], 1800.0,
        )

    def test_scm_mode_preserves_explicit_zero_timestep(self):
        """Explicit zero reaches the SCM instead of triggering fallback."""
        import types

        from jcm.runners import _run_scm

        cfg = _compose(["run.time_step=0"])
        vertical = object()
        coords = types.SimpleNamespace(vertical=vertical)
        physics = object()
        states = object()
        column_states = object()
        expected = object()

        with mock.patch("jcm.runners.build_model") as build, \
                mock.patch("jcm.runners.build_coords", return_value=coords), \
                mock.patch("jcm.runners.build_physics", return_value=physics), \
                mock.patch("jcm.runners.warn_on_config_traps"), \
                mock.patch("jcm.runners._load_states_from_cfg",
                           return_value=(object(), states)), \
                mock.patch("jcm.runners._select_column", return_value=(
                    column_states, (1, 2, 3.0, 4.0))), \
                mock.patch(
                    "jcm.single_column_model.SingleColumnModel",
                ) as scm_cls:
            scm_cls.return_value.run.return_value = expected
            result = _run_scm(cfg)

        build.assert_not_called()
        self.assertIs(result, expected)
        self.assertEqual(scm_cls.call_args.kwargs["dt_seconds"], 0.0)

    def test_archive_fires_on_interval_crossing_not_divisibility(self):
        """``archive_ckpt_every`` need not divide ``chunk_days``.

        With 1-day chunks and a 1.5-day cadence the boundaries never land on
        an exact multiple; archiving keys on crossing each multiple, so the
        day-2 boundary (first past 1.5) and day-3 boundary (first past 3.0)
        both archive.
        """
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _compose([
                "physics=held_suarez",
                "grid=held_suarez_t31_l8",
                "run.time_step=180",
                "run.total_time=3",
                "run.save_interval=1",
                "run.chunk_days=1",
                "run.archive_ckpt_every=1.5",
                f"run.output_prefix={tmpdir}/chunk",
                f"run.checkpoint_path={tmpdir}/run.ckpt",
            ])
            run(cfg)
            archives = sorted(p.name for p in Path(tmpdir).glob("chunk_day*.ckpt"))
            self.assertEqual(archives, ["chunk_day2.ckpt", "chunk_day3.ckpt"])

    def test_archive_interval_is_float_tolerant(self):
        """A fractional cadence must not slip a chunk on binary rounding.

        Summing 0.3-day chunks reaches 0.8999999999999999, so an exact
        floor-quotient comparison would defer the nominal day-0.9 archive to
        day 1.2. Sub-day archives also need distinct names (``_day0p9``),
        while whole-day ones keep the plain ``_day30`` form.
        """
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _compose([
                "physics=held_suarez",
                "grid=held_suarez_t31_l8",
                "run.time_step=36",
                "run.total_time=1.2",
                "run.save_interval=0.3",
                "run.chunk_days=0.3",
                "run.archive_ckpt_every=0.9",
                f"run.output_prefix={tmpdir}/chunk",
                f"run.checkpoint_path={tmpdir}/run.ckpt",
            ])
            run(cfg)
            archives = sorted(p.name for p in Path(tmpdir).glob("chunk_day*.ckpt"))
            self.assertEqual(archives, ["chunk_day0p9.ckpt"])

    def test_chunked_resume_with_balanced_isothermal_init(self):
        """Resume-from-checkpoint bootstraps a template for state-based inits.

        The resume-from-checkpoint path must build both state pytrees (via
        ``bootstrap_state(balanced_isothermal_state(model))``) as
        deserialization templates before calling ``load_checkpoint``,
        otherwise the load raises on the uninitialised template (codex review
        on PR #479). Held-Suarez is the cheapest physics that supports
        ``init=balanced_isothermal``.
        """
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = f"{tmpdir}/run.ckpt"
            base_overrides = [
                "physics=held_suarez",
                "grid=held_suarez_t31_l8",
                "init=balanced_isothermal",
                "run.time_step=180",
                "run.save_interval=1",
                "run.chunk_days=1",
                f"run.output_prefix={tmpdir}/chunk",
                f"run.checkpoint_path={ckpt_path}",
            ]
            run(_compose(base_overrides + ["run.total_time=1"]))
            self.assertTrue(Path(ckpt_path).exists())
            reports2 = run(_compose(base_overrides + ["run.total_time=2"]))
            self.assertEqual(len(reports2), 1)
            self.assertAlmostEqual(reports2[0]["elapsed_days"], 2.0, places=5)

    def test_from_state_warm_start(self):
        """init=from_state loads a donor checkpoint with the clock reset.

        Donor: 2 sim-days of chunked Held-Suarez (checkpoint carries
        elapsed_days=2). A from_state run then integrates 1 day: it must
        run exactly one fresh chunk (clock reset — a checkpoint RESUME
        with total_time=1 would run nothing, since 2 > 1) and start from
        the donor's fields, not the cold-start profile.
        """
        import tempfile

        import numpy as np

        with tempfile.TemporaryDirectory() as tmpdir:
            donor_ckpt = f"{tmpdir}/donor.ckpt"
            common = [
                "physics=held_suarez",
                "grid=held_suarez_t31_l8",
                "run.time_step=180",
                "run.save_interval=1",
                "run.chunk_days=1",
            ]
            run(_compose(common + [
                "init=balanced_isothermal",
                "run.total_time=2",
                f"run.output_prefix={tmpdir}/donor",
                f"run.checkpoint_path={donor_ckpt}",
            ]))
            self.assertTrue(Path(donor_ckpt).exists())

            reports = run(_compose(common + [
                "init=from_state",
                f"init.file={donor_ckpt}",
                "run.total_time=1",
                f"run.output_prefix={tmpdir}/warm",
            ]))
            # Clock reset: one 1-day chunk ran, ending at elapsed day 1.
            self.assertEqual(len(reports), 1)
            self.assertAlmostEqual(reports[0]["elapsed_days"], 1.0, places=5)

            import xarray as xr
            donor_end = xr.open_dataset(f"{tmpdir}/donor_day2.nc")
            warm = xr.open_dataset(f"{tmpdir}/warm_day1.nc")
            cold = xr.open_dataset(f"{tmpdir}/donor_day1.nc")
            # The warm run's day-1 mean is far closer to the donor's
            # evolved day-2 state than to the cold start's day-1 (the
            # donor fields, one further day evolved).
            d_warm = float(np.abs(warm.temperature.values
                                  - donor_end.temperature.values).mean())
            d_cold = float(np.abs(cold.temperature.values
                                  - donor_end.temperature.values).mean())
            self.assertLess(d_warm, d_cold)
            # The dycore sim_time must reset too: dates/forcing/output
            # timestamps derive from it, not from the chunk counter. The
            # warm run's output must be stamped ~day 1, EARLIER than the
            # donor's day-2 file — without the with_sim_time reset it
            # inherits the donor clock and stamps ~day 3.
            self.assertLess(float(np.asarray(warm.time.max())),
                            float(np.asarray(donor_end.time.max())))

    def test_chunked_run_resumes_across_the_humidity_representation(self):
        """A chunked run's checkpoint resumes after ``dycore.nodal_humidity`` flips.

        The first chunk runs with spectral humidity, the second resumes the
        same checkpoint with gridpoint humidity (the default), and a third
        flips back: each resume converts the stored humidity by shape and
        runs only the remaining chunk.
        """
        import tempfile

        import flax.serialization
        import numpy as np

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = f"{tmpdir}/run.ckpt"
            base = [
                "physics=held_suarez",
                "grid=held_suarez_t31_l8",
                "run.time_step=180",
                "run.save_interval=1",
                "run.chunk_days=1",
                f"run.output_prefix={tmpdir}/chunk",
                f"run.checkpoint_path={ckpt_path}",
            ]

            def stored_q_shape():
                raw = flax.serialization.msgpack_restore(Path(ckpt_path).read_bytes())
                return np.asarray(raw["dycore"]["tracers.specific_humidity"]).shape

            reports = run(_compose(base + ["run.total_time=1",
                                           "dycore.nodal_humidity=false"]))
            self.assertEqual(len(reports), 1)
            spectral_shape = stored_q_shape()

            reports = run(_compose(base + ["run.total_time=2"]))
            self.assertEqual(len(reports), 1)
            self.assertAlmostEqual(reports[0]["elapsed_days"], 2.0, places=5)
            gridpoint_shape = stored_q_shape()
            self.assertNotEqual(spectral_shape, gridpoint_shape)
            self.assertEqual(len(gridpoint_shape), 3)

            reports = run(_compose(base + ["run.total_time=3",
                                           "dycore.nodal_humidity=false"]))
            self.assertEqual(len(reports), 1)
            self.assertAlmostEqual(reports[0]["elapsed_days"], 3.0, places=5)
            self.assertEqual(stored_q_shape(), spectral_shape)

    def test_from_state_hashes_without_env_switch_and_enters_run_hash(self):
        """#937: a warm start always records its donor state's content digest.

        Every other input's content hash is opt-in (``JCM_HASH_INPUTS=1``) —
        JAM boundary files run to several GB and most runs read many of
        them. The donor state is different: it is one file, and it IS the
        run's identity (a copy to another machine keeps its content but not
        its path/size/mtime), so the CLI door's startup preflight
        (``_preflight_from_state_init``, called from ``run`` before the
        fresh-start/resume branch is even chosen — #1112) always records a
        sha256 of it. That digest must also change ``run_hash``: two runs
        differing only in which state they warm-started from must not share
        one hash, or a sweep arm would be indistinguishable from its control.

        Both donors use the SAME path, with its content replaced in place
        and its mtime pinned to a fixed value (Codex review on #1112: with
        two different paths, ``hash_a != hash_b`` would hold even if the
        digest were dropped entirely, since ``run_hash``'s input map is
        keyed by path — that would prove nothing about the digest itself).
        Holding path, size and mtime fixed isolates content as the only
        variable, and the second half pins the mechanism: stripping the
        digest back out (as if ``force_hash`` had no effect) collapses the
        two otherwise-identical records onto one ``run_hash``.
        """
        import tempfile

        from jcm import provenance
        from jcm.checkpoint import save_checkpoint
        from jcm.initial_states import balanced_isothermal_state, jw_state
        from jcm.runners import _preflight_from_state_init, build_model

        common = [
            "physics=held_suarez",
            "grid=held_suarez_t31_l8",
            "run.time_step=180",
            "run.save_interval=1",
            "run.chunk_days=1",
        ]

        def _snapshot(donor, pin_mtime):
            """Record provenance for ``donor`` at its CURRENT content.

            ``pin_mtime`` forces the file's mtime before recording, so two
            calls against the same path differ (if at all) only in what
            ``describe_input`` reads off disk when it hashes.
            """
            os.utime(donor, (pin_mtime, pin_mtime))
            provenance.start_run()
            _preflight_from_state_init(_compose(
                common + ["init=from_state", f"init.file={donor}"]))
            prov = provenance.collect()
            return prov["inputs"][donor], prov["run_hash"]

        with tempfile.TemporaryDirectory() as tmpdir:
            donor = f"{tmpdir}/donor.ckpt"  # ONE path for both states.
            model = build_model(_compose(common + ["run.total_time=1"]))

            model.bootstrap_state(jw_state(model))
            save_checkpoint(model, donor)
            size_a = os.path.getsize(donor)
            fixed_mtime = os.path.getmtime(donor)

            env = {k: v for k, v in os.environ.items()
                   if k != "JCM_HASH_INPUTS"}
            with mock.patch.dict(os.environ, env, clear=True):
                entry_a, hash_a = _snapshot(donor, fixed_mtime)

                model.bootstrap_state(balanced_isothermal_state(model))
                save_checkpoint(model, donor)
                # Same pytree shapes/dtypes as the jw donor (same model,
                # only the field VALUES differ) -> msgpack serializes to
                # the identical byte length. If this ever stops holding,
                # the test needs a padding strategy instead; it must not
                # silently start comparing differently-sized descriptors.
                self.assertEqual(
                    os.path.getsize(donor), size_a,
                    "jw/balanced_isothermal donors no longer serialize to "
                    "equal byte lengths; this test's (size, mtime) control "
                    "no longer isolates the content digest.")
                entry_b, hash_b = _snapshot(donor, fixed_mtime)

                # Path (dict key), size and mtime are now all identical —
                # only the digest can still distinguish the two records.
                self.assertEqual(entry_a["size"], entry_b["size"])
                self.assertEqual(entry_a["mtime"], entry_b["mtime"])
                self.assertRegex(entry_a["sha256"], r"^[0-9a-f]{64}$")
                self.assertRegex(entry_b["sha256"], r"^[0-9a-f]{64}$")
                self.assertNotEqual(entry_a["sha256"], entry_b["sha256"])
                # The digest reaches run_hash: a sweep arm and its control,
                # differing only in initial state, hash differently.
                self.assertNotEqual(hash_a, hash_b)

                # Pin the mechanism: with the digest stripped back out of
                # the record (describe_input ignores force_hash), path,
                # size and mtime are ALL that is left to distinguish the
                # two donors — and they are now identical, so the two
                # run_hash values must collapse onto one.
                _real_describe_input = provenance.describe_input

                def _describe_without_hash(path, *, force_hash=False):
                    return _real_describe_input(path, force_hash=False)

                with mock.patch.object(provenance, "describe_input",
                                       side_effect=_describe_without_hash):
                    model.bootstrap_state(balanced_isothermal_state(model))
                    save_checkpoint(model, donor)
                    self.assertEqual(os.path.getsize(donor), size_a)
                    _, hash_b_nodigest = _snapshot(donor, fixed_mtime)

                    model.bootstrap_state(jw_state(model))
                    save_checkpoint(model, donor)
                    self.assertEqual(os.path.getsize(donor), size_a)
                    _, hash_a_nodigest = _snapshot(donor, fixed_mtime)

                self.assertEqual(hash_a_nodigest, hash_b_nodigest)

    def test_from_state_resume_hashes_the_same_donor_as_the_fresh_start(self):
        """Codex review on #1112 (P1): a resumed chunk must hash the SAME donor.

        ``_state_from_file`` only runs on the first, FRESH chunk of a
        ``from_state`` run — a process that restarts after preemption and
        finds ``run.checkpoint_path`` already on disk takes the resume
        branch in ``run_chunked`` instead and never calls it. Before this
        fix, that meant a resumed process's provenance held only the
        unhashed ``(size, mtime)`` descriptor ``_resolve_data_path`` always
        records, while the original fresh process's held the sha256 one —
        two chunks of the SAME warm-started run disagreeing on ``run_hash``.
        Re-invoking ``run`` with IDENTICAL overrides against an
        already-complete checkpoint (the resume branch, with no further
        integration left to do) must now match a fresh invocation's
        provenance bit for bit.
        """
        import tempfile

        from jcm import provenance
        from jcm.runners import run

        common = [
            "physics=held_suarez",
            "grid=held_suarez_t31_l8",
            "run.time_step=180",
            "run.save_interval=1",
            "run.chunk_days=1",
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            donor_ckpt = f"{tmpdir}/donor.ckpt"
            run(_compose(common + [
                "init=balanced_isothermal",
                "run.total_time=1",
                f"run.output_prefix={tmpdir}/donor",
                f"run.checkpoint_path={donor_ckpt}",
            ]))

            warm_overrides = common + [
                "init=from_state",
                f"init.file={donor_ckpt}",
                "run.total_time=1",
                f"run.output_prefix={tmpdir}/warm",
                f"run.checkpoint_path={tmpdir}/warm.ckpt",
            ]
            # Fresh: no warm.ckpt exists yet, so run_chunked takes the
            # first_fresh_chunk branch and calls _state_from_file.
            run(_compose(warm_overrides))
            fresh_prov = provenance.collect()

            # Re-invoke with the IDENTICAL overrides: warm.ckpt now already
            # holds the completed run, so run_chunked takes the RESUME
            # branch (restores warm.ckpt, never calls _state_from_file) and
            # finds nothing left to integrate. This is exactly the restart-
            # after-preemption shape, collapsed into one process.
            run(_compose(warm_overrides))
            resumed_prov = provenance.collect()

        fresh_entry = fresh_prov["inputs"][donor_ckpt]
        resumed_entry = resumed_prov["inputs"][donor_ckpt]
        self.assertRegex(fresh_entry["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(fresh_entry["sha256"], resumed_entry["sha256"])
        self.assertEqual(fresh_prov["run_hash"], resumed_prov["run_hash"])

    def test_from_state_unstamped_donor_needs_an_explicit_assertion(self):
        """A pre-3.0 donor is refused until ``init.unstamped_scale`` says so.

        End-to-end through Hydra, because the escape hatch is only useful
        if the override grammar can express it: the leaf names contain
        dots, so the value is a list of ``"name=factor"`` entries rather
        than a mapping (#731).
        """
        import tempfile

        import flax.serialization
        import jax

        import numpy as np

        from jcm.runners import build_model

        with tempfile.TemporaryDirectory() as tmpdir:
            common = [
                "physics=held_suarez",
                "grid=held_suarez_t31_l8",
                "run.time_step=180",
                "run.save_interval=1",
                "run.chunk_days=1",
            ]
            donor_cfg = _compose(common + ["run.total_time=1"])
            donor = build_model(donor_cfg)
            donor.bootstrap_state()
            # The pre-#731 payload: positional leaf lists and no stamp.
            legacy = f"{tmpdir}/legacy.ckpt"
            Path(legacy).write_bytes(flax.serialization.to_bytes({
                "elapsed_days": 1.0,
                "dycore_leaves": [
                    np.asarray(x) for x in
                    jax.tree_util.tree_leaves(donor.dycore_state)],
                "physics_leaves": [
                    np.asarray(x) for x in
                    jax.tree_util.tree_leaves(donor.physics_carry)],
            }))

            warm = common + [
                "init=from_state",
                f"init.file={legacy}",
                "run.total_time=1",
                f"run.output_prefix={tmpdir}/warm",
            ]
            with self.assertRaises(ValueError) as ctx:
                run(_compose(warm))
            self.assertIn("unstamped_scale", str(ctx.exception))

            reports = run(_compose(warm + [
                'init.unstamped_scale=["tracers.specific_humidity=1000"]',
            ]))
            self.assertEqual(len(reports), 1)
            self.assertAlmostEqual(reports[0]["elapsed_days"], 1.0, places=5)

    def _write_state_file(self, path):
        # Run a tiny full simulation and dump it so the prescribed/scm modes
        # have a JCM-shaped state to load.
        cfg = _compose([
            "physics=held_suarez",
            "grid=held_suarez_t31_l8",
            "run.time_step=180",
            "run.total_time=2",
            "run.save_interval=1",
        ])
        preds = run(cfg)
        preds.to_xarray().to_netcdf(path)

    def test_prescribed_mode_runs_from_state_file(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / "state.nc"
            self._write_state_file(str(state_file))
            cfg = _compose([
                "physics=held_suarez",
                "grid=held_suarez_t31_l8",
                "run.time_step=180",
                "run.mode=prescribed",
                f"run.state_file={state_file}",
            ])
            preds = run(cfg)
            self.assertEqual(preds.tendencies.temperature.shape[0], 2)
            # No run.start_time: the dated (v3) state file dates itself, so
            # the diagnosed states carry the file's own exact times.
            with xr.open_dataset(state_file) as written:
                file_times = written.time.values.astype("datetime64[s]")
            np.testing.assert_array_equal(
                np.asarray(preds.to_xarray().time.values).astype(
                    "datetime64[s]"), file_times)

    def test_scm_mode_picks_column_from_state_file(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / "state.nc"
            self._write_state_file(str(state_file))
            cfg = _compose([
                "physics=held_suarez",
                "grid=held_suarez_t31_l8",
                "run.time_step=180",
                "run.mode=scm",
                f"run.state_file={state_file}",
                "run.column.lat_deg=0.0",
                "run.column.lon_deg=0.0",
            ])
            preds = run(cfg)
            # SCM output is 1-D in level with a leading time axis.
            self.assertEqual(preds.tendencies.temperature.shape, (2, 8))


class TestMainCLI(unittest.TestCase):
    """Smoke-test the Hydra CLI entry point at ``jcm.main``."""

    def test_main_writes_netcdf(self):
        # Hydra's testing helpers compose the same config the CLI would and
        # invoke the entry point; this covers ``main`` + ``resolve_output_path``
        # + ``save_predictions`` without spawning a subprocess.
        import tempfile
        from hydra.experimental.callback import Callback  # noqa: F401  (Hydra check)
        from jcm import main as main_module

        with tempfile.TemporaryDirectory() as tmpdir:
            with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
                cfg = compose(
                    config_name="config",
                    overrides=[
                        "physics=held_suarez",
                        "grid=held_suarez_t31_l8",
                        "run.time_step=180",
                        "run.total_time=2",
                        "run.save_interval=1",
                        f"run.output={tmpdir}/cli_test.nc",
                    ],
                    return_hydra_config=True,
                )
                # Hydra's runtime config isn't normally available outside the
                # ``@hydra.main`` decorator; resolve it manually for the test.
                from hydra.core.hydra_config import HydraConfig
                HydraConfig.instance().set_config(cfg)
                main_module.main.__wrapped__(cfg)
            self.assertTrue(Path(tmpdir, "cli_test.nc").exists())


class TestConfigureHostDeviceCount(unittest.TestCase):
    """In-process control flow of the CPU device-count helper.

    The real multi-device branches are exercised by the subprocess-based
    sharding tests (coverage can't see those). Here we mock the jax calls so
    the test is deterministic and never actually changes the process-wide
    device count, while still covering the no-op, idempotent ``XLA_FLAGS``
    append, and "backend already live" warning paths.
    """

    _FLAG = "--xla_cpu_enable_concurrency_optimized_scheduler=false"

    def setUp(self):
        self._saved_flags = os.environ.get("XLA_FLAGS")

    def tearDown(self):
        if self._saved_flags is None:
            os.environ.pop("XLA_FLAGS", None)
        else:
            os.environ["XLA_FLAGS"] = self._saved_flags

    def test_noop_for_single_or_none(self):
        os.environ.pop("XLA_FLAGS", None)
        for n in (None, 0, 1):
            configure_host_device_count(n)
            # A no-op must not touch the device count or the env.
            self.assertNotIn("XLA_FLAGS", os.environ)

    def test_appends_serialized_collective_flag(self):
        os.environ.pop("XLA_FLAGS", None)
        with mock.patch("jax.config.update"), \
                mock.patch("jax.device_count", return_value=4):
            configure_host_device_count(4)
        self.assertIn(self._FLAG, os.environ["XLA_FLAGS"])

    def test_flag_append_is_idempotent(self):
        os.environ["XLA_FLAGS"] = f"--foo {self._FLAG}"
        with mock.patch("jax.config.update"), \
                mock.patch("jax.device_count", return_value=4):
            configure_host_device_count(4)
        self.assertEqual(os.environ["XLA_FLAGS"].count(self._FLAG), 1)

    def test_warns_when_backend_already_live(self):
        # config.update raising RuntimeError mimics a backend that is already
        # initialised (the CLI case); device_count then falls short of the
        # request, so the helper must warn rather than silently proceed.
        os.environ.pop("XLA_FLAGS", None)
        with mock.patch("jax.config.update", side_effect=RuntimeError), \
                mock.patch("jax.device_count", return_value=1):
            with self.assertLogs("jcm.runners", level="WARNING") as cm:
                configure_host_device_count(8)
        self.assertTrue(any("already initialised" in m for m in cm.output))


class TestBuilderErrorAndSelectorPaths(unittest.TestCase):
    """Config-validation and selector branches of the ``build_*`` helpers.

    All of these are config-only paths (no dycore construction, no
    integration), so they stay cheap in the fast sweep.
    """

    def test_build_coords_hybrid_unsupported_layers_raises(self):
        cfg = _compose(["grid=echam_t63_l47_hybrid"])
        cfg.grid.layers = 13  # no pre-tuned hybrid table for 13 levels
        with self.assertRaisesRegex(ValueError, "not pre-configured"):
            build_coords(cfg)

    def test_build_coords_hybrid_l47(self):
        cfg = _compose(["grid=echam_t63_l47_hybrid"])
        # Shrink the horizontal so the test stays cheap; the point is the
        # hybrid-vertical branch.
        cfg.grid.spectral_truncation = 21
        coords = build_coords(cfg)
        from dinosaur.hybrid_coordinates import HybridCoordinates
        self.assertIsInstance(coords.vertical, HybridCoordinates)
        self.assertEqual(coords.nodal_shape[0], 47)

    def test_build_coords_unknown_vertical_raises(self):
        cfg = _compose()
        cfg.grid.vertical = "isentropic"
        with self.assertRaisesRegex(ValueError, "Unknown grid.vertical"):
            build_coords(cfg)

    def test_build_terrain_unknown_kind_raises(self):
        cfg = _compose()
        cfg.terrain.kind = "flat_earth"
        with self.assertRaisesRegex(ValueError, "Unknown terrain.kind"):
            build_terrain(cfg, coords=None)

    def test_build_forcing_unknown_kind_raises(self):
        from jcm.runners import build_forcing
        cfg = _compose()
        cfg.forcing.kind = "bogus"
        with self.assertRaisesRegex(ValueError, "Unknown forcing.kind"):
            build_forcing(cfg, coords=None)

    def test_build_forcing_without_forcing_block_is_none(self):
        # A config with no ``forcing`` group at all must fall through every
        # attach helper untouched and return None (Model then defaults to
        # the aquaplanet forcing).
        from omegaconf import OmegaConf
        from jcm.runners import build_forcing
        self.assertIsNone(build_forcing(OmegaConf.create({}), coords=None))

    def test_build_physics_requires_terms_or_builder(self):
        from omegaconf import OmegaConf
        cfg = OmegaConf.create({"physics": {"terms": None}})
        with self.assertRaisesRegex(ValueError, "physics.terms is required"):
            build_physics(cfg)

    def test_build_physics_null_term_entry_is_skipped(self):
        # Hydra's `~`-removal / explicit null idiom disables a term.
        cfg = _compose(["physics=held_suarez", "grid=held_suarez_t31_l8"])
        baseline_n = len(build_physics(cfg).terms)
        cfg.physics.terms["held_suarez"] = None
        self.assertEqual(len(build_physics(cfg).terms), baseline_n - 1)

    def test_build_term_without_target_raises(self):
        from jcm.runners import _build_term
        with self.assertRaisesRegex(ValueError, "_target_"):
            _build_term("broken_term", {"params": {}})

    def test_build_diffusion_pinned_echam_kinds(self):
        from omegaconf import OmegaConf
        from jcm.diffusion import DiffusionFilter

        for kind, factory in (
            ("echam_t63_l47", DiffusionFilter.echam_t63_l47),
            ("echam_t85_l47", DiffusionFilter.echam_t85_l47),
        ):
            cfg = OmegaConf.create({"diffusion": {"kind": kind}})
            diffusion = build_diffusion(cfg)
            expected = factory()
            self.assertEqual(
                float(diffusion.temp_timescale), float(expected.temp_timescale),
                f"kind={kind} did not pin the matching factory",
            )
            # The lmidatm profiles are level-dependent (del2 at top),
            # unlike the uniform SPEEDY default.
            self.assertIsNotNone(diffusion.level_orders_temp)

    @staticmethod
    def _grid_cfg(layers, truncation, kind="auto", vertical="hybrid"):
        from omegaconf import OmegaConf
        return OmegaConf.create({
            "diffusion": {"kind": kind},
            "grid": {"vertical": vertical, "layers": layers,
                     "spectral_truncation": truncation},
        })

    def test_build_diffusion_auto_picks_lmidatm_for_every_echam_grid(self):
        """Every shipped hybrid grid must get its ECHAM lmidatm profile.

        Regression for #579: ``auto`` matched on ``layers == 47``, so the L95
        middle-atmosphere grids — which exist precisely to resolve the
        stratosphere — silently received SPEEDY's uniform profile instead.
        """
        from jcm.diffusion import DiffusionFilter

        for layers, truncation in ((47, 63), (47, 85), (47, 106), (47, 119),
                                   (95, 63), (95, 106), (95, 119)):
            with self.subTest(layers=layers, truncation=truncation):
                diffusion = build_diffusion(self._grid_cfg(layers, truncation))
                expected = DiffusionFilter.echam_lmidatm(truncation, layers)
                self.assertEqual(float(diffusion.temp_timescale),
                                 float(expected.temp_timescale))
                self.assertEqual(len(diffusion.level_orders_temp), layers)

    def test_build_diffusion_auto_warns_when_falling_back_on_a_hybrid_grid(self):
        """The SPEEDY fallback on an ECHAM-family grid must not be silent."""
        from jcm.diffusion import DiffusionFilter

        with self.assertLogs("jcm.diffusion", level="WARNING") as captured:
            diffusion = build_diffusion(self._grid_cfg(layers=31, truncation=63))
        self.assertEqual(float(diffusion.temp_timescale),
                         float(DiffusionFilter.default().temp_timescale))
        self.assertIn("no ECHAM lmidatm profile", "\n".join(captured.output))

    def test_build_diffusion_auto_stays_silent_for_non_hybrid_grids(self):
        """SPEEDY/Held-Suarez sigma grids are tuned for the uniform profile."""
        import logging

        from jcm.diffusion import DiffusionFilter

        with self.assertNoLogs("jcm.diffusion", level=logging.WARNING):
            diffusion = build_diffusion(
                self._grid_cfg(layers=8, truncation=31, vertical="sigma"))
        self.assertEqual(float(diffusion.temp_timescale),
                         float(DiffusionFilter.default().temp_timescale))

    def test_build_diffusion_rejects_a_profile_of_the_wrong_length(self):
        """Pinning an L47 profile on an L95 grid must fail with a clear error.

        Previously this surfaced deep inside the spectral filter as
        "objects cannot be broadcast to a single shape ... (95, 213, 108)
        and (47,)", which named neither the config key nor the grid (#579).
        """
        cfg = self._grid_cfg(layers=95, truncation=106, kind="echam_t85_l47")
        with self.assertRaisesRegex(ValueError, r"47 levels .* grid has 95 levels"):
            build_diffusion(cfg)

    def test_build_diffusion_unknown_kind_raises(self):
        from omegaconf import OmegaConf
        cfg = OmegaConf.create({"diffusion": {"kind": "del99"}})
        with self.assertRaisesRegex(ValueError, "Unknown diffusion.kind"):
            build_diffusion(cfg)

    def test_maybe_add_sponge_appends_upper_sponge_term(self):
        from jcm.physics.dissipation import UpperSponge
        from jcm.physics.held_suarez.held_suarez_physics import (
            held_suarez_physics,
        )
        from jcm.runners import maybe_add_sponge

        from jcm.physics.dissipation.upper_sponge import (
            ECHAM_ENSPODI, ECHAM_SPONGE_TIMESCALE_S,
        )

        # run=longrun carries ECHAM's sponge: one level, spdrag, enspodi = 1.
        cfg = _compose(["physics=held_suarez", "grid=held_suarez_t31_l8",
                        "run=longrun"])
        physics = held_suarez_physics()
        n_before = len(physics.terms)
        with_sponge = maybe_add_sponge(physics, cfg)
        self.assertEqual(len(with_sponge.terms), n_before + 1)
        sponge_term = with_sponge.terms[-1]
        self.assertIsInstance(sponge_term, UpperSponge)
        self.assertEqual(sponge_term.n_sponge_levels, 1)
        self.assertEqual(sponge_term.sponge_timescale_s,
                         ECHAM_SPONGE_TIMESCALE_S)
        self.assertEqual(sponge_term.enspodi, ECHAM_ENSPODI)

        # Explicit timescale/enspodi overrides reach the term.
        cfg_custom = _compose(["physics=held_suarez",
                               "grid=held_suarez_t31_l8", "run=longrun",
                               "run.sponge.levels=3",
                               "run.sponge.timescale_h=2.0",
                               "run.sponge.enspodi=2.0"])
        custom = maybe_add_sponge(physics, cfg_custom).terms[-1]
        self.assertEqual(custom.n_sponge_levels, 3)
        self.assertEqual(custom.sponge_timescale_s, 7200.0)
        self.assertEqual(custom.enspodi, 2.0)

        # Default config has sponge disabled -> pass-through, same object.
        cfg_off = _compose(["physics=held_suarez", "grid=held_suarez_t31_l8"])
        self.assertIs(maybe_add_sponge(physics, cfg_off), physics)

    def test_pyses_refuses_the_run_group_sponge(self):
        """The lon-lat upper sponge cannot run on pySES columns: refused, not
        silently dropped.
        """
        from jcm.runners import build_model
        cfg = _compose(["dycore=pyses_ne30l47", "run.sponge.levels=1"])
        with self.assertRaisesRegex(ValueError, "lid_sponge"):
            build_model(cfg)


class TestUserLevelTableGrid(unittest.TestCase):
    """``grid.level_table``: a hybrid grid that names its own half-level table."""

    _OFFLINE = ["terrain=aquaplanet", "forcing=default",
                "forcing.ozone_file=analytic", "physics.land_model=prescribed"]

    @staticmethod
    def _l95_subset_table(indices=(0, 10, 20, 30, 40, 55, 70, 80, 90, 95)):
        from jcm.physics.echam.echam_levels import get_echam_levels
        full = get_echam_levels(95)
        idx = list(indices)
        return {"a": np.asarray(full.a_boundaries, np.float64)[idx].tolist(),
                "b": np.asarray(full.b_boundaries, np.float64)[idx].tolist()}

    def _cfg(self, table, layers=None, extra=()):
        cfg = _compose(["grid=echam_t63_l47_hybrid", "grid.spectral_truncation=21",
                        *extra])
        cfg.grid.layers = layers
        cfg.grid.level_table = table
        return cfg

    def test_default_is_null_and_keeps_the_builtin_table(self):
        cfg = _compose(["grid=echam_t63_l47_hybrid", "grid.spectral_truncation=21"])
        self.assertIsNone(cfg.grid.level_table)
        self.assertEqual(build_coords(cfg).vertical.layers, 47)

    def test_inline_table_sets_the_vertical_and_the_layer_count(self):
        table = self._l95_subset_table()
        coords = build_coords(self._cfg(table))
        self.assertEqual(coords.nodal_shape[0], 9)
        np.testing.assert_allclose(np.asarray(coords.vertical.a_boundaries),
                                   table["a"], rtol=1e-6)

    def test_builtin_values_as_a_table_equal_layers_47(self):
        from jcm.physics.echam.echam_levels import get_echam_levels
        built_in = get_echam_levels(47)
        table = {"a": np.asarray(built_in.a_boundaries, np.float64).tolist(),
                 "b": np.asarray(built_in.b_boundaries, np.float64).tolist()}
        user = build_coords(self._cfg(table, layers=47)).vertical
        ref = build_coords(_compose(["grid=echam_t63_l47_hybrid",
                                     "grid.spectral_truncation=21"])).vertical
        np.testing.assert_array_equal(np.asarray(user.a_boundaries),
                                      np.asarray(ref.a_boundaries))
        np.testing.assert_array_equal(np.asarray(user.b_boundaries),
                                      np.asarray(ref.b_boundaries))
        # ... and the identical hyperdiffusion profile, the built-in index table
        d_user = build_diffusion(self._cfg(table, layers=47))
        d_ref = build_diffusion(_compose(["grid=echam_t63_l47_hybrid",
                                          "grid.spectral_truncation=21"]))
        np.testing.assert_array_equal(d_user.level_orders_temp,
                                      d_ref.level_orders_temp)

    def test_file_table_resolves_like_the_inline_one(self):
        import tempfile
        table = self._l95_subset_table()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "vct.nc")
            xr.Dataset({"vct_a": ("nvclev", table["a"]),
                        "vct_b": ("nvclev", table["b"])}).to_netcdf(path)
            from_file = build_coords(self._cfg(path)).vertical
        inline = build_coords(self._cfg(table)).vertical
        np.testing.assert_array_equal(np.asarray(from_file.a_boundaries),
                                      np.asarray(inline.a_boundaries))

    def test_layers_must_agree_with_the_table(self):
        with self.assertRaisesRegex(ValueError, "grid.layers=47 .* 9 layers"):
            build_coords(self._cfg(self._l95_subset_table(), layers=47))

    def test_level_table_needs_a_hybrid_grid(self):
        from omegaconf import open_dict
        cfg = _compose(["grid=speedy_t31_l8"])
        with open_dict(cfg.grid):   # only the hybrid grid configs declare the key
            cfg.grid.level_table = self._l95_subset_table()
        with self.assertRaisesRegex(ValueError, "set grid.vertical=hybrid"):
            build_coords(cfg)

    def test_surface_first_table_is_rejected_not_flipped(self):
        table = self._l95_subset_table()
        reversed_table = {"a": table["a"][::-1], "b": table["b"][::-1]}
        with self.assertRaisesRegex(ValueError, "SURFACE-FIRST"):
            build_coords(self._cfg(reversed_table))

    def test_auto_diffusion_maps_the_profile_by_pressure(self):
        cfg = self._cfg(self._l95_subset_table())
        cfg.grid.spectral_truncation = 63   # tabulated for L95 (T31 only for L47)
        cfg.diffusion = {"kind": "auto"}
        import logging
        with self.assertNoLogs("jcm.diffusion", level=logging.WARNING):
            diffusion = build_diffusion(cfg)
        self.assertEqual(len(diffusion.level_orders_temp), 9)
        self.assertEqual(int(diffusion.level_orders_temp[0]), 1)
        self.assertEqual(int(diffusion.level_orders_temp[-1]), 4)

    def test_build_model_constructs_on_the_user_table(self):
        cfg = _compose(["physics=echam", "grid=echam_t63_l47_hybrid",
                        "grid.spectral_truncation=21", *self._OFFLINE,
                        "run.time_step=10", "init=jw"])
        cfg.grid.layers = None
        cfg.grid.level_table = self._l95_subset_table()
        model = build_model(cfg)
        self.assertEqual(model.coords.vertical.layers, 9)

    @pytest.mark.slow
    def test_user_table_model_takes_a_finite_step(self):
        cfg = _compose(["physics=echam", "grid=echam_t63_l47_hybrid",
                        "grid.spectral_truncation=21", *self._OFFLINE,
                        "run.time_step=10", "init=jw"])
        cfg.grid.layers = None
        cfg.grid.level_table = self._l95_subset_table()
        model = build_model(cfg)
        preds = model.run(save_interval=10 / 1440, total_time=10 / 1440)
        temperature = np.asarray(preds.dynamics.temperature)
        self.assertEqual(temperature.shape[1], 9)
        self.assertTrue(np.all(np.isfinite(temperature)))

    def test_prefetch_enumerator_skips_bundles_for_a_user_table(self):
        # tools/benchmark.py must not warm the built-in-table bundle for a grid
        # that names its own levels, even at a published (grid, nlev).
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "_bench", Path(__file__).parent.parent / "tools" / "benchmark.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        from omegaconf import OmegaConf
        base = {"grid": {"spectral_truncation": 63, "layers": 47,
                         "vertical": "hybrid"}, "forcing": {"ozone_file": "auto"}}
        plain = bench._auto_ozone_files(OmegaConf.create(base))
        self.assertEqual(len(plain), 1)
        base["grid"]["level_table"] = self._l95_subset_table()
        self.assertEqual(bench._auto_ozone_files(OmegaConf.create(base)), [])

    def test_prefetch_keeps_level_free_bundles_when_layers_is_null(self):
        # ``layers: null`` is the table's own count; only the level-RESOLVED
        # bundles are suppressed, an offline node still needs the others.
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "_bench2", Path(__file__).parent.parent / "tools" / "benchmark.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        from omegaconf import OmegaConf
        base = {"physics": {"aerosol_module": "jam"},
                "grid": {"spectral_truncation": 63, "layers": 47,
                         "vertical": "hybrid"}}
        plain = bench._auto_emission_files(OmegaConf.create(base))
        self.assertTrue(any("oxidants" in f for f in plain))
        base["grid"]["layers"] = None
        base["grid"]["level_table"] = self._l95_subset_table()
        table = bench._auto_emission_files(OmegaConf.create(base))
        self.assertFalse(any("oxidants" in f for f in table))
        self.assertTrue(any("emissions" in f for f in table))
        self.assertEqual(set(table), {f for f in plain if "oxidants" not in f})

    def test_pyses_backend_rejects_a_level_table(self):
        cfg = _compose(["dycore=pyses_ne30l47"])
        from omegaconf import open_dict
        with open_dict(cfg.grid):
            cfg.grid.level_table = self._l95_subset_table()
        with self.assertRaisesRegex(ValueError, "pySES"):
            build_model(cfg)


class TestRunDispatchErrorPaths(unittest.TestCase):
    def test_run_unknown_mode_raises(self):
        cfg = _compose(["physics=held_suarez", "grid=held_suarez_t31_l8"])
        cfg.run.mode = "teleport"
        with self.assertRaisesRegex(ValueError, "Unknown run.mode"):
            run(cfg)

    def test_run_applies_constants_overrides_before_dispatch(self):
        # The constants block must be applied (set_constants path) before
        # the mode dispatch — use the current value so the process-global
        # singleton is unchanged, and the unknown mode aborts before any
        # model construction.
        import jcm.constants as c
        grav_before = float(c.grav)
        cfg = _compose([
            "physics=held_suarez", "grid=held_suarez_t31_l8",
            f"+constants.grav={grav_before}",
        ])
        cfg.run.mode = "teleport"
        with self.assertRaisesRegex(ValueError, "Unknown run.mode"):
            run(cfg)
        self.assertEqual(float(c.grav), grav_before)

    def test_run_full_unknown_init_kind_raises(self):
        import types as _types
        from jcm.runners import _run_full

        cfg = _compose(["physics=held_suarez", "grid=held_suarez_t31_l8"])
        cfg.init.kind = "from_mars"
        # A stub model shortcuts build_model: before the init dispatch
        # _run_full only touches ``model.coords`` (for the forcing) and
        # ``model.physics`` (for the emulator GHG guard and the config-trap
        # check, both of which no-op on an empty term list).
        # ``start_time`` gives the configured window the dated-input
        # coverage check (#900) is run against.
        from jcm.date import to_datetime
        stub = _types.SimpleNamespace(
            coords=build_coords(cfg),
            physics=_types.SimpleNamespace(terms=[]),
            start_time=to_datetime("2000-01-01"))
        with self.assertRaisesRegex(ValueError, "Unknown init.kind"):
            _run_full(cfg, model=stub)

    def test_prescribed_mode_requires_state_file(self):
        from jcm.runners import _load_states_from_cfg
        cfg = _compose(["physics=held_suarez", "grid=held_suarez_t31_l8"])
        cfg.run.mode = "prescribed"
        with self.assertRaisesRegex(ValueError, "state_file"):
            _load_states_from_cfg(cfg, None)

    def test_scm_mode_requires_column(self):
        from jcm.runners import _run_scm
        cfg = _compose(["physics=held_suarez", "grid=held_suarez_t31_l8"])
        cfg.run.mode = "scm"
        # The default config carries a (nulled-out) column block; drop it
        # to exercise the guard for configs that never define one.
        cfg.run.column = None
        with self.assertRaisesRegex(ValueError, "run.column"):
            _run_scm(cfg)


class TestPrescribedStartTime(unittest.TestCase):
    """Where ``run.mode=prescribed`` places its first state.

    A dated (v3) state file dates itself; ``run.start_time`` overrides it
    with a warning, and is required for an elapsed-time axis.
    """

    def _run(self, ds, overrides=()):
        from jcm.runners import _run_prescribed

        cfg = _compose(["run.time_step=12", *overrides])
        n = int(ds.sizes.get("time", 1))
        states = types.SimpleNamespace(u_wind=np.zeros((n,)))
        with mock.patch("jcm.runners.build_coords", return_value=object()), \
                mock.patch("jcm.runners.build_physics", return_value=object()), \
                mock.patch("jcm.runners.build_terrain", return_value=object()), \
                mock.patch("jcm.runners.build_forcing", return_value=object()), \
                mock.patch("jcm.runners.guard_emulator_ghg_forcing"), \
                mock.patch("jcm.runners.warn_on_config_traps"), \
                mock.patch("jcm.runners.validate_run_forcing"), \
                mock.patch("jcm.runners._load_states_from_cfg",
                           return_value=(ds, states)), \
                mock.patch(
                    "jcm.prescribed_state_model.PrescribedStateModel",
                ) as prescribed_cls:
            _run_prescribed(cfg)
        kwargs = prescribed_cls.call_args.kwargs
        times = prescribed_cls.return_value.run.call_args.kwargs["times"]
        start = np.asarray(kwargs["start_time"].to_datetime64()).astype(
            "datetime64[s]").reshape(-1)[0]
        return start, np.asarray(times)

    @staticmethod
    def _dated(start="1990-07-01T12:00:00", n=3):
        t = np.datetime64(start, "s") + np.arange(n) * np.timedelta64(1, "D")
        return xr.Dataset(coords={"time": t})

    def test_dated_file_without_start_time_uses_its_first_time(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            start, times = self._run(self._dated())
        self.assertEqual(start, np.datetime64("1990-07-01T12:00:00", "s"))
        np.testing.assert_array_equal(times, [0.0, 1.0, 2.0])

    def test_matching_start_time_does_not_warn(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            start, _ = self._run(self._dated(),
                                 ["run.start_time=1990-07-01T12:00:00"])
        self.assertEqual(start, np.datetime64("1990-07-01T12:00:00", "s"))

    def test_differing_start_time_warns_and_the_config_wins(self):
        with self.assertWarns(UserWarning) as caught:
            start, _ = self._run(self._dated(),
                                 ["run.start_time=2000-01-01"])
        message = str(caught.warning)
        self.assertIn("2000-01-01T00:00:00", message)
        self.assertIn("1990-07-01T12:00:00", message)
        self.assertIn("configured run.start_time is used", message)
        self.assertEqual(start, np.datetime64("2000-01-01T00:00:00", "s"))

    def test_elapsed_time_file_without_start_time_raises(self):
        ds = xr.Dataset(coords={"time": ("time", [0.0, 1.0, 2.0],
                                         {"units": "d"})})
        with self.assertRaisesRegex(ValueError, "run.start_time"):
            self._run(ds)
        start, times = self._run(ds, ["run.start_time=1979-01-01"])
        self.assertEqual(start, np.datetime64("1979-01-01T00:00:00", "s"))
        np.testing.assert_array_equal(times, [0.0, 1.0, 2.0])


class TestPrescribedStateTracerLoading(unittest.TestCase):
    """``prescribed`` / ``scm`` load the tracers the physics declares (#718).

    With ``run.tracer_vars`` unset the condensate a saved state carries used
    to be dropped, so cloud-aware physics ran against a clear sky and
    returned plausible, wrong fluxes. The tracer list now comes from the
    configured physics rather than from the user remembering to write it out.
    """

    NLEV = 4

    class _StubPhysics:
        """Stands in for a physics package that declares condensate tracers.

        ``_load_states_from_cfg`` only ever calls ``required_tracers()``, so
        building a real ECHAM package here would cost seconds to test one
        line of plumbing.
        """

        def required_tracers(self):
            from jcm.physics.physics_term import TracerSpec
            return (TracerSpec(name="qc"), TracerSpec(name="qi"))

    def _write_state_file(self, path):
        """Write a minimal JCM-convention state file: surface-first, with qc/qi."""
        import xarray as xr

        nlev, nlon, nlat = self.NLEV, 3, 2
        shape = (nlev, nlon, nlat)
        dims = ("level", "lon", "lat")

        def column(profile):
            return np.broadcast_to(
                np.asarray(profile, dtype=float)[:, None, None], shape).copy()

        # Surface-first, as every JCM output file is written: level index 0 is
        # the surface (sigma ~1, ~1e5 Pa).
        ds = xr.Dataset(
            data_vars={
                "u_wind": (dims, np.zeros(shape)),
                "v_wind": (dims, np.zeros(shape)),
                "temperature": (dims, column([288.0, 260.0, 230.0, 200.0])),
                "specific_humidity": (dims, column([1e-2, 5e-3, 1e-3, 1e-6])),
                "geopotential": (dims, np.zeros(shape)),
                "pressure_full": (dims, column([9.9e4, 7e4, 4e4, 1e4])),
                "qc": (dims, column([2e-4, 1e-4, 0.0, 0.0])),
                "qi": (dims, column([0.0, 0.0, 3e-5, 1e-5])),
                "normalized_surface_pressure": (
                    ("lon", "lat"), np.ones((nlon, nlat))),
            },
            coords={"level": np.linspace(0.99, 0.01, nlev)},
        )
        ds.to_netcdf(path)

    def _cfg_with_state_file(self, tmpdir):
        state_file = Path(tmpdir) / "state.nc"
        self._write_state_file(str(state_file))
        cfg = _compose(["physics=held_suarez", "grid=held_suarez_t31_l8"])
        cfg.run.mode = "prescribed"
        cfg.run.state_file = str(state_file)
        return cfg

    def test_declared_tracers_are_loaded_when_tracer_vars_is_unset(self):
        import tempfile
        from jcm.runners import _load_states_from_cfg

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = self._cfg_with_state_file(tmpdir)
            self.assertIsNone(cfg.run.get("tracer_vars", None))
            _, states = _load_states_from_cfg(cfg, self._StubPhysics())

        self.assertEqual(set(states.tracers), {"qc", "qi"})
        # Loaded in the top-first physics frame like the rest of the state:
        # the file's surface value (index 0) ends up last.
        self.assertAlmostEqual(
            float(np.asarray(states.tracers["qc"])[-1, 0, 0]), 2e-4)

    def test_explicit_empty_mapping_still_loads_nothing(self):
        """``tracer_vars: {}`` is the documented opt-out.

        It must stay distinct from ``null`` -- otherwise, now that ``null``
        means "infer", there is no way to ask for no tracers at all.
        """
        import tempfile
        from jcm.runners import _load_states_from_cfg

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = self._cfg_with_state_file(tmpdir)
            cfg.run.tracer_vars = {}
            _, states = _load_states_from_cfg(cfg, self._StubPhysics())

        self.assertEqual(dict(states.tracers), {})

    def test_physics_without_tracers_loads_none(self):
        import tempfile
        from jcm.runners import _load_states_from_cfg

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = self._cfg_with_state_file(tmpdir)
            _, states = _load_states_from_cfg(cfg, build_physics(cfg))

        # held_suarez declares no tracers, so nothing is picked up even
        # though the file carries qc/qi.
        self.assertEqual(dict(states.tracers), {})


class TestOutputPathAndSave(unittest.TestCase):
    def test_resolve_output_path_relative_run_and_multirun(self):
        import tempfile
        import types as _types
        from jcm.runners import resolve_output_path

        cfg = _compose(["run.output=state.nc"])
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                os.chdir(tmpdir)
                hydra_single = _types.SimpleNamespace(
                    run=_types.SimpleNamespace(dir="outputs/2026-01-01/x"),
                    mode="RunMode.RUN",
                    job=_types.SimpleNamespace(num=0),
                )
                p = resolve_output_path(cfg, hydra_single)
                self.assertEqual(
                    p, Path("outputs/2026-01-01/x/state.nc"),
                )
                self.assertTrue(p.parent.is_dir())

                hydra_multi = _types.SimpleNamespace(
                    run=_types.SimpleNamespace(dir="outputs/2026-01-01/x"),
                    mode="RunMode.MULTIRUN",
                    job=_types.SimpleNamespace(num=3),
                )
                p_multi = resolve_output_path(cfg, hydra_multi)
                self.assertEqual(
                    p_multi,
                    Path("outputs/2026-01-01/x/multirun/3/state.nc"),
                )
            finally:
                os.chdir(cwd)

    def test_save_predictions_skips_chunked_report_lists(self):
        import tempfile
        from jcm.runners import save_predictions

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "out.nc"
            # run_chunked returns a list of health reports — nothing to dump.
            save_predictions([{"ok": True}], out)
            self.assertFalse(out.exists())

    @pytest.mark.slow
    def test_save_predictions_pressure_levels_option(self):
        # #258: run.pressure_levels. held_suarez/speedy carry no
        # pressure_full (it is MoistAirColumnState's diagnostic, part of
        # the echam physics term list, #997-adjacent); physics=echam is the
        # cheapest preset that does, hence @slow and one shared run for
        # both assertions below rather than two.
        import tempfile

        from jcm.analysis import to_pressure_levels
        from jcm.runners import save_predictions

        # land_model=prescribed: land is not under test and the sigma grid has
        # no SLIM property map to load.
        cfg = _compose(["physics=echam", "grid=echam_t42_l8_sigma",
                        "physics.land_model=prescribed",
                        "run.time_step=180", "run.total_time=1",
                        "run.save_interval=1", "run.output_averages=true"])
        predictions = run(cfg)
        levels = [850.0, 500.0, 200.0]

        with tempfile.TemporaryDirectory() as tmpdir:
            # Default off: an existing caller (no pressure_levels_hpa) sees
            # no behaviour change.
            sigma_path = Path(tmpdir) / "sigma.nc"
            save_predictions(predictions, sigma_path)
            with xr.open_dataset(sigma_path) as sigma_ds:
                self.assertIn("level", sigma_ds.temperature.dims)
                self.assertNotIn("plev", sigma_ds.dims)

            # The option and jcm.analysis.to_pressure_levels on the same
            # in-memory Dataset must agree -- it is the same function,
            # called in the same place relative to provenance attrs.
            plev_path = Path(tmpdir) / "plev.nc"
            save_predictions(predictions, plev_path, pressure_levels_hpa=levels)
            with xr.open_dataset(plev_path) as written:
                written = written.load()
        self.assertEqual(list(written.plev.values), [p * 100.0 for p in levels])
        self.assertEqual(written.plev.attrs["units"], "Pa")
        self.assertEqual(written.plev.attrs["positive"], "down")
        self.assertNotIn("level", written.temperature.dims)

        direct = to_pressure_levels(predictions.to_xarray(), levels)
        np.testing.assert_array_equal(written.temperature.values,
                                      direct.temperature.values)

    def test_pressure_levels_needs_pressure_full_in_the_chunked_runner(self):
        # held_suarez carries no pressure_full (#258's conversion is a
        # MoistAirColumnState diagnostic, not every physics composition's):
        # run.pressure_levels on such a composition must fail clearly, at
        # the chunk write, rather than silently keep writing sigma output.
        import tempfile

        from jcm.runners import run_chunked

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _compose([
                "physics=held_suarez", "grid=held_suarez_t31_l8",
                "run.time_step=180", "run.total_time=1",
                "run.save_interval=1", "run.output_averages=true",
                "run.chunk_days=1", f"run.output_prefix={tmpdir}/chunked",
                "run.pressure_levels=[850, 500, 200]"])
            with self.assertRaisesRegex(ValueError, "pressure_full"):
                run_chunked(cfg, chunk_days=1, output_prefix=f"{tmpdir}/chunked")

    def test_pressure_levels_typo_is_refused_before_any_integration_chunked(self):
        # GitHub Codex review finding: a bad run.pressure_levels (here a
        # repeated pressure) must fail before the chunked loop even starts
        # integrating -- not only once to_pressure_levels is first called
        # at the chunk write. Patch model.run/resume to raise if ever
        # called, so reaching them would fail this test for the right
        # reason.
        import tempfile
        from unittest import mock

        from jcm.runners import run_chunked

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _compose([
                "physics=held_suarez", "grid=held_suarez_t31_l8",
                "run.time_step=180", "run.total_time=1",
                "run.save_interval=1", "run.output_averages=true",
                "run.chunk_days=1", f"run.output_prefix={tmpdir}/chunked",
                "run.pressure_levels=[850, 500, 850]"])
            with mock.patch("jcm.runners.Model.run",
                            side_effect=AssertionError("integrated")), \
                 mock.patch("jcm.runners.Model.resume",
                            side_effect=AssertionError("integrated")):
                with self.assertRaisesRegex(ValueError, "repeat"):
                    run_chunked(cfg, chunk_days=1,
                               output_prefix=f"{tmpdir}/chunked")

    def test_pressure_levels_typo_is_refused_before_any_integration_plain(self):
        # Same guarantee on the plain (non-chunked) path through run(cfg):
        # the config-time check in _run_full runs before model.run.
        from unittest import mock

        cfg = _compose([
            "physics=held_suarez", "grid=held_suarez_t31_l8",
            "run.time_step=180", "run.total_time=1",
            "run.save_interval=1", "run.output_averages=true",
            "run.pressure_levels=[1000, -500]"])
        with mock.patch("jcm.runners.Model.run",
                        side_effect=AssertionError("integrated")):
            with self.assertRaisesRegex(ValueError, "positive"):
                run(cfg)


class TestInjectProfilesOrographyAndHybrid(unittest.TestCase):
    """Orography-rebalance and hybrid-vertical branches of the inits.

    The aquaplanet-based tests elsewhere never hit the ``orog > 1`` ps
    rebalance; real T30 terrain exercises it. The JW init additionally
    has a hybrid-coordinate branch for the sigma-center lookup.
    """

    def _real_terrain_model(self):
        from importlib import resources

        from jcm.model import Model
        from jcm.physics.held_suarez.held_suarez_physics import (
            held_suarez_physics,
        )
        from jcm.physics.held_suarez.utils import get_held_suarez_coords
        from jcm.terrain import TerrainData

        coords = get_held_suarez_coords(layers=8, spectral_truncation=21)
        data_dir = resources.files('jcm.data.bc.t30.clim')
        terrain = TerrainData.from_file(
            data_dir / 'terrain.nc', coords=coords,  # real orography
        )
        model = Model(coords=coords, terrain=terrain,
                      physics=held_suarez_physics(), time_step=180)
        model.bootstrap_state()
        return model, terrain

    def _nodal_ps(self, state, model):
        log_ps_nodal = model.coords.horizontal.to_nodal(
            state.log_surface_pressure
        )[0]
        from dinosaur.scales import units
        scale = float(
            model.dycore.physics_specs.dimensionalize(1.0, units.pascal).m
        )
        return np.exp(np.asarray(log_ps_nodal)) * scale

    def test_balanced_isothermal_rebalances_ps_over_orography(self):
        from jcm.initial_states import balanced_isothermal_state

        model, terrain = self._real_terrain_model()
        state = balanced_isothermal_state(model)
        ps = self._nodal_ps(state, model)
        orog = np.asarray(terrain.orog)

        # Surface pressure must drop hydrostatically over high terrain.
        # (Pointwise bounds are softened by the spectral round-trip of
        # log_ps, so assert on the >2 km population mean + correlation.)
        high = orog > 2000.0
        self.assertTrue(high.any(), "terrain data has no >2 km orography")
        sea_level = ps[orog < 1.0].mean()
        self.assertAlmostEqual(sea_level / 101325.0, 1.0, places=1)
        self.assertLess(ps[high].mean(), 0.8 * sea_level)
        self.assertLess(np.corrcoef(orog.ravel(), ps.ravel())[0, 1], -0.95)
        # And the p(z) relation should be monotone: the highest point has
        # the lowest surface pressure.
        self.assertEqual(np.argmin(ps), np.argmax(orog))

    def test_jw_profile_rebalances_ps_and_injects_humidity(self):
        from jcm.initial_states import jw_state

        model, terrain = self._real_terrain_model()
        state = jw_state(model, rh=0.6)
        ps = self._nodal_ps(state, model)
        orog = np.asarray(terrain.orog)
        self.assertLess(
            ps[orog > 2000.0].mean(), 0.8 * ps[orog < 1.0].mean(),
        )

        physics_state = model.dycore.to_physics_state(state)
        q = np.asarray(physics_state.specific_humidity)
        # Moist near the surface, dry above the 200 hPa cap (level 0 is
        # the model top in the physics state layout).
        self.assertGreater(q[-1].mean(), 1e-4)
        self.assertLess(q[0].max(), 1e-6)

    def test_jw_profile_on_hybrid_l47_grid(self):
        from jcm.model import Model
        from jcm.physics.echam.echam_levels import get_echam_levels
        from jcm.physics.held_suarez.held_suarez_physics import (
            held_suarez_physics,
        )
        from jcm.initial_states import jw_state
        from jcm.utils import get_coords

        coords = get_coords(
            vertical_coords=get_echam_levels(47), spectral_truncation=21,
        )
        model = Model(coords=coords, physics=held_suarez_physics(),
                      time_step=180)
        state = jw_state(model, rh=0.5)

        physics_state = model.dycore.to_physics_state(state)
        T = np.asarray(physics_state.temperature)
        # Lapse-rate profile bounded by the JW floor and surface values.
        self.assertGreaterEqual(T.min(), 240.0)
        self.assertLessEqual(T.max(), 290.0)
        # Warm at the bottom, at the 250 K floor near the top.
        self.assertGreater(T[-1].mean(), 280.0)
        self.assertLess(T[0].mean(), 255.0)


class TestObserversConfig(unittest.TestCase):
    """The ``observers`` config key: built into the Model, written per run.

    A Held-Suarez T31L8 run with 180-minute steps (8 per day) keeps each
    integration to a few seconds; the station file samples temperature at
    an altitude, so the vertical interpolation runs too.
    """

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.stations = cls.root / "stations.csv"
        cls.stations.write_text("name,latitude,longitude,altitude\n"
                                "ena,39.09,-28.03,40\nsgp,36.61,-97.49,328\n")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _overrides(self):
        return [
            "physics=held_suarez", "grid=held_suarez_t31_l8",
            "run.time_step=180", "run.save_interval=1",
            "+observers.arm.kind=stations",
            f"+observers.arm.file={self.stations}",
            "+observers.arm.variables=[temperature,surface_pressure]",
        ]

    def _chunked(self, directory, total, extra=()):
        return _compose([
            *self._overrides(), f"run.total_time={total}",
            "run.chunk_days=1", f"run.output_prefix={directory}/chunk",
            f"run.checkpoint_path={directory}/run.ckpt", *extra])

    def _check_obs_file(self, path, first_day):
        with xr.open_dataset(path) as ds:
            self.assertEqual(list(ds["station"].values), ["ena", "sgp"])
            self.assertEqual(ds["temperature"].dims, ("time", "point"))
            self.assertEqual(ds.sizes["time"], 8)  # one sample per dt
            self.assertEqual(
                ds["time"].values[0].astype("datetime64[s]"),
                np.datetime64("2000-01-01", "s")
                + np.timedelta64(int(first_day * 86400), "s"))
            self.assertTrue(np.all(np.isfinite(ds["temperature"].values)))
            self.assertIn("jcm_prov_run_hash", ds.attrs)

    def test_default_config_has_no_observers(self):
        from jcm.runners import build_observers
        self.assertEqual(build_observers(_compose()), ())

    def test_cli_overrides_build_the_observer_into_the_model(self):
        from jcm.observers import TrackObserver
        cfg = _compose([*self._overrides(), "run.total_time=1"])
        model = build_model(cfg)
        (obs,) = model.observers
        self.assertIsInstance(obs, TrackObserver)
        self.assertEqual(obs.name, "arm")
        self.assertEqual(obs.point_names, ("ena", "sgp"))
        self.assertEqual(obs.variables, ("temperature", "surface_pressure"))

    def test_a_malformed_spec_fails_before_the_build(self):
        cfg = _compose([*self._overrides(), "+observers.arm.alt=1"])
        with mock.patch("jcm.runners.build_coords") as coords, \
                self.assertRaisesRegex(ValueError, "unknown key"):
            build_model(cfg)
        coords.assert_not_called()

    def test_diagnostic_modes_refuse_observers(self):
        from jcm.runners import _reject_full_mode_only_knobs
        cfg = _compose([*self._overrides(), "run.mode=prescribed"])
        with self.assertRaisesRegex(ValueError, "observers"):
            _reject_full_mode_only_knobs(cfg)

    def test_chunked_run_writes_each_chunk_and_resumes(self):
        directory = self.root / "chunked"
        directory.mkdir()
        run(self._chunked(directory, total=1))
        self._check_obs_file(directory / "chunk_day1_obs_arm.nc", 0)
        # A second invocation resumes at day 1 and writes day 2's file only.
        before = (directory / "chunk_day1_obs_arm.nc").stat().st_mtime_ns
        reports = run(self._chunked(directory, total=2))
        self.assertEqual([r["elapsed_days"] for r in reports], [2.0])
        self._check_obs_file(directory / "chunk_day2_obs_arm.nc", 1)
        self.assertEqual(
            (directory / "chunk_day1_obs_arm.nc").stat().st_mtime_ns, before)

    def test_observations_are_written_without_chunk_files(self):
        directory = self.root / "no_chunks"
        directory.mkdir()
        run(self._chunked(directory, total=1, extra=[
            "run.save_chunks=false", "run.monthly_means=true",
            "run.output_averages=true"]))
        self.assertFalse((directory / "chunk_day1.nc").exists())
        self._check_obs_file(directory / "chunk_day1_obs_arm.nc", 0)

    def test_a_chunk_discarded_after_a_bail_writes_nothing(self):
        directory = self.root / "bail"
        directory.mkdir()
        unhealthy = (False, {"elapsed_days": 1.0, "reasons": ["test"]})
        with mock.patch("jcm.diagnostics.check_health",
                        return_value=unhealthy), \
                mock.patch("jcm.diagnostics.print_report"):
            run(self._chunked(directory, total=2))
        self.assertTrue((directory / "chunk_day1_obs_arm.nc").exists())
        self.assertFalse((directory / "chunk_day2.nc").exists())
        self.assertFalse((directory / "chunk_day2_obs_arm.nc").exists())

    def test_single_window_run_writes_beside_the_output(self):
        from jcm.runners import save_predictions
        cfg = _compose([*self._overrides(), "run.total_time=1"])
        out = self.root / "single" / "model_state.nc"
        save_predictions(run(cfg), out)
        self.assertTrue(out.exists())
        self._check_obs_file(out.with_name("model_state_obs_arm.nc"), 0)


# ---------------------------------------------------------------------------
# Slow-marked companions
#
# The PR CI runs ``pytest -m "slow" --cov-fail-under=80``. The push CI runs
# ``-m "not slow" --cov-fail-under=90``. We need the same end-to-end paths
# exercised in *both* passes so neither coverage threshold drops below the
# bar after we add new code. Subclassing inherits every test method and the
# class-level ``slow`` marker decides which CI pass picks them up.
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestEndToEndSlow(TestEndToEnd):
    pass


@pytest.mark.slow
class TestModeDispatchSlow(TestModeDispatch):
    pass


@pytest.mark.slow
class TestMainCLISlow(TestMainCLI):
    pass


@pytest.mark.slow
class TestObserversConfigSlow(TestObserversConfig):
    pass


class TestInjectJwHumidityMagnitude(unittest.TestCase):
    """``jw_state`` must hand the gridpoint physics a physical
    humidity magnitude (a few g/kg, i.e. O(1e-2) kg/kg), not 1000x larger.

    The dycore-native state and public ``PhysicsState`` both represent q as a
    dimensionless kg/kg mass fraction. This catches either a missing or an
    accidental extra factor of 1000 in the direct JW injection path.
    """

    def test_jw_physics_q_is_physical_magnitude(self):
        from jcm.initial_states import jw_state
        from jcm.model import Model
        from jcm.physics.echam.echam_terms import echam_physics
        from jcm.physics.speedy.speedy_coords import get_speedy_coords

        physics = echam_physics(cloud_scheme="2m", checkpoint_terms=False)
        model = Model(coords=get_speedy_coords(), physics=physics, time_step=180)
        state = jw_state(model, rh=0.6)

        ps = model.dycore.to_physics_state(state)
        qmax = float(np.max(np.asarray(ps.specific_humidity)))
        # rh*q_sat at the warm surface is a few g/kg -> O(1e-2) kg/kg. The units
        # bug produced ~5 (>1 kg/kg); bound it tightly on both sides.
        self.assertLess(
            qmax, 0.05,
            f"gridpoint q={qmax:.4g} kg/kg is unphysical (1000x units bug)",
        )
        self.assertGreater(
            qmax, 1e-4,
            f"gridpoint q={qmax:.4g} kg/kg too dry; humidity not injected",
        )


class TestInjectJwPreservesCloudTracers(unittest.TestCase):
    """``jw_state`` must inject only the analytic humidity profile and
    keep the other prognostic tracers (qc/qi/qnc/qni/qr/qs) the dycore seeded.

    Regression for the CRE ≡ 0 bug: overwriting ``state.tracers`` wholesale
    dropped the cloud tracers, so radiation saw zero cloud water for the entire
    JW-initialised run.
    """

    def test_jw_keeps_2m_cloud_tracers(self):
        from jcm.initial_states import jw_state
        from jcm.model import Model
        from jcm.physics.echam.echam_terms import echam_physics
        from jcm.physics.speedy.speedy_coords import get_speedy_coords

        physics = echam_physics(cloud_scheme="2m", checkpoint_terms=False)
        model = Model(coords=get_speedy_coords(), physics=physics, time_step=180)
        state = jw_state(model, rh=0.5)

        keys = set(state.tracers.keys())
        self.assertIn("specific_humidity", keys)
        # qr/qs are no longer prognostic (2M precipitation is flux-form,
        # review finding 2.18) — the guard covers the four cloud tracers.
        self.assertTrue(
            {"qc", "qi", "qnc", "qni"}.issubset(keys),
            f"jw_state dropped cloud tracers; tracers present: {keys}",
        )


class CompilationCacheTest(unittest.TestCase):
    def test_default_on_override_and_off(self):
        # On by default with a machine-appropriate location (#592);
        # JCM_CACHE_DIR relocates it, and "off" disables.
        import jax

        from jcm.runners import maybe_enable_compilation_cache
        old = jax.config.jax_compilation_cache_dir
        old_scratch = os.environ.get("SCRATCH")
        try:
            os.environ.pop("JCM_CACHE_DIR", None)
            os.environ["SCRATCH"] = "/nonexistent/scratch"
            maybe_enable_compilation_cache()
            self.assertEqual(jax.config.jax_compilation_cache_dir,
                             "/nonexistent/scratch/jcm-jax-cache")

            os.environ["JCM_CACHE_DIR"] = "/nonexistent/jcm-cache-test"
            maybe_enable_compilation_cache()
            self.assertEqual(jax.config.jax_compilation_cache_dir,
                             "/nonexistent/jcm-cache-test")

            jax.config.update("jax_compilation_cache_dir", old)
            os.environ["JCM_CACHE_DIR"] = "off"
            maybe_enable_compilation_cache()
            self.assertEqual(jax.config.jax_compilation_cache_dir, old)
        finally:
            os.environ.pop("JCM_CACHE_DIR", None)
            if old_scratch is None:
                os.environ.pop("SCRATCH", None)
            else:
                os.environ["SCRATCH"] = old_scratch
            jax.config.update("jax_compilation_cache_dir", old)


class ResolveDataPathTest(unittest.TestCase):
    """hf:// path resolution for boundary-file config values."""

    def test_hf_prefix_fetches_and_plain_passes_through(self):
        from jcm import runners

        with mock.patch("jcm.data.remote.fetch",
                        side_effect=lambda p: f"/cache/{p}") as m:
            self.assertEqual(
                runners._resolve_data_path("hf://bundles/t63/terrain.nc"),
                "/cache/bundles/t63/terrain.nc")
            m.assert_called_once_with("bundles/t63/terrain.nc")
        self.assertEqual(runners._resolve_data_path("/local/x.nc"),
                         "/local/x.nc")
        self.assertIsNone(runners._resolve_data_path(None))

    def test_list_paths_resolve_elementwise_and_mappings_pass_through(self):
        from omegaconf import OmegaConf

        from jcm import runners

        with mock.patch("jcm.data.remote.fetch",
                        side_effect=lambda p: f"/cache/{p}"):
            out = runners._resolve_data_path(["hf://a.nc", "/local/b.nc"])
        self.assertEqual(out, ["/cache/a.nc", "/local/b.nc"])
        # a mis-typed mapping must NOT be flattened to its keys
        dc = OmegaConf.create({"so2": "/a.nc"})
        self.assertIs(runners._resolve_data_path(dc), dc)


class TestAutoInputResolution(unittest.TestCase):
    """Per-grid auto-resolution of ozone/terrain (#638 matrix rot)."""

    def _coords(self, truncation=63, layers=47):
        from jcm.physics.echam.echam_levels import get_echam_levels
        from jcm.utils import get_coords
        return get_coords(get_echam_levels(layers),
                          spectral_truncation=truncation)

    def test_packaged_t63_wins_without_fetch(self):
        from unittest import mock

        from jcm.runners import _resolve_auto_ozone, _resolve_auto_terrain
        coords = self._coords(63)
        with mock.patch("jcm.data.remote.fetch",
                        side_effect=AssertionError("fetch must not be hit")):
            self.assertIn("t63", _resolve_auto_ozone(coords))
            self.assertIn("t63", _resolve_auto_terrain(coords))

    def test_mirror_fallback_paths(self):
        from unittest import mock

        from jcm.runners import _resolve_auto_ozone, _resolve_auto_terrain
        coords = self._coords(21, layers=47)   # t21 not packaged
        with mock.patch("jcm.data.remote.fetch",
                        return_value="/cached/file.nc") as f:
            self.assertEqual(_resolve_auto_ozone(coords), "/cached/file.nc")
            self.assertEqual(f.call_args.args[0],
                             "bundles/t21_l47/ozone_pd.nc")
            self.assertEqual(_resolve_auto_terrain(coords), "/cached/file.nc")
            self.assertEqual(f.call_args.args[0], "bundles/t21/terrain.nc")

    def test_terrain_auto_is_recorded_as_an_input(self):
        from jcm import provenance
        from jcm.runners import _resolve_auto_terrain
        provenance.start_run()
        packaged = _resolve_auto_terrain(self._coords(63))
        self.assertIn(packaged, provenance.collect()["inputs"])
        provenance.start_run()

    def test_ozone_auto_nulls_on_sigma_without_fetch(self):
        # Codex round 14 family check: auto-ozone has the SAME sigma hole as
        # oxidants. ``jcm.data.bc.interpolate_ozone`` writes the packaged AND
        # mirror ozone products on the model's HYBRID-level centre pressures and
        # OzoneClimatology.from_file only cross-checks shape/lat-lon, so a sigma
        # grid sharing a published (token, nlev) would wire hybrid-pressure
        # ozone onto unrelated sigma levels. So a sigma grid resolves auto-ozone
        # to None (analytic fallback + warning) with NO packaged scan or fetch.
        import logging
        from unittest import mock

        from jcm.runners import _resolve_auto_ozone, build_coords
        cfg = _compose(["physics=echam", "grid=echam_t42_l8_sigma",
                        "grid.spectral_truncation=63", "grid.layers=47"])
        coords = build_coords(cfg)
        with mock.patch("jcm.data.remote.fetch",
                        side_effect=AssertionError("fetch must not be hit")):
            with self.assertLogs("jcm", level=logging.WARNING) as cm:
                self.assertIsNone(_resolve_auto_ozone(coords))
        assert any("sigma" in m for m in cm.output)

    def test_terrain_auto_raises_loudly_when_unresolvable(self):
        from unittest import mock

        from jcm.runners import _resolve_auto_terrain
        coords = self._coords(21)
        with mock.patch("jcm.data.remote.fetch",
                        side_effect=OSError("offline")):
            with self.assertRaises(FileNotFoundError):
                _resolve_auto_terrain(coords)

    def test_terrain_auto_composes(self):
        cfg = _compose(["terrain=auto", "physics=speedy"])
        self.assertEqual(cfg.terrain.kind, "auto")


class TestYearExpansionAndStartDate(unittest.TestCase):
    """{year} pattern expansion + run.start_time threading (#610)."""

    def test_amip_preset_composes(self):
        cfg = _compose(["forcing=amip", "forcing.years=[1979,1980]",
                        "run.start_time=1979-01-01"])
        self.assertEqual(cfg.forcing.kind, "from_file")
        self.assertEqual(cfg.forcing.align, "by_date_interp")
        self.assertIn("{year}", cfg.forcing.file)
        self.assertEqual(list(cfg.forcing.years), [1979, 1980])
        self.assertEqual(cfg.run.start_time, "1979-01-01")

    def test_ozone_coverage_falls_back_and_overrides(self):
        # Per-product coverage (Codex P1 on #633): the era5 preset's
        # forcing runs to 2024 but its FZJ ozone product ends in 2022 —
        # without the override, forcing.years=[2022,2022] would expand
        # the ozone pattern to a 2023 file that was never built.
        from omegaconf import OmegaConf

        from jcm import runners
        cfg = OmegaConf.create({"available_years": [1979, 2024],
                                "ozone_available_years": [1850, 2022]})
        self.assertEqual(
            runners._expand_years(
                "/o3/{year}.nc", [2022, 2022],
                runners._product_available_years(
                    cfg, "ozone_available_years")),
            ["/o3/2021.nc", "/o3/2022.nc"])
        # Past the product's coverage the requested years have no file: the
        # default strict policy refuses (#900)...
        with self.assertRaisesRegex(ValueError, "forcing.ozone_persist=hold"):
            runners._expand_years(
                "/o3/{year}.nc", [2023, 2024],
                runners._product_available_years(
                    cfg, "ozone_available_years"), key="ozone_file")
        # ...and a declared hold reuses the last edge file rather than
        # inverting into an empty expansion.
        with self.assertWarns(UserWarning):
            self.assertEqual(
                runners._expand_years(
                    "/o3/{year}.nc", [2023, 2024],
                    runners._product_available_years(
                        cfg, "ozone_available_years"),
                    persist="hold", key="ozone_file"),
                ["/o3/2022.nc"])
        fallback = OmegaConf.create({"available_years": [1979, 2024]})
        self.assertEqual(
            runners._product_available_years(
                fallback, "ozone_available_years"),
            fallback.available_years)

    def test_emissions_coverage_clamps_while_surface_keeps_range(self):
        # Codex P2 (round 8): an era5-style cfg runs its SURFACE forcing to
        # 2024 but the mirror's emissions_amip bundle ends 2022. The
        # emissions_available_years override must clamp the emissions
        # expansion to 2022 while the shared available_years keeps the full
        # surface range — following the transient warning's advice otherwise
        # fetches never-built 2023/2024 emission files.
        from omegaconf import OmegaConf

        from jcm import runners
        cfg = OmegaConf.create({
            "years": [2023, 2024],
            "available_years": [1979, 2024],
            "emissions_available_years": [1850, 2022],
        })
        # Emissions past their coverage need the declared hold (#900), which
        # then reuses the last built (2022) file...
        with self.assertRaisesRegex(ValueError,
                                    "forcing.emissions_persist=hold"):
            runners._forcing_products(
                "/emis/{year}.nc", cfg.years,
                runners._product_available_years(
                    cfg, "emissions_available_years"))
        with self.assertWarns(UserWarning):
            self.assertEqual(
                runners._forcing_products(
                    "/emis/{year}.nc", cfg.years,
                    runners._product_available_years(
                        cfg, "emissions_available_years"),
                    persist="hold"),
                [["/emis/2022.nc"]])
        # ...while the surface product (shared available_years, coverage to
        # 2024) still reaches the requested 2023-2024 (plus the one-year
        # by_date_interp bracket on the low side).
        self.assertEqual(
            runners._expand_years(
                "/sst/{year}.nc", cfg.years,
                runners._product_available_years(cfg, "available_years")),
            ["/sst/2022.nc", "/sst/2023.nc", "/sst/2024.nc"])

    def test_emissions_oxidants_coverage_fall_back_to_shared(self):
        # Per-product override beats the shared fallback; absent it, each
        # transient-capable input inherits available_years (so it can never
        # silently drift from the surface coverage).
        from omegaconf import OmegaConf

        from jcm import runners
        cfg = OmegaConf.create({
            "available_years": [1979, 2024],
            "emissions_available_years": [1850, 2022],
        })
        self.assertEqual(
            list(runners._product_available_years(
                cfg, "emissions_available_years")),
            [1850, 2022])
        # oxidants has no override here → shared available_years.
        self.assertEqual(
            runners._product_available_years(
                cfg, "oxidants_available_years"),
            cfg.available_years)

    def test_era5_preset_composes(self):
        cfg = _compose(["forcing=era5", "forcing.years=[2023,2024]",
                        "run.start_time=2023-01-01"])
        self.assertEqual(cfg.forcing.align, "by_date_interp")
        self.assertIn("forcing_era5", cfg.forcing.file)
        self.assertEqual(list(cfg.forcing.ozone_available_years)[-1], 2022)
        # Surface files run to 2024 but the emissions_amip bundle ends 2022,
        # so the preset ships a per-product emissions clamp (Codex round 8).
        self.assertEqual(list(cfg.forcing.available_years)[-1], 2024)
        self.assertEqual(list(cfg.forcing.emissions_available_years)[-1], 2022)
        # Ozone past 2022 is a DECLARED hold in the preset (#900); the
        # surface and emissions stay strict.
        self.assertEqual(cfg.forcing.ozone_persist, "hold")
        self.assertEqual(cfg.forcing.persist, "strict")
        self.assertEqual(cfg.forcing.emissions_persist, "strict")

    def test_list_spec_splits_into_per_element_products(self):
        # emissions_file may be a list (e.g. biomass-burning + anthropogenic).
        # Each element is its OWN product: a {year} element expands to its
        # yearly file list (one product concatenated along one time axis),
        # while a static element stays scalar. The list is NOT flattened, so
        # each product is opened and time-aligned on its own downstream (a
        # transient product and a climatology must not share one time axis).
        from jcm import runners
        self.assertEqual(
            runners._forcing_products(
                ["/bb_{year}.nc", "/anthro.nc"], [2000, 2001], None),
            [["/bb_2000.nc", "/bb_2001.nc"], "/anthro.nc"])
        # A list of static paths keeps one product per element, unchanged.
        self.assertEqual(
            runners._forcing_products(["/a.nc", "/b.nc"], [2000, 2001], None),
            ["/a.nc", "/b.nc"])
        # A scalar spec is a single product; a {year} scalar becomes that
        # product's yearly file list.
        self.assertEqual(
            runners._forcing_products("/anthro.nc", [2000, 2001], None),
            ["/anthro.nc"])
        self.assertEqual(
            runners._forcing_products("/bb_{year}.nc", [2000, 2001], None),
            [["/bb_2000.nc", "/bb_2001.nc"]])

    def test_start_time_resolves_to_datetime(self):
        from omegaconf import OmegaConf

        from jcm import runners
        cfg = OmegaConf.create({"run": {"start_time": "1979-01-01"}})
        dt = runners._resolve_start_time(cfg)
        self.assertIsNotNone(dt)
        import jax_datetime as jdt
        self.assertEqual(
            int((dt - jdt.to_datetime("1979-01-01")).days), 0)

    def test_start_time_null_keeps_model_default(self):
        from omegaconf import OmegaConf

        from jcm import runners
        self.assertIsNone(runners._resolve_start_time(
            OmegaConf.create({"run": {}})))
        self.assertIsNone(runners._resolve_start_time(
            OmegaConf.create({"run": {"start_time": None}})))

    def test_start_time_threads_into_model(self):
        from jcm import runners
        cfg = _compose(["physics=held_suarez", "grid=held_suarez_t31_l8",
                        "run.time_step=180", "run.start_time=1979-01-01"])
        model = runners.build_model(cfg)
        import jax_datetime as jdt
        self.assertEqual(
            int((model.start_time - jdt.to_datetime("1979-01-01")).days), 0)


class TestEmulatorWeightsBuilderPath(unittest.TestCase):
    """``emulator_weights_file`` via the echam_physics builder (Codex P2).

    ``_build_physics_from_factory`` drops ``null`` kwargs, so
    ``physics.emulator_weights_file=null`` cannot mean "random init" — it
    resolves to the ``auto`` default. Train-from-scratch is the explicit
    ``"random"`` sentinel instead.
    """

    def _rad_term(self, physics):
        return next(t for t in physics.terms
                    if getattr(t, "name", "") == "nn_emulator_radiation")

    def _build(self, **extra):
        from omegaconf import OmegaConf

        from jcm.runners import _build_physics_from_factory
        cfg = OmegaConf.create({
            "builder": "echam_physics",
            "radiation_scheme": "emulated",
            **extra,
        })
        return _build_physics_from_factory(cfg)

    def test_random_reaches_random_init(self):
        term = self._rad_term(self._build(emulator_weights_file="random"))
        self.assertIsNone(term._weights_file)

    def test_null_falls_back_to_auto(self):
        # null is dropped by the builder → the "auto" default (packaged).
        term = self._rad_term(self._build(emulator_weights_file=None))
        self.assertIsNotNone(term._weights_file)
        self.assertTrue(str(term._weights_file).endswith(
            "emulator_weights_per_band_u64.nc"))

    def test_absent_defaults_to_auto(self):
        term = self._rad_term(self._build())
        self.assertIsNotNone(term._weights_file)
        self.assertTrue(str(term._weights_file).endswith(
            "emulator_weights_per_band_u64.nc"))


class TestRadiationLwSolverBuilderPath(unittest.TestCase):
    """``radiation_lw_solver`` via the echam_physics builder.

    The factory-built presets (``echam-jam`` ...) have no ``terms`` node, so
    the RRTMGP longwave transport is the factory argument
    ``physics.radiation_lw_solver``; an argument the chosen radiation scheme
    would ignore is rejected rather than dropped.
    """

    def _build(self, **extra):
        from omegaconf import OmegaConf

        from jcm.runners import _build_physics_from_factory
        return _build_physics_from_factory(OmegaConf.create(
            {"builder": "echam_physics", **extra}))

    def _rad_term(self, physics):
        return next(t for t in physics.terms if t.category == "radiation")

    def test_reaches_the_rrtmgp_term(self):
        self.assertEqual(self._rad_term(self._build())._lw_solver, "two_stream")
        self.assertEqual(
            self._rad_term(self._build(radiation_lw_solver="noscat"))._lw_solver,
            "noscat")

    def test_is_rejected_where_it_would_be_ignored(self):
        with self.assertRaisesRegex(ValueError, "radiation_lw_solver"):
            self._build(radiation_scheme="emulated",
                        radiation_lw_solver="noscat")

    def test_library_options_reach_the_term_and_are_rejected_elsewhere(self):
        default = self._rad_term(self._build())
        self.assertEqual(
            (default._gas_optics_mode, default._gpt_chunk, default._use_scan,
             default._column_block),
            ("all_gpts", 64, True, "auto"))
        tuned = self._rad_term(self._build(
            radiation_gas_optics_mode="per_gpt", radiation_gpt_chunk=2,
            radiation_use_scan=False, radiation_column_block=4))
        self.assertEqual(
            (tuned._gas_optics_mode, tuned._gpt_chunk, tuned._use_scan,
             tuned._column_block),
            ("per_gpt", 2, False, 4))
        with self.assertRaisesRegex(ValueError, "radiation_gas_optics_mode"):
            self._build(radiation_scheme="emulated",
                        radiation_gas_optics_mode="per_gpt")
        with self.assertRaisesRegex(ValueError, "radiation_column_block"):
            self._build(radiation_scheme="emulated", radiation_column_block=4)


class TestRadiationLibraryOptionsThroughHydra(unittest.TestCase):
    """The documented command-line overrides of the RRTMGP solver options.

    ``TestRadiationLwSolverBuilderPath`` builds from an ``OmegaConf`` mapping,
    which bypasses Hydra's struct check; this composes the shipped physics
    yamls the way ``python -m jcm.main`` does, so an override whose key the yaml
    does not declare (which Hydra would reject without a ``+``) fails here. One
    factory-built preset (``echam-forced-flux``, the ``echam_physics`` builder)
    and one term-composed preset (``echam``).
    """

    OPTIONS = ("lw_solver", "gas_optics_mode", "gpt_chunk", "use_scan",
               "column_block")

    @staticmethod
    def _term(overrides):
        from jcm.runners import build_physics
        physics = build_physics(_compose(
            ["grid=echam_t42_l8_sigma", *overrides]))
        return next(t for t in physics.terms if t.category == "radiation")

    def _options(self, term):
        return (term._lw_solver, term._gas_optics_mode, term._gpt_chunk,
                term._use_scan, term._column_block)

    def test_factory_preset_overrides_need_no_plus(self):
        base = ["physics=echam-forced-flux"]
        self.assertEqual(self._options(self._term(base)),
                         ("two_stream", "all_gpts", 64, True, "auto"))
        tuned = self._term([
            *base, "physics.radiation_lw_solver=noscat",
            "physics.radiation_gas_optics_mode=per_gpt",
            "physics.radiation_gpt_chunk=8", "physics.radiation_use_scan=false",
            "physics.radiation_column_block=4"])
        self.assertEqual(self._options(tuned),
                         ("noscat", "per_gpt", 8, False, 4))

    def test_term_composed_preset_overrides_need_no_plus(self):
        base = ["physics=echam"]
        self.assertEqual(self._options(self._term(base)),
                         ("two_stream", "all_gpts", 64, True, "auto"))
        tuned = self._term([
            *base, "physics.terms.rrtmgp_radiation.lw_solver=noscat",
            "physics.terms.rrtmgp_radiation.gas_optics_mode=per_gpt",
            "physics.terms.rrtmgp_radiation.gpt_chunk=8",
            "physics.terms.rrtmgp_radiation.use_scan=false",
            "physics.terms.rrtmgp_radiation.column_block=null"])
        self.assertEqual(self._options(tuned),
                         ("noscat", "per_gpt", 8, False, None))

    def test_every_factory_preset_declares_the_options(self):
        # ``echam-jam`` and ``echam-jam-m7`` carry the same keys (their JAM
        # packages need offline-safe overrides to build; composing is enough).
        for preset in ("echam-jam", "echam-jam-m7", "echam-forced-flux"):
            cfg = _compose([*_NULL_EMISSIONS, f"physics={preset}"])
            for option in ("radiation_lw_solver", "radiation_gas_optics_mode",
                           "radiation_gpt_chunk", "radiation_use_scan",
                           "radiation_column_block"):
                self.assertIn(option, cfg.physics, msg=f"{preset}: {option}")


class TestFactoryPresetParameterOverrides(unittest.TestCase):
    """Per-scheme parameters on the factory-built presets (#933).

    ``physics.<scheme argument>.<field>=`` on ``echam-jam`` /
    ``echam-forced-flux`` must behave like
    ``physics.terms.<term>.params.<field>=`` on a term-list preset: the
    field is set, every other field keeps what the preset would have used,
    unknown fields are rejected, numeric fields stay differentiable leaves.
    Construction only; nothing is integrated. The JAM core is the
    placeholder because CI does not install the optional ``mam4_jax``.
    """

    _JAM = (*_NULL_EMISSIONS, "physics=echam-jam", "grid=echam_t42_l8_sigma",
            "physics.jam_microphysics=placeholder")
    _FORCED = ("physics=echam-forced-flux", "grid=echam_t42_l8_sigma")

    @staticmethod
    def _params(physics, category):
        term = next(t for t in physics.terms if t.category == category)
        return term.params.get_value()

    def test_scheme_fields_reach_both_factory_presets(self):
        # The Tiedtke retune knobs (#682: the deep and shallow entrainment
        # and the closure timescale), a cloud-fraction field and a radiation
        # field, on each factory-built preset.
        overrides = [
            "+physics.convection.entrpen=4e-4",
            "+physics.convection.entrscv=2e-3",
            "+physics.convection.tau=3600.0",
            "+physics.clouds.crs=0.95",
            "+physics.radiation.cloud_inhomogeneity_liquid=0.7",
        ]
        for preset in (self._JAM, self._FORCED):
            with self.subTest(preset=preset[-2:]):
                physics = build_physics(_compose([*preset, *overrides]))
                conv = self._params(physics, "convection")
                self.assertAlmostEqual(float(conv.entrpen), 4e-4)
                self.assertAlmostEqual(float(conv.entrscv), 2e-3)
                self.assertAlmostEqual(float(conv.tau), 3600.0)
                self.assertAlmostEqual(
                    float(self._params(physics, "cloud_fraction").crs), 0.95)
                self.assertAlmostEqual(float(self._params(
                    physics, "radiation").cloud_inhomogeneity_liquid), 0.7)

    def test_2m_microphysics_field_reaches_the_jam_preset(self):
        physics = build_physics(_compose(
            [*self._JAM, "+physics.microphysics_2m.ccraut=5.0"]))
        self.assertAlmostEqual(
            float(self._params(physics, "clouds").ccraut), 5.0)

    def test_one_field_override_leaves_every_other_value_identical(self):
        # The override is applied on top of what the factory itself chose
        # (e.g. the JAM radiation default cloud_inhomogeneity_ice = 0.7, not
        # the class default 0.8), so exactly one recorded value may change.
        from flax import nnx

        from jcm.provenance import describe_params

        base = build_physics(_compose([*self._JAM]))
        tuned = build_physics(_compose(
            [*self._JAM, "+physics.convection.entrpen=4e-4"]))
        base_p, tuned_p = describe_params(base), describe_params(tuned)
        self.assertEqual(base_p.keys(), tuned_p.keys())
        changed = sorted(k for k in base_p if base_p[k] != tuned_p[k])
        self.assertEqual(changed, ["tiedtke_convection.params.entrpen"])
        # Same term list and same static (aux) configuration everywhere.
        self.assertEqual([t.name for t in base.terms],
                         [t.name for t in tuned.terms])
        self.assertEqual(
            jax.tree_util.tree_structure(nnx.state(base, nnx.Param)),
            jax.tree_util.tree_structure(nnx.state(tuned, nnx.Param)))
        self.assertAlmostEqual(float(self._params(
            tuned, "radiation").cloud_inhomogeneity_ice), 0.7)

    def test_radiation_override_keeps_the_factory_radiation_choice(self):
        physics = build_physics(_compose(
            [*self._JAM, "+physics.radiation.cloud_inhomogeneity_liquid=0.7"]))
        rad = self._params(physics, "radiation")
        self.assertAlmostEqual(float(rad.cloud_inhomogeneity_ice), 0.7)

    def _term_params(self, physics, name):
        return next(t for t in physics.terms if t.name == name).params.get_value()

    def test_seasalt_scale_reaches_the_jam_preset(self):
        # The sea-salt emission scale, a #682 calibration lever: the CLI
        # string reaches the Gong term; the other field keeps its default.
        physics = build_physics(_compose(
            [*self._JAM, "+physics.seasalt.scale=1.7"]))
        ss = self._term_params(physics, "jam_seasalt_emissions")
        self.assertAlmostEqual(float(ss.scale), 1.7)
        self.assertAlmostEqual(float(ss.wind_exponent), 3.41, places=5)
        dms = self._term_params(physics, "jam_dms_emissions")
        self.assertEqual(float(dms.flux_scale), 1.0)

    def test_dms_flux_scale_reaches_the_jam_preset(self):
        physics = build_physics(_compose(
            [*self._JAM, "+physics.dms.flux_scale=0.6"]))
        dms = self._term_params(physics, "jam_dms_emissions")
        self.assertAlmostEqual(float(dms.flux_scale), 0.6)
        ss = self._term_params(physics, "jam_seasalt_emissions")
        # The scale is a float32 leaf; 1.53 is not exactly representable.
        self.assertAlmostEqual(float(ss.scale), SEASALT_SCALE_DEFAULT,
                               places=6)

    def test_dust_mapping_reaches_the_jam_preset(self):
        # jax-gcm#995: ``dust`` has no bare class default to apply a mapping
        # on (the base object is composition-derived), so the override is
        # layered on ``DustParameters.preset(...)`` built from the
        # ``jam_dust_*`` flags and the run's own truncation — both CLI knobs
        # combine rather than one silently winning. This test class builds
        # physics without passing the grid's actual coords (construction
        # only, per the class docstring), so — same as every other
        # resolution-dependent default this factory builds (clouds_p,
        # radiation_p, ...) — the T63 default truncation applies regardless
        # of the ``echam_t42_l8_sigma`` grid named in the config, matching
        # ``test_jam_preset_ships_the_retuned_aerosol_defaults`` above.
        physics = build_physics(_compose(
            [*self._JAM, "+physics.dust.r_dust_umin=50.0",
             "physics.jam_dust_nduscale_scale=0.5"]))
        du = self._term_params(physics, "jam_dust_emissions")
        self.assertAlmostEqual(float(du.r_dust_umin), 50.0)
        np.testing.assert_allclose(
            np.asarray(du.nduscale_reg),
            np.array([1.05, 1.45, 1.45, 1.05, 1.05, 1.05, 1.45, 1.05]) * 0.5)

    def test_dust_override_on_a_preset_without_jam_is_rejected(self):
        with self.assertRaisesRegex(
                ValueError, r"\['dust'\] would be ignored"):
            build_physics(_compose(
                [*self._FORCED, "+physics.dust.r_dust_umin=50.0"]))

    def test_dust_unknown_field_is_rejected_with_the_valid_names(self):
        with self.assertRaisesRegex(
                ValueError, r"dust: unknown DustParameters field\(s\) "
                r"\['r_dust_umin_typo'\].*Valid fields: .*'r_dust_umin'"):
            build_physics(_compose(
                [*self._JAM, "+physics.dust.r_dust_umin_typo=50.0"]))

    def test_dust_override_changes_exactly_one_recorded_parameter(self):
        from flax import nnx

        from jcm.provenance import describe_params

        base = build_physics(_compose([*self._JAM]))
        base_p = describe_params(base)
        tuned = build_physics(_compose(
            [*self._JAM, "+physics.dust.r_dust_umin=50.0"]))
        tuned_p = describe_params(tuned)
        self.assertEqual(base_p.keys(), tuned_p.keys())
        self.assertEqual(
            sorted(k for k in base_p if base_p[k] != tuned_p[k]),
            ["jam_dust_emissions.params.r_dust_umin"])
        self.assertEqual([t.name for t in base.terms],
                         [t.name for t in tuned.terms])
        self.assertEqual(
            jax.tree_util.tree_structure(nnx.state(base, nnx.Param)),
            jax.tree_util.tree_structure(nnx.state(tuned, nnx.Param)))

    def test_dust_override_stays_a_differentiable_leaf(self):
        physics = build_physics(_compose(
            [*self._JAM, "+physics.dust.r_dust_umin=50.0"]))
        params = self._term_params(physics, "jam_dust_emissions")
        leaf = params.r_dust_umin
        self.assertTrue(any(x is leaf for x
                            in jax.tree_util.tree_leaves(params)))
        grads = jax.grad(lambda p: p.r_dust_umin ** 2,
                         allow_int=True)(params)
        self.assertAlmostEqual(float(grads.r_dust_umin), 2 * 50.0, places=5)

    def test_jam_preset_ships_the_retuned_aerosol_defaults(self):
        # A plain ``physics=echam-jam`` build carries the v3.1 calibration of
        # the JAM-MAM4 host: dust threshold and sea-salt scales, ARG's updraft
        # factor and one wet-removal scale, fitted with the cover set that
        # ``test_release_hosts_ship_the_calibrated_cloud_cover`` pins. DMS and
        # the convection fields are the ECHAM/jcm defaults.
        physics = build_physics(_compose([*self._JAM]))
        ss = self._term_params(physics, "jam_seasalt_emissions")
        self.assertAlmostEqual(float(ss.scale), 1.53, places=6)
        du = self._term_params(physics, "jam_dust_emissions")
        np.testing.assert_allclose(
            np.asarray(du.nduscale_reg),
            np.array([1.05, 1.45, 1.45, 1.05, 1.05, 1.05, 1.45, 1.05])
            * 0.85, rtol=1e-6)
        self.assertEqual(float(self._term_params(
            physics, "jam_dms_emissions").flux_scale), 1.0)
        self.assertAlmostEqual(float(self._term_params(
            physics, "arg_activation").tke_factor), 0.246, places=6)
        wet = self._term_params(physics, "jam_wet_deposition")
        np.testing.assert_allclose(
            (float(wet.incloud_scale), float(wet.impact_scale)), (1.22, 1.22),
            rtol=1e-6)
        self.assertAlmostEqual(float(self._term_params(
            physics, "convective_tracer_transport").conv_scav_scale), 1.22,
            places=6)
        # The Hydra doors still win over the shipped values.
        tuned = build_physics(_compose(
            [*self._JAM, "+physics.seasalt.scale=1.0",
             "physics.jam_dust_nduscale_scale=0.5"]))
        self.assertEqual(float(self._term_params(
            tuned, "jam_seasalt_emissions").scale), 1.0)
        np.testing.assert_allclose(
            np.asarray(self._term_params(
                tuned, "jam_dust_emissions").nduscale_reg),
            np.array([1.05, 1.45, 1.45, 1.05, 1.05, 1.05, 1.45, 1.05]) * 0.5)

    def test_release_hosts_ship_the_calibrated_cloud_cover(self):
        # The T63 L47 release hosts read the cover calibrated for their
        # droplet-number source (jcm/physics/clouds/echam_cloud_defaults.py):
        # one set for prescribed droplets (1M, 2M), one for droplets activated
        # from the JAM aerosol. The other T63 cloud fields (nadd, csecfrl) are
        # ECHAM's.
        prescribed = dict(crt=0.677, crs=0.908, nex=1.01, csatsc=0.737,
                          cinv=0.275)
        jam = dict(crt=0.727, crs=0.930, nex=1.14, csatsc=0.848, cinv=0.265)
        for name, calibrated in (("t63-echam-1m", prescribed),
                                 ("t63-echam-2m", prescribed),
                                 ("t63-echam-jam-mam4", jam)):
            overrides = [*_NULL_EMISSIONS, f"+configuration={name}"]
            if "jam" in name:
                overrides.append("physics.jam_microphysics=placeholder")
            cfg = _compose(overrides)
            physics = build_physics(cfg, build_coords(cfg))
            params = self._params(physics, "cloud_fraction")
            with self.subTest(configuration=name):
                for field, value in calibrated.items():
                    self.assertAlmostEqual(
                        float(getattr(params, field)), value, places=6,
                        msg=field)
                self.assertEqual(params.defaults_truncation, 63)
                self.assertEqual(int(params.nadd), 0)
                self.assertAlmostEqual(float(params.csecfrl), 5.0e-6)
                # Each 2M host's warm autoconversion and droplet floor.
                if name != "t63-echam-1m":
                    micro = self._params(physics, "clouds")
                    expected = ((12.5, 40.0) if name.endswith("2m")
                                else (30.0, 10.0))
                    self.assertEqual((float(micro.ccraut),
                                      float(micro.cdnc_min_fixed)), expected)

    def test_emission_override_changes_exactly_one_recorded_parameter(self):
        # The override is applied to the object the factory resolved, so the
        # provenance record differs from the un-overridden preset by that one
        # value and the pytree structure (leaves vs static aux) is unchanged.
        from flax import nnx

        from jcm.provenance import describe_params

        base = build_physics(_compose([*self._JAM]))
        base_p = describe_params(base)
        for override, key in (
                ("+physics.seasalt.scale=1.7",
                 "jam_seasalt_emissions.params.scale"),
                ("+physics.dms.flux_scale=0.6",
                 "jam_dms_emissions.params.flux_scale")):
            with self.subTest(override=override):
                tuned = build_physics(_compose([*self._JAM, override]))
                tuned_p = describe_params(tuned)
                self.assertEqual(base_p.keys(), tuned_p.keys())
                self.assertEqual(
                    sorted(k for k in base_p if base_p[k] != tuned_p[k]),
                    [key])
                self.assertEqual([t.name for t in base.terms],
                                 [t.name for t in tuned.terms])
                self.assertEqual(
                    jax.tree_util.tree_structure(nnx.state(base, nnx.Param)),
                    jax.tree_util.tree_structure(nnx.state(tuned, nnx.Param)))

    def test_emission_overrides_stay_differentiable_leaves(self):
        physics = build_physics(_compose(
            [*self._JAM, "+physics.seasalt.scale=1.7",
             "+physics.dms.flux_scale=0.6"]))
        for term, field, value in (("jam_seasalt_emissions", "scale", 1.7),
                                   ("jam_dms_emissions", "flux_scale", 0.6)):
            with self.subTest(field=field):
                params = self._term_params(physics, term)
                leaf = getattr(params, field)
                self.assertTrue(any(x is leaf for x
                                    in jax.tree_util.tree_leaves(params)))
                grads = jax.grad(lambda p: getattr(p, field) ** 2,
                                 allow_int=True)(params)
                self.assertAlmostEqual(float(getattr(grads, field)),
                                       2 * value, places=5)

    def test_emission_override_on_a_preset_without_jam_is_rejected(self):
        # echam-forced-flux composes MACv2-SP, which has no sea-salt or DMS
        # emission to tune; the override would be dropped without a trace.
        for override, name in (("+physics.seasalt.scale=1.7", "seasalt"),
                               ("+physics.dms.flux_scale=0.6", "dms")):
            with self.subTest(override=override):
                with self.assertRaisesRegex(
                        ValueError, rf"\['{name}'\] would be ignored"):
                    build_physics(_compose([*self._FORCED, override]))

    def test_emission_unknown_field_is_rejected_with_the_valid_names(self):
        for override, pattern in (
                ("+physics.seasalt.scal=1.7",
                 r"seasalt: unknown SeaSaltParameters field\(s\) \['scal'\]"
                 r".*Valid fields: .*'scale'"),
                ("+physics.dms.flux_scal=0.6",
                 r"dms: unknown DmsParameters field\(s\) \['flux_scal'\]"
                 r".*Valid fields: \['flux_scale'\]")):
            with self.subTest(override=override):
                with self.assertRaisesRegex(ValueError, pattern):
                    build_physics(_compose([*self._JAM, override]))

    # The JAM process schemes behind the door of #995, each with one field
    # and a CLI value: (echam_physics argument, term name, field, value).
    # ``seasalt`` and ``dms`` (#990) are covered above, ``dust`` below: its
    # base object is composition-derived (the ``jam_dust_*`` flags and the
    # run's truncation, not a bare class default), so it is not in
    # ``JAM_PARAMETER_CLASSES`` and is tested on its own rather than through
    # this generic table — ``echam_terms_test`` pins the same exclusion
    # against the factory's argument list.
    _JAM_DOORS = (
        ("anthropogenic_params", "jam_anthropogenic_emissions", "scale", 1.2),
        ("oxidants", "jam_prescribed_oxidants", "oh_ref", 3.0e6),
        ("sulfur_gas", "jam_sulfur_gas_chemistry", "soag_production", 1.0e-16),
        ("aqueous", "jam_aqueous_sulfur", "rate_scale", 0.8),
        ("activation", "arg_activation", "w_min", 0.2),
        ("cloud_borne_exchange", "jam_cloud_borne_exchange",
         "activation_timescale", 600.0),
        ("sedimentation", "jam_sedimentation", "velocity_scale", 0.9),
        ("drydep", "jam_dry_deposition", "z0", 2.0e-4),
        ("wetdep", "jam_wet_deposition", "incloud_scale", 0.5),
        ("tracer_diffusion", "tracer_vertical_diffusion",
         "diffusion_scale", 0.7),
        ("conv_transport", "convective_tracer_transport",
         "conv_scav_scale", 0.5),
    )

    #: Doors whose parameter is held by more than one term, so the provenance
    #: record changes in each: argument -> the other terms.
    _JAM_ALSO_RECORDED = {"tracer_diffusion": ("jam_cloud_borne_store",)}

    def test_wetdep_scales_reach_every_jam_configuration(self):
        # The wet-removal levers of the #682 retune: both CLI strings, on the
        # factory preset itself and on the two validated configurations that
        # select it. The other four wetdep fields keep their defaults.
        from jcm.physics.aerosol.jam.wetdep.wetdep_term import WetDepParameters

        default = WetDepParameters.default()
        # ``++``: the preset sets both scales (the v3.1 calibration).
        strings = ["++physics.wetdep.incloud_scale=0.5",
                   "++physics.wetdep.impact_scale=0.25"]
        for label, base in (
                ("echam-jam", self._JAM),
                ("ma-t63-l47", ("+configuration=ma-t63-l47",
                                "physics.jam_microphysics=placeholder")),
                ("t63-echam-jam-mam4", ("+configuration=t63-echam-jam-mam4",
                                        "physics.jam_microphysics=placeholder"))):
            with self.subTest(preset=label):
                wet = self._term_params(
                    build_physics(_compose([*base, *strings])),
                    "jam_wet_deposition")
                self.assertAlmostEqual(float(wet.incloud_scale), 0.5)
                self.assertAlmostEqual(float(wet.impact_scale), 0.25)
                for field in ("sol_factb", "mu_water_air", "conv_scav_ratio",
                              "conv_updraft_velocity"):
                    self.assertEqual(float(getattr(wet, field)),
                                     float(getattr(default, field)), field)

    def test_each_jam_door_changes_exactly_one_recorded_parameter(self):
        # The override lands on its own scheme's term only: the provenance
        # record differs from the un-overridden preset by that one value, and
        # the term list and the pytree structure (leaves vs static aux) are
        # unchanged.
        from flax import nnx

        from jcm.provenance import describe_params

        base = build_physics(_compose([*self._JAM]))
        base_p = describe_params(base)
        for arg, term, field, value in self._JAM_DOORS:
            with self.subTest(door=arg):
                # ``++``: the preset sets some doors' fields itself.
                tuned = build_physics(_compose(
                    [*self._JAM, f"++physics.{arg}.{field}={value}"]))
                got = float(getattr(self._term_params(tuned, term), field))
                self.assertAlmostEqual(got / value, 1.0, places=5)
                tuned_p = describe_params(tuned)
                self.assertEqual(base_p.keys(), tuned_p.keys())
                self.assertEqual(
                    sorted(k for k in base_p if base_p[k] != tuned_p[k]),
                    sorted(f"{t}.params.{field}" for t in
                           (term, *self._JAM_ALSO_RECORDED.get(arg, ()))))
                self.assertEqual([t.name for t in base.terms],
                                 [t.name for t in tuned.terms])
                self.assertEqual(
                    jax.tree_util.tree_structure(nnx.state(base, nnx.Param)),
                    jax.tree_util.tree_structure(nnx.state(tuned, nnx.Param)))

    def test_jam_door_overrides_stay_differentiable_leaves(self):
        for arg, term, field, value in self._JAM_DOORS:
            with self.subTest(door=arg):
                physics = build_physics(_compose(
                    [*self._JAM, f"++physics.{arg}.{field}={value}"]))
                params = self._term_params(physics, term)
                leaf = getattr(params, field)
                self.assertTrue(any(x is leaf for x
                                    in jax.tree_util.tree_leaves(params)))
                grads = jax.grad(lambda p: getattr(p, field) ** 2,
                                 allow_int=True)(params)
                self.assertAlmostEqual(
                    float(getattr(grads, field)) / (2 * value), 1.0, places=5)

    def test_jam_door_on_a_preset_without_jam_is_rejected(self):
        # echam-forced-flux composes MACv2-SP: none of the JAM schemes exist,
        # so every one of these would be dropped without a trace.
        for arg, _, field, value in self._JAM_DOORS:
            with self.subTest(door=arg):
                with self.assertRaisesRegex(
                        ValueError, rf"\['{arg}'\] would be ignored"):
                    build_physics(_compose(
                        [*self._FORCED, f"+physics.{arg}.{field}={value}"]))

    def test_jam_door_unknown_field_is_rejected_with_the_valid_names(self):
        from jcm.physics.aerosol.jam.jam_terms import JAM_PARAMETER_CLASSES

        for arg, _, field, value in self._JAM_DOORS:
            with self.subTest(door=arg):
                cls = JAM_PARAMETER_CLASSES[arg].__name__
                with self.assertRaisesRegex(
                        ValueError,
                        rf"{arg}: unknown {cls} field\(s\) \['{field}_typo'\]"
                        rf".*Valid fields: .*'{field}'"):
                    build_physics(_compose(
                        [*self._JAM, f"+physics.{arg}.{field}_typo={value}"]))

    def test_flag_gated_jam_doors_need_their_flag(self):
        # The anthropogenic emission, the cloud-borne exchange and the
        # convective transport are composed only with their flags. The preset
        # sets conv_transport itself, so its block is dropped first: the
        # override must be what is refused.
        for flag, arg, field, drop in (
                ("jam_anthropogenic", "anthropogenic_params", "scale", []),
                ("jam_cloud_borne", "cloud_borne_exchange",
                 "activation_timescale", []),
                ("jam_convective_transport", "conv_transport",
                 "conv_scav_scale", ["~physics.conv_transport"])):
            with self.subTest(door=arg):
                with self.assertRaisesRegex(
                        ValueError, rf"\['{arg}'\] would be ignored"):
                    build_physics(_compose(
                        [*self._JAM, f"physics.{flag}=false", *drop,
                         f"++physics.{arg}.{field}=1.5"]))

    def test_convective_transport_off_needs_the_presets_block_dropped(self):
        # echam-jam sets the calibrated conv_scav_scale, which would be
        # ignored without the transport, so the A/B drops it explicitly.
        with self.assertRaisesRegex(
                ValueError, r"\['conv_transport'\] would be ignored"):
            build_physics(_compose(
                [*self._JAM, "physics.jam_convective_transport=false"]))
        build_physics(_compose(
            [*self._JAM, "physics.jam_convective_transport=false",
             "~physics.conv_transport"]))

    def test_unknown_field_is_rejected_with_the_valid_names(self):
        cfg = _compose([*self._JAM, "+physics.convection.entrpn=4e-4"])
        with self.assertRaisesRegex(
                ValueError, r"convection: unknown ConvectionParameters "
                r"field\(s\) \['entrpn'\].*Valid fields: .*'entrpen'"):
            build_physics(cfg)

    def test_override_of_a_scheme_not_composed_is_rejected(self):
        # echam-jam runs the 2M scheme; a 1M override would be ignored.
        cfg = _compose([*self._JAM, "+physics.microphysics.ccraut=5.0"])
        with self.assertRaisesRegex(ValueError, r"\['microphysics'\] would "
                                    "be ignored"):
            build_physics(cfg)

    def test_cu_lmfmid_flag_and_mapping_conflict(self):
        cfg = _compose([*self._FORCED, "+physics.cu_lmfmid=false",
                        "+physics.convection.cu_lmfmid=true"])
        with self.assertRaisesRegex(ValueError, "cu_lmfmid is set both"):
            build_physics(cfg)
        # Either alone works; the flag also survives a mapping of OTHER
        # fields (it chooses the base the mapping is applied to).
        for extra in (["+physics.cu_lmfmid=false"],
                      ["+physics.convection.cu_lmfmid=false"],
                      ["+physics.cu_lmfmid=false",
                       "+physics.convection.entrpen=4e-4"]):
            with self.subTest(extra=extra):
                conv = self._params(build_physics(
                    _compose([*self._FORCED, *extra])), "convection")
                self.assertFalse(bool(conv.cu_lmfmid))

    def test_parity_with_the_term_list_door(self):
        # One conversion serves both doors, so the built parameter has the
        # same value, Python type and dtype; the vdiff string alias shows
        # the enum-like spellings normalize identically too.
        term_list = build_physics(_compose([
            "physics=echam", "grid=echam_t42_l8_sigma",
            "++physics.terms.tiedtke_convection.params.entrpen=4e-4",
            "++physics.terms.tte_tke_vertical_diffusion.params."
            "surface_layer_scheme=businger_dyer",
        ]))
        factory = build_physics(_compose([
            *self._FORCED, "+physics.convection.entrpen=4e-4",
            "+physics.vertical_diffusion.surface_layer_scheme=businger_dyer",
        ]))
        for category, field in (("convection", "entrpen"),
                                ("vertical_diffusion",
                                 "surface_layer_scheme")):
            a = getattr(self._params(term_list, category), field)
            b = getattr(self._params(factory, category), field)
            self.assertEqual(type(a), type(b), field)
            self.assertEqual(np.asarray(a).dtype, np.asarray(b).dtype, field)
            self.assertEqual(a, b, field)

    def test_overridden_parameter_stays_a_differentiable_leaf(self):
        physics = build_physics(_compose(
            [*self._JAM, "+physics.convection.entrpen=4e-4"]))
        conv = self._params(physics, "convection")
        # A pytree leaf, not static aux data baked into the treedef.
        self.assertTrue(any(leaf is conv.entrpen
                            for leaf in jax.tree_util.tree_leaves(conv)))
        grads = jax.grad(lambda p: p.entrpen ** 2 * p.tau,
                         allow_int=True)(conv)
        self.assertTrue(np.isfinite(grads.entrpen))
        self.assertAlmostEqual(float(grads.entrpen),
                               2 * 4e-4 * float(conv.tau), places=3)


class TestSpeedyPresetIsTheFactory(unittest.TestCase):
    """``physics=speedy`` and ``speedy_physics()`` are one composition.

    The term-list preset re-expresses the factory's term order in YAML, so
    nothing but this test stops the two doors drifting apart -- a static
    switch set in one and not the other (the slab land once was) gives the
    CLI and the Python API different climates under the same name. The
    comparison is of the whole module graph: term classes and order, every
    static attribute (``land_model``, ``prescribed_fluxes``, ...) through the
    nnx graph definition, and every parameter leaf by value and dtype.
    """

    @staticmethod
    def _assert_same_physics(test, built, expected):
        from flax import nnx

        graph_built, state_built = nnx.split(built)
        graph_expected, state_expected = nnx.split(expected)
        test.assertEqual(graph_built, graph_expected)
        leaves_built = jax.tree_util.tree_leaves_with_path(state_built)
        leaves_expected = jax.tree_util.tree_leaves_with_path(state_expected)
        test.assertEqual([path for path, _ in leaves_built],
                         [path for path, _ in leaves_expected])
        for (path, a), (_, b) in zip(leaves_built, leaves_expected):
            a, b = np.asarray(a), np.asarray(b)
            test.assertEqual(a.dtype, b.dtype, path)
            np.testing.assert_array_equal(a, b, err_msg=str(path))

    def test_speedy_preset_builds_the_factory_default(self):
        from jcm.physics.speedy.speedy_terms import speedy_physics

        self._assert_same_physics(
            self, build_physics(_compose(["physics=speedy"])), speedy_physics())

    def test_forced_flux_preset_differs_only_in_the_forced_surface(self):
        from jcm.physics.speedy.speedy_terms import (
            SpeedySurfaceFlux,
            speedy_physics,
        )

        self._assert_same_physics(
            self, build_physics(_compose(["physics=speedy-forced-flux"])),
            speedy_physics().replace(
                "surface", SpeedySurfaceFlux(prescribed_fluxes=True)))

    def test_the_comparison_sees_a_static_switch(self):
        # The guard is only worth having if a land-model difference fails it.
        from jcm.physics.speedy.speedy_terms import speedy_physics

        with self.assertRaises(AssertionError):
            self._assert_same_physics(
                self,
                build_physics(_compose([
                    "physics=speedy",
                    "+physics.terms.speedy_surface_flux.land_model=prescribed",
                ])),
                speedy_physics())

    def test_the_land_is_slab_from_either_door(self):
        from jcm.physics.speedy.speedy_terms import (
            SpeedySurfaceFlux,
            speedy_physics,
        )

        def land(physics):
            (term,) = [t for t in physics.terms
                       if isinstance(t, SpeedySurfaceFlux)]
            return term.land_model

        self.assertEqual(SpeedySurfaceFlux().land_model, "slab")
        self.assertEqual(land(speedy_physics()), "slab")
        self.assertEqual(land(speedy_physics(land_model="prescribed")),
                         "prescribed")
        for preset in ("speedy", "speedy-forced-flux"):
            with self.subTest(preset=preset):
                self.assertEqual(
                    land(build_physics(_compose([f"physics={preset}"]))),
                    "slab")
        # The calibrated configuration composes the same land.
        self.assertEqual(
            land(build_physics(_compose(["+configuration=speedy-t31"]))),
            "slab")


    def test_the_preset_steps_as_the_python_model_does(self):
        """``speedy-t31`` integrates at the step the Python ``Model`` takes by default.

        The run group's default step is the ECHAM one, so the preset has to
        name SPEEDY's; the Python API derives it from the physics
        (``stable_time_step_minutes``). A preset that names another value is a
        second model under the same name, calibrated at a step the Python
        route never takes.
        """
        from jcm.model import Model
        from jcm.runners import build_coords, resolve_effective_time_step_seconds
        from jcm.terrain import TerrainData

        cfg = _compose(["+configuration=speedy-t31"])
        coords = build_coords(cfg)
        model = Model(coords=coords, terrain=TerrainData.aquaplanet(coords),
                      physics=build_physics(cfg, coords))
        self.assertEqual(resolve_effective_time_step_seconds(cfg),
                         float(model.dt_si.magnitude))


class TestTermListNumericOverrides(unittest.TestCase):
    """A numeric ``++physics.terms.<term>.params.<field>=`` is an array leaf.

    The term-list door converts the override through ``with_field_overrides``,
    which gives it the dtype and shape of the default it replaces; the 1M
    scheme's ``cloud_microphysics_column_sweep`` casts each floating parameter
    leaf with ``leaf.astype``, which a Python float does not have.
    """

    _ECHAM = ("physics=echam", "grid=echam_t42_l8_sigma")
    _ECHAM_2M = ("physics=echam-rrtmgp-2m", "grid=echam_t42_l8_sigma")

    @staticmethod
    def _term_params(physics, name):
        return next(t for t in physics.terms if t.name == name).params.get_value()

    @staticmethod
    def _tiny_column_sweep(params):
        """One 1M column sweep (4 levels, a liquid cloud) with ``params``."""
        import jax.numpy as jnp

        import jcm.constants as c
        from jcm.physics.clouds.echam_1m import cloud_microphysics_column_sweep

        nlev = 4
        p = np.linspace(60000.0, 95000.0, nlev)
        t = np.linspace(272.0, 288.0, nlev)
        dp = np.full(nlev, 5000.0)
        rho = p / (c.rd * t)
        zeros = jnp.zeros(nlev)
        args = [jnp.asarray(a) for a in (
            t, np.full(nlev, 4e-3), np.full(nlev, 3e-4), np.zeros(nlev),
            zeros, zeros, zeros, zeros, np.full(nlev, 0.6), p, dp, rho,
            dp / (rho * c.grav), np.full(nlev, 8e7))]
        return cloud_microphysics_column_sweep(*args, 1200.0, params)

    def test_1m_override_strings_build_array_leaves_and_run_the_sweep(self):
        from jcm.physics.clouds.echam_1m import MicrophysicsParameters

        cfg = _compose([
            *self._ECHAM,
            "++physics.terms.echam_1m_microphysics.params.ccraut=20.0",
            "++physics.terms.echam_1m_microphysics.params.ccsaut=60.0",
            # A whole number is an int on the command line; it must still
            # become the float array the field holds.
            "++physics.terms.echam_1m_microphysics.params.ccsacl=1",
        ])
        params = self._term_params(build_physics(cfg), "echam_1m_microphysics")
        base = MicrophysicsParameters.default()
        for field, value in (("ccraut", 20.0), ("ccsaut", 60.0), ("ccsacl", 1.0)):
            with self.subTest(field=field):
                leaf = getattr(params, field)
                self.assertIsInstance(leaf, jax.Array)
                self.assertEqual(leaf.dtype, getattr(base, field).dtype)
                self.assertEqual(leaf.shape, ())
                self.assertEqual(float(leaf), value)
        tendencies, state = self._tiny_column_sweep(params)
        self.assertTrue(all(np.all(np.isfinite(np.asarray(x)))
                            for x in jax.tree_util.tree_leaves((tendencies, state))))

    def test_2m_override_string_builds_an_array_leaf(self):
        from jcm.physics.clouds.lohmann_2m_params import CloudParams2M

        cfg = _compose([
            *self._ECHAM_2M,
            "++physics.terms.lohmann_2m_microphysics.params.ccraut=5.0"])
        params = self._term_params(build_physics(cfg), "lohmann_2m_microphysics")
        leaf, base = params.ccraut, CloudParams2M.default().ccraut
        self.assertIsInstance(leaf, jax.Array)
        self.assertEqual((leaf.dtype, leaf.shape), (base.dtype, base.shape))
        self.assertEqual(float(leaf), 5.0)
        # The preset's own YAML values (ccsaut: 95.0) are array leaves too.
        self.assertIsInstance(params.ccsaut, jax.Array)

    def test_a_flag_set_to_two_is_an_error_not_a_true_flag(self):
        cfg = _compose([
            *self._ECHAM,
            "++physics.terms.echam_1m_microphysics.params."
            "autoconversion_twomey=2"])
        with self.assertRaisesRegex(
                ValueError, r"physics\.terms\.echam_1m_microphysics\.params"
                r"\.autoconversion_twomey: 2 is not representable as bool"):
            build_physics(cfg)
        # A Hydra boolean sets it.
        off = build_physics(_compose([
            *self._ECHAM,
            "++physics.terms.echam_1m_microphysics.params."
            "autoconversion_twomey=false"]))
        self.assertIs(self._term_params(
            off, "echam_1m_microphysics").autoconversion_twomey, False)

    def test_a_list_for_a_scalar_field_names_the_config_key(self):
        cfg = _compose([
            *self._ECHAM,
            "++physics.terms.echam_1m_microphysics.params.ccraut=[1.0,2.0]"])
        with self.assertRaisesRegex(
                ValueError, r"physics\.terms\.echam_1m_microphysics\.params"
                r"\.ccraut: this field is a scalar"):
            build_physics(cfg)


class TestEmulatorGhgGuard(unittest.TestCase):
    """The emulator must refuse CH4/N2O forcing it cannot represent.

    Its features carry only ozone and CO2 and its labels are generated at
    RRTMGP's defaults, so a scenario varying either gas would get fluxes
    with no trace of the forcing (jax-gcm#738).
    """

    def _physics(self, emulated):
        from jcm.physics.echam.echam_terms import echam_physics
        return echam_physics(
            radiation_scheme="emulated" if emulated else "rrtmgp")

    def _forcing(self, **overrides):
        from jcm.forcing import (
            DEFAULT_CH4_VMR_PPMV, DEFAULT_N2O_VMR_PPMV,
        )
        import types
        return types.SimpleNamespace(
            ch4_vmr=np.asarray(overrides.get("ch4", DEFAULT_CH4_VMR_PPMV)),
            n2o_vmr=np.asarray(overrides.get("n2o", DEFAULT_N2O_VMR_PPMV)),
        )

    def test_default_greenhouse_gases_pass(self):
        guard_emulator_ghg_forcing(self._physics(True), self._forcing())

    def test_non_default_ch4_is_rejected_with_an_actionable_message(self):
        with self.assertRaises(ValueError) as ctx:
            guard_emulator_ghg_forcing(self._physics(True),
                                       self._forcing(ch4=3.0))
        msg = str(ctx.exception)
        self.assertIn("ch4_vmr", msg)
        self.assertIn("echam-rrtmgp-2m", msg)

    def test_non_default_n2o_is_rejected(self):
        with self.assertRaises(ValueError):
            guard_emulator_ghg_forcing(self._physics(True),
                                       self._forcing(n2o=0.40))

    def test_rrtmgp_consumes_both_gases_so_it_is_never_guarded(self):
        guard_emulator_ghg_forcing(self._physics(False),
                                   self._forcing(ch4=3.0, n2o=0.40))

    def test_absent_forcing_is_not_an_error(self):
        guard_emulator_ghg_forcing(self._physics(True), None)

    def test_transient_timeseries_forcing_is_inspected(self):
        # A file-based scenario stores the gas as a TimeSeries, which is
        # exactly the case the guard exists for; np.asarray raises on it,
        # so an unwrapped check would silently pass the run through.
        import types

        from jcm.forcing import DEFAULT_CH4_VMR_PPMV, make_time_series

        rising = make_time_series(
            np.array([DEFAULT_CH4_VMR_PPMV, 2.4, 3.0]),
            np.arange("2000-01-01", "2000-01-04", dtype="datetime64[D]"),
        )
        forcing = types.SimpleNamespace(
            ch4_vmr=rising, n2o_vmr=self._forcing().n2o_vmr)
        with self.assertRaises(ValueError) as ctx:
            guard_emulator_ghg_forcing(self._physics(True), forcing)
        self.assertIn("ch4_vmr", str(ctx.exception))

    def test_constant_default_timeseries_still_passes(self):
        import types

        from jcm.forcing import DEFAULT_CH4_VMR_PPMV, make_time_series

        flat = make_time_series(
            np.full(3, DEFAULT_CH4_VMR_PPMV), np.arange("2000-01-01", "2000-01-04", dtype="datetime64[D]"))
        forcing = types.SimpleNamespace(
            ch4_vmr=flat, n2o_vmr=self._forcing().n2o_vmr)
        guard_emulator_ghg_forcing(self._physics(True), forcing)


class TestWarnOnConfigTraps:
    """The config cross-validation warnings (invalid-but-runnable combos).

    Uses lightweight stand-ins — a physics object is just something with a
    ``.terms`` list of named terms, and a forcing is a namespace carrying the
    two MACv2-SP weight fields — so the checks are exercised without building a
    real (expensive) model. Every finding is a WARNING; the tests assert both
    that it fires on its trap combo and that it stays silent on the sane one.
    """

    @staticmethod
    def _physics(*names):
        import types
        return types.SimpleNamespace(
            terms=[types.SimpleNamespace(name=n) for n in names])

    @staticmethod
    def _cfg(terrain="aquaplanet", forcing_kind="default", run_mode=None,
             **forcing_keys):
        from omegaconf import OmegaConf
        cfg = {"terrain": {"kind": terrain},
               "forcing": {"kind": forcing_kind, **forcing_keys}}
        if run_mode is not None:
            cfg["run"] = {"mode": run_mode}
        return OmegaConf.create(cfg)

    @staticmethod
    def _coords(truncation=63, nlev=47, vertical="hybrid"):
        # ``_grid_token`` reads ``coords.horizontal.total_wavenumbers`` and maps
        # ``total_wavenumbers - 2`` to ``t{trunc}``; the level-aware oxidant
        # predicate reads ``coords.nodal_shape[0]`` for the layer count and
        # ``_vertical_kind`` reads ``coords.vertical`` (isinstance
        # HybridCoordinates) for the family. A lightweight stub avoids building a
        # real (expensive) coordinate system, but ``vertical`` is a REAL dinosaur
        # coordinate object so the isinstance classification is faithful. t63 is
        # published; t42 (truncation=42) is not. nlev defaults to a PUBLISHED
        # layer count (47) so the level-dependent oxidant bundle resolves unless
        # a test overrides it (nlev=8 for the t63_l8 gap; vertical='sigma' for
        # the sigma-on-published-(token,nlev) gap).
        import types

        import numpy as np
        n = int(nlev)
        if vertical == "sigma":
            from dinosaur.sigma_coordinates import SigmaCoordinates
            vert = SigmaCoordinates.equidistant(n)
        else:
            from dinosaur.hybrid_coordinates import HybridCoordinates
            vert = HybridCoordinates(a_boundaries=np.zeros(n + 1),
                                     b_boundaries=np.linspace(0.0, 1.0, n + 1))
        return types.SimpleNamespace(
            horizontal=types.SimpleNamespace(
                total_wavenumbers=int(truncation) + 2),
            nodal_shape=(n,), vertical=vert)

    @staticmethod
    def _pyses_dycore():
        # ``is_pyses`` is decided by ``hasattr(dycore, "colmap")``.
        import types
        return types.SimpleNamespace(colmap=object())

    @staticmethod
    def _macv2_forcing(loaded=False):
        import types

        import jax.numpy as jnp

        from jcm.forcing import make_time_series
        if loaded:
            yw = make_time_series(jnp.full((2, 9), 0.3), np.arange("2000-01-01", "2000-01-03", dtype="datetime64[D]"))
            ac = make_time_series(jnp.full((2, 2, 9), 0.7), np.arange("2000-01-01", "2000-01-03", dtype="datetime64[D]"))
        else:
            yw = jnp.ones(9)
            ac = jnp.ones((2, 9))
        return types.SimpleNamespace(
            aerosol_year_weight=yw, aerosol_ann_cycle=ac)

    @staticmethod
    def _surface_forcing(align_mode):
        # A resolved ForcingData stand-in carrying a surface SST TimeSeries with
        # the given alignment; `_forcing_tracks_calendar` reads its align_mode
        # (the other surface fields are static). BY_DATE(_INTERP) => transient.
        import types

        import jax.numpy as jnp

        from jcm.forcing import make_time_series
        sst = make_time_series(jnp.zeros((2, 4, 4)), np.arange("2000-01-01", "2000-01-03", dtype="datetime64[D]"),
                               align_mode=align_mode)
        static = jnp.zeros((4, 4))
        return types.SimpleNamespace(
            sea_surface_temperature=sst, sice_am=static, snowc_am=static,
            soilw_am=static, stl_am=static)

    # 1. JAM + aquaplanet terrain
    def test_jam_aquaplanet_terrain_warns(self, caplog):
        from jcm.runners import warn_on_config_traps
        with caplog.at_level("WARNING"):
            warn_on_config_traps(
                self._cfg(terrain="aquaplanet"),
                self._physics("jam_seasalt_emissions"), None)
        assert "terrain=aquaplanet" in caplog.text
        assert "Gong sea-salt" in caplog.text

    def test_jam_realistic_terrain_silent(self, caplog):
        from jcm.runners import warn_on_config_traps
        with caplog.at_level("WARNING"):
            warn_on_config_traps(
                self._cfg(terrain="from_file"),
                self._physics("jam_seasalt_emissions"), None)
        assert "terrain=aquaplanet" not in caplog.text

    # 2. aquaplanet terrain + from_file forcing
    def test_aquaplanet_from_file_forcing_warns(self, caplog):
        from jcm.runners import warn_on_config_traps
        with caplog.at_level("WARNING"):
            warn_on_config_traps(
                self._cfg(terrain="aquaplanet", forcing_kind="from_file"),
                self._physics("macv2_sp_aerosol"), None)
        assert "from_file over terrain=aquaplanet" in caplog.text

    def test_from_file_forcing_with_real_terrain_silent(self, caplog):
        from jcm.runners import warn_on_config_traps
        with caplog.at_level("WARNING"):
            warn_on_config_traps(
                self._cfg(terrain="from_file", forcing_kind="from_file"),
                self._physics("macv2_sp_aerosol"),
                self._macv2_forcing(loaded=True))
        assert "from_file over terrain=aquaplanet" not in caplog.text

    # 3. Prognostic aerosol with every emission input nulled
    def test_jam_zero_emissions_warns_and_names_keys(self, caplog):
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", emissions_file=None,
                        dms_file=None, dust_file=None, oxidants_file=None)
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"), None)
        assert "zero-emission JAM baseline" in caplog.text
        for key in ("emissions_file", "dms_file", "dust_file",
                    "oxidants_file"):
            assert key in caplog.text

    def test_nulling_the_real_sources_still_warns_with_dust_companions_auto(
            self, caplog):
        """The dust companions must not vote on whether a run has emissions.

        Adding them to ``emission_keys`` silently broke ``len(unset) ==
        len(emission_keys)`` and suppressed the warning for exactly the
        aerosol-dark JAM run it exists to catch (Codex P2). Any non-None
        companion reproduces it; ``_resolve_emission_inputs`` discards them
        anyway once ``dust_file`` is null.
        """
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file",
                        emissions_file=None, dms_file=None, dust_file=None,
                        oxidants_file=None,
                        dust_preferential_file="/tmp/pref.nc",
                        dust_soil_types_file="/tmp/soil.nc",
                        dust_regions_file="/tmp/reg.nc",
                        dust_roughness_file="/tmp/rough.nc")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"), None)
        assert "zero-emission JAM baseline" in caplog.text

    def test_jam_with_emissions_silent(self, caplog):
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file",
                        emissions_file="hf://bundles/t63/emissions_pd.nc",
                        dms_file="hf://bundles/t63/dms.nc",
                        dust_file="hf://bundles/t63/dust_potential_sources.nc",
                        oxidants_file="hf://bundles/t63_l47/oxidants_pd.nc")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"), None)
        assert "zero-emission JAM baseline" not in caplog.text

    # 4. MACv2-SP all-ones default weights
    def test_macv2_default_weights_warn(self, caplog):
        from jcm.runners import warn_on_config_traps
        with caplog.at_level("WARNING"):
            warn_on_config_traps(
                self._cfg(terrain="from_file"),
                self._physics("macv2_sp_aerosol"),
                self._macv2_forcing(loaded=False))
        assert "perpetual year-2005" in caplog.text

    def test_macv2_default_weights_warn_when_forcing_none(self, caplog):
        from jcm.runners import warn_on_config_traps
        with caplog.at_level("WARNING"):
            warn_on_config_traps(
                self._cfg(terrain="from_file"),
                self._physics("macv2_sp_aerosol"), None)
        assert "perpetual year-2005" in caplog.text

    def test_macv2_loaded_weights_silent(self, caplog):
        from jcm.runners import warn_on_config_traps
        with caplog.at_level("WARNING"):
            warn_on_config_traps(
                self._cfg(terrain="from_file"),
                self._physics("macv2_sp_aerosol"),
                self._macv2_forcing(loaded=True))
        assert "perpetual year-2005" not in caplog.text

    def test_macv2_on_jam_path_silent(self, caplog):
        # JAM keeps MACv2-SP as a passive optics fudge; warning 4 must not
        # fire there (the all-ones weights are not the concern on that path).
        from jcm.runners import warn_on_config_traps
        with caplog.at_level("WARNING"):
            warn_on_config_traps(
                self._cfg(terrain="from_file"),
                self._physics("macv2_sp_aerosol", "jam_seasalt_emissions"),
                self._macv2_forcing(loaded=False))
        assert "perpetual year-2005" not in caplog.text

    # 5. Transient (amip/era5) forcing + present-day JAM emissions
    def test_transient_forcing_present_day_jam_emissions_warns(self, caplog):
        # amip/era5 encode transience as a `years` range + by_date_interp
        # align on top of `kind: from_file`; emissions_file/oxidants_file: auto
        # then resolve the present-day *_pd bundles. Read on a PUBLISHED grid
        # (t63) so `auto` resolves to a real bundle — the mismatch this warns
        # about (F2). On an unpublished grid `auto` resolves to None instead,
        # which warning 3 covers (see the pySES/t42 tests below).
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", forcing_kind="from_file",
                        years=[1979, 1983], align="by_date_interp",
                        emissions_file="auto", dms_file="auto",
                        dust_file="auto", oxidants_file="auto")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"),
                                 None, coords=self._coords(63))
        assert "present-day JAM emissions" in caplog.text
        assert "emissions_file" in caplog.text
        assert "oxidants_file" in caplog.text

    def test_transient_warning_override_is_hydra_launchable(self, caplog):
        # The remedy the transient warning prints must actually launch (F2): a
        # bare ``{`` is Hydra override syntax (this repo's own year-pattern
        # tests cannot pass it on the CLI), so the recommended form quotes the
        # value. Pull the copy-pasteable override out of the warning and compose
        # it through Hydra to prove it parses to the literal ``{year}`` path —
        # tying the advertised string to one that is guaranteed launchable.
        import re

        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", forcing_kind="from_file",
                        years=[1979, 1983], align="by_date_interp",
                        emissions_file="auto", dms_file="auto",
                        dust_file="auto", oxidants_file="auto")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"),
                                 None, coords=self._coords(63))
        # The whole single-quoted argument: 'forcing.emissions_file="...{year}..."'.
        m = re.search(
            r"'(forcing\.emissions_file=\"[^']*\{year\}[^']*\")'", caplog.text)
        assert m, f"no quoted emissions override advertised in: {caplog.text}"
        # The shell strips the OUTER single quotes; Hydra receives the inner
        # double-quoted token. Substitute the <grid> placeholder and compose.
        hydra_token = m.group(1).replace("<grid>", "t63")
        composed = _compose([hydra_token])
        assert (composed.forcing.emissions_file
                == "hf://bundles/t63/emissions_amip/{year}.nc")

    def test_transient_forcing_explicit_emission_paths_silent(self, caplog):
        # Explicit year-matched paths (not `auto`) opt out of the warning.
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(
            terrain="from_file", forcing_kind="from_file",
            years=[1979, 1983], align="by_date_interp",
            emissions_file="hf://bundles/t63/emissions_1980.nc",
            oxidants_file="hf://bundles/t63_l47/oxidants_1980.nc")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"), None)
        assert "present-day JAM emissions" not in caplog.text

    def test_resolved_by_date_forcing_under_align_auto_warns(self, caplog):
        # F1 (round 12): a single multi-year netCDF under the default
        # `align: auto` resolves to BY_DATE at build time, but the config still
        # reads `align: auto` / `years: null`. Keying only on those config keys
        # would classify it non-transient and skip the warning. Transience is
        # read off the RESOLVED forcing's surface alignment instead, so the
        # present-day-emissions mismatch still fires.
        from jcm.forcing import BY_DATE
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", forcing_kind="from_file",
                        align="auto", emissions_file="auto", dms_file="auto",
                        dust_file="auto", oxidants_file="auto")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"),
                                 self._surface_forcing(BY_DATE),
                                 coords=self._coords(63))
        assert "present-day JAM emissions" in caplog.text

    def test_resolved_wrap_year_forcing_under_align_auto_silent(self, caplog):
        # The other side of F1: a 12-month climatology under `align: auto`
        # resolves to WRAP_YEAR — not transient — so a present-day-emissions run
        # off it is the intended climatological baseline, not a mismatch.
        from jcm.forcing import WRAP_YEAR
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", forcing_kind="from_file",
                        align="auto", emissions_file="auto", dms_file="auto",
                        dust_file="auto", oxidants_file="auto")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"),
                                 self._surface_forcing(WRAP_YEAR),
                                 coords=self._coords(63))
        assert "present-day JAM emissions" not in caplog.text

    def test_default_forcing_auto_emissions_silent(self, caplog):
        # Non-transient forcing (no `years`, default align) + auto on a
        # PUBLISHED grid is the canonical present-day run — auto resolves to
        # real bundles, so neither the transient mismatch (5) nor the
        # zero-emission baseline (3) fires.
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", forcing_kind="default",
                        emissions_file="auto", dms_file="auto",
                        dust_file="auto", oxidants_file="auto")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"),
                                 None, coords=self._coords(63))
        assert "present-day JAM emissions" not in caplog.text
        assert "zero-emission JAM baseline" not in caplog.text

    # 3 (F2). RESOLVED-value awareness: `auto` that nulls on the pySES path or
    # an unpublished grid is the silently-degraded run the zero-emission
    # warning must catch — the raw cfg still reads "auto" and would miss it.
    def test_jam_auto_null_on_pyses_warns(self, caplog):
        # ne30/pySES JAM: the four emission keys are `auto` (default) but the
        # pySES backend publishes no per-grid bundles, so every one resolves to
        # None — a sea-salt-only run that used to be silent.
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", forcing_kind="from_file",
                        emissions_file="auto", dms_file="auto",
                        dust_file="auto", oxidants_file="auto")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"),
                                 None, coords=self._coords(63),
                                 dycore=self._pyses_dycore())
        assert "zero-emission JAM baseline" in caplog.text
        assert "pySES" in caplog.text
        # No spurious present-day-emissions warning: those keys resolved to
        # None, not to a *_pd bundle.
        assert "present-day JAM emissions" not in caplog.text

    def test_jam_auto_null_on_pyses_names_the_volcanic_source(self, caplog):
        # The grid-free volcanic product (#1190) still resolves on pySES, so
        # the run is not sulfur-free and the warning says what is left.
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", forcing_kind="from_file",
                        emissions_file="auto", dms_file="auto",
                        dust_file="auto", oxidants_file="auto",
                        volcanic_file="auto")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions",
                                                    "jam_volcanic_emissions"),
                                 None, coords=self._coords(63),
                                 dycore=self._pyses_dycore())
        assert "zero-emission JAM baseline" in caplog.text
        assert "Gong sea salt and volcanic SO2; other sulfur" in caplog.text
        # Without the term (``jam_volcanic: false``) the file emits nothing.
        caplog.clear()
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"),
                                 None, coords=self._coords(63),
                                 dycore=self._pyses_dycore())
        assert "only aerosol sources are Gong sea salt; sulfur" in caplog.text

    def test_jam_auto_null_non_mirrored_grid_warns(self, caplog):
        # A JAM spectral run on an unpublished grid (t42): `auto` resolves to
        # None (no bundle to fetch) and the ONE combined warning names the grid
        # — replacing the invisible info-level log the resolver used to emit.
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", forcing_kind="from_file",
                        emissions_file="auto", dms_file="auto",
                        dust_file="auto", oxidants_file="auto")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"),
                                 None, coords=self._coords(42))
        assert "zero-emission JAM baseline" in caplog.text
        assert "'t42'" in caplog.text
        for key in ("emissions_file", "dms_file", "dust_file",
                    "oxidants_file"):
            assert key in caplog.text

    def test_jam_auto_on_published_grid_silent(self, caplog):
        # t63 JAM with the `auto` bundles: every key resolves to a real
        # present-day bundle, so the zero-emission warning stays silent.
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", forcing_kind="from_file",
                        emissions_file="auto", dms_file="auto",
                        dust_file="auto", oxidants_file="auto")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"),
                                 None, coords=self._coords(63))
        assert "zero-emission JAM baseline" not in caplog.text

    def test_jam_auto_unpublished_level_warns_partial(self, caplog):
        # t63_l8: published horizontal grid, unpublished layer count (F2). The
        # level-free emissions/dms/dust bundles resolve, but the level-resolved
        # oxidants bundle (L47/L95 only) nulls — a PARTIAL silent-degrade the
        # config (reading 'auto') hides. The dedicated warning names the nulled
        # key without the all-zero-baseline message.
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", forcing_kind="from_file",
                        emissions_file="auto", dms_file="auto",
                        dust_file="auto", oxidants_file="auto")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"),
                                 None, coords=self._coords(63, nlev=8))
        assert "partial zero-emission JAM baseline" in caplog.text
        assert "oxidants_file" in caplog.text
        assert "L47/L95" in caplog.text
        # Only oxidants nulled — the level-free keys did NOT, so the emissions/
        # dms/dust keys are not named as unresolved.
        assert "emissions_file" not in caplog.text

    def test_jam_auto_sigma_vertical_warns_partial(self, caplog):
        # Codex round 14: a SIGMA grid at a published (token, nlev) — e.g.
        # echam_t42_l8_sigma at t63/l47 — passes the horizontal+level gate but
        # the oxidant bundle is on hybrid-level pressures, so oxidants_file=auto
        # nulls while the level-free keys resolve. Same PARTIAL branch as the
        # t63_l8 gap, but the warning must name the SIGMA reason (not the layer
        # count, which here IS published).
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", forcing_kind="from_file",
                        emissions_file="auto", dms_file="auto",
                        dust_file="auto", oxidants_file="auto")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(
                cfg, self._physics("jam_dust_emissions"), None,
                coords=self._coords(63, nlev=47, vertical="sigma"))
        assert "partial zero-emission JAM baseline" in caplog.text
        assert "oxidants_file" in caplog.text
        # The message names the sigma vertical as the reason (the layer count 47
        # is published, so it cannot be blamed here).
        assert "sigma" in caplog.text
        # Level-free keys resolved on the published t63 grid → not named.
        assert "emissions_file" not in caplog.text

    # SCM (run.mode=scm) family sweep. The single-column model builds no gridded
    # surface: it runs on TerrainData.single_column() + ForcingData.zeros and
    # consumes none of cfg.terrain/cfg.forcing or the prescribed emission
    # inputs. So the gridded-surface / transient / MACv2-weight traps are gated
    # off and JAM gets one honest, mode-specific zero-emission message — even on
    # a PUBLISHED grid where the resolved-value logic would have stayed silent.
    def test_jam_scm_fires_single_column_zero_emission_message(self, caplog):
        # t63 is published, so warning 3's resolved-value logic would classify
        # `auto` as a real bundle and say nothing; the SCM attaches no forcing,
        # so the honest scm-specific message must fire instead.
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", forcing_kind="from_file",
                        run_mode="scm",
                        emissions_file="auto", dms_file="auto",
                        dust_file="auto", oxidants_file="auto")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"),
                                 None, coords=self._coords(63))
        assert "single-column mode" in caplog.text
        assert "zero-emission apart from any online sources" in caplog.text
        # The gridded resolved-value message and the transient message are NOT
        # the ones used in SCM.
        assert "zero-emission JAM baseline" not in caplog.text
        assert "present-day JAM emissions" not in caplog.text

    def test_jam_scm_aquaplanet_terrain_trap_gated_off(self, caplog):
        # Warning 1 is meaningless under scm (the SCM ignores cfg.terrain and
        # always runs on a single flat-ocean column). One honest message only.
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="aquaplanet", run_mode="scm")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_seasalt_emissions"),
                                 None, coords=self._coords(63))
        assert "terrain=aquaplanet" not in caplog.text
        assert "single-column mode" in caplog.text

    def test_scm_aquaplanet_from_file_forcing_trap_gated_off(self, caplog):
        # Warning 2 is meaningless under scm (no forcing built, single-column
        # terrain — no gridded masks can disagree). Non-JAM: fully silent.
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="aquaplanet", forcing_kind="from_file",
                        run_mode="scm")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("macv2_sp_aerosol"), None)
        assert "from_file over terrain=aquaplanet" not in caplog.text

    def test_macv2_scm_default_weights_trap_gated_off(self, caplog):
        # Warning 4's remedy (forcing=macv2_sp) cannot be applied in scm — the
        # SCM never builds forcing from cfg — so it is gated off.
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", run_mode="scm")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("macv2_sp_aerosol"), None)
        assert "perpetual year-2005" not in caplog.text

    def test_transient_jam_scm_present_day_trap_gated_off(self, caplog):
        # Warning 5 is meaningless under scm (no transient surface forcing, no
        # emissions consumed). Only the honest scm message fires.
        from jcm.runners import warn_on_config_traps
        cfg = self._cfg(terrain="from_file", forcing_kind="from_file",
                        run_mode="scm",
                        years=[1979, 1983], align="by_date_interp",
                        emissions_file="auto", dms_file="auto",
                        dust_file="auto", oxidants_file="auto")
        with caplog.at_level("WARNING"):
            warn_on_config_traps(cfg, self._physics("jam_dust_emissions"),
                                 None, coords=self._coords(63))
        assert "present-day JAM emissions" not in caplog.text
        assert "single-column mode" in caplog.text


class TestAttachMacv2Weights(unittest.TestCase):
    """``forcing.macv2_file`` loads real MACv2-SP weights onto ForcingData."""

    @staticmethod
    def _write_macv2(path):
        import numpy as np
        import xarray as xr
        nplume, years, nweek, nfeat = 9, np.array([2004, 2005, 2006]), 52, 2
        yw = np.arange(nplume * years.size,
                       dtype=float).reshape(nplume, years.size)
        ac = np.arange(nplume * nweek * nfeat,
                       dtype=float).reshape(nplume, nweek, nfeat)
        xr.Dataset(
            {"year_weight": (("plume", "years"), yw),
             "ann_cycle": (("plume", "week", "feature"), ac)},
            coords={"years": years},
        ).to_netcdf(path)

    def test_macv2_file_attaches_timeseries(self):
        import tempfile

        from omegaconf import OmegaConf

        from jcm.forcing import TimeSeries
        from jcm.physics.speedy.speedy_coords import get_speedy_coords
        from jcm.runners import _attach_macv2_weights

        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "MACv2.0-SP_v1.nc"
            self._write_macv2(p)
            cfg = OmegaConf.create({"kind": "default", "macv2_file": str(p)})
            forcing = _attach_macv2_weights(None, cfg, coords)
        self.assertIsInstance(forcing.aerosol_year_weight, TimeSeries)
        self.assertIsInstance(forcing.aerosol_ann_cycle, TimeSeries)
        self.assertEqual(forcing.aerosol_year_weight.values.shape, (3, 9))

    def test_macv2_file_unset_is_noop(self):
        from omegaconf import OmegaConf

        from jcm.runners import _attach_macv2_weights
        cfg = OmegaConf.create({"kind": "default", "macv2_file": None})
        self.assertIsNone(_attach_macv2_weights(None, cfg, None))

    def test_macv2_file_auto_loads_packaged_spv2(self):
        # macv2_file=auto (the forcing=macv2_sp default) resolves the repo-
        # packaged SPv2.1 file and attaches its real (non-all-ones) weights.
        import numpy as np
        from omegaconf import OmegaConf

        from jcm.physics.speedy.speedy_coords import get_speedy_coords
        from jcm.runners import _attach_macv2_weights

        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        cfg = OmegaConf.create({"kind": "default", "macv2_file": "auto"})
        forcing = _attach_macv2_weights(None, cfg, coords)
        yw = np.asarray(forcing.aerosol_year_weight.values)
        # SPv2.1's real years 1850..2023; the trailing fill years are cut.
        self.assertEqual(yw.shape, (174, 9))
        self.assertFalse(np.isnan(yw).any())
        self.assertFalse(np.allclose(yw, 1.0))

    def test_pyses_path_attaches_macv2_weights(self):
        """``forcing=macv2_sp`` on pySES must still load ``macv2_file`` (F1).

        ``build_forcing``'s pySES branch returns before the spectral tail, so
        the ONE dycore-agnostic attachment the tail performs that
        ``pyses_build_forcing`` does not — the plume-indexed MACv2-SP weights
        (no horizontal field, so no column sampling needed) — must be applied on
        the pySES path via the shared ``_attach_macv2_weights``. Otherwise
        ``forcing=macv2_sp`` loads the surface file but silently drops its
        mandatory ``macv2_file``, the exact silent-ignore trap warning 4
        recommends this very config to escape.
        """
        import tempfile
        import types
        from unittest import mock

        from omegaconf import OmegaConf

        from jcm.forcing import ForcingData, TimeSeries
        from jcm.physics.speedy.speedy_coords import get_speedy_coords
        from jcm.runners import build_forcing

        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        # ``is_pyses`` is decided by ``hasattr(dycore, "colmap")``; a stub with
        # that attribute takes the pySES branch without a real CAM-SE build.
        fake_dycore = types.SimpleNamespace(colmap=object())
        base = ForcingData.zeros(nodal_shape=(1, 4))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "MACv2.0-SP_v1.nc"
            self._write_macv2(p)
            cfg = OmegaConf.create({"forcing": {
                "kind": "from_file", "file": "dummy.nc", "ozone_file": "null",
                "emissions_file": "null", "dms_file": "null",
                "dust_file": "null", "oxidants_file": "null",
                "macv2_file": str(p)}})
            with mock.patch("jcm.dycore.pyses.forcing.build_forcing",
                            return_value=base) as pfb:
                forcing = build_forcing(cfg, coords, dycore=fake_dycore)
        pfb.assert_called_once()
        # The weights rode through the pySES early return.
        self.assertIsInstance(forcing.aerosol_year_weight, TimeSeries)
        self.assertIsInstance(forcing.aerosol_ann_cycle, TimeSeries)


class TestEmissionAutoResolution(unittest.TestCase):
    """The ``auto`` prescribed-emission resolution (issue #640).

    ``auto`` is the only grid-portable mechanism: it composes the concrete
    per-grid bundle path from the mirror manifest + the grid token, so
    one config follows the grid. There is no user-facing ``{grid}``/``{nlev}``
    path template (removed as a redundant simplification, #640) — an explicit
    path is taken verbatim; only ``{year}`` is expanded downstream.
    """

    def _coords(self):
        from jcm.runners import build_coords
        return build_coords(
            _compose(["physics.land_model=prescribed",  # land not under test
                       "physics=echam", "grid=echam_t63_l47_hybrid"]))

    def test_explicit_path_taken_verbatim(self):
        # No {grid}/{nlev} substitution: an explicit forcing path passes through
        # _resolve_one_emission_input unchanged (auto is the grid-portable path).
        from jcm.runners import _resolve_one_emission_input
        coords = self._coords()
        self.assertEqual(
            _resolve_one_emission_input(
                "hf://bundles/t63_l47/oxidants_pd.nc", "oxidants_file",
                coords, jam=True, is_pyses=False),
            "hf://bundles/t63_l47/oxidants_pd.nc")
        # A {year} pattern is left intact for the later yearly expansion.
        self.assertEqual(
            _resolve_one_emission_input(
                "hf://bundles/t63/emissions/{year}.nc", "emissions_file",
                coords, jam=True, is_pyses=False),
            "hf://bundles/t63/emissions/{year}.nc")
        # Explicit null opts out.
        self.assertIsNone(
            _resolve_one_emission_input(
                "null", "emissions_file", coords, jam=True, is_pyses=False))

    def test_auto_builds_per_grid_bundle_for_jam(self):
        from unittest import mock

        from jcm import runners
        coords = self._coords()
        # Echo the hf:// path instead of fetching, so we can assert what the
        # auto default resolved to.
        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p):
            emis = runners._resolve_one_emission_input(
                "auto", "emissions_file", coords, jam=True, is_pyses=False)
            ox = runners._resolve_one_emission_input(
                "auto", "oxidants_file", coords, jam=True, is_pyses=False)
        self.assertEqual(emis, "hf://bundles/t63/emissions_pd.nc")
        self.assertEqual(ox, "hf://bundles/t63_l47/oxidants_pd.nc")

    def test_auto_is_none_for_non_jam_and_pyses(self):
        from jcm.runners import _resolve_one_emission_input
        coords = self._coords()
        self.assertIsNone(_resolve_one_emission_input(
            "auto", "dms_file", coords, jam=False, is_pyses=False))
        self.assertIsNone(_resolve_one_emission_input(
            "auto", "dms_file", coords, jam=True, is_pyses=True))

    def test_auto_grid_free_volcanic_product_resolves_on_pyses_too(self):
        # The volcanic point sources (#1190) are one grid-free file, mapped
        # onto the columns when they load: no per-grid bundle to be missing.
        from unittest import mock

        from jcm import runners
        coords = self._coords()
        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p):
            for is_pyses in (False, True):
                self.assertEqual(
                    runners._resolve_one_emission_input(
                        "auto", "volcanic_file", coords, jam=True,
                        is_pyses=is_pyses),
                    "hf://products/volcanic_so2_cmip.nc")
            self.assertIsNone(runners._resolve_one_emission_input(
                "auto", "volcanic_file", coords, jam=False, is_pyses=False))

    def test_explicit_null_opts_out(self):
        from jcm.runners import _resolve_one_emission_input
        coords = self._coords()
        for val in (None, "null", ""):
            self.assertIsNone(_resolve_one_emission_input(
                val, "dust_file", coords, jam=True, is_pyses=False))

    def test_auto_fetch_failure_is_loud_and_names_the_fix(self):
        from unittest import mock

        from jcm import runners
        coords = self._coords()

        def _raise(_p):
            raise FileNotFoundError("cold cache")

        with mock.patch.object(forcing_assembly, "_resolve_data_path", side_effect=_raise):
            with self.assertRaises(FileNotFoundError) as ctx:
                runners._resolve_one_emission_input(
                    "auto", "emissions_file", coords, jam=True, is_pyses=False)
        msg = str(ctx.exception)
        self.assertIn("hf://bundles/t63/emissions_pd.nc", msg)
        self.assertIn("forcing.emissions_file=null", msg)
        self.assertIn("prefetch", msg.lower())


class TestBuildForcingAutoEmissionsWiring(unittest.TestCase):
    """End-to-end: a JAM ``auto`` default reaches the bundle fetch.

    And fails loudly when the bundle cannot be resolved.
    """

    def test_jam_default_forcing_fetches_bundles_and_fails_loud(self):
        from unittest import mock

        from jcm.runners import build_coords, build_forcing
        # A published grid (t63): the auto default resolves the per-grid bundle
        # and eagerly fetches it, so a cold cache must fail loudly here.
        cfg = _compose(["physics=echam-jam", "grid=echam_t63_l47_hybrid",
                        "physics.jam_microphysics=placeholder"])
        coords = build_coords(cfg)

        def _raise(_path, **_kw):
            raise FileNotFoundError("no network in test")

        # The auto default resolves the first emission bundle, whose fetch we
        # force to fail — build_forcing must surface it, not silently continue.
        with mock.patch("jcm.data.remote.fetch", side_effect=_raise):
            with self.assertRaises(FileNotFoundError) as ctx:
                build_forcing(cfg, coords)
        self.assertIn("hf://bundles/t63/", str(ctx.exception))

    def test_jam_auto_nulls_on_non_mirrored_grid_without_fetch(self):
        """A non-mirrored grid (t42) auto-nulls emissions, no fetch (Codex P1).

        The mirror publishes bundles only for ``PUBLISHED_GRIDS``; a JAM run on
        any other grid (e.g. echam_t42_l8_sigma) must restore the null,
        emission-free baseline automatically — resolving ``auto`` to None with
        NO fetch (so the documented ``physics=echam-jam grid=echam_t42_l8_sigma
        forcing.emissions_file=<explicit>`` workflow no longer aborts). The
        silent-degrade WARNING is emitted by ``warn_on_config_traps`` from the
        resolved values (F2), not an info log in the resolver — so the resolver
        stays a pure, side-effect-light resolution
        (see ``TestConfigTraps.test_jam_auto_null_non_mirrored_grid_warns``).
        """
        from unittest import mock

        from jcm import runners
        from jcm.runners import build_coords
        cfg = _compose(["physics.land_model=prescribed",  # land not under test
                        "physics=echam-jam", "grid=echam_t42_l8_sigma",
                        "physics.jam_microphysics=placeholder"])
        coords = build_coords(cfg)

        # The grid-free volcanic product (#1190) is the one fetch: it is
        # mapped onto any grid, so it has no per-grid bundle to be missing.
        volcanic = "hf://products/volcanic_so2_cmip.nc"

        def _no_fetch(path):
            if path == volcanic:
                return path
            raise AssertionError(f"no fetch expected, got {path!r}")

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=_no_fetch):
            out = runners._resolve_emission_inputs(
                cfg.forcing, cfg, coords, is_pyses=False)
        for key in ("emissions_file", "dms_file", "dust_file",
                    "oxidants_file"):
            self.assertIsNone(out.get(key))
        self.assertEqual(out.get("volcanic_file"), volcanic)

    def test_jam_oxidants_auto_nulls_on_unpublished_level_count(self):
        """Published horizontal grid + unpublished layer count nulls ONLY the
        level-dependent oxidants; level-free keys still resolve (Codex P2).

        ``grid=echam_t42_l8_sigma grid.spectral_truncation=63`` is a published
        horizontal grid (t63) at an UNpublished layer count (l8). The mirror
        publishes oxidants only at L47/L95, so ``oxidants_file=auto`` must null
        (no nonexistent ``bundles/t63_l8/oxidants_pd.nc``) while the level-free
        emissions/dms/dust bundles under ``bundles/t63/`` still resolve.
        """
        from unittest import mock

        from jcm import runners
        from jcm.runners import build_coords
        cfg = _compose(["physics.land_model=prescribed",  # land not under test
                        "physics=echam-jam", "grid=echam_t42_l8_sigma",
                        "grid.spectral_truncation=63",
                        "physics.jam_microphysics=placeholder"])
        coords = build_coords(cfg)

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p):
            out = runners._resolve_emission_inputs(
                cfg.forcing, cfg, coords, is_pyses=False)
        # Level-free products resolve to their t63 (level-agnostic) bundles.
        self.assertEqual(out.get("emissions_file"),
                         "hf://bundles/t63/emissions_pd.nc")
        self.assertEqual(out.get("dms_file"), "hf://bundles/t63/dms.nc")
        self.assertEqual(out.get("dust_file"),
                         "hf://bundles/t63/dust_potential_sources.nc")
        # The level-dependent oxidant bundle does not exist at l8 → auto→None.
        self.assertIsNone(out.get("oxidants_file"))

    def test_jam_oxidants_auto_resolves_on_published_level_count(self):
        """A published grid AND layer count (t63_l47) resolves oxidants (P2).

        The level gate must not over-reject: on ``echam_t63_l47_hybrid`` the
        oxidant bundle exists (L47 is published), so ``auto`` composes the
        level-resolved ``bundles/t63_l47/oxidants_pd.nc``.
        """
        from unittest import mock

        from jcm import runners
        from jcm.runners import build_coords
        for grid, nlev in (("echam_t63_l47_hybrid", 47),
                           ("echam_t63_l95_hybrid", 95)):
            with self.subTest(grid):
                cfg = _compose(["physics.land_model=prescribed",  # land not under test
                                "physics=echam-jam", f"grid={grid}",
                                "physics.jam_microphysics=placeholder"])
                coords = build_coords(cfg)
                with mock.patch.object(forcing_assembly, "_resolve_data_path",
                                       side_effect=lambda p: p):
                    out = runners._resolve_emission_inputs(
                        cfg.forcing, cfg, coords, is_pyses=False)
                self.assertEqual(
                    out.get("oxidants_file"),
                    f"hf://bundles/t63_l{nlev}/oxidants_pd.nc")

    def test_jam_oxidants_auto_nulls_on_sigma_grid(self):
        """A sigma grid sharing a published (token, nlev) still nulls oxidants.

        Codex round 14: ``grid=echam_t42_l8_sigma grid.spectral_truncation=63
        grid.layers=47`` passes the (t63, l47) horizontal+level gate, but the
        oxidant bundle is on HYBRID-level pressures — mapping it level-for-level
        onto sigma levels is silently wrong and ``validate_oxidant_levels`` skips
        the coefficient check on ``SigmaCoordinates``. So ``oxidants_file=auto``
        must null on the sigma vertical while the level-free (purely horizontal)
        emissions/dms/dust bundles under ``bundles/t63/`` still resolve.
        """
        from unittest import mock

        from dinosaur.sigma_coordinates import SigmaCoordinates
        from jcm import runners
        from jcm.runners import build_coords
        cfg = _compose(["physics.land_model=prescribed",  # land not under test
                        "physics=echam-jam", "grid=echam_t42_l8_sigma",
                        "grid.spectral_truncation=63", "grid.layers=47",
                        "physics.jam_microphysics=placeholder"])
        coords = build_coords(cfg)
        # Guard the premise: this really is a sigma grid at the published
        # (t63, l47) — the exact silent-corruption combo the gate rejects.
        self.assertIsInstance(coords.vertical, SigmaCoordinates)
        self.assertEqual(coords.nodal_shape[0], 47)

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p):
            out = runners._resolve_emission_inputs(
                cfg.forcing, cfg, coords, is_pyses=False)
        # Level-free products resolve to their t63 (level-agnostic) bundles.
        self.assertEqual(out.get("emissions_file"),
                         "hf://bundles/t63/emissions_pd.nc")
        self.assertEqual(out.get("dms_file"), "hf://bundles/t63/dms.nc")
        self.assertEqual(out.get("dust_file"),
                         "hf://bundles/t63/dust_potential_sources.nc")
        # The hybrid-level oxidant bundle must NOT be pulled onto sigma.
        self.assertIsNone(out.get("oxidants_file"))

    def test_t119_jam_configuration_resolves_emission_free(self):
        """The ma-t119 configurations run emission-free (Codex P1).

        T119 has no mirror bundle, so the JAM ``auto`` default cannot resolve
        the four emission keys (bundles/t119/*.nc do not exist and the fetch
        would abort build_forcing). The configuration yamls null the keys
        explicitly (round-1 documentation — no longer load-bearing now that the
        published-grid whitelist auto-nulls any non-mirrored grid, see
        ``test_jam_auto_nulls_on_non_mirrored_grid_without_fetch``); assert the
        resolver requests NO fetch and yields None either way, so
        ``python -m jcm.main +configuration=ma-t119-l47`` is one command.
        """
        from unittest import mock

        from jcm import runners
        from jcm.runners import build_coords
        for name in ("ma-t119-l47", "ma-t119-l95"):
            with self.subTest(name):
                cfg = _compose([f"+configuration={name}"])
                coords = build_coords(cfg)
                calls = []

                def _record(path):
                    calls.append(path)
                    raise AssertionError("no emission fetch expected")

                with mock.patch.object(forcing_assembly, "_resolve_data_path",
                                       side_effect=_record):
                    out = runners._resolve_emission_inputs(
                        cfg.forcing, cfg, coords, is_pyses=False)
                self.assertEqual(calls, [])
                for key in ("emissions_file", "dms_file", "dust_file",
                            "oxidants_file"):
                    self.assertIsNone(out.get(key))

    def test_year_pattern_resolves_end_to_end(self):
        """A ``{year}`` emissions pattern expands to one file per year.

        ``{year}`` is the only remaining path template; the yearly expansion
        (issue #610) produces one file per year, opened together as one product.
        """
        from unittest import mock

        import xarray as xr
        from omegaconf import OmegaConf

        from jcm.runners import build_coords, build_forcing
        cfg = _compose([
            "physics=echam-jam", "grid=echam_t42_l8_sigma",
            "physics.jam_microphysics=placeholder",
            *_NULL_EMISSIONS,
        ])
        # Set the pattern path and year range directly: the Hydra override
        # grammar treats the ``{`` in ``{year}`` as syntax, so it cannot be
        # passed on the command line — but a preset yaml carries it verbatim.
        # ``years`` is likewise not in the base forcing struct.
        OmegaConf.set_struct(cfg, False)
        cfg.forcing.emissions_file = "hf://bundles/t42/emis/{year}.nc"
        cfg.forcing.emissions_align = "by_date"
        cfg.forcing.years = [2000, 2001]
        coords = build_coords(cfg)

        seen = {}

        def _capture_mfdataset(paths, **_kw):
            seen["paths"] = list(paths)
            return xr.Dataset()

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p), \
                mock.patch("xarray.open_mfdataset",
                           side_effect=_capture_mfdataset), \
                mock.patch("jcm.forcing.read_anthropogenic_emissions",
                           return_value={"sector": object()}), \
                mock.patch("jcm.forcing.read_prescribed_aerosol_emissions",
                           return_value=None), \
                mock.patch("jcm.forcing.validate_emissions_grid"):
            build_forcing(cfg, coords)

        # {year} expanded to the inclusive range; opened as one product.
        self.assertEqual(
            seen["paths"],
            ["hf://bundles/t42/emis/2000.nc", "hf://bundles/t42/emis/2001.nc"])

    def test_oxidants_year_matched_pattern_expands_and_concatenates(self):
        """A year-matched oxidants pattern expands + concatenates (Codex P1).

        Warning 5 recommends ``oxidants_file=.../{year}.nc`` for a transient
        run; ``_attach_oxidants`` must therefore honour the same yearly
        expansion + by-coords merge the emissions path does, or that remedy
        fails at startup. Assert the per-year files reach ``open_mfdataset``.
        """
        from unittest import mock

        import xarray as xr
        from omegaconf import OmegaConf

        from jcm.runners import build_coords, build_forcing
        cfg = _compose([
            "physics=echam-jam", "grid=echam_t42_l8_sigma",
            "physics.jam_microphysics=placeholder",
            *_NULL_EMISSIONS,
        ])
        OmegaConf.set_struct(cfg, False)
        cfg.forcing.oxidants_file = \
            "hf://bundles/t42_l8/oxidants_{year}.nc"
        cfg.forcing.oxidants_align = "by_date"
        cfg.forcing.years = [2000, 2001]
        coords = build_coords(cfg)

        seen = {}

        def _capture_mfdataset(paths, **_kw):
            seen["paths"] = list(paths)
            return xr.Dataset()

        # The set carries >1 file, so _attach_oxidants opens each to classify
        # its time axis (the incompatible-mixture guard). Both yearly files are
        # transient (datetime), so the set is uniform and the read proceeds.
        def _open_datetime_stub(path, **_kw):
            return xr.Dataset(
                coords={"time": np.array(["2000-06-15"], dtype="datetime64[ns]")})

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p), \
                mock.patch("xarray.open_mfdataset",
                           side_effect=_capture_mfdataset), \
                mock.patch("xarray.open_dataset",
                           side_effect=_open_datetime_stub), \
                mock.patch("jcm.forcing.read_oxidant_vmr",
                           return_value={"oh": object()}) as read_mock, \
                mock.patch("jcm.forcing.validate_oxidant_levels"):
            build_forcing(cfg, coords)

        # {year} expanded, files concatenated by coords as one product.
        self.assertEqual(
            seen["paths"],
            ["hf://bundles/t42_l8/oxidants_2000.nc",
             "hf://bundles/t42_l8/oxidants_2001.nc"])
        # Not a mirror product, so the declared mode is passed through (#884).
        self.assertEqual(read_mock.call_args.kwargs["align_mode"], "by_date")

    def test_oxidants_explicit_list_is_one_product(self):
        """An explicit-list oxidants_file is ONE product, opened together (F2).

        Unlike emissions (per-product merge over disjoint variables), every
        oxidant file must carry all four gases, so a list is the yearly files of
        a single product: the whole set goes to one ``open_mfdataset`` along one
        time axis and is read once. (A per-product ``dict.update`` would have
        been pure last-one-wins for the fully-overlapping oxidant maps.)
        """
        from unittest import mock

        import xarray as xr
        from omegaconf import OmegaConf

        from jcm.runners import build_coords, build_forcing
        cfg = _compose([
            "physics=echam-jam", "grid=echam_t42_l8_sigma",
            "physics.jam_microphysics=placeholder", *_NULL_EMISSIONS,
        ])
        OmegaConf.set_struct(cfg, False)
        cfg.forcing.oxidants_file = ["/ox_a.nc", "/ox_b.nc"]
        cfg.forcing.oxidants_align = "by_date"
        coords = build_coords(cfg)

        seen = {}

        def _capture_mfdataset(paths, **_kw):
            seen["paths"] = list(paths)
            return xr.Dataset()

        # Both members transient (datetime) → uniform, read proceeds.
        def _open_datetime_stub(path, **_kw):
            return xr.Dataset(coords={
                "time": np.array(["2000-06-15"], dtype="datetime64[ns]")})

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p), \
                mock.patch("xarray.open_mfdataset",
                           side_effect=_capture_mfdataset), \
                mock.patch("xarray.open_dataset",
                           side_effect=_open_datetime_stub), \
                mock.patch("jcm.forcing.read_oxidant_vmr",
                           return_value={"oh": object(), "no3": object()}) \
                as read_mock, \
                mock.patch("jcm.forcing.validate_oxidant_levels"):
            build_forcing(cfg, coords)

        # The whole list reached a single open_mfdataset (one product, one axis).
        self.assertEqual(seen["paths"], ["/ox_a.nc", "/ox_b.nc"])
        # Hydra stores the explicit Python list as ListConfig; it remains a
        # dated product rather than being mistaken for a scalar climatology.
        self.assertEqual(read_mock.call_args.kwargs["align_mode"], "by_date")

    def test_oxidants_mixed_time_axes_raise(self):
        """A mixed integer-month + datetime oxidant set is rejected loudly (F2).

        The genuinely-incompatible case ``_assert_uniform_time_axis``
        exists to catch: one member on an integer-month climatology axis, one on
        a datetime transient axis, in a single product's file set — silent
        NaN-fill / cryptic dtype clash under ``open_mfdataset`` is exactly the
        silent-ignore class this hardening abolishes.
        """
        from unittest import mock

        import xarray as xr
        from omegaconf import OmegaConf

        from jcm.runners import build_coords, build_forcing
        cfg = _compose([
            "physics=echam-jam", "grid=echam_t42_l8_sigma",
            "physics.jam_microphysics=placeholder", *_NULL_EMISSIONS,
        ])
        OmegaConf.set_struct(cfg, False)
        cfg.forcing.oxidants_file = ["/clim.nc", "/transient.nc"]
        coords = build_coords(cfg)

        def _open_mixed(path, **_kw):
            if "clim" in str(path):
                return xr.Dataset(coords={"time": np.arange(12)})  # integer month
            return xr.Dataset(coords={
                "time": np.array(["2000-06-15"], dtype="datetime64[ns]")})

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p), \
                mock.patch("xarray.open_dataset", side_effect=_open_mixed):
            with self.assertRaisesRegex(ValueError, "incompatible time axes"):
                build_forcing(cfg, coords)

    def _pyses_cfg(self, **forcing):
        """Build a minimal pySES-path forcing cfg (nulls unless overridden)."""
        from omegaconf import OmegaConf
        base = {"kind": "from_file", "file": "dummy.nc", "ozone_file": "null",
                "emissions_file": "null", "dms_file": "null",
                "dust_file": "null", "oxidants_file": "null"}
        base.update(forcing)
        return OmegaConf.create({"forcing": base})

    def _pyses_dycore_and_coords(self):
        import types

        from jcm.physics.speedy.speedy_coords import get_speedy_coords
        # ``is_pyses`` is decided by ``hasattr(dycore, "colmap")``; the stub
        # takes the pySES branch without a real CAM-SE build (the pySES forcing
        # loader is mocked, so its column internals are never read).
        return types.SimpleNamespace(colmap=object()), get_speedy_coords(
            layers=8, spectral_truncation=31)

    def test_pyses_oxidants_year_pattern_expands_before_loader(self):
        """Expand + open pySES oxidants ``{year}`` together before the loader (F1).

        The pySES branch previously handed ``oxidants_file`` straight through
        ``_resolve_data_path``, bypassing ``_expand_years`` and the uniform
        time-axis check — a documented transient run
        (``oxidants_file=.../{year}.nc`` + ``forcing.years``) would fetch a
        literal-brace path. Assert the expanded yearly list (via the SAME shared
        ``_resolve_oxidant_paths`` the spectral path uses) reaches the pySES
        forcing loader.
        """
        import xarray as xr

        from jcm.forcing import ForcingData
        from jcm.runners import build_forcing
        dycore, coords = self._pyses_dycore_and_coords()
        cfg = self._pyses_cfg(
            oxidants_file="hf://bundles/t42_l8/oxidants_{year}.nc",
            years=[2000, 2001])
        base = ForcingData.zeros(nodal_shape=(1, 4))
        seen = {}

        def _capture(_forcing_file, _dycore, **kw):
            seen.update(kw)
            return base

        # The >1-file set is opened per-member to classify its time axis
        # (uniform-mixture guard); both yearly files are transient (datetime).
        def _open_dt(_path, **_kw):
            return xr.Dataset(coords={
                "time": np.array(["2000-06-15"], dtype="datetime64[ns]")})

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p), \
                mock.patch("xarray.open_dataset", side_effect=_open_dt), \
                mock.patch("jcm.dycore.pyses.forcing.build_forcing",
                           side_effect=_capture):
            build_forcing(cfg, coords, dycore=dycore)
        self.assertEqual(
            seen["oxidants_file"],
            ["hf://bundles/t42_l8/oxidants_2000.nc",
             "hf://bundles/t42_l8/oxidants_2001.nc"])

    def test_pyses_emissions_year_pattern_expands_before_loader(self):
        """Expand pySES emissions ``{year}`` before the loader (same class as F1).

        The emissions input had the same bypass; a scalar ``{year}`` pattern must
        expand to that one product's yearly files (which ``attach_jam_forcing``
        opens by coords) instead of a literal-brace path.
        """
        import xarray as xr

        from jcm.forcing import ForcingData
        from jcm.runners import build_forcing
        dycore, coords = self._pyses_dycore_and_coords()
        cfg = self._pyses_cfg(
            emissions_file="hf://bundles/t42/emis_{year}.nc",
            years=[2000, 2001])
        base = ForcingData.zeros(nodal_shape=(1, 4))
        seen = {}

        def _capture(_forcing_file, _dycore, **kw):
            seen.update(kw)
            return base

        # The >1-file set is opened per-member to classify its time axis
        # (uniform-mixture guard); both yearly files are transient (datetime).
        def _open_dt(_path, **_kw):
            return xr.Dataset(coords={
                "time": np.array(["2000-06-15"], dtype="datetime64[ns]")})

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p), \
                mock.patch("xarray.open_dataset", side_effect=_open_dt), \
                mock.patch("jcm.dycore.pyses.forcing.build_forcing",
                           side_effect=_capture):
            build_forcing(cfg, coords, dycore=dycore)
        self.assertEqual(
            seen["emissions_file"],
            ["hf://bundles/t42/emis_2000.nc", "hf://bundles/t42/emis_2001.nc"])

    def test_pyses_emissions_list_with_year_element_expands_and_flattens(self):
        """A pySES emissions LIST with a ``{year}`` element expands + flattens (F1).

        pySES opens all emission files as ONE combined dataset, so each list
        element is expanded and the result flattened into a single path list —
        a ``{year}`` element becomes its yearly files, a plain climatology stays
        as-is. Previously the whole list reached ``_resolve_data_path`` with the
        literal ``{year}`` braces intact (``_expand_years`` only expands a scalar
        string), so the pattern element hit ``xr.open_dataset`` unexpanded.
        """
        import xarray as xr

        from jcm.forcing import ForcingData
        from jcm.runners import build_forcing
        dycore, coords = self._pyses_dycore_and_coords()
        cfg = self._pyses_cfg(
            emissions_file=["hf://bundles/t42/bb_{year}.nc",
                            "hf://bundles/t42/anthro.nc"],
            years=[2000, 2001])
        base = ForcingData.zeros(nodal_shape=(1, 4))
        seen = {}

        def _capture(_forcing_file, _dycore, **kw):
            seen.update(kw)
            return base

        # All members share a datetime axis, so the flattened set is uniform.
        def _open_dt(_path, **_kw):
            return xr.Dataset(coords={
                "time": np.array(["2000-06-15"], dtype="datetime64[ns]")})

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p), \
                mock.patch("xarray.open_dataset", side_effect=_open_dt), \
                mock.patch("jcm.dycore.pyses.forcing.build_forcing",
                           side_effect=_capture):
            build_forcing(cfg, coords, dycore=dycore)
        # The {year} element expanded to its yearly files; the climatology
        # passed through; all flattened into one list for the single open.
        self.assertEqual(
            seen["emissions_file"],
            ["hf://bundles/t42/bb_2000.nc", "hf://bundles/t42/bb_2001.nc",
             "hf://bundles/t42/anthro.nc"])

    def test_pyses_emissions_mixed_time_axes_raise(self):
        """A mixed climatology+transient emissions list is rejected on pySES (F1).

        pySES has no per-product alignment machinery (unlike the spectral
        ``_attach_emissions``, which opens each element as its own product), so a
        list mixing an integer-month climatology with a datetime transient cannot
        be aligned — the shared uniform-time-axis guard rejects it loudly rather
        than let ``open_mfdataset`` NaN-fill or clash cryptically.
        """
        import xarray as xr

        from jcm.runners import build_forcing
        dycore, coords = self._pyses_dycore_and_coords()
        cfg = self._pyses_cfg(
            emissions_file=["/clim.nc", "/transient.nc"])

        def _open_mixed(path, **_kw):
            if "clim" in str(path):
                return xr.Dataset(coords={"time": np.arange(12)})  # integer month
            return xr.Dataset(coords={
                "time": np.array(["2000-06-15"], dtype="datetime64[ns]")})

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p), \
                mock.patch("xarray.open_dataset", side_effect=_open_mixed):
            with self.assertRaisesRegex(ValueError, "incompatible time axes"):
                build_forcing(cfg, coords, dycore=dycore)

    def test_pyses_emissions_datetime_climatology_plus_transient_raise(self):
        """A CF-*datetime* climatology mixed with a datetime transient product
        is rejected on pySES (F1, the dtype-only-guard blind spot).

        The two products are dtype-identical (both real calendar axes), so a
        dtype-only classification waved them through and let by-coords outer-
        union their disjoint dates → NaN-fill. The per-product *span* classifier
        distinguishes them: the climatology element's 12 monthly stamps all fall
        in one calendar year (``climatology``), while the ``{year}`` element's
        yearly files span several (``transient``) — two kinds, so the combined
        open is refused.
        """
        import re

        import xarray as xr

        from jcm.runners import build_forcing
        dycore, coords = self._pyses_dycore_and_coords()
        cfg = self._pyses_cfg(
            emissions_file=["hf://bundles/t42/anthro_clim.nc",
                            "hf://bundles/t42/bb_{year}.nc"],
            years=[2000, 2001])

        def _open_by_path(path, **_kw):
            s = str(path)
            if "clim" in s:
                # 12 monthly CF-datetime samples, all within one calendar year.
                return xr.Dataset(coords={"time": np.array(
                    [f"2000-{m:02d}-15" for m in range(1, 13)],
                    dtype="datetime64[ns]")})
            # Transient yearly file: one sample stamped in its own year. Guard
            # the incidental non-yearly opens (e.g. the auto-ozone glob) whose
            # path need not carry a year on a clean CI install.
            m = re.search(r"(\d{4})", s)
            if m is None:
                return xr.Dataset()
            return xr.Dataset(coords={"time": np.array(
                [f"{m.group(1)}-06-15"], dtype="datetime64[ns]")})

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p), \
                mock.patch("xarray.open_dataset", side_effect=_open_by_path):
            with self.assertRaisesRegex(ValueError, "incompatible time axes"):
                build_forcing(cfg, coords, dycore=dycore)

    def test_pyses_emissions_transient_yearly_files_concatenate(self):
        """One transient product's multi-year yearly files still concatenate (F1).

        The improved per-product classifier must NOT falsely reject the
        legitimate case the guard exists to allow: N yearly files of ONE product
        with contiguous, non-overlapping (distinct calendar year) ranges. They
        classify ``(datetime, transient)`` together and flatten into the single
        by-coords open.
        """
        import re

        import xarray as xr

        from jcm.forcing import ForcingData
        from jcm.runners import build_forcing
        dycore, coords = self._pyses_dycore_and_coords()
        cfg = self._pyses_cfg(
            emissions_file="hf://bundles/t42/emis_{year}.nc",
            years=[2000, 2001, 2002])
        base = ForcingData.zeros(nodal_shape=(1, 4))
        seen = {}

        def _capture(_forcing_file, _dycore, **kw):
            seen.update(kw)
            return base

        # Each yearly file is stamped in its OWN calendar year, so the product
        # spans several years (transient) — exactly what must be allowed. Guard
        # the incidental non-yearly opens (e.g. the auto-ozone glob) whose path
        # need not carry a year on a clean CI install.
        def _open_by_year(path, **_kw):
            m = re.search(r"(\d{4})", str(path))
            if m is None:
                return xr.Dataset()
            return xr.Dataset(coords={"time": np.array(
                [f"{m.group(1)}-06-15"], dtype="datetime64[ns]")})

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p), \
                mock.patch("xarray.open_dataset", side_effect=_open_by_year), \
                mock.patch("jcm.dycore.pyses.forcing.build_forcing",
                           side_effect=_capture):
            build_forcing(cfg, coords, dycore=dycore)
        self.assertEqual(
            seen["emissions_file"],
            ["hf://bundles/t42/emis_2000.nc", "hf://bundles/t42/emis_2001.nc",
             "hf://bundles/t42/emis_2002.nc"])

    def test_oxidants_transient_yearly_files_concatenate(self):
        """Spectral oxidants: a transient multi-year product still concatenates.

        Family sweep of the improved classifier onto the SHARED
        ``_resolve_oxidant_paths`` (spectral + pySES). Oxidants are ONE product,
        so distinct-year yearly files span several years (``transient``) and must
        reach a single ``open_mfdataset`` — the per-product span classifier must
        not mistake the multi-year single product for a mix.
        """
        import re

        import xarray as xr
        from omegaconf import OmegaConf

        from jcm.runners import build_coords, build_forcing
        cfg = _compose([
            "physics=echam-jam", "grid=echam_t42_l8_sigma",
            "physics.jam_microphysics=placeholder", *_NULL_EMISSIONS,
        ])
        OmegaConf.set_struct(cfg, False)
        cfg.forcing.oxidants_file = ["/ox_2000.nc", "/ox_2001.nc"]
        cfg.forcing.oxidants_align = "by_date"
        coords = build_coords(cfg)
        seen = {}

        def _capture_mfdataset(paths, **_kw):
            seen["paths"] = list(paths)
            return xr.Dataset()

        def _open_by_year(path, **_kw):
            # This patches ``open_dataset`` GLOBALLY, so it also catches the
            # incidental opens the build makes on non-yearly files — notably the
            # ``ozone_file: auto`` glob over the packaged ``bc/*/ozone.nc``. That
            # path need not contain a 4-digit run (it does on this box only
            # because the worktree dir happens to; a clean CI install path does
            # not), so guard the no-match case with a time-less dataset that the
            # classifier / auto-ozone resolver simply ignore.
            m = re.search(r"(\d{4})", str(path))
            if m is None:
                return xr.Dataset()
            return xr.Dataset(coords={"time": np.array(
                [f"{m.group(1)}-06-15"], dtype="datetime64[ns]")})

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p), \
                mock.patch("xarray.open_mfdataset",
                           side_effect=_capture_mfdataset), \
                mock.patch("xarray.open_dataset", side_effect=_open_by_year), \
                mock.patch("jcm.forcing.read_oxidant_vmr",
                           return_value={"oh": object()}), \
                mock.patch("jcm.forcing.validate_oxidant_levels"):
            build_forcing(cfg, coords)
        self.assertEqual(seen["paths"], ["/ox_2000.nc", "/ox_2001.nc"])

    def test_product_time_axis_object_cftime(self):
        """A decoded-cftime (object dtype) axis is recognised as ``datetime``.

        The merge key normalises each object by ``str`` (real cftime objects
        stringify to a date) so two files decoded to distinct objects at the
        same instant compare equal.
        """
        import xarray as xr

        from jcm import runners

        class _CFTime:
            def __init__(self, month):
                self.month = month

            def __str__(self):
                return f"2000-{self.month:02d}-15"

        def _open(_path, **_kw):
            times = np.array([_CFTime(m) for m in range(1, 13)], dtype=object)
            return xr.Dataset(coords={"time": ("time", times)})

        with mock.patch("xarray.open_dataset", side_effect=_open):
            dtype, key, _label = runners._product_time_axis(["/clim_cf.nc"])
        self.assertEqual(dtype, "datetime")
        self.assertEqual(
            key, frozenset(f"2000-{m:02d}-15" for m in range(1, 13)))

    def test_product_time_axis_no_time_is_none(self):
        """A product whose file carries no ``time`` axis (a static field) has
        no axis to reconcile — ``_product_time_axis`` returns ``None``.
        """
        import xarray as xr

        from jcm import runners

        def _open(_path, **_kw):
            return xr.Dataset(coords={"lat": [0.0, 1.0]})

        with mock.patch("xarray.open_dataset", side_effect=_open):
            self.assertIsNone(runners._product_time_axis(["/static.nc"]))

    def test_pyses_emissions_one_year_transient_plus_offyear_climatology(self):
        """One-year ``{year}`` transient + climatology dated another year rejects.

        The degenerate case a ``(dtype, span)`` classifier missed (F1): a
        ``{year}`` product expanded over a SINGLE year and a CF-datetime
        climatology dated in a DIFFERENT year both look like "one-year datetime"
        to a span test, so it waved them through and by-coords NaN-unioned their
        disjoint years. The merge-property guard rejects them structurally —
        two products whose axes are not identical.
        """
        import xarray as xr

        from jcm.runners import build_forcing
        dycore, coords = self._pyses_dycore_and_coords()
        cfg = self._pyses_cfg(
            emissions_file=["hf://bundles/t42/bb_{year}.nc",
                            "hf://bundles/t42/anthro_clim.nc"],
            years=[2000])

        def _open_by_path(path, **_kw):
            s = str(path)
            if "anthro_clim" in s:
                # 12 monthly CF-datetime samples in year 1850 (another year).
                return xr.Dataset(coords={"time": np.array(
                    [f"1850-{m:02d}-15" for m in range(1, 13)],
                    dtype="datetime64[ns]")})
            if "bb_2000" in s:
                return xr.Dataset(coords={"time": np.array(
                    ["2000-06-15"], dtype="datetime64[ns]")})
            return xr.Dataset()

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p), \
                mock.patch("xarray.open_dataset", side_effect=_open_by_path):
            with self.assertRaisesRegex(ValueError, "incompatible time axes"):
                build_forcing(cfg, coords, dycore=dycore)

    def test_pyses_emissions_identical_axis_climatology_stack_merges(self):
        """A stack of climatologies on the SAME axis merges (shape a) (F1).

        Two distinct climatology products (disjoint sectors/species) sharing an
        IDENTICAL 12-month datetime axis union their variables cleanly, so the
        set flattens into one by-coords open and reaches the loader.
        """
        import xarray as xr

        from jcm.forcing import ForcingData
        from jcm.runners import build_forcing
        dycore, coords = self._pyses_dycore_and_coords()
        cfg = self._pyses_cfg(
            emissions_file=["hf://bundles/t42/bb_clim.nc",
                            "hf://bundles/t42/anthro_clim.nc"])
        base = ForcingData.zeros(nodal_shape=(1, 4))
        seen = {}

        def _capture(_forcing_file, _dycore, **kw):
            seen.update(kw)
            return base

        # Both products carry the identical 12-month year-2000 axis.
        def _open_same_axis(path, **_kw):
            if "clim" not in str(path):
                return xr.Dataset()
            return xr.Dataset(coords={"time": np.array(
                [f"2000-{m:02d}-15" for m in range(1, 13)],
                dtype="datetime64[ns]")})

        with mock.patch.object(forcing_assembly, "_resolve_data_path",
                               side_effect=lambda p: p), \
                mock.patch("xarray.open_dataset", side_effect=_open_same_axis), \
                mock.patch("jcm.dycore.pyses.forcing.build_forcing",
                           side_effect=_capture):
            build_forcing(cfg, coords, dycore=dycore)
        self.assertEqual(
            seen["emissions_file"],
            ["hf://bundles/t42/bb_clim.nc", "hf://bundles/t42/anthro_clim.nc"])

    def test_pyses_transient_ozone_rejected_clearly(self):
        """Transient ``{year}`` ozone is rejected with a clear message on pySES.

        Unlike oxidants/emissions, transient ozone is genuinely unsupported on
        the pySES backend (the column ozone climatology is a 12-month WRAP_YEAR
        field). A ``{year}`` pattern must raise the documented limitation up
        front, not reach ``xr.open_dataset`` as a literal-brace file-not-found.
        """
        from jcm.runners import build_forcing
        dycore, coords = self._pyses_dycore_and_coords()
        cfg = self._pyses_cfg(
            ozone_file="hf://bundles/t42_l8/ozone_{year}.nc", years=[2000])
        with self.assertRaisesRegex(
                ValueError, "transient ozone is not supported"):
            build_forcing(cfg, coords, dycore=dycore)

    def test_pyses_transient_surface_file_rejected_clearly(self):
        """A ``{year}`` surface ``forcing.file`` is rejected clearly on pySES.

        Matrix audit (round 8): the SPECTRAL path year-expands the surface
        ``file`` (that IS the transient input for forcing=amip/era5), so a user
        reasonably expects ``forcing=era5`` to work. On pySES the column reader
        opens a single 12-month climatology, so a ``{year}`` pattern must raise
        the documented limitation up front — mirroring the ozone guard — rather
        than reach ``_resolve_data_path`` as a confusing hf:// 404.
        """
        from jcm.runners import build_forcing
        dycore, coords = self._pyses_dycore_and_coords()
        cfg = self._pyses_cfg(
            file="hf://bundles/t63/forcing_era5/{year}.nc", years=[2000, 2001])
        with self.assertRaisesRegex(
                ValueError, "transient surface forcing is not supported"):
            build_forcing(cfg, coords, dycore=dycore)


class TestRunDateEndpoints(unittest.TestCase):
    """CLI endpoints follow the same real dates and duration contract."""

    def test_leap_year_endpoint(self):
        import jax_datetime as jdt
        from omegaconf import OmegaConf
        from jcm.runners import _configured_total_days

        cfg = OmegaConf.create({"run": {"total_time": None,
                                        "end_time": "2000-03-01"}})
        self.assertEqual(_configured_total_days(cfg, jdt.to_datetime("2000-02-01")), 29)

    def test_duration_and_endpoint_are_exclusive(self):
        import jax_datetime as jdt
        from omegaconf import OmegaConf
        from jcm.runners import _configured_total_days

        for total, end in [(10, "2000-03-01"), (None, None)]:
            cfg = OmegaConf.create({"run": {"total_time": total, "end_time": end}})
            with self.assertRaisesRegex(ValueError, "exactly one"):
                _configured_total_days(cfg, jdt.to_datetime("2000-01-01"))


    def test_config_rejects_subsecond_dates_before_chunking(self):
        import jax_datetime as jdt
        from omegaconf import OmegaConf
        from jcm.runners import _configured_total_days, _resolve_start_time

        cfg = OmegaConf.create({"run": {"total_time": None,
                                        "end_time": "2000-03-01T00:00:00.5",
                                        "start_time": "2000-01-01T00:00:00.5"}})
        with self.assertRaisesRegex(ValueError, "whole-second"):
            _resolve_start_time(cfg)
        with self.assertRaisesRegex(ValueError, "whole-second"):
            _configured_total_days(cfg, jdt.to_datetime("2000-01-01"))


    def test_supplied_model_clock_drives_era5_interfaces(self):
        import types
        import jax_datetime as jdt
        from omegaconf import OmegaConf
        from jcm import runners

        cfg = OmegaConf.create({
            "run": {"start_time": None, "total_time": 1, "end_time": None},
            "init": {"date": None}, "nudging": {"enabled": True}})
        model = types.SimpleNamespace(start_time=jdt.to_datetime("2010-02-03"),
                                      coords=object())
        forcing = mock.Mock()
        with mock.patch("jcm.data.era5.nudging_target") as target, \
                mock.patch("jcm.data.era5.initial_state") as initial, \
                mock.patch("jcm.runners.provenance.record_fact"):
            runners._maybe_attach_nudging_target(forcing, cfg, model)
            target.assert_called_once_with(model.coords, "2010-02-02", "2010-02-06",
                                           freq="6h", variables=("u", "v", "T"))
            runners._state_from_era5(model, cfg)
            self.assertEqual(initial.call_args.args[1], "2010-02-03T00:00:00")


# --------------------------------------------------------------------------
# Streaming calendar-month means from the chunked CLI (#901).

#: 2000-02-20 + 15 days: a partial leap February (10 days, through Feb 29),
#: the Mar 1 boundary, and a partial March (5 days).
_MONTHLY_START = "2000-02-20"
class _Preempted(Exception):
    """Stands in for the kill of a run between two chunks."""


def _run_killed_at_chunk(cfg, chunk):
    """Run ``cfg`` and kill it as it starts to integrate chunk ``chunk``.

    Chunks count from 1. Every chunk goes through ``Model.resume`` (the
    first one's ``Model.run`` bootstraps and then calls it), so the kill is
    in the ``chunk``-th call. The host work of the chunk before it is
    allowed to finish, as it is when the integration raises: every output
    of chunks ``1 .. chunk - 1`` is on disk, with the checkpoints the
    cadence gave them.
    """
    import jcm.model

    resume = jcm.model.Model.resume
    calls = [0]

    def killing_resume(self, *args, **kwargs):
        calls[0] += 1
        if calls[0] == chunk:
            raise _Preempted
        return resume(self, *args, **kwargs)

    with mock.patch.object(jcm.model.Model, "resume", killing_resume):
        try:
            run(cfg)
        except _Preempted:
            return
    raise AssertionError(f"the run ended before chunk {chunk}")


_MONTHLY_DAYS = 15


def _monthly_cfg(prefix, chunk, total=_MONTHLY_DAYS, extra=()):
    return _compose([
        "physics=held_suarez", "grid=held_suarez_t31_l8",
        "run.time_step=90", f"run.start_time={_MONTHLY_START}",
        f"run.total_time={total}", "run.save_interval=1",
        "run.output_averages=true", "run.monthly_means=true",
        f"run.chunk_days={chunk}", f"run.output_prefix={prefix}",
        # #1145/#1160: the suite's original 180-minute step is not noise,
        # it is NUMERICALLY UNSTABLE at Held-Suarez T31L8 -- a measured
        # 15-day run of exactly this configuration reaches T 189-441 K and
        # 520 m/s by day 15 (511 K on the CI CPU), which trips the
        # instantaneous chunk-boundary health check
        # (``jcm/diagnostics.py``'s ``T_max > 500`` absolute blow-up guard,
        # read post-#1150 on the boundary state rather than the interval
        # mean these tests also request via ``run.output_averages=true``).
        # 90 minutes keeps the same 15-day run at T 260-306 K / 8 m/s --
        # stable, so the health gate stays ON (no ``run.health.*=null``
        # overrides needed) at ~1.5x the wall time these *scheduling/
        # overlap* tests need, not the validated 12/30-minute production
        # step this suite was never trying to exercise.
        *extra])


def _monthly_files(prefix) -> dict:
    """``{YYYY-MM: Dataset}`` of a run's monthly files, provenance stripped."""
    out = {}
    for path in sorted(Path(prefix).parent.glob(
            f"{Path(prefix).name}_monthly_*.nc")):
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        ds.attrs = {}
        out[path.stem.rsplit("_", 1)[-1]] = ds
    return out


def _assert_same_months(test, got, want):
    test.assertEqual(sorted(got), sorted(want))
    for month in want:
        xr.testing.assert_identical(got[month], want[month])


@pytest.mark.slow
class TestMonthlyMeansStream(unittest.TestCase):
    """``run.monthly_means`` files are independent of chunking and restarts."""

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        # Reference: one uninterrupted chunk, daily files kept for the batch
        # comparison.
        cls.ref_prefix = str(cls.tmp / "ref")
        run(_monthly_cfg(cls.ref_prefix, chunk=_MONTHLY_DAYS))
        cls.ref = _monthly_files(cls.ref_prefix)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_reference_months_have_real_bounds_and_coverage(self):
        self.assertEqual(sorted(self.ref), ["2000-02", "2000-03"])
        feb, mar = self.ref["2000-02"], self.ref["2000-03"]
        np.testing.assert_array_equal(
            feb.time_bounds.values[0].astype("datetime64[s]"),
            np.array(["2000-02-20", "2000-03-01"], dtype="datetime64[s]"))
        np.testing.assert_array_equal(
            mar.time_bounds.values[0].astype("datetime64[s]"),
            np.array(["2000-03-01", "2000-03-06"], dtype="datetime64[s]"))
        self.assertAlmostEqual(float(feb.time_coverage_fraction.values[0]), 10 / 29)
        self.assertAlmostEqual(float(mar.time_coverage_fraction.values[0]), 5 / 31)

    def test_matches_batch_monthly_means_of_the_daily_output(self):
        from jcm.temporal_aggregation import monthly_means

        with xr.open_dataset(f"{self.ref_prefix}_day{_MONTHLY_DAYS}.nc") as d:
            batch = monthly_means(d.load())
        for i, month in enumerate(("2000-02", "2000-03")):
            for name in ("temperature", "u_wind", "specific_humidity"):
                # Streamed sums are sequential, the batch reduction pairwise:
                # equal to rounding, not bit for bit.
                np.testing.assert_allclose(
                    self.ref[month][name].values[0], batch[name].values[i],
                    rtol=1e-12, atol=0.0)

    def test_chunk_length_does_not_change_the_monthly_files(self):
        for chunk in (1, 7, 10, 43):
            with self.subTest(chunk_days=chunk):
                prefix = str(self.tmp / f"c{chunk}")
                run(_monthly_cfg(prefix, chunk))
                _assert_same_months(self, _monthly_files(prefix), self.ref)

    def test_save_chunks_false_writes_only_monthly_files(self):
        prefix = str(self.tmp / "monthly_only")
        run(_monthly_cfg(prefix, 7, extra=["run.save_chunks=false"]))
        self.assertEqual(list(self.tmp.glob("monthly_only_day*.nc")), [])
        _assert_same_months(self, _monthly_files(prefix), self.ref)

    def test_resume_seams_are_bit_identical(self):
        # Mid-February; the end of Feb 28 (before the leap day); exactly on
        # the Mar 1 month boundary.
        for seam in (5, 9, 10):
            with self.subTest(seam_days=seam):
                prefix = str(self.tmp / f"seam{seam}")
                ckpt = f"{prefix}.ckpt"
                extra = [f"run.checkpoint_path={ckpt}"]
                run(_monthly_cfg(prefix, 1, total=seam, extra=extra))
                self.assertTrue(Path(f"{ckpt}.monthly").exists())
                run(_monthly_cfg(prefix, 1, extra=extra))
                _assert_same_months(self, _monthly_files(prefix), self.ref)

    def test_spaced_checkpoints_do_not_change_the_monthly_files(self):
        """``run.checkpoint_every=4`` with 1-day chunks, killed and relaunched.

        Killed as day 12 starts: day 11 is past the Mar 1 boundary, so
        February's file is written, and the newest checkpoint is day 8. The
        relaunch restores the pending month as it stood at day 8,
        re-integrates days 9 to 11, closes February again and must leave
        every month as the reference has it. February's file is removed
        first, so the comparison holds only if the relaunch wrote it.
        """
        prefix = str(self.tmp / "spaced")
        ckpt = f"{prefix}.ckpt"
        extra = [f"run.checkpoint_path={ckpt}", "run.checkpoint_every=4"]
        _run_killed_at_chunk(_monthly_cfg(prefix, 1, extra=extra), 12)
        february = Path(f"{prefix}_monthly_2000-02.nc")
        self.assertTrue(february.exists())
        february.unlink()
        # The state a real kill leaves: the pending month at the day-8
        # checkpoint, the one before it at day 4.
        from jcm.temporal_aggregation import MonthlyMeanAccumulator

        def clock(path):
            return MonthlyMeanAccumulator.load(path)[1]["clock"]

        self.assertEqual(clock(f"{ckpt}.monthly"), "2000-02-28T00:00:00")
        self.assertEqual(clock(f"{ckpt}.monthly.prev"), "2000-02-24T00:00:00")

        reports = run(_monthly_cfg(prefix, 1, extra=extra))
        self.assertEqual(reports[0]["elapsed_days"], 9.0)
        _assert_same_months(self, _monthly_files(prefix), self.ref)

    def test_kill_between_state_and_checkpoint_resumes_from_prev(self):
        """A kill after ``.monthly`` but before the checkpoint is written.

        The checkpoint is then one chunk older than ``.monthly``; the resume
        must pair it with ``.monthly.prev`` — neither dropping nor
        double-counting the chunk in between.
        """
        import shutil

        prefix = str(self.tmp / "killed")
        ckpt = f"{prefix}.ckpt"
        extra = [f"run.checkpoint_path={ckpt}"]
        run(_monthly_cfg(prefix, 5, total=10, extra=extra))
        shutil.copyfile(f"{ckpt}.prev", ckpt)      # day-5 checkpoint
        run(_monthly_cfg(prefix, 5, extra=extra))
        _assert_same_months(self, _monthly_files(prefix), self.ref)

    def test_a_lost_live_checkpoint_resumes_from_prev_and_monthly_prev(self):
        """The live file is gone after the monthly state was committed.

        ``.monthly`` (day 10) has moved on, so ``.prev`` (day 5) pairs with
        ``.monthly.prev``. The run must say it resumed from ``.prev``: a fresh
        start would also reproduce the reference months.
        """
        prefix = str(self.tmp / "lost_live")
        ckpt = f"{prefix}.ckpt"
        extra = [f"run.checkpoint_path={ckpt}"]
        run(_monthly_cfg(prefix, 5, total=10, extra=extra))
        Path(ckpt).unlink()
        with self.assertLogs("jcm.runners", "WARNING") as logs:
            run(_monthly_cfg(prefix, 5, extra=extra))
        self.assertTrue(any(f"resuming from {ckpt}.prev" in line
                            for line in logs.output), logs.output)
        _assert_same_months(self, _monthly_files(prefix), self.ref)

    def test_a_save_killed_between_its_renames_resumes_from_prev_and_monthly(self):
        """Kill after ``live -> .prev`` but before ``.tmp -> live``.

        The monthly state is promoted only after the checkpoint is committed,
        so ``.monthly`` still describes ``.prev`` (day 5) while the day-10
        state sits staged as ``.monthly.new``.
        """
        from jcm import checkpoint as ck

        prefix = str(self.tmp / "between_renames")
        ckpt = f"{prefix}.ckpt"
        extra = [f"run.checkpoint_path={ckpt}"]
        real_replace, saves = os.replace, []

        def killed_at_the_day10_commit(src, dst):
            if str(src) == f"{ckpt}.tmp":
                saves.append(src)
                if len(saves) == 2:
                    raise RuntimeError("killed")
            return real_replace(src, dst)

        with mock.patch.object(ck.os, "replace", killed_at_the_day10_commit):
            with self.assertRaisesRegex(RuntimeError, "killed"):
                run(_monthly_cfg(prefix, 5, extra=extra))
        self.assertFalse(Path(ckpt).exists())
        self.assertTrue(Path(f"{ckpt}.prev").exists())
        self.assertTrue(Path(f"{ckpt}.monthly.new").exists())
        self.assertFalse(Path(f"{ckpt}.monthly.prev").exists())

        with self.assertLogs("jcm.runners", "WARNING") as logs:
            run(_monthly_cfg(prefix, 5, extra=extra))
        self.assertTrue(any(f"resuming from {ckpt}.prev" in line
                            for line in logs.output), logs.output)
        _assert_same_months(self, _monthly_files(prefix), self.ref)

    def test_repeated_kills_after_the_state_write_still_resume(self):
        """Kill after staging the monthly state, before the checkpoint — twice.

        The state matching the committed checkpoint must survive every
        retry, so the third attempt still resumes and finishes bit-identically.
        """
        from jcm import runners as r

        prefix = str(self.tmp / "twice")
        ckpt = f"{prefix}.ckpt"
        extra = [f"run.checkpoint_path={ckpt}"]
        real = r._save_monthly_stream
        mar1 = np.datetime64("2000-03-01", "s")

        def killed_at_mar1(accumulator, path, run_state):
            real(accumulator, path, run_state)
            if r._state_clock64(run_state) == mar1:
                raise RuntimeError("killed")

        with mock.patch.object(r, "_save_monthly_stream", killed_at_mar1):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "killed"):
                    run(_monthly_cfg(prefix, 5, extra=extra))
        run(_monthly_cfg(prefix, 5, extra=extra))
        _assert_same_months(self, _monthly_files(prefix), self.ref)

    def test_kill_before_promotion_then_after_the_next_state_write(self):
        """Kill after the checkpoint but before ``.new`` is promoted, then
        kill the retry right after it stages the next chunk's state.

        The retry must restore ``.new`` and complete its promotion, or the
        next staging overwrites the only state matching the checkpoint.
        """
        from jcm import runners as r

        prefix = str(self.tmp / "promote")
        ckpt = f"{prefix}.ckpt"
        extra = [f"run.checkpoint_path={ckpt}"]
        real_commit, real_save = r._commit_monthly_stream, r._save_monthly_stream
        calls = []

        def commit_killed_at_day10(path):
            calls.append(path)
            if len(calls) == 2:
                raise RuntimeError("killed")
            real_commit(path)

        def save_killed_at_mar6(accumulator, path, run_state):
            real_save(accumulator, path, run_state)
            if r._state_clock64(run_state) == np.datetime64("2000-03-06", "s"):
                raise RuntimeError("killed")

        with mock.patch.object(r, "_commit_monthly_stream",
                               commit_killed_at_day10):
            with self.assertRaisesRegex(RuntimeError, "killed"):
                run(_monthly_cfg(prefix, 5, extra=extra))
        with mock.patch.object(r, "_save_monthly_stream", save_killed_at_mar6):
            with self.assertRaisesRegex(RuntimeError, "killed"):
                run(_monthly_cfg(prefix, 5, extra=extra))
        run(_monthly_cfg(prefix, 5, extra=extra))
        _assert_same_months(self, _monthly_files(prefix), self.ref)

    def test_restart_at_the_final_checkpoint(self):
        """A restart with nothing left to integrate still owns the final month.

        The final checkpoint is saved before the final flush, so its restored
        stream holds the final month. If that month's file was written, the
        restart leaves it and its sidecar byte-for-byte alone; if the previous
        attempt died before writing it, the restart writes it — with the
        run's parameter provenance, although no chunk ran to trace them.
        """
        import hashlib

        from jcm import provenance

        prefix = str(self.tmp / "final")
        ckpt = f"{prefix}.ckpt"
        extra = [f"run.checkpoint_path={ckpt}"]
        run(_monthly_cfg(prefix, 5, extra=extra))
        march = Path(f"{prefix}_monthly_2000-03.nc")
        sidecar = Path(f"{march}.provenance.json")

        def digests():  # hashes: a failing bytes compare would diff 2 MB
            return tuple(hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (march, sidecar))

        before = digests()
        with xr.open_dataset(march) as ds:
            params_before = provenance.read_params(ds.attrs)
            hash_before = ds.attrs["jcm_prov_run_hash"]
        self.assertTrue(params_before)

        run(_monthly_cfg(prefix, 5, extra=extra))
        self.assertEqual(digests(), before)

        # Month file written but the sidecar not (kill between the two), then
        # neither: both are (re)written with the run's params provenance.
        for missing in ((sidecar,), (march, sidecar)):
            for path in missing:
                path.unlink()
            run(_monthly_cfg(prefix, 5, extra=extra))
            self.assertTrue(sidecar.exists())
            _assert_same_months(self, _monthly_files(prefix), self.ref)
            with xr.open_dataset(march) as ds:
                self.assertEqual(provenance.read_params(ds.attrs),
                                 params_before)
                self.assertEqual(ds.attrs["jcm_prov_run_hash"], hash_before)


def _schedule_cfg(prefix, start, save_days, total_days, chunk_days, extra=()):
    """Build a ``_monthly_cfg``-style config with its own ``start``/``save``/``total``.

    ``save_days``/``total_days``/``chunk_days`` are plain numbers of days
    (``run.chunk_days`` -- unlike ``run.save_interval``/``run.total_time`` --
    only ever accepts a number, not a unit string), each a whole number in
    every caller here even though ``start`` itself may carry a sub-day
    offset (the noon-start case).
    """
    return _compose([
        "physics=held_suarez", "grid=held_suarez_t31_l8",
        "run.time_step=90", f"run.start_time={start}",
        f"run.total_time={total_days}", f"run.save_interval={save_days}",
        "run.output_averages=true", "run.monthly_means=true",
        f"run.chunk_days={chunk_days}", f"run.output_prefix={prefix}",
        # Same 90-minute step as ``_monthly_cfg``, for the same reason: a
        # 180-minute step is numerically unstable at Held-Suarez T31L8 (the
        # 45-day noon-start run below reached 525 K on the CI CPU and
        # tripped ``jcm/diagnostics.py``'s absolute ``T_max > 500`` blow-up
        # guard, which no ``run.health.*`` override can disable). The
        # longest run here (91 days) stays at T 200-307 K and winds under
        # 115 m/s at 90 minutes, inside the default health ceilings, so the
        # gate stays ON. These are scheduling tests; the step only has to
        # be stable, not the validated production step.
        *extra])


@pytest.mark.slow
class TestMonthlySchedule903(unittest.TestCase):
    """#903 acceptance criteria: no manual segmentation, through the runner.

    Each run below is one ``run_chunked`` call with ``run.monthly_means`` and
    a ``start_time``/``save_interval`` that, before #903, would either be
    refused outright (the 5-day case) or silently describe noon-to-noon
    "days" instead of real calendar ones (the noon-start case). The
    acceptance criterion is the resulting ``time_bounds``/
    ``time_coverage_fraction`` matching the hand-computed, duration-weighted
    partial-month coverage -- the underlying duration weighting itself is
    ``TestMonthlyMeansStream.test_matches_batch_monthly_means_of_the_daily_
    output``'s concern, not this one.
    """

    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_noon_start_with_1day_means_gets_one_leading_edge(self):
        # Jan 1 2000 12:00 -> Feb 15 2000 12:00 (45 days): a 12h leading
        # edge realigns to midnight, 1-day saves tile Jan and (leap) Feb
        # exactly (no interior edge needed), and the run's own end needs a
        # trailing 12h edge -- all three sub-runs through one
        # ``run.monthly_means=true`` call, no manual segmentation.
        prefix = str(self.tmp / "noon")
        run(_schedule_cfg(prefix, "2000-01-01T12:00:00", save_days=1,
                          total_days=45, chunk_days=45))
        months = _monthly_files(prefix)
        self.assertEqual(sorted(months), ["2000-01", "2000-02"])
        jan, feb = months["2000-01"], months["2000-02"]
        np.testing.assert_array_equal(
            jan.time_bounds.values[0].astype("datetime64[s]"),
            np.array(["2000-01-01T12:00:00", "2000-02-01T00:00:00"],
                     dtype="datetime64[s]"))
        np.testing.assert_array_equal(
            feb.time_bounds.values[0].astype("datetime64[s]"),
            np.array(["2000-02-01T00:00:00", "2000-02-15T12:00:00"],
                     dtype="datetime64[s]"))
        self.assertAlmostEqual(
            float(jan.time_coverage_fraction.values[0]), 30.5 / 31)
        self.assertAlmostEqual(
            float(feb.time_coverage_fraction.values[0]), 14.5 / 29)

    def test_5day_means_split_at_every_month_start_over_a_quarter(self):
        # 2000-01-01 -> 2000-04-01 (one calendar quarter, midnight start):
        # 5-day saves tile none of Jan (31), leap Feb (29) or Mar (31), so
        # each month gets a shorter stub landing exactly on the next
        # month's first instant -- #903's "split any save interval at a
        # month start" -- rather than the pre-#903 refusal.
        prefix = str(self.tmp / "pentad")
        run(_schedule_cfg(prefix, "2000-01-01", save_days=5,
                          total_days=91, chunk_days=90))
        months = _monthly_files(prefix)
        self.assertEqual(sorted(months), ["2000-01", "2000-02", "2000-03"])
        for label, (want_start, want_end) in (
            ("2000-01", ("2000-01-01", "2000-02-01")),
            ("2000-02", ("2000-02-01", "2000-03-01")),
            ("2000-03", ("2000-03-01", "2000-04-01")),
        ):
            with self.subTest(month=label):
                ds = months[label]
                np.testing.assert_array_equal(
                    ds.time_bounds.values[0].astype("datetime64[s]"),
                    np.array([want_start, want_end], dtype="datetime64[s]"))
                self.assertAlmostEqual(
                    float(ds.time_coverage_fraction.values[0]), 1.0)

    def test_5day_means_from_december_31_no_longer_rejected(self):
        # The gotcha a T63 ``run=longrun`` resume hits landing on a month's
        # last day: a 5-day save_interval beginning 2000-12-31. Both
        # resulting intervals are one-day edges; neither crosses its month.
        prefix = str(self.tmp / "dec31")
        run(_schedule_cfg(prefix, "2000-12-31", save_days=5,
                          total_days=10, chunk_days=10))
        months = _monthly_files(prefix)
        self.assertEqual(sorted(months), ["2000-12", "2001-01"])
        dec, jan = months["2000-12"], months["2001-01"]
        np.testing.assert_array_equal(
            dec.time_bounds.values[0].astype("datetime64[s]"),
            np.array(["2000-12-31", "2001-01-01"], dtype="datetime64[s]"))
        np.testing.assert_array_equal(
            jan.time_bounds.values[0].astype("datetime64[s]"),
            np.array(["2001-01-01", "2001-01-10"], dtype="datetime64[s]"))
        self.assertAlmostEqual(float(dec.time_coverage_fraction.values[0]), 1 / 31)
        self.assertAlmostEqual(float(jan.time_coverage_fraction.values[0]), 9 / 31)

    def test_resuming_with_a_different_total_time_is_refused_not_misaligned(self):
        # Codex review finding on #903: a checkpoint written by a run whose
        # total_time ended mid-save-interval (a trailing edge, here 2.5
        # days with 1-day saves) is NOT safe to resume with a DIFFERENT
        # total_time (here extended to 5 days): the new schedule has no
        # edge at 2.5 days at all (5 days tiles 1-day saves exactly), so
        # the restored clock lands off that schedule's save-interval grid.
        # This must be refused clearly, not attempted.
        from jcm.runners import run_chunked

        prefix = str(self.tmp / "resume_mismatch")
        ckpt = f"{prefix}.ckpt"
        run(_schedule_cfg(prefix, "2000-01-01", save_days=1, total_days=2.5,
                          chunk_days=1, extra=[f"run.checkpoint_path={ckpt}"]))
        extended = _schedule_cfg(prefix, "2000-01-01", save_days=1,
                                 total_days=5, chunk_days=1,
                                 extra=[f"run.checkpoint_path={ckpt}"])
        with self.assertRaisesRegex(ValueError, "does not land on the "
                                    "monthly schedule"):
            run_chunked(extended, chunk_days=1, output_prefix=prefix)

    def test_bootstrap_exemption_is_off_for_the_body_after_resuming_an_edge(self):
        # Codex review finding: a monthly schedule's leading edge (here a
        # noon start's 12h realignment to midnight) can be shorter than
        # run.chunk_days (10 days); resuming right after the edge's own
        # checkpoint must NOT grant check_health's one-legitimate-fallback
        # bootstrap exemption to the next (body) interval --
        # elapsed_seconds // chunk_seconds is still 0 there too, which
        # job.chunk_idx alone used to read as "still chunk zero".
        from unittest import mock

        from jcm import diagnostics

        prefix = str(self.tmp / "edge_resume")
        ckpt = f"{prefix}.ckpt"
        run(_schedule_cfg(prefix, "2000-01-01T12:00:00", save_days=1,
                          total_days=0.5, chunk_days=10,
                          extra=[f"run.checkpoint_path={ckpt}"]))
        self.assertTrue(Path(ckpt).exists())

        extended = _schedule_cfg(prefix, "2000-01-01T12:00:00", save_days=1,
                                 total_days=3, chunk_days=10,
                                 extra=[f"run.checkpoint_path={ckpt}"])
        with mock.patch("jcm.diagnostics.check_health",
                        wraps=diagnostics.check_health) as spy:
            run(extended)
        self.assertGreaterEqual(len(spy.call_args_list), 1)
        self.assertFalse(
            spy.call_args_list[0].kwargs["is_bootstrap_chunk"],
            "the body interval right after the edge's checkpoint must not "
            "be exempted as the run's bootstrap interval")


def test_long_run_trailing_edge_day_filename_does_not_collide():
    # Codex review finding: a #903 trailing edge can be a tiny fraction of
    # a day past a chunk boundary that is itself >= 1000 days -- plain
    # ``:g`` (6 significant digits) formats both to the same "_dayN.nc",
    # so the edge's file (and sidecar) would silently overwrite the chunk
    # before it. Reproduces Codex's own example directly against
    # schedule_monthly_segments/_next_monthly_call (no need to actually
    # integrate 1000+ days) and checks the *formatted* filenames, not just
    # the underlying elapsed-seconds values (which were always distinct).
    from jcm.runners import _next_monthly_call
    from jcm.temporal_aggregation import schedule_monthly_segments

    chunk_seconds = 1000 * 86400
    total_seconds = chunk_seconds + 180
    schedule = schedule_monthly_segments(
        "2000-01-01", save_seconds=86400, total_seconds=total_seconds,
        dt_seconds=180)

    names = []
    elapsed = 0
    while elapsed < total_seconds:
        duration, _ = _next_monthly_call(
            schedule, elapsed, chunk_seconds, total_seconds, 86400)
        elapsed += duration
        names.append(f"_day{elapsed / 86400:.12g}.nc")
    assert names == ["_day1000.nc", "_day1000.00208333.nc"]
    assert len(names) == len(set(names))


class TestMonthlyMeansConfig(unittest.TestCase):
    """Refusals happen before integrating; calendar lengths resolve exactly."""

    def _run_chunked(self, cfg, chunk_days=5, start=_MONTHLY_START,
                     dt_seconds=180 * 60):
        import jax_datetime as jdt

        from jcm.runners import run_chunked

        # ``dt_si.m`` is the model timestep in seconds (180 min is every
        # ``_monthly_cfg``'s ``run.time_step`` unless overridden); #903's
        # schedule needs it to confirm each edge interval is reachable. The
        # checks that raise before touching it (output_averages, chunk/save
        # ratio) are exercised without it ever being read.
        model = types.SimpleNamespace(
            start_time=jdt.to_datetime(start),
            run_state=types.SimpleNamespace(
                time=jdt.to_datetime(start)),
            dt_si=types.SimpleNamespace(m=dt_seconds),
            run=mock.Mock(side_effect=AssertionError("integrated")),
            resume=mock.Mock(side_effect=AssertionError("integrated")))
        return run_chunked(cfg, chunk_days=chunk_days, output_prefix="unused",
                           model=model, forcing=object())

    def test_interval_crossing_a_month_is_auto_split_not_refused(self):
        # 3-day saves from Feb 20 used to be refused outright ([Feb 29,
        # Mar 3) crosses Mar 1); #903 schedules a split there instead, so
        # run_chunked gets as far as attempting to integrate -- this stand-in
        # model's run/resume always raise, which is how we see validation
        # did NOT reject it first (`schedule_monthly_segments` is checked
        # directly, without a model, in `temporal_aggregation_test.py`).
        cfg = _monthly_cfg("unused", 3, extra=["run.save_interval=3"])
        with self.assertRaisesRegex(AssertionError, "integrated"):
            self._run_chunked(cfg, chunk_days=3)

    def test_unreachable_month_edge_is_refused_before_integrating(self):
        # 14h saves from Feb 20 reach Mar 1 with a 2h (7200 s) remainder;
        # against a 7-minute (420 s) model step that remainder is off-grid
        # -- #903's "rejected up front" acceptance criterion. ``total_time``
        # is chosen as the smallest whole number of 420 s steps past the
        # Mar 1 boundary, so the schedule reaches (and rejects) that
        # interval rather than stopping short of it.
        cfg = _monthly_cfg("unused", 1, extra=[
            "run.save_interval=14 hours", "run.total_time=864780 seconds"])
        with self.assertRaisesRegex(ValueError,
                                    "not reachable in whole model steps"):
            self._run_chunked(cfg, chunk_days="50400 seconds", dt_seconds=420)

    def test_snapshot_interval_must_divide_every_edge_before_integrating(self):
        # 3-day saves from Feb 20 create a 1-day (86400 s) edge at Mar 1
        # (the same schedule as the auto-split test above); a 7h snapshot
        # cadence divides the regular 3-day save interval's inner steps but
        # not that shorter edge -- Codex review finding, #903/#258 review.
        cfg = _monthly_cfg("unused", 3, extra=[
            "run.save_interval=3", "run.snapshot_interval=7 hours",
            "run.snapshot_variables=[aerocom_clt]"])
        with self.assertRaisesRegex(ValueError, "run.snapshot_interval"):
            self._run_chunked(cfg, chunk_days=3)

    def test_monthly_means_need_interval_means(self):
        cfg = _monthly_cfg("unused", 5, extra=["run.output_averages=false"])
        with self.assertRaisesRegex(ValueError, "output_averages"):
            self._run_chunked(cfg)

    def test_chunks_must_continue_the_interval_grid(self):
        cfg = _monthly_cfg("unused", 5, extra=["run.save_interval=2"])
        with self.assertRaisesRegex(ValueError, "whole multiples"):
            self._run_chunked(cfg)

    def test_resume_without_monthly_state_is_refused(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            prefix = f"{tmp}/r"
            ckpt = f"{prefix}.ckpt"
            first = _monthly_cfg(prefix, 1, total=1, extra=[
                f"run.checkpoint_path={ckpt}", "run.monthly_means=false"])
            run(first)
            with self.assertRaisesRegex(ValueError, "cannot resume"):
                run(_monthly_cfg(prefix, 1, total=2,
                                 extra=[f"run.checkpoint_path={ckpt}"]))

    def test_no_output_at_all_is_refused_before_integrating(self):
        cfg = _monthly_cfg("unused", 5, extra=["run.monthly_means=false",
                                               "run.save_chunks=false"])
        with self.assertRaisesRegex(ValueError, "no output"):
            self._run_chunked(cfg)

    def test_monthly_means_need_the_chunked_loop(self):
        with self.assertRaisesRegex(ValueError, "chunk_days > 0"):
            run(_monthly_cfg("unused", 0))

    def test_calendar_total_time_resolves_against_the_start(self):
        import jax_datetime as jdt

        from jcm.runners import _configured_total_seconds

        cfg = _compose(["run.total_time=1 month",
                        f"run.start_time={_MONTHLY_START}"])
        self.assertEqual(_configured_total_seconds(
            cfg, jdt.to_datetime(_MONTHLY_START)), 29 * 86400)
        year = _compose(["run.total_time=12 months"])
        self.assertEqual(_configured_total_seconds(
            year, jdt.to_datetime("2000-01-01")), 366 * 86400)
        self.assertEqual(_configured_total_seconds(
            year, jdt.to_datetime("2001-01-01")), 365 * 86400)

    def test_longrun_is_a_calendar_year_of_monthly_means(self):
        cfg = _compose(["run=longrun"])
        self.assertEqual(str(cfg.run.total_time), "12 months")
        self.assertTrue(cfg.run.monthly_means)
        self.assertFalse(cfg.run.save_chunks)
        self.assertEqual(float(cfg.run.save_interval), 1.0)


class TestMonthlyInput(unittest.TestCase):
    """``_monthly_input`` hands the accumulator NumPy interval means.

    A chunk Dataset whose variables are still device arrays is the case the
    function converts: every kept variable must come back as NumPy, fetched
    together, without the Dataset being rebuilt once per variable (that is
    quadratic in the variable count, and a full aerosol output has ~1,500).
    """

    @staticmethod
    def _chunk():
        import jax.numpy as jnp

        day = np.timedelta64(1, "D")
        start = np.datetime64("2000-01-01", "ms")
        bounds = np.stack([start + np.arange(2) * day,
                           start + np.arange(1, 3) * day], axis=1)
        ds = xr.Dataset(
            {
                "mean_field": (
                    ("time", "lat"),
                    jnp.arange(6, dtype=jnp.float32).reshape(2, 3),
                    {"cell_methods": "time: mean", "units": "K"}),
                "area_mean": (
                    ("time",), jnp.asarray([1.5, 2.5], dtype=jnp.float32),
                    {"cell_methods": "area: mean time: mean"}),
                "instantaneous": (
                    ("time", "lat"), jnp.zeros((2, 3), dtype=jnp.float32),
                    {"cell_methods": "time: point"}),
                "static": (("lat",), jnp.asarray([10.0, 20.0, 30.0],
                                                 dtype=jnp.float32)),
                "time_bounds": (("time", "bounds"), bounds),
            },
            coords={
                "time": bounds[:, 0] + day // 2,
                "lat": [-45.0, 0.0, 45.0],
                "cell_area": (("lat",), jnp.asarray([1.0, 2.0, 1.0],
                                                    dtype=jnp.float32)),
            },
            attrs={"wall_seconds": "12.0"},
        )
        ds["time"].attrs["bounds"] = "time_bounds"
        ds["mean_field"].encoding["dtype"] = "float32"
        return ds

    def test_interval_means_come_back_as_numpy_and_the_chunk_is_untouched(self):
        from jcm.runners import _monthly_input

        ds = self._chunk()
        out = _monthly_input(ds)

        self.assertEqual(
            list(out.data_vars),
            ["mean_field", "area_mean", "static", "time_bounds"])
        self.assertEqual(out.attrs, {})
        self.assertEqual(
            [name for name, var in out.variables.items()
             if not isinstance(var.data, np.ndarray)], [])
        for name in ("mean_field", "area_mean", "static", "cell_area"):
            np.testing.assert_array_equal(
                out[name].values, np.asarray(ds[name].data), err_msg=name)
            self.assertEqual(out[name].dtype, np.float32, name)
        self.assertEqual(out["mean_field"].attrs,
                         {"cell_methods": "time: mean", "units": "K"})
        self.assertEqual(out["mean_field"].encoding, {"dtype": "float32"})
        # What the accumulator needs NumPy for: a real float64 widening.
        self.assertEqual(out["mean_field"].astype("float64").dtype, np.float64)

        # The chunk Dataset itself still holds its device arrays and attrs:
        # it goes on to the health check and the chunk file.
        self.assertIsInstance(ds["mean_field"].data, jax.Array)
        self.assertIsInstance(ds["cell_area"].data, jax.Array)
        self.assertEqual(ds.attrs, {"wall_seconds": "12.0"})

    def test_device_arrays_are_fetched_together_without_rebuilding_the_dataset(self):
        from jcm.runners import _monthly_input

        ds = self._chunk()
        fetches = []
        device_get = jax.device_get

        def recording_device_get(tree):
            fetches.append(tree)
            return device_get(tree)

        def per_variable_assignment(self, key, value):
            raise AssertionError(
                f"_monthly_input assigned {key!r} through the Dataset; that "
                "re-merges every variable on each assignment")

        with mock.patch.object(jax, "device_get", recording_device_get), \
                mock.patch.object(xr.Dataset, "__setitem__",
                                  per_variable_assignment):
            out = _monthly_input(ds)

        # mean_field, area_mean, static and the cell_area coordinate.
        self.assertEqual([len(tree) for tree in fetches], [4])
        self.assertEqual(out["area_mean"].values.tolist(), [1.5, 2.5])

    def test_a_numpy_chunk_passes_through_with_its_buffers_shared(self):
        """The chunk loop's own Dataset (fetched first): nothing to convert."""
        from jcm.runners import _monthly_input

        ds = self._chunk()
        for name, var in ds.variables.items():
            if name not in ds.indexes:
                var.data = np.asarray(var.data)
        out = _monthly_input(ds)

        self.assertEqual(
            list(out.data_vars),
            ["mean_field", "area_mean", "static", "time_bounds"])
        self.assertTrue(np.shares_memory(out["mean_field"].values,
                                         ds["mean_field"].values))


class TestChunkedProgressBar(unittest.TestCase):
    """Opt-in progress bar through the chunked CLI runner (#320).

    ``_tqdm`` is forced ``None`` so the fallback printer's deterministic
    ``"desc: n/total"`` lines (rather than tqdm's redrawn terminal output,
    which this test cannot assert on) are what gets counted.
    """

    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _run_captured(self, progress_bar: bool) -> str:
        import contextlib
        import io
        from unittest import mock
        from jcm import progress

        prefix = str(self.tmp / "progress")
        cfg = _compose([
            "physics=held_suarez", "grid=held_suarez_t31_l8",
            "run.time_step=180", "run.total_time=2", "run.save_interval=1",
            "run.chunk_days=1", f"run.output_prefix={prefix}",
            f"run.progress_bar={progress_bar}",
        ])
        captured = io.StringIO()
        with mock.patch.object(progress, "_tqdm", None), \
                contextlib.redirect_stderr(captured):
            run(cfg)
        return captured.getvalue()

    def test_progress_bar_false_prints_nothing(self):
        self.assertEqual(self._run_captured(False), "")

    def test_progress_bar_true_ticks_once_per_chunk(self):
        output = self._run_captured(True)
        # One tick per chunk (2 chunks of 1 day each), host-only -- #320's
        # redesign removed in-jit per-saved-interval reporting entirely
        # (three Codex rounds each found the mechanism broken a different
        # way; see jcm/progress.py's module docstring), so run_chunked's
        # own per-chunk model.run/resume calls always pass progress=False
        # (a nested "0/1 -> 1/1" bar from them would be pure noise on top
        # of this one, not a finer-grained report).
        self.assertIn("jcm chunks: 1/2", output)
        self.assertIn("jcm chunks: 2/2", output)
        self.assertNotIn("jcm:", output)


@pytest.mark.slow
class TestChunkHostWorkOverlap(unittest.TestCase):
    """A chunk's host work runs on the I/O thread beside the next chunk.

    Output identity under the overlap is what ``TestMonthlyMeansStream``
    checks (one 15-day chunk, with nothing to overlap, against overlapped
    5-day chunks and killed/resumed runs); these pin the ordering itself.
    """

    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_host_work_runs_while_the_next_chunk_integrates(self):
        import threading
        import time

        from jcm import diagnostics
        from jcm.model import Model

        events, lock = [], threading.Lock()
        real_health, real_resume = diagnostics.check_health, Model.resume

        on_device = []

        def slow_health(ds, chunk_idx, days, **kwargs):
            with lock:
                events.append(("health", chunk_idx,
                               threading.current_thread().name))
                on_device.extend(
                    name for name, var in ds.variables.items()
                    if not isinstance(var.data, np.ndarray))
            # Long enough that the next chunk's integration is certainly
            # dispatched first if the work is overlapped.
            time.sleep(3.0)
            with lock:
                events.append(("health done", chunk_idx))
            return real_health(ds, chunk_idx, days, **kwargs)

        def resume(model, *args, **kwargs):
            with lock:
                events.append(("integrate",))
            return real_resume(model, *args, **kwargs)

        prefix = str(self.tmp / "overlap")
        with mock.patch.object(diagnostics, "check_health", slow_health), \
                mock.patch.object(Model, "resume", resume):
            run(_monthly_cfg(prefix, 5, extra=[
                f"run.checkpoint_path={prefix}.ckpt"]))

        health = [e for e in events if e[0] == "health"]
        self.assertEqual([e[1] for e in health], [0, 1, 2])
        self.assertTrue(all(e[2].startswith("jcm-chunk-io") for e in health),
                        health)
        integrations = [i for i, e in enumerate(events) if e == ("integrate",)]
        self.assertEqual(len(integrations), 3)
        # The chunk was fetched to the host before its Dataset was built, so
        # nothing the I/O thread reads has to wait for the device.
        self.assertEqual(on_device, [])
        self.assertLess(integrations[1], events.index(("health done", 0)))
        self.assertLess(integrations[2], events.index(("health done", 1)))
        self.assertEqual(sorted(_monthly_files(prefix)), ["2000-02", "2000-03"])

    def test_an_unhealthy_chunk_stops_the_run_and_nothing_after_it_is_written(self):
        """The chunk integrated while the bad one was checked is discarded.

        Chunk 1 (to Mar 1) is unhealthy: its netCDF is written (as it always
        was, for the post-mortem) but the checkpoint stays at chunk 0, and
        chunk 2, already integrated by the time the verdict arrives, leaves
        no file — so no March sample closes February either.
        """
        from jcm import diagnostics
        from jcm.checkpoint import load_checkpoint
        from jcm.runners import build_model

        real_health = diagnostics.check_health

        def bad_chunk_one(ds, chunk_idx, days, **kwargs):
            ok, report = real_health(ds, chunk_idx, days, **kwargs)
            if chunk_idx == 1:
                report = dict(report, reasons=["injected"])
                ok = False
            return ok, report

        prefix = str(self.tmp / "bail")
        ckpt = f"{prefix}.ckpt"
        cfg = _monthly_cfg(prefix, 5, extra=[f"run.checkpoint_path={ckpt}",
                                             "run.save_chunks=true"])
        with mock.patch.object(diagnostics, "check_health", bad_chunk_one):
            reports = run(cfg)

        self.assertEqual(len(reports), 2)
        self.assertTrue(Path(f"{prefix}_day5.nc").exists())
        self.assertTrue(Path(f"{prefix}_day10.nc").exists())
        self.assertFalse(Path(f"{prefix}_day15.nc").exists())
        self.assertEqual(_monthly_files(prefix), {})

        model = build_model(cfg)
        model.bootstrap_state()
        self.assertEqual(load_checkpoint(model, ckpt), 5.0)


class ResumeMirrorRevisionTest(unittest.TestCase):
    """A resume must not silently switch the run's mirror inputs."""

    def _check(self, recorded, current, allow=False):
        from jcm.data import remote
        from jcm.runners import _check_resume_mirror_revision
        env = {remote.REVISION_ENV: current}
        if allow:
            env["JCM_ALLOW_MIRROR_REVISION_CHANGE"] = "1"
        remote._FROZEN = None                        # each call: a process
        with mock.patch.dict(os.environ, env):
            _check_resume_mirror_revision("/x/ckpt", recorded)

    def test_same_commit_or_unrecorded_resumes(self):
        self._check("a" * 40, "a" * 40)
        self._check(None, "b" * 40)

    def test_different_commit_is_refused_naming_the_recorded_one(self):
        with self.assertRaisesRegex(RuntimeError,
                                    "JCM_MIRROR_REVISION=" + "a" * 40):
            self._check("a" * 40, "b" * 40)

    def test_explicit_opt_in_warns_and_continues(self):
        with self.assertLogs("jcm.runners", "WARNING"):
            self._check("a" * 40, "b" * 40, allow=True)



class TestCheckpointCadence(unittest.TestCase):
    """``run.checkpoint_every`` decides which chunk boundaries checkpoint."""

    def _run(self, total, extra=(), unhealthy_days=(), bail=False):
        """Drive ``run_chunked`` in 1-day chunks over a stand-in model.

        Returns the sim-days at which a checkpoint was saved, the days it
        was archived at, and the stand-in model.
        """
        import tempfile
        import types

        import jax_datetime as jdt

        from jcm.date import parse_duration_seconds
        from jcm.runners import run_chunked

        class _Dataset:
            attrs = {}

            def to_netcdf(self, _path):
                pass

        predictions = types.SimpleNamespace(
            _predictions={}, params=None, to_xarray=lambda: _Dataset())
        predictions.on_host = lambda: predictions
        start = jdt.to_datetime("2001-01-01")
        elapsed = [0]

        def advance(**kwargs):
            elapsed[0] += parse_duration_seconds(kwargs["total_time"])
            # A new state object per chunk, as the model's own is: the job
            # of an earlier chunk must keep the clock it was captured at.
            model.run_state = types.SimpleNamespace(
                time=start + jdt.Timedelta(days=elapsed[0] // 86400,
                                           seconds=elapsed[0] % 86400))
            return predictions

        model = types.SimpleNamespace(
            dt_si=types.SimpleNamespace(m=1800.0), start_time=start,
            run_state=types.SimpleNamespace(time=start),
            run=mock.Mock(side_effect=advance),
            resume=mock.Mock(side_effect=advance))

        def days(run_state):
            delta = run_state.time - start
            return (int(delta.days) * 86400 + int(delta.seconds)) / 86400.0

        saved, archived = [], []

        def health(_ds, _idx, elapsed_days, **_kwargs):
            return elapsed_days not in unhealthy_days, {}

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _compose([
                f"run.total_time={total}", "run.save_interval=1",
                f"run.bail_on_unhealthy={str(bail).lower()}",
                f"run.checkpoint_path={tmpdir}/run.ckpt", *extra])
            with mock.patch("jcm.diagnostics.check_health",
                            side_effect=health), \
                    mock.patch("jcm.diagnostics.print_report"), \
                    mock.patch("jcm.diagnostics.aerosol_budget_report",
                               return_value=[]), \
                    mock.patch("jcm.runners.provenance.attrs",
                               return_value={}), \
                    mock.patch("jcm.runners.provenance.write_sidecar"), \
                    mock.patch(
                        "jcm.checkpoint.save_checkpoint",
                        side_effect=lambda *_a, **kw: saved.append(
                            days(kw["run_state"]))), \
                    mock.patch(
                        "jcm.runners._copy_atomically",
                        side_effect=lambda _src, dst: archived.append(
                            Path(dst).name)):
                run_chunked(cfg, chunk_days=1,
                            output_prefix=f"{tmpdir}/chunk",
                            model=model, forcing=object())
        return saved, archived, model

    def test_default_checkpoints_every_chunk(self):
        for extra in ((), ("run.checkpoint_every=0",),
                      ("run.checkpoint_every=null",)):
            with self.subTest(extra=extra):
                saved, _, _ = self._run(4, extra)
                self.assertEqual(saved, [1.0, 2.0, 3.0, 4.0])

    def test_checkpoints_first_chunk_then_multiples_then_the_end(self):
        """Day 1 because the run has no checkpoint yet; 2 and 4; then the end."""
        saved, _, _ = self._run(5, ["run.checkpoint_every=2"])
        self.assertEqual(saved, [1.0, 2.0, 4.0, 5.0])

    def test_a_cadence_longer_than_the_run_checkpoints_its_start_and_end(self):
        saved, _, _ = self._run(3, ["run.checkpoint_every=10"])
        self.assertEqual(saved, [1.0, 3.0])

    def test_cadence_need_not_divide_the_chunk(self):
        # Multiples at 1.5, 3 and 4.5 days: the first boundary past each.
        saved, _, _ = self._run(5, ["run.checkpoint_every=1.5"])
        self.assertEqual(saved, [1.0, 2.0, 3.0, 5.0])

    def test_an_unhealthy_first_chunk_leaves_the_first_checkpoint_due(self):
        saved, _, _ = self._run(4, ["run.checkpoint_every=10"],
                                unhealthy_days=(1.0,))
        self.assertEqual(saved, [2.0, 4.0])

    def test_a_multiple_missed_by_an_unhealthy_chunk_is_made_up(self):
        """Day 2 is due but unhealthy, so day 3 checkpoints in its place.

        Day 4 is the next multiple and checkpoints on schedule: the
        multiples stay on the model clock, whatever was skipped.
        """
        saved, _, _ = self._run(5, ["run.checkpoint_every=2"],
                                unhealthy_days=(2.0,))
        self.assertEqual(saved, [1.0, 3.0, 4.0, 5.0])

    def test_an_unhealthy_last_chunk_is_not_checkpointed(self):
        saved, _, _ = self._run(5, ["run.checkpoint_every=2"],
                                unhealthy_days=(5.0,))
        self.assertEqual(saved, [1.0, 2.0, 4.0])

    def test_a_bail_leaves_the_last_cadence_checkpoint(self):
        """The cost the option states: day 3 was healthy and is not saved."""
        saved, _, model = self._run(6, ["run.checkpoint_every=2"],
                                    unhealthy_days=(4.0,), bail=True)
        self.assertEqual(saved, [1.0, 2.0])
        # Stopped: the verdict on day 4 arrives while day 5 integrates.
        self.assertEqual(model.run.call_count + model.resume.call_count, 5)

    def test_archives_follow_the_checkpoints(self):
        """The archive is a copy of a checkpoint, so it waits for one.

        The day-3 multiple falls between the day-2 and day-4 checkpoints;
        the copy is made at day 4, the first checkpoint past it.
        """
        saved, archived, _ = self._run(
            5, ["run.checkpoint_every=2", "run.archive_ckpt_every=3"])
        self.assertEqual(saved, [1.0, 2.0, 4.0, 5.0])
        self.assertEqual(archived, ["chunk_day4.ckpt"])

    def test_an_archive_missed_by_an_unhealthy_chunk_is_made_up(self):
        """Without a cadence too: the one change to the default behaviour.

        Day 2 crosses the archive multiple but is unhealthy and writes no
        checkpoint. The copy used to be skipped; it is now made at day 3,
        the first checkpoint past the multiple.
        """
        saved, archived, _ = self._run(
            5, ["run.archive_ckpt_every=2"], unhealthy_days=(2.0,))
        self.assertEqual(saved, [1.0, 3.0, 4.0, 5.0])
        self.assertEqual(archived, ["chunk_day3.ckpt", "chunk_day4.ckpt"])

    def test_a_malformed_cadence_is_refused_before_integrating(self):
        for value in ("-1", "true", ".nan", ".inf", "'2 days'", "1e-7"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self._run(3, [f"run.checkpoint_every={value}"])

    def test_cadence_is_read_in_exact_seconds(self):
        from jcm.runners import _checkpoint_every_seconds

        for value, seconds in (("0", 0), ("null", 0), ("2", 172800),
                               ("0.5", 43200)):
            with self.subTest(value=value):
                cfg = _compose([f"run.checkpoint_every={value}"])
                self.assertEqual(_checkpoint_every_seconds(cfg), seconds)

    def test_a_malformed_cadence_is_refused_in_an_unchunked_run(self):
        cfg = _compose(["run.checkpoint_every=-5"])
        with mock.patch("jcm.runners.build_model") as build, \
                self.assertRaisesRegex(ValueError, "run.checkpoint_every"):
            run(cfg)
        build.assert_not_called()

    def test_cadence_is_refused_in_a_diagnostic_mode(self):
        from jcm.runners import _reject_full_mode_only_knobs

        cfg = _compose(["run.mode=prescribed", "run.checkpoint_every=10"])
        with self.assertRaisesRegex(ValueError, "run.checkpoint_every"):
            _reject_full_mode_only_knobs(cfg)
        _reject_full_mode_only_knobs(_compose(["run.mode=prescribed"]))


class TestCheckpointRotationAndResume(unittest.TestCase):
    """A failed save leaves a resumable run, and a lost checkpoint is not
    silently re-initialised over the run's own files (#1006).
    """

    @staticmethod
    def _cfg(directory, total, extra=()):
        return _compose([
            "physics=held_suarez", "grid=held_suarez_t31_l8",
            "run.time_step=180", f"run.total_time={total}",
            "run.save_interval=1", "run.chunk_days=1",
            f"run.output_prefix={directory}/chunk",
            f"run.checkpoint_path={directory}/run.ckpt", *extra])

    @staticmethod
    def _elapsed(path) -> float:
        import flax.serialization
        return float(flax.serialization.msgpack_restore(
            Path(path).read_bytes())["elapsed_days"])

    @classmethod
    def setUpClass(cls):
        import tempfile
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        # Two chunks: the live checkpoint is at day 2, ``.prev`` at day 1.
        cls.template = cls.root / "template"
        cls.template.mkdir()
        run(cls._cfg(cls.template, total=2))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _rundir(self, populated=True) -> Path:
        import shutil
        import tempfile
        directory = Path(tempfile.mkdtemp(dir=self.root))
        if populated:
            shutil.copytree(self.template, directory, dirs_exist_ok=True)
        return directory

    def test_template_has_a_live_checkpoint_and_a_prev(self):
        self.assertAlmostEqual(self._elapsed(self.template / "run.ckpt"), 2.0)
        self.assertAlmostEqual(
            self._elapsed(self.template / "run.ckpt.prev"), 1.0)

    def test_failed_save_leaves_the_previous_checkpoint_and_the_run_resumes(self):
        """The Nautilus failure: the volume fills as the day-2 save flushes.

        The day-2 chunk file is already written, the run dies, and the Job's
        retry runs the same command. The retry must continue from the day-1
        checkpoint, not from the initial state.
        """
        import contextlib
        import errno
        import io

        directory = self._rundir(populated=False)
        run(self._cfg(directory, total=1))
        ckpt = directory / "run.ckpt"
        self.assertAlmostEqual(self._elapsed(ckpt), 1.0)

        def quota(_fd):
            raise OSError(errno.EDQUOT, "Disk quota exceeded")

        with mock.patch("jcm.checkpoint.os.fsync", quota):
            with self.assertRaises(OSError):
                run(self._cfg(directory, total=2))
        self.assertAlmostEqual(self._elapsed(ckpt), 1.0)
        self.assertFalse((directory / "run.ckpt.tmp").exists())
        self.assertTrue((directory / "chunk_day2.nc").exists())

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            reports = run(self._cfg(directory, total=2))
        self.assertIn(f"Resumed from checkpoint {ckpt} at sim-day 1.0",
                      out.getvalue())
        self.assertEqual([r["elapsed_days"] for r in reports], [2.0])
        self.assertAlmostEqual(self._elapsed(ckpt), 2.0)
        self.assertAlmostEqual(self._elapsed(f"{ckpt}.prev"), 1.0)

    def test_resume_falls_back_to_prev_when_the_live_file_is_missing(self):
        """A kill between the two renames leaves only ``.prev``."""
        directory = self._rundir()
        (directory / "run.ckpt").unlink()
        with self.assertLogs("jcm.runners", "WARNING") as logs:
            reports = run(self._cfg(directory, total=2))
        self.assertTrue(
            any("run.ckpt.prev" in line and "missing" in line
                for line in logs.output), logs.output)
        self.assertEqual([r["elapsed_days"] for r in reports], [2.0])
        self.assertAlmostEqual(self._elapsed(directory / "run.ckpt"), 2.0)

    def test_a_kill_between_spaced_checkpoints_resumes_from_the_last(self):
        """``run.checkpoint_every=2``, killed as day 4 starts to integrate.

        Day 3's chunk file is on disk with no checkpoint behind it; the
        relaunch resumes from day 2, integrates day 3 again and writes the
        same fields, then keeps the cadence: day 4, and the run's end.
        """
        extra = ["run.checkpoint_every=2"]
        directory = self._rundir(populated=False)
        _run_killed_at_chunk(self._cfg(directory, total=5, extra=extra), 4)
        # Day 1 (the run's first), then the day-2 multiple.
        self.assertAlmostEqual(self._elapsed(directory / "run.ckpt"), 2.0)
        self.assertAlmostEqual(self._elapsed(directory / "run.ckpt.prev"), 1.0)
        day3 = directory / "chunk_day3.nc"
        with xr.open_dataset(day3) as ds:
            first = ds.load()
        day3.unlink()   # so that only a rewrite can satisfy the comparison

        reports = run(self._cfg(directory, total=5, extra=extra))
        self.assertEqual([r["elapsed_days"] for r in reports], [3.0, 4.0, 5.0])
        self.assertAlmostEqual(self._elapsed(directory / "run.ckpt"), 5.0)
        self.assertAlmostEqual(self._elapsed(directory / "run.ckpt.prev"), 4.0)
        with xr.open_dataset(day3) as ds:
            again = ds.load()
        self.assertEqual(set(again.data_vars), set(first.data_vars))
        for name in first.data_vars:
            np.testing.assert_array_equal(
                again[name].values, first[name].values, err_msg=name)

    def test_a_kill_before_the_first_multiple_is_resumable(self):
        """A fresh start checkpoints its first chunk whatever the cadence.

        Without it a run killed before day 3 here would hold chunk files and
        no checkpoint, and every relaunch would be refused. The resume is
        from day 1, off the cadence's multiples, and still checkpoints at
        the day-3 multiple.
        """
        extra = ["run.checkpoint_every=3"]
        directory = self._rundir(populated=False)
        _run_killed_at_chunk(self._cfg(directory, total=5, extra=extra), 3)
        self.assertAlmostEqual(self._elapsed(directory / "run.ckpt"), 1.0)
        self.assertFalse((directory / "run.ckpt.prev").exists())
        self.assertTrue((directory / "chunk_day2.nc").exists())

        reports = run(self._cfg(directory, total=5, extra=extra))
        self.assertEqual([r["elapsed_days"] for r in reports],
                         [2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(self._elapsed(directory / "run.ckpt"), 5.0)
        self.assertAlmostEqual(self._elapsed(directory / "run.ckpt.prev"), 3.0)

    def test_resume_falls_back_to_prev_when_the_live_file_is_corrupt(self):
        """An undecodable live file is kept as ``.bad``, not rotated over ``.prev``."""
        directory = self._rundir()
        live = directory / "run.ckpt"
        live.write_bytes(live.read_bytes()[:1000])
        with self.assertLogs("jcm.runners", "WARNING") as logs:
            reports = run(self._cfg(directory, total=2))
        self.assertTrue(
            any("unreadable" in line and "run.ckpt.prev" in line
                for line in logs.output), logs.output)
        self.assertEqual([r["elapsed_days"] for r in reports], [2.0])
        self.assertTrue((directory / "run.ckpt.bad").exists())
        self.assertAlmostEqual(self._elapsed(live), 2.0)
        self.assertAlmostEqual(self._elapsed(f"{live}.prev"), 1.0)

    def test_nothing_readable_refuses_and_overwrites_nothing(self):
        directory = self._rundir()
        for name in ("run.ckpt", "run.ckpt.prev"):
            path = directory / name
            path.write_bytes(path.read_bytes()[:1000])
        chunk = directory / "chunk_day2.nc"
        before = chunk.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "no readable checkpoint"):
            run(self._cfg(directory, total=3))
        self.assertEqual(chunk.read_bytes(), before)
        self.assertTrue((directory / "run.ckpt.prev").exists())
        self.assertTrue((directory / "run.ckpt.bad").exists())

    def test_an_incompatible_live_checkpoint_is_not_masked_by_prev(self):
        """A readable file this build refuses says nothing is wrong with ``.prev``.

        Falling back would silently resume an older state under a jcm that
        just refused the newer one; the refusal must reach the user and the
        files must stay as they are.
        """
        import flax.serialization

        directory = self._rundir()
        live = directory / "run.ckpt"
        payload = flax.serialization.msgpack_restore(live.read_bytes())
        payload["schema_version"] = 99
        live.write_bytes(flax.serialization.msgpack_serialize(payload))
        with self.assertRaisesRegex(ValueError, "schema 99"):
            run(self._cfg(directory, total=3))
        self.assertTrue(live.exists())
        self.assertFalse((directory / "run.ckpt.bad").exists())
        self.assertAlmostEqual(self._elapsed(f"{live}.prev"), 1.0)

    def test_refuses_to_reinitialise_over_the_runs_own_files(self):
        """No checkpoint, but files of an earlier attempt: stop and say which."""
        from jcm.runners import run_chunked

        cfg = self._cfg("unused", total=1)
        model = build_model(cfg)
        leftovers = {
            "a chunk file": "chunk_day5.nc",
            "a permanent archive": "chunk_day30.ckpt",
            "an interrupted save": "run.ckpt.tmp",
            "a quarantined checkpoint": "run.ckpt.bad",
            "a monthly-stream state": "run.ckpt.monthly",
            "a monthly file": "chunk_monthly_2000-01.nc",
        }
        for label, name in leftovers.items():
            with self.subTest(label):
                directory = self._rundir(populated=False)
                (directory / name).write_bytes(b"evidence")
                cfg = self._cfg(directory, total=1)
                with self.assertRaises(RuntimeError) as ctx:
                    run_chunked(cfg, chunk_days=1,
                                output_prefix=f"{directory}/chunk",
                                model=model, forcing=object())
                message = str(ctx.exception)
                self.assertIn(str(directory / name), message)
                self.assertIn("empty directory", message)
                self.assertEqual((directory / name).read_bytes(), b"evidence")
                self.assertEqual(os.listdir(directory), [name])

    def test_a_directory_prefix_is_checked_as_written(self):
        """``output_prefix=<dir>/`` writes ``<dir>/_day5.nc``; so must the check read it."""
        from jcm.runners import run_chunked

        directory = self._rundir(populated=False)
        (directory / "_day5.nc").write_bytes(b"evidence")
        cfg = self._cfg(directory, total=1)
        with self.assertRaisesRegex(RuntimeError, "_day5.nc"):
            run_chunked(cfg, chunk_days=1, output_prefix=f"{directory}/",
                        model=build_model(cfg), forcing=object())

    def test_first_start_and_unchecked_runs_are_not_refused(self):
        # An empty directory holding only unrelated files is a first start.
        directory = self._rundir(populated=False)
        (directory / "run.log").write_text("hydra output")
        (directory / "launch.json").write_text("{}")
        reports = run(self._cfg(directory, total=1))
        self.assertEqual([r["elapsed_days"] for r in reports], [1.0])
        self.assertTrue((directory / "run.ckpt").exists())

        # Without ``run.checkpoint_path`` nothing could be resumed, so a second
        # run into the same prefix is an ordinary overwrite.
        plain = self._rundir(populated=False)
        cfg = self._cfg(plain, total=1)
        cfg.run.checkpoint_path = None
        run(cfg)
        self.assertTrue((plain / "chunk_day1.nc").exists())
        self.assertEqual(len(run(cfg)), 1)

    def test_archive_copy_leaves_no_partial_file(self):
        import errno

        from jcm.runners import _copy_atomically

        directory = self._rundir(populated=False)
        src, dst = directory / "src", directory / "chunk_day5.ckpt"
        src.write_bytes(b"x" * 4096)
        _copy_atomically(str(src), str(dst))
        self.assertEqual(dst.read_bytes(), src.read_bytes())

        def quota(_fd):
            raise OSError(errno.EDQUOT, "Disk quota exceeded")

        dst2 = directory / "chunk_day10.ckpt"
        with mock.patch("jcm.checkpoint.os.fsync", quota):
            with self.assertRaises(OSError):
                _copy_atomically(str(src), str(dst2))
        self.assertFalse(dst2.exists())
        self.assertFalse((directory / "chunk_day10.ckpt.tmp").exists())


class TestNetcdfWriteRetry(unittest.TestCase):
    """#736: a bounded retry around the per-chunk netCDF write.

    Derecho scratch occasionally refuses a chunk's netCDF write with a
    transient ``PermissionError`` (EACCES/EPERM) that clears on its own; a
    persistent permission problem must still raise, not hang forever.
    """

    def test_retries_then_succeeds_on_transient_eacces(self):
        import errno

        from jcm.runners import _to_netcdf_with_retry

        calls = []

        class _Dataset:
            def to_netcdf(self, path):
                calls.append(path)
                if len(calls) < 3:
                    raise PermissionError(errno.EACCES, "Permission denied")

        with mock.patch("time.sleep") as sleep:
            _to_netcdf_with_retry(_Dataset(), "/tmp/x.nc")
        self.assertEqual(len(calls), 3)
        sleep.assert_called()

    def test_persistent_eacces_raises_after_max_attempts(self):
        import errno

        from jcm.runners import _to_netcdf_with_retry

        class _Dataset:
            def to_netcdf(self, _path):
                raise PermissionError(errno.EACCES, "Permission denied")

        with mock.patch("time.sleep"):
            with self.assertRaises(PermissionError):
                _to_netcdf_with_retry(_Dataset(), "/tmp/x.nc", max_attempts=3)

    def test_other_permission_errno_is_not_retried(self):
        # A permission failure unrelated to the Derecho flakiness (e.g. a
        # read-only filesystem, EROFS) must raise immediately, not be
        # treated as the transient EACCES/EPERM case.
        import errno

        from jcm.runners import _to_netcdf_with_retry

        calls = []

        class _Dataset:
            def to_netcdf(self, path):
                calls.append(path)
                raise PermissionError(errno.EROFS, "Read-only file system")

        with mock.patch("time.sleep") as sleep:
            with self.assertRaises(PermissionError):
                _to_netcdf_with_retry(_Dataset(), "/tmp/x.nc")
        self.assertEqual(len(calls), 1)
        sleep.assert_not_called()

    def test_non_permission_error_is_not_retried(self):
        from jcm.runners import _to_netcdf_with_retry

        calls = []

        class _Dataset:
            def to_netcdf(self, path):
                calls.append(path)
                raise OSError("some other disk error")

        with mock.patch("time.sleep") as sleep:
            with self.assertRaises(OSError):
                _to_netcdf_with_retry(_Dataset(), "/tmp/x.nc")
        self.assertEqual(len(calls), 1)
        sleep.assert_not_called()



def _nudged_synthetic_setup(tmpdir, *, total_time, chunk_days,
                            save_interval=1):
    """Build a tiny Held-Suarez model, its forcing and a synthetic 6-hourly target.

    Returns ``(cfg, model, forcing, times)``; the target is host-resident
    (numpy leaves), as :func:`jcm.runners.build_run_forcing` hands it back.
    """
    import jax_datetime as jdt

    from jcm.forcing import BY_DATE_INTERP, make_time_series
    from jcm.nudging import NudgingTarget
    from jcm.runners import _ensure_parent_forcing, build_forcing, build_model

    cfg = _compose([
        "physics=held_suarez", "grid=held_suarez_t31_l8",
        "run.time_step=180", f"run.total_time={total_time}",
        f"run.save_interval={save_interval}",
        f"run.chunk_days={chunk_days}", "run.start_time=2010-01-01",
        f"run.output_prefix={tmpdir}/chunk", "nudging.enabled=true"])
    model = build_model(cfg)
    shape = (model.coords.vertical.layers,
             *model.coords.horizontal.nodal_shape)
    times = jdt.to_datetime(np.arange(
        np.datetime64("2009-12-31T00"), np.datetime64("2010-01-05T00"),
        np.timedelta64(6, "h")).astype("datetime64[s]"))
    ramp = np.arange(times.size, dtype=np.float32)[:, None, None, None]

    def ts(base, amp):
        vals = (base + amp * np.sin(ramp / 3.0)) * np.ones(shape, np.float32)
        return make_time_series(vals, times, align_mode=BY_DATE_INTERP)

    target = jax.device_get(NudgingTarget(
        u_wind=ts(5.0, 10.0), v_wind=ts(0.0, 4.0), temperature=ts(260.0, 5.0)))
    forcing = _ensure_parent_forcing(build_forcing(cfg, model.coords),
                                     model.coords).copy(nudging_target=target)
    return cfg, model, forcing, times


class TestChunkedNudgingWindow(unittest.TestCase):
    """Each chunk is handed only its window of the nudging target, and that
    changes nothing a full-target chunk computes.
    """

    def _run(self, tmpdir, windowed):
        import contextlib
        import glob

        from unittest import mock

        from jcm.model import Model
        from jcm.runners import run_chunked

        cfg, model, forcing, times = _nudged_synthetic_setup(
            tmpdir, total_time=3, chunk_days=2)
        seen = []

        def spy(name):
            orig = getattr(Model, name)

            def wrapper(self_, *a, **k):
                seen.append(k["forcing"].nudging_target.u_wind.values.shape[0])
                return orig(self_, *a, **k)
            return mock.patch.object(Model, name, wrapper)

        with contextlib.ExitStack() as stack:
            stack.enter_context(spy("run"))
            stack.enter_context(spy("resume"))
            if not windowed:
                stack.enter_context(mock.patch(
                    "jcm.nudging.samples_per_span", lambda *_: None))
            run_chunked(cfg, chunk_days=2, output_prefix=f"{tmpdir}/chunk",
                        model=model, forcing=forcing)
        files = sorted(glob.glob(f"{tmpdir}/chunk_day*.nc"))
        return [xr.load_dataset(f) for f in files], seen, times.size

    def test_windowed_chunks_match_full_target_chunks(self):
        import tempfile
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            win, win_seen, n_full = self._run(a, windowed=True)
            full, full_seen, _ = self._run(b, windowed=False)
        # Two chunks, 2 days then 1: every call gets the 2-day window
        # (ceil(48 h / 6 h) + 2 samples), the last one clamped to the end of
        # the target; Model.run resumes internally, so the spies see each
        # chunk at least once.
        self.assertGreaterEqual(len(win_seen), 2)
        self.assertEqual(set(win_seen), {10})
        self.assertEqual(set(full_seen), {n_full})
        self.assertEqual(len(win), 2)
        for w, f in zip(win, full):
            xr.testing.assert_equal(w, f)


class TestSegmentedRunWindowing(unittest.TestCase):
    """A host that steps ``Model.run`` / ``Model.resume`` itself and windows the
    nudging target per call gets exactly what the whole target, and
    ``run_chunked``, give for the same segments.
    """

    SEG_DAYS = 0.125    # 3 h: segment boundaries fall between 6-hourly samples
    N_SEG = 3

    def _segments(self, model, cfg, forcing_for):
        outs = []
        kw = dict(save_interval=self.SEG_DAYS, total_time=self.SEG_DAYS,
                  output_averages=bool(cfg.run.output_averages))
        for k in range(self.N_SEG):
            fk = forcing_for(k)
            preds = (model.run(forcing=fk, **kw) if k == 0
                     else model.resume(forcing=fk, **kw))
            outs.append(preds.to_xarray())
        return outs

    def test_windowed_segments_match_whole_target_and_run_chunked(self):
        import glob
        import tempfile

        from jcm.nudging import window_forcing
        from jcm.runners import run_chunked

        with tempfile.TemporaryDirectory() as tmp:
            cfg, model, forcing, _ = _nudged_synthetic_setup(
                tmp, total_time=self.SEG_DAYS * self.N_SEG,
                chunk_days=self.SEG_DAYS, save_interval=self.SEG_DAYS)
            seg_s = int(self.SEG_DAYS * 86400)
            t0 = np.datetime64("2010-01-01T00")
            seen = []

            def windowed(k):
                f = window_forcing(
                    forcing, t0 + np.timedelta64(k * seg_s, "s"), seg_s)
                seen.append(f.nudging_target.u_wind.values.shape[0])
                return f

            win = self._segments(model, cfg, windowed)
            whole = self._segments(model, cfg, lambda k: forcing)
            run_chunked(cfg, chunk_days=self.SEG_DAYS,
                        output_prefix=f"{tmp}/chunk", model=model,
                        forcing=forcing)
            chunks = [xr.load_dataset(f)
                      for f in sorted(glob.glob(f"{tmp}/chunk_day*.nc"))]

        # One window length for every segment (one compiled program), shorter
        # than the whole target.
        self.assertEqual(len(set(seen)), 1)
        self.assertLess(seen[0], forcing.nudging_target.u_wind.values.shape[0])
        self.assertEqual(len(chunks), self.N_SEG)
        compared = 0
        for w, f, c in zip(win, whole, chunks):
            for name in w.data_vars:
                if "time" not in w[name].dims:
                    continue
                np.testing.assert_array_equal(w[name].values, f[name].values,
                                              err_msg=f"{name}: whole target")
                np.testing.assert_array_equal(w[name].values, c[name].values,
                                              err_msg=f"{name}: run_chunked")
                compared += 1
        self.assertGreater(compared, 0)
        # The target actually drives the run: segments differ from a
        # target-free integration, so equality above is not vacuous.
        self.assertFalse(np.array_equal(win[-1].u_wind.values,
                                        win[0].u_wind.values))


class TestDustVectorFollowsNudging(unittest.TestCase):
    """Every JAM preset picks HAM's nudged dust-threshold vector when nudged."""

    def test_jam_presets_follow_nudging(self):
        from jcm.runners import _resolve_nudging_dependent_physics
        for preset in ("t63-echam-jam-mam4", "t63-echam-jam"):
            for nudging, expected in (("era5", True), ("none", False)):
                cfg = _compose([f"+configuration={preset}", f"nudging={nudging}"])
                physics = _resolve_nudging_dependent_physics(cfg, cfg.physics)
                self.assertIs(physics.jam_dust_nudged, expected,
                              msg=f"{preset} nudging={nudging}")


class TestMaybeAddNudgingLatTop(unittest.TestCase):
    """``nudging.lat_top`` reaches the term; null keeps the global step."""

    def _term(self, nudging):
        from omegaconf import OmegaConf
        from jcm import runners
        from jcm.nudging import NudgingTerm
        from jcm.physics.speedy.speedy_coords import get_speedy_coords
        from jcm.physics.speedy.speedy_terms import speedy_physics
        coords = get_speedy_coords(layers=8, spectral_truncation=21)
        cfg = OmegaConf.create({"nudging": {"enabled": True, **nudging}})
        physics = runners.maybe_add_nudging(speedy_physics(), cfg, coords)
        return [t for t in physics.terms if isinstance(t, NudgingTerm)][0]

    def test_default_has_no_lat_top(self):
        self.assertIsNone(self._term({"lat_top": None}).lat_top)
        self.assertIsNone(self._term({}).lat_top)

    def test_humidity_nudging_is_opt_in_and_shares_the_temperature_profile(self):
        import numpy as np
        off = self._term({"nudge_temperature": True}).config
        on = self._term({"nudge_temperature": True,
                         "nudge_humidity": True}).config
        self.assertFalse(np.any(np.asarray(off.inv_tau_humidity)))
        np.testing.assert_array_equal(np.asarray(on.inv_tau_humidity),
                                      np.asarray(on.inv_tau_temperature))
        self.assertTrue(np.any(np.asarray(on.inv_tau_humidity)))

    def test_winds_can_be_left_free(self):
        import numpy as np
        on = self._term({}).config
        off = self._term({"nudge_winds": False}).config
        self.assertTrue(np.any(np.asarray(on.inv_tau_wind)))
        self.assertFalse(np.any(np.asarray(off.inv_tau_wind)))

    def test_humidity_target_is_requested_only_when_nudged(self):
        import types
        import jax_datetime as jdt
        from omegaconf import OmegaConf
        from jcm import runners
        model = types.SimpleNamespace(start_time=jdt.to_datetime("2010-02-03"),
                                      coords=object())
        cfg = OmegaConf.create({
            "run": {"start_time": None, "total_time": 1, "end_time": None},
            "init": {"date": None},
            "nudging": {"enabled": True, "nudge_humidity": True}})
        with mock.patch("jcm.data.era5.nudging_target") as target, \
                mock.patch("jcm.runners.provenance.record_fact"):
            runners._maybe_attach_nudging_target(mock.Mock(), cfg, model)
        self.assertEqual(target.call_args.kwargs["variables"],
                         ("u", "v", "T", "q"))

    def test_lat_top_is_read(self):
        term = self._term({"min_pressure_hpa": 60.0, "lat_top": {
            "p_tropical_hpa": 150.0, "p_polar_hpa": 400.0,
            "lat_tropical_deg": 20.0, "lat_polar_deg": 35.0,
            "taper_decades": 0.1}})
        self.assertEqual(float(term.lat_top.p_polar_hpa), 400.0)
        self.assertEqual(float(term.lat_top.taper_decades), 0.1)

    def test_floor_below_the_top_is_rejected(self):
        with self.assertRaises(ValueError):
            self._term({"min_pressure_hpa": 200.0, "lat_top": {
                "p_tropical_hpa": 150.0, "p_polar_hpa": 400.0}})


@pytest.mark.skipif(not hasattr(os, "setpriority"),
                    reason="needs os.setpriority (Linux)")
class TestLowerThreadPriority(unittest.TestCase):
    """``run.io_thread_nice``: the I/O thread yields cores, the process does not."""

    @staticmethod
    def _niceness_after(value):
        import threading

        from jcm.runners import _lower_thread_priority

        seen = {}

        def work():
            tid = threading.get_native_id()
            seen["before"] = os.getpriority(os.PRIO_PROCESS, tid)
            _lower_thread_priority(value)
            seen["after"] = os.getpriority(os.PRIO_PROCESS, tid)

        main_before = os.getpriority(os.PRIO_PROCESS, 0)
        worker = threading.Thread(target=work)
        worker.start()
        worker.join()
        return seen, main_before, os.getpriority(os.PRIO_PROCESS, 0)

    def test_positive_niceness_applies_to_that_thread_only(self):
        seen, main_before, main_after = self._niceness_after(7)
        self.assertEqual(seen["after"], seen["before"] + 7
                         if seen["before"] + 7 <= 19 else 19)
        self.assertEqual(main_before, main_after)

    def test_zero_leaves_priority_alone(self):
        seen, _, _ = self._niceness_after(0)
        self.assertEqual(seen["after"], seen["before"])

    def test_refused_setpriority_is_ignored(self):
        from jcm.runners import _lower_thread_priority

        with mock.patch("os.setpriority", side_effect=PermissionError):
            _lower_thread_priority(5)  # must not raise


def test_chunked_run_reports_host_stage_breakdown(capsys, tmp_path):
    """The ``Host:`` line names the stages the I/O thread spent its time in."""
    import re

    cfg = _compose([
        "physics=held_suarez", "grid=held_suarez_t31_l8",
        "run.time_step=180", "run.total_time=2", "run.save_interval=1",
        "run.chunk_days=1", f"run.output_prefix={tmp_path}/chunk",
        "run.io_thread_nice=5",
    ])
    run(cfg)
    out = capsys.readouterr().out
    line = re.findall(r"Host: [0-9.]+s output and checkpoint work for this "
                      r"chunk \((.*)\)", out)
    assert line, out
    for stage in ("fetch", "convert", "monthly", "health", "budget", "write"):
        assert stage in line[0], line[0]
