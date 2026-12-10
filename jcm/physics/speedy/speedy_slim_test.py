"""The SLIM land on the SPEEDY host: the doors, the T31 dataset, migration and a run.

The land physics itself (energy and water budgets, the CLM5 split, the
evaporation form, gradients) is tested on the flux function in
``jcm/physics/surface/speedy_surface_flux_test.py::TestSlimLand``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jcm.forcing import default_forcing
from jcm.physics.surface.slim import SLIM_LAND_KEY
from jcm.physics.surface.slim.slim_term_test import uniform_properties


def _compose(*overrides):
    from hydra import compose, initialize_config_module
    with initialize_config_module(config_module="jcm.config", version_base=None):
        return compose(config_name="config",
                       overrides=["+configuration=speedy-t31", *overrides])


def _land_terms(phys):
    by_name = {t.name: t for t in phys.terms}
    return by_name["speedy_forcing"], by_name["speedy_surface_flux"]


class TestDoors:

    def test_speedy_t31_keeps_the_slab_and_takes_slim_from_hydra(self):
        from jcm.forcing_assembly import runs_slim_land
        from jcm.runners import build_physics

        cfg = _compose()
        assert cfg.physics.land_model is None
        assert not runs_slim_land(cfg)
        forcing_term, surface = _land_terms(build_physics(cfg))
        assert forcing_term.land_model == surface.land_model == "slab"

        cfg = _compose("physics.land_model=slim", "+physics.slim_land.albedo=speedy",
                       "+physics.slim_land.evap_res_scale=1.5")
        assert runs_slim_land(cfg)
        forcing_term, surface = _land_terms(build_physics(cfg))
        assert forcing_term.land_model == surface.land_model == "slim"
        for term in (forcing_term, surface):
            params = term.slim_params.get_value()
            assert params.albedo == "speedy"
            assert float(params.evap_res_scale) == 1.5

        cfg = _compose("physics.land_model=prescribed")
        forcing_term, surface = _land_terms(build_physics(cfg))
        assert forcing_term.land_model == surface.land_model == "prescribed"

    def test_a_term_entry_selects_the_slim_dataset(self):
        from omegaconf import OmegaConf
        from jcm.forcing_assembly import runs_slim_land
        cfg = OmegaConf.create({"physics": {"terms": {
            "speedy_surface_flux": {"_target_": "x", "land_model": "slim"}}}})
        assert runs_slim_land(cfg)

    def test_the_hydra_switch_refuses_what_it_cannot_compose(self):
        from jcm.runners import _apply_land_model
        terms = {"speedy_forcing": {"_target_": "x"}, "speedy_surface_flux": {"_target_": "y"},
                 "speedy_convection": {"_target_": "z"}}
        assert _apply_land_model(terms, None, {}) is terms
        out = _apply_land_model(terms, "slim", {"snow_cap": 10.0})
        assert out["speedy_convection"] == terms["speedy_convection"]
        assert out["speedy_surface_flux"]["slim_params"] == {"snow_cap": 10.0}
        with pytest.raises(ValueError, match="must be one of"):
            _apply_land_model(terms, "jsbach", {})
        with pytest.raises(ValueError, match="only"):
            _apply_land_model(terms, None, {"snow_cap": 1.0})
        with pytest.raises(ValueError, match="only"):
            _apply_land_model(terms, "slab", {"snow_cap": 1.0})
        with pytest.raises(ValueError, match="needs the SPEEDY terms"):
            _apply_land_model({"speedy_surface_flux": {}}, "slim", {})
        # The two terms must agree on whether the land is SLIM; slab and
        # prescribed are one land to the forcing term.
        one = {**terms, "speedy_surface_flux": {"_target_": "y", "land_model": "slim"}}
        with pytest.raises(ValueError, match="different lands"):
            _apply_land_model(one, None, {})
        with pytest.raises(ValueError, match="contradicts"):
            _apply_land_model(one, "slab", {})
        assert _apply_land_model(one, "slim", {})["speedy_forcing"]["land_model"] == "slim"
        both = {**one, "speedy_forcing": {"_target_": "x", "land_model": "slim"}}
        assert _apply_land_model(both, None, {}) is both
        slab = {**terms, "speedy_forcing": {"_target_": "x", "land_model": "slab"}}
        assert _apply_land_model(slab, None, {}) is slab
        prescribed = {**terms, "speedy_surface_flux": {"_target_": "y", "land_model": "prescribed"}}
        assert _apply_land_model(prescribed, None, {}) is prescribed

    def test_the_python_door(self):
        from jcm.physics.speedy.speedy_terms import SpeedySurfaceFlux, speedy_physics
        from jcm.physics.surface.slim import SlimParameters

        forcing_term, surface = _land_terms(speedy_physics())
        assert forcing_term.land_model == surface.land_model == "slab"
        phys = speedy_physics(land_model="slim",
                              slim_params=SlimParameters.default().replace(snow_cap=10.0))
        forcing_term, surface = _land_terms(phys)
        assert forcing_term.land_model == surface.land_model == "slim"
        assert float(surface.slim_params.get_value().snow_cap) == 10.0
        with pytest.raises(ValueError, match="prescribed"):
            SpeedySurfaceFlux(land_model="slim", prescribed_fluxes=True)
        with pytest.raises(ValueError, match="albedo"):
            SpeedySurfaceFlux(land_model="slim",
                              slim_params=SlimParameters.default().replace(albedo="jsbach"))
        with pytest.raises(ValueError, match="must be one of"):
            SpeedySurfaceFlux(land_model="bucket")

    def test_the_land_albedo_is_held_between_shortwave_steps(self):
        """Between SPEEDY's shortwave steps the land keeps the albedo the held rsds saw."""
        from jcm.physics.speedy.physics_data import PhysicsData
        from jcm.physics.speedy.speedy_terms import _hold_land_albedo
        from jcm.terrain import TerrainData
        from jcm.utils import get_coords
        coords = get_coords(np.linspace(0, 1, 9), spectral_truncation=21)
        shape = coords.horizontal.nodal_shape
        terrain = TerrainData.from_coords(coords, fmask=np.full(shape, 0.25))
        data = PhysicsData.zeros(shape, 8)
        mod = data.mod_radcon.copy(alb_l=jnp.full(shape, 0.6), alb_s=jnp.full(shape, 0.1))
        held = jnp.full(shape, 0.3)
        for compute, expected in ((True, 0.6), (False, 0.3)):
            d = data.copy(mod_radcon=mod,
                          shortwave_rad=data.shortwave_rad.copy(compute_shortwave=compute))
            out = _hold_land_albedo(d, held, terrain).mod_radcon
            np.testing.assert_allclose(out.alb_l, expected)
            np.testing.assert_allclose(out.albsfc, 0.1 + 0.25 * (expected - 0.1), rtol=1e-6)

    def test_the_audit_declares_the_slim_carry_and_the_output_omits_its_roughness(self):
        from jcm.physics.speedy.speedy_terms import SpeedyForcing, SpeedySurfaceFlux
        assert SLIM_LAND_KEY in SpeedySurfaceFlux.provides
        assert SLIM_LAND_KEY in SpeedyForcing.optional_requires
        assert SpeedySurfaceFlux(land_model="slim").withheld_output_keys() == (
            "slim_land.roughness_length_momentum",)
        assert SpeedySurfaceFlux().withheld_output_keys() == ()

    def test_a_forcing_without_slim_properties_is_refused(self):
        from jcm.physics.speedy.speedy_terms import SpeedySurfaceFlux
        from jcm.utils import get_coords
        coords = get_coords(np.linspace(0, 1, 9), spectral_truncation=21)
        forcing = default_forcing(coords.horizontal)
        with pytest.raises(ValueError, match="slim"):
            SpeedySurfaceFlux(land_model="slim").validate_forcing(forcing)
        SpeedySurfaceFlux().validate_forcing(forcing)


def test_the_t31_dataset_is_published_and_matches_the_grid_token():
    from jcm.data import mirror_manifest as mm
    from jcm.forcing_assembly import _grid_token
    from jcm.physics.speedy.speedy_coords import get_speedy_coords
    manifest = mm.load_manifest()
    assert mm.is_published(manifest, "slim", "t31")
    assert _grid_token(get_speedy_coords(layers=8, spectral_truncation=31)) == "t31"


def _speedy_t31(land_model):
    from jcm.model import Model
    from jcm.physics.speedy.speedy_coords import get_speedy_coords
    from jcm.physics.speedy.speedy_terms import speedy_physics
    from jcm.terrain import TerrainData
    coords = get_speedy_coords(layers=8, spectral_truncation=31)
    shape = coords.horizontal.nodal_shape
    fmask = np.zeros(shape)
    fmask[: shape[0] // 2] = 1.0                      # half the longitudes are land
    terrain = TerrainData.from_coords(coords, fmask=fmask)
    forcing = default_forcing(coords.horizontal).copy(
        slim_properties=uniform_properties(shape), soilw_am=jnp.full(shape, 0.5))
    model = Model(coords=coords, time_step=30, terrain=terrain,
                  physics=speedy_physics(land_model=land_model))
    return model, forcing, terrain


@pytest.mark.slow
def test_a_slab_state_restores_into_slim_and_seeds_from_the_forcing(caplog):
    """A SPEEDY checkpoint from the slab land resumes with SLIM, seeded per column."""
    from jcm.checkpoint import load_checkpoint, save_checkpoint
    donor, _, _ = _speedy_t31("slab")
    donor.bootstrap_state()
    target, forcing, _ = _speedy_t31("slim")
    target.bootstrap_state()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ckpt.msgpack"
        save_checkpoint(donor, path, elapsed_days=0.0)
        with caplog.at_level("INFO", logger="jcm.checkpoint"):
            load_checkpoint(target, path)
    assert any(f"{SLIM_LAND_KEY}.soil_temperature" in r.message and "seeded" in r.message
               for r in caplog.records)
    target.resume(forcing=forcing, save_interval=1 / 48, total_time=1 / 48)
    carry = target.physics_carry[SLIM_LAND_KEY]
    # The bottom layer is seeded at the forcing's land temperature and has not
    # felt one step's surface flux. The buckets were seeded at soilw_am of
    # their depth and snowc_am of 60 kg/m2, and have since taken one step's
    # rain, snow, evaporation and runoff.
    np.testing.assert_allclose(np.asarray(carry.soil_temperature)[-1],
                               np.asarray(forcing.stl_am), rtol=1e-5)
    net = (carry.rain + carry.snowfall - carry.evaporation - carry.runoff
           + carry.glacier_supply) * 1800.0
    seed = 0.5 * 150.0 + 60.0 * np.clip(np.asarray(forcing.snowc_am), 0.0, 1.0)
    np.testing.assert_allclose(np.asarray(carry.water + carry.snow - net), seed,
                               rtol=1e-5, atol=1e-4)


@pytest.mark.slow
def test_a_t31_speedy_model_steps_with_the_slim_land():
    """A T31 SPEEDY model runs a day with land_model=slim; the land stays finite and moves."""
    model, forcing, terrain = _speedy_t31("slim")
    pred = model.run(forcing=forcing, save_interval=1 / 4, total_time=1)
    assert bool(jnp.all(jnp.isfinite(pred.dynamics.temperature)))
    carry = model._final_physics_state[SLIM_LAND_KEY]
    for leaf in jax.tree.leaves(carry):
        assert bool(jnp.all(jnp.isfinite(leaf)))
    land = np.asarray(terrain.fmask) > 0.5
    moved = np.abs(np.asarray(carry.soil_temperature)[0] - np.asarray(forcing.stl_am))[land]
    assert moved.max() > 0.1
    # The land evaporates from its buckets.
    assert float(np.asarray(carry.evaporation)[land].mean()) > 0.0
    ds = pred.to_xarray()
    assert ds["slim_land.soil_temperature"].dims[:2] == ("time", "soil_layer")
    assert ds.sizes["soil_layer"] == 10
