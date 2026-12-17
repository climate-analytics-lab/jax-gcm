"""Tests for :mod:`jcm.sensitivity_check` and the ``run=sensitivity`` Hydra mode.

The engine is exercised on a SPEEDY T21 model over a handful of steps, the
verdict arithmetic and the result container on hand-made numbers, and the
Hydra door on a SPEEDY T21 composition. The named configurations in
``jcm/config/sensitivity`` target ECHAM and JAM presets, so the door test
substitutes objectives valid for SPEEDY and the configuration tests compose
them against their intended presets without building a model.
"""
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from jcm import runners
from jcm import sensitivity as S
from jcm import sensitivity_check as sc
from jcm.forcing import default_forcing
from jcm.model import Model
from jcm.physics.speedy.speedy_coords import get_speedy_coords

CONFIG_DIR = str(Path(__file__).parent / "config")
SST = "sea_surface_temperature"
HORIZONS = (2, 4, 6)
# SPEEDY carry entries: the latent heat flux responds to the SST at once, so
# the response is far above float32 noise at every horizon.
SPEEDY_OBJECTIVES = [
    {"name": "lhf_global", "kind": "carry_mean",
     "path": "surface_exchange.latent_heat_flux"},
    {"name": "lhf_tropics", "kind": "carry_mean",
     "path": "surface_exchange.latent_heat_flux", "box": [-20, 20, 0, 360]},
    {"name": "cwv_global", "kind": "column_water_vapour"},
]


# ---------------------------------------------------------------------------
# Verdict arithmetic on hand-made numbers
# ---------------------------------------------------------------------------


def _fd(mean, spread, members=4):
    """Member finite differences with exact mean ``mean`` and spread ``spread``."""
    offs = np.linspace(-1.0, 1.0, members)
    offs = offs - offs.mean()
    return mean + spread * offs


def _verdict(tangent, fd, **kw):
    v = sc.verdict(np.array([tangent]), np.asarray(fd)[:, None], **kw)
    return {k: x[0] for k, x in v._asdict().items()}


def test_verdict_informative_when_resolved_same_sign_and_within_factor():
    v = _verdict(1.2, _fd(1.0, 0.1))
    assert v["resolved"] and v["informative"]
    assert v["ratio"] == pytest.approx(1.2)


def test_verdict_sign_flip_is_not_informative():
    v = _verdict(-1.0, _fd(1.0, 0.1))
    assert v["resolved"] and not v["informative"]


@pytest.mark.parametrize("tangent, ok", [(2.0, True), (2.0001, False),
                                         (0.5, True), (0.4999, False)])
def test_verdict_ratio_band_edges_are_inclusive(tangent, ok):
    assert _verdict(tangent, _fd(1.0, 0.01))["informative"] is np.bool_(ok)


def test_verdict_unresolved_when_noise_is_comparable_to_the_mean():
    # stderr = std / sqrt(4); mean 0.1 against spread 1 is far below 3 stderr.
    v = _verdict(0.1, _fd(0.1, 1.0))
    assert not v["resolved"] and not v["informative"]


def test_verdict_resolution_threshold_uses_noise_multiple():
    fd = _fd(1.0, 0.5)
    se = fd.std(ddof=1) / 2.0
    assert _verdict(1.0, fd, noise_multiple=1.0 / se * 0.99)["resolved"]
    assert not _verdict(1.0, fd, noise_multiple=1.0 / se * 1.01)["resolved"]


def test_verdict_nonfinite_tangent_and_nonfinite_member():
    assert not _verdict(np.nan, _fd(1.0, 0.1))["informative"]
    assert _verdict(np.nan, _fd(1.0, 0.1))["resolved"]
    bad = _fd(1.0, 0.1)
    bad[1] = np.nan
    v = _verdict(1.0, bad)
    assert not v["resolved"] and not v["informative"]


def test_verdict_zero_mean_is_unresolved():
    v = _verdict(0.0, np.zeros(4))
    assert not v["resolved"] and not v["informative"]


def test_verdict_single_member_needs_a_twin():
    fd = np.array([1.0])
    assert not _verdict(1.0, fd)["resolved"]
    assert _verdict(1.0, fd, twin_diff=np.array([0.1]))["informative"]
    assert not _verdict(1.0, fd, twin_diff=np.array([0.5]))["resolved"]


def test_verdict_broadcasts_over_objectives_and_horizons():
    t = np.array([[1.0, -1.0], [1.0, 5.0]])
    fd = np.stack([_fd(1.0, 0.01)[:, None, None] * np.ones((1, 2, 2))][0])
    v = sc.verdict(t, fd)
    assert v.informative.tolist() == [[True, False], [True, False]]


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


def _result(*, tangent_scale=1.0, nan_at=None, tangent_members=1):
    names = ("a", "b")
    steps = np.array([2, 4, 6])
    fd = np.stack([_fd(m, 0.01) for m in (1.0, -2.0, 3.0, 0.0, 0.0, 0.0)]
                  ).reshape(2, 3, 4)
    tangent = np.array([[1.0, -2.0, 3.0], [0.0, 0.0, 0.0]]) * tangent_scale
    if nan_at is not None:
        tangent[nan_at] = np.nan
    v = sc.verdict(tangent, np.moveaxis(fd, 2, 0))
    by_member = np.repeat(tangent[:, :, None], tangent_members, axis=2)
    return sc.SensitivityCheckResult(
        objectives=names, horizons_steps=steps, dt_seconds=1800.0,
        value=np.ones((2, 3)), tangent=tangent, tangent_by_member=by_member,
        single_informative=v.informative.astype(int) * tangent_members, fd=fd, twin=np.ones((2, 3, 4)),
        fd_mean=v.fd_mean, fd_stderr=v.noise, twin_spread=np.zeros((2, 3)),
        ratio=v.ratio, resolved=v.resolved, informative=v.informative,
        first_nonfinite_step=-1 if nan_at is None else 3,
        tangent_growth=np.array([1.0, 2.0, 4.0]),
        state_leaves=("state.a", "state.b", "state.c"),
        tangent_growth_by_leaf=np.array(
            [[1.0, 1.0, 1.0], [1.0, 2.0, 4.0], [1.0, 30.0, 900.0]]),
        members=4, tangent_members=tangent_members, fd_step=0.1,
        factor=2.0, noise_multiple=3.0)


def test_result_dataset_has_the_documented_dims_and_values():
    res = _result()
    ds = res.to_dataset()
    assert ds.tangent.dims == ("objective", "horizon")
    assert ds.fd.dims == ("objective", "horizon", "member")
    assert ds.sizes == {"objective": 2, "horizon": 3, "member": 4,
                        "tangent_member": 1, "state_leaf": 3}
    assert ds.tangent_by_member.dims == ("objective", "horizon",
                                         "tangent_member")
    assert ds.attrs["tangent_members"] == 1
    assert list(ds.objective.values) == ["a", "b"]
    np.testing.assert_allclose(ds.horizon_days.values, [2 / 48, 4 / 48, 6 / 48])
    np.testing.assert_allclose(ds.fd_mean.values[0], [1.0, -2.0, 3.0])
    assert ds.informative.values[0].tolist() == [1, 1, 1]
    assert ds.informative.values[1].tolist() == [0, 0, 0]
    assert ds.attrs["first_nonfinite_step"] == -1
    # Round-trips through netCDF (no boolean or object dtypes).
    assert isinstance(ds, xr.Dataset)


def test_state_growth_normalises_each_leaf_by_itself():
    """A leaf in large units must not set the reported growth.

    The state leaves carry different units: here ``state.number`` is fourteen
    decades above ``state.mass``. Each leaf is measured against its own first
    horizon, so the two report their own growth, the median is unmoved by the
    spike in the large-unit leaf, and a leaf whose tangent starts at zero has
    no growth to report.
    """
    steps = np.array([1, 2, 3])
    rms = np.array([[1e-6, 5e8, 0.0, 9.0],
                    [2e-6, 5e8, 1e-3, 9.0],
                    [4e-6, 5e11, 2e-3, 9.0]])
    monitor = np.zeros((3, 4, 3))
    monitor[:, :, 1] = rms
    res = SimpleNamespace(
        leaf_names=["state.mass", "state.number", "state.silent", "carry.x"],
        monitor=monitor, steps_run=steps)
    names, by_leaf = sc._state_growth(res, np.array([1, 3, 5]))
    assert names == ("state.mass", "state.number", "state.silent")
    np.testing.assert_allclose(by_leaf[0], [1.0, 4.0, np.nan])
    np.testing.assert_allclose(by_leaf[1], [1.0, 1000.0, np.nan])
    assert np.isnan(by_leaf[2]).all()
    np.testing.assert_allclose(sc._median_growth(by_leaf), [1.0, 502.0, np.nan])
    # No state leaf, or no recorded step: an all-NaN table of the right shape.
    empty = SimpleNamespace(leaf_names=["carry.x"], monitor=monitor,
                                  steps_run=steps)
    names, by_leaf = sc._state_growth(empty, np.array([1, 3]))
    assert names == () and by_leaf.shape == (0, 2)
    assert np.isnan(sc._median_growth(by_leaf)).all()


def test_summary_names_the_leaf_that_grew_most():
    res = _result()
    text = res.summary()
    median, largest = text.splitlines()[-2:]
    assert median.startswith("state tangent RMS growth vs first horizon, "
                             "median over state leaves:")
    assert "d: 2," in median and median.endswith("d: 4")
    assert largest.startswith("largest growth, state.c:")
    assert largest.endswith("d: 900") and "d: 30," in largest
    ds = res.to_dataset()
    assert list(ds.state_leaf.values) == ["state.a", "state.b", "state.c"]
    assert ds.tangent_growth_by_leaf.dims == ("state_leaf", "horizon")
    assert float(ds.tangent_growth_by_leaf.sel(state_leaf="state.c")[-1]) == 900.0


def test_result_failures_and_summary():
    ok = _result()
    assert ok.failures() == []  # objective b is unresolved (all zero): no failure
    bad = _result(tangent_scale=5.0)
    assert [f[0] for f in bad.failures()] == ["a", "a", "a"]
    nan = _result(nan_at=(0, 2))
    assert ("a", pytest.approx(6 / 48)) in nan.failures()
    text = nan.summary()
    assert "TANGENT NON-FINITE" in text and "unresolved" in text
    assert "first non-finite tangent step: 3" in text
    assert "NOT INFORMATIVE" in bad.summary()


def _unenforced(res=None, **kw):
    res = res or _result(tangent_scale=5.0, **kw)
    res.enforced = np.array([False, True])
    res.known_gaps = ("#1093: no cover derivative", "")
    return res


def test_failures_skip_unenforced_objectives():
    res = _unenforced()  # objective a fails at every horizon, and is exempt
    assert res.failures() == []
    full = res.failures(include_unenforced=True)
    assert [f[0] for f in full] == ["a", "a", "a"]
    with pytest.raises(TypeError):
        res.failures(True)
    # A non-finite tangent of an unenforced objective is exempt too, one of an
    # enforced objective is not.
    nan = _unenforced(_result(nan_at=(0, 2)))
    assert nan.failures() == []
    assert ("a", pytest.approx(6 / 48)) in nan.failures(include_unenforced=True)
    assert _result(tangent_scale=5.0).failures() == res.failures(
        include_unenforced=True)


def test_summary_marks_unenforced_objectives_and_is_unchanged_otherwise():
    res = _unenforced()
    lines = res.summary().splitlines()
    rows_a = [ln for ln in lines if ln.startswith("a ")]
    rows_b = [ln for ln in lines if ln.startswith("b ")]
    assert len(rows_a) == 3 and all(
        ln.endswith("NOT INFORMATIVE (not enforced)") for ln in rows_a)
    assert not any("not enforced" in ln for ln in rows_b)
    assert lines[-1] == "a: not enforced, #1093: no cover derivative"
    plain = _result(tangent_scale=5.0)
    assert "not enforced" not in plain.summary()
    # Every row of the unenforced summary is the enforced row plus the suffix.
    base = plain.summary().splitlines()
    for ln, ref in zip(lines[:len(base) - 2], base[:-2]):
        assert ln.startswith(ref)


def test_dataset_carries_enforced_and_known_gap():
    ds = _unenforced().to_dataset()
    assert ds.enforced.dims == ("objective",) and ds.enforced.dtype == np.int8
    assert ds.enforced.values.tolist() == [0, 1]
    assert ds.known_gap.dims == ("objective",)
    assert ds.known_gap.values.tolist() == ["#1093: no cover derivative", ""]
    default = _result().to_dataset()
    assert default.enforced.values.tolist() == [1, 1]
    assert default.known_gap.values.tolist() == ["", ""]


def test_enforcement_specs_and_their_errors():
    specs = [{"name": "z", "kind": "x", "enforce": False, "known_gap": " #1 "},
             {"name": "a", "kind": "x"}]
    assert sc.objective_enforcement(specs) == (
        {"z": False, "a": True}, {"z": "#1", "a": ""})
    for spec, msg in [
        ({"name": "x", "known_gap": "#1"}, "known_gap but is still enforced"),
        ({"name": "x", "enforce": True, "known_gap": "#1"},
         "known_gap but is still enforced"),
        ({"name": "x", "enforce": False}, "needs a non-empty known_gap"),
        ({"name": "x", "enforce": False, "known_gap": "  "},
         "needs a non-empty known_gap"),
        ({"name": "x", "enforce": "no"}, "enforce must be true or false"),
        ({"name": "x", "enforce": False, "known_gap": 3},
         "known_gap must be a string"),
    ]:
        with pytest.raises(ValueError, match=msg):
            sc.objective_enforcement([spec])


def test_objective_specs_reject_inconsistent_enforcement(setup):
    with pytest.raises(ValueError, match="known_gap but is still enforced"):
        sc.objectives_from_specs(setup.model, setup.grid, [
            {"name": "x", "kind": "column_water_vapour", "known_gap": "#1"}])
    with pytest.raises(ValueError, match="needs a non-empty known_gap"):
        sc.objectives_from_specs(setup.model, setup.grid, [
            {"name": "x", "kind": "column_water_vapour", "enforce": False}])


def test_run_check_orders_enforcement_by_objective_name(setup):
    res = _check(setup, enforce={"lhf_global": False},
                 known_gaps={"lhf_global": "#1 gap"})
    assert res.objectives == ("cwv_global", "lhf_global", "lhf_tropics")
    assert res.enforced.tolist() == [True, False, True]
    assert res.known_gaps == ("", "#1 gap", "")
    with pytest.raises(ValueError, match="do not|does not return"):
        _check(setup, enforce={"nope": False})


# ---------------------------------------------------------------------------
# Geometry, objectives, controls, perturbation
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def setup():
    model = Model(coords=get_speedy_coords(layers=8, spectral_truncation=21))
    forcing = default_forcing(model.coords.horizontal)
    state, carry = model.bootstrap_state()
    grid = sc.grid_geometry(model.coords)
    binding = S.split_parameters(model.physics)
    objective = sc.objectives_from_specs(model, grid, SPEEDY_OBJECTIVES)
    control = sc.build_control({"kind": "forcing_offset", "field": SST}, grid,
                               binding.values)
    rollout = S.Rollout(model, forcing, controls=control.fn, objective=objective)
    return SimpleNamespace(model=model, forcing=forcing, state=state,
                           carry=carry, grid=grid, binding=binding,
                           objective=objective, control=control,
                           rollout=rollout)


def test_grid_weights_and_boxes(setup):
    g = setup.grid
    assert g.ncols == g.nlon * g.nlat
    assert g.area_weights.sum() == pytest.approx(1.0)
    # Gaussian weights: the polar rows weigh less than the equatorial ones.
    w = g.area_weights.reshape(g.nlon, g.nlat)[0]
    assert w[0] < w[g.nlat // 2]
    glob = g.box_mask([-90, 90, 0, 360])
    assert glob.sum() == g.ncols
    south = g.box_mask([-90, 0, 0, 360])
    assert south.sum() == g.ncols // 2
    # Longitudes east, negative accepted, and a box across the prime meridian.
    west = g.box_mask([-90, 90, -100, -75])
    east = g.box_mask([-90, 90, 260, 285])
    np.testing.assert_array_equal(west, east)
    wrap = g.box_mask([-90, 90, -10, 10])
    lon = np.tile(g.lon_deg[:, None], (1, g.nlat)).ravel()
    assert np.all((np.minimum(lon, 360 - lon) <= 10)[wrap > 0])
    assert wrap.sum() > 0
    assert g.nodal_mask([-90, 90, 0, 360]).shape == (g.nlon, g.nlat)
    with pytest.raises(ValueError, match="no model column"):
        g.box_mask([0.01, 0.02, 0.0, 0.1])
    with pytest.raises(ValueError, match="lat_min"):
        g.box_mask([10, -10, 0, 10])
    with pytest.raises(ValueError, match="lat_min, lat_max"):
        g.box_mask([1, 2, 3])


def test_carry_objectives_have_the_right_units_and_means(setup):
    state, carry = setup.state, setup.carry
    out = setup.objective(state, carry)
    lhf = np.asarray(carry["surface_exchange"].latent_heat_flux).ravel()
    w = setup.grid.area_weights
    assert float(out["lhf_global"]) == pytest.approx(float((w * lhf).sum()),
                                                     rel=1e-5)
    m = setup.grid.box_mask([-20, 20, 0, 360])
    assert float(out["lhf_tropics"]) == pytest.approx(
        float((w * m * lhf).sum() / (w * m).sum()), rel=1e-5)
    # A signed path subtracts, a list sums.
    fn = sc.carry_mean(setup.grid, ["surface_exchange.latent_heat_flux",
                                    "-surface_exchange.latent_heat_flux"])
    assert float(fn(state, carry)) == pytest.approx(0.0, abs=1e-6)
    fn2 = sc.carry_mean(setup.grid, ["surface_exchange.latent_heat_flux"] * 2,
                        scale=0.5)
    assert float(fn2(state, carry)) == pytest.approx(float(out["lhf_global"]),
                                                     rel=1e-5)


def test_tracer_burden_of_humidity_matches_column_water_vapour(setup):
    # SPEEDY keeps humidity as the one dycore tracer; its column integral uses
    # the carry's pressure thickness, as the water-vapour objective does.
    fn = sc.tracer_burden(setup.model, setup.grid, ["specific_humidity"])
    cwv = sc.column_water_vapour(setup.model, setup.grid)
    assert float(fn(setup.state, setup.carry)) == pytest.approx(
        float(cwv(setup.state, setup.carry)), rel=1e-6)


def test_missing_carry_path_and_tracer_fail_clearly(setup):
    state, carry, g = setup.state, setup.carry, setup.grid
    with pytest.raises(ValueError, match="no entry 'radiation_bogus'.*available"):
        sc.resolve_path(carry, "radiation_bogus.x")
    with pytest.raises(ValueError, match="no entry 'nope'.*available"):
        sc.resolve_path(carry, "surface_exchange.nope")
    # What a JAM objective does on a preset without the aerosol chain: the
    # failure names the missing key at validation, not inside a trace.
    aod = sc.objectives_from_specs(setup.model, g, [
        {"name": "aod", "kind": "carry_mean", "path": "_jam_optics.aod_550"}])
    with pytest.raises(ValueError, match="_jam_optics.*available"):
        sc.validate_objective(aod, state, carry)
    burden = sc.objectives_from_specs(setup.model, g, [
        {"name": "b", "kind": "tracer_burden", "tracers": ["m_ss_as"]}])
    with pytest.raises(ValueError, match="m_ss_as.*not carried.*available"):
        sc.validate_objective(burden, state, carry)
    perlev = sc.objectives_from_specs(setup.model, g, [
        {"name": "p", "kind": "carry_mean", "path": "pressure_full"}])
    with pytest.raises(ValueError, match="not a per-column field"):
        sc.validate_objective(perlev, state, carry)


def test_objective_spec_errors(setup):
    g, m = setup.grid, setup.model
    for specs, msg in [
        ([], "No objectives"),
        ([{"kind": "carry_mean", "path": "a"}], "needs a name"),
        ([{"name": "x", "kind": "bogus"}], "unknown kind.*valid kinds"),
        ([{"name": "x", "kind": "carry_mean"}], "needs the key 'path'"),
        ([{"name": "x", "kind": "tracer_burden"}], "needs the key 'tracers'"),
        ([{"name": "x", "kind": "column_water_vapour"},
          {"name": "x", "kind": "column_water_vapour"}], "duplicate"),
    ]:
        with pytest.raises(ValueError, match=msg):
            sc.objectives_from_specs(m, g, specs)
    with pytest.raises(ValueError, match="at least one tracer"):
        sc.tracer_burden(m, g, [])
    # validate_objective names the objectives and rejects non-scalars.
    # (jax orders a dict output by key, so the names come back sorted.)
    assert sc.validate_objective(setup.objective, setup.state, setup.carry) == [
        "cwv_global", "lhf_global", "lhf_tropics"]
    with pytest.raises(ValueError, match="must be scalars"):
        sc.validate_objective(lambda x, c: {"v": jnp.ones(3)}, setup.state,
                              setup.carry)


def test_precipitation_default_components_are_echam_carry_paths(setup):
    # SPEEDY has none of ECHAM's paths: the error names what the carry has.
    fn = sc.objectives_from_specs(setup.model, setup.grid, [
        {"name": "p", "kind": "precipitation"}])
    with pytest.raises(ValueError, match="clouds.*available"):
        sc.validate_objective(fn, setup.state, setup.carry)
    ok = sc.objectives_from_specs(setup.model, setup.grid, [
        {"name": "p", "kind": "precipitation",
         "components": ["surface_exchange.precipitation"]}])
    assert sc.validate_objective(ok, setup.state, setup.carry) == ["p"]


def test_perturb_initial_state(setup):
    m, x = setup.model, setup.state
    a = sc.perturb_initial_state(m, x, 1)
    b = sc.perturb_initial_state(m, x, 1)
    c = sc.perturb_initial_state(m, x, 2)
    np.testing.assert_array_equal(a.temperature_variation, b.temperature_variation)
    assert not np.array_equal(a.temperature_variation, c.temperature_variation)
    nodal = m.coords.horizontal.to_nodal(
        a.temperature_variation - x.temperature_variation)
    # 1e-6 * 250 K white noise: the nodal standard deviation is about 2.5e-4 K
    # (the spectral truncation removes the noise above the resolved waves).
    assert 1e-5 < float(jnp.std(nodal)) < 1e-3
    big = sc.perturb_initial_state(m, x, 1, amplitude=1e-5)
    assert float(jnp.std(m.coords.horizontal.to_nodal(
        big.temperature_variation - x.temperature_variation))) > 5 * float(
            jnp.std(nodal))
    # Unperturbed fields stay identical.
    np.testing.assert_array_equal(a.log_surface_pressure, x.log_surface_pressure)
    with pytest.raises(NotImplementedError, match="temperature_variation"):
        sc.perturb_initial_state(m, SimpleNamespace(), 0)


def test_build_control_kinds_and_errors(setup):
    g, vals = setup.grid, setup.binding.values
    c = sc.build_control({"kind": "forcing_offset", "field": SST}, g, vals)
    assert float(c.theta) == 0.0 and float(c.direction) == 1.0
    c = sc.build_control({"kind": "forcing_scale", "field": SST,
                          "box": [-20, 20, 0, 360]}, g, vals)
    assert float(c.theta) == 1.0 and "box" in c.description
    term = "speedy_shortwave_radiation"
    c = sc.build_control({"kind": "parameter", "term": term, "field": "absdry"},
                         g, vals)
    base = S.get_parameter(vals, term, "absdry")
    np.testing.assert_allclose(c.theta, base)
    c = sc.build_control({"kind": "parameter", "term": term, "field": "absdry",
                          "relative": True}, g, vals)
    assert float(c.theta) == 1.0
    for spec, msg in [
        ({"kind": "bogus", "field": "x"}, "control.kind must be one of"),
        ({"kind": None}, "control.kind must be one of"),
        ({"kind": "forcing_offset"}, "needs control.field"),
        ({"kind": "parameter", "field": "x"}, "needs control.term"),
        ({"kind": "parameter", "term": "nope", "field": "x"}, "Unknown term"),
        ({"kind": "parameter", "term": term, "field": "nope"}, "no parameter field"),
        ({"kind": "parameter", "term": term, "field": "absdry",
          "box": [-10, 10, 0, 10]}, "needs relative"),
        ({"kind": "forcing_offset", "field": SST, "keys": ["a"]}, "forcing_scale only"),
    ]:
        with pytest.raises(ValueError, match=msg):
            sc.build_control(spec, g, vals)


def test_parameter_scale_and_dict_forcing_scale():
    @dataclasses.dataclass
    class Params:
        scale: object = 2.0
        flag: int = 3

    values = {"t": {"params": Params(scale=jnp.asarray(2.0))}}
    mask = jnp.array([0.0, 1.0, 1.0])
    out, _ = S.parameter_scale("t", "scale", mask=mask)(1.5, values, None)
    np.testing.assert_allclose(S.get_parameter(out, "t", "scale"),
                               [2.0, 3.0, 3.0])
    out, _ = S.parameter_scale("t", "scale")(1.0, values, None)
    assert float(S.get_parameter(out, "t", "scale")) == 2.0
    with pytest.raises(ValueError, match="not a floating-point"):
        S.parameter_scale("t", "flag")(1.0, values, None)

    @dataclasses.dataclass
    class Forcing:
        emis: dict

    f = Forcing({"a": jnp.ones((2, 3)), "b": jnp.ones((2, 3))})
    ctl = S.forcing_scale_entries("emis", ["a"], mask=jnp.array([0.0, 1.0, 1.0]))
    _, f2 = ctl(3.0, {}, f)
    np.testing.assert_allclose(f2.emis["a"], [[1, 3, 3], [1, 3, 3]])
    np.testing.assert_allclose(f2.emis["b"], 1.0)
    with pytest.raises(ValueError, match="no entries \\['c'\\].*available"):
        S.forcing_scale_entries("emis", ["c"])(1.0, {}, f)
    with pytest.raises(ValueError, match="not a non-empty mapping"):
        S.forcing_scale_entries("missing", ["a"])(1.0, {}, f)


# ---------------------------------------------------------------------------
# run_check on SPEEDY T21
# ---------------------------------------------------------------------------


def _check(setup, rollout=None, **kw):
    args = dict(horizons_steps=HORIZONS, fd_step=0.5, members=3)
    args.update(kw)
    return sc.run_check(rollout or setup.rollout, setup.state, setup.carry,
                        setup.control.theta, setup.control.direction, **args)


@pytest.fixture(scope="module")
def checked(setup):
    return _check(setup)


def test_tangent_agrees_with_ensemble_finite_difference(checked):
    res = checked
    assert res.informative.all(), res.summary()
    assert res.resolved.all()
    assert res.first_nonfinite_step == -1
    assert res.failures() == []
    assert res.fd.shape == (3, 3, 3)
    np.testing.assert_allclose(res.ratio, 1.0, atol=0.2)
    # Member 0 is unperturbed: its twin (the midpoint of the +- runs) is the
    # control value up to the curvature term of order fd_step ** 2.
    np.testing.assert_allclose(res.twin[:, :, 0], res.value, rtol=1e-2)
    # The members differ by the initial-condition noise, so the twin spreads.
    assert np.all(res.twin_spread >= 0)
    assert res.tangent_growth[0] == pytest.approx(1.0)
    assert np.all(np.isfinite(res.tangent_growth))
    ds = res.to_dataset()
    assert ds.sizes["member"] == 3 and ds.sizes["horizon"] == 3
    assert "informative" in res.summary()


class _Proxy:
    """A Rollout whose ``tangent`` result is rewritten by ``edit``."""

    def __init__(self, rollout, edit):
        self._ro, self._edit = rollout, edit

    def __getattr__(self, name):
        return getattr(self._ro, name)

    def tangent(self, *a, **k):
        return self._edit(self._ro.tangent(*a, **k))


def test_a_wrong_tangent_is_flagged_not_informative(setup):
    def wrong(t):
        return dataclasses.replace(
            t, d_objective={n: 5.0 * v for n, v in t.d_objective.items()})

    res = _check(setup, rollout=_Proxy(setup.rollout, wrong))
    assert res.resolved.all() and not res.informative.any()
    assert len(res.failures()) == 9
    np.testing.assert_allclose(res.ratio, 5.0, rtol=0.2)
    assert "NOT INFORMATIVE" in res.summary()


def test_nonfinite_tangent_is_recorded_and_finite_differences_continue(setup):
    def blow_up(t):
        # What Rollout.tangent returns when it stops on a non-finite step 3:
        # the recorded horizon 2, then the stopping step 3 with a NaN tangent.
        mon = np.array(t.monitor[:3])
        mon[2, :, 2] = 1.0
        keep = [list(t.steps).index(2)]
        d = {n: np.array([v[keep[0]], np.nan]) for n, v in t.d_objective.items()}
        o = {n: np.array([v[keep[0]], v[keep[0]]])
             for n, v in t.objective.items()}
        return dataclasses.replace(
            t, steps=np.array([2, 3]), objective=o, d_objective=d, monitor=mon,
            steps_run=np.array([1, 2, 3]))

    res = _check(setup, rollout=_Proxy(setup.rollout, blow_up))
    assert res.first_nonfinite_step == 3
    assert np.isfinite(res.tangent[:, 0]).all()
    assert np.isnan(res.tangent[:, 1:]).all()
    # The finite differences were still taken at every horizon.
    assert np.isfinite(res.fd).all() and np.isfinite(res.fd_mean).all()
    assert np.isfinite(res.value).all()
    assert np.isnan(res.tangent_growth[1:]).all()
    assert len(res.failures()) == 6  # horizons 4 and 6, three objectives
    assert not res.informative[:, 1:].any()
    assert "TANGENT NON-FINITE" in res.summary()


def test_single_member_uses_a_twin_run(setup):
    res = _check(setup, members=1)
    assert res.fd.shape[2] == 1
    assert np.isfinite(res.fd_stderr).all()  # the twin estimate
    assert res.resolved.all() and res.informative.all()
    assert (res.twin_spread == 0).all()


def test_run_check_argument_errors(setup):
    for kw, msg in [({"members": 0}, "members"), ({"fd_step": 0.0}, "fd_step"),
                    ({"horizons_steps": []}, "positive"),
                    ({"horizons_steps": [0, 2]}, "positive")]:
        with pytest.raises(ValueError, match=msg):
            _check(setup, **kw)


class _MemberProxy:
    """A Rollout whose ``k``-th ``tangent`` call is rewritten by ``edit(k, t)``."""

    def __init__(self, rollout, edit):
        self._ro, self._edit, self._k = rollout, edit, 0

    def __getattr__(self, name):
        return getattr(self._ro, name)

    def tangent(self, *a, **k):
        out = self._edit(self._k, self._ro.tangent(*a, **k))
        self._k += 1
        return out


def _blow_up(t):
    # What Rollout.tangent returns when it stops on a non-finite step 3: the
    # recorded horizon 2, then the stopping step 3 with a NaN tangent.
    mon = np.array(t.monitor[:3])
    mon[2, :, 2] = 1.0
    keep = list(t.steps).index(2)
    d = {n: np.array([v[keep], np.nan]) for n, v in t.d_objective.items()}
    o = {n: np.array([v[keep], v[keep]]) for n, v in t.objective.items()}
    return dataclasses.replace(
        t, steps=np.array([2, 3]), objective=o, d_objective=d, monitor=mon,
        steps_run=np.array([1, 2, 3]))


def _scaled(t, f):
    return dataclasses.replace(
        t, d_objective={n: f * v for n, v in t.d_objective.items()})


def test_median_tangent_rejects_one_outlier_member(setup):
    proxy = _MemberProxy(setup.rollout,
                         lambda k, t: _scaled(t, 100.0) if k == 2 else t)
    res = _check(setup, rollout=proxy, tangent_members=3)
    assert res.tangent_by_member.shape == (3, 3, 3)
    assert res.informative.all() and res.resolved.all(), res.summary()
    assert (res.single_informative == 2).all()
    # The mean would be dragged out of the band by the outlier.
    mean_ratio = res.tangent_by_member.mean(axis=2) / res.fd_mean
    assert (mean_ratio > 2.0).all()
    np.testing.assert_array_equal(res.tangent,
                                  np.median(res.tangent_by_member, axis=2))
    assert "tangent: median over 3" in res.summary() and "2/3" in res.summary()


def test_nonfinite_member_is_ignored_while_a_majority_is_finite(setup):
    proxy = _MemberProxy(setup.rollout,
                         lambda k, t: _blow_up(t) if k == 1 else t)
    res = _check(setup, rollout=proxy, tangent_members=3)
    assert res.first_nonfinite_step == 3
    assert np.isnan(res.tangent_by_member[:, 1:, 1]).all()
    assert np.isfinite(res.tangent).all()
    assert res.informative.all()
    assert (res.single_informative[:, 1:] == 2).all()
    assert res.failures() == []


def test_horizon_is_nan_when_most_members_are_nonfinite(setup):
    proxy = _MemberProxy(setup.rollout,
                         lambda k, t: _blow_up(t) if k >= 1 else t)
    res = _check(setup, rollout=proxy, tangent_members=3)
    assert np.isfinite(res.tangent[:, 0]).all()
    assert np.isnan(res.tangent[:, 1:]).all()
    assert (res.single_informative[:, 1:] == 1).all()
    assert len(res.failures()) == 6
    assert "TANGENT NON-FINITE" in res.summary()
    # An exact half is a majority: two of four finite forms a median.
    proxy = _MemberProxy(setup.rollout,
                         lambda k, t: _blow_up(t) if k >= 2 else t)
    res = _check(setup, rollout=proxy, members=4, tangent_members=4)
    assert np.isfinite(res.tangent).all()


def test_one_tangent_member_is_the_single_tangent_result(setup, checked):
    res = _check(setup, tangent_members=1)
    assert res.tangent_members == 1
    for name in ("tangent", "value", "fd", "twin", "fd_mean", "fd_stderr",
                 "ratio", "resolved", "informative", "tangent_growth",
                 "tangent_growth_by_leaf"):
        np.testing.assert_array_equal(getattr(res, name),
                                      getattr(checked, name), err_msg=name)
    np.testing.assert_array_equal(res.tangent_by_member[:, :, 0], res.tangent)
    np.testing.assert_array_equal(res.single_informative,
                                  res.informative.astype(int))
    assert "k/N" not in res.summary()
    assert "tangent: median over" not in res.summary()


def test_tangent_members_run_from_each_members_own_initial_state(setup):
    res = _check(setup, members=2, tangent_members=2)
    assert np.isfinite(res.tangent_by_member).all()
    # The initial states differ by round-off-level noise, so the tangents agree
    # to float32 precision without being identical.
    assert (res.tangent_by_member[:, :, 0] != res.tangent_by_member[:, :, 1]).any()
    np.testing.assert_allclose(res.tangent_by_member[:, :, 0],
                               res.tangent_by_member[:, :, 1], rtol=0.1)
    # The median of two is their mean.
    np.testing.assert_allclose(res.tangent, res.tangent_by_member.mean(axis=2),
                               rtol=1e-12)
    assert res.tangent_growth_by_leaf.shape[1] == len(HORIZONS)
    ds = res.to_dataset()
    assert ds.sizes["tangent_member"] == 2
    assert ds.tangent_by_member.dims == ("objective", "horizon",
                                         "tangent_member")
    assert ds.single_informative.dims == ("objective", "horizon")
    assert ds.attrs["tangent_members"] == 2


def test_tangent_members_argument_errors(setup):
    for tm, members in [(0, 3), (4, 3), (2, 1)]:
        with pytest.raises(ValueError, match="tangent_members"):
            _check(setup, members=members, tangent_members=tm)


def test_perturb_hook_replaces_the_default_ensemble(setup):
    calls = []

    def perturb(x, seed):
        calls.append(seed)
        return sc.perturb_initial_state(setup.model, x, seed, amplitude=1e-7)

    res = _check(setup, members=2, perturb=perturb, seed=10)
    assert calls == [11]
    assert res.fd.shape[2] == 2


# ---------------------------------------------------------------------------
# The Hydra door
# ---------------------------------------------------------------------------


def _compose(overrides):
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        return compose(config_name="config", overrides=overrides)


def _door_cfg(tmp_path, *overrides):
    # SPEEDY T21 with the default aquaplanet; the named configurations target
    # ECHAM/JAM presets, so the objectives are replaced by SPEEDY carry entries
    # and the horizons by a few 30-minute steps. One tangent on two
    # finite-difference members keeps the door tests short; the named
    # configuration's own ensemble sizes are for a week on an ECHAM host.
    cfg = _compose([
        "grid.spectral_truncation=21", "run=sensitivity", "run.time_step=30",
        "sensitivity=sst-offset", f"run.output={tmp_path / 'check.nc'}",
        "sensitivity.finite_difference.members=2",
        "sensitivity.tangent.members=1",
        "sensitivity.finite_difference.step=0.5", *overrides])
    OmegaConf.update(cfg, "sensitivity.objectives", SPEEDY_OBJECTIVES,
                     merge=False)
    OmegaConf.update(cfg, "sensitivity.horizons_days",
                     [2 * 1800 / 86400, 4 * 1800 / 86400])
    return cfg


@pytest.fixture(scope="module")
def door_model():
    cfg = _compose(["grid.spectral_truncation=21", "run=sensitivity",
                    "run.time_step=30"])
    return runners.build_model(cfg)


def test_door_runs_the_check_and_writes_the_dataset(door_model, tmp_path, caplog):
    cfg = _door_cfg(tmp_path)
    with caplog.at_level("INFO", logger="jcm.runners"):
        res = runners.run(cfg, door_model)
    assert isinstance(res, sc.SensitivityCheckResult)
    assert res.informative.all(), res.summary()
    ds = xr.open_dataset(tmp_path / "check.nc")
    assert set(ds.dims) >= {"objective", "horizon", "member"}
    assert list(ds.objective.values) == sorted(s["name"] for s in SPEEDY_OBJECTIVES)
    np.testing.assert_allclose(ds.tangent.values, res.tangent)
    assert ds.informative.values.all()
    assert "informative" in caplog.text  # the summary table reached the log
    ds.close()


def test_door_reads_the_tangent_member_count(door_model, tmp_path, monkeypatch):
    seen = {}

    def fake(*a, **k):
        seen.update(k)
        return _result(tangent_members=k["tangent_members"])

    monkeypatch.setattr(sc, "run_check", fake)
    runners.run(_door_cfg(tmp_path), door_model)
    assert seen["tangent_members"] == 1
    runners.run(_door_cfg(tmp_path, "sensitivity.tangent.members=2"),
                door_model)
    assert seen["tangent_members"] == 2 and seen["members"] == 2
    for bad in (0, 3):
        with pytest.raises(ValueError, match="sensitivity.tangent.members"):
            runners.run(_door_cfg(tmp_path, f"sensitivity.tangent.members={bad}"),
                        door_model)


def test_door_enforce_raises_on_a_failing_check(door_model, tmp_path, monkeypatch):
    bad = _result(tangent_scale=5.0)
    monkeypatch.setattr(sc, "run_check", lambda *a, **k: bad)
    cfg = _door_cfg(tmp_path, "sensitivity.acceptance.enforce=true")
    with pytest.raises(ValueError, match="acceptance.enforce.*a at day"):
        runners.run(cfg, door_model)
    # The data is written before the acceptance test, so a failing run keeps it.
    assert (tmp_path / "check.nc").exists()
    # Without enforce the same result is returned, not raised.
    cfg = _door_cfg(tmp_path)
    assert runners.run(cfg, door_model) is bad


def test_door_enforce_ignores_an_unenforced_failure(door_model, tmp_path,
                                                    monkeypatch, caplog):
    monkeypatch.setattr(sc, "run_check", lambda *a, **k: _unenforced())
    cfg = _door_cfg(tmp_path, "sensitivity.acceptance.enforce=true")
    with caplog.at_level("INFO", logger="jcm.runners"):
        runners.run(cfg, door_model)  # only objective a fails, and it is exempt
    assert "not enforced (known gap): a at day" in caplog.text
    # The same failure on an enforced objective raises.
    bad = _unenforced()
    bad.enforced = np.array([True, True])
    monkeypatch.setattr(sc, "run_check", lambda *a, **k: bad)
    with pytest.raises(ValueError, match="a at day"):
        runners.run(cfg, door_model)


def test_door_passes_the_enforcement_of_the_specs(door_model, tmp_path,
                                                  monkeypatch):
    seen = {}

    def fake(*a, **k):
        seen.update(k)
        return _result()

    monkeypatch.setattr(sc, "run_check", fake)
    cfg = _door_cfg(tmp_path)
    first = SPEEDY_OBJECTIVES[0]["name"]
    OmegaConf.update(cfg, "sensitivity.objectives",
                     [{**SPEEDY_OBJECTIVES[0], "enforce": False,
                       "known_gap": "#1 reason"}, *SPEEDY_OBJECTIVES[1:]],
                     merge=False)
    runners.run(cfg, door_model)
    assert seen["enforce"][first] is False
    assert seen["known_gaps"][first] == "#1 reason"
    assert all(v for n, v in seen["enforce"].items() if n != first)


def test_door_enforce_raises_on_a_nonfinite_tangent(door_model, tmp_path,
                                                    monkeypatch):
    monkeypatch.setattr(sc, "run_check",
                        lambda *a, **k: _result(nan_at=(1, 0)))
    cfg = _door_cfg(tmp_path, "sensitivity.acceptance.enforce=true")
    with pytest.raises(ValueError, match="b at day"):
        runners.run(cfg, door_model)


def test_door_rejects_incomplete_or_unusable_configs(door_model, tmp_path):
    cfg = _compose(["run=sensitivity"])
    with pytest.raises(ValueError, match="needs the sensitivity config group"):
        runners.run(cfg, door_model)
    cfg = _door_cfg(tmp_path)
    OmegaConf.update(cfg, "sensitivity.horizons_days", [0.0123])
    with pytest.raises(ValueError, match="whole number"):
        runners.run(cfg, door_model)
    cfg = _door_cfg(tmp_path)
    OmegaConf.update(cfg, "sensitivity.horizons_days", [])
    with pytest.raises(ValueError, match="horizons_days is empty"):
        runners.run(cfg, door_model)
    cfg = _door_cfg(tmp_path)
    OmegaConf.update(cfg, "sensitivity.objectives", [], merge=False)
    with pytest.raises(ValueError, match="No objectives"):
        runners.run(cfg, door_model)
    cfg = _door_cfg(tmp_path)
    OmegaConf.update(cfg, "sensitivity.control.kind", "bogus")
    with pytest.raises(ValueError, match="control.kind must be one of"):
        runners.run(cfg, door_model)
    cfg = _door_cfg(tmp_path)
    OmegaConf.update(cfg, "sensitivity.control.field", None)
    with pytest.raises(ValueError, match="needs control.field"):
        runners.run(cfg, door_model)
    cfg = _door_cfg(tmp_path)
    OmegaConf.update(cfg, "sensitivity.fixed_meteorology.keep_terms", ["nope"])
    with pytest.raises(ValueError, match="Unknown terms"):
        runners.run(cfg, door_model)
    cfg = _compose(["run.mode=nope"])
    with pytest.raises(ValueError, match="'sensitivity'"):
        runners.run(cfg, door_model)


def test_door_ignores_run_integration_knobs_and_resolves_the_output_path(
        door_model, tmp_path, monkeypatch):
    # A host preset's run.chunk_days / total_time play no part in this mode.
    monkeypatch.setattr(sc, "run_check", lambda *a, **k: _result())
    cfg = _door_cfg(tmp_path, "run.chunk_days=1", "run.total_time=30")
    assert isinstance(runners.run(cfg, door_model), sc.SensitivityCheckResult)
    # save_predictions treats the result as already persisted.
    runners.save_predictions(_result(), tmp_path / "unused.nc")
    assert not (tmp_path / "unused.nc").exists()


# ---------------------------------------------------------------------------
# The named configurations
# ---------------------------------------------------------------------------

NAMED = {
    # file -> intended preset
    "sst-offset": "t63-echam-2m",
    "convection-parameter": "t63-echam-2m",
    "cloud-parameter": "t63-echam-2m",
    "seasalt-emission-scale": "t63-echam-jam",
    "so2-emission-scale": "t63-echam-jam",
}


def test_every_named_configuration_is_tested():
    files = {p.stem for p in (Path(CONFIG_DIR) / "sensitivity").glob("*.yaml")}
    assert files == set(NAMED) | {"default"}


@pytest.mark.parametrize("name, preset", sorted(NAMED.items()))
def test_named_configuration_composes_and_is_well_formed(name, preset):
    cfg = _compose([f"+configuration={preset}", "run=sensitivity",
                    f"sensitivity={name}"])
    assert cfg.run.mode == "sensitivity"
    s = OmegaConf.to_container(cfg.sensitivity, resolve=True)
    assert s["control"]["kind"] in sc.CONTROL_KINDS
    assert s["control"]["field"]
    assert s["horizons_days"] == [1, 3, 5, 7]
    assert s["finite_difference"]["step"] > 0
    assert s["acceptance"]["enforce"] is False
    # The aerosol controls are read at fixed meteorology with every term kept,
    # as a median over three trajectories; the two-moment ones are the full
    # derivative, as a median over six.
    aerosol = preset == "t63-echam-jam"
    assert s["fixed_meteorology"]["keep_terms"] == ("all" if aerosol else None)
    assert bool(s["fixed_meteorology"]["keep_tracers"]) is aerosol
    assert s["fixed_meteorology"]["close_coupled_tracers"] is True
    assert s["tangent"]["members"] == (3 if aerosol else 6)
    assert s["tangent"]["members"] <= s["finite_difference"]["members"]
    # Every exemption names its reason, and at least one objective is enforced.
    enforce, gaps = sc.objective_enforcement(s["objectives"])
    assert any(enforce.values())
    assert {n for n, gap in gaps.items() if gap} == {
        n for n, on in enforce.items() if not on}
    names = [o["name"] for o in s["objectives"]]
    assert names and len(names) == len(set(names))
    for o in s["objectives"]:
        assert o["kind"] in sc.OBJECTIVE_KINDS
        assert {"carry_mean": "path", "tracer_burden": "tracers"}.get(
            o["kind"], "name") in o
    if s["control"]["kind"] == "parameter":
        assert s["control"]["term"] and s["control"]["relative"] is True
    for key in ("box",):
        for spec in [s["control"], *s["objectives"]]:
            if spec.get(key) is not None:
                assert len(spec[key]) == 4


def test_sensitivity_run_mode_composes_the_group_without_a_control():
    cfg = _compose(["run=sensitivity"])
    assert cfg.sensitivity.control.kind is None
    assert cfg.sensitivity.objectives == []
    assert "sensitivity" not in cfg.run


@pytest.mark.parametrize("overrides", [
    [], ["+configuration=t63-echam-2m"], ["run=longrun"]])
def test_ordinary_composed_configs_carry_no_sensitivity_key(overrides):
    assert "sensitivity" not in _compose(overrides)


def test_forcing_window_comes_from_the_longest_horizon_not_total_time():
    dt = 1800
    steps = runners._sensitivity_steps([1.0, 30.0, 3.0], dt)
    assert steps == [48, 1440, 144]
    start = 946684800.0
    model = SimpleNamespace(
        start_time=SimpleNamespace(delta=SimpleNamespace(
            days=int(start // 86400), seconds=int(start % 86400))),
        dt_si=SimpleNamespace(m=dt))
    assert runners._sensitivity_run_window(model, steps) == (
        start, start + 30 * 86400.0)
    cfg = _compose(["run=sensitivity", "run.total_time=10 days"])
    before = OmegaConf.to_container(cfg, resolve=True)
    runners._sensitivity_run_window(model, steps)
    assert OmegaConf.to_container(cfg, resolve=True) == before


def test_build_run_forcing_checks_the_window_it_is_given(monkeypatch):
    seen = {}
    monkeypatch.setattr(runners, "build_forcing", lambda *a, **k: object())
    monkeypatch.setattr(runners, "_maybe_attach_nudging_target",
                        lambda forcing, cfg, model: forcing)
    monkeypatch.setattr(runners, "guard_emulator_ghg_forcing", lambda *a: None)
    monkeypatch.setattr(runners, "warn_on_config_traps", lambda *a, **k: None)
    monkeypatch.setattr(
        runners, "validate_run_forcing",
        lambda physics, forcing, run_window: seen.setdefault("w", run_window))
    monkeypatch.setattr(runners, "configured_run_window",
                        lambda cfg, model: "configured")
    model = SimpleNamespace(coords=None, physics=None)
    runners.build_run_forcing(None, model, run_window=(1.0, 2.0))
    assert seen["w"] == (1.0, 2.0)
    seen.clear()
    runners.build_run_forcing(None, model)
    assert seen["w"] == "configured"


@pytest.mark.parametrize("name", ["convection-parameter", "cloud-parameter"])
def test_parameter_controls_address_real_terms_of_the_preset(name):
    cfg = _compose(["+configuration=t63-echam-2m", "run=sensitivity",
                    f"sensitivity={name}"])
    physics = runners.build_physics(cfg, runners.build_coords(cfg))
    binding = S.split_parameters(physics)
    ctl = cfg.sensitivity.control
    base = S.get_parameter(binding.values, ctl.term, ctl.field)
    assert np.ndim(base) == 0 and float(base) > 0


@pytest.mark.requires_extra("m7")
@pytest.mark.parametrize("name", ["seasalt-emission-scale", "so2-emission-scale"])
def test_aerosol_configurations_keep_tracers_of_the_preset(name):
    """The kept tracers exist in the preset's composition, and the modal

    microphysics closes them to its whole population.
    """
    cfg = _compose(["+configuration=t63-echam-jam", "run=sensitivity",
                    f"sensitivity={name}"])
    physics = runners.build_physics(cfg, runners.build_coords(cfg))
    tracers = {spec.name for spec in physics.required_tracers()}
    keep = tuple(cfg.sensitivity.fixed_meteorology.keep_tracers)
    assert keep and set(keep) <= tracers
    closed = S._close_coupled_tracers(
        physics.terms, [t.name for t in physics.terms], keep, tracers)
    assert {"n_ci", "m_du_ci", "g_h2so4", "m_bc_ks"} <= set(closed)
    assert set(keep) <= set(closed) <= tracers


def test_seasalt_scale_is_a_differentiable_parameter_of_the_term():
    from jcm.physics.aerosol.jam.emissions.seasalt import SeaSaltEmissions

    cfg = _compose(["+configuration=t63-echam-jam", "run=sensitivity",
                    "sensitivity=seasalt-emission-scale"])
    ctl = cfg.sensitivity.control
    term = SeaSaltEmissions()
    assert term.name == ctl.term
    values = {term.name: {"params": term.params.get_value()}}
    assert float(S.get_parameter(values, ctl.term, ctl.field)) > 0
    out, _ = S.parameter_scale(ctl.term, ctl.field,
                               mask=np.ones(8, np.float32))(1.01, values, None)
    assert np.shape(S.get_parameter(out, ctl.term, ctl.field)) == (8,)


def test_parameter_control_on_a_detached_term_is_refused():
    spec = {"kind": "parameter", "term": "toy_a", "field": "k"}
    sc.require_live_control(spec, ("toy_b",))
    sc.require_live_control({"kind": "forcing_offset", "field": "sst"}, ("toy_a",))
    with pytest.raises(ValueError, match="identically zero"):
        sc.require_live_control(spec, ("toy_a", "toy_b"))


# ---------------------------------------------------------------------------
# The finite difference with the meteorology pinned
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pinned_setup(setup):
    """Return the SPEEDY setup with the between-step cut and its pin (nothing kept).

    With no tracer kept the SST reaches the objectives only through the
    within-step paths, which the cut tangent and the pinned difference share.
    """
    physics, detach, detach_c = S.fixed_meteorology(
        setup.model, keep_terms="all", keep_tracers=())
    pin, pin_c = S.pin_meteorology(setup.model, keep_tracers=())
    rollout = S.Rollout(setup.model, setup.forcing, controls=setup.control.fn,
                        objective=setup.objective, physics=physics,
                        detach_state=detach, detach_carry=detach_c,
                        pin_state=pin, pin_carry=pin_c)
    return SimpleNamespace(**{**vars(setup), "rollout": rollout})


@pytest.fixture(scope="module")
def checked_fixed(pinned_setup):
    return _check(pinned_setup, fd_meteorology="fixed")


def test_fixed_reference_is_recorded_and_the_cut_tangent_is_informative(
        checked_fixed):
    res = checked_fixed
    assert res.fd_meteorology == "fixed"
    assert res.to_dataset().attrs["fd_meteorology"] == "fixed"
    assert "pinned to the unperturbed run" in res.summary()
    # The latent heat flux of the last step responds to the SST within that
    # step, a path the cut keeps: tangent and pinned difference agree.
    for name in ("lhf_global", "lhf_tropics"):
        i = res.objectives.index(name)
        assert res.informative[i].all(), res.summary()
        np.testing.assert_allclose(res.ratio[i], 1.0, atol=0.05)
    # The pair shares its meteorology exactly, so the members agree closely.
    i = res.objectives.index("lhf_global")
    assert np.all(res.fd_stderr[i] < 0.05 * np.abs(res.fd_mean[i]))


def test_fixed_reference_leaves_out_the_response_through_the_meteorology(
        pinned_setup, checked_fixed):
    # The column water vapour responds to the SST only through the
    # meteorology (the state is pinned and the cut removes the same path from
    # the tangent): the pinned difference is zero where the free one is not.
    free = _check(pinned_setup, fd_meteorology="free")
    i = free.objectives.index("cwv_global")
    assert np.all(np.abs(free.fd_mean[i]) > 0.0)
    assert np.all(np.abs(checked_fixed.fd_mean[i])
                  < 1e-3 * np.abs(free.fd_mean[i]))
    assert free.fd_meteorology == "free"
    assert "free-running" in free.summary()
    assert free.to_dataset().attrs["fd_meteorology"] == "free"


def test_free_reference_is_the_default_and_unchanged(setup, checked):
    # The default is the free finite difference, and naming it changes nothing.
    explicit = _check(setup, fd_meteorology="free")
    assert checked.fd_meteorology == "free"
    for field in ("fd", "twin", "tangent", "ratio"):
        np.testing.assert_array_equal(getattr(checked, field),
                                      getattr(explicit, field))


def test_fixed_reference_argument_errors(setup):
    with pytest.raises(ValueError, match="fd_meteorology must be one of"):
        _check(setup, fd_meteorology="pinned")
    with pytest.raises(ValueError, match="pin_meteorology"):
        _check(setup, fd_meteorology="fixed")  # a rollout without pin functions
    with pytest.raises(ValueError, match="fd_meteorology must be one of"):
        dataclasses.replace(_result(), fd_meteorology="pinned")


def test_door_passes_the_reference_choice_to_the_check(door_model, tmp_path,
                                                       monkeypatch):
    seen = {}

    def fake(*a, **k):
        seen["rollout"] = a[0]
        seen.update(k)
        return _result()

    monkeypatch.setattr(sc, "run_check", fake)
    runners.run(_door_cfg(tmp_path), door_model)
    assert seen["fd_meteorology"] == "free"
    assert seen["rollout"]._pin_state is None
    runners.run(_door_cfg(
        tmp_path, "sensitivity.finite_difference.meteorology=fixed",
        "sensitivity.fixed_meteorology.keep_terms=all",
        "sensitivity.fixed_meteorology.keep_tracers=[specific_humidity]"),
        door_model)
    assert seen["fd_meteorology"] == "fixed"
    assert seen["rollout"]._pin_state is not None
    assert seen["rollout"]._pin_carry is not None


def test_door_rejects_the_pinned_reference_without_the_cut_of_every_term(
        door_model, tmp_path):
    fixed = "sensitivity.finite_difference.meteorology=fixed"
    with pytest.raises(ValueError, match="fixed_meteorology.keep_terms=all"):
        runners.run(_door_cfg(tmp_path, fixed), door_model)
    with pytest.raises(ValueError, match="fixed_meteorology.keep_terms=all"):
        runners.run(_door_cfg(
            tmp_path, fixed,
            "sensitivity.fixed_meteorology.keep_terms=[speedy_convection]"),
            door_model)
    keep = "sensitivity.fixed_meteorology.keep_terms=all"
    with pytest.raises(ValueError, match="keep_tracers"):
        runners.run(_door_cfg(tmp_path, fixed, keep), door_model)
    with pytest.raises(ValueError, match="finite_difference.members >= 2"):
        runners.run(_door_cfg(
            tmp_path, fixed, keep, "sensitivity.finite_difference.members=1",
            "sensitivity.fixed_meteorology.keep_tracers=[specific_humidity]"),
            door_model)
    with pytest.raises(ValueError, match="finite_difference.meteorology must"):
        runners.run(_door_cfg(
            tmp_path, "sensitivity.finite_difference.meteorology=other"),
            door_model)


def test_door_runs_the_pinned_reference_end_to_end(door_model, tmp_path):
    cfg = _door_cfg(tmp_path,
                    "sensitivity.finite_difference.meteorology=fixed",
                    "sensitivity.fixed_meteorology.keep_terms=all",
                    "sensitivity.fixed_meteorology.keep_tracers=[specific_humidity]")
    res = runners.run(cfg, door_model)
    assert res.fd_meteorology == "fixed"
    ds = xr.open_dataset(tmp_path / "check.nc")
    assert ds.attrs["fd_meteorology"] == "fixed"
    ds.close()


def test_door_takes_a_list_of_every_term_as_all(door_model, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(sc, "run_check", lambda *a, **k: seen.update(
        pin=a[0]._pin_state) or _result())
    names = [t.name for t in door_model.physics.terms]
    runners.run(_door_cfg(
        tmp_path, "sensitivity.finite_difference.meteorology=fixed",
        f"sensitivity.fixed_meteorology.keep_terms=[{','.join(names)}]",
        "sensitivity.fixed_meteorology.keep_tracers=[specific_humidity]"),
        door_model)
    assert seen["pin"] is not None


def test_fixed_reference_needs_two_members(pinned_setup):
    with pytest.raises(ValueError, match="at least 2 members.*free-running twin"):
        _check(pinned_setup, fd_meteorology="fixed", members=1)


def test_fixed_verdict_is_paired_per_member(pinned_setup):
    res = _check(pinned_setup, fd_meteorology="fixed", members=3,
                 tangent_members=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        paired = res.tangent_by_member / res.fd[:, :, :2]
    np.testing.assert_allclose(res.ratio, np.median(paired, axis=2))
    # The same rule as verdict, applied to the paired ratio.
    expect = (res.resolved & (res.ratio >= 1 / res.factor)
              & (res.ratio <= res.factor))
    np.testing.assert_array_equal(res.informative, expect)
    for k in range(2):
        np.testing.assert_array_equal(
            sc._within_band(res.resolved, paired[:, :, k], 1.0, res.factor),
            sc._within_band(res.resolved, res.tangent_by_member[:, :, k],
                            res.fd[:, :, k], res.factor))
    assert res.single_informative.max() <= 2
    # Not the ratio against the member mean (the free arithmetic).
    assert not np.array_equal(res.ratio, res.tangent / res.fd_mean)


def test_fixed_reference_reports_the_step_size_diagnostic(
        pinned_setup, checked_fixed, checked):
    i = checked_fixed.objectives.index("lhf_global")
    nl = checked_fixed.fd_nonlinearity
    assert nl.shape == checked_fixed.tangent.shape
    assert np.all(np.isfinite(nl[i])) and np.all(nl[i] >= 0)
    ds = checked_fixed.to_dataset()
    assert "second difference over the first" in ds.fd_nonlinearity.attrs["long_name"]
    assert "nonlin" in checked_fixed.summary()
    # Free mode has no run at the unperturbed control.
    assert np.all(np.isnan(checked.fd_nonlinearity))
    assert "nonlin" not in checked.summary()


def test_fixed_reference_warns_about_an_objective_that_cannot_respond(
        pinned_setup, caplog):
    with caplog.at_level("WARNING", logger="jcm.sensitivity_check"):
        res = _check(pinned_setup, fd_meteorology="fixed")
    i = res.objectives.index("cwv_global")
    assert np.all(res.fd[i] == 0.0)
    assert "cwv_global does not depend on the kept tracers" in caplog.text
    assert "lhf_global does not depend" not in caplog.text
