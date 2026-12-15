"""Tests for :mod:`jcm.sensitivity` on a SPEEDY T21 model, a handful of steps."""
import dataclasses

import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
import pytest
from flax import nnx

from jcm import sensitivity as S
from jcm.date import DateData
from jcm.forcing import TimeSeries, default_forcing
from jcm.model import Model
from jcm.physics.speedy.params import Parameters
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.speedy.speedy_terms import speedy_physics

N_STEPS = 7
SEGMENT = 3
LOSS_STEPS = (3, 5, 7)
ABSORB = ("speedy_shortwave_radiation", "absdry")  # sw_params, one of two Params
SST = "sea_surface_temperature"


def _coords():
    return get_speedy_coords(layers=8, spectral_truncation=21)


def _rand_like(tree, rng, scale):
    return jax.tree_util.tree_map(
        lambda a: (jnp.asarray(rng.standard_normal(np.shape(a)) * scale,
                               jnp.asarray(a).dtype)
                   if S._is_float(a) else a), tree)


def _vdot(a, b):
    """Inner product over the float leaves of two trees (float0 leaves skipped)."""
    return float(sum(
        jnp.sum(x.astype(jnp.float32) * y.astype(jnp.float32))
        for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b))
        if S._is_float(x) and S._is_float(y)))


@pytest.fixture(scope="module")
def setup():
    model = Model(coords=_coords())
    forcing = default_forcing(model.coords.horizontal)
    state, carry = model.bootstrap_state()
    rng = np.random.default_rng(0)
    wt = jnp.asarray(rng.standard_normal(state.temperature_variation.shape),
                     state.temperature_variation.dtype)
    wp = jnp.asarray(rng.standard_normal(state.log_surface_pressure.shape),
                     state.log_surface_pressure.dtype)

    def linear(x, c):
        return (jnp.sum(wt * x.temperature_variation)
                + jnp.sum(wp * x.log_surface_pressure))

    controls = S.combine_controls(
        S.parameter_control(*ABSORB), S.forcing_offset(SST))
    binding = S.split_parameters(model.physics)
    theta = (jnp.asarray(S.get_parameter(binding.values, *ABSORB), jnp.float32),
             jnp.float32(0.0))

    qprev = carry["_prev_step"]["specific_humidity"]
    wc = jnp.asarray(rng.standard_normal(qprev.shape), qprev.dtype)

    def carry_linear(x, c):
        return jnp.sum(wc * c["_prev_step"]["specific_humidity"])

    def objective(x, c):
        # "L" is linear in the state and "C" in the carry (transpose tests);
        # "zm" is a smooth global sum that a finite difference resolves in
        # float32.
        return {"L": linear(x, c), "C": carry_linear(x, c),
                "zm": jnp.sum(x.temperature_variation[:, 0, :])}

    rollout = S.Rollout(model, forcing, controls=controls, objective=objective)
    return dict(model=model, forcing=forcing, state=state, carry=carry,
                binding=binding, theta=theta, rollout=rollout, linear=linear,
                carry_linear=carry_linear,
                rng=rng)


# ---------------------------------------------------------------------------
# step_function and parameter binding
# ---------------------------------------------------------------------------


def _date(model, j=0):
    return DateData(
        model.start_time + jdt.Timedelta(seconds=jnp.int32(j * int(model.dt_si.m))),
        jnp.int32(j), int(model.dt_si.m))


def _same(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(
        np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def test_step_function_uses_the_given_physics_and_defaults_to_the_models(setup):
    m, f = setup["model"], setup["forcing"]
    args = (setup["state"], setup["carry"], _date(m))
    default = jax.jit(m.step_function(f))(*args)
    explicit = jax.jit(m.step_function(f, physics=m.physics))(*args)
    assert _same(default, explicit)
    p = dataclasses.replace(
        Parameters.default(),
        shortwave_radiation=dataclasses.replace(
            Parameters.default().shortwave_radiation, absdry=jnp.float32(0.3)))
    other = speedy_physics(parameters=p)
    other.cache_coords(m.coords)
    changed = jax.jit(m.step_function(f, physics=other))(*args)
    assert not _same(default, changed)


def test_bound_physics_with_identical_values_reproduces_the_step_bit_for_bit(setup):
    m, f, binding = setup["model"], setup["forcing"], setup["binding"]
    bound = binding.bind(binding.values)
    assert bound is not m.physics
    assert all(a is not b for a, b in zip(bound.terms, m.physics.terms))
    ref = jax.jit(m.step_function(f))(setup["state"], setup["carry"], _date(m))
    got = jax.jit(m.step_function(f, physics=bound))(
        setup["state"], setup["carry"], _date(m))
    assert _same(ref, got)


def test_bind_keeps_the_composition_state(setup):
    m, binding = setup["model"], setup["binding"]
    bound = binding.bind(binding.values)
    assert bound.vectorize_columns == m.physics.vectorize_columns
    assert bound.dt_seconds == m.physics.dt_seconds
    assert [t.name for t in bound.terms] == [t.name for t in m.physics.terms]
    ref = nnx.to_flat_state(nnx.state(m.physics))
    got = nnx.to_flat_state(nnx.state(bound))
    assert [p for p, _ in ref] == [p for p, _ in got]
    assert _same([v.get_value() for _, v in ref], [v.get_value() for _, v in got])


def test_values_are_addressed_by_term_and_attribute(setup):
    values = setup["binding"].values
    # Several nnx.Param attributes on one term are listed by attribute name.
    assert set(values["speedy_shortwave_radiation"]) == {
        "mod_radcon_params", "sw_params"}
    # ``absdry`` lives in sw_params only, so the attribute is inferred.
    assert float(S.get_parameter(values, *ABSORB)) == pytest.approx(0.033)
    new = S.set_parameter(values, *ABSORB, 0.05)
    assert S.get_parameter(new, *ABSORB) == 0.05
    assert float(S.get_parameter(values, *ABSORB)) == pytest.approx(0.033)
    rebound = setup["binding"].bind(new)
    sw = next(t for t in rebound.terms if t.name == ABSORB[0])
    assert float(sw.sw_params.get_value().absdry) == 0.05


def test_parameter_address_errors(setup):
    values = setup["binding"].values
    with pytest.raises(ValueError, match="Unknown term"):
        S.get_parameter(values, "nope", "x")
    with pytest.raises(ValueError, match="no parameter field"):
        S.get_parameter(values, "speedy_convection", "nope")
    with pytest.raises(ValueError, match="no parameter attribute"):
        S.get_parameter(values, "speedy_convection", "trcnv", attribute="x")
    conv = Parameters.default().convection
    ambiguous = {"t": {"a": conv, "b": conv}}
    with pytest.raises(ValueError, match="ambiguous"):
        S.get_parameter(ambiguous, "t", "trcnv")
    assert S.get_parameter(ambiguous, "t", "trcnv", attribute="b") == 6.0


def test_split_rejects_duplicate_term_names():
    physics = speedy_physics()
    physics.terms[1].name = physics.terms[0].name
    with pytest.raises(ValueError, match="unique"):
        S.split_parameters(physics)


def test_bind_requires_every_parameter(setup):
    values = dict(setup["binding"].values)
    values.pop("speedy_convection")
    with pytest.raises(ValueError, match="no entry"):
        setup["binding"].bind(values)


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------


def test_forcing_controls_apply_to_plain_and_time_series_fields(setup):
    forcing = setup["forcing"]
    sst = forcing.sea_surface_temperature
    mask = jnp.zeros(sst.shape[-2:]).at[0, :].set(1.0)
    _, f = S.forcing_offset(SST, mask)(2.0, {}, forcing)
    np.testing.assert_allclose(
        np.asarray(f.sea_surface_temperature - sst),
        2.0 * np.broadcast_to(np.asarray(mask), sst.shape), rtol=1e-6)
    _, f = S.forcing_scale(SST, mask)(1.5, {}, forcing)
    np.testing.assert_allclose(
        np.asarray(f.sea_surface_temperature),
        np.asarray(sst) * (1.0 + 0.5 * np.asarray(mask)), rtol=1e-6)
    _, same = S.forcing_scale(SST)(1.0, {}, forcing)
    np.testing.assert_array_equal(np.asarray(same.sea_surface_temperature),
                                  np.asarray(sst))

    # A TimeSeries leaf is modified in its values, at every time.
    ts = TimeSeries(values=jnp.stack([sst, sst + 1.0]),
                    times=jdt.to_datetime(
                        np.array(["2000-01-01", "2000-02-01"],
                                 dtype="datetime64[s]")),
                    align_mode=jnp.int32(0))
    f_ts = dataclasses.replace(forcing, sea_surface_temperature=ts)
    _, out = S.forcing_offset(SST, mask)(1.0, {}, f_ts)
    got = out.sea_surface_temperature
    assert isinstance(got, TimeSeries)
    np.testing.assert_allclose(np.asarray(got.values - ts.values),
                               np.broadcast_to(np.asarray(mask), got.values.shape))
    with pytest.raises(ValueError, match="no field"):
        S.forcing_offset("nope")(1.0, {}, forcing)


def test_parameter_control_rejects_non_float_and_combine_checks_theta(setup):
    values = {"t": {"a": dataclasses.replace(Parameters.default().convection,
                                             psmin=3)}}
    with pytest.raises(ValueError, match="floating"):
        S.parameter_control("t", "psmin")(1.0, values, None)
    ctl = S.combine_controls(S.forcing_offset(SST), S.forcing_scale(SST))
    with pytest.raises(ValueError, match="tuple of 2"):
        ctl((1.0,), {}, setup["forcing"])


def test_rollout_argument_errors(setup):
    ro, st, ca = setup["rollout"], setup["state"], setup["carry"]
    with pytest.raises(ValueError, match="pass theta"):
        ro.primal(st, ca, n_steps=1)
    with pytest.raises(ValueError, match="record_steps"):
        ro.primal(st, ca, setup["theta"], n_steps=2, record_steps=[3])
    plain = S.Rollout(setup["model"], setup["forcing"])
    with pytest.raises(ValueError, match="no controls"):
        plain.primal(st, ca, setup["theta"], n_steps=1)


# ---------------------------------------------------------------------------
# Rollout: primal, stale-value guard, tangent against finite differences
# ---------------------------------------------------------------------------


def _scratch_primal(model, forcing, state, carry, n):
    """Plain jitted step loop on ``model`` (no Rollout)."""
    step = jax.jit(model.step_function(forcing))
    x, c = state, carry
    for j in range(n):
        x, c = step(x, c, _date(model, j))
    return x, c


def test_new_theta_on_the_same_rollout_is_used(setup):
    """A changed ``theta`` reaches the computation: a model built from scratch
    with the same parameter values and forcing agrees.
    """
    ro, st, ca = setup["rollout"], setup["state"], setup["carry"]
    theta0 = setup["theta"]
    theta1 = (jnp.float32(0.05), jnp.float32(1.5))
    n = 3
    r0 = ro.primal(st, ca, theta0, n_steps=n)
    r1 = ro.primal(st, ca, theta1, n_steps=n)
    back = ro.primal(st, ca, theta0, n_steps=n)
    assert r0.objective["L"][0] != r1.objective["L"][0]
    np.testing.assert_array_equal(r0.objective["L"], back.objective["L"])

    p = Parameters.default()
    p = dataclasses.replace(
        p,
        shortwave_radiation=dataclasses.replace(
            p.shortwave_radiation, absdry=jnp.float32(0.05)))
    fresh = Model(coords=_coords(), physics=speedy_physics(parameters=p))
    f = setup["forcing"]
    f1 = dataclasses.replace(
        f, sea_surface_temperature=f.sea_surface_temperature + 1.5)
    x, c = _scratch_primal(fresh, f1, st, ca, n)
    np.testing.assert_allclose(float(setup["linear"](x, c)),
                               r1.objective["L"][0], rtol=1e-5)


@pytest.mark.parametrize("index, eps", [(0, 5e-3), (1, 1.0)])
def test_tangent_matches_central_difference_of_primal(setup, index, eps):
    """``jvp`` w.r.t. a parameter (dry-air shortwave absorptivity) and a forcing
    offset (SST) against a central difference of ``primal``.
    """
    ro, st, ca, th = setup["rollout"], setup["state"], setup["carry"], setup["theta"]
    n = 4
    dth = tuple(jnp.float32(1.0 if i == index else 0.0) for i in range(2))
    tan = ro.tangent(st, ca, th, dtheta=dth, n_steps=n)

    def at(sign):
        t = tuple(v + sign * eps if i == index else v for i, v in enumerate(th))
        return ro.primal(st, ca, t, n_steps=n).objective["zm"][0]

    fd = (at(1) - at(-1)) / (2 * eps)
    assert tan.first_nonfinite_step() is None
    assert abs(fd) > 0
    np.testing.assert_allclose(tan.d_objective["zm"][0], fd, rtol=1e-2)


# ---------------------------------------------------------------------------
# Transpose consistency: adjoint against tangent
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name, key", [("L", "linear"), ("C", "carry_linear")])
def test_adjoint_is_the_transpose_of_the_tangent(setup, name, key):
    """<grad, d> from the adjoint equals the tangent's directional derivative of
    the summed loss, over several segments, for parameter, forcing,
    initial-state and initial-carry directions. ``L`` reads the state, ``C`` the
    carry (so the carry cotangent seed is exercised).
    """
    ro, st, ca, th = setup["rollout"], setup["state"], setup["carry"], setup["theta"]
    rng = setup["rng"]
    dth = (jnp.float32(0.004), jnp.float32(1.3))
    dst = _rand_like(st, rng, 1e-3)
    dca = _rand_like(ca, rng, 1e-3)
    tan = ro.tangent(st, ca, th, dtheta=dth, dstate=dst, dcarry=dca,
                     n_steps=N_STEPS, record_steps=LOSS_STEPS)
    directional = float(tan.d_objective[name].sum())
    fn = setup[key]
    loss = lambda x, c, k: fn(x, c)  # noqa: E731
    adj = ro.adjoint(st, ca, th, n_steps=N_STEPS, step_loss=loss,
                     loss_steps=LOSS_STEPS, segment_steps=SEGMENT)
    assert adj.loss == pytest.approx(float(tan.objective[name].sum()), rel=1e-5)
    parts = dict(
        theta=sum(float(g) * float(d) for g, d in zip(adj.grad_theta, dth)),
        state=_vdot(adj.grad_state, dst), carry=_vdot(adj.grad_carry, dca))
    total = sum(parts.values())
    print(f"transpose[{name}]: tangent={directional:.6g} adjoint={total:.6g} "
          f"rel={abs(total - directional) / abs(directional):.2e} parts={parts}")
    np.testing.assert_allclose(total, directional, rtol=1e-4)
    # The parameter and forcing paths and the initial state all contribute, so
    # a dropped path would show.
    assert abs(parts["theta"]) > 1e-6 * abs(directional), parts
    assert abs(parts["state"]) > 1e-6 * abs(directional), parts
    assert adj.first_nonfinite_step() is None
    assert adj.monitor.shape[0] == N_STEPS
    # The segmenting does not change the answer.
    for seg in (1, N_STEPS):
        again = ro.adjoint(st, ca, th, n_steps=N_STEPS, step_loss=loss,
                           loss_steps=LOSS_STEPS, segment_steps=seg)
        np.testing.assert_allclose(
            [float(g) for g in again.grad_theta],
            [float(g) for g in adj.grad_theta], rtol=1e-4)


def test_adjoint_loss_depends_on_the_step_index(setup):
    """``k`` passed to ``step_loss`` counts from 1; only ``loss_steps`` count."""
    ro, st, ca, th = setup["rollout"], setup["state"], setup["carry"], setup["theta"]
    lin = setup["linear"]
    adj = ro.adjoint(st, ca, th, n_steps=5, loss_steps=(3, 5), segment_steps=2,
                     step_loss=lambda x, c, k: jnp.where(k == 3, 2.0, -1.0)
                     * lin(x, c))
    prim = ro.primal(st, ca, th, n_steps=5, record_steps=(3, 5))
    expect = 2.0 * prim.objective["L"][0] - 1.0 * prim.objective["L"][1]
    assert adj.loss == pytest.approx(float(expect), rel=1e-5)


# ---------------------------------------------------------------------------
# Growth monitor
# ---------------------------------------------------------------------------


def test_monitor_reports_nonfinite_tangent_and_stops(setup):
    ro, st, ca, th = setup["rollout"], setup["state"], setup["carry"], setup["theta"]
    zero = jax.tree_util.tree_map(
        lambda a: jnp.zeros_like(a) if S._is_float(a) else a, st)
    bad = zero.replace(vorticity=zero.vorticity.at[0, 0, 0].set(jnp.inf))
    tan = ro.tangent(st, ca, th, dstate=bad, n_steps=4, stop_on_nonfinite=True)
    assert tan.first_nonfinite_step() == 1
    assert len(tan.steps_run) == 1 and tan.monitor.shape[0] == 1
    assert tan.monitor[0, tan.leaf_names.index("state.vorticity"), 2] > 0
    full = ro.tangent(st, ca, th, dstate=bad, n_steps=2, stop_on_nonfinite=False)
    assert len(full.steps_run) == 2 and full.first_nonfinite_step() == 1


def test_monitor_growth_and_leaf_names(setup):
    ro, st, ca, th = setup["rollout"], setup["state"], setup["carry"], setup["theta"]
    tan = ro.tangent(st, ca, th, dtheta=(jnp.float32(1.0),) * 2,
                     n_steps=3, record_steps=[1, 2, 3])
    assert "state.temperature_variation" in tan.leaf_names
    assert tan.monitor.shape == (3, len(tan.leaf_names), 3)
    g = tan.growth("state.temperature_variation")
    assert g[0] == 1.0 and g.shape == (3,)
    assert tan.growth(reference_step=2)[1] == 1.0
    with pytest.raises(ValueError, match="not run"):
        tan.growth(reference_step=9)
    assert (tan.monitor[:, :, 1] <= tan.monitor[:, :, 0] * (1 + 1e-6)).all()


def test_monitor_statistics():
    tree = {"a": jnp.asarray([3.0, -4.0, jnp.nan, jnp.inf]),
            "i": np.zeros(2, jax.dtypes.float0)}
    m = np.asarray(S._monitor(tree))
    assert m.shape == (1, 3)
    np.testing.assert_allclose(m[0], [4.0, np.sqrt((9 + 16) / 2), 2.0], rtol=1e-6)


def test_leaf_names_use_dataclass_fields(setup):
    names = S._leaf_names(setup["state"], "state")
    assert names[0] == "state.vorticity"
    assert any(n.startswith("state.tracers") for n in names)


# ---------------------------------------------------------------------------
# fixed_meteorology (argument checks), ECHAM composition
# ---------------------------------------------------------------------------


def test_fixed_meteorology_validates_names(setup):
    m = setup["model"]
    with pytest.raises(ValueError, match="Unknown terms"):
        S.fixed_meteorology(m, keep_terms=("nope",), keep_tracers=())
    with pytest.raises(ValueError, match="Unknown tracers"):
        S.fixed_meteorology(m, keep_terms=(), keep_tracers=("nope",))


def test_close_coupled_tracers_keeps_a_kept_terms_group_whole(caplog):
    class Term:
        def __init__(self, name, groups):
            self.name, self._groups = name, groups

        def coupled_tracers(self):
            return self._groups

    terms = [Term("micro", (("m_a", "m_b", "n_a", "g_x"),)),
             Term("other", (("q_1", "q_2"),))]
    state = {"m_a", "m_b", "n_a", "q_1", "q_2"}
    # A kept member pulls in its group (g_x is not in the state: skipped).
    with caplog.at_level("WARNING", logger="jcm.sensitivity"):
        assert S._close_coupled_tracers(terms, ("micro",), ("m_a",), state) == (
            "m_a", "m_b", "n_a")
    assert "['m_b', 'n_a']" in caplog.text and "micro" in caplog.text
    # A detached term's group, and a group with no kept member, add nothing.
    assert S._close_coupled_tracers(terms, ("other",), ("m_a",), state) == ("m_a",)
    assert S._close_coupled_tracers(terms, ("micro",), ("q_1",), state) == ("q_1",)
    # Groups that overlap are kept together whatever their order: c pulls in
    # b through the second group, and b pulls in a through the first.
    chained = [Term("one", (("a", "b"),)), Term("two", (("b", "c"),))]
    assert set(S._close_coupled_tracers(
        chained, ("one", "two"), ("c",), {"a", "b", "c"})) == {"a", "b", "c"}
    # Without a state to check against, every member is added ...
    assert set(S._close_coupled_tracers(terms, ("micro",), ("m_a",), None)) == {
        "m_a", "m_b", "n_a", "g_x"}


def test_fixed_meteorology_close_switch_is_a_no_op_without_groups(setup):
    m = setup["model"]
    names = [t.name for t in m.physics.terms]
    tracer = sorted(m.dycore_state.tracers)[0] if m.dycore_state.tracers else None
    keep = (tracer,) if tracer else ()
    detached = [S.fixed_meteorology(m, keep_terms=names[:1], keep_tracers=keep,
                                    close_coupled_tracers=close)[0].detach_terms
                for close in (True, False)]
    assert detached[0] == detached[1]
    assert set(detached[0]) == set(names[1:])


def test_fixed_meteorology_keep_terms_all_detaches_nothing(setup):
    m = setup["model"]
    physics, _, _ = S.fixed_meteorology(m, keep_terms="all", keep_tracers=())
    assert tuple(physics.detach_terms) == ()
    with pytest.raises(ValueError, match="'all'"):
        S.fixed_meteorology(m, keep_terms="everything", keep_tracers=())


def test_bind_on_an_echam_composition_keeps_structure_and_caches():
    from jcm.physics.echam.echam_terms import echam_physics
    from jcm.physics.echam.echam_levels import get_echam_levels
    from jcm.utils import get_coords

    physics = echam_physics()
    assert physics.vectorize_columns
    physics.cache_coords(get_coords(vertical_coords=get_echam_levels(47),
                                        spectral_truncation=21))
    binding = S.split_parameters(physics)
    assert binding.values
    bound = binding.bind(binding.values)
    assert bound.vectorize_columns and bound.band_config == physics.band_config
    assert [t.name for t in bound.terms] == [t.name for t in physics.terms]
    ref = nnx.to_flat_state(nnx.state(physics))
    got = nnx.to_flat_state(nnx.state(bound))
    assert [p for p, _ in ref] == [p for p, _ in got]
    assert _same([v.get_value() for _, v in ref], [v.get_value() for _, v in got])


# ---------------------------------------------------------------------------
# fixed_meteorology cuts the meteorology held in the physics carry
# ---------------------------------------------------------------------------


def _anchor_toy_term():
    """Build a term that reads the post-physics anchor and tends a tracer."""
    from typing import ClassVar

    from jcm.physics.physics_term import PhysicsTerm, TracerSpec
    from jcm.physics_interface import POST_PHYSICS_STATE_KEY, PhysicsTendency

    class AnchorReader(PhysicsTerm):
        name: ClassVar[str] = "toy_anchor_reader"
        category: ClassVar[str] = "toy_anchor"
        requires: ClassVar[tuple[str, ...]] = ()
        provides: ClassVar[tuple[str, ...]] = ()
        requires_post_physics_fields: ClassVar[tuple[str, ...]] = (
            "temperature", "specific_humidity", "toy_kept", "toy_other")

        @classmethod
        def required_tracers(cls):
            return (TracerSpec("toy_kept"), TracerSpec("toy_other"))

        def __call__(self, state, diagnostics, forcing, terrain):
            # The slot is absent on the structural probe that builds the
            # initial carry; a real step always carries it.
            anchor = diagnostics.get(POST_PHYSICS_STATE_KEY)
            if anchor is None:
                zeros = jnp.zeros_like(state.temperature)
                anchor = {"temperature": zeros, "specific_humidity": zeros,
                          "tracers": {"toy_kept": zeros, "toy_other": zeros}}
            met = (anchor["temperature"] + anchor["specific_humidity"]
                   + anchor["tracers"]["toy_other"])
            tend = PhysicsTendency.zeros(
                state.temperature.shape,
                tracers={k: jnp.zeros_like(v) for k, v in state.tracers.items()})
            tracers = dict(tend.tracers)
            tracers["toy_kept"] = 1e-6 * (met + anchor["tracers"]["toy_kept"])
            return tend.copy(tracers=tracers), diagnostics

    return AnchorReader()


@pytest.fixture(scope="module")
def anchor_model():
    physics = speedy_physics() + _anchor_toy_term()
    model = Model(coords=_coords(), physics=physics)
    forcing = default_forcing(model.coords.horizontal)
    state, carry = model.bootstrap_state()
    assert model.physics.post_physics_fields()
    return model, forcing, state, carry


def _seed(state, **fields):
    """Return a zero state tangent with the named leaves set to ones."""
    dx = jax.tree_util.tree_map(
        lambda a: jnp.zeros_like(a) if S._is_float(a) else a, state)
    tracers = dict(dx.tracers)
    for name in ("specific_humidity", "toy_other", "toy_kept"):
        if name in fields:
            tracers[name] = jnp.ones_like(tracers[name])
    kw = {"tracers": tracers}
    if "temperature" in fields:
        kw["temperature_variation"] = jnp.ones_like(dx.temperature_variation)
    return dx.replace(**kw)


def _kept_tracer_tangent(model, forcing, state, carry, dx, fixed):
    objective = lambda x, c: {"kept": jnp.sum(x.tracers["toy_kept"])}  # noqa: E731
    kw = {}
    if fixed:
        physics, detach, detach_c = S.fixed_meteorology(
            model, keep_terms=("toy_anchor_reader",), keep_tracers=("toy_kept",))
        kw = dict(physics=physics, detach_state=detach, detach_carry=detach_c)
    ro = S.Rollout(model, forcing, objective=objective, **kw)
    res = ro.tangent(state, carry, dstate=dx, n_steps=2)
    return float(res.d_objective["kept"][-1])


@pytest.mark.parametrize("field", ["temperature", "specific_humidity", "toy_other"])
def test_fixed_meteorology_cuts_the_anchor_derivative_reaching_a_kept_term(
        anchor_model, field):
    model, forcing, state, carry = anchor_model
    dx = _seed(state, **{field: True})
    # With only the state cut, the derivative of the step-start state reaches the
    # kept term through the carried anchor ...
    state_only = S.fixed_meteorology(
        model, keep_terms=("toy_anchor_reader",), keep_tracers=("toy_kept",))
    ro = S.Rollout(
        model, forcing, objective=lambda x, c: {"k": jnp.sum(x.tracers["toy_kept"])},
        physics=state_only[0], detach_state=state_only[1])
    leak = ro.tangent(state, carry, dstate=dx, n_steps=2).d_objective["k"][-1]
    assert abs(float(leak)) > 0.0
    # ... and with the carry cut as well nothing does.
    assert _kept_tracer_tangent(model, forcing, state, carry, dx, fixed=True) == 0.0


def test_fixed_meteorology_keeps_the_kept_tracer_derivative(anchor_model):
    model, forcing, state, carry = anchor_model
    dx = _seed(state, toy_kept=True)
    assert _kept_tracer_tangent(model, forcing, state, carry, dx, fixed=True) > 0.0


def _fixed_rollout(anchor_model, objective=None):
    model, forcing, state, carry = anchor_model
    physics, detach, detach_c = S.fixed_meteorology(
        model, keep_terms=("toy_anchor_reader",), keep_tracers=("toy_kept",))
    ro = S.Rollout(model, forcing, objective=objective, physics=physics,
                   detach_state=detach, detach_carry=detach_c)
    return ro, forcing, state, carry


def _kept_plus_temperature(x, c):
    return (jnp.sum(x.tracers["toy_kept"])
            + 1e-3 * jnp.sum(x.temperature_variation))


def test_cut_between_steps_is_the_derivative_of_the_cut_inside_the_step(anchor_model):
    """The rollout differentiates the bare step and applies the cut to the

    tangent between steps; that is the derivative of the run whose every step
    ends in ``detach_state`` / ``detach_carry``, taken here in one ``jax.jvp``.
    """
    ro, forcing, state, carry = _fixed_rollout(
        anchor_model, lambda x, c: {"l": _kept_plus_temperature(x, c)})
    dx = _seed(state, toy_kept=True, temperature=True, toy_other=True)
    dc = S._tangent_like(carry, None)
    theta, start, n = ro._theta(None), ro._start(None), 3

    def run(x, c):
        for j in range(n):
            clock, k = ro._clock(start, 0, j)
            x, c = ro._cut(*ro._step(forcing, theta, x, c, clock, k))
        return _kept_plus_temperature(x, c)

    value, reference = jax.jvp(run, (state, carry), (dx, dc))
    res = ro.tangent(state, carry, dstate=dx, n_steps=n)
    assert abs(float(reference)) > 0.0
    np.testing.assert_allclose(res.objective["l"][-1], float(value), rtol=1e-6)
    np.testing.assert_allclose(res.d_objective["l"][-1], float(reference), rtol=1e-5)
    # The cut leaves carry no tangent out of the last step; the kept one does.
    assert float(jnp.abs(res.dstate.temperature_variation).max()) == 0.0
    assert float(jnp.abs(res.dstate.tracers["toy_other"]).max()) == 0.0
    assert float(jnp.abs(res.dstate.tracers["toy_kept"]).max()) > 0.0
    # The monitor describes the tangent after the cut.
    names = res.leaf_names
    cut_rows = [i for i, nm in enumerate(names) if nm.endswith("temperature_variation")]
    assert cut_rows and np.all(res.monitor[-1][cut_rows, 0] == 0.0)


def test_adjoint_is_the_transpose_of_the_tangent_under_a_cut(anchor_model):
    """A loss on a cut leaf and on a kept one, at two steps: the adjoint's

    gradient against the tangent's directional derivative. The loss gradient
    at a step goes through the cut like the cotangent from later steps.
    """
    ro, _, state, carry = _fixed_rollout(
        anchor_model, lambda x, c: {"l": _kept_plus_temperature(x, c)})
    dx = _seed(state, toy_kept=True, temperature=True, toy_other=True)
    tan = ro.tangent(state, carry, dstate=dx, n_steps=4, record_steps=(2, 4))
    directional = float(tan.d_objective["l"].sum())
    adj = ro.adjoint(state, carry, n_steps=4, loss_steps=(2, 4), segment_steps=3,
                     step_loss=lambda x, c, k: _kept_plus_temperature(x, c))
    assert abs(directional) > 0.0
    np.testing.assert_allclose(_vdot(adj.grad_state, dx), directional, rtol=1e-4)


def test_detach_carry_cuts_every_float_leaf_but_the_kept_tracers(anchor_model):
    from jcm.physics_interface import POST_PHYSICS_STATE_KEY

    model, _, _, carry = anchor_model
    _, _, detach_c = S.fixed_meteorology(
        model, keep_terms=("toy_anchor_reader",), keep_tracers=("toy_kept",))
    cut = detach_c(carry)
    assert jax.tree_util.tree_structure(cut) == jax.tree_util.tree_structure(carry)

    def jac_sum(tree_fn):
        # Directional derivative of a carry leaf under identity-seeded inputs.
        def f(c):
            return tree_fn(detach_c(c))
        return float(jax.jvp(f, (carry,), (jax.tree_util.tree_map(
            lambda a: jnp.ones_like(a) if S._is_float(a)
            else np.zeros(np.shape(a), jax.dtypes.float0), carry),))[1])

    anchor = lambda k: (lambda c: jnp.sum(c[POST_PHYSICS_STATE_KEY][k]))  # noqa: E731
    assert jac_sum(anchor("temperature")) == 0.0
    assert jac_sum(anchor("specific_humidity")) == 0.0
    assert jac_sum(lambda c: jnp.sum(c["_prev_step"]["q_tendency"])) == 0.0
    assert jac_sum(lambda c: jnp.sum(
        c[POST_PHYSICS_STATE_KEY]["tracers"]["toy_other"])) == 0.0
    assert jac_sum(lambda c: jnp.sum(
        c[POST_PHYSICS_STATE_KEY]["tracers"]["toy_kept"])) > 0.0


def test_step_function_physics_reaches_the_post_physics_anchor(anchor_model):
    # A physics whose only difference is a different anchor-reading term must
    # produce a different recorded anchor only if ``physics=`` is what
    # ``record_post_physics_anchor`` uses: pass a physics with NO anchor slot.
    model, forcing, state, carry = anchor_model
    from jcm.physics_interface import POST_PHYSICS_STATE_KEY

    plain = speedy_physics()
    plain.cache_coords(model.coords)
    assert not plain.post_physics_fields()
    step = jax.jit(model.step_function(forcing, physics=plain))
    carry_plain = {k: v for k, v in carry.items() if k != POST_PHYSICS_STATE_KEY}
    _, out = step(state, carry_plain, _date(model))
    assert POST_PHYSICS_STATE_KEY not in out
    _, out_toy = jax.jit(model.step_function(forcing))(state, carry, _date(model))
    assert float(out_toy[POST_PHYSICS_STATE_KEY]["valid"]) == 1.0


def test_adjoint_compiles_the_primal_step_once(setup):
    model, forcing = setup["model"], setup["forcing"]
    state, carry = setup["state"], setup["carry"]
    ro = S.Rollout(model, forcing, controls=S.combine_controls(
        S.parameter_control(*ABSORB), S.forcing_offset(SST)))
    loss = lambda x, c, k: jnp.sum(x.temperature_variation[:, 0, :])  # noqa: E731
    ro.adjoint(state, carry, setup["theta"], n_steps=3, step_loss=loss,
               loss_steps=[1, 3], segment_steps=2)
    assert ro._program("primal")._cache_size() == 1


def test_fixed_meteorology_and_bind_carry_the_source_coordinate_cache(setup):
    m = setup["model"]
    m.physics._column_state_sharding = "state-sharding"
    m.physics._column_surface_sharding = "surface-sharding"
    try:
        physics, _, _ = S.fixed_meteorology(
            m, keep_terms=(ABSORB[0],), keep_tracers=())
        binding = S.split_parameters(m.physics)
        bound = binding.bind(binding.values)
        for derived in (physics, bound):
            assert derived._column_state_sharding == "state-sharding"
            assert derived._column_surface_sharding == "surface-sharding"
    finally:
        m.physics._column_state_sharding = None
        m.physics._column_surface_sharding = None


def test_monitor_examines_each_leaf_in_its_own_precision():
    """A float64 tangent beyond the float32 range is finite, and reported so."""
    with jax.enable_x64(True):
        tree = (jnp.asarray([1.0e40, -3.0e40, jnp.inf], jnp.float64),
                jnp.asarray([2.0, jnp.nan], jnp.float32))
        m = np.asarray(S._monitor(tree))
    assert m.dtype == np.float64
    np.testing.assert_allclose(m[0], [3.0e40, np.sqrt(5.0e80), 1.0], rtol=1e-12)
    np.testing.assert_allclose(m[1], [2.0, 2.0, 1.0], rtol=1e-6)
