"""Contract tests of the run-backend hook, with a fake backend."""

import dataclasses
import inspect
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from flax import nnx

from jcm import provenance, run_backends
from jcm.model import Model
from jcm.physics.held_suarez.held_suarez_physics import held_suarez_physics
from jcm.physics.held_suarez.utils import get_held_suarez_coords

WINDOW = dict(save_interval="3600 seconds", total_time="7200 seconds")


class FakeBackend:
    """Runs jcm's own loop and records that it was asked."""

    def __init__(self, name="fake", reason=None):
        """Name the backend; ``reason`` is why it declines every run."""
        self.name = name
        self.reason = reason
        self.requests = []

    def unsupported_reason(self, model, request):
        return self.reason

    def run_facts(self, model):
        return {"kernels": 3}

    def run(self, model, request):
        self.requests.append(request)
        return model._run_from_state(*request.run_args())


@pytest.fixture
def install(monkeypatch):
    """Install backends as if their packages were, and forget them afterwards."""
    real_entry_points = run_backends.metadata.entry_points

    def _install(*backends):
        entries = [
            SimpleNamespace(name=b.name, value=f"fake:{b.name}", load=lambda b=b: b)
            if not isinstance(b, SimpleNamespace) else b for b in backends]
        # Every other group (JAX looks up its plugins this way) stays real.
        monkeypatch.setattr(
            run_backends.metadata, "entry_points",
            lambda *args, **kwargs: (
                entries if kwargs == {"group": run_backends.ENTRY_POINT_GROUP}
                else real_entry_points(*args, **kwargs)))
        run_backends.installed_backends.cache_clear()
    yield _install
    run_backends.installed_backends.cache_clear()


def _model(**kwargs):
    return Model(coords=get_held_suarez_coords(), physics=held_suarez_physics(),
                 time_step=30, **kwargs)


def test_request_matches_the_built_in_loop():
    """A backend is handed exactly the built-in loop's arguments, in order."""
    loop = list(inspect.signature(inspect.unwrap(Model._run_from_state)).parameters)
    fields = [f.name for f in dataclasses.fields(run_backends.RunRequest)]
    assert fields == loop[1:]


def test_auto_uses_an_installed_backend_and_records_it(install):
    fake = FakeBackend()
    install(fake)
    model = _model()
    preds = model.run(**WINDOW)
    assert len(fake.requests) == 1
    assert model.last_run_backend is fake
    assert preds.run_facts == {"run_backend": "fake", "kernels": 3}
    assert preds.to_xarray().attrs["jcm_prov_run_backend"] == "fake"

    model.run_backend = run_backends.JAX
    reference = model.run(**WINDOW)
    assert len(fake.requests) == 1
    assert model.last_run_backend is None
    assert reference.run_facts == {"run_backend": run_backends.JAX}
    np.testing.assert_array_equal(preds.dynamics.temperature,
                                  reference.dynamics.temperature)


def test_parameters_are_recorded_whichever_loop_ran(install):
    """A backend that never calls jcm's loop still gets them in its output."""
    result = _model(run_backend=run_backends.JAX)
    result.run(**WINDOW)
    canned = result._run_from_state

    class OwnLoop(FakeBackend):
        def run(self, model, request):
            return canned(*request.run_args())

    install(OwnLoop())
    model = _model()
    preds = model.run(**WINDOW)
    assert preds.params
    assert preds.params.keys() == provenance.describe_params(model.physics).keys()


def test_resume_uses_the_backend_too(install):
    fake = FakeBackend()
    install(fake)
    model = _model()
    model.run(**WINDOW)
    model.resume(**WINDOW)
    assert len(fake.requests) == 2


def test_auto_passes_over_a_backend_that_declines(install, caplog):
    declining = FakeBackend("a-declining", reason="wrong machine")
    fake = FakeBackend()
    install(declining, fake)
    model = _model()
    with caplog.at_level("INFO", logger="jcm.run_backends"):
        model.run(**WINDOW)
    assert not declining.requests and len(fake.requests) == 1
    assert "wrong machine" in caplog.text


def test_named_backend_that_declines_raises(install):
    install(FakeBackend(reason="wrong machine"))
    with pytest.raises(RuntimeError, match="wrong machine"):
        _model(run_backend="fake").run(**WINDOW)


@pytest.mark.parametrize("window, message", [
    (dict(save_interval="31 seconds", total_time="62 seconds"), "model timestep"),
    (dict(save_interval="3600 seconds", total_time="5400 seconds"),
     "by save_interval"),
])
def test_a_window_that_does_not_divide_never_reaches_a_backend(
        install, window, message):
    fake = FakeBackend()
    install(fake)
    with pytest.raises(ValueError, match=message):
        _model().run(**window)
    assert not fake.requests


def test_unknown_backend_raises_at_construction(install):
    install(FakeBackend())
    with pytest.raises(ValueError, match="'auto', 'jax', 'fake'"):
        _model(run_backend="metal")


def test_backend_that_fails_to_load_is_left_out(install, caplog):
    def broken():
        raise ImportError("no such library")
    install(SimpleNamespace(name="broken", value="broken:B", load=broken),
            SimpleNamespace(name="jax", value="rogue:B", load=FakeBackend),
            FakeBackend())
    assert list(run_backends.installed_backends()) == ["fake"]
    assert "no such library" in caplog.text and "reserved name" in caplog.text


def test_traced_run_keeps_the_built_in_loop(install):
    """A derivative is taken of jcm's loop, which a backend need not support."""
    fake = FakeBackend()
    install(fake)
    model = _model()
    request = run_backends.RunRequest(
        *[jnp.zeros(()) for _ in dataclasses.fields(run_backends.RunRequest)])

    def choose(x, choice):
        traced = dataclasses.replace(request, initial_physics_state={"a": x})
        assert run_backends.select_backend(model, traced, choice) is None
        return x

    jax.grad(lambda x: choose(x, "auto"))(1.0)
    with pytest.raises(RuntimeError, match="JAX transformation"):
        jax.grad(lambda x: choose(x, "fake"))(1.0)
    # Nothing handed over is traced, but the run would be.
    jax.jit(lambda: choose(jnp.zeros(()), "auto"))()
    assert run_backends.select_backend(model, request, "auto") is fake


def test_physics_need_not_be_an_nnx_module(install):
    fake = FakeBackend()
    install(fake)
    stub = SimpleNamespace(physics=object(), terrain=None)
    assert run_backends.select_backend(stub, None) is fake


def test_traced_model_keeps_the_built_in_loop(install):
    """A traced physics parameter or terrain counts, whatever the request holds."""
    install(FakeBackend())
    model = _model()
    request = run_backends.RunRequest(
        *[jnp.zeros(()) for _ in dataclasses.fields(run_backends.RunRequest)])
    graph, state = nnx.split(model.physics)

    def traced_physics(state):
        stub = SimpleNamespace(physics=nnx.merge(graph, state), terrain=None)
        assert run_backends.select_backend(stub, request) is None

    def traced_terrain(orography):
        stub = SimpleNamespace(physics=model.physics,
                               terrain=model.terrain.replace(orog=orography))
        assert run_backends.select_backend(stub, request) is None

    jax.eval_shape(traced_physics, state)
    jax.eval_shape(traced_terrain, model.terrain.orog)


def test_chunk_io_defaults_to_handing_everything_over():
    from jcm.runners import _prepare_chunk_io
    for model in (SimpleNamespace(), SimpleNamespace(last_run_backend=None),
                  SimpleNamespace(last_run_backend=FakeBackend())):
        assert _prepare_chunk_io(model, "preds", "state", checkpoint=True) == (
            "preds", "state", None)


def test_each_chunk_records_the_loop_that_made_it(install, tmp_path):
    """The last chunk integrates on jcm's loop while the first is written."""
    import json

    from jcm.runners import run
    from jcm.runners_test import _compose

    class FirstOnly(FakeBackend):
        def unsupported_reason(self, model, request):
            return "it has run once" if self.requests else None

    install(FirstOnly())
    prefix = str(tmp_path / "chunk")
    run(_compose(["physics=held_suarez", "grid=held_suarez_t31_l8",
                  "run.time_step=90", "run.total_time=1.5",
                  "run.save_interval=0.5", "run.chunk_days=1",
                  f"run.output_prefix={prefix}"]))
    loops = {}
    for day in ("1", "1.5"):
        path = tmp_path / f"chunk_day{day}.nc"
        record = json.loads(
            path.with_suffix(".nc.provenance.json").read_text())
        loops[day] = record["facts"]["run_backend"]
        with xr.open_dataset(path) as ds:
            assert ds.attrs["jcm_prov_run_backend"] == loops[day]
    assert loops == {"1": "fake", "1.5": run_backends.JAX}


def test_chunked_run_lets_the_backend_prepare_each_chunk(install, tmp_path):
    """Hydra's ``run.backend`` reaches the model, and the hook the I/O thread."""
    import threading

    from jcm import diagnostics
    from jcm.runners import run
    from jcm.runners_test import _compose

    class ChunkBackend(FakeBackend):
        def prepare_chunk_io(self, model, predictions, run_state, *, checkpoint):
            calls.append((threading.current_thread() is threading.main_thread(),
                          checkpoint))
            state = model.dycore.to_physics_state(run_state.dynamics)
            return (predictions.on_host(), jax.device_get(run_state),
                    SimpleNamespace(marker=len(calls), u_wind=state.u_wind,
                                    v_wind=state.v_wind,
                                    temperature=state.temperature,
                                    specific_humidity=state.specific_humidity))

    calls, checked = [], []
    real = diagnostics.check_health

    def check_health(*args, boundary_state=None, **kwargs):
        checked.append(boundary_state.marker)
        return real(*args, boundary_state=boundary_state, **kwargs)

    install(ChunkBackend())
    prefix = str(tmp_path / "chunk")
    with mock.patch.object(diagnostics, "check_health", check_health):
        run(_compose(["physics=held_suarez", "grid=held_suarez_t31_l8",
                      "run.time_step=90", "run.backend=fake", "run.total_time=2",
                      "run.save_interval=1", "run.chunk_days=1",
                      f"run.output_prefix={prefix}",
                      f"run.checkpoint_path={prefix}.ckpt"]))
    assert calls == [(True, True)] * 2
    assert checked == [1, 2]
    assert (tmp_path / "chunk_day2.nc").exists()
