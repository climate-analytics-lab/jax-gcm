"""Opt-in float64 radiation resolves thin-layer heating perturbations (#1222)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jcm.physics.radiation import rrtmgp as radiation
from jcm.physics.radiation.rrtmgp_test import _make_inputs, _RRTMGPTermFixture


def _float64(tree):
    return jax.tree.map(
        lambda x: (x.astype(jnp.float64)
                   if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)
                   else x), tree)


def test_precision_validation():
    with pytest.raises(ValueError, match="solve_dtype"):
        radiation.RRTMGPRadiation(solve_dtype="float16")
    with jax.enable_x64(False), pytest.raises(ValueError, match="JAX_ENABLE_X64"):
        radiation.RRTMGPRadiation(solve_dtype="float64")


def test_lookup_cache_keeps_both_precisions(monkeypatch):
    monkeypatch.setattr(radiation, "_GLOBAL_RRTMGP_INSTANCES", {})
    with jax.enable_x64(True):
        double = radiation._ensure_rrtmgp("float64")
        single = radiation._ensure_rrtmgp()
        assert double is not single
        for instance, dtype in ((double, jnp.float64), (single, jnp.float32)):
            for lookup in (instance.optics_lib.gas_optics_lw,
                           instance.optics_lib.gas_optics_sw):
                assert lookup.kmajor.dtype == dtype
        assert radiation._ensure_rrtmgp("float64") is double
        assert radiation._ensure_rrtmgp() is single
    with jax.enable_x64(False):
        assert radiation._ensure_rrtmgp() is single


@pytest.mark.parametrize("field", ["temperature", "specific_humidity", "pressure"])
def test_thin_top_layer_resolves_small_perturbations(field):
    import jcm.constants as c

    with jax.enable_x64(True):
        # Load outside tracing, as required by the library's table cache.
        radiation._ensure_rrtmgp("float64")
        inputs = _float64(_make_inputs(nlev=8))
        inputs.update(
            temperature=jnp.linspace(225.37, 295.37, 8),
            specific_humidity=jnp.geomspace(1e-6, 1e-2, 8),
            pressure_levels=jnp.array([2., 5., 20., 200., 2000., 2e4, 6e4, 9e4]),
            pressure_interfaces=jnp.array([1., 3., 10., 80., 800., 8e3, 4e4, 8e4, 1e5]),
            cloud_water=jnp.zeros(8), cloud_ice=jnp.zeros(8),
            cloud_fraction=jnp.zeros(8), compute_cre=False)

        def output(scale):
            column = dict(inputs)
            keys = (("pressure_levels", "pressure_interfaces")
                    if field == "pressure" else (field,))
            column.update({k: inputs[k] * scale for k in keys})
            column["air_density"] = column["pressure_levels"] / (c.rd * column["temperature"])
            column["layer_thickness"] = (
                jnp.diff(column["pressure_interfaces"]) / (c.grav * column["air_density"]))
            tend, _ = radiation.radiation_scheme_rrtmgp(
                **column, solve_dtype="float64")
            return jnp.stack([tend.shortwave_heating[0], tend.longwave_heating[0]])

        exact = jax.jit(output)
        x = jnp.array(1.)
        value, forward = jax.jit(lambda s: jax.jvp(output, (s,), (jnp.ones_like(s),)))(x)
        reverse = jax.jit(jax.grad(lambda s: jnp.sum(output(s))))(x)
        assert value.dtype == jnp.float64
        assert np.all(np.isfinite(value)) and np.all(np.isfinite(forward))
        assert np.max(np.abs(forward)) > 1e-8
        np.testing.assert_allclose(reverse, forward.sum(), rtol=1e-8, atol=1e-10)
        for step in (1e-6, 2e-7, 5e-8):
            finite_difference = (exact(x + step) - exact(x - step)) / (2 * step)
            np.testing.assert_allclose(finite_difference, forward, rtol=2e-2, atol=2e-8)

        # The top interface pair must account for the published heating.
        from rrtmgp import constants as rc
        _, diag = radiation.radiation_scheme_rrtmgp(**inputs, solve_dtype="float64")
        cp = rc.CP_D + (rc.CP_V - rc.CP_D) * inputs["specific_humidity"][0]
        for band in ("sw", "lw"):
            net = getattr(diag, f"{band}_flux_down") - getattr(diag, f"{band}_flux_up")
            expected = rc.G * (net[0] - net[1]) / 2. / cp
            np.testing.assert_allclose(
                getattr(diag, f"{band}_heating_rate")[0], expected,
                rtol=1e-8, atol=1e-12)


class TestPrecisionThroughTerm(_RRTMGPTermFixture):
    @pytest.mark.parametrize("per_column", [False, True])
    def test_float64_solve_and_cached_step(self, monkeypatch, per_column):
        from flax import nnx

        with jax.enable_x64(True):
            base, state, diagnostics, forcing = self._term_and_inputs()
            diagnostics, state = self._seed_aerosol_and_cloud(diagnostics, state)
            state, diagnostics, forcing = _float64((state, diagnostics, forcing))
            term = radiation.RRTMGPRadiation(
                params=base.params.get_value(), solve_dtype="float64")
            term._lats = nnx.Variable(base._lats.get_value())
            term._lons = nnx.Variable(base._lons.get_value())
            if per_column:
                term._column_platform, term._column_shards = "cpu", 2
            instance = radiation._ensure_rrtmgp("float64")
            method = "compute_heating_rate" if per_column else "compute_heating_rate_zc"
            real = getattr(instance, method)
            seen = []

            def spy(**kwargs):
                for leaf in jax.tree.leaves(kwargs):
                    if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.floating):
                        assert leaf.dtype == jnp.float64
                seen.append(method)
                return real(**kwargs)

            monkeypatch.setattr(instance, method, spy)
            run = jax.jit(lambda s, d: term(s, d, forcing, None))
            tend, updated = run(state, diagnostics)
            assert seen
            assert tend.temperature.dtype == jnp.float64
            self.assert_sunlit_and_dark(updated["radiation"])
            cached_tend, cached = run(state.copy(temperature=state.temperature + 10.), updated)
            for band in ("sw", "lw"):
                key = f"{band}_heating_rate"
                assert getattr(updated["radiation"], key).dtype == jnp.float64
                assert np.all(np.isfinite(getattr(updated["radiation"], key)))
                np.testing.assert_array_equal(
                    getattr(cached["radiation"], key), getattr(updated["radiation"], key))
            np.testing.assert_array_equal(cached_tend.temperature, tend.temperature)
