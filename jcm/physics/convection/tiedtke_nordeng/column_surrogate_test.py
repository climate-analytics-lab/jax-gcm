"""Whole-column derivatives across cloud-base and plume-type choices."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jcm.constants as c
from jcm.physics.convection.tiedtke_nordeng.half_levels import reconstruct_pressure_half
from jcm.physics.convection.tiedtke_nordeng.surrogate_gradients_test import _deep_column
from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
    _convection_surrogate, _tiedtke_convection_toa_first,
    tiedtke_nordeng_convection,
)
from jcm.physics.convection.tiedtke_nordeng.types import (
    ConvectionParameters, SURROGATE_WIDTH_FIELDS,
)
from jcm.physics.thermodynamics import moist_isobaric_heat_capacity


def _inputs():
    t, q, p, dz, rho = _deep_column()
    zeros = jnp.zeros_like(q)
    mass = jnp.diff(reconstruct_pressure_half(p)) / c.grav
    return dict(
        temperature=t, humidity=q, pressure=p, layer_thickness=dz, rho=rho,
        u_wind=zeros, v_wind=zeros, qc=zeros, qi=zeros, dt=jnp.asarray(900.),
        moisture_supply=jnp.asarray(3e-5),
        moisture_tend_profile=zeros.at[-4:].set(3e-5 / jnp.sum(mass[-4:])),
        qte_dynamics=zeros.at[10:16].set(3e-5 / jnp.sum(mass[10:16]))), mass


# Each check below compiles the derivative of the complete column scheme,
# whose interpolant runs every candidate column, and takes one to two minutes
# on four cores, so they run in the slow suite. Compilation, not the column,
# sets the cost: the 20-level column is the one whose cloud-base and
# downdraft-start transitions these checks cross, and a smaller check would no
# longer differentiate the scheme the model runs.
@pytest.mark.slow
@pytest.mark.parametrize("choice", ["cloud_base", "deep_shallow", "lfs"])
def test_column_derivative_follows_complete_branch_interpolation(choice):
    with jax.enable_x64(True):
        inputs, mass = _inputs()
        widths = {name: 0.0 for name in SURROGATE_WIDTH_FIELDS}
        if choice == "deep_shallow":
            widths["deep_convergence_width"] = 2e-7
        config = ConvectionParameters.default(
            cloud_base_interpolation=choice == "cloud_base",
            lfs_interpolation=choice == "lfs", **widths)
        q = inputs["humidity"]
        previous = q - inputs["dt"] * jnp.zeros_like(q).at[10:16].set(
            (0.1 * inputs["moisture_supply"] + 1e-7) / jnp.sum(mass[10:16]))

        def output(x, surrogate=False):
            # Both state and parameter derivatives must reach every branch.
            column = dict(inputs, humidity=x[0] * q)
            params = config.replace(tau=config.tau * x[1])
            if choice == "deep_shallow":
                column["qte_dynamics"] = (column["humidity"] - previous) / inputs["dt"]
            tend, state = (_convection_surrogate(column, params) if surrogate
                           else tiedtke_nordeng_convection(**column, config=params))
            water = (jnp.sum((tend.dqdt + tend.dqc_dt + tend.dqi_dt) * mass)
                     + tend.precip_conv - tend.precip_floor_source)
            # The heat ledger is ``cp·m·dtedt`` (W m⁻²); the interpolant
            # defines its derivative, and the division by the humidity-
            # dependent ``cp`` is differentiated exactly.
            heat = jnp.sum(
                tend.dtedt * moist_isobaric_heat_capacity(column["humidity"]) * mass)
            return jnp.stack([tend.precip_conv, heat, water, jnp.sum(state.mfu)])

        exact = jax.jit(output)
        smooth = jax.jit(lambda x: output(x, True))
        forward = jax.jit(jax.jacfwd(output))
        reverse = jax.jit(jax.jacrev(output))
        x = jnp.asarray([{"cloud_base": .93, "lfs": .85, "deep_shallow": 1.}[choice], 1.0])
        step = 1e-9 if choice == "deep_shallow" else 1e-7
        fd = jnp.stack([
            (smooth(x.at[i].add(step)) - smooth(x.at[i].add(-step))) / (2 * step)
            for i in range(2)], axis=1)
        np.testing.assert_allclose(forward(x), fd, rtol=2e-4, atol=1e-5)
        np.testing.assert_allclose(reverse(x), fd, rtol=2e-4, atol=1e-5)
        # Both nonlinear and tangent water ledgers close, including condensate.
        assert abs(float(smooth(x)[2])) < 1e-12
        np.testing.assert_allclose(forward(x)[2], 0.0, atol=1e-10)
        assert np.all(np.isfinite(np.asarray(forward(x))))
        assert float(smooth(x)[0]) > 0

        if choice == "cloud_base":
            # The exact 17 -> 18 base change is discontinuous. Interpolation
            # joins at the common candidate, without changing the forward run.
            edge = 0.9451928837221855
            left = jnp.asarray([edge - 1e-7, 1.0])
            right = jnp.asarray([edge + 1e-7, 1.0])
            assert abs(float(exact(right)[0] - exact(left)[0])) > 5e-4
            assert abs(float(smooth(right)[0] - smooth(left)[0])) < 1e-8
            column = dict(inputs, humidity=x[0] * q)
            reference = _tiedtke_convection_toa_first(**column, config=config)
            actual = tiedtke_nordeng_convection(**column, config=config)
            for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(reference)):
                np.testing.assert_array_equal(got, want)
            lower = _tiedtke_convection_toa_first(
                **column, config=config, _cloud_base=reference[1].kbase + 1)
            interpolated = _convection_surrogate(column, config)
            # The approximation error is bounded by the candidate separation.
            for value, a, b in zip(jax.tree.leaves(interpolated),
                                   jax.tree.leaves(reference), jax.tree.leaves(lower)):
                if jnp.issubdtype(value.dtype, jnp.floating):
                    np.testing.assert_array_less(
                        np.abs(value - a), np.abs(b - a) + 1e-10)
        elif choice == "lfs":
            edge = .8553732143754313
            left = jnp.asarray([edge-1e-7, 1.])
            right = jnp.asarray([edge+1e-7, 1.])
            assert abs(float(exact(right)[0] - exact(left)[0])) > 3e-5
            assert abs(float(smooth(right)[0] - smooth(left)[0])) < 1e-8


@pytest.mark.slow
@pytest.mark.parametrize("mass_input", ["pressure_half", "layer_mass", "pressure"])
def test_tangent_ledgers_close_when_layer_mass_changes(mass_input):
    """A pressure perturbation changes every layer's mass ``Δp/g``.

    The scheme's tendencies are per unit mass, so the column water budget
    ``Σ m·(dq + dqc + dqi) + P − floor`` depends on the mass a tangent moves.
    With the reference column's values and the interpolated column's
    derivatives, that budget's tangent must still close, as must every other
    ledger: the tangent of ``divisor·tendency`` is the interpolated column's
    own. Each way the scheme obtains its interfaces is covered: the host's
    ``pressure_half`` (the model's surface-pressure path), ``layer_mass``, and
    the full-level pressures alone.
    """
    with jax.enable_x64(True):
        inputs, _ = _inputs()
        wind = jnp.linspace(-10., 10., inputs["temperature"].size)
        inputs.update(u_wind=wind, v_wind=-.5 * wind)
        # The interpolated derivative is the object of this test.
        config = ConvectionParameters.default(cloud_base_interpolation=True)
        assert config.cloud_base_interpolation and config.lfs_interpolation
        q, p = inputs["humidity"], inputs["pressure"]
        half = reconstruct_pressure_half(p)

        def ledgers(x, surrogate=False):
            # x[0] scales humidity to sit between two cloud bases, where the
            # interpolated column differs from the reference; x[1] scales
            # every pressure as a sigma column's surface pressure does.
            column = dict(inputs, humidity=x[0] * q, pressure=x[1] * p)
            if mass_input == "pressure_half":
                column["pressure_half"] = x[1] * half
            elif mass_input == "layer_mass":
                column["layer_mass"] = x[1] * jnp.diff(half) / c.grav
            interfaces = reconstruct_pressure_half(
                column["pressure"], column.get("layer_mass")
            ) if mass_input != "pressure_half" else column["pressure_half"]
            mass = jnp.diff(interfaces) / c.grav
            tend, _ = (_convection_surrogate(column, config) if surrogate
                       else tiedtke_nordeng_convection(**column, config=config))
            water = (jnp.sum((tend.dqdt + tend.dqc_dt + tend.dqi_dt) * mass)
                     + tend.precip_conv - tend.precip_floor_source)
            extensive = jnp.concatenate([
                tend.dtedt * moist_isobaric_heat_capacity(column["humidity"]) * mass,
                tend.dqdt * mass, tend.dqc_dt * mass, tend.dqi_dt * mass,
                tend.dudt * mass, tend.dvdt * mass])
            return water, extensive

        x = jnp.asarray([.93, 1.0])
        direction = jnp.asarray([0.0, 1.0])
        (water, extensive), (d_water, d_extensive) = jax.jit(
            lambda x: jax.jvp(ledgers, (x,), (direction,)))(x)
        (_, smooth), (_, d_smooth) = jax.jit(
            lambda x: jax.jvp(lambda y: ledgers(y, True), (x,), (direction,)))(x)
        # The reference column's values differ from the interpolant's here,
        # which is what would leave Σ δm·(X_ref − X_interp) in the budget.
        assert float(jnp.max(jnp.abs(extensive - smooth))) > 1e-3 * float(
            jnp.max(jnp.abs(smooth)))
        assert abs(float(water)) < 1e-12
        np.testing.assert_allclose(d_water, 0.0, atol=1e-12)
        np.testing.assert_allclose(d_extensive, d_smooth, rtol=1e-9,
                                   atol=1e-12 * float(jnp.max(jnp.abs(d_smooth))))
        # Reverse mode transposes the same rule.
        grad = jax.jit(jax.grad(lambda x: ledgers(x)[0]))(x)
        np.testing.assert_allclose(grad[1], 0.0, atol=1e-12)


@pytest.mark.slow
def test_batched_float32_gradients_and_vertical_ordering():
    inputs, _ = _inputs()
    inputs = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), inputs)
    config = ConvectionParameters.default()

    def output(scale, reverse=False):
        column = dict(inputs, humidity=scale * inputs["humidity"])
        if reverse:
            column = {k: (v[::-1] if v.ndim else v) for k, v in column.items()}
        tend, state = tiedtke_nordeng_convection(**column, config=config)
        return jnp.stack([tend.precip_conv, jnp.sum(tend.dtedt), jnp.sum(state.mfu)])

    def run(scale, reverse=False):
        return jax.jvp(lambda s: output(s, reverse), (scale,), (jnp.ones_like(scale),))

    scales = jnp.asarray([0., .7, .93, 1.05], jnp.float32)
    value, tangent = jax.jit(jax.vmap(run))(scales)
    flipped, flipped_tangent = jax.jit(jax.vmap(lambda s: run(s, True)))(scales)
    assert np.all(np.isfinite(np.asarray(tangent)))
    np.testing.assert_allclose(flipped, value, rtol=2e-5, atol=1e-8)
    np.testing.assert_allclose(flipped_tangent, tangent, rtol=2e-5, atol=1e-7)
    np.testing.assert_array_equal(value[0], 0.)
    np.testing.assert_array_equal(tangent[0], 0.)


@pytest.mark.slow
@pytest.mark.parametrize("choice,momentum", [
    ("all", True), ("all", False), ("cloud_base", True),
    ("lfs", True), ("deep_shallow", True),
])
def test_batched_momentum_gradient_is_adjoint(choice, momentum):
    inputs, _ = _inputs()
    wind = jnp.linspace(-10., 10., inputs["temperature"].size)
    inputs.update(u_wind=wind, v_wind=-.5 * wind)
    config = ConvectionParameters.default(
        lmfdudv=momentum,
        cloud_base_interpolation=choice in ("all", "cloud_base"),
        lfs_interpolation=choice in ("all", "lfs"),
        deep_convergence_width=2e-7 if choice == "deep_shallow" else 0.)

    def column(scale):
        tend, _ = tiedtke_nordeng_convection(
            **dict(inputs, humidity=scale * inputs["humidity"]), config=config)
        return jnp.stack([tend.dudt, tend.dvdt])

    batched = jax.vmap(column)
    scales = jnp.asarray([.7, .93])
    direction = jnp.asarray([.3, -.2])

    @jax.jit
    def derivatives(x):
        value, backward = jax.vjp(batched, x)
        _, tangent = jax.jvp(batched, (x,), (direction,))
        cotangent = jnp.linspace(-1., 1., value.size).reshape(value.shape)
        return value, tangent, backward(cotangent)[0], cotangent

    value, tangent, reverse, cotangent = derivatives(scales)
    assert np.all(np.isfinite(np.asarray(reverse)))
    np.testing.assert_allclose(jnp.vdot(tangent, cotangent),
                               jnp.vdot(direction, reverse), rtol=2e-4, atol=1e-9)
    if momentum:
        assert np.any(np.asarray(value) != 0.)
        assert np.any(np.asarray(reverse) != 0.)
    else:
        for result in (value, tangent, reverse):
            np.testing.assert_array_equal(result, 0.)


def test_lfs_candidates_stay_inside_the_eligible_cloud():
    from .downdraft import find_lfs, wetbulb_temperature
    from .updraft import column_environment

    inputs, _ = _inputs()
    t, q, p = (inputs[k] for k in ("temperature", "humidity", "pressure"))
    env = column_environment(t, q, p)
    twb, qwb = wetbulb_temperature(env.tenh, env.qenh, env.paph[:-1])
    up_q = env.qenh
    mixed_factor = 1.0 + c.vtmpc1 * .5 * (up_q + qwb)
    env_tv = env.tenh * (1.0 + c.vtmpc1 * env.qenh)

    def candidates(start, rain=1e-4):
        buoy = jnp.full_like(t, .1).at[start].set(-.1)
        up_t = 2.0 * (env_tv + buoy) / mixed_factor - twb
        return find_lfs(
            t, q, p, up_t, up_q, jnp.full_like(t, .05), jnp.asarray(rain),
            10, 2, ConvectionParameters.default(), env=env, _interpolate=True)

    levels, weight = candidates(5)
    np.testing.assert_array_equal(levels, [5, 4])
    np.testing.assert_allclose(weight, .5, atol=1e-4)
    # A cloud's top is excluded, even when the next interface is the LFS.
    levels, weight = candidates(3)
    np.testing.assert_array_equal(levels, [3, 3])
    assert float(weight) == 0.
    levels, weight = candidates(5, rain=0.)
    np.testing.assert_array_equal(levels, [2, 2])
    assert float(weight) == 0.
