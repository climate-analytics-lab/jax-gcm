"""The pure-JAX semi-Lagrangian paths the Apple ``mps`` step uses, on CPU.

On ``mps`` the Bermejo–Conde mixin swaps dinosaur's departure-point solve and
transport for :mod:`jcm.dycore.dinosaur._sl_fast` (no ``while_loop``, one
shared interpolation stencil for every field) and the dycore runs its own RK2
closure. None of that needs Metal, so it is checked here against the
reference path every other backend runs, with ``jax.default_backend`` patched
where the swap is decided.
"""

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dinosaur import spherical_harmonic, time_integration

from jcm.dycore.dinosaur import _sl_fast
from jcm.dycore.dinosaur.dycore import DinosaurDycore
from jcm.dycore.dinosaur.tracer_mass_fixer import (
    bermejo_conde_correction,
    cell_air_mass,
)
from jcm.physics.echam.echam_levels import get_echam_levels
from jcm.physics.physics_term import TracerSpec
from jcm.terrain import TerrainData
from jcm.utils import get_coords


def _max_rel(a, b):
    """Largest ``max|a-b| / max|a|`` over the leaves of two pytrees."""
    worst = 0.0
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        scale = np.max(np.abs(x)) or 1.0
        worst = max(worst, float(np.max(np.abs(x - y)) / scale))
    return worst


@pytest.fixture(scope="module")
def sl_case():
    """Build a T31L47 aquaplanet SL dycore and a state moving ~1.5 cells a step."""
    coords = get_coords(get_echam_levels(47), spectral_truncation=31)
    specs = {n: TracerSpec(name=n) for n in ("qc", "qi", "dust", "so4")}
    specs["clock"] = TracerSpec(name="clock", conserved=False)
    dyc = DinosaurDycore(
        coords=coords, terrain=TerrainData.aquaplanet(coords), dt_seconds=720.0,
        advection="semi_lagrangian", tracer_specs=specs,
        sl_options={"vertical_coordinate": "log_pressure",
                    "vertical_interpolation_order": "cubic"},
    )
    grid = coords.horizontal
    state = dyc.initial_state(None, random_seed=0)
    rng = np.random.default_rng(0)
    dtype = state.temperature_variation.dtype

    def rand_modal(shape, kmax, amp):
        m = np.zeros(shape)
        mm = shape[-2]
        m[..., : min(2 * kmax, mm), :kmax] = rng.standard_normal(
            shape[:-2] + (min(2 * kmax, mm), kmax))
        m = m * np.asarray(grid.spherical_harmonics.mask)
        return amp * jnp.asarray(grid.clip_wavenumbers(jnp.asarray(m)), dtype=dtype)

    vor = rand_modal(state.vorticity.shape, 8, 1.0)
    div = rand_modal(state.divergence.shape, 8, 0.2)
    u, v = spherical_harmonic.vor_div_to_uv_nodal(grid, vor, div)
    target = 1.5 * (2 * np.pi / grid.longitude_nodes) * grid.radius / dyc._dt
    scale = target / float(jnp.max(jnp.hypot(u, v)))
    tracers = {}
    shape = state.tracers["qc"].shape
    for name in state.tracers:
        base = rng.uniform(0, 1, shape)
        patch = (rng.uniform(0, 1, shape) > 0.9) * rng.uniform(0, 10, shape)
        amp = 1e-3 * (base + patch) if name == "specific_humidity" else 1e-8 * patch * base
        tracers[name] = jnp.asarray(amp, dtype=dtype)
    state = state.replace(
        vorticity=vor * scale, divergence=div * scale,
        temperature_variation=state.temperature_variation
        + rand_modal(state.temperature_variation.shape, 6, 1e-3),
        log_surface_pressure=state.log_surface_pressure
        + rand_modal(state.log_surface_pressure.shape, 6, 1e-3),
        tracers=tracers,
    )
    eq = dyc._primitive
    return dyc, eq, state, eq.nodal_velocities(state)


def test_departure_points_match_dinosaur(sl_case):
    dyc, eq, _, vel = sl_case
    dt = dyc._dt
    nodes = eq._reference_vertical_nodes
    ref = jax.jit(lambda v: eq.departure_points(v, dt))(vel)
    fast = jax.jit(lambda v: _sl_fast.fast_departure_points(eq, v, dt, None, nodes))(vel)
    assert _max_rel(ref, fast) < 1e-5
    ref2 = jax.jit(lambda v, g: eq.departure_points(v, dt, initial_guess=g))(vel, ref)
    fast2 = jax.jit(
        lambda v, g: _sl_fast.fast_departure_points(eq, v, dt, g, nodes))(vel, ref)
    assert _max_rel(ref2, fast2) < 1e-5


def test_transport_and_local_mass_fixer_match_the_reference(sl_case):
    dyc, eq, state, vel = sl_case
    dep = jax.jit(lambda v: eq.departure_points(v, dyc._dt))(vel)
    ref = jax.jit(eq.semi_lagrangian_transport)(state, dep)
    fast = jax.jit(lambda s, d: _sl_fast.fast_semi_lagrangian_transport(eq, s, d))(state, dep)
    assert _max_rel(ref, fast) < 2e-5
    # Both conserve each fixed tracer's mass to the same precision.
    grid = dyc.coords.horizontal
    m_in = cell_air_mass(dyc.coords, grid.to_nodal(state.log_surface_pressure))
    for out in (ref, fast):
        m_out = cell_air_mass(dyc.coords, grid.to_nodal(out.log_surface_pressure))
        rel = float(jnp.sum(out.tracers["dust"] * m_out)
                    / jnp.sum(state.tracers["dust"] * m_in) - 1.0)
        assert abs(rel) < 1e-4


def test_mps_rk2_step_matches_the_dinosaur_step(sl_case):
    dyc, eq, state, _ = sl_case
    ref_dyn = jax.jit(dyc._dynamics_step_fn)(state)
    ref_step = jax.jit(lambda s: dyc.step(s, None))(state)
    with mock.patch.object(jax, "default_backend", return_value="mps"):
        step_fn = dyc._build_dynamics_step_fn()
        assert step_fn.__name__ == "_rk2_step_mps"
        out = jax.jit(step_fn)(state)
        # dinosaur's own RK2 over the same (fast) transport: the mps closure
        # transports only the coupled water in stage 1, which stage 2 never
        # reads otherwise, so the two agree to round-off.
        dino = jax.jit(time_integration.semi_lagrangian_crank_nicolson_rk2(
            eq, dyc._dt, off_centering=dyc.off_centering))(state)
        step = jax.jit(lambda s: dyc.step(s, None))(state)
    assert _max_rel(dino, out) < 1e-6
    # Against the reference transport the step differs by float32 round-off
    # that the quasi-monotone limiter passes on to sharp tracer patches (the
    # synthetic ``qi`` and humidity here, ~1e-4 of their maxima).
    assert _max_rel(ref_dyn, out) < 2e-4
    assert _max_rel(ref_step, step) < 2e-4


def test_batched_bermejo_conde_is_the_per_tracer_fixer():
    rng = np.random.default_rng(1)
    shape = (3, 5, 8, 4)
    q_high = jnp.asarray(rng.uniform(0, 2, shape), jnp.float32)
    q_low = jnp.asarray(rng.uniform(0, 2, shape), jnp.float32)
    mass = jnp.asarray(rng.uniform(0.5, 1.5, shape[1:]), jnp.float32)
    targets = jnp.sum(q_low * mass, axis=(1, 2, 3)) * jnp.asarray([0.9, 1.0, 1.1])
    batch = _sl_fast.bermejo_conde_correction_batch(q_high, q_low, targets, mass)
    for k in range(shape[0]):
        one = bermejo_conde_correction(q_high[k], q_low[k], targets[k], mass)
        np.testing.assert_allclose(np.asarray(batch[k]), np.asarray(one), rtol=1e-6)
