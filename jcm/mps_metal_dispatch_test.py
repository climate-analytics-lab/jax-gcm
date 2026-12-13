"""Tests for Apple Silicon Metal dispatch guards, host helpers, and parity."""

from __future__ import annotations

import unittest

import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np

from jcm._mps_run import (
    _MpsDiagAccumulator,
    _gregorian_bracket_host,
    _solar_host_from_clock,
)
from jcm.date import DateData, SECONDS_PER_DAY
from jcm.forcing import _echam_time_weights, _solar_from_date
from jcm.physics._mps_staged import has_any_tracer


class MpsHostHelpersTest(unittest.TestCase):
    """CPU-portable tests for host-side calendar, tracer, and accumulator helpers."""

    def test_has_any_tracer_distinguishes_concrete_and_jitted_pytrees(self):
        arr = jnp.ones((4, 8), dtype=jnp.float32)
        self.assertFalse(has_any_tracer({"a": (arr, None), "b": [1, 2.0]}))
        seen: list[bool] = []

        @jax.jit
        def _probe(x):
            seen.append(has_any_tracer({"nested": (None, x)}))
            return x + 1.0

        _ = _probe(arr)
        self.assertEqual(seen, [True])

    def test_diffusion_correction_override_detection_distinguishes_base_term(self):
        from jcm.physics.physics_term import PhysicsTerm
        from jcm.physics.speedy.speedy_terms import SpeedyForcing

        class _DefaultTerm(PhysicsTerm):
            def __call__(self, state, diagnostics, forcing, terrain):
                return state, diagnostics

        self.assertIs(_DefaultTerm.diffusion_correction, PhysicsTerm.diffusion_correction)
        self.assertIsNot(
            SpeedyForcing.diffusion_correction,
            PhysicsTerm.diffusion_correction,
        )

    def test_solar_and_gregorian_bracket_host_match_device_calendar(self):
        # Sample dates across leap years, month midpoints, and year boundaries.
        test_clocks = (
            (0, 0),                    # 1970-01-01 00:00
            (365 * 30 + 7 + 59, 43200),  # 2000-02-29 12:00 (leap year)
            (365 * 50 + 12, 0),        # Jan before mid-month
            (365 * 50 + 18, 64800),    # Jan after mid-month
            (365 * 50 + 360, 21600),   # Late Dec wrapping into Jan
        )
        for days, secs in test_clocks:
            clock = jdt.Datetime(
                jdt.Timedelta(days=jnp.int32(days), seconds=jnp.int32(secs))
            )
            date = DateData(clock, jnp.int32(0), 450)
            solar_dev = _solar_from_date(date)
            yr_h, doy_h, tyear_h = _solar_host_from_clock(days, secs)
            self.assertEqual(yr_h, int(solar_dev.calendar_year))
            self.assertEqual(doy_h, int(solar_dev.day_of_year))
            np.testing.assert_allclose(
                tyear_h,
                float(solar_dev.orbital_phase) / float(2.0 * np.pi),
                rtol=1e-6,
                atol=1e-6,
            )

            idx_other_dev, _, _ = _echam_time_weights(date)
            idx_cur_h, idx_other_h = _gregorian_bracket_host(days, secs)
            self.assertEqual(idx_other_h, int(idx_other_dev))
            self.assertIn(idx_other_h, ((idx_cur_h - 1) % 12, (idx_cur_h + 1) % 12))
            self.assertLess(secs, SECONDS_PER_DAY)

    def test_mps_diag_accumulator_run_length_and_placeholder_coalescing(self):
        rng = np.random.default_rng(42)
        inner_steps = 8
        cached_a = jnp.asarray(rng.normal(size=(3, 5)).astype(np.float32))
        cached_b = jnp.asarray(rng.normal(size=(3, 5)).astype(np.float32))
        const_full = jnp.asarray(rng.normal(size=(5,)).astype(np.float32))
        placeholder = jnp.zeros((2, 5), dtype=jnp.float32)

        acc = _MpsDiagAccumulator(
            prune_fn=lambda d: d,
            select_fn=None,
            inner_steps=inner_steps,
            placeholder_ids=frozenset({id(placeholder)}),
        )
        sum_varying = np.zeros((3, 5), dtype=np.float32)
        for s in range(inner_steps):
            varying = jnp.asarray(rng.normal(size=(3, 5)).astype(np.float32))
            sum_varying = sum_varying + np.asarray(varying)
            step_diag = {
                "cached": cached_a if s < 5 else cached_b,
                "const": const_full,
                "varying": varying,
                "deferred": placeholder if s == 0 else jnp.ones((2, 5), dtype=jnp.float32),
                "step_idx": jnp.int32(s),
            }
            acc.add(step_diag)

        out = acc.finalize()
        want_cached = (5.0 * np.asarray(cached_a) + 3.0 * np.asarray(cached_b)) / 8.0
        np.testing.assert_allclose(out["cached"], want_cached, rtol=1e-6, atol=1e-6)
        # Full-window constant leaf passes through without arithmetic rounding.
        np.testing.assert_array_equal(out["const"], const_full)
        # Deferred placeholder leaf skips per-step flushes even when a later
        # step supplies a distinct buffer object (would otherwise average to 7/8).
        np.testing.assert_array_equal(out["deferred"], placeholder)
        np.testing.assert_allclose(
            out["varying"], sum_varying / 8.0, rtol=1e-6, atol=1e-6
        )
        self.assertEqual(int(out["step_idx"]), inner_steps - 1)


class MpsMetalKernelsParityTest(unittest.TestCase):
    """Metal-vs-JAX parity checks executed when ``mps`` and ``mlx`` are active."""

    def test_mcica_metal_masks_match_jax_when_available(self):
        from jcm.physics.radiation import _mcica_metal
        from jcm.physics.radiation.mcica import generate_subcolumns_batch

        if jax.default_backend() != "mps" or not _mcica_metal.is_available():
            return
        if not jax.config.jax_threefry_partitionable:
            return
        rng = np.random.default_rng(11)
        nlev, ncols = 16, 64
        cf = jnp.asarray(rng.uniform(0.0, 0.9, (nlev, ncols)).astype(np.float32))
        dz = jnp.full((nlev, ncols), 500.0, dtype=jnp.float32)
        tau = jnp.asarray(rng.uniform(0.0, 2.0, (nlev, ncols)).astype(np.float32))
        needs_rev = jnp.zeros((ncols,), dtype=jnp.bool_)
        base = jax.random.PRNGKey(123)
        keys = jax.vmap(jax.random.split)(jax.random.split(base, ncols))
        keys_lw, keys_sw = keys[:, 0], keys[:, 1]
        if jax.random.key_impl(base) != "threefry2x32":
            return
        raw_lw = jax.random.key_data(keys_lw)
        raw_sw = jax.random.key_data(keys_sw)
        keys_u32 = jnp.stack(
            [raw_lw[:, 0], raw_lw[:, 1], raw_sw[:, 0], raw_sw[:, 1]], axis=0
        )

        m_lw_mx, m_sw_mx, tcc_m, tcc_tau_m = _mcica_metal.generate_mcica_masks_mlx(
            cloud_fraction_rad=cf,
            alpha=None,
            tau_layer=tau,
            needs_rev=needs_rev,
            keys_u32=keys_u32,
            n_gpt_lw=32,
            n_gpt_sw=24,
            is_max_rand=True,
            tau_threshold=0.2,
            out_dtype=jnp.float32,
        )
        want_lw = generate_subcolumns_batch(
            cf, dz, n_subcols=32, overlap="maximum_random",
            decorrelation_km=2.0, keys=keys_lw,
        )
        want_sw = generate_subcolumns_batch(
            cf, dz, n_subcols=24, overlap="maximum_random",
            decorrelation_km=2.0, keys=keys_sw,
        )
        np.testing.assert_array_equal(
            np.asarray(m_lw_mx).astype(bool), np.asarray(want_lw)
        )
        np.testing.assert_array_equal(
            np.asarray(m_sw_mx).astype(bool), np.asarray(want_sw)
        )
        want_tcc = (
            np.sum(np.any(np.asarray(want_lw), axis=0), axis=0)
            + np.sum(np.any(np.asarray(want_sw), axis=0), axis=0)
        ) / 56.0
        np.testing.assert_allclose(np.asarray(tcc_m), want_tcc, rtol=1e-6, atol=1e-6)
        self.assertEqual(tcc_tau_m.shape, (ncols,))


if __name__ == "__main__":
    unittest.main()
