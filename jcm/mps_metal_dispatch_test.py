"""Tests for Apple Silicon Metal dispatch guards, host helpers, and parity."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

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
from jcm.utils import has_tracer


class MpsHostHelpersTest(unittest.TestCase):
    """CPU-portable tests for host-side calendar, tracer, and accumulator helpers."""

    def test_has_tracer_distinguishes_concrete_and_jitted_pytrees(self):
        arr = jnp.ones((4, 8), dtype=jnp.float32)
        self.assertFalse(has_tracer({"a": (arr, None), "b": [1, 2.0]}))
        seen: list[bool] = []

        @jax.jit
        def _probe(x):
            seen.append(has_tracer({"nested": (None, x)}))
            return x + 1.0

        _ = _probe(arr)
        self.assertEqual(seen, [True])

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


    def test_wetdep_metal_flux_floor_is_the_jax_floor(self):
        """The Metal re-evaporation sweeps use the JAX path's flux floor."""
        from jcm.physics.aerosol.jam.wetdep import _wetdep_metal, wetdep_term

        self.assertEqual(_wetdep_metal.FLUX_FLOOR, wetdep_term._FLUX_FLOOR)


def _speedy_t21_model():
    from jcm.model import Model
    from jcm.physics.speedy.speedy_coords import get_speedy_coords
    from jcm.physics.speedy.speedy_terms import speedy_physics
    from jcm.terrain import TerrainData

    coords = get_speedy_coords(layers=8, spectral_truncation=21)
    return Model(
        coords=coords,
        terrain=TerrainData.from_coords(coords),
        physics=speedy_physics(),
        time_step=60.0,
    )


class MpsRunLoopTest(unittest.TestCase):
    """The concrete run loop's gate, its eager fallback, and its caches, on CPU.

    ``run_from_state_mps`` runs its eager branch whenever the MLX bundle is
    unavailable, which is every CPU host, so that branch (and the selector,
    frame and finalize helpers it shares with the MLX branch) is checked here
    against :meth:`Model._run_from_state`.
    """

    @classmethod
    def setUpClass(cls):
        from jcm.forcing import default_forcing

        cls.model = _speedy_t21_model()
        cls.forcing = default_forcing(cls.model.coords.horizontal)
        cls.x0, cls.ps0 = cls.model.bootstrap_state()

    def _assert_runs_agree(self, ref, got, *, internal_only_in_ref=False):
        names = ("state", "carry", "clock", "step", "predictions",
                 "observations", "snapshots")
        for name, a, b in zip(names, ref, got):
            fa = {jax.tree_util.keystr(k): v
                  for k, v in jax.tree_util.tree_flatten_with_path(a)[0]}
            fb = {jax.tree_util.keystr(k): v
                  for k, v in jax.tree_util.tree_flatten_with_path(b)[0]}
            only_ref = set(fa) - set(fb)
            self.assertFalse(set(fb) - set(fa), name)
            if internal_only_in_ref:
                # Averaged output drops the ``_prev_step`` carry, which never
                # reaches the written dataset.
                self.assertTrue(all("_prev_step" in k for k in only_ref), only_ref)
            else:
                self.assertFalse(only_ref, name)
            for key in set(fa) & set(fb):
                x, y = np.asarray(fa[key]), np.asarray(fb[key])
                self.assertEqual(x.shape, y.shape, f"{name}{key}")
                if x.size == 0 or not np.issubdtype(x.dtype, np.number):
                    continue
                scale = np.max(np.abs(x.astype(np.float64))) + 1e-30
                rel = np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))
                self.assertLess(rel / scale, 5e-5, f"{name}{key}")

    def test_eager_loop_matches_run_from_state(self):
        from jcm._mps_run import run_from_state_mps
        from jcm.output_selection import OutputSelection

        m = self.model
        for averages in (True, False):
            with self.subTest(output_averages=averages):
                args = (self.x0, self.ps0, m.start_time, jnp.int32(0),
                        self.forcing, "10800 seconds", "21600 seconds",
                        averages, (), 0, (), OutputSelection())
                ref = m._run_from_state(*args)
                got = run_from_state_mps(m, *args)
                self._assert_runs_agree(ref, got, internal_only_in_ref=averages)

    def test_loop_caches_do_not_keep_the_model_alive(self):
        import gc
        import weakref

        from jcm._mps_run import run_from_state_mps
        from jcm.forcing import default_forcing
        from jcm.output_selection import OutputSelection

        def run_once():
            model = _speedy_t21_model()
            x0, ps0 = model.bootstrap_state()
            run_from_state_mps(
                model, x0, ps0, model.start_time, jnp.int32(0),
                default_forcing(model.coords.horizontal), "3600 seconds",
                "3600 seconds", True, (), 0, (), OutputSelection())
            return weakref.ref(model)

        ref = run_once()
        gc.collect()
        self.assertIsNone(ref())

    def test_gate_requires_mps_mlx_and_a_semi_lagrangian_dinosaur_core(self):
        from types import SimpleNamespace
        from unittest import mock

        from jcm import _mps_run
        from jcm.physics import _mps_staged
        from jcm.physics.physics_term import PhysicsTerm

        class _Radiation(PhysicsTerm):
            name = "rrtmgp_radiation"

            def __call__(self, state, diagnostics, forcing, terrain):
                return state, diagnostics

        class _CorrectingRadiation(_Radiation):
            def diffusion_correction(self, *args, **kwargs):
                return None

        def gate(term, *, backend="mps", mlx=True, dycore=None,
                 advection="semi_lagrangian"):
            model = SimpleNamespace(
                physics=SimpleNamespace(
                    vectorize_columns=True,
                    _column_state_sharding=None,
                    terms=(term,),
                ),
                dycore=self.model.dycore if dycore is None else dycore,
            )
            # SPEEDY's own dycore is Eulerian; the scheme is patched so one
            # model stands in for both.
            with mock.patch.object(jax, "default_backend", return_value=backend), \
                    mock.patch.object(_mps_staged, "_MLX_AVAILABLE", mlx), \
                    mock.patch.object(type(self.model.dycore), "advection",
                                      new_callable=mock.PropertyMock,
                                      return_value=advection):
                return _mps_run.can_use_mps_run(
                    model, self.x0, self.ps0, self.model.start_time,
                    jnp.int32(0), self.forcing, ())

        # The loop runs in the working precision, which is float32 only when
        # x64 is off in this process.
        f32 = jnp.zeros(()).dtype == jnp.float32
        self.assertEqual(gate(_Radiation()), f32)
        self.assertFalse(gate(_Radiation(), backend="cpu"))
        self.assertFalse(gate(_Radiation(), mlx=False))
        self.assertFalse(gate(_CorrectingRadiation()))
        self.assertFalse(gate(_Radiation(), dycore=SimpleNamespace()))
        self.assertFalse(gate(_Radiation(), advection="eulerian"))

    def test_physics_scoped_caches_are_freed_with_the_physics(self):
        import gc

        from jcm.physics import _mps_staged
        from jcm.physics.speedy.speedy_terms import speedy_physics

        physics = speedy_physics()
        _mps_staged._get_stage_plan(physics)
        self.assertIn(physics, _mps_staged._PHYSICS_SCOPED)
        n_before = len(_mps_staged._PHYSICS_SCOPED)
        del physics
        gc.collect()
        self.assertEqual(len(_mps_staged._PHYSICS_SCOPED), n_before - 1)


class MpsForcingSelectorTest(unittest.TestCase):
    """The host-bracketed forcing selector against ``ForcingData.select``."""

    def _forcing(self):
        import dataclasses

        from jcm.forcing import BY_DATE, WRAP_YEAR, ForcingData, make_time_series

        shape = (4, 4)
        months = jnp.arange(12, dtype=jnp.float32)[:, None, None]
        month_axis = np.arange("2001-01", "2002-01", dtype="datetime64[M]")
        sst = make_time_series(
            jnp.broadcast_to(280.0 + months, (12, *shape)), month_axis,
            align_mode=WRAP_YEAR, anchors="month_start")
        sice = make_time_series(
            jnp.broadcast_to(0.05 * months, (12, *shape)), month_axis,
            align_mode=WRAP_YEAR, anchors="mid_month")
        # A directly built leaf may leave ``anchors`` unset; it selects the
        # month-start hold.
        stl = dataclasses.replace(make_time_series(
            jnp.broadcast_to(270.0 + 2.0 * months, (12, *shape)), month_axis,
            align_mode=WRAP_YEAR), anchors=None)
        co2 = make_time_series(
            jnp.array([370.0, 380.0, 390.0], dtype=jnp.float32),
            np.asarray(["2000-01-01", "2001-01-01", "2002-01-01"],
                       dtype="datetime64[s]"),
            align_mode=BY_DATE)
        return ForcingData.zeros(shape, sea_surface_temperature=sst,
                                 sice_am=sice, stl_am=stl, co2_vmr=co2)

    def test_steps_match_forcing_select_across_a_month_boundary(self):
        from jcm._mps_run import _MpsForcingSelector

        forcing = self._forcing()
        dt = 3 * 3600
        selector = _MpsForcingSelector(forcing, dt)
        clock = jdt.Datetime.from_pydatetime(jdt.to_datetime("2001-01-29"))
        days = int(np.asarray(clock.delta.days))
        seconds = int(np.asarray(clock.delta.seconds))
        step = jnp.int32(0)
        for _ in range(40):
            want = forcing.select(DateData(clock, step, dt))
            got, clock_next, step_next = selector.step(clock, step, days, seconds)
            for a, b in zip(jax.tree_util.tree_leaves(want),
                            jax.tree_util.tree_leaves(got)):
                np.testing.assert_allclose(np.asarray(b), np.asarray(a),
                                           rtol=2e-6, atol=1e-6)
            days, seconds = divmod(days * SECONDS_PER_DAY + seconds + dt,
                                   SECONDS_PER_DAY)
            clock, step = clock_next, step_next

    def test_selector_slot_holds_only_the_latest_forcing(self):
        import gc
        import weakref

        from jcm import _mps_run

        first = self._forcing()
        sel = _mps_run._get_cached_forcing_selector(first, 3600, jnp.float32)
        self.assertIs(
            _mps_run._get_cached_forcing_selector(first, 3600, jnp.float32), sel)
        second = self._forcing()
        self.assertIsNot(
            _mps_run._get_cached_forcing_selector(second, 3600, jnp.float32), sel)
        ref = weakref.ref(first)
        del first, sel
        gc.collect()
        self.assertIsNone(ref())


class MetalGuardTracerTest(unittest.TestCase):
    """A term's Metal guard refuses a traced value anywhere in its inputs.

    The kernels copy their inputs into host buffers, so a traced array that
    reaches one raises instead of tracing. Each test traces only a field that
    a list of "fields the kernel reads" had missed, and checks that the same
    inputs, all concrete, still pass the guard.
    """

    _NLEV, _NCOLS = 8, 4

    def _f32(self, value, nlev=None):
        return jnp.full((nlev or self._NLEV, self._NCOLS), value, jnp.float32)

    def _state(self):
        return SimpleNamespace(
            temperature=self._f32(250.0), u_wind=self._f32(5.0),
            v_wind=self._f32(0.0),
        )

    @staticmethod
    def _guard_in_jit(guard, traced):
        seen: list[bool] = []

        @jax.jit
        def probe(x):
            seen.append(bool(guard(x)))
            return jnp.zeros(())

        probe(traced)
        return seen[0]

    def test_hines_guard_refuses_traced_interface_heights(self):
        from jcm.physics.gravity_waves.hines import _hines_metal

        state = self._state()
        diags = {
            "pressure_full": self._f32(5.0e4),
            "pressure_half": self._f32(5.0e4, self._NLEV + 1),
            "air_density": self._f32(0.7),
            "height_half": self._f32(1.0e3, self._NLEV + 1),
        }
        with mock.patch.object(_hines_metal, "_MLX_AVAILABLE", True), \
                mock.patch.object(jax, "default_backend", return_value="mps"):
            self.assertTrue(_hines_metal.can_use_hines_metal(state, diags, None, 3))
            self.assertFalse(self._guard_in_jit(
                lambda h: _hines_metal.can_use_hines_metal(
                    state, {**diags, "height_half": h}, None, 3),
                diags["height_half"],
            ))

    def test_tte_tke_guard_checks_every_diagnostic(self):
        from jcm.physics.vertical_diffusion.tte_tke import _tte_tke_metal

        def value(v):
            return SimpleNamespace(get_value=lambda: v)

        term = SimpleNamespace(
            params=value(None), land_params=value(None),
            ice_params=value(None), slim_params=None,
        )
        state = self._state()
        run = {"tracers": {"m_so4_acc": self._f32(0.0)}}
        with mock.patch.object(_tte_tke_metal, "_MLX_AVAILABLE", True), \
                mock.patch.object(jax, "default_backend", return_value="mps"):
            self.assertTrue(_tte_tke_metal.can_use_tte_tke_metal(
                term, state, {"_tendency_run": run}, None, None))
            self.assertFalse(self._guard_in_jit(
                lambda r: _tte_tke_metal.can_use_tte_tke_metal(
                    term, state, {"_tendency_run": r}, None, None),
                run,
            ))


class MpsMetalKernelsParityTest(unittest.TestCase):
    """Metal-vs-JAX parity checks executed when ``mps`` and ``mlx`` are active."""

    def test_mcica_metal_masks_match_jax_when_available(self):
        from jcm.physics.radiation import _mcica_metal
        from jcm.physics.radiation.mcica import generate_subcolumns_batch

        if jax.default_backend() != "mps" or not _mcica_metal.is_available():
            self.skipTest("needs the mps backend with Metal MLX")
        if not jax.config.jax_threefry_partitionable:
            self.skipTest("needs partitionable threefry keys")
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
            self.skipTest("needs the default threefry2x32 key")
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
