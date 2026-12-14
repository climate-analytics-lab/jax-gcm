"""Tests for ``jcm.diffusion`` scaling helpers."""

import unittest

import jax.numpy as jnp
import numpy as np
import numpy.testing as npt

from jcm.diffusion import (
    DiffusionFilter,
    echam_dampth_hours,
    echam_lmidatm_orders,
    level_dependent_scaling,
    uniform_scaling,
)


# Realistic dimensional Laplacian eigenvalues for a triangular T63 grid in
# JCM's nondimensional units. ``laplacian_eigenvalues`` from the dinosaur
# Grid is O(1e-10) here — small enough that ``|eig|^p`` for p>=4 underflows
# in float32 if computed naively (``1e-10 ** 4 = 1e-40``), which is the
# regression these tests pin down.
_T63_NLAT_MODES = 65
_EIG_T63 = -jnp.linspace(0.0, 1.0248212624113382e-10, _T63_NLAT_MODES) ** 1


class LevelDependentScalingTest(unittest.TestCase):
    """Pin behaviour of :func:`level_dependent_scaling`."""

    def test_no_nan_at_high_orders(self):
        """Regression: order=4 (del⁸) used to NaN due to float32 underflow.

        Original implementation computed ``|eig_max|^p`` directly: for the
        T63 nondimensional eigenvalues (max |eig| ~1e-10) and p=4 this is
        1e-40, which underflows in float32 → ``dt / 0 = inf`` → ``inf · 0 =
        NaN``. The fix normalises ``|eig| / |eig_max|`` *before* raising
        to ``p`` so the intermediate stays in [0, 1]. NaN here means the
        diffusion step silently zeroed out the bottom of the atmosphere
        every timestep — caught only when the model NaN'd within one
        save_interval (run_logs/probe_diffEchams_only_260514_230440.log).
        """
        nlev = 47
        # Profile from the ECHAM lmidatm sudif L47 table: del² at top 4
        # levels, then del⁴, del⁶, del⁸ — exactly what
        # ``DiffusionFilter.echam_t63_l47()`` ships with.
        orders = jnp.asarray([1] * 4 + [2] * 3 + [3] * 2 + [4] * 38, dtype=jnp.int32)
        s = level_dependent_scaling(_EIG_T63, timescale=17.5 * 3600.0, orders_per_level=orders, time_step=720.0)
        self.assertEqual(s.shape, (nlev, 1, _T63_NLAT_MODES))
        self.assertFalse(bool(jnp.isnan(s).any()))

    def test_largest_mode_damping_matches_dt_over_tau(self):
        """At |eig| = |eig_max|, per-step factor must equal ``exp(-dt/τ)``."""
        orders = jnp.asarray([2] * 5, dtype=jnp.int32)
        s = level_dependent_scaling(_EIG_T63, timescale=24 * 3600.0, orders_per_level=orders, time_step=720.0)
        expected = float(np.exp(-720.0 / (24 * 3600.0)))
        for k in range(5):
            self.assertAlmostEqual(float(s[k, 0, -1]), expected, places=6)

    def test_smallest_mode_no_damping(self):
        """At |eig| = 0 the per-step factor must be 1 (no damping)."""
        orders = jnp.asarray([1, 4], dtype=jnp.int32)
        s = level_dependent_scaling(_EIG_T63, timescale=24 * 3600.0, orders_per_level=orders, time_step=720.0)
        for k in range(2):
            self.assertAlmostEqual(float(s[k, 0, 0]), 1.0, places=6)


class UniformScalingTest(unittest.TestCase):

    def test_no_nan_at_order_8(self):
        """Same float32-underflow regression as ``level_dependent_scaling``."""
        s = uniform_scaling(_EIG_T63, timescale=24 * 3600.0, order=4, time_step=720.0)
        self.assertFalse(bool(jnp.isnan(s).any()))

    def test_largest_mode_damping_matches_dt_over_tau(self):
        s = uniform_scaling(_EIG_T63, timescale=24 * 3600.0, order=2, time_step=720.0)
        expected = float(np.exp(-720.0 / (24 * 3600.0)))
        self.assertAlmostEqual(float(s[-1]), expected, places=6)


class SpmdPaddedEigenvaluesTest(unittest.TestCase):
    """Modal-axis zero padding under SPMD must not break the normalisation.

    ``FastSphericalHarmonics`` (used whenever an ``spmd_mesh`` is set) pads the
    modal axis with zeros so it divides evenly across devices, and those zeros
    land on the last index. The scaling helpers normalise by ``max(|eig|)``
    rather than ``|eig[-1]|`` precisely so this padding cannot zero the
    normaliser (``|eig[-1]| = 0`` → ``dt/0 = inf`` → NaN, which NaN'd every
    diffused field in multi-device runs).
    """

    _N_PAD = 7

    def _padded(self):
        return jnp.concatenate([_EIG_T63, jnp.zeros(self._N_PAD)])

    def test_uniform_scaling_ignores_trailing_padding(self):
        s_pad = uniform_scaling(self._padded(), timescale=24 * 3600.0, order=4, time_step=720.0)
        s_ref = uniform_scaling(_EIG_T63, timescale=24 * 3600.0, order=4, time_step=720.0)
        self.assertFalse(bool(jnp.isnan(s_pad).any()))
        # Real modes unchanged; padding modes are undamped (factor 1).
        npt.assert_allclose(np.asarray(s_pad[:_T63_NLAT_MODES]), np.asarray(s_ref), rtol=1e-6)
        npt.assert_allclose(np.asarray(s_pad[_T63_NLAT_MODES:]), 1.0, rtol=1e-6)

    def test_level_dependent_scaling_ignores_trailing_padding(self):
        orders = jnp.asarray([1, 2, 4], dtype=jnp.int32)
        s_pad = level_dependent_scaling(self._padded(), 24 * 3600.0, orders, 720.0)
        s_ref = level_dependent_scaling(_EIG_T63, 24 * 3600.0, orders, 720.0)
        self.assertFalse(bool(jnp.isnan(s_pad).any()))
        npt.assert_allclose(
            np.asarray(s_pad[:, :, :_T63_NLAT_MODES]), np.asarray(s_ref), rtol=1e-6,
        )


class EchamReferenceTableTest(unittest.TestCase):
    """Pin the ported ECHAM6.3 ``lmidatm`` tables against the Fortran source.

    These are transcriptions, so the test is a transcription check: every
    ``(nn, nlev)`` pair ``mo_hdiff.f90::sudif`` defines must come back
    verbatim, and ``setdyn.f90``'s ``dampth`` values must be exact.
    """

    # mo_hdiff.f90::sudif, lmidatm branch. Top-first, 1 = del², 4 = del⁸.
    _SUDIF = {
        (31, 47): [1] * 4 + [2] * 3 + [3] * 2 + [4] * 2 + [5] * 36,
        (63, 47): [1] * 4 + [2] * 3 + [3] * 2 + [4] * 38,
        (63, 95): [1] * 10 + [2] * 10 + [3] * 5 + [4] * 70,
        (127, 95): [1] * 10 + [2] * 15 + [3] * 70,
        (255, 95): [1] * 10 + [2] * 15 + [3] * 70,
    }

    def test_order_tables_match_sudif(self):
        for (nn, nlev), expected in self._SUDIF.items():
            with self.subTest(truncation=nn, layers=nlev):
                np.testing.assert_array_equal(
                    np.asarray(echam_lmidatm_orders(nn, nlev)), expected,
                )

    def test_dampth_matches_setdyn(self):
        # setdyn.f90 section 1.5: dampth by truncation, lmidatm.
        for nn, hours in ((31, 12.0), (63, 7.0), (127, 1.5), (255, 0.5)):
            with self.subTest(truncation=nn):
                self.assertAlmostEqual(echam_dampth_hours(nn), hours, places=9)

    def test_grid_levels_sit_at_the_pressures_sudif_annotates(self):
        """The index tables are transferable only because our grids ARE ECHAM's.

        ``sudif`` places the order transitions by level *index* and annotates
        each with a pressure. Porting the indices verbatim is therefore only
        correct while jcm's hybrid tables put those indices at the same
        pressures — so assert it, and fail loudly if the level definitions
        ever drift (#579).
        """
        from jcm.physics.echam.echam_levels import get_echam_levels

        # (layers, 1-based ECHAM level, hPa quoted in the sudif comment)
        annotated = [
            (47, 4, 0.23), (47, 7, 1.22), (47, 9, 2.96),
            (95, 10, 0.15), (95, 20, 0.77), (95, 25, 1.50),
        ]
        for layers, jk, p_ref in annotated:
            with self.subTest(layers=layers, level=jk):
                h = get_echam_levels(layers)
                p_half = (np.asarray(h.a_boundaries)
                          + np.asarray(h.b_boundaries) * 101325.0)
                p_full_hpa = 0.5 * (p_half[1:] + p_half[:-1])[jk - 1] / 100.0
                # sudif quotes two decimals, so match to its rounding.
                self.assertAlmostEqual(p_full_hpa, p_ref, places=2)


class EchamLmidatmFactoryTest(unittest.TestCase):

    def test_t63_l47_is_the_exact_reference_configuration(self):
        """T63L47 is tabulated on both axes — the fidelity anchor."""
        d = DiffusionFilter.echam_t63_l47()
        self.assertAlmostEqual(d.vor_q_timescale, 7 * 3600.0, places=3)
        # mo_hdiff.f90: difd = 5*difvo, dift = 0.4*difvo.
        self.assertAlmostEqual(d.div_timescale, 7 * 3600.0 / 5.0, places=3)
        self.assertAlmostEqual(d.temp_timescale, 7 * 3600.0 / 0.4, places=3)
        np.testing.assert_array_equal(
            np.asarray(d.level_orders_temp), [1] * 4 + [2] * 3 + [3] * 2 + [4] * 38,
        )

    def test_profile_length_matches_layers(self):
        for truncation, layers in ((63, 47), (85, 47), (106, 95), (119, 95)):
            with self.subTest(truncation=truncation, layers=layers):
                d = DiffusionFilter.echam_lmidatm(truncation, layers)
                for orders in (d.level_orders_div, d.level_orders_vor_q,
                               d.level_orders_temp):
                    self.assertEqual(len(orders), layers)

    def test_untabulated_truncation_borrows_nearest_in_log_space(self):
        """T85 sits nearer T63 than T127 in log space; T106/T119 nearer T127.

        This matters on L95, where the two reference profiles genuinely
        differ: T63L95 grades down to del⁸, T127L95 stops at del⁶.
        """
        np.testing.assert_array_equal(
            np.asarray(echam_lmidatm_orders(85, 47)),
            np.asarray(echam_lmidatm_orders(63, 47)),
        )
        for truncation in (106, 119):
            with self.subTest(truncation=truncation):
                np.testing.assert_array_equal(
                    np.asarray(echam_lmidatm_orders(truncation, 95)),
                    np.asarray(echam_lmidatm_orders(127, 95)),
                )
                # ...and specifically NOT the del⁸ T63L95 profile.
                self.assertEqual(
                    int(np.max(np.asarray(echam_lmidatm_orders(truncation, 95)))), 3,
                )

    def test_dampth_is_monotone_and_bracketed(self):
        """Derived timescales must decrease with truncation and interpolate."""
        truncations = [31, 63, 85, 106, 119, 127, 255]
        taus = [echam_dampth_hours(nn) for nn in truncations]
        self.assertEqual(taus, sorted(taus, reverse=True))
        # Each derived value lies strictly between its ECHAM neighbours.
        for nn in (85, 106, 119):
            with self.subTest(truncation=nn):
                self.assertLess(echam_dampth_hours(nn), 7.0)
                self.assertGreater(echam_dampth_hours(nn), 1.5)

    def test_unsupported_layer_count_raises_a_named_error(self):
        with self.assertRaisesRegex(ValueError, r"No ECHAM lmidatm .*31 levels"):
            DiffusionFilter.echam_lmidatm(truncation=63, layers=31)

    def test_missing_truncation_raises_before_reaching_math_log(self):
        """A zero/absent ``grid.spectral_truncation`` must name the config key.

        Both selection rules take ``log(truncation)``, so without this guard
        an unset key surfaces as a bare ``math domain error``.
        """
        # Label with a string, not the callable: under pytest-xdist the
        # subTest parameters are serialised across the execnet gateway, which
        # cannot pickle a function ("DumpError: can't serialize <class
        # 'function'>") — the test then fails only in the parallel run.
        entry_points = {
            "echam_dampth_hours": lambda: echam_dampth_hours(0),
            "echam_lmidatm_orders": lambda: echam_lmidatm_orders(0, 47),
            "DiffusionFilter.echam_lmidatm": lambda: DiffusionFilter.echam_lmidatm(0, 47),
        }
        for name, call in entry_points.items():
            with self.subTest(entry_point=name):
                with self.assertRaisesRegex(ValueError, "grid.spectral_truncation"):
                    call()

    def test_all_three_slots_share_one_profile(self):
        d = DiffusionFilter.echam_lmidatm(63, 95)
        np.testing.assert_array_equal(d.level_orders_temp, d.level_orders_div)
        np.testing.assert_array_equal(d.level_orders_temp, d.level_orders_vor_q)


class DiffusionFilterAutoTest(unittest.TestCase):
    """`DiffusionFilter.auto` resolution-aware selection (#579)."""

    def test_hybrid_tabulated_layers_pick_lmidatm(self):
        # An ECHAM-family hybrid grid at a tabulated level count gets the
        # level-dependent lmidatm profile matching that (truncation, layers).
        auto = DiffusionFilter.auto(63, 47, "hybrid")
        expected = DiffusionFilter.echam_lmidatm(63, 47)
        npt.assert_array_equal(auto.level_orders_temp,
                               expected.level_orders_temp)

    def test_hybrid_untabulated_layers_fall_back_and_warn(self):
        # A hybrid grid at an untabulated level count falls back to the
        # uniform SPEEDY profile, and must warn since that is unlikely
        # intended.
        with self.assertLogs("jcm.diffusion", level="WARNING") as captured:
            auto = DiffusionFilter.auto(63, 31, "hybrid")
        self.assertIsNone(auto.level_orders_temp)
        self.assertEqual(float(auto.temp_timescale),
                         float(DiffusionFilter.default().temp_timescale))
        self.assertIn("no ECHAM lmidatm profile", "\n".join(captured.output))

    def test_sigma_grid_is_silent_uniform_default(self):
        # SPEEDY/Held-Suarez sigma grids are tuned for the uniform profile
        # and must not warn.
        with self.assertNoLogs("jcm.diffusion", level="WARNING"):
            auto = DiffusionFilter.auto(31, 8, "sigma")
        self.assertIsNone(auto.level_orders_temp)
        self.assertEqual(float(auto.temp_timescale),
                         float(DiffusionFilter.default().temp_timescale))


class DiffusionFilterValidateLayersTest(unittest.TestCase):

    def test_mismatched_profile_length_raises(self):
        # An L47 level-dependent profile pinned on an L95 grid must fail
        # with a named error, not an opaque broadcast error downstream.
        profile = DiffusionFilter.echam_lmidatm(85, 47)
        with self.assertRaisesRegex(
                ValueError, r"47 levels .* grid has 95 levels"):
            profile.validate_layers(95)

    def test_matching_length_passes(self):
        DiffusionFilter.echam_lmidatm(63, 47).validate_layers(47)

    def test_uniform_profile_has_no_level_constraint(self):
        # A uniform profile (no per-level orders) matches any level count.
        DiffusionFilter.default().validate_layers(95)


class DiffusionFilterScaledTest(unittest.TestCase):

    def test_scale_one_is_identity(self):
        base = DiffusionFilter.default()
        self.assertIs(base.scaled(1.0), base)

    def test_scale_multiplies_all_timescales(self):
        base = DiffusionFilter.default()
        scaled = base.scaled(3.0)
        self.assertEqual(float(scaled.div_timescale),
                         float(base.div_timescale) * 3.0)
        self.assertEqual(float(scaled.vor_q_timescale),
                         float(base.vor_q_timescale) * 3.0)
        self.assertEqual(float(scaled.temp_timescale),
                         float(base.temp_timescale) * 3.0)
        # Orders are unchanged by scaling.
        self.assertEqual(int(scaled.temp_order), int(base.temp_order))

    def test_scale_preserves_level_orders(self):
        base = DiffusionFilter.echam_lmidatm(63, 47)
        scaled = base.scaled(2.0)
        npt.assert_array_equal(scaled.level_orders_temp,
                               base.level_orders_temp)



class FieldScalesTest(unittest.TestCase):
    """``with_field_scales``: per-field multipliers on the damping timescales."""

    def test_all_ones_is_identity(self):
        base = DiffusionFilter.default()
        self.assertIs(base.with_field_scales(), base)

    def test_each_multiplier_touches_only_its_field(self):
        base = DiffusionFilter.default()
        b = {"temp": base.temp_timescale, "vor": base.vor_q_timescale,
             "div": base.div_timescale}
        t = base.with_field_scales(temperature=2.0)
        self.assertEqual((t.temp_timescale, t.vor_q_timescale, t.div_timescale,
                          t.q_timescale),
                         (2 * b["temp"], b["vor"], b["div"], None))
        v = base.with_field_scales(vorticity=3.0)
        self.assertEqual((v.temp_timescale, v.vor_q_timescale, v.div_timescale,
                          v.q_timescale),
                         (b["temp"], 3 * b["vor"], b["div"], b["vor"]))
        q = base.with_field_scales(humidity=4.0)
        self.assertEqual((q.temp_timescale, q.vor_q_timescale, q.div_timescale,
                          q.q_timescale),
                         (b["temp"], b["vor"], b["div"], 4 * b["vor"]))
        d = base.with_field_scales(divergence=5.0)
        self.assertEqual((d.temp_timescale, d.vor_q_timescale, d.div_timescale,
                          d.q_timescale),
                         (b["temp"], b["vor"], 5 * b["div"], None))

    def test_equal_vorticity_and_humidity_keep_one_filter(self):
        f = DiffusionFilter.default().with_field_scales(vorticity=2.0, humidity=2.0)
        self.assertIsNone(f.q_timescale)
        self.assertEqual(f.vor_q_timescale, 2 * 12 * 3600)

    def test_composes_with_global_scale(self):
        f = DiffusionFilter.default().with_field_scales(
            vorticity=2.0, humidity=3.0).scaled(1.5)
        self.assertEqual(f.vor_q_timescale, 12 * 3600 * 2.0 * 1.5)
        self.assertEqual(f.q_timescale, 12 * 3600 * 3.0 * 1.5)
        self.assertEqual(f.temp_timescale, 24 * 3600 * 1.5)

    def test_preserves_other_settings(self):
        base = DiffusionFilter.echam_lmidatm(63, 47)
        f = base.with_field_scales(temperature=2.0)
        npt.assert_array_equal(f.level_orders_temp, base.level_orders_temp)
        self.assertFalse(f.diffuses_zonal_mean)


class FieldOrdersTest(unittest.TestCase):
    """``with_field_orders``: per-field Laplacian power."""

    def test_all_none_is_identity(self):
        base = DiffusionFilter.default()
        self.assertIs(base.with_field_orders(), base)

    def test_each_order_touches_only_its_field(self):
        base = DiffusionFilter.default()
        d = base.with_field_orders(divergence=2)
        self.assertEqual((d.div_order, d.vor_q_order, d.temp_order, d.q_order),
                         (2, 2, 2, None))
        t = base.with_field_orders(temperature=4)
        self.assertEqual((t.div_order, t.vor_q_order, t.temp_order, t.q_order),
                         (1, 2, 4, None))
        v = base.with_field_orders(vorticity=4)
        # humidity keeps order 2, so the shared filter splits
        self.assertEqual((v.vor_q_order, v.q_order), (4, 2))
        q = base.with_field_orders(humidity=4)
        self.assertEqual((q.vor_q_order, q.q_order), (2, 4))
        both = base.with_field_orders(vorticity=4, humidity=4)
        self.assertEqual((both.vor_q_order, both.q_order), (4, None))

    def test_level_profile_rejects_override(self):
        with self.assertRaises(ValueError):
            DiffusionFilter.echam_lmidatm(63, 47).with_field_orders(divergence=2)


class FieldScalesDycoreTest(unittest.TestCase):
    """Each multiplier changes the damping of its own field in the dycore."""

    def _damping(self, diffusion):
        """Ratio filtered/unfiltered per field for random modal fields.

        Eulerian advection keeps humidity a spectral field, which is the
        case the humidity filter acts on (semi-Lagrangian humidity is nodal
        and never diffused).
        """
        import jax

        from jcm.dycore.dinosaur.dycore import DinosaurDycore
        from jcm.physics.echam.echam_levels import get_echam_levels
        from jcm.terrain import TerrainData
        from jcm.utils import get_coords

        coords = get_coords(get_echam_levels(47), spectral_truncation=21)
        dycore = DinosaurDycore(coords=coords,
                                terrain=TerrainData.aquaplanet(coords),
                                dt_seconds=720.0, diffusion=diffusion,
                                advection="eulerian")
        state = dycore.initial_state(None, random_seed=0)
        grid = coords.horizontal

        def noise(seed, like):
            n = jax.random.normal(jax.random.PRNGKey(seed), like.shape)
            return grid.clip_wavenumbers(n * 1e-5)

        state = state.replace(
            vorticity=noise(1, state.vorticity),
            divergence=noise(2, state.divergence),
            temperature_variation=noise(3, state.temperature_variation),
            tracers={"specific_humidity": noise(4, state.vorticity)},
        )
        out = state
        for f in dycore._filters:
            out = f(state, out)

        def ratio(a, b):
            a, b = np.asarray(a), np.asarray(b)
            return b[:, 1, 12] / a[:, 1, 12]
        return {
            "temperature": ratio(state.temperature_variation,
                                 out.temperature_variation),
            "vorticity": ratio(state.vorticity, out.vorticity),
            "humidity": ratio(state.tracers["specific_humidity"],
                              out.tracers["specific_humidity"]),
            "divergence": ratio(state.divergence, out.divergence),
        }

    def test_each_multiplier_changes_only_its_field(self):
        base = DiffusionFilter.default()
        ref = self._damping(base)
        for field in ref:
            out = self._damping(base.with_field_scales(**{field: 3.0}))
            for other in ref:
                if other == field:
                    # damping rate is -log(ratio): weaker by about 3x
                    rate_ref, rate = -np.log(ref[other]), -np.log(out[other])
                    npt.assert_allclose(rate, rate_ref / 3.0, rtol=2e-3)
                else:
                    npt.assert_allclose(out[other], ref[other], rtol=1e-6)


    def test_each_order_changes_only_its_field(self):
        base = DiffusionFilter.default()
        ref = self._damping(base)
        for field in ref:
            out = self._damping(base.with_field_orders(**{field: 4}))
            for other in ref:
                if other == field:
                    # a mid-spectrum mode is damped less at higher order
                    self.assertTrue(np.all(out[other] > ref[other]))
                else:
                    npt.assert_allclose(out[other], ref[other], rtol=1e-6)


class ZonalMeanExemptionTest(unittest.TestCase):
    """ECHAM's ``lmidatm`` hyperdiffusion leaves the zonal mean alone.

    ``mo_hdiff.f90::hdiff`` skips every m = 0 spectral coefficient when
    ``lmidatm`` is set (``IF (lmidatm .AND. mymsp(is)==0) CYCLE``), at all
    levels; the SPEEDY default diffuses every wavenumber.
    """

    def test_lmidatm_profile_does_not_diffuse_the_zonal_mean(self):
        f = DiffusionFilter.echam_lmidatm(63, 47)
        self.assertFalse(f.diffuses_zonal_mean)
        self.assertFalse(DiffusionFilter.auto(63, 95, "hybrid").diffuses_zonal_mean)

    def test_speedy_default_diffuses_every_wavenumber(self):
        self.assertTrue(DiffusionFilter.default().diffuses_zonal_mean)
        self.assertTrue(DiffusionFilter.auto(31, 8, "sigma").diffuses_zonal_mean)

    def test_scaling_keeps_the_choice(self):
        self.assertFalse(
            DiffusionFilter.echam_lmidatm(63, 47).scaled(0.5).diffuses_zonal_mean)


class ZonalMeanHydraDoorTest(unittest.TestCase):
    """``diffusion.diffuse_zonal_mean`` overrides the profile's choice."""

    def _build(self, **diffusion):
        from omegaconf import OmegaConf

        from jcm.runners import build_diffusion

        cfg = OmegaConf.create({
            "diffusion": {"kind": "auto", "scale": 1.0, **diffusion},
            "grid": {"layers": 47, "spectral_truncation": 63,
                     "vertical": "hybrid"},
        })
        return build_diffusion(cfg)

    def test_null_keeps_the_profile_choice(self):
        self.assertFalse(self._build(diffuse_zonal_mean=None).diffuses_zonal_mean)
        self.assertFalse(self._build().diffuses_zonal_mean)

    def test_true_diffuses_the_zonal_mean_of_the_lmidatm_profile(self):
        f = self._build(diffuse_zonal_mean=True, scale=0.5)
        self.assertTrue(f.diffuses_zonal_mean)
        # the rest of the profile is untouched by the override
        npt.assert_array_equal(f.level_orders_temp,
                               DiffusionFilter.echam_lmidatm(63, 47).level_orders_temp)


class ZonalMeanExemptionDycoreTest(unittest.TestCase):
    """The dycore filter keeps the m = 0 coefficients under ``lmidatm``.

    It leaves them as they were for the ECHAM profile and damps them under the
    SPEEDY default.
    """

    def _filtered_vorticity(self, diffusion):
        import jax

        from jcm.dycore.dinosaur.dycore import DinosaurDycore
        from jcm.physics.echam.echam_levels import get_echam_levels
        from jcm.terrain import TerrainData
        from jcm.utils import get_coords

        coords = get_coords(get_echam_levels(47), spectral_truncation=21)
        dycore = DinosaurDycore(coords=coords,
                                terrain=TerrainData.aquaplanet(coords),
                                dt_seconds=720.0, diffusion=diffusion)
        state = dycore.initial_state(None, random_seed=0)
        grid = coords.horizontal
        noise = jax.random.normal(jax.random.PRNGKey(3), state.vorticity.shape)
        vor = grid.clip_wavenumbers(noise * 1e-5)
        state = state.replace(vorticity=vor)
        out = state
        for f in dycore._filters:
            out = f(state, out)
        return np.asarray(vor), np.asarray(out.vorticity), grid

    def test_lmidatm_keeps_m0_and_damps_the_rest(self):
        before, after, grid = self._filtered_vorticity(
            DiffusionFilter.echam_lmidatm(21, 47))
        m = np.asarray(grid.modal_axes[0])
        self.assertEqual(m[0], 0)
        np.testing.assert_array_equal(after[:, 0, :], before[:, 0, :])
        # the top level (∇²) damps the highest total wavenumber of m = 1
        self.assertLess(abs(after[0, 1, -2]), abs(before[0, 1, -2]))

    def test_default_damps_m0(self):
        before, after, _ = self._filtered_vorticity(DiffusionFilter.default())
        changed = np.abs(after[:, 0, 2:] - before[:, 0, 2:]).max()
        self.assertGreater(changed, 0.0)


class UserLevelTableProfileTest(unittest.TestCase):
    """``lmidatm`` orders for a user hybrid table are mapped by pressure."""

    @staticmethod
    def _table(indices):
        """Build a table of the given L95 interfaces (so every level IS L95's)."""
        from jcm.physics.echam.echam_levels import (get_echam_levels,
                                                    hybrid_levels_from_table)
        full = get_echam_levels(95)
        idx = list(indices)
        return hybrid_levels_from_table(
            np.asarray(full.a_boundaries, np.float64)[idx],
            np.asarray(full.b_boundaries, np.float64)[idx])

    def test_builtin_table_given_as_levels_is_the_index_table_exactly(self):
        from jcm.physics.echam.echam_levels import get_echam_levels
        for truncation, layers in ((63, 47), (63, 95), (127, 95), (31, 47)):
            with self.subTest(truncation=truncation, layers=layers):
                levels = get_echam_levels(layers)
                np.testing.assert_array_equal(
                    echam_lmidatm_orders(truncation, layers, levels),
                    echam_lmidatm_orders(truncation, layers))

    def test_l47_values_as_a_user_table_reproduce_the_l47_filter(self):
        from jcm.physics.echam.echam_levels import (get_echam_levels,
                                                    hybrid_levels_from_table)
        built_in = get_echam_levels(47)
        user = hybrid_levels_from_table(
            np.asarray(built_in.a_boundaries, np.float64),
            np.asarray(built_in.b_boundaries, np.float64))
        a = DiffusionFilter.echam_lmidatm(63, 47)
        b = DiffusionFilter.auto(63, 47, "hybrid", user)
        np.testing.assert_array_equal(a.level_orders_temp, b.level_orders_temp)
        self.assertEqual(float(a.temp_timescale), float(b.temp_timescale))
        self.assertFalse(b.diffuses_zonal_mean)

    def test_l95_subset_gets_the_order_of_the_l95_level_nearest_in_pressure(self):
        import jcm.diffusion as jd
        from jcm.physics.echam.echam_levels import (REFERENCE_SURFACE_PRESSURE_PA,
                                                    get_echam_levels)

        def mid(h):
            return (np.asarray(h.a_centers, np.float64)
                    + np.asarray(h.b_centers, np.float64)
                    * REFERENCE_SURFACE_PRESSURE_PA)

        l95 = get_echam_levels(95)
        l95_orders = np.asarray(echam_lmidatm_orders(63, 95))
        user = self._table((0, 10, 20, 30, 40, 55, 70, 80, 90, 95))
        got = np.asarray(echam_lmidatm_orders(63, user.layers, user))
        self.assertEqual(got.shape, (9,))
        for k, p in enumerate(mid(user)):
            nearest = int(np.argmin(np.abs(np.log(mid(l95)) - np.log(p))))
            with self.subTest(level=k):
                self.assertEqual(got[k], l95_orders[nearest])
        # The thinned table spans the whole order range of the reference
        # profile, del2 at the top to del8 in the troposphere.
        self.assertEqual((got.min(), got.max()), (1, 4))
        self.assertTrue(np.all(np.diff(got) >= 0))
        # no ``_ECHAM_LMIDATM_ORDERS`` entry was needed or added
        self.assertNotIn((63, 9), jd._ECHAM_LMIDATM_ORDERS)

    def test_truncation_picks_the_nearest_tabulated_profile(self):
        user = self._table((0, 10, 20, 30, 40, 55, 70, 80, 90, 95))
        # T127 L95 stops at del6 (``mo_hdiff.f90``); T63 goes to del8.
        self.assertEqual(int(echam_lmidatm_orders(106, 9, user).max()), 3)
        self.assertEqual(int(echam_lmidatm_orders(85, 9, user).max()), 4)

    def test_layers_must_match_the_table(self):
        user = self._table((0, 10, 20, 95))
        with self.assertRaisesRegex(ValueError, "layers=47 but the hybrid levels"):
            echam_lmidatm_orders(63, 47, user)

    def test_auto_maps_a_user_table_without_the_fallback_warning(self):
        import logging
        user = self._table((0, 10, 20, 30, 40, 55, 70, 80, 90, 95))
        with self.assertNoLogs("jcm.diffusion", level=logging.WARNING):
            d = DiffusionFilter.auto(63, user.layers, "hybrid", user)
        self.assertEqual(len(d.level_orders_temp), 9)
        d.validate_layers(9)
        # without a table the unknown count still takes the warned fallback
        with self.assertLogs("jcm.diffusion", level="WARNING"):
            fallback = DiffusionFilter.auto(63, 9, "hybrid")
        self.assertIsNone(fallback.level_orders_temp)



class UpperDissipationTest(unittest.TestCase):
    """SPEEDY's stratospheric drag (``tdrs``) and extra diffusion (``thds``)."""

    DT = 1800.0

    def _dycore(self, **upper):
        import dataclasses

        from jcm.dycore.dinosaur.dycore import DinosaurDycore
        from jcm.physics.speedy.speedy_coords import get_speedy_coords
        from jcm.terrain import TerrainData

        coords = get_speedy_coords(layers=8, spectral_truncation=21)
        diffusion = dataclasses.replace(DiffusionFilter.default(), **upper)
        return DinosaurDycore(coords=coords, terrain=TerrainData.aquaplanet(coords),
                              dt_seconds=self.DT, diffusion=diffusion)

    def _apply(self, dycore):
        import jax

        grid = dycore.coords.horizontal
        state = dycore.initial_state(None, random_seed=0)
        key = jax.random.split(jax.random.PRNGKey(1), 3)
        shape = state.vorticity.shape
        state = state.replace(
            vorticity=grid.clip_wavenumbers(jax.random.normal(key[0], shape)),
            divergence=grid.clip_wavenumbers(jax.random.normal(key[1], shape)),
            temperature_variation=grid.clip_wavenumbers(
                jax.random.normal(key[2], shape)))
        filt = dycore._make_upper_dissipation_filter()
        out = filt(state, state)
        as_np = lambda s: (np.asarray(s.vorticity), np.asarray(s.divergence),  # noqa: E731
                           np.asarray(s.temperature_variation))
        return as_np(state), as_np(out), grid

    def test_off_by_default_adds_no_filter(self):
        d = self._dycore()
        self.assertIsNone(d._make_upper_dissipation_filter())
        self.assertEqual(len(d._filters), len(self._dycore(upper_drag_timescale=1e6)._filters) - 1)

    def test_drag_damps_only_the_top_layer_zonal_mean_wind(self):
        tau = 2.0 * 86400.0
        before, after, grid = self._apply(self._dycore(upper_drag_timescale=tau))
        expect = 1.0 / (1.0 + self.DT / tau)
        for b, a in zip(before[:2], after[:2]):          # vorticity, divergence
            npt.assert_allclose(a[0, 0, :], b[0, 0, :] * expect, rtol=1e-6)
            npt.assert_array_equal(a[0, 1:, :], b[0, 1:, :])   # anomalies untouched
            npt.assert_array_equal(a[1:], b[1:])               # other layers untouched
        npt.assert_array_equal(after[2], before[2])            # no temperature drag

    def test_diffusion_damps_the_largest_wavenumber_at_the_stated_rate(self):
        tau = 6.0 * 3600.0
        d = self._dycore(upper_diffusion_timescale=tau)
        before, after, grid = self._apply(d)
        eig = np.abs(np.asarray(grid.laplacian_eigenvalues))
        elap = eig / eig.max()
        expect = 1.0 / (1.0 + self.DT / tau * elap)
        self.assertAlmostEqual(expect[-1], 1.0 / (1.0 + self.DT / tau))
        for b, a in zip(before, after):        # vorticity, divergence, temperature
            npt.assert_allclose(a[0], b[0] * expect[None, :], rtol=1e-6)
            npt.assert_array_equal(a[1:], b[1:])

    def test_taper_reaches_zero_at_the_given_sigma(self):
        from jcm.diffusion import upper_level_weights

        sigma = np.array([0.025, 0.095, 0.2, 0.35])
        npt.assert_array_equal(upper_level_weights(sigma), [1, 0, 0, 0])
        npt.assert_allclose(upper_level_weights(sigma, 0.2),
                            [1.0, (0.2 - 0.095) / 0.175, 0.0, 0.0])
        with self.assertRaises(ValueError):
            upper_level_weights(sigma, 0.025)

    def test_taper_reaches_deeper_layers(self):
        tau = 86400.0
        before, after, _ = self._apply(self._dycore(upper_drag_timescale=tau,
                                                    upper_taper_sigma=0.2))
        # SPEEDY L8 centres 0.025, 0.095, 0.2, ...: layers 0 and 1 are damped
        self.assertTrue(np.any(after[0][1, 0] != before[0][1, 0]))
        npt.assert_array_equal(after[0][2:], before[0][2:])

    def test_nonpositive_timescale_is_rejected(self):
        with self.assertRaises(ValueError):
            self._dycore(upper_drag_timescale=0.0)._make_upper_dissipation_filter()

    def test_hydra_door_converts_units_and_defaults_off(self):
        from omegaconf import OmegaConf

        from jcm.runners import build_diffusion

        grid = {"layers": 8, "spectral_truncation": 21, "vertical": "sigma"}
        cfg = OmegaConf.create({"diffusion": {"kind": "default", "scale": 1.0,
                                              "upper": {"drag_timescale_days": 10.0,
                                                        "diffusion_timescale_hours": 12.0,
                                                        "taper_sigma": 0.1}},
                                "grid": grid})
        f = build_diffusion(cfg)
        self.assertEqual(f.upper_drag_timescale, 10.0 * 86400.0)
        self.assertEqual(f.upper_diffusion_timescale, 12.0 * 3600.0)
        self.assertEqual(f.upper_taper_sigma, 0.1)
        off = OmegaConf.create({"diffusion": {"kind": "default", "upper": {
            "drag_timescale_days": None, "diffusion_timescale_hours": None,
            "taper_sigma": None}}, "grid": grid})
        self.assertFalse(build_diffusion(off).has_upper_dissipation)


if __name__ == "__main__":
    unittest.main()
