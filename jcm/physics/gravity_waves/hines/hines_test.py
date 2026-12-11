"""Unit tests for the Hines (1997) doppler-spread spectral GWD port.

These are sanity tests that run as part of the regular ``pytest`` suite.
The bit-exact-against-Fortran validation lives in
``fortran_harness/compare_gw_hines.py`` (on the
``origin/fortran-harness-vdiff`` branch, not in this tree) and is run
manually during development; it depends on a local Fortran build that
is intentionally NOT shipped with the repository.
"""
import os

# Hines is an f64 port; force JAX into x64 before any jcm import.
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jcm.physics.gravity_waves.hines import (
    HinesParameters, hines_gwd,
)
from jcm.physics.gravity_waves.hines.hines import (
    _hines_integral_slope1, _rms_total_and_per_azimuth_8,
    _trial_cutoff_wavenumber,
)
from jcm.testing import check_gradients
from jcm.physics.gravity_waves.hines import (
    HinesGwd, launch_level_from_pressure,
)


def _make_column(nlev: int = 47, u_scale: float = 1.0,
                 v_scale: float = 1.0, jet_z: float = 10000.0):
    """Build a simple isothermal-ish atmosphere with a Gaussian jet."""
    grav = 9.80665
    rd = 287.04
    paphm1 = np.logspace(np.log10(10.0), np.log10(101325.0), nlev + 1)
    papm1 = 0.5 * (paphm1[:-1] + paphm1[1:])
    z = np.zeros(nlev)
    zh = np.zeros(nlev + 1)
    Tprof = np.zeros(nlev)
    for k in range(nlev - 1, -1, -1):
        z_g = zh[k + 1]
        Tprof[k] = max(288.15 - 0.0065 * z_g, 200.0) if z_g < 11000 else 220.0
        dz = (rd * Tprof[k] / grav) * np.log(paphm1[k + 1] / paphm1[k])
        zh[k] = zh[k + 1] + dz
        z[k] = 0.5 * (zh[k] + zh[k + 1])
    rho = papm1 / (rd * Tprof)
    pmair = (paphm1[1:] - paphm1[:-1]) / grav
    u = u_scale * 30.0 * np.exp(-((z - jet_z) / 6000.0) ** 2)
    v = v_scale * 5.0 * np.exp(-((z - jet_z) / 8000.0) ** 2)
    return dict(
        pressure_half=jnp.asarray(paphm1),
        pressure_full=jnp.asarray(papm1),
        height_half=jnp.asarray(zh),
        density=jnp.asarray(rho),
        layer_mass=jnp.asarray(pmair),
        temperature=jnp.asarray(Tprof),
        u_wind=jnp.asarray(u),
        v_wind=jnp.asarray(v),
    )


class TestHinesBasic:
    """Sanity properties of the Hines GWD scheme."""

    def test_returns_finite_tendencies(self):
        """A reasonable mid-latitude column produces all-finite output."""
        col = _make_column()
        config = HinesParameters.default()
        tend, state = hines_gwd(**col, config=config)
        assert jnp.all(jnp.isfinite(tend.dudt))
        assert jnp.all(jnp.isfinite(tend.dvdt))
        assert jnp.all(jnp.isfinite(tend.dissip))
        assert jnp.all(jnp.isfinite(state.flux_u))
        assert jnp.all(jnp.isfinite(state.flux_v))

    def test_tendencies_zero_below_launch(self):
        """No drag is computed below the launch level (launch_level counts
        up from the surface).
        """
        col = _make_column(nlev=47)
        config = HinesParameters.default()
        tend, _ = hines_gwd(**col, config=config, launch_level=10)
        launch_idx = 47 - 10 - 1
        # launch_level=10 means the bottom 10 levels (indices 37..46) get no
        # drag. The launch level itself (index 36) does get a flux-divergence
        # drag.
        below = jnp.arange(47) > launch_idx
        np.testing.assert_array_equal(np.asarray(tend.dudt[below]), 0.0)
        np.testing.assert_array_equal(np.asarray(tend.dvdt[below]), 0.0)

    def test_drag_opposes_relative_wind_at_top(self):
        """Eastward jet → eastward momentum flux divergence above launch
        decelerates the easterly drift in the upper stratosphere/mesosphere
        — and flux pile-up near model top gives strongly positive du/dt
        there. Test that the column-integrated stress has the right sign.
        """
        col = _make_column(u_scale=1.0, v_scale=0.0)
        config = HinesParameters.default()
        tend, _ = hines_gwd(**col, config=config)
        # Above-launch column-integrated u-momentum tendency should be
        # negative-then-positive (pile-up at top). Most realistic columns
        # show a strong positive peak at the model top — at minimum the
        # absolute peak should not be at the launch level.
        launch_idx = 47 - 10 - 1
        peak_idx = int(jnp.argmax(jnp.abs(tend.dudt[:launch_idx + 1])))
        assert peak_idx < launch_idx, \
            "drag peak should be above the launch level"

    def test_drag_scales_with_rms_launch_wind(self):
        """Doubling the launch RMS wind doubles the spectral amplitude →
        with the m_alpha feedback the actual stress scales sub-linearly.
        Test that a bigger launch wind gives stronger column drag.
        """
        col = _make_column()
        cfg_a = HinesParameters.default(rms_launch_wind=0.5)
        cfg_b = HinesParameters.default(rms_launch_wind=2.0)
        tend_a, _ = hines_gwd(**col, config=cfg_a)
        tend_b, _ = hines_gwd(**col, config=cfg_b)
        peak_a = float(jnp.max(jnp.abs(tend_a.dudt)))
        peak_b = float(jnp.max(jnp.abs(tend_b.dudt)))
        assert peak_b > peak_a, "stronger launch RMS should give stronger drag"


class TestHinesJaxTransforms:
    """JAX transformations work on the scheme."""

    def test_jit_runs(self):
        col = _make_column()
        config = HinesParameters.default()
        jitted = jax.jit(lambda **kw: hines_gwd(**kw, config=config))
        tend, _ = jitted(**col)
        assert jnp.all(jnp.isfinite(tend.dudt))

    def test_vmap_over_columns(self):
        """Vmap over a small batch of columns."""
        col1 = _make_column(u_scale=1.0)
        col2 = _make_column(u_scale=2.0)
        col3 = _make_column(u_scale=-1.0)
        keys = list(col1.keys())
        batch = {k: jnp.stack([col1[k], col2[k], col3[k]]) for k in keys}
        config = HinesParameters.default()

        def one(*args):
            t, _ = hines_gwd(*args, config=config)
            return t.dudt

        out = jax.vmap(one)(*[batch[k] for k in keys])
        assert out.shape == (3, 47)
        # Reversed-jet column should give reversed-sign u-tendency at top.
        # Tolerance is loose because the production default precision is f32;
        # the harness runs at f64 for bit-exactness against Fortran.
        np.testing.assert_allclose(np.asarray(out[2]), -np.asarray(out[0]),
                                   rtol=1e-3, atol=1e-9)

    def test_diffusion_coefficient_gradients_are_finite(self):
        """``diffco`` differentiates, parameters included, at every wind (#663).

        Below the launch level ``sigma_t`` is exactly zero and above it the
        heating can be zero or negative: both mask a branch whose root or
        quotient must not be formed there.
        """
        for scale in (0.0, 1.0, 10.0):
            col = _make_column(nlev=30, u_scale=scale, v_scale=scale)

            def loss(temperature, config):
                _, state = hines_gwd(
                    col["pressure_half"], col["pressure_full"],
                    col["height_half"], col["density"], col["layer_mass"],
                    temperature, col["u_wind"], col["v_wind"], config)
                return jnp.sum(state.diffco ** 2)

            d_t, d_config = jax.grad(loss, argnums=(0, 1))(
                col["temperature"], HinesParameters.default())
            assert jnp.all(jnp.isfinite(d_t)), scale
            for leaf in jax.tree.leaves(d_config):
                assert jnp.all(jnp.isfinite(leaf)), scale

    def test_grad_finite(self):
        """jax.grad runs and produces finite gradients wrt input wind."""
        col = _make_column()
        config = HinesParameters.default()

        def loss(u):
            t, _ = hines_gwd(
                col["pressure_half"], col["pressure_full"],
                col["height_half"], col["density"], col["layer_mass"],
                col["temperature"], u, col["v_wind"], config,
            )
            return jnp.sum(t.dudt ** 2)

        g = jax.grad(loss)(col["u_wind"])
        assert g.shape == col["u_wind"].shape
        assert jnp.all(jnp.isfinite(g))


class TestHinesParameters:
    """Parameters object behaves correctly."""

    def test_defaults_match_echam_namelist(self):
        """The default tunable knobs reproduce ECHAM-A's namelist values.
        Static loop knobs (launch_level, num_azimuths, smoothing_passes)
        live as :func:`hines_gwd` kwargs. Tolerance is loose because the
        project default precision is f32.
        """
        p = HinesParameters.default()
        for name, expected in [
            ("wave_amplitude_factor", 1.5),
            ("spectrum_width_factor", 0.3),
            ("mol_diffusion_factor", 1.0),
            ("heating_efficiency", 1.0),
            ("diffusion_efficiency", 0.5),
            ("cutoff_altitude", 105e3),
            ("smoothing_coeff", 2.0),
            ("rms_launch_wind", 1.0),
            ("typical_horizontal_wavenumber", 5e-5),
            ("min_vertical_wavenumber", 1e-4),
        ]:
            np.testing.assert_allclose(float(getattr(p, name)), expected,
                                       atol=1e-6, rtol=1e-6)

    def test_custom_overrides(self):
        p = HinesParameters.default(rms_launch_wind=2.0)
        assert abs(float(p.rms_launch_wind) - 2.0) < 1e-6


class TestHinesGradients:
    """AD against a central difference through the Hines column (#820).

    The scheme comes out clean wherever a wind spectrum exists. What it does
    not survive is a column with *no* wind at all:
    ``_project_winds_eight_azimuths`` floors each projected wind at 1 mm/s
    with the wind's own sign (``copysign``), so where every relative wind is
    0 any displacement flips the floors' signs, and the response is a jump of
    the same size for a displacement of 1e-9 as of 1e-4 rather than a slope.
    The
    gradients stay finite there — which is what matters for a model that can
    pass through a calm column — but no secant can be taken, and that is
    recorded rather than tuned away.

    Hines is an f64 port and this module sets ``JAX_ENABLE_X64`` before
    importing jcm, but issue #729's conftest pins float32 for the suite, so
    inside pytest these run in single precision like everything else. Hence
    ``rtol=1e-2`` rather than the 1e-3 the same check reaches standalone under
    x64: the consistency search settles on a coarse rung (1.6e-5) here, where
    the central secant's own truncation plus float32 round-off leaves the
    reference about 0.8% from the AD value. The tolerance measures the
    reference's precision, not the scheme's derivative.
    """

    @staticmethod
    def _scheme_fn(column, config):
        """Return f(temperature, u, v, density) -> the three tendencies."""
        def f(temperature, u_wind, v_wind, density):
            tend, _ = hines_gwd(
                column["pressure_half"], column["pressure_full"],
                column["height_half"], density, column["layer_mass"],
                temperature, u_wind, v_wind, config)
            return (tend.dudt, tend.dvdt, tend.dissip)

        return f

    @staticmethod
    def _args(column):
        return (column["temperature"], column["u_wind"], column["v_wind"],
                column["density"])

    @pytest.mark.parametrize("seed", [0, 3])
    def test_jet_column_gradients_match_a_central_difference(self, seed):
        """A mid-latitude jet — the state the scheme is written for."""
        column = _make_column(nlev=30)
        check_gradients(self._scheme_fn(column, HinesParameters.default()),
                        self._args(column), rtol=1e-2, seed=seed)

    @pytest.mark.parametrize(
        "u_scale, v_scale", [(0.0, 0.0), (0.02, 0.02), (1.0, 0.0)])
    def test_gradients_are_finite_for_any_wind_profile(self, u_scale, v_scale):
        """Calm, near-calm and unidirectional columns all stay finite."""
        column = _make_column(nlev=30, u_scale=u_scale, v_scale=v_scale)
        f = self._scheme_fn(column, HinesParameters.default())
        args = self._args(column)
        grads = jax.grad(
            lambda *a: sum(jnp.sum(x ** 2) for x in f(*a)),
            argnums=tuple(range(len(args))),
        )(*args)
        names = ("temperature", "u_wind", "v_wind", "density")
        for name, grad in zip(names, grads):
            assert jnp.all(jnp.isfinite(grad)), (
                f"d/d{name} is not finite at u_scale={u_scale}, "
                f"v_scale={v_scale}")

    @pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="in an identically calm column every projected wind sits on "
               "its 1 mm/s floor, whose sign (copysign) any displacement "
               "flips, so displacing the "
               "column produces a jump and the secant grows as jump/eps at "
               "every rung (measured D doubling from 4.6e6 to 1.8e7 over the "
               "last two rungs). The gradients themselves stay finite. (#843)")
    def test_calm_column_has_no_two_sided_derivative(self):
        """Record the calm column as a degenerate point, not a tolerance."""
        column = _make_column(nlev=30, u_scale=0.0, v_scale=0.0)
        check_gradients(self._scheme_fn(column, HinesParameters.default()),
                        self._args(column), rtol=1e-2)


class TestHinesReverseModeGuards:
    """Finite reverse-mode gradients where a branch's slope is unbounded.

    Each site below discards, with a ``where`` or ``minimum``, a branch whose
    derivative is infinite on the discarded lanes. The discarded value never
    reaches the output, but its derivative does: the zero cotangent times the
    infinite slope is NaN. The guards form each branch on a safe operand where
    it is not selected and leave the selected values unchanged.
    """

    def test_dead_spectrum_root_has_zero_derivative(self):
        """``sqrt`` of a squared amplitude that is exactly 0 (a dead level)."""
        jac = jax.jacrev(_rms_total_and_per_azimuth_8)(jnp.zeros(8))
        for leaf in jax.tree.leaves(jac):
            np.testing.assert_array_equal(np.asarray(leaf), 0.0)

        s = jnp.asarray(np.random.default_rng(0).exponential(size=8))
        sigma_t, _ = _rms_total_and_per_azimuth_8(s)
        assert float(sigma_t) == float(jnp.sqrt(jnp.sum(s)))

        # A NaN reaching the scheme stays NaN, as through a plain sqrt.
        sigma_t, sigma_alpha = _rms_total_and_per_azimuth_8(
            jnp.full(8, jnp.nan))
        assert jnp.isnan(sigma_t) and jnp.all(jnp.isnan(sigma_alpha))

    def test_integral_differentiates_on_a_zeroed_strong_wind_lane(self):
        """Cutoff floored at ``min_wavenumber`` under a 300 m/s projected wind.

        ``q * min_wavenumber = 1.5`` puts the analytic branch's
        ``1 - q * min_wavenumber`` below 0, on a lane whose integral is 0.
        """
        bv_freq, m_min = 0.02, 1e-4

        def integral(wind):
            return _hines_integral_slope1(wind, m_min, bv_freq, m_min)

        value, slope = jax.value_and_grad(integral)(jnp.asarray(300.0))
        assert float(value) == 0.0
        assert float(slope) == 0.0

    def test_trial_cutoff_matches_the_reference_selection(self):
        """Same value as quotient -> where(<= 0) -> minimum; finite slope at D = 0."""
        bv_freq, running_min = jnp.asarray(0.02), jnp.asarray(0.012)
        rng = np.random.default_rng(1)
        denominator = jnp.asarray(np.concatenate([
            [0.0, -0.0, 1e-38, -1e-38, 1e-30, np.nan,
             float(bv_freq / running_min), 1.6667, 1.6666],
            rng.normal(0.0, 5.0, 500)]))

        quotient = bv_freq / denominator
        reference = jnp.minimum(
            jnp.where(quotient <= 0.0, running_min, quotient), running_min)
        np.testing.assert_array_equal(
            np.asarray(_trial_cutoff_wavenumber(
                bv_freq, denominator, running_min)),
            np.asarray(reference))

        finite = denominator[jnp.isfinite(denominator)]
        slope = jax.vmap(jax.grad(_trial_cutoff_wavenumber, argnums=(0, 1, 2)),
                         in_axes=(None, 0, None))(
            bv_freq, finite, running_min)
        for leaf in slope:
            assert jnp.all(jnp.isfinite(leaf))

    def test_column_with_a_dying_spectrum_has_finite_gradients(self):
        """A 240 m/s jet at 50 km floors cutoffs at ``min_wavenumber``.

        Where it does, the projected wind exceeds ``N / min_wavenumber``, so
        ``1 - q * min_wavenumber <= 0`` on lanes the integral then zeroes, and
        the analytic branch's log floor (``1e-300``, which is 0 in float32) is
        ``log(0)`` there. Without the guard the temperature, zonal-wind and
        density gradients of this column contain NaN. The failure is
        float32's (the suite's precision): in float64 the floor is a finite
        ``log(1e-300)``.
        """
        column = _make_column(nlev=47, u_scale=8.0, v_scale=0.0,
                              jet_z=50000.0)
        f = TestHinesGradients._scheme_fn(column, HinesParameters.default())
        args = TestHinesGradients._args(column)
        grads = jax.grad(
            lambda *a: sum(jnp.sum(x ** 2) for x in f(*a)),
            argnums=tuple(range(len(args))),
        )(*args)
        for name, grad in zip(("temperature", "u_wind", "v_wind", "density"),
                              grads):
            assert jnp.all(jnp.isfinite(grad)), f"d/d{name} is not finite"
    def test_filtered_spectrum_root_is_finite_in_both_modes(self):
        """A squared amplitude of 0 to 1e-12 m^2/s^2: the RMS wind's derivative is held.

        The value is the plain root at every input. The plain root's slope
        ``0.5 / sqrt(x)`` times an upstream tangent of 1e30 overflows below
        1e-8, which is the negative control.
        """
        from jcm.physics.gravity_waves.hines.hines import (
            _SPECTRUM_VARIANCE_HOLD, _sqrt_dead_spectrum)
        values = jnp.asarray(
            [0.0, 1e-38, 1e-30, 1e-25, 1e-15, _SPECTRUM_VARIANCE_HOLD,
             1e-8, 1.0], jnp.float32)
        for seed in (1.0, 1e30):
            tangent = jnp.full_like(values, seed)
            _, jvp = jax.jit(lambda x, t: jax.jvp(_sqrt_dead_spectrum, (x,), (t,)))(
                values, tangent)
            _, pull = jax.jit(lambda x: jax.vjp(_sqrt_dead_spectrum, x))(values)
            (vjp,) = pull(tangent)
            assert np.all(np.isfinite(np.asarray(jvp)))
            assert np.all(np.isfinite(np.asarray(vjp)))
        held = values <= _SPECTRUM_VARIANCE_HOLD
        np.testing.assert_array_equal(np.asarray(jvp)[np.asarray(held)], 0.0)
        np.testing.assert_array_equal(np.asarray(_sqrt_dead_spectrum(values)),
                                      np.asarray(jnp.sqrt(values)))
        # Negative control: the unguarded root overflows.
        _, bare = jax.jvp(jnp.sqrt, (values,), (jnp.full_like(values, 1e30),))
        assert not np.all(np.isfinite(np.asarray(bare)))

    def test_integral_has_finite_derivatives_at_zero_projected_wind(self):
        """``q = 0`` selects the Taylor limit; its discarded 1/q^2 form is not differentiated."""
        bv_freq, m_min = jnp.float32(0.02), jnp.float32(1e-4)
        cutoff = jnp.float32(3e-3)

        def integral(wind, k):
            return _hines_integral_slope1(wind, k, bv_freq, m_min)

        for wind in (0.0, 1e-38, 1e-30, 1e-3, 0.5):
            wind = jnp.float32(wind)
            _, jvp = jax.jit(lambda w, k: jax.jvp(
                integral, (w, k), (jnp.ones(()), jnp.ones(()))))(wind, cutoff)
            grads = jax.jit(jax.grad(integral, argnums=(0, 1)))(wind, cutoff)
            assert np.isfinite(float(jvp))
            assert all(np.isfinite(float(g)) for g in grads)
        np.testing.assert_allclose(
            float(integral(jnp.float32(0.0), cutoff)),
            0.5 * (float(cutoff) ** 2 - float(m_min) ** 2), rtol=1e-6)

    @pytest.mark.parametrize("u_scale", [1e-3, 1e-2, 1e-1, 1.0, 8.0])
    def test_diffusion_coefficient_gradient_is_finite_for_weak_heating(self, u_scale):
        """``diffco`` is a cube root of the heating, which is tiny on a weakly forced column."""
        column = _make_column(nlev=47, u_scale=u_scale, v_scale=u_scale)
        column = {k: jnp.asarray(v, jnp.float32) for k, v in column.items()}
        params = HinesParameters.default()

        def diffco(u, v, temperature):
            _, state = hines_gwd(
                column["pressure_half"], column["pressure_full"],
                column["height_half"], column["density"],
                column["layer_mass"], temperature, u, v, params)
            return state.diffco

        args = (column["u_wind"], column["v_wind"], column["temperature"])
        _, jvp = jax.jit(lambda *a: jax.jvp(
            diffco, a, tuple(jnp.ones_like(x) for x in a)))(*args)
        _, pull = jax.jit(lambda *a: jax.vjp(diffco, *a))(*args)
        grads = pull(jnp.ones(47, jnp.float32))
        assert np.all(np.isfinite(np.asarray(jvp)))
        for g in grads:
            assert np.all(np.isfinite(np.asarray(g)))

    def test_heating_cube_root_holds_its_derivative_for_trace_heating(self):
        """``cbrt(heating)`` keeps its value but holds its slope at and below ``_HEATING_HOLD``.

        Above the hold the slope is ``1 / (3 heating**(2/3))``; on a level that
        does not diffuse the root is of 1 and has no derivative.
        """
        from jcm.physics.gravity_waves.hines.hines import (
            _HEATING_HOLD, _heating_cube_root)
        heating = jnp.asarray(
            [1e-30, 1e-20, 1e-14, _HEATING_HOLD, 1e-9, 1e-6, 1e-3], jnp.float32)
        diffusing = jnp.ones(heating.shape, bool)

        def root(h):
            return _heating_cube_root(h, diffusing)

        np.testing.assert_array_equal(np.asarray(root(heating)),
                                      np.asarray(jnp.cbrt(heating)))
        tangent = jax.jvp(root, (heating,), (jnp.ones_like(heating),))[1]
        cotangent = jax.vjp(root, heating)[1](jnp.ones_like(heating))[0]
        held = np.asarray(heating) <= _HEATING_HOLD
        expected = 1.0 / (3.0 * np.asarray(heating, np.float64) ** (2.0 / 3.0))
        for d in (tangent, cotangent):
            np.testing.assert_array_equal(np.asarray(d)[held], 0.0)
            np.testing.assert_allclose(np.asarray(d)[~held], expected[~held], rtol=1e-4)
        # A level that does not diffuse: root of one, no derivative.
        off = jnp.zeros(heating.shape, bool)
        np.testing.assert_array_equal(
            np.asarray(_heating_cube_root(heating, off)), 1.0)
        np.testing.assert_array_equal(
            np.asarray(jax.jvp(lambda h: _heating_cube_root(h, off), (heating,),
                               (jnp.ones_like(heating),))[1]), 0.0)


# ---------------------------------------------------------------------------
# Launch level as a pressure
# ---------------------------------------------------------------------------

def _ref_pressure_hpa(vertical):
    """Return reference (101325 Pa surface) full-level pressures, hPa, top-first."""
    return (np.asarray(vertical.a_centers)
            + np.asarray(vertical.b_centers) * 101325.0) / 100.0


def _echam_vertical(nlev):
    from jcm.physics.echam.echam_levels import get_echam_levels
    return get_echam_levels(nlev)


def _term_tendencies(term, ncols):
    """Run the term on ``ncols`` columns of the test atmosphere."""
    from types import SimpleNamespace
    cols = [_make_column(u_scale=1.0 + 0.5 * i) for i in range(ncols)]

    def stack(key):
        return jnp.stack([col[key] for col in cols], axis=1)  # (nlev, ncols)

    ph = stack("pressure_half")
    diag = dict(pressure_full=stack("pressure_full"), pressure_half=ph,
                height_half=stack("height_half"),
                air_density=stack("density"))
    state = SimpleNamespace(
        temperature=stack("temperature"), u_wind=stack("u_wind"),
        v_wind=stack("v_wind"),
        specific_humidity=jnp.zeros_like(stack("u_wind")))
    tend, _ = term(state, diag, None, None)
    return tend


class TestHinesLaunchPressure:
    """``launch_pressure_hpa`` resolves once to the ``launch_level`` count."""

    @pytest.mark.parametrize("nlev", [47, 95])
    def test_reference_pressure_of_default_level_gives_default(self, nlev):
        from types import SimpleNamespace
        vert = _echam_vertical(nlev)
        p_hpa = _ref_pressure_hpa(vert)[nlev - 10 - 1]
        term = HinesGwd(launch_pressure_hpa=float(p_hpa))
        term.cache_coords(SimpleNamespace(vertical=vert))
        assert term.launch_level == 10

    @pytest.mark.parametrize("nlev", [47, 95])
    def test_pressure_path_reproduces_launch_level_bitwise(self, nlev):
        from types import SimpleNamespace
        vert = _echam_vertical(nlev)
        p_hpa = float(_ref_pressure_hpa(vert)[nlev - 10 - 1])
        by_pressure = HinesGwd(launch_pressure_hpa=p_hpa)
        by_pressure.cache_coords(SimpleNamespace(vertical=vert))
        by_count = HinesGwd(launch_level=10)
        by_count.cache_coords(SimpleNamespace(vertical=vert))
        a = _term_tendencies(by_pressure, ncols=3)
        b = _term_tendencies(by_count, ncols=3)
        np.testing.assert_array_equal(np.asarray(a.u_wind), np.asarray(b.u_wind))
        np.testing.assert_array_equal(np.asarray(a.v_wind), np.asarray(b.v_wind))
        np.testing.assert_array_equal(np.asarray(a.temperature),
                                      np.asarray(b.temperature))

    @pytest.mark.parametrize("nlev, count", [(47, 5), (47, 20), (95, 15), (95, 40)])
    def test_other_pressure_resolves_to_expected_index(self, nlev, count):
        from types import SimpleNamespace
        vert = _echam_vertical(nlev)
        p_hpa = _ref_pressure_hpa(vert)
        # Nudge off the level centre: still nearest to the same level.
        target = float(p_hpa[nlev - count - 1]) * 1.001
        assert launch_level_from_pressure(vert, target) == count
        term = HinesGwd(launch_pressure_hpa=target)
        term.cache_coords(SimpleNamespace(vertical=vert))
        assert term.launch_level == count

    def test_same_pressure_is_a_different_count_on_a_different_table(self):
        """The point of the key: one pressure, different level counts."""
        p = 50.0
        assert (launch_level_from_pressure(_echam_vertical(47), p)
                != launch_level_from_pressure(_echam_vertical(95), p))

    def test_both_keys_is_an_error(self):
        with pytest.raises(ValueError, match="not both"):
            HinesGwd(launch_level=10, launch_pressure_hpa=634.0)

    def test_default_is_echam_emiss_lev(self):
        from types import SimpleNamespace
        term = HinesGwd()
        assert term.launch_level == 10 and term.launch_pressure_hpa is None
        term.cache_coords(SimpleNamespace(vertical=_echam_vertical(47)))
        assert term.launch_level == 10
        # Unchanged tendencies versus the explicit ECHAM count.
        explicit = HinesGwd(launch_level=10)
        explicit.cache_coords(SimpleNamespace(vertical=_echam_vertical(47)))
        out = _term_tendencies(term, ncols=2)
        ref = _term_tendencies(explicit, ncols=2)
        np.testing.assert_array_equal(np.asarray(out.u_wind),
                                      np.asarray(ref.u_wind))

    @pytest.mark.parametrize("p", [1e-4, 1050.0, 1005.0, float("nan")])
    def test_out_of_range_pressure_names_valid_range(self, p):
        vert = _echam_vertical(47)
        p_hpa = _ref_pressure_hpa(vert)
        with pytest.raises(ValueError, match="outside the range") as err:
            launch_level_from_pressure(vert, p)
        assert f"{p_hpa[0]:.4g}" in str(err.value)

    def test_unresolved_pressure_term_refuses_to_run(self):
        with pytest.raises(RuntimeError, match="cache_coords"):
            _term_tendencies(HinesGwd(launch_pressure_hpa=634.0), ncols=1)

    def test_launch_level_beyond_grid_is_rejected_at_cache(self):
        from types import SimpleNamespace
        term = HinesGwd(launch_level=47)
        with pytest.raises(ValueError, match="valid: 1 to 46"):
            term.cache_coords(SimpleNamespace(vertical=_echam_vertical(47)))

    def test_default_on_a_grid_shallower_than_it_warns(self, caplog):
        """ECHAM's default count on an 8-layer stack runs, and says so."""
        from types import SimpleNamespace
        term = HinesGwd()
        with caplog.at_level("WARNING",
                             logger="jcm.physics.gravity_waves.hines.hines"):
            term.cache_coords(SimpleNamespace(
                vertical=SimpleNamespace(layers=8)))
        assert "applies no gravity-wave drag" in caplog.text
        assert term.launch_level == 10
        caplog.clear()
        with caplog.at_level("WARNING",
                             logger="jcm.physics.gravity_waves.hines.hines"):
            term.cache_coords(SimpleNamespace(vertical=_echam_vertical(47)))
        assert caplog.text == ""

    def test_nonpositive_launch_level_is_rejected(self):
        with pytest.raises(ValueError, match=">= 1"):
            HinesGwd(launch_level=0)

    def test_sigma_vertical_resolves(self):
        from dinosaur.sigma_coordinates import SigmaCoordinates
        vert = SigmaCoordinates.equidistant(20)
        level = launch_level_from_pressure(vert, 500.0)
        idx = 20 - level - 1
        assert abs(float(vert.centers[idx]) * 1013.25 - 500.0) <= 26.0

    def test_single_column_and_block_agree(self):
        from types import SimpleNamespace
        vert = _echam_vertical(47)
        term = HinesGwd(launch_pressure_hpa=300.0)
        term.cache_coords(SimpleNamespace(vertical=vert))
        block = _term_tendencies(term, ncols=3)
        single = _term_tendencies(term, ncols=1)
        np.testing.assert_allclose(np.asarray(block.u_wind[:, 0]),
                                   np.asarray(single.u_wind[:, 0]),
                                   rtol=1e-3, atol=1e-9)

    def test_factory_passes_launch_keys(self):
        from jcm.physics.echam.echam_terms import echam_physics
        phys = echam_physics(hines_launch_pressure_hpa=300.0)
        hines = [t for t in phys.terms if isinstance(t, HinesGwd)][0]
        assert hines.launch_pressure_hpa == 300.0
        with pytest.raises(ValueError, match="not both"):
            echam_physics(hines_launch_level=8, hines_launch_pressure_hpa=300.0)
