"""Tests for the shared cloud microphysics utilities."""

from math import pi

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jcm.constants as c
from .cloud_utils import (
    ICE_RADIUS_BASE_HOLD,
    TKE_LAMINAR_HOLD,
    air_dynamic_viscosity,
    breadth_factor,
    cloud_base_search,
    convective_detrainment_droplet_number,
    eff_ice_crystal_radius,
    eff_liquid_droplet_radius,
    ice_fall_speed_air_density_factor,
    ice_volume_mean_radius,
    ice_volume_mean_radius_schumann,
    latent_heat_over_cp,
    moist_isobaric_heat_capacity,
    safe_cbrt_quotient,
    stratiform_activation_at_cloud_base,
    turbulent_updraft_velocity,
)
from .lohmann_2m_params import CloudParams2M
from jcm.testing import check_gradients

_EPS = 1.1920929e-7  # float32 machine epsilon, as CloudParams2M.eps


def _echam_reference_radius(qc_in_cloud, air_density, cdnc_m3):
    """ECHAM6 ``mo_cloud_optics.f90`` form: 62.035 um * kappa * (LWC/N)^(1/3)
    with LWC in g/m^3 and N in cm^-3 — an independent recomputation of the law.
    """
    zfact = 1.0e6 * (3.0e-9 / (4.0 * pi * c.rhow)) ** (1.0 / 3.0)
    kappa = 4.5e-10 * cdnc_m3 + 1.18
    lwc_gm3 = qc_in_cloud * air_density * 1.0e3
    cdnc_cm3 = cdnc_m3 * 1.0e-6
    return zfact * kappa * (lwc_gm3 / cdnc_cm3) ** (1.0 / 3.0)


class TestSafeCbrtQuotient:
    """#1130's shared helper, factored out after a review round found the
    hand-copied split-cube-root fix missing its numerator-underflow guard
    (jcm #866) at two of the three sites it was ported to.
    """

    def test_matches_plain_quotient_cube_root_where_safe(self):
        num = jnp.array([1.0e-4, 2.0, 27.0])
        den = jnp.array([1.0, 4.0, 3.0])
        valid = jnp.array([True, True, True])
        got = safe_cbrt_quotient(num, den, valid)
        want = (num / den) ** (1.0 / 3.0)
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-6)

    def test_invalid_branch_is_one_with_zero_gradient(self):
        num = jnp.array([0.0, 5.0])
        den = jnp.array([0.0, 2.0])
        valid = jnp.array([False, True])
        got = safe_cbrt_quotient(num, den, valid)
        assert float(got[0]) == 1.0

        def total(num, den):
            return jnp.sum(safe_cbrt_quotient(num, den, valid))

        g_num, g_den = jax.grad(total, argnums=(0, 1))(num, den)
        assert float(g_num[0]) == 0.0 and float(g_den[0]) == 0.0

    def test_gradient_finite_at_a_zero_numerator_marked_valid(self):
        """A zero numerator marked ``valid`` has a held (zero) derivative.

        The cube root of an exactly empty reservoir has an infinite slope; the
        helper holds it, so a ``valid`` that forgets ``numerator != 0`` (every
        call site folds it in: ``eff_liquid_droplet_radius``,
        ``riming_collection_efficiency``, ``het_mxphase_freezing``) still
        yields a finite derivative.
        """
        num = jnp.array(0.0)
        den = jnp.array(1.0)
        g = jax.grad(lambda n: safe_cbrt_quotient(n, den, jnp.array(True)))(num)
        # A zero reservoir is held: its derivative is exactly zero, not the
        # cube root's infinite slope.
        assert float(g) == 0.0

    def test_gradient_finite_for_tiny_numerator_over_wide_denominator_range(self):
        """The #1130 overflow grid, through the shared helper directly."""
        num = jnp.asarray(1.0e-30, jnp.float32)
        for den in (1.0e-12, 1.0e-9, 1.0, 1.0e6, 1.0e10):
            dd = jnp.asarray(den, jnp.float32)
            valid = jnp.array(True)

            def total(num, den):
                return safe_cbrt_quotient(num, den, valid)

            g_num, g_den = jax.grad(total, argnums=(0, 1))(num, dd)
            assert np.isfinite(float(g_num)), den
            assert np.isfinite(float(g_den)), den


class TestEffLiquidDropletRadius:
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("seed", [0.0, 1.0])
    def test_gradient_finite_when_positive_liquid_base_underflows(self, dtype, seed):
        # The liquid remains a positive normal number, but the radius-base
        # arithmetic underflows. Guarding liquid > 0 alone misses this case.
        with jax.enable_x64(dtype == np.float64):
            qc = jnp.asarray([16*np.finfo(dtype).tiny, 0., 1e-4, -1e-4, 1e-4], dtype=dtype)
            rho = jnp.ones_like(qc)
            cdnc = jnp.full_like(qc, 1e8)
            flag = jnp.asarray([True, True, True, True, False])
            base = jax.jit(lambda q, r, n: (3./(4.*pi*c.rhow))*q*r/n)(qc, rho, cdnc)
            assert float(qc[0]) > 0.
            assert float(base[0]) == 0.

            def objective(q, r, n, weight):
                radius = eff_liquid_droplet_radius(q, r, n, _EPS, flag)
                return weight*jnp.sum(radius), radius

            (value, radius), gradients = jax.jit(jax.value_and_grad(
                objective, argnums=(0, 1, 2), has_aux=True,
            ))(qc, rho, cdnc, jnp.asarray(seed, dtype=dtype))
            assert np.isfinite(value)
            np.testing.assert_array_equal(np.asarray(radius)[[0, 1, 3, 4]], 0.)
            assert float(radius[2]) > 0.
            for gradient in gradients:
                assert np.all(np.isfinite(gradient))
                np.testing.assert_array_equal(np.asarray(gradient)[[0, 1, 3, 4]], 0.)
                if seed == 0.:
                    np.testing.assert_array_equal(gradient, 0.)
            if seed:
                np.testing.assert_allclose(
                    gradients[0][2], radius[2]/(3.*qc[2]), rtol=2e-5,
                )

    def test_matches_echam_reference_law(self):
        qc = np.array([2.0e-4, 5.0e-5, 1.0e-3])
        rho = np.array([1.0, 0.8, 1.2])
        cdnc = np.array([1.0e8, 5.0e7, 2.0e8])

        got = eff_liquid_droplet_radius(
            jnp.asarray(qc), jnp.asarray(rho), jnp.asarray(cdnc), _EPS,
        )
        np.testing.assert_allclose(
            np.asarray(got), _echam_reference_radius(qc, rho, cdnc), rtol=1e-5,
        )

    def test_hand_computed_value(self):
        # qc = 2e-4 kg/kg, rho = 1 kg/m^3, N = 1e8 m^-3 (100 cm^-3):
        # kappa = 1.225, 62.0345 * (0.2/100)^(1/3) = 7.8157 um -> 9.574 um.
        got = eff_liquid_droplet_radius(
            jnp.array(2.0e-4), jnp.array(1.0), jnp.array(1.0e8), _EPS,
        )
        np.testing.assert_allclose(float(got), 9.5742, rtol=1e-4)

    def test_zero_liquid_is_exactly_zero(self):
        qc = jnp.array([0.0, 1.0e-4, 0.0, -1.0e-9])
        got = eff_liquid_droplet_radius(
            qc, jnp.array(1.0), jnp.array(1.0e8), _EPS,
        )
        # ECHAM writes 0 for a liquid-free layer (``re_droplets2d``).
        assert float(got[0]) == 0.0
        assert float(got[2]) == 0.0
        assert float(got[3]) == 0.0
        assert float(got[1]) > 0.0

    def test_liquid_cloud_flag_masks_to_exact_zero(self):
        qc = jnp.full((3,), 1.0e-4)
        flag = jnp.array([True, False, True])
        got = eff_liquid_droplet_radius(
            qc, jnp.array(1.0), jnp.array(1.0e8), _EPS, liquid_cloud_flag=flag,
        )
        assert float(got[1]) == 0.0
        assert float(got[0]) > 0.0 and float(got[2]) > 0.0

    def test_increases_with_liquid_water_at_fixed_cdnc(self):
        qc = jnp.array([1.0e-5, 1.0e-4, 1.0e-3])
        got = eff_liquid_droplet_radius(
            qc, jnp.array(1.0), jnp.array(1.0e8), _EPS,
        )
        assert np.all(np.diff(np.asarray(got)) > 0.0)
        # Cube-root scaling: a 10x LWC increase is a 10^(1/3) radius increase.
        np.testing.assert_allclose(
            float(got[1] / got[0]), 10.0 ** (1.0 / 3.0), rtol=1e-4,
        )

    def test_gradient_finite_at_zero_liquid(self):
        # The cube root's derivative is infinite at 0; the double-``where``
        # guard is what stops the reverse pass returning NaN there.
        def total(qc):
            return jnp.sum(
                eff_liquid_droplet_radius(
                    qc, jnp.full((3,), 1.0), jnp.full((3,), 1.0e8), _EPS,
                )
            )

        grad_zero = jax.grad(total)(jnp.zeros((3,)))
        assert jnp.all(jnp.isfinite(grad_zero))
        assert np.all(np.asarray(grad_zero) == 0.0)

        grad_mixed = jax.grad(total)(jnp.array([0.0, 1.0e-4, 0.0]))
        assert jnp.all(jnp.isfinite(grad_mixed))
        assert float(grad_mixed[1]) > 0.0

    def test_cdnc_gradient_finite_at_zero_liquid(self):
        def total(cdnc):
            return jnp.sum(
                eff_liquid_droplet_radius(
                    jnp.zeros((3,)), jnp.full((3,), 1.0), cdnc, _EPS,
                )
            )

        grad = jax.grad(total)(jnp.full((3,), 1.0e8))
        assert jnp.all(jnp.isfinite(grad))

    def test_uses_breadth_factor(self):
        cdnc = jnp.array(2.0e8)
        got = eff_liquid_droplet_radius(
            jnp.array(1.0e-4), jnp.array(1.0), cdnc, _EPS,
        )
        base = (3.0 / (4.0 * pi * c.rhow)) * 1.0e-4 * 1.0 / 2.0e8
        np.testing.assert_allclose(
            float(got),
            float(1.0e6 * breadth_factor(cdnc) * base ** (1.0 / 3.0)),
            rtol=1e-6,
        )

    # #1130's own reported floor: ECHAM's cqtmin / cloud_optics.py's
    # ``_NUMBER_FLOOR_PER_M3``, 1e-12 m^-3. This is the production floor the
    # radiation and the 2-moment microphysics actually pass; it is 1e5 times
    # smaller than this file's generic ``_EPS`` (the float32 machine
    # epsilon, a convenience default for tests of the raw function that
    # don't care which floor), and the bug's overflow is specific to a
    # floor this small (see ``test_upstream_unsplit_form_overflows_...``,
    # which does NOT reproduce at ``_EPS``).
    _ISSUE_EPS = 1.0e-12

    @staticmethod
    def _unsplit_quotient_form(qc, rho, cdnc, eps, breadth=None, divide=jnp.divide):
        """Return the pre-#1130 form: cube root of the QUOTIENT, not split.

        Kept here (not imported) so the comparison is against upstream's own
        expression, not a refactor of it: ``radius_base = q·rho/max(N,eps)``,
        ``radius = 1e6·breadth·radius_base**(1/3)``, masked to 0 off the
        ``liquid`` branch exactly as the current code masks its split form.
        ``breadth=None`` matches ``eff_liquid_droplet_radius``'s own default
        (Peng & Lohmann ``breadth_factor(cdnc)``), so a caller comparing the
        two forms without naming a breadth gets the same one on both sides.
        """
        if breadth is None:
            breadth = breadth_factor(cdnc)
        has_liquid = qc > 0.0
        radius_base = (
            divide((3.0 / (4.0 * pi * c.rhow)) * qc * rho, jnp.maximum(cdnc, eps))
        )
        has_liquid = jnp.logical_and(has_liquid, radius_base != 0.0)
        radius_base = jnp.where(has_liquid, radius_base, 1.0)
        radius = 1.0e6 * breadth * radius_base ** (1.0 / 3.0)
        return jnp.where(has_liquid, radius, 0.0)

    def test_matches_unsplit_quotient_form_to_rounding(self):
        """#1130: splitting the cube root changes the primal by rounding only.

        A 273-point grid of liquid (0 to 3 g/kg, log-spaced, plus 0) and
        droplet number (0 to 1e10 m^-3, log-spaced, plus 0), float32 and
        float64, at the issue's own floor (1e-12). Bound: <= 3 ulp in
        float32 (``np.spacing``), <= 4e-16 relative in float64. The issue
        states 2 ulp for the quotient of two cube roots; the denominator
        enters as ``N ** (-1/3)`` and is multiplied in (the form XLA
        compiles that quotient to), which adds one rounding.
        """
        qc_grid = np.concatenate([[0.0], np.geomspace(1.0e-12, 3.0e-3, 12)])
        n_grid = np.concatenate([[0.0], np.geomspace(1.0, 1.0e10, 20)])
        qc, n = np.meshgrid(qc_grid, n_grid, indexing="ij")
        qc, n = qc.ravel(), n.ravel()
        for dtype, rtol in ((np.float32, None), (np.float64, 4e-16)):
            with jax.enable_x64(dtype == np.float64):
                qq = jnp.asarray(qc, dtype)
                nn = jnp.asarray(n, dtype)
                rho = jnp.ones_like(qq)
                eps = dtype(self._ISSUE_EPS)
                got = eff_liquid_droplet_radius(qq, rho, nn, eps)
                want = self._unsplit_quotient_form(qq, rho, nn, eps)
                if rtol is None:
                    diff_ulps = np.abs(np.asarray(got) - np.asarray(want)) / np.where(
                        np.asarray(want) != 0, np.spacing(np.asarray(want)), 1.0,
                    )
                    assert np.all(diff_ulps <= 3.0), diff_ulps.max()
                else:
                    np.testing.assert_allclose(
                        np.asarray(got), np.asarray(want), rtol=rtol, atol=0.0,
                    )

    def test_upstream_unsplit_form_overflows_the_float32_reverse_pass(self):
        """#1130's reproduction with the historical inverse-square AD rule.

        A trace of liquid (q ~ 1e-30 kg/kg, well under the ~1e-22 kg/kg
        threshold the issue names) over a droplet number at or just above
        the 1e-12 m^-3 floor: d/dN is NaN at N = 0 and -inf just above it in
        the unsplit form with that rule, finite in the current (split) code,
        same primal. JAX's current division need not reproduce the old rule.
        """
        from jcm.testing import inverse_square_quotient

        qc = jnp.asarray(1.0e-30, jnp.float32)
        rho = jnp.asarray(0.9, jnp.float32)
        eps = jnp.float32(self._ISSUE_EPS)
        for n in (0.0, 1.0e-9):
            nn = jnp.asarray(n, jnp.float32)
            g_old = jax.grad(
                lambda n: self._unsplit_quotient_form(
                    qc, rho, n, eps, divide=inverse_square_quotient),
            )(nn)
            g_new = jax.grad(
                lambda n: eff_liquid_droplet_radius(qc, rho, n, eps),
            )(nn)
            assert not np.isfinite(float(g_old)), (n, float(g_old))
            assert np.isfinite(float(g_new)), (n, float(g_new))
            np.testing.assert_allclose(
                float(eff_liquid_droplet_radius(qc, rho, nn, eps)),
                float(self._unsplit_quotient_form(qc, rho, nn, eps)),
                rtol=1e-6,
            )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_gradients_finite_across_liquid_and_number_grid(self, dtype):
        """#1130: d/dN and d/dq_l finite for N at/near the floor and q_l tiny.

        N in {0, 1e-9, 1e-12} (the issue's own points) plus the wide range
        this PR's sweep found other sites fail at (1 to 1e10 m^-3, ordinary
        droplet numbers); q_l from 1e-30 (far below any physical liquid) to
        1e-2 kg/kg (a thick cloud). Uses the issue's own floor (1e-12), not
        this file's generic ``_EPS`` convenience value.
        """
        with jax.enable_x64(dtype == np.float64):
            q_vals = [0.0, 1.0e-30, 1.0e-20, 1.0e-12, 1.0e-9, 1.0e-6, 1.0e-4, 1.0e-2]
            n_vals = [0.0, 1.0e-9, 1.0e-12, 1.0, 1.0e3, 1.0e6, 1.0e8, 1.0e10]
            qc, n = np.meshgrid(np.asarray(q_vals, dtype), np.asarray(n_vals, dtype),
                                indexing="ij")
            qc, n = qc.ravel(), n.ravel()
            rho = jnp.full(qc.shape, dtype(0.9))
            eps = dtype(self._ISSUE_EPS)

            def total(qc, n):
                return jnp.sum(eff_liquid_droplet_radius(qc, rho, n, eps))

            g_q, g_n = jax.grad(total, argnums=(0, 1))(
                jnp.asarray(qc), jnp.asarray(n),
            )
            assert bool(jnp.all(jnp.isfinite(g_q))), np.asarray(g_q)
            assert bool(jnp.all(jnp.isfinite(g_n))), np.asarray(g_n)
            # Not vacuous: the radius responds to the liquid for at least the
            # strictly-positive (q, N) pairs.
            assert float(jnp.max(jnp.abs(g_q))) > 0.0


class TestIceVolumeMeanRadius:
    """The ``prid`` contract: a VOLUME-mean radius in METRES (#725).

    ``update_in_cloud_water`` inverts this as
    ``N = rho*q_i / ((4/3)*pi*prid^3*rho_ice)``, so the unit is load-bearing:
    returning the microns that ``eff_ice_crystal_radius`` produces understates
    crystal number by ~1e18, pinning ICNC at ``icemin`` and saturating the ice
    effective radius at ``ceffmax``.
    """

    _P = CloudParams2M.default()

    def test_result_is_metres_not_microns(self):
        # Realistic cirrus: 0.01 g/m^3 in-cloud IWC, 50 crystals per litre.
        r = ice_volume_mean_radius(
            jnp.array([1.0e-2]), jnp.array([5.0e4]), self._P,
        )
        # A crystal radius in metres is O(1e-5); in microns it would be O(10).
        assert jnp.all(r > 1.0e-6) and jnp.all(r < 1.0e-3), r

    def test_matches_the_zrih_plate_chain(self):
        ice_gm3, icnc = jnp.array([1.0e-2]), jnp.array([5.0e4])
        # Independent transcription: Lohmann (2008) r_eff, clip, and the
        # zrih plate relation of ECHAM precip_formation_cold.
        base = ice_gm3 / (self._P.fact_PK * icnc)
        r_eff = np.clip(
            0.5e4 * base ** (1.0 / self._P.pow_PK),
            self._P.ceffmin, self._P.ceffmax,
        )
        zrih = -2261.0 + np.sqrt(5113188.0 + 2809.0 * r_eff**3)
        expected = 1.0e-6 * zrih ** (1.0 / 3.0)
        got = ice_volume_mean_radius(ice_gm3, icnc, self._P)
        np.testing.assert_allclose(got, expected, rtol=1e-5)

    def test_inverts_to_a_physical_crystal_number(self):
        """Round-trip: the radius must return ICNC to the order it came from.

        This is the property the #725 bug broke -- the number came back ~1e18
        too small, so every cell fell to the ``icemin`` floor.
        """
        icnc_in, ice_gm3 = 5.0e4, 1.0e-2
        r = float(ice_volume_mean_radius(
            jnp.array([ice_gm3]), jnp.array([icnc_in]), self._P,
        )[0])
        # N = rho*q_i / ((4/3) pi r^3 rho_ice), with rho*q_i = IWC in kg/m^3.
        n_back = (ice_gm3 * 1.0e-3) / (4.0 / 3.0 * pi * r**3 * float(self._P.rhoice))
        assert 1.0e3 < n_back < 1.0e7, n_back
        assert n_back > 100.0 * float(self._P.icemin)

    def test_larger_ice_gives_larger_crystals(self):
        icnc = jnp.full((3,), 5.0e4)
        r = ice_volume_mean_radius(jnp.array([1e-3, 1e-2, 1e-1]), icnc, self._P)
        assert jnp.all(jnp.diff(r) > 0.0)

    def test_gradient_is_finite_at_zero_ice(self):
        g = jax.grad(
            lambda x: ice_volume_mean_radius(x, jnp.array([5.0e4]), self._P).sum(),
        )(jnp.array([0.0]))
        assert jnp.all(jnp.isfinite(g)), g


class TestEchamUtilityFormulas2M:
    """Pin the 2M scheme's ECHAM utility fields against hand-computed values.

    Each expected number below was evaluated by hand, in double precision,
    from the Fortran expression named in the test, at three states: 500 hPa /
    253 K, 300 hPa / 233 K and 900 hPa / 280 K. A change to any of these
    formulas fails here.
    """

    _P = CloudParams2M.default()

    def test_air_dynamic_viscosity_is_echam_pviscos(self):
        # mo_cloud_utils.f90:132
        #   pviscos = (1.512 + 0.0052*(ptm1 - 233.15))*1e-5
        t = jnp.array([253.0, 233.0, 280.0])
        np.testing.assert_allclose(
            air_dynamic_viscosity(t), [1.61522e-5, 1.51122e-5, 1.75562e-5],
            rtol=1e-6)

    def test_viscosity_is_not_the_thermal_conductivity(self):
        # zkair = 4.1867e-3*(5.69 + 0.017*(T - tmelt)) (mo_cloud_micro_2m.f90:715)
        # is ~0.022 W/m/K; the viscosity of air is ~1.6e-5 kg/m/s.
        visc = float(air_dynamic_viscosity(jnp.array(253.0)))
        assert 1.4e-5 < visc < 1.8e-5, visc

    def test_ice_fall_speed_factor_is_echam_paaa(self):
        # mo_cloud_utils.f90:129
        #   paaa = (papm1/30000)**(-0.178) * (ptm1/233)**(-0.394)
        p = jnp.array([5.0e4, 3.0e4, 9.0e4])
        t = jnp.array([253.0, 233.0, 280.0])
        np.testing.assert_allclose(
            ice_fall_speed_air_density_factor(p, t),
            [0.8839336560446575, 1.0, 0.7649453081492176], rtol=1e-6)

    def test_turbulent_updraft_is_echam_zvervx_tke_term(self):
        # mo_cloud_micro_2m.f90:814-815
        #   ztmp1_2d = 100*fact_tke*SQRT(ptkem1);  ztmp1_2d(:,klev) = 0
        # Levels top-first: the last entry is the lowest level.
        tke = jnp.array([0.5, 2.0, 0.1, 0.0, 3.0])
        np.testing.assert_allclose(
            turbulent_updraft_velocity(tke, self._P),
            [49.49747468305833, 98.99494936611666, 22.135943621178654,
             0.0, 0.0],
            rtol=1e-6)

    def test_turbulent_updraft_broadcasts_over_columns(self):
        """Vertical on axis 0: a (nlev, ncols) block matches each column."""
        tke = jnp.array([[0.5, 2.0], [0.1, 0.0], [3.0, 1.0]])
        block = turbulent_updraft_velocity(tke, self._P)
        for j in range(tke.shape[1]):
            np.testing.assert_allclose(
                block[:, j], turbulent_updraft_velocity(tke[:, j], self._P))
        np.testing.assert_array_equal(block[-1], 0.0)

    def test_turbulent_updraft_gradient_finite_at_zero_tke(self):
        g = jax.grad(
            lambda x: turbulent_updraft_velocity(x, self._P).sum(),
        )(jnp.array([0.0, 0.0, 0.0]))
        assert jnp.all(jnp.isfinite(g)), g

    def test_wbf_radius_is_echam_schumann_conversion(self):
        # mo_cloud_micro_2m.f90:4069 prvolmean = MAX(1e-6, conv_effr2mvr*1e-6*prieff)
        # with prieff the Lohmann (2008) r_eff clipped to [10, 150] um:
        #   0.01 g/m3, 5e4 /m3  -> r_eff 68.2478 um  -> 61.4230 um
        #   0.001 g/m3, 1e5 /m3 -> r_eff 20.3432 um  -> 18.3089 um
        #   0.05 g/m3, 2e3 /m3  -> r_eff 480 um, clipped to 150 -> 135 um
        ice = jnp.array([1.0e-2, 1.0e-3, 5.0e-2])
        icnc = jnp.array([5.0e4, 1.0e5, 2.0e3])
        np.testing.assert_allclose(
            ice_volume_mean_radius_schumann(ice, icnc, self._P),
            [6.142299068876813e-05, 1.8308900872019986e-05, 1.35e-4],
            rtol=1e-5)

    def test_wbf_radius_differs_from_the_aggregation_radius(self):
        """At the 150 um clip the aggregation radius is a third of the WBF one.

        The plate ``zrih`` radius is ECHAM's for aggregation only.
        """
        ice, icnc = jnp.array([5.0e-2]), jnp.array([2.0e3])
        wbf = float(ice_volume_mean_radius_schumann(ice, icnc, self._P)[0])
        agg = float(ice_volume_mean_radius(ice, icnc, self._P)[0])
        np.testing.assert_allclose(agg, 4.565022535069957e-05, rtol=1e-5)
        assert wbf / agg > 2.9


class TestCloudUtilsGradients:
    """AD against a central difference for the radius helpers (#820).

    All green. ``ice_volume_mean_radius`` carries the ``zrih`` plate
    ``-2261 + sqrt(5113188 + 2809*r**3)`` inversion, whose square root would
    be the obvious hazard; the ``ceffmin``/``ceffmax`` clip above it keeps the
    argument near 5e6 and the operating points below stay inside the clip, so
    the derivative is ordinary. A point on the clip itself would report the
    clip's kink rather than anything about the inversion.
    """

    _PARAMS = CloudParams2M.default()

    def test_ice_volume_mean_radius(self):
        """Cirrus-like ice contents and crystal numbers, inside the clip."""
        check_gradients(
            lambda ice, number: ice_volume_mean_radius(
                ice, number, self._PARAMS),
            (jnp.array([1.0e-3, 1.0e-2, 5.0e-2]),
             jnp.array([1.0e4, 5.0e4, 2.0e5])),
            rtol=1e-3)

    def test_ice_volume_mean_radius_schumann(self):
        """The same operating points, through the 0.9·r_eff conversion."""
        check_gradients(
            lambda ice, number: ice_volume_mean_radius_schumann(
                ice, number, self._PARAMS),
            (jnp.array([1.0e-3, 1.0e-2, 5.0e-2]),
             jnp.array([1.0e4, 5.0e4, 2.0e5])),
            rtol=1e-3)

    def test_ice_fall_speed_air_density_factor(self):
        """Upper and lower troposphere; both powers are smooth there."""
        check_gradients(
            ice_fall_speed_air_density_factor,
            (jnp.array([3.0e4, 5.0e4, 9.0e4]),
             jnp.array([233.0, 253.0, 280.0])),
            rtol=1e-3)

    def test_turbulent_updraft_velocity(self):
        """Positive TKE above the lowest level (which is a constant 0)."""
        check_gradients(
            lambda tke: turbulent_updraft_velocity(tke, self._PARAMS)[:-1],
            (jnp.array([0.1, 0.5, 2.0, 1.0]),),
            rtol=1e-3)

    def test_eff_liquid_droplet_radius(self):
        """Liquid contents well above the eps guard on the denominator."""
        check_gradients(
            lambda q, rho, cdnc: eff_liquid_droplet_radius(q, rho, cdnc, _EPS),
            (jnp.array([1.0e-5, 2.0e-4, 8.0e-4]),
             jnp.array([0.6, 0.9, 1.15]),
             jnp.array([3.0e7, 1.0e8, 2.0e8])),
            rtol=1e-3)

    def test_breadth_factor(self):
        """Linear in CDNC, so this is a pure regression fence."""
        check_gradients(breadth_factor, (jnp.array([3.0e7, 1.0e8, 2.0e8]),),
                        rtol=1e-3)


class TestMoistHeatCapacity:
    """The moist-cp latent-heat factors both cloud ports share (#706).

    ECHAM builds ``zlvdcp = alv/pcair``, ``zlsdcp = als/pcair`` with the MOIST
    heat capacity ``pcair = cpd + cpd·vtmpc2·max(q,0) = cpd·(1 + vtmpc2·q)``
    (mo_cloud.f90:412-414, mo_cloud_micro_2m.f90:534/844-848). These pin the
    helper against that hand-computed reference at dry and moist extremes.
    """

    def test_dry_air_recovers_L_over_cpd(self):
        """At q = 0 the factors collapse to the plain dry ``L/cpd``."""
        lvdcp, lsdcp = latent_heat_over_cp(jnp.array(0.0))
        np.testing.assert_allclose(float(lvdcp), c.alhc / c.cpd, rtol=1e-6)
        np.testing.assert_allclose(float(lsdcp), c.alhs / c.cpd, rtol=1e-6)
        np.testing.assert_allclose(
            float(moist_isobaric_heat_capacity(jnp.array(0.0))), c.cpd, rtol=1e-6)

    def test_matches_hand_computed_pcair(self):
        """Heat capacity and both ratios equal the ECHAM ``pcair`` values."""
        vtmpc2 = c.cpv / c.cpd - 1.0
        for q in (0.0, 5.0e-3, 1.8e-2, 3.5e-2):
            cp_ref = c.cpd * (1.0 + vtmpc2 * q)      # = cpd + (cpv-cpd)*q
            cp = float(moist_isobaric_heat_capacity(jnp.array(q)))
            np.testing.assert_allclose(cp, cp_ref, rtol=1e-6)
            lvdcp, lsdcp = latent_heat_over_cp(jnp.array(q))
            np.testing.assert_allclose(float(lvdcp), c.alhc / cp_ref, rtol=1e-6)
            np.testing.assert_allclose(float(lsdcp), c.alhs / cp_ref, rtol=1e-6)

    def test_moist_factor_is_smaller_and_of_the_right_size(self):
        """Moist cp lowers the heating factor: ~1.5 % at tropical q, up to ~3 %.

        The shift is ``vtmpc2·q`` (``cp`` up, ``L/cp`` down by the same
        fraction to first order). Assert both the SIGN (moist heating factor
        below dry — the systematic tropical-boundary-layer over-heating #706
        removes) and the MAGNITUDE at a tropical humidity and at a moist
        extreme.
        """
        vtmpc2 = float(c.cpv / c.cpd - 1.0)          # ~0.861
        lvdcp_dry = c.alhc / c.cpd

        # Tropical boundary layer q ~ 18 g/kg: ~1.5 % smaller.
        lvdcp_trop, _ = latent_heat_over_cp(jnp.array(1.8e-2))
        shift_trop = 1.0 - float(lvdcp_trop) / lvdcp_dry
        assert 0.0 < shift_trop
        np.testing.assert_allclose(shift_trop, vtmpc2 * 1.8e-2 / (1.0 + vtmpc2 * 1.8e-2),
                                   rtol=2e-3)
        assert 0.013 < shift_trop < 0.017

        # A moist extreme q ~ 35 g/kg approaches the ~3 % the issue cites.
        lvdcp_hot, _ = latent_heat_over_cp(jnp.array(3.5e-2))
        shift_hot = 1.0 - float(lvdcp_hot) / lvdcp_dry
        assert 0.028 < shift_hot < 0.031

    def test_negative_humidity_is_clamped(self):
        """A spectral-ringing q < 0 cannot drive cp below dry ``cpd``."""
        cp_neg = float(moist_isobaric_heat_capacity(jnp.array(-5.0e-3)))
        np.testing.assert_allclose(cp_neg, c.cpd, rtol=1e-6)

    def test_factors_are_per_level_arrays(self):
        """A humidity profile yields per-level factors that track it."""
        q = jnp.array([0.0, 1.0e-2, 2.0e-2])
        lvdcp, lsdcp = latent_heat_over_cp(q)
        assert lvdcp.shape == (3,)
        # Monotonically decreasing with humidity.
        assert float(lvdcp[0]) > float(lvdcp[1]) > float(lvdcp[2])
        assert float(lsdcp[0]) > float(lsdcp[1]) > float(lsdcp[2])


# ---------------------------------------------------------------------------
# #955: stratiform activation at cloud base + detrained convective droplets
# ---------------------------------------------------------------------------

#: A 3-level column, top-first: level 0 is clear (the model top), levels 1
#: and 2 form one contiguous cloud run whose base (clear below it, or the
#: surface) is level 2.
_NLEV3 = 3
_CLOUD_FRACTION_3 = jnp.array([0.0, 0.6, 0.6])
_PARAMS = CloudParams2M.default()


class TestCloudBaseSearch:
    """Direct checks of :func:`cloud_base_search`, ECHAM's ``get_cloud_bounds``."""

    def test_single_run_base_is_the_level_nearest_the_surface(self):
        is_base, base_level_index, above_base_mask = cloud_base_search(
            _CLOUD_FRACTION_3, _PARAMS)
        np.testing.assert_array_equal(is_base, [False, False, True])
        np.testing.assert_array_equal(base_level_index, [-1, 2, 2])
        np.testing.assert_array_equal(above_base_mask, [False, True, False])

    def test_surface_level_is_always_its_own_base(self):
        """The boundary case ``get_cloud_bounds`` gives for free (no level below)."""
        cf = jnp.array([0.0, 0.0, 0.7])
        is_base, base_level_index, above_base_mask = cloud_base_search(
            cf, _PARAMS)
        np.testing.assert_array_equal(is_base, [False, False, True])
        np.testing.assert_array_equal(base_level_index, [-1, -1, 2])
        np.testing.assert_array_equal(above_base_mask, [False, False, False])

    def test_disjoint_cloud_runs_each_get_their_own_base(self):
        """Two separate cloud decks (a gap of clear air between them)."""
        cf = jnp.array([0.6, 0.0, 0.6, 0.6, 0.0, 0.7])
        is_base, base_level_index, above_base_mask = cloud_base_search(
            cf, _PARAMS)
        np.testing.assert_array_equal(
            is_base, [True, False, False, True, False, True])
        np.testing.assert_array_equal(
            base_level_index, [0, -1, 3, 3, -1, 5])
        np.testing.assert_array_equal(
            above_base_mask, [False, False, True, False, False, False])

    def test_both_shapes_agree(self):
        """A ``(nlev,)`` column and its ``(nlev, ncols)`` broadcast agree per column."""
        cf_a = _CLOUD_FRACTION_3
        cf_b = jnp.array([0.0, 0.0, 0.8])
        stacked = jnp.stack([cf_a, cf_b], axis=1)
        is_base_a, base_a, above_a = cloud_base_search(cf_a, _PARAMS)
        is_base_b, base_b, above_b = cloud_base_search(cf_b, _PARAMS)
        is_base_s, base_s, above_s = cloud_base_search(stacked, _PARAMS)
        np.testing.assert_array_equal(is_base_s[:, 0], is_base_a)
        np.testing.assert_array_equal(is_base_s[:, 1], is_base_b)
        np.testing.assert_array_equal(base_s[:, 0], base_a)
        np.testing.assert_array_equal(base_s[:, 1], base_b)
        np.testing.assert_array_equal(above_s[:, 0], above_a)
        np.testing.assert_array_equal(above_s[:, 1], above_b)


def _activation_case(**overrides):
    """Build a 3-level column (level 2 = cloud base, level 1 = above it, level 0 = clear).

    Defaults put every one of the four ECHAM triggers (``mo_cloud_micro_2m.f90``
    742-747) FALSE at the base, so the control case is a no-op; each test
    overrides exactly one to isolate it.
    """
    case = dict(
        droplet_number=jnp.array([1.0e7, 5.0e7, 5.0e7]),      # > cdnc_min (4e7)
        cdnc_min=jnp.full(_NLEV3, 4.0e7),
        activated_cdnc=jnp.array([0.0, 9.0e7, 9.0e7]),
        temperature_m1=jnp.full(_NLEV3, 280.0),                # > cthomi everywhere
        liquid_tendency_mass=jnp.full(_NLEV3, -1.0e-5),        # not growing
        cloud_fraction=_CLOUD_FRACTION_3,
        cloud_fraction_prev=_CLOUD_FRACTION_3,                 # cover did not grow
        water_supersaturation=jnp.full(_NLEV3, -0.1),          # subsaturated
    )
    case.update(overrides)
    return case


class TestStratiformActivationAtCloudBase:
    """Hand-computed checks of each of ECHAM's four cloud-base triggers (#955)."""

    def test_control_case_triggers_nothing(self):
        case = _activation_case()
        out = stratiform_activation_at_cloud_base(**case, params=_PARAMS)
        np.testing.assert_allclose(out, case["droplet_number"])

    def test_trigger_droplet_number_at_or_below_cdnc_min(self):
        case = _activation_case(
            droplet_number=jnp.array([1.0e7, 5.0e7, 4.0e7]))   # base == cdnc_min
        out = stratiform_activation_at_cloud_base(**case, params=_PARAMS)
        # newly_activated at the base = max(9e7 - 4e7, 0) = 5e7, copied up.
        np.testing.assert_allclose(out, [1.0e7, 9.0e7, 9.0e7])

    def test_trigger_liquid_still_growing(self):
        case = _activation_case(
            liquid_tendency_mass=jnp.array([-1.0e-5, -1.0e-5, 2.0e-5]))
        out = stratiform_activation_at_cloud_base(**case, params=_PARAMS)
        np.testing.assert_allclose(out, [1.0e7, 9.0e7, 9.0e7])

    def test_trigger_cloud_cover_grew(self):
        case = _activation_case(
            cloud_fraction_prev=jnp.array([0.0, 0.6, 0.3]))    # base cover grew
        out = stratiform_activation_at_cloud_base(**case, params=_PARAMS)
        np.testing.assert_allclose(out, [1.0e7, 9.0e7, 9.0e7])

    def test_trigger_water_supersaturation(self):
        case = _activation_case(
            water_supersaturation=jnp.array([-0.1, -0.1, 1.0e-3]))
        out = stratiform_activation_at_cloud_base(**case, params=_PARAMS)
        np.testing.assert_allclose(out, [1.0e7, 9.0e7, 9.0e7])

    def test_cold_base_does_not_activate(self):
        """``temperature_m1 > cthomi`` gates every trigger, even a growing cloud."""
        case = _activation_case(
            cloud_fraction_prev=jnp.array([0.0, 0.6, 0.3]),
            temperature_m1=jnp.full(_NLEV3, 200.0))             # below cthomi
        out = stratiform_activation_at_cloud_base(**case, params=_PARAMS)
        np.testing.assert_allclose(out, case["droplet_number"])

    def test_a_triggered_base_that_gains_no_droplets_does_not_copy_up(self):
        """``activated_cdnc <= droplet_number`` at the base: triggered, but 0 gained."""
        case = _activation_case(
            cloud_fraction_prev=jnp.array([0.0, 0.6, 0.3]),     # triggers the base
            activated_cdnc=jnp.array([0.0, 9.0e7, 5.0e7]))      # <= droplet_number there
        out = stratiform_activation_at_cloud_base(**case, params=_PARAMS)
        np.testing.assert_allclose(out, case["droplet_number"])

    def test_both_shapes_agree(self):
        case_a = _activation_case(
            droplet_number=jnp.array([1.0e7, 5.0e7, 4.0e7]))
        case_b = _activation_case(
            liquid_tendency_mass=jnp.array([-1.0e-5, -1.0e-5, 2.0e-5]))
        stacked = {
            k: jnp.stack([case_a[k], case_b[k]], axis=1) for k in case_a
        }
        out_a = stratiform_activation_at_cloud_base(**case_a, params=_PARAMS)
        out_b = stratiform_activation_at_cloud_base(**case_b, params=_PARAMS)
        out_s = stratiform_activation_at_cloud_base(**stacked, params=_PARAMS)
        np.testing.assert_allclose(out_s[:, 0], out_a)
        np.testing.assert_allclose(out_s[:, 1], out_b)

    def test_gradient_through_the_activated_branch(self):
        """AD vs. a central difference, away from the ``max(·, 0)`` kink.

        The base's droplet number (2e7) sits well clear of ``cdnc_min``
        (4e7) — unlike the hand-computed trigger test, which pins the
        boundary case ``droplet_number == cdnc_min`` exactly, a value a
        finite-difference step could cross and flip the trigger.
        """
        case = _activation_case(
            droplet_number=jnp.array([1.0e7, 5.0e7, 2.0e7]))

        def f(droplet_number, activated_cdnc):
            return stratiform_activation_at_cloud_base(
                droplet_number, case["cdnc_min"], activated_cdnc,
                case["temperature_m1"], case["liquid_tendency_mass"],
                case["cloud_fraction"], case["cloud_fraction_prev"],
                case["water_supersaturation"], _PARAMS)

        check_gradients(
            f, (case["droplet_number"], case["activated_cdnc"]), rtol=1e-3)

def _detrainment_case(**overrides):
    """Build a single-level case: warm liquid detrainment into an existing stratiform cloud."""
    case = dict(
        droplet_number=jnp.array(3.0e7),
        activated_cdnc=jnp.array(6.0e7),
        activated_cdnc_at_convective_base=jnp.array(5.0e7),
        has_convective_cloud_base=jnp.array(True),
        temperature_m1=jnp.array(290.0),           # > tmelt: the warm branch of ll3
        detrainment_is_ice=jnp.array(False),
        detrained_condensate=jnp.array(2.0e-5),
        cloud_fraction=jnp.array(0.5),
        stratiform_liquid=jnp.array(1.0e-4),
    )
    case.update(overrides)
    return case


class TestConvectiveDetrainmentDropletNumber:
    """Hand-computed checks of the ``zqlnuccv`` LWC-weighted blend (#955)."""

    def test_lwc_weighted_blend_matches_hand_computation(self):
        case = _detrainment_case()
        out = convective_detrainment_droplet_number(**case, params=_PARAMS)
        # candidate = min(6e7, 5e7) = 5e7; stratiform_lwc = 1e-4/0.5 = 2e-4;
        # detrained_lwc = 2e-5; blended = (3e7*2e-4 + 5e7*2e-5) / 2.2e-4.
        expected = (3.0e7 * 2.0e-4 + 5.0e7 * 2.0e-5) / 2.2e-4
        assert expected > 3.0e7   # the detrained contribution raises CDNC here
        np.testing.assert_allclose(float(out), expected, rtol=1e-6)

    def test_never_decreases_even_when_the_detrained_number_is_lower(self):
        case = _detrainment_case(
            activated_cdnc_at_convective_base=jnp.array(1.0e7))
        out = convective_detrainment_droplet_number(**case, params=_PARAMS)
        # Unweighted blend would be (3e7*2e-4 + 1e7*2e-5)/2.2e-4 < 3e7; the
        # never-decreasing floor (ECHAM line 939) must still win.
        unweighted_blend = (3.0e7 * 2.0e-4 + 1.0e7 * 2.0e-5) / 2.2e-4
        assert unweighted_blend < 3.0e7
        np.testing.assert_allclose(float(out), 3.0e7, rtol=1e-6)

    def test_no_convective_base_is_a_noop(self):
        case = _detrainment_case(
            has_convective_cloud_base=jnp.array(False))
        out = convective_detrainment_droplet_number(**case, params=_PARAMS)
        np.testing.assert_allclose(float(out), 3.0e7, rtol=1e-6)

    def test_no_detrainment_is_a_noop(self):
        case = _detrainment_case(detrained_condensate=jnp.array(0.0))
        out = convective_detrainment_droplet_number(**case, params=_PARAMS)
        np.testing.assert_allclose(float(out), 3.0e7, rtol=1e-6)

    def test_cold_mixed_phase_wbf_ice_gives_no_liquid_droplet_number(self):
        """Below ``tmelt`` with ``lo2_2d`` true: the detrainment counts as ice."""
        case = _detrainment_case(
            temperature_m1=jnp.array(260.0), detrainment_is_ice=jnp.array(True))
        out = convective_detrainment_droplet_number(**case, params=_PARAMS)
        np.testing.assert_allclose(float(out), 3.0e7, rtol=1e-6)

    def test_both_shapes_agree(self):
        case_a = _detrainment_case()
        case_b = _detrainment_case(
            activated_cdnc_at_convective_base=jnp.array(1.0e7))
        stacked = {k: jnp.stack([case_a[k], case_b[k]]) for k in case_a}
        out_a = convective_detrainment_droplet_number(**case_a, params=_PARAMS)
        out_b = convective_detrainment_droplet_number(**case_b, params=_PARAMS)
        out_s = convective_detrainment_droplet_number(**stacked, params=_PARAMS)
        np.testing.assert_allclose(out_s[0], out_a)
        np.testing.assert_allclose(out_s[1], out_b)

    def test_gradient_through_the_blend(self):
        case = _detrainment_case()

        def f(droplet_number, activated_cdnc, activated_cdnc_at_convective_base):
            return convective_detrainment_droplet_number(
                droplet_number, activated_cdnc,
                activated_cdnc_at_convective_base,
                case["has_convective_cloud_base"], case["temperature_m1"],
                case["detrainment_is_ice"], case["detrained_condensate"],
                case["cloud_fraction"], case["stratiform_liquid"], _PARAMS)

        check_gradients(
            f, (case["droplet_number"], case["activated_cdnc"],
                case["activated_cdnc_at_convective_base"]),
            rtol=1e-3)



def _f32_tangents(fn, *args):
    """Output, all-ones ``jvp`` and all-ones ``vjp`` of ``fn`` in float32 under ``jit``."""
    args = tuple(jnp.asarray(a, jnp.float32) for a in args)
    out, tan = jax.jit(
        lambda *a: jax.jvp(fn, a, tuple(jnp.ones_like(x) for x in a)))(*args)
    _, vjp = jax.jit(lambda *a: jax.vjp(fn, *a))(*args)
    cot = vjp(jnp.ones_like(out))
    return out, tan, cot


def _all_finite(*arrays):
    return all(bool(np.all(np.isfinite(np.asarray(a)))) for a in arrays)


class TestHeldDerivativesOfEmptyReservoirs:
    """Radius laws, the turbulent updraft and the cube-root quotient hold the
    derivative of an empty reservoir (``jcm.guarded_math``): the forward value
    is the plain expression's, the derivative is finite everywhere and exactly
    zero at and below the physical presence threshold.
    """

    _Q = np.array([0.0, 1e-38, 1e-30, 1e-25, 1e-12, 1e-4], np.float32)

    @staticmethod
    def _plain_liquid_radius(q, rho, n):
        """Evaluate the radius law with plain cube roots (the held law's value)."""
        numerator = (3.0 / (4.0 * pi * c.rhow)) * q * rho
        has = (q > 0.0) & (numerator != 0.0)
        root = (jnp.where(has, numerator, 1.0) ** (1.0 / 3.0)
                / jnp.where(has, jnp.maximum(n, _EPS), 1.0) ** (1.0 / 3.0))
        return jnp.where(has, 1.0e6 * (4.5e-10 * n + 1.18) * root, 0.0)

    @pytest.mark.parametrize("n", [0.0, 1e-30, 1.0, 1e8])
    def test_liquid_radius(self, n):
        q = jnp.asarray(self._Q)
        rho = jnp.full_like(q, 0.9)
        nn = jnp.full_like(q, n)
        fn = lambda q_, r_, n_: eff_liquid_droplet_radius(q_, r_, n_, _EPS)  # noqa: E731
        out, tan, cot = _f32_tangents(fn, q, rho, nn)
        assert _all_finite(out, tan, *cot)
        # XLA fuses ``a**(1/3) / b**(1/3)`` differently from the selected
        # roots (<= 2 ulp, equal accuracy against float64), so the value is
        # compared to float32 rounding rather than bit for bit.
        np.testing.assert_allclose(
            np.asarray(jax.jit(fn)(q, rho, nn)),
            np.asarray(jax.jit(self._plain_liquid_radius)(q, rho, nn)),
            rtol=3e-7, atol=0.0)
        # d radius / d q: zero at and below the hold, live above it.
        dq = jax.jit(jax.vmap(jax.grad(
            lambda q_: eff_liquid_droplet_radius(q_, 0.9, 1e8, _EPS))))(q)
        np.testing.assert_array_equal(np.asarray(dq)[:5], 0.0)
        assert float(dq[5]) > 0.0
        # Negative control: the plain law's slope at 1e-25 is above 1e10 and
        # reaches 1e26 at 1e-30, the amplifier the hold removes.
        plain = jax.jit(jax.vmap(jax.grad(
            lambda q_: self._plain_liquid_radius(q_, 0.9, 1e8))))(q)
        assert float(plain[3]) > 1e10

    def test_ice_radius_holds_below_the_radius_base_threshold(self):
        params = CloudParams2M.default()
        iwc = jnp.asarray(self._Q * 1e3)             # g/m3
        icnc = jnp.full_like(iwc, 1e5)
        fn = lambda x, n: eff_ice_crystal_radius(x, n, params)  # noqa: E731
        out, tan, cot = _f32_tangents(fn, iwc, icnc)
        assert _all_finite(out, tan, *cot)
        base = iwc / jnp.maximum(params.fact_PK * jnp.maximum(icnc, params.eps), params.eps)
        plain = 0.5e4 * jnp.where(
            iwc > 0.0, jnp.maximum(base, params.d_epsilon) ** (1.0 / params.pow_PK), 0.0)
        np.testing.assert_array_equal(np.asarray(jax.jit(fn)(iwc, icnc)), np.asarray(plain))
        d_iwc = jax.vmap(jax.grad(fn))(iwc, icnc)
        # The radius-law base is iwc / (fact_PK * icnc) = iwc / 825: cells 2-4
        # (iwc 1e-27, 1e-22, 1e-9 g/m3) have bases of 1e-30 to 1e-12, between
        # the forward floor ``d_epsilon`` and ``ICE_RADIUS_BASE_HOLD`` (1e-9):
        # the value is the power's, the derivative is held.
        np.testing.assert_array_equal(np.asarray(d_iwc)[:5], 0.0)
        assert float(base[4]) < ICE_RADIUS_BASE_HOLD < float(base[5])
        # Above the hold it is the power's own: radius / (pow_PK * iwc).
        np.testing.assert_allclose(
            float(d_iwc[5]), float(out[5] / (params.pow_PK * iwc[5])), rtol=1e-4)
        # Negative control: the plain power's slope in the nearly empty cell.
        d_plain = jax.vmap(jax.grad(lambda x: 0.5e4 * jnp.maximum(
            x / (params.fact_PK * 1e5), params.d_epsilon) ** (1.0 / params.pow_PK)))(iwc)
        assert float(d_plain[2]) > 1e5

    def test_turbulent_updraft_holds_a_laminar_layer(self):
        params = CloudParams2M.default()
        tke = jnp.asarray(
            [[0.0], [1e-38], [1e-30], [1e-12], [TKE_LAMINAR_HOLD], [1e-2], [1.0]],
            jnp.float32)
        out, tan, cot = _f32_tangents(
            lambda t: turbulent_updraft_velocity(t, params), tke)
        assert _all_finite(out, tan, *cot)
        plain = 100.0 * params.fact_tke * jnp.sqrt(tke)
        plain = plain.at[-1].set(0.0)            # lowest level has no turbulent term
        np.testing.assert_array_equal(
            np.asarray(jax.jit(lambda t: turbulent_updraft_velocity(t, params))(tke))[:-1],
            np.asarray(plain)[:-1])
        grads = np.asarray(jax.vmap(jax.grad(
            lambda t: turbulent_updraft_velocity(jnp.stack([t, t]), params)[0]))(tke[:, 0]))
        np.testing.assert_array_equal(grads[:5], 0.0)
        assert grads[5] > 0.0

    def test_cbrt_quotient_holds(self):
        num = jnp.asarray([1e-30, 1e-20, 2.0], jnp.float32)
        den = jnp.asarray([1e-3, 1e3, 4.0], jnp.float32)
        valid = jnp.ones(3, bool)
        held = lambda n, d: safe_cbrt_quotient(  # noqa: E731
            n, d, valid, numerator_hold=1e-12, denominator_hold=1.0)
        out, tan, cot = _f32_tangents(held, num, den)
        assert _all_finite(out, tan, *cot)
        np.testing.assert_array_equal(
            np.asarray(jax.jit(held)(num, den)),
            np.asarray(jax.jit(lambda n, d: safe_cbrt_quotient(n, d, valid))(num, den)))
        g_num = jax.vmap(jax.grad(
            lambda n, d: held(n[None], d[None])[0], argnums=0))(num, den)
        np.testing.assert_array_equal(np.asarray(g_num)[:2], 0.0)
        assert float(g_num[2]) > 0.0
