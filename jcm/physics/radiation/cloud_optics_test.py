"""Unit tests for cloud optics calculations

Tests cloud optical properties including extinction, scattering,
and asymmetry parameters for both water and ice clouds.

Date: 2025-01-10
"""

import jax
import numpy as np
import pytest
import jax.numpy as jnp
from jcm.physics.radiation.cloud_optics import (
    cloud_optics,
    effective_radius_liquid,
    effective_radius_ice,
    get_band_wavelength,
)
from jcm.physics.radiation.constants import (
    SW_BAND_LIMITS,
    LW_BAND_LIMITS,
    N_SW_BANDS,
    N_LW_BANDS,
)
from jcm.testing import check_gradients


@pytest.mark.parametrize("is_sw", [True, False], ids=["sw", "lw"])
def test_band_wavelength_within_band_limits(is_sw):
    """Every band's representative wavelength lies inside that band.

    This single assertion catches the #678 band-mapping bug: the cloud
    optics loops over ``N_SW_BANDS``/``N_LW_BANDS`` but the old code indexed
    hardcoded 6-SW/8-LW wavelength tables, so band 0 (the near-IR band that
    carries the SW cloud absorption) was evaluated at 0.245 um and absorbed
    nothing. Deriving the wavelength from the band's own wavenumber limits
    guarantees ``lambda(b)`` falls between ``1e4/wn_hi`` and ``1e4/wn_lo``.
    """
    limits = SW_BAND_LIMITS if is_sw else LW_BAND_LIMITS
    n_bands = N_SW_BANDS if is_sw else N_LW_BANDS
    for band in range(n_bands):
        wn_lo, wn_hi = limits[band]
        wl_lo_um, wl_hi_um = 1.0e4 / wn_hi, 1.0e4 / wn_lo
        wl = float(get_band_wavelength(band, is_sw=is_sw))
        assert wl_lo_um <= wl <= wl_hi_um, (
            f"band {band} wavelength {wl} um outside "
            f"[{wl_lo_um}, {wl_hi_um}] um"
        )


def test_sw_band_wavelength_is_the_solar_weighted_effective_wavelength():
    """SW bands are evaluated at their solar-flux-weighted mean wavelength.

    The broad UV/visible band (0.20-0.69 um) must sit near 0.49 um -- where
    its solar photons are -- not at the 0.31 um mid-wavenumber value that
    inflated an Angstrom-2 aerosol AOD ~2.5x. Pinned against an independent
    5772 K blackbody integral so a regression to the mid-wavenumber (or any
    other) convention fails.
    """
    import numpy as np

    h, c_light, k_b, t_sun = 6.62607015e-34, 2.99792458e8, 1.380649e-23, 5772.0
    for band, (wn_lo, wn_hi) in enumerate(SW_BAND_LIMITS):
        lam = np.linspace(1.0e4 / wn_hi, 1.0e4 / wn_lo, 50001)
        planck = 1.0 / ((lam * 1e-6) ** 5
                        * np.expm1(h * c_light / (lam * 1e-6 * k_b * t_sun)))
        expected = np.sum(lam * planck) / np.sum(planck)
        got = float(get_band_wavelength(band, is_sw=True))
        assert got == pytest.approx(expected, rel=1e-4)
    # The concrete values the grey scheme documents.
    assert float(get_band_wavelength(1, is_sw=True)) == pytest.approx(0.489, abs=2e-3)
    assert float(get_band_wavelength(0, is_sw=True)) == pytest.approx(1.136, abs=2e-3)


def test_grey_aerosol_aod_scaling_uses_the_effective_wavelength():
    """The grey aerosol Angstrom scaling reads the same band wavelength.

    For alpha = 2 the UV/visible factor is (0.489/0.55)^-2 ~ 1.27, not the
    mid-wavenumber (0.31/0.55)^-2 ~ 3.15; the near-IR factor is
    (1.136/0.55)^-2 ~ 0.23.
    """
    from jcm.physics.radiation.grey_two_stream.radiation_scheme import (
        aerosol_band_aod_scaling,
    )

    sw, lw = aerosol_band_aod_scaling(jnp.asarray(2.0), N_SW_BANDS, N_LW_BANDS)
    for band in range(N_SW_BANDS):
        lam = float(get_band_wavelength(band, is_sw=True))
        assert float(sw[band]) == pytest.approx((lam / 0.55) ** -2.0, rel=1e-5)
    assert float(sw[1]) == pytest.approx(1.266, abs=0.01)
    assert float(sw[0]) == pytest.approx(0.234, abs=0.01)
    assert lw.shape == (N_LW_BANDS,)
    assert bool(jnp.all(lw < 1e-2))  # LW aerosol AOD is negligible


def test_inhomogeneity_scales_optical_depth_at_fixed_radius():
    """The inhomogeneity factor multiplies τ only; the ice radius is fixed.

    Regression for the #678 ordering bug: the factor must scale the optical
    depth while the diagnostic ice effective radius keeps following the
    Moss/Foot law on the PHYSICAL in-cloud path. For a pure-ice column that
    makes τ exactly linear in the factor -- τ(f) == f·τ(1). Had the factor
    instead scaled the input path, the inferred crystal would shrink
    (r_eff ∝ IWC^0.216), raising extinction per unit mass, so τ(0.5) would be
    strictly greater than 0.5·τ(1) and partly undo the requested reduction.
    """
    nlev = 4
    cwp = jnp.zeros(nlev)                       # pure ice, exercises the ice path
    cip = jnp.linspace(0.002, 0.03, nlev)
    dz = jnp.full(nlev, 500.0)
    f = 0.5
    sw1, lw1 = cloud_optics(cwp, cip, dz, jnp.array(1.0),
                            inhomogeneity_ice=1.0)
    swf, lwf = cloud_optics(cwp, cip, dz, jnp.array(1.0),
                            inhomogeneity_ice=f)
    # Exact linear scaling proves r_eff (hence extinction per mass) is unchanged.
    assert jnp.allclose(swf.optical_depth, f * sw1.optical_depth, rtol=1e-5)
    assert jnp.allclose(lwf.optical_depth, f * lw1.optical_depth, rtol=1e-5)
    # ssa / asymmetry are intensive (τ-ratios) and must not move.
    assert jnp.allclose(swf.single_scatter_albedo,
                        sw1.single_scatter_albedo, rtol=1e-5)
    assert jnp.allclose(swf.asymmetry_factor, sw1.asymmetry_factor, rtol=1e-5)
    # Default is a no-op.
    sw_def, _ = cloud_optics(cwp, cip, dz, jnp.array(1.0))
    assert jnp.allclose(sw_def.optical_depth, sw1.optical_depth, rtol=1e-5)


def test_near_ir_sw_band_absorbs():
    """The near-IR SW band must carry real cloud absorption (ssa < 1).

    Regression for #678: with the old 0.245 um mapping both SW bands had
    ssa ~ 0.99999 (zero absorption). Band 0 is now the near-IR band
    (0.69-2.5 um, 1.14 um effective), where liquid water absorbs, so its
    single-scatter albedo must be measurably below the UV/visible band's.
    """
    nlev = 1
    cwp = jnp.array([0.1])          # 100 g/m2 liquid layer
    cip = jnp.zeros(nlev)
    dz = jnp.array([1000.0])
    sw_optics, _ = cloud_optics(cwp, cip, dz, jnp.array(1.0))
    ssa_near_ir = float(sw_optics.single_scatter_albedo[0, 0])
    ssa_uv_vis = float(sw_optics.single_scatter_albedo[0, 1])
    assert ssa_near_ir < ssa_uv_vis
    assert ssa_near_ir < 0.9999


def test_effective_radius_liquid():
    """The grey scheme's liquid radius is a constant scaled by the Twomey factor.

    There is deliberately no land/ocean contrast: it was a CCN proxy that
    double-counted with cdnc_factor, and ECHAM's land term is a 6% spectral
    breadth factor superseded wherever a droplet number exists (#670).
    """
    r_eff_clean = effective_radius_liquid(jnp.array(1.0))
    assert r_eff_clean.shape == ()
    assert float(r_eff_clean) == pytest.approx(11.0)

    # More droplets at fixed water -> smaller droplets, as N^(-1/3).
    r_eff_polluted = effective_radius_liquid(jnp.array(8.0))
    assert float(r_eff_polluted) == pytest.approx(11.0 / 2.0)


def test_effective_radius_ice():
    """Moss/Foot power law: r_eff = 83.8 * IWC^0.216 (in-cloud IWC, g/m3).

    ECHAM mo_cloud_optics.f90:358 reference values.
    """
    # 0.01 g/m3 -> 83.8 * 0.01**0.216 ~ 31 um
    r_mid = effective_radius_ice(jnp.array(0.01))
    assert jnp.allclose(r_mid, 83.8 * 0.01**0.216, rtol=1e-6)
    assert 30.0 < r_mid < 32.0

    # Thin cirrus, 1e-4 g/m3 -> ~11.4 um (the fabricated T-ramp formula
    # produced 40-160 um here, saturating the RRTMGP LUT edge).
    r_thin = effective_radius_ice(jnp.array(1e-4))
    assert jnp.allclose(r_thin, 83.8 * 1e-4**0.216, rtol=1e-6)
    assert r_thin < 15.0

    # Monotonically increasing with IWC, profile shape preserved
    iwc = jnp.logspace(-5, 0, 10)
    r_eff = effective_radius_ice(iwc)
    assert r_eff.shape == (10,)
    assert jnp.all(jnp.diff(r_eff) > 0)

    # Zero-IWC guard: finite, positive value and a finite gradient
    # (double-where around the x**0.216 singularity at x = 0).
    import jax
    r_zero, grad_zero = jax.value_and_grad(
        lambda x: effective_radius_ice(x)
    )(jnp.array(0.0))
    assert jnp.isfinite(r_zero) and r_zero > 0
    assert jnp.isfinite(grad_zero)


def test_cloud_optics_integration():
    """Test the main cloud_optics function"""
    nlev = 15
    
    # Create mixed cloud profile
    cloud_water_path = jnp.zeros(nlev)
    cloud_ice_path = jnp.zeros(nlev)
    
    # Water clouds in lower levels
    cloud_water_path = cloud_water_path.at[10:].set(0.1)
    
    # Ice clouds in upper levels
    cloud_ice_path = cloud_ice_path.at[2:8].set(0.05)
    
    layer_thickness = jnp.full(nlev, 500.0)  # m

    # Calculate cloud optics
    sw_optics, lw_optics = cloud_optics(
        cloud_water_path, cloud_ice_path, layer_thickness, jnp.array(1.0)
    )
    
    # Check output shapes - now using fixed bands
    from jcm.physics.radiation.constants import N_SW_BANDS, N_LW_BANDS
    assert sw_optics.optical_depth.shape == (nlev, N_SW_BANDS)
    assert sw_optics.single_scatter_albedo.shape == (nlev, N_SW_BANDS)
    assert sw_optics.asymmetry_factor.shape == (nlev, N_SW_BANDS)
    
    assert lw_optics.optical_depth.shape == (nlev, N_LW_BANDS)
    assert lw_optics.single_scatter_albedo.shape == (nlev, N_LW_BANDS)
    assert lw_optics.asymmetry_factor.shape == (nlev, N_LW_BANDS)
    
    # Physical constraints
    assert jnp.all(sw_optics.optical_depth >= 0)
    assert jnp.all(lw_optics.optical_depth >= 0)
    
    assert jnp.all(sw_optics.single_scatter_albedo >= 0)
    assert jnp.all(sw_optics.single_scatter_albedo <= 1)
    assert jnp.all(lw_optics.single_scatter_albedo >= 0)
    assert jnp.all(lw_optics.single_scatter_albedo <= 1)
    
    # No NaN values
    assert not jnp.any(jnp.isnan(sw_optics.optical_depth))
    assert not jnp.any(jnp.isnan(lw_optics.optical_depth))
    
    # Clear-sky levels should have zero optical depth
    assert jnp.all(sw_optics.optical_depth[0, :] == 0)
    assert jnp.all(lw_optics.optical_depth[0, :] == 0)
    
    # Cloudy levels should have non-zero optical depth
    assert jnp.any(sw_optics.optical_depth[5, :] > 0)  # Ice cloud level
    assert jnp.any(sw_optics.optical_depth[12, :] > 0)  # Water cloud level


def test_cloud_optics_no_clouds():
    """Test cloud optics with no clouds"""
    nlev = 10
    cloud_water_path = jnp.zeros(nlev)
    cloud_ice_path = jnp.zeros(nlev)
    layer_thickness = jnp.full(nlev, 500.0)

    sw_optics, lw_optics = cloud_optics(
        cloud_water_path, cloud_ice_path, layer_thickness, jnp.array(1.0)
    )
    
    # Should have zero optical depth everywhere
    assert jnp.allclose(sw_optics.optical_depth, 0.0)
    assert jnp.allclose(lw_optics.optical_depth, 0.0)
    
    # Single scattering albedo should be physical (but not used when tau=0)
    assert jnp.all(sw_optics.single_scatter_albedo >= 0)
    assert jnp.all(sw_optics.single_scatter_albedo <= 1)


def test_cloud_optics_extreme_values():
    """Test cloud optics with extreme cloud water/ice paths"""
    nlev = 5
    layer_thickness = jnp.full(nlev, 500.0)

    # Very small cloud water/ice
    cloud_water_path = jnp.ones(nlev) * 1e-8
    cloud_ice_path = jnp.ones(nlev) * 1e-8

    sw_optics, lw_optics = cloud_optics(
        cloud_water_path, cloud_ice_path, layer_thickness, jnp.array(1.0)
    )

    # Should handle small values without NaN
    assert not jnp.any(jnp.isnan(sw_optics.optical_depth))
    assert not jnp.any(jnp.isnan(lw_optics.optical_depth))

    # Very large cloud water/ice
    cloud_water_path = jnp.ones(nlev) * 10.0  # Very thick clouds
    cloud_ice_path = jnp.ones(nlev) * 5.0

    sw_optics, lw_optics = cloud_optics(
        cloud_water_path, cloud_ice_path, layer_thickness, jnp.array(1.0)
    )
    
    # Should handle large values
    assert not jnp.any(jnp.isnan(sw_optics.optical_depth))
    assert not jnp.any(jnp.isnan(lw_optics.optical_depth))
    
    # Should have high optical depths (only first 2 bands for SW, 3 for LW)
    assert jnp.all(sw_optics.optical_depth[:, :2] > 1.0)
    assert jnp.all(lw_optics.optical_depth[:, :3] > 0.1)


def test_cloud_optics_iwc_dependence():
    """Ice optics respond to in-cloud IWC via the Moss/Foot r_eff.

    Same ice path spread over a thinner layer means higher in-cloud IWC,
    hence larger crystals — the optical properties must differ.
    """
    nlev = 10
    cloud_water_path = jnp.zeros(nlev)
    cloud_ice_path = jnp.ones(nlev) * 0.05

    # Thick layers: low IWC, small crystals
    sw_thick, lw_thick = cloud_optics(
        cloud_water_path, cloud_ice_path, jnp.full(nlev, 2000.0),
        jnp.array(1.0),
    )
    # Thin layers: high IWC, large crystals
    sw_thin, lw_thin = cloud_optics(
        cloud_water_path, cloud_ice_path, jnp.full(nlev, 100.0),
        jnp.array(1.0),
    )

    assert sw_thick.optical_depth.shape == sw_thin.optical_depth.shape
    assert jnp.all(sw_thick.optical_depth >= 0)
    assert jnp.all(sw_thin.optical_depth >= 0)
    # The r_eff difference must actually reach the optics
    assert not jnp.allclose(
        sw_thick.optical_depth, sw_thin.optical_depth
    )


def test_cloud_optics_mixed_phase():
    """Test mixed-phase clouds (both water and ice)"""
    layer_thickness = jnp.full(8, 500.0)

    # Mixed phase: water and ice coexist
    cloud_water_path = jnp.array([0.0, 0.1, 0.2, 0.1, 0.05, 0.0, 0.0, 0.0])
    cloud_ice_path = jnp.array([0.0, 0.0, 0.05, 0.1, 0.15, 0.1, 0.05, 0.0])

    sw_optics, lw_optics = cloud_optics(
        cloud_water_path, cloud_ice_path, layer_thickness, jnp.array(1.0)
    )
    
    # Total optical depth should be combination of water and ice
    assert jnp.all(sw_optics.optical_depth >= 0)
    assert jnp.all(lw_optics.optical_depth >= 0)
    
    # Levels with both water and ice should have higher optical depth
    mixed_level = 3  # Both water and ice present
    
    # Mixed phase should have substantial optical depth (only first n_bands)
    assert jnp.all(sw_optics.optical_depth[mixed_level, :2] > 0)
    assert jnp.all(lw_optics.optical_depth[mixed_level, :3] > 0)


def test_cloud_optics_band_variations():
    """Test spectral variations across bands"""
    nlev = 5
    cloud_water_path = jnp.ones(nlev) * 0.2
    cloud_ice_path = jnp.zeros(nlev)
    layer_thickness = jnp.full(nlev, 500.0)

    sw_optics, lw_optics = cloud_optics(
        cloud_water_path, cloud_ice_path, layer_thickness, jnp.array(1.0)
    )
    
    # Should have variations across bands
    # (Exact variations depend on parameterization)
    for i in range(nlev):
        if cloud_water_path[i] > 0:
            # SW bands should have some optical depth
            sw_tau_level = sw_optics.optical_depth[i, :]
            assert jnp.any(sw_tau_level > 0)
            
            # LW bands should have some optical depth
            lw_tau_level = lw_optics.optical_depth[i, :]
            assert jnp.any(lw_tau_level > 0)
    
    # Check that all bands have reasonable values
    assert jnp.all(sw_optics.optical_depth >= 0)
    assert jnp.all(lw_optics.optical_depth >= 0)
    assert not jnp.any(jnp.isnan(sw_optics.optical_depth))
    assert not jnp.any(jnp.isnan(lw_optics.optical_depth))


def test_cloud_optics_scattering_properties():
    """Test scattering properties of clouds"""
    nlev = 5
    cloud_water_path = jnp.ones(nlev) * 0.2
    cloud_ice_path = jnp.ones(nlev) * 0.1
    layer_thickness = jnp.full(nlev, 500.0)

    sw_optics, lw_optics = cloud_optics(
        cloud_water_path, cloud_ice_path, layer_thickness, jnp.array(1.0)
    )
    
    # SW should have high single scattering albedo (clouds scatter well in visible) - only first 2 bands
    assert jnp.all(sw_optics.single_scatter_albedo[:, :2] > 0.8)
    
    # LW should have lower single scattering albedo (more absorption in IR)
    # Note: Different number of bands, so compare averages
    lw_ssa_avg = jnp.mean(lw_optics.single_scatter_albedo, axis=1)
    sw_ssa_avg = jnp.mean(sw_optics.single_scatter_albedo, axis=1)
    assert jnp.all(lw_ssa_avg <= sw_ssa_avg)
    
    # Asymmetry factor should be physical (only first bands have values)
    assert jnp.all(sw_optics.asymmetry_factor[:, :2] >= -1)
    assert jnp.all(sw_optics.asymmetry_factor[:, :2] <= 1)
    assert jnp.all(lw_optics.asymmetry_factor[:, :3] >= -1)
    assert jnp.all(lw_optics.asymmetry_factor[:, :3] <= 1)
    
    # Clouds typically have forward scattering (g > 0)
    cloudy_levels = cloud_water_path + cloud_ice_path > 0
    if jnp.any(cloudy_levels):
        assert jnp.any(sw_optics.asymmetry_factor > 0)

class TestCloudOpticsGradients:
    """AD against a central difference through ``cloud_optics`` (#820).

    Green wherever a two-sided derivative exists. Which is not everywhere:
    **zero condensate is a discontinuity of this function, by construction.**
    A layer with ``cloud_water_path == cloud_ice_path == 0`` gets the
    clear-sky fill values ``ssa = 1`` and ``g = 0``
    (``cloud_optics.py:621/631``), while the limit of the tau-weighted
    combination as the paths go to zero is the condensate's own ``ssa`` and
    ``g`` — about 0.9999 and 0.80 for the ice deck in
    ``test_cloud_optics_integration``. Crossing zero therefore jumps ``g`` by
    0.8, not by an epsilon, and a central difference across it reports
    ``jump/eps``. ``tau`` itself is continuous there but kinked, by the
    ``jnp.maximum(tau, 0.0)`` floors at ``:357`` and ``:436``.

    Neither is a defect: every consumer weights ``ssa`` and ``g`` by ``tau``,
    which is zero in exactly those layers, so the jump is inert. So the
    comparisons below are made on profiles that are cloudy at **every**
    level, and the all-clear and mixed clear/cloudy columns are checked for
    finiteness instead — which is the property that matters for a column
    that evolves clear mid-rollout.

    The ``sqrt(12/r_eff)`` and ``sqrt(35/r_eff)`` size factors
    (``:497``/``:555``) are safe at zero condensate for a reason worth
    stating: ``effective_radius_ice`` double-``where``s its ``iwc**0.216``
    and returns a finite 83.8 um at zero IWC, and the liquid radius does not
    depend on the water path at all, so neither square root ever meets a zero
    denominator.
    """

    NLEV = 12

    @staticmethod
    def _layer_thickness(nlev=NLEV):
        return jnp.full(nlev, 500.0)

    @pytest.mark.parametrize("seed", [0, 4])
    @pytest.mark.parametrize("scale", [1.0, 1.0e-5], ids=["thick", "small"])
    def test_gradients_match_a_central_difference(self, scale, seed):
        """Cloudy at every level, at deck and at near-threshold amounts.

        The ``small`` case is 1e-5 of the ``thick`` one — in-cloud paths of
        O(1e-7) kg/m2, far below anything a radiation call cares about but
        still strictly positive, so it probes the approach to the zero
        boundary without sitting on it.
        """
        cloud_water_path = scale * jnp.linspace(0.01, 0.09, self.NLEV)
        cloud_ice_path = scale * jnp.linspace(0.002, 0.03, self.NLEV)
        # rtol is 5e-3, not 1e-3: the reference here is a FLOAT32 central
        # difference (the suite stays f32 by design, #729), and the near-IR SW
        # band now carries real liquid absorption (#678) -- its Mie
        # geometric-optics ``1 - exp(-4*pi*n_imag*r/lambda)`` term makes the
        # tau-weighted ssa/g respond to the paths, raising the f32
        # cancellation floor of the finite difference to ~2e-3 of the
        # derivative. The analytic gradient is verified correct: rerun in
        # float64 and the one-sided secants agree to ~1e-6, i.e. the function
        # is smooth here and only the f32 FD reference is noisy.
        check_gradients(
            cloud_optics,
            (cloud_water_path, cloud_ice_path, self._layer_thickness(),
             jnp.array(1.2)),
            rtol=5e-3, seed=seed)

    @pytest.mark.parametrize("kind", ["clear", "decks"])
    def test_gradients_are_finite_at_zero_condensate(self, kind):
        """No input may return a non-finite gradient at zero condensate.

        ``clear`` is an entirely cloud-free column; ``decks`` is the mixed
        profile a real column has, with exact zeros above, between and below
        two decks. Both put layers on the ``tau == 0`` boundary where the
        ``ssa``/``g`` safe-denominator guards (``:616-630``) select their
        clear-sky branch, and the assertion is that the discarded branch does
        not leak a ``0 * inf`` back through the ``jnp.where``.
        """
        if kind == "clear":
            cloud_water_path = jnp.zeros(self.NLEV)
            cloud_ice_path = jnp.zeros(self.NLEV)
        else:
            cloud_water_path = jnp.zeros(self.NLEV).at[8:11].set(0.08)
            cloud_ice_path = jnp.zeros(self.NLEV).at[2:5].set(0.03)
        args = (cloud_water_path, cloud_ice_path, self._layer_thickness(),
                jnp.array(1.2))

        def total(*a):
            return sum(jnp.sum(leaf ** 2)
                       for leaf in jax.tree.leaves(cloud_optics(*a)))

        gradients = jax.grad(total, argnums=(0, 1, 2, 3))(*args)
        names = ("cloud_water_path", "cloud_ice_path", "layer_thickness",
                 "cdnc_factor")
        for name, gradient in zip(names, gradients):
            assert jnp.all(jnp.isfinite(gradient)), (
                f"d/d{name} is not finite in a {kind} column: {gradient}")


# ---------------------------------------------------------------------------
# ECHAM effective radii the RRTMGP / emulator path radiates with (#929)
# ---------------------------------------------------------------------------

from jcm.physics.clouds.cloud_utils import (  # noqa: E402
    breadth_factor,
    prescribed_cdnc_profile,
)
from jcm.physics.clouds.lohmann_2m_params import CloudParams2M  # noqa: E402
from jcm.physics.radiation.cloud_optics import (  # noqa: E402
    echam_cloud_effective_radii,
)


def _echam_droplet_radius(q_in, p, t, cdnc_m3, zkap):
    """``mo_cloud_optics.f90`` in its own units: g/m3, cm-3, zfact."""
    import jcm.constants as c
    zlwc = q_in * 1000.0 * p / (c.rd * t)                    # g/m3
    zcdnc = cdnc_m3 * 1.0e-6                                 # cm-3
    zfact = 1.0e6 * (3.0e-9 / (4.0 * np.pi * 1000.0)) ** (1.0 / 3.0)
    return zfact * zkap * (zlwc / zcdnc) ** (1.0 / 3.0)


class TestPrescribedCdncProfile:
    """ECHAM ``acdnc`` (physc.f90 section 3.12)."""

    def test_boundary_layer_values(self):
        p = jnp.array([80000.0, 95000.0])
        assert jnp.allclose(prescribed_cdnc_profile(p, False), 80.0e6)
        assert jnp.allclose(prescribed_cdnc_profile(p, True), 180.0e6)

    def test_aloft_formula_and_continuity(self):
        p = np.array([50000.0, 20000.0, 79999.0, 1000.0])
        zprat = np.minimum(8.0, 80000.0 / p) ** 2
        want = 1.0e6 * (20.0 + 60.0 * np.exp(1.0 - zprat))
        got = prescribed_cdnc_profile(jnp.asarray(p), False)
        np.testing.assert_allclose(np.asarray(got), want, rtol=1e-5)
        # Continuous at 800 hPa (zprat = 1) and 20 cm-3 in the upper air.
        np.testing.assert_allclose(float(got[2]), 80.0e6, rtol=1e-4)
        np.testing.assert_allclose(float(got[3]), 20.0e6, rtol=1e-5)


class TestEchamCloudEffectiveRadii:
    """Radius laws of ``mo_cloud_optics.f90::cloud_optics`` per cloud scheme."""

    T = jnp.array([285.0, 265.0, 230.0])
    P = jnp.array([90000.0, 60000.0, 30000.0])

    def _radii(self, qc, qi, cdnc, icnc, continental, prognostic):
        return echam_cloud_effective_radii(
            qc, qi, self.T, self.P, cdnc, icnc, continental, prognostic)

    def test_prescribed_number_droplet_radius_matches_fortran(self):
        qc = jnp.array([3.0e-4, 1.0e-4, 0.0])
        for continental, zkap in ((False, 1.077), (True, 1.143)):
            cdnc = prescribed_cdnc_profile(self.P, continental)
            r_liq, _ = self._radii(qc, jnp.zeros(3), cdnc, jnp.zeros(3),
                                   continental, False)
            want = _echam_droplet_radius(
                np.asarray(qc[:2]), np.asarray(self.P[:2]),
                np.asarray(self.T[:2]), np.asarray(cdnc[:2]), zkap)
            np.testing.assert_allclose(np.asarray(r_liq[:2]), want, rtol=1e-5)
            assert float(r_liq[2]) == 0.0

    def test_prescribed_number_crystal_radius_is_moss_foot(self):
        import jcm.constants as c
        qi = jnp.array([0.0, 2.0e-5, 1.0e-4])
        _, r_ice = self._radii(jnp.zeros(3), qi, jnp.full(3, 8.0e7),
                               jnp.zeros(3), False, False)
        iwc = np.asarray(qi) * 1000.0 * np.asarray(self.P) / (
            c.rd * np.asarray(self.T))
        np.testing.assert_allclose(
            np.asarray(r_ice[1:]), 83.8 * iwc[1:] ** 0.216, rtol=1e-5)
        assert float(r_ice[0]) == 0.0

    def test_prognostic_number_uses_peng_lohmann_and_crystal_number(self):
        import jcm.constants as c
        qc = jnp.array([3.0e-4, 1.0e-4, 0.0])
        qi = jnp.array([0.0, 2.0e-5, 1.0e-4])
        cdnc = jnp.array([1.0e8, 3.0e8, 5.0e7])
        icnc = jnp.array([1.0e4, 5.0e4, 3.0e5])
        r_liq, r_ice = self._radii(qc, qi, cdnc, icnc, True, True)
        want_liq = _echam_droplet_radius(
            np.asarray(qc[:2]), np.asarray(self.P[:2]),
            np.asarray(self.T[:2]), np.asarray(cdnc[:2]),
            np.asarray(breadth_factor(cdnc[:2])))
        np.testing.assert_allclose(np.asarray(r_liq[:2]), want_liq, rtol=1e-5)
        # Lohmann et al. (2008) plates at every temperature, incl. 230 K.
        p2m = CloudParams2M.default()
        iwc = np.asarray(qi) * 1000.0 * np.asarray(self.P) / (
            c.rd * np.asarray(self.T))
        want_ice = 0.5e4 * (iwc[1:] / float(p2m.fact_PK)
                            / np.asarray(icnc[1:])) ** (1.0 / float(p2m.pow_PK))
        np.testing.assert_allclose(np.asarray(r_ice[1:]), want_ice, rtol=1e-4)
        assert float(r_liq[2]) == 0.0 and float(r_ice[0]) == 0.0

    def test_vanishing_condensate_takes_the_smallest_tabulated_size(self):
        """As condensate -> 0+ the law runs below the table: the clamp holds it.

        ECHAM's ``MAX(relmin, ...)``; the radius stays continuous in the
        condensate down to 0+, and the layer's path (hence the radius's
        radiative weight) vanishes with it.
        """
        from jcm.physics.radiation.cloud_optics import (
            RRTMGP_ICE_RADIUS_RANGE_UM, RRTMGP_LIQUID_RADIUS_RANGE_UM)
        q = jnp.array([1.0e-12, 1.0e-15, 1.0e-18])
        for prognostic in (False, True):
            r_liq, r_ice = echam_cloud_effective_radii(
                q, q, jnp.full(3, 260.0), jnp.full(3, 70000.0),
                jnp.full(3, 1.0e8), jnp.full(3, 1.0e5), False, prognostic)
            np.testing.assert_array_equal(
                np.asarray(r_liq), RRTMGP_LIQUID_RADIUS_RANGE_UM[0])
            np.testing.assert_array_equal(
                np.asarray(r_ice), RRTMGP_ICE_RADIUS_RANGE_UM[0])

    def test_condensate_without_number_takes_the_largest_tabulated_size(self):
        """A droplet-free cell with water radiates with the table's maximum."""
        from jcm.physics.radiation.cloud_optics import (
            RRTMGP_LIQUID_RADIUS_RANGE_UM)
        r_liq, _ = echam_cloud_effective_radii(
            jnp.array([1.0e-4]), jnp.array([0.0]), jnp.array([280.0]),
            jnp.array([80000.0]), jnp.array([0.0]), jnp.array([0.0]),
            False, True)
        assert float(r_liq[0]) == RRTMGP_LIQUID_RADIUS_RANGE_UM[1]

    def test_clamp_ranges_are_the_loaded_rrtmgp_tables(self):
        from jcm.physics.radiation.cloud_optics import (
            RRTMGP_ICE_RADIUS_RANGE_UM, RRTMGP_LIQUID_RADIUS_RANGE_UM)
        from jcm.physics.radiation.rrtmgp import _ensure_rrtmgp
        optics = _ensure_rrtmgp().optics_lib
        for table in (optics.cloud_optics_lw, optics.cloud_optics_sw):
            assert (float(table.radius_liq_lower),
                    float(table.radius_liq_upper)) == RRTMGP_LIQUID_RADIUS_RANGE_UM
            assert (0.5 * float(table.diameter_ice_lower),
                    0.5 * float(table.diameter_ice_upper)) == RRTMGP_ICE_RADIUS_RANGE_UM

    @pytest.mark.parametrize("prognostic", [False, True], ids=["1m", "2m"])
    @pytest.mark.parametrize(
        "qc,qi", [(3.0e-4, 5.0e-5), (0.0, 0.0), (1.0e-20, 1.0e-20)],
        ids=["cloudy", "clear", "vanishing"])
    def test_gradients_finite(self, prognostic, qc, qi):
        """Reverse pass finite at a cloudy, a clear and a vanishing-water cell."""
        def total(x):
            q_l, q_i, t, p, n_d, n_i = x
            r_liq, r_ice = echam_cloud_effective_radii(
                q_l, q_i, t, p, n_d, n_i, False, prognostic)
            return jnp.sum(r_liq) + jnp.sum(r_ice)

        x = (jnp.array([qc]), jnp.array([qi]), jnp.array([260.0]),
             jnp.array([70000.0]), jnp.array([1.0e8]), jnp.array([3.0e5]))
        grads = jax.grad(total)(x)
        for g in grads:
            assert bool(jnp.all(jnp.isfinite(g)))

    @pytest.mark.parametrize("prognostic", [False, True], ids=["1m", "2m"])
    def test_gradients_match_finite_differences_in_cloud(self, prognostic):
        """AD agrees with a central difference at a cloudy cell."""
        def radii(q_l, q_i, t, n_d, n_i):
            return echam_cloud_effective_radii(
                q_l, q_i, t, jnp.array([70000.0]), n_d, n_i, False,
                prognostic)

        check_gradients(
            radii,
            (jnp.array([3.0e-4]), jnp.array([5.0e-5]), jnp.array([260.0]),
             jnp.array([1.0e8]), jnp.array([3.0e5])),
            rtol=2e-3,
        )


class TestRadiationEffectiveRadii:
    """Term-level input assembly (``radiation_effective_radii``)."""

    def _inputs(self, cdnc_factor=1.0, tracers=None, fmask=None):
        from types import SimpleNamespace

        import jcm.constants as c
        from jcm.physics.aerosol.aerosol_types import AerosolData
        from jcm.physics_interface import PhysicsState

        nlev, ncols = 3, 2
        shape = (nlev, ncols)
        p = jnp.broadcast_to(jnp.array([30000.0, 70000.0, 90000.0])[:, None],
                             shape)
        t = jnp.broadcast_to(jnp.array([240.0, 270.0, 285.0])[:, None], shape)
        state = PhysicsState.zeros(
            shape, temperature=t,
            tracers={"qc": jnp.full(shape, 1.0e-4),
                     "qi": jnp.full(shape, 2.0e-5), **(tracers or {})})
        diagnostics = {
            "pressure_full": p,
            "air_density": p / (c.rd * t),
            "aerosol": AerosolData.zeros((ncols,), nlev).copy(
                cdnc_factor=jnp.full((ncols,), cdnc_factor)),
        }
        terrain = (None if fmask is None
                   else SimpleNamespace(fmask=jnp.asarray(fmask)))
        forcing = SimpleNamespace(glacier_fraction=None)
        cf = jnp.full(shape, 0.5)
        return state, diagnostics, forcing, terrain, cf

    def _radii(self, **kw):
        from jcm.physics.radiation.cloud_optics import radiation_effective_radii
        state, diagnostics, forcing, terrain, cf = self._inputs(**kw)
        return radiation_effective_radii(
            state, diagnostics, forcing, terrain,
            state.tracers["qc"], state.tracers["qi"], cf, 1.0e-3)

    def test_twomey_factor_shrinks_the_prescribed_number_droplets(self):
        r_clean, _ = self._radii(cdnc_factor=1.0)
        r_polluted, _ = self._radii(cdnc_factor=2.0)
        # N doubles, so r scales by 2**(-1/3) exactly.
        np.testing.assert_allclose(np.asarray(r_polluted / r_clean),
                                   2.0 ** (-1.0 / 3.0), rtol=1e-5)

    def test_land_gets_the_continental_profile_and_breadth(self):
        r_sea, _ = self._radii(fmask=[0.0, 0.0])
        r_mixed, _ = self._radii(fmask=[0.0, 0.9])
        np.testing.assert_array_equal(np.asarray(r_mixed[:, 0]),
                                      np.asarray(r_sea[:, 0]))
        # Surface layer: N 180 vs 80 cm-3 and zkap 1.143 vs 1.077.
        ratio = float(r_mixed[2, 1] / r_sea[2, 1])
        np.testing.assert_allclose(
            ratio, (1.143 / 1.077) * (80.0 / 180.0) ** (1.0 / 3.0), rtol=1e-5)

    def test_number_tracers_select_the_prognostic_law(self):
        shape = (3, 2)
        tracers = {"qnc": jnp.full(shape, 1.0e8), "qni": jnp.full(shape, 1e4)}
        r_liq_2m, r_ice_2m = self._radii(tracers=tracers)
        r_liq_1m, r_ice_1m = self._radii()
        assert not np.allclose(np.asarray(r_liq_2m), np.asarray(r_liq_1m))
        assert not np.allclose(np.asarray(r_ice_2m), np.asarray(r_ice_1m))
        # The 2M droplet number does not see the MACv2-SP Twomey factor: the
        # aerosol reaches it through activation instead.
        r_liq_2m_pol, _ = self._radii(tracers=tracers, cdnc_factor=3.0)
        np.testing.assert_array_equal(np.asarray(r_liq_2m_pol),
                                      np.asarray(r_liq_2m))

    def test_post_physics_radii_use_the_later_state(self):
        """The diagnostics' radii see the post-physics inputs and thin cover.

        ``post_physics_effective_radii`` is the same law with the
        post-physics temperature and number tracers in place of the
        step-start ones, and a cover floor of ~1e-12 in place of the
        radiation's ``2 * cld_frac_min`` optical-depth guard: a cover of
        1.5e-3 is clear to the radiation but cloud to AeroCom and COSP.
        """
        from jcm.physics.radiation.cloud_optics import (
            post_physics_effective_radii, radiation_effective_radii)
        shape = (3, 2)
        tracers = {"qnc": jnp.full(shape, 1.0e8), "qni": jnp.full(shape, 1e6)}
        state, diagnostics, forcing, terrain, cf = self._inputs(
            tracers=tracers)
        qc, qi = state.tracers["qc"], state.tracers["qi"]
        same = post_physics_effective_radii(
            state, diagnostics, forcing, terrain, qc, qi, cf,
            state.temperature, number_tracers=(tracers["qnc"], tracers["qni"]))
        ref = radiation_effective_radii(
            state, diagnostics, forcing, terrain, qc, qi, cf, 1.0e-3)
        for a, b in zip(same, ref):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        # Twice the droplets: the post-physics number tracer is what counts.
        more, _ = post_physics_effective_radii(
            state, diagnostics, forcing, terrain, qc, qi, cf,
            state.temperature,
            number_tracers=(2.0 * tracers["qnc"], tracers["qni"]))
        assert bool(jnp.all(more < same[0]))
        # A later temperature enters the water content and the number
        # density alike, through the one p/(rd T).
        import jcm.constants as c
        from jcm.physics.radiation.cloud_optics import (
            echam_cloud_effective_radii)
        from jcm.physics.radiation.mcica import in_cloud_condensate
        t_later = state.temperature + 10.0
        warmer = post_physics_effective_radii(
            state, diagnostics, forcing, terrain, qc, qi, cf, t_later,
            number_tracers=(tracers["qnc"], tracers["qni"]))
        rho_later = diagnostics["pressure_full"] / (c.rd * t_later)
        want = echam_cloud_effective_radii(
            in_cloud_condensate(qc, cf, eps=1.0e-12),
            in_cloud_condensate(qi, cf, eps=1.0e-12),
            t_later, diagnostics["pressure_full"],
            tracers["qnc"] * rho_later, tracers["qni"] * rho_later,
            False, True)
        for a, b in zip(warmer, want):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b),
                                       rtol=1e-6)
        assert not np.allclose(np.asarray(warmer[0]), np.asarray(same[0]))
        thin = jnp.full(shape, 1.5e-3)
        r_rad, _ = radiation_effective_radii(
            state, diagnostics, forcing, terrain, qc, qi, thin, 1.0e-3)
        r_diag, _ = post_physics_effective_radii(
            state, diagnostics, forcing, terrain, qc, qi, thin,
            state.temperature, number_tracers=(tracers["qnc"], tracers["qni"]))
        assert float(jnp.max(r_rad)) == 0.0
        assert bool(jnp.all(r_diag > 0.0))

    def test_cloud_fraction_raw_gives_the_in_cloud_condensate_a_live_derivative(self):
        """``cloud_fraction_raw`` (#973) reaches the condensate FEEDING the
        effective-radius law.

        Review finding on this PR: the mask-gradient fix originally only
        reached the radiation term's own in-cloud condensate/cover, not
        ``radiation_effective_radii`` -- it still called the plain, zero-
        derivative-at-the-mask ``in_cloud_condensate`` internally, even when
        the caller had the raw cover in hand. Passing it through
        ``cloud_fraction_raw`` fixes that for the IN-CLOUD CONDENSATE
        (``cw_in``/``ci_in``) the law is built from, checked here directly.

        It does NOT reach the FINAL radius ``echam_cloud_effective_radii``
        returns: that function's own ``jnp.where(cloud_water_in_cloud > 0,
        ..., 0)`` guard is not a stylistic zero -- the Martin et al. (1994)
        law it guards is a cube root of the water content, whose derivative
        is genuinely infinite at exactly 0 (the "singular-point case"
        ``docs/source/design/surrogate_gradients.md`` names for square
        roots; a cube root has the same ``x**(-2/3)`` blow-up). Bypassing
        the guard would trade a zero derivative for a NaN/Inf one -- worse,
        not better -- so closing that specific gap needs its own smoothed
        surrogate of the cube root, not a bypass; tracked as a further
        instance of the same "downstream hard gate blocks an upstream
        surrogate" class as jax-gcm#1093, not attempted here.
        """
        from jcm.physics.clouds.cloud_data import condensate_masked_cover
        from jcm.physics.radiation.mcica import (
            in_cloud_condensate, in_cloud_condensate_with_mask_gradient)

        cf = jnp.array(0.5)
        qi = jnp.array(0.0)

        def cw_in(qc, with_raw):
            masked = condensate_masked_cover(cf, qc, qi)
            if with_raw:
                return in_cloud_condensate_with_mask_gradient(
                    qc, masked, cf, eps=1.0e-3)
            return in_cloud_condensate(qc, masked, eps=1.0e-3)

        v_omitted = cw_in(jnp.float32(0.0), False)
        v_passed = cw_in(jnp.float32(0.0), True)
        np.testing.assert_allclose(np.asarray(v_omitted), np.asarray(v_passed))

        grad_omitted = jax.grad(lambda q: cw_in(q, False))(jnp.float32(0.0))
        grad_passed = jax.grad(lambda q: cw_in(q, True))(jnp.float32(0.0))
        assert float(grad_omitted) == 0.0
        assert float(grad_passed) == pytest.approx(1.0 / 0.5)

    @pytest.mark.parametrize("prognostic", [False, True], ids=["1m", "2m"])
    def test_gradients_are_live_in_both_modes(self, prognostic):
        """Both AD modes match a difference, and every physical input is live.

        The radii are a function of the current state alone, so each input
        reaches RRTMGP through the radius with an ordinary derivative in
        cloud: the condensate, the cloud fraction that makes it in-cloud, the
        temperature in the water content, and the droplet number's own input
        (the Twomey factor for 1M, the number tracers for 2M).
        ``check_gradients`` compares jvp and vjp each against a central
        difference and asserts every named leaf live.
        """
        from jcm.physics.radiation.cloud_optics import radiation_effective_radii

        shape = (3, 2)
        # 1e6 crystals per kg puts the Lohmann plates at ~36 um, inside the
        # table; the 1e4 the selection test uses is clamped at 90 um, where
        # the crystal radius passes no gradient.
        tracers = ({"qnc": jnp.full(shape, 1.0e8), "qni": jnp.full(shape, 1e6)}
                   if prognostic else None)
        state, diagnostics, forcing, terrain, cf = self._inputs(
            fmask=[0.0, 0.9], tracers=tracers)
        inputs = {"qc": state.tracers["qc"], "qi": state.tracers["qi"],
                  "cloud_fraction": cf, "temperature": state.temperature}
        if prognostic:
            inputs.update(qnc=state.tracers["qnc"], qni=state.tracers["qni"])
        else:
            inputs["cdnc_factor"] = diagnostics["aerosol"].cdnc_factor

        def radii(x):
            number = ({"qnc": x["qnc"], "qni": x["qni"]} if prognostic else {})
            s = state.copy(temperature=x["temperature"],
                           tracers={"qc": x["qc"], "qi": x["qi"], **number})
            d = diagnostics if prognostic else {
                **diagnostics,
                "aerosol": diagnostics["aerosol"].copy(
                    cdnc_factor=x["cdnc_factor"])}
            return radiation_effective_radii(
                s, d, forcing, terrain, x["qc"], x["qi"],
                x["cloud_fraction"], 1.0e-3)

        number_inputs = (("['qnc']", "['qni']") if prognostic
                         else ("['cdnc_factor']",))
        # rtol 3e-3, not 2e-3: #1130 split eff_liquid_droplet_radius's cube
        # root of the quotient into a cube root of the numerator and of the
        # floored CDNC separately (a float32 reverse-mode overflow fix, see
        # cloud_utils.py). Two independently-rounded fractional powers (and
        # the division of their results) accumulate slightly more float32
        # rounding than the single combined power did; this projected
        # directional derivative's jvp-vs-central-difference agreement moves
        # from <0.2% to ~0.26% in the prognostic (2M) case as a result --
        # still well inside a legitimate float32 rounding margin, not a
        # wrong derivative (the 1m/non-prognostic case, unaffected, stays
        # under 2e-3).
        check_gradients(
            radii, (inputs,), rtol=3e-3,
            live_inputs=("['qc']", "['qi']", "['cloud_fraction']",
                         "['temperature']", *number_inputs))

    def test_broadcasting_native_over_the_horizontal_layout(self):
        """A (kx, ncols) and a (kx, ix, il) host give the same radii per column."""
        from types import SimpleNamespace

        from jcm.physics.radiation.cloud_optics import radiation_effective_radii
        state, diagnostics, forcing, _, cf = self._inputs(fmask=[0.0, 0.9])
        flat = radiation_effective_radii(
            state, diagnostics, forcing, SimpleNamespace(fmask=jnp.array([0.0, 0.9])),
            state.tracers["qc"], state.tracers["qi"], cf, 1.0e-3)
        grid = lambda a: a.reshape(a.shape[:1] + (2, 1))  # noqa: E731
        state3 = state.copy(
            temperature=grid(state.temperature),
            tracers={k: grid(v) for k, v in state.tracers.items()})
        diag3 = {**diagnostics,
                 "pressure_full": grid(diagnostics["pressure_full"]),
                 "air_density": grid(diagnostics["air_density"])}
        gridded = radiation_effective_radii(
            state3, diag3, forcing,
            SimpleNamespace(fmask=jnp.array([[0.0], [0.9]])),
            grid(state.tracers["qc"]), grid(state.tracers["qi"]), grid(cf),
            1.0e-3)
        for a, b in zip(flat, gridded):
            np.testing.assert_array_equal(np.asarray(grid(a)), np.asarray(b))


class TestHostEffectiveRadii:
    """``host_effective_radii``: a host's own radii, clamped like jcm's own (#1135)."""

    def _clouds(self, r_liq, r_ice):
        from types import SimpleNamespace
        return SimpleNamespace(r_eff_liq=jnp.asarray(r_liq),
                               r_eff_ice=jnp.asarray(r_ice))

    def test_missing_attributes_raise_with_a_clear_message(self):
        from types import SimpleNamespace

        from jcm.physics.radiation.cloud_optics import host_effective_radii
        with pytest.raises(ValueError, match="use_host_effective_radii"):
            host_effective_radii(
                SimpleNamespace(), jnp.array([1.0e-4]), jnp.array([0.0]),
                jnp.array([0.5]), 1.0e-3)

    def test_clamps_an_out_of_range_host_radius_in_cloud(self):
        from jcm.physics.radiation.cloud_optics import (
            RRTMGP_ICE_RADIUS_RANGE_UM, RRTMGP_LIQUID_RADIUS_RANGE_UM,
            host_effective_radii,
        )
        clouds = self._clouds(r_liq=jnp.array([1.0e4]), r_ice=jnp.array([1.0e-4]))
        r_liq, r_ice = host_effective_radii(
            clouds, jnp.array([1.0e-4]), jnp.array([1.0e-4]),
            jnp.array([0.5]), 1.0e-3)
        assert float(r_liq[0]) == RRTMGP_LIQUID_RADIUS_RANGE_UM[1]
        assert float(r_ice[0]) == RRTMGP_ICE_RADIUS_RANGE_UM[0]

    def test_forces_zero_in_a_clear_cell_regardless_of_host_value(self):
        """A host radius for a condensate-free layer is masked to 0, not trusted."""
        from jcm.physics.radiation.cloud_optics import host_effective_radii
        clouds = self._clouds(r_liq=jnp.array([11.0]), r_ice=jnp.array([40.0]))
        r_liq, r_ice = host_effective_radii(
            clouds, jnp.array([0.0]), jnp.array([0.0]), jnp.array([0.5]), 1.0e-3)
        assert float(r_liq[0]) == 0.0
        assert float(r_ice[0]) == 0.0

    def test_agrees_with_the_internal_law_when_the_host_supplies_it(self):
        """A host radius equal to jcm's own law passes the clamp unchanged.

        ``cloud_fraction = 1`` in the cloudy cell makes ``in_cloud_condensate``
        (grid-mean / max(cf, eps)) equal the grid-mean exactly, so the SAME
        ``qc``/``qi`` can be handed to both the low-level in-cloud law
        (``echam_cloud_effective_radii``) and the grid-mean-based
        ``host_effective_radii`` without a separate in-cloud/grid-mean
        conversion obscuring the comparison.
        """
        from jcm.physics.radiation.cloud_optics import (
            echam_cloud_effective_radii, host_effective_radii)
        qc = jnp.array([3.0e-4, 0.0])
        qi = jnp.array([5.0e-5, 0.0])
        cf = jnp.array([1.0, 0.0])
        t = jnp.array([260.0, 260.0])
        p = jnp.array([70000.0, 70000.0])
        cdnc = jnp.array([1.0e8, 1.0e8])
        icnc = jnp.array([3.0e5, 3.0e5])
        want_liq, want_ice = echam_cloud_effective_radii(
            qc, qi, t, p, cdnc, icnc, False, True)
        clouds = self._clouds(r_liq=want_liq, r_ice=want_ice)
        got_liq, got_ice = host_effective_radii(clouds, qc, qi, cf, 1.0e-3)
        np.testing.assert_array_equal(np.asarray(got_liq), np.asarray(want_liq))
        np.testing.assert_array_equal(np.asarray(got_ice), np.asarray(want_ice))

    def test_broadcasting_native_over_the_horizontal_layout(self):
        """A (kx,) column and a (kx, ncols) block agree per column."""
        from jcm.physics.radiation.cloud_optics import host_effective_radii
        col_liq, col_ice = jnp.array([9.0, 0.0]), jnp.array([30.0, 0.0])
        col_cw, col_ci = jnp.array([1.0e-4, 0.0]), jnp.array([2.0e-5, 0.0])
        col_cf = jnp.array([0.5, 0.0])
        flat = host_effective_radii(
            self._clouds(col_liq, col_ice), col_cw, col_ci, col_cf, 1.0e-3)

        ncols = 3
        bcast = lambda a: jnp.broadcast_to(a[:, None], (2, ncols))  # noqa: E731
        block = host_effective_radii(
            self._clouds(bcast(col_liq), bcast(col_ice)),
            bcast(col_cw), bcast(col_ci), bcast(col_cf), 1.0e-3)
        for a, b in zip(flat, block):
            np.testing.assert_array_equal(
                np.broadcast_to(np.asarray(a)[:, None], (2, ncols)),
                np.asarray(b))


class TestHeldDerivativesOfOpticallyEmptyLayers:
    """The Moss/Foot ice radius and the tau-weighted ssa and g hold the derivative of a
    layer with no ice crystals / no optical depth (``jcm.guarded_math``); float32, jit.
    """

    _AMOUNTS = np.array([0.0, 1e-38, 1e-30, 1e-25, 1e-15, 1e-10, 1e-8, 1e-4], np.float32)

    def test_ice_radius(self):
        iwc = jnp.asarray(self._AMOUNTS)
        out, tan = jax.jit(lambda x: jax.jvp(effective_radius_ice, (x,), (jnp.ones_like(x),)))(iwc)
        cot = jax.jit(lambda x: jax.vjp(effective_radius_ice, x)[1](jnp.ones_like(x)))(iwc)[0]
        assert bool(jnp.all(jnp.isfinite(out))) and bool(jnp.all(jnp.isfinite(tan)))
        assert bool(jnp.all(jnp.isfinite(cot)))
        plain = jnp.where(iwc > 0.0, 83.8 * jnp.where(iwc > 0.0, iwc, 1.0) ** 0.216, 83.8)
        np.testing.assert_array_equal(np.asarray(jax.jit(effective_radius_ice)(iwc)),
                                      np.asarray(jax.jit(lambda x: jnp.where(
                                          x > 0.0, 83.8 * jnp.where(x > 0.0, x, 1.0) ** 0.216,
                                          83.8))(iwc)))
        del plain
        slope = np.asarray(jax.vmap(jax.grad(effective_radius_ice))(iwc))
        np.testing.assert_array_equal(slope[:5], 0.0)       # at and below 1e-9 g/m3
        assert slope[-1] > 0.0
        # Negative control: the plain power's slope in a nearly empty cell.
        plain_slope = jax.vmap(jax.grad(lambda x: 83.8 * x ** 0.216))(iwc[2:5])
        assert float(plain_slope[1]) > 1e6

    @pytest.mark.parametrize("amount", _AMOUNTS)
    @pytest.mark.parametrize("which", ["liquid", "ice", "both"])
    def test_cloud_optics_derivatives_finite_for_vanishing_paths(self, amount, which):
        nlev = 6
        wp = jnp.full(nlev, amount if which != "ice" else 0.0, jnp.float32)
        ip = jnp.full(nlev, amount if which != "liquid" else 0.0, jnp.float32)
        dz = jnp.full(nlev, 500.0, jnp.float32)
        factor = jnp.float32(1.2)

        def total(w, i, d, f):
            sw, lw = cloud_optics(w, i, d, f)
            return sum(jnp.sum(x) for x in jax.tree_util.tree_leaves((sw, lw)))

        args = (wp, ip, dz, factor)
        _, tan = jax.jit(lambda *a: jax.jvp(total, a, tuple(jnp.ones_like(x) for x in a)))(*args)
        grads = jax.jit(jax.grad(total, argnums=(0, 1, 2, 3)))(*args)
        assert bool(jnp.isfinite(tan))
        for g in grads:
            assert bool(jnp.all(jnp.isfinite(g)))
