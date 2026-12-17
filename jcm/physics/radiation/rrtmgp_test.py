"""Tests for the RRTMGP radiation scheme wrapper.

Compares RRTMGP and grey radiation schemes with identical atmospheric inputs
to verify structural correctness and reasonable agreement.

Date: 2025-08-01
"""

import inspect
import pytest
import jax
import numpy as np
import jax.numpy as jnp
import jax_datetime as jdt
from datetime import datetime

from jcm.physics.radiation.grey_two_stream.radiation_scheme import radiation_scheme
from jcm.physics.radiation.rrtmgp import (
    radiation_scheme_rrtmgp,
)
from jcm.physics.radiation.radiation_types import (
    RadiationParameters,
    lagged_convection_type,
    liquid_inhomogeneity,
)
from jcm.physics.radiation.grey_two_stream.radiation_scheme_test import (
    create_test_atmosphere,
    create_default_aerosol_data,
    calculate_air_density,
    calculate_layer_thickness,
)


def _make_inputs(nlev=10):
    """Create identical input set for both radiation schemes."""
    atm = create_test_atmosphere(nlev=nlev)
    params = RadiationParameters.default()
    aerosol = create_default_aerosol_data(nlev=nlev, parameters=params)

    air_density = calculate_air_density(
        atm["pressure_levels"], atm["temperature"]
    )
    layer_thickness = calculate_layer_thickness(
        atm["pressure_levels"], atm["temperature"]
    )

    # Summer solstice, equatorial point
    date = jdt.Datetime.from_pydatetime(datetime(2024, 6, 21, 12, 0))
    from jcm.forcing import SolarGeometry
    from jax_solar import OrbitalTime
    ot = OrbitalTime.from_datetime(date)
    solar = SolarGeometry(
        tyear=jnp.asarray(ot.orbital_phase / (2.0 * jnp.pi), dtype=jnp.float32),
        orbital_phase=jnp.asarray(ot.orbital_phase, dtype=jnp.float32),
        synodic_phase=jnp.asarray(ot.synodic_phase, dtype=jnp.float32),
    )

    return dict(
        temperature=atm["temperature"],
        specific_humidity=atm["specific_humidity"],
        pressure_levels=atm["pressure_levels"],
        pressure_interfaces=atm["pressure_interfaces"],
        layer_thickness=layer_thickness,
        air_density=air_density,
        cloud_water=atm["cloud_water"],
        cloud_ice=atm["cloud_ice"],
        cloud_fraction=atm["cloud_fraction"],
        surface_temperature=jnp.array(300.0),
        surface_albedo_vis=jnp.array(0.07),
        surface_albedo_nir=jnp.array(0.07),
        surface_emissivity=jnp.array(0.98),
        solar=solar,
        latitude=0.0,
        longitude=0.0,
        parameters=params,
        aerosol_data=aerosol,
        ozone_vmr=None,
        co2_vmr=400e-6,
        # The radii the RRTMGP term would form for this column (ECHAM 1M
        # prescribed droplet number, maritime), so the scheme is exercised
        # with the radius law it runs with in the model.
        **_column_radii(atm, air_density),
    )


def _column_radii(atm, air_density, cld_frac_min=1e-3):
    """``r_eff_liq_um`` / ``r_eff_ice_um`` for a test column, ECHAM 1M inputs."""
    from jcm.physics.clouds.cloud_utils import prescribed_cdnc_profile
    from jcm.physics.radiation.cloud_optics import echam_cloud_effective_radii
    from jcm.physics.radiation.mcica import in_cloud_condensate

    cw = in_cloud_condensate(atm["cloud_water"], atm["cloud_fraction"],
                             eps=cld_frac_min)
    ci = in_cloud_condensate(atm["cloud_ice"], atm["cloud_fraction"],
                             eps=cld_frac_min)
    r_liq, r_ice = echam_cloud_effective_radii(
        cw, ci, atm["temperature"], atm["pressure_levels"],
        prescribed_cdnc_profile(atm["pressure_levels"], False),
        jnp.zeros_like(atm["temperature"]), False, prognostic_number=False,
    )
    return dict(r_eff_liq_um=r_liq, r_eff_ice_um=r_ice)


def _grey_inputs(inputs):
    """Return ``inputs`` without the effective radii the grey scheme does not take."""
    return {k: v for k, v in inputs.items()
            if k not in ("r_eff_liq_um", "r_eff_ice_um")}


def _solstice_solar(hour):
    """June-solstice solar geometry at a given UTC hour."""
    from datetime import datetime

    import jax_datetime as jdt
    from jax_solar import OrbitalTime

    from jcm.forcing import SolarGeometry

    ot = OrbitalTime.from_datetime(
        jdt.Datetime.from_pydatetime(datetime(2024, 6, 21, hour, 0)))
    return SolarGeometry(
        tyear=jnp.asarray(ot.orbital_phase / (2.0 * jnp.pi),
                          dtype=jnp.float32),
        orbital_phase=jnp.asarray(ot.orbital_phase, dtype=jnp.float32),
        synodic_phase=jnp.asarray(ot.synodic_phase, dtype=jnp.float32),
    )


def _solstice_noon_solar():
    """June-solstice, 12:00 UTC solar geometry.

    At this instant longitude 0 is local noon and longitude 180 is local
    midnight, so a fixture placing columns at those two longitudes gets one
    genuinely sunlit and one genuinely dark column — the condition the
    shortwave paths need in order to be exercised at all.
    """
    from datetime import datetime

    import jax_datetime as jdt
    from jax_solar import OrbitalTime

    from jcm.forcing import SolarGeometry

    ot = OrbitalTime.from_datetime(
        jdt.Datetime.from_pydatetime(datetime(2024, 6, 21, 12, 0)))
    return SolarGeometry(
        tyear=jnp.asarray(ot.orbital_phase / (2.0 * jnp.pi),
                          dtype=jnp.float32),
        orbital_phase=jnp.asarray(ot.orbital_phase, dtype=jnp.float32),
        synodic_phase=jnp.asarray(ot.synodic_phase, dtype=jnp.float32),
    )


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------

class TestRRTMGPTermCacheCoords:
    """The composable term caches per-column lat/lon at ``cache_coords``."""

    def test_cache_coords_sets_per_column_latlon(self):
        from dinosaur.sigma_coordinates import SigmaCoordinates
        from jcm.physics.radiation.rrtmgp import RRTMGPRadiation
        from jcm.utils import get_coords

        coords = get_coords(
            SigmaCoordinates.equidistant(8), spectral_truncation=21,
        )
        term = RRTMGPRadiation()
        assert not term._coords_cached
        term.cache_coords(coords)
        assert term._coords_cached
        nlon, nlat = coords.horizontal.nodal_shape
        ncols = nlon * nlat
        # One latitude / longitude per column, in degrees.
        lats = term._lats.get_value()
        lons = term._lons.get_value()
        assert lats.shape == (ncols,)
        assert lons.shape == (ncols,)
        assert float(jnp.max(jnp.abs(lats))) <= 90.0 + 1e-3


class TestRRTMGPEffectiveRadii:
    """The RRTMGP input prep hands the library exactly the radii it is given.

    The radii are formed upstream from the current state
    (``cloud_optics.radiation_effective_radii``); the prep only reorders and
    converts them, with no substitution for a zero.
    """

    K_CIRRUS = 1  # TOA-first index of the cirrus layer

    def _make_state(self, nlev=8, dz=5000.0, iwc_gm3=1e-4):
        """In-cloud-condensate RadiationState with one thin cirrus layer."""
        import jcm.constants as c
        from jcm.physics.radiation.grey_two_stream.radiation_scheme import (
            prepare_radiation_state,
        )

        pressure_levels = jnp.linspace(10000.0, 90000.0, nlev)  # TOA-first
        pressure_interfaces = jnp.linspace(5000.0, 95000.0, nlev + 1)
        temperature = jnp.full(nlev, 250.0)
        air_density = pressure_levels / (c.rd * temperature)
        layer_thickness = jnp.full(nlev, dz)
        cloud_ice = jnp.zeros(nlev).at[self.K_CIRRUS].set(
            iwc_gm3 * 1e-3 / air_density[self.K_CIRRUS]
        )
        state = prepare_radiation_state(
            temperature=temperature,
            specific_humidity=jnp.full(nlev, 1e-4),
            pressure_levels=pressure_levels,
            pressure_interfaces=pressure_interfaces,
            layer_thickness=layer_thickness,
            air_density=air_density,
            cloud_water=jnp.zeros(nlev),
            cloud_ice=cloud_ice,
            cloud_fraction=jnp.zeros(nlev).at[self.K_CIRRUS].set(0.3),
            cos_zenith=jnp.array(0.5),
        )
        return state, layer_thickness

    @staticmethod
    def _r_eff_um(rrtmgp_input, key, nlev):
        """Interior r_eff profile (um), flipped back to TOA-first."""
        interior = rrtmgp_input[key][0, 0, 1:-1]
        assert interior.shape == (nlev,)
        return interior[::-1] * 1e6

    def test_radii_pass_through_unchanged_including_zero(self):
        """Given radii reach the library as given (um -> m), zeros included."""
        from jcm.physics.radiation.rrtmgp import prepare_rrtmgp_data

        nlev = 8
        k = self.K_CIRRUS
        state, layer_thickness = self._make_state(nlev=nlev, iwc_gm3=1e-4)
        r_eff_liq_um = jnp.zeros(nlev).at[k + 2].set(9.5)
        r_eff_ice_um = jnp.zeros(nlev).at[k].set(25.0)
        out = prepare_rrtmgp_data(
            state, layer_thickness, jnp.array(290.0),
            r_eff_liq_um=r_eff_liq_um, r_eff_ice_um=r_eff_ice_um,
        )
        r_liq = self._r_eff_um(out, "cloud_r_eff_liq", nlev)
        r_ice = self._r_eff_um(out, "cloud_r_eff_ice", nlev)
        np.testing.assert_allclose(r_liq, r_eff_liq_um, rtol=1e-5, atol=0)
        np.testing.assert_allclose(r_ice, r_eff_ice_um, rtol=1e-5, atol=0)

    def test_scheme_requires_radii(self):
        """No radius means no solve: there is no fallback to select."""
        inputs = _make_inputs()
        inputs.pop("r_eff_liq_um")
        with pytest.raises(TypeError, match="radiation_effective_radii"):
            radiation_scheme_rrtmgp(**inputs)


class TestRRTMGPScheme:
    """Test the RRTMGP radiation scheme produces valid outputs."""

    def test_rrtmgp_produces_valid_heating(self):
        """RRTMGP heating rates should be finite and non-trivial."""
        inputs = _make_inputs(nlev=10)
        tend, diag = radiation_scheme_rrtmgp(**inputs)

        assert jnp.all(jnp.isfinite(tend.temperature_tendency))
        assert jnp.all(jnp.isfinite(tend.longwave_heating))
        assert jnp.all(jnp.isfinite(tend.shortwave_heating))
        # At least some non-zero heating
        assert jnp.mean(jnp.abs(tend.temperature_tendency)) > 1e-8

    def test_rrtmgp_diagnostics_valid(self):
        """Surface/TOA flux diagnostics should be non-negative and finite."""
        inputs = _make_inputs(nlev=10)
        _, diag = radiation_scheme_rrtmgp(**inputs)

        assert jnp.isfinite(diag.surface_sw_down)
        assert jnp.isfinite(diag.surface_lw_down)
        assert jnp.isfinite(diag.toa_lw_up)
        assert diag.surface_lw_down >= 0.0
        assert diag.toa_lw_up >= 0.0


class TestRRTMGPGreenhouseGases:
    """Prescribed GHG profiles must reach the gas optics and warm the column.

    Covers the ``vmr_fields`` plumbing for O3 / CH4 / N2O (CO2 rides along
    in every test via ``_make_inputs``) and the scalar ``cdnc_factor``
    normalisation branch.
    """

    def test_public_ppmv_contract_converts_each_gas_once(self):
        """A realistic ppmv input must reach gas optics as mol/mol (#749)."""
        from jcm.forcing import ForcingData
        from jcm.physics.chemistry.simple_chemistry import ChemistryData
        from jcm.physics.radiation.rrtmgp import (
            _greenhouse_gas_mole_fractions,
        )

        chemistry = ChemistryData.zeros((1,), 2).copy(
            ozone_vmr=jnp.full((2, 1), 8.0),
            methane_vmr=jnp.full((2, 1), 1.9),
        )
        forcing = ForcingData.zeros(
            (1,), co2_vmr=jnp.asarray(420.0), n2o_vmr=jnp.asarray(0.327),
        )

        ozone, methane, co2, n2o = _greenhouse_gas_mole_fractions(
            chemistry, forcing,
        )
        np.testing.assert_allclose(ozone, 8.0e-6)
        np.testing.assert_allclose(methane, 1.9e-6)
        np.testing.assert_allclose(co2, 420.0e-6)
        np.testing.assert_allclose(n2o, 0.327e-6)

    def test_added_ghgs_reduce_olr(self):
        nlev = 10
        base = _make_inputs(nlev=nlev)
        base["compute_cre"] = False
        # Scalar (ndim == 0) cdnc factor exercises the normalisation branch.
        base["aerosol_data"] = base["aerosol_data"].copy(
            cdnc_factor=jnp.float32(1.0),
        )
        _, diag_base = radiation_scheme_rrtmgp(**base)

        enhanced = dict(base)
        # 4x CO2 + realistic CH4 / N2O + a stratosphere-weighted O3 profile.
        enhanced["co2_vmr"] = 1600e-6
        enhanced["ch4_vmr"] = jnp.array(1.8e-6)
        enhanced["n2o_vmr"] = jnp.array(320e-9)
        enhanced["ozone_vmr"] = jnp.geomspace(8e-6, 3e-8, nlev)  # TOA-first
        _, diag_ghg = radiation_scheme_rrtmgp(**enhanced)

        olr_base = float(diag_base.toa_lw_up)
        olr_ghg = float(diag_ghg.toa_lw_up)
        assert np.isfinite(olr_base) and np.isfinite(olr_ghg)
        # Greenhouse effect: more absorbers -> less outgoing longwave.
        assert olr_ghg < olr_base, (
            f"adding 4xCO2+CH4+N2O+O3 must reduce OLR "
            f"(base {olr_base:.2f}, ghg {olr_ghg:.2f} W/m2)"
        )
        # The reduction should be a few W/m2, not a rounding artefact.
        assert olr_base - olr_ghg > 1.0


class TestColumnVectorHelper:
    def test_column_vector_reshapes_vmapped_scalars(self):
        from jcm.physics.radiation.rrtmgp import _column_vector_rrtmgp

        vals = jnp.arange(6.0).reshape(6, 1)
        out = _column_vector_rrtmgp(vals, 6)
        assert out.shape == (6,)
        assert jnp.allclose(out, jnp.arange(6.0))


class _RRTMGPTermFixture:
    """Shared column fixture for the term-level RRTMGP test classes.

    Deliberately carries NO tests. The aerosol-free classes used to
    *subclass* the test class, which re-ran its whole suite — including a
    parametrised case — three times over, at the doubled cost of the
    clear-sky companion the aerosol-free classes enable. Sharing the
    fixture through a mixin keeps the setup in one place without
    multiplying the work.
    """

    NLEV = 8
    NCOLS = 2
    # The clear-sky fluxes. Off in the base class (they add a transport per
    # g-point to the one call), on in the aerosol-free subclasses so that
    # toa_*_up_clear_noa are non-zero and therefore actually testable.
    COMPUTE_CRE = False
    DT = 1800.0

    def _term_and_inputs(self, use_host_effective_radii=False):
        import jcm.constants as c
        from flax import nnx
        from jcm.forcing import ForcingData
        from jcm.physics.aerosol.aerosol_types import AerosolData
        from jcm.physics.chemistry.simple_chemistry import ChemistryData
        from jcm.physics.clouds.cloud_data import CloudData
        from jcm.physics.radiation.radiation_types import RadiationData
        from jcm.physics.radiation.rrtmgp import RRTMGPRadiation
        from jcm.physics.surface.echam.surface_types import SurfaceData
        from jcm.physics_interface import PhysicsState

        nlev, ncols = self.NLEV, self.NCOLS

        # Recompute every 2nd step: interval = 2 x dt.
        params = RadiationParameters.default(radiation_interval=2 * self.DT)
        term = RRTMGPRadiation(params=params,
                               compute_cre=self.COMPUTE_CRE,
                               use_host_effective_radii=use_host_effective_radii)
        # Per-column lat/lon normally cached from the model coords. The two
        # columns straddle the terminator ON PURPOSE: at the solstice noon
        # below, longitude 0 is local noon (sunlit) and longitude 180 is
        # local midnight (dark).
        #
        # This matters more than it looks. The fixture used to pass
        # ForcingData.zeros() with no solar geometry, which left EVERY
        # column dark at every step: toa_sw_down == 0, toa_sw_up == 0. The
        # shortwave half of the radiation term — and three of the four
        # published *noa fields — then had no non-zero coverage anywhere,
        # so a mutation making all four slots hold the LONGWAVE fraction
        # passed the entire suite (jax-gcm#649).
        term._lats = nnx.Variable(jnp.array([0.0, 45.0]))
        term._lons = nnx.Variable(jnp.array([0.0, 180.0]))

        # A plausible TOA-first clear-sky column, broadcast to 2 columns.
        col = lambda profile: jnp.broadcast_to(  # noqa: E731
            jnp.asarray(profile)[:, None], (len(profile), ncols),
        )
        p_full = jnp.linspace(2e3, 9.5e4, nlev)
        p_half = jnp.linspace(1e3, 1.0e5, nlev + 1)
        T = jnp.linspace(220.0, 288.0, nlev)
        rho = p_full / (c.rd * T)
        dz = (p_half[1:] - p_half[:-1]) / (rho * c.grav)

        state = PhysicsState.zeros(
            (nlev, ncols),
            temperature=col(T),
            specific_humidity=col(jnp.geomspace(1e-6, 8e-3, nlev)),
            normalized_surface_pressure=jnp.ones((ncols,)),
        )
        diagnostics = {
            "_dt_seconds": self.DT,
            "pressure_full": col(p_full),
            "pressure_half": col(p_half),
            "layer_thickness": col(dz),
            "air_density": col(rho),
            "radiation": RadiationData.zeros((ncols,), nlev).copy(
                surface_albedo_vis=jnp.full((ncols,), 0.07),
                surface_albedo_nir=jnp.full((ncols,), 0.07),
                surface_emissivity=jnp.full((ncols,), 0.98),
            ),
            "surface": SurfaceData.zeros((ncols,), nlev).copy(
                surface_temperature=jnp.full((ncols,), 288.0),
            ),
            "chemistry": ChemistryData.zeros((ncols,), nlev),
            "aerosol": AerosolData.zeros((ncols,), nlev),
            "clouds": CloudData.zeros((ncols,), nlev),
        }
        forcing = ForcingData.zeros((ncols,), solar=_solstice_noon_solar())
        return term, state, diagnostics, forcing

    def assert_sunlit_and_dark(self, rad):
        """Anti-vacuity guard: the fixture must actually see the sun.

        Every shortwave assertion in this class is `0 == 0` if the solar
        geometry is degenerate, so tests that depend on a live shortwave
        call this first rather than trusting the fixture (jax-gcm#649).
        """
        down = np.asarray(rad.toa_sw_down)
        assert down.max() > 1.0, f"no sunlit column: toa_sw_down={down}"
        assert down.min() < 1.0, f"no dark column: toa_sw_down={down}"


    def _seed_aerosol_and_cloud(self, diagnostics, state):
        """Give the fixture a visibly dusty AND partly cloudy atmosphere.

        Two independent anti-vacuity requirements (jax-gcm#649):

        * With zero aerosol the aerosol-on and aerosol-off solves are
          identical, so no test could tell the branches apart.
        * With zero cloud the clear-sky fluxes equal the all-sky fluxes, so
          a crossing between ``toa_sw_up`` and ``toa_sw_up_clear`` would be
          invisible. Seeding cloud makes all four ``*noa`` keys distinct.
        """
        nlev, ncols = self.NLEV, self.NCOLS
        aer = diagnostics["aerosol"]
        clouds = diagnostics["clouds"]
        diagnostics = {**diagnostics, "aerosol": aer.copy(
            aod_profile=jnp.full((nlev, ncols), 0.05),
            ssa_profile=jnp.full((nlev, ncols), 0.9),
            asy_profile=jnp.full((nlev, ncols), 0.7),
            aod_total=jnp.full((ncols,), 0.4),
            aod_sw_per_band=jnp.full((14, nlev, ncols), 0.05),
            ssa_sw_per_band=jnp.full((14, nlev, ncols), 0.9),
            asy_sw_per_band=jnp.full((14, nlev, ncols), 0.7),
            aod_lw_per_band=jnp.full((16, nlev, ncols), 0.02),
            ssa_lw_per_band=jnp.full((16, nlev, ncols), 0.5),
            asy_lw_per_band=jnp.full((16, nlev, ncols), 0.5),
        ), "clouds": clouds.copy(
            cloud_fraction=jnp.full((nlev, ncols), 0.5),
        )}
        # Condensate lives on the state tracers, not on CloudData.
        state = state.copy(tracers={
            **state.tracers,
            "qc": jnp.full((nlev, ncols), 2e-5),
            "qi": jnp.full((nlev, ncols), 5e-6),
        })
        return diagnostics, state

    def _cloudy(self, prognostic=False, use_host_effective_radii=False):
        """Build a term + cloudy/dusty inputs, with the top level left clear.

        Shared by ``TestRRTMGPTermEffectiveRadii`` (the default, internal
        radius law) and ``TestRRTMGPHostEffectiveRadii`` (the host-radii
        path), so both exercise exactly the same atmosphere.
        """
        term, state, diagnostics, forcing = self._term_and_inputs(
            use_host_effective_radii=use_host_effective_radii)
        diagnostics, state = self._seed_aerosol_and_cloud(diagnostics, state)
        # Leave the top level clear, so "phase absent" is exercised too.
        clouds = diagnostics["clouds"]
        diagnostics = {**diagnostics, "clouds": clouds.copy(
            cloud_fraction=clouds.cloud_fraction.at[0].set(0.0))}
        if prognostic:
            nlev, ncols = self.NLEV, self.NCOLS
            state = state.copy(tracers={
                **state.tracers,
                "qnc": jnp.full((nlev, ncols), 3.0e8),
                "qni": jnp.full((nlev, ncols), 2.0e4),
            })
        return term, state, diagnostics, forcing

    def _expected(self, state, diagnostics, forcing, term):
        """Return the radii jcm's OWN law would form for ``state``/``diagnostics``.

        What :func:`~jcm.physics.radiation.rrtmgp.RRTMGPRadiation
        ._compute_full` computes internally with
        ``use_host_effective_radii=False`` -- used both to check the
        default path's published radii and, baked into a host's
        ``clouds.r_eff_liq``/``r_eff_ice``, as the host-path agreement test's
        input.
        """
        from jcm.physics.radiation.cloud_optics import radiation_effective_radii
        from jcm.physics.clouds.cloud_data import radiation_cloud_fields

        cw, ci, cf = radiation_cloud_fields(state, diagnostics)
        return radiation_effective_radii(
            state, diagnostics, forcing, None, cw, ci, cf,
            term.params.get_value().cld_frac_min)


class TestRRTMGPTermComputeAndCache(_RRTMGPTermFixture):
    """Term-level ``__call__``: full compute, sub-step caching, carry wiring.

    Drives ``RRTMGPRadiation`` exactly the way ``ComposablePhysics`` does —
    a column-vectorised ``PhysicsState`` plus the shared diagnostics dict —
    with ``radiation_interval = 2 x dt``, so the first call must run the
    full scheme and the second call must replay the cached heating rates
    (while still bumping the radiation step counter).
    """

    def test_compute_then_cache_cycle(self):
        term, state, diagnostics, forcing = self._term_and_inputs()

        # --- Step 0: radiation step counter 0 -> full compute.
        tend1, diag1 = term(state, diagnostics, forcing, None)
        rad1 = diag1["radiation"]
        assert int(rad1.step) == 1, "step counter must advance on compute"
        assert tend1.temperature.shape == (self.NLEV, self.NCOLS)
        assert bool(jnp.all(jnp.isfinite(tend1.temperature)))
        # Clear-sky OLR from a 288 K surface must be physically sized.
        olr = np.asarray(rad1.toa_lw_up)
        assert olr.shape == (self.NCOLS,)
        assert np.all(olr > 100.0) and np.all(olr < 400.0), f"OLR {olr}"
        # The tendency the term reports is the total heating rate.
        np.testing.assert_allclose(
            np.asarray(tend1.temperature),
            np.asarray(rad1.sw_heating_rate + rad1.lw_heating_rate),
            rtol=1e-5, atol=1e-10,
        )
        # CRE mirror onto the clouds carry.
        np.testing.assert_array_equal(
            np.asarray(diag1["clouds"].toa_lw_up_all),
            np.asarray(rad1.toa_lw_up),
        )
        np.testing.assert_array_equal(
            np.asarray(diag1["clouds"].toa_sw_up_all),
            np.asarray(rad1.toa_sw_up),
        )

        # --- Step 1: interval = 2 steps -> cached replay. Perturb the
        # atmosphere to prove the output comes from the cache, not a
        # recompute.
        hot_state = state.copy(temperature=state.temperature + 10.0)
        tend2, diag2 = term(hot_state, diag1, forcing, None)
        rad2 = diag2["radiation"]
        assert int(rad2.step) == 2, "step counter must advance on cached steps"
        np.testing.assert_array_equal(
            np.asarray(rad2.toa_lw_up), np.asarray(rad1.toa_lw_up),
        )
        np.testing.assert_array_equal(
            np.asarray(rad2.lw_heating_rate),
            np.asarray(rad1.lw_heating_rate),
        )
        np.testing.assert_allclose(
            np.asarray(tend2.temperature),
            np.asarray(rad1.sw_heating_rate + rad1.lw_heating_rate),
            rtol=1e-5, atol=1e-10,
        )


class TestLandAlbedoHeldBetweenSolves(_RRTMGPTermFixture):
    """The land tile's albedo follows the radiation's solve cadence (#979).

    The radiation holds ``surface_sw_down``/``_sw_up`` between solves, so the
    land's net shortwave must use the land albedo of the same solve:
    ``surface.land_albedo_at_solve`` is written when the term solves and held
    when it replays its cache. The fixture's interval is two steps, so call 0
    solves, call 1 replays and call 2 solves again.
    """

    @staticmethod
    def _optics(ncols, land_albedo):
        return {
            "albedo_vis": jnp.full((ncols,), 0.07), "albedo_nir": jnp.full((ncols,), 0.07),
            "emissivity": jnp.full((ncols,), 0.98),
            "land_albedo": jnp.full((ncols,), land_albedo),
            "land_emissivity": jnp.full((ncols,), 0.95),
        }

    def _grey(self, rrtmgp_term):
        from flax import nnx
        from jcm.physics.radiation.grey_two_stream.radiation_scheme import (
            GreyTwoStreamRadiation,
        )

        term = GreyTwoStreamRadiation(params=rrtmgp_term.params.get_value())
        term._lats = nnx.Variable(rrtmgp_term._lats.get_value())
        term._lons = nnx.Variable(rrtmgp_term._lons.get_value())
        return term

    @pytest.mark.parametrize("scheme", ["rrtmgp", "grey"])
    def test_a_solve_refreshes_it_and_a_replay_holds_it(self, scheme):
        from jcm.physics.radiation import SURFACE_OPTICS_KEY

        term, state, diagnostics, forcing = self._term_and_inputs()
        if scheme == "grey":
            term = self._grey(term)
        ncols = self.NCOLS
        held = []
        # The albedo the boundary conditions publish at calls 0 (solve), 1
        # (replay) and 2 (solve).
        for albedo in (0.70, 0.40, 0.25):
            diagnostics = {**diagnostics, SURFACE_OPTICS_KEY: self._optics(ncols, albedo)}
            _, diagnostics = term(state, diagnostics, forcing, None)
            held.append(np.asarray(diagnostics["surface"].land_albedo_at_solve))
        np.testing.assert_allclose(held[0], 0.70)   # solved with 0.70
        np.testing.assert_allclose(held[1], 0.70)   # replay: still the solve's
        np.testing.assert_allclose(held[2], 0.25)   # next solve

    def test_without_published_land_optics_nothing_is_held(self):
        """A host with no boundary-condition term leaves the slot unset."""
        term, state, diagnostics, forcing = self._term_and_inputs()
        _, out = term(state, diagnostics, forcing, None)
        np.testing.assert_array_equal(np.asarray(out["surface"].land_albedo_at_solve), 0.0)


class TestRRTMGPTermEffectiveRadii(_RRTMGPTermFixture):
    """The term radiates with radii of the CURRENT state (#929).

    ECHAM forms the droplet and crystal radii inside its radiation call
    (``mo_cloud_optics.f90::cloud_optics``); nothing about them may be read
    back from the carried ``clouds`` diagnostic -- true of the DEFAULT path
    this class exercises (every test here constructs the term without
    ``use_host_effective_radii``). ``TestRRTMGPHostEffectiveRadii`` covers
    the one documented exception, where the term is explicitly told to read
    them back from a host.
    """

    # ``_cloudy``/``_expected`` live on ``_RRTMGPTermFixture`` (shared with
    # ``TestRRTMGPHostEffectiveRadii``, #1135).

    @pytest.mark.parametrize("prognostic", [False, True], ids=["1m", "2m"])
    def test_published_radii_are_the_current_state_law(self, prognostic):
        term, state, diagnostics, forcing = self._cloudy(prognostic)
        _, out = term(state, diagnostics, forcing, None)
        want_liq, want_ice = self._expected(state, diagnostics, forcing, term)
        got = out["clouds"]
        np.testing.assert_allclose(np.asarray(got.r_eff_liq),
                                   np.asarray(want_liq), rtol=1e-6)
        np.testing.assert_allclose(np.asarray(got.r_eff_ice),
                                   np.asarray(want_ice), rtol=1e-6)
        # The clear top level reports ECHAM's 0; cloudy levels a radius.
        assert np.all(np.asarray(got.r_eff_liq)[0] == 0.0)
        assert np.all(np.asarray(got.r_eff_liq)[1:] > 0.0)
        assert np.all(np.asarray(got.r_eff_ice)[1:] > 0.0)

    def test_prognostic_and_prescribed_number_differ(self):
        """The 2M tracers, not ECHAM's 1M profile, set the 2M radius."""
        term, state, diagnostics, forcing = self._cloudy(False)
        _, out_1m = term(state, diagnostics, forcing, None)
        term, state, diagnostics, forcing = self._cloudy(True)
        _, out_2m = term(state, diagnostics, forcing, None)
        assert not np.allclose(np.asarray(out_1m["clouds"].r_eff_liq)[1:],
                               np.asarray(out_2m["clouds"].r_eff_liq)[1:])

    def test_carried_radius_is_never_an_input(self):
        """Any carried radius, zero or not, leaves the heating unchanged."""
        term, state, diagnostics, forcing = self._cloudy()
        tend_zero, _ = term(state, diagnostics, forcing, None)
        clouds = diagnostics["clouds"]
        carried = {**diagnostics, "clouds": clouds.copy(
            r_eff_liq=jnp.full_like(clouds.r_eff_liq, 3.0),
            r_eff_ice=jnp.full_like(clouds.r_eff_ice, 120.0))}
        tend_carried, _ = term(state, carried, forcing, None)
        np.testing.assert_array_equal(np.asarray(tend_zero.temperature),
                                      np.asarray(tend_carried.temperature))

    def test_cached_step_reports_the_radii_of_its_solve(self):
        term, state, diagnostics, forcing = self._cloudy()
        _, out1 = term(state, diagnostics, forcing, None)
        wetter = state.copy(tracers={
            **state.tracers, "qc": state.tracers["qc"] * 8.0})
        _, out2 = term(wetter, out1, forcing, None)      # cached step
        np.testing.assert_array_equal(np.asarray(out2["clouds"].r_eff_liq),
                                      np.asarray(out1["clouds"].r_eff_liq))


class TestRRTMGPHostEffectiveRadii(_RRTMGPTermFixture):
    """``use_host_effective_radii``: the host's own radii replace the term's
    own law (#1135, jax-les climate-analytics-lab/jax-les#55).
    """

    def test_flag_off_matches_default_behaviour(self):
        """``use_host_effective_radii=False`` (implicit or explicit) is
        bit-identical: the new code path must change nothing by default.
        """
        term_a, state_a, diagnostics_a, forcing_a = self._cloudy()
        tend_a, out_a = term_a(state_a, diagnostics_a, forcing_a, None)

        term_b, state_b, diagnostics_b, forcing_b = self._cloudy(
            use_host_effective_radii=False)
        tend_b, out_b = term_b(state_b, diagnostics_b, forcing_b, None)

        np.testing.assert_array_equal(np.asarray(tend_a.temperature),
                                      np.asarray(tend_b.temperature))
        np.testing.assert_array_equal(np.asarray(out_a["clouds"].r_eff_liq),
                                      np.asarray(out_b["clouds"].r_eff_liq))
        np.testing.assert_array_equal(np.asarray(out_a["clouds"].r_eff_ice),
                                      np.asarray(out_b["clouds"].r_eff_ice))
        np.testing.assert_array_equal(np.asarray(out_a["radiation"].toa_lw_up),
                                      np.asarray(out_b["radiation"].toa_lw_up))
        np.testing.assert_array_equal(np.asarray(out_a["radiation"].toa_sw_up),
                                      np.asarray(out_b["radiation"].toa_sw_up))

    @pytest.mark.parametrize("prognostic", [False, True], ids=["1m", "2m"])
    def test_host_radii_matching_the_internal_law_reproduce_identical_fluxes(
        self, prognostic,
    ):
        """The agreement test the issue asks for: a host that supplies
        EXACTLY the radii jcm's own law would form gets exactly jcm's own
        fluxes back, whether the internal law would have taken the
        prescribed (1M) or prognostic (2M) number path.
        """
        term_ref, state_ref, diagnostics_ref, forcing_ref = self._cloudy(prognostic)
        tend_ref, out_ref = term_ref(state_ref, diagnostics_ref, forcing_ref, None)

        term_host, state_host, diagnostics_host, forcing_host = self._cloudy(
            prognostic, use_host_effective_radii=True)
        want_liq, want_ice = self._expected(
            state_host, diagnostics_host, forcing_host, term_host)
        clouds_host = diagnostics_host["clouds"]
        diagnostics_host = {**diagnostics_host, "clouds": clouds_host.copy(
            r_eff_liq=want_liq, r_eff_ice=want_ice)}
        tend_host, out_host = term_host(
            state_host, diagnostics_host, forcing_host, None)

        # Floating-point tolerance, not bit-identity: "want_liq"/"want_ice"
        # are computed by a STANDALONE call to radiation_effective_radii
        # (via ``_expected``), while the reference run's radii are the same
        # formula fused into the much larger ``_compute_full`` jaxpr -- two
        # different XLA fusion contexts for mathematically identical float32
        # arithmetic can legitimately round a few ULPs apart (observed here:
        # ~5e-6 relative on the radii, amplified to ~3e-5 relative on the
        # flux through RRTMGP's nonlinear table interpolation). That is a
        # property of comparing two compilations of the same formula, not a
        # disagreement between the host and internal PATHS -- the whole
        # point of the agreement test.
        rtol = 1e-4
        np.testing.assert_allclose(np.asarray(tend_host.temperature),
                                   np.asarray(tend_ref.temperature),
                                   rtol=rtol, atol=1e-9)
        np.testing.assert_allclose(
            np.asarray(out_host["radiation"].toa_lw_up),
            np.asarray(out_ref["radiation"].toa_lw_up), rtol=rtol)
        np.testing.assert_allclose(
            np.asarray(out_host["radiation"].toa_sw_up),
            np.asarray(out_ref["radiation"].toa_sw_up), rtol=rtol)
        np.testing.assert_allclose(np.asarray(out_host["clouds"].r_eff_liq),
                                   np.asarray(out_ref["clouds"].r_eff_liq),
                                   rtol=rtol)
        np.testing.assert_allclose(np.asarray(out_host["clouds"].r_eff_ice),
                                   np.asarray(out_ref["clouds"].r_eff_ice),
                                   rtol=rtol)

    def test_host_radii_that_differ_change_the_fluxes(self):
        """Anti-vacuity: a DIFFERENT host radius must actually change the
        solve, or the agreement test above would pass trivially for any
        flag-on run regardless of what it fed in.
        """
        term_ref, state_ref, diagnostics_ref, forcing_ref = self._cloudy()
        tend_ref, _ = term_ref(state_ref, diagnostics_ref, forcing_ref, None)

        term_host, state_host, diagnostics_host, forcing_host = self._cloudy(
            use_host_effective_radii=True)
        clouds_host = diagnostics_host["clouds"]
        # An arbitrary, much larger liquid radius -- still inside the table
        # range, so the clamp does not mask the difference away.
        diagnostics_host = {**diagnostics_host, "clouds": clouds_host.copy(
            r_eff_liq=jnp.full_like(clouds_host.r_eff_liq, 20.0),
            r_eff_ice=jnp.full_like(clouds_host.r_eff_ice, 80.0))}
        tend_host, _ = term_host(state_host, diagnostics_host, forcing_host, None)

        assert not np.allclose(np.asarray(tend_host.temperature),
                               np.asarray(tend_ref.temperature))

    def test_cached_step_ignores_the_hosts_fresh_radius(self):
        """A cached step must report the radii of the LAST SOLVE, never
        whatever the host happens to have written to ``clouds.r_eff_liq``/
        ``r_eff_ice`` for the CURRENT step (a review finding on this PR): a
        host supplies a fresh radius every step regardless of whether this
        term is actually solving, so that field is no longer a reliable
        "last solve" carry once the flag is on -- the fix is
        ``radiation.r_eff_liq_at_solve``/``r_eff_ice_at_solve``, a slot only
        this term ever writes.
        """
        term, state, diagnostics, forcing = self._cloudy(
            use_host_effective_radii=True)
        want_liq, want_ice = self._expected(state, diagnostics, forcing, term)
        clouds = diagnostics["clouds"]
        diagnostics = {**diagnostics, "clouds": clouds.copy(
            r_eff_liq=want_liq, r_eff_ice=want_ice)}
        _, out1 = term(state, diagnostics, forcing, None)  # step 0: solves

        # Step 1 is a cached step (the fixture's radiation_interval is
        # 2 x dt). The host writes a totally different, out-of-range value
        # for THIS step, exactly as it would on every step whether or not
        # radiation happens to be solving.
        clouds2 = out1["clouds"].copy(
            r_eff_liq=jnp.full_like(out1["clouds"].r_eff_liq, 1.0e4),
            r_eff_ice=jnp.full_like(out1["clouds"].r_eff_ice, 1.0e4))
        diagnostics2 = {**out1, "clouds": clouds2}
        _, out2 = term(state, diagnostics2, forcing, None)  # step 1: cached

        # Published radius on the cached step is still the FIRST solve's
        # clamped radius, not the host's fresh (garbage) one.
        np.testing.assert_array_equal(np.asarray(out2["clouds"].r_eff_liq),
                                      np.asarray(out1["clouds"].r_eff_liq))
        np.testing.assert_array_equal(np.asarray(out2["clouds"].r_eff_ice),
                                      np.asarray(out1["clouds"].r_eff_ice))

    def test_missing_host_radii_fails_loudly(self):
        """A host 'clouds' diagnostic without r_eff_liq/r_eff_ice must raise,
        not silently radiate with a zero/placeholder radius.

        ``host_effective_radii``'s own structural check (hasattr, not a
        value read) runs inside ``_compute_full``, which ``jax.lax.cond``
        traces unconditionally to build the compute-vs-cache conditional --
        so this fires on every call with the flag on, independent of
        whether that particular step would have solved or replayed a
        cached one. See ``cloud_optics_test.py
        ::TestHostEffectiveRadii.test_missing_attributes_raise_with_a_clear_message``
        for the function-level version of this same check.
        """
        from types import SimpleNamespace

        term, state, diagnostics, forcing = self._cloudy(
            use_host_effective_radii=True)
        stub_clouds = SimpleNamespace(cloud_fraction=diagnostics["clouds"].cloud_fraction)
        diagnostics = {**diagnostics, "clouds": stub_clouds}
        with pytest.raises(ValueError, match="use_host_effective_radii"):
            term(state, diagnostics, forcing, None)


class TestGreyVsRRTMGP:
    """Compare grey and RRTMGP schemes for structural agreement."""

    def test_heating_tendency_shapes_match(self):
        """Both schemes should return the same shaped arrays."""
        inputs = _make_inputs(nlev=10)
        tend_grey, _ = radiation_scheme(**_grey_inputs(inputs))
        tend_rrtm, _ = radiation_scheme_rrtmgp(**inputs)

        assert tend_grey.temperature_tendency.shape == tend_rrtm.temperature_tendency.shape
        assert tend_grey.longwave_heating.shape == tend_rrtm.longwave_heating.shape
        assert tend_grey.shortwave_heating.shape == tend_rrtm.shortwave_heating.shape

    def test_heating_rates_broadly_agree(self):
        """Total heating should agree within a generous tolerance.

        The grey scheme is a coarse parameterisation so we only check that
        the two are in the same ballpark (atol=0.1 K/s, rtol=100%).
        """
        inputs = _make_inputs(nlev=10)
        tend_grey, _ = radiation_scheme(**_grey_inputs(inputs))
        tend_rrtm, _ = radiation_scheme_rrtmgp(**inputs)

        # Both should have the same sign pattern in most levels
        assert jnp.all(jnp.isfinite(tend_grey.temperature_tendency))
        assert jnp.all(jnp.isfinite(tend_rrtm.temperature_tendency))

        # Loose absolute tolerance (K/s) — they don't need to match closely
        np.testing.assert_allclose(
            tend_grey.temperature_tendency,
            tend_rrtm.temperature_tendency,
            atol=0.1,
            rtol=1.0,
        )

    @pytest.mark.parametrize(
        "lat,lon,month",
        [
            (0.0, 0.0, 6),       # equator, summer
            (60.0, 0.0, 6),      # high-lat NH summer
            (-60.0, 0.0, 12),    # high-lat SH summer
            (0.0, 180.0, 3),     # equator, equinox
            (80.0, 0.0, 12),     # near-polar NH winter (low sun)
        ],
    )
    def test_multiple_conditions(self, lat, lon, month):
        """Both schemes should produce finite results across conditions."""
        from jcm.forcing import SolarGeometry
        from jax_solar import OrbitalTime
        inputs = _make_inputs(nlev=10)
        inputs["latitude"] = lat
        inputs["longitude"] = lon
        # Build a SolarGeometry from the parameterized date — radiation
        # schemes consume `solar` instead of `date` since the date-aware
        # forcing refactor (#285 follow-up).
        ot = OrbitalTime.from_datetime(
            jdt.Datetime.from_pydatetime(datetime(2024, month, 15, 12, 0))
        )
        inputs["solar"] = SolarGeometry(
            tyear=jnp.asarray(ot.orbital_phase / (2.0 * jnp.pi), dtype=jnp.float32),
            orbital_phase=jnp.asarray(ot.orbital_phase, dtype=jnp.float32),
            synodic_phase=jnp.asarray(ot.synodic_phase, dtype=jnp.float32),
        )

        tend_grey, _ = radiation_scheme(**_grey_inputs(inputs))
        tend_rrtm, _ = radiation_scheme_rrtmgp(**inputs)

        assert jnp.all(jnp.isfinite(tend_grey.temperature_tendency))
        assert jnp.all(jnp.isfinite(tend_rrtm.temperature_tendency))


class TestRRTMGPMcICA:
    """Behavioural tests for the per-g-point McICA partial-cloud path."""

    def test_clear_sky_limit_zero_cloud_fraction(self):
        """``cloud_fraction=0`` ⇒ McICA produces clear-sky fluxes."""
        inputs = _make_inputs(nlev=10)
        nlev = inputs["temperature"].shape[0]
        # Zero cloud fraction kills every sub-column's cloud presence.
        inputs["cloud_fraction"] = jnp.zeros((nlev,))
        inputs["compute_cre"] = True

        _, diag = radiation_scheme_rrtmgp(**inputs)

        # The McICA all-sky path collapses to clear-sky in this limit, so
        # the all-sky and clear-sky TOA fluxes must agree.
        np.testing.assert_allclose(
            float(diag.toa_sw_up), float(diag.toa_sw_up_clear),
            rtol=1e-4, atol=1e-4,
        )
        np.testing.assert_allclose(
            float(diag.toa_lw_up), float(diag.toa_lw_up_clear),
            rtol=1e-4, atol=1e-4,
        )

    def test_overcast_brackets_clear_sky(self):
        """``cloud_fraction=1`` with cloud water ⇒ all-sky differs from
        clear-sky in the expected direction (clouds reflect more SW,
        emit colder LW).
        """
        inputs = _make_inputs(nlev=10)
        nlev = inputs["temperature"].shape[0]
        inputs["cloud_fraction"] = jnp.ones((nlev,))
        # Realistic in-cloud LWP: ~ 5 g/kg liquid mass over a few layers.
        cloud_water = jnp.zeros((nlev,)).at[3:6].set(5e-4)
        inputs["cloud_water"] = cloud_water
        inputs["compute_cre"] = True

        _, diag = radiation_scheme_rrtmgp(**inputs)

        # Cloudy column reflects more SW → all-sky toa_sw_up > clear-sky.
        assert float(diag.toa_sw_up) > float(diag.toa_sw_up_clear) + 1e-3
        # Cloudy column emits less OLR → all-sky toa_lw_up < clear-sky.
        assert float(diag.toa_lw_up) < float(diag.toa_lw_up_clear) - 1e-3

    def test_compute_cre_false_zeros_clear_sky_fields(self):
        """Disabling ``compute_cre`` skips the clear-sky transport; CRE
        diagnostics stay at their zero default.
        """
        inputs = _make_inputs(nlev=10)
        inputs["compute_cre"] = False

        _, diag = radiation_scheme_rrtmgp(**inputs)

        assert float(diag.toa_sw_up_clear) == 0.0
        assert float(diag.toa_lw_up_clear) == 0.0
        # The all-sky McICA result is still computed and finite.
        assert jnp.isfinite(diag.toa_sw_up)
        assert jnp.isfinite(diag.toa_lw_up)

    def test_seed_reproducibility(self):
        """Same ``base_seed`` and column index ⇒ identical fluxes
        (bit-exact, deterministic McICA seeding).
        """
        inputs_a = _make_inputs(nlev=10)
        inputs_a["base_seed"] = 17
        inputs_a["column_index"] = jnp.int32(3)

        inputs_b = _make_inputs(nlev=10)
        inputs_b["base_seed"] = 17
        inputs_b["column_index"] = jnp.int32(3)

        _, diag_a = radiation_scheme_rrtmgp(**inputs_a)
        _, diag_b = radiation_scheme_rrtmgp(**inputs_b)

        np.testing.assert_array_equal(
            np.array(diag_a.toa_sw_up), np.array(diag_b.toa_sw_up),
        )
        np.testing.assert_array_equal(
            np.array(diag_a.toa_lw_up), np.array(diag_b.toa_lw_up),
        )

    def test_different_seeds_diverge_for_partial_cloud(self):
        """Different McICA seeds give different stochastic realisations
        in a partly-cloudy column, but the magnitudes stay sensible.
        """
        inputs_a = _make_inputs(nlev=10)
        nlev = inputs_a["temperature"].shape[0]
        inputs_a["cloud_fraction"] = jnp.full((nlev,), 0.5)
        inputs_a["cloud_water"] = jnp.zeros((nlev,)).at[3:6].set(5e-4)
        inputs_a["base_seed"] = 1
        inputs_a["column_index"] = jnp.int32(0)

        inputs_b = {**inputs_a, "base_seed": 999}

        _, diag_a = radiation_scheme_rrtmgp(**inputs_a)
        _, diag_b = radiation_scheme_rrtmgp(**inputs_b)

        # Stochastic noise should be visible at this resolution.
        toa_diff = float(jnp.abs(diag_a.toa_sw_up - diag_b.toa_sw_up))
        assert toa_diff > 0.0
        # But within the band of the all-sky vs. clear-sky difference —
        # the noise floor should be much smaller than the cloud signal.
        all_minus_clear = float(jnp.abs(diag_a.toa_sw_up - diag_a.toa_sw_up_clear))
        assert toa_diff < max(all_minus_clear * 2, 50.0)


class TestRRTMGPClearSkyProfiles:
    """Clear-sky flux PROFILES from the ``compute_cre`` solve.

    These are the clear-sky training labels for the radiation NN
    emulator, which predicts up/down fluxes at every interface for both
    skies — so the profiles must share the all-sky g-point summation and
    TOA-first ordering, not just be internally plausible.
    """

    _CLEAR_FIELDS = ("sw_flux_up_clear", "sw_flux_down_clear",
                     "lw_flux_up_clear", "lw_flux_down_clear")

    def _cloudy_inputs(self, nlev=10):
        """Build an overcast column with real condensate, clear-sky solve on."""
        inputs = _make_inputs(nlev=nlev)
        inputs["cloud_fraction"] = jnp.ones((nlev,))
        inputs["cloud_water"] = jnp.zeros((nlev,)).at[3:6].set(5e-4)
        inputs["compute_cre"] = True
        return inputs

    def test_profiles_have_interface_shape_and_are_finite(self):
        nlev = 10
        _, diag = radiation_scheme_rrtmgp(**self._cloudy_inputs(nlev))

        for name in self._CLEAR_FIELDS:
            profile = np.asarray(getattr(diag, name))
            assert profile.shape == (nlev + 1,), name
            assert np.all(np.isfinite(profile)), name
        # Anti-vacuity: the clear-sky fluxes really were solved, so the profiles are
        # not just the zero default passing the finiteness check.
        assert np.asarray(diag.lw_flux_up_clear).max() > 1.0
        assert np.asarray(diag.sw_flux_down_clear).max() > 1.0

    def test_clouds_can_only_dim_the_surface_shortwave(self):
        """Removing cloud can never reduce SW reaching the surface."""
        _, diag = radiation_scheme_rrtmgp(**self._cloudy_inputs())

        surface_all = float(diag.sw_flux_down[-1])
        surface_clear = float(diag.sw_flux_down_clear[-1])
        # Sunlit column, or the inequality below is 0 >= 0.
        assert surface_all > 1.0
        assert surface_clear >= surface_all - 1e-3
        # The overcast column must actually attenuate, otherwise the
        # inequality would hold for a scheme that ignored the cloud.
        assert surface_clear > surface_all + 1.0

    def test_toa_scalars_match_the_profile_endpoints(self):
        """Pins the ordering/flip: both come from the same solve.

        ``toa_*_up_clear`` is read straight off the library's TOA scalar
        while the profile is the g-point-summed, flipped array, so index 0
        agreeing exactly is what proves the profile is TOA-first and
        summed the same way as the all-sky path.
        """
        _, diag = radiation_scheme_rrtmgp(**self._cloudy_inputs())

        np.testing.assert_allclose(
            float(diag.sw_flux_up_clear[0]), float(diag.toa_sw_up_clear),
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            float(diag.lw_flux_up_clear[0]), float(diag.toa_lw_up_clear),
            rtol=1e-6,
        )
        # Same convention on the all-sky side, so the two skies are
        # differenced level-by-level without a hidden flip between them.
        np.testing.assert_allclose(
            float(diag.sw_flux_up[0]), float(diag.toa_sw_up), rtol=1e-6,
        )
        np.testing.assert_allclose(
            float(diag.sw_flux_down[-1]), float(diag.surface_sw_down),
            rtol=1e-6,
        )

    def test_clear_sky_is_the_cloud_free_all_sky_solve(self):
        """The clear-sky fluxes of a cloudy column are its cloud-free twin's.

        The library takes the clear sky from the all-sky solve's own g-point
        loop (sharing the gas optics); the independent check is the all-sky
        solve of the same column with the cloud removed from the inputs.
        """
        cloudy = self._cloudy_inputs()
        _, diag = radiation_scheme_rrtmgp(**cloudy)
        cloud_free = dict(cloudy)
        cloud_free["cloud_fraction"] = jnp.zeros_like(cloudy["cloud_fraction"])
        cloud_free["compute_cre"] = False
        _, twin = radiation_scheme_rrtmgp(**cloud_free)

        for clear, all_sky in (("sw_flux_up_clear", "sw_flux_up"),
                               ("sw_flux_down_clear", "sw_flux_down"),
                               ("lw_flux_up_clear", "lw_flux_up"),
                               ("lw_flux_down_clear", "lw_flux_down")):
            np.testing.assert_allclose(
                np.asarray(getattr(diag, clear)),
                np.asarray(getattr(twin, all_sky)),
                rtol=1e-5, atol=1e-3, err_msg=clear,
            )
        # The cloud is not a no-op, or the comparison above is vacuous.
        assert float(jnp.max(jnp.abs(diag.sw_flux_up - diag.sw_flux_up_clear))) > 1.0

    def test_compute_cre_false_leaves_profiles_zero(self):
        nlev = 10
        inputs = self._cloudy_inputs(nlev)
        inputs["compute_cre"] = False

        _, diag = radiation_scheme_rrtmgp(**inputs)

        for name in self._CLEAR_FIELDS:
            profile = np.asarray(getattr(diag, name))
            assert profile.shape == (nlev + 1,), name
            assert np.all(profile == 0.0), name


class TestRRTMGPThinCloudInflation:
    """A thin but resolved cloud carrying large grid-mean condensate must not
    NaN the radiation (the in-cloud-water inflation / cloud-optical-depth
    runaway that crashed RRTMGP+1M). Guarded by the in-cloud condensate cap
    (``_MAX_IN_CLOUD_CONDENSATE``).
    """

    def test_finite_for_thin_cloud_high_condensate(self):
        inputs = _make_inputs(nlev=10)
        nlev = inputs["temperature"].shape[0]
        # cf ~ 0.02 (resolved, not clear) with large grid-mean condensate so
        # the in-cloud value (grid_mean / cf) is ~0.25-0.5 kg/kg.
        inputs["cloud_fraction"] = jnp.zeros((nlev,)).at[3:6].set(0.02)
        inputs["cloud_water"] = jnp.zeros((nlev,)).at[3:6].set(5e-3)
        inputs["cloud_ice"] = jnp.zeros((nlev,)).at[4:7].set(8e-3)
        inputs["compute_cre"] = True

        tend, diag = radiation_scheme_rrtmgp(**inputs)
        assert jnp.all(jnp.isfinite(tend.temperature_tendency))
        assert jnp.isfinite(diag.toa_sw_up)
        assert jnp.isfinite(diag.toa_lw_up)
        # The thin cloud is still radiatively active (not silently dropped).
        assert float(diag.toa_sw_up) > float(diag.toa_sw_up_clear) - 1e-3


class TestRRTMGPCloudInputsToTheLibrary:
    """What the library is handed for a cloud, and that its derivative is finite.

    The library divides by the optical depth, so a cloud whose optical depth is a
    nonzero float32 far below ``1e-19`` has a derivative that overflows, and its
    halo cells are discarded but computed: a cloudy halo repeating a cloudy
    surface layer makes the derivative non-finite although the fluxes are
    unchanged (found with ``crs = 0.9``, which puts cloud in the lowest layer).
    """

    def test_halo_cells_of_the_cloud_paths_are_cloud_free(self):
        from jcm.physics.radiation.rrtmgp import _to_4d_per_gpoint

        paths = jnp.arange(1.0, 7.0).reshape(2, 3)
        padded = _to_4d_per_gpoint(paths, 3, 1)
        assert padded.shape == (2, 1, 1, 5)
        np.testing.assert_array_equal(padded[:, 0, 0, 0], 0.0)
        np.testing.assert_array_equal(padded[:, 0, 0, -1], 0.0)
        np.testing.assert_array_equal(padded[:, 0, 0, 1:-1], paths)

    def test_negligible_paths_are_zeroed_and_real_ones_kept(self):
        from jcm.physics.radiation.mcica import (
            NEGLIGIBLE_CLOUD_PATH_KG_M2,
            resolvable_path,
        )

        floor = NEGLIGIBLE_CLOUD_PATH_KG_M2
        paths = jnp.array([0.0, 1e-30, floor, 2 * floor, 1e-6, 0.3])
        np.testing.assert_allclose(
            resolvable_path(paths), [0.0, 0.0, 0.0, 2 * floor, 1e-6, 0.3],
            rtol=1e-6, atol=0.0)
        grad = jax.grad(lambda p: resolvable_path(p).sum())(paths)
        np.testing.assert_array_equal(grad, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])

    @staticmethod
    def _derivatives(inputs):
        keys = ("temperature", "specific_humidity", "cloud_water", "cloud_ice")

        def f(*values):
            tend, diag = radiation_scheme_rrtmgp(**{**inputs, **dict(zip(keys, values))})
            return tend.temperature_tendency, diag.toa_sw_up, diag.toa_lw_up

        primals = tuple(inputs[k] for k in keys)
        out, forward = jax.jvp(f, primals, tuple(jnp.ones_like(p) for p in primals))
        _, vjp = jax.vjp(f, *primals)
        reverse = vjp(jax.tree.map(jnp.ones_like, out))
        return jax.tree.leaves(forward) + jax.tree.leaves(reverse)

    def _column(self, **cloud):
        inputs = _make_inputs(nlev=10)
        nlev = inputs["temperature"].shape[0]
        fields = {k: jnp.zeros((nlev,)) for k in ("cloud_fraction", "cloud_water", "cloud_ice")}
        for name, (level, value) in cloud.items():
            fields[name] = fields[name].at[level].set(value)
        atm = dict(temperature=inputs["temperature"],
                   pressure_levels=inputs["pressure_levels"], **fields)
        return {**inputs, **fields, **_column_radii(atm, inputs["air_density"])}

    @pytest.mark.slow
    def test_cloud_in_the_lowest_layer_has_a_finite_derivative(self):
        inputs = self._column(cloud_fraction=(-1, 0.3), cloud_water=(-1, 2.4e-4))
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in self._derivatives(inputs))

    @pytest.mark.slow
    def test_a_small_inhomogeneity_factor_cannot_scale_a_path_back_into_the_band(self):
        """The floor applies to the path the library receives, factor included.

        An in-cloud ice path of 1.1e-11 kg/m² clears the floor, but scaled by an
        inhomogeneity factor of 1e-3 it is 1.1e-14 kg/m², in the band whose
        derivative overflows.
        """
        inputs = self._column(cloud_fraction=(3, 0.5))
        mass = inputs["air_density"][3] * inputs["layer_thickness"][3]
        grid_mean_ice = 0.5 * 1.1e-11 / mass
        inputs["cloud_ice"] = inputs["cloud_ice"].at[3].set(grid_mean_ice)
        inputs["parameters"] = RadiationParameters.default(
            cloud_inhomogeneity_ice=1.0e-3)
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in self._derivatives(inputs))

    @pytest.mark.slow
    @pytest.mark.parametrize("ice", [1e-20, 1e-18])
    def test_negligible_condensate_has_a_finite_derivative(self, ice):
        inputs = self._column(cloud_fraction=(3, 0.0333), cloud_ice=(3, ice))
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in self._derivatives(inputs))


class TestRRTMGPRadiationQuickWins:
    """Regression pins for the radiation-glue fixes (fix-plan PR 3).

    Each test fails on the pre-fix code:
      - TOA insolation was ∝ µ0² (radiation_flux, already ×µ0, passed as
        the normal-incidence ``irrad`` which the library multiplies by µ0
        again) — pinned by ``test_toa_insolation_is_single_cosine`` at a
        µ0 ≈ 0.5 point where the bug halves the insolation.
      - The pressure halo was edge-filled, halving the boundary layers'
        centered-difference Δp (2× heating) — pinned on the halo helper.
      - The hardcoded ``sfc_alb=0.07`` / ``sfc_emis=0.98`` ignored the
        surface scheme — pinned by asserting the per-column values shape
        the SW/LW fluxes.
      - Condensate rode into gas optics as vapour via ``q_t`` while
        ``q_c`` was zeroed — pinned by comparing the clear-sky (CRE)
        fluxes of a cloudy and a cloud-free column.
    """

    @staticmethod
    def _cloud_free(inputs):
        nlev = inputs["temperature"].shape[0]
        inputs["cloud_water"] = jnp.zeros((nlev,))
        inputs["cloud_ice"] = jnp.zeros((nlev,))
        inputs["cloud_fraction"] = jnp.zeros((nlev,))
        return inputs

    def test_toa_insolation_is_single_cosine(self):
        from jax_solar import direct_solar_irradiance
        inputs = self._cloud_free(_make_inputs(nlev=10))
        # June solstice, local noon at lon 0: subsolar latitude +23.4°, so
        # -36.6° puts the sun 60° from zenith → µ0 ≈ 0.5, where the old
        # µ0² insolation is HALF the correct value.
        inputs["latitude"] = -36.6
        _, diag = radiation_scheme_rrtmgp(**inputs)

        mu0 = float(jnp.reshape(diag.cos_zenith, (-1,))[0])
        assert 0.3 < mu0 < 0.7, f"geometry sanity: mu0={mu0}"
        irrad = float(direct_solar_irradiance(
            inputs["solar"].orbital_phase,
            inputs["parameters"].solar_constant,
        ))
        expected = irrad * mu0
        actual = float(diag.toa_sw_down)
        assert abs(actual - expected) / expected < 0.02, (
            f"TOA SW down {actual:.1f} vs irrad*mu0 {expected:.1f} "
            f"(the mu0^2 bug gives ~{expected * mu0:.1f})"
        )

    def test_pressure_halo_encodes_true_boundary_thickness(self):
        from jcm.physics.echam.echam_levels import get_echam_levels
        from jcm.physics.radiation.rrtmgp import _to_3d_pressure_halo

        # The production hybrid L47 grid — the case that broke both naive
        # halo constructions: edge fill halves a uniform-grid boundary Δp,
        # and linear extrapolation (2p[0]−p[1]) is +75 % at the surface and
        # NEGATIVE at the log-spaced top.
        vertical = get_echam_levels(47)
        ph = jnp.asarray(vertical.a_boundaries) + jnp.asarray(
            vertical.b_boundaries
        ) * 101325.0
        pf = 0.5 * (ph[:-1] + ph[1:])
        # Surface-first, as prepare_rrtmgp_data hands it to the halo helper.
        pf_sf, ph_sf = pf[::-1], ph[::-1]
        dp_bottom = ph_sf[0] - ph_sf[1]
        dp_top = ph_sf[-2] - ph_sf[-1]

        out = _to_3d_pressure_halo(pf_sf, dp_bottom, dp_top, 47, 1)[0, 0]
        # The library's centered difference 0.5*(p[k-1]-p[k+1]) must
        # reproduce the model's TRUE half-level layer thickness at both
        # boundaries (surface ≈ 780 Pa, top ≈ 1.99 Pa on this grid).
        assert float(0.5 * (out[0] - out[2])) == pytest.approx(
            float(dp_bottom), rel=1e-5
        )
        assert float(0.5 * (out[-3] - out[-1])) == pytest.approx(
            float(dp_top), rel=1e-5
        )
        # And the top halo stays strictly positive (log-pressure safety).
        assert float(out[-1]) > 0.0

    def test_surface_albedo_reaches_sw_solver(self):
        dark = self._cloud_free(_make_inputs(nlev=10))
        bright = self._cloud_free(_make_inputs(nlev=10))
        bright["surface_albedo_vis"] = jnp.array(0.7)
        bright["surface_albedo_nir"] = jnp.array(0.7)

        _, diag_dark = radiation_scheme_rrtmgp(**dark)
        _, diag_bright = radiation_scheme_rrtmgp(**bright)

        # Reflected SW at the surface matches the prescribed albedo (vis ==
        # nir here, so the broadband blend is exact).
        ratio = float(diag_bright.surface_sw_up) / float(
            diag_bright.surface_sw_down
        )
        assert ratio == pytest.approx(0.7, abs=0.02)
        # And the extra reflection reaches the TOA budget (ice-albedo
        # feedback pathway). Hardcoded 0.07 gave identical fluxes for both.
        assert float(diag_bright.toa_sw_up) > 2.0 * float(diag_dark.toa_sw_up)

    def test_surface_emissivity_reaches_lw_solver(self):
        grey_sfc = self._cloud_free(_make_inputs(nlev=10))
        black_sfc = self._cloud_free(_make_inputs(nlev=10))
        grey_sfc["surface_emissivity"] = jnp.array(0.5)
        black_sfc["surface_emissivity"] = jnp.array(1.0)

        _, diag_grey = radiation_scheme_rrtmgp(**grey_sfc)
        _, diag_black = radiation_scheme_rrtmgp(**black_sfc)

        # Upwelling surface LW = eps*B(T_s) + (1-eps)*LW_down. Pin the full
        # linear relation for both emissivities (the hardcoded-0.98 code
        # gave the same upwelling flux regardless of the passed value; the
        # margin between the two runs is only ~22 W/m² because this humid
        # 300 K atmosphere has LW_down close to sigma*T^4).
        sigma_t4 = 5.670374e-8 * 300.0**4
        for eps_val, diag in ((0.5, diag_grey), (1.0, diag_black)):
            expected = (
                eps_val * sigma_t4
                + (1.0 - eps_val) * float(diag.surface_lw_down)
            )
            assert float(diag.surface_lw_up) == pytest.approx(
                expected, rel=0.01
            ), f"eps={eps_val}"
        assert float(diag_black.surface_lw_up) > float(
            diag_grey.surface_lw_up
        )

    def test_clear_sky_cre_sees_vapor_only(self):
        cloudy = _make_inputs(nlev=10)
        nlev = cloudy["temperature"].shape[0]
        cloudy["cloud_water"] = jnp.zeros((nlev,)).at[3:6].set(2e-3)
        cloudy["cloud_ice"] = jnp.zeros((nlev,)).at[2:4].set(5e-4)
        cloudy["cloud_fraction"] = jnp.zeros((nlev,)).at[2:6].set(0.5)
        cloudy["compute_cre"] = True

        clear = self._cloud_free(_make_inputs(nlev=10))
        clear["compute_cre"] = True

        _, diag_cloudy = radiation_scheme_rrtmgp(**cloudy)
        _, diag_clear = radiation_scheme_rrtmgp(**clear)

        # The clear-sky (CRE) branch must see the SAME atmosphere for both
        # columns: vapour only. Before the q_t fix the cloudy column's
        # condensate was counted as extra water vapour in gas optics, so
        # its "clear-sky" OLR was biased low relative to the truly clear
        # column.
        assert float(diag_cloudy.toa_lw_up_clear) == pytest.approx(
            float(diag_clear.toa_lw_up_clear), rel=1e-4
        )
        assert float(diag_cloudy.toa_sw_up_clear) == pytest.approx(
            float(diag_clear.toa_sw_up_clear), rel=1e-4
        )


class TestRRTMGPVerticalOrientation:
    """Per-level inputs must reach the solver in the library's frame.

    jcm physics columns are TOA-first while the jax-rrtmgp library is
    surface-first; temperature/pressure/clouds flip in
    ``prepare_rrtmgp_data`` but the per-band aerosol and the gas-VMR
    profiles previously skipped the flip. The signature failure was
    surface-concentrated aerosol tau acting at the model top: spurious
    top-level LW cooling from JAM's dust/BC LW bands grew a two-grid
    oscillation at 1 Pa that NaN'd coupled JAM runs by day ~10, and
    MACv2-SP's SW tau heated the top of every RRTMGP run. These tests
    pin locality (aerosol acts at the levels that carry it) and the
    ozone profile's orientation.
    """

    def _lw_heating(self, inputs):
        _, diag = radiation_scheme_rrtmgp(**inputs)
        return np.asarray(diag.lw_heating_rate)

    def test_low_level_lw_aerosol_acts_low_not_at_top(self):
        from jcm.physics.aerosol.aerosol_types import AerosolData

        nlev = 20
        inputs = _make_inputs(nlev=nlev)
        inputs["compute_cre"] = False

        clean = AerosolData.zeros((), nlev, n_bnd_sw=14, n_bnd_lw=16)
        # Dust-like LW aerosol confined to the three SURFACE layers
        # (TOA-first indices -3:). With the historical orientation bug
        # these landed at the library top and cooled the TOA layer ~100x.
        tau = jnp.zeros((16, nlev)).at[:, -3:].set(0.05)
        ssa = jnp.zeros((16, nlev)).at[:, -3:].set(0.5)
        asy = jnp.zeros((16, nlev)).at[:, -3:].set(0.3)
        dusty = clean.copy(
            aod_lw_per_band=tau, ssa_lw_per_band=ssa, asy_lw_per_band=asy,
        )

        base = self._lw_heating({**inputs, "aerosol_data": clean})
        pert = self._lw_heating({**inputs, "aerosol_data": dusty})
        diff = pert - base

        top_change = abs(diff[0])
        low_change = np.abs(diff[-3:]).max()
        # The aerosol must act where it is: significant response in the
        # loaded surface layers, and the TOA layer essentially untouched
        # (it holds no aerosol and only sees the tiny OLR perturbation).
        assert low_change > 1e-7, f"no low-level LW response ({low_change})"
        assert top_change < 0.1 * low_change, (
            f"top-layer LW heating changed by {top_change} vs low-level "
            f"{low_change} — surface aerosol is acting at the model top "
            "(vertical orientation regression)"
        )

    def test_ozone_profile_orientation_reaches_gas_optics(self):
        nlev = 20
        inputs = _make_inputs(nlev=nlev)
        inputs["compute_cre"] = False

        pf = np.asarray(inputs["pressure_levels"])
        # Stratospheric ozone: 8 ppm bump centred at 20 hPa (upper part
        # of this TOA-first column), near-zero in the troposphere.
        o3 = jnp.asarray(8.0e-6 * np.exp(
            -((np.log(pf) - np.log(2000.0)) / 1.0) ** 2
        ))

        _, d_correct = radiation_scheme_rrtmgp(**{**inputs, "ozone_vmr": o3})
        _, d_flipped = radiation_scheme_rrtmgp(
            **{**inputs, "ozone_vmr": o3[::-1]}
        )
        sw_c = np.asarray(d_correct.sw_heating_rate)
        sw_f = np.asarray(d_flipped.sw_heating_rate)
        assert sw_c.max() > 1e-7, "daytime column expected (noon equator)"
        # Orientation must matter at all (guards against the profile being
        # silently discarded)...
        assert np.abs(sw_c - sw_f).max() > 1e-7
        # ...and the physically-oriented profile must put the ozone SW
        # heating in the upper half of the column (TOA-first indices).
        upper = sw_c[: nlev // 2].max()
        lower = sw_c[nlev // 2:].max()
        assert upper > lower, (
            f"SW heating peak below mid-column (upper {upper}, lower "
            f"{lower}) — ozone profile entering gas optics upside down"
        )


class TestRRTMGPColdLayerEmission:
    """A layer's LW cooling must weaken as the layer cools.

    Emission falls with temperature, so an optically thin layer that is
    colder emits less and cools less. RRTMGP's gas-optics and Planck tables
    span 160-355 K, and radiative cooling can take a thin model-top layer to
    that edge. Below it jax-rrtmgp extends the absorption coefficients and
    the Planck source linearly along the first table interval, floored at
    zero, as RRTMGP's kernels and the RRTMG that ECHAM6 runs do
    (``mo_gas_optics_rrtmgp_kernels.F90``;
    ``mo_lrtm_driver.f90::planckFunction``, ``mo_rrtm_coeffs.f90``). The
    response therefore keeps its physical sign across the edge, which is
    what holds the layer there instead of letting it run away.
    """

    def _top_lw_heating(self, top_temperature):
        nlev = 20
        inputs = _make_inputs(nlev=nlev)
        inputs["compute_cre"] = False
        # The model-top layer is the one at the lowest pressure; select it
        # by pressure rather than by an assumed index.
        k_top = int(np.argmin(np.asarray(inputs["pressure_levels"])))
        inputs["temperature"] = inputs["temperature"].at[k_top].set(
            top_temperature)
        _, diag = radiation_scheme_rrtmgp(**inputs)
        return float(np.asarray(diag.lw_heating_rate)[k_top])

    def test_in_table_cooling_weakens_as_the_layer_cools(self):
        # Inside the table the response has the physical sign.
        assert self._top_lw_heating(170.0) > self._top_lw_heating(190.0)

    def test_below_table_cooling_weakens_as_the_layer_cools(self):
        # A 150 K layer must cool less than a 160 K one.
        assert self._top_lw_heating(150.0) > self._top_lw_heating(160.0)


class TestRRTMGPAerosolFree(_RRTMGPTermFixture):
    """The aerosol-free companion solve every Nth radiation step (#583).

    The companion is always PAIRED with the all-sky solve at the same step,
    so the two fluxes describe the same atmospheric state and ERFari is
    unbiased by construction; only its refresh rate drops with N.
    """

    # The clear-sky pair adds transports to every g-point of the one call,
    # so it is opt-in per test (``self._term(compute_cre=True, ...)``) rather
    # than on class-wide — only the tests asserting on all four *noa slots
    # need it, and enabling it for the whole class once doubled the fast
    # gate, when it was a second call (jax-gcm#649).
    COMPUTE_CRE = False

    def _term(self, **kw):
        from jcm.physics.radiation.rrtmgp import RRTMGPRadiation
        base, state, diagnostics, forcing = self._term_and_inputs()
        compute_cre = kw.pop("compute_cre", self.COMPUTE_CRE)
        t = RRTMGPRadiation(params=base.params.get_value(),
                            compute_cre=compute_cre, **kw)
        t._lats, t._lons = base._lats, base._lons
        diagnostics, state = self._seed_aerosol_and_cloud(diagnostics, state)
        return t, state, diagnostics, forcing

    # Two full terms and two solves on the sunlit fixture; slow for
    # the same memory reason as the others (jax-gcm#649).
    @pytest.mark.slow
    def test_n4_matches_n1_on_a_companion_step(self):
        """On a step that runs the companion, N=4 IS N=1.

        Radiation call 0 is a companion step for any N, so the two must
        agree bit-for-bit there: both run the program with the twins. A
        difference would mean subsampling perturbs the solve itself rather
        than only holding the effect between companions.
        """
        tn, s, d, f = self._term(aerosol_free_interval=4)
        te, _, _, _ = self._term(aerosol_free_interval=1)
        _, dn = tn(s, d, f, None)
        _, de = te(s, d, f, None)
        for name in ("toa_sw_up_noa", "toa_lw_up_noa"):
            np.testing.assert_array_equal(
                np.asarray(getattr(dn["radiation"], name)),
                np.asarray(getattr(de["radiation"], name)),
                err_msg=f"N=4 differs from N=1 at call 0 in {name}",
            )

    def test_unset_emits_no_aerosol_free_fluxes(self):
        """An unset interval must leave the *noa slots at zero.

        This is what makes ``None`` a safe default: a run that never asked
        for ERFari cannot quietly publish a plausible-looking one.
        """
        t, s, d, f = self._term()
        # Seed the incoming carry with a sentinel: asserting 0.0 against a
        # slot that is ALREADY 0.0 cannot tell an explicit zero from a term
        # that simply passed the carry through.
        rad = d["radiation"]
        d = d | {"radiation": rad.copy(
            toa_sw_up_noa=jnp.full((self.NCOLS,), 999.0),
            toa_lw_up_noa=jnp.full((self.NCOLS,), 999.0),
        )}
        _, out = t(s, d, f, None)
        for name in ("toa_sw_up_noa", "toa_lw_up_noa"):
            np.testing.assert_array_equal(
                np.asarray(getattr(out["radiation"], name)), 0.0,
                err_msg=f"aerosol_free_interval=None did not zero {name}")

    # Drives several full RRTMGP solves on the sunlit, cloudy
    # fixture. Marked slow so the fast gate does not run it at
    # -n 12: the aerosol-free tests became heavy enough with a live
    # shortwave to lose xdist workers to memory pressure, and the
    # PR job runs slow tests at -n 4 where they fit.
    @pytest.mark.slow
    def test_skipped_steps_hold_the_effect_not_the_raw_flux(self):
        """Between companions, rsutnoa must track the FRESH all-sky flux.

        Holding the raw aerosol-free flux instead would leave rsut and
        rsutnoa averaging over different step sets — the sampling mismatch
        this mode exists to avoid. So on a skipped step the aerosol effect
        must be preserved from the last companion, even though the all-sky
        flux itself has moved.

        The effect is held as a FRACTION of the all-sky flux: an absolute
        hold works in the LW but fails in the SW, where the effect tracks
        the solar cycle and holding it into darkness subtracts a daytime
        effect from a zero flux (measured -0.077 W/m2 over a year).
        """
        term, state, diagnostics, forcing = self._term(aerosol_free_interval=2)
        # radiation_interval is 2*dt in this harness, so every call to the
        # term with an even step counter is a radiation step.
        _, d0 = term(state, diagnostics, forcing, None)        # companion runs
        r0 = d0["radiation"]
        effect0 = np.asarray(r0.toa_lw_up) - np.asarray(r0.toa_lw_up_noa)
        assert np.any(effect0 != 0), "aerosol had no LW effect to hold"

        _, d1 = term(state, d0, forcing, None)                 # cached substep
        # Perturb so the fresh all-sky flux genuinely moves on the next
        # radiation step, which is a SKIP step for the companion.
        warmer = state.copy(temperature=state.temperature + 4.0)
        _, d2 = term(warmer, d1, forcing, None)
        r2 = d2["radiation"]
        # Fractional, so compare the ratio rather than the absolute effect.
        frac0 = effect0 / np.asarray(r0.toa_lw_up)
        frac2 = (np.asarray(r2.toa_lw_up) - np.asarray(r2.toa_lw_up_noa)) \
            / np.asarray(r2.toa_lw_up)
        # The fraction is ~-0.0067 of a ~250 W/m2 flux and is recovered from
        # a float32 reconstruction, F2 - F2*(1 - f): one ulp of that flux
        # (~1.5e-5 W/m2) moves the recovered fraction by ulp(F)/F ~ 6e-8,
        # which is rtol 1e-5 of the fraction itself. The tolerance therefore
        # has to admit several ulps of the flux path, whose rounding order
        # belongs to jax-rrtmgp and changed between 0.3.0 and 0.4.0 (#849);
        # 1e-4 admits ~15 ulps and still fails a hold that drifts with the
        # 4 K perturbation (a fraction moving with the flux changes by O(1e-2)).
        np.testing.assert_allclose(
            frac2, frac0, rtol=1e-4, atol=1e-9,
            err_msg="the held aerosol fraction changed on a skipped step",
        )

    # Drives several full RRTMGP solves on the sunlit, cloudy
    # fixture. Marked slow so the fast gate does not run it at
    # -n 12: the aerosol-free tests became heavy enough with a live
    # shortwave to lose xdist workers to memory pressure, and the
    # PR job runs slow tests at -n 4 where they fit.
    @pytest.mark.slow
    def test_dark_columns_reconstruct_to_zero_not_a_stale_daytime_effect(self):
        """A zero all-sky SW flux must give a zero aerosol-free SW flux.

        With an absolute hold, night-side columns subtract a stale daytime
        effect from zero and invent a reflected flux out of darkness. The
        fractional hold is scale-free, so darkness reconstructs to darkness.

        This test used to be VACUOUS: the fixture was dark in every column,
        so both sides were 0 == 0 and it survived the very absolute-hold
        bug it was written to catch. It now runs against a fixture with one
        sunlit and one dark column (jax-gcm#649), and the sunlit column is
        asserted to carry a real effect so the dark assertion cannot pass
        by the whole field being zero.
        """
        term, state, diagnostics, forcing = self._term(
            aerosol_free_interval=2)
        _, d0 = term(state, diagnostics, forcing, None)
        _, d1 = term(state, d0, forcing, None)
        _, d2 = term(state, d1, forcing, None)      # skipped companion
        rad = d2["radiation"]
        self.assert_sunlit_and_dark(rad)
        sw = np.asarray(rad.toa_sw_up)
        sw_noa = np.asarray(rad.toa_sw_up_noa)

        dark = sw == 0.0
        lit = ~dark
        assert dark.any(), "harness has no dark column to test"
        # Anti-vacuity: without a live effect on the lit column, the dark
        # assertion below is satisfied by the field being uniformly zero.
        assert lit.any() and np.any(np.abs(sw[lit] - sw_noa[lit]) > 1e-3), (
            "no aerosol effect on the sunlit column — the dark-column "
            "assertion would pass vacuously")
        np.testing.assert_allclose(
            sw_noa[dark], 0.0, atol=1e-10,
            err_msg="dark column reconstructed a non-zero aerosol-free SW flux",
        )

    # Drives several full RRTMGP solves on the sunlit, cloudy
    # fixture. Marked slow so the fast gate does not run it at
    # -n 12: the aerosol-free tests became heavy enough with a live
    # shortwave to lose xdist workers to memory pressure, and the
    # PR job runs slow tests at -n 4 where they fit.
    @pytest.mark.slow
    def test_sunset_between_companions_reconstructs_to_zero(self):
        """The case the fractional hold actually exists for.

        A column LIT at the companion step stores a real, non-zero effect
        fraction; if it is DARK at the following skip step, an absolute
        hold subtracts that stale daytime effect from a zero flux and
        invents a reflected flux out of darkness. That is the bug which
        cost a year-long run.

        The plain dark-column test cannot see this: a column dark at the
        companion step never stores a non-zero fraction in the first place
        (``update_effect_fraction`` retains the previous value below the
        flux threshold), so absolute and fractional holds agree there. Only
        a lit->dark transition discriminates them, which needs the solar
        geometry to advance between calls.
        """
        from jcm.forcing import ForcingData

        term, state, diagnostics, forcing = self._term(
            aerosol_free_interval=2)
        ncols = self.NCOLS
        # Call 0 (companion) at local noon: column 0 is lit, so it stores a
        # genuine effect fraction.
        _, d0 = term(state, diagnostics, forcing, None)
        rad0 = d0["radiation"]
        assert float(np.asarray(rad0.toa_sw_up)[0]) > 1.0, (
            "column 0 was not lit at the companion step")
        assert abs(float(np.asarray(rad0.noa_frac_toa_sw_up)[0])) > 1e-6, (
            "companion stored no shortwave effect fraction to carry")

        # Radiation recomputes every 2nd call here, so call 1 is a cached
        # pass-through; call 2 is the next COMPUTE step and, at
        # aerosol_free_interval=2, the one that SKIPS the companion.
        _, d1 = term(state, d0, forcing, None)
        # Twelve hours on, column 0 is in night and must reconstruct to
        # exactly zero using the fraction stored while it was lit.
        night = ForcingData.zeros((ncols,), solar=_solstice_solar(0))
        _, d2 = term(state, d1, night, None)
        sw = np.asarray(d2["radiation"].toa_sw_up)
        sw_noa = np.asarray(d2["radiation"].toa_sw_up_noa)
        assert sw[0] == 0.0, f"column 0 should be dark after sunset, got {sw[0]}"
        np.testing.assert_allclose(
            sw_noa[0], 0.0, atol=1e-10,
            err_msg="a stale daytime effect was applied across sunset — "
                    "aerosol-free SW reconstructed out of darkness")

    # Drives several full RRTMGP solves on the sunlit, cloudy
    # fixture. Marked slow so the fast gate does not run it at
    # -n 12: the aerosol-free tests became heavy enough with a live
    # shortwave to lose xdist workers to memory pressure, and the
    # PR job runs slow tests at -n 4 where they fit.
    @pytest.mark.slow
    def test_held_step_applies_each_keys_own_fraction(self):
        """On a SKIPPED companion, key i must use fraction i.

        The other integration tests all land on a companion step, where the
        stored fraction is not read at all — so a crossing between keys is
        invisible to them. This drives a real skip step and checks each
        key's reconstructed ratio against that key's own stored fraction.

        The fixture is cloudy and sunlit precisely so the four fractions
        are distinct (jax-gcm#649); a mutation making every slot hold the
        longwave fraction changes three of the four here.
        """
        from jcm.physics.radiation.aerosol_free import NOA_KEYS

        term, state, diagnostics, forcing = self._term(compute_cre=True, 
            aerosol_free_interval=2)
        _, d0 = term(state, diagnostics, forcing, None)   # companion
        _, d1 = term(state, d0, forcing, None)            # cached
        _, d2 = term(state, d1, forcing, None)            # companion SKIPPED
        rad = d2["radiation"]

        fracs = {k: float(np.asarray(getattr(rad, f"noa_frac_{k}"))[0])
                 for k in NOA_KEYS}
        assert len(set(round(v, 6) for v in fracs.values())) == len(NOA_KEYS), (
            f"stored fractions are not distinct, so a crossing would be "
            f"invisible: {fracs}")

        for key in NOA_KEYS:
            allsky = float(np.asarray(getattr(rad, key))[0])
            noa = float(np.asarray(getattr(rad, f"{key}_noa"))[0])
            assert abs(allsky) > 1e-3, f"{key}: no flux on the lit column"
            ratio = (allsky - noa) / allsky
            assert abs(ratio - fracs[key]) < 1e-5, (
                f"{key}: held ratio {ratio:.6f} does not match its own "
                f"stored fraction {fracs[key]:.6f} — key crossing")

    def test_day_locked_cadence_is_rejected(self):
        """A companion cadence of a whole solar day must not be accepted.

        The companion gate is global, so a cadence of exactly N days always
        lands at the same local solar time. Columns dark at that time never
        produce a usable fraction, keep their zero initial value, and then
        report ``toa_sw_up_noa == toa_sw_up`` on every daylight held step —
        a silent, indefinite zero shortwave ERFari over a band of
        longitudes (Codex review on PR #652; jax-gcm#653).
        """
        from jcm.physics.radiation.aerosol_free import check_cadence_precesses

        # 2 h radiation is the default, so N=12 is exactly 24 h and N=24 is
        # 48 h — both lock to the same local time.
        for bad in (12, 24):
            with pytest.raises(ValueError, match="solar day"):
                check_cadence_precesses(bad, 7200.0)
        # Neighbouring cadences precess through local time and are fine.
        for good in (11, 13, 2, 4, 6):
            check_cadence_precesses(good, 7200.0)
        # N=1 samples every radiation step, so it cannot miss a column, and
        # an unset interval has no companion at all.
        check_cadence_precesses(1, 7200.0)
        check_cadence_precesses(None, 7200.0)

    def test_day_locked_cadence_is_rejected_at_construction(self):
        """The guard must fire when building the term, not only in theory."""
        from jcm.physics.radiation.rrtmgp import RRTMGPRadiation
        with pytest.raises(ValueError, match="solar day"):
            RRTMGPRadiation(aerosol_free_interval=12)

    def test_dark_companion_does_not_erase_the_held_fraction(self):
        """A companion landing at night must not zero the aerosol effect.

        Regression: the fraction used to be re-derived from the two flux
        slots each step. That round-trip is exact only while the all-sky
        flux is non-zero, so a companion on a dark column returned "no
        aerosol effect", wrote noa == allsky into the carry, and re-derived
        zero from it for every following skip step — including after
        sunrise. Verified to fail if the retain-previous branch is removed.
        """
        from jcm.physics.radiation.aerosol_free import update_effect_fraction

        prev = jnp.full((3,), 0.10)          # a real daytime effect
        allsky = jnp.array([0.0, 0.0, 200.0])  # two dark columns, one lit
        noa = jnp.array([0.0, 0.0, 198.0])
        got = np.asarray(update_effect_fraction(allsky, noa, prev))
        np.testing.assert_allclose(got[:2], 0.10, rtol=1e-6,
                                   err_msg="dark column erased the fraction")
        np.testing.assert_allclose(got[2], 0.01, rtol=1e-5)

    def test_twilight_companion_cannot_fabricate_a_huge_effect(self):
        """A near-terminator ratio must not be adopted or re-applied.

        At the terminator the TOA upward SW can be ~1e-3 W/m2, where the
        aerosol slant path dominates and the ratio approaches 1. Real for
        that flux, catastrophic applied to a sunlit one: measured turning a
        +1.4 W/m2 effect into +150.
        """
        from jcm.physics.radiation.aerosol_free import (
            apply_effect_fraction,
            update_effect_fraction,
        )

        prev = jnp.full((2,), 0.0084)                 # the honest daytime value
        allsky = jnp.array([1e-3, 1e-2])              # twilight
        noa = jnp.array([1e-4, 2e-3])                 # ratio 0.9 / 0.8
        frac = update_effect_fraction(allsky, noa, prev)
        np.testing.assert_allclose(np.asarray(frac), 0.0084, rtol=1e-5,
                                   err_msg="adopted a twilight ratio")
        # Applied to a sunlit flux the effect stays physical (~1.4 W/m2),
        # not the ~150 W/m2 the unguarded ratio produced.
        effect = 166.2 - np.asarray(apply_effect_fraction(166.2, frac))
        assert np.all(effect < 5.0), f"fabricated effect {effect}"

    def test_effect_fraction_has_finite_gradients(self):
        """The hold must not poison reverse-mode AD.

        A single `where` around the division leaves a NaN primal in the
        masked branch whose VJP returns 0/0 even with a zero incoming
        cotangent — the jax-gcm#558/#559 failure mode. Dark columns are
        always present, so a NaN here breaks every gradient through
        `paired`. Verified to fail against the single-`where` form.
        """
        from jcm.physics.radiation.aerosol_free import (
            apply_effect_fraction,
            update_effect_fraction,
        )

        prev = jnp.zeros((2,))
        fresh = jnp.array([10.0, 166.2])

        def loss(allsky, noa):
            frac = update_effect_fraction(allsky, noa, prev)
            return jnp.sum(apply_effect_fraction(fresh, frac))

        g = jax.grad(loss, argnums=(0, 1))(
            jnp.array([0.0, 166.2]), jnp.array([0.0, 164.8]))
        for name, grad in zip(("allsky", "noa"), g):
            assert np.all(np.isfinite(np.asarray(grad))), (
                f"non-finite gradient wrt {name}: {np.asarray(grad)}")

    def test_paired_carries_the_fraction_across_a_step(self):
        """The fraction must survive on the carry through a real step.

        Integration counterpart to the unit tests above: pins that the slot
        is actually threaded through RadiationData rather than recomputed.
        """
        from jcm.physics.radiation.aerosol_free import NOA_KEYS

        term, state, diagnostics, forcing = self._term(
            aerosol_free_interval=4)
        _, out = term(state, diagnostics, forcing, None)
        for key in NOA_KEYS:
            frac = np.asarray(getattr(out["radiation"], f"noa_frac_{key}"))
            assert frac.shape == (self.NCOLS,), (key, frac.shape)
            assert np.all(np.isfinite(frac)), key
            assert np.all(np.abs(frac) <= 1.0), key

    @pytest.mark.parametrize("interval", [1, 2, 4])
    # Drives several full RRTMGP solves on the sunlit, cloudy
    # fixture. Marked slow so the fast gate does not run it at
    # -n 12: the aerosol-free tests became heavy enough with a live
    # shortwave to lose xdist workers to memory pressure, and the
    # PR job runs slow tests at -n 4 where they fit.
    @pytest.mark.slow
    def test_every_interval_populates_all_four_noa_slots(self, interval):
        """Every companion spacing must fill all four published slots.

        Regression for jax-gcm#649: only ``toa_lw_up_noa`` was ever
        non-zero in this suite, because the fixture was dark in every
        column and the clear-sky pair was switched off. Three of the four
        AeroCom fields — rsutnoa, rsutcsnoa, rlutcsnoa — had no coverage at
        all, and a mutation making every slot hold the LONGWAVE fraction
        passed the entire suite.

        Asserts a genuinely non-zero aerosol effect in every slot, on the
        sunlit column for shortwave and on both for longwave.
        """
        from jcm.physics.radiation.aerosol_free import NOA_KEYS

        term, state, diagnostics, forcing = self._term(
            compute_cre=True, aerosol_free_interval=interval)
        _, out = term(state, diagnostics, forcing, None)
        rad = out["radiation"]
        self.assert_sunlit_and_dark(rad)

        for key in NOA_KEYS:
            allsky = np.asarray(getattr(rad, key))
            noa = np.asarray(getattr(rad, f"{key}_noa"))
            assert np.all(np.isfinite(noa)), f"N={interval}/{key}: non-finite"
            # Column 0 is sunlit, so every key has a live aerosol effect
            # there — shortwave included.
            effect = allsky[0] - noa[0]
            assert abs(effect) > 1e-3, (
                f"N={interval}/{key}: no aerosol effect on the sunlit column "
                f"(allsky={allsky[0]}, noa={noa[0]})")
            # The dark column must have zero SHORTWAVE aerosol-free flux:
            # there is no sunlight to reflect, with or without aerosol.
            if key.startswith("toa_sw"):
                assert noa[1] == 0.0, (
                    f"N={interval}/{key}: non-zero aerosol-free SW in "
                    f"darkness ({noa[1]})")

    # Two full terms and two solves on the sunlit fixture; slow for
    # the same memory reason as the others (jax-gcm#649).
    @pytest.mark.slow
    def test_noa_effects_differ_between_the_four_keys(self):
        """The four slots must not be copies of one another.

        With no cloud the clear-sky fluxes equal the all-sky ones, and with
        no sunlight the shortwave pair is zero — either degeneracy lets a
        key-crossing bug hide. The seeded fixture has both cloud and sun,
        so all four aerosol effects are distinct; this pins that.
        """
        from jcm.physics.radiation.aerosol_free import NOA_KEYS

        term, state, diagnostics, forcing = self._term(compute_cre=True, aerosol_free_interval=1)
        _, out = term(state, diagnostics, forcing, None)
        rad = out["radiation"]
        effects = [float(np.asarray(getattr(rad, k))[0]
                         - np.asarray(getattr(rad, f"{k}_noa"))[0])
                   for k in NOA_KEYS]
        for a in range(len(effects)):
            for b in range(a + 1, len(effects)):
                assert abs(effects[a] - effects[b]) > 1e-3, (
                    f"{NOA_KEYS[a]} and {NOA_KEYS[b]} have indistinguishable "
                    f"aerosol effects ({effects[a]} vs {effects[b]}) — a "
                    "crossing between them would be invisible")

    def test_each_noa_key_uses_its_own_held_fraction(self):
        """Slot i must use fraction i — no key crossing.

        The shortwave slots are identically zero under the fixture's solar
        geometry, so an integration test cannot see this: a mutation making
        every slot hold the longwave fraction (corrupting rsutnoa,
        rsutcsnoa and rlutcsnoa in every `paired` run) passed the whole
        suite. Pinned here on the pairing function directly.
        """
        from jcm.physics.radiation.aerosol_free import hold_all

        fresh = (100.0, 200.0, 400.0, 800.0)
        frac = jnp.array([0.01, 0.02, 0.04, 0.08])
        got = [float(v) for v in hold_all(fresh, frac)]
        assert got == [99.0, 196.0, 384.0, 736.0], got

    def test_nonsensical_intervals_are_rejected(self):
        """A meaningless spacing must fail loudly, not be coerced.

        0 and negatives have no reading as "every Nth step"; silently
        clamping them to 1 would hand back an exact ERFari to someone who
        asked for something else.
        """
        from jcm.physics.radiation.rrtmgp import RRTMGPRadiation
        for bad in (0, -1, -4):
            with pytest.raises(ValueError, match="must be >= 1"):
                RRTMGPRadiation(aerosol_free_interval=bad)
        # A fractional cadence must be rejected, not truncated: 2.9 would
        # silently become 2, changing both cost and diagnostic.
        for bad in (2.9, 1.5, 0.5):
            with pytest.raises(ValueError, match="whole number"):
                RRTMGPRadiation(aerosol_free_interval=bad)
        # A bool is an int in Python, and the PREVIOUS API spelled this as
        # `aerosol_free_radiation: true` — so this is a live migration typo
        # that would otherwise mean N=1 (an exact, +64 % run).
        for bad in (True, False):
            with pytest.raises(ValueError, match="not a flag"):
                RRTMGPRadiation(aerosol_free_interval=bad)
        # Integral floats are fine — YAML happily produces them.
        RRTMGPRadiation(aerosol_free_interval=2.0)


class TestRRTMGPMoistureConversion:
    """The RRTMGP path must hand the library the SPECIFIC humidity, not a
    mixing ratio round-tripped through the grey scheme's H2O VMR (#678).
    """

    def test_qt_is_specific_humidity_not_mixing_ratio(self):
        """``q_t`` handed to the library equals the input specific humidity.

        The grey scheme stores ``h2o_vmr = q/(1-q)*1.608``; reconstructing q
        from it with ``*eps`` (1.608*eps = 1.0002) returned the *mixing ratio*
        q/(1-q), so the library's own ``(q_t-q_c)/(1-q_t)`` applied ``1/(1-q)``
        a second time. Passing the specific humidity straight through removes
        the double conversion: the vapour part of ``q_t`` must be exactly q.
        """
        import jcm.constants as c
        from jcm.physics.radiation.grey_two_stream.radiation_scheme import (
            prepare_radiation_state,
        )
        from jcm.physics.radiation.rrtmgp import prepare_rrtmgp_data

        nlev = 8
        q = 0.02  # 20 g/kg, where the old +2.1% error was largest
        pressure_levels = jnp.linspace(10000.0, 90000.0, nlev)
        pressure_interfaces = jnp.linspace(5000.0, 95000.0, nlev + 1)
        temperature = jnp.full(nlev, 280.0)
        air_density = pressure_levels / (c.rd * temperature)
        layer_thickness = jnp.full(nlev, 1000.0)
        state = prepare_radiation_state(
            temperature=temperature,
            specific_humidity=jnp.full(nlev, q),
            pressure_levels=pressure_levels,
            pressure_interfaces=pressure_interfaces,
            layer_thickness=layer_thickness,
            air_density=air_density,
            cloud_water=jnp.zeros(nlev),
            cloud_ice=jnp.zeros(nlev),
            cloud_fraction=jnp.zeros(nlev),
            cos_zenith=jnp.array(0.5),
        )
        zeros = jnp.zeros(nlev)
        out = prepare_rrtmgp_data(
            state, layer_thickness, jnp.array(290.0), zeros, zeros,
        )
        # Vapour = q_t - q_c; cloud-free here so q_c == 0.
        vapour = out["q_t"][0, 0, 1:-1] - out["q_c"][0, 0, 1:-1]
        assert np.allclose(np.asarray(vapour), q, atol=1e-8)

        # The library then forms VMR = (q_t - q_c)/(1 - q_t) / eps. With the
        # fix this reconstructs the TRUE vmr q/((1-q)*eps); the double
        # conversion would have given q/((1-q)) * 1.608 (too high by ~2.1%).
        q_t = out["q_t"][0, 0, 1:-1]
        library_vmr = (q_t - out["q_c"][0, 0, 1:-1]) / (1.0 - q_t) / c.eps
        true_vmr = q / ((1.0 - q) * c.eps)
        assert np.allclose(np.asarray(library_vmr), true_vmr, rtol=1e-6)


def _uniform_inhomogeneity(f):
    """Radiation parameters with every inhomogeneity factor set to ``f``."""
    return RadiationParameters.default(
        cloud_inhomogeneity_liquid=f,
        cloud_inhomogeneity_liquid_convective=f,
        cloud_inhomogeneity_liquid_shallow=f,
        cloud_inhomogeneity_ice=f,
    )


class TestRRTMGPCloudInhomogeneity:
    """ECHAM's fixed cloud sub-grid inhomogeneity factors (#678, #870)."""

    def test_inhomogeneity_factor_reduces_reflected_sw(self):
        """A smaller inhomogeneity factor thins the cloud optically.

        The factor multiplies the in-cloud condensate path (equivalently the
        optical depth), so reducing it must lower the reflected TOA shortwave
        and stay NaN-free -- the faithful ECHAM ``zinhoml``/``zinhomi``
        behaviour.
        """
        base = _make_inputs(nlev=10)

        full = dict(base, parameters=_uniform_inhomogeneity(1.0))
        _, diag_full = radiation_scheme_rrtmgp(**full)

        reduced = dict(base, parameters=_uniform_inhomogeneity(0.5))
        _, diag_reduced = radiation_scheme_rrtmgp(**reduced)

        assert jnp.isfinite(diag_full.toa_sw_up)
        assert jnp.isfinite(diag_reduced.toa_sw_up)
        # Thinner clouds reflect less sunlight back to space.
        assert float(diag_reduced.toa_sw_up) < float(diag_full.toa_sw_up)

    def test_defaults_are_echam_t63_values(self):
        """``setup_cloud_optics`` at nn=63: zinhoml1=zinhoml3=zinhomi=0.8,
        zinhoml2=0.4.
        """
        p = RadiationParameters.default()
        assert float(p.cloud_inhomogeneity_liquid) == pytest.approx(0.8)
        assert float(p.cloud_inhomogeneity_liquid_convective) == pytest.approx(0.8)
        assert float(p.cloud_inhomogeneity_liquid_shallow) == pytest.approx(0.4)
        assert float(p.cloud_inhomogeneity_ice) == pytest.approx(0.8)

    def test_liquid_factor_selected_by_convective_type(self):
        """``mo_cloud_optics.f90``: ktype 0 -> zinhoml1, 4 -> zinhoml2, else
        zinhoml3. Distinct values prove each branch is the right leaf.
        """
        p = RadiationParameters.default(
            cloud_inhomogeneity_liquid=0.7,
            cloud_inhomogeneity_liquid_convective=0.9,
            cloud_inhomogeneity_liquid_shallow=0.4,
        )
        ktype = jnp.array([0, 1, 2, 3, 4], dtype=jnp.int32)
        np.testing.assert_allclose(
            np.asarray(liquid_inhomogeneity(ktype, p)),
            [0.7, 0.9, 0.9, 0.9, 0.4], rtol=1e-6)
        # At the defaults a shallow-liquid column gets 0.4, every other 0.8.
        np.testing.assert_allclose(
            np.asarray(liquid_inhomogeneity(ktype, RadiationParameters.default())),
            [0.8, 0.8, 0.8, 0.8, 0.4], rtol=1e-6)

    def test_shallow_liquid_column_weakens_sw_cre(self):
        """A ktype-4 column halves the liquid optical depth: less reflected SW, a
        weaker (less negative) SW cloud radiative effect, more OLR.
        Deep/shallow/none columns share the 0.8 factor, so they give
        identical fluxes.
        """
        base = _make_inputs(nlev=10)
        assert float(jnp.sum(base["cloud_water"])) > 0.0  # liquid is present

        diags = {k: radiation_scheme_rrtmgp(
            **base, convection_type=jnp.int32(k))[1] for k in (0, 2, 4)}
        up = {k: float(d.toa_sw_up) for k, d in diags.items()}
        assert all(np.isfinite(v) for v in up.values())
        assert up[4] < up[0]
        assert up[2] == pytest.approx(up[0], rel=1e-6)
        # SW CRE = clear - all-sky reflected: negative, weaker when thinner.
        cre = {k: float(d.toa_sw_up_clear - d.toa_sw_up)
               for k, d in diags.items()}
        assert cre[0] < 0.0
        assert cre[0] < cre[4] <= 0.0
        assert float(diags[4].toa_lw_up) > float(diags[0].toa_lw_up)

    def test_grey_backend_applies_the_same_selection(self):
        """The grey backend reads the same per-column liquid factor. Its SW
        cloud response is absorption-dominated (#855), so the robust check
        is the LW: a thinner shallow-liquid cloud lets more OLR out, and the
        0.8-factor types agree exactly.
        """
        base = _make_inputs(nlev=10)
        diags = {k: radiation_scheme(**_grey_inputs(base), convection_type=jnp.int32(k))[1]
                 for k in (0, 2, 4)}
        olr = {k: float(d.toa_lw_up) for k, d in diags.items()}
        assert all(np.isfinite(v) for v in olr.values())
        assert olr[4] > olr[0]
        assert olr[2] == pytest.approx(olr[0], rel=1e-6)
        assert float(diags[4].toa_sw_up) != float(diags[0].toa_sw_up)

    def test_factors_are_differentiable_leaves(self):
        """Each liquid factor carries a live gradient exactly where selected."""
        base = _make_inputs(nlev=10)

        def reflected(f, field, ktype):
            p = RadiationParameters.default(**{field: f})
            return radiation_scheme_rrtmgp(
                **dict(base, parameters=p), convection_type=ktype,
            )[1].toa_sw_up

        def grad(field, ktype):
            return float(jax.grad(reflected)(
                jnp.float32(0.6), field, jnp.int32(ktype)))

        assert grad("cloud_inhomogeneity_liquid_shallow", 4) > 0.0
        assert grad("cloud_inhomogeneity_liquid", 4) == 0.0
        assert grad("cloud_inhomogeneity_liquid", 0) > 0.0
        assert grad("cloud_inhomogeneity_liquid_shallow", 0) == 0.0
        assert grad("cloud_inhomogeneity_liquid_convective", 2) > 0.0

    def test_lagged_convection_type_reads_the_carry(self):
        """Radiation reads the previous step's ``convection.ktype``; with no
        convection carry it is 0 (ECHAM's cold-start ``rtype``).
        """
        from jcm.physics.convection.tiedtke_nordeng.types import ConvectionData

        conv = ConvectionData.zeros((3,), 4).replace(
            ktype=jnp.array([0, 2, 4], dtype=jnp.int32))
        np.testing.assert_array_equal(
            np.asarray(lagged_convection_type({"convection": conv}, 3)),
            [0, 2, 4])
        np.testing.assert_array_equal(
            np.asarray(lagged_convection_type({}, 3)), [0, 0, 0])


class TestRRTMGPPerPhaseTauScaling:
    """jax-rrtmgp's ``cloud_tau_scale_liq``/``_ice`` weight ssa/asymmetry by
    the UNSCALED per-phase τ, as ECHAM does, at a mixed-phase layer whose
    two inhomogeneity factors differ (#958).
    """

    def test_unscaled_weighting_differs_measurably_from_scaled_weighting(self):
        """Compare the current (correct) wiring against the pre-#958 one.

        Pre-#958, jcm multiplied the per-phase CONDENSATE PATH by its
        inhomogeneity factor before handing it to the library, which then
        weighted the combined ssa/asymmetry by that SCALED τ. The same
        computation is reproduced here through the public API, without
        reaching into the backend's internals: scale ``cloud_water``/
        ``cloud_ice`` by the factors directly and pass
        ``cloud_inhomogeneity_* = 1`` (the library then applies a no-op
        scale to the already-scaled path) -- bit-for-bit what the pre-#958
        code path computed, since the effective radii (held fixed here,
        as they are in both eras) were never formed from the scaled path
        either way.

        At this column's one mixed-phase level (both liquid and ice
        present, cf = 0.5) with the T63 defaults' most divergent pair
        (``zinhoml2 = 0.4``, ``zinhomi = 0.8``), the two give a measurably
        different outgoing SW (current ``582.6``, pre-#958 ``584.8`` W/m²
        -- about 2.2 W/m² at this column; magnitudes depend on the column
        and are not asserted exactly, only that they differ outside noise).
        The total optical depth is unaffected either way (``ztau =
        zinhoml*ztol + zinhomi*ztoi`` is identical in both constructions);
        only the ssa/asymmetry weighting differs, which SW scattering is
        sensitive to and LW (dominated by emission, not scattering) is not.
        """
        zl, zi = 0.4, 0.8
        base = _make_inputs(nlev=10)
        cw, ci = base["cloud_water"], base["cloud_ice"]
        assert float(jnp.sum((cw > 0) & (ci > 0))) >= 1.0  # a genuine mixed-phase level

        current_params = _uniform_inhomogeneity(1.0).replace(
            cloud_inhomogeneity_liquid=jnp.asarray(zl),
            cloud_inhomogeneity_liquid_convective=jnp.asarray(zl),
            cloud_inhomogeneity_liquid_shallow=jnp.asarray(zl),
            cloud_inhomogeneity_ice=jnp.asarray(zi),
        )
        _, current = radiation_scheme_rrtmgp(
            **dict(base, parameters=current_params))

        pre_958_params = _uniform_inhomogeneity(1.0)
        _, pre_958 = radiation_scheme_rrtmgp(**dict(
            base, parameters=pre_958_params,
            cloud_water=cw * zl, cloud_ice=ci * zi))

        assert jnp.isfinite(current.toa_sw_up)
        assert jnp.isfinite(pre_958.toa_sw_up)
        sw_diff = float(pre_958.toa_sw_up - current.toa_sw_up)
        assert abs(sw_diff) > 0.5  # measurable, well above float32 noise

    def test_equal_factors_cancel_the_common_factor(self):
        """Where liquid and ice factors are EQUAL (the T63 default outside
        ``ktype == 4``), scaled and unscaled weighting coincide exactly --
        the common factor cancels in the ssa/asymmetry ratio, so #958 only
        changes ``ktype = 4`` (or any other configuration with distinct
        liquid/ice factors) columns.
        """
        z = 0.8
        base = _make_inputs(nlev=10)
        cw, ci = base["cloud_water"], base["cloud_ice"]

        current_params = _uniform_inhomogeneity(z)
        _, current = radiation_scheme_rrtmgp(
            **dict(base, parameters=current_params))

        pre_958_params = _uniform_inhomogeneity(1.0)
        _, pre_958 = radiation_scheme_rrtmgp(**dict(
            base, parameters=pre_958_params, cloud_water=cw * z, cloud_ice=ci * z))

        np.testing.assert_allclose(
            float(current.toa_sw_up), float(pre_958.toa_sw_up), rtol=2e-6)
        np.testing.assert_allclose(
            float(current.toa_lw_up), float(pre_958.toa_lw_up), rtol=2e-6)


def test_zenith_angle_differentiates_with_the_sun_overhead():
    """cos(zenith) round-trips mu0 in value and derivative at mu0 == 1 (#663).

    RRTMGP takes cos(zenith) back from the angle, so the round trip must be
    the identity: value bit for bit (the library then sees the same mu0), and
    derivative 1, including where float32 rounds a near-overhead cos_zenith
    to exactly 1 while the geometry still moves it.
    """
    from jax_solar import OrbitalTime, get_solar_sin_altitude

    from jcm.physics.radiation.rrtmgp import _solar_zenith_angle

    mu = jnp.asarray([1.0, 0.999, 0.5, 0.0], jnp.float32)
    round_trip = jnp.cos(_solar_zenith_angle(mu))
    assert float(round_trip[0]) == 1.0
    np.testing.assert_allclose(np.asarray(round_trip), np.asarray(mu),
                               atol=1e-6)
    grad = np.asarray(jax.vmap(jax.grad(
        lambda m: jnp.cos(_solar_zenith_angle(m))))(mu))
    np.testing.assert_allclose(grad[:3], 1.0, rtol=1e-3)
    # Night: the clip passes no derivative below mu0 = 0.
    assert float(jax.grad(lambda m: jnp.cos(_solar_zenith_angle(m)))(
        jnp.float32(-0.3))) == 0.0

    # The sun overhead to float32 precision (latitude 5 deg, day fraction
    # 0.2505, local time 0.5025): cos_zenith rounds to exactly 1, but the
    # point is not the exact maximum, so it still moves with the orbital
    # phase, and the round trip must pass that derivative through unchanged.
    two_pi = np.float32(2 * np.pi)
    synodic = two_pi * jnp.float32(0.5025)

    def mu0(phase):
        return get_solar_sin_altitude(
            OrbitalTime(orbital_phase=phase, synodic_phase=synodic),
            jnp.float32(0.0), jnp.float32(5.0))

    phase = two_pi * jnp.float32(0.2505)
    assert float(mu0(phase)) == 1.0
    direct = float(jax.grad(mu0)(phase))
    assert direct != 0.0
    through = float(jax.grad(
        lambda p: jnp.cos(_solar_zenith_angle(mu0(p))))(phase))
    np.testing.assert_allclose(through, direct, rtol=1e-4)


class TestRRTMGPPerBandSurfaceAlbedo:
    """Per-band direct/diffuse surface albedo quartet (jax-gcm#959).

    jax-rrtmgp 0.5.0's ``sfc_alb_dir``/``sfc_alb_dif`` replace the single
    broadband value (``0.46*vis + 0.54*nir``) that used to serve both the
    direct beam and diffuse light; ``_sw_band_is_nir_mask`` and
    ``_per_band_surface_albedo`` build the per-band arrays from the surface
    scheme's vis/nir pair, ECHAM's ``mo_surface`` 0.7 um split.
    """

    def test_nir_mask_matches_the_librarys_own_band_table(self):
        from jcm.physics.radiation.rrtmgp import (
            _ensure_rrtmgp,
            _sw_band_is_nir_mask,
        )

        inst = _ensure_rrtmgp()
        wn = np.asarray(inst.optics_lib.gas_optics_sw.bnd_lims_wn)
        center_um = 1.0e4 / (0.5 * (wn[:, 0] + wn[:, 1]))
        mask = _sw_band_is_nir_mask(inst)
        np.testing.assert_array_equal(mask, center_um > 0.7)
        # The RRTMGP-SW band set spans both sides of 0.7 um, or this test
        # (and the feature) would be exercising only one branch.
        assert mask.any() and not mask.all()

    def test_per_band_albedo_selects_vis_below_and_nir_at_or_above_0_7um(self):
        from jcm.physics.radiation.rrtmgp import (
            _ensure_rrtmgp,
            _per_band_surface_albedo,
            _sw_band_is_nir_mask,
        )

        mask = _sw_band_is_nir_mask(_ensure_rrtmgp())
        spectrum = np.asarray(
            _per_band_surface_albedo(jnp.array(0.1), jnp.array(0.9), mask))
        assert spectrum.shape == mask.shape
        np.testing.assert_allclose(spectrum[~mask], 0.1)
        np.testing.assert_allclose(spectrum[mask], 0.9)

    def test_omitted_dir_dif_falls_back_to_the_broadband_pair(self):
        """Regression pin: the #959 defaults must reproduce yesterday's
        single-albedo RRTMGP exactly (no dir/dif args passed at all).

        The explicit comparison value is the BLENDED broadband
        (``0.46*vis + 0.54*nir``), the exact expression the omitted-args
        fallback computes internally -- not the raw ``vis``/``nir``
        themselves, which would only coincide with the blend here because
        ``_make_inputs``'s default has ``vis == nir`` (see the unequal-
        vis/nir pin below for the case that tells the two apart).
        """
        base = _make_inputs(nlev=10)
        tend_old, diag_old = radiation_scheme_rrtmgp(**base)

        broadband = (0.46 * base["surface_albedo_vis"]
                    + 0.54 * base["surface_albedo_nir"])
        explicit = dict(
            base,
            surface_albedo_vis_dir=broadband,
            surface_albedo_vis_dif=broadband,
            surface_albedo_nir_dir=broadband,
            surface_albedo_nir_dif=broadband,
        )
        tend_new, diag_new = radiation_scheme_rrtmgp(**explicit)

        np.testing.assert_array_equal(
            np.asarray(tend_old.temperature_tendency),
            np.asarray(tend_new.temperature_tendency))
        np.testing.assert_array_equal(
            np.asarray(diag_old.toa_sw_up), np.asarray(diag_new.toa_sw_up))
        np.testing.assert_array_equal(
            np.asarray(diag_old.surface_sw_up),
            np.asarray(diag_new.surface_sw_up))
        np.testing.assert_array_equal(
            np.asarray(diag_old.sw_flux_down), np.asarray(diag_new.sw_flux_down))

    def test_vis_equal_nir_and_dir_equal_dif_matches_broadband_bit_for_bit(self):
        """A second form of the same pin: vis == nir AND dir == dif must
        reproduce the single-scalar-albedo result bit for bit, whatever the
        common value is (not just the ``_make_inputs`` default of 0.07).

        The quartet value passed is the BLEND (``0.46*0.35 + 0.54*0.35``),
        not the literal ``0.35``: the omitted-args fallback computes the
        blend internally, and ``0.46*x + 0.54*x`` is not bit-identical to
        ``x`` itself in float32 (rounding, not a logic difference) -- see
        the dedicated unequal-vis/nir pin for why the fallback must use the
        blend rather than the raw value.
        """
        base = _make_inputs(nlev=10)
        uniform = dict(base, surface_albedo_vis=jnp.array(0.35),
                      surface_albedo_nir=jnp.array(0.35))
        _, diag_broadband = radiation_scheme_rrtmgp(**uniform)

        broadband = 0.46 * uniform["surface_albedo_vis"] + 0.54 * uniform["surface_albedo_nir"]
        quartet = dict(
            uniform,
            surface_albedo_vis_dir=broadband,
            surface_albedo_vis_dif=broadband,
            surface_albedo_nir_dir=broadband,
            surface_albedo_nir_dif=broadband,
        )
        _, diag_quartet = radiation_scheme_rrtmgp(**quartet)

        np.testing.assert_array_equal(
            np.asarray(diag_broadband.sw_flux_up),
            np.asarray(diag_quartet.sw_flux_up))
        np.testing.assert_array_equal(
            np.asarray(diag_broadband.surface_sw_up),
            np.asarray(diag_quartet.surface_sw_up))

    def test_omitted_dir_dif_with_unequal_vis_and_nir_still_uses_the_blend(self):
        """Codex-review catch: the two pins above both use ``vis == nir``,
        where the (buggy) raw-pair fallback and the (correct) blended-
        broadband fallback are indistinguishable. With ``vis != nir`` and
        the quartet omitted, the result must match the BLENDED broadband
        scalar in every band -- not a per-band split using the raw vis
        below 0.7 um and the raw nir at/above it, which is what an existing
        caller predating #959 never asked for and never saw.
        """
        base = _make_inputs(nlev=10)
        unequal = dict(base, surface_albedo_vis=jnp.array(0.1),
                      surface_albedo_nir=jnp.array(0.6))
        _, diag_omitted = radiation_scheme_rrtmgp(**unequal)

        # The exact jnp expression the omitted-args fallback computes
        # internally -- not a Python-float equivalent -- so this pin is
        # bit-identical rather than merely close (0.46*x + 0.54*y computed
        # in float32 can differ at the ULP level from the same arithmetic
        # done in Python's float64 and then cast).
        broadband = (0.46 * unequal["surface_albedo_vis"]
                    + 0.54 * unequal["surface_albedo_nir"])
        blended_quartet = dict(
            unequal,
            surface_albedo_vis_dir=broadband,
            surface_albedo_vis_dif=broadband,
            surface_albedo_nir_dir=broadband,
            surface_albedo_nir_dif=broadband,
        )
        _, diag_blended = radiation_scheme_rrtmgp(**blended_quartet)

        np.testing.assert_array_equal(
            np.asarray(diag_omitted.sw_flux_up),
            np.asarray(diag_blended.sw_flux_up))
        np.testing.assert_array_equal(
            np.asarray(diag_omitted.surface_sw_up),
            np.asarray(diag_blended.surface_sw_up))

        # And the negative: it must NOT match the raw (vis, vis, nir, nir)
        # per-band split the pre-fix code actually produced.
        raw_quartet = dict(
            unequal,
            surface_albedo_vis_dir=unequal["surface_albedo_vis"],
            surface_albedo_vis_dif=unequal["surface_albedo_vis"],
            surface_albedo_nir_dir=unequal["surface_albedo_nir"],
            surface_albedo_nir_dif=unequal["surface_albedo_nir"],
        )
        _, diag_raw_split = radiation_scheme_rrtmgp(**raw_quartet)
        assert not np.allclose(
            np.asarray(diag_omitted.surface_sw_up),
            np.asarray(diag_raw_split.surface_sw_up)), (
            "fixture sanity: the raw per-band split must differ from the "
            "blend for this vis/nir pair, or this test exercises nothing")

    def test_ocean_low_sun_direct_albedo_moves_the_surface_sw_balance(self):
        """Fresnel direct albedo > diffuse albedo at low sun (jax-gcm#959):
        feeding the real quartet must land the surface SW balance strictly
        between the all-diffuse and all-direct extremes, not collapse to
        either (which would mean the dir/dif plumbing is not reaching the
        solve) and not exceed either (which would mean it is reaching the
        wrong slot).
        """
        from jcm.physics.surface.echam.albedo import (
            EchamSurfaceAlbedoParameters,
            ocean_albedo,
        )

        base = _make_inputs(nlev=10)
        # Clear sky and a low (but sunlit) column: with clouds present the
        # direct beam can be fully McICA-sampled away at the surface, which
        # would make every call below insensitive to the direct albedo and
        # the monotonicity assertion meaningless.
        nlev = base["temperature"].shape[0]
        low_sun = dict(
            base, latitude=60.0,
            cloud_water=jnp.zeros(nlev), cloud_ice=jnp.zeros(nlev),
            cloud_fraction=jnp.zeros(nlev),
        )
        params = EchamSurfaceAlbedoParameters()
        # A hand-picked low-sun mu0 for the *fixture albedo values* only
        # (the Fresnel direct/diffuse gap at this angle); the RT solve's own
        # solar geometry below only needs ``low_sun`` genuinely sunlit, not
        # at this exact angle -- the two need not match.
        mu0 = jnp.asarray(0.1)
        vis_dir, nir_dir, diffuse = ocean_albedo(mu0, params)
        assert float(vis_dir) > float(diffuse) + 0.05, (
            "fixture sun angle must be low enough for the Fresnel direct "
            "albedo to clearly exceed the diffuse albedo, or this test "
            "exercises nothing"
        )

        def _surface_sw_up(vis_d, vis_f, nir_d, nir_f):
            inputs = dict(
                low_sun,
                surface_albedo_vis_dir=jnp.asarray(vis_d),
                surface_albedo_vis_dif=jnp.asarray(vis_f),
                surface_albedo_nir_dir=jnp.asarray(nir_d),
                surface_albedo_nir_dif=jnp.asarray(nir_f),
            )
            return float(radiation_scheme_rrtmgp(**inputs)[1].surface_sw_up)

        all_diffuse = _surface_sw_up(diffuse, diffuse, diffuse, diffuse)
        all_direct = _surface_sw_up(vis_dir, vis_dir, nir_dir, nir_dir)
        real_quartet = _surface_sw_up(vis_dir, diffuse, nir_dir, diffuse)

        assert all_diffuse < all_direct, (
            "fixture sanity: the direct albedo must reflect strictly more "
            "than the diffuse one for this test to mean anything"
        )
        assert all_diffuse < real_quartet < all_direct

    def test_surface_albedo_dir_is_a_differentiable_leaf(self):
        """A gradient must flow from the new per-band inputs to the fluxes."""
        base = _make_inputs(nlev=10)
        nlev = base["temperature"].shape[0]
        # Clear sky: with clouds present some of the direct beam is McICA-
        # sampled away before it reaches the surface, which would make the
        # gradient check depend on the stochastic draw rather than the
        # plumbing under test.
        base = dict(
            base, cloud_water=jnp.zeros(nlev), cloud_ice=jnp.zeros(nlev),
            cloud_fraction=jnp.zeros(nlev),
        )

        def reflected(vis_dir):
            inputs = dict(
                base,
                surface_albedo_vis_dir=vis_dir,
                surface_albedo_vis_dif=base["surface_albedo_vis"],
                surface_albedo_nir_dir=base["surface_albedo_nir"],
                surface_albedo_nir_dif=base["surface_albedo_nir"],
            )
            return radiation_scheme_rrtmgp(**inputs)[1].toa_sw_up

        grad = float(jax.grad(reflected)(jnp.float32(0.2)))
        assert np.isfinite(grad)
        assert grad > 0.0, (
            "a brighter direct-beam visible albedo must reflect more SW "
            "back to space at this sunlit column"
        )


class TestRRTMGPLongwaveSolverSelection(_RRTMGPTermFixture):
    """``lw_solver`` reaches the library's longwave transport, and only that.

    The option is the library's two-stream default or RTE's no-scattering
    solver. Two checks keep the plumbing honest: the choice is validated where
    the term is built, and a solve under ``"noscat"`` changes the longwave (the
    all-sky and the clear-sky fluxes both) while leaving the shortwave alone.
    """

    COMPUTE_CRE = True

    def _noscat_twin(self, term):
        from flax import nnx
        from jcm.physics.radiation.rrtmgp import RRTMGPRadiation

        twin = RRTMGPRadiation(
            params=term.params.get_value(), compute_cre=True,
            lw_solver="noscat")
        twin._lats = nnx.Variable(term._lats.get_value())
        twin._lons = nnx.Variable(term._lons.get_value())
        return twin

    def test_default_is_two_stream_and_a_misspelling_is_rejected(self):
        from jcm.physics.radiation.rrtmgp import RRTMGPRadiation

        assert RRTMGPRadiation()._lw_solver == "two_stream"
        assert RRTMGPRadiation(lw_solver="noscat")._lw_solver == "noscat"
        with pytest.raises(ValueError, match="lw_solver"):
            RRTMGPRadiation(lw_solver="no_scat")

    def test_noscat_changes_the_longwave_only(self):
        term, state, diagnostics, forcing = self._term_and_inputs()
        diagnostics, state = self._seed_aerosol_and_cloud(diagnostics, state)
        default_tend, default_diag = term(state, diagnostics, forcing, None)
        noscat_tend, noscat_diag = self._noscat_twin(term)(
            state, diagnostics, forcing, None)
        default, noscat = default_diag["radiation"], noscat_diag["radiation"]

        assert bool(jnp.all(jnp.isfinite(noscat_tend.temperature)))
        self.assert_sunlit_and_dark(noscat)
        # The longwave moves (a lot, with LW aerosol and cloud scattering
        # removed), all-sky and clear-sky alike ...
        for name in ("lw_heating_rate", "lw_flux_up", "lw_flux_down",
                     "lw_flux_up_clear", "lw_flux_down_clear"):
            diff = np.abs(np.asarray(getattr(noscat, name))
                          - np.asarray(getattr(default, name)))
            assert diff.max() > 1e-3 * np.abs(np.asarray(
                getattr(default, name))).max(), name
        # ... and the clear-sky flux is still a different problem from the
        # all-sky one, so the shared clear solve really used its own transport.
        assert np.abs(np.asarray(noscat.lw_flux_up)
                      - np.asarray(noscat.lw_flux_up_clear)).max() > 0.1
        # The shortwave is two-stream either way.
        np.testing.assert_allclose(
            np.asarray(noscat.sw_heating_rate),
            np.asarray(default.sw_heating_rate), rtol=1e-5, atol=1e-9)
        np.testing.assert_allclose(
            np.asarray(noscat.toa_sw_up), np.asarray(default.toa_sw_up),
            rtol=1e-5, atol=1e-4)


class TestRRTMGPLibraryPerformanceOptions(_RRTMGPTermFixture):
    """``gas_optics_mode``, ``gpt_chunk`` and ``use_scan`` reach the library, and
    only change the compiled program.

    All three are static options of the traced program (where the gas optics is
    evaluated, how the spectral loop is chunked, and whether the vertical
    recurrences are scanned), validated where the term is built. Three checks:
    the measured-optimum defaults and the validation, that all three arrive at
    the one ``compute_heating_rate`` call, and that the placements give the same
    fluxes on a column (the same arithmetic; the compiled programs differ by a
    few float32 ulp through XLA fusion and FMA contraction).
    """

    COMPUTE_CRE = True

    def _twin(self, term, **options):
        from flax import nnx
        from jcm.physics.radiation.rrtmgp import RRTMGPRadiation

        twin = RRTMGPRadiation(
            params=term.params.get_value(), compute_cre=True, **options)
        twin._lats = nnx.Variable(term._lats.get_value())
        twin._lons = nnx.Variable(term._lons.get_value())
        return twin

    def test_defaults_and_validation(self):
        from jcm.physics.radiation.rrtmgp import RRTMGPRadiation

        term = RRTMGPRadiation()
        assert term._gas_optics_mode == "all_gpts"
        assert term._gpt_chunk == 64
        assert term._use_scan is True
        explicit = RRTMGPRadiation(
            gas_optics_mode="per_gpt", gpt_chunk=1, use_scan=False)
        assert (explicit._gas_optics_mode, explicit._gpt_chunk,
                explicit._use_scan) == ("per_gpt", 1, False)
        with pytest.raises(ValueError, match="gas_optics_mode"):
            RRTMGPRadiation(gas_optics_mode="all_gpt")
        for bad in (0, -2, 1.5, True):
            with pytest.raises(ValueError, match="gpt_chunk"):
                RRTMGPRadiation(gpt_chunk=bad)
        with pytest.raises(ValueError, match="use_scan"):
            RRTMGPRadiation(use_scan="yes")

    def _library_options_seen(self, monkeypatch, *, column_platform=None, **options):
        from jcm.physics.radiation import rrtmgp as rrtmgp_module

        instance = rrtmgp_module._ensure_rrtmgp()
        seen = []
        real = instance.compute_heating_rate
        real_zc = instance.compute_heating_rate_zc

        def spy(*args, **kwargs):
            seen.append((kwargs["gas_optics_mode"], kwargs["gpt_chunk"],
                         kwargs["use_scan"]))
            return real(*args, **kwargs)

        # The column-minor entry point takes no placement options: it is the
        # all_gpts / scanned program by construction.
        def spy_zc(*args, **kwargs):
            seen.append(("all_gpts", kwargs["gpt_chunk"], True))
            return real_zc(*args, **kwargs)

        monkeypatch.setattr(instance, "compute_heating_rate", spy)
        monkeypatch.setattr(instance, "compute_heating_rate_zc", spy_zc)
        term, state, diagnostics, forcing = self._term_and_inputs()
        diagnostics, state = self._seed_aerosol_and_cloud(diagnostics, state)
        twin = self._twin(term, **options)
        twin._column_platform = column_platform
        twin(state, diagnostics, forcing, None)
        return set(seen)

    def test_options_reach_the_library_call(self, monkeypatch):
        seen = self._library_options_seen(
            monkeypatch, gas_optics_mode="per_gpt", gpt_chunk=2,
            use_scan=False)
        assert seen == {("per_gpt", 2, False)}

    @pytest.mark.parametrize("backend,column_platform,expected", [
        ("cpu", None, 64), ("gpu", None, 64), ("tpu", None, 8),
        ("cpu", "tpu", 8), ("tpu", "gpu", 64),
    ])
    def test_defaults_reach_the_library_call(
            self, monkeypatch, backend, column_platform, expected):
        monkeypatch.setattr(jax, "default_backend", lambda: backend)
        assert self._library_options_seen(
            monkeypatch, column_platform=column_platform) == {
                ("all_gpts", expected, True)}

    def test_tpu_backend_preserves_explicit_gpt_chunk(self, monkeypatch):
        monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
        assert self._library_options_seen(monkeypatch, gpt_chunk=16) == {
            ("all_gpts", 16, True)
        }

    def test_placements_agree(self):
        term, state, diagnostics, forcing = self._term_and_inputs()
        diagnostics, state = self._seed_aerosol_and_cloud(diagnostics, state)
        fluxes = ("sw_flux_up", "sw_flux_down", "lw_flux_up", "lw_flux_down",
                  "sw_flux_up_clear", "sw_flux_down_clear",
                  "lw_flux_up_clear", "lw_flux_down_clear",
                  "toa_sw_up", "toa_lw_up")
        # The unrolled per-g-point program is the reference; the jcm defaults
        # (all-g-point gas optics, scanned recurrences, 64 per chunk) and the
        # unrolled all-g-point form are the others.
        reference_options = dict(
            gas_optics_mode="per_gpt", gpt_chunk=1, use_scan=False)
        others = (
            dict(gas_optics_mode="all_gpts", gpt_chunk=1, use_scan=False),
            dict(gas_optics_mode="all_gpts", gpt_chunk=4, use_scan=False),
            dict(gpt_chunk=8),  # the TPU default
            dict(),  # the defaults
        )
        _, ref_diag = self._twin(term, **reference_options)(
            state, diagnostics, forcing, None)
        reference = ref_diag["radiation"]
        for options in others:
            _, diag = self._twin(term, **options)(
                state, diagnostics, forcing, None)
            other = diag["radiation"]
            for name in fluxes:
                np.testing.assert_allclose(
                    np.asarray(getattr(other, name)),
                    np.asarray(getattr(reference, name)),
                    rtol=2e-6, atol=1e-3, err_msg=f"{options} {name}")


class TestRRTMGPThresholdedCover:
    """``total_cloud_cover_tau``: McICA cover above an optical-depth threshold."""

    NLEV = 10

    def _column(self, layers, cloud_water_kg_kg, cloud_fraction=0.5, **param_kw):
        """Build a test column with liquid cloud (grid mean kg/kg) in ``layers``."""
        from jcm.physics.radiation.grey_two_stream.radiation_scheme_test import (
            create_test_atmosphere,
        )
        nlev = self.NLEV
        inputs = _make_inputs(nlev)
        cw = np.zeros(nlev)
        cf = np.zeros(nlev)
        for k, q in zip(layers, np.broadcast_to(cloud_water_kg_kg, len(layers))):
            cw[k], cf[k] = q, cloud_fraction
        atm = create_test_atmosphere(nlev=nlev)
        atm.update(cloud_water=jnp.asarray(cw, jnp.float32),
                   cloud_ice=jnp.zeros(nlev), cloud_fraction=jnp.asarray(cf, jnp.float32))
        inputs.update(
            cloud_water=atm["cloud_water"], cloud_ice=atm["cloud_ice"],
            cloud_fraction=atm["cloud_fraction"],
            **_column_radii(atm, inputs["air_density"]),
        )
        if param_kw:
            inputs["parameters"] = RadiationParameters.default(**param_kw)
        return inputs

    def _layer_tau(self, inputs):
        """Return the per-layer 550 nm optical depth the diagnostic integrates."""
        from jcm.physics.radiation.mcica import in_cloud_condensate
        from jcm.physics.radiation.rrtmgp import (
            _ensure_rrtmgp, _visible_cloud_optical_depth)
        path = (in_cloud_condensate(inputs["cloud_water"], inputs["cloud_fraction"],
                                    eps=1e-3)
                * inputs["air_density"] * inputs["layer_thickness"])
        return np.asarray(_visible_cloud_optical_depth(
            _ensure_rrtmgp(), inputs["r_eff_liq_um"], inputs["r_eff_ice_um"],
            path, jnp.zeros_like(path)))

    def test_band_is_the_550nm_band(self):
        from jcm.physics.radiation.rrtmgp import _ensure_rrtmgp, _sw_band_containing
        inst = _ensure_rrtmgp()
        ib = _sw_band_containing(inst, 550.0)
        lo, hi = np.asarray(inst.optics_lib.gas_optics_sw.bnd_lims_wn)[ib]
        assert (lo, hi) == (16000.0, 22650.0)

    def test_thick_cloud_is_fully_detected(self):
        """A thick layer: every cloudy sub-column is detected, cover_tau == cover."""
        _, diag = radiation_scheme_rrtmgp(**self._column([7], 1e-4))
        assert float(diag.total_cloud_cover) > 0.3
        assert float(diag.total_cloud_cover_tau) == float(diag.total_cloud_cover)

    def test_thin_cloud_is_not_detected(self):
        """Optical depth well below threshold: cover is non-zero, thresholded cover is 0."""
        inputs = self._column([7], 1e-8)
        assert self._layer_tau(inputs)[7] < 0.1
        _, diag = radiation_scheme_rrtmgp(**inputs)
        assert float(diag.total_cloud_cover) > 0.3
        assert float(diag.total_cloud_cover_tau) == 0.0

    def test_two_layer_random_overlap_matches_hand_computation(self):
        """Two thin layers split by clear air (random overlap), cf = 0.5 each.

        Each layer alone is below the threshold, the pair above it, so a
        sub-column is detected only if cloudy in BOTH layers: P = 0.5 * 0.5.
        The plain cover is 1 - 0.5 * 0.5 = 0.75. The 480 pooled sub-columns
        bound the sampling error to ~0.02 (1 sigma); 0.09 is 4.5 sigma.
        """
        # Layers differ in thickness, so scale each layer's condensate to the
        # same optical depth (tau is proportional to q at the clamped small
        # droplet radius); a second pass absorbs any radius change.
        q = np.array([1e-7, 1e-7])
        for _ in range(2):
            inputs = self._column([3, 7], q)
            q = q * 0.2 / self._layer_tau(inputs)[[3, 7]]
        inputs = self._column([3, 7], q)
        tau = self._layer_tau(inputs)
        ta, tb = tau[3], tau[7]
        assert abs(ta - tb) < 0.1 * ta
        thr = 0.75 * (ta + tb)
        assert max(ta, tb) < thr < ta + tb
        inputs["parameters"] = RadiationParameters.default(tau_threshold=thr)
        _, diag = radiation_scheme_rrtmgp(**inputs)
        assert abs(float(diag.total_cloud_cover) - 0.75) < 0.09
        assert abs(float(diag.total_cloud_cover_tau) - 0.25) < 0.09

    def test_diagnostic_changes_no_flux_bit_for_bit(self):
        """The threshold feeds no flux: every other output is bitwise identical."""
        inputs = self._column([3, 7], 1e-7)
        ta = RadiationParameters.default(tau_threshold=0.3)
        tb = RadiationParameters.default(tau_threshold=1e9)
        t1, d1 = radiation_scheme_rrtmgp(**{**inputs, "parameters": ta})
        t2, d2 = radiation_scheme_rrtmgp(**{**inputs, "parameters": tb})
        assert float(d2.total_cloud_cover_tau) == 0.0
        for a, b in zip(jax.tree_util.tree_leaves(t1), jax.tree_util.tree_leaves(t2)):
            assert np.array_equal(np.asarray(a), np.asarray(b))
        blank = jnp.zeros_like(d1.total_cloud_cover_tau)
        d1, d2 = (d.copy(total_cloud_cover_tau=blank) for d in (d1, d2))
        for a, b in zip(jax.tree_util.tree_leaves(d1), jax.tree_util.tree_leaves(d2)):
            assert np.array_equal(np.asarray(a), np.asarray(b))

    def test_grey_and_emulator_publish_zero(self):
        """Schemes without sub-columns publish 0 (not computed), never NaN."""
        _, diag = radiation_scheme(**_grey_inputs(self._column([7], 1e-4)))
        assert float(diag.total_cloud_cover_tau) == 0.0


class TestRRTMGPColumnMinor(_RRTMGPTermFixture):
    """The column-minor solver against the per-column one it mirrors.

    ``_radiation_col_minor_rrtmgp`` restates ``radiation_scheme_rrtmgp`` in
    the ``(nlev, ncols)`` layout, so the two must be changed together. This
    class is what enforces it: every published field and the gradient of a
    flux functional are compared between the default (column-minor) term and
    the same term solving per column.
    """

    NCOLS = 16
    COMPUTE_CRE = True

    def _inputs(self, **term_options):
        """Column-varying inputs; ``term_options`` rebuild the term with them."""
        from flax import nnx
        from jcm.physics.radiation import SURFACE_OPTICS_KEY
        from jcm.physics.radiation.rrtmgp import RRTMGPRadiation

        term, state, diagnostics, forcing = self._term_and_inputs()
        if term_options:
            term = RRTMGPRadiation(params=term.params.get_value(),
                                   compute_cre=self.COMPUTE_CRE, **term_options)
        term._lats = nnx.Variable(jnp.linspace(-60.0, 60.0, self.NCOLS))
        term._lons = nnx.Variable(jnp.linspace(0.0, 330.0, self.NCOLS))
        diagnostics, state = self._seed_aerosol_and_cloud(diagnostics, state)
        # Partial, column- and level-dependent cloud so the McICA draws differ
        # by column, and aerosol, ozone and methane that vary strongly with
        # height (the chemistry VMRs in ppmv, as ``ChemistryData`` holds
        # them) so a profile handed to the library upside down could not go
        # unnoticed. The surface albedo quartet has four distinct values that
        # vary by column, so a swapped band or direct/diffuse slot would show.
        clouds, aer, chem = (diagnostics[k] for k in ("clouds", "aerosol", "chemistry"))
        ramp = jnp.linspace(0.0, 1.0, self.NCOLS)[None, :]
        height = jnp.linspace(0.2, 1.8, self.NLEV)[:, None]    # TOA -> surface
        col = ramp[0]
        diagnostics = {
            **diagnostics,
            "clouds": clouds.copy(cloud_fraction=jnp.clip(
                clouds.cloud_fraction * 2.0 * ramp * height, 0.0, 1.0)),
            "aerosol": aer.copy(
                aod_sw_per_band=aer.aod_sw_per_band * height[None],
                aod_lw_per_band=aer.aod_lw_per_band * height[None]),
            "chemistry": chem.copy(
                ozone_vmr=jnp.broadcast_to(
                    8.0 * (2.0 - height), (self.NLEV, self.NCOLS)),
                methane_vmr=jnp.broadcast_to(
                    1.8 * (0.5 + height), (self.NLEV, self.NCOLS))),
            SURFACE_OPTICS_KEY: dict(
                albedo_vis=0.08 + 0.1 * col, albedo_nir=0.3 + 0.1 * col,
                emissivity=0.97 - 0.02 * col,
                albedo_vis_dir=0.05 + 0.1 * col, albedo_vis_dif=0.12 + 0.1 * col,
                albedo_nir_dir=0.25 + 0.1 * col, albedo_nir_dif=0.4 + 0.1 * col),
        }
        return term, state, diagnostics, forcing

    @staticmethod
    def _surface_first(state, diagnostics):
        """Reverse the vertical axis of every profile (surface first)."""
        import dataclasses

        nlev = state.temperature.shape[0]

        def flip(x):
            is_profile = (hasattr(x, "ndim") and x.ndim >= 2
                          and x.shape[-2] in (nlev, nlev + 1))
            return jnp.flip(x, axis=-2) if is_profile else x

        def flip_struct(v):
            if dataclasses.is_dataclass(v):
                return dataclasses.replace(v, **{
                    f.name: flip(getattr(v, f.name))
                    for f in dataclasses.fields(v)})
            return flip(v)

        state = state.copy(
            temperature=flip(state.temperature),
            specific_humidity=flip(state.specific_humidity),
            tracers={k: flip(v) for k, v in state.tracers.items()})
        return state, {k: flip_struct(v) for k, v in diagnostics.items()}

    @staticmethod
    def _per_column(term):
        """Give ``term`` the mesh facts that select the per-column solver."""
        # A column axis sharded over two CPU devices selects the per-column
        # solver (at 16 columns each device's 8 are one block of it).
        term._column_platform, term._column_shards = "cpu", 2
        return term

    def _solver_used(self, monkeypatch, term, state, diagnostics, forcing):
        from jcm.physics.radiation import rrtmgp as rrtmgp_module

        instance = rrtmgp_module._ensure_rrtmgp()
        seen = []
        for name in ("compute_heating_rate", "compute_heating_rate_zc"):
            real = getattr(instance, name)

            def spy(*args, _real=real, _name=name, **kwargs):
                seen.append(_name)
                return _real(*args, **kwargs)

            monkeypatch.setattr(instance, name, spy)
        out = term(state, diagnostics, forcing, None)
        return set(seen), out

    def test_default_options_use_the_column_minor_entry_point(self, monkeypatch):
        term, state, diagnostics, forcing = self._inputs()
        seen, _ = self._solver_used(monkeypatch, term, state, diagnostics, forcing)
        assert seen == {"compute_heating_rate_zc"}

    @pytest.mark.parametrize("options", [
        dict(gas_optics_mode="per_gpt", gpt_chunk=4, use_scan=False),
        dict(use_scan=False),
        dict(gpt_chunk=1),
    ])
    def test_other_placements_use_the_per_column_scheme(self, monkeypatch, options):
        from flax import nnx
        from jcm.physics.radiation.rrtmgp import RRTMGPRadiation

        term, state, diagnostics, forcing = self._inputs()
        twin = RRTMGPRadiation(params=term.params.get_value(), **options)
        twin._lats = nnx.Variable(term._lats.get_value())
        twin._lons = nnx.Variable(term._lons.get_value())
        seen, _ = self._solver_used(monkeypatch, twin, state, diagnostics, forcing)
        assert seen == {"compute_heating_rate"}

    def test_a_cpu_mesh_keeps_the_per_column_blocks(self, monkeypatch):
        term, state, diagnostics, forcing = self._inputs()
        seen, _ = self._solver_used(
            monkeypatch, self._per_column(term), state, diagnostics, forcing)
        assert seen == {"compute_heating_rate"}

    def test_prep_solve_post_composed_by_hand_equals_the_entry_point(
            self, monkeypatch):
        """``column_minor_prep`` -> ``column_minor_solve`` -> ``column_minor_post``.

        A run backend swaps only the solve and reuses the other two, so the
        three must compose to exactly what ``_radiation_col_minor_rrtmgp``
        returns, on the arguments the term itself passes it.
        """
        from jcm.physics.radiation import rrtmgp as rrtmgp_module

        real = rrtmgp_module._radiation_col_minor_rrtmgp
        calls = []

        def spy(*args, **kwargs):
            calls.append((args, kwargs))
            return real(*args, **kwargs)

        monkeypatch.setattr(rrtmgp_module, "_radiation_col_minor_rrtmgp", spy)
        term, state, diagnostics, forcing = self._inputs()
        with jax.disable_jit():
            term(state, diagnostics, forcing, None)
        assert calls
        args, kwargs = calls[0]
        want_tend, want_diag = real(*args, **kwargs)

        # Positions of ``base_seed`` (21) and ``compute_cre`` (22) in the
        # entry point's signature; the rest are the preparation's arguments.
        base_seed, compute_cre = args[21], args[22]
        prep = rrtmgp_module.column_minor_prep(
            *args[:21], *args[23:],
            base_seed=base_seed, solve_geometry=kwargs["solve_geometry"],
            mcica_score_gradient=kwargs["mcica_score_gradient"])
        out = rrtmgp_module.column_minor_solve(
            prep.lib_in, compute_cre=compute_cre,
            lw_solver=kwargs["lw_solver"], gpt_chunk=kwargs["gpt_chunk"],
            aerosol_free=kwargs.get("aerosol_free", False))
        # Post's surface/effective-radius arguments, by the entry point's names.
        names = list(inspect.signature(real).parameters)
        by_name = dict(zip(names, args))
        got_tend, got_diag = rrtmgp_module.column_minor_post(
            out, prep,
            *(by_name[k] for k in (
                "surface_albedo_vis", "surface_albedo_nir",
                "surface_emissivity", "surface_albedo_vis_dir",
                "surface_albedo_vis_dif", "surface_albedo_nir_dir",
                "surface_albedo_nir_dif", "r_eff_liq_um", "r_eff_ice_um")),
            compute_cre=compute_cre,
            aerosol_free=kwargs.get("aerosol_free", False))
        for got, want in ((got_tend, want_tend), (got_diag, want_diag)):
            for a, b in zip(jax.tree_util.tree_leaves(got),
                            jax.tree_util.tree_leaves(want)):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        assert float(jnp.abs(got_diag.toa_sw_up).max()) > 0.0

        # ``mcica_score_gradient`` adds the two pattern log-probabilities
        # and nothing else, so a backend whose solve does not take them is
        # handed the same keys as before unless it asks for the option.
        score_keys = {"cloud_log_probability_lw_per_gpt",
                      "cloud_log_probability_sw_per_gpt"}
        assert not kwargs["mcica_score_gradient"]
        assert not score_keys & set(prep.lib_in)
        scored = rrtmgp_module.column_minor_prep(
            *args[:21], *args[23:],
            base_seed=base_seed, solve_geometry=kwargs["solve_geometry"],
            mcica_score_gradient=True)
        assert set(scored.lib_in) == set(prep.lib_in) | score_keys
        for band in ("lw", "sw"):
            mask = scored.lib_in[f"cloud_mask_{band}_per_gpt"]
            log_p = scored.lib_in[f"cloud_log_probability_{band}_per_gpt"]
            # One value per g-point and column: ``(n_gpt, nc)`` against the
            # mask's ``(nlev, n_gpt, nc)``.
            assert log_p.shape == mask.shape[1:]
            assert log_p.dtype == jnp.float32
            assert np.all(np.isfinite(np.asarray(log_p)))
            assert np.all(np.asarray(log_p) <= 0.0)

    def test_every_field_matches_the_per_column_solver(self):
        """Every published field, the aerosol-free twins included."""
        import dataclasses

        term, state, diagnostics, forcing = self._inputs(aerosol_free_interval=1)
        tend, diag = term(state, diagnostics, forcing, None)
        tend_ref, diag_ref = self._per_column(term)(
            state, diagnostics, forcing, None)
        # Anti-vacuity: the twins are solved and differ from the all-sky
        # fluxes, so the comparison below covers them.
        rad = diag["radiation"]
        for name in ("toa_sw_up", "toa_lw_up", "toa_sw_up_clear", "toa_lw_up_clear"):
            noa = np.asarray(getattr(rad, f"{name}_noa"))
            assert np.all(noa > 0.0) or name.startswith("toa_sw"), name
            assert np.abs(noa - np.asarray(getattr(rad, name))).max() > 1e-3, name

        np.testing.assert_allclose(
            np.asarray(tend.temperature), np.asarray(tend_ref.temperature),
            rtol=2e-5, atol=1e-8)
        got, ref = diag["radiation"], diag_ref["radiation"]
        # The McICA draws are the same bits, so the sampled covers are equal.
        for name in ("total_cloud_cover", "total_cloud_cover_tau"):
            np.testing.assert_array_equal(
                np.asarray(getattr(got, name)), np.asarray(getattr(ref, name)),
                err_msg=name)
        assert 0.0 < float(jnp.mean(got.total_cloud_cover)) < 1.0
        for field in dataclasses.fields(ref):
            a = np.asarray(getattr(got, field.name))
            b = np.asarray(getattr(ref, field.name))
            assert a.shape == b.shape and a.dtype == b.dtype, field.name
            # Fluxes of several hundred W/m2 in float32; heating rates in K/s.
            np.testing.assert_allclose(
                a, b, rtol=2e-5,
                atol=1e-8 if "heating" in field.name else 2e-3,
                err_msg=field.name)
        got_c, ref_c = diag["clouds"], diag_ref["clouds"]
        for name in ("r_eff_liq", "r_eff_ice"):
            np.testing.assert_array_equal(
                np.asarray(getattr(got_c, name)), np.asarray(getattr(ref_c, name)))

    def test_surface_first_columns_match_the_per_column_solver(self):
        """Both solvers orient a surface-first host for the library alike."""
        term, state, diagnostics, forcing = self._inputs()
        state, diagnostics = self._surface_first(state, diagnostics)
        tend, diag = term(state, diagnostics, forcing, None)
        tend_ref, diag_ref = self._per_column(term)(
            state, diagnostics, forcing, None)
        np.testing.assert_allclose(
            np.asarray(tend.temperature), np.asarray(tend_ref.temperature),
            rtol=2e-5, atol=1e-8)
        for name in ("sw_flux_up", "lw_flux_down", "sw_flux_down_clear",
                     "toa_sw_up", "toa_lw_up", "surface_sw_down",
                     "total_cloud_cover"):
            np.testing.assert_allclose(
                np.asarray(getattr(diag["radiation"], name)),
                np.asarray(getattr(diag_ref["radiation"], name)),
                rtol=2e-5, atol=2e-3, err_msg=name)

    @pytest.mark.slow
    def test_gradients_match_the_per_column_solver(self):
        """The two solvers' gradients agree.

        Slow (~5 min, 2.8 GiB on a loaded host): the eager reverse pass of
        both solvers at the production placement, which the column-minor
        solver always is; one ``jacrev`` per solver covers both functionals.
        """
        term, state, diagnostics, forcing = self._inputs()

        weights = jnp.asarray(np.random.default_rng(0).uniform(
            0.5, 1.5, state.temperature.shape))

        def outputs(temp, q, cloud_fraction, term):
            s = state.replace(temperature=temp, specific_humidity=q)
            d = {**diagnostics, "clouds": diagnostics["clouds"].copy(
                cloud_fraction=cloud_fraction)}
            t_out, d_out = term(s, d, forcing, None)
            return t_out.temperature, d_out["radiation"]

        def functionals(*args):
            """Both losses at once, so each solver needs one reverse pass."""
            heat, rad = outputs(*args)
            fluxes = (jnp.sum(rad.toa_lw_up) + jnp.sum(rad.toa_sw_up)
                      + jnp.sum(rad.surface_sw_down) + jnp.sum(rad.surface_lw_down))
            heating = jnp.sum(weights * heat) * 86400.0
            return jnp.stack([fluxes, heating])

        args = (state.temperature, state.specific_humidity,
                diagnostics["clouds"].cloud_fraction)
        # Tolerances as a fraction of each gradient's largest entry, set by
        # what float32 resolves rather than by the solvers: a heating rate is
        # a difference of fluxes, and the in-cloud condensate is q / cf, so
        # those gradients cancel. The per-column solver's own cloud-fraction
        # gradient moves by 1e-2 of its largest entry between eager and
        # jitted execution, more than the two solvers differ under jit; for
        # a single column's boundary fluxes each solver matches a finite
        # difference of itself.
        tolerance = {
            ("fluxes", "temperature"): 2e-3,
            ("fluxes", "specific_humidity"): 2e-3,
            ("fluxes", "cloud_fraction"): 3e-2,
            ("heating", "temperature"): 3e-2,
            ("heating", "specific_humidity"): 3e-2,
            ("heating", "cloud_fraction"): 3e-2,
        }
        # ``jacrev`` of the two functionals: rows are (fluxes, heating).
        jac = jax.jacrev(functionals, argnums=(0, 1, 2))(*args, term)
        jac_ref = jax.jacrev(functionals, argnums=(0, 1, 2))(
            *args, self._per_column(term))
        for row, loss in enumerate(("fluxes", "heating")):
            for name, g, g_ref in zip(
                    ("temperature", "specific_humidity", "cloud_fraction"),
                    jac, jac_ref):
                g, g_ref = np.asarray(g[row]), np.asarray(g_ref[row])
                assert np.all(np.isfinite(g)), name
                scale = np.abs(g_ref).max()
                assert scale > 0.0, name
                np.testing.assert_allclose(
                    g, g_ref, rtol=0.0,
                    atol=tolerance[loss, name] * scale,
                    err_msg=f"{loss}: {name}")
                # Most entries agree far more closely than the worst one.
                close = np.abs(g - g_ref) <= 2e-3 * scale
                assert close.mean() > 0.9, (loss, name)

    @pytest.mark.parametrize("block", [4, None])
    def test_column_blocks_and_col_chunks_change_nothing(
            self, monkeypatch, block):
        term, state, diagnostics, forcing = self._inputs()
        tend_ref, diag_ref = term(state, diagnostics, forcing, None)
        if block is None:
            monkeypatch.setenv("JCM_RRTMGP_COL_CHUNKS", "2")
        else:
            term._column_block = block
        tend, diag = term(state, diagnostics, forcing, None)
        np.testing.assert_allclose(
            np.asarray(tend.temperature), np.asarray(tend_ref.temperature),
            rtol=2e-5, atol=1e-8)
        for name in ("toa_sw_up", "toa_lw_up", "surface_sw_down",
                     "lw_flux_down", "sw_flux_up_clear", "total_cloud_cover"):
            np.testing.assert_allclose(
                np.asarray(getattr(diag["radiation"], name)),
                np.asarray(getattr(diag_ref["radiation"], name)),
                rtol=2e-5, atol=2e-3, err_msg=name)

    def test_trailing_split_strides_blocks_across_devices(self):
        from jcm.physics.radiation.rrtmgp import (
            _merge_trailing_columns, _split_trailing_columns)

        # 12 columns on 2 devices (0..5 | 6..11), 3 steps of 2 per device:
        # (steps, devices, levels, B), the device axis kept apart for the vmap.
        x = jnp.arange(12.0)[None, :] + 100.0 * jnp.arange(5.0)[:, None]
        split = _split_trailing_columns(x, 2, 3)
        assert split.shape == (3, 2, 5, 2)
        np.testing.assert_array_equal(split[:, :, 0], [
            [[0, 1], [6, 7]], [[2, 3], [8, 9]], [[4, 5], [10, 11]]])
        np.testing.assert_array_equal(split[1, 1, 4], [408, 409])
        np.testing.assert_array_equal(_merge_trailing_columns(split, 2, 12), x)
        one = _split_trailing_columns(x, 1, 4)
        assert one.shape == (4, 5, 3)
        np.testing.assert_array_equal(one[1, 0], [3, 4, 5])
        np.testing.assert_array_equal(_merge_trailing_columns(one, 1, 12), x)
        np.testing.assert_array_equal(
            _merge_trailing_columns(_split_trailing_columns(x[0], 1, 4), 1, 12),
            x[0])

    def test_tpu_blocks_stay_128_lane_aligned(self):
        from jcm.physics.radiation.rrtmgp import TPU_COLUMN_STEPS, tpu_column_steps

        assert tpu_column_steps(18432) == TPU_COLUMN_STEPS    # T63
        assert tpu_column_steps(2048) == TPU_COLUMN_STEPS
        assert tpu_column_steps(16) == 1
        assert tpu_column_steps(384) == 1    # 3 x 128: halves are not aligned
        for ncols in (512, 2048, 4608, 18432, 73728):
            assert (ncols // tpu_column_steps(ncols)) % 128 == 0

    def test_tpu_program_has_no_gather_or_scatter(self, monkeypatch):
        """On TPU a gather or scatter runs on the vector unit, serially."""
        term, state, diagnostics, forcing = self._inputs()
        tend_ref, diag_ref = term(state, diagnostics, forcing, None)

        monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
        # 16 columns are one TPU block; force two to cover the block scan.
        monkeypatch.setenv("JCM_RRTMGP_COL_CHUNKS", "2")
        hlo = jax.jit(
            lambda s, d, f: term(s, d, f, None)
        ).lower(state, diagnostics, forcing).as_text()
        for op in ("gather", "scatter", "optimization_barrier"):
            assert f"stablehlo.{op}" not in hlo, op

        # The TPU table lookups are matmuls at float32 ``Precision.HIGHEST``;
        # executed on this host they reproduce the gathered lookups.
        tend, diag = term(state, diagnostics, forcing, None)
        np.testing.assert_allclose(
            np.asarray(tend.temperature), np.asarray(tend_ref.temperature),
            rtol=5e-5, atol=5e-6)
        for name in ("sw_heating_rate", "lw_heating_rate", "toa_sw_up",
                     "toa_lw_up", "surface_sw_down", "surface_lw_down",
                     "total_cloud_cover", "total_cloud_cover_tau"):
            np.testing.assert_allclose(
                np.asarray(getattr(diag["radiation"], name)),
                np.asarray(getattr(diag_ref["radiation"], name)),
                rtol=1e-4, atol=2e-3, err_msg=name)


def test_a_library_without_the_column_minor_solve_is_refused(monkeypatch):
    """A stale jax-rrtmgp (e.g. an old checkout on PYTHONPATH) fails loudly."""
    import re

    from jcm.physics.radiation import rrtmgp as rrtmgp_module

    class _LibraryBeforeColumnMinor:
        pass

    monkeypatch.setattr(rrtmgp_module, "_GLOBAL_RRTMGP_INSTANCE", None)
    monkeypatch.setattr(rrtmgp_module, "RRTMGP", _LibraryBeforeColumnMinor)
    with pytest.raises(RuntimeError, match=re.escape("jax-rrtmgp>=0.9.0")):
        rrtmgp_module._ensure_rrtmgp()
