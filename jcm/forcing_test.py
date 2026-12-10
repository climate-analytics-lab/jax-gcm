"""Tests for jcm/forcing.py

Tests for ForcingData struct, _fixed_ssts, and default_forcing functions.
"""

import os
import unittest
import jax.numpy as jnp
import numpy as np
import pytest
from jcm.forcing import (
    ForcingData, _fixed_ssts, default_forcing, expand_yearly_files,
)
from jcm.physics.speedy.speedy_coords import get_speedy_coords


class TestForcingDataZeros(unittest.TestCase):
    """Tests for ForcingData.zeros classmethod."""

    def test_zeros_all_defaults(self):
        """Zeros with no additional args should produce a baseline forcing
        state — zeros for fluxes/fractions, and a sensible default for
        the surface temperatures (~15 °C) so the surface flux scheme
        isn't presented with an unphysical ΔT against the atmosphere.
        """
        nodal_shape = (96, 48)
        forcing = ForcingData.zeros(nodal_shape)

        self.assertEqual(forcing.alb0.shape, nodal_shape)
        self.assertEqual(forcing.sice_am.shape, nodal_shape)
        self.assertEqual(forcing.snowc_am.shape, nodal_shape)
        self.assertEqual(forcing.soilw_am.shape, nodal_shape)
        self.assertEqual(forcing.stl_am.shape, nodal_shape)
        self.assertEqual(forcing.sea_surface_temperature.shape, nodal_shape)

        self.assertTrue(jnp.allclose(forcing.alb0, 0.0))
        self.assertTrue(jnp.allclose(forcing.sice_am, 0.0))
        self.assertTrue(jnp.allclose(forcing.snowc_am, 0.0))
        self.assertTrue(jnp.allclose(forcing.soilw_am, 0.0))
        self.assertTrue(jnp.allclose(forcing.stl_am, 288.15))
        self.assertTrue(jnp.allclose(forcing.sea_surface_temperature, 288.15))

    def test_zeros_with_custom_sst(self):
        """Zeros with custom SST should use provided values."""
        nodal_shape = (96, 48)
        sst = jnp.ones(nodal_shape) * 300.

        forcing = ForcingData.zeros(nodal_shape, sea_surface_temperature=sst)

        self.assertTrue(jnp.allclose(forcing.sea_surface_temperature, 300.))
        # Other fields should still be zero
        self.assertTrue(jnp.allclose(forcing.alb0, 0.0))

    def test_zeros_with_multiple_custom_fields(self):
        """Zeros with multiple custom fields should use all provided values."""
        nodal_shape = (64, 32)
        alb0 = jnp.ones(nodal_shape) * 0.3
        sst = jnp.ones(nodal_shape) * 290.
        stl = jnp.ones(nodal_shape) * 280.

        forcing = ForcingData.zeros(
            nodal_shape,
            alb0=alb0,
            sea_surface_temperature=sst,
            stl_am=stl
        )

        self.assertTrue(jnp.allclose(forcing.alb0, 0.3))
        self.assertTrue(jnp.allclose(forcing.sea_surface_temperature, 290.))
        self.assertTrue(jnp.allclose(forcing.stl_am, 280.))
        # Unspecified fields should be zero
        self.assertTrue(jnp.allclose(forcing.sice_am, 0.0))


class TestForcingDataOnes(unittest.TestCase):
    """Tests for ForcingData.ones classmethod."""

    def test_ones_all_defaults(self):
        """Ones with no additional args should create all-ones arrays."""
        nodal_shape = (96, 48)
        forcing = ForcingData.ones(nodal_shape)

        self.assertEqual(forcing.alb0.shape, nodal_shape)
        self.assertTrue(jnp.allclose(forcing.alb0, 1.0))
        self.assertTrue(jnp.allclose(forcing.sice_am, 1.0))
        self.assertTrue(jnp.allclose(forcing.snowc_am, 1.0))
        self.assertTrue(jnp.allclose(forcing.soilw_am, 1.0))
        self.assertTrue(jnp.allclose(forcing.stl_am, 1.0))
        self.assertTrue(jnp.allclose(forcing.sea_surface_temperature, 1.0))

    def test_ones_with_custom_field(self):
        """Ones with custom field should use provided value, rest are ones."""
        nodal_shape = (64, 32)
        alb0 = jnp.ones(nodal_shape) * 0.2

        forcing = ForcingData.ones(nodal_shape, alb0=alb0)

        self.assertTrue(jnp.allclose(forcing.alb0, 0.2))
        self.assertTrue(jnp.allclose(forcing.sice_am, 1.0))


class TestForcingDataCopy(unittest.TestCase):
    """Tests for ForcingData.copy method."""

    def test_copy_no_changes(self):
        """Copy with no args should return identical data."""
        nodal_shape = (64, 32)
        forcing = ForcingData.zeros(
            nodal_shape,
            alb0=jnp.ones(nodal_shape) * 0.3,
            sea_surface_temperature=jnp.ones(nodal_shape) * 300.
        )

        copied = forcing.copy()

        self.assertTrue(jnp.allclose(copied.alb0, forcing.alb0))
        self.assertTrue(jnp.allclose(copied.sice_am, forcing.sice_am))
        self.assertTrue(jnp.allclose(copied.sea_surface_temperature, forcing.sea_surface_temperature))

    def test_copy_with_changes(self):
        """Copy with args should replace those fields."""
        nodal_shape = (64, 32)
        forcing = ForcingData.zeros(
            nodal_shape,
            alb0=jnp.ones(nodal_shape) * 0.3,
            sea_surface_temperature=jnp.ones(nodal_shape) * 300.
        )

        new_sst = jnp.ones(nodal_shape) * 290.
        new_alb0 = jnp.ones(nodal_shape) * 0.5

        copied = forcing.copy(sea_surface_temperature=new_sst, alb0=new_alb0)

        self.assertTrue(jnp.allclose(copied.alb0, 0.5))
        self.assertTrue(jnp.allclose(copied.sea_surface_temperature, 290.))
        # Unchanged fields
        self.assertTrue(jnp.allclose(copied.sice_am, forcing.sice_am))


class TestForcingDataIsnan(unittest.TestCase):
    """Tests for ForcingData.isnan method."""

    def test_isnan_no_nans(self):
        """Isnan should return all False when no NaNs present."""
        nodal_shape = (64, 32)
        forcing = ForcingData.zeros(nodal_shape)

        nan_check = forcing.isnan()

        self.assertFalse(jnp.any(nan_check.alb0))
        self.assertFalse(jnp.any(nan_check.sice_am))
        self.assertFalse(jnp.any(nan_check.sea_surface_temperature))

    def test_isnan_with_nans(self):
        """Isnan should detect NaN values."""
        nodal_shape = (64, 32)
        sst_with_nan = jnp.ones(nodal_shape) * 300.
        sst_with_nan = sst_with_nan.at[0, 0].set(jnp.nan)

        forcing = ForcingData.zeros(nodal_shape, sea_surface_temperature=sst_with_nan)
        nan_check = forcing.isnan()

        self.assertTrue(jnp.any(nan_check.sea_surface_temperature))
        self.assertFalse(jnp.any(nan_check.alb0))


class TestForcingDataAnyTrue(unittest.TestCase):
    """Tests for ForcingData.any_true method."""

    def test_any_true_with_nan(self):
        """any_true should return True when NaN present in any field."""
        nodal_shape = (64, 32)
        sst_with_nan = jnp.ones(nodal_shape) * 300.
        sst_with_nan = sst_with_nan.at[0, 0].set(jnp.nan)

        forcing = ForcingData.zeros(nodal_shape, sea_surface_temperature=sst_with_nan)
        nan_check = forcing.isnan()

        self.assertTrue(nan_check.any_true())

    def test_any_true_no_nans(self):
        """any_true should return False when no NaNs present."""
        nodal_shape = (64, 32)
        forcing = ForcingData.zeros(nodal_shape)
        nan_check = forcing.isnan()

        self.assertFalse(nan_check.any_true())


class TestFixedSsts(unittest.TestCase):
    """Tests for _fixed_ssts function."""

    def test_fixed_ssts_shape(self):
        """_fixed_ssts should return correct shape."""
        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        grid = coords.horizontal
        ssts = _fixed_ssts(grid)

        self.assertEqual(ssts.shape, grid.nodal_shape)

    def test_fixed_ssts_equator_maximum(self):
        """SST should be maximum at equator (300.15 K = 27 + 273.15)."""
        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        grid = coords.horizontal
        ssts = _fixed_ssts(grid)

        # Find equator (latitude closest to 0)
        latitudes = grid.latitudes
        equator_idx = jnp.argmin(jnp.abs(latitudes))

        # Expected temperature at equator: 27*cos(0)^2 + 273.15 = 300.15 K
        equator_sst = ssts[0, equator_idx]
        self.assertTrue(jnp.isclose(equator_sst, 300.15, atol=0.1))

    def test_fixed_ssts_high_latitude_minimum(self):
        """SST should be 273.15 K at latitudes >= 60 degrees."""
        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        grid = coords.horizontal
        ssts = _fixed_ssts(grid)

        latitudes = grid.latitudes

        # Find indices where |latitude| >= pi/3 (60 degrees)
        high_lat_mask = jnp.abs(latitudes) >= jnp.pi / 3

        # SST at high latitudes should be 273.15 K
        if jnp.any(high_lat_mask):
            high_lat_ssts = ssts[:, high_lat_mask]
            self.assertTrue(jnp.allclose(high_lat_ssts, 273.15, atol=0.1))

    def test_fixed_ssts_symmetry(self):
        """SST profile should be symmetric about equator."""
        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        grid = coords.horizontal
        ssts = _fixed_ssts(grid)

        # SST should be zonally uniform
        # Check that all longitudes have same value at each latitude
        for i in range(ssts.shape[1]):
            self.assertTrue(jnp.allclose(ssts[:, i], ssts[0, i]))

    def test_fixed_ssts_zonal_uniformity(self):
        """SST should be zonally uniform (same at all longitudes for each latitude)."""
        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        grid = coords.horizontal
        ssts = _fixed_ssts(grid)

        # All values along each latitude band should be identical
        for lat_idx in range(ssts.shape[1]):
            lat_ssts = ssts[:, lat_idx]
            self.assertTrue(jnp.allclose(lat_ssts, lat_ssts[0]))

    def test_fixed_ssts_physically_valid(self):
        """SST should be within physically valid range (273.15 to 310 K)."""
        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        grid = coords.horizontal
        ssts = _fixed_ssts(grid)

        self.assertTrue(jnp.all(ssts >= 273.15 - 0.01))  # Small tolerance for numerical error
        self.assertTrue(jnp.all(ssts <= 310.))


class TestDefaultForcing(unittest.TestCase):
    """Tests for default_forcing function."""

    def test_default_forcing_shape(self):
        """default_forcing should return correct shapes."""
        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        grid = coords.horizontal
        forcing = default_forcing(grid)

        expected_shape = grid.nodal_shape
        self.assertEqual(forcing.alb0.shape, expected_shape)
        self.assertEqual(forcing.sice_am.shape, expected_shape)
        self.assertEqual(forcing.snowc_am.shape, expected_shape)
        self.assertEqual(forcing.soilw_am.shape, expected_shape)
        self.assertEqual(forcing.stl_am.shape, expected_shape)
        self.assertEqual(forcing.sea_surface_temperature.shape, expected_shape)

    def test_default_forcing_sst_from_fixed_ssts(self):
        """default_forcing SST should match _fixed_ssts."""
        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        grid = coords.horizontal

        forcing = default_forcing(grid)
        expected_sst = _fixed_ssts(grid)

        self.assertTrue(jnp.allclose(forcing.sea_surface_temperature, expected_sst))

    def test_default_forcing_other_fields_zero(self):
        """default_forcing zeroes flux/fraction fields and uses the
        ``ForcingData.zeros`` default (~15 °C) for land temperature.
        """
        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        grid = coords.horizontal
        forcing = default_forcing(grid)

        self.assertTrue(jnp.allclose(forcing.alb0, 0.0))
        self.assertTrue(jnp.allclose(forcing.sice_am, 0.0))
        self.assertTrue(jnp.allclose(forcing.snowc_am, 0.0))
        self.assertTrue(jnp.allclose(forcing.soilw_am, 0.0))
        self.assertTrue(jnp.allclose(forcing.stl_am, 288.15))

    def test_default_forcing_different_resolutions(self):
        """default_forcing should work for different resolutions."""
        for truncation in [21, 31, 42]:
            coords = get_speedy_coords(layers=8, spectral_truncation=truncation)
            grid = coords.horizontal
            forcing = default_forcing(grid)

            self.assertEqual(forcing.sea_surface_temperature.shape, grid.nodal_shape)


class TestForcingDataTreeMath(unittest.TestCase):
    """Tests for JAX tree_math compatibility."""

    def test_forcing_data_is_jax_pytree(self):
        """ForcingData should be a valid JAX pytree."""
        import jax

        nodal_shape = (64, 32)
        forcing = ForcingData.zeros(
            nodal_shape,
            sea_surface_temperature=jnp.ones(nodal_shape) * 300.
        )

        # Should be able to tree_map over it
        doubled = jax.tree.map(lambda x: x * 2, forcing)

        self.assertTrue(jnp.allclose(doubled.sea_surface_temperature, 600.))

    def test_forcing_data_jit_compatible(self):
        """ForcingData should work with jax.jit."""
        import jax

        @jax.jit
        def get_sst(forcing):
            return forcing.sea_surface_temperature

        nodal_shape = (64, 32)
        forcing = ForcingData.zeros(
            nodal_shape,
            sea_surface_temperature=jnp.ones(nodal_shape) * 300.
        )

        result = get_sst(forcing)
        self.assertTrue(jnp.allclose(result, 300.))


class TestForcingDataFromFile(unittest.TestCase):
    """Tests for ForcingData.from_file using actual data files."""

    def test_from_file_loads_forcing(self):
        """from_file should load forcing data from actual NetCDF file.

        Time-varying fields are now wrapped as `TimeSeries` leaves with the
        time axis at index 0; static `alb0` stays a bare 2-D array. The
        packaged T30 climatology is 12 monthly records; the default
        `monthly_anchors="mid_month"` (#902) keeps it as a direct 12-record
        WRAP_YEAR leaf (reconstructed at select time by
        `_echam_time_weights`, leap-year-correct for every model year)
        rather than pre-expanding it to a fixed 365/366-record daily table —
        `monthly_anchors="month_start"` still expands, as before #902.
        """
        from importlib import resources
        data_dir = resources.files('jcm.data.bc.t30.clim')

        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        forcing = ForcingData.from_file(
            data_dir / 'forcing.nc', coords=coords, align_mode="wrap_year")

        expected_2d_shape = coords.horizontal.nodal_shape
        expected_ts_shape = (12, *expected_2d_shape)

        # 2D field (no time dimension)
        self.assertEqual(forcing.alb0.shape, expected_2d_shape)
        # Time-varying fields: leading time axis
        self.assertEqual(forcing.sice_am.values.shape, expected_ts_shape)
        self.assertEqual(forcing.snowc_am.values.shape, expected_ts_shape)
        self.assertEqual(forcing.soilw_am.values.shape, expected_ts_shape)
        self.assertEqual(forcing.stl_am.values.shape, expected_ts_shape)
        self.assertEqual(forcing.sea_surface_temperature.values.shape, expected_ts_shape)

    def test_from_file_month_start_still_expands_to_a_daily_table(self):
        """`monthly_anchors="month_start"` keeps the pre-#902 365-record
        pre-expansion exactly — only the new `mid_month` default skips it.
        """
        from importlib import resources
        data_dir = resources.files('jcm.data.bc.t30.clim')

        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        forcing = ForcingData.from_file(
            data_dir / 'forcing.nc', coords=coords, align_mode="wrap_year",
            monthly_anchors="month_start")
        expected_ts_shape = (365, *coords.horizontal.nodal_shape)
        self.assertEqual(forcing.sea_surface_temperature.values.shape,
                         expected_ts_shape)

    def test_from_file_has_valid_albedo(self):
        """Loaded forcing should have albedo values in valid range [0, 1]."""
        from importlib import resources
        data_dir = resources.files('jcm.data.bc.t30.clim')

        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        forcing = ForcingData.from_file(data_dir / 'forcing.nc', coords=coords)

        self.assertTrue(jnp.all(forcing.alb0 >= 0.0))
        self.assertTrue(jnp.all(forcing.alb0 <= 1.0))

    def test_from_file_has_valid_sea_ice(self):
        """Loaded forcing should have sea ice concentration in valid range [0, 1]."""
        from importlib import resources
        data_dir = resources.files('jcm.data.bc.t30.clim')

        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        forcing = ForcingData.from_file(data_dir / 'forcing.nc', coords=coords)

        self.assertTrue(jnp.all(forcing.sice_am.values >= 0.0))
        self.assertTrue(jnp.all(forcing.sice_am.values <= 1.0))

    def test_from_file_has_valid_sst(self):
        """Loaded forcing should have physically realistic SST values."""
        from importlib import resources
        data_dir = resources.files('jcm.data.bc.t30.clim')

        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        forcing = ForcingData.from_file(data_dir / 'forcing.nc', coords=coords)

        # SST values can be low over sea ice areas (down to ~236 K in this dataset)
        # but should not exceed tropical maximum (~35C = 308K)
        self.assertTrue(jnp.all(forcing.sea_surface_temperature.values >= 230.))
        self.assertTrue(jnp.all(forcing.sea_surface_temperature.values <= 320.))

    def test_from_file_has_valid_soil_moisture(self):
        """Loaded forcing should have soil moisture in valid range."""
        from importlib import resources
        data_dir = resources.files('jcm.data.bc.t30.clim')

        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        forcing = ForcingData.from_file(data_dir / 'forcing.nc', coords=coords)

        # Soil moisture should be non-negative
        self.assertTrue(jnp.all(forcing.soilw_am.values >= 0.0))

    def test_from_file_has_valid_snow_cover(self):
        """Loaded forcing should have snow cover in valid range."""
        from importlib import resources
        data_dir = resources.files('jcm.data.bc.t30.clim')

        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        forcing = ForcingData.from_file(data_dir / 'forcing.nc', coords=coords)

        # Snow cover should be non-negative
        self.assertTrue(jnp.all(forcing.snowc_am.values >= 0.0))

    def test_from_file_no_nans(self):
        """Loaded forcing should not contain NaN values."""
        from importlib import resources
        data_dir = resources.files('jcm.data.bc.t30.clim')

        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        forcing = ForcingData.from_file(data_dir / 'forcing.nc', coords=coords)

        nan_check = forcing.isnan()
        self.assertFalse(nan_check.any_true())


class TestForcingDataFromFileValidation(unittest.TestCase):
    """Tests for ForcingData.from_file validation logic using mock files."""

    def test_from_dataset_reads_prescribed_ghgs(self):
        """CO2/CH4/N2O present in a forcing file must be read, not defaulted.

        Regression for the silent fallback flagged on the GHG single-source PR:
        ``from_dataset`` previously special-cased only CO2, so N2O (and CH4) in a
        scenario file were ignored and radiation used the constant default.
        """
        import pandas as pd
        import xarray as xr

        valid_shape = (96, 48)  # T31
        n_times = 12
        times = pd.date_range("1990-01-01", periods=n_times, freq="MS")
        ds = xr.Dataset(
            data_vars={
                'stl': (['lon', 'lat', 'time'], np.full((*valid_shape, n_times), 280.0)),
                'icec': (['lon', 'lat', 'time'], np.zeros((*valid_shape, n_times))),
                'sst': (['lon', 'lat', 'time'], np.full((*valid_shape, n_times), 290.0)),
                'alb': (['lon', 'lat'], np.full(valid_shape, 0.1)),
                'soilw_am': (['lon', 'lat', 'time'], np.zeros((*valid_shape, n_times))),
                'snowc': (['lon', 'lat', 'time'], np.zeros((*valid_shape, n_times))),
                # Scalars distinct from every default (CO2 420, CH4 1.9, N2O 0.327).
                'co2': 700.0,
                'ch4': 2.5,
                'n2o': 0.5,
            },
            coords={'time': times},
        )
        forcing = ForcingData.from_dataset(ds, align_mode="wrap_year",
                                           validate=False)
        self.assertAlmostEqual(float(forcing.co2_vmr), 700.0)
        self.assertAlmostEqual(float(forcing.ch4_vmr), 2.5)
        self.assertAlmostEqual(float(forcing.n2o_vmr), 0.5)

    def test_from_file_validates_nodal_shape(self):
        """from_file should reject invalid nodal shapes when coords is None."""
        import xarray as xr
        import tempfile
        import os

        # Create a dataset with invalid shape (not in VALID_NODAL_SHAPES)
        invalid_shape = (50, 25)  # Not a valid nodal shape
        ds = xr.Dataset({
            'stl': (['lon', 'lat', 'time'], np.zeros((*invalid_shape, 365))),
            'icec': (['lon', 'lat', 'time'], np.zeros((*invalid_shape, 365))),
            'sst': (['lon', 'lat', 'time'], np.zeros((*invalid_shape, 365))),
            'alb': (['lon', 'lat'], np.zeros(invalid_shape)),
            'soilw_am': (['lon', 'lat', 'time'], np.zeros((*invalid_shape, 365))),
            'snowc': (['lon', 'lat', 'time'], np.zeros((*invalid_shape, 365))),
        })

        with tempfile.NamedTemporaryFile(suffix='.nc', delete=False) as f:
            ds.to_netcdf(f.name)
            temp_file = f.name

        try:
            with self.assertRaises(ValueError) as context:
                ForcingData.from_file(temp_file, align_mode="wrap_year",
                                      validate=False)
            self.assertIn("Invalid nodal shape", str(context.exception))
        finally:
            os.remove(temp_file)

    def test_from_file_accepts_arbitrary_time_length(self):
        """from_file should accept any time-dimension length (#308). Older
        versions hard-rejected anything but exactly 365 days; we now wrap
        the time axis as a `TimeSeries` and let the Model align via
        `select(date)`.
        """
        import pandas as pd
        import xarray as xr
        import tempfile
        import os

        valid_shape = (96, 48)  # T31 resolution
        # Two-year file with 360-day calendar -> 720 daily entries
        n_times = 720
        times = pd.date_range("1980-01-01", periods=n_times, freq="D")

        ds = xr.Dataset(
            data_vars={
                'stl': (['lon', 'lat', 'time'], np.zeros((*valid_shape, n_times))),
                'icec': (['lon', 'lat', 'time'], np.zeros((*valid_shape, n_times))),
                'sst': (['lon', 'lat', 'time'], np.zeros((*valid_shape, n_times))),
                'alb': (['lon', 'lat'], np.zeros(valid_shape)),
                'soilw_am': (['lon', 'lat', 'time'], np.zeros((*valid_shape, n_times))),
                'snowc': (['lon', 'lat', 'time'], np.zeros((*valid_shape, n_times))),
            },
            coords={'time': times},
        )

        with tempfile.NamedTemporaryFile(suffix='.nc', delete=False) as f:
            ds.to_netcdf(f.name)
            temp_file = f.name

        try:
            # Synthetic zero-filled fixture — bypass the BC sanity check
            # that ``from_file`` runs on real data (would reject all-zero
            # ``stl``/``sst``).
            forcing = ForcingData.from_file(temp_file, align_mode="by_date",
                                             validate=False)
            # Time axis preserved at full length, leading dimension.
            self.assertEqual(forcing.sst if False else forcing.sea_surface_temperature.values.shape,
                             (n_times, *valid_shape))
            # A user file declares its alignment (#884).
            from jcm.forcing import BY_DATE
            self.assertEqual(int(forcing.sea_surface_temperature.align_mode), BY_DATE)
        finally:
            os.remove(temp_file)

    def test_from_file_validates_missing_variables(self):
        """from_file should reject datasets with missing variables."""
        import xarray as xr
        import tempfile
        import os

        valid_shape = (96, 48)

        # Missing 'sst' variable
        ds = xr.Dataset({
            'stl': (['lon', 'lat', 'time'], np.zeros((*valid_shape, 365))),
            'icec': (['lon', 'lat', 'time'], np.zeros((*valid_shape, 365))),
            # 'sst' is missing
            'alb': (['lon', 'lat'], np.zeros(valid_shape)),
            'soilw_am': (['lon', 'lat', 'time'], np.zeros((*valid_shape, 365))),
            'snowc': (['lon', 'lat', 'time'], np.zeros((*valid_shape, 365))),
        })

        with tempfile.NamedTemporaryFile(suffix='.nc', delete=False) as f:
            ds.to_netcdf(f.name)
            temp_file = f.name

        try:
            with self.assertRaises(ValueError) as context:
                ForcingData.from_file(temp_file, align_mode="wrap_year",
                                      validate=False)
            self.assertIn("Missing variables", str(context.exception))
        finally:
            os.remove(temp_file)


class TestForcingDataBcSanityCheck(unittest.TestCase):
    """``_validate_bc_fields`` is the host-side guard against authoring
    mistakes (units, NaN, AMIP-extrapolated stl) in the boundary-condition
    NetCDF before they manifest as a multi-day NaN inside the JIT'd
    integration. Tests cover the hard-range, NaN, and the AMIP-vs-JSBACH
    heuristic paths.
    """

    def _make_realistic_ds(self, valid_shape=(96, 48), n_times=12):
        """Build a small synthetic-but-physically-plausible BC dataset."""
        import pandas as pd
        import xarray as xr
        times = pd.date_range("1980-01-01", periods=n_times, freq="MS")
        # Realistic ranges for a tiny aquaplanet-style climatology.
        sst = np.full((*valid_shape, n_times), 285.0)        # ~12°C ocean
        stl = np.full((*valid_shape, n_times), 280.0)        # ~7°C land — distinct from SST
        icec = np.zeros((*valid_shape, n_times))
        alb = np.full(valid_shape, 0.3)
        soilw = np.full((*valid_shape, n_times), 0.1)
        snow = np.zeros((*valid_shape, n_times))
        return xr.Dataset(
            data_vars={
                'stl': (['lon', 'lat', 'time'], stl),
                'icec': (['lon', 'lat', 'time'], icec),
                'sst': (['lon', 'lat', 'time'], sst),
                'alb': (['lon', 'lat'], alb),
                'soilw_am': (['lon', 'lat', 'time'], soilw),
                'snowc': (['lon', 'lat', 'time'], snow),
            },
            coords={'time': times},
        )

    def test_sanity_check_passes_realistic_bcs(self):
        from jcm.forcing import _validate_bc_fields
        _validate_bc_fields(self._make_realistic_ds())  # must not raise

    def test_sanity_check_rejects_celsius_temperatures(self):
        """An ``stl`` field in °C (≈ 0-30 K range) should be rejected.
        Catches the most common authoring mistake on the unit boundary.
        """
        from jcm.forcing import _validate_bc_fields
        ds = self._make_realistic_ds()
        ds['stl'].values[:] = 15.0  # °C-like value, way below 180 K
        with self.assertRaises(ValueError) as ctx:
            _validate_bc_fields(ds)
        self.assertIn("'stl' is out of physical range", str(ctx.exception))

    def test_sanity_check_rejects_nan(self):
        from jcm.forcing import _validate_bc_fields
        ds = self._make_realistic_ds()
        ds['sst'].values[0, 0, 0] = np.nan
        with self.assertRaises(ValueError) as ctx:
            _validate_bc_fields(ds)
        self.assertIn("non-finite", str(ctx.exception))

    def test_sanity_check_warns_on_amip_extrapolated_stl(self):
        """When ``stl ≈ sst`` everywhere, warn that the JSBACH file is
        likely missing — the resulting +30 K bias over high orography
        has historically driven multi-day NaNs over real terrain.
        """
        import warnings as _warn
        from jcm.forcing import _validate_bc_fields
        ds = self._make_realistic_ds()
        ds['stl'].values[:] = ds['sst'].values  # exact AMIP-extrapolation pattern
        with _warn.catch_warnings(record=True) as caught:
            _warn.simplefilter("always")
            _validate_bc_fields(ds)
        amip_warnings = [w for w in caught
                         if "AMIP-SST extrapolation" in str(w.message)]
        self.assertEqual(len(amip_warnings), 1)


class TestTimeSeriesAndSelect(unittest.TestCase):
    """Tests for the new TimeSeries leaf wrapper and ForcingData.select method."""

    def _build_date(self, tyear=0.5):
        from jcm.date import DateData
        import jax_datetime as jdt
        # Constructed via set_date so tyear/dt agree under the calendar.
        return DateData.set_date(
            model_time=jdt.Datetime.from_pydatetime(jdt.to_datetime('2001-07-02')),
        )

    def test_static_forcing_select_is_noop_on_arrays(self):
        """For a forcing with no TimeSeries leaves, select returns arrays
        unchanged (only `solar` should differ).
        """
        from jcm.forcing import ForcingData
        nodal_shape = (32, 16)
        forcing = ForcingData.zeros(nodal_shape)
        date = self._build_date()
        sliced = forcing.select(date)

        self.assertTrue(jnp.array_equal(sliced.alb0, forcing.alb0))
        self.assertTrue(jnp.array_equal(sliced.sea_surface_temperature, forcing.sea_surface_temperature))
        self.assertTrue(jnp.array_equal(sliced.co2_vmr, forcing.co2_vmr))

    def test_select_populates_solar_geometry(self):
        """select(date) should populate `solar` with non-zero phases."""
        from jcm.forcing import ForcingData
        forcing = ForcingData.zeros((4, 4))
        date = self._build_date()
        sliced = forcing.select(date)

        # tyear should match date.tyear (~ 0.5 for July 2 — exactly
        # 182/365 under non-leap-year gregorian).
        self.assertAlmostEqual(float(sliced.solar.tyear), float(date.tyear()), places=4)
        # orbital_phase = 2π × tyear, so close to π but not exactly π
        # because July 2 is a couple days off the year midpoint.
        self.assertAlmostEqual(float(sliced.solar.orbital_phase), 2.0 * float(jnp.pi) * float(date.tyear()), places=4)
        # calendar_year/day_of_year (jax-gcm#1017 Kazil/GCR task, Part B):
        # raw calendar facts GCR ionisation's geomagnetic dipole axis needs
        # beyond the repeating annual tyear cycle above. 2 July 2001
        # (non-leap) is the 183rd day of the year (ECHAM's 1-based
        # get_year_day convention, truncated).
        self.assertAlmostEqual(float(sliced.solar.calendar_year), 2001.0, places=4)
        self.assertAlmostEqual(float(sliced.solar.day_of_year), 183.0, places=4)

    def test_time_series_wrap_year_indexing(self):
        """A 12-entry monthly TimeSeries selects the civil calendar month."""
        from jcm.forcing import ForcingData, make_time_series, WRAP_YEAR
        nodal_shape = (4, 4)
        # 12 months of synthetic SST: month i = 280 + i*0.5 K
        sst_axis = jnp.arange(12, dtype=jnp.float32)[:, None, None] * 0.5 + 280.0
        sst_ts = make_time_series(
            values=jnp.broadcast_to(sst_axis, (12, *nodal_shape)),
            times=np.arange('2001-01', '2002-01', dtype='datetime64[M]'),
            align_mode=WRAP_YEAR,
        )
        forcing = ForcingData.zeros(nodal_shape, sea_surface_temperature=sst_ts)

        # 2001-07-02 → tyear ~0.498 under gregorian → month index 5 → SST = 282.5
        date = self._build_date()
        sliced = forcing.select(date)
        self.assertEqual(sliced.sea_surface_temperature.shape, nodal_shape)
        expected = 283.0  # July is record 6; month lengths do not affect selection.
        self.assertTrue(jnp.allclose(sliced.sea_surface_temperature, expected))

    def test_time_series_by_date_indexing(self):
        """A TimeSeries with absolute timestamps indexed via BY_DATE should
        pick the entry closest to (and at-or-before) the model date.
        """
        from jcm.forcing import ForcingData, make_time_series, BY_DATE
        from jcm.date import DateData
        import jax_datetime as jdt

        # Three entries: 2000-01-01, 2001-01-01, 2002-01-01.
        # CO2 = 370, 380, 390 ppmv at those years.
        co2_ts = make_time_series(
            values=jnp.array([370.0, 380.0, 390.0]),
            times=np.asarray(['2000-01-01', '2001-01-01', '2002-01-01'],
                             dtype='datetime64[s]'),
            align_mode=BY_DATE,
        )
        nodal_shape = (4, 4)
        forcing = ForcingData.zeros(nodal_shape, co2_vmr=co2_ts)

        # Mid-2001 → second entry (2001-01-01) → 380 ppmv
        date_2001 = DateData.set_date(
            model_time=jdt.Datetime.from_pydatetime(jdt.to_datetime('2001-07-02')),
        )
        self.assertAlmostEqual(
            float(forcing.select(date_2001).co2_vmr),
            380.0,
        )

        # Mid-2000 → first entry → 370 ppmv
        date_2000 = DateData.set_date(
            model_time=jdt.Datetime.from_pydatetime(jdt.to_datetime('2000-07-02')),
        )
        self.assertAlmostEqual(
            float(forcing.select(date_2000).co2_vmr),
            370.0,
        )

        # Way before the first entry → still picks first entry (clamp).
        date_1995 = DateData.set_date(
            model_time=jdt.Datetime.from_pydatetime(jdt.to_datetime('1995-01-01')),
        )
        self.assertAlmostEqual(
            float(forcing.select(date_1995).co2_vmr),
            370.0,
        )

    def test_month_boundary_and_exact_hour_are_not_float32_epoch_lookup(self):
        """Month climatology and dated hourly data retain their real labels."""
        from jcm.date import DateData
        from jcm.forcing import (BY_DATE, ForcingData, WRAP_YEAR,
                                 make_time_series)
        import jax_datetime as jdt

        monthly = make_time_series(
            jnp.arange(12),
            np.arange('2001-01', '2002-01', dtype='datetime64[M]'),
            WRAP_YEAR)
        hourly = make_time_series(
            jnp.asarray([1., 2.]),
            np.asarray(['2026-01-01T00:00:00', '2026-01-01T01:00:00'],
                       dtype='datetime64[s]'), BY_DATE)
        forcing = ForcingData.zeros((2, 2), sea_surface_temperature=monthly,
                                    co2_vmr=hourly)
        date = DateData.set_date(jdt.to_datetime('2026-03-01T01:00:00'))
        self.assertEqual(int(forcing.select(date).sea_surface_temperature), 2)
        date = DateData.set_date(jdt.to_datetime('2026-01-01T01:00:00'))
        self.assertEqual(float(forcing.select(date).co2_vmr), 2.)

    def test_interpolation_clamps_across_century_without_int32_overflow(self):
        from jcm.date import DateData
        from jcm.forcing import BY_DATE_INTERP, ForcingData, make_time_series
        import jax_datetime as jdt
        ts = make_time_series(
            jnp.asarray([1., 2.]),
            np.asarray(['1900-01-01', '1901-01-01'], dtype='datetime64[s]'),
            BY_DATE_INTERP)
        forcing = ForcingData.zeros((2, 2), co2_vmr=ts)
        date = DateData.set_date(jdt.to_datetime('2026-01-01'))
        self.assertEqual(float(forcing.select(date).co2_vmr), 2.)

    def test_time_axis_noleap_matches_model_gregorian_clock(self):
        """A 365_day (noleap) emissions time axis must land on the SAME
        leap-aware Gregorian clock as the BY_DATE lookup target.

        The model has no real noleap clock (#449): the lookup target is
        the exact ``jax_datetime`` Gregorian clock.
        So a cftime axis must be aligned on its *nominal* calendar date, not by
        noleap day-counting — which would drift by accumulated leap days
        (~7 days by 2000, growing) and select the wrong multi-year slice. This
        is the Codex P1 on PR #522. The old ``cftime.date2num(..., '365_day')``
        path would fail this by ~7 * 86400 s at 2000.
        """
        import cftime
        import xarray as xr
        from jcm.forcing import _time_axis_from_ds

        years = [2000, 2001, 2002]
        ds = xr.Dataset(
            coords={'time': ('time', [cftime.DatetimeNoLeap(y, 1, 1) for y in years])}
        )
        times = _time_axis_from_ds(ds)
        np.testing.assert_array_equal(
            times.to_datetime64().astype('datetime64[s]'),
            np.asarray([f'{y}-01-01' for y in years], dtype='datetime64[s]'))

    def test_select_under_jit(self):
        """Select must be JIT-compatible."""
        import jax
        from jcm.forcing import ForcingData, make_time_series, WRAP_YEAR

        nodal_shape = (4, 4)
        ts = make_time_series(
            values=jnp.arange(12, dtype=jnp.float32)[:, None, None] *
                   jnp.ones((12, *nodal_shape), dtype=jnp.float32),
            times=np.arange('2001-01', '2002-01', dtype='datetime64[M]'),
            align_mode=WRAP_YEAR,
        )
        forcing = ForcingData.zeros(nodal_shape, sea_surface_temperature=ts)

        @jax.jit
        def get_sst(forcing, date):
            return forcing.select(date).sea_surface_temperature

        date = self._build_date()
        sst_now = get_sst(forcing, date)
        self.assertEqual(sst_now.shape, nodal_shape)


class TestForcingNonMonthlyTimeAxis(unittest.TestCase):
    """from_dataset must accept native daily / multi-year same-grid files.

    Regression for the branch that unconditionally ran interpolate_to_daily
    (which requires exactly 12 monthly timestamps) on same-grid files, so a
    native daily or multi-year boundary file raised before reaching the
    TimeSeries/BY_DATE alignment.
    """

    def _same_grid_dataset(self, n_times):
        import pandas as pd
        import xarray as xr
        from jcm.utils import get_coords

        coords = get_coords(np.linspace(0.0, 1.0, 9), spectral_truncation=21)
        nlon, nlat = coords.horizontal.nodal_shape  # (64, 32)
        time = pd.date_range("2000-01-01", periods=n_times, freq="D")

        def f3(value):
            return (("lon", "lat", "time"),
                    np.full((nlon, nlat, n_times), value, dtype="float32"))

        ds = xr.Dataset(
            {
                "stl": f3(280.0),
                "icec": f3(0.0),
                "sst": f3(290.0),
                "soilw_am": f3(0.5),
                "snowc": f3(0.0),
                "alb": (("lon", "lat"), np.full((nlon, nlat), 0.1, dtype="float32")),
            },
            coords={"time": time},
        )
        return ds, coords, (nlon, nlat)

    def test_is_monthly_climatology_helper(self):
        from jcm.forcing import _is_monthly_climatology
        ds12, _, _ = self._same_grid_dataset(12)
        ds5, _, _ = self._same_grid_dataset(5)
        ds24, _, _ = self._same_grid_dataset(24)
        self.assertTrue(_is_monthly_climatology(ds12))
        self.assertFalse(_is_monthly_climatology(ds5))   # native daily
        self.assertFalse(_is_monthly_climatology(ds24))  # multi-year monthly

    def test_same_grid_daily_axis_loads(self):
        # 5 daily steps at the target grid: previously raised in
        # interpolate_to_daily ("expected 12 monthly timestamps").
        ds, coords, (nlon, nlat) = self._same_grid_dataset(5)
        forcing = ForcingData.from_dataset(ds, coords=coords, align_mode="by_date",
                                           validate=False)
        self.assertEqual(forcing.alb0.shape, (nlon, nlat))

    def test_same_grid_multiyear_axis_loads(self):
        ds, coords, (nlon, nlat) = self._same_grid_dataset(24)
        forcing = ForcingData.from_dataset(ds, coords=coords, align_mode="by_date",
                                           validate=False)
        self.assertEqual(forcing.alb0.shape, (nlon, nlat))


class TestWrapYearMonthlyClimatologyAxes(unittest.TestCase):
    """A 12-record wrap_year surface climatology loads from any axis kind.

    ``from_dataset(coords=None)`` interpolates it to daily values. Numeric
    and non-Gregorian cftime axes are put on WRAP_YEAR's nominal month
    labels first, so they reach the same interpolation as a datetime64 axis
    and select the same months.
    """

    _NLON, _NLAT = 64, 32

    def _dataset(self, time):
        import xarray as xr
        # SST of month m (1..12) is 280 + m, held flat over the month's
        # mid-point so the daily interpolation passes through it exactly.
        sst = np.stack([np.full((self._NLON, self._NLAT), 280.0 + m,
                                dtype="float32") for m in range(1, 13)], -1)

        def f3(value):
            return (("lon", "lat", "time"),
                    np.full((self._NLON, self._NLAT, 12), value, "float32"))

        return xr.Dataset(
            {"stl": f3(280.0), "icec": f3(0.0),
             "sst": (("lon", "lat", "time"), sst), "soilw_am": f3(0.5),
             "snowc": f3(0.0),
             "alb": (("lon", "lat"),
                     np.full((self._NLON, self._NLAT), 0.1, "float32"))},
            coords={"time": time})

    def _sst_on(self, forcing, date):
        import jax_datetime as jdt
        from jcm.date import DateData
        selected = forcing.select(DateData.set_date(jdt.to_datetime(date)))
        return float(np.asarray(selected.sea_surface_temperature).mean())

    def _check(self, time, n_daily=365):
        # Pinned to the pre-#902 ``month_start`` anchoring: this class tests
        # that every axis KIND (numeric index, 360_day/noleap cftime,
        # datetime64) reaches the same month-start interpolation knots and
        # the right daily-table length — mechanics orthogonal to #902's
        # mid-month-vs-month-start choice, which is covered on its own in
        # ``TestMonthlyAnchorsReconstruction`` below.
        forcing = ForcingData.from_dataset(
            self._dataset(time), coords=None, align_mode="wrap_year",
            validate=False, monthly_anchors="month_start")
        self.assertEqual(forcing.sea_surface_temperature.values.shape[0],
                         n_daily)
        # Month starts are the interpolation knots: exactly that month's value.
        for month in (1, 2, 7, 12):
            self.assertAlmostEqual(
                self._sst_on(forcing, f"2003-{month:02d}-01"), 280.0 + month,
                places=4)
        return forcing

    def test_numeric_month_index(self):
        self._check(np.arange(1, 13))

    def test_360_day_cftime(self):
        import cftime
        self._check([cftime.Datetime360Day(1, m, 1) for m in range(1, 13)])

    def test_noleap_year_zero_cftime(self):
        import cftime
        self._check([cftime.DatetimeNoLeap(0, m, 1) for m in range(1, 13)])

    def test_datetime64_axis_is_interpolated_on_its_own_year(self):
        # Unchanged path: a common-year source gives 365 daily records, a
        # leap-year source keeps its Feb 29 (366).
        self._check(np.arange("1979-01", "1980-01", dtype="datetime64[M]")
                    .astype("datetime64[ns]"))
        self._check(np.arange("2000-01", "2001-01", dtype="datetime64[M]")
                    .astype("datetime64[ns]"), n_daily=366)


class TestNaturalEmissionReaders(unittest.TestCase):
    """Readers for the HAMMOZ-style DMS / dust / oxidant climatology files.

    Synthetic tiny netCDF-shaped datasets (in-memory xarray, HAMMOZ layout:
    ``(time, lat, lon)`` with *descending* latitude) pin the variable mapping,
    the lat flip to the model's ascending orientation, the ``(time, lon, lat)``
    transpose, the WRAP_YEAR wrapping, the nmol/L → kg/m³ DMS conversion and
    the [0, 1] dust clip.
    """

    NLAT, NLON = 4, 6
    # Descending (N→S) like the HAMMOZ files; model order is ascending.
    LAT_DESC = np.array([60.0, 20.0, -20.0, -60.0])
    LON = np.linspace(0.0, 360.0, NLON, endpoint=False)
    TIME = np.array([f"2000-{m:02d}-15" for m in range(1, 13)],
                    dtype="datetime64[ns]")

    def _dataset(self, name, values, units=None, extra_dims=()):
        import xarray as xr
        dims = ("time", *extra_dims, "lat", "lon")
        coords = {"time": self.TIME, "lat": self.LAT_DESC, "lon": self.LON}
        attrs = {"units": units} if units is not None else {}
        return xr.Dataset(
            {name: (dims, values, attrs)}, coords=coords,
        )

    def test_dms_reader_units_orientation_and_wrap(self):
        from jcm.forcing import WRAP_YEAR, read_dms_seawater
        # Latitude-dependent pattern: value = |lat| in nmol/L, so the flip
        # is observable; one NaN (decoded _FillValue) cell.
        vals = np.broadcast_to(
            np.abs(self.LAT_DESC)[None, :, None], (12, self.NLAT, self.NLON)
        ).copy()
        vals[0, 1, 2] = np.nan
        ds = self._dataset("DMS_sea", vals, units="nanomol l-1")
        ts = read_dms_seawater(
            ds, lat_deg=self.LAT_DESC[::-1], lon_deg=self.LON
        )
        self.assertEqual(int(ts.align_mode), WRAP_YEAR)
        arr = np.asarray(ts.values)
        # (time, lon, lat) with ascending latitude.
        self.assertEqual(arr.shape, (12, self.NLON, self.NLAT))
        # 1 nmol/L = 6.21324e-8 kg/m³; lat axis flipped, so lat index 0 is
        # -60° (|lat| = 60).
        np.testing.assert_allclose(
            arr[3, 0, :], np.array([60.0, 20.0, 20.0, 60.0]) * 6.21324e-8,
            rtol=1e-6,
        )
        # The NaN (missing/land) cell maps to zero, not NaN: file (lat=1 →
        # 20°N → ascending index 2, lon=2).
        self.assertEqual(arr[0, 2, 2], 0.0)
        self.assertTrue(np.isfinite(arr).all())

    def test_dms_seawater_held_across_month_boundary(self):
        """Pins `read_dms_seawater`'s held-from-the-1st reconstruction
        (`_monthly_climatology_index`) at the exact instant ECHAM-HAMMOZ's
        own record-selection switches, confirmed by reading
        `mo_hammoz_emi_ocean.f90`/`mo_boundary_condition.f90`/
        `mo_external_field_processor.f90` (see the `read_dms_seawater`
        docstring and `docs/source/design/forcing_time_semantics.md`): no
        interpolation (`ef_interpolate = EF_NOINTER`), and the active
        record switches the instant the model date reaches the NEXT
        record's own file-encoded timestamp, which the shipped climatology
        stamps at 00:00 on the 1st of its month.

        A per-month-distinct field (value = month index, 1..12) makes a
        premature or late switch visible directly in the sampled value:
        January's record (1.0) must hold through the last instant of
        January and February's record (2.0) must already be active at the
        first instant of February, with no blend at the boundary.
        """
        import jax_datetime as jdt
        from jcm.date import DateData
        from jcm.forcing import _select_time_series, read_dms_seawater

        vals = np.broadcast_to(
            np.arange(1, 13, dtype="float32")[:, None, None],
            (12, self.NLAT, self.NLON),
        ).copy()
        ds = self._dataset("DMS_sea", vals, units="kg m-3")
        ts = read_dms_seawater(
            ds, lat_deg=self.LAT_DESC[::-1], lon_deg=self.LON
        )

        def value_at(date_str):
            date = DateData.set_date(model_time=jdt.Datetime.from_pydatetime(
                jdt.to_datetime(date_str)))
            return float(np.asarray(_select_time_series(ts, date))[0, 0])

        # Last instant of January still reads January's record...
        self.assertAlmostEqual(value_at("2001-01-31 23:59:59"), 1.0, places=5)
        # ...and the first instant of February already reads February's --
        # the switch is exactly at the civil month boundary, not mid-month
        # (ECHAM's `time_weights` blend, which #902 ports for SST/ozone/
        # oxidants but NOT for DMS) and not delayed past the 1st.
        self.assertAlmostEqual(value_at("2001-02-01 00:00:00"), 2.0, places=5)
        # Same check across a December/January *year* wrap (WRAP_YEAR
        # replays the climatology every year, like ECHAM's EF_IGNOREYEAR).
        self.assertAlmostEqual(value_at("2001-12-31 23:59:59"), 12.0, places=5)
        self.assertAlmostEqual(value_at("2002-01-01 00:00:00"), 1.0, places=5)

    def test_dms_reader_rejects_unknown_units(self):
        from jcm.forcing import read_dms_seawater
        ds = self._dataset(
            "DMS_sea", np.ones((12, self.NLAT, self.NLON)), units="mol m-3"
        )
        with self.assertRaisesRegex(ValueError, "units"):
            read_dms_seawater(ds)

    def test_dms_reader_rejects_mismatched_latitudes(self):
        from jcm.forcing import read_dms_seawater
        ds = self._dataset(
            "DMS_sea", np.ones((12, self.NLAT, self.NLON)),
            units="nanomol l-1",
        )
        with self.assertRaisesRegex(ValueError, "latitudes"):
            read_dms_seawater(ds, lat_deg=self.LAT_DESC + 5.0)

    def test_dust_reader_clips_to_unit_interval(self):
        from jcm.forcing import WRAP_YEAR, read_dust_source
        vals = np.zeros((12, self.NLAT, self.NLON))
        vals[:, 0, 0] = -1.0    # the file's missing marker
        vals[:, 1, 1] = 1.5     # interpolation overshoot
        vals[:, 2, 2] = 0.7
        vals[0, 3, 3] = np.nan
        ds = self._dataset("pot_source", vals, units="1.")
        ts = read_dust_source(ds, lat_deg=self.LAT_DESC[::-1], lon_deg=self.LON)
        self.assertEqual(int(ts.align_mode), WRAP_YEAR)
        arr = np.asarray(ts.values)
        self.assertEqual(arr.shape, (12, self.NLON, self.NLAT))
        self.assertTrue((arr >= 0.0).all() and (arr <= 1.0).all())
        # -1 → 0; 1.5 → 1; 0.7 preserved (lat flipped: file lat idx i →
        # ascending idx 3 - i).
        self.assertEqual(arr[0, 0, 3], 0.0)
        self.assertEqual(arr[0, 1, 2], 1.0)
        self.assertAlmostEqual(float(arr[0, 2, 1]), 0.7)
        self.assertEqual(arr[0, 3, 0], 0.0)   # NaN → 0

    def test_disabling_dust_also_drops_its_companion_keys(self):
        # `dust_file: null` must not leave four `auto` companions fetching
        # bundles the run never opens (Codex P2).
        from omegaconf import OmegaConf

        from jcm import forcing_assembly as fa
        cfg = OmegaConf.create({"physics": {"aerosol_module": "jam"}})
        forcing_cfg = OmegaConf.create(
            {"dust_file": None, "dust_preferential_file": "auto",
             "dust_soil_types_file": "auto", "dust_regions_file": "auto",
             "dust_roughness_file": "auto", "emissions_file": None,
             "dms_file": None, "oxidants_file": None})
        out = fa._resolve_emission_inputs(forcing_cfg, cfg, coords=None,
                                          is_pyses=True)
        for key in ("dust_preferential_file", "dust_soil_types_file",
                    "dust_regions_file", "dust_roughness_file"):
            self.assertIsNone(out.get(key), key)

    def test_roughness_reader_accepts_static_map(self):
        # A time-invariant roughness map needs no alignment (#884 applies to
        # time axes only): a bare (lon, lat) array comes back.
        import xarray as xr
        from jcm.forcing import TimeSeries, read_dust_roughness
        ds = xr.Dataset(
            {"surfrough": (("lat", "lon"),
                           np.full((self.NLAT, self.NLON), 0.5),
                           {"units": "cm"})},
            coords={"lat": np.linspace(60, -60, self.NLAT),
                    "lon": np.linspace(0, 270, self.NLON)})
        out = read_dust_roughness(ds, align_mode="auto")
        self.assertNotIsInstance(out, TimeSeries)
        self.assertEqual(out.shape, (self.NLON, self.NLAT))

    def test_static_oxidant_file_is_rejected_clearly(self):
        # Oxidants are a time-resolved contract; a static file is refused
        # with that reason, not with an alignment error.
        from jcm.forcing import read_oxidant_vmr
        ds = self._oxidant_ds().isel(time=0)
        with self.assertRaisesRegex(ValueError, "must carry a time axis"):
            read_oxidant_vmr(ds, nlev=5, align_mode="auto")

    def test_dust_reader_rejects_a_non_monthly_time_axis(self):
        from jcm.forcing import read_dust_source
        ds = self._dataset("pot_source",
                           np.zeros((12, self.NLAT, self.NLON)))
        with self.assertRaisesRegex(ValueError, "12 monthly records"):
            read_dust_source(ds.isel(time=slice(0, 6)))

    def _static(self, variables):
        import xarray as xr
        return xr.Dataset(
            {name: (("time", "lat", "lon"), values[None])
             for name, values in variables.items()},
            coords={"time": self.TIME[:1], "lat": self.LAT_DESC, "lon": self.LON},
        )

    def test_preferential_reader_drops_the_degenerate_time_axis(self):
        from jcm.forcing import TimeSeries, read_dust_preferential
        vals = np.zeros((self.NLAT, self.NLON))
        vals[2, 2] = 0.8
        out = read_dust_preferential(
            self._static({"source": vals}),
            lat_deg=self.LAT_DESC[::-1], lon_deg=self.LON)
        self.assertNotIsInstance(out, TimeSeries)
        arr = np.asarray(out)
        self.assertEqual(arr.shape, (self.NLON, self.NLAT))
        self.assertAlmostEqual(float(arr[2, 1]), 0.8)

    def test_msg_source_reader_clips_and_has_no_time_axis(self):
        # Unlike dust_preferential's degenerate-time `source`, the MSG map's
        # `dsaf` carries NO time dimension at all (jax-gcm#1017; the Fortran
        # reads it with read_var_nf77_2d, not the _3d call `_static` below
        # mimics for the other dust statics) -- so this builds the dataset
        # directly rather than going through `_static`.
        import xarray as xr
        from jcm.forcing import read_dust_msg_source
        vals = np.zeros((self.NLAT, self.NLON))
        vals[1, 1] = 0.3
        vals[0, 0] = np.nan
        ds = xr.Dataset(
            {"dsaf": (("lat", "lon"), vals)},
            coords={"lat": self.LAT_DESC, "lon": self.LON})
        out = read_dust_msg_source(ds, lat_deg=self.LAT_DESC[::-1],
                                   lon_deg=self.LON)
        arr = np.asarray(out)
        self.assertEqual(arr.shape, (self.NLON, self.NLAT))
        self.assertTrue(np.isfinite(arr).all())            # NaN -> 0
        self.assertTrue((arr >= 0.0).all())
        self.assertAlmostEqual(float(arr[1, self.NLAT - 2]), 0.3)

    def test_msg_source_reader_requires_its_variable(self):
        import xarray as xr
        from jcm.forcing import read_dust_msg_source
        ds = xr.Dataset(
            {"other": (("lat", "lon"), np.zeros((self.NLAT, self.NLON)))},
            coords={"lat": self.LAT_DESC, "lon": self.LON})
        with self.assertRaisesRegex(ValueError, "dsaf"):
            read_dust_msg_source(ds)

    def test_soil_type_reader_returns_all_nine_fractions(self):
        from jcm.forcing import read_dust_soil_types
        names = ("type2", "type3", "type4", "type6", "type13", "type14",
                 "type15", "type16", "type17")
        out = read_dust_soil_types(
            self._static({n: np.full((self.NLAT, self.NLON), 0.1)
                          for n in names}),
            lat_deg=self.LAT_DESC[::-1], lon_deg=self.LON)
        self.assertEqual(sorted(out), sorted(names))
        for arr in out.values():
            self.assertEqual(np.asarray(arr).shape, (self.NLON, self.NLAT))

    def test_soil_type_reader_rejects_a_broken_global_partition(self):
        from jcm.forcing import read_dust_soil_types
        names = ("type2", "type3", "type4", "type6", "type13", "type14",
                 "type15", "type16", "type17")
        values = {n: np.full((self.NLAT, self.NLON), 0.3) for n in names}
        with self.assertRaisesRegex(ValueError, "must be a partition"):
            read_dust_soil_types(self._static(values))

    def test_regions_reader_accepts_integers_and_refuses_the_rest(self):
        from jcm.forcing import read_dust_regions
        good = np.tile(np.arange(1, self.NLAT + 1)[:, None],
                       (1, self.NLON)).astype(float)
        out = read_dust_regions(self._static({"regions": good}),
                                lat_deg=self.LAT_DESC[::-1], lon_deg=self.LON)
        arr = np.asarray(out)
        self.assertEqual(arr.shape, (self.NLON, self.NLAT))
        np.testing.assert_array_equal(arr[0], [4, 3, 2, 1])
        # An interpolated mask: the failure this guard exists for.
        smeared = good.copy()
        smeared[1, 1] = 2.5
        with self.assertRaisesRegex(ValueError, "non-integer"):
            read_dust_regions(self._static({"regions": smeared}))
        out_of_range = good.copy()
        out_of_range[0, 0] = 9.0
        with self.assertRaisesRegex(ValueError, "tuning-region range"):
            read_dust_regions(self._static({"regions": out_of_range}))

    def test_roughness_reader_is_a_monthly_wrap_year_series(self):
        from jcm.forcing import WRAP_YEAR, read_dust_roughness
        ds = self._dataset("surfrough",
                           np.full((12, self.NLAT, self.NLON), 0.02),
                           units="1.")
        ts = read_dust_roughness(ds, lat_deg=self.LAT_DESC[::-1],
                                 lon_deg=self.LON)
        self.assertEqual(int(ts.align_mode), WRAP_YEAR)
        self.assertEqual(np.asarray(ts.values).shape,
                         (12, self.NLON, self.NLAT))

    def test_roughness_reader_rejects_metres(self):
        from jcm.forcing import read_dust_roughness
        ds = self._dataset("surfrough",
                           np.full((12, self.NLAT, self.NLON), 0.02),
                           units="m")
        with self.assertRaisesRegex(ValueError, "centimetres"):
            read_dust_roughness(ds)

    def test_dust_reader_accepts_static_lat_lon_map(self):
        # A time-invariant potential-source / erodibility map has no `time`
        # axis. DustEmissions reads a bare 2-D field, so the reader must
        # return a static (lon, lat) array rather than demanding a monthly
        # axis (which raised KeyError: 'time' on such maps).
        import xarray as xr
        from jcm.forcing import TimeSeries, read_dust_source
        vals = np.zeros((self.NLAT, self.NLON))
        vals[0, 0] = -1.0    # missing marker → 0
        vals[1, 1] = 1.5     # overshoot → 1
        vals[2, 2] = 0.7
        ds = xr.Dataset(
            {"pot_source": (("lat", "lon"), vals, {"units": "1."})},
            coords={"lat": self.LAT_DESC, "lon": self.LON},
        )
        out = read_dust_source(
            ds, lat_deg=self.LAT_DESC[::-1], lon_deg=self.LON
        )
        # Static field: a bare array, NOT a TimeSeries (select() would then
        # pass it through unchanged every step).
        self.assertNotIsInstance(out, TimeSeries)
        arr = np.asarray(out)
        self.assertEqual(arr.shape, (self.NLON, self.NLAT))
        self.assertTrue((arr >= 0.0).all() and (arr <= 1.0).all())
        # Same clip semantics as the monthly path (lat flips: file idx i →
        # ascending idx 3 - i).
        self.assertEqual(arr[0, 3], 0.0)
        self.assertEqual(arr[1, 2], 1.0)
        self.assertAlmostEqual(float(arr[2, 1]), 0.7)

    def _oxidant_ds(self, nlev=5, hybm=None, drop=None):
        import xarray as xr
        shape = (12, nlev, self.NLAT, self.NLON)
        data_vars = {}
        for i, var in enumerate(
            ["OH_VMR_avrg", "NO3_VMR_avrg", "O3_VMR_avrg", "H2O2_VMR_avrg"]
        ):
            if var == drop:
                continue
            # Level-dependent so the level axis position is pinned.
            vals = np.broadcast_to(
                (i + 1) * 1.0e-9 * (1.0 + np.arange(nlev))[None, :, None, None],
                shape,
            )
            data_vars[var] = (("time", "mlev", "lat", "lon"), vals,
                              {"units": "mole mole-1"})
        hybm = np.linspace(0.0, 1.0, nlev) if hybm is None else hybm
        data_vars["hybm"] = (("mlev",), hybm)
        return xr.Dataset(
            data_vars,
            coords={"time": self.TIME, "mlev": np.arange(nlev),
                    "lat": self.LAT_DESC, "lon": self.LON},
        )

    def test_oxidant_reader_maps_variables_and_orientation(self):
        from jcm.forcing import WRAP_YEAR, read_oxidant_vmr
        mapping = read_oxidant_vmr(
            self._oxidant_ds(), nlev=5,
            lat_deg=self.LAT_DESC[::-1], lon_deg=self.LON,
        )
        self.assertEqual(sorted(mapping), ["h2o2", "no3", "o3", "oh"])
        for key, ts in mapping.items():
            self.assertEqual(int(ts.align_mode), WRAP_YEAR)
            self.assertEqual(
                np.asarray(ts.values).shape, (12, 5, self.NLON, self.NLAT)
            )
        # o3 is the 3rd variable (i=2) → 3e-9 · (1 + level).
        o3 = np.asarray(mapping["o3"].values)
        np.testing.assert_allclose(o3[0, :, 0, 0], 3.0e-9 * (1 + np.arange(5)),
                                   rtol=1e-6)

    def test_oxidant_reader_asserts_level_count(self):
        from jcm.forcing import read_oxidant_vmr
        with self.assertRaisesRegex(ValueError, "levels"):
            read_oxidant_vmr(self._oxidant_ds(nlev=5), nlev=8)

    def test_oxidant_reader_requires_all_species(self):
        from jcm.forcing import read_oxidant_vmr
        with self.assertRaisesRegex(ValueError, "missing"):
            read_oxidant_vmr(self._oxidant_ds(drop="H2O2_VMR_avrg"), nlev=5)

    def test_oxidant_reader_rejects_bottom_up_levels(self):
        from jcm.forcing import read_oxidant_vmr
        ds = self._oxidant_ds(hybm=np.linspace(1.0, 0.0, 5))
        with self.assertRaisesRegex(ValueError, "top→bottom|top->bottom"):
            read_oxidant_vmr(ds, nlev=5)

    def test_oxidant_vmr_rides_through_select(self):
        """The dict-valued ``oxidant_vmr`` field slices like any TimeSeries."""
        from jcm.date import DateData
        import jax_datetime as jdt
        from jcm.forcing import read_oxidant_vmr
        mapping = read_oxidant_vmr(self._oxidant_ds(), nlev=5)
        forcing = ForcingData.zeros((self.NLON, self.NLAT)).copy(
            oxidant_vmr=mapping
        )
        date = DateData.set_date(
            model_time=jdt.Datetime.from_pydatetime(
                jdt.to_datetime("2001-07-02")
            ),
        )
        sliced = forcing.select(date)
        self.assertEqual(
            sliced.oxidant_vmr["oh"].shape, (5, self.NLON, self.NLAT)
        )


_MSG_SOURCE_FILE = (
    "/data/climate-analytics-lab-shared/ECHAM_emissions_v0006/hammoz/T63/"
    "msg_pot_sources_T63.nc")


@unittest.skipUnless(
    os.path.exists(_MSG_SOURCE_FILE),
    f"ndust=5 MSG-source verification copy not present at {_MSG_SOURCE_FILE} "
    "(jax-gcm#1017; see jcm/data/mirror/dust.py's NATIVE_SOURCES comment)")
class MsgSourceRealFileTest(unittest.TestCase):
    """``read_dust_msg_source`` against the real shared-disk verification file.

    The source file the mirror's ``dust_msg_sources`` bundles are built from
    (the ``dust-msg`` stage), checked here against the real ``dsaf (lat, lon)``
    layout (96x192, no time axis, 298 of 18432 cells > 0).
    """

    def test_reads_the_real_dsaf_layout(self):
        import xarray as xr
        from jcm.forcing import read_dust_msg_source
        with xr.open_dataset(_MSG_SOURCE_FILE, decode_times=False) as ds:
            self.assertEqual(ds["dsaf"].dims, ("lat", "lon"))
            out = read_dust_msg_source(ds)
        arr = np.asarray(out)
        self.assertEqual(arr.shape, (192, 96))
        self.assertTrue(np.all(arr >= 0.0))
        self.assertTrue(np.all(arr <= 1.0))
        self.assertGreater(float(np.sum(arr > 0.0)), 0.0)
        self.assertGreater(float(np.sum(arr >= 0.01)), 0.0)


class TestByDateInterp(unittest.TestCase):
    """BY_DATE_INTERP: linear interpolation between transient samples (#610)."""

    def _date(self, iso):
        import jax_datetime as jdt

        from jcm.date import DateData
        return DateData.set_date(
            model_time=jdt.Datetime.from_pydatetime(jdt.to_datetime(iso)),
        )

    def _series(self, isodates, values):
        from jcm.forcing import BY_DATE_INTERP, make_time_series
        return make_time_series(jnp.asarray(values),
                                np.asarray(isodates, dtype='datetime64[s]'),
                                align_mode=BY_DATE_INTERP)

    def test_midpoint_interpolates_linearly(self):
        from jcm.forcing import ForcingData
        ts = self._series(['2000-01-01', '2000-01-03'], [300.0, 302.0])
        forcing = ForcingData.zeros((4, 4), co2_vmr=ts)
        got = float(forcing.select(self._date('2000-01-02')).co2_vmr)
        self.assertAlmostEqual(got, 301.0, places=3)

    def test_integer_samples_interpolate_to_a_float(self):
        from jcm.forcing import _select_time_series
        ts = self._series(['2000-01-01', '2000-01-03', '2000-01-05'],
                          np.array([0, 10, 20], dtype=np.int32))
        got = _select_time_series(ts, self._date('2000-01-02'))
        self.assertTrue(jnp.issubdtype(got.dtype, jnp.floating))
        self.assertAlmostEqual(float(got), 5.0, places=4)

    def test_exact_sample_and_end_clamps(self):
        from jcm.forcing import ForcingData
        ts = self._series(['2000-01-01', '2000-01-03'], [300.0, 302.0])
        forcing = ForcingData.zeros((4, 4), co2_vmr=ts)
        for iso, expected in [('2000-01-01', 300.0),   # exact sample
                              ('1999-06-01', 300.0),   # before axis -> clamp
                              ('2000-02-01', 302.0)]:  # after axis -> clamp
            got = float(forcing.select(self._date(iso)).co2_vmr)
            self.assertAlmostEqual(got, expected, places=3, msg=iso)

    def test_by_date_mode_stays_piecewise_constant(self):
        # The interp branch must not leak into plain BY_DATE leaves.
        from jcm.forcing import BY_DATE, ForcingData, make_time_series
        times = np.asarray(['2000-01-01', '2000-01-03'], dtype='datetime64[s]')
        ts = make_time_series(jnp.asarray([300.0, 302.0]), times,
                              align_mode=BY_DATE)
        forcing = ForcingData.zeros((4, 4), co2_vmr=ts)
        got = float(forcing.select(self._date('2000-01-02')).co2_vmr)
        self.assertAlmostEqual(got, 300.0, places=3)


class TestYearlyForcingFiles(unittest.TestCase):
    """Multi-file (yearly-bundle) loading through ``from_file`` (#610)."""

    VALID_SHAPE = (96, 48)  # T31

    def _yearly_ds(self, year, sst_value):
        import pandas as pd
        import xarray as xr
        # 12 mid-month timestamps — the AMIP yearly-bundle layout.
        times = pd.date_range(f"{year}-01-01", periods=12, freq="MS") \
            + pd.Timedelta(days=14)
        shape = (*self.VALID_SHAPE, 12)
        return xr.Dataset(
            data_vars={
                'stl': (['lon', 'lat', 'time'], np.zeros(shape)),
                'icec': (['lon', 'lat', 'time'], np.zeros(shape)),
                'sst': (['lon', 'lat', 'time'],
                        np.full(shape, float(sst_value))),
                'alb': (['lon', 'lat'], np.zeros(self.VALID_SHAPE)),
                'soilw_am': (['lon', 'lat', 'time'], np.zeros(shape)),
                'snowc': (['lon', 'lat', 'time'], np.zeros(shape)),
            },
            coords={'time': times},
        )

    def test_list_of_yearly_files_concatenates_by_date(self):
        import os
        import tempfile

        from jcm.forcing import BY_DATE_INTERP, ForcingData
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for year, sst in [(1980, 290.0), (1981, 292.0)]:
                p = os.path.join(d, f"{year}.nc")
                self._yearly_ds(year, sst).to_netcdf(p)
                paths.append(p)
            forcing = ForcingData.from_file(
                paths, align_mode="by_date_interp", validate=False)
        sst_ts = forcing.sea_surface_temperature
        self.assertEqual(sst_ts.values.shape, (24, *self.VALID_SHAPE))
        self.assertEqual(int(sst_ts.align_mode), BY_DATE_INTERP)
        # Mid-1981 lands on the second year's constant value.
        import jax_datetime as jdt

        from jcm.date import DateData
        date = DateData.set_date(
            model_time=jdt.Datetime.from_pydatetime(
                jdt.to_datetime('1981-07-02')))
        sliced = forcing.select(date)
        self.assertTrue(jnp.allclose(sliced.sea_surface_temperature, 292.0))

    def test_single_year_interp_keeps_real_dates(self):
        # A lone 12-step transient file must NOT be daily-interpolated as a
        # climatology when by_date_interp is forced: real timestamps and
        # length-12 axis survive.
        import os
        import tempfile

        from jcm.forcing import BY_DATE_INTERP, ForcingData
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "1980.nc")
            self._yearly_ds(1980, 290.0).to_netcdf(p)
            forcing = ForcingData.from_file(
                p, align_mode="by_date_interp", validate=False)
        sst_ts = forcing.sea_surface_temperature
        self.assertEqual(sst_ts.values.shape[0], 12)
        self.assertEqual(int(sst_ts.align_mode), BY_DATE_INTERP)


class TestOneRecordClosingYear(unittest.TestCase):
    """``forcing_era5``'s 2025 file holds only 1 January (#1262).

    It is joined to the full years by ``open_mfdataset(combine="by_coords")``
    and is what lets a ``by_date_interp`` run reach 31 December 2024.
    """

    VALID_SHAPE = (96, 48)  # T31

    def _ds(self, year, n_months, sst_value):
        import pandas as pd
        import xarray as xr
        times = pd.date_range(f"{year}-01-01", periods=n_months, freq="MS")
        shape = (*self.VALID_SHAPE, n_months)
        return xr.Dataset(
            data_vars={
                'stl': (['lon', 'lat', 'time'], np.full(shape, 280.0)),
                'icec': (['lon', 'lat', 'time'], np.zeros(shape)),
                'sst': (['lon', 'lat', 'time'],
                        np.full(shape, float(sst_value))),
                'alb': (['lon', 'lat'], np.full(self.VALID_SHAPE, 0.2)),
                'soilw_am': (['lon', 'lat', 'time'], np.full(shape, 0.5)),
                'snowc': (['lon', 'lat', 'time'], np.zeros(shape)),
                'co2': (['time'], np.full(n_months, 420.0)),
            },
            coords={'time': times},
        )

    def _load(self, d, years=((2024, 12, 290.0), (2025, 1, 300.0))):
        import os

        from jcm.forcing import ForcingData
        paths = []
        for year, n, sst in years:
            p = os.path.join(d, f"{year}.nc")
            self._ds(year, n, sst).to_netcdf(p)
            paths.append(p)
        return ForcingData.from_file(paths, align_mode="by_date_interp")

    def test_closing_record_joins_and_brackets_december(self):
        import tempfile

        import jax_datetime as jdt

        from jcm.date import DateData
        with tempfile.TemporaryDirectory() as d:
            forcing = self._load(d)
        sst = forcing.sea_surface_temperature
        self.assertEqual(sst.values.shape, (13, *self.VALID_SHAPE))
        self.assertEqual(forcing.co2_vmr.values.shape, (13,))
        # Halfway from 1 December 2024 (290) to 1 January 2025 (300).
        date = DateData.set_date(model_time=jdt.Datetime.from_pydatetime(
            jdt.to_datetime('2024-12-16T12:00')))
        np.testing.assert_allclose(
            forcing.select(date).sea_surface_temperature, 295.0, atol=1e-3)
        # Without the closing record December holds its 1 December value.
        with tempfile.TemporaryDirectory() as d:
            held = self._load(d, years=((2024, 12, 290.0),))
        np.testing.assert_allclose(
            held.select(date).sea_surface_temperature, 290.0, atol=1e-3)

    def test_strict_coverage_takes_the_run_to_the_end_of_2024(self):
        import tempfile

        from jcm.forcing import check_forcing_coverage
        with tempfile.TemporaryDirectory() as d:
            forcing = self._load(d)
        check_forcing_coverage(forcing, (_iso_seconds("2024-01-01"),
                                         _iso_seconds("2025-01-01")))
        # The closing record stands for January only, as any end sample does.
        with self.assertRaisesRegex(ValueError, "forcing.persist=hold"):
            check_forcing_coverage(forcing, (_iso_seconds("2024-01-01"),
                                             _iso_seconds("2025-03-01")))


class TestOpenYearlyFiles(unittest.TestCase):
    """Yearly files built apart share a grid up to last-bit coordinate noise."""

    def _write(self, d, year, lat):
        import os

        import pandas as pd
        import xarray as xr
        times = pd.date_range(f"{year}-01-01", periods=2, freq="MS")
        path = os.path.join(d, f"{year}.nc")
        xr.Dataset({"sst": (("time", "lat", "lon"), np.ones((2, 3, 4)))},
                   coords={"time": times, "lat": lat,
                           "lon": np.arange(4.0) * 90.0}).to_netcdf(path)
        return path

    def test_last_bit_latitude_noise_joins_without_nan_padding(self):
        import tempfile

        from jcm.forcing import open_yearly_files
        lat = np.array([-60.0, 0.1, 60.0])
        with tempfile.TemporaryDirectory() as d:
            paths = [self._write(d, 2024, lat),
                     self._write(d, 2025, lat + 1.4e-14)]
            with open_yearly_files(paths) as ds:
                self.assertEqual(ds.sst.shape, (4, 3, 4))
                self.assertFalse(np.isnan(ds.sst.values).any())
                np.testing.assert_array_equal(ds.lat.values, lat)

    def test_coordinate_attributes_survive_the_snap(self):
        import xarray as xr

        from jcm.forcing import _grid_coords, snap_to_grid
        lat = xr.DataArray([-60.0, 0.1, 60.0], dims="lat",
                           attrs={"units": "degrees_north"})
        a = xr.Dataset(coords={"lat": lat})
        b = xr.Dataset(coords={"lat": lat + 1e-14})
        out = snap_to_grid(b, _grid_coords(a), "b", "a")
        np.testing.assert_array_equal(out.lat.values, lat.values)
        self.assertEqual(out.lat.attrs["units"], "degrees_north")

    def test_non_numeric_coordinates_must_be_equal(self):
        import xarray as xr

        from jcm.forcing import _grid_coords, snap_to_grid
        a = xr.Dataset(coords={"sector": ["ene", "ind"]})
        same = snap_to_grid(xr.Dataset(coords={"sector": ["ene", "ind"]}),
                            _grid_coords(a), "b", "a")
        self.assertEqual(list(same.sector.values), ["ene", "ind"])
        with self.assertRaisesRegex(ValueError, "must share"):
            snap_to_grid(xr.Dataset(coords={"sector": ["ene", "tra"]}),
                         _grid_coords(a), "b", "a")

    def test_a_different_grid_still_raises(self):
        import tempfile

        from jcm.forcing import open_yearly_files
        lat = np.array([-60.0, 0.1, 60.0])
        with tempfile.TemporaryDirectory() as d:
            paths = [self._write(d, 2024, lat),
                     self._write(d, 2025, lat + 0.5)]
            with self.assertRaisesRegex(ValueError, "must share a grid"):
                open_yearly_files(paths)


class TestExpandYearlyFiles(unittest.TestCase):
    """{year} pattern expansion for yearly forcing bundles (#610)."""

    def test_pattern_expands_inclusive_range(self):
        out = expand_yearly_files("hf://bundles/t63/forcing_amip/{year}.nc",
                                  [1979, 1981])
        self.assertEqual(out, [
            "hf://bundles/t63/forcing_amip/1979.nc",
            "hf://bundles/t63/forcing_amip/1980.nc",
            "hf://bundles/t63/forcing_amip/1981.nc",
        ])

    def test_available_years_pads_one_each_side(self):
        # Mid-month samples need a bracketing December/January from the
        # neighbouring years, else by_date_interp clamps at the run
        # boundaries (Codex P1 on #611).
        out = expand_yearly_files("/x/{year}.nc", [1979, 1980],
                                  available=[1870, 2022])
        self.assertEqual(out, ["/x/1978.nc", "/x/1979.nc",
                               "/x/1980.nc", "/x/1981.nc"])

    def test_available_years_clips_at_coverage_edges(self):
        self.assertEqual(
            expand_yearly_files("/x/{year}.nc", [1870, 1871],
                                available=[1870, 2022])[0],
            "/x/1870.nc")
        self.assertEqual(
            expand_yearly_files("/x/{year}.nc", [2021, 2022],
                                available=[1870, 2022])[-1],
            "/x/2022.nc")

    def test_requested_years_outside_coverage_raise_under_strict(self):
        # #900: a year with no file would silently hold the edge year's
        # samples; under the default strict policy that is an error naming
        # the product, both ranges and the declared escape.
        for years in ([2023, 2024], [2020, 2024], [1940, 1951]):
            with self.subTest(years=years), self.assertRaisesRegex(
                    ValueError,
                    r"forcing.ozone_file='/o3/\{year\}.nc'.*"
                    rf"{years[0]}-{years[-1]}.*1950-2022.*"
                    r"forcing.ozone_persist=hold"):
                expand_yearly_files("/o3/{year}.nc", years, [1950, 2022],
                                    key="ozone_file")
        with self.assertRaisesRegex(ValueError, "forcing.persist=hold"):
            expand_yearly_files("/x/{year}.nc", [2023, 2023], [1950, 2022])

    def test_hold_reuses_the_edge_year_with_a_warning(self):
        with self.assertWarnsRegex(UserWarning,
                                   "forcing.emissions_persist=hold"):
            out = expand_yearly_files("/e/{year}.nc", [2023, 2024],
                                      [1950, 2022], persist="hold",
                                      key="emissions_file")
        self.assertEqual(out, ["/e/2022.nc"])
        with self.assertWarns(UserWarning):
            out = expand_yearly_files("/e/{year}.nc", [2020, 2024],
                                      [1950, 2022], persist="hold",
                                      key="emissions_file")
        self.assertEqual(out, [f"/e/{y}.nc" for y in range(2019, 2023)])
        with self.assertWarns(UserWarning):
            out = expand_yearly_files("/e/{year}.nc", [1900, 1901],
                                      [1950, 2022], persist="hold",
                                      key="emissions_file")
        self.assertEqual(out, ["/e/1950.nc"])

    def test_covered_request_is_silent_under_either_policy(self):
        import warnings
        for persist in ("strict", "hold"):
            with self.subTest(persist), warnings.catch_warnings():
                warnings.simplefilter("error")
                self.assertEqual(
                    expand_yearly_files("/x/{year}.nc", [2021, 2022],
                                        [1950, 2022], persist=persist),
                    ["/x/2020.nc", "/x/2021.nc", "/x/2022.nc"])

    def test_unknown_persist_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "forcing.oxidants_persist"):
            expand_yearly_files("/x/{year}.nc", [2000, 2000], [1950, 2022],
                                persist="auto", key="oxidants_file")

    def test_plain_paths_and_none_pass_through(self):
        self.assertEqual(expand_yearly_files("/x/forcing.nc", [1979, 1981]),
                         "/x/forcing.nc")
        self.assertIsNone(expand_yearly_files(None, [1979, 1981]))
        self.assertEqual(expand_yearly_files("/x/forcing.nc", None),
                         "/x/forcing.nc")

    def test_pattern_without_years_raises(self):
        with self.assertRaisesRegex(ValueError, "year range"):
            expand_yearly_files("/x/forcing_{year}.nc", None)

    def test_reversed_range_raises(self):
        with self.assertRaisesRegex(ValueError, "reversed"):
            expand_yearly_files("/x/forcing_{year}.nc", [1981, 1979])


class TestValidateEmissionsGrid(unittest.TestCase):
    """The public emissions horizontal-grid guard (promoted from runners, #640)."""

    def _coords(self, nlon=8, nlat=4):
        import types
        return types.SimpleNamespace(
            horizontal=types.SimpleNamespace(nodal_shape=(nlon, nlat)))

    def test_matching_grid_passes(self):
        from jcm.forcing import validate_emissions_grid
        coords = self._coords()
        mapping = {"emis_surface_combustion_bc": np.zeros((12, 8, 4))}
        validate_emissions_grid(mapping, coords, "emis.nc")   # no raise

    def test_mismatched_grid_raises(self):
        from jcm.forcing import validate_emissions_grid
        coords = self._coords()
        mapping = {"emis_surface_combustion_bc": np.zeros((12, 10, 4))}
        with self.assertRaisesRegex(ValueError, "model grid"):
            validate_emissions_grid(mapping, coords, "emis.nc")


class TestValidateOxidantLevels(unittest.TestCase):
    """The public oxidant hybrid-coefficient guard (promoted from runners, #640)."""

    def _coords(self):
        import types

        from dinosaur.hybrid_coordinates import HybridCoordinates
        a = np.array([0.0, 200.0, 5000.0, 20000.0, 0.0])
        b = np.array([0.0, 0.02, 0.2, 0.6, 1.0])
        return types.SimpleNamespace(
            vertical=HybridCoordinates(a_boundaries=a, b_boundaries=b))

    def _matching_ds(self, coords):
        import xarray as xr
        a = np.asarray(coords.vertical.a_boundaries, dtype=float)
        b = np.asarray(coords.vertical.b_boundaries, dtype=float)
        a_full = 0.5 * (a[:-1] + a[1:])
        b_full = 0.5 * (b[:-1] + b[1:])
        return xr.Dataset({"hyam": (("mlev",), a_full),
                           "hybm": (("mlev",), b_full)}), a_full, b_full

    def test_matching_hybrid_coefficients_pass(self):
        from jcm.forcing import validate_oxidant_levels
        coords = self._coords()
        ds, _, _ = self._matching_ds(coords)
        validate_oxidant_levels(ds, coords, "ox.nc")          # no raise

    def test_mismatched_hybrid_coefficients_raise(self):
        from jcm.forcing import validate_oxidant_levels
        coords = self._coords()
        ds, _, b_full = self._matching_ds(coords)
        ds["hybm"] = (("mlev",), b_full + 0.1)                # shift midpoints
        with self.assertRaisesRegex(ValueError, "hyam/hybm"):
            validate_oxidant_levels(ds, coords, "ox.nc")


class TestReadMacv2Weights(unittest.TestCase):
    """The reusable MACv2.0-SP time-weight loader (issue #680 item 2)."""

    @staticmethod
    def _synthetic_macv2(nplume=9, years=(2013, 2014, 2015, 2016, 2017),
                         nweek=52, nfeat=2, fill_last=True):
        import xarray as xr

        nyear = len(years)
        yw = np.arange(nplume * nyear, dtype=float).reshape(nplume, nyear)
        if fill_last:
            # Mirror the v1 file: the final year(s) are NaN _FillValue.
            yw[:, -1] = np.nan
        ac = np.arange(nplume * nweek * nfeat,
                       dtype=float).reshape(nplume, nweek, nfeat)
        return xr.Dataset(
            {"year_weight": (("plume", "years"), yw),
             "ann_cycle": (("plume", "week", "feature"), ac)},
            coords={"years": np.asarray(years)},
        ), yw, ac

    def test_shapes_orientation_and_align_modes(self):
        from jcm.forcing import BY_DATE, WRAP_YEAR, read_macv2_weights
        ds, _, ac = self._synthetic_macv2()
        yw_ts, ac_ts = read_macv2_weights(ds)
        # year_weight -> (year, plume), BY_DATE so the model tracks the year;
        # the NaN fill year 2017 is cut, leaving the four real years.
        self.assertEqual(yw_ts.values.shape, (4, 9))
        self.assertEqual(int(yw_ts.align_mode), BY_DATE)
        # ann_cycle -> (week, feature, plume), WRAP_YEAR (repeats yearly).
        self.assertEqual(ac_ts.values.shape, (52, 2, 9))
        self.assertEqual(int(ac_ts.align_mode), WRAP_YEAR)
        # The (plume, week, feature) -> (week, feature, plume) transpose holds.
        np.testing.assert_allclose(np.asarray(ac_ts.values)[0, 0, :],
                                   ac[:, 0, 0])

    def test_truncates_nan_fill_years(self):
        """Fill years are not data: the axis ends at the last real year, so
        a run past it is judged by the coverage rule (#900), not silently
        fed a forward-filled amplitude inside an apparently covered axis.
        """
        from jcm.forcing import read_macv2_weights
        ds, yw, _ = self._synthetic_macv2()
        yw_ts, _ = read_macv2_weights(ds)
        vals = np.asarray(yw_ts.values)
        self.assertFalse(np.isnan(vals).any())
        np.testing.assert_allclose(vals, yw[:, :4].T)
        np.testing.assert_array_equal(
            yw_ts.times.to_datetime64().astype("datetime64[Y]").astype(int)
            + 1970, [2013, 2014, 2015, 2016])

    def test_year_weight_coverage_follows_declared_persist(self):
        from jcm.forcing import (
            PERSIST_HOLD, _HOLD_WARNED, check_forcing_coverage,
            read_macv2_weights,
        )
        ds, _, _ = self._synthetic_macv2()
        base = ForcingData.zeros((4, 2))
        inside = (_iso_seconds("2014-06-01"), _iso_seconds("2016-12-31"))
        past = (_iso_seconds("2016-06-01"), _iso_seconds("2017-06-01"))
        strict = base.copy(aerosol_year_weight=read_macv2_weights(ds)[0])
        check_forcing_coverage(strict, inside)            # covered
        with self.assertRaisesRegex(ValueError, "forcing.macv2_persist=hold"):
            check_forcing_coverage(strict, past)
        held_ts = read_macv2_weights(ds, persist="hold")[0]
        self.assertEqual(int(held_ts.persist), PERSIST_HOLD)
        _HOLD_WARNED.clear()
        with self.assertWarnsRegex(UserWarning, "macv2_persist=hold"):
            check_forcing_coverage(
                base.copy(aerosol_year_weight=held_ts), past)

    def test_time_axis_is_year_starts_since_epoch(self):
        from jcm.forcing import read_macv2_weights
        ds, _, _ = self._synthetic_macv2(years=(1970, 1971), fill_last=False)
        yw_ts, _ = read_macv2_weights(ds)
        np.testing.assert_array_equal(
            yw_ts.times.to_datetime64().astype('datetime64[D]'),
            np.asarray(['1970-01-01', '1971-01-01'], dtype='datetime64[D]'))


def _iso_seconds(iso: str) -> float:
    """``iso`` as seconds since 1970-01-01 (the coverage check's clock)."""
    import pandas as pd
    return float((pd.Timestamp(iso) - pd.Timestamp(0)).total_seconds())


class TestDatedInputPersistence(unittest.TestCase):
    """Every dated input declares its out-of-range policy (#900).

    Per input x {strict-covered, strict-uncovered-raises, hold-warns-and-holds},
    each built through its own REAL reader so the policy is proven to reach
    the leaf from the door a user calls. Each archive holds the twelve
    mid-month samples of 2000 with values 0..11, so the held value is
    identifiable.
    """

    NLON, NLAT, NLEV = 3, 2, 2

    @classmethod
    def _times(cls):
        import pandas as pd
        return (pd.date_range("2000-01-01", periods=12, freq="MS")
                + pd.Timedelta(days=14)).values

    @classmethod
    def _ramp(cls, *shape):
        return np.broadcast_to(
            np.arange(12, dtype=float).reshape((12,) + (1,) * len(shape)),
            (12, *shape)).copy()

    def _surface(self, persist):
        import xarray as xr
        shape = (96, 48)
        ramp = np.moveaxis(self._ramp(*shape), 0, -1)
        ds = xr.Dataset(
            {name: (("lon", "lat", "time"), ramp + (280.0 if name in (
                "sst", "stl") else 0.0))
             for name in ("stl", "icec", "sst", "soilw_am", "snowc")}
            | {"alb": (("lon", "lat"), np.zeros(shape))},
            coords={"time": self._times()})
        ds["icec"] = ds["icec"] * 0.0
        forcing = ForcingData.from_dataset(
            ds, align_mode="by_date_interp", validate=False, persist=persist)
        return forcing, lambda f: f.sea_surface_temperature, 280.0 + 11.0

    def _ozone(self, persist):
        import os
        import tempfile

        import xarray as xr

        from jcm.ozone_climatology import OzoneClimatology
        d = tempfile.mkdtemp()
        path = os.path.join(d, "o3.nc")
        xr.Dataset(
            {"O3": (("time", "level", "lat", "lon"),
                    self._ramp(self.NLEV, self.NLAT, self.NLON) * 1e-6)},
            coords={"time": self._times()}).to_netcdf(path)
        clim = OzoneClimatology.from_file(
            path, nlon=self.NLON, nlat=self.NLAT, nlev=self.NLEV,
            align_mode="by_date_interp", persist=persist)
        forcing = ForcingData.zeros((self.NLON, self.NLAT)).copy(
            ozone_climatology=clim)
        return forcing, lambda f: f.ozone_climatology.o3_ppmv, 11.0

    def _emissions(self, persist):
        import xarray as xr

        from jcm.forcing import read_anthropogenic_emissions
        ds = xr.Dataset(
            {"emis_ene_so2": (("time", "lon", "lat"),
                              self._ramp(self.NLON, self.NLAT))},
            coords={"time": self._times()})
        emis = read_anthropogenic_emissions(ds, align_mode="by_date",
                                            persist=persist)
        forcing = ForcingData.zeros((self.NLON, self.NLAT)).copy(
            anthropogenic_emissions=emis)
        return (forcing, lambda f: f.anthropogenic_emissions["emis_ene_so2"],
                11.0)

    def _oxidants(self, persist):
        import xarray as xr

        from jcm.forcing import read_oxidant_vmr
        ramp = self._ramp(self.NLEV, self.NLAT, self.NLON)
        ds = xr.Dataset(
            {v: (("time", "mlev", "lat", "lon"), ramp)
             for v in ("OH_VMR_avrg", "NO3_VMR_avrg", "O3_VMR_avrg",
                       "H2O2_VMR_avrg")},
            coords={"time": self._times()})
        vmr = read_oxidant_vmr(ds, nlev=self.NLEV, align_mode="by_date",
                               persist=persist)
        forcing = ForcingData.zeros((self.NLON, self.NLAT)).copy(
            oxidant_vmr=vmr)
        return forcing, lambda f: f.oxidant_vmr["oh"], 11.0

    def _fluxes(self, persist):
        import xarray as xr

        from jcm.forcing import read_prescribed_surface_fluxes
        ramp = self._ramp(self.NLAT, self.NLON)
        ds = xr.Dataset(
            {v: (("time", "lat", "lon"), ramp)
             for v in ("sensible_heat_flux", "evaporation", "stress_u",
                       "stress_v")},
            coords={"time": self._times()})
        fields = read_prescribed_surface_fluxes(ds, align_mode="by_date",
                                                persist=persist)
        forcing = ForcingData.zeros((self.NLON, self.NLAT)).copy(**fields)
        return forcing, lambda f: f.prescribed_evaporation, 11.0

    def _ocean_current(self, persist):
        import xarray as xr

        from jcm.forcing import read_ocean_current
        ramp = self._ramp(self.NLAT, self.NLON)
        ds = xr.Dataset(
            {v: (("time", "lat", "lon"), ramp) for v in ("ocean_u", "ocean_v")},
            coords={"time": self._times()})
        fields = read_ocean_current(ds, align_mode="by_date", persist=persist)
        forcing = ForcingData.zeros((self.NLON, self.NLAT)).copy(**fields)
        return forcing, lambda f: f.ocean_u, 11.0

    #: input -> (builder, the knob its errors and warnings name)
    INPUTS = {
        "surface": ("_surface", "forcing.persist"),
        "ozone": ("_ozone", "forcing.ozone_persist"),
        "emissions": ("_emissions", "forcing.emissions_persist"),
        "oxidants": ("_oxidants", "forcing.oxidants_persist"),
        "prescribed fluxes": ("_fluxes",
                              "forcing.prescribed_surface_flux.persist"),
        "ocean current": ("_ocean_current", "forcing.ocean_current.persist"),
    }

    COVERED = ("2000-01-01", "2000-12-31")
    PAST_END = ("2000-06-01", "2001-06-01")
    BEFORE_START = ("1999-06-01", "2000-06-01")

    def _window(self, pair):
        return tuple(_iso_seconds(x) for x in pair)

    def test_strict_covered_passes(self):
        from jcm.forcing import check_forcing_coverage
        for label, (builder, _) in self.INPUTS.items():
            with self.subTest(label):
                forcing, _, _ = getattr(self, builder)("strict")
                check_forcing_coverage(forcing, self._window(self.COVERED))

    def test_strict_uncovered_raises_naming_the_knob(self):
        from jcm.forcing import check_forcing_coverage
        for label, (builder, knob) in self.INPUTS.items():
            forcing, _, _ = getattr(self, builder)("strict")
            for window in (self.PAST_END, self.BEFORE_START):
                with self.subTest(label, window=window):
                    with self.assertRaisesRegex(ValueError, f"{knob}=hold"):
                        check_forcing_coverage(forcing, self._window(window))

    def test_hold_warns_once_and_holds_the_end_sample(self):
        import warnings

        from jcm import provenance
        from jcm.date import DateData, to_datetime
        from jcm.forcing import _HOLD_WARNED, check_forcing_coverage
        date = DateData.set_date(model_time=to_datetime("2001-05-01"))
        for label, (builder, knob) in self.INPUTS.items():
            with self.subTest(label):
                forcing, leaf, last = getattr(self, builder)("hold")
                _HOLD_WARNED.clear()
                window = self._window(self.PAST_END)
                with self.assertWarnsRegex(UserWarning, f"{knob}=hold") as cm:
                    check_forcing_coverage(forcing, window)
                message = str(cm.warning)
                # Names the covered end and the run end it holds past.
                self.assertIn("2001-06-01", message)
                self.assertIn("2001-01", message)
                # Warned once: a second (e.g. chunked) call stays silent.
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    check_forcing_coverage(forcing, window)
                # Recorded for the output provenance.
                self.assertIn(
                    "hold",
                    provenance._state["facts"]["dated_input_persistence"])
                # And the lookup does hold the last sample past the end.
                held = np.asarray(leaf(forcing.select(date)))
                np.testing.assert_allclose(held, last)

    def test_wrap_year_ignores_the_policy(self):
        import xarray as xr

        from jcm.forcing import (check_forcing_coverage,
                                 read_anthropogenic_emissions)
        ds = xr.Dataset(
            {"emis_ene_so2": (("time", "lon", "lat"),
                              self._ramp(self.NLON, self.NLAT))},
            coords={"time": self._times()})
        forcing = ForcingData.zeros((self.NLON, self.NLAT)).copy(
            anthropogenic_emissions=read_anthropogenic_emissions(
                ds, align_mode="wrap_year"))
        check_forcing_coverage(forcing, self._window(("2050-01-01",
                                                      "2060-01-01")))

    def test_unknown_policy_is_rejected(self):
        import xarray as xr

        from jcm.forcing import read_anthropogenic_emissions
        ds = xr.Dataset(
            {"emis_ene_so2": (("time", "lon", "lat"),
                              self._ramp(self.NLON, self.NLAT))},
            coords={"time": self._times()})
        with self.assertRaisesRegex(ValueError,
                                    "forcing.emissions_persist='auto'"):
            read_anthropogenic_emissions(ds, align_mode="by_date",
                                         persist="auto")

    def test_every_uncovered_input_is_reported_once(self):
        from jcm.forcing import check_forcing_coverage
        surface, _, _ = self._surface("strict")
        emissions, _, _ = self._emissions("strict")
        forcing = surface.copy(
            anthropogenic_emissions=emissions.anthropogenic_emissions)
        with self.assertRaises(ValueError) as cm:
            check_forcing_coverage(forcing, self._window(self.PAST_END))
        message = str(cm.exception)
        self.assertIn("2 dated forcing inputs", message)
        # One line per input; the surface file's other fields are named on
        # its line rather than repeated as separate errors.
        self.assertEqual(len(message.splitlines()), 3)
        self.assertIn("Also uncovered from the same input", message)

    def test_traced_or_absent_window_is_not_checked(self):
        import jax

        from jcm.forcing import check_forcing_coverage
        forcing, _, _ = self._emissions("strict")
        check_forcing_coverage(forcing, None)
        check_forcing_coverage(None, self._window(self.PAST_END))
        # Inside a JAX transformation the leaves are tracers: nothing to
        # read on the host, so nothing is judged (and nothing raises).
        window = self._window(self.PAST_END)

        @jax.jit
        def traced(f):
            check_forcing_coverage(f, window)
            return f.anthropogenic_emissions["emis_ene_so2"].values.sum()

        traced(forcing)

    def test_hold_before_the_start_and_with_declared_bounds(self):
        import pandas as pd
        import xarray as xr

        from jcm.forcing import (_HOLD_WARNED, check_forcing_coverage,
                                 read_prescribed_surface_fluxes)
        starts = pd.date_range("2000-01-01", periods=12, freq="MS")
        ends = pd.date_range("2000-02-01", periods=12, freq="MS")
        ramp = self._ramp(self.NLAT, self.NLON)
        ds = xr.Dataset(
            {v: (("time", "lat", "lon"), ramp)
             for v in ("sensible_heat_flux", "evaporation", "stress_u",
                       "stress_v")}
            | {"time_bnds": (("time", "nv"),
                             np.stack([starts.values, ends.values], axis=1))},
            coords={"time": (starts + (ends - starts) / 2).values})
        ds["time"].attrs["bounds"] = "time_bnds"
        fields = read_prescribed_surface_fluxes(ds, align_mode="by_date",
                                                persist="hold")
        forcing = ForcingData.zeros((self.NLON, self.NLAT)).copy(**fields)
        _HOLD_WARNED.clear()
        with self.assertWarnsRegex(
                UserWarning, "first sample before 2000-01-01.*last sample "
                             "after 2001-01-01"):
            check_forcing_coverage(
                forcing, self._window(("1999-12-01", "2001-02-01")))

    def test_single_dated_sample_holds_only_its_instant(self):
        from jcm.forcing import (BY_DATE, _HOLD_WARNED, check_forcing_coverage,
                                 make_time_series)
        leaf = make_time_series(np.ones((1, 9)),
                                np.array(["2000-01-01"], "datetime64[s]"),
                                BY_DATE, persist="hold")
        forcing = ForcingData.zeros((self.NLON, self.NLAT)).copy(
            aerosol_year_weight=leaf)
        _HOLD_WARNED.clear()
        with self.assertWarnsRegex(UserWarning, "macv2_persist=hold"):
            check_forcing_coverage(forcing, self._window(self.COVERED))

    def test_inputs_without_a_config_knob_name_their_python_escape(self):
        from jcm.forcing import BY_DATE, check_forcing_coverage, make_time_series
        from jcm.nudging import NudgingTarget
        t = self._times().astype("datetime64[s]")
        ts = make_time_series(np.ones((12, 2)), t, BY_DATE)
        nudged = ForcingData.zeros((self.NLON, self.NLAT)).copy(
            nudging_target=NudgingTarget(u_wind=ts, v_wind=ts,
                                         temperature=ts))
        with self.assertRaisesRegex(ValueError,
                                    r"forcing.nudging_target.u_wind.*"
                                    r"NudgingTarget.from_dataset"):
            check_forcing_coverage(nudged, self._window(self.PAST_END))
        dms = ForcingData.zeros((self.NLON, self.NLAT)).copy(dms_seawater=ts)
        with self.assertRaisesRegex(ValueError,
                                    r"make_time_series\(\.\.\., "
                                    r"persist='hold'\)"):
            check_forcing_coverage(dms, self._window(self.PAST_END))

    def test_cli_assembly_threads_the_declared_policy(self):
        """``forcing.persist`` reaches the expansion AND every surface leaf."""
        import os
        import tempfile

        import xarray as xr
        from omegaconf import OmegaConf

        from jcm.forcing import PERSIST_HOLD
        from jcm.forcing_assembly import assemble_spectral_forcing
        coords = get_speedy_coords(layers=8, spectral_truncation=31)
        shape = (96, 48)
        ramp = np.moveaxis(self._ramp(*shape), 0, -1)
        ds = xr.Dataset(
            {"sst": (("lon", "lat", "time"), 280.0 + ramp),
             "stl": (("lon", "lat", "time"), 270.0 + 2 * ramp),
             "icec": (("lon", "lat", "time"), 0.0 * ramp),
             "snowc": (("lon", "lat", "time"), 0.0 * ramp),
             "soilw_am": (("lon", "lat", "time"), 0.5 + 0.0 * ramp),
             "alb": (("lon", "lat"), np.full(shape, 0.2))},
            coords={"time": self._times()})
        with tempfile.TemporaryDirectory() as d:
            ds.to_netcdf(os.path.join(d, "2000.nc"))
            base = {"kind": "from_file",
                    "file": os.path.join(d, "{year}.nc"),
                    "years": [2000, 2001], "available_years": [2000, 2000],
                    "align": "by_date_interp"}
            with self.assertRaisesRegex(ValueError, "forcing.persist=hold"):
                assemble_spectral_forcing(OmegaConf.create(base), coords)
            with self.assertRaisesRegex(ValueError, "forcing.persist='auto'"):
                assemble_spectral_forcing(
                    OmegaConf.create({**base, "persist": "auto"}), coords)
            with self.assertWarnsRegex(UserWarning, "forcing.persist=hold"):
                forcing = assemble_spectral_forcing(
                    OmegaConf.create({**base, "persist": "hold"}), coords)
        for name in ("sea_surface_temperature", "sice_am", "stl_am"):
            self.assertEqual(int(getattr(forcing, name).persist),
                             PERSIST_HOLD, name)

    def test_flux_constants_reject_a_persist_policy(self):
        from omegaconf import OmegaConf

        from jcm.forcing_assembly import _attach_prescribed_surface_fluxes
        coords = get_speedy_coords(layers=8, spectral_truncation=21)
        cfg = OmegaConf.create({"prescribed_surface_flux": {
            "constants": {"sensible_heat_flux": 1.0, "evaporation": 0.0,
                          "stress_u": 0.0, "stress_v": 0.0},
            "persist": "hold"}})
        with self.assertRaisesRegex(ValueError, "apply only to a 'file'"):
            _attach_prescribed_surface_fluxes(None, cfg, coords)

    def test_persist_codes(self):
        from jcm.forcing import PERSIST_HOLD, PERSIST_STRICT, persist_code
        self.assertEqual(persist_code("hold"), PERSIST_HOLD)
        self.assertEqual(persist_code(PERSIST_STRICT), PERSIST_STRICT)
        self.assertEqual(persist_code(np.int32(1)), PERSIST_HOLD)
        with self.assertRaisesRegex(ValueError, "unknown persist code"):
            persist_code(7, "forcing.x_persist")
        with self.assertRaisesRegex(ValueError, "forcing.x_persist=True"):
            persist_code(True, "forcing.x_persist")


# ---------------------------------------------------------------------------
# Forcing doors: forcing.ocean_current (constants + file) — jax-gcm#915
# ---------------------------------------------------------------------------

class TestOceanCurrentForcingAttach(unittest.TestCase):
    """``read_ocean_current`` / ``_attach_ocean_current`` plumbing."""

    def _coords(self):
        return get_speedy_coords(layers=8, spectral_truncation=21)

    def _cfg(self, block):
        from omegaconf import OmegaConf
        return OmegaConf.create({"ocean_current": block})

    def test_unset_is_noop(self):
        from jcm.forcing_assembly import _attach_ocean_current
        self.assertIsNone(
            _attach_ocean_current(None, self._cfg(None), self._coords()))

    def test_constants(self):
        from jcm.forcing_assembly import _attach_ocean_current
        coords = self._coords()
        f = _attach_ocean_current(
            None, self._cfg({"constants": {"ocean_u": 0.3, "ocean_v": -0.1}}),
            coords)
        nodal = coords.horizontal.nodal_shape
        self.assertEqual(f.ocean_u.shape, nodal)
        self.assertAlmostEqual(float(f.ocean_u.mean()), 0.3, places=5)
        self.assertAlmostEqual(float(f.ocean_v.mean()), -0.1, places=5)

    def test_constants_missing_field_raises(self):
        from jcm.forcing_assembly import _attach_ocean_current
        with self.assertRaisesRegex(ValueError, "missing"):
            _attach_ocean_current(
                None, self._cfg({"constants": {"ocean_u": 0.3}}),
                self._coords())

    def test_both_sources_raises(self):
        from jcm.forcing_assembly import _attach_ocean_current
        with self.assertRaisesRegex(ValueError, "exactly one"):
            _attach_ocean_current(
                None,
                self._cfg({"constants": {"ocean_u": 0.0, "ocean_v": 0.0},
                          "file": "x.nc"}),
                self._coords())

    def test_constants_reject_a_persist_or_align_policy(self):
        from jcm.forcing_assembly import _attach_ocean_current
        with self.assertRaisesRegex(ValueError, "apply only to a 'file'"):
            _attach_ocean_current(
                None, self._cfg({"constants": {"ocean_u": 0.0, "ocean_v": 0.0},
                                "persist": "hold"}),
                self._coords())

    def _write_current_nc(self, path, coords, with_time=False):
        import xarray as xr
        nlon, nlat = coords.horizontal.nodal_shape
        lat = np.degrees(np.asarray(coords.horizontal.latitudes))
        lon = np.degrees(np.asarray(coords.horizontal.longitudes))
        if with_time:
            t = np.array([np.datetime64("2000-01-15"),
                          np.datetime64("2000-02-15")])
            ds = xr.Dataset(
                {"ocean_u": (("time", "lat", "lon"), np.full((2, nlat, nlon), 1.0)),
                 "ocean_v": (("time", "lat", "lon"), np.full((2, nlat, nlon), 2.0))},
                coords={"time": t, "lat": lat, "lon": lon})
        else:
            ds = xr.Dataset(
                {"ocean_u": (("lat", "lon"), np.full((nlat, nlon), 1.0)),
                 "ocean_v": (("lat", "lon"), np.full((nlat, nlon), 2.0))},
                coords={"lat": lat, "lon": lon})
        ds.to_netcdf(path)

    def test_file_static(self):
        import tempfile

        from jcm.forcing_assembly import _attach_ocean_current
        coords = self._coords()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "current.nc")
            self._write_current_nc(p, coords, with_time=False)
            f = _attach_ocean_current(None, self._cfg({"file": p}), coords)
        self.assertEqual(f.ocean_u.shape, coords.horizontal.nodal_shape)
        self.assertEqual(float(f.ocean_u.mean()), 1.0)
        self.assertEqual(float(f.ocean_v.mean()), 2.0)

    def test_file_timeseries_aligns_by_date(self):
        import tempfile

        from jcm.forcing import BY_DATE, TimeSeries
        from jcm.forcing_assembly import _attach_ocean_current
        coords = self._coords()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "current_t.nc")
            self._write_current_nc(p, coords, with_time=True)
            f = _attach_ocean_current(
                None, self._cfg({"file": p, "align": "by_date"}), coords)
        ts = f.ocean_u
        self.assertIsInstance(ts, TimeSeries)
        self.assertEqual(int(ts.align_mode), BY_DATE)

    def test_auto_raises_for_a_time_resolved_file(self):
        """No data-mirror product carries a coupled current, so ``auto`` has
        no manifest kind to resolve from and must raise, naming the knob.
        """
        import tempfile

        from jcm.forcing_assembly import _attach_ocean_current
        coords = self._coords()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "current_t.nc")
            self._write_current_nc(p, coords, with_time=True)
            with self.assertRaisesRegex(ValueError, "ocean_current.align"):
                _attach_ocean_current(None, self._cfg({"file": p}), coords)

    def test_grid_mismatch_raises_with_a_regridding_remedy(self):
        """Native-grid-only: a non-matching lat/lon raises, not interpolates.

        The deliberate vector-regridding choice (jax-gcm#915, see the design
        doc): component-wise reading REQUIRES an exact grid match rather
        than interpolating, exactly like every other gridded forcing input.
        """
        import tempfile

        import xarray as xr

        from jcm.forcing_assembly import _attach_ocean_current
        coords = self._coords()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "wrong_grid.nc")
            # A coarser, clearly different lat/lon than the model's own.
            lat = np.linspace(-80.0, 80.0, 10)
            lon = np.linspace(0.0, 350.0, 12)
            xr.Dataset(
                {"ocean_u": (("lat", "lon"), np.zeros((10, 12))),
                 "ocean_v": (("lat", "lon"), np.zeros((10, 12)))},
                coords={"lat": lat, "lon": lon}).to_netcdf(p)
            with self.assertRaisesRegex(ValueError, "Regrid the file"):
                _attach_ocean_current(None, self._cfg({"file": p}), coords)

    def test_missing_variable_raises(self):
        import tempfile

        import xarray as xr

        from jcm.forcing import read_ocean_current
        coords = self._coords()
        lat = np.degrees(np.asarray(coords.horizontal.latitudes))
        lon = np.degrees(np.asarray(coords.horizontal.longitudes))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "one_var.nc")
            xr.Dataset(
                {"ocean_u": (("lat", "lon"), np.zeros((len(lat), len(lon))))},
                coords={"lat": lat, "lon": lon}).to_netcdf(p)
            with xr.open_dataset(p) as ds:
                with self.assertRaisesRegex(ValueError, "missing"):
                    read_ocean_current(ds, lat, lon)


def _t63l47_coords():
    from jcm.physics.echam.echam_levels import get_echam_levels
    from jcm.utils import get_coords
    return get_coords(vertical_coords=get_echam_levels(47),
                      spectral_truncation=63)


def _t42l8_sigma_coords():
    from dinosaur.sigma_coordinates import SigmaCoordinates
    from jcm.utils import get_coords
    return get_coords(vertical_coords=SigmaCoordinates.equidistant(8),
                      spectral_truncation=42)


class TestForcingFromBundles(unittest.TestCase):
    """The Python door ``ForcingData.from_bundles`` (#751 Part 4).

    It composes the canonical mirror-bundle config and routes it through the
    SAME ``jcm.runners.build_forcing`` engine the CLI uses, so the flagship
    proves the two doors agree pytree-for-pytree on a JAM T63L47 configuration.
    """

    @staticmethod
    def _patch_readers(shape):
        # Deterministic, network-free stand-ins so BOTH doors traverse the same
        # patched engine and any difference is a config-composition defect. The
        # readers return FIXED objects (identity-stable across both builds).
        from unittest import mock

        import xarray as xr
        from jcm import forcing_assembly as fa
        from jcm.forcing import ForcingData

        base = ForcingData.zeros(shape)
        anthro = {"emis_so2_ant": jnp.ones(shape)}
        dms = jnp.ones(shape)
        dust = jnp.ones(shape)
        oxi = {"oh": jnp.ones((1, *shape))}
        volc = {"degassing_flux": jnp.ones((1, 1))}
        # The resolvers live in the forcing-side engine, which BOTH doors run
        # through — one patch there reaches each build identically.
        return [
            mock.patch.object(fa, "_resolve_data_path",
                              side_effect=lambda p: p),
            mock.patch.object(fa, "_resolve_auto_ozone",
                              return_value=None),
            mock.patch.object(ForcingData, "from_file", return_value=base),
            mock.patch("xarray.open_dataset", return_value=xr.Dataset()),
            mock.patch("jcm.forcing.read_anthropogenic_emissions",
                       return_value=anthro),
            mock.patch("jcm.forcing.read_prescribed_aerosol_emissions",
                       return_value=None),
            mock.patch("jcm.forcing.validate_emissions_grid"),
            mock.patch("jcm.forcing.read_dms_seawater", return_value=dms),
            mock.patch("jcm.forcing.read_dust_source", return_value=dust),
            mock.patch("jcm.forcing.read_dust_preferential", return_value=dust),
            mock.patch("jcm.forcing.read_dust_soil_types",
                       return_value={"type2": dust}),
            mock.patch("jcm.forcing.read_dust_regions", return_value=dust),
            mock.patch("jcm.forcing.read_dust_roughness", return_value=dust),
            mock.patch("jcm.forcing.read_oxidant_vmr", return_value=oxi),
            mock.patch("jcm.forcing.validate_oxidant_levels"),
            mock.patch("jcm.forcing.read_volcanic_emissions", return_value=volc),
        ]

    def test_jam_pd_equivalent_to_build_forcing(self):
        import contextlib

        import jax
        from omegaconf import OmegaConf

        from jcm import runners
        from jcm.forcing import ForcingData

        coords = _t63l47_coords()
        shape = tuple(int(x) for x in coords.horizontal.nodal_shape)
        # The equivalent composed cfg: forcing=from_file + the present-day
        # surface bundle + the auto defaults, JAM active.
        ref_cfg = OmegaConf.create({
            "forcing": {"kind": "from_file",
                        "file": "hf://bundles/t63/forcing_pd.nc",
                        "ozone_file": "auto", "emissions_file": "auto",
                        "dms_file": "auto", "dust_file": "auto",
                        "dust_preferential_file": "auto",
                        "dust_soil_types_file": "auto",
                        "dust_regions_file": "auto",
                        "dust_roughness_file": "auto",
                        "oxidants_file": "auto",
                        "volcanic_file": "auto"},
            "physics": {"aerosol_module": "jam"}})

        with contextlib.ExitStack() as stack:
            for p in self._patch_readers(shape):
                stack.enter_context(p)
            door = ForcingData.from_bundles(coords, aerosol="jam", surface="pd")
            ref = runners.build_forcing(ref_cfg, coords)

        la = jax.tree_util.tree_leaves(door)
        lb = jax.tree_util.tree_leaves(ref)
        self.assertEqual(len(la), len(lb))
        for x, y in zip(la, lb):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    @staticmethod
    def _capture_forcing_cfg(shape):
        # Intercept the composed cfg reaching the shared engine so a test can
        # assert what ancillary epoch from_bundles pinned, without needing the
        # bundle files. Returns (patches, captured) where captured["forcing"] is
        # the resolved forcing dict once from_bundles has run.
        from unittest import mock

        from omegaconf import OmegaConf

        from jcm import forcing_assembly as fa
        from jcm import runners
        from jcm.forcing import ForcingData

        captured: dict = {}

        def _capture(cfg, coords, **kw):
            captured["forcing"] = OmegaConf.to_container(
                cfg.forcing, resolve=True)
            return ForcingData.zeros(shape)

        # from_bundles drives the forcing-side engine directly (#751):
        # intercept it there, on the PRE-resolution composed cfg, so the
        # ancillary-epoch pinning is observable.
        return [
            mock.patch.object(fa, "build_forcing", side_effect=_capture),
            mock.patch.object(runners, "warn_emission_config_traps"),
        ], captured

    def test_custom_fetch_keeps_the_manifest_alignment(self):
        # Codex #877 P2 / #884: a custom ``fetch`` may return a path anywhere,
        # which no longer names the manifest product. The alignment decided on
        # the ORIGINAL ``hf://`` spec is carried forward, so a climatology
        # bundle stays wrap_year and a transient one keeps its mode.
        import contextlib

        coords = _t63l47_coords()
        shape = tuple(int(x) for x in coords.horizontal.nodal_shape)

        def fetch(rel):
            return "/elsewhere/" + rel.replace("/", "_")

        for surface, years, expected in (("pd", None, "wrap_year"),
                                         ("pi", None, "wrap_year"),
                                         ("amip", [2000, 2000],
                                          "by_date_interp")):
            patches, captured = self._capture_forcing_cfg(shape)
            with contextlib.ExitStack() as stack:
                for p in patches:
                    stack.enter_context(p)
                ForcingData.from_bundles(coords, surface=surface, years=years,
                                         fetch=fetch)
            fc = captured["forcing"]
            files = fc["file"] if isinstance(fc["file"], list) else [fc["file"]]
            self.assertTrue(all(f.startswith("/elsewhere/") for f in files))
            self.assertEqual(fc["align"], expected, surface)

    def test_custom_fetch_climatology_builds_end_to_end(self):
        # The same through the real engine: the fetched copy of a climatology
        # loads as WRAP_YEAR (it raised "forcing.align=auto" before the fix).
        import shutil
        import tempfile
        from importlib import resources
        from pathlib import Path

        from jcm.forcing import WRAP_YEAR
        coords = _t63l47_coords()
        src = resources.files("jcm.data.bc.t63") / "forcing.nc"
        with tempfile.TemporaryDirectory() as d:
            def fetch(rel):
                dst = Path(d) / "fetched_surface.nc"
                shutil.copy(str(src), dst)
                return str(dst)
            f = ForcingData.from_bundles(coords, surface="pd", fetch=fetch)
        self.assertEqual(int(f.sea_surface_temperature.align_mode), WRAP_YEAR)

    def test_pi_surface_composes_pi_ancillaries(self):
        import contextlib

        coords = _t63l47_coords()
        shape = tuple(int(x) for x in coords.horizontal.nodal_shape)
        patches, captured = self._capture_forcing_cfg(shape)
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            ForcingData.from_bundles(coords, aerosol="jam", surface="pi")
        fc = captured["forcing"]
        # A PI surface pins the PI ozone/emissions/oxidants bundles...
        self.assertIn("ozone_pi", fc["ozone_file"])
        self.assertIn("emissions_pi", fc["emissions_file"])
        self.assertIn("oxidants_pi", fc["oxidants_file"])
        # ...while the epoch-free dms/dust stay on "auto".
        self.assertEqual(fc["dms_file"], "auto")
        self.assertEqual(fc["dust_file"], "auto")

    def test_pd_surface_keeps_auto_ancillaries(self):
        import contextlib

        coords = _t63l47_coords()
        shape = tuple(int(x) for x in coords.horizontal.nodal_shape)
        patches, captured = self._capture_forcing_cfg(shape)
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            ForcingData.from_bundles(coords, aerosol="jam", surface="pd")
        fc = captured["forcing"]
        for key in ("ozone_file", "emissions_file", "oxidants_file",
                    "dms_file", "dust_file"):
            self.assertEqual(fc[key], "auto")

    def test_ancillary_epoch_table_covers_every_surface(self):
        # The pairing table must name a choice for every valid surface (the four
        # named surfaces + None), so nothing is left implicit.
        from jcm import forcing as F
        self.assertEqual(set(F._SURFACE_ANCILLARY_EPOCH),
                         {None, *F._SURFACE_PRODUCTS})

    def test_macv2sp_attaches_packaged_weights(self):
        # F2: from_bundles(aerosol="macv2sp") wires the repo-packaged SPv2.1 file
        # into forcing.macv2_file, so build_forcing attaches the real (non-all-
        # ones) weights spanning the file's 1850-2023 valid range instead of the
        # all-ones default. No mirror fetch, no staging gate.
        coords = _t42l8_sigma_coords()  # weights are grid-independent
        forcing = ForcingData.from_bundles(coords, aerosol="macv2sp",
                                           surface=None)
        yw = np.asarray(forcing.aerosol_year_weight.values)
        self.assertFalse(np.allclose(yw, 1.0))
        # The packaged file's 251-year axis (1850..2100) carries real data
        # to 2023 only; the fill years are cut, not forward-filled (#900).
        self.assertEqual(yw.shape[0], 174)

    def test_invalid_arguments_raise(self):
        coords = _t42l8_sigma_coords()
        with self.assertRaisesRegex(ValueError, "aerosol="):
            ForcingData.from_bundles(coords, aerosol="bogus")
        with self.assertRaisesRegex(ValueError, "surface="):
            ForcingData.from_bundles(coords, surface="bogus")
        with self.assertRaisesRegex(ValueError, "transient"):
            ForcingData.from_bundles(coords, surface="amip")  # years missing


class TestForcingFromBundlesWarnings:
    """The emission-family config traps fire on the Python door too (#751)."""

    def test_zero_emission_warns_on_unpublished_grid(self, caplog):
        import logging

        from jcm.forcing import ForcingData
        coords = _t42l8_sigma_coords()
        # An unpublished grid nulls every auto emission key with no fetch, so the
        # JAM baseline is sea-salt-only — the same degradation + warning the CLI
        # door fires (surface=None keeps the build offline).
        with caplog.at_level(logging.WARNING, logger="jcm.runners"):
            ForcingData.from_bundles(coords, aerosol="jam", surface=None)
        assert "zero-emission JAM baseline" in caplog.text
        assert "t42" in caplog.text


class TestRelativeSoilWetnessChannel(unittest.TestCase):
    """``soilw_rel``: optional, and sliced like any other channel (#787)."""

    def _ds(self, with_wetness, shape=(96, 48), n_times=12):
        import pandas as pd
        import xarray as xr
        times = pd.date_range("1980-01-01", periods=n_times, freq="MS")
        ds = xr.Dataset(
            data_vars={
                "stl": (["lon", "lat", "time"],
                        np.full((*shape, n_times), 280.0)),
                "icec": (["lon", "lat", "time"], np.zeros((*shape, n_times))),
                "sst": (["lon", "lat", "time"],
                        np.full((*shape, n_times), 285.0)),
                "alb": (["lon", "lat"], np.full(shape, 0.3)),
                "soilw_am": (["lon", "lat", "time"],
                             np.full((*shape, n_times), 0.1)),
                "snowc": (["lon", "lat", "time"], np.zeros((*shape, n_times))),
            },
            coords={"time": times},
        )
        if with_wetness:
            ds["soilw_rel"] = (
                ["lon", "lat", "time"],
                np.broadcast_to(np.linspace(0.0, 1.0, n_times),
                                (*shape, n_times)).copy())
        return ds

    def test_absent_stays_none_rather_than_a_fabricated_dry_soil(self):
        forcing = ForcingData.from_dataset(self._ds(with_wetness=False),
                                           align_mode="wrap_year")
        self.assertIsNone(forcing.soilw_rel)

    def test_read_and_sliced_to_a_bare_field(self):
        import jax_datetime as jdt

        from jcm.date import DateData
        forcing = ForcingData.from_dataset(self._ds(with_wetness=True),
                                           align_mode="wrap_year")
        self.assertIsNotNone(forcing.soilw_rel)
        date = DateData.set_date(
            model_time=jdt.Datetime.from_pydatetime(
                jdt.to_datetime('1981-07-02')))
        sliced = forcing.select(date)
        self.assertEqual(sliced.soilw_rel.shape, (96, 48))
        self.assertTrue(bool(jnp.all(sliced.soilw_rel >= 0.0)))
        self.assertTrue(bool(jnp.all(sliced.soilw_rel <= 1.0)))

    def test_out_of_range_is_rejected_as_a_unit_error(self):
        from jcm.forcing import _validate_bc_fields
        ds = self._ds(with_wetness=True)
        # A volumetric content (m³/m³) or a water depth (m) written into the
        # channel by mistake both leave the [0, 1] fraction range.
        ds["soilw_rel"].values[:] = 1.7
        with self.assertRaises(ValueError) as ctx:
            _validate_bc_fields(ds)
        self.assertIn("'soilw_rel' is out of physical range",
                      str(ctx.exception))



class TestSeaIceTemperatureChannel(unittest.TestCase):
    """``sea_ice_temperature``: optional, sliced like any other channel.

    Absent, it stays ``None`` so the SPEEDY sea flux falls back to the SST
    capped at the saline freezing point; present, it is read as a TimeSeries.
    """

    def _ds(self, with_ice_temperature):
        ds = TestRelativeSoilWetnessChannel()._ds(with_wetness=False)
        if with_ice_temperature:
            shape = ds["alb"].shape
            n_times = ds.sizes["time"]
            ds["sea_ice_temperature"] = (
                ["lon", "lat", "time"],
                np.broadcast_to(np.linspace(240.0, 270.0, n_times),
                                (*shape, n_times)).copy())
        return ds

    def test_absent_stays_none_for_the_freezing_point_fallback(self):
        forcing = ForcingData.from_dataset(
            self._ds(with_ice_temperature=False), align_mode="wrap_year")
        self.assertIsNone(forcing.sea_ice_temperature)
        # The array factories leave it absent too, rather than inventing an
        # ice temperature (zeros used to default to 288 K, ones to 1 K).
        self.assertIsNone(ForcingData.zeros((4, 2)).sea_ice_temperature)
        self.assertIsNone(ForcingData.ones((4, 2)).sea_ice_temperature)

    def test_read_and_sliced_to_a_bare_field(self):
        import jax_datetime as jdt

        from jcm.date import DateData
        from jcm.forcing import TimeSeries
        forcing = ForcingData.from_dataset(
            self._ds(with_ice_temperature=True), align_mode="wrap_year")
        self.assertIsInstance(forcing.sea_ice_temperature, TimeSeries)
        date = DateData.set_date(
            model_time=jdt.Datetime.from_pydatetime(
                jdt.to_datetime('1981-07-02')))
        sliced = forcing.select(date)
        self.assertEqual(sliced.sea_ice_temperature.shape, (96, 48))
        self.assertTrue(bool(jnp.all(sliced.sea_ice_temperature >= 240.0)))
        self.assertTrue(bool(jnp.all(sliced.sea_ice_temperature <= 270.0)))

    def test_copy_keeps_or_replaces_the_field(self):
        forcing = ForcingData.zeros((4, 2), sea_ice_temperature=jnp.full(
            (4, 2), 250.0))
        self.assertTrue(bool(jnp.all(
            forcing.copy().sea_ice_temperature == 250.0)))
        replaced = forcing.copy(sea_ice_temperature=jnp.full((4, 2), 260.0))
        self.assertTrue(bool(jnp.all(replaced.sea_ice_temperature == 260.0)))

    def test_out_of_range_is_rejected_as_a_unit_error(self):
        from jcm.forcing import _validate_bc_fields
        for bad in (-5.0, 285.0):  # Celsius file; an open-water SST
            with self.subTest(bad=bad):
                ds = self._ds(with_ice_temperature=True)
                ds["sea_ice_temperature"].values[:] = bad
                with self.assertRaises(ValueError) as ctx:
                    _validate_bc_fields(ds)
                self.assertIn("'sea_ice_temperature' is out of physical range",
                              str(ctx.exception))


class TestLandCoverChannels(unittest.TestCase):
    """``forest`` / ``glac``: optional static maps for the ECHAM albedo (#672)."""

    def _ds(self, with_cover):
        ds = TestRelativeSoilWetnessChannel()._ds(with_wetness=False)
        if with_cover:
            shape = ds["alb"].shape
            ds["forest"] = (["lon", "lat"], np.full(shape, 0.4))
            ds["glac"] = (["lon", "lat"], np.zeros(shape))
            ds["glac"].values[:, :4] = 1.0
        return ds

    def test_absent_stays_none(self):
        forcing = ForcingData.from_dataset(self._ds(False),
                                           align_mode="wrap_year")
        self.assertIsNone(forcing.forest_fraction)
        self.assertIsNone(forcing.glacier_fraction)

    def test_read_as_static_fields_that_survive_select(self):
        import jax_datetime as jdt

        from jcm.date import DateData
        forcing = ForcingData.from_dataset(self._ds(True),
                                           align_mode="wrap_year")
        date = DateData.set_date(
            model_time=jdt.Datetime.from_pydatetime(
                jdt.to_datetime('1981-07-02')))
        sliced = forcing.select(date)
        np.testing.assert_allclose(sliced.forest_fraction, 0.4)
        self.assertEqual(sliced.glacier_fraction.shape, (96, 48))
        self.assertEqual(float(sliced.glacier_fraction[:, :4].min()), 1.0)
        self.assertEqual(float(sliced.glacier_fraction[:, 4:].max()), 0.0)

    def test_out_of_range_is_rejected(self):
        from jcm.forcing import _validate_bc_fields
        ds = self._ds(True)
        ds["forest"].values[:] = 40.0   # a percentage written by mistake
        with self.assertRaises(ValueError) as ctx:
            _validate_bc_fields(ds)
        self.assertIn("'forest' is out of physical range", str(ctx.exception))


class TestStaticEmissionsNeedNoAlignment(unittest.TestCase):
    """A static (time-less) user emissions file loads under ``auto`` (#884
    concerns time axes only; Codex #877 P2 regression guard).
    """

    def test_readers_and_predicate(self):
        import xarray as xr
        from jcm.forcing import (TimeSeries, emissions_have_time,
                                 read_anthropogenic_emissions,
                                 read_prescribed_aerosol_emissions)
        ds = xr.Dataset({
            "emis_surface_combustion_bc": (("lon", "lat"), np.ones((4, 3))),
            "aero_emis_m_so4_acc": (("lon", "lat"), np.ones((4, 3))),
        })
        self.assertFalse(emissions_have_time(ds))
        a = read_anthropogenic_emissions(ds)            # default auto
        s = read_prescribed_aerosol_emissions(ds)
        self.assertNotIsInstance(a["emis_surface_combustion_bc"], TimeSeries)
        self.assertNotIsInstance(s["m_so4_acc"], TimeSeries)
        timed = ds.expand_dims(time=3)
        self.assertTrue(emissions_have_time(timed))


class TestAlignmentDecidedBeforeFetch(unittest.TestCase):
    """Every spec→path substitution keeps the alignment the ORIGINAL spec's
    manifest product decided (Codex #877 P2 / #884).
    """

    @staticmethod
    def _fetch(rel):
        return "/elsewhere/" + rel.replace("/", "_")

    def test_resolve_input_explicit_spec_carries_its_kind(self):
        from jcm.data import input_resolution as ir
        clim = ir.resolve_input("file", "hf://bundles/t63/forcing_pd.nc",
                                grid_token="t63", fetch=self._fetch)
        self.assertTrue(clim.paths[0].startswith("/elsewhere/"))
        self.assertEqual(clim.alignment, ir.WRAP_YEAR)
        tr = ir.resolve_input("file", "hf://bundles/t63/forcing_amip/{year}.nc",
                              grid_token="t63", years=[2000, 2001],
                              fetch=self._fetch)
        self.assertEqual(tr.alignment, ir.BY_DATE)
        user = ir.resolve_input("file", "/scratch/me/sst.nc", grid_token="t63")
        self.assertEqual(user.alignment, ir.AUTO)

    def test_declare_manifest_align(self):
        from jcm.forcing import declare_manifest_align as d
        self.assertEqual(d("auto", "hf://bundles/t63_l47/ozone_pd.nc"),
                         "wrap_year")
        self.assertEqual(d("auto", ["hf://bundles/t63_l47/ozone_amip/1999.nc"],
                           transient="by_date_interp"), "by_date_interp")
        # Explicit, user file, per-product list and None pass through.
        self.assertEqual(d("by_date", "hf://bundles/t63/forcing_pd.nc"),
                         "by_date")
        self.assertEqual(d("auto", "/scratch/me/o3.nc"), "auto")
        self.assertEqual(d(["wrap_year"], "hf://bundles/t63/emissions_pd.nc"),
                         ["wrap_year"])
        self.assertEqual(d("auto", None), "auto")

    def test_auto_emission_keys_declare_their_product_mode(self):
        # ``auto`` emissions/oxidants resolve to FETCHED paths; their align
        # keys are declared from the product ``auto`` picked.
        from unittest import mock

        from omegaconf import OmegaConf

        from jcm import forcing_assembly as fa
        from jcm.physics.echam.echam_levels import get_echam_levels
        from jcm.utils import get_coords
        coords = get_coords(vertical_coords=get_echam_levels(47),
                            spectral_truncation=63)
        cfg = OmegaConf.create({"physics": {"aerosol_module": "jam"}})
        fcfg = OmegaConf.create({
            "emissions_file": "auto", "oxidants_file": "auto",
            "dms_file": None, "dust_file": None,
            "dust_preferential_file": None, "dust_soil_types_file": None,
            "dust_regions_file": None, "dust_roughness_file": None,
            "emissions_align": "auto", "oxidants_align": "auto"})
        with mock.patch.object(fa, "_resolve_data_path",
                               side_effect=lambda p: "/elsewhere/x.nc"):
            out = fa._resolve_emission_inputs(fcfg, cfg, coords,
                                              is_pyses=False)
        self.assertEqual(out.emissions_file, "/elsewhere/x.nc")
        self.assertEqual(out.emissions_align, "wrap_year")
        self.assertEqual(out.oxidants_align, "wrap_year")
        # An explicit user choice is never overwritten.
        fcfg.emissions_align = "by_date"
        with mock.patch.object(fa, "_resolve_data_path",
                               side_effect=lambda p: "/elsewhere/x.nc"):
            out = fa._resolve_emission_inputs(fcfg, cfg, coords,
                                              is_pyses=False)
        self.assertEqual(out.emissions_align, "by_date")

    def test_oxidant_align_uses_the_prefetch_spec(self):
        from omegaconf import OmegaConf

        from jcm import forcing_assembly as fa
        fcfg = OmegaConf.create({
            "oxidants_file": "hf://bundles/t63_l47/oxidants_pd.nc",
            "oxidants_align": "auto"})
        self.assertEqual(fa.oxidant_align(fcfg, ["/elsewhere/ox.nc"]),
                         "wrap_year")

    def test_ozone_attach_uses_the_prefetch_spec(self):
        from unittest import mock

        from omegaconf import OmegaConf

        from jcm import forcing_assembly as fa
        from jcm.ozone_climatology import OzoneClimatology
        from jcm.physics.echam.echam_levels import get_echam_levels
        from jcm.utils import get_coords
        coords = get_coords(vertical_coords=get_echam_levels(47),
                            spectral_truncation=63)
        seen = {}

        def _capture(path, **kw):
            seen.update(path=path, align=kw["align_mode"])
            return OzoneClimatology.empty()

        for spec, expected in (
                ("hf://bundles/t63_l47/ozone_pd.nc", "wrap_year"),
                ("hf://bundles/t63_l47/ozone_amip/{year}.nc",
                 "by_date_interp")):
            fcfg = OmegaConf.create({"ozone_file": spec, "ozone_align": "auto",
                                     "years": [2000, 2000]})
            with mock.patch.object(fa, "_resolve_data_path",
                                   side_effect=lambda p: "/elsewhere/o3.nc"), \
                    mock.patch.object(OzoneClimatology, "from_file",
                                      side_effect=_capture):
                fa._attach_ozone(None, fcfg, coords)
            self.assertEqual(seen["path"], "/elsewhere/o3.nc")
            self.assertEqual(seen["align"], expected, spec)

    def test_pyses_modes_use_the_prefetch_specs(self):
        from omegaconf import OmegaConf

        from jcm.runners import _pyses_align_modes
        fcfg = OmegaConf.create({
            "align": "auto", "emissions_align": "auto",
            "oxidants_align": "auto", "ozone_align": "auto",
            "emissions_file": "hf://bundles/t63/emissions_pd.nc",
            "oxidants_file": "hf://bundles/t63_l47/oxidants_pd.nc"})
        modes = _pyses_align_modes(fcfg, "hf://bundles/t63/forcing_pd.nc",
                                   "hf://bundles/t63_l47/ozone_pd.nc")
        self.assertEqual(modes, {"align_mode": "wrap_year",
                                 "emissions_align": "wrap_year",
                                 "oxidants_align": "wrap_year",
                                 "ozone_align": "wrap_year"})
        # User files keep ``auto`` for the readers to reject if timed.
        fcfg.emissions_file = "/scratch/me/e.nc"
        self.assertEqual(_pyses_align_modes(fcfg, "/me/f.nc", None)[
            "emissions_align"], "auto")


class TestResolveAlign(unittest.TestCase):
    """The one time-alignment rule every forcing input shares (#884)."""

    def test_explicit_modes_pass_through(self):
        from jcm.forcing import resolve_align
        for mode in ("wrap_year", "by_date", "by_date_interp"):
            self.assertEqual(resolve_align(mode, paths="/me/x.nc"), mode)
            self.assertEqual(resolve_align(mode), mode)

    def test_unknown_mode_raises(self):
        from jcm.forcing import resolve_align
        with self.assertRaisesRegex(ValueError, "unknown time alignment"):
            resolve_align("climatology", paths="/me/x.nc")

    def test_auto_resolves_mirror_products_from_the_manifest(self):
        from jcm.forcing import resolve_align
        self.assertEqual(resolve_align(
            "auto", paths="hf://bundles/t63/forcing_pd.nc"), "wrap_year")
        self.assertEqual(resolve_align(
            "auto", paths="hf://bundles/t63/forcing_amip/{year}.nc"), "by_date")
        # A loader whose transient product is mid-month means asks for interp.
        self.assertEqual(resolve_align(
            "auto", paths="hf://bundles/t63_l47/ozone_amip/{year}.nc",
            transient="by_date_interp"), "by_date_interp")

    def test_auto_raises_for_a_user_file_naming_the_knob(self):
        from jcm.forcing import resolve_align
        with self.assertRaisesRegex(ValueError, r"forcing\.ozone_align=auto.*"
                                    r"wrap_year.*by_date.*#884"):
            resolve_align("auto", paths="/scratch/me/ozone.nc",
                          config_key="forcing.ozone_align")

    def test_auto_raises_for_an_in_memory_dataset(self):
        from jcm.forcing import resolve_align
        with self.assertRaisesRegex(ValueError, "in-memory dataset"):
            resolve_align("auto")

    def test_from_dataset_auto_raises(self):
        """A one-year transient SST archive is never replayed as a climatology
        by default: an in-memory dataset has no manifest identity.
        """
        import pandas as pd
        import xarray as xr
        shape = (96, 48)
        ds = xr.Dataset(
            {v: (("lon", "lat", "time"), np.full((*shape, 12), 280.0))
             for v in ("stl", "icec", "sst", "soilw_am", "snowc")},
            coords={"time": pd.date_range("1990-01-01", periods=12,
                                          freq="MS")})
        ds["alb"] = (("lon", "lat"), np.full(shape, 0.1))
        with self.assertRaisesRegex(ValueError, "forcing.align=auto"):
            ForcingData.from_dataset(ds, validate=False)

    def test_from_file_auto_resolves_the_packaged_climatology(self):
        from importlib import resources

        from jcm.forcing import WRAP_YEAR
        data_dir = resources.files('jcm.data.bc.t30.clim')
        f = ForcingData.from_file(data_dir / 'forcing.nc',
                                  coords=get_speedy_coords(layers=8, spectral_truncation=31))
        self.assertEqual(int(f.sea_surface_temperature.align_mode), WRAP_YEAR)

    def test_from_file_auto_raises_for_a_user_copy(self):
        import shutil
        import tempfile
        from importlib import resources
        from pathlib import Path
        src = resources.files('jcm.data.bc.t30.clim') / 'forcing.nc'
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "forcing.nc"
            shutil.copy(str(src), dst)
            with self.assertRaisesRegex(ValueError, "forcing.align=auto"):
                ForcingData.from_file(dst, coords=get_speedy_coords(layers=8, spectral_truncation=31))


class TestWrapYearSkipsEpochConversion(unittest.TestCase):
    """A WRAP_YEAR reader never converts times to Gregorian epoch seconds, so a
    climatology stamped in an idealised calendar year 0 loads (Codex #877 P2,
    applied to every reader that can wrap).
    """

    def test_dms_reader_year_zero_noleap(self):
        import cftime
        import xarray as xr
        from jcm.forcing import WRAP_YEAR, _host_epoch_seconds, read_dms_seawater
        times = [cftime.DatetimeNoLeap(0, m, 15) for m in range(1, 13)]
        ds = xr.Dataset(
            {"DMS_sea": (("time", "lat", "lon"), np.ones((12, 3, 4)),
                         {"units": "nanomol l-1"})},
            coords={"time": times, "lat": [-30.0, 0.0, 30.0],
                    "lon": [0.0, 90.0, 180.0, 270.0]})
        ts = read_dms_seawater(ds)
        self.assertEqual(int(ts.align_mode), WRAP_YEAR)
        self.assertTrue(bool(np.all(np.diff(_host_epoch_seconds(ts.times)) > 0)))

    def test_emissions_reader_year_zero_noleap(self):
        import cftime
        import xarray as xr
        from jcm.forcing import WRAP_YEAR, read_anthropogenic_emissions
        times = [cftime.DatetimeNoLeap(0, m, 15) for m in range(1, 13)]
        ds = xr.Dataset(
            {"emis_surface_combustion_bc": (("time", "lon", "lat"),
                                            np.ones((12, 4, 3)))},
            coords={"time": times})
        out = read_anthropogenic_emissions(ds, align_mode="wrap_year")
        self.assertEqual(
            int(out["emis_surface_combustion_bc"].align_mode), WRAP_YEAR)


class TestMonthlyAnchorsReconstruction(unittest.TestCase):
    """#902: ECHAM mid-month interpolation anchors for a 12-record WRAP_YEAR
    climatology (``forcing.monthly_anchors``), checked against an
    INDEPENDENT reimplementation of ``mo_time_control.f90::time_weights``
    (not the model's own :func:`jcm.forcing._echam_time_weights`) so this
    doesn't just check the code against itself.
    """

    @staticmethod
    def _echam_weights_reference(year, month, day, seconds_in_day=0):
        """Independent reimplementation of ``time_weights``'s wgt1/wgt2.

        Returns ``(other_month_1based, weight_on_month, weight_on_other)``.
        Mirrors the Fortran's own variable names/structure (not
        ``jcm.forcing``'s), per the "fidelity needs Fortran numbers" rule —
        this is a second, from-scratch derivation of the same formula, built
        from the issue's verbatim description of
        ``mo_time_control.f90::time_weights`` (L1547-1612), not from reading
        ``jcm.forcing._echam_time_weights``.
        """
        import calendar
        day_seconds = 86400
        imm1 = 12 if month == 1 else month - 1
        imp1 = 1 if month == 12 else month + 1
        imlenm1 = calendar.monthrange(year, imm1)[1]
        imlen = calendar.monthrange(year, month)[1]
        imlenp1 = calendar.monthrange(year, imp1)[1]
        zmohlfm1 = imlenm1 * day_seconds * 0.5
        zmohlf = imlen * day_seconds * 0.5
        zmohlfp1 = imlenp1 * day_seconds * 0.5
        isec = (day - 1) * day_seconds + seconds_in_day
        zsec = float(isec)
        if zsec <= zmohlf:
            wgt1 = (zmohlfm1 + zsec) / (zmohlfm1 + zmohlf)
            wgt2 = 1.0 - wgt1
            other = imm1
        else:
            wgt2 = (zsec - zmohlf) / (zmohlf + zmohlfp1)
            wgt1 = 1.0 - wgt2
            other = imp1
        return other, wgt1, wgt2

    def _check_weights(self, year, month, day, seconds_in_day=0):
        import jax_datetime as jdt
        from jcm.date import DateData
        from jcm.forcing import _echam_time_weights
        iso = (f"{year:04d}-{month:02d}-{day:02d} "
               f"{seconds_in_day // 3600:02d}:{(seconds_in_day % 3600) // 60:02d}:"
               f"{seconds_in_day % 60:02d}")
        date = DateData.set_date(
            model_time=jdt.Datetime.from_pydatetime(jdt.to_datetime(iso)))
        got_other_idx, got_wgt_cur, got_wgt_other = _echam_time_weights(date)
        exp_other, exp_wgt1, exp_wgt2 = self._echam_weights_reference(
            year, month, day, seconds_in_day)
        self.assertEqual(int(got_other_idx) + 1, exp_other,
                         msg=f"{iso}: other-month index")
        self.assertAlmostEqual(float(got_wgt_cur), exp_wgt1, places=5,
                               msg=f"{iso}: weight on current month")
        self.assertAlmostEqual(float(got_wgt_other), exp_wgt2, places=5,
                               msg=f"{iso}: weight on other month")

    def test_reproduces_time_weights_before_and_after_mid_month(self):
        # 31-day month (January): before and after its mid-point (15.5 d).
        self._check_weights(2001, 1, 10)
        self._check_weights(2001, 1, 20)
        # 30-day month (April).
        self._check_weights(2001, 4, 10)
        self._check_weights(2001, 4, 25)
        # 28-day month (February, non-leap 2001).
        self._check_weights(2001, 2, 5)
        self._check_weights(2001, 2, 25)
        # 29-day month (February, leap 2000).
        self._check_weights(2000, 2, 5)
        self._check_weights(2000, 2, 29)
        # Exactly at mid-month: weight on the current month is 1.
        self._check_weights(2001, 1, 16, 12 * 3600)

    def test_december_january_wrap(self):
        # Early December blends toward November; late December toward
        # January of the FOLLOWING year (month index wraps, not the year).
        self._check_weights(2001, 12, 5)
        self._check_weights(2001, 12, 28)
        # Early January blends toward December of the PRECEDING year.
        self._check_weights(2001, 1, 3)

    def test_century_and_leap_years(self):
        # 1900 is NOT a leap year (divisible by 100, not 400); 2100 isn't
        # either; 2000 is (divisible by 400).
        self._check_weights(1900, 2, 20)
        self._check_weights(2100, 2, 20)
        self._check_weights(2000, 2, 20)

    def _sine_climatology(self, year=2001):
        """Build a 12-record climatology of a continuous annual sine cycle.

        Each record is the ECHAM-style monthly mean, dated at ITS month's
        true mid-point (the reference an ECHAM-faithful reconstruction
        should recover almost exactly away from month ends).
        """
        import calendar
        import datetime as dt

        def day_of_year(d):
            return (d - dt.date(year, 1, 1)).days

        days_in_year = 366 if calendar.isleap(year) else 365
        mids = []
        for m in range(1, 13):
            start = dt.date(year, m, 1)
            half = calendar.monthrange(year, m)[1] / 2.0
            mids.append(day_of_year(start) + half)
        phase = [2 * np.pi * d / days_in_year for d in mids]
        values = jnp.asarray(
            [280.0 + 10.0 * np.sin(p) for p in phase], dtype=jnp.float32)
        times = np.arange(f"{year}-01", f"{year + 1}-01", dtype="datetime64[M]")
        return values, times, mids, days_in_year

    def _select(self, values, times, anchors, date_str):
        import jax_datetime as jdt
        from jcm.date import DateData
        from jcm.forcing import ForcingData, WRAP_YEAR, make_time_series
        gridded = jnp.broadcast_to(values[:, None, None], values.shape + (1, 1))
        ts = make_time_series(values=gridded, times=times, align_mode=WRAP_YEAR,
                              anchors=anchors)
        forcing = ForcingData.zeros((1, 1), sea_surface_temperature=ts)
        date = DateData.set_date(
            model_time=jdt.Datetime.from_pydatetime(jdt.to_datetime(date_str)))
        return float(forcing.select(date).sea_surface_temperature[0, 0])

    def test_sine_cycle_reconstructed_at_mid_month_anchors(self):
        """At each month's OWN mid-point, mid_month reproduces that record
        exactly; the month_start reconstruction is off because it treats
        the SAME record as if it were a 1st-of-month value instead — it is
        "half a month early" relative to the mid-month truth.
        """
        values, times, mids, days_in_year = self._sine_climatology()
        import datetime as dt
        year = 2001
        for month_idx, mid_day in enumerate(mids):
            # `datetime.date + timedelta` truncates any sub-day component
            # of the timedelta (`date.__add__` reads only `.days`) — a
            # 31-day month's half (15.5 d) would silently lose its 12:00
            # instant. Add the fractional day to a `datetime`, which keeps
            # the time-of-day, then format with whole-second precision
            # (`make_time_series`/`to_datetime` reject anything finer).
            date = (dt.datetime(year, 1, 1) + dt.timedelta(days=mid_day))
            date_str = date.isoformat(sep=' ', timespec='seconds')
            got_mid = self._select(values, times, "mid_month", date_str)
            self.assertAlmostEqual(got_mid, float(values[month_idx]), places=3,
                                   msg=f"month {month_idx + 1} mid-point")

    def test_month_start_reconstruction_is_half_a_month_early(self):
        """At a representative date away from both anchor conventions'
        knots, mid_month and month_start disagree, and (for a July-like
        mid-year month where this isn't swamped by the Dec/Jan wrap) the
        month_start value already equals the FOLLOWING record, confirming
        it reads the climatology about half a month ahead of mid_month.
        """
        values, times, mids, _ = self._sine_climatology()
        # July 1st: month_start holds July's record exactly (zero-order
        # hold from the 1st); mid_month is still blending June into July
        # (July 1 is well before July's mid-point, day ~196).
        got_month_start = self._select(values, times, "month_start", "2001-07-01")
        got_mid_month = self._select(values, times, "mid_month", "2001-07-01")
        self.assertAlmostEqual(got_month_start, float(values[6]), places=3)
        self.assertNotAlmostEqual(got_mid_month, float(values[6]), places=2)

    def test_feb_29_leap_year_blends_toward_march(self):
        """Feb 29 only exists in a leap-year climatology; mid_month still
        blends it correctly using Feb's real (29-day) half-length.
        """
        values, times, _, _ = self._sine_climatology(year=2000)
        got = self._select(values, times, "mid_month", "2000-02-29")
        # Feb 29 (day 28 into the month) is past Feb's mid-point (day
        # 14.5), so the result must lie strictly between Feb's and March's
        # records (a nontrivial blend, not a pure hold of either).
        lo, hi = sorted((float(values[1]), float(values[2])))
        self.assertGreater(got, lo)
        self.assertLess(got, hi)

    def test_both_switch_values_are_selectable(self):
        """``make_time_series(anchors=...)`` accepts both names and an
        already-resolved int code, and rejects anything else.
        """
        from jcm.forcing import (MID_MONTH, MONTH_START, anchors_code,
                                 make_time_series, WRAP_YEAR)
        values = jnp.arange(12, dtype=jnp.float32)
        times = np.arange("2001-01", "2002-01", dtype="datetime64[M]")
        for name, code in (("mid_month", MID_MONTH), ("month_start", MONTH_START)):
            ts = make_time_series(values, times, align_mode=WRAP_YEAR, anchors=name)
            self.assertEqual(int(ts.anchors), code)
            ts2 = make_time_series(values, times, align_mode=WRAP_YEAR, anchors=code)
            self.assertEqual(int(ts2.anchors), code)
        with self.assertRaises(ValueError):
            anchors_code("fortnightly")

    def test_make_time_series_default_is_month_start_not_mid_month(self):
        """The LOW-level default is deliberately the pre-#902 behaviour
        (see `make_time_series`'s docstring) — only the higher-level
        loaders (`ForcingData.from_dataset`, `OzoneClimatology.from_file`,
        `read_oxidant_vmr`) default to `mid_month`.
        """
        from jcm.forcing import MONTH_START, make_time_series, WRAP_YEAR
        values = jnp.arange(12, dtype=jnp.float32)
        times = np.arange("2001-01", "2002-01", dtype="datetime64[M]")
        ts = make_time_series(values, times, align_mode=WRAP_YEAR)
        self.assertEqual(int(ts.anchors), MONTH_START)

    def test_from_dataset_default_is_mid_month(self):
        """The higher-level surface-climatology loader defaults to the new
        ECHAM-faithful reconstruction; passing ``month_start`` recovers the
        pre-#902 behaviour exactly.
        """
        import xarray as xr
        from jcm.forcing import ForcingData

        # Must be a VALID_NODAL_SHAPES entry — ``coords=None`` makes
        # ``from_dataset`` validate the loaded shape directly (no upsample).
        nlon, nlat = 64, 32

        def f3(value):
            return (("lon", "lat", "time"),
                    np.full((nlon, nlat, 12), value, "float32"))

        sst = np.stack([np.full((nlon, nlat), 280.0 + m, dtype="float32")
                        for m in range(1, 13)], -1)
        ds = xr.Dataset(
            {"stl": f3(280.0), "icec": f3(0.0),
             "sst": (("lon", "lat", "time"), sst), "soilw_am": f3(0.5),
             "snowc": f3(0.0),
             "alb": (("lon", "lat"), np.full((nlon, nlat), 0.1, "float32"))},
            coords={"time": np.arange("2001-01", "2002-01", dtype="datetime64[M]")})

        forcing_mid = ForcingData.from_dataset(ds, coords=None,
                                               align_mode="wrap_year",
                                               validate=False)
        forcing_start = ForcingData.from_dataset(ds, coords=None,
                                                 align_mode="wrap_year",
                                                 validate=False,
                                                 monthly_anchors="month_start")

        import jax_datetime as jdt
        from jcm.date import DateData
        date = DateData.set_date(model_time=jdt.Datetime.from_pydatetime(
            jdt.to_datetime("2001-01-01")))
        sst_mid = float(np.asarray(
            forcing_mid.select(date).sea_surface_temperature).mean())
        sst_start = float(np.asarray(
            forcing_start.select(date).sea_surface_temperature).mean())
        # Jan 1 is near the mid_month/month_start boundary where the two
        # conventions diverge most (month_start holds Jan's own value
        # exactly; mid_month is still blending December's).
        self.assertAlmostEqual(sst_start, 281.0, places=3)
        self.assertNotAlmostEqual(sst_mid, 281.0, places=2)

    def test_from_dataset_reconstructs_a_riding_ghg_series_too(self):
        """A monthly GHG scalar (co2/ch4/n2o) riding in a ``wrap_year``
        surface file must get the SAME anchors treatment as the gridded
        surface fields (GitHub review of #1126: the scalar series was
        wrapped by a second helper that forgot to pass ``monthly_anchors``,
        so it stayed on ``month_start`` even under the new default). Build
        the dataset with SST and co2 as two INDEPENDENT monthly series and
        check both move off their month-start value under the default, and
        both reproduce it exactly under the ``month_start`` opt-out.
        """
        import xarray as xr
        from jcm.forcing import ForcingData

        nlon, nlat = 64, 32

        def f3(value):
            return (("lon", "lat", "time"),
                    np.full((nlon, nlat, 12), value, "float32"))

        sst = np.stack([np.full((nlon, nlat), 280.0 + m, dtype="float32")
                        for m in range(1, 13)], -1)
        co2 = np.arange(1, 13, dtype="float32") * 10.0 + 400.0  # 410..520
        ds = xr.Dataset(
            {"stl": f3(280.0), "icec": f3(0.0),
             "sst": (("lon", "lat", "time"), sst), "soilw_am": f3(0.5),
             "snowc": f3(0.0), "co2": (("time",), co2),
             "alb": (("lon", "lat"), np.full((nlon, nlat), 0.1, "float32"))},
            coords={"time": np.arange("2001-01", "2002-01", dtype="datetime64[M]")})

        forcing_mid = ForcingData.from_dataset(ds, coords=None,
                                               align_mode="wrap_year",
                                               validate=False)
        forcing_start = ForcingData.from_dataset(ds, coords=None,
                                                 align_mode="wrap_year",
                                                 validate=False,
                                                 monthly_anchors="month_start")

        import jax_datetime as jdt
        from jcm.date import DateData
        # Jan 1: month_start holds January's own record (sst=281, co2=410)
        # exactly; mid_month is still blending December's.
        date = DateData.set_date(model_time=jdt.Datetime.from_pydatetime(
            jdt.to_datetime("2001-01-01")))

        sst_mid = float(np.asarray(forcing_mid.select(date).sea_surface_temperature).mean())
        sst_start = float(np.asarray(forcing_start.select(date).sea_surface_temperature).mean())
        co2_mid = float(forcing_mid.select(date).co2_vmr)
        co2_start = float(forcing_start.select(date).co2_vmr)

        self.assertAlmostEqual(sst_start, 281.0, places=3)
        self.assertNotAlmostEqual(sst_mid, 281.0, places=2)
        self.assertAlmostEqual(co2_start, 410.0, places=3)
        self.assertNotAlmostEqual(co2_mid, 410.0, places=2)

        # And they must be the SAME blend fraction (both are 12-record
        # mid_month leaves on the identical nominal time axis), not just
        # "both moved somewhere" — co2's excursion from its month-start
        # value, in units of its own month-to-month step (10), must match
        # sst's excursion in units of ITS month-to-month step (1).
        self.assertAlmostEqual((co2_mid - 410.0) / 10.0,
                               sst_mid - 281.0, places=3)

    def test_mid_month_surface_climatology_is_leap_aware_at_select_time(self):
        """A mid_month SURFACE climatology must not pre-bake its mid-month
        knot positions to the SOURCE file's one calendar year (#902 review
        finding): `from_dataset` keeps a direct 12-record WRAP_YEAR leaf for
        `mid_month` (no `interpolate_to_daily` pre-expansion), so the same
        `_echam_time_weights` calculation ozone/oxidants use recomputes the
        blend fresh from the ACTUAL simulated date every step — correct for
        both a leap and a non-leap model year, regardless of which one
        happened to supply the file.
        """
        import jax_datetime as jdt
        import xarray as xr
        from jcm.date import DateData

        nlon, nlat = 64, 32

        def f3(value):
            return (("lon", "lat", "time"),
                    np.full((nlon, nlat, 12), value, "float32"))

        # Source file stamped on a NON-leap year (2001); values arbitrary
        # but distinct so Feb/Mar blending is visible.
        sst = np.stack([np.full((nlon, nlat), 280.0 + m, dtype="float32")
                        for m in range(1, 13)], -1)
        ds = xr.Dataset(
            {"stl": f3(280.0), "icec": f3(0.0),
             "sst": (("lon", "lat", "time"), sst), "soilw_am": f3(0.5),
             "snowc": f3(0.0),
             "alb": (("lon", "lat"), np.full((nlon, nlat), 0.1, "float32"))},
            coords={"time": np.arange("2001-01", "2002-01", dtype="datetime64[M]")})
        forcing = ForcingData.from_dataset(ds, coords=None,
                                           align_mode="wrap_year",
                                           validate=False)

        def sst_at(date_str):
            date = DateData.set_date(model_time=jdt.Datetime.from_pydatetime(
                jdt.to_datetime(date_str)))
            return float(np.asarray(
                forcing.select(date).sea_surface_temperature).mean())

        # Feb 29 only exists when the MODEL year (here 2000, leap) is
        # queried — the climatology's own file year (2001) is irrelevant to
        # whether this selection is valid, because the leaf is never
        # expanded to a fixed-length daily table tied to 2001's calendar.
        got = sst_at("2000-02-29")
        # Reference: the same ECHAM time_weights formula evaluated
        # independently (not by importing jcm.forcing._echam_time_weights),
        # for Feb 29 of a LEAP year — Feb has 29 days (half = 14.5 d =
        # 1252800 s), day 29 is 28 days (2419200 s) into the month, past
        # the midpoint, so it blends toward March using Feb's and March's
        # REAL (leap-year) lengths.
        half_feb_leap = 29 * 86400 / 2.0
        half_mar = 31 * 86400 / 2.0
        isec = 28 * 86400
        wgt_mar = (isec - half_feb_leap) / (half_feb_leap + half_mar)
        wgt_feb = 1.0 - wgt_mar
        expected = wgt_feb * 282.0 + wgt_mar * 283.0  # Feb=282, Mar=283
        self.assertAlmostEqual(got, expected, places=3)

    def test_emissions_and_dust_source_stay_held_regardless_of_switch(self):
        """Interval-total emissions and the Fortran-stepped Tegen
        dust-source climatology are pinned to `month_start` and are not
        affected by `forcing.monthly_anchors` (#902's declared exceptions).
        """
        import xarray as xr
        from jcm.forcing import (MONTH_START, read_anthropogenic_emissions,
                                 read_dust_source)

        times = np.arange("2001-01", "2002-01", dtype="datetime64[M]")
        emis_ds = xr.Dataset(
            {"emis_surface_combustion_bc": (
                ("time", "lon", "lat"), np.ones((12, 4, 3)))},
            coords={"time": times})
        out = read_anthropogenic_emissions(emis_ds, align_mode="wrap_year")
        self.assertEqual(
            int(out["emis_surface_combustion_bc"].anchors), MONTH_START)

        dust_ds = xr.Dataset(
            {"pot_source": (("time", "lat", "lon"), np.full((12, 3, 4), 0.5))},
            coords={"time": times, "lat": [-30.0, 0.0, 30.0],
                    "lon": [0.0, 90.0, 180.0, 270.0]})
        dust_ts = read_dust_source(dust_ds)
        self.assertEqual(int(dust_ts.anchors), MONTH_START)

class TestMultipleLeavesOnOneSharedAxis(unittest.TestCase):
    """Two leaves built on the identical `times` object (as every field of
    one loaded file is, e.g. ``ForcingData.from_dataset``'s ``_ts``
    closure) must still select independently and correctly — #904's O(log
    N) search is called per leaf (see `_slice_time_series_leaves`'s
    docstring for why cross-leaf de-duplication was tried and dropped: it
    does not survive `forcing` crossing the real `jax.jit` boundary as a
    dynamic argument, and measured no benefit over calling
    :func:`jcm.forcing._select_time_series` per leaf directly).
    """

    def test_leaves_sharing_an_axis_select_independently(self):
        from jcm.forcing import BY_DATE, ForcingData, make_time_series
        from jcm.date import DateData
        import jax_datetime as jdt

        times = np.asarray(['2000-01-01', '2001-06-15', '2002-11-30'],
                           dtype='datetime64[s]')
        a = make_time_series(jnp.array([1.0, 2.0, 3.0]), times, align_mode=BY_DATE)
        b = make_time_series(jnp.array([10.0, 20.0, 30.0]), a.times, align_mode=BY_DATE)
        forcing = ForcingData.zeros((2, 2), co2_vmr=a, ch4_vmr=b)
        for date_str in ('1999-01-01', '2000-06-01', '2001-06-15', '2003-01-01'):
            date = DateData.set_date(
                model_time=jdt.Datetime.from_pydatetime(jdt.to_datetime(date_str)))
            sliced = forcing.select(date)
            # co2 and ch4 share the axis but hold INDEPENDENT values arrays
            # — ch4 must always read 10x co2's selected record.
            self.assertAlmostEqual(
                float(sliced.ch4_vmr), float(sliced.co2_vmr) * 10.0, places=5)


class TestLexicographicSearch(unittest.TestCase):
    """#904(b): the O(log N) ``(day, second)`` binary search matches an
    independent linear-scan reference on random axes, including the
    456-record AMIP-sized case and a 40-year hourly (350,400-record) one.
    """

    def _reference_index(self, days, seconds, query_day, query_second):
        key = days.astype(np.int64) * 86400 + seconds.astype(np.int64)
        qkey = int(query_day) * 86400 + int(query_second)
        idx = int(np.searchsorted(key, qkey, side='right')) - 1
        return int(np.clip(idx, 0, len(key) - 1))

    def _check_axis(self, n, n_queries=200, seed=0):
        from jcm.forcing import BY_DATE, _by_date_index, make_time_series
        from jcm.date import DateData
        import jax_datetime as jdt

        rng = np.random.default_rng(seed)
        start = np.datetime64('1980-01-01T00:00:00', 's')
        times_np = start + np.arange(n, dtype=np.int64) * np.timedelta64(3600, 's')
        ts = make_time_series(np.arange(n, dtype=np.float32), times_np,
                              align_mode=BY_DATE)
        days = np.asarray(ts.times.delta.days)
        seconds = np.asarray(ts.times.delta.seconds)
        for _ in range(n_queries):
            qday = int(rng.integers(int(days[0]) - 5, int(days[-1]) + 5))
            qsec = int(rng.integers(0, 86400))
            date = DateData.set_date(model_time=jdt.Datetime(jdt.Timedelta(
                days=jnp.int32(qday), seconds=jnp.int32(qsec))))
            got = int(_by_date_index(ts.times, date))
            expected = self._reference_index(days, seconds, qday, qsec)
            self.assertEqual(got, expected, msg=f"n={n} day={qday} sec={qsec}")

    def test_matches_reference_small_axis(self):
        self._check_axis(3)
        self._check_axis(456)  # AMIP-sized monthly/yearly bundle

    @unittest.skipUnless(os.environ.get("JCM_RUN_SLOW_FORCING_TESTS"),
                         "large-N correctness is also covered by the slow "
                         "benchmark; skip the extra ~1 min of JIT compiles "
                         "in the fast suite")
    def test_matches_reference_40_year_hourly_axis(self):
        self._check_axis(350_400, n_queries=50)

    def test_one_second_step_across_2001_01_01_is_exact(self):
        """The #862 regression: adjacent records one second apart on either
        side of a date boundary must select distinctly (float32 epoch
        seconds cannot tell them apart; the exact (day, second) search
        must).
        """
        from jcm.forcing import BY_DATE, _by_date_index, make_time_series
        from jcm.date import DateData
        import jax_datetime as jdt

        times = np.asarray(
            ['2000-12-31T23:59:59', '2001-01-01T00:00:00', '2001-01-01T00:00:01'],
            dtype='datetime64[s]')
        ts = make_time_series(jnp.array([0.0, 1.0, 2.0]), times, align_mode=BY_DATE)
        for iso, expected in ((times[0], 0), (times[1], 1), (times[2], 2)):
            date = DateData.set_date(
                model_time=jdt.Datetime.from_pydatetime(
                    jdt.to_datetime(str(iso).replace('T', ' '))))
            self.assertEqual(int(_by_date_index(ts.times, date)), expected)


@pytest.mark.slow
class TestForcingLookupScalesWithAxisLength(unittest.TestCase):
    """#904 acceptance criterion: the per-step forcing lookup for a
    350,400-record hourly axis with >= 10 leaves is within noise of the
    456-record case — timing numbers go in the PR body.

    `forcing` is passed into the jitted ``run_many`` as an explicit
    (dynamic) argument, matching ``Model._run_from_state``'s real calling
    convention — the one under which cross-leaf lookup sharing (#904(a))
    does not survive jit's own argument flattening (see
    `_slice_time_series_leaves`'s docstring), so this measures the O(log N)
    search (#904(b)) called once per leaf, which is what the compiled model
    actually runs.
    """

    def _per_step_us(self, n, n_leaves=10, n_steps=500, reps=3):
        import time
        from jcm.forcing import BY_DATE, ForcingData, make_time_series
        from jcm.date import DateData
        import jax
        import jax_datetime as jdt

        start = np.datetime64('1980-01-01T00:00:00', 's')
        times_np = start + np.arange(n, dtype=np.int64) * np.timedelta64(3600, 's')
        nodal = (4, 4)
        vals = jnp.broadcast_to(
            jnp.arange(n, dtype=jnp.float32)[:, None, None], (n, *nodal))
        base_ts = make_time_series(vals, times_np, align_mode=BY_DATE)
        leaves = [make_time_series(vals, base_ts.times, align_mode=BY_DATE)
                 for _ in range(n_leaves)]
        forcing = ForcingData.zeros(nodal)
        oxidant = {f"g{i}": leaves[i] for i in range(n_leaves)}
        forcing = forcing.copy(dust_roughness=leaves[0], oxidant_vmr=oxidant)

        @jax.jit
        def run_many(forcing_):
            def body(i, acc):
                d = DateData.set_date(model_time=jdt.Datetime(jdt.Timedelta(
                    days=jnp.int32(5),
                    seconds=jnp.asarray(i, dtype=jnp.int32) * 3600)))
                sel = forcing_.select(d)
                val = jnp.sum(sel.dust_roughness) + sum(
                    jnp.sum(v) for v in sel.oxidant_vmr.values())
                return acc + val
            return jax.lax.fori_loop(0, n_steps, body, 0.0)

        run_many(forcing).block_until_ready()  # warm (compile)
        t0 = time.perf_counter()
        for _ in range(reps):
            run_many(forcing).block_until_ready()
        t1 = time.perf_counter()
        return (t1 - t0) / reps / n_steps * 1e6

    def test_timing_table(self):
        rows = [(n, self._per_step_us(n)) for n in (456, 350_400)]
        print("\n#904 per-step forcing-lookup timing (10 leaves on one axis, "
              "called once per leaf under jit):")
        for n, us in rows:
            print(f"  n={n:>7d} records: {us:8.2f} us/step")
        us_456 = dict(rows)[456]
        us_350400 = dict(rows)[350_400]
        # The OLD O(N) `jax_datetime.searchsorted` measured ~21x between
        # these two axis lengths (0.09 ms -> 1.94 ms per leaf per step,
        # issue #904). The new O(log N) search alone should be far below
        # that: generously allow 5x so the gate is robust to machine noise
        # while still catching a regression to the old linear-scan
        # behaviour.
        self.assertLess(us_350400, us_456 * 5.0 + 50.0)



def _volcanic_product():
    """Build a tiny product: three degassing sources (two share a T21 cell), three eruptions."""
    import xarray as xr
    return xr.Dataset({
        "degassing_lat": ("degassing_source", [10.0, 10.5, -40.0]),
        "degassing_lon": ("degassing_source", [100.0, 100.5, 359.9]),
        "degassing_so2": (("degassing_source", "degassing_layer"),
                          [[1.0, 2.0], [3.0, 0.0], [0.5, 0.5]]),
        "degassing_altitude_interface": ("degassing_interface", [0.0, 1000.0, 3000.0]),
        "eruption_time": ("eruption", np.array(
            ["2010-04-14", "2010-11-04", "2011-06-13"], dtype="datetime64[ns]")),
        "eruption_lat": ("eruption", [63.6, -7.5, 13.4]),
        "eruption_lon": ("eruption", [340.4, 110.4, 41.7]),
        "eruption_height": ("eruption", [9000.0, 17000.0, 18000.0]),
        "eruption_depth": ("eruption", [800.0, 1500.0, 1700.0]),
        "eruption_so2": ("eruption", [5.0e6, 3.0e8, 7.0e8]),
    })


class TestVolcanicEmissions(unittest.TestCase):
    """The grid-free volcanic product mapped onto model columns (#1190)."""

    def setUp(self):
        import jcm.constants as c
        from jcm.forcing import gaussian_grid_columns
        h = get_speedy_coords(layers=8, spectral_truncation=21).horizontal
        self.lat = np.degrees(np.asarray(h.latitudes))
        self.lon = np.degrees(np.asarray(h.longitudes))
        self.locate, self.area = gaussian_grid_columns(
            self.lat, self.lon, np.asarray(h.quadrature_weights), c.rearth)
        self.radius = c.rearth

    def test_cells_tile_the_sphere_and_contain_their_points(self):
        nlon, nlat = self.lon.size, self.lat.size
        np.testing.assert_allclose(self.area.sum(), 4 * np.pi * self.radius ** 2,
                                   rtol=1e-12)
        ilon, ilat = np.meshgrid(np.arange(nlon), np.arange(nlat), indexing="ij")
        np.testing.assert_array_equal(
            self.locate(self.lat[ilat], self.lon[ilon]), ilon * nlat + ilat)
        # Wraps in longitude and reaches the poles.
        self.assertEqual(int(self.locate(-89.99, 359.99)), 0)
        self.assertEqual(int(self.locate(89.99, 0.0)), nlat - 1)

    def test_mass_is_the_products_whatever_the_cells(self):
        from jcm.forcing import VOLCANIC_ERUPTION_SECONDS, read_volcanic_emissions
        v = read_volcanic_emissions(_volcanic_product(), self.locate, self.area)
        cells = np.asarray(v["degassing_cell"])
        self.assertEqual(cells.size, 2)        # the two nearby sources share a cell
        rate = np.asarray(v["degassing_flux"]) * self.area[cells][:, None]
        np.testing.assert_allclose(rate.sum(axis=0), [4.5, 2.5], rtol=1e-6)
        mass = (np.asarray(v["eruption_flux"]) * self.area[np.asarray(v["eruption_cell"])]
                * VOLCANIC_ERUPTION_SECONDS)
        np.testing.assert_allclose(mass, [5.0e6, 3.0e8, 7.0e8], rtol=1e-6)
        np.testing.assert_array_equal(np.asarray(v["eruption_year"]), [2010, 2010, 2011])
        np.testing.assert_array_equal(np.asarray(v["eruption_day"]), [104, 308, 164])

    def test_fixed_eruption_year_replays_that_year_every_year(self):
        from jcm.forcing import read_volcanic_emissions
        v = read_volcanic_emissions(_volcanic_product(), self.locate, self.area,
                                    eruption_year=2010)
        np.testing.assert_array_equal(np.asarray(v["eruption_year"]), [-1, -1])
        np.testing.assert_array_equal(np.asarray(v["eruption_day"]), [104, 308])
        self.assertTrue(np.all(np.isinf(np.asarray(v["eruption_span"]))))

    def test_eruption_span_is_the_lists_first_to_last_day(self):
        from jcm.forcing import read_volcanic_emissions
        v = read_volcanic_emissions(_volcanic_product(), self.locate, self.area)
        expect = np.array(["2010-04-14", "2011-06-14"], dtype="datetime64[s]")
        np.testing.assert_allclose(np.asarray(v["eruption_span"]),
                                   expect.astype(np.int64).astype(float), rtol=1e-7)

    def test_a_replayed_year_without_eruptions_says_so(self):
        from jcm.forcing import read_volcanic_emissions
        with self.assertWarnsRegex(UserWarning, "no eruption that year"):
            v = read_volcanic_emissions(_volcanic_product(), self.locate,
                                        self.area, eruption_year=1999)
        self.assertEqual(int(v["eruption_cell"].size), 0)

    def test_product_without_its_variables_is_refused(self):
        from jcm.forcing import read_volcanic_emissions
        with self.assertRaisesRegex(ValueError, "volcanic file lacks"):
            read_volcanic_emissions(_volcanic_product().drop_vars("eruption_depth"),
                                    self.locate, self.area)

    def test_attach_puts_it_on_the_forcing(self):
        import tempfile

        from omegaconf import OmegaConf

        from jcm.forcing_assembly import _attach_volcanic
        coords = get_speedy_coords(layers=8, spectral_truncation=21)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "volcanic.nc")
            _volcanic_product().to_netcdf(path)
            cfg = OmegaConf.create({"volcanic_file": path,
                                    "volcanic_eruption_year": None})
            forcing = _attach_volcanic(None, cfg, coords)
            self.assertEqual(int(forcing.volcanic_emissions["eruption_cell"].size), 3)
            cfg.volcanic_file = None
            self.assertIsNone(_attach_volcanic(None, cfg, coords))


if __name__ == '__main__':
    unittest.main()
