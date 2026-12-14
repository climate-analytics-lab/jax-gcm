import unittest
import jax.numpy as jnp
import numpy as np
import jax

from jcm.testing import check_gradients

class TestLargeScaleCondensationUnit(unittest.TestCase):

    def setUp(self):
        global ix, il, kx
        ix, il, kx = 1, 1, 8

        global ConvectionData, HumidityData, PhysicsData, PhysicsState, PhysicsTendency, parameters, speedy_coords, terrain, ForcingData, get_large_scale_condensation_tendencies
        from jcm.physics.speedy.physics_data import ConvectionData, HumidityData, PhysicsData
        from jcm.physics_interface import PhysicsState, PhysicsTendency
        from jcm.physics.speedy.params import Parameters
        from jcm.terrain import TerrainData
        from jcm.forcing import ForcingData
        from jcm.physics.speedy.speedy_coords import SpeedyCoords
        from jcm.physics.clouds.speedy_condensation import get_large_scale_condensation_tendencies

        speedy_coords = SpeedyCoords.single_column_coords(num_levels=kx)
        parameters = Parameters.default()
        terrain = TerrainData.single_column()

    def test_get_large_scale_condensation_tendencies(self):
        xy = (ix,il)
        zxy = (kx,ix,il)
        psa = jnp.ones(xy)
        qa = jnp.ones(zxy)
        qsat = jnp.ones(zxy)
        itop = jnp.full((ix, il), kx - 1)

        convection = ConvectionData.zeros(xy, kx, iptop=itop)
        humidity = HumidityData.zeros(xy, kx, qsat=qsat)
        state = state = PhysicsState.zeros(zxy, specific_humidity=qa, normalized_surface_pressure=psa)
        physics_data = PhysicsData.zeros(xy, kx, humidity=humidity, convection=convection, speedy_coords=speedy_coords)
        forcing = ForcingData.ones(xy)

        physics_tendencies, physics_data = get_large_scale_condensation_tendencies(state, physics_data, parameters, forcing, terrain)
        # Check that itop, precls, dtlsc, and dqlsc are not null.
        self.assertIsNotNone(physics_data.convection.iptop)
        self.assertIsNotNone(physics_data.condensation.precls)
        self.assertIsNotNone(physics_tendencies.temperature)
        self.assertIsNotNone(physics_tendencies.specific_humidity)

    def test_get_large_scale_condensation_tendencies_realistic(self):
        xy = (ix,il)
        zxy = (kx,ix,il)
        psa = 1.0110737 * jnp.ones(xy)
        qa = jnp.asarray([16.148024  , 10.943978  ,  5.851813  ,  2.4522789 ,  0.02198645,
        0.16069981,  0.        ,  0.        ])[:, jnp.newaxis, jnp.newaxis] * jnp.ones(zxy) 
        qsat = jnp.asarray([1.64229703e-01, 1.69719307e-02, 1.45193088e-01, 1.98833509e+00,
       4.58917155e+00, 9.24226425e+00, 1.48490220e+01, 2.02474803e+01])[:, jnp.newaxis, jnp.newaxis] * jnp.ones(zxy)
        itop = jnp.ones((ix, il), dtype=int) * 4

        convection = ConvectionData.zeros(xy, kx, iptop=itop)
        humidity = HumidityData.zeros(xy, kx, qsat=qsat)
        state = PhysicsState.zeros(zxy, specific_humidity=qa,normalized_surface_pressure=psa)
        physics_data = PhysicsData.zeros(xy, kx, humidity=humidity, convection=convection, speedy_coords=speedy_coords)
        forcing = ForcingData.ones(xy)

        physics_tendencies, physics_data = get_large_scale_condensation_tendencies(state, physics_data, parameters, forcing, terrain)
        
        np.testing.assert_allclose(
            physics_tendencies.temperature[:,0,0],
            jnp.asarray([0.00000000e+00, 1.59599063e-05, 7.07364228e-05, 1.45072684e-04, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00]),
            atol=1e-4, rtol=0
        )
        np.testing.assert_allclose(
            physics_tendencies.specific_humidity[:,0,0],
            jnp.asarray([ 0.00000000e+00, -7.59054545e-04, -3.98269278e-04, -5.82378946e-05, 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00]),
            atol=1e-4, rtol=0
        )
        self.assertAlmostEqual(physics_data.condensation.precls[0,0,jnp.newaxis], jnp.asarray([1.293]), delta=0.05)
        self.assertEqual(physics_data.convection.iptop[0,0,jnp.newaxis], jnp.asarray([[2]]))

    def test_get_large_scale_condensation_tendencies_gradients_isnan_ones(self):
        """Test that we can calculate gradients of large-scale condensation without getting NaN values"""
        xy = (ix, il)
        zxy = (kx, ix, il)
        physics_data = PhysicsData.ones(xy,kx,speedy_coords=speedy_coords)  # Create PhysicsData object (parameter)
        state = PhysicsState.ones(zxy)
        forcing = ForcingData.ones(xy)

        # Calculate gradient
        _, f_vjp = jax.vjp(get_large_scale_condensation_tendencies, state, physics_data, parameters, forcing, terrain)
        tends = PhysicsTendency.ones(zxy)
        datas = PhysicsData.ones(xy,kx,speedy_coords=speedy_coords)
        input = (tends, datas)
        df_dstates, df_ddatas, df_dparams, df_dforcing, df_dterrain = f_vjp(input)

        self.assertFalse(df_ddatas.isnan().any_true())
        self.assertFalse(df_dstates.isnan().any_true())
        self.assertFalse(df_dparams.isnan().any_true())
        self.assertFalse(df_dforcing.isnan().any_true())

    # Gradient test
    def test_get_large_scale_condensation_tendencies_realistic_gradient_check(self):
        from jcm.utils import convert_back, convert_to_float
        xy = (ix,il)
        zxy = (kx,ix,il)
        psa = jnp.ones((ix, il)) * 1.0110737
        qa = jnp.asarray([16.148024  , 10.943978  ,  5.851813  ,  2.4522789 ,  0.02198645,
        0.16069981,  0.        ,  0.        ])
        qsat = jnp.asarray([1.64229703e-01, 1.69719307e-02, 1.45193088e-01, 1.98833509e+00,
       4.58917155e+00, 9.24226425e+00, 1.48490220e+01, 2.02474803e+01])
        itop = jnp.ones((ix, il), dtype=int) * 4
        convection = ConvectionData.zeros(xy, kx, iptop=itop)
        humidity = HumidityData.zeros(xy, kx, qsat=qsat[:, jnp.newaxis, jnp.newaxis])
        state = PhysicsState.zeros(zxy, specific_humidity=qa[:, jnp.newaxis, jnp.newaxis],normalized_surface_pressure=psa)
        physics_data = PhysicsData.zeros(xy, kx, humidity=humidity, convection=convection, speedy_coords=speedy_coords)
        forcing = ForcingData.ones(xy)

        # Set float inputs
        physics_data_floats = convert_to_float(physics_data)
        state_floats = convert_to_float(state)
        parameters_floats = convert_to_float(parameters)
        forcing_floats = convert_to_float(forcing)
        terrain_floats = convert_to_float(terrain)

        def f(physics_data_f, state_f, parameters_f, forcing_f,terrain_f):
            tend_out, data_out = get_large_scale_condensation_tendencies(physics_data=convert_back(physics_data_f, physics_data), 
                                       state=convert_back(state_f, state), 
                                       parameters=convert_back(parameters_f, parameters), 
                                       forcing=convert_back(forcing_f, forcing), 
                                       terrain=convert_back(terrain_f, terrain)
                                       )
            return convert_to_float(tend_out), convert_to_float(data_out)
        
        # Measured agreement 8.8e-8 on the realistic profile, against the
        # rtol=1 the fixed-step pair needed.
        check_gradients(f, (physics_data_floats, state_floats, parameters_floats, forcing_floats, terrain_floats), rtol=1e-3)







class TestLargeScaleRainEvaporation(unittest.TestCase):
    """Evaporation of large-scale rain in the layers below those that condense it."""

    KX = 8

    def setUp(self):
        from jcm.physics.speedy.params import Parameters
        from jcm.physics.speedy.speedy_coords import SpeedyCoords
        self.coords = SpeedyCoords.single_column_coords(num_levels=self.KX)
        self.base = Parameters.default()
        level = jnp.arange(self.KX)
        qsat = jnp.array([0.2, 1.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0])
        # supersaturated (condensing) at levels 3 and 4, dry below them
        self.qsat = qsat[:, None, None]
        self.qa = (jnp.where((level == 3) | (level == 4), 1.1, 0.4) * qsat)[:, None, None]

    def _run(self, qa=None, rain_sinks=True, **cond):
        from jcm.forcing import ForcingData
        from jcm.terrain import TerrainData
        from jcm.physics.clouds.speedy_condensation import get_large_scale_condensation_tendencies
        from jcm.physics.speedy.physics_data import ConvectionData, HumidityData, PhysicsData
        from jcm.physics_interface import PhysicsState
        kx = self.KX
        qa = self.qa if qa is None else qa
        p = self.base.replace(condensation=self.base.condensation.replace(
            **{k: jnp.array(v) for k, v in cond.items()}))
        xy, zxy = (1, 1), (kx, 1, 1)
        state = PhysicsState.zeros(zxy, specific_humidity=qa, normalized_surface_pressure=jnp.ones(xy))
        pd = PhysicsData.zeros(
            xy, kx, humidity=HumidityData.zeros(xy, kx, qsat=self.qsat),
            convection=ConvectionData.zeros(xy, kx, iptop=jnp.full(xy, kx)), speedy_coords=self.coords)
        tend, pd = get_large_scale_condensation_tendencies(
            state, pd, p, ForcingData.ones(xy), TerrainData.single_column(), rain_sinks=rain_sinks)
        return tend.temperature, tend.specific_humidity, pd.condensation.precls

    def test_off_is_the_scheme_without_evaporation(self):
        ref = self._run()
        self.assertGreater(float(ref[2][0, 0]), 0.0)
        for a, b in zip(ref, self._run(rain_evap_rh_max=0.3, rain_evap_tau=0.1)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_building_the_block_at_a_zero_coefficient_changes_nothing(self):
        ref = self._run(rain_sinks=False)
        for a, b in zip(ref, self._run(rain_sinks=True)):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-12)

    def test_dry_layers_below_the_cloud_evaporate_rain_and_water_and_energy_close(self):
        from jcm.physics.speedy.physical_constants import alhc
        import jcm.constants as c
        dt0, dq0, p0 = self._run()
        dt1, dq1, p1 = self._run(rain_evap_coef=5.4e-5, rain_evap_rh_max=0.8)
        self.assertLess(float(p1[0, 0]), float(p0[0, 0]))
        self.assertGreaterEqual(float(p1[0, 0]), 0.0)
        # below the condensing layers: moistened and cooled; the condensing layers are untouched
        np.testing.assert_array_equal(np.asarray(dq1[:5]), np.asarray(dq0[:5]))
        self.assertTrue(bool(jnp.all(dq1[5:] >= dq0[5:])) and bool(jnp.any(dq1[5:] > dq0[5:])))
        self.assertTrue(bool(jnp.all(dt1[5:] <= dt0[5:])) and bool(jnp.any(dt1[5:] < dt0[5:])))
        mass = self.coords.dhs[:, None, None] * c.p0 / c.grav
        np.testing.assert_allclose((mass * dq1).sum() + p1[0, 0], 0.0, atol=1e-5 * float(p0[0, 0]))
        # the evaporation's own heating and moistening carry no net moist static energy
        # (the condensation's heating cap can break the scheme's own, so the change is compared)
        np.testing.assert_allclose(
            (mass * (c.cpd * (dt1 - dt0) + alhc * (dq1 - dq0))).sum(), 0.0,
            atol=1e-5 * alhc * float(p0[0, 0]))
        # no layer is taken past the cap in the relaxation time (tau = 1 h)
        q_after = self.qa + dq1 * 3600.0
        self.assertTrue(bool(jnp.all(q_after[5:] <= 0.8 * self.qsat[5:] + 1e-6)))

    def test_gradient_with_respect_to_the_coefficient(self):
        def total(coef):
            dt, dq, pr = self._run(rain_evap_coef=coef)
            return jnp.sum(dq ** 2) * 1e6 + jnp.sum(pr ** 2)
        c0, h = 2.0e-5, 1.0e-6
        g = jax.grad(total)(jnp.array(c0))
        fd = (total(c0 + h) - total(c0 - h)) / (2 * h)
        self.assertTrue(bool(jnp.isfinite(g)))
        np.testing.assert_allclose(g, fd, rtol=5e-2)
        self.assertNotEqual(float(g), 0.0)
