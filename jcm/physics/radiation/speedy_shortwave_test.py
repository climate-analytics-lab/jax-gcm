import unittest

import pytest
import jax.numpy as jnp
import numpy as np
import jax
import jax_datetime as jdt
import functools
from jax.test_util import check_vjp, check_jvp

from jcm.testing import check_gradients
# truth for test cases are generated from https://github.com/duncanwp/speedy_test

# The stratosphere mask is a hard selector on the sigma midpoints, the latitudes and
# the four profile parameters (speedy_coords.stratosphere_mask), so none of them has a
# two-sided derivative; the rest of the grid and the parameters stay live.
STRAT_SELECTOR_LEAVES = ["speedy_coords/fsg", "speedy_coords/radang", "strat_sigma_tropical",
                         "strat_sigma_polar", "lat_tropical_deg", "lat_polar_deg"]

class TestSolar(unittest.TestCase):

    def setUp(self):
        global ix, il, kx
        ix, il, kx = 96, 48, 8

        global solar, terrain, speedy_coords
        from jcm.physics.radiation.speedy_shortwave import solar
        from jcm.terrain import TerrainData
        from jcm.physics.speedy.speedy_coords import SpeedyCoords, get_speedy_coords

        coords = get_speedy_coords(layers=kx, nodal_shape=(ix, il))
        terrain = TerrainData.aquaplanet(coords)
        speedy_coords = SpeedyCoords.from_coordinate_system(coords)

        from jcm.physics.speedy.test_utils import convert_to_speedy_latitudes
        terrain, speedy_coords = convert_to_speedy_latitudes(terrain, speedy_coords)

    def test_solar(self):
        # Golden values at SPEEDY's own S0 = 4 x 342 W/m2 (the default is jcm.constants.solc).
        self.assertTrue(np.allclose(solar(0.2, speedy_coords=speedy_coords, csol=4 * 342.0), np.array([
            59.64891891,  82.51370562, 109.0996075 , 135.94454033,
            162.48195582, 188.46471746, 213.72891835, 238.14170523,
            261.58627434, 283.95547202, 305.15011948, 325.07762082,
            343.65189868, 360.79323687, 376.42841812, 390.49090207,
            402.92092072, 413.66583083, 422.68006932, 429.9254984 ,
            435.37150003, 438.9950085 , 440.78070068, 440.7209988 ,
            438.81611994, 435.07404132, 429.51050427, 422.14893274,
            413.02032164, 402.16320111, 389.62332055, 375.45360549,
            359.71400001, 342.47101119, 323.7977572 , 303.77351671,
            282.48360014, 260.01911561, 236.4767785 , 211.95903738,
            186.57407167, 160.43718712, 133.67240691, 106.41888862,
            78.84586166,  51.20481384,  24.06562443,   0.89269878]), atol=1e-4))
        self.assertTrue(np.allclose(solar(0.4, speedy_coords=speedy_coords, csol=4 * 342.0), np.array([
            0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
            0.00000000e+00, 1.17528392e-01, 1.13271540e+01, 2.91320240e+01,
            5.00775958e+01, 7.28770444e+01, 9.68131455e+01, 1.21415906e+02,
            1.46344316e+02, 1.71332241e+02, 1.96160737e+02, 2.20642698e+02,
            2.44613680e+02, 2.67926725e+02, 2.90448515e+02, 3.12057588e+02,
            3.32642980e+02, 3.52103122e+02, 3.70345744e+02, 3.87287495e+02,
            4.02853935e+02, 4.16979874e+02, 4.29609344e+02, 4.40696200e+02,
            4.50204647e+02, 4.58109880e+02, 4.64399211e+02, 4.69073258e+02,
            4.72147819e+02, 4.73656558e+02, 4.73654825e+02, 4.72225630e+02,
            4.69489091e+02, 4.65618250e+02, 4.60867185e+02, 4.55625373e+02,
            4.50536488e+02, 4.46820735e+02, 4.47873663e+02, 4.58140604e+02,
            4.66603495e+02, 4.73109251e+02, 4.77630650e+02, 4.80148724e+02]), atol=1e-4))
        self.assertTrue(np.allclose(solar(0.6, speedy_coords=speedy_coords, csol=4 * 342.0), np.array([
            0., 0., 0., 0., 2.42301138, 17.44981519, 37.44706963, 59.86771264,
            83.6333103, 108.1344301, 132.97031768, 157.84825598, 182.53801702,
            206.84837586, 230.61437093, 253.6899679, 275.94351445, 297.25534724,
            317.5157371, 336.62422101, 354.48898098, 371.02626785, 386.16057506,
            399.82446689, 411.95866549, 422.51235541, 431.44315853, 438.71756928,
            444.31126415, 448.20948277, 450.40765545, 450.9120464, 449.74077685,
            446.92519666, 442.51191674, 436.56582757, 429.17485652, 420.45766136,
            410.57670499, 399.7619425, 388.35679371, 376.91876172, 366.48029222,
            359.54828853, 363.72218759, 368.79349031, 372.31796687, 374.28083132]), atol=1e-4))
        self.assertTrue(np.allclose(solar(0.8, speedy_coords=speedy_coords, csol=4 * 342.0), np.array([
            2.40672590e+02, 2.39410416e+02, 2.37278513e+02, 2.48984331e+02,
            2.66799442e+02, 2.86134104e+02, 3.05646230e+02, 3.24707974e+02,
            3.42958056e+02, 3.60158149e+02, 3.76136095e+02, 3.90759256e+02,
            4.03921448e+02, 4.15535691e+02, 4.25530154e+02, 4.33845751e+02,
            4.40434599e+02, 4.45259173e+02, 4.48291587e+02, 4.49513271e+02,
            4.48914644e+02, 4.46494901e+02, 4.42261840e+02, 4.36231709e+02,
            4.28429095e+02, 4.18886672e+02, 4.07645224e+02, 3.94753408e+02,
            3.80267620e+02, 3.64252011e+02, 3.46778141e+02, 3.27925150e+02,
            3.07779834e+02, 2.86436505e+02, 2.63997727e+02, 2.40574768e+02,
            2.16288991e+02, 1.91274040e+02, 1.65679673e+02, 1.39678886e+02,
            1.13480705e+02, 8.73568473e+01, 6.16981674e+01, 3.71583316e+01,
            1.51012308e+01, 1.34429313e-01, 0.00000000e+00, 0.00000000e+00]), atol=1e-4))
        self.assertTrue(np.allclose(solar(1.0, speedy_coords=speedy_coords, csol=4 * 342.0), np.array([
            553.93421795, 551.02918596, 545.81297397, 538.30746507, 528.54406252,
            516.56378888, 506.85181087, 506.40750073, 508.57359122, 511.41450948,
            514.02258691, 515.87725366, 516.65036719, 516.12420873, 514.15095359,
            510.63050328, 505.49750198, 498.71321538, 490.2604143, 480.13978746,
            468.36747184, 454.973485, 440.00027589, 423.50189151, 405.54332338,
            386.19977815, 365.55671479, 343.709479, 320.76336998, 296.8341639,
            272.04837717, 246.54473496, 220.47604586, 194.01174781, 167.34305754,
            140.69016619, 114.31490876, 88.54240315, 63.80108395, 40.70440853,
            20.24490036, 4.43498764, 0., 0., 0., 0., 0., 0.]), atol=1e-4))

        # other csol values
        self.assertTrue(np.allclose(solar(0.6, speedy_coords, 1300), np.array([
            0.,          0.,           0.,           0.,
            2.30256929,  16.58242672,  35.58566559,  56.89183219,
            79.47609897, 102.75932685, 126.36068201, 150.00199764,
            173.46448986, 196.56643905, 219.15108349, 241.07964786,
            262.22702397, 282.47949664, 301.7327911 , 319.89143809,
            336.86818368, 352.58344167, 366.96545876, 379.95015129,
            391.48118796, 401.51027927, 409.99715357, 416.90997081,
            422.22561652, 425.93006404, 428.01897082, 428.49828971,
            427.38524116, 424.7096167 , 420.51571036, 414.86518702,
            407.84160341, 399.55771912, 390.16792141, 379.89073483,
            369.05250864, 358.18303379, 348.26343559, 341.67600518,
            345.64242972, 350.46165015, 353.81093342, 355.67622859]), atol=1e-4))
        
    def test_solar_default_is_the_shared_solar_constant(self):
        """With no csol the insolation is at jcm.constants.solc, not SPEEDY's 4 x 342."""
        import jcm.constants as c
        np.testing.assert_allclose(solar(0.3, speedy_coords=speedy_coords),
                                   solar(0.3, speedy_coords=speedy_coords, csol=c.solc), rtol=1e-6)

    def test_solar_gradients_isnan(self):
        """Test that we can calculate gradients of shortwave radiation without getting NaN values"""
        import jcm.constants as c
        primals, f_vjp = jax.vjp(solar, 0.2, speedy_coords, c.solc)
        input = jnp.ones_like(primals)
        df_dtyear, df_dcoords, df_dcsol = f_vjp(input)

        self.assertFalse(jnp.any(jnp.isnan(df_dtyear)))

    def test_solar_gradients_finite_under_polar_day_and_night(self):
        """Gradients must stay finite where the polar cap saturates the half-day
        angle. ``arccos`` sits on its +/-1 singularity there and a float32 clip
        cannot hold it off, so this guards the ``where`` in ``solar`` (#262).
        tyear = 0.2 (the other gradient tests) has no polar cap and misses it.
        """
        import jcm.constants as c
        csol = c.solc
        for tyear in (0.0, 0.4, 0.6, 0.8):
            with self.subTest(tyear=tyear):
                topsr = solar(tyear, speedy_coords, csol)
                # Guard the guard: these dates must actually have a polar night.
                self.assertTrue(bool(jnp.any(topsr == 0.0)))

                _, tangent = jax.jvp(lambda t: solar(t, speedy_coords, csol),
                                     (tyear,), (1.0,))
                self.assertFalse(bool(jnp.any(jnp.isnan(tangent))))

                _, f_vjp = jax.vjp(solar, tyear, speedy_coords, csol)
                cotangents = f_vjp(jnp.ones_like(topsr))
                for leaf in jax.tree.leaves(cotangents):
                    self.assertFalse(bool(jnp.any(jnp.isnan(leaf))))

    def test_solar_gradient_check(self): 
        import jcm.constants as c
        tyear = 0.2
        csol = c.solc

        def f(tyear, speedy_coords, csol):
            return solar(tyear, speedy_coords, csol)

        # Calculate gradient
        f_jvp = functools.partial(jax.jvp, f)
        f_vjp = functools.partial(jax.vjp, f)  

        # solar() is smooth away from the polar cap, so the float32 central
        # difference matches AD to ~7e-4 (vjp) and ~6e-3 (jvp) here.
        check_vjp(f, f_vjp, args = (tyear, speedy_coords, csol), 
                                atol=None, rtol=1e-2, eps=0.0001)
        check_jvp(f, f_jvp, args = (tyear, speedy_coords, csol), 
                                atol=None, rtol=2e-2, eps=0.000001)
        
class TestShortWaveRadiation(unittest.TestCase):

    def setUp(self):
        global ix, il, kx
        ix, il, kx = 96, 48, 8

        global ForcingData, SurfaceFluxData, HumidityData, ConvectionData, CondensationData, SWRadiationData, DateData, PhysicsData, \
               PhysicsState, PhysicsTendency, get_clouds, get_zonal_average_fields, get_shortwave_rad_fluxes, solar, epssw, parameters, forcing, terrain, speedy_coords, \
               convert_to_speedy_latitudes, TerrainData
        from jcm.forcing import ForcingData
        from jcm.physics.speedy.physics_data import SurfaceFluxData, HumidityData, ConvectionData, CondensationData, SWRadiationData, PhysicsData
        from jcm.date import DateData
        from jcm.physics_interface import PhysicsState, PhysicsTendency
        from jcm.physics.radiation.speedy_shortwave import get_clouds, get_zonal_average_fields, get_shortwave_rad_fluxes, solar
        from jcm.physics.speedy.physical_constants import epssw
        from jcm.physics.speedy.params import Parameters
        from jcm.terrain import TerrainData
        from jcm.physics.speedy.speedy_coords import SpeedyCoords, get_speedy_coords

        parameters = Parameters.default()
        coords = get_speedy_coords(layers=kx, nodal_shape=(ix, il))
        terrain = TerrainData.aquaplanet(coords)
        speedy_coords = SpeedyCoords.from_coordinate_system(coords)
        forcing = ForcingData.zeros((ix, il))
        
        from jcm.physics.speedy.test_utils import convert_to_speedy_latitudes
        terrain, speedy_coords = convert_to_speedy_latitudes(terrain, speedy_coords)

    # Golden values are self-generated (not from speedy.f90). They were
    # regenerated after the stratosphere-ozone migration: ozone absorption is now
    # distributed over the sigma<0.2 layers with SpeedyWeather's weight
    # 50*max(0,1/5-sigma)*dsigma instead of being placed at the fixed indices
    # k=0 (ozupp) and k=1 (ozone). The column-integrated ozone absorption is
    # preserved (so per-level dfabs is within ~2% of the old values), but the
    # vertical split changes, which shifts the surface fluxes; the values below
    # reflect the new distribution at nlev=8 (sigma<0.2 -> the top two layers).
    def test_shortwave_radiation(self):
        qa = 0.5 * 1000. * jnp.array([0., 0.00035438, 0.00347954, 0.00472337, 0.00700214,0.01416442,0.01782708, 0.0216505])
        qsat = 1000. * jnp.array([0., 0.00037303, 0.00366268, 0.00787228, 0.01167024, 0.01490992, 0.01876534, 0.02279])
        rh = qa/qsat
        geopotential = 20000. * jnp.arange(7, -1, -1, dtype = float)
        se = .1*geopotential

        xy = (ix, il)
        zxy = (kx, ix, il)
        broadcast = lambda a: jnp.tile(a[:, jnp.newaxis, jnp.newaxis], (1,) + xy)
        qa, qsat, rh, geopotential, se = broadcast(qa), broadcast(qsat), broadcast(rh), broadcast(geopotential), broadcast(se)

        psa = jnp.ones(xy)
        precnv = 1.0 * np.ones(xy)
        precls = 4.0 * np.ones(xy)
        # Construct a varying iptop to catch layer-dependent effects and indexing bugs
        iptop = np.ones(xy, dtype=int) * jnp.linspace(0,kx,il).astype(int)[jnp.newaxis,:] + 1
        fmask = .7 * np.ones(xy)

        terrain_new = terrain.copy(fmask=fmask)
        terrain_new, speedy_c = convert_to_speedy_latitudes(terrain_new, speedy_coords)

        surface_flux = SurfaceFluxData.zeros(xy)
        humidity = HumidityData.zeros(xy, kx, rh=rh, qsat=qsat)
        convection = ConvectionData.zeros(xy, kx, iptop=iptop, precnv=precnv, se=se)
        condensation = CondensationData.zeros(xy, kx, precls=precls)
        sw_data = SWRadiationData.zeros(xy, kx,compute_shortwave=True)

        date_data = DateData.set_date(
            jdt.Datetime.from_pydatetime(jdt.to_datetime('2001-08-08'))
        )

        physics_data = PhysicsData.zeros(xy,kx,surface_flux=surface_flux, humidity=humidity, convection=convection, condensation=condensation, shortwave_rad=sw_data, dt_seconds=date_data.dt_seconds, speedy_coords=speedy_c)
        state = PhysicsState.zeros(zxy, specific_humidity=qa, geopotential=geopotential, normalized_surface_pressure=psa)
        # Mirror the per-step pipeline: solar geometry comes from
        # ForcingData.select(date) instead of being read off PhysicsData.date.
        forcing = ForcingData.zeros(xy).select(date_data)
        physics_data = get_zonal_average_fields(state, physics_data, forcing, terrain_new)
        _, physics_data = get_clouds(state, physics_data, parameters, forcing, terrain_new)
        _, physics_data = get_shortwave_rad_fluxes(state, physics_data, parameters, forcing, terrain_new)
        
        # Every flux is linear in the insolation, and the golden values were
        # generated at SPEEDY's own S0 = 4 x 342 = 1368 W/m2; the scheme now
        # reads the shared jcm.constants.solc (1361 W/m2).
        import jcm.constants as c
        scale = c.solc / 1368.0

        # surface downward shortwave radiation at all latitudes
        self.assertTrue(np.allclose(physics_data.shortwave_rad.rsds[0, :], scale * np.array([
            0.0, 0.0, 0.0, 0.0, 0.934448, 6.969451, 15.64092, 25.736088, 36.90958,
            48.868553, 61.380684, 74.24382, 88.181465, 101.306694, 114.275154,
            126.950066, 139.210388, 150.950806, 163.971069, 174.513229, 184.305801,
            193.299942, 201.457474, 208.749451, 218.380264, 223.963364, 228.621826,
            232.347763, 235.136505, 236.98555, 241.906921, 241.877838, 240.900238,
            238.983093, 236.141022, 232.396622, 231.476761, 225.995895, 219.77272,
            212.92424, 205.63002, 198.183914, 191.124771, 185.738388, 185.858582,
            186.132034, 185.314651, 183.430634,
        ]), rtol=1e-5, atol=1e-4))

        # surface net (downward) shortwave radiation at all latitudes
        self.assertTrue(np.allclose(physics_data.shortwave_rad.rsns[0, :], scale * np.array([
            0.0, 0.0, 0.0, 0.0, 0.934448, 6.969451, 15.64092, 25.736088, 36.90958,
            48.868553, 61.380684, 74.24382, 88.181465, 101.306694, 114.275154,
            126.950066, 139.210388, 150.950806, 163.971069, 174.513229, 184.305801,
            193.299942, 201.457474, 208.749451, 218.380264, 223.963364, 228.621826,
            232.347763, 235.136505, 236.98555, 241.906921, 241.877838, 240.900238,
            238.983093, 236.141022, 232.396622, 231.476761, 225.995895, 219.77272,
            212.92424, 205.63002, 198.183914, 191.124771, 185.738388, 185.858582,
            186.132034, 185.314651, 183.430634
        ]), rtol=1e-5, atol=1e-4))

        # top of atmosphere net shortwave radiation at all latitudes
        self.assertTrue(np.allclose(physics_data.shortwave_rad.ftop[0, :], scale * np.array([
            0.0, 0.0, 0.0, 0.0, 1.738563, 12.500184, 27.122234, 43.247559, 60.267296,
            77.746223, 95.404114, 113.040649, 130.87735, 148.070038, 164.851227,
            181.126495, 196.810486, 211.825531, 227.594849, 241.133667, 253.802338,
            265.544373, 276.308167, 286.046936, 297.728943, 305.372406, 311.870422,
            317.19696, 321.332184, 324.263214, 330.781586, 331.297791, 330.603333,
            328.722351, 325.69104, 321.559631, 323.572296, 317.370117, 310.347107,
            302.680267, 294.631195, 286.623474, 279.444122, 275.014923, 279.192871,
            284.208099, 288.181763, 291.086945
        ]), rtol=1e-5, atol=1e-4))

        # column-mean absorbed shortwave flux at all latitudes
        self.assertTrue(np.allclose(np.mean(physics_data.shortwave_rad.dfabs, axis=0)[0, :], scale * np.array([
            0.0, 0.0, 0.0, 0.0, 0.100514, 0.691342, 1.435165, 2.188934, 2.919714,
            3.609709, 4.252928, 4.849604, 5.336984, 5.845419, 6.322011, 6.772051,
            7.200013, 7.609341, 7.952971, 8.327555, 8.687066, 9.030553, 9.356333,
            9.662186, 9.918588, 10.176131, 10.406075, 10.60615, 10.774457, 10.909705,
            11.109331, 11.177495, 11.212889, 11.217409, 11.193751, 11.145376, 11.511941,
            11.421775, 11.321795, 11.219502, 11.125146, 11.054942, 11.03992, 11.159565,
            11.666787, 12.259506, 12.858388, 13.457038
        ]), rtol=1e-5, atol=1e-4))

        # mean across all latitudes of absorbed shortwave flux at each level
        self.assertTrue(np.allclose(np.mean(physics_data.shortwave_rad.dfabs, axis=2)[:, 0], scale * np.array([
            3.711593, 8.028875, 14.355221, 5.895871,
            7.705781, 10.633465, 8.276639, 5.0749
        ]), rtol=1e-5, atol=1e-4))

    def test_output_shapes(self):
        # Ensure that the output shapes are correct
        xy = (ix, il)
        zxy = (kx, ix, il)
        # Provide a date that is equivalent to tyear=0.25
        date_data = DateData.set_date(model_time=jdt.to_datetime('2000-03-21'))
        physics_data = PhysicsData.zeros(xy,kx, dt_seconds=date_data.dt_seconds,speedy_coords=speedy_coords)
        state = PhysicsState.zeros(zxy)
        # Mirror Model._get_step_fn_factory: solar geometry comes off
        # `forcing.solar`, populated by `select(date)`.
        forcing = ForcingData.zeros(xy).select(date_data)

        new_data = get_zonal_average_fields(state, physics_data, forcing, terrain)
        
        self.assertEqual(new_data.shortwave_rad.fsol.shape, (ix, il))
        self.assertEqual(new_data.shortwave_rad.ozupp.shape, (ix, il))
        self.assertEqual(new_data.shortwave_rad.ozone.shape, (ix, il))
        self.assertEqual(new_data.shortwave_rad.stratz.shape, (ix, il))
        self.assertEqual(new_data.shortwave_rad.zenit.shape, (ix, il))

    def test_solar_radiation_values(self):
        # Test that the solar radiation values are computed correctly
        xy = (ix, il)
        zxy = (kx, ix, il)
        # Provide a date that is equivalent to tyear=0.25
        date_data = DateData.set_date(model_time=jdt.to_datetime('2000-03-21'))
        physics_data = PhysicsData.zeros(xy,kx, dt_seconds=date_data.dt_seconds, speedy_coords=speedy_coords)

        state = PhysicsState(jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(xy))

        forcing_now = forcing.select(date_data)
        physics_data = get_zonal_average_fields(state, physics_data, forcing_now, terrain)

        topsr = solar(date_data.tyear(), speedy_coords=speedy_coords)
        self.assertTrue(jnp.allclose(physics_data.shortwave_rad.fsol[:, 0], topsr[0]))

    def test_polar_night_cooling(self):
        # Ensure polar night cooling behaves correctly
        xy = (ix, il)
        zxy = (kx, ix, il)
        # Provide a date that is equivalent to tyear=0.25
        date_data = DateData.set_date(model_time=jdt.to_datetime('2000-03-21'))
        physics_data = PhysicsData.zeros(xy,kx, dt_seconds=date_data.dt_seconds, speedy_coords=speedy_coords)

        state = PhysicsState(jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(xy))

        forcing_now = forcing.select(date_data)
        physics_data = get_zonal_average_fields(state, physics_data, forcing_now, terrain)

        fs0 = 6.0
        self.assertTrue(jnp.all(physics_data.shortwave_rad.stratz >= 0))
        self.assertTrue(jnp.all(jnp.maximum(fs0 - physics_data.shortwave_rad.fsol, 0) == physics_data.shortwave_rad.stratz))

    def test_ozone_absorption(self):
        # Check that ozone absorption is being calculated correctly
        xy = (ix, il)
        zxy = (kx, ix, il)
        date_data = DateData.set_date(model_time=jdt.to_datetime('2000-04-01 12:00:00'))

        physics_data = PhysicsData.zeros(xy,kx, dt_seconds=date_data.dt_seconds, speedy_coords=speedy_coords)
        state = PhysicsState(jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(xy))
        forcing_now = forcing.select(date_data)
        physics_data = get_zonal_average_fields(state, physics_data, forcing_now, terrain)

        # Expected form for ozone based on the provided formula
        flat2 = 1.5 * physics_data.speedy_coords.sia**2 - 0.5
        expected_ozone = 0.4 * epssw * (1.0 + jnp.maximum(0.0, jnp.cos(4.0 * jnp.arcsin(1.0) * (date_data.tyear() + 10.0 / 365.0)))  + 1.8 * flat2)
        np.testing.assert_allclose(physics_data.shortwave_rad.ozone[:, 0], physics_data.shortwave_rad.fsol[:, 0] * expected_ozone[0], atol=1e-4)

    def test_ozone_and_polar_night_coefficients(self):
        # The ozone and polar-night coefficients are the ModRadConParameters fields the
        # forcing term hands get_zonal_average_fields: fs0 = 0 removes the cooling, epssw
        # scales both ozone fields linearly, and the seasonal scale leaves the equinox-free
        # (coz1 = 0) latitude profile untouched.
        from jcm.physics.speedy.params import ModRadConParameters
        xy = (ix, il)
        zxy = (kx, ix, il)
        date_data = DateData.set_date(model_time=jdt.to_datetime('2000-01-15 12:00:00'))
        state = PhysicsState(jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(zxy), jnp.zeros(xy))
        forcing_now = forcing.select(date_data)

        def fields(**kw):
            pd = PhysicsData.zeros(xy, kx, dt_seconds=date_data.dt_seconds, speedy_coords=speedy_coords)
            mrc = ModRadConParameters.default().replace(**{k: jnp.array(v) for k, v in kw.items()})
            return get_zonal_average_fields(state, pd, forcing_now, terrain, mod_radcon=mrc).shortwave_rad

        base, default_explicit = fields(), get_zonal_average_fields(
            state, PhysicsData.zeros(xy, kx, dt_seconds=date_data.dt_seconds, speedy_coords=speedy_coords),
            forcing_now, terrain).shortwave_rad
        np.testing.assert_array_equal(base.ozone, default_explicit.ozone)
        self.assertTrue(jnp.any(base.stratz > 0))
        self.assertTrue(jnp.all(fields(fs0=0.0).stratz == 0))
        doubled = fields(epssw=2 * 0.020)
        np.testing.assert_allclose(doubled.ozupp, 2 * base.ozupp, rtol=1e-6)
        np.testing.assert_allclose(doubled.ozone, 2 * base.ozone, rtol=1e-6)

    def test_ozone_weight_power_conserves_column(self):
        # The exponent moves absorption between the stratospheric layers and, because the
        # weights are renormalised, leaves the column total fixed; the gradient with respect
        # to the exponent is finite (the zero-weight layers are masked).
        import jax
        from jcm.physics.speedy.speedy_coords import ozone_sigma_weight
        fsg, dhs = speedy_coords.fsg, speedy_coords.dhs

        def normalised(p):
            w = ozone_sigma_weight(fsg, p) * dhs
            return w / jnp.sum(w)

        for p in (0.5, 1.0, 2.0):
            np.testing.assert_allclose(jnp.sum(normalised(p)), 1.0, rtol=1e-6)
        self.assertGreater(normalised(2.0)[0], normalised(1.0)[0])
        self.assertLess(normalised(0.5)[0], normalised(1.0)[0])
        self.assertTrue(jnp.all(jnp.isfinite(jax.jacfwd(normalised)(1.0))))
        self.assertTrue(jnp.all(jnp.isfinite(jax.jacrev(normalised)(1.0))))

    def test_random_input_consistency(self):
        xy = (ix, il)
        zxy = (kx, ix, il)
        # Provide a date that is equivalent to tyear=0.25
        date_data = DateData.set_date(model_time=jdt.to_datetime('2000-03-21'))
        physics_data = PhysicsData.zeros(xy,kx, dt_seconds=date_data.dt_seconds,speedy_coords=speedy_coords)
        state = PhysicsState.zeros(zxy)
        forcing_now = forcing.select(date_data)
        physics_data = get_zonal_average_fields(state, physics_data, forcing_now, terrain)
        
        # Ensure outputs are consistent and within expected ranges
        self.assertTrue(jnp.all(physics_data.shortwave_rad.fsol >= 0))
        self.assertTrue(jnp.all(physics_data.shortwave_rad.ozupp >= 0))
        self.assertTrue(jnp.all(physics_data.shortwave_rad.ozone >= 0))
        self.assertTrue(jnp.all(physics_data.shortwave_rad.stratz >= 0))
        self.assertTrue(jnp.all(physics_data.shortwave_rad.zenit >= 0))
        
    def test_get_zonal_average_fields_gradients_isnan(self):
        """Test that we can calculate gradients of shortwave radiation without getting NaN values"""
        qa = 0.5 * 1000. * jnp.array([0., 0.00035438, 0.00347954, 0.00472337, 0.00700214,0.01416442,0.01782708, 0.0216505])
        qsat = 1000. * jnp.array([0., 0.00037303, 0.00366268, 0.00787228, 0.01167024, 0.01490992, 0.01876534, 0.02279])
        rh = qa/qsat
        geopotential = jnp.arange(7, -1, -1, dtype = float)
        se = .1*geopotential

        xy = (ix, il)
        zxy = (kx, ix, il)
        broadcast = lambda a: jnp.tile(a[:, jnp.newaxis, jnp.newaxis], (1,) + xy)
        qa, qsat, rh, geopotential, se = broadcast(qa), broadcast(qsat), broadcast(rh), broadcast(geopotential), broadcast(se)

        psa = jnp.ones(xy)
        precnv = -1.0 * jnp.ones(xy)
        precls = 4.0 * jnp.ones(xy)
        iptop = 8 * jnp.ones(xy, dtype=int)

        surface_flux = SurfaceFluxData.zeros(xy)
        humidity = HumidityData.zeros(xy, kx, rh=rh, qsat=qsat)
        convection = ConvectionData.zeros(xy, kx, iptop=iptop, precnv=precnv, se=se)
        condensation = CondensationData.zeros(xy, kx, precls=precls)
        sw_data = SWRadiationData.zeros(xy, kx)

        date_data = DateData.set_date(
            jdt.Datetime.from_pydatetime(jdt.to_datetime('2001-08-08'))
        )

        physics_data = PhysicsData.zeros(xy,kx,surface_flux=surface_flux, humidity=humidity, convection=convection, condensation=condensation, shortwave_rad=sw_data, dt_seconds=date_data.dt_seconds, speedy_coords=speedy_coords)
        state = PhysicsState.zeros(zxy, specific_humidity=qa, geopotential=geopotential, normalized_surface_pressure=psa)

        # Calculate gradient
        _, f_vjp = jax.vjp(get_zonal_average_fields, state, physics_data, forcing, terrain)
        datas = PhysicsData.ones(xy,kx,speedy_coords=speedy_coords)
        df_dstates, df_ddatas, _, _ = f_vjp(datas)

        self.assertFalse(df_ddatas.isnan().any_true())
        self.assertFalse(df_dstates.isnan().any_true())

    def test_get_shortwave_rad_fluxes_gradients_isnan_ones(self):
        """Test that we can calculate gradients of shortwave radiation without getting NaN values"""
        xy = (ix, il)
        zxy = (kx, ix, il)
        physics_data = PhysicsData.ones(xy,kx,speedy_coords=speedy_coords)  # Create PhysicsData object (parameter)
        state =PhysicsState.ones(zxy)
        forcing = ForcingData.ones(xy)
        physics_data.shortwave_rad.compute_shortwave = True

        # Calculate gradient
        _, f_vjp = jax.vjp(get_shortwave_rad_fluxes, state, physics_data, parameters, forcing, terrain)
        tends = PhysicsTendency.ones(zxy)
        datas = PhysicsData.ones(xy,kx,speedy_coords=speedy_coords)
        input = (tends, datas)
        df_dstates, df_ddatas, df_dparams, df_dforcing, df_dgeometry = f_vjp(input)

        self.assertFalse(df_ddatas.isnan().any_true())
        self.assertFalse(df_dstates.isnan().any_true())
        self.assertFalse(df_dforcing.isnan().any_true())
        self.assertFalse(df_dparams.isnan().any_true())

    def test_clouds_gradients_isnan_with_realistic_values_grad(self):

        qa = 0.5 * 1000. * jnp.array([0., 0.00035438, 0.00347954, 0.00472337, 0.00700214,0.01416442,0.01782708, 0.0216505])
        qsat = 1000. * jnp.array([0., 0.00037303, 0.00366268, 0.00787228, 0.01167024, 0.01490992, 0.01876534, 0.02279])
        rh = qa/qsat
        geopotential = jnp.arange(7, -1, -1, dtype = float)
        se = .1*geopotential

        xy = (ix, il)
        zxy = (kx, ix, il)
        broadcast = lambda a: jnp.tile(a[:, jnp.newaxis, jnp.newaxis], (1,) + xy)
        qa, qsat, rh, geopotential, se = broadcast(qa), broadcast(qsat), broadcast(rh), broadcast(geopotential), broadcast(se)

        psa = jnp.ones(xy)
        precnv = -1.0 * jnp.ones(xy)
        precls = 4.0 * jnp.ones(xy)
        iptop = 8 * jnp.ones(xy, dtype=int)

        surface_flux = SurfaceFluxData.zeros(xy)
        humidity = HumidityData.zeros(xy, kx, rh=rh, qsat=qsat)
        convection = ConvectionData.zeros(xy, kx, iptop=iptop, precnv=precnv, se=se)
        condensation = CondensationData.zeros(xy, kx, precls=precls)
        sw_data = SWRadiationData.zeros(xy, kx, compute_shortwave=True)

        date_data = DateData.set_date(
            jdt.Datetime.from_pydatetime(jdt.to_datetime('2001-08-08'))
        )

        physics_data = PhysicsData.zeros(xy,kx,surface_flux=surface_flux, humidity=humidity, convection=convection, condensation=condensation, shortwave_rad=sw_data, dt_seconds=date_data.dt_seconds, speedy_coords=speedy_coords)
        state = PhysicsState.zeros(zxy, specific_humidity=qa, geopotential=geopotential, normalized_surface_pressure=psa)
        forcing = ForcingData.zeros(xy)
        # Calculate gradient
        primals, f_vjp = jax.vjp(get_clouds, state, physics_data, parameters, forcing, terrain)
        tends = PhysicsTendency.ones(zxy)
        datas = PhysicsData.ones(xy,kx,speedy_coords=speedy_coords)
        input = (tends, datas)
        df_dstate, df_ddatas, df_dparams, df_dforcing, df_dgeometry = f_vjp(input)
        
        self.assertFalse(df_ddatas.isnan().any_true())
        self.assertFalse(df_dstate.isnan().any_true())
        self.assertFalse(df_dparams.isnan().any_true())
        self.assertFalse(df_dforcing.isnan().any_true())

    def _build_realistic_state_and_data(self, compute_shortwave=True):
        """Column setup matching test_shortwave_radiation, before clouds/shortwave
        are computed (i.e. shortwave_rad still carries its default cloud fields).
        """
        qa = 0.5 * 1000. * jnp.array([0., 0.00035438, 0.00347954, 0.00472337, 0.00700214,0.01416442,0.01782708, 0.0216505])
        qsat = 1000. * jnp.array([0., 0.00037303, 0.00366268, 0.00787228, 0.01167024, 0.01490992, 0.01876534, 0.02279])
        rh = qa/qsat
        geopotential = 20000. * jnp.arange(7, -1, -1, dtype = float)
        se = .1*geopotential

        xy = (ix, il)
        zxy = (kx, ix, il)
        broadcast = lambda a: jnp.tile(a[:, jnp.newaxis, jnp.newaxis], (1,) + xy)
        qa, qsat, rh, geopotential, se = broadcast(qa), broadcast(qsat), broadcast(rh), broadcast(geopotential), broadcast(se)

        psa = jnp.ones(xy)
        precnv = 1.0 * np.ones(xy)
        precls = 4.0 * np.ones(xy)
        iptop = np.ones(xy, dtype=int) * jnp.linspace(0,kx,il).astype(int)[jnp.newaxis,:] + 1
        fmask = .7 * np.ones(xy)

        terrain_new = terrain.copy(fmask=fmask)
        terrain_new, speedy_c = convert_to_speedy_latitudes(terrain_new, speedy_coords)

        surface_flux = SurfaceFluxData.zeros(xy)
        humidity = HumidityData.zeros(xy, kx, rh=rh, qsat=qsat)
        convection = ConvectionData.zeros(xy, kx, iptop=iptop, precnv=precnv, se=se)
        condensation = CondensationData.zeros(xy, kx, precls=precls)
        sw_data = SWRadiationData.zeros(xy, kx, compute_shortwave=compute_shortwave)

        date_data = DateData.set_date(
            jdt.Datetime.from_pydatetime(jdt.to_datetime('2001-08-08'))
        )

        physics_data = PhysicsData.zeros(xy,kx,surface_flux=surface_flux, humidity=humidity, convection=convection, condensation=condensation, shortwave_rad=sw_data, dt_seconds=date_data.dt_seconds, speedy_coords=speedy_c)
        state = PhysicsState.zeros(zxy, specific_humidity=qa, geopotential=geopotential, normalized_surface_pressure=psa)
        forcing_now = ForcingData.zeros(xy).select(date_data)
        physics_data = get_zonal_average_fields(state, physics_data, forcing_now, terrain_new)
        return state, physics_data, forcing_now, terrain_new

    def _build_shortwave_inputs(self, compute_shortwave=True):
        """As above, plus clouds computed, i.e. ready for get_shortwave_rad_fluxes."""
        state, physics_data, forcing_now, terrain_new = self._build_realistic_state_and_data(compute_shortwave)
        _, physics_data = get_clouds(state, physics_data, parameters, forcing_now, terrain_new)
        return state, physics_data, forcing_now, terrain_new

    def test_shortwave_replay_returns_cached_heating(self):
        """On a replay step (compute_shortwave=False) get_shortwave_rad_fluxes must
        return exactly the tendency cached from the last compute step, and must leave
        the carried radiative diagnostics unchanged (issue #752).
        """
        state, physics_data, forcing_now, terrain_new = self._build_shortwave_inputs()

        tend_compute, physics_data_compute = get_shortwave_rad_fluxes(state, physics_data, parameters, forcing_now, terrain_new)
        self.assertFalse(np.allclose(tend_compute.temperature, 0.0))

        sw_replay = physics_data_compute.shortwave_rad.copy(compute_shortwave=False)
        physics_data_replay = physics_data_compute.copy(shortwave_rad=sw_replay)

        tend_replay, physics_data_out = get_shortwave_rad_fluxes(state, physics_data_replay, parameters, forcing_now, terrain_new)

        np.testing.assert_allclose(tend_replay.temperature, tend_compute.temperature)
        np.testing.assert_allclose(tend_replay.temperature, physics_data_compute.shortwave_rad.heating_rate)

        for field in ('ftop', 'rsds', 'rsns', 'dfabs'):
            np.testing.assert_allclose(getattr(physics_data_out.shortwave_rad, field),
                                        getattr(physics_data_compute.shortwave_rad, field))

    def test_shortwave_replay_does_not_recompute(self):
        """A replay step must not touch `state` at all -- it should return the cached
        heating rate exactly, even if the state passed in has since changed.
        """
        state, physics_data, forcing_now, terrain_new = self._build_shortwave_inputs()
        tend_compute, physics_data_compute = get_shortwave_rad_fluxes(state, physics_data, parameters, forcing_now, terrain_new)

        sw_replay = physics_data_compute.shortwave_rad.copy(compute_shortwave=False)
        physics_data_replay = physics_data_compute.copy(shortwave_rad=sw_replay)

        perturbed_state = state.copy(temperature=state.temperature + 10.0,
                                      specific_humidity=state.specific_humidity * 2.0)
        tend_replay, _ = get_shortwave_rad_fluxes(perturbed_state, physics_data_replay, parameters, forcing_now, terrain_new)

        np.testing.assert_allclose(tend_replay.temperature, physics_data_compute.shortwave_rad.heating_rate)

    def _ftop_with_cloud_albedo(self, amp, scale):
        """Net TOA absorbed shortwave of the realistic column with the humidity-dependent
        cloud-top albedo set to ``amp`` and ``scale``.
        """
        import dataclasses
        state, physics_data, forcing_now, terrain_new = self._build_shortwave_inputs()
        sw = dataclasses.replace(parameters.shortwave_radiation,
                                 cloud_albedo_q_amp=jnp.asarray(amp),
                                 cloud_albedo_q_scale=jnp.asarray(scale))
        tuned = dataclasses.replace(parameters, shortwave_radiation=sw)
        _, out = get_shortwave_rad_fluxes(state, physics_data, tuned, forcing_now, terrain_new)
        return out.shortwave_rad.ftop

    def test_cloud_albedo_humidity_default_is_identity(self):
        """The amplitude 0 (the default) is SPEEDY's single cloud albedo whatever the scale, bit for bit."""
        self.assertEqual(float(parameters.shortwave_radiation.cloud_albedo_q_amp), 0.0)
        base = self._ftop_with_cloud_albedo(0.0, 5.0)
        np.testing.assert_array_equal(base, self._ftop_with_cloud_albedo(0.0, 0.3))
        state, physics_data, forcing_now, terrain_new = self._build_shortwave_inputs()
        _, ref = get_shortwave_rad_fluxes(state, physics_data, parameters, forcing_now, terrain_new)
        np.testing.assert_array_equal(base, ref.shortwave_rad.ftop)

    def test_cloud_albedo_humidity_response_is_monotonic(self):
        """A positive amplitude brightens cloud (less absorbed at the top of the atmosphere), a
        negative one dims it; the effect grows with |amp| and vanishes for a scale far below
        the cloud-base humidity (the factor has relaxed to its moist limit 1).
        """
        ref = float(jnp.sum(self._ftop_with_cloud_albedo(0.0, 5.0)))
        pos = [float(jnp.sum(self._ftop_with_cloud_albedo(a, 5.0))) for a in (0.25, 0.5, 1.0)]
        neg = [float(jnp.sum(self._ftop_with_cloud_albedo(a, 5.0))) for a in (-0.25, -0.5, -1.0 + 1e-3)]
        self.assertTrue(ref > pos[0] > pos[1] > pos[2])
        self.assertTrue(ref < neg[0] < neg[1] < neg[2])
        np.testing.assert_allclose(float(jnp.sum(self._ftop_with_cloud_albedo(1.0, 1e-3))), ref, rtol=1e-6)

    def test_cloud_albedo_humidity_gradient_check(self):
        """AD against a central difference for the two new parameters."""
        def f(amp, scale):
            return self._ftop_with_cloud_albedo(amp, scale)
        check_gradients(f, (jnp.asarray(0.3), jnp.asarray(5.0)), rtol=1e-2)

    def test_shortwave_heating_applied_every_step(self):
        """The exact failure mode of issue #752: one compute step followed by two
        replay steps must apply the same heating rate all three times, so the sum
        of the three tendencies is 3x the compute-step tendency (before the fix it
        was 1x, since replay steps returned zero).
        """
        state, physics_data, forcing_now, terrain_new = self._build_shortwave_inputs()
        tend_compute, physics_data_compute = get_shortwave_rad_fluxes(state, physics_data, parameters, forcing_now, terrain_new)

        sw_replay = physics_data_compute.shortwave_rad.copy(compute_shortwave=False)
        physics_data_replay = physics_data_compute.copy(shortwave_rad=sw_replay)

        tend_replay1, physics_data_replay1 = get_shortwave_rad_fluxes(state, physics_data_replay, parameters, forcing_now, terrain_new)
        tend_replay2, _ = get_shortwave_rad_fluxes(state, physics_data_replay1, parameters, forcing_now, terrain_new)

        total = tend_compute.temperature + tend_replay1.temperature + tend_replay2.temperature
        np.testing.assert_allclose(total, 3.0 * tend_compute.temperature)

    def test_clouds_skipped_on_replay_step(self):
        """get_clouds must carry the previous cloud fields unchanged on a replay
        step, and must actually (re)compute them on a compute step.
        """
        state, physics_data, forcing_now, terrain_new = self._build_realistic_state_and_data(compute_shortwave=False)
        initial_sw = physics_data.shortwave_rad

        _, physics_data_replay = get_clouds(state, physics_data, parameters, forcing_now, terrain_new)
        for field in ('qcloud', 'icltop', 'cloudc', 'cloudstr', 'gse'):
            np.testing.assert_allclose(getattr(physics_data_replay.shortwave_rad, field),
                                        getattr(initial_sw, field))

        sw_compute = physics_data.shortwave_rad.copy(compute_shortwave=True)
        physics_data_compute_input = physics_data.copy(shortwave_rad=sw_compute)
        _, physics_data_computed = get_clouds(state, physics_data_compute_input, parameters, forcing_now, terrain_new)

        self.assertFalse(np.allclose(physics_data_computed.shortwave_rad.cloudc, initial_sw.cloudc))

    @pytest.mark.filterwarnings(
        "error:scatter inputs have incompatible types:FutureWarning")
    def test_float64_forcing_keeps_both_cond_branches_at_the_carry_dtype(self):
        """The pySES precision split must type-check on both cond branches.

        The pySES backend turns ``jax_enable_x64`` on process-wide and runs
        its physics in float32 (``dycore.physics_dtype``), but not every
        input follows: the forcing it builds stays float64 (as a coupled
        driver's does), and so do ``SpeedyCoords``' vertical tables.
        ``get_clouds`` and ``get_shortwave_rad_fluxes`` each choose between a
        branch that recomputes from those inputs and one that passes the
        carried float32 fields through, so the recomputed branch comes out
        float64 unless it is pinned to the operand's dtypes, and
        ``lax.cond`` then rejects the pair before anything runs (#797).
        Both the compute and the replay step are exercised.

        The flag is set with ``jax.config.update`` and restored in a
        ``finally``, so a failure cannot leak float64 into later tests.
        """
        def cast(tree, dtype):
            return jax.tree.map(
                lambda leaf: jnp.asarray(leaf, dtype)
                if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating)
                else leaf, tree)

        prior = bool(jax.config.read("jax_enable_x64"))
        jax.config.update("jax_enable_x64", True)
        try:
            state, physics_data, forcing_now, terrain_new = (
                self._build_realistic_state_and_data())
            from jcm.physics.speedy.speedy_coords import (
                SpeedyCoords, get_speedy_coords)
            coords64 = SpeedyCoords.from_coordinate_system(
                get_speedy_coords(layers=kx, nodal_shape=(ix, il)))
            self.assertEqual(coords64.wvi.dtype, jnp.float64)
            state = cast(state, jnp.float32)
            physics_data = cast(physics_data, jnp.float32).copy(
                speedy_coords=coords64)
            terrain_new = cast(terrain_new, jnp.float32)
            params = cast(parameters, jnp.float32)
            forcing_now = cast(forcing_now, jnp.float64)
            self.assertEqual(forcing_now.sea_surface_temperature.dtype,
                             jnp.float64)

            def assert_carry_dtypes(result, reference):
                for (path, got), want in zip(
                        jax.tree_util.tree_flatten_with_path(result)[0],
                        jax.tree_util.tree_leaves(reference)):
                    self.assertEqual(got.dtype, jnp.asarray(want).dtype,
                                     jax.tree_util.keystr(path))

            _, clouds_data = get_clouds(
                state, physics_data, params, forcing_now, terrain_new)
            assert_carry_dtypes(clouds_data, physics_data)

            tend, computed = get_shortwave_rad_fluxes(
                state, clouds_data, params, forcing_now, terrain_new)
            assert_carry_dtypes(computed, physics_data)
            self.assertEqual(tend.temperature.dtype, jnp.float32)
            self.assertFalse(np.allclose(tend.temperature, 0.0))

            replay_in = computed.copy(shortwave_rad=computed.shortwave_rad.copy(
                compute_shortwave=False))
            tend_replay, _ = get_shortwave_rad_fluxes(
                state, replay_in, params, forcing_now, terrain_new)
            self.assertEqual(tend_replay.u_wind.dtype, jnp.float32)
            np.testing.assert_array_equal(tend_replay.temperature,
                                          tend.temperature)
        finally:
            jax.config.update("jax_enable_x64", prior)

    def test_get_zonal_average_fields_gradient_check(self):
        from jcm.utils import convert_back, convert_to_float
        """Test whether gradients are close for shortwave radiation"""
        qa = 0.5 * 1000. * jnp.array([0., 0.00035438, 0.00347954, 0.00472337, 0.00700214,0.01416442,0.01782708, 0.0216505])
        qsat = 1000. * jnp.array([0., 0.00037303, 0.00366268, 0.00787228, 0.01167024, 0.01490992, 0.01876534, 0.02279])
        # qsat's top entry is a placeholder zero, so a bare qa/qsat leaves a NaN
        # in rh that get_clouds passes straight through to its output and that
        # finite differencing then turns into a NaN reference gradient. q = 0
        # there, so the dry value 0 is the physical answer.
        rh = jnp.where(qsat > 0, qa / jnp.where(qsat > 0, qsat, 1.0), 0.0)
        geopotential = jnp.arange(7, -1, -1, dtype = float)
        se = .1*geopotential
        xy = (ix, il)
        zxy = (kx, ix, il)
        broadcast = lambda a: jnp.tile(a[:, jnp.newaxis, jnp.newaxis], (1,) + xy)
        qa, qsat, rh, geopotential, se = broadcast(qa), broadcast(qsat), broadcast(rh), broadcast(geopotential), broadcast(se)
        psa = jnp.ones(xy)
        precnv = -1.0 * jnp.ones(xy)
        precls = 4.0 * jnp.ones(xy)
        iptop = 8 * jnp.ones(xy, dtype=int)

        surface_flux = SurfaceFluxData.zeros(xy)
        humidity = HumidityData.zeros(xy, kx, rh=rh, qsat=qsat)
        convection = ConvectionData.zeros(xy, kx, iptop=iptop, precnv=precnv, se=se)
        condensation = CondensationData.zeros(xy, kx, precls=precls)
        sw_data = SWRadiationData.zeros(xy, kx)
        date_data = DateData.set_date(
            jdt.Datetime.from_pydatetime(jdt.to_datetime('2001-08-08'))
        )
        physics_data = PhysicsData.zeros(xy,kx,surface_flux=surface_flux, humidity=humidity, convection=convection, condensation=condensation, shortwave_rad=sw_data, dt_seconds=date_data.dt_seconds, speedy_coords=speedy_coords)
        state = PhysicsState.zeros(zxy, specific_humidity=qa, geopotential=geopotential, normalized_surface_pressure=psa)
        _, physics_data = get_clouds(state, physics_data, parameters, forcing, terrain)

        # Set float inputs
        physics_data_floats = convert_to_float(physics_data)
        state_floats = convert_to_float(state)
        forcing_floats = convert_to_float(forcing)
        terrain_floats = convert_to_float(terrain)

        def f(physics_data_f, state_f, forcing_f,terrain_f):
            data_out = get_zonal_average_fields(physics_data=convert_back(physics_data_f, physics_data), 
                                       state=convert_back(state_f, state), 
                                       forcing=convert_back(forcing_f, forcing), 
                                       terrain=convert_back(terrain_f, terrain)
                                       )
            return convert_to_float(data_out)
        
        # Zonal averaging is smooth in its arguments, so every rung of the
        # ladder qualifies and the check runs at the first one, eps = 5e-4.
        #
        # ``sia`` and ``coa`` are the two leaves held fixed, and the sigma grid
        # is not among them: this routine never touches it. They are
        # ``sin(radang)`` and ``cos(radang)`` of the same Gaussian latitudes
        # (speedy_coords.py:276-277), so they are not independent inputs at
        # all — a random direction that moves them separately leaves
        # sia^2 + coa^2 = 1 and asks the scheme for its response at a point
        # that is no latitude. That, and not convergence, is why they are
        # frozen; the physical input this check exercises is ``tyear``, whose
        # gradient stays live and carries the projection. Freezing the whole
        # ``speedy_coords`` struct, as this used to, additionally removed the
        # sigma grid from both sides for no reason at all. The clear-sky carry
        # is frozen too: this routine passes it through untouched, and a float32
        # central difference of an identity on O(1) leaves (its emissivities)
        # carries a rounding error of ulp(1)/eps ~ 2e-4, which is the
        # difference's error, not the scheme's.
        #
        # ``rtol`` is the float32 difference's resolution, not the gradient's:
        # every output this routine writes or passes on is O(1) against its own
        # RMS, so at eps = 5e-4 each element of the difference carries that same
        # ulp(1)/eps, and the projection inherits ~1e-4 of it (9.5e-5 on an
        # AVX2 host, 1.02e-4 on a CI runner, whose different vector width rounds
        # differently). In float64 the same comparison agrees to 6e-14, so the
        # gradient is exact and 1e-3 is headroom over the rounding alone. It is
        # also all the ladder certifies: a rung is accepted once it agrees with
        # its neighbour to ``CONVERGED_SPREAD`` = 1e-3.
        check_gradients(f, (physics_data_floats, state_floats, forcing_floats, terrain_floats), rtol=1e-3,
                        fixed_inputs=["speedy_coords/sia", "speedy_coords/coa", "clear_sky"])

    def test_get_shortwave_rad_fluxes_gradient_check(self):
        from jcm.utils import convert_back, convert_to_float
        """Test whether gradients are close for shortwave radiation"""
        xy = (ix, il)
        zxy = (kx, ix, il)
        physics_data = PhysicsData.ones(xy,kx,speedy_coords=speedy_coords)  # Create PhysicsData object (parameter)
        state =PhysicsState.ones(zxy)
        forcing = ForcingData.ones(xy)
        physics_data.shortwave_rad.compute_shortwave = True

        # Set float inputs
        physics_data_floats = convert_to_float(physics_data)
        state_floats = convert_to_float(state)
        parameters_floats = convert_to_float(parameters)
        forcing_floats = convert_to_float(forcing)
        terrain_floats = convert_to_float(terrain)

        def f(physics_data_f, state_f, parameters_f, forcing_f,terrain_f):
            tend_out, data_out = get_shortwave_rad_fluxes(physics_data=convert_back(physics_data_f, physics_data), 
                                       state=convert_back(state_f, state), 
                                       parameters=convert_back(parameters_f, parameters), 
                                       forcing=convert_back(forcing_f, forcing), 
                                       terrain=convert_back(terrain_f, terrain)
                                       )
            return convert_to_float(data_out)
        
        # PhysicsData.ones() is an unphysical state that sits on the tau2 and
        # stratc transmissivity where-branches; a step small enough to stay off
        # them is what jcm.testing's consistency search finds, which is why this
        # no longer needs the rtol=1 the fixed-step version did. Measured
        # agreement 7.2e-4.
        check_gradients(f, (physics_data_floats, state_floats, parameters_floats, forcing_floats, terrain_floats), rtol=1e-2)

    def test_clouds_gradient_check_realistic_values(self):
        from jcm.utils import convert_back, convert_to_float

        qsat = 1000. * jnp.array([0., 0.00037303, 0.00366268, 0.00787228, 0.01167024, 0.01490992, 0.01876534, 0.02279])
        # qa is set from a relative humidity that increases monotonically
        # downwards rather than from one fraction of qsat applied to the whole
        # column. A single fraction leaves rh constant over most of the column
        # and puts two levels exactly on the critical humidity rhcl1 = 0.3, and
        # the cover diagnosis reduces over that profile twice: cloudc is a
        # ``max`` over reference sigmas of ``relu(rh - rhcl1)`` and icltop an
        # argmax of rh over the free troposphere. A tie in the max and a relu
        # sitting on its hinge both leave automatic differentiation taking one
        # branch while a central difference returns the mean of the two — a
        # stable ~1.6% offset that no step size removes.
        rh_profile = jnp.linspace(0.35, 0.85, 8)
        qa = rh_profile * qsat
        # qsat's top entry is a placeholder zero, so a bare qa/qsat leaves a NaN
        # in rh that get_clouds passes straight through to its output and that
        # finite differencing then turns into a NaN reference gradient. q = 0
        # there, so the dry value 0 is the physical answer.
        rh = jnp.where(qsat > 0, qa / jnp.where(qsat > 0, qsat, 1.0), 0.0)
        geopotential = jnp.arange(7, -1, -1, dtype = float)
        se = .1*geopotential

        xy = (ix, il)
        zxy = (kx, ix, il)
        broadcast = lambda a: jnp.tile(a[:, jnp.newaxis, jnp.newaxis], (1,) + xy)
        qa, qsat, rh, geopotential, se = broadcast(qa), broadcast(qsat), broadcast(rh), broadcast(geopotential), broadcast(se)

        psa = jnp.ones(xy)
        precnv = -1.0 * jnp.ones(xy)
        precls = 4.0 * jnp.ones(xy)
        iptop = 8 * jnp.ones(xy, dtype=int)
        fmask = .7 * jnp.ones(xy)

        surface_flux = SurfaceFluxData.zeros(xy)
        humidity = HumidityData.zeros(xy, kx, rh=rh, qsat=qsat)
        convection = ConvectionData.zeros(xy, kx, iptop=iptop, precnv=precnv, se=se)
        condensation = CondensationData.zeros(xy, kx, precls=precls)
        sw_data = SWRadiationData.zeros(xy, kx, compute_shortwave=True)

        date_data = DateData.set_date(
            jdt.Datetime.from_pydatetime(jdt.to_datetime('2001-08-08'))
        )

        physics_data = PhysicsData.zeros(xy,kx,surface_flux=surface_flux, humidity=humidity, convection=convection, condensation=condensation, shortwave_rad=sw_data, dt_seconds=date_data.dt_seconds, speedy_coords=speedy_coords)
        state = PhysicsState.zeros(zxy, specific_humidity=qa, geopotential=geopotential, normalized_surface_pressure=psa)
        forcing = ForcingData.zeros(xy)
        # The land-sea mask lives on TerrainData; get_clouds blends the stratiform
        # cloud fraction towards its land value with it, so exercise a partly-land column.
        terrain_land = terrain.copy(fmask=fmask)

        # Set float inputs
        physics_data_floats = convert_to_float(physics_data)
        state_floats = convert_to_float(state)
        parameters_floats = convert_to_float(parameters)
        forcing_floats = convert_to_float(forcing)
        terrain_floats = convert_to_float(terrain_land)

        def f(physics_data_f, state_f, parameters_f, forcing_f,terrain_f):
            tend_out, data_out = get_clouds(physics_data=convert_back(physics_data_f, physics_data), 
                                       state=convert_back(state_f, state), 
                                       parameters=convert_back(parameters_f, parameters), 
                                       forcing=convert_back(forcing_f, forcing), 
                                       terrain=convert_back(terrain_f, terrain_land)
                                       )
            # icltop is an integer cloud-top level index that convert_to_float
            # promotes to a float leaf; its true slope is zero but a central
            # difference across a level change is a 1/eps spike, which swamps
            # the vjp inner product. Hold it fixed and check the rest.
            data_out = data_out.copy(shortwave_rad=data_out.shortwave_rad.copy(
                icltop=jnp.zeros_like(data_out.shortwave_rad.icltop)))
            return convert_to_float(data_out)
        
        # icltop is held fixed by f above (an integer cloud-top index has no
        # meaningful derivative); the residual is float32 differencing of
        # cloudc, which get_clouds clips at 1. Measured agreement 7.5e-7.
        #
        # speedy_coords/fsg is held fixed because no two-sided derivative
        # exists along it here, not because the check converges better
        # without it: it is what the cover diagnosis selects reference sigmas
        # and a stratosphere mask from, rather than evaluating a function of.
        # The rest of the sigma grid scales results and is left live — naming
        # the parent struct would freeze nine further leaves and stop checking
        # their gradients too. cover_smoothing stays live: the cover does not
        # depend on it (it shapes only the derivative), so its difference
        # quotient and its AD gradient are both exactly zero.
        check_gradients(f, (physics_data_floats, state_floats, parameters_floats, forcing_floats, terrain_floats), rtol=1e-3,
                        fixed_inputs=STRAT_SELECTOR_LEAVES)

class TestClearSkyAndBackscatter(unittest.TestCase):
    """The diagnostic clear-sky pass and the clear-sky backscatter reflectance."""

    setUp = TestShortWaveRadiation.setUp

    def _fluxes(self, params, cloud_scale=1.0):
        xy, zxy = (ix, il), (kx, ix, il)
        qa = 0.5 * 1000. * jnp.array([0., 0.00035438, 0.00347954, 0.00472337, 0.00700214,
                                      0.01416442, 0.01782708, 0.0216505])
        qsat = 1000. * jnp.array([0., 0.00037303, 0.00366268, 0.00787228, 0.01167024,
                                  0.01490992, 0.01876534, 0.02279])
        rh = qa / jnp.where(qsat > 0, qsat, 1.0)
        broadcast = lambda a: jnp.tile(a[:, jnp.newaxis, jnp.newaxis], (1,) + xy)
        qa, qsat, rh = broadcast(qa), broadcast(qsat), broadcast(rh)
        se = broadcast(2000. * jnp.arange(7, -1, -1, dtype=float))
        terrain_new, speedy_c = convert_to_speedy_latitudes(terrain.copy(fmask=0.3 * np.ones(xy)),
                                                            speedy_coords)
        physics_data = PhysicsData.zeros(
            xy, kx,
            humidity=HumidityData.zeros(xy, kx, rh=rh, qsat=qsat),
            convection=ConvectionData.zeros(xy, kx, iptop=4 * np.ones(xy, dtype=int),
                                            precnv=np.ones(xy), se=se),
            condensation=CondensationData.zeros(xy, kx, precls=4.0 * np.ones(xy)),
            shortwave_rad=SWRadiationData.zeros(xy, kx, compute_shortwave=True),
            speedy_coords=speedy_c)
        state = PhysicsState.zeros(zxy, specific_humidity=qa, normalized_surface_pressure=jnp.ones(xy))
        date_data = DateData.set_date(jdt.Datetime.from_pydatetime(jdt.to_datetime('2001-03-21')))
        forcing_now = ForcingData.zeros(xy).select(date_data)
        physics_data = get_zonal_average_fields(state, physics_data, forcing_now, terrain_new)
        _, physics_data = get_clouds(state, physics_data, params, forcing_now, terrain_new)
        sw = physics_data.shortwave_rad
        physics_data = physics_data.copy(shortwave_rad=sw.copy(
            cloudc=cloud_scale * sw.cloudc, cloudstr=cloud_scale * sw.cloudstr))
        _, physics_data = get_shortwave_rad_fluxes(state, physics_data, params, forcing_now, terrain_new)
        return physics_data

    def test_clear_sky_equals_all_sky_without_cloud(self):
        out = self._fluxes(parameters, cloud_scale=0.0)
        np.testing.assert_allclose(out.clear_sky.ftop_sw, out.shortwave_rad.ftop, rtol=1e-6, atol=1e-4)
        np.testing.assert_allclose(out.clear_sky.tau2, out.mod_radcon.tau2, rtol=1e-6)

    def test_clouds_reflect_and_trap(self):
        out = self._fluxes(parameters)
        lit = np.asarray(out.shortwave_rad.fsol) > 50.0
        swcre = np.asarray(out.shortwave_rad.ftop - out.clear_sky.ftop_sw)
        self.assertTrue(np.all(swcre[lit] < 0.0))  # clouds brighten the planet
        # the cloud-free longwave transmissivity is at least the cloudy one in every band
        self.assertTrue(bool(jnp.all(out.clear_sky.tau2 >= out.mod_radcon.tau2 - 1e-7)))

    def test_backscatter_is_zero_by_default_and_conserves_energy(self):
        import dataclasses
        base = self._fluxes(parameters)
        self.assertEqual(float(parameters.shortwave_radiation.refclr), 0.0)
        sw = dataclasses.replace(parameters.shortwave_radiation, refclr=jnp.array(0.05))
        bright = self._fluxes(parameters.copy(shortwave_radiation=sw)
                              if hasattr(parameters, "copy")
                              else dataclasses.replace(parameters, shortwave_radiation=sw))
        lit = np.asarray(base.shortwave_rad.fsol) > 50.0
        # more is reflected to space, clear sky and all sky, and less reaches the surface
        self.assertTrue(np.all(np.asarray(bright.clear_sky.ftop_sw < base.clear_sky.ftop_sw)[lit]))
        self.assertTrue(np.all(np.asarray(bright.shortwave_rad.rsds < base.shortwave_rad.rsds)[lit]))
        # incoming = reflected to space + absorbed in the column + absorbed at the surface
        for out in (base, bright):
            sw_ = out.shortwave_rad
            budget = sw_.ftop - jnp.sum(sw_.dfabs, axis=0) - sw_.rsns
            np.testing.assert_allclose(budget, 0.0, atol=2e-3)


class TestCloudDiagnosticsResolutionInvariance(unittest.TestCase):
    """The cloud diagnostics feeding the SW scheme are evaluated at fixed sigma
    surfaces, so on smooth analytic profiles they must agree across vertical
    grids (up to the linear-interpolation error of representing the profile on
    each grid). This is the property that keeps the stratocumulus SW feedback
    from drifting with the number of levels.
    """

    @staticmethod
    def _cloud_diagnostics(kx, ix=64, il=32):
        """Run get_clouds on analytic sigma-profiles discretized to kx levels."""
        from jcm.forcing import ForcingData
        from jcm.physics.speedy.physics_data import (
            SurfaceFluxData, HumidityData, ConvectionData, CondensationData,
            SWRadiationData, PhysicsData,
        )
        from jcm.physics_interface import PhysicsState
        from jcm.physics.radiation.speedy_shortwave import get_clouds
        from jcm.physics.speedy.params import Parameters
        from jcm.terrain import TerrainData
        from jcm.physics.speedy.speedy_coords import SpeedyCoords, get_speedy_coords

        parameters = Parameters.default()
        coords = get_speedy_coords(layers=kx, nodal_shape=(ix, il))
        terrain = TerrainData.aquaplanet(coords)
        speedy_coords = SpeedyCoords.from_coordinate_system(coords)
        sig = speedy_coords.fsg[:, jnp.newaxis, jnp.newaxis]

        # Smooth analytic profiles of sigma with a free-troposphere RH maximum
        # and a moist boundary layer, modulated horizontally so columns differ.
        xmod = 0.8 + 0.4 * jnp.arange(ix)[:, jnp.newaxis] / ix
        rh = xmod * (0.15 + 0.55 * jnp.exp(-((sig - 0.55) / 0.3) ** 2)
                     + 0.25 * sig ** 6)
        qsat = 25.0 * sig ** 3 + 1e-3            # [g/kg], smooth in sigma
        qa = rh * qsat
        phig = 70000.0 * (1.0 - sig) ** 1.2       # [J/kg], monotone in height
        se = 300000.0 + 0.4 * phig                # stable static-energy profile
        se, qa, qsat, rh, phig = (jnp.broadcast_to(f, (kx, ix, il))
                                  for f in (se, qa, qsat, rh, phig))

        xy = (ix, il)
        humidity = HumidityData.zeros(xy, kx, rh=rh, qsat=qsat)
        convection = ConvectionData.zeros(
            xy, kx, iptop=jnp.full(xy, kx, dtype=int),
            precnv=jnp.zeros(xy), se=se)
        condensation = CondensationData.zeros(xy, kx, precls=jnp.zeros(xy))
        sw_data = SWRadiationData.zeros(xy, kx, compute_shortwave=True)
        physics_data = PhysicsData.zeros(
            xy, kx, surface_flux=SurfaceFluxData.zeros(xy),
            humidity=humidity, convection=convection,
            condensation=condensation, shortwave_rad=sw_data,
            speedy_coords=speedy_coords)
        state = PhysicsState.zeros(
            (kx, ix, il), specific_humidity=qa, geopotential=phig,
            normalized_surface_pressure=jnp.ones(xy))

        _, data_out = get_clouds(state, physics_data, parameters,
                                 ForcingData.zeros(xy), terrain)
        return data_out.shortwave_rad

    def test_gse_cloudc_clstr_agree_across_level_counts(self):
        ref = self._cloud_diagnostics(kx=8)
        for kx in (16, 24):
            sw = self._cloud_diagnostics(kx=kx)
            # gse: static-energy gradient over a fixed sigma interval. se and
            # phig are linear in each other here, so gse is grid-independent.
            np.testing.assert_allclose(sw.gse, ref.gse, rtol=1e-4,
                                       err_msg=f"gse drifted at nlev={kx}")
            # cloudc/cloudstr: fixed-sigma RH sampling; agreement is limited
            # only by linear interpolation of the smooth RH profile.
            np.testing.assert_allclose(sw.cloudc, ref.cloudc, atol=0.05,
                                       err_msg=f"cloudc drifted at nlev={kx}")
            np.testing.assert_allclose(sw.cloudstr, ref.cloudstr, atol=0.05,
                                       err_msg=f"cloudstr drifted at nlev={kx}")


class TestStratiformCloudCoverBounded(unittest.TestCase):
    """The land-branch stratiform amplification clstrl = max(clstr, clsminl) *
    rh[surface] is unbounded when the lowest layer supersaturates; the cover
    must nevertheless remain a fraction (the SW scheme's layer transmission
    1 - albcls*clstr goes negative — numerically explosive — for clstr > 2).
    """

    def test_clstr_capped_under_supersaturated_land_surface(self):
        from jcm.forcing import ForcingData
        from jcm.physics.speedy.physics_data import (
            SurfaceFluxData, HumidityData, ConvectionData, CondensationData,
            SWRadiationData, PhysicsData,
        )
        from jcm.physics_interface import PhysicsState
        from jcm.physics.radiation.speedy_shortwave import get_clouds
        from jcm.physics.speedy.params import Parameters
        from jcm.terrain import TerrainData
        from jcm.physics.speedy.speedy_coords import SpeedyCoords, get_speedy_coords

        kx, ix, il = 8, 64, 32
        parameters = Parameters.default()
        coords = get_speedy_coords(layers=kx, nodal_shape=(ix, il))
        terrain = TerrainData.aquaplanet(coords)
        terrain = terrain.copy(fmask=jnp.ones((ix, il)))   # all land
        speedy_coords = SpeedyCoords.from_coordinate_system(coords)
        sig = speedy_coords.fsg[:, jnp.newaxis, jnp.newaxis]

        # Strongly stable BL (large gse -> fstab = 1) and a 5x supersaturated
        # surface layer, the wintertime-Antarctica configuration that produced
        # clstr ~ 5-7 at high nlev.
        rh = jnp.broadcast_to(jnp.where(sig > 0.9, 5.0, 0.05), (kx, ix, il))
        qsat = jnp.broadcast_to(25.0 * sig ** 3 + 1e-3, (kx, ix, il))
        qa = rh * qsat
        phig = 70000.0 * (1.0 - sig) ** 1.2
        se = jnp.broadcast_to(300000.0 + 5.0 * phig, (kx, ix, il))
        se, phig = (jnp.broadcast_to(f, (kx, ix, il)) for f in (se, phig))

        xy = (ix, il)
        physics_data = PhysicsData.zeros(
            xy, kx, surface_flux=SurfaceFluxData.zeros(xy),
            humidity=HumidityData.zeros(xy, kx, rh=rh, qsat=qsat),
            convection=ConvectionData.zeros(
                xy, kx, iptop=jnp.full(xy, kx, dtype=int),
                precnv=jnp.zeros(xy), se=se),
            condensation=CondensationData.zeros(xy, kx, precls=jnp.zeros(xy)),
            shortwave_rad=SWRadiationData.zeros(xy, kx, compute_shortwave=True),
            speedy_coords=speedy_coords)
        state = PhysicsState.zeros(
            (kx, ix, il), specific_humidity=qa, geopotential=phig,
            normalized_surface_pressure=jnp.ones(xy))

        _, data_out = get_clouds(state, physics_data, parameters,
                                 ForcingData.zeros(xy), terrain)
        clstr = data_out.shortwave_rad.cloudstr
        self.assertTrue(bool((clstr <= 1.0 + 1e-6).all()),
                        msg=f'clstr max {float(clstr.max())} exceeds 1')
        self.assertTrue(bool((clstr >= 0.0).all()))


class TestExpm1CancellationIdiom(unittest.TestCase):
    """#571: ``-expm1(-x)`` replaces ``1 - exp(-x)`` for float32 stability.

    speedy_shortwave/speedy_longwave form layer absorptivity/emissivity as
    ``1 - tau`` where ``tau = exp(-optical_depth)`` is already rounded to a
    float near 1 for a thin or weakly-absorbing layer (the dry stratosphere,
    low-humidity bands): the subtraction then cancels most of the result's
    significant digits. ``-expm1(-optical_depth)``, computed from the SAME
    optical depth rather than from the already-rounded ``tau``, is the
    textbook non-cancelling idiom (jax-rrtmgp#17 used it for the grey
    two-stream solver's equivalent terms). Both forms are the same analytic
    expression, so they agree to float64 round-off everywhere; this sweep
    pins that they diverge sharply in float32 at thin optical depths and
    confirms the new form stays close to float32 machine precision across
    the whole thin-to-thick range the model actually runs at (dry upper
    atmosphere through optically thick low cloud).
    """

    def test_f32_vs_f64_thin_to_thick_sweep(self):
        # float64 "ground truth" via plain numpy, independent of
        # jax_enable_x64 (left at its session default throughout).
        optical_depth64 = np.array(
            [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 50.0],
            dtype=np.float64)
        old64 = 1.0 - np.exp(-optical_depth64)
        new64 = -np.expm1(-optical_depth64)
        # The two forms are algebraically identical; at float64 they must
        # agree to round-off everywhere, including the thin end where
        # float32 is shown below to disagree sharply.
        np.testing.assert_allclose(old64, new64, rtol=1e-12, atol=1e-15)

        optical_depth32 = jnp.asarray(optical_depth64, dtype=jnp.float32)
        old32 = np.asarray(1.0 - jnp.exp(-optical_depth32), dtype=np.float64)
        new32 = np.asarray(-jnp.expm1(-optical_depth32), dtype=np.float64)

        old_rel_err = np.abs(old32 - new64) / np.maximum(new64, 1e-300)
        new_rel_err = np.abs(new32 - new64) / np.maximum(new64, 1e-300)

        thin = optical_depth64 <= 1e-4
        self.assertGreater(
            old_rel_err[thin].max(), 1e-2,
            "expected the naive 1 - exp(-x) form to lose precision in "
            "float32 at thin optical depths -- if this now passes, the "
            "cancellation this test guards against may have regressed "
            "elsewhere into a form that no longer reproduces it")
        self.assertLess(
            new_rel_err.max(), 1e-5,
            "-expm1(-x) should stay close to float32 machine precision "
            "(~1.2e-7) across the whole thin-to-thick sweep")

    def test_longwave_layer_emissivity_f32_matches_f64_reference(self):
        """``mod_radcon.emis2`` (the longwave layer emissivity, #571) stays
        close to a float64 reference when the model runs in float32 -- the
        thin-layer stratospheric bands (near-zero absorptivity) are exactly
        where the old ``1 - tau2`` form lost precision.

        float64 is toggled on temporarily (restored in ``finally``, so a
        failure cannot leak it into later tests -- the established pattern
        in ``TestNumericalPrecision`` above).
        """
        from jcm.physics.radiation.speedy_shortwave import shortwave_rad_fluxes
        from jcm.physics.speedy.physics_data import PhysicsData
        from jcm.physics.speedy.params import Parameters
        from jcm.physics_interface import PhysicsState, PhysicsTendency
        from jcm.forcing import ForcingData
        from jcm.terrain import TerrainData
        from jcm.physics.speedy.speedy_coords import SpeedyCoords, get_speedy_coords

        kx, ix, il = 8, 64, 32

        def run(dtype):
            parameters = Parameters.default()
            coords = get_speedy_coords(layers=kx, nodal_shape=(ix, il))
            terrain = TerrainData.aquaplanet(coords)
            speedy_coords = SpeedyCoords.from_coordinate_system(coords)
            state = PhysicsState.zeros(
                (kx, ix, il),
                temperature=jnp.full((kx, ix, il), 250.0, dtype=dtype),
                specific_humidity=jnp.full((kx, ix, il), 1e-4, dtype=dtype),
                normalized_surface_pressure=jnp.ones((ix, il), dtype=dtype))
            physics_data = PhysicsData.zeros(
                (ix, il), kx, speedy_coords=speedy_coords)
            physics_data.shortwave_rad.compute_shortwave = True
            tendencies = PhysicsTendency.zeros(shape=(kx, ix, il))
            _, data_out, _, _, _, _ = shortwave_rad_fluxes(
                (state, physics_data, parameters, ForcingData.zeros((ix, il)),
                 terrain, tendencies))
            return data_out.mod_radcon.tau2, data_out.mod_radcon.emis2

        tau2_32, emis2_32 = run(jnp.float32)

        prior = bool(jax.config.read("jax_enable_x64"))
        jax.config.update("jax_enable_x64", True)
        try:
            tau2_64, emis2_64 = run(jnp.float64)
        finally:
            jax.config.update("jax_enable_x64", prior)

        # The two dtypes must agree closely (this is the point of #571: a
        # float32 run should not lose precision relative to float64) AND
        # emis2 must be the non-cancelling complement of tau2, not literally
        # ``1 - tau2`` recomputed from the rounded transmissivity.
        np.testing.assert_allclose(
            np.asarray(emis2_32, dtype=np.float64), np.asarray(emis2_64),
            rtol=2e-5, atol=1e-6)
        np.testing.assert_allclose(
            np.asarray(tau2_32, dtype=np.float64), np.asarray(tau2_64),
            rtol=2e-5, atol=1e-6)
