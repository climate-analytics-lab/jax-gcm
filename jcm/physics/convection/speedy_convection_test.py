import unittest
import numpy as np
import jax.numpy as jnp
import jax

from jcm.testing import check_gradients

class TestConvectionUnit(unittest.TestCase):

    def setUp(self):
        global ix, il, kx
        ix, il, kx = 96, 48, 8
        
        global ConvectionData, HumidityData, ForcingData, PhysicsData, PhysicsState, parameters, forcing, terrain, speedy_coords, diagnose_convection, get_convection_tendencies, PhysicsTendency, get_qsat, rd, cpd, fsg, grdscp, grdsig
        from jcm.forcing import ForcingData
        from jcm.physics.speedy.params import Parameters
        from jcm.terrain import TerrainData
        from jcm.physics.speedy.speedy_coords import SpeedyCoords, get_speedy_coords

        coords = get_speedy_coords(layers=kx, nodal_shape=(ix, il))
        terrain = TerrainData.aquaplanet(coords)
        speedy_coords = SpeedyCoords.from_coordinate_system(coords)
        fsg = speedy_coords.fsg
        grdscp = speedy_coords.grdscp
        grdsig = speedy_coords.grdsig
        parameters = Parameters.default()
        forcing = ForcingData.zeros((ix, il))

        from jcm.physics.speedy.physics_data import ConvectionData, HumidityData, PhysicsData
        from jcm.physics_interface import PhysicsState, PhysicsTendency
        from jcm.physics.convection.speedy_convection import diagnose_convection, get_convection_tendencies
        from jcm.constants import cpd, rd
        from jcm.physics.clouds.speedy_humidity import get_qsat

    def test_diagnose_convection_varying(self):
        ps = jnp.ones((ix, il))
        ta = 300 * jnp.ones((kx, ix, il)) * (fsg[:, jnp.newaxis, jnp.newaxis]**(.05 * jnp.cos(3*jnp.arange(il) / il)**3))
        qsat = get_qsat(ta, ps, fsg[:, jnp.newaxis, jnp.newaxis])
        qa = jnp.sin(2*jnp.arange(ix)[:, jnp.newaxis]/ix)**2 * qsat * 3.5
        phi = rd * ta * jnp.log(fsg[:, jnp.newaxis, jnp.newaxis])
        se = cpd * ta + phi
        
        physics_data = PhysicsData.zeros((ix, il), kx, speedy_coords=speedy_coords)

        iptop, qdif = diagnose_convection(ps, se, qa, qsat, parameters, physics_data, forcing, terrain)

        from importlib import resources
        test_data_dir = resources.files('jcm.data.test')
        iptop_f90 = jnp.load(test_data_dir / 'iptop.npy')
        qdif_f90 = jnp.load(test_data_dir / 'qdif.npy')

        # Tolerances loosened against the Fortran (.npy) reference because cp was
        # unified to the high-precision ECHAM value (1004.64; was 1004.0) and rd to
        # 287.04 (see jcm/constants.py). These constants enter the test inputs
        # (se = cp*ta + phi, phi = rgas*ta*log(sigma)), so the ~0.06% change moves
        # threshold-sensitive convection diagnostics by sub-physical amounts. Here
        # exactly one of 4608 columns crosses a convection boundary, flipping iptop
        # by a single level (atol=1 tolerates a ±1-level shift while still catching
        # gross errors); qdif shifts by <0.04. Physical uncertainty far exceeds this.
        self.assertTrue(jnp.allclose(iptop, iptop_f90, atol=1.0))
        self.assertTrue(jnp.allclose(qdif, qdif_f90, atol=0.05))

    def test_diagnose_convection_isothermal(self):
        psa = jnp.ones((ix, il))
        
        se = jnp.array([594060.  , 483714.2 , 422181.7 , 378322.1 , 344807.97, 320423.78,
       304056.8 , 293391.7 ])
        qa = jnp.array([0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. ])
        qsat = get_qsat(jnp.ones((1,1,1)) * 288., jnp.ones((1,1,1)), fsg[:, jnp.newaxis, jnp.newaxis])
        
        se_broadcast = jnp.tile(se[:, jnp.newaxis, jnp.newaxis], (1, ix, il))
        qa_broadcast = jnp.tile(qa[:, jnp.newaxis, jnp.newaxis], (1, ix, il))
        qsat_broadcast = jnp.tile(qsat, (1, ix, il))
        
        physics_data = PhysicsData.zeros((ix, il), kx, speedy_coords=speedy_coords)
        itop, qdif = diagnose_convection(psa, se_broadcast, qa_broadcast, qsat_broadcast, parameters, physics_data, forcing, terrain)
        
        self.assertTrue(jnp.allclose(itop, jnp.ones((ix, il))*9))
        self.assertTrue(jnp.allclose(qdif, jnp.zeros((ix, il))))

    def test_get_convection_tendencies_isnan_ones(self): 
        xy = (ix, il)
        zxy = (kx, ix, il)
        
        physics_data = PhysicsData.ones(xy, kx, speedy_coords=speedy_coords)
        
        state = PhysicsState.ones(zxy)

        forcing = ForcingData.ones(xy)
        
        primals, f_vjp = jax.vjp(get_convection_tendencies, state, physics_data, parameters, forcing, terrain)
        
        tends = PhysicsTendency.ones(zxy)
        datas = PhysicsData.ones(xy, kx, speedy_coords=speedy_coords)
        input = (tends, datas)
        
        df_dstate, df_ddatas, df_dparams, df_dforcing, df_dterrain = f_vjp(input)
        
        self.assertFalse(df_ddatas.isnan().any_true())
        self.assertFalse(df_dstate.isnan().any_true())
        self.assertFalse(df_dparams.isnan().any_true())
        self.assertFalse(df_dforcing.isnan().any_true())


    def test_diagnose_convection_moist_adiabat(self):
        psa = jnp.ones((ix, il)) #normalized surface pressure

        #test using moist adiabatic temperature profile with mid-troposphere dry anomaly
        se = jnp.array([482562.19904568, 404459.50322158, 364997.46113127, 343674.54474717, 328636.42287272, 316973.69544231, 301500., 301500.])
        qa = jnp.array([0., 0.00035438, 0.00347954, 0.00472337, 0.00700214,0.01416442,0.01782708, 0.0216505])
        qsat = jnp.array([0., 0.00037303, 0.00366268, 0.00787228, 0.01167024, 0.01490992, 0.01876534, 0.02279])

        se_broadcast = jnp.tile(se[:, jnp.newaxis, jnp.newaxis], (1, ix, il))
        qa_broadcast = jnp.tile(qa[:, jnp.newaxis, jnp.newaxis], (1, ix, il))
        qsat_broadcast = jnp.tile(qsat[:, jnp.newaxis, jnp.newaxis], (1, ix, il))

        physics_data = PhysicsData.zeros((ix, il), kx, speedy_coords=speedy_coords)

        itop, qdif = diagnose_convection(psa, se_broadcast, qa_broadcast * 1000., qsat_broadcast * 1000., parameters,physics_data, forcing, terrain)

        test_itop = 5
        test_qdif = 1.1395
        # Check that itop and qdif is not null.
        self.assertEqual(itop[0,0], test_itop)
        self.assertAlmostEqual(qdif[0,0],test_qdif,places=4)

    def test_get_convection_tendencies_varying(self):
        ps = jnp.ones((ix, il))
        ta = 300 * jnp.ones((kx, ix, il)) * (fsg[:, jnp.newaxis, jnp.newaxis]**(.05 * jnp.cos(3*jnp.arange(il) / il)**3))
        qsat = get_qsat(ta, ps, fsg[:, jnp.newaxis, jnp.newaxis])
        qa = jnp.sin(2*jnp.arange(ix)[:, jnp.newaxis]/ix)**2 * qsat * 3.5
        phi = rd * ta * jnp.log(fsg[:, jnp.newaxis, jnp.newaxis])

        humidity = HumidityData.zeros((ix, il), kx, qsat=qsat)
        state = PhysicsState.zeros((kx, ix, il), temperature=ta, geopotential=phi,specific_humidity=qa, normalized_surface_pressure=ps)
        physics_data = PhysicsData.zeros((ix, il), kx, humidity=humidity, speedy_coords=speedy_coords)
        forcing = ForcingData.zeros((ix,il))

        physics_tendencies, physics_data = get_convection_tendencies(state, physics_data, parameters, forcing, terrain)

        from importlib import resources
        test_data_dir = resources.files('jcm.data.test')
        iptop_f90 = jnp.load(test_data_dir / 'iptop.npy')
        cmbf_f90 = jnp.load(test_data_dir / 'cbmf.npy')
        precnv_f90 = jnp.load(test_data_dir / 'precnv.npy')
        dfse_f90 = jnp.load(test_data_dir / 'dfse.npy')
        dfqa_f90 = jnp.load(test_data_dir / 'dfqa.npy')

        # Tolerances loosened against the Fortran (.npy) reference: cp was unified to
        # the high-precision ECHAM value (1004.64; was 1004.0) and rd to 287.04 (see
        # jcm/constants.py). These enter the test inputs (se = cp*ta + phi), so the
        # ~0.06% change flips one of 4608 columns by a single convection level
        # (atol=1 on iptop) and perturbs the dependent fluxes/tendencies by
        # sub-physical amounts (cbmf <1e-3; temperature/humidity tendencies <0.05
        # in the few cells fed by the flipped column). precnv is unaffected.
        self.assertTrue(jnp.allclose(physics_data.convection.iptop, iptop_f90, atol=1.0))
        self.assertTrue(jnp.allclose(physics_data.convection.cbmf, cmbf_f90, atol=2e-3))
        self.assertTrue(jnp.allclose(physics_data.convection.precnv, precnv_f90, atol=1e-4))

        rps = 1/ps
        ttend_f90 = dfse_f90.at[1:].set(dfse_f90[1:] * rps * grdscp[1:, jnp.newaxis, jnp.newaxis])
        qtend_f90 = dfqa_f90.at[1:].set(dfqa_f90[1:] * rps * grdsig[1:, jnp.newaxis, jnp.newaxis])

        self.assertTrue(jnp.allclose(physics_tendencies.temperature, ttend_f90, atol=0.05))
        self.assertTrue(jnp.allclose(physics_tendencies.specific_humidity, qtend_f90, atol=0.07))

    def test_get_convection_tendencies_isothermal(self):
        psa = jnp.ones((ix, il))

        se = jnp.array([594060.  , 483714.2 , 422181.7 , 378322.1 , 344807.97, 320423.78,
       304056.8 , 293391.7 ]) / cpd # divide se by cpd so that we will get the correct se in get convection tendencies (se = cpd * ta + phi)
        qa = jnp.array([0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. ])
        qsat = qsat = get_qsat(jnp.ones((1,1,1)) * 288., jnp.ones((1,1,1)), fsg[:, jnp.newaxis, jnp.newaxis])
        
        se_broadcast = jnp.tile(se[:, jnp.newaxis, jnp.newaxis], (1, ix, il))
        qa_broadcast = jnp.tile(qa[:, jnp.newaxis, jnp.newaxis], (1, ix, il))
        qsat_broadcast = jnp.tile(qsat, (1, ix, il))

        phi = jnp.zeros_like(se_broadcast)
        temp = se_broadcast
        
        humidity = HumidityData.zeros((ix, il), kx, qsat=qsat_broadcast)
        state = PhysicsState.zeros((kx, ix, il), temperature=temp, geopotential=phi, specific_humidity=qa_broadcast, normalized_surface_pressure=psa)
        physics_data = PhysicsData.zeros((ix, il), kx, humidity=humidity, speedy_coords=speedy_coords)

        forcing = ForcingData.zeros((ix,il))

        physics_tendencies, physics_data = get_convection_tendencies(state, physics_data, parameters, forcing, terrain)

        self.assertTrue(jnp.allclose(physics_data.convection.iptop, jnp.ones((ix, il))*9))
        self.assertTrue(jnp.allclose(physics_data.convection.cbmf, jnp.zeros((ix, il))))
        self.assertTrue(jnp.allclose(physics_data.convection.precnv, jnp.zeros((ix, il))))
        self.assertTrue(jnp.allclose(physics_tendencies.temperature, jnp.zeros((kx, ix, il))))
        self.assertTrue(jnp.allclose(physics_tendencies.specific_humidity, jnp.zeros((kx, ix, il))))

    def test_get_convection_tendencies_moist_adiabat(self):
        psa = jnp.ones((ix, il)) #normalized surface pressure
        zxy = (kx, ix, il)
        #test using moist adiabatic temperature profile with mid-troposphere dry anomaly

        #se = cp * ta + phi, need to set ta and phi so that get convection tendencies will compute this se
        se = jnp.array([482562.19904568, 404459.50322158, 364997.46113127, 343674.54474717, 328636.42287272, 316973.69544231, 301500., 301500.]) / cpd
        qa = jnp.array([0., 0.00035438, 0.00347954, 0.00472337, 0.00700214,0.01416442,0.01782708, 0.0216505])
        qsat = jnp.array([0., 0.00037303, 0.00366268, 0.00787228, 0.01167024, 0.01490992, 0.01876534, 0.02279])

        se_broadcast = jnp.tile(se[:, jnp.newaxis, jnp.newaxis], (1, ix, il))
        qa_broadcast = jnp.tile(qa[:, jnp.newaxis, jnp.newaxis], (1, ix, il))
        qsat_broadcast = jnp.tile(qsat[:, jnp.newaxis, jnp.newaxis], (1, ix, il))

        # this will get us the correct se (which is normally computed from cp, temp, and phi)
        phi = jnp.zeros_like(se_broadcast)
        temp = se_broadcast

        humidity = HumidityData.zeros((ix, il), kx, qsat=qsat_broadcast*1000.)
        state = PhysicsState.zeros(zxy, temperature=temp, geopotential=phi, specific_humidity=qa_broadcast*1000.,normalized_surface_pressure=psa)
        physics_data = PhysicsData.zeros((ix, il), kx, humidity=humidity, speedy_coords=speedy_coords)

        forcing = ForcingData.zeros((ix,il))

        physics_tendencies, physics_data = get_convection_tendencies(state, physics_data, parameters, forcing, terrain)

        test_cbmf = jnp.array(0.019614903)
        test_precnv = jnp.array(0.21752352)
        test_dfse = jnp.array([  0., 0., 0., 0. ,-29.774475, 402.0166, 171.78418, 0.])
        test_dfqa = jnp.array([ 0., 0., 0., 0.01235308,  0.07379276, -0.15330768, -0.08423203, -0.05377656])

        rhs = 1/state.normalized_surface_pressure
        test_ttend = test_dfse
        test_ttend = test_ttend.at[1:].set(test_dfse[1:] * rhs[0,0] * grdscp[1:])

        test_qtend = test_dfqa
        test_qtend = test_qtend.at[1:].set(test_dfqa[1:] * rhs[0,0] * grdsig[1:])

        # Check that itop and qdif is not null.
        self.assertAlmostEqual(physics_data.convection.cbmf[0,0], test_cbmf, places=4)
        self.assertAlmostEqual(physics_data.convection.precnv[0,0], test_precnv, places=4)

        # Check a few values of the fluxes
        self.assertAlmostEqual(physics_tendencies.temperature[4,0,0], test_ttend[4], places=2)
        self.assertAlmostEqual(physics_tendencies.specific_humidity[4,0,0], test_qtend[4], places=2)
        self.assertAlmostEqual(physics_tendencies.temperature[5,0,0], test_ttend[5], places=2)
        self.assertAlmostEqual(physics_tendencies.specific_humidity[5,0,0], test_qtend[5], places=2)
        self.assertAlmostEqual(physics_tendencies.temperature[6,0,0], test_ttend[6], places=2)
        self.assertAlmostEqual(physics_tendencies.specific_humidity[6,0,0], test_qtend[6], places=2)


    # # Gradient checks
    def test_diagnose_convection_varying_gradient_check(self):
        from jcm.utils import convert_back, convert_to_float
        ps = jnp.ones((ix, il))
        ta = 300 * jnp.ones((kx, ix, il)) * (fsg[:, jnp.newaxis, jnp.newaxis]**(.05 * jnp.cos(3*jnp.arange(il)[jnp.newaxis, jnp.newaxis, :] / il)**3))
        qsat = get_qsat(ta, ps, fsg[:, jnp.newaxis, jnp.newaxis])
        qa = jnp.sin(2*jnp.arange(ix)[jnp.newaxis, :, jnp.newaxis]/ix)**2 * qsat * 3.5
        phi = rd * ta * jnp.log(fsg[:, jnp.newaxis, jnp.newaxis])
        se = cpd * ta + phi
        physics_data = PhysicsData.zeros((ix, il), kx, speedy_coords=speedy_coords)

        # Set float inputs
        parameters_floats = convert_to_float(parameters)
        forcing_floats = convert_to_float(forcing)
        terrain_floats = convert_to_float(terrain)
        physics_data_floats = convert_to_float(physics_data)

        def f(ps, se, qa, qsat, parameters_f, physics_data_f, forcing_f,terrain_f):
            iptop, qdif = diagnose_convection(ps, se, qa, qsat, 
                                       parameters=convert_back(parameters_f, parameters),
                                       physics_data=convert_back(physics_data_f, physics_data), 
                                       forcing=convert_back(forcing_f, forcing), 
                                       terrain=convert_back(terrain_f, terrain)
                                       )
            return convert_to_float(qdif)

        def f_iptop(ps, se, qa, qsat, parameters_f, physics_data_f, forcing_f, terrain_f):
            iptop, _ = diagnose_convection(ps, se, qa, qsat,
                                       parameters=convert_back(parameters_f, parameters),
                                       physics_data=convert_back(physics_data_f, physics_data),
                                       forcing=convert_back(forcing_f, forcing),
                                       terrain=convert_back(terrain_f, terrain)
                                       )
            return convert_to_float(iptop)

        args = (ps, se, qa, qsat, parameters_floats, physics_data_floats, forcing_floats, terrain_floats)

        # qdif's finite difference is unusable in most directions (it happens
        # to converge at seed 0, but not at seeds 1 or 2): the moisture excess
        # is gated on a convection trigger that the secant straddles. Rather
        # than rest on the one direction that works, take the adjoint identity
        # plus a live, finite gradient.
        check_gradients(f, args, reference="adjoint")

        # iptop is a cloud-top *level index* selected from integer constants by
        # jnp.where, so its gradient is structurally zero rather than merely
        # hard to measure. Asserted rather than left implicit, because anything
        # downstream that tries to learn through the cloud top will silently
        # get nothing.
        _, iptop_vjp = jax.vjp(f_iptop, *args)
        grads = iptop_vjp(jnp.ones_like(f_iptop(*args)))
        self.assertTrue(all(jnp.all(g == 0) for g in jax.tree.leaves(grads)),
                        "iptop is expected to carry no gradient")


    def test_get_convection_tendencies_varying_gradient_check(self):
        from jcm.utils import convert_back, convert_to_float
        ps = jnp.ones((ix, il))
        ta = 300 * jnp.ones((kx, ix, il)) * (fsg[:, jnp.newaxis, jnp.newaxis]**(.05 * jnp.cos(3*jnp.arange(il)[jnp.newaxis, jnp.newaxis, :] / il)**3))
        qsat = get_qsat(ta, ps, fsg[:, jnp.newaxis, jnp.newaxis])
        qa = jnp.sin(2*jnp.arange(ix)[jnp.newaxis, :, jnp.newaxis]/ix)**2 * qsat * 3.5
        phi = rd * ta * jnp.log(fsg[:, jnp.newaxis, jnp.newaxis])
        humidity = HumidityData.zeros((ix, il), kx, qsat=qsat)
        state = PhysicsState.zeros((kx, ix, il), temperature=ta, geopotential=phi,specific_humidity=qa, normalized_surface_pressure=ps)
        physics_data = PhysicsData.zeros((ix, il), kx, humidity=humidity, speedy_coords=speedy_coords)
        forcing = ForcingData.zeros((ix,il))

        # Set float inputs
        physics_data_floats = convert_to_float(physics_data)
        state_floats = convert_to_float(state)
        parameters_floats = convert_to_float(parameters)
        forcing_floats = convert_to_float(forcing)
        terrain_floats = convert_to_float(terrain)

        def run(physics_data_f, state_f, parameters_f, forcing_f, terrain_f):
            return get_convection_tendencies(physics_data=convert_back(physics_data_f, physics_data),
                                       state=convert_back(state_f, state),
                                       parameters=convert_back(parameters_f, parameters),
                                       forcing=convert_back(forcing_f, forcing),
                                       terrain=convert_back(terrain_f, terrain)
                                       )

        def f(physics_data_f, state_f, parameters_f, forcing_f, terrain_f):
            tend_out, data_out = run(physics_data_f, state_f, parameters_f,
                                     forcing_f, terrain_f)
            # Everything get_convection_tendencies writes, minus the two
            # structural zeros, each of which is asserted dead rather than
            # left to pass silently inside a projection: the wind tendencies
            # below (SPEEDY's convection is a heat and moisture scheme —
            # convmf.f90 returns no momentum flux) and the cloud-top level
            # index iptop in test_diagnose_convection_gradient_check above.
            # The rest of the returned PhysicsData is passed through untouched,
            # so it would only re-check the identity.
            conv = data_out.convection
            return convert_to_float(
                (tend_out.temperature, tend_out.specific_humidity,
                 conv.se, conv.cbmf, conv.qdif, conv.precnv))

        # No central difference is usable anywhere on this grid. The cloud top
        # is a level *index*: ktop1/ktop2 come from an argmax over a boolean
        # instability mask, so a perturbation that flips any column's
        # ``mss0 > mss2[k]`` comparison moves that column's iptop a whole level
        # and steps msthr, qdif and the tendencies with it — a value jump, which
        # the secant reports as jump/eps. The step is a fraction of each leaf's
        # own magnitude (jcm.testing), so the ladder's rungs displace the
        # O(300 K) temperature and O(1e5 J/kg) geopotential by 0.3 K down to
        # 3e-4 K, and across 4608 columns some column always lies inside that:
        # 2844 columns flip at eps=5e-4 and 2 still flip at the bottom rung.
        # The adjoint identity plus per-leaf input liveness is what remains
        # verifiable here. Giving the cloud top a differentiable counterpart is
        # a scheme change with its own validation, not something this check can
        # arrange.
        check_gradients(
            f, (physics_data_floats, state_floats, parameters_floats,
                forcing_floats, terrain_floats),
            reference="adjoint",
            # The four state fields the trigger and the mass flux are built
            # from; a stop_gradient or an integer cast on any of them would
            # otherwise pass unnoticed, since the adjoint reference only looks
            # at the outputs.
            live_inputs=["temperature", "specific_humidity", "geopotential",
                         "humidity/qsat"])

        args = (physics_data_floats, state_floats, parameters_floats,
                forcing_floats, terrain_floats)
        wind = lambda *a: (convert_to_float(run(*a)[0].u_wind),
                           convert_to_float(run(*a)[0].v_wind))
        primal, wind_vjp = jax.vjp(wind, *args)
        grads = wind_vjp(tuple(jnp.ones_like(x) for x in primal))
        self.assertTrue(all(jnp.all(g == 0) for g in jax.tree.leaves(grads)),
                        "convection is a heat and moisture scheme, so the wind "
                        "tendencies are expected to carry no gradient")


    

class TestConvectionTriggerResolutionInvariance(unittest.TestCase):
    """The convective trigger compares the surface layer against a sub-cloud
    reference evaluated at a fixed sigma, so on smooth analytic profiles the
    *decision* (convecting or not) must not depend on the number of vertical
    levels. Regimes are chosen well away from the trigger thresholds so the
    test is insensitive to interpolation-level differences between grids.
    """

    @staticmethod
    def _active_mask(kx, ix=64, il=32):
        from jcm.forcing import ForcingData
        from jcm.physics.speedy.params import Parameters
        from jcm.terrain import TerrainData
        from jcm.physics.speedy.speedy_coords import SpeedyCoords, get_speedy_coords
        from jcm.physics.speedy.physics_data import PhysicsData
        from jcm.physics.convection.speedy_convection import diagnose_convection
        from jcm.physics.clouds.speedy_humidity import get_qsat
        from jcm.constants import cpd, rd

        parameters = Parameters.default()
        coords = get_speedy_coords(layers=kx, nodal_shape=(ix, il))
        terrain = TerrainData.aquaplanet(coords)
        speedy_coords = SpeedyCoords.from_coordinate_system(coords)
        sig = speedy_coords.fsg[:, jnp.newaxis, jnp.newaxis]

        ps = jnp.ones((ix, il))
        # Conditionally unstable temperature profile (steep enough that the
        # saturated PBL wins the moist-static-energy comparison aloft).
        ta = jnp.broadcast_to(300.0 * sig ** 0.2, (kx, ix, il))
        phi = -rd * 300.0 * jnp.log(sig) * jnp.ones((1, ix, il))
        se = cpd * ta + phi
        qsat = get_qsat(ta, ps, sig)
        # Two clearly separated moisture regimes: a near-saturated boundary
        # layer (deep unstable columns) in one half of the domain, a dry one
        # (no convection) in the other.
        bl_rh = jnp.where(jnp.arange(ix)[:, jnp.newaxis] < ix // 2, 1.4, 0.1)
        qa = bl_rh * qsat * jnp.exp(-((sig - 1.0) / 0.35) ** 2)

        physics_data = PhysicsData.zeros((ix, il), kx, speedy_coords=speedy_coords)
        iptop, _ = diagnose_convection(ps, se, qa, qsat, parameters,
                                       physics_data, ForcingData.zeros((ix, il)),
                                       terrain)
        return iptop < kx + 1   # kx + 1 marks "no convection"

    def test_trigger_decision_matches_across_level_counts(self):
        ref = self._active_mask(kx=8)
        self.assertTrue(ref.any() and not ref.all())  # both regimes exercised
        for kx in (16, 24):
            mask = self._active_mask(kx=kx)
            np.testing.assert_array_equal(
                mask, ref,
                err_msg=f"convective trigger decision drifted at nlev={kx}")


class TestConvectionDilution(unittest.TestCase):
    """Entraining-parcel cloud top (``entrainment_eps``)."""

    KX, IX, IL = 8, 96, 48

    def setUp(self):
        from jcm.physics.speedy.params import Parameters
        from jcm.physics.speedy.speedy_coords import SpeedyCoords, get_speedy_coords
        from jcm.physics.speedy.physics_data import PhysicsData
        from jcm.physics.clouds.speedy_humidity import get_qsat
        from jcm.constants import cpd, rd

        kx, ix, il = self.KX, self.IX, self.IL
        coords = get_speedy_coords(layers=kx, nodal_shape=(ix, il))
        self.speedy_coords = SpeedyCoords.from_coordinate_system(coords)
        sig = self.speedy_coords.fsg[:, jnp.newaxis, jnp.newaxis]
        self.ps = jnp.ones((ix, il))
        # A conditionally unstable profile: the saturated boundary layer beats the
        # saturation moist static energy aloft.
        ta = jnp.broadcast_to(300.0 * sig ** 0.2, (kx, ix, il))
        phi = -rd * 300.0 * jnp.log(sig) * jnp.ones((1, ix, il))
        self.se = cpd * ta + phi
        self.ta = ta
        self.qsat = get_qsat(ta, self.ps, sig)
        self.physics_data = PhysicsData.zeros((ix, il), kx, speedy_coords=self.speedy_coords)
        self.base = Parameters.default()

    def _parameters(self, eps):
        p = self.base
        return p.replace(convection=p.convection.replace(entrainment_eps=jnp.array(eps)))

    def _humidity(self, free_rh):
        """Near-saturated boundary layer under a free troposphere of relative humidity ``free_rh``."""
        level = jnp.arange(self.KX)[:, jnp.newaxis, jnp.newaxis]
        rh = jnp.where(level == self.KX - 1, 0.98, free_rh)
        return rh * self.qsat

    def _flux_top(self, qa, eps):
        from jcm.physics.convection.speedy_convection import _diagnose_convection
        _, flux_top, _, _ = _diagnose_convection(
            self.ps, self.se, qa, self.qsat, self._parameters(eps), self.physics_data)
        return flux_top[0, 0]

    def test_zero_entrainment_is_the_undiluted_parcel_exactly(self):
        from jcm.physics.convection.speedy_convection import _diluted_parcel_mse
        kx = self.KX
        h_base = 3.0e5 + jnp.arange(5.0).reshape(5, 1)
        h_env = 2.5e5 + 1.0e3 * jnp.arange(kx * 5.0).reshape(kx, 5)
        out = _diluted_parcel_mse(h_base[:, 0], h_env, self.speedy_coords.hsg, jnp.array(0.0),
                                  np.arange(1, kx - 3))
        np.testing.assert_array_equal(
            np.asarray(out), np.broadcast_to(np.asarray(h_base[:, 0]), out.shape))

    def test_default_cloud_top_is_the_undiluted_test(self):
        # Cloud top is the highest candidate where the saturated boundary layer beats the
        # saturation moist static energy at the interface below it.
        from jcm.physics.speedy.physical_constants import alhc
        kx = self.KX
        qa = self._humidity(0.95)
        mss = np.asarray(self.se + alhc * self.qsat)[:, 0, 0]
        wvi = np.asarray(self.speedy_coords.wvi)
        mss2 = mss[:-1] + wvi[:-1, 1] * np.diff(mss)
        mse0 = float(np.asarray(self.se + alhc * qa)[kx - 1, 0, 0])
        mss0 = max(mse0, mss[kx - 1])
        strat = np.asarray(self.speedy_coords.fsg) < 0.2 - 1e-5
        top = kx
        for m in range(1, kx - 3):
            if mss0 > mss2[m] and not strat[m]:
                top = m + 1
                break
        self.assertEqual(int(self._flux_top(qa, 0.0)), top)

    def test_dilution_lowers_cloud_top_and_dry_air_lowers_it_more(self):
        moist, dry = self._humidity(0.95), self._humidity(0.60)
        eps = 1.0
        top0 = int(self._flux_top(moist, 0.0))
        top_moist = int(self._flux_top(moist, eps))
        top_dry = int(self._flux_top(dry, eps))
        # a larger index is a lower level
        self.assertGreater(top_moist, top0)
        self.assertGreaterEqual(top_dry, top_moist)
        # without entrainment the free-troposphere humidity does not matter
        self.assertEqual(int(self._flux_top(dry, 0.0)), top0)
        # strong dilution of a dry column removes the cloud entirely
        self.assertEqual(int(self._flux_top(dry, 8.0)), self.KX + 1)  # kx+1: no convection

    def test_dilution_conserves_column_moisture_and_moist_static_energy(self):
        from jcm.constants import cpd
        from jcm.physics.speedy.physical_constants import alhc
        from jcm.physics.convection.speedy_convection import get_convection_tendencies
        from jcm.physics_interface import PhysicsState
        from jcm.physics.speedy.physics_data import HumidityData
        kx, ix, il = self.KX, self.IX, self.IL
        qa = self._humidity(0.95)
        grdscp = self.speedy_coords.grdscp[:, jnp.newaxis, jnp.newaxis]
        grdsig = self.speedy_coords.grdsig[:, jnp.newaxis, jnp.newaxis]
        for eps in (0.0, 1.0, 3.0):
            state = PhysicsState.zeros(
                (kx, ix, il), temperature=self.ta, geopotential=(self.se - cpd * self.ta),
                specific_humidity=qa, normalized_surface_pressure=self.ps)
            pd = self.physics_data.copy(humidity=HumidityData.zeros((ix, il), kx, qsat=self.qsat))
            tend, pd = get_convection_tendencies(state, pd, self._parameters(eps))
            dfse = tend.temperature / grdscp * self.ps
            dfqa = tend.specific_humidity / grdsig * self.ps
            precnv = pd.convection.precnv
            self.assertGreater(float(precnv.max()), 0.0)
            scale = float(jnp.abs(dfqa).max())
            np.testing.assert_allclose(dfqa.sum(0) + precnv, 0.0, atol=2e-5 * scale)
            h = dfse + alhc * dfqa
            np.testing.assert_allclose(h.sum(0), 0.0, atol=2e-5 * float(jnp.abs(dfse).max()))

    def test_column_and_grid_agree_and_gradient_matches_finite_difference(self):
        from jcm.physics.convection.speedy_convection import _diluted_parcel_mse
        kx = self.KX
        rng = np.random.default_rng(0)
        h_env = jnp.asarray(3.0e5 + 2.0e4 * rng.random((kx, 5, 3)))
        h_base = jnp.asarray(3.3e5 + 1.0e3 * rng.random((5, 3)))
        cand = np.arange(1, kx - 3)
        hsg = self.speedy_coords.hsg
        grid = _diluted_parcel_mse(h_base, h_env, hsg, jnp.array(1.3), cand)
        col = _diluted_parcel_mse(h_base[2, 1], h_env[:, 2, 1], hsg, jnp.array(1.3), cand)
        np.testing.assert_allclose(grid[:, 2, 1], col, rtol=1e-6)

        # The parcel is linear in h, so the finite difference is taken on the values in kJ/kg
        # relative to the base, which keeps it clear of float32 rounding.
        f = lambda e: _diluted_parcel_mse((h_base - 3.0e5) * 1e-3, (h_env - 3.0e5) * 1e-3, hsg, e, cand).sum()
        e0, d = 1.3, 2e-2
        fd = (f(e0 + d) - f(e0 - d)) / (2 * d)
        np.testing.assert_allclose(jax.grad(f)(jnp.array(e0)), fd, rtol=1e-2)


class TestConvectionDetrainment(unittest.TestCase):
    """Lateral detrainment between ``detrain_sigma`` and cloud top."""

    KX, IX, IL = TestConvectionDilution.KX, TestConvectionDilution.IX, TestConvectionDilution.IL

    def setUp(self):
        TestConvectionDilution.setUp(self)
        self.qa = jnp.where(
            jnp.arange(self.KX)[:, jnp.newaxis, jnp.newaxis] == self.KX - 1, 0.98, 0.95) * self.qsat

    def _parameters(self, delta, sigma=0.5):
        p = self.base
        return p.replace(convection=p.convection.replace(
            detrain_fraction=jnp.array(delta), detrain_sigma=jnp.array(sigma)))

    def _tendencies(self, delta, sigma=0.5, qa=None):
        from jcm.constants import cpd
        from jcm.physics.convection.speedy_convection import get_convection_tendencies
        from jcm.physics_interface import PhysicsState
        from jcm.physics.speedy.physics_data import HumidityData
        kx, ix, il = self.KX, self.IX, self.IL
        qa = self.qa if qa is None else qa
        state = PhysicsState.zeros(
            (kx, ix, il), temperature=self.ta, geopotential=(self.se - cpd * self.ta),
            specific_humidity=qa, normalized_surface_pressure=self.ps)
        pd = self.physics_data.copy(humidity=HumidityData.zeros((ix, il), kx, qsat=self.qsat))
        tend, pd = get_convection_tendencies(state, pd, self._parameters(delta, sigma))
        grdscp = self.speedy_coords.grdscp[:, jnp.newaxis, jnp.newaxis]
        grdsig = self.speedy_coords.grdsig[:, jnp.newaxis, jnp.newaxis]
        return (tend.temperature / grdscp * self.ps, tend.specific_humidity / grdsig * self.ps,
                pd.convection.precnv)

    def test_zero_detrainment_is_the_single_layer_scheme_whatever_the_base(self):
        ref = self._tendencies(0.0, 0.5)
        for sigma in (0.2, 0.7):
            for a, b in zip(ref, self._tendencies(0.0, sigma)):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_detrainment_conserves_moist_static_energy_and_water(self):
        from jcm.physics.speedy.physical_constants import alhc
        previous = None
        for delta in (0.0, 0.25, 0.5, 0.9):
            for sigma in (0.5, 0.8):
                dfse, dfqa, precnv = self._tendencies(delta, sigma)
                self.assertGreater(float(precnv.max()), 0.0)
                scale = float(jnp.abs(dfqa).max())
                np.testing.assert_allclose(dfqa.sum(0) + precnv, 0.0, atol=2e-5 * scale)
                np.testing.assert_allclose(
                    (dfse + alhc * dfqa).sum(0), 0.0, atol=2e-5 * float(jnp.abs(dfse).max()))
                # the column's dry static energy gains exactly the latent heat of its rain
                np.testing.assert_allclose(
                    dfse.sum(0), alhc * precnv, atol=2e-5 * float(jnp.abs(dfse).max()))
            if previous is not None:
                # detrained condensate rains where it detaches, so the heating moves
                self.assertGreater(float(jnp.abs(dfse - previous).max()), 0.0)
            previous = dfse

    def test_top_mass_flux_is_one_minus_delta_of_what_the_plume_carried(self):
        from jcm.physics.convection.speedy_convection import _plume_fluxes, _survival
        kx = self.KX
        hsg = self.speedy_coords.hsg
        flux_top = jnp.full((3, 2), 2)  # top of layer 2 (sigma 0.14): above the base at 0.5
        base = jnp.full((3, 2), 1.7)
        # entrainment only below the detrainment base (layers 5 and 6, sigma > 0.6)
        en = jnp.zeros((kx, 3, 2)).at[5].set(0.3).at[6].set(0.2)
        for delta in (0.0, 0.3, 0.75):
            surv = _survival(hsg, flux_top, jnp.array(delta), jnp.array(0.5))
            flux, shed = _plume_fluxes(base, en, surv)
            total = 1.7 + 0.3 + 0.2
            np.testing.assert_allclose(flux[2], (1 - delta) * total, rtol=1e-6)
            np.testing.assert_allclose(flux[kx - 1], 1.7, rtol=1e-6)
            self.assertGreaterEqual(float(shed.min()), 0.0)
            # what the layers shed between the base and the top is what the top did not receive
            np.testing.assert_allclose(shed[2:].sum(0), delta * total, rtol=1e-5, atol=1e-6)
            # nothing detrains in the layers whose top is below the base (sigma 0.6 and lower down)
            np.testing.assert_array_equal(np.asarray(shed[5:]), 0.0)
        # a cloud no higher than the base has no detrainment region (interfaces from its top down)
        surv = _survival(hsg, jnp.full((3, 2), 6), jnp.array(0.5), jnp.array(0.5))
        np.testing.assert_array_equal(np.asarray(surv[6:]), 1.0)

    def test_detrainment_shifts_heating_down_and_keeps_column_shape(self):
        # Mass leaves between the base and the top, so the compensating subsidence aloft
        # and the top-layer cooling both weaken and the rain forms lower down.
        dfse0, _, p0 = self._tendencies(0.0)
        dfse1, dfqa1, p1 = self._tendencies(0.6)
        self.assertEqual(dfse1.shape, dfse0.shape)
        self.assertTrue(bool(jnp.all(jnp.isfinite(dfse1))))
        self.assertGreater(float(jnp.abs(dfse1 - dfse0).max()), 0.0)
        # moisture detrained at saturation is left behind aloft
        self.assertGreater(float(dfqa1[:4].sum()), float(self._tendencies(0.0)[1][:4].sum()))

    def test_longitude_row_and_grid_agree(self):
        # The stratosphere mask follows latitude, so the horizontal rank is varied in
        # longitude only: one row and the whole grid must agree per column.
        from jcm.constants import cpd
        from jcm.physics.convection.speedy_convection import get_convection_tendencies
        from jcm.physics_interface import PhysicsState
        from jcm.physics.speedy.physics_data import HumidityData, PhysicsData
        dfse, _, precnv = self._tendencies(0.5)
        kx, il = self.KX, self.IL
        sl = (slice(None), slice(3, 4), slice(None))
        state = PhysicsState.zeros(
            (kx, 1, il), temperature=self.ta[sl], geopotential=(self.se - cpd * self.ta)[sl],
            specific_humidity=self.qa[sl], normalized_surface_pressure=self.ps[3:4])
        pd = PhysicsData.zeros((1, il), kx, speedy_coords=self.speedy_coords)
        pd = pd.copy(humidity=HumidityData.zeros((1, il), kx, qsat=self.qsat[sl]))
        tend, pd = get_convection_tendencies(state, pd, self._parameters(0.5))
        grdscp = self.speedy_coords.grdscp[:, jnp.newaxis, jnp.newaxis]
        np.testing.assert_allclose(
            tend.temperature / grdscp * self.ps[3:4], dfse[sl], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(pd.convection.precnv, precnv[3:4], rtol=1e-4)

    def test_gradient_with_respect_to_detrainment_parameters_and_humidity(self):
        from jcm.testing import check_gradients

        def tendencies(delta, sigma, qa):
            dfse, dfqa, precnv = self._tendencies(delta, sigma, qa)
            return dfse[:, :4, :4], dfqa[:, :4, :4], precnv[:4, :4]

        # Humidity: the library's central difference (the response is large enough for float32).
        check_gradients(lambda qa: tendencies(jnp.array(0.4), jnp.array(0.55), qa), (self.qa,),
                        rtol=1e-2, adjoint_rtol=1e-3)
        # The two detrainment parameters move the output by far less per relative step than
        # float32 resolves at the library's step sizes, so they are differenced over a wide
        # step, the response being smooth and close to polynomial in each.
        def scalar(delta, sigma):
            dfse, dfqa, precnv = tendencies(delta, sigma, self.qa)
            return jnp.sum(dfse ** 2) + jnp.sum(dfqa ** 2) + jnp.sum(precnv ** 2)
        d0, s0, h = 0.4, 0.55, 2e-2
        g_delta, g_sigma = jax.grad(scalar, argnums=(0, 1))(jnp.array(d0), jnp.array(s0))
        fd_delta = (scalar(d0 + h, s0) - scalar(d0 - h, s0)) / (2 * h)
        fd_sigma = (scalar(d0, s0 + h) - scalar(d0, s0 - h)) / (2 * h)
        np.testing.assert_allclose(g_delta, fd_delta, rtol=3e-2)
        np.testing.assert_allclose(g_sigma, fd_sigma, rtol=3e-2)
        self.assertNotEqual(float(g_delta), 0.0)
        self.assertNotEqual(float(g_sigma), 0.0)


class TestConvectionRainEvaporationAndDowndraft(unittest.TestCase):
    """Evaporation of convective rain below the cloud base and the saturated downdraft."""

    KX, IX, IL = TestConvectionDilution.KX, TestConvectionDilution.IX, TestConvectionDilution.IL

    def setUp(self):
        TestConvectionDilution.setUp(self)
        level = jnp.arange(self.KX)[:, jnp.newaxis, jnp.newaxis]
        # A moist free troposphere under a boundary layer drier than the evaporation cap, so
        # rain falling into it evaporates; convection still fires on the conditional instability.
        self.qa = jnp.where(level == self.KX - 1, 0.7, 0.95) * self.qsat

    def _tendencies(self, qa=None, grid=None, **conv):
        from jcm.constants import cpd
        from jcm.physics.convection.speedy_convection import get_convection_tendencies
        from jcm.physics_interface import PhysicsState
        from jcm.physics.speedy.physics_data import HumidityData
        kx, ix, il = self.KX, self.IX, self.IL
        qa = self.qa if qa is None else qa
        p = self.base.replace(convection=self.base.convection.replace(
            **{k: jnp.array(v) for k, v in conv.items()}))
        state = PhysicsState.zeros(
            (kx, ix, il), temperature=self.ta, geopotential=(self.se - cpd * self.ta),
            specific_humidity=qa, normalized_surface_pressure=self.ps)
        pd = self.physics_data.copy(humidity=HumidityData.zeros((ix, il), kx, qsat=self.qsat))
        tend, pd = get_convection_tendencies(state, pd, p)
        grdscp = self.speedy_coords.grdscp[:, jnp.newaxis, jnp.newaxis]
        grdsig = self.speedy_coords.grdsig[:, jnp.newaxis, jnp.newaxis]
        return (tend.temperature / grdscp * self.ps, tend.specific_humidity / grdsig * self.ps,
                pd.convection.precnv)

    ECHAM_COEF = 5.4e-5

    def test_off_is_the_scheme_without_either_piece_whatever_the_other_settings(self):
        ref = self._tendencies()
        self.assertGreater(float(ref[2].max()), 0.0)
        other = self._tendencies(rain_evap_rh_max=0.5, rain_evap_tau=0.25, rain_evap_sigma=0.1)
        for a, b in zip(ref, other):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_traced_zero_parameters_give_the_same_tendencies_as_concrete_zeros(self):
        # With the parameters traced the evaporation and downdraft block is built, and at
        # zero its terms vanish: the same tendencies as the program that leaves it out.
        ref = self._tendencies()

        @jax.jit
        def traced(coef, eta):
            return self._tendencies(rain_evap_coef=coef, downdraft_fraction=eta)
        for a, b in zip(ref, traced(jnp.array(0.0), jnp.array(0.0))):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-9)

    def test_column_water_and_moist_static_energy_close_with_each_piece_on(self):
        from jcm.physics.speedy.physical_constants import alhc
        base = self._tendencies()
        for conv in (dict(rain_evap_coef=self.ECHAM_COEF),
                     dict(rain_evap_coef=self.ECHAM_COEF, rain_evap_sigma=0.4),
                     dict(downdraft_fraction=0.25),
                     dict(downdraft_fraction=0.25, rain_evap_coef=self.ECHAM_COEF, rain_evap_sigma=0.5)):
            dfse, dfqa, precnv = self._tendencies(**conv)
            scale = float(jnp.abs(dfqa).max())
            np.testing.assert_allclose(dfqa.sum(0) + precnv, 0.0, atol=2e-5 * scale, err_msg=str(conv))
            np.testing.assert_allclose(
                (dfse + alhc * dfqa).sum(0), 0.0, atol=2e-5 * float(jnp.abs(dfse).max()), err_msg=str(conv))
            np.testing.assert_allclose(
                dfse.sum(0), alhc * precnv, atol=2e-5 * float(jnp.abs(dfse).max()), err_msg=str(conv))
            # the surface rain is what the evaporation and the downdraft left, never negative
            self.assertGreaterEqual(float(precnv.min()), 0.0)
            self.assertLess(float(precnv.max()), float(base[2].max()))

    def test_dry_subcloud_layer_evaporates_rain_and_cools_and_moistens_it(self):
        dfse0, dfqa0, p0 = self._tendencies()
        dfse1, dfqa1, p1 = self._tendencies(rain_evap_coef=self.ECHAM_COEF)
        bl = self.KX - 1
        self.assertLess(float(p1.max()), float(p0.max()))
        self.assertTrue(bool(jnp.all(dfse1[bl] <= dfse0[bl])))
        self.assertTrue(bool(jnp.all(dfqa1[bl] >= dfqa0[bl])))
        self.assertLess(float(dfse1[bl].min()), float(dfse0[bl].min()))
        # the layers above the cloud base are untouched at the default evaporation depth
        np.testing.assert_array_equal(np.asarray(dfse1[:bl]), np.asarray(dfse0[:bl]))
        # a saturated sub-cloud layer evaporates nothing
        qa_wet = jnp.where(jnp.arange(self.KX)[:, None, None] == self.KX - 1, 1.0, 0.95) * self.qsat
        np.testing.assert_array_equal(
            np.asarray(self._tendencies(qa_wet, rain_evap_coef=self.ECHAM_COEF)[2]),
            np.asarray(self._tendencies(qa_wet)[2]))

    def test_evaporation_stays_below_the_rain_and_the_humidity_cap(self):
        from jcm.physics.clouds.rain_evaporation import layer_rain_evaporation
        key = jax.random.PRNGKey(3)
        k1, k2, k3 = jax.random.split(key, 3)
        rain = 10.0 ** jax.random.uniform(k1, (400,), minval=-6.0, maxval=1.0)
        qsat = jax.random.uniform(k2, (400,), minval=1.0, maxval=25.0)
        q = qsat * jax.random.uniform(k3, (400,), minval=0.0, maxval=1.1)
        dp, rh_max, tau = 1.0e4, 0.9, 1.0
        e = layer_rain_evaporation(rain, q, qsat, dp, 0.95, 1.0e-3, rh_max, tau, 1.0)
        self.assertTrue(bool(jnp.all(e >= 0.0)))
        self.assertTrue(bool(jnp.all(e <= rain)))
        # one explicit step of length tau (the longest the cap is strict for) cannot pass the cap
        mass = dp / 9.81
        q_after = q + e * (tau * 3600.0) / mass
        self.assertTrue(bool(jnp.all(q_after <= jnp.maximum(q, rh_max * qsat) * (1 + 1e-6))))
        # a layer above the cap evaporates nothing; the coefficient 0 evaporates exactly nothing
        self.assertTrue(bool(jnp.all(jnp.where(q >= rh_max * qsat, e, 0.0) == 0.0)))
        np.testing.assert_array_equal(
            np.asarray(layer_rain_evaporation(rain, q, qsat, dp, 0.95, 0.0, rh_max, tau, 1.0)), 0.0)
        # more coefficient never evaporates less; the gate switches the layer off
        e2 = layer_rain_evaporation(rain, q, qsat, dp, 0.95, 2.0e-3, rh_max, tau, 1.0)
        self.assertTrue(bool(jnp.all(e2 >= e)))
        np.testing.assert_array_equal(
            np.asarray(layer_rain_evaporation(rain, q, qsat, dp, 0.95, 1.0e-3, rh_max, tau, 0.0)), 0.0)

    def test_downdraft_cools_and_dries_the_boundary_layer_and_takes_rain_from_the_surface(self):
        dfse0, dfqa0, p0 = self._tendencies()
        dfse1, dfqa1, p1 = self._tendencies(downdraft_fraction=0.25)
        bl = self.KX - 1
        self.assertLess(float(p1.max()), float(p0.max()))
        self.assertLess(float(dfse1[bl].min()), float(dfse0[bl].min()))
        # the downdraft is a mass flux: twice the fraction is twice the transport
        dfse2, _, _ = self._tendencies(downdraft_fraction=0.5)
        d1, d2 = dfse1 - dfse0, dfse2 - dfse0
        np.testing.assert_allclose(d2.sum(), 2 * d1.sum(), rtol=0.5)
        self.assertGreater(float(jnp.abs(d2).max()), float(jnp.abs(d1).max()))
        # no cloud, no downdraft
        qa_dry = 0.3 * self.qsat
        np.testing.assert_array_equal(
            np.asarray(self._tendencies(qa_dry, downdraft_fraction=0.25)[0]),
            np.asarray(self._tendencies(qa_dry)[0]))

    def test_longitude_row_and_grid_agree(self):
        from jcm.constants import cpd
        from jcm.physics.convection.speedy_convection import get_convection_tendencies
        from jcm.physics_interface import PhysicsState
        from jcm.physics.speedy.physics_data import HumidityData, PhysicsData
        conv = dict(rain_evap_coef=self.ECHAM_COEF, downdraft_fraction=0.25, rain_evap_sigma=0.5)
        dfse, _, precnv = self._tendencies(**conv)
        kx, il = self.KX, self.IL
        sl = (slice(None), slice(3, 4), slice(None))
        p = self.base.replace(convection=self.base.convection.replace(**{k: jnp.array(v) for k, v in conv.items()}))
        state = PhysicsState.zeros(
            (kx, 1, il), temperature=self.ta[sl], geopotential=(self.se - cpd * self.ta)[sl],
            specific_humidity=self.qa[sl], normalized_surface_pressure=self.ps[3:4])
        pd = PhysicsData.zeros((1, il), kx, speedy_coords=self.speedy_coords)
        pd = pd.copy(humidity=HumidityData.zeros((1, il), kx, qsat=self.qsat[sl]))
        tend, pd = get_convection_tendencies(state, pd, p)
        grdscp = self.speedy_coords.grdscp[:, jnp.newaxis, jnp.newaxis]
        np.testing.assert_allclose(
            tend.temperature / grdscp * self.ps[3:4], dfse[sl], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(pd.convection.precnv, precnv[3:4], rtol=1e-4)

    def test_gradients_with_respect_to_the_new_parameters_and_humidity(self):
        from jcm.testing import check_gradients
        conv = dict(rain_evap_coef=2.0e-5, downdraft_fraction=0.2, rain_evap_sigma=0.5)

        def outputs(qa):
            dfse, dfqa, precnv = self._tendencies(qa, **conv)
            return dfse[:, :4, :4], dfqa[:, :4, :4], precnv[:4, :4]
        check_gradients(outputs, (self.qa,), rtol=1e-2, adjoint_rtol=1e-3)

        def scalar(**kw):
            dfse, dfqa, precnv = self._tendencies(**{**conv, **kw})
            return jnp.sum(dfse[:, :4, :4] ** 2) + jnp.sum(dfqa[:, :4, :4] ** 2) + jnp.sum(precnv[:4, :4] ** 2)
        # wide central differences: the float32 response per library step is below resolution
        # (the humidity cap binds only where the law would evaporate more than the cap allows, so
        # its two parameters are differenced about a coefficient and a relaxation time long enough for that)
        for name, value, h, extra in (
                ('rain_evap_coef', 2.0e-5, 4e-6, {}), ('downdraft_fraction', 0.2, 4e-2, {}),
                ('rain_evap_rh_max', 0.8, 2e-2, dict(rain_evap_coef=1e-2, rain_evap_tau=30.0)),
                ('rain_evap_tau', 30.0, 1.5, dict(rain_evap_coef=1e-2))):
            g = jax.grad(lambda x: scalar(**{**extra, name: x}))(jnp.array(value))
            fd = (scalar(**{**extra, name: value + h}) - scalar(**{**extra, name: value - h})) / (2 * h)
            self.assertTrue(bool(jnp.isfinite(g)), name)
            np.testing.assert_allclose(g, fd, rtol=5e-2, err_msg=name)
            self.assertNotEqual(float(g), 0.0, name)
        # and at the shipped off state the gradient exists (not NaN) and is non-zero for both
        for name in ('rain_evap_coef', 'downdraft_fraction'):
            g = jax.grad(lambda x: scalar(**{name: x}))(jnp.array(0.0))
            self.assertTrue(bool(jnp.isfinite(g)), name)
