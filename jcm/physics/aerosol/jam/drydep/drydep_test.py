"""Phase 3 tests: dry-deposition resistances, velocity, and the term."""

import dataclasses
import math
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.aerosol.jam.drydep.drydep_term import (
    DryDepParameters,
    SlinnDryDeposition,
)
from jcm.physics.aerosol.jam.drydep.resistances import (
    aerodynamic_resistance,
    deposition_velocity,
)


class ResistanceTest(unittest.TestCase):
    def test_aerodynamic_resistance_decreases_with_ustar(self):
        ra_calm = aerodynamic_resistance(jnp.asarray(0.05))
        ra_windy = aerodynamic_resistance(jnp.asarray(1.0))
        self.assertGreater(float(ra_calm), float(ra_windy))

    MONO = dict(geom_std_dev=1.0, moment=0)

    def test_deposition_velocity_positive_finite(self):
        v = deposition_velocity(
            r_wet=jnp.asarray(0.1e-6), v_grav=jnp.asarray(1e-5),
            u_star=jnp.asarray(0.3), temperature=jnp.asarray(285.0),
            pressure=jnp.asarray(1.0e5), air_density=jnp.asarray(1.2),
            **self.MONO,
        )
        self.assertGreater(float(v), 0.0)
        self.assertTrue(np.isfinite(float(v)))

    def test_vdep_has_brownian_minimum_for_small_particles(self):
        # Very small particles deposit faster (Brownian) than ~0.3 µm
        # accumulation-mode particles (the classic deposition minimum).
        kw = dict(v_grav=jnp.asarray(1e-7), u_star=jnp.asarray(0.4),
                  temperature=jnp.asarray(285.0), pressure=jnp.asarray(1.0e5),
                  air_density=jnp.asarray(1.2), **self.MONO)
        v_tiny = deposition_velocity(r_wet=jnp.asarray(2e-9), **kw)
        v_accum = deposition_velocity(r_wet=jnp.asarray(0.3e-6), **kw)
        self.assertGreater(float(v_tiny), float(v_accum))

    def test_mass_and_number_deposit_at_different_velocities(self):
        """The moment scaling must reach the radius, not just v_grav.

        The Schmidt number that sets Brownian removal is built from the
        radius directly, and Brownian dominates for a submicron mode. If only
        the Stokes/impaction term carried the moment, the two velocities
        would come out all but identical here and mass would deposit at the
        number moment's rate.
        """
        kw = dict(r_wet=jnp.asarray(0.055e-6), u_star=jnp.asarray(0.4),
                  temperature=jnp.asarray(285.0), pressure=jnp.asarray(1.0e5),
                  air_density=jnp.asarray(1.2), geom_std_dev=1.8)
        # v_grav deliberately equal for both, isolating the radius pathway.
        v_num = deposition_velocity(v_grav=jnp.asarray(1e-7), moment=0, **kw)
        v_mass = deposition_velocity(v_grav=jnp.asarray(1e-7), moment=3, **kw)
        self.assertLess(float(v_mass), 0.5 * float(v_num))


class DryDepTermTest(unittest.TestCase):
    def _setup(self, nlev=4, ncols=2):
        from jcm.physics.aerosol.jam import MAM4_SPEC, mass_name, number_name
        from jcm.physics.aerosol.jam.jam_state import JamAerosolState
        from jcm.physics_interface import PhysicsState

        n_modes = MAM4_SPEC.n_modes()
        shape = (n_modes, nlev, ncols)
        aer = JamAerosolState(
            r_dry=jnp.full(shape, 0.1e-6),
            r_wet=jnp.full(shape, 0.15e-6),
            rho=jnp.full(shape, 1800.0),
            kappa=jnp.full(shape, 0.5),
            mass=jnp.full(shape, 1e-9),
            number=jnp.full(shape, 1.0e8),
        )
        from jcm.physics.aerosol.jam.cloud_borne_store import CARRY_KEY

        tracers = {}
        carry = {}
        for mode in MAM4_SPEC.modes:
            tracers[number_name(mode.short)] = jnp.full((nlev, ncols), 1.0e8)
            carry[number_name(mode.short, cloud_borne=True)] = jnp.full(
                (nlev, ncols), 1.0e8
            )
            for sp in mode.species:
                tracers[mass_name(sp, mode.short)] = jnp.full(
                    (nlev, ncols), 1e-9
                )
                carry[mass_name(sp, mode.short, cloud_borne=True)] = (
                    jnp.full((nlev, ncols), 1e-9)
                )
        state = PhysicsState.zeros((nlev, ncols)).copy(
            temperature=jnp.full((nlev, ncols), 285.0),
            tracers=tracers,
        )
        diagnostics = {
            CARRY_KEY: carry,
            "_jam_state": aer,
            "air_density": jnp.full((nlev, ncols), 1.2),
            "layer_thickness": jnp.full((nlev, ncols), 100.0),
            "pressure_full": jnp.full((nlev, ncols), 1.0e5),
        }
        return state, diagnostics, MAM4_SPEC, mass_name

    def test_only_bottom_layer_deposits(self):
        state, diagnostics, spec, mass_name = self._setup()
        term = SlinnDryDeposition()
        tend, _ = term(state, diagnostics, None, None)
        key = mass_name(spec.modes[0].species[0], spec.modes[0].short)
        dq = tend.tracers[key]
        # Loss only at the surface layer; aloft is zero.
        self.assertLess(float(dq[-1, 0]), 0.0)
        self.assertTrue(bool(jnp.all(dq[:-1] == 0.0)))

    def test_cloud_borne_deposits_only_with_explicit_phase(self):
        # With the default (explicit cloud-borne) population the carry
        # fields deposit at the surface too (#602); with the implicit
        # population the carry is untouched and no cloud-borne tendencies
        # are emitted at all.
        import dataclasses
        from jcm.physics.aerosol.jam import MAM4_SPEC
        from jcm.physics.aerosol.jam.cloud_borne_store import CARRY_KEY

        state, diagnostics, spec, mass_name = self._setup()
        _, out = SlinnDryDeposition()(state, diagnostics, None, None)
        cb_key = mass_name(
            spec.modes[0].species[0], spec.modes[0].short, cloud_borne=True,
        )
        delta = (
            np.asarray(out[CARRY_KEY][cb_key])
            - np.asarray(diagnostics[CARRY_KEY][cb_key])
        )
        self.assertLess(float(delta[-1, 0]), 0.0)
        self.assertTrue(bool(jnp.all(delta[:-1] == 0.0)))

        implicit = SlinnDryDeposition(
            spec=dataclasses.replace(MAM4_SPEC, cloud_borne=False)
        )
        tend, out = implicit(state, diagnostics, None, None)
        self.assertFalse(
            any(nm.startswith(("mc_", "nc_")) for nm in tend.tracers)
        )
        np.testing.assert_array_equal(
            np.asarray(out[CARRY_KEY][cb_key]),
            np.asarray(diagnostics[CARRY_KEY][cb_key]),
        )

    def test_flux_keys_are_the_column_integral_of_the_removal(self):
        """``dry_*`` / ``turb_dry_du`` equal the column integral of what the
        term removes (tendency plus the cloud-borne carry change), and the
        removal acts on the working value left by the running tendency.
        """
        from jcm.physics.aerosol.jam.cloud_borne_store import CARRY_KEY, mirror_names
        from jcm.physics.aerosol.jam.emissions.flux_diagnostic import (
            accumulate_deposition_fluxes)

        state, diagnostics, spec, mass_name = self._setup()
        dt = 1800.0
        run = {nm: jnp.full_like(v, -2.0e-13) for nm, v in state.tracers.items()}
        diagnostics = {**diagnostics, "_dt_seconds": dt,
                       "_tendency_run": {"tracers": run}}
        tend, out = SlinnDryDeposition(split_fluxes=True)(
            state, diagnostics, None, None)
        removal = dict(tend.tracers)
        for nm in mirror_names(spec):
            removal[nm] = (out[CARRY_KEY][nm] - diagnostics[CARRY_KEY][nm]) / dt
        want = accumulate_deposition_fluxes(
            {}, removal, diagnostics["air_density"], diagnostics["layer_thickness"],
            kind="dry")
        want_turb = accumulate_deposition_fluxes(
            {}, removal, diagnostics["air_density"], diagnostics["layer_thickness"],
            kind="turb_dry")
        for key, val in {**want, **want_turb}.items():
            np.testing.assert_allclose(
                np.asarray(out[key]), np.asarray(val), rtol=2e-5, atol=1e-30,
                err_msg=key)
        # The working value is the step-start value plus dt * the running tendency.
        key = mass_name(spec.modes[0].species[0], spec.modes[0].short)
        base = diagnostics["_dt_seconds"] * run[key][-1] + state.tracers[key][-1]
        no_run = {k: v for k, v in diagnostics.items() if k != "_tendency_run"}
        tend0, _ = SlinnDryDeposition()(state, no_run, None, None)
        np.testing.assert_allclose(
            np.asarray(tend.tracers[key][-1] / tend0.tracers[key][-1]),
            np.asarray(base / state.tracers[key][-1]), rtol=1e-5)

    def test_uses_vertical_diffusion_ustar_when_present(self):
        from jcm.physics.vertical_diffusion.tte_tke.vertical_diffusion_types import (
            VerticalDiffusionData,
        )

        state, diagnostics, spec, mass_name = self._setup()
        nlev, ncols = state.temperature.shape
        vd = VerticalDiffusionData.zeros((ncols,), nlev).copy(
            surface_friction_velocity=jnp.full((ncols,), 0.8),
        )
        diagnostics["vertical_diffusion"] = vd
        term = SlinnDryDeposition()
        tend, _ = term(state, diagnostics, None, None)
        key = mass_name(spec.modes[0].species[0], spec.modes[0].short)
        self.assertTrue(np.all(np.isfinite(np.asarray(tend.tracers[key]))))

    def test_grad_finite(self):
        state, diagnostics, spec, mass_name = self._setup()

        def loss(z0):
            term = SlinnDryDeposition(
                params=DryDepParameters(
                    z_ref=jnp.asarray(10.0), z0=z0,
                    u_star_default=jnp.asarray(0.3),
                )
            )
            tend, _ = term(state, diagnostics, None, None)
            return sum(jnp.sum(v ** 2) for v in tend.tracers.values())

        g = jax.grad(loss)(jnp.asarray(1.0e-4))
        self.assertTrue(np.isfinite(float(g)))

class DryDepAccScaleTest(unittest.TestCase):
    """``acc_scale`` on both populations."""

    @staticmethod
    def _run(spec, acc_scale=None, term_cls=SlinnDryDeposition):
        from jcm.physics.aerosol.jam import mass_name, number_name
        from jcm.physics.aerosol.jam.jam_state import JamAerosolState
        from jcm.physics_interface import PhysicsState

        nlev, ncols = 4, 2
        shape = (spec.n_modes(), nlev, ncols)
        aer = JamAerosolState(
            r_dry=jnp.full(shape, 0.1e-6), r_wet=jnp.full(shape, 0.15e-6),
            rho=jnp.full(shape, 1800.0), kappa=jnp.full(shape, 0.5),
            mass=jnp.full(shape, 1e-9), number=jnp.full(shape, 1.0e8))
        tracers = {}
        for mode in spec.modes:
            tracers[number_name(mode.short)] = jnp.full((nlev, ncols), 1.0e8)
            for sp in mode.species:
                tracers[mass_name(sp, mode.short)] = jnp.full((nlev, ncols), 1e-9)
        state = PhysicsState.zeros((nlev, ncols)).copy(
            temperature=jnp.full((nlev, ncols), 285.0), tracers=tracers)
        diagnostics = {
            "_jam_state": aer, "air_density": jnp.full((nlev, ncols), 1.2),
            "layer_thickness": jnp.full((nlev, ncols), 100.0),
            "pressure_full": jnp.full((nlev, ncols), 1.0e5)}
        params = DryDepParameters.default()
        if acc_scale is not None:
            params = dataclasses.replace(params, acc_scale=jnp.asarray(acc_scale))
        tend, out = term_cls(params=params, spec=spec)(state, diagnostics, None, None)
        return tend.tracers, out

    def test_default_is_one_and_changes_nothing(self):
        from jcm.physics.aerosol.jam.microphysics.m7_data import M7_SPEC
        self.assertEqual(float(DryDepParameters.default().acc_scale), 1.0)
        a, _ = self._run(M7_SPEC)
        b, _ = self._run(M7_SPEC, 1.0)
        for k in a:
            np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))

    def test_scales_only_the_accumulation_modes(self):
        from jcm.physics.aerosol.jam import mass_name, number_name
        from jcm.physics.aerosol.jam.microphysics.m7_data import M7_SPEC

        base, _ = self._run(M7_SPEC)
        scaled, _ = self._run(M7_SPEC, 0.1)
        acc = [m for m in M7_SPEC.modes if m.name.startswith("accum")]
        self.assertEqual({m.short for m in acc}, {"as", "ai"})
        for mode in M7_SPEC.modes:
            names = [number_name(mode.short)] + [
                mass_name(sp, mode.short) for sp in mode.species]
            for nm in names:
                if mode in acc:
                    # Removed fraction 1 - exp(-s*v*dt/dz): s multiplies the
                    # rate, so the base case's rate times s gives the scaled
                    # tendency.
                    q = 1.0e8 if nm == number_name(mode.short) else 1.0e-9
                    frac_base = -float(base[nm][-1, 0]) * 1800.0 / q
                    rate = -math.log1p(-frac_base) / 1800.0
                    want = (1.0 - math.exp(-0.1 * rate * 1800.0)) * q / 1800.0
                    np.testing.assert_allclose(
                        -float(scaled[nm][-1, 0]), want, rtol=1e-4)
                    self.assertTrue(bool(jnp.all(scaled[nm][-1] > base[nm][-1])))
                else:
                    np.testing.assert_array_equal(
                        np.asarray(scaled[nm]), np.asarray(base[nm]))

    def test_exact_scale_in_the_rate(self):
        # tendency = -q (1 - exp(-s v dt/dz)) / dt: s multiplies the rate, so
        # the exponent of the base case times s reproduces the scaled case.
        from jcm.physics.aerosol.jam import mass_name
        from jcm.physics.aerosol.jam.microphysics.m7_data import M7_SPEC

        base, _ = self._run(M7_SPEC)
        up, _ = self._run(M7_SPEC, 10.0)
        nm = mass_name("so4", "as")
        q, dt = 1e-9, 1800.0   # the test harness's tracer and default step
        frac_base = -float(base[nm][-1, 0]) * dt / q
        rate = -math.log1p(-frac_base) / dt
        want = (1.0 - math.exp(-10.0 * rate * dt)) * q / dt
        np.testing.assert_allclose(-float(up[nm][-1, 0]), want, rtol=1e-5)

    def test_mam4_accum_mode_is_scaled(self):
        from jcm.physics.aerosol.jam import MAM4_SPEC, mass_name
        base, _ = self._run(MAM4_SPEC)
        scaled, _ = self._run(MAM4_SPEC, 2.0)
        acc = mass_name("so4", "acc")
        ait = mass_name("so4", "ait")
        self.assertTrue(bool(jnp.all(scaled[acc][-1] < base[acc][-1])))   # more negative
        np.testing.assert_array_equal(np.asarray(scaled[ait]), np.asarray(base[ait]))

    def test_cam_term_scaled_too(self):
        from jcm.physics.aerosol.jam.drydep.drydep_term import CAMDryDeposition
        from jcm.physics.aerosol.jam.microphysics.m7_data import M7_SPEC
        from jcm.physics.aerosol.jam import mass_name
        base, _ = self._run(M7_SPEC, term_cls=CAMDryDeposition)
        scaled, _ = self._run(M7_SPEC, 0.1, term_cls=CAMDryDeposition)
        nm = mass_name("so4", "as")
        # Removed fraction 1 - exp(-s*v*dt/dz): s multiplies the rate.
        q, dt = 1e-9, 1800.0
        frac_base = -float(base[nm][-1, 0]) * dt / q
        rate = -math.log1p(-frac_base) / dt
        want = (1.0 - math.exp(-0.1 * rate * dt)) * q / dt
        np.testing.assert_allclose(-float(scaled[nm][-1, 0]), want, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
