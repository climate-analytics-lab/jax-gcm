"""Tests for jcm/physics/forcing/speedy_forcing.py — specifically the
CO2 absorptivity mapping introduced in #285. The legacy SPEEDY behavior
was `ablco2 = ablco2_ref * exp(0.005 * (model_year + tyear - co2_year_ref))`
under `ForcingParameters.increase_co2=True`. After the refactor `ablco2` is
a function of `forcing.co2_vmr`; these tests pin the new linear-in-ratio
mapping and verify it stays in the same ballpark as the legacy formula
across the historical CO2 trajectory.
"""

import unittest

import jax.numpy as jnp
import numpy as np

from jcm.physics.forcing.speedy_forcing import (
    ablco2_from_co2_vmr,
    CO2_VMR_REF_PPMV,
)
from jcm.physics.speedy.physics_data import ablco2_ref


# Legacy SPEEDY formula reproduced verbatim for regression comparison.
DEL_CO2_LEGACY = 0.005   # absorptivity growth rate per year
LEGACY_REF_YEAR = 1950   # ForcingParameters.co2_year_ref default


def _legacy_ablco2(year: float) -> float:
    """Evaluate the pre-#285 absorptivity formula at a given calendar year."""
    return float(ablco2_ref * jnp.exp(DEL_CO2_LEGACY * (year - LEGACY_REF_YEAR)))


def _co2_legacy_equivalent(year: float) -> float:
    """Return the CO2 ppmv that, under the new linear mapping, reproduces
    SPEEDY's legacy ``ablco2_ref * exp(0.005 * (year - 1950))`` exactly.

    This is the trajectory a user upgrading from `increase_co2=True` should
    feed into `forcing.co2_vmr` to match their previous runs bit-for-bit.
    """
    return float(CO2_VMR_REF_PPMV * jnp.exp(DEL_CO2_LEGACY * (year - LEGACY_REF_YEAR)))


class TestAblco2FromCO2VMR(unittest.TestCase):

    def test_reference_co2_reproduces_baseline(self):
        """At the reference concentration we should recover ablco2_ref exactly,
        matching SPEEDY's pre-`increase_co2` (legacy default-off) behavior.
        """
        ablco2 = ablco2_from_co2_vmr(jnp.asarray(CO2_VMR_REF_PPMV))
        self.assertAlmostEqual(float(ablco2), ablco2_ref, places=8)

    def test_reference_absorptivity_is_a_tunable(self):
        """The absorptivity at the reference CO2 is ``ModRadConParameters.ablco2_ref``:
        its default is SPEEDY's value, and ``set_forcing`` scales whatever the
        parameters carry.
        """
        import dataclasses

        from jcm.forcing import ForcingData
        from jcm.physics.forcing.speedy_forcing import set_forcing
        from jcm.physics.speedy.params import Parameters
        from jcm.physics.speedy.physics_data import PhysicsData
        from jcm.physics.speedy.speedy_coords import SpeedyCoords, get_speedy_coords
        from jcm.physics_interface import PhysicsState
        from jcm.terrain import TerrainData

        parameters = Parameters.default()
        self.assertAlmostEqual(float(parameters.mod_radcon.ablco2_ref), ablco2_ref, places=8)

        kx, ix, il = 8, 96, 48
        coords = get_speedy_coords(layers=kx, nodal_shape=(ix, il))
        data = PhysicsData.zeros((ix, il), kx, speedy_coords=SpeedyCoords.from_coordinate_system(coords))
        state = PhysicsState.ones((kx, ix, il))
        forcing = ForcingData.ones((ix, il)).copy(co2_vmr=jnp.asarray(2.0 * CO2_VMR_REF_PPMV))
        terrain = TerrainData.aquaplanet(coords)
        tuned = dataclasses.replace(parameters, mod_radcon=dataclasses.replace(
            parameters.mod_radcon, ablco2_ref=jnp.asarray(4.0)))
        _, out = set_forcing(state, data, tuned, forcing, terrain)
        self.assertAlmostEqual(float(out.mod_radcon.ablco2), 8.0, places=5)
        _, out = set_forcing(state, data, parameters, forcing, terrain)
        self.assertAlmostEqual(float(out.mod_radcon.ablco2), 2.0 * ablco2_ref, places=5)

    def test_glacier_albedo_offset(self):
        """Land ice is ``albsn + albgl_offset`` bright on the glacier tile only: the default offset
        0 leaves the land albedo unchanged bit for bit, a positive one raises it in proportion to
        the glacier fraction and nowhere else, and a forcing without a glacier map is untouched.
        """
        import dataclasses

        from jcm.forcing import ForcingData
        from jcm.physics.forcing.speedy_forcing import set_forcing
        from jcm.physics.speedy.params import Parameters
        from jcm.physics.speedy.physics_data import PhysicsData
        from jcm.physics.speedy.speedy_coords import SpeedyCoords, get_speedy_coords
        from jcm.physics_interface import PhysicsState
        from jcm.terrain import TerrainData

        kx, ix, il = 8, 96, 48
        coords = get_speedy_coords(layers=kx, nodal_shape=(ix, il))
        data = PhysicsData.zeros((ix, il), kx, speedy_coords=SpeedyCoords.from_coordinate_system(coords))
        state = PhysicsState.ones((kx, ix, il))
        terrain = TerrainData.aquaplanet(coords).copy(fmask=jnp.ones((ix, il)))
        glac = jnp.zeros((ix, il)).at[:, :4].set(1.0).at[:, 4:8].set(0.5)
        base = ForcingData.ones((ix, il)).copy(
            alb0=0.2 * jnp.ones((ix, il)), snowc_am=0.3 * jnp.ones((ix, il)))
        with_map = base.copy(glacier_fraction=glac)
        parameters = Parameters.default()

        def alb_l(forcing, offset):
            mod = dataclasses.replace(parameters.mod_radcon, albgl_offset=jnp.asarray(offset))
            tuned = dataclasses.replace(parameters, mod_radcon=mod)
            return set_forcing(state, data, tuned, forcing, terrain)[1].mod_radcon.alb_l

        ref = alb_l(with_map, 0.0)
        # offset 0: SPEEDY's one snow albedo, exactly the pre-existing land albedo
        snowc = glac + (1.0 - glac) * 0.3
        np.testing.assert_array_equal(ref, 0.2 + snowc * (parameters.mod_radcon.albsn - 0.2))
        np.testing.assert_array_equal(alb_l(base, 0.2), alb_l(base, 0.0))
        bright = alb_l(with_map, 0.2)
        np.testing.assert_allclose(bright - ref, 0.2 * glac, atol=1e-6)
        self.assertTrue(bool(jnp.all(bright[:, 8:] == ref[:, 8:])))

    def test_linear_in_co2(self):
        """`ablco2` should scale linearly with `co2_vmr`."""
        a1 = float(ablco2_from_co2_vmr(jnp.asarray(360.0)))
        a2 = float(ablco2_from_co2_vmr(jnp.asarray(720.0)))
        self.assertAlmostEqual(a2 / a1, 2.0, places=6)

    def test_reproduces_legacy_with_matched_co2_trajectory(self):
        """Backward-compat anchor: feeding the new system the CO2 trajectory
        produced by the legacy growth rate (`360 * exp(0.005 * dyears)`)
        recovers the legacy `ablco2` formula exactly. Users upgrading from
        `increase_co2=True` should use `_co2_legacy_equivalent` to reproduce
        old runs.
        """
        for year in (1950, 1990, 2020, 2050, 2100):
            new = float(ablco2_from_co2_vmr(jnp.asarray(_co2_legacy_equivalent(year))))
            legacy = _legacy_ablco2(year)
            self.assertAlmostEqual(
                new, legacy, places=4,
                msg=(f"ablco2 at year {year}: new={new:.6f} legacy={legacy:.6f}. "
                     "Linear-in-ratio mapping should reproduce the legacy formula "
                     "exactly when fed the legacy growth-equivalent CO2 trajectory. "
                     "If this drifts, the conversion in speedy_forcing.py changed "
                     "and the test needs to update with it."),
            )


if __name__ == "__main__":
    unittest.main()


class DiffusionCorrectionTest(unittest.TestCase):
    """SPEEDY's orographic corrections to the diffusion of T and q.

    The reference is a float64 transcription of ``forcing.f90::set_forcing``
    (sections 3-4), ``setgam`` and ``horizontal_diffusion.f90::
    initialize_horizontal_diffusion`` (section 5.2), loops and all, written
    independently of the JAX port.
    """

    FSG = (0.025, 0.095, 0.20, 0.34, 0.51, 0.685, 0.835, 0.95)

    @staticmethod
    def _fortran(tsfc, phis0, fsg):
        import numpy as np

        import jcm.constants as c

        gamma, hscale, hshum, refrh1 = 6.0, 7.5, 2.5, 0.7
        grav, rgas = c.grav, c.rd

        def qsat(ta, ps):
            e0, c1, c2, t0, t1, t2 = 6.108e-3, 17.269, 21.875, 273.16, 35.86, 7.66
            es = np.where(ta >= t0, e0 * np.exp(c1 * (ta - t0) / (ta - t1)),
                          e0 * np.exp(c2 * (ta - t0) / (ta - t2)))
            return 622.0 * es / (ps - 0.378 * es)

        gamlat = gamma / (1000.0 * grav)
        corh = gamlat * phis0
        pexp = 1.0 / (rgas * gamlat)
        tref = tsfc + corh
        psfc = (tsfc / tref) ** pexp
        qref = qsat(tref, 1.0)
        qsfc = qsat(tsfc, psfc)
        qcorh = refrh1 * (qref - qsfc) * 1e-3
        rgam = rgas * gamma / (1000.0 * grav)
        qexp = hscale / hshum
        kx = len(fsg)
        tcorv, qcorv = np.zeros(kx), np.zeros(kx)
        for k in range(1, kx):          # Fortran k = 2..kx
            tcorv[k] = fsg[k] ** rgam
            if k > 1:                   # Fortran k > 2
                qcorv[k] = fsg[k] ** qexp
        return (tcorv[:, None, None] * corh[None], qcorv[:, None, None] * qcorh[None])

    def _inputs(self):
        import numpy as np

        rng = np.random.default_rng(0)
        tsfc = 240.0 + 60.0 * rng.random((6, 4))       # both qsat branches
        orog = 5000.0 * rng.random((6, 4))
        orog[0, 0] = 0.0                                # a sea-level cell
        import jcm.constants as c

        return tsfc, c.grav * orog, np.asarray(self.FSG)

    def test_matches_the_fortran(self):
        import numpy as np

        import jax

        from jcm.physics.forcing.speedy_forcing import diffusion_correction

        tsfc, phis0, fsg = self._inputs()
        t_ref, q_ref = self._fortran(tsfc, phis0, fsg)
        with jax.enable_x64(True):
            out = diffusion_correction(jnp.asarray(tsfc), jnp.asarray(phis0),
                                       jnp.asarray(fsg))
            np.testing.assert_allclose(np.asarray(out["temperature"]), t_ref,
                                       rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(np.asarray(out["specific_humidity"]),
                                       q_ref, rtol=1e-10, atol=1e-15)
        # Sea level: no correction at all; top levels: none, as in SPEEDY.
        self.assertTrue(np.all(np.asarray(out["temperature"])[:, 0, 0] == 0.0))
        self.assertTrue(np.all(np.asarray(out["specific_humidity"])[:, 0, 0] == 0.0))
        self.assertTrue(np.all(np.asarray(out["temperature"])[0] == 0.0))
        self.assertTrue(np.all(np.asarray(out["specific_humidity"])[:2] == 0.0))
        # Over high ground the corrections are those of a mountain: warmer
        # and moister than the sigma level, by ~6 K/km at the surface.
        k, i, j = 7, *np.unravel_index(np.argmax(phis0), phis0.shape)
        height = phis0[i, j] / 9.81
        self.assertGreater(float(out["temperature"][k, i, j]), 0.9 * 6e-3 * height)
        self.assertGreater(float(out["specific_humidity"][k, i, j]), 0.0)

    def test_broadcasts(self):
        """A single column, a column block and a grid agree per column."""
        import numpy as np

        from jcm.physics.forcing.speedy_forcing import diffusion_correction

        tsfc, phis0, fsg = (jnp.asarray(x, jnp.float32) for x in self._inputs())
        grid = diffusion_correction(tsfc, phis0, fsg)
        block = diffusion_correction(tsfc.reshape(-1), phis0.reshape(-1), fsg)
        column = diffusion_correction(tsfc[3, 2], phis0[3, 2], fsg)
        for name in ("temperature", "specific_humidity"):
            np.testing.assert_allclose(
                np.asarray(block[name]),
                np.asarray(grid[name]).reshape(len(self.FSG), -1), rtol=1e-6)
            np.testing.assert_allclose(np.asarray(column[name]),
                                       np.asarray(grid[name])[:, 3, 2], rtol=1e-6)

    def test_gradients(self):
        from jcm.physics.forcing.speedy_forcing import diffusion_correction
        from jcm.testing import check_gradients

        tsfc, phis0, fsg = self._inputs()
        phis0 = phis0 + 2000.0       # keep off the sea-level corner
        # SPEEDY's qsat switches from ice to water at 273.16 K, a kink in the
        # surface and the sea-level-reduced temperature alike: keep both
        # above it, so there is a derivative to compare against.
        tsfc = 285.0 + 0.25 * (tsfc - 240.0)
        check_gradients(
            lambda t, z: diffusion_correction(t, z, jnp.asarray(fsg, jnp.float32)),
            (jnp.asarray(tsfc, jnp.float32), jnp.asarray(phis0, jnp.float32)),
            rtol=1e-2)
