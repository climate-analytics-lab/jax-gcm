"""Tests for the updraft: its saturation adjustment and its cloud top.

The updraft's saturation adjustment is ECHAM's ``cuadjtq`` with ``kcall = 1``
(``mo_cuadjust.f90``; compared against the compiled routine in
``cuadjtq_test.py``): two damped Newton steps, the first condensation-only.
"""

import unittest
import jax
import jax.numpy as jnp
import numpy as np

import jcm.constants as c
from jcm.physics.convection.tiedtke_nordeng.cuadjtq import cuadjtq
from jcm.physics.convection.tiedtke_nordeng.updraft import saturation_adjustment
from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import saturation_mixing_ratio


class TestSaturationAdjustmentNewton(unittest.TestCase):
    """cuadjtq-style Newton-Raphson saturation adjustment."""

    def _run(self, T, q, p):
        """Return (T_adj, vapor, liquid) from saturation_adjustment."""
        return saturation_adjustment(
            jnp.asarray(T, dtype=jnp.float32),
            jnp.asarray(q, dtype=jnp.float32),
            jnp.asarray(p, dtype=jnp.float32),
        )

    def test_unsaturated_passes_through(self):
        """If q < qs(T), output should equal input (no condensation)."""
        T, p = 288.0, 101325.0
        q = 0.001  # ~1 g/kg, well below qsat ≈ 10 g/kg at 288K
        T_adj, vapor, liquid = self._run(T, q, p)
        self.assertAlmostEqual(float(T_adj), T, places=3)
        self.assertAlmostEqual(float(vapor), q, places=6)
        self.assertAlmostEqual(float(liquid), 0.0, places=6)

    def test_saturation_enforced(self):
        """After adjustment, vapor mixing ratio should equal qsat(T_adj)
        to within tight tolerance (the essence of proper `cuadjtq`).
        """
        T, p = 288.0, 101325.0
        qsat_initial = float(saturation_mixing_ratio(
            jnp.asarray(p), jnp.asarray(T)
        ))
        total_q = 1.5 * qsat_initial  # 50% supersaturated
        T_adj, vapor, liquid = self._run(T, total_q, p)
        qsat_final = float(saturation_mixing_ratio(
            jnp.asarray(p), T_adj
        ))
        rel_error = abs(float(vapor) - qsat_final) / qsat_final
        self.assertLess(
            rel_error, 0.005,
            f"After adjustment, vapor={float(vapor):.6f} should equal "
            f"qsat(T_adj)={qsat_final:.6f} within 0.5%; "
            f"relative error = {rel_error:.3%}"
        )

    def test_mass_conservation(self):
        """Total water (vapor + liquid) must equal input total water."""
        T, p = 280.0, 80000.0
        total_q = 0.02  # 20 g/kg — strong supersaturation
        T_adj, vapor, liquid = self._run(T, total_q, p)
        total_out = float(vapor) + float(liquid)
        self.assertAlmostEqual(total_out, total_q, places=5)

    def test_latent_heating(self):
        """Condensation must warm the parcel; the latent heat released
        should match the energy budget cp*dT = L*d_condensed.
        """
        from jcm.constants import cpd, alhc
        T, p = 290.0, 90000.0
        qsat_T = float(saturation_mixing_ratio(
            jnp.asarray(p), jnp.asarray(T)
        ))
        total_q = 2.0 * qsat_T  # Heavily supersaturated
        T_adj, vapor, liquid = self._run(T, total_q, p)
        dT = float(T_adj) - T
        expected_dT = alhc * float(liquid) / cpd
        # Allow 2% tolerance for the Newton iteration's residual
        self.assertAlmostEqual(dT / expected_dT, 1.0, delta=0.02)
        self.assertGreater(dT, 0.0, "Condensation must warm the parcel")

    def test_strong_supersaturation_takes_echam_two_steps(self):
        """At 5x saturation ECHAM's two Newton steps leave a large residual.

        ``qs`` is convex in T, so the first step over-condenses and the one
        unclipped refinement re-evaporates only part of the excess: the
        parcel ends subsaturated, closer to saturation than after the first
        step. ECHAM takes no further step, and neither does jcm.
        """
        T, p = 300.0, 95000.0
        qsat_T = float(saturation_mixing_ratio(
            jnp.asarray(p), jnp.asarray(T)
        ))
        total_q = 5.0 * qsat_T  # unphysical, to expose the step count
        T_adj, vapor, liquid = self._run(T, total_q, p)
        T_1, vapor_1, _ = cuadjtq(jnp.asarray(T, jnp.float32),
                                  jnp.asarray(total_q, jnp.float32),
                                  jnp.asarray(p, jnp.float32),
                                  kcall=1, refine=False)
        rh = float(vapor / saturation_mixing_ratio(jnp.asarray(p), T_adj))
        rh_1 = float(vapor_1 / saturation_mixing_ratio(jnp.asarray(p), T_1))
        self.assertLess(rh_1, rh)
        self.assertLess(rh, 1.0)
        self.assertGreater(float(liquid), 0.0)

    def test_batched(self):
        """The adjustment should vectorise correctly across multiple parcels."""
        T = jnp.asarray([285.0, 290.0, 295.0, 300.0])
        p = jnp.asarray([100000.0, 90000.0, 80000.0, 70000.0])
        qsat = saturation_mixing_ratio(p, T)
        q = 1.3 * qsat
        T_adj, vapor, liquid = saturation_adjustment(T, q, p)
        # Each parcel should satisfy vapor ≈ qsat(T_adj)
        qsat_final = saturation_mixing_ratio(p, T_adj)
        rel_err = jnp.abs(vapor - qsat_final) / qsat_final
        self.assertTrue(jnp.all(rel_err < 0.01),
                        f"Max rel error across batch: {float(rel_err.max()):.3%}")
        # Each parcel should warm
        self.assertTrue(jnp.all(T_adj > T))
        # Each parcel should have positive liquid
        self.assertTrue(jnp.all(liquid >= 0))


class TestDynamicCloudTop(unittest.TestCase):
    """The updraft must terminate at the LNB, not at a hard-coded ktop.

    We build two environments with identical cloud-base forcing but
    different upper-atmosphere stability; the effective cloud top should
    be set by the point at which the parcel becomes negatively buoyant,
    not by the `ktop` argument.
    """

    def _run_updraft(self, temperature, ktop_override=None):
        """Run the updraft for a specified T(z) profile.

        Convention: index 0 = TOA (low pressure, cold), index nlev-1 = surface
        (high pressure, warm). The caller supplies temperature in this order.

        Parcel starts at the bottom level with T=surface and
        q=q_sat(surface) (saturated cloud base).
        """
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            ConvectionParameters, saturation_mixing_ratio
        )
        from jcm.physics.convection.tiedtke_nordeng.updraft import calculate_updraft

        nlev = temperature.shape[0]
        # Pressure: TOA (low) → surface (high) to match index convention
        pressure = jnp.linspace(10_000.0, 100_000.0, nlev)

        humidity = saturation_mixing_ratio(pressure, temperature)
        layer_thickness = jnp.full(nlev, 1000.0)
        rho = pressure / (287.0 * temperature)

        cfg = ConvectionParameters.default()
        kbase = nlev - 2  # 1 level above surface
        ktop = 1 if ktop_override is None else ktop_override  # Near TOA

        state = calculate_updraft(
            temperature, humidity, pressure, layer_thickness, rho,
            kbase=kbase, ktop=ktop, ktype=1, mass_flux_base=0.1, config=cfg,
        )
        return state, pressure

    def test_dry_stable_upper_atmosphere_limits_cloud_top(self):
        """With a strongly stable inversion above the PBL, mass flux must
        vanish above the inversion regardless of the `ktop` argument.
        """
        # Build a 20-level profile: adiabatic below, isothermal above (stable).
        # Index 0 = TOA (cold); index 19 = surface (warm)
        #   [0..4]   stratosphere (220 K)
        #   [5..14]  isothermal inversion (260 K) — strongly stable
        #   [15..19] PBL, conditionally unstable
        T_profile = jnp.concatenate([
            jnp.full(5, 220.0),
            jnp.full(10, 260.0),
            jnp.linspace(270.0, 300.0, 5),
        ])
        state, pressure = self._run_updraft(T_profile, ktop_override=1)

        mfu = state.mfu
        # Mass flux must vanish in the stratosphere (k < 5) even though
        # we passed a generous ktop=1 (allowing ascent to near TOA).
        self.assertTrue(
            jnp.all(mfu[0:3] < 1e-3),
            f"Expected mfu≈0 in top 3 levels (stratosphere), got "
            f"{np.array(mfu[0:3])}",
        )

    def test_organized_entrainment_responds_to_buoyancy(self):
        """Nordeng organized entrainment activates only for `ktype=1`.

        Directly validates the branch we added: running deep-convection
        mode (`ktype=1`) against a trivial, stable environment should give
        similar entrainment to shallow mode, whereas running deep-convection
        mode against a strongly-buoyant environment should yield a
        *different* entrainment profile (buoyancy-dependent rate kicks in).
        """
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            ConvectionParameters, saturation_mixing_ratio,
        )
        from jcm.physics.convection.tiedtke_nordeng.updraft import calculate_updraft

        nlev = 20
        pressure = jnp.linspace(10_000.0, 100_000.0, nlev)
        layer_thickness = jnp.full(nlev, 1000.0)

        # Environment A: neutral — parcel ≈ environment everywhere
        T_neutral = jnp.full(nlev, 260.0)
        # Environment B: strongly unstable — parcel much warmer than env
        T_unstable = jnp.linspace(240.0, 310.0, nlev)

        cfg = ConvectionParameters.default()

        def run(T, ktype):
            humidity = saturation_mixing_ratio(pressure, T)
            rho = pressure / (287.0 * T)
            return calculate_updraft(
                T, humidity, pressure, layer_thickness, rho,
                kbase=18, ktop=1, ktype=ktype, mass_flux_base=0.1, config=cfg,
            )

        deep_unstable = run(T_unstable, ktype=1)
        deep_neutral = run(T_neutral, ktype=1)

        # The organized term is > 0 when buoyancy > 0 (unstable environment)
        # and = 0 for neutral environment, so entr profiles must differ.
        diff = jnp.sum(jnp.abs(deep_unstable.entr - deep_neutral.entr))
        self.assertGreater(
            float(diff), 1e-5,
            f"Organized entrainment should depend on buoyancy profile; "
            f"entr differs by only {float(diff):.6f} between unstable "
            f"and neutral environments.",
        )

    def test_updraft_terminates_on_negative_buoyancy(self):
        """If the parcel becomes negatively buoyant at a level well below the
        nominal `ktop`, the mass flux above should be zero — the updraft is
        terminated dynamically rather than pushed to `ktop` regardless.
        """
        # Very strong capping inversion at k=10: stratospheric temperatures
        # above. Regardless of how high we pass `ktop`, the updraft shouldn't
        # support mass flux in the cap.
        T_profile = jnp.concatenate([
            jnp.full(10, 200.0),         # Extremely cold cap (highly stable)
            jnp.linspace(290.0, 300.0, 10),  # PBL
        ])
        # Pass ktop_override=1 — updraft is *asked* to go all the way to
        # near TOA, but buoyancy termination should stop it at the cap.
        state, _ = self._run_updraft(T_profile, ktop_override=1)
        mfu = state.mfu
        # No mass flux should persist above the inversion
        self.assertTrue(
            jnp.all(mfu[0:9] < 1e-3),
            f"Updraft should terminate at capping inversion; got mfu[0:9]="
            f"{np.array(mfu[0:9]).round(4)}",
        )


class TestCloudBaseInitialisation(unittest.TestCase):
    """The cloud-base parcel must conserve total water (issue #661).

    ``calculate_updraft`` seeds the plume at ``kbase`` from a surface parcel
    lifted dry-adiabatically. ECHAM ``cubase`` (mo_cuinitialize.f90:296-314)
    runs ``cuadjtq`` there and keeps the condensate in the plume
    (``plu = plu + zqold - pqu``), so the seed satisfies
    ``qu + lu == q_surface`` exactly. The previous hand-rolled version
    condensed ``q - qs(T_dry)`` undamped and then re-saturated at the warmed
    temperature, which *created* water (+10% to +50%) and over-warmed the
    parcel; a subsaturated parcel was moistened to saturation for free.
    """

    NLEV = 24

    def _column(self, surf_temp=300.0, surf_rh=0.9):
        """Build a conditionally unstable TOA-first column (index 0 = TOA)."""
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            saturation_mixing_ratio,
        )
        pressure = jnp.linspace(10_000.0, 100_000.0, self.NLEV)
        # ~6.5 K/km lapse rate expressed on this pressure grid, capped at a
        # 200 K stratosphere so the plume terminates somewhere sensible.
        temperature = jnp.maximum(
            surf_temp * (pressure / pressure[-1]) ** 0.19, 200.0,
        )
        humidity = 0.5 * saturation_mixing_ratio(pressure, temperature)
        humidity = humidity.at[-1].set(
            surf_rh * saturation_mixing_ratio(pressure[-1], temperature[-1])
        )
        return pressure, temperature, humidity

    def _run(self, kbase, surf_rh):
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            ConvectionParameters,
        )
        from jcm.physics.convection.tiedtke_nordeng.updraft import calculate_updraft

        pressure, temperature, humidity = self._column(surf_rh=surf_rh)
        layer_thickness = jnp.full(self.NLEV, 500.0)
        rho = pressure / (287.0 * temperature)
        state = calculate_updraft(
            temperature, humidity, pressure, layer_thickness, rho,
            kbase=kbase, ktop=2, ktype=1, mass_flux_base=0.1,
            config=ConvectionParameters.default(),
        )
        # Surface = highest pressure = last index in this TOA-first column.
        return state, pressure, temperature, humidity[-1]

    def test_total_water_conserved_at_cloud_base(self):
        """qu[kbase] + lu[kbase] == q_surface to round-off, saturated case."""
        kbase = self.NLEV - 4
        state, pressure, _, q_surf = self._run(kbase, surf_rh=1.0)
        total = float(state.qu[kbase] + state.lu[kbase])
        self.assertAlmostEqual(
            total / float(q_surf), 1.0, places=6,
            msg=f"Cloud-base total water {total:.6e} != surface q "
                f"{float(q_surf):.6e} — the seed is creating water.",
        )
        self.assertGreater(float(state.lu[kbase]), 0.0,
                           "A saturated cloud-base parcel must condense")

    def test_subsaturated_parcel_is_untouched(self):
        """A subsaturated cloud-base parcel keeps its vapour and stays dry.

        This is the second, independent half of #661: the old code assigned
        ``qu = qs(T)`` unconditionally, moistening the plume up to saturation
        with no latent-heat debit whatsoever. CAM's UW shallow scheme
        (uwshcu.F90:4700-4716) sets ``qv = qt`` in exactly this case.
        """
        # A low kbase (close to the surface, high pressure) leaves the lifted
        # parcel warm enough to stay subsaturated at a modest surface RH.
        kbase = self.NLEV - 2
        state, pressure, _, q_surf = self._run(kbase, surf_rh=0.6)
        self.assertAlmostEqual(float(state.qu[kbase]), float(q_surf), places=7)
        self.assertAlmostEqual(float(state.lu[kbase]), 0.0, places=9)

    def test_cloud_base_warming_matches_condensate(self):
        """ΔT at cloud base is exactly L/cp times the condensate formed.

        The dry parcel is ECHAM ``cubase``'s DSE walk up the half levels,
        ``pcpcu·T + pgeoh`` conserved with the environment's MOIST heat
        capacity (mo_cuinitialize.f90:294) from the lowest interface's
        environment, ``pcpcu(klev)·ptenh(klev) + pgeoh(klev)``, to the
        cloud-base interface — built here by hand from the column's
        half-level environment. The condensation warming itself is
        ``cuadjtq``'s, whose ``L/cp`` table is DRY (``alv/cpd``,
        mo_echam_convect_tables.f90:214), hence ``cpd`` below.
        """
        from jcm.physics.convection.tiedtke_nordeng.updraft import (
            column_environment,
        )
        kbase = self.NLEV - 4
        state, pressure, temperature, q_surf = self._run(kbase, surf_rh=1.0)
        _, _, humidity = self._column(surf_rh=1.0)
        env = column_environment(temperature, humidity, pressure)
        s0 = (float(env.cpcu[-1]) * float(env.tenh[-1])
              + float(env.geoh[-1]))
        t_dry = (s0 - float(env.geoh[kbase])) / float(env.cpcu[kbase])
        dT = float(state.tu[kbase]) - t_dry
        expected = c.alhc * float(state.lu[kbase]) / c.cpd
        self.assertAlmostEqual(dT / expected, 1.0, delta=0.005)

    def test_cloud_base_parcel_is_saturated_not_supersaturated(self):
        """The seed vapour equals qs at the *warmed* temperature.

        The undamped version condensed to qs(T_dry) and then set the vapour to
        the larger qs(T_warm), so it was both over-warm and over-moist.
        """
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            saturation_mixing_ratio,
        )
        from jcm.physics.convection.tiedtke_nordeng.half_levels import (
            reconstruct_pressure_half,
        )
        kbase = self.NLEV - 4
        state, pressure, _, _ = self._run(kbase, surf_rh=1.0)
        # Saturated at the cloud-base INTERFACE pressure (cuadjtq at paphp1).
        p_base = reconstruct_pressure_half(pressure)[kbase]
        qs = float(saturation_mixing_ratio(p_base, state.tu[kbase]))
        self.assertAlmostEqual(float(state.qu[kbase]) / qs, 1.0, delta=0.005)


class TestCloudBaseBuoyancyGate(unittest.TestCase):
    """ECHAM ``cubase`` accepts a cloud base only where the parcel is buoyant.

    ``find_cloud_base`` previously returned the LCL unconditionally. Combined
    with the conserving cloud-base adjustment (#661) that put the plume's
    first level inside the LCL-to-LFC inhibition layer, where the buoyancy
    test in ``calculate_updraft`` terminated it immediately — convection off.
    The gate (plus the matching ``zlift`` term in the ascent test) is what
    makes the two consistent.
    """

    def _sounding(self, nlev=47, sst=301.0, lapse=6.5e-3, rh_surf=0.85,
                  bl_top_m=800.0):
        """Build a tropical column with a well-mixed boundary layer, TOA-first.

        The mixed layer matters: ECHAM's ``cubase`` walks a dry parcel up and
        drops the column the moment it is not buoyant, so a sounding whose
        lapse rate runs at 6.5 K/km right down to the surface loses ~0.43 K of
        parcel buoyancy per layer and cannot trigger at any physical
        ``zlift``. Real boundary layers — and the ones jcm's own vdiff
        produces — are near-neutral in the lowest few hundred metres, which is
        exactly the condition the trigger is testing for. Pass
        ``bl_top_m=0.0`` to get the unmixed case.
        """
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            saturation_mixing_ratio,
        )
        sig = np.linspace(0.002, 0.995, nlev)
        p = 101_000.0 * sig
        T = np.empty(nlev)
        z = np.empty(nlev)
        T[-1], z[-1] = sst - 1.0, 0.0
        for k in range(nlev - 2, -1, -1):
            dz = c.rd * T[k + 1] / c.grav * np.log(p[k + 1] / p[k])
            z[k] = z[k + 1] + dz
            lam = c.grav / c.cpd if z[k] < bl_top_m else lapse
            T[k] = max(T[k + 1] - lam * dz, 195.0)
        p, T = jnp.asarray(p), jnp.asarray(T)
        rh = jnp.asarray(np.clip(rh_surf - 0.5 * (1.0 - sig), 0.05, 0.9))
        q = rh * saturation_mixing_ratio(p, T)
        dz = jnp.abs(jnp.asarray(np.gradient(z)))
        return p, T, q, dz, p / (c.rd * T)

    def test_zlift_follows_the_echam_clip(self):
        """Check zlift == min(clip(thvsig·cbfac, cminbuoy, cmaxbuoy), 1.0)."""
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            ConvectionParameters, cloud_base_lift,
        )
        self.assertAlmostEqual(
            float(cloud_base_lift(ConvectionParameters.default(cu_thvsig=0.0))),
            0.2, places=6)
        self.assertAlmostEqual(
            float(cloud_base_lift(ConvectionParameters.default(cu_thvsig=5.0))),
            1.0, places=6)
        self.assertAlmostEqual(
            float(cloud_base_lift(
                ConvectionParameters.default(cu_thvsig=0.5, cu_cbfac=1.0))),
            0.5, places=6)
        self.assertAlmostEqual(
            float(cloud_base_lift(ConvectionParameters.default(
                cu_thvsig=5.0, cu_cmaxbuoy=3.0))),
            1.0, places=6)
        # It also takes sigma from vdiff rather than the config when given.
        cfg = ConvectionParameters.default(cu_thvsig=1.0)
        self.assertAlmostEqual(
            float(cloud_base_lift(cfg, jnp.asarray(0.4))), 0.4, places=6)

    def test_cloud_base_is_the_lcl_not_the_lfc(self):
        """ECHAM's walk stops at the first condensing level, full stop.

        An earlier version searched upward for the first level that was both
        condensing AND buoyant, which let a plume start above a layer the
        parcel could never have crossed.
        """
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            ConvectionParameters, find_cloud_base, saturation_mixing_ratio,
        )
        p, T, q, dz, _rho = self._sounding()
        cfg = ConvectionParameters.default(cu_thvsig=1.0)
        cb, found = find_cloud_base(T, q, p, cfg, None, dz)
        self.assertTrue(bool(found))
        cb = int(cb)
        # The returned level is the LOWEST one at which the lifted parcel
        # condenses; every level below it must be subsaturated for the parcel.
        # The parcel is ECHAM's cubase DSE walk, ``cp·T + φ`` conserved with
        # the environment's moist ``pcpcu = cpd·(1 + vtmpc2·q)``
        # (mo_cuinitialize.f90:294), rebuilt here by hand: TOA-first, so the
        # lowest level is the last index and heights accumulate upward.
        cp = c.cpd * (1.0 + c.vtmpc2 * np.asarray(q))
        dzn = np.asarray(dz)
        z_up = np.zeros(len(p))
        for k in range(len(p) - 2, -1, -1):
            z_up[k] = z_up[k + 1] + 0.5 * (dzn[k] + dzn[k + 1])
        for k in range(len(p) - 1, cb, -1):
            t_dry = (cp[-1] * float(T[-1]) - c.grav * z_up[k]) / cp[k]
            qs_k = float(saturation_mixing_ratio(p[k], jnp.asarray(t_dry)))
            self.assertLess(float(q[-1]), qs_k,
                            f"level {k} below the returned base already saturates")

    def test_stable_sub_cloud_layer_gets_no_convection(self):
        """The sub-cloud dry-buoyancy gate — ECHAM's ``klab`` falling to 0.

        Under a 4 K/km environment the dry parcel falls ~1 K per ~190 m layer
        behind it — more than any physical zlift, even after the moist-``cp``
        credit (see the next test) — so the walk stops below the LCL and the
        column is dropped. This gate is what stops a column convecting off a
        cloud base its parcel could not reach.
        """
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            ConvectionParameters, find_cloud_base,
        )
        p, T, q, dz, _rho = self._sounding(bl_top_m=0.0, lapse=4.0e-3)
        cfg = ConvectionParameters.default(cu_thvsig=0.3)
        _cb, found = find_cloud_base(T, q, p, cfg, None, dz)
        self.assertFalse(bool(found))

    def test_moist_cp_walk_credits_the_humidity_lapse(self):
        """ECHAM's moist-``cp`` walk lets an unmixed 6.5 K/km column trigger.

        ``cubase`` conserves ``pcpcu·T + φ`` with the ENVIRONMENT's moist heat
        capacity at each level (mo_cuinitialize.f90:294), so where the
        environment dries with height the parcel is credited
        ``≈ T·vtmpc2·Δq_env`` per layer — here ~0.3 K of the ~0.43 K per layer
        the dry-adiabatic lift loses to a 6.5 K/km environment. That leaves
        this unmixed column within ``zlift`` of its LCL: it triggers under the
        faithful thermodynamics, and would NOT with a dry ``cpd``. (The
        stricter dry-``cp`` behaviour is what this sounding used to pin as
        "no convection"; the discriminating case is now the stable layer
        above.)
        """
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            ConvectionParameters, find_cloud_base,
        )
        p, T, q, dz, _rho = self._sounding(bl_top_m=0.0)
        cfg = ConvectionParameters.default(cu_thvsig=0.3)
        _cb, found_moist = find_cloud_base(T, q, p, cfg, None, dz)
        _cb, found_dry = find_cloud_base(
            T, q, p, cfg, None, dz, cp_moist=jnp.full_like(T, c.cpd),
        )
        self.assertTrue(bool(found_moist))
        self.assertFalse(bool(found_dry))

    def test_well_mixed_layer_convects_at_the_echam_minimum_lift(self):
        """The same column WITH a mixed layer triggers at cminbuoy = 0.2 K.

        Together with the stable-layer test this pins the discriminator: it
        is the sub-cloud stability, not the lift constant, that decides.
        """
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            ConvectionParameters, find_cloud_base, tiedtke_nordeng_convection,
        )
        p, T, q, dz, rho = self._sounding(bl_top_m=500.0)
        cfg = ConvectionParameters.default(cu_thvsig=0.0)   # clips to cminbuoy
        cb, found = find_cloud_base(T, q, p, cfg, None, dz)
        self.assertTrue(bool(found))
        z = jnp.zeros_like(T)
        # Resolved convergence beyond 1.1*E so ECHAM's zdqcv test (#699)
        # classifies the plume deep — the depth assertion below is about
        # the TRIGGER admitting the plume, and needs entrpen, not the 30x
        # stronger shallow entrainment a supply-only column now earns.
        # (No vdiff profile is passed here, so the dynamics part must carry
        # the whole integral by itself.)
        nlev = T.shape[0]
        sl = slice(nlev // 2, nlev - 4)
        supply = 1.5e-4
        conv = jnp.zeros(nlev).at[sl].set(
            1.3 * supply / jnp.sum(rho[sl] * dz[sl]))
        tend, state = tiedtke_nordeng_convection(
            T, q, p, dz, rho, z, z, z, z, 600.0, cfg,
            moisture_supply=jnp.asarray(supply),
            qte_dynamics=conv,
        )
        kbase, ktop = int(state.kbase), int(state.ktop)
        self.assertLess(ktop, kbase - 5,
                        f"plume died at its base: kbase={kbase} ktop={ktop}")
        self.assertGreater(float(tend.precip_conv) * 86400.0, 1.0)

    def test_precip_flux_floors_each_phase_leg_separately(self):
        """A negative rain leg must not cancel surviving snow.

        cuflx floors rain and snow independently at the surface, so a warm
        downdraft sink that drives the rain leg negative while snow is still
        falling leaves the surface precip set by the snow alone. The carrier
        profile ``WetScavenging`` reads has to agree with that, or it
        understates the flux wherever the two phases coexist.
        """
        from jcm.physics.convection.tiedtke_nordeng.flux_tendencies import (
            convective_precip_fluxes,
        )
        nlev = 6
        # Cold aloft so generation goes to snow; warm below (but under the
        # tmelt+2 melting threshold) so the downdraft sink is charged to rain.
        T = jnp.asarray([250.0, 250.0, 250.0, 274.0, 274.0, 274.0])
        q = jnp.full(nlev, 1.0e-3)
        p = jnp.asarray([2.0e4, 4.0e4, 6.0e4, 7.5e4, 9.0e4, 1.0e5])
        dp = jnp.full(nlev, 1.5e4)
        pdmfup = jnp.zeros(nlev).at[1].set(2.0e-4)
        pdmfdp = jnp.zeros(nlev).at[3].set(-1.0e-4)
        # ``kbase = nlev`` puts cloud base below the column, so no layer runs
        # the sub-cloud evaporation: the flux entering the bottom layer is
        # then exactly the surface precipitation, and any discrepancy is the
        # phase bookkeeping alone.
        rain_sfc, snow_sfc, _prain, _melt, _up, flux, _src, _evap, _dd = (
            convective_precip_fluxes(
                T, q, p, dp, nlev, pdmfup, pdmfdp, 900.0,
                conservative_downdraft=False))
        surface_precip = float(rain_sfc) + float(snow_sfc)
        # The rain leg is driven negative and floored; the snow survives.
        np.testing.assert_allclose(surface_precip, 2.0e-4, rtol=1e-6)
        np.testing.assert_allclose(
            float(flux[-1]), surface_precip, rtol=1e-6,
            err_msg="a negative rain leg cancelled the surviving snow",
        )

    def test_active_convection_publishes_condensate_and_precip_flux(self):
        """The diagnostics aerosol scavenging consumes must not be empty.

        ``qc_conv + qi_conv`` (in-plume condensate) and ``precip_flux`` (the
        local carrier flux) drive convective in-plume and below-cloud
        scavenging; either identically zero while the plume is running
        silently removes the whole convective aerosol sink, which no unit
        test of the scavenging routines can see because they are fed those
        fields by hand.
        """
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            ConvectionParameters, tiedtke_nordeng_convection,
        )
        p, T, q, dz, rho = self._sounding(bl_top_m=500.0)
        cfg = ConvectionParameters.default(cu_thvsig=0.0)
        z = jnp.zeros_like(T)
        nlev = T.shape[0]
        sl = slice(nlev // 2, nlev - 4)
        supply = 1.5e-4
        conv = jnp.zeros(nlev).at[sl].set(
            1.3 * supply / jnp.sum(rho[sl] * dz[sl]))
        tend, state = tiedtke_nordeng_convection(
            T, q, p, dz, rho, z, z, z, z, 600.0, cfg,
            moisture_supply=jnp.asarray(supply),
            qte_dynamics=conv,
        )
        mfu = np.asarray(state.mfu)
        self.assertTrue(np.any(mfu > 0.0), "no updraft to diagnose")
        cond = np.asarray(tend.qc_conv) + np.asarray(tend.qi_conv)
        self.assertTrue(np.any(cond > 0.0), "in-plume condensate is all zero")
        # Condensate lives where the plume does, and nowhere else.
        self.assertTrue(np.all(cond[mfu <= 0.0] == 0.0))
        # Phase split by the PLUME's temperature (ECHAM keys in-plume latent
        # heat to ptu), not the environment's: the plume is warmer, so its
        # freezing level sits above the environment's.
        tu = np.asarray(state.tu)
        qc, qi = np.asarray(tend.qc_conv), np.asarray(tend.qi_conv)
        self.assertTrue(np.all(qi[tu > 273.15] == 0.0))
        self.assertTrue(np.all(qc[tu <= 273.15] == 0.0))
        env_warm_plume_cold = (np.asarray(T) > 273.15) & (tu <= 273.15)
        self.assertTrue(
            np.all(qc[env_warm_plume_cold] == 0.0),
            "split follows the environment, not the plume",
        )
        flux = np.asarray(tend.precip_flux)
        self.assertTrue(np.any(flux > 0.0), "convective precip flux is zero")
        # The carrier flux must close against an INDEPENDENTLY computed
        # quantity, not just be nonzero: the cuflx ledger telescopes, so the
        # flux entering the bottom layer plus whatever that layer itself adds
        # is the surface precipitation the scheme reports.
        surf = int(np.argmax(np.asarray(p)))
        self.assertGreater(flux[surf], 0.0)
        gen_sfc = float(np.asarray(tend.precip_formation)[surf])
        np.testing.assert_allclose(
            flux[surf] + gen_sfc, float(tend.precip_conv), rtol=2e-3,
            err_msg="precip_flux does not telescope to precip_conv",
        )
        # ...and it only decreases downward where the ledger has a sink:
        # generation adds, melting only moves mass between the legs, and rain
        # is removed only by the downdraft's uptake in the layers it descends
        # through (those whose BOTTOM interface carries mfd < 0) and by the
        # sub-cloud evaporation (layers at and below the cloud-base
        # interface). The column is top-first, so layer k's net source is
        # flux[k+1] − flux[k].
        self.assertTrue(np.asarray(p)[0] < np.asarray(p)[-1])
        source = np.diff(flux)
        mfd = np.asarray(state.mfd)
        layers = np.arange(nlev - 1)
        has_sink = (mfd[1:] < 0.0) | (layers >= int(state.kbase))
        self.assertGreaterEqual(float(np.min(source[~has_sink])), -1e-12)

class TestAscentEndsAtTheFirstFailure(unittest.TestCase):
    """``cuasc`` visits no interface above the first failed ascent test.

    On reference columns (``jcm/data/test/echam_cumastr_reference``) the
    published plume above the overshoot interface keeps ``cuini``'s
    environment (``ptu = ptenh``, ``pqu = pqenh``, ``plu = 0``) and carries no
    flux, as ECHAM's ``klab = 0`` latch leaves it (mo_cuascent.f90:294).
    """

    _INPUTS = ("temperature", "humidity", "pressure", "layer_thickness", "rho",
               "u_wind", "v_wind", "qc", "qi", "land_fraction",
               "moisture_supply", "moisture_tend_profile", "thvsig", "omega",
               "qte_dynamics", "layer_mass", "humidity_m1", "pressure_half")

    @classmethod
    def _column(cls, group, ktype):
        import os
        path = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir,
                            os.pardir, "data", "test",
                            "echam_cumastr_reference", "echam_cumastr.npz")
        with np.load(path) as z:
            rows = np.where((z["group"] == group) & (z["echam_ktype"] == ktype))[0]
            i = int(rows[0])
            return {k: jnp.asarray(z[f"input_{k}"][i]) for k in cls._INPUTS}

    @staticmethod
    def _run(a, **changes):
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            tiedtke_nordeng_convection,
        )
        a = {**a, **changes}
        return tiedtke_nordeng_convection(
            a["temperature"], a["humidity"], a["pressure"],
            a["layer_thickness"], a["rho"], a["u_wind"], a["v_wind"], a["qc"],
            a["qi"], 900.0, None, a["land_fraction"], a["moisture_supply"],
            a["moisture_tend_profile"], a["thvsig"], a["omega"],
            a["qte_dynamics"], a["layer_mass"], a["humidity_m1"], False,
            a["pressure_half"])

    def test_plume_above_the_overshoot_is_the_environment(self):
        from jcm.physics.convection.tiedtke_nordeng.updraft import (
            column_environment,
        )
        from jcm.physics.thermodynamics import moist_isobaric_heat_capacity
        for group, ktype in (("rce_warm", 2), ("deep_rce_warm", 1)):
            a = self._column(group, ktype)
            _, state = self._run(a)
            env = column_environment(
                a["temperature"], a["humidity"], a["pressure"],
                moist_isobaric_heat_capacity(a["humidity_m1"]),
                a["pressure_half"], condensate=a["qc"] + a["qi"])
            above = int(state.ktop) - 1   # the overshoot interface
            self.assertEqual(int(state.ktype), ktype)
            np.testing.assert_array_equal(
                np.asarray(state.tu[:above]), np.asarray(env.tenh[:above]))
            np.testing.assert_array_equal(
                np.asarray(state.qu[:above]), np.asarray(env.qenh[:above]))
            np.testing.assert_array_equal(np.asarray(state.lu[:above]), 0.0)
            np.testing.assert_array_equal(np.asarray(state.mfu[:above]), 0.0)
            self.assertGreater(float(state.mfu[above]), 0.0)

    def test_precipitation_onset_takes_the_land_depth_on_land_columns(self):
        """Use ECHAM's land ``zdnoprc`` where the column is land.

        ECHAM takes the land depth wherever ``loland``, which ``physc`` reads
        from the binary land-sea mask by default: on jcm's fractional land,
        a land fraction of 0.5 or more.
        """
        a = self._column("deep_rce_warm", 1)
        sea, _ = self._run(a, land_fraction=jnp.asarray(0.0))
        coast, _ = self._run(a, land_fraction=jnp.asarray(0.3))
        half, _ = self._run(a, land_fraction=jnp.asarray(0.5))
        land, _ = self._run(a, land_fraction=jnp.asarray(1.0))
        np.testing.assert_array_equal(np.asarray(coast.precip_formation),
                                      np.asarray(sea.precip_formation))
        np.testing.assert_array_equal(np.asarray(half.precip_formation),
                                      np.asarray(land.precip_formation))
        self.assertFalse(np.array_equal(np.asarray(sea.precip_formation),
                                        np.asarray(land.precip_formation)))


class TestUpdraftDerivativesAtWeakPlumes(unittest.TestCase):
    """Held, finite float32 derivatives for every plume strength.

    The plume's in-cloud properties divide by its mass flux; where the flux is
    below ``PLUME_FLUX_HOLD`` those reciprocals are constants for the
    derivative (the value keeps ECHAM's ``cmfcmin`` floor). The cloud-base
    flux ``mfb`` is the tangent direction.
    """

    @classmethod
    def setUpClass(cls):
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            ConvectionParameters, saturation_mixing_ratio,
        )
        from jcm.physics.convection.tiedtke_nordeng.updraft import (
            calculate_updraft,
        )
        nlev = 20
        pressure = jnp.linspace(10_000.0, 100_000.0, nlev, dtype=jnp.float32)
        temperature = jnp.concatenate([
            jnp.full(5, 220.0), jnp.linspace(235.0, 300.0, 15)
        ]).astype(jnp.float32)
        humidity = (0.9 * saturation_mixing_ratio(pressure, temperature)
                    ).astype(jnp.float32)
        thickness = jnp.full(nlev, 1000.0, jnp.float32)
        rho = pressure / (287.0 * temperature)
        cfg = ConvectionParameters.default()

        def run(mfb):
            s = calculate_updraft(temperature, humidity, pressure, thickness,
                                  rho, kbase=nlev - 2, ktop=1, ktype=1,
                                  mass_flux_base=mfb, config=cfg)
            return s.tu, s.qu, s.lu, s.mfu, s.pdmfup, s.entr, s.detr, s.uu

        # One compiled forward and one compiled reverse program serve every
        # flux scale: the flux is an argument, not a constant.
        cls.forward = staticmethod(jax.jit(lambda m: jax.jvp(
            run, (m,), (jnp.ones_like(m),))))

        # ``seed`` weights each output's cotangent (1 selects it).
        def pull(m, seed):
            out, vjp = jax.vjp(run, m)
            cot = tuple(w * jnp.ones_like(o) for w, o in zip(seed, out))
            return out, vjp(cot)[0]
        cls.reverse = staticmethod(jax.jit(pull))

    def test_updraft_jvp_and_vjp_are_finite_at_every_flux_scale(self):
        from jcm.physics.convection.tiedtke_nordeng.types import PLUME_FLUX_HOLD
        for mfb in (0.0, 1e-38, 1e-30, 1e-25, 1e-15, 1e-10, PLUME_FLUX_HOLD,
                    1e-6, 0.1):
            m = jnp.float32(mfb)
            _, tangent = self.forward(m)
            _, cot = self.reverse(m, (1.0,) * 8)
            for leaf in jax.tree.leaves((tangent, cot)):
                self.assertTrue(np.all(np.isfinite(np.asarray(leaf))), mfb)

    def test_plume_properties_are_held_below_the_flux_threshold(self):
        # A plume whose flux lies between ``cmfcmin`` (1e-10) and
        # ``PLUME_FLUX_HOLD`` (1e-8) keeps its plain value but has a held
        # derivative: the temperature, humidity, condensate and entrainment
        # rates it carries are constants for both AD modes, where the plain
        # quotient would pass a 1e5 to 1e6-sized response to the flux.
        from jcm.physics.convection.tiedtke_nordeng.types import PLUME_FLUX_HOLD
        for mfb in (1e-10, 1e-9):
            m = jnp.float32(mfb)
            out, tangent = self.forward(m)
            self.assertLess(float(jnp.max(out[3])), PLUME_FLUX_HOLD)
            for idx in (0, 1, 2, 5, 6):  # tu, qu, lu, entr, detr
                self.assertTrue(np.all(np.asarray(tangent[idx]) == 0.0),
                                (mfb, idx))
            # Reverse mode, seeded on the same five properties.
            _, cot = self.reverse(m, (1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0))
            self.assertEqual(float(cot), 0.0, mfb)

        # Above the threshold the response is the true, non-zero one.
        _, tangent = self.forward(jnp.float32(1e-6))
        self.assertGreater(float(jnp.max(jnp.abs(tangent[0]))), 0.0)


class TestOrganizedDetrainmentCap(unittest.TestCase):
    """``zodmax``: ECHAM's value, with an unresolved moist-static-energy ratio held."""

    @staticmethod
    def _cap(dtype, hold):
        from jcm.physics.convection.tiedtke_nordeng.updraft import (
            organized_detrainment_cap,
        )
        hhatt = jnp.asarray(3.0e5, dtype)
        dzg = jnp.asarray(40.0, dtype)

        def cap(hcbase, zmse, mfu_b):
            # ``znevn`` is formed from ``zmse`` as in the scheme, so the
            # derivative of the ratio includes both of its paths.
            znevn = 1.2e4 * (zmse - hhatt) / c.grav
            return organized_detrainment_cap(hcbase, zmse, znevn, dzg, mfu_b,
                                             hold)
        return cap

    @staticmethod
    def _args(dtype):
        # Plume MSE one f32 ulp below the cloud-base value, 2 J/kg above the
        # reduced saturation MSE: the rounding-set ratio the switch is for.
        return (jnp.asarray(300002.03125, dtype), jnp.asarray(300002.0, dtype),
                jnp.asarray(0.03, dtype))

    def test_value_is_echams_bitwise(self):
        for dtype in (jnp.float32, jnp.float64):
            with jax.enable_x64(dtype == jnp.float64):
                args = self._args(dtype)
                held = jax.jit(self._cap(dtype, True))(*args)
                exact = jax.jit(self._cap(dtype, False))(*args)
                self.assertEqual(held.dtype, dtype)
                self.assertEqual(np.asarray(held).tobytes(),
                                 np.asarray(exact).tobytes())
                self.assertGreater(float(exact), 0.0)

    @jax.enable_x64(True)
    def test_derivative_holds_the_ratio(self):
        args = self._args(jnp.float64)
        hc, zmse, mfu = (float(a) for a in args)
        znevn = 1.2e4 * (zmse - 3.0e5) / c.grav
        ratio = (hc - zmse) / znevn
        g_held = jax.grad(self._cap(jnp.float64, True), argnums=(0, 1, 2))(*args)
        np.testing.assert_allclose([float(g) for g in g_held],
                                   [0.0, 0.0, ratio * 40.0], rtol=1e-12)
        # As written, the derivative carries the ratio's own slope.
        g_exact = jax.grad(self._cap(jnp.float64, False), argnums=1)(*args)
        dznevn = 1.2e4 / c.grav
        slope = -1.0 / znevn - (hc - zmse) * dznevn / znevn ** 2
        np.testing.assert_allclose(float(g_exact), slope * 40.0 * mfu,
                                   rtol=1e-9)

    @jax.enable_x64(True)
    def test_resolved_numerator_keeps_the_exact_derivative(self):
        # 1000 J/kg below the cloud-base value (deep tropical plumes carry
        # 270-8800 J/kg): the ratio is resolved, so the hold does not apply
        # and value and derivative are those of the ratio as written.
        args = (jnp.asarray(301002.0, jnp.float64), jnp.asarray(300002.0, jnp.float64),
                jnp.asarray(0.03, jnp.float64))
        held, exact = self._cap(jnp.float64, True), self._cap(jnp.float64, False)
        self.assertEqual(np.asarray(held(*args)).tobytes(), np.asarray(exact(*args)).tobytes())
        g_held = jax.grad(held, argnums=(0, 1, 2))(*args)
        g_exact = jax.grad(exact, argnums=(0, 1, 2))(*args)
        for a, b in zip(g_held, g_exact):
            self.assertEqual(np.asarray(a).tobytes(), np.asarray(b).tobytes())
        self.assertNotEqual(float(g_exact[1]), 0.0)

    def test_hold_gap_default_and_static(self):
        import dataclasses
        from jcm.physics.convection.tiedtke_nordeng.types import (
            ConvectionParameters,
        )
        config = ConvectionParameters.default()
        self.assertEqual(config.organized_detrainment_hold_gap, 1.0e-5)
        field = {f.name: f for f in dataclasses.fields(config)}[
            "organized_detrainment_hold_gap"]
        self.assertFalse(field.metadata.get("pytree_node", True))
        wide = ConvectionParameters.default(organized_detrainment_hold_gap=1e-3)
        self.assertEqual(wide.organized_detrainment_hold_gap, 1.0e-3)
        self.assertIsInstance(wide.organized_detrainment_hold_gap, float)

    def test_derivative_is_finite_where_the_cap_vanishes(self):
        cap = self._cap(jnp.float32, True)
        args = (jnp.asarray(300002.0, jnp.float32),) * 2 + (
            jnp.asarray(0.03, jnp.float32),)
        grads = jax.grad(cap, argnums=(0, 1, 2))(*args)
        self.assertTrue(all(np.isfinite(np.asarray(g)) for g in grads))

    def test_default_holds_and_is_static(self):
        import dataclasses
        from jcm.physics.convection.tiedtke_nordeng.types import (
            ConvectionParameters,
        )
        config = ConvectionParameters.default()
        self.assertTrue(config.organized_detrainment_cap_derivative)
        field = {f.name: f for f in dataclasses.fields(config)}[
            "organized_detrainment_cap_derivative"]
        self.assertFalse(field.metadata.get("pytree_node", True))

    def test_column_value_is_unchanged_by_the_switch(self):
        from jcm.physics.convection.tiedtke_nordeng.column_surrogate_test import (
            _inputs,
        )
        from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
            tiedtke_nordeng_convection,
        )
        from jcm.physics.convection.tiedtke_nordeng.types import (
            ConvectionParameters,
        )
        inputs, _ = _inputs()
        inputs = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), inputs)

        def run(hold):
            config = ConvectionParameters.default(
                organized_detrainment_cap_derivative=hold)
            tend, _ = jax.jit(lambda col: tiedtke_nordeng_convection(
                **col, config=config))(inputs)
            return tend
        for a, b in zip(run(True), run(False)):
            self.assertEqual(np.asarray(a).tobytes(), np.asarray(b).tobytes())


if __name__ == "__main__":
    unittest.main()
