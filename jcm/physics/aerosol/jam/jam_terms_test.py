"""Phase 6 tests: harness factory + echam_physics(aerosol_module="jam")."""

import contextlib
import sys
import unittest
from pathlib import Path
from unittest import mock

import pytest


class OptionalCoreInstallHintTest(unittest.TestCase):
    """A missing optional microphysics core says how to install it.

    The default JAM configuration runs M7, whose core is the optional
    ``jcm[m7]`` extra, so a plain ``pip install jcm`` meets the missing core
    on its first JAM run, and a bare ``No module named 'm7_jax'`` does not
    say which extra provides it. The core is made absent here (``None`` in ``sys.modules``) whatever this
    environment has installed, and its adapter unloaded so it re-imports.
    """

    M7_ADAPTER = "jcm.physics.aerosol.jam.microphysics.m7_jax"
    MAM4_ADAPTER = "jcm.physics.aerosol.jam.microphysics.mam4_jax"

    @staticmethod
    @contextlib.contextmanager
    def _absent(package, adapter):
        """``package`` uninstallable and ``adapter`` unloaded, for the block.

        Only these two ``sys.modules`` keys are saved and restored. Restoring
        the whole dict would also drop every module first imported inside the
        block (the adapter's own imports), while their parent packages kept
        them as attributes: a later ``from pkg import mod`` would then return
        that copy and a dotted import load a second one.
        """
        keys = (package, adapter)
        saved = {key: sys.modules[key] for key in keys if key in sys.modules}
        sys.modules.pop(adapter, None)
        sys.modules[package] = None
        try:
            yield
        finally:
            for key in keys:
                sys.modules.pop(key, None)
            sys.modules.update(saved)

    def test_missing_m7_core_names_its_extra(self):
        from jcm.physics.aerosol.jam import jam_terms
        with self._absent("m7_jax", self.M7_ADAPTER), \
                self.assertRaises(ModuleNotFoundError) as cm:
            jam_terms._load_m7_jax()
        message = str(cm.exception)
        self.assertIn("pip install 'jcm[m7]'", message)
        self.assertIn("t63-echam-jam", message)
        self.assertEqual(cm.exception.name, "m7_jax")

    def test_missing_mam4_core_names_its_extra(self):
        from jcm.physics.aerosol.jam import jam_terms
        with self._absent("mam4_jax", self.MAM4_ADAPTER), \
                self.assertRaises(ModuleNotFoundError) as cm:
            jam_terms._load_mam4_jax()
        self.assertIn("pip install 'jcm[mam4]'", str(cm.exception))
        self.assertIn("mam4_jax_astem", str(cm.exception))
        self.assertEqual(cm.exception.name, "mam4_jax")

    def test_package_attribute_gives_the_same_hint(self):
        """``microphysics.M7JaxMicrophysics`` is the other way in."""
        from jcm.physics.aerosol.jam import microphysics
        with self._absent("m7_jax", self.M7_ADAPTER), \
                self.assertRaises(ModuleNotFoundError) as cm:
            microphysics.M7JaxMicrophysics  # noqa: B018
        self.assertIn("pip install 'jcm[m7]'", str(cm.exception))

    def test_a_missing_dependency_of_the_core_keeps_its_message(self):
        """A broken install is not reworded as a missing core."""
        from jcm.physics.aerosol.jam import jam_terms, microphysics
        broken = ModuleNotFoundError("No module named 'some_dependency'",
                                     name="some_dependency")
        with mock.patch.object(microphysics.importlib, "import_module",
                               side_effect=broken), \
                self.assertRaises(ModuleNotFoundError) as cm:
            jam_terms._load_m7_jax()
        self.assertIs(cm.exception, broken)

    def test_only_the_core_itself_is_reworded(self):
        """A module the core's own code imports keeps its own message."""
        from jcm.physics.aerosol.jam.microphysics import _missing_core
        self.assertTrue(_missing_core(
            ModuleNotFoundError(name="m7_jax.model"), "m7_jax"))
        self.assertFalse(_missing_core(
            ModuleNotFoundError(name="some_dependency"), "m7_jax"))
        self.assertFalse(_missing_core(ModuleNotFoundError(), "m7_jax"))

    def test_m7_installs_from_pypi_wherever_its_install_is_read(self):
        """The m7 extra pins m7-jax exactly, and nothing installs it otherwise.

        The adapter imports m7-jax's process modules and its
        structure-of-arrays entry points, which upstream does not version as
        public API, so the extra pins one release. A GitHub install line in
        CI's preinstall file or an install doc would put a different core
        under the adapter than the one the extra pins.
        """
        import tomllib
        root = Path(__file__).resolve().parents[4]
        with open(root / "pyproject.toml", "rb") as f:
            extra = tomllib.load(f)["project"]["optional-dependencies"]["m7"]
        self.assertEqual(len(extra), 1)
        self.assertRegex(extra[0], r"^m7-jax==\d+\.\d+\.\d+$")
        for path in (root / "tools" / "ci" / "extras_preinstall.txt",
                     *(root / "docs" / "source" / doc for doc in (
                         "getting_started.rst", "advanced_features.rst",
                         "running_at_scale.rst"))):
            self.assertNotIn("M7-JAX.git", path.read_text(), path.name)


class JamFactoryTest(unittest.TestCase):
    def test_term_order_and_categories(self):
        from jcm.physics.aerosol.jam import jam_aerosol_physics

        terms = jam_aerosol_physics()
        cats = [t.category for t in terms]
        names = [t.name for t in terms]
        # The ``aerosol`` carry-slot seeder runs first (#640): radiation and
        # the 2M microphysics read that slot, so it must be well-formed before
        # any consumer. Default storage is CARRY (#602 item 3 A/B): the store
        # term owns the cloud-borne carry and runs next. Then the emi_*
        # accumulator reset (which must precede every emitter — the diagnostics
        # dict is threaded back from the previous step), the natural-emission
        # schemes, then the core + processes.
        self.assertEqual(names[0], "aerosol_carry_seeder")
        self.assertEqual(cats[0], "aerosol")
        self.assertEqual(names[1], "jam_cloud_borne_store")
        self.assertEqual(names[2], "reset_emission_fluxes")
        self.assertEqual(
            names[3:6],
            [
                "jam_seasalt_emissions",
                "jam_dms_emissions",
                "jam_dust_emissions",
            ],
        )
        self.assertEqual(
            cats[6:],
            [
                # Physics-side vertical transport (#602 item 2): turbulent
                # mixing of every JAM tracer, then convective mass-flux
                # transport of the interstitial + gas set.
                "tracer_transport",
                "tracer_transport",
                "aerosol_oxidants",
                "aerosol_gas_chemistry",
                "aerosol_microphysics",
                "aerosol_optics",
                "aerosol_activation",
                "aerosol_ice_nucleation",
                "aerosol_sedimentation",
                "aerosol_drydep",
                "aerosol_cloud_borne",
                "aerosol_aqueous_chemistry",
                "aerosol_wetdep",
            ],
        )
        # The reset shares the emitters' category — it is part of that
        # block, not a separate stage.
        self.assertTrue(all(c == "aerosol_emissions" for c in cats[2:6]))

    def test_activation_precedes_deposition(self):
        # wetdep requires activated_fraction, so ARG must come first.
        from jcm.physics.aerosol.jam import jam_aerosol_physics

        cats = [t.category for t in jam_aerosol_physics()]
        self.assertLess(
            cats.index("aerosol_activation"), cats.index("aerosol_wetdep")
        )

    def test_ghosh_variant_threads_through(self):
        from jcm.physics.aerosol.jam import jam_aerosol_physics

        terms = jam_aerosol_physics(arg_variant="ghosh2025")
        arg = next(t for t in terms if t.category == "aerosol_activation")
        self.assertEqual(arg._variant, "ghosh2025")

    def test_unknown_microphysics_raises(self):
        from jcm.physics.aerosol.jam import jam_aerosol_physics

        with self.assertRaises(ValueError):
            jam_aerosol_physics(microphysics="m7")

    def test_nucleation_activation_derives_from_activation_scheme(self):
        """``wetdep_scheme="ham"`` with ``nucleation_activation=None`` (the

        default) composes the WetScavenging term with ``nucleation_
        activation`` following ``activation_scheme`` -- ``ic_scav_nuc``
        always reads whatever activation term was actually composed
        (jax-gcm#1045 review).
        """
        from jcm.physics.aerosol.jam import jam_aerosol_physics
        from jcm.physics.aerosol.jam.wetdep.wetdep_term import WetScavenging

        for scheme in ("ham_arg", "ham_lin_leaitch"):
            terms = jam_aerosol_physics(
                microphysics="m7_placeholder", wetdep_scheme="ham",
                activation_scheme=scheme)
            wetdep = next(t for t in terms if isinstance(t, WetScavenging))
            self.assertEqual(wetdep._nucleation_activation, scheme)

    def test_nucleation_activation_mismatch_with_activation_scheme_raises(self):
        from jcm.physics.aerosol.jam import jam_aerosol_physics

        with self.assertRaisesRegex(ValueError, "match activation_scheme"):
            jam_aerosol_physics(
                microphysics="m7_placeholder", wetdep_scheme="ham",
                activation_scheme="ham_arg",
                nucleation_activation="ham_lin_leaitch")

    def test_activation_parameters_must_match_the_scheme(self):
        """An ``activation`` object of the other scheme's class is refused at
        composition, not at the first step.
        """
        from jcm.physics.aerosol.jam import jam_aerosol_physics
        from jcm.physics.aerosol.jam.activation.arg_term import ArgParameters

        with self.assertRaisesRegex(TypeError, "HamActivationParameters"):
            jam_aerosol_physics(
                microphysics="m7_placeholder", activation_scheme="ham_arg",
                activation=ArgParameters.default())

    def test_wetdep_ham_rejects_cam_arg_activation_scheme(self):
        """``activation_scheme="arg"`` (CAM's own, the default) has no

        ``ncd_activ`` analogue, so it cannot pair with
        ``wetdep_scheme="ham"`` even with ``nucleation_activation`` left
        at its default.
        """
        from jcm.physics.aerosol.jam import jam_aerosol_physics

        with self.assertRaisesRegex(ValueError, "activation_scheme"):
            jam_aerosol_physics(
                microphysics="m7_placeholder", wetdep_scheme="ham")

    def test_nucleation_activation_unused_for_non_ham_wetdep(self):
        """A non-"ham" ``wetdep_scheme`` never consults

        ``nucleation_activation``, so a mismatched explicit value is not an
        error -- it resolves to an inert placeholder on the composed term.
        """
        from jcm.physics.aerosol.jam import jam_aerosol_physics
        from jcm.physics.aerosol.jam.wetdep.wetdep_term import WetScavenging

        terms = jam_aerosol_physics(
            activation_scheme="arg", wetdep_scheme="jcm",
            nucleation_activation="ham_lin_leaitch")
        wetdep = next(t for t in terms if isinstance(t, WetScavenging))
        self.assertEqual(wetdep.scheme, "jcm")
    def test_microphysics_options_unknown_key_raises_naming_core_and_keys(self):
        # PlaceholderMicrophysics.__init__ takes no keyword beyond ``spec``,
        # so every key is unknown for it — the simplest core to exercise the
        # validation with (jax-gcm#1017 task 6).
        from jcm.physics.aerosol.jam import jam_aerosol_physics

        with self.assertRaises(ValueError) as ctx:
            jam_aerosol_physics(
                microphysics="placeholder",
                microphysics_options={"nucleation_scheme": 2},
            )
        message = str(ctx.exception)
        self.assertIn("placeholder", message)
        self.assertIn("nucleation_scheme", message)

    def test_microphysics_options_rejected_with_an_instance_core(self):
        # An already-constructed core has made its own choices (or taken
        # its own defaults); microphysics_options would be ambiguous there,
        # so it is an error rather than a silent no-op.
        from jcm.physics.aerosol.jam import jam_aerosol_physics
        from jcm.physics.aerosol.jam.microphysics.placeholder import (
            PlaceholderMicrophysics,
        )

        with self.assertRaises(ValueError) as ctx:
            jam_aerosol_physics(
                microphysics=PlaceholderMicrophysics(),
                microphysics_options={"anything": 1},
            )
        self.assertIn("microphysics_options", str(ctx.exception))

    def test_microphysics_options_pass_through_to_a_string_named_core(self):
        # A tiny fake core (not the real m7_jax adapter, which needs the
        # optional jcm[m7] extra) exercises the pass-through path: the
        # mapping reaches the core's own constructor, unknown keys still
        # raise, and ``None`` still means "no options" for every untouched
        # core (jax-gcm#1017 task 6, deliverable 2).
        from jcm.physics.aerosol.jam.jam_terms import _MICROPHYSICS, _build_core
        from jcm.physics.aerosol.jam.microphysics.base import ModalMicrophysicsTerm
        from jcm.physics.aerosol.jam.microphysics.mam4_data import MAM4_SPEC

        received = {}

        class _FakeCore(ModalMicrophysicsTerm):
            name = "fake_core_for_options_test"
            spec = MAM4_SPEC

            def __init__(self, spec=None, *, favourite_number=0):
                received["favourite_number"] = favourite_number

            def __call__(self, state, diagnostics, forcing, terrain):
                raise NotImplementedError

        try:
            _MICROPHYSICS["_fake_for_options_test"] = (
                lambda spec, options: _build_core(
                    _FakeCore, spec, options, "_fake_for_options_test"))

            from jcm.physics.aerosol.jam.jam_terms import _resolve_microphysics

            core = _resolve_microphysics(
                "_fake_for_options_test", None, {"favourite_number": 7})
            self.assertIsInstance(core, _FakeCore)
            self.assertEqual(received["favourite_number"], 7)

            with self.assertRaises(ValueError) as ctx:
                _resolve_microphysics(
                    "_fake_for_options_test", None, {"bogus_key": 1})
            message = str(ctx.exception)
            self.assertIn("_fake_for_options_test", message)
            self.assertIn("bogus_key", message)
            self.assertIn("favourite_number", message)
        finally:
            del _MICROPHYSICS["_fake_for_options_test"]

    def test_harness_declares_aerosol_tracers(self):
        from jcm.physics.aerosol.jam import MAM4_SPEC, jam_aerosol_physics, tracer_specs

        # The interstitial set is declared; cloud-borne names never are
        # (the phase lives in the physics carry, #602).
        names = set()
        for t in jam_aerosol_physics():
            names |= {s.name for s in t.required_tracers()}
        self.assertTrue(
            {s.name for s in tracer_specs(MAM4_SPEC)}.issubset(names)
        )
        self.assertFalse(any(n.startswith(("mc_", "nc_")) for n in names))


class EchamPhysicsWiringTest(unittest.TestCase):
    """Constructing the composition runs _validate_ordering across the stack."""

    def test_jam_module_builds_with_2m(self):
        from jcm.physics.echam.echam_terms import echam_physics

        phys = echam_physics(aerosol_module="jam", cloud_scheme="2m")
        cats = [t.category for t in phys.terms]
        names = [t.name for t in phys.terms]
        # No MACv2-SP in the JAM path (#640): the ``aerosol`` slot is owned by
        # JAM's own ``AerosolCarrySeeder`` (category "aerosol"), not MACv2-SP.
        self.assertNotIn("macv2_sp_aerosol", names)
        self.assertIn("aerosol_carry_seeder", names)
        self.assertIn("aerosol", cats)            # the seeder provides "aerosol"
        self.assertIn("aerosol_activation", cats)  # JAM ARG present
        # ARG activation must precede the 2M cloud term that reads it.
        self.assertLess(
            cats.index("aerosol_activation"), cats.index("clouds")
        )
        # The seeder must precede the radiation term that reads ``aerosol``.
        self.assertLess(
            names.index("aerosol_carry_seeder"),
            next(i for i, t in enumerate(phys.terms)
                 if t.category == "radiation"),
        )

    def test_jam_module_rejects_1m(self):
        # JAM's scavenging/resuspension terms read the process-time ledger
        # only the 2M scheme publishes; the combination must fail loudly
        # at compose time rather than silently scavenge nothing.
        from jcm.physics.echam.echam_terms import echam_physics

        with self.assertRaisesRegex(ValueError, "cloud_scheme='2m'"):
            echam_physics(aerosol_module="jam", cloud_scheme="1m")

    def test_default_is_macv2sp_only(self):
        from jcm.physics.echam.echam_terms import echam_physics

        phys = echam_physics()
        cats = [t.category for t in phys.terms]
        self.assertNotIn("aerosol_microphysics", cats)

    def test_unknown_module_raises(self):
        from jcm.physics.echam.echam_terms import echam_physics

        with self.assertRaises(ValueError):
            echam_physics(aerosol_module="bogus")

    def test_jam_ghosh_variant_builds(self):
        from jcm.physics.echam.echam_terms import echam_physics

        phys = echam_physics(
            aerosol_module="jam", cloud_scheme="2m", jam_arg_variant="ghosh2025",
        )
        arg = next(t for t in phys.terms if t.category == "aerosol_activation")
        self.assertEqual(arg._variant, "ghosh2025")


# ---------------------------------------------------------------------------
# 64-bit mode (#770)
# ---------------------------------------------------------------------------

def _trace_float32_physics_under_x64(**physics_kwargs):
    """Trace one ECHAM+JAM physics step, float32 physics with x64 on.

    pySES runs float32 physics under ``jax_enable_x64``, and ``mam4_jax``
    turns the flag on process-wide when it is imported. The parameters are
    then float64 while the state is float32, and a float64 value scattered
    into a float32 operand (``.at[...].set``) is a JAX ``FutureWarning`` today
    and an error in later releases, so every ``FutureWarning`` is raised as an
    error here. Dtype promotion is decided when the step is traced, so
    tracing it with ``jax.eval_shape`` reaches every such site without
    running the physics. The flag is set and restored explicitly, in a
    ``finally``, rather than through ``jax.enable_x64``: the adapter
    ``mam4_jax`` builds sets the process-wide flag itself, which a context
    manager would not undo.
    """
    import warnings

    import jax
    import jax.numpy as jnp
    import numpy as np

    from jcm.forcing import ForcingData
    from jcm.physics_interface import PhysicsState
    from jcm.terrain import TerrainData
    from jcm.utils import get_coords

    previous = bool(jax.config.read("jax_enable_x64"))
    try:
        jax.config.update("jax_enable_x64", True)
        from jcm.model import Model
        from jcm.physics.echam.echam_terms import echam_physics

        coords = get_coords(np.linspace(0, 1, 9), spectral_truncation=21)
        model = Model(coords=coords, time_step=30,
                      terrain=TerrainData.aquaplanet(coords),
                      physics=echam_physics(aerosol_module="jam",
                                            cloud_scheme="2m",
                                            **physics_kwargs))
        physics = model.physics
        nodal = coords.horizontal.nodal_shape
        shape_3d = (coords.nodal_shape[0],) + nodal
        state = PhysicsState.zeros(shape_3d).copy(
            temperature=jnp.full(shape_3d, 288.0),
            normalized_surface_pressure=jnp.ones(nodal),
            tracers={spec.name: jnp.zeros(shape_3d)
                     for spec in physics.required_tracers()},
        )
        forcing = ForcingData.zeros(nodal)
        for term in physics.terms:
            forcing = term.augment_probe_forcing(forcing)

        def cast(tree):
            return jax.tree.map(
                lambda x: x.astype(jnp.float32)
                if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)
                else x, tree)

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            jax.eval_shape(physics.compute_tendencies, cast(state),
                           cast(forcing), cast(model.terrain))
    finally:
        jax.config.update("jax_enable_x64", previous)


def test_jam_package_traces_under_x64_without_mixed_dtype_scatters():
    """The ECHAM+JAM package, placeholder aerosol core, in 64-bit mode."""
    _trace_float32_physics_under_x64()


@pytest.mark.requires_extra("mam4")
def test_mam4_jam_package_traces_under_x64_without_mixed_dtype_scatters():
    """The same with the MAM4-JAX aerosol core, whose import sets x64 itself."""
    import gc

    import jax
    import jax.numpy as jnp

    before = bool(jax.config.read("jax_enable_x64"))
    _trace_float32_physics_under_x64(jam_microphysics="mam4_jax")
    assert bool(jax.config.read("jax_enable_x64")) == before

    # Tracing under x64 turns MAM4-JAX's module-level float64 numpy constants
    # (``data.MMR_TO_VMR`` and the like) into float64 arrays, and JAX keeps
    # that conversion in a weak cache keyed on the numpy array's identity, not
    # on ``jax_enable_x64``. The trace's reference cycles hold those copies
    # until the cyclic GC next runs; while they live, an x64-OFF use of the
    # same constant is handed the float64 copy. That is what the scoped
    # float32 core (``core_dtype="float32"``) does in mam4_jax_test.py, and
    # eagerly it fails inside amicphys with ``RuntimeProgramInputMismatch``
    # (``f32[35]`` expected, ``f64[35]`` given), but only when a collection has
    # not happened to run in between. Collect here, after the helper's frame
    # (and so its model and physics) is gone, instead of leaving the next test
    # to the collector's timing, and check that no float64 copy outlives the
    # trace.
    gc.collect()
    from jcm.physics.aerosol.jam.microphysics import mam4_jax as adapter

    with jax.enable_x64(False):
        assert jnp.asarray(adapter.data.MMR_TO_VMR).dtype == jnp.float32, (
            "a float64 copy of a MAM4-JAX constant outlived the x64 trace")


@pytest.mark.requires_extra("m7")
def test_m7_jam_package_traces_under_x64_without_mixed_dtype_scatters():
    """The ECHAM+JAM package with the M7-JAX aerosol core in 64-bit mode."""
    import gc

    import jax
    import jax.numpy as jnp

    before = bool(jax.config.read("jax_enable_x64"))
    _trace_float32_physics_under_x64(jam_microphysics="m7_jax", jam_cloud_borne=False)
    assert bool(jax.config.read("jax_enable_x64")) == before

    gc.collect()
    from jcm.physics.aerosol.jam.microphysics.m7_jax import M7JaxMicrophysics

    core_f32 = M7JaxMicrophysics(core_dtype="float32")
    with jax.enable_x64(False):
        assert jnp.asarray(core_f32._kappa_growth_flat_np).dtype == jnp.float32


@pytest.mark.parametrize(
    "platform, env_x64, want_x64",
    [
        ("cpu", None, True),     # unset: float64, as on every backend with it
        ("mps", None, False),    # unset on Apple Metal, which has no float64
        ("mps", "1", True),      # an explicit setting always wins
        ("cpu", "0", False),
    ],
)
def test_core_precision_default_follows_the_backend(
        monkeypatch, platform, env_x64, want_x64):
    """An unset ``<PREFIX>_ENABLE_X64`` is float64 except on ``mps``."""
    import jax
    import jax.numpy as jnp

    from jcm.physics.aerosol.jam.microphysics.base import ModalMicrophysicsTerm

    monkeypatch.setenv("JAX_PLATFORMS", platform)
    monkeypatch.delenv("JAM_TEST_ENABLE_X64", raising=False)
    monkeypatch.delenv("JAM_TEST_CORE_DTYPE", raising=False)
    if env_x64 is not None:
        monkeypatch.setenv("JAM_TEST_ENABLE_X64", env_x64)
    before = bool(jax.config.read("jax_enable_x64"))
    try:
        class _Core(ModalMicrophysicsTerm):
            name = "precision_probe"

            def __init__(self):
                self.configure_core_execution(env_prefix="JAM_TEST")

        term = _Core()
        assert term._enable_x64 == want_x64
        assert (term.working_dtype == jnp.float32) == (not want_x64)
    finally:
        jax.config.update("jax_enable_x64", before)


if __name__ == "__main__":
    unittest.main()
