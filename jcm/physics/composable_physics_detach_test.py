"""Tests for detached terms on ``ComposablePhysics`` (``detach_terms``).

A detached term runs forward unchanged; every tendency it returns and every
diagnostic it produces or modifies has zero derivative with respect to its
inputs, while a diagnostic it passes through keeps its identity derivative.
"""

import unittest
from pathlib import Path
from typing import ClassVar
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from jcm.forcing import ForcingData
from jcm.physics.composable_physics import ComposablePhysics
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.speedy.speedy_terms import speedy_physics
from jcm.physics_interface import PhysicsState, PhysicsTendency
from jcm.runners import _build_physics_from_factory, build_physics
from jcm.terrain import TerrainData

SHAPE = (2, 4, 8)
CONFIG_DIR = str(Path(__file__).parents[1] / "config")


class _A(PhysicsTerm):
    """Produces ``a`` from the state (and from the carried ``a`` if present)."""

    name: ClassVar[str] = "toy_a"
    category: ClassVar[str] = "radiation"
    requires: ClassVar[tuple[str, ...]] = ()
    provides: ClassVar[tuple[str, ...]] = ("a",)

    def __init__(self):
        """Hold one parameter."""
        self.k = nnx.Param(jnp.array(0.5))

    def __call__(self, state, diagnostics, forcing, terrain):
        carried = diagnostics.get("a", 0.0)
        a = state.temperature ** 2 + self.k[...] * carried
        return PhysicsTendency.zeros(state.temperature.shape), {**diagnostics, "a": a}


class _B(PhysicsTerm):
    """Reads ``a`` and the state; writes ``b``; passes ``a`` through."""

    name: ClassVar[str] = "toy_b"
    category: ClassVar[str] = "convection"
    requires: ClassVar[tuple[str, ...]] = ("a",)
    provides: ClassVar[tuple[str, ...]] = ("b",)

    def __call__(self, state, diagnostics, forcing, terrain):
        a = diagnostics["a"]
        b = a * state.temperature
        tend = PhysicsTendency.zeros(state.temperature.shape).copy(temperature=b)
        # A nested dict rebuilt around the same leaf, plus a produced entry.
        nested = {"keep": diagnostics["nest"]["keep"], "new": b}
        return tend, {**diagnostics, "b": b, "nest": nested}


class _C(PhysicsTerm):
    """Reads ``a`` and ``b``."""

    name: ClassVar[str] = "toy_c"
    category: ClassVar[str] = "surface"
    requires: ClassVar[tuple[str, ...]] = ("a", "b")
    provides: ClassVar[tuple[str, ...]] = ()

    def __call__(self, state, diagnostics, forcing, terrain):
        tend = PhysicsTendency.zeros(state.temperature.shape).copy(
            u_wind=diagnostics["a"] + diagnostics["b"])
        return tend, diagnostics


class _Init(PhysicsTerm):
    """Seeds a nested diagnostic with a state-dependent leaf."""

    name: ClassVar[str] = "toy_init"
    category: ClassVar[str] = "boundary"
    requires: ClassVar[tuple[str, ...]] = ()
    provides: ClassVar[tuple[str, ...]] = ("nest",)

    def __call__(self, state, diagnostics, forcing, terrain):
        return (PhysicsTendency.zeros(state.temperature.shape),
                {**diagnostics, "nest": {"keep": 3.0 * state.temperature}})


class _Copy(PhysicsTerm):
    """Stores a state leaf and a forcing leaf verbatim under diagnostic keys."""

    name: ClassVar[str] = "toy_copy"
    category: ClassVar[str] = "land"
    requires: ClassVar[tuple[str, ...]] = ()
    provides: ClassVar[tuple[str, ...]] = ("t_copy", "sst_copy")

    def __call__(self, state, diagnostics, forcing, terrain):
        return (PhysicsTendency.zeros(state.temperature.shape),
                {**diagnostics, "t_copy": state.temperature,
                 "sst_copy": forcing.sea_surface_temperature})


def _state():
    t = 250.0 + jax.random.normal(jax.random.PRNGKey(0), SHAPE)
    return PhysicsState.zeros(SHAPE).copy(temperature=t)


def _terrain():
    z = jnp.zeros(SHAPE[1:])
    return TerrainData(
        orog=z, phis0=z, fmask=z, lfluxland=jnp.bool_(False), orostd=z,
        orosig=z, orogam=z, orothe=z, oropic=z, oroval=z)


def _physics(detach=(), vectorize=False, checkpoint=False):
    return ComposablePhysics(
        terms=[_Init(), _A(), _B(), _C()], vectorize_columns=vectorize,
        checkpoint_terms=checkpoint, detach_terms=detach)


def _run(physics, t, prev=None):
    state = _state().copy(temperature=t)
    return physics.compute_tendencies(
        state, ForcingData.zeros(SHAPE[1:]), _terrain(), prev)


def _outputs(physics, t):
    tend, diag = _run(physics, t)
    # Diagnostics are column-flattened on the columns host; compare on the grid.
    grid = t.shape
    return (tend.temperature, tend.u_wind, diag["a"].reshape(grid),
            diag["b"].reshape(grid), diag["nest"]["keep"].reshape(grid))


class TestDetachSemantics(unittest.TestCase):
    """Forward identity and derivative semantics with toy terms."""

    def _check(self, vectorize, checkpoint):
        t = _state().temperature
        v = jnp.ones_like(t)
        plain = _physics((), vectorize, checkpoint)
        cut = _physics(("toy_b",), vectorize, checkpoint)

        # Forward values are bit-identical.
        for x, y in zip(_outputs(plain, t), _outputs(cut, t), strict=True):
            np.testing.assert_array_equal(x, y)

        _, tan_plain = jax.jvp(lambda x: _outputs(plain, x), (t,), (v,))
        _, tan = jax.jvp(lambda x: _outputs(cut, x), (t,), (v,))
        d_tend_t, d_tend_u, d_a, d_b, d_keep = tan
        # B's tendency and diagnostic b: zero derivative.
        np.testing.assert_array_equal(d_tend_t, 0.0)
        np.testing.assert_array_equal(d_b, 0.0)
        # a (passed through B) keeps A's derivative; so does the nested
        # pass-through leaf, whose container B rebuilt.
        np.testing.assert_allclose(d_a, 2.0 * t, rtol=1e-6)
        np.testing.assert_allclose(d_keep, 3.0, rtol=1e-6)
        # C sees d(a) but not d(b).
        np.testing.assert_allclose(d_tend_u, 2.0 * t, rtol=1e-6)
        # The undetached composition does carry the b paths.
        self.assertGreater(float(jnp.max(jnp.abs(tan_plain[0]))), 1.0)

        # Reverse mode agrees with forward mode (directional derivative).
        g = jax.grad(lambda x: jnp.sum(_outputs(cut, x)[1]))(t)
        np.testing.assert_allclose(g, 2.0 * t, rtol=1e-6)
        np.testing.assert_allclose(jnp.sum(g * v), jnp.sum(d_tend_u), rtol=1e-5)

    def test_parameter_of_a_detached_term_has_no_derivative(self):
        """A traced value bound into a detached term's ``nnx.Param`` is cut too."""
        from jcm.sensitivity import split_parameters

        t = _state().temperature
        _, carry = _run(_physics(), t)

        def outputs(k, detach):
            binding = split_parameters(_physics(detach))
            values = {**binding.values,
                      "toy_a": {**binding.values["toy_a"], "k": k}}
            tend, diag = _run(binding.bind(values), t, prev=carry)
            return tend.u_wind, diag["a"]

        k = jnp.array(0.5)
        for detach, live in (((), True), (("toy_a",), False)):
            value, tangent = jax.jvp(
                lambda x, d=detach: outputs(x, d), (k,), (jnp.ones_like(k),))
            grad = jax.grad(lambda x, d=detach: jnp.sum(outputs(x, d)[0]))(k)
            for x, y in zip(value, outputs(k, ()), strict=True):
                np.testing.assert_array_equal(x, y)
            if live:
                self.assertGreater(float(jnp.max(jnp.abs(tangent[1]))), 1.0)
                self.assertGreater(abs(float(grad)), 1.0)
            else:
                for leaf in tangent:
                    np.testing.assert_array_equal(leaf, 0.0)
                self.assertEqual(float(grad), 0.0)

    def test_columns_host(self):
        self._check(vectorize=True, checkpoint=False)

    def test_grid_host(self):
        self._check(vectorize=False, checkpoint=False)

    def test_checkpoint_on_gives_same_derivatives(self):
        self._check(vectorize=True, checkpoint=True)
        self._check(vectorize=False, checkpoint=True)

    def test_undetached_terms_unaffected_by_checkpoint_choice(self):
        t = _state().temperature
        v = jnp.ones_like(t)
        out = []
        for ckpt in (False, True):
            p = _physics(("toy_b",), True, ckpt)
            out.append(jax.jvp(lambda x, p=p: _outputs(p, x), (t,), (v,))[1])
        for x, y in zip(*out, strict=True):
            np.testing.assert_allclose(x, y, rtol=1e-6)

    def test_jit_matches_eager(self):
        t = _state().temperature
        cut = _physics(("toy_b",), True)
        v = jnp.ones_like(t)
        eager = jax.jvp(lambda x: _outputs(cut, x), (t,), (v,))
        jitted = jax.jit(
            lambda x, w: jax.jvp(lambda y: _outputs(cut, y), (x,), (w,)))(t, v)
        for x, y in zip(jax.tree_util.tree_leaves(eager),
                        jax.tree_util.tree_leaves(jitted), strict=True):
            np.testing.assert_allclose(x, y, rtol=1e-5)

    def test_reverse_through_two_chained_calls_matches_forward(self):
        t = _state().temperature
        v = jax.random.normal(jax.random.PRNGKey(3), t.shape)
        for vectorize in (True, False):
            cut = _physics(("toy_b",), vectorize)

            def loss(x, cut=cut):
                _, d1 = _run(cut, x)
                tend2, _ = _run(cut, x, prev=d1)
                return jnp.sum(tend2.u_wind)

            g = jax.grad(loss)(t)
            self.assertTrue(bool(jnp.all(jnp.isfinite(g))))
            fwd = jax.jvp(loss, (t,), (v,))[1]
            np.testing.assert_allclose(jnp.sum(g * v), fwd, rtol=1e-4)
            # a2 = T^2 + 0.5 a1: the first call's a, carried through the
            # detached B, keeps its derivative into the second call.
            np.testing.assert_allclose(g, 2.0 * t * 1.5, rtol=1e-5)


class TestDetachedInputCopies(unittest.TestCase):
    """An input stored verbatim under a diagnostic key is a produced diagnostic."""

    def _derivatives(self, detach):
        physics = ComposablePhysics(
            terms=[_Copy()], vectorize_columns=False, detach_terms=detach)
        t = _state().temperature
        sst = jnp.full(SHAPE[1:], 290.0)

        def f(temperature, sea_surface_temperature):
            forcing = ForcingData.zeros(SHAPE[1:])
            forcing = forcing.copy(sea_surface_temperature=sea_surface_temperature)
            _, diag = physics.compute_tendencies(
                _state().copy(temperature=temperature), forcing, _terrain(), None)
            return diag["t_copy"], diag["sst_copy"]

        return jax.jvp(f, (t, sst), (jnp.ones_like(t), jnp.ones_like(sst)))[1]

    def test_copied_state_and_forcing_leaves_have_zero_derivative_when_detached(self):
        d_t, d_sst = self._derivatives(("toy_copy",))
        np.testing.assert_array_equal(d_t, 0.0)
        np.testing.assert_array_equal(d_sst, 0.0)

    def test_the_same_copies_keep_their_derivative_when_not_detached(self):
        d_t, d_sst = self._derivatives(())
        np.testing.assert_array_equal(d_t, 1.0)
        np.testing.assert_array_equal(d_sst, 1.0)


class TestDerivedCompositionsCarryTheCoordinateCache(unittest.TestCase):
    """A derived composition keeps the source's cached column shardings."""

    def test_copies_carry_the_cached_shardings(self):
        source = _physics()
        source._column_state_sharding = "state-sharding"
        source._column_surface_sharding = "surface-sharding"
        for derived in (source.with_detached_terms("toy_b"),
                        source.remove("surface"),
                        source.replace("surface", _C())):
            self.assertEqual(derived._column_state_sharding, "state-sharding")
            self.assertEqual(derived._column_surface_sharding, "surface-sharding")

    def test_speedy_cache_attributes_survive_a_detached_copy(self):
        physics = speedy_physics()
        physics.cache_coords(get_speedy_coords(layers=8, spectral_truncation=21))
        derived = physics.with_detached_terms(physics.terms[0].name)
        self.assertEqual(derived._column_state_sharding,
                         physics._column_state_sharding)
        self.assertEqual(derived._column_surface_sharding,
                         physics._column_surface_sharding)


class TestDetachValidationAndOperators(unittest.TestCase):
    """Constructor validation, copies, and the composition operators."""

    def test_unknown_name_raises_listing_valid_names(self):
        with self.assertRaises(ValueError) as cm:
            _physics(("nope",))
        self.assertIn("nope", str(cm.exception))
        for valid in ("toy_a", "toy_b", "toy_c"):
            self.assertIn(valid, str(cm.exception))

    def test_with_detached_terms_returns_copy(self):
        base = _physics(("toy_a",))
        new = base.with_detached_terms("toy_b")
        self.assertEqual(base.detach_terms, ("toy_a",))
        self.assertEqual(new.detach_terms, ("toy_a", "toy_b"))
        self.assertIsNot(new, base)
        self.assertEqual(len(new.terms), len(base.terms))
        with self.assertRaises(ValueError):
            base.with_detached_terms("missing")
        self.assertEqual(base.detach_terms, ("toy_a",))

    def test_remove_drops_name(self):
        # Removing the last term (surface) drops only its own name.
        p = _physics(("toy_b", "toy_c"))
        self.assertEqual(p.remove("surface").detach_terms, ("toy_b",))
        self.assertEqual(p.detach_terms, ("toy_b", "toy_c"))
        # No term removed: nothing dropped.
        self.assertEqual(p.remove("nonexistent").detach_terms, ("toy_b", "toy_c"))
        q = ComposablePhysics(terms=[_Init(), _A(), _B()],
                              detach_terms=("toy_a", "toy_b"))
        self.assertEqual(q.remove("convection").detach_terms, ("toy_a",))

    def test_replace_keeps_name_only_for_same_named_term(self):
        class _B2(_B):
            name: ClassVar[str] = "toy_b2"

        p = _physics(("toy_b",))
        self.assertEqual(p.replace("convection", _B()).detach_terms, ("toy_b",))
        self.assertEqual(p.replace("convection", _B2()).detach_terms, ())
        self.assertEqual(p.replace("surface", _C()).detach_terms, ("toy_b",))

    def test_add_unions_detached_names(self):
        left = ComposablePhysics(terms=[_Init(), _A()], detach_terms=("toy_a",))
        right = ComposablePhysics(terms=[_Init(), _A(), _B()],
                                  detach_terms=("toy_b",))
        self.assertEqual((left + right).detach_terms, ("toy_a", "toy_b"))
        self.assertEqual((right + left).detach_terms, ("toy_b", "toy_a"))
        # A bare term on one side, a composition on the other.
        self.assertEqual((_Init() + ComposablePhysics(
            terms=[_A()], detach_terms=("toy_a",))).detach_terms, ("toy_a",))
        self.assertEqual((left + _B()).detach_terms, ("toy_a",))

    def test_default_is_empty_and_a_name_detaches_every_term_carrying_it(self):
        self.assertEqual(_physics().detach_terms, ())
        twin = ComposablePhysics(terms=[_Init(), _A(), _A(), _B(), _C()],
                                 detach_terms=("toy_a",))
        t = _state().temperature
        _, tan = jax.jvp(lambda x: _outputs(twin, x), (t,), (jnp.ones_like(t),))
        # Both A twins are detached: `a` has no derivative at all.
        np.testing.assert_array_equal(tan[2], 0.0)


class TestDetachSpeedy(unittest.TestCase):
    """The same contract on the real SPEEDY term list (3-D host)."""

    @classmethod
    def setUpClass(cls):
        cls.coords = get_speedy_coords(layers=8, spectral_truncation=21)
        nodal = cls.coords.horizontal.nodal_shape
        nlev = cls.coords.nodal_shape[0]
        shape = (nlev,) + nodal
        keys = jax.random.split(jax.random.PRNGKey(42), 6)
        cls.state = PhysicsState(
            u_wind=5.0 * jax.random.normal(keys[0], shape),
            v_wind=5.0 * jax.random.normal(keys[1], shape),
            temperature=250.0 + 20.0 * jax.random.normal(keys[2], shape),
            specific_humidity=jnp.abs(3e-3 * jax.random.normal(keys[3], shape)),
            geopotential=jnp.broadcast_to(
                jnp.linspace(50000, 0, nlev)[:, None, None], shape),
            normalized_surface_pressure=1.0 + 0.01 * jax.random.normal(
                keys[4], nodal),
        )
        cls.forcing = ForcingData.zeros(nodal)
        cls.terrain = TerrainData.aquaplanet(cls.coords)

    def _physics(self, detach=()):
        p = speedy_physics(detach_terms=detach)
        p.cache_coords(self.coords)
        return p

    def _run(self, p, t):
        s = self.state.copy(temperature=t)
        return p.compute_tendencies(s, self.forcing, self.terrain)

    def test_forward_bit_identical(self):
        plain = self._run(self._physics(), self.state.temperature)
        cut = self._run(
            self._physics(("speedy_convection", "speedy_clouds")),
            self.state.temperature)
        for x, y in zip(jax.tree_util.tree_leaves(plain),
                        jax.tree_util.tree_leaves(cut), strict=True):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    def test_detaching_every_term_zeroes_tendency_derivative(self):
        names = tuple(t.name for t in speedy_physics().terms)
        p = self._physics(names)
        t = self.state.temperature
        _, tan = jax.jvp(lambda x: self._run(p, x)[0].temperature, (t,),
                         (jnp.ones_like(t),))
        np.testing.assert_array_equal(np.asarray(tan), 0.0)

    def test_partial_detach_gradient_is_finite(self):
        p = self._physics(("speedy_convection",))
        t = self.state.temperature
        g = jax.grad(lambda x: jnp.sum(self._run(p, x)[0].temperature ** 2))(t)
        self.assertTrue(bool(jnp.all(jnp.isfinite(g))))


class TestDetachHydra(unittest.TestCase):
    """``physics.detach_terms`` reaches the built composition."""

    def _compose(self, overrides):
        with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
            return compose(config_name="config", overrides=overrides)

    def test_term_list_physics(self):
        base = ["physics=speedy"]
        self.assertEqual(build_physics(self._compose(base)).detach_terms, ())
        cfg = self._compose(base + ["+physics.detach_terms=[speedy_convection]"])
        self.assertEqual(
            build_physics(cfg).detach_terms, ("speedy_convection",))

    def test_unknown_name_in_config_raises(self):
        cfg = self._compose(["physics=speedy", "+physics.detach_terms=[nope]"])
        with self.assertRaises(ValueError):
            build_physics(cfg)

    def test_factory_physics(self):
        cfg = OmegaConf.create(
            {"builder": "speedy", "detach_terms": ["speedy_clouds"]})
        with mock.patch("jcm.runners._physics_factories",
                        return_value={"speedy": speedy_physics}):
            physics = _build_physics_from_factory(cfg)
        self.assertEqual(physics.detach_terms, ("speedy_clouds",))


if __name__ == "__main__":
    unittest.main()
