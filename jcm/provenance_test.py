"""Tests for run provenance capture (#591, #732)."""
import dataclasses
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

from jcm import provenance


class ProbeCodeTest(unittest.TestCase):
    def test_jcm_probed_with_git_state(self):
        code = provenance.probe_code()
        self.assertIn("jcm", code)
        entry = code["jcm"]
        self.assertTrue(Path(entry["path"]).is_dir())
        # This test runs from a git worktree, so the git triple must be
        # present and well-formed.
        self.assertRegex(entry["sha"], r"^[0-9a-f]{40}$")
        self.assertIsInstance(entry["dirty"], bool)
        if entry["dirty"]:
            self.assertRegex(entry["dirty_diff_sha"], r"^[0-9a-f]{12}$")

    def test_version_libs_recorded(self):
        code = provenance.probe_code()
        self.assertIn("jax", code)
        self.assertIn("version", code["jax"])


def _git_repo(root: Path, *, tracked: dict[str, bytes]) -> Path:
    """Create a real git repo at *root* with one commit of *tracked* files.

    Independent of the user's global git config: identity is passed with
    ``-c``, signing and hooks are off, and ``GIT_CONFIG_GLOBAL`` /
    ``GIT_CONFIG_SYSTEM`` point at ``/dev/null`` for the child processes.
    """
    import subprocess

    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull,
           "GIT_CONFIG_SYSTEM": os.devnull}
    base = ["git", "-C", str(root), "-c", "user.name=t",
            "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
            "-c", "core.hooksPath=" + os.devnull]
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True,
                   env=env)
    for name, data in tracked.items():
        (root / name).write_bytes(data)
    subprocess.run([*base, "add", "-A"], check=True, env=env)
    subprocess.run([*base, "commit", "-q", "-m", "init"], check=True,
                   env=env)
    return root


class _FakeModule:
    """A stand-in for an imported library living in a temporary repo."""

    def __init__(self, root: Path):
        self.__file__ = str(root / "__init__.py")


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
class GitProbeRobustnessTest(unittest.TestCase):
    """A provenance probe must never stop a run (#1237 B1)."""

    # Not valid UTF-8 anywhere: a lone 0xff/0x80 and a NUL-laden PDF-ish blob.
    BINARY_V1 = b"%PDF-1.4\n\xff\xfe\x80\x81\x00\x01"
    BINARY_V2 = b"%PDF-1.4\n\xff\xfe\x80\x81\x00\x02\xc3\x28"

    def _probe(self, root: Path) -> dict:
        with mock.patch.dict("sys.modules", {"jcm": _FakeModule(root)}):
            return provenance.probe_code()["jcm"]

    def test_modified_tracked_binary_file_is_dirty_not_fatal(self):
        with tempfile.TemporaryDirectory() as d:
            repo = _git_repo(Path(d) / "repo", tracked={
                "__init__.py": b"", "doc.pdf": self.BINARY_V1})
            clean = self._probe(repo)
            self.assertIs(clean["dirty"], False)
            self.assertNotIn("dirty_diff_sha", clean)

            (repo / "doc.pdf").write_bytes(self.BINARY_V2)
            dirty = self._probe(repo)
            self.assertIs(dirty["dirty"], True)
            self.assertRegex(dirty["dirty_diff_sha"], r"^[0-9a-f]{12}$")
            # Stable: the same dirty tree fingerprints identically.
            self.assertEqual(self._probe(repo)["dirty_diff_sha"],
                             dirty["dirty_diff_sha"])

            # And the whole record is produced and serialisable.
            with mock.patch.dict("sys.modules",
                                 {"jcm": _FakeModule(repo)}):
                attrs = provenance.attrs()
            self.assertTrue(json.loads(attrs["jcm_prov_code"])["jcm"]["dirty"])

    def test_git_diff_bytes_with_invalid_utf8_are_hashed_not_decoded(self):
        with tempfile.TemporaryDirectory() as d:
            repo = _git_repo(Path(d) / "repo", tracked={
                "__init__.py": b"", "latin1.txt": b"caf\xe9\n"})
            (repo / "latin1.txt").write_bytes(b"caf\xe9 au lait\xff\n")
            # The text wrapper survives undecodable bytes ...
            self.assertIsInstance(
                provenance._git(str(repo), "diff", "HEAD"), str)
            # ... and the fingerprint is over the raw bytes.
            raw = provenance._git_bytes(
                str(repo), "diff", "--no-ext-diff", "--no-textconv", "HEAD")
            self.assertEqual(
                self._probe(repo)["dirty_diff_sha"],
                hashlib.sha256(raw).hexdigest()[:12])

    def test_two_different_dirty_trees_fingerprint_differently(self):
        with tempfile.TemporaryDirectory() as d:
            repo = _git_repo(Path(d) / "repo", tracked={
                "__init__.py": b"", "doc.pdf": self.BINARY_V1})
            (repo / "doc.pdf").write_bytes(self.BINARY_V2)
            a = self._probe(repo)["dirty_diff_sha"]
            (repo / "doc.pdf").write_bytes(self.BINARY_V2 + b"\x00")
            b = self._probe(repo)["dirty_diff_sha"]
        self.assertNotEqual(a, b)

    def test_git_failure_is_unknown_not_clean(self):
        with tempfile.TemporaryDirectory() as d:
            repo = _git_repo(Path(d) / "repo", tracked={"__init__.py": b""})
            real = provenance._git_bytes

            def failing_status(path, *args):
                return None if args[:1] == ("status",) else real(path, *args)

            with mock.patch.object(provenance, "_git_bytes", failing_status):
                entry = self._probe(repo)
        self.assertEqual(entry["dirty"], "unknown")

    def test_summary_marks_an_unknown_tree_as_neither_clean_nor_dirty(self):
        sha = "0123456789abcdef"
        for dirty, tail in ((True, "+dirty"), (False, ""), ("unknown", "+dirty?")):
            code = {"jcm": {"sha": sha, "dirty": dirty}}
            with mock.patch.object(provenance, "probe_code", return_value=code):
                self.assertTrue(provenance.summary().startswith(
                    f"jcm={sha[:8]}{tail};"), dirty)

    def test_failed_diff_is_recorded_in_the_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            repo = _git_repo(Path(d) / "repo", tracked={
                "__init__.py": b"", "a.txt": b"1\n"})
            (repo / "a.txt").write_bytes(b"2\n")
            real = provenance._git_bytes

            def failing_diff(path, *args):
                return None if args[:1] == ("diff",) else real(path, *args)

            with mock.patch.object(provenance, "_git_bytes", failing_diff):
                entry = self._probe(repo)
        self.assertIs(entry["dirty"], True)
        self.assertEqual(entry["dirty_diff_sha"], "<probe failed: git diff>")

    def test_git_subprocess_errors_return_none(self):
        import subprocess

        for exc in (OSError("no git"), subprocess.TimeoutExpired("git", 10),
                    ValueError("embedded null byte")):
            with mock.patch.object(subprocess, "run", side_effect=exc):
                self.assertIsNone(provenance._git(".", "status"))

    def test_repo_without_commits_does_not_break_summary(self):
        # ``rev-parse HEAD`` fails in a freshly initialised repo, so the
        # entry carries ``sha: None``; the log line must still format.
        import subprocess

        with tempfile.TemporaryDirectory() as d:
            repo = Path(d) / "repo"
            repo.mkdir()
            (repo / "__init__.py").write_text("")
            subprocess.run(["git", "-C", str(repo), "init", "-q"],
                           check=True)
            with mock.patch.dict("sys.modules", {"jcm": _FakeModule(repo)}):
                self.assertIsInstance(provenance.summary(), str)

    def test_a_failing_library_probe_leaves_a_marker(self):
        with mock.patch.object(provenance, "_probe_library",
                               side_effect=OSError("boom")):
            code = provenance.probe_code()
        self.assertEqual(code["jcm"],
                         {"probe_error": "<probe failed: OSError>"})

    def test_broken_distribution_metadata_leaves_a_marker(self):
        from importlib import metadata

        with mock.patch.object(metadata, "version",
                               side_effect=UnicodeDecodeError(
                                   "utf-8", b"\xff", 0, 1, "bad")):
            code = provenance.probe_code()
        self.assertEqual(code["jax"]["version"],
                         "<probe failed: UnicodeDecodeError>")

    def test_programmer_errors_are_not_swallowed(self):
        with mock.patch.object(provenance, "_probe_library",
                               side_effect=TypeError("bug")):
            with self.assertRaises(TypeError):
                provenance.probe_code()


class ProbeEnvironmentFailureTest(unittest.TestCase):
    def test_getuser_failure_is_a_marker_not_an_exception(self):
        # A container whose uid has no passwd entry.
        with mock.patch.object(provenance.getpass, "getuser",
                               side_effect=KeyError("uid not found")):
            env = provenance.probe_environment()
        self.assertEqual(env["user"], "<probe failed: KeyError>")
        self.assertIn(env["jax_enable_x64"], (True, False))

    def test_device_enumeration_failure_is_a_marker(self):
        import jax

        with mock.patch.object(jax, "devices",
                               side_effect=RuntimeError("no backend")):
            env = provenance.probe_environment()
        self.assertEqual(env["platform"], "<probe failed: RuntimeError>")
        self.assertIsNone(env["device_count"])


class DescribeInputFailureTest(unittest.TestCase):
    def test_unreadable_content_keeps_the_stat_descriptor(self):
        with tempfile.NamedTemporaryFile(suffix=".nc") as f:
            f.write(b"x")
            f.flush()
            with mock.patch("builtins.open", side_effect=PermissionError):
                d = provenance.describe_input(f.name, force_hash=True)
        self.assertEqual(d["size"], 1)
        self.assertNotIn("sha256", d)
        self.assertEqual(d["sha256_error"], "<probe failed: PermissionError>")

    def test_path_with_embedded_nul_is_missing(self):
        self.assertTrue(provenance.describe_input("a\0b")["missing"])

    def test_unrepresentable_leaf_is_described(self):
        class Bad:
            def __repr__(self):
                raise RuntimeError("no repr")

        self.assertIn("unrepresentable", provenance._stable_repr(Bad()))


class ProbeEnvironmentTest(unittest.TestCase):
    def test_environment_fields(self):
        env = provenance.probe_environment()
        self.assertIn(env["jax_enable_x64"], (True, False))
        self.assertGreaterEqual(env["device_count"], 1)
        self.assertTrue(env["hostname"])
        self.assertIn("platform", env)

    def test_every_aerosol_core_precision_variable_is_recorded(self):
        # Each JAM core reads only its own variable, so the record must name
        # both cores' for a run's precision to be recoverable from it.
        flags = {"MAM4_JAX_ENABLE_X64": "0", "M7_JAX_ENABLE_X64": "0",
                 "M7_JAX_CORE_DTYPE": "float32"}
        with mock.patch.dict(os.environ, flags):
            env = provenance.probe_environment()
        self.assertEqual({k: env["env"].get(k) for k in flags}, flags)


class DescribeInputTest(unittest.TestCase):
    def test_size_mtime_default_and_hash_opt_in(self):
        with tempfile.NamedTemporaryFile(suffix=".nc") as f:
            f.write(b"hello provenance")
            f.flush()
            d = provenance.describe_input(f.name)
            self.assertEqual(d["size"], 16)
            self.assertIn("mtime", d)
            self.assertNotIn("sha256", d)
            try:
                os.environ["JCM_HASH_INPUTS"] = "1"
                d = provenance.describe_input(f.name)
            finally:
                os.environ.pop("JCM_HASH_INPUTS", None)
            self.assertEqual(
                d["sha256"],
                hashlib.sha256(b"hello provenance").hexdigest())

    def test_missing_file_flagged(self):
        d = provenance.describe_input("/nonexistent/never.nc")
        self.assertTrue(d["missing"])

    def test_force_hash_hashes_without_the_env_switch(self):
        """#937: ``force_hash=True`` hashes regardless of JCM_HASH_INPUTS.

        Used for the ``init=from_state`` donor state, whose content digest
        must always be recorded — unlike every other input, which stays
        size+mtime unless the user opts in.
        """
        env = {k: v for k, v in os.environ.items()
               if k != "JCM_HASH_INPUTS"}
        with mock.patch.dict(os.environ, env, clear=True):
            with tempfile.NamedTemporaryFile(suffix=".ckpt") as f:
                f.write(b"a donor state")
                f.flush()
                d = provenance.describe_input(f.name, force_hash=True)
        self.assertEqual(d["sha256"],
                         hashlib.sha256(b"a donor state").hexdigest())


class RegistryAndHashTest(unittest.TestCase):
    def setUp(self):
        provenance.start_run()

    def test_record_input_dedup_and_missing_skipped(self):
        provenance.record_input("/nonexistent/never.nc")
        with tempfile.NamedTemporaryFile(suffix=".nc") as f:
            f.write(b"x")
            f.flush()
            provenance.record_input(f.name)
            provenance.record_input("hf://bundles/x.nc", f.name)
            prov = provenance.collect()
        self.assertEqual(len(prov["inputs"]), 1)
        entry = next(iter(prov["inputs"].values()))
        self.assertEqual(entry["requested"], "hf://bundles/x.nc")

    def test_record_input_force_hash_without_env_switch(self):
        """#937: ``force_hash=True`` records a sha256 with no env switch set.

        Every other input recorded without ``force_hash`` stays size+mtime
        only — hashing stays opt-in for the general case (JAM's multi-GB
        boundary files), and this one input's digest does not leak into it.
        """
        env = {k: v for k, v in os.environ.items()
               if k != "JCM_HASH_INPUTS"}
        with mock.patch.dict(os.environ, env, clear=True):
            with tempfile.NamedTemporaryFile(suffix=".ckpt") as forced, \
                 tempfile.NamedTemporaryFile(suffix=".nc") as plain:
                forced.write(b"donor state content")
                forced.flush()
                plain.write(b"a boundary file")
                plain.flush()
                provenance.record_input(forced.name, force_hash=True)
                provenance.record_input(plain.name)
                prov = provenance.collect()
        self.assertEqual(prov["inputs"][forced.name]["sha256"],
                         hashlib.sha256(b"donor state content").hexdigest())
        self.assertNotIn("sha256", prov["inputs"][plain.name])

    def test_force_hash_preserves_the_requested_source_uri(self):
        """A second, hashed ``record_input`` call must not drop ``requested``.

        ``runners._preflight_from_state_init`` (#937, #1112) calls
        ``record_input`` with ``force_hash=True`` on a path
        ``_resolve_data_path`` already recorded unhashed moments earlier
        (as it resolved ``init.file``). For an ``hf://``/``pkg://`` donor
        that first call recorded the source URI as ``requested``; the
        hashed call must pass it through too, not just the resolved local
        path (caught by Codex review on the PR closing #937) — otherwise a
        remotely fetched donor's URI silently disappears from the
        provenance record.
        """
        with tempfile.NamedTemporaryFile(suffix=".ckpt") as f:
            f.write(b"donor state content")
            f.flush()
            provenance.record_input(f.name)          # unhashed, as the
            provenance.record_input(                 # resolver would do
                "hf://bundles/donor.ckpt", f.name, force_hash=True)
            entry = provenance.collect()["inputs"][f.name]
        self.assertEqual(entry["requested"], "hf://bundles/donor.ckpt")
        self.assertEqual(entry["sha256"],
                         hashlib.sha256(b"donor state content").hexdigest())

    def test_hash_survives_a_later_unhashed_record_of_the_same_path(self):
        """#1112 (Codex P1 fix): a recorded digest must not get downgraded.

        ``init.file`` is resolved more than once per process: once in
        ``runners._preflight_from_state_init`` (which force-hashes it) and
        again inside ``_state_from_file`` (whose own ``_resolve_data_path``
        call records it, unhashed, as every resolve does). Without this
        guard the second, unhashed call would clobber the first call's
        sha256 — silently dropping the digest ``run_hash`` depends on, and
        reintroducing it would mean hashing the same (possibly GB-scale)
        file twice per run for nothing.
        """
        with tempfile.NamedTemporaryFile(suffix=".ckpt") as f:
            f.write(b"donor state content")
            f.flush()
            provenance.record_input(f.name, force_hash=True)
            provenance.record_input(f.name)   # unhashed re-record
            entry = provenance.collect()["inputs"][f.name]
        self.assertEqual(entry["sha256"],
                         hashlib.sha256(b"donor state content").hexdigest())

    def test_run_hash_stable_and_input_sensitive(self):
        h0 = provenance.collect()["run_hash"]
        self.assertEqual(provenance.collect()["run_hash"], h0)
        self.assertRegex(h0, r"^[0-9a-f]{12}$")
        with tempfile.NamedTemporaryFile(suffix=".nc") as f:
            f.write(b"data")
            f.flush()
            provenance.record_input(f.name)
            self.assertNotEqual(provenance.collect()["run_hash"], h0)

    def test_facts_reach_attrs_and_summary(self):
        provenance.record_fact("ozone_source", "prescribed:/x/ozone.nc")
        attrs = provenance.attrs()
        self.assertEqual(attrs["jcm_prov_ozone_source"],
                         "prescribed:/x/ozone.nc")
        self.assertIn("ozone=prescribed:/x/ozone.nc", provenance.summary())

    def test_mirror_revision_is_recorded_and_hashed(self):
        from unittest import mock

        from jcm.data import remote
        env = {k: v for k, v in os.environ.items()
               if k != remote.REVISION_ENV}
        with mock.patch.dict(os.environ, env, clear=True):
            provenance.start_run()
            attrs = provenance.attrs()
            pinned_hash = provenance.collect()["run_hash"]
        self.assertEqual(attrs["jcm_prov_data_mirror_revision"],
                         remote.MIRROR_REVISION)
        self.assertEqual(attrs["jcm_prov_data_mirror_revision_source"],
                         "pinned")
        remote._FROZEN = None                        # a new process
        with mock.patch.dict(os.environ, {remote.REVISION_ENV: "1" * 40}):
            other = provenance.collect()
        self.assertEqual(other["facts"]["data_mirror_revision_source"], "env")
        self.assertNotEqual(other["run_hash"], pinned_hash)

    def test_attrs_are_netcdf_safe_strings(self):
        attrs = provenance.attrs()
        for key, value in attrs.items():
            self.assertTrue(key.startswith("jcm_prov_"), key)
            self.assertIsInstance(value, str)
        # created (run start) and written (output time) bracket the run.
        self.assertIn("jcm_prov_created", attrs)
        self.assertIn("jcm_prov_written", attrs)
        # nested parts round-trip through JSON
        self.assertIn("jcm", json.loads(attrs["jcm_prov_code"]))

    def test_config_hashed_into_attrs_and_sidecar(self):
        from omegaconf import OmegaConf
        provenance.start_run(OmegaConf.create({"run": {"total_time": 10}}))
        attrs = provenance.attrs()
        self.assertRegex(attrs["jcm_prov_config_sha"], r"^[0-9a-f]{12}$")
        with tempfile.TemporaryDirectory() as d:
            sidecar = provenance.write_sidecar(Path(d) / "out.nc")
            self.assertEqual(sidecar.name, "out.nc.provenance.json")
            full = json.loads(sidecar.read_text())
            self.assertIn("total_time: 10", full["config_yaml"])
            self.assertEqual(full["run_hash"], attrs["jcm_prov_run_hash"])


class SavePredictionsAttachesTest(unittest.TestCase):
    def test_netcdf_attrs_and_sidecar_written(self):
        import xarray as xr

        from jcm.runners import save_predictions

        class _Preds:
            def to_xarray(self):
                return xr.Dataset({"t": ("x", [1.0])})

        provenance.start_run()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run.nc"
            save_predictions(_Preds(), out)
            with xr.open_dataset(out) as ds:
                self.assertIn("jcm_prov_run_hash", ds.attrs)
                self.assertIn("jcm_prov_code", ds.attrs)
            sidecar = Path(d) / "run.nc.provenance.json"
            self.assertTrue(sidecar.exists())
            self.assertEqual(json.loads(sidecar.read_text())["run_hash"],
                             ds.attrs["jcm_prov_run_hash"])


class ResolveDataPathRecordsTest(unittest.TestCase):
    def test_resolver_feeds_the_registry(self):
        from jcm.runners import _resolve_data_path
        provenance.start_run()
        with tempfile.NamedTemporaryFile(suffix=".nc") as f:
            f.write(b"terrain")
            f.flush()
            out = _resolve_data_path(f.name)
            self.assertEqual(out, f.name)
            self.assertIn(f.name, provenance.collect()["inputs"])
        # non-file strings pass through without registering
        provenance.start_run()
        _resolve_data_path("auto")
        self.assertEqual(provenance.collect()["inputs"], {})


@dataclasses.dataclass
class _FakeParamBlock:
    """Stands in for a scheme's parameter struct: named fields."""

    order: int = 2


class DescribeLeafTest(unittest.TestCase):
    def test_scalars_pass_through(self):
        self.assertIsNone(provenance._describe_leaf(None))
        self.assertIs(provenance._describe_leaf(True), True)
        self.assertEqual(provenance._describe_leaf("cubic"), "cubic")

    def test_array_by_value_under_the_cap_and_hashed_over_it(self):
        import jax.numpy as jnp

        small = provenance._describe_leaf(jnp.arange(5.0))
        self.assertEqual(small["values"], [0.0, 1.0, 2.0, 3.0, 4.0])
        # Shape and dtype ride along with the values, so a (2, 3) is not
        # confusable with a (3, 2), nor float32 with float64.
        self.assertEqual(small["shape"], [5])
        self.assertEqual(small["dtype"], "float32")
        n = provenance._PARAM_ARRAY_MAX_ELEMS + 1
        big = provenance._describe_leaf(jnp.arange(float(n)))
        self.assertEqual(big["shape"], [n])
        self.assertEqual(big["dtype"], "float32")
        self.assertNotIn("values", big)
        # The hash has to separate one weight set from another, or a
        # summarized parameter is no record at all.
        other = provenance._describe_leaf(jnp.arange(float(n)) + 1.0)
        self.assertNotEqual(big["sha256"], other["sha256"])

    def test_scalar_keeps_the_value_the_model_held(self):
        import jax.numpy as jnp

        # float32 0.1 is not 0.1; record what ran, not a prettier rounding.
        self.assertEqual(provenance._describe_leaf(jnp.float32(0.1)),
                         0.10000000149011612)

    def test_unrepresentable_values_are_described_not_raised(self):
        # A parameter block may hold a callable (a schedule, an
        # activation) or something numpy cannot convert. Provenance
        # describes it and moves on rather than failing the record.
        def relu(x):
            return x

        self.assertEqual(provenance._describe_leaf(relu), "<callable relu>")
        self.assertIn("object", provenance._describe_leaf(object()))

    def test_tracer_is_marked_not_forced(self):
        import jax
        import jax.numpy as jnp

        seen = []

        def f(x):
            seen.append(provenance._describe_leaf(x))
            return x * 2

        jax.jit(f)(jnp.float32(1.0))
        self.assertEqual(seen, ["<traced>"])


class DescribeValueTest(unittest.TestCase):
    def _walk(self, value):
        out = {}
        provenance._describe_value(value, "p", out)
        return out

    def test_short_scalar_sequence_is_one_value(self):
        # A per-level profile or a tracer-name tuple reads better as one
        # entry than as p.0, p.1, p.2 ...
        self.assertEqual(self._walk(["qc", "qi"]), {"p": ["qc", "qi"]})
        self.assertEqual(self._walk((1.0, 2.0)), {"p": [1.0, 2.0]})

    def test_long_scalar_sequence_is_hashed_not_just_counted(self):
        # A bare length made two AerocomDiagnostics terms with different
        # 100-element plev_pa tuples record identically, though those
        # pressures are interpolated to.
        n = provenance._PARAM_ARRAY_MAX_ELEMS + 1
        one = self._walk([float(i) for i in range(n)])["p"]
        two = self._walk([float(i) + 1 for i in range(n)])["p"]
        self.assertEqual(one["length"], n)
        self.assertRegex(one["sha256"], r"^[0-9a-f]{12}$")
        self.assertNotEqual(one["sha256"], two["sha256"])

    def test_container_of_structures_is_walked_by_index(self):
        walked = self._walk([_FakeParamBlock(), {"k": 2.0}])
        self.assertEqual(walked["p.0.order"], 2)
        self.assertEqual(walked["p.1.k"], 2.0)

    def test_namedtuple_fields_are_named(self):
        import collections

        pair = collections.namedtuple("pair", "lo hi")
        self.assertEqual(self._walk(pair(1.0, 2.0)),
                         {"p.lo": 1.0, "p.hi": 2.0})

    def test_runaway_nesting_is_truncated_not_followed(self):
        deep = value = {}
        for _ in range(provenance._PARAM_MAX_DEPTH + 3):
            nxt = {}
            value["down"] = nxt
            value = nxt
        walked = self._walk(deep)
        self.assertEqual(len(walked), 1)
        self.assertIn("truncated", next(iter(walked.values())))


class DescribePhysicsParamsTest(unittest.TestCase):
    """The gap #732 closes: values that live in code, not in the config."""

    def setUp(self):
        from jcm.physics.speedy.speedy_terms import speedy_physics
        self.params = provenance.describe_params(speedy_physics())

    def test_scheme_defaults_are_recorded_not_just_overrides(self):
        from jcm.physics.speedy.speedy_terms import ConvectionParameters

        # Nothing overrode this, so it is exactly the case the composed
        # Hydra config cannot describe: the value is Parameters.default().
        key = "speedy_convection.params.entmax"
        self.assertIn(key, self.params)
        self.assertAlmostEqual(
            self.params[key],
            float(ConvectionParameters.default().entmax), places=12)

    def test_keys_locate_the_value_owner_first(self):
        # A recorded key must say where the value lives, unambiguously
        # and owner first: <term>.<variable>.<field>. Note this is NOT
        # always the Hydra override path — Hydra addresses the term's
        # constructor keyword, and SpeedyConvection takes
        # convection_params= but stores it as `params`.
        for key in self.params:
            self.assertRegex(key, r"^[A-Za-z0-9_#]+\.[A-Za-z0-9_]+")

    def test_variables_not_named_params_are_captured(self):
        # Keying on nnx.Param rather than a `.params` attribute is the
        # point: these two hang off differently-named variables and a
        # `.params`-only walk would silently drop them.
        self.assertIn("speedy_shortwave_radiation.sw_params.albcl",
                      self.params)
        self.assertIn("speedy_upward_longwave.mod_radcon_params.emisfc",
                      self.params)

    def test_non_differentiable_parameter_variables_are_captured(self):
        # A parameter block containing a bool cannot be an nnx.Param, so
        # the schemes hold those as plain Variables. Filtering on Param
        # dropped SPEEDY's whole surface-flux set even though changing
        # e.g. cdl changes the simulation.
        self.assertIn("speedy_surface_flux.surface_params.cdl", self.params)
        self.assertIn("speedy_surface_flux.surface_params.fwind0",
                      self.params)

    def test_held_suarez_parameters_are_recorded(self):
        # Every Held-Suarez tuning constant is an nnx.Variable, so under a
        # Param-only filter this physics recorded NOTHING at all.
        from jcm.physics.held_suarez.held_suarez_physics import (
            held_suarez_physics,
        )
        params = provenance.describe_params(held_suarez_physics())
        for knob in ("kf", "ka", "ks", "dTy", "dThz", "sigma_b"):
            self.assertIn(f"held_suarez.{knob}", params)
        # ...while its grid caches, held as plain Variables right beside
        # those knobs with no naming convention to tell them apart, stay
        # out. This is why the plain-Variable filter is by shape.
        self.assertNotIn("held_suarez.sigma", params)
        self.assertNotIn("held_suarez.latitudes", params)

    def test_coordinate_caches_do_not_enter_the_record(self):
        # All eleven SPEEDY terms cache the SAME _speedy_coords. Taking
        # plain Variables wholesale put eleven identical copies of the
        # vertical grid in the record, 85% of a T31L8 run's bytes.
        for key in self.params:
            self.assertNotIn("_speedy_coords", key)

    def test_declared_params_keep_their_arrays(self):
        # The knob-shape filter applies to plain Variables only: an
        # nnx.Param is a declared parameter, so a tuned array on one must
        # survive in full. MACv2-SP's plume shapes are the shipped case.
        from jcm.physics.aerosol import Macv2SpAerosol

        class _One:
            terms = [Macv2SpAerosol()]

        params = provenance.describe_params(_One())
        theta = params["macv2_sp_aerosol.params.theta"]
        self.assertIn("values", theta)
        self.assertEqual(theta["shape"], [2, 9])

    def test_physics_without_variables_yields_no_record(self):
        # No composition and no state at all: nothing to say, and saying
        # nothing must not be an error.
        class _Bare:
            pass

        self.assertEqual(provenance.describe_params(_Bare()), {})

    def test_no_physics_is_not_an_error(self):
        self.assertEqual(provenance.describe_params(None), {})

    def test_two_instances_of_one_term_both_survive(self):
        # A composition may call one scheme twice (the double-radiation
        # A/B). Keying purely on term name would clobber the first.
        from jcm.physics.speedy.speedy_terms import SpeedyConvection

        class _Pair:
            terms = [SpeedyConvection(), SpeedyConvection()]

        params = provenance.describe_params(_Pair())
        self.assertIn("speedy_convection.params.entmax", params)
        self.assertIn("speedy_convection#1.params.entmax", params)


class ParamsAttrsTest(unittest.TestCase):
    def test_empty_record_stamps_nothing(self):
        self.assertEqual(provenance.params_attrs({}), {})
        self.assertEqual(provenance.params_attrs(None), {})

    def test_values_and_hash_are_netcdf_safe_strings(self):
        attrs = provenance.params_attrs({"a.b.c": 1.0})
        for key, value in attrs.items():
            self.assertTrue(key.startswith("jcm_prov_"), key)
            self.assertIsInstance(value, str)
        self.assertRegex(attrs["jcm_prov_params_sha"], r"^[0-9a-f]{12}$")
        self.assertEqual(
            json.loads(attrs["jcm_prov_params"])["a.b.c"], 1.0)

    def test_read_params_round_trips_and_tolerates_absence(self):
        small = {"t.params.entrpen": 1e-4}
        self.assertEqual(
            provenance.read_params(provenance.params_attrs(small)), small)
        self.assertEqual(provenance.read_params({}), {})

    def test_run_hash_separates_parameter_sweep_members(self):
        # Same code, same config, same inputs: without the parameters in
        # the hash every member of a sweep would share one run_hash.
        provenance.start_run()
        a = provenance.attrs({"t.params.entrpen": 1e-4})
        b = provenance.attrs({"t.params.entrpen": 4e-4})
        self.assertNotEqual(a["jcm_prov_run_hash"], b["jcm_prov_run_hash"])

    def test_sidecar_and_attrs_agree_on_the_run_hash(self):
        params = {"t.params.entrpen": 1e-4}
        provenance.start_run()
        attrs = provenance.attrs(params)
        with tempfile.TemporaryDirectory() as d:
            sidecar = provenance.write_sidecar(Path(d) / "out.nc", params)
            full = json.loads(sidecar.read_text())
        self.assertEqual(full["run_hash"], attrs["jcm_prov_run_hash"])
        self.assertEqual(full["params"], params)


class ModelPredictionsCaptureTest(unittest.TestCase):
    """Capture happens at the model-to-user handoff, once, eagerly."""

    def _physics(self):
        from jcm.physics.speedy.speedy_terms import speedy_physics
        return speedy_physics()

    def _preds(self, physics):
        from jcm.predictions import ModelPredictions
        return ModelPredictions(None, None, physics)

    def test_parameters_recorded_on_the_predictions(self):
        preds = self._preds(self._physics())
        self.assertIn("speedy_convection.params.entmax", preds.params)

    def test_snapshot_does_not_follow_later_mutation(self):
        # Each record belongs to the predictions it was built with: a
        # later mutation must not reach back into an earlier record.
        # (Whether a mutation reaches the *computation* is a separate
        # question — see test_traced_record_wins_over_the_live_module.)
        import jax.numpy as jnp

        physics = self._physics()
        preds = self._preds(physics)
        before = preds.params["speedy_convection.params.entmax"]

        term = next(t for t in physics.terms if t.name == "speedy_convection")
        current = term.params.get_value()
        term.params.set_value(current.replace(entmax=jnp.array(0.25)))

        after = self._preds(physics).params[
            "speedy_convection.params.entmax"]
        self.assertNotAlmostEqual(before, after, places=6)
        self.assertEqual(
            preds.params["speedy_convection.params.entmax"],
            before)

    def test_traced_record_wins_over_the_live_module(self):
        # `self` is a static argument to
        # Model._run_from_state, so the parameters are constants inside
        # the compiled executable and an in-place change afterwards is
        # not reliably seen by a later run. Reading the live module at
        # the handoff therefore stamped a trajectory with values that may
        # never have run — a confident, wrong record, which is worse than
        # no record.
        import jax.numpy as jnp

        from jcm.predictions import ModelPredictions

        physics = self._physics()
        traced = provenance.describe_params(physics)
        term = next(t for t in physics.terms if t.name == "speedy_convection")
        term.params.set_value(
            term.params.get_value().replace(entmax=jnp.array(0.25)))

        preds = ModelPredictions(None, None, physics, params=traced)
        self.assertEqual(
            preds.params["speedy_convection.params.entmax"],
            traced["speedy_convection.params.entmax"])
        # ...and the divergence is recorded rather than papered over: the
        # user's parameter change may not have reached the run at all.
        # (Telling the user is the Model's job, before such a run starts;
        # see TestParameterBindingAndCompilation in model_test.)
        self.assertIn("live_parameters_differ_from_compiled", preds.params)

    def test_no_false_alarm_when_live_matches_compiled(self):
        from jcm.predictions import ModelPredictions

        physics = self._physics()
        traced = provenance.describe_params(physics)
        preds = ModelPredictions(None, None, physics, params=traced)
        self.assertEqual(preds.params, traced)
        self.assertNotIn("live_parameters_differ_from_compiled", preds.params)

    @pytest.mark.slow
    def test_record_is_the_first_compiled_values_and_a_later_edit_is_flagged(self):
        """The record names the values the model actually computes with.

        Parameters bind at the model's FIRST physics trace. A later outer
        retrace (a different ``total_time``) re-enters ``_run_from_state``
        but the per-term ``jax.checkpoint`` wrapper returns its cached
        jaxpr, so the term's ``__call__`` is never re-entered and the
        edited value never reaches the computation. The record is
        therefore captured once and never refreshed, and the divergence
        is reported rather than the new values being presented as the
        ones that ran.
        """
        import jax.numpy as jnp
        import numpy as np

        from jcm.model import Model
        from jcm.physics.speedy.params import Parameters
        from jcm.physics.speedy.speedy_coords import get_speedy_coords
        from jcm.physics.speedy.speedy_terms import speedy_physics

        key = "speedy_vertical_diffusion.params.trvdi"
        coords = get_speedy_coords(layers=8, spectral_truncation=21)
        model = Model(coords=coords, physics=self._physics(), time_step=30.0)

        first = model.run(save_interval=0.25, total_time=0.25)
        as_compiled = first.params[key]
        self.assertAlmostEqual(as_compiled, 24.0, places=6)  # the default
        self.assertNotIn("live_parameters_differ_from_compiled", first.params)

        term = next(t for t in model.physics.terms
                    if t.name == "speedy_vertical_diffusion")
        term.params.set_value(
            term.params.get_value().replace(trvdi=jnp.array(2.0)))
        self.assertNotEqual(as_compiled, 2.0)

        # A longer window retraces ``_run_from_state``; the record still
        # reports the first trace's values, and says the live module has
        # since diverged from them, as the run's warning does.
        with self.assertWarnsRegex(UserWarning, key):
            second = model.run(save_interval=0.25, total_time=0.5)
        self.assertEqual(second.params[key], as_compiled)
        self.assertIn("live_parameters_differ_from_compiled", second.params)

        # ...and the fields say the record is right: identical to a fresh
        # model built with the default value, different from one built
        # with the edited value. The edit did not reach this run.
        default_model = Model(coords=coords, physics=self._physics(),
                              time_step=30.0)
        as_default = default_model.run(save_interval=0.25, total_time=0.5)
        np.testing.assert_array_equal(
            np.asarray(second.dynamics.temperature),
            np.asarray(as_default.dynamics.temperature))

        params = Parameters.default()
        params = params.replace(
            vertical_diffusion=params.vertical_diffusion.replace(
                trvdi=jnp.array(2.0)))
        edited_model = Model(coords=coords,
                             physics=speedy_physics(parameters=params),
                             time_step=30.0)
        as_edited = edited_model.run(save_interval=0.25, total_time=0.5)
        self.assertGreater(
            float(jnp.max(jnp.abs(second.dynamics.temperature
                                  - as_edited.dynamics.temperature))),
            1e-3)

    def test_capture_failure_never_breaks_a_completed_run(self):
        class _Exploding:
            @property
            def terms(self):
                raise RuntimeError("boom")

        with self.assertLogs("jcm.predictions", level="WARNING"):
            preds = self._preds(_Exploding())
        self.assertEqual(preds.params, {})

    def test_to_xarray_stamps_without_the_hydra_runners(self):
        # model.run(...).to_xarray().to_netcdf(...) never goes near the
        # runners, and is exactly how an interactive user writes a file.
        import xarray as xr

        from jcm.predictions import ModelPredictions

        class _Preds(ModelPredictions):
            def _trajectory_dataset(self):
                return xr.Dataset({"t": ("x", [1.0])})

        ds = _Preds(None, None, self._physics()).to_xarray()
        recorded = json.loads(ds.attrs["jcm_prov_params"])
        self.assertIn("speedy_convection.params.entmax", recorded)

    def test_observation_datasets_are_stamped(self):
        # An observer stream is often persisted on its own, and would
        # otherwise be the one output unable to say what produced it.
        import numpy as np
        import xarray as xr
        import jax_datetime as jdt

        from jcm.predictions import ModelPredictions

        class _Observer:
            name = "stations"

            def to_dataset(self, samples, t0, dt):
                return xr.Dataset({"t": ("time", np.asarray(samples))})

        preds = ModelPredictions(
            None, None, self._physics(),
            observations=([1.0, 2.0],), observers=(_Observer(),),
            observer_start_time=jdt.Datetime.from_isoformat(
                "1970-01-01T00:00:00"),
            obs_dt_seconds=1800)
        ds = preds.observation_datasets()["stations"]
        recorded = json.loads(ds.attrs["jcm_prov_params"])
        self.assertIn("speedy_convection.params.entmax", recorded)

    def test_pytree_roundtrip_carries_no_model_and_says_so(self):
        import jax

        from jcm.predictions import ModelPredictions

        preds = ModelPredictions(None, None, self._physics())
        self.assertTrue(preds.params)
        # Unflattening rebuilds without coords/physics by design, so there
        # is no model to read parameters off.
        rebuilt = jax.tree_util.tree_unflatten(
            *reversed(jax.tree_util.tree_flatten(preds)))
        self.assertEqual(rebuilt.params, {})


class RecordOpensWithoutClearingTest(unittest.TestCase):
    """A model built from Python never calls ``start_run`` (#1236).

    Every test starts from the state of a fresh process (no record open,
    empty registries) and restores whatever the rest of the session left,
    so the outcome does not depend on test order.
    """

    def setUp(self):
        self._saved = {k: provenance._state[k]
                       for k in ("base", "inputs", "facts")}
        provenance._state.update(base=None, inputs={}, facts={})

    def tearDown(self):
        provenance._state.update(self._saved)

    @staticmethod
    def _input_file(directory, size):
        path = Path(directory) / f"in_{size}.nc"
        path.write_bytes(b"x" * size)
        return str(path)

    def test_fact_and_input_recorded_before_first_collect_survive(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._input_file(d, 7)
            provenance.record_fact("dated_input_persistence", "persisted")
            provenance.record_input(path)
            prov = provenance.collect()
            attrs = provenance.attrs()
            sidecar = provenance.write_sidecar(Path(d) / "out.nc")
            on_disk = json.loads(sidecar.read_text())
        self.assertEqual(prov["facts"]["dated_input_persistence"],
                         "persisted")
        self.assertEqual(prov["inputs"][path]["size"], 7)
        self.assertEqual(attrs["jcm_prov_dated_input_persistence"],
                         "persisted")
        self.assertIn(path, json.loads(attrs["jcm_prov_inputs"]))
        self.assertEqual(on_disk["facts"]["dated_input_persistence"],
                         "persisted")
        self.assertIn(path, on_disk["inputs"])

    def test_collect_opens_the_record_without_clearing(self):
        provenance.collect()
        provenance.record_fact("late", "1")
        self.assertEqual(provenance.collect()["facts"]["late"], "1")

    def test_created_is_the_time_of_the_first_thing_recorded(self):
        self.assertIsNone(provenance._state["base"])
        provenance.record_fact("k", "v")
        created = provenance._state["base"]["created"]
        self.assertEqual(provenance.collect()["created"], created)
        # An input that is not a file records nothing and opens nothing.
        provenance._state["base"] = None
        provenance.record_input("auto")
        self.assertIsNone(provenance._state["base"])

    def test_start_run_is_the_only_call_that_empties_the_registries(self):
        with tempfile.TemporaryDirectory() as d:
            provenance.record_fact("k", "v")
            provenance.record_input(self._input_file(d, 3))
            provenance.collect()                 # does not clear
            self.assertEqual(provenance.collect()["facts"]["k"], "v")
            provenance.start_run()               # a second run starts clean
            prov = provenance.collect()
        self.assertNotIn("k", prov["facts"])
        self.assertEqual(prov["inputs"], {})

    def test_start_run_keeps_its_config_after_early_records(self):
        from omegaconf import OmegaConf
        provenance.record_fact("early", "1")
        provenance.start_run(OmegaConf.create({"run": {"total_time": 10}}))
        prov = provenance.collect()
        self.assertIn("total_time: 10", prov["config_yaml"])
        self.assertNotIn("early", prov["facts"])

    def test_run_hash_separates_runs_differing_in_an_early_input(self):
        hashes = []
        with tempfile.TemporaryDirectory() as d:
            for size in (5, 6):
                provenance._state.update(base=None, inputs={}, facts={})
                path = Path(d) / "same_name.nc"
                path.write_bytes(b"x" * size)
                os.utime(path, (1_000_000, 1_000_000))   # same mtime
                provenance.record_input(str(path))
                hashes.append(provenance.collect()["run_hash"])
        self.assertNotEqual(*hashes)


if __name__ == "__main__":
    unittest.main()
