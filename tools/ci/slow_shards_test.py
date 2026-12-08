"""Tests for the CI slow-suite shard definition."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slow_shards  # noqa: E402


def test_rest_is_the_complement_of_the_named_shards():
    rest = slow_shards.pytest_args("rest")
    assert rest == [f"--ignore={p}" for p in
                    slow_shards.RADIATION_PATHS + slow_shards.PHYSICS_PATHS]
    assert slow_shards.pytest_args("radiation") == list(
        slow_shards.RADIATION_PATHS)


def test_physics_ignores_the_radiation_paths_inside_it():
    # Every radiation path lies under jcm/physics, so the physics shard must
    # ignore each of them or the two shards would overlap.
    physics = slow_shards.pytest_args("physics")
    assert physics[:len(slow_shards.PHYSICS_PATHS)] == list(
        slow_shards.PHYSICS_PATHS)
    assert sorted(physics[len(slow_shards.PHYSICS_PATHS):]) == sorted(
        f"--ignore={p}" for p in slow_shards.RADIATION_PATHS)


def test_inside_matches_whole_path_components():
    assert slow_shards._inside("jcm/physics/radiation", "jcm/physics")
    assert slow_shards._inside("jcm/physics", "jcm/physics")
    assert not slow_shards._inside("jcm/physics_interface.py", "jcm/physics")


def test_listed_paths_exist():
    root = Path(__file__).resolve().parents[2]
    for path in slow_shards.RADIATION_PATHS + slow_shards.PHYSICS_PATHS:
        assert (root / path).exists(), path


def test_partition_errors_names_each_failure():
    whole = {"a::1", "b::1", "c::1"}
    assert slow_shards.partition_errors(
        whole, {"radiation": {"a::1"}, "physics": {"b::1"},
                "rest": {"c::1"}}) == []
    errors = slow_shards.partition_errors(
        whole, {"radiation": {"a::1", "b::1"}, "physics": set(),
                "rest": {"b::1"}})
    assert any("both" in e for e in errors)
    assert any("no shard" in e for e in errors)
    assert any("no slow tests" in e for e in errors)


def test_unknown_shard_is_rejected():
    with pytest.raises(ValueError):
        slow_shards.pytest_args("bogus")
