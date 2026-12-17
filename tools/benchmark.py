r"""Reproducible jcm throughput benchmark.

A thin wrapper around ``python -m jcm.main``: it builds a Hydra command line,
runs it, samples GPU telemetry alongside, and parses the per-chunk wall times
into a throughput number with an explicit convergence criterion. It does
**not** reimplement any part of the run loop — chunking, health gates and
checkpointing all stay in ``jcm.runners`` (see the "No bespoke run scripts"
rule in CLAUDE.md).

Why this exists rather than eyeballing the log:

* jcm's ``N sim days/hr`` log line is **cumulative including compile time**.
  Reading it as the throughput understates a run by 2-5x early on, and it
  keeps drifting upward for the whole run. A 5.3x "regression" was once filed
  against jax-rrtmgp on the strength of chunk 1 of a run that settled 22x
  faster. This tool ignores that line entirely and uses ``Wall: Xs this
  chunk``.
* Chunk times settle over 3-4 chunks (XLA autotuning, cache warming, host
  allocator). This tool requires two consecutive chunks agreeing within a
  tolerance before it reports a number, and says so when they never do.
* **High GPU utilisation does not prove steady state.** XLA's autotuner keeps
  the device at 95%+ while still picking kernels, so "the GPU is busy" is not
  evidence that a chunk time is converged. Only chunk-to-chunk agreement is.

Usage::

    python tools/benchmark.py --preset t63-echam-rrtmgp --months 1 --gpu 1
    python tools/benchmark.py --preset t63-echam-jam --months 12 --gpu 3 \\
        --label jam-baseline --pythonpath /path/to/lib/worktree

Results land in ``<outdir>/<label>/`` as ``report.md``, ``result.json``,
``run.log`` and ``gpu.csv``.
"""

from __future__ import annotations

import argparse
import functools
import json
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import os
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from chunk_timing import analyse as analyse_chunks  # noqa: E402
from chunk_timing import DEFAULT_TOL, parse_walls  # noqa: E402
from gpu_util import apple_gpu_devices, describe as describe_gpu  # noqa: E402
from gpu_util import free_indices, is_free, gpu_table  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent
# The interpreter running this script, not a hardcoded dev-box path: in a
# container (Nautilus) that path does not exist, and hardcoding it made the
# harness die instantly there. $JCM_PYTHON overrides when the model must run
# under a different interpreter from the wrapper.
DEFAULT_PY = os.environ.get("JCM_PYTHON") or sys.executable
DEFAULT_OUTDIR = pathlib.Path(
    os.environ.get(
        "JCM_BENCH_OUTDIR",
        "/scr/dwatsonparris/benchmarks"
        if pathlib.Path("/scr").exists()
        else str(pathlib.Path.home() / "benchmarks"),
    )
)
# A benchmark only needs the timings, the telemetry and the health verdict --
# all of which are read from the log while the run is happening. The netCDF it
# produces is dead weight: a 30-day T63L47 run writes several GB per arm, and
# a 3-pair A/B fills a scratch disk for nothing. So model output goes to a
# scratch directory that is deleted afterwards by default.
#
# NOT the same call as for a science run: there the output IS the point. This
# is why the removal lives in the benchmark harness and not in jcm-run.
DEFAULT_SCRATCH_ROOT = pathlib.Path(
    os.environ.get("JCM_BENCH_SCRATCH", "/tmp/jcm-bench"))

# Chunk-to-chunk agreement required before a rate is called converged.
CONVERGENCE_TOL = 0.03      # 3 % between consecutive chunks
GPU_SAMPLE_SECONDS = 10.0
# The precision variable of each JAM aerosol core (MAM4, M7): ``--f32`` sets
# all of them, and the report reads them back.
CORE_X64_VARS = ("MAM4_JAX_ENABLE_X64", "M7_JAX_ENABLE_X64")
# Utilisation above this counts as "the GPU is doing the run",
# separating integration from the idle stretches during compile.
_ACTIVE_UTIL_PCT = 5.0

_NAN_RE = re.compile(r"NaN vars:\s*(\d+)\s*/\s*(\d+)")
# check_health trips on more than NaN -- q_max, temperature range -- and
# run_chunked then stops early while jcm.main still exits 0. Without this a
# truncated run prints a converged-looking rate and returns success.
_UNHEALTHY_RE = re.compile(r"atmosphere unhealthy|FAILED: T_min|FAILED: T_max"
                           r"|q_max=", re.I)
_SAVED_RE = re.compile(r"Saved .*_day(\d+)\.nc")

# The configuration-group Hydra compositions (jcm/config/configuration/*.yaml) are the
# single home of the validated override sets -- physics x grid x radiation
# pairing x init x forcing -- each carrying a comment for WHY every setting is
# what it is (an isothermal cold start with no sponge goes NaN within days at
# L47, so these are not interchangeable with a bare ``grid=`` override). This
# table is only a thin shim: it maps each benchmark id to ``+configuration=<name>``
# plus the benchmark-ONLY overrides the yaml deliberately leaves out. Keeping
# the science in the yamls means a hand-composed ``python -m jcm.main
# +configuration=<name>`` and a benchmark run share one validated definition rather
# than drifting apart.
#
# The only benchmark-only overrides are machine-local data with no data-mirror
# bundle (T119 native terrain + level-matched ozone under $JCM_BC_DIR) and
# disposable output plumbing (the multi-GB pySES checkpoint, sent to scratch).
_BC = pathlib.Path(os.environ.get("JCM_BC_DIR", "/scr/dwatsonparris/bc_l95"))


def _cfg(name: str, *extra: str) -> list[str]:
    """``+configuration=<name>`` plus any benchmark-only overrides."""
    return [f"+configuration={name}", *extra]


PRESETS: dict[str, list[str]] = {
    "speedy-t31": _cfg("speedy-t31"),
    # Release-matrix MACv2-SP members (#638): echam-1m/2m at t63/t106.
    **{f"{t}-echam-{v}": _cfg(f"{t}-echam-{v}")
       for t in ("t63", "t106") for v in ("1m", "2m")},
    # T63 RRTMGP / JAM family (historical benchmark ids).
    "t63-echam-rrtmgp": _cfg("t63-echam-rrtmgp"),
    "t63-echam-rrtmgp-2m": _cfg("t63-echam-rrtmgp-2m"),
    "t63-echam-emulated-2m": _cfg("t63-echam-emulated-2m"),
    # JAM on HAM's M7 population (#1017; needs jcm[m7]) and on MAM4.
    "t63-echam-jam": _cfg("t63-echam-jam"),
    "t63-echam-jam-mam4": _cfg("t63-echam-jam-mam4"),
    "t63-echam-jam-aerocom": _cfg("t63-echam-jam-aerocom"),
    "t63-echam-jam-aerocom-optics": _cfg("t63-echam-jam-aerocom-optics"),
    # Middle-atmosphere JAM sweep. t63/t106 are fully on the mirror; t119 has
    # no bundle, so its terrain + level-matched ozone stay machine-local.
    **{f"ma-{t}-l{lv}": _cfg(f"ma-{t}-l{lv}")
       for t in ("t63", "t106") for lv in (47, 95)},
    **{f"ma-t119-l{lv}": _cfg(
        f"ma-t119-l{lv}",
        f"terrain.file={_BC}/T119_terrain.nc",
        f"forcing.ozone_file={_BC}/t119_ozone_l{lv}.nc") for lv in (47, 95)},
    # pySES CAM-SE ne30 (dycore comparison); run=pyses_year drops a relative
    # checkpoint into cwd, so name one here; ``main`` moves it into the run's
    # own disposable data dir.
    **{f"ma-ne30-l{lv}": _cfg(
        f"ma-ne30-l{lv}",
        f"run.checkpoint_path={DEFAULT_SCRATCH_ROOT}/pyses.ckpt")
       for lv in (47, 95)},
}


def _compose_preset(overrides: list[str], jcm_root: pathlib.Path = REPO):
    """Compose the effective config for a preset's override list.

    Cheap (pure Hydra composition -- no model build, no jcm import), so it is
    safe to call before a GPU is claimed. Used to enumerate the prescribed-input
    files a preset resolves to, which since the PRESETS shim now live inside the
    ``+configuration`` yaml rather than in the override strings.

    ``jcm_root`` defaults to this clone (``REPO``) but ``run()`` passes the
    resolved ``--pythonpath`` worktree when one was given: a worktree that
    adds a Hydra key or changes a BC file reference must be composed against
    ITS ``jcm/config``, or the preflight enumerates (or rejects) something
    other than what the model subprocess -- which now actually runs that
    worktree's jcm (#1111) -- will build (Codex review).
    """
    from hydra import compose, initialize_config_dir
    cfgdir = str(jcm_root / "jcm" / "config")
    with initialize_config_dir(config_dir=cfgdir, version_base=None):
        return compose(config_name="config", overrides=overrides)


def _load_mirror_manifest(jcm_root: pathlib.Path = REPO):
    """Load ``jcm.data.mirror_manifest`` WITHOUT importing the ``jcm`` package.

    Same rationale (and mechanism) as :func:`_hf_fetch`: reaching it through
    ``jcm`` executes ``jcm/__init__.py`` and the whole model stack. The manifest
    read-side is import-free (json + pathlib), so a file-path load is safe and
    shares the availability source of truth with the runner (#751). Its
    ``load_manifest`` reads the sibling JSON via ``__file__``, so the file-path
    load resolves it the same way a package import would.

    ``jcm_root`` -- see :func:`_compose_preset` for why this must be the
    SAME tree the model subprocess will actually import.
    """
    import importlib.util
    src = jcm_root / "jcm" / "data" / "mirror_manifest.py"
    spec = importlib.util.spec_from_file_location("_jcm_mirror_manifest", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


#: The prescribed-emission keys honouring ``auto`` (their auto product is
#: flagged in the manifest). Matches ``forcing/default.yaml`` and the runner.
#: This harness deliberately does NOT import ``jcm`` before the free-card gate
#: (see :func:`_hf_fetch`), so the key
#: list and the dust gate below are a second copy of
#: ``jcm.forcing_assembly``'s — keep them in step.
_DUST_COMPANION_KEYS = ("dust_preferential_file", "dust_soil_types_file",
                        "dust_regions_file", "dust_roughness_file",
                        "dust_msg_file")
_EMISSION_AUTO_KEYS = ("emissions_file", "dms_file", "dust_file",
                       *_DUST_COMPANION_KEYS, "oxidants_file", "volcanic_file")


def _load_expand_yearly_files(jcm_root: pathlib.Path = REPO):
    """Load ``expand_yearly_files`` from the engine WITHOUT importing ``jcm``.

    Same rationale (and mechanism) as :func:`_load_mirror_manifest`: reaching it
    as ``from jcm.forcing import expand_yearly_files`` would execute ``jcm.forcing``
    — which imports JAX/dinosaur/``jcm`` at module top. The expansion lives
    in the import-free engine ``jcm/data/input_resolution.py`` (stdlib-only at
    module top) precisely so the runner (via ``jcm.forcing``'s re-export) and
    this pre-GPU prefetch share ONE implementation of the ``{year}`` →
    yearly-file mapping without either copy drifting.

    ``jcm_root`` -- see :func:`_compose_preset` for why this must be the
    SAME tree the model subprocess will actually import.
    """
    import importlib.util
    import sys
    src = jcm_root / "jcm" / "data" / "input_resolution.py"
    name = "_jcm_input_resolution"
    spec = importlib.util.spec_from_file_location(name, src)
    mod = importlib.util.module_from_spec(spec)
    # Register BEFORE exec: this module defines dataclasses, and dataclass
    # construction resolves the (string, ``from __future__`` deferred)
    # annotations by looking the module up in ``sys.modules`` — absent it, the
    # exec dies with ``NoneType has no attribute __dict__``. Still jcm-free: the
    # module's ``jcm`` imports are lazy (inside resolve_input/fetch), never hit
    # by ``expand_yearly_files``.
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.expand_yearly_files


def _auto_emission_files(cfg, jcm_root: pathlib.Path = REPO) -> list[str]:
    """``hf://`` bundles the JAM ``auto`` emission default resolves to.

    :func:`_preset_data_files` collects only the LITERAL paths in the composed
    config, but the prescribed-emission keys default to ``auto`` and are
    resolved lazily by ``jcm.runners`` during model construction — i.e. AFTER
    the GPU is claimed and the telemetry sampler is running. Enumerate them here
    (from the same mirror manifest the runner's resolver consults) so they
    join the pre-GPU prefetch: an unreachable or non-existent bundle then
    refuses the run up front instead of stalling on a held card.

    Mirrors ``jcm.runners._resolve_one_emission_input``: ``auto`` supplies a
    bundle only when a prognostic-aerosol (JAM) package is active. A grid-free
    product (the volcanic point sources) serves every grid, pySES included;
    the per-grid bundles need a *spectral* grid, since the pySES backend's
    native grids are not the spectral-token bundles. The
    mirror manifest's ``is_published`` is consulted per key: a grid outside the
    published-grid set has no bundle; a published-horizontal / unpublished-level
    combo (e.g. ``t63_l8``) — or a sigma grid that merely shares a published
    (token, nlev) — has no level-resolved oxidant bundle while its level-free
    emissions/dms/dust bundles still exist, so ``auto`` nulls exactly those
    keys
    here too. A key explicitly set to a path/``null`` is honoured (the literal
    path is already picked up by ``_preset_data_files``; ``null`` opts out).
    """
    phys = cfg.get("physics") or {}
    if str(phys.get("aerosol_module", "")) != "jam":
        return []
    mm = _load_mirror_manifest(jcm_root)
    manifest = mm.load_manifest()
    forcing = cfg.get("forcing") or {}
    # The dust companions only support ``dust_file``; when it is off the runner
    # never resolves them, so prefetching them would download four maps the run
    # never opens — and fail a cold/offline node before the resolver can skip
    # them. Mirrors ``jcm.forcing_assembly._resolve_emission_inputs``.
    dust_off = str(forcing.get("dust_file", "auto")) in (
        "null", "None", "none", "")
    out, gridded = [], []
    for key in _EMISSION_AUTO_KEYS:
        if str(forcing.get(key, "auto")) != "auto":
            continue
        if key in _DUST_COMPANION_KEYS and dust_off:
            continue
        product = mm.product_for_key(manifest, key)
        if mm.product(manifest, product)["grids"] is None:
            out.append("hf://" + mm.bundle_path(manifest, product))
        else:
            gridded.append(product)
    if str((cfg.get("dycore") or {}).get("name", "")) == "pyses":
        return out
    grid = cfg.get("grid") or {}
    trunc, nlev = grid.get("spectral_truncation"), grid.get("layers")
    # A user level table (grid.level_table) is not the built-in table the
    # level-resolved bundles are on, so those match no published vertical; the
    # level-free bundles (emissions, dms, dust) still resolve, and a table may
    # leave ``layers`` null (the count is the table's), so a missing count only
    # ends the walk for a built-in grid.
    user_table = grid.get("level_table") is not None
    if trunc is None or (nlev is None and not user_table):
        return out
    # grid_token: ``t{truncation}`` — the same relation utils.get_coords uses.
    token = f"t{int(trunc)}"
    # Level-resolved bundles (oxidants) are on hybrid-level pressures, so
    # is_published also rejects a sigma grid that merely shares a published
    # (token, nlev); the shared manifest keeps this enumerator and the runner's
    # ``auto`` resolver from disagreeing on which keys to fetch (F2).
    vertical = "user-table" if user_table else str(grid.get("vertical", "hybrid"))
    for product in gridded:
        if mm.is_published(manifest, product, token, nlev, vertical):
            out.append("hf://" + mm.bundle_path(manifest, product, token, nlev))
    return out


def _load_ham_inputs(jcm_root: pathlib.Path = REPO):
    """Load ``jcm.data.ham_inputs`` WITHOUT importing the ``jcm`` package.

    Same mechanism as :func:`_load_mirror_manifest`; its module level is
    import-free, so the published names come from the one source the M7 core
    and the mirror's ``ham-input`` stage use.

    ``jcm_root`` -- see :func:`_compose_preset` for why this must be the
    SAME tree the model subprocess will actually import.
    """
    import importlib.util
    src = jcm_root / "jcm" / "data" / "ham_inputs.py"
    spec = importlib.util.spec_from_file_location("_jcm_ham_inputs", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _auto_ham_input_files(cfg, jcm_root: pathlib.Path = REPO,
                          environ=None) -> list[str]:
    """``hf://`` HAM nucleation tables the M7 core fetches at construction.

    The m7 core's ``nucleation_scheme=2`` reads the PARNUC and GCR tables
    from ``HAM_INPUT_DIR`` or, when it is unset, from the mirror's
    ``products/ham_input/``, inside model construction like the ``auto``
    bundles above, so a cold cache on an offline node fails there.

    ``environ`` is the environment the RUN will see, which decides between
    the two: ``os.environ`` by default, which a local model subprocess
    inherits, while a launcher whose jobs do not inherit the submitting
    shell passes theirs (see :func:`_preset_data_files`).

    With ``HAM_INPUT_DIR`` set, the run reads that directory instead, so the
    returned paths are the local tables it must hold: each under the first
    name its reader accepts that is present there, else under the first
    name, which the preflight then reports missing. A typo or an incomplete
    directory fails here, not inside model construction on a claimed GPU.
    """
    phys = cfg.get("physics") or {}
    if str(phys.get("jam_microphysics", "")) != "m7_jax":
        return []
    options = phys.get("jam_microphysics_options") or {}
    if int(options.get("nucleation_scheme", 1)) != 2:
        return []
    hi = _load_ham_inputs(jcm_root)
    local = (os.environ if environ is None else environ).get(hi.HAM_INPUT_ENV)
    if local:
        out = []
        for aliases in hi.HAM_INPUT_FILES.values():
            paths = [pathlib.Path(local) / a for a in aliases]
            out.append(str(next((p for p in paths if p.exists()), paths[0])))
        return out
    return [f"hf://products/{hi.HAM_INPUT_PRODUCT}/{name}"
            for name in hi.HAM_INPUT_FILES]


def _auto_ozone_files(cfg, jcm_root: pathlib.Path = REPO) -> list[str]:
    """``hf://`` ozone bundle ``forcing.ozone_file=auto`` resolves to.

    The same lazy-resolution gap :func:`_auto_emission_files` covers: ``auto``
    is the shipped default and is resolved inside model construction, so the
    literal-path walk cannot see it. jcm REFUSES an unresolvable ``auto`` ozone
    rather than substituting the analytic profile (#774), which makes a cold
    cache a hard failure the prefetch can prevent.

    The packaged ``jcm/data/bc/*/ozone.nc`` may pre-empt the mirror bundle for
    a grid it matches, so this can warm one file the run then does not open —
    cheaper than resolving packaged shapes here, and it removes the cold-cache
    failure for every grid.
    """
    forcing = cfg.get("forcing") or {}
    if str(forcing.get("ozone_file", "auto")) != "auto":
        return []
    grid = cfg.get("grid") or {}
    trunc, nlev = grid.get("spectral_truncation"), grid.get("layers")
    if trunc is None or nlev is None:
        return []
    mm = _load_mirror_manifest(jcm_root)
    manifest = mm.load_manifest()
    product = mm.product_for_key(manifest, "ozone_file")
    token = f"t{int(trunc)}"
    vertical = ("user-table" if grid.get("level_table") is not None
                else str(grid.get("vertical", "hybrid")))
    if product is None or not mm.is_published(
            manifest, product, token, int(nlev), vertical):
        return []
    return ["hf://" + mm.bundle_path(manifest, product, token, int(nlev))]


def _auto_terrain_files(cfg, jcm_root: pathlib.Path = REPO) -> list[str]:
    """``hf://`` terrain bundle ``terrain.kind=auto`` falls back to.

    The same lazy-resolution gap :func:`_auto_ozone_files` covers: ``auto``
    resolves inside model construction to the packaged
    ``jcm/data/bc/<grid>/terrain.nc`` when its shape matches, else to the
    mirror's ``bundles/<grid>/terrain.nc``
    (``jcm.forcing_assembly._resolve_auto_terrain``), and the literal-path walk
    cannot see either. jcm raises when neither exists, so a cold cache is a hard
    failure the prefetch can prevent -- the T106 members hit it.

    A grid whose truncation has a packaged terrain file is left to the packaged
    stage (the mirror bundle exists for it too, but the run never opens it), so
    the only grids enumerated are the ones that must come from the mirror.
    ``jcm_root`` -- the packaged-file check must look in the SAME tree the
    model subprocess will import (a worktree may ship a packaged file REPO
    does not, or vice versa); see :func:`_compose_preset`.
    """
    if str((cfg.get("terrain") or {}).get("kind", "")) != "auto":
        return []
    trunc = (cfg.get("grid") or {}).get("spectral_truncation")
    if trunc is None:
        return []
    token = f"t{int(trunc)}"
    if (jcm_root / "jcm" / "data" / "bc" / token / "terrain.nc").exists():
        return []
    return [f"hf://bundles/{token}/terrain.nc"]


# Per-product ``available_years`` override each ``{year}`` forcing key honours,
# mirroring ``jcm.runners._product_available_years`` — a preset may mix yearly
# products with different coverage (era5 surface files run to 2024 while the
# amip ozone/emissions bundles end in 2022), and the expansion must clamp each
# to the files that actually exist. Any key not listed shares the top-level
# ``forcing.available_years``.
_PER_PRODUCT_AVAILABLE = {
    "ozone_file": "ozone_available_years",
    "emissions_file": "emissions_available_years",
    "oxidants_file": "oxidants_available_years",
}

#: Each yearly product's declared out-of-range policy (#900), mirroring
#: ``jcm.forcing_assembly._persist``: a ``{year}`` range outside the product's
#: coverage raises under ``strict`` (the default) and reuses the edge-year file
#: under ``hold`` — the same expansion the build will perform, so the prefetch
#: neither fetches files the run will not open nor hides the build's error.
_PER_PRODUCT_PERSIST = {
    "file": "persist",
    "ozone_file": "ozone_persist",
    "emissions_file": "emissions_persist",
    "oxidants_file": "oxidants_persist",
}


def _preset_data_files(overrides: list[str],
                       jcm_root: pathlib.Path = REPO,
                       environ=None) -> list[str]:
    """Prescribed-input paths (hf:// or local) a preset resolves to.

    Walks the COMPOSED forcing/terrain/dycore config for keys ending in
    ``file`` and returns the concrete paths, skipping ``auto``/``null``/``none``
    (resolved lazily at build time) and unset ``???`` values — then ADDS the
    ``auto`` emission, ozone and terrain bundles resolved lazily at build time
    (see :func:`_auto_emission_files`, :func:`_auto_ozone_files`,
    :func:`_auto_terrain_files`), which the ``file``-key walk cannot see.

    A ``{year}`` pattern (transient emissions/oxidants/ozone/surface bundles)
    is EXPANDED to its concrete yearly files here — over ``forcing.years`` and
    the per-product ``*_available_years`` clamps — using the same
    ``jcm.data.input_resolution.expand_yearly_files`` the runner uses (loaded by
    file path, jcm-free). Without this the prefetch would try to fetch a literal
    ``{year}.nc`` and die before the run even starts.

    ``jcm_root`` defaults to this clone (``REPO``) but ``run()`` passes the
    resolved ``--pythonpath`` worktree when one was given, threading through
    to every helper above: the preflight must compose, enumerate and check
    packaged files against the SAME jcm tree the model subprocess actually
    imports, or a worktree that adds a Hydra key or changes a BC reference
    gets checked against the clone's instead (Codex review on #1111).

    ``environ`` is the environment the run will see, for the inputs an
    environment variable redirects (``HAM_INPUT_DIR``,
    :func:`_auto_ham_input_files`). ``None`` means this process's, which the
    benchmark's model subprocess inherits; the release launcher passes its
    jobs', which do not inherit the submitting shell's.
    """
    from omegaconf import OmegaConf
    cfg = _compose_preset(overrides, jcm_root)
    expand = _load_expand_yearly_files(jcm_root)
    forcing = OmegaConf.to_container(cfg.get("forcing", {}) or {},
                                     resolve=False, throw_on_missing=False)
    if not isinstance(forcing, dict):
        forcing = {}
    years = forcing.get("years", None)
    out: list[str] = []

    def _available_for(key):
        # Mirror runners._product_available_years: the per-product override
        # wins ONLY when set (the yaml defaults it to null), else the shared
        # forcing.available_years.
        per = _PER_PRODUCT_AVAILABLE.get(str(key))
        val = forcing.get(per) if per else None
        return val if val is not None else forcing.get("available_years", None)

    def _persist_for(key):
        knob = _PER_PRODUCT_PERSIST.get(str(key))
        val = forcing.get(knob) if knob else None
        return "strict" if val is None else val

    def _add(v, available, key="file", persist=None):
        # A ``{year}`` scalar expands to its yearly-file list; a plain path
        # passes through. Lists name several independent products — expand each
        # element with the same coverage rule (mirrors _forcing_products),
        # under its declared persist policy (one per product when a list).
        # ``analytic`` joins the sentinels: it selects the analytic ozone
        # profile (#774), not a file, and must not reach the prefetch.
        if persist is None:
            persist = _persist_for(key)
        if isinstance(v, str) and v not in ("auto", "null", "none", "???",
                                            "analytic"):
            expanded = expand(v, years, available,
                              persist=(persist if isinstance(persist, str)
                                       else "strict"), key=str(key))
            if isinstance(expanded, (list, tuple)):
                out.extend(str(x) for x in expanded)
            else:
                out.append(expanded)
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                each = (persist[i] if isinstance(persist, (list, tuple))
                        and i < len(persist) else persist)
                _add(x, available, key, each)

    for group in ("forcing", "terrain", "dycore"):
        node = cfg.get(group, None)
        if node is None:
            continue
        cont = OmegaConf.to_container(node, resolve=False,
                                      throw_on_missing=False)
        if not isinstance(cont, dict):
            continue
        for k, v in cont.items():
            if not str(k).endswith("file"):
                continue
            # The ``{year}`` clamp only applies to forcing-group keys (terrain /
            # dycore files are never yearly patterns; ``forcing.years`` and the
            # ``*_available_years`` overrides live under ``forcing``).
            _add(v, _available_for(k) if group == "forcing" else None, k)
    out += _auto_emission_files(cfg, jcm_root)
    out += _auto_ozone_files(cfg, jcm_root)
    out += _auto_terrain_files(cfg, jcm_root)
    out += _auto_ham_input_files(cfg, jcm_root, environ)
    return out


def _gpu_sampler(gpu: int, out_path: pathlib.Path, stop: threading.Event):
    """Sample memory/utilisation until ``stop`` is set."""
    use_smi = bool(shutil.which("nvidia-smi"))
    use_apple = not use_smi and sys.platform == "darwin"
    sample_interval = (
        min(GPU_SAMPLE_SECONDS, 2.0) if use_apple else GPU_SAMPLE_SECONDS
    )
    query = ("--query-gpu=timestamp,memory.used,memory.total,"
             "utilization.gpu,utilization.memory,power.draw")
    with out_path.open("w") as fh:
        fh.write("timestamp,mem_used_mib,mem_total_mib,util_gpu_pct,"
                 "util_mem_pct,power_w\n")
        while not stop.is_set():
            if use_apple:
                devs = apple_gpu_devices()
                dev = next((d for d in devs if d["index"] == gpu), None)
                if dev is not None:
                    ts = time.strftime("%Y/%m/%d %H:%M:%S")
                    used = max(dev["mem_used_mib"], dev.get("mem_alloc_mib", 0.0))
                    fh.write(
                        f"{ts}, {used:.1f}, {dev['mem_total_mib']:.1f}, "
                        f"{dev['util_pct']:.1f}, 0.0, 0.0\n"
                    )
                    fh.flush()
            else:
                try:
                    out = subprocess.run(
                        ["nvidia-smi", f"--id={gpu}", query,
                         "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=20, check=False)
                    if out.stdout.strip():
                        fh.write(out.stdout.strip() + "\n")
                        fh.flush()
                except (OSError, subprocess.SubprocessError):
                    pass    # a transient nvidia-smi failure must not kill the run
            stop.wait(sample_interval)


def _summarize_gpu(csv_path: pathlib.Path) -> dict:
    """Peak memory and steady-state utilisation from the telemetry."""
    if not csv_path.exists():
        return {}
    mem, util, power, total = [], [], [], []
    for line in csv_path.read_text().splitlines()[1:]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            mem.append(float(parts[1]))
            total.append(float(parts[2]))
            util.append(float(parts[3]))
            power.append(float(parts[5]))
        except ValueError:
            continue
    if not mem:
        return {}
    # Utilisation/power are summarised over ACTIVE samples only -- those
    # above _ACTIVE_UTIL_PCT. A positional heuristic ("drop the first 20 %")
    # does not work: XLA compilation leaves the GPU genuinely idle, and on a
    # short run compile is most of the wall clock, so a positional cut still
    # averages mostly zeros and reports ~0 % for a run that was pegged at 85 %
    # whenever it was actually integrating.
    #
    # Peak MEMORY keeps the whole series -- an allocation spike during
    # compile is still a real provisioning requirement.
    #
    # ``active_fraction`` is reported because it is informative in its own
    # right: it is the share of wall time the GPU was busy, so a short run
    # shows how much went to compile, and a long run that does NOT approach
    # 1.0 is host-bound (dispatch, I/O, chunk writes) rather than
    # compute-bound.
    active = [(u, p) for u, p in zip(util, power) if u > _ACTIVE_UTIL_PCT]
    au = [u for u, _ in active] or util
    ap = [p for _, p in active] or power
    return {
        "peak_mem_mib": max(mem),
        "peak_mem_gib": round(max(mem) / 1024, 2),
        "mem_total_gib": round(max(total) / 1024, 2) if total else None,
        "median_util_active_pct": round(statistics.median(au), 1),
        "max_util_pct": round(max(util), 1),
        "median_power_active_w": round(statistics.median(ap), 1),
        "active_fraction": round(len(active) / len(util), 3) if util else 0.0,
        "n_samples": len(mem),
        "n_active_samples": len(active),
    }


# Libraries whose version materially changes what a benchmark measures. All
# are editable installs, so the working tree IS the running code -- a report
# that does not say which tree it used cannot be reproduced or trusted.
_PROVENANCE_MODULES = ("jcm", "rrtmgp", "dinosaur", "mam4_jax", "m7_jax")


def _abs_pythonpath(pythonpath: str | None) -> str | None:
    """Absolute-ize every ``--pythonpath`` entry and drop empty ones.

    Two things, both load-bearing (Codex review on #1111):

    - ``--pythonpath`` is a CLI path argument, so a relative entry means
      "relative to where I invoked this tool" -- but the model subprocess
      runs with ``cwd=REPO``, not the caller's cwd. Left relative, the
      preflight probe (which inherits the caller's cwd) and the model run
      would resolve the SAME string to two different directories, so the
      preflight could pass while the real run still measured the wrong
      tree. Resolving here, once, before either subprocess sees the value,
      makes both agree by construction regardless of either one's cwd.
    - An EMPTY entry (``""``, from a stray leading/trailing/doubled
      ``os.pathsep`` -- in ``--pythonpath`` itself or in whatever
      ``PYTHONPATH`` the caller's shell already had) is not a no-op: in
      ``sys.path`` semantics an empty string means "the current directory",
      reintroducing the exact cwd ambiguity ``-P`` was added to remove, just
      through ``PYTHONPATH``'s own syntax instead of the implicit
      ``sys.path[0]`` that ``-P`` disables. Dropping it here removes that
      path entirely rather than leaving it to mean two different cwds again.

    Returns ``None`` for ``None``/empty/all-empty input, never ``""``, so a
    caller can test the result with a plain truthiness check.
    """
    if not pythonpath:
        return None
    entries = [os.path.abspath(p) for p in pythonpath.split(os.pathsep) if p]
    return os.pathsep.join(entries) if entries else None


def _pythonpath_jcm_root(pythonpath: str | None) -> pathlib.Path | None:
    """First ``--pythonpath`` entry that is itself a jcm checkout, if any.

    ``--pythonpath`` also pins library-only worktrees (jax-rrtmgp, dinosaur,
    mam4-jax) that carry no ``jcm`` package at all -- those must not be
    asserted against a resolved ``jcm`` path, so this returns ``None`` for
    them and the resolution check in :func:`_check_pythonpath_resolution` is
    skipped entirely (issue #1111's library-only case must keep working).
    """
    if not pythonpath:
        return None
    for entry in pythonpath.split(os.pathsep):
        root = pathlib.Path(entry)
        if (root / "jcm" / "__init__.py").is_file():
            return root
    return None


def _resolve_jcm_path(python: str, env: dict) -> str | None:
    """Where ``import jcm`` resolves under ``python``/``env``, or ``None``.

    Runs with ``-P`` (PYTHONSAFEPATH, requires the 3.11+ ``jcm`` already
    needs) for the same reason the model subprocess in :func:`run` does:
    without it, ``python -c``'s implicit ``sys.path[0]`` of ``''`` resolves to
    the CURRENT DIRECTORY, which would shadow ``PYTHONPATH`` exactly like
    plain ``-m``/``-c`` do -- making this very probe lie in the way issue
    #1111 describes.
    """
    probe = "import jcm, os\nprint(os.path.dirname(jcm.__file__))"
    try:
        r = subprocess.run([python, "-P", "-c", probe], capture_output=True,
                           text=True, timeout=60, env=env, check=False)
    except (subprocess.SubprocessError, OSError):
        return None
    return r.stdout.strip() or None


def _check_pythonpath_resolution(python: str, pythonpath: str | None,
                                 env: dict) -> dict:
    """Preflight: does ``import jcm`` actually honour ``--pythonpath``?

    Issue #1111: ``python -m jcm.main`` ran with ``cwd=REPO`` (the clone this
    tool lives in), and for ``-m`` the current directory sits on ``sys.path``
    AHEAD of ``PYTHONPATH`` -- so a ``--pythonpath`` naming a jcm worktree was
    silently ignored for ``jcm`` itself (only library-only entries, which the
    clone has no same-named package to shadow, were actually overridden). It
    was caught only because the report happens to record the resolved tree.

    This runs the identical resolution the model subprocess will use, BEFORE
    the GPU gate, so a mis-targeted run is refused in seconds rather than
    discovered after a 40-minute run. Returns the two fields the report and
    ``result.json`` always carry; raises (refusing to start) when
    ``--pythonpath`` named a jcm worktree the resolution did not honour.
    """
    resolved = _resolve_jcm_path(python, env)
    requested_root = _pythonpath_jcm_root(pythonpath)
    if requested_root is not None:
        resolved_parent = (pathlib.Path(resolved).resolve().parent
                           if resolved else None)
        if resolved_parent != requested_root.resolve():
            raise SystemExit(
                f"--pythonpath {pythonpath!r} names a jcm worktree at "
                f"{requested_root}, but the run would resolve `import jcm` "
                f"to {resolved or '(import failed)'} instead. cwd beats "
                "PYTHONPATH for `python -m`/`-c` unless the child runs with "
                "-P (jax-gcm#1111) -- refusing before claiming a GPU.")
    return {"resolved_jcm": resolved, "requested_pythonpath": pythonpath}


def _provenance(env: dict, python: str = None) -> dict:
    """Resolve each key library to a path + git SHA under the run's env.

    Runs a probe subprocess with the SAME interpreter and environment as the
    benchmark, so a ``PYTHONPATH`` override is reflected exactly as the run saw
    it. Both halves matter: the environment gives the override that was
    actually in force, and the interpreter matters because ``--python``
    routinely points at a different environment from the one running this
    wrapper (the micromamba env is not on PATH here). Probing
    ``sys.executable`` would happily attribute a benchmark to whichever
    ``jcm``/``rrtmgp`` the *wrapper* imports -- a provenance record that is
    confidently wrong is worse than none.

    ``-P`` is required here for the same ``cwd``-shadows-``PYTHONPATH`` reason
    as the model subprocess and :func:`_resolve_jcm_path` (#1111): this probe
    runs with ``cwd=REPO``, and without ``-P`` a ``jcm`` worktree on
    ``PYTHONPATH`` would be shadowed by the clone's own ``jcm`` package every
    time -- which is exactly how this bug produced a resolved-tree line that
    looked plausible but was wrong.
    """
    # Record a version alongside the path: a packaged (non-editable) install
    # has no git SHA, and "site-packages" alone does not identify what ran.
    probe = (
        "import importlib,importlib.metadata as md,os,json\n"
        "out={}\n"
        "for m in %r:\n"
        "    e={}\n"
        "    try:\n"
        "        e['path']=os.path.dirname(importlib.import_module(m).__file__)\n"
        "    except Exception as ex:\n"
        "        e['path']='unavailable: %%s' %% type(ex).__name__\n"
        "    for dist in (m, m.replace('_','-')):\n"
        "        try:\n"
        "            e['version']=md.version(dist); break\n"
        "        except Exception:\n"
        "            pass\n"
        "    out[m]=e\n"
        "print(json.dumps(out))" % (_PROVENANCE_MODULES,)
    )
    try:
        r = subprocess.run([python or sys.executable, "-P", "-c", probe],
                           capture_output=True, text=True, timeout=180,
                           env=env, cwd=str(REPO), check=False)
        found = json.loads(r.stdout.strip() or "{}")
    except (subprocess.SubprocessError, OSError, ValueError):
        return {}

    out = {}
    for mod, entry in found.items():
        path = entry.get("path", "")
        if isinstance(path, str) and os.path.isdir(path):
            for key, args in (("sha", ["rev-parse", "--short", "HEAD"]),
                              ("branch", ["rev-parse", "--abbrev-ref", "HEAD"])):
                g = subprocess.run(["git", "-C", path, *args],
                                   capture_output=True, text=True, timeout=30,
                                   check=False)
                if g.returncode == 0:
                    entry[key] = g.stdout.strip()
            d = subprocess.run(["git", "-C", path, "status", "--porcelain"],
                               capture_output=True, text=True, timeout=30,
                               check=False)
            if d.returncode == 0:
                entry["dirty"] = bool(d.stdout.strip())
        out[mod] = entry
    return out


def _require_free_gpu(idx: int, wait_s: float, allow_busy: bool) -> None:
    """Refuse to start unless the target GPU is genuinely idle.

    Waits rather than failing immediately (the documented remedy is "wait for
    a free card"), which also absorbs the second or two the driver takes to
    release memory after a previous run exits.
    """
    deadline = wait_s
    while True:
        g = next((x for x in gpu_table() if x["index"] == idx), None)
        if g is not None and is_free(g):
            return
        why = describe_gpu(idx)
        if allow_busy:
            print(f"warning: {why} -- proceeding because --allow-busy-gpu was "
                  "passed. The resulting timing is NOT trustworthy.",
                  file=sys.stderr)
            return
        if deadline <= 0:
            free = free_indices()
            raise SystemExit(
                f"{why}\n"
                "Benchmarks must run on a genuinely idle card: a shared GPU "
                "yields a wrong number that still looks plausible.\n"
                + (f"Free right now: {free}. Use --gpu {free[0]}."
                   if free else "No GPU is free right now.")
                + " Or --wait-for-gpu SECONDS, or --allow-busy-gpu to accept "
                  "an untrustworthy result."
            )
        step = min(30.0, deadline)
        print(f"{why} -- waiting {deadline:.0f}s more", file=sys.stderr)
        time.sleep(step)
        deadline -= step


def _hf_fetch(path: str, jcm_root: pathlib.Path = REPO) -> str:
    """Prefetch one mirror file, WITHOUT importing the ``jcm`` package.

    ``jcm.data.remote.fetch`` is the function we want, but reaching it as
    ``from jcm.data.remote import fetch`` executes ``jcm/__init__.py`` and
    with it JAX, dinosaur and every physics package. ``import jcm`` keeps
    the JAX backend uninitialised (#859, enforced by
    ``jcm/import_side_effects_test.py``), but the pre-gate path should not
    stake the gate on that invariant holding for every transitive
    dependency: one backend touch here and JAX preallocates ~75 % of the
    device, so the harness looks like a 61 GiB tenant to its own gate (a
    six-job sweep died that way). So load the module from its file with no
    package context: ``remote.py`` has no intra-package imports, which is
    what makes this safe, and it stays the single source of truth for the
    dataset id rather than being copied in here.

    ``jcm_root`` -- the tree whose ``remote.py``, and so whose pinned mirror
    commit, the run will read: see :func:`_compose_preset` for why it must be
    the SAME tree the model subprocess imports.
    """
    return _remote(jcm_root).fetch(path)


@functools.lru_cache(maxsize=1)
def _remote(jcm_root: pathlib.Path = REPO):
    """Load ``jcm/data/remote.py`` once, by file path (see :func:`_hf_fetch`)."""
    import importlib.util
    src = jcm_root / "jcm" / "data" / "remote.py"
    spec = importlib.util.spec_from_file_location("_jcm_remote", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mirror_revision(jcm_root: pathlib.Path = REPO) -> dict:
    """Return this run's mirror commit and its source, and export the commit.

    The model subprocess inherits ``os.environ``, so exporting makes it read
    exactly the commit the prefetch did. The source is read before the
    export, which would otherwise make every run look overridden. The commit
    is ``jcm_root``'s pin (:func:`_hf_fetch`), not this clone's.
    """
    remote = _remote(jcm_root)
    mirror = {"commit": remote.mirror_revision(),
              "source": remote.revision_source()}
    os.environ[remote.REVISION_ENV] = mirror["commit"]
    return mirror


def run(args) -> dict:
    preset = PRESETS[args.preset]
    days = args.days if args.days else args.months * 30
    chunk = args.chunk_days

    # Absolute-ize up front (see :func:`_abs_pythonpath`) so the preflight
    # probe and the model subprocess -- which run with different cwds --
    # agree on what a relative ``--pythonpath`` entry means. ``requested``
    # (the user's own ask, never including the REPO fallback below) is what
    # gets asserted against and recorded in ``result.json``.
    requested = _abs_pythonpath(args.pythonpath)
    args.pythonpath = requested

    # The PYTHONPATH the model subprocess will actually run under: an
    # explicit ``--pythonpath`` wins first (so a jcm/library worktree
    # override takes effect), THEN this clone (``REPO``), and only THEN
    # whatever PYTHONPATH the caller's shell already had ambient. That
    # middle position for REPO is deliberate, not incidental (Codex review
    # on #1111):
    #   - REPO must be resolvable at all: the model now runs with ``-P``
    #     (below), which removes cwd from ``sys.path`` -- so without this
    #     entry, a run with no ``--pythonpath`` would depend on whatever
    #     ``jcm`` the interpreter's site-packages happens to have installed,
    #     rather than THIS checkout, silently losing the guarantee
    #     ``cwd=REPO`` used to provide for free.
    #   - REPO must win over the ambient/inherited PYTHONPATH specifically:
    #     ``cwd=REPO`` used to sit AHEAD of all of PYTHONPATH (inherited or
    #     not), so if the caller's shell happens to already export a
    #     PYTHONPATH containing some OTHER jcm checkout, the historical
    #     default was still THIS repo -- putting REPO after the ambient
    #     entries here would silently flip that default to whichever jcm
    #     the shell's own PYTHONPATH happens to name, for a run that asked
    #     for no override at all.
    # ``_abs_pythonpath`` also normalizes the ambient value (absolute paths,
    # empty entries dropped) for the identical reason it normalizes
    # ``requested`` -- see its docstring.
    effective_pythonpath = os.pathsep.join(
        p for p in (requested, str(REPO),
                    _abs_pythonpath(os.environ.get("PYTHONPATH"))) if p)

    # Checked FIRST, before the (potentially slow, network-bound) data
    # prefetch and before the GPU gate: this is the cheapest possible check
    # (one subprocess, no network, no GPU) and a mismatch here is exactly the
    # issue #1111 failure mode -- previously discovered only after a run
    # completed, because cwd=REPO silently shadowed a jcm worktree named by
    # ``--pythonpath``. ``pythonpath_check`` is folded into ``result`` below
    # so the assertion that passed is also what the report/result.json record.
    env_check = dict(os.environ)
    env_check["PYTHONPATH"] = effective_pythonpath
    pythonpath_check = _check_pythonpath_resolution(
        args.python, requested, env_check)

    # The jcm tree the model subprocess will actually import: the requested
    # worktree when ``--pythonpath`` named one (the preflight above already
    # confirmed the resolution matches it), else this clone. Hydra
    # composition and the auto-input enumeration below must use THIS tree,
    # not unconditionally REPO -- a worktree that adds a Hydra key or changes
    # a BC reference must be checked against its own config (Codex review on
    # #1111): see :func:`_preset_data_files`.
    jcm_root = _pythonpath_jcm_root(requested) or REPO

    # Every file the preset names must be in hand BEFORE a GPU is claimed. A
    # preset referencing prepared boundary data is unusable wherever that
    # data is absent (a container, another machine), and finding out 20
    # minutes into a pod — after the image pull and the clone — wastes the
    # slot and the quota.
    #
    # ``hf://`` paths are DOWNLOADED here rather than merely checked. The
    # mirror bundles run to ~2 GB (t106_l95 oxidants), and jcm resolves them
    # lazily during model construction — which on this path is after the GPU
    # is claimed and the telemetry sampler is running. Pulling them first
    # keeps the download out of the timed region and turns an unreachable
    # mirror into an immediate refusal instead of a stall on a held card.
    #
    # The validated file references now live inside the ``+configuration`` yaml,
    # not in the override strings, so enumerate them from the COMPOSED config
    # (``auto``/``null`` inputs resolve lazily at build time and are skipped).
    #
    # ``args.extra`` is folded in FIRST so the preflight enumerates the SAME
    # inputs the real command (``[*preset, ..., *args.extra]`` below) will build
    # from: an ``--extra`` that nulls an auto input, or repoints a ``file`` key
    # at a local path, changes which bundles the run actually needs. Composing
    # the preset alone would prefetch (or fail offline on) bundles the effective
    # config never uses.
    mirror = _mirror_revision(jcm_root)
    files = _preset_data_files([*preset, *args.extra], jcm_root)
    missing = []
    for f in files:
        if f.startswith("hf://"):
            try:
                print(f"prefetching {f}", file=sys.stderr)
                _hf_fetch(f[len("hf://"):], jcm_root)
            except Exception as e:              # unreachable or absent
                missing.append(f"{f}  ({type(e).__name__}: {e})")
        elif not pathlib.Path(f).exists():
            missing.append(f)
    if missing:
        raise SystemExit(
            "preset references files that are not available here:\n  "
            + "\n  ".join(missing)
            + "\nSet $JCM_BC_DIR, or use a preset whose data is present.")

    # Gate first: a refused run must not leave directories behind.
    #
    # ``--gpu auto`` selects AND claims in one loop. Selecting with a separate
    # tool and then gating here leaves a window: on a busy shared box a card
    # reported free is routinely taken in the seconds before the gate runs,
    # and the run then dies having waited out its whole timeout on a card
    # that is no longer available. Re-picking on each poll fixes that.
    if str(args.gpu) == "auto":
        deadline = time.monotonic() + max(args.wait_for_gpu, 60.0)
        while True:
            free = free_indices()
            if free:
                args.gpu = free[0]
                break
            if time.monotonic() >= deadline:
                raise SystemExit(
                    "no GPU became free within --wait-for-gpu; nothing was "
                    "written. Re-run later or pass an explicit --gpu with "
                    "--allow-busy-gpu.")
            time.sleep(20)
    else:
        args.gpu = int(args.gpu)
    _require_free_gpu(args.gpu, wait_s=args.wait_for_gpu,
                      allow_busy=args.allow_busy_gpu)

    outdir = pathlib.Path(args.outdir) / (args.label or args.preset)
    outdir.mkdir(parents=True, exist_ok=True)

    # Model output (netCDF, checkpoints) goes somewhere disposable; the report,
    # log and telemetry stay in outdir. --keep-output writes it into outdir
    # instead and leaves it, for when a run needs inspecting after the fact.
    if args.keep_output:
        data_dir = outdir
    else:
        data_dir = (pathlib.Path(args.scratch_root)
                    / f"{args.label or args.preset}")
        if data_dir.exists():
            shutil.rmtree(data_dir, ignore_errors=True)
        data_dir.mkdir(parents=True, exist_ok=True)

    # A preset names a checkpoint only because its run group would otherwise
    # drop one into the cwd. Placing it in this run's ``data_dir`` (emptied
    # above) makes it per-run: a path shared between runs would be resumed by
    # the next benchmark, which would then time a stale or finished state.
    run_preset = [f"run.checkpoint_path={data_dir}/pyses.ckpt"
                  if o.startswith("run.checkpoint_path=") else o
                  for o in preset]
    overrides = [
        *run_preset,
        f"run.total_time={days}",
        f"run.chunk_days={chunk}",
        # save_interval must be <= chunk_days or the chunk write dies with an
        # IndexError from to_xarray() on an empty time axis.
        f"run.save_interval={min(args.save_interval, chunk)}",
        # A benchmark times fixed-length chunks of interval means; the
        # calendar-month stream run/longrun.yaml now defaults to (#901) would
        # refuse 5-day saves that cross month edges, and the per-chunk files
        # are what --keep-output keeps.
        "run.monthly_means=false",
        "run.save_chunks=true",
        # With --allow-unhealthy the driver keeps integrating past a health
        # gate trip. Timing stays valid when it does: XLA runs the same
        # compiled program over the same shapes regardless of the values in
        # them, so NaN arithmetic costs what finite arithmetic costs. What is
        # NOT valid is the science, so the report says so loudly.
        # ``++`` not ``+``/bare: run/longrun.yaml does NOT define this key
        # while run/pyses_year.yaml does, so a bare override dies with
        # "Key 'bail_on_unhealthy' is not in struct" on one and a bare ``+``
        # would die on the other. ``++`` adds-or-overrides either way.
        f"++run.bail_on_unhealthy={'false' if args.allow_unhealthy else 'true'}",
        f"run.output_prefix={data_dir}/state",
        f"hydra.run.dir={data_dir}",
        *args.extra,
    ]
    # ``-P`` (PYTHONSAFEPATH): without it, ``python -m`` puts ``cwd=REPO`` on
    # ``sys.path`` AHEAD of ``PYTHONPATH``, so a ``--pythonpath`` naming a jcm
    # worktree is silently shadowed by the clone's own ``jcm`` package (#1111)
    # -- only library-only entries (which the clone has no same-named package
    # to shadow) were ever actually overridden. ``-P`` removes cwd from
    # ``sys.path`` so ``PYTHONPATH`` wins for jcm too, matching what
    # :func:`_check_pythonpath_resolution` already verified before the GPU
    # gate -- and ``effective_pythonpath`` (below) keeps REPO itself
    # resolvable as the floor of that same PYTHONPATH, so removing cwd does
    # not strand the no-override default on whatever the interpreter's own
    # site-packages happens to have installed. ``cwd=REPO`` below is
    # otherwise unaffected -- every path jcm.main is given (outdir, data_dir,
    # hydra.run.dir) is already absolute.
    cmd = [args.python, "-P", "-m", "jcm.main", *overrides]

    env_note = {}
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    # The SAME effective PYTHONPATH the preflight already probed above --
    # recomputing or reconditioning it here would risk the two disagreeing.
    env["PYTHONPATH"] = effective_pythonpath
    env_note["PYTHONPATH"] = effective_pythonpath
    # Precision belongs in the report, not in an invisible shell export: it
    # changes BOTH memory and speed, so a sweep that mixes it is not
    # internally comparable, and a number quoted without it is unreadable.
    # f32 is required above T63 (the f64 model saturates an 80 GiB card at
    # ~62 GiB and OOMs at T106/T119 L95) and is forward-only — MAM4
    # microphysics gradients are non-finite in f32, which is fine for a
    # benchmark and not for a training run. Each JAM aerosol core reads its
    # own variable when it is built and sets the whole process's precision
    # from it (``ModalMicrophysicsTerm.configure_core_execution``), so both
    # are set: the one the preset's core does not read changes nothing.
    for var in CORE_X64_VARS:
        env[var] = "0" if args.f32 else "1"
        env_note[var] = env[var]
    if sys.platform == "darwin" and not shutil.which("nvidia-smi"):
        env.setdefault("JAX_PLATFORMS", "mps")
        env.setdefault("JAX_MPS_ASYNC_DISPATCH", "1")
        env.setdefault("JAX_MPS_CACHE_LIMIT_BYTES", str(1024 * 1024 * 1024))
        env_note["JAX_PLATFORMS"] = env["JAX_PLATFORMS"]
        env_note["JAX_MPS_ASYNC_DISPATCH"] = env["JAX_MPS_ASYNC_DISPATCH"]
        env_note["JAX_MPS_CACHE_LIMIT_BYTES"] = env["JAX_MPS_CACHE_LIMIT_BYTES"]

    log_path = outdir / "run.log"
    gpu_path = outdir / "gpu.csv"
    stop = threading.Event()
    sampler = threading.Thread(target=_gpu_sampler,
                               args=(args.gpu, gpu_path, stop), daemon=True)
    sampler.start()

    t0 = time.time()
    with log_path.open("w") as fh:
        fh.write(f"data mirror revision: {mirror['commit']} "
                 f"({mirror['source']})\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=REPO, env=env, stdout=fh,
                              stderr=subprocess.STDOUT, check=False)
    wall_total = time.time() - t0
    stop.set()
    sampler.join(timeout=30)

    log = log_path.read_text()
    walls = parse_walls(log)
    nan_hits = [(int(a), int(b)) for a, b in _NAN_RE.findall(log)]
    last_day = max((int(d) for d in _SAVED_RE.findall(log)), default=0)

    result = {
        "label": args.label or args.preset,
        "preset": args.preset,
        "months": args.months,
        "requested_days": days,
        "completed_days": last_day,
        "chunk_days": chunk,
        "gpu_index": args.gpu,
        "gpu_name": _gpu_name(args.gpu),
        "exit_code": proc.returncode,
        "total_wall_s": round(wall_total, 1),
        "unhealthy": bool(_UNHEALTHY_RE.search(log)),
        # A run that stopped early is not a benchmark of the requested
        # workload even if every chunk it did finish looked healthy.
        "truncated": last_day < days,
        "allow_unhealthy": bool(args.allow_unhealthy),
        "nan_any": any(n > 0 for n, _ in nan_hits),
        "nan_max_vars": max((n for n, _ in nan_hits), default=0),
        "nan_total_vars": nan_hits[0][1] if nan_hits else None,
        "overrides": overrides,
        "env": env_note,
        "provenance": _provenance(env, args.python),
        "data_mirror_revision": mirror,
        # Recorded even when --pythonpath carried only library-only entries
        # (resolved_jcm is then just the clone, as expected) -- the mismatch
        # case itself already raised out of run() before any of this was
        # built (see the preflight call at the top of this function).
        **pythonpath_check,
        **analyse_chunks(walls, chunk, tol=args.tol),
        "gpu": _summarize_gpu(gpu_path),
    }
    # Reclaim the model output. Deliberately AFTER the log has been parsed and
    # the report written, and skipped when the run was unhealthy so a failure
    # can still be investigated -- deleting the evidence of a bad run is how
    # you end up unable to explain it.
    if not args.keep_output and data_dir != outdir:
        if should_keep_output(result):
            result["output_kept_at"] = str(data_dir)
            print(f"run did not complete cleanly — model output kept at "
                  f"{data_dir} for investigation", file=sys.stderr)
        else:
            freed = _dir_size_mib(data_dir)
            shutil.rmtree(data_dir, ignore_errors=True)
            result["output_removed_mib"] = round(freed, 1)
    # Written last, so the report can state what happened to the output.
    (outdir / "result.json").write_text(json.dumps(result, indent=2))
    (outdir / "report.md").write_text(_report(result))
    return result


def should_keep_output(result: dict) -> bool:  # noqa: D401
    """Whether a benchmark's model output is worth keeping.

    Only a run that completed cleanly is safe to discard: its numbers are in
    the report and the fields were never the point. Anything that failed,
    NaN'd, tripped the health gate or stopped short keeps its output, because
    deleting the evidence of a failure is how you end up unable to explain it.
    """
    return bool(result.get("nan_any") or result.get("unhealthy")
                or result.get("truncated") or result.get("exit_code", 0) != 0)


def _dir_size_mib(d: pathlib.Path) -> float:
    total = 0
    for f in d.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            pass
    return total / (1024 * 1024)


def _gpu_name(idx: int) -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--id={idx}", "--query-gpu=name",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=False)
        if out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    if sys.platform == "darwin":
        for dev in apple_gpu_devices():
            if dev["index"] == idx:
                return str(dev["name"])
    return "unknown"


def _precision_label(env: dict) -> str:
    """``f32`` / ``f64`` from the core precision variables the run was given.

    Read as the cores read them (``configure_core_execution``): ``0`` is
    float32, any other value float64, and a variable the run was not given is
    at its core's default, float64. A report that carries only MAM4's
    variable ran an M7 preset in float64, so it reads ``mixed``, with the
    variables named. ``M7_JAX_CORE_DTYPE``, which runs the M7 core alone in
    float32 inside a float64 host, is named when the run was given it.
    """
    values = {v: env.get(v, "1") for v in CORE_X64_VARS}
    kinds = {"f32" if v == "0" else "f64" for v in values.values()}
    label = kinds.pop() if len(kinds) == 1 else "mixed"
    names = [f"{k}={v}" for k, v in values.items()]
    if "M7_JAX_CORE_DTYPE" in env:
        names.append(f"M7_JAX_CORE_DTYPE={env['M7_JAX_CORE_DTYPE']}")
    return f"{label} ({', '.join(names)})"


def _report(r: dict) -> str:
    g = r.get("gpu") or {}
    lines = [
        f"# jcm benchmark — {r['label']}",
        "",
        f"- preset: `{r['preset']}`",
        f"- GPU {r['gpu_index']}: {r['gpu_name']}",
        f"- precision: {_precision_label(r.get('env', {}))}",
        f"- requested {r['requested_days']} d, "
        f"completed {r['completed_days']} d",
        f"- exit code: {r['exit_code']}",
        f"- data mirror revision: "
        f"{r.get('data_mirror_revision', {}).get('commit', '?')}",
        "",
        "## Throughput",
        "",
    ]
    if r.get("converged") is None:
        lines.append("No chunk timings parsed — the run did not get that far.")
    elif r.get("s_per_sim_day"):
        status = "converged" if r["converged"] else "**NOT CONVERGED**"
        lines += [
            f"**{r['sim_days_per_hour']} sim days/hr** "
            f"({r['s_per_sim_day']} s per sim day, "
            f"{r['sim_years_per_day']} sim years/day) — {status}",
            "",
            f"- {r['reason']}",
            f"- compile chunk: {r['compile_chunk_s']} s (discarded)",
            f"- per-chunk walls: {r['chunk_walls_s']}",
        ]
    else:
        lines.append(f"Not enough chunks: {r.get('reason')}")
    prov = r.get("provenance") or {}
    # The header covers both: per-library provenance (sha/version/path) AND,
    # whenever --pythonpath was given, the #1111 resolution assertion that
    # the preflight already checked before the GPU gate -- shown even when
    # ``prov`` itself is empty (e.g. a mocked/best-effort probe) so a
    # requested worktree is never silently left off the report.
    if prov or r.get("requested_pythonpath"):
        lines += ["", "## Code measured", ""]
        for mod, e in sorted(prov.items()):
            dirty = " **+uncommitted**" if e.get("dirty") else ""
            if e.get("sha"):
                what = f"{e['sha']} ({e.get('branch', '?')}){dirty}"
            else:
                what = f"v{e.get('version', '?')} (packaged)"
            lines.append(f"- `{mod}` {what} — `{e.get('path')}`")
        if r.get("requested_pythonpath"):
            lines.append(
                f"- `--pythonpath` requested `{r['requested_pythonpath']}` "
                f"— `jcm` resolved to `{r.get('resolved_jcm')}`")
    lines += ["", "## GPU", ""]
    if g:
        lines += [
            f"- peak memory: {g['peak_mem_gib']} GiB of "
            f"{g['mem_total_gib']} GiB",
            f"- median utilisation while active: "
            f"{g['median_util_active_pct']} % (max {g['max_util_pct']} %)",
            f"- median power while active: {g['median_power_active_w']} W",
            f"- GPU busy for {g['active_fraction']:.0%} of wall time "
            f"({g['n_active_samples']}/{g['n_samples']} samples)",
        ]
    else:
        lines.append("No GPU telemetry collected.")
    if r.get("output_removed_mib") is not None:
        lines += ["", "## Output", "",
                  f"- model netCDF discarded after the report was written "
                  f"({r['output_removed_mib']:.0f} MiB reclaimed) — a "
                  f"benchmark needs the timings, not the fields. "
                  f"`--keep-output` to retain them."]
    elif r.get("output_kept_at"):
        lines += ["", "## Output", "",
                  f"- **kept** at `{r['output_kept_at']}` because the run was "
                  f"unhealthy — investigate before deleting."]
    lines += ["", "## Health", ""]
    bad = []
    if r["nan_any"]:
        bad.append(f"**NaN detected** — up to {r['nan_max_vars']}/"
                   f"{r['nan_total_vars']} variables.")
    if r.get("unhealthy"):
        bad.append("**Health gate tripped** (temperature range / q_max, not "
                   "necessarily NaN) — the run was stopped early.")
    if r.get("truncated"):
        bad.append(f"**Truncated** — completed {r['completed_days']} of "
                   f"{r['requested_days']} requested days.")
    if bad and r.get("allow_unhealthy"):
        lines += bad + [
            "", "**Run with `--allow-unhealthy`: the timing below is a "
            "deliberate COMPUTE-COST measurement of a configuration already "
            "known to be unstable.** XLA executes the same compiled program "
            "over the same shapes whatever the values, so the throughput is "
            "valid; the simulated fields are not. Do not use this run for "
            "anything scientific."]
    elif bad:
        lines += bad + [
            "", "Timing from a run that did not complete the requested "
            "workload healthily is not a valid benchmark: fix the "
            "configuration and re-run."]
    else:
        lines.append("Completed the full request with no NaN and no health "
                     "gate trip.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--preset", required=True, choices=sorted(PRESETS))
    p.add_argument("--months", type=int, default=1,
                   help="1 for the short benchmark, 12 for the long one "
                        "(a 'month' is 30 days here)")
    p.add_argument("--days", type=int, default=None,
                   help="explicit sim-day count; overrides --months")
    p.add_argument("--gpu", required=True,
                   help="GPU index, or 'auto' to select and claim a free card "
                        "in one operation (avoids the select-then-gate race "
                        "on a busy shared box)")
    p.add_argument("--label", default=None)
    p.add_argument("--chunk-days", type=int, default=5,
                   help="5 gives several post-compile chunks in a 30-day run")
    p.add_argument("--save-interval", type=int, default=5)
    p.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    p.add_argument("--python", default=DEFAULT_PY)
    p.add_argument("--pythonpath", default=None,
                   help="prepend a library worktree (editable-install A/B)")
    p.add_argument("--allow-unhealthy", action="store_true",
                   help="keep integrating past NaN / health-gate trips and "
                        "report the throughput anyway. For measuring COMPUTE "
                        "COST of a configuration already known to be "
                        "unstable; the fields are meaningless.")
    p.add_argument("--f32", action="store_true",
                   help="MAM4_JAX_ENABLE_X64=0 and M7_JAX_ENABLE_X64=0 — "
                        "required above T63; forward-only (MAM4 gradients are "
                        "non-finite in f32)")
    p.add_argument("--tol", type=float, default=DEFAULT_TOL,
                   help="chunk-to-chunk agreement required to call a rate "
                        # %% : argparse %-expands help strings
                        f"converged (default {DEFAULT_TOL:.0%})".replace(
                            "%", "%%"))
    p.add_argument("--keep-output", action="store_true",
                   help="write model netCDF into the result directory and "
                        "keep it; default is a disposable scratch dir that is "
                        "removed once the report is written")
    p.add_argument("--scratch-root", default=str(DEFAULT_SCRATCH_ROOT),
                   help=f"disposable model-output root "
                        f"(default {DEFAULT_SCRATCH_ROOT}; "
                        "override with $JCM_BENCH_SCRATCH)")
    p.add_argument("--wait-for-gpu", type=float, default=120.0,
                   help="seconds to wait for the target GPU to become free "
                        "before giving up (default 120)")
    p.add_argument("--allow-busy-gpu", action="store_true",
                   help="run even if the GPU is in use; the timing will NOT "
                        "be trustworthy")
    p.add_argument("--extra", nargs="*", default=[],
                   help="additional raw Hydra overrides")
    args = p.parse_args(argv)

    if not shutil.which("nvidia-smi") and not apple_gpu_devices():
        print("warning: nvidia-smi not found; no GPU telemetry",
              file=sys.stderr)
    r = run(args)
    print((pathlib.Path(args.outdir) /
           (args.label or args.preset) / "report.md").read_text())
    ok = r["exit_code"] == 0 and (
        r.get("allow_unhealthy")
        or not (r["nan_any"] or r.get("unhealthy") or r.get("truncated")))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
