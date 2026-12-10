"""Forcing-side assembly of a :class:`jcm.forcing.ForcingData` from config.

The single home for composing a boundary-forcing struct out of a resolved
``forcing`` config + model ``coords``: the ``auto`` emission resolution, the
per-product ``{year}``/``hf://`` resolution (incl. ``_resolve_data_path``'s
provenance-recording fetch and the packaged/mirror auto-ozone/terrain
discovery), the merge-compatibility guard, and the ozone / emissions / dms /
dust / oxidant / MACv2 attach chain. Both the CLI door
(:func:`jcm.runners.build_forcing`, a thin config-unpacker) and the Python door
(:meth:`jcm.forcing.ForcingData.from_bundles`) drive :func:`build_forcing`
here, so the two provably agree pytree-for-pytree (#751; the equivalence test
in ``forcing_test``).

This module is the shared engine and depends only on :mod:`jcm.forcing` /
:mod:`jcm.data` — never on the CLI adapter (:mod:`jcm.runners`). The runner
holds the cfg dispatch plus the pySES column-sampling branch (deliberately not
unified — it delegates to ``attach_jam_forcing`` but shares the resolution
helpers here); tests that stub the resolution helpers patch them on THIS
module, which reaches both doors.
"""

from __future__ import annotations

import functools
import logging

from jcm import provenance
from jcm.data import input_resolution as ir
from jcm.data import mirror_manifest as mm
from jcm.forcing import PRESCRIBED_FLUX_FILE_VARS
from jcm.forcing import expand_yearly_files as _expand_years
from jcm.forcing import open_yearly_files

logger = logging.getLogger(__name__)

#: The prescribed-emission forcing keys that honour the ``auto`` convention:
#: ``auto`` resolves each to its per-grid HF bundle (via the mirror manifest)
#: when a prognostic-aerosol (JAM) package is active. The manifest is the
#: read-side single source of truth for whether a given key's bundle exists on a
#: grid (:func:`mm.is_published`); this is only the set of keys to iterate.
_EMISSION_AUTO_KEYS = ("emissions_file", "dms_file", "dust_file",
                       "dust_preferential_file", "dust_soil_types_file",
                       "dust_regions_file", "dust_roughness_file",
                       "dust_msg_file", "oxidants_file", "volcanic_file")

#: The Tegen dust inputs that must arrive together: ``mo_ham_dust.f90`` aborts
#: without any of them, and running with the soil textures, preferential sources
#: or tuning regions missing would silently emit an all-coarse, untuned flux.
#: The roughness map is NOT here — the Fortran reads it only when
#: ``ndurough = 0``, so it is the one channel with a real opt-out.
_DUST_REQUIRED_KEYS = ("dust_preferential_file", "dust_soil_types_file",
                       "dust_regions_file")

#: Every key that only supports ``dust_file``. They follow it: resolving them
#: when dust is off would fetch maps the run never opens, and counting them as
#: sources would hide the zero-emission warning. ``dust_msg_file`` (ndust=5's
#: MSG-SEVIRI map, jax-gcm#1017) is here for the same "follows dust_file"
#: reason, but — unlike the roughness map — its own forcing-group default is
#: ``null``, not ``auto`` (see ``jcm/config/forcing/default.yaml``): only
#: ndust = 5 reads it.
DUST_COMPANION_KEYS = (*_DUST_REQUIRED_KEYS, "dust_roughness_file",
                       "dust_msg_file")


#: Forcing key of the MACv2 natural-aerosol background bundle, and the class
#: name of the one term that reads it. ``auto`` resolves the key only when the
#: composed physics includes that term (see :func:`_composes_natural_aerosol`).
NATURAL_AEROSOL_KEY = "natural_aerosol_file"
_NATURAL_AEROSOL_TERM = "Macv2NaturalAerosol"


# ---------------------------------------------------------------------------
# small config/path helpers (shared by the attach chain)
# ---------------------------------------------------------------------------

def _resolve_data_path(path):
    """Resolve a boundary-file path from config.

    ``hf://<path-in-dataset>`` fetches (or reuses from the local HF cache)
    the file from the project data mirror via :mod:`jcm.data.remote`, e.g.
    ``hf://bundles/t63/terrain.nc``. ``pkg://data/...`` resolves inside the
    installed jcm package. Anything else passes through
    unchanged. Fetch on a login/head node first — compute nodes usually
    have no internet, but a warm cache needs none.

    The ``hf://`` scheme is parsed in ONE place —
    :func:`jcm.data.input_resolution._fetch_path` — this wrapper adds the
    provenance recording (fetched pairs and plain local paths) and recurses
    element-wise over lists so each element records its own provenance.
    """
    if ir._is_seq(path):
        # emissions_file may be a list of paths (incl. Hydra ListConfig).
        # Mappings/bytes fail _is_seq and pass through untouched — iterating
        # them would silently turn a mis-typed config into a list of keys/ints.
        return [_resolve_data_path(p) for p in path]

    def _fetch(rel):
        from jcm.data.remote import fetch
        resolved = fetch(rel)
        provenance.record_input(f"hf://{rel}", resolved)
        return resolved

    resolved = ir._fetch_path(path, _fetch)
    if isinstance(path, str) and path.startswith("pkg://"):
        provenance.record_input(path, resolved)
    if isinstance(resolved, str) and resolved == path:
        provenance.record_input(path)   # plain path; hf:// recorded in _fetch
    return resolved


def _resolve_auto_ozone(coords):
    """Find an ozone climatology matching the model grid.

    Two-stage discovery: (1) the packaged ``ozone_packaged`` product
    (``jcm/data/bc/*/ozone.nc``) shape-matched on (nlev, nlat, nlon) via the one
    packaged-product mechanism (:func:`jcm.data.input_resolution.
    resolve_packaged`); (2) the data mirror's per-grid ``bundles/<grid>_l<nlev>/
    ozone_pd.nc`` (cache-first fetch — works offline once cached; the loader
    rejects any grid mismatch). Grid identity is then fully validated by
    ``OzoneClimatology.from_file``.

    **Raises** when neither stage resolves on a hybrid grid, the same rule
    ``terrain.kind=auto`` follows: a silently substituted ozone climatology
    corrupts the run just as a substituted terrain does — the analytic profile
    carries ~7.6× the tropospheric ozone column and biases clear-sky OLR ~12
    W/m² low. The mirror fetch is attempted for *any* grid, as before (the
    manifest's grid list can lag what is staged); the manifest is consulted
    only to classify the failure, because the remedies differ — an unpublished
    combination is a missing *product* (build one), a published one that will
    not fetch is a *transport* failure (warm the cache). Take the analytic
    profile deliberately with ``forcing.ozone_file=analytic``.

    Returns ``None`` on a **sigma** grid, the one non-error case: every ozone
    product (packaged and mirror alike) is written by
    ``jcm.data.bc.interpolate_ozone`` onto the model's *hybrid*-level centre
    pressures and mapped level-for-level, so a sigma grid that merely shares a
    published (token, nlev) would wire stratospheric-pressure ozone onto
    unrelated sigma levels — the same silent corruption the oxidant gate rejects.
    No hybrid-free product exists for the caller to have configured, so this
    warns and falls back rather than demanding an opt-out from every sigma run.
    """
    if _vertical_kind(coords) != "hybrid":
        logger.warning(
            "forcing.ozone_file=auto on a %s-vertical grid — the packaged and "
            "mirror ozone products are interpolated onto hybrid-level pressures "
            "and would be mapped level-for-level onto unrelated sigma levels. "
            "Falling back to the ANALYTIC ozone profile; supply an on-grid "
            "forcing.ozone_file (built for this vertical grid) for production "
            "radiation.",
            _vertical_kind(coords),
        )
        return None
    reject_user_hybrid_for_mirror_data(coords, "forcing.ozone_file=auto")
    nlon, nlat = (int(v) for v in coords.horizontal.nodal_shape)
    nlev = int(coords.nodal_shape[0])
    manifest = mm.load_manifest()
    packaged = ir.resolve_packaged(manifest, "ozone_packaged",
                                   nlev=nlev, nlat=nlat, nlon=nlon)
    if packaged is not None:
        return packaged
    token = _grid_token(coords)
    product = mm.product_for_key(manifest, "ozone_file")
    if product is None:
        # Same guard tools/benchmark.py applies: the manifest declares no auto
        # ozone product, so there is nothing to fetch and no path to name.
        raise FileNotFoundError(
            "forcing.ozone_file=auto: no packaged ozone matches this grid "
            f"({nlon}x{nlat}, {nlev} levels) and the mirror manifest declares "
            "no automatic ozone product at all. Point forcing.ozone_file at a "
            "climatology, or set forcing.ozone_file=analytic."
        )
    rel = mm.bundle_path(manifest, product, token, nlev)
    from jcm.data.remote import fetch
    try:
        return str(fetch(rel))
    except Exception as e:  # noqa: BLE001 — re-raised with the remedy
        # The fetch is attempted for ANY grid — the manifest's grid list can
        # lag what is actually staged, and a user may have staged their own
        # bundle — so publication is consulted only to say WHICH failure this
        # was, and therefore which remedy applies.
        if mm.is_published(manifest, product, token, nlev, "hybrid"):
            raise RuntimeError(
                f"forcing.ozone_file=auto: {rel} is published but could not "
                f"be fetched ({type(e).__name__}: {e}). That is a transport "
                "failure, not a missing product: warm the Hugging Face cache "
                "on a networked node (or point HF_HOME at one that already "
                "holds it) and retry. forcing.ozone_file=analytic opts out of "
                "the climatology instead."
            ) from e
        raise FileNotFoundError(
            f"forcing.ozone_file=auto: no packaged ozone matches this grid "
            f"({nlon}x{nlat}, {nlev} levels) and the data mirror carries no "
            f"{rel} ({type(e).__name__}: {e}). Build one with "
            "jcm.data.bc.interpolate_ozone and point forcing.ozone_file at "
            "it, or set forcing.ozone_file=analytic to accept the analytic "
            "profile (~7.6x the tropospheric ozone column; clear-sky OLR "
            "~12 W/m2 low)."
        ) from e


def _resolve_auto_terrain(coords):
    """Native-grid terrain path for ``terrain.kind: auto``.

    Terrain must be NATIVE to the model grid: horizontally interpolating
    a coarser file breaks the Lott-Miller SSO sub-grid orography fields
    (shape mismatch inside the column vmap). Stages: the packaged
    ``terrain_packaged`` product (``jcm/data/bc/*/terrain.nc``) shape-matched on
    (nlat, nlon) via :func:`jcm.data.input_resolution.resolve_packaged`, then the
    mirror's ``bundles/<grid>/terrain.nc``. Raises when neither exists, because a
    silently substituted terrain corrupts the run.
    """
    nlon, nlat = (int(v) for v in coords.horizontal.nodal_shape)
    packaged = ir.resolve_packaged(mm.load_manifest(), "terrain_packaged",
                                   nlat=nlat, nlon=nlon)
    # Recorded like every other resolved input, so provenance lists it.
    if packaged is not None:
        provenance.record_input(packaged)
        return packaged
    token = _grid_token(coords)
    from jcm.data.remote import bundle_file
    try:
        resolved = str(bundle_file(token, "terrain.nc"))
        provenance.record_input(f"hf://bundles/{token}/terrain.nc", resolved)
        return resolved
    except Exception as e:  # noqa: BLE001
        raise FileNotFoundError(
            f"terrain.kind=auto: no packaged terrain matches "
            f"({nlon}x{nlat}) and the mirror fetch of "
            f"bundles/{token}/terrain.nc failed: {e}"
        ) from e


def _forcing_products(file_spec, years, available, *, persist="strict",
                      key="emissions_file"):
    """Split a forcing spec into per-product, year-expanded file sets.

    Thin adapter over :func:`jcm.data.input_resolution.forcing_products` — the
    single home for the list-into-products split + ``{year}`` coverage rule
    (requested years outside ``available`` raise unless ``persist`` is
    ``hold``, #900).
    """
    return ir.forcing_products(file_spec, years, available, persist=persist,
                               key=key)


def _persist(forcing_cfg, key: str):
    """Return the declared ``persist`` policy of one forcing input (default strict).

    ``key`` is the forcing key the input comes from (``file``,
    ``ozone_file``, ...); its knob is :func:`jcm.data.input_resolution.
    persist_key_for` (``forcing.persist``, ``forcing.ozone_persist``, ...).
    A list (``emissions_persist``, one per product) is returned as a list.
    """
    knob = ir.persist_key_for(key)[len("forcing."):]
    value = (forcing_cfg.get(knob, ir.PERSIST_STRICT)
             if forcing_cfg is not None else ir.PERSIST_STRICT)
    if value is None:
        return ir.PERSIST_STRICT
    if ir._is_seq(value):
        return [ir.check_persist(v, f"forcing.{knob}") for v in value]
    return ir.check_persist(value, f"forcing.{knob}")


def _monthly_anchors(forcing_cfg):
    """Return the declared ``forcing.monthly_anchors`` mode (#902).

    ``"mid_month"`` (default — ECHAM's mid-month reconstruction) or
    ``"month_start"`` (the pre-#902 held-from-the-1st behaviour); shared by
    every WRAP_YEAR surface/ozone/oxidant attach below so one knob controls
    all of them. Emissions and the Tegen dust-source/roughness climatology
    are NOT affected: they pin ``"month_start"`` at their own reader, never
    reading this knob (interval totals and a Fortran-matched stepped
    climatology respectively — see ``read_anthropogenic_emissions`` /
    ``read_dust_source``).
    """
    value = (forcing_cfg.get("monthly_anchors", "mid_month")
             if forcing_cfg is not None else "mid_month")
    from jcm.forcing import anchors_code
    anchors_code(value, config_key="forcing.monthly_anchors")
    return value


def _open_forcing_dataset(path):
    """Open one product's file(s) as a single xarray dataset.

    A product may be a list of yearly files (a ``{year}`` expansion) — those
    share one time axis and are concatenated with
    ``open_mfdataset(combine="by_coords")``. A scalar path opens directly.
    """
    import xarray as xr
    if isinstance(path, (list, tuple)):
        paths = [str(p) for p in path]
        return (open_yearly_files(paths) if len(paths) > 1
                else xr.open_dataset(paths[0]))
    return xr.open_dataset(str(path))


def _product_available_years(forcing_cfg, key: str):
    """Per-product source coverage, falling back to ``available_years``.

    A preset can mix yearly products with different coverages (e.g.
    ``forcing_era5`` surface files run to 2024 while the FZJ ``ozone_amip``
    and CEDS ``emissions_amip`` bundles both end in 2022); a per-product
    override (``ozone_available_years`` / ``emissions_available_years`` /
    ``oxidants_available_years``) keeps each pattern's expansion inside the
    files that actually exist; requested years beyond it raise unless the
    product declares ``*_persist: hold`` (#900). ``key`` selects the
    override; any product without one shares the top-level
    ``available_years``.
    """
    avail = forcing_cfg.get(key, None)
    return avail if avail is not None else forcing_cfg.get(
        "available_years", None)


def _model_latlon_deg(coords):
    """Model nodal latitudes/longitudes in degrees (dinosaur stores radians)."""
    import numpy as np
    lat_deg = np.asarray(coords.horizontal.latitudes) * 180.0 / np.pi
    lon_deg = np.asarray(coords.horizontal.longitudes) * 180.0 / np.pi
    return lat_deg, lon_deg


def _ensure_parent_forcing(forcing, coords):
    """Build the aquaplanet parent ``ForcingData`` when ``kind: default``.

    Same rationale as ``_attach_ozone``: ``default_forcing`` preserves the
    cos²-latitude SST climatology that ``ForcingData.zeros`` would silently
    replace with a uniform 288.15 K placeholder.
    """
    if forcing is not None:
        return forcing
    from jcm.forcing import default_forcing
    return default_forcing(coords.horizontal)


def _grid_token(coords) -> str:
    """Mirror grid token (``"t63"``) for the model's horizontal grid.

    Derived from the spectral resolution (truncation =
    ``total_wavenumbers - 2``, the same relation ``utils.get_coords``
    uses), so no hand-maintained table can go stale; whether the mirror
    actually carries the grid is decided by the fetch itself.
    """
    return f"t{int(coords.horizontal.total_wavenumbers) - 2}"


def _vertical_kind(coords) -> str:
    """Coordinate family (``"hybrid"``/``"sigma"``) of the model's vertical grid.

    Gates the level-resolved ``auto`` products (oxidants, ozone), which the data
    mirror interpolates onto hybrid-level pressures and maps level-for-level: a
    sigma grid must NOT pull a hybrid bundle that merely shares its (token, nlev).
    Uses the same ``HybridCoordinates`` test as
    :func:`jcm.forcing.validate_oxidant_levels` so the availability gate and the
    (sigma-skipping) coefficient validator classify a grid identically.
    """
    from dinosaur.hybrid_coordinates import HybridCoordinates
    return "hybrid" if isinstance(coords.vertical, HybridCoordinates) else "sigma"


def _is_user_hybrid(coords) -> bool:
    """Whether the model's vertical is a hybrid table other than ECHAM's built-ins."""
    if _vertical_kind(coords) != "hybrid":
        return False
    from jcm.physics.echam.echam_levels import is_builtin_table
    return not is_builtin_table(coords.vertical)


def _level_resolved_mirror_path(path) -> bool:
    """Whether ``path`` names a published level-resolved product (mirror or packaged).

    Recognises the same three spellings as the alignment lookup
    (``hf://<rel>``, the Hugging Face cache copy ``fetch`` returns, a packaged
    file under ``jcm``) and then asks the manifest whether the product is
    level-resolved. A copy saved elsewhere is a user file.
    """
    from pathlib import Path
    manifest = mm.load_manifest()
    rel = ir._mirror_relative(path, manifest, Path(__file__).resolve().parent)
    if rel is None:
        return False
    return any(rec["levels"] and ir._template_regex(rec["path"]).match(rel)
               for rec in manifest["products"].values())


def check_oxidants_on_model_levels(coords, paths, ds) -> None:
    """Refuse an oxidant file that cannot be shown to be on the model's levels.

    Every route by which oxidants reach the model (``auto``, an explicit
    ``hf://bundles/...`` path, a local file, ``ForcingData.from_bundles``) ends
    at :func:`_attach_oxidants`, and none interpolates vertically: the file is
    mapped level for level. Where the file carries ``hyam``/``hybm`` they are
    compared with the model's by :func:`jcm.forcing.validate_oxidant_levels`,
    for built-in and user tables alike. Where it carries none, a published
    bundle (which is on a built-in table) is refused on a user table, while a
    local file is accepted: naming it is the user's statement that it is on
    their levels, and nothing in it can contradict that. (Ozone makes the same
    two checks in ``OzoneClimatology.from_file``.)

    Raises:
        ValueError: a published bundle without a vertical coordinate on a user
            table.

    """
    if "hyam" in ds and "hybm" in ds:
        return
    path_list = list(paths) if isinstance(paths, (list, tuple)) else [paths]
    if _is_user_hybrid(coords) and any(
            _level_resolved_mirror_path(p) for p in path_list):
        raise ValueError(
            f"forcing.oxidants_file {path_list[0]!r} is a published "
            "level-resolved bundle, on one of ECHAM's built-in tables, but "
            "this grid's levels are a user table (grid.level_table) and the "
            "file carries no vertical coordinate (hyam/hybm) to check. Supply "
            "a file built on these levels (a local file is taken as your "
            "statement that it is), or set forcing.oxidants_file=null.")


def reject_user_hybrid_for_mirror_data(coords, what) -> None:
    """Refuse a mirror/packaged level-resolved product on a user hybrid table.

    The level-resolved boundary data (ozone, oxidants) are published per
    ``(grid, nlev)`` on the BUILT-IN ECHAM L47/L95 tables, and the model maps
    them level for level: nothing here interpolates them vertically (the ozone
    loader checks the level count and horizontal grid only; the oxidant reader
    checks the count, and the file's ``hyam``/``hybm`` when it carries them).
    A user table (``grid.level_table``) that merely has 47 or 95 levels would
    therefore pull a bundle on different pressures without any error — the same
    silent corruption :func:`_vertical_kind` guards against for sigma grids. So
    this raises, naming what to supply. A user table whose count is not a
    published one needs no guard here: no bundle exists for it, and the
    resolvers already fail (ozone) or report the unresolved key (oxidants).

    Args:
        coords: the model ``CoordinateSystem``.
        what: the config key / entry point being resolved, for the message.

    Raises:
        ValueError: ``coords`` carries a non-built-in hybrid table whose level
            count is one the mirror publishes bundles for.

    """
    if _vertical_kind(coords) != "hybrid":
        return
    nlev = int(coords.nodal_shape[0])
    if nlev not in mm.load_manifest()["levels"]:
        return
    from jcm.physics.echam.echam_levels import is_builtin_table
    if is_builtin_table(coords.vertical):
        return
    raise ValueError(
        f"{what} would resolve to the data mirror's {nlev}-level bundle, "
        f"but this grid's {nlev} hybrid levels are a user table "
        "(grid.level_table), not the built-in ECHAM "
        f"L{nlev} table the bundle is on, and the file is mapped level for "
        "level with no vertical interpolation. Supply a file built for these "
        "levels (jcm.data.bc.interpolate_ozone.vertical_interp_log_p maps any "
        "pressure-level field onto them; oxidants must carry matching "
        "hyam/hybm) via the key, or opt out: forcing.ozone_file=analytic, "
        "forcing.<key>=null for the others.")


# ---------------------------------------------------------------------------
# auto emission resolution
# ---------------------------------------------------------------------------

def _emission_auto_resolves_to_none(key, coords, jam, is_pyses) -> bool:
    """Whether ``auto`` for one emission ``key`` resolves to None — pure classify.

    ``auto`` yields None (no bundle) on the pySES path, for a non-JAM package
    (neither consumes prescribed emissions), or when the mirror does not publish
    THIS key's bundle for the model grid — a key-specific manifest lookup
    (:func:`jcm.data.mirror_manifest.is_published`): the horizontal token
    must be a published grid, and the level-dependent ``oxidants_file`` bundle
    additionally requires a published layer count AND a hybrid vertical (the
    bundle is on hybrid-level pressures — mapping it level-for-level onto a
    sigma grid is silently wrong), so a published-horizontal / unpublished-level
    combo (e.g. ``t63_l8``) OR a sigma grid that merely shares a published
    (token, nlev) (e.g. ``echam_t42_l8_sigma`` at ``t63``/``l47``) nulls
    ``oxidants_file`` while the level-free emissions/dms/dust keys still resolve
    (F2). No fetch, no side
    effects. Shared by the build-time resolver
    (:func:`_resolve_one_emission_input`) and the config-trap warner
    (:func:`jcm.runners.warn_on_config_traps`) so the None-decision the warning
    reasons about can never drift from the one the build actually applies. The
    pySES / non-JAM cases return before ``_grid_token`` so pySES native coords
    are never asked for a spectral token.
    """
    if not jam:
        return True
    if _auto_product_is_grid_free(key):
        # A grid-free product (the volcanic point sources, #1190) is mapped
        # onto the columns when it loads, so it serves every grid, pySES too.
        return False
    if is_pyses:
        return True
    # Publication gating is the manifest lookup ``mm.is_published`` over the
    # whole product table — the read-side single source of truth (#751).
    manifest = mm.load_manifest()
    return not mm.is_published(
        manifest, mm.product_for_key(manifest, key),
        _grid_token(coords), int(coords.nodal_shape[0]), _vertical_kind(coords))


def _auto_product_is_grid_free(key) -> bool:
    """Whether ``forcing.<key>=auto`` picks a grid-free (single-file) product."""
    manifest = mm.load_manifest()
    name = mm.product_for_key(manifest, key)
    return name is not None and mm.product(manifest, name)["grids"] is None


def _resolve_one_emission_input(value, key, coords, jam, is_pyses):
    """Resolve one prescribed-emission forcing value (``auto`` / explicit).

    * ``auto`` → the per-grid HF bundle, resolved + eager-fetched *now* (cold
      cache fails loudly at build time) by :func:`jcm.data.input_resolution.
      resolve_input` — but only on the spectral path with a JAM package active;
      pySES native grids are not the spectral-token bundles and a non-JAM
      package consumes no emissions, so both give ``None`` (the early gate keeps
      pySES native coords from being asked for a spectral token). Fetch is
      routed through ``_resolve_data_path`` so the hf:// scheme + provenance are
      honoured. ``auto`` is the only grid-portable mechanism; there is no
      user-facing ``{grid}``/``{nlev}`` template.
    * explicit null (``None``/``""``/``"null"``) → ``None`` (opt-out).
    * an explicit path / ``hf://`` URL → returned unchanged for the attach
      helper's own ``_resolve_data_path`` to fetch. A ``{year}`` pattern is
      left intact for :func:`_expand_years` (there is no ``{grid}``/``{nlev}``
      substitution — use ``auto`` to let a config follow the grid).
    """
    if value == "auto":
        if _emission_auto_resolves_to_none(key, coords, jam, is_pyses):
            # Non-mirrored grid / unpublished level / pySES / non-JAM: resolve
            # ``auto`` to None so the run falls back to the emission-free
            # baseline instead of aborting on a 404. ``warn_on_config_traps``
            # surfaces the silent degrade (same None-decision), not a log here.
            return None
        # pySES only gets here for a grid-free product, which needs no
        # spectral grid identity (and its native coords have none).
        spectral = not is_pyses
        if spectral:
            manifest = mm.load_manifest()
            if mm.product(manifest, mm.product_for_key(manifest, key))["levels"]:
                reject_user_hybrid_for_mirror_data(
                    coords, f"forcing.{key}=auto")
        r = ir.resolve_input(
            key, "auto", grid_token=_grid_token(coords) if spectral else None,
            nlev=int(coords.nodal_shape[0]) if spectral else None,
            vertical=_vertical_kind(coords) if spectral else "hybrid",
            fetch=lambda rel: _resolve_data_path("hf://" + rel))
        return r.paths[0] if not r.is_none else None
    if value in (None, "", "null", "none"):
        return None
    return value


def _composes_natural_aerosol(cfg) -> bool:
    """Whether ``cfg.physics`` composes the natural-aerosol background term.

    Read off the config, since the forcing is resolved before the physics is
    built: a term-list preset names the term's class in a ``_target_``; a
    factory preset (``builder: echam_physics``) composes it with the simple
    plumes on RRTMGP unless ``natural_aerosol`` says otherwise — the defaults
    of :func:`jcm.physics.echam.echam_terms.echam_physics`. Any other physics
    block (the Python door's) states it with ``natural_aerosol``.
    """
    physics = (cfg.get("physics", None) or {}) if cfg is not None else {}
    for entry in (physics.get("terms", None) or {}).values():
        target = entry.get("_target_", "") if hasattr(entry, "get") else ""
        if str(target).rsplit(".", 1)[-1] == _NATURAL_AEROSOL_TERM:
            return True
    explicit = physics.get("natural_aerosol", None)
    if physics.get("builder", None) == "echam_physics":
        if explicit is not None:
            return bool(explicit)
        return (str(physics.get("aerosol_module", "macv2sp")) == "macv2sp"
                and str(physics.get("radiation_scheme", "rrtmgp")) == "rrtmgp")
    return bool(explicit)


def _resolve_natural_aerosol_input(forcing_cfg, cfg, coords, is_pyses):
    """Resolve ``forcing.natural_aerosol_file`` (``auto`` / null / a path).

    ``auto`` is the per-grid ``macv2_natural_aerosol`` bundle, fetched now,
    when all of these hold; otherwise ``None`` (no natural background):

    * the physics composes :class:`~jcm.physics.aerosol.macv2_natural.
      Macv2NaturalAerosol` — nothing else reads the field;
    * the surface is a real one (``kind: from_file``). The climatology is
      geographic (deserts, oceans), so an idealised ``kind: default`` run
      takes it only from an explicit path;
    * the spectral path, on a grid the mirror publishes the bundle for. On
      any other grid a composed term runs without a background, and that is
      logged, because the run would otherwise look complete.
    """
    value = forcing_cfg.get(NATURAL_AEROSOL_KEY, None)
    if value in (None, "", "null", "none"):
        return None
    if value != "auto":
        if is_pyses:
            raise ValueError(
                f"forcing.{NATURAL_AEROSOL_KEY}={value!r}: the natural "
                "aerosol bundle is on a Gaussian grid and the pySES column "
                "forcing does not load it. Set the key to null (or leave it "
                "auto) on this backend.")
        return value
    if (is_pyses or forcing_cfg.get("kind", None) != "from_file"
            or not _composes_natural_aerosol(cfg)):
        return None
    manifest = mm.load_manifest()
    name = mm.product_for_key(manifest, NATURAL_AEROSOL_KEY)
    token = _grid_token(coords)
    if name is None or not mm.is_published(manifest, name, token):
        logger.warning(
            "forcing.%s=auto: the mirror publishes no natural-aerosol "
            "background for grid %s, so %s runs without one. Build the "
            "bundle (jcm.data.mirror.macv2.build_macv2_natural) and pass its "
            "path, or set the key to null to silence this.",
            NATURAL_AEROSOL_KEY, token, _NATURAL_AEROSOL_TERM)
        return None
    r = ir.resolve_input(
        NATURAL_AEROSOL_KEY, "auto", grid_token=token,
        nlev=int(coords.nodal_shape[0]), vertical=_vertical_kind(coords),
        fetch=lambda rel: _resolve_data_path("hf://" + rel))
    return r.paths[0] if not r.is_none else None


def _resolve_emission_inputs(forcing_cfg, cfg, coords, is_pyses):
    """Concretise the ``auto`` emission keys on ``forcing_cfg``.

    Returns ``forcing_cfg`` with the four prescribed-emission keys resolved (see
    :func:`_resolve_one_emission_input`). ``auto`` is keyed off whether the
    composed physics is the prognostic-aerosol (JAM) module — the only package
    that consumes prescribed emissions.

    Pure resolution only: the silent degrade when a JAM run's ``auto`` keys
    null on a non-mirrored grid (or the pySES path) is surfaced by
    :func:`jcm.runners.warn_on_config_traps`, which folds it into ONE config-trap
    warning with the zero-emission finding rather than an invisible info log
    here (F2).
    """
    from omegaconf import OmegaConf

    jam = str((cfg.get("physics", {}) or {}).get("aerosol_module", "")) == "jam"
    resolve = functools.partial(_resolve_one_emission_input, coords=coords,
                                jam=jam, is_pyses=is_pyses)
    # `dust_file` is resolved FIRST and its companions are skipped entirely when
    # it is off. Nulling them afterwards would be too late: resolving an `auto`
    # key eager-fetches its bundle, so a dust-free offline run would still have
    # downloaded (or failed on) four maps it never opens.
    dust = resolve(forcing_cfg.get("dust_file", None), "dust_file")
    companions = DUST_COMPANION_KEYS
    updates = {"dust_file": dust}
    for key in _EMISSION_AUTO_KEYS:
        if key == "dust_file":
            continue
        updates[key] = (None if key in companions and dust is None
                        else resolve(forcing_cfg.get(key, None), key))
    # The natural-aerosol background has its own gate (the term that reads
    # it, not the JAM module), so it is resolved beside the emission keys.
    updates[NATURAL_AEROSOL_KEY] = _resolve_natural_aerosol_input(
        forcing_cfg, cfg, coords, is_pyses)
    # ``auto`` became a FETCHED local path, which need not name its product
    # any more; declare the alignment from the product ``auto`` picked, so the
    # path substitution cannot change it (#884). Only a still-``auto`` align
    # key is declared — an explicit one is the user's.
    for key, align_key in _AUTO_ALIGN_KEYS.items():
        if (forcing_cfg.get(key, None) == "auto"
                and updates.get(key) is not None
                and forcing_cfg.get(align_key, "auto") == "auto"):
            mode = _auto_product_mode(key)
            if mode is not None:
                updates[align_key] = mode
    if "slim_file" in forcing_cfg:
        updates["slim_file"] = _resolve_slim_input(
            forcing_cfg.get("slim_file", None), cfg, coords, is_pyses)
    return OmegaConf.merge(forcing_cfg, updates)


def runs_slim_land(cfg) -> bool:
    """Whether the configured physics runs the SLIM land.

    ``physics.land_model: slim`` (either host), or a term-list entry built
    with ``land_model: slim`` directly
    (``+physics.terms.speedy_surface_flux.land_model=slim``).
    """
    physics = cfg.get("physics", {}) or {}
    if str(physics.get("land_model", None)) == "slim":
        return True
    terms = physics.get("terms", None) or {}
    return any(str((entry or {}).get("land_model", None)) == "slim"
               for entry in terms.values() if hasattr(entry, "get"))


def _resolve_slim_input(value, cfg, coords, is_pyses):
    """Resolve ``forcing.slim_file`` (SLIM's surface dataset on the model grid).

    Read only when the physics runs the SLIM land (``physics.land_model:
    slim``); otherwise ``auto`` supplies nothing. ``auto`` is the mirror's
    per-grid bundle (``bundles/<grid>/slim.nc``), fetched now; a grid the mirror
    does not publish it for (or the pySES path) resolves to ``None``, and the
    SLIM land then refuses to run without a ``forcing.slim_file`` naming one.
    An explicit path passes through.
    """
    if value in (None, "", "null", "none"):
        return None
    if value != "auto":
        return value
    if not runs_slim_land(cfg) or is_pyses:
        return None
    manifest = mm.load_manifest()
    if not mm.is_published(manifest, mm.product_for_key(manifest, "slim_file"),
                           _grid_token(coords)):
        return None
    r = ir.resolve_input("slim_file", "auto", grid_token=_grid_token(coords),
                         fetch=lambda rel: _resolve_data_path("hf://" + rel))
    return r.paths[0] if not r.is_none else None


#: The ``auto``-resolvable time-resolved inputs and their alignment keys (dms /
#: dust readers declare ``wrap_year`` themselves: climatology-only keys).
_AUTO_ALIGN_KEYS = {"emissions_file": "emissions_align",
                    "oxidants_file": "oxidants_align"}


def _auto_product_mode(key, transient="by_date"):
    """Explicit mode of the manifest product ``forcing.<key>=auto`` picks."""
    from jcm.forcing import manifest_mode_for_kind
    manifest = mm.load_manifest()
    name = mm.product_for_key(manifest, key)
    if name is None:
        return None
    return manifest_mode_for_kind(mm.product(manifest, name)["alignment"],
                                  transient)


# ---------------------------------------------------------------------------
# the shared engine (both doors call this)
# ---------------------------------------------------------------------------

def build_forcing(cfg, coords):
    """Build a spectral-grid ``ForcingData`` from ``cfg`` — the forcing engine.

    Unpacks ``cfg.forcing``, resolves its ``auto`` emission keys, then runs the
    shared spectral assembly (:func:`assemble_spectral_forcing`). Both the CLI
    door (:func:`jcm.runners.build_forcing`, which delegates here for every
    non-pySES dycore) and the Python door
    (:meth:`jcm.forcing.ForcingData.from_bundles`) go through this one entry, so
    they provably agree pytree-for-pytree (#751). The pySES column backend is
    dispatched adapter-side (in the runner) so this engine never depends on it.

    ``kind: default`` yields ``None`` (``Model.run`` falls back to the aquaplanet
    ``default_forcing``); ``kind: from_file`` loads a netCDF boundary file. The
    four prescribed-emission keys default to ``auto`` — a JAM package composes
    the per-grid HF bundles by itself while non-JAM packages leave them empty;
    ``forcing.<key>=null`` opts out.
    """
    _forcing_cfg = cfg.get("forcing", None)
    if _forcing_cfg is not None:
        _forcing_cfg = _resolve_emission_inputs(
            _forcing_cfg, cfg, coords, is_pyses=False)
    return assemble_spectral_forcing(_forcing_cfg, coords)


def assemble_spectral_forcing(forcing_cfg, coords):
    """Assemble a spectral-grid ``ForcingData`` from a RESOLVED forcing config.

    ``forcing_cfg`` has already had its ``auto`` emission keys concretised (see
    :func:`_resolve_emission_inputs`). ``kind: default`` returns ``None`` (the
    caller falls back to ``default_forcing``); ``kind: from_file`` loads the
    surface netCDF, then the ozone / emissions / dms / dust / oxidant / MACv2
    attach chain runs. The single engine both :func:`jcm.runners.build_forcing`
    (spectral path) and :meth:`jcm.forcing.ForcingData.from_bundles` call, so
    they agree pytree-for-pytree.
    """
    if forcing_cfg is None or forcing_cfg.kind == "default":
        forcing = None
    elif forcing_cfg.kind == "from_file":
        from jcm.forcing import ForcingData
        # The declared out-of-range policy (#900) gates the {year} expansion
        # here, before anything is fetched, and rides on every dated leaf for
        # the run-start coverage check.
        persist = _persist(forcing_cfg, "file")
        files = _expand_years(forcing_cfg.file, forcing_cfg.get("years", None),
                              forcing_cfg.get("available_years", None),
                              persist=persist, key="file")
        # ``auto`` resolves from the UNFETCHED spec (an ``hf://`` URL or a
        # packaged path names its manifest product); a user file must declare
        # its mode (#884, :func:`jcm.forcing.resolve_align`).
        from jcm.forcing import resolve_align
        align = resolve_align(forcing_cfg.get("align", "auto"), paths=files,
                              config_key="forcing.align")
        forcing = ForcingData.from_file(
            _resolve_data_path(files), coords=coords, align_mode=align,
            persist=persist, monthly_anchors=_monthly_anchors(forcing_cfg))
    else:
        raise ValueError(f"Unknown forcing.kind={forcing_cfg.kind!r}")
    forcing = _attach_land_climatology(forcing, forcing_cfg, coords)
    forcing = _attach_ozone(forcing, forcing_cfg, coords)
    forcing = _attach_emissions(forcing, forcing_cfg, coords)
    forcing = _attach_dms(forcing, forcing_cfg, coords)
    forcing = _attach_dust(forcing, forcing_cfg, coords)
    forcing = _attach_volcanic(forcing, forcing_cfg, coords)
    forcing = _attach_natural_aerosol(forcing, forcing_cfg, coords)
    forcing = _attach_oxidants(forcing, forcing_cfg, coords)
    forcing = _attach_macv2_weights(forcing, forcing_cfg, coords)
    forcing = _attach_prescribed_surface_fluxes(forcing, forcing_cfg, coords)
    forcing = _attach_land_skin_temperature(forcing, forcing_cfg, coords)
    forcing = _attach_ocean_current(forcing, forcing_cfg, coords)
    forcing = _attach_slim_properties(forcing, forcing_cfg, coords)
    return forcing


# ---------------------------------------------------------------------------
# land-state climatology
# ---------------------------------------------------------------------------

#: The prescribed land state ``land_climatology_file`` replaces: what the
#: SPEEDY slab and the ECHAM prescribed land read every step.
LAND_STATE_FIELDS = ("stl_am", "soilw_am", "soilw_rel", "snowc_am")


def _attach_land_climatology(forcing, forcing_cfg, coords):
    """Replace the surface file's land state with a 12-month climatology.

    ``forcing.land_climatology_file`` names a surface bundle (e.g.
    ``hf://bundles/t63/forcing_pd.nc``) whose ``stl``/``soilw_am``/
    ``soilw_rel``/``snowc`` replace those of ``forcing.file``, replayed
    ``wrap_year``. An AMIP experiment prescribes SST and sea ice only, so a
    land model that reads the land state every step (SPEEDY's slab, ECHAM's
    ``land_model=prescribed``) must not be handed a transient bundle's
    observed land; SLIM ignores it after its cold start. The key declares a
    climatology, so a file without exactly 12 records is refused rather than
    replayed. No-op when unset.
    """
    if forcing_cfg is None:
        return forcing
    spec = forcing_cfg.get("land_climatology_file", None)
    if spec in (None, "", "null"):
        return forcing
    if forcing is None:
        raise ValueError(
            "forcing.land_climatology_file replaces the land state of a "
            "surface file, so it needs forcing.kind=from_file (forcing=era5, "
            "amip or from_file); the default aquaplanet has none.")
    import xarray as xr

    from jcm.forcing import ForcingData, _is_monthly_climatology

    path = str(_resolve_data_path(_reject_year_pattern(
        spec, "land_climatology_file")))
    with xr.open_dataset(path) as ds:
        if not _is_monthly_climatology(ds):
            raise ValueError(
                f"forcing.land_climatology_file={spec!r} has "
                f"{ds.sizes.get('time', 0)} time records; it must be a "
                "12-month climatology (it is replayed wrap_year).")
    clim = ForcingData.from_file(path, coords=coords, align_mode="wrap_year",
                                 monthly_anchors=_monthly_anchors(forcing_cfg))
    if forcing.soilw_rel is not None and clim.soilw_rel is None:
        # Keeping the surface file's soilw_rel would pair one year's observed
        # wetness with a climatological soilw_am/stl/snowc.
        raise ValueError(
            f"forcing.land_climatology_file={spec!r} carries no soilw_rel but "
            "forcing.file does; rebuild the climatology with the relative "
            "soil wetness (#787) so the whole land state comes from one file.")
    provenance.record_input(path)
    provenance.record_fact("land_state_source", f"climatology:{path}")
    return forcing.copy(**{f: getattr(clim, f) for f in LAND_STATE_FIELDS})


# ---------------------------------------------------------------------------
# ozone
# ---------------------------------------------------------------------------

def _attach_ozone(forcing, forcing_cfg, coords):
    """Load the ozone climatology and attach to ``forcing``.

    ``ozone_file: auto`` (the shipped default) resolves a packaged or
    mirrored climatology matching the grid via ``_resolve_auto_ozone``, and
    RAISES when it cannot — a silently substituted ozone climatology corrupts
    the run, so ``auto`` behaves like ``terrain.kind=auto``. An explicit path
    is loaded strictly (errors on any mismatch). ``analytic`` (or ``null``)
    selects the analytic profile deliberately, which is the only way to get
    it. A sigma grid is the one case ``auto`` still degrades: no ozone product
    exists for that vertical family (see ``_resolve_auto_ozone``).

    When ``forcing`` is ``None`` (``kind: default``) and an ozone file IS
    given, build the parent struct via ``default_forcing(...)`` so the
    aquaplanet cos²-latitude SST climatology is preserved — using
    ``ForcingData.zeros`` here would silently swap it for the uniform
    288.15 K placeholder, materially changing the boundary conditions
    for any run configured with only ``ozone_file``.
    """
    if forcing_cfg is None:
        return forcing
    # The pre-fetch spec (``hf://`` / pattern expansion / packaged path) names
    # the manifest product; alignment is decided on it, not on the fetched
    # path (#884).
    ozone_persist = _persist(forcing_cfg, "ozone_file")
    ozone_raw = _expand_years(
        forcing_cfg.get("ozone_file", None),
        forcing_cfg.get("years", None),
        _product_available_years(forcing_cfg, "ozone_available_years"),
        persist=ozone_persist, key="ozone_file")
    ozone_file = _resolve_data_path(ozone_raw)
    if isinstance(ozone_file, (list, tuple)):
        ozone_file = [str(p) for p in ozone_file]
    if ozone_file in (None, "", "null"):
        provenance.record_fact("ozone_source", "analytic (no ozone_file)")
        return forcing
    if ozone_file == "analytic":
        # The explicit opt-in. Named rather than ``null`` so a config that
        # wants the analytic profile says so, and so the run's provenance
        # records a choice rather than an omission.
        provenance.record_fact("ozone_source", "analytic (explicit)")
        return forcing
    from jcm.forcing import declare_manifest_align
    ozone_align = declare_manifest_align(
        forcing_cfg.get("ozone_align", "auto"), ozone_raw,
        transient="by_date_interp")
    if ozone_file == "auto":
        ozone_file = _resolve_auto_ozone(coords)
        # ``auto`` picked the key's manifest product (packaged or mirrored
        # present-day ozone), so its kind is known without the path.
        if ozone_align == "auto":
            ozone_align = _auto_product_mode(
                "ozone_file", transient="by_date_interp") or "auto"
        if ozone_file is None:      # sigma grid; _resolve_auto_ozone warned
            provenance.record_fact(
                "ozone_source", "analytic (auto: no product for a sigma grid)")
            return forcing
        logger.info("forcing.ozone_file=auto resolved to %s", ozone_file)
    import numpy as np

    from jcm.forcing import default_forcing
    from jcm.ozone_climatology import OzoneClimatology
    nlon, nlat = coords.horizontal.nodal_shape
    nlev = coords.nodal_shape[0]
    # Pass the model's lat/lon (degrees) so the loader catches files
    # with the right shape but flipped/shifted grids — same N points,
    # wrong column mapping, would otherwise wire ozone into the wrong
    # latitudes silently. Dinosaur stores both in radians.
    lat_deg = np.asarray(coords.horizontal.latitudes) * 180.0 / np.pi
    lon_deg = np.asarray(coords.horizontal.longitudes) * 180.0 / np.pi
    # Ozone's transient mirror product (``ozone_amip``) holds mid-month
    # monthly means, which the ECHAM treatment interpolates linearly between.
    from jcm.forcing import resolve_align
    align = resolve_align(ozone_align, paths=ozone_file,
                          config_key="forcing.ozone_align",
                          transient="by_date_interp")
    # The file is compared with the model's levels where it carries them; a
    # published bundle on a user table has nothing to compare and is refused.
    unverifiable = (_is_user_hybrid(coords) and any(
        _level_resolved_mirror_path(p) for p in (
            ozone_file if isinstance(ozone_file, list) else [ozone_file])))
    climatology = OzoneClimatology.from_file(
        ozone_file,
        vertical=coords.vertical if _vertical_kind(coords) == "hybrid" else None,
        require_vertical_axis=unverifiable,
        nlon=int(nlon), nlat=int(nlat), nlev=int(nlev),
        lat_deg=lat_deg, lon_deg=lon_deg, align_mode=align,
        persist=ozone_persist, anchors=_monthly_anchors(forcing_cfg),
    )
    provenance.record_fact("ozone_source", f"prescribed:{ozone_file}")
    provenance.record_input(ozone_file)
    if forcing is None:
        forcing = default_forcing(coords.horizontal)
    return forcing.copy(ozone_climatology=climatology)


# ---------------------------------------------------------------------------
# prescribed aerosol emissions
# ---------------------------------------------------------------------------

def _merge_disjoint_emissions(acc, acc_src, new, path):
    """Merge one emission product's variables into ``acc``, rejecting overlaps.

    Emission products are contractually **disjoint**: each ``emissions_file``
    list entry contributes distinct ``emis_<sector>_<species>`` /
    ``aero_emis_<tracer>`` variables (see :func:`_attach_emissions`). Two
    products claiming the SAME variable is ambiguous user intent, so raise a
    build-time ``ValueError`` naming the colliding variable(s) and both
    products — the runner will neither silently keep the last (``dict.update``
    is last-one-wins, the F1 defect) nor invent an additive merge (summing two
    products for one sector/species would silently double-count). ``acc_src``
    maps each already-merged variable to the product that supplied it, purely
    to name both sides of a collision.
    """
    collisions = [v for v in new if v in acc]
    if collisions:
        detail = "; ".join(
            f"{v!r} (from {acc_src[v]!r} and {str(path)!r})"
            for v in collisions)
        raise ValueError(
            "forcing.emissions_file: duplicate emission variable(s) across "
            f"products — {detail}. Each list entry must contribute DISTINCT "
            "emission variables (different sectors/species); two products "
            "claiming the same variable is ambiguous, so the runner neither "
            "silently keeps one nor sums them (which would double-count). "
            "Remove the overlap, or merge the overlapping products offline "
            "into a single file."
        )
    acc.update(new)
    acc_src.update({v: str(path) for v in new})


def _per_product_align(spec, n_products):
    """Expand ``forcing.emissions_align`` to one spec per emission product.

    A scalar applies to every product; a list gives one mode per
    ``emissions_file`` element, in order — the way to declare a list that mixes
    a user transient product with a user climatology (#884: neither can be
    inferred).
    """
    if ir._is_seq(spec):
        specs = [str(v) for v in spec]
        if len(specs) != n_products:
            raise ValueError(
                f"forcing.emissions_align has {len(specs)} entries but "
                f"forcing.emissions_file has {n_products} products; give one "
                "mode per product, or a single mode for all of them.")
        return specs
    return [str(spec)] * n_products


def _attach_emissions(forcing, forcing_cfg, coords):
    """Attach prescribed aerosol emissions from ``cfg.forcing.emissions_file``.

    No-op when unset. ``emissions_file`` may be a single path or a **list** of
    paths (e.g. one file for biomass burning and one for the rest). Each list
    element is a **product** opened and time-aligned on its own (see
    :func:`_forcing_products`), so a transient ``{year}`` product and a 12-month
    climatology can be mixed without outer-joining their disjoint time axes; the
    per-variable ``TimeSeries`` leaves from all products merge into one
    ``ForcingData``, each keeping its own time axis. The fields auto-route by
    content: variables named ``emis_<sector>_<species>`` drive the bulk /
    in-model-speciated path (``anthropogenic_emissions``); ``aero_emis_<tracer>``
    variables drive the CAM6-faithful pre-speciated path
    (``prescribed_aerosol_emissions``). A file may carry either or both. The
    fields must already be on the model horizontal
    grid — this does **not** regrid (use :mod:`jcm.data.emissions.prepare`
    first); a grid mismatch raises rather than silently zeroing (the emission
    terms fall back to zero on a size mismatch, which from the CLI would look
    like the file "did nothing"). Like ozone, when ``kind: default`` supplies no
    parent struct one is built via ``default_forcing`` so the aquaplanet SST
    climatology is preserved.

    The matching emission term must also be in the physics package (e.g.
    ``physics=echam-jam``) for the fields to be consumed.
    """
    if forcing_cfg is None:
        return forcing
    raw = forcing_cfg.get("emissions_file", None)
    if raw in (None, "", "null"):
        return forcing
    years = forcing_cfg.get("years", None)
    # Per-product coverage: a preset may run its SURFACE forcing past the
    # emissions series' end (``forcing=era5`` runs to 2024 but the mirror's
    # ``emissions_amip`` bundle ends 2022), so honour an
    # ``emissions_available_years`` override — the same mechanism ozone uses —
    # and only fall back to the shared ``available_years`` when it is unset.
    # It is what makes a request past 2022 recognisable as such: strict
    # refuses it, a declared ``emissions_persist: hold`` reuses the 2022 file
    # (#900), and neither asks for never-built 2023/2024 files.
    available = _product_available_years(
        forcing_cfg, "emissions_available_years")

    from jcm.forcing import (
        default_forcing,
        read_anthropogenic_emissions,
        read_prescribed_aerosol_emissions,
        validate_emissions_grid,
    )

    # Read each product independently and merge the per-variable TimeSeries
    # leaves. Each product keeps its own time axis / align_mode, so mixing a
    # transient product with a climatology does not force one shared axis.
    #
    # This per-product merge is meaningful HERE but not for oxidants (contrast
    # _attach_oxidants, which handles a list as ONE product): emission products
    # carry DISJOINT variables (different ``emis_<sector>_<species>`` /
    # ``aero_emis_<tracer>`` sets), so merging across products unions genuinely
    # distinct keys. That disjointness is a contract, not a hope:
    # ``_merge_disjoint_emissions`` REJECTS a variable supplied by two products
    # (F1) rather than let a plain ``dict.update`` silently keep the last.
    # Oxidant files must each carry the IDENTICAL four gases, so an analogous
    # update would be pure last-one-wins.
    anthro: dict = {}
    speciated: dict = {}
    # Provenance for the disjoint-merge check: which product supplied each
    # already-merged variable, for a precise collision message (F1).
    anthro_src: dict = {}
    speciated_src: dict = {}
    from jcm.forcing import emissions_have_time, resolve_align
    persist = _persist(forcing_cfg, "emissions_file")
    products = list(_forcing_products(raw, years, available, persist=persist,
                                      key="emissions_file"))
    aligns = _per_product_align(forcing_cfg.get("emissions_align", "auto"),
                                len(products))
    persists = ir.per_product(persist, len(products),
                              "forcing.emissions_persist")
    for product, align_spec, product_persist in zip(products, aligns,
                                                     persists):
        path = _resolve_data_path(product)
        if path in (None, "", "null"):
            continue
        ds = _open_forcing_dataset(path)
        try:
            # Per product, and only for a TIMED product: a mirror product
            # resolves ``auto`` from its manifest kind (the UNFETCHED spec
            # names it), a user file must declare (#884); an all-static
            # product has no time axis to align and loads under ``auto``.
            align = (resolve_align(align_spec, paths=product,
                                   config_key="forcing.emissions_align")
                     if emissions_have_time(ds) else align_spec)
            a = read_anthropogenic_emissions(ds, align_mode=align,
                                             persist=product_persist)
            s = read_prescribed_aerosol_emissions(ds, align_mode=align,
                                                  persist=product_persist)
        finally:
            ds.close()
        if a is None and s is None:
            raise ValueError(
                f"forcing.emissions_file {path!r} has no emissions variables: "
                "expected ``emis_<sector>_<species>`` (bulk) or "
                "``aero_emis_<tracer>`` (pre-speciated). See the emissions-file "
                "contract in docs/source/design/jam.md."
            )
        if a:
            _merge_disjoint_emissions(anthro, anthro_src, a, path)
        if s:
            _merge_disjoint_emissions(speciated, speciated_src, s, path)
    if not anthro and not speciated:
        return forcing
    validate_emissions_grid({**anthro, **speciated}, coords, raw)
    if forcing is None:
        forcing = default_forcing(coords.horizontal)
    return forcing.copy(anthropogenic_emissions=anthro or None,
                        prescribed_aerosol_emissions=speciated or None)


def _reject_year_pattern(value, key):
    """Fail loudly on a ``{year}`` pattern for a climatology-only forcing key.

    ``dms_file`` and the ``dust_*`` keys are single-file WRAP_YEAR climatologies
    or static maps, and ``volcanic_file`` is one file holding every year: the
    data mirror publishes NO yearly DMS, dust or volcanic product, and their
    readers (:func:`jcm.forcing.read_dms_seawater` /
    :func:`jcm.forcing.read_dust_source` /
    :func:`jcm.forcing.read_volcanic_emissions`) do not expand ``{year}``. A pattern
    here would otherwise reach ``xr.open_dataset`` as a literal-brace path and
    die with a cryptic file-not-found; reject it up front, naming the reason and
    that only ``emissions_file`` / ``oxidants_file`` accept yearly patterns.
    Returns ``value`` unchanged when it is not a pattern.
    """
    if isinstance(value, str) and "{year}" in value:
        kind = ("one file holding every year" if key == "volcanic_file"
                else "a climatology-only single file")
        raise ValueError(
            f"forcing.{key}={value!r} contains a {{year}} pattern, but {key} "
            f"is {kind}: the data mirror publishes no yearly "
            "DMS/dust/volcanic product and its reader does not expand "
            "{year}. Only forcing.emissions_file and forcing.oxidants_file "
            "accept yearly patterns; give dms_file/dust_*_file a single "
            "12-month climatology or static map and volcanic_file the one "
            "volcanic product (or 'auto'/'null').")
    return value


# ---------------------------------------------------------------------------
# natural-emission climatologies (dms / dust)
# ---------------------------------------------------------------------------

def _attach_dms(forcing, forcing_cfg, coords):
    """Attach the seawater-DMS climatology from ``cfg.forcing.dms_file``.

    No-op when unset. Loads a HAMMOZ-style monthly ``DMS_sea (time, lat, lon)``
    climatology (nmol/L, converted to kg/m³ — see
    :func:`jcm.forcing.read_dms_seawater`) as a ``WRAP_YEAR`` ``TimeSeries``
    on ``forcing.dms_seawater``, which :class:`DmsEmissions` consumes. The
    file must already be on the model horizontal grid; lat/lon values are
    validated (a descending-latitude file is flipped) and a mismatch raises —
    the term otherwise falls back to zero on a size mismatch, which from the
    CLI would look like the file "did nothing". Needs a JAM physics package
    (e.g. ``physics=echam-jam``) for the field to be consumed.
    """
    if forcing_cfg is None:
        return forcing
    path = _resolve_data_path(
        _reject_year_pattern(forcing_cfg.get("dms_file", None), "dms_file"))
    if path in (None, "", "null"):
        return forcing
    import xarray as xr

    from jcm.forcing import read_dms_seawater
    lat_deg, lon_deg = _model_latlon_deg(coords)
    with xr.open_dataset(str(path)) as ds:
        ts = read_dms_seawater(ds, lat_deg=lat_deg, lon_deg=lon_deg)
    forcing = _ensure_parent_forcing(forcing, coords)
    return forcing.copy(dms_seawater=ts)


def _attach_natural_aerosol(forcing, forcing_cfg, coords):
    """Attach the MACv2 natural aerosol background from ``natural_aerosol_file``.

    No-op when unset (or still ``auto``: an unresolved key means no caller
    asked the resolver, so nothing is fetched). Loads a
    ``macv2_natural_aerosol`` bundle (:func:`jcm.forcing.read_natural_aerosol`)
    onto ``forcing.natural_aerosol`` as mid-month ``WRAP_YEAR`` leaves, which
    :class:`~jcm.physics.aerosol.macv2_natural.Macv2NaturalAerosol` adds to
    the plumes' optics. The file must be on the model horizontal grid; grid
    handling as in :func:`_attach_dms`.
    """
    if forcing_cfg is None:
        return forcing
    value = forcing_cfg.get(NATURAL_AEROSOL_KEY, None)
    if value == "auto":
        return forcing
    path = _resolve_data_path(_reject_year_pattern(value, NATURAL_AEROSOL_KEY))
    if path in (None, "", "null"):
        return forcing
    import xarray as xr

    from jcm.forcing import read_natural_aerosol
    lat_deg, lon_deg = _model_latlon_deg(coords)
    with xr.open_dataset(str(path)) as ds:
        climatology = read_natural_aerosol(
            ds, lat_deg=lat_deg, lon_deg=lon_deg,
            anchors=_monthly_anchors(forcing_cfg))
    forcing = _ensure_parent_forcing(forcing, coords)
    return forcing.copy(natural_aerosol=climatology)


def _attach_volcanic(forcing, forcing_cfg, coords):
    """Attach the volcanic SO₂ point sources from ``cfg.forcing.volcanic_file`` (#1190).

    No-op when unset. The grid-free product is mapped onto the model's Gaussian
    cells by :func:`jcm.forcing.read_volcanic_emissions`, the cell areas being
    the grid's own quadrature weights so the model's global integral returns
    the inventory's mass; ``forcing.volcanic_eruption_year`` replays one year's
    eruptions every model year (see that reader). Consumed by
    :class:`~jcm.physics.aerosol.jam.emissions.volcanic.VolcanicEmissions`.
    """
    if forcing_cfg is None:
        return forcing
    path = _resolve_data_path(_reject_year_pattern(
        forcing_cfg.get("volcanic_file", None), "volcanic_file"))
    if path in (None, "", "null"):
        return forcing
    import numpy as np
    import xarray as xr

    from jcm import constants as c
    from jcm.forcing import gaussian_grid_columns, read_volcanic_emissions
    lat_deg, lon_deg = _model_latlon_deg(coords)
    locate, area = gaussian_grid_columns(
        lat_deg, lon_deg, np.asarray(coords.horizontal.quadrature_weights),
        c.rearth)
    with xr.open_dataset(str(path)) as ds:
        volc = read_volcanic_emissions(
            ds, locate, area,
            eruption_year=forcing_cfg.get("volcanic_eruption_year", None))
    forcing = _ensure_parent_forcing(forcing, coords)
    return forcing.copy(volcanic_emissions=volc)


def _dust_path(forcing_cfg, key):
    """Resolve one dust forcing key, or ``None`` when unset/opted out."""
    path = _resolve_data_path(
        _reject_year_pattern(forcing_cfg.get(key, None), key))
    return None if path in (None, "", "null") else str(path)


def _attach_dust(forcing, forcing_cfg, coords):
    """Attach the Tegen/HAMMOZ dust inputs (#802; the MSG map, jax-gcm#1017).

    No-op when ``dust_file`` is unset. Otherwise loads the monthly effective-LAI
    potential-source climatology as a ``WRAP_YEAR`` ``TimeSeries`` (the Fortran
    steps it by month start, never interpolates) plus the static preferential
    sources, nine soil-texture fractions and categorical tuning regions, all of
    which ``mo_ham_dust.f90`` treats as mandatory — a missing one raises rather
    than letting the scheme run on an all-coarse, untuned soil. The monthly
    satellite roughness map and the MSG-SEVIRI Saharan map are both optional:
    the former is consumed only on the ``ndurough = 0`` sensitivity path, the
    latter only by ``ndust = 5`` (which raises its own clear error if it is
    missing — see ``DustEmissions._require_companions``). Grid handling as in
    :func:`_attach_dms`.
    """
    if forcing_cfg is None:
        return forcing
    path = _dust_path(forcing_cfg, "dust_file")
    if path is None:
        return forcing
    import xarray as xr

    from jcm.forcing import (read_dust_msg_source, read_dust_preferential,
                             read_dust_regions, read_dust_roughness,
                             read_dust_soil_types, read_dust_source)
    lat_deg, lon_deg = _model_latlon_deg(coords)
    companions = {key: _dust_path(forcing_cfg, key)
                  for key in _DUST_REQUIRED_KEYS}
    missing = sorted(k for k, v in companions.items() if v is None)
    if missing:
        raise ValueError(
            f"forcing.dust_file is set but {missing} resolved to nothing. The "
            "Tegen scheme needs the preferential sources, the nine soil-texture "
            "fractions and the tuning regions alongside the potential-source "
            "map; without them it would emit an untuned, all-coarse-soil flux. "
            "Set them (or 'auto'), or disable dust with forcing.dust_file=null.")
    fields = {}
    with xr.open_dataset(path) as ds:
        fields["dust_source"] = read_dust_source(
            ds, lat_deg=lat_deg, lon_deg=lon_deg)
    readers = {"dust_preferential_file": ("dust_preferential",
                                          read_dust_preferential),
               "dust_soil_types_file": ("dust_soil_types", read_dust_soil_types),
               "dust_regions_file": ("dust_regions", read_dust_regions)}
    for key, (field, reader) in readers.items():
        with xr.open_dataset(companions[key]) as ds:
            fields[field] = reader(ds, lat_deg=lat_deg, lon_deg=lon_deg)
    roughness = _dust_path(forcing_cfg, "dust_roughness_file")
    if roughness is not None:
        with xr.open_dataset(roughness) as ds:
            fields["dust_roughness"] = read_dust_roughness(
                ds, lat_deg=lat_deg, lon_deg=lon_deg)
    msg = _dust_path(forcing_cfg, "dust_msg_file")
    if msg is not None:
        with xr.open_dataset(msg) as ds:
            fields["dust_msg"] = read_dust_msg_source(
                ds, lat_deg=lat_deg, lon_deg=lon_deg)
    forcing = _ensure_parent_forcing(forcing, coords)
    return forcing.copy(**fields)


# ---------------------------------------------------------------------------
# oxidants (shared spectral + pySES resolution)
# ---------------------------------------------------------------------------

def _resolve_oxidant_paths(forcing_cfg):
    """Resolve ``forcing.oxidants_file`` into the single oxidant product's files.

    Shared by the spectral (:func:`_attach_oxidants`) and pySES
    (``jcm.runners._build_pyses_forcing``) paths so ``{year}`` expansion,
    ``hf://`` resolution and the uniform-time-axis validation cannot drift
    between the two — a forked pySES bypass would hand a literal ``{year}``
    brace path (or an unfetched ``hf://`` URL) straight to
    ``xr.open_dataset``. A ``{year}`` pattern expands to the product's yearly
    files; an explicit list is taken verbatim as that one product's file set;
    either way the set is opened together (``open_mfdataset``, by-coords)
    downstream, so :func:`_assert_uniform_time_axis` runs here to reject
    a mixed set up front. Returns a non-empty list of string paths, or ``None``
    when ``oxidants_file`` is unset/empty.
    """
    if forcing_cfg is None:
        return None
    raw = forcing_cfg.get("oxidants_file", None)
    if raw in (None, "", "null"):
        return None
    from omegaconf import ListConfig
    # Per-product coverage and persist policy, resolved HERE so both the
    # spectral and pySES paths (which share this helper) expand a transient
    # oxidant ``{year}`` pattern under the same rule and cannot drift. The
    # mirror publishes no transient oxidants product, but a user bringing
    # their own series whose coverage differs from the surface forcing's sets
    # ``oxidants_available_years``; it falls back to the shared
    # ``available_years`` when unset.
    files = _resolve_data_path(_expand_years(
        raw, forcing_cfg.get("years", None),
        _product_available_years(forcing_cfg, "oxidants_available_years"),
        persist=_persist(forcing_cfg, "oxidants_file"), key="oxidants_file"))
    if isinstance(files, (list, tuple, ListConfig)):
        paths = [str(p) for p in files
                 if str(p) not in ("", "null", "none", "None")]
    elif files in (None, "", "null"):
        return None
    else:
        paths = [str(files)]
    if not paths:
        return None
    # Oxidants are ONE product (its ``{year}`` expansion or explicit file set),
    # so the whole list is a single product for the guard: a lone climatology
    # or one transient product's yearly files are uniform, while a file set
    # straddling integer-month and datetime axes is rejected as malformed.
    _assert_uniform_time_axis([paths], config_key="forcing.oxidants_file")
    return paths


def _resolve_pyses_emission_paths(forcing_cfg):
    """Resolve ``forcing.emissions_file`` into a flat file list for pySES.

    The pySES column backend opens ALL emission files as ONE combined dataset
    (``jcm.dycore.pyses.forcing.attach_jam_forcing`` → a single
    ``open_mfdataset``, by-coords), so every element — a scalar path, an
    ``hf://`` URL, or a ``{year}`` pattern — is expanded and the result
    FLATTENED into one path list for that single open. A ``{year}`` element
    becomes its product's yearly files (via :func:`_forcing_products`, the same
    expansion the spectral path uses), so both a scalar ``{year}`` pattern and a
    ``{year}`` element *inside a list* resolve to real yearly files rather than a
    literal-brace path reaching ``xr.open_dataset``.

    This deliberately differs from the spectral :func:`_attach_emissions`, which
    opens each list element as an INDEPENDENT product with its own time axis
    (per-product ``TimeSeries`` alignment) and can therefore mix a transient
    ``{year}`` product with a 12-month climatology in one list. pySES has no
    per-product alignment machinery — one combined open along a single time
    axis — so a mixed climatology+transient list cannot be aligned and is
    rejected up front by :func:`_assert_uniform_time_axis` (the honest
    semantics here), exactly as the shared oxidant path does. Returns a
    non-empty list of string paths, or ``None`` when ``emissions_file`` is
    unset/empty.
    """
    if forcing_cfg is None:
        return None
    raw = forcing_cfg.get("emissions_file", None)
    if raw in (None, "", "null"):
        return None
    years = forcing_cfg.get("years", None)
    available = _product_available_years(
        forcing_cfg, "emissions_available_years")
    # Keep each list element / ``{year}`` expansion as its own product for the
    # uniform-time-axis guard (the time axis is a per-product property — see
    # :func:`_product_time_axis`), then flatten to the single path list
    # ``attach_jam_forcing`` opens by-coords.
    products: list[list[str]] = []
    for product in _forcing_products(
            raw, years, available,
            persist=_persist(forcing_cfg, "emissions_file"),
            key="emissions_file"):
        resolved = _resolve_data_path(product)
        if isinstance(resolved, (list, tuple)):
            files = [str(p) for p in resolved
                     if str(p) not in ("", "null", "none", "None")]
        elif resolved not in (None, "", "null"):
            files = [str(resolved)]
        else:
            files = []
        if files:
            products.append(files)
    if not products:
        return None
    _assert_uniform_time_axis(products, config_key="forcing.emissions_file")
    return [p for product in products for p in product]


def oxidant_align(forcing_cfg, paths) -> str:
    """Resolve ``forcing.oxidants_align`` for the oxidant file set ``paths``.

    Shared by the spectral (:func:`_attach_oxidants`) and pySES paths so both
    apply the same #884 rule (:func:`jcm.forcing.resolve_align`). ``paths``
    are the RESOLVED local files: an ``auto`` spec was already fetched into
    the Hugging Face cache (whose snapshot path still names the mirror
    product) or points at a packaged file; any other file must declare.
    """
    from jcm.forcing import declare_manifest_align, resolve_align
    spec = (forcing_cfg.get("oxidants_align", "auto")
            if forcing_cfg is not None else "auto")
    # Decide on the ORIGINAL spec first (a fetched path need not name the
    # product), then fall back to the resolved paths (#884).
    spec = declare_manifest_align(spec, _oxidant_spec(forcing_cfg))
    return resolve_align(spec, paths=paths,
                         config_key="forcing.oxidants_align")


def _oxidant_spec(forcing_cfg):
    """Return the pre-fetch (year-expanded, unfetched) ``oxidants_file`` spec."""
    if forcing_cfg is None:
        return None
    raw = forcing_cfg.get("oxidants_file", None)
    if raw in (None, "", "null"):
        return None
    return _expand_years(
        raw, forcing_cfg.get("years", None),
        _product_available_years(forcing_cfg, "oxidants_available_years"),
        persist=_persist(forcing_cfg, "oxidants_file"), key="oxidants_file")


def _attach_oxidants(forcing, forcing_cfg, coords):
    """Attach the oxidant climatology from ``cfg.forcing.oxidants_file``.

    No-op when unset. Loads a HAMMOZ/MACC-style monthly
    ``OH/NO3/O3/H2O2_VMR_avrg (time, mlev, lat, lon)`` mole-fraction
    climatology on ECHAM hybrid model levels into ``forcing.oxidant_vmr`` as
    ``WRAP_YEAR`` ``TimeSeries`` leaves; :class:`PrescribedOxidants` converts
    VMR → molec cm⁻³ in-term where T and p are available. The file's levels
    are mapped **one-to-one** onto the model levels: the level count is
    asserted in :func:`jcm.forcing.read_oxidant_vmr`, and when the model runs
    hybrid vertical coordinates the file's ``hyam``/``hybm`` are additionally
    cross-checked against the model's coefficients here, so a file on
    different 47 levels can't be wired in silently. Horizontal grid handling
    as in :func:`_attach_dms`.

    Supports the same yearly-expansion the anthropogenic emissions path does, so
    the year-matched transient oxidant product recommended for a transient run
    (``oxidants_file=.../{year}.nc`` with ``forcing.years``) actually loads: a
    ``{year}`` pattern expands to one file per year, which are concatenated
    along the time axis (``open_mfdataset``, by-coords) and read with ``auto``
    alignment set by ``forcing.oxidants_align`` (``auto`` resolves only a
    data-mirror product, from its manifest kind — #884; see
    :func:`oxidant_align`). The level-for-level vertical mapping
    is unchanged (the yearly files share the model's hybrid grid).

    Oxidants are handled as **one product**, unlike the per-product emissions
    path. A user-supplied **list** ``oxidants_file`` means the yearly files of a
    *single* oxidant product (exactly what ``{year}`` expansion produces): the
    whole file set is opened together (``open_mfdataset``, by-coords) along one
    time axis and read once. This differs deliberately from
    :func:`_attach_emissions`, whose per-product merge is meaningful because
    emission products carry **disjoint** variables (different sectors/species).
    :func:`jcm.forcing.read_oxidant_vmr` instead requires *every* oxidant file
    to carry **all four** gases (oh/no3/o3/h2o2), so distinct products fully
    overlap — a per-product ``dict.update`` would be pure last-one-wins and
    silently keep only the final file. Genuinely incompatible members in one
    file set (e.g. an integer-month climatology mixed with datetime transients)
    are rejected up front by :func:`_assert_uniform_time_axis` rather
    than left to ``open_mfdataset`` to NaN-fill or clash cryptically.
    """
    if forcing_cfg is None:
        return forcing
    paths = _resolve_oxidant_paths(forcing_cfg)
    if not paths:
        return forcing

    import xarray as xr

    from jcm.forcing import read_oxidant_vmr, validate_oxidant_levels
    lat_deg, lon_deg = _model_latlon_deg(coords)
    nlev = int(coords.nodal_shape[0])

    # ``data_vars="minimal"`` so only the time-dependent VMR fields are
    # concatenated across a multi-year set: the static ``hyam``/``hybm`` hybrid
    # coefficients carry no time axis and must stay 1-D (the default
    # ``data_vars="all"`` would stack them to a spurious ``(nfiles, mlev)`` that
    # breaks ``read_oxidant_vmr`` / ``validate_oxidant_levels``).
    ds = (open_yearly_files(paths, data_vars="minimal")
          if len(paths) > 1 else xr.open_dataset(paths[0]))
    ref = paths if len(paths) > 1 else paths[0]
    try:
        mapping = read_oxidant_vmr(
            ds, nlev=nlev, lat_deg=lat_deg, lon_deg=lon_deg,
            align_mode=oxidant_align(forcing_cfg, paths),
            persist=_persist(forcing_cfg, "oxidants_file"),
            anchors=_monthly_anchors(forcing_cfg))
        validate_oxidant_levels(ds, coords, ref)
        check_oxidants_on_model_levels(coords, paths, ds)
    finally:
        ds.close()
    if not mapping:
        return forcing
    forcing = _ensure_parent_forcing(forcing, coords)
    return forcing.copy(oxidant_vmr=mapping)


# ---------------------------------------------------------------------------
# merge-compatibility guard (thin adapters over the engine)
# ---------------------------------------------------------------------------

def _product_time_axis(product):
    """One product's combined time axis (thin adapter over the engine).

    See :func:`jcm.data.input_resolution.product_time_axis` — the single home
    for the merge-key computation shared with the Python door.
    """
    return ir.product_time_axis(product)


def _assert_uniform_time_axis(products, *, config_key) -> None:
    """Reject a product set that cannot share one by-coords time axis.

    Thin adapter over :func:`jcm.data.input_resolution.assert_uniform_time_axis`
    — the merge-compatibility rule lives once in the engine (#750/#751).
    """
    ir.assert_uniform_time_axis(products, config_key=config_key)


# ---------------------------------------------------------------------------
# MACv2-SP plume weights
# ---------------------------------------------------------------------------

def _attach_macv2_weights(forcing, forcing_cfg, coords):
    """Attach time-varying MACv2-SP plume weights from ``forcing.macv2_file``.

    No-op when unset. Loads the ``year_weight``/``ann_cycle`` scalings from a
    ``MACv2.0-SP_v1.nc`` file (via :func:`jcm.forcing.read_macv2_weights`) onto
    ``forcing.aerosol_year_weight`` / ``aerosol_ann_cycle`` — the fields the
    MACv2-SP aerosol term reads for per-year amplitude and the seasonal cycle.
    Without a file these default to all-ones (perpetual year-2005 amplitude, no
    seasonal cycle); ``forcing=macv2_sp`` sets the key. ``macv2_file=auto`` (that
    config's default) resolves to the repo-packaged SPv2.1 file
    (:func:`jcm.forcing.packaged_macv2_path`); an explicit path overrides. The
    weights are plume-indexed and grid-independent, so no regridding is needed.
    """
    if forcing_cfg is None:
        return forcing
    raw = forcing_cfg.get("macv2_file", None)
    if raw in (None, "", "null"):
        return forcing
    from jcm.forcing import packaged_macv2_path
    path = _resolve_data_path(
        packaged_macv2_path() if raw == "auto" else raw)
    from jcm.forcing import read_macv2_weights
    year_weight, ann_cycle = read_macv2_weights(
        str(path), persist=_persist(forcing_cfg, "macv2_file"))
    forcing = _ensure_parent_forcing(forcing, coords)
    return forcing.copy(aerosol_year_weight=year_weight,
                        aerosol_ann_cycle=ann_cycle)


# ---------------------------------------------------------------------------
# prescribed surface fluxes (forced mode, jax-gcm#301)
# ---------------------------------------------------------------------------


def _attach_land_skin_temperature(forcing, forcing_cfg, coords):
    """Attach an opt-in, strictly date-aligned control-run temperature archive."""
    if forcing_cfg is None:
        return forcing
    spec = forcing_cfg.get("land_skin_temperature_file", None)
    if spec is None:
        return forcing
    import xarray as xr
    from jcm.forcing import read_land_skin_temperature

    path = str(_resolve_data_path(_reject_year_pattern(
        spec, "land_skin_temperature_file")))
    lat, lon = _model_latlon_deg(coords)
    with xr.open_dataset(path) as ds:
        temperature = read_land_skin_temperature(ds, lat, lon, source=path)
    provenance.record_input(path)
    provenance.record_fact("land_skin_temperature", f"file:{path}")
    return _ensure_parent_forcing(forcing, coords).copy(
        land_skin_temperature=temperature)


def _attach_slim_properties(forcing, forcing_cfg, coords):
    """Attach SLIM's surface properties from ``cfg.forcing.slim_file``.

    No-op when unset. The file is SLIM's surface dataset regridded to the
    model grid (``land_model: slim``; read by
    :func:`jcm.physics.surface.slim.properties.read_slim_properties`).
    """
    if forcing_cfg is None:
        return forcing
    spec = forcing_cfg.get("slim_file", None)
    if spec in (None, "", "null"):
        return forcing
    import xarray as xr

    from jcm.physics.surface.slim.properties import read_slim_properties

    path = str(_resolve_data_path(_reject_year_pattern(spec, "slim_file")))
    lat, lon = _model_latlon_deg(coords)
    with xr.open_dataset(path) as ds:
        props = read_slim_properties(ds, lat, lon, source=path)
    provenance.record_input(path)
    provenance.record_fact("slim_properties", f"file:{path}")
    return _ensure_parent_forcing(forcing, coords).copy(slim_properties=props)


def _attach_prescribed_surface_fluxes(forcing, forcing_cfg, coords):
    """Attach forced-mode surface fluxes from ``cfg.forcing.prescribed_surface_flux``.

    No-op when the block is unset. Two mutually exclusive sources:

    - ``constants``: a mapping with all four flux names to scalar values,
      broadcast to uniform ``(nlon, nlat)`` maps — the constant-flux
      aquaplanet / smoke-test door;
    - ``file``: a netCDF already on the model grid carrying all four as
      variables dimensioned ``(lat, lon)`` (static) or with a leading
      ``time`` axis (a ``TimeSeries``) — the archived-coupler-flux door, read
      by :func:`jcm.forcing.read_prescribed_surface_fluxes` (the same reader a
      Python caller uses). A time-resolved file must declare its alignment
      with the block's ``align`` key (``wrap_year`` | ``by_date`` |
      ``by_date_interp``): the default ``auto`` resolves only data-mirror
      products and no mirror product carries fluxes, so it raises — the
      timestamps alone cannot tell a monthly climatology from a one-year
      transient archive (#884, :func:`jcm.forcing.resolve_align`).

    All four fields are required together: a partially prescribed surface
    is not a defined mode (the forced terms deliver nothing interactively),
    so a missing variable raises here rather than surfacing as a confusing
    ``None``-field error at physics composition. A coupler driving jcm
    programmatically bypasses this and sets the ``prescribed_*`` fields on
    ``ForcingData`` directly.
    """
    if forcing_cfg is None:
        return forcing
    block = forcing_cfg.get("prescribed_surface_flux", None)
    if block in (None, "", "null"):
        return forcing
    constants = block.get("constants", None)
    path = block.get("file", None)
    if (constants is None) == (path in (None, "", "null")):
        raise ValueError(
            "forcing.prescribed_surface_flux needs exactly one of "
            "'constants' or 'file'."
        )

    import jax.numpy as jnp

    align = str(block.get("align", "auto"))
    persist = ir.check_persist(block.get("persist", ir.PERSIST_STRICT),
                               "forcing.prescribed_surface_flux.persist")
    if constants is not None:
        if align != "auto" or persist != ir.PERSIST_STRICT:
            # Constants have no time axis; an explicit align/persist is a
            # config mistake (probably meant for a file), not something to
            # ignore.
            raise ValueError(
                "forcing.prescribed_surface_flux.align/persist apply only to "
                f"a 'file' source; got align={align!r}, persist={persist!r} "
                "with 'constants'.")
        missing = [v for v in PRESCRIBED_FLUX_FILE_VARS if v not in constants]
        if missing:
            raise ValueError(
                "forcing.prescribed_surface_flux.constants is missing "
                f"{missing}; all of {tuple(PRESCRIBED_FLUX_FILE_VARS)} are "
                "required (contract units/signs: "
                "docs/source/design/surface_exchange.md)."
            )
        nlon, nlat = coords.horizontal.nodal_shape
        fields = {field: jnp.full((nlon, nlat), float(constants[var]))
                  for var, field in PRESCRIBED_FLUX_FILE_VARS.items()}
        provenance.record_fact("prescribed_surface_flux", "constants")
    else:
        import xarray as xr

        from jcm.forcing import read_prescribed_surface_fluxes

        # Validate/reorient against the model's OWN lat/lon, exactly like the
        # other gridded forcing loaders (dms/dust/ozone): see the reader.
        lat_deg, lon_deg = _model_latlon_deg(coords)
        path = str(_resolve_data_path(path))
        with xr.open_dataset(path) as ds:
            fields = read_prescribed_surface_fluxes(
                ds, lat_deg, lon_deg,
                align_mode=align,
                source=f"prescribed_surface_flux file {path}",
                persist=persist)
        provenance.record_fact("prescribed_surface_flux", f"file:{path}")
        provenance.record_input(path)

    forcing = _ensure_parent_forcing(forcing, coords)
    return forcing.copy(**fields)


# ---------------------------------------------------------------------------
# ocean surface current (coupled momentum/wind10w, jax-gcm#915)
# ---------------------------------------------------------------------------


def _attach_ocean_current(forcing, forcing_cfg, coords):
    """Attach a coupled ocean surface current from ``cfg.forcing.ocean_current``.

    No-op when the block is unset (the default: ``ForcingData.ocean_u/v``
    stay ``None``, read as a zero current — a surface at rest, bit-identical
    to a run that never sets this block). Mirrors
    :func:`_attach_prescribed_surface_fluxes` exactly, down to the two
    mutually exclusive sources:

    - ``constants``: a mapping with both ``ocean_u``/``ocean_v`` names to
      scalar values, broadcast to uniform ``(nlon, nlat)`` maps — a steady
      current for an idealised run;
    - ``file``: a netCDF already on the model grid carrying both as
      variables dimensioned ``(lat, lon)`` (static) or with a leading
      ``time`` axis (a ``TimeSeries``) — the archived-coupler-current door,
      read by :func:`jcm.forcing.read_ocean_current` (the same reader a
      Python caller uses). A time-resolved file must declare its alignment
      with the block's ``align`` key (``wrap_year`` | ``by_date`` |
      ``by_date_interp``): the default ``auto`` resolves only data-mirror
      products and no mirror product carries an ocean current, so it raises
      (#884, :func:`jcm.forcing.resolve_align`).

    Both components are required together: a current with only one
    component is not a defined input (it isn't a current), so a missing
    variable raises here rather than surfacing as a confusing partial field
    later. A coupler driving jcm programmatically bypasses this and sets
    ``ocean_u``/``ocean_v`` on ``ForcingData`` directly.
    """
    if forcing_cfg is None:
        return forcing
    block = forcing_cfg.get("ocean_current", None)
    if block in (None, "", "null"):
        return forcing
    constants = block.get("constants", None)
    path = block.get("file", None)
    if (constants is None) == (path in (None, "", "null")):
        raise ValueError(
            "forcing.ocean_current needs exactly one of 'constants' or "
            "'file'."
        )

    import jax.numpy as jnp
    from jcm.forcing import OCEAN_CURRENT_FILE_VARS

    align = str(block.get("align", "auto"))
    persist = ir.check_persist(block.get("persist", ir.PERSIST_STRICT),
                               "forcing.ocean_current.persist")
    if constants is not None:
        if align != "auto" or persist != ir.PERSIST_STRICT:
            raise ValueError(
                "forcing.ocean_current.align/persist apply only to a "
                f"'file' source; got align={align!r}, persist={persist!r} "
                "with 'constants'.")
        missing = [v for v in OCEAN_CURRENT_FILE_VARS if v not in constants]
        if missing:
            raise ValueError(
                f"forcing.ocean_current.constants is missing {missing}; "
                f"both of {tuple(OCEAN_CURRENT_FILE_VARS)} are required."
            )
        nlon, nlat = coords.horizontal.nodal_shape
        fields = {field: jnp.full((nlon, nlat), float(constants[var]))
                  for var, field in OCEAN_CURRENT_FILE_VARS.items()}
        provenance.record_fact("ocean_current", "constants")
    else:
        import xarray as xr

        from jcm.forcing import read_ocean_current

        # Validate/reorient against the model's OWN lat/lon — native-grid-
        # only, like every other gridded forcing loader (see the reader's
        # docstring for why this is the right choice for a vector field).
        lat_deg, lon_deg = _model_latlon_deg(coords)
        path = str(_resolve_data_path(path))
        with xr.open_dataset(path) as ds:
            fields = read_ocean_current(
                ds, lat_deg, lon_deg,
                align_mode=align,
                source=f"ocean_current file {path}",
                persist=persist)
        provenance.record_fact("ocean_current", f"file:{path}")
        provenance.record_input(path)

    forcing = _ensure_parent_forcing(forcing, coords)
    return forcing.copy(**fields)
