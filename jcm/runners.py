"""Build models and run simulations from a Hydra ``DictConfig``.

This is the bridge between the Hydra config groups in ``jcm/config/`` and the
construction of ``Model``, ``TerrainData``, ``DiffusionFilter`` and the various
physics packages. Keeps ``main.py`` minimal so other harnesses (notebooks,
integration tests) can import the same builders directly without going through
Hydra's CLI machinery.

By design (#640) this module contains **no science**: it parses config and
calls the library — the initial-state builders in :mod:`jcm.initial_states`, the weights and
burdens in :mod:`jcm.analysis`, the forcing helpers in :mod:`jcm.forcing`, the
relaxation profiles in :mod:`jcm.nudging`, and the various scheme constructors.
Every scientific choice lives in one of those homes with its own tests, so a
diff of this file should never need a scientific reviewer — only a config one.
New behaviour is added by promoting the science into a library home and calling
it from here, not by growing logic in the runner.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
import types
from pathlib import Path
from typing import Any

import jax
from omegaconf import DictConfig, OmegaConf

from jcm import progress as _progress
from jcm import provenance, temporal_aggregation
from jcm.data import mirror_manifest as mm
from jcm.diffusion import DiffusionFilter
from jcm.forcing import expand_yearly_files
from jcm.initial_states import (
    balanced_isothermal_state,
    jw_state,
)
from jcm.model import Model, ModelPredictions
from jcm.physics.physics_term import with_field_overrides
from jcm.physics.radiation.band_config import RadiationBandConfig
from jcm.physics.resolution_defaults import (
    default_parameters,
    defaults_flag_kwargs,
    spectral_truncation,
)
from jcm.single_column_model import select_column
from jcm.terrain import DEFAULT_FMASK_THRESHOLD, TerrainData
from jcm.utils import get_coords


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Host (CPU) device topology
# ---------------------------------------------------------------------------

def configure_host_device_count(n: int | None) -> None:
    """Expose ``n`` CPU devices to JAX so an ``spmd_mesh`` can shard over cores.

    JAX presents a *single* CPU device by default regardless of how many cores
    the host has, so multi-CPU SPMD needs the device count raised *before* the
    CPU backend initialises. This sets ``jax_num_cpu_devices``, which only
    takes effect if no JAX device has been touched yet — i.e. when called as
    the very first thing after ``import jax`` in a script/notebook (before
    importing ``jcm``).

    We also append ``--xla_cpu_enable_concurrency_optimized_scheduler=false``
    to ``XLA_FLAGS`` (idempotently) to reduce how many CPU collectives the
    thunk executor runs concurrently. It does not by itself prevent the
    ``rendezvous.h`` abort that complex graphs (e.g. ECHAM physics) hit at
    >= 8 CPU devices: that is prevented by the unique collective channel ids
    ``jcm.utils.get_coords`` installs for a CPU ``spmd_mesh``
    (``jcm/_xla_cpu_collectives.py``). Like the device count, the flag only
    takes effect when set before the backend initialises.

    ``None`` or ``<= 1`` is a no-op (single-device run). If the backend is
    already live (e.g. under the CLI, where importing the model stack
    initialises it) neither the count nor the flag can change: we leave them,
    then validate and log a warning if the count falls short, pointing at the
    env-var lever the shell can set before the process starts:
    ``XLA_FLAGS="--xla_force_host_platform_device_count=N"``.
    """
    if not n or int(n) <= 1:
        return
    n = int(n)
    import jax

    # Scheduler flag (idempotent); harmless on GPU. Must precede any
    # device touch to take effect, hence set on the env before the calls below.
    _flag = "--xla_cpu_enable_concurrency_optimized_scheduler=false"
    if _flag not in os.environ.get("XLA_FLAGS", ""):
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + _flag).strip()

    try:
        jax.config.update("jax_num_cpu_devices", n)
    except RuntimeError:
        # The CPU backend is already live (importing the model stack touches
        # it), so the count can no longer be raised from here. If the env var
        # was set before the process started we may already have the devices
        # we need — only warn when we actually fall short.
        pass

    got = jax.device_count()
    if got != n:
        logger.warning(
            "Requested %d CPU devices but JAX exposes %d — the backend was "
            "already initialised. Set it before the process starts, e.g. "
            "`export XLA_FLAGS=--xla_force_host_platform_device_count=%d`.",
            n, got, n,
        )


# ---------------------------------------------------------------------------
# Coordinate system
# ---------------------------------------------------------------------------

def _grid_level_table(grid):
    """Hybrid levels named by ``grid.level_table``, or ``None`` if unset.

    ``level_table`` is either inline ``{a: [...], b: [...]}`` half-level
    coefficients or the path of a netCDF file carrying ECHAM's
    ``vct_a``/``vct_b`` (``hf://`` and the usual path resolution apply, with
    provenance recorded). It only means something on a ``hybrid`` grid, so any
    other family raises rather than ignore it. ``grid.layers``, when also
    given, must equal the table's ``len(a) - 1``.
    """
    table = grid.get("level_table", None)
    if table is None:
        return None
    if grid.get("vertical", None) != "hybrid":
        raise ValueError(
            f"grid.level_table is a hybrid-level table but grid.vertical="
            f"{grid.get('vertical', None)!r}; set grid.vertical=hybrid.")
    from omegaconf import OmegaConf

    from jcm.physics.echam.echam_levels import levels_from_level_table
    if OmegaConf.is_config(table):
        table = OmegaConf.to_container(table, resolve=True)
    if isinstance(table, str):
        table = _resolve_data_path(table)
    return levels_from_level_table(table, grid.get("layers", None))


def build_coords(cfg: DictConfig):
    """Build a ``CoordinateSystem`` from ``cfg.grid``.

    ``cfg.grid.vertical`` is the coordinate *family* — ``sigma`` for
    equidistant sigma coordinates, ``speedy`` for SPEEDY's own sigma table
    (the hand-tuned 7- and 8-layer tables of the Fortran model, the Frierson
    (2006) stretch for any other count: the same levels the Python API's
    ``get_speedy_coords`` builds), ``hybrid`` for an ICON-style
    ``HybridCoordinates`` table. SPEEDY's physics is tuned on its own table
    and relies on its thin lowest layer and stratospheric top levels
    (``docs/source/design/speedy_variable_levels.md``); run on an equidistant
    grid it is a different, untuned model (at T31L8 the net TOA flux moves by
    about -15 W/m2 and the cloud cover by +0.11), so the SPEEDY grids use
    this family and ``sigma`` is for physics that does not care about the
    spacing (Held-Suarez). Layer count is independent of physics: each
    physics package is responsible for raising if it can't accept the chosen
    ``cfg.grid.layers``. A ``hybrid`` grid may instead name its own
    half-level table with ``cfg.grid.level_table`` (see
    :func:`_grid_level_table`); the layer count is then the table's.

    ``cfg.grid.spmd_mesh`` (optional) is a ``[x, y, z]`` triple specifying
    the SPMD device mesh over (longitude, latitude, vertical); pass ``null``
    or omit to run on a single device.
    """
    grid = cfg.grid
    truncation = grid.spectral_truncation
    user_levels = _grid_level_table(grid)
    layers = user_levels.layers if user_levels is not None else grid.layers
    spmd_mesh = grid.get("spmd_mesh", None)
    spmd_mesh = tuple(spmd_mesh) if spmd_mesh is not None else None

    vertical = grid.vertical
    if vertical == "sigma":
        from dinosaur.sigma_coordinates import SigmaCoordinates
        return get_coords(
            vertical_coords=SigmaCoordinates.equidistant(layers),
            spectral_truncation=truncation,
            spmd_mesh=spmd_mesh,
        )
    if vertical == "speedy":
        from jcm.physics.speedy.physical_constants import compute_sigma_boundaries
        return get_coords(
            vertical_coords=compute_sigma_boundaries(layers),
            spectral_truncation=truncation,
            spmd_mesh=spmd_mesh,
        )
    if vertical == "hybrid":
        # ECHAM/ICON ship pre-tuned full-depth hybrid tables for 47 / 95
        # levels (``layers``); any other table is the user's own, named by
        # ``grid.level_table``. Keep the error chatty so the failure mode is
        # obvious.
        from jcm.physics.echam.echam_levels import get_echam_levels
        if user_levels is not None:
            vert = user_levels
        else:
            try:
                vert = get_echam_levels(layers)
            except ValueError as exc:
                raise ValueError(
                    f"hybrid coords with {layers} levels are not "
                    "pre-configured. Use one of the supported counts "
                    "(47, 95) or name your own half-level table with "
                    "grid.level_table ({a: [...], b: [...]} or a netCDF "
                    "file with vct_a/vct_b)."
                ) from exc
        return get_coords(
            vertical_coords=vert,
            spectral_truncation=truncation,
            spmd_mesh=spmd_mesh,
        )
    raise ValueError(
        f"Unknown grid.vertical={vertical!r}; expected 'sigma', 'speedy' or "
        "'hybrid'."
    )


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------

def _parameters_specs_from_init(term_cls) -> dict[str, type]:
    """Discover Parameters-typed kwargs on a term's ``__init__``.

    Returns a mapping from ``__init__`` kwarg name to the
    Parameters-like class declared as its (possibly ``Optional``) type
    annotation. A class is considered Parameters-like if it exposes a
    ``default`` classmethod — the structural marker used uniformly by
    every scheme (``ConvectionParameters.default()``,
    ``ModRadConParameters.default()``, …).

    The runner uses this mapping to decide which YAML blocks should be
    interpreted as Parameters field-override dicts (defaulted via
    ``ParamsCls.default()``) versus plain pass-through kwargs.
    """
    import inspect
    import typing

    try:
        hints = typing.get_type_hints(term_cls.__init__)
    except (NameError, TypeError):
        # Forward refs that fail to resolve, or no annotations: treat
        # everything as plain kwargs.
        return {}

    sig_params = inspect.signature(term_cls.__init__).parameters
    specs: dict[str, type] = {}
    for kwarg_name in sig_params:
        if kwarg_name == "self":
            continue
        annot = hints.get(kwarg_name)
        if annot is None:
            continue
        # Strip Optional[X] / Union[X, None] / X | None.
        origin = typing.get_origin(annot)
        if origin in (typing.Union, types.UnionType):
            non_none = [a for a in typing.get_args(annot) if a is not type(None)]
            if len(non_none) != 1:
                continue
            annot = non_none[0]
        # Structural test: anything with a ``default`` classmethod is a
        # Parameters dataclass for our purposes.
        if isinstance(annot, type) and callable(getattr(annot, "default", None)):
            specs[kwarg_name] = annot
    return specs


def _build_term(term_name: str, term_entry: dict, truncation: int | None = 63):
    """Instantiate a single ``PhysicsTerm`` from a YAML term entry.

    Each ``cfg.physics.terms.<name>`` block names a term class via
    ``_target_`` plus optional kwargs. The runner introspects the
    term's ``__init__`` annotations: kwargs typed with a Parameters
    class (``ConvectionParameters | None``, …) are treated as
    field-override dicts — defaults come from ``ParamsCls.default()``,
    the user only has to supply the fields they want to tune. Any
    other kwargs are passed through as plain ``__init__`` arguments
    (used by terms like ``UpperSponge`` that take primitive values
    rather than Parameters dataclasses).

    A Parameters class with resolution-dependent defaults gets the defaults
    for ``truncation`` (the run's grid) as the base of the overrides, and a
    term that accepts ``params_are_defaults`` is told so, which lets its
    ``cache_coords`` check the grid (:mod:`jcm.physics.resolution_defaults`).
    """
    from hydra.utils import get_class

    if not isinstance(term_entry, dict) or "_target_" not in term_entry:
        raise ValueError(
            f"physics.terms.{term_name!r} must be a dict containing "
            f"'_target_'; got {term_entry!r}"
        )
    entry = dict(term_entry)
    target = entry.pop("_target_")
    term_cls = get_class(target)

    init_kwargs: dict = {}
    for kwarg_name, params_cls in _parameters_specs_from_init(term_cls).items():
        # The same conversion the factory-built presets use (echam_physics),
        # so both preset styles give an override identical semantics: the
        # base is the scheme's defaults for the run's grid.
        init_kwargs[kwarg_name] = with_field_overrides(
            default_parameters(params_cls, truncation),
            entry.pop(kwarg_name, None),
            scheme=f"physics.terms.{term_name}.{kwarg_name}")
    init_kwargs.update(defaults_flag_kwargs(term_cls, True))

    # Anything left is a plain-kwarg pass-through (e.g. UpperSponge's
    # n_sponge_levels, sponge_timescale_s).
    init_kwargs.update(entry)
    return term_cls(**init_kwargs)


#: Term-list keys the land model reaches (``physics.land_model``).
_LAND_TERM_KEYS = ("echam_boundary_conditions", "tte_tke_vertical_diffusion",
                   "echam_surface_exchange")


#: Term-list keys of the SPEEDY host the land model reaches.
_SPEEDY_LAND_TERM_KEYS = ("speedy_forcing", "speedy_surface_flux")


def _apply_land_model(terms_cfg: dict, land_model: str, slim_overrides) -> dict:
    """Wire ``physics.land_model`` into an ECHAM or a SPEEDY term list.

    ECHAM: ``prescribed`` (the default) leaves the list as it is. ``slim`` hands
    SLIM's constants (``physics.slim_land``, field overrides of
    :class:`~jcm.physics.surface.slim.SlimParameters`) to the vertical
    diffusion and, with the albedo mode, to the boundary conditions, and inserts
    :class:`~jcm.physics.surface.slim.SlimLand` before the surface-exchange
    publisher, i.e. after the convection and the microphysics, as
    ``echam_physics(land_model="slim")`` composes it.

    SPEEDY (a list with ``speedy_surface_flux``): ``None`` (the default)
    leaves the term's own default, the slab; ``slab``, ``prescribed`` or
    ``slim`` set it on the surface and forcing terms, and ``slim`` hands both
    SLIM's constants, as ``speedy_physics(land_model=...)`` composes it.
    """
    if "speedy_surface_flux" in terms_cfg:
        return _apply_speedy_land_model(terms_cfg, land_model, slim_overrides)
    if land_model in (None, "prescribed"):
        if slim_overrides:
            raise ValueError("physics.slim_land sets SLIM's constants, which only "
                             "physics.land_model=slim composes.")
        return terms_cfg
    if land_model != "slim":
        raise ValueError(
            f"physics.land_model must be 'prescribed' or 'slim', got {land_model!r}")
    missing = [k for k in _LAND_TERM_KEYS if terms_cfg.get(k) is None]
    if missing:
        raise ValueError(
            f"physics.land_model=slim needs the ECHAM terms {missing} in physics.terms.")
    slim_overrides = dict(slim_overrides or {})
    out = {}
    for name, entry in terms_cfg.items():
        if name == "echam_surface_exchange":
            out["slim_land"] = {"_target_": "jcm.physics.surface.slim.SlimLand",
                                "params": dict(slim_overrides)}
        if name == "echam_boundary_conditions":
            entry = {**entry, "slim_albedo": slim_overrides.get("albedo", "slim"),
                     "slim_params": dict(slim_overrides)}
        if name == "tte_tke_vertical_diffusion":
            entry = {**entry, "land_model": "slim", "slim_params": dict(slim_overrides)}
        out[name] = entry
    return out


def _apply_speedy_land_model(terms_cfg: dict, land_model, slim_overrides) -> dict:
    """Wire ``physics.land_model`` into a SPEEDY term list (see :func:`_apply_land_model`)."""
    from jcm.physics.speedy.speedy_terms import SPEEDY_LAND_MODELS

    if land_model != "slim" and slim_overrides:
        raise ValueError("physics.slim_land sets SLIM's constants, which only "
                         "physics.land_model=slim composes.")
    # The forcing term's albedo and the surface term's land must agree on
    # whether the land is SLIM: a SLIM surface under a slab albedo would
    # brighten the land with the prescribed snow while SLIM's own snow
    # evolves. The forcing term reads its land only for that (slab and
    # prescribed share SPEEDY's albedo), so a slab or prescribed surface under
    # either is one land. physics.land_model must not contradict a land set
    # on a term (+physics.terms.<term>.land_model=...).
    own = {k: (terms_cfg.get(k) or {}).get("land_model", None)
           for k in _SPEEDY_LAND_TERM_KEYS}
    set_on_terms = {v for v in own.values() if v is not None}
    if land_model is None:
        if len({v == "slim" for v in own.values()}) > 1:
            raise ValueError(
                f"speedy_forcing and speedy_surface_flux run different lands {own}; "
                "set physics.land_model to choose one for both.")
        return terms_cfg
    if set_on_terms - {land_model}:
        raise ValueError(
            f"physics.land_model={land_model} contradicts the land set on a term {own}.")
    if land_model not in SPEEDY_LAND_MODELS:
        raise ValueError(
            f"physics.land_model on SPEEDY must be one of {SPEEDY_LAND_MODELS}, "
            f"got {land_model!r}")
    missing = [k for k in _SPEEDY_LAND_TERM_KEYS if terms_cfg.get(k) is None]
    if missing:
        raise ValueError(
            f"physics.land_model={land_model} needs the SPEEDY terms {missing} in "
            "physics.terms.")
    extra = {"land_model": land_model}
    if land_model == "slim":
        extra["slim_params"] = dict(slim_overrides or {})
    return {name: ({**entry, **extra} if name in _SPEEDY_LAND_TERM_KEYS else entry)
            for name, entry in terms_cfg.items()}


def build_physics(cfg: DictConfig, coords=None):
    r"""Build a ``ComposablePhysics`` from ``cfg.physics.terms``.

    ``cfg.physics.terms`` is an ordered mapping from term name to a
    Hydra-style entry::

        physics:
          checkpoint_terms: true
          vectorize_columns: true
          detach_terms: []     # term names cut from the derivative (optional)
          terms:
            tiedtke_convection:
              _target_: jcm.physics.convection.tiedtke_nordeng.TiedtkeConvection
              params:
                entrpen: 4.0e-4
            rrtmgp_radiation:
              _target_: jcm.physics.radiation.rrtmgp.RRTMGPRadiation

    Override individual fields from the CLI without editing YAML, e.g.::

        python -m jcm.main physics=echam \
            physics.terms.tiedtke_convection.params.entrpen=4e-4

    Swap a term for an alternative by overriding its ``_target_`` (and
    optionally its kwargs) at the CLI, or by composing a preset YAML
    that pulls in ``physics: echam`` via ``defaults`` and then
    overrides individual term entries.

    A factory-built preset (``physics.builder`` set, e.g. ``echam-jam``)
    has no ``terms`` node; its keys are the factory's keyword arguments,
    and a per-scheme field is set through that scheme's argument::

        python -m jcm.main physics=echam-jam \
            +physics.convection.entrpen=4e-4

    The factory applies the mapping on top of the ``Parameters`` object it
    would otherwise build, through the same conversion as the term-list
    path (:func:`~jcm.physics.physics_term.with_field_overrides`).

    ``coords`` is the model grid when it is known before the physics (the
    dinosaur path builds it first, the pySES path passes its dycore's grid to
    the build of the physics the model runs). Schemes with
    resolution-dependent defaults then take the defaults for its truncation
    (the T63 row, with a warning, for a grid that has none); without it they
    take the T63 defaults (:mod:`jcm.physics.resolution_defaults`).
    """
    from omegaconf import OmegaConf

    from jcm.physics.composable_physics import ComposablePhysics

    physics_cfg = cfg.physics
    # Two physics-config styles: an explicit ``terms`` list (the default), or a
    # ``builder`` that delegates to a factory which already encodes the term
    # ordering. The factory style is how multi-term, order-sensitive packages
    # (notably the JAM aerosol chain, which is split around the cloud term) are
    # configured without re-expressing that ordering as flat YAML.
    if physics_cfg.get("builder", None) is not None:
        return _build_physics_from_factory(
            _resolve_nudging_dependent_physics(cfg, physics_cfg), coords)

    terms_raw = physics_cfg.get("terms", None)
    if terms_raw is None:
        raise ValueError(
            "cfg.physics.terms is required (unless physics.builder is set). "
            "Each entry must declare a _target_ pointing at a PhysicsTerm "
            "subclass."
        )
    terms_cfg = OmegaConf.to_container(terms_raw, resolve=True) or {}
    slim_cfg = physics_cfg.get("slim_land", None)
    terms_cfg = _apply_land_model(
        terms_cfg, physics_cfg.get("land_model", None),
        None if slim_cfg is None else OmegaConf.to_container(slim_cfg, resolve=True))
    truncation = 63 if coords is None else spectral_truncation(coords)

    terms = []
    for term_name, term_entry in terms_cfg.items():
        if term_entry is None:
            # Allow turning a term off via Hydra's `~` removal idiom or
            # an explicit ``null`` in the YAML — useful when inheriting
            # a default term list and dropping a term in the override.
            continue
        terms.append(_build_term(term_name, term_entry, truncation))

    # `band_config` is left unset (jax-gcm#926's final design): a value
    # precomputed here, like `RadiationBandConfig.for_terms(terms)` used to
    # be, is indistinguishable from a genuine user override once handed to
    # `ComposablePhysics(...)`, so it would survive a later
    # `replace("radiation", ...)`/`remove`/`+` on this physics object
    # VERBATIM even after the radiation term it was computed FOR is gone.
    # `_finalize`/`cache_coords()` (called by `Model.__init__`) derives the
    # identical value lazily, from whichever radiation term is actually in
    # the final term set.
    physics = ComposablePhysics(
        terms=terms,
        checkpoint_terms=physics_cfg.get("checkpoint_terms", True),
        vectorize_columns=physics_cfg.get("vectorize_columns", False),
        detach_terms=tuple(physics_cfg.get("detach_terms", None) or ()),
    )
    return physics


#: Physics ``builder`` names → factory callables returning a ``ComposablePhysics``
#: with its own validated term ordering (and band_config/vectorize handled
#: internally). The factory already orders the JAM aerosol chain (incl. the
#: pre/post-cloud split), so the preset YAML only carries factory arguments:
#: scalar flags, plus field-override mappings for the per-scheme ``Parameters``
#: arguments, which each registered factory must accept and apply on top of
#: its own resolved object (see ``echam_physics``).
def _physics_factories():
    from jcm.physics.echam.echam_terms import echam_physics
    return {"echam_physics": echam_physics}


#: Yaml keys consumed by the runner itself, not the physics factory.
_CONFIG_ONLY_PHYSICS_KEYS = frozenset({
    "builder", "radiation_chunk_size", "defaults",
})

def _resolve_nudging_dependent_physics(cfg, physics_cfg):
    """Fill ``jam_dust_nudged: null`` from ``cfg.nudging.enabled``.

    HAM's ``ndust = 4`` regional threshold vector differs between free-running
    (1.05/1.45) and nudged (0.95/1.25) T63, and the runner appends the nudging
    term *after* physics is composed, so the dust term cannot see it. ``null``
    means "follow the run"; an explicit true/false wins.
    """
    from omegaconf import OmegaConf

    if physics_cfg.get("jam_dust_nudged", False) is not None:
        return physics_cfg
    nudging = cfg.get("nudging", None)
    enabled = bool(nudging is not None and nudging.get("enabled", False))
    return OmegaConf.merge(physics_cfg, {"jam_dust_nudged": enabled})


def _build_physics_from_factory(physics_cfg, coords=None):
    """Build physics by delegating to a factory named by ``physics.builder``.

    The factory keyword args present in the YAML are forwarded; keys the
    runner itself consumes (``_CONFIG_ONLY_PHYSICS_KEYS``) are skipped. A
    per-scheme block (``physics.convection: {entrpen: 4e-4}``) arrives as a
    plain mapping and is forwarded as one: only the factory knows the object
    it would otherwise build, so it applies the fields on top of that object
    (a runner-built object would reset the factory's own choices).
    Anything else is an ERROR — a typo'd or removed key silently falling
    back to defaults invalidates the experiment that set it.
    """
    import inspect

    from omegaconf import OmegaConf

    factories = _physics_factories()
    builder = physics_cfg.get("builder")
    factory = factories.get(builder)
    if factory is None:
        raise ValueError(
            f"Unknown physics.builder={builder!r}; expected one of "
            f"{sorted(factories)}."
        )
    cfg_dict = OmegaConf.to_container(physics_cfg, resolve=True) or {}
    accepted = set(inspect.signature(factory).parameters)
    unknown = set(cfg_dict) - accepted - _CONFIG_ONLY_PHYSICS_KEYS
    if unknown:
        raise ValueError(
            f"physics config keys not accepted by {builder}: "
            f"{sorted(unknown)}. Fix or delete them — a typo'd or "
            "removed key silently falling back to the default would "
            "invalidate the experiment that set it."
        )
    kwargs = {k: v for k, v in cfg_dict.items()
              if k in accepted and v is not None}
    # The grid, for the schemes whose defaults depend on the resolution; it
    # is an object, not a config key, so it never comes from the YAML.
    if coords is not None and "coords" in accepted:
        kwargs["coords"] = coords
    return factory(**kwargs)


#: Radiation band-config selection; the science lives in
#: :meth:`jcm.physics.radiation.band_config.RadiationBandConfig.for_terms`.
#: Aliased for backward compatibility (nn_emulator_scheme_test imports it).
_band_config_for_terms = RadiationBandConfig.for_terms


# The emulator GHG guard now lives with the scheme whose training it encodes
# (jax-gcm#738); runners keeps the historical name so existing callers/tests
# (``from jcm.runners import guard_emulator_ghg_forcing``) keep working.
from jcm.physics.radiation.nn_emulator_scheme import (  # noqa: E402
    guard_ghg_forcing as guard_emulator_ghg_forcing,
)
# The run-start forcing contract is checked right after forcing assembly, the
# first point physics and forcing meet on the CLI: both directions of forced
# mode (#301 — supplied fluxes need a consumer, a forced-mode physics needs its
# fluxes) and the coverage of every dated input over the CONFIGURED run window
# (#900, :func:`configured_run_window`), so a transient run past its archive
# fails before the run is compiled. The model call re-applies the same helper
# with its exact window.
from jcm.physics.surface.prescribed_flux import (  # noqa: E402
    validate_run_forcing as validate_run_forcing,
)


def maybe_add_sponge(physics, cfg: DictConfig):
    """Append ECHAM's upper sponge (``UpperSponge``) if ``run.sponge.levels > 0``.

    ``timescale_h`` / ``enspodi`` left ``null`` take ECHAM's values (the
    term's defaults: ``spdrag = 0.926e-4`` s⁻¹, ``enspodi = 1``).
    """
    sponge = cfg.run.get("sponge", None)
    if sponge is None or (sponge.get("levels", 0) or 0) <= 0:
        return physics
    from jcm.physics.dissipation import UpperSponge
    kwargs = {"n_sponge_levels": int(sponge.levels),
              "damp_temperature": bool(sponge.get("damp_temperature", True))}
    if sponge.get("timescale_h", None) is not None:
        kwargs["sponge_timescale_s"] = float(sponge.timescale_h) * 3600.0
    if sponge.get("enspodi", None) is not None:
        kwargs["enspodi"] = float(sponge.enspodi)
    return physics + UpperSponge(**kwargs)


def _nudging_inv_tau(nudging_cfg, vertical):
    """Adapt the ``nudging`` config to :func:`jcm.nudging.inv_tau_profile`.

    Returns ``(inv_tau, nlev)`` for :func:`maybe_add_nudging`.
    """
    from jcm.nudging import inv_tau_profile

    inv_tau = inv_tau_profile(
        vertical,
        tau_hours=float(nudging_cfg.get("tau_hours", 6.0)),
        min_pressure_hpa=float(nudging_cfg.get("min_pressure_hpa", 60.0)),
        pbl_levels=int(nudging_cfg.get("pbl_levels", 0)),
    )
    return inv_tau, inv_tau.size


def maybe_add_nudging(physics, cfg: DictConfig, coords):
    """Append a ``NudgingTerm`` when ``cfg.nudging.enabled`` (#610).

    Timescale config only — the ERA5 reference target is attached to
    forcing at run time (``_maybe_attach_nudging_target``), windowed to
    ``run.start_time + run.total_time``.
    """
    nudging_cfg = cfg.get("nudging", None)
    if nudging_cfg is None or not nudging_cfg.get("enabled", False):
        return physics
    import jax.numpy as jnp

    from omegaconf import OmegaConf

    from jcm.nudging import LatTop, NudgingConfig, with_nudging
    inv_tau, nlev = _nudging_inv_tau(nudging_cfg, coords.vertical)
    lat_top_cfg = nudging_cfg.get("lat_top", None)
    if lat_top_cfg is not None and OmegaConf.is_config(lat_top_cfg):
        lat_top_cfg = OmegaConf.to_container(lat_top_cfg, resolve=True)
    lat_top = (None if lat_top_cfg is None else LatTop.from_mapping(
        lat_top_cfg,
        min_pressure_hpa=float(nudging_cfg.get("min_pressure_hpa", 60.0))))
    config = NudgingConfig(
        inv_tau_wind=jnp.asarray(inv_tau),
        inv_tau_temperature=(jnp.asarray(inv_tau)
                             if nudging_cfg.get("nudge_temperature", False)
                             else jnp.zeros(nlev)),
    )
    return with_nudging(physics, config, lat_top=lat_top)


def _maybe_attach_nudging_target(forcing, cfg: DictConfig, model):
    """Attach the windowed ERA5 nudging target to forcing (#610).

    The window is ``[run.start_time, start + total_time]`` padded by a
    day each side. Requires internet (or a warm ``jcm.data.era5``
    cache — prefetch on a login node for compute-node runs).
    """
    nudging_cfg = cfg.get("nudging", None)
    if nudging_cfg is None or not nudging_cfg.get("enabled", False):
        return forcing
    if nudging_cfg.get("source", "era5") != "era5":
        raise ValueError(
            f"Unknown nudging.source={nudging_cfg.get('source')!r} — "
            "only 'era5' (WeatherBench2) is implemented.")
    import datetime as _dt

    from jcm.data import era5
    start = model.start_time.to_pydatetime().date()
    days = _configured_total_days(cfg, model.start_time)
    window = (str(start - _dt.timedelta(days=1)),
              str(start + _dt.timedelta(days=int(days) + 2)))
    # Built and held in host memory: a year of 6-hourly T63 L47 targets is
    # ~15 GB, and a chunked run moves only each chunk's window to the device
    # (jcm.nudging.window_target).
    try:
        on_host = jax.default_device(jax.local_devices(backend="cpu")[0])
    except RuntimeError:  # no CPU backend (JAX_PLATFORMS excludes it)
        on_host = contextlib.nullcontext()
    with on_host:
        target = era5.nudging_target(
            model.coords, *window, freq=str(nudging_cfg.get("freq", "6h")))
    target = jax.device_get(target)
    forcing = _ensure_parent_forcing(forcing, model.coords)
    provenance.record_fact(
        "nudging", f"era5 {window[0]}..{window[1]} "
                   f"tau={nudging_cfg.get('tau_hours', 6.0)}h")
    return forcing.copy(nudging_target=target)


# ---------------------------------------------------------------------------
# Terrain
# ---------------------------------------------------------------------------

#: Yearly ``{year}`` file-pattern expansion; the science lives in
#: :func:`jcm.forcing.expand_yearly_files`. Aliased for the many call sites
#: (and TestYearExpansionAndStartDate) that reference the private name.
_expand_years = expand_yearly_files


def _fmask_threshold(terrain_cfg) -> float:
    """``terrain.fmask_threshold``, or the terrain module's default when unset.

    Every terrain that reads a land-sea mask takes it, so the key means the
    same under ``auto``, ``from_file`` and ``from_file_enveloped``. ``null``
    (or a config composed without the key) is the default, not "no rounding":
    that is spelled 0.
    """
    value = terrain_cfg.get("fmask_threshold", None)
    return DEFAULT_FMASK_THRESHOLD if value is None else float(value)


def build_terrain(cfg: DictConfig, coords) -> TerrainData:
    terrain_cfg = cfg.terrain
    kind = terrain_cfg.kind
    if kind == "aquaplanet":
        return TerrainData.aquaplanet(coords)
    if kind == "auto":
        return TerrainData.from_coords(
            coords, terrain_file=_resolve_auto_terrain(coords),
            fmask_threshold=_fmask_threshold(terrain_cfg),
        )
    if kind == "from_file":
        return TerrainData.from_coords(
            coords,
            terrain_file=_resolve_data_path(terrain_cfg.file),
            interpolate=terrain_cfg.get("interpolate", True),
            fmask_threshold=_fmask_threshold(terrain_cfg),
        )
    if kind == "from_file_enveloped":
        return TerrainData.from_file(
            _resolve_data_path(terrain_cfg.file), coords=coords,
            orog_envelope_wavenumber=terrain_cfg.get(
                "orog_envelope_wavenumber", None),
            fmask_threshold=_fmask_threshold(terrain_cfg),
        )
    raise ValueError(f"Unknown terrain.kind={kind!r}")


def build_observers(cfg: DictConfig) -> tuple:
    """Build the virtual observers named under ``cfg.observers``.

    Station and track files resolve like every other input path (``hf://``
    included), and a malformed spec raises here, before any integration.
    See :func:`jcm.observers.observers_from_config` for the spec.
    """
    from omegaconf import OmegaConf

    from jcm.observers import observers_from_config

    spec = cfg.get("observers", None)
    if not spec:
        return ()
    return observers_from_config(
        OmegaConf.to_container(spec, resolve=True),
        resolve_path=_resolve_data_path)


# ---------------------------------------------------------------------------
# Diffusion
# ---------------------------------------------------------------------------

def build_diffusion(cfg: DictConfig) -> DiffusionFilter:
    """Build a ``DiffusionFilter`` honouring ``cfg.diffusion`` + the grid.

    Resolution selector: when ``cfg.diffusion.kind`` is ``"auto"`` (the
    default) and the grid is a hybrid grid with a level count ECHAM
    tabulates (L47 or L95), return the ECHAM ``lmidatm`` level-dependent
    profile for that ``(truncation, layers)`` — del² near the model top
    grading to del⁶/del⁸ below, with the ``setdyn.f90`` base timescale.
    That's the stability stack these grids were tuned for in ECHAM, and it
    is what the L95 middle-atmosphere grids exist to exploit. Any other
    grid — SPEEDY T31L8, Held-Suarez, a hybrid grid at an untabulated level
    count — gets the uniform default del²/del⁴ profile, with a warning in the
    hybrid case since that is unlikely to be what was intended (#579). A
    hybrid grid that names its own table (``grid.level_table``) is the
    exception: it gets the ECHAM profile mapped onto its levels by reference
    pressure, at any level count (:func:`jcm.diffusion.echam_lmidatm_orders`).

    Set ``cfg.diffusion.kind: default`` to force the uniform default profile
    (24h temp / 12h vor_q / 2h div), ``echam_lmidatm`` to force the ECHAM
    profile for the configured grid, or ``echam_t63_l47`` / ``echam_t85_l47``
    to pin a specific named profile regardless of grid.
    ``cfg.diffusion.scale`` still multiplies the chosen profile's timescales
    — keep the existing SPEEDY-tuned configs working unchanged.
    """
    diffusion = cfg.get("diffusion", None)
    kind = "auto" if diffusion is None else str(diffusion.get("kind", "auto"))
    scale = 1.0 if diffusion is None else float(diffusion.get("scale", 1.0))

    grid_cfg = cfg.get("grid", None)
    # A user level table (``grid.level_table``) fixes the layer count and gets
    # ECHAM's order profile mapped onto its levels by pressure.
    levels = _grid_level_table(grid_cfg) if grid_cfg is not None else None
    layers = (levels.layers if levels is not None
              else int(grid_cfg.get("layers", 0)) if grid_cfg is not None else 0)
    truncation = int(grid_cfg.get("spectral_truncation", 0)) if grid_cfg is not None else 0
    vertical = str(grid_cfg.get("vertical", "")) if grid_cfg is not None else ""

    if kind == "auto":
        base = DiffusionFilter.auto(truncation, layers, vertical, levels)
    elif kind == "default":
        base = DiffusionFilter.default()
    elif kind == "echam_lmidatm":
        base = DiffusionFilter.echam_lmidatm(truncation, layers, levels)
    elif kind == "echam_t63_l47":
        base = DiffusionFilter.echam_t63_l47()
    elif kind == "echam_t85_l47":
        base = DiffusionFilter.echam_t85_l47()
    else:
        raise ValueError(
            f"Unknown diffusion.kind={kind!r}; expected one of "
            "'auto', 'default', 'echam_lmidatm', 'echam_t63_l47', "
            "'echam_t85_l47'."
        )

    # null keeps the profile's own choice (False for the ECHAM lmidatm
    # profiles, True for the SPEEDY default).
    zonal = None if diffusion is None else diffusion.get("diffuse_zonal_mean", None)
    if zonal is not None:
        base = dataclasses.replace(base, diffuse_zonal_mean=bool(zonal))

    # null leaves it to the physics (SPEEDY asks for it; see
    # ``DinosaurDycore.resolve_frictional_heating``).
    heating = None if diffusion is None else diffusion.get("frictional_heating", None)
    if heating is not None:
        base = dataclasses.replace(base, frictional_heating=bool(heating))

    base.validate_layers(layers)
    return base.scaled(scale)


# ---------------------------------------------------------------------------
# Initial state — thin config adapters
#
# The state-builder science lives in ``jcm.initial_states.injectors``. The
# profile builders (JW, balanced-isothermal) take no config and are
# re-exported unchanged above; the file/era5 states need Hydra-config
# adaptation and get the thin adapters below. Each returns a state to hand
# to ``model.run(initial_state=...)``.
# ---------------------------------------------------------------------------


def _preflight_from_state_init(cfg: DictConfig) -> str:
    """CLI-door, once-per-process preflight for ``init.kind=from_state``.

    Called from :func:`run` BEFORE ``run_chunked`` decides whether this
    process will start fresh or resume from ``run.checkpoint_path`` — the
    donor named by ``init.file`` is this run's identity either way, so
    both branches must record the same fact (#937, #1112):

    * Resolves ``init.file`` and fails fast (naming the config key) if it
      does not exist, before the (minutes-scale at high resolution) model
      build — not :func:`_state_from_file`'s job, since a resumed process
      never reaches that function at all.
    * Records a forced content sha256 of it in provenance. A resumed
      process restores its OWN checkpoint and skips :func:`_state_from_file`
      entirely; hashing only there (as a first attempt at #937 did) left a
      resumed process's provenance holding just the unhashed
      ``(size, mtime)`` descriptor ``_resolve_data_path`` always records,
      while the pre-preemption chunks' held the sha256 one — chunks of the
      SAME warm-started run disagreeing on ``run_hash``. This is the ONE
      place the CLI door hashes ``init.file``; :func:`_state_from_file`
      must not hash it again (it would also pay the streamed-hash cost,
      multi-second for a GB-scale state, a second time for no reason on
      the branch that does reach it).

    Returns the resolved path, mostly so a caller/test can assert against
    it without re-resolving.
    """
    resolved = _resolve_data_path(cfg.init.file)
    if not str(resolved).startswith("hf://") and not Path(resolved).exists():
        raise FileNotFoundError(
            f"init.file={cfg.init.file!r} resolved to {resolved}, which "
            "does not exist."
        )
    provenance.record_input(cfg.init.file, resolved, force_hash=True)
    return resolved


def _state_from_file(model: Model, cfg: DictConfig):
    """Config adapter for the ``init.kind=from_state`` warm start.

    Resolves ``init.file`` to a local path, rejects the case where it
    collides with ``run.checkpoint_path`` (the first-chunk checkpoint would
    overwrite the donor init state), then delegates to
    :func:`jcm.initial_states.checkpoint_state` for the load and clock-reset
    semantics. Returns ``(state, physics_carry)`` for the caller to hand to
    ``model.run(initial_state=..., initial_physics_state=...)`` — the donor's
    physics carry is threaded through so the warm start keeps its radiation
    sub-cycle cache / prior-step TKE rather than resetting them.

    ``init.unstamped_scale`` (default unset) is the escape hatch for a
    donor written before the checkpoint schema stamp, which is otherwise
    refused because its unit convention is unrecorded — the position any
    state spun up with an earlier jcm is in. See
    ``docs/source/design/checkpoint_compatibility.md``.

    Does NOT hash ``init.file`` itself (#937, #1112): the CLI door's
    preflight (:func:`_preflight_from_state_init`, called from :func:`run`)
    always records a forced content sha256 of it, before deciding whether
    this process will call this function at all — a chunked run restarting
    from
    ``run.checkpoint_path`` restores its own checkpoint and skips this
    function entirely, so hashing only here would leave a resumed
    process's provenance without the donor's digest while the
    pre-preemption chunks' had it. Hashing again here on the branch that
    *does* reach this function would also pay the (multi-second, for a GB-
    scale state) streamed-hash cost twice for no reason. The Python door
    (:func:`jcm.configurations.load`) calls this function directly, with no
    equivalent preflight; per this module's docstring that door already
    does not attach provenance to any output (:func:`jcm.configurations.load`'s
    own comment), so the gap is inert there, not a silent loss.
    """
    from jcm.checkpoint import parse_unstamped_scale
    from jcm.initial_states import checkpoint_state

    path = _resolve_data_path(cfg.init.file)
    ckpt = cfg.run.get("checkpoint_path", None)
    if ckpt and Path(ckpt).resolve() == Path(path).resolve():
        raise ValueError(
            "init.file and run.checkpoint_path point at the same file: the "
            "first chunk checkpoint would overwrite the donor init state. "
            "Give the run its own checkpoint_path."
        )
    state, physics_carry, days = checkpoint_state(
        model, path,
        unstamped_scale=parse_unstamped_scale(
            cfg.init.get("unstamped_scale", None)),
    )
    logger.info(
        "init=from_state: loaded %s (donor state carried %.0f sim-days); "
        "clock reset to 0", path, days,
    )
    return state, physics_carry


def _state_from_era5(model: Model, cfg: DictConfig):
    """Config adapter for the ``init.kind=era5`` initial condition.

    Resolves the ERA5 slice date from ``init.date``, else ``run.start_time``,
    else the 2000-01-01 default — matching the calendar the run integrates on
    — records provenance, then returns the regridded ``PhysicsState`` from
    :func:`jcm.data.era5.initial_state` for the caller to run.
    """
    from jcm.data import era5

    date = (cfg.get("init", {}).get("date", None)
            or str(model.start_time.to_datetime64()))
    provenance.record_fact("initial_condition", f"era5:{date}")
    return era5.initial_state(model.coords, str(date))


# ---------------------------------------------------------------------------
# Top-level model construction
# ---------------------------------------------------------------------------

def build_tracer_filter(cfg: DictConfig):
    """Build the optional dycore-side gridpoint tracer filter.

    Controlled by ``cfg.diffusion.tracer_positivity``. The only filter currently
    is mass-conserving positivity, which a spectral core applies as it projects
    to the physics gridpoint state so the sharp-source tracer fields of
    prognostic/prescribed aerosol emissions stay non-negative at the
    dynamics→physics boundary (Gibbs ringing otherwise NaNs the microphysics;
    see issue #521).

    Resolution of the config value:

    * ``true`` / ``false`` — force the filter on/off.
    * ``"auto"`` (or unset) — enable it only when the physics advects prognostic
      aerosol tracers (``physics.aerosol_module == "jam"``). This defaults the
      fix on for exactly the runs that need it while leaving non-aerosol runs
      bit-identical (the filter differs from the plain ``verify_state`` clip only
      where a tracer rings negative).

    Returns ``None`` when disabled — a no-op on the dycore.
    """
    diffusion = cfg.get("diffusion", None)
    tp = None if diffusion is None else diffusion.get("tracer_positivity", "auto")
    if isinstance(tp, bool):
        enabled = tp
    else:  # "auto" / null → on iff prognostic aerosols are advected
        physics = cfg.get("physics", None)
        aerosol_module = None if physics is None else physics.get("aerosol_module", None)
        enabled = (aerosol_module == "jam")
    if not enabled:
        return None
    from jcm.filters import MassConservingPositivity
    return MassConservingPositivity()


def _want_omega(cfg: DictConfig, physics=None) -> bool:
    """Resolve the dycore omega provider from the config and physics.

    An explicit ``dycore.compute_omega`` always wins. Left unset, the
    provider defaults ON when either (a) the composed physics REQUIRES
    the ``omega`` dycore field (the ``OmegaDiagnostic`` term, or Tiedtke
    convection with ECHAM's ``lmfmid`` mid-level trigger on) — ``Model``
    would switch the provider on anyway, so this only keeps the resolved
    config honest about what the run computes — or (b) the
    physics config runs the AeroCom ``plev`` group (``enable_aerocom``
    with ``plev`` in ``aerocom_groups``), whose wap/w500/w700 would
    otherwise be silently zero-filled: exactly the kind of
    valid-looking-but-empty submission file nobody catches until review.
    The ``vertical_velocity`` group (``wa = -omega / (rho g)``) needs it
    likewise.
    """
    explicit = cfg.get("dycore", {}).get("compute_omega", None)
    if explicit is not None:
        return bool(explicit)
    if physics is not None and "omega" in tuple(
            getattr(physics, "required_dycore_fields", lambda: ())()):
        return True
    phys = cfg.get("physics", {})
    return bool(phys.get("enable_aerocom", False)) and any(
        g in (phys.get("aerocom_groups") or ()) for g in ("plev", "vertical_velocity"))


def _configured_total_seconds(cfg: DictConfig, start_time) -> int:
    """Resolve the mutually exclusive run duration/end time to exact seconds.

    Kept as an integer so chunked scheduling never accumulates float-day
    rounding: a 365-day-plus-one-hour run in 30-day chunks must end on the
    configured instant, not on ``5.041666666666686`` days that no longer
    parse as whole seconds. A duration that is not whole seconds is refused
    (:func:`jcm.date.parse_duration_seconds`; ``end_time`` itself only takes
    whole seconds).
    """
    from jcm.date import parse_duration_seconds, to_datetime

    total, end = _run_duration(cfg, start_time)
    if end is None:
        return parse_duration_seconds(total)
    delta = to_datetime(str(end), name="end_time") - to_datetime(start_time)
    seconds = int(delta.days) * 86400 + int(delta.seconds)
    if seconds <= 0:
        raise ValueError("The configured run must have a positive finite duration.")
    return seconds


def _run_duration(cfg: DictConfig, start_time) -> tuple:
    """``(total_time, end_time)`` to hand the model, exactly one not None.

    A calendar ``run.total_time`` (``"12 months"``, ``"1 year"``) is not a
    fixed length, so it is resolved here — against ``start_time`` — into the
    equivalent exact ``end_time``; everything downstream sees fixed seconds.
    """
    from jcm.date import resolve_calendar_end

    total = cfg.run.get("total_time")
    end = cfg.run.get("end_time")
    if (total is None) == (end is None):
        raise ValueError("Set exactly one of run.total_time and run.end_time; "
                         "set run.total_time=null when selecting an end_time.")
    calendar_end = resolve_calendar_end(total, start_time)
    if calendar_end is not None:
        return None, calendar_end
    return total, end


def configured_run_window(cfg: DictConfig, model):
    """Return the configured ``[start, start + total]`` window, seconds since 1970.

    What the CLI doors pass to :func:`validate_run_forcing` right after
    forcing assembly (#900): the whole configured run — ``run.start_time``
    through ``run.total_time`` / ``run.end_time`` — which contains every
    chunk and resumed segment, so a dated input that does not cover the run
    fails once, up front, instead of at the chunk that first leaves its
    archive.
    """
    from jcm.model import _run_window_seconds
    return _run_window_seconds(
        model.start_time, _configured_total_seconds(cfg, model.start_time))


def _configured_total_days(cfg: DictConfig, start_time) -> float:
    """Return the configured run length in days (for day-granular windows)."""
    return _configured_total_seconds(cfg, start_time) / 86400.0


def _resolve_start_time(cfg: DictConfig):
    """``run.start_time`` (ISO date string) as a ``jax_datetime.Datetime``.

    ``None``/unset keeps ``Model``'s default (2000-01-01). Transient
    (``BY_DATE``-aligned) forcing samples the file at the absolute model
    date, so a historical run must set this to place itself on the
    forcing's dated coverage (issue #610).
    """
    raw = cfg.get("run", {}).get("start_time", None)
    if raw in (None, "", "null"):
        return None
    from jcm.date import to_datetime
    return to_datetime(str(raw), name="start_time")


_LOG_LEVEL_NAMES = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def apply_log_level(cfg: DictConfig) -> None:
    """Set the ``jcm`` logger level from ``cfg.run.log_level``.

    The level goes on the ``jcm`` logger rather than the root one, so the
    CLI's verbosity knob covers jcm's own output without deciding a level for
    anything else in the host process. ``jcm`` the *library* sets no level at
    all — this function and Hydra's own ``job_logging`` are the only logging
    configuration jcm performs, and both belong to the process's entry point.
    :func:`run` calls it; the model builders never do, because they are
    reachable from the library doors (:func:`jcm.configurations.load`,
    :func:`jcm.configurations.from_config`), where resetting the host's
    ``jcm`` level would be the library configuring logging. A host that wants
    the config's level calls this itself, or passes
    ``from_config(..., apply_log_level=True)``.

    A numeric level is taken as-is, spelled as an int or a string: a config
    writer reasonably tries ``run.log_level=50``, and an interpolation such
    as ``${oc.env:JCM_LOG_LEVEL,WARNING}`` always arrives as a string.
    Anything else unrecognised raises rather than quietly falling back: a
    typo would otherwise run the whole job at a verbosity nobody chose.

    Read with ``.get`` like every other ``run`` key, so a hand-rolled ``run``
    group that omits it keeps working on the documented default rather than
    dying before the run starts.

    Applied unconditionally by :func:`run`, including on the
    ``run(cfg, model=...)`` path — the config describes the run, so it wins
    over a level a caller happened to set when building the model. A caller
    who wants their own verbosity sets it after :func:`run` returns, or puts
    it in the config.
    """
    requested = cfg.run.get("log_level", None)
    if requested is None:
        requested = "WARNING"
    if isinstance(requested, int) and not isinstance(requested, bool):
        level = requested
    else:
        level = getattr(logging, str(requested).upper(), None)
        if not isinstance(level, int):
            try:
                level = int(str(requested))
            except ValueError:
                raise ValueError(
                    f"run.log_level={requested!r} is not a logging level; "
                    f"expected one of {', '.join(_LOG_LEVEL_NAMES)} or an "
                    "int.") from None
    logging.getLogger("jcm").setLevel(level)


#: Pre-publication name of :func:`apply_log_level`, kept for downstream code
#: that already calls it.
_apply_log_level = apply_log_level


def resolve_effective_time_step_seconds(
    cfg: DictConfig,
    model_or_dycore=None,
) -> float:
    """Resolve the runner timestep in seconds from its owning source.

    A **built** model or dycore is authoritative: it has already baked its
    timestep into its integrator, so a config value that disagrees describes
    a run that is not happening. Diagnostics that quote a timestep must quote
    the one that actually advanced the state.

    Without a built object, ownership follows the config. ``run.time_step``
    is in minutes and any explicit value, including zero, is used as given.
    ``run.time_step: null`` delegates to the dycore group, which is
    meaningful only for a backend that owns its step in its own config
    (pySES, via ``dycore.dt_seconds``). The dinosaur backend derives
    ``dt_seconds`` *from* ``run.time_step``, so its group value is not an
    independent source and is deliberately not consulted.

    Args:
        cfg: Hydra configuration containing the ``run`` group.
        model_or_dycore: Built :class:`Model` or dynamical core. When given,
            it wins over the config.

    Returns:
        Effective timestep in seconds.

    Raises:
        ValueError: If nothing in scope owns a timestep.

    """
    if model_or_dycore is not None:
        dt_si = getattr(model_or_dycore, "dt_si", None)
        if dt_si is not None:
            return float(getattr(dt_si, "m", dt_si))

        dycore = getattr(model_or_dycore, "dycore", model_or_dycore)
        dt_seconds = getattr(dycore, "dt_seconds", None)
        if dt_seconds is None:
            dt_seconds = getattr(model_or_dycore, "dt_seconds", None)
        if dt_seconds is not None:
            return float(dt_seconds)
        raise ValueError(
            "a built model/dycore was supplied but exposes neither dt_si "
            "nor dt_seconds."
        )

    configured_minutes = cfg.get("run", {}).get("time_step", None)
    if configured_minutes is not None:
        return float(configured_minutes) * 60.0

    dycore_cfg = cfg.get("dycore", {})
    if dycore_cfg.get("name", "dinosaur") == "pyses":
        dycore_dt = dycore_cfg.get("dt_seconds", None)
        if dycore_dt is not None:
            return float(dycore_dt)

    raise ValueError(
        "run.time_step is null and nothing else in scope owns a timestep: "
        "pass the built model/dycore, or select a backend whose config "
        "declares one (pySES's dycore.dt_seconds)."
    )


def _departure_iterations(value) -> int:
    """Validate ``dycore.sl_departure_iterations`` (a positive integer).

    A fractional, boolean or non-positive count would otherwise surface as an
    opaque failure inside dinosaur's trajectory solve; ``null`` means "the
    default" (one iteration).
    """
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(
            f"dycore.sl_departure_iterations must be a positive integer, "
            f"got {value!r}.")
    return int(value)


def build_model(cfg: DictConfig) -> Model:
    """Build a fully-configured ``Model`` from a Hydra config.

    The ``dycore`` config group selects the backend: ``dinosaur`` (default,
    grid/diffusion/time_step from their own groups) or ``pyses`` (CAM-SE;
    resolution and timestep come from the dycore group itself — see
    ``config/dycore/pyses_ne30l47.yaml``).
    """
    from jcm.dycore.dinosaur.dycore import (
        DEFAULT_NODAL_HUMIDITY, DEFAULT_OFF_CENTERING, DinosaurDycore,
    )

    dycore_name = cfg.get("dycore", {}).get("name", "dinosaur")
    if dycore_name == "pyses":
        init_kind = cfg.get("init", {}).get("kind", "isothermal")
        if init_kind not in ("isothermal", "from_state"):
            raise ValueError(
                f"init={init_kind!r} is dinosaur-specific; the pySES backend "
                "initializes from its resting USSA-1976 state (init="
                "isothermal) or a saved pySES state (init=from_state)."
            )
        if cfg.get("nudging", {}).get("enabled", False):
            raise ValueError(
                "nudging is dinosaur-only for now: the relaxation "
                "broadcasts over a 2-D lon/lat horizontal layout, not "
                "pySES physics columns."
            )
        # The run-group sponge (ECHAM's uspnge) separates the zonal mean on a
        # lon-lat grid, which pySES's columns are not; its lid sponge lives in
        # the dycore group. Refuse rather than drop a requested sponge.
        if (cfg.get("run", {}).get("sponge", {}).get("levels", 0) or 0) > 0:
            raise ValueError(
                "run.sponge is the dinosaur upper sponge and does not run on "
                "the pySES backend; set run.sponge.levels=0 and configure "
                "dycore.lid_sponge instead."
            )
        return _build_pyses_model(cfg)
    if dycore_name != "dinosaur":
        raise ValueError(
            f"Unknown dycore config name {dycore_name!r} — expected "
            "'dinosaur' or 'pyses'."
        )

    # First, so a malformed observer spec fails before the expensive build.
    observers = build_observers(cfg)
    coords = build_coords(cfg)
    physics = build_physics(cfg, coords)
    physics = maybe_add_sponge(physics, cfg)
    physics = maybe_add_nudging(physics, cfg, coords)
    terrain = build_terrain(cfg, coords)
    diffusion = build_diffusion(cfg)
    tracer_filter = build_tracer_filter(cfg)

    # Build the dycore explicitly so the diffusion config flows in via the
    # dycore constructor (Model itself no longer takes a diffusion kwarg —
    # that's a dinosaur-backend concern). The tracer filter is the same kind of
    # dycore-side knob.
    time_step_seconds = resolve_effective_time_step_seconds(cfg)
    time_step = time_step_seconds / 60.0
    tracer_specs = {spec.name: spec for spec in physics.required_tracers()}
    dycore_cfg = cfg.get("dycore", {})
    sl_options = {
        "off_centering": float(
            cfg.get("sl_off_centering", DEFAULT_OFF_CENTERING)),
        # null -> the dycore default (cubic; linear below four levels).
        "vertical_interpolation_order": dycore_cfg.get(
            "sl_vertical_interpolation", None),
        # null -> the dycore default (log_pressure on hybrid grids, sigma on
        # sigma grids).
        "vertical_coordinate": dycore_cfg.get("sl_vertical_coordinate", None),
        "departure_iterations": _departure_iterations(
            dycore_cfg.get("sl_departure_iterations", 1)),
        "humidity_mass_fixer": bool(dycore_cfg.get("humidity_mass_fixer", True)),
        "local_mass_fixer": bool(dycore_cfg.get("local_mass_fixer", True)),
        "nodal_humidity": bool(dycore_cfg.get(
            "nodal_humidity", DEFAULT_NODAL_HUMIDITY)),
    }
    dycore = DinosaurDycore(
        coords=coords,
        terrain=terrain,
        dt_seconds=time_step_seconds,
        tracer_specs=tracer_specs,
        diffusion=diffusion,
        tracer_filter=tracer_filter,
        compute_omega=_want_omega(cfg, physics),
        # null -> Model resolves it from physics.preferred_advection().
        advection=dycore_cfg.get("advection", None),
        sl_options=sl_options,
    )
    return Model(
        dycore,
        physics=physics,
        time_step=time_step,
        start_time=_resolve_start_time(cfg),
        observers=observers,
        run_backend=cfg.run.get("backend", "auto"),
    )


def _build_pyses_model(cfg: DictConfig) -> Model:
    """Build a Model on the pySES CAM-SE backend from ``cfg.dycore``.

    Composition mirrors the production ne30 campaign driver this replaces:
    the backend owns resolution and timestep (the Model adopts
    ``dycore.dt_seconds``). ``run.time_step`` may be null or repeat that value;
    a conflicting explicit value raises instead of letting runner diagnostics
    use a different step from the dynamics. The physics runs float32 on the
    float64 core, and a finite-lid sponge term
    (USSA temperature relaxation + implicit Rayleigh wind friction, see the
    dycore config's ``lid_sponge``) is appended to the physics: the ~1 Pa
    lid sits outside the shipped radiation schemes' validity and both
    refrigerates and accelerates unbounded without it.
    """
    if (cfg.get("grid", None) or {}).get("level_table", None) is not None:
        raise ValueError(
            "grid.level_table is not supported on the pySES backend: its "
            "vertical grid is the dycore's own (dycore.nlev, the built-in "
            "ECHAM table) and its forcing maps level-resolved inputs onto "
            "that table.")
    import jax.numpy as jnp

    from jcm.dycore.pyses import PysesCamSEDycore

    dc = cfg.dycore
    # First, so a malformed observer spec fails before the expensive build.
    observers = build_observers(cfg)
    # The dycore is built from the tracers the physics declares, and the
    # physics takes its resolution-dependent defaults from the dycore's grid
    # (:mod:`jcm.physics.resolution_defaults`), which only exists once the
    # dycore does. The first build therefore only reads the tracer
    # declarations, which do not depend on the grid; the physics the model
    # runs is built again below with the dycore's grid, as on the dinosaur
    # door, so the grid check at ``cache_coords`` agrees with the defaults.
    tracer_specs = {spec.name: spec
                    for spec in build_physics(cfg).required_tracers()}

    dycore = PysesCamSEDycore(
        nx=int(dc.nx), npt=int(dc.npt), nlev=int(dc.nlev),
        dt_seconds=float(dc.dt_seconds),
        nu_top=float(dc.nu_top), n_sponge=int(dc.n_sponge),
        coupling=str(dc.coupling), hypervis=str(dc.hypervis),
        nu_div_factor=float(dc.get("nu_div_factor", 2.5)),
        tracer_substeps=int(dc.get("tracer_substeps", -1)),
        dyn_substeps_per_tracer=int(dc.get("dyn_substeps_per_tracer", -1)),
        compute_frontogenesis=bool(dc.get("compute_frontogenesis", False)),
        # ``Model`` turns this on automatically when the composed physics
        # requires the ``omega`` field (ECHAM's ``cubasmc`` mid-level
        # convection trigger, on by default — #698), so this explicit knob
        # only matters for an override; see ``pyses_ne30l47.yaml``.
        compute_omega=bool(dc.get("compute_omega", False)),
        terrain_file=_resolve_data_path(dc.get("terrain_file", None))
        or _pyses_default_bc("terrain.nc"),
        tracer_specs=tracer_specs,
        physics_dtype=jnp.float32,
    )
    physics = build_physics(cfg, dycore.coords)

    sponge = dc.get("lid_sponge", None)
    if sponge is not None and int(sponge.get("levels", 0)) > 0:
        physics = physics + _pyses_lid_sponge_term(dycore, sponge)

    # The dycore owns the step, so the Model adopts ``dycore.dt_seconds`` and
    # ``run.time_step`` is ignored — which is what
    # ``config/dycore/pyses_ne30l47.yaml`` has always documented. Forwarding
    # the runner value into ``Model`` instead would make every pySES run that
    # does not also select ``run=pyses_year`` fail its consistency check on
    # ``run/default.yaml``'s 12 minutes, vetoing the dycore group with a value
    # the user never chose. Warn on a disagreement rather than refusing to
    # build; ``resolve_effective_time_step_seconds`` reads the built model, so
    # no diagnostic can quote the losing number.
    configured_time_step = cfg.get("run", {}).get("time_step", None)
    if (configured_time_step is not None
            and abs(float(configured_time_step) * 60.0
                    - float(dycore.dt_seconds)) > 1e-6):
        logger.warning(
            "pySES owns the timestep: adopting dycore.dt_seconds=%.1f s "
            "(%.4g min) and ignoring run.time_step=%s min. Select "
            "run=pyses_year, whose time_step is null, to make the delegation "
            "explicit.",
            float(dycore.dt_seconds), float(dycore.dt_seconds) / 60.0,
            configured_time_step,
        )
    return Model(dycore=dycore, physics=physics,
                 start_time=_resolve_start_time(cfg), observers=observers,
                 run_backend=cfg.run.get("backend", "auto"))


def _pyses_default_bc(filename: str) -> str:
    """Resolve the packaged T63 boundary file (temporary downscale)."""
    import jcm

    path = str(Path(jcm.__file__).resolve().parent / "data" / "bc" / "t63"
               / filename)
    # A fallback actually opened is provenance like any explicit file.
    provenance.record_input(path)
    return path


def _pyses_lid_sponge_term(dycore, sponge_cfg):
    """Config adapter for the pySES finite-lid sponge term.

    Reads the sponge config keys and builds the term via
    :meth:`jcm.physics.dissipation.upper_temperature_relaxation.UpperTemperatureRelaxation.from_ussa`,
    which evaluates the USSA-1976 reference temperature on the dycore's own
    hybrid grid.
    """
    from jcm.physics.dissipation.upper_temperature_relaxation import (
        UpperTemperatureRelaxation,
    )

    uv_hours = float(sponge_cfg.get("uv_hours", 0.0) or 0.0)
    return UpperTemperatureRelaxation.from_ussa(
        dycore.coords.vertical.a_boundaries,
        dycore.coords.vertical.b_boundaries,
        n_levels=int(sponge_cfg.get("levels", 8)),
        timescale_s=float(sponge_cfg.get("t_hours", 6.0)) * 3600.0,
        wind_timescale_s=(uv_hours * 3600.0 if uv_hours > 0 else None),
    )


# ---------------------------------------------------------------------------
# Forcing
# ---------------------------------------------------------------------------

# The forcing-assembly science — ``auto`` resolution, path/provenance
# resolution, the attach chain, the merge-compatibility guard — lives in
# :mod:`jcm.forcing_assembly` next to the readers it drives; the runner keeps
# only the cfg dispatch (``build_forcing``) plus the pySES column-sampling
# branch. These names are re-exported so ``runners.<name>`` call sites (incl.
# the terrain/init/pySES paths below) keep resolving; tests that STUB them
# patch :mod:`jcm.forcing_assembly` so the stub reaches both doors.
from jcm import forcing_assembly  # noqa: E402
from jcm.forcing_assembly import (  # noqa: E402
    DUST_COMPANION_KEYS as _DUST_COMPANION_KEYS,
    _assert_uniform_time_axis as _assert_uniform_time_axis,
    _attach_dms as _attach_dms,
    _attach_dust as _attach_dust,
    _attach_emissions as _attach_emissions,
    _attach_macv2_weights as _attach_macv2_weights,
    _attach_oxidants as _attach_oxidants,
    _attach_ozone as _attach_ozone,
    _emission_auto_resolves_to_none as _emission_auto_resolves_to_none,
    _ensure_parent_forcing as _ensure_parent_forcing,
    _forcing_products as _forcing_products,
    _grid_token as _grid_token,
    _merge_disjoint_emissions as _merge_disjoint_emissions,
    _model_latlon_deg as _model_latlon_deg,
    _monthly_anchors as _monthly_anchors,
    _open_forcing_dataset as _open_forcing_dataset,
    _persist as _persist,
    _product_available_years as _product_available_years,
    _product_time_axis as _product_time_axis,
    _reject_year_pattern as _reject_year_pattern,
    _resolve_auto_ozone as _resolve_auto_ozone,
    _resolve_auto_terrain as _resolve_auto_terrain,
    _resolve_data_path as _resolve_data_path,
    _resolve_emission_inputs as _resolve_emission_inputs,
    _resolve_one_emission_input as _resolve_one_emission_input,
    _resolve_oxidant_paths as _resolve_oxidant_paths,
    _resolve_pyses_emission_paths as _resolve_pyses_emission_paths,
    _vertical_kind as _vertical_kind,
    assemble_spectral_forcing as assemble_spectral_forcing,
)


def build_forcing(cfg: DictConfig, coords, dycore=None):
    """Build a ``ForcingData`` from ``cfg.forcing`` (the CLI door).

    Adapter-side dispatch only: a pySES ``dycore`` routes to the runner-held
    column branch (:func:`_build_pyses_forcing`) after the same ``auto``
    emission resolution the engine applies; every other dycore delegates to the
    forcing-side engine :func:`jcm.forcing_assembly.build_forcing` — the one the
    Python door ``ForcingData.from_bundles`` drives too, so the two doors
    provably agree (#751). The engine never depends on this adapter.
    """
    if dycore is not None and hasattr(dycore, "colmap"):
        _forcing_cfg = cfg.get("forcing", None)
        if _forcing_cfg is not None:
            _forcing_cfg = _resolve_emission_inputs(
                _forcing_cfg, cfg, coords, is_pyses=True)
        return _build_pyses_forcing(_forcing_cfg, dycore, coords)
    return forcing_assembly.build_forcing(cfg, coords)


def _pyses_align_modes(forcing_cfg, surface_spec, ozone_spec):
    """Return the pySES readers' alignment specs, declared from pre-fetch specs.

    Each ``auto`` becomes the explicit mode of the manifest product its
    ORIGINAL spec names (:func:`jcm.forcing.declare_manifest_align`), before
    ``_resolve_data_path`` substitutes a fetched local path that need not name
    it any more (#884). Anything else (explicit modes; ``auto`` on a user file)
    passes through to the readers, which apply the same rule.
    """
    from jcm.forcing import declare_manifest_align
    from jcm.forcing_assembly import _oxidant_spec
    emissions_raw = forcing_cfg.get("emissions_file", None)
    emissions_spec = None
    if emissions_raw not in (None, "", "null"):
        emissions_spec = [
            e for p in _forcing_products(
                emissions_raw, forcing_cfg.get("years", None),
                _product_available_years(forcing_cfg,
                                         "emissions_available_years"),
                persist=_persist(forcing_cfg, "emissions_file"),
                key="emissions_file")
            for e in (p if isinstance(p, (list, tuple)) else [p])]
    return {
        "align_mode": declare_manifest_align(
            forcing_cfg.get("align", "auto"), surface_spec),
        "emissions_align": declare_manifest_align(
            forcing_cfg.get("emissions_align", "auto"), emissions_spec),
        "oxidants_align": declare_manifest_align(
            forcing_cfg.get("oxidants_align", "auto"),
            _oxidant_spec(forcing_cfg)),
        "ozone_align": declare_manifest_align(
            forcing_cfg.get("ozone_align", "auto"), ozone_spec),
    }


def _build_pyses_forcing(_forcing_cfg, dycore, coords):
    """Build pySES-backend forcing: bilinear column sampling of the inputs.

    Kept in the runner (not unified with the spectral assembly, #751): the pySES
    core interpolates every gridded field (ozone / emissions / dms / dust /
    oxidants) onto its physics columns at build time via ``attach_jam_forcing``
    (files may live on any regular lon/lat grid — no exact-grid requirement), so
    it delegates to ``jcm.dycore.pyses.forcing.build_forcing`` rather than the
    dinosaur attach helpers. It DOES share the resolution helpers
    (``_resolve_pyses_emission_paths`` / ``_resolve_oxidant_paths`` / year
    expansion) so the two paths cannot drift.
    """
    from jcm.dycore.pyses.forcing import build_forcing as pyses_build_forcing

    # Forced-mode surface fluxes (jax-gcm#301) are wired only through the
    # spectral assembly (``forcing_assembly._attach_prescribed_surface_fluxes``);
    # the pySES column-forcing builder has no path for them. Rather than accept
    # the block and silently drop it — which would then trip the run-start
    # ``validate_forcing`` with all four fields still ``None`` and a confusing
    # message — refuse it here with the real reason: forced surface fluxes are
    # a dinosaur(spectral)-backend capability for v3.0.
    if (_forcing_cfg is not None
            and _forcing_cfg.get("land_skin_temperature_file", None) is not None):
        raise ValueError(
            "forcing.land_skin_temperature_file requires a matching spectral "
            "lat/lon grid; pySES column archives are not supported by this reader.")
    if (_forcing_cfg is not None
            and _forcing_cfg.get("land_climatology_file", None)
            not in (None, "", "null")):
        raise ValueError(
            "forcing.land_climatology_file is wired through the spectral "
            "(dinosaur) forcing path only; the pySES column-forcing builder "
            "would ignore it. Drop it for a pySES run.")
    if _forcing_cfg is not None and _forcing_cfg.get(
            "prescribed_surface_flux", None) not in (None, "", "null"):
        raise ValueError(
            "forcing.prescribed_surface_flux is not supported on the pySES "
            "backend: forced surface fluxes (jax-gcm#301) are wired through "
            "the spectral (dinosaur) forcing path only for v3.0. Run the "
            "forced-flux presets (physics=speedy-forced-flux / "
            "echam-forced-flux) on a dinosaur dycore, or drop the "
            "prescribed_surface_flux block for a pySES run."
        )

    # Same reasoning, same remedy, for a coupled ocean current (jax-gcm#915):
    # ``_attach_ocean_current`` only runs inside the spectral forcing
    # assembly, so the pySES column-forcing builder would silently drop the
    # block and leave ``ForcingData.ocean_u/v`` at ``None`` (a zero current)
    # rather than the declared one.
    if _forcing_cfg is not None and _forcing_cfg.get(
            "ocean_current", None) not in (None, "", "null"):
        raise ValueError(
            "forcing.ocean_current is not supported on the pySES backend: "
            "the coupled ocean current (jax-gcm#915) is wired through the "
            "spectral (dinosaur) forcing path only for v3.0. Run on a "
            "dinosaur dycore, or drop the ocean_current block for a pySES "
            "run."
        )

    ozone_file = _forcing_cfg.get("ozone_file", None)
    if ozone_file == "auto":
        from importlib import resources

        cand = (Path(str(resources.files("jcm")))
                / "data" / "bc" / "t63" / "ozone.nc")
        if not cand.exists():
            # Same rule as the spectral path (#774): a silently substituted
            # ozone climatology corrupts the run, so ``auto`` that resolves to
            # nothing raises. The packaged file ships in the wheel, so this
            # only fires on a damaged install.
            raise FileNotFoundError(
                "forcing.ozone_file=auto: the packaged jcm/data/bc/t63/"
                "ozone.nc the pySES path interpolates from is missing, so no "
                "ozone climatology can be resolved. Reinstall jcm, point "
                "forcing.ozone_file at a 12-month climatology, or set "
                "forcing.ozone_file=analytic to accept the analytic profile "
                "(~7.6x the tropospheric ozone column; clear-sky OLR ~12 "
                "W/m2 low)."
            )
        ozone_file = str(cand)
    elif ozone_file in ("", "null", "none", "analytic"):
        # ``analytic`` is the explicit opt-in to the analytic profile (#774);
        # it must never reach _resolve_data_path as a filename.
        ozone_file = None
    if isinstance(ozone_file, str) and "{year}" in ozone_file:
        # Transient ozone is genuinely unsupported on the pySES path (unlike
        # oxidants/emissions below): the column ozone leaf is a 12-month
        # WRAP_YEAR climatology and ``attach_jam_forcing`` rejects any
        # non-12-month file. Raise the clear limitation here rather than let
        # the literal-brace path reach ``xr.open_dataset`` as a file-not-
        # found. Run the spectral dinosaur backend for transient ozone.
        raise ValueError(
            f"forcing.ozone_file={ozone_file!r} has a {{year}} pattern, but "
            "transient ozone is not supported on the pySES backend (the "
            "column ozone climatology is a 12-month WRAP_YEAR field). "
            "Provide a single 12-month climatology file, or use the "
            "spectral dinosaur backend for transient ozone."
        )
    ozone_spec = ozone_file  # pre-fetch spec: names a manifest product
    provenance.record_fact(
        "ozone_source",
        f"prescribed:{ozone_file}" if ozone_file
        else "analytic (no ozone file)")

    raw_file = _forcing_cfg.get("file", None)
    if isinstance(raw_file, str) and "{year}" in raw_file:
        # Transient surface forcing is genuinely unsupported on pySES (as
        # for ozone above): the column forcing reader opens a SINGLE
        # 12-month climatology (``jcm.dycore.pyses.forcing.build_forcing``
        # → one ``xr.open_dataset``), not a multi-year concatenation. Raise
        # the clear limitation here rather than let the literal-brace path
        # reach ``_resolve_data_path`` and surface as a confusing hf:// 404
        # / file-not-found. Use forcing=amip/era5 on the spectral dinosaur
        # backend for transient surface forcing.
        raise ValueError(
            f"forcing.file={raw_file!r} has a {{year}} pattern, but "
            "transient surface forcing is not supported on the pySES "
            "backend (the column forcing reader opens a single 12-month "
            "climatology). Provide a single climatology file, or use the "
            "spectral dinosaur backend (forcing=amip/era5) for transient "
            "surface forcing."
        )
    file = (_resolve_data_path(raw_file)
            or _pyses_default_bc("forcing.nc"))
    # Year expansion must happen on the pySES path too, so the documented
    # transient forms (``oxidants_file``/``emissions_file=.../{year}.nc``
    # with ``forcing.years``) resolve to real yearly files rather than a
    # literal-brace path (or an unfetched ``hf://`` URL) reaching
    # ``xr.open_dataset``. Oxidants and emissions each go through a shared
    # resolver that expands ``{year}`` patterns, resolves ``hf://`` and
    # runs the uniform-time-axis check, so neither can drift from the
    # spectral path. Both open their file set as ONE combined dataset in
    # ``attach_jam_forcing`` (pySES has no per-product alignment machinery),
    # so a genuine multi-product emissions *list* is flattened for that
    # single open with every ``{year}`` element expanded — and a list that
    # mixes a climatology with a transient product is rejected there rather
    # than mis-aligned (the spectral per-product path is the only one that
    # can carry both in one list). ``dms_file`` / ``dust_file`` take no year
    # expansion because they are climatology-only on BOTH backends (their
    # readers are WRAP_YEAR; ``_attach_dms`` / ``_attach_dust`` likewise
    # never expand); a ``{year}`` there is rejected loudly by
    # ``_reject_year_pattern`` on both paths rather than reaching
    # ``open_dataset`` as a literal-brace file-not-found.
    forcing = pyses_build_forcing(
        str(file), dycore,
        emissions_file=_resolve_pyses_emission_paths(_forcing_cfg),
        dms_file=_resolve_data_path(_reject_year_pattern(
            _forcing_cfg.get("dms_file", None), "dms_file")),
        dust_file=_resolve_data_path(_reject_year_pattern(
            _forcing_cfg.get("dust_file", None), "dust_file")),
        volcanic_file=_resolve_data_path(_reject_year_pattern(
            _forcing_cfg.get("volcanic_file", None), "volcanic_file")),
        volcanic_eruption_year=_forcing_cfg.get("volcanic_eruption_year", None),
        **{key: _resolve_data_path(_reject_year_pattern(
            _forcing_cfg.get(key, None), key))
           for key in ("dust_preferential_file", "dust_soil_types_file",
                       "dust_regions_file", "dust_roughness_file")},
        oxidants_file=_resolve_oxidant_paths(_forcing_cfg),
        ozone_file=_resolve_data_path(ozone_file),
        # Time alignment follows the one #884 rule (jcm.forcing.resolve_align):
        # ``auto`` resolves only data-mirror/packaged products, decided on the
        # ORIGINAL (pre-fetch) specs so a fetched path cannot change it.
        **_pyses_align_modes(_forcing_cfg, raw_file or file, ozone_spec),
        # The declared out-of-range policies of the dated JAM inputs (#900);
        # surface and ozone are climatology-only on this path.
        emissions_persist=_persist(_forcing_cfg, "emissions_file"),
        oxidants_persist=_persist(_forcing_cfg, "oxidants_file"),
        # #902: the surface/ozone/oxidant climatology reconstruction, shared
        # with the spectral path so the switch means the same thing on both
        # backends.
        monthly_anchors=_monthly_anchors(_forcing_cfg),
    )
    # MACv2-SP plume weights are the one dycore-agnostic attachment the
    # spectral tail below also performs that ``pyses_build_forcing`` does
    # NOT: ``aerosol_year_weight``/``aerosol_ann_cycle`` are plume-indexed
    # scalar time series with NO horizontal field, so they need none of the
    # column bilinear sampling ``attach_jam_forcing`` does for the gridded
    # inputs (ozone/emissions/dms/dust/oxidants, which it therefore
    # reimplements). Reuse the SAME ``_attach_macv2_weights`` helper here so
    # ``forcing=macv2_sp`` on pySES actually loads its mandatory
    # ``macv2_file`` instead of silently dropping it — the very silent-ignore
    # trap warning 4 recommends this config to escape. (The exact-grid
    # ``validate_emissions_grid``/``validate_oxidant_levels`` checks stay
    # dinosaur-only: pySES interpolates every field onto columns, so it has
    # no exact-grid requirement and asserts dim order in ``attach_jam_forcing``
    # instead. Nudging is likewise dinosaur-only — attached later in ``run``,
    # not here, and gated off on pySES.)
    return _attach_macv2_weights(forcing, _forcing_cfg, coords)


# ---------------------------------------------------------------------------
# Run + save
# ---------------------------------------------------------------------------

def maybe_enable_compilation_cache() -> None:
    """Enable JAX's persistent compilation cache (#592) — on by default.

    Safe to share across code edits: entries are keyed on the compiled HLO
    plus backend/jaxlib, so a source change that alters the computation
    *misses* rather than wrongly hits — the failure mode is recompilation,
    never staleness. Benchmarks discard the compile chunk deliberately, so
    caching only shortens their spin-up.

    ``JCM_CACHE_DIR`` relocates the cache; set it to ``off`` (or ``0`` /
    ``none``) to disable. Default: ``$SCRATCH/jcm-jax-cache`` when
    ``SCRATCH`` is set (fast scratch on HPC), else ``~/.cache/jcm/jax``.
    """
    val = os.environ.get("JCM_CACHE_DIR", "")
    if val.lower() in ("0", "off", "none", "false"):
        return
    if val:
        cache_dir = val
    elif os.environ.get("SCRATCH"):
        cache_dir = os.path.join(os.environ["SCRATCH"], "jcm-jax-cache")
    else:
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "jcm",
                                 "jax")
    jax.config.update("jax_compilation_cache_dir", cache_dir)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
    logger.info("JAX persistent compilation cache: %s", cache_dir)


def apply_constants_overrides(cfg: DictConfig) -> None:
    """Apply any ``cfg.constants`` physical-constant overrides to the global singleton.

    Shared by the CLI door (:func:`run`) and the Python door
    (:func:`jcm.configurations.load`) so both build the model against the SAME
    constants — the dynamical core reads the live :mod:`jcm.constants` singleton
    at construction, so this MUST run before ``build_model``. Only base fields
    may be set; derived constants (rd, cvd, rgrav, vtmpc*) recompute. Note
    ``set_constants`` is process-global — the override persists for the whole
    interpreter, not just this build.
    """
    constants_overrides = cfg.get("constants", None)
    if constants_overrides:
        import jcm.constants as _jcm_constants
        _jcm_constants.set_constants(
            **{k: float(v) for k, v in dict(constants_overrides).items()}
        )


def run(cfg: DictConfig, model: Model | None = None):
    """Dispatch to the appropriate runtime mode.

    ``cfg.run.mode`` selects between:

    * ``full`` — the standard dynamical-core integration (``Model.run`` /
      ``Model.resume``). Honours ``cfg.init.kind`` and ``cfg.run.chunk_days``.
    * ``prescribed`` — load a full-grid state time series from
      ``cfg.run.state_file`` and run :class:`PrescribedStateModel`. No
      dynamical core; just diagnostic physics tendencies per snapshot.
    * ``scm`` — load a state time series, slice the column nearest to
      ``cfg.run.column.{lat_deg,lon_deg}``, and run :class:`SingleColumnModel`
      for tracer evolution at that column.
    * ``sensitivity`` — the sensitivity check (:mod:`jcm.sensitivity_check`):
      a multi-step tangent against an ensemble finite difference, configured
      by the ``sensitivity`` config group.
    """
    # Apply the verbosity knob before anything can log. ``run()`` is the only
    # place jcm sets a level, deliberately: it is the CLI's own entry point,
    # whereas ``build_model`` is reachable from the documented Python door
    # ``jcm.configurations.load``, where resetting the caller's ``jcm`` level
    # would be the library configuring logging all over again.
    apply_log_level(cfg)

    # Best-effort raise of the CPU device count, looked up from
    # ``grid.host_device_count`` with a top-level ``host_device_count``
    # fallback; no-op on a single device or on GPU. Note that importing the
    # model stack already initialises the JAX backend, so under the CLI this
    # can no longer change the count — it then only validates that the running
    # device count matches and warns (pointing at the ``XLA_FLAGS`` env var,
    # which is the reliable lever before the process starts). The ``spmd_mesh``
    # product must equal the device count either way.
    configure_host_device_count(
        cfg.get("host_device_count", None)
        or cfg.get("grid", {}).get("host_device_count", None)
    )
    maybe_enable_compilation_cache()

    # Apply any physical-constant overrides BEFORE the model is built, so the
    # dynamical core (which reads the live jcm.constants singleton at
    # construction) and the attribute-access physics both pick them up. Only base
    # fields may be set; derived constants (rd, cvd, rgrav, vtmpc*) follow.
    # Reset the provenance registries before the model build so every
    # input file the build resolves lands in them (#591); the code/env
    # probe and the summary log happen after the build, once the
    # config-selected libraries are actually imported.
    provenance.start_run(cfg)

    if cfg.init.kind == "from_state":
        _preflight_from_state_init(cfg)

    apply_constants_overrides(cfg)

    mode = cfg.run.get("mode", "full")
    if mode == "full":
        return _run_full(cfg, model)
    if mode == "prescribed":
        return _run_prescribed(cfg, model)
    if mode == "scm":
        return _run_scm(cfg, model)
    if mode == "sensitivity":
        return _run_sensitivity(cfg, model)
    raise ValueError(
        f"Unknown run.mode={mode!r}; expected 'full', 'prescribed', 'scm' or "
        "'sensitivity'."
    )


def _has_jam(physics) -> bool:
    """Report whether the physics package carries the JAM aerosol chain.

    Every JAM term names itself ``jam_*`` (emissions, deposition, chemistry,
    microphysics, optics, cloud-borne exchange); the two activation/reset
    helpers do not, but they never appear without the rest of the chain. So a
    single ``jam_``-prefixed term is a reliable, config-style detector that does
    not need to reach into ``cfg.physics`` (which only exists for the
    factory-built presets, not term-list ones).
    """
    return any(getattr(t, "name", "").startswith("jam_") for t in physics.terms)


def _has_volcanic(physics) -> bool:
    """Report whether the physics package emits volcanic SO₂ (``jam_volcanic``)."""
    return any(getattr(t, "name", "") == "jam_volcanic_emissions"
               for t in physics.terms)


def _has_macv2sp(physics) -> bool:
    """Report whether the MACv2-SP simple-plumes aerosol term is present."""
    return any(getattr(t, "name", "") == "macv2_sp_aerosol"
               for t in physics.terms)


def _resolved_emission_value(literal, key, coords, jam, is_pyses):
    """Resolution OUTCOME of one emission ``key``, for warnings (no fetch).

    Returns None when the key resolves to no prescribed source (an explicit
    null, or ``auto`` on a grid that has no bundle for THIS key — see
    :func:`_emission_auto_resolves_to_none`, now key-specific so the level-
    dependent ``oxidants_file`` nulls on an unpublished layer count while the
    level-free keys still resolve, F2); otherwise the literal path (or the
    ``"auto"`` sentinel when ``auto`` resolves to a real per-grid bundle).
    Mirrors :func:`_resolve_one_emission_input`'s None-decision WITHOUT fetching
    so :func:`warn_on_config_traps` reasons about the same values the build
    applies rather than the raw ``"auto"`` cfg.
    """
    if literal in (None, "", "null", "none"):
        return None
    if literal == "auto":
        return None if _emission_auto_resolves_to_none(
            key, coords, jam, is_pyses) else "auto"
    return literal


def _forcing_tracks_calendar(forcing) -> bool:
    """Report whether the RESOLVED surface forcing is date-aligned (transient).

    The config keys ``forcing.years`` / ``forcing.align`` miss the case of a
    transient data-mirror product under the default ``align: auto``, which
    resolves from the manifest to ``BY_DATE`` at build time while the config
    still reads ``align: auto`` / ``years: null``. So classify from what the
    resolution actually produced —
    any surface ``TimeSeries`` leaf (SST / sea-ice / snow / soil / land T) whose
    ``align_mode`` is ``BY_DATE`` / ``BY_DATE_INTERP`` means those fields track
    real calendar dates. A climatology resolves to ``WRAP_YEAR`` and is
    not transient. ``forcing`` may be ``None`` (default/prescribed path builds
    none) — then there is no date-aligned surface forcing to flag.
    """
    if forcing is None:
        return False
    from jcm.forcing import BY_DATE, BY_DATE_INTERP, TimeSeries
    # ``getattr`` defaults so a caller passing a partial forcing stand-in (with
    # only the fields the check it targets needs) is treated as non-transient
    # rather than raising — a real ForcingData always carries the first
    # five; the optional ``sea_ice_temperature`` is ``None`` when the file
    # has no such channel, which the TimeSeries check below passes over.
    for name in ("sea_surface_temperature", "sice_am", "snowc_am",
                 "soilw_am", "stl_am", "sea_ice_temperature"):
        field = getattr(forcing, name, None)
        if isinstance(field, TimeSeries) and int(field.align_mode) in (
                BY_DATE, BY_DATE_INTERP):
            return True
    return False


def warn_emission_config_traps(*, has_jam, is_pyses, is_scm, forcing_cfg,
                               coords, forcing, has_volcanic=True) -> None:
    """Emission-family config-trap warnings (traps 3 & 5) from RESOLVED values.

    Shared home so the CLI runner (:func:`warn_on_config_traps`) and the Python
    door (:func:`jcm.forcing.ForcingData.from_bundles`) fire IDENTICAL messages
    once (#751). The terrain / forcing-kind / MACv2-weight traps read cfg only
    and stay in :func:`warn_on_config_traps`. ``forcing_cfg`` is the ``forcing``
    config mapping; ``coords`` the built grid; ``forcing`` the built struct
    (``None`` on the default/prescribed path); ``has_volcanic`` whether the
    physics composes ``VolcanicEmissions`` (the Python door builds no physics
    and takes the JAM presets' default, on).
    """
    # 3. Prognostic aerosol with no RESOLVED prescribed-emission source: only
    #    online Gong sea-salt then has one. Reads the RESOLVED values, not the
    #    raw cfg (F2): ``auto`` on pySES / a non-published grid resolves to None,
    #    so a JAM run there is silently emission-free. Under scm the trap
    #    MIS-SUPPRESSES (auto reads "real bundle" but the SCM attaches no
    #    forcing), so scm gets one honest mode-specific message instead.
    if has_jam and is_scm:
        logger.warning(
            "config trap: JAM prognostic aerosol in single-column mode "
            "(run.mode=scm) — the single-column model builds no boundary "
            "ForcingData (it runs on ForcingData.zeros) and consumes NONE of "
            "the prescribed emission inputs: emissions_file, dms_file, "
            "dust_file and oxidants_file are all ignored in SCM regardless of "
            "grid. The column is therefore zero-emission apart from any online "
            "sources (e.g. wind-driven Gong sea salt); prescribed sulfur, dust "
            "and carbonaceous emissions stay at zero. This is expected for an "
            "SCM process study — prescribed emissions require the full "
            "(gridded) model."
        )
    elif has_jam:
        emission_keys = ("emissions_file", "dms_file", "dust_file",
                         "dust_preferential_file", "dust_soil_types_file",
                         "dust_regions_file", "dust_roughness_file",
                         "oxidants_file")
        # The mirror manifest is the read-side single source for what is
        # published: Gaussian grids (top-level ``grids`` with a real nlat — the
        # column ne30pg3 carries None) and the level-resolved layer counts.
        _man = mm.load_manifest()
        _pub_grids = sorted(g for g, n in _man["grids"].items() if n is not None)
        _pub_levels = sorted(_man["levels"])
        resolved = {k: _resolved_emission_value(
                        forcing_cfg.get(k, None), k, coords, has_jam, is_pyses)
                    for k in emission_keys}
        # The four dust companions are not independent sources — they support
        # ``dust_file`` and ``_resolve_emission_inputs`` discards them when it is
        # null. Counting them would leave ``len(unset) != len(source_keys)`` and
        # suppress the zero-emission warning for a genuinely emission-free run.
        source_keys = tuple(k for k in emission_keys
                            if k not in _DUST_COMPANION_KEYS)
        unset = [k for k in source_keys if resolved[k] is None]
        # Keys the user left at ``auto`` that nonetheless resolved to None —
        # i.e. the silent-degrade case (pySES / non-mirrored grid), distinct
        # from an explicit opt-out null.
        auto_nulled = [k for k in source_keys
                       if str(forcing_cfg.get(k, None)) == "auto"
                       and resolved[k] is None]
        if len(unset) == len(source_keys):
            # The grid-free volcanic product (#1190) still resolves here.
            volcanic = has_volcanic and _resolved_emission_value(
                forcing_cfg.get("volcanic_file", None), "volcanic_file",
                coords, has_jam, is_pyses) is not None
            online = ("Gong sea salt and volcanic SO2" if volcanic
                      else "Gong sea salt")
            zeroed = ("other sulfur" if volcanic else "sulfur")
            if auto_nulled:
                reason = (
                    "the pySES backend publishes no per-grid emission bundles"
                    if is_pyses else
                    f"grid {_grid_token(coords)!r} is not one of the mirror's "
                    f"published grids ({', '.join(_pub_grids)})")
                logger.warning(
                    "config trap: zero-emission JAM baseline — the 'auto' "
                    "emission key(s) %s resolved to None because %s, so the "
                    "only aerosol sources are %s; %s, dust and carbonaceous "
                    "species stay at zero. Point each key at an on-grid file "
                    "(e.g. forcing.emissions_file=<path>) to supply prescribed "
                    "emissions.",
                    ", ".join(auto_nulled), reason, online, zeroed,
                )
            else:
                logger.warning(
                    "config trap: zero-emission JAM baseline — %s are all "
                    "unset, so the only aerosol sources are %s; %s, dust and "
                    "carbonaceous species stay at zero. Leave them at their "
                    "'auto' default (the per-grid HF bundles) or set an "
                    "explicit path (e.g. forcing.emissions_file=hf://bundles/"
                    "<grid>/emissions_pd.nc).",
                    ", ".join(unset), online, zeroed,
                )
        elif auto_nulled:
            # Partial silent-degrade (F2): SOME 'auto' keys nulled while others
            # resolved — the LEVEL-dependent oxidants_file on a published
            # horizontal grid lacking a level-resolved bundle (unpublished layer
            # count e.g. t63_l8, or a sigma vertical). The level-free keys still
            # supply their emissions, so flag exactly the nulled keys.
            logger.warning(
                "config trap: partial zero-emission JAM baseline — the 'auto' "
                "emission key(s) %s resolved to None because the mirror "
                "publishes no bundle for this grid: level-resolved products "
                "such as oxidants exist only for hybrid verticals at L%s, and "
                "this grid is %s at L%d. The remaining keys resolved, so those "
                "species alone stay at zero; point each nulled key at an "
                "on-grid file, or run a published hybrid layer count, to "
                "supply them.",
                ", ".join(auto_nulled),
                "/L".join(str(n) for n in _pub_levels),
                _vertical_kind(coords) if coords is not None else "unknown-vertical",
                int(coords.nodal_shape[0]) if coords is not None else -1,
            )

    # 5. Transient (by-date) surface forcing driving JAM off the present-day
    #    emission bundles. Transience is read off the RESOLVED forcing's surface
    #    alignment (:func:`_forcing_tracks_calendar`) — a transient mirror
    #    product under ``align: auto`` resolves to BY_DATE while the config
    #    still reads ``auto``/``years: null``, which keying only on those misses —
    #    with ``years``/``align`` as OR fallbacks for a forcing-less caller.
    #    Only ``auto`` that RESOLVED to a real present-day *_pd bundle is the
    #    concern (F2); an auto that nulled is warning 3's case, not this one.
    if has_jam and not is_scm:
        years = forcing_cfg.get("years", None)
        align = str(forcing_cfg.get("align", "") or "")
        is_transient = (_forcing_tracks_calendar(forcing)
                        or bool(years)
                        or align in ("by_date", "by_date_interp"))
        pd_auto_keys = [
            k for k in ("emissions_file", "oxidants_file")
            if str(forcing_cfg.get(k, None)) == "auto"
            and _resolved_emission_value(
                forcing_cfg.get(k, None), k, coords, has_jam,
                is_pyses) is not None]
        if is_transient and pd_auto_keys:
            logger.warning(
                "config trap: transient (by-date) forcing with present-day JAM "
                "emissions — the surface forcing tracks real calendar dates "
                "(amip/era5: per-year files, by_date_interp) but %s are still "
                "'auto', which resolved to the present-day *_pd emission "
                "bundles. A historical/AMIP run is therefore using present-day "
                "aerosol emissions. For emissions, override with the mirror's "
                "transient product using a year-matched {year} pattern (the "
                "same yearly-file expansion the SST forcing uses). A bare "
                "'{' is Hydra override syntax, so the value must be quoted for "
                "Hydra AND protected from the shell — wrap the whole argument "
                "in single quotes with the value in double quotes (or set it "
                "in a forcing yaml, where the brace needs no escaping) — e.g. "
                "'forcing.emissions_file=\"hf://bundles/<grid>/emissions_amip/"
                "{year}.nc\"', with the run's forcing.years range. The "
                "emissions_amip bundle spans 1950-2022 (ends before era5's "
                "2024 surface coverage), so also set "
                "forcing.emissions_available_years=[1950,2022] (era5 already "
                "ships this); run years past 2022 are then rejected unless "
                "you declare forcing.emissions_persist=hold to hold the 2022 "
                "emissions deliberately (#900). The "
                "mirror publishes NO transient oxidants product (only "
                "oxidants_pi/oxidants_pd climatologies), so transient oxidants "
                "must come from a separately prepared dataset; "
                "forcing.oxidants_file accepts a {year} pattern (and "
                "forcing.oxidants_available_years its coverage) once you have "
                "one.",
                ", ".join(pd_auto_keys),
            )


def warn_on_config_traps(cfg: DictConfig, physics, forcing,
                         coords=None, dycore=None) -> None:
    """Warn (never raise) about config combinations that run but mislead.

    Config-layer cross-validation belongs in the runner (#640): it reads the
    composed ``cfg`` plus the already-built ``physics``/``forcing`` objects and
    calls no science. Every finding here is a :func:`logging.Logger.warning`,
    not an error — the combinations all *run*, they just quietly produce
    something other than what the config name suggests, and the maintainer
    chose to keep them runnable (e.g. for controlled idealized experiments).

    ``coords`` and ``dycore`` let the emission-key checks (3 and 5) read the
    RESOLVED emission values rather than the raw ``"auto"`` cfg (F2): ``auto``
    resolves to None on the pySES path or a non-mirrored grid, so a JAM run
    there is silently emission-free — the exact case warning 3 must catch.
    ``dycore`` decides the pySES path (``hasattr(dycore, "colmap")``); when
    both are omitted (e.g. a caller that builds no forcing) the resolution
    falls back to treating ``auto`` conservatively via the shared predicate.

    ``forcing`` may be ``None`` (``forcing.kind: default``, or the prescribed
    path that builds none): the aquaplanet ``default_forcing`` the model then
    falls back to carries the same all-ones MACv2-SP weights, so it is treated
    as the all-ones case for warning 4.

    ``run.mode=scm`` is handled specially. The single-column model
    (:func:`_run_scm`) builds NO gridded surface: it runs on
    ``TerrainData.single_column()`` (flat ocean) and ``ForcingData.zeros`` and
    consumes none of ``cfg.terrain``/``cfg.forcing`` — no gridded land-sea mask,
    no transient surface forcing, and (critically) none of the prescribed JAM
    emission inputs. The gridded-surface traps (1, 2), the transient-emission
    trap (5), and the MACv2-SP-weight trap (4) therefore either fire on config
    the SCM ignores or point at a remedy the SCM cannot apply, so they are gated
    off under ``scm``. The zero-emission trap (3) would MIS-SUPPRESS there — on a
    published grid ``auto`` resolves to a "real bundle" and stays silent, yet the
    SCM attaches no forcing so the column genuinely has no prescribed emissions —
    so ``scm`` replaces it with one honest, mode-specific warning.
    """
    import numpy as np

    from jcm.forcing import TimeSeries

    terrain_kind = cfg.get("terrain", {}).get("kind", None)
    forcing_kind = cfg.get("forcing", {}).get("kind", None)
    has_jam = _has_jam(physics)
    is_pyses = dycore is not None and hasattr(dycore, "colmap")
    # See the docstring: the SCM builds no gridded terrain/forcing and attaches
    # no prescribed emissions, so the gridded-surface / transient / MACv2-weight
    # traps below are gated off under ``scm`` and the zero-emission trap is
    # replaced by one honest SCM-specific message.
    is_scm = str(cfg.get("run", {}).get("mode", "full") or "full") == "scm"

    # 1. Prognostic aerosol over a flat all-ocean planet: Gong sea-salt emits
    #    everywhere (including where land should be), there is no orography to
    #    source dust, and the idealized cos²-lat SSTs are not a real surface.
    #    Gated off under scm: the SCM ignores cfg.terrain and always runs on a
    #    single flat-ocean column, so the gridded land-sea-mask concern is moot.
    if has_jam and terrain_kind == "aquaplanet" and not is_scm:
        logger.warning(
            "config trap: JAM prognostic aerosol with terrain=aquaplanet — a "
            "flat all-ocean planet has no land-sea mask, so Gong sea-salt "
            "emission fires over cells that should be land and there is no "
            "orography to source dust. Use terrain=auto (native-grid mask) or "
            "terrain=from_file for a realistic surface."
        )

    # 2. The inverse mismatch (#640): a real-world boundary file's land-sea
    #    mask over aquaplanet terrain — SSTs land on cells the terrain calls
    #    ocean and vice-versa. Gated off under scm: the SCM builds no forcing
    #    and uses a single-column terrain, so no gridded masks can disagree.
    if terrain_kind == "aquaplanet" and forcing_kind == "from_file" and not is_scm:
        logger.warning(
            "config trap: forcing.kind=from_file over terrain=aquaplanet — the "
            "boundary file's real-world SST/land fields carry a land-sea mask "
            "that disagrees with the flat all-ocean terrain. Pair from_file "
            "forcing with terrain=from_file (or terrain=auto) so the two masks "
            "agree (issue #640)."
        )

    # 3 & 5. Emission-family traps (zero/partial-emission JAM baseline;
    #    transient forcing with present-day emissions) — computed from the
    #    RESOLVED values in the shared home both doors traverse (#751).
    warn_emission_config_traps(
        has_jam=has_jam, is_pyses=is_pyses, is_scm=is_scm,
        forcing_cfg=cfg.get("forcing", {}), coords=coords, forcing=forcing,
        has_volcanic=_has_volcanic(physics))

    # 4. MACv2-SP driven by the all-ones default weights: perpetual year-2005
    #    plume amplitude with no seasonal cycle — not historical forcing. Only
    #    for a pure MACv2-SP run (the echam* default); on the JAM path MACv2-SP
    #    is a passive optics fudge whose weights are not the concern.
    def _is_allones_static(x) -> bool:
        # A loaded MACv2 timeseries is a ``TimeSeries`` leaf; the untouched
        # default is a plain all-ones array (ForcingData.zeros).
        if isinstance(x, TimeSeries):
            return False
        return bool(np.allclose(np.asarray(x), 1.0))

    #    Gated off under scm: the SCM never builds forcing from cfg (it always
    #    runs on ForcingData.zeros, i.e. all-ones weights), so the remedy this
    #    warning offers — forcing=macv2_sp for time-varying weights — cannot be
    #    applied in SCM. Firing it would advertise an inapplicable fix.
    if _has_macv2sp(physics) and not has_jam and not is_scm:
        # forcing=None → the aquaplanet default_forcing, all-ones weights.
        all_ones = forcing is None or (
            _is_allones_static(forcing.aerosol_year_weight)
            and _is_allones_static(forcing.aerosol_ann_cycle))
        if all_ones:
            logger.warning(
                "config trap: MACv2-SP with the default all-ones "
                "aerosol_year_weight/aerosol_ann_cycle — this is perpetual "
                "year-2005 plume amplitude with no seasonal cycle, not "
                "historical aerosol forcing. Use forcing=macv2_sp for real "
                "time-varying MACv2-SP weights — it now loads the repo-packaged "
                "SPv2.1 file out of the box (no macv2_file needed)."
            )


def build_run_forcing(cfg: DictConfig, model: Model, *, run_window=None):
    """Build the run's :class:`~jcm.forcing.ForcingData` and run its guards.

    The one sequence every full-mode door shares (:func:`_run_full` and
    :func:`jcm.configurations.from_config`): the boundary forcing, the ERA5
    nudging target when ``nudging.enabled`` (host-resident, numpy leaves; see
    :func:`_maybe_attach_nudging_target`), then the emulator-GHG guard, the
    run-window coverage check and the config-trap warnings.

    ``run_window`` is the ``(start, end)`` in seconds since 1970 that the
    coverage check applies to; ``None`` (the full-mode runs) is the configured
    ``run.start_time`` .. ``run.total_time`` window
    (:func:`configured_run_window`). A mode whose length is not
    ``run.total_time`` passes its own (:func:`_sensitivity_run_window`).
    """
    dycore = getattr(model, "dycore", None)
    forcing = build_forcing(cfg, model.coords, dycore=dycore)
    forcing = _maybe_attach_nudging_target(forcing, cfg, model)
    guard_emulator_ghg_forcing(model.physics, forcing)
    validate_run_forcing(
        model.physics, forcing,
        run_window=(configured_run_window(cfg, model) if run_window is None
                    else run_window))
    warn_on_config_traps(cfg, model.physics, forcing, coords=model.coords,
                         dycore=dycore)
    return forcing


def initial_state_kwargs(cfg: DictConfig, model: Model) -> dict:
    """``Model.run`` keyword arguments that apply ``cfg.init``.

    ``{}`` for ``isothermal`` (the model's own default start); otherwise
    ``initial_state`` and, for a ``from_state`` warm start, the donor's
    ``initial_physics_state`` too. Shared by :func:`_run_full` and
    :func:`jcm.configurations.from_config` so both doors start from the same
    state.
    """
    init = cfg.get("init", {})
    kind = init.get("kind", "isothermal")
    if kind == "isothermal":
        return {}
    if kind == "jw":
        return {"initial_state": jw_state(model, rh=float(init.get("rh", 0.6)))}
    if kind == "balanced_isothermal":
        return {"initial_state": balanced_isothermal_state(model)}
    if kind == "from_state":
        state, carry = _state_from_file(model, cfg)
        return {"initial_state": state, "initial_physics_state": carry}
    if kind == "era5":
        return {"initial_state": _state_from_era5(model, cfg)}
    raise ValueError(f"Unknown init.kind={kind!r}")


def _run_full(cfg: DictConfig, model: Model | None = None) -> ModelPredictions:
    # A malformed value is refused whether or not this run is chunked, and
    # before the model is built.
    _checkpoint_every_seconds(cfg)
    if model is None:
        model = build_model(cfg)

    forcing = build_run_forcing(cfg, model)
    # After model + forcing construction: config-selected libraries are
    # imported and the ozone source is decided, so the summary is accurate.
    logger.info("provenance: %s", provenance.summary())
    pressure_levels_hpa = cfg.run.get("pressure_levels", None)
    if pressure_levels_hpa:
        # Before any integration, on every path (the chunked branch below
        # repeats this -- harmless -- when it builds its own schedule):
        # a typo in run.pressure_levels must fail before the run starts,
        # not only when to_pressure_levels is first called at save time.
        from jcm.analysis import validate_pressure_levels

        validate_pressure_levels(pressure_levels_hpa)
    chunk_days = float(cfg.run.get("chunk_days", 0.0) or 0.0)
    if cfg.run.get("monthly_means", False) and chunk_days <= 0:
        raise ValueError(
            "run.monthly_means streams monthly files from the chunked run loop; "
            "set run.chunk_days > 0 (any length), or run.monthly_means=false "
            "and reduce in Python with ModelPredictions.monthly_means().")
    total_time, end_time = _run_duration(
        cfg, getattr(model, "start_time", None))
    if chunk_days > 0:
        return run_chunked(
            cfg,
            chunk_days=chunk_days,
            output_prefix=cfg.run.get("output_prefix", "chunked_run"),
            model=model,
            forcing=forcing,
        )

    progress_bar = bool(cfg.run.get("progress_bar", False))
    output_selection = written_output_selection(cfg)
    # A warm start (from_state) carries the donor's physics carry through to
    # ``run``; every other init builds a fresh carry.
    init_kwargs = initial_state_kwargs(cfg, model)
    return model.run(
        **init_kwargs,
        forcing=forcing,
        save_interval=cfg.run.save_interval,
        total_time=total_time,
        end_time=end_time,
        output_averages=cfg.run.output_averages,
        snapshot_interval=cfg.run.get("snapshot_interval"),
        snapshot_variables=tuple(cfg.run.get("snapshot_variables") or ()),
        output_keep=output_selection.keep,
        output_drop=output_selection.drop,
        progress=progress_bar,
    )


def _load_states_from_cfg(cfg: DictConfig, physics):
    """Open ``cfg.run.state_file`` and return a stacked ``PhysicsState``.

    ``state_file`` is a netCDF from a previous JCM run, i.e. surface-first;
    ``load_states_from_xarray`` detects that and returns a top-first
    physics-frame state (#741), which is what the SCM / prescribed-state
    runners expect, and rejects a file whose orientation disagrees with its
    own pressures rather than handing physics an inverted column (#718).

    ``physics`` is the configured package (``None`` for a caller that has
    none). Which tracers to load comes from it: with ``run.tracer_vars``
    unset, every tracer the physics declares via ``required_tracers()`` and
    that the file actually carries is loaded. Without that the condensate a
    saved state holds was silently dropped, so cloud-aware physics ran
    against a clear sky — the second half of #718. ``run.tracer_vars: {}``
    opts out explicitly; an explicit mapping still wins outright.
    """
    from jcm.data import input_resolution as ir

    raw_state_file = cfg.run.get("state_file", None)
    # ONE file: the state series is opened with a single ``open_dataset``
    # and its time coordinate is the snapshot clock, so a list or a
    # ``{year}`` pattern (which the forcing keys accept) is rejected here
    # rather than reaching ``open_dataset`` as a confusing error.
    if ir._is_seq(raw_state_file) or (
            isinstance(raw_state_file, str) and "{year}" in raw_state_file):
        raise ValueError(
            f"run.state_file={raw_state_file!r}: give ONE netCDF state file "
            "(a single JCM output); lists and {year} patterns are not "
            "supported for the state series. Concatenate the files along "
            "time first (e.g. xarray.open_mfdataset(...).to_netcdf(...)).")
    state_file = _resolve_data_path(raw_state_file)
    if not state_file:
        raise ValueError(
            f"run.mode={cfg.run.mode!r} requires run.state_file to point "
            "at a netCDF written by a previous JCM run."
        )
    import xarray as xr
    from omegaconf import OmegaConf
    from jcm.utils import load_states_from_xarray

    tracer_vars = cfg.run.get("tracer_vars", None)
    if tracer_vars is not None:
        # Keep an explicit empty mapping distinct from ``null``: the former
        # means "no tracers", the latter "take them from the physics".
        tracer_vars = OmegaConf.to_container(tracer_vars, resolve=True)
    ds = xr.open_dataset(state_file)
    return ds, load_states_from_xarray(
        ds,
        tracer_vars=tracer_vars,
        required_tracers=(
            physics.required_tracers() if physics is not None else None),
    )


#: Units a NUMERIC state-file ``time`` axis may carry, as elapsed time → the
#: factor to days. ``"d"`` is what :func:`jcm.cf_metadata._time_attrs` writes
#: for a numeric elapsed-simulation-time axis; the spelled-out and seconds
#: forms are the same quantity in the other units a backend may emit.
_ELAPSED_TIME_UNITS_TO_DAYS = {
    "d": 1.0, "day": 1.0, "days": 1.0,
    "s": 1.0 / 86400.0, "second": 1.0 / 86400.0, "seconds": 1.0 / 86400.0,
}


def _prescribed_state_times_days(ds, n_states: int, source: str):
    """Days since the FIRST snapshot at which each state of ``ds`` is valid.

    The state file's own ``time`` coordinate is the snapshot clock: a saved
    run's states are typically daily (``save_interval``) while the physics
    step is hours, so synthesising ``arange(n) * dt`` would select and
    coverage-check date-aligned forcing on the wrong dates. The offsets are
    relative to the first sample; which instant that first sample is placed
    at is :func:`_prescribed_start_time`'s decision (the file's own first
    date for a dated axis, ``run.start_time`` for an elapsed-time axis).

    Accepted ``time`` axes — exactly the forms JCM writers emit:

    - decoded dates (``datetime64`` or ``cftime``; a cftime calendar is
      placed on the Gregorian clock by its nominal date, as every forcing
      axis is) — what ``ModelPredictions`` / the pySES backend write;
    - elapsed time: ``timedelta64``, or a NUMERIC axis whose ``units`` are
      days (``"d"``/``"day"``/``"days"``; ``"d"`` is what
      ``cf_metadata._time_attrs`` labels a numeric elapsed-simulation-time
      axis) or seconds (``"s"``/``"second"``/``"seconds"``). A numeric axis
      with no or other units is rejected: its unit would have to be guessed.

    Common rules: a single state needs no time axis (offset 0); otherwise
    the axis must have one entry per state, all present/finite, strictly
    increasing (an unordered or duplicated series has no well-defined
    snapshot clock). Any irregular cadence is honoured as given.
    """
    import numpy as np
    import pandas as pd

    from jcm.forcing import _host_epoch_seconds, _is_datetime_axis, _time_axis_from_ds
    if "time" not in ds.coords and "time" not in ds.dims:
        if n_states == 1:
            return np.zeros(1)
        raise ValueError(
            f"{source}: {n_states} states but no 'time' coordinate, so the "
            "snapshot clock is unknown. Save the states with their time axis "
            "(any JCM output has one).")
    raw = np.asarray(ds["time"].values).reshape(-1)
    if raw.size != n_states:
        raise ValueError(
            f"{source}: the 'time' coordinate has {raw.size} entries for "
            f"{n_states} states.")
    accepted = ("decoded dates (datetime64/cftime), timedelta64, or a numeric "
                "elapsed-time axis with units 'd'/'days' or 's'/'seconds'")
    if _is_datetime_axis(raw):
        if bool(np.any(pd.isnull(raw))):
            raise ValueError(f"{source}: the 'time' coordinate has missing "
                             "(NaT) entries.")
        # Exact whole-second offsets (``_time_axis_from_ds`` places a
        # ``cftime`` noleap axis on the Gregorian clock by its nominal date,
        # as every forcing axis is).
        seconds = _host_epoch_seconds(_time_axis_from_ds(ds)).reshape(-1)
        days = (seconds - seconds[0]) / 86400.0
    elif np.issubdtype(raw.dtype, np.timedelta64):
        if bool(np.any(pd.isnull(raw))):
            raise ValueError(f"{source}: the 'time' coordinate has missing "
                             "(NaT) entries.")
        days = raw / np.timedelta64(1, "D")
    elif np.issubdtype(raw.dtype, np.number):
        units = str(ds["time"].attrs.get(
            "units", ds["time"].encoding.get("units", ""))).strip().lower()
        if units not in _ELAPSED_TIME_UNITS_TO_DAYS:
            raise ValueError(
                f"{source}: the numeric 'time' coordinate has units "
                f"{units or '(none)'!r}, so its unit is unknown. Accepted: "
                f"{accepted}.")
        if not bool(np.all(np.isfinite(raw))):
            raise ValueError(f"{source}: the 'time' coordinate has missing "
                             "(non-finite) entries.")
        days = raw.astype(float) * _ELAPSED_TIME_UNITS_TO_DAYS[units]
    else:
        raise ValueError(
            f"{source}: the 'time' coordinate (dtype {raw.dtype}) is not a "
            f"time axis. Accepted: {accepted}.")
    days = np.asarray(days, dtype=float)
    if days.size > 1 and not bool(np.all(np.diff(days) > 0)):
        raise ValueError(
            f"{source}: the 'time' coordinate is not strictly increasing; "
            "the states must be ordered in time with distinct stamps.")
    return days - days[0]


def _prescribed_state_first_time(ds):
    """Return the state file's first time as exact ``datetime64[s]`` or ``None``.

    Only a decoded date axis (``datetime64`` / ``cftime``, what v3 outputs
    write) carries an absolute date; ``cftime`` noleap dates are placed on
    the Gregorian clock by their nominal date, as every forcing axis is. An
    elapsed-time axis (``timedelta64``, numeric ``d``/``s``, the form older
    outputs wrote) or a missing axis has none, so this returns ``None``.
    """
    import numpy as np

    from jcm.forcing import _is_datetime_axis, _time_axis_from_ds
    if "time" not in ds.coords and "time" not in ds.dims:
        return None
    raw = np.asarray(ds["time"].values).reshape(-1)
    if raw.size == 0 or not _is_datetime_axis(raw):
        return None
    first = _time_axis_from_ds(ds.isel(time=[0]))
    return np.asarray(first.to_datetime64()).astype("datetime64[s]").reshape(-1)[0]


def _prescribed_start_time(configured, file_first, source: str):
    """Resolve the time of the first prescribed state.

    - A dated state file (v3 output) dates itself: its first time is the
      default, so ``run.start_time`` may be left unset.
    - A ``run.start_time`` that is also set is used — the config wins — but
      a warning names both values when it differs from the file's first
      time, since every state is then evaluated away from its own date.
    - An elapsed-time or missing axis carries no absolute date, so
      ``run.start_time`` is required.

    ``configured`` is ``_resolve_start_time(cfg)`` (a ``jax_datetime``
    value, or ``None`` when unset); ``file_first`` is
    :func:`_prescribed_state_first_time`'s result.
    """
    import warnings

    import numpy as np

    if configured is None:
        if file_first is None:
            raise ValueError(
                f"{source}: the state file's time axis is elapsed time (or "
                "absent), so it carries no absolute date to place the first "
                "state at. Set run.start_time to the first state's time "
                "(e.g. run.start_time=2000-01-01T12:00:00). Only a decoded "
                "date axis (datetime64/cftime, what v3 outputs write) dates "
                "itself; elapsed axes are timedelta64 or numeric with units "
                "'d'/'days' or 's'/'seconds'.")
        from jcm.date import to_datetime
        return to_datetime(str(file_first), name="start_time")
    if file_first is not None:
        configured64 = np.asarray(configured.to_datetime64()).astype(
            "datetime64[s]").reshape(-1)[0]
        if configured64 != file_first:
            warnings.warn(
                f"run.start_time={configured64} differs from the first time "
                f"of {source} ({file_first}); the configured run.start_time "
                "is used, so every state is evaluated "
                f"{(configured64 - file_first) / np.timedelta64(1, 'D'):+g} "
                "days from its own date. Unset run.start_time to use the "
                "file's dates.",
                UserWarning, stacklevel=3)
    return configured


def _output_selection_from_cfg(cfg: DictConfig):
    """Return the ``run.output_keep`` / ``run.output_drop`` selection of a config."""
    from jcm.output_selection import OutputSelection

    def _plain(value):
        if value is None:
            return None
        return (list(OmegaConf.to_container(value))
                if OmegaConf.is_config(value) else value)

    return OutputSelection.from_args(
        _plain(cfg.run.get("output_keep", None)),
        _plain(cfg.run.get("output_drop", None)))


def written_output_selection(cfg: DictConfig):
    """Return the selection of variables a run of ``cfg`` writes.

    ``run.output_keep`` / ``run.output_drop``, with the one variable the
    runner itself needs at write time added: ``run.pressure_levels``
    interpolates every level field with the model's own ``pressure_full``,
    so a keep-list keeps it implicitly and a drop-list that names it is
    refused. Every path that hands a selection to the model (the single
    integration, the chunked loop, :func:`jcm.configurations.from_config`)
    takes it from here, so the rule cannot hold on one and not another. No
    model is needed: the names are checked against the model's output
    variables where the selection is used.
    """
    written = _output_selection_from_cfg(cfg)
    if written.is_default or not cfg.run.get("pressure_levels", None):
        return written
    if "pressure_full" in written.drop:
        raise ValueError(
            "run.output_drop lists pressure_full, which run.pressure_levels "
            "interpolates every level field with. Remove it from "
            "run.output_drop, or unset run.pressure_levels.")
    return written.requiring(["pressure_full"])


def _reject_full_mode_only_knobs(cfg: DictConfig) -> None:
    """Refuse integration-only run knobs in a diagnostic run mode.

    ``run.chunk_days`` / ``run.checkpoint_path`` drive the chunked,
    resumable ``full`` integration; ``prescribed`` and ``scm`` evaluate a
    state file in one pass with nothing to checkpoint, so a set value would
    be silently ignored. ``observers`` sample inside the dycore integration
    scan, which these modes do not run, so they are refused too.
    """
    mode = cfg.run.get("mode", "full")
    if cfg.get("observers", None):
        raise ValueError(
            f"run.mode={mode!r} has no integration scan to sample, so "
            f"observers ({sorted(cfg.observers)}) apply only to "
            "run.mode=full. Remove them for this mode.")
    if not _output_selection_from_cfg(cfg).is_default:
        raise ValueError(
            f"run.mode={mode!r} writes its own fixed output, so "
            "run.output_keep / run.output_drop apply only to run.mode=full. "
            "Unset them for this mode.")
    chunk = float(cfg.run.get("chunk_days", 0) or 0)
    ckpt = cfg.run.get("checkpoint_path", None)
    if chunk > 0 or ckpt not in (None, "", "null"):
        raise ValueError(
            f"run.mode={mode!r} evaluates run.state_file in one pass: "
            "run.chunk_days and run.checkpoint_path apply only to "
            "run.mode=full (got chunk_days="
            f"{cfg.run.get('chunk_days', 0)!r}, checkpoint_path={ckpt!r}). "
            "Unset them for this mode.")
    every = cfg.run.get("checkpoint_every", 0)
    if every:
        raise ValueError(
            f"run.mode={mode!r} writes no checkpoint: run.checkpoint_every "
            f"applies only to run.mode=full (got {every!r}). Unset it for "
            "this mode.")


def _run_prescribed(cfg: DictConfig, time_step_model: Model | None = None):
    """Diagnose physics tendencies from a JCM state-file time series.

    Each state is evaluated at its OWN time on the exact Gregorian clock a
    full run uses: the state file's ``time`` offsets
    (:func:`_prescribed_state_times_days`) from the first state's time, which
    a dated file supplies itself and ``run.start_time`` overrides (and must
    supply for an elapsed-time axis; :func:`_prescribed_start_time`). The
    forced-mode contract is checked over exactly that window before any
    physics runs.
    """
    from jcm.prescribed_state_model import PrescribedStateModel

    _reject_full_mode_only_knobs(cfg)
    # A null runner timestep is resolved from the dycore group's own value;
    # there is no need to construct the backend just to read a number.
    dt_seconds = resolve_effective_time_step_seconds(cfg, time_step_model)

    coords = build_coords(cfg)
    physics = build_physics(cfg, coords)
    terrain = build_terrain(cfg, coords)
    forcing = build_forcing(cfg, coords)
    guard_emulator_ghg_forcing(physics, forcing)
    warn_on_config_traps(cfg, physics, forcing, coords=coords)
    ds, states = _load_states_from_cfg(cfg, physics)
    source = f"run.state_file={cfg.run.state_file!r}"
    times = _prescribed_state_times_days(
        ds, int(states.u_wind.shape[0]), source=source)
    start_time = _prescribed_start_time(
        _resolve_start_time(cfg), _prescribed_state_first_time(ds), source)

    model = PrescribedStateModel(
        start_time=start_time,
        physics=physics,
        coords=coords,
        terrain=terrain,
        dt_seconds=dt_seconds,
    )
    # Both directions of the forced-mode contract over the states' own
    # window, before any physics runs (``model.run`` re-applies it).
    validate_run_forcing(physics, forcing,
                         run_window=model._run_window_seconds(times))
    return model.run(states, forcing=forcing, times=times)


def _sensitivity_output_path(cfg: DictConfig) -> Path:
    """Where the sensitivity check writes its dataset (``run.output``)."""
    from hydra.core.hydra_config import HydraConfig

    name = cfg.run.get("output", "sensitivity_check.nc")
    if HydraConfig.initialized():
        return resolve_output_path(cfg, HydraConfig.get())
    return Path(name)


def _sensitivity_steps(horizons_days, dt: int) -> list[int]:
    """Convert ``horizons_days`` to whole numbers of ``dt``-second steps."""
    steps = []
    for day in horizons_days or []:
        n = float(day) * 86400.0 / dt
        if abs(n - round(n)) > 1e-6 or round(n) < 1:
            raise ValueError(
                f"horizon {day} days is not a whole number of {dt} s steps.")
        steps.append(int(round(n)))
    if not steps:
        raise ValueError("sensitivity.horizons_days is empty.")
    return steps


def _sensitivity_run_window(model: Model, steps):
    """``[start, start + longest horizon]`` in seconds since 1970 (or ``None``).

    The sensitivity mode integrates through :class:`jcm.sensitivity.Rollout`,
    never :meth:`Model.run`, so the run length is the longest horizon and
    ``run.total_time`` plays no part; the forcing coverage check is made over
    this window, which is what the integration reads.
    """
    from jcm.model import _run_window_seconds
    return _run_window_seconds(model.start_time, max(steps) * int(model.dt_si.m))


def _run_sensitivity(cfg: DictConfig, model: Model | None = None):
    """Run the sensitivity check configured by ``cfg.sensitivity``.

    A translation layer only: the config keys become calls to
    :mod:`jcm.sensitivity_check` (the control, the objectives, the
    initial-condition ensemble and the comparison itself live there). The
    model, forcing and initial state are those every full-mode run uses
    (``init`` supplies a warm start), the horizons are ``horizons_days``
    converted to steps, and ``run.save_interval`` / ``run.chunk_days`` /
    ``run.total_time`` play no part: the horizons set the length.

    The result dataset is written to ``run.output`` (in the Hydra run
    directory under the CLI) and the summary table logged before the
    acceptance test, so a failing run still leaves its data. Returns the
    :class:`jcm.sensitivity_check.SensitivityCheckResult`.

    Raises:
        ValueError: if ``cfg.sensitivity`` is incomplete or names something the
            model does not have, or if ``acceptance.enforce`` is true and any
            objective/horizon pair is resolved but not informative or has a
            non-finite tangent (the median over the tangent members), or if ``sensitivity.tangent.members`` is not
            between 1 and ``sensitivity.finite_difference.members``.

    """
    from jcm import sensitivity as S
    from jcm import sensitivity_check as sc

    scfg = OmegaConf.to_container(cfg.get("sensitivity"), resolve=True) \
        if cfg.get("sensitivity") is not None else None
    if not scfg or not scfg.get("control", {}).get("kind"):
        raise ValueError(
            "run.mode=sensitivity needs the sensitivity config group with a "
            "control: e.g. sensitivity=sst-offset (see jcm/config/sensitivity/), "
            "or set sensitivity.control.kind and sensitivity.objectives.")
    fd_cfg = scfg.get("finite_difference", {})
    members = int(fd_cfg.get("members", 4))
    tangent_members = int((scfg.get("tangent") or {}).get("members", 1))
    if not 1 <= tangent_members <= members:
        raise ValueError(
            f"sensitivity.tangent.members must be between 1 and "
            f"sensitivity.finite_difference.members ({members}), got "
            f"{tangent_members}: each tangent member starts from the initial "
            "state of one finite-difference member.")
    acc = scfg.get("acceptance", {})
    fixed = scfg.get("fixed_meteorology", {}) or {}
    fd_meteorology = str(fd_cfg.get("meteorology", "free"))
    if fd_meteorology not in sc.FD_METEOROLOGY:
        raise ValueError(
            "sensitivity.finite_difference.meteorology must be one of "
            f"{sc.FD_METEOROLOGY}, got {fd_meteorology!r}.")
    if fd_meteorology == "fixed" and members < 2:
        raise ValueError(
            "sensitivity.finite_difference.meteorology=fixed needs "
            "sensitivity.finite_difference.members >= 2: with one member the "
            "noise would come from a free-running twin, the weather noise "
            f"the pinned difference does not have (got {members}).")

    if model is None:
        model = build_model(cfg)
    if fd_meteorology == "fixed":
        # The pinned reference reproduces the between-step cut only; terms
        # detached whole also cut the derivative inside the step, which a
        # step-boundary pin does not reproduce. A list naming every term
        # detaches none, so it is the same as ``all``.
        keep = fixed.get("keep_terms")
        every = keep == "all" or (
            isinstance(keep, (list, tuple)) and set(keep) == {
                t.name for t in model.physics.terms})
        if not every:
            raise ValueError(
                "sensitivity.finite_difference.meteorology=fixed pins the "
                "meteorology of the between-step cut, so it needs "
                "sensitivity.fixed_meteorology.keep_terms=all (or a list of "
                f"every term); got {keep!r}.")
        if not fixed.get("keep_tracers"):
            raise ValueError(
                "sensitivity.finite_difference.meteorology=fixed needs a "
                "non-empty sensitivity.fixed_meteorology.keep_tracers: with "
                "none every leaf is pinned and the difference is identically "
                "zero.")
    dt = int(model.dt_si.m)
    steps = _sensitivity_steps(scfg.get("horizons_days"), dt)
    forcing = build_run_forcing(
        cfg, model, run_window=_sensitivity_run_window(model, steps))
    if forcing is None:
        # The aquaplanet fallback ``Model.run`` applies to a configuration that
        # builds no forcing (the ``forcing=default`` group).
        from jcm.forcing import default_forcing
        forcing = default_forcing(model.coords.horizontal)
    init_kwargs = initial_state_kwargs(cfg, model)
    state, carry = model.bootstrap_state(init_kwargs.get("initial_state"))
    carry = init_kwargs.get("initial_physics_state", carry)

    grid = sc.grid_geometry(model.coords)
    objective_specs = scfg.get("objectives") or []
    objective = sc.objectives_from_specs(model, grid, objective_specs)
    enforce_by_name, gap_by_name = sc.objective_enforcement(objective_specs)
    sc.validate_objective(objective, state, carry)
    binding = S.split_parameters(model.physics)
    control = sc.build_control(scfg["control"], grid, binding.values)

    rollout_kwargs = {}
    if fixed.get("keep_terms") is not None:
        physics, detach_state, detach_carry = S.fixed_meteorology(
            model, keep_terms=fixed["keep_terms"],
            keep_tracers=fixed.get("keep_tracers") or (),
            close_coupled_tracers=bool(
                fixed.get("close_coupled_tracers", True)))
        rollout_kwargs = {"physics": physics, "detach_state": detach_state,
                          "detach_carry": detach_carry}
        if fd_meteorology == "fixed":
            rollout_kwargs["pin_state"], rollout_kwargs["pin_carry"] = \
                S.pin_meteorology(
                    model, keep_tracers=fixed.get("keep_tracers") or (),
                    close_coupled_tracers=bool(
                        fixed.get("close_coupled_tracers", True)))
    sc.require_live_control(
        scfg["control"],
        rollout_kwargs.get("physics", model.physics).detach_terms)
    rollout = S.Rollout(model, forcing, controls=control.fn,
                        objective=objective, **rollout_kwargs)
    logger.info("sensitivity check: %s; horizons %s steps (dt %d s)",
                control.description, steps, dt)

    result = sc.run_check(
        rollout, state, carry, control.theta, control.direction,
        horizons_steps=steps, fd_step=float(fd_cfg.get("step", 0.01)),
        members=members, tangent_members=tangent_members,
        amplitude=float(fd_cfg.get("amplitude", 1e-6)),
        seed=int(fd_cfg.get("seed", 0)),
        factor=float(acc.get("factor", 2.0)),
        noise_multiple=float(acc.get("noise_multiple", 3.0)),
        enforce=enforce_by_name, known_gaps=gap_by_name,
        fd_meteorology=fd_meteorology)

    output_path = _sensitivity_output_path(cfg)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_dataset().to_netcdf(output_path)
    logger.info("sensitivity check (%s) written to %s\n%s",
                   control.description, output_path, result.summary())
    # Only enforced objectives can fail the run; a known gap stays in the
    # table and the log without blocking the use case it belongs to.
    failures = result.failures()
    exempt = [f for f in result.failures(include_unenforced=True)
              if f not in failures]
    if acc.get("enforce", False) and exempt:
        logger.info("sensitivity check: not enforced (known gap): %s",
                    "; ".join(f"{name} at day {day:g}" for name, day in exempt))
    if acc.get("enforce", False) and failures:
        listing = "; ".join(f"{name} at day {day:g}" for name, day in failures)
        raise ValueError(
            "sensitivity check failed (acceptance.enforce): the tangent is "
            f"resolved but not informative, or non-finite, for: {listing}.")
    return result


#: Nearest-column selection; the science lives in
#: :func:`jcm.single_column_model.select_column`. Aliased for the SCM runner.
_select_column = select_column


def _run_scm(cfg: DictConfig, time_step_model: Model | None = None):
    """Run the single-column model on the column nearest to the user's lat/lon."""
    from jcm.single_column_model import SingleColumnModel

    column_cfg = cfg.run.get("column", None)
    if column_cfg is None:
        raise ValueError(
            "run.mode='scm' requires run.column.{lat_deg,lon_deg} to pick the column."
        )
    lat_deg = float(column_cfg.lat_deg)
    lon_deg = float(column_cfg.lon_deg)

    # The SCM has no dycore of its own; a delegating run reads the step from
    # the configured backend's group rather than building that backend.
    dt_seconds = resolve_effective_time_step_seconds(cfg, time_step_model)

    _reject_full_mode_only_knobs(cfg)
    # The configured grid: its vertical coordinate is the column's, and its
    # truncation chooses the resolution-dependent parameter defaults, so the
    # column runs with the parameters of the run it was taken from.
    coords = build_coords(cfg)
    physics = build_physics(cfg, coords)
    # The SCM builds no ForcingData; pass None so the config-trap check runs in
    # its scm-aware branch (it reads run.mode=scm from cfg). In scm mode the
    # gridded-surface/transient/MACv2-weight traps are gated off and a JAM run
    # gets one honest "column is emission-free" warning — see
    # ``warn_on_config_traps``. ``coords`` is still passed for symmetry with the
    # other run paths (the scm branch does not use it).
    warn_on_config_traps(cfg, physics, None, coords=coords)
    _reject_forced_flux_in_scm(cfg, physics)
    ds, states = _load_states_from_cfg(cfg, physics)
    column_states, (i_lon, i_lat, actual_lat, actual_lon) = _select_column(
        states, ds, lat_deg=lat_deg, lon_deg=lon_deg,
    )
    logger.info(
        "SCM: requested (lat=%.2f, lon=%.2f) → grid cell (i_lon=%d, i_lat=%d) "
        "at (lat=%.2f, lon=%.2f)",
        lat_deg, lon_deg, i_lon, i_lat, actual_lat, actual_lon,
    )

    scm = SingleColumnModel(
        physics=physics,
        vertical=coords.vertical,
        lat_deg=actual_lat,
        lon_deg=actual_lon,
        dt_seconds=dt_seconds,
    )
    return scm.run(column_states)


#: Fields a term may declare in ``consumed_forcing_fields()`` that are safe
#: in SCM mode: they default to a harmless zero when ``ForcingData`` leaves
#: them ``None`` (``SingleColumnModel.run``'s own ``ForcingData.zeros((1,
#: 1))`` does), unlike the forced-mode ``prescribed_*`` fields, which a
#: consuming term REQUIRES and errors without. Excluded from the blanket
#: "any consumed field blocks SCM" check below so declaring them (jax-gcm#915)
#: does not retroactively refuse every ECHAM SCM run; the SEPARATE
#: ``forcing.ocean_current`` block check (which SCM genuinely cannot reach,
#: exactly like ``prescribed_surface_flux``) still applies.
#: ``natural_aerosol`` is the same kind of field: ``Macv2NaturalAerosol``
#: passes the plumes' optics through when it is ``None``, so a single column
#: runs without a natural background rather than not at all.
_SCM_SAFE_DEFAULT_FORCING_FIELDS = frozenset({"ocean_u", "ocean_v",
                                              "natural_aerosol"})


def _reject_forced_flux_in_scm(cfg: DictConfig, physics) -> None:
    """Refuse forced surface fluxes (#301) and a coupled current (#915) on
    the SCM CLI path.

    Forced fluxes and a coupled ocean current are gridded ``ForcingData``
    inputs, which ``run.mode=scm`` never assembles: a
    ``prescribed_surface_flux`` or ``ocean_current`` block would be dropped
    silently and a consuming term would have nothing to read.
    """
    forcing_cfg = cfg.get("forcing", None)
    if forcing_cfg is not None and forcing_cfg.get(
            "prescribed_surface_flux", None) not in (None, "", "null"):
        raise ValueError(
            "forcing.prescribed_surface_flux is not supported with "
            "run.mode=scm: the single-column runner builds no ForcingData, so "
            "the prescribed fluxes would be ignored. Drive forced mode from "
            "Python (SingleColumnModel.run(..., forcing=ForcingData with the "
            "prescribed_* fields)) or run it on the full model.")
    if forcing_cfg is not None and forcing_cfg.get(
            "ocean_current", None) not in (None, "", "null"):
        raise ValueError(
            "forcing.ocean_current is not supported with run.mode=scm: the "
            "single-column runner builds no ForcingData, so the current "
            "would be ignored. Drive it from Python "
            "(SingleColumnModel.run(..., forcing=ForcingData with "
            "ocean_u/v set)) or run it on the full model.")
    consumed = set(getattr(physics, "consumed_forcing_fields", lambda: ())())
    consumed -= _SCM_SAFE_DEFAULT_FORCING_FIELDS
    if consumed:
        raise ValueError(
            f"run.mode=scm with a physics package that reads {list(consumed)} "
            "(forced mode, #301): the single-column runner builds no "
            "ForcingData to supply them. Use an interactive physics preset for "
            "the SCM CLI, or drive forced mode from Python "
            "(SingleColumnModel.run(..., forcing=...)).")


def _check_resume_mirror_revision(ckpt_path, recorded) -> None:
    """Refuse to resume on another data-mirror commit than the run used.

    The model was just rebuilt, reading its inputs at this process's commit;
    if that differs from the checkpoint's (a moved pin, a different
    ``JCM_MIRROR_REVISION``), the integration would switch its boundary
    inputs mid-run. ``JCM_ALLOW_MIRROR_REVISION_CHANGE=1`` accepts the switch,
    and the next checkpoint then records the new commit. A checkpoint without
    a record (written before it existed) is not checked.
    """
    from jcm.data import remote
    current = remote.mirror_revision()
    if recorded is None or recorded == current:
        return
    msg = (f"checkpoint {ckpt_path} was written by a run that read the data "
           f"mirror at {recorded}, but this run reads it at {current}; "
           "resuming would change the boundary inputs mid-integration.")
    if os.environ.get("JCM_ALLOW_MIRROR_REVISION_CHANGE") == "1":
        logger.warning("%s Continuing because "
                       "JCM_ALLOW_MIRROR_REVISION_CHANGE=1.", msg)
        return
    raise RuntimeError(
        f"{msg} Set {remote.REVISION_ENV}={recorded} to continue on the "
        "recorded inputs, or JCM_ALLOW_MIRROR_REVISION_CHANGE=1 to switch "
        "deliberately.")


def _load_resume_checkpoint(model, ckpt_path: str, metadata: dict) -> str | None:
    """Restore ``model`` from the newest readable checkpoint; return its path.

    The live file is tried first, then ``<ckpt_path>.prev``. ``.prev`` is
    the whole checkpoint before it, one chunk older or one
    ``run.checkpoint_every`` (or the only one, when a save was killed
    between rotating the live file away and renaming the new one in), so
    resuming from it costs that much integration, not the run. Which file
    was used is logged as a WARNING, because it is not the usual case.

    A live file that cannot be *decoded* is moved to ``<ckpt_path>.bad``: the
    next save would otherwise rotate it over the good ``.prev``, and the file
    is evidence. A readable file that does not fit this model (grid, physics,
    precision, schema) raises from :func:`jcm.checkpoint.load_checkpoint`
    unchanged — ``.prev`` comes from the same run and would be refused alike.

    Returns ``None`` when neither file exists. Raises when files exist but none
    can be decoded, since starting fresh would overwrite the run they hold.
    """
    from jcm.checkpoint import CheckpointUnreadableError, load_checkpoint

    prev_path = f"{ckpt_path}.prev"
    unreadable: list[str] = []
    for candidate in (ckpt_path, prev_path):
        if not Path(candidate).exists():
            continue
        try:
            load_checkpoint(model, candidate, metadata=metadata)
        except CheckpointUnreadableError as exc:
            logger.warning("checkpoint %s is unreadable (%s)", candidate, exc)
            unreadable.append(f"{candidate}: {exc}")
            if candidate == ckpt_path:
                os.replace(ckpt_path, f"{ckpt_path}.bad")
            continue
        if candidate != ckpt_path:
            logger.warning(
                "checkpoint %s is %s; resuming from %s, the checkpoint "
                "before it. A previous save did not complete.", ckpt_path,
                "unreadable" if unreadable else "missing", candidate)
        return candidate
    if unreadable:
        raise RuntimeError(
            f"no readable checkpoint to resume {ckpt_path}: "
            + "; ".join(unreadable) + ". Starting from the initial state "
            "would overwrite this run's outputs. Restore a good checkpoint "
            "there (an archive copy, if run.archive_ckpt_every was set), or "
            "start the run in a new directory.")
    return None


def _refuse_silent_reinitialisation(ckpt_path: str, output_prefix: str) -> None:
    """Refuse to start from the initial state over this run's own outputs.

    Reached when a checkpointed run found nothing to resume (a readable
    ``.prev`` would have been resumed). In an empty directory that is a first
    start. Next to chunk files, permanent archives or checkpoint remnants
    (``.bad`` / ``.tmp`` and the monthly-stream companions) it is a restart
    whose checkpoint is gone, and
    starting over would integrate the same days again, overwrite the chunk
    files and rotate away whatever remnant could still recover the run. A
    scheduler that re-runs the same command on failure (a Kubernetes Job with
    ``restartPolicy: OnFailure``) would repeat that silently on every retry, so
    the run stops here and names what it found.

    The remedy is the user's: put a checkpoint back, or use a new directory.
    Only a run with ``run.checkpoint_path`` is checked: without one nothing
    could have been resumed, and re-running into the same prefix is an
    ordinary overwrite.
    """
    import glob

    # The raw strings, as the writers format them: ``Path`` would drop a
    # trailing slash from an ``output_prefix`` that is a directory.
    found = sorted({
        *glob.glob(f"{glob.escape(str(ckpt_path))}.*"),
        *glob.glob(f"{glob.escape(str(output_prefix))}_day*"),
        *glob.glob(f"{glob.escape(str(output_prefix))}_monthly_*"),
    })
    if not found:
        return
    shown = ", ".join(found[:6]) + (
        f", ... ({len(found)} in total)" if len(found) > 6 else "")
    raise RuntimeError(
        f"no checkpoint at {ckpt_path}, but the earlier attempt's files are "
        f"there: {shown}. Starting from the initial state would overwrite "
        "them. To continue that run, put a checkpoint back at "
        f"{ckpt_path} (an archive *.ckpt, if run.archive_ckpt_every was "
        "set); to start a new run, point run.output_prefix and "
        "run.checkpoint_path at an empty directory, or delete these files.")


def _checkpoint_every_seconds(cfg: DictConfig) -> int:
    """Return ``run.checkpoint_every`` in whole seconds; 0 is every chunk.

    The value is in sim-days, like ``run.chunk_days``. Unset, ``null`` and 0
    all mean the checkpoint follows every healthy chunk.
    """
    import math
    import numbers

    from jcm.date import parse_duration_seconds

    every = cfg.run.get("checkpoint_every", 0)
    if every is None:
        return 0
    # ``bool`` is a ``Real``: ``true`` must not read as one day.
    if (isinstance(every, bool) or not isinstance(every, numbers.Real)
            or not math.isfinite(every) or every < 0):
        raise ValueError(
            f"run.checkpoint_every={every!r} must be a number of sim-days, "
            "0 or more (0 checkpoints after every chunk).")
    return parse_duration_seconds(every) if every > 0 else 0


def _copy_atomically(src: str, dst: str) -> None:
    """Copy ``src`` to ``dst`` so ``dst`` is never a partial archive.

    An archive is the one checkpoint nothing rotates away, so a copy cut short
    by a full disk must not leave a truncated ``.ckpt`` that looks permanent.
    """
    import shutil

    from jcm.checkpoint import atomic_open

    with open(src, "rb") as source, atomic_open(dst) as handle:
        shutil.copyfileobj(source, handle)


def _to_netcdf_with_retry(ds, path, *, max_attempts: int = 4,
                          initial_backoff: float = 1.0) -> None:
    """``ds.to_netcdf(path)``, retrying a transient permission error.

    #736: three chunked Derecho benchmark runs (August 2026) truncated mid-run
    on ``PermissionError: [Errno 13] Permission denied`` from
    ``netCDF4.Dataset.__init__`` during exactly this write, on different
    nodes and different days, with no reproducible cause found (not fixed by
    ``HDF5_USE_FILE_LOCKING=FALSE``) — transient Lustre/directory-level
    state on the scratch filesystem was the leading suspect. A single retry
    would have saved all three runs, so this retries ``max_attempts`` times
    with a doubling backoff (1, 2, 4, ... seconds) before giving up.

    Narrow on purpose: only ``PermissionError`` with ``errno`` ``EACCES`` or
    ``EPERM`` is retried (and logged each time), so a *persistent* permission
    problem (wrong ownership, a read-only mount, a quota that will never
    clear) still raises on the final attempt rather than being silently
    masked — retrying forever would turn a real misconfiguration into a
    run that hangs instead of failing loudly.
    """
    import errno
    import time

    for attempt in range(1, max_attempts + 1):
        try:
            ds.to_netcdf(path)
            return
        except PermissionError as exc:
            if exc.errno not in (errno.EACCES, errno.EPERM):
                raise
            if attempt == max_attempts:
                raise
            backoff = initial_backoff * 2 ** (attempt - 1)
            logger.warning(
                "to_netcdf(%s) raised %s on attempt %d/%d; retrying in "
                "%.0fs (#736)", path, exc, attempt, max_attempts, backoff)
            time.sleep(backoff)


@dataclasses.dataclass(frozen=True)
class _ChunkJob:
    """What one integrated chunk's host work needs, captured at its end.

    ``run_state`` is the model's state at the chunk boundary: the checkpoint
    and the monthly stream's clock are written from it, because the model
    itself has moved on to the next chunk by the time the job runs.
    """

    preds: Any
    run_state: Any
    chunk_idx: int
    elapsed_seconds: int
    cur_chunk_seconds: int
    chunk_wall: float
    total_wall: float
    days_this_invocation: float
    #: Chunk-end state for the health check when the run backend supplied one.
    boundary_state: Any = None


def _prepare_chunk_io(model, preds, run_state, *, checkpoint: bool) -> tuple:
    """Return ``(preds, run_state, boundary_state)`` for the I/O thread.

    The built-in loop's outputs go over as they are, device arrays included.
    A run backend whose device must not be used from two threads provides
    ``prepare_chunk_io`` and returns host copies (:mod:`jcm.run_backends`).
    """
    prepare = getattr(getattr(model, "last_run_backend", None),
                      "prepare_chunk_io", None)
    if prepare is None:
        return preds, run_state, None
    return prepare(model, preds, run_state, checkpoint=checkpoint)


def _apply_pressure_levels(ds, levels_hpa):
    """Convert ``ds`` onto constant pressure surfaces before it is written.

    ``run.pressure_levels`` (#258): ``levels_hpa`` is the config value, which
    is ``None``/empty when the option is off (the common case), in which
    case ``ds`` is returned untouched -- sigma output, the default, is
    unaffected either way. A ``ds`` with no ``level`` dimension at all (the
    2-D ``run.snapshot_interval`` stream) also passes through unchanged
    rather than raising :func:`jcm.analysis.to_pressure_levels`'s "no
    pressure_full" error: there is nothing in it to convert.
    """
    if not levels_hpa or "level" not in ds.dims:
        return ds
    from jcm.analysis import to_pressure_levels

    return to_pressure_levels(ds, list(levels_hpa))


def _write_observations(predictions, stem: str, params) -> list[str]:
    """Write each observer's per-``dt`` samples to ``{stem}_obs_{name}.nc``.

    Never converted to pressure levels: the samples already sit at each
    observer's own vertical target (or are whole columns in profile mode).
    Returns the paths written; none when the run had no observers.
    """
    datasets = getattr(predictions, "observation_datasets", lambda: {})()
    paths = []
    for name, obs_ds in datasets.items():
        path = f"{stem}_obs_{name}.nc"
        obs_ds.attrs.update(provenance.attrs(params))
        _to_netcdf_with_retry(obs_ds, path)
        paths.append(path)
    return paths


def run_chunked(
    cfg: DictConfig,
    chunk_days: float,
    output_prefix: str,
    model: Model | None = None,
    forcing=None,
):
    """Long-running integration broken into ``chunk_days``-day pieces.

    Each chunk is dumped to ``{output_prefix}_day{N}.nc`` and run through
    ``jcm.diagnostics.check_health``. The loop stops early on the first
    failed health check. Returns the per-chunk reports.

    When ``cfg.run.checkpoint_path`` is set, the model state and elapsed
    sim-day count are persisted after each chunk and (if a checkpoint
    exists at startup) restored before the loop begins, so a preempted run
    resumes at the chunk boundary it last reached without redoing the
    integration. ``cfg.run.checkpoint_every`` (sim-days) spaces the
    checkpoints further apart than the chunks: a resume then starts at the
    last checkpoint, re-integrates the chunks after it and rewrites their
    output files. A new
    checkpoint is written beside the old one and renamed
    over it, the old one kept as ``<checkpoint_path>.prev``; a resume falls
    back to ``.prev`` when the live file is missing or undecodable. When no
    checkpoint can be resumed but the directory already holds the run's chunk
    files or checkpoint remnants, the run raises ``RuntimeError`` rather than
    overwrite them. See :mod:`jcm.checkpoint`,
    ``docs/source/design/checkpoint_compatibility.md`` and issues #128, #1006.
    """
    import time

    from jcm.diagnostics import (
        aerosol_budget_report,
        check_health,
        print_report,
    )

    if model is None:
        model = build_model(cfg)
    if forcing is None:
        forcing = build_forcing(cfg, model.coords, dycore=getattr(model, "dycore", None))

    from jcm.date import parse_duration_seconds
    from jcm.forcing import _host_epoch_seconds
    from jcm.nudging import window_forcing

    # All scheduling is in exact integer seconds of the model clock; days are
    # derived only for file names and reports. The save interval is handed to
    # the model as configured (it parses it exactly) after an eager check.
    save_interval = cfg.run.save_interval
    save_seconds = parse_duration_seconds(save_interval)
    total_seconds = _configured_total_seconds(cfg, model.start_time)
    chunk_seconds = parse_duration_seconds(chunk_days)
    # Opt-in, HOST-ONLY progress bar (#320), off by default; see
    # jcm.progress for why nothing reports from inside the jitted
    # integration. Ticked once per completed chunk below -- the finest
    # grain a chunked run reports at.
    progress_bar = bool(cfg.run.get("progress_bar", False))

    def _elapsed_seconds():
        elapsed = model.run_state.time - model.start_time
        return int(elapsed.days) * 86400 + int(elapsed.seconds)

    ckpt_path = cfg.run.get("checkpoint_path", None)
    # Validated here, before any integration, like the schedule checks below.
    checkpoint_every_seconds = _checkpoint_every_seconds(cfg)

    # #1145: configurable health-gate ceilings, following the same
    # ``cfg.run.get(..., <default>)`` pattern as ``bail_on_unhealthy`` above.
    # ``jcm/config/run/default.yaml`` is the schema (every run group inherits
    # it), so a run that overrides neither key still gets ``check_health``'s
    # own defaults via ``.get`` on the nested mapping.
    health_cfg = cfg.run.get("health", {})
    max_wind_speed = health_cfg.get("max_wind_speed", 250.0)
    max_temperature = health_cfg.get("max_temperature", 400.0)
    max_q_gkg = health_cfg.get("max_q_gkg", 100.0)

    # Constant pressure-surface output (#258): applied to each dataset right
    # before it is written (chunk/monthly/snapshot files below), never to
    # the ``ds`` the health check or the monthly accumulator consume -- the
    # accumulator's own duration-weighted NaN handling is correct either
    # way, but the health check's NaN scan must stay reading the sigma
    # grid's own missing-ness, not a sub-surface mask this option introduces
    # on purpose.
    pressure_levels_hpa = cfg.run.get("pressure_levels", None)
    if pressure_levels_hpa:
        # Validated here too (not only inside to_pressure_levels, which
        # runs no earlier than the first chunk's write): a typo (a
        # negative or repeated pressure, a stray NaN) must fail before any
        # integration, the same promise every other #903/#258 schedule
        # check in this function makes.
        from jcm.analysis import validate_pressure_levels

        validate_pressure_levels(pressure_levels_hpa)

    # Streaming calendar-month means (#901): every chunk's interval means feed
    # one MonthlyMeanAccumulator; each month is written when the first
    # interval of the next month arrives, so the files do not depend on the
    # chunk length. The pending month is persisted with the checkpoint.
    monthly = bool(cfg.run.get("monthly_means", False))
    save_chunks = bool(cfg.run.get("save_chunks", True))
    if not (monthly or save_chunks):
        raise ValueError(
            "run.save_chunks=false with run.monthly_means=false: the run would "
            "produce no output. Set run.save_chunks=true or "
            "run.monthly_means=true.")
    accumulator = None
    monthly_schedule = None
    if monthly:
        from jcm.temporal_aggregation import MonthlyMeanAccumulator

        # #903: a schedule of sub-runs (the configured save_interval for most
        # of each month, a single-interval "edge" sub-run wherever a regular
        # interval would otherwise cross a midnight/month/run-end boundary),
        # not a single fixed save_interval for the whole run -- see
        # `check_monthly_schedule` and `jcm.temporal_aggregation.
        # schedule_monthly_segments`. Built (and validated) before any
        # integration, so an unreachable edge is refused up front.
        monthly_schedule = check_monthly_schedule(
            cfg, model, chunk_seconds, total_seconds)
        accumulator = MonthlyMeanAccumulator()

    # Which variables are written (``run.output_keep`` / ``run.output_drop``).
    # ``out_selection`` is what reaches the files. ``model_selection`` is what
    # the model computes: the same, plus the variables this loop reads back
    # from each chunk's Dataset (the health gate, the budget report, the
    # pressure-level conversion), so a user's choice can never blind the gate.
    # Those are stripped again before anything is written (``process_chunk``).
    out_selection, model_selection = _chunk_output_selections(cfg, model)

    reports: list[dict] = []
    elapsed_seconds = 0
    elapsed_sim_days = 0.0
    total_wall = 0.0
    resumed_from_ckpt = False

    ckpt_meta: dict = {}
    restored_from = None
    if ckpt_path and any(Path(f).exists()
                         for f in (ckpt_path, f"{ckpt_path}.prev")):
        # Build state templates without integrating so flax.serialization
        # has pytrees of the right shape and dtype to deserialize against.
        # Mirrors the init-kind branching of the fresh-start path below;
        # the template values are immediately overwritten by the
        # checkpoint's contents.
        # ``bootstrap_state`` populates both ``dycore_state`` and the
        # physics carry (eagerly), which ``load_checkpoint`` needs as
        # deserialization templates; their values are immediately overwritten
        # by the checkpoint's contents, so the init-kind only decides the
        # template's pytree structure.
        if cfg.init.kind == "jw":
            model.bootstrap_state(jw_state(model, rh=float(cfg.init.get("rh", 0.6))))
        elif cfg.init.kind == "balanced_isothermal":
            model.bootstrap_state(balanced_isothermal_state(model))
        else:
            model.bootstrap_state()

        restored_from = _load_resume_checkpoint(model, ckpt_path, ckpt_meta)
    if ckpt_path and restored_from is None:
        _refuse_silent_reinitialisation(ckpt_path, output_prefix)
    if restored_from is not None:
        # Refuse a mirror-revision switch before touching the monthly state:
        # a resume that is refused must not complete a ``.monthly.new``
        # promotion on its way out.
        _check_resume_mirror_revision(
            restored_from, ckpt_meta.get("data_mirror_revision"))
        if accumulator is not None:
            accumulator = _restore_monthly_stream(ckpt_path, model)
        # The restored exact clock, not the float elapsed_days record.
        elapsed_seconds = _elapsed_seconds()
        elapsed_sim_days = elapsed_seconds / 86400.0
        resumed_from_ckpt = True
        print(
            f"Resumed from checkpoint {restored_from} at sim-day "
            f"{elapsed_sim_days:.1f}"
        )

    chunk_idx = elapsed_seconds // chunk_seconds
    started_at_days = elapsed_sim_days
    bailed = False
    last_params = last_facts = None
    # The model clock of the newest checkpoint on disk (the run's start
    # when there is none), and whether there is one. Only the I/O thread
    # changes them.
    last_ckpt_seconds = elapsed_seconds
    have_ckpt = resumed_from_ckpt
    # Host-side display count; purely cosmetic (the loop below stops on
    # ``elapsed_seconds``, not on this), so an off-by-one from an
    # already-partial final chunk only affects the bar's "of N" label.
    import math

    n_chunks_remaining = math.ceil(
        (total_seconds - elapsed_seconds) / chunk_seconds)

    # One probe of the code per run: what the process has loaded cannot change
    # under it, and each probe is several git subprocesses per library.
    @provenance.code_probe_cache({})
    def process_chunk(job: _ChunkJob) -> bool:
        """Do one integrated chunk's host work; return True to stop the run."""
        nonlocal last_facts
        last_facts = getattr(job.preds, "run_facts", None)
        with provenance.result_facts(last_facts):
            return _process_chunk(job)

    def _process_chunk(job: _ChunkJob) -> bool:
        """Write, check and checkpoint one chunk; see :func:`process_chunk`.

        Runs on the I/O thread, one chunk at a time and in chunk order, so
        the monthly stream, the reports and the checkpoint sequence advance
        exactly as in a serial loop. It reads only what ``job`` captured at
        the chunk boundary (never the model's live state, which by then is
        the next chunk's).
        """
        nonlocal last_params, last_ckpt_seconds, have_ckpt
        host_t0 = time.perf_counter()
        elapsed_sim_days = job.elapsed_seconds / 86400.0
        # ``ds_full`` holds what the model computed; the gate and the budget
        # report read it, and ``ds`` is the selection that is written.
        # One device-to-host transfer for the whole chunk, before anything is
        # laid out. Everything below reads the chunk's fields while the next
        # chunk holds the device, and fetched one variable at a time each
        # read queued behind that integration.
        ds_full = job.preds.on_host().to_xarray()
        ds = out_selection.filter_dataset(ds_full)
        # Feed the monthly stream before provenance attrs (which carry the
        # per-chunk wall time) are stamped on the chunk dataset.
        closed_months = (accumulator.update(_monthly_input(ds))
                         if accumulator is not None else None)
        # Codex review finding (#903/#258): ``job.chunk_idx`` alone is a
        # stale proxy for "this is the run's bootstrap interval" once
        # chunks are not all ``chunk_seconds`` long -- a monthly schedule's
        # leading edge can be shorter, so resuming right after it lands
        # ``elapsed_seconds // chunk_seconds == 0`` for the next (body)
        # interval too. The actual condition the emission-wind exemption
        # (``jcm.diagnostics.check_health``) needs is whether THIS
        # interval's own start is the run's absolute time zero.
        is_bootstrap_chunk = (
            job.elapsed_seconds - job.cur_chunk_seconds) == 0
        # Codex review finding (#1145): under ``run.output_averages=true``
        # ``ds`` is the chunk's INTERVAL MEAN, which can hide an
        # instantaneous blowup entirely (alternating-sign winds average
        # toward zero; a transient temperature spike is smoothed) --
        # exactly the failure mode the wind/temperature ceilings exist to
        # catch. ``job.run_state`` is the model's own state at the chunk
        # boundary (never averaged); converting it to the gridpoint
        # ``PhysicsState`` every other check already reads lets
        # ``check_health`` evaluate every extreme-value field on that
        # instant instead. ``getattr``/``hasattr`` guard a bare mock
        # ``model``/``run_state`` (this module's own unit tests), which
        # have no ``dycore``/``dynamics`` to convert; a real run always
        # has both.
        dycore = getattr(model, "dycore", None)
        boundary_state = job.boundary_state
        if (boundary_state is None and dycore is not None
                and hasattr(job.run_state, "dynamics")):
            boundary_state = dycore.to_physics_state(job.run_state.dynamics)
        ok, report = check_health(ds_full, job.chunk_idx, elapsed_sim_days,
                                  is_bootstrap_chunk=is_bootstrap_chunk,
                                  max_wind_speed=max_wind_speed,
                                  max_temperature=max_temperature,
                                  max_q_gkg=max_q_gkg,
                                  boundary_state=boundary_state)
        report["wall_seconds"] = job.chunk_wall
        reports.append(report)
        print_report(report)

        # #713: one greppable aerosol-budget line per species per chunk. The
        # rounding floor depends on the timestep, so use the same effective
        # value that advanced this model (including delegated backends).
        # This diagnostic describes the run that just completed, so the
        # model's actual timestep is authoritative even when a caller passes
        # a separately assembled cfg with a conflicting explicit value.
        dt_seconds = float(model.dt_si.m)
        for _line in aerosol_budget_report(ds_full, dt_seconds):
            print(_line)

        # ``:.12g`` (not the default 6-significant-digit ``:g``): past
        # ~1000 sim-days, plain ``:g`` cannot distinguish a whole chunk
        # boundary from one a #903 trailing edge away (e.g. 1000 vs.
        # 1000 + one model step in days), so one chunk's file and sidecar
        # would silently overwrite the one before it (Codex review
        # finding). 12 significant digits is enough day-fraction
        # resolution for any realistic model timestep over any realistic
        # run length, while every whole/short-decimal day this already
        # produced (``_day30.nc``, ``_day0.5.nc``) is unchanged -- ``g``
        # formatting drops the extra digits again where they are zero.
        nc_path = f"{output_prefix}_day{elapsed_sim_days:.12g}.nc"
        # The parameters ride on the predictions object, not the module
        # registry, so the record belongs to the model that produced THIS
        # chunk; pass them to both calls or the sidecar's run_hash will not
        # match the one in the attributes.
        params = last_params = getattr(job.preds, "params", None)
        if save_chunks:
            ds.attrs.update(provenance.attrs(params))
            ds.attrs["jcm_prov_chunk_wall_seconds"] = round(job.chunk_wall, 1)
            _to_netcdf_with_retry(
                _apply_pressure_levels(ds, pressure_levels_hpa), nc_path)
            provenance.write_sidecar(nc_path, params)
            print(f"  Saved {nc_path}")
        _write_monthly(closed_months, output_prefix, params, pressure_levels_hpa)
        snap_ds = getattr(job.preds, "snapshot_dataset", lambda: None)()
        if snap_ds is not None:
            snap_path = (f"{output_prefix}_day{elapsed_sim_days:.12g}"
                         "_snapshots.nc")
            snap_ds.attrs.update(provenance.attrs(params))
            _to_netcdf_with_retry(
                _apply_pressure_levels(snap_ds, pressure_levels_hpa),
                snap_path)
            print(f"  Saved {snap_path}")
        for obs_path in _write_observations(
                job.preds, f"{output_prefix}_day{elapsed_sim_days:.12g}",
                params):
            print(f"  Saved {obs_path}")

        # Checkpoint only after a PASSING health check, keeping the previous
        # checkpoint as ``.prev``: an unhealthy chunk must not overwrite the
        # only restartable state (with save-interval-averaged outputs the
        # netCDFs cannot reconstruct one — the first ne30 campaign lost a
        # 120-day run to exactly this ordering). ``archive_ckpt_every`` (days,
        # 0 = off) additionally keeps permanent copies so a later experiment
        # can restart from before a slowly-developing failure, not just from
        # the last two chunk boundaries.
        #
        # ``checkpoint_every`` (sim-days, 0 = every chunk) spaces the
        # checkpoints out: one is due at the first healthy chunk boundary
        # past each multiple of it on the model clock, and always at the
        # run's last chunk, so a finished run leaves its end state. Counted
        # from the last checkpoint rather than the last chunk, so a multiple
        # crossed by an unhealthy chunk is made up at the next healthy one.
        # A fresh start also checkpoints its first healthy chunk whatever
        # the cadence: until a checkpoint exists, a relaunch finds this
        # run's chunk files with nothing to resume and is refused
        # (``_refuse_silent_reinitialisation``), and that window must stay
        # one chunk long, not one cadence.
        # Between checkpoints the outputs run ahead of the restart state,
        # exactly as they do past an unhealthy chunk with
        # ``bail_on_unhealthy=false``: a resume re-integrates from the
        # checkpoint and rewrites them.
        ckpt_due = (
            checkpoint_every_seconds <= 0
            or not have_ckpt
            or job.elapsed_seconds >= total_seconds
            or (job.elapsed_seconds // checkpoint_every_seconds
                > last_ckpt_seconds // checkpoint_every_seconds))
        if ckpt_path and ok and ckpt_due:
            from jcm.checkpoint import save_checkpoint

            if accumulator is not None:
                # Staged as ``.monthly.new`` BEFORE the checkpoint and promoted
                # only after it: until the new checkpoint is committed the
                # state matching the old one is never overwritten, so any
                # number of kills leaves one of ``.monthly`` / ``.monthly.new``
                # at the checkpoint's instant.
                _save_monthly_stream(accumulator, ckpt_path, job.run_state)
            # The previous checkpoint becomes ``.prev`` only once the new one
            # is completely written, so a failed save (quota, full disk, a
            # kill) leaves a resumable run; see ``atomic_open``.
            save_checkpoint(model, ckpt_path, keep_previous=True,
                            run_state=job.run_state)
            if accumulator is not None:
                _commit_monthly_stream(ckpt_path)
            print(f"  Saved checkpoint to {ckpt_path}")
            archive_every = float(cfg.run.get("archive_ckpt_every", 0.0) or 0.0)
            # Archive at the first checkpoint past each interval multiple,
            # so the cadence need not divide chunk_days (30-day chunks with
            # archive_ckpt_every=100 archive at days 120, 210, 300, ...). The
            # multiple is looked for since the previous checkpoint, which is
            # the previous chunk unless ``checkpoint_every`` or an unhealthy
            # chunk left a gap. The relative tolerance keeps a fractional
            # cadence on schedule:
            # elapsed accumulates by summing chunks, so a nominal 0.9 arrives
            # as 0.8999999999999999 and would otherwise slip a whole chunk.
            tol = 1e-6 * archive_every
            previous_days = last_ckpt_seconds / 86400.0
            last_ckpt_seconds = job.elapsed_seconds
            have_ckpt = True
            if archive_every > 0 and (
                int((elapsed_sim_days + tol) // archive_every)
                > int((previous_days + tol) // archive_every)
            ):
                # ``:.12g`` keeps whole-day archives named ``_day30`` while
                # giving sub-day cadences a distinct name instead of
                # colliding on the truncated day: plain ``:g`` (6
                # significant digits) collides past ~1000 days, where a
                # #903 trailing edge a fraction of a day long can round to
                # the same integer as the chunk before it (Codex review
                # finding).
                day = f"{elapsed_sim_days:.12g}".replace(".", "p")
                archive = f"{output_prefix}_day{day}.ckpt"
                _copy_atomically(ckpt_path, archive)
                if accumulator is not None:
                    _copy_atomically(f"{ckpt_path}.monthly",
                                     f"{archive}.monthly")
                print(f"  Archived checkpoint {archive}")
        elif ckpt_path and ok:
            print("  Checkpoint not due (run.checkpoint_every="
                  f"{cfg.run.get('checkpoint_every')}); last at sim-day "
                  f"{last_ckpt_seconds / 86400.0:.12g}")
        elif ckpt_path:
            print("  Checkpoint NOT updated (unhealthy chunk) — restart from "
                  f"{ckpt_path}")

        if not ok:
            # Honour ``run.bail_on_unhealthy`` (default True). The full-year
            # T63L47 ECHAM-1M run hits a single-column q-max excursion at
            # day 30 that doesn't propagate globally — bailing on the first
            # such excursion truncates a usable year of climatology to a
            # single chunk. With the flag set to False, log a warning and
            # keep going so we still get the rest of the integration.
            bail = bool(cfg.run.get("bail_on_unhealthy", True))
            msg = (
                f"\n*** atmosphere unhealthy at "
                f"day {elapsed_sim_days:.0f}: {report.get('reasons', [])} ***"
            )
            if bail:
                print(msg + "\nSTOPPING.")
                return True
            print(msg + "\nContinuing (bail_on_unhealthy=False).")

        # Throughput is reported over the post-resume window so the
        # number reflects the run actually happening on this host. The
        # walls are the integration's alone; this host work overlaps the
        # next chunk's integration and is reported on its own line.
        if job.total_wall > 0:
            sdph = job.days_this_invocation / (job.total_wall / 3600)
            print(
                f"  Wall: {job.chunk_wall:.1f}s this chunk, "
                f"{job.total_wall:.0f}s total ({sdph:.0f} sim days/hr)"
            )
        print(f"  Host: {time.perf_counter() - host_t0:.1f}s output and "
              "checkpoint work for this chunk")
        return False

    # One worker: chunks' host work must stay in order (the monthly stream
    # and the checkpoint sequence are sequential), and it is the overlap
    # with the device, not parallelism among chunks, that removes it from
    # the critical path. See ``docs/source/design/chunked_run_io_overlap.md``.
    from concurrent.futures import ThreadPoolExecutor

    with _progress.bar(n_chunks_remaining, desc="jcm chunks",
                       enabled=progress_bar) as chunk_bar:
        io_pool = ThreadPoolExecutor(max_workers=1,
                                     thread_name_prefix="jcm-chunk-io")
        pending = None
        try:
            while elapsed_seconds < total_seconds:
                if monthly_schedule is not None:
                    cur_chunk_seconds, cur_save_seconds = _next_monthly_call(
                        monthly_schedule, elapsed_seconds, chunk_seconds,
                        total_seconds, save_seconds)
                    cur_save_interval = f"{cur_save_seconds} seconds"
                else:
                    cur_chunk_seconds = min(chunk_seconds,
                                            total_seconds - elapsed_seconds)
                    cur_save_interval = save_interval
                cur_chunk = f"{cur_chunk_seconds} seconds"
                # Only the nudging samples (and the samples of a sub-weekly
                # emission stream) that bracket this chunk go to the device;
                # one window length for every chunk keeps the compiled
                # program shared.
                chunk_forcing = window_forcing(
                    forcing,
                    int(_host_epoch_seconds(model.start_time)) + elapsed_seconds,
                    max(chunk_seconds, cur_chunk_seconds))

                t0 = time.perf_counter()
                first_fresh_chunk = chunk_idx == 0 and not resumed_from_ckpt
                if first_fresh_chunk:
                    # First fresh chunk: bootstrap from the configured initial state
                    # and integrate. ``model.run`` = bootstrap_state + resume, so the
                    # cross-step physics carry is built exactly as the plain
                    # (isothermal) path's ``model.run`` does. ``init=era5`` must be
                    # handled here too: the chunked dispatch returns before
                    # ``_run_full``'s init ladder runs.
                    # from_state warm starts thread the donor's physics carry into
                    # the first chunk's ``run``; all other inits build a fresh carry.
                    initial_physics_state = None
                    if cfg.init.kind == "jw":
                        initial_state = jw_state(model, rh=float(cfg.init.get("rh", 0.6)))
                    elif cfg.init.kind == "balanced_isothermal":
                        initial_state = balanced_isothermal_state(model)
                    elif cfg.init.kind == "era5":
                        initial_state = _state_from_era5(model, cfg)
                    elif cfg.init.kind == "from_state":
                        initial_state, initial_physics_state = _state_from_file(model, cfg)
                    else:
                        initial_state = None
                    # progress=False here, always: this chunk's own
                    # per-chunk tick (chunk_bar.update(1) below, host-only
                    # per jcm.progress) already reports exactly this
                    # granularity, so a second, nested "0/1 -> 1/1" bar
                    # from model.run itself would be pure visual noise on
                    # top of it, not a finer-grained report (#320 — there
                    # is no per-saved-interval reporting left to show).
                    preds = model.run(
                        initial_state=initial_state,
                        initial_physics_state=initial_physics_state,
                        forcing=chunk_forcing,
                        save_interval=cur_save_interval,
                        total_time=cur_chunk,
                        output_averages=cfg.run.output_averages,
                        snapshot_interval=cfg.run.get("snapshot_interval"),
                        snapshot_variables=tuple(
                            cfg.run.get("snapshot_variables") or ()),
                        output_keep=model_selection.keep,
                        output_drop=model_selection.drop,
                        progress=False,
                    )
                else:
                    preds = model.resume(
                        forcing=chunk_forcing,
                        save_interval=cur_save_interval,
                        total_time=cur_chunk,
                        output_averages=cfg.run.output_averages,
                        snapshot_interval=cfg.run.get("snapshot_interval"),
                        snapshot_variables=tuple(
                            cfg.run.get("snapshot_variables") or ()),
                        output_keep=model_selection.keep,
                        output_drop=model_selection.drop,
                        progress=False,
                    )

                jax.tree_util.tree_map(
                    lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
                    preds._predictions,
                )
                chunk_wall = time.perf_counter() - t0
                total_wall += chunk_wall
                elapsed_seconds = _elapsed_seconds()
                elapsed_sim_days = elapsed_seconds / 86400.0

                # This chunk's host work (output conversion, health check, netCDF and
                # checkpoint writes) runs on the I/O thread while the next chunk
                # integrates; only the previous chunk's job is waited for here, so it
                # finishes, in order, before this one is queued. An unhealthy previous
                # chunk with ``bail_on_unhealthy`` therefore stops the run one chunk
                # later than a serial loop would, and the chunk integrated meanwhile
                # is discarded unwritten — its checkpoint and outputs never exist.
                if pending is not None and pending.result():
                    bailed = True
                    pending = None
                    break
                io_preds, io_run_state, boundary_state = _prepare_chunk_io(
                    model, preds, model.run_state, checkpoint=bool(ckpt_path))
                job = _ChunkJob(
                    preds=io_preds, run_state=io_run_state, chunk_idx=chunk_idx,
                    elapsed_seconds=elapsed_seconds,
                    cur_chunk_seconds=cur_chunk_seconds, chunk_wall=chunk_wall,
                    total_wall=total_wall,
                    days_this_invocation=elapsed_sim_days - started_at_days,
                    boundary_state=boundary_state)
                pending = io_pool.submit(process_chunk, job)
                # The I/O thread is now the chunk's only holder, so its fields
                # are freed when its host work ends, not a chunk later.
                del preds, io_preds, io_run_state, boundary_state, job
                chunk_idx += 1
                chunk_bar.update(1)

            if pending is not None and pending.result():
                bailed = True
        finally:
            # A failure in the integration still lets the queued job (a healthy
            # chunk's outputs and checkpoint) finish before the error propagates.
            io_pool.shutdown(wait=True)

    # The run reached its end: flush the pending (possibly partial) month.
    # Not after a bail — that month's remainder was never integrated.
    if accumulator is not None and not bailed and elapsed_seconds >= total_seconds:
        final = accumulator.finish()
        if last_params is None:
            # Resumed at the final checkpoint: no chunk ran. The checkpoint is
            # saved before this flush, so its restored stream still holds the
            # final month, which the previous attempt has usually written
            # already — from the same trajectory, so leave that file and its
            # sidecar alone rather than re-stamp them. It is written here
            # only when the previous attempt died before writing it. No
            # chunk has traced the model's parameters, so read them from the
            # built physics, as the trace does (a resumed run rebuilds the
            # same physics from the same config).
            final = _unwritten_months(final, output_prefix)
            last_params = _built_params(model)
        with provenance.result_facts(last_facts):
            _write_monthly(final, output_prefix, last_params,
                           pressure_levels_hpa)

    return reports


def _chunk_output_selections(cfg: DictConfig, model):
    """Return the written and the computed output selections of a chunked run.

    Returns ``(written, computed)``. Both are the default selection, with no
    model call at all, unless ``run.output_keep`` / ``run.output_drop`` is
    set. Otherwise the names are validated against the model's output
    variables here, before any integration, and ``computed`` additionally
    holds the variables the loop reads between chunks
    (:func:`jcm.diagnostics.runner_read_fields`) that exist in this model.

    The written selection is :func:`written_output_selection`'s, which is
    where ``run.pressure_levels`` keeps ``pressure_full``.
    """
    from jcm.diagnostics import runner_read_fields

    written = written_output_selection(cfg)
    if written.is_default:
        return written, written
    available = model.output_variable_names()
    _output_selection_from_cfg(cfg).validate(available)
    read_back = runner_read_fields(
        available, dynamics_needed=getattr(model, "dycore", None) is None)
    return written, written.requiring(sorted(read_back & set(available)))


def check_monthly_schedule(cfg: DictConfig, model, chunk_seconds: int,
                           total_seconds: int
                           ) -> list[temporal_aggregation.MonthlySegment]:
    """Build (and validate) the ``run.monthly_means`` schedule for one run.

    A fixed ``save_interval`` for the whole run, from an arbitrary
    ``start_time``, will eventually produce an interval that straddles a
    month boundary (a non-midnight start, or a ``save_interval`` that does
    not tile every month, e.g. 5 days). Rather than require the caller to
    pre-segment the run by hand (the pre-#903 behaviour), this returns a
    schedule of sub-runs -- see
    ``jcm.temporal_aggregation.schedule_monthly_segments`` for the actual
    construction (the "Python helper" of #903, also usable without the
    chunked runner) -- that ``run_chunked``'s loop (via
    ``_next_monthly_call``) integrates in place of one uniform
    ``save_interval``. Every edge sub-run's duration must be reachable in
    whole model steps; the schedule builder raises before anything is
    integrated if not (e.g. a 7-minute timestep against an off-grid month
    edge).

    ``chunk_seconds`` must still be a whole multiple of ``save_interval``:
    chunk boundaries are also health-check/checkpoint boundaries, and
    splitting a *body* segment there (independently of month edges) relies
    on that, same as before #903.

    ``run.snapshot_interval``/``run.snapshot_variables`` (#586), when both
    are set, must also divide every *edge* segment's one-off duration: an
    edge is integrated with ``save_interval`` equal to its own duration
    (one output interval), and ``Model.run``/``resume`` require the
    snapshot stride to divide the number of inner steps per save interval.
    The configured ``snapshot_interval`` is built to divide the *regular*
    ``save_interval``; nothing otherwise guarantees it also divides a
    shorter edge, so that is checked here too, up front.

    Takes ``model`` rather than a bare ``start_time``/``dt_seconds`` pair so
    the cheap config-only checks below (``output_averages``, the
    chunk/save ratio) raise before anything touches the model's timestep --
    ``jcm.runners_test`` exercises those with a bare stand-in model that has
    no ``dt_si``.
    """
    from jcm.date import parse_duration_seconds

    if not cfg.run.get("output_averages", False):
        raise ValueError("run.monthly_means=true needs run.output_averages=true "
                         "(monthly means are built from interval means).")
    save = parse_duration_seconds(cfg.run.save_interval)
    if chunk_seconds % save:
        raise ValueError(
            "run.monthly_means=true needs run.chunk_days to be a whole "
            f"multiples of run.save_interval ({save} s), so every "
            "chunk continues the same interval grid.")
    schedule = temporal_aggregation.schedule_monthly_segments(
        model.start_time, save, total_seconds, int(model.dt_si.m))

    snapshot_interval = cfg.run.get("snapshot_interval", None)
    if snapshot_interval is not None and cfg.run.get("snapshot_variables", None):
        snap_seconds = parse_duration_seconds(snapshot_interval)
        bad = [segment for segment in schedule
              if segment.is_edge and segment.duration_seconds % snap_seconds]
        if bad:
            segment = bad[0]
            start = segment.offset_seconds
            raise ValueError(
                "run.monthly_means=true: run.snapshot_interval "
                f"({snap_seconds} s) does not divide the edge interval "
                f"[{start}, {start + segment.duration_seconds}) s that "
                f"#903's schedule needs ({segment.duration_seconds} s, "
                "shorter than the regular run.save_interval it divides); "
                "choose a start_time/save_interval whose edges are all "
                "multiples of the snapshot interval, or "
                "run.snapshot_variables=[] to disable snapshots.")
    return schedule


def _next_monthly_call(schedule: list[temporal_aggregation.MonthlySegment],
                       elapsed_seconds: int, chunk_seconds: int,
                       total_seconds: int, save_seconds: int
                       ) -> tuple[int, int]:
    """Return ``(cur_chunk_seconds, cur_save_interval_seconds)`` for the next
    ``model.run``/``model.resume`` call under a #903 monthly schedule.

    Consecutive body segments (e.g. two months that both happen to tile
    exactly under the configured ``save_interval``, so the schedule needs no
    edge between them) are one continuous region here, not a forced split:
    they share ``save_seconds`` and, by construction, each is itself a whole
    multiple of it, so a single model call spanning both produces exactly
    the same per-interval grid as running them separately would -- forcing
    a restart at every silent month boundary would needlessly multiply
    compilations and fragment ``run.chunk_days``'s own per-chunk files
    (``_dayN.nc``) at points the health-check/checkpoint cadence never
    asked for. Only the next *edge* segment -- a leading/month-boundary/
    trailing stub that is itself exactly one output interval -- or the
    run's end stops a body region; ``chunk_seconds`` still subdivides it for
    the regular health-check/checkpoint cadence. An edge segment, once
    reached, is always integrated whole in its own call: it already IS the
    one interval it needs to produce.

    ``elapsed_seconds`` must itself land exactly on this schedule -- an
    edge's own start, or a ``save_seconds`` multiple from the body segment
    containing it -- which a resume is not guaranteed to do if the
    checkpoint's run used a *different* ``run.total_time``/``run.end_time``
    than this invocation: #903's schedule is a function of the whole run's
    length (an edge can close out a month earlier or later depending on
    where the run was always going to end), so a restored clock that was a
    valid stopping point under one length can land mid-body-segment,
    off the ``save_seconds`` grid, under another. That is rejected here
    (before integrating this call) rather than passed through as a
    ``total_time``/``save_interval`` pair ``Model.resume`` would also
    reject, just less legibly and not necessarily before the first chunk of
    *this* invocation has already run.
    """
    for segment in schedule:
        if segment.is_edge and segment.offset_seconds == elapsed_seconds:
            return segment.duration_seconds, segment.save_interval_seconds
    body = next((segment for segment in schedule if not segment.is_edge
                and segment.offset_seconds <= elapsed_seconds
                < segment.offset_seconds + segment.duration_seconds), None)
    if body is None or (elapsed_seconds - body.offset_seconds) % save_seconds:
        raise ValueError(
            f"run.monthly_means=true: the restored clock (elapsed "
            f"{elapsed_seconds} s) does not land on the monthly schedule "
            f"built for this run (run.total_time resolving to "
            f"{total_seconds} s, run.save_interval {save_seconds} s). "
            "Resuming a monthly-means checkpoint with a different "
            "run.total_time/run.end_time than produced it can misalign "
            "the output grid; resume with the length that was configured "
            "when the checkpoint was written, or start a fresh run for "
            "the new length.")
    next_stop = min(
        [total_seconds] + [segment.offset_seconds for segment in schedule
                           if segment.is_edge
                           and segment.offset_seconds > elapsed_seconds])
    cur = min(chunk_seconds, next_stop - elapsed_seconds)
    return cur, save_seconds


def _monthly_input(ds):
    """Select the chunk's interval means as the monthly accumulator consumes them.

    Only ``time: mean`` fields (plus the bounds) are averaged; dataset attrs
    are dropped so per-chunk provenance cannot make chunks look different.
    """
    from jcm.temporal_aggregation import time_cell_operations

    bounds = ds["time"].attrs.get("bounds", "time_bounds")
    keep = [name for name, var in ds.data_vars.items()
            if name == bounds or "time" not in var.dims
            or time_cell_operations(var.attrs.get("cell_methods", ""))
            == {"mean"}]
    import numpy as np

    # The shallow copy has its own Variable objects (sharing the data), so
    # the buffers swapped in below do not reach ``ds``.
    out = ds[keep].copy(deep=False)
    # The accumulator's float64 sums (and a restart's bit-identity) need
    # plain NumPy buffers: on a JAX array ``astype(float64)`` is silently
    # float32 when x64 is off. The chunk loop fetches a chunk to the host
    # before converting it, so its Dataset is NumPy already; one built from
    # device arrays (``ModelPredictions.to_xarray`` without ``on_host``) is
    # not. Any device arrays are fetched together and set on their Variables
    # directly. Assigning them through the Dataset one name at a time
    # re-merges every variable on each assignment, which is quadratic in the
    # variable count, and transfers them one by one.
    variables = [var for name, var in out.variables.items()
                 if name not in out.indexes
                 and not isinstance(var.data, np.ndarray)]
    for var, data in zip(variables,
                         jax.device_get([var.data for var in variables])):
        var.data = np.asarray(data)
    out.attrs = {}
    return out


def _write_monthly(months, output_prefix: str, params,
                   pressure_levels_hpa=None) -> list[str]:
    """Write each month of ``months`` to ``{prefix}_monthly_YYYY-MM.nc``.

    ``pressure_levels_hpa`` (#258) is applied to each month's own mean
    fields and its own mean ``pressure_full`` -- the same "convert whatever
    is about to be written, using its own column pressures" rule as every
    other call site, here applied to a time-mean rather than an
    instantaneous/interval-mean dataset. This inherits, rather than
    resolves, the pre-existing open question of averaging order for
    nonlinearly-derived quantities (noted where the monthly accumulator
    itself is documented); #258 does not need to decide that to add the
    option.
    """
    if months is None:
        return []
    paths = []
    for i in range(months.sizes["time"]):
        month = months.isel(time=[i])
        bounds = month["time"].attrs.get("bounds", "time_bounds")
        path = _monthly_path(month, output_prefix)
        # The means are float64 (the stream accumulates in float64). A source
        # variable's file encoding can ride along through the arithmetic and
        # would narrow them on write; a month re-emitted from a restored
        # stream has none. Drop it so every path writes the same file.
        for name in month.data_vars:
            if name != bounds and month[name].dtype.kind == "f":
                month[name].encoding = {}
        month.attrs.update(provenance.attrs(params))
        _to_netcdf_with_retry(
            _apply_pressure_levels(month, pressure_levels_hpa), path)
        provenance.write_sidecar(path, params)
        print(f"  Saved {path} (coverage "
              f"{float(month['time_coverage_fraction'].values[0]):.3f})")
        paths.append(path)
    return paths


def _monthly_path(month, output_prefix: str) -> str:
    """Return the file a one-month dataset is written to."""
    import numpy as np

    bounds = month["time"].attrs.get("bounds", "time_bounds")
    label = np.datetime_as_string(month[bounds].values[0, 0], unit="M")
    return f"{output_prefix}_monthly_{label}.nc"


def _unwritten_months(months, output_prefix: str):
    """Drop the months whose file already exists with the same ``time_bounds``.

    A file that cannot be read (e.g. truncated by a kill mid-write), covers
    a different interval, or has no provenance sidecar counts as unwritten,
    so it is rewritten.
    """
    import numpy as np
    import xarray as xr

    if months is None:
        return None
    keep = []
    for i in range(months.sizes["time"]):
        month = months.isel(time=[i])
        bounds = month["time"].attrs.get("bounds", "time_bounds")
        path = _monthly_path(month, output_prefix)
        try:
            with xr.open_dataset(path) as old:
                written = np.array_equal(old[bounds].values,
                                         month[bounds].values)
        except (OSError, ValueError, KeyError):
            written = False
        # The sidecar is written after the file: without it the month's
        # write was interrupted, so both are rewritten.
        written = written and Path(f"{path}.provenance.json").exists()
        if written:
            print(f"  Kept {path} (already written for this interval)")
        else:
            keep.append(i)
    return months.isel(time=keep) if keep else None


def _built_params(model) -> dict:
    """Return the parameter record :meth:`Model.run` captures at trace time."""
    try:
        return provenance.describe_params(getattr(model, "physics", None))
    except Exception:  # noqa: BLE001 — provenance never fails a run
        logger.warning("provenance: parameter capture failed", exc_info=True)
        return {}


def _clock64(model):
    return _state_clock64(model.run_state)


def _state_clock64(run_state):
    import numpy as np

    return np.datetime64(run_state.time.to_datetime64(), "s")


def _save_monthly_stream(accumulator, ckpt_path: str, run_state) -> None:
    """Stage the pending month as ``.monthly.new`` for the next checkpoint.

    Stamped with ``run_state``'s clock: the state the checkpoint it pairs
    with is written from.
    """
    accumulator.save(Path(f"{ckpt_path}.monthly.new"),
                     clock=str(_state_clock64(run_state)))


def _commit_monthly_stream(ckpt_path: str) -> None:
    """After the checkpoint: ``.monthly`` -> ``.prev``, ``.new`` -> ``.monthly``."""
    state = Path(f"{ckpt_path}.monthly")
    if state.exists():
        state.replace(f"{ckpt_path}.monthly.prev")
    Path(f"{ckpt_path}.monthly.new").replace(state)


def _restore_monthly_stream(ckpt_path: str, model):
    """Return the persisted pending month that describes the restored clock.

    ``.monthly`` matches the committed checkpoint; after a kill between the
    checkpoint and the promotion of the staged state it is
    ``.monthly.new``, whose promotion is then completed; ``.monthly.prev``
    pairs with ``.ckpt.prev``. A staged file at any other instant is
    ignored. Anything else — no state,
    or no file at the checkpoint's instant — is refused rather than silently
    dropping or double-counting intervals.
    """
    from jcm.temporal_aggregation import MonthlyMeanAccumulator

    clock = str(_clock64(model))
    seen = []
    for candidate in (f"{ckpt_path}.monthly", f"{ckpt_path}.monthly.new",
                      f"{ckpt_path}.monthly.prev"):
        if Path(candidate).exists():
            accumulator, meta = MonthlyMeanAccumulator.load(candidate)
            if meta.get("clock") == clock:
                if candidate.endswith(".new"):
                    # Finish the interrupted promotion now: the next chunk
                    # stages over ``.new`` before its checkpoint commits.
                    _commit_monthly_stream(ckpt_path)
                return accumulator
            seen.append(f"{candidate} @ {meta.get('clock')}")
    raise ValueError(
        f"run.monthly_means=true cannot resume {ckpt_path} at {clock}: no "
        "monthly-stream state at that instant ("
        + (", ".join(seen) if seen else "none written") + "). Resuming "
        "would drop or double-count intervals of the pending month; start the "
        "run fresh, or resume with run.monthly_means=false.")


def resolve_output_path(cfg: DictConfig, hydra_cfg: Any) -> Path:
    """Compute the netCDF output path, mirroring the legacy main.py behaviour."""
    output_name = cfg.run.get("output", "model_state.nc")
    if Path(output_name).is_absolute():
        return Path(output_name)

    base_dir = Path("outputs") / hydra_cfg.run.dir.split("outputs/")[-1]
    if str(hydra_cfg.mode) == "RunMode.MULTIRUN":
        out_dir = base_dir / "multirun" / str(hydra_cfg.job.num)
    else:
        out_dir = base_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / output_name


def save_predictions(predictions, output_path: Path,
                     pressure_levels_hpa=None) -> None:
    """Persist a run's outputs.

    ``run_chunked`` already writes one netCDF per chunk and returns the
    list of health-check reports; the sensitivity check writes its own
    dataset and returns its result object. Skip the final dump in that case (the
    list of dicts has no ``to_xarray`` method, and the per-chunk files
    are the actual data).

    ``pressure_levels_hpa`` (#258, ``run.pressure_levels``) converts the
    dataset about to be written onto constant pressure surfaces -- see
    :func:`_apply_pressure_levels`, the same conversion ``run_chunked``
    applies to its own per-chunk/monthly/snapshot files.

    Each attached observer's samples go to ``<stem>_obs_<name>.nc`` beside
    the output (``run_chunked`` writes the same per chunk).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    from jcm.sensitivity_check import SensitivityCheckResult

    if isinstance(predictions, SensitivityCheckResult):
        # ``_run_sensitivity`` wrote its dataset before the acceptance test.
        logger.info("Sensitivity check: dataset already written to %s",
                    output_path)
        return
    if isinstance(predictions, list):
        logger.info(
            "Chunked run: per-chunk netCDFs already written; skipping "
            "aggregate save_predictions for %s", output_path,
        )
        return
    with provenance.result_facts(getattr(predictions, "run_facts", None)):
        _save_trajectory(predictions, output_path, pressure_levels_hpa)


def _save_trajectory(predictions, output_path: Path,
                     pressure_levels_hpa) -> None:
    """Write one unchunked run's trajectory, snapshots and observations."""
    params = getattr(predictions, "params", None)
    ds = predictions.to_xarray()
    ds.attrs.update(provenance.attrs(params))
    _to_netcdf_with_retry(
        _apply_pressure_levels(ds, pressure_levels_hpa), str(output_path))
    provenance.write_sidecar(output_path, params)
    logger.info("Wrote %s", output_path)
    # Interval-instantaneous snapshot stream (jax-gcm#586): a separate
    # file with its own (finer) time axis — folding a second cadence into
    # the main dataset would force a ragged time dimension.
    snap_ds = getattr(predictions, "snapshot_dataset", lambda: None)()
    if snap_ds is not None:
        snap_path = output_path.with_name(output_path.stem + "_snapshots.nc")
        snap_ds.attrs.update(provenance.attrs(params))
        _to_netcdf_with_retry(
            _apply_pressure_levels(snap_ds, pressure_levels_hpa),
            str(snap_path))
        logger.info("Wrote %s", snap_path)
    # Observer samples have a per-dt time axis of their own, so each
    # observer gets its own file, as the snapshot stream does.
    for obs_path in _write_observations(
            predictions, str(output_path.with_name(output_path.stem)), params):
        logger.info("Wrote %s", obs_path)
