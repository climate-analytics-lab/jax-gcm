"""PhysicsTerm wrappers for existing SPEEDY physics functions.

Each wrapper delegates to the original SPEEDY function, translating between
the composable ``diagnostics`` dict and the legacy typed ``PhysicsData``
struct. The wrappers also own SPEEDY's humidity-unit boundary: public
``PhysicsState`` values are kg/kg, while the translated routines retain their
native g/kg arithmetic. The numerical implementation is untouched.

"""

from __future__ import annotations

import functools
from importlib import resources
from typing import ClassVar

from flax import nnx

from jcm.physics.physics_term import PhysicsTerm
from jcm.physics.surface.speedy_surface_flux import SPEEDY_TILE_NAMES
from jcm.physics.surface.surface_exchange import (
    SURFACE_EXCHANGE_KEY,
    SurfaceExchange,
    surface_exchange_output_attrs,
)
from jcm.physics.surface.prescribed_flux import (
    PRESCRIBED_FLUX_FORCING_FIELDS,
    check_prescribed_flux_forcing,
)
from jcm.physics.speedy.physics_data import (
    PhysicsData,
    SpeedyRadiationFluxes,
)
from jcm.physics.speedy.speedy_coords import SpeedyCoords
from jcm.physics.speedy.params import (
    Parameters,
    ConvectionParameters,
    CondensationParameters,
    ShortwaveRadiationParameters,
    ModRadConParameters,
    SurfaceFluxParameters,
    VerticalDiffusionParameters,
    LandModelParameters,
)

import jax.numpy as jnp
import jcm.constants as physical_constants
from jcm.physics.surface.slim import slim_land
from jcm.physics.surface.slim.properties import MONTHLY_FIELDS as SLIM_MONTHLY_FIELDS
from jcm.physics.surface.slim.slim_land import SPEEDY_SLIM_ALBEDO_MODES, SlimParameters
from jcm.physics.surface.slim.slim_term import (
    MISSING_PROPERTIES_MESSAGE as SLIM_MISSING_PROPERTIES_MESSAGE,
    SLIM_LAND_KEY,
    SLIM_OUTPUT_ATTRS,
    SlimLandData,
    column_properties as slim_column_properties,
    resolve_state as slim_resolve_state,
)
from jcm.physics_interface import PhysicsState, PhysicsTendency
from jcm.forcing import ForcingData
from jcm.terrain import TerrainData

#: Units and descriptions of every diagnostic the SPEEDY terms publish.
SPEEDY_UNITS_TABLE_CSV_PATH = resources.files('jcm.physics.speedy') / 'units_table.csv'

_KG_PER_KG_TO_G_PER_KG = 1000.0


def _state_in_legacy_speedy_units(state: PhysicsState) -> PhysicsState:
    """Return ``state`` with only specific humidity converted to g/kg.

    SPEEDY's thermodynamic constants, thresholds, and precipitation budgets
    were translated in their original g/kg convention. Keeping the conversion
    here makes the public physics contract unambiguous without perturbing those
    validated calculations. Additional tracers are deliberately untouched;
    their contracts are declared independently by ``TracerSpec``.
    """
    return state.copy(
        specific_humidity=(
            state.specific_humidity * _KG_PER_KG_TO_G_PER_KG
        ),
    )


def _tendency_from_legacy_speedy_units(
    tendency: PhysicsTendency,
) -> PhysicsTendency:
    """Convert only SPEEDY's humidity tendency from g/kg/s to kg/kg/s."""
    return tendency.copy(
        specific_humidity=(
            tendency.specific_humidity / _KG_PER_KG_TO_G_PER_KG
        ),
    )


def _call_legacy_speedy(routine, state: PhysicsState, *args):
    """Call one translated SPEEDY routine across the humidity-unit boundary.

    The routine returns ``(tendency, data)`` and possibly further outputs,
    which are passed through unchanged after those two.
    """
    tendency, data, *rest = routine(_state_in_legacy_speedy_units(state), *args)
    return (_tendency_from_legacy_speedy_units(tendency), data, *rest)


def set_physics_flags(
    state: PhysicsState,
    physics_data: PhysicsData,
    parameters: Parameters,
    forcing: ForcingData = None,
    terrain: TerrainData = None,
) -> tuple[PhysicsTendency, PhysicsData]:
    """Set per-step compute flags for SPEEDY parameterizations.

    Currently only toggles the shortwave-radiation flag every ``nstrad`` steps
    so that the costly clouds + shortwave fluxes only recompute on radiation
    sub-steps. The step counter is the radiation carry slot's own
    :attr:`SWRadiationData.step` — incremented each call so the gate
    advances without any model-wide step plumbing.
    """
    from jcm.physics.speedy.physical_constants import nstrad
    step = physics_data.shortwave_rad.step
    compute_shortwave = (jnp.mod(step, nstrad) == 0)
    shortwave_data = physics_data.shortwave_rad.copy(
        compute_shortwave=compute_shortwave,
        step=step + 1,
    )
    physics_data = physics_data.copy(shortwave_rad=shortwave_data)
    physics_tendencies = PhysicsTendency.zeros(state.temperature.shape)
    return physics_tendencies, physics_data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _params_with(**overrides) -> Parameters:
    """Build a Parameters from defaults, overriding specific sub-structs."""
    p = Parameters.default()
    return Parameters(
        convection=overrides.get("convection", p.convection),
        condensation=overrides.get("condensation", p.condensation),
        shortwave_radiation=overrides.get("shortwave_radiation", p.shortwave_radiation),
        mod_radcon=overrides.get("mod_radcon", p.mod_radcon),
        surface_flux=overrides.get("surface_flux", p.surface_flux),
        vertical_diffusion=overrides.get("vertical_diffusion", p.vertical_diffusion),
    )


#: The lands :class:`SpeedySurfaceFlux` runs (``land_model``).
SPEEDY_LAND_MODELS = ("slab", "prescribed", "slim")


def _slim_land_state(diagnostics: dict, forcing: ForcingData, shape,
                     params: SlimParameters):
    """SLIM's properties and carried state (seeded where unset) on the grid.

    The carry is the previous step's ``slim_land`` diagnostics slot, which
    :class:`SpeedySurfaceFlux` writes; it is absent on the shape probe and
    on a first step, and then seeded from the forcing like a cold start.
    """
    props = slim_column_properties(forcing, shape, params)
    carry = diagnostics.get(SLIM_LAND_KEY)
    if carry is None:
        carry = SlimLandData.zeros(shape)
    return props, slim_resolve_state(carry, forcing, props, shape, params)


def _with_slim_probe_properties(forcing: ForcingData) -> ForcingData:
    """Give the shape probe SLIM properties, so it traces the SLIM path."""
    if forcing.slim_properties is not None:
        return forcing
    shape = jnp.shape(forcing.stl_am)
    props = {name: jnp.ones(shape) for name in SLIM_MONTHLY_FIELDS}
    props["glc_mask"] = jnp.zeros(shape)
    return forcing.copy(slim_properties=props)


def _hold_land_albedo(data: PhysicsData, held, terrain) -> PhysicsData:
    """Keep the land albedo the held shortwave was computed with.

    SPEEDY computes its shortwave every ``nstrad`` steps and holds ``rsds``
    between them; the land balance absorbs ``rsds·(1 − alb_l)``. With the
    SLIM land the albedo follows the snow bucket every step, so between
    shortwave steps it is held at the value the radiation reflected with
    (the previous step's, carried in ``mod_radcon``): the land then absorbs
    exactly what the radiation let through, and the coupled energy budget
    closes. The slab's albedo follows the daily forcing and is left as the
    reference has it.
    """
    mod = data.mod_radcon
    alb_l = jnp.where(data.shortwave_rad.compute_shortwave, mod.alb_l,
                      jnp.asarray(held, mod.alb_l.dtype))
    albsfc = mod.alb_s + terrain.fmask * (alb_l - mod.alb_s)
    return data.copy(mod_radcon=mod.copy(alb_l=alb_l, albsfc=albsfc))


def _check_land_model(land_model, slim_params):
    """Validate a SPEEDY ``land_model`` and return SLIM's constants (or None)."""
    if land_model not in SPEEDY_LAND_MODELS:
        raise ValueError(
            f"The SPEEDY land_model must be one of {SPEEDY_LAND_MODELS}, got {land_model!r}")
    if land_model != "slim":
        return None
    slim_params = slim_params or SlimParameters.default()
    slim_land.check_albedo_mode(slim_params, SPEEDY_SLIM_ALBEDO_MODES)
    return slim_params


# ---------------------------------------------------------------------------
# Helpers for diagnostics ↔ PhysicsData translation
# ---------------------------------------------------------------------------

def _data_from_diagnostics(
    diagnostics: dict, coords: SpeedyCoords,
    nodal_shape: tuple, num_levels: int,
) -> PhysicsData:
    """Reconstruct a PhysicsData from the diagnostics dict.

    Keys that haven't been populated yet will get their default zero values.
    ``nodal_shape`` and ``num_levels`` are passed explicitly (not from the
    diagnostics dict) so they remain static Python values under JIT.

    ``dt_seconds`` is sourced from the ``"_dt_seconds"`` plumbing slot
    that ``ComposablePhysics`` injects at the top of every
    ``compute_tendencies`` call. The shortwave sub-stepping counter
    lives on the radiation carry (see :func:`set_physics_flags`), so
    no date / model-wide step is threaded into PhysicsData any more.
    """
    dt_seconds = diagnostics.get("_dt_seconds", 1800.0)

    data = PhysicsData.zeros(
        nodal_shape, num_levels,
        dt_seconds=dt_seconds,
        speedy_coords=coords,
    )

    # Restore any previously populated sub-structs from the diagnostics
    if "_shortwave_rad" in diagnostics:
        data = data.copy(shortwave_rad=diagnostics["_shortwave_rad"])
    if "_longwave_rad" in diagnostics:
        data = data.copy(longwave_rad=diagnostics["_longwave_rad"])
    if "_convection" in diagnostics:
        data = data.copy(convection=diagnostics["_convection"])
    if "_mod_radcon" in diagnostics:
        data = data.copy(mod_radcon=diagnostics["_mod_radcon"])
    if "_humidity" in diagnostics:
        data = data.copy(humidity=diagnostics["_humidity"])
    if "_condensation" in diagnostics:
        data = data.copy(condensation=diagnostics["_condensation"])
    if "_surface_flux" in diagnostics:
        data = data.copy(surface_flux=diagnostics["_surface_flux"])
    if "_land_model" in diagnostics:
        data = data.copy(land_model=diagnostics["_land_model"])
    if "_clear_sky" in diagnostics:
        data = data.copy(clear_sky=diagnostics["_clear_sky"])

    return data


def _diagnostics_from_data(diagnostics: dict, data: PhysicsData) -> dict:
    """Store all PhysicsData sub-structs into the diagnostics dict."""
    return {
        **diagnostics,
        "_shortwave_rad": data.shortwave_rad,
        "_longwave_rad": data.longwave_rad,
        "_convection": data.convection,
        "_mod_radcon": data.mod_radcon,
        "_humidity": data.humidity,
        "_condensation": data.condensation,
        "_surface_flux": data.surface_flux,
        "_land_model": data.land_model,
        "_clear_sky": data.clear_sky,
    }


# ---------------------------------------------------------------------------
# Base class for SPEEDY term wrappers
# ---------------------------------------------------------------------------

class SpeedyTermBase(PhysicsTerm):
    """Base for SPEEDY term wrappers.

    Handles SpeedyCoords caching as nnx.Variable and provides the
    translation helpers. Subclasses hold their own parameter sub-struct
    as nnx.Param and implement __call__.
    """

    UNITS_TABLE_CSV_PATH: ClassVar = SPEEDY_UNITS_TABLE_CSV_PATH

    def __init__(self):
        """Initialize SpeedyTermBase."""
        # Placeholder — populated by cache_coords
        self._coords_cached = False

    def preferred_advection(self) -> str:
        """SPEEDY runs on the Eulerian spectral core.

        SPEEDY was formulated and tuned on an Eulerian spectral dycore, with
        a spectral humidity, and carries no extra tracers, so
        semi-Lagrangian transport buys it nothing — while on CPU
        it costs ~4x the whole step at T31L8. A SPEEDY composition that adds
        tracers still resolves to semi-Lagrangian (#521).
        See docs/source/design/dinosaur_transport_selection.md.
        """
        return "eulerian"

    def cache_coords(self, coords):
        speedy_coords = SpeedyCoords.from_coordinate_system(coords)
        self._speedy_coords = nnx.Variable(speedy_coords)
        self._nodal_shape = coords.horizontal.nodal_shape
        self._num_levels = coords.nodal_shape[0]
        self._coords_cached = True

    def _build_data(self, diagnostics: dict) -> PhysicsData:
        """Reconstruct PhysicsData from diagnostics with cached shape info."""
        return _data_from_diagnostics(
            diagnostics, self._speedy_coords.get_value(),
            self._nodal_shape, self._num_levels,
        )


# ---------------------------------------------------------------------------
# Concrete SPEEDY term wrappers
# ---------------------------------------------------------------------------

class SpeedyFlags(SpeedyTermBase):
    """Sets physics flags (e.g. whether to compute shortwave radiation this step)."""

    name: ClassVar[str] = "speedy_flags"
    category: ClassVar[str] = "flags"

    def __call__(self, state, diagnostics, forcing, terrain):
        data = self._build_data(diagnostics)
        params = Parameters.default()  # flags don't use tunable params

        tend, data = _call_legacy_speedy(
            set_physics_flags, state, data, params, forcing, terrain,
        )

        diagnostics = _diagnostics_from_data(diagnostics, data)
        return tend, diagnostics


class SpeedyForcing(SpeedyTermBase):
    """Sets time-varying boundary conditions (albedo, CO2, ozone, etc.)."""

    name: ClassVar[str] = "speedy_forcing"
    category: ClassVar[str] = "forcing"
    # The SLIM land's carry (land_model="slim", written by SpeedySurfaceFlux
    # later in the step): the albedo reads the previous step's snow bucket, a
    # deliberate cross-step read.
    optional_requires: ClassVar[tuple[str, ...]] = ("slim_land",)

    def __init__(
        self, mod_radcon_params: ModRadConParameters | None = None,
        land_model: str = "slab",
        slim_params: SlimParameters | None = None,
    ):
        """Initialize SpeedyForcing.

        Args:
            mod_radcon_params: SPEEDY radiation/convection shared parameters.
            land_model: The land :class:`SpeedySurfaceFlux` runs. With
                ``"slim"`` the land albedo follows SLIM's snow bucket (the
                previous step's, seeded from the forcing on a first step):
                SLIM's own snow-masked albedo maps
                (``slim_params.albedo = "slim"``, the default) or SPEEDY's
                ``alb0 + cover·(albsn − alb0)`` with the bucket's snow cover
                (``"speedy"``). The land albedo changes only on the steps
                SPEEDY computes its shortwave (every ``nstrad``), so the
                land absorbs the held ``rsds`` at the albedo the radiation
                reflected it with. Otherwise the snow cover is the
                prescribed ``snowc_am``.
            slim_params: SLIM's constants (read only by ``"slim"``); the same
                values the surface term holds.

        """
        super().__init__()
        self.mod_radcon_params = nnx.Param(
            mod_radcon_params or ModRadConParameters.default()
        )
        slim_params = _check_land_model(land_model, slim_params)
        self.land_model = land_model
        self.slim_params = None if slim_params is None else nnx.Param(slim_params)

    def augment_probe_forcing(self, forcing):
        """Give the shape probe SLIM properties when the land is SLIM."""
        return (_with_slim_probe_properties(forcing) if self.land_model == "slim"
                else forcing)

    def __call__(self, state, diagnostics, forcing, terrain):
        data = self._build_data(diagnostics)
        params = _params_with(
            mod_radcon=self.mod_radcon_params.get_value(),
        )

        from jcm.physics.forcing.speedy_forcing import set_forcing
        routine = set_forcing
        held_land_albedo = data.mod_radcon.alb_l
        if self.land_model == "slim":
            slim_p = self.slim_params.get_value()
            props, slim_state = _slim_land_state(
                diagnostics, forcing, state.temperature.shape[1:], slim_p)
            cover = slim_land.snow_cover(slim_state.snow, props["snowmask"],
                                         props["glc_mask"])
            albedo = (slim_land.broadband_land_albedo(props, slim_state.snow)
                      if slim_p.albedo == "slim" else None)
            routine = functools.partial(set_forcing, land_snow_cover=cover,
                                        land_albedo=albedo)
        tend, data = _call_legacy_speedy(
            routine, state, data, params, forcing, terrain,
        )
        if self.land_model == "slim":
            data = _hold_land_albedo(data, held_land_albedo, terrain)

        diagnostics = _diagnostics_from_data(diagnostics, data)
        # Downstream terms read the current-step forcing slice off this
        # diagnostic key.
        diagnostics["_forcing_2d"] = forcing
        return tend, diagnostics

    def preferred_frictional_heating(self) -> bool:
        """Ask the dycore to return the hyperdiffusion's kinetic-energy loss as heat.

        SPEEDY's Fortran does not: its momentum hyperdiffusion removes about
        1.5 W m-2 of kinetic energy at T31 that nothing returns, one of the
        leaks that break the host's energy closure. The dycore's frictional
        heating (CAM's closure,
        :meth:`jcm.dycore.dinosaur.dycore.DinosaurDycore.resolve_frictional_heating`)
        is a deliberate deviation for energy conservation; see
        docs/source/science/dynamical_core.md. It is asked for here, by the
        term that sets SPEEDY's forcing and so defines a SPEEDY host, rather
        than by every SPEEDY term, so that borrowing one SPEEDY scheme into
        another host does not change that host's dycore.
        """
        return True

    def diffusion_correction(self, diagnostics, forcing, terrain):
        """SPEEDY's orographic corrections to the diffusion of T and q.

        Set where SPEEDY sets them, with the forcing (``forcing.f90``); see
        :func:`jcm.physics.forcing.speedy_forcing.diffusion_correction`. The
        surface temperature is the one this step's surface fluxes saw
        (``surface_flux.tsfc``: the ice-blended sea temperature and, with the
        slab land, the land temperature with its anomaly, as SPEEDY's
        ``sst_am``/``stl_am`` carry them). Every SPEEDY term carries the
        ``surface_flux`` record, zero until SPEEDY's surface fluxes fill it,
        so where it is not positive (a composition without them) the
        forcing's ``fmask``-blend of ``stl_am`` and the SST is used instead.
        """
        from jcm.physics.forcing.speedy_forcing import diffusion_correction

        nodal_shape = tuple(self._nodal_shape)
        climatology = forcing.sea_surface_temperature + terrain.fmask * (
            forcing.stl_am - forcing.sea_surface_temperature)
        climatology = jnp.reshape(climatology, nodal_shape)
        surface_flux = diagnostics.get("_surface_flux")
        tsfc = climatology
        if surface_flux is not None:
            published = jnp.reshape(surface_flux.tsfc, nodal_shape).astype(
                climatology.dtype)
            tsfc = jnp.where(published > 0.0, published, climatology)
        phis0 = jnp.reshape(terrain.phis0, nodal_shape).astype(tsfc.dtype)
        fsg = jnp.asarray(self._speedy_coords.get_value().fsg, dtype=tsfc.dtype)
        return diffusion_correction(tsfc, phis0, fsg)


class SpeedyHumidity(SpeedyTermBase):
    """Converts specific humidity to relative humidity.

    Publishes two humidity-ratio diagnostics that are deliberately
    different quantities:

    - ``humidity.rh`` (``physics_data.humidity.rh``) is the reference
      Fortran's own ice/water-switching ratio, read unmodified by every
      other SPEEDY term that needs it (``speedy_vdiff``,
      ``speedy_shortwave``, ``speedy_surface_flux``) — it must stay
      bit-identical to ``speedy.f90``'s ``get_qsat``/``spec_hum_to_rel_hum``
      on every vertical grid, so it is never touched here.
    - ``relative_humidity`` is computed independently via
      :func:`~jcm.physics.diagnostics.moist_air_state.bolton_relative_humidity`
      — the SAME water-only Bolton formula ``MoistAirColumnState`` uses for
      every ECHAM composition's public ``relative_humidity`` (the WMO
      definition, CMIP ``hur``). A first version of this fix instead
      published SPEEDY's own ``humidity.rh`` (sanity-capped) under this
      name; Codex review correctly flagged that as silently redefining an
      existing cross-package output contract — the docs
      (``science/clouds_microphysics.md``, ``science/constants.md``) and
      ``tools/aerocom_cmor.py`` all treat ``relative_humidity`` as one
      fixed, water-only definition regardless of which physics produced
      it. Using the shared function instead means a SPEEDY run's
      ``relative_humidity`` means exactly what an ECHAM run's does, and it
      naturally stays bounded at SPEEDY's coldest, driest levels (deep
      polar night at the model lid) because that formula's own
      ``es`` floor was already designed for exactly this regime (#407) —
      no SPEEDY-specific cap is needed.
    """

    name: ClassVar[str] = "speedy_humidity"
    category: ClassVar[str] = "humidity"
    provides: ClassVar[tuple[str, ...]] = (
        "_humidity", "relative_humidity", "pressure_full", "pressure_thickness")
    output_attrs: ClassVar[dict[str, dict[str, str]]] = {
        "relative_humidity": {
            "standard_name": "relative_humidity",
            "units": "1",
            "long_name": "relative humidity with respect to liquid water",
            "description": (
                "Relative humidity with respect to liquid water at every "
                "temperature (WMO definition, CMIP hur), computed from "
                "SPEEDY's own pure-sigma pressure through the same Bolton "
                "formula every jcm physics package uses for this field "
                "(#407). See humidity.rh for SPEEDY's own, differently "
                "defined, ice/water-switching ratio."
            ),
        },
    }

    def __call__(self, state, diagnostics, forcing, terrain):
        data = self._build_data(diagnostics)
        params = Parameters.default()

        from jcm.physics.clouds.speedy_humidity import spec_hum_to_rel_hum
        tend, data = _call_legacy_speedy(
            spec_hum_to_rel_hum, state, data, params, forcing, terrain,
        )

        diagnostics = _diagnostics_from_data(diagnostics, data)

        from jcm.physics.diagnostics.moist_air_state import (
            bolton_relative_humidity,
        )
        # SPEEDY's pure-sigma pressure (a=0, b=fsg); state here is still the
        # public kg/kg PhysicsState (the g/kg conversion above is internal
        # to _call_legacy_speedy), matching bolton_relative_humidity's units.
        fsg = data.speedy_coords.fsg
        vshape = (-1,) + (1,) * state.normalized_surface_pressure.ndim
        pressure_full = fsg.reshape(vshape) * (
            state.normalized_surface_pressure * physical_constants.p0
        )[jnp.newaxis]
        diagnostics["relative_humidity"] = bolton_relative_humidity(
            state.temperature, state.specific_humidity, pressure_full,
        )
        # The layer pressures under the names the ECHAM stacks' moist-air
        # state publishes, so a SPEEDY output file carries what a column
        # integral (precipitable water, a burden) or a pressure-level
        # interpolation needs: the file has no interface levels, and SPEEDY's
        # hand-set sigma table is not recoverable from its mid-levels alone.
        diagnostics["pressure_full"] = pressure_full
        diagnostics["pressure_thickness"] = data.speedy_coords.dhs.reshape(vshape) * (
            state.normalized_surface_pressure * physical_constants.p0
        )[jnp.newaxis]
        return tend, diagnostics


class SpeedyConvection(SpeedyTermBase):
    """Mass-flux convection scheme."""

    name: ClassVar[str] = "speedy_convection"
    category: ClassVar[str] = "convection"

    def __init__(
        self, convection_params: ConvectionParameters | None = None,
    ):
        """Initialize SpeedyConvection."""
        super().__init__()
        self.params = nnx.Param(convection_params or ConvectionParameters.default())

    def __call__(self, state, diagnostics, forcing, terrain):
        data = self._build_data(diagnostics)
        params = _params_with(convection=self.params.get_value())

        from jcm.physics.convection.speedy_convection import get_convection_tendencies
        tend, data = _call_legacy_speedy(
            get_convection_tendencies, state, data, params, forcing, terrain,
        )

        diagnostics = _diagnostics_from_data(diagnostics, data)
        return tend, diagnostics


class SpeedyLargeScaleCondensation(SpeedyTermBase):
    """Large-scale condensation and precipitation."""

    name: ClassVar[str] = "speedy_large_scale_condensation"
    category: ClassVar[str] = "condensation"

    def __init__(
        self, condensation_params: CondensationParameters | None = None,
    ):
        """Initialize SpeedyLargeScaleCondensation."""
        super().__init__()
        self.params = nnx.Param(condensation_params or CondensationParameters.default())

    def __call__(self, state, diagnostics, forcing, terrain):
        data = self._build_data(diagnostics)
        params = _params_with(condensation=self.params.get_value())

        from jcm.physics.clouds.speedy_condensation import (
            get_large_scale_condensation_tendencies,
        )
        tend, data = _call_legacy_speedy(
            get_large_scale_condensation_tendencies,
            state, data, params, forcing, terrain,
        )

        diagnostics = _diagnostics_from_data(diagnostics, data)
        return tend, diagnostics


class SpeedyClouds(SpeedyTermBase):
    """Cloud diagnostics for radiation."""

    name: ClassVar[str] = "speedy_clouds"
    category: ClassVar[str] = "clouds"

    def __init__(
        self, sw_params: ShortwaveRadiationParameters | None = None,
    ):
        """Initialize SpeedyClouds."""
        super().__init__()
        self.params = nnx.Param(sw_params or ShortwaveRadiationParameters.default())

    def __call__(self, state, diagnostics, forcing, terrain):
        data = self._build_data(diagnostics)
        params = _params_with(shortwave_radiation=self.params.get_value())

        from jcm.physics.radiation.speedy_shortwave import get_clouds
        tend, data = _call_legacy_speedy(
            get_clouds, state, data, params, forcing, terrain,
        )

        diagnostics = _diagnostics_from_data(diagnostics, data)
        return tend, diagnostics


class SpeedyShortwaveRadiation(SpeedyTermBase):
    """Shortwave radiation fluxes and heating rates."""

    name: ClassVar[str] = "speedy_shortwave_radiation"
    category: ClassVar[str] = "radiation_sw"

    def __init__(
        self,
        sw_params: ShortwaveRadiationParameters | None = None,
        mod_radcon_params: ModRadConParameters | None = None,
    ):
        """Initialize SpeedyShortwaveRadiation."""
        super().__init__()
        self.sw_params = nnx.Param(
            sw_params or ShortwaveRadiationParameters.default()
        )
        self.mod_radcon_params = nnx.Param(
            mod_radcon_params or ModRadConParameters.default()
        )

    def __call__(self, state, diagnostics, forcing, terrain):
        data = self._build_data(diagnostics)
        params = _params_with(
            shortwave_radiation=self.sw_params.get_value(),
            mod_radcon=self.mod_radcon_params.get_value(),
        )

        from jcm.physics.radiation.speedy_shortwave import (
            get_shortwave_rad_fluxes,
        )
        tend, data = _call_legacy_speedy(
            get_shortwave_rad_fluxes, state, data, params, forcing, terrain,
        )

        diagnostics = _diagnostics_from_data(diagnostics, data)
        return tend, diagnostics


class SpeedyDownwardLongwaveRadiation(SpeedyTermBase):
    """Downward longwave radiation fluxes."""

    name: ClassVar[str] = "speedy_downward_longwave"
    category: ClassVar[str] = "radiation_lw_down"

    def __init__(
        self, mod_radcon_params: ModRadConParameters | None = None,
    ):
        """Initialize SpeedyDownwardLongwaveRadiation."""
        super().__init__()
        self.mod_radcon_params = nnx.Param(
            mod_radcon_params or ModRadConParameters.default()
        )

    def __call__(self, state, diagnostics, forcing, terrain):
        data = self._build_data(diagnostics)
        params = _params_with(
            mod_radcon=self.mod_radcon_params.get_value(),
        )

        from jcm.physics.radiation.speedy_longwave import (
            get_downward_longwave_rad_fluxes,
        )
        tend, data = _call_legacy_speedy(
            get_downward_longwave_rad_fluxes,
            state, data, params, forcing, terrain,
        )

        diagnostics = _diagnostics_from_data(diagnostics, data)
        return tend, diagnostics


class SpeedySurfaceFlux(SpeedyTermBase):
    """Surface exchange of momentum, heat, and moisture.

    Besides the SPEEDY-internal ``_surface_flux`` diagnostics, this term
    publishes the package-independent :class:`~jcm.physics.surface.
    surface_exchange.SurfaceExchange` coupling struct (#754). It sits here —
    not in a separate publisher term — because at this point in SPEEDY's
    fixed ordering everything the contract needs is already on the
    diagnostics dict (convective + large-scale precipitation, downward
    radiation) and the fluxes are published in the very step they are
    delivered, from the same ``merged`` values the tendencies use.

    With ``prescribed_fluxes=True`` the term runs in forced mode (#301):
    the turbulent fluxes are read from the ``prescribed_*`` fields of
    :class:`~jcm.forcing.ForcingData` instead of the bulk formulae — see
    :func:`jcm.physics.surface.speedy_surface_flux.get_surface_fluxes`.
    """

    name: ClassVar[str] = "speedy_surface_flux"
    category: ClassVar[str] = "surface"
    # Literal string (== SURFACE_EXCHANGE_KEY) so the requires-audit's AST
    # walk can evaluate the tuple.
    # "slim_land" is the SLIM land's carry, written only with land_model="slim".
    provides: ClassVar[tuple[str, ...]] = ("surface_exchange", "slim_land")
    # SPEEDY's near-surface wind is fwind0 x the lowest-level wind: it has
    # no surface-layer profile to reduce to 10 m (#911). Its flux tiles are
    # the sea and land fluxes its grid mean is merged from.
    output_attrs: ClassVar = {
        **surface_exchange_output_attrs(
            "lowest_level", tile_names=SPEEDY_TILE_NAMES,
            air_reference="speedy_surface_layer"),
        # The SLIM land's carry, published only with land_model="slim".
        **SLIM_OUTPUT_ATTRS,
    }

    def __init__(
        self,
        surface_params: SurfaceFluxParameters | None = None,
        mod_radcon_params: ModRadConParameters | None = None,
        prescribed_fluxes: bool = False,
        land_model: str = "slab",
        land_params: LandModelParameters | None = None,
        slim_params: SlimParameters | None = None,
    ):
        """Initialize SpeedySurfaceFlux.

        Args:
            surface_params: SPEEDY surface-flux parameters.
            mod_radcon_params: SPEEDY radiation/convection shared parameters.
            prescribed_fluxes: Static flag selecting forced mode (#301):
                replace the bulk-formula turbulent fluxes with the
                ``prescribed_*`` fields of the run's ``ForcingData``.
            land_model: ``"slab"`` -- SPEEDY's own slab land
                (``land_model.f90``, the reference's default), whose
                temperature anomaly from the climatology ``forcing.stl_am``
                is prognostic
                (:func:`jcm.physics.surface.speedy_surface_flux.step_slab_land`)
                -- or ``"prescribed"``, the land temperature held at that
                climatology (an infinite heat reservoir). This default is the
                only place the choice is made: :func:`speedy_physics` and the
                ``speedy`` Hydra presets pass nothing and inherit it, so the
                Python and CLI doors cannot differ. See
                docs/source/design/speedy_retune.md. ``"slim"`` runs SLIM
                (``jcm.physics.surface.slim``): the land's surface is SLIM's
                top soil layer, its evaporation SLIM's bucket and resistance
                form, and its buckets take this step's precipitation
                (:func:`jcm.physics.surface.speedy_surface_flux.
                get_surface_fluxes_slim`); it needs SLIM's surface properties
                (``forcing.slim_file``) and :class:`SpeedyForcing` built
                with the same land, whose albedo then follows the snow bucket.
            land_params: The slab land's parameters (read only by ``"slab"``).
            slim_params: SLIM's constants (read only by ``"slim"``).

        """
        super().__init__()
        # SurfaceFluxParameters contains bools — use Variable
        # for non-differentiable parts.
        self.surface_params = nnx.Variable(
            surface_params or SurfaceFluxParameters.default()
        )
        self.mod_radcon_params = nnx.Param(
            mod_radcon_params or ModRadConParameters.default()
        )
        self.prescribed_fluxes = prescribed_fluxes
        slim_params = _check_land_model(land_model, slim_params)
        if land_model == "slim" and prescribed_fluxes:
            raise ValueError(
                "SpeedySurfaceFlux: land_model='slim' runs interactively; prescribed "
                "fluxes would hand the atmosphere an evaporation the buckets did not lose.")
        self.land_model = land_model
        self.land_params = nnx.Param(land_params or LandModelParameters.default())
        self.slim_params = None if slim_params is None else nnx.Param(slim_params)

    def stable_time_step_minutes(self, coords) -> float | None:
        """Forward-Euler stability limit of the explicit surface drag.

        This term applies the surface stress as an explicit tendency
        ``du/dt = ustr * g / (dsigma_bot * p0)`` in the lowest layer, so its
        stability limit shrinks with the bottom sigma-layer thickness (and
        with truncation, through the resolved near-surface wind) — see
        :func:`jcm.physics.speedy.physical_constants.stable_time_step_from_geometry`
        and docs/source/design/speedy_variable_levels.md. The thickness is read off the *actual*
        coordinate system, so custom sigma spacings are handled, not just the
        standard tables. Returns ``None`` (no constraint) when the grid does
        not expose sigma boundaries / a spectral truncation.
        """
        from jcm.physics.speedy.physical_constants import (
            stable_time_step_from_geometry,
        )
        try:
            boundaries = coords.vertical.boundaries
            truncation = int(coords.horizontal.longitude_wavenumbers) - 1
        except AttributeError:
            return None
        dsigma_bottom = float(boundaries[-1]) - float(boundaries[-2])
        if dsigma_bottom <= 0.0:
            return None
        return stable_time_step_from_geometry(dsigma_bottom, truncation)

    def withheld_output_keys(self) -> tuple[str, ...]:
        """Keep SLIM's roughness length out of the output.

        ``SlimLandData`` carries the land's momentum roughness for the ECHAM
        host's surface layer; SPEEDY's exchange coefficients do not read it,
        so on this host it would be a field that describes nothing the model
        does.
        """
        return (f"{SLIM_LAND_KEY}.roughness_length_momentum",) if self.land_model == "slim" else ()

    def augment_probe_forcing(self, forcing):
        """Seed the shape probe's ``prescribed_*`` fields with zeros.

        In forced mode the probe (``get_empty_data``) must trace the
        prescribed-flux code path, not the ``None`` fallback. Fill the four
        fields with zero maps sized off an always-present forcing leaf so
        the abstract trace matches a live step; the real run's validation
        lives in :meth:`validate_forcing`.
        """
        if self.land_model == "slim":
            return _with_slim_probe_properties(forcing)
        if not self.prescribed_fluxes:
            return forcing
        zeros = jnp.zeros_like(forcing.stl_am)
        return forcing.copy(
            prescribed_sensible_heat_flux=zeros,
            prescribed_evaporation=zeros,
            prescribed_stress_u=zeros,
            prescribed_stress_v=zeros,
        )

    def consumed_forcing_fields(self):
        """Return the ``prescribed_*`` fields in forced mode, nothing interactively."""
        return PRESCRIBED_FLUX_FORCING_FIELDS if self.prescribed_fluxes else ()

    def validate_forcing(self, forcing, run_window=None):
        """Fail loudly at run start if forced mode lacks its forcing fields
        or a date-aligned archive does not cover the run window, or the SLIM
        land its surface properties.
        """
        if (self.land_model == "slim" and forcing is not None
                and forcing.slim_properties is None):
            raise ValueError(SLIM_MISSING_PROPERTIES_MESSAGE)
        if not self.prescribed_fluxes:
            return
        check_prescribed_flux_forcing(
            forcing, "SpeedySurfaceFlux(prescribed_fluxes=True)", run_window)

    def __call__(self, state, diagnostics, forcing, terrain):
        data = self._build_data(diagnostics)
        params = _params_with(
            surface_flux=self.surface_params.get_value(),
            mod_radcon=self.mod_radcon_params.get_value(),
        )

        # Use the day-sliced forcing computed by SpeedyForcing
        forcing_2d = diagnostics.get("_forcing_2d", forcing)

        from jcm.physics.surface.speedy_surface_flux import (
            PrescribedFluxes,
            SlimLandInputs,
            get_surface_fluxes_by_type,
            get_surface_fluxes_slim,
        )
        if self.land_model == "slim":
            slim_p = self.slim_params.get_value()
            props, slim_state = _slim_land_state(
                diagnostics, forcing_2d, state.temperature.shape[1:], slim_p)
            # The precipitation SPEEDY's convection and condensation delivered
            # this step [g m-2 s-1 -> kg m-2 s-1].
            precipitation = (data.convection.precnv + data.condensation.precls) / 1000.0
            routine = functools.partial(
                get_surface_fluxes_slim,
                slim=SlimLandInputs(slim_state, props, slim_p, precipitation))
            tend, data, by_type, slim_out = _call_legacy_speedy(
                routine, state, data, params, forcing_2d, terrain)
            diagnostics = _diagnostics_from_data(diagnostics, data)
            diagnostics[SLIM_LAND_KEY] = slim_out
            diagnostics[SURFACE_EXCHANGE_KEY] = self._publish_surface_exchange(
                state, data, by_type, terrain.fmask)
            return tend, diagnostics
        routine = get_surface_fluxes_by_type
        if self.land_model == "slab":
            routine = functools.partial(
                routine, land_params=self.land_params.get_value())
        if self.prescribed_fluxes:
            # A missing field is caught before the run by ``validate_forcing``;
            # here (which also runs under the abstract shape probe) fall back
            # to a zero map so the trace stays well-defined.
            zeros = jnp.zeros_like(state.temperature[-1])

            def _prescribed(name):
                value = getattr(forcing_2d, name)
                return zeros if value is None else value

            prescribed = PrescribedFluxes(
                sensible_heat_flux=_prescribed("prescribed_sensible_heat_flux"),
                evaporation=_prescribed("prescribed_evaporation"),
                stress_u=_prescribed("prescribed_stress_u"),
                stress_v=_prescribed("prescribed_stress_v"),
            )
            routine = functools.partial(routine, prescribed=prescribed)
        tend, data, by_type = _call_legacy_speedy(
            routine, state, data, params, forcing_2d, terrain,
        )

        diagnostics = _diagnostics_from_data(diagnostics, data)
        diagnostics[SURFACE_EXCHANGE_KEY] = self._publish_surface_exchange(
            state, data, by_type, terrain.fmask)
        return tend, diagnostics

    def _publish_surface_exchange(self, state, data, by_type,
                                  fmask) -> SurfaceExchange:
        """Fill the #754 coupling contract from SPEEDY's delivered fluxes.

        Everything comes from the same ``surface_flux`` grid means the
        bottom-level tendencies were just computed from (so published ==
        delivered, in interactive and forced mode alike), plus the
        convective/large-scale precipitation already on the diagnostics.
        Unit and sign normalisation to the contract happens here and only
        here: evaporation/precipitation g -> kg/m2/s, latent heat via
        SPEEDY's own ``alhc`` [J/g], stress negated from "on the
        atmosphere" to "into the surface". The wind vector is the
        closure's own ``(u0, v0) = fwind0 * (u, v)[lowest]`` — the wind the
        bulk formulae used — published at ``wind_reference="lowest_level"``;
        the coupler prescribes stress only, so in forced mode it is still
        the atmosphere's own wind. The surface radiation, near-surface air
        (``t0``, ``q0``) and surface pressure are the ones the bulk formulae
        and the surface energy balance used; the downward longwave is
        published incident, ``rlds / emisfc``, since SPEEDY's ``rlds`` is
        the share the surface absorbs.

        The flux tiles are the sea and land fluxes the grid mean was merged
        from (``by_type``), at fractions ``(1 - fmask, fmask)``: their
        weighted sum IS the delivered grid mean. The air tiles are the sea and
        land near-surface air those fluxes were computed against, which
        ``t0``/``q0`` merge the same way. The sea tile is open water
        and sea ice together, since SPEEDY blends the ice *temperature*, not
        the fluxes. In forced mode ``by_type`` is ``None`` and the tiles stay
        ``None``, as does the rain/snow split SPEEDY does not make — see
        docs/source/design/surface_exchange.md.
        """
        import jcm.constants as c
        from jcm.physics.speedy.physical_constants import alhc

        sf = data.surface_flux
        g_to_kg = 1.0 / _KG_PER_KG_TO_G_PER_KG
        # Lowest-model-level thermodynamics for the external bulk-flux
        # algorithms (#301 discussion): moist density and potential
        # temperature at the full-level pressure sigma_bot * p0 * psa.
        fsg_bot = data.speedy_coords.fsg[-1]
        psa = state.normalized_surface_pressure
        p_bot = fsg_bot * c.p0 * psa
        t_bot = state.temperature[-1]
        q_bot = state.specific_humidity[-1]  # kg/kg on the public state
        # Gradient-safe near-surface wind speed: at exactly zero wind (the
        # SPEEDY default initial state is at rest) ``d/dx sqrt(x)`` is
        # infinite, so a bare ``sqrt(u0**2+v0**2)`` poisons reverse-mode with
        # a 0*inf -> NaN the moment ``surface_exchange`` is in the
        # differentiated output. The double-``where`` keeps the value exact
        # and the derivative finite (zero) at the origin — the standard
        # sqrt-at-zero JAX idiom (see JAX_gotchas.md / gradient_nan_hardening).
        wind_sq = sf.u0 ** 2 + sf.v0 ** 2
        wind_speed = jnp.where(
            wind_sq > 0.0, jnp.sqrt(jnp.where(wind_sq > 0.0, wind_sq, 1.0)), 0.0)
        tiles = {}
        if by_type is not None:
            def stack(field, scale=1.0):
                return scale * jnp.stack(
                    [getattr(getattr(by_type, name), field)
                     for name in SPEEDY_TILE_NAMES], axis=-1)
            fraction = {"sea": 1.0 - fmask, "land": fmask}
            tiles = dict(
                tile_names=SPEEDY_TILE_NAMES,
                tile_fraction=jnp.stack(
                    [fraction[name] for name in SPEEDY_TILE_NAMES], axis=-1),
                net_heat_flux_tile=stack("hfluxn"),
                sensible_heat_flux_tile=stack("shf"),
                latent_heat_flux_tile=stack("evap", alhc),
                evaporation_tile=stack("evap", g_to_kg),
                stress_u_tile=stack("ustr", -1.0),
                stress_v_tile=stack("vstr", -1.0),
                air_temperature_tile=stack("t_air"),
                air_specific_humidity_tile=stack("q_air", g_to_kg),
            )
        return SurfaceExchange(
            net_heat_flux=sf.hfluxn,
            sensible_heat_flux=sf.shf,
            latent_heat_flux=alhc * sf.evap,
            evaporation=sf.evap * g_to_kg,
            precipitation=(data.convection.precnv
                           + data.condensation.precls) * g_to_kg,
            stress_u=-sf.ustr,
            stress_v=-sf.vstr,
            wind_speed=wind_speed,
            wind_u=sf.u0,
            wind_v=sf.v0,
            air_density=p_bot / (c.rd * t_bot * (1.0 + c.vtmpc1 * q_bot)),
            air_potential_temperature=t_bot * (1.0 / (fsg_bot * psa)) ** c.akap,
            downward_shortwave_flux=data.shortwave_rad.rsds,
            downward_longwave_flux=sf.rlds / self.mod_radcon_params.get_value().emisfc,
            air_temperature=sf.t0,
            air_specific_humidity=sf.q0 * g_to_kg,
            surface_pressure=c.p0 * psa,
            wind_reference="lowest_level",
            air_reference="speedy_surface_layer",
            **tiles,
        )


class SpeedyUpwardLongwaveRadiation(SpeedyTermBase):
    """Upward longwave radiation and final radiative heating."""

    name: ClassVar[str] = "speedy_upward_longwave"
    category: ClassVar[str] = "radiation_lw_up"
    # The package-independent radiative fluxes (SpeedyRadiationFluxes).
    provides: ClassVar[tuple[str, ...]] = ("radiation",)

    def __init__(
        self, mod_radcon_params: ModRadConParameters | None = None,
    ):
        """Initialize SpeedyUpwardLongwaveRadiation."""
        super().__init__()
        self.mod_radcon_params = nnx.Param(
            mod_radcon_params or ModRadConParameters.default()
        )

    def __call__(self, state, diagnostics, forcing, terrain):
        data = self._build_data(diagnostics)
        params = _params_with(
            mod_radcon=self.mod_radcon_params.get_value(),
        )

        from jcm.physics.radiation.speedy_longwave import (
            get_upward_longwave_rad_fluxes,
        )
        all_sky_in = data
        tend, data = _call_legacy_speedy(
            get_upward_longwave_rad_fluxes,
            state, data, params, forcing, terrain,
        )
        # The clear-sky OLR: the same upward pass from the same surface
        # emission with the cloud-free transmissivities of the last
        # radiation step (ClearSkyRadiationData). Diagnostic only. The
        # surface term keeps the all-sky reflected downward longwave
        # (1 - emisfc = 2 % of it), a sub-W/m2 cloud signal in the clear sky.
        clear_in = all_sky_in.copy(mod_radcon=all_sky_in.mod_radcon.copy(
            tau2=all_sky_in.clear_sky.tau2, emis2=all_sky_in.clear_sky.emis2))
        _, clear_out = _call_legacy_speedy(
            get_upward_longwave_rad_fluxes,
            state, clear_in, params, forcing, terrain,
        )
        data = data.copy(clear_sky=data.clear_sky.copy(
            olr=clear_out.longwave_rad.ftop))

        diagnostics = _diagnostics_from_data(diagnostics, data)
        diagnostics["radiation"] = SpeedyRadiationFluxes.from_physics_data(
            data, params.mod_radcon.emisfc)
        return tend, diagnostics


class SpeedyVerticalDiffusion(SpeedyTermBase):
    """Vertical diffusion, shallow convection, and super-adiabatic damping."""

    name: ClassVar[str] = "speedy_vertical_diffusion"
    category: ClassVar[str] = "vertical_diffusion"

    def __init__(
        self, vdiff_params: VerticalDiffusionParameters | None = None,
    ):
        """Initialize SpeedyVerticalDiffusion."""
        super().__init__()
        self.params = nnx.Param(vdiff_params or VerticalDiffusionParameters.default())

    def __call__(self, state, diagnostics, forcing, terrain):
        data = self._build_data(diagnostics)
        params = _params_with(vertical_diffusion=self.params.get_value())

        from jcm.physics.vertical_diffusion.speedy_vdiff import get_vertical_diffusion_tend
        tend, data = _call_legacy_speedy(
            get_vertical_diffusion_tend,
            state, data, params, forcing, terrain,
        )

        diagnostics = _diagnostics_from_data(diagnostics, data)
        return tend, diagnostics


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def speedy_physics(parameters: Parameters | None = None, checkpoint_terms: bool = True,
                   diagnose_omega: bool = False, land_model: str | None = None,
                   land_params: LandModelParameters | None = None,
                   slim_params: SlimParameters | None = None,
                   detach_terms: tuple[str, ...] = ()):
    """Create a ComposablePhysics with the standard SPEEDY term ordering.

    Args:
        parameters: Optional Parameters struct. Uses defaults if None.
        checkpoint_terms: Whether to checkpoint terms for memory efficiency.
        diagnose_omega: Append the :class:`~jcm.physics.diagnostics.omega.
            OmegaDiagnostic` term, publishing the dycore's pressure
            vertical velocity [Pa/s] as an ``omega`` output field. Needs
            ``DinosaurDycore(compute_omega=True)`` (Model construction
            fails with a pointed error otherwise; the CLI enables the
            provider automatically).
        land_model: ``"slab"`` (SPEEDY's slab land), ``"prescribed"`` (the
            land temperature is the climatology) or ``"slim"`` (SLIM's soil
            column and buckets; needs ``ForcingData.slim_properties``).
            ``None`` takes :class:`SpeedySurfaceFlux`'s default, the slab,
            which is also what the ``speedy`` Hydra preset runs.
        land_params: The slab land's parameters (``"slab"`` only).
        slim_params: SLIM's constants (``"slim"`` only), held by both the
            forcing term (the albedo) and the surface term.
        detach_terms: Names (``term.name``) of terms to detach from the
            derivative (see
            :class:`~jcm.physics.composable_physics.ComposablePhysics`).

    Returns:
        A ComposablePhysics instance with all SPEEDY terms.

    """
    from jcm.physics.composable_physics import ComposablePhysics

    p = parameters or Parameters.default()

    omega_terms = []
    if diagnose_omega:
        from jcm.physics.diagnostics.omega import OmegaDiagnostic
        omega_terms = [OmegaDiagnostic()]

    return ComposablePhysics(
        terms=[
            SpeedyFlags(),
            SpeedyForcing(
                mod_radcon_params=p.mod_radcon,
                **({} if land_model is None else {"land_model": land_model}),
                slim_params=slim_params,
            ),
            SpeedyHumidity(),
            SpeedyConvection(convection_params=p.convection),
            SpeedyLargeScaleCondensation(condensation_params=p.condensation),
            SpeedyClouds(sw_params=p.shortwave_radiation),
            SpeedyShortwaveRadiation(
                sw_params=p.shortwave_radiation,
                mod_radcon_params=p.mod_radcon,
            ),
            SpeedyDownwardLongwaveRadiation(mod_radcon_params=p.mod_radcon),
            SpeedySurfaceFlux(
                surface_params=p.surface_flux,
                mod_radcon_params=p.mod_radcon,
                # ``None`` leaves the choice to the term's own default, the
                # one place it is made (the Hydra presets rely on it too).
                **({} if land_model is None else {"land_model": land_model}),
                land_params=land_params,
                slim_params=slim_params,
            ),
            SpeedyUpwardLongwaveRadiation(mod_radcon_params=p.mod_radcon),
            SpeedyVerticalDiffusion(vdiff_params=p.vertical_diffusion),
            *omega_terms,
        ],
        checkpoint_terms=checkpoint_terms,
        detach_terms=tuple(detach_terms),
    )
