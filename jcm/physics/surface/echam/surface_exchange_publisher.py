"""ECHAM publisher of the package-independent surface-exchange struct (#754).

Assembles :class:`~jcm.physics.surface.surface_exchange.SurfaceExchange`
from the ECHAM-family diagnostics that already exist — pure publication, no
physics change. It is a separate terminal term (unlike SPEEDY, whose
surface-flux term publishes inline) because the pieces of the contract are
finalized at different points of ECHAM's ``physc`` ordering: the turbulent
fluxes are delivered by the vdiff implicit solve (republished as
``"surface"``), but stratiform precipitation only exists after the cloud
microphysics, which runs *after* the surface term. Composing this publisher
after the microphysics is what guarantees every published field is the
value of the SAME step.
"""

from typing import ClassVar

import jax.numpy as jnp

import jcm.constants as c
from jcm.forcing import ForcingData
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics.surface.echam.surface_types import DIAG_TILE_NAMES
from jcm.physics.surface.surface_exchange import (
    SURFACE_EXCHANGE_KEY,
    SurfaceExchange,
    surface_exchange_output_attrs,
)
from jcm.physics_interface import PhysicsState, PhysicsTendency
from jcm.terrain import TerrainData
from jcm.physics.convection import record as convection_record


def surface_rain_and_snow(clouds, convection, ncols):
    """Rain and snow reaching the surface [kg/m²/s], each ``(ncols,)``.

    Stratiform ``clouds.precip_rain``/``precip_snow`` plus the convective
    ``precip_conv`` split by its snow part ``precip_conv_snow`` (``cuflx``'s
    ``prsfc``/``pssfc``). Either producer may be absent from a trimmed
    composition; it then contributes nothing. A convection record that is
    present must carry both convective fields
    (:data:`~jcm.physics.convection.record.REQUIRED_FIELDS`): the surface
    water budget is closed from them.
    """
    rain = jnp.zeros(ncols)
    snow = jnp.zeros(ncols)
    if clouds is not None:
        rain = rain + clouds.precip_rain.reshape(ncols)
        snow = snow + clouds.precip_snow.reshape(ncols)
    if convection is not None:
        convection_record.require_fields(
            convection, convection_record.REQUIRED_FIELDS,
            consumer="The surface rain/snow split (surface_rain_and_snow)")
        conv = convection.precip_conv.reshape(ncols)
        conv_snow = convection.precip_conv_snow.reshape(ncols)
        rain = rain + conv - conv_snow
        snow = snow + conv_snow
    return rain, snow


class EchamSurfaceExchange(PhysicsTerm):
    """Publish the #754 coupling contract from the ECHAM diagnostics.

    Zero tendencies — this is a diagnostics-only terminal term. Every
    guaranteed field is filled from the fluxes the column actually
    received this step:

    - turbulent fluxes and evaporation from ``"surface"`` (the
      vdiff-delivered values ``EchamSurface`` republishes; in forced mode
      these carry the prescribed fluxes, so the published struct echoes
      what the coupler fed in — the closed loop);
    - the surface radiation balance, and the downward shortwave and
      longwave it is built from, from ``"radiation"``;
    - the air the surface-layer solve used as its reference, the lowest
      model level (``air_reference="lowest_level"``, the level ``air_density``
      and ``air_potential_temperature`` describe), and the surface pressure.
      Not the 2 m diagnostics: those are a linear blend between the surface
      and the lowest level (jax-gcm#1148), mostly the surface temperature a
      coupled sea ice is meant to compute;
    - precipitation as stratiform (``clouds.precip_rain + precip_snow``)
      plus convective (``convection.precip_conv``);
    - the 10 m wind vector and speed from ``"vertical_diffusion"`` (ECHAM
      ``u10``/``v10``/``wind10``, ``wind_reference="10m"``), grid mean and
      per tile with the tile fractions it was weighted by. The wind is the
      atmosphere's own in forced mode too: vdiff diagnoses it before its
      surface-coupling branch.
    - ``wind_speed_relative_to_current``, ECHAM's open-water ``wind10w``:
      the same 10 m reduction applied to the wind RELATIVE to the ocean
      surface current (``ForcingData.ocean_u/ocean_v``, jax-gcm#915),
      distinct from ``wind_speed_tile``'s water entry (absolute wind).

    The optional rain/snow split is filled: stratiform rain and snow from
    the microphysics plus the convective snow ``cuflx`` carries to the
    surface (``convection.precip_conv_snow``, ECHAM's ``ssfc``; the rest of
    ``precip_conv`` is rain). The per-tile
    FLUX fields stay ``None`` because ECHAM's per-tile explicit fluxes are
    not consistent with the delivered grid mean from the implicit solve;
    the per-tile wind fields are filled, since the grid-mean 10 m wind is
    by construction their fraction-weighted sum. The tile axis is the vdiff
    surface tiles, ``tile_names = ("water", "sea_ice", "land")``.

    Only the surface exchange itself is a hard dependency: ``"surface"`` and
    ``"vertical_diffusion"`` (the delivered fluxes + 10 m wind) and
    ``"pressure_full"``. Radiation and precipitation are read OPTIONALLY via
    ``diagnostics.get`` so a trimmed composition that drops them — e.g. the
    surface+vdiff single-column boundary-layer cases — still composes and
    runs; there the radiative term of ``net_heat_flux`` and the
    ``precipitation`` sum degrade to zero (the published struct is unused in
    those runs). A full ECHAM package always carries radiation and the cloud
    /convection precip, so the contract is complete in every real run.
    """

    name: ClassVar[str] = "echam_surface_exchange"
    category: ClassVar[str] = "surface_exchange"
    requires: ClassVar[tuple[str, ...]] = (
        "surface", "vertical_diffusion", "pressure_full", "surface_pressure",
    )
    # Literal string (== SURFACE_EXCHANGE_KEY) so the requires-audit's AST
    # walk can evaluate the tuple.
    provides: ClassVar[tuple[str, ...]] = ("surface_exchange",)
    # ``"clouds"``, ``"convection"`` and ``"radiation"`` are same-step (this
    # term runs after the microphysics, convection and radiation terms in
    # the default order) but composition-OPTIONAL with a documented
    # zero-degrade fallback (class docstring: "Radiation and precipitation
    # are read OPTIONALLY ... so a trimmed composition ... still composes
    # and runs"), e.g. the surface+vdiff single-column boundary-layer case
    # (jax-gcm#673).
    optional_requires: ClassVar[tuple[str, ...]] = (
        "clouds", "convection", "radiation",
    )
    # Tile order of the vdiff surface tiles the wind tiles are published on.
    tile_names: ClassVar[tuple[str, ...]] = DIAG_TILE_NAMES
    output_attrs: ClassVar = surface_exchange_output_attrs(
        "10m", tile_names=tile_names, air_reference="lowest_level")

    def __call__(
        self,
        state: PhysicsState,
        diagnostics: dict,
        forcing: ForcingData,
        terrain: TerrainData,
    ) -> tuple[PhysicsTendency, dict]:
        """Assemble and publish the SurfaceExchange struct; zero tendencies."""
        _nlev, ncols = state.temperature.shape

        surface = diagnostics["surface"]
        vdiff = diagnostics["vertical_diffusion"]
        # Optional in a trimmed (surface+vdiff) composition; present in every
        # full ECHAM package (see the class docstring).
        radiation = diagnostics.get("radiation")
        clouds = diagnostics.get("clouds")
        convection = diagnostics.get("convection")

        shf = surface.sensible_heat_flux.reshape(ncols)
        lhf = surface.latent_heat_flux.reshape(ncols)
        # Net downward surface radiation, both bands (zero when radiation is
        # trimmed out — the struct is unused in that case).
        if radiation is not None:
            sw_down = radiation.surface_sw_down.reshape(ncols)
            lw_down = radiation.surface_lw_down.reshape(ncols)
            rad_net_down = (
                (sw_down - radiation.surface_sw_up.reshape(ncols))
                + (lw_down - radiation.surface_lw_up.reshape(ncols))
            )
        else:
            sw_down = lw_down = rad_net_down = jnp.zeros(ncols)

        # Total precipitation = stratiform (clouds) + convective, each read
        # only if its term is composed.
        rain, snow = surface_rain_and_snow(clouds, convection, ncols)
        precipitation = rain + snow

        # Lowest-model-level thermodynamics for external bulk-flux
        # algorithms (#301 discussion). Physics-internal frame is
        # top-first: index -1 = lowest level.
        p_bot = diagnostics["pressure_full"][-1].reshape(ncols)
        t_bot = state.temperature[-1].reshape(ncols)
        q_bot = state.specific_humidity[-1].reshape(ncols)

        exchange = SurfaceExchange(
            # SHF/LHF are positive up, so the into-surface net flux
            # subtracts them from the absorbed radiation.
            net_heat_flux=rad_net_down - shf - lhf,
            sensible_heat_flux=shf,
            latent_heat_flux=lhf,
            evaporation=surface.evaporation.reshape(ncols),
            precipitation=precipitation,
            precip_rain=rain,
            precip_snow=snow,
            # momentum_flux_u/v are ALREADY the downward momentum flux into
            # the surface (positive with the wind; the delivered column
            # momentum change is their negative — verified against the
            # column-integrated vdiff tendency, and see the diagnosis in
            # tte_tke/matrix_solver.py::_momentum_stress), which is
            # exactly the contract sign. No flip, unlike SPEEDY's
            # on-the-atmosphere ``ustr``.
            stress_u=surface.momentum_flux_u.reshape(ncols),
            stress_v=surface.momentum_flux_v.reshape(ncols),
            wind_speed=vdiff.wind_10m.reshape(ncols),
            wind_u=vdiff.wind_10m_u.reshape(ncols),
            wind_v=vdiff.wind_10m_v.reshape(ncols),
            air_density=p_bot / (c.rd * t_bot * (1.0 + c.vtmpc1 * q_bot)),
            air_potential_temperature=t_bot * (c.p0 / p_bot) ** c.akap,
            downward_shortwave_flux=sw_down,
            downward_longwave_flux=lw_down,
            air_temperature=t_bot,
            air_specific_humidity=q_bot,
            surface_pressure=diagnostics["surface_pressure"].reshape(ncols),
            wind_reference="10m",
            air_reference="lowest_level",
            tile_names=self.tile_names,
            tile_fraction=vdiff.surface_fraction.reshape(ncols, -1),
            wind_u_tile=vdiff.wind_10m_u_tile.reshape(ncols, -1),
            wind_v_tile=vdiff.wind_10m_v_tile.reshape(ncols, -1),
            wind_speed_tile=vdiff.wind_10m_tile.reshape(ncols, -1),
            # Open-water speed relative to the ocean surface current
            # (ECHAM's wind10w, jax-gcm#915); see vdiff's own field comment
            # for why this is distinct from wind_speed_tile's water entry.
            wind_speed_relative_to_current=(
                vdiff.wind_10m_current_relative.reshape(ncols)),
        )

        tendency = PhysicsTendency.zeros(state.temperature.shape)
        return tendency, {**diagnostics, SURFACE_EXCHANGE_KEY: exchange}
