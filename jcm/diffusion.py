"""Horizontal-diffusion configuration and filter builders.

``DiffusionFilter`` stores the time-scales and spectral orders used to damp
divergence, vorticity+humidity, and temperature after each dynamics step.

``level_dependent_scaling`` builds a ``(nlev, 1, lat_modes)`` scaling array
suitable for elementwise multiplication against a spectral state of shape
``(nlev, lon_modes, lat_modes)``. Use it to mimic ECHAM's per-level
hyperdiffusion order — del² at TOA, del⁴/⁶/⁸ going down — which keeps the
stratosphere well-damped without over-smoothing the troposphere.

:meth:`DiffusionFilter.echam_lmidatm` reproduces those ECHAM ``lmidatm``
profiles for a ``(truncation, layers)`` grid; see its docstring for how the
reference tables are indexed and what happens off them.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import Optional

import jax.numpy as jnp
import numpy as np
import tree_math
from jax import tree_util

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ECHAM6 lmidatm hyperdiffusion reference tables
# ---------------------------------------------------------------------------
#
# Base damping timescale ``dampth`` in hours, from ECHAM6.3 ``setdyn.f90``.
# This is the e-folding time applied at the truncation limit: the damping
# built below reduces exactly to ``exp(-dt/dampth)`` at ``n = nn`` (see
# :func:`level_dependent_scaling`), so the table is directly comparable with
# the SPEEDY-style uniform timescales in :meth:`DiffusionFilter.default`.
_ECHAM_DAMPTH_HOURS = {31: 12.0, 63: 7.0, 127: 1.5, 255: 0.5}

# Per-level hyperdiffusion orders from ECHAM6.3 ``mo_hdiff.f90::sudif``,
# keyed by ``(truncation, layers)`` and stored top-first as
# ``(n_levels, order)`` runs — order 1 is del², 2 del⁴, 3 del⁶, 4 del⁸.
#
# These are *level-index* tables in the reference, and they transfer verbatim
# because jcm's hybrid grids ARE ECHAM's: the pressures our L47/L95 tables put
# at each transition reproduce the ones ECHAM annotates in ``sudif`` (L47
# jk=4/7/9 → 0.2315/1.2153/2.9571 hPa vs "~0.23/1.22/2.96"; L95 jk=10/20/25 →
# 0.1503/0.7680/1.5001 hPa vs "~0.15/0.77/1.50"). A pressure-based rule would
# be *less* faithful, not more — ECHAM does not place these transitions at the
# same pressures on L47 and L95, so no single pressure rule reproduces both.
# For a table that is NOT one of ECHAM's grids there is no index table to
# transfer, so :func:`echam_lmidatm_orders` maps ECHAM's profile onto it by
# reference pressure instead (:func:`_orders_by_reference_pressure`); these
# tables stay the exact answer for the two built-in grids.
#
# Note that the profile depends on truncation as well as level count: on L95
# ECHAM stops at del⁶ for nn >= 127 but goes to del⁸ at nn = 63. Higher
# horizontal resolution gets the *lower* maximum order.
_ECHAM_LMIDATM_ORDERS = {
    (31, 47): ((4, 1), (3, 2), (2, 3), (2, 4), (36, 5)),
    (63, 47): ((4, 1), (3, 2), (2, 3), (38, 4)),
    (63, 95): ((10, 1), (10, 2), (5, 3), (70, 4)),
    (127, 95): ((10, 1), (15, 2), (70, 3)),
    (255, 95): ((10, 1), (15, 2), (70, 3)),
}

#: Level counts for which an ECHAM ``lmidatm`` order profile exists.
ECHAM_LMIDATM_LAYERS = frozenset(nlev for _, nlev in _ECHAM_LMIDATM_ORDERS)


def _check_truncation(truncation: int) -> None:
    """Reject non-positive truncations before they reach ``math.log``.

    Both selection rules are logarithmic in truncation, so a missing or zero
    ``grid.spectral_truncation`` would otherwise surface as a bare
    ``math domain error`` with no indication of which config key was empty.
    """
    if truncation <= 0:
        raise ValueError(
            f"spectral truncation must be positive to select an ECHAM "
            f"hyperdiffusion profile, got {truncation!r}; check "
            "grid.spectral_truncation."
        )


def echam_dampth_hours(truncation: int) -> float:
    """ECHAM ``dampth`` for ``truncation``, in hours.

    Exact for the truncations ECHAM tabulates (T31/T63/T127/T255); otherwise
    a power law in truncation fitted to the bracketing pair, which is how the
    reference values themselves scale (T63→T127 is ``τ ∝ nn**-2.20``). Off
    the ends of the table the nearest segment's slope is extrapolated.

    Deriving rather than hard-coding is deliberate: the previously hard-coded
    T85 value (3 h) was an eyeballed extrapolation that did not sit on ECHAM's
    own T63→T127 slope, and there was nothing at all for T106/T119.

    Raises:
        ValueError: if ``truncation`` is not positive.

    """
    _check_truncation(truncation)
    if truncation in _ECHAM_DAMPTH_HOURS:
        return _ECHAM_DAMPTH_HOURS[truncation]
    anchors = sorted(_ECHAM_DAMPTH_HOURS)
    below = [nn for nn in anchors if nn < truncation]
    above = [nn for nn in anchors if nn > truncation]
    if not below:                       # below T31: extrapolate the first leg
        lo, hi = anchors[0], anchors[1]
    elif not above:                     # above T255: extrapolate the last leg
        lo, hi = anchors[-2], anchors[-1]
    else:
        lo, hi = below[-1], above[0]
    exponent = (math.log(_ECHAM_DAMPTH_HOURS[hi] / _ECHAM_DAMPTH_HOURS[lo])
                / math.log(hi / lo))
    return _ECHAM_DAMPTH_HOURS[lo] * (truncation / lo) ** exponent


def _nearest_tabulated_truncation(truncation: int, candidates) -> int:
    """Return the tabulated truncation nearest ``truncation`` in log space."""
    return min(candidates, key=lambda nn: abs(math.log(truncation / nn)))


def _expand_orders(runs) -> list:
    """``(count, order)`` runs, top first, as a flat per-level list."""
    orders: list = []
    for count, order in runs:
        orders.extend([order] * count)
    return orders


def _orders_by_reference_pressure(truncation: int, levels) -> jnp.ndarray:
    """Per-level orders for a user hybrid table, mapped from ECHAM by pressure.

    ECHAM tabulates the ``lmidatm`` orders per *level index* of its own grids
    (:data:`_ECHAM_LMIDATM_ORDERS`), so a table that is not one of those grids
    has no entry of its own. Its levels are given the order of the ECHAM level
    that lies at the same pressure: each level's mid-point pressure at the
    reference surface pressure
    (:func:`jcm.physics.coords_util.reference_pressure_pa`, the pressure jcm
    assigns a full level everywhere) is matched to the nearest ECHAM
    mid-level in log pressure. The orders are properties of height in the
    atmosphere (the strongest damping where the modes of the top levels need
    it), which a level index only stands for on ECHAM's own grid, so a
    thinned or re-spaced table keeps the damping each part of the column
    would have had in ECHAM. A table made of a subset of ECHAM's interfaces
    gets, level by level, the order of the ECHAM level it spans the middle of.

    The source profile is the tabulated truncation nearest ``truncation`` in
    log space, as for the built-in grids; where ECHAM tabulates both L47 and
    L95 at that truncation (T63) the L95 profile is the source, because its 95
    mid-levels sample the pressure axis (and so the order transitions at 0.15,
    0.77 and 1.5 hPa) at finer resolution than the 47 do. The transitions of
    the two profiles lie within a factor of two in pressure of each other
    (``mo_hdiff.f90::sudif``'s own annotations: L47 ~0.23/1.22/2.96 hPa, L95
    ~0.15/0.77/1.50 hPa), so the choice moves a boundary by at most a few
    levels. Ties in log pressure resolve to the upper (lower-order) level.
    """
    import numpy as np

    from jcm.physics.coords_util import reference_pressure_pa
    from jcm.physics.echam.echam_levels import get_echam_levels

    nearest = _nearest_tabulated_truncation(
        truncation, {nn for nn, _ in _ECHAM_LMIDATM_ORDERS})
    source_layers = max(nlev for nn, nlev in _ECHAM_LMIDATM_ORDERS if nn == nearest)
    source_orders = np.asarray(_expand_orders(
        _ECHAM_LMIDATM_ORDERS[(nearest, source_layers)]), dtype=np.int32)

    p_source = reference_pressure_pa(get_echam_levels(source_layers))
    p_user = reference_pressure_pa(levels)
    distance = np.abs(np.log(p_user[:, None]) - np.log(p_source[None, :]))
    return jnp.asarray(source_orders[np.argmin(distance, axis=1)], dtype=jnp.int32)


def echam_lmidatm_orders(truncation: int, layers: int, levels=None) -> jnp.ndarray:
    """Per-level hyperdiffusion orders for ``(truncation, layers)``.

    Truncations ECHAM does not tabulate borrow the profile of the nearest
    tabulated truncation *in log space* — the natural metric when the tables
    themselves are spaced by factors of two. That rule keeps T85L47 on the
    T63L47 profile (as before this function existed) and puts T106L95 and
    T119L95 on the T127L95 profile.

    ``levels`` (optional ``HybridCoordinates``) is the vertical grid the
    orders are for. When it is one of the built-in tables, or omitted, the
    ``(truncation, layers)`` tables above are the answer. When it is any
    other table, each level takes the order of the ECHAM level nearest it in
    reference pressure (:func:`_orders_by_reference_pressure`), whatever its
    level count.

    Raises:
        ValueError: if ``truncation`` is not positive, if ``levels`` has a
            different layer count than ``layers``, or (no ``levels``, or the
            built-in table) no ECHAM profile exists for ``layers`` at all.

    """
    _check_truncation(truncation)
    if levels is not None:
        from jcm.physics.echam.echam_levels import is_builtin_table
        if int(levels.layers) != int(layers):
            raise ValueError(
                f"layers={layers} but the hybrid levels have {levels.layers}.")
        if not is_builtin_table(levels):
            return _orders_by_reference_pressure(truncation, levels)
    candidates = [nn for nn, nlev in _ECHAM_LMIDATM_ORDERS if nlev == layers]
    if not candidates:
        raise ValueError(
            f"No ECHAM lmidatm hyperdiffusion profile for {layers} levels; "
            f"mo_hdiff.f90::sudif defines profiles for "
            f"{sorted(ECHAM_LMIDATM_LAYERS)} levels only."
        )
    nearest = _nearest_tabulated_truncation(truncation, candidates)
    orders = _expand_orders(_ECHAM_LMIDATM_ORDERS[(nearest, layers)])
    return jnp.asarray(orders, dtype=jnp.int32)


@tree_math.struct
class DiffusionFilter:
    """Hyperdiffusion configuration.

    The three (timescale, order) pairs control divergence, vorticity+humidity,
    and temperature damping respectively.

    Set ``level_orders_div`` / ``..._vor_q`` / ``..._temp`` to a 1-D array of
    per-level orders (length ``nlev``) to activate the ECHAM-style
    level-dependent hyperdiffusion. When left ``None`` the scalar ``..._order``
    is used for every level.
    """

    vor_q_timescale: jnp.float_  # s
    vor_q_order: jnp.int_        # uniform order when vor_q level_orders is None
    temp_timescale: jnp.float_
    temp_order: jnp.int_
    div_timescale: jnp.float_
    div_order: jnp.int_

    # Timescale of the humidity (and every other spectral tracer) damping when
    # it is set apart from vorticity. ``None`` (the default) keeps ECHAM's and
    # SPEEDY's single ``vor_q`` filter for vorticity and tracers together; a
    # value splits it into a vorticity filter (``vor_q_timescale``) and a
    # tracer filter (this timescale), both of order ``vor_q_order`` and the
    # ``level_orders_vor_q`` profile. Set through :meth:`with_field_scales`.
    q_timescale: Optional[float] = None
    # Order of the tracer damping when it differs from ``vor_q_order``
    # (``None``: the same order as vorticity). Like ``q_timescale`` it splits
    # the shared filter; set through :meth:`with_field_orders`.
    q_order: Optional[int] = None

    # Optional per-level orders. Shape (nlev,). Leave None for uniform order.
    level_orders_div: Optional[jnp.ndarray] = None
    level_orders_vor_q: Optional[jnp.ndarray] = None
    level_orders_temp: Optional[jnp.ndarray] = None

    # Whether the zonal mean (zonal wavenumber m = 0) is diffused. ECHAM's
    # middle-atmosphere setup (``lmidatm``) leaves it alone at every level
    # (``mo_hdiff.f90::hdiff``: ``IF (lmidatm .AND. mymsp(is)==0) CYCLE``), so
    # the radiatively and wave-driven zonal-mean jets and temperature of the
    # stratosphere and mesosphere are not smoothed by the ∇² of the top
    # levels; the SPEEDY default diffuses every wavenumber. ``None`` means
    # True (diffuse it). The exemption covers every modal field the filters
    # touch. Humidity is a gridpoint (nodal) field under the semi-Lagrangian
    # core, as ECHAM's is, and the filters never see it; a spectral humidity
    # (the Eulerian core, or ``dycore.nodal_humidity: false``) is covered.
    diffuse_zonal_mean: Optional[bool] = None

    # Whether the kinetic energy the divergence and vorticity diffusion
    # removes is returned as heat where it is removed (CAM's closure:
    # ``prim_advance_mod.F90::advance_hypervis`` in CAM-SE, ``difcor`` in the
    # Eulerian core). ``None`` leaves the choice
    # to the physics (``Physics.preferred_frictional_heating``; off when it
    # states none): SPEEDY's host asks for it, the ECHAM hosts do not, as
    # ECHAM's ``hdiff`` returns nothing. See
    # :meth:`jcm.dycore.dinosaur.dycore.DinosaurDycore.resolve_frictional_heating`.
    frictional_heating: Optional[bool] = None

    # Upper-level dissipation of SPEEDY's ``time_stepping.f90::step``
    # ("Stratospheric diffusion and zonal wind damping"); see
    # :func:`upper_level_weights` and
    # :meth:`jcm.dycore.dinosaur.dycore.DinosaurDycore._make_upper_dissipation_filter`.
    # Each is ``None`` (term off, the default, and the model is then
    # bit-identical to one without the field) or a positive timescale in
    # seconds. ``upper_drag_timescale`` is ``tdrs``, the e-folding time of a
    # linear drag on the zonal-mean (m = 0) vorticity and divergence at full
    # strength in the top layer; ``upper_diffusion_timescale`` is ``thds``,
    # the e-folding time of an extra del^2 diffusion of vorticity, divergence
    # and temperature at the largest wavenumber of the truncation.
    # ``upper_taper_sigma`` is the sigma at which both strengths have
    # tapered linearly to zero (``None``: the top layer only, SPEEDY's own
    # extent).
    upper_drag_timescale: Optional[float] = None
    upper_diffusion_timescale: Optional[float] = None
    upper_taper_sigma: Optional[float] = None

    @classmethod
    def default(cls):
        """SPEEDY defaults (temp 24h, vor_q 12h, div 2h); uniform order."""
        return cls(
            div_timescale=2 * 60 * 60,
            div_order=1,
            vor_q_timescale=12 * 60 * 60,
            vor_q_order=2,
            temp_timescale=24 * 60 * 60,
            temp_order=2,
        )

    @classmethod
    def echam_t85_l47(cls):
        """ECHAM ``lmidatm`` profile for T85 x 47 levels.

        Thin wrapper over :meth:`echam_lmidatm` retained for callers that pin
        a named profile.
        """
        return cls.echam_lmidatm(truncation=85, layers=47)

    @classmethod
    def echam_t63_l47(cls):
        """ECHAM ``lmidatm`` profile for T63 x 47 levels — the tuned target.

        Thin wrapper over :meth:`echam_lmidatm`. This is the one combination
        the reference tabulates exactly on both axes (``dampth = 7 h``, orders
        ``[del²]*4 + [del⁴]*3 + [del⁶]*2 + [del⁸]*38``), so it doubles as the
        fidelity anchor for the derived cases.
        """
        return cls.echam_lmidatm(truncation=63, layers=47)

    @classmethod
    def echam_lmidatm(cls, truncation: int, layers: int, levels=None):
        """ECHAM6.3 ``lmidatm`` level-dependent hyperdiffusion for a grid.

        Combines the ``setdyn.f90`` base timescale (:func:`echam_dampth_hours`)
        with the ``mo_hdiff.f90::sudif`` per-level order profile
        (:func:`echam_lmidatm_orders`) — del² near the model top grading to
        del⁶/del⁸ below, which damps the stratosphere hard without
        over-smoothing the troposphere.

        Like ECHAM's ``hdiff`` under ``lmidatm``, the profile leaves the zonal
        mean (m = 0) undiffused at every level (``diffuse_zonal_mean=False``).
        ECHAM's other ``lmidatm`` branch, ``damhih`` (a thousandfold
        diffusion at wavenumbers whose advective Courant number ``n·vmax·Δt/a``
        exceeds one), is a stability device of its Eulerian leapfrog advection
        and has no counterpart here: the dinosaur core advects
        semi-Lagrangian, which has no such Courant limit.

        Args:
            truncation: spectral truncation (``nn``).
            layers: number of vertical levels (``nlev``). Must be one of
                :data:`ECHAM_LMIDATM_LAYERS` unless ``levels`` is given.
            levels: optional ``HybridCoordinates`` of the grid. A user table
                (anything but the built-in L47/L95) takes each level's order
                from the ECHAM level nearest it in reference pressure, so any
                level count is accepted (:func:`echam_lmidatm_orders`).

        Raises:
            ValueError: if ECHAM defines no profile for ``layers`` and no
                ``levels`` table was given.

        """
        level_orders = echam_lmidatm_orders(truncation, layers, levels)
        base_tau = echam_dampth_hours(truncation) * 3600.0
        return cls(
            # Effective timescale for each variable is ``base_tau * factor``;
            # factors match ECHAM's difvo / difd / dift proportions
            # (``mo_hdiff.f90``: ``difd = 5*difvo``, ``dift = 0.4*difvo``).
            div_timescale=base_tau / 5.0,        # divergence 5x stronger
            div_order=1,
            vor_q_timescale=base_tau,            # vorticity baseline
            vor_q_order=2,
            temp_timescale=base_tau / 0.4,       # temperature 2.5x weaker
            temp_order=2,
            level_orders_div=level_orders,
            level_orders_vor_q=level_orders,
            level_orders_temp=level_orders,
            diffuse_zonal_mean=False,
        )

    @classmethod
    def auto(cls, truncation: int, layers: int, vertical: str, levels=None):
        """Resolution-aware default filter for a grid.

        When the grid is a hybrid grid with a level count ECHAM tabulates
        (L47 or L95), return the ECHAM ``lmidatm`` level-dependent profile
        for that ``(truncation, layers)`` — del² near the model top grading
        to del⁶/del⁸ below, with the ``setdyn.f90`` base timescale. That's
        the stability stack these grids were tuned for in ECHAM, and it is
        what the L95 middle-atmosphere grids exist to exploit. A hybrid grid
        given as a user table (``levels``) gets the same profile mapped onto
        its levels by reference pressure (:func:`echam_lmidatm_orders`), at
        any level count. Any other grid — SPEEDY T31L8, Held-Suarez, a hybrid
        grid at an untabulated level count and no table — gets the uniform
        SPEEDY del² profile, with a warning in the hybrid case since that is
        unlikely to be what was intended (#579).

        ``vertical`` is the grid's vertical-coordinate kind (``"hybrid"`` or
        ``"sigma"``); ``levels`` the hybrid table when one is known.
        """
        # Match on the (vertical=hybrid, layers) pair so this fires for every
        # ECHAM-family grid at any truncation — and stays inert for SPEEDY
        # T31L8 / Held-Suarez, which have their own tuned uniform damping.
        if vertical == "hybrid" and levels is not None:
            return cls.echam_lmidatm(truncation, layers, levels)
        if vertical == "hybrid" and layers in ECHAM_LMIDATM_LAYERS:
            return cls.echam_lmidatm(truncation, layers)
        if vertical == "hybrid":
            logger.warning(
                "diffusion.kind=auto found no ECHAM lmidatm profile for a "
                "hybrid grid with %d levels, so this run uses the uniform "
                "SPEEDY profile (24h temp / 12h vor_q / 2h div). ECHAM "
                "profiles exist for %s levels. Set diffusion.kind "
                "explicitly to silence this.",
                layers, sorted(ECHAM_LMIDATM_LAYERS),
            )
        return cls.default()

    def validate_layers(self, layers: int) -> None:
        """Raise if a level-dependent profile does not match the grid.

        A level-dependent profile is a per-level array, so pinning one whose
        length does not match the grid fails later inside the spectral filter
        as an opaque broadcast error ("(95, 213, 108) vs (47,)"). Catch it
        here, where the actual mismatch can be named (#579).
        """
        n_orders = (None if self.level_orders_temp is None
                    else len(self.level_orders_temp))
        if n_orders is not None and layers and n_orders != layers:
            raise ValueError(
                f"diffusion profile has {n_orders} levels but the grid has "
                f"{layers} levels. Use diffusion.kind=auto (or "
                "'echam_lmidatm') to get the profile matching this grid, or "
                "'default' for the uniform SPEEDY profile."
            )

    def scaled(self, scale: float) -> "DiffusionFilter":
        """Return a copy with all the timescales multiplied by ``scale``.

        ``scale == 1.0`` returns ``self`` unchanged (identity), so the
        SPEEDY-tuned configs stay bit-for-bit as before.
        """
        if scale == 1.0:
            return self
        return dataclasses.replace(
            self,
            div_timescale=self.div_timescale * scale,
            vor_q_timescale=self.vor_q_timescale * scale,
            temp_timescale=self.temp_timescale * scale,
            q_timescale=(None if self.q_timescale is None
                         else self.q_timescale * scale),
        )

    def with_field_scales(
        self,
        temperature: float = 1.0,
        vorticity: float = 1.0,
        humidity: float = 1.0,
        divergence: float = 1.0,
    ) -> "DiffusionFilter":
        """Return a copy with each field's damping timescale scaled separately.

        Each argument multiplies that field's e-folding time at the largest
        wavenumber (a value above 1 damps it more weakly), as ECHAM sets
        ``difvo``, ``difd``, ``dift`` and the humidity diffusion
        independently (``setdyn.f90`` / ``mo_hdiff.f90``). ``humidity`` also
        governs every other spectral tracer, which this filter has always
        damped together with humidity. When ``vorticity`` and ``humidity``
        differ the shared ``vor_q`` filter is split in two
        (:attr:`q_timescale`); when they are equal it stays one filter, so
        all-1.0 arguments return ``self`` and the compiled model is untouched.
        The result composes with :meth:`scaled`.
        """
        if temperature == vorticity == humidity == divergence == 1.0:
            return self
        q_tau = None
        if humidity != vorticity:
            base_q = (self.vor_q_timescale if self.q_timescale is None
                      else self.q_timescale)
            q_tau = base_q * humidity
        elif self.q_timescale is not None:
            q_tau = self.q_timescale * humidity
        return dataclasses.replace(
            self,
            div_timescale=self.div_timescale * divergence,
            vor_q_timescale=self.vor_q_timescale * vorticity,
            temp_timescale=self.temp_timescale * temperature,
            q_timescale=q_tau,
        )

    def with_field_orders(
        self,
        temperature: Optional[int] = None,
        vorticity: Optional[int] = None,
        humidity: Optional[int] = None,
        divergence: Optional[int] = None,
    ) -> "DiffusionFilter":
        """Return a copy with the Laplacian power of chosen fields replaced.

        An order ``p`` damps total wavenumber ``n`` by
        ``exp(-dt/tau * (n(n+1)/(N(N+1)))**p)``, i.e. ``del^(2p)``: 1 is del^2,
        2 del^4, 4 del^8. The timescale ``tau`` stays the e-folding time at
        the truncation limit ``N``, so a higher order leaves the smallest
        scales as strongly damped and spares the larger ones. SPEEDY's own
        ``horizontal_diffusion.f90`` uses ``p = 4`` (``npowhd``) for vorticity,
        temperature and divergence. ``None`` keeps a field's order; all
        ``None`` returns ``self``. Humidity keeps its present order when only
        vorticity is changed, so the shared filter is split only if the two
        then differ. Applies to the uniform-order profiles; a level-dependent
        (ECHAM ``lmidatm``) profile already fixes each level's order, so
        asking to override one raises ``ValueError``.
        """
        if temperature is None and vorticity is None \
                and humidity is None and divergence is None:
            return self
        for orders, fields in ((self.level_orders_div, divergence),
                               (self.level_orders_vor_q, (vorticity, humidity)),
                               (self.level_orders_temp, temperature)):
            asked = fields if isinstance(fields, tuple) else (fields,)
            if orders is not None and any(f is not None for f in asked):
                raise ValueError(
                    "diffusion.field_order overrides a uniform-order profile; "
                    "this profile has per-level orders (ECHAM lmidatm). Use "
                    "diffusion.kind=default.")
        q_old = self.vor_q_order if self.q_order is None else self.q_order
        vor_new = self.vor_q_order if vorticity is None else vorticity
        q_new = q_old if humidity is None else humidity
        split = (q_new != vor_new) or self.q_timescale is not None
        return dataclasses.replace(
            self,
            div_order=self.div_order if divergence is None else divergence,
            vor_q_order=vor_new,
            temp_order=self.temp_order if temperature is None else temperature,
            q_order=q_new if split else None,
        )

    @property
    def has_upper_dissipation(self) -> bool:
        """Whether the upper drag or the upper extra diffusion is on."""
        return (self.upper_drag_timescale is not None
                or self.upper_diffusion_timescale is not None)

    @property
    def diffuses_zonal_mean(self) -> bool:
        """Whether the m = 0 coefficients are diffused (``None`` → True)."""
        return self.diffuse_zonal_mean is None or bool(self.diffuse_zonal_mean)

    def isnan(self):
        return tree_util.tree_map(
            lambda x: jnp.isnan(x) if hasattr(x, "shape") else jnp.asarray(False),
            self,
        )


def level_dependent_scaling(
    eigenvalues: jnp.ndarray,
    timescale: float,
    orders_per_level: jnp.ndarray,
    time_step: float,
) -> jnp.ndarray:
    """Build a per-level spectral damping scaling.

    Returns an array of shape ``(nlev, 1, lat_modes)`` such that element-wise
    multiplication against a spectral state of shape
    ``(nlev, lon_modes, lat_modes)`` applies the correct level-dependent
    hyperdiffusion damping per time step.

    For each level ``k`` with order ``p_k``:

        scaling[k, 0, n] = exp( -(dt/timescale) * (|eig[n]| / max|eig|) ** p_k )

    Algebraically equivalent to the textbook formulation
    ``exp(-dt/(τ·|eig_max|^p) · |eig|^p)`` but float-stable: the
    eigenvalues ``|eig|`` are O(1e-10) (nondimensional Laplacian
    eigenvalues for spherical harmonics), so for ``p=4`` the textbook
    form computes ``|eig_max|^4 ≈ 1e-40``, which underflows in float32
    to 0 → ``dt/0 = inf`` → ``inf · 0 = NaN`` in the leading-edge
    coefficient. Computing the ``|eig|/|eig_max|`` ratio first keeps the
    intermediate in ``[0, 1]``.

    Args:
        eigenvalues: Negative-definite Laplacian eigenvalues from
            ``grid.laplacian_eigenvalues``; shape ``(lat_modes,)``.
        timescale: Damping timescale in seconds (applied at the largest
            wavenumber).
        orders_per_level: Integer array of per-level orders; shape ``(nlev,)``.
        time_step: Model time step in seconds.

    Returns:
        ``(nlev, 1, lat_modes)`` scaling.

    """
    pos_eig = jnp.abs(eigenvalues)                                  # (lat_modes,)
    # ``.max()`` rather than ``[-1]``: under SPMD the modal axis is padded with
    # zeros so it divides evenly across devices, and those zeros land on the
    # last index. ``[-1]`` would then read 0 and blow up the normalisation;
    # ``max(|eig|)`` is the true largest-wavenumber eigenvalue either way
    # (padding zeros never exceed a real magnitude).
    pos_eig_max = pos_eig.max()                                     # scalar
    p = orders_per_level[:, None].astype(jnp.float32)               # (nlev, 1)
    norm_eig = pos_eig[None, :] / pos_eig_max                       # (1, lat_modes), in [0, 1]
    pow_norm = norm_eig ** p                                        # (nlev, lat_modes)
    return jnp.exp(-(time_step / timescale) * pow_norm)[:, None, :]


def uniform_scaling(
    eigenvalues: jnp.ndarray,
    timescale: float,
    order: int,
    time_step: float,
) -> jnp.ndarray:
    """Uniform-order damping scaling, shape ``(lat_modes,)``.

    Equivalent to ``dinosaur.filtering.horizontal_diffusion_filter`` with a
    single ``(timescale, order)``. Float-stable rewrite — see
    :func:`level_dependent_scaling` for the underflow note (matters
    once ``order >= 4``).
    """
    pos_eig = jnp.abs(eigenvalues)
    # ``.max()`` not ``[-1]`` — robust to the zero-padding of the modal axis
    # under SPMD sharding (see :func:`level_dependent_scaling`).
    norm_eig = pos_eig / pos_eig.max()
    return jnp.exp(-(time_step / timescale) * norm_eig ** order)


def upper_level_weights(sigma_centres, taper_sigma=None) -> np.ndarray:
    """Vertical profile of the upper-level dissipation, top-first, in [0, 1].

    SPEEDY applies its stratospheric drag and extra diffusion to the single
    top layer (``time_stepping.f90::step``: ``vordt(1,n,1)``). This is that
    profile generalised to any level count: weight 1 in the top layer and,
    when ``taper_sigma`` is given, a linear fall to 0 at ``taper_sigma`` in
    the layer-centre sigma, so a deeper layer set is damped smoothly instead
    of by a step at an interface. ``taper_sigma=None`` is the top layer only.

    Args:
        sigma_centres: layer-centre sigma, top-first and increasing, shape
            ``(nlev,)``.
        taper_sigma: sigma at which the weight reaches 0; must be larger than
            the top layer's centre sigma.

    Returns:
        ``(nlev,)`` float64 weights.

    Raises:
        ValueError: if ``taper_sigma`` does not exceed the top layer's centre
            sigma (the profile would be undefined).

    """
    sigma = np.asarray(sigma_centres, dtype=np.float64)
    w = np.zeros_like(sigma)
    w[0] = 1.0
    if taper_sigma is None:
        return w
    if taper_sigma <= sigma[0]:
        raise ValueError(
            f"upper_taper_sigma={taper_sigma} must exceed the top layer's "
            f"centre sigma {sigma[0]:.4f}; leave it unset for the top layer "
            "only.")
    return np.clip((taper_sigma - sigma) / (taper_sigma - sigma[0]), 0.0, 1.0)
