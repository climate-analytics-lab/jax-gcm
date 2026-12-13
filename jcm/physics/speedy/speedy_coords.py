import jax.numpy as jnp
import tree_math
from dinosaur.coordinate_systems import CoordinateSystem

import jcm.constants as c
from jcm.physics.speedy.physical_constants import compute_sigma_boundaries
from jcm.utils import get_coords

# Single source of truth for "where is the stratosphere" in SPEEDY physics.
#
# Original Fortran SPEEDY hardcodes the top two model levels (indices 0, 1) as
# the stratosphere. At its native 7/8 levels those two levels sit at sigma<~0.2,
# but a fixed *count* does not scale: at nlev=30 only 2 of 30 levels would be
# stratospheric, giving a physically far-too-thin stratosphere. Following
# SpeedyWeather.jl (which distributes shortwave ozone with the weight
# 50*max(0, 1/5 - sigma), i.e. ozone where sigma<0.2), we identify the
# stratosphere by a *physical* sigma threshold instead of by index, so the
# stratospheric level range scales with the grid.
#
# The tropopause is near sigma 0.1 in the tropics and near 0.3 at the poles, so
# one global threshold cannot place the interface right at both. The threshold
# is therefore a function of latitude (:func:`stratosphere_sigma_top`) with the
# same form as the nudging top (``jcm.nudging.LatTop``): a tropical value
# equatorward of ``lat_tropical_deg``, a polar value poleward of
# ``lat_polar_deg`` and a cos^2 blend in log sigma between. Both values default
# to 0.2, SPEEDY's single threshold, which makes the profile (and every
# consumer of it) identical to the former global constant.
#
# fsg (sigma layer midpoints) and the latitudes are fixed at coords-build time
# and the profile parameters are concrete config values, so the mask is a hard
# 0/1 per (layer, latitude) that is not differentiable in the profile
# parameters (a layer flips between the two regimes). The one smooth consumer,
# the ozone weight, does see the threshold as a differentiable leaf.
STRATOSPHERE_SIGMA_THRESHOLD = 0.2  # default of both strat_sigma_tropical and strat_sigma_polar

# A layer midpoint that lands mathematically exactly on the threshold (e.g. the
# SPEEDY 8-level table puts a midpoint at sigma=0.2 exactly: (0.14+0.26)/2) is
# the TOP of the troposphere, not the stratosphere, under SpeedyWeather's strict
# "sigma < 0.2". In float32 that midpoint stores as 0.19999998, which would
# spuriously satisfy "< 0.2" and pull an extra (tropospheric) layer into the
# stratosphere. We subtract a small tolerance so exact-0.2 midpoints stay
# tropospheric, keeping the nlev=8 stratosphere at the intended top two layers.
_STRAT_EPS = 1e-5


def stratosphere_sigma_top(lat_rad, strat_sigma_tropical=STRATOSPHERE_SIGMA_THRESHOLD,
                           strat_sigma_polar=STRATOSPHERE_SIGMA_THRESHOLD,
                           lat_tropical_deg=20.0, lat_polar_deg=50.0) -> jnp.ndarray:
    """Sigma below which a layer centre is stratospheric, per latitude.

    ``strat_sigma_tropical`` for ``|lat| <= lat_tropical_deg``,
    ``strat_sigma_polar`` for ``|lat| >= lat_polar_deg`` and between them
    ``ln s = w ln s_tropical + (1 - w) ln s_polar`` with
    ``w = cos^2(pi/2 (|lat| - lat_tropical_deg) / (lat_polar_deg - lat_tropical_deg))``
    (the :class:`jcm.nudging.LatTop` blend, applied to sigma). Equal end values
    return that value exactly, not through ``exp(log(.))``, so the default
    profile is bit-identical to a constant. Works on any ``lat_rad`` shape; the
    result has the same shape (broadcasting-native).
    """
    lat_deg = jnp.abs(jnp.degrees(jnp.asarray(lat_rad)))
    span = jnp.maximum(lat_polar_deg - lat_tropical_deg, 1e-6)
    x = jnp.clip((lat_deg - lat_tropical_deg) / span, 0.0, 1.0)
    w_trop = jnp.cos(0.5 * jnp.pi * x) ** 2
    blended = jnp.exp(w_trop * jnp.log(strat_sigma_tropical)
                      + (1.0 - w_trop) * jnp.log(strat_sigma_polar))
    same = jnp.asarray(strat_sigma_tropical) == jnp.asarray(strat_sigma_polar)
    return jnp.where(same, jnp.asarray(strat_sigma_tropical, dtype=blended.dtype), blended)


def stratosphere_sigma_top_for(speedy_coords, strat_params) -> jnp.ndarray:
    """Threshold profile for the model's latitudes, shaped to broadcast on ``(kx, ix, il)``.

    ``strat_params`` is any parameter record carrying ``strat_sigma_tropical``,
    ``strat_sigma_polar``, ``lat_tropical_deg`` and ``lat_polar_deg``. The
    latitudes are ``(il,)`` on the grid and ``(1, 1)`` for a single column;
    ``atleast_2d`` makes both ``(1, il)`` / ``(1, 1)``, so the result is
    ``(1, il)`` and a ``(kx,)`` level array gets the same layout through
    :func:`stratosphere_mask`.
    """
    lat = jnp.atleast_2d(speedy_coords.radang)
    return stratosphere_sigma_top(
        lat, strat_params.strat_sigma_tropical, strat_params.strat_sigma_polar,
        strat_params.lat_tropical_deg, strat_params.lat_polar_deg)


def stratosphere_mask(fsg: jnp.ndarray, sigma_top=None) -> jnp.ndarray:
    """Boolean stratosphere mask.

    ``sigma_top=None`` gives the global-threshold mask of shape ``(kx,)``.
    Otherwise ``sigma_top`` is a threshold profile of any horizontal shape
    ``(*h)`` (:func:`stratosphere_sigma_top_for`) and the result is
    ``(kx, *h)``: level on axis 0, horizontal axes broadcasting, so the same
    call serves a single column, a ``(kx, ncols)`` block and a ``(kx, ix, il)``
    grid. A layer is stratospheric when its sigma midpoint is below the
    threshold, with a tiny tolerance so a midpoint sitting exactly on it (the
    troposphere top) is excluded despite float32 rounding.
    """
    if sigma_top is None:
        return fsg < (STRATOSPHERE_SIGMA_THRESHOLD - _STRAT_EPS)
    sigma_top = jnp.asarray(sigma_top)
    fsg_b = fsg.reshape((-1,) + (1,) * sigma_top.ndim)
    return fsg_b < (sigma_top[jnp.newaxis] - _STRAT_EPS)


def ozone_sigma_weight(fsg: jnp.ndarray, power=1.0, sigma_top=None) -> jnp.ndarray:
    """Ozone distribution weight per layer.

    Returns ``50 * max(0, sigma_top - sigma)**power`` evaluated at the sigma
    midpoints ``fsg``; ``power = 1`` and ``sigma_top = 0.2`` (the default) is
    the SpeedyWeather.jl distribution used by the shortwave scheme. It is
    non-zero only where ``sigma < sigma_top`` (the stratosphere) and increases
    toward the model top, more steeply for ``power > 1``. With ``sigma_top`` a
    latitude profile ``(*h)`` the result is ``(kx, *h)``, otherwise ``(kx,)``.
    It is multiplied by the layer thickness ``dhs`` and normalised when
    applied, so the exponent changes the vertical split of the absorbed ozone
    flux and not its column total. ``fsg`` is static; ``power`` is a
    differentiable parameter, so the base is masked to 1 where the weight is
    zero: ``x**power`` at ``x = 0`` has an infinite ``log(x)`` derivative that
    would otherwise reach the gradient as 0 * inf = NaN.
    """
    if sigma_top is None:
        top, fsg_b = 0.2, fsg
    else:
        top = jnp.asarray(sigma_top)[jnp.newaxis]
        fsg_b = fsg.reshape((-1,) + (1,) * (top.ndim - 1))
    x = jnp.maximum(0.0, top - fsg_b)
    inside = x > 0.0
    return 50.0 * jnp.where(inside, jnp.where(inside, x, 1.0) ** power, 0.0)


# SPEEDY's physics schemes were developed and tuned on the 8-level sigma grid,
# where particular *levels* stand in for particular *physical depths*: the
# second-lowest layer (centre sigma = 0.835) is "the top of the sub-cloud /
# boundary layer" in the convection trigger, the surface-flux lapse-rate
# estimate, and the stratiform-cloud stability gradient. A level index is only
# a valid proxy for such a depth on the grid it was tuned for — with more
# levels, index-relative references (kx-2 etc.) migrate toward the surface and
# the schemes' answers drift with the vertical resolution. Schemes therefore
# evaluate these diagnostics AT a fixed sigma (via :func:`interp_to_sigma`)
# so they are independent of the vertical grid; on the 8-level reference grid
# the fixed sigma coincides with the original level, reproducing the validated
# behaviour exactly.
PBL_TOP_SIGMA = 0.835


def interp_to_sigma(field: jnp.ndarray, fsg: jnp.ndarray, sig_t: float) -> jnp.ndarray:
    """Linearly interpolate ``field`` along the level axis to sigma ``sig_t``.

    ``field`` has shape ``(kx, ...)`` and ``fsg`` is the ascending full-level
    sigma profile ``(kx,)``. ``fsg`` and ``sig_t`` are static, so the gather
    indices and weights are compile-time constants under ``jit`` and the
    operation is a fixed linear combination of two adjacent levels — fully
    differentiable. A ``sig_t`` outside ``[fsg[0], fsg[-1]]`` is clamped to the
    nearest level pair (linear extrapolation).
    """
    idx = jnp.clip(jnp.searchsorted(fsg, sig_t), 1, fsg.shape[0] - 1)
    w = (sig_t - fsg[idx - 1]) / (fsg[idx] - fsg[idx - 1])
    return field[idx - 1] * (1.0 - w) + field[idx] * w


def get_speedy_coords(layers=8, spectral_truncation=31, nodal_shape=None, spmd_mesh=None) -> CoordinateSystem:
    """Create a CoordinateSystem with SPEEDY's standard sigma layers.

    This is a convenience wrapper around jcm.utils.get_coords() that uses
    SPEEDY's sigma layer boundaries. The boundaries come from
    :func:`compute_sigma_boundaries`, which returns the hand-tuned SPEEDY tables
    for ``layers`` in {7, 8} and an analytic Frierson (2006) stretch for any
    other count, so an arbitrary number of vertical levels is supported.

    Args:
        layers: Number of vertical levels (any int >= 2; 7/8 use the exact
            SPEEDY tables, other counts use the Frierson (2006) stretch).
        spectral_truncation: Spectral truncation number (default 31)
        nodal_shape: Optional nodal shape (ix, il) to infer spectral_truncation
        spmd_mesh: Optional ``(x, y, z)`` tuple giving the SPMD device mesh over
            (longitude, latitude, vertical). The product must equal ``len(jax.devices())``.
            Pass this here (not to ``Model``) to enable multi-device sharding.

    Returns:
        CoordinateSystem object with SPEEDY sigma levels

    """
    return get_coords(
        vertical_coords=compute_sigma_boundaries(layers),
        spectral_truncation=spectral_truncation,
        nodal_shape=nodal_shape,
        spmd_mesh=spmd_mesh
    )

def compute_speedy_vertical_coords(kx: int, boundaries=None):
        """Compute SPEEDY vertical coordinate transformations.

        Use the model's sigma half-level boundaries when supplied, otherwise
        :func:`compute_sigma_boundaries` (7/8 reproduce the original SPEEDY
        tables exactly). All metrics are derived from those boundaries.
        SPEEDY *physics* additionally needs ``kx >= 5``: the
        convective cloud-top search runs over interior levels
        ``1 .. kx-4`` and is empty below that (``jnp.argmax`` over an empty
        axis fails at trace time with an opaque error, so reject early and
        clearly here — this function is only reached when SPEEDY physics is
        being wired up; bare coordinate construction via
        :func:`compute_sigma_boundaries` still supports any ``nlev >= 2``).

        Args:
            kx: Number of vertical levels (>= 5)
            boundaries: Actual model sigma boundaries; defaults to SPEEDY's
                native grid for standalone columns.

        Returns:
            Tuple of (hsg, fsg, dhs, sigl, grdsig, grdscp, wvi)

        Raises:
            ValueError: If ``kx < 5`` (too few levels for SPEEDY physics).

        """
        if kx < 5:
            raise ValueError(
                f"SPEEDY physics requires at least 5 vertical levels, got "
                f"kx={kx}: the convective cloud-top search over interior "
                "levels (indices 1..kx-4) would be empty. Coordinate "
                "construction alone (compute_sigma_boundaries / "
                "get_speedy_coords) supports any nlev >= 2 for use with "
                "other physics packages."
            )
        # Layer boundaries and midpoints
        hsg = (compute_sigma_boundaries(kx) if boundaries is None
               else jnp.asarray(boundaries))
        fsg = (hsg[1:] + hsg[:-1]) / 2.
        dhs = jnp.diff(hsg)
        sigl = jnp.log(fsg)

        # Conversion factors for fluxes -> tendencies
        grdsig = c.grav / (dhs * c.p0)
        grdscp = grdsig / c.cpd

        # Weights for vertical interpolation at half-levels(1,kx) and surface
        # Note that for phys.par. half-lev(k) is between full-lev k and k+1
        # Fhalf(k) = Ffull(k) + WVI(K,2) * (Ffull(k+1) - Ffull(k))
        # Fsurf = Ffull(kx) + WVI(kx,2) * (Ffull(kx) - Ffull(kx-1))
        wvi = jnp.zeros((kx, 2))
        wvi = wvi.at[:-1, 0].set(1. / jnp.diff(sigl))
        wvi = wvi.at[:-1, 1].set((jnp.log(hsg[1:-1]) - sigl[:-1]) * wvi[:-1, 0])
        wvi = wvi.at[-1, 1].set((jnp.log(0.99) - sigl[-1]) * wvi[-2, 0])

        return hsg, fsg, dhs, sigl, grdsig, grdscp, wvi
@tree_math.struct
class SpeedyCoords:
    """SPEEDY-specific coordinate system data.

    This struct caches precomputed coordinate transformations needed by SPEEDY physics.
    All fields are constant during a simulation.

    Attributes:
        # Vertical coordinate data
        hsg: Sigma layer boundaries (kx+1,)
        fsg: Sigma layer midpoints (kx,)
        dhs: Sigma layer thicknesses (kx,)
        sigl: Log of sigma layer midpoints (kx,)
        grdsig: g/(d_sigma * p0) - converts fluxes to tendencies (kx,)
        grdscp: g/(d_sigma * p0 * c_p) - converts energy fluxes to temperature tendencies (kx,)
        wvi: Weights for vertical interpolation (kx, 2)

        # Horizontal coordinate data
        radang: Latitude in radians (il,)
        sia: Sin of latitude (il,)
        coa: Cos of latitude (il,)

    """

    # Vertical
    hsg: jnp.ndarray
    fsg: jnp.ndarray
    dhs: jnp.ndarray
    sigl: jnp.ndarray
    grdsig: jnp.ndarray
    grdscp: jnp.ndarray
    wvi: jnp.ndarray

    # Horizontal
    radang: jnp.ndarray
    sia: jnp.ndarray
    coa: jnp.ndarray

    def copy(self,
            hsg=None,
            fsg=None,
            dhs=None,
            sigl=None,
            grdsig=None,
            grdscp=None,
            wvi=None,
            radang=None,
            sia=None,
            coa=None):
        """Copy an instance of SpeedyCoords"""
        return SpeedyCoords(
            hsg=hsg if hsg is not None else self.hsg,
            fsg=fsg if fsg is not None else self.fsg,
            dhs=dhs if dhs is not None else self.dhs,
            sigl=sigl if sigl is not None else self.sigl,
            grdsig=grdsig if grdsig is not None else self.grdsig,
            grdscp=grdscp if grdscp is not None else self.grdscp,
            wvi=wvi if wvi is not None else self.wvi,
            radang=radang if radang is not None else self.radang,
            sia=sia if sia is not None else self.sia,
            coa=coa if coa is not None else self.coa
        )

    @classmethod
    def single_column_coords(cls, radang=0., num_levels=8):
            """Initialize a speedy_coords instance for a single column model.

            Args:
                radang (optional): Latitude of the single column in radians (default 0).
                num_levels (optional): Number of vertical levels (default 8).

            Returns:
                Speedy coords object

            """
            sia, coa = jnp.sin(radang), jnp.cos(radang)

            # Vertical functions of sigma
            hsg, fsg, dhs, sigl, grdsig, grdscp, wvi = compute_speedy_vertical_coords(num_levels)

            return cls(radang=jnp.array([[radang]]), sia=jnp.array([[sia]]), coa=jnp.array([[coa]]),
                    hsg=hsg, fsg=fsg, dhs=dhs, sigl=sigl,
                    grdsig=grdsig, grdscp=grdscp, wvi=wvi)

    @classmethod
    def from_coordinate_system(cls, coords: CoordinateSystem):
        """Create SpeedyCoords from a dinosaur CoordinateSystem.

        This function extracts and transforms coordinate data from a CoordinateSystem
        into the specific form needed by SPEEDY physics parameterizations.

        Args:
            coords: dinosaur.coordinate_systems.CoordinateSystem object

        Returns:
            SpeedyCoords struct containing all coordinate transformations

        Sigma grids use the actual model boundaries. Hybrid grids retain
        SPEEDY's legacy native-sigma approximation (used by the pySES adapter);
        this does not provide exact water-budget closure on hybrid layer masses.

        """
        # Compute vertical coordinates
        kx = coords.nodal_shape[0]
        from dinosaur.hybrid_coordinates import HybridCoordinates
        from dinosaur.sigma_coordinates import SigmaCoordinates

        if isinstance(coords.vertical, SigmaCoordinates):
            boundaries = coords.vertical.boundaries
        elif isinstance(coords.vertical, HybridCoordinates):
            # Preserve the existing SPEEDY/pySES coupling. Its hybrid-grid
            # physics uses a native-sigma approximation; making that coupling
            # mass-consistent requires pressure-dependent metrics, beyond the
            # sigma-grid correction here.
            boundaries = None
        else:
            raise TypeError("SPEEDY physics requires sigma or hybrid coordinates")
        # Flux divergences must use the same layer masses as the dycore.
        # Rebuilding the native SPEEDY table from kx silently breaks budgets
        # on equidistant (CLI) or custom sigma grids (#1004).
        hsg, fsg, dhs, sigl, grdsig, grdscp, wvi = compute_speedy_vertical_coords(
            kx, boundaries=boundaries)

        # Compute horizontal coordinates
        radang = coords.horizontal.latitudes
        sia = jnp.sin(radang)
        coa = jnp.cos(radang)

        return cls(
            hsg=hsg,
            fsg=fsg,
            dhs=dhs,
            sigl=sigl,
            grdsig=grdsig,
            grdscp=grdscp,
            wvi=wvi,
            radang=radang,
            sia=sia,
            coa=coa
        )
