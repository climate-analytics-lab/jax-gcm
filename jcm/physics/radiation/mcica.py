"""Monte Carlo Independent Column Approximation (McICA) sub-column generator.

Stochastic sub-column generators for RRTMGP-class radiation schemes, which
handle subgrid cloud variability and vertical overlap: the Räisänen et al.
(2004) generator for the random and generalised-exponential rules, and
ECHAM6.3's ``mo_cld_sampling.f90::sample_cld_state`` chain for
maximum-random. Each
sub-column is a binary cloud profile: cloudy or clear at every level.
Radiation is then run *as if the column were homogeneous* in each
sub-column; averaging across many sub-columns (or across radiation
g-points, which is the whole point of McICA) recovers the true
overlap-aware fluxes with no extra cost beyond the homogeneous case.

The classical reference is

    Räisänen, P., Barker, H. W., Khairoutdinov, M., Li, J., Randall, D. A.,
    "Stochastic generation of subgrid-scale cloudy columns for large-scale
    models", QJRMS 130, 2047-2067 (2004).

Three overlap rules are supported:

- ``"random"``      independent draws at each level (no overlap).
- ``"maximum_random"`` ECHAM6.3's rule and jcm's default (``i_overlap =
  1``, ``mo_radiation_parameters.f90`` l.71), the rank chain of
  ``mo_cld_sampling.f90::sample_cld_state`` (l.66-83). ECHAM runs that chain
  top-down on the surface-first column ``psrad_interface`` hands its
  radiation (``mo_psrad_interface.f90`` l.221-227, 459, 476): each level
  keeps the rank of the level above where the sub-column is cloudy there and
  otherwise draws a fresh rank in that level's clear part. jcm runs the same
  rule bottom-up on its top-first column: each level keeps the rank of the
  level below where the sub-column is cloudy there, and otherwise redraws in
  that level's clear part. The two directions give every sub-column cloud
  pattern the same probability (verified exactly, by enumerating the
  patterns of random profiles, and by ``mcica_test.py``), so in both
  adjacent cloudy layers overlap maximally and layers separated by clear air
  overlap randomly. Its expected total cover is the adjacent-layer
  Geleyn-Hollingsworth (1979) product ECHAM reports as ``cld_cvr``
  (``mo_radiation.f90`` l.436-442; :func:`expected_total_cover`), the same
  read from either end.
- ``"exponential"``  generalised-exponential overlap with a configurable
  decorrelation length (jcm default 2 km), a jcm option: ECHAM6.3's
  sampler has no exponential rule.

Determinism: the caller is responsible for constructing a PRNG key that
reflects whatever stochastic axes it cares about (model step, column
index, g-point index, ...). The recommended pattern is to compose
``jax.random.fold_in`` calls on those axes; the result is bit-exact
reproducible across runs.
"""

from __future__ import annotations

from typing import Literal

import jax
from jax import lax
import jax.numpy as jnp

from jcm.physics import thermodynamics
from jcm.physics.surrogate_gradient import with_surrogate_gradient
from jcm.utils import scan_unroll


_OverlapRule = Literal["random", "maximum_random", "exponential"]


def in_cloud_path(
    grid_mean_path: jnp.ndarray,
    cloud_fraction: jnp.ndarray,
    eps: float = 1.0e-3,
) -> jnp.ndarray:
    """Convert a grid-mean condensate path to its in-cloud value.

    Grid-mean ``LWP_grid = f * LWP_in_cloud``, so the in-cloud value is
    ``LWP_grid / max(f, eps)`` — but the in-cloud path is **zeroed in
    (essentially) clear cells** (``cloud_fraction <= 2*eps``).

    This mirrors ECHAM ``mo_psrad_interface.f90:224-237``::

        cld_frc_vr        = MAX(EPSILON, cld_frc)
        zlwgkg_vr         = xm_liq * 1000 / cld_frc_vr
        WHERE (cld_frc_vr <= 2*EPSILON) zlwgkg_vr = 0

    Without the zeroing, a vanishing cloud fraction inflates the in-cloud
    water without bound (grid-mean / eps), which drives a runaway cloud
    optical depth and, via ``inf * 0`` once the clear sub-columns are
    masked, NaNs the radiation. ECHAM relies on its cloud routine having
    already evaporated condensate in clear cells (mirrored here for the 2M
    scheme by the clear-sky evaporation in ``lohmann_2m``); the zeroing is
    the radiation-side half of that contract and protects every scheme
    (1M and 2M) against any residual decorrelated condensate. The
    ``cloud_fraction > 2*eps`` guard below zeros exactly the (essentially)
    clear cells and leaves every resolved cloud untouched.

    A thin wrapper over the one shared grid-mean -> in-cloud conversion,
    :func:`jcm.physics.thermodynamics.grid_mean_to_in_cloud`, with this
    module's stricter ``2*eps`` presence threshold passed through as
    ``zero_threshold`` (#615: the codebase previously carried two competing
    helpers for the same conversion).
    """
    return thermodynamics.grid_mean_to_in_cloud(
        grid_mean_path, cloud_fraction, eps=eps, zero_threshold=2.0 * eps)


#: In-cloud condensate path [kg/m²] below which a cell passes no cloud to the
#: radiative transfer. Both schemes combine the single-scattering albedo and the
#: asymmetry by dividing by the optical depth, and a cloud whose optical depth is
#: a nonzero float32 far below ``1e-19`` has a derivative whose reciprocal square
#: overflows (``inf·0 = NaN``) while its value is a negligible ``1e-12`` or less
#: of an optical depth. The jax-rrtmgp library's optical depth is the extinction
#: times the path times a presence gate that is a cubic of the path below
#: ``2e-6 g/m²``, so it sits in that band for paths between about ``1e-16`` and
#: ``1e-8 g/m²``; the grey scheme's reaches it with condensate near ``1e-34``. The
#: floor, ``1e-8 g/m²``, is far under any radiatively relevant path and far above
#: both bands; it applies to the path the radiative transfer receives, so for the
#: library to the path after the sub-grid inhomogeneity factor. ECHAM tests ``xq > 0``; below the floor the cloud has no radiative
#: effect at float32 precision, so the fluxes are those of ``xq > 0``.
NEGLIGIBLE_CLOUD_PATH_KG_M2 = 1.0e-11


def resolvable_path(path: jnp.ndarray) -> jnp.ndarray:
    """Zero the in-cloud paths below :data:`NEGLIGIBLE_CLOUD_PATH_KG_M2`.

    A hard test with the reference derivative (zero below the floor, the path's
    own above), like ECHAM's ``xq > 0`` mask it refines.
    """
    return jnp.where(path > NEGLIGIBLE_CLOUD_PATH_KG_M2, path, 0.0)


# NaN guard on the PHYSICAL in-cloud condensate (kg/kg) that sets the effective
# radii and the cloud optical depth. A thin but resolved cloud carrying large
# grid-mean condensate gives a huge in-cloud water (grid_mean / cf), and the
# resulting optical depth NaNs the two-stream solver. Applied by
# :func:`in_cloud_condensate` right after ``in_cloud_path``.
#
# This is a one-sided clip -- the identity almost everywhere, flattening
# everything above the threshold to the same value -- and is NOT the sub-grid
# inhomogeneity treatment. The inhomogeneity factor (ECHAM ``zinhoml``/
# ``zinhomi``) is a separate FIXED multiplier (see
# ``RadiationParameters.cloud_inhomogeneity_*``), passed to jax-rrtmgp as
# ``cloud_tau_scale_liq``/``_ice`` in ``radiation_scheme_rrtmgp`` rather than
# baked into the per-gpoint paths here, so the library weights ssa/asymmetry
# by the UNSCALED per-phase τ as ECHAM does (#958). Measured on T63L47 output
# this clip binds in ~0.003% of cloudy cells, so it is inert in practice;
# keep it strictly as a NaN guard (#678).
_MAX_IN_CLOUD_CONDENSATE = 1.0e-2


def in_cloud_condensate(
    grid_mean: jnp.ndarray,
    cloud_fraction: jnp.ndarray,
    eps: float = 1.0e-3,
) -> jnp.ndarray:
    """In-cloud condensate the radiation sees: :func:`in_cloud_path` plus the NaN cap.

    The one definition shared by the RRTMGP solve (its cloud paths) and the
    effective radii (``cloud_optics.radiation_effective_radii``), so the
    radius a layer radiates with is formed from exactly the condensate that
    layer's optical depth is.
    """
    return jnp.minimum(
        in_cloud_path(grid_mean, cloud_fraction, eps=eps),
        _MAX_IN_CLOUD_CONDENSATE,
    )


def effective_cloud_fraction(
    cloud_fraction: jnp.ndarray,
    eps: float = 1.0e-3,
) -> jnp.ndarray:
    """Zero the cloud fraction in the cells :func:`in_cloud_path` zeros.

    ``in_cloud_path`` zeros the in-cloud condensate wherever
    ``cloud_fraction <= 2*eps``, so those cells are radiatively **empty**. The
    fraction that drives the McICA sub-column sampler and the total-cover
    diagnostic must agree with that: an optically-empty cell must not be
    reported as cloud cover, nor act as a cloudy layer that bridges
    maximum-random overlap across an otherwise-clear gap. Returning
    ``where(cloud_fraction > 2*eps, cloud_fraction, 0)`` ties the two together
    on the **same** criterion.

    This mirrors ECHAM ``mo_psrad_interface.f90:232`` — the WHERE that zeros
    the in-cloud water (``ziwgkg_vr``/``zlwgkg_vr``) ALSO clears the
    layer-cloudy flag ``icldlyr`` on the identical ``cld_frc_vr > 2*EPSILON``
    test, so the sampler and the optics see a consistent "this cell is clear".
    In ECHAM ``EPSILON`` is machine epsilon, so this only ever bites exactly
    empty cells; here ``eps`` is a *physical* threshold (``cld_frac_min``,
    default 1e-3), so the tie must be made explicit.
    """
    return jnp.where(cloud_fraction > 2.0 * eps, cloud_fraction, 0.0)


# ---------------------------------------------------------------------------
# #973: non-vanishing derivative through ECHAM's condensate mask
# ---------------------------------------------------------------------------
#
# ``jcm.physics.clouds.cloud_data.condensate_masked_cover`` applies ECHAM's
# exact rule -- cover kept only where qc or qi is positive, zeroed elsewhere
# (``mo_radiation.f90`` l.428-434) -- to the cloud fraction BEFORE it reaches
# this module. In a "cloudy but empty" cell (cover > 0, qc = qi = 0) that
# masked cover's PRIMAL is exactly 0, which is correct: there is genuinely no
# condensate to radiate. But every function below that reads it --
# :func:`in_cloud_path`/:func:`in_cloud_condensate` (their own ``cloud_fraction
# > 2*eps`` gate) and :func:`effective_cloud_fraction` (the identical gate) --
# is a ``jnp.where`` whose AD rule differentiates only the SELECTED branch, and
# at a primal of exactly 0 the selected branch is always the constant-zero one,
# with derivative 0, regardless of how a trace of qc would change the SOURCE
# cover that fed the mask. A plain surrogate on ``condensate_masked_cover``
# alone cannot fix this: its surrogate function necessarily closes over
# ``cloud_fraction`` alone (the masked cover's *downstream* consumers,
# `in_cloud_path`/``effective_cloud_fraction``, never see ``qc``/``qi`` as
# arguments), so differentiating it still gives zero sensitivity to qc. Fixing
# the masked cover's own derivative therefore does nothing on its own -- the
# fix has to be made where ``qc``/``qi`` and the RAW (unmasked) cover are both
# still in scope, i.e. here, by taking both as explicit arguments and letting
# the surrogate recompute the UNGATED formula directly from them (ECHAM's own
# tie between the condensate and the cover: if a trace of condensate appeared,
# the cell would radiate at its full diagnosed cover).
#
# What this does NOT reach: the ACTUAL flux. The per-g-point cloud path
# jax-rrtmgp sees is (schematically) ``mask * in_cloud_path``, and at a
# covered-but-empty cell BOTH factors are exactly 0 (the mask because every
# sub-column draws clear when the masked cover's primal is 0; the path
# because ECHAM's mask already zeroed it) -- the plain product rule gives
# ``d(mask)*0 + 0*d(path) = 0`` regardless of what derivative either factor
# carries on its own, so patching the functions below does not by itself
# move the flux's derivative off zero. A combined surrogate directly on
# that product (tried on this branch: broadcast the layer's GRID-MEAN
# condensate path to every g-point, the optically-thin first-order McICA-
# ensemble expectation, ``E[mask]*path = cf*(grid_mean/cf) = grid_mean``)
# does give THAT product a non-vanishing tangent -- but measured through the
# actual ``compute_heating_rate`` call, the flux's derivative is STILL
# exactly 0. The reason is a SECOND, separate zero-slope point, inside
# jax-rrtmgp 0.5.0 itself: ``rrtmgp.optics.cloud_optics`` multiplies the
# path by ``smooth_ops.smooth_gate(path, 0, 2*EPSILON)``, a C1 smoothstep
# ramp whose value AND first derivative are both exactly 0 at ``path = 0``
# (by construction -- a smoothstep is flat at both ends of its ramp, not
# just the far one). ``d(path*gate(path))/dpath|_{path=0} = gate(0) + 0 =
# 0`` for ANY tangent reaching `path`, so no surrogate on jcm's side of the
# library boundary can move it. Confirmed empirically: a column one ULP off
# this exact point already has a large, finite flux derivative. Closing
# this needs jax-rrtmgp's gate to carry a one-sided (nonzero) slope at its
# lower edge -- an upstream change, outside jcm's RRTMGP backend; tracked
# against #973 in jax-gcm#1093 rather than attempted here.
#
# ``generate_subcolumns``'s per-g-point mask (``r < cloud_fraction``) has
# its OWN, unconditional reason to carry no cover gradient at all --
# comparisons carry no AD tangent in JAX, full stop -- documented in the
# module docstring and tracked in #1093. For the maximum-random rule
# :func:`maximum_random_log_probability` gives the masks' log-probability,
# from which ``RRTMGPRadiation(mcica_score_gradient=True)`` forms the
# derivative of the *expected* flux with respect to cover; the masks
# themselves stay constants, and it is off by default.


def in_cloud_condensate_with_mask_gradient(
    grid_mean: jnp.ndarray,
    masked_cloud_fraction: jnp.ndarray,
    raw_cloud_fraction: jnp.ndarray,
    eps: float = 1.0e-3,
) -> jnp.ndarray:
    """:func:`in_cloud_condensate`, with a one-sided derivative at the mask.

    The forward value is :func:`in_cloud_condensate` exactly -- ECHAM's
    condensate mask applied, so a covered-but-empty cell's in-cloud
    condensate is exactly 0, as it must be (there is no condensate to
    radiate). The derivative is that of the UNGATED division, evaluated at
    the RAW (unmasked) cover: ``grid_mean / max(raw_cloud_fraction, eps)``,
    capped the same way, but ONLY where ``raw_cloud_fraction > 2*eps`` --
    the same clear-cell threshold :func:`in_cloud_path` itself gates on. A
    genuinely clear cell (``raw_cloud_fraction`` itself at or below that
    floor, not merely masked to 0 by a missing condensate) has no diagnosed
    cover to radiate at, so its derivative stays 0 too; without this gate
    the division's ``1/max(raw_cf, eps)`` blows up to ``1/eps`` there (a
    review finding on this PR: a spurious large sensitivity at exactly the
    cells this function must leave alone). At a covered-but-empty cell
    (``raw_cloud_fraction`` ABOVE the floor, condensate the only reason the
    mask fired) this is the one-sided "if a trace of condensate appeared,
    it would radiate at the diagnosed cover" sensitivity (#973) -- e.g.
    ``d/dqc = 1/cf`` at ``cf = 0.5``, where the masked (exact) formula's own
    derivative is 0.

    Args:
        grid_mean: grid-mean condensate [kg/kg] (any shape).
        masked_cloud_fraction: ECHAM's condensate-masked cover (same shape),
            e.g. ``cloud_data.condensate_masked_cover``'s output.
        raw_cloud_fraction: the cover BEFORE that masking, i.e. the
            diagnosed ``clouds.cloud_fraction`` (same shape).
        eps: the clear-cell floor (``RadiationParameters.cld_frac_min``). A
            differentiable leaf of ``RadiationParameters``, so it is passed
            through ``with_surrogate_gradient`` as an explicit argument
            rather than closed over -- closing over it leaks its tracer
            past the custom-JVP boundary under ``jax.grad`` with respect to
            the whole parameter pytree (``cld_frac_min`` included), raising
            ``UnexpectedTracerError``.

    """
    def exact(path, masked_cf, raw_cf, e):
        del raw_cf
        return in_cloud_condensate(path, masked_cf, eps=e)

    def surrogate(path, masked_cf, raw_cf, e):
        del masked_cf
        ungated = jnp.minimum(
            path / jnp.maximum(raw_cf, e), _MAX_IN_CLOUD_CONDENSATE)
        return jnp.where(raw_cf > 2.0 * e, ungated, 0.0)

    return with_surrogate_gradient(exact, surrogate)(
        grid_mean, masked_cloud_fraction, raw_cloud_fraction,
        jnp.asarray(eps))


def effective_cloud_fraction_with_mask_gradient(
    masked_cloud_fraction: jnp.ndarray,
    raw_cloud_fraction: jnp.ndarray,
    eps: float = 1.0e-3,
) -> jnp.ndarray:
    """:func:`effective_cloud_fraction`, with the raw cover's derivative.

    Forward value unchanged (ECHAM's condensate mask, then the clear-cell
    gate). Derivative: the RAW cover's own identity, but ONLY where
    ``raw_cloud_fraction > 2*eps`` (the same gate
    :func:`in_cloud_condensate_with_mask_gradient` applies and for the same
    reason: a genuinely clear cell, not merely one the condensate mask
    zeroed, has no diagnosed cover to turn on, so its derivative is 0 too,
    matching the exact function's own zero there) -- consistent with that
    function's derivative, so the two stay on the same footing wherever a
    caller differentiates both (e.g. the McICA sampler's input and the
    in-cloud condensate feeding the same layer's optical depth). ``eps`` is
    passed through explicitly for the same reason as in that function --
    closing over it would leak its tracer under ``jax.grad`` with respect
    to ``cld_frac_min``.
    """
    def exact(masked_cf, raw_cf, e):
        del raw_cf
        return effective_cloud_fraction(masked_cf, eps=e)

    def surrogate(masked_cf, raw_cf, e):
        del masked_cf
        return jnp.where(raw_cf > 2.0 * e, raw_cf, 0.0)

    return with_surrogate_gradient(exact, surrogate)(
        masked_cloud_fraction, raw_cloud_fraction, jnp.asarray(eps))


def _alpha_from_overlap(
    cloud_fraction: jnp.ndarray,
    layer_thickness: jnp.ndarray,
    overlap: _OverlapRule,
    decorrelation_km: float,
) -> jnp.ndarray:
    """Return per-interface decorrelation factors α_k.

    ``α_k`` is the probability that the rank random number at layer k
    inherits its value from layer k-1 (full correlation), for the two rules
    whose correlation does not depend on the sampled sub-column: random
    overlap → all zeros; the generalised-exponential rule
    ``α_k = exp(-Δz_k / L_cld)``. Maximum-random keeps a rank depending on
    the sub-column's own cloud (:func:`_maximum_random_ranks`), so it has no
    such factor.
    """
    nlev = cloud_fraction.shape[0]
    if overlap == "random":
        return jnp.zeros((nlev - 1,) + cloud_fraction.shape[1:])
    if overlap == "exponential":
        decorrelation_m = decorrelation_km * 1000.0
        # Use the layer thickness at level k as the displacement between
        # the centres of layers k-1 and k. Slightly approximate (the
        # exact distance would average the two thicknesses) but cheap and
        # well within the noise floor for any realistic L_cld.
        dz = layer_thickness[1:]
        return jnp.exp(-dz / decorrelation_m)
    raise ValueError(
        f"No decorrelation factor for overlap rule {overlap!r}; "
        "'random' and 'exponential' have one, 'maximum_random' keeps ranks "
        "by the sub-column's cloud (_maximum_random_ranks)."
    )


def _maximum_random_ranks(u: jnp.ndarray, cloud_fraction: jnp.ndarray) -> jnp.ndarray:
    """ECHAM's maximum-random rank rule for one sub-column, TOA-first.

    The rule of ``mo_cld_sampling.f90::sample_cld_state`` (l.66-83), in this
    module's convention (a cell is cloudy where its rank is below the cover;
    ECHAM tests ``rank > 1 - cover``, the same rule for ``1 - rank``), run
    from the bottom up: the lowest level takes ``u`` as its rank, and each
    level above keeps the rank of the level below where the sub-column is
    cloudy there and otherwise takes ``cf_below + u_k·(1 − cf_below)``,
    uniform over the clear part of the level below. ECHAM runs the chain
    from the top down on its surface-first column (see the module
    docstring); the two directions give every cloud pattern the same
    probability. ``u`` is ``[nlev]`` uniforms. Sequential in k from the
    bottom → reversed ``lax.scan``.

    The ranks depend on the cover only through the redraw's clear-part
    offset and through the comparisons that pick keep or redraw; the masks
    built from them are ``r < cf`` comparisons again, piecewise constant in
    the cover, so the sampler carries no cover gradient, as for the other
    two rules.
    """

    def step(r_below, inputs):
        u_k, cf_below = inputs
        r_k = jnp.where(r_below < cf_below, r_below,
                        cf_below + u_k * (1.0 - cf_below))
        return r_k, r_k

    _, r_upper = jax.lax.scan(step, u[-1], (u[:-1], cloud_fraction[1:]),
                              reverse=True)
    return jnp.concatenate([r_upper, u[-1:]], axis=0)


def _rank_chain(u: jnp.ndarray, y: jnp.ndarray, alpha: jnp.ndarray) -> jnp.ndarray:
    """Build the per-level rank random number r_k via Räisänen's chain.

    ``r_0 = u_0``; for k ≥ 1, ``r_k = r_{k-1}`` with probability
    ``α_k`` (decorrelation decision drawn from y), else ``r_k = u_k``.
    Sequential dependency in k → ``lax.scan``.
    """

    def step(r_prev, inputs):
        u_k, y_k, alpha_k = inputs
        r_k = jnp.where(y_k < alpha_k, r_prev, u_k)
        return r_k, r_k

    _, r_rest = jax.lax.scan(step, u[0], (u[1:], y, alpha))
    return jnp.concatenate([u[:1], r_rest], axis=0)


def generate_subcolumns(
    cloud_fraction: jnp.ndarray,
    layer_thickness: jnp.ndarray,
    *,
    n_subcols: int,
    overlap: _OverlapRule = "maximum_random",
    decorrelation_km: float = 2.0,
    key: jax.Array,
) -> jnp.ndarray:
    """Generate ``n_subcols`` binary cloud masks for one column.

    Args:
        cloud_fraction: ``[nlev]`` grid-mean cloud fraction (TOA-first).
        layer_thickness: ``[nlev]`` layer thickness in metres.
        n_subcols: number of sub-columns to draw. Pass 1 per RRTMGP
            g-point for canonical McICA; pass a larger value for
            schemes (like grey two-stream) that don't have enough
            spectral subdivision to absorb the stochastic noise.
        overlap: overlap assumption.
        decorrelation_km: vertical decorrelation length [km] of the
            ``"exponential"`` rule; inert under the other two.
        key: a JAX PRNG key. Construct deterministically via
            ``jax.random.fold_in`` over whatever stochastic axes the
            caller wants reproducible (model_step, column index,
            g-point index, ...).

    Returns:
        ``[n_subcols, nlev]`` array of 0/1 floats — 1 where cloud is
        present in that sub-column, 0 elsewhere.

    """
    nlev = cloud_fraction.shape[0]
    cloud_fraction = cloud_fraction.astype(jnp.float32)
    if overlap == "maximum_random":
        def ranks(u, y):
            return _maximum_random_ranks(u, cloud_fraction)
    else:
        alpha = _alpha_from_overlap(
            cloud_fraction, layer_thickness, overlap, decorrelation_km,
        ).astype(jnp.float32)

        def ranks(u, y):
            return _rank_chain(u, y, alpha)

    # The ranks are float32 whatever the session's precision: 24 random bits
    # resolve a cover comparison, and it keeps the draws -- and so the masks
    # -- the same with ``jax_enable_x64`` on or off.
    def per_subcol(s_key):
        u_key, y_key = jax.random.split(s_key)
        u = jax.random.uniform(u_key, (nlev,), dtype=jnp.float32)
        y = jax.random.uniform(y_key, (nlev - 1,), dtype=jnp.float32)
        r = ranks(u, y)
        return (r < cloud_fraction).astype(jnp.float32)

    subcol_keys = jax.random.split(key, n_subcols)
    return jax.vmap(per_subcol)(subcol_keys)


def optically_thick_cover(
    masks: jnp.ndarray,
    cloud_optical_depth: jnp.ndarray,
    tau_threshold: jnp.ndarray,
) -> jnp.ndarray:
    """Fraction of McICA sub-columns whose cloud optical depth exceeds a threshold.

    The detection-thresholded counterpart of the plain sub-column cover
    (``any(mask)``): a sub-column counts as cloudy only when the column
    integral of the in-cloud optical depth over the layers it marks cloudy,
    ``sum_k mask_k * tau_k``, exceeds ``tau_threshold``. This is the cover a
    passive imager reports: the ESA-CCI AVHRR cloud mask detects cloud above
    an optical depth of about 0.2 (Karlsson & Hakansson 2018, AMT 11, 633),
    and the ISCCP/CALIPSO simulators used for CMIP count cloud above 0.3.
    Optically thin cirrus and wisps that the plain cover counts as cloud are
    excluded, so this is never larger than the plain cover of the same masks.

    The comparison is a hard step: it carries no derivative with respect to
    the optical depth or the threshold (the cover is a diagnostic that feeds
    no flux). The sum is over a product of finite non-negative terms, so no
    NaN path exists to mask.

    Args:
        masks: ``(n_subcols, nlev, ...)`` 0/1 sub-column cloud masks; the
            vertical axis is axis 1 and trailing axes broadcast.
        cloud_optical_depth: ``(nlev, ...)`` per-layer IN-CLOUD optical depth
            (liquid + ice), vertical on axis 0, trailing axes matching those
            of ``masks``.
        tau_threshold: detection threshold on the column optical depth.

    Returns:
        ``(...)`` cover in [0, 1], the sub-column mean of the indicator.

    """
    column_tau = jnp.sum(masks * cloud_optical_depth[None], axis=1)
    return jnp.mean((column_tau > tau_threshold).astype(masks.dtype), axis=0)


# ---------------------------------------------------------------------------
# All columns at once
# ---------------------------------------------------------------------------
#
# ``generate_subcolumns_batch`` draws the masks of every column in one
# vertical scan with the column axis last. JAX's own key arrays cannot do
# that layout: a threefry key is two uint32 words on a trailing axis of
# length 2, so a ``(n_subcols, ncols)`` batch of keys has 2 as its minor
# dimension, which a TPU pads to a full 128-lane tile and which keeps the
# column axis off the SIMD lanes everywhere else. The helpers below therefore
# restate, on two separate word arrays, exactly the three things
# ``jax.random`` does for a default key in its default (partitionable) mode:
#
#   * ``split(key, n)[i]``            = threefry2x32(key, (0, i))
#   * ``bits(key, (n,))[i]``          = xor of the two words of
#                                       threefry2x32(key, (0, i))
#   * ``uniform(key, (n,), float32)`` = bitcast(bits >> 9 | 0x3F800000) - 1
#
# These are implementation details of JAX, not API. What ties them to JAX is
# ``mcica_test.py::test_batch_matches_the_per_column_generator``, which
# compares the masks bit for bit with ``vmap(generate_subcolumns)``: if a JAX
# release changes any of the three, that test fails and the masks drawn here
# are still valid McICA samples, only no longer the per-column generator's.
# Any other key type or mode takes the public-API path in
# ``generate_subcolumns_batch``.

_THREEFRY_ROTATIONS = (
    (13, 15, 26, 6),
    (17, 29, 16, 24),
)


# On ``mps`` the rounds below are bound as JAX's own ``threefry2x32_p``
# primitive instead, which jax-mps lowers to one fused Metal kernel (the
# unrolled rounds become ~100 separate graph ops per level of the McICA scan).
# The primitive returns the same words bit for bit
# (``mcica_test.py::test_threefry_rounds_match_the_jax_primitive``).
# Everywhere else the hand-written rounds stay: jax 0.10 lowers the primitive
# on CPU as a rolled ``fori_loop`` that cannot fuse into the scan step, which
# made the McICA draw ~14x and the whole radiation solve ~65% slower there,
# and on CUDA/TPU it buys nothing over the inline rounds XLA already fuses.
try:
    from jax.extend.random import threefry2x32_p as _THREEFRY2X32_P
except ImportError:  # pragma: no cover - older JAX without jax.extend.random
    _THREEFRY2X32_P = None


def _rotl32(x: jnp.ndarray, shift: int) -> jnp.ndarray:
    """Rotate 32-bit unsigned integer array ``x`` left by ``shift`` bits."""
    return lax.bitwise_or(
        lax.shift_left(x, jnp.uint32(shift)),
        lax.shift_right_logical(x, jnp.uint32(32 - shift)),
    )


def _threefry2x32(
    k0: jnp.ndarray,
    k1: jnp.ndarray,
    c0: jnp.ndarray,
    c1: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Threefry-2x32 (20 rounds; Salmon et al. 2011) of counter ``(c0, c1)``."""
    if _THREEFRY2X32_P is not None and jax.default_backend() == "mps":
        shape = jnp.broadcast_shapes(k0.shape, k1.shape, c0.shape, c1.shape)
        k0, k1, c0, c1 = (jnp.broadcast_to(w, shape) for w in (k0, k1, c0, c1))
        return tuple(_THREEFRY2X32_P.bind(k0, k1, c0, c1))
    ks = (k0, k1, lax.bitwise_xor(lax.bitwise_xor(k0, k1), jnp.uint32(0x1BD11BDA)))
    x0 = c0 + ks[0]
    x1 = c1 + ks[1]
    for s in range(5):
        for rot in _THREEFRY_ROTATIONS[s & 1]:
            x0 = x0 + x1
            x1 = lax.bitwise_xor(_rotl32(x1, rot), x0)
        x0 = x0 + ks[(s + 1) % 3]
        x1 = x1 + ks[(s + 2) % 3] + jnp.uint32(s + 1)
    return x0, x1


def _split_key_words(
    k0: jnp.ndarray, k1: jnp.ndarray, num: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """``jax.random.split(key, num)`` on key words: ``(*b,)`` -> ``(num, *b)``."""
    shape = (num,) + k0.shape
    index = jnp.arange(num, dtype=jnp.uint32).reshape((num,) + (1,) * k0.ndim)
    return _threefry2x32(
        jnp.broadcast_to(k0, shape), jnp.broadcast_to(k1, shape),
        jnp.zeros(shape, dtype=jnp.uint32), jnp.broadcast_to(index, shape),
    )


def _uniform_at(k0: jnp.ndarray, k1: jnp.ndarray, index) -> jnp.ndarray:
    """Element ``index`` of ``jax.random.uniform(key, (n,), float32)``."""
    b0, b1 = _threefry2x32(
        k0, k1, jnp.zeros_like(k0),
        jnp.broadcast_to(jnp.asarray(index, dtype=jnp.uint32), k0.shape),
    )
    mantissa = lax.shift_right_logical(lax.bitwise_xor(b0, b1), jnp.uint32(9))
    one_to_two = lax.bitcast_convert_type(
        lax.bitwise_or(mantissa, jnp.uint32(0x3F800000)), jnp.float32)
    return one_to_two - jnp.float32(1.0)


def _default_key_words(keys: jax.Array):
    """``(k0, k1)`` words of ``[ncols]`` default-mode threefry keys, else None."""
    if (jax.random.key_impl(keys) != "threefry2x32"
            or not jax.config.jax_threefry_partitionable):
        return None
    words = jax.random.key_data(keys)
    return words[..., 0], words[..., 1]


def generate_subcolumns_batch(
    cloud_fraction: jnp.ndarray,
    layer_thickness: jnp.ndarray,
    *,
    n_subcols: int,
    overlap: _OverlapRule = "maximum_random",
    decorrelation_km: float = 2.0,
    keys: jax.Array,
) -> jnp.ndarray:
    """Draw the masks of :func:`generate_subcolumns` for every column at once.

    The same draws as ``jax.vmap(generate_subcolumns)`` over the columns, bit
    for bit (column ``c`` uses ``keys[c]``), laid out with the column axis
    last and returned as booleans, which is what a column-minor radiation
    solve consumes.

    Args:
        cloud_fraction: ``[nlev, ncols]`` grid-mean cloud fraction (TOA-first).
        layer_thickness: ``[nlev, ncols]`` layer thickness in metres.
        n_subcols: number of sub-columns to draw per column.
        overlap: overlap assumption.
        decorrelation_km: vertical decorrelation length [km] of the
            ``"exponential"`` rule; inert under the other two.
        keys: ``[ncols]`` per-column JAX PRNG keys (typed, or raw
            ``[ncols, key_size]``).

    Returns:
        ``[nlev, n_subcols, ncols]`` boolean array, True where cloud is
        present in that sub-column.

    """
    nlev = cloud_fraction.shape[0]
    cf = cloud_fraction.astype(jnp.float32)[:, jnp.newaxis, :]
    if overlap != "maximum_random":
        alpha = _alpha_from_overlap(
            cloud_fraction, layer_thickness, overlap, decorrelation_km,
        ).astype(jnp.float32)[:, jnp.newaxis, :]

    words = _default_key_words(keys)
    if words is None:
        # Any other PRNG: the public API, one key per (column, sub-column),
        # with the uniforms materialised and moved to the column-minor layout.
        def draw_one_subcol(s_key):
            u_key, y_key = jax.random.split(s_key)
            return (jax.random.uniform(u_key, (nlev,), dtype=jnp.float32),
                    jax.random.uniform(y_key, (nlev - 1,), dtype=jnp.float32))

        u, y = jax.vmap(lambda col_key: jax.vmap(draw_one_subcol)(
            jax.random.split(col_key, n_subcols)))(keys)
        u, y = jnp.transpose(u, (2, 1, 0)), jnp.transpose(y, (2, 1, 0))
        r = (_maximum_random_ranks(u, cf) if overlap == "maximum_random"
             else _rank_chain(u, y, alpha))
        return r < cf

    # ``(n_subcols, ncols)`` word arrays of each sub-column's u and y keys.
    sub0, sub1 = _split_key_words(*words, n_subcols)
    uy0, uy1 = _split_key_words(sub0, sub1, 2)
    u_key, y_key = (uy0[0], uy1[0]), (uy0[1], uy1[1])

    # The rank rules of ``_maximum_random_ranks`` / ``_rank_chain``, with each
    # level's uniforms drawn inside the scan step: a ``(n_subcols, ncols)``
    # slice at a time, never the full ``(nlev, n_subcols, ncols)`` field.
    # The scans are unrolled where a while-loop iteration is a host dispatch
    # (``scan_unroll``); the per-level memory stays one slice either way.
    unroll = scan_unroll(nlev - 1)
    if overlap == "maximum_random":
        u_bottom = _uniform_at(*u_key, nlev - 1)

        def step(r_below, inputs):
            k, cf_k, cf_below = inputs
            r_k = jnp.where(
                r_below < cf_below, r_below,
                cf_below + _uniform_at(*u_key, k) * (jnp.float32(1.0) - cf_below))
            return r_k, r_k < cf_k

        _, upper = lax.scan(
            step, u_bottom,
            (jnp.arange(nlev - 1, dtype=jnp.uint32), cf[:-1], cf[1:]),
            reverse=True, unroll=unroll)
        return jnp.concatenate([upper, (u_bottom < cf[-1])[jnp.newaxis]], axis=0)

    u_top = _uniform_at(*u_key, 0)

    def step(r_prev, inputs):
        k, cf_k, alpha_k = inputs
        r_k = jnp.where(
            _uniform_at(*y_key, k - jnp.uint32(1)) < alpha_k,
            r_prev, _uniform_at(*u_key, k))
        return r_k, r_k < cf_k

    _, rest = lax.scan(
        step, u_top, (jnp.arange(1, nlev, dtype=jnp.uint32), cf[1:], alpha),
        unroll=unroll)
    return jnp.concatenate([(u_top < cf[0])[jnp.newaxis], rest], axis=0)


# Spacing of the sampler's float32 uniforms (``_uniform_at``: 23 random
# mantissa bits), the resolution at which a rank is compared with a cover.
_RANK_SPACING = 2.0 ** -23


def maximum_random_log_probability(cloud_fraction, masks):
    """Log-probability of each sampled maximum-random cloud pattern.

    The maximum-random sampler (:func:`generate_subcolumns_batch`) draws one
    uniform rank per subcolumn and carries it up through contiguous cloudy
    layers, redrawing it above a clear layer. Scanning the same way, the rank
    of a subcolumn is uniform on an interval ``[low, high)`` fixed by the
    decisions already made below: a cloudy layer of cover ``c`` keeps the part
    below ``min(high, c)``, a clear layer keeps the part above
    ``max(low, c)`` and resets the interval to ``[c, 1)`` for the next layer.
    The probability of the pattern is the product of the kept fractions.

    The masks are data here. Differentiating the result with respect to
    ``cloud_fraction`` gives the score of the pattern, which is what a
    likelihood-ratio estimator multiplies the sampled flux by to obtain the
    response of the *expected* flux to cloud occurrence: the part the
    pathwise derivative through the hard masks cannot see
    (``docs/source/design/mcica_score_gradient.md``).

    A layer whose cover the sampler cannot tell from 0 or 1 is held constant
    in the derivative. The sampler compares float32 ranks, spaced
    ``2**-23``, with the cover cast to float32, so a cover below that
    spacing, or within it of 1 (in float64, any cover that rounds to 1), has
    the same mask in every draw. The samples then carry no information about
    a change of that cover, and the logarithm of the clipped interval would
    return a large slope in its place whose mean over draws is not zero. The
    response of the expectation to cloud appearing in a clear layer, or a
    gap opening in an overcast one, is therefore not represented.

    Parameters
    ----------
    cloud_fraction : jax.Array
        Layer cloud cover, ``(nlev, ncols)``, as passed to the sampler.
    masks : jax.Array
        Boolean subcolumn cloud masks, ``(nlev, n_subcols, ncols)``, from the
        sampler with ``overlap="maximum_random"``.

    Returns
    -------
    jax.Array
        ``(n_subcols, ncols)`` log-probabilities, in the floating dtype of
        ``cloud_fraction``. A pattern the sampler cannot produce has a
        finite, very negative value.

    """
    cf = jnp.asarray(cloud_fraction)
    if not jnp.issubdtype(cf.dtype, jnp.floating):
        cf = cf.astype(jnp.float32)
    cf = cf[:, jnp.newaxis, :]
    # Edge of the support, judged as the sampler sees the cover (float32,
    # against ranks spaced 2**-23): see the docstring. The value is unchanged.
    seen = cf.astype(jnp.float32)
    edge = (seen < _RANK_SPACING) | (seen > 1.0 - _RANK_SPACING)
    cf = jnp.where(edge, lax.stop_gradient(cf), cf)
    shape = masks.shape[1:]
    zero = jnp.zeros(shape, dtype=cf.dtype)
    one = jnp.ones(shape, dtype=cf.dtype)
    tiny = jnp.finfo(cf.dtype).tiny

    def step(carry, inputs):
        low, high, logp = carry
        fraction, cloudy = inputs
        # A pattern the sampler cannot produce can have a zero-width
        # interval. Its probability is zero and nothing selects it; the
        # floors only keep its arithmetic (and its cotangent) finite.
        width = jnp.maximum(high - low, tiny)
        upper = jnp.minimum(high, fraction)
        selected = jnp.where(cloudy, upper - low,
                             high - jnp.maximum(low, fraction))
        selected = jnp.clip(selected, 0., width)
        # log(selected) - log(width), not log(selected / width): the
        # division's cotangent forms 1 / width**2, which overflows for the
        # zero-width intervals above.
        logp = logp + (jnp.log(jnp.maximum(selected, tiny)) - jnp.log(width))
        return (jnp.where(cloudy, low, fraction),
                jnp.where(cloudy, upper, one), logp), None

    (_, _, logp), _ = lax.scan(step, (zero, one, zero), (cf, masks), reverse=True)
    return logp


def column_key(
    base_key: jax.Array,
    *,
    model_step: jax.Array | int,
    column_index: jax.Array | int,
) -> jax.Array:
    """Compose a deterministic per-column PRNG key from model + column.

    This is the recommended seeding pattern for McICA: the same
    ``(base_key, model_step, column_index)`` always reproduces the same
    sub-columns, so simulation reruns are bit-exact regardless of the
    physics-block layout. G-point indices fold in further inside the
    radiation backend (one extra ``fold_in`` per g-point).
    """
    k = jax.random.fold_in(base_key, jnp.asarray(model_step, jnp.int32))
    return jax.random.fold_in(k, jnp.asarray(column_index, jnp.int32))


def column_total_cover(
    cloud_fraction: jnp.ndarray,
    overlap_code: int,
) -> jnp.ndarray:
    """Compute a scalar column-integrated cloud fraction.

    Used by the grey two-stream beam-split path, which combines a
    fully-clear and a fully-cloudy radiative-transfer call as
    ``F = (1 - c_col) F_clear + c_col F_cloudy``. Three closed-form
    options, dispatched on the ``RadiationParameters`` overlap code:

    - random (0):                ``c_col = 1 - ∏ (1 - f_k)``
    - maximum_random / max (1):  ``c_col = max_k f_k``
    - exponential (2):           ``c_col = max_k f_k``

    Both max-random and exponential reduce to ``max f_k`` here. The
    difference between max-random's continued-bank product and a plain
    max is small for stratiform clouds (the dominant grey-scheme use
    case) and within the noise floor of the two-call beam-split itself
    — neither captures the full McICA-with-sub-columns behaviour. For
    that, use the RRTMGP path (Phase 3) where the gpoint count makes
    proper McICA effectively free.
    """
    f = jnp.clip(cloud_fraction, 0.0, 1.0)
    c_random = 1.0 - jnp.prod(1.0 - f, axis=0)
    c_max = jnp.max(f, axis=0)

    return jax.lax.switch(
        overlap_code,
        [
            lambda: c_random,    # 0 random
            lambda: c_max,       # 1 maximum_random (max approximation)
            lambda: c_max,       # 2 exponential (max approximation)
        ],
    )


def expected_total_cover(
    cloud_fraction: jnp.ndarray,
    layer_thickness: jnp.ndarray,
    overlap: _OverlapRule = "maximum_random",
    decorrelation_km: float = 2.0,
) -> jnp.ndarray:
    """Closed-form expectation of the sub-column total cloud cover.

    The diagnostic counterpart of :func:`generate_subcolumns`: the EXACT
    expectation of the total cover under the rank chain that
    ``per_subcol`` samples for the configured rule — so a scheme that
    cannot afford sub-column draws (the NN emulator) publishes the cover the
    McICA sampler reports in expectation, for any rule.

    Under maximum-random that is ECHAM's ``cld_cvr`` (``mo_radiation.f90``
    l.436-442), the adjacent-layer Geleyn-Hollingsworth product
    ``1 − (1 − c_1)·Π_k (1 − max(c_k, c_{k−1}))/(1 − min(c_{k−1}, 1 − ε))``:
    once a sub-column is clear in a level its next rank is a fresh draw in
    that level's clear part, so the probability of staying clear one level
    up depends on the two covers alone, ``(1 − max)/(1 − c_below)``, and the
    product over the column is the same read from the top or the bottom.

    For random and exponential overlap the chain inherits the previous rank with probability ``a_k`` and
    refreshes it otherwise, so a column partitions into rank *segments*
    sharing one uniform; a segment spanning layers ``s..k`` is clear with
    probability ``1 - max(cf_s..cf_k)``. Conditioning on the start of the
    final segment gives the O(nlev^2) recursion (B_j = P(first j layers
    clear))::

        B_{k+1} = sum_s [start_s * prod(a_{s..k-1})] B_s (1 - max cf_{s..k})

    A pairwise-conditional product (Hogan & Illingworth style) is NOT this
    expectation: an inherited rank keeps its history across several
    interfaces, and the pairwise form can overstate cover by several
    points on three-layer profiles (PR #730 review). At a = 0 this reduces
    to the random product.

    Unlike :func:`column_total_cover` (the grey beam-split's deliberate
    ``max`` approximation), this is for DIAGNOSTIC output (CMIP ``clt``).
    """
    cf = jnp.clip(cloud_fraction, 0.0, 1.0)
    if overlap == "maximum_random":
        # ECHAM bounds the divisor with 1 - EPSILON; a level with cover 1
        # makes every sub-column cloudy, and its numerator is then 0.
        eps = jnp.finfo(cf.dtype).eps
        stay_clear = ((1.0 - jnp.maximum(cf[1:], cf[:-1]))
                      / (1.0 - jnp.minimum(cf[:-1], 1.0 - eps)))
        return 1.0 - (1.0 - cf[0]) * jnp.prod(stay_clear, axis=0)
    alpha = _alpha_from_overlap(cf, layer_thickness, overlap, decorrelation_km)
    nlev = cf.shape[0]
    if nlev == 1:
        return 1.0 - (1.0 - cf[0])
    # B[j] = P(first j layers all clear). Keep the descending sum and
    # repeated maximum order, including the subgradient at tied fractions.
    # Scans keep the traced program compact as the number of layers grows.
    before = jnp.concatenate((jnp.ones_like(cf[:1]), alpha), axis=0)
    one = jnp.ones(cf.shape[1:])
    zero = jnp.zeros(cf.shape[1:])
    clear = jnp.zeros((nlev + 1,) + cf.shape[1:], dtype=jnp.result_type(cf, one))
    clear = clear.at[0].set(one).at[1].set(1.0 - cf[0])

    def layer(clear, k):
        def segment(carry, s):
            contrib, prod_a, seg_max = carry
            active = s <= k
            seg_max = jnp.where(active, jnp.maximum(seg_max, cf[s]), seg_max)
            start = jnp.where(s > 0, 1.0 - before[s], 1.0)
            addition = start * prod_a * clear[s] * (1.0 - seg_max)
            contrib = contrib + jnp.where(active, addition, 0.0)
            prod_a = jnp.where(active & (s > 0), prod_a * before[s], prod_a)
            return (contrib, prod_a, seg_max), None

        (contrib, _, _), _ = jax.lax.scan(
            segment, (zero, one, cf[k]), jnp.arange(nlev - 1, -1, -1)
        )
        return clear.at[k + 1].set(contrib), None

    clear, _ = jax.lax.scan(layer, clear, jnp.arange(1, nlev))
    return 1.0 - clear[nlev]


def visible_tangent(tau, logp, threshold, width):
    """Return zero with the tangent of smoothed expected visible cover.

    Arrays are (independent draws, columns). Subtracting the mean of the
    other draws from each score weight leaves its expectation unchanged.
    The ordinary forward value is supplied by the hard diagnostic.
    """
    if tau.shape != logp.shape or tau.ndim != 2 or tau.shape[0] < 2 or width <= 0:
        raise ValueError("Need paired subcolumn arrays, >=2 draws and positive width")
    stop = jax.lax.stop_gradient
    smooth = jax.nn.sigmoid((tau - threshold) / width)
    n = tau.shape[0]
    weight = stop((smooth - smooth.mean(axis=0)) * (n / (n - 1)))
    return ((smooth - stop(smooth)) + weight * (logp - stop(logp))).mean(axis=0)
