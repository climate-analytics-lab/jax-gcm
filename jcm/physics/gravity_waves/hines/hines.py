r"""Hines (1997) Doppler-spread spectral non-orographic gravity-wave drag.

Algorithm (column-mode, executed at each grid column):

1. **Brunt-Vaisala profile.** From temperature and full-level pressure,
   compute :math:`N(z)` via a sigma-coordinate finite difference of
   ``T / Pi^kappa``, then apply a single log-pressure smoother.

2. **Wave launch.** A spectrum of gravity waves is launched at a fixed
   "launch level" (counted up from the surface; default 10 levels above
   ground). The launch wind variance is split equally across 8 azimuths
   (E, NE, N, NW, W, SW, S, SE) with total RMS wind ``rms_launch_wind``
   (default 1 m/s).

3. **Doppler-spread wavenumber sweep.** Working from the launch level
   upward, at each level we evaluate the cutoff vertical wavenumber
   :math:`m_\\alpha` per azimuth. The Doppler-spread theory (Hines 1997)
   sets :math:`m_\\alpha = N / (f_1 \\sigma_\\alpha + f_2 \\sigma_t +
   v_\\alpha)`, where :math:`\\sigma_\\alpha` is the per-azimuth RMS wind
   variance from the level below, :math:`\\sigma_t` is the total RMS
   wind, and :math:`v_\\alpha` is the background wind projected onto the
   azimuth (relative to the launch level). A floor at ``min_vertical_wavenumber``
   prevents the cutoff from collapsing to zero. The variances at each
   level are then recomputed from a closed-form integral of the
   saturated spectrum.

4. **Vertical smoothing.** ``m_alpha`` and ``sigma_t`` are smoothed
   ``smoothing_passes`` times with a 1-2-1 stencil before the flux
   calculation, suppressing grid-scale noise.

5. **Flux + drag.** Per-azimuth momentum flux is
   :math:`F_\\alpha = a_\\alpha k_* (m_\\alpha - m_{\\min})`, weighted by
   the launch-level density. Zonal and meridional fluxes follow from the
   azimuth projection. Drag is the negative vertical divergence of flux,
   normalised by layer mass.

6. **Heating + diffusion** (when ``compute_heating=True``). The energy
   dissipation rate per unit mass is :math:`-f_5 \\sum_\\alpha
   d F_\\alpha / d z \\cdot (f_1 \\sigma_\\alpha + N / m_\\text{sub})`,
   with :math:`m_\\text{sub}` set to the smaller of the turbulence-limited
   and molecular-viscosity-limited cutoff wavenumbers.

**Implementation choices and gaps:**

- The four optional Hines branches in the ECHAM source are not
  implemented and intentionally omitted: the latitude-dependent launch
  variance (``lrmscon_lat``), the precipitation-modulated launch
  variance (``lozpr``), the frontal source (``lfront``), and the
  exponential damping above ``alt_cutoff`` (``icutoff``). All four are
  disabled by default in ECHAM-A configurations.

- The orographic-wave coupling (``sigsqmcw``) is hard-coded to zero —
  this matches the production ECHAM control flow in which orographic
  waves are handled by the separate Lott-Miller scheme rather than fed
  back into the Hines spectrum.

- Only ``slope = 1`` and ``naz = 8`` azimuths are supported. The other
  permitted spectral slopes (1.5, 2) and 4-azimuth case are not ported.

- ``launch_level``, ``num_azimuths``, and ``smoothing_passes`` are
  passed as Python integer kwargs to :func:`hines_gwd` rather than
  living on the parameters tree, because they control loop bounds that
  must be static at JIT trace time. On :class:`HinesGwd` the launch level
  is given either as ECHAM's level count (``launch_level``) or as a
  reference pressure (``launch_pressure_hpa``, see
  :func:`launch_level_from_pressure`); the latter is resolved once in
  ``cache_coords`` to the same static count.

- A small handful of bug-for-bug Fortran quirks are preserved (and
  flagged at the call sites with ``# Fortran-quirk`` comments) so the
  port is bit-exact against the reference implementation:
  the leftover-loop-variable in ``mair`` indexing at the top-level
  heating term, and the 0-based shift of various 1-based loop bounds.
"""
import logging
import math
from typing import NamedTuple, Tuple

import jax
import jax.numpy as jnp
from jax import lax
import tree_math

import jcm.constants as c

# 8-azimuth case uses cos(45°) projections; precompute as a Python float
# so it folds into XLA constants. ``math`` rather than ``jnp``: a jnp op at
# module level initialises the JAX backend on import (#859). The weakly-typed
# Python float is cast to the working dtype at use, so float32 physics sees the
# same correctly-rounded value the jnp.cos form produced.
_COS_PI_4 = math.cos(math.pi / 4)


@tree_math.struct
class HinesParameters:
    r"""Tunable parameters for the Hines (1997) GWD scheme.

    All fields below flow through the JAX trace as leaves (gradients,
    vmap, etc. all see them). Static loop knobs (``launch_level``,
    ``num_azimuths``, ``smoothing_passes``) live as kwargs on
    :func:`hines_gwd`.

    Attributes:
        rms_launch_wind: Total RMS wind variance of the launch spectrum
            (m/s). Main amplitude knob — typical values 0.5-2 m/s.
            Default 1.0.
        typical_horizontal_wavenumber: Characteristic horizontal
            wavenumber :math:`k_*` of the launched spectrum (1/m).
            Default 5e-5.
        min_vertical_wavenumber: Lower bound on the cutoff vertical
            wavenumber :math:`m_{\\min}` (1/m). Default 1e-4.
        compute_heating: If 1.0, compute heating + diffusion (production
            default); if 0.0, momentum flux only. Default 1.0.
        wave_amplitude_factor: :math:`f_1` in Hines (1997) — multiplies
            :math:`\\sigma_\\alpha` in the cutoff-wavenumber denominator.
            Controls the wave amplitude at which the doppler-shifted
            wavenumber saturates. Default 1.5.
        spectrum_width_factor: :math:`f_2` — multiplies :math:`\\sigma_t`
            in the same denominator. Controls how the total RMS wind
            broadens the spectrum. Default 0.3.
        mol_diffusion_factor: :math:`f_3` — divides the molecular-
            viscosity-limited cutoff wavenumber. Default 1.0.
        heating_efficiency: :math:`f_5` — scales the gravity-wave
            heating rate. Default 1.0.
        diffusion_efficiency: :math:`f_6` — scales the gravity-wave
            diffusion coefficient. Default 0.5.
        cutoff_altitude: Altitude (m) above which an exponential-decay
            damping is applied if ``cutoff_enabled`` is true. The
            cutoff is currently never enabled in production; this
            field is kept for API compatibility. Default 105e3.
        smoothing_coeff: Centre-weight of the 1-coeff-1 vertical
            smoother applied to ``m_alpha`` and ``sigma_t``. Default 2.0.

    """

    rms_launch_wind: jnp.ndarray
    typical_horizontal_wavenumber: jnp.ndarray
    min_vertical_wavenumber: jnp.ndarray
    compute_heating: jnp.ndarray
    wave_amplitude_factor: jnp.ndarray
    spectrum_width_factor: jnp.ndarray
    mol_diffusion_factor: jnp.ndarray
    heating_efficiency: jnp.ndarray
    diffusion_efficiency: jnp.ndarray
    cutoff_altitude: jnp.ndarray
    smoothing_coeff: jnp.ndarray

    @classmethod
    def default(
        cls,
        rms_launch_wind: float = 1.0,
        typical_horizontal_wavenumber: float = 5e-5,
        min_vertical_wavenumber: float = 1e-4,
        compute_heating: bool = True,
        wave_amplitude_factor: float = 1.5,
        spectrum_width_factor: float = 0.3,
        mol_diffusion_factor: float = 1.0,
        heating_efficiency: float = 1.0,
        diffusion_efficiency: float = 0.5,
        cutoff_altitude: float = 105e3,
        smoothing_coeff: float = 2.0,
    ) -> "HinesParameters":
        return cls(
            rms_launch_wind=jnp.asarray(rms_launch_wind),
            typical_horizontal_wavenumber=jnp.asarray(typical_horizontal_wavenumber),
            min_vertical_wavenumber=jnp.asarray(min_vertical_wavenumber),
            compute_heating=jnp.asarray(1.0 if compute_heating else 0.0),
            wave_amplitude_factor=jnp.asarray(wave_amplitude_factor),
            spectrum_width_factor=jnp.asarray(spectrum_width_factor),
            mol_diffusion_factor=jnp.asarray(mol_diffusion_factor),
            heating_efficiency=jnp.asarray(heating_efficiency),
            diffusion_efficiency=jnp.asarray(diffusion_efficiency),
            cutoff_altitude=jnp.asarray(cutoff_altitude),
            smoothing_coeff=jnp.asarray(smoothing_coeff),
        )


class HinesState(NamedTuple):
    """Diagnostic outputs from the Hines scheme.

    Attributes:
        flux_u: zonal momentum flux profile (Pa), full levels.
        flux_v: meridional momentum flux profile (Pa), full levels.
        diffco: vertical diffusion coefficient (m^2/s), full levels.

    """

    flux_u: jnp.ndarray
    flux_v: jnp.ndarray
    diffco: jnp.ndarray


class HinesTendencies(NamedTuple):
    """Tendencies from the Hines scheme (full-level arrays).

    Attributes:
        dudt: zonal-wind tendency (m/s^2).
        dvdt: meridional-wind tendency (m/s^2).
        dissip: energy dissipation rate per unit mass (W/kg = J/(s·kg)).
            Convert to a temperature tendency via dT/dt = dissip / cp.

    """

    dudt: jnp.ndarray
    dvdt: jnp.ndarray
    dissip: jnp.ndarray


# ---------------------------------------------------------------------------
# Helper: 8-azimuth wind projection
# ---------------------------------------------------------------------------

def _project_winds_eight_azimuths(u: jnp.ndarray, v: jnp.ndarray
                                  ) -> jnp.ndarray:
    """Project ``(u, v)`` onto 8 azimuthal directions.

    Output ordering (counterclockwise from east): 0=E, 1=NE, 2=N, 3=NW,
    4=W, 5=SW, 6=S, 7=SE. A floor of 1 mm/s is applied to each component
    and to the diagonal projections so divisions by zero don't appear in
    later stages. Returns shape ``(nlev, 8)``.
    """
    umin = 0.001
    u = jnp.where(jnp.abs(u) < umin, jnp.copysign(umin, u), u)
    v = jnp.where(jnp.abs(v) < umin, jnp.copysign(umin, v), v)
    v_plus_u = v + u
    v_plus_u = jnp.where(jnp.abs(v_plus_u) < umin,
                         jnp.copysign(umin, v_plus_u), v_plus_u)
    v_minus_u = v - u
    v_minus_u = jnp.where(jnp.abs(v_minus_u) < umin,
                          jnp.copysign(umin, v_minus_u), v_minus_u)

    east = u
    north_east = _COS_PI_4 * v_plus_u
    north = v
    north_west = _COS_PI_4 * v_minus_u
    return jnp.stack(
        [east, north_east, north, north_west,
         -east, -north_east, -north, -north_west],
        axis=-1,
    )


# ---------------------------------------------------------------------------
# Helper: total + per-azimuth RMS wind from sigsqh_alpha (8-azimuth case)
# ---------------------------------------------------------------------------

def _rms_total_and_per_azimuth_8(squared_amplitude: jnp.ndarray
                                 ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute total + per-azimuth RMS wind speeds at one level.

    Input ``squared_amplitude`` has shape ``(8,)`` and contains the
    per-azimuth wind variance contributions. Returns a scalar
    ``sigma_t`` (total RMS) and an array ``sigma_alpha`` of shape
    ``(8,)`` with each azimuth's RMS wind. Mirrors the 8-azimuth branch
    of the ECHAM ``hines_sigma`` routine: opposite-azimuth pairs share
    the same RMS (5..8 mirror 1..4 in 1-based ordering, i.e. 4..7 mirror
    0..3 in 0-based).
    """
    s = squared_amplitude
    sum_odd = (s[0] + s[2] + s[4] + s[6]) * 0.5
    sum_even = (s[1] + s[3] + s[5] + s[7]) * 0.5
    sa1 = _sqrt_dead_spectrum(s[0] + s[4] + sum_even)
    sa2 = _sqrt_dead_spectrum(s[1] + s[5] + sum_odd)
    sa3 = _sqrt_dead_spectrum(s[2] + s[6] + sum_even)
    sa4 = _sqrt_dead_spectrum(s[3] + s[7] + sum_odd)
    sigma_alpha = jnp.stack([sa1, sa2, sa3, sa4, sa1, sa2, sa3, sa4])
    sigma_t = _sqrt_dead_spectrum(jnp.sum(s))
    return sigma_t, sigma_alpha


def _sqrt_dead_spectrum(x: jnp.ndarray) -> jnp.ndarray:
    """``sqrt(x)`` of a squared amplitude, with a zero derivative where ``x == 0``.

    The squared amplitudes are non-negative by construction, and they are
    exactly 0 only where the spectrum has died: there ``_hines_integral_slope1``
    holds the integral at 0 (its ``maximum(., 0)``, and its zero where
    ``cutoff_wavenumber <= min_wavenumber``), so the derivative of ``x``
    itself is 0. A plain ``sqrt`` multiplies that 0 by its infinite slope at
    0, which makes the reverse-mode cotangent NaN. Forming the root on a safe
    operand at exactly 0 (the double-where) gives the dead level the
    plateau's zero derivative and leaves every value, NaN included, that of
    ``sqrt``.
    """
    dead = x == 0.0
    return jnp.where(dead, 0.0, jnp.sqrt(jnp.where(dead, 1.0, x)))


# ---------------------------------------------------------------------------
# Helper: Hines integral I_alpha (slope = 1)
# ---------------------------------------------------------------------------

def _hines_integral_slope1(
    azimuth_wind: jnp.ndarray,
    cutoff_wavenumber: jnp.ndarray,
    bv_freq_at_launch: jnp.ndarray,
    min_wavenumber: jnp.ndarray,
) -> jnp.ndarray:
    r"""Hines integral :math:`I_\alpha` for spectral slope = 1.

    This integral closes the level-by-level recursion in the doppler-
    spread sweep: the per-azimuth squared amplitude at level l is given
    by ``sigsqh_alpha[l] = sigfac[l] * ak_alpha * I_alpha``. Two
    branches: an analytic logarithmic form for typical conditions, and
    a 4-term Taylor expansion when ``|q*m| < 0.01`` or ``|q| < 1``
    where the analytic form is numerically unstable.

    The result is forced non-negative and zeroed where ``cutoff_wavenumber
    <= min_wavenumber`` (which is also where the per-azimuth do_alpha
    mask in the Fortran reference would be turned off).

    Args:
        azimuth_wind: background wind projected onto the azimuth (m/s).
        cutoff_wavenumber: per-azimuth cutoff vertical wavenumber (1/m).
        bv_freq_at_launch: scalar Brunt-Vaisala frequency at the launch
            level (rad/s).
        min_wavenumber: floor on the cutoff wavenumber (1/m).

    """
    q_min = 1.0
    qm_min = 0.01

    inv_bvfb = 1.0 / bv_freq_at_launch
    q_alpha = azimuth_wind * inv_bvfb
    qm = q_alpha * cutoff_wavenumber
    qmm = q_alpha * min_wavenumber
    use_taylor = (jnp.abs(qm) < qm_min) | (jnp.abs(q_alpha) < q_min)
    zeroed = cutoff_wavenumber <= min_wavenumber

    # Analytic branch (slope=1): -(log(1-qm) - (1-qm) - log(1-qmm) + (1-qmm)) / q^2
    #
    # On the branch's own lanes 1 - qm > 0. The cutoff there is above
    # ``min_wavenumber``, so it is this level's trial N_b / D or, where that
    # is not smaller, the running minimum. D = f_amp sigma_alpha + n_over_m + U
    # with n_over_m >= N / m_mol > 0, so for U > 0, q N_b / D = U / D < 1 and
    # the running minimum is no larger than the trial; for U <= 0, qm <= 0.
    # On a zeroed lane the cutoff is floored at ``min_wavenumber`` instead,
    # and a projected wind above N_b / min_wavenumber puts 1 - qm <= 0, where
    # the log's floor (1e-300, which is 0 in float32) gives log(0). The logs
    # are therefore formed on the stand-in qm = qmm = 0.5 off the branch's
    # lanes (the double-where): a ``where`` discards the unselected value but
    # not its derivative, and a zero cotangent times log's infinite slope at
    # 0 is NaN.
    inv_q2 = 1.0 / (q_alpha * q_alpha + 1e-300)
    analytic_lane = ~(use_taylor | zeroed)
    one_m_qm = 1.0 - jnp.where(analytic_lane, qm, 0.5)
    one_m_qmm = 1.0 - jnp.where(analytic_lane, qmm, 0.5)
    analytic = -(jnp.log(jnp.maximum(one_m_qm, 1e-300))
                 - one_m_qm
                 - jnp.log(jnp.maximum(one_m_qmm, 1e-300))
                 + one_m_qmm) * inv_q2

    # Taylor branch (Horner-evaluated to keep f32 accuracy):
    one_third = 1.0 / 3.0
    poly_qm = qm * qm * (0.5 + qm * (one_third + qm * (0.25 + qm * 0.2)))
    poly_qmm = qmm * qmm * (0.5 + qmm * (one_third + qmm * (0.25 + qmm * 0.2)))
    taylor = jnp.where(
        jnp.abs(q_alpha) < 1e-30,
        0.5 * (cutoff_wavenumber ** 2 - min_wavenumber ** 2),
        (poly_qm - poly_qmm) * inv_q2,
    )

    integral = jnp.where(use_taylor, taylor, analytic)

    integral = jnp.maximum(integral, 0.0)
    integral = jnp.where(zeroed, 0.0, integral)
    return integral


# ---------------------------------------------------------------------------
# Helper: trial cutoff wavenumber of the upward sweep
# ---------------------------------------------------------------------------

def _trial_cutoff_wavenumber(
    bv_freq_launch: jnp.ndarray,
    denominator: jnp.ndarray,
    running_min: jnp.ndarray,
) -> jnp.ndarray:
    r"""Trial cutoff :math:`m = N_b / D`, kept only where ``0 < m < running_min``.

    :math:`D = f_1 \sigma_\alpha + N/m_\text{sub} + U_\alpha` is the
    per-azimuth denominator of the level-by-level cutoff (Hines 1997). Where
    the quotient is not positive (the projected wind :math:`U_\alpha`
    outweighs the other terms) or not below the running minimum, the cutoff is
    the running minimum: the reference's quotient, then
    ``where(m <= 0, running_min, m)``, then ``minimum(m, running_min)``.

    The quotient is formed for the selection on a denominator replaced by 1
    where it is exactly 0, and formed again for the value only where it is
    kept (the double-where). Near :math:`D = 0` the projected wind cancels the
    other terms, the quotient's derivative is unbounded, and the discarding
    ``where``/``minimum`` would turn it into a NaN reverse-mode cotangent;
    where the quotient is kept, :math:`|D| > N_b / \mathrm{running\_min}`
    bounds it. The selection is written as the negation of the reference's
    two discarding tests, so a NaN quotient is kept and propagates as it does
    there. The value equals the reference's for every input except
    :math:`N_b = D = 0`, where the reference's quotient is NaN; that point
    does not occur, because ``_brunt_vaisala`` bounds :math:`N^2` away from 0.
    """
    nonzero = denominator != 0.0
    trial = bv_freq_launch / jnp.where(nonzero, denominator, 1.0)
    keep = nonzero & ~(trial <= 0.0) & ~(trial >= running_min)
    return jnp.where(
        keep, bv_freq_launch / jnp.where(keep, denominator, 1.0), running_min)


# ---------------------------------------------------------------------------
# Helper: 1-coeff-1 vertical smoother, applied N times, interior only
# ---------------------------------------------------------------------------

def _vertical_smoother(
    arr: jnp.ndarray,
    centre_weight: float,
    num_passes: int,
    top_index: int,
    bottom_index: int,
) -> jnp.ndarray:
    """Apply a 1-``centre_weight``-1 smoother ``num_passes`` times.

    Only indices ``top_index+1 .. bottom_index-1`` are averaged with
    their immediate neighbours; the boundary cells ``top_index`` and
    ``bottom_index`` keep their original values, and indices outside
    ``[top_index, bottom_index]`` are not touched. Index 0 = top.
    """
    if bottom_index <= top_index + 1:
        return arr
    sum_wts = centre_weight + 2.0

    def one_pass(a):
        prev_vals = a[top_index:bottom_index - 1]
        cur_vals = a[top_index + 1:bottom_index]
        next_vals = a[top_index + 2:bottom_index + 1]
        smoothed = (prev_vals + centre_weight * cur_vals + next_vals) / sum_wts
        return jnp.concatenate(
            [a[:top_index + 1], smoothed, a[bottom_index:]], axis=0,
        )

    if isinstance(num_passes, int) and jax.default_backend() == "mps":
        for _ in range(num_passes):
            arr = one_pass(arr)
        return arr

    def body(_, a):
        return one_pass(a)

    return lax.fori_loop(0, num_passes, body, arr)


# ---------------------------------------------------------------------------
# Helper: Brunt-Vaisala frequency from T profile (column)
# ---------------------------------------------------------------------------

def _brunt_vaisala(temperature: jnp.ndarray, pressure_full: jnp.ndarray,
                   surface_pressure: jnp.ndarray) -> jnp.ndarray:
    """Brunt-Vaisala frequency at full levels from a single column.

    Works in sigma = p/p_sfc coordinates and uses a finite-difference
    estimate of dT/dsigma against potential-temperature-like
    ``T / Pi^kappa``, then converts to N. Index 0 = top. Followed by a
    single forward log-pressure smoother to suppress noise.
    """
    rgocp = c.rd / c.cpd
    sigma = pressure_full / surface_pressure
    pi_kappa = sigma ** rgocp

    # Layer-centred dT/dsigma (lines 289-291 of the Fortran reference).
    dT_dsigma = ((temperature[1:] / pi_kappa[1:]
                  - temperature[:-1] / pi_kappa[:-1])
                 / (sigma[1:] - sigma[:-1]))
    dT_dsigma = jnp.minimum(dT_dsigma, -5.0 / sigma[1:])
    dT_dsigma = dT_dsigma * pi_kappa[1:]
    bvf2 = -dT_dsigma * sigma[1:] / c.rd
    bvf2 = jnp.maximum(bvf2, 0.0)
    bvfreq_inner = jnp.sqrt(bvf2) * c.grav / temperature[1:]

    # Pad index 0 with index 1 (Fortran line: ``bvfreq(:,1) = bvfreq(:,2)``).
    bvfreq = jnp.concatenate([bvfreq_inner[:1], bvfreq_inner])

    # Single-pass log-sigma smoother (lines 304-309 of the reference).
    ratios = 5.0 * jnp.log(sigma[1:] / sigma[:-1])

    def smooth_step(prev, rb):
        ratio, bvf_k = rb
        cur = (prev + ratio * bvf_k) / (1.0 + ratio)
        return cur, cur

    _unroll = max(bvfreq.shape[0] - 1, 1) if jax.default_backend() == "mps" else 1
    _, smoothed = lax.scan(
        smooth_step, bvfreq[0], (ratios, bvfreq[1:]), unroll=_unroll,
    )
    return jnp.concatenate([bvfreq[:1], smoothed])


# ---------------------------------------------------------------------------
# Main column algorithm (slope=1, naz=8)
# ---------------------------------------------------------------------------

def _hines_extro_column(
    bv_freq: jnp.ndarray,
    density: jnp.ndarray,
    layer_mass: jnp.ndarray,
    u_relative: jnp.ndarray,
    v_relative: jnp.ndarray,
    rms_launch: jnp.ndarray,
    config: HinesParameters,
    launch_idx: int,
    num_azimuths: int,
    smoothing_passes: int,
):
    """Doppler-spread sweep + flux + drag + heating for a single column.

    Args:
        bv_freq: Brunt-Vaisala frequency at full levels (rad/s),
            shape (nlev,). Index 0 = top.
        density: full-level air density (kg/m^3), shape (nlev,).
        layer_mass: full-level air mass per unit area (kg/m^2), shape
            (nlev,). Used to convert flux divergence into drag.
        u_relative, v_relative: zonal/meridional wind components
            relative to their values at the launch level (m/s), shape
            (nlev,). Above the launch level these carry the wave
            propagation; below, they are zero.
        rms_launch: scalar total RMS launch wind variance (m/s).
        config: tunable Hines parameters.
        launch_idx: 0-based index of the launch level (lower index =
            higher in the atmosphere). Static — must be a Python int.
        num_azimuths: number of azimuthal directions; must be 8.
        smoothing_passes: number of 1-2-1 smoother passes on m_alpha
            and sigma_t. Must be a Python int (for the fori_loop).

    Returns:
        ``(drag_u, drag_v, heating, diffco, flux_u, flux_v)``: all
        full-level arrays of shape (nlev,). drag in m/s^2, heating in
        W/kg, diffco in m^2/s, flux in Pa.

    """
    nlev = bv_freq.shape[0]
    f_amp = config.wave_amplitude_factor
    f_width = config.spectrum_width_factor
    f_mol = config.mol_diffusion_factor
    f_heat = config.heating_efficiency
    f_diff = config.diffusion_efficiency
    k_horiz = config.typical_horizontal_wavenumber
    m_min = config.min_vertical_wavenumber
    visc_min = 1.0e-10

    # Molecular viscosity profile — constant in this scheme (production
    # config never reaches altitudes where the real ν(z) matters).
    mol_visc = jnp.full((nlev,), 1.5e-5)

    bv_freq_launch = bv_freq[launch_idx]
    density_launch = density[launch_idx]

    # Project winds onto 8 azimuths at every level.
    azimuth_wind = jax.vmap(_project_winds_eight_azimuths)(
        u_relative, v_relative)

    # --- Initial conditions at the launch level --------------------------
    sqr_rms = rms_launch * rms_launch
    isotropic_anisotropy = jnp.full((num_azimuths,), 1.0 / num_azimuths)
    sqamp_launch = isotropic_anisotropy * sqr_rms                 # (8,)

    sigma_t_launch, sigma_a_launch = _rms_total_and_per_azimuth_8(sqamp_launch)
    m_min_sq = m_min ** 2
    m_alpha_launch = bv_freq_launch / (
        f_amp * sigma_a_launch + f_width * sigma_t_launch)
    spectral_amplitude = (
        2.0 * sqamp_launch / (m_alpha_launch ** 2 - m_min_sq))
    m_alpha_min_running_launch = m_alpha_launch                    # (8,)

    # --- Sweep upward from launch_idx-1 down to index 0 ------------------
    # At each iteration, level l is processed using sigma_t and
    # sigma_alpha at the level immediately below (carried as scalars from
    # the previous iteration or launch initialisation).

    def step(carry, xs):
        sigma_t_below, sigma_a_below, m_alpha_min_running, do_alpha = carry
        mol_visc_l, bv_freq_l, az_wind_l, density_l = xs

        n_over_m_turb = f_width * sigma_t_below
        visc = jnp.maximum(mol_visc_l, visc_min)
        n_over_m_mol = jnp.cbrt(bv_freq_l * k_horiz / visc) / f_mol
        n_over_m = jnp.where(
            bv_freq_l / n_over_m_turb >= n_over_m_mol,
            bv_freq_l / n_over_m_mol,
            n_over_m_turb,
        )

        m_trial = _trial_cutoff_wavenumber(
            bv_freq_launch,
            f_amp * sigma_a_below + n_over_m + az_wind_l,
            m_alpha_min_running)
        m_trial = jnp.maximum(m_trial, m_min)
        m_alpha_l = jnp.where(do_alpha, m_trial, m_min)
        m_alpha_min_running_new = jnp.minimum(m_alpha_min_running, m_alpha_l)

        integral = _hines_integral_slope1(
            az_wind_l, m_alpha_l, bv_freq_launch, m_min)
        do_alpha_new = do_alpha & (m_alpha_l > m_min)

        sigfac = ((density_launch / density_l)
                  * (bv_freq_l / bv_freq_launch))
        sqamp_new = sigfac * spectral_amplitude * integral
        sigma_t_new, sigma_a_new = _rms_total_and_per_azimuth_8(sqamp_new)

        new_carry = (sigma_t_new, sigma_a_new,
                     m_alpha_min_running_new, do_alpha_new)
        level_out = (m_alpha_l, sigma_t_new, sigma_a_new)
        return new_carry, level_out

    if launch_idx < 0:
        m_alpha = jnp.full(
            (nlev, num_azimuths), m_min, dtype=m_alpha_launch.dtype,
        ).at[launch_idx].set(m_alpha_launch)
        sigma_alpha = jnp.zeros(
            (nlev, num_azimuths), dtype=sigma_a_launch.dtype,
        ).at[launch_idx].set(sigma_a_launch)
        sigma_t = jnp.zeros(
            (nlev,), dtype=sigma_t_launch.dtype,
        ).at[launch_idx].set(sigma_t_launch)
    else:
        init_do_alpha = jnp.full((num_azimuths,), True)
        init = (sigma_t_launch, sigma_a_launch,
                m_alpha_min_running_launch, init_do_alpha)
        level_xs = (
            mol_visc[:launch_idx],
            bv_freq[:launch_idx],
            azimuth_wind[:launch_idx],
            density[:launch_idx],
        )
        _unroll = max(launch_idx, 1) if jax.default_backend() == "mps" else 1
        _, (top_m_alpha, top_sigma_t, top_sigma_a) = lax.scan(
            step, init, level_xs, reverse=True, unroll=_unroll,
        )
        n_below = nlev - launch_idx - 1
        m_alpha = jnp.concatenate(
            [top_m_alpha, m_alpha_launch[None, :],
             jnp.full((n_below, num_azimuths), m_min, dtype=m_alpha_launch.dtype)],
            axis=0,
        )
        sigma_alpha = jnp.concatenate(
            [top_sigma_a, sigma_a_launch[None, :],
             jnp.zeros((n_below, num_azimuths), dtype=sigma_a_launch.dtype)],
            axis=0,
        )
        sigma_t = jnp.concatenate(
            [top_sigma_t, sigma_t_launch[None],
             jnp.zeros((n_below,), dtype=sigma_t_launch.dtype)],
            axis=0,
        )

    # Per-column "is the spectrum still alive at this level?" mask.
    spectrum_alive = sigma_t > 1e-30

    # --- Vertical smoothing -----------------------------------------------
    # Only the interior between the model top and the launch level is
    # smoothed; boundaries stay fixed.
    smoothing_coeff = config.smoothing_coeff
    if smoothing_passes > 0:
        m_alpha = _vertical_smoother(
            m_alpha, smoothing_coeff, smoothing_passes, 0, launch_idx)
        sigma_t = _vertical_smoother(sigma_t, smoothing_coeff,
                                     smoothing_passes, 0, launch_idx)

    # --- Per-azimuth flux + zonal/meridional projection -------------------
    horiz_wavenumber = jnp.full((num_azimuths,), k_horiz)
    spectral_amplitude_x_k = spectral_amplitude * horiz_wavenumber
    flux_per_az = (spectral_amplitude_x_k[None, :] * (m_alpha - m_min)
                   * density_launch)
    flux_u = (flux_per_az[:, 0] - flux_per_az[:, 4]
              + _COS_PI_4 * (flux_per_az[:, 1] - flux_per_az[:, 3]
                             - flux_per_az[:, 5] + flux_per_az[:, 7]))
    flux_v = (flux_per_az[:, 2] - flux_per_az[:, 6]
              + _COS_PI_4 * (flux_per_az[:, 1] + flux_per_az[:, 3]
                             - flux_per_az[:, 5] - flux_per_az[:, 7]))

    # --- Drag from flux divergence ---------------------------------------
    # Top level uses a one-sided forward difference; below-launch levels
    # are masked to zero further down.
    drag_u_int = -(flux_u[:-1] - flux_u[1:]) / layer_mass[1:]
    drag_v_int = -(flux_v[:-1] - flux_v[1:]) / layer_mass[1:]
    drag_u_top = flux_u[0] / layer_mass[0]
    drag_v_top = flux_v[0] / layer_mass[0]
    drag_u = jnp.concatenate([jnp.array([drag_u_top]), drag_u_int])
    drag_v = jnp.concatenate([jnp.array([drag_v_top]), drag_v_int])

    below_launch_mask = jnp.arange(nlev) > launch_idx
    drag_u = jnp.where(below_launch_mask, 0.0, drag_u)
    drag_v = jnp.where(below_launch_mask, 0.0, drag_v)

    # --- Heating + diffusion (when enabled) ------------------------------
    visc_full = jnp.maximum(mol_visc, visc_min)
    cutoff_mol = jnp.cbrt(bv_freq * k_horiz / visc_full) / f_mol
    # The cutoff is ECHAM's MIN(m_sub_m_turb, m_sub_m_mol) (mo_midatm.f90::
    # hines_heat). The turbulence cutoff bv / (f_width sigma_t) is the
    # smaller one exactly where f_width sigma_t cutoff_mol > bv; everywhere
    # else — in particular wherever sigma_t is 0, which ECHAM skips with
    # ``losigma_t``: below the launch level on every column (never filled)
    # and wherever the spectrum has died — MIN takes the molecular cutoff,
    # so the quotient is only formed where it is selected (the double-where
    # on the denominator, as the ``zxrp1_base`` guard in
    # ``clouds/echam_1m.py`` does it). A floor under sigma_t is not enough:
    # the floored quotient's derivative (``1/den**2``, far below float32's
    # range) is infinite on those levels, and MIN's zero cotangent makes it a
    # NaN derivative with respect to ``spectrum_width_factor`` on every
    # column. The value is the same MIN.
    turbulence_limited = f_width * sigma_t * cutoff_mol > bv_freq
    cutoff_turb = bv_freq / (
        f_width * jnp.where(turbulence_limited, sigma_t, 1.0))
    cutoff_eff = jnp.where(
        turbulence_limited, jnp.minimum(cutoff_turb, cutoff_mol), cutoff_mol)

    factor = f_amp * sigma_alpha + (
        bv_freq / jnp.maximum(cutoff_eff, 1e-30))[:, None]
    dfdz_int = ((flux_per_az[:-1] - flux_per_az[1:])
                / layer_mass[1:, None] * factor[1:])
    # Fortran-quirk: the top-level dfdz uses ``mair(i, l)`` where ``l`` is
    # leftover from the prior loop and equals ``launch_idx + 1`` after gfortran
    # increments the loop variable past lev2. We mirror the bug for bit-
    # exactness. ``factor[0]`` (sigma_alpha[0], cutoff_eff[0]) IS recomputed
    # at the top in the reference, so we use those values.
    dfdz_top = -flux_per_az[0] / layer_mass[launch_idx + 1] * factor[0]
    dfdz = jnp.concatenate([dfdz_top[None, :], dfdz_int], axis=0)

    heatng_raw = -f_heat * jnp.sum(dfdz, axis=-1)
    heating = jnp.where(spectrum_alive, heatng_raw, 0.0)
    # Double-where on the cube root's argument: on a masked level (no
    # spectrum, or no heating) ``cbrt(maximum(heating, 0))`` is evaluated at
    # 0, where its derivative is infinite, and the ``where``'s zero cotangent
    # makes every ``diffco`` gradient NaN, so masked levels take the root of
    # 1 instead. Unmasked levels see their own heating: the value is the same.
    diffusing = spectrum_alive & (heatng_raw > 0.0)
    heating_diffusing = jnp.where(diffusing, heatng_raw, 1.0)
    diffco = jnp.where(
        diffusing,
        f_diff * jnp.cbrt(heating_diffusing)
        / jnp.maximum(cutoff_eff, 1e-30) ** (4.0 / 3.0),
        0.0,
    )
    heating = jnp.where(config.compute_heating > 0.5, heating, 0.0)
    diffco = jnp.where(config.compute_heating > 0.5, diffco, 0.0)

    return drag_u, drag_v, heating, diffco, flux_u, flux_v


def hines_gwd(
    pressure_half: jnp.ndarray,
    pressure_full: jnp.ndarray,
    height_half: jnp.ndarray,
    density: jnp.ndarray,
    layer_mass: jnp.ndarray,
    temperature: jnp.ndarray,
    u_wind: jnp.ndarray,
    v_wind: jnp.ndarray,
    config: HinesParameters,
    *,
    launch_level: int = 10,
    num_azimuths: int = 8,
    smoothing_passes: int = 5,
) -> Tuple[HinesTendencies, HinesState]:
    """Compute Hines GWD tendencies for a single atmospheric column.

    Args:
        pressure_half: pressure on half levels (Pa), shape (nlev+1,).
            Index 0 = top, index nlev = surface.
        pressure_full: pressure on full levels (Pa), shape (nlev,).
        height_half: half-level geopotential height above sea level
            (m), shape (nlev+1,).
        density: full-level air density (kg/m^3), shape (nlev,).
        layer_mass: full-level air mass per unit area (kg/m^2), shape
            (nlev,) — i.e. ``Δp / g``.
        temperature: full-level temperature (K), shape (nlev,).
        u_wind, v_wind: full-level zonal/meridional wind (m/s), shape
            (nlev,).
        config: tunable :class:`HinesParameters`.
        launch_level: number of levels above the surface from which the
            wave spectrum is launched (1-based count). Default 10.
        num_azimuths: must be 8 (only branch implemented).
        smoothing_passes: number of vertical-smoothing passes applied
            to ``m_alpha`` and ``sigma_t`` before the flux calculation.
            Default 5.

    Returns:
        ``(tendencies, state)`` — see :class:`HinesTendencies` and
        :class:`HinesState` for field documentation.

    """
    nlev = u_wind.shape[0]
    surface_pressure = pressure_half[-1]

    bv_freq = _brunt_vaisala(temperature, pressure_full, surface_pressure)

    # The 1-based ``levbot = nlev - launch_level`` becomes
    # ``nlev - launch_level - 1`` in 0-based indexing.
    launch_idx = nlev - launch_level - 1

    u_rel = u_wind - u_wind[launch_idx]
    v_rel = v_wind - v_wind[launch_idx]
    below_launch = jnp.arange(nlev) > launch_idx
    u_rel = jnp.where(below_launch, 0.0, u_rel)
    v_rel = jnp.where(below_launch, 0.0, v_rel)

    drag_u, drag_v, heating, diffco, flux_u, flux_v = _hines_extro_column(
        bv_freq, density, layer_mass, u_rel, v_rel,
        config.rms_launch_wind, config,
        launch_idx, num_azimuths, smoothing_passes,
    )

    return (
        HinesTendencies(dudt=drag_u, dvdt=drag_v, dissip=heating),
        HinesState(flux_u=flux_u, flux_v=flux_v, diffco=diffco),
    )


# ---------------------------------------------------------------------------
# Composable physics term wrapper
# ---------------------------------------------------------------------------

from typing import ClassVar  # noqa: E402

from flax import nnx  # noqa: E402

from jcm import constants as _physical_constants  # noqa: E402
from jcm.forcing import ForcingData  # noqa: E402
from jcm.physics.physics_term import PhysicsTerm  # noqa: E402
from jcm.physics_interface import PhysicsState, PhysicsTendency  # noqa: E402
from jcm.terrain import TerrainData  # noqa: E402


#: ECHAM's ``emiss_lev`` (``mo_gw_hines`` namelist): the launch level as a
#: count of levels above the surface. Used when neither launch key is given.
DEFAULT_LAUNCH_LEVEL = 10


def launch_level_from_pressure(vertical, launch_pressure_hpa: float) -> int:
    """Resolve a launch pressure to :func:`hines_gwd`'s ``launch_level`` count.

    Picks the full level whose reference pressure is nearest
    ``launch_pressure_hpa`` and returns its count above the surface, the
    same quantity as ECHAM's ``emiss_lev``: ``nlev - idx - 1`` for the
    top-first full-level index ``idx`` (the frame :func:`hines_gwd` works
    in). The reference pressure of a level is
    ``a_centers + b_centers * p0s1_bg`` for a hybrid coordinate and
    ``centers * p0s1_bg`` for a sigma coordinate, i.e. the level's pressure
    at the standard surface pressure ``constants.p0s1_bg``
    (:func:`jcm.physics.coords_util.reference_pressure_pa`, the definition
    the nudging profile and the hyperdiffusion mapping share).

    Args:
        vertical: dycore vertical-coordinate object (``a_centers`` /
            ``b_centers`` or ``centers``), top-first.
        launch_pressure_hpa: requested launch pressure (hPa).

    Returns:
        The static launch-level count, ``1 <= launch_level <= nlev - 1``.

    Raises:
        ValueError: if the pressure lies above the top full level or below
            the lowest level at which the scheme can launch (it reads the
            layer mass of the level below the launch level, so the lowest
            full level is excluded); the message names the valid range.

    """
    import numpy as np

    from jcm.physics.coords_util import reference_pressure_pa
    p_hpa = reference_pressure_pa(vertical) / 100.0
    nlev = p_hpa.size
    lo, hi = float(p_hpa[0]), float(p_hpa[nlev - 2])
    p = float(launch_pressure_hpa)
    if not (np.isfinite(p) and lo <= p <= hi):
        raise ValueError(
            f"launch_pressure_hpa={launch_pressure_hpa} is outside the range "
            f"this vertical grid can launch from: {lo:.4g} hPa (top full "
            f"level) to {hi:.4g} hPa (second-lowest full level; the scheme "
            f"needs a layer below the launch level), at the reference "
            f"surface pressure {float(_physical_constants.p0s1_bg) / 100.0:g} hPa."
        )
    idx = int(np.argmin(np.abs(p_hpa - p)))
    return nlev - idx - 1


class HinesGwd(PhysicsTerm):
    """Hines (1997) doppler-spread spectral non-orographic GWD.

    Composable physics term wrapping :func:`hines_gwd`. Operates on
    column-vectorized state ``(nlev, ncols)``. Reads ``pressure_full``,
    ``pressure_half``, ``height_half``, ``air_density`` from the
    moist-air diagnostics dict, computes per-layer mass ``Δp / g`` on
    the fly, and writes only u/v/T tendencies (no Data sub-struct —
    Hines is a pure tendency producer).

    The launch level is either ``launch_level`` (levels above the
    surface, ECHAM's ``emiss_lev``; 10 when neither key is given) or
    ``launch_pressure_hpa`` (resolved once in :meth:`cache_coords` to the
    nearest full level at the reference surface pressure, so one setting
    means the same height on vertical tables whose troposphere differs
    from ECHAM's). Giving both is an error. The resolved count selects an
    array slice and loop bound, so it is static Python data rather than a
    differentiable parameter leaf.
    """

    name: ClassVar[str] = "hines_gwd"
    category: ClassVar[str] = "hines"
    requires: ClassVar[tuple[str, ...]] = (
        "pressure_full", "pressure_half",
        "height_half", "air_density",
    )
    provides: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        params: HinesParameters | None = None,
        launch_level: int | None = None,
        launch_pressure_hpa: float | None = None,
    ):
        """Hold the scheme-native :class:`HinesParameters` and launch level.

        Args:
            params: scheme parameters (differentiable leaves).
            launch_level: levels above the surface to launch from (ECHAM
                ``emiss_lev``), ``>= 1``. Default (both launch keys
                ``None``): 10.
            launch_pressure_hpa: launch pressure (hPa) as the alternative
                to ``launch_level``; resolved in :meth:`cache_coords`.

        Raises:
            ValueError: if both launch keys are given, or ``launch_level``
                is not a positive integer.

        """
        if launch_level is not None and launch_pressure_hpa is not None:
            raise ValueError(
                "HinesGwd: give either launch_level (levels above the "
                "surface) or launch_pressure_hpa, not both "
                f"(got launch_level={launch_level}, "
                f"launch_pressure_hpa={launch_pressure_hpa})."
            )
        if launch_level is not None and int(launch_level) < 1:
            raise ValueError(
                f"HinesGwd: launch_level must be >= 1, got {launch_level}.")
        self.params = nnx.Param(params or HinesParameters.default())
        self.launch_pressure_hpa = (
            None if launch_pressure_hpa is None else float(launch_pressure_hpa))
        self._launch_level_explicit = launch_level is not None
        # Static (not a pytree leaf): selects an index and loop bounds.
        if launch_level is not None:
            self.launch_level = int(launch_level)
        elif launch_pressure_hpa is None:
            self.launch_level = DEFAULT_LAUNCH_LEVEL
        else:
            self.launch_level = None      # set by cache_coords

    def cache_coords(self, coords) -> None:
        """Resolve ``launch_pressure_hpa`` to the static launch-level count."""
        if self.launch_pressure_hpa is not None:
            self.launch_level = launch_level_from_pressure(
                coords.vertical, self.launch_pressure_hpa)
            return
        nlev = int(coords.vertical.layers)
        if self.launch_level < nlev:
            return
        if self._launch_level_explicit:
            raise ValueError(
                f"HinesGwd: launch_level={self.launch_level} needs more "
                f"than the {nlev} levels of this grid (valid: 1 to "
                f"{nlev - 1}).")
        # The unset default is ECHAM's count for ECHAM's grids. A stack
        # shallower than it (the idealised 8-layer grids) has no such level:
        # the launch index falls off the top of the column and the scheme
        # applies no drag. That stays a run, not an error, because those
        # grids are used to exercise the rest of the package; the warning
        # says what to set where Hines is meant to act.
        logging.getLogger(__name__).warning(
            "HinesGwd: the default launch level (%d levels above the "
            "surface, ECHAM's emiss_lev) does not exist on this %d-level "
            "grid, so the scheme applies no gravity-wave drag here. Set "
            "launch_pressure_hpa (or launch_level) to launch from a level "
            "this grid has.", self.launch_level, nlev)

    def __call__(
        self,
        state: PhysicsState,
        diagnostics: dict,
        forcing: ForcingData,
        terrain: TerrainData,
    ) -> tuple[PhysicsTendency, dict]:
        """Compute u/v tendencies + heating from Hines (1997)."""
        if self.launch_level is None:
            raise RuntimeError(
                "HinesGwd: launch_pressure_hpa is resolved in cache_coords, "
                "which was not called before the first step.")
        launch_level = int(self.launch_level)
        params = self.params.get_value()
        pressure_full = diagnostics["pressure_full"]
        pressure_half = diagnostics["pressure_half"]
        height_half = diagnostics["height_half"]
        air_density = diagnostics["air_density"]

        from jcm.physics.gravity_waves.hines import _hines_metal

        if _hines_metal.can_use_hines_metal(
            state, diagnostics, params, launch_level
        ):
            du, dv, dt_temp = _hines_metal.run_hines_metal_arrays(
                pressure_full=pressure_full,
                pressure_half=pressure_half,
                air_density=air_density,
                temperature=state.temperature,
                u_wind=state.u_wind,
                v_wind=state.v_wind,
                params=params,
                launch_level=launch_level,
            )
            return PhysicsTendency(
                u_wind=du,
                v_wind=dv,
                temperature=dt_temp,
                specific_humidity=jnp.zeros_like(state.specific_humidity),
                tracers={},
            ), diagnostics

        # Layer mass per unit area Δp / g, full-level array.
        layer_mass = (
            (pressure_half[1:, :] - pressure_half[:-1, :])
            / _physical_constants.grav
        )

        tend, _state = jax.vmap(
            lambda *a: hines_gwd(*a, params, launch_level=launch_level),
            in_axes=(1, 1, 1, 1, 1, 1, 1, 1),
            out_axes=(0, 0),
        )(
            pressure_half, pressure_full, height_half,
            air_density, layer_mass,
            state.temperature, state.u_wind, state.v_wind,
        )

        # Convert energy dissipation (W/kg) to a temperature tendency.
        dt_temperature = tend.dissip / _physical_constants.cpd

        return PhysicsTendency(
            u_wind=tend.dudt.T,
            v_wind=tend.dvdt.T,
            temperature=dt_temperature.T,
            specific_humidity=jnp.zeros_like(state.specific_humidity),
            tracers={},
        ), diagnostics

    def _call_mps_stacked(
        self,
        vec_state,
        state_tr_tup,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        acc_tr_list,
        tracer_keys,
        tr_idx_map,
        dyn_diag,
        dt_seconds,
        band_config,
        forcing,
        terrain,
    ):
        del (
            state_tr_tup,
            tracer_keys,
            tr_idx_map,
            dt_seconds,
            band_config,
            forcing,
            terrain,
        )
        if self.launch_level is None:
            return None
        launch_level = int(self.launch_level)
        params = self.params.get_value()
        from jcm.physics.gravity_waves.hines import _hines_metal

        if not _hines_metal.can_use_hines_metal(
            vec_state, dyn_diag, params, launch_level
        ):
            return None
        du, dv, dt_temp = _hines_metal.run_hines_metal_arrays(
            pressure_full=dyn_diag["pressure_full"],
            pressure_half=dyn_diag["pressure_half"],
            air_density=dyn_diag["air_density"],
            temperature=vec_state.temperature,
            u_wind=vec_state.u_wind,
            v_wind=vec_state.v_wind,
            params=params,
            launch_level=launch_level,
        )
        new_u, new_v, new_t = _hines_metal._get_hines_add_jit()(
            acc_u, acc_v, acc_t, du, dv, dt_temp
        )
        return new_u, new_v, new_t, acc_q, acc_tr_list, dyn_diag

    def _call_mps_mlx(
        self,
        vec_state,
        state_tr_mx,
        acc_u,
        acc_v,
        acc_t,
        acc_q,
        acc_tr_mx,
        stale_in_jax,
        mlx_ctx,
        tr_idx_map,
        dyn_diag,
        dt_seconds,
        forcing,
        terrain,
        mps_dev,
    ):
        del state_tr_mx, stale_in_jax, tr_idx_map, dt_seconds, forcing, terrain
        if self.launch_level is None:
            return None
        launch_level = int(self.launch_level)
        params = self.params.get_value()
        from jcm.physics.gravity_waves.hines import _hines_metal

        if not _hines_metal.can_use_hines_metal(
            vec_state, dyn_diag, params, launch_level
        ):
            return None
        import mlx.core as mx
        import numpy as np
        from jcm.physics._mps_staged import get_col_diag_mlx, jax_to_mx

        tp_mx = mlx_ctx.get("tp_mx")
        if tp_mx is not None:
            temp_mx = tp_mx[0]
            p_full_mx = tp_mx[1]
        else:
            temp_mx = jax_to_mx(vec_state.temperature)
            p_full_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_full")
        p_half_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "pressure_half")
        rho_mx = mlx_ctx.get("air_density_mx")
        if rho_mx is None:
            rho_mx = get_col_diag_mlx(mlx_ctx, dyn_diag, "air_density")
            mlx_ctx["air_density_mx"] = rho_mx
        uv_mx = mlx_ctx.get("uv_wind_mx")
        if uv_mx is None:
            uv_mx = (
                jax_to_mx(vec_state.u_wind),
                jax_to_mx(vec_state.v_wind),
            )
            mlx_ctx["uv_wind_mx"] = uv_mx
        du_mx, dv_mx, dt_mx = _hines_metal.run_hines_mlx(
            p_full_mx=p_full_mx,
            p_half_mx=p_half_mx,
            rho_mx=rho_mx,
            temp_mx=temp_mx,
            u_mx=uv_mx[0],
            v_mx=uv_mx[1],
            params=params,
            launch_level=launch_level,
        )
        if mlx_ctx.get("fuse_hines_into_sso", False):
            mlx_ctx["pending_gwd_d3_mx"] = (du_mx, dv_mx, dt_mx)
            return acc_u, acc_v, acc_t, acc_q, acc_tr_mx, dyn_diag
        d3_mx = mx.stack([du_mx, dv_mx, dt_mx], axis=0)
        mx.eval(d3_mx)
        d3_j = jax.device_put(np.array(d3_mx, copy=False), mps_dev)
        new_u, new_v, new_t = _hines_metal._get_hines_add3_jit()(
            acc_u, acc_v, acc_t, d3_j
        )
        return new_u, new_v, new_t, acc_q, acc_tr_mx, dyn_diag
