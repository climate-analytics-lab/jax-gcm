"""Neural network emulator for radiative transfer.

Implements the bidirectional RNN architecture from Ukkonen (2024) for emulating
the RTE+RRTMGP radiation scheme. Separate models handle shortwave (SW) and
longwave (LW) radiation, each predicting normalized flux profiles that are
converted to heating rates via flux divergence.

Reference: https://github.com/peterukk/rte-rrtmgp-nn (nn_dev branch)

"""

from typing import Optional

import jax
import jax.numpy as jnp
import tree_math

import jcm.constants as c
from jcm.guarded_math import clamped_divide, guarded_power
from jcm.utils import level_scan


# ---------------------------------------------------------------------------
# Activation functions
# ---------------------------------------------------------------------------

def softsign(x: jnp.ndarray) -> jnp.ndarray:
    """Softsign activation: x / (|x| + 1)."""
    return x / (jnp.abs(x) + 1.0)


def sigmoid(x: jnp.ndarray) -> jnp.ndarray:
    """Sigmoid activation."""
    return jax.nn.sigmoid(x)


ACTIVATIONS = {
    "softsign": softsign,
    "sigmoid": sigmoid,
    "relu": jax.nn.relu,
    "linear": lambda x: x,
    "tanh": jnp.tanh,
}


# ---------------------------------------------------------------------------
# Weight data structures
# ---------------------------------------------------------------------------

@tree_math.struct
class DenseWeights:
    """Weights for a single Dense layer: y = activation(x @ kernel + bias)."""

    kernel: jnp.ndarray  # (in_features, out_features)
    bias: jnp.ndarray    # (out_features,)


@tree_math.struct
class GRUWeights:
    """Weights for a GRU cell.

    Gate layout follows Keras convention: [z (update), r (reset), h (candidate)].
    ``kernel`` multiplies the input, ``recurrent_kernel`` multiplies the hidden state.
    """

    kernel: jnp.ndarray           # (input_dim, 3 * units)
    recurrent_kernel: jnp.ndarray # (units, 3 * units)
    bias: jnp.ndarray             # (2, 3 * units) — input bias + recurrent bias


@tree_math.struct
class SWEmulatorWeights:
    """Weights for the shortwave bidirectional-GRU emulator.

    Architecture (brnn.py):
      aux_dense_fwd  : albedo → initial state for forward GRU
      aux_dense_bwd  : albedo → initial state for backward GRU
      gru_fwd        : forward GRU (Bidirectional wrapper forward)
      gru_bwd        : backward GRU (Bidirectional wrapper backward)
      gru2           : second GRU on concatenated hidden states
      output_dense   : TimeDistributed Dense → 2 outputs (rsd_norm, rsu_norm)
    """

    aux_dense_fwd: DenseWeights
    aux_dense_bwd: DenseWeights
    gru_fwd: GRUWeights
    gru_bwd: GRUWeights
    gru2: GRUWeights
    output_dense: DenseWeights


@tree_math.struct
class LWEmulatorWeights:
    """Weights for the longwave GRU emulator.

    Architecture (brnn2.py):
      gru_fwd       : forward GRU
      surface_dense : Dense on [last_state, emissivity]
      gru_bwd       : backward GRU (go_backwards=True)
      gru3          : third GRU on concatenated hidden states
      output_dense  : TimeDistributed Dense → 2 outputs (rld_norm, rlu_norm)
    """

    gru_fwd: GRUWeights
    surface_dense: DenseWeights
    gru_bwd: GRUWeights
    gru3: GRUWeights
    output_dense: DenseWeights


@tree_math.struct
class EmulatorWeights:
    """All weights for the emulated radiation scheme.

    Both slots hold :class:`LWEmulatorWeights`-shaped weights: upstream's
    shipped shortwave model (``bigru_gru_16``) uses this surface-aux
    architecture, not the bidirectional one, and it is the only variant
    verified against a real checkpoint. It also emits at ``nlev+1``
    interfaces, where the fluxes actually live. The aux input is surface
    albedo for SW and emissivity for LW.

    :class:`SWEmulatorWeights` and :func:`sw_emulator_column` remain as
    the bidirectional alternative for the architecture sweep.
    """

    sw: LWEmulatorWeights
    lw: LWEmulatorWeights


@tree_math.struct
class InputScaling:
    """Affine input scaling: ``x_scaled = (x - x_offset) / x_max``.

    ``x_offset`` defaults to 0, which reduces this to the reference
    divide-by-max convention and is what upstream checkpoints want. Fitting
    an offset matters for features whose useful range sits far from zero:
    temperature spans ~200-320 K, so divide-by-max alone leaves it in
    [0.62, 1.0] with a standard deviation of 0.04, and the network has to
    learn large weights to resolve the variation it cares about.
    """

    x_max: jnp.ndarray  # (n_features,)
    x_offset: jnp.ndarray = 0.0  # (n_features,) or scalar


# ---------------------------------------------------------------------------
# GRU cell
# ---------------------------------------------------------------------------

def gru_cell(
    x: jnp.ndarray,
    h: jnp.ndarray,
    weights: GRUWeights,
) -> jnp.ndarray:
    """Single GRU step.

    Args:
        x: Input vector (input_dim,).
        h: Previous hidden state (units,).
        weights: GRU weights.

    Returns:
        New hidden state (units,).

    """
    units = h.shape[-1]

    # Gate projections
    x_z = x @ weights.kernel[:, :units]
    x_r = x @ weights.kernel[:, units:2*units]
    x_h = x @ weights.kernel[:, 2*units:]

    h_z = h @ weights.recurrent_kernel[:, :units]
    h_r = h @ weights.recurrent_kernel[:, units:2*units]

    # Keras uses two bias rows: input_bias and recurrent_bias
    bx = weights.bias[0]
    bh = weights.bias[1]

    z = sigmoid(x_z + bx[:units] + h_z + bh[:units])
    r = sigmoid(x_r + bx[units:2*units] + h_r + bh[units:2*units])

    h_candidate = jnp.tanh(
        x_h + bx[2*units:] + r * (h @ weights.recurrent_kernel[:, 2*units:] + bh[2*units:])
    )

    h_new = z * h + (1.0 - z) * h_candidate
    return h_new


# ---------------------------------------------------------------------------
# GRU sequence processing
# ---------------------------------------------------------------------------

def gru_forward_sequence(
    x_seq: jnp.ndarray,
    h0: jnp.ndarray,
    weights: GRUWeights,
) -> jnp.ndarray:
    """Run a GRU forward over a sequence.

    Args:
        x_seq: Input sequence (seq_len, input_dim).
        h0: Initial hidden state (units,).
        weights: GRU weights.

    Returns:
        Hidden states at all time steps (seq_len, units).

    """
    def step(h, x):
        h_new = gru_cell(x, h, weights)
        return h_new, h_new

    _, hidden_seq = level_scan(step, h0, x_seq)
    return hidden_seq


def gru_backward_sequence(
    x_seq: jnp.ndarray,
    h0: jnp.ndarray,
    weights: GRUWeights,
    realign: bool = True,
) -> jnp.ndarray:
    """Run a GRU backward over a sequence (go_backwards=True).

    Args:
        x_seq: Input sequence (seq_len, input_dim).
        h0: Initial hidden state (units,).
        weights: GRU weights.
        realign: If True, reverse the output back so element ``i`` is the
            state *at* level ``i``, which is what a concat against a
            forward pass needs (Keras ``Bidirectional`` semantics). If
            False, leave it in computation order — a bare Keras
            ``GRU(go_backwards=True, return_sequences=True)`` does not
            reverse its output, so reproducing upstream ``rte-rrtmgp-nn``
            checkpoints requires this.

    Returns:
        Hidden states at all time steps (seq_len, units).

    """
    hidden_rev = gru_forward_sequence(x_seq[::-1], h0, weights)
    return hidden_rev[::-1] if realign else hidden_rev


# ---------------------------------------------------------------------------
# Dense layer
# ---------------------------------------------------------------------------

def dense(x: jnp.ndarray, weights: DenseWeights, activation=None) -> jnp.ndarray:
    """Apply a Dense layer: y = activation(x @ kernel + bias).

    Works for both single vectors and batched (seq_len, features) inputs
    (TimeDistributed pattern).
    """
    y = x @ weights.kernel + weights.bias
    if activation is not None:
        y = activation(y)
    return y


# ---------------------------------------------------------------------------
# Input preprocessing
# ---------------------------------------------------------------------------

# Smallest mixing ratio fed to the quartic-root transform. A spectral
# dycore delivers small negative humidity from Gibbs ringing and
# (-1e-12) ** 0.25 is NaN, so the floor is required, not defensive.
# 1e-15 kg/kg is far below any radiatively active amount.
GAS_FLOOR = 1e-15

# Floor for cloud water/ice paths (kg/m^2) before the fourth-root feature
# transform. 1e-12 kg/m^2 is ~9 orders of magnitude below a radiatively
# detectable path; it exists to keep the derivative finite at zero cloud.
CLOUD_PATH_FLOOR = 1e-12

# Mixing ratio [kg/kg] and cloud path [kg/m^2] below which the fourth-root
# features are constants in the derivative. The slope of ``x ** 0.25`` grows as
# ``x ** -0.75``, 4e10 at the gas floor and 2.5e8 at the path floor, large
# enough to overflow float32 within a few chained operations of a differentiated
# rollout. 1e-12 kg/kg is about a millionth of the stratospheric water vapour the
# model carries (2-4e-6 kg/kg); 1e-9 kg/m^2 (1e-6 g/m^2) is below the 2e-6 g/m^2 width of
# RRTMGP's cloud presence gate, so no radiatively active cloud lies in the held
# band.
GAS_HOLD = 1e-12

# Droplet-number enhancement [1] at and below which the fill radius is a constant
# in the derivative; a ratio of droplet numbers under 1e-3 is not a physical
# enhancement.
_CDNC_FACTOR_HOLD = 1e-3
CLOUD_PATH_HOLD = 1e-9

# Aerosol optical depth below which the AOD-weighted mean single-scattering
# albedo and asymmetry factor are constants in the derivative: the weights
# vanish with the optical depth, and 1e-8 is far below any radiatively
# relevant extinction in one layer.
AEROSOL_AOD_HOLD = 1e-8


def _band_features(
    aod: jnp.ndarray,
    ssa: jnp.ndarray,
    asy: jnp.ndarray,
    band_mode: str,
) -> list[jnp.ndarray]:
    """Turn per-band aerosol optics into per-level input features.

    Args:
        aod / ssa / asy: Per-band optics, ``(n_bnd, nlev)``.
        band_mode: ``"per_band"`` keeps every band (highest fidelity,
            ``3 * n_bnd`` features); ``"broadband"`` collapses to three
            (AOD summed over bands, AOD-weighted SSA and asymmetry);
            ``"none"`` drops aerosol entirely, matching the upstream
            feature set.

    Band optics are strongly correlated across bands, so ``"broadband"``
    buys a 16x narrower input for a modest fidelity loss. Which is the
    better trade is an empirical question for the training sweep, hence
    the switch rather than a fixed layout.

    Returns:
        List of ``(nlev,)`` feature arrays.

    """
    if band_mode == "none":
        return []
    if band_mode == "per_band":
        return [*aod, *ssa, *asy]
    if band_mode == "broadband":
        # AOD-weighted means: SSA and asymmetry are intensive, so summing
        # them across bands would be meaningless.
        total = jnp.sum(aod, axis=0)
        return [total,
                clamped_divide(jnp.sum(ssa * aod, axis=0), total,
                               floor=1e-30, hold=AEROSOL_AOD_HOLD),
                clamped_divide(jnp.sum(asy * aod, axis=0), total,
                               floor=1e-30, hold=AEROSOL_AOD_HOLD)]
    raise ValueError(
        f"Unknown band_mode {band_mode!r}; expected 'per_band', "
        "'broadband' or 'none'."
    )


def n_input_features(band_mode: str, n_bnd: int, n_base: int = 10) -> int:
    """Return the number of input features a given band handling produces.

    Lets the weight initialisers and the training driver size the input
    layer without building a dummy column first. ``n_base`` is 10 for the
    features this module builds; earlier jax-gcm checkpoints predate the two
    effective-radius features and need ``n_base=8``, and upstream
    ``rte-rrtmgp-nn`` ones also predate cloud fraction and need ``n_base=7``.
    """
    extra = {"none": 0, "broadband": 3, "per_band": 3 * n_bnd}
    if band_mode not in extra:
        raise ValueError(
            f"Unknown band_mode {band_mode!r}; expected 'per_band', "
            "'broadband' or 'none'."
        )
    return n_base + extra[band_mode]


def _cloud_path_feature(path: jnp.ndarray) -> jnp.ndarray:
    """Fourth-root transform of a cloud water/ice path.

    The raw paths are extremely skewed -- most columns are clear and a few
    carry three orders of magnitude more condensate -- so dividing by their
    maximum crushes almost every value to ~0.004 and hides the cloud signal.
    The same fourth root the gas features use spreads them across the range
    the GRU can resolve, and is a reasonable compression of an optical depth
    that enters transmittance exponentially.

    Floored like the gas features, and for a sharper reason: d/dx x^0.25 is
    infinite at x = 0, and cloud path is EXACTLY zero over most of the grid.
    Offline that is harmless (features are constants with respect to the
    weights), but in a differentiated rollout cloud water at step n depends on
    the emulator's heating at step n-1, so the infinity enters the weight
    gradient and NaNs it. The floor is far below any radiatively meaningful
    path, so the forward function is unchanged to float32 precision.
    """
    return guarded_power(path, 0.25, floor=CLOUD_PATH_FLOOR, hold=CLOUD_PATH_HOLD)


def apply_input_scaling(x: jnp.ndarray, scaling: InputScaling) -> jnp.ndarray:
    """Apply the affine input scaling (see :class:`InputScaling`).

    Public because the offline trainer scales its features with it too: train
    and inference must agree bit for bit, so they share one implementation
    rather than two that can drift.

    ``d/dx`` never needs ``x_max**2`` (``x_max`` does not depend on ``x``),
    so the 1e-30 floor was harmless for the feature gradient. ``d/d(x_max)``
    does (#971): ``InputScaling`` is a ``tree_math.struct``, so its leaves
    are differentiable like any other pytree, and ``1e-30``'s square
    underflows float32, NaN-ing that gradient at a constant-in-training
    feature (``x_max = 0``) -- a state the packaged checkpoint's trained
    scalings never reach but which the type does not rule out.

    The floor is 1e-15, not a value closer to a "typical" scaling (some
    trace-gas features are mass mixing ratios with a trained ``x_max`` as
    small as ~1e-6 -- e.g. CH4 -- so a floor anywhere near that range would
    risk silently rescaling a real feature, exactly the mistake this floor
    exists to avoid repeating; see the review on PR #1113 that caught the
    same error in `mam4_jax.relative_humidity`). 1e-15 sits ~1e9 below any
    plausible physical scaling constant while its square (1e-30) is still a
    normal float32 number, comfortably above the ~1.08e-19 bound on the
    *unsquared* denominator -- so the scaled feature is unchanged for any
    real checkpoint, and ``d/d(x_max)`` is finite at ``x_max = 0``.
    """
    return (x - scaling.x_offset) / jnp.maximum(scaling.x_max, 1e-15)


#: Radius features [um] the packaged checkpoint was trained with in a layer
#: that holds none of the phase: the training labeller filled such layers with
#: the grey-scheme liquid radius ``11 um * cdnc_factor**(-1/3)``
#: (``cloud_optics.effective_radius_liquid``) and the Moss/Foot law's finite
#: placeholder for zero ice water, 83.8 um (``cloud_optics.effective_radius_ice``).
_TRAINED_ICE_RADIUS_FILL_UM = 83.8


def emulator_radius_features(
    r_eff_liq_um: jnp.ndarray,
    r_eff_ice_um: jnp.ndarray,
    cloud_water_in_cloud: jnp.ndarray,
    cloud_ice_in_cloud: jnp.ndarray,
    cdnc_factor: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the emulator's effective-radius features (um).

    Where a layer holds the phase (positive in-cloud condensate as the
    radiation sees it), the feature is the radius RRTMGP radiates that state
    with (``cloud_optics.radiation_effective_radii``), so the network is fed
    the radius of the radiation it emulates. Where the layer holds none of the
    phase, RRTMGP's radius is 0 and weights nothing, but the packaged weights
    were never shown a 0: their training features filled those layers with
    ``11 um * cdnc_factor**(-1/3)`` (liquid) and 83.8 um (ice). The feature
    keeps that fill so every clear layer stays inside the trained input
    range. The switch sits where the phase's condensate path, and with it
    the radius's radiative weight, is zero. It exists only for the packaged
    checkpoint, which retraining against these features removes (#881).

    Shared by the emulator term and the training-data generator
    (``tools/radiation_emulator/generate_training_data.py``), so stored
    features and runtime features have one definition.
    """
    # ``cdnc_factor`` is a droplet-number enhancement >= 1 (1 = clean); the
    # derivative is held below ``_CDNC_FACTOR_HOLD`` where a negative
    # fractional power would otherwise overflow.
    fill_liq = 11.0 * guarded_power(
        cdnc_factor, -1.0 / 3.0, hold=_CDNC_FACTOR_HOLD)
    return (
        jnp.where(cloud_water_in_cloud > 0.0, r_eff_liq_um, fill_liq),
        jnp.where(cloud_ice_in_cloud > 0.0, r_eff_ice_um,
                  _TRAINED_ICE_RADIUS_FILL_UM),
    )


def preprocess_sw_inputs(
    temperature: jnp.ndarray,
    pressure: jnp.ndarray,
    h2o: jnp.ndarray,
    o3: jnp.ndarray,
    cloud_water: jnp.ndarray,
    cloud_ice: jnp.ndarray,
    cloud_fraction: jnp.ndarray,
    cos_zenith: jnp.ndarray,
    scaling: InputScaling,
    r_eff_liq_um: jnp.ndarray,
    r_eff_ice_um: jnp.ndarray,
    aerosol_aod: Optional[jnp.ndarray] = None,
    aerosol_ssa: Optional[jnp.ndarray] = None,
    aerosol_asy: Optional[jnp.ndarray] = None,
    band_mode: str = "none",
) -> jnp.ndarray:
    """Prepare SW NN inputs from atmospheric profiles.

    Follows the reference preprocessing: log(pressure), power transforms
    for gases, divide-by-max scaling.

    Args:
        temperature: Temperature profile (nlev,) [K].
        pressure: Pressure at full levels (nlev,) [Pa].
        h2o: Water vapour mass mixing ratio (nlev,) [kg/kg].
        o3: Ozone mass mixing ratio (nlev,) [kg/kg].
        cloud_water: Cloud liquid water path (nlev,) [kg/m^2].
        cloud_ice: Cloud ice water path (nlev,) [kg/m^2].
        cloud_fraction: Cloud area fraction (nlev,) [0-1].
        cos_zenith: Cosine of solar zenith angle (scalar).
        scaling: Input normalization coefficients.
        r_eff_liq_um / r_eff_ice_um: effective-radius features (um, nlev),
            i.e. the output of :func:`emulator_radius_features`. See below.
        aerosol_aod / aerosol_ssa / aerosol_asy: Per-SW-band optics,
            ``(n_bnd_sw, nlev)``. Required unless ``band_mode="none"``.
        band_mode: See :func:`_band_features`.

    Returns:
        Scaled input array (nlev, n_features), features ordered
        ``[T, log(p), h2o^1/4, o3^1/4, lwp, iwp, cf, mu0, r_liq, r_ice,
        *aerosol]``.

    """
    log_p = jnp.log(jnp.maximum(pressure, 1.0))
    h2o_t = guarded_power(h2o, 0.25, floor=GAS_FLOOR, hold=GAS_HOLD)
    o3_t = guarded_power(o3, 0.25, floor=GAS_FLOOR, hold=GAS_HOLD)

    mu0 = jnp.broadcast_to(cos_zenith, temperature.shape)

    # Cloud fraction is a separate feature, not folded into the paths. The
    # paths are grid means (in-cloud water x cf), so at equal mean path a thin
    # overcast layer and a thick broken one are indistinguishable without it --
    # and their shortwave reflectance is not, being nonlinear in optical depth.
    # Effective radius enters because optical depth goes as LWP/r_eff: at a
    # fixed water path a 5 um droplet cloud is ~2x the optical depth of an
    # 11 um one, and without this the network can only predict the training
    # mean. Fed as :func:`emulator_radius_features`, the radius RRTMGP
    # radiates the layer with where the phase is present; the labels are
    # generated by RRTMGP driven with these same values.
    features = [temperature, log_p, h2o_t, o3_t,
                _cloud_path_feature(cloud_water),
                _cloud_path_feature(cloud_ice), cloud_fraction, mu0,
                r_eff_liq_um, r_eff_ice_um]
    if band_mode != "none":
        features += _band_features(
            aerosol_aod, aerosol_ssa, aerosol_asy, band_mode,
        )
    return apply_input_scaling(jnp.stack(features, axis=-1), scaling)


def preprocess_lw_inputs(
    temperature: jnp.ndarray,
    pressure: jnp.ndarray,
    h2o: jnp.ndarray,
    o3: jnp.ndarray,
    cloud_water: jnp.ndarray,
    cloud_ice: jnp.ndarray,
    cloud_fraction: jnp.ndarray,
    co2_vmr: float,
    scaling: InputScaling,
    r_eff_liq_um: jnp.ndarray,
    r_eff_ice_um: jnp.ndarray,
    aerosol_aod: Optional[jnp.ndarray] = None,
    aerosol_ssa: Optional[jnp.ndarray] = None,
    aerosol_asy: Optional[jnp.ndarray] = None,
    band_mode: str = "none",
) -> jnp.ndarray:
    """Prepare LW NN inputs from atmospheric profiles.

    Args:
        temperature: Temperature profile (nlev,) [K].
        pressure: Pressure at full levels (nlev,) [Pa].
        h2o: Water vapour mass mixing ratio (nlev,) [kg/kg].
        o3: Ozone mass mixing ratio (nlev,) [kg/kg].
        cloud_water: Cloud liquid water path (nlev,) [kg/m^2].
        cloud_ice: Cloud ice water path (nlev,) [kg/m^2].
        cloud_fraction: Cloud area fraction (nlev,) [0-1].
        co2_vmr: CO2 volume mixing ratio (scalar).
        scaling: Input normalization coefficients.
        aerosol_aod / aerosol_ssa / aerosol_asy: Per-LW-band optics,
            ``(n_bnd_lw, nlev)``. Required unless ``band_mode="none"``.
        band_mode: See :func:`_band_features`.

    Returns:
        Scaled input array (nlev, n_features), features ordered
        ``[T, log(p), h2o^1/4, o3^1/4, lwp, iwp, cf, co2, r_liq, r_ice,
        *aerosol]``.

    """
    log_p = jnp.log(jnp.maximum(pressure, 1.0))
    h2o_t = guarded_power(h2o, 0.25, floor=GAS_FLOOR, hold=GAS_HOLD)
    o3_t = guarded_power(o3, 0.25, floor=GAS_FLOOR, hold=GAS_HOLD)
    co2 = jnp.broadcast_to(jnp.asarray(co2_vmr), temperature.shape)

    # Resolved effective radii; see :func:`preprocess_sw_inputs`. Ice radius
    # matters more here than liquid: cirrus emissivity depends on it directly.
    features = [temperature, log_p, h2o_t, o3_t,
                _cloud_path_feature(cloud_water),
                _cloud_path_feature(cloud_ice), cloud_fraction, co2,
                r_eff_liq_um, r_eff_ice_um]
    if band_mode != "none":
        features += _band_features(
            aerosol_aod, aerosol_ssa, aerosol_asy, band_mode,
        )
    return apply_input_scaling(jnp.stack(features, axis=-1), scaling)


# ---------------------------------------------------------------------------
# SW emulator (bidirectional GRU — brnn.py architecture)
# ---------------------------------------------------------------------------

def sw_emulator_column(
    x_seq: jnp.ndarray,
    surface_albedo: jnp.ndarray,
    weights: SWEmulatorWeights,
) -> jnp.ndarray:
    """Run the SW bidirectional-GRU emulator for one column.

    Args:
        x_seq: Preprocessed input features (nlev, n_features).
        surface_albedo: Surface albedo (1,).
        weights: SW emulator weights.

    Returns:
        Normalized flux predictions (nlev, 2) — (rsd_norm, rsu_norm).
        These represent the fraction of TOA flux reaching each level (down)
        and reflected upward (up), before boundary-condition reconstruction.

    """
    nneur = weights.gru_fwd.recurrent_kernel.shape[0]

    # Auxiliary inputs: albedo → initial hidden states for bidirectional GRU
    h0_fwd = dense(surface_albedo, weights.aux_dense_fwd, activation=None)
    h0_bwd = dense(surface_albedo, weights.aux_dense_bwd, activation=None)

    # Bidirectional GRU (merge_mode='concat')
    hidden_fwd = gru_forward_sequence(x_seq, h0_fwd, weights.gru_fwd)
    hidden_bwd = gru_backward_sequence(x_seq, h0_bwd, weights.gru_bwd)
    hidden_bi = jnp.concatenate([hidden_fwd, hidden_bwd], axis=-1)

    # Second GRU
    h0_gru2 = jnp.zeros(nneur)
    hidden2 = gru_forward_sequence(hidden_bi, h0_gru2, weights.gru2)

    # Output dense (sigmoid activation)
    output = dense(hidden2, weights.output_dense, activation=sigmoid)
    return output


def reconstruct_sw_fluxes(
    nn_output: jnp.ndarray,
    toa_sw_down: jnp.ndarray,
    surface_albedo: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Reconstruct physical SW fluxes from normalized NN output.

    Args:
        nn_output: NN predictions (nlev, 2) — normalized (down, up) per layer.
        toa_sw_down: Incoming SW flux at TOA (scalar, W/m^2).
        surface_albedo: Surface albedo (scalar).

    Returns:
        sw_flux_down: Downward SW flux at interfaces (nlev+1,) [W/m^2].
        sw_flux_up: Upward SW flux at interfaces (nlev+1,) [W/m^2].

    """
    rsd_norm = nn_output[:, 0]  # normalized downwelling per layer
    rsu_norm = nn_output[:, 1]  # normalized upwelling per layer

    # Downwelling: TOA boundary = toa_sw_down, then NN predictions
    rsd = jnp.concatenate([jnp.array([1.0]), rsd_norm]) * toa_sw_down

    # Upwelling: NN predictions, then surface reflection = albedo * rsd_surface
    rsu_surface = surface_albedo * rsd[-1]
    rsu = jnp.concatenate([rsu_norm * toa_sw_down, jnp.array([rsu_surface])])

    return rsd, rsu


def reconstruct_sw_interface_fluxes(
    nn_output: jnp.ndarray,
    toa_sw_down: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Scale normalized all-sky + clear-sky SW output to W/m^2.

    Args:
        nn_output: NN predictions at interfaces (nlev+1, 4), ordered
            (down, up, down_clear, up_clear) as fractions of the
            incoming TOA flux.
        toa_sw_down: Incoming SW flux at TOA (scalar, W/m^2).

    Normalizing by the incoming flux makes the target scale-free, so the
    network sees the same distribution at every solar zenith angle and at
    night. The TOA downward boundary is then exact by construction rather
    than something the network has to learn.

    Returns:
        ``(down, up, down_clear, up_clear)``, each (nlev+1,) [W/m^2].

    """
    fluxes = nn_output * toa_sw_down
    down = fluxes[:, 0].at[0].set(toa_sw_down)
    down_clear = fluxes[:, 2].at[0].set(toa_sw_down)
    return down, fluxes[:, 1], down_clear, fluxes[:, 3]


def lw_flux_scale(
    surface_temperature: jnp.ndarray,
    temperature: jnp.ndarray,
) -> jnp.ndarray:
    """Return the longwave flux normalizing scale sigma*T_max^4 [W/m^2].

    ``T_max`` is the warmest temperature anywhere in the column, surface
    included. No longwave flux at any interface can exceed black-body
    emission at that temperature, so every normalized target lands in
    [0, 1] — which is exactly the range the network's sigmoid output can
    represent.

    Scaling by the *surface emission* eps*sigma*T_s^4 instead does not
    have that property: over a cold surface under a warmer atmosphere
    (polar night, Antarctica) the outgoing longwave exceeds the surface
    emission, and in RRTMGP-labelled T63L47 columns ~14% of upward
    longwave values land above 1 that way, reaching 1.28 — unreachable
    for a sigmoid, so the error could not be trained away.
    """
    t_max = jnp.maximum(surface_temperature, jnp.max(temperature))
    return c.sbc * t_max ** 4


def reconstruct_lw_interface_fluxes(
    nn_output: jnp.ndarray,
    surface_temperature: jnp.ndarray,
    temperature: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Scale normalized all-sky + clear-sky LW output to W/m^2.

    Args:
        nn_output: NN predictions at interfaces (nlev+1, 4), ordered
            (down, up, down_clear, up_clear), normalized by
            :func:`lw_flux_scale`.
        surface_temperature: Surface temperature (scalar, K).
        temperature: Column temperature profile (nlev,) [K].

    Surface emissivity is not part of the scale; the network receives it
    as the auxiliary input to its surface dense layer instead, so the
    dependence is learned rather than imposed.

    Returns:
        ``(down, up, down_clear, up_clear)``, each (nlev+1,) [W/m^2].

    """
    fluxes = nn_output * lw_flux_scale(surface_temperature, temperature)
    return fluxes[:, 0], fluxes[:, 1], fluxes[:, 2], fluxes[:, 3]


# ---------------------------------------------------------------------------
# LW emulator (forward-backward GRU — brnn2.py architecture)
# ---------------------------------------------------------------------------

def lw_emulator_column(
    x_seq: jnp.ndarray,
    surface_emissivity: jnp.ndarray,
    weights: LWEmulatorWeights,
    realign_backward: bool = True,
) -> jnp.ndarray:
    """Run the LW forward-backward GRU emulator for one column.

    Architecture: Forward GRU → surface Dense (last state + emissivity) →
    append to sequence → backward GRU → optional 3rd GRU → Dense output.

    Args:
        x_seq: Preprocessed input features (nlev, n_features).
        surface_emissivity: Surface emissivity (1,).
        weights: LW emulator weights.
        realign_backward: Pair the backward state *at* each level with the
            forward state there. False reproduces upstream checkpoints,
            whose bare Keras ``go_backwards`` GRU leaves its output in
            computation order and so concatenates level ``i`` against
            level ``nlev - i``. See :func:`gru_backward_sequence`.

    Returns:
        Normalized flux predictions (nlev+1, 2) — (rld_norm, rlu_norm).

    """
    nneur = weights.gru_fwd.recurrent_kernel.shape[0]
    h0 = jnp.zeros(nneur)

    # Forward GRU
    hidden_fwd = gru_forward_sequence(x_seq, h0, weights.gru_fwd)
    last_state = hidden_fwd[-1]

    # Surface processing: Dense on [last_state, emissivity]
    surface_input = jnp.concatenate([last_state, surface_emissivity])
    surface_hidden = dense(surface_input, weights.surface_dense, activation=None)

    # Append surface hidden state to forward sequence
    hidden_fwd_extended = jnp.concatenate(
        [hidden_fwd, surface_hidden[jnp.newaxis, :]], axis=0
    )

    # Backward GRU on extended sequence
    h0_bwd = jnp.zeros(nneur)
    hidden_bwd = gru_backward_sequence(
        hidden_fwd_extended, h0_bwd, weights.gru_bwd, realign=realign_backward,
    )

    # Concatenate forward and backward
    hidden_concat = jnp.concatenate([hidden_fwd_extended, hidden_bwd], axis=-1)

    # Third GRU
    h0_gru3 = jnp.zeros(nneur)
    hidden3 = gru_forward_sequence(hidden_concat, h0_gru3, weights.gru3)

    # Output dense (sigmoid activation)
    output = dense(hidden3, weights.output_dense, activation=sigmoid)
    return output


def reconstruct_lw_fluxes(
    nn_output: jnp.ndarray,
    surface_temperature: jnp.ndarray,
    surface_emissivity: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Reconstruct physical LW fluxes from normalized NN output.

    Args:
        nn_output: NN predictions (nlev+1, 2) — normalized (down, up) at interfaces.
        surface_temperature: Surface temperature (scalar, K).
        surface_emissivity: Surface emissivity (scalar).

    Returns:
        lw_flux_down: Downward LW flux at interfaces (nlev+1,) [W/m^2].
        lw_flux_up: Upward LW flux at interfaces (nlev+1,) [W/m^2].

    """
    # Scale factor: surface blackbody emission
    surface_emission = surface_emissivity * c.sbc * surface_temperature ** 4

    rld = nn_output[:, 0] * surface_emission
    rlu = nn_output[:, 1] * surface_emission

    return rld, rlu


# ---------------------------------------------------------------------------
# Heating rates from fluxes
# ---------------------------------------------------------------------------

def flux_to_heating_rate(
    flux_down: jnp.ndarray,
    flux_up: jnp.ndarray,
    pressure_interfaces: jnp.ndarray,
) -> jnp.ndarray:
    """Compute heating rate from flux profiles via flux divergence.

    dT/dt = -(g / c_p) * dF_net / dp

    Args:
        flux_down: Downward flux at interfaces (nlev+1,) [W/m^2].
        flux_up: Upward flux at interfaces (nlev+1,) [W/m^2].
        pressure_interfaces: Pressure at interfaces (nlev+1,) [Pa].

    Returns:
        Heating rate at full levels (nlev,) [K/s].

    """
    net_flux = flux_down - flux_up  # positive downward
    d_net_flux = jnp.diff(net_flux)  # (nlev,)
    dp = jnp.diff(pressure_interfaces)  # (nlev,)

    # Energy convergence into layer i is net[i] - net[i+1] = -diff(net), so
    # the minus is required: without it shortwave absorption reads as cooling
    # and longwave emission as warming. Column-integrated heating must equal
    # the net flux convergence across the column, which is what the energy
    # closure test asserts.
    return -(c.grav / c.cpd) * d_net_flux / dp


# ---------------------------------------------------------------------------
# Weight loading from NetCDF
# ---------------------------------------------------------------------------

# Sub-weight layout of :class:`LWEmulatorWeights`, written out explicitly
# so the on-disk variable names are fixed by this table. Reflecting over
# the pytree instead would let a struct field rename silently change the
# file format and break every previously trained checkpoint.
_GRU_FIELDS = ("kernel", "recurrent_kernel", "bias")
_DENSE_FIELDS = ("kernel", "bias")
_EMULATOR_LAYERS = (
    ("gru_fwd", GRUWeights, _GRU_FIELDS),
    ("surface_dense", DenseWeights, _DENSE_FIELDS),
    ("gru_bwd", GRUWeights, _GRU_FIELDS),
    ("gru3", GRUWeights, _GRU_FIELDS),
    ("output_dense", DenseWeights, _DENSE_FIELDS),
)


def _weight_dims(name: str, array) -> tuple[str, ...]:
    """Per-variable dimension names, so no two variables can clash.

    Every array gets private dims rather than shared ones like ``units``:
    the layers have genuinely independent sizes and a shared name would
    make xarray reject a file the moment two of them differed.
    """
    stem = name.replace(".", "_")
    return tuple(f"{stem}_dim{i}" for i in range(array.ndim))


def save_emulator_weights(
    filepath: str,
    weights: EmulatorWeights,
    sw_scaling: InputScaling,
    lw_scaling: InputScaling,
    metadata: Optional[dict] = None,
) -> None:
    """Write trained emulator weights and input scalings to NetCDF.

    This is jax-gcm's *own* checkpoint format — flat, explicitly named
    variables such as ``sw.gru_fwd.kernel`` plus ``sw_x_max`` /
    ``lw_x_max``. It is unrelated to :func:`load_weights_from_netcdf`,
    which reads the upstream rte-rrtmgp-nn dense-layer format
    (``w1``/``b1``/...). Only files written here can be fed to
    :func:`load_emulator_weights` or to ``NNEmulatorRadiation``'s
    ``weights_file``.

    Args:
        filepath: Destination ``.nc`` path.
        weights: Trained weights. Both slots are
            :class:`LWEmulatorWeights` (see :class:`EmulatorWeights`).
        sw_scaling / lw_scaling: Input normalization for each network.
        metadata: Small scalars/strings stored as NetCDF global
            attributes and returned by :func:`load_emulator_weights`.
            ``band_mode`` belongs here — the physics term refuses to load
            a file without it, since the band handling fixes the input
            width and a mismatch is otherwise silent.

    Arrays are stored in their native dtype with no packing, so a
    float32 round trip is bit-identical.

    """
    import numpy as np
    import xarray as xr

    data_vars = {}

    def _put(name: str, array) -> None:
        values = np.asarray(array)
        data_vars[name] = (_weight_dims(name, values), values)

    for side, side_weights in (("sw", weights.sw), ("lw", weights.lw)):
        for layer, _, fields in _EMULATOR_LAYERS:
            layer_weights = getattr(side_weights, layer)
            for field in fields:
                _put(f"{side}.{layer}.{field}", getattr(layer_weights, field))
    _put("sw_x_max", sw_scaling.x_max)
    _put("lw_x_max", lw_scaling.x_max)
    _put("sw_x_offset", jnp.broadcast_to(sw_scaling.x_offset,
                                         jnp.shape(sw_scaling.x_max)))
    _put("lw_x_offset", jnp.broadcast_to(lw_scaling.x_offset,
                                         jnp.shape(lw_scaling.x_max)))

    ds = xr.Dataset(data_vars, attrs=dict(metadata or {}))
    ds.to_netcdf(filepath)
    ds.close()


def load_emulator_weights(
    filepath: str,
) -> tuple[EmulatorWeights, InputScaling, InputScaling, dict]:
    """Read back a checkpoint written by :func:`save_emulator_weights`.

    Reads jax-gcm's own emulator format, *not* the upstream
    rte-rrtmgp-nn one handled by :func:`load_weights_from_netcdf`.

    Args:
        filepath: Path to the ``.nc`` file.

    Returns:
        ``(weights, sw_scaling, lw_scaling, metadata)``. ``metadata`` is
        the file's global attributes, empty if it carries none.

    """
    import xarray as xr

    with xr.open_dataset(filepath) as ds:
        def _get(name: str):
            if name not in ds.variables:
                raise KeyError(
                    f"{filepath!r} has no variable {name!r}; it is not an "
                    "emulator checkpoint written by save_emulator_weights."
                )
            return jnp.asarray(ds[name].values)

        def _side(side: str) -> LWEmulatorWeights:
            return LWEmulatorWeights(**{
                layer: cls(**{f: _get(f"{side}.{layer}.{f}") for f in fields})
                for layer, cls, fields in _EMULATOR_LAYERS
            })

        def _offset(side: str):
            # Checkpoints predating the affine offset carry only x_max; 0
            # reproduces exactly the divide-by-max scaling they were fitted
            # with, so they keep loading correctly.
            name = f"{side}_x_offset"
            return jnp.asarray(ds[name].values) if name in ds.variables else 0.0

        weights = EmulatorWeights(sw=_side("sw"), lw=_side("lw"))
        sw_scaling = InputScaling(x_max=_get("sw_x_max"),
                                  x_offset=_offset("sw"))
        lw_scaling = InputScaling(x_max=_get("lw_x_max"),
                                  x_offset=_offset("lw"))
        metadata = dict(ds.attrs)

    return weights, sw_scaling, lw_scaling, metadata


def load_weights_from_netcdf(filepath: str) -> tuple:
    """Load NN weights from a NetCDF file in the rte-rrtmgp-nn format.

    User-facing utility (no internal callers): use it to load pretrained
    rte-rrtmgp-nn weights when configuring :class:`NNEmulatorRadiation`.

    This reads the *upstream* per-layer ``w1``/``b1``/... dense format
    from peterukk/rte-rrtmgp-nn. It is NOT the format jax-gcm's own
    trainer writes — for that use :func:`load_emulator_weights`.

    Args:
        filepath: Path to the .nc file.

    Returns:
        Tuple of (list of DenseWeights, InputScaling, activation_names).

    """
    import xarray as xr

    ds = xr.open_dataset(filepath)

    layer_weights = []
    i = 1
    while f"w{i}" in ds:
        kernel = jnp.array(ds[f"w{i}"].values)
        bias = jnp.array(ds[f"b{i}"].values)
        layer_weights.append(DenseWeights(kernel=kernel, bias=bias))
        i += 1

    x_max = jnp.array(ds["xmax"].values) if "xmax" in ds else jnp.ones(1)
    scaling = InputScaling(x_max=x_max)

    activation_names = []
    if "activations" in ds:
        activation_names = [
            str(a) for a in ds["activations"].values
        ]

    ds.close()
    return layer_weights, scaling, activation_names


# ---------------------------------------------------------------------------
# Random weight initialization (for testing / training from scratch)
# ---------------------------------------------------------------------------

def init_gru_weights(
    input_dim: int,
    units: int,
    key: jax.Array,
) -> GRUWeights:
    """Initialize GRU weights with Glorot uniform."""
    k1, k2, k3 = jax.random.split(key, 3)
    scale_k = jnp.sqrt(2.0 / (input_dim + units))
    scale_r = jnp.sqrt(2.0 / (units + units))
    return GRUWeights(
        kernel=jax.random.normal(k1, (input_dim, 3 * units)) * scale_k,
        recurrent_kernel=jax.random.normal(k2, (units, 3 * units)) * scale_r,
        bias=jnp.zeros((2, 3 * units)),
    )


def init_dense_weights(
    input_dim: int,
    output_dim: int,
    key: jax.Array,
) -> DenseWeights:
    """Initialize Dense weights with Glorot uniform."""
    scale = jnp.sqrt(2.0 / (input_dim + output_dim))
    return DenseWeights(
        kernel=jax.random.normal(key, (input_dim, output_dim)) * scale,
        bias=jnp.zeros(output_dim),
    )


def init_sw_emulator_weights(
    n_features: int = 7,
    units: int = 16,
    n_outputs: int = 2,
    key: Optional[jax.Array] = None,
) -> SWEmulatorWeights:
    """Initialize random SW emulator weights.

    Args:
        n_features: Number of input features per layer.
        units: GRU hidden size.
        n_outputs: Number of outputs (default 2: rsd_norm, rsu_norm).
        key: PRNG key (default: key(0)).

    """
    if key is None:
        key = jax.random.key(0)
    keys = jax.random.split(key, 6)
    return SWEmulatorWeights(
        aux_dense_fwd=init_dense_weights(1, units, keys[0]),
        aux_dense_bwd=init_dense_weights(1, units, keys[1]),
        gru_fwd=init_gru_weights(n_features, units, keys[2]),
        gru_bwd=init_gru_weights(n_features, units, keys[3]),
        gru2=init_gru_weights(2 * units, units, keys[4]),
        output_dense=init_dense_weights(units, n_outputs, keys[5]),
    )


def init_lw_emulator_weights(
    n_features: int = 7,
    units: int = 16,
    n_outputs: int = 2,
    key: Optional[jax.Array] = None,
) -> LWEmulatorWeights:
    """Initialize random LW emulator weights.

    Args:
        n_features: Number of input features per layer.
        units: GRU hidden size.
        n_outputs: Number of outputs (default 2: rld_norm, rlu_norm).
        key: PRNG key (default: key(1)).

    """
    if key is None:
        key = jax.random.key(1)
    keys = jax.random.split(key, 5)
    return LWEmulatorWeights(
        gru_fwd=init_gru_weights(n_features, units, keys[0]),
        surface_dense=init_dense_weights(units + 1, units, keys[1]),
        gru_bwd=init_gru_weights(units, units, keys[2]),
        gru3=init_gru_weights(2 * units, units, keys[3]),
        output_dense=init_dense_weights(units, n_outputs, keys[4]),
    )


def init_emulator_weights(
    sw_features: int = 7,
    lw_features: int = 7,
    units: int = 16,
    n_outputs: int = 4,
    key: Optional[jax.Array] = None,
) -> EmulatorWeights:
    """Initialize random weights for both SW and LW emulators.

    The starting point for training from scratch. Both slots get the
    surface-aux architecture (see :class:`EmulatorWeights`). Four outputs
    by default: all-sky and clear-sky, up and down.

    Args:
        sw_features / lw_features: Input feature counts, from
            :func:`n_input_features` for the chosen ``band_mode``.
        units: GRU hidden size.
        n_outputs: Channels per interface.
        key: PRNG key (default: key(42)).

    """
    if key is None:
        key = jax.random.key(42)
    k1, k2 = jax.random.split(key)
    return EmulatorWeights(
        sw=init_lw_emulator_weights(
            n_features=sw_features, units=units,
            n_outputs=n_outputs, key=k1,
        ),
        lw=init_lw_emulator_weights(
            n_features=lw_features, units=units,
            n_outputs=n_outputs, key=k2,
        ),
    )
