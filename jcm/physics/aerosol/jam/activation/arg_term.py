"""``ArgActivation`` — ARG aerosol activation as a composable PhysicsTerm.

Reads the per-mode dry radius / κ / number from the ``_jam_state`` diagnostic
(written by the microphysics core) and writes ``activated_cdnc`` (m^-3) and
``activated_fraction`` for the downstream cloud microphysics. ``activated_cdnc``
is the same diagnostics key the 2M scheme's SPA floor produces, so ARG and SPA
are interchangeable activation sources (one factory arg) — see #342.

Also publishes ``activation_potential`` as a plain alias of
``activated_cdnc`` (jax-gcm#1160): ARG's output is already a per-cell
activation POTENTIAL (the number parcel-theory activation would give at
this level's updraft/aerosol state) with no cloud-fraction weighting
anywhere in `arg_activation` — unlike the MACv2-SP SPA floor, which bakes
``cloud_fraction`` in by design (see `jcm.physics.aerosol.spa`'s module
docstring). The alias exists so `Lohmann2MMicrophysics`'s two section-1
droplet-number sources (cloud-base activation, convective-detrainment
number) can read one name, ``activation_potential``, regardless of which
aerosol route is composed.

Updraft velocity: the characteristic activation updraft is read from
``updraft_velocity`` if some upstream term provides it; otherwise it is
derived from the previous step's TTE-TKE (w = √(2·TKE/3)), falling back to a
constant. It is therefore *not* a hard ``requires`` (no term provides it yet).
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import ClassVar

import jax.numpy as jnp
import tree_math
from flax import nnx

from jcm.physics.aerosol.jam.activation.arg import arg_activation
from jcm.physics.aerosol.jam.microphysics.mam4_data import MAM4_SPEC
from jcm.physics.aerosol.jam.population import ModalAerosolSpec
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics_interface import PhysicsTendency


@tree_math.struct
class JamActivationData:
    """Per-mode ARG activated fractions (the ``_jam_activation`` key).

    Written each step for the cloud-borne exchange term (#602): the fraction
    of each mode's interstitial number and mass that would reside in cloud
    droplets at the diagnosed maximum supersaturation. Mode axis first,
    ``(n_aer, nlev, ncols)``, matching ``_jam_state``; zero for modes that
    cannot activate.
    """

    number_frac: jnp.ndarray   # activated number fraction [-]
    mass_frac: jnp.ndarray     # activated mass fraction [-]
    # The ``aero_scale`` factor the term applied to ``activated_cdnc``. The
    # fractions above are ratios of a mode's own number and stay unscaled, so
    # a consumer that rebuilds an activated NUMBER from them (the freezing
    # classes, which divide it by ``activated_cdnc``) multiplies by this to
    # stay on the same footing as that CDNC. 1 when no scale is applied.
    number_scale: jnp.ndarray | float = 1.0


#: Step-local diagnostics key under which an activation term hands the
#: updraft it used this step (the mean over the bins it integrates) to the
#: AeroCom ``wb_activ`` diagnostic. Listed in
#: ``ComposablePhysics._STEP_LOCAL_KEYS``: rebuilt every step, never carried,
#: checkpointed or output.
UPDRAFT_MEAN_KEY = "_activation_updraft_mean"


@tree_math.struct
class ArgParameters:
    """Tunable knobs for ARG activation (differentiable)."""

    updraft_default: jnp.ndarray   # fallback characteristic updraft [m/s]
    tke_factor: jnp.ndarray        # w = sqrt(tke_factor * TKE)
    w_min: jnp.ndarray             # minimum updraft [m/s]
    # Multiplies the characteristic updraft
    # (whichever of the three sources supplies it) before the ``w_min`` floor,
    # so for the TKE-derived updraft it is the same as scaling ``tke_factor``
    # by its square. 1 leaves the updraft unchanged.
    w_scale: jnp.ndarray = dataclasses.field(
        default_factory=lambda: jnp.asarray(1.0))
    # Multiplies the activated droplet number
    # this term publishes (``activated_cdnc``, ``activation_potential`` and
    # ``activated_fraction``), once, where it is formed. The per-mode
    # activated fractions in ``_jam_activation`` are not scaled; the factor is
    # carried there as ``number_scale`` for consumers that form per-class
    # activated numbers.
    aero_scale: jnp.ndarray = dataclasses.field(
        default_factory=lambda: jnp.asarray(1.0))

    @classmethod
    def default(cls) -> "ArgParameters":
        return cls(
            updraft_default=jnp.asarray(0.3),
            tke_factor=jnp.asarray(2.0 / 3.0),
            w_min=jnp.asarray(0.1),
            w_scale=jnp.asarray(1.0),
            aero_scale=jnp.asarray(1.0),
        )


class ArgActivation(PhysicsTerm):
    """Abdul-Razzak & Ghan modal activation term."""

    name: ClassVar[str] = "arg_activation"
    category: ClassVar[str] = "aerosol_activation"
    requires: ClassVar[tuple[str, ...]] = (
        "_jam_state", "pressure_full", "air_density",
    )
    provides: ClassVar[tuple[str, ...]] = (
        "activated_cdnc", "activation_potential", "activated_fraction",
        "_jam_activation", UPDRAFT_MEAN_KEY,
    )
    # Both read in ``_updraft`` (module docstring): ``updraft_velocity`` is
    # a deliberately-empty hook (no in-tree term provides it yet);
    # ``vertical_diffusion`` is a cross-step read of last step's TTE-TKE
    # (this term runs in the pre-cloud aerosol block, upstream of
    # ``TteTkeVerticalDiffusion`` in the default ``echam_physics`` order).
    optional_requires: ClassVar[tuple[str, ...]] = (
        "updraft_velocity", "vertical_diffusion",
    )

    def __init__(
        self,
        params: ArgParameters | None = None,
        *,
        spec: ModalAerosolSpec | None = None,
        variant: str = "arg2000",
    ):
        """Hold params, the population, and the ARG variant string."""
        self.params = nnx.Param(params or ArgParameters.default())
        self._spec = spec or MAM4_SPEC
        if variant not in ("arg2000", "ghosh2025"):
            raise ValueError(f"Unknown ARG variant {variant!r}.")
        self._variant = variant
        # Static per-mode metadata (compose-time constants).
        self._sigma_g = tuple(m.geom_std_dev for m in self._spec.modes)
        self._can_activate = tuple(
            float(m.can_activate) for m in self._spec.modes
        )
        self._sigma_acc = self._spec.mode(self._spec.accumulation_mode).geom_std_dev

    def _updraft(self, diagnostics, shape, params):
        """Characteristic activation updraft [m/s]."""
        if "updraft_velocity" in diagnostics:
            w = diagnostics["updraft_velocity"]
        elif "vertical_diffusion" in diagnostics:
            tke = diagnostics["vertical_diffusion"].tke
            # Double-where on the root's argument, as
            # ``closure.py::_sqrt_nonnegative`` guards the same root in the
            # TKE closure. Zero TKE is a laminar layer's value, and there
            # ``sqrt(maximum(x, 0))`` is not protected: ``maximum`` ties at 0
            # and hands half of ``sqrt'(0) = inf`` back, which makes the
            # derivative with respect to TKE and to ``tke_factor`` NaN. The
            # value is the same (0 either way, and ``w_min`` floors it
            # below), and the derivative reported at 0 is 0, which is the
            # reference derivative there: ``w_min`` is the active floor.
            w_sq = params.tke_factor * tke
            turbulent = w_sq > 0.0
            w = jnp.where(
                turbulent, jnp.sqrt(jnp.where(turbulent, w_sq, 1.0)), 0.0)
        else:
            w = jnp.full(shape, params.updraft_default)
        w = jnp.asarray(w)
        return jnp.maximum(w * params.w_scale.astype(w.dtype), params.w_min)

    def updraft_mean(self, diagnostics, tke, omega, air_density):
        """Return the characteristic activation updraft [m/s] (single updraft).

        ARG here uses one updraft, so its mean is that value, from
        :meth:`_updraft` (``updraft_velocity`` if published, else the given
        ``tke``). ``omega`` and ``air_density`` are unused. Used by the
        AeroCom ``wb_activ`` diagnostic through :data:`UPDRAFT_MEAN_KEY`
        (``__call__`` publishes the updraft it used directly).
        """
        params = self.params.get_value()
        if "updraft_velocity" not in diagnostics:
            diagnostics = {"vertical_diffusion": SimpleNamespace(tke=tke)}
        return self._updraft(diagnostics, tke.shape, params)

    def __call__(self, state, diagnostics, forcing, terrain):
        params = self.params.get_value()
        aer = diagnostics["_jam_state"]
        air_density = diagnostics["air_density"]  # (nlev, ncols)

        n_modes = aer.r_dry.shape[0]
        sigma_g = jnp.asarray(self._sigma_g).reshape(n_modes, 1, 1)
        can_activate = jnp.asarray(self._can_activate).reshape(n_modes, 1, 1)

        # number is in kg^-1; convert to m^-3.
        number_vol = aer.number * air_density[jnp.newaxis, :, :]

        updraft = self._updraft(diagnostics, state.temperature.shape, params)

        activated_cdnc, activated_fraction, _, number_frac, mass_frac = (
            arg_activation(
            r_dry=aer.r_dry,
            kappa=aer.kappa,
            number_vol=number_vol,
            sigma_g=sigma_g,
            can_activate=can_activate,
            updraft=updraft,
            temperature=state.temperature,
            pressure=diagnostics["pressure_full"],
            sigma_acc=self._sigma_acc,
            variant=self._variant,
        ))

        # ``aero_scale``: applied once here; the alias and the fraction below
        # carry the same factor.
        scale = params.aero_scale.astype(activated_cdnc.dtype)
        activated_cdnc = activated_cdnc * scale
        activated_fraction = activated_fraction * scale

        tendency = PhysicsTendency.zeros(state.temperature.shape)
        return tendency, {
            **diagnostics,
            "activated_cdnc": activated_cdnc,
            # Alias, not a second computation (jax-gcm#1160): ARG's own
            # output never has cloud_fraction baked in, so it already IS
            # the activation potential — see the module docstring.
            "activation_potential": activated_cdnc,
            "activated_fraction": activated_fraction,
            "_jam_activation": JamActivationData(
                number_frac=number_frac, mass_frac=mass_frac,
                number_scale=scale,
            ),
            # The updraft this call just used (a copy for the AeroCom
            # diagnostic, which runs after the TKE has been updated).
            UPDRAFT_MEAN_KEY: jnp.broadcast_to(
                updraft, state.temperature.shape),
        }
