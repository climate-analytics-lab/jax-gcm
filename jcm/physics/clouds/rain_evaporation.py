"""Evaporation of falling rain into unsaturated air (SPEEDY units).

SPEEDY's convection and large-scale condensation both deliver all their
condensate to the surface. In nature rain falling through air below its
cloud evaporates into it, which cools and moistens that air. This module is
the one evaporation law both schemes share (each with its own coefficient);
it acts on one layer at a time so each caller can walk the column downward,
carrying the rain flux that is left.

The law is the one of Tiedtke (1989) as coded in ECHAM
(``mo_cufluxdts.f90::cuflx``, coefficient ``iniphy.f90``'s ``cevapcu``): over a
layer of pressure thickness ``dp`` the square root of the rain flux ``R`` falls
by an amount proportional to the layer's saturation deficit,

    sqrt(R_out) = max(sqrt(R_in) - k sigma**0.25 dp (q_sat - q), 0),

with ``R`` in kg m-2 s-1, ``dp`` in Pa and the deficit in kg/kg. ECHAM writes
the same law for the rain per unit rain-covered area (a fixed cover 0.05, so
``sqrt(R/cover)``); the cover and ECHAM's coefficient only ever enter as their
product, so the coefficient here is that product ``k``. ECHAM's own value is
``k = 1.93e-6 * 261 * sqrt(1e3/(38.3*0.293)) * 0.5/g * sqrt(0.05)`` =
5.4e-5 (at sigma 1).

ECHAM also bounds the evaporation (``zrmin``) by a fraction of the deficit
to 0.8 of saturation. Here the bound is a relative-humidity cap instead: the
layer may not be taken above ``rh_max`` of saturation in a relaxation time
``tau``, so that, for a model step not longer than ``tau``, a layer left below
the cap by the step is never taken above it.

The rain flux and the evaporation are in g m-2 s-1, the unit of SPEEDY's
``precnv``/``precls``, so the water and (with ``alhc`` per gram) the latent
heat balance exactly against the surface precipitation they reduce.
"""
import jax.numpy as jnp

import jcm.constants as c

# Floor on the rain flux [kg m-2 s-1] inside the square root. Below it the
# flux is negligible (1e-12 kg m-2 s-1 is 1e-7 mm/day) and the floor keeps
# the root and its derivative finite where there is no rain.
_RAIN_FLOOR = 1.0e-12


def layer_rain_evaporation(rain, q, qsat, dp, sigma, coef, rh_max, tau_hours, gate):
    """Rain evaporated in one layer [g m-2 s-1], never more than the rain falling in.

    Args:
        rain: Rain flux entering the layer [g m-2 s-1], ``(*horiz)``.
        q, qsat: Layer specific humidity and its saturation value [g/kg].
        dp: Layer pressure thickness [Pa].
        sigma: Layer-centre sigma (the ``sigma**0.25`` of ECHAM's coefficient).
        coef: Evaporation coefficient ``k`` [sqrt(m2 s/kg)/Pa]; 0 switches the
            evaporation off, exactly (the root's fraction is then 1).
        rh_max: Relative-humidity cap (fraction of ``qsat``).
        tau_hours: Time [h] over which the layer may be moved to the cap.
        gate: Multiplier (0 or 1), ``(*horiz)`` or scalar, of the layers where
            the rain may evaporate.

    Returns:
        Evaporation, ``(*horiz)``, between 0 and ``rain``.

    """
    root = jnp.sqrt(jnp.maximum(rain * 1.0e-3, _RAIN_FLOOR))
    decrement = coef * sigma ** 0.25 * dp * jnp.maximum(qsat - q, 0.0) * 1.0e-3
    # (root - decrement)/root is exactly 1 at coef = 0, so the evaporation is
    # exactly 0 there while keeping its derivative with respect to coef.
    kept = jnp.maximum(root - decrement, 0.0) / root
    by_law = rain * (1.0 - kept * kept)
    # layer mass dp/g [kg m-2] times the humidity gap to the cap [g/kg] per tau
    by_cap = (jnp.maximum(rh_max * qsat - q, 0.0) * (dp / c.grav)
              / (tau_hours * 3600.0))
    return gate * jnp.minimum(by_law, by_cap)


def is_switched_off(*parameters):
    """True when every parameter is a concrete zero, so the schemes' extra terms are all exactly 0.

    The evaporation and downdraft terms are exactly 0 at a zero coefficient, but
    adding them changes how XLA fuses the surrounding old terms (and hence which
    products it contracts to fused multiply-adds), which moves the old terms by a
    rounding error. When the parameters are concrete values (a model run: they
    are constants of the compiled step) and all zero, the caller therefore leaves
    the new block out of the program altogether, so the off state is the
    pre-existing scheme bit for bit and costs nothing. Under a transformation
    that traces the parameters (``jax.grad`` with respect to them, a calibration
    that passes them as arguments) they are not concrete, the block is always
    built and its terms and gradients are those of the full formulation.
    """
    try:
        return all(float(p) == 0.0 for p in parameters)
    except Exception:  # a tracer: no concrete value to compare
        return False
