"""What other terms may read from the ``"convection"`` diagnostics record.

A convection scheme publishes one struct under the ``"convection"`` key and
every downstream consumer reads fields off it by name. The struct is the
scheme's own (``TiedtkeConvection`` publishes
:class:`~jcm.physics.convection.tiedtke_nordeng.types.ConvectionData`; a
scheme from another package publishes its own), so the record is defined by
the field names, units and frames its consumers rely on, not by a class. The
contract is written down in ``docs/source/design/convection_record.md``.

The record is a dataclass registered as a pytree (``tree_math.struct`` or
``flax.struct.dataclass``): it is carried between steps for the consumers
that read the previous step's, and ``Echam1MMicrophysics`` amends its
``ktype`` with :func:`dataclasses.replace`.

Two kinds of field:

* :data:`REQUIRED_FIELDS` -- the surface convective precipitation and its snow
  part. Every scheme that provides ``"convection"`` publishes them, because
  the surface water budget is closed from them.
* Everything else is optional: a scheme publishes the fields it has a real
  value for. A field set to ``None`` counts as not published, as jcm's own
  optional struct fields use it. A consumer that needs an optional field
  states what it does without it, through one of the two helpers below.

Which helper is decided by what the consumer's no-convection path does to a
column that is convecting:

* :func:`require_fields` when it would break the model's budgets or drop a
  process -- convective wet scavenging or tracer transport silently off, or
  detrained liquid entering with no droplet number. It raises at trace time,
  naming the fields and the scheme.
* :func:`has_fields` when it only changes a closure choice, the way ECHAM's
  own first step does (``rtype = 0`` before any convection is diagnosed),
  leaving every budget consistent. It returns ``False`` and logs one warning,
  so the degradation is visible but the run proceeds. The degradation is
  still a deviation in convecting columns, not a neutral default; the
  contract page records what each one changes.

Both are Python-level checks on the struct's attributes, so they cost nothing
under ``jit`` and fire when the step is first traced.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

logger = logging.getLogger(__name__)

#: Fields every scheme that provides ``"convection"`` publishes, each
#: ``(*horiz,)`` in kg m-2 s-1: the surface convective precipitation flux and
#: its snow part.
REQUIRED_FIELDS: tuple[str, ...] = ("precip_conv", "precip_conv_snow")

#: Design page that states the contract; quoted in every message.
CONTRACT_DOC = "docs/source/design/convection_record.md"

# (consumer, scheme struct, missing fields) already warned about, so a
# degraded read logs once per process rather than at every retrace.
_warned: set[tuple[str, str, tuple[str, ...]]] = set()


def missing_fields(convection, fields: Iterable[str]) -> tuple[str, ...]:
    """Return the names in ``fields`` the record ``convection`` does not carry.

    A field that is present but ``None`` is missing: jcm's structs use
    ``None`` for "not provided" (``ConvectionTendencies.precip_conv_snow``),
    and a consumer reading it would fail exactly as if it were absent.
    """
    return tuple(name for name in fields
                 if getattr(convection, name, None) is None)


def require_fields(convection, fields: Iterable[str], *, consumer: str) -> None:
    """Raise unless the published record carries every name in ``fields``.

    Args:
        convection: The ``"convection"`` record. Must not be ``None`` -- a
            composition without a convection term is the consumer's own
            documented no-convection path, decided before this call.
        fields: Field names the consumer reads.
        consumer: Who reads them and for what, for the error message.

    Raises:
        ValueError: naming the missing fields and the struct that lacks them.

    """
    missing = missing_fields(convection, fields)
    if missing:
        raise ValueError(
            f"{consumer} reads convection.{', convection.'.join(missing)}, "
            f"which the convection scheme in this composition does not "
            f"publish (its record is {type(convection).__name__}). Without "
            f"them this consumer would treat convecting columns as "
            f"non-convecting, so it refuses rather than degrade. Either "
            f"publish those fields from the convection scheme or leave this "
            f"consumer out of the composition. See {CONTRACT_DOC}.")


def has_fields(convection, fields: Iterable[str], *, consumer: str,
               fallback: str) -> bool:
    """Whether the record carries every name in ``fields``; warn once if not.

    Args:
        convection: The ``"convection"`` record, or ``None`` when no term
            provides it (a cross-step read on the first step, or a
            composition without convection), which returns ``False``
            silently: that is the consumer's documented no-convection path.
        fields: Field names the consumer would read.
        consumer: Who reads them and for what, for the warning.
        fallback: What the consumer does instead, for the warning.

    Returns:
        ``True`` when every field is present.

    """
    if convection is None:
        return False
    missing = missing_fields(convection, fields)
    if not missing:
        return True
    key = (consumer, type(convection).__name__, missing)
    if key not in _warned:
        _warned.add(key)
        logger.warning(
            "%s reads convection.%s, which the convection scheme in this "
            "composition does not publish (its record is %s); %s. See %s.",
            consumer, ", convection.".join(missing),
            type(convection).__name__, fallback, CONTRACT_DOC)
    return False
