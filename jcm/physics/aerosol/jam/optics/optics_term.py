"""``JamOpticsTerm`` — online aerosol optics from the modal population.

Computes per-radiation-band aerosol optical depth, single-scattering albedo
and asymmetry parameter from the JAM population and writes them into the
``aerosol`` diagnostic, giving online aerosol a **direct radiative effect**
(#495). For each mode and band: form the volume-mixed complex refractive index
(dry species + aerosol water), the size parameter ``x = 2π r_wet/λ``, look up
the Mie efficiencies, and accumulate the extinction across modes;
single-scattering albedo and asymmetry are extinction-/scattering-weighted.

The expensive Mie evaluation is paid once at construction (``mie_lut``); the
per-step path is a differentiable table interpolation. The per-band SW/LW
optics are written into the shared ``aerosol`` struct (seeded all-zero each
step by ``AerosolCarrySeeder``) and consumed directly by RRTMGP. For the grey
two-stream scheme, which reads a single broadband 550 nm profile rather than
per-band optics, this term also writes ``aod_profile``/``ssa_profile``/
``asy_profile`` (the SW band nearest 550 nm) and a band-ratio ``angstrom`` so
grey+JAM keeps a direct effect (#640).

The one genuinely optical step — the mode-integrated extinction, scattering
and forward-scattering of one lognormal mode at one wavelength — is delegated
to :meth:`JamOpticsTerm._mode_optics`, so an alternative Mie pathway is a
subclass overriding that hook rather than a second copy of everything around
it. See ``docs/source/design/jam_optics_mode_seam.md``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from jcm.physics.aerosol.jam.cloud_borne_store import CARRY_KEY
from jcm.physics.aerosol.jam.microphysics.mam4_data import MAM4_SPEC
from jcm.physics.aerosol.jam.optics.mie_lut import default_mie_lut, interp_mie
from jcm.physics.aerosol.jam.optics.refractive_index import refractive_index_at
from jcm.physics.aerosol.jam.population import ModalAerosolSpec
from jcm.physics.aerosol.jam.removal_split import split_view
from jcm.physics.aerosol.jam.tracer_layout import mass_name
from jcm.physics.physics_term import PhysicsTendency, PhysicsTerm
from jcm.utils import has_tracer

_TINY = 1.0e-30

#: Degeneracy floor [m] on the dry radius in the hygroscopic growth ratio
#: ``(r_wet/r_dry)³``. Defensive only — neither in-repo core can reach it
#: (``PlaceholderMicrophysics`` falls back to ``mode.dgnum`` on an empty
#: mode, MAM4-JAX takes ``0.5·dgncur_a``), so it guards against an external
#: or future core reporting ``r_dry = 0``. A picometre is far below any
#: aerosol particle, and it keeps the ratio's CUBE representable in float32
#: rather than ``inf``, which matters because both arms of the ``jnp.where``
#: below are evaluated.
_MIN_DRY_RADIUS = 1.0e-12

# AeroCom diagnostic wavelengths [nm]. 550 is the reference observable;
# 440/670/865 give the Angstrom exponent and the 440 nm single-scattering
# albedo AERONET reports; 355 is the lidar (ATLID/EarthCARE) wavelength.
# ``refractive_index_at`` interpolates in log10(lambda), so these need not
# coincide with any radiation band.
_DIAG_WAVELENGTHS_NM: tuple[float, ...] = (355.0, 440.0, 550.0, 670.0, 865.0)
_I355, _I440, _I550, _I670, _I865 = 0, 1, 2, 3, 4

# Gauss–Hermite nodes (8) for the lognormal quadrature in ``_band_optics``.
_GH_NODES, _GH_WEIGHTS = (
    tuple(float(v) for v in arr) for arr in np.polynomial.hermite.hermgauss(8)
)


#: Reference wavelength for the column AOD diagnostic — 550 nm is the
#: standard visible wavelength for satellite (MODIS/MISR) and AERONET AOD,
#: so it is the natural observable to validate the scheme against.
_AOD_REF_NM = 550.0

#: No aerosol radiative effect above this pressure [Pa] — see the gate in
#: ``_compute_fields``: absorbed flux over the ~1 Pa lid layers gives
#: effectively unbounded heating once real absorbers mix up there, and the
#: aerosol mass above ~2 hPa is radiatively negligible.
_AER_RAD_PMIN = 200.0

#: Cap on the per-layer, per-band aerosol optical depth. A single model
#: layer with tau > 1 is already an extreme plume (whole-column dust-storm
#: AODs are ~5); the winter year-run blow-up (day 212, a Philippine monsoon
#: column at 496 K) showed the aerosol->SW-heating->convection feedback has
#: no other brake once transport ringing plus accumulation push a layer's
#: extinction into pathological territory. The aerosol-optics analogue of
#: ``_MAX_IN_CLOUD_CONDENSATE`` in the RRTMGP wrapper: genuine plumes are
#: untouched, only the runaway tail is clipped.
_MAX_LAYER_TAU = 1.0


class ModeOpticsInputs(NamedTuple):
    """Everything a bulk-optics backend needs for one mode in one band.

    Passed to :meth:`JamOpticsTerm._mode_optics`, which is the single
    extension point for an alternative Mie pathway (see
    ``docs/source/design/jam_optics_mode_seam.md``). The record is assembled
    once per (mode, band) by ``_band_optics``, which keeps ownership of the
    modal geometry, the mass gate, the per-species apportionment and the
    column diagnostics, so a backend only has to answer the optical question.

    Both mass-derived volume and prognostic number are supplied. The default
    quadrature normalizes its integrated cross-section to ``vol_total`` times
    ``col_factor``, as CAM does. The number route agrees only when the radius,
    number and mass share the same lognormal third moment. Radius clipping
    and the microphysics update can break that identity; using number alone
    would then change the amount of material represented in radiation.

    Attributes:
        mode: the :class:`~jcm.physics.aerosol.jam.population.AerosolMode`
            being evaluated -- static Python config, so a backend may branch
            on ``mode.species`` or ``mode.geom_std_dev`` at trace time.
        mode_index: the mode's index in ``spec.modes`` (static).
        wavelength_m: band centre wavelength [m], scalar.
        r_wet: number-median WET radius [m], shape ``(nlev, ncols)``.
        r_dry: number-median DRY radius [m], as the microphysics core
            reported it. Carried even though ``vol_dry``/``vol_total`` imply
            the growth factor, because recovering it as
            ``r_wet*(vol_dry/vol_total)**(1/3)`` is singular on an empty mode
            — precisely the derivative the ``_mode_optics`` contract tells a
            backend not to construct. This value is finite there.
        m_n, m_k: volume-mixed refractive index of the whole mode, dry
            species plus aerosol water. ``m_k`` is the positive imaginary
            convention. Both fall back to ``(1.5, 1e-8)`` on an empty mode
            rather than forming ``0/0``.
        ri_band: ``species -> (n, k)`` at this band, including ``"h2o"``.
            Supplied so a backend that does NOT volume-mix -- a core-shell
            treatment, say -- can recompose the index it needs.
        vol_species: ``species -> dry volume`` [m^3 per kg of air].
        vol_water: hygroscopic water volume, same units.
        vol_dry: sum of ``vol_species``.
        vol_total: ``vol_dry + vol_water``.
        num_per_area: column number per area for this mode [m^-2], already
            floored at zero.
        col_factor: ``air_density * dz`` [kg m^-2] -- multiply a volume in
            ``m^3 kg^-1`` by this to get a volume per unit area.
        is_sw: ``True`` for every ``_band_optics`` call this process makes
            EXCEPT the one over ``cache_band_config``'s LW bands (static
            Python bool, identical for every mode/level/column of one call,
            so branching on it is the same "static config" allowance as
            branching on ``mode``). Most backends are wavelength-general and
            never read it; it exists for one that keeps genuinely separate
            SW/LW tables or networks (HAM's own Mie tables,
            ``ham_lut_optics_term.py``, are exactly that) and would
            otherwise have no way to tell this call apart from the SW one --
            ``wavelength_m`` alone does not: RRTM-SW's reddest band already
            reaches ~8 um, inside what LW tables also cover.

    """

    mode: Any
    mode_index: int
    wavelength_m: Any
    r_wet: Any
    r_dry: Any
    m_n: Any
    m_k: Any
    ri_band: dict
    vol_species: dict
    vol_water: Any
    vol_dry: Any
    vol_total: Any
    num_per_area: Any
    col_factor: Any
    is_sw: bool = True
    log_2pi_rwet: Any = None


@dataclasses.dataclass(frozen=True)
class _OpticsCache:
    """Per-band centers and refractive indices (static; nnx treats as a leaf)."""

    sw_nm: np.ndarray
    lw_nm: np.ndarray
    ri_sw: dict          # species -> (n[bands], k[bands])
    ri_lw: dict
    aod_band_idx: int    # SW band index whose centre is closest to 550 nm
    aod_band_nm: float   # that band's actual centre wavelength [nm]
    ang_band_idx: int    # SW band for the 550/865 Angstrom pair (grey #640)
    ang_band_nm: float   # that band's actual centre wavelength [nm]
    ri_diag: dict | None = None   # RI at _DIAG_WAVELENGTHS_NM (#584), or None


class JamOpticsTerm(PhysicsTerm):
    """Online aerosol SW+LW optics written into the ``aerosol`` diagnostic."""

    name: ClassVar[str] = "jam_optics"
    category: ClassVar[str] = "aerosol_optics"
    requires: ClassVar[tuple[str, ...]] = (
        "_jam_state", "aerosol", "air_density", "layer_thickness",
    )
    provides: ClassVar[tuple[str, ...]] = ("aerosol", "_jam_optics")
    # ``"radiation"`` is read only for its ``.step`` cadence counter, to
    # replay the cached optics on the same gate arithmetic
    # ``radiation_should_compute`` uses (see ``configure_radiation_gate``
    # and ``__call__`` below). This term runs in the pre-cloud aerosol
    # block, upstream of the radiation term in the default
    # ``echam_physics`` order, so the counter read here is deliberately
    # last step's pre-increment value — the counter's whole job is to
    # persist across steps. ``"pressure_full"`` (read in ``_compute_fields``
    # to zero the optics above ~2 hPa) is always same-step fresh in any
    # real composition (``MoistAirColumnState`` runs first), read via
    # ``.get()`` defensively for a probe/harness that skips it (jax-gcm#673).
    optional_requires: ClassVar[tuple[str, ...]] = ("radiation", "pressure_full")
    # JAM's column optics diagnostics publish under the explicit ``jam_optics.*``
    # namespace (#640): the ``_jam_optics`` carry dict flattens to
    # ``jam_optics.<field>`` on output. CF/AeroCom metadata for the fields that
    # survive (the per-band arrays are dropped by ``_EXCLUDED_OUTPUT_KEYS``).
    output_attrs: ClassVar[dict[str, dict[str, str]]] = {
        "od550dryaer": {
            "units": "1",
            "long_name": "550 nm optical depth of the same aerosol population without water",
        },
        "jam_optics.aod_550": {
            "units": "1",
            "standard_name": (
                "atmosphere_optical_thickness_due_to_ambient_aerosol_particles"
            ),
            "long_name": (
                "JAM total-column aerosol optical depth at the SW band nearest "
                "550 nm (band-centre approximation; the Mie-based od550aer is "
                "the aerocom_optics diagnostic)"
            ),
        },
        "jam_optics.aod_profile": {
            "units": "1",
            "long_name": "JAM 550 nm aerosol optical depth per layer",
        },
        "jam_optics.ssa_profile": {
            "units": "1",
            "long_name": "JAM 550 nm single-scattering albedo per layer",
        },
        "jam_optics.asy_profile": {
            "units": "1",
            "long_name": "JAM 550 nm asymmetry parameter per layer",
        },
        "jam_optics.angstrom": {
            "units": "1",
            "long_name": "JAM column Angstrom exponent (550/865 nm band ratio)",
        },
    }

    def __init__(self, *, spec: ModalAerosolSpec | None = None,
                 optics_diagnostics: bool = False,
                 species_ni_550: Mapping[str, float] | None = None):
        """Build the Mie lookup table and hold the population.

        ``optics_diagnostics`` enables the AeroCom per-species / per-mode /
        spectral optics diagnostics (jax-gcm#584). It is off by default
        because it adds a second Mie pass over
        ``_DIAG_WAVELENGTHS_NM``; enabled, it rides the same radiation gate
        as the radiative optics, so the incremental cost is
        ``(len(_DIAG_WAVELENGTHS_NM) + 1) / n_sw_band`` of the (already gated)
        aerosol optics rather than a per-step cost.

        ``species_ni_550`` sets the imaginary refractive index of the named
        species at 550 nm (positive, absorbing): ``{"bc": 0.4, "oc": 0.003}``.
        The values are absolute. The species' whole shortwave imaginary index
        (every SW band and the 355-865 nm diagnostic wavelengths) is
        multiplied by ``target / k(550 nm)``, which sets the 550 nm value
        exactly and keeps the spectral shape; the longwave index and the real
        part are not touched. It acts on
        :mod:`refractive_index`'s per-species table, which every backend reads
        before its Mie step (``inputs.m_n`` / ``inputs.m_k`` are the
        volume-mixed index), so it holds for ``HamLutOpticsTerm`` too: HAM's
        lookup tables are indexed by the refractive index and are not
        regenerated for a different species index. That lookup is
        nearest-neighbour on a log grid of the mode's mixed imaginary index
        (201 points from 1e-9 to 1, steps of about 11 %), so with
        ``HamLutOpticsTerm`` the response of a mode's absorption is a
        staircase, and a species that contributes little to the mixed index
        (organic carbon beside black carbon) can leave the selected cell
        unchanged for a small change. ``None`` (default) leaves
        every index as tabulated. A species the population does not carry, or
        a non-positive value, raises.
        """
        self._spec = spec or MAM4_SPEC
        self._species_ni_550 = self._check_species_ni_550(
            self._spec, species_ni_550)
        self._lut = self._build_mie_lut()
        self._cache = None   # set by cache_band_config
        self._radiation_interval_s: float | None = None
        self._optics_diagnostics = bool(optics_diagnostics)
        self._compute_fields_jit = None

    @staticmethod
    def _check_species_ni_550(spec, species_ni_550):
        """Return ``species_ni_550`` as a plain dict after validating it."""
        if not species_ni_550:
            return {}
        carried = {sp for m in spec.modes for sp in m.species}
        out = {}
        for sp, k in dict(species_ni_550).items():
            if sp not in carried:
                raise ValueError(
                    f"species_ni_550 names {sp!r}, which this population does "
                    f"not carry; it carries {sorted(carried)} (M7's organic "
                    "carbon is 'oc', MAM4's primary organic matter 'poa').")
            if not float(k) > 0.0:
                raise ValueError(
                    f"species_ni_550[{sp!r}] must be a positive imaginary "
                    f"refractive index, got {k}.")
            out[sp] = float(k)
        return out

    def optics_diagnostic_keys(self) -> tuple[str, ...]:
        """Diagnostics keys the optics diagnostic publishes (static).

        Derived from the (static) mode/species spec, so the key set cannot
        vary between the initial scan-carry probe and the real steps.
        """
        if not self._optics_diagnostics:
            return ()
        species = sorted({sp for m in self._spec.modes for sp in m.species}) + ["wat"]
        keys = ["od550aer", "od550dryaer", "abs550aer", "od355aer", "od440aer", "od670aer",
                "od865aer", "ssa440aer", "ang4487aer", "ang550865aer",
                "aerindex", "ec355aer"]
        keys += [f"od550_{sp}" for sp in species]
        keys += [f"abs550_{sp}" for sp in species]
        keys += [f"od550_mode_{m.short}" for m in self._spec.modes]
        keys += [f"od550dry_mode_{m.short}" for m in self._spec.modes]
        keys += [f"abs550_mode_{m.short}" for m in self._spec.modes]
        return tuple(keys)

    def configure_radiation_gate(self, interval_s) -> None:
        """Recompute band optics only on radiation-compute steps.

        The per-band optics are consumed exclusively by the radiation term,
        which replays cached heating rates between its ``radiation_interval``
        compute steps (default 2 h = every 8th step at dt = 900 s) — so the
        30-band × 4-mode Mie evaluation on the intermediate steps is
        discarded work (~8× of the second-largest JAM cost). With the gate
        configured, those steps replay the previous compute's per-band
        fields from the ``_jam_optics`` carry slot instead, using the
        *same* ``radiation.step`` counter the radiation gate reads (this
        term runs earlier in the chain, so both see the identical
        pre-increment value and agree within a step). ``interval_s <= 0``
        disables the gate (compute every step — the pre-gating behaviour).
        The column AOD-550 diagnostic then also updates at the radiation
        cadence.
        """
        v = float(interval_s)
        self._radiation_interval_s = v if v > 0 else None

    def adopt_runtime_configuration(self, previous) -> None:
        """Inherit the radiation cadence from a displaced optics term.

        The gate is set by ``echam_physics`` after the package is composed,
        from the radiation term's interval, so a term swapped in afterwards
        has never seen it. Left unset it recomputes all 30 bands every step
        instead of every eighth at the default 2 h / 900 s — roughly 8x the
        optics work, correct but needlessly slow, and with nothing to signal
        it.
        """
        interval = getattr(previous, "_radiation_interval_s", None)
        if interval is not None:
            self.configure_radiation_gate(interval)

    def cache_band_config(self, band_config) -> None:
        """Precompute band centers and per-species refractive indices."""
        sw_nm = np.asarray(band_config.sw_band_centers_nm, np.float64)
        lw_nm = np.asarray(band_config.lw_band_centers_nm, np.float64)
        species = {sp for m in self._spec.modes for sp in m.species} | {"h2o"}
        ri_sw, ri_lw = {}, {}
        for sp in species:
            n_sw, k_sw = refractive_index_at(sp, jnp.asarray(sw_nm))
            n_lw, k_lw = refractive_index_at(sp, jnp.asarray(lw_nm))
            ri_sw[sp] = (np.asarray(n_sw), np.asarray(k_sw))
            ri_lw[sp] = (np.asarray(n_lw), np.asarray(k_lw))
        # ``species_ni_550``: one factor per species from its tabulated 550 nm
        # value, applied to every SW wavelength (see ``__init__``).
        ni_factor = {}
        for sp, target in self._species_ni_550.items():
            _, k550 = refractive_index_at(sp, jnp.asarray(_AOD_REF_NM))
            ni_factor[sp] = target / float(k550)
            n_sw, k_sw = ri_sw[sp]
            ri_sw[sp] = (n_sw, k_sw * ni_factor[sp])
        # SW band whose centre is closest to 550 nm — the band the column AOD
        # diagnostic reports (exact 550 nm with RRTMGP's banding; the single
        # broadband centre for grey radiation).
        if sw_nm.size:
            aod_idx = int(np.argmin(np.abs(sw_nm - _AOD_REF_NM)))
            aod_nm = float(sw_nm[aod_idx])
        else:
            aod_idx, aod_nm = 0, float("nan")
        # Second SW band for the column Angstrom exponent fed to the grey
        # two-stream scheme (#640): the band nearest 865 nm, giving the
        # ECHAM-HAM 550/865 pair. With a single broadband SW band (grey's own
        # default RadiationBandConfig) there is no ratio to form, so fall back
        # to the 550 band index and flag it degenerate for the default below.
        if sw_nm.size >= 2:
            ang_idx = int(np.argmin(np.abs(sw_nm - 865.0)))
            if ang_idx == aod_idx:
                ang_idx = int(np.argmax(np.abs(sw_nm - aod_nm)))
            ang_nm = float(sw_nm[ang_idx])
        else:
            ang_idx, ang_nm = aod_idx, aod_nm
        ri_diag = None
        if self._optics_diagnostics:
            diag_nm = jnp.asarray(_DIAG_WAVELENGTHS_NM)
            ri_diag = {}
            for sp in species:
                n_d, k_d = refractive_index_at(sp, diag_nm)
                ri_diag[sp] = (np.asarray(n_d), np.asarray(k_d))
                if sp in ni_factor:
                    ri_diag[sp] = (ri_diag[sp][0], ri_diag[sp][1] * ni_factor[sp])
        self._cache = _OpticsCache(sw_nm, lw_nm, ri_sw, ri_lw, aod_idx, aod_nm,
                                   ang_idx, ang_nm, ri_diag)

    def _build_mie_lut(self):
        """Lookup table backing the default Gauss-Hermite quadrature.

        A hook rather than a direct call so a subclass that replaces
        :meth:`_mode_optics` entirely can return ``None`` and skip the ~4 s
        table build, which it would otherwise pay for a table it never reads.
        """
        return default_mie_lut()

    def _mode_optics(self, inputs: ModeOpticsInputs):
        """Mode-integrated optical depths for one mode in one band.

        Returns ``(tau, tau_scat, tau_scat_g)`` -- extinction, scattering and
        scattering-weighted-asymmetry optical depths, each shaped like
        ``inputs.r_wet``, for THIS mode alone and UNGATED. The caller applies
        the dry-mass gate, sums the modes, forms the extinction-weighted SSA
        and asymmetry, and (for the AeroCom pass) apportions the result across
        species, so a backend never has to reproduce any of that.

        This is the single extension point for an alternative Mie pathway.
        Override it in a subclass and attach the subclass with
        ``physics.replace("aerosol_optics", MyOpticsTerm(...))``; see
        ``docs/source/design/jam_optics_mode_seam.md``.

        The contract an override must honour:

        * **Finite everywhere, in value and in derivative.** The dry-mass gate
          and the ``_MAX_LAYER_TAU`` cap downstream select and bound VALUES;
          neither can repair a ``NaN``, an ``inf``, or a singular derivative
          produced in here, because reverse mode multiplies a zero cotangent
          into whatever this returned. Empty modes, a single species, zero
          water and a degenerate wet radius all occur in a real column, so
          construct any reciprocal or fractional power on a substituted
          argument rather than on the raw one (the ``jnp.where``-before-divide
          pattern used throughout this file). A cube root of a species volume
          fraction, for instance, is singular at zero and must be guarded.
        * **Non-negative extinction**, and scattering no larger than it, so
          the SSA the caller derives stays in ``[0, 1]`` -- RRTMGP's two-stream
          solver returns ``NaN`` outside it.
        * **Traceable**: no Python branch on a traced value. Branching on
          ``inputs.mode`` is fine; that is static config.

        The default is the Bohren-Huffman path: integrate LUT efficiencies
        over the mode's lognormal in ``ln r``. ``r_wet`` is the NUMBER-MEDIAN
        radius, so a single ``Qext(r_wet)*pi*r_wet^2`` misses the ``r^2``
        moment (x ``e^{2 ln^2 sigma}``) and ``Qext`` at the extinction-carrying
        sizes. Gauss-Hermite: ``r_k = r_g e^{sqrt2 ln(sigma) t_k}`` with weight
        ``(w_k/sqrt(pi)) e^{2 sqrt2 ln(sigma) t_k}``; sigma is preserved under
        hygroscopic growth and the refractive index is size-independent, so
        only ``x`` varies per node. ``lax.scan`` keeps one node's Mie
        intermediates live at a time -- unrolling multiplies the working set by
        ``n_nodes x n_bands`` and exceeds GPU memory.
        """
        r_wet = inputs.r_wet
        lam_m = inputs.wavelength_m
        m_n, m_k = inputs.m_n, inputs.m_k
        ln_sig = math.log(inputs.mode.geom_std_dev)

        def _gh_node(carry, t_w):
            t_k, w_k = t_w
            growth = jnp.exp(math.sqrt(2.0) * ln_sig * t_k)
            x_k = 2.0 * math.pi * (r_wet * growth) / lam_m
            q_k, ssa_k, g_k = interp_mie(self._lut, x_k, m_n, m_k)
            wgt = (w_k / math.sqrt(math.pi)) * growth ** 2
            c_sec, c_scat, c_gscat = carry
            return (
                c_sec + wgt * q_k,
                c_scat + wgt * q_k * ssa_k,
                c_gscat + wgt * q_k * ssa_k * g_k,
            ), None

        (sec, sec_scat, sec_gscat), _ = jax.lax.scan(
            _gh_node,
            (jnp.zeros_like(r_wet),) * 3,
            (jnp.asarray(_GH_NODES, r_wet.dtype),
             jnp.asarray(_GH_WEIGHTS, r_wet.dtype)),
            unroll=8 if jax.default_backend() == "mps" else 1,
        )
        # Normalize to the mass-derived wet volume, as CAM's modal optics do.
        # A clipped or lagged radius need not obey the third-moment identity
        # V = N*(4*pi/3)*r_g**3*exp(4.5*ln(sigma)**2). Using N directly then
        # silently discards (or invents) aerosol mass in radiation. For a
        # consistent population this equals the number integral exactly.
        # Substitute before dividing so empty modes have finite gradients.
        safe_radius = jnp.where(r_wet > _MIN_DRY_RADIUS, r_wet, 1.0)
        area = (inputs.vol_total * inputs.col_factor * 3.0
                / (4.0 * safe_radius * math.exp(4.5 * ln_sig**2)))
        area = jnp.where(r_wet > _MIN_DRY_RADIUS, area, 0.0)
        return area * sec, area * sec_scat, area * sec_gscat

    def _map_bands(self, one_band, lam_all, ri_j):
        """Evaluate ``one_band`` over the band axis.

        ``jax.vmap`` by default: the bands are independent and share the whole
        modal geometry (volumes, wet radii, number), so only the wavelength
        and the per-species refractive index vary across them, and the LUT
        path's per-band working set is small enough to hold all bands at once.

        It is a hook because that last clause is a property of the backend,
        not of the band loop. A backend whose per-band intermediates are large
        — a network's hidden activations carry an extra width axis on top of
        ``(band, level, column)`` — should override this with
        ``jax.lax.map(lambda xs: one_band(xs[0], xs[1]), (lam_all, ri_j))``,
        which keeps one band live at a time. That is the same reasoning that
        already puts the Gauss-Hermite nodes in a ``lax.scan``. The two forms
        agree to rounding rather than bit-for-bit — XLA associates a batched
        and a scanned band axis differently, worth ~2 ulp in float32 — so
        switching band maps is a memory decision, not a free one for a
        configuration whose answers are pinned bitwise.
        """
        return jax.vmap(one_band)(lam_all, ri_j)

    def _band_optics(self, state, aer, num_per_area, col_factor, centers_nm, ri,
                     want_decomposition: bool = False):
        """Per-band ``(aod, ssa, asy)``, each ``(n_band, nlev, ncols)``.

        The band axis is mapped rather than looped in Python (see
        :meth:`_map_bands`): only the wavelength and the per-species
        refractive index ``(n, k)`` vary across bands. The inner loops over
        modes/species stay explicit — they are ragged (each mode carries a
        different species set) and small.

        This method owns the modal geometry, the dry-mass gate, the SSA/
        asymmetry weighting and the per-species apportionment; the optical
        question alone is delegated per mode to :meth:`_mode_optics`, which
        is the hook an alternative Mie pathway overrides.
        """
        n_band = centers_nm.shape[0]
        if n_band == 0:
            empty = jnp.zeros((0,) + state.temperature.shape)
            if not want_decomposition:
                return empty, empty, empty
            n_mode = len(self._spec.modes)
            empty_m = jnp.zeros((0, n_mode) + state.temperature.shape)
            species = {sp for m in self._spec.modes for sp in m.species} | {"wat"}
            return (empty, empty, empty, empty_m, empty_m,
                    {sp: empty for sp in species}, {sp: empty for sp in species})

        zeros = jnp.zeros_like(state.temperature)
        lam_all = jnp.asarray(centers_nm, state.temperature.dtype) * 1.0e-9
        # ri: species -> (n[n_band], k[n_band]); vmap maps the band axis.
        ri_j = {sp: (jnp.asarray(n), jnp.asarray(k)) for sp, (n, k) in ri.items()}
        # Static for this whole call: True for the SW-band call and the
        # SW-ish AeroCom diagnostic-wavelength call, False only for the LW
        # one (see ModeOpticsInputs.is_sw). ``ri``/``self._cache.ri_lw`` are
        # plain dicts of NumPy arrays set once by ``cache_band_config``, so
        # this identity check is a Python-level comparison, resolved before
        # any band/mode tracing begins.
        is_sw = ri is not self._cache.ri_lw

        # Precompute wavelength-independent dry/water volumes and mass gates
        # per mode once across all spectral bands so ``vmap(one_band)`` does
        # not replicate species mass divides and cube-growth arithmetic.
        mode_geom = []
        for i, mode in enumerate(self._spec.modes):
            r_wet = aer.r_wet[i]
            r_dry_i = aer.r_dry[i]
            vol_dry = zeros
            vol_sp: dict = {}
            for sp in mode.species:
                mass = jnp.maximum(state.tracers.get(mass_name(sp, mode.short), zeros), 0.0)
                v = mass / self._spec.species_props(sp).density
                vol_dry = vol_dry + v
                vol_sp[sp] = v
            # Hygroscopic water volume from the DRY volume just summed
            # and the mode's growth factor, ``V_w = V_dry·(g³ − 1)`` with
            # ``g = r_wet/r_dry``. Both cores grow a mode by applying ONE
            # ratio to the whole of it — the placeholder core's κ-Köhler
            # factor with the Kelvin term dropped, MAM4's ``wateruptake``
            # Köhler solve (Kelvin kept) rescaling ``dgncur_awet`` from
            # ``dgncur_a`` — so every radius scales by the same ``g`` and
            # the wet third moment is exactly ``g³`` times the dry one.
            # Only that RATIO appears here, so the identity holds for any
            # ``σ_g`` and also where a core clips ``dg`` to a per-mode
            # bound.
            #
            # A per-particle ``N·(4/3)π·(r_wet³ − r_dry³)`` is NOT an
            # equivalent substitute: ``r_dry`` is the NUMBER-MEDIAN
            # radius, defined through the third moment
            # ``V = N·(π/6)·Dg³·exp(4.5 ln²σ_g)``, so ``N·(4/3)π·r_dry³``
            # is not ``V_dry`` but ``V_dry·(dg_clip/dg_true)³ /
            # exp(4.5 ln²σ_g)``. Unclipped that understates the water by
            # ``exp(4.5 ln²σ_g)`` — 2.70 at σ_g = 1.6 (Aitken, primary
            # carbon), 4.73 at σ_g = 1.8 (accumulation, coarse) — but on a
            # clip bound the factor moves either way: clipping DOWN to
            # ``dgnum_hi`` understates further, while clipping UP to
            # ``dgnum_lo`` (more number than the mass supports) can
            # OVERSTATE the water instead. Either way the volume-mixed
            # index is wrong (#790).
            #
            # Being number-free, the term is also identically zero on a
            # mode with no dry material, whatever ringing the number
            # field carries.
            #
            # The default backend normalizes the size integral to this
            # mass-derived volume, even if the radius is clipped or lags
            # the microphysics mass/number update (#823).
            #
            # ``r_dry`` is floored so the ratio and its cube stay finite
            # in the arm ``where`` does not take (both are evaluated, and
            # an ``inf`` there would poison the reverse pass); the select
            # returns 1.0 — no growth, no water, and zero gradient — on a
            # degenerate dry radius.
            ratio = r_wet / jnp.maximum(r_dry_i, _MIN_DRY_RADIUS)
            growth_cubed = jnp.where(
                r_dry_i > _MIN_DRY_RADIUS, ratio ** 3, 1.0)
            # Clamped at zero so a core that reports r_wet < r_dry cannot
            # put a negative volume into the mixing rule.
            v_water = vol_dry * jnp.maximum(growth_cubed - 1.0, 0.0)
            vol_tot = vol_dry + v_water
            # Double ``where`` rather than a floored denominator, here and
            # in the apportionment below. A mode with no dry material has
            # ``vol_tot`` EXACTLY zero — the water is proportional to
            # ``vol_dry``. Dividing by a floored ``vol_tot`` is finite
            # forward but not in reverse: the local partial of
            # ``1/max(v, 1e-30)`` is ``-1e60``, which overflows float32 to
            # ``-inf``, and the outer select's zero cotangent then gives
            # ``0 × inf = NaN``. Substituting the denominator BEFORE the
            # division keeps both arms finite, so clean columns contribute
            # a zero gradient instead of poisoning the whole reverse pass.
            ok = vol_tot > _TINY
            safe = jnp.where(ok, vol_tot, 1.0)
            # Physical mass gate: tau is EXACTLY zero where the mode
            # carries no material. The number floor handles the NEGATIVE
            # side of the cold-start Gibbs ringing, but the POSITIVE side
            # pairs a tiny number with a garbage wet radius
            # (r ~ (V/n)^(1/3) of two ringing fields), and
            # n·q_ext·π·r² is then finite at EMPTY levels. At the
            # 1 Pa model top the 1/Δp heating amplification turned
            # that into 13,000 K/day of spurious SW absorption —
            # +90 K in 6 h and a global NaN by day 10 of the first
            # coupled JAM year. 1e-24 m³/kg (≈1e-21 kg/kg of aerosol)
            # is radiatively nothing and far above ringing amplitudes.
            # Gate on the DRY species volume: it is the quantity that
            # says whether there is anything to condense on or to
            # scatter from. (``vol_tot`` is ``vol_dry·g³`` — see above —
            # so it is monotone in ``vol_dry`` and a total-volume gate
            # would select the same cells, at a threshold differing by
            # ``g³``. The extinction ``n·q_ext·π·r²``, built from the
            # ringing fields, is what would otherwise sneak through.)
            gate = vol_dry > 1.0e-24
            log_2pi_rwet = jnp.log(jnp.maximum(2.0 * math.pi * r_wet, 1.0e-30))
            mode_geom.append((
                mode, r_wet, r_dry_i, vol_sp, vol_dry, v_water, vol_tot,
                ok, safe, gate, log_2pi_rwet,
            ))

        def one_band(lam_m, ri_band):
            aod = jnp.zeros_like(state.temperature)
            scat = jnp.zeros_like(state.temperature)
            gscat = jnp.zeros_like(state.temperature)
            per_mode_aod: list = []
            per_mode_abs: list = []
            sp_aod: dict = {}
            sp_abs: dict = {}
            n_w, k_w = ri_band["h2o"]
            for i, (
                mode, r_wet, r_dry_i, vol_sp, vol_dry, v_water, vol_tot,
                ok, safe, gate, log_2pi_rwet,
            ) in enumerate(mode_geom):
                vol_n = v_water * n_w
                vol_k = v_water * k_w
                for sp, v in vol_sp.items():
                    n_sp, k_sp = ri_band[sp]
                    vol_n = vol_n + v * n_sp
                    vol_k = vol_k + v * k_sp

                # Volume-mixed refractive index (double ``where``; see the
                # per-mode geometry above).
                m_n = jnp.where(ok, vol_n / safe, 1.5)
                m_k = jnp.where(ok, vol_k / safe, 1.0e-8)
                # The optical question, and only it, is delegated to the
                # backend hook: how much extinction, scattering and
                # scattering-weighted asymmetry this mode's lognormal carries
                # at this wavelength. Everything around it — the volumes
                # summed above, the gate below, the apportionment, the column
                # diagnostics — stays here, so an alternative Mie pathway is a
                # one-method override rather than a second copy of the term.
                aod_i, scat_i, gscat_i = self._mode_optics(ModeOpticsInputs(
                    mode=mode, mode_index=i, wavelength_m=lam_m, r_wet=r_wet,
                    r_dry=r_dry_i, m_n=m_n, m_k=m_k, ri_band=ri_band,
                    vol_species=vol_sp, vol_water=v_water, vol_dry=vol_dry,
                    vol_total=vol_tot, num_per_area=num_per_area[i],
                    col_factor=col_factor, is_sw=is_sw,
                    log_2pi_rwet=log_2pi_rwet,
                ))
                # Mass gate (see ``gate`` above): tau is exactly zero where
                # the mode carries no dry material.
                aod_gated = jnp.where(gate, aod_i, 0.0)
                scat_gated = jnp.where(gate, scat_i, 0.0)
                aod = aod + aod_gated
                scat = scat + scat_gated
                gscat = gscat + jnp.where(gate, gscat_i, 0.0)

                # Diagnostic decomposition (jax-gcm#584). The mode's species
                # are volume-mixed into ONE effective refractive index before
                # the Mie call, so there is no per-species extinction to
                # recover: what follows is an APPORTIONMENT of the mode's
                # extinction, which is what an internally-mixed model can
                # honestly report. Extinction is apportioned by species
                # VOLUME fraction; absorption by k-weighted volume,
                # V_s*k_s / sum(V_s*k_s).
                #
                # The absorption weight is not an ad-hoc choice: under the
                # volume mixing rule used above, sum(V_s*k_s) IS V_tot*k_eff,
                # so the weight is exactly the linear decomposition of the
                # effective imaginary index this mode's optics were computed
                # from. ECHAM-HAM's ham_rad_diag uses the identical pair of
                # weights (mo_ham_rad.f90:1926-1936, "based on volume average
                # for optical thickness, additionally weighted with ni for
                # absorption"), so these fields are directly comparable to
                # HAM's TAU_COMP_*/ABS_COMP_*. Both reduce to the external-
                # mixture answer when a mode carries one species.
                if not want_decomposition:
                    continue
                per_mode_aod.append(aod_gated)
                per_mode_abs.append(aod_gated - scat_gated)
                # ``vol_tot``/``vol_k`` here INCLUDE the hygroscopic water
                # added above, so the fractions sum to one over the mode's
                # species plus water — no extinction is dropped or double
                # counted.
                # Same reverse-mode-safe substitution as ``safe`` above.
                ok_k = vol_k > _TINY
                inv_vol = jnp.where(ok, 1.0 / safe, 0.0)
                inv_volk = jnp.where(ok_k, 1.0 / jnp.where(ok_k, vol_k, 1.0), 0.0)
                abs_gated = aod_gated - scat_gated
                for sp, v_sp in vol_sp.items():
                    sp_aod[sp] = sp_aod.get(sp, 0.0) + aod_gated * (v_sp * inv_vol)
                    sp_abs[sp] = sp_abs.get(sp, 0.0) + abs_gated * (
                        v_sp * ri_band[sp][1] * inv_volk)
                # Aerosol water is itself an AeroCom component (TAU_COMP_WAT).
                sp_aod["wat"] = sp_aod.get("wat", 0.0) + aod_gated * (v_water * inv_vol)
                sp_abs["wat"] = sp_abs.get("wat", 0.0) + abs_gated * (
                    v_water * k_w * inv_volk)
            # Clamp the extinction-/scattering-weighted SSA and asymmetry to
            # their physical [0, 1] range. With a non-negative per-mode AOD
            # (number floored at 0 in ``__call__``) these ratios are already
            # bounded, but a tiny backend edge overshoot in extinction or
            # scattering could still nudge them out of range (the default
            # path's LUT interpolation does it at the table edges), and
            # RRTMGP's two-stream solver NaNs on an SSA outside [0, 1] — so
            # clamp defensively. SSA is physically [0, 1]; the asymmetry
            # parameter is [-1, 1] (negative g = back-scattering), so keep its
            # lower bound at -1 to preserve valid back-scattering aerosol
            # rather than only bounding overshoot.
            ssa_b = jnp.clip(scat / jnp.maximum(aod, _TINY), 0.0, 1.0)
            asy_b = jnp.clip(gscat / jnp.maximum(scat, _TINY), -1.0, 1.0)
            if not want_decomposition:
                return aod, ssa_b, asy_b
            return (aod, ssa_b, asy_b,
                    jnp.stack(per_mode_aod), jnp.stack(per_mode_abs),
                    sp_aod, sp_abs)

        return self._map_bands(one_band, lam_all, ri_j)

    def _optics_diagnostics_fields(self, state, aer, num_per_area, col_factor,
                                   dz) -> dict:
        """AeroCom per-species / per-mode / spectral optics (jax-gcm#584).

        A second Mie pass at ``_DIAG_WAVELENGTHS_NM``, independent of the
        radiation banding so the reported quantities are at the wavelengths
        the observations are actually at (550 nm for satellite/AERONET AOD,
        440/670/865 nm for the Angstrom exponent and AERONET SSA, 355 nm for
        the ATLID/EarthCARE lidar) rather than at whichever band centre the
        radiation configuration happens to provide.

        Everything except the 355 nm extinction profile is reduced to a
        column integral here rather than downstream: these fields live in the
        ``lax.scan`` carry (they ride the radiation gate with the rest of the
        band optics), and keeping ``n_species x n_wavelength x nlev`` 3-D
        arrays alive there would cost hundreds of MB at T63L47.

        The radiation-stability guards (``_AER_RAD_PMIN`` masking,
        ``_MAX_LAYER_TAU``) are deliberately NOT applied. Those bound a
        heating rate divided by a near-zero lid air mass; the diagnostic is
        meant to be the physical observable a satellite retrieval would see,
        so it reports the column as the model actually holds it.
        """
        c = self._cache
        tau, ssa, _asy, mode_tau, mode_abs, sp_tau, sp_abs = self._band_optics(
            state, aer, num_per_area, col_factor,
            np.asarray(_DIAG_WAVELENGTHS_NM, np.float64), c.ri_diag,
            want_decomposition=True,
        )
        # A water volume share is not the extinction enhancement caused by
        # growth: water changes both size and refractive index. Evaluate the
        # same dry mass/number population with dry radii and no condensed
        # water, at 550 nm only. The wet-minus-dry difference is a physical
        # counterfactual, rather than a component-apportionment convention.
        ri_dry = {sp: (n[_I550:_I550 + 1], k[_I550:_I550 + 1])
                  for sp, (n, k) in c.ri_diag.items()}
        dry_tau, _, _, dry_mode_tau, _, _, _ = self._band_optics(
            state, aer.copy(r_wet=aer.r_dry), num_per_area, col_factor,
            np.asarray([_AOD_REF_NM], np.float64), ri_dry,
            want_decomposition=True,
        )
        # (n_wavelength, nlev, *horiz) -> column integral over the vertical.
        # The ``maximum`` is a defensive clamp only: the modal number is
        # already floored at 0 in ``_compute_fields`` and the Mie
        # efficiencies are non-negative, so every per-layer tau here is
        # non-negative by construction. It is kept so a future change
        # upstream cannot silently produce a negative reported AOD.
        def col(x):
            # x is (n_wavelength, nlev, *horiz); axis 1 is the vertical.
            return jnp.maximum(jnp.sum(x, axis=1), 0.0)

        od = col(tau)                                   # (n_wavelength, *horiz)
        absorp = col(tau * (1.0 - ssa))
        out = {
            "od550aer": od[_I550], "abs550aer": absorp[_I550],
            "od550dryaer": col(dry_tau)[0],
            "od355aer": od[_I355], "od440aer": od[_I440],
            "od670aer": od[_I670], "od865aer": od[_I865],
        }
        # Single-scattering albedo needs a non-zero optical depth to be
        # defined; report 1 (purely scattering) in aerosol-free columns
        # rather than 0/0, so a zonal mean is not dragged down by clean air.
        out["ssa440aer"] = jnp.where(
            od[_I440] > _TINY, 1.0 - absorp[_I440] / jnp.maximum(od[_I440], _TINY), 1.0)
        # Angstrom exponent from the 440/865 nm pair (AeroCom's ang4487aer is
        # nominally 440/870; 865 nm is used here because it is a jax-rrtmgp
        # band centre, a 0.6% lever-arm difference). Undefined without
        # aerosol at BOTH wavelengths -> 0 (spectrally flat).
        both = (od[_I440] > _TINY) & (od[_I865] > _TINY)
        ratio = jnp.maximum(od[_I440], _TINY) / jnp.maximum(od[_I865], _TINY)
        ang = jnp.where(both, -jnp.log(ratio) / math.log(440.0 / 865.0), 0.0)
        out["ang4487aer"] = ang
        # ECHAM-HAM reports its Angstrom exponent over 550/865 nm
        # (ANG_550nm_865nm) rather than AeroCom's 440/870 pair, so publish
        # that one too — it is free here (both column AODs already exist)
        # and it is what a direct HAM intercomparison needs.
        both58 = (od[_I550] > _TINY) & (od[_I865] > _TINY)
        ratio58 = jnp.maximum(od[_I550], _TINY) / jnp.maximum(od[_I865], _TINY)
        out["ang550865aer"] = jnp.where(
            both58, -jnp.log(ratio58) / math.log(550.0 / 865.0), 0.0)
        # Aerosol index = AOD x Angstrom exponent: the CCN proxy that
        # correlates with number far better than AOD alone, because the
        # Angstrom factor discounts the coarse mode.
        out["aerindex"] = od[_I550] * ang
        # 3-D extinction coefficient [m-1] at the lidar wavelength. Same
        # defensive clamp as ``col`` so that integrating ec355aer over dz
        # reproduces od355aer exactly under either sign convention.
        out["ec355aer"] = jnp.maximum(tau[_I355], 0.0) / jnp.maximum(dz, _TINY)

        for i, mode in enumerate(self._spec.modes):
            out[f"od550dry_mode_{mode.short}"] = jnp.maximum(
                jnp.sum(dry_mode_tau[0, i], axis=0), 0.0)
            out[f"od550_mode_{mode.short}"] = jnp.maximum(
                jnp.sum(mode_tau[_I550, i], axis=0), 0.0)
            out[f"abs550_mode_{mode.short}"] = jnp.maximum(
                jnp.sum(mode_abs[_I550, i], axis=0), 0.0)
        for sp, v in sp_tau.items():
            out[f"od550_{sp}"] = jnp.maximum(jnp.sum(v[_I550], axis=0), 0.0)
        for sp, v in sp_abs.items():
            out[f"abs550_{sp}"] = jnp.maximum(jnp.sum(v[_I550], axis=0), 0.0)
        return out

    def _compute_fields(self, state, diagnostics) -> dict:
        """Fresh per-band optics + the AOD-550 column diagnostic."""
        # Match the post-core geometry with its current working-copy mass.
        # Passing a shallow state copy keeps every optics backend on the same
        # input contract without altering the prognostic host state.
        state = state.copy(tracers=split_view(self._spec, state, diagnostics))
        aer = diagnostics["_jam_state"]
        air_density = diagnostics["air_density"]
        dz = diagnostics["layer_thickness"]
        c = self._cache

        # Number per unit area [m^-2] per mode (number is kg^-1). Floor the
        # modal number at 0 before it enters the optics: spectral advection of
        # the aerosol-number tracers leaves small NEGATIVE number on the
        # near-zero cold-start field (Gibbs ringing). A negative number gives a
        # negative per-mode extinction, which can drive the band AOD ≤ 0 and
        # then the extinction-weighted SSA (= scat / AOD) and asymmetry to
        # ±huge — RRTMGP's two-stream solver NaNs on an out-of-range SSA. As the
        # aerosol burden grows the ringing crosses zero within the first day,
        # so this is a hard stability requirement, not a cosmetic floor. With
        # number ≥ 0 every derived optic is physical (AOD ≥ 0 ⇒ SSA, g ∈
        # [0, 1]); consistent with the AOD-550 diagnostic floor below.
        # ``col_factor`` is the air mass per unit area of the layer, the one
        # geometric factor that turns a per-kg-of-air quantity into a column
        # amount. The number path folds it into ``num_per_area``; it is also
        # passed on unfolded because a backend predicting an extinction per
        # unit particle VOLUME needs it against a volume rather than a number.
        col_factor = air_density * dz
        num_per_area = jnp.maximum(aer.number, 0.0) * col_factor[jnp.newaxis]

        aod_sw, ssa_sw, asy_sw = self._band_optics(
            state, aer, num_per_area, col_factor, c.sw_nm, c.ri_sw
        )
        aod_lw, ssa_lw, asy_lw = self._band_optics(
            state, aer, num_per_area, col_factor, c.lw_nm, c.ri_lw
        )

        # No aerosol radiative effect above _AER_RAD_PMIN. In the thin lid
        # layers (Δp of order 1 Pa on the L47 grid) ANY absorbed flux divides
        # by a near-zero air mass: once real absorbing aerosol mixes up there
        # — which took ~200 simulated days of online emissions — the heating
        # rate is effectively unbounded (day-207 winter blow-up: 453 K at
        # level 2 with the aerosol burden grown through winter; the
        # aerosol-dark validation year could never trigger this). The aerosol
        # mass above ~2 hPa is radiatively negligible, so zeroing tau there
        # is the same pragmatism as the upper-atmosphere temperature sponge
        # (radiation schemes are outside their validity at the lid).
        p_full = diagnostics.get("pressure_full")
        if p_full is not None:
            keep = (p_full > _AER_RAD_PMIN)[jnp.newaxis]
            aod_sw = aod_sw * keep
            aod_lw = aod_lw * keep
        # Bound the per-layer extinction (see _MAX_LAYER_TAU).
        aod_sw = jnp.minimum(aod_sw, _MAX_LAYER_TAU)
        aod_lw = jnp.minimum(aod_lw, _MAX_LAYER_TAU)

        # Column aerosol optical depth at ~550 nm: the total-column extinction
        # optical depth (sum of the per-layer band AOD over the vertical axis 0)
        # in the SW band closest to 550 nm. This is the standard satellite /
        # AERONET observable, so it is the cleanest external check on the scheme.
        # ``aod_sw`` is ``(n_band, nlev, *horiz)``; the column AOD is ``(*horiz)``.
        # Clamp at 0: optical depth is non-negative by definition, but spectral
        # transport leaves small negative aerosol number on the near-zero
        # cold-start field (Gibbs ringing), which can drive a tiny negative
        # per-layer extinction. The floor keeps the reported observable physical.
        if aod_sw.shape[0]:
            aod_550 = jnp.maximum(jnp.sum(aod_sw[c.aod_band_idx], axis=0), 0.0)
        else:
            aod_550 = jnp.zeros_like(state.temperature[0])

        # Broadband 550 nm profile fields for hosts that read a single aerosol
        # profile rather than per-band optics — specifically the grey
        # two-stream scheme (grey_two_stream/radiation_scheme.py reads
        # ``aerosol.aod_profile``/``ssa_profile``/``asy_profile``/``angstrom``
        # and band-scales them itself). With MACv2-SP removed from the JAM path
        # (#640) nothing else writes these, so grey+JAM would otherwise have a
        # silent zero direct effect. Taken from the SW band whose centre is
        # nearest 550 nm — a band-CENTRE approximation to the exact 550 nm
        # optics (the per-species Mie pass at exactly 550 nm is the separate
        # aerocom_optics diagnostic); it reuses the radiation bands already
        # computed here and costs no extra Mie work. ``aod_profile`` inherits
        # the same ``_AER_RAD_PMIN`` mask and ``_MAX_LAYER_TAU`` cap as the
        # per-band SW AOD, so grey and RRTMGP see a consistent burden.
        if aod_sw.shape[0]:
            aod_profile = aod_sw[c.aod_band_idx]
            ssa_profile = ssa_sw[c.aod_band_idx]
            asy_profile = asy_sw[c.aod_band_idx]
        else:
            zeros3 = jnp.zeros_like(state.temperature)
            aod_profile = ssa_profile = asy_profile = zeros3

        # Column Angstrom exponent from the 550/865 nm band pair, which grey
        # uses to scale ``aod_profile`` to its own SW/LW band wavelengths. This
        # is the cheap band-RATIO Angstrom (two radiation-band column AODs) —
        # NOT the Mie-based ``ang550865aer`` of the aerocom_optics pass — and
        # is only well-defined with >=2 SW bands. Defaults to the fine-mode 1.5
        # (the ``AerosolData`` zero default) with a single broadband SW band
        # (grey's own config) or where a column has no aerosol at both bands.
        if aod_sw.shape[0] and c.ang_band_idx != c.aod_band_idx:
            od_a = jnp.maximum(jnp.sum(aod_sw[c.aod_band_idx], axis=0), 0.0)
            od_b = jnp.maximum(jnp.sum(aod_sw[c.ang_band_idx], axis=0), 0.0)
            both = (od_a > _TINY) & (od_b > _TINY)
            ratio = jnp.maximum(od_a, _TINY) / jnp.maximum(od_b, _TINY)
            lam_ratio = math.log(c.aod_band_nm / c.ang_band_nm)
            angstrom = jnp.where(both, -jnp.log(ratio) / lam_ratio, 1.5)
        else:
            angstrom = jnp.full_like(state.temperature[0], 1.5)

        fields = {
            "aod_sw_per_band": aod_sw, "ssa_sw_per_band": ssa_sw,
            "asy_sw_per_band": asy_sw,
            "aod_lw_per_band": aod_lw, "ssa_lw_per_band": ssa_lw,
            "asy_lw_per_band": asy_lw,
            "aod_profile": aod_profile, "ssa_profile": ssa_profile,
            "asy_profile": asy_profile, "angstrom": angstrom,
            "aod_550": aod_550,
        }
        if self._optics_diagnostics:
            # Nested so the AerosolData copy in ``__call__`` (which splats
            # ``fields``) does not see these as struct fields; they are
            # plain diagnostics keys.
            fields["_optics_diag"] = self._optics_diagnostics_fields(
                state, aer, num_per_area, col_factor, dz)
        return fields

    def __call__(self, state, diagnostics, forcing, terrain):
        cached = diagnostics.get("_jam_optics")
        if (self._radiation_interval_s is None or cached is None
                or "radiation" not in diagnostics):
            # Ungated (every step): gate unconfigured, or no cached fields in
            # the carry yet (the structural-template pass builds them here).
            fields = self._compute_fields(state, diagnostics)
        else:
            # Same gate arithmetic as ``radiation_should_compute``, on the
            # same pre-increment ``radiation.step`` carry counter (see
            # ``configure_radiation_gate``).
            dt = diagnostics["_dt_seconds"]
            steps_per_call = jnp.int32(
                jnp.maximum(jnp.round(self._radiation_interval_s / dt), 1)
            )
            should_compute = jnp.mod(diagnostics["radiation"].step, steps_per_call) == 0
            # Concrete-only Metal/jit branch: every input it reads (the
            # aerosol tracers and ``_jam_state`` included) must be concrete.
            if jax.default_backend() == "mps" and not has_tracer(
                should_compute, state, diagnostics, nnx.state(self, nnx.Param),
            ):
                if bool(should_compute):
                    mps_fn = getattr(self, "_compute_fields_mps_concrete", None)
                    if mps_fn is not None:
                        fresh = mps_fn(state, diagnostics)
                    else:
                        if self._compute_fields_jit is None:
                            graphdef = nnx.graphdef(self)
                            self._compute_fields_jit = jax.jit(
                                lambda mod_state, st, dg: nnx.merge(
                                    graphdef, mod_state,
                                )._compute_fields(st, dg),
                            )
                        _, mod_state = nnx.split(self)
                        sub_diag = {
                            k: diagnostics[k]
                            for k in (
                                "_tendency_run",
                                "_dt_seconds",
                                CARRY_KEY,
                                "_jam_state",
                                "air_density",
                                "layer_thickness",
                                "pressure_full",
                            )
                            if k in diagnostics
                        }
                        fresh = self._compute_fields_jit(mod_state, state, sub_diag)
                    fields = jax.tree.map(
                        lambda n, o: n.astype(o.dtype), fresh, cached,
                    )
                else:
                    fields = cached
            else:
                fields = jax.lax.cond(
                    should_compute,
                    # Pin fresh leaves to the carry's dtypes so both cond branches
                    # type-check (under x64 hosts some constants promote).
                    lambda: jax.tree.map(
                        lambda n, o: n.astype(o.dtype),
                        self._compute_fields(state, diagnostics), cached,
                    ),
                    lambda: cached,
                )

        new_aerosol = diagnostics["aerosol"].copy(
            **{k: v for k, v in fields.items()
               if k not in ("aod_550", "_optics_diag")}
        )
        tendency = PhysicsTendency.zeros(state.temperature.shape)
        # The column AOD-550 is not published under a top-level
        # ``aerosol_optical_depth`` key (#640): that name collided with the
        # unrelated per-band ``RadiationInput`` field, so the value lives
        # under the JAM namespace as ``jam_optics.aod_550`` (from the
        # ``_jam_optics`` carry dict, which also carries the per-band optics
        # plumbing and the grey profile fields).
        return tendency, {
            **diagnostics,
            **fields.get("_optics_diag", {}),
            "aerosol": new_aerosol,
            "_jam_optics": fields,
        }
