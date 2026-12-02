"""``species_ni_550``: the AeroCom MMPPE ``rad_bc_ni`` / ``rad_oc_ni``.

The imaginary refractive index of a species at 550 nm is set by scaling its
whole shortwave index by ``target / k(550 nm)`` (the protocol's rule for a
wavelength-dependent index). It must hold for both optics backends -- the
Gauss-Hermite quadrature and HAM's table lookup -- because both read the
species index through the same per-species table before their Mie step.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from jcm.physics.aerosol.jam.microphysics.m7_data import M7_SPEC
from jcm.physics.aerosol.jam.optics.ham_lut_optics_term import HamLutOpticsTerm
from jcm.physics.aerosol.jam.optics.ham_lut_optics_term_test import _setup
from jcm.physics.aerosol.jam.optics.ham_mie_tables import default_ham_mie_tables
from jcm.physics.aerosol.jam.optics.optics_term import (
    _DIAG_WAVELENGTHS_NM,
    JamOpticsTerm,
)
from jcm.physics.aerosol.jam.optics.refractive_index import refractive_index_at

_I550 = _DIAG_WAVELENGTHS_NM.index(550.0)


def _make(backend, band, **kw):
    if backend == "jcm":
        term = JamOpticsTerm(spec=M7_SPEC, optics_diagnostics=True, **kw)
    else:
        term = HamLutOpticsTerm(spec=M7_SPEC, optics_diagnostics=True,
                                tables=default_ham_mie_tables(), **kw)
    term.cache_band_config(band)
    return term


def _fixture():
    spec, state, diagnostics, band = _setup(spec=M7_SPEC, n_sw=6)
    return state, diagnostics, band


def _run(term, state, diagnostics):
    return term(state, diagnostics, None, None)[1]


@pytest.mark.parametrize("backend", ["jcm", "ham_lut"])
def test_default_leaves_the_tables_and_the_output_unchanged(backend):
    state, diagnostics, band = _fixture()
    plain = _make(backend, band)
    explicit_none = _make(backend, band, species_ni_550=None)
    same_as_table = _make(backend, band, species_ni_550={})
    ref = _run(plain, state, diagnostics)
    for term in (explicit_none, same_as_table):
        out = _run(term, state, diagnostics)
        for key in ("od550aer", "abs550aer", "od550_bc", "abs550_oc"):
            np.testing.assert_array_equal(np.asarray(out[key]), np.asarray(ref[key]))
        np.testing.assert_array_equal(np.asarray(out["aerosol"].aod_sw_per_band),
                                      np.asarray(ref["aerosol"].aod_sw_per_band))


def test_550nm_value_is_the_target_and_the_sw_shape_is_kept():
    _, _, band = _fixture()
    base = _make("jcm", band)
    term = _make("jcm", band, species_ni_550={"bc": 0.3, "oc": 0.0123})
    for sp, target in (("bc", 0.3), ("oc", 0.0123)):
        k_new = term._cache.ri_diag[sp][1]
        k_old = base._cache.ri_diag[sp][1]
        np.testing.assert_allclose(k_new[_I550], target, rtol=1e-6)
        # The same factor at every diagnostic wavelength and SW band.
        factor = k_new[_I550] / k_old[_I550]
        np.testing.assert_allclose(k_new / k_old, factor, rtol=1e-6)
        np.testing.assert_allclose(
            term._cache.ri_sw[sp][1] / base._cache.ri_sw[sp][1], factor, rtol=1e-6)
        # n, the longwave index and every other species are untouched.
        np.testing.assert_array_equal(term._cache.ri_diag[sp][0],
                                      base._cache.ri_diag[sp][0])
        np.testing.assert_array_equal(term._cache.ri_lw[sp][1],
                                      base._cache.ri_lw[sp][1])
    for sp in ("so4", "du", "ss", "h2o"):
        np.testing.assert_array_equal(term._cache.ri_sw[sp][1],
                                      base._cache.ri_sw[sp][1])
    # Sanity of the base: the table's own 550 nm values.
    assert float(refractive_index_at("bc", 550.0)[1]) == pytest.approx(0.71)
    assert float(refractive_index_at("oc", 550.0)[1]) == pytest.approx(5.5e-3)


@pytest.mark.parametrize("backend", ["jcm", "ham_lut"])
@pytest.mark.parametrize("species,lo,hi", [("bc", 0.2, 0.9),
                                           ("oc", 1.0e-4, 0.05)])
def test_absorption_follows_the_index_with_the_expected_sign(backend, species, lo, hi):
    state, diagnostics, band = _fixture()
    abs_key = f"abs550_{species}"
    out = {v: _run(_make(backend, band, species_ni_550={species: v}),
                   state, diagnostics)
           for v in (lo, hi)}
    base = _run(_make(backend, band), state, diagnostics)
    a_lo, a_base, a_hi = (float(jnp.sum(o["abs550aer"])) for o in
                          (out[lo], base, out[hi]))
    # HAM's table lookup is nearest-neighbour on a log grid of the mode's
    # mixed index (steps of 10**(9/200), about 11 %), so a species that adds
    # little to the mixed index (organic carbon next to black carbon) can
    # leave the selected cell unchanged for a small change: monotone there,
    # strictly so only across the whole range.
    strict = backend == "jcm"
    assert (a_lo < a_base < a_hi) if strict else (a_lo <= a_base <= a_hi)
    assert a_lo < a_hi
    # The species' own apportioned absorption moves the same way.
    s_lo, s_hi = (float(jnp.sum(out[v][abs_key])) for v in (lo, hi))
    assert s_lo < float(jnp.sum(base[abs_key])) < s_hi
    # Scattering (extinction minus absorption) of the whole population moves
    # far less than the absorption: this parameter is about absorption.
    ext = {v: float(jnp.sum(out[v]["od550aer"])) for v in (lo, hi)}
    assert abs(ext[hi] - ext[lo]) < abs(a_hi - a_lo) * 2.0


def test_unknown_species_and_bad_values_are_errors():
    with pytest.raises(ValueError, match="does not carry"):
        JamOpticsTerm(spec=M7_SPEC, species_ni_550={"poa": 0.01})
    with pytest.raises(ValueError, match="positive"):
        JamOpticsTerm(spec=M7_SPEC, species_ni_550={"bc": 0.0})


@pytest.mark.parametrize("backend", ["jcm", "ham_lut"])
def test_reaches_the_term_through_the_echam_factory(backend, monkeypatch):
    from jcm.physics.aerosol.jam.optics import ham_lut_optics_term
    from jcm.physics.echam.testing import idealized_echam_physics

    def _raise(directory):
        raise FileNotFoundError("stubbed")

    monkeypatch.setattr(ham_lut_optics_term, "load_ham_mie_tables", _raise)
    physics = idealized_echam_physics(
        aerosol_module="jam", cloud_scheme="2m", jam_microphysics="m7_placeholder",
        jam_cloud_borne=False, jam_optics_backend=backend,
        jam_optics_ni_550={"bc": 0.3, "oc": 0.01})
    (term,) = [t for t in physics.terms if t.category == "aerosol_optics"]
    assert term._species_ni_550 == {"bc": 0.3, "oc": 0.01}
    assert isinstance(term, HamLutOpticsTerm) == (backend == "ham_lut")


def test_factory_refuses_it_without_online_optics():
    from jcm.physics.echam.testing import idealized_echam_physics

    with pytest.raises(ValueError, match="jam_optics_ni_550"):
        idealized_echam_physics(
            aerosol_module="jam", cloud_scheme="2m", jam_microphysics="m7_placeholder",
            jam_cloud_borne=False, jam_optics=False,
            jam_optics_ni_550={"bc": 0.3})
