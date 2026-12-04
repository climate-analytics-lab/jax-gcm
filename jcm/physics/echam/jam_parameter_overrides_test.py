"""JAM and warm-rain parameter overrides reach their terms from the command line.

Composes the M7 configuration (``+configuration=t63-echam-jam``, preset
``echam-jam-m7``) with one override at a time, builds the physics through
``runners.build_physics`` and reads the value back from the term that owns it.
Each is given with ``++``, which works whether or not the preset declares
the key. The M7
microphysics core is the data-free placeholder (``m7_jax`` needs HAM's
tables), which changes none of the schemes the parameters live in.
"""
from pathlib import Path

import pytest

import jcm
from jcm import runners

_BASE = ["+configuration=t63-echam-jam",
         "++physics.jam_microphysics=m7_placeholder",
         "~physics.jam_microphysics_options"]

#: (override, term name, parameter field, expected read-back)
_CASES = [
    ("++physics.activation.aero_scale=1.25", "ham_activation", "aero_scale", 1.25),
    ("++physics.activation.w_scale=0.5", "ham_activation", "w_scale", 0.5),
    ("++physics.microphysics_2m.ccraut_cdnc_expo=-1.5",
     "lohmann_2m_microphysics", "ccraut_cdnc_expo", -1.5),
    ("++physics.microphysics_2m.ccraut_lwp_expo=2.8",
     "lohmann_2m_microphysics", "exm1_1", 1.8),
    ("++physics.microphysics_2m.ccraut_lwp_expo=2.8",
     "lohmann_2m_microphysics", "exp_1", -1.0 / 1.8),
    ("++physics.drydep.acc_scale=2.0", "jam_dry_deposition", "acc_scale", 2.0),
    ("++physics.sulfur_gas.so2_oh_scale=1.5", "jam_sulfur_gas_chemistry",
     "so2_oh_scale", 1.5),
    ("++physics.aqueous.rate_scale=1.5", "jam_aqueous_sulfur", "rate_scale", 1.5),
]


def _build(overrides):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(
            version_base=None,
            config_dir=str(Path(jcm.__file__).parent / "config")):
        cfg = compose(config_name="config", overrides=_BASE + overrides)
    return runners.build_physics(cfg)


def _value(physics, term_name, field):
    (term,) = [t for t in physics.terms if t.name == term_name]
    return float(getattr(term.params.get_value(), field))


@pytest.mark.parametrize("override,term,field,expected", _CASES)
def test_override_is_accepted_and_reaches_the_term(override, term, field, expected):
    got = _value(_build([override]), term, field)
    assert got == pytest.approx(expected, rel=1e-6)


def test_optics_refractive_index_override_reaches_the_term():
    physics = _build(["++physics.jam_optics_ni_550.bc=0.4",
                      "++physics.jam_optics_ni_550.oc=0.003"])
    (term,) = [t for t in physics.terms if t.category == "aerosol_optics"]
    assert term._species_ni_550 == {"bc": 0.4, "oc": 0.003}


def test_defaults_without_an_override():
    physics = _build([])
    for term, field, expected in (
            ("ham_activation", "aero_scale", 1.0), ("ham_activation", "w_scale", 1.0),
            ("lohmann_2m_microphysics", "ccraut_cdnc_expo", -1.79),
            ("lohmann_2m_microphysics", "exm1_1", 1.47),
            ("jam_dry_deposition", "acc_scale", 1.0),
            ("jam_sulfur_gas_chemistry", "so2_oh_scale", 1.0),
            ("jam_aqueous_sulfur", "rate_scale", 1.0)):
        assert _value(physics, term, field) == pytest.approx(expected, rel=1e-6)
    (optics,) = [t for t in physics.terms if t.category == "aerosol_optics"]
    assert optics._species_ni_550 == {}
