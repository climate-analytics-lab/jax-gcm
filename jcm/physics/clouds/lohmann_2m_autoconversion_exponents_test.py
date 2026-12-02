"""The KK2000 autoconversion exponents are parameters (AeroCom MMPPE).

``ccraut_cdnc_expo`` (``micro_ccraut_cdnc_expo``) is the exponent of the
droplet number, ``ccraut_lwp_expo`` (``micro_ccraut_lwp_expo``) the exponent of
the in-cloud liquid water, which sets the two coupled sink-integral fields
``exm1_1`` and ``exp_1``. The defaults are the literals the scheme used before
they were parameters, so the default rate must match the old expression bit
for bit.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jcm.physics.clouds.lohmann_2m.precip import precip_formation_warm
from jcm.physics.clouds.lohmann_2m_params import CloudParams2M
from jcm.physics.physics_term import with_field_overrides

_N = 4
_QC = jnp.array([2e-4, 5e-4, 1e-3, 3e-4], jnp.float32)      # in-cloud [kg/kg]
_NC = jnp.array([5e7, 1e8, 2e8, 4e8], jnp.float32)          # [m-3] = 50-400 cm-3


def _zraut(params, dt=10.0, nc=_NC, qc=_QC):
    """Autoconversion mass ``zraut`` [kg/kg] (cloud fraction 1, no rain)."""
    ones = jnp.ones((_N,), jnp.float32)
    *_, autoconversion_only, _acc = precip_formation_warm(
        warm_precip_mask=jnp.ones((_N,), bool),
        autoconversion_factor=ones,
        cloud_fraction=ones,
        minimum_cloud_precip_fraction=ones,
        air_density=ones,
        rain_water=jnp.zeros((_N,), jnp.float32),
        minimum_droplet_number=jnp.full((_N,), 1e6, jnp.float32),
        droplet_number=nc,
        cloud_water=qc,
        dt=jnp.full((_N,), dt, jnp.float32),
        params=params,
    )
    return autoconversion_only


def _reference(params, dt, nc, qc, cdnc_expo=-1.79, lwp_expo=2.47):
    """Return the KK2000 sink as the scheme wrote it with the literals, float32."""
    nc_cm3 = jnp.maximum(1e-6 * nc, 1.0)
    a = params.ccraut * 1350.0 * nc_cm3 ** cdnc_expo
    m = lwp_expo - 1.0
    out = qc * (1.0 - (1.0 + dt * m * a * qc ** m) ** (-1.0 / m))
    return jnp.minimum(qc, out)


def test_defaults_are_the_former_literals():
    p = CloudParams2M.default()
    assert float(p.ccraut_cdnc_expo) == pytest.approx(-1.79)
    assert float(p.exm1_1) == pytest.approx(1.47)
    assert float(p.exp_1) == pytest.approx(-1.0 / 1.47)


@pytest.mark.parametrize("jit", [False, True])
def test_default_rate_is_bit_for_bit_the_old_expression(jit):
    p = CloudParams2M.default()
    fn = jax.jit(_zraut) if jit else _zraut
    got = fn(p)
    # Same operations as the code before the exponent was a field, with the
    # -1.79 as a Python literal.
    nc_cm3 = jnp.maximum(1e-6 * _NC, 1.0)
    ztmp = p.ccraut * 1350.0 * nc_cm3 ** (-1.79)
    expected = _QC * (1.0 - (1.0 + 10.0 * p.exm1_1 * ztmp
                             * _QC ** p.exm1_1) ** p.exp_1)
    expected = jnp.minimum(_QC, expected)
    if jit:
        expected = jax.jit(lambda: expected)()
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


def test_cdnc_exponent_sign_and_size():
    base = CloudParams2M.default()
    steep = with_field_overrides(base, {"ccraut_cdnc_expo": -2.0}, scheme="t")
    shallow = with_field_overrides(base, {"ccraut_cdnc_expo": -0.8}, scheme="t")
    z0, zs, zh = (_zraut(p, dt=300.0) for p in (base, steep, shallow))
    # Above 1 cm-3 a more negative exponent suppresses autoconversion.
    assert bool(jnp.all(zs < z0)) and bool(jnp.all(zh > z0))
    # And each equals the KK2000 sink evaluated with that exponent.
    for z, e in ((z0, -1.79), (zs, -2.0), (zh, -0.8)):
        np.testing.assert_allclose(
            z, _reference(base, 300.0, _NC, _QC, cdnc_expo=e), rtol=1e-5)


def test_lwp_exponent_sets_both_coupled_fields():
    base = CloudParams2M.default()
    p = with_field_overrides(base, {"ccraut_lwp_expo": 3.0}, scheme="t")
    assert float(p.exm1_1) == pytest.approx(2.0)
    assert float(p.exp_1) == pytest.approx(-0.5)
    got = _zraut(p, dt=300.0)
    want = _reference(p, 300.0, _NC, _QC, lwp_expo=3.0)
    np.testing.assert_allclose(got, want, rtol=1e-6)
    # Back at 2.47 it is the default.
    p0 = with_field_overrides(base, {"ccraut_lwp_expo": 2.47}, scheme="t")
    np.testing.assert_allclose(float(p0.exm1_1), float(base.exm1_1), rtol=1e-6)
    np.testing.assert_allclose(float(p0.exp_1), float(base.exp_1), rtol=1e-6)


def test_lwp_exponent_sign_for_small_cloud_water():
    # In-cloud qc is below 1 kg/kg, so a larger exponent makes qc**n smaller
    # and slows autoconversion.
    base = CloudParams2M.default()
    hi = with_field_overrides(base, {"ccraut_lwp_expo": 3.3}, scheme="t")
    lo = with_field_overrides(base, {"ccraut_lwp_expo": 2.1}, scheme="t")
    z0, zh, zl = (_zraut(p, dt=60.0) for p in (base, hi, lo))
    assert bool(jnp.all(zh < z0)) and bool(jnp.all(zl > z0))


def test_lwp_exponent_rejects_ambiguity_and_bad_values():
    base = CloudParams2M.default()
    with pytest.raises(ValueError, match="exm1_1"):
        with_field_overrides(
            base, {"ccraut_lwp_expo": 2.5, "exm1_1": 1.0}, scheme="t")
    with pytest.raises(ValueError, match="exceed 1"):
        with_field_overrides(base, {"ccraut_lwp_expo": 1.0}, scheme="t")


def test_default_rate_is_the_old_expression_in_mixed_precision():
    """Float32 parameters in an x64 call give the literal's rate, bit for bit.

    Parameters are usually built with x64 off and may then be used with it
    on (``lohmann_2m_freezing_test`` does). A float32 -1.79 widened to
    float64 is -1.7899999619, so casting the parameter to the working dtype
    moved the default rate by 8e-7.
    """
    p = CloudParams2M.default()
    assert p.ccraut_cdnc_expo.dtype == jnp.float32
    with jax.enable_x64(True):
        f64 = jnp.float64
        nc, qc = jnp.asarray(_NC, f64), jnp.asarray(_QC, f64)
        ones = jnp.ones((_N,), f64)
        *_, got, _acc = precip_formation_warm(
            warm_precip_mask=jnp.ones((_N,), bool),
            autoconversion_factor=ones,
            cloud_fraction=ones,
            minimum_cloud_precip_fraction=ones,
            air_density=ones,
            rain_water=jnp.zeros((_N,), f64),
            minimum_droplet_number=jnp.full((_N,), 1e6, f64),
            droplet_number=nc,
            cloud_water=qc,
            dt=jnp.full((_N,), 10.0, f64),
            params=p,
        )
        assert got.dtype == f64
        nc_cm3 = jnp.maximum(1e-6 * nc, 1.0)
        ztmp = p.ccraut * 1350.0 * nc_cm3 ** (-1.79)
        expected = jnp.minimum(qc, qc * (
            1.0 - (1.0 + 10.0 * p.exm1_1 * ztmp * qc ** p.exm1_1) ** p.exp_1))
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
