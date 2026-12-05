"""Tests for the ``"convection"`` record contract (``record.py``).

The record a convection scheme publishes is its own struct, so consumers can
only rely on field names. A scheme from another package that publishes just
the required surface fields must get either a clear refusal or an explicit,
logged degradation from every consumer -- never an ``AttributeError`` at
trace time, and never a silent no-convection reading of a convecting column.
The per-consumer tests live beside each consumer's own tests; the pure
helpers and the free functions are covered here.
"""

import logging
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from jcm.physics.convection import record
from jcm.physics.convection.tiedtke_nordeng.types import ConvectionData

NCOLS = 3


def precip_only(ncols=NCOLS):
    """Build a record with only the required fields, as a minimal scheme has."""
    return SimpleNamespace(precip_conv=jnp.full((ncols,), 2.0e-5),
                           precip_conv_snow=jnp.full((ncols,), 5.0e-6))


@pytest.fixture(autouse=True)
def _fresh_warnings():
    """Each test sees ``has_fields``' warn-once memory empty."""
    record._warned.clear()
    yield
    record._warned.clear()


class TestHelpers:

    def test_tiedtke_record_satisfies_the_required_fields(self):
        conv = ConvectionData.zeros((NCOLS,), 5)
        assert record.missing_fields(conv, record.REQUIRED_FIELDS) == ()

    def test_require_fields_names_what_is_missing_and_whose_record(self):
        with pytest.raises(ValueError) as err:
            record.require_fields(precip_only(), ("ktype", "precip_conv",
                                                  "mass_flux_up"),
                                  consumer="A test consumer")
        message = str(err.value)
        assert "A test consumer" in message
        assert "convection.ktype, convection.mass_flux_up" in message
        assert "precip_conv," not in message
        assert "SimpleNamespace" in message
        assert record.CONTRACT_DOC in message

    def test_require_fields_passes_when_present(self):
        record.require_fields(precip_only(), record.REQUIRED_FIELDS,
                              consumer="x")

    def test_a_field_set_to_none_is_not_published(self):
        # jcm's structs use None for "not provided"
        # (ConvectionTendencies.precip_conv_snow); a consumer that read it
        # would fail on None exactly as on an absent field.
        conv = SimpleNamespace(precip_conv=jnp.zeros((NCOLS,)),
                               precip_conv_snow=None, ktype=None)
        assert record.missing_fields(conv, record.REQUIRED_FIELDS) == (
            "precip_conv_snow",)
        with pytest.raises(ValueError, match="convection.precip_conv_snow"):
            record.require_fields(conv, record.REQUIRED_FIELDS, consumer="x")
        assert not record.has_fields(conv, ("ktype",), consumer="c",
                                     fallback="f")

    def test_has_fields_is_silent_without_a_record(self, caplog):
        with caplog.at_level(logging.WARNING, logger=record.__name__):
            assert not record.has_fields(None, ("ktype",), consumer="c",
                                         fallback="f")
        assert caplog.records == []

    def test_has_fields_warns_once_per_consumer_and_record(self, caplog):
        with caplog.at_level(logging.WARNING, logger=record.__name__):
            for _ in range(3):
                assert not record.has_fields(precip_only(), ("ktype",),
                                             consumer="c", fallback="f")
            assert record.has_fields(ConvectionData.zeros((NCOLS,), 5),
                                     ("ktype",), consumer="c", fallback="f")
        assert len(caplog.records) == 1
        assert "convection.ktype" in caplog.text and "; f." in caplog.text


class TestFreeFunctionConsumers:
    """The consumers that are plain functions, driven directly."""

    def test_surface_split_reads_the_required_fields(self):
        from jcm.physics.surface.echam.surface_exchange_publisher import (
            surface_rain_and_snow)
        rain, snow = surface_rain_and_snow(None, precip_only(), NCOLS)
        np.testing.assert_allclose(np.asarray(rain), 1.5e-5)
        np.testing.assert_allclose(np.asarray(snow), 5.0e-6)

    def test_surface_split_refuses_a_record_without_the_snow_part(self):
        from jcm.physics.surface.echam.surface_exchange_publisher import (
            surface_rain_and_snow)
        conv = SimpleNamespace(precip_conv=jnp.ones((NCOLS,)))
        with pytest.raises(ValueError, match="precip_conv_snow"):
            surface_rain_and_snow(None, conv, NCOLS)

    def test_aerocom_split_reads_the_required_fields(self):
        from jcm.physics.diagnostics.aerocom_cloud import (
            convective_precipitation_split)
        rain, snow = convective_precipitation_split(
            precip_only(), (NCOLS,), jnp.float32)
        np.testing.assert_allclose(np.asarray(rain), 1.5e-5)
        np.testing.assert_allclose(np.asarray(snow), 5.0e-6)
        rain, snow = convective_precipitation_split(None, (NCOLS,),
                                                    jnp.float32)
        np.testing.assert_array_equal(np.asarray(rain), 0.0)

    def test_aerocom_split_refuses_a_record_without_them(self):
        from jcm.physics.diagnostics.aerocom_cloud import (
            convective_precipitation_split)
        with pytest.raises(ValueError, match="precip_conv"):
            convective_precipitation_split(SimpleNamespace(), (NCOLS,),
                                           jnp.float32)

    def test_radiation_reads_an_unclassified_scheme_as_non_convecting(
            self, caplog):
        from jcm.physics.radiation.radiation_types import (
            lagged_convection_type)
        with caplog.at_level(logging.WARNING, logger=record.__name__):
            ktype = lagged_convection_type({"convection": precip_only()},
                                           NCOLS)
        np.testing.assert_array_equal(np.asarray(ktype), 0)
        assert ktype.dtype == jnp.int32
        assert "Radiation" in caplog.text
