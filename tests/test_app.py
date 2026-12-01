"""Unit tests for Streamlit application components and helper functions."""

from unittest.mock import patch

from app import get_hardware_specs
from system_info import HardwareSpecs


def test_app_get_hardware_specs():
    specs = get_hardware_specs()
    assert isinstance(specs, HardwareSpecs)
    assert specs.ram_total_gb > 0
