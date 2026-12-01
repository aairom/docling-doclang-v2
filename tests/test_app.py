"""Unit tests for Streamlit app session state and UI components."""

from unittest.mock import MagicMock, patch

import pytest
from app import get_hardware_specs, init_session_state
from system_info import HardwareSpecs


def test_app_get_hardware_specs():
    specs = get_hardware_specs()
    assert isinstance(specs, HardwareSpecs)
    assert specs.ram_total_gb > 0.0


def test_app_init_session_state():
    mock_session_state = {}
    with patch("streamlit.session_state", mock_session_state):
        init_session_state()
        assert "single_result" in mock_session_state
        assert "single_file_name" in mock_session_state
        assert "compare_result_500m" in mock_session_state
        assert "batch_results" in mock_session_state
        assert "conversion_history" in mock_session_state
        assert isinstance(mock_session_state["conversion_history"], list)
