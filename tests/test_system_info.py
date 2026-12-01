"""Unit tests for system hardware diagnostics and model compatibility analyzer."""

from unittest.mock import MagicMock, patch

from system_info import (
    CompatibilityAssessment,
    HardwareSpecs,
    ResourceTracker,
    assess_model_compatibility,
    get_system_specs,
)


def test_get_system_specs():
    specs = get_system_specs()
    assert isinstance(specs, HardwareSpecs)
    assert specs.ram_total_gb > 0
    assert specs.cpu_count_logical >= 1
    assert specs.recommended_device in {"auto", "cuda", "xpu", "mps", "cpu"}
    assert specs.recommended_dtype in {"bfloat16", "float16", "float32"}

    data_dict = specs.to_dict()
    assert "platform_name" in data_dict
    assert "ram_total_gb" in data_dict
    assert "has_xpu" in data_dict


def test_assess_model_compatibility_cpu():
    mock_specs = HardwareSpecs(
        platform_name="Linux",
        os_version="5.15",
        machine_arch="x86_64",
        cpu_count_physical=4,
        cpu_count_logical=8,
        ram_total_gb=16.0,
        ram_available_gb=10.0,
        has_cuda=False,
        cuda_device_name=None,
        cuda_vram_gb=None,
        has_mps=False,
        mps_unified_memory_gb=None,
        has_xpu=False,
        xpu_device_name=None,
        recommended_device="cpu",
        recommended_dtype="float32",
    )

    assessment_500m = assess_model_compatibility(
        "ibm-granite/granite-docling-v2-500m", mock_specs
    )
    assert isinstance(assessment_500m, CompatibilityAssessment)
    assert assessment_500m.is_compatible is True
    assert assessment_500m.status == "optimal"

    assessment_2b = assess_model_compatibility(
        "ibm-granite/granite-docling-v2-2b", mock_specs
    )
    assert assessment_2b.is_compatible is True


def test_assess_model_compatibility_low_ram():
    mock_specs = HardwareSpecs(
        platform_name="Linux",
        os_version="5.15",
        machine_arch="x86_64",
        cpu_count_physical=2,
        cpu_count_logical=2,
        ram_total_gb=2.0,
        ram_available_gb=0.8,
        has_cuda=False,
        cuda_device_name=None,
        cuda_vram_gb=None,
        has_mps=False,
        mps_unified_memory_gb=None,
        has_xpu=False,
        xpu_device_name=None,
        recommended_device="cpu",
        recommended_dtype="float32",
    )

    assessment_2b = assess_model_compatibility(
        "ibm-granite/granite-docling-v2-2b", mock_specs
    )
    assert assessment_2b.is_compatible is False
    assert assessment_2b.status == "incompatible"


def test_assess_model_compatibility_cuda():
    mock_specs = HardwareSpecs(
        platform_name="Linux",
        os_version="5.15",
        machine_arch="x86_64",
        cpu_count_physical=8,
        cpu_count_logical=16,
        ram_total_gb=32.0,
        ram_available_gb=24.0,
        has_cuda=True,
        cuda_device_name="NVIDIA RTX 4090",
        cuda_vram_gb=24.0,
        has_mps=False,
        mps_unified_memory_gb=None,
        has_xpu=False,
        xpu_device_name=None,
        recommended_device="cuda",
        recommended_dtype="bfloat16",
    )

    assessment_2b = assess_model_compatibility(
        "ibm-granite/granite-docling-v2-2b", mock_specs
    )
    assert assessment_2b.is_compatible is True
    assert assessment_2b.status == "optimal"
    assert assessment_2b.recommended_batch_size >= 2


def test_assess_model_compatibility_mps():
    mock_specs = HardwareSpecs(
        platform_name="Darwin",
        os_version="23.0",
        machine_arch="arm64",
        cpu_count_physical=10,
        cpu_count_logical=10,
        ram_total_gb=36.0,
        ram_available_gb=20.0,
        has_cuda=False,
        cuda_device_name=None,
        cuda_vram_gb=None,
        has_mps=True,
        mps_unified_memory_gb=36.0,
        has_xpu=False,
        xpu_device_name=None,
        recommended_device="auto",
        recommended_dtype="bfloat16",
    )

    assessment_500m = assess_model_compatibility(
        "ibm-granite/granite-docling-v2-500m", mock_specs
    )
    assert assessment_500m.is_compatible is True
    assert assessment_500m.status == "optimal"


def test_assess_model_compatibility_xpu():
    mock_specs = HardwareSpecs(
        platform_name="Linux",
        os_version="6.5",
        machine_arch="x86_64",
        cpu_count_physical=16,
        cpu_count_logical=32,
        ram_total_gb=64.0,
        ram_available_gb=48.0,
        has_cuda=False,
        cuda_device_name=None,
        cuda_vram_gb=None,
        has_mps=False,
        mps_unified_memory_gb=None,
        has_xpu=True,
        xpu_device_name="Intel Data Center GPU Max 1100",
        recommended_device="xpu",
        recommended_dtype="bfloat16",
    )

    assessment_2b = assess_model_compatibility(
        "ibm-granite/granite-docling-v2-2b", mock_specs
    )
    assert assessment_2b.is_compatible is True
    assert assessment_2b.status == "optimal"


def test_resource_tracker():
    with ResourceTracker() as tracker:
        total = sum(i * i for i in range(100000))
        assert total > 0

    summary = tracker.get_summary()
    assert "duration_seconds" in summary
    assert "ram_used_mb" in summary
    assert summary["duration_seconds"] >= 0.0
