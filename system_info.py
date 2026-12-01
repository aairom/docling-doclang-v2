"""System capability and hardware diagnostics engine for Docling & Granite VLMs.

Detects available CPU, system RAM, Apple Silicon (MPS), NVIDIA CUDA GPUs,
Intel XPUs, and estimates model memory suitability for local inference.
"""

from __future__ import annotations

import os
import platform
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import psutil


@dataclass
class HardwareSpecs:
    """Snapshot of system hardware capabilities."""

    platform_name: str
    os_version: str
    machine_arch: str
    cpu_count_physical: int
    cpu_count_logical: int
    ram_total_gb: float
    ram_available_gb: float
    has_cuda: bool
    cuda_device_name: Optional[str]
    cuda_vram_gb: Optional[float]
    has_mps: bool
    mps_unified_memory_gb: Optional[float]
    has_xpu: bool
    xpu_device_name: Optional[str]
    recommended_device: str
    recommended_dtype: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_system_specs() -> HardwareSpecs:
    """Inspects host machine and returns structured HardwareSpecs."""
    plat = platform.system()
    os_ver = platform.release()
    arch = platform.machine()
    cpu_phys = psutil.cpu_count(logical=False) or 1
    cpu_log = psutil.cpu_count(logical=True) or cpu_phys

    vmem = psutil.virtual_memory()
    ram_total_gb = round(vmem.total / (1024**3), 2)
    ram_avail_gb = round(vmem.available / (1024**3), 2)

    has_cuda = False
    cuda_name = None
    cuda_vram = None

    has_mps = False
    mps_memory = None

    has_xpu = False
    xpu_name = None

    # Check PyTorch acceleration if installed
    try:
        import torch

        if torch.cuda.is_available():
            has_cuda = True
            cuda_name = torch.cuda.get_device_name(0)
            cuda_vram = round(
                torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
            )
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            has_xpu = True
            xpu_name = getattr(torch.xpu, "get_device_name", lambda: "Intel XPU")()
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            has_mps = True
            mps_memory = ram_total_gb  # Apple Silicon Unified Memory
    except ImportError:
        pass

    # Determine recommended device and precision
    if has_cuda:
        rec_device = "cuda"
        rec_dtype = "bfloat16" if ram_total_gb >= 16 else "float16"
    elif has_xpu:
        rec_device = "xpu"
        rec_dtype = "bfloat16"
    elif has_mps:
        # Note: Auto-detection uses "auto" so Docling automatically selects the
        # best supported accelerator or cleanly falls back to CPU if a model
        # (e.g. HuggingFace Transformers VLM without MLX) does not support MPS.
        rec_device = "auto"
        rec_dtype = "bfloat16"
    else:
        rec_device = "cpu"
        rec_dtype = "float32"

    return HardwareSpecs(
        platform_name=plat,
        os_version=os_ver,
        machine_arch=arch,
        cpu_count_physical=cpu_phys,
        cpu_count_logical=cpu_log,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_avail_gb,
        has_cuda=has_cuda,
        cuda_device_name=cuda_name,
        cuda_vram_gb=cuda_vram,
        has_mps=has_mps,
        mps_unified_memory_gb=mps_memory,
        has_xpu=has_xpu,
        xpu_device_name=xpu_name,
        recommended_device=rec_device,
        recommended_dtype=rec_dtype,
    )


@dataclass
class CompatibilityAssessment:
    """Assessment of model suitability on current hardware."""

    model_id: str
    model_name: str
    estimated_ram_required_gb: float
    recommended_min_ram_gb: float
    is_compatible: bool
    status: str  # "optimal", "warning", "incompatible"
    message: str
    recommended_device: str
    recommended_batch_size: int


def assess_model_compatibility(
    model_id: str, specs: Optional[HardwareSpecs] = None
) -> CompatibilityAssessment:
    """Evaluates whether a Granite Docling model can run comfortably on this system."""
    if specs is None:
        specs = get_system_specs()

    normalized_id = model_id.lower()
    if "2b" in normalized_id:
        model_name = "IBM Granite Docling V2 (2B Parameters)"
        req_ram = 5.5
        min_ram = 8.0
    elif "258m" in normalized_id:
        model_name = "IBM Granite Docling (258M Parameters)"
        req_ram = 1.0
        min_ram = 4.0
    else:
        # Default: 500M model
        model_name = "IBM Granite Docling V2 (500M Parameters)"
        req_ram = 1.8
        min_ram = 4.0

    # Effective available memory for acceleration
    if specs.has_cuda and specs.cuda_vram_gb:
        effective_vram = specs.cuda_vram_gb
        if effective_vram >= req_ram * 1.2:
            status = "optimal"
            msg = f"NVIDIA GPU ({specs.cuda_device_name}) has {effective_vram} GB VRAM, fully optimal for {model_name}."
            is_compat = True
            batch_sz = 4 if effective_vram >= req_ram * 2.5 else 1
        elif effective_vram >= req_ram:
            status = "warning"
            msg = f"NVIDIA GPU has {effective_vram} GB VRAM. Model fits but large batches may exceed memory."
            is_compat = True
            batch_sz = 1
        else:
            status = "warning"
            msg = f"VRAM ({effective_vram} GB) is tight for {model_name}. System will fallback or page to RAM ({specs.ram_available_gb} GB avail)."
            is_compat = specs.ram_available_gb >= req_ram
            batch_sz = 1
    elif specs.has_xpu:
        status = "optimal"
        msg = f"Intel XPU ({specs.xpu_device_name or 'Active'}) with {specs.ram_available_gb} GB available RAM."
        is_compat = True
        batch_sz = 2 if specs.ram_available_gb >= req_ram * 2 else 1
    elif specs.has_mps:
        if specs.ram_available_gb >= req_ram:
            status = "optimal"
            msg = f"Apple Silicon Unified Memory ({specs.ram_total_gb} GB total, {specs.ram_available_gb} GB free). Uses MLX/MPS when available, with automatic CPU fallback."
            is_compat = True
            batch_sz = 2 if specs.ram_available_gb >= req_ram * 2 else 1
        else:
            status = "warning"
            msg = f"Available Unified Memory ({specs.ram_available_gb} GB) is low. Close background apps before processing."
            is_compat = specs.ram_total_gb >= min_ram
            batch_sz = 1
    else:
        # CPU only
        if specs.ram_available_gb >= req_ram * 1.5:
            status = "optimal"
            msg = f"CPU mode with {specs.ram_available_gb} GB available RAM. Execution is supported via multi-threading."
            is_compat = True
            batch_sz = 1
        elif specs.ram_total_gb >= min_ram:
            status = "warning"
            msg = f"RAM is sufficient ({specs.ram_total_gb} GB total), but CPU inference may be slower."
            is_compat = True
            batch_sz = 1
        else:
            status = "incompatible"
            msg = f"Total system RAM ({specs.ram_total_gb} GB) is below recommended minimum ({min_ram} GB) for {model_name}."
            is_compat = False
            batch_sz = 1

    return CompatibilityAssessment(
        model_id=model_id,
        model_name=model_name,
        estimated_ram_required_gb=req_ram,
        recommended_min_ram_gb=min_ram,
        is_compatible=is_compat,
        status=status,
        message=msg,
        recommended_device=specs.recommended_device,
        recommended_batch_size=batch_sz,
    )


class ResourceTracker:
    """Context manager for tracking conversion execution time, CPU and memory deltas."""

    def __init__(self) -> None:
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.duration_seconds: float = 0.0
        self.start_ram_mb: float = 0.0
        self.end_ram_mb: float = 0.0
        self.peak_ram_mb: float = 0.0
        self.cuda_peak_vram_mb: Optional[float] = None
        self._process = psutil.Process(os.getpid())

    def __enter__(self) -> ResourceTracker:
        self.start_time = time.perf_counter()
        self.start_ram_mb = self._process.memory_info().rss / (1024 * 1024)

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass

        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.end_time = time.perf_counter()
        self.duration_seconds = round(self.end_time - self.start_time, 3)
        self.end_ram_mb = self._process.memory_info().rss / (1024 * 1024)
        self.peak_ram_mb = max(self.start_ram_mb, self.end_ram_mb)

        try:
            import torch

            if torch.cuda.is_available():
                self.cuda_peak_vram_mb = round(
                    torch.cuda.max_memory_allocated() / (1024 * 1024), 2
                )
        except ImportError:
            pass

    def get_summary(self) -> Dict[str, Any]:
        """Returns structured dictionary of resource telemetry."""
        data: Dict[str, Any] = {
            "duration_seconds": self.duration_seconds,
            "ram_used_mb": round(self.end_ram_mb, 2),
            "ram_delta_mb": round(self.end_ram_mb - self.start_ram_mb, 2),
        }
        if self.cuda_peak_vram_mb is not None:
            data["cuda_peak_vram_mb"] = self.cuda_peak_vram_mb
        return data
