"""Model definitions and registry for IBM Granite Docling vision-language models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class GraniteModelSpec:
    """Specification of an IBM Granite Docling model."""

    model_id: str
    display_name: str
    version: str
    parameter_count: str
    huggingface_repo_id: str
    mlx_repo_id: Optional[str]
    docling_preset: Optional[str]
    description: str
    estimated_ram_gb: float
    recommended_min_ram_gb: float
    accuracy_tier: str  # "Balanced", "Highest", "Fastest"
    speed_tier: str  # "Fast", "Ultra Fast", "Standard"


# Registry of supported Granite models
MODEL_REGISTRY: Dict[str, GraniteModelSpec] = {
    "ibm-granite/granite-docling-v2-500m": GraniteModelSpec(
        model_id="ibm-granite/granite-docling-v2-500m",
        display_name="IBM Granite Docling V2 (500M) — High Speed & Efficiency",
        version="v2",
        parameter_count="500M (0.54B)",
        huggingface_repo_id="ibm-granite/granite-docling-v2-500m",
        mlx_repo_id="ibm-granite/granite-docling-v2-500m-mlx",
        docling_preset="granite_docling_v2_500m",
        description="Ultra-fast compact VLM capable of up to 18.5 pages/s with density router for complex layouts.",
        estimated_ram_gb=1.8,
        recommended_min_ram_gb=4.0,
        accuracy_tier="High (94.9% DLN)",
        speed_tier="Ultra Fast",
    ),
    "ibm-granite/granite-docling-v2-2b": GraniteModelSpec(
        model_id="ibm-granite/granite-docling-v2-2b",
        display_name="IBM Granite Docling V2 (2B) — Maximum Accuracy",
        version="v2",
        parameter_count="2.5B",
        huggingface_repo_id="ibm-granite/granite-docling-v2-2b",
        mlx_repo_id="ibm-granite/granite-docling-v2-2b-mlx",
        docling_preset="granite_docling_v2_2b",
        description="Flagship accuracy model for intricate documents, nested tables, formulas, and multilingual texts.",
        estimated_ram_gb=5.5,
        recommended_min_ram_gb=8.0,
        accuracy_tier="Highest (96.5% DLN)",
        speed_tier="Standard",
    ),
    "ibm-granite/granite-docling-258m": GraniteModelSpec(
        model_id="ibm-granite/granite-docling-258m",
        display_name="IBM Granite Docling V1 (258M) — Legacy Lightweight",
        version="v1",
        parameter_count="258M",
        huggingface_repo_id="ibm-granite/granite-docling-258M",
        mlx_repo_id="ibm-granite/granite-docling-258M-mlx",
        docling_preset="granite_docling",
        description="Original ultra-lightweight VLM for resource-constrained edge devices and low-spec systems.",
        estimated_ram_gb=1.0,
        recommended_min_ram_gb=3.0,
        accuracy_tier="Balanced",
        speed_tier="Fast",
    ),
}

DEFAULT_MODEL_ID = "ibm-granite/granite-docling-v2-500m"


def get_available_models() -> List[GraniteModelSpec]:
    """Returns list of all registered models."""
    return list(MODEL_REGISTRY.values())


def get_model_spec(model_id: str) -> GraniteModelSpec:
    """Retrieves spec for model ID with graceful fallback."""
    if model_id in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_id]
    # Check by short name or partial match
    for k, v in MODEL_REGISTRY.items():
        if model_id.lower() in k.lower():
            return v
    # Fallback to default
    return MODEL_REGISTRY[DEFAULT_MODEL_ID]
