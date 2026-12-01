"""Unit tests for Granite model registry and specifications."""

from models import (
    DEFAULT_MODEL_ID,
    MODEL_REGISTRY,
    GraniteModelSpec,
    get_available_models,
    get_model_spec,
)


def test_model_registry_contents():
    models = get_available_models()
    assert len(models) >= 3

    model_ids = [m.model_id for m in models]
    assert "ibm-granite/granite-docling-v2-500m" in model_ids
    assert "ibm-granite/granite-docling-v2-2b" in model_ids
    assert "ibm-granite/granite-docling-258m" in model_ids


def test_get_model_spec():
    spec_500m = get_model_spec("ibm-granite/granite-docling-v2-500m")
    assert isinstance(spec_500m, GraniteModelSpec)
    assert "500M" in spec_500m.parameter_count
    assert spec_500m.estimated_ram_gb < 3.0

    spec_2b = get_model_spec("ibm-granite/granite-docling-v2-2b")
    assert isinstance(spec_2b, GraniteModelSpec)
    assert "2B" in spec_2b.display_name or "2.5B" in spec_2b.parameter_count
    assert spec_2b.estimated_ram_gb > spec_500m.estimated_ram_gb


def test_get_model_spec_fuzzy():
    # Fuzzy match by short identifier
    spec_2b = get_model_spec("2b")
    assert spec_2b.model_id == "ibm-granite/granite-docling-v2-2b"

    spec_500m = get_model_spec("500m")
    assert spec_500m.model_id == "ibm-granite/granite-docling-v2-500m"

    # Unknown fallback
    spec_fallback = get_model_spec("non-existent-model")
    assert spec_fallback.model_id == DEFAULT_MODEL_ID
