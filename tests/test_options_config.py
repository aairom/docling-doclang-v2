"""Unit tests for ProcessingOptions, Option Registry, and Validation Logic."""

import pytest
from options_config import (
    OPTIONS_REGISTRY,
    OptionDefinition,
    ProcessingOptions,
    generate_options_reference_html,
    parse_page_range,
    validate_processing_options,
)
from system_info import HardwareSpecs


def test_default_options():
    opts = ProcessingOptions()
    assert opts.model_id == "ibm-granite/granite-docling-v2-500m"
    assert opts.device == "auto"
    assert opts.scale == 2.0
    assert opts.do_table_structure is True
    assert opts.do_formula_enrichment is True
    assert "md" in opts.export_formats
    assert "html" in opts.export_formats
    assert "dclx" in opts.export_formats
    assert "json" in opts.export_formats


def test_options_serialization():
    opts = ProcessingOptions(
        model_id="ibm-granite/granite-docling-v2-2b",
        device="cuda",
        scale=3.0,
        num_threads=8,
    )
    d = opts.to_dict()
    assert d["model_id"] == "ibm-granite/granite-docling-v2-2b"
    assert d["scale"] == 3.0
    assert d["num_threads"] == 8

    reloaded = ProcessingOptions.from_dict(d)
    assert reloaded.model_id == opts.model_id
    assert reloaded.scale == opts.scale
    assert reloaded.num_threads == opts.num_threads


def test_page_range_parser():
    assert parse_page_range("") == []
    assert parse_page_range("1-3,5,8-10") == [1, 2, 3, 5, 8, 9, 10]
    assert parse_page_range("1,2,3") == [1, 2, 3]
    assert parse_page_range("1-5", total_pages=3) == [1, 2, 3]


def test_validate_options_valid():
    opts = ProcessingOptions(
        model_id="ibm-granite/granite-docling-v2-500m",
        device="cpu",
        scale=2.0,
        page_range="1-2",
        export_formats=["md", "html", "json"],
    )
    report = validate_processing_options(opts)
    assert report.is_valid is True
    assert len(report.errors) == 0


def test_validate_options_invalid_device():
    opts = ProcessingOptions(device="non_existent_gpu")
    report = validate_processing_options(opts)
    assert report.is_valid is False
    assert any("Invalid device" in e for e in report.errors)


def test_validate_options_invalid_scale():
    opts = ProcessingOptions(scale=10.0)
    report = validate_processing_options(opts)
    assert report.is_valid is False
    assert any("Scale multiplier" in e for e in report.errors)


def test_validate_options_invalid_threads():
    opts = ProcessingOptions(num_threads=-1)
    report = validate_processing_options(opts)
    assert report.is_valid is False
    assert any("thread count" in e for e in report.errors)


def test_options_registry_completeness():
    assert len(OPTIONS_REGISTRY) >= 12
    names = [o.name for o in OPTIONS_REGISTRY]
    assert "model_id" in names
    assert "device" in names
    assert "scale" in names
    assert "do_table_structure" in names
    assert "do_formula_enrichment" in names
    assert "export_formats" in names


def test_generate_options_reference_html():
    html = generate_options_reference_html()
    assert "<!DOCTYPE html>" in html
    assert "IBM Granite Docling V2 — Complete Options Reference Guide" in html
    assert "scale" in html
    assert "export_formats" in html
    assert "density_router" in html
