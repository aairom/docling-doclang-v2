"""Unit tests for DocumentProcessor with configurable options."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from converter import ConversionResult, DocumentProcessor
from options_config import ProcessingOptions


def _create_test_image(path: Path) -> Path:
    img = Image.new("RGB", (100, 100), color=(255, 255, 255))
    img.save(path)
    return path


def test_converter_initialization_with_options():
    opts = ProcessingOptions(
        model_id="ibm-granite/granite-docling-v2-500m",
        device="cpu",
        scale=2.5,
    )
    processor = DocumentProcessor(default_options=opts)
    assert processor.default_options.scale == 2.5
    assert processor.default_options.device == "cpu"


def test_convert_nonexistent_file():
    processor = DocumentProcessor()
    res = processor.convert_document("non_existent_file.pdf")
    assert res.success is False
    assert "File not found" in str(res.error_message)


def test_convert_unsupported_format():
    with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as tmp:
        tmp.write(b"dummy")
        tmp_path = Path(tmp.name)

    processor = DocumentProcessor()
    res = processor.convert_document(tmp_path)
    tmp_path.unlink()
    assert res.success is False
    assert "Unsupported format" in str(res.error_message)


def test_convert_invalid_option_validation():
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        _create_test_image(tmp_path)

    processor = DocumentProcessor()
    bad_opts = ProcessingOptions(scale=15.0)  # Invalid scale
    res = processor.convert_document(tmp_path, options=bad_opts)
    tmp_path.unlink()
    assert res.success is False
    assert "validation failed" in str(res.error_message).lower()


def test_convert_mock_execution_with_all_export_formats():
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        _create_test_image(tmp_path)

    opts = ProcessingOptions(
        model_id="ibm-granite/granite-docling-v2-500m",
        device="cpu",
        scale=2.0,
        export_formats=["md", "html", "dclx", "json"],
        validate_doclang=True,
    )
    processor = DocumentProcessor(output_base_dir="output", default_options=opts)

    mock_md = "# Processed Document\n\nContent"
    mock_html = "<!DOCTYPE html><html><body><h1>Processed</h1></body></html>"
    mock_dclx = "<document><page id=\"1\"><text><![CDATA[Processed]]></text></page></document>"

    with patch.object(
        processor,
        "_execute_docling_conversion",
        return_value=(mock_md, mock_html, mock_dclx, 1, {"title": "sample"}, "cpu"),
    ):
        res = processor.convert_document(tmp_path, options=opts)

    tmp_path.unlink()

    assert res.success is True
    assert res.num_pages >= 1
    assert res.markdown_content == mock_md
    assert res.saved_markdown_path is not None
    assert res.saved_html_path is not None
    assert res.saved_dclx_path is not None
    assert res.saved_json_path is not None
    assert res.doclang_validation is not None
    assert res.doclang_validation.get("is_valid_xml") is True


def test_compare_models_with_options():
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        _create_test_image(tmp_path)

    opts = ProcessingOptions(scale=1.5, num_threads=2)
    processor = DocumentProcessor(default_options=opts)

    with patch.object(
        processor,
        "_execute_docling_conversion",
        side_effect=[
            ("# 500M", "<p>500m</p>", None, 1, {"model": "500m"}, "cpu"),
            ("# 2B", "<p>2b</p>", None, 1, {"model": "2b"}, "cpu"),
        ],
    ):
        res_a, res_b = processor.compare_models(
            source_path=tmp_path,
            model_a_id="ibm-granite/granite-docling-v2-500m",
            model_b_id="ibm-granite/granite-docling-v2-2b",
            options=opts,
        )

    tmp_path.unlink()

    assert res_a.success is True
    assert res_b.success is True
    assert "500m" in res_a.model_id.lower()
    assert "2b" in res_b.model_id.lower()


def test_batch_convert_with_options():
    temp_files = []
    for i in range(2):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            _create_test_image(tmp_path)
            temp_files.append(tmp_path)

    opts = ProcessingOptions(scale=1.0, export_formats=["md", "json"])
    processor = DocumentProcessor(default_options=opts)

    with patch.object(
        processor,
        "_execute_docling_conversion",
        return_value=("# Batch Item", "<p>Batch</p>", None, 1, {"batch": True}, "cpu"),
    ):
        results = processor.batch_convert(temp_files, options=opts)

    for f in temp_files:
        f.unlink()

    assert len(results) == 2
    assert all(r.success for r in results)
