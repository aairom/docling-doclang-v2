"""Unit tests for DocumentProcessor and conversion pipeline."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from converter import ConversionResult, DocumentProcessor, clean_memory
from models import DEFAULT_MODEL_ID


@pytest.fixture
def temp_workspace():
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def sample_valid_image(temp_workspace):
    img_path = temp_workspace / "sample.png"
    img = Image.new("RGB", (200, 100), color=(255, 255, 255))
    img.save(img_path)
    return img_path


def test_clean_memory():
    # Should run safely without error
    clean_memory()


def test_convert_nonexistent_file(temp_workspace):
    processor = DocumentProcessor(output_base_dir=temp_workspace / "out")
    non_existent = temp_workspace / "not_found.pdf"

    res = processor.convert_document(non_existent)
    assert isinstance(res, ConversionResult)
    assert res.success is False
    assert "File not found" in res.error_message


def test_convert_unsupported_extension(temp_workspace):
    processor = DocumentProcessor(output_base_dir=temp_workspace / "out")
    bad_file = temp_workspace / "document.xyz"
    bad_file.write_text("dummy text")

    res = processor.convert_document(bad_file)
    assert res.success is False
    assert "Unsupported format" in res.error_message


def test_convert_valid_image_document(temp_workspace, sample_valid_image):
    processor = DocumentProcessor(output_base_dir=temp_workspace / "out")

    mock_md = "# Processed Document\n\nSample content parsed successfully."
    with patch.object(
        processor,
        "_execute_docling_conversion",
        return_value=(mock_md, "<doc>sample</doc>", 1, {"title": "sample"}, "cpu"),
    ):
        res = processor.convert_document(
            source_path=sample_valid_image,
            model_id=DEFAULT_MODEL_ID,
            device="cpu",
            save_output=True,
        )

    assert res.success is True
    assert res.file_name == "sample.png"
    assert res.model_id == DEFAULT_MODEL_ID
    assert res.duration_seconds >= 0.0
    assert len(res.markdown_content) > 0
    assert res.saved_markdown_path is not None
    assert Path(res.saved_markdown_path).exists()
    assert Path(res.saved_json_path).exists()


def test_convert_mps_fallback_to_cpu(temp_workspace, sample_valid_image):
    processor = DocumentProcessor(output_base_dir=temp_workspace / "out")

    mock_md = "# Fallback Document\n\nProcessed with CPU fallback."
    mock_meta = {"title": "sample", "device": "cpu"}

    # Simulate MPS raising AcceleratorDeviceNotAvailableError, then CPU succeeding
    call_count = 0

    def mock_exec(src, model_spec, dev, dtype, progress_cb):
        nonlocal call_count
        call_count += 1
        if dev == "mps":
            from docling.exceptions import AcceleratorDeviceNotAvailableError
            raise AcceleratorDeviceNotAvailableError(
                "MPS is not supported by this model. Supported devices: ['cpu', 'cuda', 'xpu']"
            )
        return mock_md, None, 1, mock_meta, "cpu"

    with patch.object(processor, "_execute_docling_conversion", side_effect=mock_exec):
        res = processor.convert_document(
            source_path=sample_valid_image,
            model_id=DEFAULT_MODEL_ID,
            device="mps",
            save_output=True,
        )

    assert res.success is True
    assert res.device_used == "cpu"
    assert call_count == 2
    assert res.markdown_content == mock_md


def test_compare_models(temp_workspace, sample_valid_image):
    processor = DocumentProcessor(output_base_dir=temp_workspace / "out")

    mock_md_a = "# Model A Output\n\nContent A."
    mock_md_b = "# Model B Output\n\nContent B with more detail."

    with patch.object(
        processor,
        "_execute_docling_conversion",
        side_effect=[
            (mock_md_a, None, 1, {"title": "sample"}, "cpu"),
            (mock_md_b, None, 1, {"title": "sample"}, "cpu"),
        ],
    ):
        res_a, res_b = processor.compare_models(
            source_path=sample_valid_image,
            model_a_id="ibm-granite/granite-docling-v2-500m",
            model_b_id="ibm-granite/granite-docling-v2-2b",
            device="cpu",
        )

    assert res_a.success is True
    assert res_b.success is True
    assert res_a.model_id == "ibm-granite/granite-docling-v2-500m"
    assert res_b.model_id == "ibm-granite/granite-docling-v2-2b"
    assert res_a.markdown_content == mock_md_a
    assert res_b.markdown_content == mock_md_b


def test_batch_convert(temp_workspace, sample_valid_image):
    processor = DocumentProcessor(output_base_dir=temp_workspace / "out")
    img2 = temp_workspace / "sample2.png"
    img = Image.new("RGB", (150, 150), color=(128, 128, 128))
    img.save(img2)

    mock_md = "# Processed Document\n\nMock markdown."
    with patch.object(
        processor,
        "_execute_docling_conversion",
        return_value=(mock_md, None, 1, {"title": "batch"}, "cpu"),
    ):
        results = processor.batch_convert(
            file_paths=[sample_valid_image, img2],
            model_id=DEFAULT_MODEL_ID,
            device="cpu",
        )

    assert len(results) == 2
    assert all(r.success for r in results)
