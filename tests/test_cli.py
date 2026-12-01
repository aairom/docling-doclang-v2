"""Unit tests for the CLI interface."""

import tempfile
from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner
from PIL import Image

from cli import main
from converter import ConversionResult


def _make_dummy_image(path: Path) -> None:
    img = Image.new("RGB", (100, 100), color=(200, 200, 200))
    img.save(path)


def test_cli_doctor():
    runner = CliRunner()
    result = runner.invoke(main, ["doctor"])
    assert result.exit_code == 0
    assert "System Hardware Profile" in result.output
    assert "Granite Docling Model Compatibility" in result.output


def test_cli_convert():
    runner = CliRunner()
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        _make_dummy_image(tmp_path)

    try:
        with tempfile.TemporaryDirectory() as out_dir:
            mock_res = ConversionResult(
                success=True,
                source_file=str(tmp_path),
                file_name=tmp_path.name,
                model_id="ibm-granite/granite-docling-v2-500m",
                model_name="IBM Granite Docling V2 (500M)",
                device_used="cpu",
                num_pages=1,
                markdown_content="# Converted Content",
                doctags_content=None,
                json_metadata={},
                output_dir=out_dir,
                saved_markdown_path=f"{out_dir}/sample.md",
                saved_json_path=f"{out_dir}/meta.json",
                duration_seconds=1.2,
                ram_usage_mb=120.0,
            )
            with patch("cli.DocumentProcessor.convert_document", return_value=mock_res):
                result = runner.invoke(
                    main,
                    ["convert", str(tmp_path), "--output-dir", out_dir, "--device", "cpu"],
                )
                assert result.exit_code == 0
                assert "Conversion Successful" in result.output
    finally:
        tmp_path.unlink(missing_ok=True)


def test_cli_compare():
    runner = CliRunner()
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        _make_dummy_image(tmp_path)

    try:
        with tempfile.TemporaryDirectory() as out_dir:
            res_a = ConversionResult(
                success=True,
                source_file=str(tmp_path),
                file_name=tmp_path.name,
                model_id="ibm-granite/granite-docling-v2-500m",
                model_name="IBM Granite Docling V2 (500M)",
                device_used="cpu",
                num_pages=1,
                markdown_content="# Content A",
                doctags_content=None,
                json_metadata={},
                output_dir=out_dir,
                saved_markdown_path=f"{out_dir}/a.md",
                saved_json_path=f"{out_dir}/a.json",
                duration_seconds=1.0,
                ram_usage_mb=100.0,
            )
            res_b = ConversionResult(
                success=True,
                source_file=str(tmp_path),
                file_name=tmp_path.name,
                model_id="ibm-granite/granite-docling-v2-2b",
                model_name="IBM Granite Docling V2 (2B)",
                device_used="cpu",
                num_pages=1,
                markdown_content="# Content B",
                doctags_content=None,
                json_metadata={},
                output_dir=out_dir,
                saved_markdown_path=f"{out_dir}/b.md",
                saved_json_path=f"{out_dir}/b.json",
                duration_seconds=2.5,
                ram_usage_mb=250.0,
            )
            with patch("cli.DocumentProcessor.compare_models", return_value=(res_a, res_b)):
                result = runner.invoke(
                    main,
                    ["compare", str(tmp_path), "--output-dir", out_dir, "--device", "cpu"],
                )
                assert result.exit_code == 0
                assert "Comparison" in result.output
    finally:
        tmp_path.unlink(missing_ok=True)
