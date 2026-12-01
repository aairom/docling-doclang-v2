"""Unit tests for CLI commands including options and flags."""

import tempfile
from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner
from PIL import Image

from cli import main
from converter import ConversionResult


def _create_test_image(path: Path) -> Path:
    img = Image.new("RGB", (100, 100), color=(255, 255, 255))
    img.save(path)
    return path


def test_cli_doctor():
    runner = CliRunner()
    result = runner.invoke(main, ["doctor"])
    assert result.exit_code == 0
    assert "System Hardware Profile" in result.output
    assert "Granite Docling Model Compatibility" in result.output


def test_cli_options():
    runner = CliRunner()
    result = runner.invoke(main, ["options"])
    assert result.exit_code == 0
    assert "Options & Parameters Inventory" in result.output
    assert "scale" in result.output
    assert "export_formats" in result.output


def test_cli_options_html():
    runner = CliRunner()
    result = runner.invoke(main, ["options", "--html"])
    assert result.exit_code == 0
    assert "Generated HTML reference" in result.output
    assert Path("Docs/OptionsReference.html").exists()


def test_cli_convert_help():
    runner = CliRunner()
    result = runner.invoke(main, ["convert", "--help"])
    assert result.exit_code == 0
    assert "--scale" in result.output
    assert "--tables" in result.output
    assert "--formulas" in result.output
    assert "--export" in result.output
    assert "--validate-doclang" in result.output


def test_cli_convert_mock_file():
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        _create_test_image(tmp_path)

    runner = CliRunner()
    mock_res = ConversionResult(
        success=True,
        source_file=str(tmp_path),
        file_name=tmp_path.name,
        model_id="ibm-granite/granite-docling-v2-500m",
        model_name="IBM Granite Docling V2 (500M)",
        device_used="cpu",
        num_pages=1,
        markdown_content="# Converted Content",
        html_content="<p>Converted</p>",
        doctags_content=None,
        dclx_content=None,
        json_metadata={},
        output_dir="output/mock_dir",
        saved_markdown_path="output/mock_dir/sample.md",
        saved_html_path="output/mock_dir/sample.html",
        saved_dclx_path=None,
        saved_json_path="output/mock_dir/metadata.json",
        duration_seconds=1.2,
        ram_usage_mb=120.0,
        doclang_validation={"is_valid": True},
    )

    with patch("cli.DocumentProcessor.convert_document", return_value=mock_res):
        result = runner.invoke(
            main,
            [
                "convert",
                str(tmp_path),
                "--model",
                "500m",
                "--device",
                "cpu",
                "--scale",
                "2.0",
                "--export",
                "md,html,dclx,json",
            ],
        )

    tmp_path.unlink()
    assert result.exit_code == 0
    assert "Conversion Successful" in result.output


def test_cli_compare_mock_file():
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        _create_test_image(tmp_path)

    runner = CliRunner()
    res_a = ConversionResult(
        success=True,
        source_file=str(tmp_path),
        file_name=tmp_path.name,
        model_id="ibm-granite/granite-docling-v2-500m",
        model_name="IBM Granite Docling V2 (500M)",
        device_used="cpu",
        num_pages=1,
        markdown_content="# Content A",
        html_content=None,
        doctags_content=None,
        dclx_content=None,
        json_metadata={},
        output_dir="output/compare_a",
        saved_markdown_path="output/compare_a/a.md",
        saved_html_path=None,
        saved_dclx_path=None,
        saved_json_path="output/compare_a/metadata.json",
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
        html_content=None,
        doctags_content=None,
        dclx_content=None,
        json_metadata={},
        output_dir="output/compare_b",
        saved_markdown_path="output/compare_b/b.md",
        saved_html_path=None,
        saved_dclx_path=None,
        saved_json_path="output/compare_b/metadata.json",
        duration_seconds=2.5,
        ram_usage_mb=250.0,
    )

    with patch("cli.DocumentProcessor.compare_models", return_value=(res_a, res_b)):
        result = runner.invoke(main, ["compare", str(tmp_path), "--device", "cpu"])

    tmp_path.unlink()
    assert result.exit_code == 0
    assert "Comparison: 500M vs 2B" in result.output
