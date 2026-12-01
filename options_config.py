"""Configuration options, parameter specs, validation logic, and options inventory for IBM Granite Docling V2."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

from system_info import HardwareSpecs, get_system_specs


class ExportFormat(str, Enum):
    """Supported export and download file formats."""

    MARKDOWN = "md"
    HTML = "html"
    DCLX = "dclx"  # DocTags / DocLang XML tokens
    JSON = "json"
    DOCTAGS = "doctags"
    CSV = "csv"


class ProcessingMode(str, Enum):
    """Processing and accuracy mode configurations."""

    AUTO = "auto"
    VLM = "vlm"  # Vision Language Model pipeline (Granite VLM)
    OCR = "ocr"  # Fallback traditional OCR / Hybrid pipeline
    FAST = "fast"  # High-throughput mode with reduced post-processing


class ImageResolutionScale(float, Enum):
    """Image render resolution scale multipliers."""

    LOW = 1.0  # 72 dpi
    STANDARD = 1.5  # ~110 dpi
    HIGH = 2.0  # ~144 dpi
    ULTRA = 3.0  # ~216 dpi


class QuantizationType(str, Enum):
    """Quantization and precision modes."""

    AUTO = "auto"
    FLOAT32 = "float32"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    INT8 = "int8"
    INT4 = "int4"


@dataclass
class OptionDefinition:
    """Metadata describing a configurable parameter or option."""

    name: str
    cli_flag: str
    category: str
    data_type: str
    default_value: Any
    allowed_values: Optional[List[Any]]
    description: str
    docling_mapping: str
    impact: str
    example: str


@dataclass
class ProcessingOptions:
    """Complete options specification for Docling IBM Granite V2 conversion."""

    # Model & Pipeline configuration
    model_id: str = "ibm-granite/granite-docling-v2-500m"
    device: str = "auto"  # auto, cuda, mps, xpu, cpu
    torch_dtype: str = "auto"  # auto, float32, float16, bfloat16
    quantization: str = "auto"  # auto, float16, bfloat16, int8, int4
    processing_mode: str = "vlm"  # vlm, ocr, auto, fast
    num_threads: int = 4

    # Document & Page Parsing Options
    max_pages: Optional[int] = None
    page_range: Optional[str] = None  # e.g., "1-5,8,10-12"
    scale: float = 2.0  # Render resolution scale (1.0 to 4.0)
    density_router: bool = True  # Enable Granite dynamic density router for complex layouts
    ocr_fallback: bool = True  # Fall back to EasyOCR/Tesseract if text is missed
    extract_images: bool = True  # Extract figures/images alongside text
    image_resolution_dpi: int = 144  # Target DPI for document rasterization

    # Table & Formula Parsing Options
    do_table_structure: bool = True  # Extract full table row/col hierarchy & cells
    table_mode: str = "fast"  # "fast" or "accurate"
    do_formula_enrichment: bool = True  # Parse LaTeX mathematical formulas

    # Post-Processing & Validation Options
    validate_doclang: bool = True  # Run DocLang XML and bounding box validation
    strict_xml: bool = False  # Fail conversion if XML tags contain errors
    abort_on_error: bool = False  # Terminate batch immediately on first error
    clean_memory_after_page: bool = True  # Aggressively release VRAM/RAM after each page

    # Export & Output Formats
    export_formats: List[str] = field(
        default_factory=lambda: ["md", "html", "dclx", "json"]
    )
    include_frontmatter: bool = True  # Inject YAML metadata frontmatter in Markdown
    pretty_json: bool = True  # Format JSON with indentation

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProcessingOptions:
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


# ---------------------------------------------------------------------------
# Comprehensive Options Inventory / Registry
# ---------------------------------------------------------------------------
OPTIONS_REGISTRY: List[OptionDefinition] = [
    OptionDefinition(
        name="model_id",
        cli_flag="--model / -m",
        category="Model & Hardware",
        data_type="string",
        default_value="ibm-granite/granite-docling-v2-500m",
        allowed_values=[
            "ibm-granite/granite-docling-v2-500m",
            "ibm-granite/granite-docling-v2-2b",
            "ibm-granite/granite-docling-258m",
        ],
        description="Specifies the IBM Granite Docling vision-language model to use for document conversion.",
        docling_mapping="VlmConvertOptions.repo_id / preset",
        impact="Determines conversion speed vs accuracy (500M is ~3x faster, 2B has maximum formula/table fidelity).",
        example="--model ibm-granite/granite-docling-v2-2b",
    ),
    OptionDefinition(
        name="device",
        cli_flag="--device / -d",
        category="Model & Hardware",
        data_type="string",
        default_value="auto",
        allowed_values=["auto", "cuda", "mps", "xpu", "cpu"],
        description="Compute accelerator device for neural inference.",
        docling_mapping="AcceleratorOptions.device",
        impact="CUDA/XPU leverages dedicated GPUs. MPS automatically falls back to CPU if unsupported by HuggingFace Transformers VLM.",
        example="--device cuda",
    ),
    OptionDefinition(
        name="torch_dtype",
        cli_flag="--dtype",
        category="Model & Hardware",
        data_type="string",
        default_value="auto",
        allowed_values=["auto", "float32", "float16", "bfloat16"],
        description="Tensor floating-point precision for weights and activations.",
        docling_mapping="torch_dtype parameter",
        impact="float16/bfloat16 reduces memory usage by ~50% on supported hardware with zero accuracy loss.",
        example="--dtype float16",
    ),
    OptionDefinition(
        name="num_threads",
        cli_flag="--threads / -t",
        category="Model & Hardware",
        data_type="integer",
        default_value=4,
        allowed_values=list(range(1, 65)),
        description="Number of CPU worker threads allocated for document rasterization and tokenization.",
        docling_mapping="AcceleratorOptions.num_threads",
        impact="Higher thread counts accelerate multi-page document decoding on multi-core CPUs.",
        example="--threads 8",
    ),
    OptionDefinition(
        name="scale",
        cli_flag="--scale / -s",
        category="Parsing & Vision",
        data_type="float",
        default_value=2.0,
        allowed_values=[1.0, 1.5, 2.0, 2.5, 3.0],
        description="Image render resolution scaling factor when converting PDF/vector pages to rasters.",
        docling_mapping="VlmPipelineOptions.scale",
        impact="Higher scale (e.g. 2.0x or 3.0x) improves OCR of tiny text, superscripts, and footnotes.",
        example="--scale 2.0",
    ),
    OptionDefinition(
        name="max_pages",
        cli_flag="--max-pages",
        category="Parsing & Vision",
        data_type="integer (optional)",
        default_value=None,
        allowed_values=None,
        description="Maximum number of pages to process from the beginning of the document.",
        docling_mapping="PipelineOptions.max_pages",
        impact="Limits execution time when previewing large documents or testing pipelines.",
        example="--max-pages 5",
    ),
    OptionDefinition(
        name="page_range",
        cli_flag="--page-range / -p",
        category="Parsing & Vision",
        data_type="string (optional)",
        default_value=None,
        allowed_values=None,
        description="Comma-separated list or ranges of 1-based page numbers to extract (e.g. '1-3,5,7-10').",
        docling_mapping="PipelineOptions.page_range",
        impact="Surgically converts only the relevant sections or chapters of large documents.",
        example="--page-range 1-3,5",
    ),
    OptionDefinition(
        name="density_router",
        cli_flag="--density-router / --no-density-router",
        category="Parsing & Vision",
        data_type="boolean",
        default_value=True,
        allowed_values=[True, False],
        description="Enables Granite V2 density-aware patch routing for high-density document sections.",
        docling_mapping="VlmConvertOptions.density_router",
        impact="Allocates more attention tokens to dense tables and code blocks while saving compute on whitespace.",
        example="--density-router",
    ),
    OptionDefinition(
        name="do_table_structure",
        cli_flag="--tables / --no-tables",
        category="Structure & Formulas",
        data_type="boolean",
        default_value=True,
        allowed_values=[True, False],
        description="Extracts structured rows, columns, merged cells, and headers into Markdown/HTML tables.",
        docling_mapping="PipelineOptions.do_table_structure",
        impact="Crucial for financial reports, invoices, and scientific papers with data tables.",
        example="--tables",
    ),
    OptionDefinition(
        name="table_mode",
        cli_flag="--table-mode",
        category="Structure & Formulas",
        data_type="string",
        default_value="fast",
        allowed_values=["fast", "accurate"],
        description="Selects table parsing heuristic vs deep multi-pass neural reconstruction.",
        docling_mapping="TableStructureOptions.mode",
        impact="'accurate' reconstructs complex nested spanning headers; 'fast' optimizes for speed.",
        example="--table-mode accurate",
    ),
    OptionDefinition(
        name="do_formula_enrichment",
        cli_flag="--formulas / --no-formulas",
        category="Structure & Formulas",
        data_type="boolean",
        default_value=True,
        allowed_values=[True, False],
        description="Recognizes mathematical formulas and converts them into standardized LaTeX representations.",
        docling_mapping="PipelineOptions.do_formula_enrichment",
        impact="Preserves equations ($E=mc^2$) in scientific, engineering, and mathematical papers.",
        example="--formulas",
    ),
    OptionDefinition(
        name="export_formats",
        cli_flag="--export / -e",
        category="Export & Output",
        data_type="list of strings",
        default_value=["md", "html", "dclx", "json"],
        allowed_values=["md", "html", "dclx", "json", "doctags", "csv"],
        description="File formats to generate and save in the output directory.",
        docling_mapping="Document.export_to_*",
        impact="Outputs Markdown (.md), styled HTML (.html), DocLang XML tokens (.dclx), and JSON metadata.",
        example="--export md,html,dclx,json",
    ),
    OptionDefinition(
        name="validate_doclang",
        cli_flag="--validate-doclang / --no-validate-doclang",
        category="Validation & Health",
        data_type="boolean",
        default_value=True,
        allowed_values=[True, False],
        description="Runs structural XML syntax, coordinate boundary, and bounding box compliance checks on output.",
        docling_mapping="DocLangValidator.validate()",
        impact="Verifies that all coordinate tags satisfy [0, 1000] and checks for structural tag closing errors.",
        example="--validate-doclang",
    ),
    OptionDefinition(
        name="clean_memory_after_page",
        cli_flag="--clean-memory / --no-clean-memory",
        category="Validation & Health",
        data_type="boolean",
        default_value=True,
        allowed_values=[True, False],
        description="Invokes garbage collection and GPU/MPS cache clearing after processing each document page.",
        docling_mapping="converter.clean_memory()",
        impact="Prevents Out-Of-Memory (OOM) errors during long batch jobs on systems with limited RAM/VRAM.",
        example="--clean-memory",
    ),
]


# ---------------------------------------------------------------------------
# Validation Engine for Option Permutations
# ---------------------------------------------------------------------------
@dataclass
class ValidationReport:
    """Outcome of validating a set of processing options."""

    is_valid: bool
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    normalized_options: Optional[ProcessingOptions] = None

    def summary(self) -> str:
        if self.is_valid:
            if self.warnings:
                return f"Valid with {len(self.warnings)} warning(s): " + "; ".join(
                    self.warnings
                )
            return "Configuration is fully valid and compatible."
        return f"Invalid configuration ({len(self.errors)} errors): " + "; ".join(
            self.errors
        )


def parse_page_range(
    range_str: Optional[str], total_pages: Optional[int] = None
) -> List[int]:
    """Parses a string like '1-3,5,7-9' into a sorted list of 1-based page numbers."""
    if not range_str or not range_str.strip():
        return []

    pages = set()
    parts = [p.strip() for p in range_str.split(",") if p.strip()]
    for part in parts:
        if "-" in part:
            sub = part.split("-")
            if len(sub) == 2 and sub[0].isdigit() and sub[1].isdigit():
                start, end = int(sub[0]), int(sub[1])
                if start <= end:
                    pages.update(range(start, end + 1))
        elif part.isdigit():
            pages.add(int(part))

    sorted_pages = sorted(list(pages))
    if total_pages is not None:
        sorted_pages = [p for p in sorted_pages if 1 <= p <= total_pages]
    return sorted_pages


def validate_processing_options(
    options: ProcessingOptions, specs: Optional[HardwareSpecs] = None
) -> ValidationReport:
    """Validates option combinations against hardware constraints and functional rules."""
    if specs is None:
        specs = get_system_specs()

    warnings: List[str] = []
    errors: List[str] = []

    # 1. Device validation
    valid_devices = {"auto", "cuda", "mps", "xpu", "cpu"}
    if options.device not in valid_devices:
        errors.append(
            f"Invalid device '{options.device}'. Choose from {sorted(valid_devices)}."
        )

    if options.device == "cuda" and not specs.has_cuda:
        warnings.append(
            "Device 'cuda' requested but no CUDA-capable GPU detected. Will fall back to CPU/Auto."
        )

    if options.device == "xpu" and not specs.has_xpu:
        warnings.append(
            "Device 'xpu' requested but no Intel XPU detected. Will fall back to CPU."
        )

    # 2. Precision validation
    if options.torch_dtype in {"float16", "bfloat16"} and options.device == "cpu":
        warnings.append(
            f"Precision '{options.torch_dtype}' on CPU may be slow or lack kernel support. Float32 or bfloat16 recommended."
        )

    # 3. Model Sizing vs Available RAM
    if "2b" in options.model_id.lower() and specs.ram_available_gb < 6.0:
        warnings.append(
            f"Model 'Granite V2 2B' recommends >= 8 GB RAM, but only {specs.ram_available_gb} GB is free. May run into paging."
        )

    # 4. Scale boundaries
    if options.scale < 0.5 or options.scale > 4.0:
        errors.append(
            f"Scale multiplier {options.scale} is out of safe range [0.5, 4.0]."
        )

    # 5. Page range syntax check
    if options.page_range:
        parsed = parse_page_range(options.page_range)
        if not parsed:
            errors.append(
                f"Invalid page range format '{options.page_range}'. Use format like '1-3,5,8-10'."
            )

    # 6. Threads check
    if options.num_threads < 1 or options.num_threads > 128:
        errors.append(
            f"Invalid thread count {options.num_threads}. Must be between 1 and 128."
        )

    # 7. Export formats check
    valid_exports = {"md", "html", "dclx", "json", "doctags", "csv"}
    cleaned_exports = []
    for fmt in options.export_formats:
        f_norm = fmt.lower().strip().replace(".", "")
        if f_norm in valid_exports:
            cleaned_exports.append(f_norm)
        else:
            warnings.append(
                f"Unknown export format '{fmt}' ignored. Valid: {sorted(valid_exports)}"
            )

    if not cleaned_exports:
        cleaned_exports = ["md", "json"]
        warnings.append("No valid export format selected. Defaulting to ['md', 'json'].")

    options.export_formats = list(dict.fromkeys(cleaned_exports))

    is_valid = len(errors) == 0
    return ValidationReport(
        is_valid=is_valid,
        warnings=warnings,
        errors=errors,
        normalized_options=options if is_valid else None,
    )


def generate_options_reference_html() -> str:
    """Generates a complete standalone HTML options and configuration guide."""
    rows = ""
    for opt in OPTIONS_REGISTRY:
        allowed = (
            ", ".join(str(a) for a in opt.allowed_values)
            if opt.allowed_values
            else "Any valid " + opt.data_type
        )
        rows += f"""
        <tr>
            <td><code>{opt.name}</code><br><small style="color:#0f62fe;">{opt.cli_flag}</small></td>
            <td><span class="category-badge">{opt.category}</span></td>
            <td><code>{opt.data_type}</code></td>
            <td><code>{opt.default_value}</code></td>
            <td><small>{allowed}</small></td>
            <td>{opt.description}<br><em style="color:#525252; font-size:12px;">Docling: {opt.docling_mapping}</em></td>
            <td><small>{opt.impact}</small></td>
            <td><code>{opt.example}</code></td>
        </tr>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>IBM Granite Docling V2 - Options & Configuration Reference</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: #f4f7fb;
            color: #161616;
            line-height: 1.5;
            padding: 24px;
            margin: 0;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: #ffffff;
            padding: 32px;
            border-radius: 8px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.08);
        }}
        h1 {{
            color: #0f62fe;
            margin-top: 0;
            font-size: 28px;
            border-bottom: 2px solid #e0e0e0;
            padding-bottom: 12px;
        }}
        p.lead {{
            font-size: 16px;
            color: #525252;
            margin-bottom: 24px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13.5px;
            margin-top: 16px;
        }}
        th, td {{
            padding: 10px 12px;
            text-align: left;
            border-bottom: 1px solid #e0e0e0;
            vertical-align: top;
        }}
        th {{
            background-color: #f4f4f4;
            color: #161616;
            font-weight: 600;
        }}
        tr:hover {{
            background-color: #fbfbfb;
        }}
        code {{
            background: #edf5ff;
            color: #0043ce;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: Consolas, Monaco, monospace;
            font-size: 12px;
        }}
        .category-badge {{
            background: #e8daff;
            color: #6929c4;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 11px;
            font-weight: 600;
            display: inline-block;
        }}
        .section-box {{
            background: #f4f7fb;
            border-left: 4px solid #0f62fe;
            padding: 16px;
            margin-top: 24px;
            border-radius: 0 4px 4px 0;
        }}
        footer {{
            margin-top: 40px;
            text-align: center;
            font-size: 12px;
            color: #8d8d8d;
            border-top: 1px solid #e0e0e0;
            padding-top: 16px;
        }}
    </style>
</head>
<body>
<div class="container">
    <h1>IBM Granite Docling V2 — Complete Options Reference Guide</h1>
    <p class="lead">
        Comprehensive inventory of all configurable parameters, model settings, export formats, hardware selectors, and parsing options available across the CLI, Streamlit Studio, and Python API.
    </p>

    <div class="section-box">
        <strong>Supported Models:</strong>
        <code>ibm-granite/granite-docling-v2-500m</code> (Default, 18.5 p/s), 
        <code>ibm-granite/granite-docling-v2-2b</code> (Flagship Accuracy), 
        <code>ibm-granite/granite-docling-258m</code> (Legacy Lightweight).<br>
        <strong>Supported Formats:</strong> PDF, PNG, JPG, JPEG, TIFF, TIF, WebP, BMP, DOCX, PPTX, HTML.
    </div>

    <table>
        <thead>
            <tr>
                <th>Option / CLI Flag</th>
                <th>Category</th>
                <th>Type</th>
                <th>Default</th>
                <th>Allowed Values</th>
                <th>Description & Mapping</th>
                <th>Performance Impact</th>
                <th>Example Usage</th>
            </tr>
        </thead>
        <tbody>
            {rows}
        </tbody>
    </table>

    <footer>
        IBM Granite Docling V2 Studio • Options & Parameter Reference Guide
    </footer>
</div>
</body>
</html>
"""
    return html
