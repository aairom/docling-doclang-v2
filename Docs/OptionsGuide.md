# Options & Parameters Guide — IBM Granite Docling V2

This document provides a comprehensive inventory and reference for all configurable settings, flags, model parameters, and processing options supported by **IBM Granite Docling V2 Studio** across the CLI, Streamlit UI, and Python API.

---

## 1. Options Inventory & Mapping Table

| Parameter / Option | CLI Flag | UI Control | Data Type | Default | Allowed Values | Docling Pipeline Mapping | Description & Impact |
|---|---|---|---|---|---|---|---|
| **Model ID** | `--model`, `-m` | Dropdown | `string` | `ibm-granite/granite-docling-v2-500m` | `500m`, `2b`, `258m` | `VlmConvertOptions.repo_id` | Selects Granite VLM model. 500M is ~18.5 pages/s; 2B delivers flagship table & formula accuracy. |
| **Compute Device** | `--device`, `-d` | Dropdown | `string` | `auto` | `auto`, `cuda`, `mps`, `xpu`, `cpu` | `AcceleratorOptions.device` | Directs inference to GPU (CUDA), Intel (XPU), Apple Silicon (MPS), or CPU. Safe auto-fallback on MPS. |
| **Tensor Precision** | `--dtype` | Dropdown | `string` | `auto` | `auto`, `float32`, `float16`, `bfloat16` | `torch_dtype` | Floating-point precision. `float16`/`bfloat16` halves VRAM consumption. |
| **Worker Threads** | `--threads`, `-t` | Number Input | `integer` | `4` | `1` to `64` | `AcceleratorOptions.num_threads` | CPU worker threads for page rendering, rasterization, and tokenization. |
| **Render Scale** | `--scale`, `-s` | Slider | `float` | `2.0` | `1.0` to `3.5` | `VlmPipelineOptions.scale` | Raster resolution scaling factor. Higher scale (2.0x, 3.0x) enhances small fonts and superscripts. |
| **Table Structure** | `--tables` / `--no-tables` | Toggle | `boolean` | `True` | `True`, `False` | `PipelineOptions.do_table_structure` | Extracts tabular rows, columns, merged headers, and structured cell hierarchies. |
| **Formula LaTeX** | `--formulas` / `--no-formulas` | Toggle | `boolean` | `True` | `True`, `False` | `PipelineOptions.do_formula_enrichment` | Parses mathematical equations into clean LaTeX expressions. |
| **Density Router** | `--density-router` | Toggle | `boolean` | `True` | `True`, `False` | `VlmConvertOptions.density_router` | Enables dynamic patch routing for dense code and nested table sections. |
| **Page Range** | `--page-range`, `-p` | Text Input | `string` | `None` | e.g. `1-3,5,8-10` | `PipelineOptions.page_range` | Selectively extracts and converts specific pages of large documents. |
| **Max Pages** | `--max-pages` | Number Input | `integer` | `None` | `1` to `500` | `PipelineOptions.max_pages` | Caps processing after $N$ pages (useful for quick previews). |
| **Export Formats** | `--export`, `-e` | Multi-select | `list[str]` | `md,html,dclx,json` | `md`, `html`, `dclx`, `json` | `DoclingDocument.export_to_*` | Formats saved locally in `output/` and available for download. |
| **DocLang Validation** | `--validate-doclang` | Toggle | `boolean` | `True` | `True`, `False` | `DocLangValidator.validate()` | Validates raw XML tokens, coordinate boundaries `[0, 1000]`, and bounding box overlaps. |
| **Strict XML Mode** | `--strict-xml` | Toggle | `boolean` | `False` | `True`, `False` | Custom Validation Gate | Fails conversion immediately if XML syntax or coordinate ranges are invalid. |
| **Memory Cleanup** | `--clean-memory` | Toggle | `boolean` | `True` | `True`, `False` | `converter.clean_memory()` | Performs garbage collection and clears accelerator caches after each page. |

---

## 2. Multi-Format Downloads

The application natively generates and exposes downloads across multiple formats:

1. **Markdown (`.md`)**: Full structured Markdown with headings, lists, code blocks, and formatted tables.
2. **HTML (`.html`)**: Self-contained styled HTML representation of the document.
3. **DCLX / DocTags (`.dclx`)**: Raw IBM Granite DocLang XML token stream containing `<picture>`, `<location>`, `<layer>`, and `<text>` tokens with CDATA bounding boxes.
4. **Metadata (`.json`)**: Telemetry stats, processing duration, memory consumed, page count, and validation summary.

---

## 3. CLI Examples with Options

### Single Document with Custom Scale and Export Formats
```bash
python cli.py convert input/report.pdf \
    --model ibm-granite/granite-docling-v2-500m \
    --device auto \
    --scale 2.5 \
    --export md,html,dclx,json \
    --tables \
    --formulas
```

### Partial Extraction with Page Range
```bash
python cli.py convert input/manual.pdf \
    --page-range 1-3,5 \
    --threads 8 \
    --clean-memory
```

### Side-by-Side Model Comparison (500M vs 2B)
```bash
python cli.py compare input/invoice.png --scale 2.0 --device cpu
```

### Batch Conversion with Error Abort Flag
```bash
python cli.py batch input/ \
    --model 2b \
    --export md,json \
    --abort-on-error
```

### Generate Standalone HTML Options Manual
```bash
python cli.py options --html
# Outputs to Docs/OptionsReference.html
```

---

## 4. Standalone HTML Reference Manual

Open [`Docs/OptionsReference.html`](OptionsReference.html) in any web browser for an interactive styled reference table containing all options, CLI flags, parameter bounds, and performance notes.
