# IBM Granite Docling V2 Studio

Production-ready Document Processing and Conversion using **Docling** and **IBM Granite Docling Vision-Language Models** (`granite-docling-v2-500m`, `granite-docling-v2-2b`, and `granite-docling-258m`).

---

## Architecture

```mermaid
graph TD
    In[Input Document: PDF, PNG, JPG, WebP, TIFF, DOCX, PPTX] --> Opts[Options & Parameter Configurator]
    
    subgraph Options Layer
        Opts --> O1[Scale / DPI Multiplier]
        Opts --> O2[Table & Formula Toggles]
        Opts --> O3[Page Range & Limits]
        Opts --> O4[Target Export Formats: MD, HTML, DCLX, JSON]
    end
    
    Opts --> Sys[Hardware Diagnostics Engine]
    Sys --> Dev{Device Selection & Fallback}
    Dev -->|CUDA/XPU| Acc[GPU / Accelerator Engine]
    Dev -->|Apple Silicon / CPU| Fallback[MPS Safe Fallback -> Multi-Core CPU]
    
    Acc & Fallback --> Engine[Docling VlmPipeline Engine]
    Engine --> M500[IBM Granite Docling V2 500M]
    Engine --> M2B[IBM Granite Docling V2 2B]
    Engine --> M258[IBM Granite Docling 258M]
    
    M500 & M2B & M258 --> Val[DocLang XML & Bounding Box Validator]
    Val --> Export[Multi-Format Exporter]
    
    Export --> MD[Structured Markdown .md]
    Export --> HTML[Styled Document HTML .html]
    Export --> DCLX[DocLang / DocTags Tokens .dclx]
    Export --> Meta[Metadata & Telemetry .json]
    
    Export --> UI[Streamlit Web Studio & CLI]
    UI --> Tab1[Single Document Conversion & Download Dropdown]
    UI --> Tab2[Side-by-Side Model Comparison & Diff]
    UI --> Tab3[Batch Document Queue]
    UI --> Tab4[Hardware Doctor & Diagnostics]
    UI --> Tab5[Complete Options Reference Manual]
```

---

## Workflow

```mermaid
flowchart LR
    Start([User Upload / Input]) --> Config[Configure Scale, Device, Tables & Exports]
    Config --> Validate[Options Validation & Compatibility Gate]
    Validate --> Convert[Docling VlmPipeline with Granite VLM]
    Convert --> DocLangCheck[DocLang XML & Bounding Box Validator]
    DocLangCheck --> Save[Save .md, .html, .dclx, .json to output/YYYYmmdd_HHMMSS_name/]
    Save --> View[Render Previews & Multi-Format Downloads]
```

---

## Key Features

1. **Dual & Tri-Model IBM Granite Integration**:
   - `ibm-granite/granite-docling-v2-500m`: Ultra-fast compact VLM capable of up to 18.5 pages/s with dynamic density patch routing.
   - `ibm-granite/granite-docling-v2-2b`: Flagship accuracy model for intricate documents, nested tables, formulas, and code.
   - `ibm-granite/granite-docling-258m`: Lightweight OCR and layout tagger for resource-constrained systems.
2. **Multi-Format Downloads**:
   - **Markdown (`.md`)**: Clean, formatted Markdown with tables, lists, and LaTeX equations.
   - **HTML (`.html`)**: Complete standalone styled HTML for web embedding.
   - **DCLX / DocTags (`.dclx`)**: Raw DocLang XML token stream with bounding box CDATA coordinates.
   - **JSON (`.json`)**: Telemetry stats, processing duration, memory usage, and DocLang validation results.
3. **Comprehensive Options & Parameters**:
   - Configurable render resolution scale (`--scale` 1.0x to 3.5x).
   - Page range slicing (`--page-range 1-3,5`) and max page limits (`--max-pages`).
   - Granular toggles for table structure hierarchy (`--tables`), LaTeX math formulas (`--formulas`), and density routing (`--density-router`).
4. **Hardware-Aware Memory & Device Fallback**:
   - Probes CPU, RAM, NVIDIA CUDA, Intel XPU, and Apple Silicon MPS unified memory.
   - Automatic fallback from MPS to CPU when Hugging Face Transformers VLM lacks MPS kernels.
5. **Interactive Web Studio & CLI**:
   - Streamlit Web UI with Single Conversion, Model Comparison (500M vs 2B), Batch Processing, System Doctor, and Options Reference Guide.
   - Click CLI with `doctor`, `options`, `convert`, `compare`, and `batch` subcommands.

---

## Quick Links

- [Quickstart Guide](Docs/Quickstart.md)
- [Options & Parameters Reference Guide](Docs/OptionsGuide.md)
- [Standalone HTML Options Manual](Docs/OptionsReference.html)
- [Architecture Details](Docs/Architecture.md)

---

## License

This project is licensed under the Apache-2.0 License. See the LICENSE file for details.
