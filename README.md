# IBM Granite Docling V2 Studio

Production-ready Document Processing and Conversion using **Docling** and **IBM Granite Docling Vision-Language Models** (`granite-docling-v2-500m` and `granite-docling-v2-2b`).

---

## Architecture

```mermaid
graph TD
    A[Input Document: PDF, PNG, JPG, WebP, TIFF] --> B[Hardware Diagnostics Engine]
    B --> C{Device Detection}
    C -->|Apple Silicon| D1[MPS Acceleration / Unified RAM]
    C -->|NVIDIA GPU| D2[CUDA Acceleration / VRAM]
    C -->|Standard PC| D3[CPU Multi-Threading]
    
    D1 & D2 & D3 --> E[Docling VlmPipeline Engine]
    
    E --> F1[IBM Granite Docling V2 500M]
    E --> F2[IBM Granite Docling V2 2B]
    
    F1 & F2 --> G[Output Exporter & Timestamped Storage]
    G --> H1[Structured Markdown .md]
    G --> H2[DocTags / Metadata JSON]
    G --> H3[Resource Telemetry]
    
    H1 & H2 & H3 --> I[Streamlit Web App & CLI]
    I --> J1[Single Document Processing]
    I --> J2[Side-by-Side Model Comparison & Diff]
    I --> J3[Batch Processing Queue]
    I --> J4[Hardware Doctor & Diagnostics]
```

---

## Workflow

```mermaid
flowchart LR
    Start([User Upload]) --> Detect[Detect System Specs & RAM]
    Detect --> ModelChoice[Select Model: 500M vs 2B]
    ModelChoice --> Convert[Docling VlmPipeline Inference]
    Convert --> Metrics[Collect Latency & Memory Telemetry]
    Metrics --> Save[Save to output/YYYYmmdd_HHMMSS_name/]
    Save --> View[Render Markdown / Diff / Download]
```

---

## Key Features

1. **Dual IBM Granite Docling Models**: Native integration with both `ibm-granite/granite-docling-v2-500m` (ultra-fast, 18.5 pages/s) and `ibm-granite/granite-docling-v2-2b` (maximum accuracy for nested tables, code, and formulas).
2. **Interactive Streamlit Web UI**:
   - Single document conversion with rich Markdown rendering and raw DocTags inspection.
   - Side-by-side comparison tab with visual diffing and execution metrics.
   - Batch conversion queue for processing multiple files or scanning the `input/` directory.
   - System Doctor tab verifying hardware compatibility before running inference.
3. **Comprehensive CLI**: Terminal utility supporting `doctor`, `convert`, `compare`, and `batch` subcommands.
4. **Hardware-Aware Memory Optimization**: Automatic detection and support for Apple Silicon MPS, NVIDIA CUDA, and CPU multi-threading with memory cleanup between batches.
5. **Timestamped Structured Storage**: Saves results to `output/YYYYmmdd_HHMMSS_<filename>/` with complete Markdown, raw DocTags, and telemetry JSON.

---

## Quick Links

- [Quickstart Guide](Docs/Quickstart.md)
- [Architecture Details](Docs/Architecture.md)

---

## License

This project is licensed under the Apache-2.0 License. See the LICENSE file for details.
