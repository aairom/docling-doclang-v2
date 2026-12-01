# Architecture and Implementation Details

This document outlines the technical architecture, execution pipeline, and design decisions of the **IBM Granite Docling V2 Studio** application.

---

## 1. System Architecture

```mermaid
graph TD
    subgraph Client Layer
        UI[Streamlit Web App]
        CLI[Terminal CLI Engine]
    end

    subgraph Hardware & System Layer
        Diag[Hardware Diagnostics & Doctor]
        Accel[Accelerator Manager: CUDA / MPS / CPU]
        Tracker[Resource & Telemetry Tracker]
    end

    subgraph Conversion Core
        Processor[DocumentProcessor]
        Registry[Granite Model Registry]
        Pipeline[Docling VlmPipeline]
    end

    subgraph Models
        M500[Granite Docling V2 500M]
        M2B[Granite Docling V2 2B]
        M258[Granite Docling 258M]
    end

    subgraph Storage
        Out[Timestamped Output Manager]
    end

    UI --> Processor
    CLI --> Processor
    Processor --> Diag
    Processor --> Accel
    Processor --> Registry
    Processor --> Pipeline
    Pipeline --> M500
    Pipeline --> M2B
    Pipeline --> M258
    Processor --> Tracker
    Processor --> Out
```

---

## 2. Pipeline Execution Flow

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant App as Streamlit / CLI
    participant Proc as DocumentProcessor
    participant Diag as System Info Engine
    participant Pipeline as Docling VlmPipeline
    participant Storage as Output Manager

    User->>App: Upload document (PDF / Image)
    App->>Diag: Query system specs & memory
    Diag-->>App: Recommend device & precision
    App->>Proc: Convert request (Model, Device, File)
    Proc->>Pipeline: Initialize VLM Pipeline
    Pipeline->>Pipeline: Parse layout, text, tables, equations
    Pipeline-->>Proc: DoclingDocument instance
    Proc->>Proc: Export Markdown & DocTags
    Proc->>Storage: Save timestamped artifacts
    Storage-->>Proc: Output paths
    Proc-->>App: ConversionResult (Markdown, Telemetry, Metadata)
    App-->>User: Render Markdown, metrics & downloads
```

---

## 3. Key Components

### 3.1 Hardware Diagnostics (`system_info.py`)
- Real-time CPU, RAM, CUDA, and Apple Silicon MPS unified memory probing.
- Safety assessment calculating whether a model size will comfortably fit in available memory without swapping or OOM.
- Execution resource tracker capturing wall time, peak memory usage, and GPU VRAM spikes.

### 3.2 Model Registry (`models.py`)
- Standardized specifications for `ibm-granite/granite-docling-v2-500m`, `ibm-granite/granite-docling-v2-2b`, and `ibm-granite/granite-docling-258m`.
- Contains parameter sizes, recommended RAM envelopes, benchmark tiers, and Hugging Face repository mappings.

### 3.3 Conversion Engine (`converter.py`)
- Direct integration with Docling's `VlmPipeline`, `PdfFormatOption`, and `ImageFormatOption`.
- Automated garbage collection and CUDA/MPS memory cache purge between document passes.
- Timestamped output directory creation adhering to project standards (`output/YYYYmmdd_HHMMSS_<filename>/`).

### 3.4 Interactive Web UI (`app.py`)
- Streamlit application offering 4 functional tabs: Single Document Conversion, Side-by-Side Model Comparison (500M vs 2B) with textual diffing, Batch Processing Queue, and Hardware Doctor.

### 3.5 Automation & Scripts
- Standard lifecycle scripts: `scripts/start.sh`, `scripts/stop.sh`, `scripts/cleanup.sh`.
