# Implementation Plan: Docling with IBM Granite Docling Models

## Top-Level Overview
Build a production-ready, modular Python application using the **Docling** document intelligence framework and **IBM Granite Docling VLM models** (`ibm-granite/granite-docling-v2-500m` and `ibm-granite/granite-docling-v2-2b`, plus `ibm-granite/granite-docling-258m` compatibility). The solution will feature a comprehensive **Streamlit Web Application**, a modular processing core (`core/`), hardware and system detection with hardware accelerator optimization (`Apple Silicon MPS`, `CUDA`, `CPU`), side-by-side model comparison, resource tracking (RAM, VRAM, processing time), batch processing, robust error handling, standard project lifecycle scripts, comprehensive unit tests, and full documentation.

---

## Architecture & Workflow

```
[ Input Document (PDF / Image / Scan) ]
                     │
                     ▼
       ┌───────────────────────────┐
       │ System & Hardware Engine  │
       │ (CPU / MPS / CUDA check,  │
       │  RAM & VRAM compatibility)│
       └─────────────┬─────────────┘
                     │
       ┌─────────────▼─────────────┐
       │   Docling Pipeline Engine │
       │  (VlmPipeline + Granite)  │
       └──────┬──────────────┬─────┘
              │              │
    [Granite-v2-500m]  [Granite-v2-2b]
              │              │
              └──────┬───────┘
                     ▼
       ┌───────────────────────────┐
       │ Output Exporter & Manager │
       │ (Markdown, DocTags, JSON) │
       │  output/YYYYmmdd_HHMMSS/  │
       └─────────────┬─────────────┘
                     │
       ┌─────────────▼─────────────┐
       │  Streamlit Web Interface  │
       │  - Single / Batch Process │
       │  - Side-by-Side Compare   │
       │  - Live Hardware Metrics  │
       │  - System Doctor / Health │
       └───────────────────────────┘
```

---

## Sub-Tasks

### Sub-Task 1: Project Environment & Dependency Configuration
- **Intent**: Establish virtual environment management, secure configuration, dependency definitions, and Git hygiene per project standards.
- **Expected Outcomes**:
  - `requirements.txt` and `pyproject.toml` created with pinned versions (`docling`, `torch`, `torchvision`, `transformers`, `accelerate`, `streamlit`, `psutil`, `pillow`, `pytest`, `python-dotenv`).
  - `.env.example` and `.env` configured with sensible default parameters (`OUTPUT_DIR=output`, `DEFAULT_MODEL=ibm-granite/granite-docling-v2-500m`, `DEVICE=auto`, `TORCH_DTYPE=auto`).
  - Standard `.gitignore` configured to exclude `.venv`, `.env`, temporary files, artifacts, and large model cache files while preserving `input/` and `output/`.
- **Todo List**:
  1. Create `requirements.txt` and `pyproject.toml`.
  2. Create `.env.example` and baseline `.env`.
  3. Create `.gitignore` adhering to project git hygiene rules.
- **Relevant Context**: `.bob/rules/python.md`, `.bob/rules/git.md`, `.bob/rules/security.md`.
- **Status**: `[ ] pending`

---

### Sub-Task 2: System Capability & Hardware Diagnostics Engine (`system_info.py`)
- **Intent**: Provide comprehensive hardware inspection, memory estimation, accelerator detection, and compatibility verification for personal computers.
- **Expected Outcomes**:
  - Module detects available CPU cores, total/available system RAM, GPU/VRAM (Apple Silicon unified memory via MPS, NVIDIA CUDA VRAM, or fallback CPU).
  - Model compatibility advisor calculates if `granite-docling-v2-500m` (~1.5GB RAM/VRAM) or `granite-docling-v2-2b` (~5.5GB RAM/VRAM) will comfortably fit on the user's system without OOM.
  - Returns clear warnings, device recommendations, and optimal data types (`bfloat16`, `float16`, or `float32`).
- **Todo List**:
  1. Implement `system_info.py` with `get_system_specs()`, `get_optimal_device()`, and `validate_model_compatibility(model_id)`.
  2. Implement resource tracker context manager (`ResourceTracker`) measuring execution time, peak memory delta, and device status.
- **Relevant Context**: `psutil`, `torch.cuda`, `torch.backends.mps`.
- **Status**: `[ ] pending`

---

### Sub-Task 3: Docling & IBM Granite VLM Conversion Engine (`converter.py` & `models.py`)
- **Intent**: Encapsulate the Docling `VlmPipeline` with IBM Granite Docling models into a robust, memory-efficient conversion service.
- **Expected Outcomes**:
  - Model definitions supporting `ibm-granite/granite-docling-v2-500m`, `ibm-granite/granite-docling-v2-2b`, and `ibm-granite/granite-docling-258m`.
  - Configurable `VlmPipelineOptions` / `VlmConvertOptions` supporting single-page, multi-page PDFs, scans, PNG, JPG, TIFF, and WebP inputs.
  - Direct conversion into structured Markdown, structured DocTags, and layout metadata.
  - Proper memory cleanup and cache management between runs (`gc.collect()`, `torch.cuda.empty_cache()` / MPS cache cleanup).
  - Granular error handling for unsupported formats, corrupted documents, missing weights, or out-of-memory errors.
- **Todo List**:
  1. Implement `models.py` defining model registry, specs, memory requirements, and Hugging Face repo IDs.
  2. Implement `converter.py` with `DocumentProcessor` class managing Docling pipeline instantiation, document conversion, export formatting, and error recovery.
  3. Implement output storage utility writing timestamped results to `output/YYYYmmdd_HHMMSS_<name>/` with raw markdown, rendered text, and summary metadata.
- **Relevant Context**: `docling.document_converter`, `docling.pipeline.vlm_pipeline`, `docling.datamodel.pipeline_options`.
- **Status**: `[ ] pending`

---

### Sub-Task 4: Interactive Streamlit Web Application (`app.py`)
- **Intent**: Build an intuitive, rich Streamlit application delivering single file conversion, batch processing, side-by-side model comparison, and real-time resource telemetry.
- **Expected Outcomes**:
  - **Sidebar**: Model selector (`500M` vs `2B`), device configuration (Auto, MPS, CUDA, CPU), precision toggle, output format options, and live system hardware status card.
  - **Tab 1 - Single Document Processing**: Drag-and-drop document upload (PDF, PNG, JPG, WebP), live conversion progress, interactive preview of rendered Markdown / raw DocTags, download buttons for `.md` and `.json`.
  - **Tab 2 - Side-by-Side Model Comparison**: Run both `granite-docling-v2-500m` and `granite-docling-v2-2b` on the same document; display diff view, side-by-side markdown renders, processing time comparisons, and peak memory comparison table.
  - **Tab 3 - Batch Processing**: Multi-file uploader or folder scanner (`input/`), batch progress bar, summary table of completed conversions, and bulk zip/export to `output/`.
  - **Tab 4 - System Doctor & Hardware Benchmark**: Detailed diagnostic panel showing CPU, RAM, GPU/MPS status, compatibility check, and recommended model configuration.
- **Todo List**:
  1. Build UI layout with custom styling and Carbon-inspired clean typography.
  2. Wire conversion logic to async/background execution with progress bars and spinners.
  3. Implement the side-by-side comparison tab with diffing and metric cards.
  4. Implement batch queue processing with error resilience (failure in one file does not halt others).
  5. Implement export and local save mechanism saving into `output/` with timestamped folders.
- **Relevant Context**: `streamlit`, `.bob/rules/ui.md`, `.bob/rules/input-output-folders.md`.
- **Status**: `[ ] pending`

---

### Sub-Task 5: Lifecycle Automation Scripts & CLI Utility
- **Intent**: Provide standard project automation scripts for single-command start, stop, cleanup, and standalone CLI usage.
- **Expected Outcomes**:
  - `scripts/start.sh`: Detached or interactive launcher that starts Streamlit on a safe local port (default 8501, avoiding port 5000 on macOS) and displays access URL.
  - `scripts/stop.sh`: Graceful shutdown of running application instances.
  - `scripts/cleanup.sh`: Cleans caches, `__pycache__`, temporary files, and venv artifacts.
  - `cli.py`: Standalone command-line interface supporting batch conversions, model comparisons, and system checks directly from terminal (`python cli.py convert doc.pdf --model 500m`).
  - Make all scripts executable (`chmod +x`).
- **Todo List**:
  1. Create `cli.py` with command-line arguments for single/batch processing and model comparison.
  2. Create `scripts/start.sh`, `scripts/stop.sh`, `scripts/cleanup.sh`.
  3. Ensure executable permissions on all bash scripts.
- **Relevant Context**: `.bob/rules/automation.md`, `.bob/rules/macos.md`, `.bob/rules/project-lifecycle-scripts`.
- **Status**: `[ ] pending`

---

### Sub-Task 6: Comprehensive Unit Tests & Quality Verification
- **Intent**: Implement unit tests for system diagnostics, model configuration, conversion mock/pipeline execution, and file storage, verifying exit code 0.
- **Expected Outcomes**:
  - Test suite covering `test_system_info.py`, `test_models.py`, `test_converter.py`, `test_cli.py`.
  - Tests verify error handling (unsupported extensions, invalid paths, resource constraints).
  - All tests execute and pass with pytest.
- **Todo List**:
  1. Create `tests/test_system_info.py`.
  2. Create `tests/test_models.py`.
  3. Create `tests/test_converter.py`.
  4. Create `tests/test_cli.py`.
  5. Execute `pytest` and confirm all tests pass cleanly.
- **Relevant Context**: `.bob/rules/unit-test.md`, `.bob/skills/test-gate`.
- **Status**: `[ ] pending`

---

### Sub-Task 7: Complete Documentation & Project Structure
- **Intent**: Document the complete solution with architecture diagrams, quickstart guides, model benchmarks, and hardware guidance per project standards.
- **Expected Outcomes**:
  - `README.md` at root with overview, architecture diagram, feature list, and MIT / Apache 2.0 License notice.
  - `Docs/Quickstart.md` with step-by-step installation, hardware requirements, model download details, and troubleshooting.
  - `Docs/Architecture.md` with technical architecture and pipeline execution flow.
  - `input/` and `output/` folders initialized with `.gitkeep` files.
- **Todo List**:
  1. Create `README.md`.
  2. Create `Docs/Quickstart.md`.
  3. Create `Docs/Architecture.md`.
  4. Initialize `input/` and `output/` with `.gitkeep`.
- **Relevant Context**: `.bob/rules/documents.md`, `.bob/rules/project-structure.md`.
- **Status**: `[ ] pending`
