# Quickstart Guide

This guide walks you through setting up and running the **IBM Granite Docling V2 Studio** application on your personal computer.

---

## 1. System Requirements

The application automatically adapts to available hardware:

| Component | Minimum (CPU / 500M Model) | Recommended (Apple Silicon / NVIDIA GPU / 2B Model) |
|---|---|---|
| **CPU** | 4-core x86_64 / Apple Silicon | 8+ cores |
| **System RAM** | 4 GB | 16 GB+ |
| **GPU / Acceleration** | None (CPU mode) | Apple Silicon (M1/M2/M3/M4) or NVIDIA GPU with 8GB+ VRAM |
| **Disk Space** | 3 GB for dependencies & model weights | 10 GB |
| **Python** | 3.10, 3.11, 3.12, 3.13 | 3.11 or 3.12 |

---

## 2. Installation & Setup

We recommend using `uv` for fast package resolution:

```bash
# Clone the repository
cd docling-doclang-v2

# Create environment and install dependencies
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

# Or install via standard pip
pip install -r requirements.txt
```

---

## 3. Launching the Application

### Option A: Using Lifecycle Scripts (Recommended)

Launch the web app detached in background:
```bash
bash scripts/start.sh
```
The script will output the local web URL (e.g. `http://localhost:8501`).

To stop the server:
```bash
bash scripts/stop.sh
```

### Option B: Direct Streamlit Launch
```bash
streamlit run app.py
```

### Option C: Using the Command-Line Interface (CLI)

1. **Check Hardware Compatibility**:
   ```bash
   python cli.py doctor
   ```

2. **Convert a Single Document**:
   ```bash
   python cli.py convert path/to/document.pdf --model 500m
   ```

3. **Compare 500M vs 2B Output**:
   ```bash
   python cli.py compare path/to/document.png
   ```

4. **Batch Convert Folder**:
   ```bash
   python cli.py batch input/ --model 500m
   ```

---

## 4. Output Storage

Converted artifacts are automatically written to `output/` with timestamped folders:
```
output/
└── 20261201_120000_sample_report/
    ├── sample_report.md          # Complete structured Markdown
    ├── sample_report.doctags     # Intermediate DocTags markup (if available)
    └── metadata.json             # Resource telemetry, latency & model metadata
```

---

## 5. Troubleshooting & FAQ

- **Out of Memory (OOM) Errors**: If running on a low-memory machine, select `ibm-granite/granite-docling-v2-500m` in the sidebar and ensure `DEVICE` is set to `cpu` or `mps`.
- **First Run Latency**: The first conversion will download the Granite model weights from Hugging Face and cache them locally in `~/.cache/huggingface/`. Subsequent runs are instant.
- **Port Conflict on macOS**: The app avoids port 5000 (reserved by AirDrop) and defaults to `8501`.
