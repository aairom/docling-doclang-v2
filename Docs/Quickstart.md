# Quickstart Guide — IBM Granite Docling V2 Studio

Get up and running with **IBM Granite Docling V2 Studio** on your local computer in under two minutes.

---

## 1. Prerequisites

- **Python**: Version 3.10+ (tested up to Python 3.13)
- **uv** (recommended) or standard `pip`
- **Supported OS**: macOS (Apple Silicon or Intel), Linux (Ubuntu, Debian, Fedora, RHEL), Windows 10/11 (WSL2 or Native)

---

## 2. Fast Setup with uv

```bash
# Clone the repository
git clone <repo-url>
cd docling-doclang-v2

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

---

## 3. Running the Studio Web App

Launch the interactive Streamlit Web Studio:

```bash
bash scripts/start.sh
```

Open your browser to:
👉 **`http://localhost:8501`**

### Available Features in the UI:
- **Single Document Tab**: Drag-and-drop any PDF or image, configure scale and table/formula options, and download results in **Markdown (.md)**, **HTML (.html)**, **DCLX (.dclx)**, or **JSON**.
- **Model Comparison Tab**: Run side-by-side inference comparing Granite Docling V2 (500M) vs (2B) on the same document with visual diffing.
- **Batch Processing Tab**: Convert all documents in the project's `input/` folder in a single click with memory management.
- **System Doctor Tab**: Live hardware health, VRAM inspection, and rule test suite runner.
- **Options Guide Tab**: Interactive searchable catalog of all options and settings.

To stop the web server gracefully:
```bash
bash scripts/stop.sh
```

---

## 4. Running the CLI

### Check Hardware Compatibility
```bash
python cli.py doctor
```

### Inspect All Options & CLI Flags
```bash
python cli.py options
```

### Convert a Document with Custom Options
```bash
python cli.py convert input/sample.pdf \
    --model ibm-granite/granite-docling-v2-500m \
    --scale 2.0 \
    --export md,html,dclx,json \
    --tables \
    --formulas
```

### Compare 500M vs 2B on the Command Line
```bash
python cli.py compare input/sample.pdf
```

### Batch Convert a Folder
```bash
python cli.py batch input/ --model 500m --scale 2.0
```

---

## 5. Output Organization

All processed artifacts are saved to `output/YYYYmmdd_HHMMSS_<filename>/`:
```
output/20261201_083452_annual_report/
├── annual_report.md        # Structured Markdown
├── annual_report.html      # Styled HTML
├── annual_report.dclx      # Raw DocLang / DocTags XML tokens
└── metadata.json           # Telemetry & DocLang validation report
```
