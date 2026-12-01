"""Streamlit Web Application for Docling with IBM Granite Models.

Features:
- Single document conversion with rich Markdown rendering & DocTags inspection
- Side-by-side Granite Docling V2 (500M vs 2B) model comparison and diff
- Batch document processing queue
- Live system hardware metrics and compatibility doctor
"""

from __future__ import annotations

import difflib
import os
import tempfile
from pathlib import Path
from typing import List

import streamlit as st

from converter import SUPPORTED_EXTENSIONS, ConversionResult, DocumentProcessor
from models import DEFAULT_MODEL_ID, MODEL_REGISTRY, get_available_models, get_model_spec
from system_info import assess_model_compatibility, get_system_specs

# Page configuration
st.set_page_config(
    page_title="IBM Granite Docling V2 Studio",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Carbon-inspired typography and crisp layout
st.markdown(
    """
    <style>
    .main-title {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 2.2rem;
        font-weight: 700;
        color: #0f62fe;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #525252;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f4f7fb;
        border-radius: 8px;
        padding: 1rem;
        border: 1px solid #e0e0e0;
        margin-bottom: 0.5rem;
    }
    .badge-optimal {
        background-color: #defbe6;
        color: #0e6027;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-warning {
        background-color: #fef0cd;
        color: #8a6100;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-danger {
        background-color: #ffe0e0;
        color: #da1e28;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_hardware_specs():
    return get_system_specs()


specs = get_hardware_specs()

# ---------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------
with st.sidebar:
    st.image("https://raw.githubusercontent.com/DS4SD/docling/main/docs/assets/docling_logo.png", width=180) if False else None
    st.title("⚙️ Engine Settings")

    available_models = get_available_models()
    model_options = {m.model_id: m.display_name for m in available_models}

    selected_model_id = st.selectbox(
        "Default Granite Model",
        options=list(model_options.keys()),
        format_func=lambda x: model_options[x],
        index=0,
    )

    selected_model_spec = get_model_spec(selected_model_id)
    assessment = assess_model_compatibility(selected_model_id, specs)

    # Device Selection
    device_options = ["auto", "cpu"]
    if getattr(specs, "has_cuda", False):
        device_options.insert(1, "cuda")
    if getattr(specs, "has_xpu", False):
        device_options.insert(1, "xpu")
    if getattr(specs, "has_mps", False):
        device_options.insert(1, "mps")

    selected_device = st.selectbox(
        "Compute Device",
        options=device_options,
        index=0,
        help="Auto will choose the fastest available accelerator or automatically fall back to CPU if unsupported by model.",
    )

    st.divider()

    # Hardware Quick Status
    st.subheader("🖥️ Hardware Overview")
    st.write(f"**Platform:** {specs.platform_name} ({specs.machine_arch})")
    st.write(f"**CPU Cores:** {specs.cpu_count_physical} Physical / {specs.cpu_count_logical} Logical")
    st.write(f"**RAM:** {specs.ram_available_gb} GB Free / {specs.ram_total_gb} GB Total")

    if getattr(specs, "has_cuda", False):
        st.success(f"**NVIDIA GPU:** {specs.cuda_device_name} ({specs.cuda_vram_gb} GB VRAM)")
    elif getattr(specs, "has_xpu", False):
        st.success(f"**Intel XPU:** {specs.xpu_device_name or 'Active'}")
    elif getattr(specs, "has_mps", False):
        st.success(f"**Apple Silicon:** MPS / Unified Memory (Auto Fallback)")
    else:
        st.info("CPU Multi-Threading Active")

    st.divider()

    # Compatibility Badge
    if assessment.status == "optimal":
        st.markdown(f'<span class="badge-optimal">✓ {assessment.status.upper()}</span>', unsafe_allow_html=True)
    elif assessment.status == "warning":
        st.markdown(f'<span class="badge-warning">⚠ {assessment.status.upper()}</span>', unsafe_allow_html=True)
    else:
        st.markdown(f'<span class="badge-danger">✕ {assessment.status.upper()}</span>', unsafe_allow_html=True)
    st.caption(assessment.message)


# ---------------------------------------------------------
# Main Page Layout
# ---------------------------------------------------------
st.markdown('<div class="main-title">IBM Granite Docling V2 Studio</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">High-fidelity document conversion and understanding powered by IBM Granite Vision-Language Models & Docling</div>',
    unsafe_allow_html=True,
)

tab_single, tab_compare, tab_batch, tab_doctor = st.tabs([
    "📄 Single Document",
    "⚖️ Model Comparison (500M vs 2B)",
    "📦 Batch Processing",
    "🩺 System Doctor & Benchmarks",
])

processor = DocumentProcessor(
    default_model_id=selected_model_id,
    device=selected_device,
    output_base_dir="output",
)


# ---------------------------------------------------------
# Tab 1: Single Document Conversion
# ---------------------------------------------------------
with tab_single:
    st.subheader("Convert Document to Structured Markdown")

    uploaded_file = st.file_uploader(
        "Upload document (PDF, PNG, JPG, WebP, TIFF, DOCX, PPTX)",
        type=[ext.replace(".", "") for ext in SUPPORTED_EXTENSIONS],
        key="single_uploader",
    )

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        start_convert = st.button("🚀 Process Document", type="primary", use_container_width=True)

    if uploaded_file and start_convert:
        # Save temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = Path(tmp.name)

        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def update_progress(p: float, msg: str):
            progress_bar.progress(p)
            status_text.text(msg)

        res = processor.convert_document(
            source_path=tmp_path,
            model_id=selected_model_id,
            device=selected_device,
            progress_callback=update_progress,
        )

        progress_bar.progress(1.0)
        status_text.empty()

        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

        if res.success:
            st.success(f"✓ Converted '{uploaded_file.name}' in {res.duration_seconds:.2f}s using {res.model_name}")

            # Telemetry Metrics
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Execution Time", f"{res.duration_seconds:.2f} s")
            col2.metric("Pages Processed", res.num_pages)
            col3.metric("RAM Used", f"{res.ram_usage_mb:.1f} MB")
            col4.metric("Device", res.device_used.upper())

            # Output views
            view_tab_md, view_tab_raw, view_tab_meta = st.tabs(["Rendered Markdown", "Raw Markdown Code", "Metadata & Telemetry"])

            with view_tab_md:
                st.markdown(res.markdown_content)

            with view_tab_raw:
                st.code(res.markdown_content, language="markdown")

            with view_tab_meta:
                st.json(res.to_dict())

            # Download buttons
            col_d1, col_d2 = st.columns(2)
            with col_d1:
                st.download_button(
                    "📥 Download Markdown (.md)",
                    data=res.markdown_content,
                    file_name=f"{Path(uploaded_file.name).stem}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with col_d2:
                if res.saved_markdown_path:
                    st.info(f"Artifacts saved locally to `{res.output_dir}`")
        else:
            st.error(f"Conversion failed: {res.error_message}")


# ---------------------------------------------------------
# Tab 2: Model Comparison (500M vs 2B)
# ---------------------------------------------------------
with tab_compare:
    st.subheader("⚖️ Side-by-Side Model Comparison: 500M vs 2B")
    st.write(
        "Evaluate speed, formatting fidelity, table parsing, and memory consumption "
        "between **IBM Granite Docling V2 500M** and **IBM Granite Docling V2 2B** on the exact same document."
    )

    compare_file = st.file_uploader(
        "Upload document for comparison",
        type=[ext.replace(".", "") for ext in SUPPORTED_EXTENSIONS],
        key="compare_uploader",
    )

    if compare_file and st.button("⚡ Run Comparative Analysis", type="primary"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(compare_file.name).suffix) as tmp:
            tmp.write(compare_file.getvalue())
            tmp_path = Path(tmp.name)

        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def update_compare_progress(p: float, msg: str):
            progress_bar.progress(p)
            status_text.text(msg)

        res_500m, res_2b = processor.compare_models(
            source_path=tmp_path,
            model_a_id="ibm-granite/granite-docling-v2-500m",
            model_b_id="ibm-granite/granite-docling-v2-2b",
            device=selected_device,
            progress_callback=update_compare_progress,
        )

        progress_bar.progress(1.0)
        status_text.empty()
        tmp_path.unlink(missing_ok=True)

        st.subheader("📊 Performance & Resource Comparison")
        col_m1, col_m2, col_m3 = st.columns(3)

        speedup = (
            round((res_2b.duration_seconds / res_500m.duration_seconds), 2)
            if res_500m.duration_seconds > 0
            else 1.0
        )
        col_m1.metric("500M Duration", f"{res_500m.duration_seconds:.2f} s")
        col_m2.metric("2B Duration", f"{res_2b.duration_seconds:.2f} s", delta=f"{speedup}x speed diff" if speedup != 1.0 else None)
        col_m3.metric("RAM Delta (500M vs 2B)", f"{res_500m.ram_usage_mb:.0f} MB / {res_2b.ram_usage_mb:.0f} MB")

        # Side by side visual inspection
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("### 🔹 Granite Docling V2 (500M)")
            st.caption("High speed, compact footprint")
            st.markdown(res_500m.markdown_content)

        with col_right:
            st.markdown("### 🔸 Granite Docling V2 (2B)")
            st.caption("Maximum accuracy, rich formula & table resolution")
            st.markdown(res_2b.markdown_content)

        # Diff View
        with st.expander("🔍 Show Textual Diff"):
            lines_a = res_500m.markdown_content.splitlines(keepends=True)
            lines_b = res_2b.markdown_content.splitlines(keepends=True)
            diff = difflib.unified_diff(lines_a, lines_b, fromfile="500M", tofile="2B")
            diff_text = "".join(diff)
            if diff_text:
                st.code(diff_text, language="diff")
            else:
                st.info("Outputs are identical.")


# ---------------------------------------------------------
# Tab 3: Batch Processing
# ---------------------------------------------------------
with tab_batch:
    st.subheader("📦 Batch Document Processing")
    st.write("Convert multiple files at once from file upload or the project's `input/` folder.")

    source_mode = st.radio("Batch Source", ["Upload Multiple Files", "Scan 'input/' Folder"], horizontal=True)

    batch_files_to_process: List[Path] = []

    if source_mode == "Upload Multiple Files":
        uploaded_batch = st.file_uploader(
            "Select multiple documents",
            type=[ext.replace(".", "") for ext in SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
            key="batch_uploader",
        )
        if uploaded_batch and st.button("🚀 Process Uploaded Batch", type="primary"):
            temp_paths = []
            for up_file in uploaded_batch:
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up_file.name).suffix) as tmp:
                    tmp.write(up_file.getvalue())
                    temp_paths.append(Path(tmp.name))
            batch_files_to_process = temp_paths
    else:
        input_dir = Path("input")
        input_dir.mkdir(exist_ok=True)
        discovered_files = [
            f for f in input_dir.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        st.write(f"Found **{len(discovered_files)}** valid documents in `input/`.")
        for df in discovered_files:
            st.text(f"• {df.relative_to(input_dir)}")

        if discovered_files and st.button("🚀 Process 'input/' Documents", type="primary"):
            batch_files_to_process = discovered_files

    if batch_files_to_process:
        progress_bar = st.progress(0)
        status_text = st.empty()

        def update_batch(idx: int, total: int, msg: str):
            progress_bar.progress(int((idx / total) * 100))
            status_text.text(msg)

        batch_results = processor.batch_convert(
            file_paths=batch_files_to_process,
            model_id=selected_model_id,
            device=selected_device,
            progress_callback=update_batch,
        )

        progress_bar.progress(100)
        status_text.empty()

        st.success(f"✓ Completed batch conversion for {len(batch_results)} files!")

        # Summary table
        table_data = []
        for r in batch_results:
            table_data.append({
                "File Name": r.file_name,
                "Status": "Success" if r.success else "Failed",
                "Pages": r.num_pages,
                "Time (s)": round(r.duration_seconds, 2),
                "Output Folder": r.output_dir or "N/A",
                "Error": r.error_message or "",
            })
        st.dataframe(table_data, use_container_width=True)


# ---------------------------------------------------------
# Tab 4: System Doctor & Hardware Benchmarks
# ---------------------------------------------------------
with tab_doctor:
    st.subheader("🩺 System Hardware & Model Compatibility Doctor")
    st.write("Examine your computer's resources and verify compatibility with each Granite Docling model size.")

    col_h1, col_h2 = st.columns(2)

    with col_h1:
        st.markdown("### System Specifications")
        st.write(f"• **Operating System:** {specs.platform_name} {specs.os_version}")
        st.write(f"• **Architecture:** {specs.machine_arch}")
        st.write(f"• **CPU Cores:** {specs.cpu_count_physical} Physical ({specs.cpu_count_logical} Logical)")
        st.write(f"• **System RAM:** {specs.ram_total_gb} GB total ({specs.ram_available_gb} GB available)")
        st.write(f"• **CUDA GPU:** {getattr(specs, 'cuda_device_name', None) or 'Not Available'}")
        if getattr(specs, "has_cuda", False):
            st.write(f"• **CUDA VRAM:** {specs.cuda_vram_gb} GB")
        st.write(f"• **Intel XPU:** {getattr(specs, 'xpu_device_name', None) or ('Active' if getattr(specs, 'has_xpu', False) else 'Not Available')}")
        st.write(f"• **Apple Silicon MPS:** {'Enabled (Unified Memory)' if getattr(specs, 'has_mps', False) else 'No'}")
        st.write(f"• **Recommended Device:** `{specs.recommended_device.upper()}`")
        st.write(f"• **Recommended Precision:** `{specs.recommended_dtype}`")

    with col_h2:
        st.markdown("### Model Sizing & RAM Guidance")
        for m in get_available_models():
            m_eval = assess_model_compatibility(m.model_id, specs)
            with st.expander(f"{m.display_name} — {m_eval.status.upper()}", expanded=True):
                st.write(f"**Parameters:** {m.parameter_count}")
                st.write(f"**Estimated RAM/VRAM:** ~{m.estimated_ram_gb} GB (Min recommended: {m.recommended_min_ram_gb} GB)")
                st.write(f"**Speed / Accuracy:** {m.speed_tier} / {m.accuracy_tier}")
                st.info(m_eval.message)
