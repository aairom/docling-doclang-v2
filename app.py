"""Streamlit Web Application for Docling with IBM Granite Models.

Features:
- Robust session state preservation across all downloads, toggles, and interactions
- Single document conversion with rich Markdown rendering, HTML, and DocTags/DCLX inspection
- Side-by-side Granite Docling V2 (500M vs 2B) model comparison and diff
- Batch document processing queue
- Live system hardware metrics and compatibility doctor
- Advanced options & parameter configuration panel
- Live validation & test runner dashboard
"""

from __future__ import annotations

import difflib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from converter import SUPPORTED_EXTENSIONS, ConversionResult, DocumentProcessor
from models import DEFAULT_MODEL_ID, MODEL_REGISTRY, get_available_models, get_model_spec
from options_config import (
    OPTIONS_REGISTRY,
    ProcessingOptions,
    generate_options_reference_html,
    validate_processing_options,
)
from system_info import assess_model_compatibility, get_system_specs
from test_framework import run_all_rules

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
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
    .download-section {
        background-color: #f4f7fb;
        border: 1px solid #d0d7de;
        border-radius: 8px;
        padding: 1rem;
        margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Session State Initialization & Validation
# ---------------------------------------------------------
def init_session_state() -> None:
    """Initializes and recovers all required session state variables."""
    defaults: Dict[str, Any] = {
        # Single Document State
        "single_result": None,
        "single_file_name": None,
        "single_file_bytes": None,
        "single_file_size": 0,
        "last_downloaded_format": None,
        # Compare Tab State
        "compare_result_500m": None,
        "compare_result_2b": None,
        "compare_file_name": None,
        # Batch Tab State
        "batch_results": None,
        # Test Suite State
        "rule_report": None,
        # History
        "conversion_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


@st.cache_resource
def get_hardware_specs():
    return get_system_specs()


specs = get_hardware_specs()

# ---------------------------------------------------------
# Sidebar Configuration & Advanced Options
# ---------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Engine Settings")

    available_models = get_available_models()
    model_options = {m.model_id: m.display_name for m in available_models}

    selected_model_id = st.selectbox(
        "Default Granite Model",
        options=list(model_options.keys()),
        format_func=lambda x: model_options[x],
        index=0,
        key="cfg_model_id",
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
        key="cfg_device",
    )

    # Precision
    selected_dtype = st.selectbox(
        "Tensor Precision",
        options=["auto", "float32", "float16", "bfloat16"],
        index=0,
        help="float16/bfloat16 saves ~50% VRAM/RAM on compatible accelerators.",
        key="cfg_dtype",
    )

    st.divider()

    # Advanced Tuning Expander
    with st.expander("🛠️ Advanced Options & Parameters", expanded=False):
        opt_scale = st.slider(
            "Render Resolution Scale",
            min_value=1.0,
            max_value=3.5,
            value=2.0,
            step=0.5,
            help="Higher scale improves OCR of small text, superscripts, and footnotes.",
            key="cfg_scale",
        )
        opt_threads = st.number_input(
            "CPU Worker Threads",
            min_value=1,
            max_value=32,
            value=min(4, specs.cpu_count_logical),
            step=1,
            key="cfg_threads",
        )
        opt_tables = st.checkbox(
            "Extract Table Structure",
            value=True,
            help="Parse rows, cols, and cells",
            key="cfg_tables",
        )
        opt_formulas = st.checkbox(
            "Extract Math Formulas (LaTeX)",
            value=True,
            help="Convert formulas to LaTeX",
            key="cfg_formulas",
        )
        opt_density = st.checkbox(
            "Density Patch Router",
            value=True,
            help="Granite dynamic token router for dense layouts",
            key="cfg_density",
        )
        opt_val_doclang = st.checkbox(
            "Validate DocLang XML",
            value=True,
            help="Run XML syntax & coordinate checks",
            key="cfg_val_doclang",
        )
        opt_strict_xml = st.checkbox(
            "Strict XML Enforcement",
            value=False,
            help="Fail conversion on XML errors",
            key="cfg_strict_xml",
        )
        opt_clean_mem = st.checkbox(
            "Aggressive Memory Reclaim",
            value=True,
            help="Clear GPU/MPS caches after each page",
            key="cfg_clean_mem",
        )

        opt_page_range = st.text_input(
            "Page Range (Optional)",
            value="",
            placeholder="e.g. 1-3,5,8-10",
            key="cfg_page_range",
        )
        opt_max_pages = st.number_input(
            "Max Pages Limit",
            min_value=0,
            max_value=500,
            value=0,
            help="0 for all pages",
            key="cfg_max_pages",
        )

        opt_exports = st.multiselect(
            "Output Formats to Generate",
            options=["md", "html", "dclx", "json"],
            default=["md", "html", "dclx", "json"],
            key="cfg_exports",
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
        st.success("**Apple Silicon:** MPS / Unified Memory (Auto Fallback)")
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


# Build Active ProcessingOptions
active_app_options = ProcessingOptions(
    model_id=selected_model_id,
    device=selected_device,
    torch_dtype=selected_dtype,
    scale=opt_scale,
    num_threads=int(opt_threads),
    do_table_structure=opt_tables,
    do_formula_enrichment=opt_formulas,
    density_router=opt_density,
    validate_doclang=opt_val_doclang,
    strict_xml=opt_strict_xml,
    clean_memory_after_page=opt_clean_mem,
    page_range=opt_page_range if opt_page_range.strip() else None,
    max_pages=int(opt_max_pages) if opt_max_pages > 0 else None,
    export_formats=opt_exports if opt_exports else ["md", "json"],
)

# ---------------------------------------------------------
# Main Page Layout
# ---------------------------------------------------------
st.markdown('<div class="main-title">IBM Granite Docling V2 Studio</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">High-fidelity document conversion and understanding powered by IBM Granite Vision-Language Models & Docling</div>',
    unsafe_allow_html=True,
)

tab_single, tab_compare, tab_batch, tab_doctor, tab_options_guide = st.tabs([
    "📄 Single Document",
    "⚖️ Model Comparison (500M vs 2B)",
    "📦 Batch Processing",
    "🩺 System Doctor & Benchmarks",
    "📖 Options Reference Guide",
])

processor = DocumentProcessor(
    default_model_id=selected_model_id,
    device=selected_device,
    output_base_dir="output",
    default_options=active_app_options,
)


def record_download(fmt: str) -> None:
    """Callback to track downloads without resetting conversion context."""
    st.session_state["last_downloaded_format"] = fmt


# ---------------------------------------------------------
# Tab 1: Single Document Conversion
# ---------------------------------------------------------
with tab_single:
    st.subheader("Convert Document to Structured Formats (Markdown, HTML, DCLX)")

    uploaded_file = st.file_uploader(
        "Upload document (PDF, PNG, JPG, WebP, TIFF, DOCX, PPTX)",
        type=[ext.replace(".", "") for ext in SUPPORTED_EXTENSIONS],
        key="single_uploader",
    )

    # When a new file is uploaded, retain its bytes and metadata in session state
    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        if st.session_state.get("single_file_name") != uploaded_file.name:
            st.session_state["single_file_name"] = uploaded_file.name
            st.session_state["single_file_bytes"] = file_bytes
            st.session_state["single_file_size"] = len(file_bytes)

    col_btn, col_clear = st.columns([1, 5])
    with col_btn:
        start_convert = st.button("🚀 Process Document", type="primary", use_container_width=True)
    with col_clear:
        if st.session_state.get("single_result") is not None:
            if st.button("🗑️ Clear Results", help="Reset conversion results and start fresh"):
                st.session_state["single_result"] = None
                st.session_state["single_file_name"] = None
                st.session_state["single_file_bytes"] = None
                st.rerun()

    # Trigger conversion
    if uploaded_file and start_convert:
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
            options=active_app_options,
            progress_callback=update_progress,
        )

        progress_bar.progress(1.0)
        status_text.empty()

        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

        # Store in session state for persistence across downloads & reruns
        st.session_state["single_result"] = res
        if res.success:
            st.session_state["conversion_history"].append({
                "file_name": uploaded_file.name,
                "model_name": res.model_name,
                "duration": res.duration_seconds,
                "pages": res.num_pages,
                "timestamp": res.json_metadata.get("timestamp", ""),
            })

    # Render results from session state if available
    saved_res: Optional[ConversionResult] = st.session_state.get("single_result")

    if saved_res is not None:
        file_display_name = st.session_state.get("single_file_name") or saved_res.file_name

        if saved_res.success:
            st.success(
                f"✓ Document: `{file_display_name}` | Converted in {saved_res.duration_seconds:.2f}s "
                f"using {saved_res.model_name} on {saved_res.device_used.upper()}"
            )

            # Telemetry Metrics
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Execution Time", f"{saved_res.duration_seconds:.2f} s")
            col2.metric("Pages Processed", saved_res.num_pages)
            col3.metric("RAM Used", f"{saved_res.ram_usage_mb:.1f} MB")
            col4.metric("Device", saved_res.device_used.upper())

            # Persistent Download Section
            st.markdown('<div class="download-section">', unsafe_allow_html=True)
            st.markdown("### 📥 Multi-Format Downloads")
            col_d1, col_d2, col_d3, col_d4 = st.columns(4)
            stem_name = Path(file_display_name).stem

            with col_d1:
                st.download_button(
                    "📄 Download Markdown (.md)",
                    data=saved_res.markdown_content,
                    file_name=f"{stem_name}.md",
                    mime="text/markdown",
                    use_container_width=True,
                    key="dl_btn_md",
                    on_click=record_download,
                    args=("markdown",),
                )
            with col_d2:
                if saved_res.html_content:
                    st.download_button(
                        "🌐 Download HTML (.html)",
                        data=saved_res.html_content,
                        file_name=f"{stem_name}.html",
                        mime="text/html",
                        use_container_width=True,
                        key="dl_btn_html",
                        on_click=record_download,
                        args=("html",),
                    )
                else:
                    st.info("HTML not enabled")
            with col_d3:
                if saved_res.dclx_content:
                    st.download_button(
                        "🏷️ Download DCLX (.dclx)",
                        data=saved_res.dclx_content,
                        file_name=f"{stem_name}.dclx",
                        mime="application/xml",
                        use_container_width=True,
                        key="dl_btn_dclx",
                        on_click=record_download,
                        args=("dclx",),
                    )
                else:
                    st.info("DCLX not generated")
            with col_d4:
                st.download_button(
                    "📊 Download Metadata (.json)",
                    data=json.dumps(saved_res.to_dict(), indent=2),
                    file_name=f"{stem_name}_metadata.json",
                    mime="application/json",
                    use_container_width=True,
                    key="dl_btn_json",
                    on_click=record_download,
                    args=("json",),
                )
            st.markdown("</div>", unsafe_allow_html=True)

            if st.session_state.get("last_downloaded_format"):
                st.caption(f"ℹ️ Last downloaded format: `{st.session_state['last_downloaded_format']}`")

            # Output views
            view_tab_md, view_tab_html, view_tab_dclx, view_tab_raw, view_tab_val, view_tab_meta = st.tabs([
                "Rendered Markdown",
                "Rendered HTML",
                "DocLang / DCLX Tokens",
                "Raw Markdown",
                "XML / Bounding Box Validation",
                "Metadata & Telemetry",
            ])

            with view_tab_md:
                st.markdown(saved_res.markdown_content)

            with view_tab_html:
                if saved_res.html_content:
                    st.components.v1.html(saved_res.html_content, height=500, scrolling=True)
                else:
                    st.info("HTML output was not enabled in options.")

            with view_tab_dclx:
                if saved_res.dclx_content:
                    st.code(saved_res.dclx_content, language="xml")
                else:
                    st.info("No raw DocLang/DCLX tags produced for this input.")

            with view_tab_raw:
                st.code(saved_res.markdown_content, language="markdown")

            with view_tab_val:
                if saved_res.doclang_validation:
                    is_val = saved_res.doclang_validation.get("is_valid_xml", False)
                    if is_val:
                        st.success("✓ All DocLang XML tags, coordinate boundaries [0, 1000], and bounding boxes are valid.")
                    else:
                        st.warning("DocLang validation found warnings:")
                    st.json(saved_res.doclang_validation)
                else:
                    st.info("DocLang validation was not executed.")

            with view_tab_meta:
                st.json(saved_res.to_dict())

            if saved_res.output_dir:
                st.info(f"Artifacts saved locally to `{saved_res.output_dir}`")
        else:
            st.error(f"Conversion failed: {saved_res.error_message}")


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

    col_cmp_btn, col_cmp_clear = st.columns([1, 5])
    with col_cmp_btn:
        start_compare = st.button("⚡ Run Comparative Analysis", type="primary")
    with col_cmp_clear:
        if st.session_state.get("compare_result_500m") is not None:
            if st.button("🗑️ Clear Comparison", help="Reset comparison state"):
                st.session_state["compare_result_500m"] = None
                st.session_state["compare_result_2b"] = None
                st.session_state["compare_file_name"] = None
                st.rerun()

    if compare_file and start_compare:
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
            options=active_app_options,
            progress_callback=update_compare_progress,
        )

        progress_bar.progress(1.0)
        status_text.empty()
        tmp_path.unlink(missing_ok=True)

        st.session_state["compare_result_500m"] = res_500m
        st.session_state["compare_result_2b"] = res_2b
        st.session_state["compare_file_name"] = compare_file.name

    # Display comparison from session state
    saved_500m: Optional[ConversionResult] = st.session_state.get("compare_result_500m")
    saved_2b: Optional[ConversionResult] = st.session_state.get("compare_result_2b")

    if saved_500m and saved_2b:
        st.subheader("📊 Performance & Resource Comparison")
        col_m1, col_m2, col_m3 = st.columns(3)

        speedup = (
            round((saved_2b.duration_seconds / saved_500m.duration_seconds), 2)
            if saved_500m.duration_seconds > 0
            else 1.0
        )
        col_m1.metric("500M Duration", f"{saved_500m.duration_seconds:.2f} s")
        col_m2.metric(
            "2B Duration",
            f"{saved_2b.duration_seconds:.2f} s",
            delta=f"{speedup}x speed diff" if speedup != 1.0 else None,
        )
        col_m3.metric("RAM Delta (500M vs 2B)", f"{saved_500m.ram_usage_mb:.0f} MB / {saved_2b.ram_usage_mb:.0f} MB")

        # Side by side visual inspection
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("### 🔹 Granite Docling V2 (500M)")
            st.caption("High speed, compact footprint (~18.5 pages/s)")
            st.markdown(saved_500m.markdown_content)

        with col_right:
            st.markdown("### 🔸 Granite Docling V2 (2B)")
            st.caption("Maximum accuracy, rich formula & table resolution")
            st.markdown(saved_2b.markdown_content)

        # Diff View
        with st.expander("🔍 Show Textual Diff", expanded=True):
            lines_a = saved_500m.markdown_content.splitlines(keepends=True)
            lines_b = saved_2b.markdown_content.splitlines(keepends=True)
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
            options=active_app_options,
            progress_callback=update_batch,
        )

        progress_bar.progress(100)
        status_text.empty()

        st.session_state["batch_results"] = batch_results
        st.success(f"✓ Completed batch conversion for {len(batch_results)} files!")

    saved_batch: Optional[List[ConversionResult]] = st.session_state.get("batch_results")
    if saved_batch:
        st.subheader("📋 Batch Results Summary")
        table_data = []
        for r in saved_batch:
            table_data.append({
                "File Name": r.file_name,
                "Status": "Success" if r.success else "Failed",
                "Pages": r.num_pages,
                "Time (s)": round(r.duration_seconds, 2),
                "Output Folder": r.output_dir or "N/A",
                "DocLang Valid": "✓" if r.doclang_validation and r.doclang_validation.get("is_valid_xml") else "N/A",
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

    st.divider()
    st.subheader("🧪 Run Rule-Based Validation & Test Suite")
    st.write("Execute automated regression and performance rules directly from the Studio.")

    if st.button("▶ Run All 10 Test Suite Rules", type="secondary"):
        with st.spinner("Running rule test suite..."):
            rule_report = run_all_rules()
            st.session_state["rule_report"] = rule_report

    saved_rule_report = st.session_state.get("rule_report")
    if saved_rule_report:
        st.success(
            f"Execution Completed in {saved_rule_report.total_duration_seconds:.2f}s | "
            f"Success Rate: {saved_rule_report.success_rate}%"
        )
        rule_table = []
        for r in saved_rule_report.results:
            rule_table.append({
                "Rule ID": r.rule_id,
                "Title": r.title,
                "Status": r.status.value.upper(),
                "Latency (s)": round(r.duration_seconds, 3),
                "RAM (MB)": round(r.memory_mb, 1),
                "Details": r.details,
            })
        st.dataframe(rule_table, use_container_width=True)


# ---------------------------------------------------------
# Tab 5: Complete Options Reference Guide
# ---------------------------------------------------------
with tab_options_guide:
    st.subheader("📖 Complete Options & Configuration Reference Guide")
    st.write(
        "Explore all configurable parameters, data types, defaults, and CLI mappings "
        "supported by the IBM Granite Docling V2 engine."
    )

    opt_rows = []
    for opt in OPTIONS_REGISTRY:
        opt_rows.append({
            "Option Name": opt.name,
            "CLI Flag": opt.cli_flag,
            "Category": opt.category,
            "Type": opt.data_type,
            "Default": str(opt.default_value),
            "Description": opt.description,
            "Example": opt.example,
        })
    st.dataframe(opt_rows, use_container_width=True)

    if st.button("📄 Export Standalone HTML Options Guide"):
        html_out = generate_options_reference_html()
        out_file = Path("Docs/OptionsReference.html")
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(html_out)
        st.success(f"Saved complete HTML options manual to `{out_file}`")
