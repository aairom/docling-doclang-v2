"""Command-line interface for IBM Granite Docling document conversion.

Allows converting single files, running batch directories, comparing models,
and checking system hardware diagnostics.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from converter import SUPPORTED_EXTENSIONS, DocumentProcessor
from models import DEFAULT_MODEL_ID, MODEL_REGISTRY, get_available_models, get_model_spec
from system_info import assess_model_compatibility, get_system_specs

console = Console()


@click.group()
def main() -> None:
    """IBM Granite Docling Document Processing CLI."""
    pass


@main.command(name="doctor")
def doctor_cmd() -> None:
    """Detects system hardware and analyzes model compatibility."""
    specs = get_system_specs()

    table = Table(title="System Hardware Profile", show_header=True, header_style="bold cyan")
    table.add_column("Property", style="dim")
    table.add_column("Value", style="bold")

    table.add_row("Platform", f"{specs.platform_name} ({specs.machine_arch})")
    table.add_row("CPU Cores", f"{specs.cpu_count_physical} Phys / {specs.cpu_count_logical} Logical")
    table.add_row("System RAM", f"{specs.ram_available_gb} GB Free / {specs.ram_total_gb} GB Total")
    table.add_row("CUDA GPU", specs.cuda_device_name or "None")
    if specs.has_cuda:
        table.add_row("CUDA VRAM", f"{specs.cuda_vram_gb} GB")
    table.add_row("Intel XPU", specs.xpu_device_name or ("Active" if specs.has_xpu else "None"))
    table.add_row("Apple MPS", "Active" if specs.has_mps else "No")
    table.add_row("Recommended Device", specs.recommended_device.upper())
    table.add_row("Recommended Precision", specs.recommended_dtype)

    console.print(table)

    model_table = Table(title="Granite Docling Model Compatibility", show_header=True, header_style="bold green")
    model_table.add_column("Model", style="bold")
    model_table.add_column("Parameters")
    model_table.add_column("Est. RAM")
    model_table.add_column("Status")
    model_table.add_column("Notes")

    for spec in get_available_models():
        eval_res = assess_model_compatibility(spec.model_id, specs)
        status_color = "green" if eval_res.status == "optimal" else ("yellow" if eval_res.status == "warning" else "red")
        model_table.add_row(
            spec.model_id,
            spec.parameter_count,
            f"~{spec.estimated_ram_gb} GB",
            f"[{status_color}]{eval_res.status.upper()}[/{status_color}]",
            eval_res.message,
        )

    console.print(model_table)


@main.command(name="convert")
@click.argument("source", type=click.Path(exists=True, readable=True))
@click.option("--model", "-m", default=DEFAULT_MODEL_ID, help="Granite Docling model ID or alias (500m, 2b, 258m)")
@click.option("--device", "-d", default="auto", type=click.Choice(["auto", "cuda", "mps", "xpu", "cpu"]), help="Compute device")
@click.option("--output-dir", "-o", default="output", help="Directory to save converted markdown & metadata")
def convert_cmd(source: str, model: str, device: str, output_dir: str) -> None:
    """Converts a document (PDF, PNG, JPG, WebP, etc.) to structured Markdown."""
    src_path = Path(source)
    processor = DocumentProcessor(output_base_dir=output_dir)

    console.print(f"[bold blue]Processing:[/bold blue] {src_path.name}")
    console.print(f"[dim]Model: {model} | Device: {device}[/dim]")

    res = processor.convert_document(
        source_path=src_path,
        model_id=model,
        device=device,
        save_output=True,
    )

    if res.success:
        console.print(
            Panel.fit(
                f"[bold green]✓ Conversion Successful![/bold green]\n"
                f"Pages: {res.num_pages}\n"
                f"Execution Time: {res.duration_seconds:.2f} s\n"
                f"Device Used: {res.device_used.upper()}\n"
                f"RAM Usage: {res.ram_usage_mb:.1f} MB\n"
                f"Output Saved: {res.saved_markdown_path}",
                title="Result Summary",
            )
        )
    else:
        console.print(f"[bold red]✕ Error:[/bold red] {res.error_message}")
        sys.exit(1)


@main.command(name="compare")
@click.argument("source", type=click.Path(exists=True, readable=True))
@click.option("--device", "-d", default="auto", type=click.Choice(["auto", "cuda", "mps", "xpu", "cpu"]), help="Compute device")
@click.option("--output-dir", "-o", default="output", help="Directory to save outputs")
def compare_cmd(source: str, device: str, output_dir: str) -> None:
    """Compares outputs between Granite Docling V2 500M and 2B models."""
    src_path = Path(source)
    processor = DocumentProcessor(output_base_dir=output_dir)

    console.print(f"[bold yellow]Comparing Models on:[/bold yellow] {src_path.name}")

    res_500m, res_2b = processor.compare_models(
        source_path=src_path,
        model_a_id="ibm-granite/granite-docling-v2-500m",
        model_b_id="ibm-granite/granite-docling-v2-2b",
        device=device,
    )

    table = Table(title=f"Comparison: 500M vs 2B on '{src_path.name}'", show_header=True)
    table.add_column("Metric", style="bold")
    table.add_column("Granite V2 500M", style="cyan")
    table.add_column("Granite V2 2B", style="magenta")

    table.add_row("Status", "Success" if res_500m.success else "Failed", "Success" if res_2b.success else "Failed")
    table.add_row("Device Used", res_500m.device_used.upper(), res_2b.device_used.upper())
    table.add_row("Execution Time", f"{res_500m.duration_seconds:.2f} s", f"{res_2b.duration_seconds:.2f} s")
    table.add_row("RAM Used", f"{res_500m.ram_usage_mb:.1f} MB", f"{res_2b.ram_usage_mb:.1f} MB")
    table.add_row("Output Folder", res_500m.output_dir or "N/A", res_2b.output_dir or "N/A")

    console.print(table)


@main.command(name="batch")
@click.argument("input_folder", default="input", type=click.Path(exists=True, file_okay=False))
@click.option("--model", "-m", default=DEFAULT_MODEL_ID, help="Granite Docling model ID")
@click.option("--device", "-d", default="auto", type=click.Choice(["auto", "cuda", "mps", "xpu", "cpu"]))
@click.option("--output-dir", "-o", default="output", help="Directory to save outputs")
def batch_cmd(input_folder: str, model: str, device: str, output_dir: str) -> None:
    """Batch converts all supported documents in input_folder."""
    in_dir = Path(input_folder)
    valid_files = [f for f in in_dir.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS]

    if not valid_files:
        console.print(f"[yellow]No supported document files found in '{in_dir}'.[/yellow]")
        return

    console.print(f"[bold cyan]Found {len(valid_files)} documents to convert in '{in_dir}'...[/bold cyan]")
    processor = DocumentProcessor(output_base_dir=output_dir)

    results = processor.batch_convert(valid_files, model_id=model, device=device)

    summary_table = Table(title="Batch Processing Results")
    summary_table.add_column("File")
    summary_table.add_column("Status")
    summary_table.add_column("Device")
    summary_table.add_column("Pages")
    summary_table.add_column("Duration")

    for r in results:
        status_styled = "[green]OK[/green]" if r.success else "[red]FAIL[/red]"
        summary_table.add_row(r.file_name, status_styled, r.device_used.upper(), str(r.num_pages), f"{r.duration_seconds:.2f}s")

    console.print(summary_table)


if __name__ == "__main__":
    main()
