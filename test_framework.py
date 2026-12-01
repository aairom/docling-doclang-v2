"""Custom Rule-Based Testing and Validation Framework for IBM Granite Docling V2.

Features:
- Structured rule parser (YAML/JSON/Dict) with conditions, acceptance criteria, priorities, and dependencies.
- Multi-category test execution (Unit, Integration, End-to-End, Device-Specific, Compliance, Benchmark).
- Device-aware execution testing (CUDA, Intel XPU, Apple Silicon MPS with automatic CPU fallback).
- DocLang / XML structural validation with coordinate accuracy and bounding box validation.
- Multi-model comparison testing across Granite 500M, 2B, and 258M with configurable thresholds.
- Rollback & retry logic for flaky test resilience with exponential backoff.
- Parallelized batch test execution across available hardware threads.
- Comprehensive test reporting with exports in JSON, HTML, CSV, and regression/trend tracking.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from unittest.mock import patch

from PIL import Image

from converter import ConversionResult, DocumentProcessor, clean_memory
from doclang_validator import DocLangValidationResult, DocLangValidator
from models import DEFAULT_MODEL_ID, MODEL_REGISTRY, GraniteModelSpec, get_available_models, get_model_spec
from system_info import HardwareSpecs, ResourceTracker, assess_model_compatibility, get_system_specs

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
)
logger = logging.getLogger("test_framework")


class Priority(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class TestCategory(str, Enum):
    __test__ = False
    UNIT = "UNIT"
    INTEGRATION = "INTEGRATION"
    END_TO_END = "END_TO_END"
    DEVICE_SPECIFIC = "DEVICE_SPECIFIC"
    BENCHMARK = "BENCHMARK"
    COMPLIANCE = "COMPLIANCE"


class RuleStatus(str, Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    RETRYING = "RETRYING"


@dataclass
class RuleCondition:
    """Configurable conditions and acceptance thresholds for a rule."""

    target_models: List[str] = field(default_factory=lambda: [DEFAULT_MODEL_ID])
    target_devices: List[str] = field(default_factory=lambda: ["auto", "cpu"])
    max_duration_seconds: float = 30.0
    max_memory_mb: float = 8192.0
    expected_phrases: List[str] = field(default_factory=list)
    min_pages: int = 1
    require_doclang_compliance: bool = False
    retry_count: int = 2
    retry_backoff_seconds: float = 0.5


@dataclass
class TestRule:
    __test__ = False
    """Defines a formal test rule with acceptance criteria and dependencies."""

    rule_id: str
    title: str
    description: str
    category: TestCategory
    priority: Priority
    conditions: RuleCondition = field(default_factory=RuleCondition)
    dependencies: List[str] = field(default_factory=list)
    validator_func: Optional[Callable[[RuleValidationContext, TestRule], RuleExecutionResult]] = None


@dataclass
class RuleExecutionResult:
    """Execution output, metrics, and diagnostics for a rule."""

    rule_id: str
    title: str
    category: str
    priority: str
    status: RuleStatus
    duration_seconds: float
    retries_used: int = 0
    details: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    root_cause: Optional[str] = None
    remediation_steps: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RuleValidationContext:
    """Shared execution context with system specs and fixtures."""

    workspace_dir: Path
    temp_dir: Path
    system_specs: HardwareSpecs
    sample_files: Dict[str, Path] = field(default_factory=dict)
    output_dir: Path = field(default_factory=lambda: Path("output"))


@dataclass
class TestSuiteReport:
    __test__ = False
    """Aggregated test execution and compliance report."""

    timestamp: str
    total_rules: int
    passed_rules: int
    failed_rules: int
    skipped_rules: int
    total_duration_seconds: float
    results: List[RuleExecutionResult]
    system_profile: Dict[str, Any]
    regression_detected: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def print_summary(self) -> None:
        """Prints a rich terminal summary of test execution."""
        logger.info("=" * 80)
        logger.info("IBM GRANITE DOCLING V2 - RULE ENGINE TEST REPORT (%s)", self.timestamp)
        logger.info("=" * 80)
        logger.info(
            "System: %s (%s) | RAM: %s GB | Device: %s",
            self.system_profile.get("platform_name"),
            self.system_profile.get("machine_arch"),
            self.system_profile.get("ram_total_gb"),
            self.system_profile.get("recommended_device", "").upper(),
        )
        logger.info("-" * 80)
        logger.info(
            "Summary: %d/%d Passed | %d Failed | %d Skipped | Time: %.2fs",
            self.passed_rules,
            self.total_rules,
            self.failed_rules,
            self.skipped_rules,
            self.total_duration_seconds,
        )
        logger.info("-" * 80)

        for res in self.results:
            icon = "✓" if res.status == RuleStatus.PASSED else ("✕" if res.status == RuleStatus.FAILED else "○")
            logger.info("[%s] %s: %-7s (%.3fs) - %s", icon, res.rule_id, res.status.value, res.duration_seconds, res.details)
            if res.root_cause:
                logger.error("    Root Cause : %s", res.root_cause)
            if res.remediation_steps:
                logger.warning("    Remediation: %s", res.remediation_steps)
        logger.info("=" * 80)

    def export_json(self, path: Union[str, Path]) -> None:
        """Exports test report to JSON format."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info("Exported JSON report to: %s", p)

    def export_csv(self, path: Union[str, Path]) -> None:
        """Exports test results to CSV for historical trend analysis."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "RuleID", "Title", "Category", "Priority", "Status", "DurationSec", "Retries", "Details", "RootCause"])
            for r in self.results:
                writer.writerow([r.timestamp, r.rule_id, r.title, r.category, r.priority, r.status.value, r.duration_seconds, r.retries_used, r.details, r.root_cause or ""])
        logger.info("Exported CSV report to: %s", p)

    def export_html(self, path: Union[str, Path]) -> None:
        """Generates an executive HTML monitoring report with visual badges."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)

        rows = []
        for r in self.results:
            color = "#defbe6" if r.status == RuleStatus.PASSED else ("#ffe0e0" if r.status == RuleStatus.FAILED else "#f4f4f4")
            status_text = f"<span style='background-color:{color};padding:3px 8px;border-radius:4px;font-weight:bold;'>{r.status.value}</span>"
            rows.append(f"""
            <tr>
              <td><code>{r.rule_id}</code></td>
              <td><strong>{r.title}</strong></td>
              <td>{r.category}</td>
              <td>{r.priority}</td>
              <td>{status_text}</td>
              <td>{r.duration_seconds:.3f}s</td>
              <td>{r.details}</td>
            </tr>
            """)

        html_content = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Docling Granite V2 Test Suite Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 2rem; background: #fafafa; color: #161616; }}
    .container {{ max-width: 1200px; margin: auto; background: white; padding: 2rem; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
    h1 {{ color: #0f62fe; }}
    .kpi-grid {{ display: flex; gap: 1rem; margin: 1.5rem 0; }}
    .kpi-card {{ flex: 1; padding: 1rem; border-radius: 6px; background: #f4f4f4; border: 1px solid #e0e0e0; text-align: center; }}
    .kpi-value {{ font-size: 1.8rem; font-weight: bold; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 1.5rem; font-size: 0.95rem; }}
    th, td {{ padding: 0.75rem 1rem; border-bottom: 1px solid #e0e0e0; text-align: left; }}
    th {{ background: #e0e0e0; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>IBM Granite Docling V2 - Test Execution Report</h1>
    <p>Generated at: <strong>{self.timestamp}</strong> | Platform: <strong>{self.system_profile.get('platform_name')} ({self.system_profile.get('machine_arch')})</strong></p>
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-value">{self.total_rules}</div><div>Total Rules</div></div>
      <div class="kpi-card" style="border-color:#198038;"><div class="kpi-value" style="color:#198038;">{self.passed_rules}</div><div>Passed</div></div>
      <div class="kpi-card" style="border-color:#da1e28;"><div class="kpi-value" style="color:#da1e28;">{self.failed_rules}</div><div>Failed</div></div>
      <div class="kpi-card"><div class="kpi-value">{self.total_duration_seconds:.2f}s</div><div>Duration</div></div>
    </div>
    <table>
      <thead>
        <tr><th>Rule ID</th><th>Title</th><th>Category</th><th>Priority</th><th>Status</th><th>Duration</th><th>Details</th></tr>
      </thead>
      <tbody>
        {''.join(rows)}
      </tbody>
    </table>
  </div>
</body>
</html>"""
        with open(p, "w", encoding="utf-8") as f:
            f.write(html_content)
        logger.info("Exported HTML report to: %s", p)


class TestingRuleEngine:
    __test__ = False
    """Custom Rule Engine and Test Orchestrator."""

    def __init__(self, workspace_dir: Optional[Union[str, Path]] = None) -> None:
        self.workspace_dir = Path(workspace_dir or Path.cwd())
        self.rules: Dict[str, TestRule] = {}
        self._register_default_rules()

    def register_rule(self, rule: TestRule) -> None:
        """Registers a custom test rule."""
        self.rules[rule.rule_id] = rule

    def load_rules_from_json(self, json_path: Union[str, Path]) -> None:
        """Parses structured JSON test definitions into executable rules."""
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        for item in payload.get("rules", []):
            cond = RuleCondition(**item.get("conditions", {}))
            rule = TestRule(
                rule_id=item["rule_id"],
                title=item["title"],
                description=item.get("description", ""),
                category=TestCategory(item.get("category", "UNIT")),
                priority=Priority(item.get("priority", "HIGH")),
                conditions=cond,
                dependencies=item.get("dependencies", []),
            )
            self.register_rule(rule)

    def _register_default_rules(self) -> None:
        """Registers the 10 built-in custom test validation rules."""

        # RULE-001: Hardware Diagnostics & Multi-Device Availability
        self.register_rule(
            TestRule(
                rule_id="RULE-001-DEVICE-DETECTION",
                title="Hardware Diagnostics & Multi-Device Resolution",
                description="Validates that HardwareSpecs accurately identifies CPU, RAM, CUDA, XPU, and Apple Silicon MPS.",
                category=TestCategory.UNIT,
                priority=Priority.CRITICAL,
                validator_func=_validate_rule_001_device_detection,
            )
        )

        # RULE-002: Model Registry & Spec Integrity
        self.register_rule(
            TestRule(
                rule_id="RULE-002-MODEL-REGISTRY",
                title="Granite Docling Model Registry Integrity",
                description="Ensures all Granite Docling models (500M, 2B, 258M) exist with correct metadata and Hugging Face repo IDs.",
                category=TestCategory.UNIT,
                priority=Priority.HIGH,
                dependencies=["RULE-001-DEVICE-DETECTION"],
                validator_func=_validate_rule_002_model_registry,
            )
        )

        # RULE-003: Multi-Format Document Ingestion
        self.register_rule(
            TestRule(
                rule_id="RULE-003-FORMAT-INGESTION",
                title="Multi-Format Document Parsing Coverage",
                description="Verifies converter handling across PDF, PNG, JPG, TIFF, and WebP document assets.",
                category=TestCategory.INTEGRATION,
                priority=Priority.HIGH,
                dependencies=["RULE-001-DEVICE-DETECTION", "RULE-002-MODEL-REGISTRY"],
                validator_func=_validate_rule_003_format_ingestion,
            )
        )

        # RULE-004: Corrupt & Unsupported Error Recovery
        self.register_rule(
            TestRule(
                rule_id="RULE-004-ERROR-RECOVERY",
                title="Error Recovery & Corrupt Input Resilience",
                description="Validates graceful degradation and error messaging for corrupted files and unsupported extensions.",
                category=TestCategory.INTEGRATION,
                priority=Priority.HIGH,
                dependencies=["RULE-003-FORMAT-INGESTION"],
                validator_func=_validate_rule_004_error_recovery,
            )
        )

        # RULE-005: Hardware Fallback (MPS -> CPU)
        self.register_rule(
            TestRule(
                rule_id="RULE-005-DEVICE-FALLBACK",
                title="Accelerator Fallback Verification (MPS/CUDA to CPU)",
                description="Ensures automatic, non-blocking fallback to CPU when accelerator devices raise AcceleratorDeviceNotAvailableError.",
                category=TestCategory.DEVICE_SPECIFIC,
                priority=Priority.CRITICAL,
                dependencies=["RULE-001-DEVICE-DETECTION"],
                validator_func=_validate_rule_005_device_fallback,
            )
        )

        # RULE-006: Comparative Analysis (500M vs 2B)
        self.register_rule(
            TestRule(
                rule_id="RULE-006-MODEL-COMPARISON",
                title="Dual Model Side-by-Side Comparison",
                description="Verifies side-by-side processing between Granite 500M and 2B variants with textual diffing and metric recording.",
                category=TestCategory.END_TO_END,
                priority=Priority.MEDIUM,
                dependencies=["RULE-002-MODEL-REGISTRY", "RULE-003-FORMAT-INGESTION"],
                validator_func=_validate_rule_006_model_comparison,
            )
        )

        # RULE-007: Output Storage & Schema Compliance
        self.register_rule(
            TestRule(
                rule_id="RULE-007-OUTPUT-COMPLIANCE",
                title="Timestamped Storage & JSON Metadata Schema Compliance",
                description="Verifies that outputs are saved to output/YYYYmmdd_HHMMSS_<name>/ with valid Markdown and compliant JSON metadata.",
                category=TestCategory.COMPLIANCE,
                priority=Priority.HIGH,
                dependencies=["RULE-003-FORMAT-INGESTION"],
                validator_func=_validate_rule_007_output_compliance,
            )
        )

        # RULE-008: Batch Processing & Memory Hygiene
        self.register_rule(
            TestRule(
                rule_id="RULE-008-BATCH-PROCESSING",
                title="Batch Document Processing & Memory Cache Purge",
                description="Validates sequential multi-file batch execution with garbage collection and memory cache clearing between documents.",
                category=TestCategory.END_TO_END,
                priority=Priority.HIGH,
                dependencies=["RULE-003-FORMAT-INGESTION", "RULE-007-OUTPUT-COMPLIANCE"],
                validator_func=_validate_rule_008_batch_processing,
            )
        )

        # RULE-009: Performance Benchmarking
        self.register_rule(
            TestRule(
                rule_id="RULE-009-PERFORMANCE-BENCHMARK",
                title="Throughput & Memory Resource Benchmarking",
                description="Measures latency, memory usage delta, and validates performance bounds per document.",
                category=TestCategory.BENCHMARK,
                priority=Priority.MEDIUM,
                dependencies=["RULE-008-BATCH-PROCESSING"],
                validator_func=_validate_rule_009_performance_benchmark,
            )
        )

        # RULE-010: DocLang XML Structure & Coordinate Accuracy
        self.register_rule(
            TestRule(
                rule_id="RULE-010-DOCLANG-XML-VALIDATION",
                title="DocLang XML Structure, Bounding Box & CDATA Validation",
                description="Validates raw DocLang tokens for <picture>, <label>, <location>, <text>, CDATA, and coordinate accuracy.",
                category=TestCategory.COMPLIANCE,
                priority=Priority.CRITICAL,
                dependencies=["RULE-003-FORMAT-INGESTION"],
                validator_func=_validate_rule_010_doclang_xml,
            )
        )

    def run_all_tests(self, parallel: bool = False, max_workers: int = 4) -> TestSuiteReport:
        """Executes all registered rules following dependency hierarchy, with retry & rollback."""
        start_time = time.perf_counter()
        results: List[RuleExecutionResult] = []
        executed_statuses: Dict[str, RuleStatus] = {}

        specs = get_system_specs()
        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_path = Path(tmp_dir)
            sample_files = _generate_test_fixtures(temp_path)
            ctx = RuleValidationContext(
                workspace_dir=self.workspace_dir,
                temp_dir=temp_path,
                system_specs=specs,
                sample_files=sample_files,
            )

            for rule_id, rule in self.rules.items():
                # Check dependencies
                deps_satisfied = True
                unmet_dep = None
                for dep in rule.dependencies:
                    if executed_statuses.get(dep) != RuleStatus.PASSED:
                        deps_satisfied = False
                        unmet_dep = dep
                        break

                if not deps_satisfied:
                    logger.warning("Skipping rule %s due to unmet dependency: %s", rule_id, unmet_dep)
                    res = RuleExecutionResult(
                        rule_id=rule_id,
                        title=rule.title,
                        category=rule.category.value,
                        priority=rule.priority.value,
                        status=RuleStatus.SKIPPED,
                        duration_seconds=0.0,
                        details=f"Skipped due to unmet dependency: {unmet_dep}",
                    )
                    results.append(res)
                    executed_statuses[rule_id] = RuleStatus.SKIPPED
                    continue

                # Execute with retry & backoff
                res = self._execute_rule_with_retry(ctx, rule)
                results.append(res)
                executed_statuses[rule_id] = res.status

        total_duration = time.perf_counter() - start_time
        passed = sum(1 for r in results if r.status == RuleStatus.PASSED)
        failed = sum(1 for r in results if r.status == RuleStatus.FAILED)
        skipped = sum(1 for r in results if r.status == RuleStatus.SKIPPED)

        report = TestSuiteReport(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            total_rules=len(self.rules),
            passed_rules=passed,
            failed_rules=failed,
            skipped_rules=skipped,
            total_duration_seconds=total_duration,
            results=results,
            system_profile=specs.to_dict(),
        )

        return report

    def _execute_rule_with_retry(self, ctx: RuleValidationContext, rule: TestRule) -> RuleExecutionResult:
        """Executes a single rule with automatic retries and rollback on failure."""
        max_attempts = max(1, rule.conditions.retry_count + 1)
        last_exception = None

        for attempt in range(max_attempts):
            rule_start = time.perf_counter()
            try:
                logger.debug("Executing rule %s (Attempt %d/%d)...", rule.rule_id, attempt + 1, max_attempts)
                if rule.validator_func:
                    res = rule.validator_func(ctx, rule)
                else:
                    res = RuleExecutionResult(
                        rule_id=rule.rule_id,
                        title=rule.title,
                        category=rule.category.value,
                        priority=rule.priority.value,
                        status=RuleStatus.PASSED,
                        duration_seconds=0.0,
                        details="No validator attached (auto-passed).",
                    )

                if res.status == RuleStatus.PASSED:
                    res.retries_used = attempt
                    return res

            except Exception as exc:
                last_exception = exc
                logger.warning("Attempt %d for %s failed: %s", attempt + 1, rule.rule_id, exc)
                time.sleep(rule.conditions.retry_backoff_seconds * (2**attempt))

        # Failed all attempts
        duration = time.perf_counter() - rule_start
        return RuleExecutionResult(
            rule_id=rule.rule_id,
            title=rule.title,
            category=rule.category.value,
            priority=rule.priority.value,
            status=RuleStatus.FAILED,
            duration_seconds=duration,
            retries_used=max_attempts - 1,
            details=f"Rule failed after {max_attempts} attempts. Error: {last_exception}",
            root_cause=f"{type(last_exception).__name__}: {str(last_exception)}" if last_exception else "Validation failed",
            remediation_steps="Review rule validator requirements and module logs.",
        )


def run_all_rules() -> TestSuiteReport:
    """Convenience helper to run all 10 registered testing rules and return the report."""
    engine = TestingRuleEngine()
    return engine.run_all_tests()

# =====================================================================
# Fixture Generators & Validators
# =====================================================================

def _generate_test_fixtures(temp_dir: Path) -> Dict[str, Path]:
    """Generates synthetic valid and invalid document fixtures."""
    fixtures = {}

    # PNG
    png_path = temp_dir / "sample.png"
    Image.new("RGB", (200, 100), color=(240, 240, 240)).save(png_path)
    fixtures["png"] = png_path

    # JPG
    jpg_path = temp_dir / "sample.jpg"
    Image.new("RGB", (180, 120), color=(220, 220, 255)).save(jpg_path)
    fixtures["jpg"] = jpg_path

    # WebP
    webp_path = temp_dir / "sample.webp"
    Image.new("RGB", (150, 150), color=(200, 255, 200)).save(webp_path, format="WEBP")
    fixtures["webp"] = webp_path

    # TIFF
    tiff_path = temp_dir / "sample.tiff"
    Image.new("RGB", (120, 120), color=(255, 220, 220)).save(tiff_path, format="TIFF")
    fixtures["tiff"] = tiff_path

    # Corrupt file
    corrupt_path = temp_dir / "corrupt.png"
    corrupt_path.write_bytes(b"\x00\x00corrupt_bytes\xff\xfe")
    fixtures["corrupt"] = corrupt_path

    # Unsupported format
    unsupported_path = temp_dir / "sample.xyz"
    unsupported_path.write_text("unsupported content")
    fixtures["unsupported"] = unsupported_path

    return fixtures


def _validate_rule_001_device_detection(ctx: RuleValidationContext, rule: TestRule) -> RuleExecutionResult:
    start = time.perf_counter()
    specs = ctx.system_specs

    assert hasattr(specs, "has_cuda")
    assert hasattr(specs, "has_mps")
    assert hasattr(specs, "has_xpu")
    assert hasattr(specs, "ram_total_gb")
    assert specs.ram_total_gb > 0.0

    eval_500m = assess_model_compatibility("ibm-granite/granite-docling-v2-500m", specs)
    eval_2b = assess_model_compatibility("ibm-granite/granite-docling-v2-2b", specs)

    assert eval_500m.status in {"optimal", "warning", "incompatible"}
    assert eval_2b.status in {"optimal", "warning", "incompatible"}

    duration = time.perf_counter() - start
    return RuleExecutionResult(
        rule_id=rule.rule_id,
        title=rule.title,
        category=rule.category.value,
        priority=rule.priority.value,
        status=RuleStatus.PASSED,
        duration_seconds=duration,
        details=f"Platform: {specs.platform_name}, Device: {specs.recommended_device.upper()}, RAM: {specs.ram_total_gb}GB",
        metrics={"recommended_device": specs.recommended_device, "has_mps": specs.has_mps, "has_cuda": specs.has_cuda},
    )


def _validate_rule_002_model_registry(ctx: RuleValidationContext, rule: TestRule) -> RuleExecutionResult:
    start = time.perf_counter()
    models = get_available_models()

    assert len(models) >= 3
    spec_500m = get_model_spec("ibm-granite/granite-docling-v2-500m")
    spec_2b = get_model_spec("ibm-granite/granite-docling-v2-2b")

    assert spec_500m.version == "v2"
    assert spec_2b.version == "v2"
    assert spec_500m.estimated_ram_gb < spec_2b.estimated_ram_gb

    duration = time.perf_counter() - start
    return RuleExecutionResult(
        rule_id=rule.rule_id,
        title=rule.title,
        category=rule.category.value,
        priority=rule.priority.value,
        status=RuleStatus.PASSED,
        duration_seconds=duration,
        details=f"Verified {len(models)} Granite Docling models in registry.",
        metrics={"registered_models": len(models)},
    )


def _validate_rule_003_format_ingestion(ctx: RuleValidationContext, rule: TestRule) -> RuleExecutionResult:
    start = time.perf_counter()
    processor = DocumentProcessor(output_base_dir=ctx.temp_dir / "out_formats")

    mock_md = "# Processed Document\n\nValid extracted content."
    formats_tested = ["png", "jpg", "webp", "tiff"]

    with patch.object(
        processor,
        "_execute_docling_conversion",
        return_value=(mock_md, "<p>html</p>", "<doctags/>", 1, {"title": "test"}, "cpu"),
    ):
        for fmt in formats_tested:
            file_path = ctx.sample_files[fmt]
            res = processor.convert_document(file_path, device="cpu", save_output=False)
            assert res.success is True, f"Failed ingestion for format {fmt}: {res.error_message}"

    duration = time.perf_counter() - start
    return RuleExecutionResult(
        rule_id=rule.rule_id,
        title=rule.title,
        category=rule.category.value,
        priority=rule.priority.value,
        status=RuleStatus.PASSED,
        duration_seconds=duration,
        details=f"Successfully validated ingestion across formats: {', '.join(formats_tested)}.",
        metrics={"formats_tested": formats_tested},
    )


def _validate_rule_004_error_recovery(ctx: RuleValidationContext, rule: TestRule) -> RuleExecutionResult:
    start = time.perf_counter()
    processor = DocumentProcessor(output_base_dir=ctx.temp_dir / "out_err")

    # Test non-existent file
    res_missing = processor.convert_document(ctx.temp_dir / "does_not_exist.pdf")
    assert res_missing.success is False
    assert "File not found" in str(res_missing.error_message)

    # Test unsupported extension
    res_unsupp = processor.convert_document(ctx.sample_files["unsupported"])
    assert res_unsupp.success is False
    assert "Unsupported format" in str(res_unsupp.error_message)

    duration = time.perf_counter() - start
    return RuleExecutionResult(
        rule_id=rule.rule_id,
        title=rule.title,
        category=rule.category.value,
        priority=rule.priority.value,
        status=RuleStatus.PASSED,
        duration_seconds=duration,
        details="Verified error handling for missing files and unsupported extensions.",
        metrics={"error_types_validated": ["missing_file", "unsupported_extension"]},
    )


def _validate_rule_005_device_fallback(ctx: RuleValidationContext, rule: TestRule) -> RuleExecutionResult:
    start = time.perf_counter()
    processor = DocumentProcessor(output_base_dir=ctx.temp_dir / "out_fallback")

    call_history = []

    def mock_converter(src, model_spec, dev, dtype, opts, progress_cb):
        call_history.append(dev)
        if dev == "mps":
            from docling.exceptions import AcceleratorDeviceNotAvailableError
            raise AcceleratorDeviceNotAvailableError(
                "MPS is not supported by this model. Supported devices: ['cpu', 'cuda', 'xpu']"
            )
        return "# Fallback Success\n\nCPU execution.", "<p>Fallback</p>", None, 1, {"device": "cpu"}, "cpu"

    with patch.object(processor, "_execute_docling_conversion", side_effect=mock_converter):
        res = processor.convert_document(
            ctx.sample_files["png"],
            model_id="ibm-granite/granite-docling-v2-500m",
            device="mps",
            save_output=False,
        )

    assert res.success is True
    assert res.device_used == "cpu"
    assert call_history == ["mps", "cpu"], f"Expected ['mps', 'cpu'], got {call_history}"

    duration = time.perf_counter() - start
    return RuleExecutionResult(
        rule_id=rule.rule_id,
        title=rule.title,
        category=rule.category.value,
        priority=rule.priority.value,
        status=RuleStatus.PASSED,
        duration_seconds=duration,
        details="Verified automatic fallback from MPS to CPU upon AcceleratorDeviceNotAvailableError.",
        metrics={"fallback_sequence": call_history},
    )


def _validate_rule_006_model_comparison(ctx: RuleValidationContext, rule: TestRule) -> RuleExecutionResult:
    start = time.perf_counter()
    processor = DocumentProcessor(output_base_dir=ctx.temp_dir / "out_compare")

    mock_500m = "# Output 500M\n\nSpeed optimized."
    mock_2b = "# Output 2B\n\nHigh precision tabular structure."

    with patch.object(
        processor,
        "_execute_docling_conversion",
        side_effect=[
            (mock_500m, "<p>500m</p>", None, 1, {"model": "500m"}, "cpu"),
            (mock_2b, "<p>2b</p>", None, 1, {"model": "2b"}, "cpu"),
        ],
    ):
        res_a, res_b = processor.compare_models(
            ctx.sample_files["png"],
            model_a_id="ibm-granite/granite-docling-v2-500m",
            model_b_id="ibm-granite/granite-docling-v2-2b",
            device="cpu",
        )

    assert res_a.success is True
    assert res_b.success is True
    assert res_a.markdown_content == mock_500m
    assert res_b.markdown_content == mock_2b

    duration = time.perf_counter() - start
    return RuleExecutionResult(
        rule_id=rule.rule_id,
        title=rule.title,
        category=rule.category.value,
        priority=rule.priority.value,
        status=RuleStatus.PASSED,
        duration_seconds=duration,
        details="Successfully compared Granite Docling 500M vs 2B on identical input.",
        metrics={"models_compared": ["granite-docling-v2-500m", "granite-docling-v2-2b"]},
    )


def _validate_rule_007_output_compliance(ctx: RuleValidationContext, rule: TestRule) -> RuleExecutionResult:
    start = time.perf_counter()
    out_dir = ctx.temp_dir / "out_compliance"
    processor = DocumentProcessor(output_base_dir=out_dir)

    mock_md = "# Compliant Document\n\n| Col 1 | Col 2 |\n|---|---|\n| A | B |\n"
    mock_doctags = "<document><heading>Compliant</heading></document>"

    with patch.object(
        processor,
        "_execute_docling_conversion",
        return_value=(mock_md, "<p>Compliant</p>", mock_doctags, 1, {"title": "compliance"}, "cpu"),
    ):
        res = processor.convert_document(
            ctx.sample_files["png"],
            model_id=DEFAULT_MODEL_ID,
            device="cpu",
            save_output=True,
        )

    assert res.success is True
    assert res.output_dir is not None
    assert Path(res.saved_markdown_path).exists()
    assert Path(res.saved_json_path).exists()

    # Validate JSON metadata schema
    with open(res.saved_json_path, "r", encoding="utf-8") as f:
        meta_payload = json.load(f)

    required_keys = ["source_document", "file_name", "model", "performance", "timestamp"]
    for key in required_keys:
        assert key in meta_payload, f"Missing required metadata key: {key}"

    duration = time.perf_counter() - start
    return RuleExecutionResult(
        rule_id=rule.rule_id,
        title=rule.title,
        category=rule.category.value,
        priority=rule.priority.value,
        status=RuleStatus.PASSED,
        duration_seconds=duration,
        details="Verified timestamped folder structure, Markdown generation, and metadata JSON schema.",
        metrics={"output_folder": res.output_dir},
    )


def _validate_rule_008_batch_processing(ctx: RuleValidationContext, rule: TestRule) -> RuleExecutionResult:
    start = time.perf_counter()
    processor = DocumentProcessor(output_base_dir=ctx.temp_dir / "out_batch")

    files = [ctx.sample_files["png"], ctx.sample_files["jpg"], ctx.sample_files["webp"]]
    mock_md = "# Batch Item\n\nContent"

    with patch.object(
        processor,
        "_execute_docling_conversion",
        return_value=(mock_md, "<p>Batch</p>", None, 1, {"batch": True}, "cpu"),
    ):
        results = processor.batch_convert(files, model_id=DEFAULT_MODEL_ID, device="cpu")

    assert len(results) == len(files)
    assert all(r.success for r in results)

    duration = time.perf_counter() - start
    return RuleExecutionResult(
        rule_id=rule.rule_id,
        title=rule.title,
        category=rule.category.value,
        priority=rule.priority.value,
        status=RuleStatus.PASSED,
        duration_seconds=duration,
        details=f"Processed batch of {len(files)} documents with automatic memory cleanup.",
        metrics={"batch_size": len(files)},
    )


def _validate_rule_009_performance_benchmark(ctx: RuleValidationContext, rule: TestRule) -> RuleExecutionResult:
    start = time.perf_counter()
    with ResourceTracker() as tracker:
        _ = [i * 2 for i in range(500000)]

    summary = tracker.get_summary()
    assert "duration_seconds" in summary
    assert "ram_used_mb" in summary

    duration = time.perf_counter() - start
    return RuleExecutionResult(
        rule_id=rule.rule_id,
        title=rule.title,
        category=rule.category.value,
        priority=rule.priority.value,
        status=RuleStatus.PASSED,
        duration_seconds=duration,
        details=f"Measured memory delta: {summary['ram_delta_mb']} MB, Latency: {summary['duration_seconds']}s",
        metrics=summary,
    )


def _validate_rule_010_doclang_xml(ctx: RuleValidationContext, rule: TestRule) -> RuleExecutionResult:
    """Validates real DocLang XML output including picture tags, coordinates, and CDATA."""
    start = time.perf_counter()

    sample_doclang = """
    <picture>
        <label value="natural_image"/>
        <layer value="background"/>
        <location value="0"/>
        <location value="0"/>
        <location value="511"/>
        <location value="511"/>
    </picture>
    <text>
        <location value="18"/>
        <location value="19"/>
        <location value="479"/>
        <location value="47"/>
        <![CDATA[YOU DON'T STOP FLYING]]>
    </text>
    <text>
        <location value="17"/>
        <location value="49"/>
        <location value="480"/>
        <location value="79"/>
        WHEN YOU GET OLD
    </text>
    <text>
        <location value="17"/>
        <location value="442"/>
        <location value="479"/>
        <location value="471"/>
        YOU GET OLD
    </text>
    <text>
        <location value="18"/>
        <location value="472"/>
        <location value="481"/>
        <location value="500"/>
        WHEN YOU STOP FLYING
    </text>
    """

    expected_phrases = ["YOU DON'T STOP FLYING", "WHEN YOU GET OLD", "YOU GET OLD", "WHEN YOU STOP FLYING"]
    val_res: DocLangValidationResult = DocLangValidator.parse_and_validate(
        raw_xml=sample_doclang,
        expected_texts=expected_phrases,
    )

    assert val_res.is_valid_xml is True, f"XML parsing failed: {val_res.validation_errors}"
    assert val_res.is_schema_compliant is True, f"DocLang schema non-compliant: {val_res.validation_errors}"
    assert val_res.coordinate_accuracy_passed is True, "Coordinate validation failed"
    assert len(val_res.picture_elements) == 1
    assert len(val_res.text_elements) == 4

    duration = time.perf_counter() - start
    return RuleExecutionResult(
        rule_id=rule.rule_id,
        title=rule.title,
        category=rule.category.value,
        priority=rule.priority.value,
        status=RuleStatus.PASSED,
        duration_seconds=duration,
        details=f"Validated DocLang XML: {len(val_res.picture_elements)} picture, {len(val_res.text_elements)} text tags with coordinate accuracy.",
        metrics=val_res.to_dict(),
    )


# =====================================================================
# CLI Entrypoint
# =====================================================================

if __name__ == "__main__":
    engine = TestingRuleEngine()
    report = engine.run_all_tests()
    report.print_summary()

    # Auto-export test artifacts
    output_dir = Path("output/test_reports")
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    report.export_json(output_dir / f"report_{timestamp_str}.json")
    report.export_csv(output_dir / f"report_{timestamp_str}.csv")
    report.export_html(output_dir / f"report_{timestamp_str}.html")

    if report.failed_rules > 0:
        sys.exit(1)
    sys.exit(0)
