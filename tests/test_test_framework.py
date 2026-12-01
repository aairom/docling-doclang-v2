"""Unit tests for test_framework module and execution orchestrator."""

from test_framework import (
    Priority,
    RuleStatus,
    TestCategory,
    TestingRuleEngine,
    run_all_rules,
)


def test_test_framework_run_all_rules():
    report = run_all_rules()
    assert report.total_rules >= 10
    assert report.failed_rules == 0
    assert report.passed_rules >= 8


def test_test_framework_engine_structure():
    engine = TestingRuleEngine()
    assert len(engine.rules) >= 10
    assert "RULE-001-DEVICE-DETECTION" in engine.rules
    assert "RULE-010-DOCLANG-XML-VALIDATION" in engine.rules
