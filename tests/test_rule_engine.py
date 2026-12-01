"""Pytest suite connecting the Custom Testing Rule Engine to standard test runners."""

from doclang_validator import DocLangValidator
from test_framework import Priority, RuleStatus, TestCategory, TestingRuleEngine


def test_rule_engine_full_suite():
    engine = TestingRuleEngine()
    report = engine.run_all_tests()

    assert report.total_rules >= 10
    assert report.failed_rules == 0, f"Failed rules: {[r.rule_id for r in report.results if r.status == RuleStatus.FAILED]}"
    assert report.passed_rules > 0


def test_rule_engine_data_structures():
    engine = TestingRuleEngine()
    assert "RULE-001-DEVICE-DETECTION" in engine.rules
    assert "RULE-005-DEVICE-FALLBACK" in engine.rules
    assert "RULE-010-DOCLANG-XML-VALIDATION" in engine.rules
    assert engine.rules["RULE-001-DEVICE-DETECTION"].priority == Priority.CRITICAL
    assert engine.rules["RULE-005-DEVICE-FALLBACK"].category == TestCategory.DEVICE_SPECIFIC
    assert engine.rules["RULE-010-DOCLANG-XML-VALIDATION"].category == TestCategory.COMPLIANCE


def test_doclang_xml_validator():
    sample_xml = """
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
    """
    res = DocLangValidator.parse_and_validate(sample_xml, expected_texts=["YOU DON'T STOP FLYING", "WHEN YOU GET OLD"])
    assert res.is_valid_xml is True
    assert res.is_schema_compliant is True
    assert len(res.picture_elements) == 1
    assert len(res.text_elements) == 2
    assert res.coordinate_accuracy_passed is True
