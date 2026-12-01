"""Unit tests for the DocLang & XML structure validator."""

from doclang_validator import DocLangValidationResult, DocLangValidator, LocationCoordinate, PictureElement, TextElement


def test_location_coordinate_validation():
    valid_loc = LocationCoordinate([10, 20, 100, 200])
    assert valid_loc.is_valid_bbox is True

    invalid_len = LocationCoordinate([10, 20, 100])
    assert invalid_len.is_valid_bbox is False

    invalid_coords = LocationCoordinate([100, 200, 10, 20])
    assert invalid_coords.is_valid_bbox is False


def test_elements_validation():
    pic = PictureElement(label="natural_image", layer="background", locations=[0, 0, 511, 511])
    assert pic.is_valid is True

    txt = TextElement(text="Sample parsed text", locations=[18, 19, 479, 47])
    assert txt.is_valid is True


def test_doclang_parse_and_validate_empty():
    res = DocLangValidator.parse_and_validate("")
    assert res.is_valid_xml is False
    assert res.is_schema_compliant is False


def test_doclang_parse_and_validate_full_xml():
    xml_data = """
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
    res = DocLangValidator.parse_and_validate(xml_data, expected_texts=["YOU DON'T STOP FLYING", "WHEN YOU GET OLD"])
    assert res.is_valid_xml is True
    assert res.is_schema_compliant is True
    assert len(res.picture_elements) == 1
    assert len(res.text_elements) == 2
    assert res.coordinate_accuracy_passed is True
    assert "YOU DON'T STOP FLYING" in res.detected_texts
    assert "WHEN YOU GET OLD" in res.detected_texts


def test_doclang_regex_fallback():
    malformed_xml = """
    <picture>
        <label value="header_logo"/>
        <location value="0"/><location value="0"/><location value="100"/><location value="100"/>
    </picture>
    <text>
        <location value="10"/><location value="10"/><location value="50"/><location value="50"/>
        <![CDATA[FALLBACK TEXT]]>
    </text>
    <unclosed_tag>
    """
    res = DocLangValidator.parse_and_validate(malformed_xml, expected_texts=["FALLBACK TEXT"])
    assert len(res.picture_elements) >= 1
    assert len(res.text_elements) >= 1
    assert "FALLBACK TEXT" in res.detected_texts

def test_doclang_instance_validate_method():
    validator = DocLangValidator()
    res = validator.validate("<document><text><location value='0'/><location value='0'/><location value='10'/><location value='10'/>Hello</text></document>")
    assert res.total_elements >= 1
    assert "Hello" in res.detected_texts
