"""DocLang & XML Structure Validator for IBM Granite Docling V2.

Validates raw DocLang / XML tags (e.g. <picture>, <label>, <layer>, <location>, <text>, CDATA,
coordinates, bounding boxes, reading order, and element nesting).
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("doclang_validator")


@dataclass
class LocationCoordinate:
    """Bounding box coordinate values (top, left, bottom, right or x1, y1, x2, y2)."""

    values: List[int]

    @property
    def is_valid_bbox(self) -> bool:
        """Coordinates must be non-negative and bottom/right >= top/left."""
        if len(self.values) != 4:
            return False
        return all(v >= 0 for v in self.values) and self.values[2] >= self.values[0] and self.values[3] >= self.values[1]


@dataclass
class PictureElement:
    """Parsed <picture> element containing label, layer, and coordinates."""

    label: Optional[str] = None
    layer: Optional[str] = None
    locations: List[int] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return bool(self.label and len(self.locations) == 4)


@dataclass
class TextElement:
    """Parsed <text> element containing locations and text/CDATA content."""

    text: str = ""
    is_cdata: bool = False
    locations: List[int] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return bool(self.text.strip() and len(self.locations) == 4)


@dataclass
class DocLangValidationResult:
    """Detailed summary of DocLang XML schema and semantic validation."""

    is_valid_xml: bool
    is_schema_compliant: bool
    picture_elements: List[PictureElement]
    text_elements: List[TextElement]
    total_elements: int
    validation_errors: List[str]
    detected_texts: List[str]
    coordinate_accuracy_passed: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid_xml": self.is_valid_xml,
            "is_schema_compliant": self.is_schema_compliant,
            "picture_count": len(self.picture_elements),
            "text_count": len(self.text_elements),
            "total_elements": self.total_elements,
            "validation_errors": self.validation_errors,
            "detected_texts": self.detected_texts,
            "coordinate_accuracy_passed": self.coordinate_accuracy_passed,
        }


class DocLangValidator:
    """Parses and validates raw DocLang XML structures produced by Granite Docling models."""

    def validate(self, raw_xml: str, expected_texts: Optional[List[str]] = None) -> DocLangValidationResult:
        """Instance method alias to validate raw DocLang / XML content."""
        return self.parse_and_validate(raw_xml, expected_texts)

    @staticmethod
    def parse_and_validate(raw_xml: str, expected_texts: Optional[List[str]] = None) -> DocLangValidationResult:
        """Validates raw DocLang / XML content against structure rules and coordinates."""
        errors: List[str] = []
        pictures: List[PictureElement] = []
        texts: List[TextElement] = []
        extracted_strings: List[str] = []

        if not raw_xml or not raw_xml.strip():
            return DocLangValidationResult(
                is_valid_xml=False,
                is_schema_compliant=False,
                picture_elements=[],
                text_elements=[],
                total_elements=0,
                validation_errors=["Empty XML/DocTags content."],
                detected_texts=[],
                coordinate_accuracy_passed=False,
            )

        # Wrap in root if not present to ensure standard XML parsing
        wrapped_xml = raw_xml.strip()
        if not wrapped_xml.startswith("<doclang>") and not wrapped_xml.startswith("<root>"):
            wrapped_xml = f"<doclang>{wrapped_xml}</doclang>"

        is_valid_xml = True
        try:
            root = ET.fromstring(wrapped_xml)
        except ET.ParseError as pe:
            is_valid_xml = False
            errors.append(f"XML Parsing Error: {pe}")
            # Try regex fallback parsing if strict XML parsing fails
            return DocLangValidator._regex_fallback_parse(raw_xml, expected_texts, errors)

        # 1. Parse <picture> elements
        for pic in root.findall(".//picture"):
            label_el = pic.find("label")
            layer_el = pic.find("layer")
            loc_els = pic.findall("location")

            label = label_el.get("value") if label_el is not None else None
            layer = layer_el.get("value") if layer_el is not None else None
            loc_vals: List[int] = []

            for loc in loc_els:
                val = loc.get("value")
                if val and val.isdigit():
                    loc_vals.append(int(val))

            pe = PictureElement(label=label, layer=layer, locations=loc_vals)
            if not pe.is_valid:
                errors.append(f"Invalid <picture> element structure (label={label}, locations={loc_vals})")
            pictures.append(pe)

        # 2. Parse <text> elements
        for txt_node in root.findall(".//text"):
            loc_els = txt_node.findall("location")
            loc_vals = []
            for loc in loc_els:
                val = loc.get("value")
                if val and val.isdigit():
                    loc_vals.append(int(val))

            # Extract inner text (ignoring location child tags)
            raw_node_text = "".join(txt_node.itertext()).strip()
            # Remove any residual location text if present
            cleaned_text = re.sub(r"\s+", " ", raw_node_text).strip()

            te = TextElement(text=cleaned_text, locations=loc_vals)
            if not te.is_valid:
                errors.append(f"Invalid <text> element: missing coordinates or empty content.")
            texts.append(te)
            if cleaned_text:
                extracted_strings.append(cleaned_text)

        # 3. Coordinate accuracy and bounds checking
        coord_passed = True
        for elem in pictures + texts:
            if len(elem.locations) == 4:
                loc = LocationCoordinate(elem.locations)
                if not loc.is_valid_bbox:
                    coord_passed = False
                    errors.append(f"Coordinate validation failed for bounding box: {elem.locations}")

        # 4. Expected text containment validation
        if expected_texts:
            full_corpus = " ".join(extracted_strings).upper()
            for exp in expected_texts:
                if exp.upper() not in full_corpus:
                    errors.append(f"Expected phrase '{exp}' not found in DocLang text nodes.")

        is_compliant = (len(errors) == 0 and is_valid_xml and (len(pictures) > 0 or len(texts) > 0))

        return DocLangValidationResult(
            is_valid_xml=is_valid_xml,
            is_schema_compliant=is_compliant,
            picture_elements=pictures,
            text_elements=texts,
            total_elements=len(pictures) + len(texts),
            validation_errors=errors,
            detected_texts=extracted_strings,
            coordinate_accuracy_passed=coord_passed,
        )

    @staticmethod
    def _regex_fallback_parse(
        raw_xml: str, expected_texts: Optional[List[str]], initial_errors: List[str]
    ) -> DocLangValidationResult:
        """Regex-based parser for slightly malformed DocLang streams or raw token dumps."""
        pictures = []
        texts = []
        detected_strings = []

        # Find picture blocks
        pic_blocks = re.findall(r"<picture>(.*?)</picture>", raw_xml, re.DOTALL)
        for pb in pic_blocks:
            label_match = re.search(r'<label\s+value="([^"]+)"', pb)
            locs = [int(v) for v in re.findall(r'<location\s+value="(\d+)"', pb)]
            label = label_match.group(1) if label_match else None
            pictures.append(PictureElement(label=label, locations=locs))

        # Find text blocks and CDATA
        text_blocks = re.findall(r"<text>(.*?)</text>", raw_xml, re.DOTALL)
        for tb in text_blocks:
            locs = [int(v) for v in re.findall(r'<location\s+value="(\d+)"', tb)]
            # Extract CDATA or plain text
            cdata_match = re.search(r"<!\[CDATA\[(.*?)\]\]>", tb, re.DOTALL)
            if cdata_match:
                content = cdata_match.group(1).strip()
            else:
                # Strip all XML tags
                content = re.sub(r"<[^>]+>", "", tb).strip()

            if content:
                texts.append(TextElement(text=content, locations=locs))
                detected_strings.append(content)

        coord_passed = all(len(el.locations) == 4 for el in pictures + texts)

        return DocLangValidationResult(
            is_valid_xml=False,
            is_schema_compliant=len(texts) > 0,
            picture_elements=pictures,
            text_elements=texts,
            total_elements=len(pictures) + len(texts),
            validation_errors=initial_errors,
            detected_texts=detected_strings,
            coordinate_accuracy_passed=coord_passed,
        )
