"""Dump paragraph and table structure from a DOCX, including Office Math text."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from lxml import etree


NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
}


def element_text(element: etree._Element) -> str:
    parts = []
    for node in element.iter():
        if etree.QName(node).localname == "t" and node.text:
            parts.append(node.text)
        elif etree.QName(node).localname in {"tab"}:
            parts.append("\t")
        elif etree.QName(node).localname in {"br", "cr"}:
            parts.append("\n")
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("docx", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with zipfile.ZipFile(args.docx) as archive:
        root = etree.fromstring(archive.read("word/document.xml"))

    body = root.find("w:body", namespaces=NS)
    records = []
    paragraph_index = 0
    table_index = 0
    for child in body:
        local = etree.QName(child).localname
        if local == "p":
            style = child.find("w:pPr/w:pStyle", namespaces=NS)
            num_id = child.find("w:pPr/w:numPr/w:numId", namespaces=NS)
            ilvl = child.find("w:pPr/w:numPr/w:ilvl", namespaces=NS)
            records.append(
                {
                    "kind": "paragraph",
                    "index": paragraph_index,
                    "style": style.get(f"{{{NS['w']}}}val") if style is not None else "",
                    "num_id": num_id.get(f"{{{NS['w']}}}val") if num_id is not None else "",
                    "ilvl": ilvl.get(f"{{{NS['w']}}}val") if ilvl is not None else "",
                    "math_count": len(child.xpath(".//m:oMath | .//m:oMathPara", namespaces=NS)),
                    "object_count": len(child.xpath(".//w:object", namespaces=NS)),
                    "field_text": "".join(child.xpath(".//w:instrText/text()", namespaces=NS)),
                    "text": element_text(child),
                }
            )
            paragraph_index += 1
        elif local == "tbl":
            rows = []
            for row in child.findall("w:tr", namespaces=NS):
                rows.append(
                    [element_text(cell) for cell in row.findall("w:tc", namespaces=NS)]
                )
            records.append({"kind": "table", "index": table_index, "rows": rows})
            table_index += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
