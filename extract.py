#!/usr/bin/env python3
"""
Structured extraction for contract PDFs.

Creates a hierarchical outline:
- intro paragraphs (before the first numbered section)
- numbered sections with optional subsection bullets (A., 1., etc.)
- exhibits (Exhibit A, Exhibit B, ...), including any tables found on those pages

Each paragraph records its originating page/line span and sentence tokens
to keep provenance intact for downstream parsing or LLM prompts.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import pdfplumber
from nltk import sent_tokenize

# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #

@dataclass
class LineRecord:
    id: str
    page: int
    line_number: int          # 1-indexed within page
    text: str
    x0: float
    top: float
    width: float


@dataclass
class Paragraph:
    id: str
    section_id: Optional[str]
    subsection_id: Optional[str]
    exhibit_id: Optional[str]
    order: int
    bullet: Optional[str]
    text: str
    sentences: List[str]
    page_span: List[int]
    line_span: List[int]


@dataclass
class TableRecord:
    id: str
    section_id: Optional[str]
    exhibit_id: Optional[str]
    page: int
    rows: List[List[str]]


# --------------------------------------------------------------------------- #
# Heading / bullet heuristics
# --------------------------------------------------------------------------- #

SECTION_PATTERN = re.compile(r"^(?P<label>\d+[\.\)])\s*(?P<title>[A-Z][A-Za-z0-9\s&\-/]+)$")
ALL_CAPS_PATTERN = re.compile(r"^[A-Z0-9\s\-/,&]+$")
EXHIBIT_PATTERN = re.compile(r"^(Exhibit|EXHIBIT)\s+(?P<label>[A-Z])\b")
SUBSECTION_PATTERN = re.compile(r"^(?P<label>[A-Z]|\d+|•|-)[\.\)]\s+(?P<body>.+)")
EMPTY_PATTERN = re.compile(r"^\s*$")


def is_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if SECTION_PATTERN.match(stripped):
        return True
    if EXHIBIT_PATTERN.match(stripped):
        return True
    # all-caps headings like "BUSINESS DEVELOPMENT SERVICES"
    if len(stripped) >= 5 and ALL_CAPS_PATTERN.match(stripped):
        return True
    return False


def classify_heading(line: str) -> dict:
    stripped = line.strip()
    if m := EXHIBIT_PATTERN.match(stripped):
        return {"type": "exhibit", "label": m.group("label"), "title": stripped}
    if m := SECTION_PATTERN.match(stripped):
        label = m.group("label").rstrip(").")
        title = m.group("title").strip()
        return {"type": "section", "label": label, "title": title}
    # fallback: treat as general heading (often all-caps subsection)
    return {"type": "section", "label": None, "title": stripped}


def detect_bullet(line: str) -> Optional[str]:
    m = SUBSECTION_PATTERN.match(line.strip())
    if m:
        return m.group("label")
    return None


# --------------------------------------------------------------------------- #
# PDF line harvesting
# --------------------------------------------------------------------------- #

def load_lines(pdf_path: Path, y_tolerance: float = 2.0) -> List[LineRecord]:
    """
    Flatten each page into ordered LineRecord instances using pdfplumber.
    """
    records: List[LineRecord] = []
    counter = 1

    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            words = page.extract_words(
                use_text_flow=True,
                keep_blank_chars=False,
            )
            if not words:
                # Fallback to raw text if word-level extraction fails
                raw = page.extract_text() or ""
                for line_idx, line in enumerate(raw.splitlines(), start=1):
                    text = line.strip()
                    if not text:
                        continue
                    records.append(
                        LineRecord(
                            id=f"L{counter}",
                            page=page_idx,
                            line_number=line_idx,
                            text=text,
                            x0=0.0,
                            top=float(line_idx),
                            width=0.0,
                        )
                    )
                    counter += 1
                continue

            current_y: Optional[float] = None
            current_line: List[str] = []
            current_x0: Optional[float] = None
            current_width: float = 0.0
            line_idx = 0

            for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
                top = word["top"]
                text = word["text"]
                if current_y is None or abs(top - current_y) <= y_tolerance:
                    current_line.append(text)
                    current_y = top if current_y is None else (current_y + top) / 2.0
                    current_x0 = word["x0"] if current_x0 is None else min(current_x0, word["x0"])
                    current_width = max(current_width, word["x1"] - (current_x0 or word["x0"]))
                else:
                    if current_line:
                        line_idx += 1
                        compiled = " ".join(current_line).strip()
                        if compiled:
                            records.append(
                                LineRecord(
                                    id=f"L{counter}",
                                    page=page_idx,
                                    line_number=line_idx,
                                    text=compiled,
                                    x0=current_x0 or 0.0,
                                    top=current_y,
                                    width=current_width,
                                )
                            )
                            counter += 1
                    current_line = [text]
                    current_y = top
                    current_x0 = word["x0"]
                    current_width = word["x1"] - word["x0"]

            if current_line:
                line_idx += 1
                compiled = " ".join(current_line).strip()
                if compiled:
                    records.append(
                        LineRecord(
                            id=f"L{counter}",
                            page=page_idx,
                            line_number=line_idx,
                            text=compiled,
                            x0=current_x0 or 0.0,
                            top=current_y or 0.0,
                            width=current_width,
                        )
                    )
                    counter += 1

    return records


# --------------------------------------------------------------------------- #
# Paragraph assembly
# --------------------------------------------------------------------------- #

def lines_to_paragraphs(lines: Sequence[LineRecord]) -> List[Paragraph]:
    """
    Build hierarchical paragraphs (intro, sections, subsections, exhibits).
    """
    paragraphs: List[Paragraph] = []
    section_context: Optional[str] = None
    section_title: Optional[str] = None
    subsection_context: Optional[str] = None
    exhibit_context: Optional[str] = None
    order_counter = defaultdict(int)

    buffer: List[LineRecord] = []
    buffer_bullet: Optional[str] = None

    def flush_buffer():
        nonlocal buffer, buffer_bullet
        if not buffer:
            return
        text = " ".join(line.text for line in buffer).strip()
        if not text:
            buffer = []
            buffer_bullet = None
            return
        sentences = [s.strip() for s in sent_tokenize(text) if s.strip()]
        first = buffer[0]
        last = buffer[-1]
        order_counter[(section_context, subsection_context, exhibit_context)] += 1
        paragraphs.append(
            Paragraph(
                id=f"P{len(paragraphs)+1}",
                section_id=section_context,
                subsection_id=subsection_context,
                exhibit_id=exhibit_context,
                order=order_counter[(section_context, subsection_context, exhibit_context)],
                bullet=buffer_bullet,
                text=text,
                sentences=sentences,
                page_span=[first.page, last.page],
                line_span=[first.line_number, last.line_number],
            )
        )
        buffer = []
        buffer_bullet = None

    for line in lines:
        if EMPTY_PATTERN.match(line.text):
            flush_buffer()
            continue

        if is_heading(line.text):
            flush_buffer()
            heading = classify_heading(line.text)
            if heading["type"] == "exhibit":
                exhibit_context = heading["label"]
                section_context = None
                subsection_context = None
                section_title = heading["title"]
            else:
                section_context = heading["label"] or heading["title"]
                section_title = heading["title"]
                subsection_context = None
                exhibit_context = None
            # store heading as a zero-length paragraph for traceability
            paragraphs.append(
                Paragraph(
                    id=f"P{len(paragraphs)+1}",
                    section_id=section_context,
                    subsection_id=None,
                    exhibit_id=exhibit_context,
                    order=0,
                    bullet=None,
                    text=section_title,
                    sentences=[section_title],
                    page_span=[line.page, line.page],
                    line_span=[line.line_number, line.line_number],
                )
            )
            continue

        bullet = detect_bullet(line.text)
        if bullet:
            flush_buffer()
            subsection_context = bullet if exhibit_context is None else None
            buffer = [line]
            buffer_bullet = bullet
            continue

        # default: accumulate into buffer, keeping existing bullet context
        buffer.append(line)

    flush_buffer()
    return paragraphs


# --------------------------------------------------------------------------- #
# Table extraction and attachment
# --------------------------------------------------------------------------- #

def extract_tables(pdf_path: Path) -> List[TableRecord]:
    tables: List[TableRecord] = []
    counter = 1

    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            page_tables = page.extract_tables()
            for table in page_tables or []:
                cleaned_rows = [
                    [cell.strip() if cell else "" for cell in row] for row in table
                ]
                tables.append(
                    TableRecord(
                        id=f"T{counter}",
                        section_id=None,   # attach downstream based on headings if needed
                        exhibit_id=None,
                        page=page_idx,
                        rows=cleaned_rows,
                    )
                )
                counter += 1
    return tables


# --------------------------------------------------------------------------- #
# High-level driver
# --------------------------------------------------------------------------- #

def build_document_outline(pdf_path: Path) -> dict:
    lines = load_lines(pdf_path)
    paragraphs = lines_to_paragraphs(lines)
    tables = extract_tables(pdf_path)

    doc = {
        "source_pdf": str(pdf_path),
        "intro": [],
        "sections": defaultdict(lambda: {
            "title": None,
            "paragraphs": [],
            "subsections": defaultdict(list),
            "exhibits": {},
            "tables": [],
        }),
        "exhibits": defaultdict(lambda: {"title": None, "paragraphs": [], "tables": []}),
    }

    # Organize paragraphs
    for para in paragraphs:
        if para.exhibit_id:
            exhibit = doc["exhibits"][para.exhibit_id]
            if exhibit["title"] is None and para.order == 0:
                exhibit["title"] = para.text
            else:
                exhibit["paragraphs"].append(asdict(para))
            continue

        if para.section_id:
            section = doc["sections"][para.section_id]
            if section["title"] is None and para.order == 0:
                section["title"] = para.text
                continue
            if para.bullet and para.subsection_id:
                section["subsections"][para.subsection_id].append(asdict(para))
            else:
                section["paragraphs"].append(asdict(para))
        else:
            doc["intro"].append(asdict(para))

    # Attach tables loosely by page to nearest section/exhibit heading
    if tables:
        heading_by_page = {}
        for para in paragraphs:
            if para.order == 0:
                target = None
                if para.exhibit_id:
                    target = ("exhibit", para.exhibit_id)
                elif para.section_id:
                    target = ("section", para.section_id)
                if target:
                    heading_by_page.setdefault(para.page_span[0], target)
        for table in tables:
            target = heading_by_page.get(table.page)
            if target is None:
                doc.setdefault("orphan_tables", []).append(asdict(table))
                continue
            kind, identifier = target
            if kind == "section":
                doc["sections"][identifier]["tables"].append(asdict(table))
            else:
                doc["exhibits"][identifier]["tables"].append(asdict(table))

    # convert default dicts to plain dicts
    doc["sections"] = {
        key: {
            "title": value["title"],
            "paragraphs": value["paragraphs"],
            "subsections": dict(value["subsections"]),
            "tables": value["tables"],
        }
        for key, value in doc["sections"].items()
    }
    doc["exhibits"] = dict(doc["exhibits"])

    return doc


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

DEFAULT_PDF = Path(__file__).with_name("Base.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description="Structured contract extraction.")
    parser.add_argument(
        "pdf_path",
        nargs="?",
        type=Path,
        help="Absolute or relative path to the PDF. Defaults to Base.pdf beside this script.",
    )
    args = parser.parse_args()

    pdf_path = args.pdf_path or DEFAULT_PDF
    if not pdf_path.is_file():
        raise SystemExit(f"File not found: {pdf_path}")

    outline = build_document_outline(pdf_path)
    print(json.dumps(outline, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()