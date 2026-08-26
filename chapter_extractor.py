"""
chapter_extractor.py
Extracts hierarchically-structured chunks (with breadcrumbs) from a chapter
PDF of the AICTE Approval Process Handbook, using PyMuPDF (fitz).

Handles:
- Chapter / section (1.1) / subsection (1.1.1) / point (a, b, c) numbering
- Tables (via fitz's built-in table finder), pulled out as their own chunks
- Font-size/bold-based heading detection as a fallback
- Banner and footer noise filtering
- Groups small points and paragraphs into semantically dense chunks.
"""

import fitz
import re
import json
import argparse
from pathlib import Path
from collections import Counter
from typing import cast

# ---------------------------------------------------------------------------
# Regex patterns for AICTE-style hierarchical numbering
# ---------------------------------------------------------------------------
CHAPTER_RE    = re.compile(r"^CHAPTER\s*[-:\s]?\s*(\d+|[IVXLC]+)\b", re.IGNORECASE)
SECTION_RE    = re.compile(r"^(\d+\.\d+)(?!\.\d)(\s+\S|$)") 
SUBSECTION_RE = re.compile(r"^(\d+\.\d+\.\d+)(\s+\S|$)")
POINT_RE      = re.compile(r"^\(?([a-z])\)\s+\S") 
ROMAN_POINT_RE = re.compile(r"^([ivxlc]{1,6})\.\s+\S", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Noise Filtering
# ---------------------------------------------------------------------------
BANNER_TEXTS = {
    "approval process handbook 2024-2027",
    "approval process handbook 2024- 2027",
    "approval process handbook 2024 -2027",
    "approval process handbook 2024-27",
    "approval process handbook 2024- 27",
}
PAGE_NUMBER_RE = re.compile(r"^\d{1,4}$")

BANNER_TABLE_RE = re.compile(
    r"^\|\s*Approval Process Handbook\s*\|\s*2024-\s*20?27\s*\|", re.IGNORECASE
)

HEADING_PATTERNS = [
    ("chapter",    CHAPTER_RE),
    ("section",    SECTION_RE),
    ("subsection", SUBSECTION_RE),
    ("point",      POINT_RE),
    ("point",      ROMAN_POINT_RE),
]

BARE_SECTION_RE     = re.compile(r"^(\d+\.\d+)$")
BARE_SUBSECTION_RE  = re.compile(r"^(\d+\.\d+\.\d+)$")
BARE_LETTER_RE      = re.compile(r"^\(?([a-z])\)?$", re.IGNORECASE)
BARE_ROMAN_RE       = re.compile(r"^\(?([ivxlc]{1,6})\)?\.?$", re.IGNORECASE)


def _is_banner_noise(text: str) -> bool:
    stripped = text.strip()
    if PAGE_NUMBER_RE.match(stripped):
        return True
    if stripped.lower() in BANNER_TEXTS:
        return True
    if re.match(r"^Approval Process Handbook", stripped, re.IGNORECASE):
        return True
    return False


def _is_banner_table(md: str) -> bool:
    first_line = md.strip().splitlines()[0] if md.strip() else ""
    return bool(BANNER_TABLE_RE.match(first_line))


def classify_bare_marker(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    for pattern in (BARE_SECTION_RE, BARE_SUBSECTION_RE, BARE_LETTER_RE, BARE_ROMAN_RE):
        if pattern.match(stripped):
            return True
    return False


def classify_line(text: str, font_size: float, is_bold: bool, body_font_size: float):
    stripped = text.strip()
    if not stripped:
        return None
    for level, pattern in HEADING_PATTERNS:
        if pattern.match(stripped):
            return level
    if (font_size > body_font_size + 1.5 or is_bold) and len(stripped) < 120:
        return "heading_unclassified"
    return None


def extract_lines_with_fonts(pdf_path: str):
    doc = fitz.open(pdf_path)
    for page_num in range(1, doc.page_count + 1):
        page = doc.load_page(page_num - 1)
        page_dict = cast(dict, page.get_text("dict"))
        for block_idx, block in enumerate(page_dict.get("blocks", [])):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                text = "".join(s["text"] for s in spans).strip()
                if not text:
                    continue
                if _is_banner_noise(text):
                    continue
                main_span = max(spans, key=lambda s: s["size"])
                font_size = main_span["size"]
                is_bold   = bool(main_span["flags"] & 2 ** 4)
                yield text, font_size, is_bold, page_num, (page_num, block_idx)
    doc.close()


def most_common_font_size(pdf_path: str, sample_limit: int = 500) -> float:
    sizes: Counter = Counter()
    for i, (_, size, _, _, _) in enumerate(extract_lines_with_fonts(pdf_path)):
        sizes[round(size, 1)] += 1
        if i > sample_limit:
            break
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _rows_to_markdown(rows) -> str:
    if not rows:
        return ""
    header = rows[0]
    lines = [
        "| " + " | ".join(str(c or "") for c in header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in rows[1:]:
        lines.append("| " + " | ".join(str(c or "") for c in row) + " |")
    return "\n".join(lines)


def extract_tables(pdf_path: str) -> dict:
    doc = fitz.open(pdf_path)
    tables_by_page: dict = {}
    for page_num in range(1, doc.page_count + 1):
        page = doc.load_page(page_num - 1)
        try:
            found = page.find_tables()
        except Exception:
            continue
        if found and found.tables:
            md_tables = []
            for tbl in found.tables:
                rows = tbl.extract()
                md = _rows_to_markdown(rows)
                if _is_banner_table(md):
                    continue
                if md:
                    md_tables.append(md)
            if md_tables:
                tables_by_page[page_num] = md_tables
    doc.close()
    return tables_by_page


# ---------------------------------------------------------------------------
# Grouping Logic for RAG Chunks
# ---------------------------------------------------------------------------
MAX_CHUNK_WORDS = 350

def build_chunks(pdf_path: str, chapter_label: str | None = None) -> list:
    body_size = most_common_font_size(pdf_path)
    tables_by_page = extract_tables(pdf_path)

    breadcrumb: dict = {"chapter": chapter_label, "section": None, "subsection": None}
    chunks: list = []
    current_text: list = []
    current_breadcrumb_str = chapter_label or ""
    current_page = None
    pending_marker = None
    seen_table_pages: set = set()

    def flush():
        nonlocal current_text
        if current_text:
            chunks.append({
                "breadcrumb": current_breadcrumb_str,
                "text": " ".join(current_text).strip(),
                "type": "text",
                "page": current_page,
            })
            current_text = []

    for text, font_size, is_bold, page_num, block_key in extract_lines_with_fonts(pdf_path):
        
        if page_num not in seen_table_pages and page_num in tables_by_page:
            flush()
            for md in tables_by_page[page_num]:
                chunks.append({
                    "breadcrumb": current_breadcrumb_str,
                    "text": md,
                    "type": "table",
                    "page": page_num,
                })
            seen_table_pages.add(page_num)

        if pending_marker is not None:
            text = pending_marker + " " + text
            pending_marker = None
        elif classify_line(text, font_size, is_bold, body_size) is None and classify_bare_marker(text):
            pending_marker = text.strip()
            current_page = page_num
            continue

        level = classify_line(text, font_size, is_bold, body_size)
        current_page = page_num

        if level in ("chapter", "section", "subsection"):
            flush()
            if level == "chapter":
                breadcrumb["chapter"] = text
                breadcrumb["section"] = None
                breadcrumb["subsection"] = None
            elif level == "section":
                breadcrumb["section"] = text
                breadcrumb["subsection"] = None
            elif level == "subsection":
                breadcrumb["subsection"] = text
            current_breadcrumb_str = " \u203a ".join(v for v in breadcrumb.values() if v)
            current_text.append(text)
            continue

        current_text.append(text)

        word_count = sum(len(t.split()) for t in current_text)
        if word_count >= MAX_CHUNK_WORDS:
            flush()

    flush()
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf_path")
    ap.add_argument("--out", default=None)
    ap.add_argument("--chapter-label", default=None,
                    help="top of the breadcrumb, e.g. 'Chapter 3 - Faculty Norms'")
    ap.add_argument("--debug-fonts", action="store_true",
                    help="print estimated body font size and exit")
    args = ap.parse_args()

    if args.debug_fonts:
        print(f"Estimated body font size: {most_common_font_size(args.pdf_path)}")
        return

    chunks = build_chunks(args.pdf_path, chapter_label=args.chapter_label)
    out_path = args.out or (Path(args.pdf_path).stem + "_chunks.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(chunks)} chunks to {out_path}")

if __name__ == "__main__":
    main()