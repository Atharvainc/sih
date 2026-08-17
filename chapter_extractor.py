"""
chapter_extractor.py
Extracts hierarchically-structured chunks (with breadcrumbs) from a chapter
PDF of the AICTE Approval Process Handbook, using PyMuPDF (fitz).

Handles:
- Chapter / section (1.1) / subsection (1.1.1) / point (a, b, c) numbering
- Tables (via fitz's built-in table finder), pulled out as their own
  chunks rather than fragmented into the surrounding text
- Font-size/bold-based heading detection as a fallback for headings that
  don't match the numbering regex

Usage:
    python chapter_extractor.py path/to/c1.pdf --out c1_chunks.json
    python chapter_extractor.py path/to/c1.pdf --debug-fonts   # calibration
"""

import fitz
import re
import json
import argparse
from pathlib import Path
from collections import Counter
from typing import cast

# --- Regex patterns for AICTE-style hierarchical numbering ---
CHAPTER_RE = re.compile(r"^CHAPTER\s*[-:\s]?\s*(\d+|[IVXLC]+)\b", re.IGNORECASE)
SECTION_RE = re.compile(r"^(\d+\.\d+)(?!\.\d)\s+\S")          # e.g. "3.2 Faculty Norms"
SUBSECTION_RE = re.compile(r"^(\d+\.\d+\.\d+)\s+\S")           # e.g. "3.2.1 ..."
POINT_RE = re.compile(r"^\(?([a-z])\)\s+\S")                   # e.g. "a) ..." or "(a) ..."

HEADING_PATTERNS = [
    ("chapter", CHAPTER_RE),
    ("section", SECTION_RE),
    ("subsection", SUBSECTION_RE),
    ("point", POINT_RE),
]


def classify_line(text, font_size, is_bold, body_font_size):
    """Classify a line as a heading level or None (body text). Regex match
    wins first; font size/boldness is a fallback for headings that don't
    follow the numbering scheme."""
    stripped = text.strip()
    if not stripped:
        return None

    for level, pattern in HEADING_PATTERNS:
        if pattern.match(stripped):
            return level

    if (font_size > body_font_size + 1.5 or is_bold) and len(stripped) < 120:
        return "heading_unclassified"

    return None


def extract_lines_with_fonts(pdf_path):
    """Yield (text, font_size, is_bold, page_num, block_id) for every line,
    in reading order. block_id changes whenever fitz starts a new text
    block (roughly a paragraph), which build_chunks uses to keep chunks
    at paragraph granularity instead of one giant blob per section."""
    doc = fitz.open(pdf_path)
    for page_num in range(1, doc.page_count + 1):
        page = doc.load_page(page_num - 1)
        page_dict = cast(dict, page.get_text("dict"))
        for block_idx, block in enumerate(page_dict.get("blocks", [])):
            if block.get("type") != 0:  # skip images
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                text = "".join(s["text"] for s in spans).strip()
                if not text:
                    continue
                main_span = max(spans, key=lambda s: s["size"])
                font_size = main_span["size"]
                is_bold = bool(main_span["flags"] & 2 ** 4)
                yield text, font_size, is_bold, page_num, (page_num, block_idx)
    doc.close()


def most_common_font_size(pdf_path, sample_limit=500):
    """Estimate the body-text font size (mode) as a baseline for the
    font-size heading fallback. Run with --debug-fonts to sanity-check
    this against what the PDF actually looks like."""
    sizes = Counter()
    for i, (_, size, _, _, _) in enumerate(extract_lines_with_fonts(pdf_path)):
        sizes[round(size, 1)] += 1
        if i > sample_limit:
            break
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _rows_to_markdown(rows):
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


def extract_tables(pdf_path):
    """Extract tables per page. Returns {page_num: [markdown_table, ...]}."""
    doc = fitz.open(pdf_path)
    tables_by_page = {}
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
                md_tables.append(_rows_to_markdown(rows))
            tables_by_page[page_num] = md_tables
    doc.close()
    return tables_by_page


MAX_CHUNK_WORDS = 180  # hard cap so no single chunk balloons past a
                       # retrieval-friendly size, regardless of formatting


def build_chunks(pdf_path, chapter_label=None):
    """Walk the PDF, track a heading breadcrumb, and emit leaf-level
    chunks. Chunks flush on headings, on lettered points, on every new
    paragraph (text block), and on hitting MAX_CHUNK_WORDS - so plain
    prose between headings doesn't collapse into one giant blob. Table
    pages get their own chunk(s) inserted at the point they occur, so
    retrieval never returns a table fragmented mid-row."""
    body_size = most_common_font_size(pdf_path)
    tables_by_page = extract_tables(pdf_path)

    breadcrumb = {"chapter": chapter_label, "section": None, "subsection": None}
    chunks = []
    current_text = []
    current_breadcrumb_str = chapter_label or ""
    current_page = None
    current_block_key = None
    seen_table_pages = set()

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

        level = classify_line(text, font_size, is_bold, body_size)
        current_page = page_num

        if level in ("chapter", "section", "subsection"):
            flush()
            if level == "chapter":
                breadcrumb["chapter"], breadcrumb["section"], breadcrumb["subsection"] = text, None, None
            elif level == "section":
                breadcrumb["section"], breadcrumb["subsection"] = text, None
            elif level == "subsection":
                breadcrumb["subsection"] = text
            current_breadcrumb_str = " \u203a ".join(v for v in breadcrumb.values() if v)
            current_block_key = block_key
            continue

        if level == "point":
            flush()  # each lettered point becomes its own retrieval chunk
        elif block_key != current_block_key:
            flush()  # new paragraph -> new chunk, keeps things paragraph-sized

        current_block_key = block_key
        current_text.append(text)

        if sum(len(t.split()) for t in current_text) > MAX_CHUNK_WORDS:
            flush()  # safety net for unusually long single paragraphs

    flush()
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf_path")
    ap.add_argument("--out", default=None)
    ap.add_argument("--chapter-label", default=None,
                     help="used as the top of the breadcrumb, e.g. "
                          "'Chapter 3 - Faculty Norms'")
    ap.add_argument("--debug-fonts", action="store_true",
                     help="print the estimated body font size and exit; "
                          "use this first to sanity-check heading detection "
                          "on your actual PDF before trusting the output")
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