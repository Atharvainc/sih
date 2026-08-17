"""
extract_glossary.py
Extracts the two glossary-tier sources from the content-tiering
architecture: abbr.pdf (a short-form/long-form table) and definitions.pdf
(a list of '"Term" means ...' entries). Both become a flat lookup dict,
not RAG chunks - see the earlier architecture discussion for why.

Usage:
    uv run extract_glossary.py data_pdf/abbr.pdf --kind abbr --out abbreviations.json
    uv run extract_glossary.py data_pdf/definitions.pdf --kind def --out definitions.json
"""
import argparse
import json
import re
import fitz
from typing import cast
from chapter_extractor import extract_tables

# matches: "Academic Year" means ...  or  "Academic Year" shall mean ...
# (handles straight " and curly “ ” quotes)
DEF_START_RE = re.compile(r'[\u201c"]([^\u201d"]+)[\u201d"]\s+(?:shall\s+)?means?\b', re.IGNORECASE)

# a lone short line of digits at the end of a page's text is almost always
# a footer page number that fitz has folded into the extracted content
PAGE_FOOTER_RE = re.compile(r'\n\s*\d{1,4}\s*$')

# fallback line pattern for abbreviations if the PDF isn't a clean bordered
# table fitz can detect, e.g. "AICTE    All India Council for Technical Education"
ABBR_LINE_RE = re.compile(r'^([A-Z][A-Z0-9&/.]{1,15})\s{2,}(.+)$')


def extract_abbreviations(pdf_path):
    """Try table extraction first (works if abbr.pdf has a bordered table);
    fall back to line-pattern matching if not."""
    result = {}

    tables_by_page = extract_tables(pdf_path)
    for md_tables in tables_by_page.values():
        for md in md_tables:
            rows = [r for r in md.split("\n") if r.startswith("|")]
            for row in rows[2:]:  # skip header + markdown separator
                cells = [c.strip() for c in row.strip("|").split("|")]
                if len(cells) >= 2 and cells[0] and cells[1]:
                    result[cells[0]] = cells[1]

    if not result:
        print("  no bordered table found, falling back to line-pattern matching")
        doc = fitz.open(pdf_path)
        for page in doc:
            for line in cast(str, page.get_text()).split("\n"):
                m = ABBR_LINE_RE.match(line.strip())
                if m:
                    result[m.group(1)] = m.group(2).strip()
        doc.close()

    return result


def extract_definitions(pdf_path):
    """Splits definitions.pdf on each '"Term" means/shall mean' occurrence;
    the definition text is everything between that match and the next one.
    Strips per-page footer page numbers before joining, so they don't leak
    into whichever definition happens to span a page boundary."""
    doc = fitz.open(pdf_path)
    page_texts = [cast(str, page.get_text()) for page in doc]
    doc.close()

    cleaned_pages = [PAGE_FOOTER_RE.sub("", t) for t in page_texts]
    full_text = "\n".join(cleaned_pages)

    matches = list(DEF_START_RE.finditer(full_text))
    result = {}
    for i, m in enumerate(matches):
        term = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        definition = full_text[start:end].strip()
        definition = re.sub(r"\s+", " ", definition).strip(" ;.")
        result[term] = definition

    return result, full_text


def find_unmatched_quoted_terms(full_text, matched_terms):
    """Diagnostic helper: finds short quoted phrases in the text that look
    like defined terms but weren't picked up by DEF_START_RE - use this to
    spot-check the gap between quoted-term count and matched-definition
    count without manually rereading the whole PDF."""
    all_quoted = re.findall(r'[\u201c"]([^\u201d"]{2,60})[\u201d"]', full_text)
    matched_lower = {t.lower() for t in matched_terms}
    unmatched = [t for t in dict.fromkeys(all_quoted) if t.lower() not in matched_lower]
    return unmatched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf_path")
    ap.add_argument("--kind", choices=["abbr", "def"], required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.kind == "abbr":
        result = extract_abbreviations(args.pdf_path)
    else:
        result, full_text = extract_definitions(args.pdf_path)
        unmatched = find_unmatched_quoted_terms(full_text, result.keys())
        if unmatched:
            print(f"  {len(unmatched)} quoted term(s) found but not matched as "
                  f"definitions - check these manually:")
            for t in unmatched[:20]:
                print(f"    - {t!r}")

    out_path = args.out or f"{args.kind}_glossary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Extracted {len(result)} entries -> {out_path}")
    if result:
        sample_key = next(iter(result))
        print(f"  sample: {sample_key!r} -> {result[sample_key]!r}")


if __name__ == "__main__":
    main()