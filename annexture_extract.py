"""
annexure_extractor.py
Extracts one annexure PDF into narrative chunks (same hierarchy logic as
chapters) plus its tables. Adds an optional flattening step for simple
lookup-style tables (e.g. Annexure-11's 3-column course nomenclature list) -
per the content-tiering design, those should become a flat structured lookup,
not fragmented RAG chunks, since they're a direct membership check, not a
semantic-search problem.

Usage:
    python annexure_extractor.py annexure_11.pdf --out annexure_11.json --lookup-table
"""
import argparse
import json
from chapter_extractor import build_chunks, extract_tables


def flatten_lookup_table(pdf_path):
    """Flattens every non-header, non-separator cell across all tables on
    all pages into one deduplicated flat list - use this for tables that
    are really just a list of values repeated across visual columns."""
    tables_by_page = extract_tables(pdf_path)
    flat_values = []
    for md_tables in tables_by_page.values():
        for md in md_tables:
            rows = [r for r in md.split("\n") if r.startswith("|")]
            for row in rows[2:]:  # skip header row + markdown separator row
                cells = [c.strip() for c in row.strip("|").split("|")]
                flat_values.extend(c for c in cells if c)

    seen, unique = set(), []
    for v in flat_values:
        if v not in seen:
            seen.add(v)
            unique.append(v)
    return unique


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf_path")
    ap.add_argument("--out", default="annexure_chunks.json")
    ap.add_argument("--annexure-label", default=None)
    ap.add_argument("--lookup-table", action="store_true",
                     help="also emit a flattened lookup list, for tables "
                          "like Annexure-11's course nomenclature")
    args = ap.parse_args()

    chunks = build_chunks(args.pdf_path, chapter_label=args.annexure_label)
    result = {"chunks": chunks}

    if args.lookup_table:
        result["lookup_values"] = flatten_lookup_table(args.pdf_path)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    extra = f" and {len(result.get('lookup_values', []))} lookup values" if args.lookup_table else ""
    print(f"Wrote {len(chunks)} chunks{extra} to {args.out}")


if __name__ == "__main__":
    main()