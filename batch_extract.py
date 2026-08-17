"""
batch_extract.py
Runs chapter_extractor.build_chunks() over every PDF in a folder (e.g. your
c1.pdf, c2.pdf, c3.pdf) and writes one combined JSON. This is the "batch
extraction via script" proof for your PPT/demo screenshot.

Usage:
    python batch_extract.py chapters/ --out all_chapters.json

Folder layout expected:
    chapters/
        c1.pdf
        c2.pdf
        c3.pdf
"""
import argparse
import json
from pathlib import Path
from chapter_extractor import build_chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chapters_dir")
    ap.add_argument("--out", default="all_chapters.json")
    args = ap.parse_args()

    pdf_files = sorted(Path(args.chapters_dir).glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {args.chapters_dir}")
        return

    all_chunks = []
    for pdf_path in pdf_files:
        label = pdf_path.stem  # "c1" -> used as the chapter breadcrumb root
        print(f"Processing {pdf_path.name} ...")
        chunks = build_chunks(str(pdf_path), chapter_label=label)
        all_chunks.extend(chunks)
        print(f"  -> {len(chunks)} chunks "
              f"({sum(1 for c in chunks if c['type'] == 'table')} tables)")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)
    print(f"\nTotal: {len(all_chunks)} chunks from {len(pdf_files)} files -> {args.out}")


if __name__ == "__main__":
    main()