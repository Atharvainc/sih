"""
batch_extract_chp.py
Batch-processes all chapter PDFs using Docling's HierarchicalChunker.
Outputs unified JSON chunks ready for ingest.py.

Usage:
    uv run batch_extract_chp.py data_pdf/chapters/ --out all_chapters.json
"""
import argparse
import json
from pathlib import Path
from docling.document_converter import DocumentConverter
from docling.chunking import HierarchicalChunker  # type: ignore


def process_pdf(pdf_path: Path, converter: DocumentConverter, chunker: HierarchicalChunker) -> list[dict]:
    label = pdf_path.stem  # e.g., 'c1', 'c2'
    print(f"Processing {pdf_path.name}...")
    
    conversion_result = converter.convert(str(pdf_path))
    doc = conversion_result.document
    doc_chunks = chunker.chunk(doc)

    chunks = []
    for chunk in doc_chunks:
        text = chunk.text.strip()
        if not text:
            continue

        # Safely extract headings for breadcrumb
        headings = getattr(chunk.meta, "headings", [])
        breadcrumb_parts = [label] + headings
        breadcrumb = " \u203a ".join(breadcrumb_parts)

        # Safely extract page number
        page_num = 1
        doc_items = getattr(chunk.meta, "doc_items", [])
        if doc_items and getattr(doc_items[0], "prov", None):
            page_num = doc_items[0].prov[0].page_no

        chunks.append({
            "text": text,
            "breadcrumb": breadcrumb,
            "type": "text",
            "page": page_num
        })
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf_dir", help="Directory containing chapter PDFs")
    ap.add_argument("--out", default="all_chapters.json")
    args = ap.parse_args()

    pdf_files = sorted(Path(args.pdf_dir).glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {args.pdf_dir}")
        return

    print("Loading Docling models (this may take a moment)...")
    converter = DocumentConverter()
    chunker = HierarchicalChunker()
    all_chunks = []

    for pdf in pdf_files:
        chunks = process_pdf(pdf, converter, chunker)
        all_chunks.extend(chunks)
        print(f"  -> Extracted {len(chunks)} contextual chunks")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Total: {len(all_chunks)} chunks written to {args.out}")


if __name__ == "__main__":
    main()