"""
batch_extract_annex.py
Batch-processes all annexure PDFs in natural numerical order (a1, a2, ... a10) 
using Docling's HierarchicalChunker to extract text, lists, and markdown tables.
Outputs a unified JSON file ready for ingest.py.

Usage:
    uv run batch_extract_annex.py data_pdf/annexures/ --out all_annexures.json
"""
import argparse
import json
import re
from pathlib import Path
from docling.document_converter import DocumentConverter
from docling.chunking import HierarchicalChunker  # type: ignore


def natural_sort_key(path: Path):
    """Sorts files naturally (e.g., a1, a2, ... a10 instead of a1, a10, a2)."""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', path.name)]


def process_annexure_pdf(pdf_path: Path, converter: DocumentConverter, chunker: HierarchicalChunker) -> list[dict]:
    label = pdf_path.stem  # e.g., 'a1', 'a2', 'a10'
    print(f"Processing annexure: {pdf_path.name} (Root label: {label})...")
    
    conversion_result = converter.convert(str(pdf_path))
    doc = conversion_result.document
    doc_chunks = chunker.chunk(doc)

    chunks = []
    for chunk in doc_chunks:
        text = chunk.text.strip()
        if not text:
            continue

        # Safely extract headings to build the hierarchical breadcrumb
        headings = getattr(chunk.meta, "headings", [])
        breadcrumb_parts = [label] + headings
        breadcrumb = " \u203a ".join(breadcrumb_parts)

        # Safely extract page number from provenance metadata
        page_num = 1
        doc_items = getattr(chunk.meta, "doc_items", [])
        if doc_items and getattr(doc_items[0], "prov", None):
            page_num = doc_items[0].prov[0].page_no

        chunks.append({
            "text": text,
            "breadcrumb": breadcrumb,
            "type": "annexure_fact",
            "page": page_num
        })
        
    print(f"  -> Extracted {len(chunks)} chunks from {pdf_path.name}")
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("annexures_dir", help="Directory containing annexure PDFs (e.g. data_pdf/annexures/)")
    ap.add_argument("--out", default="all_annexures_docling.json", help="Output combined JSON filename")
    args = ap.parse_args()

    annexures_path = Path(args.annexures_dir)
    # Apply natural sorting so a1, a2 ... a10 are processed in correct order
    pdf_files = sorted(annexures_path.glob("*.pdf"), key=natural_sort_key)
    
    if not pdf_files:
        print(f"❌ No PDF files found in {args.annexures_dir}")
        return

    print("Initializing Docling DocumentConverter and HierarchicalChunker...")
    converter = DocumentConverter()
    chunker = HierarchicalChunker()
    
    all_chunks = []
    for pdf_path in pdf_files:
        chunks = process_annexure_pdf(pdf_path, converter, chunker)
        all_chunks.extend(chunks)

    # Save combined output
    out_file = args.out
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Successfully wrote total {len(all_chunks)} chunks from {len(pdf_files)} annexure files to '{out_file}'")


if __name__ == "__main__":
    main()