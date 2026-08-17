"""
ingest.py
Loads every extractor output you've produced so far (chapter chunks,
annexure chunks, glossary dicts) and embeds them into a local, persistent
Chroma collection using BGE-M3 (dense mode, running on CPU).

Handles two input shapes automatically:
  - a JSON list of chunk dicts (from chapter_extractor.py / annexure_extractor.py)
  - a flat JSON dict of {term: definition} (from extract_glossary.py)

Usage:
    uv run ingest.py c1_chunks.json abbreviations.json definitions.json
    # add more chunk/glossary JSON files as you produce them
"""
import argparse
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "aph_handbook"
DB_DIR = "./chroma_db"


def load_items(json_path):
    """Returns a list of (text, metadata) tuples regardless of which
    extractor produced the file."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    source = Path(json_path).stem
    items = []

    if isinstance(data, list):
        # chapter_extractor.py / annexure_extractor.py chunk output
        for i, chunk in enumerate(data):
            items.append((
                chunk["text"],
                {
                    "source": source,
                    "breadcrumb": chunk.get("breadcrumb", ""),
                    "type": chunk.get("type", "text"),
                    "page": chunk.get("page", 0),
                },
            ))
    elif isinstance(data, dict):
        if "chunks" in data:  # annexure_extractor's {"chunks": [...], "lookup_values": [...]}
            return load_items_from_chunks(data["chunks"], source)
        else:
            # flat glossary dict: {term: definition}
            for term, definition in data.items():
                items.append((
                    f"{term}: {definition}",
                    {"source": source, "breadcrumb": "Glossary", "type": "glossary", "page": 0},
                ))

    return items


def load_items_from_chunks(chunks, source):
    items = []
    for chunk in chunks:
        items.append((
            chunk["text"],
            {
                "source": source,
                "breadcrumb": chunk.get("breadcrumb", ""),
                "type": chunk.get("type", "text"),
                "page": chunk.get("page", 0),
            },
        ))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_files", nargs="+")
    args = ap.parse_args()

    print("Loading BGE-M3 (CPU, first run downloads ~2.2GB, be patient)...")
    model = SentenceTransformer("BAAI/bge-m3", device="cpu")

    client = chromadb.PersistentClient(path=DB_DIR)
    # fresh collection each run so re-ingesting doesn't duplicate entries
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    all_texts, all_metas, all_ids = [], [], []
    for json_path in args.json_files:
        items = load_items(json_path)
        print(f"  {json_path}: {len(items)} items")
        for i, (text, meta) in enumerate(items):
            all_texts.append(text)
            all_metas.append(meta)
            all_ids.append(f"{Path(json_path).stem}_{i}")

    if not all_texts:
        print("No items found across the given files - nothing to ingest.")
        return

    print(f"Embedding {len(all_texts)} chunks...")
    embeddings = model.encode(all_texts, show_progress_bar=True, normalize_embeddings=True)

    collection.add(
        ids=all_ids,
        embeddings=embeddings.tolist(),
        documents=all_texts,
        metadatas=all_metas,
    )
    print(f"Ingested {len(all_texts)} chunks into '{COLLECTION_NAME}' at {DB_DIR}")


if __name__ == "__main__":
    main()