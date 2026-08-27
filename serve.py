"""
serve.py
The runtime RAG API with Cross-Reference Resolution and CORS enabled.
Embeds questions with BGE-M3, performs hybrid two-hop retrieval from ChromaDB,
and generates grounded answers via Ollama (Gemma).

Usage:
    uv run uvicorn serve:app --reload --port 8000
"""
import re
import chromadb
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "aph_handbook"
DB_DIR = "./chroma_db"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma4:e2b-it-qat"
TOP_K = 5
MAX_LINKED_CHUNKS = 2

# Regex patterns to detect cross-references in retrieved text
REF_PATTERNS = [
    re.compile(r'\bAnnexure[- ]?(\d+[a-z]?)\b', re.IGNORECASE),
    re.compile(r'\b(?:Clause|Section)\s+(\d+\.\d+(?:\.\d+)?)\b', re.IGNORECASE),
    re.compile(r'\bFormat\s+(\d+)\b', re.IGNORECASE),
    re.compile(r'\bTable\s+(\d+\.\d+)\b', re.IGNORECASE),
]

SYSTEM_PROMPT = """You are an official AICTE Approval Process Handbook (APH) assistant.
Use ONLY the provided context to answer the question accurately and concisely.

Context:
{context}

Guidelines:
- Ground your answer strictly on the provided clauses, tables, and annexures.
- If the context mentions specific fees, numbers, land sizes, or documents, include them clearly.
- Always cite the section or breadcrumb of the source used (e.g. "[Chapter 1 › 1.1]").
- If the answer cannot be determined from the context, reply exactly: "I couldn't find this in the handbook."

Question: {question}

Answer:"""

app = FastAPI(title="AICTE APH RAG Server")

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading BGE-M3 for query embedding (CPU)...")
embed_model = SentenceTransformer("BAAI/bge-m3", device="cpu")

client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_collection(COLLECTION_NAME)


class Query(BaseModel):
    question: str


def extract_references(texts: list[str]) -> set[str]:
    """Finds cross-references inside retrieved text chunks."""
    references = set()
    for text in texts:
        for pattern in REF_PATTERNS:
            for match in pattern.findall(text):
                references.add(match.strip())
    return references


def retrieve_linked_chunks(references: set[str], max_chunks: int = MAX_LINKED_CHUNKS):
    """Fetches secondary chunks referenced by primary results with type safety."""
    linked_items = []
    seen_texts = set()

    for ref in references:
        try:
            results = collection.query(
                query_texts=[f"Annexure {ref} Format {ref} Clause {ref}"],
                n_results=1,
            )
            docs_list = results.get("documents")
            metas_list = results.get("metadatas")

            if docs_list is not None and len(docs_list) > 0 and docs_list[0]:
                doc = docs_list[0][0]
                meta = {}
                if metas_list is not None and len(metas_list) > 0 and metas_list[0]:
                    meta = metas_list[0][0]

                if doc and doc not in seen_texts:
                    seen_texts.add(doc)
                    linked_items.append((doc, meta))
                    if len(linked_items) >= max_chunks:
                        break
        except Exception:
            continue
    return linked_items


def retrieve(question: str, top_k: int = TOP_K):
    query_embedding = embed_model.encode([question], normalize_embeddings=True)[0]
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k * 2,   # cast a wider net before re-sorting
    )
    docs_list = results.get("documents")
    if docs_list is None or len(docs_list) == 0 or docs_list[0] is None:
        return []
    docs = docs_list[0]
    metas_list = results.get("metadatas")
    metas = metas_list[0] if metas_list and metas_list[0] is not None else [{}] * len(docs)

    pairs = list(zip(docs, metas))
    annexure_types = {"annexure_fact", "annexure_lookup", "annexure_checklist"}
    pairs.sort(key=lambda p: 0 if p[1].get("type") in annexure_types else 1)
    retrieved = pairs[:top_k]

    detected_refs = extract_references(docs)
    if detected_refs:
        linked = retrieve_linked_chunks(detected_refs)
        retrieved.extend(linked)
    return retrieved


def build_context(retrieved):
    parts = []
    for text, meta in retrieved:
        breadcrumb = meta.get("breadcrumb", "General") if isinstance(meta, dict) else "General"
        page = meta.get("page", 0) if isinstance(meta, dict) else 0
        header = f"[{breadcrumb} | Page {page}]" if page else f"[{breadcrumb}]"
        parts.append(f"{header}\n{text}")
    return "\n\n".join(parts)


def call_ollama(prompt: str) -> str:
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,  # Low temperature for strict factual accuracy
                    "num_ctx": 4096,
                },
            },
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "") if isinstance(data, dict) else ""
    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Ollama is not running. Please run 'ollama serve' in your terminal.",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


@app.post("/query")
def query(q: Query):
    retrieved = retrieve(q.question)
    if not retrieved:
        return {
            "question": q.question,
            "answer": "I couldn't find this in the handbook.",
            "sources": [],
        }

    context = build_context(retrieved)
    prompt = SYSTEM_PROMPT.format(context=context, question=q.question)
    answer = call_ollama(prompt)

    sources = []
    for _, meta in retrieved:
        if isinstance(meta, dict):
            sources.append({
                "breadcrumb": meta.get("breadcrumb", ""),
                "type": meta.get("type", ""),
                "page": meta.get("page", 0),
                "source": meta.get("source", ""),
            })

    return {
        "question": q.question,
        "answer": answer.strip(),
        "sources": sources,
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "collection_count": collection.count(),
        "model": OLLAMA_MODEL,
    }