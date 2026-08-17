"""
serve.py
The runtime RAG API. Embeds the incoming question with BGE-M3, retrieves
top-k chunks from the Chroma collection built by ingest.py, and generates
a grounded answer via a local Gemma 4 model served through Ollama.

Prerequisites:
    ollama pull gemma4:e2b-it-qat
    ollama serve            # (usually already running as a background service)

Usage:
    uv run uvicorn serve:app --reload --port 8000

Test:
    curl -X POST http://localhost:8000/query \
         -H "Content-Type: application/json" \
         -d '{"question": "What is the security deposit for Engineering UG programs?"}'
"""
import chromadb
import requests
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "aph_handbook"
DB_DIR = "./chroma_db"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma4:e2b-it-qat"
TOP_K = 5

SYSTEM_PROMPT = """You are an assistant answering questions about the AICTE \
Approval Process Handbook (APH). Use ONLY the context provided below to \
answer. If the answer is not clearly contained in the context, say exactly: \
"I couldn't find this in the handbook." Do not guess or invent AICTE rules. \
Cite the section/breadcrumb of whichever context chunk you used.

Context:
{context}

Question: {question}

Answer:"""

app = FastAPI()

print("Loading BGE-M3 for query embedding (CPU)...")
embed_model = SentenceTransformer("BAAI/bge-m3", device="cpu")

client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_collection(COLLECTION_NAME)


class Query(BaseModel):
    question: str


def retrieve(question: str, top_k: int = TOP_K):
    query_embedding = embed_model.encode([question], normalize_embeddings=True)[0]
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
    )
    # Debug print to see what Chroma is actually returning if it fails
    print("Chroma query results:", results)
    if not results:
        return []
    documents = results.get("documents")
    if not documents or documents[0] is None:
        return []
    metadatas = results.get("metadatas")
    if not metadatas or metadatas[0] is None:
        metas = [{}] * len(documents[0])
    else:
        metas = metadatas[0]
    docs = documents[0]
    return list(zip(docs, metas))


def build_context(retrieved):
    parts = []
    for text, meta in retrieved:
        breadcrumb = meta.get("breadcrumb", "")
        parts.append(f"[{breadcrumb}]\n{text}")
    return "\n\n".join(parts)


def call_ollama(prompt: str):
    resp = requests.post(
        OLLAMA_URL,
        json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["response"]


@app.post("/query")
def query(q: Query):
    retrieved = retrieve(q.question)
    context = build_context(retrieved)
    prompt = SYSTEM_PROMPT.format(context=context, question=q.question)
    answer = call_ollama(prompt)

    return {
        "question": q.question,
        "answer": answer,
        "sources": [
            {"breadcrumb": meta.get("breadcrumb", ""), "type": meta.get("type", ""), "page": meta.get("page", 0)}
            for _, meta in retrieved
        ],
    }


@app.get("/health")
def health():
    return {"status": "ok", "collection_count": collection.count()}
'''Based on the Approval Process Handbook 2024-2027 provided in the document, 
the security deposit required for Under Graduate Engineering and Technology programs is ₹35 Lakhs (as specified in Table 1.4).'''