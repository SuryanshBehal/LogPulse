"""
RAG search over one dataset's log templates and incidents.

    python -m backend.search openstack "why did instances fail to start?"
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys

import chromadb
import httpx

from . import llm, store
from .config import processed_dir

EMBED_MODEL = os.environ.get("LOGPULSE_EMBED_MODEL", "nomic-embed-text")

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"},
                   "cites": {"type": "array", "items": {"type": "string"}}},
    "required": ["answer", "cites"],
}
SYSTEM = (
    "You answer questions about system logs using only the evidence given. "
    "List in 'cites' the ids of the evidence you used (T<n> = message template, I-xxx = incident). "
    "If the evidence does not answer the question, say so and return an empty cites list. "
    "At most 80 words."
)


def documents(ds: str) -> dict[str, str]:
    """One short text per template and per incident, keyed by its citation id."""
    docs = {}
    for t in store.templates(ds):
        meaning = (t.get("annotation") or {}).get("meaning", "")
        docs[f"T{t['id']}"] = (f"Log template: {t['template']}. {meaning} "
                               f"Seen {t['count']} times, {t['n_error']} errors, {t['n_warn']} warnings. "
                               f"Components: {', '.join(t['components'][:4])}")
    path = processed_dir(ds) / "incidents.json"
    for i in json.loads(path.read_text(encoding="utf-8")) if path.exists() else []:
        docs[i["id"]] = (f"Incident: {i['title']}. Severity {i['severity']}, from {i['start']} to {i['end']}. "
                         f"Components: {', '.join(i['components'])}. "
                         f"Root message: {i['root']['template_text']}")
    return docs


async def embed(texts: list[str]) -> list[list[float]]:
    try:
        async with httpx.AsyncClient(timeout=llm.TIMEOUT_S) as client:
            r = await client.post(f"{llm.BASE}/api/embed", json={"model": EMBED_MODEL, "input": texts})
    except httpx.HTTPError as e:
        raise llm.LLMError(f"Embedding request to Ollama failed: {e!r}") from e
    if r.status_code != 200:
        raise llm.LLMError(f"Embedding failed ({r.status_code}). Run: ollama pull {EMBED_MODEL}")
    return r.json()["embeddings"]


async def index(ds: str):
    """Return the dataset's Chroma collection, rebuilding it only when the documents changed."""
    docs = documents(ds)
    if not docs:
        raise llm.LLMError(f"Nothing to search. Run the pipeline for '{ds}' first.")
    version = hashlib.sha256(json.dumps([EMBED_MODEL, docs], sort_keys=True).encode()).hexdigest()
    db = chromadb.PersistentClient(path=str(processed_dir(ds) / "chroma"))
    col = db.get_or_create_collection("logs", metadata={"hnsw:space": "cosine"})
    if (col.metadata or {}).get("version") == version:
        return col
    db.delete_collection("logs")
    col = db.create_collection("logs", metadata={"hnsw:space": "cosine"})
    ids = list(docs)
    for start in range(0, len(ids), 64):
        batch = ids[start:start + 64]
        vectors = await embed([f"search_document: {docs[k]}" for k in batch])
        col.add(ids=batch, documents=[docs[k] for k in batch], embeddings=vectors)
    # written last, so a half-built index is rebuilt next time
    col.modify(metadata={"version": version})
    return col


async def ask(ds: str, question: str, k: int = 6) -> dict:
    col = await index(ds)
    hit = col.query(query_embeddings=await embed([f"search_query: {question}"]),
                    n_results=min(k, col.count()))
    found = dict(zip(hit["ids"][0], hit["documents"][0]))
    evidence = "\n".join(f"[{i}] {text}" for i, text in found.items())
    reply = await llm.chat_json(SYSTEM, f"Evidence:\n{evidence}\n\nQuestion: {question}",
                                SCHEMA, max_tokens=300)
    cites = [c.strip("[] ") for c in reply.data.get("cites", [])]
    verified = bool(cites) and all(c in found for c in cites)
    return {
        "answer": reply.data.get("answer", "") if verified else "No answer backed by the retrieved logs.",
        "cites": cites if verified else [],
        "retrieved": list(found),
        "verified": verified,
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit('usage: python -m backend.search <dataset> "<question>"')
    print(json.dumps(asyncio.run(ask(sys.argv[1], sys.argv[2])), indent=2))
