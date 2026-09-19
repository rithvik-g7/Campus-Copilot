"""
embedding_store.py: Stage 3 of indexing (also used by retrieval).

chunks  ->  embeddings  ->  Chroma vector DB
Also saves/loads the parent sections used for parent-child retrieval.
"""

import json
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

from config import COLLECTION, DB_DIR, DEBUG_DIR, EMBED_MODEL

PARENTS_FILE = DEBUG_DIR / "parents.json"


# ---------------------------------------------------------------- embedding
@lru_cache(maxsize=1)
def get_embedder():
    """Load the embedding model once and reuse it."""
    return SentenceTransformer(EMBED_MODEL)


def embed_texts(texts, show_progress: bool = False):
    """Turn a list of strings into normalized vectors (plain Python lists)."""
    return get_embedder().encode(
        texts,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
    ).tolist()


def embed_query(query: str):
    """Embed one question. Returns a list containing one vector, as Chroma expects."""
    return embed_texts([query])


# ------------------------------------------------------------------ storage
def get_collection(create: bool = False):
    """
    Open the Chroma collection.
    create=True is used while indexing; retrieval leaves it False so a missing index raises an error.
    """
    client = chromadb.PersistentClient(path=DB_DIR)
    if create:
        return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    return client.get_collection(COLLECTION)


def store_chunks(doc_id: str, chunks: list) -> int:
    """
    Replace all chunks of one document in the vector DB.
    Deleting first means re-indexing a document never leaves stale duplicates
    and never touches the other document. Returns the total chunk count in the DB.
    """
    col = get_collection(create=True)
    col.delete(where={"doc_id": doc_id})

    embeddings = embed_texts([c["text"] for c in chunks], show_progress=True)
    col.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
        embeddings=embeddings,
    )
    return col.count()


# ------------------------------------------------------------------ parents
def load_parents() -> dict:
    if PARENTS_FILE.exists():
        return json.loads(PARENTS_FILE.read_text(encoding="utf-8"))
    return {}


def save_parents(doc_id: str, parents: dict):
    """Replace this document's parent sections, leaving other documents' entries alone."""
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    existing = {k: v for k, v in load_parents().items() if not k.startswith(f"{doc_id}::")}
    existing.update(parents)
    PARENTS_FILE.write_text(json.dumps(existing, ensure_ascii=False, indent=1), encoding="utf-8")