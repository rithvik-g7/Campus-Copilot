"""
retrieval.py: finds the most relevant policy sections for a question.

Flow:
    question
      -> vector search (Chroma)  ┐
      -> keyword search (BM25)   ┴-> Reciprocal Rank Fusion
      -> candidate pool (guaranteed minimum per document)
      -> cross-encoder reranker
      -> top-k chunks -> expanded to parent sections
      -> results (+ format_context() for the LLM prompt)

Test it:
    python retrieval.py "how many days of medical leave are allowed?"
    python retrieval.py "hostel curfew timings" --doc student_handbook
"""

import argparse
import re

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from config import (
    BM25_K,
    FINAL_K,
    MAX_PARENT_CHARS,
    MIN_PER_DOC,
    MIN_RERANK_SCORE,
    POOL_SIZE,
    RERANK_MODEL,
    RRF_K,
    VECTOR_K,
)
from embedding_store import embed_query, get_collection, load_parents

# Keeps values like "12b", "7.5", "4.2.1" as single tokens so exact terms stay searchable
TOKEN_RE = re.compile(r"\d+(?:\.\d+)+|\w+")


def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())


class Retriever:
    def __init__(self):
        print("Loading reranker and index...")
        self.reranker = CrossEncoder(RERANK_MODEL)
        self.col = get_collection()

        # The corpus is tiny, so every chunk is loaded into memory for BM25
        data = self.col.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.texts = data["documents"]
        self.metas = data["metadatas"]
        self.id_to_idx = {cid: i for i, cid in enumerate(self.ids)}
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])

        self.parents = load_parents()
        print(f"Ready: {len(self.ids)} chunks, {len(self.parents)} parent sections.")

    # ---------------------------------------------------------------- search
    def _vector_search(self, query: str, k: int, doc_id=None):
        where = {"doc_id": doc_id} if doc_id else None
        res = self.col.query(
            query_embeddings=embed_query(query),
            n_results=min(k, len(self.ids)),
            where=where,
        )
        return res["ids"][0]                      # ordered best -> worst

    def _bm25_search(self, query: str, k: int, doc_id=None):
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in order:
            if scores[i] <= 0:
                break                             # no keyword overlap at all
            if doc_id and self.metas[i]["doc_id"] != doc_id:
                continue
            out.append(self.ids[i])
            if len(out) >= k:
                break
        return out

    @staticmethod
    def _rrf(rankings, k: int = RRF_K):
        """Reciprocal Rank Fusion: merges ranked lists using ranks only, not raw scores."""
        fused = {}
        for ranking in rankings:
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank + 1)
        return sorted(fused, key=fused.get, reverse=True)

    def _build_pool(self, fused_ids):
        """Top POOL_SIZE overall, plus a minimum quota per document so one can't crowd out the other."""
        pool = list(fused_ids[:POOL_SIZE])
        seen = set(pool)
        by_doc = {}
        for cid in fused_ids:
            by_doc.setdefault(self.metas[self.id_to_idx[cid]]["doc_id"], []).append(cid)
        for doc_ids in by_doc.values():
            in_pool = sum(1 for c in doc_ids if c in seen)
            for cid in doc_ids:
                if in_pool >= MIN_PER_DOC:
                    break
                if cid not in seen:
                    pool.append(cid)
                    seen.add(cid)
                    in_pool += 1
        return pool

    # ------------------------------------------------------------- expansion
    @staticmethod
    def _citation(meta: dict) -> str:
        number = meta.get("section_number")
        last_heading = meta["section_path"].split(" > ")[-1]
        section = f"Section {number}" if number else last_heading
        return f"{meta['doc_title']}, {section}, page {meta['page']}"

    def _expand(self, ranked):
        """Swap each chunk for its full parent section (if small enough); one result per section."""
        results, seen_sections = [], set()
        for cid, score in ranked:
            idx = self.id_to_idx[cid]
            meta, chunk_text = self.metas[idx], self.texts[idx]
            sec_id = meta["section_id"]
            if sec_id in seen_sections:
                continue
            seen_sections.add(sec_id)

            parent = self.parents.get(sec_id)
            if parent and len(parent["text"]) <= MAX_PARENT_CHARS:
                context, expanded = parent["text"], True
            else:
                context, expanded = chunk_text, False

            results.append(
                {
                    "chunk_id": cid,
                    "rerank_score": float(score),
                    "citation": self._citation(meta),
                    "section_path": meta["section_path"],
                    "doc_id": meta["doc_id"],
                    "version": meta["version"],
                    "page": meta["page"],
                    "context": context,
                    "expanded_to_parent": expanded,
                }
            )
        return results

    # ------------------------------------------------------------------ main
    def retrieve(self, query: str, doc_id: str = None, top_k: int = FINAL_K):
        # 1. Two independent searches
        vec_ids = self._vector_search(query, VECTOR_K, doc_id)
        kw_ids = self._bm25_search(query, BM25_K, doc_id)

        # 2. Fuse them and build a balanced candidate pool
        fused = self._rrf([vec_ids, kw_ids])
        if not fused:
            return []
        pool = self._build_pool(fused)

        # 3. Rerank: a cross-encoder reads the question and each chunk together
        pairs = [(query, self.texts[self.id_to_idx[cid]]) for cid in pool]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(pool, scores), key=lambda x: x[1], reverse=True)[:top_k]

        # 4. Expand to parent sections and attach citations
        results = self._expand(ranked)
        if results:
            low = MIN_RERANK_SCORE is not None and results[0]["rerank_score"] < MIN_RERANK_SCORE
            for r in results:
                r["low_confidence"] = low
        return results


def format_context(results: list) -> str:
    """Build the labelled context block that goes into the LLM prompt."""
    blocks = []
    for i, r in enumerate(results, start=1):
        blocks.append(
            f"[Source {i}] {r['citation']} (version {r['version']})\n"
            f"Path: {r['section_path']}\n\n"
            f"{r['context']}"
        )
    return "\n\n---\n\n".join(blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--doc", default=None, help="restrict the search to one doc_id")
    parser.add_argument("--k", type=int, default=FINAL_K)
    args = parser.parse_args()

    retriever = Retriever()
    results = retriever.retrieve(args.question, doc_id=args.doc, top_k=args.k)

    if not results:
        print("No results.")
    for r in results:
        flag = " [LOW CONFIDENCE]" if r.get("low_confidence") else ""
        print(f"\n=== {r['citation']} | score {r['rerank_score']:.3f}{flag}")
        print(f"    {r['section_path']}  (parent expanded: {r['expanded_to_parent']})")
        print(r["context"][:500])