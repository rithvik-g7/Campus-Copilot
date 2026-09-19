"""
indexing.py: run this to build (or rebuild) the index.

    python indexing.py                    # index every document in config.DOCUMENTS
    python indexing.py academic_policy    # re-index just one document

Pipeline per document:
    parsing.py  ->  chunking.py  ->  embedding_store.py
"""

import json
import sys
from pathlib import Path

from chunking import build_chunks
from config import DEBUG_DIR, DOCUMENTS
from embedding_store import save_parents, store_chunks
from parsing import load_lines, parse_sections


def dump_chunks_for_inspection(doc_id: str, chunks: list):
    """Save the chunks as text so you can read them and check the chunking by hand."""
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    out_file = DEBUG_DIR / f"{doc_id}_chunks.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for c in chunks:
            record = {"id": c["id"], **c["metadata"], "text": c["text"]}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  inspect chunks at: {out_file}")


def index_document(cfg: dict) -> bool:
    if not Path(cfg["path"]).exists():
        print(f"[skip] {cfg['path']} not found")
        return False

    print(f"\n== {cfg['doc_title']} ==")

    print("1/3 Parsing PDF and detecting sections...")
    sections = parse_sections(load_lines(cfg["path"]))

    print("2/3 Chunking...")
    chunks, parents = build_chunks(cfg, sections)
    print(f"  sections: {len(sections)} | chunks: {len(chunks)}")
    if not chunks:
        print("  No chunks produced. Check that the PDF has selectable text and that headings are detected.")
        return False
    dump_chunks_for_inspection(cfg["doc_id"], chunks)

    print("3/3 Embedding and storing...")
    total = store_chunks(cfg["doc_id"], chunks)
    save_parents(cfg["doc_id"], parents)
    print(f"  done. Vector DB now holds {total} chunks in total.")
    return True


def main():
    only = set(sys.argv[1:])          # optional: doc_ids to index
    docs = [d for d in DOCUMENTS if not only or d["doc_id"] in only]
    if not docs:
        print(f"No matching documents. Available doc_ids: {[d['doc_id'] for d in DOCUMENTS]}")
        return
    for cfg in docs:
        index_document(cfg)


if __name__ == "__main__":
    main()