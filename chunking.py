"""
chunking.py: Stage 2 of indexing.

sections  ->  chunks (with context prefix + metadata)  and  parent sections

- Short sections stay as one chunk.
- Long sections are split at paragraph / sentence boundaries with a small overlap.
- Every chunk text starts with its heading path, e.g.
      "Academic Policy > 4. Attendance > 4.2 Medical Leave"
  so the embedding knows where the text belongs.
"""

import re

from config import MAX_CHARS, OVERLAP_CHARS


def split_body(body: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP_CHARS):
    """Split one section's text into pieces of at most ~max_chars."""
    if len(body) <= max_chars:
        return [body]

    # 1. Split into paragraphs
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]

    # 2. Break any oversized paragraph on sentence boundaries
    pieces = []
    for p in paragraphs:
        if len(p) <= max_chars:
            pieces.append(p)
            continue
        current = ""
        for sentence in re.split(r"(?<=[.!?])\s+", p):
            if current and len(current) + len(sentence) + 1 > max_chars:
                pieces.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            pieces.append(current)

    # 3. Pack pieces into chunks; each new chunk starts with the tail of the previous one
    chunks, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > max_chars:
            chunks.append(current)
            tail = current[-overlap:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail   # start on a word boundary
            current = f"{tail}\n\n{piece}"
        else:
            current = f"{current}\n\n{piece}".strip()
    if current:
        chunks.append(current)
    return chunks


def build_chunks(doc_cfg: dict, sections: list):
    """
    Returns:
        chunks:  list of {"id", "text", "metadata"}  -> goes into the vector DB
        parents: {section_id: {"path", "page", "text"}} -> full sections for parent-child retrieval
    """
    chunks, parents = [], {}

    for s_idx, sec in enumerate(sections):
        section_id = f"{doc_cfg['doc_id']}::sec{s_idx:04d}"
        path_str = " > ".join([doc_cfg["doc_title"]] + sec["path"])
        parents[section_id] = {"path": path_str, "page": sec["page"], "text": sec["body"]}

        last_title = sec["path"][-1] if sec["path"] else ""
        number = re.match(r"^(\d+(?:\.\d+)*)", last_title)

        for c_idx, piece in enumerate(split_body(sec["body"])):
            chunks.append(
                {
                    "id": f"{section_id}::c{c_idx:02d}",
                    "text": f"{path_str}\n\n{piece}",      # context prefix is embedded with the text
                    "metadata": {
                        "doc_id": doc_cfg["doc_id"],
                        "doc_title": doc_cfg["doc_title"],
                        "version": doc_cfg["version"],
                        "section_path": path_str,
                        "section_number": number.group(1) if number else "",
                        "section_id": section_id,          # links the chunk to its parent section
                        "page": sec["page"],
                    },
                }
            )
    return chunks, parents