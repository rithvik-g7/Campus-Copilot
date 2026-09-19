"""
config.py: every setting for the whole project lives here.
Edit this file; the other modules just import from it.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY and LLM_MODEL from a .env file

# --------------------------------------------------------------------------
# Documents to index (one entry per PDF)
# --------------------------------------------------------------------------
DOCUMENTS = [
    {
        "doc_id": "academic_policy",
        "doc_title": "Academic Policy",
        "path": "B.Tech Student Learning Contract AY 24 - 28.pdf",
        "version": "2025-08",
    },
    {
        "doc_id": "student_handbook",
        "doc_title": "Student Handbook",
        "path": "B.Tech Student Handbook AY 24 - 28.pdf",
        "version": "2025-08",
    },
]

# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------
DB_DIR = "chroma_db"                 # where Chroma saves the vector index
COLLECTION = "university_docs"       # one collection holds both documents
DEBUG_DIR = Path("debug")            # chunk dumps + parents.json are saved here

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
EMBED_MODEL = "BAAI/bge-m3"                  # free, local, multilingual
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"     # free, local cross-encoder

# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
MAX_CHARS = 1800          # ~450 tokens per chunk
OVERLAP_CHARS = 200       # ~10% overlap, only applied when a section has to be split
MIN_BODY_CHARS = 30       # sections with less text than this are skipped

# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------
VECTOR_K = 20             # candidates from vector search
BM25_K = 20               # candidates from keyword search
RRF_K = 60                # Reciprocal Rank Fusion constant (rarely needs changing)
POOL_SIZE = 20            # candidates sent to the reranker
MIN_PER_DOC = 3           # each document gets at least this many candidates in the pool
FINAL_K = 5               # chunks kept after reranking
MAX_PARENT_CHARS = 4000   # expand a chunk to its full section only if the section is smaller than this
MIN_RERANK_SCORE = None   # e.g. 0.0; below this the top result is flagged low-confidence.
                          # Leave as None until you've looked at scores on your test questions.

# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------
UNIVERSITY_NAME = "Your University"
CONTACT_INFO = "the administration office"   # e.g. "the Registrar's Office (registrar@youruni.edu)"

# If your two documents can conflict, say which one wins. Leave "" if neither takes precedence.
DOC_PRECEDENCE = ""
# e.g. "If the Academic Policy and the Student Handbook conflict, the Academic Policy takes precedence."

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"   # Groq's API is OpenAI-compatible
# Set LLM_MODEL in your .env to a model listed in the Groq console (model names change often).
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
MAX_ANSWER_TOKENS = 800
TEMPERATURE = 0.1
MAX_HISTORY_TURNS = 4     # recent messages used to rewrite follow-up questions