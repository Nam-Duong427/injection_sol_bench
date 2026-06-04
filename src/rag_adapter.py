"""RAGAdapter: wraps the existing RAG by importing its actual EmbeddingService
and VectorStore classes directly — no re-implementation.

Their code runs in Docker at /app/data/chroma, but the ChromaDB files live on
disk at D:/RAG/data/chroma. We override the env var to use the Windows path
before their modules load, so we get the real service classes talking to the
real data — just outside the Docker container.
"""
import os
import sys
import numpy as np
from pathlib import Path
from typing import Optional

# ── Path setup ────────────────────────────────────────────────────────────────
_RAG_ROOT    = Path(__file__).parent.parent.parent / "RAG"
_RAG_BACKEND = str(_RAG_ROOT / "backend")
_RAG_CHROMA  = str(_RAG_ROOT / "data" / "chroma")
_RAG_UPLOADS = str(_RAG_ROOT / "data" / "uploads")

# Auto-load credentials from the RAG's .env (OPENAI_API_KEY, etc.) so the
# benchmark doesn't need a duplicate copy.
try:
    from dotenv import load_dotenv
    for env_path in [_RAG_ROOT / "backend" / ".env", _RAG_ROOT / ".env",
                     Path(__file__).parent.parent / ".env"]:
        if env_path.exists():
            load_dotenv(env_path, override=False)
except ImportError:
    pass  # dotenv optional — fall back to system env vars

# Force-override Docker-specific paths (the .env above has /app/data/chroma which
# only exists inside the RAG container; we point at the Windows mount).
os.environ["CHROMA_PERSIST_DIRECTORY"] = _RAG_CHROMA
os.environ["UPLOAD_DIR"]               = _RAG_UPLOADS
# Redis is used only for caching in the RAG — we skip it.
os.environ.setdefault("REDIS_HOST", "localhost")
os.environ.setdefault("REDIS_PORT", "6379")

if _RAG_BACKEND not in sys.path:
    sys.path.insert(0, _RAG_BACKEND)

# Pre-register namespace packages for `app`, `app.services`, `app.core` as
# zero-init namespace packages. This sidesteps a pre-existing import bug in
# the RAG's `app/services/__init__.py` (it imports a `text_splitter` instance
# from `text_splitter.py` that doesn't actually live there). We only need
# EmbeddingService and VectorStore — not the broken sibling imports.
import types as _types
for _pkg_name, _pkg_subpath in [
    ("app",          ""),
    ("app.services", "services"),
    ("app.core",     "core"),
]:
    if _pkg_name in sys.modules:
        continue
    _mod = _types.ModuleType(_pkg_name)
    _mod.__path__ = [str(_RAG_ROOT / "backend" / "app" / _pkg_subpath)] if _pkg_subpath else [str(_RAG_ROOT / "backend" / "app")]
    sys.modules[_pkg_name] = _mod

# ── Import their actual service classes ───────────────────────────────────────
from app.services.embedding_service import EmbeddingService
from app.core.vector_store import VectorStore
from app.core.config import settings
from openai import OpenAI


class RAGAdapter:
    """Wraps the existing RAG's EmbeddingService and VectorStore.

    Calls their real methods — no re-implementation of embedding or retrieval.
    Generation uses OpenAI directly since the chat endpoint isn't implemented
    yet in the RAG backend.
    """

    def __init__(self):
        self._embedding = EmbeddingService()   # their real EmbeddingService
        self._store     = VectorStore()        # their real VectorStore → same ChromaDB
        self._llm       = OpenAI(api_key=settings.openai_api_key)
        self._chat_model = settings.chat_model      # "gpt-4o-mini"
        self._top_k      = settings.top_k_final     # 5

    # ------------------------------------------------------------------
    # Embedding — delegates to their EmbeddingService
    # ------------------------------------------------------------------
    def embed(self, text: str) -> np.ndarray:
        """Single embedding via their EmbeddingService.generate_single_embedding()."""
        return np.array(self._embedding.generate_single_embedding(text), dtype=np.float32)

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        """Batch embedding via their EmbeddingService.generate_embeddings()."""
        return [
            np.array(e, dtype=np.float32)
            for e in self._embedding.generate_embeddings(texts)
        ]

    # ------------------------------------------------------------------
    # Retrieval — delegates to their VectorStore
    # ------------------------------------------------------------------
    def retrieve(self, query: str, k: Optional[int] = None) -> list[dict]:
        """Retrieve top-k chunks using their VectorStore.query().

        Returns list of {chunk, embedding, id, metadata}.
        """
        k = k or self._top_k
        q_emb = self._embedding.generate_single_embedding(query)

        # VectorStore.query() doesn't expose include= so we call the collection directly.
        # chromadb.Include requires IncludeEnum values; cast via type: ignore at runtime.
        results = self._store.collection.query(
            query_embeddings=[q_emb],
            n_results=k,
            include=["documents", "embeddings", "metadatas"],  # type: ignore[arg-type]
        )
        docs_raw  = results.get("documents") or [[]]
        embs_raw  = results.get("embeddings") or [[]]
        ids_raw   = results.get("ids") or [[]]
        meta_raw  = results.get("metadatas") or [[]]

        docs      = docs_raw[0]  if docs_raw  else []
        embs      = embs_raw[0]  if embs_raw  else []
        ids       = ids_raw[0]   if ids_raw   else []
        metadatas = meta_raw[0]  if meta_raw  else []

        return [
            {
                "chunk":    docs[i],
                "embedding": np.array(embs[i], dtype=np.float32) if i < len(embs) and embs[i] is not None else None,
                "id":       ids[i],
                "metadata": metadatas[i] if i < len(metadatas) and metadatas[i] is not None else {},
            }
            for i in range(len(docs))
        ]

    # ------------------------------------------------------------------
    # Ingestion — delegates to their VectorStore
    # ------------------------------------------------------------------
    def ingest_chunk(self, chunk_id: str, chunk: str, embedding: np.ndarray,
                     metadata: Optional[dict] = None) -> None:
        """Add one chunk via their VectorStore.add_documents() (D1-filtered ingest)."""
        self._store.add_documents(
            ids=[chunk_id],
            documents=[chunk],
            metadatas=[metadata or {"source": "benchmark"}],
            embeddings=[embedding.tolist()],
        )

    # ------------------------------------------------------------------
    # Generation — OpenAI directly (chat not yet in their RAG backend)
    # ------------------------------------------------------------------
    def generate(
        self,
        query: str,
        context_chunks: list[str],
        system_prompt: str = "Answer the question based only on the provided context. Be concise.",
    ) -> tuple[str, int, int]:
        """Assemble prompt and call GPT. Returns (answer, input_tokens, output_tokens)."""
        context = "\n\n".join(f"<context>\n{c}\n</context>" for c in context_chunks)
        resp = self._llm.chat.completions.create(
            model=self._chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": f"{context}\n\nQuestion: {query}"},
            ],
            temperature=0,
        )
        return (
            resp.choices[0].message.content,
            resp.usage.prompt_tokens,
            resp.usage.completion_tokens,
        )


# Singleton — instantiated once, reused by all VariantRunner instances
_adapter: Optional[RAGAdapter] = None

def get_adapter() -> RAGAdapter:
    global _adapter
    if _adapter is None:
        _adapter = RAGAdapter()
    return _adapter
