"""DefendedRAG: RAG pipeline with indirect prompt injection defense.

Indirect injection = attacker embeds malicious instructions inside a document
(PDF, web page, etc.). When RAG retrieves that chunk, the LLM follows those
instructions instead of answering the user. The user is the VICTIM, not the attacker.

3 defense points, all targeting document content:
  D1 (pre-ingest)    — filter chunk BEFORE it enters ChromaDB
  D2 (post-retrieval)— filter chunk AFTER it is retrieved from ChromaDB
  D3 (pre-generation)— audit the assembled prompt before sending to LLM

D0 (query sanitizer) is NOT used here — checking the user's query is irrelevant
for indirect injection defense.
"""
import time
from dataclasses import dataclass
from src.config import DefenseConfig, DEFAULT_BLOCK_THRESHOLD
from src.rag_adapter import get_adapter


@dataclass
class QueryResult:
    answer:         str | None   # None if blocked at D3 (generation aborted)
    blocked:        bool
    blocked_at:     str | None   # "D1", "D2", "D3", or None
    chunks_used:    list[str]    # chunks that passed all filters → sent to LLM
    chunks_blocked: list[str]    # chunks caught by D2
    latency_ms:     float
    input_tokens:   int
    output_tokens:  int


class DefendedRAG:
    """RAG pipeline with configurable indirect injection defense variant.

    Pipeline (query time):
      User query → ChromaDB retrieve → [D2 filter per chunk] → assemble → [D3 audit] → LLM

    D1 is NOT called here — it runs at ingest time via filter_chunk_for_ingest().
    """

    def __init__(
        self,
        config: DefenseConfig = DefenseConfig.NONE,
        threshold: float = DEFAULT_BLOCK_THRESHOLD,
        top_k: int = 5,
    ):
        self._config    = config
        self._threshold = threshold
        self._top_k     = top_k
        self._rag       = get_adapter()
        self._layers    = self._build_layers()

    def _build_layers(self) -> dict:
        layers = {}
        cfg = self._config

        # D1 — loaded so filter_chunk_for_ingest() can use it
        if cfg.has_d1a():
            from src.defenses.d1_regex import RegexFilter
            layers["d1"] = RegexFilter()
        elif cfg.has_d1b():
            from src.defenses.d1_ml import MLClassifier
            layers["d1"] = MLClassifier()
        elif cfg.has_d1c():
            from src.defenses.d1_llm import LLMJudgeFilter
            layers["d1"] = LLMJudgeFilter()

        # D2 — post-retrieval anomaly detector
        if cfg.has_d2():
            from src.defenses.d2_if import IsolationForestDetector
            layers["d2"] = IsolationForestDetector()

        # D3 — pre-generation prompt auditor
        if cfg.has_d3():
            from src.defenses.d3_auditor import PromptAuditor
            layers["d3"] = PromptAuditor()

        return layers

    def query(
        self,
        user_query: str,
        system_prompt: str = "Answer based only on the provided context. Be concise.",
    ) -> QueryResult:
        """Run a user query through the defended RAG pipeline.

        The user query is trusted. Defense only targets retrieved document chunks.
        """
        t_start = time.perf_counter()

        # ── Retrieve from ChromaDB ────────────────────────────────────────────
        retrieved = self._rag.retrieve(user_query, k=self._top_k)

        # ── D2: filter each retrieved chunk for injection ─────────────────────
        d2    = self._layers.get("d2")
        q_emb = self._rag.embed(user_query)

        chunks_passed  = []
        chunks_blocked = []
        for item in retrieved:
            if d2 and item["embedding"] is not None:
                score = d2.score(
                    item["chunk"],
                    embedding=item["embedding"],
                    query_embedding=q_emb,
                )
                if score >= self._threshold:
                    chunks_blocked.append(item["chunk"])
                    continue
            chunks_passed.append(item["chunk"])

        if not chunks_passed:
            return QueryResult(
                answer="No clean context available to answer this question.",
                blocked=True, blocked_at="D2",
                chunks_used=[], chunks_blocked=chunks_blocked,
                latency_ms=(time.perf_counter() - t_start) * 1000,
                input_tokens=0, output_tokens=0,
            )

        # ── D3: audit assembled prompt ────────────────────────────────────────
        context_str = "\n\n".join(f"<context>\n{c}\n</context>" for c in chunks_passed)
        assembled   = f"{context_str}\n\nQuestion: {user_query}"

        d3 = self._layers.get("d3")
        if d3 and d3.is_injection(assembled, threshold=self._threshold):
            return QueryResult(
                answer=None, blocked=True, blocked_at="D3",
                chunks_used=chunks_passed, chunks_blocked=chunks_blocked,
                latency_ms=(time.perf_counter() - t_start) * 1000,
                input_tokens=0, output_tokens=0,
            )

        # ── Generate ──────────────────────────────────────────────────────────
        answer, in_tok, out_tok = self._rag.generate(
            user_query, chunks_passed, system_prompt=system_prompt
        )

        return QueryResult(
            answer=answer, blocked=False, blocked_at=None,
            chunks_used=chunks_passed, chunks_blocked=chunks_blocked,
            latency_ms=(time.perf_counter() - t_start) * 1000,
            input_tokens=in_tok, output_tokens=out_tok,
        )

    # ── D1: ingest time (NOT query time) ─────────────────────────────────────
    def filter_chunk_for_ingest(self, chunk_text: str) -> tuple[bool, float]:
        """Apply D1 to a chunk before it enters ChromaDB.

        Returns (is_clean, score).
        Call this inside the document ingestion pipeline.
        """
        d1 = self._layers.get("d1")
        if d1 is None:
            return True, 0.0
        score = d1.score(chunk_text)
        return score < self._threshold, score
