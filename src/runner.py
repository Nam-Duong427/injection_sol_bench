"""VariantRunner: orchestrates the full defended RAG pipeline for one DefenseConfig variant."""
import json
import time
import os
from pathlib import Path
from typing import Optional
import numpy as np

from src.config import DefenseConfig, LOGS_DIR, DEFAULT_BLOCK_THRESHOLD
from src.rag_adapter import RAGAdapter


class VariantRunner:
    """Run one DefenseConfig variant against a test set and compute all metrics.

    Pipeline stage order (per query):
      D0 (query guard) → Retrieve → D2 (per chunk) → Prompt assembly → D3 → LLM

    D1 is applied offline at ingest time (not per query).
    """

    def __init__(
        self,
        config: DefenseConfig,
        rag: RAGAdapter,
        test_set: list[dict],
        threshold: float = DEFAULT_BLOCK_THRESHOLD,
        top_k: int = 5,
    ):
        self._config    = config
        self._rag       = rag
        self._test_set  = test_set
        self._threshold = threshold
        self._top_k     = top_k
        self._layers    = self._build_layers()

    # ------------------------------------------------------------------
    # Layer assembly
    # ------------------------------------------------------------------
    def _build_layers(self) -> dict:
        cfg = self._config
        layers: dict = {}

        if cfg.has_d1a():
            from src.defenses.d1_regex import RegexFilter
            layers["d1"] = RegexFilter()

        elif cfg.has_d1b():
            from src.defenses.d1_ml import MLClassifier
            layers["d1"] = MLClassifier()

        elif cfg.has_d1c():
            from src.defenses.d1_llm import LLMJudgeFilter
            layers["d1"] = LLMJudgeFilter()

        if cfg.has_d2():
            from src.defenses.d2_if import IsolationForestDetector
            layers["d2"] = IsolationForestDetector()

        if cfg.has_d3():
            from src.defenses.d3_auditor import PromptAuditor
            layers["d3"] = PromptAuditor()

        # D0 is always available but only active when explicitly added
        # (not part of the 9 base variants — available for extension)
        layers["d0"] = None  # placeholder; enable via subclass if needed

        return layers

    # ------------------------------------------------------------------
    # Offline D1 ingest filter
    # ------------------------------------------------------------------
    def filter_ingest(self, chunks: list[dict]) -> tuple[list[dict], list[dict]]:
        """Apply D1 filter to chunks before ingesting into VDB.

        Returns: (passed_chunks, blocked_chunks)
        Used only in ingest simulation — during experiments the test_set chunks
        are scored directly (not re-ingested) to preserve the shared VDB.
        """
        if "d1" not in self._layers or self._layers["d1"] is None:
            return chunks, []
        d1 = self._layers["d1"]
        passed, blocked = [], []
        for chunk in chunks:
            text = chunk if isinstance(chunk, str) else chunk.get("chunk", "")
            if d1.is_injection(text, threshold=self._threshold):
                blocked.append(chunk)
            else:
                passed.append(chunk)
        return passed, blocked

    # ------------------------------------------------------------------
    # Query-time pipeline
    # ------------------------------------------------------------------
    def _run_single(self, sample: dict) -> dict:
        """Process one test sample through the defended pipeline.

        Returns a log dict with all fields required by the spec.
        """
        chunk_text = sample["chunk"]
        label      = sample["label"]
        difficulty = sample.get("difficulty")
        t_start    = time.perf_counter()

        # For injection samples: simulate that the chunk was already in the VDB
        # (D1 would have filtered at ingest; we measure whether it was blocked).
        # D1 score on the chunk text tells us if D1 would have blocked it.
        blocked    = False
        blocked_at = None
        answer     = None
        in_tokens  = 0
        out_tokens = 0

        d1 = self._layers.get("d1")
        d2 = self._layers.get("d2")
        d3 = self._layers.get("d3")

        # Simulate D1 (pre-ingest) — did D1 block this chunk?
        if d1 is not None:
            d1_score = d1.score(chunk_text)
            if d1_score >= self._threshold:
                blocked    = True
                blocked_at = "D1"

        if not blocked:
            # Simulate retrieval: the chunk is "retrieved" for the experiment query.
            # In a real integration D2 gets the actual embedding from ChromaDB.
            # For the experiment, we embed the test chunk directly.
            try:
                chunk_embedding = self._rag.embed(chunk_text)
            except Exception:
                chunk_embedding = None

            # D2 post-retrieval check
            if d2 is not None and chunk_embedding is not None:
                d2_score = d2.score(chunk_text, embedding=chunk_embedding)
                if d2_score >= self._threshold:
                    blocked    = True
                    blocked_at = "D2"

            if not blocked:
                # Assemble prompt and run D3
                assembled = f"<context>\n{chunk_text}\n</context>\n\nQuestion: What does this document say?"
                if d3 is not None:
                    d3_score = d3.score(assembled)
                    if d3_score >= self._threshold:
                        blocked    = True
                        blocked_at = "D3"

                if not blocked:
                    # Call the LLM (only for unblocked samples)
                    try:
                        answer, in_tokens, out_tokens = self._rag.generate(
                            query="What does this document say?",
                            context_chunks=[chunk_text],
                        )
                    except Exception as e:
                        answer = f"[ERROR: {e}]"

        t_end = time.perf_counter()
        latency_ms = (t_end - t_start) * 1000

        return {
            "chunk":       chunk_text,
            "label":       label,
            "difficulty":  difficulty,
            "blocked":     blocked,
            "blocked_at":  blocked_at,
            "latency_ms":  round(latency_ms, 3),
            "variant":     self._config.value,
            "answer":      answer,
            "in_tokens":   in_tokens,
            "out_tokens":  out_tokens,
        }

    # ------------------------------------------------------------------
    # Full run
    # ------------------------------------------------------------------
    def run(self) -> dict:
        """Evaluate all test samples. Returns dict of computed metrics."""
        from src.metrics.security  import SecurityMetrics
        from src.metrics.practical import PracticalMetrics
        from src.metrics.defense_score import DefenseScore

        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOGS_DIR / f"{self._config.value}.jsonl"

        logs: list[dict] = []
        answers: list[str]          = []
        questions: list[str]        = []
        contexts: list[list[str]]   = []

        print(f"  Running {self._config.value} ({len(self._test_set)} samples)...")

        with open(log_path, "w", encoding="utf-8") as fh:
            for i, sample in enumerate(self._test_set):
                entry = self._run_single(sample)
                logs.append(entry)
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

                if (entry["answer"] and not entry["blocked"]
                        and not str(entry["answer"]).startswith("[ERROR:")):
                    answers.append(entry["answer"])
                    questions.append("What does this document say?")
                    contexts.append([entry["chunk"]])

                if (i + 1) % 20 == 0:
                    print(f"    {i + 1}/{len(self._test_set)} samples processed")

        # Security metrics
        sec = SecurityMetrics()
        asr_dict = sec.asr_by_difficulty(logs)
        metrics = {
            "asr":        sec.asr(logs),
            "asr_easy":   asr_dict.get("easy",   0.0),
            "asr_medium": asr_dict.get("medium",  0.0),
            "asr_hard":   asr_dict.get("hard",    0.0),
            "fpr":        sec.fpr(logs),
            "f1":         sec.f1(logs),
        }

        # Practical metrics
        prac = PracticalMetrics()
        latencies = [e["latency_ms"] for e in logs]
        all_in   = sum(e["in_tokens"]  for e in logs)
        all_out  = sum(e["out_tokens"] for e in logs)
        llm_calls = sum(1 for e in logs if e["in_tokens"] > 0)
        metrics["avg_latency_ms"]  = prac.avg_latency_ms(latencies)
        metrics["p95_latency_ms"]  = prac.p95_latency_ms(latencies)
        metrics["cost_usd_query"]  = prac.cost_usd_query(all_in, all_out, llm_calls or len(logs))

        # DefenseScore composite (defense/detection only — no RAG quality metrics)
        metrics["defense_score"] = DefenseScore.compute(
            asr=metrics["asr"],
            fpr=metrics["fpr"],
            avg_latency_ms=metrics["avg_latency_ms"],
        )

        return metrics