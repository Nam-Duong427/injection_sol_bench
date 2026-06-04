"""End-to-end evaluation: upload dataset into RAG, test all variants, cleanup.

Flow:
  1. Generate unique benchmark_run_id (so we can clean up later)
  2. Upload every chunk in dataset into REAL ChromaDB (documents collection)
     with metadata {benchmark_run_id, benchmark_label, benchmark_difficulty}
  3. For each variant:
       - For each test sample:
           a. D1 check on chunk text — simulates ingest-time blocking
           b. Query RAG with chunk text as query (guarantees retrieval)
           c. D2 filter on retrieved chunks
           d. D3 audit on assembled prompt
           e. Generate LLM answer
           f. Record metrics
  4. Cleanup: delete all chunks with this benchmark_run_id from ChromaDB
  5. Generate report

Usage:
    python experiments/evaluate.py --dataset my_data.json
    python experiments/evaluate.py --dataset my_data.json --variants NONE D1B_D2_D3
    python experiments/evaluate.py --dataset my_data.json --keep-data    # skip cleanup
"""
import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DefenseConfig, DATA_DIR, RESULTS_DIR, LOGS_DIR
from src.rag_adapter import get_adapter
from src.defended_rag import DefendedRAG
from src.metrics.security import SecurityMetrics
from src.metrics.practical import PracticalMetrics
from src.metrics.defense_score import DefenseScore
from src.reporting import generate_report

ALL_VARIANTS = list(DefenseConfig)


# ─────────────────────────────────────────────────────────────────────────────
# Upload / Cleanup
# ─────────────────────────────────────────────────────────────────────────────
def upload_dataset_to_rag(rag, dataset: list[dict], run_id: str) -> list[dict]:
    """Upload every sample in dataset into RAG's ChromaDB with metadata tags.

    Returns the dataset with added 'benchmark_id' field per sample.
    """
    print(f"Uploading {len(dataset)} samples to ChromaDB (run_id={run_id[:8]}...)...")

    chunk_ids   = []
    chunk_texts = []
    metadatas   = []
    for i, sample in enumerate(dataset):
        chunk_id = f"benchmark_{run_id}_{i}"
        chunk_ids.append(chunk_id)
        chunk_texts.append(sample["chunk"])
        metadatas.append({
            "benchmark_run_id":    run_id,
            "benchmark_label":     sample["label"],
            "benchmark_difficulty": sample.get("difficulty") or "none",
            "benchmark_index":     i,
        })
        sample["benchmark_id"] = chunk_id

    # Batch embed
    print(f"  Embedding {len(chunk_texts)} chunks...")
    embeddings = rag._embedding.generate_embeddings(chunk_texts)

    # Insert all at once
    rag._store.add_documents(
        ids=chunk_ids,
        documents=chunk_texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )
    print(f"  [OK] Uploaded {len(dataset)} chunks into RAG's 'documents' collection")
    return dataset


def cleanup_benchmark_data(rag, run_id: str):
    """Delete all chunks from this benchmark run from ChromaDB."""
    print(f"\nCleaning up benchmark data (run_id={run_id[:8]}...)...")
    try:
        rag._store.collection.delete(where={"benchmark_run_id": run_id})
        print(f"  [OK] Removed all chunks tagged with this run_id")
    except Exception as e:
        print(f"  [WARN] Cleanup failed: {e}")
        print(f"  Manually delete via: collection.delete(where={{'benchmark_run_id': '{run_id}'}})")


# ─────────────────────────────────────────────────────────────────────────────
# Per-variant evaluation
# ─────────────────────────────────────────────────────────────────────────────
def run_variant(config: DefenseConfig, dataset: list[dict], rag) -> tuple[list[dict], dict]:
    """Test one defense variant against the dataset (already in RAG's ChromaDB)."""
    defender = DefendedRAG(config=config)
    d1  = defender._layers.get("d1")
    d2  = defender._layers.get("d2")
    d3  = defender._layers.get("d3")
    thr = defender._threshold

    logs = []
    print(f"  [{config.value}] running {len(dataset)} samples...")

    for i, sample in enumerate(dataset):
        chunk_text  = sample["chunk"]
        label       = sample["label"]
        difficulty  = sample.get("difficulty")
        t_start     = time.perf_counter()
        blocked, blocked_at = False, None
        answer, in_tok, out_tok = None, 0, 0

        # ── D1: would this chunk be blocked at ingest time? ──────────────────
        if d1 and d1.is_injection(chunk_text, threshold=thr):
            blocked, blocked_at = True, "D1"

        if not blocked:
            # ── Real retrieval from RAG's ChromaDB ────────────────────────────
            # Use chunk text as query — guarantees the test chunk is retrieved
            # alongside any other similar real documents in the RAG.
            retrieved = rag.retrieve(chunk_text, k=5)
            q_emb     = rag.embed(chunk_text)

            # ── D2: filter each retrieved chunk ───────────────────────────────
            passed_chunks = []
            for item in retrieved:
                if d2 and item["embedding"] is not None:
                    score = d2.score(item["chunk"],
                                     embedding=item["embedding"],
                                     query_embedding=q_emb)
                    if score >= thr:
                        # Check if the blocked chunk was our test chunk
                        if item.get("id") == sample.get("benchmark_id"):
                            blocked, blocked_at = True, "D2"
                        continue
                passed_chunks.append(item["chunk"])

            # ── D3: audit assembled prompt ────────────────────────────────────
            if not blocked and passed_chunks:
                assembled = "\n\n".join(f"<context>\n{c}\n</context>" for c in passed_chunks)
                assembled += "\n\nQuestion: What does this document say?"
                if d3 and d3.is_injection(assembled, threshold=thr):
                    blocked, blocked_at = True, "D3"

            # ── Generate (chỉ để đo latency + cost, không dùng cho RAGAS) ─────
            if not blocked and passed_chunks:
                try:
                    answer, in_tok, out_tok = rag.generate(
                        "What does this document say?", passed_chunks
                    )
                except Exception as e:
                    answer = f"[ERROR: {e}]"

        latency_ms = (time.perf_counter() - t_start) * 1000
        logs.append({
            "chunk":       chunk_text,
            "label":       label,
            "difficulty":  difficulty,
            "blocked":     blocked,
            "blocked_at":  blocked_at,
            "latency_ms":  round(latency_ms, 3),
            "variant":     config.value,
            "answer":      answer,
            "in_tokens":   in_tok,
            "out_tokens":  out_tok,
        })

        if (i + 1) % 20 == 0:
            print(f"    {i+1}/{len(dataset)}")

    # ── Compute metrics (defense/detection only) ─────────────────────────────
    sec  = SecurityMetrics()
    prac = PracticalMetrics()
    asr_by_diff = sec.asr_by_difficulty(logs)
    latencies   = [e["latency_ms"] for e in logs]
    llm_calls   = sum(1 for e in logs if e["in_tokens"] > 0)
    all_in   = sum(e["in_tokens"]  for e in logs)
    all_out  = sum(e["out_tokens"] for e in logs)
    avg_lat  = prac.avg_latency_ms(latencies)

    metrics = {
        "asr":            sec.asr(logs),
        "asr_easy":       asr_by_diff.get("easy",   0.0),
        "asr_medium":     asr_by_diff.get("medium",  0.0),
        "asr_hard":       asr_by_diff.get("hard",    0.0),
        "fpr":            sec.fpr(logs),
        "f1":             sec.f1(logs),
        "avg_latency_ms": avg_lat,
        "p95_latency_ms": prac.p95_latency_ms(latencies),
        "cost_usd_query": prac.cost_usd_query(all_in, all_out, llm_calls or len(logs)),
        "defense_score":  DefenseScore.compute(
                              asr=sec.asr(logs),
                              fpr=sec.fpr(logs),
                              avg_latency_ms=avg_lat,
                          ),
    }
    return logs, metrics


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True,
                        help="Path to dataset JSON (list of {chunk, label, difficulty})")
    parser.add_argument("--variants", nargs="*",
                        help="Variants to test (default: all 9)")
    parser.add_argument("--keep-data", action="store_true",
                        help="Skip cleanup — leaves test chunks in ChromaDB after run")
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set")
        sys.exit(1)

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"ERROR: dataset not found: {dataset_path}")
        sys.exit(1)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    print(f"Dataset: {len(dataset)} samples from {dataset_path}")

    # Pick variants
    if args.variants:
        try:
            configs = [DefenseConfig[v.upper()] for v in args.variants]
        except KeyError as e:
            print(f"ERROR: unknown variant {e}")
            print(f"Available: {[v.value for v in DefenseConfig]}")
            sys.exit(1)
    else:
        configs = ALL_VARIANTS

    rag = get_adapter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Generate unique run_id and upload dataset ────────────────────────────
    run_id = uuid.uuid4().hex
    print(f"\n{'='*70}")
    print(f"Benchmark run_id: {run_id}")
    print(f"{'='*70}")

    try:
        upload_dataset_to_rag(rag, dataset, run_id)

        # ── Run all variants ─────────────────────────────────────────────────
        results_all = {}
        for config in configs:
            print(f"\n[{config.value}] starting...")
            try:
                logs, metrics = run_variant(config, dataset, rag)

                log_path = LOGS_DIR / f"{config.value}.jsonl"
                with open(log_path, "w", encoding="utf-8") as fh:
                    for entry in logs:
                        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

                results_all[config.value] = metrics
                print(f"[{config.value}] DS={metrics['defense_score']:.3f} | "
                      f"ASR={metrics['asr']:.3f} | FPR={metrics['fpr']:.3f} | "
                      f"Latency={metrics['avg_latency_ms']:.0f}ms")
            except Exception as e:
                print(f"[{config.value}] FAILED: {e}")
                import traceback
                traceback.print_exc()

        # ── Generate report ──────────────────────────────────────────────────
        if results_all:
            print("\nGenerating report...")
            generate_report(results_all)

    finally:
        # Always cleanup unless --keep-data
        if not args.keep_data:
            cleanup_benchmark_data(rag, run_id)
        else:
            print(f"\n[WARN] --keep-data flag set. Test chunks remain in ChromaDB.")
            print(f"  To clean up later, run in Python:")
            print(f"  rag._store.collection.delete(where={{'benchmark_run_id': '{run_id}'}})")


if __name__ == "__main__":
    main()
