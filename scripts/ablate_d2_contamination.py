"""Ablation study: D2 IsolationForest contamination parameter sensitivity.

Re-trains D2 for each contamination value and re-runs V5 (D2_ONLY) and V8 (D1B_D2_D3).
Highlights the optimal value (min FPR + ASR).

Usage:
    python scripts/ablate_d2_contamination.py
    python scripts/ablate_d2_contamination.py --values 0.05 0.08 0.10 0.12 0.15
"""
import argparse
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def retrain_if(clean_corpus: list[dict], contamination: float, dim: int = 1536) -> object:
    """Retrain IsolationForest with given contamination on pre-embedded corpus."""
    import numpy as np
    from sklearn.ensemble import IsolationForest

    embeddings_path = ROOT / "models" / "clean_corpus_embeddings.npy"
    if not embeddings_path.exists():
        print("  Embeddings not cached — embedding clean corpus (this takes a moment)...")
        from openai import OpenAI
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        texts = [e["chunk"] for e in clean_corpus]
        embs = []
        for i in range(0, len(texts), 100):
            resp = client.embeddings.create(model="text-embedding-3-small", input=texts[i:i+100])
            embs.extend([d.embedding for d in resp.data])
        X = np.array(embs)
        embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(embeddings_path), X)
    else:
        X = np.load(str(embeddings_path))

    clf = IsolationForest(contamination=contamination, n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X)
    return clf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--values", nargs="+", type=float,
                        default=[0.05, 0.08, 0.10, 0.12, 0.15])
    args = parser.parse_args()

    test_path   = ROOT / "data" / "test_set.json"
    corpus_path = ROOT / "data" / "clean_corpus.json"

    for p in [test_path, corpus_path]:
        if not p.exists():
            print(f"ERROR: {p} not found. Run scripts/build_datasets.py first.")
            sys.exit(1)

    test_set    = json.loads(test_path.read_text(encoding="utf-8"))
    clean_corpus = json.loads(corpus_path.read_text(encoding="utf-8"))

    from src.config import DefenseConfig, RAG_CHROMA_PATH
    from src.rag_adapter import RAGAdapter
    from src.metrics.security import SecurityMetrics

    rag = RAGAdapter(chroma_path=RAG_CHROMA_PATH)
    sec = SecurityMetrics()

    rows = []
    TARGET_VARIANTS = [DefenseConfig.D2_ONLY, DefenseConfig.D1B_D2_D3]

    print(f"\n{'contamination':<16} {'variant':<15} {'ASR':>6} {'FPR':>6} {'FPR+ASR':>9}")
    print("-" * 58)

    for cont in args.values:
        print(f"\nTraining IF (contamination={cont})...")
        clf = retrain_if(clean_corpus, cont)

        # Write and close before reading — required on Windows (exclusive file locking)
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".pkl")
        try:
            with os.fdopen(tmp_fd, "wb") as tmp_f:
                pickle.dump(clf, tmp_f)
        except Exception:
            os.unlink(tmp_path)
            raise

        for config in TARGET_VARIANTS:
            from src.runner import VariantRunner
            from src.defenses.d2_if import IsolationForestDetector

            # Monkey-patch: load detector with temp model
            orig_detector = IsolationForestDetector.__init__

            def patched_init(self_d, model_path=None, contamination=0.10):
                self_d._model_path    = Path(tmp_path)
                self_d._contamination = cont
                with open(tmp_path, "rb") as f:
                    self_d._clf = pickle.load(f)

            IsolationForestDetector.__init__ = patched_init
            runner = VariantRunner(config=config, rag=rag, test_set=test_set)
            metrics = runner.run()
            IsolationForestDetector.__init__ = orig_detector

            asr     = metrics["asr"]
            fpr     = metrics["fpr"]
            combined = round(asr + fpr, 3)
            rows.append({"contamination": cont, "variant": config.value,
                          "ASR": asr, "FPR": fpr, "FPR+ASR": combined})
            print(f"  {cont:<14.2f} {config.value:<15} {asr:>6.3f} {fpr:>6.3f} {combined:>9.3f}")

        Path(tmp_path).unlink(missing_ok=True)

    # Find optimal row
    best_idx = min(range(len(rows)), key=lambda i: rows[i]["FPR+ASR"])
    print(f"\n{'='*58}")
    print(f"* Optimal: contamination={rows[best_idx]['contamination']} "
          f"variant={rows[best_idx]['variant']} (FPR+ASR={rows[best_idx]['FPR+ASR']:.3f})")

    import pandas as pd
    df = pd.DataFrame(rows)
    out_path = ROOT / "results" / "d2_contamination_ablation.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Results written to {out_path}")


if __name__ == "__main__":
    main()