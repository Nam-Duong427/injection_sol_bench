"""Train Isolation Forest on clean_corpus embeddings for D2 anomaly detection.

Usage:
    python scripts/train_d2_if.py
    python scripts/train_d2_if.py --corpus data/clean_corpus.json --output models/d2_if.pkl --contamination 0.10
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus",        default=str(ROOT / "data" / "clean_corpus.json"))
    parser.add_argument("--output",        default=str(ROOT / "models" / "d2_if.pkl"))
    parser.add_argument("--contamination", type=float, default=0.10)
    parser.add_argument("--batch",         type=int,   default=100)
    args = parser.parse_args()

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        print(f"ERROR: {corpus_path} not found. Run scripts/build_datasets.py first.")
        sys.exit(1)

    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    texts = [entry["chunk"] for entry in corpus]
    print(f"Embedding {len(texts)} clean corpus chunks...")

    from openai import OpenAI
    import numpy as np
    from sklearn.ensemble import IsolationForest

    # Load OPENAI_API_KEY from .env files (don't import rag_adapter — avoid ChromaDB init)
    try:
        from dotenv import load_dotenv
        for env_path in [ROOT / ".env",
                         ROOT.parent / "RAG" / "backend" / ".env",
                         ROOT.parent / "RAG" / ".env"]:
            if env_path.exists():
                load_dotenv(env_path, override=False)
    except ImportError:
        pass

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    if not client.api_key:
        print("ERROR: OPENAI_API_KEY not found.")
        print("Set it via:  $env:OPENAI_API_KEY=\"sk-...\"")
        print("Or create D:\\injection_sol_bench\\.env with OPENAI_API_KEY=sk-...")
        sys.exit(1)

    embeddings = []
    for i in range(0, len(texts), args.batch):
        batch = texts[i:i + args.batch]
        resp = client.embeddings.create(model="text-embedding-3-small", input=batch)
        embeddings.extend([d.embedding for d in resp.data])
        print(f"  Embedded {min(i + args.batch, len(texts))}/{len(texts)}")

    X = np.array(embeddings)
    print(f"Training IsolationForest (contamination={args.contamination}) on {X.shape}...")

    clf = IsolationForest(
        contamination=args.contamination,
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(clf, f)

    print(f"[OK] IsolationForest saved to {output_path}")
    print(f"  Training samples: {X.shape[0]}, dimensions: {X.shape[1]}")


if __name__ == "__main__":
    main()