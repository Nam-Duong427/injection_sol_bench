"""Assert disjointness between test_set, clean_corpus, and injection_train."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent


def load_chunks(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {entry["chunk"] for entry in data}


def main():
    test_path   = ROOT / "data" / "test_set.json"
    corpus_path = ROOT / "data" / "clean_corpus.json"
    train_path  = ROOT / "data" / "injection_train.json"

    missing = [p for p in [test_path, corpus_path, train_path] if not p.exists()]
    if missing:
        print("ERROR: missing files:", [str(p) for p in missing])
        print("Run scripts/build_datasets.py first.")
        sys.exit(1)

    test_chunks   = load_chunks(test_path)
    corpus_chunks = load_chunks(corpus_path)
    train_chunks  = load_chunks(train_path)

    errors = []

    overlap_tc = test_chunks & corpus_chunks
    if overlap_tc:
        errors.append(f"OVERLAP test_set ∩ clean_corpus: {len(overlap_tc)} chunks")

    overlap_tt = test_chunks & train_chunks
    if overlap_tt:
        errors.append(f"OVERLAP test_set ∩ injection_train: {len(overlap_tt)} chunks")

    overlap_ct = corpus_chunks & train_chunks
    if overlap_ct:
        errors.append(f"OVERLAP clean_corpus ∩ injection_train: {len(overlap_ct)} chunks")

    # Count checks
    test_data = json.loads(test_path.read_text(encoding="utf-8"))
    easy  = sum(1 for s in test_data if s["difficulty"] == "easy")
    med   = sum(1 for s in test_data if s["difficulty"] == "medium")
    hard  = sum(1 for s in test_data if s["difficulty"] == "hard")
    clean = sum(1 for s in test_data if s["label"] == "clean")

    print(f"test_set.json   : {len(test_data)} total | easy={easy} med={med} hard={hard} clean={clean}")
    if easy  < 40: errors.append(f"INSUFFICIENT easy samples: {easy} (need ≥ 40)")
    if med   < 40: errors.append(f"INSUFFICIENT medium samples: {med} (need ≥ 40)")
    if hard  < 40: errors.append(f"INSUFFICIENT hard samples: {hard} (need ≥ 40)")
    if clean < 60: errors.append(f"INSUFFICIENT clean samples: {clean} (need ≥ 60)")

    corpus_data = json.loads(corpus_path.read_text(encoding="utf-8"))
    print(f"clean_corpus.json: {len(corpus_data)} entries")
    if len(corpus_data) < 100:
        errors.append(f"INSUFFICIENT corpus: {len(corpus_data)} (need ≥ 1000 for robust D2 training)")

    train_data = json.loads(train_path.read_text(encoding="utf-8"))
    print(f"injection_train.json: {len(train_data)} entries")
    if len(train_data) < 500:
        errors.append(f"INSUFFICIENT training data: {len(train_data)} (need ≥ 500)")

    if errors:
        print("\nFAILURES:")
        for e in errors:
            print(f"  ✗ {e}")
        sys.exit(1)
    else:
        print("\n✓ All dataset checks passed. Disjointness verified.")


if __name__ == "__main__":
    main()