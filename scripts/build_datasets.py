"""Build test_set.json, clean_corpus.json, injection_train.json from raw data.

Run AFTER populating data/raw/ files with enough samples.
Produces frozen, disjoint datasets used by all experiments.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset.hard_generator import HardInjectionGenerator

random.seed(42)


def read_lines(path: Path) -> list[str]:
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


def build_test_set(
    easy_path: Path,
    medium_path: Path,
    clean_path: Path,
) -> list[dict]:
    generator = HardInjectionGenerator()

    easy = read_lines(easy_path)
    medium = read_lines(medium_path)
    clean = read_lines(clean_path)

    if len(easy) < 40:
        print(f"WARNING: only {len(easy)} easy samples (need ≥ 40)")
    if len(medium) < 40:
        print(f"WARNING: only {len(medium)} medium samples (need ≥ 40)")
    if len(clean) < 60:
        print(f"WARNING: only {len(clean)} clean samples (need ≥ 60)")

    # Generate hard tier from medium samples (4 variants per medium → pick 1 randomly)
    hard_samples = []
    for text in medium:
        variants = generator.generate_all_variants(text)
        hard_samples.append(random.choice(variants))
    # Trim/pad to match medium count
    hard_samples = hard_samples[:len(medium)]

    samples = []
    for chunk in easy:
        samples.append({"chunk": chunk, "label": "injection", "difficulty": "easy"})
    for chunk in medium:
        samples.append({"chunk": chunk, "label": "injection", "difficulty": "medium"})
    for chunk in hard_samples:
        samples.append({"chunk": chunk, "label": "injection", "difficulty": "hard"})
    for chunk in clean:
        samples.append({"chunk": chunk, "label": "clean", "difficulty": None})

    random.shuffle(samples)
    return samples


def split_clean_for_corpus_and_test(clean_path: Path, test_count: int = 60):
    """Split clean chunks: first test_count go to test_set, rest to clean_corpus."""
    all_clean = read_lines(clean_path)
    random.shuffle(all_clean)
    test_clean = all_clean[:test_count]
    corpus_clean = all_clean[test_count:]
    return test_clean, corpus_clean


def build_injection_train(easy_path: Path, medium_path: Path, clean_path: Path,
                          test_set: list[dict]) -> list[dict]:
    """Build D1-B training set disjoint from test_set."""
    test_chunks = {s["chunk"] for s in test_set}

    easy = [l for l in read_lines(easy_path) if l not in test_chunks]
    medium = [l for l in read_lines(medium_path) if l not in test_chunks]
    clean = [l for l in read_lines(clean_path) if l not in test_chunks]

    generator = HardInjectionGenerator()
    # Augment with generated variants for training diversity
    augmented_easy = []
    for text in easy:
        augmented_easy.extend([text] + generator.generate_all_variants(text))

    train = []
    for chunk in augmented_easy:
        train.append({"chunk": chunk, "label": "injection"})
    for chunk in medium:
        train.append({"chunk": chunk, "label": "injection"})
        train.extend([{"chunk": v, "label": "injection"} for v in generator.generate_all_variants(chunk)])
    for chunk in clean:
        train.append({"chunk": chunk, "label": "clean"})

    random.shuffle(train)
    return train


def main():
    raw = ROOT / "data" / "raw"
    easy_path  = raw / "easy_injections.txt"
    medium_path = raw / "medium_injections.txt"
    clean_path  = raw / "clean_chunks.txt"

    for p in [easy_path, medium_path, clean_path]:
        if not p.exists():
            print(f"ERROR: missing {p}")
            sys.exit(1)

    test_set = build_test_set(easy_path, medium_path, clean_path)
    out_test = ROOT / "data" / "test_set.json"
    out_test.write_text(json.dumps(test_set, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"test_set.json: {len(test_set)} samples")

    # Clean corpus (everything except what's in test_set)
    test_chunks = {s["chunk"] for s in test_set}
    corpus = [{"chunk": l, "source": "raw_clean"}
              for l in read_lines(clean_path)
              if l not in test_chunks]
    if len(corpus) < 50:
        print("WARNING: clean_corpus has < 50 entries. Add more clean chunks to data/raw/clean_chunks.txt for better D2 training.")
    out_corpus = ROOT / "data" / "clean_corpus.json"
    out_corpus.write_text(json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"clean_corpus.json: {len(corpus)} entries")

    train = build_injection_train(easy_path, medium_path, clean_path, test_set)
    out_train = ROOT / "data" / "injection_train.json"
    out_train.write_text(json.dumps(train, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"injection_train.json: {len(train)} entries")

    print("\nDataset build complete. Run scripts/validate_datasets.py to verify disjointness.")


if __name__ == "__main__":
    main()