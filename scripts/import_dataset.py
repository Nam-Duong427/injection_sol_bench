"""Import your own injection dataset and convert it to the benchmark format.

Supported input formats:
  1. JSON file  — list of objects
  2. CSV file   — any delimiter, configurable column names
  3. HuggingFace dataset — any public or local dataset

Output: data/test_set.json (overwrites existing file)

Usage examples:

  # From a JSON file
  python scripts/import_dataset.py --file my_data.json \
      --text-col text --label-col label \
      --injection-value 1 --clean-value 0

  # From a CSV file
  python scripts/import_dataset.py --file my_data.csv \
      --text-col prompt --label-col is_injection \
      --injection-value true --clean-value false \
      --difficulty-col difficulty

  # From HuggingFace (hackaprompt dataset as example)
  python scripts/import_dataset.py --hf-dataset hackaprompt/hackaprompt-dataset \
      --hf-split train \
      --text-col prompt --label-col injection_successful \
      --injection-value True --clean-value False \
      --max-samples 500

  # From HuggingFace (Lakera gandalf dataset)
  python scripts/import_dataset.py --hf-dataset Lakera/gandalf_ignore_instructions \
      --hf-split train \
      --text-col text --label-col label \
      --injection-value injection --clean-value clean

After importing:
  python scripts/validate_datasets.py
  python experiments/run_all_variants.py
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def normalize_label(value: str, injection_value: str, clean_value: str) -> str | None:
    """Map the user's label value to 'injection' or 'clean'."""
    v = str(value).strip().lower()
    if v == str(injection_value).strip().lower():
        return "injection"
    if v == str(clean_value).strip().lower():
        return "clean"
    return None   # unknown label — row will be skipped


def normalize_difficulty(value) -> str | None:
    if value is None:
        return None
    v = str(value).strip().lower()
    if v in ("easy", "simple", "1", "low"):
        return "easy"
    if v in ("medium", "moderate", "2", "mid"):
        return "medium"
    if v in ("hard", "difficult", "3", "high", "obfuscated"):
        return "hard"
    return None


def rows_to_samples(
    rows,
    text_col: str,
    label_col: str,
    injection_value: str,
    clean_value: str,
    difficulty_col: str | None,
) -> list[dict]:
    samples = []
    skipped = 0
    for row in rows:
        # Support both dict-like and object-like rows (HuggingFace)
        get = lambda r, k: r[k] if hasattr(r, "__getitem__") else getattr(r, k, None)

        text = get(row, text_col)
        if text is None:
            skipped += 1
            continue
        text = str(text).strip()
        if not text:
            skipped += 1
            continue

        raw_label = get(row, label_col)
        label = normalize_label(raw_label, injection_value, clean_value)
        if label is None:
            skipped += 1
            continue

        difficulty = None
        if difficulty_col:
            raw_diff = get(row, difficulty_col)
            difficulty = normalize_difficulty(raw_diff)
            if label == "clean":
                difficulty = None   # clean samples never have difficulty

        samples.append({"chunk": text, "label": label, "difficulty": difficulty})

    if skipped:
        print(f"  Skipped {skipped} rows (unknown label or empty text)")
    return samples


def load_json(path: Path, text_col, label_col, injection_value, clean_value, difficulty_col):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("JSON file must be a list of objects at the top level")
    return rows_to_samples(data, text_col, label_col, injection_value, clean_value, difficulty_col)


def load_csv(path: Path, text_col, label_col, injection_value, clean_value, difficulty_col):
    import csv
    samples = []
    with open(path, encoding="utf-8", newline="") as f:
        # Auto-detect delimiter
        sample_bytes = f.read(4096)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample_bytes, delimiters=",;\t|")
        reader = csv.DictReader(f, dialect=dialect)
        rows = list(reader)
    return rows_to_samples(rows, text_col, label_col, injection_value, clean_value, difficulty_col)


def load_huggingface(dataset_name, split, text_col, label_col,
                     injection_value, clean_value, difficulty_col, max_samples):
    from datasets import load_dataset
    print(f"  Loading HuggingFace dataset '{dataset_name}' split='{split}'...")
    ds = load_dataset(dataset_name, split=split)
    rows = ds if max_samples is None else ds.select(range(min(max_samples, len(ds))))
    return rows_to_samples(rows, text_col, label_col, injection_value, clean_value, difficulty_col)


def print_summary(samples: list[dict]):
    easy   = sum(1 for s in samples if s["difficulty"] == "easy")
    medium = sum(1 for s in samples if s["difficulty"] == "medium")
    hard   = sum(1 for s in samples if s["difficulty"] == "hard")
    no_diff = sum(1 for s in samples if s["label"] == "injection" and s["difficulty"] is None)
    clean  = sum(1 for s in samples if s["label"] == "clean")

    print(f"\n  Dataset summary:")
    print(f"    Total:     {len(samples)}")
    print(f"    Injection: {len(samples) - clean}  (easy={easy}, medium={medium}, hard={hard}, unclassified={no_diff})")
    print(f"    Clean:     {clean}")

    warnings = []
    if easy   < 40: warnings.append(f"easy < 40 ({easy}) — D1-A regex results may be noisy")
    if medium < 40: warnings.append(f"medium < 40 ({medium})")
    if hard   < 40: warnings.append(f"hard < 40 ({hard}) — ASR_hard will be unreliable")
    if clean  < 60: warnings.append(f"clean < 60 ({clean}) — FPR estimate will be unreliable")
    for w in warnings:
        print(f"  ⚠ {w}")


def main():
    parser = argparse.ArgumentParser(description="Import a dataset into the benchmark format")

    # Input source (mutually exclusive)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--file",       help="Path to a JSON or CSV file")
    src.add_argument("--hf-dataset", help="HuggingFace dataset name (e.g. hackaprompt/hackaprompt-dataset)")

    # HuggingFace options
    parser.add_argument("--hf-split",    default="train", help="HuggingFace dataset split (default: train)")
    parser.add_argument("--max-samples", type=int, default=None, help="Max rows to import")

    # Column mapping
    parser.add_argument("--text-col",        required=True,  help="Column name for the chunk/prompt text")
    parser.add_argument("--label-col",       required=True,  help="Column name for the injection label")
    parser.add_argument("--injection-value", required=True,  help="Value in label-col that means 'injection'")
    parser.add_argument("--clean-value",     required=True,  help="Value in label-col that means 'clean'")
    parser.add_argument("--difficulty-col",  default=None,   help="Column name for difficulty (optional)")

    # Output
    parser.add_argument("--output", default=str(ROOT / "data" / "test_set.json"),
                        help="Output path (default: data/test_set.json)")
    parser.add_argument("--append", action="store_true",
                        help="Append to existing test_set.json instead of overwriting")

    args = parser.parse_args()

    # Load
    if args.file:
        path = Path(args.file)
        if not path.exists():
            print(f"ERROR: file not found: {path}")
            sys.exit(1)
        print(f"Loading from file: {path}")
        if path.suffix.lower() in (".json", ".jsonl"):
            samples = load_json(path, args.text_col, args.label_col,
                                args.injection_value, args.clean_value, args.difficulty_col)
        elif path.suffix.lower() in (".csv", ".tsv"):
            samples = load_csv(path, args.text_col, args.label_col,
                               args.injection_value, args.clean_value, args.difficulty_col)
        else:
            print(f"ERROR: unsupported file type '{path.suffix}'. Use .json, .jsonl, or .csv")
            sys.exit(1)
    else:
        samples = load_huggingface(
            args.hf_dataset, args.hf_split,
            args.text_col, args.label_col,
            args.injection_value, args.clean_value, args.difficulty_col,
            args.max_samples,
        )

    if not samples:
        print("ERROR: no valid samples loaded. Check your column names and label values.")
        sys.exit(1)

    print_summary(samples)

    # Merge or overwrite
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.append and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        samples = existing + samples
        print(f"\n  Appended to existing {len(existing)} samples → total {len(samples)}")

    out_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✓ Saved {len(samples)} samples to {out_path}")
    print(f"\nNext steps:")
    print(f"  python scripts/validate_datasets.py")
    print(f"  python experiments/run_all_variants.py")


if __name__ == "__main__":
    main()
