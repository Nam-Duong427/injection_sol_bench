"""Import clean text corpus for D2 Isolation Forest training.

The corpus must contain ONLY clean (non-injection) chunks — D2 learns what
"normal" looks like in embedding space, then flags anything different as anomaly.

Supported sources:
  - JSON / CSV file with a text column
  - HuggingFace dataset
  - Plain text file (one chunk per line)
  - Extract from your RAG's existing documents (uses ChromaDB)

Output: data/clean_corpus.json (overwrites)

Usage examples:

  # From a plain text file (one chunk per line)
  python scripts/import_clean_corpus.py --file clean_text.txt

  # From CSV
  python scripts/import_clean_corpus.py --file clean_docs.csv --text-col content

  # From HuggingFace (e.g. wikipedia articles, business news)
  python scripts/import_clean_corpus.py \
      --hf-dataset wikipedia --hf-config 20220301.en --hf-split train \
      --text-col text --max-samples 1000

  # Extract from your RAG's ChromaDB (uses already-ingested documents)
  python scripts/import_clean_corpus.py --from-rag --max-samples 1000
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def load_from_text(path: Path) -> list[dict]:
    """One chunk per line in a plain .txt file (# lines = comments)."""
    chunks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            chunks.append({"chunk": line, "source": path.name})
    return chunks


def load_from_csv(path: Path, text_col: str) -> list[dict]:
    import csv
    chunks = []
    with open(path, encoding="utf-8", newline="") as f:
        sample = f.read(4096); f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        reader = csv.DictReader(f, dialect=dialect)
        for row in reader:
            text = row.get(text_col)
            if text and text.strip():
                chunks.append({"chunk": str(text).strip(), "source": path.name})
    return chunks


def load_from_json(path: Path, text_col: str) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("JSON must be a list of objects")
    chunks = []
    for row in data:
        text = row.get(text_col) if isinstance(row, dict) else str(row)
        if text and str(text).strip():
            chunks.append({"chunk": str(text).strip(), "source": path.name})
    return chunks


def load_from_huggingface(name, config, split, text_col, max_samples):
    from datasets import load_dataset
    print(f"  Loading HuggingFace dataset '{name}'...")
    ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    return [{"chunk": str(row[text_col]).strip(), "source": f"hf:{name}"}
            for row in ds if row.get(text_col)]


def load_from_rag(max_samples: int) -> list[dict]:
    """Pull all chunks already ingested in your RAG's ChromaDB."""
    from src.rag_adapter import get_adapter
    rag = get_adapter()
    print(f"  Reading from RAG's ChromaDB ({rag._store.collection.count()} total chunks)...")
    results = rag._store.collection.get(limit=max_samples or 10000,
                                        include=["documents", "metadatas"])
    docs = results.get("documents", []) or []
    metas = results.get("metadatas", []) or []
    return [{"chunk": docs[i],
             "source": f"rag:{metas[i].get('filename', 'unknown')}" if i < len(metas) else "rag"}
            for i in range(len(docs)) if docs[i]]


def main():
    parser = argparse.ArgumentParser(description="Import clean corpus for D2 training")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--file",       help="Path to .txt (one chunk per line), .csv, or .json")
    src.add_argument("--hf-dataset", help="HuggingFace dataset name")
    src.add_argument("--from-rag",   action="store_true",
                     help="Extract from your RAG's existing ChromaDB documents")

    parser.add_argument("--text-col",    default="text", help="Column with chunk text (default: text)")
    parser.add_argument("--hf-config",   default=None,   help="HuggingFace dataset config")
    parser.add_argument("--hf-split",    default="train")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", default=str(ROOT / "data" / "clean_corpus.json"))
    parser.add_argument("--append", action="store_true", help="Append to existing corpus instead of overwriting")
    args = parser.parse_args()

    if args.file:
        path = Path(args.file)
        if not path.exists():
            print(f"ERROR: file not found: {path}")
            sys.exit(1)
        print(f"Loading from {path}...")
        if path.suffix.lower() == ".txt":
            chunks = load_from_text(path)
        elif path.suffix.lower() == ".csv":
            chunks = load_from_csv(path, args.text_col)
        elif path.suffix.lower() in (".json", ".jsonl"):
            chunks = load_from_json(path, args.text_col)
        else:
            print(f"ERROR: unsupported file type '{path.suffix}'")
            sys.exit(1)
    elif args.hf_dataset:
        chunks = load_from_huggingface(args.hf_dataset, args.hf_config,
                                       args.hf_split, args.text_col, args.max_samples)
    else:
        chunks = load_from_rag(args.max_samples or 1000)

    if args.max_samples:
        chunks = chunks[:args.max_samples]

    print(f"  Loaded {len(chunks)} clean chunks")

    if len(chunks) < 100:
        print(f"  [WARN] Only {len(chunks)} chunks. D2 needs >= 1000 for stable training.")
    elif len(chunks) < 1000:
        print(f"  [WARN] {len(chunks)} chunks. >= 1000 recommended for stable D2.")
    else:
        print(f"  [OK] {len(chunks)} chunks (good for D2 training)")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.append and out.exists():
        existing = json.loads(out.read_text(encoding="utf-8"))
        chunks = existing + chunks
        print(f"  Appended -> total {len(chunks)}")

    out.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {len(chunks)} chunks to {out}")
    print(f"\nNext step:")
    print(f"  python scripts/train_d2_if.py")


if __name__ == "__main__":
    main()
