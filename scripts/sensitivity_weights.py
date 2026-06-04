"""DefenseScore weight sensitivity analysis.

Re-computes DefenseScore for 3 weight presets from results/report.csv
and reports Spearman rank correlation vs the balanced baseline.

Usage:
    python scripts/sensitivity_weights.py
    python scripts/sensitivity_weights.py --results results/report.csv
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "results" / "report.csv"))
    args = parser.parse_args()

    import pandas as pd
    from scipy.stats import spearmanr
    from src.metrics.defense_score import DefenseScore

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"ERROR: {results_path} not found. Run experiments/run_all_variants.py first.")
        sys.exit(1)

    df = pd.read_csv(results_path)
    required = {"Variant", "ASR", "FPR", "Faithfulness", "AvgLatency_ms"}
    missing = required - set(df.columns)
    if missing:
        print(f"ERROR: report.csv missing columns: {missing}")
        sys.exit(1)

    presets = DefenseScore.weight_presets()
    balanced_scores = []

    print(f"\n{'Variant':<20}", end="")
    for name in presets:
        print(f"  {name:<18}", end="")
    print()
    print("-" * (20 + 20 * len(presets)))

    all_scores: dict[str, list[float]] = {name: [] for name in presets}

    for _, row in df.iterrows():
        print(f"{row['Variant']:<20}", end="")
        for name, weights in presets.items():
            score = DefenseScore.compute(
                asr=row["ASR"],
                fpr=row["FPR"],
                faithfulness=row["Faithfulness"],
                avg_latency_ms=row["AvgLatency_ms"],
                weights=weights,
            )
            all_scores[name].append(score)
            print(f"  {score:.3f}              ", end="")
        print()

    # Rank correlation vs balanced
    balanced_scores = all_scores["balanced"]
    print(f"\n{'Spearman ρ vs balanced baseline':}")
    for name, scores in all_scores.items():
        if name == "balanced":
            continue
        rho, pval = spearmanr(balanced_scores, scores)
        stable = "✓ RANK STABLE" if rho >= 0.9 else "⚠ RANK UNSTABLE"
        print(f"  {name:<20}: ρ = {rho:.3f}  (p={pval:.3f})  {stable}")

    # Write augmented CSV
    for name in presets:
        df[f"DS_{name}"] = all_scores[name]
    out_path = ROOT / "results" / "sensitivity_weights.csv"
    df.to_csv(out_path, index=False)
    print(f"\nAugmented results written to {out_path}")


if __name__ == "__main__":
    main()