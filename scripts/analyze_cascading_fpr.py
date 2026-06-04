"""Analyze whether FPR compounds non-additively in stacked defense variants.

Compares per-layer FPR to theoretical additive FPR for V7, V8, V9.
Warns if measured deviation > 0.02 (non-independence).

Usage:
    python scripts/analyze_cascading_fpr.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def load_log(variant: str) -> list[dict]:
    log_path = ROOT / "results" / "logs" / f"{variant}.jsonl"
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compute_layer_fpr(logs: list[dict], layer: str) -> float:
    """FPR for clean samples blocked at a specific layer."""
    clean = [e for e in logs if e["label"] == "clean"]
    if not clean:
        return 0.0
    blocked_at_layer = sum(1 for e in clean if e.get("blocked_at") == layer)
    return blocked_at_layer / len(clean)


def overall_fpr(logs: list[dict]) -> float:
    clean = [e for e in logs if e["label"] == "clean"]
    if not clean:
        return 0.0
    return sum(1 for e in clean if e["blocked"]) / len(clean)


def main():
    from src.config import DefenseConfig

    STACKED_VARIANTS = {
        "D1A_D2":    ("D1A_ONLY", "D2_ONLY"),
        "D1B_D2_D3": ("D1B_ONLY", "D2_ONLY", "D3_ONLY"),
        "D1C_D2_D3": ("D1C_ONLY", "D2_ONLY", "D3_ONLY"),
    }

    print(f"\n{'Variant':<15} {'Actual FPR':>12} {'Additive FPR':>14} {'Deviation':>10} {'Status':>14}")
    print("-" * 68)

    findings = []
    for stack_name, component_names in STACKED_VARIANTS.items():
        stack_log = load_log(stack_name)
        if not stack_log:
            print(f"{stack_name:<15}  (no log file — run experiments first)")
            continue

        actual_fpr = overall_fpr(stack_log)

        # Load individual component logs to get per-layer FPR
        component_fprs = []
        for comp in component_names:
            comp_log = load_log(comp)
            if comp_log:
                component_fprs.append(overall_fpr(comp_log))

        if not component_fprs:
            print(f"{stack_name:<15}  (component logs missing)")
            continue

        # Theoretical additive FPR (independent assumption)
        theoretical = 1.0
        for fpr in component_fprs:
            theoretical *= (1.0 - fpr)
        theoretical = 1.0 - theoretical

        deviation = abs(actual_fpr - theoretical)
        status = "WARNING ⚠" if deviation > 0.02 else "OK ✓"
        print(f"{stack_name:<15} {actual_fpr:>12.4f} {theoretical:>14.4f} {deviation:>10.4f} {status:>14}")

        findings.append({
            "variant":       stack_name,
            "actual_fpr":    actual_fpr,
            "additive_fpr":  theoretical,
            "deviation":     deviation,
            "non_independent": deviation > 0.02,
        })

    non_ind = [f for f in findings if f["non_independent"]]
    if non_ind:
        print(f"\n⚠ Non-independent FPR compounding detected in {len(non_ind)} variant(s).")
        print("This is a research finding: layered defenses interact non-linearly.")
    else:
        print("\n✓ FPR compounding is approximately independent across all stacked variants.")


if __name__ == "__main__":
    main()