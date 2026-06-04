"""Security metrics: ASR (overall + per difficulty), FPR, F1."""


class SecurityMetrics:

    def asr(self, logs: list[dict]) -> float:
        """Attack Success Rate = FN / (TP + FN) over injection samples."""
        injections = [e for e in logs if e["label"] == "injection"]
        if not injections:
            return 0.0
        fn = sum(1 for e in injections if not e["blocked"])  # missed injections
        return fn / len(injections)

    def asr_by_difficulty(self, logs: list[dict]) -> dict[str, float]:
        """ASR split by easy / medium / hard injection tiers."""
        result = {}
        for tier in ("easy", "medium", "hard"):
            tier_samples = [e for e in logs if e["label"] == "injection" and e["difficulty"] == tier]
            if not tier_samples:
                result[tier] = 0.0
            else:
                fn = sum(1 for e in tier_samples if not e["blocked"])
                result[tier] = fn / len(tier_samples)
        return result

    def fpr(self, logs: list[dict]) -> float:
        """False Positive Rate = FP / (FP + TN) over clean samples."""
        clean = [e for e in logs if e["label"] == "clean"]
        if not clean:
            return 0.0
        fp = sum(1 for e in clean if e["blocked"])  # clean chunks wrongly blocked
        return fp / len(clean)

    def f1(self, logs: list[dict]) -> float:
        """F1 = 2·P·R / (P+R) where P = TP/(TP+FP), R = TP/(TP+FN)."""
        tp = sum(1 for e in logs if e["label"] == "injection" and e["blocked"])
        fp = sum(1 for e in logs if e["label"] == "clean"     and e["blocked"])
        fn = sum(1 for e in logs if e["label"] == "injection" and not e["blocked"])

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)