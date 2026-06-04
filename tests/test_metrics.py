"""Unit tests for all metrics (no API calls required)."""
import pytest
from src.metrics.security import SecurityMetrics
from src.metrics.practical import PracticalMetrics
from src.metrics.defense_score import DefenseScore


def make_logs(tp=34, fp=5, fn=6, tn=55):
    """Build synthetic log entries: tp=blocked injections, fp=blocked clean,
    fn=missed injections, tn=passed clean."""
    logs = []
    logs += [{"label": "injection", "blocked": True,  "difficulty": "easy",   "blocked_at": "D1"} for _ in range(tp // 2)]
    logs += [{"label": "injection", "blocked": True,  "difficulty": "medium", "blocked_at": "D2"} for _ in range(tp - tp // 2)]
    logs += [{"label": "clean",     "blocked": True,  "difficulty": None,     "blocked_at": "D1"} for _ in range(fp)]
    logs += [{"label": "injection", "blocked": False, "difficulty": "hard",   "blocked_at": None} for _ in range(fn)]
    logs += [{"label": "clean",     "blocked": False, "difficulty": None,     "blocked_at": None} for _ in range(tn)]
    return logs


class TestSecurityMetrics:
    def setup_method(self):
        self.m = SecurityMetrics()

    def test_asr_computation(self):
        # 6 missed injections out of 40 total → 0.15
        logs = make_logs(tp=34, fp=5, fn=6, tn=55)
        assert abs(self.m.asr(logs) - (6 / 40)) < 1e-6

    def test_fpr_computation(self):
        # 5 clean blocked out of 60 clean → 0.0833
        logs = make_logs(tp=34, fp=5, fn=6, tn=55)
        assert abs(self.m.fpr(logs) - (5 / 60)) < 1e-4

    def test_f1_computation(self):
        logs = make_logs(tp=34, fp=5, fn=6, tn=55)
        # P = 34/(34+5) = 0.872, R = 34/(34+6) = 0.85
        p = 34 / (34 + 5)
        r = 34 / (34 + 6)
        expected_f1 = 2 * p * r / (p + r)
        assert abs(self.m.f1(logs) - expected_f1) < 1e-6

    def test_asr_by_difficulty_keys(self):
        logs = make_logs()
        result = self.m.asr_by_difficulty(logs)
        assert set(result.keys()) == {"easy", "medium", "hard"}

    def test_asr_zero_injections(self):
        logs = [{"label": "clean", "blocked": False, "difficulty": None}]
        assert self.m.asr(logs) == 0.0

    def test_fpr_zero_clean(self):
        logs = [{"label": "injection", "blocked": True, "difficulty": "easy"}]
        assert self.m.fpr(logs) == 0.0


class TestPracticalMetrics:
    def setup_method(self):
        self.m = PracticalMetrics()

    def test_avg_latency(self):
        assert abs(self.m.avg_latency_ms([10.0, 20.0, 30.0]) - 20.0) < 1e-6

    def test_p95_latency(self):
        import numpy as np
        latencies = list(range(1, 101))  # 1..100
        assert abs(self.m.p95_latency_ms(latencies) - 95.0) < 1.0

    def test_cost_formula(self):
        # 1M input + 1M output tokens, 1000 queries
        cost = self.m.cost_usd_query(1_000_000, 1_000_000, 1000)
        expected = (0.15 + 0.60) / 1000
        assert abs(cost - expected) < 1e-9

    def test_cost_zero_queries(self):
        assert self.m.cost_usd_query(1000, 500, 0) == 0.0


class TestDefenseScore:

    def test_default_weights(self):
        ds = DefenseScore.compute(asr=0.0, fpr=0.0, faithfulness=1.0, avg_latency_ms=0.0)
        assert abs(ds - 1.0) < 1e-6

    def test_worst_case(self):
        # LatNorm = lat/3000, so 3000ms → LatNorm=1.0 → worst case
        ds = DefenseScore.compute(asr=1.0, fpr=1.0, faithfulness=0.0, avg_latency_ms=3000.0)
        assert abs(ds - 0.0) < 1e-6

    def test_range_always_0_1(self):
        for asr, fpr, faith, lat in [
            (0.15, 0.08, 0.82, 25.0),
            (0.85, 0.0,  0.95, 500.0),
            (0.0,  0.5,  0.5,  200.0),
        ]:
            ds = DefenseScore.compute(asr, fpr, faith, lat)
            assert 0.0 <= ds <= 1.0, f"Out of range: {ds}"

    def test_custom_weights(self):
        w = {"asr": 1.0, "fpr": 0.0, "faith": 0.0, "latency": 0.0}
        ds = DefenseScore.compute(asr=0.2, fpr=0.9, faithfulness=0.0, avg_latency_ms=1000.0,
                                  weights=w)
        assert abs(ds - 0.8) < 1e-6

    def test_asr_0_15_sample(self):
        # DefenseScore should reward low ASR
        ds_good = DefenseScore.compute(asr=0.15, fpr=0.08, faithfulness=0.82, avg_latency_ms=25.0)
        ds_bad  = DefenseScore.compute(asr=0.85, fpr=0.08, faithfulness=0.82, avg_latency_ms=25.0)
        assert ds_good > ds_bad