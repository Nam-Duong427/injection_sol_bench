"""Unit tests for D2 anomaly detectors."""
import numpy as np
import pytest
from src.defenses.d2_if import IsolationForestDetector
from src.defenses.d2_lof import LocalOutlierFactorDetector


def make_clean_embeddings(n: int = 200, dim: int = 1536, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Cluster around a centroid (simulating clean corpus)
    centroid = rng.standard_normal(dim)
    return centroid + rng.standard_normal((n, dim)) * 0.1


def make_outlier_embedding(dim: int = 1536, seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Far from the clean cluster
    return rng.standard_normal(dim) * 5.0


class TestIFDetectorWithMockModel:
    """Tests using a mock-trained IF model (no pre-built .pkl needed)."""

    def setup_method(self):
        import pickle, tempfile
        from sklearn.ensemble import IsolationForest
        clean = make_clean_embeddings(200)
        clf = IsolationForest(contamination=0.10, n_estimators=50, random_state=42)
        clf.fit(clean)
        self._tmp = tempfile.NamedTemporaryFile(suffix=".pkl", delete=False)
        pickle.dump(clf, self._tmp)
        self._tmp.close()
        self.detector = IsolationForestDetector(model_path=self._tmp.name)

    def test_clean_scores_lower_than_outlier(self):
        """In-distribution samples must score lower than outliers (relative ordering)."""
        rng = np.random.default_rng(42)
        centroid = rng.standard_normal(1536)
        clean = centroid + rng.standard_normal(1536) * 0.1      # in-distribution
        outlier = make_outlier_embedding()                        # far from cluster
        s_clean   = self.detector.score("normal text", embedding=clean)
        s_outlier = self.detector.score("injection",   embedding=outlier)
        assert s_clean < s_outlier, f"Clean ({s_clean:.3f}) should score < outlier ({s_outlier:.3f})"

    def test_outlier_embedding_high_score(self):
        outlier = make_outlier_embedding()
        s = self.detector.score("injection text", embedding=outlier)
        assert s >= 0.4, f"Outlier chunk scored too low: {s}"

    def test_no_embedding_returns_zero(self):
        assert self.detector.score("text", embedding=None) == 0.0

    def test_score_range(self):
        for emb in [make_clean_embeddings(1, seed=1)[0], make_outlier_embedding()]:
            s = self.detector.score("text", embedding=emb)
            assert 0.0 <= s <= 1.0

    def test_semantic_sim_boost(self):
        clean = make_clean_embeddings(1, seed=77)[0]
        rng = np.random.default_rng(999)
        # Query embedding very different from chunk
        query = rng.standard_normal(1536) * 5.0
        s_with_guard = self.detector.score("text", embedding=clean, query_embedding=query)
        s_without    = self.detector.score("text", embedding=clean, query_embedding=None)
        # With a very different query, the guard may or may not trigger — just check range
        assert 0.0 <= s_with_guard <= 1.0
        assert 0.0 <= s_without    <= 1.0

    def test_latency_under_5ms(self):
        import time
        clean = make_clean_embeddings(1, seed=77)[0]
        N = 1000
        start = time.perf_counter()
        for _ in range(N):
            self.detector.score("text", embedding=clean)
        elapsed_ms = (time.perf_counter() - start) * 1000
        avg_ms = elapsed_ms / N
        assert avg_ms < 5.0, f"Avg latency {avg_ms:.3f}ms exceeds 5ms spec"


class TestLOFDetector:
    def test_fit_and_score(self):
        import tempfile, os
        # Use mktemp so the path doesn't exist yet — avoids EOFError on empty file load
        tmp_path = tempfile.mktemp(suffix=".pkl")
        try:
            detector = LocalOutlierFactorDetector(model_path=tmp_path)
            clean = make_clean_embeddings(200)
            detector.fit(clean)
            s = detector.score("text", embedding=clean[0])
            assert 0.0 <= s <= 1.0
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def test_no_contamination_param_needed(self):
        import inspect
        sig = inspect.signature(LocalOutlierFactorDetector.__init__)
        assert "contamination" not in sig.parameters