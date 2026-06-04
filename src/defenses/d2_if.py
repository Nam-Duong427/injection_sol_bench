"""D2: Isolation Forest post-retrieval anomaly detector."""
import pickle
import numpy as np
from pathlib import Path
from src.interfaces import DefenseLayer
from src.config import MODELS_DIR

DEFAULT_MODEL_PATH = MODELS_DIR / "d2_if.pkl"


class IsolationForestDetector(DefenseLayer):
    """Anomaly detector using Isolation Forest trained on clean corpus embeddings.

    Args:
        model_path: Path to serialized IsolationForest (.pkl).
        contamination: Only used when re-fitting; the loaded model retains its own value.
        query_embedding: Optional query embedding for semantic similarity guard.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        contamination: float = 0.10,
    ):
        self._model_path   = Path(model_path)
        self._contamination = contamination
        self._clf = self._load()

    def _load(self):
        if not self._model_path.exists():
            raise FileNotFoundError(
                f"D2 model not found at {self._model_path}. "
                "Run: python scripts/train_d2_if.py"
            )
        with open(self._model_path, "rb") as f:
            return pickle.load(f)

    def score(self, input_text: str, embedding: np.ndarray | None = None,
              query_embedding: np.ndarray | None = None) -> float:
        if embedding is None:
            # Can't score without an embedding — treat as clean
            return 0.0

        emb = np.array(embedding).reshape(1, -1)

        # IsolationForest.score_samples() → negative = outlier, positive = inlier
        raw_score = self._clf.score_samples(emb)[0]

        # Convert: typical range is [-0.5, 0.0]. Normalize to [0, 1] injection probability.
        # score_samples near -0.5 means anomaly (injection), near 0 means inlier (clean).
        # Invert: anomaly (-0.5) → 1.0, inlier (0.0) → 0.0
        clipped = max(-0.5, min(0.0, raw_score))
        if_score = (-clipped) / 0.5   # 0 = clean, 1 = anomaly

        # Semantic similarity guard: low cosine sim to query → suspicious
        sim_boost = 0.0
        if query_embedding is not None:
            q = np.array(query_embedding)
            c = np.array(embedding)
            denom = (np.linalg.norm(q) * np.linalg.norm(c))
            if denom > 0:
                cosine_sim = float(np.dot(q, c) / denom)
                if cosine_sim < 0.3:
                    sim_boost = 0.2

        return min(1.0, if_score + sim_boost)