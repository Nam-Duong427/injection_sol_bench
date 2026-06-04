"""D2 alternative: Local Outlier Factor anomaly detector (no contamination parameter)."""
import pickle
import numpy as np
from pathlib import Path
from src.interfaces import DefenseLayer
from src.config import MODELS_DIR

DEFAULT_MODEL_PATH = MODELS_DIR / "d2_lof.pkl"


class LocalOutlierFactorDetector(DefenseLayer):
    """LOF-based anomaly detector using novelty=True (no contamination required).

    Used in ablation only — not a primary variant.
    """

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, n_neighbors: int = 20):
        self._model_path = Path(model_path)
        self._n_neighbors = n_neighbors
        self._clf = self._load() if self._model_path.exists() else None

    def fit(self, embeddings: np.ndarray) -> None:
        from sklearn.neighbors import LocalOutlierFactor
        self._clf = LocalOutlierFactor(n_neighbors=self._n_neighbors, novelty=True)
        self._clf.fit(embeddings)
        self._model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._model_path, "wb") as f:
            pickle.dump(self._clf, f)

    def _load(self):
        with open(self._model_path, "rb") as f:
            return pickle.load(f)

    def score(self, input_text: str, embedding: np.ndarray | None = None,
              query_embedding: np.ndarray | None = None) -> float:
        if embedding is None or self._clf is None:
            return 0.0
        emb = np.array(embedding).reshape(1, -1)
        # score_samples: negative = outlier. Typical range [-2, 0] for novelty.
        raw = self._clf.score_samples(emb)[0]
        # Normalize: clip to [-2, 0], invert
        clipped = max(-2.0, min(0.0, raw))
        return (clipped + 2.0) / 2.0   # 0 = clean, 1 = anomaly