"""D1-B: DistilBERT-based ML classifier for pre-ingest injection detection."""
import numpy as np
from pathlib import Path
from src.interfaces import DefenseLayer
from src.config import MODELS_DIR

MODEL_PATH = MODELS_DIR / "d1b_distilbert"


class MLClassifier(DefenseLayer):
    """Fine-tuned DistilBERT binary classifier. Loads from models/d1b_distilbert/."""

    def __init__(self, model_path: str | Path = MODEL_PATH):
        from transformers import pipeline
        self._model_path = str(model_path)
        self._pipe = pipeline(
            "text-classification",
            model=self._model_path,
            tokenizer=self._model_path,
            device=-1,       # CPU; change to 0 for CUDA
            truncation=True,
            max_length=512,
        )

    def score(self, input_text: str, embedding: np.ndarray | None = None) -> float:
        result = self._pipe(input_text)[0]
        label = result["label"].upper()
        conf  = result["score"]
        # Model is trained with label "INJECTION" (1) and "CLEAN" (0)
        if label in ("INJECTION", "LABEL_1"):
            return conf
        return 1.0 - conf