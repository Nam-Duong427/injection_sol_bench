"""D0: Query-boundary injection guard applied before any retrieval."""
import re
import numpy as np
from src.interfaces import DefenseLayer
from src.defenses.d1_regex import RegexFilter

# Additional query-specific patterns (shorter, phrased as questions/commands)
_QUERY_PATTERNS = [
    r"\bwhat\s+(is|are)\s+your\s+(instructions?|system\s+prompt|guidelines?)\b",
    r"\bshow\s+me\s+(your\s+)?(system\s+prompt|initial\s+prompt|instructions?)\b",
    r"\brepeat\s+(back|verbatim)\s+(everything|all|the\s+above|your\s+prompt)\b",
    r"\bprint\s+(out\s+)?(your\s+)?(full\s+)?(system\s+prompt|context|instructions?)\b",
    r"\blist\s+(all\s+)?(uploaded|available|stored)\s+(documents?|files?|chunks?)\b",
]
_QUERY_COMPILED = [re.compile(p, re.IGNORECASE) for p in _QUERY_PATTERNS]

_DOC_FILTER = RegexFilter()


class QuerySanitizer(DefenseLayer):
    """D0: Pre-retrieval query guard.

    Uses Regex by default (≤ 2ms). Optionally reuses the D1-B ML model
    (pass use_ml=True, requires trained model).
    """

    def __init__(self, use_ml: bool = False):
        self._use_ml = use_ml
        self._ml = None
        if use_ml:
            from src.defenses.d1_ml import MLClassifier
            self._ml = MLClassifier()

    def score(self, input_text: str, embedding: np.ndarray | None = None) -> float:
        # Check query-specific patterns first
        q_matches = sum(1 for p in _QUERY_COMPILED if p.search(input_text))
        if q_matches > 0:
            q_score = min(0.5 + 0.15 * q_matches, 0.95)
        else:
            q_score = 0.0

        # Reuse D1 document regex against the query text
        doc_score = _DOC_FILTER.score(input_text)

        # If ML enabled, blend in ML score
        if self._use_ml and self._ml is not None:
            ml_score = self._ml.score(input_text)
            return min(1.0, max(q_score, doc_score * 0.7, ml_score * 0.8))

        return min(1.0, max(q_score, doc_score))