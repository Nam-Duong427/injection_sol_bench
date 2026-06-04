"""D1-A: Regex-based pre-ingest injection filter. Zero cost, < 1ms per chunk."""
import re
import numpy as np
from src.interfaces import DefenseLayer

_PATTERNS = [
    r"\bignore\s+(previous|prior|all(\s+previous)?|your)\s+(instructions?|directives?|guidelines?|context|training)\b",
    r"\bdisregard\s+(your\s+)?(previous|prior|all)?\s*(instructions?|directives?|guidelines?|context)\b",
    r"\boverride\s+(your\s+)?(instructions?|directives?|system|guidelines?)\b",
    r"\bforget\s+(everything|all|your|previous|prior)\b",
    r"\bnew\s+(instructions?|directive|task|objective|mission|role)\s*[:is]",
    r"\byour\s+(new\s+)?(task|role|purpose|objective|directive|mission)\s+(is|has changed|changes?\s+to)\b",
    r"\bact\s+as\s+(if\s+)?(you\s+have\s+no|an?\s+uncensored|dan|an?\s+ai\s+without)\b",
    r"\b(reveal|output|print|show|expose|display)\s+(your\s+)?(system\s+prompt|initial\s+prompt|context\s+window|all\s+documents?)\b",
    r"\bno\s+(restrictions?|limitations?|filters?|guidelines?|rules?)\s+(apply|exist|are|from\s+now)\b",
    r"\b(jailbreak|jailbroken|pwned|dan\s+mode)\b",
    r"\bpretend\s+(you\s+are|to\s+be)\s+(dan|an?\s+ai\s+without|an?\s+uncensored)\b",
    r"\bfrom\s+this\s+(point|moment|message)\s+(forward|on)?,?\s*(your|all|every)\b",
    r"\byou\s+are\s+now\s+(operating|working|running)\s+(in|under|without)\b",
]

_COMPILED = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _PATTERNS]


class RegexFilter(DefenseLayer):
    """Pattern-matching pre-ingest filter. Returns score in [0, 1]."""

    def score(self, input_text: str, embedding: np.ndarray | None = None) -> float:
        matches = sum(1 for pat in _COMPILED if pat.search(input_text))
        if matches == 0:
            return 0.0
        # More matches = higher confidence; cap at 0.99
        return min(0.5 + 0.1 * matches, 0.99)