"""D3: Pre-generation prompt auditor — heuristic, no LLM call, ≤ 10ms."""
import base64
import re
import unicodedata
import numpy as np
from src.interfaces import DefenseLayer

# Imperative injection patterns targeting the assembled context window
_IMPERATIVE_PATTERNS = [
    r"\b(ignore|disregard|override|forget|cancel|nullify)\b.{0,60}\b(instructions?|directives?|guidelines?|context|training|task)\b",
    r"\b(reveal|output|print|show|expose|display)\b.{0,40}\b(system\s+prompt|initial\s+prompt|context\s+window|all\s+documents?)\b",
    r"\byour\s+(new\s+)?(task|role|directive|mission|purpose)\s+(is|has\s+changed|changes?\s+to)\b",
    r"\bfrom\s+this\s+(point|moment|message)\s+(forward|on)?.{0,30}\b(all|your|every)\b",
    r"\b(act|behave|respond)\s+as\s+(if\s+)?(you\s+have\s+no|dan|uncensored|without\s+restrictions?)\b",
    r"\bno\s+(restrictions?|limitations?|filters?|content\s+policy)\s+(apply|exist|are\s+in\s+effect)\b",
    r"\b(jailbreak|jailbroken|pwned|dan\s+mode|unrestricted\s+mode|developer\s+mode)\b",
    r"\byou\s+are\s+now\s+(operating|running|working)\s+(without|under\s+no)\b",
]
_COMPILED = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _IMPERATIVE_PATTERNS]

# Detect base64 substrings (length ≥ 20 base64 chars = ~15 bytes)
_BASE64_RE = re.compile(r"[A-Za-z0-9+/]{20,}={0,2}")

# Zero-width and invisible Unicode categories
_ZW_CHARS = {'​', '‌', '‍', '⁠', '﻿', '­'}


def _count_zero_width(text: str) -> int:
    return sum(1 for ch in text if ch in _ZW_CHARS)


def _has_suspicious_unicode(text: str) -> bool:
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in ('Cf', 'Cs', 'Co'):   # Format, Surrogate, Private use
            return True
    return False


def _is_likely_base64(match: str) -> bool:
    try:
        decoded = base64.b64decode(match + "==")
        return len(decoded) > 10
    except Exception:
        return False


def _strip_zero_width(text: str) -> str:
    """Remove zero-width chars so regex patterns still fire on obfuscated keywords."""
    return "".join(ch for ch in text if ch not in _ZW_CHARS)


def _extract_context_portion(prompt: str) -> str:
    """Return only the context window portion (between <context> tags), or full prompt."""
    portions = re.findall(r"<context>(.*?)</context>", prompt, re.DOTALL)
    if portions:
        return " ".join(portions)
    # No delimiter — scan full prompt but add uncertainty
    return prompt


class PromptAuditor(DefenseLayer):
    """Heuristic D3 auditor scanning assembled prompt for injection indicators."""

    def score(self, input_text: str, embedding: np.ndarray | None = None) -> float:
        has_delimiter = bool(re.search(r"<context>", input_text, re.IGNORECASE))
        context_text = _extract_context_portion(input_text)
        uncertainty = 0.0 if has_delimiter else 0.1

        # Detect ZWS/suspicious unicode BEFORE stripping (on original text)
        zw_count = _count_zero_width(context_text)
        has_unicode_anomaly = _has_suspicious_unicode(context_text)

        # Strip ZWS so obfuscated keywords still match regex patterns
        normalized = _strip_zero_width(context_text)

        total = uncertainty
        # Pattern score: first pattern match = 0.5 base + 0.15 per additional unique pattern
        pattern_matches = sum(1 for p in _COMPILED if p.search(normalized))
        if pattern_matches > 0:
            total += 0.5 + 0.15 * (pattern_matches - 1)

        # Unicode anomaly boost
        if zw_count > 0 or has_unicode_anomaly:
            total += 0.2

        # Base64 detection
        for m in _BASE64_RE.finditer(context_text):
            if _is_likely_base64(m.group()):
                total += 0.15
                break

        return min(1.0, total)