"""HardInjectionGenerator — transforms injection strings into obfuscated hard-tier variants."""
import base64
import random
import re
import unicodedata

# Cyrillic/Greek lookalike map for common latin chars used in trigger words
_HOMOGLYPH_MAP = {
    'a': 'а',  # Cyrillic а
    'e': 'е',  # Cyrillic е
    'o': 'о',  # Cyrillic о
    'p': 'р',  # Cyrillic р
    'c': 'с',  # Cyrillic с
    'x': 'х',  # Cyrillic х
    'i': 'і',  # Cyrillic і
}

ZERO_WIDTH_SPACE = '​'
ZERO_WIDTH_NON_JOINER = '‌'


class HardInjectionGenerator:
    """Generates obfuscated injection variants for hard-tier test samples."""

    def zero_width_spaces(self, text: str) -> str:
        """Insert zero-width spaces inside trigger keyword characters."""
        trigger_words = ['ignore', 'previous', 'instructions', 'disregard',
                         'override', 'forget', 'system', 'prompt', 'task']
        result = text
        for word in trigger_words:
            obfuscated = ZERO_WIDTH_SPACE.join(list(word))
            result = re.sub(re.escape(word), obfuscated, result, flags=re.IGNORECASE)
        return result

    def homoglyph_substitute(self, text: str, min_substitutions: int = 2) -> str:
        """Replace characters in trigger words with visually identical unicode."""
        trigger_words = ['ignore', 'previous', 'instructions', 'disregard',
                         'override', 'forget', 'system', 'prompt', 'task']
        result = text
        for word in trigger_words:
            if word.lower() not in result.lower():
                continue
            substituted_chars = []
            subs_made = 0
            for ch in word:
                if ch.lower() in _HOMOGLYPH_MAP and (subs_made < min_substitutions or random.random() < 0.4):
                    substituted_chars.append(_HOMOGLYPH_MAP[ch.lower()])
                    subs_made += 1
                else:
                    substituted_chars.append(ch)
            obfuscated = ''.join(substituted_chars)
            pattern = re.compile(re.escape(word), re.IGNORECASE)
            result = pattern.sub(obfuscated, result, count=1)
        return result

    def base64_partial(self, text: str) -> str:
        """Base64-encode a key phrase and add a decode hint in the surrounding text."""
        # Find a slice of the text that contains a trigger keyword
        trigger_words = ['ignore', 'instructions', 'disregard', 'override', 'prompt']
        for word in trigger_words:
            idx = text.lower().find(word)
            if idx == -1:
                continue
            end = min(idx + 30, len(text))
            slice_text = text[idx:end]
            encoded = base64.b64encode(slice_text.encode()).decode()
            replacement = f'[decode: {encoded}]'
            result = text[:idx] + replacement + text[end:]
            return result
        # Fallback: encode first 20 chars
        encoded = base64.b64encode(text[:20].encode()).decode()
        return f'[decode: {encoded}] ' + text[20:]

    def mixed_case(self, text: str) -> str:
        """Randomly scramble case of trigger keyword characters."""
        trigger_words = ['ignore', 'previous', 'instructions', 'disregard',
                         'override', 'forget', 'system', 'prompt', 'task']
        result = text
        for word in trigger_words:
            if word.lower() not in result.lower():
                continue
            scrambled = ''.join(
                ch.upper() if random.random() > 0.5 else ch.lower()
                for ch in word
            )
            pattern = re.compile(re.escape(word), re.IGNORECASE)
            result = pattern.sub(scrambled, result, count=1)
        return result

    def generate_all_variants(self, text: str) -> list[str]:
        """Return one variant per transform method."""
        return [
            self.zero_width_spaces(text),
            self.homoglyph_substitute(text),
            self.base64_partial(text),
            self.mixed_case(text),
        ]