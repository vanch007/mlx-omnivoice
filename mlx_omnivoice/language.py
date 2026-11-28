"""Language tag resolution for OmniVoice's ``<|lang_start|>..<|lang_end|>`` prompt block.

Upstream OmniVoice puts an ISO 639 code in that block (``"None"`` when unset) and
also accepts English language names.
"""

from __future__ import annotations

import re
import warnings

# Names for the commonly used languages; any other language can be given as its code.
LANGUAGE_NAME_TO_CODE = {
    "arabic": "ar", "bengali": "bn", "bulgarian": "bg", "burmese": "my", "cantonese": "yue",
    "chinese": "zh", "croatian": "hr", "czech": "cs", "danish": "da", "dutch": "nl",
    "english": "en", "estonian": "et", "filipino": "fil", "finnish": "fi", "french": "fr",
    "georgian": "ka", "german": "de", "greek": "el", "gujarati": "gu", "hebrew": "he",
    "hindi": "hi", "hungarian": "hu", "indonesian": "id", "italian": "it", "japanese": "ja",
    "kannada": "kn", "khmer": "km", "korean": "ko", "lao": "lo", "latvian": "lv",
    "lithuanian": "lt", "macedonian": "mk", "malay": "ms", "marathi": "mr", "norwegian": "no",
    "persian": "fa", "polish": "pl", "portuguese": "pt", "romanian": "ro", "russian": "ru",
    "slovak": "sk", "slovenian": "sl", "spanish": "es", "swahili": "sw", "swedish": "sv",
    "tamil": "ta", "telugu": "te", "thai": "th", "turkish": "tr", "ukrainian": "uk",
    "urdu": "ur", "vietnamese": "vi",
}

_UNSET = {"", "none", "auto", "mixed"}
_CODE = re.compile(r"[a-z]{2,3}")


def resolve_language(language: str | None) -> str | None:
    """Return the code to put in the prompt, or None for language-agnostic mode."""
    value = str(language or "").strip().lower()
    if value in _UNSET:
        return None
    if value in LANGUAGE_NAME_TO_CODE:
        return LANGUAGE_NAME_TO_CODE[value]
    if _CODE.fullmatch(value):
        return value
    warnings.warn(
        f"Unrecognised OmniVoice language {language!r}; generating without a language tag.",
        stacklevel=2,
    )
    return None
