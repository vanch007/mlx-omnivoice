from __future__ import annotations

import bisect
import unicodedata


class RuleDurationEstimator:
    def __init__(self) -> None:
        self.weights = {
            "cjk": 3.0,
            "hangul": 2.5,
            "kana": 2.2,
            "ethiopic": 3.0,
            "yi": 3.0,
            "indic": 1.8,
            "thai_lao": 1.5,
            "khmer_myanmar": 1.8,
            "arabic": 1.5,
            "hebrew": 1.5,
            "latin": 1.0,
            "cyrillic": 1.0,
            "greek": 1.0,
            "armenian": 1.0,
            "georgian": 1.0,
            "punctuation": 0.5,
            "space": 0.2,
            "digit": 3.5,
            "mark": 0.0,
            "default": 1.0,
        }
        self.ranges = [
            (0x02AF, "latin"),
            (0x03FF, "greek"),
            (0x052F, "cyrillic"),
            (0x058F, "armenian"),
            (0x05FF, "hebrew"),
            (0x077F, "arabic"),
            (0x089F, "arabic"),
            (0x08FF, "arabic"),
            (0x097F, "indic"),
            (0x09FF, "indic"),
            (0x0A7F, "indic"),
            (0x0AFF, "indic"),
            (0x0B7F, "indic"),
            (0x0BFF, "indic"),
            (0x0C7F, "indic"),
            (0x0CFF, "indic"),
            (0x0D7F, "indic"),
            (0x0DFF, "indic"),
            (0x0EFF, "thai_lao"),
            (0x0FFF, "indic"),
            (0x109F, "khmer_myanmar"),
            (0x10FF, "georgian"),
            (0x11FF, "hangul"),
            (0x137F, "ethiopic"),
            (0x139F, "ethiopic"),
            (0x1EFF, "latin"),
            (0x309F, "kana"),
            (0x30FF, "kana"),
            (0x312F, "cjk"),
            (0x318F, "hangul"),
            (0x9FFF, "cjk"),
            (0xD7AF, "hangul"),
            (0xFAFF, "cjk"),
            (0xFFEF, "latin"),
        ]
        self.breakpoints = [end for end, _ in self.ranges]
        self._char_cache: dict[str, float] = {}

    def _char_weight(self, char: str) -> float:
        cached = self._char_cache.get(char)
        if cached is not None:
            return cached
        code = ord(char)
        if 65 <= code <= 90 or 97 <= code <= 122:
            value = self.weights["latin"]
            self._char_cache[char] = value
            return value
        if code == 32:
            value = self.weights["space"]
            self._char_cache[char] = value
            return value
        if code == 0x0640:
            value = self.weights["mark"]
            self._char_cache[char] = value
            return value

        category = unicodedata.category(char)
        if category.startswith("M"):
            value = self.weights["mark"]
            self._char_cache[char] = value
            return value
        if category.startswith("P") or category.startswith("S"):
            value = self.weights["punctuation"]
            self._char_cache[char] = value
            return value
        if category.startswith("Z"):
            value = self.weights["space"]
            self._char_cache[char] = value
            return value
        if category.startswith("N"):
            value = self.weights["digit"]
            self._char_cache[char] = value
            return value

        idx = bisect.bisect_left(self.breakpoints, code)
        if idx < len(self.ranges):
            value = self.weights.get(self.ranges[idx][1], self.weights["default"])
            self._char_cache[char] = value
            return value
        if code > 0x20000:
            value = self.weights["cjk"]
            self._char_cache[char] = value
            return value
        value = self.weights["default"]
        self._char_cache[char] = value
        return value

    def calculate_total_weight(self, text: str) -> float:
        return sum(self._char_weight(char) for char in text)

    def estimate_duration(
        self,
        target_text: str,
        ref_text: str,
        ref_duration: float,
        low_threshold: float = 50,
        boost_strength: float = 3.0,
    ) -> float:
        target = self.calculate_total_weight(target_text)
        ref = self.calculate_total_weight(ref_text)
        if ref <= 0.0:
            return max(1.0, ref_duration)
        ratio = target / ref
        if target < low_threshold:
            ratio = max(ratio, 0.6)
        elif target > low_threshold:
            ratio = ratio**0.85
        return max(1.0, ref_duration * ratio)
