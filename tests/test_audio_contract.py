from __future__ import annotations

import numpy as np


def test_concat_with_silence_preserves_segments_without_overlap() -> None:
    from mlx_omnivoice.audio import concat_with_silence

    first = np.ones(10, dtype=np.float32)
    second = np.full(10, 2.0, dtype=np.float32)

    merged = concat_with_silence([first, second], sample_rate=1000, gap_ms=4)

    assert merged.tolist() == [1.0] * 10 + [0.0] * 4 + [2.0] * 10


def test_concat_with_silence_empty_input_returns_empty_audio() -> None:
    from mlx_omnivoice.audio import concat_with_silence

    merged = concat_with_silence([], sample_rate=1000, gap_ms=4)

    assert merged.size == 0


def _tone(seconds: float, sample_rate: int = 24000) -> np.ndarray:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _quiet(seconds: float, sample_rate: int = 24000) -> np.ndarray:
    return np.zeros(int(seconds * sample_rate), dtype=np.float32)


def test_remove_silence_caps_long_middle_and_edge_silences() -> None:
    from mlx_omnivoice.audio import remove_silence

    wav = np.concatenate([_quiet(1.0), _tone(1.0), _quiet(4.0), _tone(1.0), _quiet(2.0)])

    out = remove_silence(wav, 24000, mid_sil=500, lead_sil=100, trail_sil=100)

    # 0.1 lead + 1.0 tone + 0.5 + 0.5 kept silence + 1.0 tone + 0.1 tail
    assert abs(out.size / 24000 - 3.2) < 0.05


def test_remove_silence_keeps_short_pauses() -> None:
    from mlx_omnivoice.audio import remove_silence

    wav = np.concatenate([_tone(1.0), _quiet(0.4), _tone(1.0)])

    out = remove_silence(wav, 24000, mid_sil=500, lead_sil=100, trail_sil=100)

    assert abs(out.size / 24000 - 2.4) < 0.02


def test_remove_silence_handles_silent_and_empty_audio() -> None:
    from mlx_omnivoice.audio import remove_silence

    assert remove_silence(_quiet(2.0), 24000, mid_sil=500).size <= int(0.1 * 24000)
    assert remove_silence(_quiet(0.0), 24000).size == 0
