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
