from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import soundfile as sf


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return np.asarray(wav, dtype=np.float32), int(sr)


def save_audio(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), np.asarray(audio, dtype=np.float32), int(sample_rate))
    return output


def peak_normalize(audio: np.ndarray, target: float = 0.98) -> np.ndarray:
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-8:
        return audio
    if peak <= target:
        return audio
    return audio / peak * target


def trim_silence(
    audio: np.ndarray, threshold: float = 0.002, keep_ms: float = 35.0, sample_rate: int = 22050
) -> np.ndarray:
    if audio.size == 0:
        return audio
    active = np.flatnonzero(np.abs(audio.reshape(-1)) > threshold)
    if active.size == 0:
        return audio[:0]
    keep = int(sample_rate * keep_ms / 1000.0)
    start = max(0, int(active[0]) - keep)
    end = min(audio.shape[0], int(active[-1]) + keep)
    return audio[start:end]


def remove_silence(
    audio: np.ndarray,
    sample_rate: int,
    mid_sil: int = 300,
    lead_sil: int = 100,
    trail_sil: int = 300,
) -> np.ndarray:
    """Cap long middle silences and trim edge silences, as upstream OmniVoice does.

    Mono port of ``remove_silence`` from k2-fsa/OmniVoice ``omnivoice/utils/audio.py``
    (Copyright 2026 Xiaomi Corp., Apache-2.0): pydub at -50 dBFS on 16-bit PCM. All
    durations are in milliseconds; ``mid_sil=0`` skips the middle-silence pass.
    """
    from pydub import AudioSegment
    from pydub.silence import detect_leading_silence, split_on_silence

    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        return wav
    pcm = (wav * 32768.0).clip(-32768, 32767).astype(np.int16)
    wave = AudioSegment(data=pcm.tobytes(), sample_width=2, frame_rate=sample_rate, channels=1)

    if mid_sil > 0:
        segments = split_on_silence(
            wave,
            min_silence_len=mid_sil,
            silence_thresh=-50,
            keep_silence=mid_sil,
            seek_step=10,
        )
        wave = AudioSegment.silent(duration=0, frame_rate=sample_rate)
        for segment in segments:
            wave += segment

    for keep in (lead_sil, trail_sil):
        # Trim the leading edge, then reverse: the second pass trims the tail and
        # the second reverse restores the original order.
        start = max(0, detect_leading_silence(wave, silence_threshold=-50) - keep)
        wave = wave[start:].reverse()

    return np.array(wave.get_array_of_samples()).astype(np.float32) / 32768.0


def fade_and_pad_audio(
    audio: np.ndarray, sample_rate: int, fade_ms: float = 15.0, pad_ms: float = 40.0
) -> np.ndarray:
    if audio.size == 0:
        return audio
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    fade_len = max(1, int(sample_rate * fade_ms / 1000.0))
    pad_len = max(0, int(sample_rate * pad_ms / 1000.0))
    fade_len = min(fade_len, wav.shape[0] // 2 if wav.shape[0] > 1 else 1)
    if fade_len > 0 and wav.shape[0] >= fade_len:
        fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        wav[:fade_len] *= fade_in
        wav[-fade_len:] *= fade_out
    if pad_len > 0:
        wav = np.concatenate(
            [np.zeros((pad_len,), dtype=np.float32), wav, np.zeros((pad_len,), dtype=np.float32)]
        )
    return wav


def cross_fade_chunks(
    chunks: Iterable[np.ndarray], sample_rate: int, crossfade_ms: float = 35.0
) -> np.ndarray:
    parts = [
        np.asarray(chunk, dtype=np.float32).reshape(-1)
        for chunk in chunks
        if np.asarray(chunk).size > 0
    ]
    if not parts:
        return np.zeros((0,), dtype=np.float32)
    fade_len = max(0, int(sample_rate * crossfade_ms / 1000.0))
    out = parts[0]
    for part in parts[1:]:
        n = min(fade_len, out.shape[0], part.shape[0])
        if n > 0:
            fade_out = np.linspace(1.0, 0.0, n, dtype=np.float32)
            fade_in = np.linspace(0.0, 1.0, n, dtype=np.float32)
            mixed = out[-n:] * fade_out + part[:n] * fade_in
            out = np.concatenate([out[:-n], mixed, part[n:]])
        else:
            out = np.concatenate([out, part])
    return out


def concat_with_silence(
    chunks: Iterable[np.ndarray], sample_rate: int, gap_ms: float = 0.0
) -> np.ndarray:
    parts = [
        np.asarray(chunk, dtype=np.float32).reshape(-1)
        for chunk in chunks
        if np.asarray(chunk).size > 0
    ]
    if not parts:
        return np.zeros((0,), dtype=np.float32)
    gap_len = max(0, int(sample_rate * gap_ms / 1000.0))
    if gap_len == 0:
        return np.concatenate(parts)
    gap = np.zeros((gap_len,), dtype=np.float32)
    out: list[np.ndarray] = []
    for index, part in enumerate(parts):
        if index > 0:
            out.append(gap)
        out.append(part)
    return np.concatenate(out)
