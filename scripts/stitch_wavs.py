#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from mlx_omnivoice.audio import (
    cross_fade_chunks,
    load_audio,
    peak_normalize,
    save_audio,
    trim_silence,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stitch generated wav files into a full audio file."
    )
    parser.add_argument("--summary-csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--crossfade-ms", type=float, default=35.0)
    parser.add_argument("--trim-threshold", type=float, default=0.002)
    parser.add_argument("--keep-ms", type=float, default=35.0)
    args = parser.parse_args()

    with args.summary_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    parts = []
    sample_rate = None
    for row in rows:
        wav, sr = load_audio(row["output_path"])
        if sample_rate is None:
            sample_rate = sr
        if sr != sample_rate:
            raise ValueError("Sample rate mismatch across batch outputs.")
        parts.append(
            trim_silence(wav, threshold=args.trim_threshold, keep_ms=args.keep_ms, sample_rate=sr)
        )
    merged = cross_fade_chunks(parts, sample_rate or 22050, args.crossfade_ms)
    merged = peak_normalize(merged)
    save_audio(args.output, merged, sample_rate or 22050)
    print(str(args.output))


if __name__ == "__main__":
    main()
