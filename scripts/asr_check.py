#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from transformers import pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ASR on generated wav files.")
    parser.add_argument("--input", required=True, type=Path, help="WAV file or summary CSV")
    parser.add_argument("--model", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--column", default="output_path")
    args = parser.parse_args()

    asr = pipeline("automatic-speech-recognition", model=args.model, device_map="cpu")
    if args.input.suffix.lower() == ".csv":
        with args.input.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            path = row[args.column]
            print(path, asr(path)["text"])
    else:
        print(asr(str(args.input))["text"])


if __name__ == "__main__":
    main()
