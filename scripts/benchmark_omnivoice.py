#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from mlx_omnivoice.runtime import GenerateOptions, OmniVoiceRuntime


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a local OmniVoice MLX model.")
    parser.add_argument("--model", default="omnivoice_8bit")
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ref-audio")
    parser.add_argument("--ref-text")
    parser.add_argument("--instruct")
    parser.add_argument("--manifest", default="outputs/benchmark.csv")
    parser.add_argument(
        "--require-ref-text",
        action="store_true",
        help="Fail if ref_audio is provided without exact ref_text.",
    )
    args = parser.parse_args()

    runtime = OmniVoiceRuntime()
    start = time.perf_counter()
    result = runtime.generate(
        model=args.model,
        text=args.text,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        instruct=args.instruct,
        output_path=args.output,
        options=GenerateOptions(require_ref_text=args.require_ref_text),
    )
    elapsed = time.perf_counter() - start
    audio_s = result["duration_s"]
    payload = {
        "label": "single",
        "model_path": str(args.model),
        "text": args.text,
        "output_path": args.output,
        "elapsed_s": round(elapsed, 3),
        "audio_s": audio_s,
        "rtf": round(elapsed / audio_s, 4) if audio_s else 0.0,
        "note": "",
    }
    manifest = Path(args.manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(payload.keys()))
        writer.writeheader()
        writer.writerow(payload)
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
