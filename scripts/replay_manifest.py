#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from mlx_omnivoice.runtime import GenerateOptions, OmniVoiceRuntime


def _load_manifest(path: Path) -> list[dict[str, object]]:
    if path.suffix.lower() == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay a manifest against a local OmniVoice model."
    )
    parser.add_argument("--model", default="omnivoice_8bit")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--combine", action="store_true")
    parser.add_argument(
        "--combine-silence-ms",
        "--combine-crossfade-ms",
        dest="combine_silence_ms",
        type=float,
        default=80.0,
    )
    parser.add_argument("--num-step", type=int, default=32)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--class-temperature", type=float, default=0.0)
    parser.add_argument("--position-temperature", type=float, default=0.0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--max-text-tokens-per-segment", type=int, default=160)
    parser.add_argument("--segment-overlap-ms", type=float, default=35.0)
    parser.add_argument(
        "--require-ref-text",
        action="store_true",
        help="Fail if any row has ref_audio but no exact ref_text.",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    rows = _load_manifest(args.manifest)
    runtime = OmniVoiceRuntime()
    result = runtime.batch(
        rows,
        model=args.model,
        output_dir=args.output_dir,
        options=GenerateOptions(
            num_step=args.num_step,
            guidance_scale=args.guidance_scale,
            class_temperature=args.class_temperature,
            position_temperature=args.position_temperature,
            speed=args.speed,
            max_text_tokens_per_segment=args.max_text_tokens_per_segment,
            segment_overlap_ms=args.segment_overlap_ms,
            require_ref_text=args.require_ref_text,
            verbose=args.verbose,
        ),
        combine=args.combine,
        combine_silence_ms=args.combine_silence_ms,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
