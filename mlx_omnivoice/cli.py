from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .build import build_repaired_model
from .model_registry import MODEL_REGISTRY, resolve_model_path
from .runtime import GenerateOptions, OmniVoiceRuntime


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlx-omnivoice")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="Build a dedicated MLX OmniVoice package")
    build.add_argument("--source", required=True)
    build.add_argument("--output-root", default="models")
    build.add_argument("--output-name", default="OmniVoice")
    build.add_argument("--variant", choices=["8bit", "bf16"], default="8bit")
    build.add_argument("--force", action="store_true")

    gen = sub.add_parser("generate", help="Generate one audio file")
    gen.add_argument("--model", default="omnivoice_8bit")
    gen.add_argument("--text", required=True)
    gen.add_argument("--ref-audio")
    gen.add_argument("--ref-text")
    gen.add_argument("--instruct")
    gen.add_argument(
        "--language",
        help="Language code or English name (e.g. vi, en, japanese). Omit for language-agnostic mode.",
    )
    gen.add_argument("--output", required=True)
    gen.add_argument("--num-step", type=int, default=32)
    gen.add_argument("--guidance-scale", type=float, default=2.0)
    gen.add_argument("--class-temperature", type=float, default=0.0)
    gen.add_argument("--position-temperature", type=float, default=0.0)
    gen.add_argument("--speed", type=float, default=1.0)
    gen.add_argument("--duration", type=float)
    gen.add_argument(
        "--max-text-tokens-per-segment",
        type=int,
        default=0,
        help="Opt-in: split text longer than this many characters into independent segments (0 = off).",
    )
    gen.add_argument("--segment-overlap-ms", type=float, default=35.0)
    gen.add_argument(
        "--ref-context-trim-ms",
        type=float,
        default=0.0,
        help="Trim this many milliseconds from both ends of ref_audio before prompt encoding; useful for library clips with context padding.",
    )
    gen.add_argument(
        "--no-prepend-ref-text",
        action="store_true",
        help="Diagnostic only: do not prepend ref_text to target text. Normal voice cloning needs exact ref_text for prompt/audio alignment.",
    )
    gen.add_argument(
        "--require-ref-text",
        action="store_true",
        help="Fail if ref_audio is provided without exact ref_text.",
    )
    gen.add_argument("--verbose", action="store_true")

    speaker = sub.add_parser("speaker", help="Cache a reference prompt as .npz")
    speaker.add_argument("--model", default="omnivoice_8bit")
    speaker.add_argument("--ref-audio", required=True)
    speaker.add_argument("--ref-text")
    speaker.add_argument("--output", required=True)
    speaker.add_argument(
        "--require-ref-text",
        action="store_true",
        help="Fail if ref_text is missing and disable ASR fallback for prompt caching.",
    )
    speaker.add_argument(
        "--ref-context-trim-ms",
        type=float,
        default=0.0,
        help="Trim this many milliseconds from both ends of ref_audio before speaker-cache encoding.",
    )

    batch = sub.add_parser("batch", help="Generate a batch from JSONL or CSV")
    batch.add_argument("--model", default="omnivoice_8bit")
    batch.add_argument("--input", required=True)
    batch.add_argument("--output-dir", required=True)
    batch.add_argument("--ref-audio")
    batch.add_argument("--ref-text")
    batch.add_argument("--instruct")
    batch.add_argument(
        "--language",
        help="Language code or English name (e.g. vi, en, japanese). Omit for language-agnostic mode.",
    )
    batch.add_argument("--combine", action="store_true")
    batch.add_argument("--combine-silence-ms", type=float, default=120.0)
    batch.add_argument("--num-step", type=int, default=32)
    batch.add_argument("--guidance-scale", type=float, default=2.0)
    batch.add_argument("--class-temperature", type=float, default=0.0)
    batch.add_argument("--position-temperature", type=float, default=0.0)
    batch.add_argument("--speed", type=float, default=1.0)
    batch.add_argument("--duration", type=float)
    batch.add_argument(
        "--max-text-tokens-per-segment",
        type=int,
        default=0,
        help="Opt-in: split text longer than this many characters into independent segments (0 = off).",
    )
    batch.add_argument("--segment-overlap-ms", type=float, default=35.0)
    batch.add_argument(
        "--ref-context-trim-ms",
        type=float,
        default=0.0,
        help="Trim this many milliseconds from both ends of per-row ref_audio before prompt encoding.",
    )
    batch.add_argument(
        "--no-prepend-ref-text",
        action="store_true",
        help="Diagnostic only: do not prepend ref_text to target text. Normal voice cloning needs exact ref_text for prompt/audio alignment.",
    )
    batch.add_argument(
        "--require-ref-text",
        action="store_true",
        help="Fail if any row has ref_audio but no exact ref_text.",
    )
    batch.add_argument("--verbose", action="store_true")

    sub.add_parser("info", help="Print the model registry")
    return parser


def _load_rows(path: Path) -> list[dict[str, object]]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"JSON batch manifest must be a list: {path}")
        return [dict(row) for row in data]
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
    parser = _build_parser()
    args = parser.parse_args()
    runtime = OmniVoiceRuntime()

    if args.command == "build":
        output = build_repaired_model(
            source=args.source,
            output_root=args.output_root,
            output_name=args.output_name,
            variant=args.variant,
            force=args.force,
        )
        print(output)
        return

    if args.command == "generate":
        options = GenerateOptions(
            num_step=args.num_step,
            guidance_scale=args.guidance_scale,
            class_temperature=args.class_temperature,
            position_temperature=args.position_temperature,
            speed=args.speed,
            duration=args.duration,
            max_text_tokens_per_segment=args.max_text_tokens_per_segment,
            segment_overlap_ms=args.segment_overlap_ms,
            prepend_ref_text=not args.no_prepend_ref_text,
            require_ref_text=args.require_ref_text,
            ref_context_trim_ms=args.ref_context_trim_ms,
            verbose=args.verbose,
        )
        result = runtime.generate(
            model=resolve_model_path(args.model),
            text=args.text,
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
            instruct=args.instruct,
            language=args.language,
            output_path=args.output,
            options=options,
            speed=args.speed,
            duration=args.duration,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return

    if args.command == "speaker":
        result = runtime.save_speaker(
            model=resolve_model_path(args.model),
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
            output_path=args.output,
            require_ref_text=args.require_ref_text,
            ref_context_trim_ms=args.ref_context_trim_ms,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return

    if args.command == "batch":
        options = GenerateOptions(
            num_step=args.num_step,
            guidance_scale=args.guidance_scale,
            class_temperature=args.class_temperature,
            position_temperature=args.position_temperature,
            speed=args.speed,
            duration=args.duration,
            max_text_tokens_per_segment=args.max_text_tokens_per_segment,
            segment_overlap_ms=args.segment_overlap_ms,
            prepend_ref_text=not args.no_prepend_ref_text,
            require_ref_text=args.require_ref_text,
            ref_context_trim_ms=args.ref_context_trim_ms,
            verbose=args.verbose,
        )
        rows = _load_rows(Path(args.input))
        result = runtime.batch(
            rows,
            model=resolve_model_path(args.model),
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
            instruct=args.instruct,
            language=args.language,
            output_dir=args.output_dir,
            options=options,
            combine=args.combine,
            combine_silence_ms=args.combine_silence_ms,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return

    if args.command == "info":
        for spec in MODEL_REGISTRY.values():
            print(f"{spec.name}\t{spec.variant}\t{spec.status}\t{spec.path}")
        return


if __name__ == "__main__":
    main()
