#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _speech_chars(text: str) -> int:
    text = re.sub(r"[^\w\u4e00-\u9fff]", "", text, flags=re.UNICODE)
    return len(text)


def _dialogue_speed(chars: int) -> float:
    if chars <= 5:
        return 1.55
    if chars <= 9:
        return 1.38
    if chars <= 16:
        return 1.24
    if chars <= 28:
        return 1.14
    if chars <= 46:
        return 1.08
    return 1.03


def _looks_like_speaker_b(row: dict[str, Any]) -> bool:
    note = str(row.get("note") or row.get("speaker") or row.get("role") or "")
    if any(key in note for key in ("捧哏", "speaker_b", "Speaker B", "B")):
        return True
    row_id = str(row.get("id") or row.get("label") or "")
    match = re.search(r"(\d+)", row_id)
    if match:
        return int(match.group(1)) % 2 == 0
    return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare an OmniVoice dialogue manifest with cleaner refs and tighter timing."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--speaker-a-ref-audio")
    parser.add_argument("--speaker-a-ref-text")
    parser.add_argument("--speaker-b-ref-audio")
    parser.add_argument("--speaker-b-ref-text")
    parser.add_argument("--speed-scale", type=float, default=1.0)
    parser.add_argument("--override-speed", action="store_true")
    parser.add_argument(
        "--no-speed",
        action="store_true",
        help="Do not inject or preserve per-row speed; useful when natural original tempo is required.",
    )
    parser.add_argument("--drop-duration", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    rows = _load_rows(args.input)
    if args.limit is not None:
        rows = rows[: max(args.limit, 0)]
    prepared: list[dict[str, Any]] = []
    for row in rows:
        current = dict(row)
        speaker_b = _looks_like_speaker_b(current)
        if speaker_b:
            if args.speaker_b_ref_audio:
                current["ref_audio"] = args.speaker_b_ref_audio
            if args.speaker_b_ref_text:
                current["ref_text"] = args.speaker_b_ref_text
        else:
            if args.speaker_a_ref_audio:
                current["ref_audio"] = args.speaker_a_ref_audio
            if args.speaker_a_ref_text:
                current["ref_text"] = args.speaker_a_ref_text
        if args.drop_duration:
            current.pop("duration", None)
        if args.no_speed:
            current.pop("speed", None)
        elif args.override_speed or not current.get("speed"):
            chars = _speech_chars(str(current.get("text") or ""))
            current["speed"] = round(_dialogue_speed(chars) * args.speed_scale, 3)
        prepared.append(current)

    _write_jsonl(args.output, prepared)
    print(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(args.output),
                "rows": len(prepared),
                "speed_scale": args.speed_scale,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
