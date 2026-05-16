#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare benchmark CSV files.")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.files:
        rows = _load_csv(path)
        total_elapsed = sum(float(row.get("elapsed_s", 0) or 0) for row in rows)
        total_audio = sum(float(row.get("audio_s", 0) or 0) for row in rows)
        overall_rtf = total_elapsed / total_audio if total_audio else 0.0
        print(f"{path}\trows={len(rows)}\trtf={overall_rtf:.4f}")


if __name__ == "__main__":
    main()
