#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch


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


def _safe_text_id(value: str, fallback: str = "item") -> str:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value).strip("_")
    return safe or fallback


def _save_audio(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(audio, dtype=np.float32), sample_rate)


def _load_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.asarray(audio, dtype=np.float32).reshape(-1), int(sr)


def _crossfade(chunks: list[np.ndarray], sample_rate: int, crossfade_ms: float) -> np.ndarray:
    parts = [np.asarray(chunk, dtype=np.float32).reshape(-1) for chunk in chunks if chunk.size]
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


def _peak_normalize(audio: np.ndarray, target: float = 0.98) -> np.ndarray:
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-8 or peak <= target:
        return audio
    return audio / peak * target


def _mps_memory() -> dict[str, float]:
    if not torch.backends.mps.is_available():
        return {}
    try:
        return {
            "mps_allocated_mb": round(torch.mps.current_allocated_memory() / 1024**2, 1),
            "mps_driver_mb": round(torch.mps.driver_allocated_memory() / 1024**2, 1),
        }
    except Exception:
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark official PyTorch OmniVoice on one process.")
    parser.add_argument("--source-root", default="/Users/vanch/OmniVoice", type=Path)
    parser.add_argument(
        "--model",
        default="/Users/vanch/.cache/huggingface/hub/models--k2-fsa--OmniVoice/snapshots/999c332499c708b116876ff5fe1aa5dd15f422ce",
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--num-step", type=int, default=24)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--position-temperature", type=float, default=2.0)
    parser.add_argument("--class-temperature", type=float, default=0.0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--combine-crossfade-ms", type=float, default=45.0)
    args = parser.parse_args()

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(args.source_root))

    from omnivoice import OmniVoice

    rows = _load_rows(args.manifest)
    if args.limit is not None:
        rows = rows[: max(args.limit, 0)]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    load_start = time.perf_counter()
    model = OmniVoice.from_pretrained(args.model, device_map=args.device, dtype=torch.float16)
    model.eval()
    load_elapsed = time.perf_counter() - load_start

    manifest_rows: list[dict[str, Any]] = []
    wav_paths: list[Path] = []
    start = time.perf_counter()
    for index, row in enumerate(rows, start=1):
        text = str(row.get("text") or "")
        ref_audio = str(row.get("ref_audio") or row.get("reference_audio") or "")
        ref_text = str(row.get("ref_text") or "")
        instruct = str(row.get("instruct") or "")
        output_path = args.output_dir / f"{index:04d}_{_safe_text_id(str(row.get('id') or index))}.wav"
        item_start = time.perf_counter()
        audios = model.generate(
            text=text,
            ref_audio=ref_audio or None,
            ref_text=ref_text or None,
            instruct=instruct or None,
            num_step=args.num_step,
            guidance_scale=args.guidance_scale,
            position_temperature=args.position_temperature,
            class_temperature=args.class_temperature,
            speed=args.speed,
        )
        elapsed = time.perf_counter() - item_start
        audio = audios[0].detach().cpu().numpy().reshape(-1)
        _save_audio(output_path, audio, model.sampling_rate)
        duration_s = len(audio) / model.sampling_rate
        wav_paths.append(output_path)
        manifest_rows.append(
            {
                "index": index,
                "id": row.get("id", index),
                "text": text,
                "ref_audio": ref_audio,
                "ref_text": ref_text,
                "instruct": instruct,
                "output_path": str(output_path),
                "elapsed_s": round(elapsed, 3),
                "duration_s": round(duration_s, 3),
                "rtf": round(elapsed / duration_s, 4) if duration_s else 0.0,
            }
        )

    manifest_path = args.output_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    sample_rate = None
    chunks = []
    for path in wav_paths:
        audio, sr = _load_audio(path)
        sample_rate = sample_rate or sr
        if sr != sample_rate:
            raise ValueError("Sample rate mismatch.")
        chunks.append(audio)
    combined = _peak_normalize(_crossfade(chunks, sample_rate or model.sampling_rate, args.combine_crossfade_ms))
    combined_path = args.output_dir / "combined.wav"
    _save_audio(combined_path, combined, sample_rate or model.sampling_rate)

    wall_elapsed = time.perf_counter() - start
    sum_elapsed = sum(float(row["elapsed_s"]) for row in manifest_rows)
    sum_audio = sum(float(row["duration_s"]) for row in manifest_rows)
    combined_duration = len(combined) / (sample_rate or model.sampling_rate)
    stats = {
        "backend": "pytorch_omnivoice",
        "model": str(args.model),
        "rows": len(rows),
        "load_elapsed_s": round(load_elapsed, 3),
        "sum_row_elapsed_s": round(sum_elapsed, 3),
        "sum_row_audio_s": round(sum_audio, 3),
        "row_weighted_rtf": round(sum_elapsed / sum_audio, 4) if sum_audio else 0.0,
        "wall_elapsed_s": round(wall_elapsed, 3),
        "combined_duration_s": round(combined_duration, 3),
        "wall_rtf_vs_combined": round(wall_elapsed / combined_duration, 4) if combined_duration else 0.0,
        "sample_rate": sample_rate or model.sampling_rate,
        "manifest_path": str(manifest_path),
        "combined_path": str(combined_path),
        **_mps_memory(),
    }
    (args.output_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
