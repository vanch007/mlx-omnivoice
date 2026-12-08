# MLX OmniVoice

Standalone MLX rebuild of OmniVoice.

This checkout is intentionally separate from the upstream PyTorch repo and does
not route through `mlx-audio`.

## What it keeps

- voice cloning
- voice design / instruct mode
- auto voice
- batch JSONL / CSV generation
- long-text chunking and stitched output
- reference caching via `.npz`
- benchmark / ASR / compare helpers

## Current Crosstalk Task Profile

For the shared four-backend MLX TTS benchmark, OmniVoice is the natural two-speaker/crosstalk candidate when content fidelity matters but the desired cadence is more stage-dialogue-like than IndexTTS2.

Current production comparison profile:

- clean speaker refs: `0526` for 逗哏, `0289` for 捧哏
- content profile: `num_step=32`, `position_temperature=5.0` (upstream default; 0.0 makes output deterministic and was used before 2026-12-03), `guidance_scale=2.0`, `require_ref_text=True`
- reference cleanup: `ref_context_trim_ms=60`
- latest full64 output: `/Users/vanch/tts_benchmarks/omnivoice_clean_speaker_refs_trim60_full64_20260516/omnivoice`
- latest full64 metrics: 64 rows, 175.76s audio, 118.013s generation time, RTF `0.6714`
- row-start listening probe: `/Users/vanch/tts_benchmarks/omnivoice_clean_speaker_refs_trim60_full64_20260516/listening_probe/row1_full64_first3s.wav`

If an individual segment starts with extra/repeated words, inspect the standalone WAV and the reference clip before debugging `combined.wav` stitching. Scene refs with neighboring dialogue can pollute conditioning; use clean speaker refs plus `ref_context_trim_ms` before scaling.

## Official Feature Parity

Checked against the official OmniVoice feature set: massively multilingual
zero-shot TTS, voice cloning, voice design/instruct mode, auto voice, batch
generation, CLI/Python controls, and generation parameters.

| Official capability | Local MLX status | Notes |
| --- | --- | --- |
| 600+ language model support | Preserved | `--language` (code or common English name) fills the upstream language tag; omit it for language-agnostic mode. Quality still depends on the checkpoint and prompt/reference. |
| Zero-shot voice cloning | Preserved | `--ref-audio` plus exact `--ref-text` is supported; `--require-ref-text` can force hard failure instead of ASR fallback. |
| Voice design / instruct mode | Preserved | `--instruct` works without a reference audio. |
| Auto voice | Preserved | Generation without `ref_audio` can use instruct/auto behavior; batch rows still require either `ref_audio` or `instruct`. |
| Batch JSON / JSONL / CSV generation | Preserved | `mlx-omnivoice batch` writes per-row WAVs, `manifest.csv`, `report.json`, optional combined WAV, and supports `--require-ref-text` for clean cloning jobs. |
| Long text handling | Preserved | As upstream, text whose estimated (or requested) duration exceeds 30 s is chunked and later chunks reuse the first chunk as voice reference. `--max-text-tokens-per-segment N` is a local opt-in character split (off by default). |
| Speaker reference cache | Extended | `speaker` command stores reference prompt data as `.npz`. |
| Generation controls | Preserved | `num_step`, `guidance_scale`, class/position temperatures, speed, duration, and segment overlap are exposed. |
| Official PyTorch web/demo stack | Preserved as local replacements | Lightweight FastAPI and Gradio entrypoints are available; upstream PyTorch UI is not copied. |
| Full MLX tokenizer/codec | Partially preserved | Main backbone is MLX; official Hugging Face audio tokenizer/codec remains a parity sidecar. |

## Languages and Fine-tunes

Fine-tuned checkpoints such as the Vietnamese one share the upstream tokenizer and
architecture, so they run through the same commands and accept the same languages.

```bash
mlx-omnivoice generate --model models/OmniVoice-vietnamese-8bit \
  --language vi --text "Xin chào các bạn." --output outputs/vi.wav
```

`--language` is also available in `batch` (a per-row `language` column wins),
the API (`language` field) and the WebUI.

## Layout

- `mlx_omnivoice/runtime.py`: model cache and generation runtime
- `mlx_omnivoice/build.py`: dedicated MLX conversion helper
- `mlx_omnivoice/model_registry.py`: local 8bit / bf16 model registry
- `mlx_omnivoice/language.py`: language tag resolution
- `mlx_omnivoice/audio.py`: load / trim / stitch / save audio helpers
- `mlx_omnivoice/text.py`: text chunking and punctuation helpers
- `mlx_omnivoice/duration.py`: lightweight duration estimator
- `mlx_omnivoice/api_server.py`: local FastAPI service
- `mlx_omnivoice/webui.py`: lightweight Gradio WebUI
- `scripts/`: benchmark, stitch, ASR check, replay, compare

## Install

```bash
uv sync

# optional local API / WebUI
uv sync --extra api
uv sync --extra webui
```

## Build a local MLX package

```bash
uv run python scripts/build_repaired_model.py \
  --source k2-fsa/OmniVoice \
  --output-root models \
  --variant 8bit
```

The build flow:

1. loads the official OmniVoice checkpoint with `trust_remote_code=True`
2. saves the Qwen3 backbone to a temporary HF folder
3. converts the backbone to MLX with `mlx-lm`
4. writes the OmniVoice audio heads and tokenizer metadata to a sidecar NPZ

## Generate

```bash
uv run mlx-omnivoice generate \
  --model models/OmniVoice-8bit \
  --ref-audio ref.wav \
  --ref-text "Hello, how are you?" \
  --text "你好，今天我们继续测试。" \
  --output out.wav
```

Voice design mode:

```bash
uv run mlx-omnivoice generate \
  --model models/OmniVoice-8bit \
  --instruct "young female, calm, slightly playful" \
  --text "请把这段话念得自然一点。" \
  --output out.wav
```

## Batch

```bash
uv run mlx-omnivoice batch \
  --model models/OmniVoice-8bit \
  --input manifest.jsonl \
  --output-dir outputs/run01 \
  --combine
```

Each row may contain `id`, `text`, `ref_audio`, `ref_text`, `instruct`,
`duration`, and `speed`.

Batch output includes:

- `segments/*.wav`
- `manifest.csv`
- `report.json` with `generation_elapsed_s`, `generated_duration_s`, and `rtf`
- optional `combined.wav`

Strict clone validation:

- `--require-ref-text` / `require_ref_text` rejects missing `ref_text` before
  loading the MLX model for `generate`, `batch`, and `speaker`.

## API / WebUI

```bash
uv run mlx-omnivoice-api
uv run mlx-omnivoice-webui
```

API endpoints:

- `GET /health`
- `POST /generate`
- `POST /batch`
- `POST /speaker`
- `POST /unload`

## Notes

- This is a fresh MLX project.
- No file under `../OmniVoice` is modified in place.
- The MLX backbone is the main runtime; the audio tokenizer remains the official
  Hugging Face tokenizer/codec for parity.
