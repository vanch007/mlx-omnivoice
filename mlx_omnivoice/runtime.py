from __future__ import annotations

import csv
import gc
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import torch
import torchaudio

from .audio import (
    concat_with_silence,
    cross_fade_chunks,
    fade_and_pad_audio,
    load_audio,
    peak_normalize,
    remove_silence,
    save_audio,
    trim_silence,
)
from .duration import RuleDurationEstimator
from .language import resolve_language
from .model_registry import resolve_model_path
from .performance import configure_mlx_runtime, configure_torch_threads
from .text import add_punctuation, chunk_text_punctuation


@dataclass
class VoiceClonePrompt:
    ref_audio_tokens: Any
    ref_text: str
    ref_rms: float


@dataclass
class GenerateOptions:
    num_step: int = 32
    guidance_scale: float = 2.0
    t_shift: float = 0.1
    layer_penalty_factor: float = 5.0
    position_temperature: float = 0.0
    class_temperature: float = 0.0
    denoise: bool = True
    preprocess_prompt: bool = True
    postprocess_output: bool = True
    audio_chunk_duration: float = 15.0
    audio_chunk_threshold: float = 30.0
    # Local opt-in: split text longer than this many characters into independently
    # generated segments. 0 (default) follows upstream, which chunks only by duration.
    max_text_tokens_per_segment: int = 0
    speed: float = 1.0
    duration: float | None = None
    verbose: bool = False
    segment_overlap_ms: float = 35.0
    sample_rate: int | None = None
    asr_model_name: str = "openai/whisper-large-v3-turbo"
    load_asr: bool = False
    prepend_ref_text: bool = True
    require_ref_text: bool = False
    ref_context_trim_ms: float = 0.0


@dataclass
class GenerationTask:
    batch_size: int
    texts: list[str]
    target_lens: list[int]
    ref_texts: list[str | None]
    ref_audio_tokens: list[Any | None]
    ref_rms: list[float | None]
    instructs: list[str | None]
    speed: list[float | None] | None = None
    languages: list[str | None] | None = None

    def get_indices(self, threshold: int) -> tuple[list[int], list[int]]:
        short_idx = [i for i, value in enumerate(self.target_lens) if value <= threshold]
        long_idx = [i for i, value in enumerate(self.target_lens) if value > threshold]
        return short_idx, long_idx

    def slice(self, indices: list[int]) -> "GenerationTask":
        def pick(values: list[Any] | None) -> list[Any] | None:
            return None if values is None else [values[i] for i in indices]

        return GenerationTask(
            batch_size=len(indices),
            texts=pick(self.texts),
            target_lens=pick(self.target_lens),
            ref_texts=pick(self.ref_texts),
            ref_audio_tokens=pick(self.ref_audio_tokens),
            ref_rms=pick(self.ref_rms),
            instructs=pick(self.instructs),
            speed=pick(self.speed),
            languages=pick(self.languages),
        )


def _clear_mlx_cache() -> None:
    try:
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    except Exception:
        pass


def _safe_text_id(value: str, fallback: str = "item") -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return safe or fallback


def _split_duration_by_text_weight(chunks: list[str], duration: float | None) -> list[float | None]:
    if duration is None:
        return [None] * len(chunks)
    if not chunks:
        return []
    total_weight = sum(max(1, len(chunk.strip())) for chunk in chunks)
    if total_weight <= 0:
        return [float(duration) / len(chunks)] * len(chunks)
    remaining = float(duration)
    durations: list[float | None] = []
    for index, chunk in enumerate(chunks):
        if index == len(chunks) - 1:
            durations.append(max(0.1, remaining))
            break
        weight = max(1, len(chunk.strip()))
        chunk_duration = max(0.1, float(duration) * weight / total_weight)
        durations.append(chunk_duration)
        remaining -= chunk_duration
    return durations


def _normalize_audio(audio: np.ndarray) -> np.ndarray:
    if audio.size == 0:
        return audio
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-8 and peak < 0.5:
        audio = audio / peak * 0.5
    return audio


def _missing_ref_text(ref_text: str | list[str] | None) -> bool:
    if ref_text is None:
        return True
    if isinstance(ref_text, str):
        return not ref_text.strip()
    return any(not str(item or "").strip() for item in ref_text)


def _combine_text(text: str, ref_text: str | None = None) -> str:
    full_text = ref_text.strip() + " " + text.strip() if ref_text else text.strip()
    full_text = re.sub(r"[ \t]*\r?\n[\s]*", ".", full_text)
    chinese_range = r"[\u4e00-\u9fff]"
    pattern = rf"(?<={chinese_range})\s+|\s+(?={chinese_range})"
    return re.sub(pattern, "", full_text)


def _log_softmax(x: mx.array, axis: int = -1) -> mx.array:
    return x - mx.logsumexp(x, axis=axis, keepdims=True)


def _gumbel_sample(logits: mx.array, temperature: float) -> mx.array:
    scaled = logits / max(temperature, 1e-6)
    u = mx.random.uniform(shape=scaled.shape)
    noise = -mx.log(-mx.log(u + 1e-10) + 1e-10)
    return scaled + noise


class OmniVoiceModel:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.backbone = None
        self.backbone_model = None
        self.text_tokenizer = None
        self.audio_tokenizer = None
        self.feature_extractor = None
        self.audio_embeddings = None
        self.audio_heads_weight = None
        self.codebook_layer_offsets = None
        self.audio_vocab_size = 1025
        self.audio_mask_id = 1024
        self.num_audio_codebook = 8
        self.audio_codebook_weights = [8, 8, 6, 6, 4, 4, 2, 2]
        self.sampling_rate = 22050
        self.duration_estimator = RuleDurationEstimator()
        self._asr_pipe = None
        self._prompt_cache: dict[tuple[Any, ...], VoiceClonePrompt] = {}
        configure_torch_threads()
        self._load_model(model_dir)

    def _load_model(self, model_dir: str | Path) -> None:
        model_dir = Path(model_dir)
        backbone_dir = model_dir / "backbone"
        if not backbone_dir.exists():
            backbone_dir = model_dir
        from mlx_lm import load

        backbone, tokenizer = load(str(backbone_dir))
        self.backbone = backbone
        self.backbone_model = getattr(backbone, "model", backbone)
        self.text_tokenizer = tokenizer

        aux_file = model_dir / "omnivoice_aux.npz"
        if not aux_file.exists():
            raise FileNotFoundError(f"Missing OmniVoice aux file: {aux_file}")
        aux = np.load(aux_file, allow_pickle=True)
        self.audio_vocab_size = int(aux["audio_vocab_size"])
        self.audio_mask_id = int(aux["audio_mask_id"])
        self.num_audio_codebook = int(aux["num_audio_codebook"])
        self.audio_codebook_weights = list(
            np.asarray(aux["audio_codebook_weights"], dtype=np.float32)
        )
        self.audio_embeddings = mx.array(np.asarray(aux["audio_embeddings"], dtype=np.float32))
        self.audio_heads_weight = mx.array(np.asarray(aux["audio_heads_weight"], dtype=np.float32))
        self.codebook_layer_offsets = mx.array(
            np.asarray(aux["codebook_layer_offsets"], dtype=np.int32)
        )

        tokenizer_source = aux.get("tokenizer_source", "eustlb/higgs-audio-v2-tokenizer")
        tokenizer_source = (
            str(tokenizer_source.tolist())
            if hasattr(tokenizer_source, "tolist")
            else str(tokenizer_source)
        )
        if not Path(tokenizer_source).exists():
            fallback_tokenizer = model_dir.parent / "OmniVoice-tokenizer-source" / "audio_tokenizer"
            if fallback_tokenizer.exists():
                tokenizer_source = str(fallback_tokenizer)
        try:
            from transformers import AutoFeatureExtractor, HiggsAudioV2TokenizerModel

            self.audio_tokenizer = HiggsAudioV2TokenizerModel.from_pretrained(tokenizer_source)
            self.feature_extractor = AutoFeatureExtractor.from_pretrained(tokenizer_source)
            self.sampling_rate = int(self.feature_extractor.sampling_rate)
        except Exception as exc:  # pragma: no cover - runtime fallback path
            raise RuntimeError(
                f"Failed to load audio tokenizer from '{tokenizer_source}'."
            ) from exc

    def unload(self) -> None:
        self.backbone = None
        self.backbone_model = None
        self.text_tokenizer = None
        self.audio_tokenizer = None
        self.feature_extractor = None
        self.audio_embeddings = None
        self.audio_heads_weight = None
        self.codebook_layer_offsets = None
        self._asr_pipe = None
        self._prompt_cache.clear()
        gc.collect()
        _clear_mlx_cache()

    def load_asr_model(self, model_name: str | None = None) -> None:
        from transformers import pipeline as hf_pipeline

        model_name = model_name or "openai/whisper-large-v3-turbo"
        self._asr_pipe = hf_pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=-1,
        )

    def transcribe(self, audio: str | tuple[np.ndarray, int]) -> str:
        if self._asr_pipe is None:
            raise RuntimeError("ASR model is not loaded.")
        if isinstance(audio, str):
            return str(self._asr_pipe(audio)["text"]).strip()
        waveform, sr = audio
        payload = {"array": np.asarray(waveform, dtype=np.float32).reshape(-1), "sampling_rate": sr}
        return str(self._asr_pipe(payload)["text"]).strip()

    def _prepare_embed_inputs(self, input_ids: mx.array, audio_mask: mx.array) -> mx.array:
        text_embeds = self.backbone_model.embed_tokens(input_ids[:, 0, :])
        shifted_ids = (input_ids * audio_mask[:, None, :]) + self.codebook_layer_offsets.reshape(
            1, -1, 1
        )
        audio_embeds = mx.take(self.audio_embeddings, shifted_ids, axis=0).sum(axis=1)
        return mx.where(audio_mask[:, :, None], audio_embeds, text_embeds)

    def _forward_logits(
        self, input_ids: mx.array, audio_mask: mx.array, attention_mask: mx.array
    ) -> mx.array:
        input_embeddings = self._prepare_embed_inputs(input_ids, audio_mask)
        hidden_states = input_embeddings
        for layer in self.backbone_model.layers:
            hidden_states = layer(hidden_states, attention_mask, None)
        hidden_states = self.backbone_model.norm(hidden_states)
        logits_flat = mx.matmul(hidden_states, self.audio_heads_weight.T)
        batch_size, seq_len, _ = hidden_states.shape
        audio_logits = logits_flat.reshape(
            batch_size,
            seq_len,
            self.num_audio_codebook,
            self.audio_vocab_size,
        )
        return mx.transpose(audio_logits, (0, 2, 1, 3))

    def _estimate_target_tokens(
        self,
        text: str,
        ref_text: str | None,
        ref_audio_tokens: Any | None,
        speed: float = 1.0,
    ) -> int:
        if ref_text is None or len(ref_text) == 0 or ref_audio_tokens is None:
            ref_text = "Nice to meet you."
            ref_audio_tokens = 25
        if hasattr(ref_audio_tokens, "shape"):
            ref_audio_tokens = int(ref_audio_tokens.shape[-1])
        est = self.duration_estimator.estimate_duration(text, ref_text, float(ref_audio_tokens))
        if speed > 0 and speed != 1.0:
            est = est / speed
        return max(1, int(est))

    def _ensure_list(self, value: Any, batch_size: int, auto_repeat: bool = True) -> list[Any]:
        values = value if isinstance(value, list) else [value]
        if len(values) not in (1, batch_size):
            raise ValueError(f"Expected one item or {batch_size}, got {len(values)}")
        if auto_repeat and len(values) == 1 and batch_size > 1:
            values = values * batch_size
        return values

    def _prompt_cache_key(
        self,
        ref_audio: str | tuple[np.ndarray, int],
        ref_text: str | None,
        preprocess_prompt: bool,
        require_ref_text: bool,
        ref_context_trim_ms: float = 0.0,
    ) -> tuple[Any, ...] | None:
        if not isinstance(ref_audio, str):
            return None
        return (
            ref_audio,
            ref_text,
            bool(preprocess_prompt),
            bool(require_ref_text),
            float(ref_context_trim_ms),
        )

    def create_voice_clone_prompt(
        self,
        ref_audio: str | tuple[np.ndarray, int],
        ref_text: str | None = None,
        preprocess_prompt: bool = True,
        require_ref_text: bool = False,
        ref_context_trim_ms: float = 0.0,
    ) -> VoiceClonePrompt:
        cache_key = self._prompt_cache_key(
            ref_audio,
            ref_text,
            preprocess_prompt,
            require_ref_text,
            ref_context_trim_ms,
        )
        if cache_key is not None and cache_key in self._prompt_cache:
            return self._prompt_cache[cache_key]
        if isinstance(ref_audio, str):
            ref_wav, sr = load_audio(ref_audio)
        else:
            ref_wav, sr = ref_audio
            ref_wav = np.asarray(ref_wav, dtype=np.float32).reshape(-1)
        if sr != self.sampling_rate:
            ref_wav = (
                torchaudio.functional.resample(
                    torch.tensor(ref_wav).unsqueeze(0), sr, self.sampling_rate
                )
                .squeeze(0)
                .numpy()
            )
        if ref_context_trim_ms > 0:
            trim_samples = int(round(self.sampling_rate * ref_context_trim_ms / 1000.0))
            if trim_samples * 2 >= ref_wav.shape[-1]:
                raise ValueError(
                    "ref_context_trim_ms is too large for the supplied reference audio."
                )
            ref_wav = ref_wav[trim_samples:-trim_samples]
        ref_rms = float(np.sqrt(np.mean(np.square(ref_wav)))) if ref_wav.size else 0.0
        if 0 < ref_rms < 0.1:
            ref_wav = ref_wav * 0.1 / ref_rms
        if preprocess_prompt:
            ref_wav = trim_silence(ref_wav, sample_rate=self.sampling_rate, keep_ms=120)
        if ref_text is None:
            if require_ref_text:
                raise ValueError(
                    "OmniVoice voice cloning requires ref_text when require_ref_text is enabled."
                )
            if self._asr_pipe is None:
                self.load_asr_model()
            ref_text = self.transcribe((ref_wav, self.sampling_rate))
        if preprocess_prompt:
            ref_text = add_punctuation(ref_text)
        chunk_size = int(self.audio_tokenizer.config.hop_length)
        clip_size = int(ref_wav.shape[-1] % chunk_size)
        if clip_size > 0:
            ref_wav = ref_wav[:-clip_size]
        audio_codes = self.audio_tokenizer.encode(
            torch.tensor(ref_wav).reshape(1, 1, -1).to(self.audio_tokenizer.device)
        ).audio_codes.squeeze(0)
        prompt = VoiceClonePrompt(
            ref_audio_tokens=audio_codes,
            ref_text=ref_text,
            ref_rms=ref_rms,
        )
        if cache_key is not None:
            self._prompt_cache[cache_key] = prompt
        return prompt

    def _decode_audio_tokens(self, tokens: Any) -> np.ndarray:
        decoded = self.audio_tokenizer.decode(torch.as_tensor(tokens).unsqueeze(0))
        if hasattr(decoded, "audio_values"):
            audio = decoded.audio_values[0]
        elif isinstance(decoded, dict) and "audio_values" in decoded:
            audio = decoded["audio_values"][0]
        else:
            audio = decoded[0]
        if hasattr(audio, "cpu"):
            audio = audio.detach().cpu().numpy()
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    def _post_process_audio(
        self, audio: np.ndarray, postprocess_output: bool, ref_rms: float | None
    ) -> np.ndarray:
        if postprocess_output:
            # Upstream's output pass: middle silences over 500 ms are capped, edges keep 100 ms.
            audio = remove_silence(
                audio, self.sampling_rate, mid_sil=500, lead_sil=100, trail_sil=100
            )
        if ref_rms is not None and ref_rms < 0.1:
            audio = audio * ref_rms / 0.1
        elif ref_rms is None:
            audio = peak_normalize(audio, target=0.5)
        return fade_and_pad_audio(audio, sample_rate=self.sampling_rate)

    def _predict_tokens_with_scoring(
        self, c_logits: mx.array, u_logits: mx.array, options: GenerateOptions
    ) -> tuple[mx.array, mx.array]:
        if options.guidance_scale != 0:
            c_log_probs = _log_softmax(c_logits, axis=-1)
            u_log_probs = _log_softmax(u_logits, axis=-1)
            log_probs = _log_softmax(
                c_log_probs + options.guidance_scale * (c_log_probs - u_log_probs),
                axis=-1,
            )
        else:
            log_probs = _log_softmax(c_logits, axis=-1)
        log_probs = mx.where(
            mx.arange(self.audio_vocab_size)[None, None, None, :] == self.audio_mask_id,
            -1e9,
            log_probs,
        )
        if options.class_temperature > 0.0:
            probs = mx.softmax(log_probs / max(options.class_temperature, 1e-6), axis=-1)
            pred_tokens = mx.argmax(probs, axis=-1)
        else:
            pred_tokens = mx.argmax(log_probs, axis=-1)
        confidence_scores = mx.max(log_probs, axis=-1)
        return pred_tokens, confidence_scores

    def _generate_iterative(
        self, task: GenerationTask, options: GenerateOptions
    ) -> list[np.ndarray]:
        inputs_list = []
        for i in range(task.batch_size):
            text = task.texts[i]
            ref_text = task.ref_texts[i]
            ref_audio_tokens = task.ref_audio_tokens[i]
            instruct = task.instructs[i]
            style_text = ""
            # Upstream only asks for denoising when there is a reference prompt to denoise.
            if options.denoise and ref_audio_tokens is not None:
                style_text += "<|denoise|>"
            language = task.languages[i] if task.languages else None
            style_text += f"<|lang_start|>{language or 'None'}<|lang_end|>"
            style_text += f"<|instruct_start|>{instruct or 'None'}<|instruct_end|>"
            style_tokens = mx.array(
                [self.text_tokenizer.encode(style_text, add_special_tokens=False)]
                * self.num_audio_codebook
            )
            style_tokens = style_tokens[None, :, :]
            full_text = _combine_text(
                text=text,
                ref_text=ref_text if options.prepend_ref_text else None,
            )
            text_tokens = mx.array(
                [
                    self.text_tokenizer.encode(
                        f"<|text_start|>{full_text}<|text_end|>", add_special_tokens=False
                    )
                ]
                * self.num_audio_codebook
            )[None, :, :]
            target_audio_tokens = mx.full(
                (1, self.num_audio_codebook, task.target_lens[i]),
                self.audio_mask_id,
                dtype=mx.int32,
            )
            parts = [style_tokens, text_tokens]
            if ref_audio_tokens is not None:
                parts.append(mx.array(np.asarray(ref_audio_tokens, dtype=np.int32))[None, :, :])
            parts.append(target_audio_tokens)
            cond_input_ids = mx.concatenate(parts, axis=2)
            cond_total_length = cond_input_ids.shape[2]
            cond_audio_start_idx = cond_total_length - task.target_lens[i]
            if ref_audio_tokens is not None:
                cond_audio_start_idx -= int(ref_audio_tokens.shape[-1])
            cond_audio_mask = mx.zeros((1, cond_total_length), dtype=mx.bool_)
            cond_audio_mask[:, cond_audio_start_idx:] = True
            inputs_list.append({"input_ids": cond_input_ids, "audio_mask": cond_audio_mask})

        c_lens = [item["input_ids"].shape[2] for item in inputs_list]
        max_c_len = max(c_lens)
        pad_id = self.audio_mask_id
        batch_input_ids = mx.full(
            (2 * task.batch_size, self.num_audio_codebook, max_c_len), pad_id, dtype=mx.int32
        )
        batch_audio_mask = mx.zeros((2 * task.batch_size, max_c_len), dtype=mx.bool_)
        batch_attention_mask = mx.zeros(
            (2 * task.batch_size, 1, max_c_len, max_c_len), dtype=mx.bool_
        )
        for i, item in enumerate(inputs_list):
            c_len, u_len = c_lens[i], task.target_lens[i]
            batch_input_ids[i, :, :c_len] = item["input_ids"][0]
            batch_audio_mask[i, :c_len] = item["audio_mask"][0]
            batch_attention_mask[i, :, :c_len, :c_len] = True
            batch_input_ids[task.batch_size + i, :, :u_len] = item["input_ids"][0, :, -u_len:]
            batch_audio_mask[task.batch_size + i, :u_len] = item["audio_mask"][0, -u_len:]
            batch_attention_mask[task.batch_size + i, :, :u_len, :u_len] = True
            if max_c_len > u_len:
                diag = mx.arange(u_len, max_c_len)
                batch_attention_mask[task.batch_size + i, :, diag, diag] = True

        tokens = mx.full(
            (task.batch_size, self.num_audio_codebook, max(task.target_lens)),
            self.audio_mask_id,
            dtype=mx.int32,
        )
        raw_steps = np.linspace(0.0, 1.0, options.num_step + 1)
        timesteps = options.t_shift * raw_steps / (
            1.0 + (options.t_shift - 1.0) * raw_steps
        )
        schedules: list[list[int]] = []
        for t_len in task.target_lens:
            total_mask = t_len * self.num_audio_codebook
            rem = total_mask
            sched = []
            for step in range(options.num_step):
                num = (
                    rem
                    if step == options.num_step - 1
                    else min(
                        math.ceil(total_mask * (timesteps[step + 1] - timesteps[step])),
                        rem,
                    )
                )
                sched.append(int(num))
                rem -= int(num)
            schedules.append(sched)

        layer_ids = mx.arange(self.num_audio_codebook).reshape(1, -1, 1)

        for step in range(options.num_step):
            batch_logits = self._forward_logits(
                batch_input_ids, batch_audio_mask, batch_attention_mask
            )
            for i in range(task.batch_size):
                k = schedules[i][step]
                if k <= 0:
                    continue
                c_len, t_len = c_lens[i], task.target_lens[i]
                c_logits = batch_logits[i : i + 1, :, c_len - t_len : c_len, :]
                u_logits = batch_logits[task.batch_size + i : task.batch_size + i + 1, :, :t_len, :]
                pred_tokens, scores = self._predict_tokens_with_scoring(c_logits, u_logits, options)
                scores = scores - (layer_ids * options.layer_penalty_factor)
                if options.position_temperature > 0.0:
                    scores = _gumbel_sample(scores, options.position_temperature)
                scores = mx.where(
                    tokens[i : i + 1, :, :t_len] != self.audio_mask_id,
                    -1e9,
                    scores,
                )
                flat_scores = np.asarray(scores).reshape(-1)
                flat_pred = np.asarray(pred_tokens).reshape(-1)
                sample_tokens = np.asarray(tokens[i : i + 1, :, :t_len]).reshape(-1)
                if k >= flat_scores.shape[0]:
                    selected = np.arange(flat_scores.shape[0])
                else:
                    selected = np.argpartition(-flat_scores, k)[:k]
                sample_tokens[selected] = flat_pred[selected]
                updated = sample_tokens.reshape(tokens[i : i + 1, :, :t_len].shape)
                tokens[i : i + 1, :, :t_len] = mx.array(updated)
                batch_input_ids[i : i + 1, :, c_len - t_len : c_len] = mx.array(updated)
                batch_input_ids[task.batch_size + i : task.batch_size + i + 1, :, :t_len] = (
                    mx.array(updated)
                )
        return [np.asarray(tokens[i, :, : task.target_lens[i]]) for i in range(task.batch_size)]

    def _generate_tokens(
        self, task: GenerationTask, options: GenerateOptions
    ) -> list[np.ndarray | list[np.ndarray]]:
        """One token array per short item, a list of chunk arrays per long item."""
        threshold = int(options.audio_chunk_threshold * self.audio_tokenizer.config.frame_rate)
        short_idx, long_idx = task.get_indices(threshold)
        results: list[Any] = [None] * task.batch_size
        for indices, generate in (
            (short_idx, self._generate_iterative),
            (long_idx, self._generate_chunked),
        ):
            if not indices:
                continue
            for index, tokens in zip(indices, generate(task.slice(indices), options)):
                results[index] = tokens
        return results

    def _decode_item(self, tokens: np.ndarray | list[np.ndarray], overlap_ms: float) -> np.ndarray:
        if isinstance(tokens, list):
            return cross_fade_chunks(
                [self._decode_audio_tokens(chunk) for chunk in tokens],
                self.sampling_rate,
                overlap_ms,
            )
        return self._decode_audio_tokens(tokens)

    def _generate_chunked(
        self, task: GenerationTask, options: GenerateOptions
    ) -> list[list[np.ndarray]]:
        all_chunks: list[list[str]] = []
        for i in range(task.batch_size):
            avg_tokens_per_char = task.target_lens[i] / max(len(task.texts[i]), 1)
            text_chunk_len = int(
                options.audio_chunk_duration
                * self.audio_tokenizer.config.frame_rate
                / max(avg_tokens_per_char, 1e-6)
            )
            chunks = chunk_text_punctuation(
                task.texts[i], chunk_len=max(text_chunk_len, 1), min_chunk_len=3
            )
            all_chunks.append(chunks)
        has_ref = [item is not None for item in task.ref_audio_tokens]
        if any(has_ref) and not all(has_ref):
            raise ValueError(
                "Chunked inference requires all items to either have or not have ref_audio."
            )
        max_num_chunks = max(len(chunks) for chunks in all_chunks)
        chunk_results: list[list[np.ndarray]] = [[] for _ in range(task.batch_size)]

        def _run_batch(
            indices: list[int],
            texts: list[str],
            ref_audios: list[Any | None],
            ref_texts: list[str | None],
        ) -> None:
            target_lens = [
                self._estimate_target_tokens(
                    texts[j],
                    ref_texts[j],
                    ref_audios[j].shape[-1] if ref_audios[j] is not None else None,
                    speed=(task.speed[i] if task.speed else 1.0),
                )
                for j, i in enumerate(indices)
            ]
            sub_task = GenerationTask(
                batch_size=len(indices),
                texts=texts,
                target_lens=target_lens,
                ref_texts=ref_texts,
                ref_audio_tokens=ref_audios,
                ref_rms=[task.ref_rms[i] for i in indices],
                instructs=[task.instructs[i] for i in indices],
                speed=[task.speed[i] for i in indices] if task.speed else None,
                languages=[task.languages[i] for i in indices] if task.languages else None,
            )
            gen_tokens = self._generate_iterative(sub_task, options)
            for j, idx in enumerate(indices):
                chunk_results[idx].append(gen_tokens[j])

        if all(has_ref):
            for chunk_idx in range(max_num_chunks):
                indices = [i for i in range(task.batch_size) if chunk_idx < len(all_chunks[i])]
                if not indices:
                    continue
                _run_batch(
                    indices,
                    [all_chunks[i][chunk_idx] for i in indices],
                    [task.ref_audio_tokens[i] for i in indices],
                    [task.ref_texts[i] for i in indices],
                )
        else:
            indices_0 = [i for i in range(task.batch_size) if len(all_chunks[i]) > 0]
            _run_batch(
                indices_0,
                [all_chunks[i][0] for i in indices_0],
                [None] * len(indices_0),
                [None] * len(indices_0),
            )
            first_chunk_map = {idx: chunk_results[idx][0] for idx in indices_0}
            for chunk_idx in range(1, max_num_chunks):
                indices = [i for i in range(task.batch_size) if chunk_idx < len(all_chunks[i])]
                if not indices:
                    continue
                _run_batch(
                    indices,
                    [all_chunks[i][chunk_idx] for i in indices],
                    [first_chunk_map[i] for i in indices],
                    [all_chunks[i][0] for i in indices],
                )
        return chunk_results

    def _build_task(
        self,
        text: str | list[str],
        ref_text: str | list[str] | None,
        ref_audio_tokens: Any | list[Any] | None,
        instruct: str | list[str] | None,
        speed: float | list[float | None] | None,
        duration: float | list[float | None] | None,
        language: str | list[str | None] | None = None,
    ) -> GenerationTask:
        text_list = [text] if isinstance(text, str) else list(text)
        batch_size = len(text_list)
        ref_text_list = self._ensure_list(ref_text, batch_size)
        ref_audio_list = (
            self._ensure_list(ref_audio_tokens, batch_size)
            if ref_audio_tokens is not None
            else [None] * batch_size
        )
        instruct_list = self._ensure_list(instruct, batch_size)
        if isinstance(speed, (int, float)):
            speed_list = [float(speed)] * batch_size
        elif speed is None:
            speed_list = None
        else:
            speed_list = [float(item) if item is not None else None for item in speed]
        if isinstance(duration, (int, float)):
            duration_list = [float(duration)] * batch_size
        elif duration is None:
            duration_list = None
        else:
            duration_list = [float(item) if item is not None else None for item in duration]
        target_lens: list[int] = []
        duration_speeds: list[float] = []
        for i in range(batch_size):
            has_duration = duration_list is not None and duration_list[i] is not None
            current_speed = 1.0 if has_duration else (speed_list[i] if speed_list else 1.0)
            est = self._estimate_target_tokens(
                text_list[i],
                ref_text_list[i],
                ref_audio_list[i].shape[-1] if ref_audio_list[i] is not None else None,
                speed=current_speed,
            )
            if has_duration:
                target_tokens = max(
                    1, int(duration_list[i] * self.audio_tokenizer.config.frame_rate)
                )
                target_lens.append(target_tokens)
                # Chunked generation re-estimates every chunk, so carry the forced
                # duration as a speed ratio (as upstream does).
                duration_speeds.append(est / target_tokens)
            else:
                target_lens.append(est)
                duration_speeds.append(current_speed or 1.0)
        if duration_list is not None:
            speed_list = duration_speeds
        return GenerationTask(
            batch_size=batch_size,
            texts=text_list,
            target_lens=target_lens,
            ref_texts=ref_text_list,
            ref_audio_tokens=ref_audio_list,
            ref_rms=[None] * batch_size,
            instructs=instruct_list,
            speed=speed_list,
            languages=[resolve_language(item) for item in self._ensure_list(language, batch_size)],
        )

    def generate(
        self,
        *,
        text: str | list[str],
        ref_audio: str | tuple[np.ndarray, int] | list[str | tuple[np.ndarray, int]] | None = None,
        ref_text: str | list[str] | None = None,
        instruct: str | list[str] | None = None,
        output_path: str | Path | None = None,
        options: GenerateOptions | None = None,
        speed: float | list[float | None] | None = None,
        duration: float | list[float | None] | None = None,
        preprocess_prompt: bool = True,
        language: str | list[str | None] | None = None,
    ) -> dict[str, Any]:
        options = options or GenerateOptions()
        ref_text_source = "none"
        if ref_audio is not None:
            ref_text_source = "explicit" if ref_text else "asr_fallback"
        if isinstance(text, str) and 0 < options.max_text_tokens_per_segment < len(text):
            chunks = chunk_text_punctuation(
                text, options.max_text_tokens_per_segment, min_chunk_len=3
            )
            if len(chunks) > 1:
                return self._generate_long_form(
                    chunks,
                    ref_audio=ref_audio,
                    ref_text=ref_text,
                    instruct=instruct,
                    output_path=output_path,
                    options=options,
                    speed=speed,
                    duration=duration,
                    preprocess_prompt=preprocess_prompt,
                    ref_text_source=ref_text_source,
                    language=language,
                )
        return self._generate_single(
            text=text,
            ref_audio=ref_audio,
            ref_text=ref_text,
            instruct=instruct,
            output_path=output_path,
            options=options,
            speed=speed,
            duration=duration,
            preprocess_prompt=preprocess_prompt,
            ref_text_source=ref_text_source,
            language=language,
        )

    def _generate_single(
        self,
        *,
        text: str | list[str],
        ref_audio: str | tuple[np.ndarray, int] | list[str | tuple[np.ndarray, int]] | None,
        ref_text: str | list[str] | None,
        instruct: str | list[str] | None,
        output_path: str | Path | None,
        options: GenerateOptions,
        speed: float | list[float | None] | None,
        duration: float | list[float | None] | None,
        preprocess_prompt: bool,
        ref_text_source: str,
        language: str | list[str | None] | None = None,
    ) -> dict[str, Any]:
        if ref_audio is None:
            ref_audio_tokens = None
            ref_rms = None
            ref_text_value = (
                None
                if ref_text is None
                else (ref_text if isinstance(ref_text, str) else ref_text[0])
            )
        else:
            ref_text_source = "explicit" if ref_text else "asr_fallback"
            if isinstance(ref_audio, list):
                ref_audio = ref_audio[0]
            prompt = self.create_voice_clone_prompt(
                ref_audio,
                ref_text if isinstance(ref_text, str) or ref_text is None else ref_text[0],
                preprocess_prompt=preprocess_prompt,
                require_ref_text=options.require_ref_text,
                ref_context_trim_ms=options.ref_context_trim_ms,
            )
            ref_audio_tokens = prompt.ref_audio_tokens
            ref_rms = prompt.ref_rms
            ref_text_value = prompt.ref_text
        task = self._build_task(
            text=text,
            ref_text=ref_text_value if not isinstance(ref_text, list) else ref_text,
            ref_audio_tokens=ref_audio_tokens,
            instruct=instruct,
            speed=speed,
            duration=duration,
            language=language,
        )
        task.ref_rms = [ref_rms] * task.batch_size
        start = time.perf_counter()
        tokens = self._generate_tokens(task, options)
        audios = [
            self._post_process_audio(
                self._decode_item(item, options.segment_overlap_ms),
                options.postprocess_output,
                ref_rms,
            )
            for item in tokens
        ]
        elapsed = time.perf_counter() - start
        audio = (
            audios[0]
            if len(audios) == 1
            else cross_fade_chunks(audios, self.sampling_rate, options.segment_overlap_ms)
        )
        audio = _normalize_audio(audio)
        if output_path is not None:
            save_audio(output_path, audio, self.sampling_rate)
        duration_s = len(audio) / self.sampling_rate if self.sampling_rate else 0.0
        return {
            "audio": audio,
            "sample_rate": self.sampling_rate,
            "output_path": str(output_path) if output_path is not None else "",
            "elapsed_s": round(elapsed, 3),
            "duration_s": round(duration_s, 3),
            "rtf": round(elapsed / duration_s, 4) if duration_s else None,
            "segments": sum(len(item) if isinstance(item, list) else 1 for item in tokens),
            "tokens": tokens,
            "ref_text_source": ref_text_source,
        }

    def _generate_long_form(
        self,
        chunks: list[str],
        *,
        ref_audio: str | tuple[np.ndarray, int] | None,
        ref_text: str | None,
        instruct: str | None,
        output_path: str | Path | None,
        options: GenerateOptions,
        speed: float | list[float | None] | None,
        duration: float | list[float | None] | None,
        preprocess_prompt: bool,
        ref_text_source: str,
        language: str | list[str | None] | None = None,
    ) -> dict[str, Any]:
        outputs: list[np.ndarray] = []
        chunk_durations = (
            _split_duration_by_text_weight(chunks, float(duration))
            if isinstance(duration, (int, float))
            else [duration] * len(chunks)
        )
        start = time.perf_counter()
        for index, chunk in enumerate(chunks):
            result = self._generate_single(
                text=chunk,
                ref_audio=ref_audio,
                ref_text=ref_text,
                instruct=instruct,
                output_path=None,
                options=options,
                speed=speed,
                duration=chunk_durations[index],
                preprocess_prompt=preprocess_prompt,
                ref_text_source=ref_text_source,
                language=language,
            )
            outputs.append(result["audio"])
        elapsed = time.perf_counter() - start
        merged = cross_fade_chunks(outputs, self.sampling_rate, options.segment_overlap_ms)
        merged = _normalize_audio(merged)
        if output_path is not None:
            save_audio(output_path, merged, self.sampling_rate)
        duration_s = len(merged) / self.sampling_rate if self.sampling_rate else 0.0
        return {
            "audio": merged,
            "sample_rate": self.sampling_rate,
            "output_path": str(output_path) if output_path is not None else "",
            "elapsed_s": round(elapsed, 3),
            "duration_s": round(duration_s, 3),
            "rtf": round(elapsed / duration_s, 4) if duration_s else None,
            "segments": len(outputs),
            "tokens": [],
            "ref_text_source": ref_text_source,
        }

    def save_speaker(
        self,
        ref_audio: str,
        output_path: str,
        ref_text: str | None = None,
        *,
        require_ref_text: bool = False,
        ref_context_trim_ms: float = 0.0,
    ) -> dict[str, Any]:
        prompt = self.create_voice_clone_prompt(
            ref_audio,
            ref_text,
            require_ref_text=require_ref_text,
            ref_context_trim_ms=ref_context_trim_ms,
        )
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            output,
            ref_audio_tokens=np.asarray(prompt.ref_audio_tokens),
            ref_text=prompt.ref_text,
            ref_rms=prompt.ref_rms,
            sampling_rate=self.sampling_rate,
        )
        return {
            "output_path": str(output),
            "ref_text": prompt.ref_text,
            "ref_rms": prompt.ref_rms,
            "ref_text_source": "explicit" if ref_text else "asr_fallback",
        }


class OmniVoiceRuntime:
    def __init__(
        self,
        *,
        memory_limit_gb: float | None = None,
        cache_limit_gb: float | None = None,
    ) -> None:
        self._model: OmniVoiceModel | None = None
        self._model_path: Path | None = None
        self._mlx_limits = configure_mlx_runtime(
            memory_limit_gb=memory_limit_gb,
            cache_limit_gb=cache_limit_gb,
        )

    @property
    def model(self) -> OmniVoiceModel | None:
        return self._model

    def unload(self) -> None:
        if self._model is not None:
            self._model.unload()
        self._model = None
        self._model_path = None
        gc.collect()
        _clear_mlx_cache()

    def load(self, model: str | Path) -> OmniVoiceModel:
        model_path = resolve_model_path(str(model))
        if self._model is not None and self._model_path == model_path:
            return self._model
        self.unload()
        self._model = OmniVoiceModel(model_path)
        self._model_path = model_path
        return self._model

    def generate(
        self,
        *,
        model: str | Path | None = None,
        text: str | list[str],
        ref_audio: str | tuple[np.ndarray, int] | list[str | tuple[np.ndarray, int]] | None = None,
        ref_text: str | list[str] | None = None,
        instruct: str | list[str] | None = None,
        output_path: str | Path | None = None,
        options: GenerateOptions | None = None,
        speed: float | list[float | None] | None = None,
        duration: float | list[float | None] | None = None,
        preprocess_prompt: bool = True,
        language: str | list[str | None] | None = None,
    ) -> dict[str, Any]:
        options = options or GenerateOptions()
        if ref_audio is not None and options.require_ref_text and _missing_ref_text(ref_text):
            raise ValueError(
                "OmniVoice voice cloning requires ref_text when require_ref_text is enabled."
            )
        model_obj = self.load(model or "omnivoice_8bit")
        return model_obj.generate(
            text=text,
            ref_audio=ref_audio,
            ref_text=ref_text,
            instruct=instruct,
            output_path=output_path,
            options=options,
            speed=speed,
            duration=duration,
            preprocess_prompt=preprocess_prompt,
            language=language,
        )

    def save_speaker(
        self,
        *,
        model: str | Path | None = None,
        ref_audio: str,
        output_path: str,
        ref_text: str | None = None,
        require_ref_text: bool = False,
        ref_context_trim_ms: float = 0.0,
    ) -> dict[str, Any]:
        if require_ref_text and not str(ref_text or "").strip():
            raise ValueError(
                "OmniVoice voice cloning requires ref_text when require_ref_text is enabled."
            )
        model_obj = self.load(model or "omnivoice_8bit")
        return model_obj.save_speaker(
            ref_audio=ref_audio,
            output_path=output_path,
            ref_text=ref_text,
            require_ref_text=require_ref_text,
            ref_context_trim_ms=ref_context_trim_ms,
        )

    def batch(
        self,
        rows: list[dict[str, Any]],
        *,
        model: str | Path | None = None,
        ref_audio: str | None = None,
        ref_text: str | None = None,
        instruct: str | None = None,
        output_dir: str | Path,
        options: GenerateOptions | None = None,
        combine: bool = False,
        combine_silence_ms: float = 120.0,
        language: str | None = None,
    ) -> dict[str, Any]:
        if not rows:
            raise ValueError("Batch rows are empty.")
        options = options or GenerateOptions()
        for index, row in enumerate(rows, start=1):
            row_text = str(row.get("text") or "").strip()
            row_ref_audio = str(
                row.get("ref_audio") or row.get("reference_audio") or ref_audio or ""
            ).strip()
            row_ref_text = str(row.get("ref_text") or ref_text or "").strip()
            row_instruct = str(row.get("instruct") or instruct or "").strip()
            if not row_text:
                raise ValueError(f"Row {index} missing text.")
            if not row_ref_audio and not row_instruct:
                raise ValueError(f"Row {index} needs ref_audio or instruct.")
            if options.require_ref_text and row_ref_audio and not row_ref_text:
                raise ValueError(
                    f"Row {index} has ref_audio but no ref_text while require_ref_text is enabled."
                )
        model_obj = self.load(model or "omnivoice_8bit")
        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        manifest_rows: list[dict[str, Any]] = []
        wav_paths: list[Path] = []
        start = time.perf_counter()
        generation_elapsed = 0.0
        generated_duration = 0.0
        for index, row in enumerate(rows, start=1):
            row_text = str(row.get("text") or "")
            row_ref_audio = str(
                row.get("ref_audio") or row.get("reference_audio") or ref_audio or ""
            )
            row_ref_text = str(row.get("ref_text") or ref_text or "")
            row_instruct = str(row.get("instruct") or instruct or "")
            row_language = resolve_language(row.get("language") or language)
            if not row_ref_audio and not row_instruct:
                raise ValueError("Each batch row needs ref_audio or instruct.")
            if options.require_ref_text and row_ref_audio and not row_ref_text:
                raise ValueError(
                    f"Row {index} has ref_audio but no ref_text while require_ref_text is enabled."
                )
            output_path = (
                output_root / f"{index:04d}_{_safe_text_id(str(row.get('id') or index))}.wav"
            )
            result = model_obj.generate(
                text=row_text,
                ref_audio=row_ref_audio or None,
                ref_text=row_ref_text or None,
                instruct=row_instruct or None,
                output_path=output_path,
                options=options,
                speed=float(row.get("speed") or options.speed),
                duration=float(row.get("duration")) if row.get("duration") else None,
                language=row_language,
            )
            generation_elapsed += float(result["elapsed_s"] or 0.0)
            generated_duration += float(result["duration_s"] or 0.0)
            wav_paths.append(output_path)
            manifest_rows.append(
                {
                    "index": index,
                    "id": row.get("id", index),
                    "text": row_text,
                    "ref_audio": row_ref_audio,
                    "ref_text": row_ref_text,
                    "ref_text_source": (
                        "explicit"
                        if row_ref_audio and row_ref_text
                        else "asr_fallback"
                        if row_ref_audio
                        else "none"
                    ),
                    "instruct": row_instruct,
                    "language": row_language or "",
                    "output_path": str(output_path),
                    "elapsed_s": result["elapsed_s"],
                    "duration_s": result["duration_s"],
                    "rtf": result["rtf"],
                }
            )
        manifest_path = output_root / "manifest.csv"
        with manifest_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)
        combined_path = None
        if combine and wav_paths:
            merged_audio = []
            sample_rate = None
            for path in wav_paths:
                audio, sr = load_audio(path)
                if sample_rate is None:
                    sample_rate = sr
                if sr != sample_rate:
                    raise ValueError("Sample rate mismatch in batch outputs.")
                merged_audio.append(audio)
            combined = concat_with_silence(merged_audio, sample_rate, combine_silence_ms)
            combined = peak_normalize(combined)
            combined_path = output_root / "combined.wav"
            save_audio(combined_path, combined, sample_rate)
        report = {
            "output_dir": str(output_root),
            "manifest_path": str(manifest_path),
            "combined_path": str(combined_path) if combined_path else None,
            "items": len(rows),
            "elapsed_s": round(time.perf_counter() - start, 3),
            "generation_elapsed_s": round(generation_elapsed, 3),
            "generated_duration_s": round(generated_duration, 3),
            "rtf": round(generation_elapsed / generated_duration, 4)
            if generated_duration > 0
            else None,
        }
        (output_root / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return report
