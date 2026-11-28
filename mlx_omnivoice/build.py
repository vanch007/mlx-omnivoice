from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download


def _resolve_source(source: str) -> Path:
    path = Path(source).expanduser()
    if path.exists():
        return path
    return Path(snapshot_download(source))


def _load_checkpoint(src: Path):
    """Read an OmniVoice checkpoint (official or fine-tuned) straight from safetensors.

    Returns (config.json dict, backbone state without the ``llm.`` prefix, audio head state).
    """
    from safetensors.torch import load_file

    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    files = sorted(path for path in src.glob("*.safetensors") if not path.name.startswith("."))
    if not files:
        raise RuntimeError(f"No safetensors checkpoint in {src}")
    state = {}
    for path in files:
        state.update(load_file(str(path)))
    llm_state = {key[len("llm."):]: value for key, value in state.items() if key.startswith("llm.")}
    audio_state = {key: value for key, value in state.items() if not key.startswith("llm.")}
    expected = {"audio_embeddings.weight", "audio_heads.weight", "codebook_layer_offsets"}
    if not llm_state or set(audio_state) != expected:
        raise RuntimeError(f"Unexpected OmniVoice checkpoint layout in {src}: {sorted(audio_state)}")
    return config, llm_state, audio_state


def build_repaired_model(
    *,
    source: str,
    output_root: str | Path = "models",
    output_name: str = "OmniVoice",
    variant: str = "8bit",
    force: bool = False,
) -> Path:
    src = _resolve_source(source)
    tokenizer_dir = src / "audio_tokenizer"
    output_root = Path(output_root)
    output_dir = output_root / f"{output_name}-{variant}"
    if output_dir.exists() and force:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_config, llm_state, audio_state = _load_checkpoint(src)
    if not tokenizer_dir.exists():
        local = output_root.resolve() / "OmniVoice-tokenizer-source" / "audio_tokenizer"
        if local.exists():
            tokenizer_dir = local

    with tempfile.TemporaryDirectory() as tmpdir:
        backbone_dir = Path(tmpdir) / "backbone_hf"
        backbone_dir.mkdir(parents=True, exist_ok=True)
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            src_file = src / name
            if src_file.exists():
                shutil.copy2(src_file, backbone_dir / name)
        config = dict(model_config["llm_config"])
        config["architectures"] = ["Qwen3ForCausalLM"]
        config["model_type"] = "qwen3"
        config["tie_word_embeddings"] = True
        config_path = backbone_dir / "config.json"
        rope_parameters = config.get("rope_parameters") or {}
        if "rope_theta" not in config and "rope_theta" in rope_parameters:
            config["rope_theta"] = rope_parameters["rope_theta"]
        if "rope_theta" not in config:
            config["rope_theta"] = 1000000
        config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        from safetensors.torch import save_file

        state = {}
        for key, value in llm_state.items():
            state[f"model.{key}"] = value
        if "model.embed_tokens.weight" in state:
            state["lm_head.weight"] = state["model.embed_tokens.weight"].clone()
        save_file(state, backbone_dir / "model.safetensors")
        from mlx_lm import convert

        convert(
            str(backbone_dir),
            str(output_dir / "backbone"),
            quantize=variant == "8bit",
            q_bits=8 if variant == "8bit" else None,
            dtype="bfloat16" if variant == "bf16" else "float16",
            trust_remote_code=False,
        )

    aux = {
        "audio_vocab_size": int(model_config["audio_vocab_size"]),
        "audio_mask_id": int(model_config["audio_mask_id"]),
        "num_audio_codebook": int(model_config["num_audio_codebook"]),
        "audio_codebook_weights": np.asarray(model_config["audio_codebook_weights"], dtype=np.float32),
        "audio_embeddings": audio_state["audio_embeddings.weight"].float().numpy(),
        "audio_heads_weight": audio_state["audio_heads.weight"].float().numpy(),
        "codebook_layer_offsets": audio_state["codebook_layer_offsets"].numpy(),
        "tokenizer_source": str(tokenizer_dir)
        if tokenizer_dir.exists()
        else "eustlb/higgs-audio-v2-tokenizer",
        "source": str(src),
        "variant": variant,
    }
    np.savez(output_dir / "omnivoice_aux.npz", **aux)

    manifest = {
        "status": "candidate",
        "variant": variant,
        "source": str(src),
        "runtime": "mlx_omnivoice",
        "backbone_dir": "backbone",
        "aux_file": "omnivoice_aux.npz",
        "tokenizer_source": str(tokenizer_dir)
        if tokenizer_dir.exists()
        else "eustlb/higgs-audio-v2-tokenizer",
    }
    (output_dir / "omnivoice_quality_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_dir
