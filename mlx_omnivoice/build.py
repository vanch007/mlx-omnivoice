from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download


def _resolve_source(source: str) -> Path:
    path = Path(source).expanduser()
    if path.exists():
        return path
    return Path(snapshot_download(source))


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

    original_repo = Path("/Users/vanch/OmniVoice")
    if original_repo.exists():
        sys.path.insert(0, str(original_repo))
    from omnivoice.models.omnivoice import OmniVoice

    model = OmniVoice.from_pretrained(str(src), train=True)
    if not hasattr(model, "llm"):
        raise RuntimeError("Source checkpoint does not expose an llm submodule.")

    with tempfile.TemporaryDirectory() as tmpdir:
        backbone_dir = Path(tmpdir) / "backbone_hf"
        backbone_dir.mkdir(parents=True, exist_ok=True)
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            src_file = src / name
            if src_file.exists():
                shutil.copy2(src_file, backbone_dir / name)
        config = model.config.llm_config.to_dict()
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
        for key, value in model.llm.state_dict().items():
            state[f"model.{key}"] = value.detach().cpu()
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
        "audio_vocab_size": int(model.config.audio_vocab_size),
        "audio_mask_id": int(model.config.audio_mask_id),
        "num_audio_codebook": int(model.config.num_audio_codebook),
        "audio_codebook_weights": np.asarray(model.config.audio_codebook_weights, dtype=np.float32),
        "audio_embeddings": model.audio_embeddings.weight.detach().cpu().numpy(),
        "audio_heads_weight": model.audio_heads.weight.detach().cpu().numpy(),
        "codebook_layer_offsets": model.codebook_layer_offsets.detach().cpu().numpy(),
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
