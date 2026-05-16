from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: str
    variant: str
    status: str = "candidate"
    notes: str = ""

    def resolve(self) -> Path:
        return Path(self.path).expanduser()


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "omnivoice_8bit": ModelSpec(
        name="OmniVoice 8bit",
        path="models/OmniVoice-8bit",
        variant="8bit",
        status="candidate",
        notes="Dedicated MLX package built from the official OmniVoice checkpoint.",
    ),
    "omnivoice_bf16": ModelSpec(
        name="OmniVoice bf16",
        path="models/OmniVoice-bf16",
        variant="bf16",
        status="experimental",
        notes="Use for parity checks before promoting 8bit as default.",
    ),
}


def iter_model_specs() -> Iterable[ModelSpec]:
    return MODEL_REGISTRY.values()


def resolve_model_path(name_or_path: str) -> Path:
    spec = MODEL_REGISTRY.get(name_or_path)
    if spec is not None:
        return spec.resolve()
    return Path(name_or_path).expanduser()
