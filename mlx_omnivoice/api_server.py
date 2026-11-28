from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .runtime import GenerateOptions, OmniVoiceRuntime

runtime = OmniVoiceRuntime()


class GenerateRequest(BaseModel):
    text: str = ""
    output_path: str = "outputs/api/output.wav"
    model: str = "omnivoice_8bit"
    ref_audio: str | None = None
    ref_text: str | None = None
    instruct: str | None = None
    language: str | None = None
    num_step: int = 32
    guidance_scale: float = 2.0
    class_temperature: float = 0.0
    position_temperature: float = 0.0
    speed: float = 1.0
    duration: float | None = None
    max_text_tokens_per_segment: int = 160
    segment_overlap_ms: float = 35.0
    prepend_ref_text: bool = True
    require_ref_text: bool = False
    ref_context_trim_ms: float = 0.0


class BatchRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(default_factory=list)
    output_dir: str = "outputs/api_batch"
    model: str = "omnivoice_8bit"
    ref_audio: str | None = None
    ref_text: str | None = None
    instruct: str | None = None
    language: str | None = None
    combine: bool = True
    combine_silence_ms: float = 120.0
    options: GenerateRequest | None = None


class SpeakerRequest(BaseModel):
    model: str = "omnivoice_8bit"
    ref_audio: str
    ref_text: str | None = None
    output_path: str = "outputs/api/speaker.npz"
    require_ref_text: bool = False
    ref_context_trim_ms: float = 0.0


def create_app():
    from fastapi import FastAPI

    app = FastAPI(title="MLX OmniVoice API")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/generate")
    def generate(req: GenerateRequest) -> dict[str, Any]:
        if not req.text.strip():
            raise ValueError("text is required")
        options = GenerateOptions(
            num_step=req.num_step,
            guidance_scale=req.guidance_scale,
            class_temperature=req.class_temperature,
            position_temperature=req.position_temperature,
            speed=req.speed,
            duration=req.duration,
            max_text_tokens_per_segment=req.max_text_tokens_per_segment,
            segment_overlap_ms=req.segment_overlap_ms,
            prepend_ref_text=req.prepend_ref_text,
            require_ref_text=req.require_ref_text,
            ref_context_trim_ms=req.ref_context_trim_ms,
        )
        output_path = Path(req.output_path)
        return runtime.generate(
            model=req.model,
            text=req.text,
            ref_audio=req.ref_audio,
            ref_text=req.ref_text,
            instruct=req.instruct,
            language=req.language,
            output_path=output_path,
            options=options,
        )

    @app.post("/batch")
    def batch(req: BatchRequest) -> dict[str, Any]:
        source = req.options or GenerateRequest(text="")
        options = GenerateOptions(
            num_step=source.num_step,
            guidance_scale=source.guidance_scale,
            class_temperature=source.class_temperature,
            position_temperature=source.position_temperature,
            speed=source.speed,
            duration=source.duration,
            max_text_tokens_per_segment=source.max_text_tokens_per_segment,
            segment_overlap_ms=source.segment_overlap_ms,
            prepend_ref_text=source.prepend_ref_text,
            require_ref_text=source.require_ref_text,
            ref_context_trim_ms=source.ref_context_trim_ms,
        )
        return runtime.batch(
            req.rows,
            model=req.model,
            ref_audio=req.ref_audio,
            ref_text=req.ref_text,
            instruct=req.instruct,
            language=req.language,
            output_dir=req.output_dir,
            options=options,
            combine=req.combine,
            combine_silence_ms=req.combine_silence_ms,
        )

    @app.post("/speaker")
    def speaker(req: SpeakerRequest) -> dict[str, Any]:
        return runtime.save_speaker(
            model=req.model,
            ref_audio=req.ref_audio,
            ref_text=req.ref_text,
            output_path=req.output_path,
            require_ref_text=req.require_ref_text,
            ref_context_trim_ms=req.ref_context_trim_ms,
        )

    @app.post("/unload")
    def unload() -> dict[str, str]:
        runtime.unload()
        return {"status": "unloaded"}

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run("mlx_omnivoice.api_server:app", host="127.0.0.1", port=7862)


if __name__ == "__main__":
    main()
