from __future__ import annotations

from pathlib import Path

from .runtime import GenerateOptions, OmniVoiceRuntime

runtime = OmniVoiceRuntime()


def _generate(
    text: str,
    ref_audio: str | None,
    ref_text: str,
    instruct: str,
    output_name: str,
    num_step: int,
    guidance_scale: float,
    class_temperature: float,
    position_temperature: float,
    duration: float | None,
    require_ref_text: bool,
    language: str,
) -> tuple[str, str]:
    output_path = Path("outputs/webui") / (output_name.strip() or "omnivoice.wav")
    options = GenerateOptions(
        num_step=int(num_step),
        guidance_scale=float(guidance_scale),
        class_temperature=float(class_temperature),
        position_temperature=float(position_temperature),
        duration=float(duration) if duration else None,
        require_ref_text=bool(require_ref_text),
    )
    result = runtime.generate(
        model="omnivoice_8bit",
        text=text,
        ref_audio=ref_audio or None,
        ref_text=ref_text or None,
        instruct=instruct or None,
        language=language or None,
        output_path=output_path,
        options=options,
    )
    return str(output_path), str(result)


def main() -> None:
    import gradio as gr

    with gr.Blocks(title="MLX OmniVoice") as demo:
        gr.Markdown("# MLX OmniVoice")
        with gr.Row():
            with gr.Column():
                text = gr.Textbox(label="Text", lines=6)
                ref_audio = gr.Audio(label="Reference audio", type="filepath")
                ref_text = gr.Textbox(label="Reference text")
                instruct = gr.Textbox(label="Instruct / voice design")
                language = gr.Textbox(label="Language (code or name, empty = auto)")
                output_name = gr.Textbox(label="Output name", value="omnivoice.wav")
            with gr.Column():
                num_step = gr.Slider(4, 48, value=24, step=1, label="num_step")
                guidance_scale = gr.Slider(0.1, 6.0, value=2.0, step=0.1, label="guidance_scale")
                class_temperature = gr.Slider(0.0, 2.0, value=0.0, step=0.05, label="class_temperature")
                position_temperature = gr.Slider(0.0, 8.0, value=5.0, step=0.1, label="position_temperature")
                duration = gr.Number(label="Duration seconds", value=None)
                require_ref_text = gr.Checkbox(label="Require exact ref_text", value=False)
                button = gr.Button("Generate")
                audio = gr.Audio(label="Output", type="filepath")
                info = gr.Textbox(label="Result", lines=8)
        button.click(
            _generate,
            inputs=[
                text,
                ref_audio,
                ref_text,
                instruct,
                output_name,
                num_step,
                guidance_scale,
                class_temperature,
                position_temperature,
                duration,
                require_ref_text,
                language,
            ],
            outputs=[audio, info],
        )
    demo.queue().launch(server_name="127.0.0.1", server_port=7863)


if __name__ == "__main__":
    main()
