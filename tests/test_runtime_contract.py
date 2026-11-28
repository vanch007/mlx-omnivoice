from __future__ import annotations

import pytest


def test_generate_require_ref_text_fails_before_model_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlx_omnivoice.runtime import GenerateOptions, OmniVoiceRuntime

    runtime = OmniVoiceRuntime()

    def fail_load(*_args, **_kwargs):
        raise AssertionError("model should not load before strict ref_text validation")

    monkeypatch.setattr(runtime, "load", fail_load)
    with pytest.raises(ValueError, match="requires ref_text"):
        runtime.generate(
            model="omnivoice_8bit",
            text="你好",
            ref_audio="ref.wav",
            ref_text=None,
            output_path=None,
            options=GenerateOptions(require_ref_text=True),
        )


def test_save_speaker_require_ref_text_fails_before_model_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlx_omnivoice.runtime import OmniVoiceRuntime

    runtime = OmniVoiceRuntime()

    def fail_load(*_args, **_kwargs):
        raise AssertionError("model should not load before strict ref_text validation")

    monkeypatch.setattr(runtime, "load", fail_load)
    with pytest.raises(ValueError, match="requires ref_text"):
        runtime.save_speaker(
            model="omnivoice_8bit",
            ref_audio="ref.wav",
            ref_text=None,
            output_path="speaker.npz",
            require_ref_text=True,
        )


def test_batch_prevalidates_rows_before_model_load(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlx_omnivoice.runtime import GenerateOptions, OmniVoiceRuntime

    runtime = OmniVoiceRuntime()

    def fail_load(*_args, **_kwargs):
        raise AssertionError("model should not load before batch validation")

    monkeypatch.setattr(runtime, "load", fail_load)
    with pytest.raises(ValueError, match="Row 1 has ref_audio but no ref_text"):
        runtime.batch(
            [{"id": "a", "text": "你好", "ref_audio": "ref.wav"}],
            output_dir="out",
            options=GenerateOptions(require_ref_text=True),
        )


def test_voice_clone_prompt_cache_key_includes_audio_text_and_preprocess_flag() -> None:
    from mlx_omnivoice.runtime import OmniVoiceModel

    model = OmniVoiceModel.__new__(OmniVoiceModel)

    assert model._prompt_cache_key("ref.wav", "参考文本", True, False, 0.0) == (
        "ref.wav",
        "参考文本",
        True,
        False,
        0.0,
    )
    assert model._prompt_cache_key("ref.wav", "参考文本", False, False, 0.0) != model._prompt_cache_key(
        "ref.wav", "参考文本", True, False, 0.0
    )
    assert model._prompt_cache_key("ref.wav", "参考文本", True, False, 120.0) != model._prompt_cache_key(
        "ref.wav", "参考文本", True, False, 0.0
    )


def test_voice_clone_prompt_trims_configured_reference_context_before_encoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    import torch
    from types import SimpleNamespace

    import mlx_omnivoice.runtime as runtime_module
    from mlx_omnivoice.runtime import OmniVoiceModel

    model = OmniVoiceModel.__new__(OmniVoiceModel)
    model.sampling_rate = 10
    model._prompt_cache = {}
    model._asr_pipe = None
    captured: dict[str, int] = {}

    class FakeAudioTokenizer:
        device = "cpu"
        config = SimpleNamespace(hop_length=1)

        def encode(self, tensor: torch.Tensor) -> SimpleNamespace:
            captured["samples"] = int(tensor.shape[-1])
            return SimpleNamespace(audio_codes=torch.zeros((1, 8, 1), dtype=torch.int32))

    model.audio_tokenizer = FakeAudioTokenizer()

    monkeypatch.setattr(
        runtime_module,
        "load_audio",
        lambda _path: (np.arange(10, dtype=np.float32), 10),
    )

    prompt = model.create_voice_clone_prompt(
        "ref.wav",
        "参考文本",
        preprocess_prompt=False,
        require_ref_text=True,
        ref_context_trim_ms=200.0,
    )

    assert captured["samples"] == 6
    assert prompt.ref_text == "参考文本"


def test_m3max_memory_profile_scales_cache_for_large_unified_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlx_omnivoice.performance import resolve_mlx_memory_limits

    for key in (
        "MLX_OMNIVOICE_MEMORY_LIMIT_GB",
        "MLX_TTS_MEMORY_LIMIT_GB",
        "MLX_MEMORY_LIMIT_GB",
        "MLX_OMNIVOICE_CACHE_LIMIT_GB",
        "MLX_TTS_CACHE_LIMIT_GB",
        "MLX_CACHE_LIMIT_GB",
    ):
        monkeypatch.delenv(key, raising=False)

    limits = resolve_mlx_memory_limits(total_memory_bytes=128 * 1024**3)

    assert limits.memory_limit_gb == 96.0
    assert limits.cache_limit_gb == 32.0
    assert limits.source == "auto"


def test_generate_options_default_to_content_fidelity_profile() -> None:
    from mlx_omnivoice.runtime import GenerateOptions

    options = GenerateOptions()

    assert options.num_step == 32
    assert options.position_temperature == 0.0


def test_long_form_duration_is_split_across_chunks() -> None:
    from mlx_omnivoice.runtime import _split_duration_by_text_weight

    chunks = ["The first sentence is a little longer.", "Short end."]
    durations = _split_duration_by_text_weight(chunks, 16.0)

    assert len(durations) == 2
    assert sum(value for value in durations if value is not None) == pytest.approx(16.0)
    assert durations[0] is not None and durations[0] > durations[1]
    assert all(value is not None and value > 0 for value in durations)


def test_cli_exposes_strict_speaker_and_batch_controls() -> None:
    from mlx_omnivoice.cli import _build_parser

    parser = _build_parser()
    speaker = parser.parse_args(
        [
            "speaker",
            "--ref-audio",
            "ref.wav",
            "--ref-text",
            "参考文本",
            "--output",
            "speaker.npz",
            "--require-ref-text",
            "--ref-context-trim-ms",
            "120",
        ]
    )
    assert speaker.command == "speaker"
    assert speaker.require_ref_text is True
    assert speaker.ref_context_trim_ms == 120.0

    batch = parser.parse_args(
        [
            "batch",
            "--input",
            "in.csv",
            "--output-dir",
            "out",
            "--require-ref-text",
            "--ref-context-trim-ms",
            "120",
            "--combine",
        ]
    )
    assert batch.command == "batch"
    assert batch.require_ref_text is True
    assert batch.ref_context_trim_ms == 120.0
    assert batch.combine is True
    assert batch.num_step == 32
    assert batch.position_temperature == 0.0

    generate = parser.parse_args(
        [
            "generate",
            "--text",
            "你好",
            "--output",
            "out.wav",
            "--ref-context-trim-ms",
            "120",
        ]
    )
    assert generate.command == "generate"
    assert generate.num_step == 32
    assert generate.position_temperature == 0.0
    assert generate.ref_context_trim_ms == 120.0


def test_cli_load_rows_accepts_json_array_manifest(tmp_path) -> None:
    from mlx_omnivoice.cli import _load_rows

    manifest = tmp_path / "batch.json"
    manifest.write_text(
        '[{"id":"0001","speaker":"逗哏","text":"目标文本","ref_text":"参考文本"}]',
        encoding="utf-8",
    )

    assert _load_rows(manifest) == [
        {"id": "0001", "speaker": "逗哏", "text": "目标文本", "ref_text": "参考文本"}
    ]


def test_language_resolves_names_and_codes() -> None:
    from mlx_omnivoice.language import resolve_language

    assert resolve_language("Vietnamese") == "vi"
    assert resolve_language(" EN ") == "en"
    assert resolve_language("yue") == "yue"
    for unset in (None, "", "None", "auto", "mixed"):
        assert resolve_language(unset) is None
    with pytest.warns(UserWarning):
        assert resolve_language("zh_sichuan") is None


def test_build_task_carries_one_language_per_item() -> None:
    from types import SimpleNamespace

    from mlx_omnivoice.duration import RuleDurationEstimator
    from mlx_omnivoice.runtime import OmniVoiceModel

    model = OmniVoiceModel.__new__(OmniVoiceModel)
    model.duration_estimator = RuleDurationEstimator()
    model.audio_tokenizer = SimpleNamespace(config=SimpleNamespace(frame_rate=25))

    task = model._build_task(["xin chào", "hello"], None, None, None, None, None, language="vietnamese")
    assert task.languages == ["vi", "vi"]
    assert model._build_task("hello", None, None, None, None, None).languages == [None]


def test_cli_exposes_language() -> None:
    from mlx_omnivoice.cli import _build_parser

    for argv in (
        ["generate", "--text", "a", "--output", "a.wav", "--language", "vi"],
        ["batch", "--input", "a.csv", "--output-dir", "out", "--language", "vi"],
    ):
        assert _build_parser().parse_args(argv).language == "vi"


def _stub_model():
    from types import SimpleNamespace

    from mlx_omnivoice.duration import RuleDurationEstimator
    from mlx_omnivoice.runtime import OmniVoiceModel

    model = OmniVoiceModel.__new__(OmniVoiceModel)
    model.duration_estimator = RuleDurationEstimator()
    model.audio_tokenizer = SimpleNamespace(config=SimpleNamespace(frame_rate=25))
    return model


def test_only_items_over_the_duration_threshold_are_chunked() -> None:
    from mlx_omnivoice.runtime import GenerateOptions

    model = _stub_model()
    model._generate_iterative = lambda task, options: [f"short:{t}" for t in task.texts]
    model._generate_chunked = lambda task, options: [[f"long:{t}"] for t in task.texts]
    task = model._build_task(["a b.", "c d."], None, None, None, None, [10.0, 31.0])

    assert model._generate_tokens(task, GenerateOptions()) == ["short:a b.", ["long:c d."]]


def test_forced_duration_becomes_a_speed_ratio_for_chunking() -> None:
    model = _stub_model()
    text = "This sentence is long enough to estimate. " * 4
    estimate = model._build_task(text, None, None, None, None, None).target_lens[0]
    task = model._build_task(text, None, None, None, None, 40.0)

    assert task.target_lens == [1000]
    assert task.speed == [pytest.approx(estimate / 1000)]


def test_character_pre_split_is_off_by_default() -> None:
    from mlx_omnivoice.cli import _build_parser
    from mlx_omnivoice.runtime import GenerateOptions

    assert GenerateOptions().max_text_tokens_per_segment == 0
    args = _build_parser().parse_args(["generate", "--text", "a", "--output", "a.wav"])
    assert args.max_text_tokens_per_segment == 0


def test_duration_estimate_follows_upstream_formula() -> None:
    from mlx_omnivoice.duration import RuleDurationEstimator

    estimator = RuleDurationEstimator()
    ref = "Nice to meet you."
    unit = 25 / estimator.calculate_total_weight(ref)
    long_text = "a" * 400
    # Linear in the text weight above the threshold ...
    assert estimator.estimate_duration(long_text, ref, 25.0) == pytest.approx(400 * unit)
    # ... and boosted towards it (cube root) below.
    assert estimator.estimate_duration("aaaa", ref, 25.0) == pytest.approx(50 * (4 * unit / 50) ** (1 / 3))
