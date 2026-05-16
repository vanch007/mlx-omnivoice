from pathlib import Path


def test_no_mlx_audio_imports_remain() -> None:
    root = Path(__file__).resolve().parents[1] / "mlx_omnivoice"
    offenders = []
    for path in root.rglob("*.py"):
        if "mlx_audio" in path.read_text(encoding="utf-8"):
            offenders.append(path)
    assert offenders == []


def test_registry_has_dedicated_variants() -> None:
    from mlx_omnivoice.model_registry import MODEL_REGISTRY

    assert "omnivoice_8bit" in MODEL_REGISTRY
    assert MODEL_REGISTRY["omnivoice_8bit"].status == "candidate"


def test_local_demo_entrypoints_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "mlx_omnivoice" / "api_server.py").exists()
    assert (root / "mlx_omnivoice" / "webui.py").exists()
