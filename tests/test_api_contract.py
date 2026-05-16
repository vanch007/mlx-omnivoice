from __future__ import annotations

from typing import Any

import pytest

fastapi_testclient = pytest.importorskip("fastapi.testclient")
TestClient = fastapi_testclient.TestClient


class FakeRuntime:
    def generate(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "output_path": str(kwargs["output_path"]),
            "ref_text_source": "explicit",
            "sample_rate": 22050,
        }

    def batch(self, rows: list[dict[str, Any]], **_kwargs: Any) -> dict[str, Any]:
        return {"items": len(rows), "manifest_path": "manifest.csv"}

    def save_speaker(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "output_path": str(kwargs["output_path"]),
            "ref_text": kwargs.get("ref_text") or "",
            "ref_text_source": "explicit",
        }

    def unload(self) -> None:
        return None


def test_api_generate_batch_speaker_and_unload(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlx_omnivoice import api_server

    monkeypatch.setattr(api_server, "runtime", FakeRuntime())
    client = TestClient(api_server.create_app())

    generate = client.post(
        "/generate",
        json={
            "text": "你好",
            "output_path": "out.wav",
            "ref_audio": "ref.wav",
            "ref_text": "参考文本",
            "require_ref_text": True,
        },
    )
    assert generate.status_code == 200
    assert generate.json()["ref_text_source"] == "explicit"

    batch = client.post("/batch", json={"rows": [{"text": "你好"}], "output_dir": "out"})
    assert batch.status_code == 200
    assert batch.json()["items"] == 1

    speaker = client.post(
        "/speaker",
        json={
            "ref_audio": "ref.wav",
            "ref_text": "参考文本",
            "output_path": "speaker.npz",
            "require_ref_text": True,
        },
    )
    assert speaker.status_code == 200
    assert speaker.json()["output_path"] == "speaker.npz"

    unload = client.post("/unload")
    assert unload.status_code == 200
    assert unload.json()["status"] == "unloaded"
