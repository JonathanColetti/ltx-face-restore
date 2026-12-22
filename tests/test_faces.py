import hashlib
import io
import os
from pathlib import Path

import numpy as np
import pytest

from ltx_face_restore import faces
from ltx_face_restore.faces import Box, YuNetDetector, ensure_yunet_model


def test_box_geometry() -> None:
    box = Box(x=10, y=20, w=30, h=40)
    assert (box.side, box.area, box.center) == (40, 1200, (25.0, 40.0))


def test_ensure_model_keeps_an_existing_file(tmp_path: Path) -> None:
    model = tmp_path / "yunet.onnx"
    model.write_bytes(b"model")
    assert ensure_yunet_model(model) == model


def test_ensure_model_rejects_a_bad_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("urllib.request.urlopen", lambda *_, **__: io.BytesIO(b"not the model"))
    with pytest.raises(RuntimeError, match="checksum"):
        ensure_yunet_model(tmp_path / "yunet.onnx")
    assert not (tmp_path / "yunet.onnx").exists()


def test_ensure_model_saves_a_verified_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"model bytes"
    monkeypatch.setattr(faces, "YUNET_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr("urllib.request.urlopen", lambda *_, **__: io.BytesIO(payload))
    path = ensure_yunet_model(tmp_path / "cache" / "yunet.onnx")
    assert path.read_bytes() == payload


def test_default_model_path_uses_xdg_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert faces.default_model_path().parent == tmp_path / "ltx-face-restore"


@pytest.mark.skipif("YUNET_MODEL" not in os.environ, reason="set YUNET_MODEL to a YuNet .onnx to run")
def test_yunet_finds_no_face_in_noise() -> None:
    detector = YuNetDetector(Path(os.environ["YUNET_MODEL"]))
    noise = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    assert detector.detect(noise) == []
