import hashlib
import io
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from ltx_face_restore import faces
from ltx_face_restore.faces import YuNetDetector, ensure_yunet_model


class FakeYuNet:
    """Stands in for cv2.FaceDetectorYN: returns one face, in the coordinates of the frame it was given."""

    def __init__(self) -> None:
        self.input_size: tuple[int, int] | None = None

    def setInputSize(self, size: tuple[int, int]) -> None:  # noqa: N802 (OpenCV's name)
        self.input_size = size

    def detect(self, frame: np.ndarray) -> tuple[int, np.ndarray]:
        assert self.input_size == (frame.shape[1], frame.shape[0])
        row = np.zeros((1, 15), dtype=np.float32)
        row[0, :4] = (100, 50, 40, 60)  # x, y, w, h in the downscaled frame
        row[0, 14] = 0.9
        return 1, row


def test_yunet_detects_on_a_smaller_frame_and_scales_boxes_back(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeYuNet()
    monkeypatch.setattr(cv2.FaceDetectorYN, "create", lambda *_: fake)
    detector = YuNetDetector(Path("unused.onnx"), max_side=640)

    boxes = detector.detect(np.zeros((720, 1280, 3), dtype=np.uint8))

    assert fake.input_size == (640, 360)  # the 1280 px frame was halved before detection
    assert [(b.x, b.y, b.w, b.h) for b in boxes] == [(200, 100, 80, 120)]
    assert boxes[0].score == pytest.approx(0.9)


def test_yunet_returns_no_boxes_when_it_finds_no_face(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeYuNet()
    monkeypatch.setattr(fake, "detect", lambda _frame: (0, None))
    monkeypatch.setattr(cv2.FaceDetectorYN, "create", lambda *_: fake)
    assert YuNetDetector(Path("unused.onnx")).detect(np.zeros((360, 640, 3), dtype=np.uint8)) == []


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
