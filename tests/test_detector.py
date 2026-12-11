"""Tests for YOLO deep learning object detection module (src/detector.py)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.config import SAMPLE_VIDEOS_DIR
from src.detector import (
    DetectionItem,
    ModelLoadError,
    ObjectDetector,
    draw_detections,
    resolve_compute_device,
)


def test_resolve_compute_device_cpu_fallback() -> None:
    assert resolve_compute_device("cpu") == "cpu"
    resolved = resolve_compute_device("auto")
    assert resolved in {"cpu", "cuda"}


def test_model_load_error_on_invalid_file(tmp_path) -> None:
    bad_model = tmp_path / "corrupt_weights.pt"
    bad_model.write_text("not a pytorch checkpoint", encoding="utf-8")
    detector = ObjectDetector(model_path=bad_model, device="cpu")
    with pytest.raises(ModelLoadError):
        detector.load_model()


def test_real_yolo_detection_on_sample_video_frame() -> None:
    sample_path = SAMPLE_VIDEOS_DIR / "pedestrians_sample.avi"
    assert sample_path.exists(), "Sample pedestrian video must exist in assets/sample_videos"

    cap = cv2.VideoCapture(str(sample_path))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None

    detector = ObjectDetector(confidence_threshold=0.35, target_classes=["person"])
    detections = detector.detect(frame)

    assert len(detections) >= 1
    for item in detections:
        assert isinstance(item, DetectionItem)
        assert item.class_name == "person"
        assert 0.35 <= item.confidence <= 1.0
        assert item.x1 < item.x2
        assert item.y1 < item.y2

    original_copy = frame.copy()
    annotated = draw_detections(frame, detections)
    assert annotated.shape == frame.shape
    assert np.array_equal(frame, original_copy), "draw_detections must not mutate input frame"


def test_detect_rejects_empty_frame() -> None:
    detector = ObjectDetector()
    with pytest.raises(ValueError):
        detector.detect(np.empty((0, 0, 3), dtype=np.uint8))
