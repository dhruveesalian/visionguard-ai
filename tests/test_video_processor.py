"""Tests for video validation, metadata extraction, frame streaming, and path security."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import SAMPLE_VIDEOS_DIR, safe_resolve_within, sanitize_filename
from src.video_processor import (
    ProcessedVideoWriter,
    VideoValidationError,
    compute_resized_dimensions,
    iter_video_frames,
    validate_video_file,
)


def _create_synthetic_video(path: Path, num_frames: int = 12, fps: float = 10.0, size=(320, 240)) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size
    )
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        cv2.rectangle(frame, (20 + i * 10, 60), (60 + i * 10, 140), (200, 200, 200), -1)
        writer.write(frame)
    writer.release()
    return path


def test_validate_rejects_unsupported_and_corrupted_files(tmp_path) -> None:
    bad_ext = tmp_path / "clip.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(VideoValidationError):
        validate_video_file(bad_ext)

    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    with pytest.raises(VideoValidationError):
        validate_video_file(empty_mp4)

    corrupt_mp4 = tmp_path / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"not_a_real_mp4_stream_123456")
    with pytest.raises(VideoValidationError):
        validate_video_file(corrupt_mp4)


def test_validate_rejects_oversized_file(tmp_path) -> None:
    vid = _create_synthetic_video(tmp_path / "small.avi", num_frames=5)
    with pytest.raises(VideoValidationError):
        validate_video_file(vid, max_size_bytes=100)


def test_validate_sample_video_metadata() -> None:
    sample_path = SAMPLE_VIDEOS_DIR / "pedestrians_sample.avi"
    meta = validate_video_file(sample_path)
    assert meta.width == 768
    assert meta.height == 576
    assert meta.fps == pytest.approx(10.0, rel=0.05)
    assert meta.total_frames > 100
    assert meta.duration > 10.0


def test_iter_video_frames_interval_and_resize(tmp_path) -> None:
    vid = _create_synthetic_video(tmp_path / "seq.avi", num_frames=10, fps=10.0, size=(640, 480))
    packets = list(iter_video_frames(vid, frame_interval=2, max_width=320, max_height=240))
    assert len(packets) == 5
    assert [p.frame_index for p in packets] == [0, 2, 4, 6, 8]
    assert packets[2].timestamp == pytest.approx(0.4, abs=1e-3)
    assert packets[0].frame.shape[:2] == (240, 320)


def test_compute_resized_dimensions_preserves_aspect_and_even() -> None:
    w, h = compute_resized_dimensions(768, 576, max_width=960, max_height=540)
    assert (w, h) == (720, 540)
    assert w % 2 == 0 and h % 2 == 0


def test_processed_video_writer_writes_readable_output(tmp_path) -> None:
    writer = ProcessedVideoWriter(tmp_path / "out_clip", fps=10.0, frame_size=(320, 240))
    for _ in range(5):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    out_path = writer.close()
    assert out_path is not None and out_path.exists()
    cap = cv2.VideoCapture(str(out_path))
    ok, _ = cap.read()
    cap.release()
    assert ok


def test_path_traversal_protection(tmp_path) -> None:
    assert sanitize_filename("../../evil/my video?.mp4") == "my_video_.mp4"
    with pytest.raises(ValueError):
        safe_resolve_within(tmp_path, "../outside.txt")
