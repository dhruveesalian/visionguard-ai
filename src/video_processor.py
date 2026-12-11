"""Video input validation, metadata extraction, frame-by-frame streaming, and output writing."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Optional, Tuple

import cv2
import numpy as np

from src.config import app_settings

logger = logging.getLogger(__name__)


class VideoValidationError(ValueError):
    """Raised when an uploaded or referenced video fails format, size, or integrity checks."""


@dataclass(slots=True)
class VideoMetadata:
    """Extracted metadata for a validated video file."""

    filename: str
    file_path: str
    file_size_bytes: int
    width: int
    height: int
    fps: float
    total_frames: int
    duration: float
    codec: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "file_path": self.file_path,
            "file_size_bytes": self.file_size_bytes,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "total_frames": self.total_frames,
            "duration": round(self.duration, 3),
            "codec": self.codec,
        }


@dataclass(slots=True)
class FramePacket:
    """Single decoded video frame yielded lazily during stream processing."""

    frame_index: int
    processed_index: int
    timestamp: float
    frame: np.ndarray


def _decode_fourcc(fourcc_int: int) -> str:
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    cleaned = "".join(c if 32 <= ord(c) <= 126 else "?" for c in chars)
    return cleaned.strip() or "unknown"


def compute_resized_dimensions(
    src_width: int,
    src_height: int,
    max_width: int = 960,
    max_height: int = 540,
) -> Tuple[int, int]:
    """Compute aspect-preserving even pixel dimensions fitting within (max_width, max_height)."""
    if src_width <= 0 or src_height <= 0:
        raise ValueError("Source dimensions must be positive.")

    scale = min(max_width / src_width, max_height / src_height, 1.0)
    new_w = max(2, int(round(src_width * scale)))
    new_h = max(2, int(round(src_height * scale)))
    # Ensure even dimensions for video encoders
    new_w -= new_w % 2
    new_h -= new_h % 2
    return (max(2, new_w), max(2, new_h))


def validate_video_file(
    video_path: str | Path,
    max_size_bytes: Optional[int] = None,
    allowed_extensions: Optional[Tuple[str, ...]] = None,
) -> VideoMetadata:
    """Validate file existence, extension, size limit, and decodable video frames."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise VideoValidationError(f"Video file does not exist: {path}")

    exts = allowed_extensions or app_settings.allowed_video_extensions
    if path.suffix.lower() not in exts:
        raise VideoValidationError(
            f"Unsupported video format '{path.suffix}'. Allowed formats: {', '.join(exts)}."
        )

    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise VideoValidationError("Uploaded video file is empty (0 bytes).")

    limit = max_size_bytes if max_size_bytes is not None else app_settings.max_upload_size_bytes
    if size_bytes > limit:
        max_mb = limit / (1024 * 1024)
        raise VideoValidationError(
            f"Video size ({size_bytes / (1024 * 1024):.1f} MB) exceeds limit ({max_mb:.0f} MB)."
        )

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoValidationError("Unable to open video stream; file may be corrupted.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)

        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            raise VideoValidationError("Video contains no decodable frames; file may be corrupted.")

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        if fps <= 0.0 or fps > 240.0:
            fps = 25.0

        # If container header omits frame count, compute duration cautiously
        if total_frames <= 0:
            count = 1
            while True:
                ret, _ = cap.read()
                if not ret:
                    break
                count += 1
            total_frames = count

        duration = total_frames / fps if fps > 0 else 0.0

        return VideoMetadata(
            filename=path.name,
            file_path=str(path.resolve()),
            file_size_bytes=size_bytes,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration=duration,
            codec=_decode_fourcc(fourcc_int),
        )
    finally:
        cap.release()


def iter_video_frames(
    video_path: str | Path,
    frame_interval: int = 1,
    max_width: int = 960,
    max_height: int = 540,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Generator[FramePacket, None, None]:
    """Stream video frames lazily without loading the full video into RAM."""
    interval = max(1, int(frame_interval))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoValidationError(f"Could not open video for frame extraction: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0.0 or fps > 240.0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        frame_idx = 0
        processed_idx = 0
        target_dims: Optional[Tuple[int, int]] = None

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if frame_idx % interval == 0:
                if target_dims is None:
                    src_h, src_w = frame.shape[:2]
                    target_dims = compute_resized_dimensions(src_w, src_h, max_width, max_height)
                if (frame.shape[1], frame.shape[0]) != target_dims:
                    frame = cv2.resize(frame, target_dims, interpolation=cv2.INTER_AREA)

                timestamp = frame_idx / fps
                yield FramePacket(
                    frame_index=frame_idx,
                    processed_index=processed_idx,
                    timestamp=timestamp,
                    frame=frame,
                )
                processed_idx += 1

            frame_idx += 1
            if progress_callback and total_frames > 0 and (frame_idx % 5 == 0 or frame_idx == total_frames):
                progress_callback(min(frame_idx, total_frames), total_frames)
    finally:
        cap.release()


class ProcessedVideoWriter:
    """Safe wrapper around cv2.VideoWriter with browser-friendly codec fallback."""

    def __init__(self, output_stem: Path, fps: float, frame_size: Tuple[int, int]) -> None:
        self.output_stem = Path(output_stem)
        self.output_stem.parent.mkdir(parents=True, exist_ok=True)
        self.fps = max(1.0, float(fps))
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        self._writer: Optional[cv2.VideoWriter] = None
        self.output_path: Optional[Path] = None

        # Prefer browser-playable VP8 WebM first on Windows/Linux without external OpenH264 DLL, then mp4v / MJPG
        candidates = [
            (".webm", "VP80"),
            (".mp4", "mp4v"),
            (".mp4", "avc1"),
            (".avi", "MJPG"),
        ]
        for ext, codec in candidates:
            candidate_path = self.output_stem.with_suffix(ext)
            writer = cv2.VideoWriter(
                str(candidate_path),
                cv2.VideoWriter_fourcc(*codec),
                self.fps,
                self.frame_size,
            )
            if writer.isOpened():
                self._writer = writer
                self.output_path = candidate_path
                logger.info("Opened video writer: %s (codec=%s, fps=%.2f)", candidate_path, codec, self.fps)
                break
            writer.release()

        if self._writer is None or self.output_path is None:
            raise RuntimeError("Failed to initialize any OpenCV VideoWriter codec.")

    def write(self, frame: np.ndarray) -> None:
        if self._writer is None:
            raise RuntimeError("ProcessedVideoWriter is already closed.")
        if (frame.shape[1], frame.shape[0]) != self.frame_size:
            frame = cv2.resize(frame, self.frame_size)
        self._writer.write(frame)

    def close(self) -> Optional[Path]:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        return self.output_path


def cleanup_stale_files(directory: Path, max_age_hours: float = 24.0) -> int:
    """Remove stale temporary files older than max_age_hours; preserves .gitkeep."""
    if not directory.exists():
        return 0
    cutoff = time.time() - (max_age_hours * 3600.0)
    removed = 0
    for item in directory.iterdir():
        if item.name == ".gitkeep" or not item.is_file():
            continue
        try:
            if item.stat().st_mtime < cutoff:
                item.unlink()
                removed += 1
        except OSError:
            logger.warning("Could not remove stale temporary file: %s", item)
    return removed
