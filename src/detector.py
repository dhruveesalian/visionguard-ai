"""Deep learning object detection module powered by Ultralytics YOLO and PyTorch."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from src.config import ULTRALYTICS_CONFIG_DIR, app_settings

# Ensure Ultralytics writes config inside workspace before importing YOLO
os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

from ultralytics import YOLO  # noqa: E402

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when the YOLO detection model cannot be loaded or initialized."""


@dataclass(slots=True)
class DetectionItem:
    """Structured single-frame object detection result."""

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def foot_point(self) -> Tuple[float, float]:
        """Bottom-center coordinate — best representative ground-plane point for zone entry."""
        return ((self.x1 + self.x2) / 2.0, self.y2)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
            "x2": round(self.x2, 2),
            "y2": round(self.y2, 2),
        }


def resolve_compute_device(requested_device: str = "auto") -> str:
    """Resolve compute device ('cuda' or 'cpu') safely."""
    choice = (requested_device or "auto").strip().lower()
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if choice.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA requested (%s) but not available; falling back to CPU.", choice)
        return "cpu"
    return choice


class ObjectDetector:
    """Thread-safe wrapper around a pretrained Ultralytics YOLO object detector."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str | None = None,
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        target_classes: Optional[Sequence[str]] = None,
    ) -> None:
        self.model_path: Path = (
            Path(model_path) if model_path is not None else app_settings.resolved_model_path()
        )
        self.device: str = resolve_compute_device(device or app_settings.device)
        self.confidence_threshold: float = float(confidence_threshold)
        self.iou_threshold: float = float(iou_threshold)
        self.target_classes: Optional[set[str]] = (
            {c.strip().lower() for c in target_classes if c.strip()}
            if target_classes
            else None
        )
        self._model: Optional[YOLO] = None
        self._class_names: Dict[int, str] = {}
        self._target_class_ids: Optional[List[int]] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def class_names(self) -> Dict[int, str]:
        return dict(self._class_names)

    def load_model(self) -> None:
        """Load YOLO weights safely, raising ModelLoadError on failure."""
        if self._model is not None:
            return
        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            model_ref = str(self.model_path) if self.model_path.exists() else self.model_path.name
            logger.info("Loading YOLO model '%s' on device '%s'...", model_ref, self.device)
            model = YOLO(model_ref)
            # Move model if weights loaded cleanly
            if hasattr(model, "to"):
                model.to(self.device)
            raw_names = getattr(model, "names", {}) or {}
            self._class_names = {int(k): str(v).lower() for k, v in raw_names.items()}
            self._model = model
            self._refresh_target_class_ids()
            logger.info(
                "YOLO model loaded successfully (%d classes, device=%s).",
                len(self._class_names),
                self.device,
            )
        except Exception as exc:
            self._model = None
            raise ModelLoadError(
                f"Failed to load YOLO model from '{self.model_path}': {exc}"
            ) from exc

    def _refresh_target_class_ids(self) -> None:
        if not self.target_classes or not self._class_names:
            self._target_class_ids = None
            return
        matched = [
            cid for cid, cname in self._class_names.items() if cname.lower() in self.target_classes
        ]
        self._target_class_ids = matched if matched else None

    def update_parameters(
        self,
        confidence_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        target_classes: Optional[Sequence[str]] = None,
    ) -> None:
        """Update inference thresholds and class filters dynamically."""
        if confidence_threshold is not None:
            self.confidence_threshold = float(confidence_threshold)
        if iou_threshold is not None:
            self.iou_threshold = float(iou_threshold)
        if target_classes is not None:
            self.target_classes = (
                {c.strip().lower() for c in target_classes if c.strip()}
                if target_classes
                else None
            )
            self._refresh_target_class_ids()

    def detect(
        self,
        frame: np.ndarray,
        confidence_threshold: Optional[float] = None,
        target_classes: Optional[Sequence[str]] = None,
    ) -> List[DetectionItem]:
        """Run object detection inference on a single BGR video frame."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame must be a non-empty NumPy image array.")

        if self._model is None:
            self.load_model()
        assert self._model is not None

        conf = float(confidence_threshold) if confidence_threshold is not None else self.confidence_threshold
        active_filter = (
            {c.strip().lower() for c in target_classes if c.strip()}
            if target_classes is not None
            else self.target_classes
        )

        class_ids: Optional[List[int]] = self._target_class_ids
        if target_classes is not None and self._class_names:
            matched = [
                cid for cid, cname in self._class_names.items() if cname.lower() in active_filter
            ]
            class_ids = matched if matched else None

        results = self._model.predict(
            source=frame,
            conf=conf,
            iou=self.iou_threshold,
            classes=class_ids,
            device=self.device,
            verbose=False,
        )

        detections: List[DetectionItem] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)

        for coords, score, cid in zip(xyxy_arr, conf_arr, cls_arr):
            cname = self._class_names.get(int(cid), str(int(cid)))
            if active_filter and cname.lower() not in active_filter:
                continue
            x1, y1, x2, y2 = [float(v) for v in coords]
            detections.append(
                DetectionItem(
                    class_id=int(cid),
                    class_name=cname,
                    confidence=float(score),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return detections

    def get_model(self) -> YOLO:
        """Return underlying loaded Ultralytics YOLO instance (useful for ByteTrack integration)."""
        if self._model is None:
            self.load_model()
        assert self._model is not None
        return self._model

    def model_info(self) -> Dict[str, Any]:
        """Return diagnostic metadata about the configured YOLO detector."""
        return {
            "model_path": str(self.model_path),
            "model_exists_locally": self.model_path.exists(),
            "device": self.device,
            "cuda_available": bool(torch.cuda.is_available()),
            "is_loaded": self.is_loaded,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "target_classes": sorted(self.target_classes) if self.target_classes else [],
            "num_model_classes": len(self._class_names),
        }


def draw_detections(
    frame: np.ndarray,
    detections: Iterable[DetectionItem],
    box_color: Tuple[int, int, int] = (248, 189, 56),  # #38BDF8 in BGR
) -> np.ndarray:
    """Render clean bounding boxes and confidence labels onto a copy of the frame."""
    annotated = frame.copy()
    for det in detections:
        p1 = (int(round(det.x1)), int(round(det.y1)))
        p2 = (int(round(det.x2)), int(round(det.y2)))
        color = (34, 197, 94) if det.class_name == "person" else box_color
        # Note: OpenCV uses BGR, #22C55E -> (94, 197, 34)
        if det.class_name == "person":
            color = (248, 189, 56)  # crisp cyan #38BDF8 in BGR
        else:
            color = (246, 92, 139)  # muted violet #8B5CF6 in BGR

        cv2.rectangle(annotated, p1, p2, color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        label_y = max(th + 8, p1[1])
        cv2.rectangle(
            annotated,
            (p1[0], label_y - th - 8),
            (p1[0] + tw + 10, label_y + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (p1[0] + 5, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )
    return annotated
