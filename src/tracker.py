"""Multi-object tracking module using ByteTrack separated cleanly from object detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

from src.detector import DetectionItem

# Deterministic BGR colors for distinct track IDs on a dark UI palette
_TRACK_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (248, 189, 56),   # #38BDF8 sky cyan
    (246, 92, 139),   # #8B5CF6 violet
    (94, 197, 34),    # #22C55E green
    (11, 158, 245),   # #F59E0B amber
    (232, 165, 20),   # teal
    (180, 120, 255),  # soft magenta
    (250, 210, 110),  # light aqua
)


@dataclass(slots=True)
class TrackedObject:
    """Single-frame tracked object state with persistent tracking ID."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def foot_point(self) -> Tuple[float, float]:
        """Representative ground-plane position (bottom-center of bounding box)."""
        return ((self.x1 + self.x2) / 2.0, self.y2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
            "x2": round(self.x2, 2),
            "y2": round(self.y2, 2),
        }


@dataclass
class TrackLifecycle:
    """History and lifecycle metadata for an individual tracked object."""

    track_id: int
    class_name: str
    first_seen_ts: float
    last_seen_ts: float
    first_seen_frame: int
    last_seen_frame: int
    observations: int = 0
    positions: Deque[Tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=90)
    )
    interruption_reported: bool = False


class _DetectionBatch:
    """Lightweight adapter exposing xywh, xyxy, conf, cls for Ultralytics BYTETracker."""

    def __init__(
        self,
        xywh: np.ndarray,
        xyxy: np.ndarray,
        conf: np.ndarray,
        cls: np.ndarray,
    ) -> None:
        self.xywh = xywh
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return int(len(self.conf))

    def __getitem__(self, index: Any) -> "_DetectionBatch":
        return _DetectionBatch(
            xywh=self.xywh[index],
            xyxy=self.xyxy[index],
            conf=self.conf[index],
            cls=self.cls[index],
        )

    @classmethod
    def from_detections(cls_type, detections: Sequence[DetectionItem]) -> "_DetectionBatch":
        if not detections:
            return cls_type(
                xywh=np.empty((0, 4), dtype=np.float32),
                xyxy=np.empty((0, 4), dtype=np.float32),
                conf=np.empty((0,), dtype=np.float32),
                cls=np.empty((0,), dtype=np.float32),
            )
        xyxy = np.asarray(
            [[d.x1, d.y1, d.x2, d.y2] for d in detections], dtype=np.float32
        )
        cx = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
        cy = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
        w = np.maximum(1.0, xyxy[:, 2] - xyxy[:, 0])
        h = np.maximum(1.0, xyxy[:, 3] - xyxy[:, 1])
        xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)
        conf = np.asarray([d.confidence for d in detections], dtype=np.float32)
        cls_arr = np.asarray([d.class_id for d in detections], dtype=np.float32)
        return cls_type(xywh=xywh, xyxy=xyxy, conf=conf, cls=cls_arr)


class MultiObjectTracker:
    """Decoupled ByteTrack multi-object tracker maintaining persistent IDs and trajectories."""

    def __init__(
        self,
        track_high_thresh: float = 0.25,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.25,
        track_buffer: int = 30,
        match_thresh: float = 0.80,
        fuse_score: bool = True,
        class_names: Optional[Dict[int, str]] = None,
    ) -> None:
        self._args = SimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            fuse_score=fuse_score,
        )
        self._tracker = BYTETracker(self._args)
        self._tracker.reset()
        self.class_names: Dict[int, str] = dict(class_names or {})
        self.lifecycles: Dict[int, TrackLifecycle] = {}
        self.unique_track_ids: Set[int] = set()
        self.unique_person_ids: Set[int] = set()

    def set_class_names(self, class_names: Dict[int, str]) -> None:
        self.class_names = dict(class_names)

    def reset(self) -> None:
        """Reset all tracking state and ID counters for a fresh video session."""
        self._tracker.reset()
        self.lifecycles.clear()
        self.unique_track_ids.clear()
        self.unique_person_ids.clear()

    def update(
        self,
        detections: Sequence[DetectionItem],
        frame: Optional[np.ndarray] = None,
        frame_number: int = 0,
        timestamp: float = 0.0,
    ) -> List[TrackedObject]:
        """Update ByteTrack state with current frame detections and return active tracks."""
        batch = _DetectionBatch.from_detections(detections)
        raw_tracks = self._tracker.update(batch, img=frame)

        # Populate class lookup dynamically from input detections if not pre-seeded
        for d in detections:
            self.class_names.setdefault(d.class_id, d.class_name)

        tracked_objects: List[TrackedObject] = []
        if raw_tracks is None or len(raw_tracks) == 0:
            return tracked_objects

        for row in raw_tracks:
            # ByteTrack output row: [x1, y1, x2, y2, track_id, score, cls, idx]
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            track_id = int(row[4])
            score = float(row[5])
            class_id = int(row[6])
            class_name = self.class_names.get(class_id, str(class_id))

            tracked = TrackedObject(
                track_id=track_id,
                class_id=class_id,
                class_name=class_name,
                confidence=score,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
            tracked_objects.append(tracked)

            self.unique_track_ids.add(track_id)
            if class_name.lower() == "person":
                self.unique_person_ids.add(track_id)

            cx, cy = tracked.center
            lifecycle = self.lifecycles.get(track_id)
            if lifecycle is None:
                lifecycle = TrackLifecycle(
                    track_id=track_id,
                    class_name=class_name,
                    first_seen_ts=timestamp,
                    last_seen_ts=timestamp,
                    first_seen_frame=frame_number,
                    last_seen_frame=frame_number,
                )
                self.lifecycles[track_id] = lifecycle

            lifecycle.last_seen_ts = timestamp
            lifecycle.last_seen_frame = frame_number
            lifecycle.observations += 1
            lifecycle.positions.append((cx, cy, timestamp))
            lifecycle.interruption_reported = False

        return tracked_objects

    def get_trajectories(self) -> Dict[int, List[Tuple[float, float]]]:
        """Return recent (x, y) center points per tracked ID for rendering."""
        return {
            tid: [(pt[0], pt[1]) for pt in lc.positions]
            for tid, lc in self.lifecycles.items()
            if len(lc.positions) >= 2
        }

    def detect_track_interruptions(
        self,
        current_timestamp: float,
        min_observations: int = 8,
        interruption_seconds: float = 2.5,
    ) -> List[TrackLifecycle]:
        """Return tracks that vanished unexpectedly after sustained observation."""
        interrupted: List[TrackLifecycle] = []
        for lc in self.lifecycles.values():
            if lc.interruption_reported:
                continue
            if lc.observations < min_observations:
                continue
            elapsed_missing = current_timestamp - lc.last_seen_ts
            # Only report once shortly after threshold so ancient tracks aren't re-checked
            if interruption_seconds <= elapsed_missing <= interruption_seconds + 5.0:
                lc.interruption_reported = True
                interrupted.append(lc)
        return interrupted


def draw_tracks(
    frame: np.ndarray,
    tracked_objects: Iterable[TrackedObject],
    trajectories: Optional[Dict[int, List[Tuple[float, float]]]] = None,
    show_trajectories: bool = True,
) -> np.ndarray:
    """Draw tracking boxes, persistent IDs, and trajectory trails onto a copy of frame."""
    annotated = frame.copy()

    if show_trajectories and trajectories:
        for tid, pts in trajectories.items():
            if len(pts) < 2:
                continue
            color = _TRACK_PALETTE[tid % len(_TRACK_PALETTE)]
            poly = np.asarray(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated, [poly], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

    for obj in tracked_objects:
        color = _TRACK_PALETTE[obj.track_id % len(_TRACK_PALETTE)]
        p1 = (int(round(obj.x1)), int(round(obj.y1)))
        p2 = (int(round(obj.x2)), int(round(obj.y2)))

        cv2.rectangle(annotated, p1, p2, color, 2)
        # Ground-plane anchor dot
        fx, fy = obj.foot_point
        cv2.circle(annotated, (int(round(fx)), int(round(fy))), 4, color, -1)

        label = f"ID #{obj.track_id} {obj.class_name} {obj.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        label_x = max(0, min(p1[0], annotated.shape[1] - tw - 12))
        label_y = max(th + 8, p1[1])
        cv2.rectangle(
            annotated,
            (label_x, label_y - th - 8),
            (label_x + tw + 10, label_y + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (label_x + 5, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (11, 16, 32),
            1,
            cv2.LINE_AA,
        )

    return annotated
