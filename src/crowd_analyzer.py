"""Crowd density estimation module using frame-level and region-level people counts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from src.tracker import TrackedObject


@dataclass(slots=True)
class CrowdFrameObservation:
    """Frame-level people count snapshot."""

    frame_number: int
    timestamp: float
    people_count: int
    threshold: int
    threshold_exceeded: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_number": self.frame_number,
            "timestamp": round(self.timestamp, 3),
            "people_count": self.people_count,
            "threshold": self.threshold,
            "threshold_exceeded": self.threshold_exceeded,
        }


class CrowdAnalyzer:
    """Computes people-count timelines, peak/average counts, and overcrowding alerts.

    Note: Without homography camera calibration, spatial density per square metre
    cannot be measured reliably. This analyzer uses explicit people-count thresholds
    within the configured frame or monitored region.
    """

    def __init__(self, crowd_threshold: int = 5) -> None:
        if crowd_threshold < 1:
            raise ValueError("crowd_threshold must be >= 1.")
        self.crowd_threshold: int = int(crowd_threshold)
        self.timeline: List[CrowdFrameObservation] = []
        self.max_people_count: int = 0
        self.overcrowded_frames: int = 0

    def reset(self) -> None:
        self.timeline.clear()
        self.max_people_count = 0
        self.overcrowded_frames = 0

    def update(
        self,
        tracked_objects: Iterable[TrackedObject],
        frame_number: int,
        timestamp: float,
    ) -> CrowdFrameObservation:
        """Count tracked persons in the current frame and update timeline metrics."""
        people = [obj for obj in tracked_objects if obj.class_name.lower() == "person"]
        count = len(people)
        exceeded = count > self.crowd_threshold

        obs = CrowdFrameObservation(
            frame_number=frame_number,
            timestamp=timestamp,
            people_count=count,
            threshold=self.crowd_threshold,
            threshold_exceeded=exceeded,
        )
        self.timeline.append(obs)
        if count > self.max_people_count:
            self.max_people_count = count
        if exceeded:
            self.overcrowded_frames += 1
        return obs

    @property
    def average_people_count(self) -> float:
        if not self.timeline:
            return 0.0
        return sum(item.people_count for item in self.timeline) / len(self.timeline)

    def summary(self) -> Dict[str, Any]:
        return {
            "density_method": "people_count_threshold",
            "crowd_threshold": self.crowd_threshold,
            "frames_observed": len(self.timeline),
            "max_people_count": self.max_people_count,
            "average_people_count": round(self.average_people_count, 2),
            "overcrowded_frames": self.overcrowded_frames,
        }


def draw_crowd_hud(
    frame: np.ndarray,
    people_count: int,
    crowd_threshold: int,
    max_count: int,
    unique_people: int,
    timestamp: float,
) -> np.ndarray:
    """Draw a clean dark-navy telemetry HUD bar at top-left of the annotated frame."""
    annotated = frame.copy()
    exceeded = people_count > crowd_threshold
    status_color = (68, 68, 239) if exceeded else (248, 189, 56)  # red alert vs sky cyan
    panel_w = min(annotated.shape[1] - 20, 440)
    panel_h = 62

    overlay = annotated.copy()
    cv2.rectangle(overlay, (12, 12), (12 + panel_w, 12 + panel_h), (32, 16, 11), -1)
    cv2.addWeighted(overlay, 0.78, annotated, 0.22, 0, dst=annotated)
    cv2.rectangle(annotated, (12, 12), (12 + panel_w, 12 + panel_h), status_color, 1)

    line1 = f"VISIONGUARD AI  |  t={timestamp:.1f}s  |  People: {people_count}/{crowd_threshold}"
    line2 = f"Unique Tracked: {unique_people}  |  Peak: {max_count}  |  Status: {'OVERCROWDED' if exceeded else 'NORMAL'}"
    cv2.putText(
        annotated, line1, (22, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (252, 250, 248), 1, cv2.LINE_AA
    )
    cv2.putText(
        annotated, line2, (22, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 1, cv2.LINE_AA
    )
    return annotated
