"""Human/object movement analytics computed from ByteTrack trajectory positions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.tracker import TrackLifecycle, TrackedObject


@dataclass(slots=True)
class MovementMetrics:
    """Per-track spatial movement summary in pixel coordinates."""

    track_id: int
    class_name: str
    displacement_px: float
    total_path_px: float
    speed_px_per_sec: float
    direction_deg: float
    direction_label: str
    duration_seconds: float
    observations: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "displacement_px": round(self.displacement_px, 2),
            "total_path_px": round(self.total_path_px, 2),
            "speed_px_per_sec": round(self.speed_px_per_sec, 2),
            "direction_deg": round(self.direction_deg, 1),
            "direction_label": self.direction_label,
            "duration_seconds": round(self.duration_seconds, 2),
            "observations": self.observations,
        }


@dataclass(slots=True)
class UnusualMovementSignal:
    """Rule-based unusual movement pattern signal (never labeled as ML action recognition)."""

    track_id: int
    class_name: str
    reason: str
    timestamp: float
    measured_speed_px_per_sec: float
    displacement_px: float
    duration_seconds: float


def _angle_to_compass(dx: float, dy: float, min_dist: float = 4.0) -> Tuple[float, str]:
    """Convert pixel displacement vector into angle [0, 360) and cardinal direction."""
    if math.hypot(dx, dy) < min_dist:
        return (0.0, "Stationary")
    # Image y-axis grows downward, so negate dy for intuitive North-up compass angle
    angle = (math.degrees(math.atan2(-dy, dx)) + 360.0) % 360.0
    directions = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    idx = int(((angle + 22.5) % 360.0) // 45.0)
    return (angle, directions[idx])


class MovementAnalyzer:
    """Calculates displacement, direction, pixel speed, duration, and rule-based movement flags."""

    def __init__(
        self,
        unusual_speed_px_per_sec: float = 260.0,
        loitering_seconds: float = 15.0,
        loitering_max_displacement_px: float = 35.0,
        speed_window_points: int = 6,
    ) -> None:
        self.unusual_speed_px_per_sec: float = float(unusual_speed_px_per_sec)
        self.loitering_seconds: float = float(loitering_seconds)
        self.loitering_max_displacement_px: float = float(loitering_max_displacement_px)
        self.speed_window_points: int = max(2, int(speed_window_points))
        self.track_metrics: Dict[int, MovementMetrics] = {}
        self._high_speed_streak: Dict[int, int] = {}

    def reset(self) -> None:
        self.track_metrics.clear()
        self._high_speed_streak.clear()

    def update(
        self,
        tracked_objects: List[TrackedObject],
        lifecycles: Dict[int, TrackLifecycle],
        timestamp: float,
    ) -> List[UnusualMovementSignal]:
        """Update movement statistics for active tracks and evaluate configurable movement rules."""
        signals: List[UnusualMovementSignal] = []

        for obj in tracked_objects:
            lc = lifecycles.get(obj.track_id)
            if lc is None or len(lc.positions) < 2:
                continue

            pts = list(lc.positions)
            first_x, first_y, _ = pts[0]
            last_x, last_y, _ = pts[-1]

            dx_net = last_x - first_x
            dy_net = last_y - first_y
            net_displacement = math.hypot(dx_net, dy_net)

            total_path = 0.0
            for (x0, y0, _), (x1, y1, _) in zip(pts[:-1], pts[1:]):
                total_path += math.hypot(x1 - x0, y1 - y0)

            # Smoothed recent-window speed (pixels/sec) to avoid single-frame jitter spikes
            win = pts[-self.speed_window_points :]
            win_dt = win[-1][2] - win[0][2]
            win_path = 0.0
            for (x0, y0, _), (x1, y1, _) in zip(win[:-1], win[1:]):
                win_path += math.hypot(x1 - x0, y1 - y0)
            speed_px_s = (win_path / win_dt) if win_dt > 0.05 else 0.0

            win_dx = win[-1][0] - win[0][0]
            win_dy = win[-1][1] - win[0][1]
            angle_deg, compass = _angle_to_compass(win_dx, win_dy)
            duration = max(0.0, lc.last_seen_ts - lc.first_seen_ts)

            metrics = MovementMetrics(
                track_id=obj.track_id,
                class_name=obj.class_name,
                displacement_px=net_displacement,
                total_path_px=total_path,
                speed_px_per_sec=speed_px_s,
                direction_deg=angle_deg,
                direction_label=compass,
                duration_seconds=duration,
                observations=lc.observations,
            )
            self.track_metrics[obj.track_id] = metrics

            if obj.class_name.lower() != "person":
                continue

            # Rule 1: Sustained rapid movement above configured pixel/sec threshold
            if speed_px_s >= self.unusual_speed_px_per_sec:
                self._high_speed_streak[obj.track_id] = (
                    self._high_speed_streak.get(obj.track_id, 0) + 1
                )
            else:
                self._high_speed_streak[obj.track_id] = 0

            if self._high_speed_streak.get(obj.track_id, 0) >= 3:
                signals.append(
                    UnusualMovementSignal(
                        track_id=obj.track_id,
                        class_name=obj.class_name,
                        reason="rapid_movement",
                        timestamp=timestamp,
                        measured_speed_px_per_sec=speed_px_s,
                        displacement_px=net_displacement,
                        duration_seconds=duration,
                    )
                )

            # Rule 2: Prolonged stationary dwell / loitering
            if duration >= self.loitering_seconds and net_displacement <= self.loitering_max_displacement_px:
                signals.append(
                    UnusualMovementSignal(
                        track_id=obj.track_id,
                        class_name=obj.class_name,
                        reason="prolonged_dwell",
                        timestamp=timestamp,
                        measured_speed_px_per_sec=speed_px_s,
                        displacement_px=net_displacement,
                        duration_seconds=duration,
                    )
                )

        return signals

    def summary(self) -> Dict[str, Any]:
        if not self.track_metrics:
            return {
                "tracked_objects_analyzed": 0,
                "average_speed_px_per_sec": 0.0,
                "max_speed_px_per_sec": 0.0,
                "average_track_duration_sec": 0.0,
            }
        metrics = list(self.track_metrics.values())
        return {
            "tracked_objects_analyzed": len(metrics),
            "average_speed_px_per_sec": round(
                sum(m.speed_px_per_sec for m in metrics) / len(metrics), 2
            ),
            "max_speed_px_per_sec": round(max(m.speed_px_per_sec for m in metrics), 2),
            "average_track_duration_sec": round(
                sum(m.duration_seconds for m in metrics) / len(metrics), 2
            ),
        }
