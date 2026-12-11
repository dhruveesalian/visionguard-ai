"""Configurable polygon-based restricted-zone monitoring module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from src.config import RestrictedZoneConfig
from src.tracker import TrackedObject


@dataclass(slots=True)
class ZoneEntryEvent:
    """Represents a validated restricted-zone entry event."""

    zone_id: str
    zone_name: str
    track_id: int
    class_name: str
    timestamp: float
    position: Tuple[float, float]


@dataclass
class _ZoneTrackPresence:
    inside: bool = False
    last_inside_ts: Optional[float] = None
    last_exited_ts: Optional[float] = None
    last_entry_emitted_ts: Optional[float] = None


class RestrictedZoneMonitor:
    """Monitors tracked objects against configured polygon boundaries with re-entry cooldown."""

    def __init__(
        self,
        zones: Optional[Sequence[RestrictedZoneConfig]] = None,
        exit_cooldown_seconds: float = 5.0,
        monitored_classes: Optional[Sequence[str]] = None,
    ) -> None:
        self.zones: List[RestrictedZoneConfig] = list(zones or [])
        self.exit_cooldown_seconds: float = float(exit_cooldown_seconds)
        self.monitored_classes: Set[str] = {
            c.strip().lower() for c in (monitored_classes or ["person"]) if c.strip()
        }
        # Keyed by (zone_id, track_id)
        self._presence: Dict[Tuple[str, int], _ZoneTrackPresence] = {}
        self.active_breaches: Dict[str, Set[int]] = {}

    def reset(self) -> None:
        """Reset presence state for a new video session."""
        self._presence.clear()
        self.active_breaches.clear()

    @staticmethod
    def resolve_polygon_pixels(
        polygon: Sequence[Sequence[float]], frame_width: int, frame_height: int
    ) -> np.ndarray:
        """Convert normalized [0..1] or pixel polygon coordinates to int32 pixel array."""
        pts = np.asarray(polygon, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
            raise ValueError("Polygon must be an Nx2 sequence with at least 3 vertices.")

        is_normalized = bool(np.all(pts >= 0.0) and np.all(pts <= 1.0))
        if is_normalized:
            scaled = np.column_stack([pts[:, 0] * frame_width, pts[:, 1] * frame_height])
        else:
            scaled = pts.copy()

        scaled[:, 0] = np.clip(scaled[:, 0], 0, max(0, frame_width - 1))
        scaled[:, 1] = np.clip(scaled[:, 1], 0, max(0, frame_height - 1))
        return np.round(scaled).astype(np.int32)

    @staticmethod
    def point_in_polygon(point: Tuple[float, float], polygon_pixels: np.ndarray) -> bool:
        """Return True if point (x, y) lies inside or on the polygon boundary."""
        poly = polygon_pixels.reshape((-1, 1, 2))
        result = cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), False)
        return result >= 0.0

    def update(
        self,
        tracked_objects: Iterable[TrackedObject],
        frame_width: int,
        frame_height: int,
        timestamp: float,
    ) -> List[ZoneEntryEvent]:
        """Check all tracked objects against enabled zones and emit entry events cleanly."""
        entries: List[ZoneEntryEvent] = []
        objs = list(tracked_objects)
        enabled_zones = [z for z in self.zones if z.enabled]
        if not enabled_zones:
            self.active_breaches.clear()
            return entries

        for zone in enabled_zones:
            poly_px = self.resolve_polygon_pixels(zone.polygon, frame_width, frame_height)
            breaching_ids: Set[int] = set()
            seen_ids_this_frame: Set[int] = set()

            for obj in objs:
                if obj.class_name.lower() not in self.monitored_classes:
                    continue
                seen_ids_this_frame.add(obj.track_id)
                rep_point = obj.foot_point
                is_inside = self.point_in_polygon(rep_point, poly_px)
                key = (zone.zone_id, obj.track_id)
                state = self._presence.setdefault(key, _ZoneTrackPresence())

                if is_inside:
                    breaching_ids.add(obj.track_id)
                    was_inside = state.inside
                    state.inside = True
                    state.last_inside_ts = timestamp

                    # Emit entry only on transition from outside -> inside AND respecting exit cooldown
                    if not was_inside:
                        exit_elapsed = (
                            (timestamp - state.last_exited_ts)
                            if state.last_exited_ts is not None
                            else float("inf")
                        )
                        if exit_elapsed >= self.exit_cooldown_seconds:
                            state.last_entry_emitted_ts = timestamp
                            entries.append(
                                ZoneEntryEvent(
                                    zone_id=zone.zone_id,
                                    zone_name=zone.name,
                                    track_id=obj.track_id,
                                    class_name=obj.class_name,
                                    timestamp=timestamp,
                                    position=rep_point,
                                )
                            )
                else:
                    if state.inside:
                        state.inside = False
                        state.last_exited_ts = timestamp

            # Handle tracks that disappeared from the frame while previously marked inside
            for (zid, tid), state in self._presence.items():
                if zid == zone.zone_id and tid not in seen_ids_this_frame and state.inside:
                    state.inside = False
                    state.last_exited_ts = timestamp

            self.active_breaches[zone.zone_id] = breaching_ids

        return entries

    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        """Render restricted-zone polygons and breach status onto a copy of frame."""
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        overlay = annotated.copy()

        for zone in self.zones:
            if not zone.enabled:
                continue
            poly_px = self.resolve_polygon_pixels(zone.polygon, w, h)
            breachers = self.active_breaches.get(zone.zone_id, set())
            is_breached = len(breachers) > 0

            # BGR colors: critical red (#EF4444 -> 68,68,239) or warning amber (#F59E0B -> 11,158,245)
            border_color = (68, 68, 239) if is_breached else (11, 158, 245)
            cv2.fillPoly(overlay, [poly_px], border_color)
            cv2.polylines(annotated, [poly_px], isClosed=True, color=border_color, thickness=2, lineType=cv2.LINE_AA)

            label_x = int(poly_px[0][0])
            label_y = max(24, int(poly_px[0][1]) - 8)
            status_text = (
                f"{zone.name} [ALERT: {len(breachers)} inside]"
                if is_breached
                else f"{zone.name} [MONITORED]"
            )
            (tw, th), baseline = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            label_x = max(4, min(label_x, w - tw - 12))
            cv2.rectangle(
                annotated,
                (label_x, label_y - th - 6),
                (label_x + tw + 10, label_y + baseline + 2),
                (11, 16, 32),
                -1,
            )
            cv2.putText(
                annotated,
                status_text,
                (label_x + 5, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                border_color,
                1,
                cv2.LINE_AA,
            )

        cv2.addWeighted(overlay, 0.16, annotated, 0.84, 0, dst=annotated)
        return annotated
