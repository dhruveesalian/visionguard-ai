
"""Zone monitoring for rectangular and polygon-based restricted areas."""
import cv2
import numpy as np
from dataclasses import dataclass
from datetime import datetime
from typing import List, Tuple


# ============================================================
# RECTANGULAR ZONE MONITOR
# ============================================================

@dataclass
class RestrictedZone:
    name: str
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass
class ZoneAlert:
    zone_name: str
    track_id: int
    timestamp: str
    message: str


class ZoneMonitor:
    """Rectangle-based monitoring with entry confirmation and tracking grace."""

    def __init__(
        self,
        zones: List[RestrictedZone],
        confirmation_frames: int = 3,
        exit_confirmation_frames: int = 3,
        missing_grace_frames: int = 15
    ):
        if confirmation_frames < 1:
            raise ValueError("confirmation_frames must be at least 1")

        if exit_confirmation_frames < 1:
            raise ValueError("exit_confirmation_frames must be at least 1")

        if missing_grace_frames < 1:
            raise ValueError("missing_grace_frames must be at least 1")

        self.zones = zones
        self.confirmation_frames = confirmation_frames
        self.exit_confirmation_frames = exit_confirmation_frames
        self.missing_grace_frames = missing_grace_frames

        self.inside_streaks = {}
        self.active_entries = set()
        self.outside_streaks = {}
        self.missing_streaks = {}
        self.alerts: List[ZoneAlert] = []

    @staticmethod
    def _point_inside_zone(
        point: Tuple[int, int],
        zone: RestrictedZone
    ) -> bool:
        x, y = point

        return (
            zone.x1 <= x <= zone.x2
            and zone.y1 <= y <= zone.y2
        )

    def update(self, tracked_objects):

        observed_entries = set()
        new_alerts = []

        for obj in tracked_objects:
            track_id = int(obj.track_id)

            # Bottom-center of the bounding box.
            center = (
                int((obj.x1 + obj.x2) / 2),
                int(obj.y2)
            )

            for zone in self.zones:
                entry_key = (zone.name, track_id)
                observed_entries.add(entry_key)

                is_inside = self._point_inside_zone(center, zone)

                if is_inside:
                    self.outside_streaks[entry_key] = 0
                    self.missing_streaks[entry_key] = 0

                    self.inside_streaks[entry_key] = (
                        self.inside_streaks.get(entry_key, 0) + 1
                    )

                    if (
                        self.inside_streaks[entry_key]
                        >= self.confirmation_frames
                        and entry_key not in self.active_entries
                    ):
                        self.active_entries.add(entry_key)

                        alert = ZoneAlert(
                            zone_name=zone.name,
                            track_id=track_id,
                            timestamp=datetime.now().isoformat(
                                timespec="seconds"
                            ),
                            message=(
                                f"Person with track ID {track_id} "
                                f"entered {zone.name}"
                            )
                        )

                        self.alerts.append(alert)
                        new_alerts.append(alert)

                else:
                    # A visible outside detection cancels pending entry.
                    self.inside_streaks.pop(entry_key, None)
                    self.missing_streaks[entry_key] = 0

                    if entry_key in self.active_entries:
                        self.outside_streaks[entry_key] = (
                            self.outside_streaks.get(entry_key, 0) + 1
                        )

                        if (
                            self.outside_streaks[entry_key]
                            >= self.exit_confirmation_frames
                        ):
                            self.active_entries.discard(entry_key)
                            self.outside_streaks.pop(entry_key, None)
                            self.missing_streaks.pop(entry_key, None)
                            self.inside_streaks.pop(entry_key, None)
                    else:
                        self.outside_streaks.pop(entry_key, None)

        # Preserve active entries during short tracking interruptions.
        for entry_key in list(self.active_entries):
            if entry_key not in observed_entries:
                self.missing_streaks[entry_key] = (
                    self.missing_streaks.get(entry_key, 0) + 1
                )

                if (
                    self.missing_streaks[entry_key]
                    >= self.missing_grace_frames
                ):
                    self.active_entries.discard(entry_key)
                    self.missing_streaks.pop(entry_key, None)
                    self.outside_streaks.pop(entry_key, None)
                    self.inside_streaks.pop(entry_key, None)

        # Pending, unconfirmed entries do not survive missing detections.
        for entry_key in list(self.inside_streaks):
            if (
                entry_key not in observed_entries
                and entry_key not in self.active_entries
            ):
                self.inside_streaks.pop(entry_key, None)

        return new_alerts

    def get_zone_counts(self):

        counts = {zone.name: 0 for zone in self.zones}

        for zone_name, track_id in self.active_entries:
            counts[zone_name] += 1

        return counts


# ============================================================
# POLYGON ZONE MONITOR
# ============================================================

@dataclass
class ZoneEntryEvent:
    """Structured polygon-zone entry event for the incident engine."""

    zone_id: str
    zone_name: str
    track_id: int
    class_name: str
    timestamp: float
    position: Tuple[float, float]




class RestrictedZoneMonitor:
    """
    Polygon-based zone monitoring with:
    - Missing-track grace period.
    - Confirmed exits.
    - Exit-based re-entry cooldown.
    """

    def __init__(
        self,
        zones,
        exit_cooldown_seconds: float = 3.0,
        missing_grace_frames: int = 15,
    ):
        if exit_cooldown_seconds < 0:
            raise ValueError("exit_cooldown_seconds cannot be negative")

        if missing_grace_frames < 1:
            raise ValueError("missing_grace_frames must be at least 1")

        self.zones = zones
        self.exit_cooldown_seconds = float(exit_cooldown_seconds)
        self.missing_grace_frames = int(missing_grace_frames)

        self.inside_entries = set()
        self.last_exit_timestamps = {}
        self.last_event_timestamps = {}
        self.missing_streaks = {}

        self.events: List[ZoneEntryEvent] = []

    @staticmethod
    def _point_inside_polygon(point, polygon):
        """Ray-casting point-in-polygon test."""

        x, y = point
        inside = False

        if len(polygon) < 3:
            return False

        j = len(polygon) - 1

        for i in range(len(polygon)):
            xi, yi = polygon[i]
            xj, yj = polygon[j]

            cross = (
                (x - xi) * (yj - yi)
                - (y - yi) * (xj - xi)
            )

            if (
                abs(cross) < 1e-9
                and min(xi, xj) <= x <= max(xi, xj)
                and min(yi, yj) <= y <= max(yi, yj)
            ):
                return True

            intersects = (
                (yi > y) != (yj > y)
                and x < (xj - xi) * (y - yi) / (yj - yi) + xi
            )

            if intersects:
                inside = not inside

            j = i

        return inside

    def update(
        self,
        tracked_objects,
        frame_width: int,
        frame_height: int,
        timestamp: float,
    ) -> List[ZoneEntryEvent]:

        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame dimensions must be positive")

        current_inside = set()
        observed_entries = set()
        new_events = []

        for obj in tracked_objects:
            track_id = int(obj.track_id)

            position = (
                float((obj.x1 + obj.x2) / 2),
                float(obj.y2),
            )

            for zone in self.zones:
                if not getattr(zone, "enabled", True):
                    continue

                entry_key = (zone.zone_id, track_id)
                observed_entries.add(entry_key)

                pixel_polygon = [
                    (
                        float(point[0]) * frame_width,
                        float(point[1]) * frame_height,
                    )
                    for point in zone.polygon
                ]

                is_inside = self._point_inside_polygon(
                    position,
                    pixel_polygon,
                )

                if is_inside:
                    current_inside.add(entry_key)
                    self.missing_streaks[entry_key] = 0

                    # Already active: never emit duplicate entry events.
                    if entry_key in self.inside_entries:
                        continue

                    last_exit = self.last_exit_timestamps.get(entry_key)

                    if (
                        last_exit is not None
                        and float(timestamp) - last_exit
                        < self.exit_cooldown_seconds
                    ):
                        continue

                    event = ZoneEntryEvent(
                        zone_id=zone.zone_id,
                        zone_name=zone.name,
                        track_id=track_id,
                        class_name=str(obj.class_name),
                        timestamp=float(timestamp),
                        position=position,
                    )

                    new_events.append(event)
                    self.events.append(event)
                    self.last_event_timestamps[entry_key] = float(timestamp)

                else:
                    # A visible outside detection confirms the track
                    # is outside immediately.
                    self.missing_streaks[entry_key] = 0

        # Preserve previous inside entries during temporary tracking loss.
        for entry_key in list(self.inside_entries):
            if entry_key in current_inside:
                continue

            if entry_key in observed_entries:
                # The object was detected outside the polygon.
                self.inside_entries.discard(entry_key)
                self.missing_streaks.pop(entry_key, None)
                self.last_exit_timestamps[entry_key] = float(timestamp)
                continue

            # The object was not detected at all.
            self.missing_streaks[entry_key] = (
                self.missing_streaks.get(entry_key, 0) + 1
            )

            if self.missing_streaks[entry_key] >= self.missing_grace_frames:
                self.inside_entries.discard(entry_key)
                self.missing_streaks.pop(entry_key, None)
                self.last_exit_timestamps[entry_key] = float(timestamp)

        self.inside_entries.update(current_inside)

        return new_events

    def draw_zones(self, frame):
        """Draw configured restricted polygons on a video frame."""

        frame_height, frame_width = frame.shape[:2]

        for zone in self.zones:
            if not getattr(zone, "enabled", True):
                continue

            points = np.array(
                [
                    [
                        int(point[0] * frame_width),
                        int(point[1] * frame_height),
                    ]
                    for point in zone.polygon
                ],
                dtype=np.int32,
            )

            if len(points) < 3:
                continue

            cv2.polylines(
                frame,
                [points],
                isClosed=True,
                color=(0, 0, 255),
                thickness=2,
            )

            label_x = int(points[0][0])
            label_y = max(25, int(points[0][1]) - 10)

            cv2.putText(
                frame,
                zone.name,
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        return frame
