
from dataclasses import dataclass


@dataclass
class CrowdStatus:
    people_count: int
    status: str
    overcrowding: bool
    peak_count: int


class CrowdAnalyzer:

    def __init__(
        self,
        moderate_threshold=5,
        high_threshold=10,
        overcrowding_threshold=15
    ):
        if not (
            0 <= moderate_threshold
            <= high_threshold
            <= overcrowding_threshold
        ):
            raise ValueError("Crowd thresholds must be in ascending order.")

        self.moderate_threshold = moderate_threshold
        self.high_threshold = high_threshold
        self.overcrowding_threshold = overcrowding_threshold

        self.peak_count = 0

    def analyze(self, tracked_objects):

        people_count = sum(
            1 for obj in tracked_objects
            if obj.class_name.lower() == "person"
        )

        self.peak_count = max(
            self.peak_count,
            people_count
        )

        if people_count >= self.high_threshold:
            status = "HIGH"
        elif people_count >= self.moderate_threshold:
            status = "MODERATE"
        else:
            status = "LOW"

        overcrowding = (
            people_count >= self.overcrowding_threshold
        )

        return CrowdStatus(
            people_count=people_count,
            status=status,
            overcrowding=overcrowding,
            peak_count=self.peak_count
        )
