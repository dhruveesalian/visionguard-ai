
from src.zone_monitor import (
    RestrictedZone,
    ZoneMonitor
)


class FakeTrackedObject:

    def __init__(self, track_id, x1, y1, x2, y2):
        self.track_id = track_id
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2


def create_person(track_id=1):
    return FakeTrackedObject(
        track_id=track_id,
        x1=150,
        y1=150,
        x2=200,
        y2=250
    )


def create_monitor():
    zone = RestrictedZone(
        name="Restricted Area",
        x1=100,
        y1=100,
        x2=300,
        y2=300
    )

    return ZoneMonitor(
        zones=[zone],
        confirmation_frames=3
    )


def test_person_entry_requires_three_frames():

    monitor = create_monitor()
    person = create_person()

    assert len(monitor.update([person])) == 0
    assert len(monitor.update([person])) == 0

    alerts = monitor.update([person])

    assert len(alerts) == 1
    assert alerts[0].track_id == 1


def test_person_outside_zone():

    monitor = create_monitor()

    person = FakeTrackedObject(
        track_id=2,
        x1=400,
        y1=400,
        x2=450,
        y2=500
    )

    alerts = monitor.update([person])

    assert len(alerts) == 0


def test_no_duplicate_alert_while_inside():

    monitor = create_monitor()
    person = create_person()

    monitor.update([person])
    monitor.update([person])

    first_alerts = monitor.update([person])
    second_alerts = monitor.update([person])
    third_alerts = monitor.update([person])

    assert len(first_alerts) == 1
    assert len(second_alerts) == 0
    assert len(third_alerts) == 0



def test_person_can_trigger_new_alert_after_reentry():

    monitor = create_monitor()
    person = create_person()

    monitor.update([person])
    monitor.update([person])

    first_alerts = monitor.update([person])
    assert len(first_alerts) == 1

    # Person is now visibly outside the restricted zone.
    outside_person = FakeTrackedObject(
        track_id=1,
        x1=400,
        y1=400,
        x2=450,
        y2=500
    )

    # Three consecutive outside frames confirm the exit.
    monitor.update([outside_person])
    monitor.update([outside_person])
    monitor.update([outside_person])

    # Person enters again.
    monitor.update([person])
    monitor.update([person])

    second_alerts = monitor.update([person])

    assert len(second_alerts) == 1

def test_single_frame_detection_does_not_trigger_alert():

    monitor = create_monitor()
    person = create_person()

    alerts = monitor.update([person])
    monitor.update([])

    assert len(alerts) == 0
    assert monitor.get_zone_counts()["Restricted Area"] == 0
def test_temporary_tracking_loss_does_not_duplicate_alert():

    monitor = create_monitor()
    person = create_person()

    # Confirm initial entry.
    monitor.update([person])
    monitor.update([person])
    first_alerts = monitor.update([person])

    assert len(first_alerts) == 1

    # Temporary tracking interruption.
    for _ in range(5):
        alerts = monitor.update([])
        assert len(alerts) == 0

    # Same track ID reappears inside the zone.
    alerts = monitor.update([person])

    assert len(alerts) == 0
    assert monitor.get_zone_counts()["Restricted Area"] == 1