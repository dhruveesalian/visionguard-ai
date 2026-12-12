
import pytest

from src.crowd_analytics import CrowdAnalyzer


def test_low_crowd_status():
    analyzer = CrowdAnalyzer()
    result = analyzer.analyze([])
    assert result.people_count == 0
    assert result.status == "LOW"
    assert result.overcrowding is False


def test_moderate_crowd_status():
    analyzer = CrowdAnalyzer(moderate_threshold=5, high_threshold=10)
    result = analyzer.analyze([type("Person", (), {"class_name": "person"})() for _ in range(5)])
    assert result.status == "MODERATE"


def test_high_crowd_status():
    analyzer = CrowdAnalyzer()
    people = [type("Person", (), {"class_name": "person"})() for _ in range(10)]
    result = analyzer.analyze(people)
    assert result.status == "HIGH"


def test_overcrowding_alert():
    analyzer = CrowdAnalyzer()
    people = [type("Person", (), {"class_name": "person"})() for _ in range(15)]
    result = analyzer.analyze(people)
    assert result.overcrowding is True


def test_peak_crowd_count():
    analyzer = CrowdAnalyzer()
    Person = type("Person", (), {"class_name": "person"})
    analyzer.analyze([Person() for _ in range(8)])
    result = analyzer.analyze([Person() for _ in range(3)])
    assert result.peak_count == 8


def test_invalid_thresholds():
    with pytest.raises(ValueError):
        CrowdAnalyzer(
            moderate_threshold=10,
            high_threshold=5,
            overcrowding_threshold=15
        )
