"""Integration tests for FastAPI REST endpoints, SQLite persistence, and end-to-end analysis."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import src.config as cfg_mod
from backend.api import app
from database.db import Base, get_db


@pytest.fixture()
def api_client(tmp_path, monkeypatch):
    """Provide an isolated TestClient backed by a temporary SQLite database and temp settings."""
    test_db_path = tmp_path / "test_visionguard.db"
    test_engine = create_engine(
        f"sqlite:///{test_db_path.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    Base.metadata.create_all(bind=test_engine)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr(cfg_mod, "RUNTIME_SETTINGS_PATH", tmp_path / "runtime_settings.json")
    app.dependency_overrides[get_db] = _override_get_db

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()
    test_engine.dispose()


def test_health_and_settings_endpoints(api_client: TestClient) -> None:
    r = api_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["database_ok"] is True

    get_cfg = api_client.get("/api/settings")
    assert get_cfg.status_code == 200
    cfg = get_cfg.json()
    cfg["crowd_threshold"] = 2
    cfg["detection_confidence"] = 0.35

    put_cfg = api_client.put("/api/settings", json=cfg)
    assert put_cfg.status_code == 200
    assert put_cfg.json()["crowd_threshold"] == 2

    invalid_cfg = dict(cfg)
    invalid_cfg["detection_confidence"] = 1.9
    bad_put = api_client.put("/api/settings", json=invalid_cfg)
    assert bad_put.status_code == 422


def test_upload_validation_errors(api_client: TestClient) -> None:
    bad_ext = api_client.post(
        "/api/videos/upload",
        files={"file": ("notes.txt", b"invalid video", "text/plain")},
    )
    assert bad_ext.status_code == 400

    corrupt_vid = api_client.post(
        "/api/videos/upload",
        files={"file": ("corrupt.mp4", b"not_real_mp4_bytes", "video/mp4")},
    )
    assert corrupt_vid.status_code == 400


def test_valid_upload_sample_and_full_pipeline_endpoints(api_client: TestClient, tmp_path) -> None:
    # 1. Test real upload endpoint with a valid generated AVI file
    gen_path = tmp_path / "upload_test.avi"
    writer = cv2.VideoWriter(str(gen_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
    for _ in range(5):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    up_resp = api_client.post(
        "/api/videos/upload",
        files={"file": ("upload_test.avi", gen_path.read_bytes(), "video/x-msvideo")},
    )
    assert up_resp.status_code == 201
    uploaded_meta = up_resp.json()
    assert uploaded_meta["width"] == 320
    # Clean up saved upload file created by upload endpoint
    Path(uploaded_meta["file_path"]).unlink(missing_ok=True)

    # 2. Register real pedestrian sample video and run synchronous integration analysis (25 frames)
    sample_resp = api_client.post("/api/videos/sample", json={"filename": "pedestrians_sample.avi"})
    assert sample_resp.status_code == 201
    video_id = sample_resp.json()["id"]

    # Configure zone across center walkway and crowd_threshold=2 so real events fire deterministically
    cfg = api_client.get("/api/settings").json()
    cfg["crowd_threshold"] = 2
    cfg["event_cooldown_seconds"] = 2.0
    cfg["restricted_zones"] = [
        {
            "zone_id": "walkway",
            "name": "Walkway Restricted Zone",
            "enabled": True,
            "polygon": [[0.20, 0.20], [0.85, 0.20], [0.85, 0.90], [0.20, 0.90]],
        }
    ]
    api_client.put("/api/settings", json=cfg)

    analyze_resp = api_client.post(
        "/api/videos/analyze",
        json={"video_id": video_id, "run_async": False, "max_frames": 25},
    )
    assert analyze_resp.status_code == 202
    assert analyze_resp.json()["status"] == "completed"

    status_resp = api_client.get(f"/api/videos/{video_id}/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["progress"] == 100.0

    # Verify video session paths
    vid_detail = api_client.get(f"/api/videos/{video_id}").json()
    assert vid_detail["processed_video_path"] and Path(vid_detail["processed_video_path"]).exists()

    # Verify detections & ByteTrack IDs
    det_resp = api_client.get(f"/api/detections/{video_id}")
    assert det_resp.status_code == 200
    det_data = det_resp.json()
    assert det_data["total_count"] > 0
    assert any(d["tracking_id"] is not None for d in det_data["detections"])

    # Verify events & evidence images
    events_resp = api_client.get("/api/events", params={"video_id": video_id})
    assert events_resp.status_code == 200
    events = events_resp.json()
    assert len(events) >= 1
    first_event_id = events[0]["id"]

    # Verify correlated incidents endpoint
    correlated_resp = api_client.get(
        f"/api/videos/{video_id}/correlated-incidents"
    )
    assert correlated_resp.status_code == 200

    correlated_incidents = correlated_resp.json()
    assert isinstance(correlated_incidents, list)

    # Verify risk assessments endpoint
    risk_resp = api_client.get(
        f"/api/videos/{video_id}/risk-assessments"
    )
    assert risk_resp.status_code == 200

    risk_assessments = risk_resp.json()
    assert len(risk_assessments) >= 1

    first_assessment = risk_assessments[0]
    assert 0 <= first_assessment["risk_score"] <= 100
    assert first_assessment["risk_level"] in {
        "LOW", "MODERATE", "HIGH", "CRITICAL"
    }

    # Verify source type filtering
    event_risk_resp = api_client.get(
        f"/api/videos/{video_id}/risk-assessments",
        params={"source_type": "event"},
    )
    assert event_risk_resp.status_code == 200
    assert all(
        item["source_type"] == "event"
        for item in event_risk_resp.json()
    )

    # Verify risk level filtering
    filtered_risk_resp = api_client.get(
        f"/api/videos/{video_id}/risk-assessments",
        params={"risk_level": first_assessment["risk_level"]},
    )
    assert filtered_risk_resp.status_code == 200
    assert all(
        item["risk_level"] == first_assessment["risk_level"]
        for item in filtered_risk_resp.json()
    )

    # Verify invalid video IDs return 404
    assert api_client.get(
        "/api/videos/999999/correlated-incidents"
    ).status_code == 404

    assert api_client.get(
        "/api/videos/999999/risk-assessments"
    ).status_code == 404

    ev_detail = api_client.get(f"/api/events/{first_event_id}")
    assert ev_detail.status_code == 200
    ev_img = api_client.get(f"/api/events/{first_event_id}/evidence")
    assert ev_img.status_code == 200
    assert ev_img.headers["content-type"].startswith("image/jpeg")

    # Verify manual incident creation
    manual_resp = api_client.post(
        "/api/events/manual",
        json={
            "video_session_id": video_id,
            "timestamp": 1.0,
            "severity": "medium",
            "description": "Test operator note",
        },
    )
    assert manual_resp.status_code == 201
    assert manual_resp.json()["event_type"] == "manual_incident"

    # Verify analytics endpoints
    ov_resp = api_client.get("/api/analytics/overview")
    assert ov_resp.status_code == 200
    assert ov_resp.json()["completed_videos"] == 1

    sess_ana = api_client.get(f"/api/analytics/{video_id}")
    assert sess_ana.status_code == 200
    assert sess_ana.json()["processed_frames"] == 25
    assert sess_ana.json()["unique_tracks"] >= 1

    # Verify downloadable CSV report
    rep_resp = api_client.get(f"/api/reports/{video_id}")
    assert rep_resp.status_code == 200
    assert "text/csv" in rep_resp.headers["content-type"]
    assert "VISIONGUARD AI" in rep_resp.text
    assert "manual_incident" in rep_resp.text

    # Clean up artifacts created during test run
    for p_str in [vid_detail.get("processed_video_path"), vid_detail.get("preview_video_path")]:
        if p_str:
            Path(p_str).unlink(missing_ok=True)
    for ev in events + [manual_resp.json()]:
        if ev.get("evidence_path"):
            Path(ev["evidence_path"]).unlink(missing_ok=True)
