"""HTTP client for communicating between the Streamlit frontend and FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx

from src.config import AnalysisConfig, app_settings


class ApiError(RuntimeError):
    """Raised when the FastAPI backend returns an error or cannot be reached."""


class VisionGuardApiClient:
    """Thin typed HTTPX wrapper around VISIONGUARD AI REST API endpoints."""

    def __init__(self, base_url: Optional[str] = None, timeout: float = 15.0) -> None:
        self.base_url = (base_url or app_settings.api_base_url).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        req_timeout = kwargs.pop("timeout", self.timeout)
        is_local = "127.0.0.1" in self.base_url or "localhost" in self.base_url
        try:
            with httpx.Client(timeout=req_timeout, trust_env=not is_local) as client:
                resp = client.request(method, url, **kwargs)
        except httpx.RequestError as exc:
            raise ApiError(
                f"Cannot connect to VISIONGUARD AI API at {self.base_url}. "
                f"Ensure FastAPI backend is running (`python run.py`). Details: {exc}"
            ) from exc

        if resp.status_code >= 400:
            detail = resp.text
            try:
                body = resp.json()
                detail = body.get("detail", detail)
            except Exception:
                pass
            raise ApiError(f"API error ({resp.status_code}): {detail}")

        content_type = resp.headers.get("content-type", "")
        if "application/json" in content_type:
            return resp.json()
        return resp.content

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health")

    def get_settings(self) -> AnalysisConfig:
        data = self._request("GET", "/api/settings")
        return AnalysisConfig(**data)

    def update_settings(self, config: AnalysisConfig) -> AnalysisConfig:
        data = self._request("PUT", "/api/settings", json=config.model_dump())
        return AnalysisConfig(**data)

    def upload_video(self, filename: str, file_bytes: bytes) -> Dict[str, Any]:
        files = {"file": (filename, file_bytes, "application/octet-stream")}
        return self._request("POST", "/api/videos/upload", files=files, timeout=120.0)

    def register_sample_video(self, filename: str = "pedestrians_sample.avi") -> Dict[str, Any]:
        return self._request("POST", "/api/videos/sample", json={"filename": filename})

    def analyze_video(
        self,
        video_id: int,
        run_async: bool = True,
        max_frames: Optional[int] = None,
        config_override: Optional[AnalysisConfig] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"video_id": video_id, "run_async": run_async}
        if max_frames is not None:
            payload["max_frames"] = int(max_frames)
        if config_override is not None:
            payload["config_override"] = config_override.model_dump()
        return self._request("POST", "/api/videos/analyze", json=payload, timeout=60.0)

    def list_videos(self, status: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"limit": limit}
        if status:
            params["status"] = status
        return self._request("GET", "/api/videos", params=params)

    def get_video(self, video_id: int) -> Dict[str, Any]:
        return self._request("GET", f"/api/videos/{video_id}")

    def get_video_status(self, video_id: int) -> Dict[str, Any]:
        return self._request("GET", f"/api/videos/{video_id}/status")

    def get_detections(
        self,
        video_id: int,
        frame_number: Optional[int] = None,
        class_name: Optional[str] = None,
        limit: int = 2000,
        offset: int = 0,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"limit": limit, "offset": offset}
        if frame_number is not None:
            params["frame_number"] = frame_number
        if class_name and class_name != "All":
            params["class_name"] = class_name
        return self._request("GET", f"/api/detections/{video_id}", params=params)

    def list_events(
        self,
        video_id: Optional[int] = None,
        event_type: Optional[str] = None,
        severity: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"limit": limit}
        if video_id is not None:
            params["video_id"] = video_id
        if event_type and event_type != "All":
            params["event_type"] = event_type
        if severity and severity != "All":
            params["severity"] = severity
        if search:
            params["search"] = search
        return self._request("GET", "/api/events", params=params)

    def create_manual_event(
        self,
        video_session_id: int,
        timestamp: float,
        severity: str,
        description: str,
        tracking_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "video_session_id": video_session_id,
            "timestamp": timestamp,
            "severity": severity,
            "description": description,
        }
        if tracking_id is not None:
            payload["tracking_id"] = tracking_id
        return self._request("POST", "/api/events/manual", json=payload)

    def get_overview_analytics(self) -> Dict[str, Any]:
        return self._request("GET", "/api/analytics/overview")

    def get_session_analytics(self, video_id: int) -> Dict[str, Any]:
        return self._request("GET", f"/api/analytics/{video_id}")

    def download_report_csv(self, video_id: int) -> bytes:
        return self._request("GET", f"/api/reports/{video_id}", params={"format": "csv"})

    def download_report_json(self, video_id: int) -> Dict[str, Any]:
        return self._request("GET", f"/api/reports/{video_id}", params={"format": "json"})

    def get_event_evidence_bytes(self, event_id: str) -> bytes:
        return self._request("GET", f"/api/events/{event_id}/evidence")

    def get_correlated_incidents(
        self,
        video_id: int,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        """Retrieve correlated incidents for a video session."""
        return self._request(
            "GET",
            f"/api/videos/{video_id}/correlated-incidents",
            params={"limit": limit},
        )

    def get_risk_assessments(
        self,
        video_id: int,
        source_type: Optional[str] = None,
        risk_level: Optional[str] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        """Retrieve risk assessments with optional filters."""
        params: Dict[str, Any] = {"limit": limit}

        if source_type and source_type != "All":
            params["source_type"] = source_type

        if risk_level and risk_level != "All":
            params["risk_level"] = risk_level

        return self._request(
            "GET",
            f"/api/videos/{video_id}/risk-assessments",
            params=params,
        )