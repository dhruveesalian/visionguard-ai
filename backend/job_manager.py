"""Non-blocking background job manager for asynchronous video analysis tasks."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, Dict, Optional

from database.db import SessionLocal
from database.repository import VisionGuardRepository
from src.config import AnalysisConfig
from src.pipeline import VideoAnalysisPipeline

logger = logging.getLogger(__name__)


class BackgroundJobManager:
    """Manages bounded background worker threads for long-running video analysis jobs."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="vg-worker")
        self._lock = threading.Lock()
        self._active_futures: Dict[int, Future] = {}

    def is_job_active(self, video_id: int) -> bool:
        with self._lock:
            fut = self._active_futures.get(video_id)
            return fut is not None and not fut.done()

    def active_job_count(self) -> int:
        with self._lock:
            done_ids = [vid for vid, fut in self._active_futures.items() if fut.done()]
            for vid in done_ids:
                self._active_futures.pop(vid, None)
            return len(self._active_futures)

    def submit_analysis(
        self,
        video_id: int,
        pipeline: VideoAnalysisPipeline,
        config: AnalysisConfig,
        max_frames: Optional[int] = None,
        session_factory: Callable = SessionLocal,
    ) -> Future:
        """Schedule a video analysis task in the background thread pool."""
        with self._lock:
            existing = self._active_futures.get(video_id)
            if existing is not None and not existing.done():
                raise RuntimeError(f"Analysis job for video_id={video_id} is already running.")

        def _worker() -> None:
            db = session_factory()
            try:
                pipeline.run_session(
                    db=db,
                    video_id=video_id,
                    config=config,
                    max_frames=max_frames,
                )
            except Exception as exc:
                logger.exception("Background job failed for video_id=%s: %s", video_id, exc)
                try:
                    VisionGuardRepository.update_video_session(
                        db, video_id, status="failed", error_message=str(exc)
                    )
                except Exception:
                    logger.exception("Failed updating error state for video_id=%s", video_id)
            finally:
                db.close()
                with self._lock:
                    self._active_futures.pop(video_id, None)

        future = self._executor.submit(_worker)
        with self._lock:
            self._active_futures[video_id] = future
        return future

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)
