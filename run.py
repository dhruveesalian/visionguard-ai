"""Unified launcher for VISIONGUARD AI (FastAPI backend + Streamlit dashboard)."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from src.config import PROJECT_ROOT, app_settings, ensure_directories


def wait_for_api(url: str, timeout_sec: float = 20.0) -> bool:
    """Poll FastAPI /health endpoint until ready or timeout expires."""
    deadline = time.time() + timeout_sec
    is_local = "127.0.0.1" in url or "localhost" in url
    while time.time() < deadline:
        try:
            with httpx.Client(timeout=2.0, trust_env=not is_local) as client:
                resp = client.get(f"{url}/health")
                if resp.status_code == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch VISIONGUARD AI platform.")
    parser.add_argument("--api-only", action="store_true", help="Run only FastAPI Uvicorn server.")
    parser.add_argument("--ui-only", action="store_true", help="Run only Streamlit dashboard.")
    args = parser.parse_args()

    ensure_directories()
    py_exe = sys.executable
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(PROJECT_ROOT))

    processes: list[subprocess.Popen] = []

    try:
        if not args.ui_only:
            api_cmd = [
                py_exe,
                "-m",
                "uvicorn",
                "backend.api:app",
                "--host",
                app_settings.api_host,
                "--port",
                str(app_settings.api_port),
            ]
            print(f"[VISIONGUARD AI] Starting FastAPI backend on {app_settings.api_base_url} ...")
            api_proc = subprocess.Popen(api_cmd, cwd=str(PROJECT_ROOT), env=env)
            processes.append(api_proc)

            if args.api_only:
                return api_proc.wait()

            if wait_for_api(app_settings.api_base_url):
                print("[VISIONGUARD AI] FastAPI backend is healthy.")
            else:
                print("[VISIONGUARD AI] Warning: API health check timed out; starting UI anyway.")

        ui_cmd = [
            py_exe,
            "-m",
            "streamlit",
            "run",
            str(Path("app") / "main.py"),
            "--server.port",
            str(app_settings.streamlit_port),
            "--server.headless",
            "true",
        ]
        print(
            f"[VISIONGUARD AI] Launching Streamlit dashboard at "
            f"http://127.0.0.1:{app_settings.streamlit_port} ..."
        )
        ui_proc = subprocess.Popen(ui_cmd, cwd=str(PROJECT_ROOT), env=env)
        processes.append(ui_proc)
        return ui_proc.wait()

    except KeyboardInterrupt:
        print("\n[VISIONGUARD AI] Shutting down services...")
        return 0
    finally:
        for proc in processes:
            if proc.poll() is None:
                try:
                    proc.send_signal(signal.SIGTERM)
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
