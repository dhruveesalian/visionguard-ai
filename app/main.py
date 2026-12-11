"""Streamlit entry point for VISIONGUARD AI."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path when invoked via `streamlit run app/main.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.dashboard import run_dashboard  # noqa: E402

if __name__ == "__main__":
    run_dashboard()
