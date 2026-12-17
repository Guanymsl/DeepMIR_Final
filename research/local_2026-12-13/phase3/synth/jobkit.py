"""Helpers used inside jobs started by runner.py: heartbeat and completion marker."""
import os
import time
from pathlib import Path

_last = [0.0]


def hb(msg="", every=5.0):
    p = os.environ.get("JOB_HEARTBEAT")
    if not p or time.time() - _last[0] < every:
        return
    _last[0] = time.time()
    Path(p).write_text(f"{time.strftime('%H:%M:%S')} {msg}", encoding="utf-8")


def finish(msg="done"):
    p = os.environ.get("JOB_MARKER")
    if p:
        Path(p).write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", encoding="utf-8")
