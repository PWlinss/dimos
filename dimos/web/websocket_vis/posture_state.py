"""Read a fresh native Unitree SportModeState mode snapshot, if available."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any


DEFAULT_SPORT_MODE_FILE = "/tmp/dimos_nx_sport_mode.json"
MAX_SPORT_MODE_AGE_SEC = 1.0
SPORT_MODE_LABELS = {
    0: "idle",
    1: "balance_stand",
    2: "pose",
    3: "locomotion",
    5: "lying",
    6: "joint_lock",
    7: "damping",
    8: "recovery_stand",
    10: "sit",
}


def read_posture_state(
    path: str | None = None,
    *,
    now_monotonic: float | None = None,
    current_boot_id: str | None = None,
) -> dict[str, Any]:
    state_path = path or os.environ.get("DIMOS_NX_SPORT_MODE_FILE", DEFAULT_SPORT_MODE_FILE)
    try:
        with Path(state_path).open(encoding="utf-8") as stream:
            snapshot = json.load(stream)
    except (OSError, json.JSONDecodeError):
        return _unknown("SportModeState mode snapshot is unavailable")

    if not isinstance(snapshot, dict):
        return _unknown("SportModeState mode snapshot is invalid")
    boot_id = _current_boot_id() if current_boot_id is None else current_boot_id
    if not boot_id or snapshot.get("boot_id") != boot_id:
        return _unknown("SportModeState mode snapshot belongs to another boot or boot ID is unavailable")
    mode = snapshot.get("mode")
    received = snapshot.get("received_monotonic")
    stamp = snapshot.get("source_stamp")
    if (
        isinstance(mode, bool)
        or not isinstance(mode, int)
        or isinstance(received, bool)
        or not isinstance(received, (int, float))
        or not math.isfinite(received)
        or not isinstance(stamp, dict)
        or isinstance(stamp.get("sec"), bool)
        or not isinstance(stamp.get("sec"), int)
        or stamp["sec"] <= 0
        or isinstance(stamp.get("nanosec"), bool)
        or not isinstance(stamp.get("nanosec"), int)
        or not 0 <= stamp["nanosec"] <= 999_999_999
    ):
        return _unknown("SportModeState mode snapshot is invalid")

    now = time.monotonic() if now_monotonic is None else now_monotonic
    age = now - received
    if not 0 <= age <= MAX_SPORT_MODE_AGE_SEC:
        return _unknown("SportModeState mode snapshot is stale")
    height = snapshot.get("body_height")
    if isinstance(height, bool) or not isinstance(height, (int, float)) or not math.isfinite(height):
        return _unknown("Robot body height is unavailable")
    if 0.04 <= height <= 0.12:
        return {"ok": True, "state": "estimated_lying", "mode": mode, "body_height": height}
    if 0.25 <= height <= 0.45:
        return {"ok": True, "state": "estimated_standing", "mode": mode, "body_height": height}
    return _unknown("Robot posture is uncertain at this height")


def _unknown(error: str) -> dict[str, Any]:
    return {"ok": False, "state": "unknown", "error": error}


def _current_boot_id() -> str | None:
    try:
        value = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    except OSError:
        return None
    return value or None
