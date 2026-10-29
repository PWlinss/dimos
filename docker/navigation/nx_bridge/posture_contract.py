"""Allowlisted Unitree Sport API mapping for the local posture gateway."""

from __future__ import annotations

from typing import Any


POSTURE_API_IDS = {"stand": 1004, "sit": 1005}


def posture_api_id(command: Any) -> int | None:
    if not isinstance(command, dict) or set(command) != {"action"}:
        return None
    action = command["action"]
    return POSTURE_API_IDS.get(action) if isinstance(action, str) else None
