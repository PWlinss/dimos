# Copyright 2025 Dimensional Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Read the latest local Go2 battery snapshot when it is fresh."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any

from dimos.web.websocket_vis.posture_state import _current_boot_id

DEFAULT_BATTERY_FILE = "/tmp/dimos_nx_battery_state.json"
MAX_BATTERY_AGE_SEC = 10.0


def read_battery_state(
    path: str | None = None,
    *,
    now_monotonic: float | None = None,
    current_boot_id: str | None = None,
) -> dict[str, Any]:
    state_path = path or os.environ.get("DIMOS_NX_BATTERY_STATE_FILE") or DEFAULT_BATTERY_FILE
    try:
        with Path(state_path).open(encoding="utf-8") as stream:
            snapshot = json.load(stream)
    except (OSError, json.JSONDecodeError):
        return _unknown("Battery snapshot is unavailable")
    if not isinstance(snapshot, dict):
        return _unknown("Battery snapshot is invalid")
    boot_id = _current_boot_id() if current_boot_id is None else current_boot_id
    if not boot_id or snapshot.get("boot_id") != boot_id:
        return _unknown("Battery snapshot belongs to another boot or boot ID is unavailable")
    soc = snapshot.get("soc_percent")
    received = snapshot.get("received_monotonic")
    if (
        isinstance(soc, bool)
        or not isinstance(soc, int)
        or not 0 <= soc <= 100
        or isinstance(received, bool)
        or not isinstance(received, (int, float))
        or not math.isfinite(received)
    ):
        return _unknown("Battery snapshot is invalid")
    age = (time.monotonic() if now_monotonic is None else now_monotonic) - received
    if not 0 <= age <= MAX_BATTERY_AGE_SEC:
        return _unknown("Battery snapshot is stale")
    return {"ok": True, "soc_percent": soc, "age_sec": age, "error": None}


def _unknown(error: str) -> dict[str, Any]:
    return {"ok": False, "soc_percent": None, "age_sec": None, "error": error}
