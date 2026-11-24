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

import json

from dimos.web.websocket_vis.battery_state import read_battery_state


def test_battery_snapshot_freshness_and_validation(tmp_path):
    path = tmp_path / "battery.json"

    def read():
        return read_battery_state(str(path), now_monotonic=20, current_boot_id="boot")

    assert not read()["ok"]
    snapshot = {"boot_id": "boot", "received_monotonic": 19, "soc_percent": 42}
    path.write_text(json.dumps(snapshot))
    assert read() == {"ok": True, "soc_percent": 42, "age_sec": 1, "error": None}
    for change in (
        {"soc_percent": 255},
        {"soc_percent": True},
        {"received_monotonic": 9},
        {"received_monotonic": 21},
        {"boot_id": "other"},
    ):
        path.write_text(json.dumps(snapshot | change))
        assert not read()["ok"]
