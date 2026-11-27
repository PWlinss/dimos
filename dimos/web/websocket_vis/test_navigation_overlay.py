import json
import time
from types import SimpleNamespace
import numpy as np
from dimos.web.websocket_vis.navigation_overlay import navigation_overlay


def test_projection_and_suppression(tmp_path, monkeypatch):
    calibration = {"verified": True, "model": "pinhole", "width": 100, "height": 100,
                   "K": [[50, 0, 50], [0, 50, 50], [0, 0, 1]], "D": [],
                   "base_from_optical": np.eye(4).tolist(), "ground_z_base": 0}
    file = tmp_path / "calibration.json"
    file.write_text(json.dumps(calibration))
    monkeypatch.setenv("DIMOS_NX_VISUAL_CALIBRATION", str(file))
    monkeypatch.setenv("DIMOS_NX_WEB_CAMERA_FRAME", "camera")
    monkeypatch.delenv("DIMOS_NX_CORRECTED_NAV", raising=False)
    ts = time.time()
    tf = SimpleNamespace(get=lambda *args: SimpleNamespace(ts=ts, to_matrix=lambda: np.eye(4)))
    path = {"frame_id": "odom", "ts": ts, "points3d": [[0, 0, 2], [1, 0, 2]]}
    result = navigation_overlay(path, ts, "camera", (100, 100), tf)
    assert result["status"] == "verified" and len(result["lines"][0]) == 2
    path["ts"] = ts - 10
    assert navigation_overlay(path, ts, "camera", (100, 100), tf)["status"] == "verified"
    path["points3d"] = []
    assert navigation_overlay(path, ts, "camera", (100, 100), tf)["status"] == "no_active_path"
    path["points3d"] = [[0, 0, 2], [1, 0, 2]]
    assert navigation_overlay(path, ts, "other", (100, 100), tf)["lines"] == []
    calibration["verified"] = False
    file.write_text(json.dumps(calibration))
    assert navigation_overlay(path, ts, "camera", (100, 100), tf)["lines"] == []
