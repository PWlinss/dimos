# Copyright 2026 Dimensional Inc.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
from threading import Lock
from types import SimpleNamespace

import numpy as np

from dimos.web.websocket_vis.websocket_vis_module import WebsocketVisModule


def test_web_costmap_skips_unchanged_but_refreshes_after_connect(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr("dimos.web.websocket_vis.websocket_vis_module.time.monotonic", lambda: clock[0])
    obj = object.__new__(WebsocketVisModule)
    obj.state_lock = Lock()
    obj._costmap_lock = Lock()
    obj._costmap_interval = 0.5
    obj._last_costmap_at = 0.0
    obj._last_costmap_key = None
    obj._last_costmap_grid = None
    obj.costmap_encoder = SimpleNamespace(last_full_grid=None)
    obj.vis_state = {}
    emitted = []

    def process(msg):
        assert obj.state_lock.acquire(blocking=False)
        obj.state_lock.release()
        obj.costmap_encoder.last_full_grid = msg.grid.copy()
        return {"grid": msg.grid.tolist()}

    obj._process_costmap = process
    obj._emit = lambda event, data: emitted.append(data)
    msg = SimpleNamespace(grid=np.zeros((2, 2)), resolution=0.1,
                          origin=SimpleNamespace(position=SimpleNamespace(x=0, y=0)))
    obj._on_global_costmap(msg)
    msg.grid[0, 0] = 1
    clock[0] += 0.1
    obj._on_global_costmap(msg)
    assert len(emitted) == 1
    clock[0] += 0.5
    obj._on_global_costmap(msg)
    assert len(emitted) == 2
    clock[0] += 0.6
    obj._on_global_costmap(msg)
    assert len(emitted) == 2
    obj._reset_costmap_encoder()  # new client asks for a full map
    obj._on_global_costmap(msg)
    assert len(emitted) == 3
