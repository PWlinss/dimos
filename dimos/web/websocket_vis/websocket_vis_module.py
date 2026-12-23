#!/usr/bin/env python3

# Copyright 2025-2026 Dimensional Inc.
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

"""
WebSocket Visualization Module for Dimos navigation and mapping.

This module provides a WebSocket data server for real-time visualization.
The frontend is served from a separate HTML file.
"""

import asyncio
import os
from pathlib import Path as FilePath
import threading
import time
from typing import Any
import webbrowser

from dimos_lcm.std_msgs import Bool  # type: ignore[import-untyped]
from reactivex.disposable import Disposable
import socketio  # type: ignore[import-untyped]
import numpy as np
from starlette.applications import Starlette
from starlette.responses import FileResponse, RedirectResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

from dimos.utils.data import get_data

# Path to the frontend HTML templates and command-center build
_TEMPLATES_DIR = FilePath(__file__).parent.parent / "templates"
_DASHBOARD_HTML = _TEMPLATES_DIR / "rerun_dashboard.html"
_COMMAND_CENTER_DIR = (
    FilePath(__file__).parent.parent / "command-center-extension" / "dist-standalone"
)

from dimos.core.core import rpc
from dimos.core.global_config import GlobalConfig, global_config
from dimos.core.module import Module
from dimos.core.stream import In, Out
from dimos.mapping.occupancy.gradient import gradient
from dimos.mapping.occupancy.inflation import simple_inflate
from dimos.mapping.types import LatLon
from dimos.msgs.geometry_msgs import PoseStamped, Twist, TwistStamped, Vector3
from dimos.msgs.nav_msgs import OccupancyGrid, Path
from dimos.utils.logging_config import setup_logger

from .optimized_costmap import OptimizedCostmapEncoder

logger = setup_logger()

_browser_open_lock = threading.Lock()
_browser_opened = False


def _valid_control_numbers(values: tuple[Any, ...]) -> bool:
    # Control messages can be encoded by transports using float32.
    return all(type(value) in (int, float) and -3.4e38 <= value <= 3.4e38 for value in values)


class WebsocketVisModule(Module):
    """
    WebSocket-based visualization module for real-time navigation data.

    This module provides a web interface for visualizing:
    - Robot position and orientation
    - Navigation paths
    - Costmaps
    - Interactive goal setting via mouse clicks

    Inputs:
        - robot_pose: Current robot position
        - path: Navigation path
        - global_costmap: Global costmap for visualization

    Outputs:
        - click_goal: Goal position from user clicks
    """

    # LCM inputs
    odom: In[PoseStamped]
    gps_location: In[LatLon]
    path: In[Path]
    global_costmap: In[OccupancyGrid]

    # LCM outputs
    goal_request: Out[PoseStamped]
    gps_goal: Out[LatLon]
    explore_cmd: Out[Bool]
    stop_explore_cmd: Out[Bool]
    cmd_vel: Out[Twist]
    movecmd_stamped: Out[TwistStamped]

    def __init__(
        self,
        port: int = 7779,
        cfg: GlobalConfig = global_config,
        *,
        goal_frame_id: str = "world",
        **kwargs: Any,
    ) -> None:
        """Initialize the WebSocket visualization module.

        Args:
            port: Port to run the web server on
            cfg: Optional global config for viewer settings
        """
        super().__init__(**kwargs)
        self._global_config = cfg
        self.goal_frame_id = goal_frame_id

        self.port = port
        self._uvicorn_server_thread: threading.Thread | None = None
        self.sio: socketio.AsyncServer | None = None
        self.app = None
        self._broadcast_loop: asyncio.AbstractEventLoop | None = None
        self._uvicorn_server: uvicorn.Server | None = None

        self.vis_state = {}  # type: ignore[var-annotated]
        self.state_lock = threading.Lock()
        self._costmap_lock = threading.Lock()
        self.costmap_encoder = OptimizedCostmapEncoder(chunk_size=64)
        self._costmap_interval = float(os.getenv("DIMOS_NX_WEB_MAP_INTERVAL", "0"))
        self._last_costmap_at = 0.0
        self._last_costmap_key = None
        self._last_costmap_grid = None

        # Track GPS goal points for visualization
        self.gps_goal_points: list[dict[str, float]] = []
        logger.info(
            f"WebSocket visualization module initialized on port {port}, GPS goal tracking enabled"
        )

    async def _start_broadcast(self) -> None:
        # Engine.IO queues and their waiting senders belong to Uvicorn's loop.
        self._camera_lock = threading.Lock()
        self._pending_camera: Any = None
        self._camera_scheduled = False
        self._camera_sender: asyncio.Task[None] | None = None
        self._broadcast_loop = asyncio.get_running_loop()

    async def _stop_broadcast(self) -> None:
        self._broadcast_loop = None
        if self._camera_sender is not None:
            self._camera_sender.cancel()
            await asyncio.gather(self._camera_sender, return_exceptions=True)
        with self._camera_lock:
            self._pending_camera = None
            self._camera_scheduled = False
        if self.sio is not None:
            await self.sio.shutdown()

    @rpc
    def start(self) -> None:
        super().start()

        self._create_server()

        self._uvicorn_server_thread = threading.Thread(target=self._run_uvicorn_server, daemon=True)
        self._uvicorn_server_thread.start()

        # Auto-open browser only for rerun-web (dashboard with Rerun iframe + command center)
        # For rerun and foxglove, users access the command center manually if needed
        if self._global_config.viewer == "rerun-web":
            url = f"http://localhost:{self.port}/"
            logger.info(f"Dimensional Command Center: {url}")

            global _browser_opened
            with _browser_open_lock:
                if not _browser_opened:
                    try:
                        webbrowser.open_new_tab(url)
                        _browser_opened = True
                    except Exception as e:
                        logger.debug(f"Failed to open browser: {e}")

        try:
            unsub = self.odom.subscribe(self._on_robot_pose)
            self._disposables.add(Disposable(unsub))
        except Exception:
            ...

        try:
            unsub = self.gps_location.subscribe(self._on_gps_location)
            self._disposables.add(Disposable(unsub))
        except Exception:
            ...

        try:
            unsub = self.path.subscribe(self._on_path)
            self._disposables.add(Disposable(unsub))
        except Exception:
            ...

        try:
            unsub = self.global_costmap.subscribe(self._on_global_costmap)
            self._disposables.add(Disposable(unsub))
        except Exception:
            ...

    @rpc
    def stop(self) -> None:
        if getattr(self, "_ws_stopped", False):
            return
        self._ws_stopped = True

        if self._uvicorn_server:
            self._uvicorn_server.should_exit = True

        if self._uvicorn_server_thread and self._uvicorn_server_thread.is_alive():
            self._uvicorn_server_thread.join(timeout=2.0)

        super().stop()

    @rpc
    def set_gps_travel_goal_points(self, points: list[LatLon]) -> None:
        json_points = [{"lat": x.lat, "lon": x.lon} for x in points]
        self.vis_state["gps_travel_goal_points"] = json_points
        self._emit("gps_travel_goal_points", json_points)

    def _create_server(self) -> None:
        # Create SocketIO server
        self.sio = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins="*")

        async def serve_index(request):  # type: ignore[no-untyped-def]
            """Serve appropriate HTML based on viewer mode."""
            # If running native Rerun, redirect to standalone command center
            if self._global_config.viewer != "rerun-web":
                return RedirectResponse(url="/command-center")

            # Otherwise serve full dashboard with Rerun iframe
            return FileResponse(_DASHBOARD_HTML, media_type="text/html")

        async def serve_command_center(request):  # type: ignore[no-untyped-def]
            """Serve the command center 2D visualization (built React app)."""
            local_index = _COMMAND_CENTER_DIR / "index.html"
            if local_index.is_file():
                return FileResponse(local_index, media_type="text/html")
            index_file = get_data("command_center.html")
            if index_file.exists():
                return FileResponse(index_file, media_type="text/html")
            else:
                return Response(
                    content="Command center not built. Run: cd dimos/web/command-center-extension && npm install && npm run build:standalone",
                    status_code=503,
                    media_type="text/plain",
                )

        routes = [
            Route("/", serve_index),
            Route("/command-center", serve_command_center),
            Mount(
                "/assets",
                StaticFiles(directory=_COMMAND_CENTER_DIR / "assets", check_dir=False),
                name="command-center-assets",
            ),
        ]

        starlette_app = Starlette(routes=routes)

        self.app = socketio.ASGIApp(
            self.sio, starlette_app, on_startup=self._start_broadcast, on_shutdown=self._stop_broadcast
        )

        # Register SocketIO event handlers
        @self.sio.event  # type: ignore[untyped-decorator]
        async def connect(sid, environ, _auth=None, *, client_state=None) -> None:  # type: ignore[no-untyped-def]
            with self.state_lock:
                current_state = dict(self.vis_state)
            if client_state is not None:
                current_state.update(client_state)

            # Include GPS goal points in the initial state
            if self.gps_goal_points:
                current_state["gps_travel_goal_points"] = self.gps_goal_points

            # Force full costmap update on new connection
            await asyncio.to_thread(self._reset_costmap_encoder)

            await self.sio.emit("full_state", current_state, room=sid)  # type: ignore[union-attr]
            logger.info(
                f"Client {sid} connected, sent state with {len(self.gps_goal_points)} GPS goal points"
            )

        @self.sio.event  # type: ignore[untyped-decorator]
        async def click(sid, position) -> None:  # type: ignore[no-untyped-def]
            if not isinstance(position, (list, tuple)) or len(position) != 2:
                return
            if not _valid_control_numbers(tuple(position)):
                return
            goal = PoseStamped(
                position=(position[0], position[1], 0),
                orientation=(0, 0, 0, 1),  # Default orientation
                frame_id=self.goal_frame_id,
            )
            self.goal_request.publish(goal)
            logger.info(
                "Click goal published", x=round(goal.position.x, 3), y=round(goal.position.y, 3)
            )

        @self.sio.event  # type: ignore[untyped-decorator]
        async def gps_goal(sid: str, goal: dict[str, float]) -> None:
            if not isinstance(goal, dict):
                return
            lat, lon = goal.get("lat"), goal.get("lon")
            if lat is None or lon is None or not _valid_control_numbers((lat, lon)):
                return
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                return
            goal = {"lat": lat, "lon": lon}
            logger.info(f"Received GPS goal: {goal}")

            # Publish the goal to LCM
            self.gps_goal.publish(LatLon(lat=goal["lat"], lon=goal["lon"]))

            # Add to goal points list for visualization
            self.gps_goal_points.append(goal)
            logger.info(f"Added GPS goal to list. Total goals: {len(self.gps_goal_points)}")

            # Emit updated goal points back to all connected clients
            if self.sio is not None:
                await self.sio.emit("gps_travel_goal_points", self.gps_goal_points)
            logger.debug(
                f"Emitted gps_travel_goal_points with {len(self.gps_goal_points)} points: {self.gps_goal_points}"
            )

        @self.sio.event  # type: ignore[untyped-decorator]
        async def start_explore(sid: str) -> None:
            logger.info("Starting exploration")
            self.explore_cmd.publish(Bool(data=True))

        @self.sio.event  # type: ignore[untyped-decorator]
        async def stop_explore(sid) -> None:  # type: ignore[no-untyped-def]
            logger.info("Stopping exploration")
            self.stop_explore_cmd.publish(Bool(data=True))

        @self.sio.event  # type: ignore[untyped-decorator]
        async def clear_gps_goals(sid: str) -> None:
            logger.info("Clearing all GPS goal points")
            self.gps_goal_points.clear()
            if self.sio is not None:
                await self.sio.emit("gps_travel_goal_points", self.gps_goal_points)
            logger.info("GPS goal points cleared and updated clients")

        @self.sio.event  # type: ignore[untyped-decorator]
        async def move_command(sid: str, data: dict[str, Any]) -> None:
            if not isinstance(data, dict):
                return
            linear, angular = data.get("linear"), data.get("angular")
            if not isinstance(linear, dict) or not isinstance(angular, dict):
                return
            linear_values = (linear.get("x"), linear.get("y"), linear.get("z"))
            angular_values = (angular.get("x"), angular.get("y"), angular.get("z"))
            if not _valid_control_numbers(linear_values + angular_values):
                return
            linear_vector = Vector3(*linear_values)
            angular_vector = Vector3(*angular_values)
            # Publish Twist if transport is configured
            if self.cmd_vel and self.cmd_vel.transport:
                twist = Twist(linear=linear_vector, angular=angular_vector)
                self.cmd_vel.publish(twist)

            # Publish TwistStamped if transport is configured
            if self.movecmd_stamped and self.movecmd_stamped.transport:
                twist_stamped = TwistStamped(
                    ts=time.time(),
                    frame_id="base_link",
                    linear=linear_vector,
                    angular=angular_vector,
                )
                self.movecmd_stamped.publish(twist_stamped)

    def _run_uvicorn_server(self) -> None:
        config = uvicorn.Config(
            self.app,  # type: ignore[arg-type]
            host="0.0.0.0",
            port=self.port,
            log_level="error",  # Reduce verbosity
        )
        self._uvicorn_server = uvicorn.Server(config)
        self._uvicorn_server.run()

    def _on_robot_pose(self, msg: PoseStamped) -> None:
        pose_data = {"type": "vector", "c": [msg.position.x, msg.position.y, msg.position.z]}
        self.vis_state["robot_pose"] = pose_data
        self._emit("robot_pose", pose_data)

    def _on_gps_location(self, msg: LatLon) -> None:
        pose_data = {"lat": msg.lat, "lon": msg.lon}
        self.vis_state["gps_location"] = pose_data
        self._emit("gps_location", pose_data)

    def _on_path(self, msg: Path) -> None:
        points = [[pose.position.x, pose.position.y] for pose in msg.poses]
        poses = msg.poses
        if len(poses) > 256:
            poses = [poses[round(i * (len(poses) - 1) / 255)] for i in range(256)]
        points3d = [[pose.position.x, pose.position.y, pose.position.z] for pose in poses]
        path_data = {"type": "path", "points": points, "points3d": points3d, "frame_id": msg.frame_id, "ts": msg.ts}
        self.vis_state["path"] = path_data
        self._emit("path", path_data)

    def _reset_costmap_encoder(self) -> None:
        with self._costmap_lock:
            self.costmap_encoder.last_full_grid = None

    def _on_global_costmap(self, msg: OccupancyGrid) -> None:
        now = time.monotonic()
        with self._costmap_lock:
            force_full = self.costmap_encoder.last_full_grid is None
            if not force_full and now - self._last_costmap_at < self._costmap_interval:
                return
            key = (msg.resolution, msg.origin.position.x, msg.origin.position.y)
            if (self._costmap_interval > 0 and not force_full and key == self._last_costmap_key
                and np.array_equal(msg.grid, self._last_costmap_grid)):
                return
            costmap_data = self._process_costmap(msg)
            with self.state_lock:
                self.vis_state["costmap"] = costmap_data
            self._last_costmap_at = now
            self._last_costmap_key = key
            self._last_costmap_grid = msg.grid.copy() if self._costmap_interval > 0 else None
        self._emit("costmap", costmap_data)

    def _process_costmap(self, costmap: OccupancyGrid) -> dict[str, Any]:
        """Convert OccupancyGrid to visualization format."""
        costmap = gradient(simple_inflate(costmap, 0.1), max_distance=1.0)
        grid_data = self.costmap_encoder.encode_costmap(costmap.grid)

        return {
            "type": "costmap",
            "grid": grid_data,
            "origin": {
                "type": "vector",
                "c": [costmap.origin.position.x, costmap.origin.position.y, 0],
            },
            "resolution": costmap.resolution,
            "origin_theta": 0,  # Assuming no rotation for now
        }

    def _emit(self, event: str, data: Any) -> None:
        loop = self._broadcast_loop
        if loop is None or loop.is_closed() or self.sio is None:
            return
        if event != "camera_frame":
            # Preserve every map delta, path and control update independently.
            send = self.sio.emit(event, data)
            try:
                asyncio.run_coroutine_threadsafe(send, loop)
            except RuntimeError:
                send.close()
                if not loop.is_closed():
                    raise
            return
        # Coalesce before crossing threads, including when the ASGI loop is busy.
        with self._camera_lock:
            if loop is not self._broadcast_loop:
                return
            self._pending_camera = data
            if self._camera_scheduled:
                return
            self._camera_scheduled = True
            try:
                loop.call_soon_threadsafe(self._start_camera_sender)
            except RuntimeError:
                self._camera_scheduled = False
                self._pending_camera = None
                if not loop.is_closed():
                    raise

    def _start_camera_sender(self) -> None:
        if self._broadcast_loop is asyncio.get_running_loop():
            self._camera_sender = asyncio.create_task(self._send_latest_camera())

    async def _send_latest_camera(self) -> None:
        assert self.sio is not None
        while self._broadcast_loop is not None:
            with self._camera_lock:
                frame, self._pending_camera = self._pending_camera, None
                if frame is None:
                    self._camera_scheduled = False
                    return
            try:
                # Socket.IO emit enqueues rather than waiting for network delivery.
                # Skip a backed-up transport for this frame only, never drain its queue.
                skip = []
                for sid, engine_id in self.sio.manager.get_participants("/", None):
                    transport = self.sio.eio.sockets.get(engine_id)
                    if transport is None or transport.queue.qsize() >= 2:
                        skip.append(sid)
                await self.sio.emit("camera_frame", frame, skip_sid=skip)
            except Exception:
                logger.exception("Camera broadcast failed")
            await asyncio.sleep(0)


websocket_vis = WebsocketVisModule.blueprint

__all__ = ["WebsocketVisModule", "websocket_vis"]
