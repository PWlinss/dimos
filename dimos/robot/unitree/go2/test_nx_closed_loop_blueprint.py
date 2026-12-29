# Copyright 2026 Dimensional Inc.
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

"""Static wiring checks; never build modules or connect to the robot."""

import asyncio
from inspect import getfile
from pathlib import Path
import pickle
from runpy import run_path
from types import SimpleNamespace

import pytest

from dimos.agents.agent import Agent
from dimos.agents.skills.navigation import NavigationSkillContainer
from dimos.agents.skills.nx_closed_loop import NXClosedLoopNavigationSkillContainer
from dimos.agents.skills.nx_read_only import NavigationSnapshotSpec, NXReadOnlySkill
from dimos.core.module import ModuleConfig
from dimos.core.transport import LCMTransport
from dimos.mapping.nx_scenes import prepare_selected, select_scene
from dimos.mapping.odom_tf_relay import OdomTFRelay
from dimos.msgs.nav_msgs import OccupancyGrid
from dimos.msgs.sensor_msgs import Image, PointCloud2
from dimos.navigation.frontier_exploration import WavefrontFrontierExplorer
from dimos.perception.spatial_perception import SpatialMemory
from dimos.robot.unitree.go2.blueprints.agentic.unitree_go2_nx_closed_loop import (
    NXClosedLoopWebModule,
    unitree_go2_nx_closed_loop,
)
from dimos.spec.utils import spec_structural_compliance
from dimos.visualization.rerun.bridge import RerunBridgeModule
from dimos.web.websocket_vis.agent_memory import ContextTurnAgentSpec

_CONTEXT_TOOLS = {"recall_task_history", "remember_current_observation", "repeat_previous_patrol"}


def test_closed_loop_composes_existing_stack_without_legacy_motion_skills() -> None:
    blueprint = unitree_go2_nx_closed_loop
    blueprint._verify_no_name_conflicts()
    atoms = {atom.module: atom for atom in blueprint._active_blueprints}
    assert NXClosedLoopNavigationSkillContainer in atoms
    assert NavigationSkillContainer not in atoms
    assert WavefrontFrontierExplorer not in atoms
    assert RerunBridgeModule not in atoms
    assert NXClosedLoopWebModule in atoms
    assert atoms[SpatialMemory].kwargs["new_memory"] is False
    assert atoms[SpatialMemory].kwargs["world_frame_id"] == "odom"
    assert atoms[SpatialMemory].kwargs["task_event_path"] == ""
    assert atoms[OdomTFRelay].kwargs["world_frame_id"] == "odom"
    assert atoms[NXClosedLoopNavigationSkillContainer].kwargs["goal_frame_id"] == "odom"
    assert atoms[NXClosedLoopNavigationSkillContainer].kwargs["verifier_model"] == atoms[Agent].kwargs["model"]
    for module in (Agent, NXClosedLoopNavigationSkillContainer, NXClosedLoopWebModule):
        assert atoms[module].kwargs["context_memory_enabled"] is False
    assert all(ref.spec is not ContextTurnAgentSpec for ref in atoms[NXClosedLoopWebModule].module_refs)


def test_closed_loop_exposes_only_task_tools_and_prompt_describes_feedback() -> None:
    atoms = unitree_go2_nx_closed_loop._active_blueprints
    instances = [object.__new__(cls) for cls in (NXClosedLoopNavigationSkillContainer, NXReadOnlySkill)]
    for instance in instances:
        instance.config = ModuleConfig()
        instance._tf = SimpleNamespace()
    instances[0]._context_memory_enabled = False
    skills = {skill.func_name for instance in instances for skill in instance.get_skills()}
    static_names = {
        name
        for atom in atoms
        for name in dir(atom.module)
        if getattr(getattr(atom.module, name), "__skill__", False)
    }
    assert static_names - _CONTEXT_TOOLS - {"query_semantic_map"} == skills
    assert "query_semantic_map" not in skills
    instances[0]._area_memory = object()
    assert "query_semantic_map" in {s.func_name for s in instances[0].get_skills()}
    assert skills == {
        "start_navigation_task",
        "start_patrol",
        "start_pit_patrol",
        "start_pit_perimeter",
        "inspect_current_view",
        "get_robot_status",
        "navigate_to_visual_point",
        "navigate_with_text",
        "search_memory",
        "search_frontiers",
        "navigate_to_candidate",
        "move_relative",
        "observe",
        "finish_navigation_task",
        "inspect_arrival",
        "stop_navigation",
        "get_navigation_state",
        "list_saved_places",
        "tag_location",
    }
    prompt = next(atom for atom in atoms if atom.module is Agent).kwargs["system_prompt"]
    assert all(name in prompt for name in skills)
    assert all(name not in prompt for name in _CONTEXT_TOOLS)
    assert "observation_id" in prompt and "asynchronous segment result" in prompt
    assert "latest fresh image" in prompt and "geometric arrival" in prompt
    assert "begin_exploration" not in skills and "end_exploration" not in skills
    assert "never silently restart" in prompt
    assert "do not call start_navigation_task separately" in prompt
    assert "starts the next point or finishes the patrol" in prompt


@pytest.mark.parametrize("enabled", [False, True])
def test_semantic_blueprint_switch(monkeypatch, tmp_path, enabled):
    monkeypatch.delenv("DIMOS_NX_CORRECTED_NAV", raising=False)
    monkeypatch.delenv("DIMOS_NX_SEMANTIC_EXPLORATION", raising=False)
    monkeypatch.setenv("DIMOS_NX_SCENE_MEMORY", str(tmp_path))
    if not enabled:
        monkeypatch.setenv("DIMOS_NX_SEMANTIC_EXPLORATION", "0")
    loaded = run_path(getfile(NXClosedLoopWebModule))
    atoms = {atom.module: atom for atom in loaded["unitree_go2_nx_closed_loop"]._active_blueprints}
    config = atoms[NXClosedLoopNavigationSkillContainer].kwargs
    assert config["semantic_exploration"] is enabled
    assert config["area_directory"] == atoms[loaded["NXClosedLoopWebModule"]].kwargs["area_directory"]
    assert config["area_directory"] == str(tmp_path)
    assert ("query_semantic_map" in atoms[Agent].kwargs["system_prompt"]) is enabled


def test_context_blueprint_enables_private_wiring_and_scene_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = tmp_path / "hall"
    (scene / "memory").mkdir(parents=True)
    (scene / "map.npz").touch()
    (scene / "manifest.json").touch()
    (scene / "memory" / "visual_memory.pkl").touch()
    monkeypatch.delenv("DIMOS_NX_CORRECTED_NAV", raising=False)
    select_scene("hall", tmp_path)
    paths = prepare_selected(tmp_path)
    assert paths is not None
    monkeypatch.setenv("DIMOS_NX_SCENE_MAP", paths[0])
    monkeypatch.setenv("DIMOS_NX_SCENE_MEMORY", paths[1])
    monkeypatch.setenv("DIMOS_NX_AGENT_CONTEXT_MEMORY", "1")

    loaded = run_path(getfile(NXClosedLoopWebModule))
    blueprint = loaded["unitree_go2_nx_closed_loop"]
    web_module = loaded["NXClosedLoopWebModule"]
    atoms = {atom.module: atom for atom in blueprint._active_blueprints}
    blueprint._verify_no_name_conflicts()
    for module in (Agent, NXClosedLoopNavigationSkillContainer, web_module):
        assert atoms[module].kwargs["context_memory_enabled"] is True
    assert atoms[Agent].kwargs["reset_history_on_human_input"] is True
    assert all(name in atoms[Agent].kwargs["system_prompt"] for name in _CONTEXT_TOOLS)
    assert atoms[SpatialMemory].kwargs["task_event_path"] == str(scene / "task_events.json")

    nav_skill = object.__new__(NXClosedLoopNavigationSkillContainer)
    nav_skill.config = ModuleConfig()
    nav_skill._tf = SimpleNamespace()
    nav_skill._context_memory_enabled = True
    assert _CONTEXT_TOOLS <= {skill.func_name for skill in nav_skill.get_skills()}

    web_refs = {ref.name: ref.spec for ref in atoms[web_module].module_refs}
    assert web_refs["_context_agent"] is ContextTurnAgentSpec
    for ref, provider in (
        ("_context_agent", Agent),
        ("_private_navigation", NXClosedLoopNavigationSkillContainer),
    ):
        assert [module for module in atoms if spec_structural_compliance(module, web_refs[ref])] == [
            provider
        ]
    web = object.__new__(web_module)
    web._private_navigation = SimpleNamespace(
        get_private_navigation_snapshot=lambda owner: {"owner": owner}
    )
    assert web.read_private_navigation_snapshot("a" * 64) == {"owner": "a" * 64}


def test_all_typed_module_refs_resolve_to_one_active_implementation() -> None:
    atoms = unitree_go2_nx_closed_loop._active_blueprints
    navigation = next(atom for atom in atoms if atom.module is NXClosedLoopNavigationSkillContainer)
    read_only = next(atom for atom in atoms if atom.module is NXReadOnlySkill)
    assert any(ref.spec is NavigationSnapshotSpec for ref in read_only.module_refs)
    assert spec_structural_compliance(NXClosedLoopNavigationSkillContainer, NavigationSnapshotSpec)
    assert len(navigation.module_refs) >= 3  # memory, planner and Agent callback
    assert {stream.name for stream in navigation.streams} >= {"odom", "color_image"}
    for atom in atoms:
        for reference in atom.module_refs:
            candidates = [
                other.module
                for other in atoms
                if other.module is not atom.module
                and spec_structural_compliance(other.module, reference.spec)
            ]
            assert len(candidates) == 1, (atom.module, reference, candidates)


def test_web_stop_button_cancels_task_without_agent_or_ros() -> None:
    class FakeNavigation:
        calls = 0

        def stop_navigation(self) -> str:
            self.calls += 1
            return "Stopped"

    web = object.__new__(NXClosedLoopWebModule)
    navigation = FakeNavigation()
    web._navigation = navigation
    web._create_server()
    asyncio.run(web.sio.handlers["/"]["stop_explore"]("test-client"))
    assert navigation.calls == 1


def test_nx_snapshot_transports_keep_latest_queue_after_worker_serialization() -> None:
    assert LCMTransport("/default_test", Image).lcm.config.queue_capacity == 10000
    transports = unitree_go2_nx_closed_loop.transport_map
    for name, msg_type in (("lidar", PointCloud2), ("color_image", Image), ("global_map", PointCloud2),
                           ("global_costmap", OccupancyGrid)):
        restored = pickle.loads(pickle.dumps(transports[(name, msg_type)]))
        assert restored.lcm.config.queue_capacity == 1


def test_closed_loop_disables_raw_lidar_visualization() -> None:
    from dimos.mapping.odom_pointcloud_transform import OdomPointCloudTransformer

    atoms = unitree_go2_nx_closed_loop._active_blueprints
    transformer = next(atom for atom in atoms if atom.module is OdomPointCloudTransformer)
    assert transformer.kwargs["publish_raw_lidar"] is False


def test_voxel_latest_frame_worker_drops_backlog() -> None:
    import threading
    from types import SimpleNamespace
    from dimos.mapping.voxels import VoxelGridMapper

    mapper = object.__new__(VoxelGridMapper)
    mapper._frame_condition = threading.Condition()
    mapper._pending_frame = None
    mapper._frame_stopping = False
    entered, release, done = threading.Event(), threading.Event(), threading.Event()
    received = []

    def slow(frame):
        received.append(frame.ts)
        if len(received) == 1:
            entered.set()
            release.wait(3)
        elif frame.ts == 120:
            raise ValueError("bad frame")
        else:
            done.set()

    mapper._on_frame = slow
    worker = threading.Thread(target=mapper._frame_loop)
    worker.start()
    try:
        mapper._queue_frame(SimpleNamespace(ts=100))
        assert entered.wait(3)
        for ts in range(101, 121):
            mapper._queue_frame(SimpleNamespace(ts=ts))
        release.set()
        import time
        deadline = time.monotonic() + 3
        while len(received) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert received == [100, 120]
        mapper._queue_frame(SimpleNamespace(ts=121))
        assert done.wait(3)
        assert received == [100, 120, 121]
    finally:
        with mapper._frame_condition:
            mapper._frame_stopping = True
            mapper._frame_condition.notify()
        worker.join(3)
        assert not worker.is_alive()


def test_cancel_blocks_send_until_navigation_cancelled() -> None:
    import threading
    from types import SimpleNamespace

    calls = []
    entered, release = threading.Event(), threading.Event()

    def stop():
        calls.append("stop")
        entered.set()
        assert release.wait(3)

    web = object.__new__(NXClosedLoopWebModule)
    web._cancel_lock = asyncio.Lock()
    web._cancel_pending = False
    web.state_lock = threading.RLock()
    web._agent_idle = False
    web._navigation = SimpleNamespace(
        fence_agent_turn=lambda: calls.append("fence"),
        cancel_agent_navigation=stop,
    )
    web._cancel_agent = SimpleNamespace(cancel_current_turn=lambda: calls.append("cancel"))

    async def run() -> None:
        task = asyncio.create_task(web._on_agent_cancel("sid", {}))
        assert await asyncio.to_thread(entered.wait, 3)
        assert calls == ["fence", "cancel", "stop"]
        assert not (await web._on_agent_send("sid", {"text": "new"}))["ok"]
        assert not task.done()
        release.set()
        assert await task == {"ok": True}
        assert web._agent_idle is False
        assert not web._cancel_pending

    asyncio.run(run())


def test_nx_runtime_specs_match_rpc_annotations() -> None:
    from dimos.agents.skills.nx_closed_loop import SpatialMemorySpec, VisualGoalSpec
    from dimos.navigation.nx_visual_goal_module import NxVisualGoalModule
    from dimos.robot.unitree.go2.blueprints.agentic.unitree_go2_nx_closed_loop import (
        ClosedLoopStopSpec, PrivateNavigationSnapshotSpec,
    )
    from dimos.spec.utils import spec_annotation_compliance
    from dimos.web.websocket_vis.agent_memory import SpatialVisualizationSpec

    for module, spec in (
        (SpatialMemory, SpatialMemorySpec), (SpatialMemory, SpatialVisualizationSpec),
        (NxVisualGoalModule, VisualGoalSpec), (NXClosedLoopNavigationSkillContainer, ClosedLoopStopSpec),
        (NXClosedLoopNavigationSkillContainer, PrivateNavigationSnapshotSpec),
    ):
        assert spec_annotation_compliance(module, spec), spec
