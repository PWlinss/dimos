"""Offline camera → NX skill → costmap RPC → ranked candidates and scene restore."""

import json
import math
from types import SimpleNamespace
import time

import numpy as np
import pytest

from dimos.agents.skills.test_nx_closed_loop import _skill
from dimos.mapping.nx_scenes import prepare_selected, save_scene, select_scene
from dimos.mapping.test_nx_scenes import Mapper, Memory
from dimos.msgs.geometry_msgs import Pose
from dimos.msgs.nav_msgs import OccupancyGrid
from dimos.navigation.nx_semantic_exploration import rank_frontiers
from dimos.navigation.nx_visual_goal_module import NxVisualGoalModule
from dimos.perception.nx_semantic_memory import AreaMemory, parse_view

CAPTION = '{"left":[],"center":["施工围挡","挖掘机"],"right":[],"hints":["围挡"]}'


def camera_pose():
    return dict(x=0., y=0., yaw=0., z=0., frame_id="odom", ts=time.time())


def geometry():
    module = object.__new__(NxVisualGoalModule)
    module.world_frame_id = "odom"
    module._global_config = SimpleNamespace(robot_rotation_diameter=0.7)
    grid = np.zeros((80, 100), dtype=np.int8)
    grid[:, :12] = -1
    grid[26:54, 88:] = -1
    module._costmap = OccupancyGrid(grid=grid, resolution=0.1, origin=Pose(-5, -4, 0),
                                    frame_id="odom", ts=time.time())
    return module


def search(tmp_path, monkeypatch, reply, pit=False):
    monkeypatch.setenv("DIMOS_NX_NAVIGATION_LOG_DIR", str(tmp_path))
    skill = _skill()
    skill._expire_task = lambda task: None
    skill._area_memory = AreaMemory(tmp_path)
    skill._verifier_model = "fake"
    skill._pit_patrol_timeout_sec = 60
    skill._pit_patrol_max_steps = 60
    skill._visual_goal = geometry()
    task = skill._new_task("foundation pit" if pit else "寻找施工现场", pit_patrol=pit)
    task.exploration_allowed = True
    task.observation_pose = camera_pose()
    task.observation_id = "frozen"
    task.observation = SimpleNamespace(ts=task.observation_pose["ts"], agent_encode=lambda: "photo")
    task.last_observed_image_received_monotonic = time.monotonic()

    def invoke(messages):
        assert messages[-1].content == "photo"
        return SimpleNamespace(content=reply(skill))

    monkeypatch.setattr("dimos.agents.skills.site_inspection.init_chat_model",
                        lambda *a, **kw: SimpleNamespace(invoke=invoke))
    return skill


@pytest.mark.parametrize("pit", [True, False])
def test_search_ranks_existing_reachable_candidates_only(tmp_path, monkeypatch, pit):
    calls = []
    skill = search(tmp_path, monkeypatch, lambda s: calls.append(s) or CAPTION, pit)
    original = skill._visual_goal.frontier_candidates(0, 0, pit)["candidates"]
    assert original[0]["x"] < 0
    result = skill._search_frontiers(return_candidates=pit)
    if pit:
        assert result[0].x > 0
    else:
        assert "施工围挡" in result.splitlines()[0]
        assert "matches" in result
    candidates = list(skill._candidates.values())
    assert candidates[0].x > 0
    assert {(p.x, p.y, p.yaw) for p in candidates} == {
        (p["x"], p["y"], p["yaw"]) for p in original
    }
    assert skill._navigation_spec.goals == []
    skill.search_frontiers()
    assert len(calls) == 1
    summary = json.loads(skill.query_semantic_map("挖掘机"))
    assert summary["areas"][0]["views"] == 1
    assert summary["historical_views"][0]["observer"]["x"] == 0
    assert not skill._navigation_spec.goals


def test_scene_snapshot_restore_and_new_scene(tmp_path):
    memory = AreaMemory(tmp_path / "live")
    memory.record(camera_pose(), parse_view(CAPTION))
    save_scene("lab", Mapper(), Memory(), tmp_path, area_directory=tmp_path / "live")
    select_scene("lab", tmp_path)
    _, directory = prepare_selected(tmp_path)
    restored = AreaMemory(directory)
    assert restored.lookup("围挡") == memory.lookup("围挡")
    assert restored.nodes[0]["navigation_goal"] is None
    select_scene("__new__", tmp_path)
    assert not AreaMemory(prepare_selected(tmp_path)[1]).nodes


def test_without_authorization_no_caption_or_candidates(tmp_path, monkeypatch):
    calls = []
    skill = search(tmp_path, monkeypatch, lambda s: calls.append(s) or CAPTION)
    skill._task.exploration_allowed = False
    assert "explicit" in skill.search_frontiers()
    assert not calls and not skill._candidates and not skill._navigation_spec.goals


def test_wall_heading_and_changed_map_origin(tmp_path):
    module = geometry()
    grid = module._costmap
    memory = AreaMemory(tmp_path)
    memory.record(camera_pose(), parse_view(CAPTION))
    context = {"query": "基坑", "views": memory.nodes}
    points = [dict(x=-2., y=0., yaw=math.pi), dict(x=3., y=0., yaw=0.)]
    assert rank_frontiers(grid, points, context)["candidates"][0]["x"] == 3
    grid.grid[:, 65:67] = 100
    result = rank_frontiers(grid, points, context)
    assert result["area_count"] >= 2
    assert [p["x"] for p in result["candidates"]] == [-2, 3]
    assert all(not p["semantic"]["towards"] for p in result["candidates"])
    grid.grid[:, 65:67] = 0
    grid.origin.position.x -= 0.5
    assert rank_frontiers(grid, points, context)["candidates"][0]["x"] == 3
    memory.nodes[0]["slam_pose"]["frame_id"] = "other"
    assert rank_frontiers(grid, points, context)["candidates"][0]["x"] == -2


def test_cancel_during_caption_does_not_store_or_move(tmp_path, monkeypatch):
    def cancel(skill):
        skill._human_input_count += 1
        return CAPTION

    skill = search(tmp_path, monkeypatch, cancel)
    assert "changed" in skill.search_frontiers()
    assert not skill._area_memory.nodes and not skill._candidates and not skill._navigation_spec.goals


def test_bad_caption_preserves_geometry_and_stale_map_fails(tmp_path, monkeypatch):
    skill = search(tmp_path, monkeypatch, lambda _: "invalid")
    assert skill._search_frontiers(return_candidates=True)[0].x < 0
    assert not skill._area_memory.nodes
    skill._visual_goal._costmap.ts -= 10
    assert skill.search_frontiers()["dimos_terminal"]
    assert not skill._navigation_spec.goals

def test_initial_verified_pit_is_memory_not_saved_place(tmp_path, monkeypatch):
    skill = search(tmp_path, monkeypatch, lambda s: CAPTION, pit=True)
    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_pit",
                        lambda *args: ("confirmed", "excavated edge"))
    assert "without moving or saving" in skill._pit_initial_assessment(skill._task)
    assert AreaMemory(tmp_path).lookup("基坑")[0]["verified"] == "基坑"
    assert not skill._navigation_spec.goals and not skill._spatial_memory.saved_observations


def test_pose_change_during_inference_discards_labels(tmp_path, monkeypatch):
    from dimos.msgs.geometry_msgs import PoseStamped, Vector3

    def move(skill):
        skill._on_odom(PoseStamped(frame_id="odom", position=Vector3(0.8, 0.0, 0.0)))
        return CAPTION

    skill = search(tmp_path, monkeypatch, move)
    assert skill.search_frontiers()["dimos_terminal"]
    assert not skill._area_memory.nodes and not skill._candidates and not skill._navigation_spec.goals


def test_automatic_pit_uses_ranked_goal_without_authorizing_a_save(tmp_path, monkeypatch):
    skill = search(tmp_path, monkeypatch, lambda s: CAPTION, pit=True)
    task = skill._task
    task.last_result = {"observation_id": task.observation_id, "status": "arrived"}
    task.steps = 1
    monkeypatch.setattr("dimos.agents.skills.site_inspection.classify_pit",
                        lambda *args: ("not_visible", "fence only"))
    chosen = []

    def choose(candidate_id):
        chosen.append(skill._candidates[candidate_id].x)
        return {"__dimos_yield_segment__": True}

    skill._navigate_to_candidate = choose
    skill._advance_pit_patrol(task, task.observation)
    assert len(chosen) == 1 and chosen[0] > 0
    assert not task.pit_recorded and not skill._spatial_memory.saved_observations
