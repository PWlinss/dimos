import os
from pathlib import Path

import pytest

from dimos.mapping.nx_scenes import (
    list_scenes,
    prepare_selected,
    save_scene,
    select_scene,
    task_event_path,
)
from dimos.perception.task_events import TASK_EVENT_FILENAME, TaskEventJournal


class Mapper:
    def save_map(self, path: str) -> str:
        Path(path).write_bytes(b"map")
        return "saved"


class Memory:
    def __init__(self, journal: TaskEventJournal | None = None) -> None:
        self.journal = journal

    def snapshot_memory(self, destination: str) -> bool:
        path = Path(destination)
        path.mkdir()
        (path / "visual_memory.pkl").write_bytes(b"images")
        (path / "chromadb_data").mkdir()
        if self.journal:
            self.journal.snapshot(path / TASK_EVENT_FILENAME)
        return True


def test_scene_roundtrip_and_new_scene(tmp_path: Path) -> None:
    assert save_scene("实验室", Mapper(), Memory(), tmp_path)["scenes"] == ["实验室"]
    with pytest.raises(ValueError):
        save_scene("实验室", Mapper(), Memory(), tmp_path)
    select_scene("实验室", tmp_path)
    map_path, memory_path = prepare_selected(tmp_path)
    assert Path(map_path).read_bytes() == b"map"
    assert Path(memory_path, "visual_memory.pkl").read_bytes() == b"images"
    assert Path(memory_path) != tmp_path / "实验室" / "memory"
    select_scene("__new__", tmp_path)
    map_path, memory_path = prepare_selected(tmp_path)
    assert map_path == "" and list(Path(memory_path).iterdir()) == []
    assert list_scenes(tmp_path)["scenes"] == ["实验室"]


def test_incomplete_or_invalid_scene_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_scene("../escape", Mapper(), Memory(), tmp_path)
    class BrokenMemory:
        def snapshot_memory(self, destination: str) -> bool:
            return False
    with pytest.raises(RuntimeError):
        save_scene("bad", Mapper(), BrokenMemory(), tmp_path)
    assert list_scenes(tmp_path)["scenes"] == []


def test_task_events_follow_the_frozen_named_scene_and_explicit_snapshot(tmp_path: Path) -> None:
    owner = "a" * 64
    save_scene("hall", Mapper(), Memory(), tmp_path)
    save_scene("lab", Mapper(), Memory(), tmp_path)
    select_scene("hall", tmp_path)
    hall_paths = prepare_selected(tmp_path)
    assert hall_paths is not None
    hall = TaskEventJournal(task_event_path(*hall_paths))
    assert hall.record(owner, {"task_id": "1", "phase": "completed", "object": "扫把"})

    select_scene("lab", tmp_path)
    lab_paths = prepare_selected(tmp_path)
    assert lab_paths is not None
    lab = TaskEventJournal(task_event_path(*lab_paths))
    assert task_event_path(hall_paths[0], lab_paths[1]) == ""
    assert hall.scope != lab.scope
    assert not lab.recent(owner, limit=12)
    assert task_event_path(*hall_paths) == str(hall.path)

    select_scene("hall", tmp_path)
    restart_paths = prepare_selected(tmp_path)
    assert restart_paths is not None and restart_paths[1] != hall_paths[1]
    restarted = TaskEventJournal(task_event_path(*restart_paths))
    assert restarted.scope == hall.scope
    assert [event["object"] for event in restarted.recent(owner, limit=12)] == ["扫把"]
    assert not restarted.recent("b" * 64, limit=12)

    save_scene("copy", Mapper(), Memory(restarted), tmp_path)
    select_scene("copy", tmp_path)
    copy_paths = prepare_selected(tmp_path)
    assert copy_paths is not None
    copy = TaskEventJournal(task_event_path(*copy_paths))
    assert copy.scope != restarted.scope
    assert copy.recent(owner, limit=12) == restarted.recent(owner, limit=12)
    assert copy.record(owner, {"task_id": "2", "phase": "failed", "location": "门口"})
    assert len(restarted.recent(owner, limit=12)) == 1

    select_scene("__new__", tmp_path)
    blank_paths = prepare_selected(tmp_path)
    assert blank_paths is not None
    blank = TaskEventJournal(task_event_path(*blank_paths))
    assert blank.path is None
    assert blank.record(owner, {"task_id": "3", "phase": "cancelled"})
    blank_restart = TaskEventJournal(task_event_path(*blank_paths))
    assert blank.scope != blank_restart.scope
    assert not blank_restart.recent(owner, limit=12)


def test_task_event_owners_terminal_shapes_and_bounds() -> None:
    journal = TaskEventJournal()
    owner, other_owner = "a" * 64, "b" * 64
    terminal = {
        "task_id": "patrol",
        "phase": "cancelled",
        "kind": "patrol",
        "observed": True,
        "arrived": True,
        "saved": False,
        "observed_at": 12.5,
        "observation_pose": {"x": 2, "y": 1, "z": 0, "yaw": 0, "ts": 12.5, "frame_id": "odom"},
        "patrol": {
            "places": ["甲", "乙"],
            "questions": ["查门", ""],
            "index": 1,
            "reports": ["甲的门已关"],
            "return_home": "home",
        },
    }
    with pytest.raises(ValueError):
        journal.record(owner, {**terminal, "phase": "observing"})
    with pytest.raises(ValueError):
        journal.record(owner, {**terminal, "saved": True})
    with pytest.raises(ValueError):
        journal.record(owner, {**terminal, "observation_pose": {"x": float("nan")}})
    with pytest.raises(ValueError):
        journal.record(owner, {**terminal, "patrol": {**terminal["patrol"], "index": 3}})
    assert not journal.record("shared", terminal)
    assert journal.record(owner, terminal)
    assert journal.record(owner, {**terminal, "phase": "completed"})
    assert journal.record(other_owner, {**terminal, "phase": "failed"})
    for who, phase in ((owner, "cancelled"), (other_owner, "failed")):
        (record,) = journal.recent(who, limit=12)
        assert record["phase"] == phase and "owner" not in record
        assert record["observed"] and record["arrived"] and not record["saved"]
        assert record["patrol"]["reports"] == ["甲的门已关"]

    for index in range(40):
        assert journal.record(owner, {"task_id": str(index), "phase": "completed"})
    records = journal.recent(owner, limit=100)
    assert [record["task_id"] for record in records] == [str(i) for i in reversed(range(8, 40))]
    assert len(journal.recent(other_owner, limit=100)) == 1


def test_task_event_failed_write_preserves_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal = TaskEventJournal(str(tmp_path / TASK_EVENT_FILENAME))
    owner = "a" * 64
    assert journal.record(owner, {"task_id": "1", "phase": "completed"})

    def fail_replace(src: str, target: Path) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError):
        journal.record(owner, {"task_id": "2", "phase": "cancelled"})
    assert [entry["task_id"] for entry in journal.recent(owner, limit=12)] == ["1"]
    assert list(tmp_path.iterdir()) == [tmp_path / TASK_EVENT_FILENAME]
