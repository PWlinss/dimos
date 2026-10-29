from pathlib import Path

import pytest

from dimos.mapping.nx_scenes import list_scenes, prepare_selected, save_scene, select_scene


class Mapper:
    def save_map(self, path: str) -> str:
        Path(path).write_bytes(b"map")
        return "saved"


class Memory:
    def snapshot_memory(self, destination: str) -> bool:
        path = Path(destination)
        path.mkdir()
        (path / "visual_memory.pkl").write_bytes(b"images")
        (path / "chromadb_data").mkdir()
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
