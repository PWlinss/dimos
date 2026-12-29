"""NX scene snapshots, startup selection, and the scene task journal path."""

import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from dimos.constants import DIMOS_PROJECT_ROOT
from dimos.perception.task_events import TASK_EVENT_FILENAME

SCENE_ROOT = DIMOS_PROJECT_ROOT / "assets" / "output" / "nx_scenes"
_RUNTIME_SCENE = ".source_scene"


def _name(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 64:
        raise ValueError("场景名称须为 1–64 个字符")
    value = value.strip()
    if value in (".", "..") or value.startswith(".") or any(c in value for c in '/\\\0') or any(ord(c) < 32 for c in value):
        raise ValueError("场景名称不能包含路径分隔符或以点开头")
    return value


def list_scenes(root: Path = SCENE_ROOT) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    scenes = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith('.') and (p / 'manifest.json').is_file())
    selected_file = root / '.selected'
    selected = selected_file.read_text(encoding='utf-8').strip() if selected_file.exists() else None
    return {'ok': True, 'scenes': scenes, 'selected': selected}


def select_scene(name: object, root: Path = SCENE_ROOT) -> dict:
    name = _name(name)
    if name != '__new__' and name not in list_scenes(root)['scenes']:
        raise ValueError('场景不存在')
    fd, tmp = tempfile.mkstemp(prefix='.selection-', dir=root)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(name)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, root / '.selected')
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    result = list_scenes(root)
    report_path = root / name / 'memory' / 'asset_memory_integrity.json'
    if name != '__new__' and report_path.exists():
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if report.get('missing_image_count', 0) or report.get('orphan_image_count', 0):
            result['warning'] = (f"此场景有 {report.get('missing_image_count', 0)} 条向量缺少图片，"
                                 f"{report.get('orphan_image_count', 0)} 张图片缺少向量。")
    return result


def save_scene(name: object, mapper, memory, root: Path = SCENE_ROOT,
               *, area_directory: str | None = None) -> dict:
    name = _name(name)
    if name == '__new__':
        raise ValueError('场景名称不可使用保留名称')
    root.mkdir(parents=True, exist_ok=True)
    target = root / name
    if target.exists():
        raise ValueError('场景名称已存在，请使用新名称')
    stage = Path(tempfile.mkdtemp(prefix='.scene-', dir=root))
    try:
        mapper.save_map(str(stage / 'map.npz'))
        if not memory.snapshot_memory(str(stage / 'memory')):
            raise RuntimeError('空间记忆快照失败')
        if area_directory:
            from dimos.perception.nx_semantic_memory import FILENAME

            views = Path(area_directory) / FILENAME
            if views.is_file():
                shutil.copyfile(views, stage / 'memory' / FILENAME)
        # Keep the journal outside the static memory copied into each runtime.
        task_events = stage / 'memory' / TASK_EVENT_FILENAME
        if task_events.is_file():
            task_events.rename(stage / TASK_EVENT_FILENAME)
        integrity = stage / 'memory' / 'asset_memory_integrity.json'
        report = json.loads(integrity.read_text(encoding='utf-8')) if integrity.exists() else {}
        (stage / 'manifest.json').write_text(json.dumps({'version': 1, 'frame': 'odom', 'created': time.time()}, ensure_ascii=False), encoding='utf-8')
        if target.exists():
            raise ValueError('场景名称已存在')
        os.rename(stage, target)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    result = list_scenes(root)
    if report.get('missing_image_count', 0) or report.get('orphan_image_count', 0):
        result['warning'] = (f"原有记忆存在 {report.get('missing_image_count', 0)} 条向量缺少图片，"
                             f"{report.get('orphan_image_count', 0)} 张图片缺少向量；已保留全部现有数据。")
    return result


def task_event_path(map_path: str | None, memory_path: str | None) -> str:
    """Find the stable journal from the paths frozen by prepare_selected at startup."""
    if not map_path or not memory_path:
        return ""
    scene_map = Path(map_path).resolve()
    scene = scene_map.parent
    memory = Path(memory_path).resolve()
    if (
        scene_map.name != "map.npz"
        or scene.name.startswith(".")
        or not scene_map.is_file()
        or not (scene / "manifest.json").is_file()
        or memory.name != "memory"
        or not memory.parent.name.startswith("run-")
        or memory.parent.parent != scene.parent / ".runtime"
        or not memory.is_dir()
    ):
        return ""
    try:
        if (memory.parent / _RUNTIME_SCENE).read_text(encoding="utf-8") == scene.name:
            return str(scene / TASK_EVENT_FILENAME)
    except (OSError, UnicodeError):
        pass
    return ""


def prepare_selected(root: Path = SCENE_ROOT) -> tuple[str, str] | None:
    selected = list_scenes(root)['selected']
    if os.getenv("DIMOS_NX_CORRECTED_NAV") == "1":
        if selected and selected != "__new__":
            raise RuntimeError("Corrected navigation requires a new empty scene")
        return None
    if not selected:
        return None
    selected = _name(selected)
    runtime_root = root / '.runtime'
    runtime_root.mkdir(exist_ok=True)
    runtime = Path(tempfile.mkdtemp(prefix='run-', dir=runtime_root))
    if selected == '__new__':
        (runtime / 'memory').mkdir()
        return '', str(runtime / 'memory')
    scene = root / selected
    if not (scene / 'manifest.json').is_file() or not (scene / 'map.npz').is_file() or not (scene / 'memory' / 'visual_memory.pkl').is_file():
        raise RuntimeError('选中的场景不完整，拒绝启动')
    shutil.copytree(scene / 'memory', runtime / 'memory')
    (runtime / _RUNTIME_SCENE).write_text(selected, encoding="utf-8")
    return str(scene / 'map.npz'), str(runtime / 'memory')


if __name__ == '__main__':
    paths = prepare_selected()
    if paths:
        print(*paths, sep='\n')
