import ast
import base64
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]


def method(path, cls, name, namespace):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    fn = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.returns = None
    for arg in fn.args.args:
        arg.annotation = None
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), str(path), "exec"), namespace)
    return namespace[name]


def test_compressed_camera_preserves_jpeg_and_header_timestamp():
    callback = method("dimos/robot/unitree/go2/blueprints/agentic/unitree_go2_nx_closed_loop.py", "NXClosedLoopWebModule", "_on_compressed_camera", {"base64": base64})
    frames = []
    fake = SimpleNamespace(_emit_camera_frame=lambda encode, ts: frames.append((encode(), ts)))
    message = SimpleNamespace(data=b"jpeg", header=SimpleNamespace(stamp=SimpleNamespace(sec=123, nanosec=500000000)))
    callback(fake, message, None)
    assert frames == [("anBlZw==", 123.5)]


def test_decoder_drops_frames_before_decode():
    times = iter([1.0, 1.1, 1.199, 1.299, 1.398])
    decoded = []
    image = SimpleNamespace(shape=(1, 1, 3), tobytes=lambda: b"abc")
    ns = {"time": SimpleNamespace(monotonic=lambda: next(times)), "np": SimpleNamespace(frombuffer=lambda data, dtype: data, uint8=int), "cv2": SimpleNamespace(imdecode=lambda data, mode: decoded.append(data) or image, IMREAD_COLOR=1), "Image": SimpleNamespace, "array": SimpleNamespace(array=lambda *args: args)}
    callback = method("scripts/compressed_image_to_image.py", "CompressedImageToImage", "_decode_and_publish", ns)
    published = []
    fake = SimpleNamespace(last_decode=float("-inf"), min_interval=0.2, publisher=SimpleNamespace(publish=published.append), frame_count=0)
    message = SimpleNamespace(data=b"jpeg", header="header")
    for _ in range(5):
        callback(fake, message)
    assert len(decoded) == len(published) == 3
    assert published[0].header == "header"
