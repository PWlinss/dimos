import json
from types import SimpleNamespace

import pytest

from dimos.agents.skills import site_inspection


def test_inspect_site(monkeypatch):
    calls = []
    statuses = ["violation", "no_visible_violation", "insufficient_evidence", "not_applicable"]
    payload = {"frame_usable": True, "rules": [{"id": i, "status": status, "evidence": f"证据{i}"} for i, status in enumerate(statuses, 1)]}

    class FakeModel:
        def invoke(self, messages):
            calls.append(messages)
            return SimpleNamespace(content="```json\n" + json.dumps(payload) + "\n```")

    def init(model, **kwargs):
        assert model == "openai:qwen-vl"
        assert kwargs["timeout"] == 30 and kwargs["max_retries"] == 0
        assert kwargs["reasoning_effort"] == "none" and kwargs["max_tokens"] == 768
        return FakeModel()

    monkeypatch.setattr(site_inspection, "init_chat_model", init)
    image = SimpleNamespace(agent_encode=lambda: [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}}])
    report = site_inspection.inspect_site("openai:qwen-vl", image, "东门")
    assert len(calls) == 1 and "挖掘机" in calls[0][0].content and "大部分被遮挡" in calls[0][0].content
    assert calls[0][1].content[1]["image_url"]["url"].endswith("abc")
    assert "东门" in report and all(s in report for s in ("发现违规", "未见违规", "证据不足", "不适用", "证据4"))
    payload["frame_usable"] = False
    report = site_inspection.inspect_site("openai:qwen-vl", image, "东门")
    assert report.count("证据不足") == 4 and "不适用" not in report
    payload["rules"][0]["evidence"] = ""
    with pytest.raises(ValueError):
        site_inspection.inspect_site("openai:qwen-vl", image, "东门")


def test_inspect_question(monkeypatch):
    calls = []
    class FakeModel:
        def invoke(self, messages):
            calls.append(messages)
            return SimpleNamespace(content='{"answerable":false,"answer":"关闭","evidence":"门被遮挡"}')
    monkeypatch.setattr(site_inspection, "init_chat_model", lambda *args, **kwargs: FakeModel())
    image = SimpleNamespace(agent_encode=lambda: [{"type": "image"}])
    result = site_inspection.inspect_question("model", image, "A", "门是否关闭")
    assert "无法判断" in result and "门被遮挡" in result and len(calls) == 1
    assert "门是否关闭" in calls[0][1].content[0]["text"]
    assert not site_inspection.inspect_question("model", image, "", "门是否关闭").startswith("地点：")


def test_inspect_question_rejects_malformed_answerable(monkeypatch):
    model = SimpleNamespace(invoke=lambda messages: SimpleNamespace(
        content='{"answerable":"false","answer":"关闭","evidence":"门"}'
    ))
    monkeypatch.setattr(site_inspection, "init_chat_model", lambda *args, **kwargs: model)
    image = SimpleNamespace(agent_encode=lambda: [{"type": "image"}])
    with pytest.raises(ValueError):
        site_inspection.inspect_question("model", image, "A", "门是否关闭")


def test_inspect_question_answerable(monkeypatch):
    model = SimpleNamespace(invoke=lambda messages: SimpleNamespace(
        content='{"answerable":true,"answer":"门已关闭","evidence":"门与门框贴合"}'
    ))
    monkeypatch.setattr(site_inspection, "init_chat_model", lambda *args, **kwargs: model)
    image = SimpleNamespace(agent_encode=lambda: [{"type": "image"}])
    result = site_inspection.inspect_question("model", image, "A", "门是否关闭")
    assert "门已关闭" in result and "门与门框贴合" in result


@pytest.mark.parametrize("edge,start", [("left", 0), ("right", 600)])
def test_side_detail_is_part_of_one_vote(monkeypatch: pytest.MonkeyPatch, edge: str, start: int) -> None:
    calls = []

    def crop(x: int, y: int, w: int, h: int) -> SimpleNamespace:
        assert (x, y, w, h) == (start, 0, 300, 480)
        return SimpleNamespace(agent_encode=lambda: [{"type": "text", "text": "crop"}])

    def invoke(messages: list) -> SimpleNamespace:
        calls.append(messages)
        return SimpleNamespace(content='{"status":"confirmed","evidence":"抽屉"}')

    monkeypatch.setattr(site_inspection, "init_chat_model", lambda *a, **kw: SimpleNamespace(invoke=invoke))
    image = SimpleNamespace(data=SimpleNamespace(shape=(480, 900, 3)), crop=crop,
                            agent_encode=lambda: [{"type": "text", "text": "full"}])
    assert site_inspection.classify_object("model", image, "柜子", preview=True, edge=edge)[0] == "confirmed"
    assert len(calls) == 1 and [v["text"] for v in calls[0][1].content[1:]] == ["full", "crop"]


@pytest.mark.parametrize("view, expected", [
    ("正面", ("关闭", "打开", "未知")), ("侧面", ("未知", "打开", "未知")),
    ("背面", ("未知", "未知", "未知")), ("未确认", ("未知", "未知", "未知")),
])
def test_inspect_drawers_never_infers_closed_from_hidden_face(monkeypatch, view, expected):
    from dimos.agents.skills import drawer_patrol as dp

    data = {"view": view, "drawers": ["关闭", "打开", "未知"], "evidence": "抽屉前板"}
    model = SimpleNamespace(invoke=lambda *_: SimpleNamespace(content=json.dumps(data)))
    monkeypatch.setattr(dp, "init_chat_model", lambda *_args, **_kwargs: model)
    image = SimpleNamespace(agent_encode=lambda: [])
    assert dp.inspect_drawers("mock", image).drawers == expected
    data["drawers"] = ["打开"]
    with pytest.raises(ValueError):
        dp.inspect_drawers("mock", image)
