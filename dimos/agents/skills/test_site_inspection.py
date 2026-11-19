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
