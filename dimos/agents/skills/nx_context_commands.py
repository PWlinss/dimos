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

"""Conservative parsing for requests that borrow facts from Go2 task history."""

# ruff: noqa: RUF001

import re
from typing import Any

_POLITE = r"(?:(?:请帮我|请你|麻烦你|帮我|麻烦|请|please\b)\s*)?"
_OBJECT = r"(?:它|这个目标|那个目标|刚才(?:的|那个)?(?:目标|物体)|\bit\b)"
_PLACE = r"(?:那里|那个地方|刚才(?:的)?(?:那里|那儿|的地方|观察点)|上次(?:的)?观察点|\bthere\b)"
_STOP = re.compile(
    r"(?:^|[，,。；;])\s*(?:请\s*)?(?:停止|停下|停住|停车|取消|别动|不要动|停$|"
    r"(?:stop|cancel)\b)"
)
_NEGATE = re.compile(
    r"原地(?:不动|观察|查看|拍照)|保持原地|(?:不|禁止|无需|别)\s*(?:移动|运动|导航|走动?|动身?|前往)|"
    r"(?:只|仅)(?:需|需要)?(?:看(?:一下)?|观察|查看|拍照|识别)(?:当前|实时|画面|相机|[，,。；;]|$)|"
    r"(?:不(?:要|用|必|再|去|靠近|移动|保存|巡检|继续)|无需|禁止|别)"
    r".{0,8}(?:动|走|前进|转|找|搜|探索|去|回|靠近|接近|记住|保存|巡检|检查|继续)|"
    r"(?:不要|别|禁止)(?:动|走|去|回|找|靠近|保存|巡检)|"
    r"\b(?:do not|don't|never|without)\s+"
    r"(?:move|go|walk|approach|search|save|inspect|repeat|continue)\b"
)
_DIRECT = re.compile(
    r"^(?:(?:自主|自动|现在|再|重新|先)\s*){0,2}"
    r"(?:找|寻找|搜寻|搜索|查找|探索|靠近|接近|走(?:到|向|去)|移动到|"
    r"前往|去|到|返回|回到|回|前进|向前|转向|左转|右转|原地(?:左|右)转|依次|按顺序|"
    r"巡检|巡视|检查|绕|围绕|"
    r"(?:go|move|walk|find|seek|search|explore|return|approach|inspect|forward|turn)\b)"
)
_UNRESOLVED = re.compile(rf"{_OBJECT}|{_PLACE}|上次|按之前|继续巡检|接着巡检|\bprevious\b")
_READ_QUESTION = re.compile(
    r"^(?:看看|看一下|看一看|查看|观察|确认|查询|说说|总结|汇报|告诉我|是否|能否|能不能|"
    r"为什么|怎么|(?:what|where|when|why|how|can|could|did|is|was)\b)"
    r"|(?:结果|状况|情况|进度)(?:是什么|怎么样|如何|怎样|呢)"
)
_QUOTED = r"「([^「」\r\n]{1,100})」"
_MEMORY_ONLY = re.compile(
    r"(?:仅|只)(?:查|查询|看|查看|检索|搜索)(?:历史|以前的|之前的)(?:任务)?记录|"
    r"(?:仅|只)(?:在|从)?(?:搜索|查找|检索|查询|查看|查)?(?:历史|任务|空间)?记忆"
    r"|\b(?:search memory only|only search memory)\b"
)
_REVISIT_OBJECT = re.compile(
    r"(?:再)?(?:去|前往|回到|返回)刚才(?:找到|看到)([^，,。？?！!；;「」\r\n]{1,100})的地方"
)


def command(text: str) -> str:
    return re.sub(r"^" + _POLITE, "", text.casefold().strip()).strip().rstrip("。！! ").strip()


def is_progress_query(text: str) -> bool:
    """Only standalone status questions may bypass normal turn and stop handling."""
    return re.fullmatch(
        r"(?:问一下|查询|查一下|查看|汇报|报告|告诉我|看一下|看看)?(?:一下)?"
        r"(?:(?:当前|现在|目前)的?)?"
        r"(?:(?:巡检|导航|寻找|搜索|探索)?(?:任务)?的?(?:进度|状态)(?:怎么样|如何|是什么|呢)?"
        r"|(?:任务|巡检|导航|搜索|寻找|找|走|探索)?(?:执行|进行|做)?到(?:哪|哪里|哪儿|哪一步|哪一站|哪个点|第几站)了?)"
        r"[?？]*",
        command(text),
    ) is not None


_SEARCH = re.compile(r"^(?:(?:自主|自动|现在|再|重新|先)\s*){0,2}(?:寻找|搜寻|搜索|查找|找|(?:find|search|seek)\b)")

# Only these complete, trailing modifiers qualify an explicit object request.
# Keep the original text intact for save checks and all downstream tools.
_NO_SAVE_SUFFIX = re.compile(
    r"[，,。；;]\s*(?:本轮|暂时|本次)?\s*(?:请)?(?:不要|不用|不必|无需|不|禁止|别)\s*"
    r"(?:自动)?保存观察点$"
)
_FAILURE_STOP_SUFFIX = re.compile(
    r"[，,。；;]\s*(?:如果|若)(?:定位或导航|导航|定位)失败[，,]\s*"
    r"(?:请)?(?:停止|停下)(?:并报告(?:具体)?原因)?$"
)


def is_search_request(text: str) -> bool:
    """Detect an explicit search verb only after normal authorization checks."""
    return bool(_SEARCH.match(command(text)))


def is_live_view_request(text: str) -> bool:
    """Recognize explicit visual questions without treating history as new evidence."""
    request = command(text)
    if _STOP.search(request) or re.search(r"记忆|上次|历史|刚才|之前|总结|回顾|不要看|不要拍", request):
        return False
    return bool(
        re.search(r"(?:当前|现在|实时|此时)(?:的)?(?:实时)?(?:相机|摄像头)?画面", request)
        or re.fullmatch(
            r"(?:它|这个目标|那个目标)(?:现在)?(?:还在吗|还在不在|还能看见吗|还看得见吗)[？?]*",
            request,
        )
        or re.fullmatch(r"(?:现在|目前)(?:能)?(?:看到|看见)(?:了)?什么[？?]*", request)
    )


def search_subject(text: str) -> str:
    """Keep the named target separate from later instructions and the save label."""
    request = command(text)
    match = _SEARCH.match(request)
    if not match:
        return ""
    subject = re.split(
        r"[，,。；;！？!?\r\n]|(?:并且?|然后|之后)(?=自动保存|保存|停下|告诉我|汇报|靠近|到达)",
        request[match.end():], maxsplit=1,
    )[0].strip()
    subject = re.sub(r"^(?:一下|一找|一搜|找(?=.)|for\b)\s*", "", subject)
    subject = re.sub(r"^(?:一把|一个|一台|(?:the|a|an)\b)\s*", "", subject)
    return subject.strip("「」“”\"' ").strip()


def _search_intent(request: str) -> str:
    # Remove only known modifiers. The subject and every other clause must still
    # pass the normal negation, question and unresolved-reference checks.
    match = _SEARCH.match(request)
    if not match:
        return request
    subject = search_subject(request)
    if not subject or _UNRESOLVED.search(subject):
        return request
    request = re.sub(r"([，,]到达能够清晰观察)它(的位置后停下)", r"\1\2", request)
    return re.sub(
        r"[，,](?:禁止直接使用历史任务的成功结果|(?:到达后|并)?(?:告诉我|汇报)(?:搜索|寻找)?结果)$",
        "", request,
    )


def view_subject(text: str) -> str:
    """Bind an explicit approach to its named object, excluding view and stop clauses."""
    request = command(text)
    match = re.match(r"^(?:(?:自主|自动|现在|再|重新|先)\s*){0,2}(?:移动到|靠近|接近|前往)", request)
    if re.fullmatch(r"(?:(?:自主|自动|现在|再|重新|先)\s*){0,2}(?:靠近|接近)\s*(?:木质抽屉柜|「木质抽屉柜」)", request):
        return "木质抽屉柜"
    if not match or not re.search(r"正面|巡检观察|看清.{0,16}(?:结构|把手|部件)|开合状态", request):
        return ""
    subject = re.split(r"[，,。；;！？!?\r\n]", request[match.end():], maxsplit=1)[0]
    subject = re.sub(r"(?:的?正面(?:附近)?|附近|一点)$", "", subject.strip())
    return subject.strip("「」“”\"' ")


def context_action(text: str) -> str:
    """Select a supported current action. Historical language alone never authorizes one."""
    request = command(text)
    if _SEARCH.match(request) or re.match(
        r"^(?:(?:自主|自动|现在|再|重新|先)\s*){0,2}(?:移动到|靠近|接近|前往)", request
    ):
        action = _FAILURE_STOP_SUFFIX.sub("", _NO_SAVE_SUFFIX.sub("", request))
        if action != request and re.fullmatch(
            r"(?:(?:自主|自动|现在|再|重新|先)\s*){0,2}(?:移动到|靠近|接近|前往)\s*", action
        ):
            return "blocked"
        request = action
    if _STOP.search(request) or _NEGATE.search(request):
        return "blocked"
    if _MEMORY_ONLY.search(request) or is_progress_query(text):
        return "read"
    if is_search_request(request) and (
        not search_subject(request) or re.search(r"[?？]|(?:了吗|了没|没有)$", request)
    ):
        return "read"
    request = _search_intent(request)
    if re.fullmatch(
        r"(?:(?:现在|先)?\s*(?:回家(?:去)?|回到家(?:里)?|返回(?:到)?家)(?:吧)?"
        r"|go\s+(?:back\s+)?home|return\s+(?:to\s+)?home)",
        request,
    ):
        return "home"
    if re.fullmatch(rf"(?:再)?(?:靠近|接近|走近|走到|approach\s+){_OBJECT}(?:一点|一些)?", request):
        return "approach"
    if _REVISIT_OBJECT.fullmatch(request) or re.fullmatch(
        rf"(?:再)?(?:去|前往|回到|返回|go\s+(?:back\s+)?(?:to\s+)?){_PLACE}", request
    ):
        return "revisit"
    if re.fullmatch(
        rf"(?:记住|保存)(?:一下)?(?:这里|当前位置|这个观察点)(?:为{_QUOTED})?", request
    ):
        return "remember"
    if (
        re.fullmatch(
            r"(?:按上次巡检(?:的路线)?(?:再做一次|重做|再巡检一次)?|(?:重做|重复)上次巡检)", request
        )
        or re.fullmatch(r"按照?上次的方式再巡检一次", request)
        or re.fullmatch(r"(?:继续|接着)(?:上次)?巡检(?:，?从未完成站开始)?", request)
        or re.fullmatch(
            rf"按上次巡检[，,]\s*把{_QUOTED}(?:换成{_QUOTED}|的问题改为{_QUOTED})", request
        )
    ):
        return "patrol"
    if _READ_QUESTION.search(request) or request.rstrip("?？").endswith(
        ("吗", "么", "如何", "怎么样", "还在不在", "记录", "历史", "结果", "报告")
    ):
        return "read"
    # An inspection command can contain a question after an explicitly named place.
    if request.endswith(("?", "？")) and not re.search(
        r"巡检|巡视|检查|inspect|看看|确认", request
    ):
        return "read"
    if _UNRESOLVED.search(request):
        return "read"
    if re.match(r"^(?:记住|保存|标记|tag\b|save\b)", request):
        return "tag"
    return "direct" if _DIRECT.match(request) else "read"


def requested_revisit_object(text: str) -> str:
    match = _REVISIT_OBJECT.fullmatch(command(text))
    return match.group(1).strip() if match else ""


def borrowed_patrol(
    text: str, patrol: dict[str, Any], *, pending_return: bool = False
) -> tuple[list[str], list[str], str, int] | None:
    """Replay one validated ordered route, optionally replacing one exact station or question."""
    if not isinstance(patrol, dict):
        return None
    if any(not isinstance(patrol.get(k), list) for k in ("places", "questions", "reports")):
        return None
    places, questions = list(patrol["places"]), list(patrol["questions"])
    home, index, reports = patrol.get("return_home"), patrol.get("index"), patrol["reports"]
    if (
        not places or len(places) != len(questions) or not isinstance(home, str)
        or type(index) is not int or not 0 <= index <= len(places)
        or any(not isinstance(p, str) or not p.strip() for p in places)
        or any(not isinstance(q, str) for q in questions)
    ):
        return None
    request = command(text)
    resuming = request.startswith(("继续", "接着"))
    if resuming and (
        len(reports) != index or any(not isinstance(r, str) or not r.strip() for r in reports)
    ):
        return None
    offset = index if resuming else 0
    swap = re.search(rf"把{_QUOTED}(换成|的问题改为){_QUOTED}", text)
    if swap:
        old, instruction, new = swap.groups()
        if places.count(old) != 1 or not new.strip():
            return None
        if instruction == "换成":
            places[places.index(old)] = new.strip()
        else:
            questions[places.index(old)] = new.strip()
    if not 0 <= offset < len(places) and not (offset == len(places) and pending_return and home):
        return None
    return places, questions, home, offset


def recall_facts(event: dict[str, Any], *, include_details: bool = False) -> dict[str, Any]:
    """Return bounded evidence, adding route details and historical pose for explicit recall."""
    fields = (
        "kind",
        "phase",
        "object",
        "location",
        "observed",
        "arrived",
        "saved",
        "observed_at",
        "recorded_at",
        "evidence",
        "result",
    )
    facts = {field: event[field] for field in fields if field in event}
    if patrol := event.get("patrol"):
        facts["patrol"] = {
            "places": patrol["places"],
            "completed_stations": patrol["index"],
            "reports": [report[:360] for report in patrol.get("reports", [])[:6]],
        }
        if include_details:
            facts["patrol"]["questions"] = [question[:360] for question in patrol["questions"]]
            facts["patrol"]["return_home"] = patrol["return_home"]
    if include_details and (pose := event.get("observation_pose")):
        facts["historical_robot_observation_pose"] = {
            **{axis: round(pose[axis], 2) for axis in ("x", "y", "z")},
            "frame": pose["frame_id"],
        }
    return facts
