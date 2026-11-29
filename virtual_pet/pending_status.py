"""Answer narrowly scoped external status questions using the user's own evidence."""

import re

from receipt_boundary import user_status


# The question must point to the report. A request to act or a new topic takes the ordinary path.
_COMPLETION = re.compile(
    r"^(?:那|所以|现在|目前)?(?:这(?:条提示)?(?:说明|表示|意味着|就算|算是|是不是|是否)|是不是|是否)"
    r"[^，,。！？?；]{0,42}(?:了吗|了么|了|吗|么)[？?。]?$"
)
_PROCEED = re.compile(
    r"^(?:那[，,]?)?(?:我)?(?:现在|今天|这会儿)?(?:能不能|是否可以|能|可以)"
    r"(?:直接|先)?(?:去)?(?P<verb>领取|取走|领|取|入场|进场|进门|进入|办理|报到)"
    r"(?P<object>[^，,。！？?；]{0,12}?)(?:吗|么)[？?。]?$"
)
_GATE = re.compile(
    r"(?:必须|只能|务必|需要|须)(?:凭|出示|持)"
    r"[「“]?(?P<document>[\u3400-\u9fff]{1,10}?)[」”]?"
    r"(?:才(?:能|可|允许))?(?P<verb>领取|取走|入场|进场|进门|进入|办理|报到)"
    r"(?P<object>[\u3400-\u9fff]{0,12})(?=[，。！？；、\s]|$)"
)
_MISSING = r"(?:还未|尚未|暂未|没有|未|没)(?:生成|签发|出具|发放|收到|拿到|下发|发出)"
_VERB_GROUP = {
    "领取": "领取", "领": "领取", "取走": "领取", "取": "领取",
    "入场": "入场", "进场": "入场", "进门": "入场", "进入": "入场",
    "办理": "办理", "报到": "报到",
}

def pending_status_reply(history, user):
    """Return an explanation when a reported unresolved state answers the question."""
    report = user_status(user)
    explicit_report = report is not None
    if explicit_report:
        question = report.tail.strip("。！：；， \t")
        # A quoted report can be followed by the prerequisite, then the question.
        clauses = re.split(r"[。；]", question)
        question = clauses[-1].strip()
        prerequisites = clauses[:-1]
        if history:
            prerequisites.append(history[-1][0])
    else:
        question = user.strip()
        if not history:
            return None
        report = user_status(history[-1][0])
        prerequisites = []
        if len(history) >= 2:
            prerequisites.append(history[-2][0])
    if report is None or report.kind not in ("pending", "failed"):
        return None
    if _COMPLETION.fullmatch(question) and (
            explicit_report or question.startswith(("那", "这", "所以"))):
        return f"按你提供的提示「{report.value}」，目前还不能确认这一步已经完成。"

    action = _PROCEED.fullmatch(question)
    if action is None:
        return None
    action_group = _VERB_GROUP[action["verb"]]
    if re.search(r"不(?:再|用|必|需要)|取消|改凭|改用|无需|免凭", user):
        return None
    for text in (*prerequisites, report.value):
        # Use the same prerequisite only when the latest report explicitly says it is missing.
        # An immediately preceding rule may be a quotation, but it may not be hypothetical.
        for sentence in re.split(r"[。！？；\n]", text):
            if re.search(r"如果|假设|不(?:再|用|必|需要)|取消|改为|不要|无需|以前|原先|原来", sentence):
                continue
            for gate in _GATE.finditer(sentence):
                if _VERB_GROUP[gate["verb"]] != action_group:
                    continue
                target = action["object"]
                named_target = gate["object"]
                if target and named_target and target not in named_target and named_target not in target:
                    continue
                document = gate["document"]
                missing = re.search(rf"(?:{re.escape(document)}.{{0,6}}{_MISSING}|{_MISSING}.{{0,5}}{re.escape(document)})",
                                    report.value)
                if missing:
                    return (f"现在还不能{action_group}。提示写着「{report.value}」，"
                            f"你提到的条件是「{gate[0]}」。先等{document}，再{action_group}。")
    return None
