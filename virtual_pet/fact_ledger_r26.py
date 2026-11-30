"""R26 source-backed facts with narrower intent routing and explicit provenance."""
from dataclasses import asdict, dataclass, field
import re

try:
    from .fact_ledger_r25 import (NUMBER, OWNERS, Fact, LedgerResult, active_turns,
                                  clauses, display, number)
except ImportError:
    from fact_ledger_r25 import (NUMBER, OWNERS, Fact, LedgerResult, active_turns,
                                 clauses, display, number)


ITEM = r"[\u4e00-\u9fffA-Za-z0-9]{1,14}"
OWNERS = r"(?:老师|朋友|同伴|队友|家人|家长|姐姐|哥哥|教室|学校|主办方|工作人员|我)"
UNIT = r"(?:千克|公斤|毫升|升|克|毫克|kg|g|mL|ml|L|杯|汤匙|茶匙|大匙|小匙|个|枚|片|根|颗|粒|包|份)"
LIST_START = re.compile(
    r"(?:清单(?:是|为|包括|有)?[：:]?|(?:材料|物品)(?:清单)?(?:是|为|包括|有)?[：:]|"
    r"[\u4e00-\u9fffA-Za-z0-9]{1,12}(?:准备|活动|课程|出行|旅行|徒步|露营)?[：:]|"
    r"(?:要带|带上|需带|携带|准备带|准备)[：:]?)\s*(.+)"
)
LIST_NEGATION = re.compile(r"(?:不要|不必|无需|不用|别)\s*(?:再)?(?:列|给|提供)?\s*(?:一份)?清单")


@dataclass
class R26LedgerResult(LedgerResult):
    """Same public fact schema, with audit rows for every changed/retained fact."""


def _parse_items(turns):
    for index, text in turns:
        match = LIST_START.search(text)
        if not match:
            continue
        raw = re.split(r"[。！？]", match[1])[0].strip()
        raw = re.sub(r"^(?:有|包括|分别是)\s*", "", raw)
        items = [part.strip() for part in re.split(r"[、，,]|和(?=[^和]+$)", raw) if part.strip()]
        if len(items) >= 2 and all(re.fullmatch(ITEM, item) for item in items):
            return index, text, items
    return None


def _items(turns):
    parsed = _parse_items(turns)
    if not parsed:
        return None
    index, source, items = parsed
    result = R26LedgerResult(route="list")
    current = [Fact(item, None, item, user_text=source, turn=index) for item in items]
    for fact in current:
        result.record(fact)

    for turn, text in turns:
        if turn <= index:
            continue
        for clause in clauses(text):
            touched = False
            for position, old in enumerate(current):
                name = re.escape(old.new_value)
                replacement = re.fullmatch(name + r"(?:改用|改成|换成|替换为)(" + ITEM + r")", clause)
                providers = (
                    re.fullmatch(name + r"(?:由)?(" + OWNERS + r")(?:会|将|来|负责)?(?:准备|带|发|发放|提供|保管)(?:给我)?", clause),
                    re.fullmatch(name + r"(?:让|叫|交给)(" + OWNERS + r")(?:来|负责)?(?:准备|带|发|发放|提供|保管)(?:给我)?", clause),
                    re.fullmatch(name + r"(" + OWNERS + r")(?:会|将|来|负责)?(?:准备|带|发|发放|提供|保管)(?:给我)?", clause),
                    re.fullmatch(r"(" + OWNERS + r")(?:会|将|来|负责)?(?:准备|带|发|发放|提供|保管)" + name + r"(?:给我)?", clause),
                )
                exclusion = re.fullmatch(name + r"(?:不用我带|不需要我带|不需要我拿|不用我拿|不带了|不要了|不用带)", clause)
                if replacement:
                    fact = Fact(old.object, old.new_value, replacement[1], old.excluded,
                                old.owner, old.unit, text, turn, old.time)
                    current[position] = fact
                    result.record(fact, "replace")
                    touched = True
                elif any(providers):
                    matched = next(candidate for candidate in providers if candidate)
                    owner = matched[1]
                    fact = Fact(old.object, old.new_value, old.new_value, owner != "我",
                                "用户" if owner == "我" else owner, old.unit, text, turn, old.time)
                    current[position] = fact
                    result.record(fact, "assign_owner")
                    touched = True
                elif exclusion:
                    fact = Fact(old.object, old.new_value, old.new_value, True,
                                old.owner, old.unit, text, turn, old.time)
                    current[position] = fact
                    result.record(fact, "exclude")
                    touched = True
            if not touched and re.search(
                r"改用|改成|换成|替换|会发|由.{0,8}(?:带|准备|提供)|让.{0,8}(?:带|准备|提供)|"
                r"(?:老师|朋友|同伴|家人|家长|姐姐|哥哥|教室|学校|主办方).{0,8}(?:带|准备|提供|发放|保管)|"
                r"不带了|不用带", clause
            ):
                return result.unknown("清单变更对应的物品")

    for fact in current:
        if not any(entry["object"] == fact.object and entry["action"] != "create" for entry in result.audit):
            result.record(Fact(**asdict(fact)), "unchanged")
    result.reply = "、".join(fact.new_value for fact in current if not fact.excluded) + "。"
    if not result.reply.strip("。"):
        result.reply = "这份清单中没有需要你自备的物品。"
    return result


def _ratio(turns):
    serving = r"(" + NUMBER + r")(?:人)?份"
    quantity = re.compile(r"([\u4e00-\u9fffA-Za-z0-9]{1,14}?)\s*(" + NUMBER + r")\s*(" + UNIT + r")")
    source = next(((index, text, re.search(serving, text)) for index, text in turns
                   if re.search(serving, text) and quantity.search(text)), None)
    if not source:
        return None
    index, original, source_match = source
    source_count = number(source_match[1])
    target_count = source_count
    result = R26LedgerResult(route="ratio")
    if source_count <= 0:
        return result.unknown("大于零的原始份数")
    measure = re.search(r"(?:需要|需用|要用|用|配|做)(?:制)?\s*(.+)", original)
    if not measure:
        return result.unknown("材料名称、数量及单位")
    raw = re.split(r"[。！？]", measure[1])[0]
    quantities = quantity.findall(raw)
    scrubbed = quantity.sub("", raw)
    scrubbed = re.sub(r"[、，,和\s以及及：:]+", "", scrubbed)
    if not quantities or scrubbed:
        return result.unknown("完整的原始材料用量及单位")
    for turn, text in turns:
        if turn <= index:
            continue
        targets = re.findall(r"(?:改(?:成|为|做)|只做|做|变成)\s*" + serving, text)
        if len(targets) > 1:
            return result.unknown("唯一的新份数")
        if targets:
            old_count, target_count = target_count, number(targets[0])
            result.record(Fact("份数", display(old_count), display(target_count), unit="份",
                               user_text=text, turn=turn), "replace")
        if re.search(r"(?:改用|去掉|不要|换成)|(?:[\u4e00-\u9fff]+)(?:改为|改成)\s*\d+(?:克|g|毫升)", text):
            return result.unknown("材料修改后的完整配方及适用份数")
    if target_count <= 0:
        return result.unknown("大于零的新份数")
    answers = []
    for name, amount, unit in quantities:
        value = number(amount) * target_count / source_count
        result.record(Fact(name, amount, display(value), unit=unit, user_text=original, turn=index), "scale")
        answers.append(f"{name}{display(value)}{unit}")
    result.reply = "、".join(answers) + "。"
    return result


def _current_status_request(user):
    return bool(re.search(
        r"状态|最后.{0,12}(?:确认|记录|有依据|哪一步)|现在.{0,12}(?:确定|确认|情况|修好|完成|出票|正常|可用)|"
        r"(?:修好|完成出票|恢复正常|取走|已经完成)了吗|能肯定.*(?:现在|当前)", user
    ))


def _status(turns):
    reports = []
    for turn, text in turns:
        if re.search(r"没有.{0,8}(?:更新|消息|报告|确认|反馈)|无新|没再.{0,6}(?:联系|查看|确认)", text):
            continue
        reporter = re.search(r"(?:管理员|工作人员|老师|技师|前台|页面|短信|巡查记录|维修记录|检修单|维修单|快递员|客服|站点|物流)", text)
        if not reporter or not re.search(r"说|显示|写|报告|通知|记录|记载|消息|称", text):
            continue
        stamp = re.search(r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?!\d)|前晚|昨天(?:上午|下午|晚上)?|今早|今日", text)
        time = stamp[0] if stamp else "未注明时间"
        reports.append(Fact("用户转述状态", None, text, owner=reporter[0], user_text=text, turn=turn, time=time))
    if not reports:
        return R26LedgerResult().unknown("明确的状态报告及来源")
    last = reports[-1]
    result = R26LedgerResult(route="reported_status")
    result.record(last, "reported")
    report_text = re.sub(r"^\s*" + re.escape(last.time) + r"\s*", "", last.new_value)
    report_text = re.sub(r"^" + re.escape(last.owner) + r"(?:消息|记录)?(?:说|写着|记载|显示|报告|称)?", "", report_text)
    report_text = report_text.strip("，,：:；;。！？ ")
    result.reply = (f"最后有依据的报告：{last.time}，来源为{last.owner}；{report_text}。"
                    "这是转述记录，不是对当前状态的实时确认；之后没有新报告，当前状态无法判断。")
    result.missing.append("当前状态的最新核验")
    return result


def resolve(history, user):
    turns = active_turns(history, user)
    joined = "\n".join(text for _turn, text in turns)
    wants_list = not LIST_NEGATION.search(user) and bool(re.search(
        r"(?:只需|只要|我自己|自己|自备|我需要|我负责).{0,16}(?:带|准备|携带)|"
        r"(?:列出|列一下|列明|查看|整理).{0,12}(?:清单|物品|东西)|(?:需要我带|由我准备|我的清单)", user
    ))
    if wants_list:
        result = _items(turns)
        if result:
            return result
        if _parse_items(turns) or re.search(r"要带|带上|需带|携带|清单|材料：|物品：", joined):
            return R26LedgerResult(route="clarification", reply="我没能可靠核对清单及负责人；请补充物品和对应安排。",
                                   missing=["清单物品或负责人"])

    ratio_intent = bool(re.search(r"用量|克数|多少|换算|用多少|材料|比例", user)
                        and re.search(r"(" + NUMBER + r")(?:人)?份", joined))
    if ratio_intent:
        result = _ratio(turns)
        if result:
            return result
        return R26LedgerResult(route="clarification", reply="我没能可靠识别份数、材料或单位；请提供原配方和目标份数。",
                               missing=["原配方、单位及目标份数"])

    if _current_status_request(user):
        return _status(turns)

    # A negative list-format instruction must never activate list extraction.
    return R26LedgerResult(audit=[dict(action="no_supported_intent", user_text=user, turn=len(history))])
