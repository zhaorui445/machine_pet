"""R27 development-only routing for quantities, lists, and reported status."""
import re

try:
    from .fact_ledger_r25 import Fact
    from .fact_ledger_r26 import R26LedgerResult, _items, active_turns, display, number, resolve as resolve26
except ImportError:
    from fact_ledger_r25 import Fact
    from fact_ledger_r26 import R26LedgerResult, _items, active_turns, display, number, resolve as resolve26


NUM = r"(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百]+)"
UNIT = r"(?:千克|公斤|毫升|升|克|毫克|mL|ml|L|g|kg|个|枚|片|根|颗|粒|包|卷|米)"
SERVING = r"(?:人)?(?:份|壶|杯|瓶|盘)"
QUANTITY = re.compile(r"([\u4e00-\u9fffA-Za-z]{1,14}?)\s*(" + NUM + r")\s*(" + UNIT + r")")
STATUS_INTENT = re.compile(r"现在.{0,14}(?:如何|怎样|什么状态|通过|完成|取到|修好)|"
                           r"(?:现在|当前).{0,12}(?:吗|没有|是否|能否)|"
                           r"最后.{0,14}(?:记录|报告|依据|状态)|能确认到什么程度")
NO_UPDATE = re.compile(r"没有.{0,8}(?:新|后续|其他)?(?:消息|通知|报告|更新|记录|确认)|无新(?:消息|通知|报告|更新|记录)")
REPORT_SOURCE = re.compile(
    r"(?:学校系统|招生系统|报名平台|物业工单|维修工单|检修单|巡检记录|服务台|客服消息|"
    r"物流页面|快递页面|系统页面|状态页面|工作群通知|现场记录|值班员|老师|前台|客服|技师|"
    r"物业|管理员|短信|[\u4e00-\u9fffA-Za-z]{1,8}(?:系统|平台|工单|记录|页面|通知|消息)|页面|系统|工单|记录|平台)"
)


def _ratio(turns, user):
    ask = bool(re.search(r"用量|多少|换算|比例|配方", user))
    if not ask:
        return None
    source = None
    for index, text in turns:
        serving = re.search(r"(" + NUM + r")\s*(" + SERVING + r")", text)
        measure = re.search(r"(?:要用|需要|用|配方为|配)\s*(.+)", text)
        quantities = QUANTITY.findall(measure[1]) if measure else []
        if serving and len(quantities) >= 1:
            source = (index, text, serving, quantities)
            break
    if not source:
        return None
    index, original, source_serving, quantities = source
    source_count = number(source_serving[1])
    serving_unit = source_serving[2]
    target_count = source_count
    result = R26LedgerResult(route="ratio")
    for turn, text in turns:
        if turn <= index:
            continue
        for match in re.finditer(r"(?:改(?:做|成|泡|為|为)|只做|只泡|這次|这次|本次|今天只泡)\s*(" + NUM + r")\s*(" + SERVING + r")", text):
            if match[2] != serving_unit:
                return result.unknown("与原配方相同单位的新份数")
            previous = target_count
            target_count = number(match[1])
            result.record(Fact("份数", display(previous), display(target_count), unit=serving_unit,
                               user_text=text, turn=turn), "replace")
    if source_count <= 0 or target_count <= 0:
        return result.unknown("大于零的份数")
    answers = []
    for name, amount, unit in quantities:
        value = number(amount) * target_count / source_count
        shown = display(value)
        result.record(Fact(name, amount, shown, unit=unit, user_text=original, turn=index), "scale")
        answers.append(f"{name}{shown}{unit}")
    result.reply = "、".join(answers) + "。"
    return result


def _status(turns, user):
    if not STATUS_INTENT.search(user):
        return None
    reports = []
    for turn, text in turns:
        if NO_UPDATE.search(text):
            continue
        source = REPORT_SOURCE.search(text)
        if not source or not re.search(r"(?:说|称|显示|写着|记载|报告|通知|写道)", text):
            continue
        stamp = re.search(r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?!\d)|昨天(?:上午|下午|晚上)?|今早|今日", text)
        reports.append((turn, source[0], stamp[0] if stamp else "时间未注明", text))
    if not reports:
        return R26LedgerResult().unknown("带来源的状态报告")
    turn, source, stamp, text = reports[-1]
    statement = re.sub(r"^\s*" + re.escape(stamp) + r"\s*", "", text)
    statement = re.sub(r"^" + re.escape(source) + r"(?:消息|通知|页面|系统)?(?:说|称|显示|写着|记载|报告|通知|写道)?", "", statement)
    statement = statement.strip(" ，,：:；;。！？ ")
    no_update = any(NO_UPDATE.search(item) for _i, item in turns if _i > turn)
    freshness = ("之后没有新报告，当前状态无法确认。" if no_update
                 else "这是最后一条可见报告，不代表已实时核验当前状态。")
    result = R26LedgerResult(route="reported_status")
    fact = Fact("转述状态", None, statement, owner=source, user_text=text, turn=turn, time=stamp)
    result.record(fact, "reported")
    result.reply = f"最后一条报告在{stamp}由{source}记录：{statement}。{freshness}"
    result.missing.append("当前状态的最新核验")
    return result


def resolve(history, user):
    turns = active_turns(history, user)
    if result := _ratio(turns, user):
        return result
    if result := _status(turns, user):
        return result
    if re.search(r"(?:只列|列出|告诉我).{0,20}(?:自己|我).{0,12}(?:拿|带|负责|准备)", user):
        if result := _items(turns):
            return result
        return R26LedgerResult(route="clarification", reply="我没能可靠核对清单及负责人；请补充物品和对应安排。",
                               missing=["清单物品或负责人"])
    previous = resolve26(history, user)
    if previous.route != "model":
        return previous
    return R26LedgerResult(audit=[dict(action="no_supported_intent", user_text=user, turn=len(history))])
