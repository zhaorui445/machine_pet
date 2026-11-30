"""Bounded, source-backed session facts. No model outputs or persistent writes.

Recognized domains fail closed on incomplete edits. This is deliberately not a
general natural-language parser; an audit accompanies every route and refusal.
"""
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from fractions import Fraction
import re


NUMBER = r"(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百]+)"
CLOCK = r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?!\d)"
OWNERS = r"(?:老师|朋友|同伴|家人|家长|姐姐|哥哥|教室|学校|主办方|工作人员|我)"
TOPIC = re.compile(r"换个话题|换一个话题|不说这个了|先不谈|另一个问题")


def number(text):
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return Fraction(text)
    digits = dict(zip("零一二三四五六七八九", range(10)), 两=2)
    result, digit = 0, 0
    for char in text:
        if char in digits:
            digit = digits[char]
        elif char in ("十", "百"):
            result += (digit or 1) * (10 if char == "十" else 100)
            digit = 0
        else:
            raise ValueError("Unsupported number")
    return Fraction(result + digit)


def display(value):
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    denominator = value.denominator
    for factor in (2, 5):
        while denominator % factor == 0:
            denominator //= factor
    if denominator != 1:
        return f"{value.numerator}/{value.denominator}"
    return f"{float(value):.8f}".rstrip("0").rstrip(".")


def clock_minutes(value):
    if not re.fullmatch(CLOCK, value):
        raise ValueError("Invalid clock")
    hour, minute = map(int, value.split(":"))
    return hour * 60 + minute


def clock_text(minutes):
    days, rest = divmod(minutes, 1440)
    prefix = f"次日" if days == 1 else f"第{days + 1}天" if days > 1 else "前一日" if days < 0 else ""
    return f"{prefix}{rest // 60:02d}:{rest % 60:02d}"


@dataclass
class Fact:
    object: str
    old_value: str | None
    new_value: str
    excluded: bool = False
    owner: str = "用户"
    unit: str = ""
    user_text: str = ""
    turn: int = 0
    time: str | None = None


@dataclass
class LedgerResult:
    route: str = "model"
    reply: str | None = None
    facts: list = field(default_factory=list)
    audit: list = field(default_factory=list)
    missing: list = field(default_factory=list)

    def record(self, fact, action="create"):
        self.facts.append(fact)
        self.audit.append(dict(action=action, object=fact.object, old_value=fact.old_value,
                               new_value=fact.new_value, excluded=fact.excluded,
                               owner=fact.owner, unit=fact.unit, user_text=fact.user_text,
                               turn=fact.turn, time=fact.time))

    def unknown(self, field_name):
        self.route = "clarification"
        self.missing.append(field_name)
        self.reply = f"缺少{field_name}，无法确定结果。请补充这项信息。"
        return self

    def export(self):
        value = asdict(self)
        return value


def active_turns(history, user):
    turns = [old_user for old_user, _assistant in history] + [user]
    boundary = max((i for i, text in enumerate(turns) if TOPIC.search(text)), default=0)
    return list(enumerate(turns))[boundary:]


def clauses(text):
    return [part.strip() for part in re.split(r"[，,；;。！？\n]", text) if part.strip()]


def _items(turns):
    start = None
    for index, text in turns:
        match = re.search(r"(?:清单[：:]|(?:要带|带上|需带|携带|准备带|准备)[：:]?)(.+)", text)
        if match:
            raw = re.split(r"[。！？]", match[1])[0].strip()
            items = [x.strip() for x in re.split(r"[、，,]|和(?=[^和]+$)", raw) if x.strip()]
            if len(items) >= 2 and all(re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9]{1,14}", x) for x in items):
                start = (index, text, items)
                break
    if start is None:
        return None
    index, source, items = start
    result = LedgerResult(route="list")
    current = []
    for item in items:
        fact = Fact(item, None, item, user_text=source, turn=index)
        current.append(fact)
        result.record(fact)
    for turn, text in turns:
        if turn <= index:
            continue
        for clause in clauses(text):
            touched = False
            for position, old in enumerate(current):
                name = re.escape(old.new_value)
                replace = re.fullmatch(name + r"(?:改用|改成|换成|替换为)([\u4e00-\u9fffA-Za-z0-9]{1,14})", clause)
                provider = re.fullmatch(name + r"(?:由)?(" + OWNERS + r")(?:会|来|负责)?(?:准备|带|发|发放|提供|保管)(?:给我)?", clause)
                reverse = re.fullmatch(r"(" + OWNERS + r")(?:会|来|负责)?(?:准备|带|发|发放|提供|保管)" + name + r"(?:给我)?", clause)
                excluded = re.fullmatch(name + r"(?:不用我带|不需要我带|不带了|不要了|不用带)", clause)
                if replace:
                    updated = Fact(old.object, old.new_value, replace[1], old.excluded,
                                   old.owner, old.unit, text, turn)
                    current[position] = updated
                    result.record(updated, "replace")
                    touched = True
                elif provider or reverse:
                    owner = (provider or reverse)[1]
                    updated = Fact(old.object, old.new_value, old.new_value, owner != "我",
                                   "用户" if owner == "我" else owner, old.unit, text, turn)
                    current[position] = updated
                    result.record(updated, "assign_owner")
                    touched = True
                elif excluded:
                    updated = Fact(old.object, old.new_value, old.new_value, True,
                                   old.owner, old.unit, text, turn)
                    current[position] = updated
                    result.record(updated, "exclude")
                    touched = True
            if not touched and re.search(r"改用|改成|换成|替换|会发|由.{0,8}(?:带|准备|提供)|(?:老师|朋友|同伴|家人|家长|姐姐|哥哥|教室|学校|主办方).{0,6}(?:带|准备|提供|发放|保管)|不带了|不用带", clause):
                return result.unknown("清单变更的具体物品及负责人")
    for fact in current:
        if not any(entry["object"] == fact.object and entry["action"] != "create" for entry in result.audit):
            result.record(Fact(**asdict(fact)), "unchanged")
    remaining = [fact.new_value for fact in current if not fact.excluded]
    result.reply = "、".join(remaining) + "。" if remaining else "这份清单中没有需要你自备的物品。"
    return result


def _ratio(turns):
    serving = r"(" + NUMBER + r")(?:人)?份"
    source = next(((i, text, re.search(serving, text)) for i, text in turns
                   if re.search(serving, text) and re.search(r"\d+(?:\.\d+)?\s*(?:千克|克|kg|g|毫升|升|ml|mL|L)", text)), None)
    if not source:
        return None
    index, original, source_match = source
    result = LedgerResult(route="ratio")
    original_count = number(source_match[1])
    target_count = original_count
    if original_count <= 0:
        return result.unknown("大于零的原始份数")
    unit_info = {"千克": ("mass", 1000), "kg": ("mass", 1000), "克": ("mass", 1), "g": ("mass", 1),
                 "升": ("volume", 1000), "L": ("volume", 1000), "毫升": ("volume", 1), "ml": ("volume", 1), "mL": ("volume", 1)}
    measure = re.search(r"(?:需要|需用|要用|用|调|配)(?:制)?\s*(.+)", original)
    if not measure:
        return result.unknown("材料的名称、数量及单位")
    raw = re.split(r"[。！？]", measure[1])[0].strip("的：: ")
    quantities = []
    for part in re.split(r"[、，,和]", raw.rstrip("。")):
        match = re.fullmatch(r"\s*([\u4e00-\u9fffA-Za-z]{1,12})\s*(\d+(?:\.\d+)?)\s*(千克|克|kg|g|毫升|升|ml|mL|L)\s*", part)
        if not match:
            return result.unknown("完整的原始材料用量及质量或体积单位")
        quantities.append(match.groups())
    if not quantities:
        return result.unknown("原始材料用量")
    for turn, text in turns:
        if turn <= index:
            continue
        matches = re.findall(r"(?:改(?:成|为|做)|只做|做|变成)\s*" + serving, text)
        if len(matches) > 1:
            return result.unknown("唯一的新份数")
        if matches:
            old_count, target_count = target_count, number(matches[0])
            result.record(Fact("份数", display(old_count), display(target_count), unit="份", user_text=text, turn=turn), "replace")
        # An unsupported change must not be silently ignored before scaling.
        if re.search(r"(?:改用|去掉|不要|换成)|(?:[\u4e00-\u9fff]+)(?:改为|改成)\s*\d+(?:克|g|毫升)", text):
            return result.unknown("材料修改后的完整配方及适用份数")
    if target_count <= 0:
        return result.unknown("大于零的新份数")
    answers = []
    for name, amount, unit in quantities:
        if unit not in unit_info:
            return result.unknown("可识别的材料单位")
        updated = number(amount) * target_count / original_count
        result.record(Fact(name, amount, display(updated), unit=unit, user_text=original, turn=index), "scale")
        answers.append(f"{name}{display(updated)}{unit}")
    result.reply = "、".join(answers) + "。"
    return result


def _schedule(turns):
    source = next(((i, text) for i, text in turns if len(re.findall(CLOCK, text)) >= 2), None)
    if not source:
        return None
    index, text = source
    result = LedgerResult(route="schedule")
    weekday = re.search(r"(?:周|星期)[一二三四五六日天]", text)
    prefix = weekday[0] + " " if weekday else ""
    events = []
    for clause in clauses(text):
        matches = list(re.finditer(CLOCK, clause))
        if not matches:
            continue
        if len(matches) != 1:
            return result.unknown("每项安排对应的唯一时间")
        match = matches[0]
        label = clause[:match.start()] + clause[match.end():]
        label = re.sub(r"^(?:周|星期)[一二三四五六日天]", "", label).strip()
        if not label:
            return result.unknown("时间对应的事项名称")
        fact = Fact(label, None, match[0], unit="时刻", user_text=text, turn=index, time=prefix.strip() or None)
        result.record(fact)
        events.append(fact)
    for turn, user in turns:
        if turn <= index:
            continue
        for clause in clauses(user):
            if not re.search(r"提前|推迟|延后|改到|改为", clause):
                continue
            move = re.search(r"(提前|推迟|延后)(" + NUMBER + r")分钟", clause)
            direct = re.search(r"(?:改到|改为)(" + CLOCK + r")", clause)
            if not move and not direct:
                return result.unknown("调整的分钟数或新时间")
            names = []
            for j, event in enumerate(events):
                label = re.sub(r"^(?:参加|去|领取|取|预约)", "", event.object)
                terms = {label[pos:pos + width] for width in (4, 3, 2)
                         for pos in range(max(0, len(label) - width + 1))}
                if any(term in clause for term in terms):
                    names.append(j)
            ordinal = re.search(r"第(" + NUMBER + r")项", clause)
            if ordinal:
                n = number(ordinal[1])
                names = [int(n) - 1] if n.denominator == 1 and 1 <= n <= len(events) else []
            if len(names) != 1:
                return result.unknown("需要调整的具体安排")
            j = names[0]
            old = events[j]
            if move:
                offset = number(move[2])
                if offset.denominator != 1:
                    return result.unknown("整数分钟的时间调整")
                new_minutes = clock_minutes(old.new_value) + int(offset) * (-1 if move[1] == "提前" else 1)
                if not 0 <= new_minutes < 1440:
                    return result.unknown("跨日后每项安排的具体日期")
                new_time = clock_text(new_minutes)
            else:
                new_time = direct[1]
            updated = Fact(old.object, old.new_value, new_time, unit=old.unit, user_text=user, turn=turn, time=old.time)
            events[j] = updated
            result.record(updated, "replace")
    for event in events:
        result.record(Fact(event.object, event.new_value, event.new_value, unit="时刻", user_text=event.user_text,
                           turn=event.turn, time=event.time), "retained")
    result.reply = "；".join(prefix + event.new_value + event.object for event in events) + "。"
    return result


def _status(turns):
    result = LedgerResult(route="reported_status")
    reports = []
    for turn, text in turns:
        if re.search(r"没有.{0,6}(?:更新|消息|报告|确认)|无新|没再|没去|没有再", text):
            continue
        stamp = re.search(CLOCK + r"|昨天(?:上午|下午|晚上)?|今早", text)
        reporter = re.search(r"(?:管理员|工作人员|老师|技师|前台|页面|短信|巡查记录|维修单|快递员|客服|站点|物流)", text)
        if reporter and re.search(r"说|显示|写|报告|通知|记录|消息|称", text):
            fact = Fact("用户转述状态", None, text, owner=reporter[0], user_text=text,
                        turn=turn, time=stamp[0] if stamp else "未注明时间")
            result.record(fact, "reported")
            reports.append(fact)
    if not reports:
        return result.unknown("明确的状态报告及来源")
    last = reports[-1]
    result.reply = f"最后收到的用户转述（{last.time}，来源：{last.owner}）：{last.user_text.rstrip('。')}。这不是实时核验；没有新的确认，无法确定此刻状态。"
    return result


def _route_time(turns):
    joined = "\n".join(text for _turn, text in turns)
    result = LedgerResult(route="journey_unknown")
    departure = re.search(r"(" + CLOCK + r").{0,10}?(?:出发|出门|离开)", joined)
    walk = re.search(r"(?:走到|步行到)(?:公交|地铁|火车|车)?站(?:要|需要|需|花)?(" + NUMBER + r")分钟", joined)
    waits = re.findall(r"(?:排队|等候|安检|候车).{0,8}?(?:花了|用去|用了|多花|又花|需)(" + NUMBER + r")分钟", joined)
    appointment = re.search(r"(" + CLOCK + r").{0,5}(?:电影|面试|预约|演出|会议)", turns[-1][1])
    if not departure or not walk or not appointment:
        return result.unknown("出发时间、到站耗时及目的地后续路程")
    minutes = clock_minutes(departure[1]) + int(number(walk[1])) + sum(int(number(x)) for x in waits)
    gap = clock_minutes(appointment[1]) - minutes
    result.record(Fact("到站并完成所述等待", departure[1], clock_text(minutes), unit="时刻", user_text=joined), "calculate")
    result.missing.append("从车站到最终目的地的耗时")
    result.reply = f"按已知路程及等待时间，约{clock_text(minutes)}完成到站/等待，距离{appointment[1]}还有{gap}分钟。但缺少从车站到最终目的地的耗时，无法判断能否赶上。"
    return result


def resolve(history, user):
    turns = active_turns(history, user)
    joined = "\n".join(text for _turn, text in turns)
    list_intent = bool(re.search(r"(?:只需|只要|我自己|自己|自备|我需要).{0,12}(?:带|准备|携带)|清单|列.{0,8}(?:物品|东西)", user))
    if list_intent:
        result = _items(turns)
        if result:
            return result
        if re.search(r"要带|带上|需带|携带|清单|准备", joined):
            return LedgerResult(route="clarification", reply="我没能可靠核对清单的负责人或变更；请重新列出物品及谁负责准备。",
                                missing=["清单物品、负责人或变更"])
    schedule_intent = bool(re.search(r"(?:原|最新|目前|两项|所有|更新|新).{0,8}(?:时间|安排)|安排.{0,5}列|两件事", user))
    if schedule_intent:
        result = _schedule(turns)
        if result:
            return result
        if re.search(CLOCK, joined):
            return LedgerResult(route="clarification", reply="我没能可靠匹配每个时间对应的事项；请说明要修改哪一项及其新时间。",
                                missing=["事项与对应时间"])
    ratio_intent = bool(re.search(r"(" + NUMBER + r")(?:人)?份", joined)
                        and re.search(r"用量|克数|多少|换算|用多少|材料|比例", user))
    if ratio_intent:
        result = _ratio(turns)
        if result:
            return result
        return LedgerResult(route="clarification", reply="我没能可靠识别份数、材料或单位；请提供原配方和目标份数。",
                            missing=["原配方、单位及目标份数"])
    if re.search(r"状态|最后.{0,8}(?:确认|记录|哪一步)|现在.{0,5}(?:确定|确认|情况)", user):
        return _status(turns)
    if re.search(r"能赶上|赶得上|来得及|能到吗|能按时", user) and re.search(r"车站|公交站|地铁站", joined):
        return _route_time(turns)
    return LedgerResult(audit=[dict(action="no_supported_intent", user_text=user, turn=len(history))])
