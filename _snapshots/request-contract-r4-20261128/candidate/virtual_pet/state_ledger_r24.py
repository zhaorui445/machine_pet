"""Source-grounded short-term ledger for appointment and packing-list updates."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Fact:
    value: str
    source: str
    turn: int


def build_ledger(history, current):
    return [Fact(user, user, index) for index, (user, _assistant) in enumerate(history)] + [
        Fact(current, current, len(history))]


def _clock_minutes(value):
    hour, minute = map(int, value.split(':'))
    if hour > 23 or minute > 59:
        return None
    return hour * 60 + minute


def _clock_text(value):
    value %= 1440
    return f"{value // 60:02d}:{value % 60:02d}"


def _schedule_reply(facts, current):
    if not re.search(r"列出|写出|告诉我|分别|两项", current):
        return None
    turns = [fact.value for fact in facts]
    initial_index = next((i for i, text in enumerate(turns[:-1])
                          if len(re.findall(r"(?<!\d)\d{1,2}:\d{2}(?!\d)", text)) >= 2), None)
    if initial_index is None:
        return None
    source = turns[initial_index]
    weekday = re.search(r"周[一二三四五六日天]", source)
    day = weekday[0] + " " if weekday else ""
    segments = re.split(r"[，,；;。\n]", source)
    events = []
    for segment in segments:
        match = re.search(r"(\d{1,2}:\d{2})", segment)
        if not match:
            continue
        minutes = _clock_minutes(match[1])
        if minutes is None:
            return None
        label = (segment[:match.start()] + segment[match.end():]).strip()
        label = re.sub(r"^周[一二三四五六日天]\s*", "", label)
        label = label.strip(" ：:，,；;")
        if not label:
            return None
        events.append({"minutes": minutes, "label": label, "source": segment, "updated_by": None})
    if len(events) != 2:
        return None

    for fact in facts[initial_index + 1:]:
        text = fact.value
        update_clauses = [clause for clause in re.split(r"[，,；;。\n]", text)
                          if re.search(r"(?:提前|推迟|延后)\s*\d+\s*分钟|(?:时间)?改到\s*\d{1,2}:\d{2}", clause)]
        if not update_clauses:
            if re.search(r"提前|推迟|延后|改到", text):
                return None
            continue
        if len(update_clauses) != 1:
            return None
        clause = update_clauses[0]
        if any(re.search(r"提前|推迟|延后|改到", other) for other in re.split(r"[，,；;。\n]", text) if other != clause):
            return None
        move = re.search(r"(提前|推迟|延后)\s*(\d+)\s*分钟", clause)
        replacement = re.search(r"(?:时间)?改到\s*(\d{1,2}:\d{2})", clause)
        targeted = []
        for index, event in enumerate(events):
            label = re.sub(r"^(?:参加|去|到|看|上|预约|进行)", "", event["label"])
            tokens = {label[i:i + width] for width in (4, 3, 2)
                      for i in range(max(0, len(label) - width + 1))}
            if any(token in clause for token in tokens if token):
                targeted.append(index)
        ordinal = re.search(r"第([一二两12])项", clause)
        if ordinal:
            targeted = [0 if ordinal[1] in ("一", "1") else 1]
        if len(targeted) != 1:
            return None
        index = targeted[0]
        if move:
            offset = int(move[2]) * (1 if move[1] == "推迟" or move[1] == "延后" else -1)
            events[index]["minutes"] += offset
        else:
            new_time = _clock_minutes(replacement[1])
            if new_time is None:
                return None
            events[index]["minutes"] = new_time
        events[index]["updated_by"] = fact.source

    latest = "\n".join(turns[initial_index + 1:])
    if not re.search(r"(?:提前|推迟|延后|改到|不变|照旧)", latest):
        return None
    values = [f"{day}{_clock_text(event['minutes'])}{event['label']}" for event in events]
    return "；".join(values) + "。"


def _extract_initial_items(source):
    match = re.search(r"(?:要带|携带|带上|准备(?:带)?)\s*([^。！？\n]+)|"
                      r"(?<!不)带\s*([^。！？\n]+)", source)
    if not match:
        return None
    raw = (match[1] or match[2]).strip(" ，,：:")
    if re.search(r"(?:以及|等物品|之类)", raw):
        return None
    items = [part.strip() for part in re.split(r"[、，,和及]", raw) if part.strip()]
    return items if 2 <= len(items) <= 12 else None


def _list_reply(facts, current):
    if not re.search(r"(?:只列|列出|列一下|只报).{0,12}(?:自己|我|物品|东西|用品)|"
                     r"(?:我自己|自己)(?:要|需)?带的(?:物品|东西|用品)", current):
        return None
    items = None
    start = 0
    for index, fact in enumerate(facts[:-1]):
        parsed = _extract_initial_items(fact.value)
        if parsed:
            items, start = parsed, index
            break
    if not items:
        return None
    values = list(items)
    excluded = set()
    for fact in facts[start + 1:]:
        text = fact.value
        for match in re.finditer(r"([\u4e00-\u9fff]{1,8})(?:由|让)(?:同伴|朋友|老师|教室|主办方|家人).{0,6}(?:准备|提供|带)", text):
            excluded.add(match[1])
        for match in re.finditer(r"([\u4e00-\u9fff]{1,8}?)(?:改成|换成|替换为)([\u4e00-\u9fff]{1,8})", text):
            old, new = match.groups()
            positions = [i for i, value in enumerate(values) if old in value or value in old]
            if len(positions) != 1:
                return None
            values[positions[0]] = new
    result = [value for value in values if not any(value == item or item in value for item in excluded)]
    if not result:
        return None
    return "、".join(result) + "。"


def _status_reply(facts, current):
    if not re.search(r"状态|最后一次|最后确认|目前情况|现在能确认|最后到哪一步", current):
        return None
    states = (
        (r"(?:更换.{0,12}后.{0,8})?(?:读数|显示|运行)?恢复正常|测试(?:通过|成功)|试印成功", "用户报告的测试/读数已恢复正常"),
        (r"已交给(?:派送员|快递员)|开始派送", "包裹已交给派送员"),
        (r"等待(?:自提|取件)|待分拣", "包裹仍在等待处理"),
        (r"(?:已取走|已领取)", "包裹已被取走"),
        (r"(?:仍在检查|仍在维修|仍未修|还没修|无显示|缺纸|故障)", "设备最后报告为仍在检修或存在故障"),
        (r"(?:阀门|水阀).{0,8}(?:已关闭|关上)", "水阀最后报告为已关闭"),
    )
    events = []
    for fact in facts[:-1]:
        for pattern, label in states:
            if re.search(pattern, fact.value):
                stamp = re.search(r"(\d{1,2}:\d{2}|昨天(?:上午|下午|晚上)?|今早)", fact.value)
                events.append((fact.turn, stamp[1] if stamp else "未注明时间", label, fact.source))
    if not events:
        return None
    _turn, stamp, label, source = events[-1]
    return (f"最后一次用户提供的记录（{stamp}）是：{source.rstrip('。！？')}。"
            "这只能说明当时的报告内容；没有新的确认，无法判断此刻的实时状态。")


def _unknown_route_reply(facts, current):
    joined = "\n".join(fact.value for fact in facts)
    departure = re.search(r"(\d{1,2}:\d{2}).{0,8}(?:离开|出发)", joined)
    walk = re.search(r"(?:走到|步行到)(?:公交)?站.{0,6}?(?:要|需|花)?\s*(\d+)分钟", joined)
    extra = re.search(r"(?:等候上车|排队上车|等红灯|等灯).{0,6}?(?:又)?(?:花了?|用)(\d+)分钟", joined)
    event = re.search(r"(\d{1,2}:\d{2})的电影|电影.{0,8}(\d{1,2}:\d{2})开始", current)
    if not (departure and walk and extra and event and re.search(r"赶上|来得及|能到", current)):
        return None
    start = _clock_minutes(departure[1])
    if start is None:
        return None
    station = start + int(walk[1])
    boarded = station + int(extra[1])
    movie_time = _clock_minutes(event[1] or event[2])
    if movie_time is None:
        return None
    gap = movie_time - boarded
    if gap < 0:
        return f"到公交站约{_clock_text(station)}，按已述等待时间约{_clock_text(boarded)}上车；电影{event[1] or event[2]}开始。缺少公交行驶及下车后到影院的时间，无法判断能否赶上。"
    return f"到公交站约{_clock_text(station)}，按已述等待时间约{_clock_text(boarded)}上车，距电影开始还有{gap}分钟；但未提供公交行驶及下车后到影院的时间，无法判断能否赶上。"


def structured_reply(history, current):
    """Render only high-confidence updates whose source is user-authored text."""
    facts = build_ledger(history, current)
    return (_schedule_reply(facts, current) or _list_reply(facts, current)
            or _status_reply(facts, current) or _unknown_route_reply(facts, current))
