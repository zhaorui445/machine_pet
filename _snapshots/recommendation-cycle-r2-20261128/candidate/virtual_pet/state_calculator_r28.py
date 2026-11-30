"""R28 deterministic current-value schedule rendering over the R27 calculator."""
import re

try:
    from .state_calculator_r27 import deterministic_reply as _r27_reply
except ImportError:
    from state_calculator_r27 import deterministic_reply as _r27_reply


WEEKDAY = re.compile(r"周[一二三四五六日天]")
CLOCK = re.compile(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)")
UPDATE = re.compile(r"([^，,。；;]+?)(?:时间)?(?:改(?:到|为|成)|挪到|移到|调整到|提前到|推迟到|延到)\s*([01]?\d|2[0-3]):([0-5]\d)")


def _clean_event(text):
    return re.sub(r"^(?:到|做|和)\s*", "", text.strip())


def _schedule_reply(history, current):
    if not re.search(r"(?:列出|写出|整理|按时间|时间顺序|安排|事项)", current):
        return None
    users = [user for user, _ in history] + [current]
    source = next((text for text in users[:-1]
                   if WEEKDAY.search(text) and len(CLOCK.findall(text)) >= 2), None)
    if not source:
        return None
    day = WEEKDAY.search(source)[0]
    events = []
    matches = list(CLOCK.finditer(source))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(source)
        event = _clean_event(source[match.end():end].strip(" ，,。；;"))
        if event:
            events.append({"time": f"{int(match[1]):02d}:{match[2]}", "event": event})
    if len(events) < 2:
        return None

    changed = False
    for text in users:
        for update in UPDATE.finditer(text):
            subject = re.sub(r"(?:的)?时间$", "", update[1].strip())
            subject = re.sub(r"^(?:把|将)", "", subject)
            hits = [item for item in events if subject and
                    (subject in item["event"] or item["event"] in subject)]
            if len(hits) != 1:
                return None
            hits[0]["time"] = f"{int(update[2]):02d}:{update[3]}"
            changed = True
    if not changed:
        return None
    events.sort(key=lambda item: item["time"])
    return "；".join(f"{day}{item['time']}{item['event']}" for item in events) + "。"


def _partial_route(history, current):
    texts = [user for user, _ in history] + [current]
    joined = "\n".join(texts)
    if not re.search(r"能赶上|赶得上|来得及|能准时|能按时", current):
        return None
    start = re.search(r"(?<!\d)(\d{1,2}:\d{2})(?!\d).{0,20}(?:出发|离开|出来)", joined)
    target = re.search(r"(\d{1,2}:\d{2})的?(?:班车|接驳车|预约|面试|会议|活动|课程|集合)", current)
    if not (start and target):
        return None
    start_hour, start_minute = map(int, start[1].split(":"))
    end_hour, end_minute = map(int, target[1].split(":"))
    spans = re.findall(
        r"(?:步行|走到|排队|安检|等候|等车|找车|取车|取物|取出|取回|取寄存物|领取|办理)"
        r".{0,20}?(?:又用(?:了)?|又用了|用了|花了|要|需要)\s*(\d+)\s*分钟", joined)
    if (start_hour > 23 or end_hour > 23 or start_minute > 59 or end_minute > 59 or not spans):
        return None
    reached = start_hour * 60 + start_minute + sum(map(int, spans))
    due = end_hour * 60 + end_minute
    gap = due - reached
    reached_text = f"{(reached // 60) % 24:02d}:{reached % 60:02d}"
    waypoint = re.search(r"(?:到|至)([\u4e00-\u9fffA-Za-z]{2,12}(?:门口|入口|停车场|接送点|集合点|站台|站))", joined)
    place = waypoint[1] if waypoint else "最后已知地点"
    if gap < 0:
        return f"按已知路段约{reached_text}到达{place}，已晚于{target[1]}；后续路程未知，无法判断能否准时到达。"
    return f"按已知路段约{reached_text}到达{place}，距{target[1]}有{gap}分钟；还缺少到集合地点的路程，无法判断能否准时到。"


def deterministic_reply(history, current):
    if answer := _schedule_reply(history, current):
        return answer
    if answer := _partial_route(history, current):
        return answer
    combined = "\n".join([user for user, _ in history] + [current])
    if (re.search(r"(?:损坏|破损|坏了|坏掉|裂开|磕裂).{0,24}(?:替换|更换|补发|换|补)|(?:替换|更换|补发).{0,18}(?:损坏|破损|坏了|坏掉|磕裂)", combined)
            and re.search(r"(?:库存|还剩|剩余).{0,12}(?:多少|几只|几个|数量)", current)
            and re.search(r"(?:收到|进货|入库|进了|原有|共有|共计)", combined)
            and not re.search(r"(?:已包含在|已经计入|明确计入).{0,12}(?:卖出|领用|发出)", combined)):
        return "目前缺少坏件是否计入已领用或售出数量、替换件从哪个库存来源扣除的信息，无法可靠计算；请先确认这两项。"
    return _r27_reply(history, current)
