"""R27 conservative arithmetic; unresolved event scope fails closed."""
import re

try:
    from .fact_ledger_r25 import display, number
    from .state_calculator_r26 import deterministic_reply as _r26_reply
except ImportError:
    from fact_ledger_r25 import display, number
    from state_calculator_r26 import deterministic_reply as _r26_reply


NUM = r"(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百]+)"


def _ambiguous_stock(history, current):
    text = "\n".join([user for user, _ in history] + [current])
    if not re.search(r"(?:损坏|破损|坏了|裂开).{0,18}(?:替换|更换|补发|换)|(?:替换|更换|补发).{0,18}(?:损坏|破损|坏了)", text):
        return None
    if not re.search(r"(?:库存|还剩|剩余).{0,12}(?:多少|几件|几个|几米|数量)", current):
        return None
    if re.search(r"(?:包含在|计入了|不包含在|不计入).{0,12}(?:发出|领走|用掉|消耗)", text):
        return None
    if not re.search(r"(?:收到|进货|入库|原有|共有|共计)\s*" + NUM, text):
        return None
    return "目前缺少损坏件是否计入已发出数量、替换件从哪个库存来源扣除的信息，无法可靠计算；请先确认这两项。"


def _roll_stock(history, current):
    texts = [user for user, _ in history] + [current]
    joined = "\n".join(texts)
    initial = re.search(r"(" + NUM + r")\s*卷.{0,8}?(?:每卷|一卷)(?:长度)?\s*(" + NUM + r")\s*米", joined)
    used = re.findall(r"(?:用掉|用去|使用|剪掉)了?\s*(" + NUM + r")\s*卷", joined)
    if not initial or not used or not re.search(r"还剩|剩余|库存", current):
        return None
    rolls, meters = number(initial[1]), number(initial[2])
    remaining = rolls - sum(number(value) for value in used)
    if remaining < 0:
        return None
    total = remaining * meters
    return f"还剩{display(remaining)}卷，总长{display(total)}米。"


def _partial_route(history, current):
    texts = [user for user, _ in history] + [current]
    joined = "\n".join(texts)
    if not re.search(r"能赶上|赶得上|来得及|能按时", current):
        return None
    start = re.search(r"(?<!\d)(\d{1,2}:\d{2})(?!\d).{0,18}(?:出发|离开)", joined)
    target = re.search(r"(\d{1,2}:\d{2})的?(?:班车|接驳车|预约|面试|会议|活动|课程)", current)
    if not (start and target):
        return None
    hour, minute = map(int, start[1].split(":"))
    target_hour, target_minute = map(int, target[1].split(":"))
    if hour > 23 or target_hour > 23 or minute > 59 or target_minute > 59:
        return None
    spans = re.findall(r"(?:步行|走到|排队|安检|等候|等车|找车|取车|办理).{0,16}?(?:又用(?:了)?|用了|花了|要|需|需要)\s*(\d+)\s*分钟", joined)
    if not spans:
        return None
    elapsed = sum(map(int, spans))
    reached = hour * 60 + minute + elapsed
    due = target_hour * 60 + target_minute
    gap = due - reached
    reached_text = f"{(reached // 60) % 24:02d}:{reached % 60:02d}"
    intermediate = re.search(r"(?:到|至)(公交站|地铁站|停车场|站台|入口|集合点)", joined)
    waypoint = intermediate[1] if intermediate else "最后已知地点"
    if gap < 0:
        return f"按已知路段约{reached_text}到达{waypoint}，已晚于{target[1]}；未提供后续路程，无法判断能否按时到达。"
    return f"按已知路段约{reached_text}到达{waypoint}，距{target[1]}还有{gap}分钟；但缺少从该处到乘车点或目的地的时间，无法判断能否赶上。"


def deterministic_reply(history, current):
    if answer := _ambiguous_stock(history, current):
        return answer
    if answer := _roll_stock(history, current):
        return answer
    if answer := _partial_route(history, current):
        return answer
    return _r26_reply(history, current)
