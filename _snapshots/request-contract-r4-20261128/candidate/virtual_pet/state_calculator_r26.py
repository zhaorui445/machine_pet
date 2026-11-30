"""R26 deterministic quantity handling layered over the unchanged calculator."""
import re

try:
    from .state_calculator import deterministic_reply as _existing_reply
    from .fact_ledger_r25 import display, number
except ImportError:
    from state_calculator import deterministic_reply as _existing_reply
    from fact_ledger_r25 import display, number


def _replacement_stock(history, current):
    texts = [user for user, _assistant in history] + [current]
    joined = "\n".join(texts)
    initial = re.search(r"(?:原有|收到|买了|共|有)?\s*(\d+)\s*包.{0,14}?每包(?:有)?\s*(\d+)\s*(粒|颗|个)", joined)
    if not initial:
        return None
    replacement = re.search(
        r"(\d+)\s*(粒|颗|个).{0,12}?(?:没发芽|未发芽|不发芽|枯了|坏了).{0,20}?(?:换成新|补上新|补栽|替换为新)", joined
    )
    sown = re.findall(r"(?:播下|种下|撒下|种了)(?:了)?\s*(\d+)\s*(粒|颗|个)", joined)
    if not replacement or not sown:
        return None
    pack_count, per_pack, unit = int(initial[1]), int(initial[2]), initial[3]
    if replacement[2] != unit or any(item_unit != unit for _amount, item_unit in sown):
        return None
    remaining = pack_count * per_pack - sum(int(amount) for amount, _item_unit in sown)
    if remaining < 0:
        return None
    if not re.search(r"(?:现有|还剩|可用|库存)", current):
        return None
    return (f"未播种的库存还有{remaining}{unit}。" 
            f"补上的{replacement[1]}{unit}用于替换未发芽的种子，不另计为库存。")


def _ambiguous_replacement(history, current):
    texts = [user for user, _assistant in history] + [current]
    joined = "\n".join(texts)
    count = r"(?:\d+|[零一二两三四五六七八九十百]+)"
    initial = re.search(r"(?:仓库)?(?:收到|有)\s*(" + count + r")\s*盒.{0,12}?每盒\s*(" + count + r")\s*(个|件)", joined)
    issued = re.search(r"(?:已|已经)?发出\s*(" + count + r")\s*(个|件)", joined)
    damaged = re.search(r"(?:另有|另外|其中)\s*(" + count + r")\s*(个|件).{0,12}破损.{0,20}(?:替换|更换)", joined)
    asks_stock = re.search(r"(?:库存|还剩|剩余).{0,12}(?:多少|几个|几件)|合格.{0,12}(?:剩|库存)", current)
    if not (initial and issued and damaged and asks_stock):
        return None
    if initial[3] != issued[2] or initial[3] != damaged[2]:
        return None
    damaged_count, issued_count = display(number(damaged[1])), display(number(issued[1]))
    return (f"还不能可靠计算：请确认破损的{damaged_count}{damaged[2]}是否已包含在发出的"
            f"{issued_count}{issued[2]}中，以及替换用的新件是否从这批库存扣除。")


def _transit_eta(history, current):
    texts = [user for user, _assistant in history] + [current]
    joined = "\n".join(texts)
    start = re.search(r"(\d{1,2}:\d{2}).{0,12}(?:离开|出发).{0,12}(?:步行|走).{0,8}(?:到|至).{0,12}?(\d+)分钟", joined)
    security = re.search(r"(?:安检|进站).{0,8}(?:又用(?:了)?|又用了|用了)\s*(\d+)分钟", joined)
    appointment = re.search(r"(\d{1,2}:\d{2})的?(预约|面试|会议|检查|课程)", current)
    if not (start and security and appointment and re.search(r"能赶上|赶得上", current)):
        return None
    hour, minute = map(int, start[1].split(":"))
    arrival = hour * 60 + minute + int(start[2]) + int(security[1])
    target_hour, target_minute = map(int, appointment[1].split(":"))
    target = target_hour * 60 + target_minute
    if hour > 23 or target_hour > 23 or minute > 59 or target_minute > 59:
        return None
    gap = target - arrival
    arrival_text = f"{(arrival // 60) % 24:02d}:{arrival % 60:02d}"
    venue = {"预约": "预约地点", "面试": "面试地点", "会议": "会议地点",
             "检查": "检查地点", "课程": "上课地点"}[appointment[2]]
    if gap < 0:
        return f"按已知时间，约{arrival_text}完成到站和安检，已晚于{appointment[1]}；缺少后续路程信息，无法判断是否能到达{venue}。"
    return (f"按已知时间，约{arrival_text}完成到站和安检，距{appointment[1]}还有{gap}分钟；"
            f"但缺少后续交通及到{venue}的时间，无法判断能否赶上。")


def deterministic_reply(history, current):
    if answer := _ambiguous_replacement(history, current):
        return answer
    if answer := _transit_eta(history, current):
        return answer
    if answer := _replacement_stock(history, current):
        return answer
    return _existing_reply(history, current)
