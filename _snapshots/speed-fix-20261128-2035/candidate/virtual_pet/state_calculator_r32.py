"""R32 route-time extension; unknown downstream travel remains explicit."""
import re

try:
    from .state_calculator_r28 import deterministic_reply as _r28_reply
except ImportError:
    from state_calculator_r28 import deterministic_reply as _r28_reply


_TIME = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_DURATION = re.compile(
    r"(?:步行|走到|排队|安检|等候|等车|找车|取车|取物|取出|取回|领取|办理|取[^，,。；;]{0,10})"
    r"[^，,。；;]{0,14}?(?:又用(?:了)?|用了|又花了|花了|需要|要)\s*(\d+)\s*分钟"
)
_TARGET = re.compile(r"(\d{1,2}:\d{2})的?(?:班车|接驳车|预约|面试|会议|活动|课程|集合|讲座|演讲|演出|聚会|报到)")
_PLACE = re.compile(r"(?:到|至)([\u4e00-\u9fffA-Za-z]{2,12}(?:门口|入口|停车场|接送点|集合点|站台|站|口))")


def _partial_route(history, current):
    if not re.search(r"能赶上|赶得上|来得及|能准时|能按时", current):
        return None
    all_users = [user for user, _answer in history] + [current]
    joined = "\n".join(all_users)
    start = re.search(r"(?<!\d)(\d{1,2}:\d{2})(?!\d).{0,24}(?:出发|离开|出来|启程)", joined)
    target = _TARGET.search(current)
    durations = [int(value) for value in _DURATION.findall(joined)]
    if not start or not target or not durations:
        return None
    sh, sm = map(int, start[1].split(":"))
    th, tm = map(int, target[1].split(":"))
    if sh > 23 or th > 23 or sm > 59 or tm > 59:
        return None
    arrival = sh * 60 + sm + sum(durations)
    due = th * 60 + tm
    arrival_text = f"{(arrival // 60) % 24:02d}:{arrival % 60:02d}"
    place = _PLACE.search(joined)
    waypoint = place[1] if place else "最后已知地点"
    if due < arrival:
        return f"按已知路段约{arrival_text}到达{waypoint}，已晚于{target[1]}；后续路程未知，无法判断能否准时到。"
    return f"按已知路段约{arrival_text}到达{waypoint}，距{target[1]}还有{due-arrival}分钟；缺少后续路程，无法判断能否准时到。"


def deterministic_reply(history, current):
    if answer := _partial_route(history, current):
        return answer
    return _r28_reply(history, current)
