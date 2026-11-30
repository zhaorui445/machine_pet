"""R34 preserves recognizable transit waypoint names in partial-route replies."""
import re

try:
    from .state_calculator_r32 import deterministic_reply as _r32_reply
except ImportError:
    from state_calculator_r32 import deterministic_reply as _r32_reply


_WAYPOINT = re.compile(r"(?:到|至)([\u4e00-\u9fffA-Za-z0-9]{2,16}(?:候车点|上车点|站台|站点|地铁口|公交站|入口|门口|站))")


def deterministic_reply(history, current):
    answer = _r32_reply(history, current)
    if not answer:
        return answer
    place = _WAYPOINT.search("\n".join([user for user, _ in history] + [current]))
    if place and "最后已知地点" in answer:
        answer = answer.replace("最后已知地点", place[1])
    return answer
