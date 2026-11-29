"""Local clock and countdown intents."""
from datetime import datetime
import re


PREFIX = re.compile(r"^(?:小满[，,：:]\s*)?(?:请|麻烦)?(?:帮我|给我|替我)?\s*")
NUMBER = r"[0-9零〇一二两三四五六七八九十百千]{1,5}"
UNIT = r"小时|分钟|秒钟|分|秒"
DURATION = re.compile(rf"({NUMBER})\s*(个)?\s*({UNIT})(半)?")
WEEKDAYS = "一二三四五六日"
TIMER_START = re.compile(
    r"^(?:开始(?:一个)?(?:倒计时|计时)|(?:设(?:置|定)?|开(?:启)?|启动|来|创建)"
    r"(?:一[个下])?\s*(?:倒计时|计时器|计时)|倒计时|计时)\s*[：:，,]?\s*(.*)$"
)
TIMER_SUFFIX = re.compile(
    r"^(?:设(?:置|定)?|开(?:启)?|启动|来|开始|创建)?\s*(?:一个)?"
    r"\s*((?:半|[0-9零〇一二两三四五六七八九十百千]).*?)"
    r"(?:的)?(?:倒计时|计时器|计时)(?:吧)?$"
)
TIMER_QUERY = re.compile(r"^(?:(?:查看|查询|看一下)(?:当前|所有)?(?:倒计时|计时器)|(?:现在)?(?:倒计时|计时器|计时)(?:还)?(?:剩|有)(?:余)?(?:多少(?:时间|分钟|秒)?|多久)(?:了)?|还剩多少时间|计时结束了吗)$")
TIMER_CANCEL = re.compile(r"^(?:取消|停止|结束)(?:这个|当前|刚才的)?(?:倒计时|计时器|计时)(?:\s*[#＃]\s*([0-9]{1,12}))?$")
CLOCK_QUERY = re.compile(
    r"^(?:告诉我|看一下|查一下|问一下)?[，, ]*(?:现在|今天|此刻|当前|本地)?"
    r"(?:是)?(?:几点(?:钟|几分)?(?:了|啦|呢)?|什么时间|什么日期|几月几号|几号(?:了)?|"
    r"星期几(?:了)?|礼拜几|周几|当前时间|当前日期|时间|日期|查看时间)$"
)


def number(text):
    if text.isascii() and text.isdecimal():
        return int(text)
    digits = dict(zip("零一二三四五六七八九", range(10))) | {"两": 2, "〇": 0}
    if text in digits:
        return digits[text]
    match = re.fullmatch(r"([一二两三四五六七八九])?(千)?([零〇一二两三四五六七八九])?(百)?([零〇一二两三四五六七八九])?(十)?([零〇一二两三四五六七八九])?", text)
    if not match:
        return None
    total = 0
    for digit, unit, weight in ((1, 2, 1000), (3, 4, 100), (5, 6, 10)):
        if match[unit]:
            total += digits.get(match[digit] or "一", 1) * weight
        elif match[digit] not in (None, "零", "〇"):
            return None
    return total + digits.get(match[7] or "零", 0) if total else None


def duration_seconds(text):
    text = text.strip().removesuffix("的").strip()
    if text in {"半小时", "半个小时"}:
        return 1800
    if text in {"半分", "半分钟"}:
        return 30
    text = re.sub(r"(小时)零(?=[一二两三四五六七八九\d])", r"\1", text)
    position, total, previous = 0, 0, 3601
    while position < len(text):
        match = DURATION.match(text, position)
        if not match:
            return None
        value = number(match[1])
        unit = 3600 if match[3] == "小时" else 60 if match[3].startswith("分") else 1
        if value is None or unit >= previous or (match[4] and unit == 1):
            return None
        total += value * unit + (unit // 2 if match[4] else 0)
        previous, position = unit, match.end()
        while position < len(text) and text[position].isspace():
            position += 1
    return total if 1 <= total <= 86400 else None


def timer_intent(message):
    text = PREFIX.sub("", message).strip().rstrip("。！!？?").removesuffix("吧").strip()
    if TIMER_QUERY.fullmatch(text):
        return "status", None
    if match := TIMER_CANCEL.fullmatch(text):
        return "cancel", int(match[1]) if match[1] is not None else None
    match = TIMER_START.fullmatch(text) or TIMER_SUFFIX.fullmatch(text)
    if not match:
        return None
    rest = match[1].strip()
    # Only parameter text may follow an execution request.
    if rest and not re.match(r"^(?:半|[0-9零〇一二两三四五六七八九十百千])", rest):
        return None
    return "start", duration_seconds(rest)


def duration_label(seconds):
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    parts = [f"{value}{unit}" for value, unit in ((hours, "小时"), (minutes, "分钟"), (seconds, "秒")) if value]
    return "".join(parts) or "0秒"


def clock_reply(message, timestamp):
    text = PREFIX.sub("", message).strip().rstrip("？?。！!")
    if not CLOCK_QUERY.fullmatch(text):
        return None
    local_time = datetime.fromtimestamp(timestamp).astimezone()
    weekdays = WEEKDAYS[local_time.weekday()]
    return f"本机时间是 {local_time:%Y年%m月%d日}，星期{weekdays}，{local_time:%H:%M:%S}。"
