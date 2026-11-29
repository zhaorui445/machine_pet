"""Resolve conversational alarm requests without claiming device access."""
import re
from datetime import date, timedelta


_REQUEST = re.compile(
    r"^(?:小满[，,：:]\s*)?(?:请|麻烦|能不能|可不可以)?\s*"
    r"(?:帮我|替我|给我)?\s*(?:先)?(?:设|定|加|建|创建|安排)"
    r".{0,35}(?:闹钟|定时提醒)"
)
_NON_ACTION = re.compile(r"提醒文字|提示语|写一句|拟一句|怎么|如何|(?:了吗|了没有)[？?。]?$")
_ONCE = re.compile(r"(?:只|仅|就)(?:响|提醒|设置)?一次|一次性|别重复|不要重复|不重复")
_REPEAT = re.compile(r"每天|每日|每周|工作日都|反复")
_DAY = r"(?:今天|明天|后天|大后天|\d{4}-\d{2}-\d{2})"
_CLOCK = r"(?:(?:早上|上午|中午|下午|晚上|凌晨)?[零〇一二两三四五六七八九十\d]{1,3}点(?:半|[零〇一二两三四五六七八九十\d]{1,3}分)?|\d{1,2}[:：]\d{2})"
_FOLLOWUP = re.compile(rf"^(?:改成|就定|就|那就)?(?:{_DAY}|{_CLOCK}|{_ONCE.pattern}|{_REPEAT.pattern}|[、 ，。！,.])+[。！]?$")
_ASK_DATE = "要在哪一天响？目前还没有设置。"
_ASK_TIME = "那天几点响？目前还没有设置。"
_CLAIM = re.compile(
    r"(?:闹钟.{0,18}(?:已(?:经)?设|设置为|设好了)|"
    r"(?:已(?:经)?|我(?:会|将|来))[^。！？；\n]{0,14}(?:设|定)[^。！？；\n]{0,25}闹钟|"
    r"我(?:会|将|来)(?:帮你|替你)(?:让|通知|联系)(?:快递员|配送员|送货员)|"
    r"我会让(?:快递员|配送员|送货员).{0,35}(?:(?:只在|写在).{0,6}正文|并(?:只|会)?写))"
)


def valid_clock(text):
    if match := re.fullmatch(r"(\d{1,2})[:：](\d{2})", text):
        return int(match[1]) < 24 and int(match[2]) < 60
    match = re.fullmatch(r"(早上|上午|中午|下午|晚上|凌晨)?(.+?)点(?:(半)|(.+?)分)?", text)
    if match is None:
        return False

    def number(value):
        if value.isascii() and value.isdecimal():
            return int(value)
        digits = dict(zip("零一二三四五六七八九", range(10))) | {"〇": 0, "两": 2}
        if value in digits:
            return digits[value]
        if value.count("十") == 1:
            tens, ones = value.split("十")
            return 10 * digits.get(tens or "一", 100) + digits.get(ones or "零", 100)
        return 100

    hour = number(match[2])
    minute = 30 if match[3] else number(match[4]) if match[4] else 0
    return (1 <= hour <= 12 if match[1] else 0 <= hour < 24) and 0 <= minute < 60


def alarm_reply(user, get_history, today=None):
    if _NON_ACTION.search(user):
        return None
    today = today if today is not None else date.today()
    if _REQUEST.match(user):
        parts = [user]
    elif _FOLLOWUP.fullmatch(user) and any(ch.isalnum() for ch in user):
        parts = [user]
        for previous, reply in reversed(get_history()):
            if reply not in (_ASK_DATE, _ASK_TIME):
                return None
            parts.insert(0, previous)
            if _REQUEST.match(previous):
                break
        else:
            return None
    else:
        return None

    date_text, clock, frequency = None, None, None
    for part in parts:
        dates = re.findall(_DAY, part)
        times = re.findall(_CLOCK, part)
        if dates:
            date_text = dates[-1]
        if times:
            clock = times[-1]
        last_frequency = [(m.start(), 'once') for m in _ONCE.finditer(part)]
        last_frequency += [(m.start(), 'repeat') for m in _REPEAT.finditer(part)
                           if part[max(0, m.start() - 1):m.start()] not in ('不', '别')]
        if last_frequency:
            frequency = max(last_frequency)[1]
    if frequency == 'repeat':
        return "我还没有设置闹钟。目前提醒面板支持单次提醒。"
    if not date_text:
        return _ASK_DATE
    if not clock or not valid_clock(clock):
        return _ASK_TIME
    relative = {'今天': 0, '明天': 1, '后天': 2, '大后天': 3}
    try:
        day = today + timedelta(days=relative[date_text]) if date_text in relative else date.fromisoformat(date_text)
    except ValueError:
        return _ASK_DATE
    if day < today:
        return _ASK_DATE
    return f"日期是{day.isoformat()}，时间是{clock}。我还没有设置设备闹钟，可在提醒面板添加单次提醒。"


def claims_unavailable_execution(answer):
    for clause in re.split(r'[。！？；\n]|[，,](?=但是|但|不过|然而)', answer):
        if (match := _CLAIM.search(clause)) and not re.search(
                r"没有|没能|尚未|未能|无法|不能|不会|请问", clause[:match.end()]):
            return True
    return False
