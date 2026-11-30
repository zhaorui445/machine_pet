# -*- coding: utf-8 -*-
"""Parse Chinese reminder requests: relative, weekday and clock times."""
from __future__ import annotations

import datetime
import re
import time

NUMBERS = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5,
           "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "十一": 11, "十二": 12}

REMIND = re.compile(r"(?:请|小满)?(?:提醒我|提醒|叫我|记得提醒我|别忘了提醒我)\s*(.*)$")
RELATIVE = re.compile(r"(\d+|[一二两三四五六七八九十]+)\s*(秒|分钟|小时|天)后")
DAY_WORD = re.compile(r"(今天|明天|后天|大后天|今晚|明晚|明早|今早)")
WEEKDAY = re.compile(r"(?:下)?(?:周|星期|礼拜)([一二三四五六日天])")
MONTH_DAY = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]")
CLOCK = re.compile(r"(上午|下午|晚上|早上|中午)?\s*(\d{1,2}|[一二两三四五六七八九十]{1,2})\s*[点时](?:(\d{1,2})\s*分?|半)?")
COLON = re.compile(r"\b(\d{1,2}):(\d{2})\b")
WEEKDAY_INDEX = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}


def _number(value):
    if value is None:
        return None
    if value.isdigit():
        return int(value)
    return NUMBERS.get(value)


def parse(text, now=None):
    """Return (due_epoch, content) for a reminder sentence, else None."""
    if not isinstance(text, str):
        return None
    match = REMIND.search(text.strip())
    if not match:
        return None
    content = match.group(1).strip()
    base = datetime.datetime.fromtimestamp(now if now is not None else time.time())
    target = None
    used = []

    relative = RELATIVE.search(text)
    if relative:
        amount = _number(relative.group(1)) or 0
        unit = {"秒": 1, "分钟": 60, "小时": 3600, "天": 86400}[relative.group(2)]
        target = base + datetime.timedelta(seconds=amount * unit)
        used.append(relative)

    if target is None:
        hour = minute = None
        clock = CLOCK.search(text)
        colon = COLON.search(text)
        if colon:
            hour, minute = int(colon.group(1)), int(colon.group(2))
            used.append(colon)
        elif clock:
            hour = _number(clock.group(2))
            minute = 30 if clock.group(3) == "半" else int(clock.group(3) or 0)
            period = clock.group(1)
            if hour is not None and period in ("下午", "晚上") and hour < 12:
                hour += 12
            used.append(clock)
        day = DAY_WORD.search(text)
        month_day = MONTH_DAY.search(text)
        weekday = WEEKDAY.search(text)
        if hour is not None:
            date = base
            if month_day:
                date = base.replace(month=int(month_day.group(1)), day=int(month_day.group(2)))
                used.append(month_day)
            elif weekday:
                index = WEEKDAY_INDEX[weekday.group(1)]
                delta = (index - base.weekday()) % 7
                date = base + datetime.timedelta(days=delta)
                used.append(weekday)
            elif day:
                offsets = {"今天": 0, "今晚": 0, "今早": 0, "明天": 1, "明早": 1, "明晚": 1,
                           "后天": 2, "大后天": 3}
                date = base + datetime.timedelta(days=offsets[day.group(1)])
                used.append(day)
            target = date.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if target <= base and not (day or month_day or weekday):
                target += datetime.timedelta(days=1)

    if target is None:
        return None
    for item in used:
        content = content.replace(item.group(0), "")
    content = re.sub(r"^[，,、\s的]+|[，,、\s的]+$", "", content)
    content = content.strip("。！!？? ")
    if not content:
        return None
    return target.timestamp(), content


def describe(due, now=None):
    """Short human label for a due timestamp."""
    local = datetime.datetime.fromtimestamp(due)
    today = datetime.datetime.fromtimestamp(now if now is not None else time.time()).date()
    days = (local.date() - today).days
    week = "一二三四五六日"[local.weekday()]
    if days == 0:
        return f"今天 {local:%H:%M}"
    if days == 1:
        return f"明天 {local:%H:%M}"
    if days == 2:
        return f"后天 {local:%H:%M}"
    return f"{local.month}月{local.day}日 星期{week} {local:%H:%M}"

REPEAT = re.compile(r"每个?工作日|每周末|每周([一二三四五六日天])|每天|每日|每晚|每早")


def parse_repeat(text):
    """Return a repeat rule: daily, weekdays, weekend or weekly:N."""
    match = REPEAT.search(text or "")
    if not match:
        return ""
    word = match.group(0)
    if "工作日" in word:
        return "weekdays"
    if "周末" in word:
        return "weekend"
    if match.group(1):
        return f"weekly:{WEEKDAY_INDEX[match.group(1)]}"
    return "daily"


def next_occurrence(due, rule):
    """Next due timestamp after `due` for a repeat rule, or None."""
    local = datetime.datetime.fromtimestamp(due)
    if rule == "daily":
        nxt = local + datetime.timedelta(days=1)
    elif rule.startswith("weekly:"):
        nxt = local + datetime.timedelta(days=7)
    elif rule == "weekdays":
        nxt = local + datetime.timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += datetime.timedelta(days=1)
    elif rule == "weekend":
        nxt = local + datetime.timedelta(days=1)
        while nxt.weekday() < 5:
            nxt += datetime.timedelta(days=1)
    else:
        return None
    return nxt.timestamp()
