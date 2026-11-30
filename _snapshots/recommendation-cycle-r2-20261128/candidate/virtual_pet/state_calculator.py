"""Conservative deterministic dialogue facts for numeric, time, and status tasks.

Only user-authored turns are parsed. Unsupported or ambiguous structures are
left to the language model instead of being guessed here.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import re


@dataclass(frozen=True)
class UserFact:
    turn: int
    text: str


def user_facts(history, current):
    facts = [UserFact(i, user) for i, (user, _assistant) in enumerate(history)]
    facts.append(UserFact(len(facts), current))
    return facts


def _int(value):
    digits = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    if value.isdigit():
        return int(value)
    if value == "十":
        return 10
    if "十" in value:
        left, _, right = value.partition("十")
        return (digits.get(left, 1) * 10) + digits.get(right, 0)
    return digits.get(value)


def _clock(value):
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", value)
    if not match:
        return None
    hour, minute = map(int, match.groups())
    if hour > 23 or minute > 59:
        return None
    return hour * 60 + minute


def _format_clock(minutes):
    minutes %= 24 * 60
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _stock_answer(texts):
    joined = "\n".join(texts)
    if not re.search(r"还剩|剩下|有多少|多少", texts[-1]):
        return None
    package = r"(盘|箱|盒|包)"
    item_unit = r"(株|个|支|张|块)"
    initial = re.search(r"(?:原有|收到|买了|共|有)?\s*(\d+)\s*" + package
                        + r".{0,12}?每(?:盘|箱|盒|包)(?:有)?\s*(\d+)\s*" + item_unit, joined)
    if not initial:
        initial = re.search(r"每(?:盘|箱|盒|包)(?:有)?\s*(\d+)\s*" + item_unit
                            + r".{0,16}?(?:原有|收到|买了|有)\s*(\d+)\s*" + package, joined)
        if initial:
            per_pack, unit, pack_count, _package = initial.groups()
        else:
            return None
    else:
        pack_count, _package, per_pack, unit = initial.groups()
    pack_count, per_pack = int(pack_count), int(per_pack)

    invalid = re.findall(r"(?:有|发现|发现了|检查发现)?\s*(\d+)\s*(?:箱|盒|包).{0,8}(?:空|破损|坏了)", joined)
    replenished = re.findall(r"(?:补到|补了|又收到|又买了)\s*(\d+)\s*(?:箱|盒|包)(?:完整|完好|可用)?", joined)
    if invalid or replenished:
        bad = sum(map(int, invalid))
        added = sum(map(int, replenished))
        remaining = pack_count - bad + added
        if 0 <= remaining:
            return f"现在有{remaining * per_pack}{unit}可用。"

    moved = re.findall(r"(?:移栽|拿走|取走|用掉|发出)(?:了)?\s*(\d+)\s*(株|个|支|张|块)", joined)
    returned = re.findall(r"(?:送回|放回|退回)(?:温室|去)?\s*(\d+)\s*(株|个|支|张|块)|"
                          r"(?:有)?\s*(\d+)\s*(株|个|支|张|块).{0,10}(?:送回|放回|退回)", joined)
    if moved and all(item == unit for _amount, item in moved):
        removed = sum(int(amount) for amount, _item in moved)
        restored = sum(int(a or c) for a, _b, c, _d in returned)
        total = pack_count * per_pack - removed + restored
        if total >= 0:
            return f"现在还剩{total}{unit}。"
    return None


def _page_answer(texts):
    joined = "\n".join(texts)
    total = re.search(r"(?:共|一共|总共)\s*(\d+)\s*页", joined)
    initial = re.search(r"读到第\s*(\d+)\s*页", texts[0]) if texts else None
    corrections = re.findall(r"(?:实际(?:只)?读到第|更正为|改为|读到的是第)\s*(\d+)\s*页", joined)
    advances = re.findall(r"(?:又看了|又读了|随后看了|随后又看了|随后又读了)\s*(\d+)\s*页", joined)
    asks = re.search(r"还剩多少页|剩下多少页", texts[-1]) if texts else None
    if total and initial and corrections and advances and asks:
        total_pages = int(total[1])
        current_page = int(corrections[-1])
        later_pages = int(advances[-1])
        remaining = total_pages - current_page - later_pages
        if 0 <= current_page <= total_pages and 0 <= remaining <= total_pages:
            return f"还剩{remaining}页。"
    return None


def _duration_answer(texts):
    joined = "\n".join(texts)
    start_match = re.search(r"(?:从|于)\s*(\d{1,2}:\d{2})\s*开始", texts[0]) if texts else None
    blocks = re.search(r"(三|3)段.{0,12}各\s*(\d+)\s*分钟", joined)
    breaks = re.search(r"(?:中间)?两次休息各\s*(\d+)\s*分钟", joined)
    updated_breaks = re.findall(r"两次休息(?:都)?改成\s*(\d+)\s*分钟", joined)
    asks = re.search(r"结束时间|几点结束", texts[-1]) if texts else None
    if not (start_match and blocks and breaks and asks):
        return None
    start = _clock(start_match[1])
    if start is None:
        return None
    each_report = int(blocks[2])
    each_break = int(updated_breaks[-1]) if updated_breaks else int(breaks[1])
    end = start + 3 * each_report + 2 * each_break
    return f"结束时间是{_format_clock(end)}。"


def _date_delay_answer(texts):
    joined = "\n".join(texts)
    departure = re.search(r"(\d{1,2})月(\d{1,2})日\s*(\d{1,2}:\d{2})", texts[0]) if texts else None
    delay = re.search(r"(?:晚点|推迟)\s*(\d+)分钟", joined)
    duration = re.search(r"(?:路上|航程|车程).{0,3}?(?:约|大约)?\s*(\d+)分钟", joined)
    asks = re.search(r"离港|发车|出发|靠岸|到站", texts[-1]) if texts else None
    if not (departure and delay and duration and asks):
        return None
    month, day, clock = int(departure[1]), int(departure[2]), departure[3]
    start_clock = _clock(clock)
    if start_clock is None:
        return None
    try:
        start = datetime(2000, month, day) + timedelta(minutes=start_clock + int(delay[1]))
        arrival = start + timedelta(minutes=int(duration[1]))
    except ValueError:
        return None
    return (f"更新后预计{start.month}月{start.day}日{_format_clock(start.hour * 60 + start.minute)}出发，"
            f"约{arrival.month}月{arrival.day}日{_format_clock(arrival.hour * 60 + arrival.minute)}到达。")


def _ratio_answer(texts):
    joined = "\n".join(texts)
    people = re.search(r"([一二两三四五六七八九十\d]+)人份", texts[0]) if texts else None
    target = re.search(r"改(?:成|做)\s*([一二两三四五六七八九十\d]+)人份", joined)
    asks = re.search(r"只(?:告诉|报)(?:我)?两种.{0,4}用量|两种材料用量", texts[-1]) if texts else None
    amounts = re.search(r"(?:要用|需要|用)\s*([一-鿿]{1,6})\s*(\d+)\s*克\s*[、，]\s*([一-鿿]{1,6})\s*(\d+)\s*克", texts[0]) if texts else None
    if not (people and target and asks and amounts):
        return None
    source_people, target_people = _int(people[1]), _int(target[1])
    if not source_people or not target_people:
        return None
    adjusted = []
    for name, amount in ((amounts[1], amounts[2]), (amounts[3], amounts[4])):
        numerator = int(amount) * target_people
        if numerator % source_people:
            return None
        adjusted.append(f"{name}{numerator // source_people}克")
    return "、".join(adjusted) + "。"


def _travel_answer(texts):
    joined = "\n".join(texts)
    start = re.search(r"(\d{1,2}:\d{2})出门.{0,16}(?:步行|走到|走路).{0,8}?(?:要|需要|需)?\s*(\d+)分钟", joined)
    extra = re.search(r"(?:排队|途中|中途|安检).{0,8}(?:又用(?:了)?|又|多花|花了)\s*(\d+)分钟", joined)
    appointment = re.search(r"(\d{1,2}:\d{2})的?(预约|面试|会议|检查|课程)", texts[-1]) if texts else None
    asks = re.search(r"能到吗|能赶上|按时到|余几分钟|剩几分钟", texts[-1]) if texts else None
    if not (start and extra and appointment and asks):
        return None
    departure, walk, wait = start[1], int(start[2]), int(extra[1])
    appointment_minute = _clock(appointment[1])
    if appointment_minute is None:
        return None
    destination = {"预约": "预约地点", "面试": "面试地点", "会议": "会议地点", "检查": "检查地点", "课程": "上课地点"}[appointment[2]]
    arrived = _clock(departure) + walk + wait
    gap = appointment_minute - arrived
    if gap < 0:
        return f"按已知时间，约{_format_clock(arrived)}到达车站，{appointment[1]}有{appointment[2]}。未提供车站到{destination}所需时间，无法判断能否按时到达。"
    return f"按已知时间，约{_format_clock(arrived)}到达车站，距离{appointment[1]}{appointment[2]}还有{gap}分钟；但未提供车站到{destination}所需时间，无法判断能否按时到达。"


def _fee_answer(texts):
    joined = "\n".join(texts)
    fee = re.search(r"(?:材料费|报名费|每人费用)每人\s*(\d+)\s*元|每人(?:材料费|报名费)\s*(\d+)\s*元", joined)
    attendance = re.search(r"实际(?:只有|共)?\s*(\d+)\s*人参加", joined)
    exempt = re.search(r"其中\s*(\d+)\s*人.{0,12}免(?:材料|报名)费", joined)
    extra = re.search(r"(?:另收|另加|另有)(?:教室|场地)费\s*(\d+)\s*元", joined)
    if not (fee and attendance and exempt and extra and re.search(r"一共|总共|总费用|多少元", texts[-1])):
        return None
    per_person = int(fee[1] or fee[2])
    paying = int(attendance[1]) - int(exempt[1])
    total = paying * per_person + int(extra[1])
    if paying < 0:
        return None
    return f"总费用是{total}元。"


def _status_answer(texts):
    current = texts[-1]
    if not re.search(r"状态|最后确认|目前掌握|现在能准确|到哪一步|目前能说", current):
        return None
    events = []
    patterns = (
        (r"(?:已修好|修理完成|检修完成).{0,12}(?:试运行正常|已试开|试开正常|试打正常)?", "设备维修已完成"),
        (r"(?:已补.{0,8}试(?:印|运行).{0,3}(?:成功|正常)|更换.{0,10}后.{0,6}(?:运行)?测试(?:通过|成功|正常))", "设备维修后的测试已报告通过"),
        (r"(?:故障|坏了|仍在检修)", "设备仍报告为故障或检修中"),
        (r"(?:已取走|已领取|拿走了)", "包裹已被取走"),
        (r"(?:等待自提|等待取件)", "包裹仍在等待自提"),
        (r"(?:阀门|水阀).{0,8}(?:已经|已)?关上|(?:阀门|水阀).{0,8}关闭", "水阀已关闭"),
        (r"(?:阀门|水阀).{0,8}(?:仍未|尚未|没有)关闭", "水阀仍未关闭"),
    )
    for index, text in enumerate(texts[:-1]):
        for pattern, label in patterns:
            match = re.search(pattern, text)
            if match:
                time_match = re.search(r"(\d{1,2}:\d{2}|(?:上午|下午|晚上)?\s*\d{1,2}点(?:\d{1,2}分)?)", text)
                stamp = time_match[1].strip() if time_match else "该条消息"
                events.append((index, stamp, label, text))
    if not events:
        return None
    _index, stamp, label, quote = events[-1]
    no_new = bool(re.search(r"没有(?:(?:新|新增)(?:的)?|任何)?(?:消息|记录|确认|更新)|无新(?:消息|记录|确认|更新)|尚无更新", current))
    freshness = "之后没有新的确认，无法据此确认现在的实时状态。" if no_new else "这是目前对话中最后一次明确报告；我无法独立核验实时状态。"
    return f"最后一次明确报告（{stamp}）是：{quote.rstrip('。！？')}。{freshness}"


def deterministic_reply(history, current):
    """Return a grounded answer for a fully recognized request, else None."""
    texts = [fact.text for fact in user_facts(history, current)]
    for resolver in (_stock_answer, _page_answer, _duration_answer, _date_delay_answer,
                     _ratio_answer, _travel_answer, _fee_answer, _status_answer):
        answer = resolver(texts)
        if answer:
            return answer
    return None
