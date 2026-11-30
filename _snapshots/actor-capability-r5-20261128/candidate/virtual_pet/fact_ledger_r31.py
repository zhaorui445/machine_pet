"""R31 development-only extensions for cross-turn serving counts."""
import re

try:
    from .fact_ledger_r27 import *
    from .fact_ledger_r27 import _ratio as _ratio_r27, active_turns, resolve as _resolve_r27
    from .fact_ledger_r26 import R26LedgerResult
    from .fact_ledger_r25 import Fact, display, number
except ImportError:
    from fact_ledger_r27 import *
    from fact_ledger_r27 import _ratio as _ratio_r27, active_turns, resolve as _resolve_r27
    from fact_ledger_r26 import R26LedgerResult
    from fact_ledger_r25 import Fact, display, number


_NUM_R31 = r"(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百]+)"
_SERVING_R31 = r"(?:人\s*)?(?:份|壶|杯|瓶|盘)"
_CHANGE_R31 = re.compile(
    r"(?:(?:改(?:做|成|泡|為|为)|只做|只泡)\s*|(?:这次|這次|这回|這回|本次|今天只泡)\s*(?:做|准备|準備|泡)?\s*)"
    r"(" + _NUM_R31 + r")\s*(" + _SERVING_R31 + r")"
)


def _ratio(turns, user):
    if not re.search(r"用量|多少|换算|比例|配方", user):
        return None
    source = None
    source_pattern = re.compile(
        r"(" + _NUM_R31 + r")\s*(" + _SERVING_R31 + r").{0,60}?"
        r"(?:要用|需要|用|配方为|配)\s*(.+)"
    )
    for index, text in turns:
        match = source_pattern.search(text)
        if not match:
            continue
        quantities = QUANTITY.findall(match[3])
        if quantities:
            source = (index, text, match[1], match[2], quantities)
            break
    if source is None:
        return _ratio_r27(turns, user)

    index, original, source_amount, source_unit, quantities = source
    source_count = number(source_amount)
    target_count = source_count
    result = R26LedgerResult(route="ratio")
    for turn, text in turns:
        if turn <= index:
            continue
        for match in _CHANGE_R31.finditer(text):
            target_unit = re.sub(r"\s+", "", match[2])
            normalized_source = re.sub(r"\s+", "", source_unit)
            compatible_servings = {target_unit, normalized_source} <= {"份", "人份"}
            if target_unit != normalized_source and not compatible_servings:
                return result.unknown("与原配方相同单位的新份数")
            previous = target_count
            target_count = number(match[1])
            result.record(Fact("份数", display(previous), display(target_count), unit=target_unit,
                               user_text=text, turn=turn), "replace")
    if source_count <= 0 or target_count <= 0:
        return result.unknown("大于零的份数")
    answers = []
    for name, amount, unit in quantities:
        value = number(amount) * target_count / source_count
        shown = display(value)
        result.record(Fact(name, amount, shown, unit=unit, user_text=original, turn=index), "scale")
        answers.append(f"{name}{shown}{unit}")
    result.reply = "、".join(answers) + "。"
    return result


def resolve(history, user):
    turns = active_turns(history, user)
    if result := _ratio(turns, user):
        return result
    return _resolve_r27(history, user)
