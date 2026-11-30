"""R35 natural-language normalization for recipe sources and list providers."""
import re

try:
    from .fact_ledger_r34 import resolve as _resolve_r34
except ImportError:
    from fact_ledger_r34 import resolve as _resolve_r34


_NUMBER = r"(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百]+)"
_MEASURE = r"(?:千克|公斤|毫升|升|克|毫克|kg|g|mL|ml|L|个|枚|片|根|颗|粒|包|杯|份|只)"
_RECIPE_NEED = re.compile(
    r"((?:" + _NUMBER + r")(?:人\s*)?份[^，,。；;]{0,40}?)要(?=(?:[\u4e00-\u9fffA-Za-z]{1,14})\s*"
    + _NUMBER + r"\s*" + _MEASURE + r")"
)


def resolve(history, user):
    originals = {}

    def normalize(text):
        normalized = _RECIPE_NEED.sub(r"\1要用", text)
        normalized = normalized.replace("组织者", "主办方").replace("组织方", "主办方")
        if normalized != text:
            originals[normalized] = text
        return normalized

    normalized_history = [(normalize(old_user), answer) for old_user, answer in history]
    normalized_user = normalize(user)
    result = _resolve_r34(normalized_history, normalized_user)
    for fact in result.facts:
        if fact.user_text in originals:
            fact.user_text = originals[fact.user_text]
    for entry in result.audit:
        if entry.get("user_text") in originals:
            entry["user_text"] = originals[entry["user_text"]]
    if result.route == "reported_status" and any(
            re.search(r"(?:没有|尚未|未|没再).{0,10}扫描", old_user)
            for old_user, _answer in history):
        result.reply += "之后没有新的扫描，当前到站状态无法确认。"
        result.missing.append("之后的到站扫描")
    return result
