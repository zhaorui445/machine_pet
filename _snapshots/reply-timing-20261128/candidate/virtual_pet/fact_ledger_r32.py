"""R32 development-only natural wording normalization for lists and servings."""
import re

try:
    from .fact_ledger_r31 import resolve as _resolve_r31
    from .fact_ledger_r25 import active_turns
except ImportError:
    from fact_ledger_r31 import resolve as _resolve_r31
    from fact_ledger_r25 import active_turns


_NATURAL_LIST = re.compile(r"((?:需要|要|得|得先)\s*(?:带|准备|携带)|准备带)\s*(.+)$")
_LIST_ASK = re.compile(r"(?:只列|列出|告诉我).{0,20}(?:自己|我).{0,12}(?:拿|带|负责|准备)")
_SIZED_SERVING = re.compile(
    r"(?:(?:改(?:做|成|泡|为)|只做|只泡)\s*|"
    r"(?:这次|这回|本次|今天|今晚|这顿|本餐)\s*(?:(?:按|按照)\s*)?(?:做|准备|泡)?\s*)"
    r"((?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百]+))\s*(?:人\s*)?(?:份|壶|杯|瓶|盘)"
)
_COUNTED_ONLY = re.compile(
    r"([\u4e00-\u9fffA-Za-z]{1,14}\s*(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百]+))\s*只"
)


def resolve(history, user):
    changed_source = {}

    def normalize(text):
        normalized = text
        if _LIST_ASK.search(user):
            match = _NATURAL_LIST.search(text)
            if match:
                raw_items = re.split(r"[。！？]", match[2], maxsplit=1)[0].strip()
                if len(re.split(r"[、，,]", raw_items)) >= 2:
                    normalized = text[:match.start()] + "清单：" + raw_items
                    changed_source[normalized] = text
        serving = _SIZED_SERVING.search(text)
        if serving:
            # Canonical form is consumed by the R31 portion parser; restore provenance below.
            canonical = f"这次做{serving[1]}份"
            normalized = canonical if normalized == text else normalized + "；" + canonical
            changed_source[normalized] = text
        if _COUNTED_ONLY.search(normalized):
            counted = _COUNTED_ONLY.sub(r"\1枚", normalized)
            changed_source[counted] = text
            normalized = counted
        return normalized

    normalized_history = [(normalize(old_user), answer) for old_user, answer in history]
    normalized_user = normalize(user)
    result = _resolve_r31(normalized_history, normalized_user)
    if changed_source:
        for fact in result.facts:
            if fact.user_text in changed_source:
                fact.user_text = changed_source[fact.user_text]
        for entry in result.audit:
            if entry.get("user_text") in changed_source:
                entry["user_text"] = changed_source[entry["user_text"]]
    if result.reply is not None and any("只" in original for original in changed_source.values()):
        result.reply = result.reply.replace("枚", "只")
        for fact in result.facts:
            if fact.unit == "枚":
                fact.unit = "只"
        for entry in result.audit:
            if entry.get("unit") == "枚":
                entry["unit"] = "只"
    return result
