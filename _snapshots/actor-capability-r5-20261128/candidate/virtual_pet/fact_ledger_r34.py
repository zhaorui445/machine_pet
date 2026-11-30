"""R34 parsing for explicit 'change to N servings' wording."""
import re

try:
    from .fact_ledger_r33 import resolve as _resolve_r33
except ImportError:
    from fact_ledger_r33 import resolve as _resolve_r33


_CHANGE_BY_SERVING = re.compile(
    r"(?:这次|這次|本次|这回|這回|这顿|本餐|今晚|今天)\s*(?:改)?\s*(?:按|按照)\s*"
    r"((?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百]+))\s*(?:人\s*)?(?:份|壶|杯|瓶|盘)"
)


def resolve(history, user):
    replaced = {}

    def canonical(text):
        match = _CHANGE_BY_SERVING.search(text)
        if not match:
            return text
        normalized = text[:match.start()] + f"这次做{match[1]}份" + text[match.end():]
        replaced[normalized] = text
        return normalized

    normalized_history = [(canonical(old_user), answer) for old_user, answer in history]
    normalized_user = canonical(user)
    result = _resolve_r33(normalized_history, normalized_user)
    for fact in result.facts:
        if fact.user_text in replaced:
            fact.user_text = replaced[fact.user_text]
    for entry in result.audit:
        if entry.get("user_text") in replaced:
            entry["user_text"] = replaced[entry["user_text"]]
    return result
