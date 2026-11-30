"""R32 development-only single-action routing with negative-clause filtering."""
import re

try:
    from .single_action_r31 import single_action as _single_action_r31
except ImportError:
    from single_action_r31 import single_action as _single_action_r31


def single_action(user):
    clauses = [part.strip() for part in re.split(r"[，,；;。！？\n]", user) if part.strip()]
    positive = []
    for clause in clauses:
        if re.search(r"(?:不要|別|别|不需要|不做|避免|而不是).{0,10}(?:颈|脖子|肩)", clause):
            clause = re.sub(r"(?:不要|別|别|不需要|不做|避免|而不是).*$", "", clause).strip()
        if clause and re.search(r"(?:一个|只给(?:我)?|只要).{0,30}(?:动作|方法)", clause):
            positive.append(clause)
    scoped = "，".join(positive) if positive else user
    return _single_action_r31(scoped)
