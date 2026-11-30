# -*- coding: utf-8 -*-
"""Adult-mode reply cleanup: no emoji, no asides, at most three sentences."""
import re

import child_tone

SELF = re.compile(r"我(?:小时候|以前|从前|最近在看|最近在玩|住在|上过学)")


def finalize(reply, limit=3):
    """Strip emoji and parentheticals, drop invented self-history, cap length."""
    if not isinstance(reply, str):
        return reply
    text = child_tone.PAREN.sub("", child_tone.EMOJI.sub("", reply))
    text = text.replace("～", "。").replace("~", "。")
    text = re.sub(r"[ \t]+", " ", text).strip()
    kept = []
    for part in child_tone.SENTENCE.findall(text):
        part = part.strip()
        if not part or SELF.search(part):
            continue
        kept.append(part)
    result = "".join(kept[:limit]).strip()
    return result or "我在。"
