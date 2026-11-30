# -*- coding: utf-8 -*-
"""Detect and extract things the user asks to remember long-term."""
import re

PATTERNS = (
    re.compile(r"^(?:请|小满)?[，,\s]*(?:帮我)?[，,\s]*(?:记住|记一下|记下来|别忘了)(?:一下)?[：:，,\s]*(.+)$", re.S),
    re.compile(r"^(.+?)[，,]\s*(?:帮我记住|记住|记一下|记下来)$", re.S),
    re.compile(r"^(.+?)\s*(?:帮我记住|记住|记一下|记下来)$", re.S),
)


def remember_text(message):
    """Return the text to store, or None."""
    if not isinstance(message, str):
        return None
    text = message.strip()
    for pattern in PATTERNS:
        match = pattern.match(text)
        if match:
            content = match.group(1).strip("。！!？? ")
            if content:
                return content
    return None
