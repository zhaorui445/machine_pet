# -*- coding: utf-8 -*-
"""Deterministic child-mode reply cleanup: no emoji, no parentheticals, short."""
import re

EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\U00002190-\U000021FF\U00002B00-\U00002BFF\U0000FE0F\U0000200D]+")
PAREN = re.compile(r"[（(][^（()）]{0,80}[)）]")
SENTENCE = re.compile(r"[^。！？!?]+[。！？!?]?")


def finalize(reply, limit=2):
    """Strip emoji and asides, keep at most `limit` sentences."""
    if not isinstance(reply, str):
        return reply
    text = EMOJI.sub("", reply)
    text = PAREN.sub("", text)
    text = re.sub(r"[ \t]+", " ", text).strip()
    sentences = [part.strip() for part in SENTENCE.findall(text) if part.strip()]
    if sentences:
        text = "".join(sentences[:limit]).strip()
    if not text:
        return "嗯，我在听。"
    return text
