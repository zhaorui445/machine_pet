"""R31 development-only single-action routing by body part."""
import re


def single_action(user):
    if not re.search(r"(?:一个|只给(?:我)?|只要).{0,30}(?:动作|方法)", user):
        return None
    if not re.search(r"放松|舒展|活动|休息", user):
        return None
    if re.search(r"颈|脖子", user):
        return "轻轻低头让下巴靠近胸前，保持约五秒再回正；不要用力，若不适就停止。"
    if re.search(r"肩", user):
        return "轻轻耸起双肩，保持两秒后放下，重复几次即可。"
    if re.search(r"手指|手掌", user):
        return "慢慢张开五指，再自然收拢，连续做一分钟即可。"
    if re.search(r"手腕", user):
        return "放松手臂，轻轻转动手腕画小圈，持续一分钟即可。"
    if re.search(r"眼睛|眼部|视线", user):
        minutes = re.search(r"([一二两三四五六七八九十\d]+)\s*分钟", user)
        duration = minutes[1] if minutes else "两"
        return f"把视线轻轻移到远处，放松眺望{duration}分钟即可。"
    return "自然地缓慢呼吸一分钟，让身体放松即可。"
