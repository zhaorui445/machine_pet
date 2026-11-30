"""Resolve short confirmations that answer a clear assistant offer."""
import re


AFFIRMATIVE = re.compile(
    r"^(?:嗯|嗯嗯|好|好的|好啊|可以|行|需要|要|想要|当然|对|是的|没问题)(?:呀|啊|哦|的)?[。！!]?$")
OFFER = re.compile(
    r"(?:需要|要不要|要我|想要|愿意|可以).{0,18}(?:吗|么|不)|"
    r"(?:要不要|需要我|要我|想让我).{0,18}(?:推荐|具体说|详细说|列出|整理|举例|展开|继续|帮你)"
)


def resolve_offer_confirmation(history, user):
    """Turn an unambiguous yes to the assistant's offer into an actionable request."""
    if not AFFIRMATIVE.fullmatch(user.strip()) or not history:
        return user
    previous_answer = history[-1][1].strip()
    if not OFFER.search(previous_answer):
        return user
    # Keep this as a request, not as evidence that any real-world operation happened.
    return (
        "用户正在接受你上一条提出的具体帮助。请结合他前面的问题，直接给出你所说的具体内容；"
        "不要要求用户重复问题或再次确认。"
    )
