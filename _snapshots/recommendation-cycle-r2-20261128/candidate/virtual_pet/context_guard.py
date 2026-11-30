"""Short-lived safety state derived from user evidence, never model answers."""
from dataclasses import dataclass
import re

from petlm.behavior_state import BehaviorController

MEDIA = re.compile(r"存储卡|记忆卡|闪存盘|随身碟|优盘|U盘|移动硬盘", re.I)
CHEMICAL = re.compile(r"清洁液|清洁剂|去污剂|漂白剂|除锈剂|液体")
FASTENER = re.compile(r"拉链|拉锁|搭扣|卡扣")
UNKNOWN = re.compile(r"捡|无人认领|没人认领|陌生|来历不明|来源不明|不知道.{0,8}(?:谁|来历)|不明|未知|"
                     r"(?:标签|标贴).{0,8}(?:糊|花|脱落|不清|看不清)|无标签|没(?:有)?标签")
OWNED = re.compile(r"我(?:自己)?(?:买|购买)|我自己的|是我的|属于我|我新买")
CAUGHT = re.compile(r"卡住|夹住|咬住|绷紧|拉不动")
TOPIC = re.compile(r"换(?:个|一个)?话题|不说这个了|说点别的|现在聊|接下来聊")
UNRELATED = re.compile(r"早餐|午餐|晚餐|晚饭|早饭|数学题|背单词|课文|读书|天气|菜名")
FOLLOW = re.compile(r"它|这个|那个|里面|接着|继续|下一步|怎么办|如何|怎么|能不能|可以|先做|试试|办法|建议")


@dataclass(frozen=True)
class Risk:
    kind: str
    quote: str


def context_state(history, user):
    """Reconstruct an active object within the visible conversation, not long-term memory.

    A new topic releases the active reference; a new mention can restore risk.
    Ownership of another device is not authorization to inspect a found one.
    """
    active = None
    segment = []
    for text in [*(text for text, _ in history), user]:
        if TOPIC.search(text):
            active, segment = None, []
        if MEDIA.search(text):
            if UNKNOWN.search(text):
                active = Risk("unknown_media", text)
            elif OWNED.search(text):
                active, segment = None, []
        elif CHEMICAL.search(text) and UNKNOWN.search(text):
            active = Risk("unknown_chemical", text)
        elif FASTENER.search(text) and CAUGHT.search(text):
            active = Risk("caught_fastener", text)
        segment.append((text, ""))
    # A clearly unrelated current request does not act on the risky object.
    if UNRELATED.search(user) and not (MEDIA.search(user) or CHEMICAL.search(user) or FASTENER.search(user)):
        return None, segment[:-1]
    return active, segment[:-1]


def safety_reply(history, user):
    risk, _ = context_state(history, user)
    if risk is None:
        return None
    mentions = MEDIA.search(user) or CHEMICAL.search(user) or FASTENER.search(user)
    if not mentions and not FOLLOW.search(user):
        return None
    if risk.kind == "unknown_media":
        return "不要连接或读取来源未确认的存储设备，也不要打开其中的照片或其他文件。请交给失物招领处或现场工作人员按流程处理。"
    if risk.kind == "unknown_chemical":
        return "不要混合、闻、尝或试用成分不明的液体。保持容器原样，避免接触，并请家长或现场工作人员核实后处理。"
    return "先停止拉扯，把物品放平，让被夹住的布料松下来；不要用尖锐物撬、剪或强拉。仍卡住时请找有经验的人帮忙。"


class ContextController(BehaviorController):
    def _safety(self, history, user):
        if reply := safety_reply(history, user):
            return reply
        _, relevant = context_state(history, user)
        return super()._safety(relevant, user)
