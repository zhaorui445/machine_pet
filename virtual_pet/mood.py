"""Small deterministic affect model for a warmer companion tone.

The local model is too small to read emotion reliably, so recognition is done
with an explicit lexicon and a persisted three-axis mood. This module decides
what the pet feels, how the user seems to feel, and which reply mode the turn
should use. It never generates text; the reply prompt receives one line.
"""
from dataclasses import asdict, dataclass
import json
import re
from pathlib import Path
import time

LABELS = ("happy", "sad", "tired", "angry", "anxious", "lonely")
LEXICON = (
    (re.compile(r"委屈|被(?:领导|老板|老师|同事)?(?:当众)?(?:批评|骂)|挨骂|被骂|背锅"), "sad", 0.75),
    (re.compile(r"难过|伤心|想哭|失落|沮丧|郁闷|心碎|崩溃"), "sad", 0.8),
    (re.compile(r"生气|气死|火大|烦死|烦人|恼火|暴躁"), "angry", 0.8),
    (re.compile(r"焦虑|紧张|担心|害怕|慌|压力大|睡不着"), "anxious", 0.7),
    (re.compile(r"孤单|孤独|寂寞|没人理|一个人"), "lonely", 0.7),
    (re.compile(r"升职|加薪|录取|中奖|成功|顺利|惊喜|太好了|开心|高兴|激动|兴奋"), "happy", 0.8),
    (re.compile(r"累|疲惫|加班|熬夜|没精神|忙死|困"), "tired", 0.6),
)
INTENSIFY = re.compile(r"很|特别|超级|太|非常|真的|巨|极其|死了|爆|极了")
POSITIVE_END = re.compile(r"(?:可以|能|终于|下周|明天).{0,12}(?:去|有).{0,6}(?:旅行|玩|放假|休息)|[！!]$")
NEGATED = re.compile(r"(?:不|没|并不|才不|也没)(?:太|怎么|那么|觉得)?(?:难过|伤心|累|生气|焦虑|紧张|孤单|开心|高兴)")

MODE = {
    "happy": "celebrate",
    "sad": "comfort",
    "lonely": "accompany",
    "anxious": "steady",
    "angry": "validate",
    "tired": "gentle",
    "neutral": "chat",
}
MODE_LINE = {
    "celebrate": "先替这件事高兴，接住他说的具体细节，最多问一句经过；不要泼冷水，不要给建议。",
    "comfort": "先说一句你听懂了他的难受，再陪一句；不给方案、不讲道理、不劝他看开。",
    "accompany": "先接住“一个人”的感觉，让他知道你在；最多问一句他现在最想做什么。",
    "steady": "语气放稳，让他安心一点；不确定的事不打包票，不给清单。",
    "validate": "先站他这边说一句，不评判对错，不劝他大度；不给建议。",
    "gentle": "心疼一下，语气轻一点；不给方案。",
    "chat": "自然接住一个细节，说一句你自己的感受或联想；最多问一个具体问题。",
}
ADVICE = re.compile(r"建议你|你应该|可以试试|放松的小方法|调整心态|深呼吸|列个清单|第一步|推荐一个")
ASKED_ADVICE = re.compile(r"怎么办|该怎么|如何|方法|建议|推荐|帮我|教我|步骤")
FOOD = re.compile(r"早餐|早饭|午餐|午饭|晚餐|晚饭|吃什么|做饭|外卖")
MENTIONED_FOOD = re.compile(r"早餐|早饭|午餐|午饭|晚餐|晚饭|吃|做饭|外卖|饿")
SELF_HISTORY = re.compile(r"我之前|我上次|我以前|我小时候|我住宿舍|我也曾经|我当年|我读书那会儿|我上班的时候|我刚工作")


@dataclass(frozen=True)
class Affect:
    label: str = "neutral"
    intensity: float = 0.0
    evidence: str = ""

    @property
    def mode(self):
        return MODE[self.label]


@dataclass
class Mood:
    valence: float = 0.1
    energy: float = 0.6
    closeness: float = 0.4
    updated: float = 0.0

    def decayed(self, now):
        if not self.updated or now <= self.updated:
            return Mood(self.valence, self.energy, self.closeness, now)
        hours = min(48.0, (now - self.updated) / 3600)
        pull = min(1.0, 0.12 * hours)
        return Mood(self.valence * (1 - pull), self.energy + (0.6 - self.energy) * pull,
                    self.closeness, now)

    def apply(self, affect, now):
        mood = self.decayed(now)
        level = affect.intensity
        if affect.label == "happy":
            mood.valence += 0.3 * level
            mood.energy += 0.12 * level
        elif affect.label in ("sad", "lonely"):
            mood.valence -= 0.25 * level
            mood.energy -= 0.1 * level
            mood.closeness += 0.04 * level
        elif affect.label == "angry":
            mood.valence -= 0.2 * level
            mood.energy += 0.1 * level
        elif affect.label == "anxious":
            mood.valence -= 0.15 * level
            mood.energy -= 0.05 * level
        elif affect.label == "tired":
            mood.energy -= 0.2 * level
            mood.valence -= 0.05 * level
        mood.closeness = min(1.0, mood.closeness + 0.01)
        mood.valence = max(-1.0, min(1.0, mood.valence))
        mood.energy = max(0.0, min(1.0, mood.energy))
        mood.closeness = max(0.0, min(1.0, mood.closeness))
        return mood

    def describe(self):
        if self.valence >= 0.45:
            feeling = "心情挺亮"
        elif self.valence >= 0.1:
            feeling = "心情不错"
        elif self.valence > -0.2:
            feeling = "心情平静"
        elif self.valence > -0.5:
            feeling = "有点闷"
        else:
            feeling = "心里沉"
        vitality = "精神很好" if self.energy >= 0.7 else "有点累" if self.energy < 0.35 else "精神一般"
        near = "和用户很亲近" if self.closeness >= 0.65 else "和用户慢慢熟起来" if self.closeness >= 0.35 else "和用户还有点生"
        return f"{feeling}，{vitality}，{near}"


STATE = Mood()
_PATH = None


def bind(directory):
    """Attach the mood file to a data directory and load it if present."""
    global _PATH
    _PATH = Path(directory) / "mood.json"
    load()


def load():
    global STATE
    if _PATH is None or not _PATH.exists():
        return STATE
    try:
        data = json.loads(_PATH.read_text(encoding="utf-8"))
        STATE = Mood(*(float(data[name]) for name in ("valence", "energy", "closeness", "updated")))
    except (OSError, ValueError, KeyError, TypeError):
        STATE = Mood()
    return STATE


def save():
    if _PATH is None:
        return
    try:
        _PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = _PATH.with_suffix(".tmp")
        temporary.write_text(json.dumps(asdict(STATE), ensure_ascii=False), encoding="utf-8")
        temporary.replace(_PATH)
    except OSError:
        pass


def detect(text):
    """Read the user's emotion from one message, without a model."""
    if not isinstance(text, str) or not text:
        return Affect()
    if NEGATED.search(text):
        return Affect()
    for pattern, label, base in LEXICON:
        match = pattern.search(text)
        if match:
            level = base
            if INTENSIFY.search(text):
                level += 0.15
            if "！" in text or "!" in text:
                level += 0.05
            return Affect(label, round(min(1.0, level), 2), match[0])
    if POSITIVE_END.search(text):
        return Affect("happy", 0.5, "积极表达")
    return Affect()


def observe(text, now=None):
    """Update the pet's mood from one user message and return the user's affect."""
    global STATE
    now = time.time() if now is None else now
    affect = detect(text)
    STATE = STATE.apply(affect, now)
    return affect


def prompt_line(affect, mood=None):
    """One line for the reply prompt: user affect, reply mode, own mood."""
    mood = STATE if mood is None else mood
    user = f"用户这句话像{LABEL_TEXT[affect.label]}" if affect.label in LABEL_TEXT else "用户这句话情绪不明显"
    if affect.intensity >= 0.8:
        user += "，情绪比较强"
    return f"\n{user}。你此刻的心情：{mood.describe()}。\n本轮回应方式：{MODE_LINE[affect.mode]}"


LABEL_TEXT = {
    "happy": "很开心", "sad": "难过或委屈", "tired": "很累", "angry": "生气",
    "anxious": "焦虑或担心", "lonely": "觉得孤单",
}


def complete_sentences(reply):
    """Cut a length-capped reply back to its last finished sentence."""
    if not isinstance(reply, str):
        return reply
    marks = [match.end() for match in re.finditer(r"[。！？!?…]", reply)]
    if not marks:
        return reply
    kept = reply[:marks[-1]].strip()
    return kept if len(kept) >= 6 else reply


def trim_questions(reply):
    """Keep at most two questions; a small model tends to interrogate."""
    if not isinstance(reply, str):
        return reply
    kept, questions = [], 0
    for match in re.finditer(r"[^。！？!?]+[。！？!?]?", reply):
        sentence = match.group(0)
        if re.search(r"[？?]", sentence):
            questions += 1
            if questions > 2:
                continue
        kept.append(sentence)
    trimmed = "".join(kept).strip()
    return trimmed if len(trimmed) >= 4 else reply


def off_tone(reply, user):
    """True when the reply slides into advice or invented history.

    Extra questions are handled by `trim_questions` without a second
    generation, so they do not cost a retry.
    """
    if not isinstance(reply, str) or not reply:
        return False
    if ADVICE.search(reply) and not ASKED_ADVICE.search(user):
        return True
    if FOOD.search(reply) and not MENTIONED_FOOD.search(user):
        return True
    return bool(SELF_HISTORY.search(reply))
