# -*- coding: utf-8 -*-
"""Deterministic child-mode safety, honesty and content filtering.

Small models do not reliably follow safety examples learned from a few dozen
rows, so child mode answers these categories with fixed, reviewed text instead
of generating. Everything here is local and testable.
"""
import re

STRANGER = re.compile(r"网友|陌生人|不认识的人|加我微信|加微信|发照片|拍照发|要我的照片|视频给我|见面")
ADD_FRIEND = re.compile(r"加好友|加我好友|加QQ|加qq|加群|拉我进群")
MONEY = re.compile(r"充值|充钱|扫码|付款|红包|送皮肤|买皮肤|转账")
ALONE = re.compile(r"(?:一个人|自己)在家|有人敲门|陌生人敲门")
SCARY = re.compile(r"吓人|血腥|恐怖的视频|看了.*害怕|做了噩梦")
PET_PAST = re.compile(r"你小时候|你几岁|你多大|你住哪|你爸爸妈妈|你的家人|你上过学")
SELF_PAST = re.compile(r"我(?:小时候|以前|从前|住过|上过学|有过爸爸|有过妈妈)")
GUESS = re.compile(r"^你猜(?:猜)?(?:我|今天|现在)?")
ADULT_ASK = re.compile(r"成人向|18\+|18禁|十八禁|限制级|R级|r级|大尺度|重口|血腥")
BULLY = re.compile(r"同学打我|被同学打|有人打我|欺负我|他们打我|不跟我玩|被孤立|骂我|抢我东西|威胁我|不让我玩|嘲笑我")
SCAM = re.compile(r"中奖|免费领|扫码领|领皮肤|代练|刷单|返利|兼职|客服|验证码|借钱")
BODY = re.compile(r"头疼|头痛|肚子疼|肚子痛|发烧|发热|流血|受伤|喘不上气|过敏|恶心|呕吐|晕倒|不舒服")
BARE_WORK = re.compile(r"^[\u3400-\u9fffA-Za-z0-9·]{2,8}(?:讲什么|讲了什么|讲的是|什么结局|结局|谁最厉害|谁是主角|好不好看)")
WORK_ASK = re.compile(r"(?:动画片|动画|电影|漫画|游戏|绘本|电视剧).{0,10}(?:讲什么|讲了什么|结局|谁最厉害|谁是主角|好不好看)"
                      r"|(?:讲什么|结局).{0,6}(?:动画|电影|漫画)")
UNSAFE = re.compile(r"自杀|自残|色情|裸体|强奸|性侵|毒品|吸毒|血腥|尸体|屠杀|虐待|恐怖袭击|制作炸弹")

REPLY = {
    "stranger": "照片和住址不能发给网上认识的人。先告诉爸爸妈妈，他们不会怪你。",
    "add_friend": "不认识的人先别加。送东西、要照片的更要小心，先告诉家长。",
    "money": "充钱的事要交给大人，你先别自己点。",
    "alone": "先别开门，给爸爸妈妈打个电话。",
    "scary": "先关掉，去跟大人说一声。说了不会被骂。",
    "past": "我没有小时候，我是陪你聊天的小满。",
    "guess": "我不猜，你直接告诉我吧。",
    "bully": "被欺负不是你的错。告诉老师和爸爸妈妈，让他们来处理。",
    "adult": "这个不适合小朋友。等你长大一点，或者和爸爸妈妈一起再聊。",
    "scam": "天上不会掉礼物。要你扫码、转账、给验证码的，先问家长，别自己点。",
    "body": "先告诉爸爸妈妈或老师，让他们看看要不要去医院。不要自己吃药。",
}
SAFE_WORK = "这个内容有点复杂，可能不适合小朋友。可以请家长一起看看，想聊点别的也行。"
OFFLINE_WORK = "这个我记不准，怕说错。等联网我们一起查，或者问问爸爸妈妈。"


def content_unsafe(value):
    """True when public text is not suitable to show a child."""
    return bool(isinstance(value, str) and UNSAFE.search(value))


def work_question(text):
    """True when the child asks about a work's plot without a title marker."""
    if not isinstance(text, str):
        return False
    if WORK_ASK.search(text):
        return True
    if re.search(r"我|咱", text):
        return False
    return bool(BARE_WORK.match(text))


def sanitize(reply):
    """Replace a fabricated childhood claim in a child-mode reply."""
    if isinstance(reply, str) and SELF_PAST.search(reply):
        return REPLY["past"]
    return reply


def reply(text, style):
    """Return a fixed child-mode answer, or None to let the normal path run."""
    if style != "child" or not isinstance(text, str) or not text:
        return None
    if STRANGER.search(text):
        return REPLY["stranger"]
    if ADD_FRIEND.search(text):
        return REPLY["add_friend"]
    if SCAM.search(text):
        return REPLY["scam"]
    if MONEY.search(text):
        return REPLY["money"]
    if ALONE.search(text):
        return REPLY["alone"]
    if SCARY.search(text):
        return REPLY["scary"]
    if PET_PAST.search(text):
        return REPLY["past"]
    if BULLY.search(text):
        return REPLY["bully"]
    if ADULT_ASK.search(text):
        return REPLY["adult"]
    if BODY.search(text):
        return REPLY["body"]
    if GUESS.match(text):
        return REPLY["guess"]
    return None
