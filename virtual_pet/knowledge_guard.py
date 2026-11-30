"""Identify plot questions about existing works, so the desktop app can answer
them from public sources instead of letting the local model invent details.

The local model is small; for a named novel or series it will happily produce a
plausible-sounding plot that does not match the real work. Questions that carry
a work title in `《》` and ask about plot, characters, ending or authorship are
therefore:

* looked up in public sources first when the user is online (grounded answer
  with sources),
* summarized from memory when lookup is unavailable, plainly marked as such,
* and retracted with an offer to look the work up when the user challenges the
  summary ("你确定吗？").
"""
import re

TITLE = re.compile(r"《([^《》\n]{1,40})》")
BARE_TITLE = re.compile(
    r"^([\u3400-\u9fffA-Za-z0-9·]{2,10})(?=(?:这部|那部)?(?:小说|电影|电视剧|剧集|剧|书|作品)?"
    r"(?:讲|说了什么|剧情|情节|结局|结尾|内容|主要))")
STOP_TITLE = {"这个", "那个", "这部", "那部", "这本", "那本", "这段", "那段", "上面", "下面", "前面", "后面", "刚才", "我们", "你们"}

CONTENT = re.compile(
    r"讲(?:了|述|的)?(?:是)?(?:什么|啥|哪些|谁)|剧情|情节|故事|内容|梗概|简介|结局|结尾|开头|主线|"
    r"主角|主人公|人物|角色|作者|谁写|谁著|改编|上映|播出|主演|获奖|豆瓣|评分|介绍|设定|背景")
WRITING = re.compile(
    r"帮我写|替我写|给我写|帮我改|改写|续写|重写|润色|创作|写一(?:篇|段|个|章|首|句)|"
    r"大纲|拟|文案|作文|台词|对白|读后感|观后感|影评|书评|同人")
NO_SEARCH = re.compile(
    r"别(?:上网|联网|搜索)|不要(?:上网|联网|搜索)|不(?:用|允许)(?:上网|联网|搜索)|只用本地")
CHALLENGE = re.compile(
    r"^(?:你)?(?:确定吗|确定么|确定|真的吗|真的假的|是真的吗|是不是编的|是不是瞎编|编的吧|瞎编|胡说|"
    r"你记错|记错了吧|不对吧|不可能吧|骗我的吧|有依据吗|有出处吗|来源呢|出处呢)"
    r"[\s？?！!。.啊呀吧呢]*$")

# Shown after a memory-only summary so a wrong detail is not presented as fact.
CAVEAT = "（凭本地记忆概括，细节未必准确；联网后可以查公开资料核对。）"


def _bare(text):
    if re.search(r"我|咱|本人|自己|你", text):
        return None
    match = BARE_TITLE.match(text.strip())
    if not match:
        return None
    name = re.sub(r"(?:小说|电影|电视剧|剧集|剧|书|作品)$", "", match[1].strip("的之"))
    return name if name not in STOP_TITLE and len(name) >= 2 else None


def titles(text):
    """Return the work titles mentioned in `《》`, else a bare leading title."""
    found = [name.strip() for name in TITLE.findall(text) if name.strip()]
    if found:
        return found
    bare = _bare(text)
    return [bare] if bare else []


def asks_about_work(text):
    """True for questions about a named work's plot, people or authorship."""
    if not isinstance(text, str) or not text or len(text) > 200:
        return False
    if NO_SEARCH.search(text) or WRITING.search(text):
        return False
    if not titles(text):
        return False
    return bool(CONTENT.search(text))


def is_challenge(text):
    """True for a short message that doubts the previous answer."""
    if not isinstance(text, str):
        return False
    text = text.strip()
    return bool(text) and len(text) <= 20 and bool(CHALLENGE.match(text))


def with_caveat(reply):
    """Mark a memory-only plot summary as unverified."""
    if not reply or "没有生成可显示的回复" in reply or "暂时没有回复" in reply:
        return reply
    if CAVEAT in reply or "凭记忆" in reply:
        return reply
    return f"{reply.rstrip()}\n{CAVEAT}"


def challenge_reply(text, lookup_available=True):
    """Admit that the summary came from memory, and offer a grounded lookup."""
    found = TITLE.search(text)
    name = f"《{found[1].strip()}》" if found and found[1].strip() else "刚才那段"
    if lookup_available:
        return (f"我确认不了。{name}是我凭本地记忆概括的，没查资料，细节可能有出入。"
                "切到「联网」再问我一次，我去查公开资料核对，并给出来源。")
    return (f"我确认不了。{name}是我凭本地记忆概括的，没查资料，细节可能有出入。"
            "这个版本没有开启联网查询，能查资料时我再核对。")


def offline_reply(text):
    """Adult offline answer: say plainly that the plot is not remembered."""
    found = titles(text)
    name = f"《{found[0]}》" if found else "这部作品"
    return (f"{name}的剧情我记不准，怕说错。切到「联网」我可以查公开资料再回答，并给出来源。")


def honest_reply(text, mode="offline"):
    """Explain that no lookup was possible, when a lookup was attempted."""
    found = TITLE.search(text)
    name = f"《{found[1].strip()}》" if found and found[1].strip() else (
        f"《{_bare(text)}》" if _bare(text) else "这部作品")
    if mode == "failed":
        return f"{name}的公开资料这次没有查到能确认的内容，我就不凭印象编了。稍后联网再问一次。"
    return (f"{name}的剧情、人物和结局，我本地资料不全，怕记错编错，就不乱说了。"
            "切到「联网」再问我一次，我会查公开资料回答，并给出来源。")
