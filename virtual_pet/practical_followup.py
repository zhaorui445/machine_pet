"""Small, auditable rules for household questions with explicit prerequisites."""
import re

from reply_format import QUOTED


REASON = re.compile(r"为什么|为啥|什么原因")
REFERENCE = re.compile(r"(?:你刚(?:才)?说|你提到|你建议|刚才(?:那句|的建议)|上一句)")
_STORE = re.compile(r"怎么(?:收|叠|放)|什么时候|何时|怎么处理|怎样收|如何收|先.+还是|什么顺序")
_ITEM = re.compile(r"羊毛衫|羊绒衫|针织衫|围巾|毛巾|抹布|雨伞|球鞋|运动鞋|玻璃杯|水杯|杯盖|便当盒|饭盒|保鲜盒|烤盘|烤碟")
_DRY = re.compile(r"(?:已经|都|全|确实)(?:擦干|晾干|干透|完全干了|干燥了)")
_WET = re.compile(r"还有水|有水珠|挂着水|滴水|还(?:很|有点)?湿|没(?:有)?干透|还没干|仍湿|还潮|摸起来潮")
_UNCERTAIN = re.compile(r"如果|要是|假如|可能|也许|大概|应该是|不确定|以为|听说|问|？")
_CLAUSE = re.compile(r"[，,。！？；;\\n]")


def prerequisite_reply(history, user):
    visible = QUOTED.sub(" ", user)
    if not (_STORE.search(visible) and re.search(r"收(?:好|纳|起来|进)|放进|叠|盖(?:上|严)|塑料垫", visible)):
        return None
    if REASON.search(visible) or _UNCERTAIN.search(visible.rstrip("？?")):
        return None
    turns = [QUOTED.sub(" ", text) for text, _ in history[-3:]] + [visible]
    items = {item[0] for turn in turns for item in _ITEM.finditer(turn)}
    if len(items) != 1:
        return None
    item = next(iter(items))
    if item in ("烤盘", "烤碟"):
        if ("塑料垫" in " ".join(turns) and re.search(r"放.{0,8}塑料垫", visible)
                and re.search(r"(?:刚出炉|刚取下|还很热|仍很热|温度很高)", turns[-2])
                and not re.search(r"已经.{0,5}(?:凉|冷却)|没那么热", visible)):
            return f"等{item}冷却后再放到塑料垫上。现在可以用隔热手套把它移到耐热台面或耐热垫上。"
        return None
    state = None
    # Each statement has to refer to the item or follow a single established item.
    # Questions, guesses and alternatives never become facts.
    established = False
    flat = False
    for turn in turns:
        if _UNCERTAIN.search(turn) or re.search(r"还是|或者|但是|除了|另一|不同", turn):
            if established and (_WET.search(turn) or _DRY.search(turn)):
                state = None
            continue
        for clause in _CLAUSE.split(turn):
            if item in clause:
                established = True
            if not established:
                continue
            if _WET.search(clause) and not re.search(r"没有水珠|不再滴水|不是", clause):
                state = "wet"
            elif (dry := _DRY.search(clause)) and not re.search(r"(?:没|未|并非|不是)", clause[:dry.start()]):
                state = "dry"
            if re.search(r"(?:标签|说明).{0,8}(?:说|写|要求).{0,5}(?:平铺|平放)", turn):
                flat = True
    if state == "dry":
        return f"按你刚确认的状态，{item}已经干透，可以收好了。放在干燥的地方即可。"
    if state != "wet":
        return None
    if item == "雨伞":
        return "先把雨伞撑开放在通风处，等伞面干透再折起来收好。"
    if item in ("便当盒", "饭盒", "保鲜盒"):
        return f"把{item}的盒身和盒盖分开晾干，等两边都没有水了再合盖收好。"
    if flat:
        return f"按标签把{item}平铺晾干，等完全干透再叠好收起来。"
    if item in ("羊毛衫", "羊绒衫", "针织衫", "围巾"):
        return None
    return f"先把{item}晾干，确定没有残留水分后再收起来。"
