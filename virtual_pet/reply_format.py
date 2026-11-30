"""Recognize and validate explicit output constraints in a chat request."""
import json
import re
from dataclasses import dataclass


HAN = "一二三四五六七八九十"
NUMBER = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5}
PREFACE = re.compile(r"^(?:好的|明白了|当然可以|可以这样|你可以问|你可以说|以下是|答复如下|答案是|建议如下)[，。！：:, ]")
EXPLANATION = re.compile(r"因为|理由[是：:]|原因[是：:]|首先|另外|综上")
QUOTED = re.compile(r'「[^」]*」|“[^”]*”|『[^』]*』|"[^"\n]*"|`[^`\n]*`')
SENTENCE_END = re.compile(r"[。！？!?]+|(?<!\.)\.(?![0-9.])")
SENTENCE_LIMIT = re.compile(
    r"(?:只|仅)(?:需|要)?(?:给|写|用|输出|说|回答|答)|用"
)


def unique_object(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("duplicate JSON key")
    return obj


def reject_constant(value):
    raise ValueError(value)


@dataclass(frozen=True)
class ReplyFormat:
    kind: str
    instruction: str
    count: int = 0
    literals: tuple[str, ...] = ()
    key: str = ""
    subtype: str = ""

    def accepts(self, answer):
        lines = [line.strip() for line in answer.splitlines()]
        if not lines or not all(lines) or PREFACE.search(answer) or "```" in answer:
            return False
        if self.kind == "json":
            try:
                value = json.loads(answer, object_pairs_hook=unique_object, parse_constant=reject_constant)
            except (ValueError, RecursionError):
                return False
            if self.count == 1:
                return (isinstance(value, list) and
                        (self.subtype != "integer" or all(type(x) is int for x in value)))
            return (isinstance(value, dict) and (not self.key or set(value) == {self.key}) and
                    (self.subtype != "boolean" or all(type(x) is bool for x in value.values())))
        if self.kind == "lines":
            if len(lines) != self.count:
                return False
            if self.literals:
                return tuple(lines) == self.literals
            if self.subtype == "questions":
                return all(re.fullmatch(r"[^。！？?!]+[？?]", line) for line in lines)
            return not any(EXPLANATION.search(line) for line in lines)
        if self.kind == "label":
            return bool(re.fullmatch(rf"[\u3400-\u9fff]{{{self.count}}}", answer))
        if self.kind == "quantity":
            return bool(re.fullmatch(r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千]+)\s*"
                                    r"(?:千克|公斤|克|厘米|米|毫升|升|支|份|个|人|张|本|条|盒|分钟|小时)", answer))
        if self.kind == "question":
            return len(lines) == 1 and bool(re.fullmatch(r"[^。！？?!]+[？?]", answer))
        if self.kind == "choice":
            return len(lines) == 1 and len(answer) <= 24 and not re.search(
                r"[，,；;：:？?！!]|[。.]\S|因为|理由|还是|另外", answer)
        if self.kind == "sentence":
            if self.count:
                parts = [part.strip() for part in SENTENCE_END.split(answer) if part.strip()]
                return (len(parts) == self.count and len(lines) <= self.count and
                        not re.search(r"(?:^|\n)\s*(?:[-*•]|\d+[、.)])\s*|[；;]", answer)
                        and all(any(ch.isalnum() for ch in part) for part in parts))
            return (len(lines) == 1 and not re.search(r"[。！？!?]\s*\S", answer)
                    and (self.subtype == "cause" or not EXPLANATION.search(answer)))
        return False


def requested_format(user, *, causal_sentence=False):
    visible = QUOTED.sub(lambda m: " " * len(m[0]), user)
    json_request = re.search(r"(?<!别)(?<!不)(?<!不要)(?:只|仅)(?:需|要)?(?:输出|返回|给)(?:我)?\s*(?:一个\s*)?JSON\s*(整数\s*)?(数组|对象)", visible, re.I)
    if json_request:
        array = json_request[2] == "数组"
        key = re.search(r"键(?:名)?(?:只允许|只能是|是)\s*([a-zA-Z_][\w-]*)", visible)
        integer = array and (json_request[1] or "元素为整数" in visible or "元素是整数" in visible)
        boolean = not array and "布尔值" in visible
        instruction = "只输出 JSON " + json_request[2] + "，不要代码块或说明。"
        if integer:
            instruction += "数组元素必须是整数。"
        if key and not array:
            instruction += f"键只能是 {key[1]}。"
        if boolean:
            instruction += "值只能是布尔值。"
        return ReplyFormat("json", instruction, 1 if array else 0,
                           key=key[1] if key and not array else "", subtype="integer" if integer else "boolean" if boolean else "")
    line_rules = list(re.finditer(
        r"(?:只(?:输出|给|写|要)|仅(?:输出|给|写)|写成|写完|给)\s*([一两二三四五1-5])\s*行|([一两二三四五1-5])\s*行写完",
        visible))
    literal_lines = tuple(re.findall(rf"第[{HAN}]行只写[「“『]([^」”』\r\n]+)[」”』]", user))
    if line_rules or len(literal_lines) >= 2:
        token = (line_rules[-1][1] or line_rules[-1][2]) if line_rules else str(len(literal_lines))
        count = NUMBER.get(token, int(token) if token.isdigit() else 0)
        questions = "每行一个" in visible and "问题" in visible
        literals = literal_lines if len(literal_lines) == count else ()
        return ReplyFormat("lines", f"只给 {count} 行正文，每行非空，不加行标签、解释或追问。"
                           + ("每行只写一个问题。" if questions else ""),
                           count, literals, subtype="questions" if questions else "")
    if re.search(r"每(?:个)?.{0,6}(?:独占一行|每行一个)|每行一个|各占一行", visible) and re.search(
            r"两个|两[行个]|两份", visible):
        return ReplyFormat("lines", "只交付两行正文，每行一个所需条目，不加说明或编号。", 2)
    if re.search(r"(?:只写|只给|只要|只输出|仅写|仅输出).{0,8}(?:数量|重量|长度|数值|结果).{0,6}(?:单位)|只有数量和单位|"
                 r"只(?:写|答|回答|说|给|输出)[^。！？；，]{0,12}几(?:人|份|张|个|本)", visible):
        return ReplyFormat("quantity", "只输出数值和单位，不加标点、说明或算式。")
    label = re.search(r"(?:只回|只给|只写|只要|只能写|只容得下|仅输出|只输出|输出)(?:选项的)?\s*(?:([一两二三四五1-5])个?)?\s*汉字|输出标签的([两二三四五])个汉字", visible)
    if label:
        token = label[1] or label[2] or "一"
        count = NUMBER.get(token, int(token) if token.isdigit() else 1)
        return ReplyFormat("label", f"只输出 {count} 个汉字，不加标点、引号或解释。", count)
    if re.search(r"只问(?:我)?(?:一个|一句)(?:[^。！？；]{0,14}问题|[。！？]|$)", visible):
        return ReplyFormat("question", "只写一个能解决关键不确定点的问题，不加开场白或解释。")
    if re.search(r"(?:只|仅)(?:告诉我|回答|输出|给我|回)(?:该用哪一种|(?:物品)?名(?:称)?|选项|哪一个)|直接说用前者还是后者", visible):
        return ReplyFormat("choice", "只交付所选对象或选项，不加理由、句前说明、追问或其他选项。")
    if causal_sentence:
        sentence = re.search(
            rf"(?<!不要)(?<!不用)(?<!不只)(?<!不)(?<!别)(?<!只)(?:{SENTENCE_LIMIT.pattern})(?:我)?\s*([一两二三四五1-5])\s*句"
            r"|(?<!不)(?<!别)只要\s*([一两二三四五1-5])\s*句", visible)
        if sentence:
            token = sentence[1] or sentence[2]
            count = int(token) if token.isdigit() else NUMBER[token]
            return ReplyFormat("sentence", f"只写 {count} 句中文正文。句内可以解释原因，勿添加标题、列表或旧题的回答。",
                               count=count)
    if re.search(r"(?:只|仅)(?:给|写|用|输出|要|说|答|回答)(?:我)?[^。！？；，]{0,18}一句(?:话)?|(?:，|。)一句话[。！]?$", visible):
        if causal_sentence and re.search(r"为什么|(?:解释|说明).{0,12}(?:原因|缘由)|原因是什么|怎么会", visible):
            return ReplyFormat("sentence", "用一句中文说明原因，句内可用因果连接词。只写该句，不复述问题。", subtype="cause")
        return ReplyFormat("sentence", "只交付一句正文，不加开场白、其他选项或后续解释。")
    return None
