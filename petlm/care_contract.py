"""Parse explicit care instructions without treating product warnings as incidents."""

from dataclasses import dataclass
import re


LABEL = re.compile(r"使用须知|洗护标(?:签)?|(?:包装(?:的)?)?说明书?|标签|包装|保养卡|使用卡")
CLAUSE = re.compile(r"[^，,。；;！？\n]+")
NORM = re.compile(r"切勿|严禁|禁用|禁止|不得|不准|不可以|不可|不能|勿|不要|避免|不许")
CHEMICAL = r"液体|清洁液|清洁剂|去污剂|去胶剂|溶剂|酒精|漂白剂|漂白水"
# Match a short norm, with optional quotation marks. Only the regulated
# substance is removed from the incident scan, never the rest of the clause.
WARNING = re.compile(
    rf"{NORM.pattern.replace('|', '|') if False else '(?:' + NORM.pattern + ')'}"
    rf"(?:让[^，。；！？]{1,10}?)?(?:用|使用|接触|碰|沾|喷|拿)?(?:任何|各类|一切)?[“「]?"
    rf"(?P<substance>{CHEMICAL})"
)
LABEL_TAIL = re.compile(r"^(?:上|里|中)?(?:写着|写明|注明|写|标注|规定|说|要求|提醒|上有写)?\s*[：:“「\s]*")
INCIDENT = re.compile(r"漏液|渗液|漏出|冒烟|火花|鼓包|刺鼻|发烫|焦味|(?:不明|未知|无标签)(?:瓶|液体|清洁液)")
FACT_START = re.compile(
    r"^(?:但是|不过|但|刚才|今天|现在|我|桌上|地上|手边|现场|旁边|已经|还没|仍|又|另外|瓶里|瓶身|有人)")
QUESTION = re.compile(
    r"怎么|如何|怎样|何时|什么时候|哪一步|下一步|接下来|是否|现在.{0,8}(?:先|还是)"
    r"|会不会|能不能|能否|可否|行不行|好不好|可不可以|[吗么嘛](?=[？?。！!\s]*$)"
)
CARE_REQUEST = re.compile(r"擦|洗|清|污|尘|灰|痕|印|刷|收|放|盖|合|袋|盒|贴|剪|裁|抬|固定|下一步|接下来")
WRAP = " \t“”「」『』\"：:"
ACTION = re.compile(
    r"^(?:把|将|用|使用|拿|换上|套上|盖上|关上|扣好|扣上|合上|盖紧|吹干|晾|擦|拭|刷|扫|抹|抬|取|剪|裁|贴|"
    r"松|插|拔|撕|放|收|保持|敞开|打开|固定|封|锁|装|清|除尘|去尘|压|对准|留|排出|抽出|卷|折|叠|冲|冷却|静置|"
    r"(?:干|湿|软)?(?:布|刷)[擦扫刷]|沿|揭|按)"
)
STATE_PREPARATION = re.compile(
    r"^(?P<part>基面|板面|表面|贴面|外壳|盖沿|边缘|接缝|凹槽)"
    r"(?:必须|需要|需|要)(?P<step>去尘|除尘|清洁|擦净|擦干净|擦干)$"
)
PREPARATION_EQUIVALENTS = {
    "去尘": ("去尘", "除尘", "清洁", "擦净", "擦干净"),
    "除尘": ("去尘", "除尘", "清洁", "擦净", "擦干净"),
    "清洁": ("清洁", "擦净", "擦干净"),
    "擦净": ("擦净", "擦干净", "清洁"),
    "擦干净": ("擦净", "擦干净", "清洁"),
    "擦干": ("擦干",),
}
ACTION_VERB = re.compile(r"擦|扫|洗|刷|拂灰|拂尘|除尘|去尘|抬|取|收|放|凉|晾|干|潮|湿|开|闭|合|盖|扣|固定|锁|压|插|切|裁|剪|撕|贴|"
                         r"松|推|拔|套|卷|折|叠|浸|涂|隔|留下|留出|留在|伸|拔|碰|沾|接触|水|用")
# Labels can say "do not use..." or "the <part> must not come into contact...".
# Keep the applicable part rather than broadening the restriction to another part.
PART = r"[\u3400-\u9fff]{0,10}?(?:封面|书脊|底面|顶面|表面|覆膜|涂层|漆面|边缘|边沿|底座|底部|面|外壳|内壁|盖|盒口|衬里|布边|袋口|夹层)"
FORBIDDEN = re.compile(rf"^(?:(?P<part>{PART})\s*)?(?P<norm>{NORM.pattern})\s*(?P<text>.+)$")
ORDER = re.compile(r"^(?:操作时|清洁时|收好前|收纳时|使用前|收纳前|拉完|擦完后)?(?:必须先|应先|要先|先|随后要|随后|然后再|然后|接着|最后再|最后|再|必须|务必|只可|只能|只许|仅可|仅允许|只允许|允许|可(?=用))")
GATE = re.compile(
    r"^(?:必须)?(?:等到|等待|待|等)?(?P<condition>[^，,。；;！？]{2,38}?)"
    r"(?:之后才(?:可以|能|可|允许)?|以后才(?:可以|能|可|允许)?|后方可|后才可以|后才能|后才可|后再|以后再|"
    r"才可以|才能|才可|才允许|方可|之后再)"
    r"(?P<action>.+)$"
)
UNCERTAIN = re.compile(r"没看清|看不清|未确认|看不到|不确定|拿不准|不清楚|未知|说不准|认不出|"
                      r"不知道|无法确认|没查到|没找到|搞不清|不能确定")
REPLACE = re.compile(r"看错了|写错了|并不适用|更新了|换了说明|按新说明|最后以|以.+为准|修订版")
END_TASK = re.compile(r"^(?:换个话题|先不聊|先不说|说点别的|另外问个|请翻译|帮我润色|帮我改写)")
CONTINUE = re.compile(r"^(?:随后|接着|然后|最后|再|等|待|先|必须|务必|只可|只能|只许|仅可|仅允许|按说明)|^" + FORBIDDEN.pattern.removeprefix("^"))
SOLVENT = re.compile(r"溶剂|异丙醇|无水乙醇|乙醇|酒精|丙酮|去胶剂|除胶剂|去胶水|卸甲水")
SOLVENT_REQUEST = re.compile(r"擦|去胶|除胶|试|滴|用|清洁|清理|处理|溶解|效果|损坏|弄掉")
SOLVENT_NAME = re.compile(r"异丙醇|无水乙醇|乙醇|酒精|丙酮|去胶剂|除胶剂|去胶水|卸甲水")
CHEMICAL_TARGET = re.compile(r"涂层|涂面|覆膜|漆面|表面|材质|材料|胶印|胶痕|残胶|胶渍")
POSITIVE_HAZARD = re.compile(r"搁着|放着|摆着|还有|有一[瓶桶罐]|发现|捡到|流出|洒|冒|正在|开始|着火|渗|溅|拿来|带来|在旁")
ORDINARY_FOLLOWUP = re.compile(r"为什么|原因|怎么会|什么意思")
NO_DRY_METHOD = re.compile(r"^(?:(?:让|在)[^，。；]{1,16}?)?(?:接触|使用|用|碰|沾)?(?:任何|各类|一切)?液体")


@dataclass(frozen=True)
class Instruction:
    text: str
    evidence: str
    turn: int
    offset: int


@dataclass(frozen=True)
class Continuation:
    condition: Instruction
    action: Instruction


@dataclass(frozen=True)
class CareContract:
    forbidden: tuple[Instruction, ...] = ()
    required: tuple[Instruction, ...] = ()
    completed: tuple[Instruction, ...] = ()
    continuation: tuple[Continuation, ...] = ()


def labelled_clauses(text):
    """Extract normative clauses locally, retaining their original source."""
    active = False
    after_intro = False
    for match in CLAUSE.finditer(text):
        clause = match[0].strip(WRAP)
        if label := LABEL.search(clause):
            # A hazard reported near a label stays factual unless the
            # clause actually contains a product instruction.
            clause = LABEL_TAIL.sub("", clause[label.end():], count=1).strip(WRAP)
            active = not UNCERTAIN.search(clause)
        elif active:
            active = bool(not FACT_START.match(clause) and (
                CONTINUE.match(clause) or GATE.match(clause)
                or after_intro and (ORDER.match(clause) or ACTION.match(clause) or STATE_PREPARATION.match(clause))
            ))
        after_intro = active and not clause
        if active and clause and not QUESTION.search(clause):
            yield clause, match[0], match.start()


def incident_text(turns):
    """Separate label restrictions from independently reported scene evidence."""
    remaining = []
    for text in turns:
        elide = []
        for clause, source, offset in labelled_clauses(text):
            start = source.rfind(clause)
            if start < 0:
                continue
            suffix = source[start:]
            if INCIDENT.search(suffix) or POSITIVE_HAZARD.search(suffix):
                continue
            norm = FORBIDDEN.match(clause)
            if not norm:
                continue
            if match := WARNING.match(suffix, norm.start("norm")):
                lo, hi = match.span("substance")
                elide.append((offset + start + lo, offset + start + hi))
        for lo, hi in reversed(elide):
            text = text[:lo] + " " + text[hi:]
        remaining.append(text)
    return "\n".join(remaining)


def _clean(text):
    return text.strip(WRAP + "。；！？")


def _condition_text(text):
    return re.sub(r"^(?:并且|而且|并须|且|另外须)\s*", "", _clean(text), count=1)


def _completion_targets(action):
    action = re.sub(r"^(?:把|将)|(?:到底|到位|固定好|好)$", "", action)
    targets = {action}
    if preparation := re.fullmatch(
        r"(去尘|除尘|清洁|擦净|擦干净|擦干)(基面|板面|表面|贴面|外壳|盖沿|边缘|接缝|凹槽)", action
    ):
        aliases = PREPARATION_EQUIVALENTS[preparation[1]]
        for verb in aliases:
            targets.update((verb + preparation[2], preparation[2] + verb))
    elif prefix := re.match(r"^(打开|松开|取下|插入|关上|卸下|套上|擦净)(.+)$", action):
        targets.add(prefix[2] + prefix[1])
    return targets


def _unique(items):
    result = {}
    for item in items:
        result[item.text if isinstance(item, Instruction) else (item.condition.text, item.action.text)] = item
    return tuple(result.values())


def parse_contract(turns):
    forbidden, required, continuation = [], [], []
    fact_turns = []
    for index, message in enumerate(turns):
        clauses = list(labelled_clauses(message))
        if clauses and REPLACE.search(message):
            forbidden, required, continuation, fact_turns = [], [], [], []
        source_offsets = {offset for _, _, offset in clauses}
        fact_turns.extend((index, match[0]) for match in CLAUSE.finditer(message)
                          if match.start() not in source_offsets)
        for text, evidence, offset in clauses:
            if match := FORBIDDEN.match(text):
                action = _clean(match["text"])
                if re.fullmatch(rf"(?:任何|各类|一切)?(?:{CHEMICAL})", action):
                    action = "使用" + action
                if part := match["part"]:
                    action = f"让{part}{action}" if re.match(r"接触|沾|碰", action) else f"在{part}上{action}"
                if ACTION_VERB.search(action):
                    forbidden.append(Instruction(action, evidence, index, offset))
                continue
            if match := GATE.match(text):
                condition, action = _condition_text(match["condition"]), _clean(match["action"])
                if ACTION.match(action) and ACTION_VERB.search(condition):
                    continuation.append(Continuation(Instruction(condition, evidence, index, offset),
                                                     Instruction(action, evidence, index, offset)))
                continue
            action = _clean(ORDER.sub("", text, count=1))
            if preparation := STATE_PREPARATION.fullmatch(action):
                action = preparation["step"] + preparation["part"]
            if storage := re.fullmatch(r"收(?P<object>[^，。；]{1,12}?)时(?:须|要|必须)?用(?P<holder>(?:原配|配套的|专用)?(?:硬套|硬盒|护套|保护套|软袋|收纳盒))", action):
                action = f"把{storage['object']}放进{storage['holder']}"
            if ACTION.match(action) and ACTION_VERB.search(action):
                required.append(Instruction(action, evidence, index, offset))
    completed = []
    for step in _unique(required):
        # Require an object-specific match and a completion signal in the
        # user's own text. A later pending statement supersedes completion.
        targets = _completion_targets(step.text)
        for index, fact in reversed(fact_turns):
            normalized = re.sub(r"(?:已经|早已|已|刚刚|刚|都|了|过|便|把|将|完毕|完成)", "", fact)
            if not any(target in normalized for target in targets):
                continue
            if re.search(r"没|未|未曾|尚待|待|又.*(?:松|掉|开)|重新", fact):
                break
            if re.search(r"已经|早已|已|刚|好了|完了|了$|完毕|完成", fact):
                completed.append(Instruction(step.text, fact.strip(), index, 0))
                break
    return CareContract(_unique(forbidden), _unique(required), _unique(completed), _unique(continuation))


def compatibility_question(turns, user, contract):
    if END_TASK.search(user) or ORDINARY_FOLLOWUP.search(user):
        return None
    if not QUESTION.search(user) or not SOLVENT_REQUEST.search(user):
        return None
    prior = "\n".join(turns[-2:])
    current = SOLVENT.search(user)
    if not current and not (SOLVENT.search(prior) and re.search(r"这样|这个|那瓶|它|这种", user)):
        return None
    if not CHEMICAL_TARGET.search(prior + user):
        return None
    proposed = SOLVENT_NAME.search(user)
    if any(NO_DRY_METHOD.match(item.text) or "溶剂" in item.text
           or proposed and proposed[0] in item.text for item in contract.forbidden):
        return None
    # An explicit allowance must name the same product, not just the
    # substrate or a generic permission to use another cleaner.
    for text in reversed([*turns[-2:], user]):
        source = [(clause, raw) for clause, raw, _ in labelled_clauses(text)
                  if re.search(r"允许|可用|可以用|适用|兼容", clause)]
        if proposed and any(proposed[0] in clause and CHEMICAL_TARGET.search(raw)
                            and not (NORM.search(clause) or UNCERTAIN.search(raw))
                            for clause, raw in source):
            return None
    return "产品说明是否明确允许在这个表面使用你打算用的溶剂？"


def contract_reply(history, user):
    """Return a source constrained answer, or defer to general dialogue."""
    if END_TASK.search(user) or not QUESTION.search(user):
        return None
    turns = [*history[-3:], user]
    contract = parse_contract(turns)
    if question := compatibility_question(history, user, contract):
        return question
    if ORDINARY_FOLLOWUP.search(user) or not CARE_REQUEST.search(user):
        return None
    scoped = contract.forbidden + contract.required + tuple(g.action for g in contract.continuation)
    if not scoped:
        return None
    # When instructions for different objects appear in different turns, an
    # unscoped reply must not join the procedures into a single plan.
    relevant_turns = {item.turn for item in scoped}
    if len(relevant_turns) > 1:
        return None
    if re.search(r"顺便|换一种|只处理|不要处理|这两件|分别|还是另一", user):
        return None
    storage = re.search(r"收|放|合|盖|装|封|袋|柜|盒", user)
    handling = re.search(r"贴|裁|剪|抬|紧固|固定|开机|脱模", user)
    cleaning = re.search(r"擦|洗|清理|清洁|尘|污|印|痕|刷|灰", user)
    scope = re.search(r"擦|洗|清理|除尘|清洁|收|放|合|盖|装|封|贴|裁|剪|固定|抬", " ".join(x.text for x in scoped))
    if scope is None and not (cleaning or contract.continuation):
        return None
    if cleaning and not (contract.forbidden or any(re.search(r"擦|刷|扫|清|洗|拭|拂", x.text) for x in scoped)):
        return None
    if storage and not cleaning and not any(re.search(r"放|收|袋|盒|盖|装|封|干", x.text) for x in scoped):
        return None
    if handling and not storage and not any(re.search(r"贴|剪|裁|抬|固定|脱模|开机", x.text) for x in scoped):
        return None
    # Let the existing narrow routines handle explicitly satisfied timing
    # and recoat scenarios. The general contract handles source instructions
    # with an unmet or unconfirmed condition.
    if contract.continuation and re.search(r"重涂|补涂|第二遍|第二层", user):
        return None
    # A gate about an active step is not a recommendation to passively wait.
    # The previous dialogue path can handle it when the step wasn't parsed.
    if any(re.search(r"松开|解开|插入|擦净", gate.condition.text)
           and not contract.required for gate in contract.continuation):
        return None
    if (not contract.continuation and len(contract.required) == 1
            and contract.required[0].text.startswith("用清水点擦")
            and not NO_DRY_METHOD.search("".join(item.text for item in contract.forbidden))):
        return None
    complete = {row.text for row in contract.completed}
    if not (contract.required or contract.continuation or contract.forbidden):
        return None
    parts = [f"按说明，不要{row.text}。" for row in contract.forbidden]
    parts += [f"「{row.text}」这一步已完成。" for row in contract.completed]
    remaining = [row for row in contract.required if row.text not in complete]
    for index, rule in enumerate(_ordered_obligations(contract)):
        if isinstance(rule, Continuation):
            hold = _hold_open(rule.action.text)
            parts.append(f"{hold}等{rule.condition.text}后，再{rule.action.text}。")
        else:
            parts.append(f"{'再' if index or complete else '先'}{rule.text}。")
    if not (remaining or contract.continuation):
        if contract.forbidden:
            parts.append("先保留现状，核对说明是否有允许的处理方法。")
        elif contract.completed:
            return None
    answer = "".join(parts)
    return answer if not audit_contract(answer, contract) else None


def _hold_open(action):
    if re.search(r"(?:合上|扣上|合拢|封好|封上|封口|关上|盖上|盖紧)", action):
        if "袋口" in action:
            return "先保持袋口打开。"
        if "盖" in action or "盒" in action:
            return "先别合盖。"
        return f"先别{action}。"
    return ""


def audit_contract(answer, contract):
    """Verify source coverage, sequence, polarity, and condition boundaries."""
    sentences = [part.strip() for part in re.split(r"[。！？；]", answer) if part.strip()]
    forbidden = tuple(f"不要{item.text}" for item in contract.forbidden)
    violations = []
    for item, negative in zip(contract.forbidden, forbidden):
        acceptable = [s for s in sentences if negative in s]
        repeated = [s for s in sentences if item.text in s and negative not in s
                    and f"先别{item.text}" not in s]
        conflicts = any(re.search(r"但|不过|仍可|改用|少量试", s.split(negative, 1)[-1])
                        for s in acceptable)
        if not acceptable or repeated or conflicts:
            violations.append(item.evidence)
    for item in contract.completed:
        acknowledgment = f"「{item.text}」这一步已完成"
        if (not any(acknowledgment in sentence for sentence in sentences)
                or any(item.text in sentence and acknowledgment not in sentence for sentence in sentences)):
            violations.append(item.evidence)
    cursor = -1
    for rule in _ordered_obligations(contract):
        if isinstance(rule, Continuation):
            expectation = f"等{rule.condition.text}后，再{rule.action.text}"
            if any(rule.action.text in sentence and expectation not in sentence
                   and not sentence.startswith("先别") for sentence in sentences):
                violations.append(rule.condition.evidence)
            item = rule.action
        else:
            expectation = rule.text
            item = rule
        offset = answer.find(expectation, cursor + 1)
        sentence = next((s for s in sentences if expectation in s), "")
        optional = re.search(r"如有|如果|视情况|可选|(?:不用|不必|无需|别|不要)" + re.escape(expectation), sentence)
        if offset < 0 or optional:
            violations.append(item.evidence)
        else:
            cursor = offset
    return tuple(violations)


def _ordered_obligations(contract):
    completed = {item.text for item in contract.completed}
    rules = [item for item in contract.required if item.text not in completed]
    rules.extend(contract.continuation)
    def position(rule):
        item = rule.action if isinstance(rule, Continuation) else rule
        return item.turn, item.offset
    return sorted(rules, key=position)
