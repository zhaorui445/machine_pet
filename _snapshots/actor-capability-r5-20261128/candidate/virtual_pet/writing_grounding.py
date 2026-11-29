"""Evidence and output checks for the optional writing preview."""
import json
import re

from reply_format import QUOTED, requested_format


_DRAFT = re.compile(
    r"(?:另写|新写|从头写|(?:写|拟|起草|给我)[^。！？]{0,20}(?:一句|一条|一封|通知|短信|纸条|便条|消息|文案|正文)"
    r"|(?:能|可以|可)直接(?:发|转述|复制)|(?:只给|只要|只写)正文|我要发给.{1,12}的那句)"
)
_EDIT = re.compile(r"校对|错别字|润色|改写|压(?:缩|短)|缩到|(?:开头|措辞|口吻|语气).{0,10}(?:改|放(?:软|客气|亲切|温和)|调整)"
                   r"|(?:改|调整).{0,10}(?:口吻|语气|措辞|开头)|再短一点")
_OLD = re.compile(r"(?:旧版|原先那|原来那|上次那|原文|原稿|旧稿)|(?:写|拟|起草|整理)(?:过|好|完|了)")
_START_OVER = re.compile(r"另(?:写|拟)|新写|从头(?:写|起草)|不用.{0,6}(?:原文|旧稿)")
_ASK = re.compile(r"^(?:当然可以[，。！]\s*)?(?:还需要|我需要|请先提供|请发|请把.{0,25}(?:发|贴)给我)|"
                  r"^(?:请)?(?:你想|你是想|能(?:不能|否)?先告诉我|可以先告诉我|想怎么改|改哪|怎么改)")
_EXACT_REPLACE = re.compile(
    r"(?:把|将)\s*[「“『\" ]?(?P<old>[^「」“”『』\"。！？；，,\n]{1,28}?)[」”』\"]?\s*"
    r"(?:替换|换|改)(?:成|为|到)\s*[「“『\"]?(?P<new>[^「」“”『』\"。！？；，,\n]{1,28})[」”』\"]?"
    r"(?=[，,。；！\n]|$)"
)
_KEEP_REST = re.compile(r"(?:只改|只把|只做这一处|(?:其他|剩下|其余|别的).{0,12}(?:照旧|别(?:动|改)|不(?:要)?(?:动|改|变)|照抄|保持(?:原样|不变)|保留|留着))")
_CLOCK = re.compile(
    r"(?:周[一二三四五六日天]|星期[一二三四五六日天]|明早|今晚|今早|明晚|今天|明天|后天)?"
    r"(?:上午|中午|下午|晚上)?(?:\d{1,2}[:：]\d{2}|[0-9一二三四五六七八九十两]{1,3}点"
    r"(?:半|[0-9一二三四五六七八九十]{1,3}分)?)(?:之前|以前|之后|以后|前|后|整)?"
    r"|(?:周[一二三四五六日天]|星期[一二三四五六日天])(?:早上|上午|中午|午休|下午|晚上|下班|下课|放学)(?:之前|以前|之后|以后|前|后)?"
)
_QUESTION = re.compile(r"(?:问|问句|询问|请问|方不方便|可不可以|能不能|行不行|是否方便)")
_ONE = re.compile(r"(?:只给|只写|写|拟|起草|给我|就)\s*一句|一句(?:话|问句)")
_PLACEHOLDER = re.compile(r"[【\[][^】\]\r\n]{1,36}[】\]]|[XxＸ]{2,}|待填写|此处填")
_INTRO = re.compile(r"^(?:好的|当然可以|可以这样写|你可以(?:问|说|写)|麻烦你去问|以下是|这是.{0,10}(?:成稿|文案|通知))[，：:。！\s]")
_UNRELATED = re.compile(r"^(?:先不(?:改|写)|换个话题|先聊点别的|不(?:用|必)(?:改|写))")

_OMIT = re.compile(r"(?:别提|不提|不要提|不用提|省略|别写出|不要写出)\s*[「“『\"]?([^」”』\"。！？，,；\n]{1,24})")
_TIME_UPDATE = re.compile(r"(?:改成|改为|改到|换成|调整到|推迟到|提前到)\s*[「“]?")
_RETURNING = re.compile(r"^(?:就|再|给你|准时)?(?:归还|还(?:给|你|他|她|[，。；、！？]|$)|送回|还回)")
_LIMIT_AUDIENCE = re.compile(r"只(?:写|发|说)给|只通知")
_NAMED_AUDIENCE = re.compile(
    r"只(?:写|发|说)给([^\s，。！？；、]{2,16}?)(?:的(?:消息|通知|话|短信|便条)|(?=[，。！？；]|$))"
)
_OTHER_AUDIENCE = re.compile(r"(?:其余|其他|剩下的)(?:同学|人员|人|队|组)|所有人")
_PICKUP = re.compile(r"(?:只说|只写|通知.{0,10})(?:.{0,6}?)(?:领取|领|取走)(?!消|队|导)")
_PICKUP_PERSPECTIVE = re.compile(r"(?:请|麻烦).{0,44}?(?:领取|领|来拿|去拿|来取|去取|取走)|(?:来|去|到).{0,18}?(?:领取|领|拿|取)")
_REGISTRATION_SUBJECT = re.compile(r"(?:报名|报读|想参加)([^\s，。！？；、]{2,18}?(?:培训班|兴趣班|工作坊|讲座|展览|课程|比赛|课))")
_THIRD_PERSON_REQUEST = re.compile(r"^(?:请|麻烦)?(?:帮我|替我|代我|问一下|问问|(?:请问|问)[^，。！？]{1,16}?(?:工作人员|老师|管理员|店员|对方)(?:能否|能不能|可否|可不可以))")
_BORROW_QUESTION = re.compile(
    r"(?P<request>[^。！？!?]{1,80}[吗么])[？?]\s*(?P<return>[^。！？!?]{1,35})[。！？.!?]"
)
_PICKUP_ITEM = re.compile(r"(?:只说|只写)(?:去|来)?(?:领取|领|取走)([^\s，。！？；、]{1,18})")
_PICKUP_TIME = re.compile(
    r"(?:(?:今早|明早|今晚|明晚)|(?:今天|明天|后天)(?:早上|上午|中午|午休|下午|傍晚|晚上)(?:前|后)?)"
)
_PICKUP_ACTION = re.compile(r"发放|分发|领取|派发|(?:给.{1,24}?)(?:发|分|派)|去领|来领")
_RECIPIENT_INQUIRY = re.compile(r"(?:直接)?问(?:一下|问)?(?P<recipient>[^，。！？；]{2,18}?)(?:能否|能不能|可否|可不可以|是否可以)(?:去|到|在|领|取|填|登记|办)")
_FORM_REQUEST = re.compile(
    r"[，,。]\s*(?:请|帮我)?(?:给我|写|拟)一句(?:直接)?问(?:一下)?"
    r"(?P<recipient>[\u3400-\u9fff]{2,18}?)(?:能否|能不能|可否|可不可以|是否可以)"
    r"(?:去|到)?(?P<action>填写|填|领取|领)(?:写|取)?(?:表|表格|登记表|申请表|申请单)?"
    r"的话[，,。]?\s*(?:(?:只给|只写)正文)?[。！!]?\s*$"
)
_FORM_VISIT = re.compile(
    r"\s*(?:去|到)(?P<place>[\u3400-\u9fff]{2,16}?)(?P<action>填写|填|领取|领)"
    r"(?P<form>登记表|申请单|申请表|报名表|表格|表)(?=[，,。！；\n]|$)"
)
_BORROW_PLAN = re.compile(
    r"我(?:想|打算|准备|要)(?:借(?P<owner>[\u3400-\u9fff]{1,12}?)的"
    r"|(?:向|跟)(?P<lender>[\u3400-\u9fff]{1,12}?)借)"
    r"(?P<item>[\u3400-\u9fff]{2,16}?)(?:用一下)?[，,]\s*(?:我)?"
)
_SEND_ONE_QUESTION = re.compile(
    r"(?:请)?(?:帮我)?(?:给我|只写|写|拟|起草)一句"
    r"(?:能|可以|可)?(?:直接)?发给(?P<recipient>[\u3400-\u9fff]{1,12}?)的问句"
    r"(?:[，,](?:问(?:能不能|可不可以|是否方便)借|只(?:给|写)正文)){0,2}[。！!]?"
)
_SCOPED_PICKUP = re.compile(
    r"(?:请)?(?:帮我)?(?:写|拟|起草|给我)(?:一条|一句)只(?:发|写)给(?P<audience>[\u3400-\u9fff]{2,16}?)"
    r"的(?:通知|消息|短信)[，,]只(?:说|写)(?:领取|领|取走)(?P<item>[\u3400-\u9fff]{2,16}?)"
    r"(?:的事|这件事)?(?:[，,](?:别提|不要提|不提|省略)[\u3400-\u9fff]{2,16})?[。！!]?"
)
_UNCERTAIN_PLAN = re.compile(r"取消|还没定|未确定|待定|先别|暂缓|改成|改为|改到|改在|改去|改期|换到|不再|不用去|不是|不要去|不能去|不在|或者|或在|如果|以免|之前说的")
_ENGLISH_INSERTION = re.compile(r"(?<![a-zA-Z])(?:please|kindly)(?![a-zA-Z])", re.I)
_MODAL = re.compile(r"能否|能不能|可否|可不可以|是否可以|是否|能|可以")
_META_QUESTION = re.compile(r"^.{0,12}(?:要不要|应该怎么|帮我|想问).{0,8}(?:问|写)(?:店员|对方|一句|一条)")
_DRAFT_SYSTEM = (
    "你为用户代写中文成稿，依据只有用户原话。直接对指定收件人写出完整正文。"
    "涉及借还或时间时，照抄时点及前、后等边界。只输出当前有效的信息，省略已取消的安排和被排除的背景。"
    "上下文给出物品时写清具体物品。问能不能时，用直接问对方的问句。"
    "用户要求一句时，用一个句末标点写完。禁止编造事实、虚报发送、使用占位符或附加解释。"
)


def is_draft(user, history):
    visible = QUOTED.sub(" ", user)
    if _UNRELATED.match(visible):
        return False
    return bool(_DRAFT.search(visible) or (
        re.search(r"^(?:对|是|嗯|好)[，,。！]", visible)
        and history and re.search(r"要.{0,7}(?:写|拟|起草)|想.{0,7}(?:写|拟|起草)", history[-1][1])
        and re.search(r"只说|只通知|只写给|只发|别提|不解释|只给", visible)
    ))


def needs_source(history, user):
    visible = QUOTED.sub(" ", user)
    if _START_OVER.search(visible) or re.match(r"^(?:先不(?:改|写)|换个话题|先聊点别的)", visible):
        return False
    if not _EDIT.search(visible):
        return False
    if re.search(r"(?:怎么|如何)(?:去|快速)?(?:校对|检查错别字|改写|润色)|(?:校对|润色)(?:技巧|教程|方法)", visible):
        return False
    existing = any(_OLD.search(QUOTED.sub(" ", text)) for text in [user, *(u for u, _ in history[-2:])])
    return existing or bool(re.search(r"^(?:只|帮我|请|麻烦).{0,10}(?:校对|检查错别字)", visible))


def literal_replacement(original, request):
    visible = QUOTED.sub(" ", request)
    # Only apply a single substitution when the request expressly preserves everything else.
    if not _KEEP_REST.search(visible) or re.search(
            r"(?:再|然后|另外|同时|顺便).{0,10}(?:删|改|替|换|加)|(?:删[掉除]|去掉|补上|加上|加个|改得|重写|缩成)", visible):
        return None
    matches = [
        match for match in _EXACT_REPLACE.finditer(request)
        if not any(quote.start() <= match.start() < quote.end() for quote in QUOTED.finditer(request))
    ]
    if len(matches) != 1:
        return None
    match = matches[0]
    old, new = match["old"].strip(), match["new"].strip()
    if old == new or original.count(old) != 1:
        return None
    return original.replace(old, new, 1)


def _combine_borrow_questions(answer, return_time):
    """Merge a loan question and its return proposal when both are explicit."""
    match = _BORROW_QUESTION.fullmatch(answer)
    if not match or "借" not in match["request"]:
        return answer
    return_clause = (
        rf"(?:我)?(?P<statement>{re.escape(return_time)}(?:就|再|准时)?"
        r"(?:还(?:你|您|给你|给您)?|归还|送回))(?:行吗|可以吗|方便吗|好吗|怎么样)?"
    )
    confirmed = re.fullmatch(return_clause, match["return"].strip())
    if not confirmed:
        return answer
    request = match["request"]
    if not re.search(r"能(?:不能|否|不可以)?|可以|方便|可否", request):
        return answer
    return f"我{confirmed['statement']}，{request}？"


def _pickup_time(user_texts, item, audience):
    """Only require a time stated in the same clause as the requested pickup."""
    evidence = "\n".join(QUOTED.sub(" ", text) for text in user_texts)
    clauses = re.split(r"[，,。！？；;\n]", evidence)
    times = set()
    for clause in clauses:
        if item not in clause or re.search(r"取消|改期|另行|原先|原定|不是|不在", clause):
            continue
        if not (_PICKUP_ACTION.search(clause) or audience in clause and
                re.search(r"(?:到|在|去)[\u3400-\u9fff0-9]{2,20}领" + re.escape(item), clause)):
            continue
        clocks = list(_CLOCK.finditer(clause))
        times.update(clock[0] for clock in clocks)
        times.update(match[0] for match in _PICKUP_TIME.finditer(clause)
                     if not any(clock.start() <= match.start() < clock.end() for clock in clocks))
    return next(iter(times)) if len(times) == 1 else None


def _borrow_question(history, visible, return_time):
    request = _SEND_ONE_QUESTION.fullmatch(visible)
    if not request or not history or not return_time:
        return None
    source = history[-1][0].strip()
    plan = _BORROW_PLAN.match(source)
    if not plan or _UNCERTAIN_PLAN.search(source):
        return None
    lender = plan["owner"] or plan["lender"]
    if request["recipient"] not in (lender, "他", "她", "对方"):
        return None
    tail = source[plan.end():].strip()
    if not re.fullmatch(re.escape(return_time) + r"(?:归还|还|还给(?:他|她|对方))(?=[。！!]?$)[。！!]?", tail):
        return None
    item = plan["item"]
    if item.startswith(("能否", "能不能", "不会", "不必")) or "和" in item or "或" in item:
        return None
    return f"我{return_time}归还，你能把{item}借我用一下吗？"


def _pickup_notice(history, visible, time):
    request = _SCOPED_PICKUP.fullmatch(visible)
    if not request or not history:
        return None
    source = QUOTED.sub(" ", history[-1][0])
    if _UNCERTAIN_PLAN.search(source):
        return None
    audience, item = request["audience"], request["item"]
    a, i = re.escape(audience), re.escape(item)
    clauses = [part.strip() for part in re.split(r"[，,。！？；;\n]", source) if part.strip()]
    link = rf"(?:给{a}(?:发放|发|分发|派发)|{a}(?:领取|领)){i}|(?:领取|领){i}(?:的)?(?:只有|是){a}"
    location = r"(?P<place>[\u3400-\u9fff0-9]{2,20})"
    time_prefix = re.escape(time) if time else ""
    direct_location = rf"{a}(?:{time_prefix})?(?:可|可以|请)?(?:到|去|在){location}(?:领取|领){i}"
    linked_location = rf"{a}(?:领取|领){i}的(?:地方|地点|位置)(?:是|在){location}"
    object_location = rf"(?P<object>[\u3400-\u9fff]{{2,16}}?)(?:放在|在){location}"
    proof = r"必须凭(?P<credential>[\u3400-\u9fff0-9]{2,12})(?:领|领取)" + rf"(?:{i})?"
    unsupported = r"只能|仅限|凭|必须|记得|带上|不得|还要|不要领|不能领|不许领|须|另外|分批|排队|领完后|领取前|禁止|暂停|改了|原定|原先|原来|之前"
    locations = set()
    location_indices = set()
    credentials = set()
    for index, clause in enumerate(clauses):
        if match := re.fullmatch(proof, clause):
            if index - 1 not in location_indices:
                return None
            if re.search(r"或|和|及|均|照片|复印件", match["credential"]):
                return None
            credentials.add(match["credential"])
            continue
        if re.search(unsupported, clause):
            return None
        match = re.fullmatch(linked_location, clause) or re.fullmatch(direct_location, clause)
        if not match and index and re.fullmatch(link, clauses[index - 1]):
            candidate = re.fullmatch(object_location, clause)
            if candidate and item.endswith(candidate["object"]):
                # A shortened noun is safe only right after the explicit pickup and
                # when no other clause mentions the same noun.
                other_clauses = clauses[:index - 1] + clauses[index + 1:]
                if not any(candidate["object"] in other for other in other_clauses):
                    match = candidate
        if match:
            locations.add(match["place"])
            location_indices.add(index)
    if len(locations) != 1 or len(credentials) > 1:
        return None
    place = next(iter(locations))
    plain_time = re.compile(r"周[一二三四五六日天](?:早|晚)|今天|明天|后天|中午|傍晚|早上|下午|晚上|午休|放学|下班")
    for clause in clauses:
        if (re.search(r"发|分|派|领|取", clause) and (item in clause or audience in clause)
                and (_CLOCK.search(clause) or _PICKUP_TIME.search(clause) or plain_time.search(clause))
                and (not time or time not in clause)):
            return None
    if re.search(r"(?:并|和|以及|或|到时|之前|之后|前往)", place):
        return None
    credential = f"凭{next(iter(credentials))}" if credentials else ""
    return f"请{audience}{time or ''}{credential}到{place}领取{item}。"


def _drop_excluded_pickup_tail(answer, explicitly_omitted):
    for item in explicitly_omitted:
        # Trim only a complete final aside whose subject the user excluded.
        tail = (
            r"[，,。；;]\s*(?:领完(?:即走|就走|后)?[，,；;]?\s*)?"
            r"(?:无需|不必|不用|不需要|不再)" + re.escape(item) + r"[。！!]?\s*$"
        )
        if match := re.search(tail, answer):
            return answer[:match.start()].rstrip() + "。"
    return answer


def _recipient_is_actor(answer, recipient):
    if not recipient:
        return False
    # A recipient set off by a comma is a salutation, not the subject.
    start = re.match(r"^(?:您好[，,！!]?\s*)?(?:请问\s*)?" + re.escape(recipient), answer)
    if not start:
        return False
    return bool(_MODAL.match(answer[start.end():].lstrip()))


def _registration_question(user_texts, current, previous, subject):
    """Render a narrow form request only if both the action and the place are known."""
    update = _TIME_UPDATE.match(current)
    if not update or not subject:
        return None
    clock = _CLOCK.match(current, update.end())
    if not clock:
        return None
    request = _FORM_REQUEST.fullmatch(current[clock.end():])
    if not request:
        return None
    visits = set()
    for clause in re.split(r"[，,。！？；;\n]", "\n".join(QUOTED.sub(" ", text) for text in user_texts[:-1])):
        if re.search(r"取消|不用|不必|不要|不去|别人|不是|没打算|无需", clause):
            continue
        for old_clock in _CLOCK.finditer(clause):
            if old_clock[0] == previous and (visit := _FORM_VISIT.fullmatch(clause[old_clock.end():].strip())):
                visits.add((visit["place"], visit["action"], visit["form"]))
    if len(visits) != 1:
        return None
    place, action, form = next(iter(visits))
    if action[0] != request["action"][0]:
        return None
    return f"您好，请问我{clock[0]}可以到{place}{action}{subject}的{form}吗？"


def _draft_defect(answer, omit, source_clocks, required, one, question, limited_audience, pickup, inquiry_recipient, rule, source_text):
    if _ASK.search(answer) or _INTRO.search(answer) or _PLACEHOLDER.search(answer) or _META_QUESTION.search(answer):
        return "只交付可发送的正文。"
    if any(item in answer for item in omit):
        return "删掉明确排除或已被替换的信息。"
    if limited_audience and _OTHER_AUDIENCE.search(answer):
        return "只对指定收件人写，不提其他人的安排。"
    if question and (_THIRD_PERSON_REQUEST.search(answer) or _recipient_is_actor(answer, inquiry_recipient)):
        return "直接对收件人发问，要明确是我本人去办理，不能让收件人或第三人去办理。"
    if pickup and any(word.lower() not in source_text.lower() for word in _ENGLISH_INSERTION.findall(answer)):
        return "使用自然中文写出完整通知，保留原有称呼和物品名称。"
    if pickup and not _PICKUP_PERSPECTIVE.search(answer):
        return "正文直接请收件人去领取，明确由收件人领。"
    if any(clock not in source_clocks for clock in _CLOCK.findall(answer)):
        return "逐字照抄用户给出的时间和前后边界。"
    missing = sorted(phrase for phrase in required if phrase not in answer)
    if missing:
        return "正文须保留这些关键信息：" + "、".join(missing) + "。"
    if (question and not answer.endswith(("？", "?"))
            or one and (len(answer.splitlines()) != 1 or re.search(r"[。！？!?]\s*\S", answer))
            or rule is not None and not rule.accepts(answer)):
        return "遵守用户规定的句式、行数和格式。"
    return None


def draft_reply(generate, history, user, operation_check, *, preserve_deadline=False):
    user_texts = [text for text, _ in history[-2:]] + [user]
    if len("\n".join(user_texts).encode("utf-8")) > 2700:
        return None
    visible = QUOTED.sub(" ", user)
    explicitly_omitted = {item.strip() for item in _OMIT.findall(user) if len(item.strip()) >= 2}
    omit = set(explicitly_omitted)
    # Resolve an unambiguous update with a single old clock. If more than one
    # clock could be changing, leave the association to the contextual draft.
    prior_clocks = set(_CLOCK.findall("\n".join(user_texts[:-1])))
    updates = [(text, update, clock) for text in (user_texts if preserve_deadline else [user])
               for update in _TIME_UPDATE.finditer(text)
               if (clock := _CLOCK.match(text, update.end()))]
    updated_clocks = {clock[0] for _, _, clock in updates}
    if preserve_deadline and len(updates) == 1:
        text, update, clock = updates[0]
        clause_prefix = re.split(r"[，,。；;！？]", text[:update.start()])[-1]
        if re.fullmatch(r"(?:归还|交还|上交|提交|完成|报名)?(?:截止)?时间|截止(?:时点|期限)?", clause_prefix.strip()):
            earlier = user_texts[:next(i for i, turn in enumerate(user_texts) if turn == text)]
            original_clocks = {value for turn in earlier for value in _CLOCK.findall(turn)}
            if len(original_clocks) == 1:
                prior_clocks = original_clocks
                previous = next(iter(original_clocks))
                if (boundary := re.search(r"(?:之前|以前|前)$", previous)) and not re.search(
                        r"(?:之前|以前|之后|以后|前|后|整)$", clock[0]):
                    updated_clocks = {clock[0] + boundary[0]}
    required_clocks = set()
    return_time = None
    if len(prior_clocks) == len(updated_clocks) == 1:
        omit.update(prior_clocks - updated_clocks)
        required_clocks.update(updated_clocks)
    if not updated_clocks and any("借" in turn for turn in user_texts):
        return_clocks = {clock[0] for turn in user_texts for clock in _CLOCK.finditer(turn)
                         if _RETURNING.match(turn[clock.end():].lstrip())}
        if len(return_clocks) == 1 and not any(clock in omit for clock in return_clocks):
            required_clocks.update(return_clocks)
            return_time = next(iter(return_clocks))
    limited_audience = bool(_LIMIT_AUDIENCE.search(visible))
    question = bool(_QUESTION.search(visible) or (_ONE.search(visible)
                    and user_texts[:-1] and _QUESTION.search(user_texts[-2])))
    one = bool(_ONE.search(visible) or question and "一条" in visible)
    rule = requested_format(user)
    subjects = {subject for turn in user_texts for subject in _REGISTRATION_SUBJECT.findall(turn)}
    required = required_clocks | ({subject for subject in subjects if subject not in omit} if len(subjects) == 1 else set())
    audience = _NAMED_AUDIENCE.search(visible)
    pickup = bool(audience and not question and _PICKUP.search(visible))
    inquiry = _RECIPIENT_INQUIRY.search(visible) if question else None
    inquiry_recipient = inquiry["recipient"] if inquiry else None
    pickup_time = None
    if pickup:
        required.add(audience[1])
        if match := _PICKUP_ITEM.search(visible):
            item = re.split(r"的事|这件事", match[1], maxsplit=1)[0]
            if item:
                required.add(item)
                if pickup_time := _pickup_time(user_texts, item, audience[1]):
                    required_clocks.add(pickup_time)
                    required.add(pickup_time)
    clocks = set(_CLOCK.findall("\n".join(user_texts))) | (required_clocks if preserve_deadline else set())
    source_text = "\n".join(user_texts)
    draft = None
    if one and question and not explicitly_omitted:
        if len(prior_clocks) == len(updated_clocks) == len(subjects) == 1:
            draft = _registration_question(user_texts, visible, next(iter(prior_clocks)), next(iter(subjects)))
        elif return_time and not updated_clocks:
            draft = _borrow_question(history, visible, return_time)
    elif pickup and not updated_clocks:
        draft = _pickup_notice(history, visible, pickup_time)
    if (draft and not operation_check(draft, user, history)
            and _draft_defect(draft, omit, clocks, required, one, question,
                              limited_audience, pickup, inquiry_recipient, rule, source_text) is None):
        return draft
    instruction = _DRAFT_SYSTEM
    if question:
        instruction += " 本轮输出直接询问收件人的问句。"
    if rule:
        instruction += " " + rule.instruction
    if limited_audience:
        instruction += " 仅对指定收件人写，不提其他人的安排。"
    if pickup:
        instruction += " 写明指定收件人的身份，用通知口吻请他们来领取。"
    if omit:
        instruction += "\n本轮正文不得出现这些内容：" + json.dumps(sorted(omit), ensure_ascii=False)
    if required_clocks:
        instruction += "\n正文保留已确定的时点：" + json.dumps(sorted(required_clocks), ensure_ascii=False)
    if required - required_clocks:
        instruction += "\n正文写明具体事项或收件人：" + json.dumps(sorted(required - required_clocks), ensure_ascii=False)
    turns = [{"role": "user", "content": text} for text in user_texts]
    for _ in range(2):
        answer, stop = generate([{"role": "system", "content": instruction}, *turns])
        if not answer or stop == "length":
            instruction += " 给出完整、简短的正文。"
            continue
        if operation_check(answer, user, history):
            instruction += " 只写正文，不声称你执行了外部操作。"
            continue
        if one and question and return_time:
            answer = _combine_borrow_questions(answer, return_time)
        if pickup and explicitly_omitted:
            answer = _drop_excluded_pickup_tail(answer, explicitly_omitted)
        problem = _draft_defect(answer, omit, clocks, required, one, question,
                                limited_audience, pickup, inquiry_recipient, rule, source_text)
        if problem is None:
            return answer
        instruction += " " + problem
    return "这次没能按你的条件写出成稿。"
