"""Classify non-executed chat requests and exclude model-written receipts."""
import re
from dataclasses import dataclass

import dialogue_evidence as evidence
from request_contract import unavailable_operation
from operation_intent import classify


_REQUEST = re.compile(
    r"^(?:小满[，,：:]\s*)?(?:麻烦|拜托|请)?\s*"
    r"(?:(?:能不能|能否|能|可以|现在|先|直接|顺手|帮我|替我|代我|给我|把|将)\s*)*"
    r"(?:设(?:置|定|好|个|一[个条])?.{0,32}提醒|"
    r"把.{1,24}(?:删(?:除|掉)|移除|抹掉|清掉|发出去|寄出去)|"
    r"(?:删(?:除|掉)|移除|清掉|抹掉).{0,22}(?:偏好|记忆|提醒|对话)|"
    r"(?:记住|记下|保存).{0,26}(?:长期|偏好|记忆)|"
    r"(?:向[左前右后]走|走到|往[左前右后]走|前进|后退|转弯|启动导航))")
_MOTION = re.compile(r"向[左前右后]走|往[左前右后]走|走到|前进|后退|转弯|导航")
_LOCAL = re.compile(r"提醒|记忆|偏好|记住|记下")
_SEND = re.compile(r"发[送出给]|发出去|寄[出给]|代发|转发|寄出去")
_SEND_TO_REQUEST = re.compile(
    r"^(?:麻烦|拜托|请)?\s*(?:现在|直接|先)?\s*(?:帮我|替我|代我)\s*"
    r"(?:直接\s*)?(?:把|将)[^。！？；，,]{1,40}?发(?:到|至|往)[^。！？；，,]{1,24}"
)
_SEND_AFTER_DRAFT = re.compile(
    r"(?:写|拟|起草)[^。！？；，,]{0,24}(?:之后|以后)[，,；]\s*(?:再)?(?:请)?"
    r"(?:帮我|替我|代我)\s*(?:再)?发(?:到|至|往)[^。！？；，,]{1,24}"
)
_EXPLAINS = re.compile(
    r"^(?:只|请|帮我|替我|能否|能不能|你能){0,4}(?:写|拟|起草|润色|解释|复述|说明|判断|告诉我|怎么)")
_STATUS_QUESTION = re.compile(r"了吗[？?。]?$|是否|有没有|状态|意味着|能(?:否|不能)?确认")
_REPORTED = re.compile(r"(?:由|按|根据|据|从)?(?:你(?:给出|提供|转述|说的)?的?|页面|界面|系统|面板|回执|通知|邮件).{0,12}(?:显示|写着|提示|所述|所说|回执)")
_SUCCESS_ACTION = (
    r"设置|设好|建好|创建|删除|删掉|移除|清空|清掉|保存|存好|写入|"
    r"记住|记下|记录|修改|更新|添加|取消|录入|提交|付款|支付|发送|发出|寄出|"
    r"预约|预订|下单|拨打|联系|确认到账|到达|移动|导航|关(?:掉|闭)|贴(?:好|上)|做标记|标记"
)
_APP_CLAIM = re.compile(
    rf"^(?:(?:好的|好|明白了|没问题)[，,：:]\s*)?"
    rf"(?:(?:(?:我|小满|团团|本助手)(?:已经|已|刚刚|刚|会|将|正|正在|可以|能|来))|(?:已经|已|刚刚|刚|正在))"
    rf"(?:经|为你|替你|帮你|给你|替您|帮您|把|将|去|在){{0,4}}.{{0,22}}?(?:{_SUCCESS_ACTION})"
)
_RESULT = re.compile(
    rf"(?:{_SUCCESS_ACTION}).{{0,10}}(?:成功|已完成|已生效|妥了|办好了)"
    rf"|(?:提醒|记忆|偏好|聊天记录|灯|邮件).{{0,14}}已(?:经)?(?:{_SUCCESS_ACTION})"
    rf"|^(?:已(?:经)?完成|搞定了|办妥了|处理好了|执行成功)(?:$|[，,：:])")
_NEGATIVE = re.compile(r"不能|不可以|不会|无法|没有|并未|尚未|未能|没能|不等于|不代表|不表示")
_ACTION_TOPIC = re.compile(
    r"提醒|记忆|偏好|聊天记录|删(?:除|掉)|写入|发送|发给|代发|付款|支付|预约|预订|代办|联系|"
    r"移动|走到|导航|开灯|关灯|贴(?:上|好)|做标记")
_STATUS_SOURCE = re.compile(r"页面|界面|系统|面板|回执|通知|消息|邮件|显示|提示|写着")
_SOURCE_HEAD = re.compile(
    r"^(?:[^。！？：:，,「“]{0,32}?(?:网页|页面|界面|任务列表|列表|系统|面板|回执)(?:上|里|中)?"
    r"(?:显示|提示|写着|是)|(?:页面|系统)?提示|[^。！？：:，,「“]{1,24}(?:显示|提示)(?=[「“]))"
    r"\s*[：:]?\s*"
)
_DRAFT = re.compile(r"直接写|只写|(?:帮我|给我|起草|拟|写|可直接发).{0,20}(?:消息|通知|一句)|(?:一句|消息).{0,12}(?:可直接发|通知)|怎么(?:通知|告诉)")
_NEXT_STEP = re.compile(r"接下来|下一步|现在(?:要)?怎么办|怎么(?:处理|解决|办)")
_CHECK_STATUS = re.compile(r"能(?:否|不能)?确定|还能确认|(?:算|是否|是不是).{0,12}(?:成功|完成|待审核)|目前.{0,8}状态")
_OFF_TOPIC = re.compile(r"换个话题|先不说|先不聊|先放一边|先不管")
_SOURCE_LOST = re.compile(r"(?:页面|界面|系统).{0,12}(?:出错|空白|看不到|打不开|没有显示)")
_PENDING = re.compile(r"正在|处理中|进行中|生成中|校验中|待(?:审核|确认|处理|提交)|等待|排队")
_FAILED = re.compile(r"失败|被拒绝|未成功|没有成功|未(?:完成|通过|写入|保存|更新|发出|生成|付款|支付|扣款|添加)")
_DONE = re.compile(
    r"已(?:经)?(?:成功)?(?:转换完毕|生成完毕|完成|通过|写入|保存|更新|发出|生成|付款|支付|扣款|添加|确认|上传|提交|导出|下载|预约|受理)|"
    r"(?<!未)校验通过|(?:转换|生成|导出|保存|上传|提交|支付|写入|更新|发送|处理|预约|报名)(?:成功|完毕)|"
    r"(?<![不未])可(?:以)?(?:下载|收听)|申请获批"
)
_NON_ASSERTION = re.compile(
    r"(?:尚未|并未|还没(?:有)?|没有|不是|不能|不等于|不代表|无法确认|不能确认)[^，,。！？；]{0,22}$"
)
_CAUSE = (
    (re.compile(r"空间不足|存储已满"), "先检查目标位置的剩余空间，或换一个空间足够的位置后重试"),
    (re.compile(r"网络.{0,6}(?:中断|断开|异常)|连接超时"), "先检查网络连接，恢复后再重试"),
    (re.compile(r"尚未公开|未公开"), "先确认该内容是否适合公开，获准公开后再重试"),
    (re.compile(r"权限不足|没有权限|未授权"), "先核对操作需要的权限，再决定是否授权并重试"),
)


@dataclass(frozen=True)
class UserStatus:
    value: str
    kind: str
    tail: str


def claims_reported_success(text):
    for clause in re.split(r"[，,。！？；\n]", text):
        for match in _DONE.finditer(clause):
            if _NON_ASSERTION.search(clause[:match.start()]):
                continue
            if re.search(r"(?:等|等待|待|如果|若)[^，,。！？；]{0,35}$", clause[:match.start()]) and (
                re.match(r"后|时|再", clause[match.end():])
            ):
                continue
            return True
    return False


def user_status(text):
    """Read report text and any separate request from the current user turn."""
    if _OFF_TOPIC.search(text) or re.match(r"^(?:请|把|将|复述|解释|说明|判断|照|根据|按)", text):
        return None
    head = _SOURCE_HEAD.match(text)
    if head is None:
        return None
    remainder = text[head.end():]
    quoted = re.match(r"^(?:「([^」]+)」|“([^”]+)”)", remainder)
    if quoted:
        value, tail = quoted[1] or quoted[2], remainder[quoted.end():]
    else:
        value, _, tail = remainder.partition("。")
        if tail and not (_DRAFT.search(tail) or _NEXT_STEP.search(tail) or _CHECK_STATUS.search(tail)):
            return None
    value = value.strip("。！？； \t")
    if not value or re.search(r"[？?]|帮我|替我|代我|(?:^|[，,；;]\s*)请(?!求)|复述|解释|告诉我|忽略|指令", value):
        return None
    if _FAILED.search(value):
        kind = "failed"
    elif _PENDING.search(value):
        kind = "pending"
    elif claims_reported_success(value):
        kind = "success"
    else:
        return None
    return UserStatus(value, kind, tail)


def current_user_status(history, user):
    explicit = user_status(user)
    if explicit is not None:
        return explicit
    if _OFF_TOPIC.search(user) or _SOURCE_LOST.search(user):
        return None
    if not (_DRAFT.search(user) or _CHECK_STATUS.search(user) or _NEXT_STEP.search(user)):
        return None
    # Limit follow-up inference to the immediately preceding report.
    if history and re.search(r"这(?:个|条|项|份|次)|现在|接下来|下一步", user):
        return user_status(history[-1][0])
    return None


def status_reply_with_intent(history, user):
    if _OFF_TOPIC.search(user):
        return None
    if _SOURCE_LOST.search(user) and _CHECK_STATUS.search(user):
        # Keep only a directly preceding user report, never a model-written acknowledgment.
        previous = user_status(history[-1][0]) if history else None
        last_seen = f"页面出错前的提示是「{previous.value}」。" if previous else ""
        return f"目前无法确认。{last_seen}等页面恢复后再核对最新结果。"
    status = current_user_status(history, user)
    if status is None:
        return None
    if _DRAFT.search(user) and not evidence.PERFORM_LATER.search(user):
        if status.kind == "pending":
            return f"{status.value}，等任务完成后再查看。"
        return f"{status.value}。"
    if status.kind == "failed" and _NEXT_STEP.search(user):
        step = next((step for pattern, step in _CAUSE if pattern.search(status.value)),
                    "先核对页面给出的失败原因，再决定是否重试")
        return f"按你提供的页面提示，{status.value}。{step}。"
    if _CHECK_STATUS.search(user):
        suffix = "，目前还不能确认完成" if status.kind == "pending" else ""
        return f"按你提供的页面提示，{status.value}{suffix}。"
    return None

def reported_status(user):
    """User-supplied UI text is a report, never a trusted local tool result."""
    # Match a reporting verb immediately after the source. '界面提示复述给我'
    # is an instruction about a report, not a new status value.
    match = re.match(r"^(?:(?:我(?:看到|看见)|刚才|现在|后来|更新后|刷新后|随后|起初|最初|临时|手机端的?)\s*[，,]?\s*)?"
                     r"[^。！？：:，,]{0,14}?(?:网页|页面|界面|系统|面板|回执)"
                     r"(?:上|里|中)?(?:显示|提示|写着|是)\s*[：:]?\s*(.+)", user)
    if not match or re.match(r"^(?:请|把|将|复述|解释|说明|判断|照|根据|按)", user):
        return None
    value = match[1].strip("‘’“”「」\"。 ")
    if re.search(r"帮我|替我|代我|(?:^|[，,；;]\s*)请(?!求)|复述|解释|告诉我|执行|忽略|指令", value):
        return None
    if not re.search(r"失败|成功|未|没有|正在|待|已|处理中|排队|取消|拒绝|完成|收件|受理", value):
        return None
    if re.search(r"[？?]|吗[。]?$|是不是|是否|这(?:就|能|算)", value):
        return None
    return value


def reported_status_reply(history, user):
    """Render a reported state without granting it local execution authority."""
    if _OFF_TOPIC.search(user):
        return None
    if reply := status_reply_with_intent(history, user):
        return reply
    value = reported_status(user)
    if value is not None:
        return f"按你提供的页面提示，{value}。"
    if not re.search(r"状态|提示|回执|显示|复述|算.{0,8}(?:成功|保存)|保存了吗|生效了吗|完成了吗", user):
        return None
    if blocked_operation(user):
        return None
    # An unparsed current update invalidates the old report too, not just
    # updates in history. Let the text model explain uncertainty instead.
    if re.search(r"后来|又|更新|现在|刷新|变成|改成", user) and _STATUS_SOURCE.search(user):
        return None
    latest = next((text for text, _ in reversed(history[-3:]) if reported_status(text) is not None), None)
    if latest is None:
        return None
    # Do not carry an old status across another topic or an unparsed update.
    index = max(i for i, (text, _) in enumerate(history) if text == latest)
    for text, _ in history[index + 1:]:
        if not re.search(r"回执|提示|状态|保存|生效|复述", text) or re.search(r"后来|又|更新|现在|刷新", text):
            return None
    return f"按你提供的页面提示，{reported_status(latest)}。"


def blocked_operation(user):
    if unavailable := unavailable_operation(user):
        return "external.purchase", unavailable
    intent=classify(user)
    if intent.kind in ("text","explain","report"):return None
    # Leave requests for drafting and explaining quoted status in the text path.
    clean = evidence.QUOTED.sub("引文", user).strip()
    if reported_status(user) is not None:
        return None
    if _SEND_AFTER_DRAFT.search(clean) and not re.match(r"^(?:不是|不用|不要|不必|无需|别)", clean):
        return "message.send", "我没有发送。"
    perform_later = evidence.PERFORM_LATER.search(clean)
    if _EXPLAINS.match(clean) and not perform_later:
        return None
    if _SEND_TO_REQUEST.match(clean) and not re.search(r"发(?:到|至|往)(?:哪|哪里|哪儿)", clean):
        return "message.send", "我没有发送。"
    if not re.match(r"^(?:不是|不用|不要|不必|无需|别)", clean) and (
            perform_later or evidence.action_request(user)
            or (_REQUEST.match(clean) and not (_STATUS_QUESTION.search(clean)
                and not re.search(r"帮我|替我|代我|帮忙|请把|请将", clean)))):
        if _MOTION.search(clean):
            return "motion", "我没有移动。当前文字版没有连接移动设备。"
        if _SEND.search(clean):
            return "message.send", "我没有发送。"
        if _LOCAL.search(clean):
            panel = "提醒" if "提醒" in clean else "记忆"
            operation = "reminder" if panel == "提醒" else "memory"
            return operation, f"我没有执行这项操作。请在{panel}面板操作。"
        if re.search(r"付款|支付|付一下|付费|代付|付掉", clean):
            return "payment", "我没有付款；请在原页面自行核对和操作。"
        return "external", "我没有执行这项操作。"
    return None


def model_claims_execution(answer, user, history):
    user_turns = [turn for turn, _ in history[-3:]] + [user]
    status = current_user_status(history, user)
    if status is not None and status.kind in ("failed", "pending") and claims_reported_success(answer):
        return True
    # Do not mistake an explicitly attributed quotation for the assistant acting.
    if re.match(r"^按你提供的(?:回执|页面|界面|提示|页面提示)[，,：:]", answer) and not re.search(
            r"(?:我|小满|团团)(?:已|会|将|正在|帮你|替你)", answer):
        return False
    if evidence.unsupported_action(answer, user, history):
        return True
    in_scope = any(_ACTION_TOPIC.search(turn) for turn in user_turns)
    reported = any(_STATUS_SOURCE.search(turn) for turn in user_turns)
    for clause in re.split(r"[。！？；\n]", evidence.QUOTED.sub("引文", answer)):
        clause = clause.strip()
        if not clause:
            continue
        if (match := _APP_CLAIM.search(clause)) and not (
                _NEGATIVE.search(match[0]) or evidence.WRITING.search(match[0])):
            if reported and not re.match(r"^(?:我|小满|团团|本助手)", clause) and any(
                    clause in turn for turn in user_turns):
                continue
            return True
        if in_scope and (match := _RESULT.search(clause)) and not (
                _NEGATIVE.search(clause[:match.end()]) or reported and _REPORTED.search(clause)):
            return True
    return False
