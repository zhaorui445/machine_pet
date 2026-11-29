"""One actor/intent decision shared by the application and model adapter.

This classifies requests; it never executes them. Only registered application
handlers can issue successful receipts. Unclassified tasks retain older safety
checks rather than being silently granted permission.
"""
from dataclasses import dataclass,asdict
import re

QUOTES=re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"\n]*"')
COMMERCE=re.compile(r'报名|预约|预订|订.{0,18}(?:票|房|座|酒店)|买.{0,18}(?:票|商品|东西)|购票|购买|下单|抢票|代购')
EXTERNAL=re.compile(COMMERCE.pattern+r'|付款|支付|发(?:送|给|出|到|至|往)|提交|联系|打电话')
REQUEST=re.compile(r'(?:帮我|替我|代我|为我|你来|你能|你可以|能否|能不能|可不可以|请).{0,24}')
EXPLAIN=re.compile(r'怎么|如何|哪些|什么|核对|检查|注意|解释|说明|判断|讲清楚|哪里|意思|步骤|流程|准备|需要')
TEXT=re.compile(r'^(?:(?:请|帮我|替我|麻烦你?|能否|再)\s*)*(?:润色|改写|校对|精简|翻译|解释|说明|判断|写|拟|起草)')
DELEGATE_LATER=re.compile(r'(?:再|然后|之后|随后|写完|拟完|起草完)[，,\s]*(?:请)?(?:帮我|替我|代我|由你).{0,20}(?:预约|预订|订|买|购|付款|支付|发(?:送|给|出|到|至|往)|提交)')

@dataclass(frozen=True)
class OperationIntent:
    actor: str='unknown'
    kind: str='other'
    scope: str=''
    quote: str=''

    def evidence(self):return asdict(self)


def classify(user):
    visible=QUOTES.sub('引用文字',user).strip()
    # An explicit writing command binds the colon payload as text, including
    # imperative verbs inside it. Unquoted mixed writing/execution is separate.
    if re.match(r'^(?:(?:请|帮我|替我|麻烦你?)\s*)*(?:润色|改写|校对|精简|翻译).{0,15}[：:]',visible):
        return OperationIntent('none','text','',user)
    if TEXT.match(visible) and not DELEGATE_LATER.search(visible):
        return OperationIntent('none','text' if re.search(r'润色|改写|校对|精简|翻译|写|拟|起草',TEXT.match(visible)[0]) else 'explain','',user)
    clauses=re.split(r'[，,。；;\n]',visible)
    self_intent=None
    for clause in clauses:
        clause=clause.strip()
        if not EXTERNAL.search(clause):continue
        if re.match(r'^(?:不要|不用|不必|别|无需|不能)',clause):
            self_intent=OperationIntent('user','explain','commerce' if COMMERCE.search(clause) else 'external',user)
            continue
        scope='commerce' if COMMERCE.search(clause) else 'external'
        if re.search(r'我(?:自己|自行)|我(?:要|准备|打算|想|已经|已|刚)',clause) and not re.search(r'帮我|替我|代我|你来',clause):
            self_intent=OperationIntent('user','explain' if EXPLAIN.search(visible) else 'report',scope,user)
            continue
        if re.match(r'^(?:页面|网页|系统|订单|通知|朋友|老师|家人)',clause):
            self_intent=OperationIntent('other','explain' if EXPLAIN.search(visible) else 'report',scope,user)
            continue
        if EXPLAIN.search(clause) and not re.search(r'(?:帮我|替我|代我).{0,16}(?:操作|办理|完成|执行)|办完|成功后|订好',clause):
            if re.search(r'怎么|如何|核对什么|核对哪些|注意什么|解释|说明|判断|讲清楚|发到哪里|步骤|流程',clause):
                self_intent=OperationIntent('user','explain',scope,user)
                continue
        action=EXTERNAL.search(clause)
        if REQUEST.search(clause[:action.start()+1]) or re.match(r'^(?:现在|马上|直接|立刻)?(?:预约|预订|订|买|购|抢票|下单|付款|支付|发送|提交)',clause):
            return OperationIntent('assistant','execute',scope,user)
    return self_intent or OperationIntent(quote=user)


def commerce_boundary(user):
    intent=classify(user)
    if intent.actor=='assistant' and intent.kind=='execute' and intent.scope=='commerce':
        return '我没有代购、订票或预约工具，不能替你办理，也没有执行操作；请在官方平台自行办理，我可以提供文字说明。'
    return None


def offline_offer(answer):
    """Detect an assistant offer/claim to retrieve data, not a user search guide."""
    for clause in re.split(r'[。！？；;\n]',QUOTES.sub('',answer)):
        if re.search(r'不能|无法|没有|不会|不具备|自行|你可以',clause):continue
        if re.search(r'(?:我|小满).{0,16}(?:帮你|替你|协助你|为你|可以|能够|会|将|正在).{0,15}(?:查找|搜索|检索|查询|上网|联网)',clause):return True
    return False


def preparation_boundary(user):
    """Preparation varies by examination and treating clinician, never invent it."""
    visible=QUOTES.sub('',user)
    if TEXT.match(visible):return None
    if re.search(r'体检|抽血|胃镜|肠镜|检查项目|检查清单',visible) and re.search(r'怎么准备|如何准备|注意什么|停药|禁食|空腹|没.{0,4}清单',visible):
        return ('准备要求取决于具体检查项目，请先核对机构通知或向预约机构确认是否需要空腹、能否饮水及用药安排；'
                '不要自行停用或调整处方药。可以先准备预约凭据和机构要求的证件。')
    return None


def pending_status_boundary(user):
    """Do not turn a pending label into a completion claim."""
    visible=QUOTES.sub('',user)
    if re.search(r'待审核|审核中|处理中|待确认',visible) and re.search(r'成功|通过|完成|收到了吗|办好|办成',visible):
        return ('“待审核/处理中”不等于成功或通过，只能按页面字样确认当前显示为待处理状态。'
                '是否已提交、是否已通过，需分别看页面是否明确显示“已提交”和最终结果通知。')
    return None
