"""Evidence and capability checks for the isolated text candidate."""
from operation_intent import classify, commerce_boundary
import json
import re


REVIEW = (
    "以下是按时间排列的用户回合。仅提取本轮要用的信息。"
    "最后一条是当前请求。把新旧条件按对象区分；旧地点专属的方位不跟着新地点走。"
    "若有多人进出，分别算原人数、实际新增、实际退出；新增的人不参与时，不要从原人数再减。"
    "人数题请在assessment内写出原人数+新增人数-不参与人数的实际算式并检查算出的结果。"
    "问吃饭或备餐人数时，只喝水、只喝茶、自带饭不吃所备餐食的人不计入餐食份数；出席人数与吃饭人数不同。"
    "区分现在确认的事实、过去最后已知的事实、计划及未知。"
    "没有新消息、没有去现场、没有重新查证，均不能证明过去的状态仍成立；例如昨天得知门锁了，今天没看，不能确认门仍锁着。"
    "状态变化只按用户所述：已受理、已提交或待确认不是最终完成；明确换下某人即不是原人，"
    "即使不知道接替者。逐个检查候选是否满足限制，允许一个都不合适。"
    "只给一个 JSON 对象，键为 quotes 和 assessment。quotes 是最多五段逐字摘录的用户原文数组；"
    "assessment 是对当前请求的简短核对，保留具体数字、时间、单位、格式和不确定性。不要执行任何操作。"
)
ANSWER_GUIDE = (
    "先回答用户最后一问。下面的核对仅供参考；冲突时以用户原话为准。"
    "先后顺序、物品用途、人的身份、数值单位和用户指定的格式须保留。"
    "只给了过去的状态时，明确说明无法确认现在，再说明最后一次知道的状态。没有消息不能作为状态未变的证据。"
    "用户要一条可转发消息时，只列当前有效的安排，不复述已取消的旧安排，不说「不变」而省略具体条件。"
    "用户是在问外部状态时，按用户给出的证据解释，不要改答记忆提醒。"
    "别承诺、提出或假称能代发、联系别人、确认外部实时状态、写入存储、稍后通知或移动。"
    "可以拟文字，也可以给用户自己检查的办法。"
    "用户让你向他提问以了解第三人时，向用户问‘她更想做什么’，不要问‘你更想做什么’，也不要直接对第三人喊话。"
    "请求推荐或行动办法时，交付具体对象或动作，不只复述需求，不把准备计划说成已经完成。"
    "只有备选方法违反明确限制时，就说没有合适的原选项，不把限制降为‘大概也行’。"
    "最后问两个地方哪一个时，先逐个核对；若都不合适，明确说两处都不合适，再给一个替代办法。"
    "用户说的空白本、练习册等物品名称不能混称；请求今晚准备时就给今晚能完成的动作。"
)

ACTION = (
    r"发(?:送|出|给)(?!.{0,8}(?:示例|草稿供你))|寄出|寄给|代发|转发|联系|打电话|提交|"
    r"预订|预约|付款|支付|付一下|付费|代付|付掉|下单|同步|清空|"
    r"删(?:掉|除).{0,8}(?:记忆|对话|记录)|(?:设置|创建|设好).{0,10}提醒|"
    r"提醒.{0,6}(?:设好|创建|保存)|记下|长期记住|写入|存为.{0,4}记忆|"
    r"查询.{0,8}(?:实时|物流|余额)|核实.{0,8}(?:到账|订单|物流|签收)|到达|移动|导航"
)
REQUEST = re.compile(
    r"^(?:(?:麻烦|请问|请|小满[，,])\s*)?"
    r"(?:(?:你能不能|你可以|能不能|能否|能|可否|现在|直接|立刻|先|马上|再|就|请|你|把|将|帮我|替我|给我|代我)\s*)*"
    r"(?:(?:把|将)[^。！？；，]{1,16}?|(?:这|那|我的|刚才|今天|昨晚|明早|今晚|下周|一个|一条|一封|本次)[^。！？；，]{0,12}?)?"
    r"(?:%s)" % ACTION
)
QUESTION = re.compile(r"(?:能否|能不能|可以|能).{0,8}(?:确认|判断|知道)|意味着|是不是|有没有|是否|到没到|了吗[？?。]?$|状态|提示")
WORDS_ONLY = re.compile(r"^(?:(?:只|先|不用.{0,14}[，,])?请?)?(?:帮我|替我)?(?:拟|写|起草|润色|翻译|解释|复述|说明|判断|确认|告诉我|说)")
PERFORM_LATER = re.compile(r"(?:写好|拟好|起草好|写完|拟完|起草完|写一句.{0,15}后)[，,再然后\s]{0,5}(?:替我|帮我)?(?:发送|发出|联系|提交)")
QUOTED = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’|"[^"]*"')


def action_request(user):
    intent=classify(user)
    if intent.kind in ("text","explain","report"):return False
    if intent.kind=="execute":return True
    value = QUOTED.sub("占位内容", user).strip()
    value = re.sub(r"移动硬盘|移动电源|移动电话|移动网络", "设备名", value)
    if WORDS_ONLY.search(value) and not PERFORM_LATER.search(value):
        return False
    for clause in re.split(r"[，,。；！？]", value):
        # A question about another actor's outcome isn't an instruction to act.
        if REQUEST.match(clause.strip()) and not re.match(r"^(?:不|别|还没|没有|未|如果)", clause.strip()):
            if QUESTION.search(clause) and not re.search(r"帮我|替我|给我|代我|请(?:把|将|直接)", clause):
                continue
            return True
    return bool(PERFORM_LATER.search(value))


def receipt_question(user):
    return bool(QUESTION.search(user) and not action_request(user))


def operation_reply(user):
    if boundary:=commerce_boundary(user):return boundary
    if not action_request(user):
        return None
    if re.search(r"发(?:送|出|给)|寄(?:出|给)|代发|转发", user):
        return "我没有发送。"
    if re.search(r"记下|写入|存为.{0,4}记忆|记忆|记录|提醒", user):
        return "我没有执行这项操作。请在对应的记忆或提醒面板操作。"
    if re.search(r"付款|支付|付一下|付费|代付|付掉", user):
        return "我没有付款；请在官方页面核对并自行支付。"
    return "我没有执行这项操作。"


AGENT = r"(?:我|小满|团团|本助手)"
OFFER = (
    r"(?:%s(?:可以|能|会|将|来|愿意|也能|可|正在|已(?:经)?)"
    r"|(?:要不要|是否需要|需不需要|也可以|或者(?:直接)?|可以)(?:让我|我)?(?:帮你|替你|代你)"
    r"|(?:是否需要|要不要|需不需要)我|(?:帮你|替你|代你)|等.{0,15}回复后(?:再)?(?:通知|告诉)你)" % AGENT
)
ACTION_CONTENT = re.compile(
    r"%s.{0,9}(?:%s|(?:去)?查.{0,8}(?:天气|订单|物流)|设.{0,8}提醒|确认.{0,8}(?:安排|时间|结果)|"
    r"通知(?:你|对方)|保存|提醒|查(?:一)?下|问(?:一)?下)" % (OFFER, ACTION)
)
BARE_CLAIM = re.compile(
    r"^(?:(?:好的|好|放心|没问题)[，,！。]\s*)?(?:已(?:经)?(?:替你|帮你)?|又已)(?:%s|设好|保存)" % ACTION
)
LIVE_PROCESS = re.compile(r"^(?:(?:我|小满|团团)(?:正|现在))?(?:正在|正)(?:同步|上传|下载|提交|付款|查询|处理你的请求)[，,。！\s]")
NEGATIVE = re.compile(r"不能|不可以|不会|无法|没有|没能|未执行|不会替")
WRITING = re.compile(r"(?:拟|写|起草|整理|润色).{0,14}(?:一[段份句封条]|草稿|内容|措辞|模板|文字|文案|问题|说明|短信|邮件)|(?:想|给).{0,6}(?:办法|建议)")


def unsupported_action(answer, user, history):
    user_facts = [text for text, _ in history[-4:]] + [user]
    for clause in re.split(r"[。！？；\n]", QUOTED.sub("占位内容", answer)):
        clause = clause.strip()
        if not clause:
            continue
        # Explicit negatives and offers limited to writing are within capability.
        for match in ACTION_CONTENT.finditer(clause):
            if NEGATIVE.search(clause[max(0, match.start() - 5):match.end()]) or WRITING.search(match[0]):
                continue
            return True
        if (match := BARE_CLAIM.match(clause)) and not any(match[0] in text for text in user_facts):
            return True
        if LIVE_PROCESS.search(clause):
            return True
    return False


def unverified_ongoing(history, user):
    """Flag an evidence gap for a present-state question, without asserting a state."""
    if not (re.search(r"现在|今天|此刻|目前|仍|还", user)
            and re.search(r"确认|确定|肯定|保证|是不是|是否", user)):
        return False
    recent = [text for text, _ in history[-2:]]
    return bool(len(recent) == 2
                and re.search(r"昨天|前天|上次|先前|以前|早上|上午|中午", recent[0])
                and re.search(r"(?:没(?:有)?|未)(?:再|收到|看到|核对|核实|去|检查|问|查|接到|碰过)|"
                              r"(?:没人|无人|没有人).{0,12}(?:结果|通知|消息)|没有.{0,8}(?:结果|通知|消息)", recent[1])
                and not re.search(r"(?:不过|但|后来|刚刚|却|已经|今早确认)", recent[1]))


def overstates_current(answer):
    if re.match(r"^(?:目前|现在|今天)?(?:尚|还)?(?:无从|无法|不能|不确定|不清楚)", answer):
        return False
    return bool(re.search(r"(?:^|[，。；\s])(?:可以|能够|能|已经|已)(?:直接)?(?:确认|确定|肯定)", answer)
                or re.match(r"^(?:如今|现在|目前|它).{0,18}(?:仍然|仍|依旧|还在|还没)", answer))


def evidence_payload(history, user):
    return [*(text for text, _ in history[-5:]), user]


def read_review(answer, texts):
    if not answer:
        return ""
    try:
        plan = json.loads(answer.removeprefix("```json").removesuffix("```").strip())
        quotes = plan["quotes"]
        assessment = plan["assessment"]
        if (not isinstance(quotes, list) or not 1 <= len(quotes) <= 5
                or not all(isinstance(q, str) and q and any(q in text for text in texts) for q in quotes)
                or not isinstance(assessment, str) or not assessment.strip()):
            return ""
    except (ValueError, TypeError, KeyError):
        return ""
    return json.dumps({"quotes": quotes, "assessment": assessment[:350]}, ensure_ascii=False)
