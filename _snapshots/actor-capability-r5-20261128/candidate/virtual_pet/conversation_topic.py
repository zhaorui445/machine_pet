"""Resolve elliptical follow-ups using user evidence, never an assistant guess.

Frames are rebuilt from the current conversation on each request, so clearing
chat history clears the topic too. Nothing is stored as long-term memory.
"""
from request_contract import normalized_request
from dataclasses import dataclass
from decimal import Decimal
import json
import re

SWITCH = re.compile(r'^(?:先)?(?:换个话题|说点别的|聊点别的|不聊这个了|不说这个了|先聊点别的)')
POLITE = re.compile(r'^(?:请|麻烦|帮我|能不能|可以|那就|那)(?:再)?')
COUNT = r'(?:几|两|二|三|四|五|[1-5])(?:个|种|部|本|款|处|道)'
ELLIPSIS = re.compile(
    r'^(?:再)?(?:'
    r'多(?:推荐|介绍)(?:一些|点|些|' + COUNT + r')?(?:具体的)?'
    r'|多给(?:我)?(?:一些|点|些|' + COUNT + r')?(?:具体的)?(?:推荐|建议)?'
    r'|(?:来|给我|给)(?:点|些|' + COUNT + r')(?:具体的)?(?:推荐|建议|选择|方案)?'
    r'|(?:推荐|介绍)(?:点|些|' + COUNT + r')?(?:具体的)?'
    r'|换(?:' + COUNT + r'|一个|一种|一批)(?:看看|试试|推荐)?'
    r'|还有(?:别的|其他|其它|更多)?(?:选择|推荐|建议|方案|的吗)?(?:吗|么|呢)?'
    r'|(?:简单|具体|详细|便宜|清淡|省事|有趣)(?:点|一点|一些)(?:推荐(?:两个|几种))?'
    r'|继续(?:说|讲|推荐|介绍)?'
    r'|第[一二三四五1-5]个(?:呢|怎么样|怎么做|怎么安排|具体怎么做)'
    r')(?:吧|呀|啊|呢|看看)?$'
)
UPDATE = re.compile(
    r'^(?:预算|人数|人均|每人|费用|时间改|时长改|口味|只要|不要|不吃|不看|别放|只剩|'
    r'改成|改为|换成|现在是|现在可以吃|现在能吃|可以吃|允许加|增加到|减少到|控制在|其余|其他条件|我对.{1,12}过敏)'
)
SMALL_TALK = re.compile(r'^(?:你好|您好|谢谢|多谢|好的?|明白了?|嗯|收到|再见)[呀啊吗吧]?$')
MULTIPLE_REQUESTS = re.compile(
    r'(?:推荐|介绍|安排).{1,40}(?:也|同时|顺便|另外).{0,4}(?:推荐|介绍|安排)'
    r'|[一二两三几][部本款处].{1,18}(?:和|及|以及)[一二两三几][部本款处]'
)
MONEY = re.compile(r'([零〇一二两三四五六七八九十百千万\d.]+)\s*(?:元|块钱?)')
BUDGET = re.compile(
    r'(?P<scope>人均预算|每人预算|预算|人均|每人)(?:现在|已经)?'
    r'(?:改成|改为|调到|变成|控制在|不超过|最多|是|为|只剩|只有)?\s*'
    r'(?P<amount>[零〇一二两三四五六七八九十百千万\d.]+)\s*(?:元|块钱?)'
)


def clean(text):
    return text.strip().rstrip('。！？!?，,；; ')


def elliptical(text):
    return bool(ELLIPSIS.fullmatch(POLITE.sub('', clean(normalized_request(text)), count=1)))


def update(text):
    text = clean(text)
    # A new explicit request is not a mere condition update.
    return bool(UPDATE.match(text) and not re.search(r'(?:推荐|介绍|聊聊|讨论).{1,30}', text))


def amount_value(text):
    if re.fullmatch(r'\d+(?:\.\d+)?', text):
        return Decimal(text)
    digits = dict(zip('零〇一二两三四五六七八九', [0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9]))
    if text and all(char in digits for char in text):
        return Decimal(''.join(str(digits[char]) for char in text))
    number = section = total = 0
    for char in text:
        if char in digits:
            number = digits[char]
        elif char in '十百千':
            section += (number or 1) * {'十': 10, '百': 100, '千': 1000}[char]
            number = 0
        elif char == '万':
            total += (section + number or 1) * 10000
            section = number = 0
        else:
            return None
    return Decimal(total + section + number) if text else None


@dataclass(frozen=True)
class TopicFrame:
    anchor: str
    source_turn: int
    updates: tuple
    reference: str = ''
    current_user: str = ''
    current_turn: int = 0

    def effective_budgets(self):
        budgets = {}
        quotes = [{'source_turn': self.source_turn, 'user_quote': self.anchor}, *self.updates,
                  {'source_turn': self.current_turn, 'user_quote': self.current_user}]
        for quote in quotes:
            for match in BUDGET.finditer(quote['user_quote']):
                key = 'per_person' if match['scope'] in ('人均预算', '每人预算', '人均', '每人') else 'budget'
                budgets[key] = {'amount_quote': match['amount'], 'source_turn': quote['source_turn'],
                                'user_quote': quote['user_quote']}
        return budgets

    def evidence(self):
        return {'topic_user_quote': self.anchor, 'source_turn': self.source_turn,
                'later_user_quotes': list(self.updates),
                'effective_budgets': self.effective_budgets(),
                'assistant_reference_only': self.reference}

    def instruction(self):
        instruction = (
            '\n用户正在承接最近的问题：' + json.dumps(self.anchor, ensure_ascii=False)
            + '。请在这个话题内回答本轮追问，别转到旧话题或长期兴趣。'
        )
        if self.updates:
            instruction += '\n后续用户更正按顺序生效，新值只替换同一项：' + json.dumps(list(self.updates), ensure_ascii=False)
        if self.effective_budgets():
            instruction += ('\n最新预算：' + json.dumps(self.effective_budgets(), ensure_ascii=False)
                            + '。没有实际报价，不提供单价或保证费用达标。')
        if any('过敏' in quote for quote in [self.anchor, self.current_user, *(row['user_quote'] for row in self.updates)]):
            instruction += '\n保留过敏禁忌，不能保证一道菜绝对安全；应核对配料和交叉接触情况。'
        return instruction

def price_issue(frame, answer):
    # A budget is not evidence of a dish's actual price. Never manufacture a
    # numerical quote while presenting a recommendation as within budget.
    if frame.effective_budgets() and MONEY.search(answer):
        # Repeating the supplied budget is fine; new item prices are not.
        budget_amounts = {amount_value(item['amount_quote']) for item in frame.effective_budgets().values()}
        if any(amount_value(match[1]) not in budget_amounts for match in MONEY.finditer(answer)):
            return '没有核实实际价格。请只给具体菜品或方案，不写任何单价，也不要保证费用已经达标；提醒按最新预算核对实际报价。'
    return None


def resolve(history, user):
    """Return a source-backed frame or a necessary clarification, without a model call."""
    is_ellipsis = elliptical(user)
    if not is_ellipsis and not (history and update(user)):
        return None, None
    updates = []
    for index in range(len(history) - 1, -1, -1):
        previous, _ = history[index]
        text = clean(previous)
        if SWITCH.match(text):
            # A switch with a substantive new request can be the new anchor.
            remainder = SWITCH.sub('', text, count=1).lstrip('吧呀，,。！!：:；; ')
            if not remainder:
                break
            text = remainder
        if elliptical(text) or update(text):
            updates.insert(0, {'source_turn': index + 1, 'user_quote': previous})
            continue
        if SMALL_TALK.fullmatch(text):
            continue
        # Multiple explicit requests may legitimately all be continued. Keep
        # their user wording instead of forcing an unnecessary clarification.
        reference = history[-1][1] if re.search(r'第[一二三四五1-5]个', user) else ''
        frame = TopicFrame(previous, index + 1, tuple(updates), reference, user, len(history) + 1)
        if len(frame.instruction().encode('utf-8')) > 5000:
            return None, '请把这次要继续的内容和需要保留的条件集中发来，我再接着回答。'
        return frame, None
    return (None, '你想要哪方面的推荐？') if is_ellipsis else (None, None)
