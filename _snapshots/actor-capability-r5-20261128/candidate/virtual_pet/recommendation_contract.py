"""User-only condition ledger and closed-recipe output validation.

This checks declared recipes, not restaurant food, medical suitability, or
arbitrary model text. Unknown structured constraints are never silently dropped.
"""
from dataclasses import dataclass, field
import re
from conversation_topic import amount_value, BUDGET, elliptical

NEGATIVE = r'不(?:能|要|想)?吃|不(?:能|要)?(?:放|加|用|含)|别(?:放|加|用)|不要|禁用|避开|排除|不碰'
POSITIVE = r'可以(?:吃|加|放|用)|允许(?:吃|加|放|用)|恢复(?:吃|加|放|用)'
CHANGE = re.compile(NEGATIVE+'|'+POSITIVE+r'|过敏|禁项|限制|预算|人均|元|其余|仍然|还是|改为|改成|换成|改吃')
LIGHT_PREFERENCE = re.compile(r'^(?:比较|尽量|稍微)?清淡(?:一点|一些|些|点)?$')


@dataclass
class Ledger:
    topic: str
    quotes: list
    forbidden: set = field(default_factory=set)
    allergens: set = field(default_factory=set)
    budget: dict = field(default_factory=dict)
    required: set = field(default_factory=set)
    preference: str = ''
    available: set | None = None
    events: list = field(default_factory=list)
    error: str = ''

    def evidence(self):
        return {'topic':self.topic, 'user_quotes':self.quotes,
                'forbidden':sorted(self.forbidden), 'allergens':sorted(self.allergens),
                'budgets':self.budget, 'required':sorted(self.required),
                'preference':self.preference,'available':sorted(self.available) if self.available is not None else None,'events':self.events}


def context(history, user, domain, is_share):
    """Recover the nearest task; updates are not new anchors.

    Assistant text is never a source of facts. An unrelated user utterance forms
    a boundary. Recency alone does not imply the same subject.
    """
    current = domain(user)
    if not current and not elliptical(user):
        return None, [], None
    quotes = [user]
    topic = current
    for prior, _ in reversed(history):
        if is_share(prior) or re.search(r'为什么|怎么回事|帮我.{0,10}(?:改写|润色)|换个话题|聊点别的', prior):
            break
        found = domain(prior)
        if found:
            if topic and found != topic:
                quotes=[user]
                break
            topic = found
            quotes.insert(0, prior)
            # A standalone current request starts a new task. A short request
            # with an explicit domain can still carry preceding updates.
            break
        if CHANGE.search(prior) or elliptical(prior):
            quotes.insert(0, prior)
            continue
        if re.fullmatch(r'好[的吧]?|谢谢|明白了?|嗯',prior.strip().rstrip('。！!')):
            continue
        break
    if not topic and elliptical(user):
        return None, [], '你想要哪方面的推荐？'
    if current and quotes and any(domain(q) not in (None,current) for q in quotes):
        quotes=[user]
    return topic, quotes, None


def food_items(text, aliases):
    """Resolve explicit list items, retaining literal unfamiliar ingredient names."""
    text=re.sub(r'^(?:我|我们|现在|还是|仍然|仍|也|都|任何|一切|含有|含)', '', text.strip())
    text=re.sub(r'(?:的限制|的禁项|的东西|成分|制成的食物|了|吧|哦|呀|呢|即可|就行)$','',text)
    result=set()
    for item in re.split(r'以及|还有|或者|和|及|、|与',text):
        item=item.strip()
        # Long descriptions must not be falsely treated as known ingredient IDs.
        if not item or len(item)>12 or re.search(r'推荐|预算|分钟|必须|只|[？?]|不是|别的',item):
            return None
        exact={key for key,names in aliases.items() if item in names}
        if exact:
            result.update(exact)
        elif re.fullmatch(r'[\u3400-\u9fff]{1,8}',item):
            result.add(item)
        else:
            return None
    return result or None


def build_ledger(topic, quotes, aliases):
    ledger=Ledger(topic,quotes)
    def record(action, items, turn, quote, clause):
        before=set(ledger.forbidden)
        if action=='exclude': ledger.forbidden.update(items)
        elif action=='allergy':
            ledger.allergens.update(items);ledger.forbidden.update(items)
        else: ledger.forbidden.difference_update(items-ledger.allergens)
        ledger.events.append({'action':action,'items':sorted(items),'turn':turn,
            'user_quote':quote,'clause':clause,'before':sorted(before),
            'after':sorted(ledger.forbidden),'unchanged':sorted(before & ledger.forbidden)})
    for turn,quote in enumerate(quotes,1):
        for clause in re.split(r'[，,。；;\n]|但是|不过|可是|但',quote):
            clause=clause.strip()
            if not clause: continue
            # These describe the closed inventory, not ingredient names.
            if re.fullmatch(r'(?:不要|不能|不允许|不)(?:再)?(?:增加|加|添加|买)(?:任何|其他|别的|额外)(?:配料|食材|东西)',clause):
                continue
            stock=re.search(r'(?:家里|手头|现有食材|食材)?(?:只剩|只有)(.+)',clause)
            if stock:
                items=food_items(stock[1],aliases)
                if items:
                    ledger.available=items
                    ledger.events.append({'action':'available','items':sorted(items),'turn':turn,'user_quote':quote,'clause':clause})
                else:ledger.error='已收到食材限制，但还不能准确拆分其中的名称和数量；请明确列出可用食材名称。'
            wanted=re.search(r'(?<!不)(?:只吃|只要|想吃|想用|必须有|改吃)(.+)',clause)
            if wanted:
                preference = LIGHT_PREFERENCE.fullmatch(wanted[1].strip())
                foods=food_items(wanted[1],aliases)
                if preference:
                    ledger.preference='light'
                elif wanted[1] in ('面','汤面','粥','米饭','饭'):
                    ledger.preference={'汤面':'面','米饭':'饭'}.get(wanted[1],wanted[1])
                elif foods:
                    before=set(ledger.required);ledger.required=foods
                    ledger.events.append({'action':'require','items':sorted(foods),
                        'before':sorted(before),'after':sorted(foods),'turn':turn,
                        'user_quote':quote,'clause':clause,'unchanged':sorted(before & foods)})
                else:ledger.error='这项必选食材条件还不能准确解析，请明确列出必须使用的食材。'
            # Only parse explicit ingredient "无X", not words like "无需".
            if clause.startswith('无') and not clause.startswith(('无需','无须','无所谓','无法')) and food_items(clause[1:],aliases):
                record('exclude',food_items(clause[1:],aliases),turn,quote,clause)
                continue
            if re.search(r'不是不|并非不|不一定|不再不',clause):
                ledger.error='这句话的禁用范围还不明确，请直接说明哪些可以用、哪些不能用。'
                continue
            if re.search(r'吃素|素食|素菜|纯素',clause):
                record('exclude',{'肉','海鲜','鸡蛋','奶'},turn,quote,clause)
            allergy=re.search(r'对(.+?)(?:严重)?过敏',clause) or re.fullmatch(r'(.+?)(?:严重)?过敏',clause)
            if allergy and not re.search(r'不过敏|没有过敏|无过敏|并非过敏',clause):
                items=food_items(allergy[1],aliases)
                if items: record('allergy',items,turn,quote,clause)
                else: ledger.error='过敏对象还不明确，请说出具体食材名称。'
                continue
            # Read signed events in utterance order, including postfix negation.
            matched=False
            for match in re.finditer(r'(?P<sign>'+NEGATIVE+'|'+POSITIVE+r')(?P<items>.*?)(?='+NEGATIVE+'|'+POSITIVE+r'|$)',clause):
                if not match['items'].strip().strip('了吧呢哦'):
                    continue
                items=food_items(match['items'].rstrip('也而'),aliases)
                if items:
                    action='allow' if re.fullmatch(POSITIVE,match['sign']) else 'exclude'
                    record(action,items,turn,quote,clause);matched=True
                elif topic in ('meal','fruit') and not re.search(r'价格|预算|重复|推荐|之前|原来|回答|格式',match['items']):
                    ledger.error='还有一项限制无法准确解释，请用“不能用＋具体食材”说明该限制。'
            if not matched:
                suffix=re.fullmatch(r'(.+?)(?:现在|仍然|还是|仍|也|继续|都)*(?P<sign>不吃|不能用|别加|禁用|可以了|可以吃了?|允许了)[了吧呢哦]*',clause)
                if suffix:
                    items=food_items(suffix[1],aliases)
                    if items:record('allow' if '可以' in suffix['sign'] or '允许' in suffix['sign'] else 'exclude',items,turn,quote,clause)
            cancel=re.fullmatch(r'(?:只)?(?:取消|解除)(.+?)(?:的)?(?:限制|禁项)',clause)
            if cancel:
                items=food_items(cancel[1].removesuffix('的'),aliases)
                if items:record('allow',items,turn,quote,clause)
        for match in BUDGET.finditer(quote):
            scope='per_person' if '人' in match['scope'] else 'budget'
            value=amount_value(match['amount'])
            if value is not None:ledger.budget[scope]={'value':str(value),'source_quote':quote,'turn':turn}
        if not BUDGET.search(quote) and (change:=re.search(r'(?:改成|改为|调整到|只剩|增加到|减少到)([零〇一二两三四五六七八九十百千万\d.]+)元',quote)):
            if len(ledger.budget)==1:
                scope=next(iter(ledger.budget));value=amount_value(change[1])
                if value is not None:ledger.budget[scope]={'value':str(value),'source_quote':quote,'turn':turn}
            else:ledger.error='这次金额调整指总预算还是人均预算？'
    return ledger


def check_options(ledger, selected, answer, aliases, rule=None):
    """Check actual structured selections and their rendered answer before delivery."""
    issues=[]
    for option in selected:
        ingredients=set(option.ingredients)
        if ingredients & ledger.forbidden:issues.append('forbidden_ingredient')
        if ledger.available is not None and not ingredients <= ledger.available:issues.append('unavailable_ingredient')
        if ledger.required and not ledger.required <= ingredients:issues.append('required_ingredient_missing')
        # Covers literal unfamiliar exclusions in the closed recipe description.
        for item in ledger.forbidden:
            names=aliases.get(item,(item,))
            if any(name in option.name+' '+option.detail for name in names):
                issues.append('forbidden_in_recipe')
        if option.name not in answer:issues.append('selected_item_missing')
    if ledger.allergens and not ('交叉接触' in answer and '不能' in answer):issues.append('allergy_caution_missing')
    if rule and not rule.accepts(answer):issues.append('format_mismatch')
    return sorted(set(issues))
