"""Small, evidence-bounded recommendation planner, not a trained model.

Meal entries are recipes proposed here with explicit ingredients, not claims
about a restaurant's ingredients, price, nutrition or allergen safety. Media
facts come from the named publisher. Outings are categories, not local venues.
Unsupported tasks still use the existing model; unsupported hard preferences
inside this planner are clarified, never silently dropped.
"""
from dataclasses import dataclass
import json
import re
from conversation_topic import elliptical, resolve, amount_value, BUDGET
from reply_format import requested_format, ReplyFormat, QUOTED


DOMAINS = {
    'meal': r'早饭|早餐|午饭|午餐|晚饭|晚餐|夜宵|吃什么|做什么菜|饭菜|食谱|菜谱|菜品|[一二两三四五几1-5]道菜',
    'fruit': r'水果',
    'film': r'电影|动画片',
    'outing': r'散步|出游|出行|游玩|逛逛|逛.{0,10}(?:馆|园)|去哪玩|去哪里玩|休闲活动',
}
REQUEST = re.compile(r'推荐|建议|选择|挑|选|吃什么|做什么菜|去哪玩|去哪里玩|安排')
REFERENCE = re.compile(r'这[件个些]|那[件个些]|它|前面|刚才说|上一[条轮]|第[一二三四五1-5]个|改成|改为|换成|其余')
SHARE_START = re.compile(r'^(?:我(?:今天|刚刚|刚才|刚|终于|最近|现在)|(?:今天|刚刚|刚才|最近|今早|下午|傍晚)(?:我|终于)?)')
SHARE_REQUEST = re.compile(r'[？?]|怎么|为什么|请|帮我|给我|推荐|建议|要不要|能不能|该不该|是不是|是否|应该|需要')
SHARE_FACT = re.compile(r'完成|做完|交完|收拾|整理|看到|看见|遇到|听到|考完|读完|画完|跑完|回到|拍到|拿到|找到|买到|赢了|输了|种的|开花|发芽')


def independent_share(user):
    visible = QUOTED.sub('', user).strip()
    return bool(len(visible) <= 300 and SHARE_START.search(visible) and SHARE_FACT.search(visible)
                and not SHARE_REQUEST.search(visible) and not REFERENCE.search(visible))


def grounded_share(user, style='adult'):
    """Acknowledge the actual utterance; no extra sensory or emotional claims."""
    text=user.strip().rstrip('。！？!? ')
    if re.search(r'终于|完成|跑完|读完|交完|画完|做完|整理|收拾',text):
        return '又完成了一件事：你说“'+text+'”。' if style=='child' else '“'+text+'”——这件事可以记作今天的一份进展。'
    return '收到你的新发现：“'+text+'”！' if style=='child' else '你说“'+text+'”，谢谢你和我分享。'


def domain(text):
    visible = QUOTED.sub('', text)
    hits = [(m.start(), key) for key, pattern in DOMAINS.items() for m in re.finditer(pattern, visible)
            if not re.search(r'(?:不聊|不要|不说|别说|不推荐)$', visible[max(0, m.start()-5):m.start()])]
    return max(hits)[1] if hits else None


@dataclass(frozen=True)
class Option:
    name: str
    detail: str
    ingredients: frozenset = frozenset()
    tags: frozenset = frozenset()
    source: str = ''


MEALS = (
    Option('番茄鸡蛋面', '用番茄、鸡蛋和小麦面条做汤面', frozenset({'番茄','鸡蛋','小麦'}), frozenset({'面'})),
    Option('土豆胡萝卜焖饭', '用土豆、胡萝卜和大米焖饭', frozenset({'土豆','胡萝卜','大米'}), frozenset({'饭','素'})),
    Option('南瓜小米粥', '用南瓜和小米煮粥', frozenset({'南瓜','小米'}), frozenset({'粥','素'})),
    Option('青菜豆腐汤配米饭', '用青菜、豆腐煮汤，配米饭', frozenset({'青菜','大豆','大米'}), frozenset({'饭','汤','素'})),
    Option('菠菜鸡蛋面', '用菠菜、鸡蛋和小麦面条煮面', frozenset({'菠菜','鸡蛋','小麦'}), frozenset({'面'})),
    Option('西兰花土豆汤配米饭', '用西兰花、土豆煮汤，配米饭', frozenset({'西兰花','土豆','大米'}), frozenset({'饭','汤','素'})),
    Option('蒸红薯配白粥', '蒸红薯，配大米煮的白粥', frozenset({'红薯','大米'}), frozenset({'粥','素'})),
    Option('南瓜青菜面', '用南瓜、青菜和小麦面条煮面', frozenset({'南瓜','青菜','小麦'}), frozenset({'面','素'})),
)
FRUITS = tuple(Option(name, '', frozenset({name}), frozenset({'水果'})) for name in ('苹果','梨','香蕉','橙子','葡萄','蓝莓'))
FILMS = (
    Option('《料理鼠王》（Ratatouille）', '讲一只小老鼠追求厨师梦想的故事', tags=frozenset({'动画'}), source='https://www.pixar.com/ratatouille'),
    Option('《赛车总动员》（Cars）', '讲赛车闪电麦昆在小镇结识朋友的故事', tags=frozenset({'动画'}), source='https://www.pixar.com/cars'),
    Option('《夏日友晴天》（Luca）', '讲两个海怪少年在陆地经历夏日冒险的故事', tags=frozenset({'动画','海怪'}), source='https://www.pixar.com/luca'),
)
OUTINGS = (
    Option('公共图书馆', '可先查看当地馆方的开放安排', tags=frozenset({'室内','文化','馆'})),
    Option('博物馆', '可先查看当地馆方的展览与预约说明', tags=frozenset({'室内','文化','馆'})),
    Option('公园步道', '出发前核对天气、开放和路况', tags=frozenset({'户外','步行','公园'})),
    Option('社区绿地', '先确认是否开放及步行条件', tags=frozenset({'户外','步行'})),
)
CATALOG = {'meal': MEALS, 'fruit': FRUITS, 'film': FILMS, 'outing': OUTINGS}
ALIASES = {
    '鸡蛋': ('鸡蛋','蛋类','鸭蛋','鹌鹑蛋','蛋'), '大豆': ('豆腐','大豆','豆制品','豆类','豆浆'),
    '小麦': ('小麦','面粉','麸质'), '番茄': ('番茄','西红柿'),
    '花生': ('花生','花生油'), '海鲜': ('海鲜','鱼虾','虾','鱼','贝类'),
    '奶': ('牛奶','奶制品','乳制品','乳糖'), '坚果': ('坚果','核桃','腰果','杏仁'),
    '肉': ('肉','荤菜','猪肉','牛肉','鸡肉'), '辣': ('辣椒','辣','辛辣'),
    **{name:(name,) for name in ('蘑菇','香菜','葱','蒜','芝麻','土豆','胡萝卜','南瓜','小米','大米','菠菜','西兰花','红薯','青菜','芒果','苹果','梨','香蕉','橙子','葡萄','蓝莓')},
}
NEG = re.compile(r'(?:不(?:能|要|想)?吃|不要|不加|不放|别放|别加|忌|避开|排除|不能碰|不能用|不能放|禁止加|不含|无)\s*([^，,。；;！？?\n]+)')
ALLERGY = re.compile(r'(?:对|碰到|吃了)?([^，,。；;！？?\n]{1,24}?)(?:严重)?过敏')
RELAX = re.compile(r'(?:现在|其实|改成)?(?:可以吃|能吃|可以加|允许加)([^，,。；;！？?\n]+)')
DOUBLE_NEG = re.compile(r'不是不|并非不|不再不|不是不能|不是不想|不一定不能')


def ingredient_keys(text):
    return {key for key, names in ALIASES.items() if any(name in text for name in names)}


@dataclass
class Plan:
    topic: str
    quotes: list
    forbidden: set
    allergens: set
    budget: dict
    error: str = ''

    def evidence(self):
        return {'topic': self.topic, 'user_quotes': self.quotes, 'forbidden': sorted(self.forbidden),
                'allergens': sorted(self.allergens), 'budgets': self.budget}


def constraints(topic, quotes):
    result = Plan(topic, quotes, set(), set(), {})
    for index, quote in enumerate(quotes):
        if DOUBLE_NEG.search(quote):
            result.error = '请确认一下，现在有哪些食材或口味是明确不能吃的？'
        for clause in re.split(r'[，,。；;\n]|但是|但|不过|可是', quote):
            for match in RELAX.finditer(clause):
                result.forbidden -= ingredient_keys(match[1]) - result.allergens
            for match in NEG.finditer(clause):
                keys = ingredient_keys(match[1])
                result.forbidden |= keys
                if not keys and topic in ('meal','fruit') and not re.search(r'贵|价格|预算|重复|推荐|之前|原来',match[1]):
                    result.error = '请把不能使用的食材名称列清楚，我再按这些限制筛选，不会默认忽略它们。'
        if re.search(r'吃素|素食|素菜|纯素', quote):
            # Use plant-only options unless the user explicitly relaxes a
            # particular ingredient, rather than guessing their vegetarian diet.
            result.forbidden |= {'肉','海鲜','鸡蛋','奶'}
        for match in ALLERGY.finditer(quote):
            if re.search(r'(?:不|没有|并非|不是)$', match[1]):
                continue
            keys = ingredient_keys(match[1])
            if not keys:
                result.error = '请先告诉我明确过敏的食材，才能筛选建议。'
            result.allergens |= keys
            result.forbidden |= keys
        for match in BUDGET.finditer(quote):
            scope = 'per_person' if '人' in match['scope'] else 'budget'
            value = amount_value(match['amount'])
            if value is not None: result.budget[scope] = {'value':str(value), 'source_quote':quote, 'turn':index+1}
        if not BUDGET.search(quote) and (change:=re.search(r'(?:改成|改为|调整到|只剩|增加到|减少到)([零〇一二两三四五六七八九十百千万\d.]+)元',quote)):
            if len(result.budget)==1:
                scope=next(iter(result.budget));value=amount_value(change[1])
                if value is not None:result.budget[scope]={'value':str(value),'source_quote':quote,'turn':index+1}
            else:
                result.error='这次金额调整指总预算还是人均预算？'
    return result


def active_context(history, user):
    frame, clarification = resolve(history, user)
    if clarification:
        return None, [], clarification
    if frame:
        if len({key for key, pattern in DOMAINS.items() if re.search(pattern, frame.anchor)})>1:
            return None, [], None
        if re.search(r'书|读物',frame.anchor) and re.search(DOMAINS['film'],frame.anchor):
            return None, [], None
        return domain(frame.anchor), [frame.anchor, *(r['user_quote'] for r in frame.updates), user], None
    current = domain(user)
    if current and REQUEST.search(user):
        # Multiple requested domains remain with the general conversation path.
        if len({key for key, pattern in DOMAINS.items() if re.search(pattern,user)})>1 and not re.search(r'不要.{1,20}了|不聊|改聊',user):
            return None, [], None
        quotes = [user]
        # Same-topic direct follow-ups retain earlier constraints; a different
        # explicit domain starts a new task. Old assistant assertions never enter.
        for text, _ in reversed(history):
            prior = domain(text)
            if prior and prior != current: break
            if prior == current:
                quotes.insert(0, text)
                break
            if re.search(r'换个话题|不聊|改说', text): break
        return current, quotes, None
    return None, [], None


def recommend(history, user, style='adult'):
    """Return (reply, audit) or (None, None) without modifying conversation state."""
    # These are editing, explanation, execution or factual lookup requests,
    # rather than a request to choose one of our limited options.
    if re.search(r'改写|润色|翻译|原文|为什么|解释|怎么做|做法|发给|发送|预订|购买|最新|票价|营业|开门|地址|评分', user):
        return None, None
    topic, quotes, clarification = active_context(history, user)
    if clarification: return clarification, {'route':'clarification'}
    if topic not in CATALOG: return None, None
    if not (REQUEST.search(user) or elliptical(user) or re.match(r'预算|不要|不吃|改成|改为', user)):
        return None, None
    plan = constraints(topic, quotes)
    if plan.error and topic in ('meal','fruit'): return plan.error, plan.evidence()
    text = '\n'.join(quotes)
    options = list(CATALOG[topic])
    if topic in ('meal','fruit'):
        if re.search(r'只(?:有|剩)|食材只有|家里只有|只用|必须用|[\d一二两三四五六七八九十]+分钟(?:内|做好)|做.{0,4}分钟',text) and not re.search(r'只用一行一句话|只用一句话',user):
            return '现有选项还不能核实是否满足这些食材或耗时限制；请给出可用食材和必须满足的条件，我再确认可行做法。',plan.evidence()
        options = [o for o in options if not (o.ingredients & plan.forbidden)]
        for match in re.finditer(r'(?<!不)(?:只吃|只要|想吃|想用|必须有)([^，,。；;！？?\n]+)',text):
            required=ingredient_keys(match[1])
            if required:options=[o for o in options if required <= o.ingredients]
        if topic == 'meal':
            preferences = [('面',r'想吃.{0,3}面|汤面|面食'), ('粥',r'想喝粥|想吃粥'), ('饭',r'只吃米饭|只要米饭')]
            for tag, pattern in preferences:
                if re.search(pattern, text): options = [o for o in options if tag in o.tags]
            if re.search(r'低糖|低钠|低脂|高蛋白|减脂|糖尿病|肾病|婴儿|辅食|生酮',text):
                return '这些饮食要求需要具体的营养或医疗依据；请提供医生或营养师给出的食材限制，我再按限制筛选。', plan.evidence()
    elif topic == 'film':
        if re.search(r'不看动画|不要动画|真人|纪录片|恐怖片|悬疑|爱情片|国产|日漫|日本|零惊吓|不能有.{0,4}(?:冲突|追逐)',text):
            if not re.search(r'不看恐怖片|不要恐怖片',text) or re.search(r'真人|国产|日漫|日本|不看动画|零惊吓|纪录片',text):
                return '目前核对过的是少量动画电影，不能确认有符合这些条件的片目。你有想比较的片名或官方简介吗？', plan.evidence()
        if re.search(r'不.{0,5}海怪|怕.{0,5}怪物',text):options=[o for o in options if '海怪' not in o.tags]
    else:
        if re.search(r'只.{0,4}室内|不去户外|不晒太阳|怕晒|图书馆或博物馆|文化场所',text):options=[o for o in options if '室内' in o.tags]
        elif re.search(r'散步|步行|想走走|户外|不去室内',text):options=[o for o in options if '户外' in o.tags]
        for o in list(options):
            if re.search(r'(?:不去|不要|排除)' + re.escape(o.name),text):options.remove(o)
    if re.search(r'换|再|还有|别的|其他',user):
        previous = '\n'.join(answer for _,answer in history[-3:])
        options = [o for o in options if o.name not in previous]
    rule = requested_format(user)
    if re.search(r'只用一行一句话|只用一句话|只写一句话',user):
        rule=ReplyFormat('sentence','只写一句完整回答',count=1)
    count_match = re.search(r'(?:推荐|给我|来|换|挑|选)(?:出)?([一二两三四五1-5])(?:个|种|部|道|处)',user)
    counts = {'一':1,'二':2,'两':2,'三':3,'四':4,'五':5}
    count = counts.get(count_match[1], int(count_match[1]) if count_match and count_match[1].isdigit() else 2) if count_match else 2
    if rule and rule.kind == 'lines':count=rule.count
    if rule and (rule.kind not in ('lines','sentence') or rule.literals or rule.subtype):return None,None
    if len(options)<count:
        if options and not rule:
            return '按这些条件，目前能给出的新选项只有：'+'；'.join(o.name for o in options)+'。', plan.evidence()
        return '目前没有足够的新选项能按这些条件确认合适，不会拿不符合条件的选项凑数。', plan.evidence()
    chosen=options[:count]
    titles_only=bool(rule and rule.kind=='lines' or re.search(r'只.{0,4}(?:菜名|片名|名称)',user))
    if titles_only:answer='\n'.join(o.name for o in chosen)
    else:
        lead='可以试试：' if style=='child' else '可以选：'
        answer=lead+'；'.join(o.name+('，'+o.detail if o.detail else '') for o in chosen)+'。'
        if topic in ('meal','fruit'):
            if topic=='meal' and '辣' in plan.forbidden:answer+='做时不放辣椒或辣味调料。'
            if plan.budget:
                budgets='、'.join(('人均' if scope=='per_person' else '')+row['value']+'元' for scope,row in plan.budget.items())
                answer+='按最新的'+budgets+'预算核对实际购买价格，不能保证费用达标。'
            if plan.allergens:answer+='先核对配料标签和制作时的交叉接触情况，不能仅凭菜名或水果种类保证过敏安全。'
        if topic=='film':answer+='按片方简介选的方向，具体情节是否适合你还需看官方简介或预告。'
        if topic=='outing':answer+='这些是场所类别，尚未确认你当地的设施、开放或预约情况。'
        if rule and rule.kind=='sentence' and rule.count==1:
            answer=answer.rstrip('。').replace('。','，').replace('；','，')+'。'
    if rule and not rule.accepts(answer):return None,None
    audit=plan.evidence();audit.update({'route':'grounded_recommendation','selected':[o.name for o in chosen],'sources':[o.source for o in chosen if o.source]})
    return answer,audit
