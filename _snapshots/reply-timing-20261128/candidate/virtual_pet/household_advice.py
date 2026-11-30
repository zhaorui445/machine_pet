"""Give the local model task-specific guidance for household care."""
from dataclasses import dataclass
import re

from reply_format import QUOTED


_CLEAN = re.compile(r"擦洗|擦拭|冲洗|清[洗洁理]|洗掉|刷掉|污渍|干泥|油污|除垢")
_STORE = re.compile(r"收纳|收起来|装袋|怎么收|怎么放好|怎么放回|怎么整理|怎样收|怎样放好|如何收|放进.{0,12}(?:盒|袋|柜|包|箱)")
_MATERIAL = re.compile(r"补漆|刷漆|涂漆|涂层|重涂|再刷|第二层|上第二遍|补涂|清洁剂|去污剂|上蜡|浸泡|热风|熨烫|"
                       r"粘贴|再贴|贴膜|防滑膜|胶水|去胶|擦掉胶|胶带|熨斗|蒸汽")
_REQUEST = re.compile(r"怎么|如何|怎样|能不能|能[在用擦放开]|能.{0,10}吗|多少度|几度|什么时候|何时|可不可以|是否可以|可以.{0,14}吗|下一步")
_EXPLICIT_DIRECTIONS = re.compile(r"标签|包装|说明(?:书)?|洗护标|厂家")
_UNKNOWN = re.compile(r"(?:不确定|不知道|说不准|拿不准|没看清|看不清|不清楚|找不到|没有|没写|没认出|认不出|不记得)"
                      r".{0,11}(?:材质|材料|涂层|表面是什么|标签|说明|产品型号|种类|成分)|"
                      r"(?:材质|材料|涂层|成分|说明|标签|型号).{0,9}(?:不确定|不清楚|不知道|没找到|没看清|看不清|没拍到)")
_SPECIFIC = re.compile(r"能不能|可以|直接|多少|多久|什么时候|哪种|用什么|用哪|什么温度|几度|怎么去胶|怎么擦|怎么清|怎么处理")
_ACTIVE_TREATMENT = re.compile(r"用|混|浸|泡|刮|铲|溶剂|酒精|去污|热风|熨|蒸汽|重涂|涂|研磨|消毒|加热|"
                                r"胶|温度|湿洗|水洗|冲洗")
_QUANTITY = re.compile(
    r"(?P<value>[0-9]+(?:\.[0-9]+)?|[零〇一二两三四五六七八九十百]+)"
    r"\s*(?P<unit>天|小时|钟头|分钟|秒钟|秒|摄氏度|℃|°C|度|毫升|毫克|升|克)"
)
_DIGITS = str.maketrans("零〇一二两三四五六七八九", "001223456789")


def quantities(text):
    found = set()
    for match in _QUANTITY.finditer(text):
        value, unit = match.group("value", "unit")
        value = value.translate(_DIGITS)
        if "百" not in value and value.count("十") == 1 and all(part.isdecimal() or not part for part in value.split("十")):
            tens, ones = value.split("十")
            value = str(int(tens or "1") * 10 + int(ones or "0"))
        unit = {"钟头": "小时", "秒钟": "秒", "摄氏度": "度", "℃": "度", "°C": "度"}.get(unit, unit)
        found.add(value + unit)
    return frozenset(found)


_UNASKED_SURFACE_TREATMENT = re.compile(r"(?:涂|喷|抹|擦|加)(?:上|一层|少量|一点|涂|抹|撒){0,3}"
                                        r"(?:专用)?(?:润滑脂|润滑油|机油|防霉喷雾)")


@dataclass(frozen=True)
class Advice:
    instruction: str
    needs_product_info: bool
    cleaning_only: bool
    clarification: str | None = None
    quantities: frozenset[str] = frozenset()
    prohibitions: tuple[str, ...] = ()


_HEAT_TOOL = re.compile(r"热压|烫印|熨斗|熨烫|热贴|热风")
_HEAT_SETTING = re.compile(r"什么温度|温度(?:该|要|能|设|调|开|选|怎么)|(?:设|开|调)到.{0,8}(?:多少|温度|几度)|多少度|几度|几档|哪一?档")
_UNREAD_LABEL = re.compile(r"(?:布标|洗标|洗护标|标识|标签|说明|耐热|耐温)[^。；！？\n]{0,16}(?:看不清|没看清|模糊|糊了|看不到|没写|不清楚)")
_LABEL_PROHIBITION = re.compile(
    r"(?:禁止|禁用|不得|不可|不能|不要|严禁|勿)"
    r"(?P<action>浸[洗泡]|水洗|机洗|干洗|漂白|暴晒|"
    r"(?:使用|用|碰|接触)?(?:热水|液体|清洁剂|钢丝球|酒精|溶剂|热风))"
)
_NEGATIVE = re.compile(r"禁止|禁用|禁|不得|不可|不能|不要|严禁|勿|别|避免|切忌|不宜|不许|不(?:用|能|要|可)|免")
_WATER_TERMS = re.compile(r"湿纸巾|湿布|湿擦|液体|喷水|沾水|浸泡|冲洗|水洗|清水|酒精")


def stated_prohibitions(texts):
    for text in reversed(texts):
        if not _EXPLICIT_DIRECTIONS.search(text):
            continue
        # A changed or unclear instruction must not carry old prohibitions forward.
        hits = list(_LABEL_PROHIBITION.finditer(text))
        if hits and not _UNREAD_LABEL.search(text):
            return tuple(dict.fromkeys("不要" + hit["action"] for hit in hits))
        if _UNREAD_LABEL.search(text) or re.search(r"改成|取消|刚确认|写明|上写|写着", text):
            break
    return ()


def advice_for(history, user, *, revision=False):
    current = QUOTED.sub(" ", user)
    prior = [QUOTED.sub(" ", text) for text in history[-2:]]
    turns = [*prior, current]
    context = "\n".join(turns)
    heat_setting = bool(revision and _HEAT_TOOL.search(context) and _HEAT_SETTING.search(current))
    prohibitions = stated_prohibitions(turns) if revision else ()
    restricted_cleaning = bool(prohibitions and re.search(r"擦|洗|印子|污[渍迹点]|痕迹|清理|清洁", current))
    immediate_choice = bool(revision and re.search(r"现在.{0,16}(?:可以|能|还是|先)|下一步|接下来", current))
    broad_care = bool(revision and (
        re.search(r"收好|放好|放置|归位|不折边|收回|收进|收柜", current)
        and re.search(r"收|放", current)
        or _EXPLICIT_DIRECTIONS.search(context)
        and re.search(r"擦|洗|污[渍迹]|剪裁|裁切|裁剪|裁那|扣盖|夹子固定|对齐|夹紧|干透才.{0,4}贴", context)
    ))
    if not (heat_setting or _REQUEST.search(current) or immediate_choice
            or (broad_care or restricted_cleaning) and re.search(r"吗|现在|先|如何|怎么|怎样", current)):
        return None
    if not (heat_setting or broad_care or restricted_cleaning or _CLEAN.search(context)
            or _STORE.search(current) or _MATERIAL.search(context)):
        return None

    # If the user explicitly identifies an unknown fact that determines whether a treatment is
    # compatible, ask for that fact first. A newer label or product description supersedes it.
    last_uncertain = max((i for i, text in enumerate([*prior, current]) if _UNKNOWN.search(text)), default=-1)
    if not (restricted_cleaning or _CLEAN.search(current) or _MATERIAL.search(current)) and re.search(
            r"(?:哪|这|那|干的|湿的).{0,4}(?:件|个|块|双)", current):
        return None
    instructions = bool(_EXPLICIT_DIRECTIONS.search(context))
    later = [*prior, current][last_uncertain + 1:]
    provided = any(re.search(r"(?:标签|包装|说明).{0,6}(?:写着|注明|标明|要求|上写|上说)|"
                             r"(?:是|确认为).{0,16}(?:材质|材料|涂层)", text) for text in later)
    missing = bool(last_uncertain >= 0 and not provided and _SPECIFIC.search(current)
                   and _ACTIVE_TREATMENT.search(context) and (_CLEAN.search(context) or _MATERIAL.search(context)))
    cleaning_only = bool(_CLEAN.search(current) and not re.search(r"润滑|保养|上油|防霉|上蜡", current))
    lines = ["回答用户最后一问。用一到三句，先给结论。只给用户能执行的动作。"]
    clarification = None
    if heat_setting:
        # A time or a guess mentioned by the user cannot authorize heating.
        confirmed_setting = False
        for turn in reversed(turns):
            if _UNREAD_LABEL.search(turn):
                break
            for clause in re.split(r"[。！？；\n]", turn):
                if _EXPLICIT_DIRECTIONS.search(clause) and re.search(
                        r"写着|写明|注明|规定|标明|上说|推荐|要求", clause):
                    confirmed_setting |= any(value.endswith("度") for value in quantities(clause)) or bool(
                        re.search(r"(?:使用|设置为|只能用|只可用|调到|选用)(?:低|中|高)温?档", clause))
            if confirmed_setting:
                break
        if not confirmed_setting:
            return Advice("", True, False, "标签或使用说明上允许的温度或档位是什么？")
    if missing:
        gap = turns[last_uncertain]
        if re.search(r"标签|说明|包装", gap):
            clarification = "能发一下标签上关于这项操作的文字或标志吗？"
        elif re.search(r"型号", gap):
            clarification = "这个产品的具体型号是什么？"
        elif "涂层" in gap:
            clarification = "需要处理的表面是什么涂层？"
        elif re.search(r"材质|材料|表面是什么", gap):
            clarification = "需要处理的表面是什么材质？"
        lines.append(
            "缺失的材质、型号或产品说明会影响是否能用。这次只问一个能补齐关键事实的问题，"
            "问清具体是哪种材质或标签怎么写。只输出问题，得到答案前暂不推荐具体处理方式。"
        )
    else:
        lines.append(
            "保留已经满足的条件。给出具体操作，按先后顺序写。不要编造设备、时间、温度、用量或兼容性。"
            "只完成当前任务，不额外推荐养护用品或处理其他部位。已做完的步骤简短确认，不让用户重复做。"
        )
        if instructions:
            lines.append(
                "用户引用的产品说明、材质标签或洗护标是操作依据。照顾适用部位、允许方法、明确禁止项"
                "以及开始下一步必须同时满足的条件。用说明给出的数字和单位，不能用通用经验替代。"
            )
        if _MATERIAL.search(context) and not instructions:
            lines.append("材料对相容性或等待时长有要求时，给出眼下能安全做的步骤，并让用户核对对应说明。")
        if _STORE.search(current):
            lines.append("给物件本身的收纳动作，例如收好活动部件或分隔，再说放在哪里。")
        if cleaning_only:
            lines.append("先说明怎么去掉污物以及怎样收尾。遇到干屑或干泥先干刷。不要把液体弄进接缝或活动部件。避开用户未要求的润滑、涂层、消毒或加热。")
    if revision:
        lines.append(
            "用户问某件物品时，只处理该物品。只回答当前指定的对象，不能为其他物品补步骤。"
            "若暂不能做，交付现在可以做的动作和能继续的条件；说明有两个要求时两项都写。"
            "提到尖锐物件时，给出让尖端不外露或固定不滑脱的具体动作。"
        )
        if prohibitions:
            lines.append("答复中须明确保留说明里的禁用事项，并给出不违反这些限制的做法。")
    return Advice("\n".join(lines), missing, cleaning_only, clarification,
                  quantities("\n".join([*history[-2:], user])), prohibitions)


_COMPLETED_CLEANING = re.compile(r"(?:已经|刚才|我已)(?:用干布)?(?:除尘|擦过|擦净|擦干净)[^，。；！？]{0,8}")
_STILL_WET = re.compile(r"(?:还|仍|又)(?:有水迹|有水|有水珠|潮湿|没干|湿着)")
_RECOAT_NOT_READY = re.compile(r"(?:第一层|底层|第一遍)[^。；！？]{0,14}(?:还|仍|有点|有些)[^，。；！？]{0,4}[黏粘](?:手|的|着)?")
_TIME_ELAPSED = re.compile(r"(?:已经|已)(?:经过|过去|过了)")

def condition_reply(history, user, *, revision=False):
    if revision and (reply := stated_method_reply([*history[-2:], user], user)):
        return reply
    return _prior_condition_reply(history, user)


def stated_method_reply(turns, user):
    """Use an explicit instruction for the current item when its scope is clear."""
    evidence = turns[-2] if len(turns) > 1 else turns[-1]
    if (_EXPLICIT_DIRECTIONS.search(user) and _LABEL_PROHIBITION.search(user)):
        evidence = user
    if not _EXPLICIT_DIRECTIONS.search(evidence) or re.search(
            r"假设|原本|旧说明|不确定|也许|更改为|说不准", evidence):
        return None
    if re.search(r"改用|换了|换一种|换个|顺便|同时|或者是", user):
        return None
    prohibitions = stated_prohibitions([evidence])
    if any(action.endswith("液体") for action in prohibitions) and re.search(
            r"印子|污[渍迹点]|痕迹|擦|清理|清洁", user):
        already_done = any(
            re.search(r"灰尘|浮灰|砂粒|碎屑|纸屑|尘土", clause)
            and re.search(r"(?:已|刚).{0,12}(?:扫掉|擦掉|拂去|刷掉|清掉)", clause)
            and not re.search(r"没|还未|还没|未曾", clause)
            for clause in re.split(r"[，。；！？]", evidence))
        acknowledgment = "表面的浮屑已经清掉。" if already_done else ""
        if method := re.search(r"(?:只(?:能|可)|允许)(?:用|使用)(干(?:燥)?(?:的)?(?:软布|软毛刷|布))"
                              r"(?:轻轻)?(擦拭|擦|刷|扫)", evidence):
            return f"{acknowledgment}按说明，用{method[1]}轻轻{method[2]}，不要用液体。"
        return f"{acknowledgment}按说明不要用液体。先保留现状，查一下说明是否允许干式处理。"

    storage = re.search(
        r"收(?P<object>[\u3400-\u9fff]{1,10})时(?:只(?:可|能))?用"
        r"(?P<holder>(?:原配|专用|配套的)?(?:硬套|硬盒|保护套|软袋|收纳盒))(?=[，。；！？]|$)", evidence)
    if storage and storage["object"] in user and re.search(r"怎么放|如何放|怎么收|怎样收", user):
        return f"按说明，先把{storage['object']}放进{storage['holder']}再收好。"

    drying = re.search(
        r"(?P<surface>(?:凹槽|接缝|边角|边缘|板面|表面|贴面)"
        r"(?:(?:和|及|与)(?:凹槽|接缝|边角|边缘|板面|表面|贴面))?)(?:都|均)?干透才(?:能|可以|可)贴", evidence)
    if drying and re.search(r"现在.{0,7}贴|能.{0,6}贴", user) and re.search(
            r"(?:还|仍)(?:有点|有些)?(?:潮|湿|有水|没干)", evidence):
        surface = drying["surface"]
        ack = "清洁这一步已经做了。" if re.search(
            r"(?:已|已经)(?:清洁|擦净|擦干净|除尘)(?:[，。；！？]|$)", evidence) else ""
        return f"现在先别贴。{ack}等{surface}完全干透后，再按说明贴。"
    return None


def _prior_condition_reply(history, user):
    """Answer only when the current action and its unmet prerequisite are explicit."""
    if not history:
        return None
    evidence = history[-1]
    if re.search(r"如果|假设|可能|不确定|后来|改成|换了|不是|例子|不要.*重写", evidence):
        return None
    if re.search(r"改成|换了|已经|刚刚|还是|或者|顺便|同时|用(?:酒精|热风|熨斗)", user):
        return None
    if _EXPLICIT_DIRECTIONS.search(evidence):
        dry_storage = re.search(
            r"(?:等|待)(?P<part>[^，。；！？]{2,18}?)(?:均|都)?"
            r"(?:全干|完全干燥|干透|彻底晾干|晾干后)(?:后|再|才|即可|就)*"
            r"(?P<action>卷起|卷好|套袋|套上笔套|合盖|收入|收进|装袋|折起|叠好|收纳)", evidence
        )
        if dry_storage and re.search(r"什么时候|何时|现在能不能|现在可以", user) and re.search(
                r"卷|袋|盖|收|叠|折", user):
            action = {"收入":"收起来","收进":"收起来"}.get(dry_storage["action"], dry_storage["action"])
            return f"按说明，等{dry_storage['part']}完全干透后，再{action}。"
        if (re.search(r"贴",user) and re.search(r"粘贴前|贴之前|贴膜前|贴前", evidence)
                and re.search(r"(?:基面|板面|表面|贴面)[^，。；！？]{0,6}(?:完全干燥|全干|干透)", evidence)
                and _STILL_WET.search(evidence)):
            if cleaned := _COMPLETED_CLEANING.search(evidence):
                done = "除尘" if "除尘" in cleaned[0] else "擦拭"
                return f"{done}这一步已经做了。等还有水的地方和整个表面都干透，再按说明粘贴。"
            return "目前表面还有水，先等它完全干透，再核对说明中的其他条件是否都满足后粘贴。"
    if (_RECOAT_NOT_READY.search(evidence) and
            re.search(r"(?:第二层|第二遍|重涂|再刷|接下来怎么做)", user)):
        if _EXPLICIT_DIRECTIONS.search(evidence):
            interval = re.search(r"至少(?:间隔|隔|等)\s*", evidence)
            elapsed = _TIME_ELAPSED.search(evidence)
            required = _QUANTITY.match(evidence, interval.end()) if interval else None
            spent = _QUANTITY.match(evidence, elapsed.end()) if elapsed else None
            if required and spent and re.search(r"不[黏粘]手", evidence):
                return (
                    f"先别刷第二遍。说明要求至少间隔{required[0]}，而且第一层必须不黏手。"
                    f"现在已过{spent[0]}，第一层仍黏，等说明中的条件都满足后再重涂。"
                )
            return "现在先别重涂。第一层还黏，核对说明里的重涂条件，全部满足后再刷第二层。"
        return "第一层还黏手，先别刷第二层。查看涂料说明规定的重涂间隔和漆面条件，等都满足后再刷。"
    return None


def issue(answer, advice):
    if advice.needs_product_info and not re.fullmatch(r"[^。！？?!\n]{3,100}[？?]", answer.strip()):
        return "只写一个问清材质或说明的问句，暂不提供操作步骤。"
    if quantities(answer) - advice.quantities:
        return "删掉原话未给出的时间、温度或用量。写明可观察的条件，或以产品说明为准。"
    for prohibition in advice.prohibitions:
        action = prohibition[2:]
        subject = re.sub(r"^(?:使用|用|碰|接触)", "", action)
        clauses = re.split(r"[，,。；;！？\n]", answer)
        spellings = {"浸洗": ("浸洗", "浸泡", "泡洗"), "浸泡": ("浸泡", "浸洗", "泡洗")}.get(
            subject, (subject,))
        relevant = [clause for clause in clauses if any(word in clause for word in spellings)]
        if not relevant or any(not _NEGATIVE.search(clause) for clause in relevant):
            return "明确保留说明中的限制：" + prohibition + "。不要给出相反的做法。"
        if subject == "液体" and any(
                _WATER_TERMS.search(clause) and not _NEGATIVE.search(clause)
                for clause in clauses):
            return "说明禁止液体，只能建议说明允许的干式处理，不可建议湿擦、酒精或其他液体。"
    if advice.cleaning_only and _UNASKED_SURFACE_TREATMENT.search(answer):
        return "删掉润滑或附加表面处理，只给清洁当前物件所需的动作。"
    return None
