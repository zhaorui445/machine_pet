"""Resolve explicit packing edits with a known destination and output shape."""
import json
import re


NAME = r"[\u3400-\u9fffA-Za-z0-9]{1,12}"
LIST = rf"{NAME}(?:(?:和|与|、|及|以及){NAME}){{0,6}}"
ARRAY_QUERY = re.compile(
    rf"(?:只|仅)(?:输出|返回)\s*JSON\s*数组[，,:：]\s*"
    rf"(?:元素是|元素为|列出?|写出?)(?P<target>{NAME}?)(?:里面|里|内)?(?:这次|本次)?"
    r"(?:新(?:增|放(?:入|进)?|移(?:入|进))|移(?:入|进))的(?:物品|东西)(?:名(?:称)?)?[。！!]?$",
    re.IGNORECASE,
)
TEXT_QUERY = re.compile(
    rf"(?:请)?(?:直接)?(?:告诉我|说一下)(?P<target>{NAME}?)(?:里面|里|内)?(?:这次|本次)?"
    r"(?:新增|新放入|新放进|新放|移入|移进)了?哪些(?:物品|东西)[。？?]?$"
)
CONFIRMED_QUERY = re.compile(
    rf"(?:告诉我|说一下)?(?P<target>{NAME}?)(?:里面|里|内)?(?:这次|本次)?(?:确定|已确认)"
    r"(?:新增|放进|放入|移进|移入)了?(?:什么|哪些(?:物品|东西))[。？?]?$"
)
MOVE_VERB = r"(?:改放(?:到|进|入)?|移(?:到|进|入)|搬(?:到|进|入)|放(?:到|进|入))"
MOVE_TO = rf"{MOVE_VERB}(?P<target>{NAME})$"
MOVE = re.compile(rf"(?:只)?(?:把)?(?P<items>{LIST}?){MOVE_TO}")
COMPLETED_MOVE = re.compile(rf"(?P<items>{LIST}?)(?:已经|刚刚|已|刚){MOVE_TO}")
SCOPED_LIST = rf"{NAME}?(?:(?:以及|和|与|、|及){NAME}?){{0,6}}?"
COLLOQUIAL_MOVE = re.compile(
    rf"(?P<items>{SCOPED_LIST})(?:已经|刚刚|已|刚)?{MOVE_VERB}(?:了(?P<before>{NAME})|(?P<after>{NAME})了)$"
)
DEICTIC_MOVE = re.compile(rf"(?P<items>{SCOPED_LIST})(?:已经|刚刚|已|刚)?(?:搬|移|放)进去(?:了)?$")
VAGUE_LOCATION = {"去", "来", "那", "这", "那里", "这里", "那边", "这边", "里边", "里头"}
NOT_YET = r"(?:还没(?:有)?|尚未|并未|并没有|没有|没|未)"
DENIED_MOVE = re.compile(rf"(?P<items>{SCOPED_LIST}){NOT_YET}{MOVE_TO}")
NO_MOVE = re.compile(rf"(?P<items>{SCOPED_LIST}){NOT_YET}(?:搬|移动|挪动|挪|动)$")
CONTRAST = re.compile(r"但(?:是)?|可是|不过|而(?=[^，。]{1,25}(?:已|还没|没有|放|搬|移))")
KEEP = re.compile(rf"(?P<items>{LIST}?)(?:继续|仍然|仍)?留在(?P<target>{NAME})$")
UNCHANGED = re.compile(r"(?:其他|其余|另外(?:一|两|三|四|几)(?:样|件|个))(?:都)?(?:不变|照旧)$")
REVISIONS = re.compile(r"(?:更正|改一下|改为|后来改成)[:：]\s*")
AMBIGUOUS = re.compile(r"如果|假如|否则|可能|最好|也许|想把|打算|准备|建议|不要|别把|没把|不能|不是|先把|之后|以后|以前|上次|之前|原本|原来|还是|或者|或是|(?:^|[、和与及])(?:这个|那个|它|前者|后者|其余|其他|剩下的|另一样|而|但|若|将|除了)")
IF = re.compile(r"如果|假如|若")
FUTURE = re.compile(r"明天|后天|下周|下个月|今天下午|今天晚上|今晚|稍后|一会儿|待会儿")
FOLLOW_CONDITION = re.compile(r"(?:我|我们)?(?:就|再|才|到时|届时)")
UNORDERED = re.compile(rf"(?:两条(?P<a>{NAME})|(?P<b>{NAME})的两条)(?:记录|说法)(?:没有先后|顺序不清楚|不分先后)$")


def _location(name):
    return name.removesuffix("里面").removesuffix("里").removesuffix("内")


def _items(raw, previous_user_turns):
    items = re.split(r"以及|[和、与及]", raw)
    if all(re.fullmatch(NAME, item) and any(item in earlier for earlier in previous_user_turns) for item in items):
        return items
    return None


def _parse_fact(clause, previous_user_turns, *, check_facts=False, check_negation=False, destination_hint=None):
    movement = (COMPLETED_MOVE.fullmatch(clause) if check_facts else None) or MOVE.fullmatch(clause)
    result = movement or KEEP.fullmatch(clause)
    if check_negation:
        if deictic := DEICTIC_MOVE.fullmatch(clause):
            items = _items(deictic["items"], previous_user_turns)
            return (items, destination_hint, True) if items and destination_hint and not AMBIGUOUS.search(clause) else None
        if (colloquial := COLLOQUIAL_MOVE.fullmatch(clause)) and not AMBIGUOUS.search(clause):
            items = _items(colloquial["items"], previous_user_turns)
            target = _location(colloquial["before"] or colloquial["after"])
            if items and target and target not in VAGUE_LOCATION:
                return items, target, True
    if result is None or AMBIGUOUS.search(clause):
        return None
    items = _items(result["items"], previous_user_turns)
    target = _location(result["target"])
    if not items or not target or (check_negation and target in VAGUE_LOCATION):
        return None
    return items, target, movement is not None


def _parse_denial(clause, previous_user_turns):
    if AMBIGUOUS.search(clause):
        return None
    target_match = DENIED_MOVE.fullmatch(clause)
    result = target_match or NO_MOVE.fullmatch(clause)
    if result is None or not (items := _items(result["items"], previous_user_turns)):
        return None
    target = _location(target_match["target"]) if target_match else None
    if target_match and (not target or target in VAGUE_LOCATION):
        return None
    return items, target


def _future_move(clause, next_clause, previous_user_turns):
    marker = IF.match(clause)
    if marker is None:
        return None
    rest = clause[marker.end():]
    if re.search(r"不会把|不把|没准备|不打算|不要|别把|不用把", rest):
        return None
    # A future time must occur inside the condition, before the described move.
    options = []
    for split in range(1, len(rest)):
        if not FUTURE.search(rest[:split]):
            continue
        explicit = FOLLOW_CONDITION.match(rest[split:])
        move = FOLLOW_CONDITION.sub("", rest[split:], count=1)
        parsed = _parse_fact(move, previous_user_turns)
        if parsed and parsed[2]:
            rank = (explicit is not None, sum(map(len, parsed[0])))
            options.append((rank, (parsed[0], parsed[1], 1)))
    if not options and FUTURE.search(rest) and FOLLOW_CONDITION.match(next_clause):
        parsed = _parse_fact(FOLLOW_CONDITION.sub("", next_clause, count=1), previous_user_turns)
        if parsed and parsed[2]:
            return parsed[0], parsed[1], 2
    if options:
        highest = max(rank for rank, _ in options)
        best = [fact for rank, fact in options if rank == highest]
        if all(fact == best[0] for fact in best):
            return best[0]
    return None


def placement_reply(user, previous_user_turns, *, check_facts=False, check_negation=False):
    """Resolve a narrow explicit question only when all its facts are accounted for."""
    # Do not interpret positions embedded in quotes or a question about an example.
    check_facts = check_facts or check_negation
    array = ARRAY_QUERY.search(user)
    confirmed = CONFIRMED_QUERY.search(user) if check_facts else None
    query = array or confirmed or TEXT_QUERY.search(user)
    if query is None or query.start() == 0 or user[query.start() - 1] not in "。；;！!\n":
        return None
    prefix = user[:query.start()].strip()
    if len(prefix) > 220 or any(mark in prefix for mark in "‘’“”「」『』（）()?？\"'`《》"):
        return None
    clauses = re.split(r"\s*[，,。；;！!\n]+\s*", prefix.rstrip("。；;！!\n"))
    if check_negation:
        clauses = [part.strip() for clause in clauses for part in
                   ([clause] if IF.match(clause) else CONTRAST.split(clause)) if part.strip()]
    unordered = set()
    if check_facts:
        while clauses and (marker := UNORDERED.fullmatch(clauses[-1])):
            unordered.add(marker["a"] or marker["b"])
            clauses.pop()
    states = {}
    denials = {}
    locations = set()
    any_move = False
    revision = 0
    adjacent_destination = None
    index = 0
    while index < len(clauses):
        clause = clauses[index].strip()
        index += 1
        destination_hint, adjacent_destination = adjacent_destination, None
        marker = REVISIONS.match(clause)
        if marker:
            revision += 1
            clause = clause[marker.end():]
        if UNCHANGED.fullmatch(clause):
            continue
        if check_facts and IF.match(clause):
            next_clause = clauses[index] if index < len(clauses) else ""
            future = _future_move(clause, next_clause, previous_user_turns)
            if future is None:
                return None
            _, future_target, consumed = future
            locations.add(future_target)
            any_move = True
            index += consumed - 1
            continue
        if check_negation and (denial := _parse_denial(clause, previous_user_turns)):
            items, target = denial
            for item in items:
                denials[item, target] = revision
            if target is not None:
                locations.add(target)
                adjacent_destination = target
                any_move = True
            continue
        fact = _parse_fact(clause, previous_user_turns, check_facts=check_facts, check_negation=check_negation,
                           destination_hint=destination_hint if len(locations) == 1 and not marker else None)
        if fact is None:
            return None
        items, target, moved = fact
        locations.add(target)
        for item in items:
            current, version = states.get(item, (set(), revision))
            if version != revision:
                current = set()
            current.add((target, moved))
            if len(current) > 1 and (item not in unordered or len(current) != 2):
                return None
            states[item] = (current, revision)
        any_move = any_move or moved
    for item, (facts, version) in states.items():
        retained = set()
        for location, moved in facts:
            denial_version = max(denials.get((item, location), -1), denials.get((item, None), -1))
            if moved and denial_version == version:
                return None
            if not moved or denial_version < version:
                retained.add((location, moved))
        states[item] = (retained, version)
    unresolved = {item for item, (facts, _) in states.items() if len(facts) > 1}
    if not any_move or unordered != unresolved:
        return None
    target = _location(query["target"])
    # An unmentioned location may still depend on context; let chat handle it.
    if target not in locations:
        return None
    destination = [item for item, (facts, _) in states.items() if facts == {(target, True)}]
    if array:
        if unresolved:
            return None
        return json.dumps(destination, ensure_ascii=False, separators=(",", ":"))
    if unresolved:
        if confirmed is None:
            return None
        known = f"{target}确认新增：{'、'.join(destination)}。" if destination else f"{target}目前没有能确认的新增物品。"
        return known + f"{'、'.join(sorted(unresolved))}的去向还需核对。"
    return f"{target}这次新增：{'、'.join(destination)}。" if destination else f"{target}这次没有新增物品。"
