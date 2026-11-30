# -*- coding: utf-8 -*-
"""Deterministic recommendation lists: give options first, refresh on dislike.

Curated entries only, so the pet never invents titles or plot details. The
session remembers what it already offered per domain and rotates on feedback.
"""
import re

DOMAINS = {
    "动画": re.compile(r"动画片|动画|动漫"),
    "电影": re.compile(r"电影|影片"),
    "书": re.compile(r"绘本|图画书|故事书|书|读物"),
    "游戏": re.compile(r"游戏"),
    "玩具": re.compile(r"玩具|积木|拼图"),
    "活动": re.compile(r"周末|放假|出去玩|活动|户外|散步|玩什么"),
    "剧集": re.compile(r"电视剧|剧集|美剧|英剧|日剧|韩剧|国产剧|连续剧|综艺"),
    "纪录片": re.compile(r"纪录片|记录片|科普片"),
    "音乐": re.compile(r"音乐|歌单|歌曲|专辑|歌手|播客|电台|听什么|通勤听"),
}
REQUEST = re.compile(r"推荐|有什么好看|有什么好玩|看点什么|玩点什么|给我找|有什么适合|想看点|想玩点|想看|想玩|来一个|来一部|来个")
NEGATIVE = re.compile(r"不喜欢|不好看|不好玩|换一批|换一个|换几个|还有吗|还有别的|别的呢|不要这个|看过了|都看过了|不想看|不想玩|再来")
TAGS = re.compile(r"搞笑|好笑|轻松|温暖|感人|动物|冒险|安静|短|简单|动手|户外|室内|益智|经典|科幻|黑色|犯罪|悬疑|恐怖|战争")

POOLS = {
    "动画": (
        ("《料理鼠王》", "一只小老鼠想当厨师，故事轻松又热闹。", {"动物", "轻松", "经典"}),
        ("《赛车总动员》", "赛车在小镇交到朋友，节奏快，画面亮。", {"冒险", "轻松"}),
        ("《夏日友晴天》", "两个男孩在海边过夏天，讲友情。", {"温暖", "冒险"}),
        ("《龙猫》", "姐妹俩在乡下遇见神奇的大龙猫，安静又温暖。", {"温暖", "安静", "经典"}),
        ("《魔女宅急便》", "小魔女去别的城市独立生活，讲成长。", {"温暖", "冒险", "经典"}),
        ("《机器人总动员》", "小机器人在地球上收拾垃圾，后来遇见朋友。", {"安静", "感人", "科幻"}),
        ("《神偷奶爸》", "大坏蛋被三个小孩改变，笑点很多。", {"搞笑", "轻松"}),
        ("《猫和老鼠》", "猫追老鼠的经典闹剧，几乎不用台词。", {"搞笑", "轻松", "经典"}),
    ),
    "电影": (
        ("《寻梦环游记》", "男孩爱音乐，去了一个特别的世界找家人。", {"感人", "冒险", "经典"}),
        ("《头脑特工队》", "把心里的几种情绪画成小人，讲怎么面对难过。", {"感人", "经典"}),
        ("《飞屋环游记》", "老人和小孩坐着气球房子去旅行。", {"冒险", "温暖"}),
        ("《海洋奇缘》", "女孩出海冒险，讲勇气和责任。", {"冒险", "温暖"}),
        ("《超能陆战队》", "男孩和机器人朋友一起解决难题。", {"冒险", "轻松", "科幻"}),
        ("《帕丁顿熊》", "小熊来到城市生活，闹出不少笑话。", {"搞笑", "温暖"}),
    ),
    "书": (
        ("《猜猜我有多爱你》", "小兔子和大兔子比谁的爱更多，很短很暖。", {"温暖", "短", "经典"}),
        ("《好饿的毛毛虫》", "毛毛虫一路吃一路变，画面简单。", {"短", "简单", "经典"}),
        ("《小王子》", "小王子去不同星球旅行，讲友谊和真心。", {"经典", "温暖"}),
        ("《夏洛的网》", "小猪和蜘蛛做朋友，讲承诺。", {"动物", "感人", "经典"}),
        ("《窗边的小豆豆》", "小女孩在一所特别的学校上学，故事轻松。", {"轻松", "经典"}),
        ("《大卫，不可以》", "小男孩总在闯祸，画面好笑，字很少。", {"搞笑", "短", "简单"}),
    ),
    "游戏": (
        ("《我的世界》", "搭房子、挖矿、种地，想怎么建就怎么建。", {"动手", "冒险"}),
        ("《星露谷物语》", "种田、钓鱼、和镇上的人做朋友，节奏慢。", {"安静", "动手"}),
        ("《动物森友会》", "在小岛上布置家和花园，慢慢来。", {"安静", "动手"}),
        ("《拼图》类游戏", "一块一块拼完整，适合安静坐一会儿。", {"安静", "益智", "简单"}),
        ("《跳绳/体感》类游戏", "边玩边动，适合想活动的时候。", {"户外", "动手"}),
        ("《数独》", "填数字的小题，慢慢想。", {"益智", "安静"}),
    ),
    "玩具": (
        ("乐高积木", "按图纸搭或自己发明，能玩很久。", {"动手", "益智"}),
        ("拼图", "从边框拼起，拼完很有成就感。", {"安静", "益智"}),
        ("橡皮泥", "捏动物、捏食物，不怕做坏。", {"动手", "简单"}),
        ("磁力片", "搭房子和塔，倒了再搭。", {"动手", "益智"}),
        ("纸和彩笔", "想画什么画什么，成本最低。", {"简单", "安静"}),
        ("桌游", "和家人一起玩，要轮流和遵守规则。", {"益智", "动手"}),
    ),
    "活动": (
        ("去公园走一圈", "看看树和花，走累了就坐一会儿。", {"户外", "安静"}),
        ("去图书馆", "找一本顺眼的书，坐半小时。", {"室内", "安静"}),
        ("骑车", "找一段车少的路，慢慢骑。", {"户外", "动手"}),
        ("在家做手工", "用纸盒和胶带做个小东西。", {"室内", "动手"}),
        ("一起做饭", "挑一个简单的菜，洗菜切菜都算。", {"室内", "动手"}),
        ("看云和星星", "找个能坐的地方，抬头看十分钟。", {"户外", "安静"}),
    ),
}


LEAD = re.compile(r"^(?:那|就|再|换|来|要|给我|我想|想看|想玩|要个|来个|一个|一部|一点|些|点|个|部)")
TAIL = re.compile(r"(?:吧|呢|啊|呀|哈|嘛|哦|嗯|个|部|点|些|的)+$")


def type_only(text):
    """True for a message that is only a type or a tag, like '动画' or '搞笑的'."""
    core = re.sub(r"[，。！？!?\s]", "", text)
    for _ in range(3):
        stripped = LEAD.sub("", core)
        if stripped == core:
            break
        core = stripped
    core = TAIL.sub("", core)
    if not core or len(core) > 12 or re.search(r"[我你他她]", core):
        return False
    residual = core
    for pattern in DOMAINS.values():
        residual = pattern.sub("", residual)
    residual = TAGS.sub("", residual)
    residual = re.sub(r"[个部点些的了吧呢啊呀哈嘛哦嗯]", "", residual)
    return not residual and bool(core)


ADULT_EXTRA = {
    "动画": (
        ("《灌篮高手》", "一群高中生为篮球拼命，热血又好笑。", {"轻松", "经典"}),
        ("《进击的巨人》", "人类躲在墙内对抗巨人，节奏紧张。", {"冒险"}),
        ("《虫师》", "旅人处理人与虫的怪事，节奏很慢。", {"安静", "经典"}),
        ("《攻壳机动队》", "未来城市里，人和机器的界限变模糊。", {"科幻", "经典"}),
        ("《星际牛仔》", "一群赏金猎人坐船在星际间接活。", {"科幻", "经典"}),
        ("《你的名字》", "两个陌生人在梦里交换身体，想找到对方。", {"感人", "温暖"}),
        ("《鬼灭之刃》", "少年为救妹妹加入猎鬼队。", {"冒险"}),
        ("《死亡笔记》", "捡到一本笔记本的人开始审判罪犯。", {"冒险"}),
    ),
    "电影": (
        ("《肖申克的救赎》", "被错判入狱的人用二十年谋划出去。", {"经典", "感人"}),
        ("《阿甘正传》", "一个普通人一路跑过几十年的美国变迁。", {"经典", "感人"}),
        ("《星际穿越》", "父亲穿过虫洞，去寻找人类的新家。", {"科幻", "冒险"}),
        ("《盗梦空间》", "一群人进入梦境，往别人脑子里放一个想法。", {"科幻", "冒险"}),
        ("《千与千寻》", "女孩误入神隐世界，想办法救回父母。", {"经典", "冒险"}),
        ("《让子弹飞》", "土匪、县长和恶霸在一个县城里斗法。", {"轻松", "经典"}),
        ("《教父》", "一个家族在黑帮世界里交接权力。", {"经典"}),
        ("《无间道》", "警察和卧底互相渗透，谁都不敢先亮牌。", {"经典"}),
        ("《楚门的世界》", "一个人发现自己的生活可能全是节目。", {"经典", "科幻"}),
        ("《霸王别姬》", "两个京剧演员几十年的命运纠缠。", {"经典", "感人"}),
        ("《这个杀手不太冷》", "职业杀手照顾一个失去家人的女孩。", {"经典", "感人"}),
        ("《黑暗骑士》", "蝙蝠侠和小丑在城市里互相逼到极限。", {"冒险", "经典"}),
        ("《寄生虫》", "一家人想办法住进富人家里。", {"经典"}),
        ("《海上钢琴师》", "一个从不下船的钢琴师，用琴声讲自己的一生。", {"经典", "安静"}),
    ),
    "书": (
        ("《活着》", "一个人经历家道中落和亲人离去，仍然活着。", {"经典", "感人"}),
        ("《平凡的世界》", "两兄弟在黄土高原上谋生活。", {"经典", "感人"}),
        ("《三体》", "人类发现外星文明，之后是漫长的对抗。", {"科幻", "经典"}),
        ("《百年孤独》", "一个家族七代人的兴衰。", {"经典"}),
        ("《人类简史》", "从认知革命一路讲到今天的人类史。", {"经典"}),
        ("《解忧杂货店》", "一家能回信的杂货店，串起几个人的选择。", {"温暖", "轻松"}),
        ("《白夜行》", "一桩旧案牵着两个人走了很多年。", {"经典"}),
        ("《嫌疑人X的献身》", "一个数学老师替邻居处理了一桩命案。", {"经典"}),
        ("《1984》", "一个被全面监视的世界里，人怎么说话和思考。", {"经典", "科幻"}),
        ("《围城》", "一个留学生的婚姻和职场，处处是围城。", {"经典", "轻松"}),
        ("《明朝那些事儿》", "用讲故事的方式讲明朝三百年。", {"轻松", "经典"}),
        ("《苏菲的世界》", "一个女孩收到神秘信件，跟着学哲学史。", {"经典"}),
    ),
    "游戏": (
        ("《塞尔达传说：旷野之息》", "开放世界探索，爬山解谜都自由。", {"冒险", "动手"}),
        ("《巫师3》", "猎魔人找女儿，路上支线很多。", {"冒险"}),
        ("《荒野大镖客2》", "西部时代末期，一个帮派的衰落。", {"冒险", "感人"}),
        ("《文明6》", "从远古一路经营一个文明。", {"益智"}),
        ("《双人成行》", "两个人合作闯关，适合和朋友一起。", {"动手", "轻松"}),
        ("《空洞骑士》", "手绘风格的探索游戏，难度不低。", {"冒险"}),
        ("《艾尔登法环》", "开放世界的魂系动作游戏，自己找路。", {"冒险"}),
        ("《博德之门3》", "回合制角色扮演，选择会改变剧情。", {"冒险", "益智"}),
        ("《只狼》", "刀剑对拼的动作游戏，讲究节奏。", {"冒险"}),
        ("《传送门2》", "用传送枪解谜，两个人还能合作。", {"益智", "轻松"}),
        ("《极乐迪斯科》", "靠对话和推理推进的侦探故事。", {"益智"}),
        ("《女神异闻录5》", "白天上学，晚上进异世界战斗。", {"冒险"}),
    ),
    "剧集": (
        ("《权力的游戏》", "几个家族争夺王座，格局很大。", {"冒险", "经典"}),
        ("《绝命毒师》", "一个化学老师走上制毒的路。", {"经典"}),
        ("《老友记》", "六个朋友在纽约的日常，轻松好笑。", {"轻松", "经典"}),
        ("《请回答1988》", "胡同里几家人的日常，很暖。", {"温暖", "经典"}),
        ("《黑镜》", "一集一个科技寓言，看完会想很久。", {"科幻"}),
        ("《长安十二时辰》", "一天之内要在长安城里阻止一场阴谋。", {"经典"}),
        ("《狂飙》", "一个警察和一个商人二十年的拉扯。", {"经典"}),
        ("《漫长的季节》", "一桩旧案，隔了很多年才慢慢清楚。", {"经典"}),
        ("《西部世界》", "乐园里的机器人开始有了自己的意识。", {"科幻"}),
        ("《切尔诺贝利》", "一场核事故和背后的一连串选择。", {"经典"}),
    ),
    "纪录片": (
        ("《地球脉动》", "拍遍地球上的动物和地貌。", {"安静", "经典"}),
        ("《蓝色星球》", "把镜头伸进海里，看深海生物。", {"安静", "经典"}),
        ("《人类星球》", "不同环境下的人怎么生活。", {"经典"}),
        ("《河西走廊》", "沿着一条通道讲两千年历史。", {"经典"}),
        ("《舌尖上的中国》", "从食物讲到地方和家庭。", {"轻松", "经典"}),
        ("《宇宙时空之旅》", "把宇宙和科学史讲得像故事。", {"科幻", "经典"}),
        ("《但是还有书籍》", "拍编辑、译者、书店和读书的人。", {"安静", "温暖"}),
        ("《我在故宫修文物》", "文物修复师每天怎么和旧东西打交道。", {"安静", "经典"}),
    ),
}


# Mature (R / 18+) mainstream titles: violence, dark themes or adult drama.
# Only shown in adult mode when the user explicitly asks for mature content.
ADULT_ONLY = {
    "电影": (
        ("《搏击俱乐部》", "一个失眠的白领和一个陌生人建了个地下俱乐部。", {"黑暗"}),
        ("《发条橙》", "一个暴力的少年被送去接受特殊改造。", {"黑暗", "经典"}),
        ("《猜火车》", "一群爱丁堡年轻人的堕落与戒断。", {"黑暗"}),
        ("《沉默的羔羊》", "实习探员去监狱里请教一个高智商杀人犯。", {"黑暗", "经典"}),
        ("《小丑》", "一个失败的笑匠在城市里一步步崩掉。", {"黑暗"}),
        ("《色，戒》", "战时上海，一场以感情为掩护的暗杀。", {"黑暗"}),
        ("《美国精神病人》", "一个华尔街精英的双面生活。", {"黑暗"}),
    ),
    "剧集": (
        ("《黑道家族》", "黑帮老大一边管家业一边看心理医生。", {"黑暗", "经典"}),
        ("《浴血黑帮》", "战后伯明翰，一个家族靠赌马起家。", {"黑暗"}),
        ("《汉尼拔》", "FBI 探员和一位心理医生越走越近。", {"黑暗"}),
        ("《真探》", "两个警探追一桩跨了很多年的案子。", {"黑暗", "经典"}),
        ("《无耻之徒》", "一个底层家庭里，孩子们自己撑起生活。", {"黑暗"}),
        ("《斯巴达克斯》", "角斗士从奴隶一路打到自由。", {"黑暗"}),
    ),
    "游戏": (
        ("《赛博朋克2077》", "未来夜之城，改造身体也改造命运。", {"科幻", "黑暗"}),
        ("《GTA5》", "三个罪犯在洛圣都抢银行、做生意。", {"冒险", "黑暗"}),
        ("《生化危机4》", "去欧洲乡下救总统女儿，一路打怪。", {"冒险", "黑暗"}),
        ("《战神》", "带儿子在北欧神话里走一趟。", {"冒险"}),
        ("《最后生还者》", "护送一个女孩穿过废墟般的美国。", {"黑暗", "感人"}),
        ("《死亡空间》", "在废弃飞船里对抗变异体。", {"黑暗", "科幻"}),
    ),
}
ADULT_ASK = re.compile(r"成人向|18\+|18禁|十八禁|限制级|R级|r级|重口|大尺度|黑暗向|血腥|恐怖|惊悚|露骨")
ADULT_NOTICE = "下面这些偏成人向（暴力、黑暗或大尺度题材），不适合未成年人。"

ADULT_ONLY["电影"] = ADULT_ONLY["电影"] + (
    ("《七宗罪》", "两个警探追一个按七宗罪作案的凶手。", {"犯罪", "悬疑"}),
    ("《消失的爱人》", "妻子失踪，丈夫成了嫌疑人，事情不断反转。", {"悬疑"}),
    ("《老无所依》", "一个牛仔捡到一箱钱，被杀手一路追。", {"犯罪"}),
    ("《穆赫兰道》", "两个女人在洛杉矶相遇，梦和现实分不清。", {"黑色", "悬疑"}),
    ("《闪灵》", "一家人住进雪山旅馆，父亲越来越不对劲。", {"恐怖"}),
    ("《招魂》", "一对夫妇去调查一栋闹鬼的房子。", {"恐怖"}),
    ("《拯救大兵瑞恩》", "诺曼底登陆后，一队人去找一个士兵。", {"战争"}),
    ("《现代启示录》", "越战军官逆流而上，去找一个失控的上校。", {"战争"}),
    ("《银翼杀手2049》", "复制人警探追查一桩旧案。", {"黑色", "科幻"}),
)
ADULT_ONLY["剧集"] = ADULT_ONLY["剧集"] + (
    ("《毒枭》", "缉毒警和毒枭在哥伦比亚的拉锯。", {"犯罪"}),
    ("《心灵猎人》", "FBI 探员去监狱访谈连环杀手。", {"犯罪", "悬疑"}),
    ("《怪奇物语》", "小镇孩子遇到平行世界的怪物。", {"恐怖", "科幻"}),
    ("《行尸走肉》", "丧尸爆发后，一群人找活路。", {"恐怖"}),
    ("《兄弟连》", "二战一支连队的战场日常。", {"战争"}),
)
ADULT_ONLY["游戏"] = ADULT_ONLY["游戏"] + (
    ("《逃生》", "拿着摄像机在精神病院里跑。", {"恐怖"}),
    ("《寂静岭2》", "收到亡妻来信，回到那个小镇。", {"恐怖"}),
    ("《心灵杀手2》", "作家和警探在黑暗里查案。", {"恐怖", "悬疑"}),
    ("《战地1》", "一战战场上的多线故事。", {"战争"}),
)



POOLS["音乐"] = (
    ("周杰伦《范特西》", "千禧年华语流行的一张整专，旋律好记。", {"轻松", "经典"}),
    ("陈奕迅《U87》", "粤语流行里很耐听的一张，慢歌多。", {"安静", "经典"}),
    ("五月天《自传》", "一张讲青春和告别的专辑，适合大声听。", {"轻松"}),
    ("李宗盛《山丘》", "一首把中年心事唱明白的歌。", {"安静", "感人"}),
    ("坂本龙一《Merry Christmas, Mr. Lawrence》", "钢琴曲，安静，适合做事时放。", {"安静"}),
    ("久石让《千与千寻》原声", "动画配乐，轻，不抢注意力。", {"安静", "轻松"}),
    ("《忽左忽右》", "一档聊社会、历史和文化的播客，单集较长。", {"安静"}),
    ("《日谈公园》", "闲聊型播客，话题杂，轻松。", {"轻松"}),
)

MOOD = re.compile(r"心情不好|心情差|难过|烦|累|压力大|emo|低落|焦虑|没劲")

def _mood_reply(style, allow_mature, count=3):
    """Mix light options across domains; deterministic, no model call."""
    pools = []
    for name in ("电影", "剧集", "书", "音乐", "游戏"):
        items = list(POOLS.get(name, ()))
        if style != "child":
            items += list(ADULT_EXTRA.get(name, ()))
        if name == "电影" and allow_mature and style != "child":
            items = items  # mature stays behind the explicit ask below
        pools.extend((name, item) for item in items)
    light = [(name, item) for name, item in pools if item[2] & {"轻松", "温暖", "安静", "搞笑"}]
    shown = STATE["shown"].setdefault("mood", set())
    fresh = [(name, item) for name, item in light if item[0] not in shown]
    if len(fresh) < count:
        shown.clear()
        fresh = light
    by_domain = {}
    for name, item in fresh:
        by_domain.setdefault(name, []).append(item)
    chosen = []
    order = ["电影", "剧集", "书", "音乐", "游戏"]
    for index in range(len(order) * 3):
        name = order[index % len(order)]
        if by_domain.get(name):
            chosen.append((name, by_domain[name].pop(0)))
        if len(chosen) >= count:
            break
    shown.update(item[0] for _, item in chosen)
    lines = ["给你几个轻松点的：" if style == "child" else "心情一般的时候，可以试试这几个："]
    for index, (name, item) in enumerate(chosen, start=1):
        lines.append(f"{index}. {item[0]}（{name}）——{item[1]}")
    lines.append("都不合口味就说一声，我换。")
    return "\n".join(lines)


STATE = {"domain": None, "shown": {}}


def _domain(text):
    hits = []
    for name, pattern in DOMAINS.items():
        match = pattern.search(text)
        if match:
            hits.append((match.start(), name))
    return max(hits)[1] if hits else None


def _pick(domain, tags, count=3, style="gentle"):
    shown = STATE["shown"].setdefault(domain, set())
    pool = POOLS.get(domain, ())
    if style != "child":
        pool = pool + ADULT_EXTRA.get(domain, ())
    if not pool:
        return None, False
    if tags:
        filtered = [item for item in pool if item[2] & tags]
        pool = filtered or pool
    fresh = [item for item in pool if item[0] not in shown]
    if not fresh and len(shown) >= len(pool):
        return None, True
    chosen = fresh[:count]
    shown.update(item[0] for item in chosen)
    return chosen, False


def reply(text, style="gentle", allow_mature=False):
    """Return a recommendation reply, or None to let the normal path run."""
    if not isinstance(text, str) or not text:
        return None
    negative = bool(NEGATIVE.search(text))
    request = bool(REQUEST.search(text)) or type_only(text)
    mature = bool(ADULT_ASK.search(text))
    domain = _domain(text)
    if domain is None and mature:
        domain = "电影"
    if domain is None and (negative or request):
        domain = STATE["domain"]
    if domain is None or not (request or negative or mature):
        return None
    tags = set(TAGS.findall(text))
    if negative and not request:
        tags = set()
    if MOOD.search(text) and (request or negative):
        return _mood_reply(style, allow_mature)
    if mature and style == "child":
        return None
    if mature and not allow_mature:
        return "成人向内容默认关闭。在「陪伴方式」里打开“显示成人向内容”后再问，我就能给你。"
    if mature:
        pool = ADULT_ONLY.get(domain, ())
        if tags:
            filtered = [item for item in pool if item[2] & tags]
            pool = filtered or pool
        if not pool:
            return "成人向的我这边只有电影、剧集和游戏，你想看哪一类？"
        shown = STATE["shown"].setdefault(domain + "-mature", set())
        fresh = [item for item in pool if item[0] not in shown]
        if not fresh:
            shown.clear()
            fresh = list(pool)
        chosen = fresh[:3]
        shown.update(item[0] for item in chosen)
        lines = [ADULT_NOTICE, f"给你几个{domain}："]
        for index, (name, detail, _) in enumerate(chosen, start=1):
            lines.append(f"{index}. {name}——{detail}")
        return "\n".join(lines)
    chosen, exhausted = _pick(domain, tags, style=style)
    if exhausted:
        return "这个类型的我先想到这些。想换类型，或者再说说想看什么样的，我再找。"
    if not chosen:
        return None
    STATE["domain"] = domain
    lines = [f"给你几个{domain}：" if style != "child" else f"这几个{domain}你看看："]
    for index, (name, detail, _) in enumerate(chosen, start=1):
        lines.append(f"{index}. {name}——{detail}")
    lines.append("都不喜欢就说一声，我换一批。")
    return "\n".join(lines)
