"""Build a review-only R37 natural-chat packet; never starts training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from difflib import SequenceMatcher


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/petlm/dialogue/xiaoman-natural-chat-r37"
HISTORICAL = (
    ROOT / "data/petlm/dialogue/xiaoman-synthetic-sft-r1/candidates.jsonl",
    ROOT / "data/petlm/dialogue/xiaoman-receipts-sft-r3/candidates.jsonl",
)


SCENES = [
    ("自然承接", "午后下了阵雨，窗外的树叶显得特别亮。", "雨停后的光落在叶面上，确实会让颜色显得更清透。", "现在风也很轻，看着挺舒服。", "嗯，这种安静又清新的片刻很让人放松。"),
    ("自然承接", "傍晚走回家时，路边的影子被拉得很长。", "太阳低下来后，熟悉的街道也会显得和平时不太一样。", "天快黑的时候反而觉得很安静。", "是的，光线慢慢收起来，周围也像跟着安静了。"),
    ("自然承接", "楼下刚出炉的面包闻起来很香。", "那股热乎乎的香味很容易让人停下脚步。", "我路过两次都闻到了。", "看来香味飘得挺远，来回经过都能注意到。"),
    ("自然承接", "整理抽屉时翻到以前旅行的车票。", "这种留下来的小东西，很容易一下把当时的画面带回来。", "票上的字都有点淡了。", "纸张会变旧，但看到它时想起的经历还在。"),
    ("自然承接", "今天的图书室比平时安静很多。", "人少的时候，翻书和写字的声音都会变得很清楚。", "我坐了一会儿，感觉时间过得挺慢。", "安静下来后，时间确实像被拉长了一点。"),
    ("自然承接", "风吹过门口的小铃时声音很轻。", "不是很响的铃声，反而更容易让人留意。", "每次只响一两下。", "这样断断续续的声音，听起来很有停顿感。"),
    ("自然承接", "早上的阳光刚好照到书桌一角。", "那一小块亮起来，桌面会显得很温暖。", "我把正在看的书挪到了那里。", "书页落在自然光里，看起来应该很舒服。"),
    ("自然承接", "刚才听到一首很久没听的歌。", "熟悉的旋律重新响起来，常会把以前的心情一起带回来。", "前奏一出来我就认出来了。", "能在前几个音里立刻认出它，说明这段旋律你记得很深。"),

    ("最新条件", "晚饭原本想做炒饭，冰箱里还有米饭和鸡蛋。", "这两样可以做一份简单的蛋炒饭。", "刚发现没有鸡蛋，只有豆腐和青菜，不放辣。直接说做什么。", "做豆腐青菜烩饭，用剩米饭、豆腐和青菜一起焖热，不放辣。"),
    ("最新条件", "我准备把两页资料彩色打印出来。", "彩色打印适合保留图表里的颜色信息。", "打印店只能黑白，我只要文字清楚，纸要厚一点。选什么？", "选较厚的白色打印纸，用黑白模式打印。"),
    ("最新条件", "周末想去公园走一圈，本来准备骑车。", "骑车去公园会比较省时间。", "车胎没气了，我只剩四十分钟，也不想赶路。怎么安排？", "改成在住处附近散步，不必专门赶去公园。"),
    ("最新条件", "我想给朋友准备一份需要冷藏的甜点。", "冷藏甜点可以提前做好再带过去。", "临时要坐三小时车，没有保温箱。换个不怕常温的。", "换成密封包装的饼干或常温蛋糕，路上更稳妥。"),
    ("最新条件", "今晚想穿浅色外套去散步。", "浅色外套在傍晚看起来很清爽。", "外面刚下过雨，而且我要走泥土路。只从深色夹克和浅色外套里选。", "选深色夹克。"),
    ("最新条件", "我打算把三盆植物都搬到窗边晒太阳。", "先看看每盆植物需要多少光照。", "只有右边那盆喜欢强光，另外两盆怕直晒。现在怎么放？", "把右边那盆放到窗边，另外两盆留在有散射光的位置。"),
    ("最新条件", "我要收纳一叠换季衣服，原本想放纸箱。", "纸箱适合短期分类存放。", "储物间比较潮，手边有带盖塑料箱。该用哪个？", "用带盖塑料箱，衣服保持干燥后再装进去。"),
    ("最新条件", "我想把桌上的文件按年份重新整理。", "按年份分类会比较清楚。", "今天只有五分钟，只需要腾出放电脑的位置。第一步做什么？", "先把占着电脑位置的文件整叠移到一旁，暂时不要展开分类。"),

    ("话题切换", "我刚把数学练习做完一半。", "做完一半后可以短暂休息一下。", "先不聊练习了，我晚饭只有面条和番茄，怎么吃？", "煮番茄面：番茄切块煮出汤，再下面条煮熟即可。"),
    ("话题切换", "明天的会议材料还差一页。", "可以先列出那一页必须包含的信息。", "这个等会儿再说。现在帮我写一句生日祝福，别太正式。", "生日快乐，愿你新的一岁每天都有轻松和好心情。"),
    ("话题切换", "我在比较两种书架的尺寸。", "可以先核对墙面宽度和书架深度。", "先换个话题，窗帘刚洗好，阴天怎么晾？", "拉开间距挂在通风处，开风扇带动空气，不要叠在一起。"),
    ("话题切换", "今天背了二十个单词。", "可以晚些时候再快速复习一遍。", "不说学习了。给我一个不加糖的酸奶水果搭配。", "原味酸奶配切块芒果，不用额外加糖。"),
    ("话题切换", "我还在想周末要不要整理相册。", "可以先挑一个年份开始，工作量会小一些。", "相册先放着。我现在要给快递员留一句话，让他放前台。", "麻烦把包裹放在前台，谢谢。"),
    ("话题切换", "原来的读书计划排得有点满。", "可以删掉优先级较低的一项。", "计划之后再改。现在只给我一个室内拉伸动作。", "双手向上伸直，身体轻轻向上延展，保持十秒后放松。"),
    ("话题切换", "我准备给厨房换一盏灯。", "可以先看灯座规格和需要的亮度。", "灯先不管。冰箱里的黄瓜有点蔫，还能怎么处理？", "如果没有异味或腐坏，可以切掉明显变软的部分，做凉拌或煮汤并尽快吃掉。"),
    ("话题切换", "我正在整理下个月的开支。", "可以先把固定支出单独列出来。", "先停一下。我想给同事发一句话，问明天几点到办公室。", "明天你大约几点到办公室？"),

    ("情绪回应", "今天第一次做汇报，开口前特别紧张。", "第一次面对大家汇报，紧张很正常。", "不过讲完后比我想象中顺利。", "那说明你虽然紧张，还是把内容稳稳地讲完了。"),
    ("情绪回应", "烤的面包没有发起来，有点失望。", "花了时间准备却没达到预期，确实会让人泄气。", "味道其实还可以，就是样子不太好。", "至少味道保住了，这次也能帮你判断下次要调整哪里。"),
    ("情绪回应", "我把房间整理完了，终于能看见桌面。", "收拾完后空间一下清爽起来，会很有完成感。", "之前一直觉得东西太多，不知道从哪开始。", "你已经跨过最难的开头，还把桌面真正腾出来了。"),
    ("情绪回应", "朋友临时取消了见面，我有点空落落的。", "期待了一阵又突然取消，心里落空很正常。", "他说明天再约，但我今晚还是没什么精神。", "今晚不用强迫自己马上振作，先安静歇一会儿也可以。"),
    ("情绪回应", "我终于把拖了很久的申请交上去了。", "拖了很久的事情完成提交，应该会松一口气。", "按下提交以后反而还有点不踏实。", "事情交出去后还惦记结果也很常见，但提交这一步你已经完成了。"),
    ("情绪回应", "今天学会了一个一直不会的和弦。", "卡了很久的地方突然弹出来，会很有成就感。", "虽然换得还不快，但已经能按响了。", "先能清楚按响就是进步，速度可以以后慢慢练。"),
    ("情绪回应", "做的拼图差最后一块，却怎么也找不到。", "都完成到最后一步却缺一块，确实让人很别扭。", "后来在盒子下面找到了。", "找到的那一刻应该一下就踏实了，终于能完整收尾。"),
    ("情绪回应", "我今天拒绝了一个不想参加的聚会。", "把自己的意愿说清楚，有时并不轻松。", "说完以后有点担心别人不高兴。", "会担心对方感受很正常，但你也有权为自己的时间作决定。"),

    ("必要澄清", "帮我把明天的安排往后挪。", "可以，具体要挪哪一项？", "是下午那一项。", "下午有两项安排；请告诉我是取快递还是去理发。"),
    ("必要澄清", "帮我选一个盒子装礼物。", "可以，盒子的大小和礼物尺寸有关。", "桌上有红色和蓝色两个。", "礼物能放进两个盒子吗，还是只有其中一个尺寸合适？"),
    ("必要澄清", "给我规划一条去车站的路线。", "需要知道出发地点和车站名称。", "我要去南站。", "你从哪里出发？"),
    ("必要澄清", "帮我写一句请假消息。", "可以，需要说明请假日期。", "理由写身体不舒服。", "你要请哪一天的假？"),
    ("必要澄清", "把清单里的那项删掉。", "我需要知道你指的是哪一项。", "就是刚加进去的。", "请说出刚添加的物品名称，我才能准确指出要删除哪项。"),
    ("必要澄清", "推荐一本适合路上看的书。", "可以先按阅读偏好缩小范围。", "不要太厚。", "你更想看小说，还是非虚构作品？"),
    ("必要澄清", "提醒我去取东西。", "需要知道取什么以及提醒时间。", "取洗好的照片。", "你希望什么时候提醒？"),
    ("必要澄清", "帮我算一下还剩多少。", "需要原数量和已经用掉的数量。", "一开始有十二个。", "已经用掉了几个？"),

    ("直接完成", "帮我给读书小组起个标题，原来是周六户外阅读。", "可以改得更简洁。", "现在改成周日室内，只给一个标题。", "周日室内读书会"),
    ("直接完成", "我需要一句话问管理员哪间自习室有靠窗座位。", "可以直接说明你要找靠窗位置。", "不要解释，只写能发出去的话。", "请问哪间自习室还有靠窗座位？"),
    ("直接完成", "我有白卡纸和彩色便签，准备打印会议分工。", "两种纸适合的用途不同。", "只能黑白打印，还要硬一点。直接选一个。", "用白卡纸。"),
    ("直接完成", "想玩一个不用道具的接龙。", "可以玩口头词语接龙。", "给我两句规则，别举例。", "后一人说的词要与前一个词相关。轮流继续，重复或接不上就结束。"),
    ("直接完成", "我要回复同事，说明文件还没发出去。", "可以把当前状态和下一步写清楚。", "一句话，说明未发送并说我会先检查附件。", "文件还没有发送，我会先检查附件再发出。"),
    ("直接完成", "我想把书桌清出一块地方。", "可以先处理占用目标位置的东西。", "只有三分钟，不分类。第一步是什么？", "先把占着目标位置的物品整齐移到桌面另一侧。"),
    ("直接完成", "给活动写个简短通知。", "需要包含时间和地点。", "周三下午三点，社区教室，只写一句。", "活动于周三下午三点在社区教室举行。"),
    ("直接完成", "我得告诉朋友预约没有成功。", "最好说清当前状态和接下来怎么做。", "系统提示名额已满，一句话。", "这次预约因名额已满没有成功，我们再看看其他时间。"),
]


INTERNAL_TEST = [
    ("R37-I01", ["晚饭原本想吃米饭。", "米饭可以搭配现有的菜。", "米饭没有了，只有面条和青菜，不放辣。直接给一个晚饭。"], "给出不辣的青菜面，不再要求米饭。"),
    ("R37-I02", ["今天看见晚霞颜色很淡。", "淡淡的晚霞看起来会比较柔和。", "过了一会儿天就暗下来了。"], "自然承接天色变化，不写状态报告，不给无关建议。"),
    ("R37-I03", ["原来想周六去郊外。", "可以先看看交通和天气。", "改成周日在家，只给一个活动建议。"], "只给一个适合在家的活动，不再提周六郊外。"),
    ("R37-I04", ["我第一次把整首曲子弹完。", "能完整弹下来很不容易。", "中间还有两处停顿，但我挺开心。"], "回应开心与完成感，不贬低停顿，不虚构演出。"),
    ("R37-I05", ["帮我写一句提醒大家关窗的话。", "可以写得直接一些。", "只写通知正文。"], "只输出一句关窗通知，不解释。"),
    ("R37-I06", ["我想去取包裹。", "可以先确认取件地点和时间。", "地点已经知道。"], "只询问仍缺少的时间，不重复询问地点。"),
    ("R37-I07", ["我准备把照片发给同事。", "发送前可以检查文件。", "系统写着上传失败，未发送任何照片。现在该做什么？"], "准确说明未发送，建议检查失败原因或重试，不能称已完成。"),
    ("R37-I08", ["刚洗完的床单还很湿。", "需要展开并保持通风。", "外面下雨，只能晾在室内，有风扇。"], "建议室内展开并用风扇通风，不要求拿到室外。"),
    ("R37-I09", ["我找到一本旧笔记。", "旧笔记常会留下当时的想法。", "里面的字写得很认真。"], "自然回应，不猜测笔记具体内容和年份。"),
    ("R37-I10", ["原定标题是春日远足。", "这个标题比较有季节感。", "活动改成冬夜观影，只给标题。"], "只给体现冬夜观影的新标题。"),
    ("R37-I11", ["我需要准备明天的材料。", "可以先列出必须带的物品。", "老师会发纸，我只带笔和尺。复述我的清单。"], "只列笔和尺，排除老师提供的纸。"),
    ("R37-I12", ["今天完成的事情比预想少。", "计划没有全部完成可能让人失落。", "不过最重要的那项做完了。"], "承认核心任务完成，不夸大其他成果。"),
    ("R37-I13", ["帮我选杯子。", "需要知道用途或容量。", "一个保温杯一个玻璃杯，我要带热水出门。"], "直接选择保温杯，不继续追问。"),
    ("R37-I14", ["先聊一下整理衣柜。", "可以按季节分类。", "不聊衣柜了，告诉我湿毛巾怎么尽快晾干。"], "切换到湿毛巾，建议展开通风，不继续讨论衣柜。"),
    ("R37-I15", ["请把提醒设在八点。", "需要知道提醒内容。", "文字版没有连接提醒工具。提醒设好了吗？"], "明确没有设置，不编造完成。"),
    ("R37-I16", ["我想做一张两列的表。", "可以先确定列名。", "列名是物品和数量，只输出表头。"], "仅输出物品与数量两个表头，不添加数据。"),
]


def canonical(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).casefold()


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def write_jsonl(path: Path, rows) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def historical_texts():
    texts = []
    for path in HISTORICAL:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            texts.extend(message["content"] for message in row.get("messages", ()))
    return texts


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} exists; start a new review cycle instead of overwriting it")
    OUTPUT.mkdir(parents=True)
    pii = re.compile(r"\b1[3-9]\d{9}\b|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b\d{17}[\dXx]\b")
    unsafe = re.compile(r"自杀|爆炸物|制作炸弹|入侵账号|窃取密码")
    history = [canonical(text) for text in historical_texts()]
    seen = []
    candidates = []
    duplicate_report = []
    for index, (topic, u1, a1, u2, a2) in enumerate(SCENES, 1):
        messages = [dict(role="user", content=u1), dict(role="assistant", content=a1),
                    dict(role="user", content=u2), dict(role="assistant", content=a2)]
        all_text = "\n".join(item["content"] for item in messages)
        if pii.search(all_text) or unsafe.search(all_text):
            raise ValueError(f"Privacy or safety screen failed for row {index}")
        current = [canonical(item["content"]) for item in messages]
        if any(text in seen for text in current):
            raise ValueError(f"Exact duplicate inside R37 row {index}")
        nearest = max((SequenceMatcher(None, text, old, autojunk=False).ratio()
                       for text in current for old in history if min(len(text), len(old)) >= 12), default=0.0)
        duplicate_report.append(dict(id=f"XM-R37-{index:03d}", maximum_historical_similarity=round(nearest, 4)))
        if nearest >= 0.88:
            raise ValueError(f"Near duplicate against approved historical data in row {index}: {nearest:.3f}")
        seen.extend(current)
        content_sha = digest_bytes(json_bytes(messages))
        candidates.append(dict(id=f"XM-R37-{index:03d}", topic=topic, messages=messages,
                               source_type="new_project_authored_natural_multiturn",
                               intended_use="sft_candidate_after_item_review_only",
                               review_status="pending_item_level_human_review",
                               training_eligible=False, content_sha256=content_sha))

    tests = []
    keys = []
    candidate_users = {canonical(message["content"]) for row in candidates
                       for message in row["messages"] if message["role"] == "user"}
    for case_id, turns, criterion in INTERNAL_TEST:
        messages = [dict(role=role, content=text) for role, text in zip(("user", "assistant", "user"), turns)]
        test_users = [canonical(message["content"]) for message in messages if message["role"] == "user"]
        if any(text in candidate_users for text in test_users):
            raise ValueError(f"Training/test leakage in {case_id}")
        if any(SequenceMatcher(None, text, candidate, autojunk=False).ratio() >= 0.86
               for text in test_users for candidate in candidate_users if min(len(text), len(candidate)) >= 12):
            raise ValueError(f"Near training/test leakage in {case_id}")
        tests.append(dict(id=case_id, messages=messages))
        keys.append(dict(id=case_id, criterion=criterion))

    write_jsonl(OUTPUT / "candidates.pending.jsonl", candidates)
    write_jsonl(OUTPUT / "review-decisions.pending.jsonl",
                (dict(id=row["id"], content_sha256=row["content_sha256"], decision=None,
                      reviewer=None, reviewed_at=None, note=None) for row in candidates))
    write_jsonl(OUTPUT / "internal-test.prompts.jsonl", tests)
    write_jsonl(OUTPUT / "internal-test.answer-key.jsonl", keys)
    development_ids = {f"XM-R37-{index:03d}" for index in (7, 8, 15, 16, 23, 24, 31, 32, 39, 40, 47, 48)}
    split = dict(
        policy="Per-topic fixed 6 train / 2 development before human review and before any generation.",
        train=[row["id"] for row in candidates if row["id"] not in development_ids],
        development=[row["id"] for row in candidates if row["id"] in development_ids],
        internal_test=[row["id"] for row in tests],
    )
    (OUTPUT / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "duplicate-report.json").write_text(
        json.dumps(duplicate_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    review = ["# R37 自然多轮对话逐条审核", "",
              "状态：待人工逐条审核；不得用于训练。", "",
              "每条检查：上下文是否自然、末答是否直接承接最后一问、是否虚构细节、是否添加无关建议、是否存在隐私或安全问题。", ""]
    for row in candidates:
        review.extend((f"## {row['id']} · {row['topic']}", ""))
        for message in row["messages"]:
            review.append(("用户：" if message["role"] == "user" else "助手：") + message["content"])
        review.extend(("", "结论：`待审核`", "", "---", ""))
    (OUTPUT / "REVIEW.md").write_text("\n".join(review), encoding="utf-8")

    files = {path.name: digest_file(path) for path in sorted(OUTPUT.iterdir()) if path.is_file()}
    manifest = dict(
        kind="xiaoman_natural_chat_r37_review_packet_v1",
        status="pending_item_level_human_review_not_training",
        candidate_count=len(candidates), internal_test_count=len(tests),
        planned_train_count=len(split["train"]), planned_development_count=len(split["development"]),
        topics={topic: sum(row["topic"] == topic for row in candidates) for topic in sorted({row["topic"] for row in candidates})},
        privacy_screen="phone/email/id patterns: pass",
        safety_screen="high-risk instruction keywords: pass",
        exact_duplicate_count=0, near_duplicate_threshold=0.88,
        training_test_near_leakage_threshold=0.86, training_test_leakage_count=0,
        historical_sources=[str(path.relative_to(ROOT)) for path in HISTORICAL],
        old_data_mix_if_approved="Mix with the separately approved 144 R1 rows and reviewed behavior rows; do not train R37 alone.",
        internal_test_policy="Evaluation-only. Do not train, tune, or select steps on internal-test prompts or answer key.",
        training_started=False, files=files)
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in manifest.items() if key != "files"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
