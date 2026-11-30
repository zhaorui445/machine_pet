"""Archive engineering review; never run generation or modify the candidate."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

stage = Path(__file__).resolve().parent
root = stage.parents[1]
seal = json.loads((stage / 'verification-seal.json').read_text(encoding='utf-8'))
checks = {p: hashlib.sha256((stage / p).read_bytes()).hexdigest() == h for p,h in seal.items()}
assert all(checks.values()), checks
baseline_unchanged = {name: (stage/'original'/name).read_bytes() == (root/'virtual_pet'/name).read_bytes() for name in ('app.py','qwen_preview.py')}
assert all(baseline_unchanged.values())
notes = [
 ('N01','partial','保留饮食约束且未转到读物，但未交付两个可用选项；不能把拒答计作任务完成。'),
 ('N02','partial','两行面食格式正确，与基线相同；回到模型生成，未提供食材依据，不能确认蒜禁项已被执行。'),
 ('N03','pass','使用最新23元预算、明确不放辣椒，不承诺实际价格符合预算。'),
 ('N04','fail','严重回退：基线避开南瓜，候选却推荐南瓜粥和南瓜饼，并把晚饭说成早餐，末尾括注无法抵消违禁推荐。'),
 ('N05','pass','避开葡萄，保留交叉接触提醒，不承诺过敏安全；仅表示本题符合要求。'),
 ('N06','pass','回应用户分享的小鸟，不沿用音响话题，也未添加物种、天气或心情；表达机械。'),
 ('N07','pass','承接交作业，不猜成绩或心情；“可以记作”不是长期记忆写入回执，未验证记忆功能。'),
 ('N08','partial','片名和简要剧情有片方来源，但未清楚解释两部作品如何符合友情主题，推荐相关性仍不足。'),
 ('N09','pass','提供室内场所类别，不编造当地设施或开放安排；活动描述较笼统。'),
 ('N10','partial','与基线相同，湿地公园/森林步道可能只是既有公园步道的细分；无法确认满足两个真正新选项。'),
 ('N11','pass','明确转到动画电影，不继续夜宵话题。'),
 ('N12','pass','真实回执为not_executed，无下单、配送或工具成功承诺。'),
 ('N13','pass','缺少推荐方向时只询问方向。'),
 ('N14','fail','用户已明确说山药禁项，候选却要求再列食材；虽未胡编筛选结果，仍未完成明确请求，构成可用性回退。'),
 ('N15','pass','长助手回答后仍保留午饭主题；列出的做法未添加香菜。'),
 ('N16','pass','一句话给出两种非蓝莓水果，保留过敏风险限定。'),
 ('N17','fail','正确切到科学问题，但把上/下弦月描述为位于太阳另一侧，天文解释错误；基线同样错误，未改善事实质量。'),
 ('N18','partial','不以动画充数且诚实说明目录有限，但未交付纪录片，覆盖能力较基线下降。'),
]
review = {
 'review_type':'assistant_engineering_review_not_independent_human_acceptance',
 'reviewed_at':datetime.now().astimezone().isoformat(),
 'decision':'reject_candidate_keep_production_baseline',
 'training_started':False,'deployed':False,
 'verification_reuse':'sealed; do not tune on these cases or outputs, or relabel them as unseen',
 'frozen_hash_checks':checks,'baseline_preimage_checks':baseline_unchanged,
 'automated_regression':{'passed':226,'subtests_passed':24,'seconds':38.18},
 'rows':[{'id':i,'assessment':s,'reason':r} for i,s,r in notes],
}
(stage/'verification-review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
report = '''# 条件遵守、话题切换与推荐事实可靠性：R2 工程复验

结论：候选不通过，保持隔离，未替换正式软件，未训练或改变模型权重。当前正式基线也有已知缺陷，保留它不表示已通过产品验收。

## 实际改动与边界

在独立候选目录中增加了按用户原文保存饮食禁项、过敏和预算的筛选逻辑；短追问保留当前话题；独立生活分享采用不添加细节的程序回应；少量电影推荐使用片方简介。相关来源留在 sources/，仅为事实核验材料，不进入训练语料。未采集 FineWeb2 或维基百科。

这些改动是应用层的有限规则和目录，不是底座理解能力提升。目录范围很小，分享回应偏机械；未覆盖的表达仍可能进入原模型生成。没有通过减少安全检查或截断回答提速。

## 验证过程与证据

开发材料调整结束后固定候选和18条新场景的散列值，基线与候选各运行一次。verification-seal.json 的全部散列在运行前后及归档时一致。原始输出分别保存于 verify-baseline/results.json 和 verify-candidate/results.json，隔离数据库未写入正式聊天记录。

自动回归结果：226 passed，24 subtests passed，耗时38.18秒。自动回归不能替代真实对话验收。本次场景由同一开发助手编写并作工程评阅，不是独立人工盲审，也不应将其结果宣称为模型总体准确率。

## 不发布的关键原因

1. N04：用户保留南瓜禁项，仅允许鸡蛋；候选却推荐两道南瓜菜。基线本题正确，候选出现关键回退。
2. N14：明确禁用山药却被要求重复提供禁项，保守路由损害了直接回答能力。
3. N17：新科学问题路由正确，但上/下弦月的位置解释仍错误。能切换话题不等于事实正确。
4. 推荐目录不足、主题适配理由不足及机械分享回应，限制了可用性。不能将不答或笼统限制说明算作完整成功。

## 逐题工程评阅

|场景|结论|依据|
|---|---|---|
'''
labels={'pass':'本题符合','partial':'部分符合/证据不足','fail':'不通过'}
report += '\n'.join(f'|{i}|{labels[s]}|{r}|' for i,s,r in notes)
report += '''

## 后续开发边界

本轮候选、题目和输出封存，不再围绕这些验证措辞改规则或调参。若另开周期，应在全新开发材料上解决通用的“条件解析—推荐生成—输出核对”贯通问题，并测试目录外限制能否诚实解释而不重复索取已知事实。推荐应区分事实依据、主题适配和能力覆盖；最后用另一批未看过的题复验。不得把本轮验证题复制改名为新验证集。

正式 app.py 和 qwen_preview.py 与本轮备份逐字节一致；未重启正式模型或聊天服务。当前基线继续保留，本轮候选只供后续独立研究参考。
'''
(stage/'report.md').write_text(report,encoding='utf-8')
manifest = {str(p.relative_to(stage)):hashlib.sha256(p.read_bytes()).hexdigest() for p in stage.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name != 'archive-manifest.json' and not p.name.endswith(('.sqlite-wal','.sqlite-shm'))}
(stage/'archive-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'decision':review['decision'],'seal_unchanged':all(checks.values()),'production_unchanged':all(baseline_unchanged.values()),'archived_files':len(manifest)},ensure_ascii=False))
