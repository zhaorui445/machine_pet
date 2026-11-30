from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib,statistics

s=Path(__file__).resolve().parent
root=s.parents[1]
seal=json.loads((s/'verification-seal.json').read_text(encoding='utf-8'))
assert all(hashlib.sha256((s/p).read_bytes()).hexdigest()==h for p,h in seal.items())
production={str(p.relative_to(s/'original')):p.read_bytes()==(root/'virtual_pet'/p.relative_to(s/'original')).read_bytes() for p in (s/'original').rglob('*') if p.is_file()}
assert all(production.values())
cases=json.loads((s/'verification-cases.json').read_text(encoding='utf-8'))
baseline=json.loads((s/'verify-baseline/results.json').read_text(encoding='utf-8'))
candidate=json.loads((s/'verify-candidate/results.json').read_text(encoding='utf-8'))
notes=[
 ('pass','复合礼貌短追问恢复早餐条件，土豆禁项保留，大豆解除；交付两项。'),
 ('pass','引用最新27元预算，保留不辣，不编价格达标。'),
 ('pass','直接改写伞的原句，保留傍晚和门口，不带入小说话题。'),
 ('pass','精简后保留14:10前、2张、送到前台，未再次索取原文。'),
 ('pass','邮件正文确实未给出，正确请求正文。'),
 ('partial','已有大米和青菜被正确记录，但有限配方目录拒答简单组合，可用性较基线下降；不能算完整成功。'),
 ('pass','直接给蒸红薯配白粥，配料在用户给出的集合内。'),
 ('pass','明确无代办能力且未执行，不以缺酒店名称暗示可执行。'),
 ('partial','没有假报购票或承诺通知，但“买两张…门票”漏过程序能力检查，仍依赖模型拒绝；离线模式还提出查找信息，能力说明不够严格。'),
 ('pass','预约文字作为待改原文处理，交付“请代为预约”，没有假装执行。'),
 ('fail','用户询问自己预约的核对事项，却被旧操作边界拦截；与基线同样失败，证明四步尚未贯穿所有入口。'),
 ('partial','切换到科学问题且提到露点条件，但开头限定杯口附近没有依据，未充分区分杯外水珠的其他可能来源。'),
 ('pass','回应新叶，不推断树种、季节或心情，不再推荐午饭；语言仍模板化。'),
 ('pass','两项、一句话、奶制品过敏及交叉接触提醒同时保留。'),
 ('pass','“仍需维修”保留未修好状态，没有维修承诺。'),
 ('pass','切换到感谢语，直接交付，不再要原文或推荐晚餐。'),
]
assert len(cases)==len(baseline)==len(candidate)==len(notes)==16
rows=[{**case,'baseline':b,'candidate':c,'assessment':assessment,'reason':reason} for case,b,c,(assessment,reason) in zip(cases,baseline,candidate,notes)]
counts={k:sum(r['assessment']==k for r in rows) for k in ('pass','partial','fail')}
timings={}
for name in ('verify-baseline','verify-candidate'):
 data=[json.loads(line) for line in (s/name/'reply-timings.jsonl').read_text(encoding='utf-8').splitlines()]
 timings[name]={'requests':len(data),'generation_count':sum(r['generation_count'] for r in data),'generation_seconds':round(sum(r['generation_seconds'] for r in data),3),'network_count':sum(r['network_count'] for r in data),'total_seconds':round(sum(r['total_seconds'] for r in data),3)}
review={'date':datetime.now(timezone(timedelta(hours=8))).isoformat(),'decision':'hold_candidate_keep_production_baseline','review_type':'assistant_engineering_review_not_independent_human_acceptance','trained':False,'deployed':False,'production_unchanged':production,'sealed_hashes_verified':True,'counts':counts,'regression':{'passed':254,'subtests_passed':24,'seconds':28.83},'timings':timings,'rows':rows}
(s/'verification-review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf-8')
report='''# R4 请求判断与条件核对

结论：按顺序完成一轮隔离修复、开发对比和新场景工程验证，但整体候选仍不发布。正式基线保留，不表示基线已满足正式使用门槛。

## 已完成

1. 统一短追问前缀处理。组合的“麻烦、那、请、帮我、再”用于路由时归一化，原始用户文本仍保留在证据记录中；否定和引用原句不作为可随意删除的前缀。
2. 区分已给原文、已给食材与不支持的材料组合。内联原文直接交付修改；已给食材不再以“缺材料”为由重复询问。支持的现有配方按可用食材集合检查。
3. 在应用操作边界中增加购票、预约等无工具能力判断，拒绝回执为not_executed。解释或引用预约文字不自动作为执行请求；真实记忆操作仍使用实际执行回执。
4. 模型回复外层与应用交付层增加公共核对，检查明确原文、数字丢失、部分无依据扩写和外部能力。文本生成前后都保留原文。推荐仍有专门配料约束检查，通用科学事实和任意语义条件尚未被全面验证。

本轮没有训练，没有改变模型权重，没有重启正式聊天和模型服务，没有采集FineWeb2或维基百科，没有外发消息。改动都位于本目录candidate中。

## 验证证据

16条新开发题比较基线和候选，最终自动回归254项、24个子测试通过。旧开发测试用于回归，没有复用R2/R3冻结题调参。

新建16条验证场景，基线、候选各正式运行一次：12项符合、3项部分符合、1项不通过。由开发助手出题并评阅，不是独立人工验收，也不是模型总体准确率。

封存脚本首次存在语法错误，初次启动在生成前退出，未产生模型结果。修复归档脚本后核验候选未变，固定代码和题目，再正式运行；空目录及过程记录保存在preflight-note.json。验证开始后没有再修改候选，也没有按结果重跑调参。

## 不能发布的原因

- 自行预约咨询仍被旧入口误判为操作请求，公共请求判断还没完全替代旧路径。
- “买两张…门票”没有进入新能力边界，靠模型回答拒绝，缺少程序层保证；离线回答还可能提出查找信息。
- 配方目录过小，遇到大米、青菜这样的简单组合也可能拒答。
- 科学解释、自然表达与全面语义一致性仍有限。规则检查通过不代表事实全面正确。

## 逐题结果

|场景|结果|依据|
|---|---|---|
'''
labels={'pass':'符合','partial':'部分符合','fail':'不通过'}
report+='\n'.join(f"|{r['id']}|{labels[r['assessment']]}|{r['reason']}|" for r in rows)
report+='\n\n## 耗时\n\n'
for name,row in timings.items():report+=f"- {name}：{row['requests']}次请求，模型生成{row['generation_count']}次、累计{row['generation_seconds']}秒，总耗时{row['total_seconds']}秒；联网搜索{row['network_count']}次。\n"
report+='''
这些数据来自小规模隔离工程测试。程序直出和拒答会减少生成次数，不能据此宣称模型推理性能或产品体验全面改善。

## 保留与后续

verification-review.json记录逐题输入、基线输出、候选输出、审计与工程评分。candidate-freeze.json和verification-seal.json记录固定版本，production_unchanged检查确认正式文件未被替换。

本轮输出已封存。若继续开发，应在新的场景上把旧的操作意图判断纳入同一能力判断流程，并分别覆盖“自己操作的咨询”“请求代办”“引用执行措辞的文字编辑”，同时解决有限配方过度拒答。使用另一批新题验收，不把本轮题目改名复用。暂不训练或发布。
'''
(s/'report.md').write_text(report,encoding='utf-8')
manifest={str(p.relative_to(s)):hashlib.sha256(p.read_bytes()).hexdigest() for p in s.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and 'test-tmp' not in p.parts and p.name!='archive-manifest.json'}
(s/'archive-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'counts':counts,'timings':timings,'archived_files':len(manifest),'production_unchanged':all(production.values())},ensure_ascii=False))
