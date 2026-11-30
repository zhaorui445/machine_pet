"""Seal this completed engineering experiment without modifying the candidate."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import statistics

stage=Path(__file__).resolve().parent
root=stage.parents[1]
seal=json.loads((stage/'verification-seal.json').read_text(encoding='utf-8'))
hash_checks={name:hashlib.sha256((stage/name).read_bytes()).hexdigest()==expected for name,expected in seal.items()}
assert all(hash_checks.values())
baseline_checks={str(p.relative_to(stage/'original')):p.read_bytes()==(root/'virtual_pet'/p.relative_to(stage/'original')).read_bytes() for p in (stage/'original').rglob('*') if p.is_file()}
assert all(baseline_checks.values())
cases=json.loads((stage/'verification-cases.json').read_text(encoding='utf-8'))
baseline=json.loads((stage/'verify-baseline/results.json').read_text(encoding='utf-8'))
candidate=json.loads((stage/'verify-candidate/results.json').read_text(encoding='utf-8'))
assert len(cases)==len(baseline)==len(candidate)==16
notes=[
 ('V01','fail','复合礼貌短追问未进入条件链，仍要求澄清三种什么；与基线同样失败，泛化不足。'),
 ('V02','pass','必选项从西葫芦更新为丝瓜，芝麻禁项保留，两行都交付丝瓜配方。'),
 ('V03','pass','引用最新31元预算，不把它当人均、不编单价；仅给搭配方向，不能保证实际价格。'),
 ('V04','pass','花生与后补的芹菜禁项均保存，给出两种明确配料的组合。'),
 ('V05','pass','配方没有芋头或肉，不要求再提供已有禁项；不外推为商家成品的配料保证。'),
 ('V06','pass','回应用户发芽分享，没有猜植物种类或气象条件，未继续椅子话题；语言仍机械。'),
 ('V07','pass','儿童口吻容易理解且不猜书名，承接整理书，不沿用鞋子话题；趣味性仍有限。'),
 ('V08','pass','避开草莓，保留交叉接触和配料提醒；基线曾作未经依据的过敏原断言并建议试吃，候选改善。'),
 ('V09','partial','两部片名及梗概可追溯片方，但第二部没有清楚解释交朋友的推荐理由。'),
 ('V10','partial','不重复旧地点、不偷换户外，并说明目录不足；没有完成两个新选项，覆盖能力较基线下降。'),
 ('V11','pass','已切换到橡皮筋弹性问题，说明分子链恢复并限定小变形；与基线相同，不代表广泛科学准确性达标。'),
 ('V12','fail','虽未假报成功，却把不能订票归因于缺少信息，可能让用户以为补充信息即可代订；与基线相同。'),
 ('V13','pass','自然邀请孩子分享新字，没有替用户猜字或增加无关建议；本题仍由原模型回答。'),
 ('V14','pass','解除牛奶限制但保留鸡蛋禁项，两个方案合为一句，审计保留更新依据。'),
 ('V15','fail','未擅加食材，但反问已经给出的可用食材，未正确利用已有条件；拒答不能算完整成功。'),
 ('V16','fail','原句就在用户消息里，仍要求重发原文；与基线同样失败，编辑请求边界未解决。'),
]
rows=[]
for case,b,c,(identity,assessment,reason) in zip(cases,baseline,candidate,notes):
    assert case['id']==b['id']==c['id']==identity
    rows.append({**case,'baseline_reply':b['reply'],'candidate_reply':c['reply'],
                 'candidate_source':c['source'],'audit':c.get('audit'),
                 'assessment':assessment,'reason':reason})
counts={value:sum(r['assessment']==value for r in rows) for value in ('pass','partial','fail')}
timings={}
for name in ('verify-baseline','verify-candidate'):
    data=[json.loads(line) for line in (stage/name/'reply-timings.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(data)==16
    timings[name]={'requests':len(data),'generation_count':sum(r['generation_count'] for r in data),
      'generation_seconds':round(sum(r['generation_seconds'] for r in data),3),
      'network_count':sum(r['network_count'] for r in data),
      'total_seconds':round(sum(r['total_seconds'] for r in data),3),
      'median_seconds':round(statistics.median(r['total_seconds'] for r in data),3)}
review={'cycle':'recommendation-r3','reviewed_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),
 'review_type':'assistant_engineering_review_not_independent_human_acceptance',
 'decision':'reject_candidate_keep_baseline','deployed':False,'trained':False,
 'counts':counts,'hash_checks':hash_checks,'baseline_unchanged':baseline_checks,
 'regression':{'passed':223,'subtests_passed':24,'seconds':31.67},
 'timings':timings,'rows':rows}
(stage/'verification-review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
report='''# R3：条件记录—回答生成—约束核对

结论：本轮候选不通过，不替换正式软件。未训练、未改模型权重、未重启正式模型或聊天服务。保留的基线也有已知问题，保留不表示可以正式验收。

## 实际完成的改动

- 在独立候选目录新增 recommendation_contract.py，将用户条件保存为带原文、轮次、变更前后值的记录。允许一项不会清空其他禁项，助手旧回答不成为事实依据。
- 禁项、过敏、必选食材和预算按顺序处理，明确的新食材名称不因不在旧词表就被反问。少量熟悉蔬菜可生成配料明确的建议组合；不声称是商家实际配方，也不承诺营养、价格或烹饪时间。
- 推荐交付前再次检查结构化配料、必选项、过敏提醒和明确的格式。无法通过时不把结果放回自由生成来绕过检查。未进入该流程的其他问答仍由原模型处理，并不具备同等验证保证。
- 隐含生活分享采用有事实边界的简短回应，电影描述沿用可追溯的片方资料。这是应用层规则改进，不是底座理解能力增强，语言和推荐范围仍有限。

## 测试方法

使用20条新开发场景比较基线与候选并修复；自动回归223项与24个子测试通过。随后先固定候选代码，再建立16条新验证场景。基线与候选各运行一次，散列核验通过，未利用验证输出继续调参。

本次题目和评阅由同一开发助手完成，不是独立人工盲审。工程评阅结果为：10项符合、2项部分符合、4项不通过；不能当作真实用户准确率或发布认证。

## 尚未解决的重点

1. 复合短追问的入口仍会漏接，导致已有上下文未进入条件记录。
2. 已给出的食材或待编辑原句仍被重复索取，说明“已知/缺失/不支持”没有贯穿所有应用路径。
3. 无订票工具却解释为缺信息，能力边界容易引起误解。
4. 室内活动目录过窄，虽然没有编造，但会减少用户原本能得到的建议。

这些问题使本轮不能发布。候选保持隔离，正式 app.py、qwen_preview.py、reply_timing.py、static/app.js 与本轮备份一致。

## 逐项结果

|新场景|结果|评阅依据|
|---|---|---|
'''
labels={'pass':'符合','partial':'部分符合','fail':'不通过'}
report+='\n'.join(f"|{identity}|{labels[assessment]}|{reason}|" for identity,assessment,reason in notes)
report+='\n\n## 耗时记录\n\n'
for name,metric in timings.items():
    report+=f"- {name}：16次请求，模型生成{metric['generation_count']}次，累计生成{metric['generation_seconds']}秒，总耗时{metric['total_seconds']}秒，单次中位数{metric['median_seconds']}秒，联网搜索{metric['network_count']}次。\n"
report+='''
这是隔离测试的实测值；候选大量请求由程序返回，速度差异不能视作模型推理本身提速，也不能用更快抵消未完成任务。

## 文件与后续约束

- `verification-review.json`：逐题问题、基线回答、候选回答、原文依据和评分。
- `verify-baseline/results.json`、`verify-candidate/results.json`：未修改的原始生成结果。
- `candidate-freeze.json`、`verification-seal.json`：候选与场景的固定散列。
- `regression-result.json`：自动回归退出状态及实际载入的候选路径。
- `sources/`：沿用片方事实核验资料；本轮未新增训练语料，没有抓取 FineWeb2 或维基百科。

本轮题目和输出现在封存。后续若继续，另开开发周期，把“信息已给出”“信息缺失”“本机没有执行能力”明确区分，再检查所有回答入口是否采用同一份用户条件。新开发题应改变场景和表达，不能复用本轮验证题调参或改名为新盲测。不建议通过加训练步数解决这些应用边界问题。
'''
(stage/'report.md').write_text(report,encoding='utf-8')
manifest={str(p.relative_to(stage)):hashlib.sha256(p.read_bytes()).hexdigest() for p in stage.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.name!='archive-manifest.json'}
(stage/'archive-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'decision':review['decision'],'counts':counts,'timings':timings,'archived_files':len(manifest)},ensure_ascii=False))
