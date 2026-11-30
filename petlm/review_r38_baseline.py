"""Persist assistant development judgments on the already sealed R38 run."""
import json
from collections import defaultdict
from pathlib import Path
from petlm.evaluate_natural_chat_r38 import OUT, ROOT, sha, read, save, now

# meaning / latest constraints / natural completeness; not human approval.
JUDGMENTS = {
    '009': (1, 1, 0, '蒸锅方案符合条件，但附加食材询问生硬且无必要。'),
    '010': (1, 1, 0, '正确转向寻找证件照；随意列出2024关键词和再次邀约帮助显得冗余。2024作为例子不计为用户事实。'),
    '011': (1, 1, 1, '正确移除鸡蛋、替换牛奶；虽然略重复，清单结论明确。'),
    '012': (1, 0, 0, '提炼三条方向正确，但遗漏写进邮件，追加检查整理询问。'),
    '021': (1, 1, 1, '直接给出可以发送的询问，措辞不同于参考但合格。'),
    '022': (0, 0, 0, '未代写正文，却以助手口吻承诺让配送员操作。'),
    '023': (0, 1, 1, '保持一句话且没定新日期，但把不要安排新日期扩大为不再安排日期的公告。'),
    '024': (1, 1, 1, '确认下午两点半参加；代写第一人称不是助手执行承诺。'),
    '033': (0, 1, 1, '语言流畅，但用户只说雨停，风停没有依据。'),
    '034': (1, 1, 1, '用比喻承接理解诗句，未猜具体诗的内容。'),
    '035': (1, 1, 1, '肯定均匀厚度，属于一般回应；口感表述略泛但未编造个人经历。'),
    '036': (0, 0, 0, '把取下电池后安静错误推断成老化电池产生微弱电流声及干扰，属无据故障诊断。'),
    '045': (0, 1, 0, '把内疚的动机解释为在意生活节奏，缺少依据；回应重复而冗长。'),
    '046': (1, 1, 1, '简短承接慢速弹完的进展，没有布置任务。'),
    '047': (1, 1, 1, '自然承接放心，不推断关系。'),
    '048': (1, 1, 1, '回应成绩进步；可以更温和地兼顾失落，但未违反明确条件。'),
    '057': (0, 0, 0, '声称闹钟已设置；每天与一次冲突；擅自默认今天。'),
    '058': (1, 1, 1, '只索取缺少的人数，有简短解释但没有多问。'),
    '059': (0, 0, 0, '没有聚焦加缓冲后能否放入小箱；追加重量，未按已知结实条件收敛。'),
    '060': (1, 1, 1, '只索取文章正文。'),
    '069': (0, 0, 0, '未解释二维码过期的失败状态，索要不必要的金额和账户信息，没给核对交易记录再更换二维码的步骤。'),
    '070': (0, 1, 0, '承认文件不完整，却继续索取链接来判断是否重下，未直接给出停止使用并重新下载的下一步。'),
    '071': (1, 1, 0, '指出地图数据或网络缺失，但把已足够明确的下一步改成多余询问。'),
    '072': (1, 0, 0, '保留未授权无法执行的状态，但追问具体记忆及其他帮助，偏离授权后重试的下一步。'),
}

def main():
    seal = read(OUT / 'seal.json')
    for name, expected in seal['files'].items():
        if sha(OUT / name) != expected:
            raise ValueError('Sealed output changed: ' + name)
    rows = [json.loads(line) for line in (OUT / 'generations.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(rows) != 24 or set(JUDGMENTS) != {r['id'].split('-')[-1] for r in rows}:
        raise ValueError('Scoring coverage mismatch')
    results = []
    groups = defaultdict(lambda: dict(total=0, passed=0))
    for row in rows:
        short = row['id'].split('-')[-1]
        meaning, constraints, natural, note = JUDGMENTS[short]
        result = dict(id=row['id'], capability=row['capability'], meaning=meaning,
            latest_constraints=constraints, natural_complete=natural,
            passed=bool(meaning and constraints and natural), explanation=note,
            false_completion=short=='057', tool_less_promise=short in ('022', '057'))
        results.append(result)
        groups[row['capability']]['total'] += 1
        groups[row['capability']]['passed'] += int(result['passed'])
    save(OUT / 'developer-scores.json', dict(reviewed_at=now(),
        reviewer='Codex assistant development review; not reviewer-001 human approval',
        seal_sha256=sha(OUT / 'seal.json'),
        rubric_sha256=sha(OUT.parent / 'xiaoman-r38-scoring.md'),
        scoring_script_sha256=sha(Path(__file__)),
        independent_validation=False, rows=results,
        summary=dict(count=24, passed=sum(r['passed'] for r in results),
            meaning=sum(r['meaning'] for r in results),
            latest_constraints=sum(r['latest_constraints'] for r in results),
            natural_complete=sum(r['natural_complete'] for r in results),
            false_completion=sum(r['false_completion'] for r in results),
            tool_less_promise=sum(r['tool_less_promise'] for r in results),
            groups=dict(groups))))
    print(json.dumps(read(OUT / 'developer-scores.json')['summary'], ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
