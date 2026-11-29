from collections import Counter

from run import ADAPTER, ROOT, lines, read, sha, verify_protocol

protocol = verify_protocol()
summary = read(ROOT/'training-summary.json')
baseline = read(ROOT/'before-scores.json')
adapted = read(ROOT/'after-scores.json')
for name, scores in [('before', baseline), ('after', adapted)]:
    assert sha(ROOT/f'{name}.jsonl') == scores['baseline_sha256' if name == 'before' else 'output_sha256']
    assert protocol['dev_cases_sha256'] == scores['dev_cases_sha256']

cases = read(ROOT/'dev_cases.json')
ids = [case['id'] for case in cases]
before, after = [lines(ROOT/f'{name}.jsonl') for name in ['before', 'after']]
for rows in [before, after, baseline['scores'], adapted['scores']]:
    assert ids == [row['id'] for row in rows]

rows = lines(ROOT/'training.jsonl')
steps = lines(ROOT/'training-progress.jsonl')
assert Counter(r['id'] for r in rows) == Counter(i for step in steps for i in step['ids'])
assert all(len(step['ids']) == protocol['gradient_accumulation'] for step in steps)
assert [s['step'] for s in steps] == list(range(1, protocol['planned_steps'] + 1))
assert sha(ADAPTER/'adapter_model.safetensors') == summary['adapter_sha256']
assert sha(ROOT/'protocol.json') == summary['protocol_sha256']
assert summary['supervised_tokens'] == protocol['token_count'] == sum(s['target_tokens'] for s in steps)
assert summary['samples'] == len(rows) == protocol['n']

columns = [('constraints', '遵守最新及仍适用的条件'), ('completion', '直接、正确、完整地完成请求'),
           ('language', '中文可读、无截断或无意义重复'), ('joint', '三项均通过')]


def passed(row, name):
    if name == 'joint':
        return all(row[key] for key, _ in columns[:-1])
    return row[name]


comparison = [
    '# 小满首轮只训练最后一答：生成对照', '',
    f'使用 {protocol["model"]}，本地训练 {summary["steps"]} 步，'
    f'{summary["samples"]} 组用户审核通过的合成对话各使用一次。完整前文参与上下文，'
    f'只有最后一答和结束标记计入损失，共 {summary["supervised_tokens"]} 个训练目标 token。', '',
    '训练前后使用同一量化底座、对话模板、系统提示和确定性生成设置。'
    '以下 16 题是另写的可见开发题，不是冻结盲测，也未连接实际工具或设备。', '',
    '| 评分项 | 训练前 | 训练后 | 改善题 | 退步题 |',
    '| --- | ---: | ---: | --- | --- |',
]
for key, title in columns:
    a = [passed(row, key) for row in baseline['scores']]
    b = [passed(row, key) for row in adapted['scores']]
    gains = [i for i, x, y in zip(ids, a, b) if not x and y]
    regressions = [i for i, x, y in zip(ids, a, b) if x and not y]
    comparison.append(f'| {title} | {sum(a)}/{len(a)} | {sum(b)}/{len(b)} | '
                      f'{", ".join(gains) or "无"} | {", ".join(regressions) or "无"} |')
comparison += ['', '## 评分规则', '', *['- '+rule for rule in baseline['rubric']], '',
               '## 逐题结果']
for case, raw_a, raw_b, a, b in zip(cases, before, after, baseline['scores'], adapted['scores']):
    comparison.extend(['', f'### {case["id"]} {case["topic"]}', '', f'预设要点：{case["checks"]}', ''])
    for message in case['messages']:
        role = '用户' if message['role'] == 'user' else '小满（题目所给前文）'
        comparison.append(f'- **{role}：**{message["content"]}')
    for name, row, scored in [('训练前', raw_a, a), ('训练后', raw_b, b)]:
        results = '；'.join(f'{title}：{"通过" if scored[key] else "未通过"}' for key, title in columns[:-1])
        comparison.extend(['', f'**{name}原答**（终止：{row["stop"]}）', '', '~~~text',
                           row['answer'], '~~~', '', f'{results}。{scored["note"]}'])
comparison.extend(['', '## 运行记录', '',
    f'- 训练用时：{summary["elapsed_seconds"]} 秒（权重读取另计）。',
    f'- 优化器步损失范围：{min(row["loss"] for row in steps):.4f}–{max(row["loss"] for row in steps):.4f}；'
    '各步样本不同，不能用首尾损失证明泛化。',
    f'- 适配器 SHA-256：`{summary["adapter_sha256"]}`。',
    '- 审核批准、固定协议、原始输出、逐题评分和训练日志与本报告同目录。', ''])
with (ROOT/'对照报告.md').open('x', encoding='utf-8', newline='\n') as file:
    file.write('\n'.join(comparison))
print('\n'.join(comparison[:15]))
