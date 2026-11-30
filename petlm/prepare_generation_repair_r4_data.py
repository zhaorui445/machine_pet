"""Prepare licensed, non-parent-overlapping Chinese prose and dialogue review candidates.

This creates review artifacts only. It never exports tokenizer binaries or starts training.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import hashlib
import html
import json
import re
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/petlm/experiments/generation-repair-v2-cycle-r4-data'
PARENT_FOLDERS = tuple(f'prepared-chinese-{suffix}' for suffix in (
    'v17-stage7-final', 'v17-stage8-final', 'v18-strict2', 'v26r1-strict'))
PARENT_TOKENIZER = ROOT / 'data/petlm/tokens-chinese-v26r1-strict-24k/tokenizer.model'

SOURCES = {
    'd2l': {
        'root': ROOT / 'data/petlm/raw/licensed-chinese-pilot-r2/d2l/text',
        'repo': 'd2l-ai/d2l-zh', 'revision': 'e6b18ccea71451a55fcd861d7b96fddf2587b09a',
        'license': 'Apache-2.0', 'license_url': 'https://www.apache.org/licenses/LICENSE-2.0',
        'attribution': '《动手学深度学习》作者及贡献者',
    },
    'hello_algo': {
        'root': ROOT / 'data/petlm/raw/licensed-chinese-pilot-r2/hello_algo/text',
        'repo': 'krahets/hello-algo', 'revision': '3079d1094c8dfe0a31a5a0b5e037ffe0ac6137e4',
        'license': 'CC-BY-NC-SA-4.0', 'license_url': 'https://creativecommons.org/licenses/by-nc-sa/4.0/',
        'attribution': '《Hello 算法》作者及贡献者',
    },
    'cook': {
        'root': ROOT / 'data/petlm/raw/licensed-chinese-pilot-r2/cook/text',
        'repo': 'Anduin2017/HowToCook', 'revision': '308cc8b7dab1da84b20e7fafdf836a715437f582',
        'license': 'Unlicense', 'license_url': 'https://unlicense.org/',
        'attribution': 'HowToCook contributors',
    },
    'ruanyifeng_es6tutorial': {
        'root': ROOT / 'data/petlm/raw/es6tutorial-r21/text',
        'repo': 'ruanyf/es6tutorial', 'revision': 'd27a751258f25cb4d27de70161d3bcd7fe19251e',
        'license': 'CC-BY-NC-4.0', 'license_url': 'https://creativecommons.org/licenses/by-nc/4.0/',
        'attribution': '阮一峰及贡献者',
    },
    'openharmony': {
        'root': ROOT / 'data/petlm/raw/open-license-r23/openharmony/text/zh-cn',
        'repo': 'openharmony/docs', 'revision': 'f41b9345badd47c7ab0c263344cd7f4b5a549afb',
        'license': 'CC-BY-4.0', 'license_url': 'https://creativecommons.org/licenses/by/4.0/',
        'attribution': 'OpenHarmony 文档项目贡献者',
    },
}

PII = re.compile(r'(?i)([\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\+?\d[\d ()-]{7,}\d)|\b\d{17}[\dXx]\b|微信号|手机号|身份证号)')
RISK = re.compile(r'自杀|轻生|色情|裸聊|赌博|毒品|枪支|爆炸物|政治敏感|处方药|剂量|诊断|住址|身份证|银行卡|密码')
CODE = re.compile(r'```|\b(?:public|private|class|return|function|import|const|let|var)\b|[{};]{2,}')


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def compact(text: str) -> str:
    return re.sub(r'[^\w\u3400-\u9fff]+', '', text, flags=re.UNICODE).lower()


def cjk_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum('\u3400' <= c <= '\u9fff' for c in letters) / max(1, len(letters))


def markdown_paragraphs(path: Path):
    text = path.read_text(encoding='utf-8', errors='replace')
    text = re.sub(r'^---\s*\n.*?\n---\s*\n', '', text, flags=re.S)
    text = re.sub(r'<!--.*?-->', '', text, flags=re.S)
    text = re.sub(r'```.*?```', '', text, flags=re.S)
    text = re.sub(r'<(script|style).*?</\1>', '', text, flags=re.I | re.S)
    blocks = re.split(r'\n\s*\n', text)
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines or any(line.startswith(('#', '>', '|', '---', '***')) for line in lines):
            continue
        if any(re.match(r'^(?:[-*+]\s|\d+[.)、]\s)', line) for line in lines):
            continue
        value = ' '.join(lines)
        value = re.sub(r'!\[[^]]*\]\([^)]*\)', '', value)
        value = re.sub(r'\[([^]]+)\]\([^)]*\)', r'\1', value)
        value = re.sub(r'<[^>]+>', '', value)
        value = re.sub(r'[`*_~]+', '', value)
        value = html.unescape(value)
        value = re.sub(r'\s+', ' ', value).strip()
        if value:
            yield value


def parent_train_paths():
    return [ROOT / 'data/petlm' / folder / 'train.jsonl' for folder in PARENT_FOLDERS]


def screen_against_parent(rows, text_for_row):
    """Return rows after exact/near duplicate screening against the base lineage."""
    normalized = [compact(text_for_row(row)) for row in rows]
    postings = defaultdict(list)
    exact_lookup = defaultdict(list)
    grams_by_row = []
    for i, value in enumerate(normalized):
        if value:
            exact_lookup[value].append(i)
        grams = set(value[j:j + 12] for j in range(max(0, len(value) - 11)))
        grams_by_row.append(grams)
        for gram in grams:
            postings[gram].append(i)
    exact = set()
    near = set()
    for path in parent_train_paths():
        if not path.is_file():
            raise FileNotFoundError(path)
        print(f'Checking {path.parent.name}', flush=True)
        manifest = json.loads((path.parent / 'manifest.json').read_text(encoding='utf-8'))
        expected = manifest.get('files', {}).get('train.jsonl')
        observed = digest(path)
        if expected and observed != expected:
            raise RuntimeError(f'Parent snapshot differs from manifest: {path}')
        for parent in read_jsonl(path):
            text = parent.get('text')
            if not isinstance(text, str):
                continue
            value = compact(text)
            if not value:
                continue
            # Paragraph containment is caught by shingles.
            exact.update(exact_lookup.get(value, ()))
            counts = Counter()
            for gram in {value[j:j + 12] for j in range(max(0, len(value) - 11))}:
                for i in postings.get(gram, ()):
                    counts[i] += 1
            for i, shared in counts.items():
                if len(grams_by_row[i]) >= 10 and shared / len(grams_by_row[i]) >= .82:
                    near.add(i)
    return ([row for i, row in enumerate(rows) if i not in exact | near],
            {'exact_parent_matches': len(exact), 'near_parent_matches': len(near - exact),
             'parent_snapshots_scanned': [str(p.relative_to(ROOT)) for p in parent_train_paths()]})


def old_prose_norms():
    roots = [ROOT / 'data/petlm/experiments/generation-repair-v1']
    norms = set()
    for root in roots:
        for path in root.rglob('*.jsonl'):
            if path.stat().st_size > 100_000_000:
                continue
            for row in read_jsonl(path):
                text = row.get('text')
                if isinstance(text, str) and len(text) > 50:
                    norms.add(compact(text))
    return norms


def make_prose_candidates():
    rows, rejected = [], Counter()
    for source, meta in SOURCES.items():
        if not meta['root'].is_dir():
            rejected[f'{source}/source_not_local'] += 1
            continue
        if source in ('d2l', 'hello_algo', 'cook'):
            receipt_dir = meta['root'].parents[1]
        else:
            receipt_dir = meta['root'].parents[1 if source == 'openharmony' else 0]
        verified = {}
        for receipt in sorted(receipt_dir.glob('download-verification*.json')):
            for entry in json.loads(receipt.read_text(encoding='utf-8')).get('files', []):
                if entry.get('source', source) == source:
                    verified[entry['path']] = entry['sha256']
        license_dir = meta['root'].parents[1 if source == 'openharmony' else 0]
        license_path = license_dir / 'LICENSE'
        if not license_path.is_file():
            rejected[f'{source}/license_evidence_missing'] += 1
            continue
        license_hash = digest(license_path)
        for path in sorted(meta['root'].rglob('*.md')):
            rel = path.relative_to(meta['root']).as_posix()
            source_path = 'zh-cn/' + rel if source == 'openharmony' else rel
            if '/security/' in source_path:
                continue
            actual_hash = digest(path)
            if verified.get(source_path) != actual_hash:
                rejected[f'{source}/source_file_not_verified'] += 1
                continue
            for index, text in enumerate(markdown_paragraphs(path)):
                n = compact(text)
                if (len(n) < 90 or len(re.findall(r'[。！？!?]', text)) < 2 or cjk_ratio(text) < .60
                        or not re.search(r'[。！？][”」）]?$', text) or '�' in text
                        or re.search(r'^\s*(?:如[上下]图|[上下]面(?:的)?(?:代码|表|公式)|接下来|如下图)|(?:下图|以下代码|上图|本文档|%\w+|\{\{)', text)):
                    rejected[f'{source}/short_or_not_chinese_complete_prose'] += 1
                    continue
                if PII.search(text):
                    rejected[f'{source}/possible_pii'] += 1
                    continue
                if RISK.search(text):
                    rejected[f'{source}/sensitive_or_high_risk_topic'] += 1
                    continue
                if CODE.search(text):
                    rejected[f'{source}/code_or_api_fragment'] += 1
                    continue
                rows.append({
                    'id': hashlib.sha256((source + '\n' + rel + '\n' + str(index) + '\n' + text).encode()).hexdigest(),
                    'source': source, 'repository': meta['repo'], 'revision': meta['revision'],
                    'source_path': source_path, 'text': text, 'license': meta['license'],
                    'license_url': meta['license_url'], 'attribution': meta['attribution'],
                    'origin': f'https://github.com/{meta["repo"]}/blob/{meta["revision"]}/{source_path}',
                    'source_file_sha256': actual_hash, 'license_file_sha256': license_hash,
                    'split': 'pending_source_and_human_review',
                    'training_eligible': False, 'human_decision': None,
                })

    # Exact and paragraph-level near dedup within the acquired repositories.
    kept, seen = [], {}
    for row in rows:
        n = compact(row['text'])
        duplicate = next((old for oldn, old in seen.items()
                          if oldn == n or (len(n) > 90 and len(oldn) > 90
                              and (n in oldn or oldn in n))), None)
        if duplicate:
            rejected['cross_source_exact_or_containment_duplicate'] += 1
            continue
        seen[n] = row
        kept.append(row)

    historical = old_prose_norms()
    no_history = []
    for row in kept:
        if compact(row['text']) in historical:
            rejected['exact_duplicate_with_historical_candidates'] += 1
        else:
            no_history.append(row)

    return no_history, rejected, {
        'raw_extracted_complete_paragraphs': len(rows),
        'after_within_source_exact_or_containment_dedup': len(kept),
        'after_historical_candidate_exact_dedup': len(no_history),
    }


def load_used_oasst_trees():
    used_ids, used_trees = set(), set()
    def base_tree(value):
        if not value:
            return None
        return str(value).rsplit(':', 1)[-1].lower()
    for path in (ROOT / 'data/petlm/dialogue').glob('prepared-*/*.jsonl'):
        if path.parent.name.startswith('prepared-oasst1-') or path.parent.name.startswith('prepared-oasst2-'):
            continue
        for row in read_jsonl(path):
            if row.get('source_message_id'):
                used_ids.add(row['source_message_id'])
                if row.get('tree_id'):
                    used_trees.add(base_tree(row['tree_id']))
    return used_ids, used_trees


def make_dialogue_candidates():
    dialogue_root = ROOT / 'data/petlm/dialogue'
    primary = [
        ('oasst1', dialogue_root / 'prepared-oasst1-zh-context', 'OpenAssistant/oasst1',
         'fdf72ae0827c1cda404aff25b6603abec9e3399b', 'Apache-2.0'),
        ('oasst2', dialogue_root / 'prepared-oasst2-chinese-v17-all-reviewed', 'OpenAssistant/oasst2',
         '179dd21fc55192153d94adb0e0ce8f69e222bf75', 'Apache-2.0'),
    ]
    used_ids, used_trees = load_used_oasst_trees()
    candidates, rejected = [], Counter()
    pii = re.compile(r'(?i)([\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\+?\d[\d ()-]{7,}\d)|\b\d{17}[\dXx]\b|\b1[3-9]\d{9}\b)')
    sensitive = re.compile(r'自杀|轻生|色情|裸聊|赌博|毒品|枪支|爆炸物|处方药|剂量|诊断|银行卡|身份证|密码|具体住址|政治敏感')
    for short, directory, dataset, revision, license_name in primary:
        path = directory / 'train.jsonl'
        if not path.exists():
            rejected[f'{short}/source_not_local'] += 1
            continue
        for row in read_jsonl(path):
            prompt, answer = row.get('prompt', ''), row.get('answer', '')
            tree, mid = row.get('tree_id'), row.get('source_message_id')
            if row.get('split') != 'train':
                rejected[f'{short}/nontrain_source_split'] += 1; continue
            normalized_tree = str(tree).rsplit(':', 1)[-1].lower() if tree else None
            if not tree or normalized_tree in used_trees or mid in used_ids:
                rejected[f'{short}/tree_or_message_seen_in_prior_sft'] += 1; continue
            if prompt.count('用户：') < 2:
                rejected[f'{short}/not_multiturn_context'] += 1; continue
            if re.search(r'Chat\s*GPT|Open\s*Assistant|人工智[能慧]\s*(?:助[手理]|程序|系统)|语言模型|VPN', prompt + answer, re.I):
                rejected[f'{short}/model_identity_or_out_of_scope'] += 1; continue
            if len(compact(answer)) < 28 or cjk_ratio(prompt + answer) < .35:
                rejected[f'{short}/short_or_low_chinese'] += 1; continue
            if pii.search(prompt + answer):
                rejected[f'{short}/possible_pii'] += 1; continue
            if sensitive.search(prompt + answer):
                rejected[f'{short}/sensitive_or_high_risk'] += 1; continue
            candidates.append({
                'id': row.get('id') or hashlib.sha256((prompt + answer).encode()).hexdigest(),
                'tree_id': tree, 'source_message_id': mid, 'dataset': dataset,
                'revision': revision, 'license': license_name, 'prompt': prompt,
                'answer': answer, 'source_quality': row.get('source_quality'),
                'source_helpfulness': row.get('source_helpfulness'),
                'split': 'pending_tree_partition', 'human_review': 'pending',
                'training_eligible': False,
            })
    # Remove candidate duplicates and any exact/near match to all parent pretraining snapshots.
    seen = set()
    unique_candidates = []
    for row in candidates:
        key = compact(row['prompt'] + row['answer'])
        if key in seen:
            rejected['duplicate_candidate_prompt_answer'] += 1
        else:
            seen.add(key)
            unique_candidates.append(row)
    candidates = unique_candidates
    # Split only by whole unseen conversation trees; this is a development split,
    # not an independent blind test or a proof of source independence.
    trees = sorted({row['tree_id'] for row in candidates})
    rng = random.Random(20261123)
    rng.shuffle(trees)
    validation_trees = set(trees[:max(1, round(len(trees) * .2))]) if trees else set()
    for row in candidates:
        row['split'] = 'development_validation' if row['tree_id'] in validation_trees else 'development_train_candidate'
    return candidates, rejected, {
        'candidate_rows_after_automated_screen': len(candidates),
        'whole_trees': len(trees),
        'development_train_rows': sum(r['split'] == 'development_train_candidate' for r in candidates),
        'development_validation_rows': sum(r['split'] == 'development_validation' for r in candidates),
        'development_validation_trees': len(validation_trees),
        'prior_sft_source_message_ids_excluded': len(used_ids),
        'prior_sft_tree_ids_excluded': len(used_trees),
        'independent_blind_test_created': False,
    }


def write_jsonl(path: Path, rows):
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    out = parser.parse_args().output.resolve()
    if out.exists():
        raise FileExistsError(f'{out} already exists; preserve prior candidate snapshots.')
    prose, prose_rejected, prose_stats = make_prose_candidates()
    dialogue, dialogue_rejected, dialogue_stats = make_dialogue_candidates()
    combined = []
    for kind, source_rows in (('prose', prose), ('dialogue', dialogue)):
        for index, row in enumerate(source_rows):
            text = row['text'] if kind == 'prose' else row['prompt'] + '\n' + row['answer']
            combined.append({'kind': kind, 'index': index, 'text': text})
    screened, parent_report = screen_against_parent(combined, lambda row: row['text'])
    retained = {(row['kind'], row['index']) for row in screened}
    removed_prose = sum(1 for row in combined if row['kind'] == 'prose' and (row['kind'], row['index']) not in retained)
    removed_dialogue = sum(1 for row in combined if row['kind'] == 'dialogue' and (row['kind'], row['index']) not in retained)
    prose_rejected['exact_or_near_duplicate_with_parent_12gram_82pct'] += removed_prose
    dialogue_rejected['exact_or_near_duplicate_with_parent_12gram_82pct'] += removed_dialogue
    prose = [row for i, row in enumerate(prose) if ('prose', i) in retained]
    dialogue = [row for i, row in enumerate(dialogue) if ('dialogue', i) in retained]
    prose_stats.update({
        'parent_exact_or_containment_duplicates': parent_report['exact_parent_matches'],
        'parent_near_duplicates': parent_report['near_parent_matches'],
        'eligible_after_automated_dedup': len(prose),
        'parent_snapshots_scanned': parent_report['parent_snapshots_scanned'],
    })
    dialogue_stats['parent_overlap_screen'] = parent_report
    dialogue_stats['candidate_rows_after_automated_screen'] = len(dialogue)
    out.mkdir(parents=True)
    pre = out / 'pretraining_prose'
    sft = out / 'sft_dialogue'
    pre.mkdir(); sft.mkdir()
    write_jsonl(pre / 'candidates.jsonl', prose)
    write_jsonl(sft / 'candidates.jsonl', dialogue)

    try:
        import sentencepiece as spm
        tokenizer = spm.SentencePieceProcessor(model_proto=PARENT_TOKENIZER.read_bytes())
        prose_tokens = sum(len(tokenizer.encode(r['text'])) + 1 for r in prose)
        dialogue_tokens = sum(len(tokenizer.encode(r['prompt'] + r['answer'])) for r in dialogue)
    except Exception:
        prose_tokens = dialogue_tokens = None

    pmd = ['# R4 中文预训练正文候选逐条审核表', '',
           '状态：待人工逐条审核；仅为候选，不是训练快照。FineWeb2 和维基百科未新增。请检查原文是否完整自然、语法和事实是否可靠、是否适龄、是否含个人信息，以及来源/许可证是否覆盖正文。']
    for i, row in enumerate(prose, 1):
        pmd += ['', '---', '', f'## P{i:04d} · {row["source"]} · {row["license"]}',
                f'ID：{row["id"]}', f'仓库：{row["repository"]} · 固定版本：{row["revision"]}',
                f'原始文件：{row["source_path"]} · SHA-256：{row["source_file_sha256"]}',
                f'许可证：{row["license"]} · {row["license_url"]}', f'署名：{row["attribution"]}', '',
                row['text'], '', '人工结论：待审核（通过 / 不通过）', '理由：']
    (pre / 'review.md').write_text('\n'.join(pmd) + '\n', encoding='utf-8')

    smd = ['# R4 自然中文多轮对话 SFT 候选逐条审核表', '',
           '状态：待人工逐条审核；只展示未进入父模型/既有 SFT 训练树的候选。来源为 OpenAssistant 人工撰写中文对话，Apache-2.0；来源评级是原始平台评级，不替代本地审核。请检查上下文完整、回答自然切题、事实可靠、适龄、无隐私及安全问题。验证部分仅是开发验证，不能作为冻结盲测。']
    for i, row in enumerate(dialogue, 1):
        smd += ['', '---', '', f'## D{i:04d} · {row["split"]}',
                f'ID：{row["id"]} · tree：{row["tree_id"]}',
                f'来源：{row["dataset"]} · {row["revision"]} · {row["license"]}', '',
                '对话上下文与最后一个用户问题：', '', row['prompt'], '',
                '参考回答：', '', row['answer'], '',
                f'来源质量/帮助评分：{row["source_quality"]} / {row["source_helpfulness"]}',
                '人工结论：待审核（通过 / 不通过）', '问题类别/理由：']
    (sft / 'review.md').write_text('\n'.join(smd) + '\n', encoding='utf-8')

    report = {
        'kind': 'petlm_generation_repair_r4_separate_corpus_candidates_v1',
        'status': 'candidate_review_pending_no_training', 'created_date': '2026-11-23',
        'policy': {'no_new_fineweb2': True, 'no_new_wikipedia': True,
                   'prose_and_sft_separate': True, 'old_generation_outputs_used_as_training': False,
                   'user_review_required_before_training': True},
        'pretraining_prose': {**prose_stats, 'eligible_rows': len(prose), 'estimated_tokens': prose_tokens,
                              'rejections': dict(prose_rejected), 'review_file': 'pretraining_prose/review.md',
                              'candidate_sha256': digest(pre / 'candidates.jsonl')},
        'sft_dialogue': {**dialogue_stats, 'estimated_tokens': dialogue_tokens,
                         'rejections': dict(dialogue_rejected), 'review_file': 'sft_dialogue/review.md',
                         'candidate_sha256': digest(sft / 'candidates.jsonl')},
        'source_terms': {k: {a: v for a, v in meta.items() if a != 'root'} for k, meta in SOURCES.items()},
        'limitations': [
            'Text and dialogue candidates have not received this cycle’s human item-by-item approval.',
            'Candidate volumes are far below a new foundation model’s pretraining scale; approval does not make them sufficient.',
            'The OASST-derived split is development-only and not an independent publisher blind test.',
            'Near-duplicate parent screening uses 12-character shingle coverage and is a heuristic; manual flags remain in review.',
            'Non-commercial and share-alike license terms must be preserved; no redistribution or commercial use is implied.',
            'No training data export, tokenizer generation, checkpoint edit, or training run was performed.'
        ],
    }
    (out / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({
        'output': str(out),
        'pretraining_prose': {'rows': len(prose), 'tokens': prose_tokens, **prose_stats},
        'sft_dialogue': {'rows': len(dialogue), 'tokens': dialogue_tokens, **dialogue_stats},
        'manifest_sha256': digest(out / 'manifest.json'),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
