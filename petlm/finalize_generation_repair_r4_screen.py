"""Audit the R4 screening output against historical prose candidates; no training export."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from .prepare_generation_repair_r4_data import ROOT, compact, digest, read_jsonl, write_jsonl


def shingles(value):
    return {value[i:i + 12] for i in range(len(value) - 11)}


def historical_rows(roots, output):
    for root in roots:
        for path in sorted(root.rglob('*.jsonl')):
            name = path.stem.lower()
            if (output in path.parents or 'candidate' not in name
                    or 'test' in name or 'blind' in name
                    or any('blind' in part.lower() for part in path.relative_to(root).parts)):
                continue
            yield path


def run(screen, roots):
    original = screen / 'pretraining_prose/candidates.jsonl'
    original_sft = screen / 'sft_dialogue/candidates.jsonl'
    manifest = json.loads((screen / 'manifest.json').read_text(encoding='utf-8'))
    assert digest(original) == manifest['pretraining_prose']['candidate_sha256']
    assert digest(original_sft) == manifest['sft_dialogue']['candidate_sha256']
    rows = list(read_jsonl(original))
    dialogue = list(read_jsonl(original_sft))
    # This snapshot contains one model-identity branch whose reply asks for more details instead of delivering the requested text.
    if len(dialogue) != 1 or not dialogue[0]['id'].startswith('8abedc86f0'):
        raise ValueError('Review decision only applies to the fixed R4 dialogue row.')
    inverted = defaultdict(set)
    row_grams = []
    for i, row in enumerate(rows):
        grams = shingles(compact(row['text']))
        row_grams.append(grams)
        for gram in grams:
            inverted[gram].add(i)

    matches = {}
    histories = set()
    seen_text = set()
    counts = Counter()
    for path in sorted(set(historical_rows(roots, screen))):
        histories.add(str(path))
        for old in read_jsonl(path):
            text = old.get('text')
            if not isinstance(text, str):
                continue
            value = compact(text)
            if len(value) < 70 or value in seen_text:
                continue
            seen_text.add(value)
            counts.clear()
            for gram in shingles(value):
                counts.update(inverted.get(gram, ()))
            for i, count in counts.items():
                if count >= .82 * len(row_grams[i]):
                    matches.setdefault(i, {'file': str(path), 'id': old.get('id'), 'coverage': count / len(row_grams[i])})

    picked = []
    held = []
    per_source = Counter()
    for i, row in enumerate(rows):
        if i in matches:
            held.append({'id': row['id'], 'reason': 'historical_text_overlap', **matches[i]})
            continue
        if re.search(r'\$|\\[a-zA-Z]+|\{#|\[\[|\]\(|:[a-z]+:`|如第.{0,20}[章节]|如上述|如下所示|如式|上述代码|如下代码|见图|参见图|附录(?:中|里)|减脂|大脑有益', row['text']):
            held.append({'id': row['id'], 'reason': 'context_dependency_markup_or_unverified_claim'})
            continue
        grams = row_grams[i]
        counts.clear()
        for gram in grams:
            counts.update(j for j in inverted[gram] if j < i)
        if any(shared >= .82 * min(len(grams), len(row_grams[j])) for j, shared in counts.items()):
            held.append({'id': row['id'], 'reason': 'within_batch_near_duplicate'})
            continue
        row = dict(row, review_id=f'R4P{len(picked) + 1:04d}')
        picked.append(row)
        per_source[row['source']] += 1

    out = screen / 'second-pass'
    out.mkdir()
    write_jsonl(out / 'prose-review-candidates.jsonl', picked)
    write_jsonl(out / 'held-prose.jsonl', held)
    review = ['# R4 中文正文候选（第二次筛查）', '',
              f'候选共 {len(picked)} 条。已按固定版本核对来源文件，并与父训练正文及历史候选比对。还没有完成逐条人工审核，暂不入库训练。']
    for row in picked:
        review.extend(['', f'## {row["review_id"]} · {row["source"]}', '',
                       f'原文：[固定版本]({row["origin"]})；许可：[{row["license"]}]({row["license_url"]})；署名：{row["attribution"]}。', '',
                       row['text'], '', '人工结论：待审；备注：'])
    (out / 'prose-review.md').write_text('\n'.join(review) + '\n', encoding='utf-8')

    from sentencepiece import SentencePieceProcessor
    tokenizer = SentencePieceProcessor(model_proto=(ROOT / 'data/petlm/tokens-chinese-v26r1-strict-24k/tokenizer.model').read_bytes())
    tokens = sum(len(tokenizer.encode(r['text'])) + 1 for r in picked)
    magic = screen.parents[1] / 'raw/dialogue-spontaneous-magicdata-r1'
    transcripts = sorted(magic.glob('A*.txt'))
    result = {
        'status': 'pilot_below_training_gate', 'human_review_complete': False, 'training_started': False,
        'parent_screen_manifest_sha256': digest(screen / 'manifest.json'),
        'prose': {'rows': len(picked), 'tokens_with_eos': tokens, 'sources': dict(per_source),
                  'held_by_reason': dict(Counter(r['reason'] for r in held)),
                  'unique_historical_texts_compared': len(seen_text),
                  'historical_candidate_files_compared': len(histories),
                  'deduplication': 'Unicode word characters, 12-character shingle coverage >= 82%; heuristic, not semantic equivalence',
                  'independent_validation_prepared': False},
        'dialogue': {'sft_rows': 0, 'held_oasst1': dialogue[0]['id'],
                     'reason': 'The reply defers the requested narration and asks two more questions.',
                     'magicdata_transcripts_acquired': len(transcripts),
                     'magicdata_revision': '156a68949f65c084ea04710825d21dbdb4ae6519',
                     'magicdata_usage': 'Publisher README limits use to academic research only.',
                     'magicdata_decision': 'Quarantine. Peer conversation snippets are not verified assistant responses; consent, privacy, context and cross-corpus overlap are not cleared.',
                     'magicdata_transcript_hashes': {p.name: digest(p) for p in transcripts}},
        'files': {p.name: digest(p) for p in out.iterdir() if p.is_file()},
    }
    (out / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    summary = ['# R4 候选筛查结果', '',
               f'中文正文：第二次筛查保留 {len(picked)} 条，约 {tokens:,} tokens，分布为 {dict(per_source)}。',
               f'与 {len(histories)} 份历史候选文件中的 {len(seen_text):,} 条去重文本进行近似比对。排除原因：{result["prose"]["held_by_reason"]}。', '',
               'SFT 对话：0 条达到提交人工复核的要求。唯一剩下的 OpenAssistant 对话未完成用户要求，已排除。',
               f'MagicData 的 {len(transcripts)} 个会话声道转写单独保留用于来源评估；发布者限定学术研究使用。没有将人际对话转为助手答案。', '',
               '状态：只完成候选筛查。正文仍偏技术，独立验证未就绪，两类数据均未达到训练门槛。本轮不请用户批准整库，也不启动训练。']
    (out / 'STATUS.md').write_text('\n'.join(summary) + '\n', encoding='utf-8')
    print(json.dumps({'prose': result['prose'], 'sft_rows': 0, 'transcripts': len(transcripts)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen', required=True, type=Path)
    parser.add_argument('--history', action='append', required=True, type=Path)
    args = parser.parse_args()
    run(args.screen.resolve(), [root.resolve() for root in args.history])
