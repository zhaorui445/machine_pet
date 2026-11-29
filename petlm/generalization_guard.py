"""Fail closed on split leakage and repeated use of a frozen evaluation.

This verifies declared provenance and text similarity, not human independence.
It never authorizes training or marks data as human reviewed.
"""
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re


def normalized(text):
    return re.sub(r'[\W_]+', '', text).lower()


def conversation(row):
    texts = []
    for turn in row['turns']:
        if isinstance(turn, str):
            texts.append(turn)
        elif isinstance(turn, dict):
            texts.extend(turn[k] for k in ('user', 'assistant') if isinstance(turn.get(k), str))
        else:
            raise ValueError('Unsupported dialogue turn')
    if not texts or not all(text.strip() for text in texts):
        raise ValueError('Empty dialogue')
    return texts


def check_splits(partitions, *, threshold=.82):
    if not .5 <= threshold < 1:
        raise ValueError('Invalid similarity threshold')
    previous, count = [], 0
    for split, rows in partitions.items():
        local_ids = set()
        for row in rows:
            if not all(isinstance(row.get(k), str) and row[k] for k in ('id', 'group_id', 'origin_id')):
                raise ValueError('Missing id, scenario group or provenance origin')
            if row['id'] in local_ids:
                raise ValueError('Duplicate row id')
            local_ids.add(row['id'])
            turns = [normalized(text) for text in conversation(row)]
            if not all(turns):
                raise ValueError('Empty normalized text')
            for old_split, old, old_turns in previous:
                if old_split == split:
                    continue
                if row['group_id'] == old['group_id'] or row['origin_id'] == old['origin_id']:
                    raise ValueError(f'Provenance/group leakage: {split}/{row["id"]} versus {old_split}/{old["id"]}')
                for current in turns:
                    for past in old_turns:
                        if current == past or (min(len(current), len(past)) >= 18
                            and SequenceMatcher(None, current, past).ratio() >= threshold):
                            raise ValueError(f'Text leakage: {split}/{row["id"]} versus {old_split}/{old["id"]}')
            previous.append((split, row, turns))
            count += 1
    return {'rows': count, 'partitions': {k: len(v) for k, v in partitions.items()},
            'near_threshold': threshold, 'minimum_characters': 18,
            'limitation': 'Does not prove semantic or human-review independence.'}


def digest(path):
    from hashlib import file_digest
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def freeze(path, paths, metadata):
    value = {'hashes': {str(Path(p).resolve()): digest(p) for p in paths}, 'metadata': metadata}
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
    return value


def verify(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    for name, expected in value['hashes'].items():
        if digest(name) != expected:
            raise ValueError(f'Frozen input changed: {name}')
    return value


def claim_once(manifest, marker):
    """Reserve the evaluation BEFORE producing outputs, including failed attempts."""
    value = verify(manifest)
    with Path(marker).open('x', encoding='utf-8') as stream:
        json.dump({'manifest_sha256': digest(manifest), 'status': 'consumed_before_generation'}, stream)
    return value
