import tempfile
from pathlib import Path
import unittest
from petlm.generalization_guard import check_splits, freeze, claim_once, verify


def row(identifier, group, origin, text):
    return dict(id=identifier, group_id=group, origin_id=origin, turns=[text])


class GeneralizationGuardTests(unittest.TestCase):
    def test_group_and_source_cannot_cross_splits(self):
        a = row('A', 'scenario-a', 'source-a', '我正在选择周末的阅读材料。')
        for b in (row('B', 'scenario-a', 'source-b', '这里有一个新问题。'),
                  row('B', 'scenario-b', 'source-a', '这里有一个新问题。')):
            with self.assertRaisesRegex(ValueError, 'Provenance'):
                check_splits({'development': [a], 'holdout': [b]})

    def test_short_exact_and_long_near_duplicates_are_blocked(self):
        for first, second in (('先做什么？', '先做什么。'),
                ('我准备把衣柜里的冬季衣服分类整理然后收进两个不同的盒子。',
                 '我准备把衣柜里的冬季衣服分类整理再收进两个不同的盒子。')):
            with self.assertRaisesRegex(ValueError, 'Text leakage'):
                check_splits({'train': [row('A', 'g1', 'o1', first)],
                              'validation': [row('B', 'g2', 'o2', second)]})

    def test_answer_overlap_and_incomplete_provenance_blocked(self):
        a = row('A', 'g1', 'o1', '甲'); a['turns'] = [dict(user='甲', assistant='不连接未知设备。')]
        b = row('B', 'g2', 'o2', '不连接未知设备。')
        with self.assertRaises(ValueError):
            check_splits({'train': [a], 'holdout': [b]})
        del b['group_id']
        with self.assertRaises(ValueError):
            check_splits({'holdout': [b]})

    def test_new_groups_pass_and_evaluation_can_only_be_claimed_once(self):
        result = check_splits({'development': [row('A', 'g1', 'o1', '请解释气球为什么能膨胀。')],
                              'holdout': [row('B', 'g2', 'o2', '如何分类收纳不同尺寸的袜子？')]})
        self.assertEqual(result['rows'], 2)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); source = root / 'source.txt'; source.write_text('frozen')
            manifest = root / 'manifest.json'; marker = root / 'consumed.json'
            freeze(manifest, [source], {'decoder': 'fixed'})
            claim_once(manifest, marker)
            with self.assertRaises(FileExistsError):
                claim_once(manifest, marker)
            source.write_text('changed')
            with self.assertRaises(ValueError):
                verify(manifest)
