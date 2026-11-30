from pathlib import Path
import tempfile
import unittest

from petlm.prepare_v6r5_dev_only import build


class PrepareV6R5DevelopmentOnlyTests(unittest.TestCase):
    def test_real_reviewed_data_uses_development_only(self):
        root = Path(__file__).parents[1]
        reviewed = root / 'data' / 'petlm' / 'dialogue' / 'human-review-v6r5-final'
        tokenizer = root / 'data' / 'petlm' / 'tokens-chinese-v17-stage7-24k' / 'tokenizer.model'
        with tempfile.TemporaryDirectory() as directory:
            report = build(reviewed, tokenizer, Path(directory) / 'prepared')
            self.assertIn('Internal-test files were not parsed', report['isolation'])
            for capability in report['capabilities'].values():
                self.assertEqual(capability['counts'], {'train': 64, 'validation': 16})
                self.assertFalse(capability['internal_test_used'])


if __name__ == '__main__':
    unittest.main()
