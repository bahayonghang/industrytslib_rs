"""这组检查仅用标准库和可再分发参考，不加载 Python 上游。"""

import unittest

from evidence import ROOT, compare, digest, inventory, load, verify, verify_freeze


class ReleasedPackageTests(unittest.TestCase):
    def test_complete_public_and_controlled_records(self):
        root = ROOT / 'evidence'
        ids = set(inventory())
        self.assertEqual(verify(root / 'issues/2.json', ids), (8, 0))
        self.assertEqual(verify(root / 'issues/3.json', ids), (40, 40))
        verify_freeze(root)
        reports = [load(root / 'references' / f'catalog-{profile}.json')['report']
                   for profile in ('core', 'optional')]
        for report in reports:
            for profile in report['profiles']:
                rows = profile['items']
                self.assertEqual(len(rows), len(ids))
                self.assertEqual({row['id'] for row in rows}, ids)
                self.assertIn('optimization:solver:MOEA/D', ids)
                for row in rows:
                    if row['status'].endswith('_failed') or row['status'] == 'unregistered':
                        self.assertTrue(row['differences'], row['id'])

    def test_public_example_with_no_python_upstream(self):
        pack = load(ROOT / 'evidence/references/synthetic.json')['items']
        forward = pack['direct:preprocess:impute_forward_fill']['limited']
        source = forward['inputs']['values']['signal']
        filled = forward['outputs']['values']['signal']
        self.assertEqual(filled[:2], [None, None])
        self.assertEqual(filled[18:21], [source[17], source[17], None])
        self.assertTrue(forward['outputs']['missing']['signal'][20])
        ridge = pack['MLTrainer:regressor:Ridge']['rank_deficient']
        out = ridge['outputs']
        for row, forecast in zip(out['design'], out['prediction'], strict=True):
            for coef, intercept, y in zip(out['coefficients'], out['intercept'], forecast, strict=True):
                prediction = intercept + sum(x * w for x, w in zip(row, coef, strict=True))
                self.assertAlmostEqual(prediction, y, places=12)

    def test_actual_candidate_cannot_authorize_itself(self):
        root = ROOT / 'evidence'
        book = load(root / 'rules/4.0.1-p1-candidate-1.json')
        scope = dict(id='time_series:forecasting:DLinear', task='forecasting', output='prediction',
                     precision='float32', device='cpu', unit='degC')
        matching = [row for row in book['rules'] if all(row[k] == v for k, v in scope.items())]
        self.assertEqual(len(matching), 1)
        self.assertEqual(compare(book, scope, [0.0], [0.0]), 'difference_only')
        self.assertEqual(compare(book, dict(scope, device='cuda'), [0.0], [0.0]), 'difference_only')
        with self.assertRaises(ValueError):
            digest({'score': float('nan')})
