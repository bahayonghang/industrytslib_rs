import copy
import tempfile
import unittest
from pathlib import Path

from evidence import compare, digest, load, save, verify


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / 'issues/13.json'
        self.id = 'optimization:solver:MOEA/D'
        case = {'inputs': {'seed': 3}, 'outputs': {'row': 2}}
        pack = {'items': {self.id: {'sort': case, 'selection': case}}}
        save(self.root / 'references/case.json', pack)
        self.record = dict(id=self.id, task='solver', capability='reference', platform='linux',
                           implementation_version='4.0.1', rule_version='candidate-1', features=['cpu'],
                           device='cpu', precision='float64', branch='sort', client='sdk', batch='1',
                           scenario='synthetic', related_ids=[], applicability='适用', status='reference',
                           approval=None, command='python example.py', error=None, performance=None,
                           reason=None, reference='references/case.json', reference_sha256=digest(pack),
                           input_sha256=digest(case['inputs']), result_sha256=digest(case['outputs']))

    def check(self, records, controlled=None):
        save(self.path, {'schema_version': 1, 'issue': 13, 'records': records})
        return verify(self.path, {self.id}, controlled)

    def test_slash_is_an_id_not_a_directory(self):
        records = [dict(self.record, **changes) for changes in (
            {}, {'branch': 'selection'}, {'client': 'cli'}, {'batch': '2'})]
        self.assertEqual(self.check(records), (4, 0))
        self.assertEqual(load(self.path)['records'][1]['id'], self.id)
        with self.assertRaisesRegex(ValueError, '重复'):
            self.check(records + [copy.deepcopy(records[1])])

    def test_broken_records_do_not_count(self):
        for key in self.record:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                self.check([{k: v for k, v in self.record.items() if k != key}])
        for field, value in [('reference', 'missing.json'), ('reference', '../outside.json'),
                             ('branch', 'other'), ('id', 'invented'), ('status', 'passed'),
                             ('result_sha256', 'a' * 64), ('reference_sha256', 'b' * 64),
                             ('input_sha256', 'c' * 64)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.check([dict(self.record, **{field: value})])

    def test_restricted_is_never_verified_by_metadata_alone(self):
        r = dict(self.record, reference='controlled:case.json')
        self.assertEqual(self.check([r]), (0, 1))
        self.assertEqual(self.check([r], self.root / 'references'), (1, 0))
        with self.assertRaises(ValueError):
            self.check([r], self.root)


class ComparisonTest(unittest.TestCase):
    def test_only_one_preapproved_exact_scope_can_pass(self):
        keys = dict(id='time_series:forecasting:DLinear', task='forecasting', output='prediction',
                    precision='float32', device='cpu', unit='degC')
        rule = dict(keys, near_zero=0.01, resolution=0.001, atol=0.0001, rtol=0.001)
        book = {'version': 'test', 'rules': [rule], 'approval': None}
        self.assertEqual(compare(book, keys, [1.0], [1.0]), 'difference_only')
        book['approval'] = {'reviewer': 'test-reviewer', 'date': '2026-12-01',
                            'sha256': digest({'version': 'test', 'rules': [rule]})}
        self.assertEqual(compare(book, keys, [0.0, 100.0], [0.0001, 100.09]), 'passed')
        self.assertEqual(compare(book, keys, [0.0], [0.0002]), 'failed')
        self.assertEqual(compare(book, keys, [0.0], [[0.0]]), 'failed')
        self.assertEqual(compare(book, keys, [1.0], [True]), 'failed')
        self.assertEqual(compare(book, keys, [0.0], [float('nan')]), 'failed')
        for key in keys:
            with self.subTest(key=key):
                self.assertEqual(compare(book, dict(keys, **{key: 'uncovered'}), [1.0], [1.0]), 'difference_only')
        rule['atol'] = 1.0
        self.assertEqual(compare(book, keys, [1.0], [1.0]), 'difference_only')
        book['rules'].append(rule)
        book['approval']['sha256'] = digest({'version': 'test', 'rules': book['rules']})
        self.assertEqual(compare(book, keys, [1.0], [1.0]), 'difference_only')
