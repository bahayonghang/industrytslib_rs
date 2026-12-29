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
        self.path = self.root / 'issues/101.json'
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
                           result='references/case.json', comparison_at=None,
                           input_sha256=digest(case['inputs']), result_sha256=digest(case['outputs']))

    def check(self, records, controlled=None):
        save(self.path, {'schema_version': 1, 'issue': 101, 'records': records})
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

    def test_missing_outputs_require_an_explicit_failure_or_blocker(self):
        record = dict(self.record, result=None, result_sha256=None, reason='缺受控运行环境')
        for status in ('blocked', 'failed'):
            self.assertEqual(self.check([dict(record, status=status)]), (1, 0))
        for reason in (None, '  ', True):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                self.check([dict(record, status='blocked', reason=reason)])
        with self.assertRaises(ValueError):
            self.check([record])

    def test_restricted_is_never_verified_by_metadata_alone(self):
        r = dict(self.record, reference='controlled:case.json', result='controlled:case.json')
        self.assertEqual(self.check([r]), (0, 1))
        self.assertEqual(self.check([r], self.root / 'references'), (1, 0))
        with self.assertRaises(ValueError):
            self.check([r], self.root)


class ComparisonTest(unittest.TestCase):
    def test_only_one_preapproved_exact_scope_can_pass(self):
        keys = dict(id='time_series:forecasting:DLinear', task='forecasting', output='prediction',
                    precision='float32', device='cpu', unit='degC')
        rule = dict(keys, near_zero=0.01, resolution=0.001, atol=0.0001, rtol=0.001)
        book = {'version': 'test', 'frozen_at': '2024-01-01T00:00:00Z', 'rules': [rule], 'approval': None}
        def check(ref, actual, scope=keys):
            return compare(book, scope, ref, actual, generated_at='2024-01-03T00:00:00Z')
        self.assertEqual(check([1.0], [1.0]), 'difference_only')
        book['approval'] = {'reviewer': 'test-reviewer', 'date': '2024-01-02T00:00:00Z',
                            'sha256': digest({k: v for k, v in book.items() if k != 'approval'})}
        self.assertEqual(compare(book, keys, [1.0], [1.0]), 'difference_only')
        for field, bad in [('date', '2023-01-01T00:00:00Z'), ('date', '2024-01-04T00:00:00Z'),
                           ('date', '2099-01-01T00:00:00Z'), ('date', 'not-a-date'), ('reviewer', ' '),
                           ('reviewer', ['no'])]:
            approval = book['approval']
            book['approval'] = dict(approval, **{field: bad})
            self.assertEqual(check([1.0], [1.0]), 'difference_only')
            book['approval'] = approval
        self.assertEqual(check([0.0, 100.0], [0.0001, 100.09]), 'passed')
        self.assertEqual(check([0.0], [0.0002]), 'failed')
        self.assertEqual(check([0.0], [[0.0]]), 'failed')
        self.assertEqual(check({'flag': [True]}, {'flag': [1]}), 'failed')
        self.assertEqual(check({'x': [1.0]}, {'x': [1.00000001]}), 'passed')
        self.assertEqual(check({'x': []}, {'y': []}), 'failed')
        self.assertEqual(check([1.0], [True]), 'failed')
        self.assertEqual(check([0.0], [float('nan')]), 'failed')
        for key in keys:
            with self.subTest(key=key):
                self.assertEqual(check([1.0], [1.0], dict(keys, **{key: 'uncovered'})), 'difference_only')
        rule['atol'] = 1.0
        self.assertEqual(check([1.0], [1.0]), 'difference_only')
        book['rules'].append(rule)
        book['approval']['sha256'] = digest({k: v for k, v in book.items() if k != 'approval'})
        self.assertEqual(check([1.0], [1.0]), 'difference_only')
