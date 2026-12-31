"""固定环境内检查参考采集的来源隔离与判据；不读取任何生产数据。"""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import monitoring
from casebook import APPROVAL, VERSION, describe, scope
from check_cases import compare
from evidence import ROOT, _approved_at, digest, load, numerical_rule, preapproved
from freeze_cases import capture
from samples import synthetic


class ApprovalTest(unittest.TestCase):
    def test_other_versions_dates_and_recomputed_seals_cannot_grant_approval(self):
        book = load(ROOT / f'evidence/rules/{VERSION}.json')
        self.assertIsNotNone(_approved_at(book))
        self.assertFalse(preapproved(book, APPROVAL['date']))
        self.assertIsNone(_approved_at(dict(book, approval=None)))
        self.assertIsNone(_approved_at(dict(book, version='4.0.1-p1-candidate-1')))
        self.assertIsNone(_approved_at(dict(book, approval=dict(APPROVAL, reviewer='other'))))
        book['rules'][0]['atol'] = 100.
        book['approval']['sha256'] = digest({k: v for k, v in book.items() if k != 'approval'})
        self.assertIsNone(_approved_at(book))


class CasebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 用第二条不同的合成序列走受控目录的分派，不写入正式档案。
        with tempfile.TemporaryDirectory() as tmp:
            cls.packs = capture(72, monitoring, {}, 2, [2. * x + 3. for x in synthetic()], Path(tmp))

    def test_only_data_dependent_work_replays_the_second_sequence(self):
        rules = {}
        ticket = describe(72, self.packs, monitoring, rules)
        private = ticket['references']['yangquan']['cases']['yangquan']
        self.assertEqual(set(private), {'rolling', 'perturbed'})
        self.assertNotEqual(private['rolling']['input_sha256'], private['perturbed']['input_sha256'])
        self.assertEqual(self.packs['synthetic']['items']['synthetic']['events']['outputs']['residual_unit'], 'kPa')
        table = {'rules': list(rules.values())}
        kpa = scope(None, 'delayed_labels', 'residual', 'sample', 'synthetic', 'float64')
        self.assertEqual(kpa['unit'], 'kPa')
        self.assertIsNotNone(numerical_rule(table, kpa))
        self.assertIsNone(numerical_rule(table, dict(kpa, unit='degC')))
        self.assertIsNone(numerical_rule(table, dict(kpa, id='monitoring')))
        self.assertIsNone(numerical_rule(table, dict(kpa, task='regressor')))
        self.assertFalse(preapproved(table, '2026-01-01T00:00:00Z'))

    def test_rejects_stale_copies_unregistered_outputs_and_nonfinite_values(self):
        clean = self.packs['synthetic']['items']['synthetic']
        for fault in ('extra', 'omitted', 'substitution', 'output', 'nan', 'rename'):
            with self.subTest(fault=fault):
                packs = deepcopy(self.packs)
                rows = packs['yangquan']['items']['yangquan']
                if fault == 'extra':
                    rows['drift'] = clean['drift']
                elif fault == 'omitted':
                    del rows['perturbed']
                elif fault == 'substitution':
                    rows['rolling'] = clean['rolling']
                elif fault == 'output':
                    rows['rolling']['outputs']['hidden_copy'] = clean['drift']['outputs']
                elif fault == 'nan':
                    rows['rolling']['inputs']['values'][0] = float('nan')
                else:
                    packs['synthetic']['items'] = {'monitoring': clean}
                with self.assertRaises(ValueError):
                    describe(72, packs, monitoring, {})

    def test_second_capture_cannot_replace_input_output_or_tolerance(self):
        rules = {}
        ticket = describe(72, self.packs, monitoring, rules)
        first = dict(tickets={'72': ticket}, rules=list(rules.values()), approval=None,
                     frozen_at='2026-01-01T00:00:00Z')
        second = dict(first, frozen_at='2026-01-02T00:00:00Z')
        self.assertEqual(compare(first, second), digest({k: v for k, v in first.items() if k != 'approval'}))
        for key in ('atol', 'input_sha256', 'result_sha256'):
            with self.subTest(key=key):
                changed = deepcopy(second)
                if key == 'atol':
                    changed['rules'][0][key] = 1.
                else:
                    ref = changed['tickets']['72']['references']['yangquan']
                    ref['cases']['yangquan']['rolling'][key] = '0' * 64
                with self.assertRaises(ValueError):
                    compare(first, changed)
