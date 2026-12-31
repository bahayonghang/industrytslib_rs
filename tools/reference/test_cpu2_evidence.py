"""4.0.1-cpu-2 六票核验器契约测试；只使用合成夹具和临时目录。"""

import copy
import tempfile
import unittest
from pathlib import Path

from casebook import VERSION
from evidence import ROOT, digest, inventory, load, save, verify
from native import CPU2_TICKETS, evaluate, expected_records


class Cpu2EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.root = ROOT / 'evidence'
        self.book = load(self.root / f'rules/{VERSION}.json')
        self.ids = set(inventory())
        self.stamp = '2026-12-31T01:00:00Z'

    def test_cpu2_tickets_match_approved_manifest(self):
        self.assertEqual(set(CPU2_TICKETS), {18, 19, 29, 34, 35, 72})
        rows19 = expected_records(self.root, 19)
        tasks19 = {r['task'] for r in rows19.values()}
        self.assertEqual(tasks19, {
            'long_term_forecast', 'short_term_forecast', 'classification',
            'imputation', 'anomaly_detection',
        })
        rows72 = expected_records(self.root, 72)
        self.assertEqual(len(rows72), 7)
        for (_, branch, scenario), row in rows72.items():
            self.assertIsNone(row['id'])
            self.assertEqual(row['scenario'], scenario)
            self.assertEqual(row['related_ids'], [
                'MLTrainer:regressor:Ridge', 'MLTrainer:regressor:LinearRegression',
            ])
            if branch in ('rolling', 'perturbed'):
                self.assertEqual(row['task'], 'regressor')
            elif branch == 'events':
                self.assertEqual(row['task'], 'delayed_labels')
            elif branch == 'drift':
                self.assertEqual(row['task'], 'drift')
            elif branch == 'consumer':
                self.assertEqual(row['task'], 'extension')

    def test_cpu2_evaluate_enforces_exact_and_per_field_tolerance(self):
        ref_pack = load(self.root / 'references/72.json')
        case = ref_pack['items']['synthetic']['events']
        ok_status, ok_err = evaluate(
            self.book, None, 'events', 'synthetic', case, copy.deepcopy(case['outputs']), self.stamp,
            issue=72, task='delayed_labels',
        )
        self.assertEqual(ok_status, 'passed')
        self.assertIsNone(ok_err['first_difference'])

        # 精确离散字段不可放宽
        bad_exact = copy.deepcopy(case['outputs'])
        bad_exact['feasible'][0] = not bad_exact['feasible'][0]
        st, err = evaluate(
            self.book, None, 'events', 'synthetic', case, bad_exact, self.stamp,
            issue=72, task='delayed_labels',
        )
        self.assertEqual(st, 'failed')
        self.assertEqual(err['first_difference'], 'feasible[0]')

        # 浮点字段超限必须判失败（kPa 档 atol=1e-8, rtol=1e-9）
        bad_num = copy.deepcopy(case['outputs'])
        bad_num['residual'][0][0] += 1e-3
        st, err = evaluate(
            self.book, None, 'events', 'synthetic', case, bad_num, self.stamp,
            issue=72, task='delayed_labels',
        )
        self.assertEqual(st, 'failed')
        self.assertEqual(err['first_difference'], 'residual[0][0]')

        # 未经批准时间之前只报 difference_only
        st, _ = evaluate(
            self.book, None, 'events', 'synthetic', case, copy.deepcopy(case['outputs']),
            self.book['approval']['date'], issue=72, task='delayed_labels',
        )
        self.assertEqual(st, 'difference_only')

    def test_cpu2_result_pack_requires_exact_bidirectional_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ref_pack = load(self.root / 'references/72.json')
            ref_sha = digest(ref_pack)
            save(base / 'references/72.json', ref_pack)
            save(base / f'rules/{VERSION}.json', self.book)
            case = ref_pack['items']['synthetic']['events']
            rec = dict(
                id=None, implementation_version='0.1.0', task='delayed_labels',
                capability='monitoring', platform='win32-AMD64', device='cpu',
                precision='float64', rule_version=VERSION, scenario='synthetic',
                branch='events', client='rust-sdk', batch='b1', features=['monitoring'],
                related_ids=['MLTrainer:regressor:Ridge', 'MLTrainer:regressor:LinearRegression'],
                applicability='synthetic/events', reference='references/72.json',
                reference_sha256=ref_sha, input_sha256=digest(case['inputs']),
                result_sha256=digest(case['outputs']), approval=self.book['approval'],
                command='test', status='passed', reason=None, error=None, performance=None,
                result='runs/72.json', comparison_at=self.stamp,
            )
            good_item = {
                'client': 'rust-sdk', 'batch': 'b1',
                'input_sha256': rec['input_sha256'], 'comparison_at': self.stamp,
                'outputs': case['outputs'],
            }
            # 多余分支须被拒绝
            save(base / 'runs/72.json', {'items': {'synthetic': {'events': good_item, 'extra': good_item}}})
            index = base / 'issues/72.json'
            save(index, {'schema_version': 1, 'issue': 72, 'records': [rec]})
            with self.assertRaisesRegex(ValueError, '分支不符|不完整|多余'):
                verify(index, self.ids, frozen=base)

    def test_multiple_controlled_roots_reject_conflicting_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            c1, c2 = base / 'c1', base / 'c2'
            save(c1 / 'shared.json', {'items': {'x': {'a': {'inputs': {'v': 1}, 'outputs': {'o': 1}}}}})
            save(c2 / 'shared.json', {'items': {'x': {'a': {'inputs': {'v': 1}, 'outputs': {'o': 2}}}}})
            ref = {'items': {'MLTrainer:regressor:Ridge': {'b': {'inputs': {'v': 1}, 'outputs': {'o': 1}}}}}
            save(base / 'references/r.json', ref)
            rec = dict(
                id='MLTrainer:regressor:Ridge', implementation_version='4.0.1', task='regressor',
                capability='reference', platform='win32-AMD64', device='cpu',
                precision='float64', rule_version='x', scenario='synthetic',
                branch='b', client='sdk', batch='1', features=['cpu'], related_ids=[],
                applicability='x', reference='controlled:shared.json',
                reference_sha256=digest(load(c1 / 'shared.json')),
                input_sha256=digest({'v': 1}), result_sha256=digest({'o': 1}),
                approval=None, command='x', status='reference', reason=None, error=None,
                performance=None, result='controlled:shared.json', comparison_at=None,
            )
            save(base / 'issues/101.json', {'schema_version': 1, 'issue': 101, 'records': [rec]})
            with self.assertRaisesRegex(ValueError, '冲突'):
                verify(base / 'issues/101.json', self.ids, [c1, c2], frozen=base)

    def test_dotted_controlled_reference_allowed_and_traversal_rejected(self):
        from evidence import _case

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ref_name = 'reference-4.0.1-cpu-2-18.json'
            pack = {'items': {'synthetic': {'a': {'inputs': {'v': 1}, 'outputs': {'o': 2}}}}}
            save(base / ref_name, pack)
            rec = {
                'id': None, 'scenario': 'synthetic', 'branch': 'a',
                'reference': f'controlled:{ref_name}', 'reference_sha256': digest(pack),
            }
            case = _case(rec['reference'], rec, base, base, {})
            self.assertEqual(case['outputs'], {'o': 2})
            for bad in (
                'controlled:../escape.json',
                'controlled:dir/../escape.json',
                'controlled:.hidden.json',
                'controlled:bad..name.json',
                'controlled:/abs.json',
            ):
                with self.assertRaisesRegex(ValueError, '相对路径'):
                    _case(bad, rec, base, base, {})

    def test_conversion_scripts_reject_tampered_sha256_before_importing_ml_libs(self):
        import importlib.util
        import sys

        rules = self.root / f'rules/{VERSION}.json'
        for script_name, module_name, blocked_lib in (
            ('convert_attention_pth.py', '_test_conv_pth', 'torch'),
            ('convert_cpu2_joblib.py', '_test_conv_joblib', 'joblib'),
        ):
            spec = importlib.util.spec_from_file_location(module_name, ROOT / 'tools' / script_name)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            allowlist = mod.load_allowlist(rules)
            sample_name, sample_spec = next(iter(sorted(allowlist.items())))
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                tampered = base / sample_name
                tampered.write_bytes(b'tampered-bytes')
                prev = sys.modules.get(blocked_lib)
                sys.modules[blocked_lib] = None
                try:
                    with self.assertRaisesRegex(ValueError, 'SHA-256'):
                        mod.convert_one(tampered, base / 'out', sample_spec)
                    self.assertFalse((base / 'out').exists())
                finally:
                    if prev is None:
                        sys.modules.pop(blocked_lib, None)
                    else:
                        sys.modules[blocked_lib] = prev
