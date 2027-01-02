"""核对 4.0.1-cpu-8（#25）待批参考契约、顶层零三方依赖与 8 模型边界不变量。"""

import ast
import importlib.util
import unittest
from copy import deepcopy
from pathlib import Path

import casebook_cpu8
import graph_lf_world

HAS_TORCH = importlib.util.find_spec('torch') is not None
STDLIB = set(__import__('sys').stdlib_module_names)


class Cpu8CasebookTest(unittest.TestCase):
    def test_generator_has_only_stdlib_top_level_imports(self):
        src = Path(__file__).with_name('graph_lf_world.py').read_text(encoding='utf-8')
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split('.')[0], STDLIB)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                self.assertIn(node.module.split('.')[0], STDLIB)

    def test_version_and_approved_manifest(self):
        from evidence import ROOT, _approved_at, load

        self.assertEqual(casebook_cpu8.VERSION, '4.0.1-cpu-8')
        self.assertIsNotNone(casebook_cpu8.APPROVAL)
        self.assertEqual(set(casebook_cpu8.GENERATORS), {25})
        self.assertEqual(len(casebook_cpu8.IDS[25]), 8)
        book = load(ROOT / 'evidence/rules/4.0.1-cpu-8.json')
        self.assertEqual(book['version'], '4.0.1-cpu-8')
        self.assertEqual(set(book['tickets']), {'25'})
        self.assertEqual(book['approval'], casebook_cpu8.APPROVAL)
        self.assertIsNotNone(_approved_at(book))
        synth_cases = book['tickets']['25']['references']['synthetic']['cases']
        yq_cases = book['tickets']['25']['references']['yangquan']['cases']
        self.assertEqual(set(synth_cases), set(casebook_cpu8.IDS[25]))
        self.assertEqual(set(yq_cases), set(casebook_cpu8.IDS[25]))
        synth_total = sum(len(v) for v in synth_cases.values())
        yq_total = sum(len(v) for v in yq_cases.values())
        self.assertEqual(synth_total, 35)
        self.assertEqual(yq_total, 35)
        for name in casebook_cpu8.IDS[25]:
            obj = synth_cases[name]['train_401']['object']
            self.assertEqual(len(obj['sha256']), 64)
            self.assertTrue(obj['reference'].startswith('controlled:4.0.1-cpu-8-25-'))

    def test_rejects_unregistered_output_and_reused_yangquan_input(self):
        sample = {'m': {'b': {'inputs': {'x': [1.0]}, 'outputs': {'y': [2.0]}}}}
        mod = type('M', (), {'OUTPUTS': {'m': {'y': 'tensor'}}, 'TASKS': {'m': {'b': 't'}}})
        old_ids = dict(casebook_cpu8.IDS)
        casebook_cpu8.IDS = {**old_ids, 99: ('m',)}
        try:
            packs = {'synthetic': {'items': sample}, 'yangquan': {'items': deepcopy(sample)}}
            with self.assertRaisesRegex(ValueError, '重复使用合成输入'):
                casebook_cpu8.describe(99, packs, mod, {})
            packs['yangquan']['items']['m']['b']['inputs']['x'] = [3.0]
            packs['synthetic']['items']['m']['b']['outputs']['extra'] = [1.0]
            with self.assertRaisesRegex(ValueError, '输出未绑定'):
                casebook_cpu8.describe(99, packs, mod, {})
        finally:
            casebook_cpu8.IDS = old_ids

    @unittest.skipUnless(HAS_TORCH, 'requires torch in fixed reference env')
    def test_generated_pack_contracts_and_checkpoints(self):
        from samples import synthetic

        items = graph_lf_world.generate(synthetic())
        self.assertEqual(set(items), set(casebook_cpu8.IDS[25]))
        self.assertEqual(sum(len(v) for v in items.values()), 35)
        for name in casebook_cpu8.IDS[25]:
            contract = items[name]['contract']['outputs']
            self.assertTrue(contract['backward_reachable'])
            self.assertTrue(contract['const_all_finite'])
            self.assertFalse(contract['cuda_fast_path_used'])
            blob = graph_lf_world.legacy_checkpoint(name, items[name]['train_401']['inputs'])
            self.assertGreater(len(blob), 100)

        gcg = items['time_series:forecasting:GCGNet']['contract']['outputs']
        self.assertTrue(gcg['adj_symmetry_exact'])
        self.assertTrue(gcg['ffn_grad_exact_zero'])

        gtf = items['time_series:forecasting:GTFTS']['contract']['outputs']
        self.assertTrue(gtf['eval_ignores_y_future_and_x_dec'])
        self.assertTrue(gtf['y_future_pred_grad_exact_zero'])
        self.assertTrue(gtf['y_future_aux_grad_nonzero'])
        self.assertTrue(gtf['adjacency_binary'])
        offdiag_ones = sum(
            gtf['adjacency'][b][i][j]
            for b in range(len(gtf['adjacency']))
            for i in range(len(gtf['adjacency'][b]))
            for j in range(len(gtf['adjacency'][b][i]))
            if i != j
        )
        self.assertGreater(offdiag_ones, 0.0)
        self.assertLess(offdiag_ones, 12.0)

        dag = items['time_series:forecasting:DAG']['contract']['outputs']
        self.assertTrue(dag['x_mark_dec_invariant'])
        self.assertTrue(dag['historical_aux_zero'])
        self.assertTrue(dag['beta_scale_exact'])

        lfp = items['time_series:forecasting:LFCondPatchTSTWorld']['contract']['outputs']
        self.assertFalse(lfp['mamba_ssm_used'])
        self.assertEqual(lfp['input_backward'], 'inplace_version')
        self.assertTrue(lfp['main_lf_invariant_when_no_mod'])
        self.assertTrue(lfp['quality_lf_sensitive'])
        self.assertTrue(lfp['main_lf_sensitive_when_mod'])

        lft = items['time_series:forecasting:LFCondTimeMixerWorld']['contract']['outputs']
        self.assertFalse(lft['mamba_ssm_used'])
        self.assertTrue(lft['main_lf_invariant_when_no_mod'])
        self.assertTrue(lft['quality_lf_sensitive'])
        self.assertTrue(lft['main_lf_sensitive_when_mod'])
        for lf_id in (
            'time_series:forecasting:LFCondMambaMoEWorld',
            'time_series:forecasting:LFCondPatchTSTWorld',
            'time_series:forecasting:LFCondTimeMixerWorld',
        ):
            self.assertEqual(items[lf_id]['train_401']['inputs']['adam_eps'], 1e-5)

        fcv = items['time_series:forecasting:FutureCVAdapterTimeMixer']['contract']['outputs']
        self.assertTrue(fcv['pretrain_returns_single'])
        self.assertFalse(fcv['pretrain_has_quality_head'])
        self.assertTrue(fcv['future_cv_sensitive'])
        self.assertTrue(fcv['hidden_future_invariant'])
        self.assertTrue(fcv['quality_head_zero_init'])
        self.assertTrue(fcv['quality_grad_to_main_zero'])
        self.assertTrue(fcv['legacy_full_missing_ok'])
        self.assertTrue(fcv['legacy_partial_missing_error'])
        self.assertTrue(fcv['respond_eligible'])
        self.assertTrue(fcv['non_responsive_rejected'])

    def test_cpu8_expected_records_and_evaluator(self):
        from datetime import UTC, datetime

        from evidence import ROOT, load
        from native import CPU8_TICKETS, evaluate, expected_records

        self.assertIn(25, CPU8_TICKETS)
        rows = expected_records(ROOT / 'evidence', 25)
        self.assertEqual(len(rows), 70)
        book = load(ROOT / 'evidence/rules/4.0.1-cpu-8.json')
        ref = load(ROOT / 'evidence/references/25.json')
        sample_case = ref['items']['time_series:forecasting:TimeMixer']['contract']
        now = datetime.now(UTC).isoformat()
        status, err = evaluate(
            book,
            'time_series:forecasting:TimeMixer',
            'contract',
            'synthetic',
            sample_case,
            sample_case['outputs'],
            now,
            issue=25,
            task='long_term_forecast',
        )
        self.assertEqual(status, 'passed', err)

        tampered = deepcopy(sample_case['outputs'])
        tampered['backward_reachable'] = False
        bad_status, bad_err = evaluate(
            book,
            'time_series:forecasting:TimeMixer',
            'contract',
            'synthetic',
            sample_case,
            tampered,
            now,
            issue=25,
            task='long_term_forecast',
        )
        self.assertNotEqual(bad_status, 'passed')
        self.assertIsNotNone(bad_err)


if __name__ == '__main__':
    unittest.main()
