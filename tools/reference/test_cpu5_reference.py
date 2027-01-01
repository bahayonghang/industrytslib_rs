"""核对 4.0.1-cpu-5（#27）参考契约、绑定完整性、因果追溯反事实与零差不变量。"""

import importlib.util
import unittest
from copy import deepcopy

import casebook_cpu5
import fusion
from samples import synthetic


HAS_TORCH = importlib.util.find_spec('torch') is not None


class Cpu5CasebookTest(unittest.TestCase):
    def test_version_and_approval_manifest(self):
        from evidence import ROOT, _approved_at, load

        self.assertEqual(casebook_cpu5.VERSION, '4.0.1-cpu-5')
        self.assertIsNotNone(casebook_cpu5.APPROVAL)
        self.assertEqual(set(casebook_cpu5.GENERATORS), {27})
        self.assertEqual(len(casebook_cpu5.IDS[27]), 4)
        book = load(ROOT / 'evidence/rules/4.0.1-cpu-5.json')
        self.assertEqual(book['version'], '4.0.1-cpu-5')
        self.assertEqual(set(book['tickets']), {'27'})
        self.assertEqual(book['approval'], casebook_cpu5.APPROVAL)
        self.assertIsNotNone(_approved_at(book))

    def test_rejects_unregistered_output_and_reused_yangquan_input(self):
        sample = {'m': {'b': {'inputs': {'x': [1.0]}, 'outputs': {'y': [2.0]}}}}
        mod = type('M', (), {'OUTPUTS': {'m': {'y': 'tensor'}}, 'TASKS': {'m': {'b': 't'}}})
        old_ids = dict(casebook_cpu5.IDS)
        casebook_cpu5.IDS = {**old_ids, 99: ('m',)}
        try:
            packs = {'synthetic': {'items': sample}, 'yangquan': {'items': deepcopy(sample)}}
            with self.assertRaisesRegex(ValueError, '重复使用合成输入'):
                casebook_cpu5.describe(99, packs, mod, {})
            packs['yangquan']['items']['m']['b']['inputs']['x'] = [3.0]
            packs['synthetic']['items']['m']['b']['outputs']['extra'] = [1.0]
            with self.assertRaisesRegex(ValueError, '输出未绑定'):
                casebook_cpu5.describe(99, packs, mod, {})
        finally:
            casebook_cpu5.IDS = old_ids

    def test_cpu5_expected_records_and_evaluator(self):
        from datetime import UTC, datetime

        from evidence import ROOT, load
        from native import CPU5_TICKETS, evaluate, expected_records

        root = ROOT / 'evidence'
        book = load(root / 'rules/4.0.1-cpu-5.json')
        self.assertEqual(set(CPU5_TICKETS), {27})
        self.assertEqual(len(expected_records(root, 27)), 42)
        stamp = datetime.now(UTC).isoformat()

        name = 'time_series:fusion:WaFiNetControlOnly'
        ref = load(root / 'references/27.json')['items'][name]['contract']
        if casebook_cpu5.APPROVAL is None:
            self.assertEqual(
                evaluate(book, name, 'contract', 'synthetic', ref,
                         deepcopy(ref['outputs']), stamp, issue=27, task='soft_sensor')[0],
                'difference_only',
            )
            return
        ok_st, ok_err = evaluate(
            book, name, 'contract', 'synthetic', ref,
            deepcopy(ref['outputs']), stamp, issue=27, task='soft_sensor',
        )
        self.assertEqual((ok_st, ok_err['first_difference']), ('passed', None))
        bad_exact = deepcopy(ref['outputs'])
        bad_exact['omitted_vs_orig_max_diff'] = 1e-6
        self.assertEqual(
            evaluate(book, name, 'contract', 'synthetic', ref,
                     bad_exact, stamp, issue=27, task='soft_sensor')[0],
            'failed',
        )
        bad_num = deepcopy(ref['outputs'])
        bad_num['output_orig'][0][0][0] += 1e-2
        self.assertEqual(
            evaluate(book, name, 'contract', 'synthetic', ref,
                     bad_num, stamp, issue=27, task='soft_sensor')[0],
            'failed',
        )
        self.assertEqual(
            evaluate(book, name, 'contract', 'synthetic', ref,
                     deepcopy(ref['outputs']), book['approval']['date'], issue=27, task='soft_sensor')[0],
            'difference_only',
        )

    @unittest.skipUnless(HAS_TORCH, 'requires torch in fixed reference env')
    def test_generated_pack_contracts_and_causality(self):
        items = fusion.generate(synthetic())
        self.assertEqual(set(items), set(casebook_cpu5.IDS[27]))
        self.assertEqual(sum(len(v) for v in items.values()), 21)

        oa = items['time_series:fusion:OAMNet']
        self.assertEqual(oa['contract']['outputs']['delta_z_zero_mask_max_abs'], 0.0)
        self.assertEqual(oa['contract']['outputs']['delta_z_stale_max_abs'], 0.0)
        self.assertTrue(oa['contract']['outputs']['backward_reachable'])
        self.assertEqual(oa['variants']['outputs']['control_only_q_perturb_max_diff'], 0.0)
        self.assertEqual(oa['variants']['outputs']['hybrid_missing_history_gate_max_abs'], 0.0)
        self.assertTrue(oa['variants']['outputs']['mixer_tcn_grad_reachable'])
        self.assertTrue(oa['variants']['outputs']['mixer_delta_grad_reachable'])
        self.assertEqual(oa['minute_trace']['outputs']['future_rewrite_max_diff'], 0.0)
        self.assertGreater(oa['minute_trace']['outputs']['delayed_assay_effect'], 1e-6)
        import math
        fused_row = oa['contract']['outputs']['fused_representation'][0]
        fn = math.sqrt(sum(v * v for v in fused_row))
        ov_row = oa['contract']['outputs']['state_overlap_embedding'][0]
        self.assertGreater(max(abs(a - b / fn) for a, b in zip(ov_row, fused_row)), 1e-4)
        self.assertEqual(oa['train_401']['inputs']['adam_eps'], 1e-8)

        wf = items['time_series:fusion:WaFiNet']
        self.assertEqual(wf['train_401']['inputs']['adam_eps'], 1e-5)
        self.assertTrue(wf['contract']['outputs']['backward_reachable'])
        self.assertEqual(wf['minute_trace']['outputs']['future_rewrite_max_diff'], 0.0)
        self.assertGreater(wf['minute_trace']['outputs']['delayed_assay_effect'], 1e-6)

        wc = items['time_series:fusion:WaFiNetControlOnly']
        self.assertEqual(wc['train_401']['inputs']['adam_eps'], 1e-5)
        self.assertEqual(wc['contract']['outputs']['omitted_vs_orig_max_diff'], 0.0)
        self.assertEqual(wc['contract']['outputs']['perturbed_vs_orig_max_diff'], 0.0)
        self.assertGreater(wc['contract']['outputs']['control_sensitivity'], 1e-6)
        self.assertEqual(wc['minute_trace']['outputs']['source'], 'control_only')
        self.assertEqual(wc['minute_trace']['outputs']['future_rewrite_max_diff'], 0.0)
        self.assertEqual(wc['minute_trace']['outputs']['delayed_assay_max_diff'], 0.0)

        w2 = items['time_series:fusion:WaFiNetV2']
        self.assertEqual(w2['train_401']['inputs']['adam_eps'], 1e-8)
        self.assertEqual(w2['contract']['outputs']['equiv_wafinet_max_diff'], 0.0)
        self.assertTrue(w2['contract']['outputs']['const_channel_all_finite'])
        self.assertEqual(w2['contract']['outputs']['invalid_norm_type_error'], 'ValueError')
        self.assertEqual(w2['minute_trace']['outputs']['future_rewrite_max_diff'], 0.0)
        self.assertGreater(w2['minute_trace']['outputs']['delayed_assay_effect'], 1e-6)

        for name in casebook_cpu5.IDS[27]:
            blob = fusion.legacy_checkpoint(name, items[name]['train_401']['inputs'])
            self.assertGreater(len(blob), 100)


if __name__ == '__main__':
    unittest.main()
