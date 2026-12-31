"""核对 4.0.1-cpu-4（#23）参考契约、绑定完整性与关键不变量。"""

import importlib.util
import unittest
from copy import deepcopy

import casebook_cpu4
import frequency
from samples import synthetic


HAS_TORCH = importlib.util.find_spec('torch') is not None


class Cpu4CasebookTest(unittest.TestCase):
    def test_version_and_approval_manifest(self):
        from evidence import ROOT, _approved_at, load

        self.assertEqual(casebook_cpu4.VERSION, '4.0.1-cpu-4')
        self.assertEqual(set(casebook_cpu4.GENERATORS), {23})
        self.assertEqual(len(casebook_cpu4.IDS[23]), 6)
        book_path = ROOT / 'evidence/rules/4.0.1-cpu-4.json'
        book = load(book_path)
        self.assertEqual(book['version'], '4.0.1-cpu-4')
        self.assertEqual(set(book['tickets']), {'23'})
        if casebook_cpu4.APPROVAL is None:
            self.assertIsNone(book['approval'])
            self.assertIsNone(_approved_at(book))
        else:
            self.assertEqual(book['approval'], casebook_cpu4.APPROVAL)
            self.assertIsNotNone(_approved_at(book))

    def test_rejects_unregistered_output_and_reused_yangquan_input(self):
        sample = {'m': {'b': {'inputs': {'x': [1.0]}, 'outputs': {'y': [2.0]}}}}
        mod = type('M', (), {'OUTPUTS': {'m': {'y': 'tensor'}}, 'TASKS': {'m': {'b': 't'}}})
        old_ids = dict(casebook_cpu4.IDS)
        casebook_cpu4.IDS = {**old_ids, 99: ('m',)}
        try:
            packs = {'synthetic': {'items': sample}, 'yangquan': {'items': deepcopy(sample)}}
            with self.assertRaisesRegex(ValueError, '重复使用合成输入'):
                casebook_cpu4.describe(99, packs, mod, {})
            packs['yangquan']['items']['m']['b']['inputs']['x'] = [3.0]
            packs['synthetic']['items']['m']['b']['outputs']['extra'] = [1.0]
            with self.assertRaisesRegex(ValueError, '输出未绑定'):
                casebook_cpu4.describe(99, packs, mod, {})
        finally:
            casebook_cpu4.IDS = old_ids

    def test_cpu4_expected_records_and_evaluator(self):
        from datetime import UTC, datetime

        from evidence import ROOT, load
        from native import CPU4_TICKETS, evaluate, expected_records

        root = ROOT / 'evidence'
        book = load(root / 'rules/4.0.1-cpu-4.json')
        self.assertEqual(set(CPU4_TICKETS), {23})
        self.assertEqual(len(expected_records(root, 23)), 60)
        stamp = datetime.now(UTC).isoformat()

        name = 'time_series:forecasting:WaveForMSharedAdjacency'
        ref = load(root / 'references/23.json')['items'][name]['contract']
        if casebook_cpu4.APPROVAL is None:
            self.assertEqual(
                evaluate(book, name, 'contract', 'synthetic', ref,
                         deepcopy(ref['outputs']), stamp, issue=23, task='long_term_forecast')[0],
                'difference_only',
            )
            return
        ok_st, ok_err = evaluate(
            book, name, 'contract', 'synthetic', ref,
            deepcopy(ref['outputs']), stamp, issue=23, task='long_term_forecast',
        )
        self.assertEqual((ok_st, ok_err['first_difference']), ('passed', None))
        bad_exact = deepcopy(ref['outputs'])
        bad_exact['adj_build_calls'] = 3
        self.assertEqual(
            evaluate(book, name, 'contract', 'synthetic', ref,
                     bad_exact, stamp, issue=23, task='long_term_forecast')[0],
            'failed',
        )
        bad_num = deepcopy(ref['outputs'])
        bad_num['output'][0][0][0] += 1e-2
        self.assertEqual(
            evaluate(book, name, 'contract', 'synthetic', ref,
                     bad_num, stamp, issue=23, task='long_term_forecast')[0],
            'failed',
        )
        self.assertEqual(
            evaluate(book, name, 'contract', 'synthetic', ref,
                     deepcopy(ref['outputs']), book['approval']['date'], issue=23, task='long_term_forecast')[0],
            'difference_only',
        )

    @unittest.skipUnless(HAS_TORCH, 'requires torch in fixed reference env')
    def test_generated_pack_contracts_and_waveform_equivalence(self):
        items = frequency.generate(synthetic())
        self.assertEqual(set(items), set(casebook_cpu4.IDS[23]))
        total_branches = sum(len(v) for v in items.values())
        self.assertEqual(total_branches, 30)
        wf_c = items['time_series:forecasting:WaveForM']['contract']['outputs']
        wfs_c = items['time_series:forecasting:WaveForMSharedAdjacency']['contract']['outputs']
        self.assertEqual(wf_c['adj_build_calls'], 3)
        self.assertEqual(wfs_c['adj_build_calls'], 1)
        self.assertEqual(wfs_c['alias_resolved'], 'time_series:forecasting:WaveForMSharedAdjacency')
        self.assertLessEqual(wfs_c['max_diff_vs_waveform'], 1e-6)
        wf_z = items['time_series:forecasting:WaveForM']['zero_growth']['outputs']
        self.assertEqual(wf_z['out_dims'], [0, 1, 0, 0])
        self.assertEqual(items['time_series:forecasting:FreqMoE']['contract']['outputs']['odd_sum_error'], 'RuntimeError')
        self.assertEqual(items['time_series:forecasting:MTWaveMOE']['contract']['outputs']['wavemoe_extra_col_error'], 'RuntimeError')
        wp_c = items['time_series:forecasting:WPMixer']['contract']['outputs']
        self.assertEqual(wp_c['imputation_error'], 'NotImplementedError')
        self.assertEqual(wp_c['anomaly_error'], 'NotImplementedError')
        self.assertEqual(wp_c['classification_error'], 'NotImplementedError')
        self.assertEqual(wp_c['unknown_task_error'], 'ValueError')
        wm_m = items['time_series:forecasting:WaveMOE']['moe_primitive']['outputs']
        self.assertGreater(wm_m['balance_loss'], 0.0)
        self.assertGreater(wm_m['router_z_loss'], 0.0)
        self.assertEqual(wm_m['eval_balance_loss'], 0.0)
        self.assertEqual(wm_m['eval_router_z_loss'], 0.0)
        self.assertGreater(wm_m['overflow_dropped'], 0)
        for name in casebook_cpu4.IDS[23]:
            blob = frequency.legacy_checkpoint(name, items[name]['train_401']['inputs'])
            self.assertGreater(len(blob), 100)


if __name__ == '__main__':
    unittest.main()
