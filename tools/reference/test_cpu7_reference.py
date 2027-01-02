"""核对 4.0.1-cpu-7（#24，方案 A）待批参考契约、绑定完整性与多尺度消融不变量。"""

import importlib.util
import unittest
from copy import deepcopy

import casebook_cpu7
import multiscale_mamba

HAS_TORCH = importlib.util.find_spec('torch') is not None


class Cpu7CasebookTest(unittest.TestCase):
    def test_version_and_approved_manifest(self):
        from evidence import ROOT, _approved_at, load

        self.assertEqual(casebook_cpu7.VERSION, '4.0.1-cpu-7')
        self.assertIsNotNone(casebook_cpu7.APPROVAL)
        self.assertEqual(set(casebook_cpu7.GENERATORS), {24})
        self.assertEqual(len(casebook_cpu7.IDS[24]), 8)
        book = load(ROOT / 'evidence/rules/4.0.1-cpu-7.json')
        self.assertEqual(book['version'], '4.0.1-cpu-7')
        self.assertEqual(set(book['tickets']), {'24'})
        self.assertEqual(book['approval'], casebook_cpu7.APPROVAL)
        self.assertIsNotNone(_approved_at(book))
        synth_cases = book['tickets']['24']['references']['synthetic']['cases']
        self.assertEqual(set(synth_cases), set(casebook_cpu7.IDS[24]))
        for name in casebook_cpu7.IDS[24]:
            obj = synth_cases[name]['train_401']['object']
            self.assertEqual(len(obj['sha256']), 64)
            self.assertTrue(obj['reference'].startswith('controlled:4.0.1-cpu-7-24-'))

    def test_rejects_unregistered_output_and_reused_yangquan_input(self):
        sample = {'m': {'b': {'inputs': {'x': [1.0]}, 'outputs': {'y': [2.0]}}}}
        mod = type('M', (), {'OUTPUTS': {'m': {'y': 'tensor'}}, 'TASKS': {'m': {'b': 't'}}})
        old_ids = dict(casebook_cpu7.IDS)
        casebook_cpu7.IDS = {**old_ids, 99: ('m',)}
        try:
            packs = {'synthetic': {'items': sample}, 'yangquan': {'items': deepcopy(sample)}}
            with self.assertRaisesRegex(ValueError, '重复使用合成输入'):
                casebook_cpu7.describe(99, packs, mod, {})
            packs['yangquan']['items']['m']['b']['inputs']['x'] = [3.0]
            packs['synthetic']['items']['m']['b']['outputs']['extra'] = [1.0]
            with self.assertRaisesRegex(ValueError, '输出未绑定'):
                casebook_cpu7.describe(99, packs, mod, {})
        finally:
            casebook_cpu7.IDS = old_ids

    @unittest.skipUnless(HAS_TORCH, 'requires torch in fixed reference env')
    def test_generated_pack_contracts_and_checkpoints(self):
        from samples import synthetic

        items = multiscale_mamba.generate(synthetic())
        self.assertEqual(set(items), set(casebook_cpu7.IDS[24]))
        self.assertEqual(sum(len(v) for v in items.values()), 40)
        for name in casebook_cpu7.IDS[24]:
            contract = items[name]['contract']['outputs']
            self.assertTrue(contract['backward_reachable'])
            self.assertTrue(contract['const_all_finite'])
            self.assertFalse(contract['cuda_fast_path_used'])
            blob = multiscale_mamba.legacy_checkpoint(name, items[name]['train_401']['inputs'])
            self.assertGreater(len(blob), 100)

        wm = items['time_series:forecasting:WaveMamba']['contract']['outputs']
        self.assertTrue(wm['unused_projection_grad_zero'])
        self.assertTrue(wm['d_model_ignored_width_equals_points'])

        moe_ab = items['time_series:forecasting:MTMambaMoE']['contract']['outputs']
        self.assertTrue(moe_ab['main_exact_equal_to_base'])

        mt_moe = items['time_series:forecasting:MTWaveMambaMOE']['contract']['outputs']
        self.assertGreater(mt_moe['main_diff_vs_mtwavemamba'], 1e-4)

        qc_c = items['time_series:forecasting:QCMTWaveSME']['contract']['outputs']
        self.assertTrue(qc_c['static_identity_lf_invariant'])
        self.assertFalse(qc_c['static_identity_has_modulator'])
        self.assertFalse(qc_c['no_dwt_legacy_has_graph'])
        self.assertTrue(qc_c['no_srsme_aux_empty'])
        self.assertTrue(qc_c['residual_zero_equals_baseline'])

        qc_r = items['time_series:forecasting:QCMTWaveSME']['routing_and_gating']['outputs']
        self.assertEqual(qc_r['unrouted_expert_calls'], [1, 0, 0])
        self.assertTrue(qc_r['disabled_quality_is_none'])
        self.assertFalse(qc_r['disabled_has_quality_modules'])
        self.assertTrue(qc_r['disabled_aux_empty'])
        self.assertTrue(qc_r['masked_out_target_invariant'])
        self.assertTrue(qc_r['zero_mask_quality_loss_zero'])
        self.assertTrue(qc_r['zero_mask_srsme_unchanged'])
        self.assertTrue(qc_r['pretrain_quality_detached'])
        self.assertTrue(qc_r['pretrain_aux_empty'])
        self.assertTrue(qc_r['pretrain_srsme_unchanged'])

    def test_cpu7_expected_records_and_evaluator(self):
        from datetime import UTC, datetime

        from evidence import ROOT, load
        from native import CPU7_TICKETS, evaluate, expected_records

        self.assertIn(24, CPU7_TICKETS)
        rows = expected_records(ROOT / 'evidence', 24)
        self.assertEqual(len(rows), 80)
        book = load(ROOT / 'evidence/rules/4.0.1-cpu-7.json')
        ref = load(ROOT / 'evidence/references/24.json')
        sample_case = ref['items']['time_series:forecasting:MTMambaBase']['contract']
        status, err = evaluate(
            book,
            'time_series:forecasting:MTMambaBase',
            'contract',
            'synthetic',
            sample_case,
            sample_case['outputs'],
            datetime.now(UTC).isoformat(),
            issue=24,
            task='long_term_forecast',
        )
        self.assertEqual(status, 'passed', err)


if __name__ == '__main__':
    unittest.main()
