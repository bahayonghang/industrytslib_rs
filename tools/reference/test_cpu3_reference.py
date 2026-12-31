"""核对 4.0.1-cpu-3（#17 #20 #30）参考契约、绑定完整性与关键不变量。"""

import importlib.util
import unittest
from copy import deepcopy

import casebook_cpu3
import conv
import future_cv
import pg_moead
from evidence import digest
from samples import synthetic


HAS_TORCH = importlib.util.find_spec('torch') is not None


class Cpu3CasebookTest(unittest.TestCase):
    def test_version_and_approval_must_start_unapproved(self):
        self.assertEqual(casebook_cpu3.VERSION, '4.0.1-cpu-3')
        self.assertIsNone(casebook_cpu3.APPROVAL)
        self.assertEqual(set(casebook_cpu3.GENERATORS), {17, 20, 30})
        self.assertEqual(sum(len(v) for v in casebook_cpu3.IDS.values()), 10)

    def test_rejects_unregistered_output_and_reused_yangquan_input(self):
        sample = {'m': {'b': {'inputs': {'x': [1.0]}, 'outputs': {'y': [2.0]}}}}
        mod = type('M', (), {'OUTPUTS': {'m': {'y': 'tensor'}}, 'TASKS': {'m': {'b': 't'}}})
        old_ids = dict(casebook_cpu3.IDS)
        casebook_cpu3.IDS = {**old_ids, 99: ('m',)}
        try:
            packs = {'synthetic': {'items': sample}, 'yangquan': {'items': deepcopy(sample)}}
            with self.assertRaisesRegex(ValueError, '重复使用合成输入'):
                casebook_cpu3.describe(99, packs, mod, {})
            packs['yangquan']['items']['m']['b']['inputs']['x'] = [3.0]
            packs['synthetic']['items']['m']['b']['outputs']['extra'] = [1.0]
            with self.assertRaisesRegex(ValueError, '输出未绑定'):
                casebook_cpu3.describe(99, packs, mod, {})
        finally:
            casebook_cpu3.IDS = old_ids


@unittest.skipUnless(HAS_TORCH, '需要固定 Python 参考环境中的 PyTorch')
class Cpu3GeneratorsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        series = synthetic()
        cls.conv = conv.generate(series)
        cls.future = future_cv.generate(series)
        cls.pg = pg_moead.generate(series)

    def test_conv_fixed_initial_state_reproducible_and_label_contract(self):
        rs = self.conv['time_series:soft_sensor:CNN']['random_state']['outputs']
        self.assertEqual(rs['repeat_fixed_diff'], 0.0)
        self.assertTrue(rs['resampled_diff_nonzero'])
        ct = self.conv['time_series:classification:CNN1D']['contract']['outputs']
        self.assertEqual(ct['label_table'], ['low', 'mid', 'high'])
        self.assertTrue(ct['unknown_label_rejected'])
        self.assertEqual(ct['bad_label_shape_rejected'], 'shape_mismatch')
        self.assertEqual(
            self.conv['time_series:forecasting:Forecasting_TCN']['axis']['outputs']['first_conv_in_channels'], 5)

    def test_future_cv_negative_and_positive_controls_and_masked_pooling(self):
        enc_dec = self.future['time_series:forecasting:FutureCVGRUEncDec']['contract']['outputs']
        self.assertFalse(enc_dec['future_cv_sensitive'])
        self.assertEqual(enc_dec['future_max_abs_diff'], 0.0)
        self.assertEqual(enc_dec['quality_loss_process_grad_max_abs'], 0.0)
        concat = self.future['time_series:forecasting:FutureCVGRUFutureCVConcat']['contract']['outputs']
        self.assertTrue(concat['future_cv_sensitive'])
        self.assertTrue(concat['can_respond'])
        self.assertEqual(concat['input_backward_status'], 'ok')
        self.assertGreater(concat['future_cv_grad_max_abs'], 1e-6)
        adapt_it = self.future['time_series:forecasting:FutureCVAdapterIRTransformer']['contract']['outputs']
        self.assertEqual(adapt_it['input_backward_status'], 'ok')
        self.assertTrue(adapt_it['future_cv_sensitive'])
        adapt_pt = self.future['time_series:forecasting:FutureCVAdapterPatchTST']['contract']['outputs']
        self.assertEqual(adapt_pt['inner_patch_len'], 16)
        self.assertEqual(adapt_pt['inner_stride'], 8)
        self.assertEqual(adapt_pt['input_backward_status'], 'inplace_version')
        self.assertTrue(adapt_pt['future_cv_sensitive'])
        loss_out = self.future['direct:training:dual_input']['loss_and_mask']['outputs']
        self.assertNotAlmostEqual(loss_out['pooled_element_mean_loss'], loss_out['mean_of_batch_means_loss'])
        self.assertTrue(loss_out['zero_valid_batch_skipped'])
        self.assertTrue(loss_out['zero_valid_lr_unchanged'])
        res_out = self.future['direct:training:dual_input']['stage_freeze_resume_401']['outputs']
        self.assertEqual(res_out['frozen_grad_max_abs'], 0.0)
        self.assertEqual(res_out['frozen_weight_diff'], 0.0)
        self.assertEqual(res_out['uninterrupted_loss'], res_out['resumed_loss'])

    def test_legacy_checkpoints_roundtrip_all_eight_models(self):
        import io
        import torch
        for key in casebook_cpu3.IDS[17]:
            blob = conv.legacy_checkpoint(self.conv[key]['train_401']['inputs'])
            self.assertGreater(len(blob), 0)
            state = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True)
            self.assertTrue(state)
        for key in casebook_cpu3.IDS[20]:
            if key == 'direct:training:dual_input':
                continue
            blob = future_cv.legacy_checkpoint(self.future[key]['train_401']['inputs'])
            self.assertGreater(len(blob), 0)
            state = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True)
            self.assertTrue(state)

    def test_pg_moead_replay_schedules_tiebreak_and_rescue(self):
        rep = self.pg['direct:search:pg_moead_iepsilon']['replay_strict_dynamic']['outputs']
        self.assertEqual(rep['budget_accounting']['total_events'], 24)
        self.assertEqual(rep['epsilon_trace'][-1], 0.0)
        self.assertEqual(len(rep['evolution_events']), 18)
        sch = self.pg['direct:search:pg_moead_iepsilon']['replay_schedules_tiebreak_rescue']['outputs']
        self.assertEqual(sch['fixed_epsilon_trace'][0], sch['fixed_epsilon_trace'][-1])
        self.assertEqual(sch['zero_epsilon_trace'], [0.0, 0.0, 0.0])
        self.assertGreater(sch['tiebreak_count'], 0)
        self.assertEqual(sch['rescue_triggered_count'], 3)
        free = self.pg['direct:search:pg_moead_iepsilon']['free_search_multiseed']['outputs']
        self.assertEqual(len(free['free_runs']), 5)
        self.assertGreater(digest(free), '')


if __name__ == '__main__':
    unittest.main()
