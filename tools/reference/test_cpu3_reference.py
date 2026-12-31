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
    def test_version_and_candidate_manifest(self):
        from evidence import ROOT, _approved_at, load

        self.assertEqual(casebook_cpu3.VERSION, '4.0.1-cpu-3')
        self.assertIsNone(casebook_cpu3.APPROVAL)
        self.assertIsNone(_approved_at(load(ROOT / 'evidence/rules/4.0.1-cpu-3.json')))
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

    def test_cpu3_expected_records_and_deterministic_and_stochastic_evaluators(self):
        from evidence import ROOT, load
        from native import CPU3_TICKETS, evaluate, expected_records

        root = ROOT / 'evidence'
        raw_book = load(root / 'rules/4.0.1-cpu-3.json')
        self.assertEqual(set(CPU3_TICKETS), {17, 20, 30})
        self.assertEqual(len(expected_records(root, 17)), 52)
        self.assertEqual(len(expected_records(root, 20)), 42)
        self.assertEqual(len(expected_records(root, 30)), 10)
        stamp = '2026-12-31T14:20:00Z'

        # 未预批规则表只报 difference_only。
        ref17 = load(root / 'references/17.json')['items']['time_series:classification:CNN1D']['contract']
        self.assertEqual(
            evaluate(raw_book, 'time_series:classification:CNN1D', 'contract', 'synthetic', ref17,
                     deepcopy(ref17['outputs']), stamp, issue=17, task='classification')[0],
            'difference_only',
        )

        # 用临时模拟预批（严格在 finally 还原）以检验确定性与随机判定逻辑。
        from datetime import datetime, UTC
        book = deepcopy(raw_book)
        fake_approval = {
            'reviewer': 'test',
            'date': raw_book['frozen_at'],
            'sha256': digest({k: v for k, v in raw_book.items() if k != 'approval'}),
        }
        book['approval'] = fake_approval
        stamp = datetime.now(UTC).isoformat()
        old_approval = casebook_cpu3.APPROVAL
        casebook_cpu3.APPROVAL = fake_approval
        try:
            # 确定性分支：精确一致通过、离散篡改失败、浮点超差失败、预批时刻等于/早于审批只报 difference_only。
            ok_st, ok_err = evaluate(
                book, 'time_series:classification:CNN1D', 'contract', 'synthetic', ref17,
                deepcopy(ref17['outputs']), stamp, issue=17, task='classification',
            )
            self.assertEqual((ok_st, ok_err['first_difference']), ('passed', None))
            bad_exact = deepcopy(ref17['outputs'])
            bad_exact['unknown_label_rejected'] = False
            self.assertEqual(
                evaluate(book, 'time_series:classification:CNN1D', 'contract', 'synthetic', ref17,
                         bad_exact, stamp, issue=17, task='classification')[0],
                'failed',
            )
            bad_num = deepcopy(ref17['outputs'])
            bad_num['logits'][0][0] += 1e-2
            self.assertEqual(
                evaluate(book, 'time_series:classification:CNN1D', 'contract', 'synthetic', ref17,
                         bad_num, stamp, issue=17, task='classification')[0],
                'failed',
            )
            self.assertEqual(
                evaluate(book, 'time_series:classification:CNN1D', 'contract', 'synthetic', ref17,
                         deepcopy(ref17['outputs']), book['approval']['date'], issue=17, task='classification')[0],
                'difference_only',
            )

            # 随机协议分支：通过、缺种子、预算错、NaN、HV 退化 > 0.01、可行率退化 > 0.05。
            name30 = 'direct:search:pg_moead_iepsilon'
            ref30 = load(root / 'references/30.json')['items'][name30]['free_search_multiseed']
            ok_st, ok_err = evaluate(
                book, name30, 'free_search_multiseed', 'synthetic', ref30,
                deepcopy(ref30['outputs']), stamp, issue=30, task='search',
            )
            self.assertEqual((ok_st, ok_err['median_hv_delta'], ok_err['median_feasible_rate_delta']), ('passed', 0.0, 0.0))

            miss = deepcopy(ref30['outputs'])
            miss['free_runs'].pop()
            self.assertEqual(
                evaluate(book, name30, 'free_search_multiseed', 'synthetic', ref30, miss, stamp, issue=30, task='search')[0],
                'failed',
            )
            bad_budget = deepcopy(ref30['outputs'])
            bad_budget['free_runs'][0]['evaluations'] = 16
            self.assertEqual(
                evaluate(book, name30, 'free_search_multiseed', 'synthetic', ref30,
                         bad_budget, stamp, issue=30, task='search')[0],
                'failed',
            )
            bad_nan = deepcopy(ref30['outputs'])
            bad_nan['free_runs'][0]['hv'] = float('nan')
            self.assertEqual(
                evaluate(book, name30, 'free_search_multiseed', 'synthetic', ref30,
                         bad_nan, stamp, issue=30, task='search')[0],
                'failed',
            )
            hv_drop = deepcopy(ref30['outputs'])
            for r in hv_drop['free_runs']:
                r['hv'] -= 0.02
            hv_drop['free_median_hv'] -= 0.02
            self.assertEqual(
                evaluate(book, name30, 'free_search_multiseed', 'synthetic', ref30,
                         hv_drop, stamp, issue=30, task='search')[0],
                'failed',
            )
            feas_drop = deepcopy(ref30['outputs'])
            for r in feas_drop['free_runs']:
                r['feasible_rate'] = max(0.0, r['feasible_rate'] - 0.08)
            feas_drop['free_median_feasible_rate'] = sorted(r['feasible_rate'] for r in feas_drop['free_runs'])[2]
            self.assertEqual(
                evaluate(book, name30, 'free_search_multiseed', 'synthetic', ref30,
                         feas_drop, stamp, issue=30, task='search')[0],
                'failed',
            )
        finally:
            casebook_cpu3.APPROVAL = old_approval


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
        self.assertIn('train_dropout_masks', self.conv['time_series:classification:CNN1D']['axis']['inputs'])
        self.assertIn('alt_initial_state', self.conv['time_series:soft_sensor:CNN']['random_state']['inputs'])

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
        res_case = self.future['direct:training:dual_input']['stage_freeze_resume_401']
        self.assertIn('stage2_quality_head_initial_weights', res_case['inputs'])
        res_out = res_case['outputs']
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
        pg_cases = self.pg['direct:search:pg_moead_iepsilon']
        bm_in = pg_cases['bootstrap_and_memory']['inputs']
        for key in ('single_seed_noise', 'cycle_seeds_noise', 'theta_box_draws', 'memory_noise', 'shared_init_input'):
            self.assertIn(key, bm_in)
        rep_case = pg_cases['replay_strict_dynamic']
        for key in ('reference_directions', 'bootstrap_thetas', 'bootstrap_template_types',
                    'evolution_events', 'children_thetas'):
            self.assertIn(key, rep_case['inputs'])
        rep = rep_case['outputs']
        self.assertEqual(rep['budget_accounting']['total_events'], 24)
        self.assertEqual(rep['epsilon_trace'][-1], 0.0)
        self.assertEqual(len(rep_case['inputs']['evolution_events']), 18)
        sch_case = pg_cases['replay_schedules_tiebreak_rescue']
        for sub in ('fixed_zero', 'tiebreak', 'rescue'):
            self.assertIn('reference_directions', sch_case['inputs'][sub])
            self.assertIn('bootstrap_thetas', sch_case['inputs'][sub])
            self.assertIn('evolution_events', sch_case['inputs'][sub])
            self.assertIn('children_thetas', sch_case['inputs'][sub])
        self.assertEqual(len(sch_case['inputs']['rescue']['rescue_trial_thetas']), 3)
        sch = sch_case['outputs']
        self.assertEqual(sch['fixed_epsilon_trace'][0], sch['fixed_epsilon_trace'][-1])
        self.assertEqual(sch['zero_epsilon_trace'], [0.0, 0.0, 0.0])
        self.assertGreater(sch['tiebreak_count'], 0)
        self.assertEqual(sch['rescue_triggered_count'], 3)
        free = pg_cases['free_search_multiseed']['outputs']
        self.assertEqual(len(free['free_runs']), 5)
        self.assertGreater(digest(free), '')
        # 校验 casebook_cpu3 将 free_search_multiseed 标为 stochastic 且不生成确定性规则。
        rules = {}
        packs = {
            'synthetic': {'items': self.pg},
            'yangquan': {'items': deepcopy(self.pg)},
        }
        packs['yangquan']['items']['direct:search:pg_moead_iepsilon']['directions_and_neighbors']['inputs']['sample_anchor'] += 1.0
        for b, case in packs['yangquan']['items']['direct:search:pg_moead_iepsilon'].items():
            if b != 'directions_and_neighbors':
                case['inputs']['current_point'][0] += 0.01
        ticket = casebook_cpu3.describe(30, packs, pg_moead, rules)
        self.assertEqual(
            ticket['references']['synthetic']['cases']['direct:search:pg_moead_iepsilon']['free_search_multiseed']['protocol'],
            'stochastic',
        )
        self.assertFalse(any(r['output'] == 'free_median_hv' for r in rules.values()))


if __name__ == '__main__':
    unittest.main()
