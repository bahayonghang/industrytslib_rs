"""核对 4.0.1-cpu-9（#26）已预批参考契约、顶层零三方依赖与 7 个 FutureCV 世界模型边界不变量。"""

import ast
from contextlib import chdir
import importlib.util
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import casebook_cpu9
import future_cv_world

HAS_TORCH = importlib.util.find_spec('torch') is not None
STDLIB = set(__import__('sys').stdlib_module_names)


class Cpu9CasebookTest(unittest.TestCase):
    def test_generator_has_only_stdlib_top_level_imports(self):
        src = Path(__file__).with_name('future_cv_world.py').read_text(encoding='utf-8')
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split('.')[0], STDLIB)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                self.assertIn(node.module.split('.')[0], STDLIB)

    def test_version_and_approved_manifest(self):
        from evidence import ROOT, _approved_at, difference, load, numerical_rule

        self.assertEqual(casebook_cpu9.VERSION, '4.0.1-cpu-9')
        self.assertIsInstance(casebook_cpu9.APPROVAL, dict)
        self.assertEqual(casebook_cpu9.APPROVAL['reviewer'], 'bahayonghang')
        self.assertEqual(
            casebook_cpu9.APPROVAL['sha256'],
            '01649179857f192cb1e1989d2518214759bc583ad8c5e8db591b61ae1d0f4a7f',
        )
        self.assertEqual(set(casebook_cpu9.GENERATORS), {26})
        self.assertEqual(len(casebook_cpu9.IDS[26]), 7)

        book = load(ROOT / 'evidence/rules/4.0.1-cpu-9.json')
        ref = load(ROOT / 'evidence/references/26.json')
        self.assertEqual(book['version'], '4.0.1-cpu-9')
        self.assertEqual(set(book['tickets']), {'26'})
        self.assertEqual(book['approval'], casebook_cpu9.APPROVAL)
        self.assertIsNotNone(_approved_at(book))

        exact_set = set(book['exact'])
        for name, bindings in future_cv_world.OUTPUTS.items():
            for field, unit in bindings.items():
                if unit == 'exact':
                    self.assertIn(field, exact_set, f'缺少 exact 登记：{name}/{field}')

        synth_cases = book['tickets']['26']['references']['synthetic']['cases']
        yq_cases = book['tickets']['26']['references']['yangquan']['cases']
        self.assertEqual(set(synth_cases), set(casebook_cpu9.IDS[26]))
        self.assertEqual(set(yq_cases), set(casebook_cpu9.IDS[26]))
        self.assertEqual(sum(len(v) for v in synth_cases.values()), 31)
        self.assertEqual(sum(len(v) for v in yq_cases.values()), 31)

        for name in casebook_cpu9.IDS[26]:
            obj = synth_cases[name]['train_401']['object']
            self.assertEqual(len(obj['sha256']), 64)
            self.assertTrue(obj['reference'].startswith('controlled:4.0.1-cpu-9-26-'))
            for seed in (401, 402, 403):
                tr_case = ref['items'][name][f'train_{seed}']
                self.assertEqual(tr_case['inputs']['adam_eps'], 1e-5)

        # 验证规则表可直接用于数值与精确自比对，并能检出篡改
        sample_id = 'time_series:forecasting:FutureCVPaperAlignedWorldModel'
        sample_case = ref['items'][sample_id]['contract']
        rule = numerical_rule(
            book,
            casebook_cpu9.scope(sample_id, 'long_term_forecast', 'mamba_y_main', 'tensor', 'synthetic', 'float32'),
        )
        self.assertIsNotNone(rule)
        self.assertIsNone(
            difference(sample_case['outputs']['mamba_y_main'], sample_case['outputs']['mamba_y_main'], 'mamba_y_main', rule, {})
        )
        tampered = deepcopy(sample_case['outputs']['mamba_y_main'])
        tampered[0][0][0] += 1.0
        self.assertIsNotNone(
            difference(sample_case['outputs']['mamba_y_main'], tampered, 'mamba_y_main', rule, {})
        )

    def test_rejects_unregistered_output_and_reused_yangquan_input(self):
        sample = {'m': {'b': {'inputs': {'x': [1.0]}, 'outputs': {'y': [2.0]}}}}
        mod = type('M', (), {'OUTPUTS': {'m': {'y': 'tensor'}}, 'TASKS': {'m': {'b': 't'}}})
        old_ids = dict(casebook_cpu9.IDS)
        casebook_cpu9.IDS = {**old_ids, 99: ('m',)}
        try:
            packs = {'synthetic': {'items': sample}, 'yangquan': {'items': deepcopy(sample)}}
            with self.assertRaisesRegex(ValueError, '重复使用合成输入'):
                casebook_cpu9.describe(99, packs, mod, {})
            packs['yangquan']['items']['m']['b']['inputs']['x'] = [3.0]
            packs['synthetic']['items']['m']['b']['outputs']['extra'] = [1.0]
            with self.assertRaisesRegex(ValueError, '输出未绑定'):
                casebook_cpu9.describe(99, packs, mod, {})
        finally:
            casebook_cpu9.IDS = old_ids

    @unittest.skipUnless(HAS_TORCH, 'requires torch in fixed reference env')
    def test_generated_pack_contracts_and_checkpoints(self):
        from samples import synthetic

        with tempfile.TemporaryDirectory() as scratch, chdir(scratch):
            items = future_cv_world.generate(synthetic())
            blobs = {
                name: future_cv_world.legacy_checkpoint(name, items[name]['train_401']['inputs'])
                for name in casebook_cpu9.IDS[26]
            }
        self.assertEqual(set(items), set(casebook_cpu9.IDS[26]))
        self.assertEqual(sum(len(v) for v in items.values()), 31)

        mamba_ids = {
            'time_series:forecasting:FutureCVCondMambaMoEWorld',
            'time_series:forecasting:FutureCVMambaCrossAttnOnly',
            'time_series:forecasting:FutureCVPaperAlignedWorldModel',
            'time_series:forecasting:FutureCVPaperAlignedWorldModelConcatFusion',
            'time_series:forecasting:FutureCVPaperAlignedWorldModelOracleZeroed',
        }
        for name in casebook_cpu9.IDS[26]:
            contract = items[name]['contract']['outputs']
            self.assertTrue(contract['backward_reachable'])
            self.assertTrue(contract['const_all_finite'])
            self.assertFalse(contract['cuda_fast_path_used'])
            self.assertTrue(contract['hidden_future_invariant'])
            self.assertTrue(contract['non_responsive_rejected'])
            if name in mamba_ids:
                self.assertEqual(contract['compute_layer'], 'mamba_ssm_cpu_ref')
                self.assertTrue(contract['mamba_ssm_used'])
                self.assertEqual(contract['pinned_mamba_ssm_rev'], future_cv_world.PINNED_MAMBA_SSM_REV)
                self.assertEqual(contract['gru_compute_layer'], 'native_pytorch_cpu')
                self.assertFalse(contract['gru_mamba_ssm_used'])
            else:
                self.assertEqual(contract['compute_layer'], 'native_pytorch_cpu')
                self.assertFalse(contract['mamba_ssm_used'])
            for seed in (401, 402, 403):
                self.assertEqual(items[name][f'train_{seed}']['inputs']['adam_eps'], 1e-5)
            self.assertGreater(len(blobs[name]), 100)

        # 1. FutureCVCondMambaMoEWorld
        cm = items['time_series:forecasting:FutureCVCondMambaMoEWorld']['contract']['outputs']
        self.assertEqual(cm['quality_axis'], 'pooled_quality_head')
        self.assertEqual(cm['quality_horizon_steps'], 2)
        self.assertFalse(cm['pretrain_returns_single'])
        self.assertTrue(cm['future_cv_sensitive'])
        self.assertTrue(cm['respond_eligible'])
        self.assertTrue(cm['target_hist_sensitive'])
        self.assertTrue(cm['neutral_init_history_film_identity'])
        self.assertTrue(cm['neutral_init_future_gate_identity'])
        self.assertTrue(cm['neutral_init_matches_baseline_and_zero_quality'])
        self.assertTrue(cm['ood_below_min_zero'])
        self.assertTrue(cm['nll_sigma_clamped'])
        cm_mm = items['time_series:forecasting:FutureCVCondMambaMoEWorld']['mixer_and_moe']['outputs']
        self.assertTrue(cm_mm['reset_vs_cold_exact_zero'])
        self.assertTrue(cm_mm['moe_invoked'])
        self.assertGreater(cm_mm['mamba_vs_gru_diff'], 1e-4)

        # 2. FutureCVDirectFusionWorldModel
        df = items['time_series:forecasting:FutureCVDirectFusionWorldModel']['contract']['outputs']
        self.assertEqual(df['quality_axis'], 'fcao_alias_last_channel')
        self.assertTrue(df['fcao_alias_exact'])
        self.assertTrue(df['future_cv_sensitive'])
        self.assertTrue(df['future_cv_order_sensitive'])
        self.assertTrue(df['cv_skip_zeros_init_exact'])
        self.assertGreater(df['cv_skip_diff'], 1e-4)
        self.assertTrue(df['respond_eligible'])

        # 3. FutureCVInvertedWorldModel
        iv = items['time_series:forecasting:FutureCVInvertedWorldModel']['contract']['outputs']
        self.assertEqual(iv['quality_axis'], 'fcao_alias_last_channel')
        self.assertTrue(iv['fcao_alias_exact'])
        self.assertEqual(iv['output_var_start'], 2)
        self.assertEqual(iv['linear_n_tokens'], 7)
        self.assertEqual(iv['patch_n_tokens'], 9)
        self.assertTrue(iv['residual_film_freeze_grads_disabled'])
        self.assertTrue(iv['future_cv_sensitive'])
        self.assertTrue(iv['cv_channel_perm_sensitive'])
        self.assertTrue(iv['respond_eligible'])

        # 4. FutureCVPaperAlignedWorldModel
        pa = items['time_series:forecasting:FutureCVPaperAlignedWorldModel']['contract']['outputs']
        self.assertEqual(pa['quality_axis'], 'fcao_alias_last_channel')
        self.assertTrue(pa['fcao_alias_exact'])
        self.assertTrue(pa['future_cv_sensitive'])
        self.assertTrue(pa['respond_eligible'])
        self.assertTrue(pa['no_cv_branch_future_invariant'])
        self.assertTrue(pa['no_quality_ctx_invariant'])
        self.assertTrue(pa['target_hist_sensitive'])
        self.assertTrue(pa['zero_head_match_shortcut_equals_baseline'])
        self.assertTrue(pa['zero_head_default_shortcut_differs_baseline'])
        pa_mm = items['time_series:forecasting:FutureCVPaperAlignedWorldModel']['mixer_and_moe']['outputs']
        self.assertTrue(pa_mm['reset_vs_cold_exact_zero'])
        self.assertTrue(pa_mm['moe_invoked'])
        self.assertGreater(pa_mm['mamba_vs_gru_diff'], 1e-4)

        # 5. FutureCVPaperAlignedWorldModelConcatFusion
        cf = items['time_series:forecasting:FutureCVPaperAlignedWorldModelConcatFusion']['contract']['outputs']
        self.assertFalse(cf['has_fusion_attn'])
        self.assertTrue(cf['fusion_attn_removed_from_state_dict'])
        self.assertTrue(cf['has_fusion_concat_proj'])
        self.assertTrue(cf['stepwise_concat_fuse_exact'])
        self.assertTrue(cf['fcao_alias_exact'])
        self.assertTrue(cf['future_cv_sensitive'])
        self.assertTrue(cf['respond_eligible'])

        # 6. FutureCVPaperAlignedWorldModelOracleZeroed（负对照）
        oz = items['time_series:forecasting:FutureCVPaperAlignedWorldModelOracleZeroed']['contract']['outputs']
        self.assertTrue(oz['last_cv_nonzero'])
        self.assertTrue(oz['matches_parent_with_last_cv'])
        self.assertTrue(oz['shortcut_matches_parent_with_last_cv'])
        self.assertTrue(oz['shortcut_differs_from_all_zeros_cv'])
        self.assertGreater(oz['shortcut_vs_all_zeros_diff'], 1e-4)
        self.assertTrue(oz['future_cv_grad_is_none'])
        self.assertEqual(oz['future_cv_pert_max_diff'], 0.0)
        self.assertFalse(oz['future_cv_sensitive'])
        self.assertFalse(oz['respond_eligible'])
        self.assertTrue(oz['non_responsive_rejected'])
        self.assertTrue(oz['fcao_alias_exact'])
        self.assertTrue(
            items['time_series:forecasting:FutureCVPaperAlignedWorldModelOracleZeroed']['train_401']['outputs'][
                'future_cv_grad_is_none'
            ]
        )

        # 7. FutureCVMambaCrossAttnOnly
        mc = items['time_series:forecasting:FutureCVMambaCrossAttnOnly']['contract']['outputs']
        self.assertEqual(mc['quality_axis'], 'independent_absolute_scaled')
        self.assertFalse(mc['inner_enable_moe'])
        self.assertFalse(mc['inner_enable_attn_res'])
        self.assertTrue(mc['inner_enable_mamba_in_blocks'])
        self.assertTrue(mc['pretrain_returns_single'])
        self.assertFalse(mc['pretrain_has_quality_head'])
        self.assertTrue(mc['pretrain_matches_joint_main'])
        self.assertTrue(mc['quality_head_zero_init'])
        self.assertTrue(mc['quality_not_alias_of_main'])
        self.assertTrue(mc['quality_grad_to_main_zero'])
        self.assertTrue(mc['legacy_full_missing_ok'])
        self.assertEqual(mc['legacy_partial_missing_error'], 'partial_legacy_quality_head')
        self.assertTrue(mc['future_cv_sensitive'])
        self.assertTrue(mc['respond_eligible'])
        mc_ma = items['time_series:forecasting:FutureCVMambaCrossAttnOnly']['mixer_and_ablation']['outputs']
        self.assertTrue(mc_ma['reset_vs_cold_exact_zero'])
        self.assertTrue(mc_ma['bypassed_moe_grad_all_none'])
        self.assertTrue(mc_ma['bypassed_attn_res_grad_all_none'])
        self.assertTrue(mc_ma['moe_replacement_grad_nonzero'])
        self.assertTrue(mc_ma['cross_attn_grad_nonzero'])
        self.assertGreater(mc_ma['mamba_vs_gru_diff'], 1e-4)

    def test_cpu9_expected_records_and_evaluator(self):
        from datetime import UTC, datetime

        from evidence import ROOT, load
        from native import CPU9_TICKETS, TICKETS, evaluate, expected_records, workload

        self.assertIn(26, CPU9_TICKETS)
        self.assertIn(26, TICKETS)
        ticket = CPU9_TICKETS[26]
        self.assertEqual(len(ticket.ids), 7)
        self.assertEqual(ticket.ids, casebook_cpu9.IDS[26])
        self.assertEqual(ticket.package, 'its-train')
        self.assertEqual(ticket.example, 'future_cv_world_reference')
        self.assertEqual(ticket.capability, 'train_predict')
        self.assertEqual(
            ticket.features,
            ('attention', 'future-cv', 'future-cv-world', 'graph-lf-world', 'mamba', 'multiscale-mamba'),
        )

        rows = expected_records(ROOT / 'evidence', 26)
        self.assertEqual(len(rows), 62)
        self.assertTrue(all(row['rule_version'] == '4.0.1-cpu-9' for row in rows.values()))

        book = load(ROOT / 'evidence/rules/4.0.1-cpu-9.json')
        ref = load(ROOT / 'evidence/references/26.json')
        now = datetime.now(UTC).isoformat()

        checked = 0
        for name, branches in ref['items'].items():
            for branch, case in branches.items():
                count, unit = workload(branch, case['inputs'], issue=26)
                self.assertGreater(count, 0)
                self.assertEqual(unit, 'rows' if branch.startswith('train_') else 'windows')
                status, err = evaluate(
                    book,
                    name,
                    branch,
                    'synthetic',
                    case,
                    case['outputs'],
                    now,
                    issue=26,
                )
                self.assertEqual(status, 'passed', (name, branch, err))
                checked += 1
        self.assertEqual(checked, 31)

        sample_id = 'time_series:forecasting:FutureCVPaperAlignedWorldModel'
        sample_case = ref['items'][sample_id]['contract']

        # 精确项篡改
        tampered_exact = deepcopy(sample_case['outputs'])
        tampered_exact['backward_reachable'] = False
        bad_status, bad_err = evaluate(
            book, sample_id, 'contract', 'synthetic', sample_case, tampered_exact, now, issue=26
        )
        self.assertEqual(bad_status, 'failed')
        self.assertEqual(bad_err['first_difference'], 'backward_reachable')

        # 数值项篡改
        tampered_num = deepcopy(sample_case['outputs'])
        tampered_num['mamba_y_main'][0][0][0] += 1.0
        bad_status, bad_err = evaluate(
            book, sample_id, 'contract', 'synthetic', sample_case, tampered_num, now, issue=26
        )
        self.assertEqual(bad_status, 'failed')
        self.assertEqual(bad_err['first_difference'], 'mamba_y_main[0][0][0]')

        # 缺失字段
        missing = deepcopy(sample_case['outputs'])
        del missing['mamba_y_main']
        bad_status, bad_err = evaluate(
            book, sample_id, 'contract', 'synthetic', sample_case, missing, now, issue=26
        )
        self.assertEqual(bad_status, 'failed')
        self.assertEqual(bad_err['first_difference'], 'mamba_y_main')

        # 多余字段与非对象输出
        extra = deepcopy(sample_case['outputs'])
        extra['unexpected_field'] = 1.0
        bad_status, bad_err = evaluate(
            book, sample_id, 'contract', 'synthetic', sample_case, extra, now, issue=26
        )
        self.assertEqual(bad_status, 'failed')
        self.assertEqual(bad_err['first_difference'], 'unexpected_field')

        bad_status, bad_err = evaluate(
            book, sample_id, 'contract', 'synthetic', sample_case, [], now, issue=26
        )
        self.assertEqual(bad_status, 'failed')
        self.assertEqual(bad_err['first_difference'], 'outputs')

        # 未晚于预批时间的对比只返回 difference_only
        pre_status, pre_err = evaluate(
            book, sample_id, 'contract', 'synthetic', sample_case, sample_case['outputs'],
            book['approval']['date'], issue=26,
        )
        self.assertEqual(pre_status, 'difference_only')
        self.assertIsNone(pre_err)

    def test_evidence_verify_uses_cpu9_rule_book_for_issue_26(self):
        from datetime import UTC, datetime

        from evidence import ROOT, digest, inventory, load, save, verify
        from measure import statistics
        from native import CPU9_TICKETS, SDK_VERSION, evaluate, expected_records, workload

        book = load(ROOT / 'evidence/rules/4.0.1-cpu-9.json')
        ref = load(ROOT / 'evidence/references/26.json')
        sample_row = load(ROOT / 'evidence/issues/25.json')['records'][0]
        base_perf = deepcopy(sample_row['performance'])
        now = datetime.now(UTC).isoformat()
        ticket = CPU9_TICKETS[26]
        synthetic_expected = {
            key: row for key, row in expected_records(ROOT / 'evidence', 26).items()
            if key[2] == 'synthetic'
        }
        self.assertEqual(len(synthetic_expected), 31)

        base_perf['build']['package'] = ticket.package
        base_perf['build']['version'] = SDK_VERSION
        base_perf['build']['features'] = list(ticket.features)
        platform = sample_row['platform']

        run_items = {}
        records = []
        for (name, branch, scenario), source in synthetic_expected.items():
            case = ref['items'][name][branch]
            count, unit = workload(branch, case['inputs'], issue=26)
            wall_ns = [1_000_000, 1_100_000, 1_200_000]
            perf = {
                **base_perf,
                'wall_ns': wall_ns,
                'peak_bytes': [4_096_000, 4_096_000, 4_096_000],
                **statistics(wall_ns, count, unit),
            }
            meta = {
                'client': 'rust-sdk',
                'batch': 'native-26-20270102T000000000000Z',
                'comparison_at': now,
                'platform': platform,
                'input_sha256': source['input_sha256'],
                'performance': perf,
            }
            status, errors = evaluate(
                book, name, branch, scenario, case, case['outputs'], now, issue=26, task=source['task']
            )
            self.assertEqual(status, 'passed', (name, branch, errors))
            run_items.setdefault(name, {})[branch] = {**meta, 'outputs': case['outputs']}
            records.append({
                **source,
                **meta,
                'implementation_version': SDK_VERSION,
                'features': list(ticket.features),
                'approval': book['approval'],
                'command': 'python -B -S tools/reference/build.py --issue 26 && '
                           'python -B -S tools/reference/replay.py --bin "$EXAMPLES" --output "$OUT" --issue 26',
                'status': status,
                'error': errors,
                'reason': None,
                'result': 'runs/26.json',
                'result_sha256': digest(case['outputs']),
            })

        with tempfile.TemporaryDirectory() as folder:
            out_dir = Path(folder)
            save(out_dir / 'runs/26.json', {'items': run_items})
            index_path = out_dir / 'public/26.json'
            save(index_path, {'schema_version': 1, 'issue': 26, 'records': records})
            verified, pending = verify(index_path, set(inventory()), frozen=ROOT / 'evidence')
            self.assertEqual((verified, pending), (31, 0))


if __name__ == '__main__':
    unittest.main()
