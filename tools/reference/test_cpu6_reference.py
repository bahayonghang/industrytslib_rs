"""核对 4.0.1-cpu-6（#22，方案 A）参考契约、绑定完整性与纯 PyTorch Mamba 等价性。"""

import importlib.util
import unittest
from copy import deepcopy

import casebook_cpu6
import mamba


HAS_TORCH = importlib.util.find_spec('torch') is not None


class Cpu6CasebookTest(unittest.TestCase):
    def test_version_and_pending_manifest(self):
        from evidence import ROOT, _approved_at, load

        self.assertEqual(casebook_cpu6.VERSION, '4.0.1-cpu-6')
        self.assertIsNone(casebook_cpu6.APPROVAL)
        self.assertEqual(set(casebook_cpu6.GENERATORS), {22})
        self.assertEqual(len(casebook_cpu6.IDS[22]), 5)
        book = load(ROOT / 'evidence/rules/4.0.1-cpu-6.json')
        self.assertEqual(book['version'], '4.0.1-cpu-6')
        self.assertEqual(set(book['tickets']), {'22'})
        self.assertIsNone(book['approval'])
        self.assertIsNone(_approved_at(book))
        synth_cases = book['tickets']['22']['references']['synthetic']['cases']
        self.assertEqual(set(synth_cases), set(casebook_cpu6.IDS[22]))
        for name in casebook_cpu6.IDS[22]:
            obj = synth_cases[name]['train_401']['object']
            self.assertEqual(len(obj['sha256']), 64)
            self.assertTrue(obj['reference'].startswith('controlled:4.0.1-cpu-6-22-'))

    def test_rejects_unregistered_output_and_reused_yangquan_input(self):
        sample = {'m': {'b': {'inputs': {'x': [1.0]}, 'outputs': {'y': [2.0]}}}}
        mod = type('M', (), {'OUTPUTS': {'m': {'y': 'tensor'}}, 'TASKS': {'m': {'b': 't'}}})
        old_ids = dict(casebook_cpu6.IDS)
        casebook_cpu6.IDS = {**old_ids, 99: ('m',)}
        try:
            packs = {'synthetic': {'items': sample}, 'yangquan': {'items': deepcopy(sample)}}
            with self.assertRaisesRegex(ValueError, '重复使用合成输入'):
                casebook_cpu6.describe(99, packs, mod, {})
            packs['yangquan']['items']['m']['b']['inputs']['x'] = [3.0]
            packs['synthetic']['items']['m']['b']['outputs']['extra'] = [1.0]
            with self.assertRaisesRegex(ValueError, '输出未绑定'):
                casebook_cpu6.describe(99, packs, mod, {})
        finally:
            casebook_cpu6.IDS = old_ids

    def test_cpu6_expected_records_and_evaluator(self):
        from datetime import UTC, datetime, timedelta
        from unittest.mock import patch

        from evidence import ROOT, digest, load
        from native import CPU6_TICKETS, evaluate, expected_records

        root = ROOT / 'evidence'
        raw_book = load(root / 'rules/4.0.1-cpu-6.json')
        book = deepcopy(raw_book)
        now = datetime.now(UTC)
        book['frozen_at'] = (now - timedelta(seconds=10)).isoformat()
        approved_at = (now - timedelta(seconds=5)).isoformat()
        stamp = now.isoformat()
        fake_approval = dict(
            reviewer='test-only',
            date=approved_at,
            sha256=digest({k: v for k, v in book.items() if k != 'approval'}),
        )
        book['approval'] = fake_approval
        self.assertEqual(set(CPU6_TICKETS), {22})
        self.assertEqual(len(expected_records(root, 22)), 50)

        name = 'time_series:forecasting:Mamba'
        ref = load(root / 'references/22.json')['items'][name]['contract']
        with patch.object(casebook_cpu6, 'APPROVAL', fake_approval):
            ok_st, ok_err = evaluate(
                book, name, 'contract', 'synthetic', ref,
                deepcopy(ref['outputs']), stamp, issue=22, task='long_term_forecast',
            )
            self.assertEqual((ok_st, ok_err['first_difference']), ('passed', None))
            bad_exact = deepcopy(ref['outputs'])
            bad_exact['cuda_fast_path_used'] = True
            self.assertEqual(
                evaluate(book, name, 'contract', 'synthetic', ref,
                         bad_exact, stamp, issue=22, task='long_term_forecast')[0],
                'failed',
            )
            bad_num = deepcopy(ref['outputs'])
            bad_num['output_no_mark'][0][0][0] += 1e-2
            self.assertEqual(
                evaluate(book, name, 'contract', 'synthetic', ref,
                         bad_num, stamp, issue=22, task='long_term_forecast')[0],
                'failed',
            )
            self.assertEqual(
                evaluate(book, name, 'contract', 'synthetic', ref,
                         deepcopy(ref['outputs']), approved_at, issue=22, task='long_term_forecast')[0],
                'difference_only',
            )
            self.assertEqual(
                evaluate(raw_book, name, 'contract', 'synthetic', ref,
                         deepcopy(ref['outputs']), stamp, issue=22, task='long_term_forecast')[0],
                'difference_only',
            )

    @unittest.skipUnless(HAS_TORCH, 'requires torch in fixed reference env')
    def test_mamba_ref_keys_chunk_parity_and_step(self):
        import torch
        from mamba_ref import Mamba, install_mamba_ssm_cpu_ref

        torch.manual_seed(0)
        mod = Mamba(d_model=8, d_state=4, d_conv=4, expand=2, dt_rank='auto', conv_bias=True, bias=False)
        expected_keys = {
            'in_proj.weight',
            'conv1d.weight',
            'conv1d.bias',
            'x_proj.weight',
            'dt_proj.weight',
            'dt_proj.bias',
            'A_log',
            'D',
            'out_proj.weight',
        }
        self.assertEqual(set(mod.state_dict()), expected_keys)
        self.assertFalse(mod.use_fast_path)

        x = torch.randn(2, 8, 8, requires_grad=True)
        out_fwd = mod(x)
        out_w, conv_w, ssm_w = mod.forward_with_state(x)
        self.assertLess(float((out_fwd - out_w).abs().max().item()), 1e-6)
        (out_w.sum() + 0.3 * ssm_w.sum()).backward()
        ig_w = x.grad.detach().clone()

        x2 = x.detach().clone().requires_grad_(True)
        mod.zero_grad(set_to_none=True)
        o1, c1, s1 = mod.forward_with_state(x2[:, :3, :])
        o2, conv_c, ssm_c = mod.forward_with_state(x2[:, 3:, :], conv_state=c1, ssm_state=s1)
        out_c = torch.cat([o1, o2], dim=1)
        (out_c.sum() + 0.3 * ssm_c.sum()).backward()
        ig_c = x2.grad.detach().clone()

        self.assertLess(float((out_w.detach() - out_c.detach()).abs().max().item()), 1e-5)
        self.assertLess(float((conv_w.detach() - conv_c.detach()).abs().max().item()), 1e-5)
        self.assertLess(float((ssm_w.detach() - ssm_c.detach()).abs().max().item()), 1e-5)
        self.assertLess(float((ig_w - ig_c).abs().max().item()), 1e-5)

        with torch.no_grad():
            cs = torch.zeros(2, mod.d_inner, mod.d_conv)
            ss = torch.zeros(2, mod.d_inner, mod.d_state)
            outs = []
            for t in range(x.shape[1]):
                st, cs, ss = mod.step(x.detach()[:, t : t + 1, :], cs, ss)
                outs.append(st)
            step_all = torch.cat(outs, dim=1)
            self.assertLess(float((step_all - out_w.detach()).abs().max().item()), 1e-5)
            self.assertLess(float((cs - conv_w.detach()).abs().max().item()), 1e-5)
            self.assertLess(float((ss - ssm_w.detach()).abs().max().item()), 1e-5)

        with self.assertRaises(RuntimeError):
            Mamba(d_model=8, device='cuda')

        import sys
        before = 'mamba_ssm' in sys.modules
        with install_mamba_ssm_cpu_ref():
            import mamba_ssm
            self.assertIs(mamba_ssm.Mamba, Mamba)
        self.assertEqual('mamba_ssm' in sys.modules, before)

    @unittest.skipUnless(HAS_TORCH, 'requires torch in fixed reference env')
    def test_generated_pack_contracts_and_checkpoints(self):
        from samples import synthetic

        items = mamba.generate(synthetic())
        self.assertEqual(set(items), set(casebook_cpu6.IDS[22]))
        self.assertEqual(sum(len(v) for v in items.values()), 25)
        for name in casebook_cpu6.IDS[22]:
            self.assertTrue(items[name]['contract']['outputs']['backward_reachable'])
            self.assertTrue(items[name]['contract']['outputs']['const_all_finite'])
            self.assertFalse(items[name]['contract']['outputs']['cuda_fast_path_used'])
            blob = mamba.legacy_checkpoint(name, items[name]['train_401']['inputs'])
            self.assertGreater(len(blob), 100)

        im_entry = items['time_series:forecasting:iTransformer_Mamba_MOE']
        self.assertEqual(im_entry['contract']['outputs']['input_backward'], 'inplace_version')
        self.assertEqual(im_entry['train_401']['outputs']['input_backward'], 'inplace_version')
        im = im_entry['scan_and_moe']['outputs']
        self.assertTrue(im['moe_invoked'])
        self.assertFalse(im['aux_in_forward_loss'])
        self.assertEqual(im['overflow_counts'][0], 6)
        self.assertEqual(im['overflow_dropped'], 74)


if __name__ == '__main__':
    unittest.main()
