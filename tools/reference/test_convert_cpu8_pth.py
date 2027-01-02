"""核验 tools/convert_cpu8_pth.py 在导入 torch 前拒绝篡改、缺失与符号链接/目录联接，并严格校验 8 个模型的别名去重与缓冲契约。"""

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'tools/convert_cpu8_pth.py'
RULES = ROOT / 'evidence/rules/4.0.1-cpu-8.json'

EXPECTED_IDS = {
    'time_series:forecasting:DAG',
    'time_series:forecasting:FutureCVAdapterTimeMixer',
    'time_series:forecasting:GCGNet',
    'time_series:forecasting:GTFTS',
    'time_series:forecasting:LFCondMambaMoEWorld',
    'time_series:forecasting:LFCondPatchTSTWorld',
    'time_series:forecasting:LFCondTimeMixerWorld',
    'time_series:forecasting:TimeMixer',
}


def _load_module():
    spec = importlib.util.spec_from_file_location('convert_cpu8_pth', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _TorchBlocker:
    def find_spec(self, fullname, path, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('校验白名单失败前不应导入 torch')
        return None


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _save_pth_and_spec(tmp_path: Path, filename: str, state: dict, model_id: str) -> tuple[Path, dict]:
    import torch

    src = tmp_path / filename
    torch.save(state, src)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    spec = {
        'ticket': 25,
        'id': model_id,
        'branch': 'train_401',
        'task': 'long_term_forecast',
        'purpose': 'weights',
        'sha256': sha,
        'reference': f'controlled:{filename}',
    }
    return src, spec


class ConvertCpu8PthTest(unittest.TestCase):
    def test_allowlist_has_eight_expected_entries(self):
        mod = _load_module()
        allowlist = mod.load_allowlist(RULES)
        self.assertEqual(len(allowlist), 8)
        self.assertTrue(all(v['ticket'] == 25 for v in allowlist.values()))
        self.assertTrue(all(v['branch'] == 'train_401' for v in allowlist.values()))
        self.assertTrue(all(v['task'] == 'long_term_forecast' for v in allowlist.values()))
        self.assertEqual({v['id'] for v in allowlist.values()}, EXPECTED_IDS)

    def test_rejects_tampered_missing_symlink_and_junction_before_importing_torch(self):
        mod = _load_module()
        allowlist = mod.load_allowlist(RULES)
        name, spec = next(iter(sorted(allowlist.items())))
        blocker = _TorchBlocker()
        saved_torch = sys.modules.pop('torch', None)
        sys.meta_path.insert(0, blocker)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                missing = tmp_path / name
                with self.assertRaisesRegex(ValueError, '普通文件'):
                    mod.convert_one(missing, tmp_path / 'out', spec)
                missing.write_bytes(b'tampered-bytes')
                with self.assertRaisesRegex(ValueError, 'SHA-256 不匹配'):
                    mod.convert_one(missing, tmp_path / 'out', spec)
                with patch.object(Path, 'is_symlink', return_value=True):
                    with self.assertRaisesRegex(ValueError, '符号链接'):
                        mod.convert_one(missing, tmp_path / 'out', spec)
                if hasattr(Path, 'is_junction'):
                    with patch.object(Path, 'is_junction', return_value=True):
                        with self.assertRaisesRegex(ValueError, '目录联接'):
                            mod.convert_one(missing, tmp_path / 'out', spec)
                self.assertFalse((tmp_path / 'out').exists())
        finally:
            sys.meta_path.remove(blocker)
            if saved_torch is not None:
                sys.modules['torch'] = saved_torch

    def test_rejects_existing_target_dangling_symlink_and_extra_pth(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            target = tmp_path / 'existing.safetensors'
            target.write_bytes(b'keep-me')
            with self.assertRaisesRegex(ValueError, '拒绝覆盖'):
                mod._write_exclusive(target, b'new-bytes')
            self.assertEqual(target.read_bytes(), b'keep-me')

            dangling = tmp_path / 'dangling'
            with patch('os.path.lexists', return_value=True):
                with self.assertRaisesRegex(ValueError, '拒绝覆盖'):
                    mod._write_exclusive(dangling, b'new')

            in_dir = tmp_path / 'in'
            out_dir = tmp_path / 'out'
            in_dir.mkdir()
            (in_dir / 'rogue.pth').write_bytes(b'x')
            with patch.object(
                sys,
                'argv',
                ['convert_cpu8_pth.py', '--rules', str(RULES), '--input-dir', str(in_dir), '--output-dir', str(out_dir)],
            ):
                with self.assertRaisesRegex(ValueError, '未登记的 .pth'):
                    mod.main()
            self.assertFalse(out_dir.exists())

            # 已存在输出目录拒绝覆盖。
            existing_out = tmp_path / 'existing_out'
            existing_out.mkdir()
            with patch.object(
                sys,
                'argv',
                [
                    'convert_cpu8_pth.py',
                    '--rules',
                    str(RULES),
                    '--input-dir',
                    str(in_dir),
                    '--output-dir',
                    str(existing_out),
                ],
            ):
                with self.assertRaisesRegex(FileExistsError, '拒绝覆盖'):
                    mod.main()

            # 若校验失败，main() 不得创建部分输出目录（且不得导入 torch）。
            allow = mod.load_allowlist(RULES)
            names = sorted(allow)
            in2 = tmp_path / 'in2'
            out2 = tmp_path / 'out2'
            in2.mkdir()
            for nm in names:
                (in2 / nm).write_bytes(b'tampered')
            blocker = _TorchBlocker()
            saved_torch = sys.modules.pop('torch', None)
            sys.meta_path.insert(0, blocker)
            try:
                with patch.object(
                    sys,
                    'argv',
                    ['convert_cpu8_pth.py', '--rules', str(RULES), '--input-dir', str(in2), '--output-dir', str(out2)],
                ):
                    with self.assertRaisesRegex(ValueError, 'SHA-256 不匹配'):
                        mod.main()
                self.assertFalse(out2.exists())
            finally:
                sys.meta_path.remove(blocker)
                if saved_torch is not None:
                    sys.modules['torch'] = saved_torch

            # 相对路径也会先 abspath 锚定后检查上级符号链接组件。
            seen_names = []
            orig_is_symlink = Path.is_symlink

            def _track_symlink(self_p):
                seen_names.append(self_p.name)
                return orig_is_symlink(self_p)

            with patch.object(Path, 'is_symlink', _track_symlink):
                mod._check_no_symlink_components(Path('relative_file.pth'), is_input=True)
            self.assertGreater(len(seen_names), 1)

    def test_two_pass_main_verifies_all_eight_before_importing_torch(self):
        """前 7 份通过 SHA-256 白名单但第 8 份缺失/篡改/符号链接时，绝不得触发 import torch。"""
        mod = _load_module()
        rules_data = json.loads(RULES.read_text(encoding='utf-8'))
        cases = rules_data['tickets']['25']['references']['synthetic']['cases']

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / 'in'
            in_dir.mkdir()

            ordered_entries = []
            for _model_id, branches in sorted(cases.items()):
                entry = branches['train_401']
                fname = entry['object']['reference'].removeprefix('controlled:')
                ordered_entries.append((fname, entry))
            ordered_entries.sort(key=lambda item: item[0])
            self.assertEqual(len(ordered_entries), 8)

            # 前 7 份写入与规则表 SHA-256 严格一致的内容，第 8 份留作失败触发点。
            for idx, (fname, entry) in enumerate(ordered_entries):
                payload = f'valid-stub-{idx}'.encode('utf-8')
                entry['object']['sha256'] = hashlib.sha256(payload).hexdigest()
                if idx < 7:
                    (in_dir / fname).write_bytes(payload)

            rules_path = tmp_path / 'rules.json'
            rules_path.write_text(json.dumps(rules_data), encoding='utf-8')
            last_name = ordered_entries[7][0]

            blocker = _TorchBlocker()
            saved_torch = sys.modules.pop('torch', None)
            sys.meta_path.insert(0, blocker)
            try:
                # 1) 第 8 份缺失 -> FileNotFoundError 且未导入 torch。
                out_missing = tmp_path / 'out_missing'
                with patch.object(
                    sys,
                    'argv',
                    [
                        'convert_cpu8_pth.py',
                        '--rules',
                        str(rules_path),
                        '--input-dir',
                        str(in_dir),
                        '--output-dir',
                        str(out_missing),
                    ],
                ):
                    with self.assertRaisesRegex(FileNotFoundError, '缺少登记'):
                        mod.main()
                self.assertFalse(out_missing.exists())

                # 2) 第 8 份篡改 -> ValueError 且未导入 torch。
                (in_dir / last_name).write_bytes(b'tampered-last-file')
                out_tampered = tmp_path / 'out_tampered'
                with patch.object(
                    sys,
                    'argv',
                    [
                        'convert_cpu8_pth.py',
                        '--rules',
                        str(rules_path),
                        '--input-dir',
                        str(in_dir),
                        '--output-dir',
                        str(out_tampered),
                    ],
                ):
                    with self.assertRaisesRegex(ValueError, 'SHA-256 不匹配'):
                        mod.main()
                self.assertFalse(out_tampered.exists())

                # 3) 第 8 份为符号链接 -> ValueError 且未导入 torch。
                orig_is_symlink = Path.is_symlink

                def _only_last_symlink(self_p):
                    if self_p.name == last_name:
                        return True
                    return orig_is_symlink(self_p)

                out_link = tmp_path / 'out_link'
                with patch.object(Path, 'is_symlink', _only_last_symlink), patch.object(
                    sys,
                    'argv',
                    [
                        'convert_cpu8_pth.py',
                        '--rules',
                        str(rules_path),
                        '--input-dir',
                        str(in_dir),
                        '--output-dir',
                        str(out_link),
                    ],
                ):
                    with self.assertRaisesRegex(ValueError, '符号链接'):
                        mod.main()
                self.assertFalse(out_link.exists())
            finally:
                sys.meta_path.remove(blocker)
                if saved_torch is not None:
                    sys.modules['torch'] = saved_torch

    def test_allowlist_rejects_traversal_duplicate_count_and_bad_sha256(self):
        mod = _load_module()
        data = json.loads(RULES.read_text(encoding='utf-8'))
        for bad_ref in ('controlled:../evil.pth', 'controlled:sub/a.pth', 'controlled:sub\\a.pth'):
            bad = json.loads(json.dumps(data))
            bad['tickets']['25']['references']['synthetic']['cases']['time_series:forecasting:DAG']['train_401']['object']['reference'] = bad_ref
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / 'rules.json'
                p.write_text(json.dumps(bad), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, '非法权重文件名'):
                    mod.load_allowlist(p)

        bad_prefix = json.loads(json.dumps(data))
        bad_prefix['tickets']['25']['references']['synthetic']['cases']['time_series:forecasting:DAG']['train_401']['object']['reference'] = 'plain.pth'
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rules.json'
            p.write_text(json.dumps(bad_prefix), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '非法权重引用'):
                mod.load_allowlist(p)

        bad_sha = json.loads(json.dumps(data))
        bad_sha['tickets']['25']['references']['synthetic']['cases']['time_series:forecasting:DAG']['train_401']['object']['sha256'] = 'a' * 64 + '\n'
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rules.json'
            p.write_text(json.dumps(bad_sha), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '非法权重摘要'):
                mod.load_allowlist(p)

        dup = json.loads(json.dumps(data))
        gtfts_ref = dup['tickets']['25']['references']['synthetic']['cases']['time_series:forecasting:GTFTS']['train_401']['object']['reference']
        dup['tickets']['25']['references']['synthetic']['cases']['time_series:forecasting:DAG']['train_401']['object']['reference'] = gtfts_ref
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rules.json'
            p.write_text(json.dumps(dup), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '重复登记'):
                mod.load_allowlist(p)

        short = json.loads(json.dumps(data))
        del short['tickets']['25']['references']['synthetic']['cases']['time_series:forecasting:DAG']['train_401']['object']
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rules.json'
            p.write_text(json.dumps(short), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '期望 8 份'):
                mod.load_allowlist(p)

    @unittest.skipUnless(_has_torch(), 'requires torch in fixed reference env')
    def test_alias_canonicalization_allowed_int64_and_negative_checks(self):
        import torch
        from safetensors.torch import load_file as safetensors_load

        mod = _load_module()
        lf_mamba_id = 'time_series:forecasting:LFCondMambaMoEWorld'
        lf_patchtst_id = 'time_series:forecasting:LFCondPatchTSTWorld'
        timemixer_id = 'time_series:forecasting:TimeMixer'
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            m = torch.tensor([3.0, 4.0], dtype=torch.float32)
            mb = torch.tensor([5.0], dtype=torch.float32)
            mbm = torch.tensor([6.0], dtype=torch.float32)
            proj = torch.tensor([[7.0, 8.0]], dtype=torch.float32)
            support_count = torch.tensor([2], dtype=torch.int64)
            state_ok = {
                'mamba_block.mamba.D': m,
                'output_proj.mamba_block.mamba.D': m,
                'moe_block.moe_prenorm.gamma': mb,
                'output_proj.moe_block.moe_prenorm.gamma': mb,
                'moe.gate.threshold_train': mbm,
                'moe_block.moe.gate.threshold_train': mbm,
                'output_proj.moe_block.moe.gate.threshold_train': mbm,
                'projection.weight': proj,
                'output_proj.projection.weight': proj,
                'ood_head.support_count': support_count,
            }
            src, spec = _save_pth_and_spec(tmp_path, 'lfmamba.pth', state_ok, lf_mamba_id)
            out_ok = tmp_path / 'out_ok'
            receipt = mod.convert_one(src, out_ok, spec)
            self.assertEqual(receipt['tensor_count'], 5)
            self.assertEqual(receipt['skipped_aliases'], 5)
            self.assertEqual(
                sorted(receipt['tensors']),
                [
                    'mamba_block.mamba.D',
                    'moe.gate.threshold_train',
                    'moe_block.moe_prenorm.gamma',
                    'ood_head.support_count',
                    'projection.weight',
                ],
            )
            self.assertEqual(
                receipt['tensors']['ood_head.support_count'],
                {'dtype': 'int64', 'shape': [1]},
            )
            self.assertEqual(
                receipt['tensors']['projection.weight'],
                {'dtype': 'float32', 'shape': [1, 2]},
            )
            loaded = safetensors_load(str(out_ok / 'lfmamba.safetensors'))
            self.assertEqual(loaded['ood_head.support_count'].dtype, torch.int64)
            self.assertEqual(list(loaded['ood_head.support_count'].shape), [1])
            self.assertEqual(int(loaded['ood_head.support_count'][0].item()), 2)

            # LFCondPatchTSTWorld 允许 0D int64 num_batches_tracked。
            src, spec = _save_pth_and_spec(
                tmp_path,
                'lfpatchtst.pth',
                {
                    'backbone.encoder.norm.1.num_batches_tracked': torch.tensor(3, dtype=torch.int64),
                    'backbone.head.weight': torch.tensor([[1.0, 2.0]], dtype=torch.float32),
                },
                lf_patchtst_id,
            )
            out_ptst = tmp_path / 'out_ptst'
            receipt = mod.convert_one(src, out_ptst, spec)
            self.assertEqual(receipt['tensor_count'], 2)
            self.assertEqual(receipt['skipped_aliases'], 0)
            self.assertEqual(
                receipt['tensors']['backbone.encoder.norm.1.num_batches_tracked'],
                {'dtype': 'int64', 'shape': []},
            )
            loaded_ptst = safetensors_load(str(out_ptst / 'lfpatchtst.safetensors'))
            self.assertEqual(loaded_ptst['backbone.encoder.norm.1.num_batches_tracked'].dtype, torch.int64)
            self.assertEqual(loaded_ptst['backbone.encoder.norm.1.num_batches_tracked'].ndim, 0)
            self.assertEqual(int(loaded_ptst['backbone.encoder.norm.1.num_batches_tracked'].item()), 3)

            # 别名内容不一致（不同值/不同存储）。
            src, spec = _save_pth_and_spec(
                tmp_path,
                'bad_val.pth',
                {
                    'projection.weight': torch.tensor([[1.0, 2.0]], dtype=torch.float32),
                    'output_proj.projection.weight': torch.tensor([[1.0, 9.0]], dtype=torch.float32),
                },
                lf_mamba_id,
            )
            with self.assertRaisesRegex(ValueError, '存储范围不一致'):
                mod.convert_one(src, tmp_path / 'bad1', spec)

            # 别名同值但不共享存储也须拒绝。
            src, spec = _save_pth_and_spec(
                tmp_path,
                'bad_clone.pth',
                {
                    'projection.weight': torch.tensor([[1.0, 2.0]], dtype=torch.float32),
                    'output_proj.projection.weight': torch.tensor([[1.0, 2.0]], dtype=torch.float32),
                },
                lf_mamba_id,
            )
            with self.assertRaisesRegex(ValueError, '存储范围不一致'):
                mod.convert_one(src, tmp_path / 'bad_clone', spec)

            # 孤立别名（缺规范键 projection.weight / moe.gate.threshold_train）。
            for tag, state in (
                ('orphan_proj', {'output_proj.projection.weight': torch.tensor([[1.0, 2.0]], dtype=torch.float32)}),
                ('orphan_moe', {'output_proj.moe_block.moe.gate.threshold_train': torch.tensor([1.0], dtype=torch.float32)}),
            ):
                src, spec = _save_pth_and_spec(tmp_path, f'{tag}.pth', state, lf_mamba_id)
                with self.assertRaisesRegex(ValueError, '规范键'):
                    mod.convert_one(src, tmp_path / f'bad_{tag}', spec)

            # LFCondMambaMoEWorld 上未声明共享存储（包括 nets.0._graph_constructor.* 与部分重叠切片）须拒绝。
            shared = torch.tensor([1.0, 2.0], dtype=torch.float32)
            src, spec = _save_pth_and_spec(
                tmp_path,
                'undeclared_graph_alias.pth',
                {'_graph_constructor.w': shared, 'nets.0._graph_constructor.w': shared},
                lf_mamba_id,
            )
            with self.assertRaisesRegex(ValueError, '共享存储'):
                mod.convert_one(src, tmp_path / 'bad_undecl', spec)

            backing = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
            src, spec = _save_pth_and_spec(
                tmp_path,
                'overlap.pth',
                {'a': backing[:2], 'b': backing[1:]},
                lf_mamba_id,
            )
            with self.assertRaisesRegex(ValueError, '共享存储'):
                mod.convert_one(src, tmp_path / 'bad_overlap', spec)

            # 不允许别名的模型出现共享存储须拒绝。
            src, spec = _save_pth_and_spec(
                tmp_path,
                'timemixer_alias.pth',
                {'projection.weight': shared, 'output_proj.projection.weight': shared},
                timemixer_id,
            )
            with self.assertRaisesRegex(ValueError, '共享存储'):
                mod.convert_one(src, tmp_path / 'bad_tm_alias', spec)

            # 非连续视图、非有限值、非法 dtype 与越界 int64 形状/键/模型均须拒绝。
            neg_cases = [
                ('noncontig', timemixer_id, {'a': torch.arange(6, dtype=torch.float32).reshape(2, 3).t()}, '非连续'),
                ('nan', timemixer_id, {'a': torch.tensor([float('nan')], dtype=torch.float32)}, '非有限'),
                ('inf', timemixer_id, {'a': torch.tensor([float('inf')], dtype=torch.float32)}, '非有限'),
                ('f64', timemixer_id, {'a': torch.tensor([1.0], dtype=torch.float64)}, '不支持的张量类型'),
                ('i32', timemixer_id, {'a': torch.tensor([1], dtype=torch.int32)}, '不支持的张量类型'),
                ('ptst_bad_shape', lf_patchtst_id, {'backbone.encoder.norm.1.num_batches_tracked': torch.tensor([0], dtype=torch.int64)}, '不支持的张量类型'),
                ('ptst_bad_key', lf_patchtst_id, {'ood_head.support_count': torch.tensor([0], dtype=torch.int64)}, '不支持的张量类型'),
                ('mamba_ood_0d', lf_mamba_id, {'ood_head.support_count': torch.tensor(0, dtype=torch.int64)}, '不支持的张量类型'),
                ('mamba_ood_len2', lf_mamba_id, {'ood_head.support_count': torch.tensor([0, 1], dtype=torch.int64)}, '不支持的张量类型'),
                ('mamba_bad_key', lf_mamba_id, {'other.support_count': torch.tensor([0], dtype=torch.int64)}, '不支持的张量类型'),
                ('mamba_nbt', lf_mamba_id, {'backbone.encoder.norm.1.num_batches_tracked': torch.tensor(0, dtype=torch.int64)}, '不支持的张量类型'),
                ('tm_nbt', timemixer_id, {'backbone.encoder.norm.1.num_batches_tracked': torch.tensor(0, dtype=torch.int64)}, '不支持的张量类型'),
                ('tm_ood', timemixer_id, {'ood_head.support_count': torch.tensor([0], dtype=torch.int64)}, '不支持的张量类型'),
                ('ptst_leading_dot', lf_patchtst_id, {'.num_batches_tracked': torch.tensor(0, dtype=torch.int64)}, '不支持的张量类型'),
                ('empty_dict', timemixer_id, {}, '非空字典'),
                ('non_tensor', timemixer_id, {'a': 123}, '非张量'),
                ('non_str_key', timemixer_id, {1: torch.tensor([1.0], dtype=torch.float32)}, '非字符串键'),
            ]
            for tag, mid, st, pat in neg_cases:
                src, spec = _save_pth_and_spec(tmp_path, f'{tag}.pth', st, mid)
                with self.assertRaisesRegex(ValueError, pat):
                    mod.convert_one(src, tmp_path / f'bad_{tag}', spec)

            # 允许的 int64 缓冲之间共享存储也须拒绝。
            shared_i64 = torch.tensor(0, dtype=torch.int64)
            src, spec = _save_pth_and_spec(
                tmp_path,
                'shared_i64_alias.pth',
                {
                    'a.num_batches_tracked': shared_i64,
                    'b.num_batches_tracked': shared_i64,
                },
                lf_patchtst_id,
            )
            with self.assertRaisesRegex(ValueError, '共享存储'):
                mod.convert_one(src, tmp_path / 'bad_shared_i64', spec)

    @unittest.skipUnless(_has_torch(), 'requires torch in fixed reference env')
    def test_end_to_end_main_and_manifest_validation(self):
        import torch
        from safetensors.torch import load_file as safetensors_load

        mod = _load_module()
        rules_data = json.loads(RULES.read_text(encoding='utf-8'))
        cases = rules_data['tickets']['25']['references']['synthetic']['cases']

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / 'in'
            out_dir = tmp_path / 'out'
            in_dir.mkdir()

            for model_id, branches in sorted(cases.items()):
                entry = branches['train_401']
                filename = entry['object']['reference'].removeprefix('controlled:')
                if model_id == 'time_series:forecasting:LFCondMambaMoEWorld':
                    proj = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
                    gate = torch.tensor([0.5, 0.5], dtype=torch.float32)
                    state = {
                        'projection.weight': proj,
                        'output_proj.projection.weight': proj,
                        'moe.gate.threshold_train': gate,
                        'moe_block.moe.gate.threshold_train': gate,
                        'output_proj.moe_block.moe.gate.threshold_train': gate,
                        'ood_head.support_count': torch.tensor([0], dtype=torch.int64),
                    }
                elif model_id == 'time_series:forecasting:LFCondPatchTSTWorld':
                    state = {
                        'backbone.head.weight': torch.tensor([[1.0]], dtype=torch.float32),
                        'backbone.encoder.norm.1.num_batches_tracked': torch.tensor(0, dtype=torch.int64),
                    }
                else:
                    state = {'w': torch.tensor([1.0, 2.0], dtype=torch.float32)}
                pth = in_dir / filename
                torch.save(state, pth)
                entry['object']['sha256'] = hashlib.sha256(pth.read_bytes()).hexdigest()

            rules_path = tmp_path / 'rules.json'
            rules_path.write_text(json.dumps(rules_data), encoding='utf-8')

            with patch.object(
                sys,
                'argv',
                [
                    'convert_cpu8_pth.py',
                    '--rules',
                    str(rules_path),
                    '--input-dir',
                    str(in_dir),
                    '--output-dir',
                    str(out_dir),
                ],
            ):
                mod.main()

            manifest_path = out_dir / 'cpu8-conversion.json'
            self.assertTrue(manifest_path.is_file())
            manifest_text = manifest_path.read_text(encoding='utf-8')
            self.assertNotIn('/', manifest_text)
            self.assertNotIn('\\', manifest_text)
            manifest = json.loads(manifest_text)
            self.assertEqual(manifest['schema_version'], 1)
            self.assertEqual(manifest['rule_version'], '4.0.1-cpu-8')
            self.assertEqual(manifest['tickets'], [25])
            self.assertEqual(manifest['converted_count'], 8)
            self.assertEqual(len(manifest['files']), 8)
            self.assertEqual({f['id'] for f in manifest['files']}, EXPECTED_IDS)

            for item in manifest['files']:
                st_path = out_dir / item['file']
                self.assertTrue(st_path.is_file())
                self.assertEqual(hashlib.sha256(st_path.read_bytes()).hexdigest(), item['safetensors_sha256'])
                loaded = safetensors_load(str(st_path))
                self.assertEqual(len(loaded), item['tensor_count'])
                self.assertEqual(set(loaded.keys()), set(item['tensors'].keys()))
                if item['id'] == 'time_series:forecasting:LFCondMambaMoEWorld':
                    self.assertEqual(item['skipped_aliases'], 3)
                    self.assertEqual(item['tensors']['ood_head.support_count'], {'dtype': 'int64', 'shape': [1]})
                elif item['id'] == 'time_series:forecasting:LFCondPatchTSTWorld':
                    self.assertEqual(item['skipped_aliases'], 0)
                    self.assertEqual(
                        item['tensors']['backbone.encoder.norm.1.num_batches_tracked'],
                        {'dtype': 'int64', 'shape': []},
                    )
                else:
                    self.assertEqual(item['skipped_aliases'], 0)

            # 再次运行到同一输出目录须拒绝覆盖。
            with patch.object(
                sys,
                'argv',
                [
                    'convert_cpu8_pth.py',
                    '--rules',
                    str(rules_path),
                    '--input-dir',
                    str(in_dir),
                    '--output-dir',
                    str(out_dir),
                ],
            ):
                with self.assertRaisesRegex(FileExistsError, '拒绝覆盖'):
                    mod.main()


if __name__ == '__main__':
    unittest.main()
