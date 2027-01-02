"""核验 tools/convert_cpu7_pth.py 在导入 torch 前拒绝篡改、缺失与符号链接，并严格校验 8 个模型的别名去重契约。"""

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'tools/convert_cpu7_pth.py'
RULES = ROOT / 'evidence/rules/4.0.1-cpu-7.json'


def _load_module():
    spec = importlib.util.spec_from_file_location('convert_cpu7_pth', SCRIPT)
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
        'ticket': 24,
        'id': model_id,
        'branch': 'train_401',
        'task': 'long_term_forecast',
        'purpose': 'weights',
        'sha256': sha,
        'reference': f'controlled:{filename}',
    }
    return src, spec


class ConvertCpu7PthTest(unittest.TestCase):
    def test_allowlist_has_eight_expected_entries(self):
        mod = _load_module()
        allowlist = mod.load_allowlist(RULES)
        self.assertEqual(len(allowlist), 8)
        self.assertTrue(all(v['ticket'] == 24 for v in allowlist.values()))
        self.assertTrue(all(v['branch'] == 'train_401' for v in allowlist.values()))
        expected_ids = {
            'time_series:forecasting:MTMambaBase',
            'time_series:forecasting:MTMambaDWT',
            'time_series:forecasting:MTMambaMoE',
            'time_series:forecasting:MTMambaRevIN',
            'time_series:forecasting:MTWaveMamba',
            'time_series:forecasting:MTWaveMambaMOE',
            'time_series:forecasting:QCMTWaveSME',
            'time_series:forecasting:WaveMamba',
        }
        self.assertEqual({v['id'] for v in allowlist.values()}, expected_ids)

    def test_rejects_tampered_missing_and_symlink_before_importing_torch(self):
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
                self.assertFalse((tmp_path / 'out').exists())
        finally:
            sys.meta_path.remove(blocker)
            if saved_torch is not None:
                sys.modules['torch'] = saved_torch

    def test_rejects_dangling_symlink_output_and_extra_pth(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            target = tmp_path / 'existing.safetensors'
            target.write_bytes(b'keep-me')
            with self.assertRaisesRegex(ValueError, '拒绝覆盖'):
                mod._write_exclusive(target, b'new-bytes')
            self.assertEqual(target.read_bytes(), b'keep-me')

            in_dir = tmp_path / 'in'
            out_dir = tmp_path / 'out'
            in_dir.mkdir()
            (in_dir / 'rogue.pth').write_bytes(b'x')
            with patch.object(
                sys,
                'argv',
                ['convert_cpu7_pth.py', '--rules', str(RULES), '--input-dir', str(in_dir), '--output-dir', str(out_dir)],
            ):
                with self.assertRaisesRegex(ValueError, '未登记的 .pth'):
                    mod.main()
            self.assertFalse(out_dir.exists())

            dangling = tmp_path / 'dangling'
            with patch('os.path.lexists', return_value=True):
                with self.assertRaisesRegex(ValueError, '拒绝覆盖'):
                    mod._write_exclusive(dangling, b'new')

            # 若第二个文件校验失败，main() 不得创建部分输出目录。
            allow = mod.load_allowlist(RULES)
            names = sorted(allow)
            in2 = tmp_path / 'in2'
            out2 = tmp_path / 'out2'
            in2.mkdir()
            for nm in names:
                (in2 / nm).write_bytes(b'tampered')
            with patch.object(
                sys,
                'argv',
                ['convert_cpu7_pth.py', '--rules', str(RULES), '--input-dir', str(in2), '--output-dir', str(out2)],
            ):
                with self.assertRaisesRegex(ValueError, 'SHA-256 不匹配'):
                    mod.main()
            self.assertFalse(out2.exists())

            # 相对路径也会先 abspath 锚定后检查上级符号链接组件。
            seen_names = []
            orig_is_symlink = Path.is_symlink

            def _track_symlink(self_p):
                seen_names.append(self_p.name)
                return orig_is_symlink(self_p)

            with patch.object(Path, 'is_symlink', _track_symlink):
                mod._check_no_symlink_components(Path('relative_file.pth'), is_input=True)
            self.assertGreater(len(seen_names), 1)

    def test_allowlist_rejects_traversal_and_bad_sha256(self):
        mod = _load_module()
        data = json.loads(RULES.read_text(encoding='utf-8'))
        for bad_ref in ('controlled:../evil.pth', 'controlled:sub/a.pth', 'controlled:sub\\a.pth'):
            bad = json.loads(json.dumps(data))
            bad['tickets']['24']['references']['synthetic']['cases']['time_series:forecasting:WaveMamba']['train_401']['object']['reference'] = bad_ref
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / 'rules.json'
                p.write_text(json.dumps(bad), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, '非法权重文件名'):
                    mod.load_allowlist(p)
        bad_sha = json.loads(json.dumps(data))
        bad_sha['tickets']['24']['references']['synthetic']['cases']['time_series:forecasting:WaveMamba']['train_401']['object']['sha256'] = 'a' * 64 + '\n'
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rules.json'
            p.write_text(json.dumps(bad_sha), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '非法权重摘要'):
                mod.load_allowlist(p)

    @unittest.skipUnless(_has_torch(), 'requires torch in fixed reference env')
    def test_alias_canonicalization_and_negative_checks(self):
        import torch

        mod = _load_module()
        mt_moe_id = 'time_series:forecasting:MTWaveMambaMOE'
        base_id = 'time_series:forecasting:MTMambaBase'
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            g = torch.tensor([1.0, 2.0], dtype=torch.float32)
            m = torch.tensor([3.0, 4.0], dtype=torch.float32)
            mb = torch.tensor([5.0], dtype=torch.float32)
            mbm = torch.tensor([6.0], dtype=torch.float32)
            proj = torch.tensor([[7.0, 8.0]], dtype=torch.float32)
            state_ok = {
                '_graph_constructor._linear1.weight': g,
                'nets.0._graph_constructor._linear1.weight': g,
                'mamba_block.mamba.D': m,
                'output_proj.mamba_block.mamba.D': m,
                'moe_block.x': mb,
                'output_proj.moe_block.x': mb,
                'moe.gate.threshold_train': mbm,
                'moe_block.moe.gate.threshold_train': mbm,
                'output_proj.moe_block.moe.gate.threshold_train': mbm,
                'projection.weight': proj,
                'output_proj.projection.weight': proj,
            }
            src, spec = _save_pth_and_spec(tmp_path, 'mtmoe.pth', state_ok, mt_moe_id)
            receipt = mod.convert_one(src, tmp_path / 'out_ok', spec)
            self.assertEqual(receipt['tensor_count'], 5)
            self.assertEqual(receipt['skipped_aliases'], 6)
            self.assertEqual(
                sorted(receipt['tensors']),
                [
                    '_graph_constructor._linear1.weight',
                    'mamba_block.mamba.D',
                    'moe.gate.threshold_train',
                    'moe_block.x',
                    'projection.weight',
                ],
            )

            # 别名内容不一致
            src, spec = _save_pth_and_spec(
                tmp_path,
                'bad_val.pth',
                {
                    'projection.weight': torch.tensor([[1.0, 2.0]], dtype=torch.float32),
                    'output_proj.projection.weight': torch.tensor([[1.0, 9.0]], dtype=torch.float32),
                },
                mt_moe_id,
            )
            with self.assertRaisesRegex(ValueError, '别名'):
                mod.convert_one(src, tmp_path / 'bad1', spec)

            # 孤立别名（缺规范键 projection.weight）
            src, spec = _save_pth_and_spec(
                tmp_path,
                'orphan.pth',
                {'output_proj.projection.weight': torch.tensor([[1.0, 2.0]], dtype=torch.float32)},
                mt_moe_id,
            )
            with self.assertRaisesRegex(ValueError, '规范键'):
                mod.convert_one(src, tmp_path / 'bad2', spec)

            # 不允许别名的模型出现共享存储
            shared = torch.tensor([1.0, 2.0], dtype=torch.float32)
            src, spec = _save_pth_and_spec(
                tmp_path,
                'base_alias.pth',
                {'a': shared, 'nets.0._graph_constructor.a': shared},
                base_id,
            )
            with self.assertRaisesRegex(ValueError, '共享存储'):
                mod.convert_one(src, tmp_path / 'bad3', spec)

            # 非连续视图、NaN、非 f32
            for tag, bad_t, pat in (
                ('noncontig', torch.arange(6, dtype=torch.float32).reshape(2, 3).t(), '非连续'),
                ('nan', torch.tensor([float('nan')], dtype=torch.float32), '非有限'),
                ('f64', torch.tensor([1.0], dtype=torch.float64), '不支持的张量类型'),
            ):
                src, spec = _save_pth_and_spec(tmp_path, f'{tag}.pth', {'a': bad_t}, base_id)
                with self.assertRaisesRegex(ValueError, pat):
                    mod.convert_one(src, tmp_path / f'bad_{tag}', spec)


if __name__ == '__main__':
    unittest.main()
