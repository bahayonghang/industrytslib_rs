"""核验 tools/convert_cpu6_pth.py 在导入 torch 前拒绝篡改、缺失与符号链接，并严格校验别名与张量契约。"""

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'tools/convert_cpu6_pth.py'
RULES = ROOT / 'evidence/rules/4.0.1-cpu-6.json'


def _load_module():
    spec = importlib.util.spec_from_file_location('convert_cpu6_pth', SCRIPT)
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
        'ticket': 22,
        'id': model_id,
        'branch': 'train_401',
        'task': 'long_term_forecast',
        'purpose': 'weights',
        'sha256': sha,
        'reference': f'controlled:{filename}',
    }
    return src, spec


class ConvertCpu6PthTest(unittest.TestCase):
    def test_allowlist_has_five_expected_entries(self):
        mod = _load_module()
        allowlist = mod.load_allowlist(RULES)
        self.assertEqual(len(allowlist), 5)
        self.assertTrue(all(v['ticket'] == 22 for v in allowlist.values()))
        self.assertTrue(all(v['branch'] == 'train_401' for v in allowlist.values()))
        expected_ids = {
            'time_series:forecasting:Mamba',
            'time_series:forecasting:MambaSimple',
            'time_series:forecasting:PowerMamba',
            'time_series:forecasting:iTransformer_Mamba_MOE',
            'time_series:soft_sensor:MambaSoftSensor',
        }
        self.assertEqual({v['id'] for v in allowlist.values()}, expected_ids)

    def test_rejects_tampered_and_missing_before_importing_torch(self):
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

    def test_allowlist_rejects_path_traversal(self):
        mod = _load_module()
        data = json.loads(RULES.read_text(encoding='utf-8'))
        case = data['tickets']['22']['references']['synthetic']['cases']['time_series:forecasting:Mamba']['train_401']
        for bad_ref in ('controlled:../evil.pth', 'controlled:sub/a.pth', 'controlled:sub\\a.pth'):
            bad = json.loads(json.dumps(data))
            bad['tickets']['22']['references']['synthetic']['cases']['time_series:forecasting:Mamba']['train_401']['object']['reference'] = bad_ref
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / 'rules.json'
                p.write_text(json.dumps(bad), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, '非法权重文件名'):
                    mod.load_allowlist(p)
        self.assertIn('object', case)

    def test_allowlist_rejects_bad_sha256_and_main_rejects_extra_pth(self):
        mod = _load_module()
        data = json.loads(RULES.read_text(encoding='utf-8'))
        bad = json.loads(json.dumps(data))
        bad['tickets']['22']['references']['synthetic']['cases']['time_series:forecasting:Mamba']['train_401']['object']['sha256'] = '0' * 64 + '\n'
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rules.json'
            p.write_text(json.dumps(bad), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '非法权重摘要'):
                mod.load_allowlist(p)

        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / 'in'
            out_dir = Path(tmp) / 'out'
            in_dir.mkdir()
            (in_dir / 'rogue.pth').write_bytes(b'x')
            with patch.object(sys, 'argv', ['convert_cpu6_pth.py', '--rules', str(RULES), '--input-dir', str(in_dir), '--output-dir', str(out_dir)]):
                with self.assertRaisesRegex(ValueError, '未登记的 .pth'):
                    mod.main()
            self.assertFalse(out_dir.exists())

    def test_write_exclusive_rejects_overwrite(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'existing.safetensors'
            target.write_bytes(b'keep-me')
            with self.assertRaisesRegex(ValueError, '拒绝覆盖'):
                mod._write_exclusive(target, b'new-bytes')
            self.assertEqual(target.read_bytes(), b'keep-me')

    @unittest.skipUnless(_has_torch(), 'requires torch in fixed reference env')
    def test_dedupes_valid_moe_alias_and_rejects_invalid_aliases_or_tensors(self):
        import torch

        mod = _load_module()
        moe_id = 'time_series:forecasting:iTransformer_Mamba_MOE'
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base = torch.tensor([1.0, 2.0], dtype=torch.float32)
            state_ok = {
                'moe.gate.threshold_train': base,
                'moe_block.moe.gate.threshold_train': base,
                'projector.weight': torch.tensor([[3.0, 4.0]], dtype=torch.float32),
            }
            src, spec = _save_pth_and_spec(tmp_path, 'moe_ok.pth', state_ok, moe_id)
            receipt = mod.convert_one(src, tmp_path / 'out_ok', spec)
            self.assertEqual(receipt['tensor_count'], 2)
            self.assertEqual(receipt['skipped_aliases'], 1)
            self.assertEqual(sorted(receipt['tensors']), ['moe.gate.threshold_train', 'projector.weight'])

            # 别名值不等（不同存储或不等值）
            src, spec = _save_pth_and_spec(
                tmp_path,
                'moe_mismatch.pth',
                {
                    'moe.gate.threshold_train': torch.tensor([1.0, 2.0], dtype=torch.float32),
                    'moe_block.moe.gate.threshold_train': torch.tensor([1.0, 9.0], dtype=torch.float32),
                },
                moe_id,
            )
            with self.assertRaisesRegex(ValueError, '别名'):
                mod.convert_one(src, tmp_path / 'out_bad1', spec)

            # 孤立 moe_block.moe.* 缺少规范键 moe.*
            src, spec = _save_pth_and_spec(
                tmp_path,
                'moe_orphan.pth',
                {'moe_block.moe.gate.threshold_train': torch.tensor([1.0, 2.0], dtype=torch.float32)},
                moe_id,
            )
            with self.assertRaisesRegex(ValueError, '规范键'):
                mod.convert_one(src, tmp_path / 'out_bad2', spec)

            # 非 iTransformer_Mamba_MOE 模型的共享存储别名须拒绝
            shared = torch.tensor([1.0, 2.0], dtype=torch.float32)
            src, spec = _save_pth_and_spec(
                tmp_path,
                'mamba_alias.pth',
                {'moe.gate.threshold_train': shared, 'moe_block.moe.gate.threshold_train': shared},
                'time_series:forecasting:Mamba',
            )
            with self.assertRaisesRegex(ValueError, '共享存储'):
                mod.convert_one(src, tmp_path / 'out_bad3', spec)

            # 未声明键的重叠共享存储须拒绝
            backing = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
            src, spec = _save_pth_and_spec(
                tmp_path,
                'moe_overlap.pth',
                {'a': backing[:2], 'b': backing[1:]},
                moe_id,
            )
            with self.assertRaisesRegex(ValueError, '共享存储'):
                mod.convert_one(src, tmp_path / 'out_bad4', spec)

            # 非连续视图须拒绝
            src, spec = _save_pth_and_spec(
                tmp_path,
                'noncontig.pth',
                {'a': torch.arange(6, dtype=torch.float32).reshape(2, 3).t()},
                'time_series:forecasting:Mamba',
            )
            with self.assertRaisesRegex(ValueError, '非连续'):
                mod.convert_one(src, tmp_path / 'out_bad5', spec)

            # NaN/Inf 须拒绝
            src, spec = _save_pth_and_spec(
                tmp_path,
                'nan.pth',
                {'a': torch.tensor([float('nan')], dtype=torch.float32)},
                'time_series:forecasting:Mamba',
            )
            with self.assertRaisesRegex(ValueError, '非有限'):
                mod.convert_one(src, tmp_path / 'out_bad6', spec)

            # 非 float32 dtype 须拒绝
            src, spec = _save_pth_and_spec(
                tmp_path,
                'f64.pth',
                {'a': torch.tensor([1.0], dtype=torch.float64)},
                'time_series:forecasting:Mamba',
            )
            with self.assertRaisesRegex(ValueError, '不支持的张量类型'):
                mod.convert_one(src, tmp_path / 'out_bad7', spec)


if __name__ == '__main__':
    unittest.main()
