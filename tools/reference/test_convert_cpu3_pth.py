"""纯标准库核验 tools/convert_cpu3_pth.py 在导入 torch 前拒绝篡改、缺失与符号链接。"""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'tools/convert_cpu3_pth.py'
RULES = ROOT / 'evidence/rules/4.0.1-cpu-3.json'


def _load_module():
    spec = importlib.util.spec_from_file_location('convert_cpu3_pth', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _TorchBlocker:
    def find_spec(self, fullname, path, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('校验白名单失败前不应导入 torch')
        return None


class ConvertCpu3PthTest(unittest.TestCase):
    def test_allowlist_has_nine_expected_entries(self):
        mod = _load_module()
        allowlist = mod.load_allowlist(RULES)
        self.assertEqual(len(allowlist), 9)
        t17 = [k for k, v in allowlist.items() if v['ticket'] == 17]
        t20 = [k for k, v in allowlist.items() if v['ticket'] == 20]
        self.assertEqual(len(t17), 4)
        self.assertEqual(len(t20), 5)
        self.assertTrue(any('legacy_no_qhead' in k for k in t20))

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
                from unittest.mock import patch
                with patch.object(Path, 'is_symlink', return_value=True):
                    with self.assertRaisesRegex(ValueError, '普通文件'):
                        mod.convert_one(missing, tmp_path / 'out', spec)
                self.assertFalse((tmp_path / 'out').exists())
        finally:
            sys.meta_path.remove(blocker)
            if saved_torch is not None:
                sys.modules['torch'] = saved_torch


if __name__ == '__main__':
    unittest.main()
