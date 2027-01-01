"""纯标准库核验 tools/convert_cpu4_pth.py 在导入 torch 前拒绝篡改、缺失与符号链接。"""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'tools/convert_cpu4_pth.py'
RULES = ROOT / 'evidence/rules/4.0.1-cpu-4.json'


def _load_module():
    spec = importlib.util.spec_from_file_location('convert_cpu4_pth', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _TorchBlocker:
    def find_spec(self, fullname, path, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('校验白名单失败前不应导入 torch')
        return None


class ConvertCpu4PthTest(unittest.TestCase):
    def test_allowlist_has_six_expected_entries(self):
        mod = _load_module()
        allowlist = mod.load_allowlist(RULES)
        self.assertEqual(len(allowlist), 6)
        self.assertTrue(all(v['ticket'] == 23 for v in allowlist.values()))
        expected_ids = {
            'time_series:forecasting:FreqMoE',
            'time_series:forecasting:WaveForM',
            'time_series:forecasting:WaveForMSharedAdjacency',
            'time_series:forecasting:WaveMOE',
            'time_series:forecasting:MTWaveMOE',
            'time_series:forecasting:WPMixer',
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
                    with self.assertRaisesRegex(ValueError, '普通文件'):
                        mod.convert_one(missing, tmp_path / 'out', spec)
                self.assertFalse((tmp_path / 'out').exists())
        finally:
            sys.meta_path.remove(blocker)
            if saved_torch is not None:
                sys.modules['torch'] = saved_torch

    def test_allowlist_rejects_path_traversal(self):
        import json

        mod = _load_module()
        data = json.loads(RULES.read_text(encoding='utf-8'))
        case = data['tickets']['23']['references']['synthetic']['cases']['time_series:forecasting:FreqMoE']['train_401']
        for bad_ref in ('controlled:../evil.pth', 'controlled:sub/a.pth', 'controlled:sub\\a.pth'):
            bad = json.loads(json.dumps(data))
            bad['tickets']['23']['references']['synthetic']['cases']['time_series:forecasting:FreqMoE']['train_401']['object']['reference'] = bad_ref
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / 'rules.json'
                p.write_text(json.dumps(bad), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, '非法权重文件名'):
                    mod.load_allowlist(p)
        self.assertIn('object', case)


if __name__ == '__main__':
    unittest.main()
