"""核验 tools/convert_cpu9_pth.py 在导入 torch 前拒绝篡改、缺失、多余 .pth 与符号链接/目录联接，并严格校验 7 个模型的纯 float32/零别名契约与真实冻结权重转换。"""

import ast
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'tools/convert_cpu9_pth.py'
RULES = ROOT / 'evidence/rules/4.0.1-cpu-9.json'
STDLIB = set(sys.stdlib_module_names)

EXPECTED_IDS = {
    'time_series:forecasting:FutureCVCondMambaMoEWorld',
    'time_series:forecasting:FutureCVDirectFusionWorldModel',
    'time_series:forecasting:FutureCVInvertedWorldModel',
    'time_series:forecasting:FutureCVMambaCrossAttnOnly',
    'time_series:forecasting:FutureCVPaperAlignedWorldModel',
    'time_series:forecasting:FutureCVPaperAlignedWorldModelConcatFusion',
    'time_series:forecasting:FutureCVPaperAlignedWorldModelOracleZeroed',
}

EXPECTED_FROZEN_TENSOR_COUNTS = {
    'time_series:forecasting:FutureCVCondMambaMoEWorld': 124,
    'time_series:forecasting:FutureCVDirectFusionWorldModel': 55,
    'time_series:forecasting:FutureCVInvertedWorldModel': 36,
    'time_series:forecasting:FutureCVMambaCrossAttnOnly': 122,
    'time_series:forecasting:FutureCVPaperAlignedWorldModel': 120,
    'time_series:forecasting:FutureCVPaperAlignedWorldModelConcatFusion': 120,
    'time_series:forecasting:FutureCVPaperAlignedWorldModelOracleZeroed': 120,
}


def _load_module():
    spec = importlib.util.spec_from_file_location('convert_cpu9_pth', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _TorchBlocker:
    def find_spec(self, fullname, path, target=None):
        if (
            fullname == 'torch'
            or fullname.startswith('torch.')
            or fullname == 'safetensors'
            or fullname.startswith('safetensors.')
        ):
            raise AssertionError('校验白名单失败前不应导入 torch 或 safetensors')
        return None


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        import safetensors.torch  # noqa: F401
        return True
    except ImportError:
        return False


def _find_frozen_private_dir() -> Path | None:
    candidates: list[Path] = []
    env_dir = os.environ.get('ITS_CPU9_PRIVATE_DIR')
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(ROOT.parent / 'industrytslib_rs-refstore' / 'main' / 'cpu-9' / 'frozen01-a-private')
    for exe in (Path(os.path.abspath(sys.executable)), Path(sys.executable).resolve()):
        if len(exe.parents) >= 3:
            candidates.append(exe.parents[2] / 'cpu-9' / 'frozen01-a-private')
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _save_pth_and_spec(tmp_path: Path, filename: str, state: dict, model_id: str) -> tuple[Path, dict]:
    import torch

    src = tmp_path / filename
    torch.save(state, src)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    spec = {
        'ticket': 26,
        'id': model_id,
        'branch': 'train_401',
        'task': 'long_term_forecast',
        'purpose': 'weights',
        'sha256': sha,
        'reference': f'controlled:{filename}',
    }
    return src, spec


def _assert_sanitized_text(testcase: unittest.TestCase, text: str, *forbidden_roots: Path) -> None:
    testcase.assertNotIn('/', text)
    testcase.assertNotIn('\\', text)
    testcase.assertIsNone(re.search(r'[A-Za-z]:[\\/]', text))
    for root in forbidden_roots:
        testcase.assertNotIn(str(root), text)


class ConvertCpu9PthTest(unittest.TestCase):
    def test_top_level_imports_are_stdlib_only(self):
        tree = ast.parse(SCRIPT.read_text(encoding='utf-8'))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split('.')[0], STDLIB)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                self.assertIn(node.module.split('.')[0], STDLIB)

    def test_allowlist_has_seven_expected_entries(self):
        mod = _load_module()
        allowlist = mod.load_allowlist(RULES)
        self.assertEqual(len(allowlist), 7)
        self.assertTrue(all(v['ticket'] == 26 for v in allowlist.values()))
        self.assertTrue(all(v['branch'] == 'train_401' for v in allowlist.values()))
        self.assertTrue(all(v['task'] == 'long_term_forecast' for v in allowlist.values()))
        self.assertEqual({v['id'] for v in allowlist.values()}, EXPECTED_IDS)

    def test_rejects_tampered_missing_symlink_junction_and_bad_output_before_importing_torch(self):
        mod = _load_module()
        allowlist = mod.load_allowlist(RULES)
        name, spec = next(iter(sorted(allowlist.items())))
        blocker = _TorchBlocker()
        saved_torch = sys.modules.pop('torch', None)
        saved_st = sys.modules.pop('safetensors', None)
        sys.meta_path.insert(0, blocker)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                missing = tmp_path / name
                with self.assertRaisesRegex(ValueError, '普通文件') as cm:
                    mod.convert_one(missing, tmp_path / 'out', spec)
                _assert_sanitized_text(self, str(cm.exception), tmp_path, Path.home())

                missing.write_bytes(b'tampered-bytes')
                with self.assertRaisesRegex(ValueError, 'SHA-256 不匹配') as cm:
                    mod.convert_one(missing, tmp_path / 'out', spec)
                _assert_sanitized_text(self, str(cm.exception), tmp_path, Path.home())

                with patch.object(Path, 'is_symlink', return_value=True):
                    with self.assertRaisesRegex(ValueError, '符号链接') as cm:
                        mod.convert_one(missing, tmp_path / 'out', spec)
                _assert_sanitized_text(self, str(cm.exception), tmp_path, Path.home())

                if hasattr(Path, 'is_junction'):
                    with patch.object(Path, 'is_junction', return_value=True):
                        with self.assertRaisesRegex(ValueError, '目录联接') as cm:
                            mod.convert_one(missing, tmp_path / 'out', spec)
                    _assert_sanitized_text(self, str(cm.exception), tmp_path, Path.home())

                # 上级目录为符号链接时脱敏报错，不泄露上级目录名/用户名。
                parent_name = tmp_path.parent.name
                orig_is_symlink = Path.is_symlink

                def _parent_symlink(self_p):
                    if self_p == tmp_path.parent:
                        return True
                    return orig_is_symlink(self_p)

                with patch.object(Path, 'is_symlink', _parent_symlink):
                    with self.assertRaisesRegex(ValueError, '上级目录') as cm:
                        mod._check_no_symlink_components(missing, is_input=True)
                _assert_sanitized_text(self, str(cm.exception), tmp_path, Path.home())
                if parent_name:
                    self.assertNotIn(parent_name, str(cm.exception))

                # 即使输入哈希通过，若输出目标已存在或为目录联接/符号链接，也在 import torch 前拒绝。
                valid_bytes = b'stub-before-torch'
                valid_spec = {**spec, 'sha256': hashlib.sha256(valid_bytes).hexdigest()}
                missing.write_bytes(valid_bytes)
                existing_out = tmp_path / 'existing_dir'
                existing_out.mkdir()
                (existing_out / f'{missing.stem}.safetensors').write_bytes(b'keep')
                with self.assertRaisesRegex(ValueError, '拒绝覆盖'):
                    mod.convert_one(missing, existing_out, valid_spec)
                self.assertEqual((existing_out / f'{missing.stem}.safetensors').read_bytes(), b'keep')

                bad_id_spec = {**valid_spec, 'id': 'time_series:forecasting:UnknownModel'}
                with self.assertRaisesRegex(ValueError, '未登记的模型 ID'):
                    mod.convert_one(missing, tmp_path / 'out_bad_id', bad_id_spec)

                dst_file = tmp_path / 'dst_is_file'
                dst_file.write_bytes(b'not-a-dir')
                with self.assertRaisesRegex(ValueError, '输出路径不是目录'):
                    mod.convert_one(missing, dst_file, valid_spec)

                orig_is_symlink = Path.is_symlink

                def _dst_symlink(self_p):
                    if self_p.name == 'out_link_dir':
                        return True
                    return orig_is_symlink(self_p)

                with patch.object(Path, 'is_symlink', _dst_symlink):
                    with self.assertRaisesRegex(ValueError, '符号链接'):
                        mod.convert_one(missing, tmp_path / 'out_link_dir', valid_spec)

                self.assertFalse((tmp_path / 'out').exists())
                self.assertFalse((tmp_path / 'out_bad_id').exists())
                self.assertFalse((tmp_path / 'out_link_dir').exists())
        finally:
            sys.meta_path.remove(blocker)
            if saved_torch is not None:
                sys.modules['torch'] = saved_torch
            if saved_st is not None:
                sys.modules['safetensors'] = saved_st

    def test_rejects_existing_target_dangling_symlink_and_extra_pth(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            target = tmp_path / 'existing.safetensors'
            target.write_bytes(b'keep-me')
            with self.assertRaisesRegex(ValueError, '拒绝覆盖') as cm:
                mod._write_exclusive(target, b'new-bytes')
            _assert_sanitized_text(self, str(cm.exception), tmp_path, Path.home())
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
                ['convert_cpu9_pth.py', '--rules', str(RULES), '--input-dir', str(in_dir), '--output-dir', str(out_dir)],
            ):
                with self.assertRaisesRegex(ValueError, '未登记的 .pth'):
                    mod.main()
            self.assertFalse(out_dir.exists())

            # 大写后缀 .PTH 同样被视为未登记的 .pth 并拒绝。
            (in_dir / 'rogue.pth').unlink()
            (in_dir / 'ROGUE.PTH').write_bytes(b'x')
            with patch.object(
                sys,
                'argv',
                ['convert_cpu9_pth.py', '--rules', str(RULES), '--input-dir', str(in_dir), '--output-dir', str(out_dir)],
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
                    'convert_cpu9_pth.py',
                    '--rules',
                    str(RULES),
                    '--input-dir',
                    str(in_dir),
                    '--output-dir',
                    str(existing_out),
                ],
            ):
                with self.assertRaisesRegex(FileExistsError, '拒绝覆盖') as cm:
                    mod.main()
            _assert_sanitized_text(self, str(cm.exception), tmp_path, Path.home())

            # 输入目录不存在须拒绝。
            with patch.object(
                sys,
                'argv',
                [
                    'convert_cpu9_pth.py',
                    '--rules',
                    str(RULES),
                    '--input-dir',
                    str(tmp_path / 'missing_in'),
                    '--output-dir',
                    str(tmp_path / 'out_missing_in'),
                ],
            ):
                with self.assertRaisesRegex(FileNotFoundError, '输入目录不存在'):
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
            saved_st = sys.modules.pop('safetensors', None)
            sys.meta_path.insert(0, blocker)
            try:
                with patch.object(
                    sys,
                    'argv',
                    ['convert_cpu9_pth.py', '--rules', str(RULES), '--input-dir', str(in2), '--output-dir', str(out2)],
                ):
                    with self.assertRaisesRegex(ValueError, 'SHA-256 不匹配'):
                        mod.main()
                self.assertFalse(out2.exists())
            finally:
                sys.meta_path.remove(blocker)
                if saved_torch is not None:
                    sys.modules['torch'] = saved_torch
                if saved_st is not None:
                    sys.modules['safetensors'] = saved_st

            # 相对路径也会先 abspath 锚定后检查上级符号链接组件。
            seen_names = []
            orig_is_symlink = Path.is_symlink

            def _track_symlink(self_p):
                seen_names.append(self_p.name)
                return orig_is_symlink(self_p)

            with patch.object(Path, 'is_symlink', _track_symlink):
                mod._check_no_symlink_components(Path('relative_file.pth'), is_input=True)
            self.assertGreater(len(seen_names), 1)

    def test_two_pass_main_verifies_all_seven_before_importing_torch(self):
        """前 6 份通过 SHA-256 白名单但第 7 份缺失/篡改/符号链接/目录联接时，绝不得触发 import torch。"""
        mod = _load_module()
        rules_data = json.loads(RULES.read_text(encoding='utf-8'))
        cases = rules_data['tickets']['26']['references']['synthetic']['cases']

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
            self.assertEqual(len(ordered_entries), 7)

            # 前 6 份写入与规则表 SHA-256 严格一致的内容，第 7 份留作失败触发点。
            for idx, (fname, entry) in enumerate(ordered_entries):
                payload = f'valid-stub-{idx}'.encode('utf-8')
                entry['object']['sha256'] = hashlib.sha256(payload).hexdigest()
                if idx < 6:
                    (in_dir / fname).write_bytes(payload)

            rules_path = tmp_path / 'rules.json'
            rules_path.write_text(json.dumps(rules_data), encoding='utf-8')
            last_name = ordered_entries[6][0]

            blocker = _TorchBlocker()
            saved_torch = sys.modules.pop('torch', None)
            saved_st = sys.modules.pop('safetensors', None)
            sys.meta_path.insert(0, blocker)
            try:
                # 1) 第 7 份缺失 -> FileNotFoundError 且未导入 torch。
                out_missing = tmp_path / 'out_missing'
                with patch.object(
                    sys,
                    'argv',
                    [
                        'convert_cpu9_pth.py',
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

                # 2) 第 7 份篡改 -> ValueError 且未导入 torch。
                (in_dir / last_name).write_bytes(b'tampered-last-file')
                out_tampered = tmp_path / 'out_tampered'
                with patch.object(
                    sys,
                    'argv',
                    [
                        'convert_cpu9_pth.py',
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

                # 3) 第 7 份为符号链接 -> ValueError 且未导入 torch。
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
                        'convert_cpu9_pth.py',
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

                # 4) 第 7 份为目录联接 -> ValueError 且未导入 torch。
                if hasattr(Path, 'is_junction'):
                    orig_is_junction = Path.is_junction

                    def _only_last_junction(self_p):
                        if self_p.name == last_name:
                            return True
                        return orig_is_junction(self_p)

                    out_junc = tmp_path / 'out_junc'
                    with patch.object(Path, 'is_junction', _only_last_junction), patch.object(
                        sys,
                        'argv',
                        [
                            'convert_cpu9_pth.py',
                            '--rules',
                            str(rules_path),
                            '--input-dir',
                            str(in_dir),
                            '--output-dir',
                            str(out_junc),
                        ],
                    ):
                        with self.assertRaisesRegex(ValueError, '目录联接'):
                            mod.main()
                    self.assertFalse(out_junc.exists())
            finally:
                sys.meta_path.remove(blocker)
                if saved_torch is not None:
                    sys.modules['torch'] = saved_torch
                if saved_st is not None:
                    sys.modules['safetensors'] = saved_st

    def test_allowlist_rejects_bad_version_traversal_duplicate_count_and_bad_sha256(self):
        mod = _load_module()
        data = json.loads(RULES.read_text(encoding='utf-8'))
        sample_id = 'time_series:forecasting:FutureCVCondMambaMoEWorld'
        other_id = 'time_series:forecasting:FutureCVDirectFusionWorldModel'

        bad_ver = json.loads(json.dumps(data))
        bad_ver['version'] = '4.0.1-cpu-8'
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rules.json'
            p.write_text(json.dumps(bad_ver), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '规则表版本'):
                mod.load_allowlist(p)

        for bad_ref in ('controlled:../evil.pth', 'controlled:sub/a.pth', 'controlled:sub\\a.pth'):
            bad = json.loads(json.dumps(data))
            bad['tickets']['26']['references']['synthetic']['cases'][sample_id]['train_401']['object']['reference'] = bad_ref
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / 'rules.json'
                p.write_text(json.dumps(bad), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, '非法权重文件名'):
                    mod.load_allowlist(p)

        bad_prefix = json.loads(json.dumps(data))
        bad_prefix['tickets']['26']['references']['synthetic']['cases'][sample_id]['train_401']['object']['reference'] = 'plain.pth'
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rules.json'
            p.write_text(json.dumps(bad_prefix), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '非法权重引用'):
                mod.load_allowlist(p)

        bad_sha = json.loads(json.dumps(data))
        bad_sha['tickets']['26']['references']['synthetic']['cases'][sample_id]['train_401']['object']['sha256'] = 'a' * 64 + '\n'
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rules.json'
            p.write_text(json.dumps(bad_sha), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '非法权重摘要'):
                mod.load_allowlist(p)

        dup = json.loads(json.dumps(data))
        other_ref = dup['tickets']['26']['references']['synthetic']['cases'][other_id]['train_401']['object']['reference']
        dup['tickets']['26']['references']['synthetic']['cases'][sample_id]['train_401']['object']['reference'] = other_ref
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rules.json'
            p.write_text(json.dumps(dup), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '重复登记'):
                mod.load_allowlist(p)

        short = json.loads(json.dumps(data))
        del short['tickets']['26']['references']['synthetic']['cases'][sample_id]['train_401']['object']
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rules.json'
            p.write_text(json.dumps(short), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '期望 7 份'):
                mod.load_allowlist(p)

        swapped = json.loads(json.dumps(data))
        swapped_cases = swapped['tickets']['26']['references']['synthetic']['cases']
        swapped_cases['time_series:forecasting:UnexpectedModel'] = swapped_cases.pop(sample_id)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rules.json'
            p.write_text(json.dumps(swapped), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '登记模型集合与 4.0.1-cpu-9 不符'):
                mod.load_allowlist(p)

    @unittest.skipUnless(
        sys.platform == 'win32' and hasattr(Path, 'is_junction'),
        'requires Windows NTFS directory junction support',
    )
    def test_rejects_real_windows_junction_before_importing_torch(self):
        import _winapi

        mod = _load_module()
        blocker = _TorchBlocker()
        saved_torch = sys.modules.pop('torch', None)
        saved_st = sys.modules.pop('safetensors', None)
        sys.meta_path.insert(0, blocker)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                real_in = tmp_path / 'real_in'
                real_out_parent = tmp_path / 'real_out_parent'
                real_in.mkdir()
                real_out_parent.mkdir()
                junc_in = tmp_path / 'junc_in'
                junc_out_parent = tmp_path / 'junc_out_parent'
                _winapi.CreateJunction(str(real_in), str(junc_in))
                _winapi.CreateJunction(str(real_out_parent), str(junc_out_parent))
                try:
                    with patch.object(
                        sys,
                        'argv',
                        [
                            'convert_cpu9_pth.py',
                            '--rules',
                            str(RULES),
                            '--input-dir',
                            str(junc_in),
                            '--output-dir',
                            str(tmp_path / 'out1'),
                        ],
                    ):
                        with self.assertRaisesRegex(ValueError, '目录联接') as cm:
                            mod.main()
                    _assert_sanitized_text(self, str(cm.exception), tmp_path, Path.home())

                    with patch.object(
                        sys,
                        'argv',
                        [
                            'convert_cpu9_pth.py',
                            '--rules',
                            str(RULES),
                            '--input-dir',
                            str(real_in),
                            '--output-dir',
                            str(junc_out_parent),
                        ],
                    ):
                        with self.assertRaisesRegex(ValueError, '目录联接') as cm:
                            mod.main()
                    _assert_sanitized_text(self, str(cm.exception), tmp_path, Path.home())

                    with patch.object(
                        sys,
                        'argv',
                        [
                            'convert_cpu9_pth.py',
                            '--rules',
                            str(RULES),
                            '--input-dir',
                            str(real_in),
                            '--output-dir',
                            str(junc_out_parent / 'nested_out'),
                        ],
                    ):
                        with self.assertRaisesRegex(ValueError, '上级目录') as cm:
                            mod.main()
                    _assert_sanitized_text(self, str(cm.exception), tmp_path, Path.home())
                    self.assertFalse((real_out_parent / 'nested_out').exists())
                finally:
                    if os.path.lexists(junc_in):
                        os.rmdir(junc_in)
                    if os.path.lexists(junc_out_parent):
                        os.rmdir(junc_out_parent)
        finally:
            sys.meta_path.remove(blocker)
            if saved_torch is not None:
                sys.modules['torch'] = saved_torch
            if saved_st is not None:
                sys.modules['safetensors'] = saved_st

    @unittest.skipUnless(_has_torch(), 'requires torch and safetensors in fixed reference env')
    def test_strict_float32_and_zero_alias_negative_checks(self):
        import torch

        mod = _load_module()
        cond_id = 'time_series:forecasting:FutureCVCondMambaMoEWorld'
        df_id = 'time_series:forecasting:FutureCVDirectFusionWorldModel'
        pa_id = 'time_series:forecasting:FutureCVPaperAlignedWorldModel'
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1) 任何共享存储别名（含 cpu-8 式别名键、任意两键共享、重叠切片、零长同址视图）均须拒绝。
            shared = torch.tensor([1.0, 2.0], dtype=torch.float32)
            backing = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
            zero_view = backing[:0]
            alias_cases = [
                (
                    'cond_proj_alias',
                    cond_id,
                    {'projection.weight': shared, 'output_proj.projection.weight': shared},
                ),
                (
                    'cond_moe_alias',
                    cond_id,
                    {'moe.gate.weight': shared, 'moe_block.moe.gate.weight': shared},
                ),
                (
                    'pa_shared',
                    pa_id,
                    {'blocks.0.moe.gate.weight': shared, 'blocks.1.moe.gate.weight': shared},
                ),
                (
                    'overlap_slice',
                    df_id,
                    {'a': backing[:2], 'b': backing[1:]},
                ),
                (
                    'zero_len_same_span',
                    df_id,
                    {'a': zero_view, 'b': zero_view},
                ),
            ]
            for tag, mid, state in alias_cases:
                src, spec = _save_pth_and_spec(tmp_path, f'{tag}.pth', state, mid)
                with self.assertRaisesRegex(ValueError, '共享存储'):
                    mod.convert_one(src, tmp_path / f'bad_{tag}', spec)

            # 2) 最窄白名单仅允许有限连续 CPU float32；所有 int64（含 ood_head.support_count 与 num_batches_tracked）
            #    以及其他非法类型/视图/结构均须拒绝。
            neg_cases = [
                ('noncontig', df_id, {'a': torch.arange(6, dtype=torch.float32).reshape(2, 3).t()}, '非连续'),
                ('nan', df_id, {'a': torch.tensor([float('nan')], dtype=torch.float32)}, '非有限'),
                ('pos_inf', df_id, {'a': torch.tensor([float('inf')], dtype=torch.float32)}, '非有限'),
                ('neg_inf', df_id, {'a': torch.tensor([float('-inf')], dtype=torch.float32)}, '非有限'),
                ('f64', df_id, {'a': torch.tensor([1.0], dtype=torch.float64)}, '不支持的张量类型'),
                ('f16', df_id, {'a': torch.tensor([1.0], dtype=torch.float16)}, '不支持的张量类型'),
                ('i32', df_id, {'a': torch.tensor([1], dtype=torch.int32)}, '不支持的张量类型'),
                ('bool_t', df_id, {'a': torch.tensor([True], dtype=torch.bool)}, '不支持的张量类型'),
                ('c64', df_id, {'a': torch.tensor([1.0 + 2.0j], dtype=torch.complex64)}, '不支持的张量类型'),
                ('cond_ood_i64', cond_id, {'ood_head.support_count': torch.tensor([0], dtype=torch.int64)}, '不支持的张量类型'),
                ('cond_nbt_i64', cond_id, {'norm.num_batches_tracked': torch.tensor(0, dtype=torch.int64)}, '不支持的张量类型'),
                ('pa_nbt_i64', pa_id, {'norm.num_batches_tracked': torch.tensor(0, dtype=torch.int64)}, '不支持的张量类型'),
                ('empty_dict', df_id, {}, '非空字典'),
                ('non_tensor', df_id, {'a': 123}, '非张量'),
                ('non_str_key', df_id, {1: torch.tensor([1.0], dtype=torch.float32)}, '非字符串键'),
                ('empty_key', df_id, {'': torch.tensor([1.0], dtype=torch.float32)}, '空键'),
            ]
            for tag, mid, st, pat in neg_cases:
                src, spec = _save_pth_and_spec(tmp_path, f'{tag}.pth', st, mid)
                with self.assertRaisesRegex(ValueError, pat):
                    mod.convert_one(src, tmp_path / f'bad_{tag}', spec)

    @unittest.skipUnless(_has_torch(), 'requires torch and safetensors in fixed reference env')
    def test_end_to_end_main_and_manifest_validation_synthetic(self):
        import torch
        from safetensors.torch import load_file as safetensors_load

        mod = _load_module()
        rules_data = json.loads(RULES.read_text(encoding='utf-8'))
        cases = rules_data['tickets']['26']['references']['synthetic']['cases']

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / 'in'
            out_dir = tmp_path / 'out'
            in_dir.mkdir()

            for idx, (_model_id, branches) in enumerate(sorted(cases.items())):
                entry = branches['train_401']
                filename = entry['object']['reference'].removeprefix('controlled:')
                state = {
                    'w': torch.tensor([[float(idx) + 1.0, 2.0]], dtype=torch.float32),
                    'b': torch.tensor([0.5], dtype=torch.float32),
                }
                pth = in_dir / filename
                torch.save(state, pth)
                entry['object']['sha256'] = hashlib.sha256(pth.read_bytes()).hexdigest()

            rules_path = tmp_path / 'rules.json'
            rules_path.write_text(json.dumps(rules_data), encoding='utf-8')

            with patch.object(
                sys,
                'argv',
                [
                    'convert_cpu9_pth.py',
                    '--rules',
                    str(rules_path),
                    '--input-dir',
                    str(in_dir),
                    '--output-dir',
                    str(out_dir),
                ],
            ):
                mod.main()

            manifest_path = out_dir / 'cpu9-conversion.json'
            self.assertTrue(manifest_path.is_file())
            manifest_text = manifest_path.read_text(encoding='utf-8')
            _assert_sanitized_text(self, manifest_text, tmp_path, Path.home())
            manifest = json.loads(manifest_text)
            self.assertEqual(manifest['schema_version'], 1)
            self.assertEqual(manifest['rule_version'], '4.0.1-cpu-9')
            self.assertEqual(manifest['tickets'], [26])
            self.assertEqual(manifest['converted_count'], 7)
            self.assertEqual(len(manifest['files']), 7)
            self.assertEqual({f['id'] for f in manifest['files']}, EXPECTED_IDS)

            for item in manifest['files']:
                self.assertEqual(item['skipped_aliases'], 0)
                self.assertEqual(Path(item['file']).name, item['file'])
                st_path = out_dir / item['file']
                self.assertTrue(st_path.is_file())
                self.assertEqual(hashlib.sha256(st_path.read_bytes()).hexdigest(), item['safetensors_sha256'])
                loaded = safetensors_load(str(st_path))
                self.assertEqual(len(loaded), item['tensor_count'])
                self.assertEqual(set(loaded.keys()), set(item['tensors'].keys()))
                for key, tensor in loaded.items():
                    self.assertEqual(tensor.dtype, torch.float32)
                    self.assertTrue(bool(torch.isfinite(tensor).all().item()))
                    self.assertEqual(item['tensors'][key], {'dtype': 'float32', 'shape': list(tensor.shape)})

            # 再次运行到同一输出目录须拒绝覆盖。
            with patch.object(
                sys,
                'argv',
                [
                    'convert_cpu9_pth.py',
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

    @unittest.skipUnless(
        _has_torch() and _find_frozen_private_dir() is not None,
        'requires torch/safetensors and read-only cpu-9 frozen checkpoints',
    )
    def test_real_frozen_cpu9_checkpoints_conversion(self):
        """对受控只读目录中的 7 份真实冻结 .pth 执行端到端转换并逐张量核对键、形状、类型、有限值与摘要。"""
        import torch
        from safetensors.torch import load_file as safetensors_load

        mod = _load_module()
        frozen_dir = _find_frozen_private_dir()
        self.assertIsNotNone(frozen_dir)
        allowlist = mod.load_allowlist(RULES)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / 'cpu9_converted'
            with patch.object(
                sys,
                'argv',
                [
                    'convert_cpu9_pth.py',
                    '--rules',
                    str(RULES),
                    '--input-dir',
                    str(frozen_dir),
                    '--output-dir',
                    str(out_dir),
                ],
            ):
                mod.main()

            manifest_path = out_dir / 'cpu9-conversion.json'
            self.assertTrue(manifest_path.is_file())
            manifest_text = manifest_path.read_text(encoding='utf-8')
            _assert_sanitized_text(self, manifest_text, tmp_path, frozen_dir, Path.home())

            manifest = json.loads(manifest_text)
            self.assertEqual(manifest['schema_version'], 1)
            self.assertEqual(manifest['rule_version'], '4.0.1-cpu-9')
            self.assertEqual(manifest['tickets'], [26])
            self.assertEqual(manifest['converted_count'], 7)
            self.assertEqual(len(manifest['files']), 7)
            self.assertEqual({f['id'] for f in manifest['files']}, EXPECTED_IDS)

            for item in manifest['files']:
                model_id = item['id']
                src_name = item['source_reference'].removeprefix('controlled:')
                self.assertIn(src_name, allowlist)
                self.assertEqual(item['ticket'], 26)
                self.assertEqual(item['branch'], 'train_401')
                self.assertEqual(item['task'], 'long_term_forecast')
                self.assertEqual(item['skipped_aliases'], 0)
                self.assertEqual(item['source_sha256'], allowlist[src_name]['sha256'])
                self.assertEqual(item['tensor_count'], EXPECTED_FROZEN_TENSOR_COUNTS[model_id])

                st_path = out_dir / item['file']
                self.assertTrue(st_path.is_file())
                st_bytes = st_path.read_bytes()
                self.assertEqual(hashlib.sha256(st_bytes).hexdigest(), item['safetensors_sha256'])

                loaded = safetensors_load(str(st_path))
                orig = torch.load(
                    io.BytesIO((frozen_dir / src_name).read_bytes()),
                    map_location='cpu',
                    weights_only=True,
                )
                self.assertEqual(len(loaded), item['tensor_count'])
                self.assertEqual(set(loaded.keys()), set(orig.keys()))
                self.assertEqual(set(loaded.keys()), set(item['tensors'].keys()))
                for key, tensor in loaded.items():
                    self.assertEqual(tensor.dtype, torch.float32)
                    self.assertEqual(list(tensor.shape), list(orig[key].shape))
                    self.assertTrue(bool(torch.isfinite(tensor).all().item()))
                    self.assertTrue(bool(torch.equal(tensor, orig[key])))
                    self.assertEqual(
                        item['tensors'][key],
                        {'dtype': 'float32', 'shape': list(tensor.shape)},
                    )

            # 同目录二次运行须拒绝覆盖。
            with patch.object(
                sys,
                'argv',
                [
                    'convert_cpu9_pth.py',
                    '--rules',
                    str(RULES),
                    '--input-dir',
                    str(frozen_dir),
                    '--output-dir',
                    str(out_dir),
                ],
            ):
                with self.assertRaisesRegex(FileExistsError, '拒绝覆盖'):
                    mod.main()


if __name__ == '__main__':
    unittest.main()
