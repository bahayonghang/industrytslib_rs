"""只用标准库核对 PyO3 分支和实测回执，不要求测试进程安装 wheel。"""

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from evidence import ROOT, inventory, issue_paths, load, save, verify


class BindingTests(unittest.TestCase):
    def test_deleting_both_binding_files_is_not_a_successful_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for source in (ROOT / 'evidence/issues').glob('*.json'):
                if source.name != '15.json':
                    save(root / 'issues' / source.name, {})
            with self.assertRaisesRegex(ValueError, r'缺少分票记录：\[15\]'):
                issue_paths(root)

    def test_archived_bindings_reject_mislabelled_sources_and_unbalanced_costs(self):
        root = ROOT / 'evidence'
        ids = set(inventory())
        index = load(root / 'issues/15.json')
        row = next(r for r in index['records'] if r['scenario'] == 'yangquan')
        native = row['performance']['native']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'issues/15.json'
            for target, field, substitute, message in (
                (row, 'client', 'sdk', '来源'),
                (row, 'branch', 'auto', '分支'),
                (index['records'][0]['performance']['build'], 'lock_sha256', row['input_sha256'], '源码或锁文件'),
                (native, 'result_sha256', row['input_sha256'], '原生摘要'),
                (native, 'reference_output_sha256', row['input_sha256'], '原生摘要'),
                (row['error'], 'exception_code', 'cancelled', '异常'),
                (row['performance']['binding_ns'], 1, row['performance']['wall_ns'][1], '调用耗时'),
            ):
                with self.subTest(field=field):
                    original = target[field]
                    target[field] = substitute
                    save(path, index)
                    target[field] = original
                    with self.assertRaisesRegex(ValueError, message):
                        verify(path, ids, frozen=root)
            rows = index['records']
            for records, message in ((rows[:-1], '分支'), (rows[:-1] + rows[:1], '重复记录')):
                save(path, dict(index, records=records))
                with self.assertRaisesRegex(ValueError, message):
                    verify(path, ids, frozen=root)

    def test_binding_costs_require_the_measurement_sources_at_the_recorded_commit(self):
        from bindings import validate_environment
        from measure import PLATFORMS

        row = load(ROOT / 'evidence/issues/15.json')['records'][0]
        env = row['performance']
        host = PLATFORMS[row['platform']]
        for substitute in (None, env['build']['source_sha256']):
            with self.subTest(substitute=substitute):
                env['measurement_sha256'] = substitute
                with self.assertRaisesRegex(ValueError, '测量脚本'):
                    validate_environment(env, host)

    def test_archived_receipts_reject_substituted_extension_exception_or_output(self):
        root = ROOT / 'evidence'
        ids = set(inventory())
        index = load(root / 'issues/15.json')
        measured = load(root / 'runs/15.json')
        row = next(r for r in index['records'] if r['scenario'] == 'synthetic' and r['task'] == 'preprocess')
        case = measured['items'][row['id']][row['branch']]
        trial = case['trials'][1]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'issues/15.json'
            save(path, index)
            for target, field, substitute, message in (
                (trial, 'extension_sha256', row['input_sha256'], '加载的扩展不同'),
                (trial, 'exception_code', 'cancelled', '各次实测'),
                (trial, 'mask_sha256', row['input_sha256'], '掩码'),
                (case, 'outputs', {'values': [0]}, '实际结果摘要'),
            ):
                with self.subTest(field=field):
                    original = target[field]
                    target[field] = substitute
                    save(Path(directory) / 'runs/15.json', measured)
                    target[field] = original
                    with self.assertRaisesRegex(ValueError, message):
                        verify(path, ids, frozen=root)

    def test_every_preprocess_trial_proves_original_and_filled_masks(self):
        from evidence import digest

        root = ROOT / 'evidence'
        reference = load(root / 'references/synthetic.json')['items']
        actual = load(root / 'runs/15.json')['items']
        for name, branches in actual.items():
            if not name.startswith('direct:preprocess:'):
                continue
            for branch, measured in branches.items():
                with self.subTest(name=name, branch=branch):
                    case = reference[name][branch]
                    before = case['inputs']['missing']
                    after = case['outputs']['missing']
                    expected = []
                    for col in case['inputs']['parameters']['columns']:
                        filled = [v and not after[col][i] for i, v in enumerate(before[col])]
                        expected.append([col, before[col], filled])
                    self.assertEqual([t['mask_sha256'] for t in measured['trials']], [digest(expected)] * 3)

    def test_sources_pair_fixed_and_seasonal_branches_without_counting_auto(self):
        from bindings import sources

        root = ROOT / 'evidence'
        cases = sources(root, set(inventory()))
        self.assertEqual(len({name for name, _, _ in cases}), 15)
        self.assertEqual(Counter(scene for _, _, scene in cases), {'synthetic': 39, 'yangquan': 38})
        self.assertEqual(
            {branch for name, branch, _ in cases if name == 'direct:preprocess:series_difference'},
            {'first', 'second', 'period_one', 'seasonal'},
        )
        ridge = 'MLTrainer:regressor:Ridge'
        self.assertNotIn((ridge, 'joblib_import', 'yangquan'), cases)
        sdk = load(root / 'issues/10.json')['records']
        for row in sdk:
            key = ridge, row['branch'], row['scenario']
            self.assertEqual(cases[key]['native']['result_sha256'], row['result_sha256'])
            self.assertEqual(cases[key]['input_sha256'], row['input_sha256'])
        reference = next(
            row
            for row in load(root / 'issues/3.json')['records']
            if row['id'] == ridge and row['scenario'] == 'synthetic'
        )
        self.assertEqual(
            cases[ridge, 'joblib_import', 'synthetic']['native']['reference_output_sha256'], reference['result_sha256']
        )

    def test_existing_sdk_commit_and_lock_do_not_attest_a_python_package(self):
        from bindings import validate_environment
        from measure import PLATFORMS

        root = ROOT / 'evidence'
        row = load(root / 'issues/10.json')['records'][0]
        env = row['performance']
        reference = load(root / 'references/synthetic.json')['environment']
        env.update(python='CPython ' + reference['python'], numpy=reference['packages']['numpy'])
        # 拼接真实的 SDK、参考环境和产物摘要，改写发行名仍无法补出当时不存在的扩展。
        build = env['build']
        build.update(package='its-python', features=['cpu'], wheel_sha256=row['result_sha256'])
        host = PLATFORMS[row['platform']]
        with self.assertRaisesRegex(ValueError, '绑定源码提交缺少'):
            validate_environment(env, host)
        for field in ('source_sha256', 'lock_sha256'):
            original = build[field]
            build[field] = row['input_sha256']
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, '源码或锁文件'):
                validate_environment(env, host)
            build[field] = original

    def test_missing_private_branches_or_relabelling_sdk_cannot_publish_bindings(self):
        root = ROOT / 'evidence'
        ids = set(inventory())
        sdk = [r for n in (4, 5, 10, 11) for r in load(root / f'issues/{n}.json')['records']]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'issues/15.json'
            partial = [r for r in sdk if r['scenario'] == 'synthetic']
            for records, message in [(partial, '分支'), (sdk, '绑定')]:
                save(path, {'schema_version': 1, 'issue': 15, 'records': records})
                with self.subTest(reason=message), self.assertRaisesRegex(ValueError, message):
                    verify(path, ids, frozen=root)
