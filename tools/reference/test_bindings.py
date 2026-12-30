"""只用标准库核对 PyO3 分支和实测回执，不要求测试进程安装 wheel。"""

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from evidence import ROOT, inventory, load, save, verify


class BindingTests(unittest.TestCase):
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
