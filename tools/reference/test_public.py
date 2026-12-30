"""这组检查仅用标准库和可再分发参考，不加载 Python 上游。"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evidence import ROOT, compare, digest, inventory, load, save, verify, verify_freeze, verify_model


class ReleasedPackageTests(unittest.TestCase):
    def test_complete_public_and_controlled_records(self):
        root = ROOT / 'evidence'
        ids = set(inventory())
        self.assertEqual(verify(root / 'issues/2.json', ids), (8, 0))
        self.assertEqual(verify(root / 'issues/3.json', ids), (40, 40))
        verify_freeze(root)
        reports = [load(root / 'references' / f'catalog-{profile}.json')['report']
                   for profile in ('core', 'optional')]
        for report in reports:
            for profile in report['profiles']:
                rows = profile['items']
                self.assertEqual(len(rows), len(ids))
                self.assertEqual({row['id'] for row in rows}, ids)
                self.assertIn('optimization:solver:MOEA/D', ids)
                for row in rows:
                    if row['status'].endswith('_failed') or row['status'] == 'unregistered':
                        self.assertTrue(row['differences'], row['id'])

    def test_publication_requires_the_archived_release_pair_and_three_complete_runs(self):
        root = ROOT / 'evidence'
        ids = set(inventory())
        self.assertEqual(verify(root / 'issues/12.json', ids), (1, 0))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'issues/12.json'
            runs = Path(folder) / 'runs/12.json'
            for field, change in [
                ('approval', lambda r: r.update(approval='self')),
                ('consumer', lambda r: r['performance']['build'].update(consumer='tests/selection.rs')),
                ('profile', lambda r: r['performance']['build'].update(profile='debug')),
                ('verifier', lambda r: r['performance']['build'].update(verifier_sha256='0' * 64)),
                ('scope', lambda r: r['performance'].update(memory_scope='process_tree')),
                ('trials', lambda r: r['performance']['peak_bytes'].pop()),
                ('source', lambda r: r['performance']['build'].update(source_sha256='0' * 64)),
            ]:
                index = load(root / 'issues/12.json')
                row, = index['records']
                change(row)
                # 即使重算外层摘要，也不能改写实际构建或替维护者签字。
                pack = load(root / 'runs/12.json')
                outputs = pack['items']['model-publication']['publication']['outputs']
                outputs['performance_sha256'] = digest(row['performance'])
                row['result_sha256'] = digest(outputs)
                save(runs, pack)
                save(path, index)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    verify(path, ids, frozen=root)

    def test_shadow_rejects_a_worktree_link_before_opening_controlled_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkout = root / 'checkout'
            (checkout / '.git').mkdir(parents=True)
            cache = root / 'cache'
            cache.mkdir()
            link = checkout / 'target'
            if os.name == 'nt':
                subprocess.run(['cmd', '/d', '/c', 'mklink', '/J', link, cache],
                               check=True, stdout=subprocess.PIPE)
            else:
                link.symlink_to(cache, target_is_directory=True)
            result = subprocess.run(
                [sys.executable, '-B', '-S', ROOT / 'tools/reference/publication_shadow.py',
                 '--data', root / 'unread', '--output', link / 'private.json'],
                capture_output=True, encoding='utf-8', env={**os.environ, 'PYTHONUTF8': '1'})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('受控结果必须与 Git 工作树和公开目录隔离', result.stderr)
            self.assertEqual(list(cache.iterdir()), [])

    def test_publication_peak_scope_follows_the_recorded_platform(self):
        root = ROOT / 'evidence'
        ids = set(inventory())
        index = load(root / 'issues/12.json')
        row, = index['records']
        perf = row['performance']
        pack = load(root / 'runs/12.json')
        outputs = pack['items']['model-publication']['publication']['outputs']
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'issues/12.json'

            def check(scope):
                perf['memory_scope'] = scope
                outputs['performance_sha256'] = digest(perf)
                row['result_sha256'] = digest(outputs)
                save(Path(folder) / 'runs/12.json', pack)
                save(path, index)
                return verify(path, ids, frozen=root)

            parent = 'test_parent_process'
            maximum = 'max_single_process_rss_including_waited_descendants'
            for platform, target, memory, valid, wrong in (
                ('linux-x86_64', 'x86_64-unknown-linux-gnu', 'wait4_maxrss', maximum, parent),
                ('win32-AMD64', 'x86_64-pc-windows-msvc', 'PeakWorkingSetSize', parent, maximum),
            ):
                row['platform'] = platform
                perf['build']['target'] = target
                perf['memory'] = memory
                with self.subTest(platform=platform, scope=wrong), self.assertRaisesRegex(ValueError, '计量范围'):
                    check(wrong)
                with self.subTest(platform=platform, scope=valid):
                    self.assertEqual(check(valid), (1, 0))

    def test_public_example_with_no_python_upstream(self):
        pack = load(ROOT / 'evidence/references/synthetic.json')['items']
        forward = pack['direct:preprocess:impute_forward_fill']['limited']
        source = forward['inputs']['values']['signal']
        filled = forward['outputs']['values']['signal']
        self.assertEqual(filled[:2], [None, None])
        self.assertEqual(filled[18:21], [source[17], source[17], None])
        self.assertTrue(forward['outputs']['missing']['signal'][20])
        ridge = pack['MLTrainer:regressor:Ridge']['rank_deficient']
        out = ridge['outputs']
        for row, forecast in zip(out['design'], out['prediction'], strict=True):
            for coef, intercept, y in zip(out['coefficients'], out['intercept'], forecast, strict=True):
                prediction = intercept + sum(x * w for x, w in zip(row, coef, strict=True))
                self.assertAlmostEqual(prediction, y, places=12)

    def test_swapping_source_labels_cannot_be_resealed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'package'
            shutil.copytree(ROOT / 'evidence', root)
            index = load(root / 'issues/3.json')
            for record in index['records']:
                record['scenario'] = 'yangquan' if record['scenario'] == 'synthetic' else 'synthetic'
            save(root / 'issues/3.json', index)
            manifest = load(root / 'freeze.json')
            manifest['files']['issues/3.json'] = digest(index)
            save(root / 'freeze.json', manifest)
            with self.assertRaisesRegex(ValueError, '场景'):
                verify_freeze(root)

    def test_controlled_output_cannot_inherit_missing_bindings_from_the_public_case(self):
        from samples import CHANNEL, SOURCES
        # 仅在临时副本中给合成数据附加受控场景元数据，模拟新增的私有输出。
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'package'
            shutil.copytree(ROOT / 'evidence', root)
            path = root / 'issues/3.json'
            index = load(path)
            pack = load(root / 'references/synthetic.json')
            pack['source'] = dict(files=SOURCES, first_line=2, length=64, channel=CHANNEL,
                                  unit='degC', quality_used=False)
            outputs = pack['items']['MLTrainer:regressor:Ridge']['rank_deficient']['outputs']
            del outputs['joblib_sha256']
            outputs['unbound'] = 1.0
            save(Path(directory) / 'yangquan.json', pack)
            checksum = digest(pack)
            for record in index['records']:
                if record['scenario'] == 'yangquan':
                    case = pack['items'][record['id']][record['branch']]
                    record.update(reference_sha256=checksum, input_sha256=digest(case['inputs']),
                                  result_sha256=digest(case['outputs']))
            save(path, index)
            manifest = load(root / 'freeze.json')
            manifest['files']['issues/3.json'] = digest(index)
            save(root / 'freeze.json', manifest)
            verify_freeze(root)
            with self.assertRaisesRegex(ValueError, '输出未绑定'):
                verify(path, set(inventory()), Path(directory))

    def test_model_bytes_are_checked_without_unpickling(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for missing in (True, False):
                if not missing:
                    (root / 'synthetic.joblib').write_bytes(b'damaged')
                with self.assertRaisesRegex(ValueError, 'joblib'):
                    verify_model(ROOT / 'evidence', root)

    def test_untrusted_joblib_is_rejected_before_loading_or_creating_a_package(self):
        from ridge_import import convert
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            private, output = root / 'private', root / 'out'
            private.mkdir()
            (private / 'synthetic.joblib').write_bytes(b'not the frozen model')
            with self.assertRaisesRegex(ValueError, 'joblib.*摘要'):
                convert(private, output)
            self.assertFalse(output.exists())

    def test_public_ridge_mapping_rejects_a_substituted_transform_or_missing_weights(self):
        from ridge_import import verify_conversion
        with tempfile.TemporaryDirectory() as directory:
            refs = Path(directory) / 'references'
            shutil.copytree(ROOT / 'evidence/references', refs)
            package = verify_conversion(refs)
            transform = package / 'transform.json'
            original = transform.read_bytes()
            changed = load(transform)
            changed['scale'][1] *= 2
            save(transform, changed)
            with self.assertRaisesRegex(ValueError, 'transform.json'):
                verify_conversion(refs)
            transform.write_bytes(original)
            (package / 'weights.json').unlink()
            with self.assertRaisesRegex(ValueError, '转换包'):
                verify_conversion(refs)

    def test_same_id_with_distinct_clients_branches_and_results(self):
        name = 'direct:preprocess:impute_forward_fill'
        sources = ROOT / 'evidence'
        pack = load(sources / 'references/synthetic.json')
        chosen = [r for r in load(sources / 'issues/3.json')['records']
                  if r['id'] == name and r['scenario'] == 'synthetic']
        # 用公开输入独立前向填充；这里只验证多端记录协议，不签收 Rust。
        records = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save(root / 'references/synthetic.json', pack)
            for i, (record, client, batch) in enumerate([
                (chosen[0], 'offline-a', '1'), (chosen[1], 'offline-a', '1'),
                (chosen[0], 'offline-b', '1'), (chosen[0], 'offline-a', '2'),
            ]):
                branch = record['branch']
                inputs = pack['items'][name][branch]['inputs']
                limit = inputs['parameters']['limit']
                filled, last, gap = [], None, 0
                for value in inputs['values']['signal']:
                    if value is not None:
                        last, gap = value, 0
                    else:
                        gap += 1
                    filled.append(last if limit is None or gap <= limit else None)
                outputs = {'filled': filled}
                if i == 3:
                    filled[18] = None
                stamp = '2025-05-01T00:00:00Z'
                result = {'client': client, 'batch': batch, 'comparison_at': stamp,
                          'input_sha256': digest(inputs), 'outputs': outputs}
                path = f'runs/{i}.json'
                save(root / path, {'items': {name: {branch: result}}})
                records.append(dict(record, client=client, batch=batch, result=path, comparison_at=stamp,
                                    result_sha256=digest(outputs), status='failed' if i == 3 else 'difference_only',
                                    reason='缺口首值错误' if i == 3 else None))
            index_path = root / 'issues/101.json'
            index = {'schema_version': 1, 'issue': 101, 'records': records}
            save(index_path, index)
            self.assertEqual(verify(index_path, {name}), (4, 0))
            records[0]['result'] = records[2]['result']
            save(index_path, index)
            with self.assertRaisesRegex(ValueError, '批次'):
                verify(index_path, {name})

    def test_scan_gradient_mapping_keeps_parameter_names_and_float_tolerance(self):
        root = ROOT / 'evidence'
        outputs = load(root / 'references/synthetic.json')['items'][
            'time_series:forecasting:MambaSimple']['selective_scan']['outputs']
        expected = outputs['whole']['gradients']
        actual = outputs['chunk_diagnostic']['gradients']
        scope = dict(id='time_series:forecasting:MambaSimple', task='forecasting', output='gradient',
                     precision='float32', device='cpu', unit='tensor')
        book = load(root / 'rules/4.0.1-p1-candidate-1.json')
        self.assertNotEqual(expected, actual)
        self.assertEqual(compare(book, scope, expected, actual, generated_at='2026-12-29T10:14:16Z'), 'passed')

    def test_approved_scope_requires_a_later_measurement_and_matching_content(self):
        root = ROOT / 'evidence'
        book = load(root / 'rules/4.0.1-p1-candidate-1.json')
        scope = dict(id='time_series:forecasting:DLinear', task='forecasting', output='prediction',
                     precision='float32', device='cpu', unit='degC')
        matching = [row for row in book['rules'] if all(row[k] == v for k, v in scope.items())]
        self.assertEqual(len(matching), 1)
        stamp = '2026-12-29T10:14:16Z'
        self.assertEqual(compare(book, scope, [0.0], [0.0], generated_at=stamp), 'passed')
        self.assertEqual(compare(book, scope, [0.0], [0.0]), 'difference_only')
        self.assertEqual(compare(book, scope, [0.0], [0.0], generated_at=book['frozen_at']), 'difference_only')
        self.assertEqual(compare(book, dict(scope, device='cuda'), [0.0], [0.0],
                                 generated_at=stamp), 'difference_only')
        book['bindings'][scope['id']]['trend']['unit'] = 'other'
        self.assertEqual(compare(book, scope, [0.0], [0.0], generated_at=stamp), 'difference_only')
        with self.assertRaises(ValueError):
            digest({'score': float('nan')})
