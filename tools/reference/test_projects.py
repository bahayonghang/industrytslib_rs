"""用已归档的真实索引和合成原件验证三端回放，不要求安装 wheel。"""

import unittest
from collections import Counter
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from evidence import ROOT, digest, encode, inventory, load, save, verify
from rules import VERSION

ROOT_EVIDENCE = ROOT / 'evidence'


class ProjectTests(unittest.TestCase):
    def test_sources_keep_each_approved_branch_and_original_provenance(self):
        from projects import sources

        cases = sources(ROOT_EVIDENCE, set(inventory()))
        self.assertEqual(len({name for name, _, _ in cases}), 16)
        self.assertEqual(Counter(scene for _, _, scene in cases), {'synthetic': 41, 'yangquan': 39})
        for issue in (13, 15):
            for row in load(ROOT_EVIDENCE / f'issues/{issue}.json')['records']:
                self.assertEqual(cases[row['id'], row['branch'], row['scenario']], row)
        self.assertEqual(
            {branch for name, branch, _ in cases if name == 'direct:preprocess:series_difference'},
            {'first', 'second', 'period_one', 'seasonal'},
        )
        self.assertNotIn(('optimization:solver:NSGA2', 'synthetic_zdt1_2d', 'yangquan'), cases)
        self.assertNotIn(('MLTrainer:regressor:Ridge', 'joblib_import', 'yangquan'), cases)

    def test_public_verification_counts_only_available_originals(self):
        self.assertEqual(verify(ROOT_EVIDENCE / 'issues/16.json', set(inventory())), (123, 117))

    def test_result_packs_cannot_hide_unindexed_receipts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'issues').mkdir()
            (root / 'runs').mkdir()
            index = root / 'issues/16.json'
            copyfile(ROOT_EVIDENCE / 'issues/16.json', index)
            for client in ('rust-sdk', 'cli', 'pyo3'):
                link = f'runs/16-{client}.json'
                copyfile(ROOT_EVIDENCE / link, root / link)
            ids = set(inventory())
            self.assertEqual(verify(index, ids, frozen=ROOT_EVIDENCE), (123, 117))
            link = 'runs/16-cli.json'
            pack = load(ROOT_EVIDENCE / link)
            groups = pack['items']
            name = 'MLTrainer:regressor:Ridge'
            rows = groups[name]
            receipt = rows['rank_deficient']
            for target, key, value in [(rows, 'copy', receipt), (groups, 'extra', {}),
                                       (groups, 'other', rows), (pack, 'copy', receipt)]:
                with self.subTest(key=key):
                    target[key] = value
                    save(root / link, pack)
                    del target[key]
                    with self.assertRaisesRegex(ValueError, '项目结果包与索引分支不符'):
                        verify(index, ids, frozen=ROOT_EVIDENCE)

    def test_index_requires_all_three_clients_even_without_private_files(self):
        from projects import validate_projects

        records = load(ROOT_EVIDENCE / 'issues/16.json')['records']
        ids = set(inventory())
        book = load(ROOT_EVIDENCE / f'rules/{VERSION}.json')
        for rows in (records[:-1], records + records[:1], records[:-1] + records[:1],
                     [r for r in records if r['client'] != 'cli'],
                     [r for r in records if r['scenario'] == 'synthetic']):
            with self.subTest(count=len(rows)), self.assertRaisesRegex(ValueError, '三端'):
                validate_projects(ROOT_EVIDENCE, ids, rows, book, partial=False)

    def test_private_index_rejects_mixed_sources_builds_and_measurements(self):
        from projects import validate_projects

        rows = load(ROOT_EVIDENCE / 'issues/16.json')['records']
        ids = set(inventory())
        book = load(ROOT_EVIDENCE / f'rules/{VERSION}.json')
        solver = [r for r in rows if r['branch'] == 'fixed_population']
        private = next(r for r in solver if r['client'] == 'pyo3' and r['scenario'] == 'yangquan')
        public = next(r for r in solver if r['client'] == 'pyo3' and r['scenario'] == 'synthetic')
        cli = next(r for r in solver if r['client'] == 'cli' and r['scenario'] == 'yangquan')
        perf = private['performance']
        other = cli['performance']
        for target, field, replacement, reason in (
            (private, 'input_sha256', public['input_sha256'], '来源'),
            (private, 'reference', public['reference'], '来源'),
            (private, 'approval', None, '来源'),
            (private, 'batch', perf['origin']['batch'], '批次'),
            (private, 'result', cli['result'], '产物'),
            (private, 'performance', other, '计量'),
            (perf, 'origin', public['performance']['origin'], '来源'),
            (perf, 'response_sha256', public['performance']['response_sha256'], '摘要'),
            (perf, 'receipt_sha256', other['receipt_sha256'], '摘要'),
            (other['build'], 'binary_sha256', perf['binary_sha256'], '构建'),
            (perf['binding_ns'], 0, perf['wall_ns'][0], '调用耗时'),
            (perf['wall_ns'], 1, 0, '耗时'),
            (other['peak_bytes'], 2, True, '峰值'),
            (other, 'units', other['units'] + 1, '工作量'),
        ):
            with self.subTest(field=field):
                old = target[field]
                target[field] = replacement
                try:
                    with self.assertRaisesRegex(ValueError, reason):
                        validate_projects(ROOT_EVIDENCE, ids, rows, book, partial=False)
                finally:
                    target[field] = old

    def test_trials_cannot_substitute_the_loaded_extension_or_a_different_response(self):
        from projects import sources, summarize

        row = next(r for r in load(ROOT_EVIDENCE / 'issues/16.json')['records']
                   if r['client'] == 'pyo3' and r['branch'] == 'synthetic_zdt1_2d')
        source = sources(ROOT_EVIDENCE, set(inventory()))[row['id'], row['branch'], row['scenario']]
        actual = load(ROOT_EVIDENCE / row['result'])['items'][row['id']][row['branch']]
        trial = actual['trials'][1]
        for field, value in (('extension_sha256', source['performance']['binary_sha256']),
                             ('response_sha256', digest(actual['outputs'])),
                             ('copies', {})):
            with self.subTest(field=field):
                old = trial[field]
                trial[field] = value
                with self.assertRaisesRegex(ValueError, '扩展|响应|复制'):
                    summarize(actual, source, 5120, 'evaluations')
                trial[field] = old

    def _ridge_search(self):
        from project_case import check_result

        row = next(r for r in load(ROOT_EVIDENCE / 'issues/16.json')['records']
                   if r['client'] == 'cli' and r['scenario'] == 'synthetic' and r['branch'] == 'rank_deficient')
        case = load(ROOT_EVIDENCE / row['reference'])['items'][row['id']][row['branch']]
        actual = load(ROOT_EVIDENCE / row['result'])['items'][row['id']][row['branch']]
        response = {k: actual[k] for k in ('manifest', 'outputs', 'search')}
        check_result(row, case['inputs'], response)
        return row, case['inputs'], response

    def test_malformed_nested_receipts_preserve_successes_and_failed_observations(self):
        from capture_projects import capture

        row, _, response = self._ridge_search()
        name, branch = row['id'], row['branch']
        case = load(ROOT_EVIDENCE / row['reference'])['items'][name][branch]
        source = next(r for r in load(ROOT_EVIDENCE / 'issues/15.json')['records']
                      if (r['id'], r['branch'], r['scenario']) == (name, branch, row['scenario']))
        actual = load(ROOT_EVIDENCE / row['result'])['items'][name][branch]
        book = load(ROOT_EVIDENCE / f'rules/{VERSION}.json')
        search = response['search']
        records = []
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'records.json'
            # 重放三次已归档的 CLI 观测。只破坏中间几组的回执结构，输出仍与参考一致。
            for target, key in [(None, None), (response, 'manifest'), (search['snapshots'], 0),
                                (search, 'events'), (search, 'snapshots'), (search, 'package_sha256'),
                                (None, None)]:
                if target is not None:
                    original, target[key] = target[key], None
                raw = encode(response).encode()
                trials = ((raw, t['wall_ns'], t['peak_bytes']) for t in actual['trials'])
                record = dict(row, status=None, reason=None, comparison_at=None, performance=None, result_sha256=None)
                measured = capture(record, source, case, book, actual['hardware'], trials.__next__, path)
                records.append((record, measured))
                if target is not None:
                    target[key] = original
            save(path, records)
            stored = load(path)

        for record, measured in (stored[0], stored[-1]):
            self.assertEqual(record['status'], 'passed')
            self.assertEqual(measured['manifest'], actual['manifest'])
        for record, measured in stored[1:-1]:
            self.assertEqual(record['status'], 'failed')
            self.assertIn('复核计量与项目清单失败：ValueError', record['reason'])
            self.assertEqual(record['result_sha256'], digest(actual['outputs']))
            self.assertEqual(measured['outputs'], actual['outputs'])
            self.assertEqual(len(measured['trials']), 3)
        self.assertIsNone(stored[1][1]['manifest'])
        self.assertIsNone(stored[2][1]['search']['snapshots'][0])

    def test_changing_history_cannot_be_hidden_by_consistent_objectives_and_constraints(self):
        from project_case import check_result

        row, inputs, response = self._ridge_search()
        event = response['search']['events'][0]
        event['y'] = event['f'][0] = event['h'][0] = event['y'] + 1.
        event['g'][0] = event['y'] - .75
        event['cv'] = max(0., event['g'][0]) + max(0., abs(event['y']) - 1.)
        event['feasible'] = event['cv'] == 0.
        with self.assertRaisesRegex(ValueError, '响应'):
            check_result(row, inputs, response)

    def test_dominated_feasible_event_cannot_enter_archive_even_with_matching_counts(self):
        from project_case import check_result

        row, inputs, response = self._ridge_search()
        search = response['search']
        initial = [e for e in search['events'] if e['id']['stage'] == 'initial' and e['feasible']]
        dominated = next(e['id'] for e in initial if any(
            other['f'][0] < e['f'][0] and other['f'][1] < e['f'][1] for other in initial))
        archive = search['archive']
        self.assertNotIn(dominated, archive)
        # 等量替换绕开数量检查；额外插入时再同步伪造每批截断前后的数量。
        original = archive[0]
        archive[0] = dominated
        with self.assertRaisesRegex(ValueError, '档案'):
            check_result(row, inputs, response)
        archive[0] = original
        archive.append(dominated)
        for snapshot in search['snapshots']:
            snapshot['archive_before'] += 1
            snapshot['archive_after'] += 1
        with self.assertRaisesRegex(ValueError, '档案'):
            check_result(row, inputs, response)

    def test_discarded_proposals_and_scores_are_not_optional_or_boolean(self):
        from project_case import check_result

        row, inputs, response = self._ridge_search()
        search = response['search']
        count = search.pop('discarded')
        for invalid in (None, -1, False, 1.5):
            if invalid is not None:
                search['discarded'] = invalid
            with self.assertRaisesRegex(ValueError, '预算'):
                check_result(row, inputs, response)
        search['discarded'] = count
        event = next(e for e in search['events'] if e['feasible'])
        for key, value in [('cv', False), ('x', True), ('y', float('inf')),
                           ('f', [event['y'], False]), ('g', [False]), ('h', [float('nan')])]:
            original = event[key]
            event[key] = value
            with self.assertRaisesRegex(ValueError, '有限数值'):
                check_result(row, inputs, response)
            event[key] = original

    def test_search_rejects_wrong_survivors_fronts_and_diagnostics(self):
        from project_case import check_result

        row, inputs, response = self._ridge_search()
        search = response['search']
        snapshot = search['snapshots'][1]
        survivors = snapshot['survivors']
        excluded = next(e['id'] for e in search['events'] if e['id']['batch'] == 1
                        and e['feasible'] and e['id'] not in survivors)
        archive, front = search['archive'], search['final_front']
        diagnostics = search['infeasible']
        for target, field, replacement, reason in (
            (snapshot, 'survivors', survivors[:-1] + [excluded], '幸存者'),
            (snapshot, 'archive_before', snapshot['archive_before'] + 1, '档案'),
            (snapshot, 'archive_after', snapshot['archive_after'] - 1, '档案'),
            (search, 'archive', front, '档案'),
            (search, 'archive', archive + archive[:1], '档案'),
            (search, 'final_front', front[:-1], '前沿'),
            (search, 'final_front', front + front[:1], '前沿'),
            (search, 'infeasible', diagnostics[::-1], '不可行'),
            (search, 'infeasible', diagnostics[:-1] + front[:1], '不可行'),
            (search, 'unique', search['unique'] - 1, '唯一'),
            (search, 'stagnant_generations', search['stagnant_generations'] + 1, '停滞'),
            (search['events'][1], 'id', search['events'][0]['id'], '身份'),
            (search['events'][-1], 'parents', [excluded, excluded], '亲本'),
        ):
            with self.subTest(field=field, reason=reason):
                original = target[field]
                target[field] = replacement
                try:
                    with self.assertRaisesRegex(ValueError, reason):
                        check_result(row, inputs, response)
                finally:
                    target[field] = original

    def test_rehashing_an_altered_project_manifest_does_not_authorize_it(self):
        from projects import summarize, validate_run

        book = load(ROOT_EVIDENCE / f'rules/{VERSION}.json')
        row = next(r for r in load(ROOT_EVIDENCE / 'issues/16.json')['records']
                   if r['client'] == 'cli' and r['scenario'] == 'synthetic' and r['branch'] == 'rank_deficient')
        source = next(r for r in load(ROOT_EVIDENCE / 'issues/15.json')['records']
                      if r['scenario'] == 'synthetic' and r['branch'] == 'rank_deficient')
        ref = load(ROOT_EVIDENCE / row['reference'])['items'][row['id']][row['branch']]
        actual = load(ROOT_EVIDENCE / row['result'])['items'][row['id']][row['branch']]
        actual['manifest']['project_sha256'] = row['input_sha256']
        response = digest({k: actual[k] for k in ('manifest', 'outputs', 'search')})
        for trial in actual['trials']:
            trial['response_sha256'] = response
        perf = source['performance']
        row['performance'] = summarize(actual, source, perf['units'], perf['unit'])
        with self.assertRaises(ValueError):
            validate_run(book, row, ref, actual)
