"""真实服务的测试回执不能以空过滤器、忽略用例或其它驱动的成功代替。"""

import unittest


class ServiceReceiptTest(unittest.TestCase):
    def test_requires_actual_driver_cases_not_just_a_success_exit(self):
        from services import checked_tests
        footer = 'test result: ok. {} passed; 0 failed; {} ignored; 0 measured; 2 filtered out;'
        for prefix, passed, ignored in [('', 0, 0), ('test postgres::page ... ignored\n', 0, 1),
                                        ('test sqlite::page ... ok\n', 1, 0),
                                        ('test postgres::page ... ok\n', 2, 0)]:
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, 'postgres'):
                checked_tests('postgres', prefix + footer.format(passed, ignored))
        result = checked_tests('postgres', 'test postgres::revision ... ok\ntest postgres::lock ... ok\n'
                               + footer.format(2, 0))
        self.assertEqual(result, ['postgres::lock', 'postgres::revision'])

    def test_flux_and_sql_cannot_substitute_for_each_other(self):
        from services import checked_tests
        text = ('test influx2_flux_history ... ok\n'
                'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out;')
        self.assertEqual(checked_tests('influx2', text), ['influx2_flux_history'])
        for name in ('influx3', 'disconnected'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                checked_tests(name, text)

    def test_different_executed_cases_or_missing_samples_are_not_one_benchmark(self):
        from services import summarize
        trial = {'tests': ['live::resume'], 'wall_ns': 300, 'peak_bytes': 2000}
        for trials in [[trial], [trial, trial, dict(trial, tests=['live::cancel'])],
                       [trial, trial, dict(trial, peak_bytes=0)]]:
            with self.subTest(trials=trials), self.assertRaises(ValueError):
                summarize(trials)
        measured = summarize([trial, dict(trial, wall_ns=100), dict(trial, wall_ns=200)])
        self.assertEqual(measured['latency_ns'], {'p50': 200, 'p95': 300, 'p99': 300})
        self.assertEqual(measured['peak_bytes'], [2000, 2000, 2000])

    def test_only_the_requested_service_environment_reaches_the_native_process(self):
        import os
        import sys
        from unittest.mock import patch
        from measure import run
        command = [sys.executable, '-B', '-S', '-c',
                   'import os; print(os.getenv("ITS_PG_READER_URL"), os.getenv("ITS_INFLUX2_TOKEN"))']
        with patch.dict(os.environ, ITS_PG_READER_URL='local', ITS_INFLUX2_TOKEN='private'):
            data, _, _ = run(command, b'', forward=('ITS_PG_READER_URL',))
            self.assertEqual(data.strip(), b'local None')
            data, _, _ = run(command, b'')
            self.assertEqual(data.strip(), b'None None')

    def test_service_proof_cannot_relabel_a_binary_or_claim_a_human_approval(self):
        from evidence import ROOT, load
        from services import validate_services
        root = ROOT / 'evidence'
        for field, change in [
            ('binary', lambda row: row['performance'].update(binary_sha256='0' * 64)),
            ('driver', lambda row: row['performance']['build'].update(features=['sqlite'])),
            ('test', lambda row: row['performance']['build'].update(test='sql')),
            ('approval', lambda row: row.update(approval='https://github.com/bahayonghang/industrytslib_rs/issues/8')),
        ]:
            records = load(root / 'issues/8.json')['records']
            change(records[0])
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_services(root, 8, records)

    def test_driver_build_requires_actual_runtime_versions(self):
        from evidence import ROOT, load
        from services import validate_services
        root = ROOT / 'evidence'
        for issue, name, field, altered in [
            (6, 'sqlite', 'sqlite', None), (6, 'sqlite', 'cc', ''),
            (6, 'sqlite', 'sqlite', '3.53.0'), (6, 'sqlite', 'cc', 'unknown'),
            (8, 'influx2', 'image_ids', ['sha256:' + '0' * 64]),
            (6, 'postgres', 'images', []), (8, 'influx2', 'images', ['influxdb:latest']),
            (8, 'disconnected', 'images', []),
        ]:
            rows = load(root / f'issues/{issue}.json')['records']
            row = next(r for r in rows if r['branch'] == name)
            row['performance'][field] = altered
            with self.subTest(name=name, field=field), self.assertRaisesRegex(ValueError, '版本|镜像'):
                validate_services(root, issue, rows)

    def test_partial_service_index_is_not_a_complete_ticket(self):
        from services import require_suites
        for issue, branches in [(6, ['sqlite']), (8, ['influx2', 'influx3']),
                                (9, ['live', 'live'])]:
            with self.subTest(issue=issue), self.assertRaisesRegex(ValueError, '场景'):
                require_suites(issue, [{'branch': name} for name in branches])

    def test_missing_lock_case_does_not_prove_postgres_even_if_other_tests_pass(self):
        from evidence import ROOT
        from services import contracts, check_observed
        cases = contracts(ROOT / 'evidence')
        expected = cases['postgres']['outputs']['tests']
        without_lock = [test for test in expected if 'lock_timeout' not in test]
        with self.assertRaisesRegex(ValueError, 'postgres'):
            check_observed('postgres', cases['postgres'], {'tests': without_lock})
        with self.assertRaisesRegex(ValueError, 'influx2'):
            check_observed('influx2', cases['influx2'], cases['influx3']['outputs'])

    def test_mssql_contract_requires_all_cases_without_breaking_published_history(self):
        from evidence import ROOT
        from services import check_observed, checked_tests, contracts
        cases = contracts(ROOT / 'evidence', include_optional=True)
        expected = cases['mssql']['outputs']['tests']
        with self.assertRaisesRegex(ValueError, 'mssql'):
            check_observed('mssql', cases['mssql'], {'tests': expected[:-1]})
        lines = '\n'.join(f'test {name} ... ok' for name in expected)
        footer = f'\ntest result: ok. {len(expected)} passed; 0 failed; 0 ignored; 0 measured; 1 filtered out;'
        self.assertEqual(checked_tests('mssql', lines + footer), expected)

    def test_mssql_reference_digest_is_frozen_and_rejects_tampering(self):
        import shutil
        import tempfile
        from pathlib import Path
        from evidence import ROOT, digest, load, save
        from services import MSSQL_REFERENCE, MSSQL_REFERENCE_DIGEST, contracts
        self.assertIsInstance(MSSQL_REFERENCE_DIGEST, str)
        self.assertRegex(MSSQL_REFERENCE_DIGEST, r'^[0-9a-f]{64}$')
        self.assertEqual(digest(load(ROOT / 'evidence' / MSSQL_REFERENCE)), MSSQL_REFERENCE_DIGEST)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'evidence'
            shutil.copytree(ROOT / 'evidence/references', root / 'references')
            tampered = load(root / MSSQL_REFERENCE)
            tampered['items']['revision-history']['mssql']['inputs']['rows'] = 9
            save(root / MSSQL_REFERENCE, tampered)
            with self.assertRaisesRegex(ValueError, 'SQL Server 参考契约摘要不符'):
                contracts(root, include_optional=True)

    def test_mssql_receipt_passes_evidence_verify_and_rejects_invalid_fields(self):
        import tempfile
        from pathlib import Path
        from evidence import ROOT, digest, inventory, load, save, verify
        from services import SCENARIO, contracts, identity, summarize
        root = ROOT / 'evidence'
        case = contracts(root, include_optional=True)['mssql']
        old = load(root / 'issues/6.json')['records'][0]
        old_build = old['performance']['build']
        tests = case['outputs']['tests']
        wall_ns = [1900000000, 1950000000, 1980000000]
        peak_bytes = [26000000, 26100000, 26200000]
        cost = summarize([{'tests': tests, 'wall_ns': t, 'peak_bytes': p}
                          for t, p in zip(wall_ns, peak_bytes)])
        binary_sha = '1' * 64
        batch = 'history-20261231T000000000000Z'
        stamp = '2026-12-31T00:00:01+00:00'
        base_row = dict(
            identity('mssql', case, root=root),
            platform='linux-x86_64',
            implementation_version=old_build['commit'],
            batch=batch,
            comparison_at=stamp,
            result_sha256=digest(case['outputs']),
            performance=dict(
                method='cold_release_test',
                memory='wait4_maxrss',
                threads=1,
                warmups=0,
                cpu='synthetic-cpu',
                os='synthetic-linux',
                binary_sha256=binary_sha,
                sql_server='16.0.4335.0',
                images=list(case['inputs']['images']),
                image_ids=['sha256:' + 'a' * 64],
                build=dict(
                    commit=old_build['commit'],
                    dirty=False,
                    profile='release',
                    binary_sha256=binary_sha,
                    package='its-data',
                    features=['files', 'mssql'],
                    test='mssql',
                    target='x86_64-unknown-linux-gnu',
                    rustc=old_build['rustc'],
                    rustc_commit=old_build['rustc_commit'],
                    source_sha256=old_build['source_sha256'],
                    lock_sha256=old_build['lock_sha256'],
                ),
                **cost,
            ),
        )
        ids = set(inventory())
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            run_path = out / 'runs/7.json'
            idx_path = out / 'issues/7.json'

            def run_case(row, outputs):
                save(run_path, {'items': {SCENARIO: {'mssql': {
                    'client': row['client'], 'batch': row['batch'],
                    'input_sha256': row['input_sha256'], 'comparison_at': row['comparison_at'],
                    'outputs': outputs,
                }}}})
                save(idx_path, {'schema_version': 1, 'issue': 7, 'records': [row]})
                return verify(idx_path, ids, frozen=root)

            self.assertEqual(run_case(base_row, case['outputs']), (1, 0))
            for label, mutate_row, outputs in [
                ('sql_server_version', lambda r: r['performance'].update(sql_server='15.0.0.0'), case['outputs']),
                ('approval_non_null', lambda r: r.update(approval='self'), case['outputs']),
                ('wrong_image_id', lambda r: r['performance'].update(image_ids=['sha256:invalid']), case['outputs']),
                ('wrong_image_ref', lambda r: r['performance'].update(images=['mcr.microsoft.com/mssql/server:2022-latest']), case['outputs']),
                ('missing_test', lambda r: r.update(result_sha256=digest({'tests': tests[:-1]})), {'tests': tests[:-1]}),
            ]:
                import copy
                bad = copy.deepcopy(base_row)
                mutate_row(bad)
                with self.subTest(case=label), self.assertRaises(ValueError):
                    run_case(bad, outputs)
