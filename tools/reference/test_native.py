import copy
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evidence import ROOT, digest, inventory, load, resolve_output, save, verify
from native import evaluate


class NativeComparisonTest(unittest.TestCase):
    def setUp(self):
        root = ROOT / 'evidence'
        self.book = load(root / 'rules/4.0.1-p1-candidate-1.json')
        self.ref = load(root / 'references/synthetic.json')['items']
        self.stamp = '2026-12-29T10:14:16Z'

    def assess(self, name, branch, change):
        ref = self.ref[name][branch]
        output = copy.deepcopy(ref['outputs'])
        change(output)
        return evaluate(self.book, name, branch, 'synthetic', ref, output, self.stamp)

    def test_dlinear_validates_reloaded_weights_and_gradient_under_f32_rules(self):
        name = 'time_series:forecasting:DLinear'
        for branch in ('individual_7', 'shared_8'):
            def change(out):
                out['input_gradient'][0][0][1] += 1e-7
                out['reloaded_prediction'][0][1][1] += 1.
            with self.subTest(branch=branch):
                status, error = self.assess(name, branch, change)
                self.assertEqual(status, 'failed')
                self.assertEqual(error['first_difference'], 'reloaded_prediction[0][1][1]')
                self.assertGreater(error['max_abs']['input_gradient'], 0.)

    def test_ridge_import_cannot_be_counted_as_retraining_or_supply_a_joblib_hash(self):
        from evidence import _case
        from native import expected_records
        name = 'MLTrainer:regressor:Ridge'
        root = ROOT / 'evidence'
        cases = expected_records(root, 10)
        self.assertEqual({(branch, scene) for _, branch, scene in cases},
                         {('rank_deficient', 'synthetic'), ('rank_deficient', 'yangquan'),
                          ('joblib_import', 'synthetic')})
        row = cases[name, 'joblib_import', 'synthetic']
        case = _case(row['reference'], row, root, None, {})
        self.assertEqual(case['outputs']['prediction'], self.ref[name]['rank_deficient']['outputs']['prediction'])
        actual = copy.deepcopy(case['outputs'])
        del actual['joblib_sha256']
        actual['coefficients'][0][2] += 1.
        status, error = evaluate(self.book, name, row['branch'], 'synthetic', case, actual, self.stamp)
        self.assertEqual((status, error['first_difference']), ('failed', 'coefficients[0][2]'))
        status, error = evaluate(self.book, name, row['branch'], 'synthetic', case, case['outputs'], self.stamp)
        self.assertEqual((status, error['first_difference']), ('failed', 'joblib_sha256'))

    def test_scan_reports_the_first_deviating_state_without_losing_chunk_identity(self):
        name = 'time_series:forecasting:MambaSimple'
        def change(out):
            out['chunk_diagnostic']['states'][0][3][1][0] += 0.1
        status, report = self.assess(name, 'selective_scan', change)
        self.assertEqual(status, 'failed')
        self.assertEqual(report['first_difference'], 'chunk_diagnostic.states[0][3][1][0]')
        self.assertGreater(report['max_abs']['chunk_diagnostic.states'], 0.09)

    def test_terminal_error_cannot_hide_the_first_divergent_scan_step(self):
        def change(out):
            out['whole']['states'][0][1][0][2] += 1.
            out['whole']['final_state'][0][0][2] += 1.
        status, error = self.assess('time_series:forecasting:MambaSimple', 'selective_scan', change)
        self.assertEqual(status, 'failed')
        self.assertEqual(error['first_difference'], 'whole.states[0][1][0][2]')

    def test_scan_uses_time_inside_nested_inputs_and_prioritizes_local_gradients(self):
        def inputs(out):
            out['whole']['scan_inputs']['B'][0][5][0] += 1.
            out['whole']['scan_inputs']['delta'][0][0][0] += 1.

        def gradients(out):
            out['whole']['gradients']['D'][0] += 1.
            out['whole']['state_gradients'][0][1][0][0] += 1.

        for change, expected in [(inputs, 'whole.scan_inputs.delta[0][0][0]'),
                                 (gradients, 'whole.state_gradients[0][1][0][0]')]:
            with self.subTest(field=expected):
                status, error = self.assess('time_series:forecasting:MambaSimple', 'selective_scan', change)
                self.assertEqual(status, 'failed')
                self.assertEqual(error['first_difference'], expected)

    def test_scan_uses_each_modes_block_starts_and_the_first_step_of_a_missing_group(self):
        name = 'time_series:forecasting:MambaSimple'
        def missing_gradients(out):
            del out['whole']['scan_gradients']
            out['whole']['state_gradients'][0][5][0][0] += 1.
        def extra_block(out):
            starts = out['whole']['block_initial_states'][0]
            starts.append(starts[0])
            out['whole']['states'][0][5][0][0] += 1.
        def chunk_start(out):
            out['chunk_diagnostic']['block_initial_states'][0][1][0][0] += 1.
            out['chunk_diagnostic']['states'][0][5][0][0] += 1.
        for change, first in [(missing_gradients, 'whole.scan_gradients'),
                              (extra_block, 'whole.states[0][5][0][0]'),
                              (chunk_start, 'chunk_diagnostic.block_initial_states[0][1][0][0]')]:
            with self.subTest(first=first):
                status, report = self.assess(name, 'selective_scan', change)
                self.assertEqual(status, 'failed')
                self.assertEqual(report['first_difference'], first)

    def test_missing_scan_fields_do_not_hide_an_earlier_discrepancy(self):
        name = 'time_series:forecasting:MambaSimple'
        for field in ('states', 'state_gradients'):
            def alter(out):
                del out['whole']['updated_weights']
                out['whole'][field][0][0][0][0] += 1.
            with self.subTest(field=field):
                status, report = self.assess(name, 'selective_scan', alter)
                self.assertEqual(status, 'failed')
                self.assertEqual(report['first_difference'], f'whole.{field}[0][0][0][0]')
                self.assertGreater(report['max_abs'][f'whole.{field}'], 0.9)

        def missing_inputs(out):
            del out['whole']['scan_inputs']['B'], out['whole']['scan_inputs']['D']
            out['whole']['states'][0][5][0][0] += 1.
        status, report = self.assess(name, 'selective_scan', missing_inputs)
        self.assertEqual(status, 'failed')
        self.assertEqual(report['first_difference'], 'whole.scan_inputs.D')

    def test_scan_checks_the_common_prefix_before_the_first_missing_or_extra_step(self):
        for change, expected in [('truncated', 'whole.states[0][6]'), ('extra', 'whole.states[0][7]'),
                                 ('both', 'whole.states[0][0][0][0]')]:
            def alter(out):
                states = out['whole']['states'][0]
                if change == 'extra':
                    states.append(states[-1])
                else:
                    states.pop()
                if change == 'both':
                    states[0][0][0] += 1.
                out['whole']['final_state'][0][0][0] += 1.

            with self.subTest(change=change):
                status, report = self.assess('time_series:forecasting:MambaSimple', 'selective_scan', alter)
                self.assertEqual(status, 'failed')
                self.assertEqual(report['first_difference'], expected)

    def test_resealed_thresholds_or_substituted_signatures_cannot_approve_a_run(self):
        from native import validate_index
        root = ROOT / 'evidence'
        name = 'time_series:forecasting:MambaSimple'
        case = self.ref[name]['selective_scan']
        for change in ['atol', 'reviewer', 'date', 'version']:
            book = copy.deepcopy(self.book)
            if change == 'atol':
                next(r for r in book['rules'] if r['id'] == name)['atol'] = 1.
            elif change == 'version':
                book['version'] = 'replacement'
            else:
                book['approval'][change] = 'other' if change == 'reviewer' else '2026-12-29T10:00:00Z'
            book['approval']['sha256'] = digest({k: v for k, v in book.items() if k != 'approval'})
            rows = load(root / 'issues/14.json')['records']
            rows[0]['approval'] = book['approval']
            with self.subTest(change=change):
                status, _ = evaluate(book, name, 'selective_scan', 'synthetic', case, case['outputs'], self.stamp)
                self.assertEqual(status, 'difference_only')
                with self.assertRaises(ValueError):
                    validate_index(root, 14, rows, book)

    def test_source_and_lock_are_checked_against_the_recorded_commit(self):
        from native import validate_index
        root = ROOT / 'evidence'
        for key, n in [('commit', 40), ('lock_sha256', 64), ('source_sha256', 64)]:
            rows = load(root / 'issues/14.json')['records']
            rows[0]['performance']['build'][key] = '0' * n
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, '源码|锁文件'):
                validate_index(root, 14, rows, self.book)

    def test_repeated_issues_and_unattested_binaries_cannot_start_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            for flags, reason in [(['--issue', '4', '--issue', '4'], '重复票号'),
                                  (['--issue', '14'], '构建回执')]:
                result = subprocess.run([sys.executable, '-B', '-S', str(ROOT / 'tools/reference/replay.py'),
                                         '--bin', tmp, '--output', str(Path(tmp) / 'results'), *flags],
                                        capture_output=True, encoding='utf-8', env={**os.environ, 'PYTHONUTF8': '1'})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)
                self.assertFalse((Path(tmp) / 'results').exists())

    def test_missing_solver_index_cannot_be_hidden_by_other_tickets(self):
        from evidence import issue_paths
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for n in (2, 3, 4, 14):
                save(root / f'issues/{n}.json', {})
            with self.assertRaisesRegex(ValueError, '13'):
                issue_paths(root)

    def test_failure_and_separate_batches_are_not_a_duplicate_pass(self):
        from native import validate_index
        sources = ROOT / 'evidence'
        receipt = load(sources / 'issues/14.json')['records'][0]
        failed = dict(receipt, batch='retry', result=None, result_sha256=None, status='failed',
                      error={'first_difference': 'scan'}, reason='原生退出 1', performance=None)
        validate_index(sources, 14, [receipt, failed], self.book)
        with self.assertRaises(ValueError):
            validate_index(sources, 14, [receipt, dict(failed, status='passed')], self.book)

    def test_measurement_uses_the_private_directory_even_with_an_unusable_system_temp(self):
        from measure import run
        with tempfile.TemporaryDirectory() as private:
            previous = tempfile.tempdir
            try:
                tempfile.tempdir = str(Path(private) / 'nonexistent')
                result, _, _ = run([sys.executable, '-B', '-S', '-c',
                                    'import sys;sys.stdout.buffer.write(sys.stdin.buffer.read()[::-1])'],
                                   b'1234', scratch=private)
            finally:
                tempfile.tempdir = previous
            self.assertEqual(result, b'4321')
            self.assertEqual(list(Path(private).iterdir()), [])

    def test_checkpoint_temp_files_stay_in_the_same_private_scratch_as_inputs(self):
        from measure import run
        with tempfile.TemporaryDirectory() as private:
            command = [sys.executable, '-B', '-S', '-c',
                       'import tempfile; print(tempfile.gettempdir())']
            data, _, _ = run(command, b'', scratch=Path(private))
            self.assertEqual(Path(os.fsdecode(data.strip())).resolve(), Path(private).resolve())

    def test_unavailable_scan_keeps_input_and_error_without_a_passing_result(self):
        from replay import run_case
        case = self.ref['time_series:forecasting:MambaSimple']['selective_scan']
        with tempfile.TemporaryDirectory() as tmp:
            outputs, cost, failure = run_case(Path(tmp) / 'absent', b'{}', case, {}, 14, 'selective_scan')
            self.assertIsNone(outputs)
            self.assertIsNone(cost)
            self.assertEqual(failure['first_difference'], 'execution')
            self.assertIn('FileNotFoundError', failure['reason'])
            self.assertNotIn(tmp, failure['reason'])

    def test_missing_seed_keeps_the_rejection_for_the_failed_run(self):
        name = 'optimization:solver:NSGA2'
        branch = 'synthetic_zdt1_2d'
        case = load(ROOT / 'evidence/references/zdt1.json')['items'][name][branch]
        actual = copy.deepcopy(case['outputs'])
        actual['runs'].pop()
        status, errors = evaluate(self.book, name, branch, 'synthetic', case, actual, self.stamp)
        self.assertEqual(status, 'failed')
        self.assertEqual(errors['first_difference'], 'runs')
        self.assertIn('种子', errors['rejection'])

    def test_length_mode_requires_a_real_checksum_and_measured_quantiles(self):
        from measure import statistics, checksum
        for output in (b'', b'{}', b'{"checksum":true}', b'{"checksum":1e999}'):
            with self.assertRaises(ValueError):
                checksum(output)
        self.assertEqual(checksum(b'{"checksum":0.25}'), 0.25)
        report = statistics([30, 10, 20], 2, 'rows')
        self.assertEqual(report['latency_ns'], {'p50': 20, 'p95': 30, 'p99': 30})
        self.assertEqual(report['units_per_second'], 100_000_000.)

    def test_metadata_is_exact_and_tolerance_does_not_leak_to_another_column(self):
        name = 'direct:preprocess:impute_forward_fill'
        def changed(column):
            def alter(out):
                out['values'][column][3] += 1e-10
            return self.assess(name, 'limited', alter)[0]
        self.assertEqual(changed('signal'), 'passed')
        self.assertEqual(changed('other'), 'failed')
        for change in (lambda o: o.pop('missing'), lambda o: o['values']['signal'].pop(),
                       lambda o: o['missing']['signal'].__setitem__(0, 1),
                       lambda o: o['columns'].reverse(), lambda o: o.update(unbound=[1])):
            self.assertEqual(self.assess(name, 'limited', change)[0], 'failed')
        self.stamp = self.book['approval']['date']
        self.assertEqual(changed('signal'), 'difference_only')

    def test_private_output_must_not_be_in_a_checkout_or_public_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for unsafe in (ROOT / 'target', base / 'public', base / 'public' / 'private', base):
                with self.subTest(path=unsafe), self.assertRaises(ValueError):
                    resolve_output(base / 'public', unsafe)
            self.assertEqual(resolve_output(base / 'public', base / 'private'),
                             ((base / 'public').resolve(), (base / 'private').resolve()))

    def test_parent_relative_controlled_directory_outside_checkout_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / 'work/.git').mkdir(parents=True)
            private = base / 'work/../private'
            self.assertEqual(resolve_output(base / 'work/out', private)[1], (base / 'private').resolve())

    def test_dlinear_in_process_reload_alone_is_not_cross_process_evidence(self):
        from native import validate_index
        sources = ROOT / 'evidence'
        rows = load(sources / 'issues/11.json')['records']
        rows[0]['performance'].pop('reload', None)
        with self.assertRaisesRegex(ValueError, '独立重载'):
            validate_index(sources, 11, rows, self.book)

    def test_scan_receipt_cannot_relabel_the_binary_or_omit_a_peak(self):
        from native import validate_index
        sources = ROOT / 'evidence'
        receipt = load(sources / 'issues/14.json')['records']
        for change in (lambda r: r.update(features=['cuda']),
                       lambda r: r.update(implementation_version='4.0.1'),
                       lambda r: r.update(platform='linux-x86_64' if r['platform'].startswith('win') else 'win32-AMD64'),
                       lambda r: r['performance'].pop('binary_sha256'),
                       lambda r: r['performance']['build'].update(profile='debug'),
                       lambda r: r['performance']['build'].update(rustc_commit='0' * 40),
                       lambda r: r['performance']['build'].update(features=['cuda']),
                       lambda r: r['performance']['build'].update(binary_sha256='0' * 64),
                       lambda r: r['performance']['build'].pop('lock_sha256'),
                       lambda r: r['performance']['lengths']['7'].pop('checksum'),
                       lambda r: r['performance']['lengths']['1024'].update(units_per_second=1),
                       lambda r: r['performance']['latency_ns'].update(p95=0),
                       lambda r: r['performance']['lengths']['128']['peak_bytes'].pop()):
            records = copy.deepcopy(receipt)
            change(records[0])
            with self.subTest(receipt=records[0]['platform']), self.assertRaises(ValueError):
                validate_index(sources, 14, records, self.book)

    def test_report_cannot_claim_a_pass_by_resealing_a_changed_native_value(self):
        sources = ROOT / 'evidence'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = load(sources / 'issues/4.json')
            record = next(r for r in index['records'] if r['scenario'] == 'synthetic')
            for link in (record['reference'], 'rules/4.0.1-p1-candidate-1.json', 'issues/3.json'):
                save(root / link, load(sources / link))
            result = load(sources / record['result'])
            output = result['items'][record['id']][record['branch']]['outputs']
            output['columns'].reverse()
            record['result_sha256'] = digest(output)
            save(root / record['result'], result)
            path = root / 'issues/4.json'
            save(path, index)
            with self.assertRaisesRegex(ValueError, '判定不符'):
                verify(path, set(inventory()))
