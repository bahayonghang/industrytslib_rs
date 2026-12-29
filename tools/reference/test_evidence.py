import copy
import tempfile
import unittest
from pathlib import Path

from evidence import ROOT, compare, digest, load, numerical_rule, save, verify


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / 'issues/101.json'
        self.id = 'optimization:solver:MOEA/D'
        case = {'inputs': {'seed': 3}, 'outputs': {'row': 2}}
        pack = {'items': {self.id: {'sort': case, 'selection': case}}}
        save(self.root / 'references/case.json', pack)
        self.record = dict(id=self.id, task='solver', capability='reference', platform='linux',
                           implementation_version='4.0.1', rule_version='candidate-1', features=['cpu'],
                           device='cpu', precision='float64', branch='sort', client='sdk', batch='1',
                           scenario='synthetic', related_ids=[], applicability='适用', status='reference',
                           approval=None, command='python example.py', error=None, performance=None,
                           reason=None, reference='references/case.json', reference_sha256=digest(pack),
                           result='references/case.json', comparison_at=None,
                           input_sha256=digest(case['inputs']), result_sha256=digest(case['outputs']))

    def check(self, records, controlled=None):
        save(self.path, {'schema_version': 1, 'issue': 101, 'records': records})
        return verify(self.path, {self.id}, controlled)

    def test_slash_is_an_id_not_a_directory(self):
        records = [dict(self.record, **changes) for changes in (
            {}, {'branch': 'selection'}, {'client': 'cli'}, {'batch': '2'})]
        self.assertEqual(self.check(records), (4, 0))
        self.assertEqual(load(self.path)['records'][1]['id'], self.id)
        with self.assertRaisesRegex(ValueError, '重复'):
            self.check(records + [copy.deepcopy(records[1])])

    def test_broken_records_do_not_count(self):
        for key in self.record:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                self.check([{k: v for k, v in self.record.items() if k != key}])
        for field, value in [('reference', 'missing.json'), ('reference', '../outside.json'),
                             ('branch', 'other'), ('id', 'invented'), ('status', 'passed'),
                             ('result_sha256', 'a' * 64), ('reference_sha256', 'b' * 64),
                             ('input_sha256', 'c' * 64)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.check([dict(self.record, **{field: value})])

    def test_missing_outputs_require_an_explicit_failure_or_blocker(self):
        record = dict(self.record, result=None, result_sha256=None, reason='缺受控运行环境')
        for status in ('blocked', 'failed'):
            self.assertEqual(self.check([dict(record, status=status)]), (1, 0))
        for reason in (None, '  ', True):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                self.check([dict(record, status='blocked', reason=reason)])
        with self.assertRaises(ValueError):
            self.check([record])

    def test_restricted_is_never_verified_by_metadata_alone(self):
        r = dict(self.record, reference='controlled:case.json', result='controlled:case.json')
        self.assertEqual(self.check([r]), (0, 1))
        self.assertEqual(self.check([r], self.root / 'references'), (1, 0))
        with self.assertRaises(ValueError):
            self.check([r], self.root)


class PublicationTest(unittest.TestCase):
    def test_publication_requires_all_five_cpu_consumers_without_filtering(self):
        from publication import checked_publication, contract
        case = contract(ROOT / 'evidence')
        tests = [
            'dlinear::selected_cpu_package_reloads_in_a_fresh_process',
            'ridge::conditional_publish_pins_readers_and_replays_rollback',
            'ridge::one_cross_process_writer_wins_and_stale_revision_cannot_return',
            'ridge::rejected_switch_never_substitutes_or_changes_current',
            'ridge::validation_selects_before_test_and_cancellation_preserves_current',
        ]
        text = ('running 5 tests\n' + ''.join(f'test {name} ... ok\n' for name in tests)
                + '\ntest result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; '
                '0 filtered out; finished in 0.31s\n')
        self.assertEqual(checked_publication(case, text), tests)
        for altered in (text.replace(tests[0], 'selection::ridge'),
                        text.replace(tests[0], tests[1]), text.replace('0 ignored', '1 ignored'),
                        text.replace('0 filtered', '1 filtered'), text.replace('5 passed', '4 passed'),
                        text.replace('5 tests', '4 tests'), text + text):
            with self.subTest(output=altered), self.assertRaises(ValueError):
                checked_publication(case, altered)

    def test_history_or_other_success_cannot_be_relabelled_as_publication(self):
        from evidence import inventory
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'issues/12.json'
            # 即使原始文件、输入、输出和摘要都能互相对上，也不是整包切换。
            record = load(ROOT / 'evidence/issues/9.json')['records'][0]
            record.update(status='difference_only')
            save(Path(folder) / 'runs/9.json', load(ROOT / 'evidence/runs/9.json'))
            save(path, dict(schema_version=1, issue=12, records=[record]))
            with self.assertRaisesRegex(ValueError, '发布'):
                verify(path, set(inventory()), frozen=ROOT / 'evidence')

    def test_claiming_the_right_test_names_does_not_prove_a_release_run(self):
        from evidence import inventory
        from publication import contract, identity
        case = contract(ROOT / 'evidence')
        row = identity(case)
        old = load(ROOT / 'evidence/issues/9.json')['records'][0]
        row.update(platform=old['platform'], implementation_version=old['implementation_version'],
                   batch='publication-20261229T160101621969Z', comparison_at=old['comparison_at'],
                   result_sha256=digest(case['outputs']))
        result = {k: row[k] for k in ('client', 'batch', 'input_sha256', 'comparison_at')}
        result['outputs'] = case['outputs']
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'issues/12.json'
            save(Path(folder) / 'runs/12.json', {'items': {'model-publication': {'publication': result}}})
            for perf in (None, old['performance']):
                row['performance'] = perf
                save(path, dict(schema_version=1, issue=12, records=[row]))
                with self.subTest(performance=perf), self.assertRaisesRegex(ValueError, '发布'):
                    verify(path, set(inventory()), frozen=ROOT / 'evidence')

    def test_pre_publication_commit_cannot_be_relabelled_as_a_release_pair(self):
        from publication import contract, identity, validate_publication
        root = ROOT / 'evidence'
        row = load(root / 'issues/9.json')['records'][0]
        row.update(identity(contract(root)), batch='publication-20261229T160101621969Z')
        row['performance'].update(memory_scope='test_parent_process', verifier_sha256='a' * 64)
        row['performance']['build'].update(
            package='its-runtime', test='publication', features=['dlinear', 'publication', 'ridge'],
            version='0.1.0', consumer='tests/publication.rs', verifier='its-verify',
            verifier_source='src/bin/its-verify.rs', verifier_sha256='a' * 64)
        with self.assertRaisesRegex(ValueError, '源码'):
            validate_publication(root, [row])

    def test_verifier_must_come_from_the_same_release_as_the_consumer(self):
        import sys
        from capture_publication import release_pair
        from publication import contract
        case = contract(ROOT / 'evidence')
        package = ROOT / 'crates/its-runtime'
        suffix = '.exe' if sys.platform == 'win32' else ''
        # 只检查 Cargo 消息及其指向的文件，不启动或登记任何测试进程。
        with tempfile.TemporaryDirectory() as folder:
            release = Path(folder).resolve() / 'release'
            binary = release / 'deps' / ('publication-123456789abcdef0' + suffix)
            verifier = release / ('its-verify' + suffix)
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b'consumer')
            verifier.write_bytes(b'verifier')
            test = dict(reason='compiler-artifact', package_id='path+file:///its-runtime#0.1.0',
                        manifest_path=str(package / 'Cargo.toml'), features=['dlinear', 'publication', 'ridge'],
                        profile=dict(test=True, opt_level='3', debug_assertions=False),
                        target=dict(name='publication', kind=['test'], src_path=str(package / 'tests/publication.rs')),
                        executable=str(binary))
            child = dict(test, profile=dict(test['profile'], test=False), executable=str(verifier),
                         target=dict(name='its-verify', kind=['bin'], src_path=str(package / 'src/bin/its-verify.rs')))
            self.assertEqual(release_pair(case, release, [child, test]), (binary, verifier))
            for messages in ([test], [test, child, child], [test, dict(child, features=['publication'])],
                             [test, dict(child, profile=test['profile'])],
                             [test, dict(child, package_id='path+file:///different#0.1.0')],
                             [test, dict(child, executable=str(binary))],
                             [dict(test, target=dict(test['target'], src_path=str(package / 'tests/selection.rs'))),
                              child]):
                with self.subTest(messages=messages), self.assertRaises(ValueError):
                    release_pair(case, release, messages)

            # 即使目录已有两份程序，当前批次也必须同时报告正确的示例和校验器。
            example = release / 'examples' / ('publication_shadow' + suffix)
            example.parent.mkdir()
            example.write_bytes(b'shadow')
            shadow = dict(child, executable=str(example),
                          target=dict(name='publication_shadow', kind=['example'],
                                      src_path=str(package / 'examples/publication_shadow.rs')))
            for messages in ([shadow], [child], [test, child], [shadow, child, shadow],
                             [dict(shadow, features=['ridge']), child],
                             [shadow, dict(child, features=['publication'])],
                             [dict(shadow, profile=dict(shadow['profile'], opt_level='0')), child],
                             [dict(shadow, target=dict(shadow['target'], src_path=test['target']['src_path'])), child],
                             [shadow, dict(child, target=dict(child['target'], src_path=shadow['target']['src_path']))],
                             [dict(shadow, executable=str(binary)), child],
                             [shadow, dict(child, executable=str(example))]):
                with self.subTest(messages=messages), self.assertRaises(ValueError):
                    release_pair(case, release, messages, shadow=True)
            self.assertEqual(release_pair(case, release, [shadow, child], shadow=True), (example, verifier))
            # 路径看起来正确，但不能把同一个程序的两个硬链接登记成两个目标。
            verifier.unlink()
            verifier.hardlink_to(example)
            with self.assertRaises(ValueError):
                release_pair(case, release, [shadow, child], shadow=True)

    def test_publication_binds_all_transcripts_to_the_recorded_build_and_timings(self):
        from publication import contract, validate_observations
        case = contract(ROOT / 'evidence')
        tests = case['outputs']['tests']
        report = ('running 5 tests\n' + ''.join(f'test {name} ... ok\n' for name in tests)
                  + '\ntest result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; '
                  '0 filtered out; finished in 0.04s\n')
        perf = {'wall_ns': [51000000, 52000000, 53000000], 'build': {'verifier_sha256': 'a' * 64}}
        output = dict(tests=tests, trials=[report] * 3, performance_sha256=digest(perf))
        for changed in (dict(output, trials=[report] * 2),
                        dict(output, trials=[report, report.replace(tests[1], 'selection'), report]),
                        dict(output, performance_sha256=digest(dict(perf, build={'verifier_sha256': 'b' * 64}))),
                        dict(output, performance_sha256=digest(dict(perf, wall_ns=[1, 2, 3])))):
            with self.subTest(output=changed), self.assertRaises(ValueError):
                validate_observations(case, perf, changed)


class ComparisonTest(unittest.TestCase):
    def test_only_one_preapproved_exact_scope_can_pass(self):
        keys = dict(id='time_series:forecasting:DLinear', task='forecasting', output='prediction',
                    precision='float32', device='cpu', unit='degC')
        book = load(ROOT / 'evidence/rules/4.0.1-p1-candidate-1.json')
        rule = numerical_rule(book, keys)
        def check(ref, actual, scope=keys):
            return compare(book, scope, ref, actual, generated_at='2026-12-29T10:14:16Z')
        approval = book.pop('approval')
        self.assertEqual(check([1.0], [1.0]), 'difference_only')
        book['approval'] = approval
        self.assertEqual(compare(book, keys, [1.0], [1.0]), 'difference_only')
        for field, bad in [('date', '2023-01-01T00:00:00Z'), ('date', '2024-01-04T00:00:00Z'),
                           ('date', '2099-01-01T00:00:00Z'), ('date', 'not-a-date'), ('reviewer', ' '),
                           ('reviewer', ['no'])]:
            approval = book['approval']
            book['approval'] = dict(approval, **{field: bad})
            self.assertEqual(check([1.0], [1.0]), 'difference_only')
            book['approval'] = approval
        self.assertEqual(check([0.0, 100.0], [0.0001, 100.002]), 'passed')
        self.assertEqual(check([100.0], [100.003]), 'failed')
        self.assertEqual(check([0.0], [0.0002]), 'failed')
        self.assertEqual(check([0.0], [[0.0]]), 'failed')
        self.assertEqual(check({'flag': [True]}, {'flag': [1]}), 'failed')
        self.assertEqual(check({'x': [1.0]}, {'x': [1.00000001]}), 'passed')
        self.assertEqual(check({'x': []}, {'y': []}), 'failed')
        self.assertEqual(check([1.0], [True]), 'failed')
        self.assertEqual(check([0.0], [float('nan')]), 'failed')
        for key in keys:
            with self.subTest(key=key):
                self.assertEqual(check([1.0], [1.0], dict(keys, **{key: 'uncovered'})), 'difference_only')
        rule['atol'] = 1.0
        self.assertEqual(check([1.0], [1.0]), 'difference_only')
        book['rules'].append(rule)
        self.assertIsNone(numerical_rule(book, keys))
        book['approval']['sha256'] = digest({k: v for k, v in book.items() if k != 'approval'})
        self.assertEqual(check([1.0], [1.0]), 'difference_only')
