import copy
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

    def test_scan_reports_the_first_deviating_state_without_losing_chunk_identity(self):
        name = 'time_series:forecasting:MambaSimple'
        def change(out):
            out['chunk_diagnostic']['states'][0][3][1][0] += 0.1
        status, report = self.assess(name, 'selective_scan', change)
        self.assertEqual(status, 'failed')
        self.assertEqual(report['first_difference'], 'chunk_diagnostic.states[0][3][1][0]')
        self.assertGreater(report['max_abs']['chunk_diagnostic.states'], 0.09)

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

    def test_scan_receipt_cannot_relabel_the_binary_or_omit_a_peak(self):
        from native import validate_index
        sources = ROOT / 'evidence'
        receipt = load(sources / 'issues/14.json')['records']
        for change in (lambda r: r.update(features=['cuda']),
                       lambda r: r.update(implementation_version='4.0.1'),
                       lambda r: r.update(platform='linux-x86_64' if r['platform'].startswith('win') else 'win32-AMD64'),
                       lambda r: r['performance'].pop('binary_sha256'),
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
