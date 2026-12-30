"""同一文件分别交给已安装的 wheel、独立 Rust 消费者和装配版 CLI。"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import industrytslib_rs as its


_RIDGE = 'MLTrainer:regressor:Ridge'
_SEARCH = '''[search]
feature = "value"
target = "value"
window = [[1.0, 2.0]]
step = 0
lower = -1.0
upper = 2.0
limit = 2.0
aim = 1.0
tolerance = 0.5
population = 8
budget = 24
seed = 17
'''


class ProjectReplay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.file = root / '实验.toml'
        self.data = root / 'windows.json'
        # 设计列 [x,2x] 的平方和为 10。alpha=1，预测第一列的原单位斜率为 10/11。
        values = [[[-1., -2.]], [[0., 0.]], [[1., 2.]]]
        self.input = dict(windows=values, targets=values, holdout=[[[2., 4.]]], mean=0., scale=1.,
                          fit_range=[0, 3], parameters=dict(pred_len=1, ml_params=dict(
                              alpha=1., fit_intercept=True, solver='svd')))
        self.data.write_bytes(json.dumps(self.input).encode())
        self.project = f'''schema_version=1
run_id="回放"
id="{_RIDGE}"
operation="train"
input="windows.json"
'''
        self.file.write_bytes((self.project + _SEARCH).encode())

    def native(self, limit, status):
        examples = Path(os.environ['ITS_SDK_EXAMPLES'])
        suffix = '.exe' if sys.platform == 'win32' else ''
        for args in ([examples / ('project_consumer' + suffix), self.file, str(limit)],
                     [examples.parent / ('industryts-rs' + suffix), 'run', self.file, '--memory-bytes', str(limit)]):
            result = subprocess.run(args, capture_output=True, env={**os.environ, 'PATH': ''})
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertEqual(result.stdout if status else result.stderr, b'')
            yield json.loads(result.stderr if status else result.stdout)

    def test_one_forward_per_generation_matches_an_independent_regression(self):
        limit = 8 << 20
        token = its.CancelToken(memory_bytes=limit)
        response = its.run(self.file, token=token)
        self.assertEqual(token.used_bytes, 0)
        self.assertEqual(token.copies['project_json']['count'], 1)
        self.assertGreater(token.compute_ns, 0)
        self.assertLessEqual(token.peak_bytes, limit)
        for other in self.native(limit, 0):
            self.assertEqual(response, other)
        manifest = response['manifest']
        self.assertEqual(manifest['run_id'], '回放')
        self.assertEqual(manifest['memory_bytes'], limit)
        self.assertEqual(manifest['input_sha256'], hashlib.sha256(self.data.read_bytes()).hexdigest())
        self.assertEqual(manifest['project_sha256'], hashlib.sha256(self.file.read_bytes()).hexdigest())
        self.assertAlmostEqual(response['outputs']['holdout_first_channel'][0][0], 20. / 11.)
        report = response['search']
        self.assertEqual((report['issued'], report['committed'], report['prediction_rows'],
                          report['prediction_calls'], report['calls']), (24, 24, 24, 3, 3))
        self.assertEqual(len(report['snapshots']), 3)
        self.assertEqual(len(report['events']), 24)
        for event in report['events']:
            x, y = event['x'], event['y']
            # 第二列固定为 2，只有第一列参与候选变化。
            self.assertAlmostEqual(y, (2. * x + 8.) / 11.)
            self.assertEqual(event['f'], [y, (x - 1.) * (x - 1.)])
            self.assertEqual((event['g'], event['h']), ([y - 2.], [y - 1.]))
            self.assertEqual(event['feasible'], y <= 2. and abs(y - 1.) <= .5)

    def reject(self, code, limit=8 << 20):
        token = its.CancelToken(memory_bytes=limit)
        with self.assertRaises(its.IndustryTSError) as error:
            its.run(str(self.file), token=token)
        self.assertEqual(token.used_bytes, 0)
        self.assertEqual(error.exception.code, code)
        for result in self.native(limit, 2):
            self.assertEqual(result, {k: getattr(error.exception, k) for k in ('code', 'field', 'origin', 'reason')})

    def test_quota_unsupported_history_and_incomplete_budget_have_identical_errors(self):
        self.reject('resource_exhausted', 1)
        self.file.write_bytes((self.project + _SEARCH.replace('budget = 24', 'budget = 23')).encode())
        self.reject('budget')
        self.file.write_bytes((self.project.replace(_RIDGE, 'time_series:forecasting:DLinear') + _SEARCH).encode())
        self.reject('unsupported_capability')
        self.data.unlink()
        for task in ('vendor.test:solver:custom', 'direct:preprocess:unregistered'):
            self.file.write_bytes(self.project.replace(_RIDGE, task).encode())
            self.reject('unknown_algorithm')

    def test_frozen_model_identity_and_payload_are_checked_before_prediction(self):
        base = Path(__file__).resolve().parents[2] / 'evidence/references'
        package = self.file.parent / 'synthetic-ridge-v1'
        shutil.copytree(base / 'ridge-v1', package)
        case = json.loads((base / 'synthetic.json').read_bytes())['items'][_RIDGE]['rank_deficient']
        self.data.write_bytes(json.dumps(case['inputs']).encode())
        config = self.project.replace('operation="train"', 'operation="load"')
        self.file.write_bytes((config + 'package="synthetic-ridge-v1"\n').encode())
        response = its.run(self.file)
        sha = hashlib.sha256((package / 'manifest.json').read_bytes()).hexdigest()
        self.assertEqual(response['manifest']['package_sha256'], sha)
        for other in self.native(response['manifest']['memory_bytes'], 0):
            self.assertEqual(other, response)
        with (package / 'weights.json').open('ab') as stream:
            stream.write(b' ')
        self.reject('invalid_package')

    def test_constant_response_is_not_a_candidate_capability(self):
        self.input['targets'] = [[[0., 0.]]] * 3
        self.data.write_bytes(json.dumps(self.input).encode())
        self.reject('candidate_insensitive')

    def test_interrupted_result_is_not_published_and_permits_are_released(self):
        token = its.CancelToken()
        path = self.file

        class InterruptedPath:
            def __fspath__(self):
                token.cancel()
                return str(path)

        with self.assertRaises(its.CancelledError):
            its.run(InterruptedPath(), token=token)
        self.assertEqual(token.used_bytes, 0)
        self.assertEqual(token.copies, {})
        with self.assertRaises(its.TimeoutError):
            its.run(self.file, token=its.CancelToken(timeout_ms=0))
