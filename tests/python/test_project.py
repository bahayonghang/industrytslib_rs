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
_RESPONSE = '''[response]
design = [[1.0, 0.0], [0.0, 1.0]]
labels = [1.0, 2.0]
'''
_SEARCH = _RESPONSE + '''[search]
feature = "action"
target = "history"
window = [[2.0, 1.0]]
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
        self.assertNotEqual(report['package_sha256'], manifest['package_sha256'])
        self.assertEqual((report['issued'], report['committed'], report['prediction_rows'],
                          report['prediction_calls'], report['calls']), (24, 24, 24, 3, 3))
        self.assertEqual(len(report['snapshots']), 3)
        self.assertEqual(len(report['events']), 24)
        for event in report['events']:
            x, y = event['x'], event['y']
            # 标定设计为单位阵。历史 2 的系数为 1/2，动作的系数为 1。
            self.assertEqual(y, 1. + x)
            self.assertEqual(event['f'], [y, (x - 1.) * (x - 1.)])
            self.assertEqual((event['g'], event['h']), ([y - 2.], [y - 1.]))
            self.assertEqual(event['feasible'], y <= 2. and abs(y - 1.) <= .5)

    def reject(self, code, limit=8 << 20, *, stage='configuration', run_id='回放', field=None, reason=None):
        token = its.CancelToken(memory_bytes=limit)
        with self.assertRaises(its.IndustryTSError) as error:
            its.run(str(self.file), token=token)
        self.assertEqual(token.used_bytes, 0)
        self.assertEqual(error.exception.code, code)
        self.assertEqual((error.exception.run_id, error.exception.stage), (run_id, stage))
        if field is not None:
            self.assertEqual(error.exception.field, field)
        if reason is not None:
            self.assertEqual(error.exception.reason, reason)
        for result in self.native(limit, 2):
            self.assertEqual(result, {k: v for k in ('code', 'field', 'origin', 'reason', 'stage', 'run_id')
                                      if (v := getattr(error.exception, k)) is not None})

    def test_quota_unsupported_history_and_incomplete_budget_have_identical_errors(self):
        self.reject('resource_exhausted', 1, stage='project', run_id=None)
        self.file.write_bytes((self.project + _SEARCH.replace('budget = 24', 'budget = 23')).encode())
        self.reject('budget', field='search.budget')
        dlinear = self.project.replace(_RIDGE, 'time_series:forecasting:DLinear')
        self.file.write_bytes((dlinear + _SEARCH).encode())
        self.reject('unsupported_capability', field='search')
        self.data.unlink()
        for model in (dlinear, self.project):
            for section, field in [(_RESPONSE, 'response'), (_SEARCH.removeprefix(_RESPONSE), 'search')]:
                with self.subTest(model=model, field=field):
                    self.file.write_bytes((model + section).encode())
                    self.reject('unsupported_capability', field=field)
        for old, new, code in [('budget = 24', 'budget = 23', 'budget'),
                               ('tolerance = 0.5', 'tolerance = -0.5', 'invalid_search'),
                               ('population = 8', 'population = 1', 'invalid_search'),
                               ('feature = "action"', 'feature = "history"', 'invalid_search'),
                               ('step = 0', 'step = 1', 'invalid_search'),
                               ('[[2.0, 1.0]]', '[[2.0]]', 'invalid_search'),
                               ('[1.0, 2.0]', '[1.0]', 'invalid_search')]:
            with self.subTest(option=old):
                self.file.write_bytes((self.project + _SEARCH.replace(old, new)).encode())
                self.reject(code)
        for run in ('一号', '二号'):
            self.file.write_bytes(self.project.replace('回放', run).encode())
            self.reject('read_input', stage='input', run_id=run, field='input')
        for task in ('vendor.test:solver:custom', 'direct:preprocess:unregistered'):
            self.file.write_bytes(self.project.replace(_RIDGE, task).encode())
            self.reject('unknown_algorithm')

    def test_repeated_input_keys_identify_the_key_without_disclosing_either_value(self):
        average = 'direct:preprocess:smooth_moving_average'
        dlinear = 'time_series:forecasting:DLinear'
        for model, stage, raw, field in [
            (_RIDGE, 'train', '{"scale":1,"scale":2}', 'scale'),
            (_RIDGE, 'train', '{"parameters":{"ml_params":{"alpha":1,"alpha":2}}}', 'parameters.ml_params.alpha'),
            (average, 'transform', '{"parameters":{"window_size":2,"window_size":"private"}}', 'parameters.window_size'),
            (average, 'transform', '{"values":{"a.b`c":[1],"a.b`c":[[]]}}', 'values.a.b`c'),
            (average, 'transform', '{"missing":{"x":[],"x":[]}}', 'missing.x'),
            (dlinear, 'train', '{"weights":{"a.bias":[0],"a.bias":"private"}}', 'weights.a.bias'),
        ]:
            with self.subTest(field=field):
                project = self.project.replace(_RIDGE, model).replace('"train"', f'"{stage}"')
                self.file.write_bytes(project.encode())
                self.data.write_bytes(raw.encode())
                self.reject('invalid_data', stage=stage, field=field, reason='项目输入字段重复')

    def test_unknown_fields_keep_the_whole_key_exactly_once(self):
        dlinear = 'time_series:forecasting:DLinear'
        for name in ('not_a_projection', 'weights', 'a.b`c', 'a`, expected `v'):
            with self.subTest(name=name):
                for model, group in [(dlinear, 'weights'), (_RIDGE, 'parameters')]:
                    self.file.write_bytes(self.project.replace(_RIDGE, model).encode())
                    self.data.write_bytes(json.dumps({group: {name: 'private'}}).encode())
                    self.reject('invalid_data', stage='train', field=f'{group}.{name}',
                                reason='项目输入含不支持的字段')
                self.file.write_bytes((self.project + _SEARCH + f'"{name}" = 2\n').encode())
                self.reject('unknown_field', stage='project', run_id=None, field=f'search.{name}')

    def test_solver_checks_integer_precision_and_exact_budget_before_workspaces(self):
        base = Path(__file__).resolve().parents[2] / 'evidence/references'
        solver = 'optimization:solver:NSGA2'
        for name, branch, operation in [('synthetic', 'fixed_population', 'fixed_population'),
                                        ('zdt1', 'synthetic_zdt1_2d', 'zdt1')]:
            cases = json.loads((base / (name + '.json')).read_bytes())['items'][solver]
            data = cases[branch]['inputs']
            self.file.write_bytes(self.project.replace(_RIDGE, solver).replace('"train"', f'"{operation}"').encode())
            if operation == 'fixed_population':
                data['tol_g'] = 2**53
                data['G'][0][0] = 2**53 + 1
                self.data.write_bytes(json.dumps(data).encode())
                self.reject('invalid_data', stage='solve', field='G[0][0]')
            else:
                data.update(population=8, evaluations_per_seed=1_000_001)
                self.data.write_bytes(json.dumps(data).encode())
                self.reject('budget', stage='solve', field='evaluations_per_seed')
                for population, budget, field in [(0, 8, 'population'), (8, 0, 'evaluations_per_seed')]:
                    data.update(population=population, evaluations_per_seed=budget)
                    self.data.write_bytes(json.dumps(data).encode())
                    self.reject('invalid_size', stage='solve', field=field)

    def test_full_event_budget_must_fit_before_opening_training_data(self):
        self.data.unlink()
        for count, budget in [(10**9, 10**9), (8, 10**9), (8, 2**60)]:
            with self.subTest(population=count, budget=budget):
                search = _SEARCH.replace('population = 8', f'population = {count}').replace('budget = 24', f'budget = {budget}')
                self.file.write_bytes((self.project + search).encode())
                self.reject('resource_exhausted', field='memory_bytes')

    def test_population_fits_the_distinct_floats_before_training_or_solving(self):
        self.data.unlink()
        for low, high, count, budget in [
            (1., 1.0000000000000002, 8, 24),
            (-1.0000000000000002, -1., 8, 24),
            (-5e-324, 5e-324, 4, 4),  # 两个非零数和一个零
            (1., 1.0000000000000002, 2, 4),  # 初代恰好放满，子代不能与父代重复
        ]:
            with self.subTest(low=low, high=high, count=count):
                search = _SEARCH.replace('lower = -1.0', f'lower = {low}').replace('upper = 2.0', f'upper = {high}')
                search = search.replace('population = 8', f'population = {count}').replace('budget = 24', f'budget = {budget}')
                self.file.write_bytes((self.project + search).encode())
                self.reject('invalid_search', field='search.population')

        solver = 'optimization:solver:NSGA2'
        project = self.project.replace(_RIDGE, solver).replace('"train"', '"zdt1"')
        self.file.write_bytes(project.encode())
        path = Path(__file__).resolve().parents[2] / 'evidence/references/zdt1.json'
        data = json.loads(path.read_bytes())['items'][solver]['synthetic_zdt1_2d']['inputs']
        data['bounds'] = [[.5, .5000000000000001]] * 2
        for count, budget in [(8, 24), (4, 8)]:
            data.update(population=count, evaluations_per_seed=budget)
            self.data.write_bytes(json.dumps(data).encode())
            self.reject('invalid_config', stage='solve', field='population')

        # 两列各两个取值，单代允许恰好四个候选。
        data.update(population=4, evaluations_per_seed=4)
        self.data.write_bytes(json.dumps(data).encode())
        limit = 8 << 20
        response = its.run(self.file, token=its.CancelToken(memory_bytes=limit))
        self.assertEqual([r['evaluations'] for r in response['outputs']['runs']], [4] * 5)
        for other in self.native(limit, 0):
            self.assertEqual(response, other)

    def test_solver_errors_locate_the_actual_missing_or_invalid_field(self):
        base = Path(__file__).resolve().parents[2] / 'evidence/references'
        solver = 'optimization:solver:NSGA2'
        project = self.project.replace(_RIDGE, solver)
        self.file.write_bytes(project.replace('"train"', '"fixed_population"').encode())
        fixed = json.loads((base / 'synthetic.json').read_bytes())['items'][solver]['fixed_population']['inputs']
        for target, key, path in [(fixed, 'tol_h', 'tol_h'), (fixed['config'], 'seed', 'config.seed')]:
            value = target.pop(key)
            self.data.write_bytes(json.dumps(fixed).encode())
            self.reject('invalid_data', stage='solve', field=path)
            target[key] = value

        self.file.write_bytes(project.replace('"train"', '"zdt1"').encode())
        data = json.loads((base / 'zdt1.json').read_bytes())['items'][solver]['synthetic_zdt1_2d']['inputs']
        for key in ('id', 'task', 'scope', 'device', 'precision', 'normalization', 'metric', 'direction', 'statistic'):
            self.data.write_bytes(json.dumps(dict(data, **{key: 'wrong'})).encode())
            self.reject('invalid_config', stage='solve', field=key)
        self.data.write_bytes(json.dumps(dict(data, max_absolute_degradation=-1)).encode())
        self.reject('invalid_config', stage='solve', field='max_absolute_degradation')
        for i, point in enumerate(([0, 11], [1, -1])):
            self.data.write_bytes(json.dumps(dict(data, reference_point=point)).encode())
            self.reject('invalid_config', stage='solve', field=f'reference_point[{i}]')

    def test_project_diagnostics_name_input_keys_not_internal_components(self):
        base = Path(__file__).resolve().parents[2] / 'evidence/references'
        cases = json.loads((base / 'synthetic.json').read_bytes())['items']

        def reject_changes(model, branch, operation, changes):
            project = self.project.replace(_RIDGE, model).replace('"train"', f'"{operation}"')
            if operation == 'load':
                project += 'package="unopened"\n'
            self.file.write_bytes(project.encode())
            data = cases[model][branch]['inputs']
            for path, bad, code in changes:
                with self.subTest(operation=operation, field=path):
                    target = data
                    *parents, key = path.split('.')
                    for name in parents:
                        target = target[name]
                    existed = key in target
                    saved = target.get(key)
                    target[key] = bad
                    self.data.write_bytes(json.dumps(data).encode())
                    if existed:
                        target[key] = saved
                    else:
                        del target[key]
                    stage = 'solve' if operation == 'fixed_population' else operation
                    self.reject(code, stage=stage, field=path)

        reject_changes('time_series:forecasting:DLinear', 'shared_7', 'train', [
            ('device', 'gpu', 'invalid_config'), ('dtype', 'float64', 'invalid_config'),
            ('config.task_name', 'unknown', 'invalid_config'), ('loss', 'mae', 'invalid_training'),
            ('optimizer.name', 'adam', 'invalid_training'), ('optimizer.lr', -1, 'invalid_training'),
            ('config.enc_in', 3, 'invalid_shape'), ('config.seq_len', 0, 'invalid_model'),
            ('config.pred_len', 0, 'invalid_model'), ('config.moving_avg', 2, 'invalid_model'),
            ('channels', ['a', 'a'], 'invalid_model'),
        ])
        for operation in ('load', 'train'):
            reject_changes(_RIDGE, 'rank_deficient', operation, [
                ('parameters.pred_len', 0, 'invalid_ridge'), ('scale', -1, 'invalid_ridge'),
                ('mean', 1e308, 'invalid_ridge'), ('parameters.ml_params.alpha', -1, 'invalid_ridge'),
            ])
        reject_changes('direct:preprocess:smooth_moving_average', 'simple', 'transform', [
            ('parameters.center', True, 'invalid_preprocess'),
            ('parameters.min_periods', 1, 'invalid_preprocess'),
            ('parameters.weights', [1], 'invalid_preprocess'),
            ('parameters.window_size', 0, 'invalid_preprocess'),
            ('parameters.unknown', 1, 'invalid_preprocess'),
            ('parameters.a`b', 1, 'invalid_preprocess'),
        ])
        reject_changes('optimization:solver:NSGA2', 'fixed_population', 'fixed_population', [
            ('tol_g', -1, 'invalid_constraint'), ('tol_h', -1, 'invalid_constraint'),
            ('config.pop_size', 0, 'invalid_config'), ('X', [], 'invalid_config'),
            ('F', [], 'invalid_config'), ('G', [], 'invalid_config'), ('H', [], 'invalid_config'),
        ])

    def test_automatic_difference_identifies_the_requested_entry_or_order(self):
        model = 'direct:preprocess:series_difference'
        project = self.project.replace(_RIDGE, model).replace('"train"', '"transform"')
        self.file.write_bytes(project.encode())
        path = Path(__file__).resolve().parents[2] / 'evidence/references/synthetic.json'
        frame = json.loads(path.read_bytes())['items'][model]['first']['inputs']
        entry = frame['entrypoint'].removesuffix('.difference') + '.auto_difference'
        for order in (1, None, 'auto'):
            with self.subTest(order=order):
                parameters = dict(frame['parameters'], order=order)
                if order is None:
                    del parameters['order']
                self.data.write_bytes(json.dumps(dict(frame, entrypoint=entry, parameters=parameters)).encode())
                self.reject('unsupported_preprocess', stage='transform', field='entrypoint')
        frame['parameters']['order'] = 'auto'
        self.data.write_bytes(json.dumps(frame).encode())
        self.reject('unsupported_preprocess', stage='transform', field='parameters.order')

    def test_parameter_decode_keeps_nested_names_separate_from_sdk_aliases(self):
        model = 'direct:preprocess:smooth_savgol'
        project = self.project.replace(_RIDGE, model).replace('"train"', '"transform"')
        self.file.write_bytes(project.encode())
        path = Path(__file__).resolve().parents[2] / 'evidence/references/synthetic.json'
        frame = json.loads(path.read_bytes())['items'][model]['full']['inputs']
        for name in ('mode', 'window', 'memory_bytes'):
            with self.subTest(name=name):
                data = dict(frame, parameters={**frame['parameters'], name: 'overflow'})
                raw = json.dumps(data).replace('"overflow"', '1e999')
                self.data.write_bytes(raw.encode())
                self.reject('invalid_preprocess', stage='transform', field=f'parameters.{name}')

    def test_invalid_action_values_point_to_the_offending_scalar_before_opening_data(self):
        self.data.unlink()
        for old, new, field in [
            ('upper = 2.0', 'upper = nan', 'search.upper'),
            ('lower = -1.0', 'lower = -inf', 'search.lower'),
            ('[[2.0, 1.0]]', '[[2.0, nan]]', 'search.window[0][1]'),
            ('[[1.0, 0.0]', '[[1.0, inf]', 'response.design[0][1]'),
            ('labels = [1.0, 2.0]', 'labels = [nan, 2.0]', 'response.labels[0]'),
            ('labels = [1.0, 2.0]', 'labels = [1.0]', 'response.labels'),
            ('budget = 24', 'budget = 0', 'search.budget'),
        ]:
            with self.subTest(field=field):
                self.file.write_bytes((self.project + _SEARCH.replace(old, new)).encode())
                self.reject('invalid_size' if field == 'search.budget' else 'invalid_search', field=field)

    def test_load_rejects_illegal_channels_before_reading_the_package(self):
        project = self.project.replace(_RIDGE, 'time_series:forecasting:DLinear')
        self.file.write_bytes((project.replace('"train"', '"load"') + 'package="missing"\n').encode())
        for names in ([], ['a', 'a'], ['a', ' ']):
            config = dict(seq_len=1, pred_len=1, moving_avg=1, individual=False, channels=names)
            self.data.write_bytes(json.dumps(dict(config=config, x=[[[1, 2]]])).encode())
            self.reject('invalid_model', stage='load', field='config.channels')

    def test_action_configuration_refuses_rounded_integers_before_training(self):
        for old, new, field in [('tolerance = 0.5', 'tolerance = 9007199254740993', 'search.tolerance'),
                                ('[[2.0, 1.0]]', '[[9007199254740993, 1]]', 'search.window[0][0]'),
                                ('[[1.0, 0.0]', '[[9007199254740993, 0]', 'response.design[0][0]'),
                                ('labels = [1.0, 2.0]', 'labels = [1, 9007199254740993]', 'response.labels[1]')]:
            self.file.write_bytes((self.project + _SEARCH.replace(old, new)).encode())
            self.reject('invalid_type', stage='project', run_id=None, field=field)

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
        self.reject('invalid_package', stage='load')

    def test_constant_response_is_not_a_candidate_capability(self):
        # 历史预测仍有变化，而标定标签只与历史有关，动作系数为零。
        self.file.write_bytes((self.project + _SEARCH.replace('labels = [1.0, 2.0]', 'labels = [1.0, 0.0]')).encode())
        self.reject('candidate_insensitive', stage='search')

    def test_integer_literals_cannot_round_across_project_boundaries(self):
        self.data.write_bytes(json.dumps(dict(self.input, mean=2**53 + 1)).encode())
        self.reject('invalid_data', stage='train', field='mean')
        base = Path(__file__).resolve().parents[2] / 'evidence/references'
        items = json.loads((base / 'synthetic.json').read_bytes())['items']
        dlinear = 'time_series:forecasting:DLinear'
        data = items[dlinear]['shared_7']['inputs']
        data['optimizer']['lr'] = 2**24 + 1
        self.file.write_bytes(self.project.replace(_RIDGE, dlinear).encode())
        self.data.write_bytes(json.dumps(data).encode())
        self.reject('invalid_data', stage='train', field='optimizer.lr')
        fill = 'direct:preprocess:impute_forward_fill'
        data = items[fill]['limited']['inputs']
        column = data['parameters']['columns'][0]
        index = data['missing'][column].index(False)
        data['values'][column][index] = 2**64 + 1
        self.file.write_bytes(self.project.replace(_RIDGE, fill).replace('"train"', '"transform"').encode())
        self.data.write_bytes(json.dumps(data).encode())
        self.reject('invalid_preprocess', stage='transform', field=f'values.{column}[{index}]')

    def test_derived_time_and_domain_errors_point_to_the_original_input(self):
        base = Path(__file__).resolve().parents[2] / 'evidence/references'
        items = json.loads((base / 'synthetic.json').read_bytes())['items']
        fill = 'direct:preprocess:impute_forward_fill'
        self.file.write_bytes(self.project.replace(_RIDGE, fill).replace('"train"', '"transform"').encode())
        data = items[fill]['limited']['inputs']
        time = data['constructor']['time_column']
        for bad in (data['values'][time][0], '2025-01-01T00:00:00.0000000001Z'):
            data['values'][time][1] = bad
            self.data.write_bytes(json.dumps(data).encode())
            self.reject('invalid_preprocess', stage='transform', field=f'values.{time}[1]')

        solver = 'optimization:solver:NSGA2'
        self.file.write_bytes(self.project.replace(_RIDGE, solver).replace('"train"', '"fixed_population"').encode())
        data = items[solver]['fixed_population']['inputs']
        for column in (0, 1):
            left, right = data['X'][:2]
            original = left[column], right[column]
            left[column], right[column] = -1e308, 1e308
            self.data.write_bytes(json.dumps(data).encode())
            self.reject('invalid_domain', stage='solve', field='X')
            left[column], right[column] = original

    def test_inexact_interpolation_distance_names_the_source_time_column(self):
        name = 'direct:preprocess:impute_linear'
        base = Path(__file__).resolve().parents[2] / 'evidence/references'
        data = json.loads((base / 'synthetic.json').read_bytes())['items'][name]['time']['inputs']
        data.update(constructor=dict(time_column='ts', missing_threshold=1.), columns=['ts', 'x'],
                    dtypes=['Int64', 'Float64'], values=dict(ts=[0, 1, 2**53 + 1], x=[1, None, 2]),
                    missing=dict(ts=[False] * 3, x=[False, True, False]), nan_indices={})
        data['parameters'].update(columns=['x'], consider_trend=True)
        self.file.write_bytes(self.project.replace(_RIDGE, name).replace('"train"', '"transform"').encode())
        self.data.write_bytes(json.dumps(data).encode())
        self.reject('invalid_preprocess', stage='transform', field='values.ts')

    def test_interrupted_result_is_not_published_and_permits_are_released(self):
        token = its.CancelToken()
        path = self.file

        class InterruptedPath:
            def __fspath__(self):
                token.cancel()
                return str(path)

        with self.assertRaises(its.CancelledError) as cancelled:
            its.run(InterruptedPath(), token=token)
        self.assertEqual((cancelled.exception.stage, cancelled.exception.run_id), ('project', None))
        self.assertEqual(token.used_bytes, 0)
        self.assertEqual(token.copies, {})
        with self.assertRaises(its.TimeoutError) as expired:
            its.run(self.file, token=its.CancelToken(timeout_ms=0))
        self.assertEqual((expired.exception.stage, expired.exception.run_id), ('project', None))
        self.assertIsNone(expired.exception.batch_id)
        self.assertIsNone(expired.exception.stats)

    def test_cancel_during_delivery_retains_the_native_run_id(self):
        token = its.CancelToken()
        # 仅在调用线程完成真实解码时取消，不靠计时猜测原生工作线程何时返回。
        def cancel_on_decode(frame, event, value):
            if event == 'return' and frame.f_code is json.loads.__code__:
                token.cancel()

        previous = sys.getprofile()
        sys.setprofile(cancel_on_decode)
        try:
            with self.assertRaises(its.CancelledError) as cancelled:
                its.run(self.file, token=token)
        finally:
            sys.setprofile(previous)
        exc = cancelled.exception
        self.assertEqual((exc.code, exc.stage, exc.run_id), ('cancelled', 'delivery', '回放'))
        self.assertEqual(token.copies['project_json']['count'], 1)
        self.assertEqual((token.active_calls, token.used_bytes), (0, 0))
