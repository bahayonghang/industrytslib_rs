"""只通过已安装 wheel 核验六票 22 个规范 ID、#72 四个合成分支及取消/拒绝语义。"""

import importlib.metadata
import json
import math
import sys
import unittest
from pathlib import Path
from typing import Any

import industrytslib_rs as its

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'evidence'
RULES_PATH = EVIDENCE / 'rules/4.0.1-cpu-2.json'

CASES = (
    # (#18: 4 canonical IDs)
    (18, 'run_recurrent', 'time_series:forecasting:Forecasting_LSTM', 'long_term_forecast'),
    (18, 'run_recurrent', 'time_series:soft_sensor:VanillaLSTM', 'layer'),
    (18, 'run_recurrent', 'time_series:soft_sensor:GRU', 'bidirectional'),
    (18, 'run_recurrent', 'time_series:forecasting:Linear', 'long_term_forecast'),
    # (#19: 3 canonical IDs)
    (19, 'run_attention', 'time_series:forecasting:PatchTST', 'long_401'),
    (19, 'run_attention', 'time_series:forecasting:Transformer', 'long_401'),
    (19, 'run_attention', 'time_series:forecasting:iTransformer', 'long_401'),
    # (#29: 5 canonical IDs)
    (29, 'run_trajectory', 'direct:trajectory:fixed_basis', 'bspline'),
    (29, 'run_trajectory', 'direct:trajectory:nurbs', 'move_blocking'),
    (29, 'run_trajectory', 'direct:search:keep_last', 'nominal'),
    (29, 'run_trajectory', 'direct:search:rule_smoothing', 'nominal'),
    (29, 'run_trajectory', 'direct:world:virtual_tracking', 'one_step'),
    # (#34: 6 canonical IDs)
    (34, 'run_regression', 'MLTrainer:regressor:ElasticNet', 'default_kfold'),
    (34, 'run_regression', 'MLTrainer:regressor:Lasso', 'default_kfold'),
    (34, 'run_regression', 'MLTrainer:regressor:KNeighbors', 'weighted'),
    (34, 'run_regression', 'MLTrainer:regressor:LinearRegression', 'rank_deficient'),
    (34, 'run_regression', 'MLTrainer:regressor:SVR', 'rbf'),
    (34, 'run_regression', 'direct:external:pls', 'control_summary'),
    # (#35: 4 canonical IDs)
    (35, 'run_ensemble', 'MLTrainer:regressor:ExtraTrees', 'seed_17'),
    (35, 'run_ensemble', 'MLTrainer:regressor:GradientBoosting', 'seed_17'),
    (35, 'run_ensemble', 'MLTrainer:regressor:HistGradientBoosting', 'seed_17'),
    (35, 'run_ensemble', 'MLTrainer:regressor:RandomForest', 'seed_17'),
    # (#72: 4 synthetic monitoring branches)
    (72, 'run_monitoring', None, 'rolling'),
    (72, 'run_monitoring', None, 'events'),
    (72, 'run_monitoring', None, 'drift'),
    (72, 'run_monitoring', None, 'consumer'),
)

ENSEMBLE_IDS = {
    'MLTrainer:regressor:ExtraTrees',
    'MLTrainer:regressor:GradientBoosting',
    'MLTrainer:regressor:HistGradientBoosting',
    'MLTrainer:regressor:RandomForest',
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def _find_rule(book: dict[str, Any], name: str | None, task: str, field: str, unit: str, precision: str) -> dict[str, Any] | None:
    if unit == 'exact':
        return None
    if (name == 'direct:external:pls' and field in ('summary', 'medians')
            or name in ENSEMBLE_IDS and unit == 'metric'
            or name == 'MLTrainer:regressor:HistGradientBoosting' and field == 'negative_gradient'):
        precision = 'float32'
    if task == 'delayed_labels' and unit in ('sample', 'metric'):
        resolved_unit = 'kPa'
    elif unit == 'metric' and task not in ('classification', 'anomaly_detection'):
        resolved_unit = 'synthetic'
    elif name is None and task == 'regressor' and field == 'coefficient':
        resolved_unit = 'synthetic'
    else:
        resolved_unit = 'synthetic' if unit == 'sample' else unit
    matches = [
        r for r in book['rules']
        if r['id'] == name
        and r['task'] == task
        and r['output'] == field
        and r['precision'] == precision
        and r['device'] == 'cpu'
        and r['unit'] == resolved_unit
    ]
    if len(matches) != 1:
        raise AssertionError(f'无法唯一匹配容差：{name}/{task}/{field}/{resolved_unit}/{precision} (got {len(matches)})')
    return matches[0]


def _check_value(expected: Any, actual: Any, path: str, rule: dict[str, Any] | None) -> None:
    if type(expected) is not type(actual):
        raise AssertionError(f'类型不一致 {path}: {type(expected).__name__} vs {type(actual).__name__}')
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise AssertionError(f'字段集合不一致 {path}: {sorted(expected.keys() ^ actual.keys())}')
        for key, value in expected.items():
            _check_value(value, actual[key], f'{path}.{key}', rule)
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            raise AssertionError(f'长度不一致 {path}: {len(expected)} vs {len(actual)}')
        for idx, (left, right) in enumerate(zip(expected, actual)):
            _check_value(left, right, f'{path}[{idx}]', rule)
    elif type(expected) is float:
        if not math.isfinite(expected) or not math.isfinite(actual):
            raise AssertionError(f'非有限浮点值 {path}')
        if rule is None:
            if expected != actual:
                raise AssertionError(f'精确浮点不一致 {path}: {expected!r} vs {actual!r}')
        else:
            delta = abs(expected - actual)
            limit = rule['atol'] + rule['rtol'] * abs(expected)
            if delta > limit:
                raise AssertionError(f'数值超差 {path}: delta={delta:e} > limit={limit:e}')
    elif expected != actual:
        raise AssertionError(f'精确项不一致 {path}: {expected!r} vs {actual!r}')


class Cpu2Bindings(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.book = _load_json(RULES_PATH)
        cls.refs = {n: _load_json(EVIDENCE / f'references/{n}.json')['items'] for n in (18, 19, 29, 34, 35, 72)}

    def test_capabilities_remain_frozen(self) -> None:
        version = importlib.metadata.distribution('industrytslib-rs').version
        self.assertEqual(its.capabilities(), {'version': version, 'devices': ['cpu'], 'features': ['cpu']})
        self.assertNotIn('industrytslib', sys.modules)

    def test_all_22_canonical_ids_and_4_monitoring_branches_match_approved_rules(self) -> None:
        for issue, fn_name, model_id, branch in CASES:
            with self.subTest(issue=issue, model_id=model_id, branch=branch):
                lookup = 'synthetic' if issue == 72 else model_id
                case = self.refs[issue][lookup][branch]
                ticket = self.book['tickets'][str(issue)]
                task = ticket['references']['synthetic']['cases'][lookup][branch]['task']
                binding_key = 'monitoring' if issue == 72 else model_id
                bindings = ticket['bindings'][binding_key]
                precision = ticket['precision']

                token = its.CancelToken(memory_bytes=64 << 20)
                request = {'id': model_id, 'scenario': 'synthetic', 'branch': branch, 'inputs': case['inputs']}
                actual = getattr(its, fn_name)(request, token=token)

                self.assertEqual(token.used_bytes, 0)
                self.assertGreater(token.compute_ns, 0)
                self.assertGreaterEqual(token.copies['cpu2_request_json']['count'], 1)
                self.assertGreaterEqual(token.copies['cpu2_response_json']['count'], 1)

                expected = case['outputs']
                self.assertEqual(expected.keys(), actual.keys())
                for field, exp_value in expected.items():
                    unit = bindings[field]
                    rule = _find_rule(self.book, model_id, task, field, unit, precision)
                    _check_value(exp_value, actual[field], field, rule)

    def test_precancelled_token_raises_cancelled_error(self) -> None:
        case = self.refs[72]['synthetic']['rolling']
        request = {'id': None, 'scenario': 'synthetic', 'branch': 'rolling', 'inputs': case['inputs']}
        for fn_name in ('run_recurrent', 'run_attention', 'run_trajectory', 'run_regression', 'run_ensemble', 'run_monitoring'):
            with self.subTest(fn=fn_name):
                token = its.CancelToken()
                token.cancel()
                with self.assertRaises(its.CancelledError):
                    getattr(its, fn_name)(request, token=token)
                self.assertEqual(token.used_bytes, 0)

    def test_bare_lstm_forecasting_is_rejected(self) -> None:
        case = self.refs[18]['time_series:forecasting:Forecasting_LSTM']['long_term_forecast']
        token = its.CancelToken(memory_bytes=32 << 20)
        request = {'id': 'LSTM', 'scenario': 'synthetic', 'branch': 'long_term_forecast', 'inputs': case['inputs']}
        with self.assertRaises(its.IndustryTSError):
            its.run_recurrent(request, token=token)
        self.assertEqual(token.used_bytes, 0)
