"""只通过已安装 wheel 核验三票 cpu-3（#17 #20 #30）全部 10 个规范 ID、自由搜索协议及取消/拒绝语义。"""

import importlib.metadata
import json
import math
from statistics import median
import sys
import unittest
from pathlib import Path
from typing import Any

import industrytslib_rs as its

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'evidence'
RULES_PATH = EVIDENCE / 'rules/4.0.1-cpu-3.json'

DETERMINISTIC_CASES = (
    # (#17: 4 canonical IDs)
    (17, 'run_conv', 'time_series:soft_sensor:CNN', 'axis'),
    (17, 'run_conv', 'time_series:classification:CNN1D', 'contract'),
    (17, 'run_conv', 'time_series:forecasting:Forecasting_TCN', 'axis'),
    (17, 'run_conv', 'time_series:soft_sensor:TCN', 'axis'),
    # (#20: 5 canonical IDs)
    (20, 'run_future_cv', 'time_series:forecasting:FutureCVGRUEncDec', 'contract'),
    (20, 'run_future_cv', 'time_series:forecasting:FutureCVGRUFutureCVConcat', 'contract'),
    (20, 'run_future_cv', 'time_series:forecasting:FutureCVAdapterIRTransformer', 'contract'),
    (20, 'run_future_cv', 'time_series:forecasting:FutureCVAdapterPatchTST', 'contract'),
    (20, 'run_future_cv', 'direct:training:dual_input', 'loss_and_mask'),
    # (#30: 1 canonical ID)
    (30, 'run_pg_moead', 'direct:search:pg_moead_iepsilon', 'directions_and_neighbors'),
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def _find_rule(book: dict[str, Any], name: str, task: str, field: str, unit: str, precision: str) -> dict[str, Any] | None:
    if unit == 'exact':
        return None
    if name == 'direct:search:pg_moead_iepsilon':
        precision = 'float64'
    if unit == 'metric' and task not in ('classification', 'anomaly_detection'):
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


class Cpu3Bindings(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.book = _load_json(RULES_PATH)
        cls.refs = {n: _load_json(EVIDENCE / f'references/{n}.json')['items'] for n in (17, 20, 30)}

    def test_capabilities_remain_frozen(self) -> None:
        version = importlib.metadata.distribution('industrytslib-rs').version
        self.assertEqual(its.capabilities(), {'version': version, 'devices': ['cpu'], 'features': ['cpu']})
        self.assertNotIn('industrytslib', sys.modules)

    def test_all_10_canonical_ids_match_approved_rules(self) -> None:
        for issue, fn_name, model_id, branch in DETERMINISTIC_CASES:
            with self.subTest(issue=issue, model_id=model_id, branch=branch):
                case = self.refs[issue][model_id][branch]
                ticket = self.book['tickets'][str(issue)]
                task = ticket['references']['synthetic']['cases'][model_id][branch]['task']
                bindings = ticket['bindings'][model_id]
                precision = ticket['precision']

                token = its.CancelToken(memory_bytes=64 << 20)
                request = {'id': model_id, 'scenario': 'synthetic', 'branch': branch, 'inputs': case['inputs']}
                actual = getattr(its, fn_name)(request, token=token)

                self.assertEqual(token.used_bytes, 0)
                self.assertGreater(token.compute_ns, 0)
                self.assertGreaterEqual(token.copies['cpu3_request_json']['count'], 1)
                self.assertGreaterEqual(token.copies['cpu3_response_json']['count'], 1)

                if model_id == 'time_series:forecasting:FutureCVGRUEncDec':
                    self.assertFalse(actual['can_respond'])
                    self.assertFalse(actual['future_cv_sensitive'])

                expected = case['outputs']
                self.assertEqual(expected.keys(), actual.keys())
                for field, exp_value in expected.items():
                    unit = bindings[field]
                    rule = _find_rule(self.book, model_id, task, field, unit, precision)
                    _check_value(exp_value, actual[field], field, rule)

    def test_pg_moead_free_search_multiseed_meets_protocol(self) -> None:
        model_id = 'direct:search:pg_moead_iepsilon'
        case = self.refs[30][model_id]['free_search_multiseed']
        proto = self.book['statistics']['free_search_protocol']
        token = its.CancelToken(memory_bytes=64 << 20)
        actual = its.run_pg_moead(
            {'id': model_id, 'scenario': 'synthetic', 'branch': 'free_search_multiseed', 'inputs': case['inputs']},
            token=token,
        )
        self.assertEqual(token.used_bytes, 0)
        self.assertGreater(token.compute_ns, 0)
        self.assertEqual(actual['hv_reference_point'], proto['hv_reference_point'])
        ref_by_seed = {r['seed']: r for r in case['outputs']['free_runs']}
        act_by_seed = {r['seed']: r for r in actual['free_runs']}
        self.assertEqual(set(act_by_seed), set(proto['seeds']))
        hv_deltas = [act_by_seed[s]['hv'] - ref_by_seed[s]['hv'] for s in proto['seeds']]
        feas_deltas = [act_by_seed[s]['feasible_rate'] - ref_by_seed[s]['feasible_rate'] for s in proto['seeds']]
        self.assertGreaterEqual(float(median(hv_deltas)), -proto['max_hv_degradation'])
        self.assertGreaterEqual(float(median(feas_deltas)), -proto['max_feasible_rate_degradation'])

    def test_precancelled_token_raises_cancelled_error(self) -> None:
        case = self.refs[30]['direct:search:pg_moead_iepsilon']['directions_and_neighbors']
        request = {'id': 'direct:search:pg_moead_iepsilon', 'scenario': 'synthetic', 'branch': 'directions_and_neighbors', 'inputs': case['inputs']}
        for fn_name in ('run_conv', 'run_future_cv', 'run_pg_moead'):
            with self.subTest(fn=fn_name):
                token = its.CancelToken()
                token.cancel()
                with self.assertRaises(its.CancelledError):
                    getattr(its, fn_name)(request, token=token)
                self.assertEqual(token.used_bytes, 0)

    def test_invalid_id_raises_industry_ts_error(self) -> None:
        for fn_name in ('run_conv', 'run_future_cv', 'run_pg_moead'):
            with self.subTest(fn=fn_name):
                token = its.CancelToken(memory_bytes=32 << 20)
                with self.assertRaises(its.IndustryTSError):
                    getattr(its, fn_name)({'id': 'unknown:id:Nope', 'branch': 'contract', 'inputs': {}}, token=token)
                self.assertEqual(token.used_bytes, 0)
