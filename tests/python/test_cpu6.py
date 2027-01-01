"""只通过已安装 wheel 核验 cpu-6（#22）全部 5 个规范 ID、简写解析及取消/拒绝语义。"""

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
RULES_PATH = EVIDENCE / 'rules/4.0.1-cpu-6.json'

DETERMINISTIC_CASES = (
    ('time_series:forecasting:Mamba', 'contract'),
    ('time_series:forecasting:Mamba', 'scan_and_chunk'),
    ('time_series:forecasting:MambaSimple', 'contract'),
    ('time_series:forecasting:MambaSimple', 'scan_and_chunk'),
    ('time_series:forecasting:PowerMamba', 'contract'),
    ('time_series:forecasting:PowerMamba', 'scan_and_chunk'),
    ('time_series:forecasting:iTransformer_Mamba_MOE', 'contract'),
    ('time_series:forecasting:iTransformer_Mamba_MOE', 'scan_and_moe'),
    ('time_series:soft_sensor:MambaSoftSensor', 'contract'),
    ('time_series:soft_sensor:MambaSoftSensor', 'scan_and_chunk'),
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def _find_rule(book: dict[str, Any], name: str, task: str, field: str, unit: str, precision: str) -> dict[str, Any] | None:
    if unit == 'exact':
        return None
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


class Cpu6Bindings(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.book = _load_json(RULES_PATH)
        cls.refs = _load_json(EVIDENCE / 'references/22.json')['items']

    def test_capabilities_remain_frozen(self) -> None:
        version = importlib.metadata.distribution('industrytslib-rs').version
        self.assertEqual(its.capabilities(), {'version': version, 'devices': ['cpu'], 'features': ['cpu']})
        self.assertNotIn('industrytslib', sys.modules)

    def test_all_5_canonical_ids_match_approved_rules(self) -> None:
        ticket = self.book['tickets']['22']
        precision = ticket['precision']
        for model_id, branch in DETERMINISTIC_CASES:
            with self.subTest(model_id=model_id, branch=branch):
                case = self.refs[model_id][branch]
                task = ticket['references']['synthetic']['cases'][model_id][branch]['task']
                bindings = ticket['bindings'][model_id]

                token = its.CancelToken(memory_bytes=64 << 20)
                request = {'id': model_id, 'scenario': 'synthetic', 'branch': branch, 'inputs': case['inputs']}
                actual = its.run_mamba(request, token=token)

                self.assertEqual(token.used_bytes, 0)
                self.assertGreater(token.compute_ns, 0)
                self.assertGreaterEqual(token.copies['cpu6_request_json']['count'], 1)
                self.assertGreaterEqual(token.copies['cpu6_response_json']['count'], 1)

                expected = case['outputs']
                self.assertEqual(expected.keys(), actual.keys())
                for field, exp_value in expected.items():
                    unit = bindings[field]
                    rule = _find_rule(self.book, model_id, task, field, unit, precision)
                    _check_value(exp_value, actual[field], field, rule)

    def test_short_aliases_resolve(self) -> None:
        for short, full in (
            ('Mamba', 'time_series:forecasting:Mamba'),
            ('MambaSoftSensor', 'time_series:soft_sensor:MambaSoftSensor'),
            ('iTransformer_Mamba_MOE', 'time_series:forecasting:iTransformer_Mamba_MOE'),
        ):
            with self.subTest(alias=short):
                case = self.refs[full]['contract']
                token = its.CancelToken(memory_bytes=64 << 20)
                actual = its.run_mamba(
                    {'id': short, 'scenario': 'synthetic', 'branch': 'contract', 'inputs': case['inputs']},
                    token=token,
                )
                self.assertEqual(token.used_bytes, 0)
                self.assertGreater(token.compute_ns, 0)
                self.assertEqual(actual['compute_layer'], case['outputs']['compute_layer'])
                self.assertFalse(actual['cuda_fast_path_used'])

    def test_precancelled_token_raises_cancelled_error(self) -> None:
        case = self.refs['time_series:forecasting:Mamba']['contract']
        request = {
            'id': 'time_series:forecasting:Mamba',
            'scenario': 'synthetic',
            'branch': 'contract',
            'inputs': case['inputs'],
        }
        token = its.CancelToken()
        token.cancel()
        with self.assertRaises(its.CancelledError):
            its.run_mamba(request, token=token)
        self.assertEqual(token.used_bytes, 0)

    def test_invalid_id_raises_industry_ts_error(self) -> None:
        token = its.CancelToken(memory_bytes=32 << 20)
        with self.assertRaises(its.IndustryTSError):
            its.run_mamba({'id': 'unknown:id:Nope', 'branch': 'contract', 'inputs': {}}, token=token)
        self.assertEqual(token.used_bytes, 0)

    def test_resource_exhausted_and_bad_request_type(self) -> None:
        case = self.refs['time_series:forecasting:Mamba']['contract']
        request = {
            'id': 'time_series:forecasting:Mamba',
            'scenario': 'synthetic',
            'branch': 'contract',
            'inputs': case['inputs'],
        }
        tiny = its.CancelToken(memory_bytes=32)
        with self.assertRaises(its.ResourceError):
            its.run_mamba(request, token=tiny)
        self.assertEqual(tiny.used_bytes, 0)

        token = its.CancelToken(memory_bytes=32 << 20)
        with self.assertRaises(TypeError):
            its.run_mamba(123, token=token)  # type: ignore[arg-type]
