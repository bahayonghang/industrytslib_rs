"""只通过已安装 wheel 核验 cpu-9（#26）全部 7 个规范 ID 的关键分支、重载往返及取消/超时/拒绝语义。"""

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
RULES_PATH = EVIDENCE / 'rules/4.0.1-cpu-9.json'

DETERMINISTIC_CASES = (
    ('time_series:forecasting:FutureCVCondMambaMoEWorld', 'contract'),
    ('time_series:forecasting:FutureCVCondMambaMoEWorld', 'mixer_and_moe'),
    ('time_series:forecasting:FutureCVCondMambaMoEWorld', 'train_401'),
    ('time_series:forecasting:FutureCVDirectFusionWorldModel', 'contract'),
    ('time_series:forecasting:FutureCVDirectFusionWorldModel', 'train_401'),
    ('time_series:forecasting:FutureCVInvertedWorldModel', 'contract'),
    ('time_series:forecasting:FutureCVInvertedWorldModel', 'train_401'),
    ('time_series:forecasting:FutureCVMambaCrossAttnOnly', 'contract'),
    ('time_series:forecasting:FutureCVMambaCrossAttnOnly', 'mixer_and_ablation'),
    ('time_series:forecasting:FutureCVMambaCrossAttnOnly', 'train_401'),
    ('time_series:forecasting:FutureCVPaperAlignedWorldModel', 'contract'),
    ('time_series:forecasting:FutureCVPaperAlignedWorldModel', 'mixer_and_moe'),
    ('time_series:forecasting:FutureCVPaperAlignedWorldModel', 'train_401'),
    ('time_series:forecasting:FutureCVPaperAlignedWorldModelConcatFusion', 'contract'),
    ('time_series:forecasting:FutureCVPaperAlignedWorldModelConcatFusion', 'train_401'),
    ('time_series:forecasting:FutureCVPaperAlignedWorldModelOracleZeroed', 'contract'),
    ('time_series:forecasting:FutureCVPaperAlignedWorldModelOracleZeroed', 'train_401'),
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def _find_rule(
    book: dict[str, Any], name: str, task: str, field: str, unit: str, precision: str
) -> dict[str, Any] | None:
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
        raise AssertionError(
            f'无法唯一匹配容差：{name}/{task}/{field}/{resolved_unit}/{precision} (got {len(matches)})'
        )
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


class Cpu9Bindings(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.book = _load_json(RULES_PATH)
        cls.refs = _load_json(EVIDENCE / 'references/26.json')['items']

    def test_capabilities_remain_frozen(self) -> None:
        version = importlib.metadata.distribution('industrytslib-rs').version
        self.assertEqual(its.capabilities(), {'version': version, 'devices': ['cpu'], 'features': ['cpu']})
        self.assertIs(its.cpu9.run_future_cv_world, its.run_future_cv_world)
        self.assertNotIn('industrytslib', sys.modules)

    def test_all_7_canonical_ids_match_approved_rules(self) -> None:
        ticket = self.book['tickets']['26']
        precision = ticket['precision']
        for model_id, branch in DETERMINISTIC_CASES:
            with self.subTest(model_id=model_id, branch=branch):
                case = self.refs[model_id][branch]
                task = ticket['references']['synthetic']['cases'][model_id][branch]['task']
                bindings = ticket['bindings'][model_id]

                token = its.CancelToken(memory_bytes=256 << 20)
                request = {'id': model_id, 'scenario': 'synthetic', 'branch': branch, 'inputs': case['inputs']}
                actual = its.cpu9.run_future_cv_world(request, token=token)

                self.assertEqual(token.used_bytes, 0)
                self.assertEqual(token.active_calls, 0)
                self.assertGreater(token.compute_ns, 0)
                self.assertGreaterEqual(token.copies['cpu9_request_json']['count'], 1)
                self.assertGreaterEqual(token.copies['cpu9_response_json']['count'], 1)

                expected = case['outputs']
                self.assertEqual(expected.keys(), actual.keys())
                for field, exp_value in expected.items():
                    unit = bindings[field]
                    rule = _find_rule(self.book, model_id, task, field, unit, precision)
                    _check_value(exp_value, actual[field], field, rule)

                if branch.startswith('train_'):
                    self.assertEqual(actual['reloaded_test_main_pred'], actual['test_main_pred'])
                    self.assertEqual(actual['reloaded_test_quality_pred'], actual['test_quality_pred'])
                    self.assertEqual(actual['missing_key_error'], 'missing_key')

    def test_oracle_zeroed_rejects_respond_and_blocks_future_cv(self) -> None:
        model_id = 'time_series:forecasting:FutureCVPaperAlignedWorldModelOracleZeroed'
        contract = self.refs[model_id]['contract']
        token = its.CancelToken(memory_bytes=256 << 20)
        actual = its.cpu9.run_future_cv_world(
            {'id': model_id, 'scenario': 'synthetic', 'branch': 'contract', 'inputs': contract['inputs']},
            token=token,
        )
        self.assertEqual(token.used_bytes, 0)
        self.assertEqual(token.active_calls, 0)
        self.assertFalse(actual['respond_eligible'])
        self.assertTrue(actual['non_responsive_rejected'])
        self.assertFalse(actual['future_cv_sensitive'])
        self.assertTrue(actual['future_cv_grad_is_none'])
        self.assertTrue(actual['matches_parent_with_last_cv'])
        self.assertTrue(actual['shortcut_matches_parent_with_last_cv'])
        self.assertTrue(actual['shortcut_differs_from_all_zeros_cv'])
        self.assertEqual(actual['future_cv_pert_max_diff'], 0.0)

        train_case = self.refs[model_id]['train_401']
        train_actual = its.cpu9.run_future_cv_world(
            {'id': model_id, 'scenario': 'synthetic', 'branch': 'train_401', 'inputs': train_case['inputs']},
            token=token,
        )
        self.assertEqual(token.used_bytes, 0)
        self.assertTrue(train_actual['future_cv_grad_is_none'])
        self.assertEqual(train_actual['reloaded_test_main_pred'], train_actual['test_main_pred'])
        self.assertEqual(train_actual['reloaded_test_quality_pred'], train_actual['test_quality_pred'])
        self.assertEqual(train_actual['missing_key_error'], 'missing_key')

    def test_json_string_request_and_top_level_export(self) -> None:
        model_id = 'time_series:forecasting:FutureCVDirectFusionWorldModel'
        case = self.refs[model_id]['contract']
        token = its.CancelToken(memory_bytes=256 << 20)
        payload = json.dumps(
            {'id': model_id, 'scenario': 'synthetic', 'branch': 'contract', 'inputs': case['inputs']},
            ensure_ascii=False,
            allow_nan=False,
            separators=(',', ':'),
        )
        actual = its.run_future_cv_world(payload, token=token)
        self.assertEqual(token.used_bytes, 0)
        self.assertGreater(token.compute_ns, 0)
        self.assertEqual(actual['compute_layer'], case['outputs']['compute_layer'])
        self.assertFalse(actual['cuda_fast_path_used'])
        self.assertTrue(actual['respond_eligible'])
        self.assertTrue(actual['non_responsive_rejected'])

        default_out = its.run_future_cv_world(payload)
        self.assertEqual(default_out['compute_layer'], case['outputs']['compute_layer'])

    def test_precancelled_and_expired_token_raise_context_errors(self) -> None:
        case = self.refs['time_series:forecasting:FutureCVDirectFusionWorldModel']['contract']
        request = {
            'id': 'time_series:forecasting:FutureCVDirectFusionWorldModel',
            'scenario': 'synthetic',
            'branch': 'contract',
            'inputs': case['inputs'],
        }

        cancelled = its.CancelToken()
        cancelled.cancel()
        with self.assertRaises(its.CancelledError) as cancel_err:
            its.cpu9.run_future_cv_world(request, token=cancelled)
        self.assertEqual(cancel_err.exception.code, 'cancelled')
        self.assertEqual(cancelled.used_bytes, 0)
        self.assertEqual(cancelled.active_calls, 0)

        expired = its.CancelToken(timeout_ms=0)
        with self.assertRaises(its.TimeoutError) as timeout_err:
            its.cpu9.run_future_cv_world(request, token=expired)
        self.assertEqual(timeout_err.exception.code, 'deadline_exceeded')
        self.assertEqual(expired.used_bytes, 0)
        self.assertEqual(expired.active_calls, 0)

    def test_invalid_id_branch_and_payload_raise_sanitized_errors(self) -> None:
        token = its.CancelToken(memory_bytes=32 << 20)

        with self.assertRaises(its.ModelError) as model_err:
            its.cpu9.run_future_cv_world(
                {'id': 'unknown:id:SecretProbe', 'branch': 'contract', 'inputs': {}},
                token=token,
            )
        self.assertEqual(model_err.exception.code, 'invalid_model')
        self.assertNotIn('SecretProbe', str(model_err.exception))
        self.assertNotIn('SecretProbe', model_err.exception.reason)
        self.assertNotIn('SecretProbe', model_err.exception.origin)
        self.assertEqual(token.used_bytes, 0)

        with self.assertRaises(its.ConfigurationError) as branch_err:
            its.cpu9.run_future_cv_world(
                {
                    'id': 'time_series:forecasting:FutureCVDirectFusionWorldModel',
                    'scenario': 'synthetic',
                    'branch': '__secret_unknown_branch__',
                    'inputs': {},
                },
                token=token,
            )
        self.assertEqual(branch_err.exception.code, 'invalid_inputs')
        self.assertNotIn('__secret_unknown_branch__', str(branch_err.exception))
        self.assertNotIn('__secret_unknown_branch__', branch_err.exception.reason)
        self.assertEqual(token.used_bytes, 0)

        with self.assertRaises(its.ConfigurationError) as json_err:
            its.cpu9.run_future_cv_world('{invalid-json', token=token)
        self.assertEqual(json_err.exception.code, 'invalid_inputs')
        self.assertEqual(token.used_bytes, 0)

        with self.assertRaises(its.ConfigurationError) as top_err:
            its.cpu9.run_future_cv_world('[]', token=token)
        self.assertEqual(top_err.exception.code, 'invalid_inputs')
        self.assertEqual(token.used_bytes, 0)

        with self.assertRaises(ValueError):
            its.cpu9.run_future_cv_world(
                {
                    'id': 'time_series:forecasting:FutureCVDirectFusionWorldModel',
                    'branch': 'contract',
                    'inputs': {'x': [float('nan')]},
                },
                token=token,
            )
        self.assertEqual(token.used_bytes, 0)

    def test_resource_exhausted_and_bad_request_type(self) -> None:
        case = self.refs['time_series:forecasting:FutureCVDirectFusionWorldModel']['contract']
        request = {
            'id': 'time_series:forecasting:FutureCVDirectFusionWorldModel',
            'scenario': 'synthetic',
            'branch': 'contract',
            'inputs': case['inputs'],
        }
        tiny = its.CancelToken(memory_bytes=32)
        with self.assertRaises(its.ResourceError) as err:
            its.cpu9.run_future_cv_world(request, token=tiny)
        self.assertEqual(err.exception.code, 'resource_exhausted')
        self.assertEqual(tiny.used_bytes, 0)
        self.assertEqual(tiny.active_calls, 0)

        token = its.CancelToken(memory_bytes=32 << 20)
        with self.assertRaises(TypeError):
            its.cpu9.run_future_cv_world(123, token=token)  # type: ignore[arg-type]
