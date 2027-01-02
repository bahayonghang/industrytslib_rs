"""按预批表核对 SDK 产物。这里只裁定指定算子或分支，不更新迁移清单。"""

import math
import re
from collections import Counter, defaultdict
from statistics import median
from typing import NamedTuple

from casebook import VERSION as CPU2_VERSION, scope as cpu2_scope
from casebook_cpu3 import STOCHASTIC as CPU3_STOCHASTIC, VERSION as CPU3_VERSION, scope as cpu3_scope
from casebook_cpu4 import VERSION as CPU4_VERSION, scope as cpu4_scope
from casebook_cpu5 import VERSION as CPU5_VERSION, scope as cpu5_scope
from casebook_cpu6 import VERSION as CPU6_VERSION, scope as cpu6_scope
from casebook_cpu7 import VERSION as CPU7_VERSION, scope as cpu7_scope
from casebook_cpu8 import VERSION as CPU8_VERSION, scope as cpu8_scope
from casebook_cpu9 import VERSION as CPU9_VERSION, scope as cpu9_scope
from evidence import difference, digest, load, missing_field, numerical_rule, preapproved
from freeze import DL, NSGA, RIDGE, SCAN
from measure import PLATFORMS, statistics
from provenance import committed
from ridge_import import IMPORT, verify_conversion
from rules import VERSION
from zdt1 import assess

PREPROCESS = ('direct:preprocess:impute_forward_fill', 'direct:preprocess:series_difference',
              'direct:preprocess:smooth_moving_average')

CLEANING = tuple('direct:preprocess:' + name for name in (
    'impute_linear', 'impute_spline', 'outlier_iqr', 'outlier_zscore', 'smooth_gaussian_kernel',
    'smooth_loess', 'smooth_median', 'smooth_quantile', 'smooth_savgol', 'smooth_spline'))


class Ticket(NamedTuple):
    ids: tuple
    package: str
    example: str
    capability: str
    features: tuple = ()


P1_TICKETS = {4: Ticket(PREPROCESS, 'its-preprocess', 'preprocess_reference', 'preprocess'),
              5: Ticket(CLEANING, 'its-preprocess', 'clean_reference', 'preprocess'),
              10: Ticket((RIDGE,), 'its-models', 'ridge_reference', 'train_predict', ('ridge',)),
              11: Ticket((DL,), 'its-train', 'dlinear_reference', 'train_predict', ('dlinear',)),
              13: Ticket((NSGA,), 'its-opt', 'solver_reference', 'solve'),
              14: Ticket((SCAN,), 'its-nn', 'scan_reference', 'selective_scan')}
CPU2_TICKETS = {
    18: Ticket((
        'time_series:forecasting:Forecasting_LSTM', 'time_series:soft_sensor:VanillaLSTM',
        'time_series:soft_sensor:GRU', 'time_series:forecasting:Linear',
    ), 'its-train', 'recurrent_reference', 'train_predict', ('recurrent',)),
    19: Ticket((
        'time_series:forecasting:Transformer', 'time_series:forecasting:iTransformer',
        'time_series:forecasting:PatchTST',
    ), 'its-train', 'attention_reference', 'train_predict', ('attention',)),
    29: Ticket((
        'direct:trajectory:fixed_basis', 'direct:trajectory:nurbs', 'direct:search:keep_last',
        'direct:search:rule_smoothing', 'direct:world:virtual_tracking',
    ), 'its-decision', 'trajectory_reference', 'decide', ('ridge',)),
    34: Ticket((
        'MLTrainer:regressor:ElasticNet', 'MLTrainer:regressor:Lasso', 'MLTrainer:regressor:KNeighbors',
        'MLTrainer:regressor:LinearRegression', 'MLTrainer:regressor:SVR', 'direct:external:pls',
    ), 'its-models', 'regression_reference', 'train_predict', ('regression',)),
    35: Ticket((
        'MLTrainer:regressor:ExtraTrees', 'MLTrainer:regressor:GradientBoosting',
        'MLTrainer:regressor:HistGradientBoosting', 'MLTrainer:regressor:RandomForest',
    ), 'its-models', 'ensemble_reference', 'train_predict', ('ensemble',)),
    72: Ticket((), 'its-runtime', 'monitoring_reference', 'monitoring', ('monitoring',)),
}
CPU3_TICKETS = {
    17: Ticket((
        'time_series:soft_sensor:CNN', 'time_series:classification:CNN1D',
        'time_series:forecasting:Forecasting_TCN', 'time_series:soft_sensor:TCN',
    ), 'its-train', 'conv_reference', 'train_predict', ('conv',)),
    20: Ticket((
        'time_series:forecasting:FutureCVGRUEncDec',
        'time_series:forecasting:FutureCVGRUFutureCVConcat',
        'time_series:forecasting:FutureCVAdapterIRTransformer',
        'time_series:forecasting:FutureCVAdapterPatchTST',
        'direct:training:dual_input',
    ), 'its-train', 'future_cv_reference', 'train_predict', ('future-cv',)),
    30: Ticket((
        'direct:search:pg_moead_iepsilon',
    ), 'its-decision', 'pg_moead_reference', 'search', ('pg-moead',)),
}
CPU4_TICKETS = {
    23: Ticket((
        'time_series:forecasting:FreqMoE',
        'time_series:forecasting:WaveForM',
        'time_series:forecasting:WaveForMSharedAdjacency',
        'time_series:forecasting:WaveMOE',
        'time_series:forecasting:MTWaveMOE',
        'time_series:forecasting:WPMixer',
    ), 'its-train', 'frequency_reference', 'train_predict', ('frequency',)),
}
CPU5_TICKETS = {
    27: Ticket((
        'time_series:fusion:OAMNet',
        'time_series:fusion:WaFiNet',
        'time_series:fusion:WaFiNetControlOnly',
        'time_series:fusion:WaFiNetV2',
    ), 'its-train', 'fusion_reference', 'train_predict', ('fusion',)),
}
CPU6_TICKETS = {
    22: Ticket((
        'time_series:forecasting:Mamba',
        'time_series:forecasting:MambaSimple',
        'time_series:soft_sensor:MambaSoftSensor',
        'time_series:forecasting:PowerMamba',
        'time_series:forecasting:iTransformer_Mamba_MOE',
    ), 'its-train', 'mamba_reference', 'train_predict', ('mamba',)),
}
CPU7_TICKETS = {
    24: Ticket((
        'time_series:forecasting:MTMambaBase',
        'time_series:forecasting:MTMambaDWT',
        'time_series:forecasting:MTMambaMoE',
        'time_series:forecasting:MTMambaRevIN',
        'time_series:forecasting:MTWaveMamba',
        'time_series:forecasting:MTWaveMambaMOE',
        'time_series:forecasting:QCMTWaveSME',
        'time_series:forecasting:WaveMamba',
    ), 'its-train', 'multiscale_mamba_reference', 'train_predict', ('mamba', 'multiscale-mamba')),
}
CPU8_TICKETS = {
    25: Ticket((
        'time_series:forecasting:DAG',
        'time_series:forecasting:FutureCVAdapterTimeMixer',
        'time_series:forecasting:GCGNet',
        'time_series:forecasting:GTFTS',
        'time_series:forecasting:LFCondMambaMoEWorld',
        'time_series:forecasting:LFCondPatchTSTWorld',
        'time_series:forecasting:LFCondTimeMixerWorld',
        'time_series:forecasting:TimeMixer',
    ), 'its-train', 'graph_lf_world_reference', 'train_predict', (
        'attention', 'future-cv', 'graph-lf-world', 'mamba', 'multiscale-mamba',
    )),
}
CPU9_TICKETS = {
    26: Ticket((
        'time_series:forecasting:FutureCVCondMambaMoEWorld',
        'time_series:forecasting:FutureCVDirectFusionWorldModel',
        'time_series:forecasting:FutureCVInvertedWorldModel',
        'time_series:forecasting:FutureCVMambaCrossAttnOnly',
        'time_series:forecasting:FutureCVPaperAlignedWorldModel',
        'time_series:forecasting:FutureCVPaperAlignedWorldModelConcatFusion',
        'time_series:forecasting:FutureCVPaperAlignedWorldModelOracleZeroed',
    ), 'its-train', 'future_cv_world_reference', 'train_predict', (
        'attention', 'future-cv', 'future-cv-world', 'graph-lf-world', 'mamba', 'multiscale-mamba',
    )),
}
TICKETS = {**P1_TICKETS, **CPU2_TICKETS, **CPU3_TICKETS, **CPU4_TICKETS, **CPU5_TICKETS, **CPU6_TICKETS, **CPU7_TICKETS, **CPU8_TICKETS, **CPU9_TICKETS}
SDK_VERSION = '0.1.0'
ZDT1 = 'synthetic_zdt1_2d'
ZDT1_SHA = '753d0957632f865ec1b0dd47dc9996f495db79fb8e4874cb2c6c528a096cebb5'


def allowed_tasks(book, number):
    ticket = book['tickets'][str(number)]
    tasks = {}
    for entry in ticket['references'].values():
        for lookup, branches in entry['cases'].items():
            name = None if number == 72 else lookup
            bucket = tasks.setdefault(name, set())
            for item in branches.values():
                bucket.add(item['task'])
    return tasks


def workload(branch, inputs, *, issue=None):
    if issue in CPU9_TICKETS:
        for key, unit in (('values', 'rows'), ('x', 'windows'), ('x_hist', 'windows')):
            if isinstance(inputs.get(key), list) and inputs[key]:
                return len(inputs[key]), unit
        return 1, 'rows'
    if issue in CPU8_TICKETS:
        for key, unit in (('values', 'rows'), ('x', 'windows'), ('x_hist', 'windows')):
            if isinstance(inputs.get(key), list) and inputs[key]:
                return len(inputs[key]), unit
        return 1, 'rows'
    if issue in CPU7_TICKETS:
        for key, unit in (('values', 'rows'), ('x', 'windows')):
            if isinstance(inputs.get(key), list) and inputs[key]:
                return len(inputs[key]), unit
        return 1, 'rows'
    if issue in CPU6_TICKETS:
        for key, unit in (('values', 'rows'), ('x', 'windows')):
            if isinstance(inputs.get(key), list) and inputs[key]:
                return len(inputs[key]), unit
        return 1, 'rows'
    if issue in CPU5_TICKETS:
        for key, unit in (('values', 'rows'), ('x_control', 'windows'), ('x_time_even', 'windows'), ('x_time', 'windows')):
            if isinstance(inputs.get(key), list) and inputs[key]:
                return len(inputs[key]), unit
        return 1, 'rows'
    if issue in CPU4_TICKETS:
        for key, unit in (('values', 'rows'), ('x_enc', 'windows'), ('x', 'windows')):
            if isinstance(inputs.get(key), list) and inputs[key]:
                return len(inputs[key]), unit
        return 1, 'rows'
    if issue in CPU3_TICKETS:
        if issue == 30:
            if branch == 'free_search_multiseed':
                return len(inputs['seeds']) * inputs['budget_per_seed'], 'evaluations'
            if 'bootstrap_thetas' in inputs and 'children_thetas' in inputs:
                return len(inputs['bootstrap_thetas']) + sum(len(g) for g in inputs['children_thetas']), 'evaluations'
            if isinstance(inputs.get('current_point'), list) and inputs['current_point']:
                return len(inputs['current_point']), 'rows'
            return 1, 'rows'
        for key, unit in (('values', 'rows'), ('x', 'windows'), ('x_hist', 'windows'), ('preds', 'rows')):
            if isinstance(inputs.get(key), list) and inputs[key]:
                return len(inputs[key]), unit
        return 1, 'rows'
    if issue in CPU2_TICKETS:
        if isinstance(inputs.get('values'), list) and inputs['values']:
            return len(inputs['values']), 'rows'
        if isinstance(inputs.get('x'), list) and inputs['x']:
            return len(inputs['x']), 'windows'
        if isinstance(inputs.get('design'), list) and inputs['design']:
            return len(inputs['design']), 'rows'
        if isinstance(inputs.get('windows'), list) and inputs['windows']:
            return len(inputs['windows']), 'windows'
        if isinstance(inputs.get('events'), list) and inputs['events']:
            return len(inputs['events']), 'rows'
        if isinstance(inputs.get('rows'), list) and inputs['rows']:
            return len(inputs['rows']), 'rows'
        if isinstance(inputs.get('reference_curve'), list) and inputs['reference_curve']:
            return len(inputs['reference_curve']), 'steps'
        if isinstance(inputs.get('current_point'), list) and inputs['current_point']:
            return len(inputs['current_point']), 'rows'
        return 1, 'rows'
    if branch in ('rank_deficient', IMPORT):
        return len(inputs['windows']) + len(inputs['holdout']), 'windows'
    if branch.startswith(('individual_', 'shared_')):
        return len(inputs['x']), 'windows'
    if branch == ZDT1:
        return len(inputs['seeds']) * inputs['evaluations_per_seed'], 'evaluations'
    if branch == 'fixed_population':
        return len(inputs['X']), 'proposals'
    if branch == 'selective_scan':
        return len(inputs['x'][0]), 'steps'
    return len(inputs['values'][inputs['columns'][0]]), 'rows'


def _scan_order(path, blocks):
    # A、D 不带时间轴。前向按采样步定位，反传先报告局部梯度，再看参数汇总。
    mode, _, tensor = path.partition('.')
    name, _, axes = tensor.partition('[')
    field, _, member = name.partition('.')
    if not field or field == 'scan_inputs' and member in ('', 'A', 'D'):
        return 0, -1, 0
    # 整组缺失时，以组内最早的采样步为准。两个模式使用各自的块起点。
    index = re.match(r'0\]\[(\d+)\]', axes)
    step = int(index[1]) if index else 0
    if field == 'block_initial_states':
        lengths = (sum(blocks),) if mode == 'whole' else blocks
        return 0, sum(lengths[:step]), 0
    if field in ('scan_inputs', 'states', 'prediction'):
        return 0, step, {'scan_inputs': 1, 'states': 2, 'prediction': 3}[field]
    if field in ('final_state', 'loss'):
        return 1, 0, int(field == 'loss')
    if field in ('state_gradients', 'scan_gradients', 'input_gradient') and member not in ('A', 'D'):
        return 2, step, int(field != 'state_gradients')
    return 3, 0, int(field == 'updated_weights')


def _evaluate_cpu2(book, issue, name, scenario, case, outputs, task, stamp):
    if not preapproved(book, stamp):
        return 'difference_only', None
    ticket = book['tickets'][str(issue)]
    binding_key = 'monitoring' if issue == 72 else name
    bindings = ticket['bindings'][binding_key]
    precision = ticket['precision']
    ref = case['outputs']
    if not isinstance(outputs, dict):
        return 'failed', {'max_abs': {}, 'first_difference': 'outputs'}
    maximum = {}
    first = missing_field(ref, outputs, '', None)
    for field, expected in ref.items():
        if field not in outputs:
            continue
        unit = bindings.get(field)
        if not isinstance(unit, str) or not unit:
            raise ValueError(f'输出未绑定：{binding_key}/{field}')
        target = cpu2_scope(name, task, field, unit, scenario, precision)
        if target is None:
            issue_path = difference(expected, outputs[field], field, None, maximum, None)
        else:
            rule = numerical_rule(book, target)
            if rule is None:
                raise ValueError(f'没有唯一的预批档位：{target}')
            issue_path = difference(expected, outputs[field], field, rule, maximum, None)
        if issue_path and not first:
            first = issue_path
    return ('failed' if first else 'passed'), {'max_abs': maximum, 'first_difference': first}


def _evaluate_cpu3_stochastic(book, case, outputs):
    try:
        proto = book['statistics']['free_search_protocol']
        expected_keys = {'free_runs', 'free_median_hv', 'free_median_feasible_rate', 'hv_reference_point'}
        if not isinstance(outputs, dict) or set(outputs) != expected_keys:
            raise ValueError('自由搜索输出键不符')
        if outputs['hv_reference_point'] != proto['hv_reference_point']:
            raise ValueError('超体积参考点不符')
        runs = outputs['free_runs']
        seeds = proto['seeds']
        if not isinstance(runs, list) or len(runs) != len(seeds):
            raise ValueError('自由搜索种子数不符')
        actual_by_seed = {}
        for run in runs:
            if not isinstance(run, dict):
                raise ValueError('单次运行记录须为对象')
            seed = run['seed']
            if type(seed) is not int or seed not in seeds or seed in actual_by_seed:
                raise ValueError('种子不符或重复')
            evals = run['evaluations']
            unique = run['unique']
            duplicates = run['duplicates']
            cache_hits = run['cache_hits']
            model_rows = run['model_rows']
            feas = run['feasible_rate']
            best_score = run['best_score']
            hv = run['hv']
            if type(evals) is not int or evals != proto['budget_per_seed']:
                raise ValueError('评价预算不符')
            if type(unique) is not int or not (1 <= unique <= evals):
                raise ValueError('唯一解计数非法')
            if type(duplicates) is not int or duplicates != evals - unique:
                raise ValueError('重复解计数不符')
            if type(cache_hits) is not int or cache_hits != 0:
                raise ValueError('缓存命中计数须为 0')
            if type(model_rows) is not int or model_rows != evals:
                raise ValueError('模型行数与评价数不符')
            if type(feas) not in (int, float) or not math.isfinite(feas) or not (0.0 <= feas <= 1.0):
                raise ValueError('可行率非法')
            if type(best_score) not in (int, float) or not math.isfinite(best_score):
                raise ValueError('最优评分非有限')
            if type(hv) not in (int, float) or not math.isfinite(hv) or hv < 0.0:
                raise ValueError('超体积非法')
            actual_by_seed[seed] = run
        if actual_by_seed.keys() != set(seeds):
            raise ValueError('未返回所有预登记种子')
        med_hv = float(median(r['hv'] for r in runs))
        med_feas = float(median(r['feasible_rate'] for r in runs))
        if (type(outputs['free_median_hv']) not in (int, float)
                or not math.isfinite(outputs['free_median_hv'])
                or abs(float(outputs['free_median_hv']) - med_hv) > 1e-12):
            raise ValueError('free_median_hv 与逐种子结果中位数不符')
        if (type(outputs['free_median_feasible_rate']) not in (int, float)
                or not math.isfinite(outputs['free_median_feasible_rate'])
                or abs(float(outputs['free_median_feasible_rate']) - med_feas) > 1e-12):
            raise ValueError('free_median_feasible_rate 与逐种子结果中位数不符')
        ref_by_seed = {r['seed']: r for r in case['outputs']['free_runs']}
        by_seed = []
        for seed in seeds:
            ref_r = ref_by_seed[seed]
            act_r = actual_by_seed[seed]
            by_seed.append({
                'seed': seed,
                'reference_hv': ref_r['hv'],
                'actual_hv': act_r['hv'],
                'hv_delta': act_r['hv'] - ref_r['hv'],
                'reference_feasible_rate': ref_r['feasible_rate'],
                'actual_feasible_rate': act_r['feasible_rate'],
                'feasible_rate_delta': act_r['feasible_rate'] - ref_r['feasible_rate'],
            })
        median_hv_delta = float(median(r['hv_delta'] for r in by_seed))
        median_feas_delta = float(median(r['feasible_rate_delta'] for r in by_seed))
        ok = (median_hv_delta >= -proto['max_hv_degradation']
              and median_feas_delta >= -proto['max_feasible_rate_degradation'])
        return ('passed' if ok else 'failed'), {
            'median_hv_delta': median_hv_delta,
            'median_feasible_rate_delta': median_feas_delta,
            'by_seed': by_seed,
        }
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return 'failed', {'first_difference': 'free_runs', 'rejection': str(exc)}


def _evaluate_cpu3(book, issue, name, branch, scenario, case, outputs, task, stamp):
    if not preapproved(book, stamp):
        return 'difference_only', None
    if branch in CPU3_STOCHASTIC.get(name, set()):
        return _evaluate_cpu3_stochastic(book, case, outputs)
    ticket = book['tickets'][str(issue)]
    bindings = ticket['bindings'][name]
    precision = ticket['precision']
    ref = case['outputs']
    if not isinstance(outputs, dict):
        return 'failed', {'max_abs': {}, 'first_difference': 'outputs'}
    maximum = {}
    first = missing_field(ref, outputs, '', None)
    for field, expected in ref.items():
        if field not in outputs:
            continue
        unit = bindings.get(field)
        if not isinstance(unit, str) or not unit:
            raise ValueError(f'输出未绑定：{name}/{field}')
        target = cpu3_scope(name, task, field, unit, scenario, precision)
        if target is None:
            issue_path = difference(expected, outputs[field], field, None, maximum, None)
        else:
            rule = numerical_rule(book, target)
            if rule is None:
                raise ValueError(f'没有唯一的预批档位：{target}')
            issue_path = difference(expected, outputs[field], field, rule, maximum, None)
        if issue_path and not first:
            first = issue_path
    return ('failed' if first else 'passed'), {'max_abs': maximum, 'first_difference': first}


def _evaluate_cpu4(book, issue, name, scenario, case, outputs, task, stamp):
    if not preapproved(book, stamp):
        return 'difference_only', None
    ticket = book['tickets'][str(issue)]
    bindings = ticket['bindings'][name]
    precision = ticket['precision']
    ref = case['outputs']
    if not isinstance(outputs, dict):
        return 'failed', {'max_abs': {}, 'first_difference': 'outputs'}
    maximum = {}
    first = missing_field(ref, outputs, '', None)
    for field, expected in ref.items():
        if field not in outputs:
            continue
        unit = bindings.get(field)
        if not isinstance(unit, str) or not unit:
            raise ValueError(f'输出未绑定：{name}/{field}')
        target = cpu4_scope(name, task, field, unit, scenario, precision)
        if target is None:
            issue_path = difference(expected, outputs[field], field, None, maximum, None)
        else:
            rule = numerical_rule(book, target)
            if rule is None:
                raise ValueError(f'没有唯一的预批档位：{target}')
            issue_path = difference(expected, outputs[field], field, rule, maximum, None)
        if issue_path and not first:
            first = issue_path
    return ('failed' if first else 'passed'), {'max_abs': maximum, 'first_difference': first}


def _evaluate_cpu5(book, issue, name, scenario, case, outputs, task, stamp):
    if not preapproved(book, stamp):
        return 'difference_only', None
    ticket = book['tickets'][str(issue)]
    bindings = ticket['bindings'][name]
    precision = ticket['precision']
    ref = case['outputs']
    if not isinstance(outputs, dict):
        return 'failed', {'max_abs': {}, 'first_difference': 'outputs'}
    maximum = {}
    first = missing_field(ref, outputs, '', None)
    for field, expected in ref.items():
        if field not in outputs:
            continue
        unit = bindings.get(field)
        if not isinstance(unit, str) or not unit:
            raise ValueError(f'输出未绑定：{name}/{field}')
        target = cpu5_scope(name, task, field, unit, scenario, precision)
        if target is None:
            issue_path = difference(expected, outputs[field], field, None, maximum, None)
        else:
            rule = numerical_rule(book, target)
            if rule is None:
                raise ValueError(f'没有唯一的预批档位：{target}')
            issue_path = difference(expected, outputs[field], field, rule, maximum, None)
        if issue_path and not first:
            first = issue_path
    return ('failed' if first else 'passed'), {'max_abs': maximum, 'first_difference': first}


def _evaluate_cpu6(book, issue, name, scenario, case, outputs, task, stamp):
    if not preapproved(book, stamp):
        return 'difference_only', None
    ticket = book['tickets'][str(issue)]
    bindings = ticket['bindings'][name]
    precision = ticket['precision']
    ref = case['outputs']
    if not isinstance(outputs, dict):
        return 'failed', {'max_abs': {}, 'first_difference': 'outputs'}
    maximum = {}
    first = missing_field(ref, outputs, '', None)
    for field, expected in ref.items():
        if field not in outputs:
            continue
        unit = bindings.get(field)
        if not isinstance(unit, str) or not unit:
            raise ValueError(f'输出未绑定：{name}/{field}')
        target = cpu6_scope(name, task, field, unit, scenario, precision)
        if target is None:
            issue_path = difference(expected, outputs[field], field, None, maximum, None)
        else:
            rule = numerical_rule(book, target)
            if rule is None:
                raise ValueError(f'没有唯一的预批档位：{target}')
            issue_path = difference(expected, outputs[field], field, rule, maximum, None)
        if issue_path and not first:
            first = issue_path
    return ('failed' if first else 'passed'), {'max_abs': maximum, 'first_difference': first}


def _evaluate_cpu7(book, issue, name, scenario, case, outputs, task, stamp):
    if not preapproved(book, stamp):
        return 'difference_only', None
    ticket = book['tickets'][str(issue)]
    bindings = ticket['bindings'][name]
    precision = ticket['precision']
    ref = case['outputs']
    if not isinstance(outputs, dict):
        return 'failed', {'max_abs': {}, 'first_difference': 'outputs'}
    maximum = {}
    first = missing_field(ref, outputs, '', None)
    for field, expected in ref.items():
        if field not in outputs:
            continue
        unit = bindings.get(field)
        if not isinstance(unit, str) or not unit:
            raise ValueError(f'输出未绑定：{name}/{field}')
        target = cpu7_scope(name, task, field, unit, scenario, precision)
        if target is None:
            issue_path = difference(expected, outputs[field], field, None, maximum, None)
        else:
            rule = numerical_rule(book, target)
            if rule is None:
                raise ValueError(f'没有唯一的预批档位：{target}')
            issue_path = difference(expected, outputs[field], field, rule, maximum, None)
        if issue_path and not first:
            first = issue_path
    return ('failed' if first else 'passed'), {'max_abs': maximum, 'first_difference': first}


def _evaluate_cpu8(book, issue, name, scenario, case, outputs, task, stamp):
    if not preapproved(book, stamp):
        return 'difference_only', None
    ticket = book['tickets'][str(issue)]
    bindings = ticket['bindings'][name]
    precision = ticket['precision']
    ref = case['outputs']
    if not isinstance(outputs, dict):
        return 'failed', {'max_abs': {}, 'first_difference': 'outputs'}
    maximum = {}
    first = missing_field(ref, outputs, '', None)
    for field, expected in ref.items():
        if field not in outputs:
            continue
        unit = bindings.get(field)
        if not isinstance(unit, str) or not unit:
            raise ValueError(f'输出未绑定：{name}/{field}')
        target = cpu8_scope(name, task, field, unit, scenario, precision)
        if target is None:
            issue_path = difference(expected, outputs[field], field, None, maximum, None)
        else:
            rule = numerical_rule(book, target)
            if rule is None:
                raise ValueError(f'没有唯一的预批档位：{target}')
            issue_path = difference(expected, outputs[field], field, rule, maximum, None)
        if issue_path and not first:
            first = issue_path
    return ('failed' if first else 'passed'), {'max_abs': maximum, 'first_difference': first}


def _evaluate_cpu9(book, issue, name, scenario, case, outputs, task, stamp):
    if not preapproved(book, stamp):
        return 'difference_only', None
    ticket = book['tickets'][str(issue)]
    bindings = ticket['bindings'][name]
    precision = ticket['precision']
    ref = case['outputs']
    if not isinstance(outputs, dict):
        return 'failed', {'max_abs': {}, 'first_difference': 'outputs'}
    maximum = {}
    first = missing_field(ref, outputs, '', None)
    for field, expected in ref.items():
        if field not in outputs:
            continue
        unit = bindings.get(field)
        if not isinstance(unit, str) or not unit:
            raise ValueError(f'输出未绑定：{name}/{field}')
        target = cpu9_scope(name, task, field, unit, scenario, precision)
        if target is None:
            issue_path = difference(expected, outputs[field], field, None, maximum, None)
        else:
            rule = numerical_rule(book, target)
            if rule is None:
                raise ValueError(f'没有唯一的预批档位：{target}')
            issue_path = difference(expected, outputs[field], field, rule, maximum, None)
        if issue_path and not first:
            first = issue_path
    return ('failed' if first else 'passed'), {'max_abs': maximum, 'first_difference': first}


def evaluate(book, name, branch, scenario, case, outputs, stamp, *, issue=None, task=None):
    if issue in CPU9_TICKETS:
        if task is None:
            task = book['tickets'][str(issue)]['references'][scenario]['cases'][name][branch]['task']
        return _evaluate_cpu9(book, issue, name, scenario, case, outputs, task, stamp)
    if issue in CPU8_TICKETS:
        if task is None:
            task = book['tickets'][str(issue)]['references'][scenario]['cases'][name][branch]['task']
        return _evaluate_cpu8(book, issue, name, scenario, case, outputs, task, stamp)
    if issue in CPU7_TICKETS:
        if task is None:
            task = book['tickets'][str(issue)]['references'][scenario]['cases'][name][branch]['task']
        return _evaluate_cpu7(book, issue, name, scenario, case, outputs, task, stamp)
    if issue in CPU6_TICKETS:
        if task is None:
            task = book['tickets'][str(issue)]['references'][scenario]['cases'][name][branch]['task']
        return _evaluate_cpu6(book, issue, name, scenario, case, outputs, task, stamp)
    if issue in CPU5_TICKETS:
        if task is None:
            task = book['tickets'][str(issue)]['references'][scenario]['cases'][name][branch]['task']
        return _evaluate_cpu5(book, issue, name, scenario, case, outputs, task, stamp)
    if issue in CPU4_TICKETS:
        if task is None:
            task = book['tickets'][str(issue)]['references'][scenario]['cases'][name][branch]['task']
        return _evaluate_cpu4(book, issue, name, scenario, case, outputs, task, stamp)
    if issue in CPU3_TICKETS:
        if task is None:
            task = book['tickets'][str(issue)]['references'][scenario]['cases'][name][branch]['task']
        return _evaluate_cpu3(book, issue, name, branch, scenario, case, outputs, task, stamp)
    if issue in CPU2_TICKETS:
        if task is None:
            lookup = scenario if issue == 72 else name
            task = book['tickets'][str(issue)]['references'][scenario]['cases'][lookup][branch]['task']
        return _evaluate_cpu2(book, issue, name, scenario, case, outputs, task, stamp)
    if not preapproved(book, stamp):
        return 'difference_only', None
    ref = case['outputs']
    if name == RIDGE and scenario == 'synthetic':
        # 旧文件身份由离线转换验证。原生端只读版本化推理包，不应回传 joblib 摘要。
        ref = {key: value for key, value in ref.items() if key != 'joblib_sha256'}
    if branch == ZDT1:
        if name != NSGA or scenario != 'synthetic':
            raise ValueError('随机协议只覆盖合成 ZDT1')
        try:
            return assess(case['inputs'], ref, outputs, book)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            # 协议明确拒绝的返回值也保留原始合成输出，供核对失败原因。
            return 'failed', {'first_difference': 'runs', 'rejection': str(exc)}

    bindings = book['bindings'][name]
    maximum = {}
    order = (lambda path: _scan_order(path, case['inputs']['chunk_lengths'])) if name == SCAN else None

    def inspect(expected, actual, path, key):
        if key not in bindings:
            if not isinstance(expected, dict) or not expected:
                raise ValueError(f'输出未绑定：{name}/{path}')
            if not isinstance(actual, dict):
                return path or 'outputs'
            first = missing_field(expected, actual, path, order)
            for child, value in expected.items():
                if child not in actual:
                    continue
                nested = child if key in ('', 'whole', 'chunk_diagnostic') else f'{key}.{child}'
                location = f'{path}.{child}' if path else child
                issue = inspect(value, actual[child], location, nested)
                if issue and (not first or order and order(issue) < order(first)):
                    first = issue
            return first
        field = bindings[key]
        if field['output'] == 'exact':
            return difference(expected, actual, path, None, maximum, order)
        scope = dict(id=name, task=name.split(':')[1], output=field['output'], device='cpu',
                     precision='float32' if name in (DL, SCAN) else 'float64',
                     unit=field['unit'].replace('$sample', book['sample_units'][scenario]))
        rule = numerical_rule(book, scope)
        if rule is None:
            raise ValueError(f'没有唯一的预批档位：{name}/{key}')
        return difference(expected, actual, path, rule, maximum, order)

    first = inspect(ref, outputs, '', '')
    return ('failed' if first else 'passed'), {'max_abs': maximum, 'first_difference': first}


def expected_records(root, number):
    if (number in CPU2_TICKETS or number in CPU3_TICKETS or number in CPU4_TICKETS
            or number in CPU5_TICKETS or number in CPU6_TICKETS or number in CPU7_TICKETS
            or number in CPU8_TICKETS or number in CPU9_TICKETS):
        version = (
            CPU9_VERSION if number in CPU9_TICKETS
            else CPU8_VERSION if number in CPU8_TICKETS
            else CPU7_VERSION if number in CPU7_TICKETS
            else CPU6_VERSION if number in CPU6_TICKETS
            else CPU5_VERSION if number in CPU5_TICKETS
            else CPU4_VERSION if number in CPU4_TICKETS
            else CPU3_VERSION if number in CPU3_TICKETS
            else CPU2_VERSION
        )
        book = load(root / f'rules/{version}.json')
        ticket = book['tickets'][str(number)]
        precision = ticket['precision']
        related = list(ticket.get('related_ids', ()))
        rows = {}
        for scenario, info in ticket['references'].items():
            for lookup, branches in info['cases'].items():
                name = None if number == 72 else lookup
                for branch, meta in branches.items():
                    rows[name, branch, scenario] = dict(
                        id=name, task=meta['task'], capability=TICKETS[number].capability,
                        device='cpu', precision=precision, rule_version=version,
                        scenario=scenario, branch=branch, related_ids=related,
                        applicability=f'{scenario}/{branch}',
                        reference=info['reference'], reference_sha256=info['reference_sha256'],
                        input_sha256=meta['input_sha256'],
                    )
        return rows
    records = load(root / 'issues/3.json')['records']
    rows = {(r['id'], r['branch'], r['scenario']): r for r in records
            if r['id'] in TICKETS[number].ids and not (number == 14 and r['scenario'] != 'synthetic')}
    for (_, branch, scenario), row in rows.items():
        row['applicability'] = 'CPU 短序列扫描，不含整模型' if number == 14 else f'{scenario}/{branch}'
        row['capability'] = TICKETS[number].capability
    if number == 10:
        verify_conversion(root / 'references')
        manifest = load(root / 'references/ridge-conversion.json')['manifest_sha256']
        rows[RIDGE, IMPORT, 'synthetic'] = dict(rows[RIDGE, 'rank_deficient', 'synthetic'],
            branch=IMPORT, capability='load_predict', applicability=f'合成 joblib 离线转换包：{manifest}')
    if number == 13:
        pack = load(root / 'references/zdt1.json')
        if digest(pack) != ZDT1_SHA:
            raise ValueError('五种子参考被修改')
        case = pack['items'][NSGA][ZDT1]
        rows[NSGA, ZDT1, 'synthetic'] = dict(rows[NSGA, 'fixed_population', 'synthetic'],
            branch=ZDT1, applicability='二维合成 ZDT1 五种子等预算末代前沿，不含现场搜索',
            reference='references/zdt1.json', reference_sha256=ZDT1_SHA,
            input_sha256=digest(case['inputs']))
    return rows


def validate_index(root, number, records, book, *, partial=False):
    expected = expected_records(root, number)
    required_keys = {k for k in expected if not partial or k[2] == 'synthetic'}
    batches = defaultdict(Counter)
    for row in records:
        group = row['platform'], row['client'], row['batch'], tuple(row['features'])
        batches[group][row['id'], row['branch'], row['scenario']] += 1
    required = Counter(required_keys)
    if not batches or any(group != required for group in batches.values()):
        raise ValueError(f'#{number} 分支或场景不完整')
    builds = {}
    expected_version = (
        CPU9_VERSION if number in CPU9_TICKETS
        else CPU8_VERSION if number in CPU8_TICKETS
        else CPU7_VERSION if number in CPU7_TICKETS
        else CPU6_VERSION if number in CPU6_TICKETS
        else CPU5_VERSION if number in CPU5_TICKETS
        else CPU4_VERSION if number in CPU4_TICKETS
        else CPU3_VERSION if number in CPU3_TICKETS
        else CPU2_VERSION if number in CPU2_TICKETS
        else VERSION
    )
    for row in records:
        source = expected[row['id'], row['branch'], row['scenario']]
        if (any(row[k] != source[k] for k in ('reference', 'reference_sha256', 'input_sha256',
                                             'task', 'device', 'precision', 'rule_version', 'applicability', 'related_ids'))
                or row['implementation_version'] != SDK_VERSION or row['features'] != list(TICKETS[number].features)
                or row['rule_version'] != expected_version or row['approval'] != book['approval']
                or not preapproved(book, row['comparison_at'])
                or row['capability'] != source['capability'] or row['client'] != 'rust-sdk'
                or row['platform'] not in PLATFORMS or row['status'] not in ('passed', 'failed', 'blocked')):
            raise ValueError(f'#{number} 记录与冻结来源、适用范围或批准不匹配')
        if row['result'] is None:
            if (row['status'] == 'passed' or row['result_sha256'] is not None
                    or not isinstance(row['reason'], str) or not row['reason'].strip()):
                raise ValueError('无输出时须明确记录失败原因')
            continue
        if (row['status'] == 'blocked'
                or row['result'].startswith('controlled:') != (row['scenario'] == 'yangquan')):
            raise ValueError('实际结果与场景不匹配')
        perf = row['performance']
        host = PLATFORMS[row['platform']]
        if (not isinstance(perf, dict) or perf.get('method') != 'cold_process_with_json'
                or perf.get('memory') != host.memory
                or not isinstance(perf.get('binary_sha256'), str)
                or not re.fullmatch('[a-f0-9]{64}', perf['binary_sha256'])
                or any(not isinstance(perf.get(k), str) or not perf[k].strip() for k in ('cpu', 'os'))
                or type(perf.get('threads')) is not int or perf['threads'] != 1
                or type(perf.get('warmups')) is not int or perf['warmups'] != 0):
            raise ValueError('缺少独立进程测量')
        build = perf.get('build')
        group = row['platform'], row['batch']
        target = host.target
        if (not isinstance(build, dict) or build.get('profile') != 'release' or build.get('dirty') is not False
                or build.get('package') != TICKETS[number].package or build.get('target') != target
                or build.get('version') != row['implementation_version'] or build.get('features') != row['features']
                or not re.fullmatch('[0-9a-f]{40}', build.get('commit', ''))
                or any(not re.fullmatch('[0-9a-f]{64}', build.get(k, '')) for k in ('lock_sha256', 'source_sha256'))
                or not re.fullmatch('[0-9a-f]{40}', build.get('rustc_commit', ''))
                or not build.get('rustc', '').startswith('rustc ')
                or f"({build['rustc_commit'][:9]} " not in build['rustc']
                or build.get('binary_sha256') != perf['binary_sha256']
                or builds.setdefault(group, build) != build):
            raise ValueError('缺少匹配的 release 构建回执')
        if (build['source_sha256'], build['lock_sha256']) != committed(build['commit']):
            raise ValueError('源码或锁文件与声明的提交不符')
        _validate_cost(perf, perf.get('units'), perf.get('unit'))
        if number == 11:
            sample = perf.get('reload')
            if not isinstance(sample, dict) or not re.fullmatch('[0-9a-f]{64}', sample.get('prediction_sha256', '')):
                raise ValueError('缺少 DLinear 独立重载的预测摘要')
            _validate_cost(sample, perf['units'], 'windows')
        if number == 14:
            if set(perf.get('lengths', {})) != {'7', '128', '1024', '4096'}:
                raise ValueError('缺少扫描长度与峰值内存对照')
            for length, sample in perf['lengths'].items():
                if type(sample.get('checksum')) is not float or not math.isfinite(sample['checksum']):
                    raise ValueError('扫描长度测量缺少有效校验值')
                _validate_cost(sample, int(length), 'steps')


def _validate_cost(sample, units, unit):
    for key in ('wall_ns', 'peak_bytes'):
        values = sample.get(key)
        if not isinstance(values, list) or len(values) != 3 or any(type(x) is not int or x <= 0 for x in values):
            raise ValueError('缺少实际耗时或峰值内存')
    if (type(units) is not int or units <= 0 or unit not in ('steps', 'rows', 'proposals', 'evaluations', 'windows')
            or any(sample.get(k) != v for k, v in statistics(sample['wall_ns'], units, unit).items())):
        raise ValueError('工作量、延迟分位或吞吐量不符')


def validate_measurement(book, row, reference, result, *, issue=None):
    if row['id'] == DL:
        checksum = row['performance']['reload']['prediction_sha256']
        if any(digest(result['outputs'][key]) != checksum for key in ('updated_prediction', 'reloaded_prediction')):
            raise ValueError('DLinear 独立重载预测与实测不符')
    status, errors = evaluate(book, row['id'], row['branch'], row['scenario'], reference,
                              result['outputs'], row['comparison_at'], issue=issue, task=row['task'])
    if (workload(row['branch'], reference['inputs'], issue=issue) != (row['performance']['units'], row['performance']['unit'])
            or status != row['status'] or digest(errors) != digest(row['error'])
            or result['performance'] != row['performance'] or result['platform'] != row['platform']):
        raise ValueError(f"原生判定不符：{row['id']}/{row['branch']}")
