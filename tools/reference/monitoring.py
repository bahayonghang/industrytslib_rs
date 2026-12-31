"""离线时间折与只读监测的 CPU 双精度参考。区间均为左闭右开。"""

import json
import math
from importlib import import_module


SYNTHETIC_ONLY = {'monitoring': {'events', 'drift', 'consumer'}}
TASKS = {'monitoring': {
    'rolling': 'regressor', 'perturbed': 'regressor', 'events': 'delayed_labels',
    'drift': 'drift', 'consumer': 'extension',
}}
OUTPUTS = {'monitoring': {
    'mean': 'sample', 'scale': 'sample', 'coefficient': 'coefficient', 'intercept': 'sample',
    'validation_prediction': 'sample', 'fold_mae': 'metric', 'fold_rmse': 'metric',
    'score': 'metric', 'winner': 'exact', 'fits_used': 'exact', 'validation_rows': 'exact',
    'test_prediction': 'sample', 'test_mae': 'metric', 'test_rmse': 'metric',
    'event_keys': 'exact', 'contributions': 'sample', 'prediction': 'sample',
    'final_prediction': 'sample', 'residual': 'sample', 'residual_unit': 'exact',
    'feasible': 'exact', 'reason': 'exact', 'actions': 'exact', 'counts': 'exact',
    'mae': 'metric', 'rmse': 'metric', 'active_revisions': 'exact',
    'ks': 'distance', 'drifted': 'exact',
    'parameters': 'coefficient', 'reloaded_prediction': 'sample', 'error': 'sample',
    'mean_signed_error': 'metric', 'registration_results': 'exact',
}}


def _rolling(values):
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from industrytslib.core.model_trainers.prediction_trainers.ml_trainer import ML_ALGORITHM_REGISTRY
    from industrytslib.models.time_series.utils.metrics import MAE, RMSE

    # 从上游注册表取实际回归器，不启动工程训练、日志或数据库会话。
    spec = ML_ALGORITHM_REGISTRY['Ridge']
    ridge = getattr(import_module(spec['module']), spec['class'])
    params = {
        'values': values, 'lag': 1, 'folds': [
            {'train': [1, end], 'validation': [end, end + 8]} for end in (32, 40, 48)
        ], 'test': [56, 64], 'scaler': 'StandardScaler', 'model': 'Ridge',
        'alpha': [1., 16., 64.], 'solver': 'svd', 'fit_intercept': True,
        'objective': 'min_mean_fold_mae', 'tie_break': 'first', 'fit_budget': 9,
        'test_model': 'last_fold_winner',
    }
    raw = np.asarray(values, dtype=np.float64)
    out = {key: [] for key in ('mean', 'scale', 'coefficient', 'intercept', 'validation_prediction',
                                'fold_mae', 'fold_rmse')}
    fits = rows = 0
    for fold in params['folds']:
        start, stop = fold['train']
        left, right = fold['validation']
        # 分区按监督时刻确定；拟合只见各训练样本的上一时刻读数。
        scaler = StandardScaler()
        train = scaler.fit_transform(raw[start - 1:stop - 1, None])
        valid = scaler.transform(raw[left - 1:right - 1, None])
        out['mean'].append(scaler.mean_.item())
        out['scale'].append(scaler.scale_.item())
        models = []
        predictions = []
        for alpha in params['alpha']:
            if fits >= params['fit_budget']:
                raise ValueError('时间折拟合超出预算')
            model = ridge(alpha=alpha, fit_intercept=params['fit_intercept'], solver=params['solver'])
            models.append(model.fit(train, raw[start:stop]))
            predictions.append(model.predict(valid))
            fits += 1
            rows += len(valid)
        out['coefficient'].append([m.coef_.item() for m in models])
        out['intercept'].append([float(m.intercept_) for m in models])
        out['validation_prediction'].append([p.tolist() for p in predictions])
        out['fold_mae'].append([float(MAE(p, raw[left:right])) for p in predictions])
        out['fold_rmse'].append([float(RMSE(p, raw[left:right])) for p in predictions])

    score = np.mean(out['fold_mae'], axis=0)
    winner = int(np.argmin(score))
    left, right = params['test']
    test = models[winner].predict(scaler.transform(raw[left - 1:right - 1, None]))
    out.update(score=score.tolist(), winner=winner, fits_used=fits, validation_rows=rows,
               test_prediction=test.tolist(), test_mae=float(MAE(test, raw[left:right])),
               test_rmse=float(RMSE(test, raw[left:right])))
    return {'inputs': params, 'outputs': out}


def _events():
    models = {
        'v1': {'weights': [2., -1.], 'bias': 7.},
        'v2': {'weights': [1., -2.], 'bias': 4.},
    }
    events = [
        {'version': 'v1', 'event': 'a', 'minute': 10, 'x': [2., 1.]},
        {'version': 'v2', 'event': 'a', 'minute': 10, 'x': [2., 1.]},
        {'version': 'v1', 'event': 'b', 'minute': 11, 'x': [3., 1.]},
        {'version': 'v2', 'event': 'b', 'minute': 11, 'x': [1., 1.]},
        {'version': 'v1', 'event': 'c', 'minute': 12, 'x': [1., 2.]},
    ]
    # 化验的可用时刻属于修订本身，重投只改变投递时刻。c 始终未到达。
    labels = [
        {'version': 'v1', 'event': 'b', 'revision': 1, 'available': 15, 'value': 10.},
        {'version': 'v2', 'event': 'a', 'revision': 1, 'available': 16, 'value': 7.},
        {'version': 'v1', 'event': 'a', 'revision': 1, 'available': 17, 'value': 6.},
        {'version': 'v1', 'event': 'a', 'revision': 2, 'available': 19, 'value': 9.},
        {'version': 'v2', 'event': 'b', 'revision': 1, 'available': 22, 'value': 2.},
    ]
    deliveries = [{'minute': t, 'label_index': i} for t, i in enumerate([0, 1, 2, 2, 3, 3, 2, 4], 15)]
    bounds = {'min': 4., 'max': 10., 'unit': 'kPa', 'role': 'decision_hard',
              'residual_order': ['min_minus_prediction', 'prediction_minus_max']}
    inputs = {'models': models, 'columns': ['flow', 'load'], 'events': events,
              'labels': labels, 'deliveries': deliveries, 'bounds': bounds}
    predictions = {}
    contributions, residual, reasons = [], [], []
    for event in events:
        model = models[event['version']]
        x, w = event['x'], model['weights']
        contributions.append([a * b for a, b in zip(x, w, strict=True)])
        y = model['bias'] + math.sumprod(x, w)
        predictions[event['version'], event['event']] = y
        residual.append([bounds['min'] - y, y - bounds['max']])
        reasons.append('below_min' if y < bounds['min'] else
                       'above_max' if y > bounds['max'] else 'within_bounds')
    out = {'event_keys': [list(key) for key in predictions], 'contributions': contributions,
           'prediction': list(predictions.values()), 'residual': residual, 'residual_unit': bounds['unit'],
           'feasible': [max(r) <= 0 for r in residual], 'reason': reasons}

    # 第零帧没有监督点。仅重算收到更新的版本，指标从最新有效误差集合独立核算。
    revisions = {}
    errors = {v: {} for v in models}
    counts = [{v: 0 for v in models}]
    actions, mae, rmse = [], [{}], [{}]
    for delivery in deliveries:
        label = labels[delivery['label_index']]
        if delivery['minute'] < label['available']:
            raise ValueError('投递早于化验可用时刻')
        version, event, rev = label['version'], label['event'], label['revision']
        key = (version, event)
        previous = revisions.get(key)
        counts.append(counts[-1].copy())
        mae.append(mae[-1].copy())
        rmse.append(rmse[-1].copy())
        if previous is not None and rev <= previous:
            actions.append('duplicate' if rev == previous else 'stale')
            continue
        actions.append('accepted' if previous is None else 'revised')
        revisions[key] = rev
        errors[version][event] = predictions[key] - label['value']
        current = errors[version].values()
        counts[-1][version] = len(current)
        mae[-1][version] = math.fsum(map(abs, current)) / len(current)
        rmse[-1][version] = math.sqrt(math.sumprod(current, current) / len(current))
    out.update(actions=actions, counts=counts, mae=mae, rmse=rmse,
               active_revisions=[revisions.get(key) for key in predictions],
               final_prediction=list(predictions.values()))
    return {'inputs': inputs, 'outputs': out}


def _drift():
    from industrytslib.models.gen_models.Diffusion.evaluation import ks_metrics

    inputs = {
        'version': 'v1', 'column': 'load', 'statistic': 'two_sample_ks',
        'reference': [0., 0., 0., 0., 1., 1., 1., 1.],
        'windows': [
            [0., 0., 0., 0., 0., 1., 1., 1.],
            [0., 0., 1., 1., 1., 1., 1., 1.],
            [0., 1., 1., 1., 1., 1., 1., 1.],
        ],
        'threshold': 0.25, 'comparison': 'gt',
    }
    # 只比较经验分布距离，不用显著性检验的 p 值代替效应量。
    column = inputs['column']
    distances = [ks_metrics(inputs['reference'], window, [column])[column]['statistic']
                 for window in inputs['windows']]
    return {'inputs': inputs, 'outputs': {
        'ks': distances, 'drifted': [d > inputs['threshold'] for d in distances],
    }}


def _registration_result(registrations, config, required):
    declared = {}
    for item in registrations:
        key = (item['role'], item['id'])
        if key in declared:
            return 'duplicate_id'
        declared[key] = item['capabilities']
    for role, name in config.items():
        if not set(required[role]).issubset(declared[role, name]):
            return 'missing_capability'
    return 'accepted'


def _consumer():
    # 显式给出消费端配置与三套注册输入；先解析能力，再读取离线行。
    config = {'source': 'local_rows', 'model': 'affine', 'strategy': 'ols', 'metric': 'signed_bias'}
    required = {'source': ['scan'], 'model': ['predict', 'reload'],
                'strategy': ['fit'], 'metric': ['evaluate']}
    valid = [{'role': role, 'id': name, 'capabilities': required[role]} for role, name in config.items()]
    duplicate = [*valid, valid[1]]
    missing = [valid[0], {**valid[1], 'capabilities': ['predict']}, *valid[2:]]
    registrations = [valid, duplicate, missing]
    results = [_registration_result(items, config, required) for items in registrations]
    inputs = {
        'config': config, 'required': required, 'registrations': registrations,
        'package_version': 1, 'columns': ['x', 'y'], 'error_sign': 'prediction_minus_target',
        'rows': [[1., 4.], [2., 4.], [3., 6.], [4., 10.], [5., 10.], [6., 15.], [7., 11.]],
        'train': [0, 4], 'test': [4, 7],
    }
    x, y = zip(*inputs['rows'][slice(*inputs['train'])], strict=True)
    x_mean, y_mean = math.fsum(x) / len(x), math.fsum(y) / len(y)
    centered = [v - x_mean for v in x]
    slope = math.sumprod(centered, y) / math.sumprod(centered, centered)
    parameters = {'slope': slope, 'bias': y_mean - slope * x_mean}
    test = inputs['rows'][slice(*inputs['test'])]

    def predict(weights):
        return [weights['slope'] * value + weights['bias'] for value, _ in test]

    prediction = predict(parameters)
    package = json.dumps({'version': inputs['package_version'], 'model': config['model'],
                          'parameters': parameters}, allow_nan=False)
    reloaded = predict(json.loads(package)['parameters'])
    errors = [p - row[1] for p, row in zip(reloaded, test, strict=True)]
    return {'inputs': inputs, 'outputs': {
        'registration_results': results, 'parameters': parameters,
        'prediction': prediction, 'reloaded_prediction': reloaded, 'error': errors,
        'mean_signed_error': math.fsum(errors) / len(errors),
        'test_mae': math.fsum(map(abs, errors)) / len(errors),
        'test_rmse': math.sqrt(math.sumprod(errors, errors) / len(errors)),
    }}


def generate(values: list[float]) -> dict:
    changed = values[:56] + [v + 1000. for v in values[56:]]
    return {'monitoring': {
        'rolling': _rolling(values), 'perturbed': _rolling(changed),
        'events': _events(), 'drift': _drift(), 'consumer': _consumer(),
    }}
