"""4.0.1 经典回归对照。只重载本次拟合后在内存中生成的可信对象。"""

import io
import logging
from contextlib import contextmanager


_PREFIX = 'MLTrainer:regressor:'
SYNTHETIC_ONLY = {
    _PREFIX + 'KNeighbors': {'ties'},
    _PREFIX + 'SVR': {'multi_target'},
    _PREFIX + 'Lasso': {'multi_target'},
    _PREFIX + 'ElasticNet': {'multi_target'},
}
_SEEDS = (2025, 2026, 2027)
_BATCH = 24
_EVAL = {
    'validation_prediction': 'sample', 'test_prediction': 'sample', 'reloaded_prediction': 'sample',
    'batch_validation_prediction': 'sample', 'seed_validation_metrics': 'metric',
    'validation_metrics': 'metric', 'test_metrics': 'metric',
}
_TRAIN = {**_EVAL, 'design': 'normalized', 'labels': 'normalized', 'mean': 'sample', 'scale': 'sample'}
_LINEAR = {'coefficients': 'coefficient', 'intercept': 'coefficient'}
_CV = {
    **_EVAL, **_LINEAR, 'design': 'sample', 'labels': 'sample', 'folds': 'exact', 'ratios': 'exact',
    'alphas': 'exact', 'alpha': 'exact', 'l1_ratio': 'exact', 'coefficient_path': 'coefficient',
    'mse_path': 'loss', 'active': 'exact', 'error': 'exact',
}
_NEIGHBORS = {'indices': 'exact', 'distances': 'distance'}
OUTPUTS = {
    _PREFIX + 'LinearRegression': {**_TRAIN, **_LINEAR, 'rank': 'exact', 'singular': 'normalized'},
    _PREFIX + 'Lasso': _CV,
    _PREFIX + 'ElasticNet': _CV,
    _PREFIX + 'KNeighbors': {**_TRAIN, **_NEIGHBORS, 'prediction': 'sample'},
    _PREFIX + 'SVR': {
        **_TRAIN, 'gamma': 'coefficient', 'intercept': 'coefficient', 'support': 'exact',
        'support_vectors': 'normalized', 'dual_coefficients': 'coefficient',
        'epsilon_loss': 'normalized', 'error': 'exact',
    },
    'direct:external:pls': {
        **_EVAL, 'summary': 'sample', 'columns': 'exact', 'medians': 'sample',
        'x_mean': 'sample', 'x_std': 'sample', 'y_mean': 'sample', 'y_std': 'sample',
        'coefficients': 'coefficient', 'intercept': 'sample', 'components': 'exact',
        'candidate_validation_prediction': 'sample', 'candidate_rmse': 'metric',
        'candidates': 'exact', 'portable_prediction': 'sample',
    },
}


@contextmanager
def _seed(seed):
    # sklearn 的 random_state=None 使用 NumPy 全局状态，采集结束后归还给调用方。
    import numpy as np

    previous = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(previous)


def _metrics(target, predicted):
    import numpy as np

    error = predicted - target
    return {'mae': float(np.abs(error).mean()), 'rmse': float(np.sqrt(np.mean(error**2)))}


def _roundtrip(model, archives=None, key=None):
    import joblib

    stream = io.BytesIO()
    joblib.dump(model, stream)
    if archives is not None:
        archives[key] = stream.getvalue()
    stream.seek(0)
    return joblib.load(stream)


def _trainer(name, parameters):
    from industrytslib.core.model_trainers.prediction_trainers.ml_trainer import MLTrainer

    # 与上游加载器测试一样仅绑定工厂与展平接口，不初始化项目目录、日志文件或数据服务。
    trainer = object.__new__(MLTrainer)
    trainer.logger_ml = logging.getLogger(__name__)
    trainer.algorithm_name = name
    trainer.model_parameter = parameters
    trainer.build_model()
    return trainer


def _windows(trainer, raw, starts, history, mean, scale):
    import numpy as np
    import torch

    z = (raw - mean) / scale
    horizon = trainer.model_parameter['pred_len']
    features = np.column_stack((z, 2*z, np.full(z.size, 7.0))) if horizon == 2 else z[:, None]
    x = torch.from_numpy(features[starts[:, None] + np.arange(-history, 0)])
    # 多给一行历史标签，不能把它误当成待预测的第一步。
    y = torch.from_numpy(features[starts[:, None] + np.arange(-1, horizon), :2])
    batches = (([a], b) for a, b in zip(x.split(_BATCH), y.split(_BATCH), strict=True))
    return trainer._dataloader_to_numpy(batches)


def _regularization(model, x, y):
    import numpy as np
    from sklearn.model_selection import check_cv

    ratios = model.l1_ratio if hasattr(model, 'l1_ratio_') else [1.0]
    paths = []
    # path 不自行拟合截距；使用全训练段中心化，不能把这里的均值给任何 CV 子折。
    xc, yc = x - x.mean(axis=0), y - y.mean()
    for ratio in ratios:
        kwargs = {'l1_ratio': ratio} if hasattr(model, 'l1_ratio_') else {}
        _, coefficients, _ = model.path(xc, yc, alphas=model.alphas_, tol=model.tol,
                                        max_iter=model.max_iter, **kwargs)
        paths.append(coefficients.T.tolist())
    folds = [{'train': a.tolist(), 'validation': b.tolist()} for a, b in check_cv(model.cv).split(x, y)]
    return dict(folds=folds, ratios=ratios, alphas=model.alphas_.tolist(), coefficient_path=paths,
                mse_path=model.mse_path_.reshape(len(ratios), -1, len(folds)).tolist(),
                alpha=float(model.alpha_), l1_ratio=float(getattr(model, 'l1_ratio_', 1.0)),
                active=np.flatnonzero(model.coef_).tolist())


def _neighbors(model, query):
    distances, indices = model.kneighbors(query)
    return dict(distances=distances.tolist(), indices=indices.tolist())


def _mapping(name, model, x, y, tx):
    import numpy as np

    if name == 'KNeighbors':
        # 近邻模型的权重就是有序训练行和目标；直接核对反序列化后的存储。
        np.testing.assert_array_equal(model._fit_X, x)
        np.testing.assert_array_equal(model._y, y)
        return _neighbors(model, tx)
    if name == 'SVR':
        residual = np.abs(model.predict(x) - y)
        return dict(gamma=float(model._gamma), support=model.support_.tolist(),
                    support_vectors=model.support_vectors_.tolist(), dual_coefficients=model.dual_coef_.tolist(),
                    intercept=model.intercept_.tolist(), epsilon_loss=np.maximum(residual-model.epsilon, 0).tolist())
    fields = dict(coefficients=model.coef_.tolist(), intercept=np.asarray(model.intercept_).tolist())
    if name == 'LinearRegression':
        fields.update(rank=int(model.rank_), singular=model.singular_.tolist())
    else:
        fields.update(_regularization(model, x, y))
    return fields


def _fit(values, name, branch, params, archives):
    import numpy as np
    from sklearn.base import clone
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.preprocessing import StandardScaler

    regularized = name in ('Lasso', 'ElasticNet')
    history = 12 if regularized else 6
    horizon = 2 if name in ('LinearRegression', 'KNeighbors') else 1
    parameters = {'pred_len': horizon, 'ml_params': params}
    columns = ['z', '2*z', '7'] if horizon == 2 else ['value' if regularized else 'z']
    inputs = dict(values=values, history=history, parameters=parameters, split=[0, 48, 56, 64],
                  features=columns, targets=columns[:2], batch_size=_BATCH, seeds=list(_SEEDS),
                  standardize=not regularized)
    if branch == 'expanding':
        # 源工厂原样透传 ml_params；折描述与实际 sklearn 对象分开保存。
        parameters = {'pred_len': horizon, 'ml_params': {**params, 'cv': TimeSeriesSplit(**params['cv'])}}
    trainer = _trainer(name, parameters)
    raw = np.asarray(values, dtype=np.float64)
    train = np.arange(history, 49 - horizon)
    validation, test = np.arange(48, 57 - horizon), np.arange(56, 65 - horizon)

    def prepare(rows):
        if regularized:
            # 时间折由估计器独立中心化；外层不做会泄露后折统计量的标准化。
            mean, scale = 0.0, 1.0
        else:
            end = rows[-1] + horizon
            scaler = StandardScaler().fit(raw[:end, None])
            mean, scale = scaler.mean_.item(), scaler.scale_.item()
        x, y = _windows(trainer, raw, rows, history, mean, scale)
        vx, vy = _windows(trainer, raw, validation, history, mean, scale)
        return x, y, vx, vy, mean, scale

    def restore(y, mean, scale):
        if regularized:
            return y
        return y * scale + mean * (np.tile([1, 2], horizon) if horizon == 2 else 1)

    model = trainer.ml_model
    x, y, vx, _, mean, scale = prepare(train[:_BATCH])
    with _seed(_SEEDS[0]):
        batch_prediction = restore(clone(model).fit(x, y).predict(vx), mean, scale)
    x, y, vx, vy, mean, scale = prepare(train)
    validation_target = restore(vy, mean, scale)
    seed_metrics = []
    for seed in _SEEDS:
        with _seed(seed):
            fitted = model if seed == _SEEDS[0] else clone(model)
            fitted.fit(x, y)
            prediction = restore(fitted.predict(vx), mean, scale)
            seed_metrics.append(_metrics(validation_target, prediction))
            if fitted is model:
                validation_prediction = prediction
    tx, ty = _windows(trainer, raw, test, history, mean, scale)
    test_prediction = restore(model.predict(tx), mean, scale)
    loaded = _roundtrip(model, archives, (_PREFIX + name, branch))
    outputs = dict(design=x.tolist(), labels=y.tolist(),
                   batch_validation_prediction=batch_prediction.tolist(), seed_validation_metrics=seed_metrics,
                   validation_prediction=validation_prediction.tolist(), test_prediction=test_prediction.tolist(),
                   validation_metrics=seed_metrics[0], test_metrics=_metrics(restore(ty, mean, scale), test_prediction),
                   reloaded_prediction=restore(loaded.predict(tx), mean, scale).tolist())
    if not regularized:
        outputs.update(mean=mean, scale=scale)
    outputs.update(_mapping(name, loaded, x, y, tx))
    return {'inputs': inputs, 'outputs': outputs}


def _ties(params, archives):
    import numpy as np
    import torch

    windows = [[[a], [b]] for a, b in ((0, 0), (0, 0), (1, 0), (-1, 0), (0, -1), (0, 1), (4, 0))]
    targets = [[1, 20], [5, 4], [9, 0], [17, 2], [24, 11], [30, 12], [40, 23]]
    queries = [[0, 0], [1, 1], [3, 0]]
    parameters = {'pred_len': 1, 'ml_params': params}
    trainer = _trainer('KNeighbors', parameters)
    x, y = trainer._dataloader_to_numpy([(torch.tensor(windows, dtype=torch.float64),
                                        torch.tensor(targets, dtype=torch.float64))])
    model = trainer.ml_model.fit(x, y)
    loaded = _roundtrip(model, archives, (_PREFIX + 'KNeighbors', 'ties'))
    q = np.asarray(queries, dtype=np.float64)
    return {'inputs': dict(windows=windows, targets=targets, queries=queries, parameters=parameters),
            'outputs': dict(**_neighbors(loaded, q), prediction=model.predict(q).tolist(),
                            reloaded_prediction=loaded.predict(q).tolist())}


def _multi_target(name, params):
    import numpy as np

    # 只有目标轴非法；不要把样本不足、错误分折或未知参数误报成单目标限制。
    x = np.arange(24, dtype=np.float64).reshape(12, 2)
    y = np.column_stack((x[:, 0], x[:, 1]**2))
    parameters = {'pred_len': 1, 'ml_params': params}
    model = _trainer(name, parameters).ml_model
    try:
        model.fit(x, y)
    except ValueError as exc:
        if 'multi-task' not in str(exc) and '1d array' not in str(exc):
            raise
        return {'inputs': dict(design=x.tolist(), labels=y.tolist(), parameters=parameters),
                'outputs': {'error': type(exc).__name__}}
    raise AssertionError(f'{name} 接受了多目标标签')


def _ml_cases(values, archives=None):
    knn = dict(algorithm='brute', weights='distance', n_neighbors=3, p=2, metric='minkowski')
    svr = dict(kernel='rbf', gamma='scale', C=1.7, epsilon=0.18, tol=1e-8)
    cases = {
        _PREFIX + 'LinearRegression': {
            'rank_deficient': _fit(values, 'LinearRegression', 'rank_deficient', {'fit_intercept': True}, archives),
        },
        _PREFIX + 'KNeighbors': {
            'weighted': _fit(values, 'KNeighbors', 'weighted', knn, archives), 'ties': _ties(knn, archives),
        },
        _PREFIX + 'SVR': {
            'rbf': _fit(values, 'SVR', 'rbf', svr, archives), 'multi_target': _multi_target('SVR', svr),
        },
    }
    for name in ('Lasso', 'ElasticNet'):
        params = dict(alphas=[0.25, 0.005, 0.02, 0.5, 0.05, 1.0, 0.1, 0.01, 0.001],
                      fit_intercept=True, max_iter=50000, tol=1e-9, selection='cyclic')
        if name == 'ElasticNet':
            params['l1_ratio'] = [0.2, 0.6, 0.95]
        timed = {**params, 'cv': dict(n_splits=3, test_size=5, gap=1)}
        cases[_PREFIX + name] = {
            'default_kfold': _fit(values, name, 'default_kfold', params, archives),
            'expanding': _fit(values, name, 'expanding', timed, archives),
            'multi_target': _multi_target(name, params),
        }
    return cases


def _examples():
    import sys
    from pathlib import Path

    import industrytslib

    root = Path(industrytslib.__file__).resolve().parents[2] / 'examples'
    sys.path.insert(0, str(root))
    try:
        from scripts.tie_oamnet import audit_fcao_matching, audit_fcao_model_baselines
    finally:
        sys.path.pop(0)
    for module in (audit_fcao_matching, audit_fcao_model_baselines):
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ImportError(f'示例不在固定上游目录：{module.__file__}')
    return audit_fcao_matching, audit_fcao_model_baselines


def _pls_mapping(pipeline):
    model = pipeline.named_steps['model']
    return dict(medians=pipeline.named_steps['imputer'].statistics_.tolist(),
                x_mean=model._x_mean.tolist(), x_std=model._x_std.tolist(),
                y_mean=model._y_mean.tolist(), y_std=model._y_std.tolist(),
                components=int(model.n_components), coefficients=model.coef_.tolist(),
                intercept=model.intercept_.tolist())


def _portable_pls(mapping, features):
    import numpy as np

    # 上游摘要为 f32，中位数填补与原位中心化也保留 f32。coef_ 已含缩放比，不能再除 x_std。
    x = np.where(np.isnan(features), np.asarray(mapping['medians'], dtype=np.float32), features)
    x -= mapping['x_mean']
    return (x @ np.asarray(mapping['coefficients']).T + mapping['intercept']).ravel()


def _pls(values, archives):
    import numpy as np
    from sklearn.base import clone

    matching, baseline = _examples()
    raw = np.asarray(values, dtype=np.float64)
    width, lags = 8, np.arange(5)
    history = width + int(lags[-1])
    starts = np.arange(history, len(raw))
    windows = raw[starts[:, None, None] + np.arange(-width, 0)[:, None] - lags]
    summary, columns = matching.summarize_control_windows(windows, [f'lag_{i}' for i in lags])
    # 匹配脚本的归档边界是 float32；全空训练列在留出集有值，专门区分删列和保留零填补。
    summary = summary.astype(np.float32)
    train, val, test = starts < 48, (starts >= 48) & (starts < 56), starts >= 56
    missing = (np.arange(len(starts))[:, None] + 3*np.arange(len(columns))) % 11 == 0
    missing[train, -1] = True
    features = summary.copy()
    features[missing] = np.nan
    target = raw[starts]
    roles = np.where(train, 'train', np.where(val, 'validation', 'test'))
    selection_target = np.where(test, np.nan, target)

    def grid(rows):
        return baseline._fit_sklearn_grid(
            model_id='pls_summary', input_mode='control', representation='summary',
            features=features[rows], selection_target=selection_target[rows],
            roles=roles[rows], estimator_kind='pls',
        )

    with _seed(_SEEDS[0]):
        batch = grid((np.arange(len(starts)) < _BATCH) | val)
        chosen = grid(slice(None))
    seed_metrics = [_metrics(target[val], chosen.validation_prediction)]
    for seed in _SEEDS[1:]:
        with _seed(seed):
            seed_metrics.append(_metrics(target[val], grid(slice(None)).validation_prediction))

    # 上游返回胜者而非计分表；用同一 Pipeline 的未拟合克隆补采其他候选，不改写上游选择。
    candidates = [k for k in baseline.PLS_COMPONENTS if k <= min(features.shape[1], train.sum()-1)]
    predictions, scores = [], []
    for k in candidates:
        if k == chosen.selection_parameter:
            prediction = chosen.validation_prediction
        else:
            candidate = clone(chosen.estimator).set_params(model__n_components=k)
            prediction = candidate.fit(features[train], target[train]).predict(features[val]).ravel()
        predictions.append(prediction.tolist())
        scores.append(baseline.regression_metrics(target[val], prediction)['rmse'])

    pipeline = chosen.estimator
    prediction = pipeline.predict(features[test]).ravel()
    # 此处是新拟合管道的转换核验，不是原实验缺失的历史权重。
    loaded = _roundtrip(pipeline, archives, ('direct:external:pls', 'control_summary'))
    mapping = _pls_mapping(loaded)
    portable = _portable_pls(mapping, features[test])
    np.testing.assert_allclose(portable, prediction, rtol=1e-12, atol=1e-12)
    inputs = dict(values=values, history=history, window=width, channel_lags=lags.tolist(),
                  missing=missing.tolist(), split=[0, 48, 56, 64],
                  dtypes=dict(summary_compute='float64', summary_archive='float32', median='float32',
                              imputed='float32', centered_prediction_input='float32',
                              fit='float64', target='float64', prediction='float64'),
                  seeds=list(_SEEDS), batch_size=_BATCH, components=list(baseline.PLS_COMPONENTS),
                  imputer=dict(strategy='median', keep_empty_features=True),
                  scale=True, max_iter=pipeline.named_steps['model'].max_iter,
                  tol=pipeline.named_steps['model'].tol)
    outputs = dict(**mapping, summary=summary.tolist(), columns=columns, candidates=candidates,
                   candidate_validation_prediction=predictions, candidate_rmse=scores,
                   batch_validation_prediction=batch.validation_prediction.tolist(),
                   seed_validation_metrics=seed_metrics, validation_metrics=seed_metrics[0],
                   validation_prediction=chosen.validation_prediction.tolist(),
                   test_prediction=prediction.tolist(), test_metrics=_metrics(target[test], prediction),
                   reloaded_prediction=loaded.predict(features[test]).ravel().tolist(),
                   portable_prediction=portable.tolist())
    return {'inputs': inputs, 'outputs': outputs}


def _cases(values, archives=None):
    cases = _ml_cases(values, archives)
    cases['direct:external:pls'] = {'control_summary': _pls(values, archives)}
    return cases


def generate(values):
    return _cases(values)


def generate_synthetic_with_joblibs():
    """另行封存时返回合成对照及 {(规范 ID, 分支): joblib 字节}；不接受外部输入或路径。"""
    from samples import synthetic

    archives = {}
    return _cases(synthetic(), archives), archives
