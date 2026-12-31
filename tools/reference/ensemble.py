"""4.0.1 MLTrainer 分派的集成回归器；只复载本次拟合得到的内存 joblib。"""

from io import BytesIO

from ensemble_draws import contract
from ensemble_trace import trace, units


_FORESTS = ('ExtraTrees', 'RandomForest')
_NAMES = (*_FORESTS, 'GradientBoosting', 'HistGradientBoosting')
_SEEDS = (17, 31, 47, 73, 101)
_PREFIX = 'MLTrainer:regressor:'

SYNTHETIC_ONLY = {_PREFIX + name: {'weighted', 'multioutput'} for name in _NAMES}
SYNTHETIC_ONLY[_PREFIX + 'GradientBoosting'].add('missing')
SYNTHETIC_ONLY[_PREFIX + 'HistGradientBoosting'].add('categorical')

OUTPUTS = {
    _PREFIX + name: dict(mean='sample', scale='sample', design='normalized', labels='normalized', prediction='normalized',
                         reloaded_prediction='normalized', holdout='sample', validation_mae='metric',
                         validation_rmse='metric', test_mae='metric', test_rmse='metric', **units(name))
    for name in _NAMES
}


def _parameters(name, seed):
    params = dict(random_state=seed, max_depth=2)
    if name in _FORESTS:
        params.update(n_estimators=3, max_features=2, bootstrap=name == 'RandomForest',
                      n_jobs=1, criterion='squared_error')
    elif name == 'GradientBoosting':
        params.update(n_estimators=3, learning_rate=0.25, loss='squared_error', max_features=2)
    else:
        params.update(max_iter=3, learning_rate=0.25, loss='squared_error', min_samples_leaf=2,
                      max_bins=8, early_stopping=False)
    return dict(ml_params=params, pred_len=1)


def _build(trainer, name, parameters):
    trainer.algorithm_name = name
    trainer.model_parameter = parameters
    trainer.build_model()
    return trainer.ml_model


def _dump(model):
    import joblib

    # 上游 _save_ml_model 写入的就是裸估计器，非训练器或带预处理的管线。
    stream = BytesIO()
    joblib.dump(model, stream)
    stream.seek(0)
    return stream


def _predict(trainer, design, labels, weights=None, *, joblibs=None):
    import joblib

    model = trainer.ml_model
    prediction = trainer._predict_with_best_iteration(model, design)
    stream = _dump(model)
    if joblibs is not None:
        joblibs[_PREFIX + trainer.algorithm_name, f'seed_{model.random_state}'] = stream.getvalue()
    restored = joblib.load(stream)
    reloaded = trainer._predict_with_best_iteration(restored, design)
    return dict(prediction=prediction.tolist(), reloaded_prediction=reloaded.tolist(),
                **trace(trainer.algorithm_name, restored, design, labels, weights))


def _sequence(trainer, values, name, seed, joblibs):
    import numpy as np
    import torch
    from sklearn.preprocessing import StandardScaler

    parameters = _parameters(name, seed)
    model = _build(trainer, name, parameters)
    raw = np.asarray(values, dtype=np.float64).reshape(-1, 1)
    scale = StandardScaler().fit(raw[:48])
    sequence = torch.from_numpy(scale.transform(raw))
    windows = sequence.unfold(0, 5, 1).transpose(1, 2)
    # 标签保留一行历史，验证训练器只取 pred_len 个未来值。
    design, labels = trainer._dataloader_to_numpy([([windows[:, :4]], windows[:, 3:])])
    model.fit(design[:44], labels[:44])
    inputs = dict(values=values, history=4, fit_range=[0, 48], validation_range=[48, 56],
                  test_range=[56, 64], parameters=parameters, rng=contract(name))
    outputs = _predict(trainer, design, np.ascontiguousarray(labels[:44]), joblibs=joblibs)
    outputs.update(mean=scale.mean_.item(), scale=scale.scale_.item(),
                   design=design[:44].tolist(), labels=labels[:44].tolist(), holdout=[])
    prediction = np.asarray(outputs['prediction'])
    for split, start in [('validation', 44), ('test', 52)]:
        section = slice(start, start + 8)
        raw_pred, _, metrics = trainer._compute_ml_metrics(prediction[section], labels[section], scale)
        outputs['holdout'].extend(raw_pred.ravel().tolist())
        outputs[split + '_mae'] = metrics['MAE']
        outputs[split + '_rmse'] = metrics['RMSE']
    return dict(inputs=inputs, outputs=outputs)


def _weighted(trainer, name):
    import numpy as np

    # 普通树在比较前把特征转为 f32。ExtraTrees 取 [1, 2**31] 使跨度等于
    # RAND_R_MAX；种子 81 的首个切分恰好能由 f32 表示，而非舍入后冒充相等。
    extra = name == 'ExtraTrees'
    hist = name == 'HistGradientBoosting'
    params = _parameters(name, 81)
    options = params['ml_params']
    options['max_depth'] = 1
    if hist:
        options.update(max_iter=6, early_stopping=True, n_iter_no_change=2, tol=100.0)
    else:
        options['max_features'] = 1
    cut = (np.float64 if hist else np.float32)(347077984 if extra else 2)
    probes = [[np.nextafter(cut, type(cut)(dest)).item()] for dest in (0, cut, np.inf)]
    rows = [[1], [2**28], [2**30], [2**31]] if extra else [[0], [1], [3], [4]]
    labels, weights = [0., 1., 8., 9.], [1., 3., 2., 1.]
    if name != 'GradientBoosting':
        rows.append([None])
        probes.append([None])
        labels.append(1.)
        weights.append(2.)
    inputs = dict(parameters=params, design=rows * 3, labels=labels * 3,
                  sample_weight=weights * 3, probes=probes, rng=contract(name))
    fit_args = {}
    if hist:
        # 显式验证集代替估计器内部随机划分。容差高于初始损失，耐心耗尽后应只留两轮。
        inputs.update(validation_design=[[0.], [4.]], validation_labels=[0., 9.])
        fit_args.update(X_val=np.asarray(inputs['validation_design']), y_val=np.asarray(inputs['validation_labels']))
    design = np.asarray(inputs['design'] + probes, dtype=float)
    target, mass = np.asarray(inputs['labels']), np.asarray(inputs['sample_weight'])
    model = _build(trainer, name, params)
    model.fit(design[:len(target)], target, sample_weight=mass, **fit_args)
    return dict(inputs=inputs, outputs=_predict(trainer, design, target, mass))


def _rejection(call):
    try:
        call()
    except ValueError as exc:
        return f'{type(exc).__name__}: {str(exc).splitlines()[0]}'
    raise ValueError('分派出的回归器意外接受了反例')


def _multioutput(trainer, name):
    import torch

    params = _parameters(name, 17)
    params['pred_len'] = 2
    model = _build(trainer, name, params)
    data = torch.tensor([0, 1, 2, 0, 4, 2, 5, 1, 2, 3, 7, 6, 3], dtype=torch.float64)
    sequence = data.unfold(0, 6, 1).unsqueeze(-1)
    windows, targets = sequence[:, :4], sequence[:, 3:]
    inputs = dict(parameters=params, windows=windows.tolist(), targets=targets.tolist(), rng=contract(name))
    design, labels = trainer._dataloader_to_numpy([(windows, targets)])
    outputs = dict(design=design.tolist(), labels=labels.tolist())
    if name in _FORESTS:
        model.fit(design, labels)
        outputs.update(_predict(trainer, design, labels))
    else:
        outputs['fit_error'] = _rejection(lambda: model.fit(design, labels))
    return dict(inputs=inputs, outputs=outputs)


def _missing(trainer):
    import numpy as np

    name = 'GradientBoosting'
    params = _parameters(name, 17)
    inputs = dict(parameters=params, design=[[0.], [1.], [2.], [3.]], labels=[0., 1., 4., 9.],
                  missing_row=2, probes=[[None]], rng=contract(name))
    design = np.asarray(inputs['design'])
    labels = np.asarray(inputs['labels'])
    model = _build(trainer, name, params)
    model.fit(design, labels)
    probes = np.asarray(inputs['probes'], dtype=float)
    predict_error = _rejection(lambda: trainer._predict_with_best_iteration(model, probes))
    design[inputs['missing_row']] = np.nan
    fit_error = _rejection(lambda: model.fit(design, labels))
    return dict(inputs=inputs, outputs=dict(fit_error=fit_error, predict_error=predict_error))


def _categorical(trainer):
    import numpy as np

    name = 'HistGradientBoosting'
    params = _parameters(name, 17)
    params['ml_params'].update(categorical_features=[0], max_depth=1)
    # 非连续类别，奇偶交错；未见过的类别按缺失路由，而不是比较类别编号的大小。
    categories = [[10], [20], [30], [40], [None]]
    inputs = dict(parameters=params, design=categories * 12, labels=[0., 9., 0., 9., 0.] * 12,
                  probes=categories + [[50]], rng=contract(name))
    design = np.asarray(inputs['design'] + inputs['probes'], dtype=float)
    labels = np.asarray(inputs['labels'])
    model = _build(trainer, name, params)
    model.fit(design[:len(labels)], labels)
    return dict(inputs=inputs, outputs=_predict(trainer, design, labels))


def _generate(values, joblibs):
    import logging
    from industrytslib.core.model_trainers.prediction_trainers.ml_trainer import MLTrainer

    # 沿用上游 test_get_data_template 的入口：只运行真实分派、适配、预测和指标，
    # 不为离线参考启动带工程目录及 TensorBoard 写入的训练服务。
    trainer = object.__new__(MLTrainer)
    trainer.logger_ml = logging.getLogger(__name__)
    records = {}
    for name in _NAMES:
        branches = {f'seed_{seed}': _sequence(trainer, values, name, seed, joblibs if seed == 17 else None)
                    for seed in _SEEDS}
        branches['weighted'] = _weighted(trainer, name)
        branches['multioutput'] = _multioutput(trainer, name)
        if name == 'GradientBoosting':
            branches['missing'] = _missing(trainer)
        if name == 'HistGradientBoosting':
            branches['categorical'] = _categorical(trainer)
        records[_PREFIX + name] = branches
    return records


def generate(values):
    return _generate(values, None)


def generate_synthetic_with_joblibs():
    """只导出合成序列首种子的四个实际 joblib；不重训，不导出业务样本。"""
    from samples import synthetic

    joblibs = {}
    return _generate(synthetic(), joblibs), joblibs
