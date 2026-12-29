"""通过上游训练器生成参考，不反序列化任何外部模型。"""


def fit(windows, targets, horizon, alpha, *, holdout=None, scale=None, synthetic_model=None):
    import torch
    from industrytslib.core.model_trainers.prediction_trainers.ml_trainer import MLTrainer

    params = {'pred_len': horizon, 'ml_params': {'alpha': alpha, 'fit_intercept': True, 'solver': 'svd'}}
    trainer = MLTrainer('ridge_reference', save_history=False)
    trainer.model_parameter = params
    trainer.algorithm_name = 'Ridge'
    trainer.build_model()
    batch = ([torch.tensor(windows, dtype=torch.float64)], torch.tensor(targets, dtype=torch.float64))
    design, labels = trainer._dataloader_to_numpy([batch])
    model = trainer.ml_model.fit(design, labels)
    case = {
        'inputs': {'windows': windows, 'targets': targets, 'parameters': params},
        'outputs': {
            'design': design.tolist(), 'labels': labels.tolist(),
            'coefficients': model.coef_.tolist(), 'intercept': model.intercept_.tolist(),
            'prediction': model.predict(design).tolist(),
        },
    }
    if synthetic_model is not None:
        import hashlib
        trainer._save_ml_model(synthetic_model)
        case['outputs']['joblib_sha256'] = hashlib.sha256(synthetic_model.read_bytes()).hexdigest()
    if holdout is not None:
        case['inputs']['holdout'] = holdout.tolist()
        predicted = model.predict(holdout.reshape(len(holdout), -1))
        first = scale.inverse_transform(predicted[:, ::2].reshape(-1, 1))
        case['outputs']['holdout_first_channel'] = first.reshape(-1, horizon).tolist()
    return case


def generate(values: list[float], synthetic_model=None) -> dict[str, dict]:
    import numpy as np
    from sklearn.preprocessing import StandardScaler

    # 标准化只拟合前 48 分钟。第二个通道与首列线性相关，覆盖秩亏。
    raw = np.asarray(values, dtype=np.float64).reshape(-1, 1)
    scale = StandardScaler().fit(raw[:48])
    series = scale.transform(raw).ravel()
    features = np.column_stack((series, 2 * series))
    windows = [features[i - 3:i].tolist() for i in range(3, 47)]
    targets = [features[i - 1:i + 2].tolist() for i in range(3, 47)]
    test = np.asarray([features[i - 3:i] for i in range(48, 63)])
    case = fit(windows, targets, 2, 1.0, holdout=test, scale=scale, synthetic_model=synthetic_model)
    case['inputs'].update({'mean': scale.mean_.item(), 'scale': scale.scale_.item(), 'fit_range': [0, 48]})
    return {'MLTrainer:regressor:Ridge': case}
