"""以分钟样本构造时序训练折。非预测任务用独立构造的标签，不代表现场事件。"""

import torch
import torch.nn.functional as F


def config_for(task):
    short = task == 'short_term_forecast'
    channels = 3 if short else 2
    return dict(task_name=task, seq_len=17 if short else 4 if task == 'classification' else 8,
                pred_len=2 if short else 4 if task == 'long_term_forecast' else 0,
                label_len=3 if task.endswith('forecast') else 0, enc_in=channels, dec_in=channels,
                in_channels=channels, c_out=1 if short else channels, features='MS' if short else 'M',
                d_model=4, n_heads=2, d_ff=6, e_layers=2, d_layers=2, num_class=2,
                dropout=0.125 if task == 'long_term_forecast' else 0.0,
                embed='timeF', freq='t', factor=5, activation='gelu')


def windows(values, cfg):
    """预测按目标切分；分类、重构和遮蔽窗口不跨折。变换只拟合前 48 点。"""
    series = torch.tensor(values, dtype=torch.float32)
    if series.shape != (64,) or not series.isfinite().all():
        raise ValueError('需要 64 个有限的单通道样本')
    std, mean = torch.std_mean(series[:48], correction=0)
    scale = torch.sqrt(std.square() + 1e-5)
    t = torch.arange(64)[:, None]
    lags = torch.arange(cfg['enc_in'] - 1, -1, -1)
    raw = series[(t - lags).clamp_min(0)]
    z = (raw - mean) / scale
    # 固定合成时钟，五个可提前计算的特征与目标无关。
    periods = torch.tensor([60, 24, 7, 31, 12])
    marks = (t % periods).float() / periods - 0.5
    task, length, horizon = cfg['task_name'], cfg['seq_len'], cfg['pred_len']
    inputs = dict(values=values, fit_range=[0, 48], scale_epsilon=1e-5, lags=lags.tolist(),
                  left_pad='replicate', time_marks=marks.tolist())
    if task == 'anomaly_detection':
        inputs.update(spike={'test_indices': [4, 5], 'channel': -1, 'normalized_delta': 4.0},
                      quantile=0.95, interpolation='linear', score='channel_mean_squared_error')
    if task == 'classification':
        inputs.update(label_rule='last_visible_current_gt_first', classes=[0, 1])
    if task == 'imputation':
        inputs.update(mask_seed=1901, mask_semantics='true_observed_zero_hidden')
        rng = torch.Generator().manual_seed(inputs['mask_seed'])
    folds = {}
    for fold, left, right in (('train', 0, 48), ('validation', 48, 56), ('test', 56, 64)):
        if horizon:
            first = max(left, length)
            origins = range(first + (-first % horizon), right - horizon + 1, horizon)
        else:
            origins = range(left, right - length + 1, 1 if task == 'classification' else length)
        data, inputs[fold] = [], []
        for i in origins:
            start = i - length if horizon else i
            x = z[start:start + length]
            item = {'start': start}
            if horizon:
                target = slice(i - cfg['label_len'], i + horizon)
                row = (x, z[target], marks[start:i], marks[target])
            elif task == 'classification':
                valid = torch.arange(length) < length - (i % 2)
                label = (x[valid][-1, -1] > x[0, -1]).long()
                item.update(mask=valid.tolist(), label=label.item())
                row = (x.masked_fill(~valid[:, None], 0), label, valid)
            elif task == 'imputation':
                # 每列恰遮两点，分母和所有被评分的集合均非空。
                mask = torch.rand(x.shape, generator=rng).argsort(dim=0) >= 2
                item.update(mask=mask.tolist(), raw=raw[i:i + length].tolist())
                row = (x.masked_fill(~mask, 0), x, marks[i:i + length], mask)
            else:
                if fold == 'test':
                    x = x.clone()
                    spike = inputs['spike']
                    x[spike['test_indices'], spike['channel']] += spike['normalized_delta']
                row = (x,)
            inputs[fold].append(item)
            data.append(row)
        folds[fold] = tuple(torch.stack(col) for col in zip(*data, strict=True))
    return inputs, folds, mean, scale


def forward(trainer, batch):
    model = trainer.model
    task = trainer.model_parameter['task_name']
    if task.endswith('forecast'):
        if model.training:
            result = trainer._process_one_batch(*batch)
            loss, prediction, _, _ = trainer._training_loss_from_batch(result)
            return prediction, loss
        prediction, target = trainer._process_one_batch_test(model, *batch)
    elif task == 'classification':
        x, labels, valid = batch
        prediction = model(x, valid.float(), None, None)
        return prediction, F.cross_entropy(prediction, labels)
    elif task == 'imputation':
        x, target, marks, valid = batch
        prediction = model(x, marks, None, None, valid)
        return prediction, F.mse_loss(prediction[~valid], target[~valid])
    else:
        target, = batch
        prediction = model(target, None, None, None)
    return prediction, F.mse_loss(prediction, target)


def _classification(prediction, labels):
    classes = prediction.argmax(dim=-1)
    confusion = torch.bincount(labels * 2 + classes, minlength=4).reshape(2, 2)
    denom = confusion.sum(0) + confusion.sum(1)
    f1 = 2 * confusion.diag() / denom.clamp_min(1)
    return dict(confusion=confusion.tolist(), classes=classes.tolist(), metrics={'macro_f1': f1.mean().item()})


def _detection(trainer, folds, prediction, inputs):
    reconstructed, _ = forward(trainer, folds['train'])
    train_scores = (reconstructed - folds['train'][0]).square().mean(-1)
    threshold = torch.quantile(train_scores, inputs['quantile'], interpolation=inputs['interpolation'])
    scores = (prediction - folds['test'][0]).square().mean(-1).flatten()
    alarms = scores > threshold
    events = torch.zeros_like(alarms)
    indices = inputs['spike']['test_indices']
    events[indices] = True
    hits = torch.where(alarms & events)[0]
    return dict(scores=scores.tolist(), train_scores=train_scores.tolist(), threshold=threshold.item(),
                alarms=alarms.tolist(), delay=hits[0].item() - indices[0] if hits.numel() else None,
                metrics={'recall': alarms[events].float().mean().item(),
                         'false_positive_rate': alarms[~events].float().mean().item()})


def evaluate(trainer, folds, prediction, inputs, mean, scale):
    task = trainer.model_parameter['task_name']
    if task == 'classification':
        return _classification(prediction, folds['test'][1])
    if task == 'anomaly_detection':
        return _detection(trainer, folds, prediction, inputs)
    raw = prediction * scale + mean
    if task == 'imputation':
        target = torch.tensor([item['raw'] for item in inputs['test']])
        errors = (raw - target)[~folds['test'][3]]
    else:
        # M 训练保留所有通道；两个预测任务都只统计当分钟原始测点。
        errors = raw[..., -1].flatten() - torch.tensor(inputs['values'][56:])
    return dict(test_raw=raw.tolist(), metrics={'mae': errors.abs().mean().item(),
                                                'rmse': errors.square().mean().sqrt().item()})
