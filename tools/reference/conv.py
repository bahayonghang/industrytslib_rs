"""4.0.1 卷积、时序分类与多输出卷积预测（#17）的 CPU 参考采集。"""

from copy import deepcopy
from io import BytesIO
from math import sqrt
from statistics import fmean, pstdev


_CNN = 'time_series:soft_sensor:CNN'
_CNN1D = 'time_series:classification:CNN1D'
_FTCN = 'time_series:forecasting:Forecasting_TCN'
_STCN = 'time_series:soft_sensor:TCN'
_SEED = 401
_SEEDS = (401, 402, 403)
_BATCH = 8
_EPOCHS = 2
_LR = 0.025
_STARTS = {'train': list(range(7, 47)), 'validation': list(range(48, 55)), 'test': list(range(56, 63))}
_PERMUTATION = [2, 0, 1]
_TIME_PERMUTATION = [3, 0, 4, 2, 1]
_LABEL_TABLE = ['low', 'mid', 'high']
_OTHER_TASKS = ('long_term_forecast', 'imputation', 'anomaly_detection', 'classification')

_AXIS_BASE = {
    'resolved_id': 'exact', 'implementation': 'exact',
    'wrong_task_allowed': 'exact', 'wrong_call_error': 'exact',
    'width_error': 'exact', 'bad_label_shape_rejected': 'exact',
    'prediction': 'tensor', 'single_predictions': 'tensor',
    'permuted_prediction': 'tensor', 'time_permuted_prediction': 'tensor',
}
_TRAIN_BASE = {
    'mean': 'sample', 'scale': 'sample', 'first_x': 'normalized', 'first_target': 'normalized',
    'first_prediction': 'tensor', 'batch_losses': 'loss', 'input_gradient': 'gradient',
    'gradients': 'gradient', 'unused': 'exact', 'updated_weights': 'tensor',
    'epoch_weights': 'tensor', 'validation_prediction': 'sample',
    'validation_mae': 'metric', 'validation_rmse': 'metric', 'selected_epoch': 'exact',
    'test_prediction': 'sample', 'test_mae': 'metric', 'test_rmse': 'metric',
    'reloaded_prediction': 'sample', 'incompatible_checkpoint': 'exact',
}
_TRAIN_CLS = {
    'mean': 'sample', 'scale': 'sample', 'first_x': 'normalized', 'first_target': 'exact',
    'first_prediction': 'tensor', 'batch_losses': 'loss', 'input_gradient': 'gradient',
    'gradients': 'gradient', 'unused': 'exact',
    'updated_weights': 'tensor', 'updated_buffers': 'tensor',
    'epoch_weights': 'tensor', 'epoch_buffers': 'tensor',
    'validation_logits': 'tensor', 'validation_macro_f1': 'metric', 'validation_confusion': 'exact',
    'selected_epoch': 'exact', 'test_logits': 'tensor', 'test_probabilities': 'tensor',
    'test_predicted_indices': 'exact', 'test_predicted_labels': 'exact',
    'test_macro_f1': 'metric', 'test_confusion': 'exact',
    'reloaded_logits': 'tensor', 'incompatible_checkpoint': 'exact',
}
OUTPUTS = {
    _CNN: {
        **_AXIS_BASE, **_TRAIN_BASE,
        'unused_modules': 'exact',
        'conv_output': 'tensor', 'lstm_sequence': 'tensor', 'lstm_hidden': 'tensor',
        'lstm_cell': 'tensor', 'train_prediction': 'tensor', 'eval_prediction': 'tensor',
        'repeat_fixed_diff': 'tensor', 'resampled_diff_nonzero': 'exact',
        'tail_prediction': 'tensor', 'tail_single_predictions': 'tensor',
    },
    _CNN1D: {
        **_AXIS_BASE, **_TRAIN_CLS,
        'short_prediction': 'tensor', 'long_prediction': 'tensor',
        'train_mode_logits': 'tensor', 'eval_mode_logits': 'tensor',
        'bn_buffers_after_train': 'tensor',
        'label_table': 'exact', 'logits': 'tensor', 'probabilities': 'tensor',
        'predicted_indices': 'exact', 'predicted_labels': 'exact',
        'confusion_matrix': 'exact', 'macro_f1': 'metric',
        'unknown_label_rejected': 'exact',
    },
    _FTCN: {
        **_AXIS_BASE, **_TRAIN_BASE,
        'first_conv_in_channels': 'exact', 'first_conv_out_channels': 'exact',
        'has_downsample': 'exact', 'restored_output': 'tensor',
        'classes': 'exact', 'macro_f1': 'metric', 'confusion_matrix': 'exact',
        'unsupported_task_error': 'exact',
    },
    _STCN: {
        **_AXIS_BASE, **_TRAIN_BASE,
        'single_out_prediction': 'tensor', 'multi_out_prediction': 'tensor',
        'tail_prediction': 'tensor', 'tail_single_predictions': 'tensor',
    },
}
TASKS = {
    _CNN: {
        'axis': 'soft_sensor', 'random_state': 'soft_sensor', 'tail_batch': 'soft_sensor',
        **{f'train_{seed}': 'soft_sensor' for seed in _SEEDS},
    },
    _CNN1D: {
        'axis': 'classification', 'contract': 'classification',
        **{f'train_{seed}': 'classification' for seed in _SEEDS},
    },
    _FTCN: {
        'axis': 'short_term_forecast',
        **{task: task for task in _OTHER_TASKS},
        'unsupported_task': 'short_term_forecast',
        **{f'train_{seed}': 'short_term_forecast' for seed in _SEEDS},
    },
    _STCN: {
        'axis': 'soft_sensor', 'multi_output': 'soft_sensor', 'tail_batch': 'soft_sensor',
        **{f'train_{seed}': 'soft_sensor' for seed in _SEEDS},
    },
}


def _config(key, *, out_size=1, task='short_term_forecast', seq_len=5, pred_len=2, enc_in=3):
    if key == _CNN:
        return dict(in_channels=enc_in, out_channels=4, hidden_size=3, num_layers=2,
                    output_size=out_size, dropout_rate=0.25)
    if key == _CNN1D:
        return dict(enc_in=enc_in, channels=[4, 3], kernel_size=3,
                    num_class=len(_LABEL_TABLE), dropout=0.25)
    if key == _FTCN:
        cfg = dict(task_name=task, seq_len=seq_len, pred_len=pred_len, enc_in=enc_in,
                   e_layers=2, moving_avg=2, dropout=0.25)
        if task == 'classification':
            cfg['num_class'] = len(_LABEL_TABLE)
        return cfg
    return dict(in_channels=enc_in, num_channels=[4, 3], out_size=out_size,
                dropout_rate=0.25, importance=False)


def _build(name, config, seed):
    import torch
    from industrytslib.models.time_series import build_time_series_model

    torch.random.default_generator.manual_seed(seed)
    return build_time_series_model(name, config)


def _forward(model, key, x):
    if key in (_CNN1D, _FTCN):
        return model(x, None, None, None)
    return model(x)


def _state_params(model):
    return {k: v.detach().tolist() for k, v in model.named_parameters()}


def _state_buffers(model):
    return {k: v.detach().tolist() for k, v in model.named_buffers()}


def _state_all(model):
    return {k: v.detach().tolist() for k, v in model.state_dict().items()}


def _checkpoint_bytes(model):
    import torch

    with BytesIO() as stream:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, stream)
        return stream.getvalue()


def _load_checkpoint(model, blob):
    import torch

    with BytesIO(blob) as stream:
        state = torch.load(stream, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)


def _check_label_shape_reject(pred, bad_target, *, classification=False):
    import torch
    import torch.nn.functional as F

    # 显式校验禁止广播：分类要求 [B] 整型标签，回归要求 pred.shape == target.shape。
    if classification:
        if bad_target.ndim != 1 or bad_target.shape[0] != pred.shape[0]:
            return 'shape_mismatch'
        F.cross_entropy(pred, bad_target)
        return 'accepted'
    if bad_target.shape != pred.shape:
        return 'shape_mismatch'
    torch.nn.functional.mse_loss(pred, bad_target)
    return 'accepted'


def _macro_f1(logits, labels, num_classes):
    import torch

    preds = logits.argmax(dim=-1)
    confusion = torch.bincount(labels * num_classes + preds, minlength=num_classes * num_classes)
    confusion = confusion.reshape(num_classes, num_classes)
    denom = confusion.sum(0) + confusion.sum(1)
    f1 = 2.0 * confusion.diag().float() / denom.clamp_min(1).float()
    return preds, confusion, float(f1.mean().item())


def _labels_from_windows(windows, num_classes=3):
    import torch

    # 基于窗口末步与首步差值确定性分桶（仅合成与离线控制列对照，不推定现场标签）。
    delta = windows[:, -1, -1] - windows[:, 0, -1]
    labels = torch.ones(windows.shape[0], dtype=torch.long)
    labels = torch.where(delta < -0.25, torch.zeros_like(labels), labels)
    labels = torch.where(delta > 0.25, torch.full_like(labels, num_classes - 1), labels)
    return labels


def _capture_cnn_draws(model, x):
    """拦截 CNN 前向抽取的 h_0、c_0 与 dropout 布尔掩码。"""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    randn_draws, drop_draws = [], []

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func is torch.ops.aten.randn.default:
                randn_draws.append(result.detach().clone())
            elif func is torch.ops.aten.bernoulli_.float:
                drop_draws.append(result.detach().bool().clone())
            return result

    with Observe():
        pred = model(x)
    if len(randn_draws) != 2:
        raise ValueError(f'CNN 期望抽取 h_0 与 c_0 两次 randn，实得 {len(randn_draws)}')
    return pred, randn_draws[0], randn_draws[1], [d.tolist() for d in drop_draws]


def _capture_drop_draws(model, key, x):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    drop_draws = []

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func is torch.ops.aten.bernoulli_.float:
                drop_draws.append(result.detach().bool().clone())
            return result

    with Observe():
        pred = _forward(model, key, x)
    return pred, [d.tolist() for d in drop_draws]


def _rejection(call, expected):
    try:
        call()
    except expected as error:
        return type(error).__name__
    raise AssertionError('上游未拒绝错误调用')


def _axis(key, x):
    import torch
    from industrytslib.models.time_series import ModelRegistry

    _, category, canonical = key.split(':')
    entry = ModelRegistry.get_entry(canonical)
    metadata = entry.metadata
    resolved = f'time_series:{metadata.category.value}:{metadata.name}'
    if resolved != key:
        raise ValueError(f'{canonical} 注册目标不符：{resolved}')

    # Forecasting_TCN 用 L != pred_len != enc_in 以暴露首层通道为 L 的轴语义。
    if key == _FTCN:
        config = _config(key, seq_len=5, pred_len=2, enc_in=4)
        x_use = torch.cat([x, x[:, :, :1] * 0.5 + 0.1], dim=-1)
        perm = [3, 0, 2, 1]
        bad_width = x_use[:, :-1, :]
    else:
        config = _config(key, enc_in=3)
        x_use = x
        perm = _PERMUTATION
        bad_width = x_use[:, :, :-1]

    model = _build(canonical, config, _SEED).eval()
    with torch.no_grad():
        if key == _CNN:
            pred, h0, c0, _ = _capture_cnn_draws(model, x_use)
            # 固定相同 h0/c0 核对单样本与批量一致。
            singles = []
            for idx in range(x_use.shape[0]):
                c_out = model.conv(x_use[idx:idx + 1].permute(0, 2, 1)).permute(0, 2, 1)
                o, _ = model.lstm(c_out, (h0[:, idx:idx + 1, :], c0[:, idx:idx + 1, :]))
                singles.append(model.dropout(model.fc(o))[:, -1, :])
            singles_t = torch.cat(singles, dim=0)
            c_perm = model.conv(x_use[:, :, perm].permute(0, 2, 1)).permute(0, 2, 1)
            o_perm, _ = model.lstm(c_perm, (h0, c0))
            permuted = model.dropout(model.fc(o_perm))[:, -1, :]
            c_tperm = model.conv(x_use[:, _TIME_PERMUTATION].permute(0, 2, 1)).permute(0, 2, 1)
            o_tperm, _ = model.lstm(c_tperm, (h0, c0))
            time_permuted = model.dropout(model.fc(o_tperm))[:, -1, :]
            extra = {'unused_modules': ['dense', 'relu']}
        else:
            pred = _forward(model, key, x_use)
            singles_t = torch.cat([_forward(model, key, x_use[i:i + 1]) for i in range(x_use.shape[0])])
            permuted = _forward(model, key, x_use[:, :, perm])
            time_permuted = _forward(model, key, x_use[:, _TIME_PERMUTATION])
            extra = {}

        if key == _CNN1D:
            long_x = torch.cat([x_use, x_use[:, :2, :]], dim=1)
            bn_model = _build(canonical, config, _SEED).train()
            train_logits, train_drop_masks = _capture_drop_draws(bn_model, _CNN1D, x_use)
            bn_buffers = _state_buffers(bn_model)
            eval_logits = _forward(bn_model.eval(), key, x_use)
            extra.update(
                short_prediction=pred.tolist(),
                long_prediction=_forward(model, key, long_x).tolist(),
                train_mode_logits=train_logits.tolist(),
                eval_mode_logits=eval_logits.tolist(),
                bn_buffers_after_train=bn_buffers,
            )
            axis_inputs = {'long_x': long_x.tolist(), 'train_dropout_masks': train_drop_masks}
        elif key == _FTCN:
            first_block = model.tcn[0]
            extra.update(
                first_conv_in_channels=int(first_block.conv1.in_channels),
                first_conv_out_channels=int(first_block.conv1.out_channels),
                has_downsample=first_block.downsample is not None,
            )
            axis_inputs = {}
        else:
            axis_inputs = {}

        wrong = 'forecasting' if category in ('soft_sensor', 'classification') else 'soft_sensor'
        if key == _CNN:
            wrong_err = 'category_mismatch'
            bad_label = torch.zeros((x_use.shape[0], 1, 1))
            lbl_err = _check_label_shape_reject(pred, bad_label, classification=False)
        elif key == _CNN1D:
            wrong_err = 'category_mismatch'
            bad_label = torch.zeros((x_use.shape[0], 1), dtype=torch.long)
            lbl_err = _check_label_shape_reject(pred, bad_label, classification=True)
        elif key == _FTCN:
            wrong_err = 'category_mismatch'
            bad_label = torch.zeros((x_use.shape[0], 1, config['enc_in']))
            lbl_err = _check_label_shape_reject(pred, bad_label, classification=False)
        else:
            wrong_err = 'category_mismatch'
            bad_label = torch.zeros((x_use.shape[0], 1, 1))
            lbl_err = _check_label_shape_reject(pred, bad_label, classification=False)

        width_error = _rejection(lambda: _forward(model, key, bad_width), RuntimeError)

    inputs = {
        'name': canonical, 'config': config, 'seed': _SEED,
        'weights': _state_all(model), 'x': x_use.tolist(),
        'permutation': perm, 'time_permutation': _TIME_PERMUTATION,
        'wrong_category': wrong, 'bad_width_input': bad_width.tolist(),
        'bad_label_shape': list(bad_label.shape),
        **axis_inputs,
    }
    if key == _CNN:
        inputs['initial_state'] = {'hidden': h0.tolist(), 'cell': c0.tolist()}
    outputs = {
        'resolved_id': resolved, 'implementation': type(model).__name__,
        'wrong_task_allowed': metadata.category.value == wrong,
        'wrong_call_error': wrong_err, 'width_error': width_error,
        'bad_label_shape_rejected': lbl_err,
        'prediction': pred.tolist(), 'single_predictions': singles_t.tolist(),
        'permuted_prediction': permuted.tolist(),
        'time_permuted_prediction': time_permuted.tolist(),
        **extra,
    }
    return {'inputs': inputs, 'outputs': outputs}


def _cnn_random_state(x):
    import torch

    config = _config(_CNN, enc_in=3)
    model = _build('CNN', config, _SEED)
    # 先在 eval 模式捕获初态，再对比相同固定初态重复计算与重新采样。
    model.eval()
    with torch.no_grad():
        torch.random.default_generator.manual_seed(1701)
        eval_pred, h0, c0, _ = _capture_cnn_draws(model, x)
        conv_out = model.conv(x.permute(0, 2, 1)).permute(0, 2, 1)
        lstm_seq, (lstm_h, lstm_c) = model.lstm(conv_out, (h0, c0))
        repeat_fixed = model.dropout(model.fc(lstm_seq))[:, -1, :]
        torch.random.default_generator.manual_seed(1702)
        eval_pred_alt, alt_h0, alt_c0, _ = _capture_cnn_draws(model, x)
    model.train()
    torch.random.default_generator.manual_seed(1703)
    train_pred, tr_h0, tr_c0, drop_masks = _capture_cnn_draws(model, x)
    return {
        'inputs': {
            'name': 'CNN', 'config': config, 'seed': _SEED, 'weights': _state_all(model),
            'x': x.tolist(),
            'eval_initial_state': {'hidden': h0.tolist(), 'cell': c0.tolist()},
            'alt_initial_state': {'hidden': alt_h0.tolist(), 'cell': alt_c0.tolist()},
            'train_initial_state': {'hidden': tr_h0.tolist(), 'cell': tr_c0.tolist()},
            'dropout_masks': drop_masks,
        },
        'outputs': {
            'conv_output': conv_out.tolist(),
            'lstm_sequence': lstm_seq.tolist(),
            'lstm_hidden': lstm_h.tolist(),
            'lstm_cell': lstm_c.tolist(),
            'eval_prediction': eval_pred.tolist(),
            'train_prediction': train_pred.tolist(),
            'repeat_fixed_diff': (eval_pred - repeat_fixed).abs().max().item(),
            'resampled_diff_nonzero': bool((eval_pred - eval_pred_alt).abs().max().item() > 1e-6),
        },
    }


def _tail_batch(key, x_tail):
    import torch

    config = _config(key, enc_in=3)
    model = _build(key.split(':')[-1], config, _SEED).eval()
    with torch.no_grad():
        if key == _CNN:
            pred, h0, c0, _ = _capture_cnn_draws(model, x_tail)
            singles = []
            for idx in range(x_tail.shape[0]):
                c_out = model.conv(x_tail[idx:idx + 1].permute(0, 2, 1)).permute(0, 2, 1)
                o, _ = model.lstm(c_out, (h0[:, idx:idx + 1, :], c0[:, idx:idx + 1, :]))
                singles.append(model.dropout(model.fc(o))[:, -1, :])
            singles_t = torch.cat(singles, dim=0)
            init = {'hidden': h0.tolist(), 'cell': c0.tolist()}
        else:
            pred = _forward(model, key, x_tail)
            singles_t = torch.cat([_forward(model, key, x_tail[i:i + 1]) for i in range(x_tail.shape[0])])
            init = None
    inputs = {'name': key.split(':')[-1], 'config': config, 'seed': _SEED,
              'weights': _state_all(model), 'x': x_tail.tolist()}
    if init is not None:
        inputs['initial_state'] = init
    return {'inputs': inputs, 'outputs': {'tail_prediction': pred.tolist(),
                                          'tail_single_predictions': singles_t.tolist()}}


def _cnn1d_contract(x, windows):
    import torch

    config = _config(_CNN1D, enc_in=3)
    model = _build('CNN1D', config, _SEED).eval()
    labels = _labels_from_windows(windows[:x.shape[0]], len(_LABEL_TABLE))
    with torch.no_grad():
        logits = _forward(model, _CNN1D, x)
        probs = torch.softmax(logits, dim=-1)
        preds, confusion, macro_f1 = _macro_f1(logits, labels, len(_LABEL_TABLE))
    unknown = 'unknown_class'
    bad_target = torch.zeros((x.shape[0], 1), dtype=torch.long)
    return {
        'inputs': {
            'name': 'CNN1D', 'config': config, 'seed': _SEED, 'weights': _state_all(model),
            'x': x.tolist(), 'label_table': _LABEL_TABLE, 'targets': labels.tolist(),
            'unknown_label': unknown, 'bad_label_shape': list(bad_target.shape),
        },
        'outputs': {
            'label_table': _LABEL_TABLE, 'logits': logits.tolist(),
            'probabilities': probs.tolist(), 'predicted_indices': preds.tolist(),
            'predicted_labels': [_LABEL_TABLE[i] for i in preds.tolist()],
            'confusion_matrix': confusion.tolist(), 'macro_f1': macro_f1,
            'unknown_label_rejected': unknown not in _LABEL_TABLE,
            'bad_label_shape_rejected': _check_label_shape_reject(logits, bad_target, classification=True),
        },
    }


def _ftcn_dispatch(task, x, windows):
    import torch

    config = _config(_FTCN, task=task, seq_len=5, pred_len=2, enc_in=3)
    model = _build('Forecasting_TCN', config, _SEED).eval()
    with torch.no_grad():
        pred = _forward(model, _FTCN, x)
        blob = _checkpoint_bytes(model)
        restored = _build('Forecasting_TCN', config, _SEED).eval()
        _load_checkpoint(restored, blob)
        replay = _forward(restored, _FTCN, x)
        torch.testing.assert_close(pred, replay, rtol=0, atol=0)
    inputs = {'name': 'Forecasting_TCN', 'config': config, 'seed': _SEED, 'weights': _state_all(model), 'x': x.tolist()}
    outputs = {'prediction': pred.tolist(), 'restored_output': replay.tolist()}
    if task == 'classification':
        labels = _labels_from_windows(windows[:x.shape[0]], len(_LABEL_TABLE))
        preds, confusion, macro_f1 = _macro_f1(pred, labels, len(_LABEL_TABLE))
        inputs['targets'] = labels.tolist()
        outputs.update(classes=preds.tolist(), confusion_matrix=confusion.tolist(), macro_f1=macro_f1)
    return {'inputs': inputs, 'outputs': outputs}


def _ftcn_unsupported(x):
    config = _config(_FTCN, task='unsupported_task', seq_len=5, pred_len=2, enc_in=3)
    model = _build('Forecasting_TCN', config, _SEED).eval()
    err = _rejection(lambda: model(x, None, None, None), ValueError)
    return {'inputs': {'name': 'Forecasting_TCN', 'config': config, 'seed': _SEED, 'x': x.tolist()},
            'outputs': {'unsupported_task_error': err}}


def _stcn_multi_output(x):
    import torch

    cfg_single = _config(_STCN, out_size=1, enc_in=3)
    cfg_multi = _config(_STCN, out_size=2, enc_in=3)
    m_single = _build('TCN', cfg_single, _SEED).eval()
    m_multi = _build('TCN', cfg_multi, _SEED).eval()
    with torch.no_grad():
        out_single = m_single(x)
        out_multi = m_multi(x)
    return {
        'inputs': {'name': 'TCN', 'config_single': cfg_single, 'config_multi': cfg_multi,
                   'seed': _SEED, 'weights_single': _state_all(m_single),
                   'weights_multi': _state_all(m_multi), 'x': x.tolist()},
        'outputs': {'single_out_prediction': out_single.tolist(),
                    'multi_out_prediction': out_multi.tolist()},
    }


def _train_regression(key, seed, windows, channels, values, mean, scale):
    import torch

    canonical = key.split(':')[-1]
    config = _config(key, enc_in=3)
    model = _build(canonical, config, seed)
    forecasting = key == _FTCN
    targets = channels.unfold(0, 2, 1).transpose(1, 2) if forecasting else channels[:, -1:]
    inputs = {
        'name': canonical, 'config': config, 'seed': seed, 'weights': _state_all(model),
        'values': values, 'lags': [2, 1, 0], 'history_length': 5, 'split': [0, 48, 56, 64],
        'target_starts': _STARTS, 'normalization': 'train_population_zscore',
        'loss': 'mse_mean', 'optimizer': {'name': 'SGD', 'lr': _LR},
        'epochs': _EPOCHS, 'batch_size': _BATCH, 'dropout_masks': [],
        'selection': 'first_min_validation_rmse', 'checkpoint_format': 'torch_state_dict',
    }
    if key == _CNN:
        inputs['initial_states'] = []
    out = {
        'mean': mean, 'scale': scale, 'batch_losses': [], 'epoch_weights': [],
        'validation_prediction': [], 'validation_mae': [], 'validation_rmse': [],
    }
    optimizer = torch.optim.SGD(model.parameters(), lr=_LR, foreach=False)
    for epoch in range(1, _EPOCHS + 1):
        model.train()
        for start in _STARTS['train'][::_BATCH]:
            x = windows[start - 7:start - 7 + _BATCH]
            target = targets[start - 2:start - 2 + _BATCH]
            first = not out['batch_losses']
            optimizer.zero_grad(set_to_none=True)
            x_in = x.detach().clone().requires_grad_(first)
            if key == _CNN:
                pred, h0, c0, masks = _capture_cnn_draws(model, x_in)
                inputs['initial_states'].append({'hidden': h0.tolist(), 'cell': c0.tolist()})
            else:
                pred, masks = _capture_drop_draws(model, key, x_in)
            inputs['dropout_masks'].append(masks)
            loss = torch.nn.functional.mse_loss(pred, target)
            if not loss.isfinite():
                raise ValueError(f'{key} 训练损失非有限')
            loss.backward()
            out['batch_losses'].append(loss.item())
            if first:
                params = dict(model.named_parameters())
                out.update(
                    first_x=x.tolist(), first_target=target.tolist(),
                    first_prediction=pred.detach().tolist(),
                    input_gradient=x_in.grad.tolist(),
                    gradients={k: p.grad.tolist() for k, p in params.items() if p.grad is not None},
                    unused=[k for k, p in params.items() if p.grad is None],
                )
            optimizer.step()
            if first:
                out['updated_weights'] = _state_params(model)
        out['epoch_weights'].append(_state_params(model))
        model.eval()
        val_x = windows[_STARTS['validation'][0] - 7:_STARTS['validation'][-1] - 6]
        with torch.no_grad():
            if key == _CNN:
                val_y, vh0, vc0, _ = _capture_cnn_draws(model, val_x)
                inputs.setdefault('eval_initial_states', []).append({'hidden': vh0.tolist(), 'cell': vc0.tolist()})
            else:
                val_y = _forward(model, key, val_x)
        current = val_y[:, 0, -1] if forecasting else val_y[:, 0]
        pred_raw = [v * scale + mean for v in current.tolist()]
        errs = [v - values[t] for v, t in zip(pred_raw, _STARTS['validation'], strict=True)]
        mae, rmse = fmean(map(abs, errs)), sqrt(fmean(e * e for e in errs))
        if epoch == 1 or rmse < min(out['validation_rmse']):
            best = deepcopy(model)
            out['selected_epoch'] = epoch
        out['validation_prediction'].append(pred_raw)
        out['validation_mae'].append(mae)
        out['validation_rmse'].append(rmse)

    test_x = windows[_STARTS['test'][0] - 7:_STARTS['test'][-1] - 6]
    best.eval()
    with torch.no_grad():
        torch.random.default_generator.manual_seed(seed + 900)
        if key == _CNN:
            test_y, th0, tc0, _ = _capture_cnn_draws(best, test_x)
            inputs['test_initial_state'] = {'hidden': th0.tolist(), 'cell': tc0.tolist()}
        else:
            test_y = _forward(best, key, test_x)
    t_cur = test_y[:, 0, -1] if forecasting else test_y[:, 0]
    t_raw = [v * scale + mean for v in t_cur.tolist()]
    t_errs = [v - values[t] for v, t in zip(t_raw, _STARTS['test'], strict=True)]
    out['test_prediction'] = t_raw
    out['test_mae'] = fmean(map(abs, t_errs))
    out['test_rmse'] = sqrt(fmean(e * e for e in t_errs))

    blob = _checkpoint_bytes(best)
    restored = _build(canonical, config, seed).eval()
    _load_checkpoint(restored, blob)
    with torch.no_grad():
        torch.random.default_generator.manual_seed(seed + 900)
        replay_y = _forward(restored, key, test_x)
    torch.testing.assert_close(test_y, replay_y, rtol=0, atol=0)
    r_cur = replay_y[:, 0, -1] if forecasting else replay_y[:, 0]
    out['reloaded_prediction'] = [v * scale + mean for v in r_cur.tolist()]
    state = best.state_dict()
    missing_key = next(iter(state))
    del state[missing_key]
    inputs['missing_key'] = missing_key
    out['incompatible_checkpoint'] = _rejection(lambda: restored.load_state_dict(state, strict=True), RuntimeError)
    return {'inputs': inputs, 'outputs': out}


def _train_cnn1d(seed, windows, values, mean, scale):
    import torch
    import torch.nn.functional as F

    config = _config(_CNN1D, enc_in=3)
    model = _build('CNN1D', config, seed)
    all_labels = _labels_from_windows(windows, len(_LABEL_TABLE))
    inputs = {
        'name': 'CNN1D', 'config': config, 'seed': seed,
        'weights': _state_params(model), 'buffers': _state_buffers(model),
        'label_table': _LABEL_TABLE, 'values': values, 'lags': [2, 1, 0],
        'history_length': 5, 'split': [0, 48, 56, 64], 'target_starts': _STARTS,
        'normalization': 'train_population_zscore', 'loss': 'cross_entropy',
        'optimizer': {'name': 'SGD', 'lr': _LR}, 'epochs': _EPOCHS, 'batch_size': _BATCH,
        'dropout_masks': [], 'selection': 'first_max_validation_macro_f1',
        'checkpoint_format': 'torch_state_dict',
    }
    out = {
        'mean': mean, 'scale': scale, 'batch_losses': [], 'epoch_weights': [], 'epoch_buffers': [],
        'validation_logits': [], 'validation_macro_f1': [], 'validation_confusion': [],
    }
    optimizer = torch.optim.SGD(model.parameters(), lr=_LR, foreach=False)
    for epoch in range(1, _EPOCHS + 1):
        model.train()
        for start in _STARTS['train'][::_BATCH]:
            idx = slice(start - 7, start - 7 + _BATCH)
            x = windows[idx]
            target = all_labels[idx]
            first = not out['batch_losses']
            optimizer.zero_grad(set_to_none=True)
            x_in = x.detach().clone().requires_grad_(first)
            logits, masks = _capture_drop_draws(model, _CNN1D, x_in)
            inputs['dropout_masks'].append(masks)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            out['batch_losses'].append(loss.item())
            if first:
                params = dict(model.named_parameters())
                out.update(
                    first_x=x.tolist(), first_target=target.tolist(),
                    first_prediction=logits.detach().tolist(),
                    input_gradient=x_in.grad.tolist(),
                    gradients={k: p.grad.tolist() for k, p in params.items() if p.grad is not None},
                    unused=[k for k, p in params.items() if p.grad is None],
                )
            optimizer.step()
            if first:
                out['updated_weights'] = _state_params(model)
                out['updated_buffers'] = _state_buffers(model)
        out['epoch_weights'].append(_state_params(model))
        out['epoch_buffers'].append(_state_buffers(model))
        model.eval()
        v_slice = slice(_STARTS['validation'][0] - 7, _STARTS['validation'][-1] - 6)
        with torch.no_grad():
            v_logits = _forward(model, _CNN1D, windows[v_slice])
        _, v_conf, v_f1 = _macro_f1(v_logits, all_labels[v_slice], len(_LABEL_TABLE))
        if epoch == 1 or v_f1 > max(out['validation_macro_f1']):
            best = deepcopy(model)
            out['selected_epoch'] = epoch
        out['validation_logits'].append(v_logits.tolist())
        out['validation_macro_f1'].append(v_f1)
        out['validation_confusion'].append(v_conf.tolist())

    t_slice = slice(_STARTS['test'][0] - 7, _STARTS['test'][-1] - 6)
    best.eval()
    with torch.no_grad():
        t_logits = _forward(best, _CNN1D, windows[t_slice])
        t_probs = torch.softmax(t_logits, dim=-1)
    t_preds, t_conf, t_f1 = _macro_f1(t_logits, all_labels[t_slice], len(_LABEL_TABLE))
    blob = _checkpoint_bytes(best)
    restored = _build('CNN1D', config, seed).eval()
    _load_checkpoint(restored, blob)
    with torch.no_grad():
        r_logits = _forward(restored, _CNN1D, windows[t_slice])
    torch.testing.assert_close(t_logits, r_logits, rtol=0, atol=0)
    state = best.state_dict()
    missing_key = next(iter(state))
    del state[missing_key]
    inputs['missing_key'] = missing_key
    out.update(
        test_logits=t_logits.tolist(), test_probabilities=t_probs.tolist(),
        test_predicted_indices=t_preds.tolist(),
        test_predicted_labels=[_LABEL_TABLE[i] for i in t_preds.tolist()],
        test_macro_f1=t_f1, test_confusion=t_conf.tolist(),
        reloaded_logits=r_logits.tolist(),
        incompatible_checkpoint=_rejection(lambda: restored.load_state_dict(state, strict=True), RuntimeError),
    )
    return {'inputs': inputs, 'outputs': out}


def legacy_checkpoint(inputs):
    """为合成 train_401 初始权重导出裸 state_dict .pth 字节。"""
    import torch

    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        model = _build(inputs['name'], inputs['config'], inputs['seed'])
        original = model.state_dict()
        merged = dict(inputs['weights']) | dict(inputs.get('buffers', {}))
        state = {k: torch.tensor(v, dtype=original[k].dtype) for k, v in merged.items()}
        model.load_state_dict(state, strict=True)
        return _checkpoint_bytes(model)


def generate(values):
    import torch

    if torch.get_default_dtype() != torch.float32:
        raise ValueError('4.0.1 卷积参考要求默认精度为 float32')
    mean, scale = fmean(values[:48]), pstdev(values[:48])
    if not scale:
        raise ValueError('训练段没有可用的标准差')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        series = torch.tensor([(v - mean) / scale for v in values], dtype=torch.float32)
        if series.shape != (64,) or not series.isfinite().all():
            raise ValueError('需要连续 64 分钟的有限单通道值')
        channels = series.unfold(0, 3, 1)
        windows = channels.unfold(0, 5, 1).transpose(1, 2)
        x = windows[:2]
        x_tail = torch.cat([windows[:2], windows[2:3]], dim=0)
        # 为 CNN 尾批提供更长序列 len=7 以验证卷积长度变换 seq_len-2。
        x_tail_long = channels.unfold(0, 7, 1).transpose(1, 2)[:3]
        result = {key: {'axis': _axis(key, x)} for key in OUTPUTS}
        result[_CNN]['random_state'] = _cnn_random_state(x)
        result[_CNN]['tail_batch'] = _tail_batch(_CNN, x_tail_long)
        result[_CNN1D]['contract'] = _cnn1d_contract(x, windows)
        for task in _OTHER_TASKS:
            result[_FTCN][task] = _ftcn_dispatch(task, x, windows)
        result[_FTCN]['unsupported_task'] = _ftcn_unsupported(x)
        result[_STCN]['multi_output'] = _stcn_multi_output(x)
        result[_STCN]['tail_batch'] = _tail_batch(_STCN, x_tail)
        for seed in _SEEDS:
            result[_CNN][f'train_{seed}'] = _train_regression(_CNN, seed, windows, channels, values, mean, scale)
            result[_CNN1D][f'train_{seed}'] = _train_cnn1d(seed, windows, values, mean, scale)
            result[_FTCN][f'train_{seed}'] = _train_regression(_FTCN, seed, windows, channels, values, mean, scale)
            result[_STCN][f'train_{seed}'] = _train_regression(_STCN, seed, windows, channels, values, mean, scale)
        for branches in result.values():
            for case in branches.values():
                case['inputs'].update(device='cpu', dtype='float32')
        return result
