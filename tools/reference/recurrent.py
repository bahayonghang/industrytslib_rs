"""4.0.1 循环与线性基线：用同一段可见历史区分变量递推和时间递推。"""

from copy import deepcopy
from io import BytesIO
from math import sqrt
from statistics import fmean, pstdev


_FORECAST = 'time_series:forecasting:Forecasting_LSTM'
_LINEAR = 'time_series:forecasting:Linear'
_VANILLA = 'time_series:soft_sensor:VanillaLSTM'
_GRU = 'time_series:soft_sensor:GRU'
_SEED = 401
_SEEDS = (401, 402, 403)
_BATCH = 8
_EPOCHS = 2
_LR = 0.025
_STARTS = {'train': list(range(7, 47)), 'validation': list(range(48, 55)), 'test': list(range(56, 63))}
_PERMUTATION = [2, 0, 1]
_TIME_PERMUTATION = [3, 0, 4, 2, 1]
_OTHER_TASKS = ('long_term_forecast', 'classification', 'imputation', 'anomaly_detection')
_AXIS = {
    'resolved_id': 'exact', 'implementation': 'exact', 'wrong_task_allowed': 'exact',
    'wrong_call_error': 'exact', 'width_error': 'exact', 'prediction': 'tensor',
    'single_predictions': 'tensor', 'permuted_prediction': 'tensor', 'time_permuted_prediction': 'tensor',
}
_RECURRENT = {
    f'{mode}_{field}': 'tensor'
    for mode in ('train', 'eval', 'warm') for field in ('sequence', 'hidden', 'cell', 'prediction')
    if (mode, field) != ('warm', 'prediction')
}
_TRAINING = {
    'mean': 'sample', 'scale': 'sample', 'first_x': 'normalized', 'first_target': 'normalized',
    'first_prediction': 'tensor', 'batch_losses': 'loss', 'input_gradient': 'gradient',
    'gradients': 'gradient', 'updated_weights': 'tensor', 'epoch_weights': 'tensor',
    'validation_prediction': 'sample', 'validation_mae': 'metric', 'validation_rmse': 'metric',
    'selected_epoch': 'exact', 'test_prediction': 'sample', 'test_mae': 'metric',
    'test_rmse': 'metric', 'reloaded_prediction': 'sample', 'incompatible_checkpoint': 'exact',
}
_DISPATCH = {'restored_output': 'tensor', 'classes': 'exact', 'opposite_mask_prediction': 'tensor'}
OUTPUTS = {
    _FORECAST: {**_AXIS, **_RECURRENT, **_TRAINING, **_DISPATCH},
    _LINEAR: {**_AXIS, **_TRAINING, **_DISPATCH},
    _VANILLA: {**_AXIS, **_RECURRENT, **_TRAINING},
    _GRU: {**_AXIS, **_TRAINING, **{k: v for k, v in _RECURRENT.items() if not k.endswith('_cell')}},
}
_BASE_TASKS = {
    'axis': 'short_term_forecast',
    **{f'train_{seed}': 'short_term_forecast' for seed in _SEEDS},
    **{task: task for task in _OTHER_TASKS},
}
TASKS = {
    _FORECAST: dict(_BASE_TASKS, layer='short_term_forecast', stacked='short_term_forecast'),
    _LINEAR: dict(_BASE_TASKS),
}


def _config(key, layers=2):
    if key in (_FORECAST, _LINEAR):
        config = dict(task_name='short_term_forecast', seq_len=5, pred_len=2, enc_in=3)
        if key == _FORECAST:
            config.update(e_layers=layers, dropout=0.25)
    else:
        config = dict(in_channels=3, hidden_size=4, output_size=1, num_layers=layers, dropout_rate=0.25)
        if key == _GRU:
            config['bidirectional'] = False
    return config


def _build(name, config, seed):
    import torch
    from industrytslib.models.time_series import build_time_series_model

    torch.random.default_generator.manual_seed(seed)
    return build_time_series_model(name, config)


def _forward(model, config, x, mask=None):
    if 'task_name' in config:
        return model(x, None, None, None, mask=mask)
    return model(x)


def _weights(model):
    return {name: value.tolist() for name, value in model.state_dict().items()}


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
    name = 'LSTM' if key == _VANILLA else canonical
    entry = ModelRegistry.get_entry(name)
    metadata = entry.metadata
    resolved = f'time_series:{metadata.category.value}:{metadata.name}'
    if resolved != key or entry is not ModelRegistry.get_entry(canonical):
        raise ValueError(f'{name} 的注册目标不符：{resolved}')
    config = _config(key)
    model = _build(name, config, _SEED).eval()
    with torch.no_grad():
        # 均值初始化会掩盖时间列颠倒；保留默认初始化用于训练分支。
        if key == _LINEAR:
            model.Linear.weight.uniform_(-0.3, 0.3)
        prediction = _forward(model, config, x)
        singles = torch.cat([_forward(model, config, window) for window in x.split(1)])
        permuted = _forward(model, config, x[:, :, _PERMUTATION])
        time_permuted = _forward(model, config, x[:, _TIME_PERMUTATION])
        torch.testing.assert_close(singles, prediction)
        wrong = 'forecasting' if category == 'soft_sensor' else 'soft_sensor'
        # 4.0.1 工厂按名字而非类别构造；记录真实误调，另用注册类别判定消费端许可。
        wrong_config = dict(config, task_name='short_term_forecast' if wrong == 'forecasting' else wrong)
        invalid = _build(name, wrong_config, _SEED)
        error = _rejection(lambda: invalid(x, None, None, None), TypeError if wrong == 'forecasting' else ValueError)
        bad_width = x[:, :, :-1] if wrong == 'forecasting' else x[:, :-1]
        width_error = _rejection(lambda: _forward(model, config, bad_width), RuntimeError)
    return {
        'inputs': {'name': name, 'config': config, 'seed': _SEED, 'weights': _weights(model),
                   'x': x.tolist(), 'permutation': _PERMUTATION, 'wrong_category': wrong,
                   'time_permutation': _TIME_PERMUTATION, 'wrong_config': wrong_config,
                   'bad_width_input': bad_width.tolist()},
        'outputs': {'resolved_id': resolved, 'implementation': type(model).__name__,
                    'wrong_task_allowed': metadata.category.value == wrong, 'wrong_call_error': error,
                    'width_error': width_error, 'prediction': prediction.tolist(),
                    'single_predictions': singles.tolist(), 'permuted_prediction': permuted.tolist(),
                    'time_permuted_prediction': time_permuted.tolist()},
    }


def _training_forward(model, config, x):
    """只旁观 CPU 的实际抽样，在后续原地缩放前保存布尔掩码，统一写作 B,S,H。"""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func is torch.ops.aten.bernoulli_.float:
                draws.append(result.bool())
            return result

    draws = []
    with Observe():
        prediction = _forward(model.train(), config, x)
    sites = []
    if config.get('e_layers', config.get('num_layers', 1)) > 1:
        sites.append('interlayer')
    if 'bidirectional' in config:
        sites.append('readout')
    return prediction, {
        site: (draw.transpose(0, 1) if site == 'interlayer' else draw).tolist()
        for site, draw in zip(sites, draws, strict=True)
    }


def _trace(mode, result):
    sequence, state = result
    values = {f'{mode}_sequence': sequence.tolist()}
    if isinstance(state, tuple):
        state, cell = state
        values[f'{mode}_cell'] = cell.tolist()
    values[f'{mode}_hidden'] = state.tolist()
    return values


def _states(key, x, branch):
    import torch

    name = key.split(':')[-1]
    config = _config(key, 1 if branch == 'layer' else 2)
    if branch == 'bidirectional':
        config['bidirectional'] = True
    model = _build(name, config, _SEED).eval()
    core = model.gru if key == _GRU else model.lstm
    shape = (core.num_layers * (2 if core.bidirectional else 1), len(x), core.hidden_size)
    hidden = torch.linspace(-0.4, 0.3, steps=shape[0] * shape[1] * shape[2]).reshape(shape)
    warm = {'hidden': hidden}
    if key != _GRU:
        warm['cell'] = 0.2 - hidden
    initial = {name: torch.zeros_like(value) for name, value in warm.items()}
    sequence = x.transpose(1, 2) if key == _FORECAST else x
    observations = {}

    def observe(module, args, result):
        torch.testing.assert_close(args[0], sequence, rtol=0, atol=0)
        if key == _GRU:
            torch.testing.assert_close(args[1], initial['hidden'], rtol=0, atol=0)
        observations['train' if module.training else 'eval'] = result

    # 真实模型从零开始；额外非零初态仅传入同一实例的底层循环模块。
    with torch.no_grad():
        with core.register_forward_hook(observe):
            evaluated = _forward(model, config, x)
            trained, masks = _training_forward(model, config, x)
        core.eval()
        zero_result = core(sequence, initial['hidden'] if key == _GRU else tuple(initial.values()))
        torch.testing.assert_close(zero_result, observations['eval'], rtol=0, atol=0)
        observations['warm'] = core(sequence, hidden if key == _GRU else tuple(warm.values()))
    outputs = {'eval_prediction': evaluated.tolist(), 'train_prediction': trained.tolist()}
    for mode, result in observations.items():
        outputs.update(_trace(mode, result))
    return {
        'inputs': {'name': name, 'config': config, 'seed': _SEED, 'weights': _weights(model),
                   'x': x.tolist(), 'gate_order': 'rzn' if key == _GRU else 'ifgo',
                   'initial_state': {k: v.tolist() for k, v in initial.items()},
                   'warm_state': {k: v.tolist() for k, v in warm.items()}, 'dropout_masks': masks},
        'outputs': outputs,
    }


def _checkpoint(model):
    """按两种训练器的 checkpoint.pth 约定存取裸 state_dict，不序列化模型对象。"""
    import torch

    with BytesIO() as checkpoint:
        torch.save(model.state_dict(), checkpoint)
        checkpoint.seek(0)
        return torch.load(checkpoint, map_location='cpu', weights_only=True)


def _dispatch(key, task, x):
    """核对预测骨干的其他公开分派，不将重构曲线当成已判定的异常事件。"""
    import torch

    name = key.split(':')[-1]
    config = dict(_config(key), task_name=task)
    if task == 'classification':
        config['num_class'] = 5
    model = _build(name, config, _SEED).eval()
    inputs = {'name': name, 'config': config, 'seed': _SEED, 'x': x.tolist(), 'mask': None}
    mask = None
    with torch.no_grad():
        if key == _LINEAR:
            model.Linear.weight.uniform_(-0.3, 0.3)
        else:
            core = model.lstm
            zeros = torch.zeros(core.num_layers, len(x), core.hidden_size).tolist()
            inputs['initial_state'] = {'hidden': zeros, 'cell': zeros}
        inputs['weights'] = _weights(model)
        if task == 'imputation':
            # 同一源时刻在三个滞后通道出现，必须一起遮蔽。
            mask = torch.ones_like(x, dtype=torch.bool)
            mask[:, [1, 2, 3], [2, 1, 0]] = False
            inputs['mask'] = mask.tolist()
            x = x.masked_fill(~mask, 0)
        prediction = _forward(model, config, x, mask)
        outputs = {'prediction': prediction.tolist()}
        if task == 'classification':
            outputs['classes'] = prediction.argmax(1).tolist()
        if task == 'imputation':
            outputs['opposite_mask_prediction'] = _forward(model, config, x, ~mask).tolist()
        restored = _build(name, config, _SEED).eval()
        restored.load_state_dict(_checkpoint(model), strict=True)
        replay = _forward(restored, config, x, mask)
        torch.testing.assert_close(prediction, replay, rtol=0, atol=0)
        outputs['restored_output'] = replay.tolist()
    return {'inputs': inputs, 'outputs': outputs}


def _evaluate(model, config, windows, starts, values, mean, scale):
    import torch

    with torch.no_grad():
        y = _forward(model.eval(), config, windows[starts[0] - 7:starts[-1] - 6])
    # 预测模型保留全通道、多步损失；跨模型指标只评同一时刻的当前通道。
    current = y[:, 0, -1] if 'task_name' in config else y[:, 0]
    prediction = [value * scale + mean for value in current.tolist()]
    errors = [value - values[t] for value, t in zip(prediction, starts, strict=True)]
    return prediction, fmean(map(abs, errors)), sqrt(fmean(e * e for e in errors))


def _training(key, seed, windows, channels, values, mean, scale):
    import torch

    name = key.split(':')[-1]
    config = _config(key)
    model = _build(name, config, seed)
    forecasting = key in (_FORECAST, _LINEAR)
    inputs = {
        'name': name, 'config': config, 'seed': seed, 'weights': _weights(model),
        'values': values, 'lags': [2, 1, 0], 'history_length': 5, 'split': [0, 48, 56, 64],
        'target_starts': _STARTS, 'normalization': 'train_population_zscore',
        'loss': 'mse_mean', 'optimizer': {'name': 'SGD', 'lr': _LR},
        'epochs': _EPOCHS, 'batch_size': _BATCH, 'dropout_masks': [],
        'selection': 'first_min_validation_rmse', 'metric_horizon': 1,
        'metric_channel': -1, 'checkpoint_format': 'torch_state_dict',
    }
    if key != _LINEAR:
        core = model.gru if key == _GRU else model.lstm
        zeros = torch.zeros(core.num_layers, _BATCH, core.hidden_size).tolist()
        inputs['initial_state'] = {'hidden': zeros} if key == _GRU else {'hidden': zeros, 'cell': zeros}
    out = {
        'mean': mean, 'scale': scale, 'batch_losses': [], 'epoch_weights': [],
        'validation_prediction': [], 'validation_mae': [], 'validation_rmse': [],
    }
    optimizer = torch.optim.SGD(model.parameters(), lr=_LR, foreach=False)
    # channels[j] 对应原序列第 j+2 点；windows[j] 最后可见第 j+6 点。
    targets = channels.unfold(0, 2, 1).transpose(1, 2) if forecasting else channels[:, -1:]
    for epoch in range(1, _EPOCHS + 1):
        for start in _STARTS['train'][::_BATCH]:
            x = windows[start - 7:start - 7 + _BATCH]
            target = targets[start - 2:start - 2 + _BATCH]
            first = not out['batch_losses']
            optimizer.zero_grad(set_to_none=True)
            prediction, masks = _training_forward(model, config, x.requires_grad_(first))
            inputs['dropout_masks'].append(masks)
            loss = torch.nn.functional.mse_loss(prediction, target)
            if not loss.isfinite():
                raise ValueError(f'{key} 训练损失非有限')
            loss.backward()
            out['batch_losses'].append(loss.item())
            if first:
                out.update(first_x=x.tolist(), first_target=target.tolist(), first_prediction=prediction.tolist(),
                           input_gradient=x.grad.tolist(),
                           gradients={name: p.grad.tolist() for name, p in model.named_parameters()})
            optimizer.step()
            if first:
                out['updated_weights'] = _weights(model)
        out['epoch_weights'].append(_weights(model))
        prediction, mae, rmse = _evaluate(model, config, windows, _STARTS['validation'], values, mean, scale)
        if epoch == 1 or rmse < min(out['validation_rmse']):
            best = deepcopy(model)
            out['selected_epoch'] = epoch
        out['validation_prediction'].append(prediction)
        out['validation_mae'].append(mae)
        out['validation_rmse'].append(rmse)

    test = _evaluate(best, config, windows, _STARTS['test'], values, mean, scale)
    out['test_prediction'], out['test_mae'], out['test_rmse'] = test
    state = _checkpoint(best)
    restored = _build(name, config, seed)
    restored.load_state_dict(state, strict=True)
    replay = _evaluate(restored, config, windows, _STARTS['test'], values, mean, scale)
    if replay != test:
        raise ValueError(f'{key} 严格重载未复现留出集')
    out['reloaded_prediction'] = replay[0]
    inputs['missing_key'] = next(iter(state))
    del state[inputs['missing_key']]
    out['incompatible_checkpoint'] = _rejection(lambda: restored.load_state_dict(state, strict=True), RuntimeError)
    return {'inputs': inputs, 'outputs': out}


def generate(values: list[float]) -> dict[str, dict]:
    import torch

    if torch.get_default_dtype() != torch.float32:
        raise ValueError('4.0.1 循环参考要求默认精度为 float32')
    mean, scale = fmean(values[:48]), pstdev(values[:48])
    if not scale:
        raise ValueError('训练段没有可用的标准差')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        series = torch.tensor([(value - mean) / scale for value in values], dtype=torch.float32)
        if series.shape != (64,) or not series.isfinite().all():
            raise ValueError('需要连续 64 分钟的有限单通道值')
        # 每行以最近三次测点作三个通道，不含监督时刻。
        channels = series.unfold(0, 3, 1)
        windows = channels.unfold(0, 5, 1).transpose(1, 2)
        x = windows[:2]
        result = {key: {'axis': _axis(key, x)} for key in OUTPUTS}
        for key in (_FORECAST, _VANILLA, _GRU):
            for branch in ('layer', 'stacked'):
                result[key][branch] = _states(key, x, branch)
        result[_GRU]['bidirectional'] = _states(_GRU, x, 'bidirectional')
        for key in TASKS:
            for task in _OTHER_TASKS:
                result[key][task] = _dispatch(key, task, x)
        for key, branches in result.items():
            for seed in _SEEDS:
                branches[f'train_{seed}'] = _training(key, seed, windows, channels, values, mean, scale)
            for case in branches.values():
                case['inputs'].update(device='cpu', dtype='float32')
        return result
