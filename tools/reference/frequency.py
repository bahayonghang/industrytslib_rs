"""4.0.1 小波、频率与共享邻接预测模型（#23）的 CPU 参考采集。"""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
from io import BytesIO
from math import sqrt
from statistics import fmean, pstdev


_FREQMOE = 'time_series:forecasting:FreqMoE'
_WAVEFORM = 'time_series:forecasting:WaveForM'
_WAVEFORM_SHARED = 'time_series:forecasting:WaveForMSharedAdjacency'
_WAVEMOE = 'time_series:forecasting:WaveMOE'
_MTWAVEMOE = 'time_series:forecasting:MTWaveMOE'
_WPMIXER = 'time_series:forecasting:WPMixer'

_SEED = 401
_SEEDS = (401, 402, 403)
_EPOCHS = 2
_BATCH = 8
_LR = 1e-3
_MASK64 = (1 << 64) - 1
_FNV_OFFSET = 14695981039346656037
_FNV_PRIME = 1099511628211

INIT_SPEC = {
    'scheme': 'fnv1a64_splitmix64_f32_v1',
    'fnv_offset': _FNV_OFFSET,
    'fnv_prime': _FNV_PRIME,
    'norm_weight_center': 1.0,
    'norm_weight_scale': 0.05,
    'norm_bias_center': 0.0,
    'norm_bias_scale': 0.02,
    'band_boundaries_center': 0.0,
    'band_boundaries_scale': 1.2,
    'weight_center': 0.0,
    'weight_scale': 0.12,
    'bias_center': 0.0,
    'bias_scale': 0.04,
}

_TRAIN_OUTPUTS = {
    'mean': 'sample',
    'scale': 'sample',
    'initial_weights_sha256': 'exact',
    'batch_losses': 'loss',
    'first_pred': 'tensor',
    'input_gradient': 'gradient',
    'first_grad_l2': 'gradient',
    'first_updated_l2': 'tensor',
    'key_updated_weights': 'tensor',
    'selected_epoch': 'exact',
    'val_maes': 'metric',
    'val_rmses': 'metric',
    'test_pred': 'sample',
    'test_mae': 'metric',
    'test_rmse': 'metric',
    'reloaded_test_pred': 'sample',
    'missing_key_error': 'exact',
}

OUTPUTS = {
    _FREQMOE: {
        **_TRAIN_OUTPUTS,
        'output': 'tensor',
        'decomp_output': 'tensor',
        'bound': 'tensor',
        'weight': 'tensor',
        'band_indices': 'exact',
        'impulse_output': 'tensor',
        'const_output': 'tensor',
        'odd_sum_error': 'exact',
        'backward_reachable': 'exact',
    },
    _WAVEFORM: {
        **_TRAIN_OUTPUTS,
        'dwt_shapes': 'exact',
        'out_dims': 'exact',
        'adj_matrix': 'tensor',
        'adj_build_calls': 'exact',
        'mixprop_forward_out': 'tensor',
        'mixprop_transpose_out': 'tensor',
        'output': 'tensor',
        'impulse_output': 'tensor',
        'const_output': 'tensor',
        'backward_reachable': 'exact',
    },
    _WAVEFORM_SHARED: {
        **_TRAIN_OUTPUTS,
        'alias_resolved': 'exact',
        'dwt_shapes': 'exact',
        'out_dims': 'exact',
        'adj_matrix': 'tensor',
        'adj_build_calls': 'exact',
        'max_diff_vs_waveform': 'tensor',
        'permuted_adj': 'tensor',
        'permuted_output': 'tensor',
        'output': 'tensor',
        'impulse_output': 'tensor',
        'const_output': 'tensor',
        'backward_reachable': 'exact',
    },
    _WAVEMOE: {
        **_TRAIN_OUTPUTS,
        'output_single': 'tensor',
        'main_part': 'tensor',
        'extra_out': 'tensor',
        'moe_invoked': 'exact',
        'aux_in_forward_loss': 'exact',
        'balance_loss': 'loss',
        'router_z_loss': 'loss',
        'total_aux_loss': 'loss',
        'eval_balance_loss': 'loss',
        'eval_router_z_loss': 'loss',
        'eval_total_aux_loss': 'loss',
        'train_out': 'tensor',
        'eval_out': 'tensor',
        'overflow_counts': 'exact',
        'overflow_dropped': 'exact',
        'tie_out': 'tensor',
        'loss_without_aux': 'loss',
        'loss_with_aux': 'loss',
        'impulse_output': 'tensor',
        'const_output': 'tensor',
        'backward_reachable': 'exact',
    },
    _MTWAVEMOE: {
        **_TRAIN_OUTPUTS,
        'output_single': 'tensor',
        'main_part': 'tensor',
        'extra_out': 'tensor',
        'main_part_no_revin': 'tensor',
        'extra_out_no_revin': 'tensor',
        'dwt_shapes': 'exact',
        'moe_invoked': 'exact',
        'aux_in_forward_loss': 'exact',
        'wavemoe_extra_col_error': 'exact',
        'balance_loss': 'loss',
        'router_z_loss': 'loss',
        'total_aux_loss': 'loss',
        'loss_without_aux': 'loss',
        'loss_with_aux': 'loss',
        'impulse_output': 'tensor',
        'const_output': 'tensor',
        'backward_reachable': 'exact',
    },
    _WPMIXER: {
        **_TRAIN_OUTPUTS,
        'input_backward': 'exact',
        'input_w_dim': 'exact',
        'pred_w_dim': 'exact',
        'patch_nums': 'exact',
        'output': 'tensor',
        'short_term_output': 'tensor',
        'no_decomp_output': 'tensor',
        'no_decomp_in_w_dim': 'exact',
        'no_decomp_pred_w_dim': 'exact',
        'haar_l1_output': 'tensor',
        'haar_l1_in_w_dim': 'exact',
        'haar_l1_pred_w_dim': 'exact',
        'updated_f32_buffers': 'tensor',
        'updated_i64_buffers': 'exact',
        'impulse_output': 'tensor',
        'const_output': 'tensor',
        'imputation_error': 'exact',
        'anomaly_error': 'exact',
        'classification_error': 'exact',
        'unknown_task_error': 'exact',
        'backward_reachable': 'exact',
    },
}

TASKS = {
    _FREQMOE: {
        'contract': 'long_term_forecast',
        'reconstruct_and_bands': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _WAVEFORM: {
        'contract': 'long_term_forecast',
        'zero_growth': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _WAVEFORM_SHARED: {
        'contract': 'long_term_forecast',
        'zero_growth': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _WAVEMOE: {
        'contract': 'long_term_forecast',
        'moe_primitive': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _MTWAVEMOE: {
        'contract': 'long_term_forecast',
        'tasks_and_subbands': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _WPMIXER: {
        'contract': 'long_term_forecast',
        'no_decomp_and_levels': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
}


def _fnv1a64(seed: int, key: str) -> int:
    h = _FNV_OFFSET
    for b in int(seed).to_bytes(8, 'little', signed=False) + key.encode('utf-8'):
        h = ((h ^ b) * _FNV_PRIME) & _MASK64
    return h


def _splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = z ^ (z >> 31)
    return state, z


def _gen_f32_array(seed: int, key: str, shape: tuple[int, ...], center: float, scale: float):
    import numpy as np

    total = 1
    for d in shape:
        total *= d
    state = _fnv1a64(seed, key)
    out = np.empty(total, dtype=np.float32)
    c = np.float32(center)
    s = np.float32(scale)
    inv = np.float32(1.0 / 8388608.0)
    one = np.float32(1.0)
    for i in range(total):
        state, z = _splitmix64_next(state)
        u = np.float32(np.float32(z >> 40) * inv - one)
        out[i] = np.float32(s * u + c)
    return out.reshape(shape)


def _param_center_scale(key: str, ndim: int, is_complex: bool) -> tuple[float, float]:
    if key == 'moe.band_boundaries':
        return INIT_SPEC['band_boundaries_center'], INIT_SPEC['band_boundaries_scale']
    if (key.endswith('affine_weight') or key.endswith('.gamma') or key.endswith('.mult_bias')
            or key.endswith('_normalization._weight') or ('norm' in key and key.endswith('.weight'))):
        return INIT_SPEC['norm_weight_center'], INIT_SPEC['norm_weight_scale']
    if (key.endswith('affine_bias') or key.endswith('_normalization._bias')
            or ('norm' in key and key.endswith('.bias'))):
        return INIT_SPEC['norm_bias_center'], INIT_SPEC['norm_bias_scale']
    if is_complex:
        if key.endswith('.bias'):
            return INIT_SPEC['bias_center'], INIT_SPEC['bias_scale']
        return INIT_SPEC['weight_center'], INIT_SPEC['weight_scale']
    if ndim == 1:
        return INIT_SPEC['bias_center'], INIT_SPEC['bias_scale']
    return INIT_SPEC['weight_center'], INIT_SPEC['weight_scale']


def _init_model_deterministic(model, seed: int) -> None:
    import torch

    with torch.no_grad():
        for key, param in model.named_parameters():
            shape = tuple(param.shape)
            is_c = param.is_complex()
            center, scale = _param_center_scale(key, param.ndim, is_c)
            if is_c:
                re = torch.from_numpy(_gen_f32_array(seed, f'{key}.real', shape, center, scale))
                im = torch.from_numpy(_gen_f32_array(seed, f'{key}.imag', shape, center, scale))
                param.copy_(torch.complex(re, im))
            else:
                arr = _gen_f32_array(seed, key, shape, center, scale)
                param.copy_(torch.from_numpy(arr))
        for key, buf in model.named_buffers():
            if key.endswith('num_batches_tracked'):
                buf.zero_()
            elif key.endswith('running_mean'):
                buf.zero_()
            elif key.endswith('running_var'):
                buf.fill_(1.0)


def _weights_sha256(model) -> str:
    import numpy as np

    h = hashlib.sha256()
    for key, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if param.is_complex():
            for suffix, part in (('real', param.real), ('imag', param.imag)):
                h.update(f'{key}.{suffix}\0'.encode('utf-8'))
                arr = np.ascontiguousarray(part.detach().cpu().numpy(), dtype='<f4')
                h.update(arr.tobytes())
        else:
            h.update(f'{key}\0'.encode('utf-8'))
            arr = np.ascontiguousarray(param.detach().cpu().numpy(), dtype='<f4')
            h.update(arr.tobytes())
    return h.hexdigest()


def _grad_l2_map(model) -> dict[str, float]:
    out = {}
    for key, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if param.grad is None:
            if param.is_complex():
                out[f'{key}.real'] = 0.0
                out[f'{key}.imag'] = 0.0
            else:
                out[key] = 0.0
            continue
        if param.is_complex():
            out[f'{key}.real'] = float(param.grad.real.detach().double().norm().item())
            out[f'{key}.imag'] = float(param.grad.imag.detach().double().norm().item())
        else:
            out[key] = float(param.grad.detach().double().norm().item())
    return out


def _param_l2_map(model) -> dict[str, float]:
    out = {}
    for key, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if param.is_complex():
            out[f'{key}.real'] = float(param.real.detach().double().norm().item())
            out[f'{key}.imag'] = float(param.imag.detach().double().norm().item())
        else:
            out[key] = float(param.detach().double().norm().item())
    return out


def _key_weights(name: str, model) -> dict[str, object]:
    want = {
        _FREQMOE: (
            'moe.band_boundaries',
            'moe.gating_network.2.weight',
            'blocks.0.freq_upsampler.weight',
            'blocks.0.freq_upsampler.bias',
        ),
        _WAVEFORM: (
            '_graph_constructor._embedding1.weight',
            'projection.weight',
            'projection.bias',
        ),
        _WAVEFORM_SHARED: (
            '_graph_constructor._embedding1.weight',
            'projection.weight',
            'projection.bias',
        ),
        _WAVEMOE: (
            'revin_layer.affine_weight',
            'revin_layer.affine_bias',
            'moe.gate.to_gates.weight',
            'output_proj.weight',
            'output_proj.bias',
        ),
        _MTWAVEMOE: (
            'revin_layer.affine_weight',
            'revin_layer.affine_bias',
            'moe.gate.to_gates.weight',
            'output_proj.weight',
            'output_proj.bias',
        ),
        _WPMIXER: (
            'wpmixerCore.resolutionBranch.0.patch_embedding_layer.weight',
            'wpmixerCore.resolutionBranch.0.patch_embedding_layer.bias',
            'wpmixerCore.resolutionBranch.0.head.1.weight',
        ),
    }[name]
    out = {}
    params = dict(model.named_parameters())
    for k in want:
        p = params[k].detach().cpu()
        if p.is_complex():
            out[f'{k}.real'] = p.real.tolist()
            out[f'{k}.imag'] = p.imag.tolist()
        else:
            out[k] = p.tolist()
    return out


def _routing_probs_list(seed: int, key: str, top_n: int, batch: int, group_size: int) -> list:
    import numpy as np

    arr = _gen_f32_array(seed, key, (top_n, batch, group_size), center=0.5, scale=0.45)
    return np.clip(arr, 0.05, 0.95).astype(np.float32).tolist()


@contextmanager
def _fixed_routing_probs(probs_tensor):
    """在 TopNGating 内用显式 probs 替代 uniform_(0, 1)，退出时恢复。"""
    import industrytslib.models.time_series.layers.st_moe as st_moe

    real_zeros_like = st_moe.torch.zeros_like

    class _FixedUniformTensor:
        def __init__(self, target):
            self._target = target

        def uniform_(self, _low=0.0, _high=1.0):
            return self._target.clone()

    def _patched_zeros_like(tensor, *args, **kwargs):
        if tuple(tensor.shape) == tuple(probs_tensor.shape):
            return _FixedUniformTensor(probs_tensor.to(dtype=tensor.dtype, device=tensor.device))
        return real_zeros_like(tensor, *args, **kwargs)

    st_moe.torch.zeros_like = _patched_zeros_like
    try:
        yield
    finally:
        st_moe.torch.zeros_like = real_zeros_like


def _multichannel(series: list[float], channels: int, seed_offset: float) -> list[list[float]]:
    import math

    rows = []
    for t, v in enumerate(series):
        row = []
        for c in range(channels):
            delta = 0.25 * math.sin(0.37 * (t + 1) + 1.13 * c + seed_offset) + 0.1 * c * math.cos(0.19 * t)
            row.append(float(v + delta))
        rows.append(row)
    return rows


def _make_norm_series(values: list[float], train_end: int):
    train_vals = values[:train_end]
    mean = fmean(train_vals)
    scale = pstdev(train_vals)
    if scale == 0.0:
        raise ValueError('训练段方差为零')
    norm = [(v - mean) / scale for v in values]
    return mean, scale, norm


def _build_windows_from_series(norm: list[float], seq_len: int, pred_len: int, channels: int, seed_offset: float):
    import math

    total = len(norm)
    mc = []
    for t in range(total):
        row = []
        for c in range(channels):
            if c == 0:
                row.append(float(norm[t]))
            else:
                lag = norm[(t - c) % total] if t >= c else norm[0]
                row.append(float(0.75 * lag + 0.25 * math.sin(0.31 * (t + 1) + 0.9 * c + seed_offset)))
        mc.append(row)
    max_start = total - seq_len - pred_len
    xs, ys = [], []
    for s in range(max_start + 1):
        xs.append(mc[s : s + seq_len])
        ys.append(mc[s + seq_len : s + seq_len + pred_len])
    return xs, ys


def _build_model(name: str, config: dict, init_seed: int):
    from types import SimpleNamespace
    from industrytslib.models.time_series import build_time_series_model
    from industrytslib.models.time_series.forecasting.frequency.WPMixer import WPMixer

    if name == _FREQMOE:
        from industrytslib.models.time_series.forecasting.frequency.FreqMoE import FreqMoE

        model = FreqMoE(SimpleNamespace(**config))
    elif name == _WPMIXER:
        args = SimpleNamespace(
            task_name=config['task_name'],
            seq_len=config['seq_len'],
            pred_len=config['pred_len'],
            batch_size=config['batch_size'],
            c_out=config['c_out'],
            d_model=config['d_model'],
            dropout=config['dropout'],
            device='cpu',
            patch_len=config['patch_len'],
            use_amp=False,
        )
        model = WPMixer(
            args,
            tfactor=config['tfactor'],
            dfactor=config['dfactor'],
            wavelet=config['wavelet'],
            level=config['level'],
            stride=config['stride'],
            no_decomposition=config['no_decomposition'],
        )
    else:
        short = name.split(':')[-1]
        model = build_time_series_model(short, config)
    _init_model_deterministic(model, init_seed)
    return model


def _build_input_variants(series: list[float], seq_len: int, width: int, batch: int, seed: int):
    import numpy as np

    mean, scale, norm = _make_norm_series(series, 48)
    _ = (mean, scale)
    x_list = []
    for b in range(batch):
        start = (b * 5 + (seed % 7)) % (len(norm) - seq_len)
        sub = norm[start : start + seq_len]
        x_list.append(_multichannel(sub, width, seed_offset=0.2 * b + (seed % 11) * 0.05))
    x = np.asarray(x_list, dtype=np.float32)

    impulse = np.zeros_like(x)
    impulse[:, seq_len // 2, 0] = 3.0
    if width > 1:
        impulse[:, 0, 1] = -2.0
    const = np.full_like(x, float(0.75 + (norm[0] * 0.1)))
    return x.tolist(), impulse.tolist(), const.tolist()


def _metrics_mae_rmse(pred, target):
    import torch

    diff = pred - target
    mae = float(diff.abs().mean().item())
    rmse = float(torch.sqrt((diff * diff).mean()).item())
    return mae, rmse


def _assert_finite(name: str, tensor) -> None:
    import torch

    if tensor.is_complex():
        ok = bool(torch.isfinite(tensor.real).all() and torch.isfinite(tensor.imag).all())
    else:
        ok = bool(torch.isfinite(tensor).all())
    if not ok:
        raise ValueError(f'{name} 出现非有限数值')


def _assert_no_row_topk_ties(adj, k: int) -> None:
    import numpy as np

    mat = adj.detach().cpu().numpy()
    if int((mat > 0.0).sum()) == 0:
        raise ValueError('GraphConstructor 邻接矩阵无任何正边')
    _ = k
    for r in range(mat.shape[0]):
        pos = np.sort(mat[r][mat[r] > 0.0])[::-1]
        if len(pos) > 0 and float(pos[-1]) < 1e-6:
            raise ValueError(f'第 {r} 行含近零正边：{pos.tolist()}')
        for i in range(len(pos) - 1):
            if abs(float(pos[i] - pos[i + 1])) < 1e-6:
                raise ValueError(f'第 {r} 行正边存在并列平局：{pos.tolist()}')


def _checkpoint_bytes(model) -> bytes:
    import torch

    with BytesIO() as stream:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, stream)
        return stream.getvalue()


def _wpmixer_train_step0_backward(model, x, e0, d0, y, loss_fn):
    import torch

    saved_buffers = {k: v.detach().clone() for k, v in model.named_buffers()}

    def _restore_buffers():
        with torch.no_grad():
            for k, v in model.named_buffers():
                v.copy_(saved_buffers[k])

    def _run():
        model.zero_grad(set_to_none=True)
        x_probe = x.detach().requires_grad_(True)
        out = model(x_probe, e0, d0, d0)
        loss = loss_fn(out, y)
        loss.backward()
        return out, loss, x_probe.grad.detach() if x_probe.grad is not None else None

    try:
        out, loss, ig = _run()
        return 'ok', out, loss, ig
    except RuntimeError as error:
        if 'modified by an inplace operation' not in str(error):
            raise
        _restore_buffers()
        with torch.autograd.graph.allow_mutation_on_saved_tensors():
            out, loss, ig = _run()
        return 'inplace_version', out, loss, ig


def _run_generic_train(
    name: str,
    values: list[float],
    config: dict,
    seed: int,
    *,
    seq_len: int,
    pred_len: int,
    in_width: int,
    c_out: int,
    is_dual: bool = False,
    is_wpmixer: bool = False,
    adam_eps: float = 1e-8,
):
    import torch
    import torch.nn.functional as F

    mean, scale, norm = _make_norm_series(values, 48)
    xs_all, ys_all = _build_windows_from_series(norm, seq_len, pred_len, max(in_width, c_out), seed_offset=0.13)
    # 切分训练/验证/测试起始索引（不重叠预测目标）。
    n_win = len(xs_all)
    val_start = max(1, n_win - 14)
    test_start = max(val_start + 1, n_win - 7)
    train_idx = list(range(0, val_start))
    val_idx = list(range(val_start, test_start))
    test_idx = list(range(test_start, n_win))

    model = _build_model(name, config, seed)
    init_sha = _weights_sha256(model)
    opt = torch.optim.Adam(model.parameters(), lr=_LR, eps=adam_eps)

    def _slice_x(batch_indices):
        return torch.tensor([[row[:in_width] for row in xs_all[i]] for i in batch_indices], dtype=torch.float32)

    def _slice_y(batch_indices):
        return torch.tensor([[row[:c_out] for row in ys_all[i]] for i in batch_indices], dtype=torch.float32)

    def _forward_call(x, step_key: str):
        e0 = torch.empty(x.shape[0], seq_len, 0, dtype=torch.float32)
        d0 = torch.empty(x.shape[0], pred_len, 0, dtype=torch.float32)
        if name == _FREQMOE:
            out, _b, _w = model(x)
            return out
        if name in (_WAVEFORM, _WAVEFORM_SHARED):
            return model(x, e0, d0, d0)
        if name in (_WAVEMOE, _MTWAVEMOE):
            probs = torch.tensor(
                _routing_probs_list(seed, step_key, 2, x.shape[0], pred_len),
                dtype=torch.float32,
            )
            with _fixed_routing_probs(probs):
                return model(x, e0, d0, d0)
        return model(x, e0, d0, d0)

    def _loss_fn(out, y):
        if is_dual:
            main_p, extra_p = out
            return F.mse_loss(main_p, y[:, :, : config['in_channels']]) + F.mse_loss(
                extra_p, y[:, :, config['in_channels'] :]
            )
        return F.mse_loss(out, y)

    batch_losses = []
    first_pred = None
    input_grad = None
    first_grad_l2 = None
    first_updated_l2 = None
    key_updated = None
    val_maes, val_rmses = [], []
    best_rmse = float('inf')
    best_state = None
    selected_epoch = 1
    step = 0
    routing_table = {}
    wpmixer_backward_status = None

    for epoch in range(1, _EPOCHS + 1):
        model.train()
        for off in range(0, len(train_idx), _BATCH):
            chunk = train_idx[off : off + _BATCH]
            step_key = f'{name}.train.{seed}.s{step}'
            x = _slice_x(chunk)
            y = _slice_y(chunk)
            if name in (_WAVEMOE, _MTWAVEMOE):
                routing_table[step_key] = _routing_probs_list(seed, step_key, 2, len(chunk), pred_len)
            opt.zero_grad()
            if is_wpmixer and step == 0:
                e0 = torch.empty(x.shape[0], seq_len, 0, dtype=torch.float32)
                d0 = torch.empty(x.shape[0], pred_len, 0, dtype=torch.float32)
                wpmixer_backward_status, out, loss, ig_t = _wpmixer_train_step0_backward(
                    model, x, e0, d0, y, _loss_fn
                )
                _assert_finite(f'{name}/loss', loss)
                first_pred = out.detach().tolist()
                input_grad = ig_t.tolist() if ig_t is not None else None
                first_grad_l2 = _grad_l2_map(model)
            else:
                if step == 0:
                    x = x.requires_grad_(True)
                out = _forward_call(x, step_key)
                loss = _loss_fn(out, y)
                _assert_finite(f'{name}/loss', loss)
                loss.backward()
                if step == 0:
                    if is_dual:
                        first_pred = [out[0].detach().tolist(), out[1].detach().tolist()]
                    else:
                        first_pred = out.detach().tolist()
                    input_grad = x.grad.detach().tolist() if x.grad is not None else None
                    first_grad_l2 = _grad_l2_map(model)
            opt.step()
            if step == 0:
                first_updated_l2 = _param_l2_map(model)
                key_updated = _key_weights(name, model)
            batch_losses.append(float(loss.detach().item()))
            step += 1

        model.eval()
        vx = _slice_x(val_idx)
        vy = _slice_y(val_idx)
        vkey = f'{name}.val.{seed}.e{epoch}'
        if name in (_WAVEMOE, _MTWAVEMOE):
            routing_table[vkey] = _routing_probs_list(seed, vkey, 2, len(val_idx), pred_len)
        with torch.no_grad():
            vo = _forward_call(vx, vkey)
            vp = torch.cat([vo[0], vo[1]], dim=-1) if is_dual else vo
            v_mae, v_rmse = _metrics_mae_rmse(vp * scale + mean, vy * scale + mean)
        val_maes.append(v_mae)
        val_rmses.append(v_rmse)
        if v_rmse < best_rmse:
            best_rmse = v_rmse
            selected_epoch = epoch
            best_state = deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

    model.load_state_dict(best_state, strict=True)
    model.eval()
    tx = _slice_x(test_idx)
    ty = _slice_y(test_idx)
    tkey = f'{name}.test.{seed}'
    if name in (_WAVEMOE, _MTWAVEMOE):
        routing_table[tkey] = _routing_probs_list(seed, tkey, 2, len(test_idx), pred_len)
    with torch.no_grad():
        to = _forward_call(tx, tkey)
        tp = torch.cat([to[0], to[1]], dim=-1) if is_dual else to
        test_pred_t = tp * scale + mean
        t_mae, t_rmse = _metrics_mae_rmse(test_pred_t, ty * scale + mean)

    blob = _checkpoint_bytes(model)
    reloaded = _build_model(name, config, seed)
    with BytesIO(blob) as stream:
        reloaded.load_state_dict(torch.load(stream, map_location='cpu', weights_only=True), strict=True)
    reloaded.eval()
    with torch.no_grad():
        e0 = torch.empty(tx.shape[0], seq_len, 0, dtype=torch.float32)
        d0 = torch.empty(tx.shape[0], pred_len, 0, dtype=torch.float32)
        if name == _FREQMOE:
            ro, _b, _w = reloaded(tx)
        elif name in (_WAVEMOE, _MTWAVEMOE):
            rp = torch.tensor(routing_table[tkey], dtype=torch.float32)
            with _fixed_routing_probs(rp):
                ro = reloaded(tx, e0, d0, d0)
        else:
            ro = reloaded(tx, e0, d0, d0)
        rp_cat = torch.cat([ro[0], ro[1]], dim=-1) if is_dual else ro
        reloaded_pred = (rp_cat * scale + mean).tolist()

    missing_state = dict(best_state)
    missing_key = next(iter(missing_state))
    del missing_state[missing_key]
    bad_model = _build_model(name, config, seed)
    try:
        bad_model.load_state_dict(missing_state, strict=True)
        missing_err = 'accepted'
    except RuntimeError:
        missing_err = 'missing_key'

    inputs = {
        'config': config,
        'init_spec': INIT_SPEC,
        'init_seed': seed,
        'values': [float(v) for v in values],
        'train_end': 48,
        'seq_len': seq_len,
        'pred_len': pred_len,
        'in_width': in_width,
        'c_out': c_out,
        'train_idx': train_idx,
        'val_idx': val_idx,
        'test_idx': test_idx,
        'epochs': _EPOCHS,
        'batch_size': _BATCH,
        'lr': _LR,
        'adam_eps': adam_eps,
        'optimizer': 'adam',
        'missing_key': missing_key,
    }
    if routing_table:
        inputs['routing_probs'] = routing_table

    outputs = {
        'mean': float(mean),
        'scale': float(scale),
        'initial_weights_sha256': init_sha,
        'batch_losses': batch_losses,
        'first_pred': first_pred,
        'input_gradient': input_grad,
        'first_grad_l2': first_grad_l2,
        'first_updated_l2': first_updated_l2,
        'key_updated_weights': key_updated,
        'selected_epoch': selected_epoch,
        'val_maes': val_maes,
        'val_rmses': val_rmses,
        'test_pred': test_pred_t.tolist(),
        'test_mae': t_mae,
        'test_rmse': t_rmse,
        'reloaded_test_pred': reloaded_pred,
        'missing_key_error': missing_err,
    }
    if is_wpmixer:
        f32_bufs = {}
        i64_bufs = {}
        for k, v in sorted(model.named_buffers(), key=lambda kv: kv[0]):
            if k.endswith('num_batches_tracked'):
                i64_bufs[k] = int(v.item())
            elif k.endswith('running_mean') or k.endswith('running_var'):
                f32_bufs[k] = v.detach().tolist()
        outputs['updated_f32_buffers'] = f32_bufs
        outputs['updated_i64_buffers'] = i64_bufs
        outputs['input_backward'] = wpmixer_backward_status

    return {'inputs': inputs, 'outputs': outputs}


def _freqmoe_branches(series: list[float]) -> dict:
    import torch

    cfg_c = dict(seq_len=9, pred_len=3, enc_in=3, freq_num_blocks=2, expert_num=3, dropout_freq=0.0)
    m = _build_model(_FREQMOE, cfg_c, _SEED).eval()
    x_l, imp_l, cst_l = _build_input_variants(series, 9, 3, 2, _SEED)
    x = torch.tensor(x_l, dtype=torch.float32, requires_grad=True)
    y, bnd, wgt = m(x)
    _assert_finite('FreqMoE/output', y)
    y.sum().backward()
    ig = x.grad.detach()
    total_f = 9 // 2 + 1
    idx = (bnd.detach() * total_f).long()
    idx[-1] = total_f
    with torch.no_grad():
        imp_y, _, _ = m(torch.tensor(imp_l, dtype=torch.float32))
        cst_y, _, _ = m(torch.tensor(cst_l, dtype=torch.float32))
    cfg_odd = dict(cfg_c, pred_len=4)
    try:
        _build_model(_FREQMOE, cfg_odd, _SEED).eval()(torch.tensor(x_l, dtype=torch.float32))
        odd_err = 'accepted'
    except Exception as e:
        odd_err = type(e).__name__

    cfg_r = dict(seq_len=12, pred_len=4, enc_in=3, freq_num_blocks=2, expert_num=4, dropout_freq=0.0)
    mr = _build_model(_FREQMOE, cfg_r, _SEED + 11).eval()
    xr_l, _, _ = _build_input_variants(series, 12, 3, 2, _SEED + 11)
    xr = torch.tensor(xr_l, dtype=torch.float32)
    with torch.no_grad():
        decomp_out, br, wr = mr.moe(xr.permute(0, 2, 1))
        out_r, _, _ = mr(xr)
    idx_r = (br.detach() * (12 // 2 + 1)).long()
    idx_r[-1] = 12 // 2 + 1

    out = {
        'contract': {
            'inputs': {
                'config': cfg_c,
                'odd_sum_config': cfg_odd,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x_enc': x_l,
                'x_impulse': imp_l,
                'x_const': cst_l,
            },
            'outputs': {
                'initial_weights_sha256': _weights_sha256(m),
                'output': y.detach().tolist(),
                'bound': bnd.detach().tolist(),
                'weight': wgt.detach().tolist(),
                'band_indices': idx.tolist(),
                'impulse_output': imp_y.tolist(),
                'const_output': cst_y.tolist(),
                'odd_sum_error': odd_err,
                'input_gradient': ig.tolist(),
                'backward_reachable': bool(torch.isfinite(ig).all() and ig.abs().max().item() > 0.0),
            },
        },
        'reconstruct_and_bands': {
            'inputs': {
                'config': cfg_r,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED + 11,
                'x_enc': xr_l,
            },
            'outputs': {
                'initial_weights_sha256': _weights_sha256(mr),
                'decomp_output': decomp_out.permute(0, 2, 1).tolist(),
                'bound': br.tolist(),
                'weight': wr.tolist(),
                'band_indices': idx_r.tolist(),
                'output': out_r.tolist(),
            },
        },
    }
    for s in _SEEDS:
        out[f'train_{s}'] = _run_generic_train(
            _FREQMOE, series, cfg_c, s, seq_len=9, pred_len=3, in_width=3, c_out=3, adam_eps=1e-5
        )
    return out


def _waveform_branches(series: list[float]) -> tuple[dict, dict]:
    import torch
    from industrytslib.models.time_series import build_time_series_model
    from industrytslib.models.time_series.forecasting import _REGISTRY_ALIASES

    cfg_c = dict(
        seq_len=15, pred_len=5, n_points=4, dropout=0.0, c_out=3,
        wavelet_j=2, wavelet='db2', subgraph_size=2, node_dim=4, n_gnn_layer=1,
    )
    m = _build_model(_WAVEFORM, cfg_c, _SEED).eval()
    ms = _build_model(_WAVEFORM_SHARED, cfg_c, _SEED).eval()
    ms.load_state_dict(m.state_dict(), strict=True)

    calls = [0]
    orig_gc = m._graph_constructor.forward

    def _cnt(*args, **kwargs):
        calls[0] += 1
        return orig_gc(*args, **kwargs)

    m._graph_constructor.forward = _cnt

    calls_s = [0]
    orig_gcs = ms._graph_constructor.forward

    def _cnt_s(*args, **kwargs):
        calls_s[0] += 1
        return orig_gcs(*args, **kwargs)

    ms._graph_constructor.forward = _cnt_s

    x_l, imp_l, cst_l = _build_input_variants(series, 15, 4, 2, _SEED)
    x = torch.tensor(x_l, dtype=torch.float32, requires_grad=True)
    e0 = torch.empty(2, 15, 0, dtype=torch.float32)
    d0 = torch.empty(2, 5, 0, dtype=torch.float32)
    y = m(x, e0, d0, d0)
    _assert_finite('WaveForM/output', y)
    y.sum().backward()
    ig = x.grad.detach()

    xs = torch.tensor(x_l, dtype=torch.float32, requires_grad=True)
    ys = ms(xs, e0, d0, d0)
    ys.sum().backward()
    igs = xs.grad.detach()

    with torch.no_grad():
        m._graph_constructor.forward = orig_gc
        ms._graph_constructor.forward = orig_gcs
        adj = m._graph_constructor(torch.arange(4))
        _assert_no_row_topk_ties(adj, cfg_c['subgraph_size'])
        yl, yhs = m.dwt(x.detach().permute(0, 2, 1))
        dwt_shapes = [list(yl.shape)] + [list(h.shape) for h in yhs]
        imp_y = m(torch.tensor(imp_l, dtype=torch.float32), e0, d0, d0)
        cst_y = m(torch.tensor(cst_l, dtype=torch.float32), e0, d0, d0)
        imp_ys = ms(torch.tensor(imp_l, dtype=torch.float32), e0, d0, d0)
        cst_ys = ms(torch.tensor(cst_l, dtype=torch.float32), e0, d0, d0)

        # 手算非对称邻接矩阵验证 MixProp 传播方向与 (A+I)/D 归一化。
        hand_adj = torch.tensor([
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.5],
            [0.2, 0.0, 0.0, 0.0],
            [0.0, 0.4, 0.6, 0.0],
        ], dtype=torch.float32)
        mix_in = _gen_f32_array(_SEED + 99, 'mixprop_x', (2, 32, 4, 3), 0.0, 0.5)
        mp = m.nets[0]._gp_layers[0]._mixprop_conv1
        mix_xt = torch.from_numpy(mix_in)
        mix_fwd = mp(mix_xt, hand_adj)
        mix_trn = mp(mix_xt, hand_adj.transpose(1, 0))

        # 节点重排验证 WaveForMSharedAdjacency。
        perm_idx = [2, 0, 3, 1]
        pi = torch.tensor(perm_idx, dtype=torch.long)
        perm_adj = ms._graph_constructor(pi)
        x_perm = x.detach()[:, :, pi]
        perm_out = ms(x_perm, e0, d0, d0)

    cfg_z = dict(
        seq_len=18, pred_len=2, n_points=4, dropout=0.0, c_out=4,
        wavelet_j=3, wavelet='haar', subgraph_size=2, node_dim=4, n_gnn_layer=1,
    )
    mz = _build_model(_WAVEFORM, cfg_z, _SEED + 23).eval()
    mzs = _build_model(_WAVEFORM_SHARED, cfg_z, _SEED + 23).eval()
    mzs.load_state_dict(mz.state_dict(), strict=True)
    cz_s = [0]
    og_zs = mzs._graph_constructor.forward
    mzs._graph_constructor.forward = lambda *a, **k: (cz_s.__setitem__(0, cz_s[0] + 1) or og_zs(*a, **k))
    xz_l, _, _ = _build_input_variants(series, 18, 4, 2, _SEED + 23)
    xz = torch.tensor(xz_l, dtype=torch.float32, requires_grad=True)
    ez = torch.empty(2, 18, 0, dtype=torch.float32)
    dz = torch.empty(2, 2, 0, dtype=torch.float32)
    grad_weights = [1.0, -1.0]
    tw = torch.tensor(grad_weights, dtype=torch.float32).view(1, 2, 1)
    yz = mz(xz, ez, dz, dz)
    (yz * tw).sum().backward()
    igz = xz.grad.detach()
    with torch.no_grad():
        yzs = mzs(xz.detach(), ez, dz, dz)

    cfg_t = dict(cfg_c, wavelet_j=1)
    wf_out = {
        'contract': {
            'inputs': {
                'config': cfg_c,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x_enc': x_l,
                'x_impulse': imp_l,
                'x_const': cst_l,
                'hand_adj': hand_adj.tolist(),
                'mixprop_x': mix_in.tolist(),
            },
            'outputs': {
                'initial_weights_sha256': _weights_sha256(m),
                'dwt_shapes': dwt_shapes,
                'out_dims': [n._out_dim for n in m.nets],
                'adj_matrix': adj.tolist(),
                'adj_build_calls': calls[0],
                'mixprop_forward_out': mix_fwd.tolist(),
                'mixprop_transpose_out': mix_trn.tolist(),
                'output': y.detach().tolist(),
                'impulse_output': imp_y.tolist(),
                'const_output': cst_y.tolist(),
                'input_gradient': ig.tolist(),
                'backward_reachable': bool(torch.isfinite(ig).all() and ig.abs().max().item() > 0.0),
            },
        },
        'zero_growth': {
            'inputs': {
                'config': cfg_z,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED + 23,
                'x_enc': xz_l,
                'grad_weights': grad_weights,
            },
            'outputs': {
                'initial_weights_sha256': _weights_sha256(mz),
                'out_dims': [n._out_dim for n in mz.nets],
                'output': yz.detach().tolist(),
                'input_gradient': igz.tolist(),
                'backward_reachable': bool(torch.isfinite(igz).all() and igz.abs().max().item() > 0.0),
            },
        },
    }
    wfs_out = {
        'contract': {
            'inputs': {
                'config': cfg_c,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x_enc': x_l,
                'x_impulse': imp_l,
                'x_const': cst_l,
                'perm_idx': perm_idx,
            },
            'outputs': {
                'alias_resolved': (
                    f'time_series:forecasting:{_REGISTRY_ALIASES["WaveForMOptimized"]}'
                    if type(build_time_series_model('WaveForMOptimized', cfg_c)).__name__ == _REGISTRY_ALIASES['WaveForMOptimized']
                    else 'mismatch'
                ),
                'initial_weights_sha256': _weights_sha256(ms),
                'dwt_shapes': dwt_shapes,
                'out_dims': [n._out_dim for n in ms.nets],
                'adj_matrix': adj.tolist(),
                'adj_build_calls': calls_s[0],
                'max_diff_vs_waveform': float((ys.detach() - y.detach()).abs().max().item()),
                'permuted_adj': perm_adj.tolist(),
                'permuted_output': perm_out.tolist(),
                'output': ys.detach().tolist(),
                'impulse_output': imp_ys.tolist(),
                'const_output': cst_ys.tolist(),
                'input_gradient': igs.tolist(),
                'backward_reachable': bool(torch.isfinite(igs).all() and igs.abs().max().item() > 0.0),
            },
        },
        'zero_growth': {
            'inputs': {
                'config': cfg_z,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED + 23,
                'x_enc': xz_l,
            },
            'outputs': {
                'initial_weights_sha256': _weights_sha256(mzs),
                'out_dims': [n._out_dim for n in mzs.nets],
                'adj_build_calls': cz_s[0],
                'max_diff_vs_waveform': float((yzs - yz.detach()).abs().max().item()),
                'output': yzs.tolist(),
            },
        },
    }
    for s in _SEEDS:
        wf_out[f'train_{s}'] = _run_generic_train(
            _WAVEFORM, series, cfg_t, s, seq_len=15, pred_len=5, in_width=4, c_out=3
        )
        wfs_out[f'train_{s}'] = _run_generic_train(
            _WAVEFORM_SHARED, series, cfg_t, s, seq_len=15, pred_len=5, in_width=4, c_out=3
        )
    return wf_out, wfs_out


def _wavemoe_branches(series: list[float]) -> tuple[dict, dict]:
    import torch
    import torch.nn.functional as F

    cfg_single = dict(
        seq_len=15, pred_len=5, n_points=4, in_channels=4, c_out=4, dropout=0.0,
        wavelet_j=2, wavelet='db2', subgraph_size=2, node_dim=4, n_gnn_layer=1,
        num_experts=4, gating_top_n=2, use_revin=True,
    )
    cfg_dual = dict(cfg_single, c_out=6)
    cfg_no_revin = dict(cfg_dual, use_revin=False)

    wm_s = _build_model(_WAVEMOE, cfg_single, _SEED).eval()
    wm_d = _build_model(_WAVEMOE, cfg_dual, _SEED).eval()
    mt_s = _build_model(_MTWAVEMOE, cfg_single, _SEED).eval()
    mt_d = _build_model(_MTWAVEMOE, cfg_dual, _SEED).eval()
    mt_d.load_state_dict(wm_d.state_dict(), strict=True)
    mt_nr = _build_model(_MTWAVEMOE, cfg_no_revin, _SEED).eval()

    x4_l, imp4_l, cst4_l = _build_input_variants(series, 15, 4, 2, _SEED)
    x5_l, imp5_l, cst5_l = _build_input_variants(series, 15, 5, 2, _SEED + 5)
    rp_list = _routing_probs_list(_SEED, 'contract.routing', 2, 2, 5)
    rp = torch.tensor(rp_list, dtype=torch.float32)
    e0 = torch.empty(2, 15, 0, dtype=torch.float32)
    d0 = torch.empty(2, 5, 0, dtype=torch.float32)

    x4 = torch.tensor(x4_l, dtype=torch.float32, requires_grad=True)
    with _fixed_routing_probs(rp):
        out_pair = wm_d(x4, e0, d0, d0)
    assert isinstance(out_pair, tuple) and len(out_pair) == 2
    main_w, extra_w = out_pair
    (main_w.sum() + extra_w.sum()).backward()
    ig_wm = x4.grad.detach()
    with torch.no_grad():
        out_wm_s = wm_s(x4.detach(), e0, d0, d0)
        with _fixed_routing_probs(rp):
            imp_wm = list(wm_d(torch.tensor(imp4_l, dtype=torch.float32), e0, d0, d0))
            cst_wm = list(wm_d(torch.tensor(cst4_l, dtype=torch.float32), e0, d0, d0))
        wm_d.train()
        with _fixed_routing_probs(rp):
            moe_ret_tr = wm_d.moe_block(main_w.detach())
        wm_d.eval()

    # MTWaveMOE 5 列输入切片对照 WaveMOE 拒绝。
    x5 = torch.tensor(x5_l, dtype=torch.float32, requires_grad=True)
    with _fixed_routing_probs(rp):
        mt_pair = mt_d(x5, e0, d0, d0)
    main_mt, extra_mt = mt_pair
    (main_mt.sum() + extra_mt.sum()).backward()
    ig_mt = x5.grad.detach()
    try:
        with _fixed_routing_probs(rp):
            wm_d(x5.detach(), e0, d0, d0)
        extra_col_err = 'accepted'
    except Exception as e:
        extra_col_err = type(e).__name__

    with torch.no_grad():
        out_mt_s = mt_s(torch.tensor(x5_l, dtype=torch.float32), e0, d0, d0)
        with _fixed_routing_probs(rp):
            imp_mt = list(mt_d(torch.tensor(imp5_l, dtype=torch.float32), e0, d0, d0))
            cst_mt = list(mt_d(torch.tensor(cst5_l, dtype=torch.float32), e0, d0, d0))
            nr_m, nr_e = mt_nr(torch.tensor(x4_l, dtype=torch.float32), e0, d0, d0)
            mt_d.train()
            mt_ret_tr = mt_d.moe_block(main_mt.detach())
            mt_d.eval()
        yl_m, yhs_m = mt_d.dwt(x5.detach()[:, :, :4].permute(0, 2, 1))
        mt_dwt_shapes = [list(yl_m.shape)] + [list(h.shape) for h in yhs_m]
        tgt_mt = torch.zeros_like(extra_mt)
        mt_l_no_aux = float((F.mse_loss(main_mt, x5[:, -5:, :4]) + F.mse_loss(extra_mt, tgt_mt)).item())
        mt_l_with_aux = float(mt_l_no_aux + mt_ret_tr.total_aux_loss.item())

    # 独立 MoE 原语验证：train/eval 辅助损失、容量溢出、全零门控并列。
    from industrytslib.models.time_series.layers.st_moe import MoE, SparseMoEBlock

    moe_p = SparseMoEBlock(
        MoE(dim=4, num_experts=4, gating_top_n=2, threshold_train=0.2, threshold_eval=0.2,
            capacity_factor_train=1.25, capacity_factor_eval=2.0,
            balance_loss_coef=1e-2, router_z_loss_coef=1e-3),
        add_ff_before=True, add_ff_after=True,
    )
    _init_model_deterministic(moe_p, _SEED + 31)
    mp_x_l, _, _ = _build_input_variants(series, 12, 4, 2, _SEED + 31)
    mp_x = torch.tensor(mp_x_l, dtype=torch.float32)
    mp_rp_list = _routing_probs_list(_SEED + 31, 'moe_prim_rp', 2, 2, 12)
    mp_rp = torch.tensor(mp_rp_list, dtype=torch.float32)

    moe_p.train()
    with _fixed_routing_probs(mp_rp):
        tr_out, tr_tot, tr_bal, tr_z = moe_p(mp_x)
    moe_p.eval()
    with _fixed_routing_probs(mp_rp):
        ev_out, ev_tot, ev_bal, ev_z = moe_p(mp_x)

    # 容量溢出：强偏置全部 token 路由至专家 0，capacity = max(4, int(12*1.25/4)) = 4。
    moe_ov = deepcopy(moe_p).train()
    with torch.no_grad():
        moe_ov.moe.gate.to_gates.weight.zero_()
        moe_ov.moe.gate.to_gates.weight[0, 0] = 8.0
    ov_x = mp_x[0:1].abs() + 1.0
    ov_rp = torch.full((2, 1, 12), 0.01, dtype=torch.float32)
    with _fixed_routing_probs(ov_rp):
        disp, _comb, _ob, _oz = moe_ov.moe.gate(ov_x)
    ov_counts = [int(c) for c in disp.sum(dim=(0, 1, 3)).tolist()]
    ov_dropped = int(12 - disp[:, :, 0, :].sum().item())

    # 并列门控：全零权重，验证确定性 tie-break 输出。
    moe_tie = deepcopy(moe_p).eval()
    with torch.no_grad():
        moe_tie.moe.gate.to_gates.weight.zero_()
    with _fixed_routing_probs(mp_rp):
        tie_out = moe_tie(mp_x)[0]

    l_no_aux = float(F.mse_loss(tr_out, torch.zeros_like(tr_out)).item())
    l_with_aux = float(l_no_aux + tr_tot.item())

    cfg_t = dict(cfg_dual, wavelet_j=1)
    wm_out = {
        'contract': {
            'inputs': {
                'config_single': cfg_single,
                'config_dual': cfg_dual,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x_enc': x4_l,
                'x_impulse': imp4_l,
                'x_const': cst4_l,
                'routing_probs': rp_list,
            },
            'outputs': {
                'initial_weights_sha256': _weights_sha256(wm_d),
                'output_single': out_wm_s.tolist(),
                'main_part': main_w.detach().tolist(),
                'extra_out': extra_w.detach().tolist(),
                'moe_invoked': True,
                'aux_in_forward_loss': False,
                'balance_loss': float(moe_ret_tr.balance_loss.item()),
                'router_z_loss': float(moe_ret_tr.router_z_loss.item()),
                'total_aux_loss': float(moe_ret_tr.total_aux_loss.item()),
                'impulse_output': [t.tolist() for t in imp_wm],
                'const_output': [t.tolist() for t in cst_wm],
                'input_gradient': ig_wm.tolist(),
                'backward_reachable': bool(torch.isfinite(ig_wm).all() and ig_wm.abs().max().item() > 0.0),
            },
        },
        'moe_primitive': {
            'inputs': {
                'init_spec': INIT_SPEC,
                'init_seed': _SEED + 31,
                'dim': 4,
                'num_experts': 4,
                'gating_top_n': 2,
                'threshold_train': 0.2,
                'threshold_eval': 0.2,
                'capacity_factor_train': 1.25,
                'capacity_factor_eval': 2.0,
                'balance_loss_coef': 1e-2,
                'router_z_loss_coef': 1e-3,
                'x': mp_x_l,
                'routing_probs': mp_rp_list,
                'overflow_x': ov_x.tolist(),
                'overflow_routing_probs': ov_rp.tolist(),
            },
            'outputs': {
                'train_out': tr_out.detach().tolist(),
                'eval_out': ev_out.detach().tolist(),
                'balance_loss': float(tr_bal.item()),
                'router_z_loss': float(tr_z.item()),
                'total_aux_loss': float(tr_tot.item()),
                'eval_balance_loss': float(ev_bal.item()),
                'eval_router_z_loss': float(ev_z.item()),
                'eval_total_aux_loss': float(ev_tot.item()),
                'overflow_counts': ov_counts,
                'overflow_dropped': ov_dropped,
                'tie_out': tie_out.detach().tolist(),
                'loss_without_aux': l_no_aux,
                'loss_with_aux': l_with_aux,
            },
        },
    }
    mt_out = {
        'contract': {
            'inputs': {
                'config_single': cfg_single,
                'config_dual': cfg_dual,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x_enc': x5_l,
                'x_impulse': imp5_l,
                'x_const': cst5_l,
                'routing_probs': rp_list,
            },
            'outputs': {
                'initial_weights_sha256': _weights_sha256(mt_d),
                'output_single': out_mt_s.tolist(),
                'main_part': main_mt.detach().tolist(),
                'extra_out': extra_mt.detach().tolist(),
                'moe_invoked': True,
                'aux_in_forward_loss': False,
                'wavemoe_extra_col_error': extra_col_err,
                'impulse_output': [t.tolist() for t in imp_mt],
                'const_output': [t.tolist() for t in cst_mt],
                'input_gradient': ig_mt.tolist(),
                'backward_reachable': bool(torch.isfinite(ig_mt).all() and ig_mt.abs().max().item() > 0.0),
            },
        },
        'tasks_and_subbands': {
            'inputs': {
                'config_dual': cfg_dual,
                'config_no_revin': cfg_no_revin,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x_enc': x5_l,
                'x_enc_4col': x4_l,
                'routing_probs': rp_list,
            },
            'outputs': {
                'dwt_shapes': mt_dwt_shapes,
                'main_part': main_mt.detach().tolist(),
                'extra_out': extra_mt.detach().tolist(),
                'main_part_no_revin': nr_m.tolist(),
                'extra_out_no_revin': nr_e.tolist(),
                'balance_loss': float(mt_ret_tr.balance_loss.item()),
                'router_z_loss': float(mt_ret_tr.router_z_loss.item()),
                'total_aux_loss': float(mt_ret_tr.total_aux_loss.item()),
                'loss_without_aux': mt_l_no_aux,
                'loss_with_aux': mt_l_with_aux,
            },
        },
    }
    for s in _SEEDS:
        wm_out[f'train_{s}'] = _run_generic_train(
            _WAVEMOE, series, cfg_t, s, seq_len=15, pred_len=5, in_width=4, c_out=6, is_dual=True
        )
        mt_out[f'train_{s}'] = _run_generic_train(
            _MTWAVEMOE, series, cfg_t, s, seq_len=15, pred_len=5, in_width=5, c_out=6, is_dual=True
        )
    return wm_out, mt_out


def _wpmixer_branches(series: list[float]) -> dict:
    import torch

    cfg_c = dict(
        task_name='long_term_forecast', seq_len=15, pred_len=5, batch_size=2, c_out=3,
        d_model=8, dropout=0.0, patch_len=4, tfactor=2, dfactor=2, wavelet='db2',
        level=2, stride=2, no_decomposition=False,
    )
    m = _build_model(_WPMIXER, cfg_c, _SEED).eval()
    ms = _build_model(_WPMIXER, dict(cfg_c, task_name='short_term_forecast'), _SEED).eval()
    x_l, imp_l, cst_l = _build_input_variants(series, 15, 3, 2, _SEED)
    e0 = torch.empty(2, 15, 0, dtype=torch.float32)
    d0 = torch.empty(2, 5, 0, dtype=torch.float32)
    x_raw = torch.tensor(x_l, dtype=torch.float32)
    input_backward, y, _loss, ig = _wpmixer_train_step0_backward(
        m, x_raw, e0, d0, torch.zeros(2, 5, 3, dtype=torch.float32), lambda o, _t: o.sum()
    )
    _assert_finite('WPMixer/output', y)
    x = x_raw
    with torch.no_grad():
        ys = ms(x.detach(), e0, d0, d0)
        imp_y = m(torch.tensor(imp_l, dtype=torch.float32), e0, d0, d0)
        cst_y = m(torch.tensor(cst_l, dtype=torch.float32), e0, d0, d0)

    errs = {}
    for key, task in (
        ('imputation_error', 'imputation'),
        ('anomaly_error', 'anomaly_detection'),
        ('classification_error', 'classification'),
        ('unknown_task_error', 'bad_task'),
    ):
        try:
            _build_model(_WPMIXER, dict(cfg_c, task_name=task), _SEED).eval()(x.detach(), e0, d0, d0)
            errs[key] = 'accepted'
        except Exception as e:
            errs[key] = type(e).__name__

    cfg_nd = dict(cfg_c, no_decomposition=True)
    cfg_h1 = dict(cfg_c, wavelet='haar', level=1)
    m_nd = _build_model(_WPMIXER, cfg_nd, _SEED + 17).eval()
    m_h1 = _build_model(_WPMIXER, cfg_h1, _SEED + 19).eval()
    with torch.no_grad():
        y_nd = m_nd(x.detach(), e0, d0, d0)
        y_h1 = m_h1(x.detach(), e0, d0, d0)

    out = {
        'contract': {
            'inputs': {
                'config': cfg_c,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x_enc': x_l,
                'x_impulse': imp_l,
                'x_const': cst_l,
            },
            'outputs': {
                'initial_weights_sha256': _weights_sha256(m),
                'input_backward': input_backward,
                'input_w_dim': list(m.wpmixerCore.input_w_dim),
                'pred_w_dim': list(m.wpmixerCore.pred_w_dim),
                'patch_nums': [b.patch_num for b in m.wpmixerCore.resolutionBranch],
                'output': y.detach().tolist(),
                'short_term_output': ys.tolist(),
                'impulse_output': imp_y.tolist(),
                'const_output': cst_y.tolist(),
                'input_gradient': ig.tolist(),
                'backward_reachable': bool(torch.isfinite(ig).all() and ig.abs().max().item() > 0.0),
                **errs,
            },
        },
        'no_decomp_and_levels': {
            'inputs': {
                'config_no_decomp': cfg_nd,
                'config_haar_l1': cfg_h1,
                'init_spec': INIT_SPEC,
                'init_seed_no_decomp': _SEED + 17,
                'init_seed_haar_l1': _SEED + 19,
                'x_enc': x_l,
            },
            'outputs': {
                'no_decomp_in_w_dim': list(m_nd.wpmixerCore.input_w_dim),
                'no_decomp_pred_w_dim': list(m_nd.wpmixerCore.pred_w_dim),
                'no_decomp_output': y_nd.tolist(),
                'haar_l1_in_w_dim': list(m_h1.wpmixerCore.input_w_dim),
                'haar_l1_pred_w_dim': list(m_h1.wpmixerCore.pred_w_dim),
                'haar_l1_output': y_h1.tolist(),
            },
        },
    }
    for s in _SEEDS:
        out[f'train_{s}'] = _run_generic_train(
            _WPMIXER, series, cfg_c, s, seq_len=15, pred_len=5, in_width=3, c_out=3, is_wpmixer=True
        )
    return out


def legacy_checkpoint(name: str, inputs: dict) -> bytes:
    """导出经 SplitMix64 初始化的合成旧格式 PyTorch state_dict（仅用于离线转换测试）。"""
    model = _build_model(name, inputs['config'], inputs['init_seed'])
    return _checkpoint_bytes(model)


def generate(series: list[float]) -> dict:
    wf, wfs = _waveform_branches(series)
    wm, mt = _wavemoe_branches(series)
    return {
        _FREQMOE: _freqmoe_branches(series),
        _WAVEFORM: wf,
        _WAVEFORM_SHARED: wfs,
        _WAVEMOE: wm,
        _MTWAVEMOE: mt,
        _WPMIXER: _wpmixer_branches(series),
    }
