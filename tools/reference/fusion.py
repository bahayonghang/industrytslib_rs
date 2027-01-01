"""4.0.1 分钟级质量融合模型（#27：OAMNet、WaFiNet、WaFiNetControlOnly、WaFiNetV2）的 CPU 参考采集。"""

from copy import deepcopy
import hashlib
from io import BytesIO
import math
from statistics import fmean, pstdev


_OAMNET = 'time_series:fusion:OAMNet'
_WAFINET = 'time_series:fusion:WaFiNet'
_WAFINET_CTRL = 'time_series:fusion:WaFiNetControlOnly'
_WAFINET_V2 = 'time_series:fusion:WaFiNetV2'

_SEED = 401
_SEEDS = (401, 402, 403)
_EPOCHS = 2
_BATCH = 4
_LR = 1e-3
_ADAM_EPS = 1e-8
_MASK64 = (1 << 64) - 1
_FNV_OFFSET = 14695981039346656037
_FNV_PRIME = 1099511628211

INIT_SPEC = {
    'scheme': 'fnv1a64_splitmix64_f32_v1',
    'fnv_offset': _FNV_OFFSET,
    'fnv_prime': _FNV_PRIME,
    'norm_weight_center': 1.0,
    'norm_weight_scale': 0.05,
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
    'x_control_grad': 'gradient',
    'x_quality_grad': 'gradient',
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

_WAFINET_TRAIN_OUTPUTS = {
    **_TRAIN_OUTPUTS,
    'updated_f32_buffers': 'tensor',
    'updated_i64_buffers': 'exact',
}

_TRACE_OUTPUTS = {
    'generator_model_id': 'exact',
    'fit_range': 'exact',
    'source': 'exact',
    'cutoff_ms': 'exact',
    'probe_time_ms': 'exact',
    'timestamps_ms': 'exact',
    'quality_available_time_ms': 'exact',
    'quality_age_minutes': 'exact',
    'predictions': 'sample',
    'future_rewrite_max_diff': 'exact',
    'delayed_assay_effect': 'tensor',
    'delayed_quality_available_time_ms': 'exact',
}

OUTPUTS = {
    _OAMNET: {
        **_TRAIN_OUTPUTS,
        **_TRACE_OUTPUTS,
        'mean': 'sample',
        'log_variance': 'tensor',
        'state_overlap_embedding': 'tensor',
        'attention_weights': 'tensor',
        'reliability': 'tensor',
        'z_control': 'tensor',
        'delta_z': 'tensor',
        'fused_representation': 'tensor',
        'control_tokens': 'tensor',
        'x_control_grad': 'gradient',
        'q_value_grad': 'gradient',
        'backward_reachable': 'exact',
        'delta_z_zero_mask_max_abs': 'exact',
        'delta_z_stale_max_abs': 'exact',
        'partial_attention': 'tensor',
        'partial_reliability': 'tensor',
        'nan_clean_mean': 'tensor',
        'nan_clean_reliability': 'tensor',
        'invalid_config_errors': 'exact',
        'fusion_means': 'tensor',
        'control_only_q_perturb_max_diff': 'exact',
        'no_rel_weighting_attention': 'tensor',
        'shortcut_linear_mean': 'tensor',
        'shortcut_linear_fallback_diff': 'exact',
        'shortcut_mlp_mean': 'tensor',
        'shortcut_mlp_fallback_diff': 'exact',
        'hybrid_mean': 'tensor',
        'hybrid_direct_mean': 'tensor',
        'hybrid_history_gate': 'tensor',
        'hybrid_missing_history_gate_max_abs': 'exact',
        'mixer_tcn_mean': 'tensor',
        'mixer_tcn_grad_reachable': 'exact',
        'mixer_delta_mean': 'tensor',
        'mixer_delta_grad_reachable': 'exact',
        'window_level_shape_mean': 'tensor',
        'window_level_shape_shift_diff': 'tensor',
        'delta_z_overlap_embedding': 'tensor',
        'encoder_2l_mean': 'tensor',
    },
    _WAFINET: {
        **_WAFINET_TRAIN_OUTPUTS,
        **_TRACE_OUTPUTS,
        'output_even': 'tensor',
        'output_odd': 'tensor',
        'output_db2_zero': 'tensor',
        'output_multi_step': 'tensor',
        'film_gamma': 'tensor',
        'film_beta': 'tensor',
        'temporal_attention': 'tensor',
        'channel_attention': 'tensor',
        'x_time_grad': 'gradient',
        'x_quality_grad': 'gradient',
        'backward_reachable': 'exact',
    },
    _WAFINET_CTRL: {
        **_WAFINET_TRAIN_OUTPUTS,
        **_TRACE_OUTPUTS,
        'output_omitted': 'tensor',
        'output_orig': 'tensor',
        'output_perturbed': 'tensor',
        'omitted_vs_orig_max_diff': 'exact',
        'perturbed_vs_orig_max_diff': 'exact',
        'output_odd': 'tensor',
        'output_shifted_time': 'tensor',
        'control_sensitivity': 'tensor',
        'x_time_grad': 'gradient',
        'backward_reachable': 'exact',
        'delayed_assay_max_diff': 'exact',
    },
    _WAFINET_V2: {
        **_TRAIN_OUTPUTS,
        **_TRACE_OUTPUTS,
        'output_default': 'tensor',
        'output_odd': 'tensor',
        'output_layer': 'tensor',
        'output_batch': 'tensor',
        'output_no_anchor': 'tensor',
        'output_no_revin': 'tensor',
        'output_fallback': 'tensor',
        'equiv_wafinet_max_diff': 'exact',
        'const_channel_all_finite': 'exact',
        'const_channel_output': 'tensor',
        'invalid_norm_type_error': 'exact',
        'temporal_attention': 'tensor',
        'channel_attention': 'tensor',
        'x_time_grad': 'gradient',
        'x_quality_grad': 'gradient',
        'backward_reachable': 'exact',
    },
}

TASKS = {
    _OAMNET: {
        'contract': 'soft_sensor',
        'variants': 'soft_sensor',
        'minute_trace': 'soft_sensor',
        'train_401': 'soft_sensor',
        'train_402': 'soft_sensor',
        'train_403': 'soft_sensor',
    },
    _WAFINET: {
        'contract': 'soft_sensor',
        'minute_trace': 'soft_sensor',
        'train_401': 'soft_sensor',
        'train_402': 'soft_sensor',
        'train_403': 'soft_sensor',
    },
    _WAFINET_CTRL: {
        'contract': 'soft_sensor',
        'minute_trace': 'soft_sensor',
        'train_401': 'soft_sensor',
        'train_402': 'soft_sensor',
        'train_403': 'soft_sensor',
    },
    _WAFINET_V2: {
        'contract': 'soft_sensor',
        'minute_trace': 'soft_sensor',
        'train_401': 'soft_sensor',
        'train_402': 'soft_sensor',
        'train_403': 'soft_sensor',
    },
}


def _fnv1a64(seed: int, key: str) -> int:
    h = _FNV_OFFSET
    for b in int(seed).to_bytes(8, 'little', signed=False):
        h = ((h ^ b) * _FNV_PRIME) & _MASK64
    for b in key.encode('utf-8'):
        h = ((h ^ b) * _FNV_PRIME) & _MASK64
    return h


def _splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = z ^ (z >> 31)
    return state, z


def _init_tensor_values(seed: int, key: str, count: int, center: float, scale: float):
    import numpy as np

    state = _fnv1a64(seed, key)
    out = np.empty(count, dtype=np.float32)
    for i in range(count):
        state, raw = _splitmix64_next(state)
        u = ((raw >> 11) * (1.0 / float(1 << 53))) * 2.0 - 1.0
        out[i] = np.float32(center + scale * u)
    return out


def _init_model_deterministic(model, seed: int) -> None:
    import torch

    with torch.no_grad():
        for key, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
            if not param.is_floating_point():
                continue
            if key.endswith('.weight') and param.ndim == 1:
                center, scale = INIT_SPEC['norm_weight_center'], INIT_SPEC['norm_weight_scale']
            elif key.endswith('.bias') or key.endswith('_bias'):
                center, scale = INIT_SPEC['bias_center'], INIT_SPEC['bias_scale']
            else:
                center, scale = INIT_SPEC['weight_center'], INIT_SPEC['weight_scale']
            vals = _init_tensor_values(seed, key, param.numel(), center, scale)
            param.copy_(torch.from_numpy(vals.reshape(tuple(param.shape))).to(dtype=param.dtype))


def _weights_sha256(model) -> str:
    h = hashlib.sha256()
    for key, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        arr = param.detach().cpu().contiguous().numpy().astype('<f4', copy=False)
        h.update(key.encode('utf-8'))
        h.update(b'\x00')
        h.update(arr.tobytes())
    return h.hexdigest()


def _checkpoint_bytes(model) -> bytes:
    import torch

    with BytesIO() as stream:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, stream)
        return stream.getvalue()


def _assert_finite(label: str, tensor) -> None:
    import torch

    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f'参考输出含非有限值：{label}')


def _assert_norm_away_from_zero(label: str, tensor, min_norm: float = 1e-2) -> None:
    norms = tensor.detach().norm(dim=-1)
    min_val = float(norms.min().item())
    if not math.isfinite(min_val) or min_val <= min_norm:
        raise ValueError(f'归一化输入范数过小（病态探针）：{label} min_norm={min_val:.6e}')


def _build_model(name: str, config: dict, seed: int, *, wavelet_mode: str | None = None):
    from industrytslib.models.time_series.fusionmodel import (
        OAMNet,
        WaFiNet,
        WaFiNetControlOnly,
        WaFiNetV2,
    )

    cls_map = {
        _OAMNET: OAMNet,
        _WAFINET: WaFiNet,
        _WAFINET_CTRL: WaFiNetControlOnly,
        _WAFINET_V2: WaFiNetV2,
    }
    model = cls_map[name](dict(config))
    if wavelet_mode is not None:
        model.wavelet_encoder.dwt.mode = wavelet_mode
    _init_model_deterministic(model, seed)
    return model


def _build_control_and_quality(series: list[float], seq_len: int, control_dim: int, quality_dim: int, batch: int, seed: int):
    mean = fmean(series)
    std = pstdev(series) or 1.0
    norm = [(v - mean) / std for v in series]
    total = len(norm)
    x_ctrl = []
    for b in range(batch):
        win = []
        for t in range(seq_len):
            row = []
            for c in range(control_dim):
                idx = (b * 5 + t + c) % total
                wave = math.sin(0.27 * (t + 1) + 0.63 * (c + 1) + 0.19 * (b + 1) + 0.01 * seed)
                row.append(float(0.7 * norm[idx] + 0.3 * wave))
            win.append(row)
        x_ctrl.append(win)
    q_val = []
    for b in range(batch):
        row = [
            float(0.4 + 0.25 * math.sin(0.7 * (b + 1) + 0.5 * (j + 1) + 0.01 * seed))
            for j in range(quality_dim)
        ]
        q_val.append(row)
    return x_ctrl, q_val


def _decode_special_f32(nested):
    if isinstance(nested, list):
        return [_decode_special_f32(v) for v in nested]
    if nested == 'nan':
        return float('nan')
    if nested == 'inf':
        return float('inf')
    if nested == '-inf':
        return float('-inf')
    return float(nested)


def _build_train_dataset(series: list[float], train_end: int, seq_len: int, control_dim: int, quality_dim: int, pred_len: int, out_dim: int):
    train_slice = series[:train_end]
    mean = fmean(train_slice)
    scale = pstdev(train_slice) or 1.0
    norm = [(v - mean) / scale for v in series]
    total = len(norm)
    max_start = total - seq_len - pred_len
    xs, qs, qms, qas, ys = [], [], [], [], []
    for s in range(max_start + 1):
        win = []
        for t in range(seq_len):
            base = norm[s + t]
            row = []
            for c in range(control_dim):
                lag = norm[s + t - c] if s + t >= c else norm[0]
                row.append(float(0.72 * lag + 0.28 * math.sin(0.29 * (s + t + 1) + 0.85 * c)))
            win.append(row)
        xs.append(win)
        q_row = [
            float(0.35 + 0.2 * math.cos(0.41 * (s + 1) + 0.7 * j))
            for j in range(quality_dim)
        ]
        qs.append(q_row)
        qm_row = [1.0 if ((s + j) % 5 != 0) else 0.0 for j in range(quality_dim)]
        if sum(qm_row) == 0.0:
            qm_row[0] = 1.0
        qms.append(qm_row)
        qa_row = [float(15.0 + 30.0 * ((s + j) % 4)) for j in range(quality_dim)]
        qas.append(qa_row)
        y_win = []
        for h in range(pred_len):
            y_row = [
                float(norm[s + seq_len + h] + 0.1 * o * math.sin(0.23 * (s + h + 1)))
                for o in range(out_dim)
            ]
            y_win.append(y_row)
        ys.append(y_win)
    return mean, scale, xs, qs, qms, qas, ys


def _resolve_causal_quality(timestamps_ms: list[int], assays: list[dict], quality_dim: int, max_age_min: float):
    values, masks, ages_min, avail_ms = [], [], [], []
    for t_ms in timestamps_ms:
        v_row = [0.0] * quality_dim
        m_row = [0.0] * quality_dim
        a_row = [float(max_age_min)] * quality_dim
        av_row: list[int | None] = [None] * quality_dim
        for j in range(quality_dim):
            eligible = [
                rec for rec in assays
                if rec['feature_idx'] == j and rec['available_time_ms'] <= t_ms
            ]
            if eligible:
                best = max(eligible, key=lambda r: (r['available_time_ms'], r['sample_time_ms'], r['assay_id']))
                v_row[j] = float(best['value'])
                m_row[j] = 1.0
                a_row[j] = float((t_ms - best['available_time_ms']) / 60000.0)
                av_row[j] = int(best['available_time_ms'])
        values.append(v_row)
        masks.append(m_row)
        ages_min.append(a_row)
        avail_ms.append(av_row)
    return values, masks, ages_min, avail_ms


def _run_minute_trace(name: str, series: list[float], config: dict, seq_len: int, control_dim: int, quality_dim: int):
    import torch

    max_age = float(config.get('max_quality_age_minutes', 180.0))
    fit_range = [0, 48]
    base_ms = 1700000000000
    n_minutes = 6
    timestamps_ms = [base_ms + (48 + i) * 60000 for i in range(n_minutes)]
    cutoff_ms = timestamps_ms[3]
    probe_idx = 3
    probe_time_ms = timestamps_ms[probe_idx]
    mean = fmean(series[:48])
    scale = pstdev(series[:48]) or 1.0
    norm = [(v - mean) / scale for v in series]

    x_time_list = []
    for i in range(n_minutes):
        win = []
        end = 48 + i
        for t in range(seq_len):
            idx = (end - seq_len + t) % len(norm)
            win.append([
                float(0.7 * norm[idx] + 0.3 * math.sin(0.21 * (idx + 1) + 0.7 * c))
                for c in range(control_dim)
            ])
        x_time_list.append(win)

    base_assays = [
        {'assay_id': 1, 'feature_idx': 0, 'sample_time_ms': base_ms + 30 * 60000, 'available_time_ms': base_ms + 40 * 60000, 'value': 0.35},
        {'assay_id': 2, 'feature_idx': 1, 'sample_time_ms': base_ms + 32 * 60000, 'available_time_ms': base_ms + 42 * 60000, 'value': -0.25},
        {'assay_id': 3, 'feature_idx': 2, 'sample_time_ms': base_ms + 35 * 60000, 'available_time_ms': base_ms + 45 * 60000, 'value': 0.55},
        {'assay_id': 4, 'feature_idx': 0, 'sample_time_ms': base_ms + 44 * 60000, 'available_time_ms': probe_time_ms, 'value': 1.25},
        {'assay_id': 5, 'feature_idx': 0, 'sample_time_ms': base_ms + 49 * 60000, 'available_time_ms': cutoff_ms + 60000, 'value': 0.85},
    ]
    rewritten_assays = deepcopy(base_assays)
    for rec in rewritten_assays:
        if rec['available_time_ms'] > cutoff_ms:
            rec['value'] = 99.0
    delayed_assays = deepcopy(base_assays)
    for rec in delayed_assays:
        if rec['assay_id'] == 4:
            rec['available_time_ms'] = probe_time_ms + 120000

    model = _build_model(name, config, _SEED).eval()
    x_t = torch.tensor(x_time_list, dtype=torch.float32)

    def _eval(assays):
        qv, qm, qa, av = _resolve_causal_quality(timestamps_ms, assays, quality_dim, max_age)
        with torch.no_grad():
            if name == _OAMNET:
                out = model(
                    x_t,
                    torch.tensor(qv, dtype=torch.float32),
                    torch.tensor(qm, dtype=torch.float32),
                    torch.tensor(qa, dtype=torch.float32),
                )
            elif name == _WAFINET_CTRL:
                out = model(x_t, torch.tensor(qv, dtype=torch.float32))
            else:
                out = model(x_t, torch.tensor(qv, dtype=torch.float32))
        _assert_finite(f'{name}/minute_trace', out)
        return out * scale + mean, av, qa

    preds, av_base, age_base = _eval(base_assays)
    preds_rw, av_rw, _ = _eval(rewritten_assays)
    preds_dl, av_dl, _ = _eval(delayed_assays)

    cutoff_count = sum(1 for t in timestamps_ms if t <= cutoff_ms)
    rw_diff = float((preds[:cutoff_count] - preds_rw[:cutoff_count]).abs().max().item())
    assert rw_diff == 0.0, f'{name} 未来真值改写泄露: {rw_diff}'
    assert av_base[:cutoff_count] == av_rw[:cutoff_count]
    delayed_diff = float((preds[probe_idx] - preds_dl[probe_idx]).abs().max().item())

    is_ctrl_only = name == _WAFINET_CTRL
    if is_ctrl_only:
        assert delayed_diff == 0.0, f'WaFiNetControlOnly 受延迟化验影响: {delayed_diff}'
        av_out = [[None] * quality_dim for _ in timestamps_ms]
        age_out = [[None] * quality_dim for _ in timestamps_ms]
        av_dl_out = [[None] * quality_dim for _ in timestamps_ms]
        source = 'control_only'
    else:
        assert delayed_diff > 1e-6, f'{name} 对延迟化验不敏感: {delayed_diff}'
        av_out = av_base
        age_out = age_base
        av_dl_out = av_dl
        source = 'control_and_causal_quality'

    inputs = {
        'config': config,
        'init_spec': INIT_SPEC,
        'init_seed': _SEED,
        'fit_range': fit_range,
        'mean': float(mean),
        'scale': float(scale),
        'timestamps_ms': timestamps_ms,
        'cutoff_ms': cutoff_ms,
        'probe_time_ms': probe_time_ms,
        'x_time': x_time_list,
        'assays_base': base_assays,
        'assays_future_rewritten': rewritten_assays,
        'assays_delayed': delayed_assays,
    }
    outputs = {
        'generator_model_id': name,
        'fit_range': fit_range,
        'source': source,
        'cutoff_ms': cutoff_ms,
        'probe_time_ms': probe_time_ms,
        'timestamps_ms': timestamps_ms,
        'quality_available_time_ms': av_out,
        'quality_age_minutes': age_out,
        'predictions': preds.tolist(),
        'future_rewrite_max_diff': rw_diff,
        'delayed_assay_effect': delayed_diff,
        'delayed_quality_available_time_ms': av_dl_out,
    }
    if is_ctrl_only:
        outputs['delayed_assay_max_diff'] = delayed_diff
    return {'inputs': inputs, 'outputs': outputs}


def _run_train_branch(name: str, series: list[float], config: dict, seed: int, seq_len: int, control_dim: int, quality_dim: int, pred_len: int, out_dim: int):
    import torch

    train_end = 48
    mean, scale, xs, qs, qms, qas, ys = _build_train_dataset(
        series, train_end, seq_len, control_dim, quality_dim, pred_len, out_dim
    )
    train_idx = [0, 2, 4, 6, 8, 10, 12, 14]
    val_idx = [16, 18, 20, 22]
    test_idx = [24, 26, 28, 30]
    model = _build_model(name, config, seed)
    init_sha = _weights_sha256(model)
    adam_eps = 1e-5 if name in (_WAFINET, _WAFINET_CTRL) else _ADAM_EPS
    opt = torch.optim.Adam(model.parameters(), lr=_LR, eps=adam_eps)
    loss_fn = torch.nn.MSELoss()

    def _call(m, x_t, q_t, qm_t, qa_t):
        if name == _OAMNET:
            return m(x_t, q_t, qm_t, qa_t)
        return m(x_t, q_t)

    def _slice(indices):
        return (
            torch.tensor([xs[i] for i in indices], dtype=torch.float32),
            torch.tensor([qs[i] for i in indices], dtype=torch.float32),
            torch.tensor([qms[i] for i in indices], dtype=torch.float32),
            torch.tensor([qas[i] for i in indices], dtype=torch.float32),
            torch.tensor([ys[i] for i in indices], dtype=torch.float32),
        )

    batch_losses = []
    first_pred = None
    x_ctrl_grad = None
    x_qual_grad = None
    first_grad_l2 = {}
    first_updated_l2 = {}
    key_updated = {}
    best_rmse = float('inf')
    selected_epoch = 1
    best_state = None
    step = 0

    for epoch in range(1, _EPOCHS + 1):
        model.train()
        for start in range(0, len(train_idx), _BATCH):
            chunk = train_idx[start : start + _BATCH]
            xb, qb, qmb, qab, yb = _slice(chunk)
            if name == _OAMNET:
                yb = yb[:, 0, :]
            if step == 0:
                xb.requires_grad_(True)
                qb.requires_grad_(True)
            opt.zero_grad(set_to_none=True)
            pred = _call(model, xb, qb, qmb, qab)
            _assert_finite(f'{name}/train_pred_s{step}', pred)
            loss = loss_fn(pred, yb)
            _assert_finite(f'{name}/train_loss_s{step}', loss)
            loss.backward()
            batch_losses.append(float(loss.item()))
            if step == 0:
                first_pred = pred.detach().tolist()
                x_ctrl_grad = xb.grad.detach().tolist() if xb.grad is not None else torch.zeros_like(xb).tolist()
                x_qual_grad = qb.grad.detach().tolist() if qb.grad is not None else torch.zeros_like(qb).tolist()
                for k, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
                    g_val = float(p.grad.detach().norm().item()) if p.grad is not None else 0.0
                    first_grad_l2[k] = g_val
            opt.step()
            if step == 0:
                named = sorted(model.named_parameters(), key=lambda kv: kv[0])
                for k, p in named:
                    first_updated_l2[k] = float(p.detach().norm().item())
                for k, p in named[:2] + named[-2:]:
                    key_updated[k] = p.detach().tolist()
            step += 1

        model.eval()
        vx, vq, vqm, vqa, vy = _slice(val_idx)
        if name == _OAMNET:
            vy = vy[:, 0, :]
        with torch.no_grad():
            vp = _call(model, vx, vq, vqm, vqa)
        diff = (vp * scale + mean) - (vy * scale + mean)
        v_mae = float(diff.abs().mean().item())
        v_rmse = float(torch.sqrt((diff * diff).mean()).item())
        if epoch == 1 or v_rmse < best_rmse:
            best_rmse = v_rmse
            selected_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch == 1:
            val_maes, val_rmses = [v_mae], [v_rmse]
        else:
            val_maes.append(v_mae)
            val_rmses.append(v_rmse)

    assert best_state is not None
    best_model = _build_model(name, config, seed)
    best_model.load_state_dict(best_state, strict=True)
    best_model.eval()
    tx, tq, tqm, tqa, ty = _slice(test_idx)
    if name == _OAMNET:
        ty = ty[:, 0, :]
    with torch.no_grad():
        tp = _call(best_model, tx, tq, tqm, tqa)
    tp_raw = tp * scale + mean
    ty_raw = ty * scale + mean
    t_diff = tp_raw - ty_raw
    t_mae = float(t_diff.abs().mean().item())
    t_rmse = float(torch.sqrt((t_diff * t_diff).mean()).item())

    reloaded = _build_model(name, config, seed)
    reloaded.load_state_dict(best_state, strict=True)
    reloaded.eval()
    with torch.no_grad():
        rp = _call(reloaded, tx, tq, tqm, tqa)
    reloaded_pred = (rp * scale + mean).tolist()

    missing_state = dict(best_state)
    missing_key = next(iter(sorted(missing_state)))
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
        'values': [float(v) for v in series],
        'train_end': train_end,
        'seq_len': seq_len,
        'pred_len': pred_len,
        'control_dim': control_dim,
        'quality_dim': quality_dim,
        'out_dim': out_dim,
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
    outputs = {
        'mean': float(mean),
        'scale': float(scale),
        'initial_weights_sha256': init_sha,
        'batch_losses': batch_losses,
        'first_pred': first_pred,
        'x_control_grad': x_ctrl_grad,
        'x_quality_grad': x_qual_grad,
        'first_grad_l2': first_grad_l2,
        'first_updated_l2': first_updated_l2,
        'key_updated_weights': key_updated,
        'selected_epoch': selected_epoch,
        'val_maes': val_maes,
        'val_rmses': val_rmses,
        'test_pred': tp_raw.tolist(),
        'test_mae': t_mae,
        'test_rmse': t_rmse,
        'reloaded_test_pred': reloaded_pred,
        'missing_key_error': missing_err,
    }
    if name in (_WAFINET, _WAFINET_CTRL):
        f32_bufs, i64_bufs = {}, {}
        for k, v in sorted(best_model.named_buffers(), key=lambda kv: kv[0]):
            if k.endswith('num_batches_tracked'):
                i64_bufs[k] = int(v.item())
            elif k.endswith('running_mean') or k.endswith('running_var'):
                f32_bufs[k] = v.detach().tolist()
        outputs['updated_f32_buffers'] = f32_bufs
        outputs['updated_i64_buffers'] = i64_bufs
    return {'inputs': inputs, 'outputs': outputs}


def _oamnet_branches(series: list[float]) -> dict:
    import torch
    from industrytslib.models.time_series.fusionmodel import OAMNet

    cfg = dict(
        seq_len=12, control_dim=4, quality_dim=3, d_model=16, n_heads=4, d_ff=32,
        encoder_layers=1, dropout=0.0, max_quality_age_minutes=180.0,
        fusion_strategy='oam', reliability_weighting=True,
    )
    m = _build_model(_OAMNET, cfg, _SEED).eval()
    init_sha = _weights_sha256(m)
    xc_l, qv_l = _build_control_and_quality(series, 12, 4, 3, 2, _SEED)
    qm_l = [[1.0, 0.5, 1.0], [1.0, 1.0, 0.0]]
    qa_l = [[15.0, 90.0, 170.0], [30.0, 45.0, 220.0]]
    xc = torch.tensor(xc_l, dtype=torch.float32, requires_grad=True)
    qv = torch.tensor(qv_l, dtype=torch.float32, requires_grad=True)
    qm = torch.tensor(qm_l, dtype=torch.float32)
    qa = torch.tensor(qa_l, dtype=torch.float32)

    captured = {}

    def _capture_overlap(_mod, inp, _out):
        captured.setdefault('overlap_in', inp[0])

    h = m.overlap_head.register_forward_hook(_capture_overlap)
    aux = m(xc, qv, qm, qa, return_aux=True)
    h.remove()
    _assert_norm_away_from_zero('OAMNet/overlap_head_in', captured['overlap_in'])
    _assert_finite('OAMNet/mean', aux.mean)
    fused_unit = torch.nn.functional.normalize(aux.fused_representation.detach(), dim=-1)
    assert float((aux.state_overlap_embedding.detach() - fused_unit).abs().max().item()) > 1e-4, 'overlap_head hook污染未消除'
    loss = aux.mean.sum() + 0.1 * aux.log_variance.sum()
    loss.backward()
    ig_c = xc.grad.detach()
    ig_q = qv.grad.detach()
    bwd_ok = bool(torch.isfinite(ig_c).all() and torch.isfinite(ig_q).all() and ig_c.abs().max().item() > 0.0 and ig_q.abs().max().item() > 0.0)

    with torch.no_grad():
        tokens = m.encode_control_tokens(xc.detach())
        aux_zero = m(xc.detach(), qv.detach(), torch.zeros_like(qm), qa, return_aux=True)
        aux_stale = m(xc.detach(), qv.detach(), torch.ones_like(qm), torch.full_like(qa, 180.0), return_aux=True)
        dz_zero = float(aux_zero.delta_z.abs().max().item())
        dz_stale = float(aux_stale.delta_z.abs().max().item())
        assert dz_zero == 0.0 and dz_stale == 0.0
        qm_partial = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
        qa_partial = torch.tensor([[0.0, 0.0, 90.0], [0.0, 60.0, 0.0]], dtype=torch.float32)
        aux_part = m(xc.detach(), qv.detach(), qm_partial, qa_partial, return_aux=True)

        qv_nan_enc = [['nan', 'inf', '-inf'], [0.2, 'nan', 0.5]]
        qm_nan_enc = [['nan', 1.0, 0.5], [1.0, 'inf', 0.0]]
        qa_nan_enc = [['nan', 'inf', '-inf'], [10.0, 30.0, 200.0]]
        aux_nan = m(
            xc.detach(),
            torch.tensor(_decode_special_f32(qv_nan_enc), dtype=torch.float32),
            torch.tensor(_decode_special_f32(qm_nan_enc), dtype=torch.float32),
            torch.tensor(_decode_special_f32(qa_nan_enc), dtype=torch.float32),
            return_aux=True,
        )
        _assert_finite('OAMNet/nan_clean_mean', aux_nan.mean)
        _assert_finite('OAMNet/nan_clean_reliability', aux_nan.reliability)

    bad_cases = {
        'fusion_strategy': dict(cfg, fusion_strategy='unknown'),
        'quality_residual_shortcut': dict(cfg, quality_residual_shortcut='unknown'),
        'prediction_head_strategy': dict(cfg, prediction_head_strategy='unknown'),
        'temporal_mixer': dict(cfg, temporal_mixer='unknown'),
        'encoder_layers': dict(cfg, encoder_layers=3),
        'state_overlap_projection_source': dict(cfg, state_overlap_projection_source='bad'),
    }
    bad_errs = {}
    for k, bcfg in bad_cases.items():
        try:
            OAMNet(bcfg)
            bad_errs[k] = 'accepted'
        except Exception as e:
            bad_errs[k] = type(e).__name__
        assert bad_errs[k] == 'ValueError', (k, bad_errs[k])

    # Variants branch
    fusion_means = {}
    ctrl_only_diff = 0.0
    no_rel_attn = None
    for idx, strat in enumerate(('control_only', 'concat', 'additive_gate', 'film', 'cross_attention', 'low_rank_bilinear')):
        vcfg = dict(cfg, fusion_strategy=strat, bilinear_rank=8)
        vm = _build_model(_OAMNET, vcfg, _SEED + 10 + idx).eval()
        with torch.no_grad():
            vo = vm(xc.detach(), qv.detach(), qm, qa, return_aux=True)
            fusion_means[strat] = vo.mean.tolist()
            if strat == 'control_only':
                vo_p = vm(xc.detach(), qv.detach() + 50.0, torch.ones_like(qm), torch.zeros_like(qa), return_aux=True)
                ctrl_only_diff = float((vo.mean - vo_p.mean).abs().max().item())
                assert ctrl_only_diff == 0.0
            if strat == 'cross_attention':
                vm_nr = _build_model(_OAMNET, dict(vcfg, reliability_weighting=False), _SEED + 10 + idx).eval()
                no_rel_attn = vm_nr(xc.detach(), qv.detach(), qm, qa, return_aux=True).attention_weights.tolist()

    sc_lin_cfg = dict(cfg, quality_residual_shortcut='linear')
    sc_mlp_cfg = dict(cfg, quality_residual_shortcut='mlp')
    ml = _build_model(_OAMNET, sc_lin_cfg, _SEED + 31).eval()
    mm = _build_model(_OAMNET, sc_mlp_cfg, _SEED + 32).eval()
    with torch.no_grad():
        sl_m = ml(xc.detach(), qv.detach(), qm, qa)
        sl_fb = float((ml(xc.detach(), qv.detach(), torch.zeros_like(qm), qa) - ml(xc.detach(), qv.detach() + 20.0, torch.zeros_like(qm), qa)).abs().max().item())
        sm_m = mm(xc.detach(), qv.detach(), qm, qa)
        sm_fb = float((mm(xc.detach(), qv.detach(), torch.zeros_like(qm), qa) - mm(xc.detach(), qv.detach() + 20.0, torch.zeros_like(qm), qa)).abs().max().item())
        assert sl_fb == 0.0 and sm_fb == 0.0

    hyb_cfg = dict(cfg, prediction_head_strategy='hybrid', target_history_quality_index=2)
    mh = _build_model(_OAMNET, hyb_cfg, _SEED + 33).eval()
    with torch.no_grad():
        ho = mh(xc.detach(), qv.detach(), qm, qa, return_aux=True)
        ho_no_hist = mh(xc.detach(), qv.detach(), torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]), qa, return_aux=True)
        h_miss_abs = float(ho_no_hist.history_gate.abs().max().item())
        assert h_miss_abs == 0.0

    tcn_cfg = dict(cfg, temporal_mixer='tcn', temporal_hidden_dim=16)
    mtcn = _build_model(_OAMNET, tcn_cfg, _SEED + 34).eval()
    xt = xc.detach().clone().requires_grad_(True)
    yt = mtcn(xt, qv.detach(), qm, qa)
    yt.sum().backward()
    tcn_ok = bool(torch.isfinite(xt.grad).all() and xt.grad.abs().max().item() > 0.0)

    dlt_cfg = dict(cfg, temporal_mixer='delta', temporal_hidden_dim=16, temporal_heads=4)
    mdlt = _build_model(_OAMNET, dlt_cfg, _SEED + 35).eval()
    xd = xc.detach().clone().requires_grad_(True)
    keys_seen = []
    # Check F.normalize inputs are non-degenerate via key_projection output
    kh = mdlt.temporal_encoder.key_projection.register_forward_hook(lambda _m, _i, out: keys_seen.append(out.detach()))
    yd = mdlt(xd, qv.detach(), qm, qa)
    kh.remove()
    _assert_norm_away_from_zero('OAMNet/delta_keys', keys_seen[0].view(2, 12, 4, 4))
    yd.sum().backward()
    dlt_ok = bool(torch.isfinite(xd.grad).all() and xd.grad.abs().max().item() > 0.0)

    wls_cfg = dict(cfg, window_level_shape=True)
    mwls = _build_model(_OAMNET, wls_cfg, _SEED + 36).eval()
    with torch.no_grad():
        wls_a = mwls(xc.detach(), qv.detach(), qm, qa)
        wls_b = mwls(xc.detach() + 5.0, qv.detach(), qm, qa)
        wls_shift = float((wls_a - wls_b).abs().max().item())
        assert wls_shift > 1e-6

    dz_cfg = dict(cfg, state_overlap_projection_source='delta_z')
    mdz = _build_model(_OAMNET, dz_cfg, _SEED + 37).eval()
    with torch.no_grad():
        dz_emb = mdz(xc.detach(), qv.detach(), qm, qa, return_aux=True).state_overlap_embedding

    e2_cfg = dict(cfg, encoder_layers=2)
    me2 = _build_model(_OAMNET, e2_cfg, _SEED + 38).eval()
    with torch.no_grad():
        e2_mean = me2(xc.detach(), qv.detach(), qm, qa)

    out = {
        'contract': {
            'inputs': {
                'config': cfg,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x_control': xc_l,
                'q_value': qv_l,
                'q_mask': qm_l,
                'q_age_minutes': qa_l,
                'qm_partial': qm_partial.tolist(),
                'qa_partial': qa_partial.tolist(),
                'qv_nan_encoded': qv_nan_enc,
                'qm_nan_encoded': qm_nan_enc,
                'qa_nan_encoded': qa_nan_enc,
                'invalid_configs': bad_cases,
            },
            'outputs': {
                'initial_weights_sha256': init_sha,
                'mean': aux.mean.detach().tolist(),
                'log_variance': aux.log_variance.detach().tolist(),
                'state_overlap_embedding': aux.state_overlap_embedding.detach().tolist(),
                'attention_weights': aux.attention_weights.detach().tolist(),
                'reliability': aux.reliability.detach().tolist(),
                'z_control': aux.z_control.detach().tolist(),
                'delta_z': aux.delta_z.detach().tolist(),
                'fused_representation': aux.fused_representation.detach().tolist(),
                'control_tokens': tokens.tolist(),
                'x_control_grad': ig_c.tolist(),
                'q_value_grad': ig_q.tolist(),
                'backward_reachable': bwd_ok,
                'delta_z_zero_mask_max_abs': dz_zero,
                'delta_z_stale_max_abs': dz_stale,
                'partial_attention': aux_part.attention_weights.tolist(),
                'partial_reliability': aux_part.reliability.tolist(),
                'nan_clean_mean': aux_nan.mean.tolist(),
                'nan_clean_reliability': aux_nan.reliability.tolist(),
                'invalid_config_errors': bad_errs,
            },
        },
        'variants': {
            'inputs': {
                'config': cfg,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x_control': xc_l,
                'q_value': qv_l,
                'q_mask': qm_l,
                'q_age_minutes': qa_l,
            },
            'outputs': {
                'fusion_means': fusion_means,
                'control_only_q_perturb_max_diff': ctrl_only_diff,
                'no_rel_weighting_attention': no_rel_attn,
                'shortcut_linear_mean': sl_m.tolist(),
                'shortcut_linear_fallback_diff': sl_fb,
                'shortcut_mlp_mean': sm_m.tolist(),
                'shortcut_mlp_fallback_diff': sm_fb,
                'hybrid_mean': ho.mean.tolist(),
                'hybrid_direct_mean': ho.direct_mean.tolist(),
                'hybrid_history_gate': ho.history_gate.tolist(),
                'hybrid_missing_history_gate_max_abs': h_miss_abs,
                'mixer_tcn_mean': yt.detach().tolist(),
                'mixer_tcn_grad_reachable': tcn_ok,
                'mixer_delta_mean': yd.detach().tolist(),
                'mixer_delta_grad_reachable': dlt_ok,
                'window_level_shape_mean': wls_a.tolist(),
                'window_level_shape_shift_diff': wls_shift,
                'delta_z_overlap_embedding': dz_emb.tolist(),
                'encoder_2l_mean': e2_mean.tolist(),
            },
        },
        'minute_trace': _run_minute_trace(_OAMNET, series, cfg, 12, 4, 3),
    }
    for s in _SEEDS:
        out[f'train_{s}'] = _run_train_branch(_OAMNET, series, cfg, s, 12, 4, 3, 1, 1)
    return out


def _wafinet_branches(series: list[float]) -> dict:
    import torch

    cfg = dict(
        time_input_size=4, quality_input_size=3, output_features=1, hidden_size=32,
        pred_len=1, wavelet='db4', tcn_layers=2, kernel_sizes=[3, 5, 7], mlp_layers=2, dropout=0.0,
    )
    m = _build_model(_WAFINET, cfg, _SEED).eval()
    init_sha = _weights_sha256(m)
    xt_even_l, qv_l = _build_control_and_quality(series, 16, 4, 3, 2, _SEED)
    xt_odd_l, _ = _build_control_and_quality(series, 15, 4, 3, 2, _SEED + 3)
    xt_e = torch.tensor(xt_even_l, dtype=torch.float32, requires_grad=True)
    qv = torch.tensor(qv_l, dtype=torch.float32, requires_grad=True)
    y_even = m(xt_e, qv)
    _assert_finite('WaFiNet/even', y_even)
    y_even.sum().backward()
    ig_t = xt_e.grad.detach()
    ig_q = qv.grad.detach()
    bwd_ok = bool(torch.isfinite(ig_t).all() and torch.isfinite(ig_q).all() and ig_t.abs().max().item() > 0.0 and ig_q.abs().max().item() > 0.0)
    assert bwd_ok, 'WaFiNet/WaFiNetV2 backward unreachable'
    with torch.no_grad():
        attn = m.get_attention_weights()
        eq = m.quality_encoder(qv.detach())
        gamma, beta = m.film_fusion.get_modulation_params(eq)
        y_odd = m(torch.tensor(xt_odd_l, dtype=torch.float32), qv.detach())
        cfg_db2 = dict(cfg, wavelet='db2')
        m_z = _build_model(_WAFINET, cfg_db2, _SEED + 7, wavelet_mode='zero').eval()
        y_z = m_z(xt_e.detach(), qv.detach())
        cfg_ms = dict(cfg, pred_len=3, output_features=2)
        m_ms = _build_model(_WAFINET, cfg_ms, _SEED + 9).eval()
        y_ms = m_ms(xt_e.detach(), qv.detach())

    out = {
        'contract': {
            'inputs': {
                'config': cfg,
                'config_db2_zero': cfg_db2,
                'config_multi_step': cfg_ms,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'init_seed_db2_zero': _SEED + 7,
                'init_seed_multi_step': _SEED + 9,
                'x_time_even': xt_even_l,
                'x_time_odd': xt_odd_l,
                'x_quality': qv_l,
            },
            'outputs': {
                'initial_weights_sha256': init_sha,
                'output_even': y_even.detach().tolist(),
                'output_odd': y_odd.tolist(),
                'output_db2_zero': y_z.tolist(),
                'output_multi_step': y_ms.tolist(),
                'film_gamma': gamma.tolist(),
                'film_beta': beta.tolist(),
                'temporal_attention': attn['temporal'].tolist(),
                'channel_attention': attn['channel'].tolist(),
                'x_time_grad': ig_t.tolist(),
                'x_quality_grad': ig_q.tolist(),
                'backward_reachable': bwd_ok,
            },
        },
        'minute_trace': _run_minute_trace(_WAFINET, series, cfg, 16, 4, 3),
    }
    for s in _SEEDS:
        out[f'train_{s}'] = _run_train_branch(_WAFINET, series, cfg, s, 16, 4, 3, 1, 1)
    return out


def _wafinet_ctrl_branches(series: list[float]) -> dict:
    import torch

    cfg = dict(
        time_input_size=4, quality_input_size=3, output_features=1, hidden_size=32,
        pred_len=1, wavelet='db4', tcn_layers=2, kernel_sizes=[3, 5, 7], dropout=0.0,
    )
    m = _build_model(_WAFINET_CTRL, cfg, _SEED).eval()
    init_sha = _weights_sha256(m)
    xt_even_l, qv_l = _build_control_and_quality(series, 16, 4, 3, 2, _SEED)
    xt_odd_l, _ = _build_control_and_quality(series, 15, 4, 3, 2, _SEED + 5)
    qv_pert_l = [[v * 100.0 + 37.0 for v in row] for row in qv_l]
    xt_shift_l = [[[v + 1.5 for v in row] for row in win] for win in xt_even_l]

    xt_e = torch.tensor(xt_even_l, dtype=torch.float32, requires_grad=True)
    y_omit = m(xt_e, None)
    y_omit.sum().backward()
    ig_t = xt_e.grad.detach()
    bwd_ok = bool(torch.isfinite(ig_t).all() and ig_t.abs().max().item() > 0.0)
    assert bwd_ok, 'WaFiNetControlOnly backward unreachable'
    with torch.no_grad():
        y_orig = m(xt_e.detach(), torch.tensor(qv_l, dtype=torch.float32))
        y_pert = m(xt_e.detach(), torch.tensor(qv_pert_l, dtype=torch.float32))
        y_odd = m(torch.tensor(xt_odd_l, dtype=torch.float32), None)
        y_shift = m(torch.tensor(xt_shift_l, dtype=torch.float32), None)
        d_omit = float((y_omit.detach() - y_orig).abs().max().item())
        d_pert = float((y_pert - y_orig).abs().max().item())
        sens = float((y_shift - y_orig).abs().max().item())
        assert d_omit == 0.0 and d_pert == 0.0 and sens > 1e-6

    out = {
        'contract': {
            'inputs': {
                'config': cfg,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x_time_even': xt_even_l,
                'x_time_odd': xt_odd_l,
                'x_time_shifted': xt_shift_l,
                'x_quality': qv_l,
                'x_quality_perturbed': qv_pert_l,
            },
            'outputs': {
                'initial_weights_sha256': init_sha,
                'output_omitted': y_omit.detach().tolist(),
                'output_orig': y_orig.tolist(),
                'output_perturbed': y_pert.tolist(),
                'omitted_vs_orig_max_diff': d_omit,
                'perturbed_vs_orig_max_diff': d_pert,
                'output_odd': y_odd.tolist(),
                'output_shifted_time': y_shift.tolist(),
                'control_sensitivity': sens,
                'x_time_grad': ig_t.tolist(),
                'backward_reachable': bwd_ok,
            },
        },
        'minute_trace': _run_minute_trace(_WAFINET_CTRL, series, cfg, 16, 4, 3),
    }
    for s in _SEEDS:
        out[f'train_{s}'] = _run_train_branch(_WAFINET_CTRL, series, cfg, s, 16, 4, 3, 1, 1)
    return out


def _wafinet_v2_branches(series: list[float]) -> dict:
    import torch
    from industrytslib.models.time_series.fusionmodel import WaFiNetV2

    cfg = dict(
        time_input_size=4, quality_input_size=3, output_features=1, hidden_size=32,
        pred_len=1, wavelet='db4', tcn_layers=2, kernel_sizes=[3, 5, 7], mlp_layers=2,
        dropout=0.0, norm_type='group', use_quality_anchor=True, use_window_revin=True,
    )
    m = _build_model(_WAFINET_V2, cfg, _SEED).eval()
    init_sha = _weights_sha256(m)
    xt_even_l, qv_l = _build_control_and_quality(series, 16, 4, 3, 2, _SEED)
    xt_odd_l, _ = _build_control_and_quality(series, 15, 4, 3, 2, _SEED + 11)
    xt_const_l = [[[2.5] * 4 for _ in range(16)] for _ in range(2)]
    xt_e = torch.tensor(xt_even_l, dtype=torch.float32, requires_grad=True)
    qv = torch.tensor(qv_l, dtype=torch.float32, requires_grad=True)
    y_def = m(xt_e, qv)
    _assert_finite('WaFiNetV2/default', y_def)
    y_def.sum().backward()
    ig_t = xt_e.grad.detach()
    ig_q = qv.grad.detach()
    bwd_ok = bool(torch.isfinite(ig_t).all() and torch.isfinite(ig_q).all() and ig_t.abs().max().item() > 0.0 and ig_q.abs().max().item() > 0.0)
    assert bwd_ok, 'WaFiNet/WaFiNetV2 backward unreachable'
    with torch.no_grad():
        attn = m.get_attention_weights()
        y_odd = m(torch.tensor(xt_odd_l, dtype=torch.float32), qv.detach())
        y_const = m(torch.tensor(xt_const_l, dtype=torch.float32), qv.detach())
        const_ok = bool(torch.isfinite(y_const).all().item())
        assert const_ok
        y_layer = _build_model(_WAFINET_V2, dict(cfg, norm_type='layer'), _SEED + 13).eval()(xt_e.detach(), qv.detach())
        y_batch = _build_model(_WAFINET_V2, dict(cfg, norm_type='batch'), _SEED + 14).eval()(xt_e.detach(), qv.detach())
        y_no_anc = _build_model(_WAFINET_V2, dict(cfg, use_quality_anchor=False), _SEED + 15).eval()(xt_e.detach(), qv.detach())
        y_no_rev = _build_model(_WAFINET_V2, dict(cfg, use_window_revin=False), _SEED + 16).eval()(xt_e.detach(), qv.detach())
        cfg_fb = dict(cfg, norm_type='batch', use_quality_anchor=False, use_window_revin=False)
        m_fb = _build_model(_WAFINET_V2, cfg_fb, _SEED + 17).eval()
        y_fb = m_fb(xt_e.detach(), qv.detach())
        cfg_v1 = {k: v for k, v in cfg_fb.items() if k not in ('norm_type', 'use_quality_anchor', 'use_window_revin')}
        m_v1 = _build_model(_WAFINET, cfg_v1, _SEED + 17).eval()
        m_v1.load_state_dict(m_fb.state_dict(), strict=True)
        y_v1 = m_v1(xt_e.detach(), qv.detach())
        eq_diff = float((y_fb - y_v1).abs().max().item())
        assert eq_diff == 0.0

    try:
        WaFiNetV2(dict(cfg, norm_type='unknown'))
        bad_norm_err = 'accepted'
    except Exception as e:
        bad_norm_err = type(e).__name__
    assert bad_norm_err == 'ValueError'

    out = {
        'contract': {
            'inputs': {
                'config': cfg,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'init_seed_layer': _SEED + 13,
                'init_seed_batch': _SEED + 14,
                'init_seed_no_anchor': _SEED + 15,
                'init_seed_no_revin': _SEED + 16,
                'init_seed_fallback': _SEED + 17,
                'x_time_even': xt_even_l,
                'x_time_odd': xt_odd_l,
                'x_time_const': xt_const_l,
                'x_quality': qv_l,
            },
            'outputs': {
                'initial_weights_sha256': init_sha,
                'output_default': y_def.detach().tolist(),
                'output_odd': y_odd.tolist(),
                'output_layer': y_layer.tolist(),
                'output_batch': y_batch.tolist(),
                'output_no_anchor': y_no_anc.tolist(),
                'output_no_revin': y_no_rev.tolist(),
                'output_fallback': y_fb.tolist(),
                'equiv_wafinet_max_diff': eq_diff,
                'const_channel_all_finite': const_ok,
                'const_channel_output': y_const.tolist(),
                'invalid_norm_type_error': bad_norm_err,
                'temporal_attention': attn['temporal'].tolist(),
                'channel_attention': attn['channel'].tolist(),
                'x_time_grad': ig_t.tolist(),
                'x_quality_grad': ig_q.tolist(),
                'backward_reachable': bwd_ok,
            },
        },
        'minute_trace': _run_minute_trace(_WAFINET_V2, series, cfg, 16, 4, 3),
    }
    for s in _SEEDS:
        out[f'train_{s}'] = _run_train_branch(_WAFINET_V2, series, cfg, s, 16, 4, 3, 1, 1)
    return out


def legacy_checkpoint(name: str, inputs: dict) -> bytes:
    model = _build_model(name, inputs['config'], int(inputs['init_seed']))
    return _checkpoint_bytes(model)


def generate(series: list[float]) -> dict:
    return {
        _OAMNET: _oamnet_branches(series),
        _WAFINET: _wafinet_branches(series),
        _WAFINET_CTRL: _wafinet_ctrl_branches(series),
        _WAFINET_V2: _wafinet_v2_branches(series),
    }
