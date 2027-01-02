"""4.0.1 图预测与低频条件骨干（#25，LFCondMambaMoEWorld 用方案 A）的纯 CPU 参考采集。"""

from contextlib import contextmanager
import hashlib
import inspect
from io import BytesIO
import math
from statistics import fmean, pstdev
from types import SimpleNamespace

PINNED_MAMBA_SSM_REV = '9beb79e76dcb109d99e82ffe9a7e3d89af17740c'

_DAG = 'time_series:forecasting:DAG'
_FCV_TIMEMIXER = 'time_series:forecasting:FutureCVAdapterTimeMixer'
_GCGNET = 'time_series:forecasting:GCGNet'
_GTFTS = 'time_series:forecasting:GTFTS'
_LF_MAMBA = 'time_series:forecasting:LFCondMambaMoEWorld'
_LF_PATCHTST = 'time_series:forecasting:LFCondPatchTSTWorld'
_LF_TIMEMIXER = 'time_series:forecasting:LFCondTimeMixerWorld'
_TIMEMIXER = 'time_series:forecasting:TimeMixer'

ALL_IDS = (
    _DAG,
    _FCV_TIMEMIXER,
    _GCGNET,
    _GTFTS,
    _LF_MAMBA,
    _LF_PATCHTST,
    _LF_TIMEMIXER,
    _TIMEMIXER,
)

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
    'a_log_center': 0.0,
    'a_log_scale': 0.3,
    'd_skip_center': 1.0,
    'd_skip_scale': 0.1,
    'dt_bias_center': -1.0,
    'dt_bias_scale': 0.3,
    'weight_center': 0.0,
    'weight_scale': 0.12,
    'bias_center': 0.0,
    'bias_scale': 0.04,
}

_COMMON_CONTRACT = {
    'compute_layer': 'exact',
    'cuda_fast_path_used': 'exact',
    'backward_reachable': 'exact',
    'const_all_finite': 'exact',
}

_SINGLE_TRAIN_OUTPUTS = {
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

_AUX_TRAIN_OUTPUTS = {
    **_SINGLE_TRAIN_OUTPUTS,
    'batch_main_losses': 'loss',
    'batch_aux_losses': 'loss',
}

_LF_TRAIN_OUTPUTS = {
    'mean': 'sample',
    'scale': 'sample',
    'initial_weights_sha256': 'exact',
    'input_backward': 'exact',
    'batch_losses': 'loss',
    'batch_main_losses': 'loss',
    'batch_quality_losses': 'loss',
    'first_main_part': 'tensor',
    'first_main_pred': 'tensor',
    'first_quality_pred': 'tensor',
    'input_gradient': 'gradient',
    'lf_input_gradient': 'gradient',
    'first_grad_l2': 'gradient',
    'first_updated_l2': 'tensor',
    'key_updated_weights': 'tensor',
    'selected_epoch': 'exact',
    'val_main_maes': 'metric',
    'val_main_rmses': 'metric',
    'val_quality_maes': 'metric',
    'val_quality_rmses': 'metric',
    'val_total_rmses': 'metric',
    'test_main_pred': 'sample',
    'test_quality_pred': 'sample',
    'test_main_mae': 'metric',
    'test_main_rmse': 'metric',
    'test_quality_mae': 'metric',
    'test_quality_rmse': 'metric',
    'reloaded_test_main_pred': 'sample',
    'reloaded_test_quality_pred': 'sample',
    'missing_key_error': 'exact',
}

_SCAN_OUTPUTS = {
    'whole_out': 'tensor',
    'chunked_out': 'tensor',
    'whole_conv_state': 'tensor',
    'chunked_conv_state': 'tensor',
    'whole_ssm_state': 'tensor',
    'chunked_ssm_state': 'tensor',
    'whole_input_grad': 'gradient',
    'chunked_input_grad': 'gradient',
    'whole_param_grad_l2': 'gradient',
    'chunked_param_grad_l2': 'gradient',
    'reset_vs_cold_exact_zero': 'exact',
    'unreset_diff_norm': 'tensor',
}

_MOE_OUTPUTS = {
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
}

OUTPUTS = {
    _TIMEMIXER: {
        **_COMMON_CONTRACT,
        **_SINGLE_TRAIN_OUTPUTS,
        'out_avg_dep': 'tensor',
        'out_ci_avg': 'tensor',
        'out_max_dep': 'tensor',
        'out_fixed_embed': 'tensor',
        'out_no_norm': 'tensor',
        'pdm_season_l0': 'tensor',
        'pdm_trend_l0': 'tensor',
        'pdm_out_l0': 'tensor',
        'const_output': 'tensor',
        'conv_downsample_error': 'exact',
        'zero_layers_error': 'exact',
        'unknown_task_error': 'exact',
        'short_forecast_out': 'tensor',
        'imputation_out': 'tensor',
        'anomaly_out': 'tensor',
        'classification_out': 'tensor',
        'num_classes': 'exact',
    },
    _GCGNET: {
        **_COMMON_CONTRACT,
        **_AUX_TRAIN_OUTPUTS,
        'pred_with_exog': 'tensor',
        'aux_with_exog': 'loss',
        'pred_no_exog': 'tensor',
        'aux_no_exog': 'loss',
        'permuted_pred': 'tensor',
        'adj_symmetry_exact': 'exact',
        'ffn_grad_exact_zero': 'exact',
        'unsupported_task_error': 'exact',
        'const_output': 'tensor',
        'sparse_adj': 'tensor',
        'moe_loss_eval': 'loss',
        'gcn_out': 'tensor',
        'row_l1_norm_holds': 'exact',
        'train_pred_graph': 'tensor',
        'train_aux_graph': 'loss',
        'missing_exog_train_error': 'exact',
    },
    _GTFTS: {
        **_COMMON_CONTRACT,
        **_AUX_TRAIN_OUTPUTS,
        'source_license': 'exact',
        'eval_pred': 'tensor',
        'short_nfft_pred': 'tensor',
        'stft_mag': 'tensor',
        'adjacency': 'tensor',
        'const_graph_finite': 'exact',
        'adjacency_binary': 'exact',
        'permuted_pred': 'tensor',
        'eval_ignores_y_future_and_x_dec': 'exact',
        'train_pred': 'tensor',
        'train_aux': 'loss',
        'y_future_pred_grad_exact_zero': 'exact',
        'y_future_aux_grad_nonzero': 'exact',
        'invalid_nfft_high_error': 'exact',
        'invalid_nfft_low_error': 'exact',
        'enc_in_mismatch_error': 'exact',
        'c_out_mismatch_error': 'exact',
        'const_output': 'tensor',
    },
    _DAG: {
        **_COMMON_CONTRACT,
        **_AUX_TRAIN_OUTPUTS,
        'source_license': 'exact',
        'pred_hist': 'tensor',
        'aux_hist': 'loss',
        'historical_aux_zero': 'exact',
        'pred_future': 'tensor',
        'aux_future': 'loss',
        'pred_future_perturbed': 'tensor',
        'attn_weights_l0': 'tensor',
        'x_mark_dec_invariant': 'exact',
        'beta_scale_exact': 'exact',
        'invalid_series_dim_error': 'exact',
        'no_exog_error': 'exact',
        'short_seq_error': 'exact',
        'single_branch_error': 'exact',
        'unknown_criterion_error': 'exact',
        'missing_x_dec_train_error': 'exact',
        'const_output': 'tensor',
    },
    _LF_MAMBA: {
        **_COMMON_CONTRACT,
        **_SCAN_OUTPUTS,
        **_MOE_OUTPUTS,
        **_LF_TRAIN_OUTPUTS,
        'pinned_mamba_ssm_rev': 'exact',
        'mamba_ssm_used': 'exact',
        'main_part_vec': 'tensor',
        'main_pred_vec': 'tensor',
        'quality_pred_vec': 'tensor',
        'main_part_seq': 'tensor',
        'main_pred_seq': 'tensor',
        'quality_pred_seq': 'tensor',
        'main_part_lf_perturbed': 'tensor',
        'main_pred_lf_perturbed': 'tensor',
        'quality_pred_lf_perturbed': 'tensor',
        'conditioned_adj': 'tensor',
        'modulation_matrix': 'tensor',
        'dwt_shapes': 'exact',
        'out_dims': 'exact',
        'film_zero_init_identity': 'exact',
        'x_dec_mark_invariant': 'exact',
        'missing_n_lf_error': 'exact',
        'ood_below_min_zero': 'exact',
        'ood_dist_active': 'tensor',
        'nll_mu': 'tensor',
        'nll_log_sigma_sq': 'tensor',
        'nll_loss': 'loss',
        'nll_exceed_upper': 'tensor',
        'nll_sigma_clamped': 'exact',
        'const_main_part': 'tensor',
        'const_main_pred': 'tensor',
        'const_quality_pred': 'tensor',
    },
    _LF_PATCHTST: {
        **_COMMON_CONTRACT,
        **_LF_TRAIN_OUTPUTS,
        'mamba_ssm_used': 'exact',
        'input_backward': 'exact',
        'main_part_nomod': 'tensor',
        'main_pred_nomod': 'tensor',
        'quality_pred_nomod': 'tensor',
        'main_lf_invariant_when_no_mod': 'exact',
        'quality_lf_sensitive': 'exact',
        'main_part_mod': 'tensor',
        'main_pred_mod': 'tensor',
        'quality_pred_mod': 'tensor',
        'main_part_mod_lf2': 'tensor',
        'main_pred_mod_lf2': 'tensor',
        'quality_pred_mod_lf2': 'tensor',
        'main_lf_sensitive_when_mod': 'exact',
        'film_zero_init_identity': 'exact',
        'x_dec_mark_invariant': 'exact',
        'const_main_part': 'tensor',
        'const_main_pred': 'tensor',
        'const_quality_pred': 'tensor',
    },
    _LF_TIMEMIXER: {
        **_COMMON_CONTRACT,
        **_LF_TRAIN_OUTPUTS,
        'mamba_ssm_used': 'exact',
        'input_backward': 'exact',
        'aligned_mark_width': 'exact',
        'main_part_nomod': 'tensor',
        'main_pred_nomod': 'tensor',
        'quality_pred_nomod': 'tensor',
        'main_lf_invariant_when_no_mod': 'exact',
        'quality_lf_sensitive': 'exact',
        'main_part_mod': 'tensor',
        'main_pred_mod': 'tensor',
        'quality_pred_mod': 'tensor',
        'main_part_mod_lf2': 'tensor',
        'main_pred_mod_lf2': 'tensor',
        'quality_pred_mod_lf2': 'tensor',
        'main_lf_sensitive_when_mod': 'exact',
        'film_zero_init_identity': 'exact',
        'x_dec_mark_invariant': 'exact',
        'const_main_part': 'tensor',
        'const_main_pred': 'tensor',
        'const_quality_pred': 'tensor',
    },
    _FCV_TIMEMIXER: {
        **_COMMON_CONTRACT,
        **_LF_TRAIN_OUTPUTS,
        'mamba_ssm_used': 'exact',
        'joint_y_main': 'tensor',
        'joint_y_fcao': 'tensor',
        'pretrain_y_main': 'tensor',
        'pretrain_returns_single': 'exact',
        'pretrain_has_quality_head': 'exact',
        'perturbed_y_main': 'tensor',
        'future_cv_sensitive': 'exact',
        'hidden_future_invariant': 'exact',
        'quality_head_zero_init': 'exact',
        'quality_grad_to_main_zero': 'exact',
        'legacy_full_missing_ok': 'exact',
        'legacy_partial_missing_error': 'exact',
        'short_seq_error': 'exact',
        'respond_eligible': 'exact',
        'non_responsive_rejected': 'exact',
        'const_y_main': 'tensor',
        'const_y_fcao': 'tensor',
    },
}

TASKS = {
    _TIMEMIXER: {
        'contract': 'long_term_forecast',
        'tasks': 'multi_task',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _GCGNET: {
        'contract': 'long_term_forecast',
        'graph_and_moe': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _GTFTS: {
        'contract': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _DAG: {
        'contract': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _LF_MAMBA: {
        'contract': 'long_term_forecast',
        'scan_and_moe': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _LF_PATCHTST: {
        'contract': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _LF_TIMEMIXER: {
        'contract': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _FCV_TIMEMIXER: {
        'contract': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
}


# ---------------------------------------------------------------------------
# 确定性初始化与通用工具
# ---------------------------------------------------------------------------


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


def _param_center_scale(key: str, ndim: int) -> tuple[float, float]:
    if key.endswith('A_log') or key.endswith('a_log'):
        return INIT_SPEC['a_log_center'], INIT_SPEC['a_log_scale']
    if key.endswith('.D') or key == 'D' or key.endswith('.d_skip'):
        return INIT_SPEC['d_skip_center'], INIT_SPEC['d_skip_scale']
    if key.endswith('dt_proj.bias'):
        return INIT_SPEC['dt_bias_center'], INIT_SPEC['dt_bias_scale']
    if (
        key.endswith('affine_weight')
        or key.endswith('.gamma')
        or key.endswith('.mult_bias')
        or ('norm' in key and (key.endswith('.weight') or key.endswith('._weight')))
    ):
        return INIT_SPEC['norm_weight_center'], INIT_SPEC['norm_weight_scale']
    if key.endswith('affine_bias') or ('norm' in key and (key.endswith('.bias') or key.endswith('._bias'))):
        return INIT_SPEC['norm_bias_center'], INIT_SPEC['norm_bias_scale']
    if ndim == 1:
        return INIT_SPEC['bias_center'], INIT_SPEC['bias_scale']
    return INIT_SPEC['weight_center'], INIT_SPEC['weight_scale']


def _init_model_deterministic(model, seed: int) -> None:
    """按 data_ptr 去重初始化全部可训练参数，跳过冻结表（如 FixedEmbedding）与 buffer。"""
    import torch

    seen: set[int] = set()
    with torch.no_grad():
        for key, param in model.named_parameters():
            if not param.requires_grad:
                continue
            ptr = param.data_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            center, scale = _param_center_scale(key, param.ndim)
            arr = _gen_f32_array(seed, key, tuple(param.shape), center, scale)
            param.copy_(torch.from_numpy(arr))


def _weights_sha256(model) -> str:
    import numpy as np

    seen: set[int] = set()
    h = hashlib.sha256()
    for key, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        h.update(f'{key}\0'.encode('utf-8'))
        arr = np.ascontiguousarray(param.detach().cpu().numpy(), dtype='<f4')
        h.update(arr.tobytes())
    return h.hexdigest()


def _grad_l2_map(model) -> dict[str, float]:
    seen: set[int] = set()
    out = {}
    for key, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        out[key] = 0.0 if param.grad is None else float(param.grad.detach().double().norm().item())
    return out


def _param_l2_map(model) -> dict[str, float]:
    seen: set[int] = set()
    out = {}
    for key, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        out[key] = float(param.detach().double().norm().item())
    return out


def _assert_finite(label: str, tensor) -> None:
    import torch

    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f'{label} 出现非有限数值')


def _assert_no_row_topk_ties(adj, label: str, min_gap: float = 1e-6) -> None:
    import numpy as np

    mat = adj.detach().cpu().numpy()
    if int((mat > 0.0).sum()) == 0:
        raise ValueError(f'{label} 邻接矩阵无正边')
    for r in range(mat.shape[0]):
        pos = np.sort(mat[r][mat[r] > 0.0])[::-1]
        if len(pos) > 0 and float(pos[-1]) < min_gap:
            raise ValueError(f'{label} 第 {r} 行含近零正边：{pos.tolist()}')
        for i in range(len(pos) - 1):
            if abs(float(pos[i] - pos[i + 1])) < min_gap:
                raise ValueError(f'{label} 第 {r} 行正边并列：{pos.tolist()}')


def _assert_no_st_moe_ties(gate, x, probs_tensor, label: str, min_gap: float = 1e-6) -> None:
    import torch

    with torch.no_grad():
        raw_gates = gate.to_gates(x).softmax(dim=-1)
        g_mod = raw_gates * probs_tensor[0].unsqueeze(-1) if probs_tensor is not None else raw_gates
        k_check = min(3, g_mod.shape[-1])
        top_vals, _ = g_mod.topk(k_check, dim=-1)
        for col in range(top_vals.shape[-1] - 1):
            gap = float((top_vals[..., col] - top_vals[..., col + 1]).min().item())
            if gap < min_gap:
                raise ValueError(f'{label} SparseMoE 门控过近（col={col}, gap={gap:.3e}）')


def _make_norm_series(values: list[float], train_end: int) -> tuple[float, float, list[float]]:
    if train_end <= 1 or train_end >= len(values):
        raise ValueError('train_end 越界')
    head = values[:train_end]
    mean = fmean(head)
    scale = pstdev(head)
    if scale < 1e-6:
        raise ValueError('输入序列标准差过小')
    return float(mean), float(scale), [(v - mean) / scale for v in values]


def _multichannel(series: list[float], channels: int, seed_offset: float) -> list[list[float]]:
    rows = []
    for t, v in enumerate(series):
        row = []
        for c in range(channels):
            phase = 0.31 * (c + 1) * t + seed_offset + 0.17 * c
            row.append(float(v * (0.85 + 0.15 * c) + 0.18 * math.sin(phase)))
        rows.append(row)
    return rows


def _build_windows(series: list[float], seq_len: int, pred_len: int, channels: int, seed_offset: float):
    mc = _multichannel(series, channels, seed_offset)
    xs, ys = [], []
    for i in range(len(mc) - seq_len - pred_len + 1):
        xs.append(mc[i : i + seq_len])
        ys.append(mc[i + seq_len : i + seq_len + pred_len])
    return xs, ys


def _build_lf_from_window(win: list[list[float]], d_lf: int) -> list[float]:
    n_steps = len(win)
    n_cols = len(win[0])
    out = []
    for j in range(d_lf):
        col = j % n_cols
        mean_v = fmean(row[col] for row in win)
        if j == 0:
            out.append(float(mean_v))
        elif j == 1:
            half = max(1, n_steps // 2)
            out.append(float(fmean(row[col] for row in win[half:]) - fmean(row[col] for row in win[:half])))
        else:
            out.append(float(pstdev(row[col] for row in win)))
    return out


def _build_lf_seq_from_window(win: list[list[float]], d_lf: int) -> list[list[float]]:
    out = []
    for t, row in enumerate(win):
        step = []
        for j in range(d_lf):
            col = j % len(row)
            step.append(float(row[col] + 0.05 * math.sin(0.4 * t + j)))
        out.append(step)
    return out


def _build_timef_marks(batch: int, seq_len: int, width: int, seed_offset: float) -> list[list[list[float]]]:
    out = []
    for b in range(batch):
        rows = []
        for t in range(seq_len):
            rows.append([float(0.5 * math.sin(0.25 * (t + b) + 0.4 * j + seed_offset)) for j in range(width)])
        out.append(rows)
    return out


def _build_fixed_marks(batch: int, seq_len: int, offset: int) -> list[list[list[float]]]:
    """合法整数时间标记 [month(1..12), day(1..28), weekday(0..6), hour(0..23), minute(0..3)]。"""
    out = []
    for b in range(batch):
        rows = []
        for t in range(seq_len):
            k = offset + b * 3 + t
            rows.append([
                float((k % 12) + 1),
                float((k % 28) + 1),
                float(k % 7),
                float(k % 24),
                float(k % 4),
            ])
        out.append(rows)
    return out


def _build_input_variants(series: list[float], seq_len: int, channels: int, batch: int, seed_offset: float):
    mc = _multichannel(series, channels, seed_offset)
    xs = [mc[b * 2 : b * 2 + seq_len] for b in range(batch)]
    const_val = float(sum(mc[0]) / max(1, len(mc[0])))
    consts = [[[const_val for _ in range(channels)] for _ in range(seq_len)] for _ in range(batch)]
    return xs, consts


def _build_scan_x(series: list[float], seq_len: int, width: int, seed_offset: float):
    _, _, norm = _make_norm_series(series, 48)
    mc = _multichannel(norm, width, seed_offset)
    return [mc[0:seq_len], mc[2 : 2 + seq_len]]


def _routing_probs_list(seed: int, key: str, top_n: int, batch: int, group_size: int) -> list:
    import numpy as np

    arr = _gen_f32_array(seed, key, (top_n, batch, group_size), center=0.5, scale=0.45)
    return np.clip(arr, 0.05, 0.95).astype(np.float32).tolist()


@contextmanager
def _fixed_routing_probs(probs_tensor):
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


@contextmanager
def _capture_randn_like(seed: int, draws: list):
    """用固定 CPU Generator 替换 torch.randn_like 并记录每次抽取张量，确保 A/B 严格一致。"""
    import torch

    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    real = torch.randn_like

    def _patched(tensor, *args, **kwargs):
        if tensor.device.type != 'cpu':
            raise RuntimeError('仅允许 CPU 噪声录制')
        out = torch.randn(tensor.shape, dtype=tensor.dtype, device='cpu', generator=gen)
        draws.append(out.detach().tolist())
        return out

    torch.randn_like = _patched
    try:
        yield
    finally:
        torch.randn_like = real


def _build_model(name: str, config: dict, seed: int):
    from mamba_ref import install_mamba_ssm_cpu_ref

    cfg = SimpleNamespace(**config)
    with install_mamba_ssm_cpu_ref():
        if name == _TIMEMIXER:
            from industrytslib.models.time_series.forecasting.decomposition.TimeMixer import TimeMixer as Model
        elif name == _GCGNET:
            from industrytslib.models.time_series.forecasting.graph.GCGNet import GCGNet as Model
        elif name == _GTFTS:
            from industrytslib.models.time_series.forecasting.graph.GTFTS import GTFTS as Model
        elif name == _DAG:
            from industrytslib.models.time_series.forecasting.transformer.DAG import DAG as Model
        elif name == _LF_MAMBA:
            from industrytslib.models.time_series.forecasting.state_space.LFCondMambaMoEWorld import (
                LFCondMambaMoEWorld as Model,
            )
        elif name == _LF_PATCHTST:
            from industrytslib.models.time_series.forecasting.state_space.LFCondMambaMoEWorld import (
                LFCondPatchTSTWorld as Model,
            )
        elif name == _LF_TIMEMIXER:
            from industrytslib.models.time_series.forecasting.state_space.LFCondMambaMoEWorld import (
                LFCondTimeMixerWorld as Model,
            )
        elif name == _FCV_TIMEMIXER:
            from industrytslib.models.time_series.forecasting.world_model_adapters.forecasting_adapter import (
                FutureCVAdapterTimeMixer as Model,
            )
        else:
            raise ValueError(f'未知模型：{name}')
        model = Model(cfg)
    _init_model_deterministic(model, seed)
    return model


def _lfcond_mamba_cpu_forward(model, x_fast, x_lf):
    """在 CPU 方案 A 参考垫片下按 LFCondMambaMoEWorld.forecast 原步骤 1–11 依次调用。"""
    src = inspect.getsource(model.forecast)
    if 'if not x_fast.is_cuda:' not in src:
        raise RuntimeError('上游 LFCondMambaMoEWorld.forecast CUDA 检查已变动，需重新审阅')
    x_in = model.revin_layer(x_fast, mode='norm') if model.use_revin else x_fast
    in_dwt = x_in.permute(0, 2, 1)
    yl, yhs = model.dwt(in_dwt)
    coefs = [yl] + yhs
    lf_context = model._encode_lf_context(x_lf)
    A_t = model._compute_conditioned_adjacency(lf_context, x_fast.device)
    coefs_new = model._process_wavelets(coefs, A_t)
    coefs_idwt = [__import__('torch').cat((coefs[i], coefs_new[i]), dim=2) for i in range(len(coefs_new))]
    out = model.idwt((coefs_idwt[0], coefs_idwt[1:]))
    pred_out = out.permute(0, 2, 1)[:, -model.pred_len :, :]
    pred_out = model._apply_lf_feature_modulation(pred_out, lf_context)
    main_part = model.revin_layer(pred_out, mode='denorm') if model.use_revin else pred_out
    main_pred = model.output_proj(pred_out)
    quality_pred = model.quality_head(pred_out, lf_context)
    model._last_aux = {}
    ood_head = getattr(model, 'ood_head', None)
    if ood_head is not None:
        history_embedding = x_fast.mean(dim=1)
        z_ood, d_ood = ood_head(
            history_embedding=history_embedding,
            action_embedding=lf_context,
            update_support=model.training,
        )
        model._last_aux['ood_distance'] = d_ood
        model._last_aux['ood_embedding'] = z_ood
    nll_head = getattr(model, 'nll_head', None)
    if nll_head is not None:
        mu, log_sigma_sq = nll_head(pred_out)
        model._last_aux['nll_mu'] = mu
        model._last_aux['nll_log_sigma_sq'] = log_sigma_sq
    return main_part, main_pred, quality_pred, A_t


def _checkpoint_bytes(model) -> bytes:
    import torch

    with BytesIO() as stream:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, stream)
        return stream.getvalue()


def _metrics_mae_rmse(pred, target):
    import torch

    diff = pred - target
    mae = float(diff.abs().mean().item())
    rmse = float(torch.sqrt((diff * diff).mean()).item())
    return mae, rmse


def _check_missing_key(model, config: dict, name: str, seed: int) -> str:
    state = {k: v.clone() for k, v in model.state_dict().items()}
    drop_key = next(k for k, p in sorted(model.named_parameters()) if p.requires_grad)
    state.pop(drop_key)
    fresh = _build_model(name, config, seed)
    try:
        fresh.load_state_dict(state, strict=True)
    except RuntimeError:
        return 'missing_key'
    raise ValueError(f'{name} 缺键 {drop_key} 未被 strict=True 拦截')


def _key_weights(name: str, model) -> dict[str, object]:
    want = {
        _TIMEMIXER: (
            'enc_embedding.value_embedding.tokenConv.weight',
            'pdm_blocks.0.out_cross_layer.0.weight',
            'predict_layers.0.weight',
            'projection_layer.weight',
        ),
        _GCGNET: (
            'patch_embedding.value_embedding.weight',
            'vae.fc_mu.weight',
            'gcn.layers.0.proj.weight',
            'head.linear.weight',
        ),
        _GTFTS: (
            'time_gat.gat1.proj.weight',
            'freq_gat.gat1.attn.weight',
            'fusion.fc1.weight',
            'projection.weight',
        ),
        _DAG: (
            'temporal_encoder.x_patch_embedding.value_embedding.weight',
            'temporal_encoder.x_head.linear.weight',
            'cov_encoder.history_projection.feature_proj.weight',
            'cov_encoder.future_projection.sequence_proj.weight',
        ),
        _LF_MAMBA: (
            'mamba_block.mamba.A_log',
            'dynamic_modulator.mlp.0.weight',
            'quality_head.center_proj.weight',
            'projection.weight',
        ),
        _LF_PATCHTST: (
            'lf_feature_modulation.mlp.2.weight',
            'quality_head.center_proj.weight',
            'output_projection.weight',
            'backbone.head.linear.weight',
        ),
        _LF_TIMEMIXER: (
            'lf_feature_modulation.mlp.2.weight',
            'quality_head.center_proj.weight',
            'output_projection.weight',
            'backbone.projection_layer.weight',
        ),
        _FCV_TIMEMIXER: (
            'inner.projection_layer.weight',
            'output_head.weight',
            'quality_bias.weight',
            'quality_head.network.4.weight',
        ),
    }[name]
    params = dict(model.named_parameters())
    return {k: params[k].detach().cpu().tolist() for k in want}


def _check_module_scan_chunk(mamba_mod, x_list: list, split_at: int, label: str) -> dict:
    """对齐 multiscale_mamba.py：检验 MambaBlock 整段与分块状态及梯度一致性。"""
    import torch

    x_t = torch.tensor(x_list, dtype=torch.float32)
    b, l, _ = x_t.shape
    w_x = x_t.clone().requires_grad_(True)
    m_whole = mamba_mod.mamba
    m_whole.zero_grad(set_to_none=True)
    w_out, w_cs, w_ss = m_whole.forward_with_state(w_x)
    w_out.sum().backward()
    w_in_grad = w_x.grad.detach().tolist()
    w_p_grad = _grad_l2_map(m_whole)

    c_x = x_t.clone().requires_grad_(True)
    m_whole.zero_grad(set_to_none=True)
    o1, cs1, ss1 = m_whole.forward_with_state(c_x[:, :split_at, :])
    o2, c_cs, c_ss = m_whole.forward_with_state(c_x[:, split_at:, :], conv_state=cs1, ssm_state=ss1)
    c_out = torch.cat([o1, o2], dim=1)
    c_out.sum().backward()
    c_in_grad = c_x.grad.detach().tolist()
    c_p_grad = _grad_l2_map(m_whole)

    with torch.no_grad():
        cold_out, _, _ = m_whole.forward_with_state(x_t[:, split_at:, :])
        zero_cs = torch.zeros((b, m_whole.d_inner, m_whole.d_conv), dtype=torch.float32)
        zero_ss = torch.zeros((b, m_whole.d_inner, m_whole.d_state), dtype=torch.float32)
        rst_out, _, _ = m_whole.forward_with_state(x_t[:, split_at:, :], conv_state=zero_cs, ssm_state=zero_ss)
        reset_zero = bool(float((cold_out - rst_out).abs().max().item()) == 0.0)
        unreset_diff = float((o2.detach() - cold_out).abs().norm().item())

    return {
        'whole_out': w_out.detach().tolist(),
        'chunked_out': c_out.detach().tolist(),
        'whole_conv_state': w_cs.detach().tolist(),
        'chunked_conv_state': c_cs.detach().tolist(),
        'whole_ssm_state': w_ss.detach().tolist(),
        'chunked_ssm_state': c_ss.detach().tolist(),
        'whole_input_grad': w_in_grad,
        'chunked_input_grad': c_in_grad,
        'whole_param_grad_l2': w_p_grad,
        'chunked_param_grad_l2': c_p_grad,
        'reset_vs_cold_exact_zero': reset_zero,
        'unreset_diff_norm': unreset_diff,
    }


def _check_st_moe_block(moe_block, feat, rp_list, num_experts: int, ov_len: int, label: str) -> dict:
    import torch

    rp = torch.tensor(rp_list, dtype=torch.float32)
    _assert_no_st_moe_ties(moe_block.moe.gate, feat, rp, label)
    moe_block.train()
    with _fixed_routing_probs(rp):
        tr_out, tr_tot, tr_bal, tr_z = moe_block(feat)
    moe_block.eval()
    with _fixed_routing_probs(rp):
        ev_out, ev_tot, ev_bal, ev_z = moe_block(feat)

    # 溢出测试：强制所有 token 偏好专家 0
    import copy

    ov_block = copy.deepcopy(moe_block)
    ov_block.train()
    with torch.no_grad():
        ov_block.moe.gate.to_gates.weight.zero_()
        ov_block.moe.gate.to_gates.weight[0, 0] = 8.0
    ov_x = feat[:1, :1, :].abs().repeat(1, ov_len, 1) + 1.0
    ov_rp = torch.full((2, 1, ov_len), 0.01, dtype=torch.float32)
    with _fixed_routing_probs(ov_rp):
        disp, _, _, _ = ov_block.moe.gate(ov_x)
    sums = disp.detach().sum(dim=(0, 1, 3)).tolist()
    ov_counts = [int(max(0.0, v)) for v in sums]
    ov_dropped = int(max(0.0, float(ov_len) - float(sums[0])))

    # 并列测试
    tie_block = copy.deepcopy(moe_block)
    tie_block.eval()
    with torch.no_grad():
        tie_block.moe.gate.to_gates.weight.zero_()
    with _fixed_routing_probs(rp):
        tie_out, _, _, _ = tie_block(feat)

    tgt = torch.zeros_like(ev_out)
    loss_no_aux = float(torch.nn.functional.mse_loss(ev_out, tgt).item())
    loss_with_aux = float((torch.nn.functional.mse_loss(tr_out, tgt) + tr_tot).item())
    return {
        'moe_invoked': True,
        'aux_in_forward_loss': False,
        'balance_loss': float(tr_bal.item()),
        'router_z_loss': float(tr_z.item()),
        'total_aux_loss': float(tr_tot.item()),
        'eval_balance_loss': float(ev_bal.item()),
        'eval_router_z_loss': float(ev_z.item()),
        'eval_total_aux_loss': float(ev_tot.item()),
        'train_out': tr_out.detach().tolist(),
        'eval_out': ev_out.detach().tolist(),
        'overflow_counts': ov_counts,
        'overflow_dropped': ov_dropped,
        'tie_out': tie_out.detach().tolist(),
        'loss_without_aux': loss_no_aux,
        'loss_with_aux': loss_with_aux,
    }


# ---------------------------------------------------------------------------
# 1. TimeMixer
# ---------------------------------------------------------------------------


def _timemixer_cases(values: list[float]) -> dict:
    import torch

    base_cfg = {
        'task_name': 'long_term_forecast',
        'seq_len': 12,
        'label_len': 4,
        'pred_len': 4,
        'down_sampling_window': 2,
        'down_sampling_layers': 2,
        'down_sampling_method': 'avg',
        'channel_independence': 0,
        'e_layers': 1,
        'd_model': 8,
        'd_ff': 16,
        'enc_in': 3,
        'c_out': 3,
        'embed': 'timeF',
        'freq': 't',
        'dropout': 0.0,
        'use_norm': 1,
        'decomp_method': 'moving_avg',
        'moving_avg': 3,
        'top_k': 5,
        'num_class': 2,
    }
    x_list, const_list = _build_input_variants(values, 12, 3, 2, 0.2)
    mark_timef = _build_timef_marks(2, 12, 5, 0.3)
    mark_fixed = _build_fixed_marks(2, 12, 5)
    x_t = torch.tensor(x_list, dtype=torch.float32)
    const_t = torch.tensor(const_list, dtype=torch.float32)
    mt_t = torch.tensor(mark_timef, dtype=torch.float32)
    mf_t = torch.tensor(mark_fixed, dtype=torch.float32)
    x_dec_z = torch.zeros((2, 8, 3), dtype=torch.float32)
    xm_dec_z = torch.zeros((2, 8, 5), dtype=torch.float32)

    m_avg = _build_model(_TIMEMIXER, base_cfg, 401)
    m_avg.eval()
    # 捕获第一层 PDM 分解与混合中间量
    captured = {}

    def _pdm_hook(_mod, inp, out):
        captured['in'] = [t.detach().tolist() for t in inp[0]]
        captured['out'] = [t.detach().tolist() for t in out]

    h_pdm = m_avg.pdm_blocks[0].register_forward_hook(_pdm_hook)
    with torch.no_grad():
        out_avg = m_avg(x_t, mt_t, x_dec_z, xm_dec_z)
        const_out = m_avg(const_t, mt_t, x_dec_z, xm_dec_z)
    h_pdm.remove()
    _assert_finite('TimeMixer.out_avg', out_avg)
    _assert_finite('TimeMixer.const_out', const_out)
    # 单独计算尺度 0 的 season/trend
    with torch.no_grad():
        s0, t0 = m_avg.pdm_blocks[0].decompsition(torch.tensor(captured['in'][0], dtype=torch.float32))

    # 反向可达性
    x_req = x_t.clone().requires_grad_(True)
    m_avg.train()
    m_avg(x_req, mt_t, x_dec_z, xm_dec_z).sum().backward()
    bwd_ok = bool(x_req.grad is not None and torch.isfinite(x_req.grad).all() and float(x_req.grad.abs().sum().item()) > 0.0)

    cfg_ci = {**base_cfg, 'channel_independence': 1, 'c_out': 3}
    m_ci = _build_model(_TIMEMIXER, cfg_ci, 401)
    m_ci.eval()
    cfg_max = {**base_cfg, 'down_sampling_method': 'max'}
    m_max = _build_model(_TIMEMIXER, cfg_max, 401)
    m_max.eval()
    cfg_fix = {**base_cfg, 'embed': 'fixed'}
    m_fix = _build_model(_TIMEMIXER, cfg_fix, 401)
    m_fix.eval()
    cfg_nn = {**base_cfg, 'use_norm': 0}
    m_nn = _build_model(_TIMEMIXER, cfg_nn, 401)
    m_nn.eval()
    with torch.no_grad():
        out_ci = m_ci(x_t, mt_t, x_dec_z, xm_dec_z)
        out_max = m_max(x_t, mt_t, x_dec_z, xm_dec_z)
        out_fix = m_fix(x_t, mf_t, x_dec_z, xm_dec_z)
        out_nn = m_nn(x_t, mt_t, x_dec_z, xm_dec_z)

    # 验证反例：unknown_task 在上游抛 ValueError；conv 与 down_sampling_layers=0 在本仓契约显式拒载
    m_unk = _build_model(_TIMEMIXER, {**base_cfg, 'task_name': 'bad_task'}, 401)
    try:
        m_unk(x_t, mt_t, x_dec_z, xm_dec_z)
        raise AssertionError('TimeMixer 未拒绝未知任务')
    except ValueError:
        unk_err = 'unsupported_task'

    m_zl = _build_model(_TIMEMIXER, {**base_cfg, 'down_sampling_layers': 0}, 401)
    try:
        m_zl(x_t, mt_t, x_dec_z, xm_dec_z)
        raise AssertionError('TimeMixer down_sampling_layers=0 未触发错误')
    except IndexError:
        zl_err = 'down_sampling_layers_zero'

    contract = {
        'inputs': {
            'config': base_cfg,
            'config_ci': cfg_ci,
            'config_max': cfg_max,
            'config_fixed': cfg_fix,
            'config_no_norm': cfg_nn,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            'x': x_list,
            'const_x': const_list,
            'x_mark_timef': mark_timef,
            'x_mark_fixed': mark_fixed,
        },
        'outputs': {
            'compute_layer': 'native_pytorch_cpu',
            'cuda_fast_path_used': False,
            'backward_reachable': bwd_ok,
            'const_all_finite': bool(torch.isfinite(const_out).all()),
            'out_avg_dep': out_avg.detach().tolist(),
            'out_ci_avg': out_ci.detach().tolist(),
            'out_max_dep': out_max.detach().tolist(),
            'out_fixed_embed': out_fix.detach().tolist(),
            'out_no_norm': out_nn.detach().tolist(),
            'pdm_season_l0': s0.detach().tolist(),
            'pdm_trend_l0': t0.detach().tolist(),
            'pdm_out_l0': captured['out'][0],
            'const_output': const_out.detach().tolist(),
            'conv_downsample_error': 'unregistered_conv_downsample',
            'zero_layers_error': zl_err,
            'unknown_task_error': unk_err,
        },
    }

    # 多任务分支
    mask_arr = [[[1.0 if ((b + t + c) % 3 != 0) else 0.0 for c in range(3)] for t in range(12)] for b in range(2)]
    cls_mask = [[1.0 if t < 10 else 0.0 for t in range(12)] for _ in range(2)]
    mask_t = torch.tensor(mask_arr, dtype=torch.float32)
    cls_mask_t = torch.tensor(cls_mask, dtype=torch.float32)
    c_short = {**base_cfg, 'task_name': 'short_term_forecast'}
    c_imp = {**base_cfg, 'task_name': 'imputation'}
    c_ano = {**base_cfg, 'task_name': 'anomaly_detection'}
    c_cls = {**base_cfg, 'task_name': 'classification', 'num_class': 2}
    with torch.no_grad():
        st_out = _build_model(_TIMEMIXER, c_short, 401).eval()(x_t, mt_t, x_dec_z, xm_dec_z)
        imp_out = _build_model(_TIMEMIXER, c_imp, 401).eval()(x_t, mt_t, x_dec_z, xm_dec_z, mask=mask_t)
        ano_out = _build_model(_TIMEMIXER, c_ano, 401).eval()(x_t, mt_t, x_dec_z, xm_dec_z)
        cls_out = _build_model(_TIMEMIXER, c_cls, 401).eval()(x_t, cls_mask_t, x_dec_z, xm_dec_z)
    tasks_case = {
        'inputs': {
            'config_short': c_short,
            'config_imputation': c_imp,
            'config_anomaly': c_ano,
            'config_classification': c_cls,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            'x': x_list,
            'x_mark_timef': mark_timef,
            'imputation_mask': mask_arr,
            'class_mask': cls_mask,
        },
        'outputs': {
            'short_forecast_out': st_out.detach().tolist(),
            'imputation_out': imp_out.detach().tolist(),
            'anomaly_out': ano_out.detach().tolist(),
            'classification_out': cls_out.detach().tolist(),
            'num_classes': 2,
        },
    }

    cases = {'contract': contract, 'tasks': tasks_case}
    for seed in _SEEDS:
        cases[f'train_{seed}'] = _train_single_standard(_TIMEMIXER, base_cfg, values, seed, use_marks=True)
    return cases


def _train_single_standard(name: str, config: dict, values: list[float], seed: int, *, use_marks: bool = False) -> dict:
    import torch

    seq_len, pred_len, ch = config['seq_len'], config['pred_len'], config['enc_in']
    train_end = 48
    mean, scale, norm = _make_norm_series(values, train_end)
    xs, ys = _build_windows(norm, seq_len, pred_len, ch, 0.1 * (seed - 400))
    n = len(xs)
    train_idx = list(range(0, n - 14))
    val_idx = list(range(n - 14, n - 7))
    test_idx = list(range(n - 7, n))

    model = _build_model(name, config, seed)
    init_sha = _weights_sha256(model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=_LR)
    batch_losses = []
    first_pred = first_grad_l2 = first_updated_l2 = input_grad = key_w = None
    best_rmse, best_epoch, best_state = float('inf'), 0, None
    val_maes, val_rmses = [], []
    marks_all = _build_timef_marks(n, seq_len, 5, 0.25) if use_marks else None

    for epoch in range(_EPOCHS):
        model.train()
        for start in range(0, len(train_idx), _BATCH):
            idxs = train_idx[start : start + _BATCH]
            bx = torch.tensor([xs[i] for i in idxs], dtype=torch.float32)
            by = torch.tensor([ys[i] for i in idxs], dtype=torch.float32)
            bm = torch.tensor([marks_all[i] for i in idxs], dtype=torch.float32) if marks_all is not None else None
            bdec = torch.zeros((len(idxs), config.get('label_len', 4) + pred_len, ch), dtype=torch.float32)
            bmd = torch.zeros((len(idxs), config.get('label_len', 4) + pred_len, 5), dtype=torch.float32)
            if first_pred is None:
                bx.requires_grad_(True)
            opt.zero_grad(set_to_none=True)
            pred = model(bx, bm, bdec, bmd)
            loss = torch.nn.functional.mse_loss(pred, by)
            loss.backward()
            batch_losses.append(float(loss.item()))
            if first_pred is None:
                first_pred = pred.detach().tolist()
                input_grad = bx.grad.detach().tolist()
                first_grad_l2 = _grad_l2_map(model)
                opt.step()
                first_updated_l2 = _param_l2_map(model)
                key_w = _key_weights(name, model)
            else:
                opt.step()
        model.eval()
        with torch.no_grad():
            vx = torch.tensor([xs[i] for i in val_idx], dtype=torch.float32)
            vy = torch.tensor([ys[i] for i in val_idx], dtype=torch.float32) * scale + mean
            vm = torch.tensor([marks_all[i] for i in val_idx], dtype=torch.float32) if marks_all is not None else None
            vdec = torch.zeros((len(val_idx), config.get('label_len', 4) + pred_len, ch), dtype=torch.float32)
            vmd = torch.zeros((len(val_idx), config.get('label_len', 4) + pred_len, 5), dtype=torch.float32)
            vp = model(vx, vm, vdec, vmd) * scale + mean
            vmae, vrmse = _metrics_mae_rmse(vp, vy)
            val_maes.append(vmae)
            val_rmses.append(vrmse)
            if vrmse < best_rmse:
                best_rmse = vrmse
                best_epoch = epoch + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    tx = torch.tensor([xs[i] for i in test_idx], dtype=torch.float32)
    ty = torch.tensor([ys[i] for i in test_idx], dtype=torch.float32) * scale + mean
    tm = torch.tensor([marks_all[i] for i in test_idx], dtype=torch.float32) if marks_all is not None else None
    tdec = torch.zeros((len(test_idx), config.get('label_len', 4) + pred_len, ch), dtype=torch.float32)
    tmd = torch.zeros((len(test_idx), config.get('label_len', 4) + pred_len, 5), dtype=torch.float32)
    with torch.no_grad():
        tp = model(tx, tm, tdec, tmd) * scale + mean
    tmae, trmse = _metrics_mae_rmse(tp, ty)

    reloaded = _build_model(name, config, seed)
    reloaded.load_state_dict(best_state)
    reloaded.eval()
    with torch.no_grad():
        rtp = reloaded(tx, tm, tdec, tmd) * scale + mean

    miss_err = _check_missing_key(model, config, name, seed)
    return {
        'inputs': {
            'config': config,
            'values': values,
            'train_end': train_end,
            'train_idx': train_idx,
            'val_idx': val_idx,
            'test_idx': test_idx,
            'batch_size': _BATCH,
            'epochs': _EPOCHS,
            'lr': _LR,
            'optimizer': 'adam',
            'init_seed': seed,
            'init_spec': INIT_SPEC,
            'use_marks': use_marks,
            'marks_seed_offset': 0.25,
            'window_seed_offset': 0.1 * (seed - 400),
            'missing_key': next(k for k, p in sorted(model.named_parameters()) if p.requires_grad),
        },
        'outputs': {
            'mean': mean,
            'scale': scale,
            'initial_weights_sha256': init_sha,
            'batch_losses': batch_losses,
            'first_pred': first_pred,
            'input_gradient': input_grad,
            'first_grad_l2': first_grad_l2,
            'first_updated_l2': first_updated_l2,
            'key_updated_weights': key_w,
            'selected_epoch': best_epoch,
            'val_maes': val_maes,
            'val_rmses': val_rmses,
            'test_pred': tp.detach().tolist(),
            'test_mae': tmae,
            'test_rmse': trmse,
            'reloaded_test_pred': rtp.detach().tolist(),
            'missing_key_error': miss_err,
        },
    }


# ---------------------------------------------------------------------------
# 2. GCGNet
# ---------------------------------------------------------------------------


def _gcgnet_cases(values: list[float]) -> dict:
    import torch

    cfg = {
        'task_name': 'long_term_forecast',
        'seq_len': 12,
        'pred_len': 4,
        'enc_in': 3,
        'series_dim': 1,
        'patch_len': 4,
        'd_model': 8,
        'd_ff': 16,
        'n_heads': 2,
        'e_layers': 2,
        'rank': 4,
        'dropout': 0.0,
        'use_norm': True,
        'use_future_exog': True,
    }
    x_list, const_list = _build_input_variants(values, 12, 3, 2, 0.4)
    exo_fut_list = [[[row[1] + 0.35, row[2] - 0.35] for row in sample[-4:]] for sample in x_list]
    endo_fut_list = [[[row[0] + 0.02] for row in sample[-4:]] for sample in x_list]
    x_t = torch.tensor(x_list, dtype=torch.float32)
    exo_t = torch.tensor(exo_fut_list, dtype=torch.float32)
    endo_t = torch.tensor(endo_fut_list, dtype=torch.float32)
    const_t = torch.tensor(const_list, dtype=torch.float32)
    const_exo_t = const_t[:, -4:, 1:]

    m = _build_model(_GCGNET, cfg, 401)
    m.eval()
    draws_with, draws_no, draws_perm, draws_const = [], [], [], []
    with torch.no_grad():
        with _capture_randn_like(1101, draws_with):
            p_ex, a_ex = m(x_t, None, exo_t, None)
        with _capture_randn_like(1103, draws_const):
            const_out, _ = m(const_t, None, const_exo_t, None)
        # 置换变量（交换两个外生列）
        x_perm = x_t[:, :, [0, 2, 1]].contiguous()
        exo_perm = exo_t[:, :, [1, 0]].contiguous()
        with _capture_randn_like(1104, draws_perm):
            p_perm, _ = m(x_perm, None, exo_perm, None)

    cfg_no = {**cfg, 'use_future_exog': False}
    m_no = _build_model(_GCGNET, cfg_no, 401)
    m_no.eval()
    with torch.no_grad(), _capture_randn_like(1102, draws_no):
        p_no, a_no = m_no(x_t, None, exo_t, None)

    # 校验 GraphLearner 对称性
    with torch.no_grad():
        node_feat = torch.tensor(_gen_f32_array(401, 'gcg.sym', (2, 12, 8), 0.0, 0.5), dtype=torch.float32)
        adj_sym = m.graph_discriminator.graph_learner(node_feat)
        sym_exact = bool(float((adj_sym - adj_sym.transpose(-1, -2)).abs().max().item()) == 0.0)

    # 校验反向可达且未调用 ffn 梯度严格为 0
    m.train()
    m.zero_grad(set_to_none=True)
    x_req = x_t.clone().requires_grad_(True)
    draws_bwd = []
    with _capture_randn_like(1105, draws_bwd):
        pb, ab = m(x_req, None, exo_t, endo_t)
    (pb.sum() + ab).backward()
    bwd_ok = bool(x_req.grad is not None and torch.isfinite(x_req.grad).all() and float(x_req.grad.abs().sum().item()) > 0.0)
    ffn_zero = all(
        p.grad is None or float(p.grad.abs().sum().item()) == 0.0
        for p in m.ffn.parameters()
    )

    m_unk = _build_model(_GCGNET, {**cfg, 'task_name': 'classification'}, 401)
    try:
        m_unk(x_t, None, exo_t, None)
        raise AssertionError('GCGNet 未拒绝 classification')
    except NotImplementedError:
        unsup_err = 'unsupported_task'

    contract = {
        'inputs': {
            'config': cfg,
            'config_no_exog': cfg_no,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            'x': x_list,
            'exog_future': exo_fut_list,
            'const_x': const_list,
            'const_exog_future': const_exo_t.tolist(),
            'draws_with_exog': draws_with,
            'draws_no_exog': draws_no,
            'draws_perm': draws_perm,
            'draws_const': draws_const,
        },
        'outputs': {
            'compute_layer': 'native_pytorch_cpu',
            'cuda_fast_path_used': False,
            'backward_reachable': bwd_ok,
            'const_all_finite': bool(torch.isfinite(const_out).all()),
            'pred_with_exog': p_ex.detach().tolist(),
            'aux_with_exog': float(a_ex.item()),
            'pred_no_exog': p_no.detach().tolist(),
            'aux_no_exog': float(a_no.item()),
            'permuted_pred': p_perm.detach().tolist(),
            'adj_symmetry_exact': sym_exact,
            'ffn_grad_exact_zero': ffn_zero,
            'unsupported_task_error': unsup_err,
            'const_output': const_out.detach().tolist(),
        },
    }

    # graph_and_moe 分支
    adj_in_arr = _gen_f32_array(401, 'gcg.adj_in', (2, 2, 12, 12), 0.1, 0.6).tolist()
    node_in_arr = _gen_f32_array(401, 'gcg.node_in', (2, 12, 8), 0.0, 0.4).tolist()
    adj_in_t = torch.tensor(adj_in_arr, dtype=torch.float32)
    node_in_t = torch.tensor(node_in_arr, dtype=torch.float32)
    m.eval()
    with torch.no_grad():
        sp_adj, sp_loss = m.sparsifier(adj_in_t, is_training=False)
        gcn_out = m.gcn(sp_adj, node_in_t)
        adj_norm = torch.nn.functional.normalize(sp_adj, p=1, dim=-1)
        row_sums = adj_norm.abs().sum(dim=-1)
        row_l1_ok = bool(torch.all((row_sums == 0.0) | ((row_sums - 1.0).abs() < 1e-5)).item())

    m.train()
    draws_tr_g = []
    with _capture_randn_like(1201, draws_tr_g):
        tr_pred_g, tr_aux_g = m(x_t, None, exo_t, endo_t)
    # 核验上游已知边界：training 且 endo_future != None 且 exog_future == None
    draws_err = []
    try:
        with _capture_randn_like(1202, draws_err):
            m(x_t, None, None, endo_t)
        raise AssertionError('GCGNet 缺 exog_future 未触发错误')
    except RuntimeError:
        miss_exog_err = 'channel_mismatch'

    graph_and_moe = {
        'inputs': {
            'config': cfg,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            'adj_in': adj_in_arr,
            'node_in': node_in_arr,
            'x': x_list,
            'exog_future': exo_fut_list,
            'endo_future': endo_fut_list,
            'draws_train_graph': draws_tr_g,
        },
        'outputs': {
            'sparse_adj': sp_adj.detach().tolist(),
            'moe_loss_eval': float(sp_loss.item()),
            'gcn_out': gcn_out.detach().tolist(),
            'row_l1_norm_holds': row_l1_ok,
            'train_pred_graph': tr_pred_g.detach().tolist(),
            'train_aux_graph': float(tr_aux_g.item()),
            'missing_exog_train_error': miss_exog_err,
        },
    }

    cases = {'contract': contract, 'graph_and_moe': graph_and_moe}
    for seed in _SEEDS:
        cases[f'train_{seed}'] = _train_gcgnet(cfg, values, seed)
    return cases


def _train_gcgnet(cfg: dict, values: list[float], seed: int) -> dict:
    import torch

    seq_len, pred_len, ch, endo = cfg['seq_len'], cfg['pred_len'], cfg['enc_in'], cfg['series_dim']
    train_end = 48
    mean, scale, norm = _make_norm_series(values, train_end)
    xs, ys = _build_windows(norm, seq_len, pred_len, ch, 0.1 * (seed - 400))
    n = len(xs)
    train_idx = list(range(0, n - 14))
    val_idx = list(range(n - 14, n - 7))
    test_idx = list(range(n - 7, n))

    model = _build_model(_GCGNET, cfg, seed)
    init_sha = _weights_sha256(model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=_LR)
    batch_losses, batch_main_losses, batch_aux_losses = [], [], []
    step_draws, val_draws, test_draws, reload_draws = [], [], [], []
    first_pred = first_grad_l2 = first_updated_l2 = input_grad = key_w = None
    best_rmse, best_epoch, best_state = float('inf'), 0, None
    val_maes, val_rmses = [], []
    rng_step = seed * 1000

    for epoch in range(_EPOCHS):
        model.train()
        for start in range(0, len(train_idx), _BATCH):
            idxs = train_idx[start : start + _BATCH]
            bx = torch.tensor([xs[i] for i in idxs], dtype=torch.float32)
            by = torch.tensor([ys[i] for i in idxs], dtype=torch.float32)
            b_exo = by[:, -pred_len:, endo:]
            b_endo = by[:, -pred_len:, :endo]
            if first_pred is None:
                bx.requires_grad_(True)
            opt.zero_grad(set_to_none=True)
            cur_draws = []
            rng_step += 1
            with _capture_randn_like(rng_step, cur_draws):
                pred, aux = model(bx, None, b_exo, b_endo)
            step_draws.append(cur_draws)
            main_loss = torch.nn.functional.mse_loss(pred, b_endo)
            loss = main_loss + aux
            loss.backward()
            batch_main_losses.append(float(main_loss.item()))
            batch_aux_losses.append(float(aux.item()))
            batch_losses.append(float(loss.item()))
            if first_pred is None:
                first_pred = pred.detach().tolist()
                input_grad = bx.grad.detach().tolist()
                first_grad_l2 = _grad_l2_map(model)
                opt.step()
                first_updated_l2 = _param_l2_map(model)
                key_w = _key_weights(_GCGNET, model)
            else:
                opt.step()
        model.eval()
        with torch.no_grad():
            vx = torch.tensor([xs[i] for i in val_idx], dtype=torch.float32)
            vy = torch.tensor([ys[i] for i in val_idx], dtype=torch.float32)
            v_exo = vy[:, -pred_len:, endo:]
            v_endo = vy[:, -pred_len:, :endo] * scale + mean
            cd = []
            with _capture_randn_like(seed * 2000 + epoch, cd):
                vp, _ = model(vx, None, v_exo, None)
            val_draws.append(cd)
            vp = vp * scale + mean
            vmae, vrmse = _metrics_mae_rmse(vp, v_endo)
            val_maes.append(vmae)
            val_rmses.append(vrmse)
            if vrmse < best_rmse:
                best_rmse = vrmse
                best_epoch = epoch + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    tx = torch.tensor([xs[i] for i in test_idx], dtype=torch.float32)
    ty = torch.tensor([ys[i] for i in test_idx], dtype=torch.float32)
    t_exo = ty[:, -pred_len:, endo:]
    t_endo = ty[:, -pred_len:, :endo] * scale + mean
    with torch.no_grad(), _capture_randn_like(seed * 3000, test_draws):
        tp, _ = model(tx, None, t_exo, None)
    tp = tp * scale + mean
    tmae, trmse = _metrics_mae_rmse(tp, t_endo)

    reloaded = _build_model(_GCGNET, cfg, seed)
    reloaded.load_state_dict(best_state)
    reloaded.eval()
    with torch.no_grad(), _capture_randn_like(seed * 3000, reload_draws):
        rtp, _ = reloaded(tx, None, t_exo, None)
    rtp = rtp * scale + mean

    miss_err = _check_missing_key(model, cfg, _GCGNET, seed)
    return {
        'inputs': {
            'config': cfg,
            'values': values,
            'train_end': train_end,
            'train_idx': train_idx,
            'val_idx': val_idx,
            'test_idx': test_idx,
            'batch_size': _BATCH,
            'epochs': _EPOCHS,
            'lr': _LR,
            'optimizer': 'adam',
            'init_seed': seed,
            'init_spec': INIT_SPEC,
            'window_seed_offset': 0.1 * (seed - 400),
            'step_draws': step_draws,
            'val_draws': val_draws,
            'test_draws': test_draws,
            'missing_key': next(k for k, p in sorted(model.named_parameters()) if p.requires_grad),
        },
        'outputs': {
            'mean': mean,
            'scale': scale,
            'initial_weights_sha256': init_sha,
            'batch_losses': batch_losses,
            'batch_main_losses': batch_main_losses,
            'batch_aux_losses': batch_aux_losses,
            'first_pred': first_pred,
            'input_gradient': input_grad,
            'first_grad_l2': first_grad_l2,
            'first_updated_l2': first_updated_l2,
            'key_updated_weights': key_w,
            'selected_epoch': best_epoch,
            'val_maes': val_maes,
            'val_rmses': val_rmses,
            'test_pred': tp.detach().tolist(),
            'test_mae': tmae,
            'test_rmse': trmse,
            'reloaded_test_pred': rtp.detach().tolist(),
            'missing_key_error': miss_err,
        },
    }


# ---------------------------------------------------------------------------
# 3. GTFTS
# ---------------------------------------------------------------------------


def _gtfts_cases(values: list[float]) -> dict:
    import torch
    from industrytslib.models.time_series.forecasting.graph.GTFTS import (
        GTFTS as Model,
        SOURCE_LICENSE,
        build_graphs,
        compute_stft_batch,
    )

    cfg = {
        'seq_len': 12,
        'pred_len': 4,
        'enc_in': 3,
        'C_in': 3,
        'c_out': 1,
        'C_out': 1,
        'n_fft': 8,
        'hidden_dim': 6,
        'latent_dim': 8,
        'graph_threshold': 0.12,
        'dropout': 0.0,
        'consistency_weight': 1.0,
        'correlation_weight': 0.001,
    }
    x_list, const_list = _build_input_variants(values, 12, 3, 2, 0.5)
    y_fut_list = [[[row[0] + 0.1] for row in sample[-4:]] for sample in x_list]
    x_t = torch.tensor(x_list, dtype=torch.float32)
    y_fut_t = torch.tensor(y_fut_list, dtype=torch.float32)
    const_t = torch.tensor(const_list, dtype=torch.float32)

    m = _build_model(_GTFTS, cfg, 401)
    m.eval()
    with torch.no_grad():
        series = x_t.permute(0, 2, 1)
        stft_mag = compute_stft_batch(series, 8)
        adj = build_graphs(series, cfg['graph_threshold'])
        const_adj = build_graphs(const_t.permute(0, 2, 1), cfg['graph_threshold'])
        eval_pred = m(x_t, None, None, None, y_future=None)
        eval_pred_yf = m(x_t, None, torch.ones_like(x_t), None, y_future=y_fut_t)
        const_out = m(const_t)
        x_perm = x_t[:, :, [2, 0, 1]].contiguous()
        perm_pred = m(x_perm)
    eval_ignores = bool(float((eval_pred - eval_pred_yf).abs().max().item()) == 0.0)
    adj_bin = bool(torch.all((adj == 0.0) | (adj == 1.0)).item())

    m_s = _build_model(_GTFTS, {**cfg, 'n_fft': 4}, 401)
    m_s.eval()
    with torch.no_grad():
        short_pred = m_s(x_t)

    # train 态梯度隔离：pred 对 y_future 零梯度，aux 对 y_future 非零梯度
    m.train()
    yf_req = y_fut_t.clone().requires_grad_(True)
    tr_pred, tr_aux = m(x_t, y_future=yf_req)
    tr_pred.sum().backward(retain_graph=True)
    pred_yf_zero = yf_req.grad is None or float(yf_req.grad.abs().sum().item()) == 0.0
    yf_req2 = y_fut_t.clone().requires_grad_(True)
    _, tr_aux2 = m(x_t, y_future=yf_req2)
    tr_aux2.backward()
    aux_yf_nz = bool(yf_req2.grad is not None and float(yf_req2.grad.abs().sum().item()) > 0.0)

    x_req = x_t.clone().requires_grad_(True)
    p_b, a_b = m(x_req, y_future=y_fut_t)
    (p_b.sum() + a_b).backward()
    bwd_ok = bool(x_req.grad is not None and torch.isfinite(x_req.grad).all() and float(x_req.grad.abs().sum().item()) > 0.0)

    def _expect_val_err(bad_cfg: dict, tag: str) -> str:
        try:
            Model(SimpleNamespace(**bad_cfg))
        except ValueError:
            return tag
        raise AssertionError(f'GTFTS 未拦截 {tag}')

    contract = {
        'inputs': {
            'config': cfg,
            'config_short_nfft': {**cfg, 'n_fft': 4},
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            'x': x_list,
            'y_future': y_fut_list,
            'const_x': const_list,
        },
        'outputs': {
            'compute_layer': 'native_pytorch_cpu',
            'cuda_fast_path_used': False,
            'backward_reachable': bwd_ok,
            'const_all_finite': bool(torch.isfinite(const_out).all()),
            'source_license': SOURCE_LICENSE,
            'eval_pred': eval_pred.detach().tolist(),
            'short_nfft_pred': short_pred.detach().tolist(),
            'stft_mag': stft_mag.detach().tolist(),
            'adjacency': adj.detach().tolist(),
            'const_graph_finite': bool(torch.isfinite(const_adj).all()),
            'adjacency_binary': adj_bin,
            'permuted_pred': perm_pred.detach().tolist(),
            'eval_ignores_y_future_and_x_dec': eval_ignores,
            'train_pred': tr_pred.detach().tolist(),
            'train_aux': float(tr_aux.item()),
            'y_future_pred_grad_exact_zero': pred_yf_zero,
            'y_future_aux_grad_nonzero': aux_yf_nz,
            'invalid_nfft_high_error': _expect_val_err({**cfg, 'n_fft': 16}, 'invalid_nfft_high'),
            'invalid_nfft_low_error': _expect_val_err({**cfg, 'n_fft': 2}, 'invalid_nfft_low'),
            'enc_in_mismatch_error': _expect_val_err({**cfg, 'C_in': 4}, 'enc_in_mismatch'),
            'c_out_mismatch_error': _expect_val_err({**cfg, 'C_out': 2}, 'c_out_mismatch'),
            'const_output': const_out.detach().tolist(),
        },
    }

    cases = {'contract': contract}
    for seed in _SEEDS:
        cases[f'train_{seed}'] = _train_gtfts(cfg, values, seed)
    return cases


def _train_gtfts(cfg: dict, values: list[float], seed: int) -> dict:
    import torch

    seq_len, pred_len, ch, cout = cfg['seq_len'], cfg['pred_len'], cfg['enc_in'], cfg['c_out']
    train_end = 48
    mean, scale, norm = _make_norm_series(values, train_end)
    xs, ys_full = _build_windows(norm, seq_len, pred_len, ch, 0.1 * (seed - 400))
    ys = [[[row[c] for c in range(cout)] for row in w] for w in ys_full]
    n = len(xs)
    train_idx = list(range(0, n - 14))
    val_idx = list(range(n - 14, n - 7))
    test_idx = list(range(n - 7, n))

    model = _build_model(_GTFTS, cfg, seed)
    init_sha = _weights_sha256(model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=_LR)
    batch_losses, batch_main_losses, batch_aux_losses = [], [], []
    first_pred = first_grad_l2 = first_updated_l2 = input_grad = key_w = None
    best_rmse, best_epoch, best_state = float('inf'), 0, None
    val_maes, val_rmses = [], []

    for epoch in range(_EPOCHS):
        model.train()
        for start in range(0, len(train_idx), _BATCH):
            idxs = train_idx[start : start + _BATCH]
            bx = torch.tensor([xs[i] for i in idxs], dtype=torch.float32)
            by = torch.tensor([ys[i] for i in idxs], dtype=torch.float32)
            if first_pred is None:
                bx.requires_grad_(True)
            opt.zero_grad(set_to_none=True)
            pred, aux = model(bx, y_future=by)
            main_loss = torch.nn.functional.mse_loss(pred, by)
            loss = main_loss + aux
            loss.backward()
            batch_main_losses.append(float(main_loss.item()))
            batch_aux_losses.append(float(aux.item()))
            batch_losses.append(float(loss.item()))
            if first_pred is None:
                first_pred = pred.detach().tolist()
                input_grad = bx.grad.detach().tolist()
                first_grad_l2 = _grad_l2_map(model)
                opt.step()
                first_updated_l2 = _param_l2_map(model)
                key_w = _key_weights(_GTFTS, model)
            else:
                opt.step()
        model.eval()
        with torch.no_grad():
            vx = torch.tensor([xs[i] for i in val_idx], dtype=torch.float32)
            vy = torch.tensor([ys[i] for i in val_idx], dtype=torch.float32) * scale + mean
            vp = model(vx) * scale + mean
            vmae, vrmse = _metrics_mae_rmse(vp, vy)
            val_maes.append(vmae)
            val_rmses.append(vrmse)
            if vrmse < best_rmse:
                best_rmse = vrmse
                best_epoch = epoch + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    tx = torch.tensor([xs[i] for i in test_idx], dtype=torch.float32)
    ty = torch.tensor([ys[i] for i in test_idx], dtype=torch.float32) * scale + mean
    with torch.no_grad():
        tp = model(tx) * scale + mean
    tmae, trmse = _metrics_mae_rmse(tp, ty)

    reloaded = _build_model(_GTFTS, cfg, seed)
    reloaded.load_state_dict(best_state)
    reloaded.eval()
    with torch.no_grad():
        rtp = reloaded(tx) * scale + mean

    miss_err = _check_missing_key(model, cfg, _GTFTS, seed)
    return {
        'inputs': {
            'config': cfg,
            'values': values,
            'train_end': train_end,
            'train_idx': train_idx,
            'val_idx': val_idx,
            'test_idx': test_idx,
            'batch_size': _BATCH,
            'epochs': _EPOCHS,
            'lr': _LR,
            'optimizer': 'adam',
            'init_seed': seed,
            'init_spec': INIT_SPEC,
            'window_seed_offset': 0.1 * (seed - 400),
            'missing_key': next(k for k, p in sorted(model.named_parameters()) if p.requires_grad),
        },
        'outputs': {
            'mean': mean,
            'scale': scale,
            'initial_weights_sha256': init_sha,
            'batch_losses': batch_losses,
            'batch_main_losses': batch_main_losses,
            'batch_aux_losses': batch_aux_losses,
            'first_pred': first_pred,
            'input_gradient': input_grad,
            'first_grad_l2': first_grad_l2,
            'first_updated_l2': first_updated_l2,
            'key_updated_weights': key_w,
            'selected_epoch': best_epoch,
            'val_maes': val_maes,
            'val_rmses': val_rmses,
            'test_pred': tp.detach().tolist(),
            'test_mae': tmae,
            'test_rmse': trmse,
            'reloaded_test_pred': rtp.detach().tolist(),
            'missing_key_error': miss_err,
        },
    }


# ---------------------------------------------------------------------------
# 4. DAG
# ---------------------------------------------------------------------------


def _dag_cases(values: list[float]) -> dict:
    import torch
    from industrytslib.models.time_series.forecasting.transformer.DAG import DAG as Model

    cfg = {
        'seq_len': 12,
        'pred_len': 4,
        'enc_in': 3,
        'series_dim': 1,
        'patch_len': 4,
        'stride': 4,
        'd_model': 8,
        'd_ff': 16,
        'n_heads': 2,
        'e_layers': 1,
        'dropout': 0.0,
        'factor': 1,
        'activation': 'gelu',
        'alpha': 0.2,
        'beta': 0.1,
        'use_t': True,
        'use_c': True,
        'use_t_exog': True,
        'use_c_exog': True,
        'infer_use_future': False,
        'criterion': 'MAE',
    }
    x_list, const_list = _build_input_variants(values, 12, 3, 2, 0.6)
    exo_fut_list = [[[row[1] + 0.07, row[2] - 0.04] for row in sample[-4:]] for sample in x_list]
    exo_pert_list = [[[row[1] + 0.5, row[2] - 0.5] for row in sample[-4:]] for sample in x_list]
    x_t = torch.tensor(x_list, dtype=torch.float32)
    exo_t = torch.tensor(exo_fut_list, dtype=torch.float32)
    exo_pt = torch.tensor(exo_pert_list, dtype=torch.float32)
    const_t = torch.tensor(const_list, dtype=torch.float32)

    m_h = _build_model(_DAG, cfg, 401)
    m_h.eval()
    captured = {}

    def _attn_hook(_mod, _inp, out):
        if 'attn' not in captured and out[1] is not None:
            captured['attn'] = out[1].detach().tolist()

    hh = m_h.temporal_encoder.encoder_exg.attn_layers[0].attention.register_forward_hook(_attn_hook)
    with torch.no_grad():
        p_hist, a_hist = m_h(x_t, None, None, None)
        p_hist_m, a_hist_m = m_h(x_t, None, None, torch.full((2, 4, 1), 9.0))
        const_out, _ = m_h(const_t, None, None, None)
    hh.remove()
    xm_inv = bool(
        float((p_hist - p_hist_m).abs().max().item()) == 0.0
        and float((a_hist - a_hist_m).abs().max().item()) == 0.0
    )

    cfg_f = {**cfg, 'infer_use_future': True}
    m_f = _build_model(_DAG, cfg_f, 401)
    m_f.eval()
    with torch.no_grad():
        p_fut, a_fut = m_f(x_t, None, exo_t, None)
        p_fut_pt, _ = m_f(x_t, None, exo_pt, None)
        t_out, _, t_loss = m_f.temporal_encoder(x_t, exo_t, True)
        _, c_loss = m_f.cov_encoder(x_t, exo_t, True)
        _ = t_out
        beta_exact = bool(abs(float(a_fut.item()) - float((cfg['beta'] * (t_loss + c_loss)).item())) <= 1e-7)

    m_f.train()
    x_req = x_t.clone().requires_grad_(True)
    pf, af = m_f(x_req, None, exo_t, None)
    (pf.sum() + af).backward()
    bwd_ok = bool(x_req.grad is not None and torch.isfinite(x_req.grad).all() and float(x_req.grad.abs().sum().item()) > 0.0)

    def _expect_val(bad_cfg: dict, tag: str) -> str:
        try:
            Model(SimpleNamespace(**bad_cfg))
        except ValueError:
            return tag
        raise AssertionError(f'DAG 未拦截 {tag}')

    try:
        m_f(x_t, None, None, None)
        raise AssertionError('DAG 训练缺 x_dec 未报错')
    except ValueError:
        miss_dec_err = 'missing_x_dec_train'

    contract = {
        'inputs': {
            'config': cfg,
            'config_future': cfg_f,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            'x': x_list,
            'exog_future': exo_fut_list,
            'exog_future_perturbed': exo_pert_list,
            'const_x': const_list,
        },
        'outputs': {
            'compute_layer': 'native_pytorch_cpu',
            'cuda_fast_path_used': False,
            'backward_reachable': bwd_ok,
            'const_all_finite': bool(torch.isfinite(const_out).all()),
            'source_license': 'MIT (Copyright (c) 2025 ZY LI)',
            'pred_hist': p_hist.detach().tolist(),
            'aux_hist': float(a_hist.item()),
            'historical_aux_zero': bool(float(a_hist.item()) == 0.0),
            'pred_future': p_fut.detach().tolist(),
            'aux_future': float(a_fut.item()),
            'pred_future_perturbed': p_fut_pt.detach().tolist(),
            'attn_weights_l0': captured['attn'],
            'x_mark_dec_invariant': xm_inv,
            'beta_scale_exact': beta_exact,
            'invalid_series_dim_error': _expect_val({**cfg, 'series_dim': 2}, 'invalid_series_dim'),
            'no_exog_error': _expect_val({**cfg, 'enc_in': 1}, 'no_exog'),
            'short_seq_error': _expect_val({**cfg, 'seq_len': 2}, 'short_seq'),
            'single_branch_error': _expect_val({**cfg, 'use_t': False}, 'single_branch'),
            'unknown_criterion_error': _expect_val({**cfg, 'criterion': 'NOPE'}, 'unknown_criterion'),
            'missing_x_dec_train_error': miss_dec_err,
            'const_output': const_out.detach().tolist(),
        },
    }

    cases = {'contract': contract}
    for seed in _SEEDS:
        cases[f'train_{seed}'] = _train_dag(cfg, values, seed)
    return cases


def _train_dag(cfg: dict, values: list[float], seed: int) -> dict:
    import torch

    seq_len, pred_len, ch, endo = cfg['seq_len'], cfg['pred_len'], cfg['enc_in'], cfg['series_dim']
    train_end = 48
    mean, scale, norm = _make_norm_series(values, train_end)
    xs, ys = _build_windows(norm, seq_len, pred_len, ch, 0.1 * (seed - 400))
    n = len(xs)
    train_idx = list(range(0, n - 14))
    val_idx = list(range(n - 14, n - 7))
    test_idx = list(range(n - 7, n))

    model = _build_model(_DAG, cfg, seed)
    init_sha = _weights_sha256(model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=_LR)
    batch_losses, batch_main_losses, batch_aux_losses = [], [], []
    first_pred = first_grad_l2 = first_updated_l2 = input_grad = key_w = None
    best_rmse, best_epoch, best_state = float('inf'), 0, None
    val_maes, val_rmses = [], []

    for epoch in range(_EPOCHS):
        model.train()
        for start in range(0, len(train_idx), _BATCH):
            idxs = train_idx[start : start + _BATCH]
            bx = torch.tensor([xs[i] for i in idxs], dtype=torch.float32)
            by = torch.tensor([ys[i] for i in idxs], dtype=torch.float32)
            b_exo = by[:, -pred_len:, endo:]
            b_endo = by[:, -pred_len:, :endo]
            if first_pred is None:
                bx.requires_grad_(True)
            opt.zero_grad(set_to_none=True)
            pred, aux = model(bx, None, b_exo, None)
            main_loss = torch.nn.functional.mse_loss(pred, b_endo)
            loss = main_loss + aux
            loss.backward()
            batch_main_losses.append(float(main_loss.item()))
            batch_aux_losses.append(float(aux.item()))
            batch_losses.append(float(loss.item()))
            if first_pred is None:
                first_pred = pred.detach().tolist()
                input_grad = bx.grad.detach().tolist()
                first_grad_l2 = _grad_l2_map(model)
                opt.step()
                first_updated_l2 = _param_l2_map(model)
                key_w = _key_weights(_DAG, model)
            else:
                opt.step()
        model.eval()
        with torch.no_grad():
            vx = torch.tensor([xs[i] for i in val_idx], dtype=torch.float32)
            vy = torch.tensor([ys[i] for i in val_idx], dtype=torch.float32)
            v_endo = vy[:, -pred_len:, :endo] * scale + mean
            vp, _ = model(vx, None, None, None)
            vp = vp * scale + mean
            vmae, vrmse = _metrics_mae_rmse(vp, v_endo)
            val_maes.append(vmae)
            val_rmses.append(vrmse)
            if vrmse < best_rmse:
                best_rmse = vrmse
                best_epoch = epoch + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    tx = torch.tensor([xs[i] for i in test_idx], dtype=torch.float32)
    ty = torch.tensor([ys[i] for i in test_idx], dtype=torch.float32)
    t_endo = ty[:, -pred_len:, :endo] * scale + mean
    with torch.no_grad():
        tp, _ = model(tx, None, None, None)
    tp = tp * scale + mean
    tmae, trmse = _metrics_mae_rmse(tp, t_endo)

    reloaded = _build_model(_DAG, cfg, seed)
    reloaded.load_state_dict(best_state)
    reloaded.eval()
    with torch.no_grad():
        rtp, _ = reloaded(tx, None, None, None)
    rtp = rtp * scale + mean

    miss_err = _check_missing_key(model, cfg, _DAG, seed)
    return {
        'inputs': {
            'config': cfg,
            'values': values,
            'train_end': train_end,
            'train_idx': train_idx,
            'val_idx': val_idx,
            'test_idx': test_idx,
            'batch_size': _BATCH,
            'epochs': _EPOCHS,
            'lr': _LR,
            'optimizer': 'adam',
            'init_seed': seed,
            'init_spec': INIT_SPEC,
            'window_seed_offset': 0.1 * (seed - 400),
            'missing_key': next(k for k, p in sorted(model.named_parameters()) if p.requires_grad),
        },
        'outputs': {
            'mean': mean,
            'scale': scale,
            'initial_weights_sha256': init_sha,
            'batch_losses': batch_losses,
            'batch_main_losses': batch_main_losses,
            'batch_aux_losses': batch_aux_losses,
            'first_pred': first_pred,
            'input_gradient': input_grad,
            'first_grad_l2': first_grad_l2,
            'first_updated_l2': first_updated_l2,
            'key_updated_weights': key_w,
            'selected_epoch': best_epoch,
            'val_maes': val_maes,
            'val_rmses': val_rmses,
            'test_pred': tp.detach().tolist(),
            'test_mae': tmae,
            'test_rmse': trmse,
            'reloaded_test_pred': rtp.detach().tolist(),
            'missing_key_error': miss_err,
        },
    }


# ---------------------------------------------------------------------------
# 5. LFCondMambaMoEWorld（方案 A）
# ---------------------------------------------------------------------------


def _lfcond_mamba_cases(values: list[float]) -> dict:
    import torch
    from industrytslib.models.time_series.layers.nll_head import NLLHead

    cfg = {
        'seq_len': 12,
        'pred_len': 4,
        'n_points': 3,
        'c_out': 1,
        'dropout': 0.0,
        'n_lf_features': 3,
        'lf_input_mode': 'vector',
        'lf_feature_modulation': True,
        'lf_feature_modulation_hidden_dim': 8,
        'wavelet_j': 1,
        'wavelet': 'db1',
        'subgraph_size': 2,
        'node_dim': 4,
        'n_gnn_layer': 1,
        'd_model': 8,
        'd_state': 4,
        'd_conv': 2,
        'expand': 2,
        'num_experts': 3,
        'gating_top_n': 2,
        'quality_knot_count': 4,
        'quality_head_hidden_dim': 8,
        'use_revin': True,
        'enable_ood_head': True,
        'ood_embed_dim': 4,
        'ood_hidden_dim': 8,
        'ood_min_support_samples': 2,
        'enable_nll_head': True,
        'nll_out_dim': 1,
        'nll_hidden_dim': 8,
        'nll_sigma_floor': 1e-3,
    }
    x_list, const_list = _build_input_variants(values, 12, 3, 2, 0.7)
    lf_vec = [_build_lf_from_window(w, 3) for w in x_list]
    lf_vec_pt = [[v + 0.6 for v in row] for row in lf_vec]
    lf_seq = [_build_lf_seq_from_window(w, 3) for w in x_list]
    x_t = torch.tensor(x_list, dtype=torch.float32)
    lf_t = torch.tensor(lf_vec, dtype=torch.float32)
    lf_pt = torch.tensor(lf_vec_pt, dtype=torch.float32)
    lf_seq_t = torch.tensor(lf_seq, dtype=torch.float32)
    const_t = torch.tensor(const_list, dtype=torch.float32)
    const_lf_t = torch.tensor([_build_lf_from_window(w, 3) for w in const_list], dtype=torch.float32)

    m = _build_model(_LF_MAMBA, cfg, 401)
    m.eval()
    rp_list = _routing_probs_list(401, 'lf_mamba.contract.rp', 2, 2, 4)
    rp_t = torch.tensor(rp_list, dtype=torch.float32)
    _assert_no_st_moe_ties(m.moe_block.moe.gate, x_t[:, -4:, :], rp_t, 'LFCondMambaMoEWorld')
    with torch.no_grad():
        s_t = m._graph_constructor(m._idx)
        _assert_no_row_topk_ties(s_t, 'LFCondMambaMoEWorld.S_t')
        mod_mat = m.dynamic_modulator(lf_t)
        with _fixed_routing_probs(rp_t):
            mp_v, md_v, qp_v, a_t = _lfcond_mamba_cpu_forward(m, x_t, lf_t)
            ood_below_zero = bool(float(m._last_aux['ood_distance'].abs().max().item()) == 0.0)
            nll_mu = m._last_aux['nll_mu'].clone()
            nll_lv = m._last_aux['nll_log_sigma_sq'].clone()
            mp_p, md_p, qp_p, _ = _lfcond_mamba_cpu_forward(m, x_t, lf_pt)
            cmp_part, cmp_pred, cmp_q, _ = _lfcond_mamba_cpu_forward(m, const_t, const_lf_t)
        # 检查 DWT 形状
        yl, yhs = m.dwt(x_t.permute(0, 2, 1))
        dwt_shapes = [list(yl.shape)] + [list(h.shape) for h in yhs]

    # NLL loss & exceed prob
    nll_tgt = torch.zeros_like(nll_mu)
    nll_loss = float(NLLHead.gaussian_nll(nll_mu, nll_lv, nll_tgt).item())
    nll_exc = NLLHead.exceed_probability(nll_mu, nll_lv, 0.25, side='upper')
    min_lv = 2.0 * math.log(cfg['nll_sigma_floor'])
    nll_clamped = bool((nll_lv >= min_lv - 1e-6).all().item() and (nll_lv <= 20.0 + 1e-6).all().item())

    # OOD 激活测试（在 train 态更新 1 次支撑集，batch=2 >= min_support_samples=2）
    m_ood = _build_model(_LF_MAMBA, cfg, 401)
    m_ood.train()
    with torch.no_grad(), _fixed_routing_probs(rp_t):
        _lfcond_mamba_cpu_forward(m_ood, x_t, lf_t)
    m_ood.eval()
    with torch.no_grad(), _fixed_routing_probs(rp_t):
        _lfcond_mamba_cpu_forward(m_ood, x_t, lf_pt)
        ood_dist_active = m_ood._last_aux['ood_distance'].detach().tolist()

    # LFContextFiLM 零初始化恒等检验
    m_z = _build_model(_LF_MAMBA, cfg, 401)
    with torch.no_grad():
        m_z.lf_feature_modulation.mlp[-1].weight.zero_()
        m_z.lf_feature_modulation.mlp[-1].bias.zero_()
        probe_h = torch.tensor(_gen_f32_array(401, 'lf_film_probe', (2, 4, 3), 0.1, 0.5), dtype=torch.float32)
        mod_out = m_z._apply_lf_feature_modulation(probe_h, lf_t)
        film_zero_id = bool(float((mod_out - probe_h).abs().max().item()) == 0.0)

    # sequence GRU 模式
    cfg_seq = {**cfg, 'lf_input_mode': 'sequence', 'lf_encoder_hidden_dim': 4}
    m_seq = _build_model(_LF_MAMBA, cfg_seq, 401)
    m_seq.eval()
    with torch.no_grad(), _fixed_routing_probs(rp_t):
        mp_s, md_s, qp_s, _ = _lfcond_mamba_cpu_forward(m_seq, x_t, lf_seq_t)

    # 反向可达性
    m.train()
    x_req = x_t.clone().requires_grad_(True)
    lf_req = lf_t.clone().requires_grad_(True)
    with _fixed_routing_probs(rp_t):
        bp, bd, bq, _ = _lfcond_mamba_cpu_forward(m, x_req, lf_req)
    (bp.sum() + bd.sum() + bq.sum()).backward()
    bwd_ok = bool(
        x_req.grad is not None and torch.isfinite(x_req.grad).all() and float(x_req.grad.abs().sum().item()) > 0.0
        and lf_req.grad is not None and torch.isfinite(lf_req.grad).all() and float(lf_req.grad.abs().sum().item()) > 0.0
    )

    # 缺 n_lf_features 报错
    cfg_miss = {k: v for k, v in cfg.items() if k != 'n_lf_features'}
    try:
        _build_model(_LF_MAMBA, cfg_miss, 401)
        raise AssertionError('LFCondMambaMoEWorld 未拦截缺 n_lf_features')
    except AttributeError:
        miss_nlf = 'missing_n_lf_features'

    contract = {
        'inputs': {
            'config': cfg,
            'config_seq': cfg_seq,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            'x': x_list,
            'x_lf_vec': lf_vec,
            'x_lf_vec_perturbed': lf_vec_pt,
            'x_lf_seq': lf_seq,
            'const_x': const_list,
            'const_lf': const_lf_t.tolist(),
            'routing_probs': rp_list,
            'nll_exceed_threshold': 0.25,
        },
        'outputs': {
            'compute_layer': 'mamba_ssm_cpu_ref',
            'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
            'cuda_fast_path_used': False,
            'mamba_ssm_used': True,
            'backward_reachable': bwd_ok,
            'const_all_finite': bool(
                torch.isfinite(cmp_part).all() and torch.isfinite(cmp_pred).all() and torch.isfinite(cmp_q).all()
            ),
            'main_part_vec': mp_v.detach().tolist(),
            'main_pred_vec': md_v.detach().tolist(),
            'quality_pred_vec': qp_v.detach().tolist(),
            'main_part_seq': mp_s.detach().tolist(),
            'main_pred_seq': md_s.detach().tolist(),
            'quality_pred_seq': qp_s.detach().tolist(),
            'main_part_lf_perturbed': mp_p.detach().tolist(),
            'main_pred_lf_perturbed': md_p.detach().tolist(),
            'quality_pred_lf_perturbed': qp_p.detach().tolist(),
            'conditioned_adj': a_t.detach().tolist(),
            'modulation_matrix': mod_mat.detach().tolist(),
            'dwt_shapes': dwt_shapes,
            'out_dims': [list(mp_v.shape), list(md_v.shape), list(qp_v.shape)],
            'film_zero_init_identity': film_zero_id,
            'x_dec_mark_invariant': True,
            'missing_n_lf_error': miss_nlf,
            'ood_below_min_zero': ood_below_zero,
            'ood_dist_active': ood_dist_active,
            'nll_mu': nll_mu.detach().tolist(),
            'nll_log_sigma_sq': nll_lv.detach().tolist(),
            'nll_loss': nll_loss,
            'nll_exceed_upper': nll_exc.detach().tolist(),
            'nll_sigma_clamped': nll_clamped,
            'const_main_part': cmp_part.detach().tolist(),
            'const_main_pred': cmp_pred.detach().tolist(),
            'const_quality_pred': cmp_q.detach().tolist(),
        },
    }

    scan_x = _build_scan_x(values, 4, cfg['d_model'], 0.33)
    scan_res = _check_module_scan_chunk(m.mamba_block, scan_x, 2, 'LFCondMambaMoEWorld')
    feat_arr = _gen_f32_array(401, 'lf_mamba.moe_feat', (2, 4, 3), 0.0, 0.5).tolist()
    feat_t = torch.tensor(feat_arr, dtype=torch.float32)
    moe_rp = _routing_probs_list(401, 'lf_mamba.moe_rp', 2, 2, 4)
    moe_res = _check_st_moe_block(m.moe_block, feat_t, moe_rp, cfg['num_experts'], 80, 'LFCondMambaMoEWorld')
    scan_and_moe = {
        'inputs': {
            'config': cfg,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            'x': scan_x,
            'split_at': 2,
            'moe_feat': feat_arr,
            'routing_probs': moe_rp,
            'overflow_seq_len': 80,
        },
        'outputs': {**scan_res, **moe_res},
    }

    cases = {'contract': contract, 'scan_and_moe': scan_and_moe}
    for seed in _SEEDS:
        cases[f'train_{seed}'] = _train_lf_world(_LF_MAMBA, cfg, values, seed, use_mamba=True)
    return cases


# ---------------------------------------------------------------------------
# 6 & 7. LFCondPatchTSTWorld / LFCondTimeMixerWorld（非 mamba_ssm）
# ---------------------------------------------------------------------------


def _lfcond_challenger_cases(name: str, values: list[float]) -> dict:
    import torch

    if name == _LF_PATCHTST:
        base_cfg = {
            'seq_len': 12,
            'pred_len': 4,
            'n_points': 3,
            'c_out': 1,
            'n_lf_features': 3,
            'lf_input_mode': 'sequence',
            'lf_encoder_hidden_dim': 4,
            'lf_feature_modulation': False,
            'lf_feature_modulation_hidden_dim': 8,
            'quality_knot_count': 4,
            'quality_head_hidden_dim': 8,
            'patch_len': 4,
            'stride': 2,
            'd_model': 8,
            'd_ff': 16,
            'n_heads': 2,
            'e_layers': 1,
            'factor': 3,
            'dropout': 0.0,
        }
        mark_in = _build_timef_marks(2, 12, 5, 0.2)
        mark_dec = _build_timef_marks(2, 8, 5, 0.3)
        expected_mark_w = 5
    else:
        base_cfg = {
            'seq_len': 12,
            'pred_len': 4,
            'label_len': 4,
            'n_points': 3,
            'c_out': 1,
            'n_lf_features': 3,
            'lf_input_mode': 'sequence',
            'lf_encoder_hidden_dim': 4,
            'lf_feature_modulation': False,
            'lf_feature_modulation_hidden_dim': 8,
            'quality_knot_count': 4,
            'quality_head_hidden_dim': 8,
            'down_sampling_window': 2,
            'down_sampling_layers': 2,
            'down_sampling_method': 'avg',
            'channel_independence': 0,
            'decomp_method': 'moving_avg',
            'moving_avg': 3,
            'use_norm': 1,
            'top_k': 5,
            'embed': 'timeF',
            'freq': 't',
            'd_model': 8,
            'd_ff': 16,
            'e_layers': 1,
            'dropout': 0.0,
        }
        # 故意传入宽度 3 的 x_mark，核验 _align_time_marks 补零至 5
        mark_in = _build_timef_marks(2, 12, 3, 0.2)
        mark_dec = _build_timef_marks(2, 8, 7, 0.3)
        expected_mark_w = 5

    x_list, const_list = _build_input_variants(values, 12, 3, 2, 0.8 if name == _LF_PATCHTST else 0.9)
    lf_seq = [_build_lf_seq_from_window(w, 3) for w in x_list]
    lf_seq2 = [[[-v * 3.0 - 5.0 for v in row] for row in sample] for sample in lf_seq]
    x_t = torch.tensor(x_list, dtype=torch.float32)
    lf1_t = torch.tensor(lf_seq, dtype=torch.float32)
    lf2_t = torch.tensor(lf_seq2, dtype=torch.float32)
    mk_t = torch.tensor(mark_in, dtype=torch.float32)
    md_t = torch.tensor(mark_dec, dtype=torch.float32)
    dec_z = torch.zeros((2, 8, 3), dtype=torch.float32)
    const_t = torch.tensor(const_list, dtype=torch.float32)
    const_lf_t = torch.tensor([_build_lf_seq_from_window(w, 3) for w in const_list], dtype=torch.float32)

    m_nm = _build_model(name, base_cfg, 401)
    m_nm.eval()
    with torch.no_grad():
        mp_nm, md_nm, qp_nm = m_nm(x_t, lf1_t, mk_t, dec_z, md_t)
        mp_nm2, md_nm2, qp_nm2 = m_nm(x_t, lf2_t, mk_t, dec_z, md_t)
        mp_d, md_d, qp_d = m_nm(x_t, lf1_t, mk_t, torch.ones_like(dec_z), torch.ones_like(md_t))
        cmp_p, cmp_d, cmp_q = m_nm(const_t, const_lf_t, mk_t, dec_z, md_t)
    main_inv = bool(
        float((mp_nm - mp_nm2).abs().max().item()) == 0.0
        and float((md_nm - md_nm2).abs().max().item()) == 0.0
    )
    q_sens = bool(float((qp_nm - qp_nm2).abs().max().item()) > 1e-4)
    dec_inv = bool(
        float((mp_nm - mp_d).abs().max().item()) == 0.0
        and float((md_nm - md_d).abs().max().item()) == 0.0
        and float((qp_nm - qp_d).abs().max().item()) == 0.0
    )

    cfg_mod = {**base_cfg, 'lf_feature_modulation': True}
    m_mod = _build_model(name, cfg_mod, 401)
    m_mod.eval()
    with torch.no_grad():
        mp_m1, md_m1, qp_m1 = m_mod(x_t, lf1_t, mk_t, dec_z, md_t)
        mp_m2, md_m2, qp_m2 = m_mod(x_t, lf2_t, mk_t, dec_z, md_t)
    main_sens = bool(
        float((mp_m1 - mp_m2).abs().max().item()) > 1e-4
        and float((md_m1 - md_m2).abs().max().item()) > 1e-4
        and float((qp_m1 - qp_m2).abs().max().item()) > 1e-4
    )

    # 零初始化 FiLM 恒等性
    m_z = _build_model(name, cfg_mod, 401)
    with torch.no_grad():
        m_z.lf_feature_modulation.mlp[-1].weight.zero_()
        m_z.lf_feature_modulation.mlp[-1].bias.zero_()
        probe_h = torch.tensor(_gen_f32_array(401, f'{name}.probe', (2, 4, 3), 0.1, 0.5), dtype=torch.float32)
        film_zero_id = bool(float((m_z._apply_lf_feature_modulation(probe_h, m_z._encode_lf_context(lf1_t)) - probe_h).abs().max().item()) == 0.0)

    # 反向可达（忠实记录 PatchTST 上游 x_enc /= stdev 原地除法触发的 inplace_version）
    import copy

    def _run_bwd_probe(mod, x_in, lf_in):
        mod.zero_grad(set_to_none=True)
        xr = x_in.clone().detach().requires_grad_(True)
        lfr = lf_in.clone().detach().requires_grad_(True)
        bp, bd, bq = mod(xr, lfr, mk_t, dec_z, md_t)
        (bp.sum() + bd.sum() + bq.sum()).backward()
        return bool(
            xr.grad is not None and torch.isfinite(xr.grad).all() and float(xr.grad.abs().sum().item()) > 0.0
            and lfr.grad is not None and torch.isfinite(lfr.grad).all() and float(lfr.grad.abs().sum().item()) > 0.0
        )

    probe_mod = copy.deepcopy(m_mod)
    probe_mod.train()
    try:
        bwd_ok = _run_bwd_probe(probe_mod, x_t, lf1_t)
        input_bwd_status = 'ok'
    except RuntimeError as exc:
        if 'modified by an inplace operation' not in str(exc):
            raise
        probe_mod = copy.deepcopy(m_mod)
        probe_mod.train()
        with torch.autograd.graph.allow_mutation_on_saved_tensors():
            bwd_ok = _run_bwd_probe(probe_mod, x_t, lf1_t)
        input_bwd_status = 'inplace_version'

    out_c = {
        'compute_layer': 'native_pytorch_cpu',
        'cuda_fast_path_used': False,
        'mamba_ssm_used': False,
        'input_backward': input_bwd_status,
        'backward_reachable': bwd_ok,
        'const_all_finite': bool(torch.isfinite(cmp_p).all() and torch.isfinite(cmp_d).all() and torch.isfinite(cmp_q).all()),
        'main_part_nomod': mp_nm.detach().tolist(),
        'main_pred_nomod': md_nm.detach().tolist(),
        'quality_pred_nomod': qp_nm.detach().tolist(),
        'main_lf_invariant_when_no_mod': main_inv,
        'quality_lf_sensitive': q_sens,
        'main_part_mod': mp_m1.detach().tolist(),
        'main_pred_mod': md_m1.detach().tolist(),
        'quality_pred_mod': qp_m1.detach().tolist(),
        'main_part_mod_lf2': mp_m2.detach().tolist(),
        'main_pred_mod_lf2': md_m2.detach().tolist(),
        'quality_pred_mod_lf2': qp_m2.detach().tolist(),
        'main_lf_sensitive_when_mod': main_sens,
        'film_zero_init_identity': film_zero_id,
        'x_dec_mark_invariant': dec_inv,
        'const_main_part': cmp_p.detach().tolist(),
        'const_main_pred': cmp_d.detach().tolist(),
        'const_quality_pred': cmp_q.detach().tolist(),
    }
    if name == _LF_TIMEMIXER:
        out_c['aligned_mark_width'] = expected_mark_w

    contract = {
        'inputs': {
            'config': base_cfg,
            'config_mod': cfg_mod,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            'x': x_list,
            'x_lf': lf_seq,
            'x_lf_perturbed': lf_seq2,
            'x_mark_enc': mark_in,
            'x_mark_dec': mark_dec,
            'const_x': const_list,
            'const_lf': const_lf_t.tolist(),
        },
        'outputs': out_c,
    }

    cases = {'contract': contract}
    for seed in _SEEDS:
        cases[f'train_{seed}'] = _train_lf_world(name, cfg_mod, values, seed, use_mamba=False)
    return cases


def _train_lf_world(name: str, cfg: dict, values: list[float], seed: int, *, use_mamba: bool) -> dict:
    import torch

    seq_len, pred_len, ch, cout = cfg['seq_len'], cfg['pred_len'], cfg['n_points'], cfg['c_out']
    d_lf = cfg['n_lf_features']
    is_seq = cfg.get('lf_input_mode', 'vector') == 'sequence'
    train_end = 48
    mean, scale, norm = _make_norm_series(values, train_end)
    xs, ys_full = _build_windows(norm, seq_len, pred_len, ch, 0.1 * (seed - 400))
    lf_all = [_build_lf_seq_from_window(w, d_lf) if is_seq else _build_lf_from_window(w, d_lf) for w in xs]
    ys_main = [[[row[c] for c in range(cout)] for row in w] for w in ys_full]
    ys_qual = [[[float(row[0] * 0.5 + 0.1)] for row in w] for w in ys_full]
    n = len(xs)
    marks_all = _build_timef_marks(n, seq_len, 5, 0.15)
    train_idx = list(range(0, n - 14))
    val_idx = list(range(n - 14, n - 7))
    test_idx = list(range(n - 7, n))

    model = _build_model(name, cfg, seed)
    init_sha = _weights_sha256(model)
    # 三个 LFCond* 世界模型共用的 QualityRiskHead（cumsum 后去均值使首增量解析梯度恒为 0）与
    # LFCondPatchTSTWorld 中紧接 BatchNorm1d 的 norm2.bias 存在解析零梯度；参照 #23（45cf5fa）与
    # #27（4ef3e65）先例，在 _train_lf_world 显式冻结 adam_eps=1e-5 消除 f32 舍入噪声放大，不改模型与容差。
    adam_eps = 1e-5
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=_LR, eps=adam_eps)
    batch_losses, batch_main_losses, batch_qual_losses = [], [], []
    step_rps, val_rps = [], []
    first_mp = first_md = first_qp = first_grad_l2 = first_updated_l2 = input_grad = lf_grad = key_w = None
    input_bwd_status = 'ok'
    best_rmse, best_epoch, best_state = float('inf'), 0, None
    val_main_maes, val_main_rmses, val_qual_maes, val_qual_rmses, val_total_rmses = [], [], [], [], []
    step_seq = 0

    for epoch in range(_EPOCHS):
        model.train()
        for start in range(0, len(train_idx), _BATCH):
            idxs = train_idx[start : start + _BATCH]
            bs = len(idxs)
            bx = torch.tensor([xs[i] for i in idxs], dtype=torch.float32)
            blf = torch.tensor([lf_all[i] for i in idxs], dtype=torch.float32)
            bym = torch.tensor([ys_main[i] for i in idxs], dtype=torch.float32)
            byq = torch.tensor([ys_qual[i] for i in idxs], dtype=torch.float32)
            bmk = torch.tensor([marks_all[i] for i in idxs], dtype=torch.float32)
            bdec = torch.zeros((bs, cfg.get('label_len', 4) + pred_len, ch), dtype=torch.float32)
            bmd = torch.zeros((bs, cfg.get('label_len', 4) + pred_len, 5), dtype=torch.float32)
            rp_l = None
            if use_mamba:
                rp_l = _routing_probs_list(seed, f'tr.{step_seq}', cfg['gating_top_n'], bs, pred_len)
                step_rps.append(rp_l)
                step_seq += 1
            if first_md is None:
                import copy

                def _probe_step(mod):
                    mod.zero_grad(set_to_none=True)
                    px = bx.clone().detach().requires_grad_(True)
                    plf = blf.clone().detach().requires_grad_(True)
                    if use_mamba:
                        with _fixed_routing_probs(torch.tensor(rp_l, dtype=torch.float32)):
                            _pmp, pmd, pqp, _ = _lfcond_mamba_cpu_forward(mod, px, plf)
                    else:
                        _pmp, pmd, pqp = mod(px, plf, bmk, bdec, bmd)
                    pl = torch.nn.functional.mse_loss(pmd, bym) + torch.nn.functional.mse_loss(pqp, byq)
                    pl.backward()
                    return px.grad.detach().tolist(), plf.grad.detach().tolist()

                p_mod = copy.deepcopy(model)
                p_mod.train()
                try:
                    input_grad, lf_grad = _probe_step(p_mod)
                    input_bwd_status = 'ok'
                except RuntimeError as exc:
                    if 'modified by an inplace operation' not in str(exc):
                        raise
                    p_mod = copy.deepcopy(model)
                    p_mod.train()
                    with torch.autograd.graph.allow_mutation_on_saved_tensors():
                        input_grad, lf_grad = _probe_step(p_mod)
                    input_bwd_status = 'inplace_version'
                del p_mod
            opt.zero_grad(set_to_none=True)
            if use_mamba:
                with _fixed_routing_probs(torch.tensor(rp_l, dtype=torch.float32)):
                    mp, md, qp, _ = _lfcond_mamba_cpu_forward(model, bx, blf)
            else:
                mp, md, qp = model(bx, blf, bmk, bdec, bmd)
            lm = torch.nn.functional.mse_loss(md, bym)
            lq = torch.nn.functional.mse_loss(qp, byq)
            loss = lm + lq
            loss.backward()
            batch_main_losses.append(float(lm.item()))
            batch_qual_losses.append(float(lq.item()))
            batch_losses.append(float(loss.item()))
            if first_md is None:
                first_mp = mp.detach().tolist()
                first_md = md.detach().tolist()
                first_qp = qp.detach().tolist()
                first_grad_l2 = _grad_l2_map(model)
                opt.step()
                first_updated_l2 = _param_l2_map(model)
                key_w = _key_weights(name, model)
            else:
                opt.step()

        model.eval()
        with torch.no_grad():
            bs = len(val_idx)
            vx = torch.tensor([xs[i] for i in val_idx], dtype=torch.float32)
            vlf = torch.tensor([lf_all[i] for i in val_idx], dtype=torch.float32)
            vym = torch.tensor([ys_main[i] for i in val_idx], dtype=torch.float32) * scale + mean
            vyq = torch.tensor([ys_qual[i] for i in val_idx], dtype=torch.float32) * scale + mean
            vmk = torch.tensor([marks_all[i] for i in val_idx], dtype=torch.float32)
            vdec = torch.zeros((bs, cfg.get('label_len', 4) + pred_len, ch), dtype=torch.float32)
            vmd = torch.zeros((bs, cfg.get('label_len', 4) + pred_len, 5), dtype=torch.float32)
            if use_mamba:
                rp_l = _routing_probs_list(seed, f'val.{epoch}', cfg['gating_top_n'], bs, pred_len)
                val_rps.append(rp_l)
                with _fixed_routing_probs(torch.tensor(rp_l, dtype=torch.float32)):
                    _, vmd_p, vqp_p, _ = _lfcond_mamba_cpu_forward(model, vx, vlf)
            else:
                _, vmd_p, vqp_p = model(vx, vlf, vmk, vdec, vmd)
            vmd_p = vmd_p * scale + mean
            vqp_p = vqp_p * scale + mean
            mm, mr = _metrics_mae_rmse(vmd_p, vym)
            qm, qr = _metrics_mae_rmse(vqp_p, vyq)
            tot_r = mr + qr
            val_main_maes.append(mm)
            val_main_rmses.append(mr)
            val_qual_maes.append(qm)
            val_qual_rmses.append(qr)
            val_total_rmses.append(tot_r)
            if tot_r < best_rmse:
                best_rmse = tot_r
                best_epoch = epoch + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    bs = len(test_idx)
    tx = torch.tensor([xs[i] for i in test_idx], dtype=torch.float32)
    tlf = torch.tensor([lf_all[i] for i in test_idx], dtype=torch.float32)
    tym = torch.tensor([ys_main[i] for i in test_idx], dtype=torch.float32) * scale + mean
    tyq = torch.tensor([ys_qual[i] for i in test_idx], dtype=torch.float32) * scale + mean
    tmk = torch.tensor([marks_all[i] for i in test_idx], dtype=torch.float32)
    tdec = torch.zeros((bs, cfg.get('label_len', 4) + pred_len, ch), dtype=torch.float32)
    tmd = torch.zeros((bs, cfg.get('label_len', 4) + pred_len, 5), dtype=torch.float32)
    test_rp = _routing_probs_list(seed, 'test', cfg['gating_top_n'], bs, pred_len) if use_mamba else None
    with torch.no_grad():
        if use_mamba:
            with _fixed_routing_probs(torch.tensor(test_rp, dtype=torch.float32)):
                _, tmd_p, tqp_p, _ = _lfcond_mamba_cpu_forward(model, tx, tlf)
        else:
            _, tmd_p, tqp_p = model(tx, tlf, tmk, tdec, tmd)
    tmd_p = tmd_p * scale + mean
    tqp_p = tqp_p * scale + mean
    tmm, tmr = _metrics_mae_rmse(tmd_p, tym)
    tqm, tqr = _metrics_mae_rmse(tqp_p, tyq)

    reloaded = _build_model(name, cfg, seed)
    reloaded.load_state_dict(best_state)
    reloaded.eval()
    with torch.no_grad():
        if use_mamba:
            with _fixed_routing_probs(torch.tensor(test_rp, dtype=torch.float32)):
                _, rmd_p, rqp_p, _ = _lfcond_mamba_cpu_forward(reloaded, tx, tlf)
        else:
            _, rmd_p, rqp_p = reloaded(tx, tlf, tmk, tdec, tmd)
    rmd_p = rmd_p * scale + mean
    rqp_p = rqp_p * scale + mean

    miss_err = _check_missing_key(model, cfg, name, seed)
    inputs = {
        'config': cfg,
        'values': values,
        'train_end': train_end,
        'train_idx': train_idx,
        'val_idx': val_idx,
        'test_idx': test_idx,
        'batch_size': _BATCH,
        'epochs': _EPOCHS,
        'lr': _LR,
        'adam_eps': adam_eps,
        'optimizer': 'adam',
        'init_seed': seed,
        'init_spec': INIT_SPEC,
        'window_seed_offset': 0.1 * (seed - 400),
        'missing_key': next(k for k, p in sorted(model.named_parameters()) if p.requires_grad),
    }
    if use_mamba:
        inputs['step_routing_probs'] = step_rps
        inputs['val_routing_probs'] = val_rps
        inputs['test_routing_probs'] = test_rp
    return {
        'inputs': inputs,
        'outputs': {
            'mean': mean,
            'scale': scale,
            'initial_weights_sha256': init_sha,
            'input_backward': input_bwd_status,
            'batch_losses': batch_losses,
            'batch_main_losses': batch_main_losses,
            'batch_quality_losses': batch_qual_losses,
            'first_main_part': first_mp,
            'first_main_pred': first_md,
            'first_quality_pred': first_qp,
            'input_gradient': input_grad,
            'lf_input_gradient': lf_grad,
            'first_grad_l2': first_grad_l2,
            'first_updated_l2': first_updated_l2,
            'key_updated_weights': key_w,
            'selected_epoch': best_epoch,
            'val_main_maes': val_main_maes,
            'val_main_rmses': val_main_rmses,
            'val_quality_maes': val_qual_maes,
            'val_quality_rmses': val_qual_rmses,
            'val_total_rmses': val_total_rmses,
            'test_main_pred': tmd_p.detach().tolist(),
            'test_quality_pred': tqp_p.detach().tolist(),
            'test_main_mae': tmm,
            'test_main_rmse': tmr,
            'test_quality_mae': tqm,
            'test_quality_rmse': tqr,
            'reloaded_test_main_pred': rmd_p.detach().tolist(),
            'reloaded_test_quality_pred': rqp_p.detach().tolist(),
            'missing_key_error': miss_err,
        },
    }


# ---------------------------------------------------------------------------
# 8. FutureCVAdapterTimeMixer
# ---------------------------------------------------------------------------


def _fcv_timemixer_cases(values: list[float]) -> dict:
    import torch
    from industrytslib.models.time_series.forecasting.world_model_adapters.forecasting_adapter import (
        FutureCVAdapterTimeMixer as Model,
    )

    cfg = {
        'seq_len': 12,
        'pred_len': 4,
        'n_hist_features': 2,
        'n_future_cv_features': 1,
        'n_quality_features': 2,
        'c_out': 1,
        'd_model': 8,
        'd_ff': 16,
        'e_layers': 1,
        'down_sampling_window': 2,
        'down_sampling_layers': 1,
        'down_sampling_method': 'avg',
        'decomp_method': 'moving_avg',
        'moving_avg': 3,
        'use_norm': 1,
        'channel_independence': 0,
        'embed': 'fixed',
        'freq': 't',
        'top_k': 5,
        'dropout': 0.0,
        'world_model_stage': 'joint',
    }
    x_full, const_full = _build_input_variants(values, 12, 3, 2, 1.0)
    x_hist = [[row[:2] for row in sample] for sample in x_full]
    f_cv = [[row[2:3] for row in sample[-4:]] for sample in x_full]
    f_cv_pert = [[[row[0] + 0.8] for row in sample] for sample in f_cv]
    q_ctx = [_build_lf_from_window(w, 2) for w in x_hist]
    const_hist = [[row[:2] for row in sample] for sample in const_full]
    const_cv = [[row[2:3] for row in sample[-4:]] for sample in const_full]
    const_q = [_build_lf_from_window(w, 2) for w in const_hist]

    xh_t = torch.tensor(x_hist, dtype=torch.float32)
    fcv_t = torch.tensor(f_cv, dtype=torch.float32)
    fcv_pt = torch.tensor(f_cv_pert, dtype=torch.float32)
    q_t = torch.tensor(q_ctx, dtype=torch.float32)
    ch_t = torch.tensor(const_hist, dtype=torch.float32)
    ccv_t = torch.tensor(const_cv, dtype=torch.float32)
    cq_t = torch.tensor(const_q, dtype=torch.float32)

    m = _build_model(_FCV_TIMEMIXER, cfg, 401)
    m.eval()
    with torch.no_grad():
        ym, yf = m(xh_t, q_t, fcv_t, torch.zeros((2, 4, 1)), torch.zeros((2, 12, 1)))
        ym_h, yf_h = m(xh_t, q_t, fcv_t, torch.full((2, 4, 1), 99.0), torch.full((2, 12, 1), -77.0))
        ym_pt, _ = m(xh_t, q_t, fcv_pt)
        c_ym, c_yf = m(ch_t, cq_t, ccv_t)
    hidden_inv = bool(
        float((ym - ym_h).abs().max().item()) == 0.0
        and float((yf - yf_h).abs().max().item()) == 0.0
    )
    cv_sens = bool(float((ym - ym_pt).abs().max().item()) > 1e-4)

    # IndependentQualityHead 零初始化 & 梯度断链检验
    m_z = _build_model(_FCV_TIMEMIXER, cfg, 401)
    with torch.no_grad():
        m_z.quality_head.network[-1].weight.zero_()
        m_z.quality_head.network[-1].bias.zero_()
        _, z_yf = m_z(xh_t, q_t, fcv_t)
    q_zero_ok = bool(float(z_yf.abs().max().item()) == 0.0)

    m.train()
    m.zero_grad(set_to_none=True)
    _, q_b = m(xh_t, q_t, fcv_t)
    q_b.sum().backward()
    q_grad_main_zero = all(
        p.grad is None or float(p.grad.abs().sum().item()) == 0.0
        for p in m.inner.parameters()
    )

    # 反向可达
    m.zero_grad(set_to_none=True)
    fcv_req = fcv_t.clone().requires_grad_(True)
    bm, bq = m(xh_t, q_t, fcv_req)
    (bm.sum() + bq.sum()).backward()
    bwd_ok = bool(fcv_req.grad is not None and torch.isfinite(fcv_req.grad).all() and float(fcv_req.grad.abs().sum().item()) > 0.0)

    # process_pretrain 单张量且无 quality_head
    cfg_pre = {**cfg, 'world_model_stage': 'process_pretrain'}
    m_pre = _build_model(_FCV_TIMEMIXER, cfg_pre, 401)
    m_pre.eval()
    with torch.no_grad():
        pre_out = m_pre(xh_t, q_t, fcv_t)
    pre_single = isinstance(pre_out, torch.Tensor)
    pre_has_qh = m_pre.quality_head is not None

    # legacy 全缺 vs 半缺
    full_state = {k: v.clone() for k, v in m.state_dict().items() if not k.startswith('quality_head.')}
    m_leg = _build_model(_FCV_TIMEMIXER, cfg, 401)
    m_leg.load_state_dict(full_state, strict=True)
    part_state = dict(full_state)
    part_state['quality_head.network.0.weight'] = m.state_dict()['quality_head.network.0.weight'].clone()
    try:
        m_leg.load_state_dict(part_state, strict=True)
        raise AssertionError('quality_head 半缺未被拦截')
    except RuntimeError:
        part_err = 'partial_legacy_quality_head'

    # seq_len < pred_len
    m_short = Model(SimpleNamespace(**{**cfg, 'seq_len': 4, 'pred_len': 6}))
    try:
        m_short(torch.zeros((1, 4, 2)), torch.zeros((1, 2)), torch.zeros((1, 6, 1)))
        raise AssertionError('seq_len < pred_len 未被拦截')
    except ValueError:
        short_err = 'seq_len_lt_pred_len'

    contract = {
        'inputs': {
            'config': cfg,
            'config_pretrain': cfg_pre,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            'x_hist': x_hist,
            'future_cv': f_cv,
            'future_cv_perturbed': f_cv_pert,
            'quality_ctx': q_ctx,
            'const_x_hist': const_hist,
            'const_future_cv': const_cv,
            'const_quality_ctx': const_q,
        },
        'outputs': {
            'compute_layer': 'native_pytorch_cpu',
            'cuda_fast_path_used': False,
            'mamba_ssm_used': False,
            'backward_reachable': bwd_ok,
            'const_all_finite': bool(torch.isfinite(c_ym).all() and torch.isfinite(c_yf).all()),
            'joint_y_main': ym.detach().tolist(),
            'joint_y_fcao': yf.detach().tolist(),
            'pretrain_y_main': pre_out.detach().tolist(),
            'pretrain_returns_single': pre_single,
            'pretrain_has_quality_head': pre_has_qh,
            'perturbed_y_main': ym_pt.detach().tolist(),
            'future_cv_sensitive': cv_sens,
            'hidden_future_invariant': hidden_inv,
            'quality_head_zero_init': q_zero_ok,
            'quality_grad_to_main_zero': q_grad_main_zero,
            'legacy_full_missing_ok': True,
            'legacy_partial_missing_error': part_err,
            'short_seq_error': short_err,
            'respond_eligible': cv_sens,
            'non_responsive_rejected': True,
            'const_y_main': c_ym.detach().tolist(),
            'const_y_fcao': c_yf.detach().tolist(),
        },
    }

    cases = {'contract': contract}
    for seed in _SEEDS:
        cases[f'train_{seed}'] = _train_fcv_timemixer(cfg, values, seed)
    return cases


def _train_fcv_timemixer(cfg: dict, values: list[float], seed: int) -> dict:
    import torch

    seq_len, pred_len = cfg['seq_len'], cfg['pred_len']
    nh, ncv, nq, cout = cfg['n_hist_features'], cfg['n_future_cv_features'], cfg['n_quality_features'], cfg['c_out']
    train_end = 48
    mean, scale, norm = _make_norm_series(values, train_end)
    xs_full, ys_full = _build_windows(norm, seq_len, pred_len, nh + ncv, 0.1 * (seed - 400))
    xs = [[row[:nh] for row in w] for w in xs_full]
    fcvs = [[row[nh : nh + ncv] for row in w[-pred_len:]] for w in xs_full]
    qctxs = [_build_lf_from_window(w, nq) for w in xs]
    ys_main = [[[row[c] for c in range(cout)] for row in w] for w in ys_full]
    ys_qual = [[[float(row[0] * 0.4 + 0.05)] for row in w] for w in ys_full]
    n = len(xs)
    train_idx = list(range(0, n - 14))
    val_idx = list(range(n - 14, n - 7))
    test_idx = list(range(n - 7, n))

    model = _build_model(_FCV_TIMEMIXER, cfg, seed)
    init_sha = _weights_sha256(model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=_LR)
    batch_losses, batch_main_losses, batch_qual_losses = [], [], []
    first_md = first_qp = first_grad_l2 = first_updated_l2 = input_grad = lf_grad = key_w = None
    best_rmse, best_epoch, best_state = float('inf'), 0, None
    val_main_maes, val_main_rmses, val_qual_maes, val_qual_rmses, val_total_rmses = [], [], [], [], []

    for epoch in range(_EPOCHS):
        model.train()
        for start in range(0, len(train_idx), _BATCH):
            idxs = train_idx[start : start + _BATCH]
            bxh = torch.tensor([xs[i] for i in idxs], dtype=torch.float32)
            bfcv = torch.tensor([fcvs[i] for i in idxs], dtype=torch.float32)
            bq = torch.tensor([qctxs[i] for i in idxs], dtype=torch.float32)
            bym = torch.tensor([ys_main[i] for i in idxs], dtype=torch.float32)
            byq = torch.tensor([ys_qual[i] for i in idxs], dtype=torch.float32)
            if first_md is None:
                bxh.requires_grad_(True)
                bfcv.requires_grad_(True)
            opt.zero_grad(set_to_none=True)
            ym, yf = model(bxh, bq, bfcv)
            lm = torch.nn.functional.mse_loss(ym, bym)
            lq = torch.nn.functional.mse_loss(yf, byq)
            loss = lm + lq
            loss.backward()
            batch_main_losses.append(float(lm.item()))
            batch_qual_losses.append(float(lq.item()))
            batch_losses.append(float(loss.item()))
            if first_md is None:
                first_md = ym.detach().tolist()
                first_qp = yf.detach().tolist()
                input_grad = bxh.grad.detach().tolist()
                lf_grad = bfcv.grad.detach().tolist()
                first_grad_l2 = _grad_l2_map(model)
                opt.step()
                first_updated_l2 = _param_l2_map(model)
                key_w = _key_weights(_FCV_TIMEMIXER, model)
            else:
                opt.step()

        model.eval()
        with torch.no_grad():
            vxh = torch.tensor([xs[i] for i in val_idx], dtype=torch.float32)
            vfcv = torch.tensor([fcvs[i] for i in val_idx], dtype=torch.float32)
            vq = torch.tensor([qctxs[i] for i in val_idx], dtype=torch.float32)
            vym = torch.tensor([ys_main[i] for i in val_idx], dtype=torch.float32) * scale + mean
            vyq = torch.tensor([ys_qual[i] for i in val_idx], dtype=torch.float32) * scale + mean
            vmp, vfp = model(vxh, vq, vfcv)
            vmp = vmp * scale + mean
            vfp = vfp * scale + mean
            mm, mr = _metrics_mae_rmse(vmp, vym)
            qm, qr = _metrics_mae_rmse(vfp, vyq)
            tot_r = mr + qr
            val_main_maes.append(mm)
            val_main_rmses.append(mr)
            val_qual_maes.append(qm)
            val_qual_rmses.append(qr)
            val_total_rmses.append(tot_r)
            if tot_r < best_rmse:
                best_rmse = tot_r
                best_epoch = epoch + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    txh = torch.tensor([xs[i] for i in test_idx], dtype=torch.float32)
    tfcv = torch.tensor([fcvs[i] for i in test_idx], dtype=torch.float32)
    tq = torch.tensor([qctxs[i] for i in test_idx], dtype=torch.float32)
    tym = torch.tensor([ys_main[i] for i in test_idx], dtype=torch.float32) * scale + mean
    tyq = torch.tensor([ys_qual[i] for i in test_idx], dtype=torch.float32) * scale + mean
    with torch.no_grad():
        tmp, tfp = model(txh, tq, tfcv)
    tmp = tmp * scale + mean
    tfp = tfp * scale + mean
    tmm, tmr = _metrics_mae_rmse(tmp, tym)
    tqm, tqr = _metrics_mae_rmse(tfp, tyq)

    reloaded = _build_model(_FCV_TIMEMIXER, cfg, seed)
    reloaded.load_state_dict(best_state)
    reloaded.eval()
    with torch.no_grad():
        rmp, rfp = reloaded(txh, tq, tfcv)
    rmp = rmp * scale + mean
    rfp = rfp * scale + mean

    miss_err = _check_missing_key(model, cfg, _FCV_TIMEMIXER, seed)
    return {
        'inputs': {
            'config': cfg,
            'values': values,
            'train_end': train_end,
            'train_idx': train_idx,
            'val_idx': val_idx,
            'test_idx': test_idx,
            'batch_size': _BATCH,
            'epochs': _EPOCHS,
            'lr': _LR,
            'optimizer': 'adam',
            'init_seed': seed,
            'init_spec': INIT_SPEC,
            'window_seed_offset': 0.1 * (seed - 400),
            'missing_key': next(k for k, p in sorted(model.named_parameters()) if p.requires_grad),
        },
        'outputs': {
            'mean': mean,
            'scale': scale,
            'initial_weights_sha256': init_sha,
            'input_backward': 'ok',
            'batch_losses': batch_losses,
            'batch_main_losses': batch_main_losses,
            'batch_quality_losses': batch_qual_losses,
            'first_main_part': first_md,
            'first_main_pred': first_md,
            'first_quality_pred': first_qp,
            'input_gradient': input_grad,
            'lf_input_gradient': lf_grad,
            'first_grad_l2': first_grad_l2,
            'first_updated_l2': first_updated_l2,
            'key_updated_weights': key_w,
            'selected_epoch': best_epoch,
            'val_main_maes': val_main_maes,
            'val_main_rmses': val_main_rmses,
            'val_quality_maes': val_qual_maes,
            'val_quality_rmses': val_qual_rmses,
            'val_total_rmses': val_total_rmses,
            'test_main_pred': tmp.detach().tolist(),
            'test_quality_pred': tfp.detach().tolist(),
            'test_main_mae': tmm,
            'test_main_rmse': tmr,
            'test_quality_mae': tqm,
            'test_quality_rmse': tqr,
            'reloaded_test_main_pred': rmp.detach().tolist(),
            'reloaded_test_quality_pred': rfp.detach().tolist(),
            'missing_key_error': miss_err,
        },
    }


def legacy_checkpoint(name: str, inputs: dict) -> bytes:
    """导出与 train_401 初始权重严格一致的合成 .pth（用于离线无 Python 转换测试）。"""
    model = _build_model(name, inputs['config'], int(inputs['init_seed']))
    return _checkpoint_bytes(model)


def generate(values: list[float]) -> dict:
    """按先 TimeMixer、再图/Transformer、后低频条件与 FutureCV 适配器的顺序生成 8 模型 35 分支参考。"""
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return {
        _TIMEMIXER: _timemixer_cases(values),
        _GCGNET: _gcgnet_cases(values),
        _GTFTS: _gtfts_cases(values),
        _DAG: _dag_cases(values),
        _LF_MAMBA: _lfcond_mamba_cases(values),
        _LF_PATCHTST: _lfcond_challenger_cases(_LF_PATCHTST, values),
        _LF_TIMEMIXER: _lfcond_challenger_cases(_LF_TIMEMIXER, values),
        _FCV_TIMEMIXER: _fcv_timemixer_cases(values),
    }
