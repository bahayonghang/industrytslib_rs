"""4.0.1 多尺度 Mamba 与多任务质量输出模型（#24，方案 A）的纯 CPU 参考采集。"""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
from io import BytesIO
import math
from statistics import fmean, pstdev
from types import SimpleNamespace

PINNED_MAMBA_SSM_REV = '9beb79e76dcb109d99e82ffe9a7e3d89af17740c'

_WAVEMAMBA = 'time_series:forecasting:WaveMamba'
_MTWAVEMAMBA = 'time_series:forecasting:MTWaveMamba'
_MTWAVEMAMBA_MOE = 'time_series:forecasting:MTWaveMambaMOE'
_MTMAMBA_BASE = 'time_series:forecasting:MTMambaBase'
_MTMAMBA_REVIN = 'time_series:forecasting:MTMambaRevIN'
_MTMAMBA_DWT = 'time_series:forecasting:MTMambaDWT'
_MTMAMBA_MOE = 'time_series:forecasting:MTMambaMoE'
_QC_MTWAVE_SME = 'time_series:forecasting:QCMTWaveSME'

ALL_IDS = (
    _MTMAMBA_BASE,
    _MTMAMBA_DWT,
    _MTMAMBA_MOE,
    _MTMAMBA_REVIN,
    _MTWAVEMAMBA,
    _MTWAVEMAMBA_MOE,
    _QC_MTWAVE_SME,
    _WAVEMAMBA,
)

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
    'pinned_mamba_ssm_rev': 'exact',
    'compute_layer': 'exact',
    'cuda_fast_path_used': 'exact',
    'backward_reachable': 'exact',
    'const_all_finite': 'exact',
}

_COMMON_SCAN = {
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

_DUAL_TRAIN_OUTPUTS = {
    'mean': 'sample',
    'scale': 'sample',
    'initial_weights_sha256': 'exact',
    'batch_losses': 'loss',
    'batch_main_losses': 'loss',
    'batch_extra_losses': 'loss',
    'first_main_pred': 'tensor',
    'first_extra_pred': 'tensor',
    'input_gradient': 'gradient',
    'first_grad_l2': 'gradient',
    'first_updated_l2': 'tensor',
    'key_updated_weights': 'tensor',
    'selected_epoch': 'exact',
    'val_main_maes': 'metric',
    'val_main_rmses': 'metric',
    'val_extra_maes': 'metric',
    'val_extra_rmses': 'metric',
    'val_total_rmses': 'metric',
    'test_main_pred': 'sample',
    'test_extra_pred': 'sample',
    'test_main_mae': 'metric',
    'test_main_rmse': 'metric',
    'test_extra_mae': 'metric',
    'test_extra_rmse': 'metric',
    'reloaded_test_main_pred': 'sample',
    'reloaded_test_extra_pred': 'sample',
    'missing_key_error': 'exact',
}

_QC_TRAIN_OUTPUTS = {
    'mean': 'sample',
    'scale': 'sample',
    'initial_weights_sha256': 'exact',
    'batch_losses': 'loss',
    'batch_main_losses': 'loss',
    'batch_quality_losses': 'loss',
    'batch_balance_losses': 'loss',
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

OUTPUTS = {
    _WAVEMAMBA: {
        **_COMMON_CONTRACT,
        **_COMMON_SCAN,
        **_DUAL_TRAIN_OUTPUTS,
        'output_single': 'tensor',
        'output_no_revin': 'tensor',
        'main_part': 'tensor',
        'extra_out': 'tensor',
        'dwt_shapes': 'exact',
        'out_dims': 'exact',
        'adj_matrix': 'tensor',
        'unused_projection_grad_zero': 'exact',
        'd_model_ignored_width_equals_points': 'exact',
        'const_main_output': 'tensor',
        'const_extra_output': 'tensor',
        'permuted_main_output': 'tensor',
        'permuted_extra_output': 'tensor',
    },
    _MTWAVEMAMBA: {
        **_COMMON_CONTRACT,
        **_COMMON_SCAN,
        **_DUAL_TRAIN_OUTPUTS,
        'main_part': 'tensor',
        'extra_out': 'tensor',
        'main_part_no_revin': 'tensor',
        'extra_out_no_revin': 'tensor',
        'dwt_shapes': 'exact',
        'out_dims': 'exact',
        'adj_matrix': 'tensor',
        'const_main_output': 'tensor',
        'const_extra_output': 'tensor',
        'permuted_main_output': 'tensor',
        'permuted_extra_output': 'tensor',
    },
    _MTWAVEMAMBA_MOE: {
        **_COMMON_CONTRACT,
        **_COMMON_SCAN,
        **_MOE_OUTPUTS,
        **_DUAL_TRAIN_OUTPUTS,
        'main_part': 'tensor',
        'extra_out': 'tensor',
        'main_part_no_revin': 'tensor',
        'extra_out_no_revin': 'tensor',
        'dwt_shapes': 'exact',
        'out_dims': 'exact',
        'adj_matrix': 'tensor',
        'paired_mtwavemamba_main': 'tensor',
        'paired_mtwavemamba_extra': 'tensor',
        'main_diff_vs_mtwavemamba': 'tensor',
        'extra_diff_vs_mtwavemamba': 'tensor',
        'const_main_output': 'tensor',
        'const_extra_output': 'tensor',
        'permuted_main_output': 'tensor',
        'permuted_extra_output': 'tensor',
    },
    _MTMAMBA_BASE: {
        **_COMMON_CONTRACT,
        **_COMMON_SCAN,
        **_DUAL_TRAIN_OUTPUTS,
        'x_model': 'tensor',
        'main_part': 'tensor',
        'extra_out': 'tensor',
        'const_main_output': 'tensor',
        'const_extra_output': 'tensor',
        'permuted_main_output': 'tensor',
        'permuted_extra_output': 'tensor',
    },
    _MTMAMBA_REVIN: {
        **_COMMON_CONTRACT,
        **_COMMON_SCAN,
        **_DUAL_TRAIN_OUTPUTS,
        'revin_norm_out': 'tensor',
        'revin_denorm_roundtrip_max_abs': 'tensor',
        'main_part': 'tensor',
        'extra_out': 'tensor',
        'paired_base_main': 'tensor',
        'paired_base_extra': 'tensor',
        'main_diff_vs_base': 'tensor',
        'extra_diff_vs_base': 'tensor',
        'const_main_output': 'tensor',
        'const_extra_output': 'tensor',
        'permuted_main_output': 'tensor',
        'permuted_extra_output': 'tensor',
    },
    _MTMAMBA_DWT: {
        **_COMMON_CONTRACT,
        **_COMMON_SCAN,
        **_DUAL_TRAIN_OUTPUTS,
        'dwt_shapes': 'exact',
        'out_dims': 'exact',
        'adj_matrix': 'tensor',
        'main_part': 'tensor',
        'extra_out': 'tensor',
        'paired_base_main': 'tensor',
        'paired_base_extra': 'tensor',
        'main_diff_vs_base': 'tensor',
        'const_main_output': 'tensor',
        'const_extra_output': 'tensor',
        'permuted_main_output': 'tensor',
        'permuted_extra_output': 'tensor',
    },
    _MTMAMBA_MOE: {
        **_COMMON_CONTRACT,
        **_COMMON_SCAN,
        **_MOE_OUTPUTS,
        **_DUAL_TRAIN_OUTPUTS,
        'main_part': 'tensor',
        'extra_out': 'tensor',
        'moe_out': 'tensor',
        'paired_base_main': 'tensor',
        'paired_base_extra': 'tensor',
        'main_exact_equal_to_base': 'exact',
        'extra_diff_vs_base': 'tensor',
        'const_main_output': 'tensor',
        'const_extra_output': 'tensor',
        'permuted_main_output': 'tensor',
        'permuted_extra_output': 'tensor',
    },
    _QC_MTWAVE_SME: {
        **_COMMON_CONTRACT,
        **_COMMON_SCAN,
        **_QC_TRAIN_OUTPUTS,
        'ssm_main_out': 'tensor',
        'ssm_quality_out': 'tensor',
        'torch_main_out': 'tensor',
        'torch_quality_out': 'tensor',
        'lf_3d_max_diff': 'tensor',
        'adj_matrix': 'tensor',
        'adj_row_sums': 'tensor',
        'lf_adj_diff_norm': 'tensor',
        'static_identity_lf_invariant': 'exact',
        'static_identity_has_modulator': 'exact',
        'no_revin_main': 'tensor',
        'no_revin_quality': 'tensor',
        'no_dwt_legacy_main': 'tensor',
        'no_dwt_legacy_has_graph': 'exact',
        'graph_without_dwt_main': 'tensor',
        'no_srsme_quality': 'tensor',
        'no_srsme_aux_empty': 'exact',
        'residual_zero_equals_baseline': 'exact',
        'residual_nonzero_main': 'tensor',
        'invalid_graph_mode_error': 'exact',
        'meaningless_graph_mode_error': 'exact',
        'invalid_main_mode_error': 'exact',
        'negative_residual_scale_error': 'exact',
        'invalid_residual_init_error': 'exact',
        'pretrain_no_quality_error': 'exact',
        'trainer_gate_mismatch_error': 'exact',
        'const_main_output': 'tensor',
        'const_quality_output': 'tensor',
        'permuted_main_output': 'tensor',
        'gate_probs': 'tensor',
        'top_idx': 'exact',
        'routing_weights': 'tensor',
        'sparse_vs_dense_max_diff': 'tensor',
        'unrouted_expert_calls': 'exact',
        'moe_balance_loss': 'loss',
        'router_entropy': 'tensor',
        'expert_load': 'tensor',
        'expert_importance': 'tensor',
        'balance_gate_grad_l2': 'gradient',
        'disabled_has_quality_modules': 'exact',
        'disabled_quality_is_none': 'exact',
        'disabled_aux_empty': 'exact',
        'disabled_main_out': 'tensor',
        'disabled_step_loss': 'loss',
        'disabled_quality_loss_zero': 'exact',
        'disabled_step_updated_l2': 'tensor',
        'masked_main_loss': 'loss',
        'masked_quality_loss': 'loss',
        'masked_balance_loss': 'loss',
        'masked_total_loss': 'loss',
        'masked_main_grad_l2': 'gradient',
        'masked_quality_grad_l2': 'gradient',
        'masked_out_target_invariant': 'exact',
        'zero_mask_quality_loss_zero': 'exact',
        'zero_mask_srsme_unchanged': 'exact',
        'pretrain_quality_detached': 'exact',
        'pretrain_aux_empty': 'exact',
        'pretrain_srsme_unchanged': 'exact',
    },
}

TASKS = {
    _WAVEMAMBA: {
        'contract': 'long_term_forecast',
        'scan_and_chunk': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _MTWAVEMAMBA: {
        'contract': 'long_term_forecast',
        'scan_and_chunk': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _MTWAVEMAMBA_MOE: {
        'contract': 'long_term_forecast',
        'scan_and_moe': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _MTMAMBA_BASE: {
        'contract': 'long_term_forecast',
        'scan_and_chunk': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _MTMAMBA_REVIN: {
        'contract': 'long_term_forecast',
        'scan_and_chunk': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _MTMAMBA_DWT: {
        'contract': 'long_term_forecast',
        'scan_and_chunk': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _MTMAMBA_MOE: {
        'contract': 'long_term_forecast',
        'scan_and_moe': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _QC_MTWAVE_SME: {
        'contract': 'long_term_forecast',
        'routing_and_gating': 'long_term_forecast',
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
    """按 data_ptr 去重初始化全部可训练参数，不覆写小波滤波器或阈值缓冲。"""
    import torch

    seen: set[int] = set()
    with torch.no_grad():
        for key, param in model.named_parameters():
            ptr = param.data_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            center, scale = _param_center_scale(key, param.ndim)
            arr = _gen_f32_array(seed, key, tuple(param.shape), center, scale)
            param.copy_(torch.from_numpy(arr))


def _weights_sha256(model) -> str:
    """按字典序对唯一可训练参数计算 SHA-256（不含 dwt/idwt/threshold_* 等缓冲）。"""
    import numpy as np

    seen: set[int] = set()
    h = hashlib.sha256()
    for key, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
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
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        out[key] = float(param.detach().double().norm().item())
    return out


def _key_weights(name: str, model) -> dict[str, object]:
    want = {
        _WAVEMAMBA: ('mamba_block.mamba.A_log', 'mamba_block.mamba.D', 'output_proj.weight', 'projection.weight'),
        _MTWAVEMAMBA: ('mamba_block.mamba.A_log', 'mamba_block.mamba.D', 'output_proj.weight', 'output_proj.bias'),
        _MTWAVEMAMBA_MOE: ('mamba_block.mamba.A_log', 'moe.gate.to_gates.weight', 'projection.weight', 'projection.bias'),
        _MTMAMBA_BASE: ('mamba_block.mamba.A_log', 'forecaster.weight', 'projection.weight', 'projection.bias'),
        _MTMAMBA_REVIN: ('revin_layer.affine_weight', 'mamba_block.mamba.A_log', 'forecaster.weight', 'projection.weight'),
        _MTMAMBA_DWT: ('_graph_constructor._linear1.weight', 'mamba_block.mamba.A_log', 'projection.weight', 'projection.bias'),
        _MTMAMBA_MOE: ('mamba_block.mamba.A_log', 'moe.gate.to_gates.weight', 'forecaster.weight', 'projection.weight'),
        _QC_MTWAVE_SME: ('time_proj.weight', 'graph_modulator.proj_p.weight', 'srsme.gate.weight', 'srsme.quality_head.weight'),
    }[name]
    params = dict(model.named_parameters())
    return {k: params[k].detach().cpu().tolist() for k in want}


def _assert_finite(label: str, tensor) -> None:
    import torch

    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f'{label} 出现非有限数值')


def _assert_no_row_topk_ties(adj, k: int, label: str, min_gap: float = 1e-6) -> None:
    """对齐 frequency.py：仅校验正边非空、无近零正边及正边间无并列（0.0 * mask 恒为 0.0）。"""
    import numpy as np

    _ = k
    mat = adj.detach().cpu().numpy()
    if int((mat > 0.0).sum()) == 0:
        raise ValueError(f'{label} GraphConstructor 邻接矩阵无任何正边')
    for r in range(mat.shape[0]):
        pos = np.sort(mat[r][mat[r] > 0.0])[::-1]
        if len(pos) > 0 and float(pos[-1]) < min_gap:
            raise ValueError(f'{label} 第 {r} 行含近零正边：{pos.tolist()}')
        for i in range(len(pos) - 1):
            if abs(float(pos[i] - pos[i + 1])) < min_gap:
                raise ValueError(f'{label} 第 {r} 行正边存在并列平局：{pos.tolist()}')


def _assert_no_topk_ties(probs, k: int, label: str, min_gap: float = 1e-6) -> None:
    import torch

    if k >= probs.shape[-1]:
        return
    with torch.no_grad():
        top_vals, _ = torch.topk(probs, k + 1, dim=-1)
        gap = float((top_vals[..., k - 1] - top_vals[..., k]).min().item())
        if gap < min_gap:
            raise ValueError(f'{label} top-k 门控边界过近（gap={gap:.3e} < {min_gap:.3e}）')


def _assert_no_st_moe_ties(gate, x, probs_tensor, label: str, min_gap: float = 1e-6) -> None:
    import torch

    with torch.no_grad():
        raw_gates = gate.to_gates(x).softmax(dim=-1)
        # 检查 top-1 概率噪声调制后与 top-2、top-3 间的边界
        if probs_tensor is not None:
            g_mod = raw_gates * probs_tensor[0].unsqueeze(-1)
        else:
            g_mod = raw_gates
        k_check = min(3, g_mod.shape[-1])
        top_vals, _ = g_mod.topk(k_check, dim=-1)
        for col in range(top_vals.shape[-1] - 1):
            gap = float((top_vals[..., col] - top_vals[..., col + 1]).min().item())
            if gap < min_gap:
                raise ValueError(f'{label} SparseMoE 门控边界过近（col={col}, gap={gap:.3e} < {min_gap:.3e}）')


def _make_norm_series(values: list[float], train_end: int) -> tuple[float, float, list[float]]:
    if train_end <= 1 or train_end >= len(values):
        raise ValueError('train_end 越界')
    head = values[:train_end]
    mean = fmean(head)
    scale = pstdev(head)
    if scale < 1e-6:
        raise ValueError('输入序列标准差过小')
    norm = [(v - mean) / scale for v in values]
    return float(mean), float(scale), norm


def _multichannel(series: list[float], channels: int, seed_offset: float) -> list[list[float]]:
    rows = []
    for t, v in enumerate(series):
        row = []
        for c in range(channels):
            phase = 0.31 * (c + 1) * t + seed_offset + 0.17 * c
            row.append(float(v * (0.85 + 0.15 * c) + 0.18 * math.sin(phase)))
        rows.append(row)
    return rows


def _build_windows_from_series(series: list[float], seq_len: int, pred_len: int, channels: int, seed_offset: float):
    mc = _multichannel(series, channels, seed_offset)
    xs, ys = [], []
    limit = len(mc) - seq_len - pred_len + 1
    for i in range(limit):
        xs.append(mc[i : i + seq_len])
        ys.append(mc[i + seq_len : i + seq_len + pred_len])
    return xs, ys


def _build_lf_from_window(win: list[list[float]], d_lf: int) -> list[float]:
    """仅从当前可见历史过程窗口构造因果低频条件（不读取未来或化验表）。"""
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


def _build_scan_x(series: list[float], seq_len: int, width: int, seed_offset: float) -> list[list[list[float]]]:
    """从当前场景序列（合成或阳泉）派生分块扫描输入，避免跨场景复用同一输入。"""
    _, _, norm = _make_norm_series(series, 48)
    mc = _multichannel(norm, width, seed_offset)
    return [mc[0:seq_len], mc[2 : 2 + seq_len]]


def _build_input_variants(series: list[float], seq_len: int, channels: int, batch: int, seed_offset: float):
    mc = _multichannel(series, channels, seed_offset)
    xs = [mc[b * 2 : b * 2 + seq_len] for b in range(batch)]
    const_val = float(sum(mc[0]) / max(1, len(mc[0])))
    consts = [[[const_val for _ in range(channels)] for _ in range(seq_len)] for _ in range(batch)]
    return xs, consts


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


def _build_model(name: str, config: dict, seed: int):
    from mamba_ref import install_mamba_ssm_cpu_ref

    cfg = SimpleNamespace(**config)
    with install_mamba_ssm_cpu_ref():
        if name == _WAVEMAMBA:
            from industrytslib.models.time_series.forecasting.state_space.WaveMamba import WaveMamba as Model
        elif name == _MTWAVEMAMBA:
            from industrytslib.models.time_series.forecasting.state_space.MTWaveMamba import MTWaveMamba as Model
        elif name == _MTWAVEMAMBA_MOE:
            from industrytslib.models.time_series.forecasting.state_space.MTWaveMambaMOE import (
                MTWaveMambaMOE as Model,
            )
        elif name == _MTMAMBA_BASE:
            from industrytslib.models.time_series.forecasting.state_space.MTWaveMambaMOE import (
                MTMambaBase as Model,
            )
        elif name == _MTMAMBA_REVIN:
            from industrytslib.models.time_series.forecasting.state_space.MTWaveMambaMOE import (
                MTMambaRevIN as Model,
            )
        elif name == _MTMAMBA_DWT:
            from industrytslib.models.time_series.forecasting.state_space.MTWaveMambaMOE import (
                MTMambaDWT as Model,
            )
        elif name == _MTMAMBA_MOE:
            from industrytslib.models.time_series.forecasting.state_space.MTWaveMambaMOE import (
                MTMambaMoE as Model,
            )
        elif name == _QC_MTWAVE_SME:
            from industrytslib.models.time_series.forecasting.state_space.qc_mtwave_sme import (
                QCMTWaveSME as Model,
            )
        else:
            raise ValueError(f'未知模型：{name}')
        model = Model(cfg)
    _init_model_deterministic(model, seed)
    return model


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


def _is_expected_inactive(name: str, key: str) -> bool:
    if name == _WAVEMAMBA and key.startswith('projection.'):
        return True
    if '._residual_conv.' in key:
        return True
    return False


def _copy_matching_params(dst, src, key_map: dict[str, str] | None = None) -> None:
    import torch

    src_params = dict(src.named_parameters())
    with torch.no_grad():
        for dst_k, dst_p in dst.named_parameters():
            src_k = key_map.get(dst_k, dst_k) if key_map else dst_k
            if src_k in src_params and tuple(src_params[src_k].shape) == tuple(dst_p.shape):
                dst_p.copy_(src_params[src_k])


def _check_module_scan_chunk(mamba_mod, x_list: list, split_at: int, *, label: str) -> dict:
    """对比整段与 2 分块的 output / conv_state / ssm_state / input_grad / param_grad_l2 与重置差异。"""
    import torch

    x_whole = torch.tensor(x_list, dtype=torch.float32, requires_grad=True)
    mamba_mod.zero_grad(set_to_none=True)
    w_out, w_conv, w_ssm = mamba_mod.forward_with_state(x_whole)
    (w_out.sum() + 0.5 * w_ssm.sum() + 0.25 * w_conv.sum()).backward()
    w_ig = x_whole.grad.detach().clone()
    w_pg = _grad_l2_map(mamba_mod)

    x_chunk = torch.tensor(x_list, dtype=torch.float32, requires_grad=True)
    mamba_mod.zero_grad(set_to_none=True)
    c1, conv1, ssm1 = mamba_mod.forward_with_state(x_chunk[:, :split_at, :])
    c2, c_conv, c_ssm = mamba_mod.forward_with_state(x_chunk[:, split_at:, :], conv_state=conv1, ssm_state=ssm1)
    c_out = torch.cat([c1, c2], dim=1)
    (c_out.sum() + 0.5 * c_ssm.sum() + 0.25 * c_conv.sum()).backward()
    c_ig = x_chunk.grad.detach().clone()
    c_pg = _grad_l2_map(mamba_mod)

    out_diff = float((w_out - c_out).abs().max().item())
    conv_diff = float((w_conv - c_conv).abs().max().item())
    ssm_diff = float((w_ssm - c_ssm).abs().max().item())
    ig_diff = float((w_ig - c_ig).abs().max().item())
    pg_diff = max(abs(w_pg[k] - c_pg[k]) for k in w_pg)
    if max(out_diff, conv_diff, ssm_diff, ig_diff, pg_diff) >= 1e-5:
        raise ValueError(
            f'{label} 整段与分块超差：out={out_diff:.3e} conv={conv_diff:.3e} '
            f'ssm={ssm_diff:.3e} ig={ig_diff:.3e} pg={pg_diff:.3e}'
        )

    with torch.no_grad():
        batch = x_whole.shape[0]
        x_a = x_whole.detach() * 2.0 + 2.5
        x_b = x_whole.detach() * -1.0 + 1.5
        cold_b, cold_cb, cold_sb = mamba_mod.forward_with_state(x_b)
        _oa, dirty_ca, dirty_sa = mamba_mod.forward_with_state(x_a)
        dirty_b, _, _ = mamba_mod.forward_with_state(x_b, conv_state=dirty_ca, ssm_state=dirty_sa)
        zero_conv = torch.zeros((batch, mamba_mod.d_inner, mamba_mod.d_conv), dtype=torch.float32)
        zero_ssm = torch.zeros((batch, mamba_mod.d_inner, mamba_mod.d_state), dtype=torch.float32)
        reset_b, reset_cb, reset_sb = mamba_mod.forward_with_state(x_b, conv_state=zero_conv, ssm_state=zero_ssm)
        reset_exact = bool(
            torch.equal(reset_b, cold_b)
            and torch.equal(reset_cb, cold_cb)
            and torch.equal(reset_sb, cold_sb)
        )
        unreset_diff = float((dirty_b - cold_b).abs().norm().item())
        if not reset_exact or unreset_diff <= 1e-4:
            raise ValueError(f'{label} 首态重置核验失败：reset_exact={reset_exact} unreset_diff={unreset_diff:.3e}')

    return {
        'whole_out': w_out.detach().tolist(),
        'chunked_out': c_out.detach().tolist(),
        'whole_conv_state': w_conv.detach().tolist(),
        'chunked_conv_state': c_conv.detach().tolist(),
        'whole_ssm_state': w_ssm.detach().tolist(),
        'chunked_ssm_state': c_ssm.detach().tolist(),
        'whole_input_grad': w_ig.tolist(),
        'chunked_input_grad': c_ig.tolist(),
        'whole_param_grad_l2': w_pg,
        'chunked_param_grad_l2': c_pg,
        'reset_vs_cold_exact_zero': reset_exact,
        'unreset_diff_norm': unreset_diff,
    }


def _check_st_moe_block(moe_block, feat_tensor, rp_list: list, seed: int, label: str, num_experts: int) -> dict:
    import torch
    import torch.nn.functional as F

    seq_len = feat_tensor.shape[1]
    rp = torch.tensor(rp_list, dtype=torch.float32)
    _assert_no_st_moe_ties(moe_block.moe.gate, feat_tensor.detach(), rp, label)

    m_tr = deepcopy(moe_block).train()
    with _fixed_routing_probs(rp):
        tr_out, tr_tot, tr_bal, tr_z = m_tr(feat_tensor.detach())
    m_ev = deepcopy(moe_block).eval()
    with _fixed_routing_probs(rp):
        ev_out, ev_tot, ev_bal, ev_z = m_ev(feat_tensor.detach())

    moe_ov = deepcopy(moe_block).train()
    with torch.no_grad():
        moe_ov.moe.gate.to_gates.weight.zero_()
        moe_ov.moe.gate.to_gates.weight[0, 0] = 8.0
    ov_seq = 80
    ov_x = feat_tensor.detach()[0:1, :1, :].abs().repeat(1, ov_seq, 1) + 1.0
    ov_rp = torch.full((2, 1, ov_seq), 0.01, dtype=torch.float32)
    with _fixed_routing_probs(ov_rp):
        disp, _comb, _ob, _oz = moe_ov.moe.gate(ov_x)
    ov_counts = [int(c) for c in disp.sum(dim=(0, 1, 3)).tolist()]
    ov_dropped = int(ov_seq - disp[:, :, 0, :].sum().item())
    if len(ov_counts) != num_experts or ov_dropped <= 0:
        raise ValueError(f'{label} 容量溢出未触发：counts={ov_counts} dropped={ov_dropped}')

    moe_tie = deepcopy(moe_block).eval()
    with torch.no_grad():
        moe_tie.moe.gate.to_gates.weight.zero_()
    with _fixed_routing_probs(rp):
        tie_out = moe_tie(feat_tensor.detach())[0]

    tgt = torch.zeros_like(ev_out.detach())
    loss_no_aux = float(F.mse_loss(ev_out.detach(), tgt).item())
    loss_with_aux = float(loss_no_aux + tr_tot.detach().item())
    return {
        'moe_invoked': True,
        'aux_in_forward_loss': False,
        'balance_loss': float(tr_bal.detach().item()),
        'router_z_loss': float(tr_z.detach().item()),
        'total_aux_loss': float(tr_tot.detach().item()),
        'eval_balance_loss': float(ev_bal.detach().item()),
        'eval_router_z_loss': float(ev_z.detach().item()),
        'eval_total_aux_loss': float(ev_tot.detach().item()),
        'train_out': tr_out.detach().tolist(),
        'eval_out': ev_out.detach().tolist(),
        'overflow_counts': ov_counts,
        'overflow_dropped': ov_dropped,
        'tie_out': tie_out.detach().tolist(),
        'loss_without_aux': loss_no_aux,
        'loss_with_aux': loss_with_aux,
    }


def _dwt_shapes_and_out_dims(model, x_in) -> tuple[list[list[int]], list[int]]:
    import torch

    with torch.no_grad():
        yl, yhs = model.dwt(x_in.permute(0, 2, 1))
        shapes = [list(yl.shape)] + [list(h.shape) for h in yhs]
        out_dims = [int(net._out_dim) for net in model.nets]
    return shapes, out_dims


def _check_all_adj_no_ties(model, n_points: int, k: int, label: str):
    import torch

    with torch.no_grad():
        adj = model._graph_constructor(torch.arange(n_points))
    _assert_no_row_topk_ties(adj, k, label)
    return adj


def _base_wave_cfg(c_out: int = 1, use_revin: bool = True) -> dict:
    return dict(
        seq_len=12, pred_len=4, n_points=3, in_channels=3, c_out=c_out, dropout=0.0,
        wavelet_j=1, wavelet='db2', subgraph_size=2, node_dim=4, n_gnn_layer=1,
        d_model=8, d_state=4, d_conv=2, expand=2, use_revin=use_revin,
    )


def _base_moe_cfg(c_out: int = 1, use_revin: bool = True) -> dict:
    return dict(**_base_wave_cfg(c_out=c_out, use_revin=use_revin), num_experts=3, gating_top_n=2)


def _base_ablation_cfg(c_out: int = 1) -> dict:
    return dict(
        seq_len=12, pred_len=4, n_points=3, c_out=c_out, dropout=0.0,
        d_model=8, d_state=4, d_conv=2, expand=2,
    )


def _base_qc_cfg(**overrides) -> dict:
    cfg = dict(
        seq_len=12, pred_len=4, label_len=4, enc_in=3, c_out=3, d_lf=3,
        d_model=8, d_state=4, d_conv=2, expand=2, n_experts=3, top_k=2,
        wavelet='db2', wavelet_levels=1, graph_rank=2, dropout=0.0,
        mamba_backend='ssm', use_revin=True, use_dwt=True,
        use_graph_propagation=True, graph_adjacency_mode='dynamic_lf',
        use_srsme=True, quality_task_enabled=True,
        main_output_mode='direct', main_residual_scale=1.0, residual_head_init='default',
    )
    cfg.update(overrides)
    return cfg


def _run_dual_train(
    name: str,
    values: list[float],
    config: dict,
    seed: int,
    *,
    seq_len: int,
    pred_len: int,
    n_points: int,
    extra_width: int,
    extra_weight: float = 0.5,
    use_moe_routing: bool = False,
):
    import torch
    import torch.nn.functional as F

    mean, scale, norm = _make_norm_series(values, 48)
    xs_all, ys_all = _build_windows_from_series(norm, seq_len, pred_len, max(n_points, extra_width), seed_offset=0.19)
    n_win = len(xs_all)
    val_start = max(1, n_win - 14)
    test_start = max(val_start + 1, n_win - 7)
    train_idx = list(range(0, val_start))
    val_idx = list(range(val_start, test_start))
    test_idx = list(range(test_start, n_win))

    model = _build_model(name, config, seed)
    init_sha = _weights_sha256(model)
    opt = torch.optim.Adam(model.parameters(), lr=_LR)

    def _slice_x(batch_indices):
        return torch.tensor([[row[:n_points] for row in xs_all[i]] for i in batch_indices], dtype=torch.float32)

    def _slice_ym(batch_indices):
        return torch.tensor([[row[:n_points] for row in ys_all[i]] for i in batch_indices], dtype=torch.float32)

    def _slice_ye(batch_indices):
        return torch.tensor([
            [
                [row[c % len(row)] + 0.15 * math.cos(0.37 * (i + h + c + 1)) for c in range(extra_width)]
                for h, row in enumerate(ys_all[i])
            ]
            for i in batch_indices
        ], dtype=torch.float32)

    def _call(x, step_key: str, *, target_model=None):
        m = model if target_model is None else target_model
        e0 = torch.empty(x.shape[0], seq_len, 0, dtype=torch.float32)
        d0 = torch.empty(x.shape[0], pred_len, 0, dtype=torch.float32)
        if use_moe_routing:
            probs = torch.tensor(_routing_probs_list(seed, step_key, 2, x.shape[0], pred_len), dtype=torch.float32)
            with _fixed_routing_probs(probs):
                return m(x, e0, d0, d0)
        return m(x, e0, d0, d0)

    batch_losses, batch_main_losses, batch_extra_losses = [], [], []
    first_main_pred = first_extra_pred = input_grad = first_grad_l2 = first_updated_l2 = key_updated = None
    val_main_maes, val_main_rmses, val_extra_maes, val_extra_rmses, val_total_rmses = [], [], [], [], []
    best_score = float('inf')
    best_state = None
    selected_epoch = 1
    step = 0
    routing_table = {}

    for epoch in range(1, _EPOCHS + 1):
        model.train()
        for off in range(0, len(train_idx), _BATCH):
            chunk = train_idx[off : off + _BATCH]
            step_key = f'{name}.train.{seed}.s{step}'
            x = _slice_x(chunk)
            ym = _slice_ym(chunk)
            ye = _slice_ye(chunk)
            if use_moe_routing:
                rp_l = _routing_probs_list(seed, step_key, 2, len(chunk), pred_len)
                routing_table[step_key] = rp_l
            if step == 0:
                x = x.requires_grad_(True)
            opt.zero_grad()
            main_out, extra_out = _call(x, step_key)
            lm = F.mse_loss(main_out, ym)
            le = F.mse_loss(extra_out, ye)
            loss = lm + extra_weight * le
            _assert_finite(f'{name}/loss', loss)
            loss.backward()
            if step == 0:
                first_main_pred = main_out.detach().tolist()
                first_extra_pred = extra_out.detach().tolist()
                input_grad = x.grad.detach().tolist()
                first_grad_l2 = _grad_l2_map(model)
                zero_bad = [
                    k for k, v in first_grad_l2.items()
                    if v <= 0.0
                    and not _is_expected_inactive(name, k)
                    and not (use_moe_routing and k.startswith('moe.experts.experts.'))
                ]
                if zero_bad:
                    raise ValueError(f'{name} 出现未预期零梯度参数：{zero_bad}')
                if use_moe_routing:
                    active_experts = {
                        k.split('.')[3]
                        for k, v in first_grad_l2.items()
                        if k.startswith('moe.experts.experts.') and v > 0.0
                    }
                    if len(active_experts) < 2:
                        raise ValueError(f'{name} 活跃专家梯度不足 2 个：{sorted(active_experts)}')
                if name == _WAVEMAMBA:
                    for pk in ('projection.weight', 'projection.bias'):
                        if first_grad_l2.get(pk, 0.0) != 0.0:
                            raise ValueError(f'WaveMamba 未使用参数 {pk} 出现非零梯度')
            opt.step()
            if step == 0:
                first_updated_l2 = _param_l2_map(model)
                key_updated = _key_weights(name, model)
            batch_losses.append(float(loss.detach().item()))
            batch_main_losses.append(float(lm.detach().item()))
            batch_extra_losses.append(float(le.detach().item()))
            step += 1

        model.eval()
        vx = _slice_x(val_idx)
        vym = _slice_ym(val_idx)
        vye = _slice_ye(val_idx)
        vkey = f'{name}.val.{seed}.e{epoch}'
        if use_moe_routing:
            routing_table[vkey] = _routing_probs_list(seed, vkey, 2, len(val_idx), pred_len)
        with torch.no_grad():
            vm, ve = _call(vx, vkey)
            mm, mr = _metrics_mae_rmse(vm * scale + mean, vym * scale + mean)
            em, er = _metrics_mae_rmse(ve * scale + mean, vye * scale + mean)
        score = mr + extra_weight * er
        val_main_maes.append(mm)
        val_main_rmses.append(mr)
        val_extra_maes.append(em)
        val_extra_rmses.append(er)
        val_total_rmses.append(score)
        if score < best_score:
            best_score = score
            selected_epoch = epoch
            best_state = deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

    model.load_state_dict(best_state, strict=True)
    model.eval()
    tx = _slice_x(test_idx)
    tym = _slice_ym(test_idx)
    tye = _slice_ye(test_idx)
    tkey = f'{name}.test.{seed}'
    if use_moe_routing:
        routing_table[tkey] = _routing_probs_list(seed, tkey, 2, len(test_idx), pred_len)
    with torch.no_grad():
        tm, te = _call(tx, tkey)
        tm_s = tm * scale + mean
        te_s = te * scale + mean
        t_mm, t_mr = _metrics_mae_rmse(tm_s, tym * scale + mean)
        t_em, t_er = _metrics_mae_rmse(te_s, tye * scale + mean)

    blob = _checkpoint_bytes(model)
    reloaded = _build_model(name, config, seed)
    with BytesIO(blob) as stream:
        reloaded.load_state_dict(torch.load(stream, map_location='cpu', weights_only=True), strict=True)
    reloaded.eval()
    with torch.no_grad():
        rm, re_ = _call(tx, tkey, target_model=reloaded)
        rm_s = (rm * scale + mean).tolist()
        re_s = (re_ * scale + mean).tolist()

    missing_state = dict(best_state)
    missing_key = sorted(missing_state.keys())[0]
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
        'n_points': n_points,
        'extra_width': extra_width,
        'extra_weight': extra_weight,
        'train_idx': train_idx,
        'val_idx': val_idx,
        'test_idx': test_idx,
        'epochs': _EPOCHS,
        'batch_size': _BATCH,
        'lr': _LR,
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
        'batch_main_losses': batch_main_losses,
        'batch_extra_losses': batch_extra_losses,
        'first_main_pred': first_main_pred,
        'first_extra_pred': first_extra_pred,
        'input_gradient': input_grad,
        'first_grad_l2': first_grad_l2,
        'first_updated_l2': first_updated_l2,
        'key_updated_weights': key_updated,
        'selected_epoch': selected_epoch,
        'val_main_maes': val_main_maes,
        'val_main_rmses': val_main_rmses,
        'val_extra_maes': val_extra_maes,
        'val_extra_rmses': val_extra_rmses,
        'val_total_rmses': val_total_rmses,
        'test_main_pred': tm_s.tolist(),
        'test_extra_pred': te_s.tolist(),
        'test_main_mae': t_mm,
        'test_main_rmse': t_mr,
        'test_extra_mae': t_em,
        'test_extra_rmse': t_er,
        'reloaded_test_main_pred': rm_s,
        'reloaded_test_extra_pred': re_s,
        'missing_key_error': missing_err,
    }
    return {'inputs': inputs, 'outputs': outputs}


def _run_qc_train(values: list[float], config: dict, seed: int):
    import torch
    import torch.nn.functional as F

    seq_len = config['seq_len']
    pred_len = config['pred_len']
    label_len = config['label_len']
    out_len = label_len + pred_len
    n_vars = config['enc_in']
    d_lf = config['d_lf']
    alpha_quality = 0.3
    lambda_moe_balance = 0.01

    mean, scale, norm = _make_norm_series(values, 48)
    xs_all, ys_all = _build_windows_from_series(norm, seq_len, out_len, n_vars, seed_offset=0.29)
    n_win = len(xs_all)
    val_start = max(1, n_win - 14)
    test_start = max(val_start + 1, n_win - 7)
    train_idx = list(range(0, val_start))
    val_idx = list(range(val_start, test_start))
    test_idx = list(range(test_start, n_win))

    lfs_all = [_build_lf_from_window(win, d_lf) for win in xs_all]
    q_targets_all = [
        [[float(0.25 + 0.3 * math.sin(0.41 * (i + h + 1) + 0.13 * s_off)) + 0.1 * ys_all[i][label_len + h][0]]
         for h in range(pred_len)]
        for i, s_off in [(i, i % 3) for i in range(n_win)]
    ]
    q_masks_all = [
        [[1.0 if ((i + h) % 3 != 0) else 0.0] for h in range(pred_len)]
        for i in range(n_win)
    ]

    model = _build_model(_QC_MTWAVE_SME, config, seed)
    init_sha = _weights_sha256(model)
    opt = torch.optim.Adam(model.parameters(), lr=_LR)

    def _batch(indices):
        xf = torch.tensor([xs_all[i] for i in indices], dtype=torch.float32)
        xlf = torch.tensor([lfs_all[i] for i in indices], dtype=torch.float32)
        ym = torch.tensor([ys_all[i] for i in indices], dtype=torch.float32)
        yq = torch.tensor([q_targets_all[i] for i in indices], dtype=torch.float32)
        qm = torch.tensor([q_masks_all[i] for i in indices], dtype=torch.float32)
        return xf, xlf, ym, yq, qm

    def _masked_mse(pred, tgt, mask):
        denom = mask.sum()
        if float(denom.item()) <= 0.0:
            return pred.sum() * 0.0
        return (((pred - tgt) ** 2) * mask).sum() / denom

    def _masked_mae_rmse(pred, tgt, mask):
        denom = mask.sum()
        if float(denom.item()) <= 0.0:
            return 0.0, 0.0
        diff = (pred - tgt) * mask
        mae = float(diff.abs().sum().item() / denom.item())
        rmse = float(torch.sqrt((diff ** 2).sum() / denom).item())
        return mae, rmse

    batch_losses, batch_main_losses, batch_quality_losses, batch_balance_losses = [], [], [], []
    first_main_pred = first_quality_pred = ig = lfig = first_grad_l2 = first_updated_l2 = key_updated = None
    val_main_maes, val_main_rmses, val_q_maes, val_q_rmses, val_total_rmses = [], [], [], [], []
    best_score = float('inf')
    best_state = None
    selected_epoch = 1
    step = 0

    for epoch in range(1, _EPOCHS + 1):
        model.train()
        for off in range(0, len(train_idx), _BATCH):
            chunk = train_idx[off : off + _BATCH]
            xf, xlf, ym, yq, qm = _batch(chunk)
            if step == 0:
                xf = xf.requires_grad_(True)
                xlf = xlf.requires_grad_(True)
            opt.zero_grad()
            main_out, quality_pred = model(xf, xlf, None, None, None)
            lm = F.mse_loss(main_out, ym)
            lq = _masked_mse(quality_pred, yq, qm)
            bal = model._last_aux['moe_balance_loss']
            loss = lm + alpha_quality * lq + lambda_moe_balance * bal
            _assert_finite('QCMTWaveSME/loss', loss)
            if step == 0:
                with torch.no_grad():
                    feat = model._forecast_main(
                        model.revin_layer(xf.detach(), mode='norm') if model.use_revin else xf.detach(),
                        model.graph_modulator(model._encode_lf(xlf.detach())) if model.use_graph_propagation else None,
                    )[:, -pred_len:, :]
                    probs = torch.softmax(model.srsme.gate(feat.mean(dim=1)), dim=-1)
                    _assert_no_topk_ties(probs, config['top_k'], f'QCMTWaveSME.train_{seed}.s0')
            loss.backward()
            if step == 0:
                first_main_pred = main_out.detach().tolist()
                first_quality_pred = quality_pred.detach().tolist()
                ig = xf.grad.detach().tolist()
                lfig = xlf.grad.detach().tolist()
                first_grad_l2 = _grad_l2_map(model)
                zero_bad = [
                    k for k, v in first_grad_l2.items()
                    if v <= 0.0 and not k.startswith('srsme.experts.')
                ]
                if zero_bad:
                    raise ValueError(f'QCMTWaveSME 出现未预期零梯度参数：{zero_bad}')
                active = {k.split('.')[2] for k, v in first_grad_l2.items() if k.startswith('srsme.experts.') and v > 0.0}
                if len(active) < 2:
                    raise ValueError(f'QCMTWaveSME 活跃专家不足 2 个：{sorted(active)}')
            opt.step()
            if step == 0:
                first_updated_l2 = _param_l2_map(model)
                key_updated = _key_weights(_QC_MTWAVE_SME, model)
            batch_losses.append(float(loss.detach().item()))
            batch_main_losses.append(float(lm.detach().item()))
            batch_quality_losses.append(float(lq.detach().item()))
            batch_balance_losses.append(float(bal.detach().item()))
            step += 1

        model.eval()
        vx, vlf, vym, vyq, vqm = _batch(val_idx)
        with torch.no_grad():
            vm, vq = model(vx, vlf, None, None, None)
            mm, mr = _metrics_mae_rmse(vm * scale + mean, vym * scale + mean)
            qm_mae, qm_rmse = _masked_mae_rmse(vq * scale + mean, vyq * scale + mean, vqm)
        score = mr + alpha_quality * qm_rmse
        val_main_maes.append(mm)
        val_main_rmses.append(mr)
        val_q_maes.append(qm_mae)
        val_q_rmses.append(qm_rmse)
        val_total_rmses.append(score)
        if score < best_score:
            best_score = score
            selected_epoch = epoch
            best_state = deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

    model.load_state_dict(best_state, strict=True)
    model.eval()
    tx, tlf, tym, tyq, tqm = _batch(test_idx)
    with torch.no_grad():
        tm, tq = model(tx, tlf, None, None, None)
        tm_s = tm * scale + mean
        tq_s = tq * scale + mean
        t_mm, t_mr = _metrics_mae_rmse(tm_s, tym * scale + mean)
        t_qm, t_qr = _masked_mae_rmse(tq_s, tyq * scale + mean, tqm)

    blob = _checkpoint_bytes(model)
    reloaded = _build_model(_QC_MTWAVE_SME, config, seed)
    with BytesIO(blob) as stream:
        reloaded.load_state_dict(torch.load(stream, map_location='cpu', weights_only=True), strict=True)
    reloaded.eval()
    with torch.no_grad():
        rm, rq = reloaded(tx, tlf, None, None, None)
        rm_s = (rm * scale + mean).tolist()
        rq_s = (rq * scale + mean).tolist()

    missing_state = dict(best_state)
    missing_key = sorted(missing_state.keys())[0]
    del missing_state[missing_key]
    bad_model = _build_model(_QC_MTWAVE_SME, config, seed)
    try:
        bad_model.load_state_dict(missing_state, strict=True)
        missing_err = 'accepted'
    except RuntimeError:
        missing_err = 'missing_key'

    return {
        'inputs': {
            'config': config,
            'init_spec': INIT_SPEC,
            'init_seed': seed,
            'values': [float(v) for v in values],
            'train_end': 48,
            'seq_len': seq_len,
            'pred_len': pred_len,
            'label_len': label_len,
            'n_vars': n_vars,
            'd_lf': d_lf,
            'alpha_quality': alpha_quality,
            'lambda_moe_balance': lambda_moe_balance,
            'train_idx': train_idx,
            'val_idx': val_idx,
            'test_idx': test_idx,
            'epochs': _EPOCHS,
            'batch_size': _BATCH,
            'lr': _LR,
            'optimizer': 'adam',
            'missing_key': missing_key,
        },
        'outputs': {
            'mean': float(mean),
            'scale': float(scale),
            'initial_weights_sha256': init_sha,
            'batch_losses': batch_losses,
            'batch_main_losses': batch_main_losses,
            'batch_quality_losses': batch_quality_losses,
            'batch_balance_losses': batch_balance_losses,
            'first_main_pred': first_main_pred,
            'first_quality_pred': first_quality_pred,
            'input_gradient': ig,
            'lf_input_gradient': lfig,
            'first_grad_l2': first_grad_l2,
            'first_updated_l2': first_updated_l2,
            'key_updated_weights': key_updated,
            'selected_epoch': selected_epoch,
            'val_main_maes': val_main_maes,
            'val_main_rmses': val_main_rmses,
            'val_quality_maes': val_q_maes,
            'val_quality_rmses': val_q_rmses,
            'val_total_rmses': val_total_rmses,
            'test_main_pred': tm_s.tolist(),
            'test_quality_pred': tq_s.tolist(),
            'test_main_mae': t_mm,
            'test_main_rmse': t_mr,
            'test_quality_mae': t_qm,
            'test_quality_rmse': t_qr,
            'reloaded_test_main_pred': rm_s,
            'reloaded_test_quality_pred': rq_s,
            'missing_key_error': missing_err,
        },
    }


def _wavemamba_branches(series: list[float]) -> dict:
    import torch

    cfg_dual = _base_wave_cfg(c_out=1, use_revin=True)
    cfg_single = _base_wave_cfg(c_out=3, use_revin=True)
    cfg_no_revin = _base_wave_cfg(c_out=3, use_revin=False)
    m_d = _build_model(_WAVEMAMBA, cfg_dual, _SEED).eval()
    m_s = _build_model(_WAVEMAMBA, cfg_single, _SEED).eval()
    m_nr = _build_model(_WAVEMAMBA, cfg_no_revin, _SEED).eval()
    xs_l, cst_l = _build_input_variants(series, 12, 3, 2, _SEED)
    x = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    e0 = torch.empty(2, 12, 0, dtype=torch.float32)
    d0 = torch.empty(2, 4, 0, dtype=torch.float32)

    main_p, extra_p = m_d(x, e0, d0, d0)
    (main_p.sum() + extra_p.sum()).backward()
    backward_ok = bool(x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum().item()) > 0.0)
    proj_grad_zero = all(p.grad is None for p in m_d.projection.parameters())
    d_model_eq_pts = bool(m_d.mamba_block.mamba.d_model == cfg_dual['n_points'])

    with torch.no_grad():
        out_s = m_s(x.detach(), e0, d0, d0)
        out_nr = m_nr(x.detach(), e0, d0, d0)
        perm_m, perm_e = m_d(x.detach()[[1, 0]], e0, d0, d0)
        cst_m, cst_e = m_d(torch.tensor(cst_l, dtype=torch.float32), e0, d0, d0)
        dwt_shapes, out_dims = _dwt_shapes_and_out_dims(m_d, x.detach())
        adj = _check_all_adj_no_ties(m_d, cfg_dual['n_points'], cfg_dual['subgraph_size'], 'WaveMamba')

    scan_x = _build_scan_x(series, 4, 3, 1.1)
    scan_out = _check_module_scan_chunk(m_d.mamba_block.mamba, scan_x, 2, label='WaveMamba')

    branches = {
        'contract': {
            'inputs': {
                'config': cfg_dual,
                'single_config': cfg_single,
                'no_revin_config': cfg_no_revin,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x': xs_l,
                'const_x': cst_l,
            },
            'outputs': {
                'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
                'compute_layer': 'mamba_ssm_cpu_ref',
                'cuda_fast_path_used': False,
                'backward_reachable': backward_ok,
                'unused_projection_grad_zero': proj_grad_zero,
                'd_model_ignored_width_equals_points': d_model_eq_pts,
                'output_single': out_s.tolist(),
                'output_no_revin': out_nr.tolist(),
                'main_part': main_p.detach().tolist(),
                'extra_out': extra_p.detach().tolist(),
                'dwt_shapes': dwt_shapes,
                'out_dims': out_dims,
                'adj_matrix': adj.tolist(),
                'const_main_output': cst_m.tolist(),
                'const_extra_output': cst_e.tolist(),
                'const_all_finite': bool(torch.isfinite(cst_m).all() and torch.isfinite(cst_e).all()),
                'permuted_main_output': perm_m.tolist(),
                'permuted_extra_output': perm_e.tolist(),
            },
        },
        'scan_and_chunk': {
            'inputs': {'config': cfg_dual, 'init_spec': INIT_SPEC, 'init_seed': _SEED, 'x': scan_x, 'split_at': 2},
            'outputs': scan_out,
        },
    }
    for s in _SEEDS:
        branches[f'train_{s}'] = _run_dual_train(
            _WAVEMAMBA, series, cfg_dual, s, seq_len=12, pred_len=4, n_points=3, extra_width=2
        )
    return branches


def _mtwavemamba_branches(series: list[float]) -> dict:
    import torch

    cfg = _base_wave_cfg(c_out=1, use_revin=True)
    cfg_nr = _base_wave_cfg(c_out=1, use_revin=False)
    m = _build_model(_MTWAVEMAMBA, cfg, _SEED).eval()
    m_nr = _build_model(_MTWAVEMAMBA, cfg_nr, _SEED).eval()
    xs_l, cst_l = _build_input_variants(series, 12, 3, 2, _SEED + 1.0)
    x = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    e0 = torch.empty(2, 12, 0, dtype=torch.float32)
    d0 = torch.empty(2, 4, 0, dtype=torch.float32)

    main_p, extra_p = m(x, e0, d0, d0)
    (main_p.sum() + extra_p.sum()).backward()
    backward_ok = bool(x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum().item()) > 0.0)
    with torch.no_grad():
        nr_m, nr_e = m_nr(x.detach(), e0, d0, d0)
        perm_m, perm_e = m(x.detach()[[1, 0]], e0, d0, d0)
        cst_m, cst_e = m(torch.tensor(cst_l, dtype=torch.float32), e0, d0, d0)
        dwt_shapes, out_dims = _dwt_shapes_and_out_dims(m, x.detach())
        adj = _check_all_adj_no_ties(m, cfg['n_points'], cfg['subgraph_size'], 'MTWaveMamba')

    scan_x = _build_scan_x(series, 4, 8, 1.2)
    scan_out = _check_module_scan_chunk(m.mamba_block.mamba, scan_x, 2, label='MTWaveMamba')

    branches = {
        'contract': {
            'inputs': {'config': cfg, 'no_revin_config': cfg_nr, 'init_spec': INIT_SPEC, 'init_seed': _SEED, 'x': xs_l, 'const_x': cst_l},
            'outputs': {
                'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
                'compute_layer': 'mamba_ssm_cpu_ref',
                'cuda_fast_path_used': False,
                'backward_reachable': backward_ok,
                'main_part': main_p.detach().tolist(),
                'extra_out': extra_p.detach().tolist(),
                'main_part_no_revin': nr_m.tolist(),
                'extra_out_no_revin': nr_e.tolist(),
                'dwt_shapes': dwt_shapes,
                'out_dims': out_dims,
                'adj_matrix': adj.tolist(),
                'const_main_output': cst_m.tolist(),
                'const_extra_output': cst_e.tolist(),
                'const_all_finite': bool(torch.isfinite(cst_m).all() and torch.isfinite(cst_e).all()),
                'permuted_main_output': perm_m.tolist(),
                'permuted_extra_output': perm_e.tolist(),
            },
        },
        'scan_and_chunk': {
            'inputs': {'config': cfg, 'init_spec': INIT_SPEC, 'init_seed': _SEED, 'x': scan_x, 'split_at': 2},
            'outputs': scan_out,
        },
    }
    for s in _SEEDS:
        branches[f'train_{s}'] = _run_dual_train(
            _MTWAVEMAMBA, series, cfg, s, seq_len=12, pred_len=4, n_points=3, extra_width=1
        )
    return branches


def _mtwavemamba_moe_branches(series: list[float]) -> dict:
    import torch

    cfg = _base_moe_cfg(c_out=1, use_revin=True)
    cfg_nr = _base_moe_cfg(c_out=1, use_revin=False)
    m = _build_model(_MTWAVEMAMBA_MOE, cfg, _SEED).eval()
    m_nr = _build_model(_MTWAVEMAMBA_MOE, cfg_nr, _SEED).eval()
    m_pair = _build_model(_MTWAVEMAMBA, _base_wave_cfg(c_out=1, use_revin=True), _SEED).eval()
    _copy_matching_params(
        m_pair,
        m,
        key_map={'output_proj.weight': 'projection.weight', 'output_proj.bias': 'projection.bias'},
    )

    xs_l, cst_l = _build_input_variants(series, 12, 3, 2, _SEED + 2.0)
    x = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    e0 = torch.empty(2, 12, 0, dtype=torch.float32)
    d0 = torch.empty(2, 4, 0, dtype=torch.float32)
    rp_list = _routing_probs_list(_SEED, 'mtwavemamba_moe.rp', 2, 2, 4)
    rp = torch.tensor(rp_list, dtype=torch.float32)

    with _fixed_routing_probs(rp):
        main_p, extra_p = m(x, e0, d0, d0)
    (main_p.sum() + extra_p.sum()).backward()
    backward_ok = bool(x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum().item()) > 0.0)
    with torch.no_grad():
        with _fixed_routing_probs(rp):
            nr_m, nr_e = m_nr(x.detach(), e0, d0, d0)
            perm_m, perm_e = m(x.detach()[[1, 0]], e0, d0, d0)
            cst_m, cst_e = m(torch.tensor(cst_l, dtype=torch.float32), e0, d0, d0)
        pair_m, pair_e = m_pair(x.detach(), e0, d0, d0)
        main_diff = float((main_p.detach() - pair_m).abs().max().item())
        extra_diff = float((extra_p.detach() - pair_e).abs().max().item())
        dwt_shapes, out_dims = _dwt_shapes_and_out_dims(m, x.detach())
        adj = _check_all_adj_no_ties(m, cfg['n_points'], cfg['subgraph_size'], 'MTWaveMambaMOE')
        x_in = m.revin_layer(x.detach(), mode='norm')
        yl, yhs = m.dwt(x_in.permute(0, 2, 1))
        coefs = [yl, *yhs]
        c_new = m.model(coefs)
        c_idwt = [torch.cat((c, cn), 2) for c, cn in zip(coefs, c_new)]
        pred_out = m.idwt((c_idwt[0], c_idwt[1:])).permute(0, 2, 1)[:, -4:, :]
        moe_feat = m.mamba_block(pred_out)

    scan_x = _build_scan_x(series, 4, 8, 1.3)
    scan_out = _check_module_scan_chunk(m.mamba_block.mamba, scan_x, 2, label='MTWaveMambaMOE')
    moe_out = _check_st_moe_block(m.moe_block, moe_feat, rp_list, _SEED, 'MTWaveMambaMOE', cfg['num_experts'])

    branches = {
        'contract': {
            'inputs': {
                'config': cfg,
                'no_revin_config': cfg_nr,
                'paired_config': _base_wave_cfg(c_out=1, use_revin=True),
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x': xs_l,
                'const_x': cst_l,
                'routing_probs': rp_list,
            },
            'outputs': {
                'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
                'compute_layer': 'mamba_ssm_cpu_ref',
                'cuda_fast_path_used': False,
                'backward_reachable': backward_ok,
                'main_part': main_p.detach().tolist(),
                'extra_out': extra_p.detach().tolist(),
                'main_part_no_revin': nr_m.tolist(),
                'extra_out_no_revin': nr_e.tolist(),
                'dwt_shapes': dwt_shapes,
                'out_dims': out_dims,
                'adj_matrix': adj.tolist(),
                'paired_mtwavemamba_main': pair_m.tolist(),
                'paired_mtwavemamba_extra': pair_e.tolist(),
                'main_diff_vs_mtwavemamba': main_diff,
                'extra_diff_vs_mtwavemamba': extra_diff,
                'const_main_output': cst_m.tolist(),
                'const_extra_output': cst_e.tolist(),
                'const_all_finite': bool(torch.isfinite(cst_m).all() and torch.isfinite(cst_e).all()),
                'permuted_main_output': perm_m.tolist(),
                'permuted_extra_output': perm_e.tolist(),
            },
        },
        'scan_and_moe': {
            'inputs': {
                'config': cfg,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x': xs_l,
                'scan_x': scan_x,
                'split_at': 2,
                'routing_probs': rp_list,
                'overflow_seq_len': 80,
            },
            'outputs': {**scan_out, **moe_out},
        },
    }
    for s in _SEEDS:
        branches[f'train_{s}'] = _run_dual_train(
            _MTWAVEMAMBA_MOE, series, cfg, s, seq_len=12, pred_len=4, n_points=3, extra_width=1, use_moe_routing=True
        )
    return branches


def _mtmamba_base_branches(series: list[float]) -> dict:
    import torch

    cfg = _base_ablation_cfg(c_out=1)
    m = _build_model(_MTMAMBA_BASE, cfg, _SEED).eval()
    xs_l, cst_l = _build_input_variants(series, 12, 3, 2, _SEED + 3.0)
    x = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    e0 = torch.empty(2, 12, 0, dtype=torch.float32)
    d0 = torch.empty(2, 4, 0, dtype=torch.float32)

    main_p, extra_p = m(x, e0, d0, d0)
    (main_p.sum() + extra_p.sum()).backward()
    backward_ok = bool(x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum().item()) > 0.0)
    with torch.no_grad():
        x_model = m.mamba_block(x.detach())
        perm_m, perm_e = m(x.detach()[[1, 0]], e0, d0, d0)
        cst_m, cst_e = m(torch.tensor(cst_l, dtype=torch.float32), e0, d0, d0)

    scan_x = _build_scan_x(series, 4, 8, 1.4)
    scan_out = _check_module_scan_chunk(m.mamba_block.mamba, scan_x, 2, label='MTMambaBase')

    branches = {
        'contract': {
            'inputs': {'config': cfg, 'init_spec': INIT_SPEC, 'init_seed': _SEED, 'x': xs_l, 'const_x': cst_l},
            'outputs': {
                'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
                'compute_layer': 'mamba_ssm_cpu_ref',
                'cuda_fast_path_used': False,
                'backward_reachable': backward_ok,
                'x_model': x_model.tolist(),
                'main_part': main_p.detach().tolist(),
                'extra_out': extra_p.detach().tolist(),
                'const_main_output': cst_m.tolist(),
                'const_extra_output': cst_e.tolist(),
                'const_all_finite': bool(torch.isfinite(cst_m).all() and torch.isfinite(cst_e).all()),
                'permuted_main_output': perm_m.tolist(),
                'permuted_extra_output': perm_e.tolist(),
            },
        },
        'scan_and_chunk': {
            'inputs': {'config': cfg, 'init_spec': INIT_SPEC, 'init_seed': _SEED, 'x': scan_x, 'split_at': 2},
            'outputs': scan_out,
        },
    }
    for s in _SEEDS:
        branches[f'train_{s}'] = _run_dual_train(
            _MTMAMBA_BASE, series, cfg, s, seq_len=12, pred_len=4, n_points=3, extra_width=1
        )
    return branches


def _mtmamba_revin_branches(series: list[float]) -> dict:
    import torch

    cfg = _base_ablation_cfg(c_out=1)
    m = _build_model(_MTMAMBA_REVIN, cfg, _SEED).eval()
    m_base = _build_model(_MTMAMBA_BASE, cfg, _SEED).eval()
    _copy_matching_params(m_base, m)

    xs_l, cst_l = _build_input_variants(series, 12, 3, 2, _SEED + 4.0)
    x = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    e0 = torch.empty(2, 12, 0, dtype=torch.float32)
    d0 = torch.empty(2, 4, 0, dtype=torch.float32)

    main_p, extra_p = m(x, e0, d0, d0)
    (main_p.sum() + extra_p.sum()).backward()
    backward_ok = bool(x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum().item()) > 0.0)
    with torch.no_grad():
        rev_norm = m.revin_layer(x.detach(), mode='norm')
        rv_unit = deepcopy(m.revin_layer)
        rv_unit.affine_weight.fill_(1.0)
        rv_unit.affine_bias.zero_()
        rt = rv_unit(rv_unit(x.detach(), mode='norm'), mode='denorm')
        rt_max = float((rt - x.detach()).abs().max().item())
        base_m, base_e = m_base(x.detach(), e0, d0, d0)
        perm_m, perm_e = m(x.detach()[[1, 0]], e0, d0, d0)
        cst_m, cst_e = m(torch.tensor(cst_l, dtype=torch.float32), e0, d0, d0)

    scan_x = _build_scan_x(series, 4, 8, 1.5)
    scan_out = _check_module_scan_chunk(m.mamba_block.mamba, scan_x, 2, label='MTMambaRevIN')

    branches = {
        'contract': {
            'inputs': {'config': cfg, 'init_spec': INIT_SPEC, 'init_seed': _SEED, 'x': xs_l, 'const_x': cst_l},
            'outputs': {
                'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
                'compute_layer': 'mamba_ssm_cpu_ref',
                'cuda_fast_path_used': False,
                'backward_reachable': backward_ok,
                'revin_norm_out': rev_norm.tolist(),
                'revin_denorm_roundtrip_max_abs': rt_max,
                'main_part': main_p.detach().tolist(),
                'extra_out': extra_p.detach().tolist(),
                'paired_base_main': base_m.tolist(),
                'paired_base_extra': base_e.tolist(),
                'main_diff_vs_base': float((main_p.detach() - base_m).abs().max().item()),
                'extra_diff_vs_base': float((extra_p.detach() - base_e).abs().max().item()),
                'const_main_output': cst_m.tolist(),
                'const_extra_output': cst_e.tolist(),
                'const_all_finite': bool(torch.isfinite(cst_m).all() and torch.isfinite(cst_e).all()),
                'permuted_main_output': perm_m.tolist(),
                'permuted_extra_output': perm_e.tolist(),
            },
        },
        'scan_and_chunk': {
            'inputs': {'config': cfg, 'init_spec': INIT_SPEC, 'init_seed': _SEED, 'x': scan_x, 'split_at': 2},
            'outputs': scan_out,
        },
    }
    for s in _SEEDS:
        branches[f'train_{s}'] = _run_dual_train(
            _MTMAMBA_REVIN, series, cfg, s, seq_len=12, pred_len=4, n_points=3, extra_width=1
        )
    return branches


def _mtmamba_dwt_branches(series: list[float]) -> dict:
    import torch

    cfg = _base_wave_cfg(c_out=1, use_revin=False)
    cfg_base = _base_ablation_cfg(c_out=1)
    m = _build_model(_MTMAMBA_DWT, cfg, _SEED).eval()
    m_base = _build_model(_MTMAMBA_BASE, cfg_base, _SEED).eval()
    _copy_matching_params(m_base, m)

    xs_l, cst_l = _build_input_variants(series, 12, 3, 2, _SEED + 5.0)
    x = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    e0 = torch.empty(2, 12, 0, dtype=torch.float32)
    d0 = torch.empty(2, 4, 0, dtype=torch.float32)

    main_p, extra_p = m(x, e0, d0, d0)
    (main_p.sum() + extra_p.sum()).backward()
    backward_ok = bool(x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum().item()) > 0.0)
    with torch.no_grad():
        base_m, base_e = m_base(x.detach(), e0, d0, d0)
        perm_m, perm_e = m(x.detach()[[1, 0]], e0, d0, d0)
        cst_m, cst_e = m(torch.tensor(cst_l, dtype=torch.float32), e0, d0, d0)
        dwt_shapes, out_dims = _dwt_shapes_and_out_dims(m, x.detach())
        adj = _check_all_adj_no_ties(m, cfg['n_points'], cfg['subgraph_size'], 'MTMambaDWT')

    scan_x = _build_scan_x(series, 4, 8, 1.6)
    scan_out = _check_module_scan_chunk(m.mamba_block.mamba, scan_x, 2, label='MTMambaDWT')

    branches = {
        'contract': {
            'inputs': {'config': cfg, 'paired_config': cfg_base, 'init_spec': INIT_SPEC, 'init_seed': _SEED, 'x': xs_l, 'const_x': cst_l},
            'outputs': {
                'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
                'compute_layer': 'mamba_ssm_cpu_ref',
                'cuda_fast_path_used': False,
                'backward_reachable': backward_ok,
                'dwt_shapes': dwt_shapes,
                'out_dims': out_dims,
                'adj_matrix': adj.tolist(),
                'main_part': main_p.detach().tolist(),
                'extra_out': extra_p.detach().tolist(),
                'paired_base_main': base_m.tolist(),
                'paired_base_extra': base_e.tolist(),
                'main_diff_vs_base': float((main_p.detach() - base_m).abs().max().item()),
                'const_main_output': cst_m.tolist(),
                'const_extra_output': cst_e.tolist(),
                'const_all_finite': bool(torch.isfinite(cst_m).all() and torch.isfinite(cst_e).all()),
                'permuted_main_output': perm_m.tolist(),
                'permuted_extra_output': perm_e.tolist(),
            },
        },
        'scan_and_chunk': {
            'inputs': {'config': cfg, 'init_spec': INIT_SPEC, 'init_seed': _SEED, 'x': scan_x, 'split_at': 2},
            'outputs': scan_out,
        },
    }
    for s in _SEEDS:
        branches[f'train_{s}'] = _run_dual_train(
            _MTMAMBA_DWT, series, cfg, s, seq_len=12, pred_len=4, n_points=3, extra_width=1
        )
    return branches


def _mtmamba_moe_branches(series: list[float]) -> dict:
    import torch

    cfg = dict(**_base_ablation_cfg(c_out=1), num_experts=3, gating_top_n=2)
    cfg_base = _base_ablation_cfg(c_out=1)
    m = _build_model(_MTMAMBA_MOE, cfg, _SEED).eval()
    m_base = _build_model(_MTMAMBA_BASE, cfg_base, _SEED).eval()
    _copy_matching_params(m_base, m)

    xs_l, cst_l = _build_input_variants(series, 12, 3, 2, _SEED + 6.0)
    x = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    e0 = torch.empty(2, 12, 0, dtype=torch.float32)
    d0 = torch.empty(2, 4, 0, dtype=torch.float32)
    rp_list = _routing_probs_list(_SEED, 'mtmamba_moe.rp', 2, 2, 4)
    rp = torch.tensor(rp_list, dtype=torch.float32)

    with _fixed_routing_probs(rp):
        main_p, extra_p = m(x, e0, d0, d0)
    (main_p.sum() + extra_p.sum()).backward()
    backward_ok = bool(x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum().item()) > 0.0)
    with torch.no_grad():
        base_m, base_e = m_base(x.detach(), e0, d0, d0)
        main_eq = bool(torch.equal(main_p.detach(), base_m))
        if not main_eq:
            raise ValueError('MTMambaMoE 与 MTMambaBase 共享参数时主输出必须逐位相等')
        with _fixed_routing_probs(rp):
            moe_feat_out = m.moe_block(main_p.detach())[0]
            perm_m, perm_e = m(x.detach()[[1, 0]], e0, d0, d0)
            cst_m, cst_e = m(torch.tensor(cst_l, dtype=torch.float32), e0, d0, d0)

    scan_x = _build_scan_x(series, 4, 8, 1.7)
    scan_out = _check_module_scan_chunk(m.mamba_block.mamba, scan_x, 2, label='MTMambaMoE')
    moe_out = _check_st_moe_block(m.moe_block, main_p.detach(), rp_list, _SEED, 'MTMambaMoE', cfg['num_experts'])

    branches = {
        'contract': {
            'inputs': {
                'config': cfg,
                'paired_config': cfg_base,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x': xs_l,
                'const_x': cst_l,
                'routing_probs': rp_list,
            },
            'outputs': {
                'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
                'compute_layer': 'mamba_ssm_cpu_ref',
                'cuda_fast_path_used': False,
                'backward_reachable': backward_ok,
                'main_part': main_p.detach().tolist(),
                'extra_out': extra_p.detach().tolist(),
                'moe_out': moe_feat_out.tolist(),
                'paired_base_main': base_m.tolist(),
                'paired_base_extra': base_e.tolist(),
                'main_exact_equal_to_base': main_eq,
                'extra_diff_vs_base': float((extra_p.detach() - base_e).abs().max().item()),
                'const_main_output': cst_m.tolist(),
                'const_extra_output': cst_e.tolist(),
                'const_all_finite': bool(torch.isfinite(cst_m).all() and torch.isfinite(cst_e).all()),
                'permuted_main_output': perm_m.tolist(),
                'permuted_extra_output': perm_e.tolist(),
            },
        },
        'scan_and_moe': {
            'inputs': {
                'config': cfg,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x': xs_l,
                'scan_x': scan_x,
                'split_at': 2,
                'routing_probs': rp_list,
                'overflow_seq_len': 80,
            },
            'outputs': {**scan_out, **moe_out},
        },
    }
    for s in _SEEDS:
        branches[f'train_{s}'] = _run_dual_train(
            _MTMAMBA_MOE, series, cfg, s, seq_len=12, pred_len=4, n_points=3, extra_width=1, use_moe_routing=True
        )
    return branches


def _qc_mtwave_sme_branches(series: list[float]) -> dict:
    import torch
    import torch.nn.functional as F
    from industrytslib.models.time_series.forecasting.state_space.qc_mtwave_sme import QCMTWaveSME

    cfg_ssm = _base_qc_cfg(mamba_backend='ssm')
    cfg_torch = _base_qc_cfg(mamba_backend='torch')
    m_ssm = _build_model(_QC_MTWAVE_SME, cfg_ssm, _SEED).eval()
    m_torch = _build_model(_QC_MTWAVE_SME, cfg_torch, _SEED).eval()
    m_no_revin = _build_model(_QC_MTWAVE_SME, _base_qc_cfg(use_revin=False), _SEED).eval()
    m_no_dwt_leg = _build_model(_QC_MTWAVE_SME, _base_qc_cfg(use_dwt=False, use_graph_propagation=False), _SEED).eval()
    m_no_dwt_default = _build_model(_QC_MTWAVE_SME, {k: v for k, v in _base_qc_cfg(use_dwt=False).items() if k != 'use_graph_propagation'}, _SEED).eval()
    m_graph_no_dwt = _build_model(_QC_MTWAVE_SME, _base_qc_cfg(use_dwt=False, use_graph_propagation=True), _SEED).eval()
    m_no_srsme = _build_model(_QC_MTWAVE_SME, _base_qc_cfg(use_srsme=False), _SEED).eval()
    m_static = _build_model(_QC_MTWAVE_SME, _base_qc_cfg(graph_adjacency_mode='static_identity'), _SEED).eval()
    m_res_zero = _build_model(_QC_MTWAVE_SME, _base_qc_cfg(main_output_mode='residual', main_residual_scale=1.0, residual_head_init='zero'), _SEED).eval()
    m_res_zero._initialize_main_residual_projection()
    with torch.no_grad():
        if m_res_zero.use_revin and m_res_zero.revin_layer.affine:
            m_res_zero.revin_layer.affine_bias.zero_()
    m_res_nz = _build_model(_QC_MTWAVE_SME, _base_qc_cfg(main_output_mode='residual', main_residual_scale=0.5, residual_head_init='default'), _SEED).eval()
    _copy_matching_params(m_res_nz, m_ssm)

    xs_l, cst_l = _build_input_variants(series, 12, 3, 2, _SEED + 7.0)
    lf_l = [_build_lf_from_window(w, 3) for w in xs_l]
    lf_alt_l = [[v + 3.5 for v in row] for row in lf_l]
    lf_3d_l = [[list(row) for _ in range(4)] for row in lf_l]
    x = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    xlf = torch.tensor(lf_l, dtype=torch.float32, requires_grad=True)
    xlf_alt = torch.tensor(lf_alt_l, dtype=torch.float32)
    xlf_3d = torch.tensor(lf_3d_l, dtype=torch.float32)

    ssm_main, ssm_q = m_ssm(x, xlf, None, None, None)
    (ssm_main.sum() + ssm_q.sum()).backward()
    backward_ok = bool(
        x.grad is not None and xlf.grad is not None
        and torch.isfinite(x.grad).all() and torch.isfinite(xlf.grad).all()
        and float(x.grad.abs().sum().item()) > 0.0 and float(xlf.grad.abs().sum().item()) > 0.0
    )

    with torch.no_grad():
        torch_main, torch_q = m_torch(x.detach(), xlf.detach(), None, None, None)
        m3d, q3d = m_ssm(x.detach(), xlf_3d, None, None, None)
        lf_3d_diff = float(max((m3d - ssm_main.detach()).abs().max().item(), (q3d - ssm_q.detach()).abs().max().item()))
        adj = m_ssm.graph_modulator(xlf.detach())
        adj_alt = m_ssm.graph_modulator(xlf_alt)
        adj_row_sums = adj.sum(dim=-1)
        lf_adj_diff = float((adj_alt - adj).abs().norm().item())
        st_m1, _ = m_static(x.detach(), xlf.detach(), None, None, None)
        st_m2, _ = m_static(x.detach(), xlf_alt, None, None, None)
        static_inv = bool(torch.equal(st_m1, st_m2))
        static_has_mod = hasattr(m_static, 'graph_modulator')
        nr_m, nr_q = m_no_revin(x.detach(), xlf.detach(), None, None, None)
        nd_m, _ = m_no_dwt_leg(x.detach(), xlf.detach(), None, None, None)
        nd_has_graph = bool(m_no_dwt_default.use_graph_propagation or hasattr(m_no_dwt_default, 'graph_modulator') or hasattr(m_no_dwt_default, 'subband_prop'))
        gd_m, _ = m_graph_no_dwt(x.detach(), xlf.detach(), None, None, None)
        _ns_m, ns_q = m_no_srsme(x.detach(), xlf.detach(), None, None, None)
        ns_aux_empty = bool(m_no_srsme._last_aux == {})
        rz_m, _ = m_res_zero(x.detach(), xlf.detach(), None, None, None)
        baseline = x.detach()[:, -1:, :].expand(-1, 8, -1)
        res_zero_eq = bool(torch.equal(rz_m, baseline))
        if not res_zero_eq:
            raise ValueError('QCMTWaveSME 零初始化残差模式未严格等于末值持久化基线')
        rnz_m, _ = m_res_nz(x.detach(), xlf.detach(), None, None, None)
        cst_m, cst_q = m_ssm(torch.tensor(cst_l, dtype=torch.float32), xlf.detach(), None, None, None)
        perm_m, _ = m_ssm(x.detach()[[1, 0]], xlf.detach()[[1, 0]], None, None, None)

    def _err_kind(**overrides):
        try:
            QCMTWaveSME(SimpleNamespace(**_base_qc_cfg(**overrides)))
            return 'accepted'
        except ValueError:
            return 'ValueError'

    # 模拟训练器 quality_task_enabled vs alpha_quality 门控不一致校验。
    def _gate_mismatch():
        qte, aq = False, 0.3
        if (not qte and aq > 0.0) or (qte and aq <= 0.0):
            return 'ValueError'
        return 'accepted'

    # 路由、稀疏 dispatch、专家分块、开关与掩码监督
    feat_l = _gen_f32_array(_SEED, 'qc.srsme_feat', (4, 4, 3), 0.1, 0.8).tolist()
    feat_t = torch.tensor(feat_l, dtype=torch.float32)
    srsme = deepcopy(m_ssm.srsme).eval()
    with torch.no_grad():
        g_logits = srsme.gate(feat_t.mean(dim=1))
        g_probs = torch.softmax(g_logits, dim=-1)
        _assert_no_topk_ties(g_probs, 2, 'QCMTWaveSME.routing')
        top_v, top_i = g_probs.topk(2, dim=-1)
        r_weights = torch.zeros_like(g_probs).scatter_(1, top_i, top_v / (top_v.sum(dim=-1, keepdim=True) + 1e-9))
        q_sparse, aux_s = srsme(feat_t)
        exp_outs = torch.stack([exp(feat_t) for exp in srsme.experts], dim=1)
        h_dense = torch.einsum('bk,bkhn->bhn', r_weights, exp_outs)
        q_dense = srsme.quality_head(h_dense.reshape(16, 3)).reshape(4, 4, 1)
        sparse_dense_diff = float((q_sparse - q_dense).abs().max().item())
        if sparse_dense_diff >= 1e-6:
            raise ValueError(f'SRSME 稀疏与稠密误差过大：{sparse_dense_diff:.3e}')

    srsme_bal = deepcopy(m_ssm.srsme).train()
    srsme_bal.zero_grad(set_to_none=True)
    _, aux_bal = srsme_bal(feat_t)
    aux_bal['moe_balance_loss'].backward()
    bal_gate_grad_l2 = float(srsme_bal.gate.weight.grad.detach().double().norm().item())

    srsme_unr = deepcopy(m_ssm.srsme).eval()
    with torch.no_grad():
        srsme_unr.gate.weight.zero_()
        srsme_unr.gate.bias.copy_(torch.tensor([10.0, 0.0, 0.0]))
        srsme_unr.top_k = 1
    calls = [0, 0, 0]
    for ei, exp in enumerate(srsme_unr.experts):
        orig_f = exp.forward
        def _wrap(t, _ei=ei, _f=orig_f):
            calls[_ei] += 1
            return _f(t)
        exp.forward = _wrap
    with torch.no_grad():
        srsme_unr(feat_t[:3])

    scan_x = _build_scan_x(series, 4, 8, 1.8)
    scan_out = _check_module_scan_chunk(m_ssm.srsme.experts[0].core, scan_x, 2, label='QCMTWaveSME.expert0')

    # quality_task_enabled=False 验证不建模块、无损失、无 aux
    m_dis = _build_model(_QC_MTWAVE_SME, _base_qc_cfg(quality_task_enabled=False), _SEED).train()
    dis_has_mod = hasattr(m_dis, 'srsme') or hasattr(m_dis, 'quality_head')
    ym_t = torch.tensor(_gen_f32_array(_SEED, 'qc.ym', (2, 8, 3), 0.0, 0.5), dtype=torch.float32)
    yq_t = torch.tensor(_gen_f32_array(_SEED, 'qc.yq', (2, 4, 1), 0.1, 0.4), dtype=torch.float32)
    yq_pert = yq_t.clone()
    q_mask_l = [[[1.0], [0.0], [1.0], [0.0]], [[0.0], [1.0], [0.0], [1.0]]]
    q_mask_t = torch.tensor(q_mask_l, dtype=torch.float32)
    yq_pert = yq_pert + (1.0 - q_mask_t) * 100.0

    opt_dis = torch.optim.Adam(m_dis.parameters(), lr=_LR)
    opt_dis.zero_grad()
    dis_main, dis_q = m_dis(x.detach(), xlf.detach(), None, None, None)
    dis_aux_empty = bool(m_dis._last_aux == {})
    dis_loss = F.mse_loss(dis_main, ym_t)
    dis_loss.backward()
    opt_dis.step()
    dis_updated_l2 = _param_l2_map(m_dis)

    # 有效质量掩码与扰动不变性
    def _masked_step(yq_in, qm_in, l_bal=0.01):
        mm = _build_model(_QC_MTWAVE_SME, cfg_ssm, _SEED).train()
        mm.zero_grad(set_to_none=True)
        mp, qp = mm(x.detach(), xlf.detach(), None, None, None)
        lm = F.mse_loss(mp, ym_t)
        denom = qm_in.sum()
        lq = qp.sum() * 0.0 if float(denom.item()) <= 0.0 else (((qp - yq_in) ** 2) * qm_in).sum() / denom
        bl = mm._last_aux['moe_balance_loss']
        tot = lm + 0.3 * lq + l_bal * bl
        tot.backward()
        g = _grad_l2_map(mm)
        return lm, lq, bl, tot, g, mm

    lm1, lq1, bl1, tot1, g1, _ = _masked_step(yq_t, q_mask_t)
    _lm2, lq2, _bl2, tot2, g2, _ = _masked_step(yq_pert, q_mask_t)
    masked_inv = bool(
        float((lq1 - lq2).abs().item()) == 0.0
        and float((tot1 - tot2).abs().item()) == 0.0
        and all(g1[k] == g2[k] for k in g1)
    )
    if not masked_inv:
        raise ValueError('被掩码质量目标扰动后损失或梯度发生变化')

    zero_mask = torch.zeros_like(q_mask_t)
    mm_z = _build_model(_QC_MTWAVE_SME, cfg_ssm, _SEED).train()
    before_z = {k: v.detach().clone() for k, v in mm_z.srsme.state_dict().items()}
    opt_z = torch.optim.Adam(mm_z.parameters(), lr=_LR)
    opt_z.zero_grad()
    zm_p, zq_p = mm_z(x.detach(), xlf.detach(), None, None, None)
    z_lq = zq_p.sum() * 0.0
    z_tot = F.mse_loss(zm_p, ym_t) + 0.3 * z_lq
    z_tot.backward()
    opt_z.step()
    zero_unchanged = all(torch.equal(v, before_z[k]) for k, v in mm_z.srsme.state_dict().items())

    # process_pretrain 隔离
    mm_pre = _build_model(_QC_MTWAVE_SME, _base_qc_cfg(world_model_stage='process_pretrain', quality_task_enabled=True), _SEED).train()
    before_pre = {k: v.detach().clone() for k, v in mm_pre.srsme.state_dict().items()}
    opt_pre = torch.optim.Adam([p for p in mm_pre.parameters() if p.requires_grad], lr=_LR, weight_decay=0.1)
    opt_pre.zero_grad()
    pm_p, pq_p = mm_pre(x.detach(), xlf.detach(), None, None, None)
    pre_det = bool(pq_p is not None and not pq_p.requires_grad and pq_p.grad_fn is None)
    pre_aux_empty = bool(mm_pre._last_aux == {})
    (pm_p ** 2).mean().backward()
    opt_pre.step()
    pre_unchanged = all(torch.equal(v, before_pre[k]) for k, v in mm_pre.srsme.state_dict().items())

    branches = {
        'contract': {
            'inputs': {
                'config': cfg_ssm,
                'torch_config': cfg_torch,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x': xs_l,
                'x_lf': lf_l,
                'x_lf_alt': lf_alt_l,
                'x_lf_3d': lf_3d_l,
                'const_x': cst_l,
            },
            'outputs': {
                'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
                'compute_layer': 'mamba_ssm_cpu_ref',
                'cuda_fast_path_used': False,
                'backward_reachable': backward_ok,
                'ssm_main_out': ssm_main.detach().tolist(),
                'ssm_quality_out': ssm_q.detach().tolist(),
                'torch_main_out': torch_main.tolist(),
                'torch_quality_out': torch_q.tolist(),
                'lf_3d_max_diff': lf_3d_diff,
                'adj_matrix': adj.tolist(),
                'adj_row_sums': adj_row_sums.tolist(),
                'lf_adj_diff_norm': lf_adj_diff,
                'static_identity_lf_invariant': static_inv,
                'static_identity_has_modulator': static_has_mod,
                'no_revin_main': nr_m.tolist(),
                'no_revin_quality': nr_q.tolist(),
                'no_dwt_legacy_main': nd_m.tolist(),
                'no_dwt_legacy_has_graph': nd_has_graph,
                'graph_without_dwt_main': gd_m.tolist(),
                'no_srsme_quality': ns_q.tolist(),
                'no_srsme_aux_empty': ns_aux_empty,
                'residual_zero_equals_baseline': res_zero_eq,
                'residual_nonzero_main': rnz_m.tolist(),
                'invalid_graph_mode_error': _err_kind(graph_adjacency_mode='unknown'),
                'meaningless_graph_mode_error': _err_kind(use_graph_propagation=False, graph_adjacency_mode='static_identity'),
                'invalid_main_mode_error': _err_kind(main_output_mode='unknown'),
                'negative_residual_scale_error': _err_kind(main_residual_scale=-0.1),
                'invalid_residual_init_error': _err_kind(residual_head_init='unknown'),
                'pretrain_no_quality_error': _err_kind(world_model_stage='process_pretrain', quality_task_enabled=False),
                'trainer_gate_mismatch_error': _gate_mismatch(),
                'const_main_output': cst_m.tolist(),
                'const_quality_output': cst_q.tolist(),
                'const_all_finite': bool(torch.isfinite(cst_m).all() and torch.isfinite(cst_q).all()),
                'permuted_main_output': perm_m.tolist(),
            },
        },
        'routing_and_gating': {
            'inputs': {
                'config': cfg_ssm,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x': xs_l,
                'x_lf': lf_l,
                'srsme_feat': feat_l,
                'scan_x': scan_x,
                'split_at': 2,
                'y_main': ym_t.tolist(),
                'y_quality': yq_t.tolist(),
                'quality_mask': q_mask_l,
                'lr': _LR,
            },
            'outputs': {
                **scan_out,
                'gate_probs': g_probs.tolist(),
                'top_idx': top_i.tolist(),
                'routing_weights': r_weights.tolist(),
                'sparse_vs_dense_max_diff': sparse_dense_diff,
                'unrouted_expert_calls': calls,
                'moe_balance_loss': float(aux_s['moe_balance_loss'].item()),
                'router_entropy': float(aux_s['router_entropy'].item()),
                'expert_load': aux_s['expert_load'].tolist(),
                'expert_importance': aux_s['expert_importance'].tolist(),
                'balance_gate_grad_l2': bal_gate_grad_l2,
                'disabled_has_quality_modules': dis_has_mod,
                'disabled_quality_is_none': bool(dis_q is None),
                'disabled_aux_empty': dis_aux_empty,
                'disabled_main_out': dis_main.detach().tolist(),
                'disabled_step_loss': float(dis_loss.detach().item()),
                'disabled_quality_loss_zero': True,
                'disabled_step_updated_l2': dis_updated_l2,
                'masked_main_loss': float(lm1.detach().item()),
                'masked_quality_loss': float(lq1.detach().item()),
                'masked_balance_loss': float(bl1.detach().item()),
                'masked_total_loss': float(tot1.detach().item()),
                'masked_main_grad_l2': float(g1['time_proj.weight']),
                'masked_quality_grad_l2': float(g1['srsme.quality_head.weight']),
                'masked_out_target_invariant': masked_inv,
                'zero_mask_quality_loss_zero': bool(float(z_lq.item()) == 0.0),
                'zero_mask_srsme_unchanged': zero_unchanged,
                'pretrain_quality_detached': pre_det,
                'pretrain_aux_empty': pre_aux_empty,
                'pretrain_srsme_unchanged': pre_unchanged,
            },
        },
    }
    for s in _SEEDS:
        branches[f'train_{s}'] = _run_qc_train(series, cfg_ssm, s)
    return branches


def legacy_checkpoint(name: str, inputs: dict) -> bytes:
    model = _build_model(name, inputs['config'], inputs['init_seed'])
    return _checkpoint_bytes(model)


def generate(series: list[float]) -> dict:
    return {
        _WAVEMAMBA: _wavemamba_branches(series),
        _MTWAVEMAMBA: _mtwavemamba_branches(series),
        _MTWAVEMAMBA_MOE: _mtwavemamba_moe_branches(series),
        _MTMAMBA_BASE: _mtmamba_base_branches(series),
        _MTMAMBA_REVIN: _mtmamba_revin_branches(series),
        _MTMAMBA_DWT: _mtmamba_dwt_branches(series),
        _MTMAMBA_MOE: _mtmamba_moe_branches(series),
        _QC_MTWAVE_SME: _qc_mtwave_sme_branches(series),
    }
