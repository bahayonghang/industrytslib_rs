"""4.0.1 FutureCV 条件世界模型（#26，含方案 A Mamba CPU 参考与 GRU/FFN 分离对照）的纯 CPU 参考采集。"""

import copy
import hashlib
from io import BytesIO
import math
from statistics import fmean, pstdev
from types import SimpleNamespace

PINNED_MAMBA_SSM_REV = '9beb79e76dcb109d99e82ffe9a7e3d89af17740c'

_COND_MAMBA_MOE = 'time_series:forecasting:FutureCVCondMambaMoEWorld'
_DIRECT_FUSION = 'time_series:forecasting:FutureCVDirectFusionWorldModel'
_INVERTED = 'time_series:forecasting:FutureCVInvertedWorldModel'
_MAMBA_CROSS_ONLY = 'time_series:forecasting:FutureCVMambaCrossAttnOnly'
_PAPER_ALIGNED = 'time_series:forecasting:FutureCVPaperAlignedWorldModel'
_CONCAT_FUSION = 'time_series:forecasting:FutureCVPaperAlignedWorldModelConcatFusion'
_ORACLE_ZEROED = 'time_series:forecasting:FutureCVPaperAlignedWorldModelOracleZeroed'

ALL_IDS = (
    _COND_MAMBA_MOE,
    _DIRECT_FUSION,
    _INVERTED,
    _MAMBA_CROSS_ONLY,
    _PAPER_ALIGNED,
    _CONCAT_FUSION,
    _ORACLE_ZEROED,
)

_SEEDS = (401, 402, 403)
_EPOCHS = 2
_BATCH = 8
_LR = 5e-3
# 全部 7 个模型均含 MultiheadAttention（Key 偏置 in_proj_bias[d_model:2*d_model] 因 softmax 平移不变性
# 解析梯度恒为 0），另含 AttnResidualBlock.query_proj.bias（softmax 平移不变）与 OracleZeroed 常量
# cv_revin.affine_weight 等解析零位；统一显式冻结 adam_eps=1e-5 消除 f32 舍入噪声放大，不改动模型与容差。
_ADAM_EPS = 1e-5
_MASK64 = (1 << 64) - 1
_FNV_OFFSET = 14695981039346656037
_FNV_PRIME = 10995911628211

INIT_SPEC = {
    'scheme': 'fnv1a64_splitmix64_f32_v1',
    'fnv_offset': _FNV_OFFSET,
    'fnv_prime': _FNV_PRIME,
    'norm_key_substrings': ['norm', '_ln.'],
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
    'mamba_ssm_used': 'exact',
    'cuda_fast_path_used': 'exact',
    'backward_reachable': 'exact',
    'const_all_finite': 'exact',
    'quality_axis': 'exact',
    'pretrain_returns_single': 'exact',
    'hidden_future_invariant': 'exact',
    'future_cv_sensitive': 'exact',
    'respond_eligible': 'exact',
    'non_responsive_rejected': 'exact',
}

_MAMBA_META = {
    'pinned_mamba_ssm_rev': 'exact',
    'gru_compute_layer': 'exact',
    'gru_mamba_ssm_used': 'exact',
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

_LIGHTWEIGHT_MOE_OUTPUTS = {
    'moe_invoked': 'exact',
    'moe_top_k': 'exact',
    'moe_num_experts': 'exact',
    'moe_active_fraction': 'tensor',
    'moe_balance_loss': 'loss',
    'moe_out': 'tensor',
    'moe_tie_out': 'tensor',
    'moe_tie_active_fraction': 'tensor',
}

_FCV_TRAIN_OUTPUTS = {
    'mean': 'sample',
    'scale': 'sample',
    'initial_weights_sha256': 'exact',
    'train_compute_layer': 'exact',
    'train_mamba_ssm_used': 'exact',
    'batch_losses': 'loss',
    'batch_main_losses': 'loss',
    'batch_quality_losses': 'loss',
    'first_main_pred': 'tensor',
    'first_quality_pred': 'tensor',
    'input_gradient': 'gradient',
    'future_cv_input_gradient': 'gradient',
    'future_cv_grad_is_none': 'exact',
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
    _COND_MAMBA_MOE: {
        **_COMMON_CONTRACT,
        **_MAMBA_META,
        **_SCAN_OUTPUTS,
        **_LIGHTWEIGHT_MOE_OUTPUTS,
        **_FCV_TRAIN_OUTPUTS,
        'mamba_y_main': 'tensor',
        'mamba_y_quality': 'tensor',
        'gru_y_main': 'tensor',
        'gru_y_quality': 'tensor',
        'ffn_y_main': 'tensor',
        'ffn_y_quality': 'tensor',
        'future_gru_y_main': 'tensor',
        'future_gru_y_quality': 'tensor',
        'perturbed_y_main': 'tensor',
        'perturbed_y_quality': 'tensor',
        'future_cv_pert_max_diff': 'tensor',
        'residual_y_main': 'tensor',
        'direct_y_main': 'tensor',
        'hybrid_y_main': 'tensor',
        'target_hist_y_main': 'tensor',
        'target_hist_perturbed_y_main': 'tensor',
        'target_hist_sensitive': 'exact',
        'neutral_init_history_film_identity': 'exact',
        'neutral_init_future_gate_identity': 'exact',
        'neutral_init_matches_baseline_and_zero_quality': 'exact',
        'quality_horizon_steps': 'exact',
        'future_cv_support_violation': 'tensor',
        'latent_support_violation': 'tensor',
        'moe_balance_loss_aux': 'loss',
        'ood_below_min_zero': 'exact',
        'ood_dist_active': 'tensor',
        'nll_mu': 'tensor',
        'nll_log_sigma_sq': 'tensor',
        'nll_loss': 'loss',
        'nll_exceed_upper': 'tensor',
        'nll_sigma_clamped': 'exact',
        'invalid_seq_mixer_error': 'exact',
        'invalid_future_mixer_error': 'exact',
        'invalid_target_hist_error': 'exact',
        'invalid_attn_backend_error': 'exact',
        'invalid_main_mode_error': 'exact',
        'invalid_hybrid_blend_error': 'exact',
        'bad_baseline_shape_error': 'exact',
        'const_y_main': 'tensor',
        'const_y_quality': 'tensor',
        'mixer_mamba_out': 'tensor',
        'mixer_gru_out': 'tensor',
        'mixer_ffn_out': 'tensor',
        'mamba_vs_gru_diff': 'tensor',
    },
    _DIRECT_FUSION: {
        **_COMMON_CONTRACT,
        **_FCV_TRAIN_OUTPUTS,
        'fcao_alias_exact': 'exact',
        'direct_y_main': 'tensor',
        'direct_y_fcao': 'tensor',
        'hybrid_y_main': 'tensor',
        'hybrid_y_fcao': 'tensor',
        'no_baseline_y_main': 'tensor',
        'no_cv_skip_y_main': 'tensor',
        'cv_skip_diff': 'tensor',
        'cv_skip_zeros_init_exact': 'exact',
        'perturbed_y_main': 'tensor',
        'future_cv_pert_max_diff': 'tensor',
        'reversed_cv_y_main': 'tensor',
        'future_cv_order_sensitive': 'exact',
        'invalid_main_mode_error': 'exact',
        'invalid_hybrid_blend_error': 'exact',
        'invalid_cv_skip_init_error': 'exact',
        'bad_baseline_shape_error': 'exact',
        'const_y_main': 'tensor',
        'const_y_fcao': 'tensor',
    },
    _INVERTED: {
        **_COMMON_CONTRACT,
        **_FCV_TRAIN_OUTPUTS,
        'fcao_alias_exact': 'exact',
        'output_var_start': 'exact',
        'linear_n_tokens': 'exact',
        'patch_n_tokens': 'exact',
        'linear_y_main': 'tensor',
        'linear_y_fcao': 'tensor',
        'patch_y_main': 'tensor',
        'patch_y_fcao': 'tensor',
        'hybrid_y_main': 'tensor',
        'no_baseline_y_main': 'tensor',
        'residual_film_y_main': 'tensor',
        'residual_film_freeze_grads_disabled': 'exact',
        'perturbed_y_main': 'tensor',
        'future_cv_pert_max_diff': 'tensor',
        'permuted_cv_y_main': 'tensor',
        'cv_channel_perm_sensitive': 'exact',
        'hist_lt_target_error': 'exact',
        'invalid_main_mode_error': 'exact',
        'invalid_hybrid_blend_error': 'exact',
        'invalid_cv_encoder_mode_error': 'exact',
        'invalid_cv_patch_size_error': 'exact',
        'invalid_cv_injection_mode_error': 'exact',
        'bad_baseline_shape_error': 'exact',
        'const_y_main': 'tensor',
        'const_y_fcao': 'tensor',
    },
    _PAPER_ALIGNED: {
        **_COMMON_CONTRACT,
        **_MAMBA_META,
        **_SCAN_OUTPUTS,
        **_LIGHTWEIGHT_MOE_OUTPUTS,
        **_FCV_TRAIN_OUTPUTS,
        'fcao_alias_exact': 'exact',
        'mamba_y_main': 'tensor',
        'mamba_y_fcao': 'tensor',
        'gru_y_main': 'tensor',
        'gru_y_fcao': 'tensor',
        'ffn_y_main': 'tensor',
        'ffn_y_fcao': 'tensor',
        'hybrid_y_main': 'tensor',
        'no_baseline_y_main': 'tensor',
        'perturbed_y_main': 'tensor',
        'future_cv_pert_max_diff': 'tensor',
        'no_cv_branch_y_main': 'tensor',
        'no_cv_branch_future_invariant': 'exact',
        'no_quality_ctx_y_main': 'tensor',
        'no_quality_ctx_invariant': 'exact',
        'no_dwt_gp_y_main': 'tensor',
        'no_attn_res_y_main': 'tensor',
        'no_moe_y_main': 'tensor',
        'target_hist_y_main': 'tensor',
        'target_hist_perturbed_y_main': 'tensor',
        'target_hist_sensitive': 'exact',
        'shortcut_y_main': 'tensor',
        'shortcut_delta_aux': 'tensor',
        'zero_head_match_shortcut_equals_baseline': 'exact',
        'zero_head_default_shortcut_differs_baseline': 'exact',
        'invalid_main_mode_error': 'exact',
        'invalid_hybrid_blend_error': 'exact',
        'invalid_target_hist_error': 'exact',
        'invalid_residual_head_init_error': 'exact',
        'invalid_residual_shortcut_init_error': 'exact',
        'invalid_safe_mode_error': 'exact',
        'invalid_seq_mixer_error': 'exact',
        'invalid_future_mixer_error': 'exact',
        'invalid_attn_backend_error': 'exact',
        'bad_baseline_shape_error': 'exact',
        'const_y_main': 'tensor',
        'const_y_fcao': 'tensor',
        'dwt_shapes': 'exact',
        'dynamic_adj': 'tensor',
        'attn_res_out': 'tensor',
        'mixer_mamba_out': 'tensor',
        'mixer_gru_out': 'tensor',
        'mixer_ffn_out': 'tensor',
        'mamba_vs_gru_diff': 'tensor',
    },
    _CONCAT_FUSION: {
        **_COMMON_CONTRACT,
        **_MAMBA_META,
        **_FCV_TRAIN_OUTPUTS,
        'fcao_alias_exact': 'exact',
        'has_fusion_attn': 'exact',
        'fusion_attn_removed_from_state_dict': 'exact',
        'has_fusion_concat_proj': 'exact',
        'stepwise_concat_fuse_exact': 'exact',
        'fused_repr': 'tensor',
        'mamba_y_main': 'tensor',
        'mamba_y_fcao': 'tensor',
        'gru_y_main': 'tensor',
        'gru_y_fcao': 'tensor',
        'hybrid_y_main': 'tensor',
        'no_baseline_y_main': 'tensor',
        'perturbed_y_main': 'tensor',
        'future_cv_pert_max_diff': 'tensor',
        'const_y_main': 'tensor',
        'const_y_fcao': 'tensor',
    },
    _ORACLE_ZEROED: {
        **_COMMON_CONTRACT,
        **_MAMBA_META,
        **_FCV_TRAIN_OUTPUTS,
        'fcao_alias_exact': 'exact',
        'last_cv_nonzero': 'exact',
        'matches_parent_with_last_cv': 'exact',
        'shortcut_matches_parent_with_last_cv': 'exact',
        'shortcut_differs_from_all_zeros_cv': 'exact',
        'shortcut_vs_all_zeros_diff': 'tensor',
        'mamba_y_main': 'tensor',
        'mamba_y_fcao': 'tensor',
        'gru_y_main': 'tensor',
        'gru_y_fcao': 'tensor',
        'hybrid_y_main': 'tensor',
        'no_baseline_y_main': 'tensor',
        'perturbed_y_main': 'tensor',
        'future_cv_pert_max_diff': 'tensor',
        'const_y_main': 'tensor',
        'const_y_fcao': 'tensor',
    },
    _MAMBA_CROSS_ONLY: {
        **_COMMON_CONTRACT,
        **_MAMBA_META,
        **_SCAN_OUTPUTS,
        **_FCV_TRAIN_OUTPUTS,
        'inner_enable_moe': 'exact',
        'inner_enable_attn_res': 'exact',
        'inner_enable_mamba_in_blocks': 'exact',
        'joint_y_main': 'tensor',
        'joint_y_fcao': 'tensor',
        'gru_y_main': 'tensor',
        'gru_y_fcao': 'tensor',
        'pretrain_y_main': 'tensor',
        'pretrain_has_quality_head': 'exact',
        'pretrain_matches_joint_main': 'exact',
        'hybrid_y_main': 'tensor',
        'no_baseline_y_main': 'tensor',
        'perturbed_y_main': 'tensor',
        'future_cv_pert_max_diff': 'tensor',
        'quality_head_zero_init': 'exact',
        'quality_not_alias_of_main': 'exact',
        'quality_grad_to_main_zero': 'exact',
        'legacy_full_missing_ok': 'exact',
        'legacy_partial_missing_error': 'exact',
        'const_y_main': 'tensor',
        'const_y_fcao': 'tensor',
        'bypassed_moe_grad_all_none': 'exact',
        'bypassed_attn_res_grad_all_none': 'exact',
        'moe_replacement_grad_nonzero': 'exact',
        'cross_attn_grad_nonzero': 'exact',
        'mixer_mamba_out': 'tensor',
        'mixer_gru_out': 'tensor',
        'mamba_vs_gru_diff': 'tensor',
    },
}

TASKS = {
    _COND_MAMBA_MOE: {
        'contract': 'long_term_forecast',
        'mixer_and_moe': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _DIRECT_FUSION: {
        'contract': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _INVERTED: {
        'contract': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _PAPER_ALIGNED: {
        'contract': 'long_term_forecast',
        'mixer_and_moe': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _CONCAT_FUSION: {
        'contract': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _ORACLE_ZEROED: {
        'contract': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _MAMBA_CROSS_ONLY: {
        'contract': 'long_term_forecast',
        'mixer_and_ablation': 'long_term_forecast',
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
    is_norm = any(tok in key for tok in INIT_SPEC['norm_key_substrings'])
    if (
        key.endswith('affine_weight')
        or key.endswith('.gamma')
        or key.endswith('.mult_bias')
        or (is_norm and (key.endswith('.weight') or key.endswith('._weight')))
    ):
        return INIT_SPEC['norm_weight_center'], INIT_SPEC['norm_weight_scale']
    if key.endswith('affine_bias') or (is_norm and (key.endswith('.bias') or key.endswith('._bias'))):
        return INIT_SPEC['norm_bias_center'], INIT_SPEC['norm_bias_scale']
    if ndim == 1:
        return INIT_SPEC['bias_center'], INIT_SPEC['bias_scale']
    return INIT_SPEC['weight_center'], INIT_SPEC['weight_scale']


def _init_model_deterministic(model, seed: int) -> None:
    """按 data_ptr 去重初始化全部可训练参数，跳过 requires_grad=False 参数与 buffer。"""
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


def _assert_no_lightweight_moe_ties(moe_block, x, label: str, min_gap: float = 1e-6) -> None:
    import torch

    if moe_block.top_k >= moe_block.num_experts:
        return
    with torch.no_grad():
        logits = moe_block.gate(moe_block.norm(x))
        sorted_vals, _ = torch.sort(logits, dim=-1, descending=True)
        gap = float((sorted_vals[..., moe_block.top_k - 1] - sorted_vals[..., moe_block.top_k]).min().item())
        if gap < min_gap:
            raise ValueError(f'{label} LightweightMoE top-k 门控过近：gap={gap:.3e}')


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
            row.append(float(v * (0.85 + 0.15 * c) + 0.18 * math.sin(phase) + 0.25 * (c + 1)))
        rows.append(row)
    return rows


def _build_fcv_windows(
    series: list[float],
    seq_len: int,
    pred_len: int,
    label_len: int,
    n_hist: int,
    n_cv: int,
    n_quality: int,
    c_out: int,
    seed_offset: float,
):
    mc = _multichannel(series, n_hist, seed_offset)
    out_start = n_hist - c_out
    x_hists, q_ctxs, f_cvs, y_bases, y_hists, y_mains = [], [], [], [], [], []
    for i in range(len(mc) - seq_len - pred_len + 1):
        hist_win = mc[i : i + seq_len]
        fut_win = mc[i + seq_len : i + seq_len + pred_len]
        # 确保每个窗口最后一步的前 n_cv 通道为明确非零值（供 OracleZeroed 非零末行验证）
        x_hists.append(hist_win)
        f_cvs.append([[row[c] for c in range(n_cv)] for row in fut_win])
        q_row = []
        for j in range(n_quality):
            col = j % n_hist
            mean_v = fmean(r[col] for r in hist_win)
            if j == 0:
                q_row.append(float(mean_v))
            elif j == 1:
                half = max(1, seq_len // 2)
                q_row.append(float(fmean(r[col] for r in hist_win[half:]) - fmean(r[col] for r in hist_win[:half])))
            else:
                q_row.append(float(pstdev(r[col] for r in hist_win)))
        q_ctxs.append(q_row)
        last_out = [hist_win[-1][out_start + c] for c in range(c_out)]
        y_bases.append([list(last_out) for _ in range(pred_len)])
        y_hists.append([[row[out_start + c] for c in range(c_out)] for row in hist_win[-label_len:]])
        y_mains.append([[row[out_start + c] for c in range(c_out)] for row in fut_win])
    return x_hists, q_ctxs, f_cvs, y_bases, y_hists, y_mains


def _build_contract_batch(values: list[float], seed_offset: float):
    """构造批大小为 2 的确定性五输入批次（含时变候选扰动、反转、通道置换与常量退化输入）。"""
    _, _, norm = _make_norm_series(values, 48)
    x_hists, q_ctxs, f_cvs, y_bases, y_hists, _ = _build_fcv_windows(
        norm, seq_len=12, pred_len=4, label_len=4, n_hist=5, n_cv=2, n_quality=3, c_out=3, seed_offset=seed_offset
    )
    idxs = (0, 5)
    xh = [x_hists[i] for i in idxs]
    qc = [q_ctxs[i] for i in idxs]
    fcv = [f_cvs[i] for i in idxs]
    yb = [y_bases[i] for i in idxs]
    yh = [y_hists[i] for i in idxs]
    # 保证历史末行前 2 个 CV 通道严格非零（绝对值 > 0.1）
    for b in range(2):
        for c in range(2):
            if abs(xh[b][-1][c]) < 0.1:
                xh[b][-1][c] = float(xh[b][-1][c] + (0.65 if xh[b][-1][c] >= 0.0 else -0.65))
    # 非均匀时变候选扰动（反相+交替形状，确保经 cv_revin 归一化后仍与原候选有显著差异）
    fcv_pert = [
        [
            [
                float(-fcv[b][3 - t][c] + (1.2 if (t + c) % 2 == 0 else -1.2) + 0.5 * (t - 1.5) * (1.0 if c == 0 else -1.0))
                for c in range(2)
            ]
            for t in range(4)
        ]
        for b in range(2)
    ]
    fcv_rev = [list(reversed(sample)) for sample in fcv]
    fcv_perm = [[[row[1], row[0]] for row in sample] for sample in fcv]
    qc_pert = [[float(v + 0.85 * (j + 1)) for j, v in enumerate(row)] for row in qc]
    yh_pert = [
        [
            [float(-3.5 * yh[b][3 - t][c] + (4.0 if (t + c) % 2 == 0 else -4.0)) for c in range(3)]
            for t in range(4)
        ]
        for b in range(2)
    ]

    const_val = float(fmean(xh[0][0]))
    const_xh = [[[const_val for _ in range(5)] for _ in range(12)] for _ in range(2)]
    const_qc = [[const_val for _ in range(3)] for _ in range(2)]
    const_fcv = [[[const_val for _ in range(2)] for _ in range(4)] for _ in range(2)]
    const_yb = [[[const_val for _ in range(3)] for _ in range(4)] for _ in range(2)]
    const_yh = [[[const_val for _ in range(3)] for _ in range(4)] for _ in range(2)]
    return {
        'x_hist': xh,
        'quality_ctx': qc,
        'quality_ctx_perturbed': qc_pert,
        'future_cv': fcv,
        'future_cv_perturbed': fcv_pert,
        'future_cv_reversed': fcv_rev,
        'future_cv_permuted': fcv_perm,
        'y_baseline': yb,
        'y_history': yh,
        'y_history_perturbed': yh_pert,
        'const_x_hist': const_xh,
        'const_quality_ctx': const_qc,
        'const_future_cv': const_fcv,
        'const_y_baseline': const_yb,
        'const_y_history': const_yh,
    }


def _build_scan_x(series: list[float], seq_len: int, width: int, seed_offset: float):
    _, _, norm = _make_norm_series(series, 48)
    mc = _multichannel(norm, width, seed_offset)
    return [mc[0:seq_len], mc[2 : 2 + seq_len]]


def _model_class(name: str):
    if name == _COND_MAMBA_MOE:
        from industrytslib.models.time_series.forecasting.state_space.FutureCVCondMambaMoEWorld import (
            FutureCVCondMambaMoEWorld as Model,
        )
    elif name == _DIRECT_FUSION:
        from industrytslib.models.time_series.forecasting.state_space.FutureCVDirectFusionWorldModel import (
            FutureCVDirectFusionWorldModel as Model,
        )
    elif name == _INVERTED:
        from industrytslib.models.time_series.forecasting.state_space.FutureCVInvertedWorldModel import (
            FutureCVInvertedWorldModel as Model,
        )
    elif name == _PAPER_ALIGNED:
        from industrytslib.models.time_series.forecasting.state_space.FutureCVPaperAlignedWorldModel import (
            FutureCVPaperAlignedWorldModel as Model,
        )
    elif name == _CONCAT_FUSION:
        from industrytslib.models.time_series.forecasting.state_space.FutureCVPaperAlignedWorldModelConcatFusion import (
            FutureCVPaperAlignedWorldModelConcatFusion as Model,
        )
    elif name == _ORACLE_ZEROED:
        from industrytslib.models.time_series.forecasting.state_space.FutureCVPaperAlignedWorldModelOracleZeroed import (
            FutureCVPaperAlignedWorldModelOracleZeroed as Model,
        )
    elif name == _MAMBA_CROSS_ONLY:
        from industrytslib.models.time_series.forecasting.world_model_adapters.mamba_cross_attn_only import (
            FutureCVMambaCrossAttnOnly as Model,
        )
    else:
        raise ValueError(f'未知模型：{name}')
    return Model


def _build_raw_model(name: str, config: dict, *, use_mamba_ref: bool = True, torch_seed: int = 401):
    import torch
    from mamba_ref import install_mamba_ssm_cpu_ref

    torch.manual_seed(torch_seed)
    cfg = SimpleNamespace(**config)
    if use_mamba_ref:
        with install_mamba_ssm_cpu_ref():
            cls = _model_class(name)
            return cls(cfg)
    cls = _model_class(name)
    return cls(cfg)


def _build_model(name: str, config: dict, seed: int, *, use_mamba_ref: bool = True):
    model = _build_raw_model(name, config, use_mamba_ref=use_mamba_ref, torch_seed=seed)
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


def _check_missing_key(model, config: dict, name: str, seed: int, *, use_mamba_ref: bool = True) -> str:
    state = {k: v.clone() for k, v in model.state_dict().items()}
    drop_key = next(k for k, p in sorted(model.named_parameters()) if p.requires_grad)
    state.pop(drop_key)
    fresh = _build_model(name, config, seed, use_mamba_ref=use_mamba_ref)
    try:
        fresh.load_state_dict(state, strict=True)
    except RuntimeError:
        return 'missing_key'
    raise ValueError(f'{name} 缺键 {drop_key} 未被 strict=True 拦截')


def _expect_value_error(fn, tag: str) -> str:
    try:
        fn()
    except ValueError:
        return tag
    raise AssertionError(f'未按预期拦截 ValueError：{tag}')


def _key_weights(name: str, model) -> dict[str, object]:
    want = {
        _COND_MAMBA_MOE: (
            'history_proj.weight',
            'blocks.0.mixer.mamba.in_proj.weight',
            'output_head.3.weight',
            'quality_head.3.weight',
        ),
        _DIRECT_FUSION: (
            'hist_proj.weight',
            'cv_skip.weight',
            'mv_kpi_head.4.weight',
            'fcao_head.4.weight',
        ),
        _INVERTED: (
            'hist_embed.weight',
            'cv_embed.weight',
            'encoder.0.ffn.0.weight',
            'decoder.weight',
        ),
        _PAPER_ALIGNED: (
            'hist_proj.weight',
            'fusion_attn.out_proj.weight',
            'blocks.0.mixer.mamba.in_proj.weight',
            'head.4.weight',
        ),
        _CONCAT_FUSION: (
            'hist_proj.weight',
            'fusion_concat_proj.0.weight',
            'blocks.0.mixer.mamba.in_proj.weight',
            'head.4.weight',
        ),
        _ORACLE_ZEROED: (
            'hist_proj.weight',
            'fusion_attn.out_proj.weight',
            'blocks.0.mixer.mamba.in_proj.weight',
            'head.4.weight',
        ),
        _MAMBA_CROSS_ONLY: (
            'inner.hist_proj.weight',
            'inner.blocks.0.mixer.mamba.in_proj.weight',
            'inner.head.4.weight',
            'quality_head.network.4.weight',
        ),
    }[name]
    params = dict(model.named_parameters())
    return {k: params[k].detach().cpu().tolist() for k in want}


def _check_mamba_scan_chunk(mamba_mod, x_list: list, split_at: int) -> dict:
    """检验纯 CPU 方案 A Mamba 整段与分块前向/状态/反向梯度一致性。"""
    import torch

    x_t = torch.tensor(x_list, dtype=torch.float32)
    b, _, _ = x_t.shape
    w_x = x_t.clone().requires_grad_(True)
    mamba_mod.zero_grad(set_to_none=True)
    w_out, w_cs, w_ss = mamba_mod.forward_with_state(w_x)
    w_out.sum().backward()
    w_in_grad = w_x.grad.detach().tolist()
    w_p_grad = _grad_l2_map(mamba_mod)

    c_x = x_t.clone().requires_grad_(True)
    mamba_mod.zero_grad(set_to_none=True)
    o1, cs1, ss1 = mamba_mod.forward_with_state(c_x[:, :split_at, :])
    o2, c_cs, c_ss = mamba_mod.forward_with_state(c_x[:, split_at:, :], conv_state=cs1, ssm_state=ss1)
    c_out = torch.cat([o1, o2], dim=1)
    c_out.sum().backward()
    c_in_grad = c_x.grad.detach().tolist()
    c_p_grad = _grad_l2_map(mamba_mod)

    with torch.no_grad():
        cold_out, _, _ = mamba_mod.forward_with_state(x_t[:, split_at:, :])
        zero_cs = torch.zeros((b, mamba_mod.d_inner, mamba_mod.d_conv), dtype=torch.float32)
        zero_ss = torch.zeros((b, mamba_mod.d_inner, mamba_mod.d_state), dtype=torch.float32)
        rst_out, _, _ = mamba_mod.forward_with_state(x_t[:, split_at:, :], conv_state=zero_cs, ssm_state=zero_ss)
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


def _check_lightweight_moe(moe_block, feat, label: str) -> dict:
    import torch

    _assert_no_lightweight_moe_ties(moe_block, feat, label)
    moe_block.eval()
    with torch.no_grad():
        out = moe_block(feat)
        bal = float(moe_block._last_balance_loss.item())
        act_frac = float(moe_block._last_active_fraction)

    tie_block = copy.deepcopy(moe_block)
    tie_block.eval()
    with torch.no_grad():
        tie_block.gate.weight.zero_()
        tie_block.gate.bias.zero_()
        tie_out = tie_block(feat)
        tie_act = float(tie_block._last_active_fraction)

    return {
        'moe_invoked': True,
        'moe_top_k': int(moe_block.top_k),
        'moe_num_experts': int(moe_block.num_experts),
        'moe_active_fraction': act_frac,
        'moe_balance_loss': bal,
        'moe_out': out.detach().tolist(),
        'moe_tie_out': tie_out.detach().tolist(),
        'moe_tie_active_fraction': tie_act,
    }


def _make_quality_targets(y_mains, *, mode: str, quality_horizon_steps: int = 4):
    if mode == 'alias_last_channel':
        return [[[row[-1]] for row in w] for w in y_mains]
    if mode == 'scaled_shift':
        return [[[float(row[-1] * 0.6 + 0.15)] for row in w] for w in y_mains]
    if mode == 'chunk_mean_shift':
        out = []
        for w in y_mains:
            step = max(1, len(w) // quality_horizon_steps)
            rows = []
            for k in range(quality_horizon_steps):
                chunk = w[k * step : (k + 1) * step] if k < quality_horizon_steps - 1 else w[k * step :]
                rows.append([float(fmean(r[-1] for r in chunk) * 0.6 + 0.15)])
            out.append(rows)
        return out
    raise ValueError(f'未知质量目标模式：{mode}')


def _train_fcv_world(
    name: str,
    cfg: dict,
    values: list[float],
    seed: int,
    *,
    use_mamba_ref: bool,
    compute_layer: str,
    mamba_ssm_used: bool,
    train_loss_mode: str,
    quality_target_mode: str,
) -> dict:
    import torch

    seq_len = int(cfg.get('seq_len', 12))
    pred_len = int(cfg['pred_len'])
    label_len = int(cfg.get('label_len', 4))
    n_hist = int(cfg['n_hist_features'])
    n_cv = int(cfg['n_future_cv_features'])
    n_quality = int(cfg['n_quality_features'])
    c_out = int(cfg['c_out'])
    q_steps = int(cfg.get('quality_horizon_steps', pred_len))

    train_end = 48
    mean, scale, norm = _make_norm_series(values, train_end)
    xs, qctxs, fcvs, ybases, yhists, ymains = _build_fcv_windows(
        norm, seq_len, pred_len, label_len, n_hist, n_cv, n_quality, c_out, 0.1 * (seed - 400)
    )
    yquals = _make_quality_targets(ymains, mode=quality_target_mode, quality_horizon_steps=q_steps)
    n = len(xs)
    train_idx = list(range(0, n - 14))
    val_idx = list(range(n - 14, n - 7))
    test_idx = list(range(n - 7, n))

    model = _build_model(name, cfg, seed, use_mamba_ref=use_mamba_ref)
    init_sha = _weights_sha256(model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=_LR, eps=_ADAM_EPS)

    batch_losses, batch_main_losses, batch_qual_losses = [], [], []
    first_md = first_qp = first_grad_l2 = first_updated_l2 = input_grad = fcv_grad = key_w = None
    fcv_grad_is_none = False
    best_rmse, best_epoch, best_state = float('inf'), 0, None
    val_main_maes, val_main_rmses, val_qual_maes, val_qual_rmses, val_total_rmses = [], [], [], [], []

    for epoch in range(_EPOCHS):
        model.train()
        for start in range(0, len(train_idx), _BATCH):
            idxs = train_idx[start : start + _BATCH]
            bxh = torch.tensor([xs[i] for i in idxs], dtype=torch.float32)
            bq = torch.tensor([qctxs[i] for i in idxs], dtype=torch.float32)
            bfcv = torch.tensor([fcvs[i] for i in idxs], dtype=torch.float32)
            byb = torch.tensor([ybases[i] for i in idxs], dtype=torch.float32)
            byh = torch.tensor([yhists[i] for i in idxs], dtype=torch.float32)
            bym = torch.tensor([ymains[i] for i in idxs], dtype=torch.float32)
            byq = torch.tensor([yquals[i] for i in idxs], dtype=torch.float32)
            if first_md is None:
                bxh.requires_grad_(True)
                bfcv.requires_grad_(True)
            opt.zero_grad(set_to_none=True)
            ym, yq = model(bxh, bq, bfcv, byb, byh)
            lm = torch.nn.functional.mse_loss(ym, bym)
            lq = torch.nn.functional.mse_loss(yq, byq)
            loss = lm + lq if train_loss_mode == 'main_plus_quality' else lm
            loss.backward()
            batch_main_losses.append(float(lm.item()))
            batch_qual_losses.append(float(lq.item()))
            batch_losses.append(float(loss.item()))
            if first_md is None:
                first_md = ym.detach().tolist()
                first_qp = yq.detach().tolist()
                input_grad = bxh.grad.detach().tolist()
                fcv_grad_is_none = bfcv.grad is None
                fcv_grad = (
                    torch.zeros_like(bfcv).tolist() if bfcv.grad is None else bfcv.grad.detach().tolist()
                )
                first_grad_l2 = _grad_l2_map(model)
                opt.step()
                first_updated_l2 = _param_l2_map(model)
                key_w = _key_weights(name, model)
            else:
                opt.step()

        model.eval()
        with torch.no_grad():
            vxh = torch.tensor([xs[i] for i in val_idx], dtype=torch.float32)
            vq = torch.tensor([qctxs[i] for i in val_idx], dtype=torch.float32)
            vfcv = torch.tensor([fcvs[i] for i in val_idx], dtype=torch.float32)
            vyb = torch.tensor([ybases[i] for i in val_idx], dtype=torch.float32)
            vyh = torch.tensor([yhists[i] for i in val_idx], dtype=torch.float32)
            vym = torch.tensor([ymains[i] for i in val_idx], dtype=torch.float32) * scale + mean
            vyq = torch.tensor([yquals[i] for i in val_idx], dtype=torch.float32) * scale + mean
            vmp, vqp = model(vxh, vq, vfcv, vyb, vyh)
            vmp = vmp * scale + mean
            vqp = vqp * scale + mean
            mm, mr = _metrics_mae_rmse(vmp, vym)
            qm, qr = _metrics_mae_rmse(vqp, vyq)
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

    if len(val_total_rmses) >= 2 and abs(val_total_rmses[0] - val_total_rmses[1]) < 1e-4:
        raise ValueError(f'{name} seed={seed} 验证 RMSE 间距过近：{val_total_rmses}')

    model.load_state_dict(best_state)
    model.eval()
    txh = torch.tensor([xs[i] for i in test_idx], dtype=torch.float32)
    tq = torch.tensor([qctxs[i] for i in test_idx], dtype=torch.float32)
    tfcv = torch.tensor([fcvs[i] for i in test_idx], dtype=torch.float32)
    tyb = torch.tensor([ybases[i] for i in test_idx], dtype=torch.float32)
    tyh = torch.tensor([yhists[i] for i in test_idx], dtype=torch.float32)
    tym = torch.tensor([ymains[i] for i in test_idx], dtype=torch.float32) * scale + mean
    tyq = torch.tensor([yquals[i] for i in test_idx], dtype=torch.float32) * scale + mean
    with torch.no_grad():
        tmp, tqp = model(txh, tq, tfcv, tyb, tyh)
    tmp = tmp * scale + mean
    tqp = tqp * scale + mean
    tmm, tmr = _metrics_mae_rmse(tmp, tym)
    tqm, tqr = _metrics_mae_rmse(tqp, tyq)

    reloaded = _build_model(name, cfg, seed, use_mamba_ref=use_mamba_ref)
    reloaded.load_state_dict(best_state)
    reloaded.eval()
    with torch.no_grad():
        rmp, rqp = reloaded(txh, tq, tfcv, tyb, tyh)
    rmp = rmp * scale + mean
    rqp = rqp * scale + mean

    miss_err = _check_missing_key(model, cfg, name, seed, use_mamba_ref=use_mamba_ref)
    return {
        'inputs': {
            'config': cfg,
            'values': values,
            'seq_len': seq_len,
            'label_len': label_len,
            'train_end': train_end,
            'train_idx': train_idx,
            'val_idx': val_idx,
            'test_idx': test_idx,
            'batch_size': _BATCH,
            'epochs': _EPOCHS,
            'lr': _LR,
            'adam_eps': _ADAM_EPS,
            'optimizer': 'adam',
            'train_loss_mode': train_loss_mode,
            'quality_target_mode': quality_target_mode,
            'init_seed': seed,
            'init_spec': INIT_SPEC,
            'window_seed_offset': 0.1 * (seed - 400),
            'missing_key': next(k for k, p in sorted(model.named_parameters()) if p.requires_grad),
        },
        'outputs': {
            'mean': mean,
            'scale': scale,
            'initial_weights_sha256': init_sha,
            'train_compute_layer': compute_layer,
            'train_mamba_ssm_used': mamba_ssm_used,
            'batch_losses': batch_losses,
            'batch_main_losses': batch_main_losses,
            'batch_quality_losses': batch_qual_losses,
            'first_main_pred': first_md,
            'first_quality_pred': first_qp,
            'input_gradient': input_grad,
            'future_cv_input_gradient': fcv_grad,
            'future_cv_grad_is_none': fcv_grad_is_none,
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
            'test_quality_pred': tqp.detach().tolist(),
            'test_main_mae': tmm,
            'test_main_rmse': tmr,
            'test_quality_mae': tqm,
            'test_quality_rmse': tqr,
            'reloaded_test_main_pred': rmp.detach().tolist(),
            'reloaded_test_quality_pred': rqp.detach().tolist(),
            'missing_key_error': miss_err,
        },
    }


# ---------------------------------------------------------------------------
# 1. FutureCVCondMambaMoEWorld
# ---------------------------------------------------------------------------


def _cond_mamba_moe_cases(values: list[float]) -> dict:
    import torch
    from industrytslib.models.time_series.layers.nll_head import NLLHead

    base_cfg = {
        'n_hist_features': 5,
        'n_future_cv_features': 2,
        'n_quality_features': 3,
        'pred_len': 4,
        'quality_horizon_steps': 2,
        'c_out': 3,
        'd_model': 8,
        'n_heads': 2,
        'e_layers': 2,
        'd_state': 4,
        'd_conv': 2,
        'expand': 2,
        'num_experts': 3,
        'moe_top_k': 2,
        'dropout': 0.0,
        'main_output_mode': 'hybrid',
        'main_residual_scale': 0.25,
        'hybrid_direct_residual_blend': 0.5,
        'sequence_mixer_type': 'mamba',
        'future_sequence_mixer_type': 'mamba',
        'target_history_encoder_type': 'none',
        'attention_backend': 'math',
        'future_cv_support_zscore_limit': 0.25,
        'latent_support_norm_limit': 0.5,
        'enable_ood_head': True,
        'ood_embed_dim': 4,
        'ood_hidden_dim': 8,
        'ood_min_support_samples': 2,
        'enable_nll_head': True,
        'nll_out_dim': 1,
        'nll_hidden_dim': 8,
        'nll_sigma_floor': 1e-3,
    }
    cfg_gru = {**base_cfg, 'sequence_mixer_type': 'gru', 'future_sequence_mixer_type': 'identity'}
    cfg_ffn = {**base_cfg, 'sequence_mixer_type': 'ffn', 'future_sequence_mixer_type': 'ffn'}
    cfg_fgru = {**base_cfg, 'sequence_mixer_type': 'ffn', 'future_sequence_mixer_type': 'gru'}
    cfg_res = {**base_cfg, 'main_output_mode': 'residual', 'main_residual_scale': 0.25}
    cfg_dir = {**base_cfg, 'main_output_mode': 'direct'}
    cfg_thist = {**base_cfg, 'main_output_mode': 'direct', 'target_history_encoder_type': 'gru'}
    cfg_pre = {**base_cfg, 'world_model_stage': 'process_pretrain'}

    batch = _build_contract_batch(values, 0.11)
    xh = torch.tensor(batch['x_hist'], dtype=torch.float32)
    qc = torch.tensor(batch['quality_ctx'], dtype=torch.float32)
    fcv = torch.tensor(batch['future_cv'], dtype=torch.float32)
    fcv_pt = torch.tensor(batch['future_cv_perturbed'], dtype=torch.float32)
    yb = torch.tensor(batch['y_baseline'], dtype=torch.float32)
    yh = torch.tensor(batch['y_history'], dtype=torch.float32)
    yh_pt = torch.tensor(batch['y_history_perturbed'], dtype=torch.float32)
    c_xh = torch.tensor(batch['const_x_hist'], dtype=torch.float32)
    c_qc = torch.tensor(batch['const_quality_ctx'], dtype=torch.float32)
    c_fcv = torch.tensor(batch['const_future_cv'], dtype=torch.float32)
    c_yb = torch.tensor(batch['const_y_baseline'], dtype=torch.float32)

    m_mamba = _build_model(_COND_MAMBA_MOE, base_cfg, 401, use_mamba_ref=True)
    m_mamba.eval()
    with torch.no_grad():
        ym, yq = m_mamba(xh, qc, fcv, yb, yh)
        aux = dict(m_mamba._last_aux)
        ym_h, yq_h = m_mamba(xh, qc, fcv, yb, yh_pt)
        ym_pt, yq_pt = m_mamba(xh, qc, fcv_pt, yb, yh)
        c_ym, c_yq = m_mamba(c_xh, c_qc, c_fcv, c_yb, None)
    hidden_inv = bool(
        float((ym - ym_h).abs().max().item()) == 0.0
        and float((yq - yq_h).abs().max().item()) == 0.0
    )
    pert_diff = float((ym - ym_pt).abs().max().item())
    cv_sens = bool(pert_diff > 1e-4)
    if not cv_sens:
        raise ValueError(f'FutureCVCondMambaMoEWorld 候选扰动差值过小：{pert_diff:.3e}')
    ood_below_zero = bool(float(aux['ood_distance'].abs().max().item()) == 0.0)
    nll_mu = aux['nll_mu'].clone()
    nll_lv = aux['nll_log_sigma_sq'].clone()
    nll_loss = float(NLLHead.gaussian_nll(nll_mu, nll_lv, torch.zeros_like(nll_mu)).item())
    nll_exc = NLLHead.exceed_probability(nll_mu, nll_lv, 0.25, side='upper')
    min_lv = 2.0 * math.log(base_cfg['nll_sigma_floor'])
    nll_clamped = bool((nll_lv >= min_lv - 1e-6).all().item() and (nll_lv <= 20.0 + 1e-6).all().item())

    # OOD 激活：train 更新支撑集（B=2 >= min_support_samples=2）后在 eval 测扰动样本距离
    m_ood = _build_model(_COND_MAMBA_MOE, base_cfg, 401, use_mamba_ref=True)
    m_ood.train()
    with torch.no_grad():
        m_ood(xh, qc, fcv, yb, yh)
    m_ood.eval()
    with torch.no_grad():
        m_ood(xh, qc, fcv_pt, yb, yh)
        ood_dist_active = m_ood._last_aux['ood_distance'].detach().tolist()

    # GRU / FFN / Future-GRU 显式分离混合层（禁止按设备静默换层）
    m_gru = _build_model(_COND_MAMBA_MOE, cfg_gru, 401, use_mamba_ref=True)
    m_ffn = _build_model(_COND_MAMBA_MOE, cfg_ffn, 401, use_mamba_ref=True)
    m_fgru = _build_model(_COND_MAMBA_MOE, cfg_fgru, 401, use_mamba_ref=True)
    m_res = _build_model(_COND_MAMBA_MOE, cfg_res, 401, use_mamba_ref=True)
    m_dir = _build_model(_COND_MAMBA_MOE, cfg_dir, 401, use_mamba_ref=True)
    m_th = _build_model(_COND_MAMBA_MOE, cfg_thist, 401, use_mamba_ref=True)
    m_pre = _build_model(_COND_MAMBA_MOE, cfg_pre, 401, use_mamba_ref=True)
    for mod in (m_gru, m_ffn, m_fgru, m_res, m_dir, m_th, m_pre):
        mod.eval()
    with torch.no_grad():
        gru_ym, gru_yq = m_gru(xh, qc, fcv, yb, yh)
        ffn_ym, ffn_yq = m_ffn(xh, qc, fcv, yb, yh)
        fgru_ym, fgru_yq = m_fgru(xh, qc, fcv, yb, yh)
        res_ym, _ = m_res(xh, qc, fcv, yb, yh)
        dir_ym, _ = m_dir(xh, qc, fcv, yb, yh)
        th_ym, _ = m_th(xh, qc, fcv, yb, yh)
        th_ym_pt, _ = m_th(xh, qc, fcv, yb, yh_pt)
        pre_out = m_pre(xh, qc, fcv, yb, yh)
    th_diff = float((th_ym - th_ym_pt).abs().max().item())
    th_sens = bool(th_diff > 5e-5)
    if not th_sens:
        raise ValueError(
            f'FutureCVCondMambaMoEWorld target_history 扰动差值过小：{th_diff:.3e}'
        )
    pre_single = isinstance(pre_out, torch.Tensor)

    # 原始 __init__ 中性条件调制与零残差头核验
    m_raw = _build_raw_model(_COND_MAMBA_MOE, cfg_res, use_mamba_ref=True, torch_seed=401)
    m_raw.eval()
    with torch.no_grad():
        h_r = m_raw.history_proj(xh)
        q_r = m_raw.quality_proj(qc)
        c_h = m_raw._apply_history_conditioning(h_r, q_r)
        film_id = bool(float((c_h - h_r).abs().max().item()) == 0.0)
        f_r = m_raw.future_cv_proj(fcv)
        fc_in = torch.cat([f_r, q_r.unsqueeze(1).expand(-1, f_r.shape[1], -1)], dim=-1)
        f_g = f_r + torch.tanh(m_raw.future_context_gate(fc_in))
        gate_id = bool(float((f_g - f_r).abs().max().item()) == 0.0)
        raw_ym, raw_yq = m_raw(xh, qc, fcv, yb, yh)
        raw_base_ok = bool(
            float((raw_ym - yb).abs().max().item()) == 0.0
            and float(raw_yq.abs().max().item()) == 0.0
        )

    # 反向可达
    m_bwd = _build_model(_COND_MAMBA_MOE, base_cfg, 401, use_mamba_ref=True)
    m_bwd.train()
    xh_r = xh.clone().requires_grad_(True)
    fcv_r = fcv.clone().requires_grad_(True)
    bm, bq = m_bwd(xh_r, qc, fcv_r, yb, yh)
    (bm.sum() + bq.sum()).backward()
    bwd_ok = bool(
        xh_r.grad is not None and torch.isfinite(xh_r.grad).all() and float(xh_r.grad.abs().sum().item()) > 0.0
        and fcv_r.grad is not None and torch.isfinite(fcv_r.grad).all() and float(fcv_r.grad.abs().sum().item()) > 0.0
    )

    # 非法配置与基线形状错误反例
    err_seq = _expect_value_error(
        lambda: _build_raw_model(_COND_MAMBA_MOE, {**base_cfg, 'sequence_mixer_type': 'bad'}),
        'invalid_sequence_mixer_type',
    )
    err_fut = _expect_value_error(
        lambda: _build_raw_model(_COND_MAMBA_MOE, {**base_cfg, 'future_sequence_mixer_type': 'bad'}),
        'invalid_future_sequence_mixer_type',
    )
    err_th = _expect_value_error(
        lambda: _build_raw_model(_COND_MAMBA_MOE, {**base_cfg, 'target_history_encoder_type': 'bad'}),
        'invalid_target_history_encoder_type',
    )
    err_ab = _expect_value_error(
        lambda: _build_raw_model(_COND_MAMBA_MOE, {**base_cfg, 'attention_backend': 'bad'}),
        'invalid_attention_backend',
    )
    err_mm = _expect_value_error(
        lambda: _build_raw_model(_COND_MAMBA_MOE, {**base_cfg, 'main_output_mode': 'bad'}),
        'invalid_main_output_mode',
    )
    err_bl = _expect_value_error(
        lambda: _build_raw_model(_COND_MAMBA_MOE, {**base_cfg, 'hybrid_direct_residual_blend': 1.5}),
        'invalid_hybrid_direct_residual_blend',
    )
    err_bs = _expect_value_error(
        lambda: m_mamba(xh, qc, fcv, torch.zeros((2, 3, 3))),
        'baseline_shape_mismatch',
    )

    contract = {
        'inputs': {
            'config': base_cfg,
            'config_gru': cfg_gru,
            'config_ffn': cfg_ffn,
            'config_future_gru': cfg_fgru,
            'config_residual': cfg_res,
            'config_direct': cfg_dir,
            'config_target_hist': cfg_thist,
            'config_pretrain': cfg_pre,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            'nll_exceed_threshold': 0.25,
            **batch,
        },
        'outputs': {
            'compute_layer': 'mamba_ssm_cpu_ref',
            'mamba_ssm_used': True,
            'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
            'gru_compute_layer': 'native_pytorch_cpu',
            'gru_mamba_ssm_used': False,
            'cuda_fast_path_used': False,
            'backward_reachable': bwd_ok,
            'const_all_finite': bool(torch.isfinite(c_ym).all() and torch.isfinite(c_yq).all()),
            'quality_axis': 'pooled_quality_head',
            'quality_horizon_steps': int(yq.shape[1]),
            'pretrain_returns_single': pre_single,
            'hidden_future_invariant': hidden_inv,
            'future_cv_sensitive': cv_sens,
            'respond_eligible': cv_sens,
            'non_responsive_rejected': True,
            'mamba_y_main': ym.detach().tolist(),
            'mamba_y_quality': yq.detach().tolist(),
            'gru_y_main': gru_ym.detach().tolist(),
            'gru_y_quality': gru_yq.detach().tolist(),
            'ffn_y_main': ffn_ym.detach().tolist(),
            'ffn_y_quality': ffn_yq.detach().tolist(),
            'future_gru_y_main': fgru_ym.detach().tolist(),
            'future_gru_y_quality': fgru_yq.detach().tolist(),
            'perturbed_y_main': ym_pt.detach().tolist(),
            'perturbed_y_quality': yq_pt.detach().tolist(),
            'future_cv_pert_max_diff': pert_diff,
            'residual_y_main': res_ym.detach().tolist(),
            'direct_y_main': dir_ym.detach().tolist(),
            'hybrid_y_main': ym.detach().tolist(),
            'target_hist_y_main': th_ym.detach().tolist(),
            'target_hist_perturbed_y_main': th_ym_pt.detach().tolist(),
            'target_hist_sensitive': th_sens,
            'neutral_init_history_film_identity': film_id,
            'neutral_init_future_gate_identity': gate_id,
            'neutral_init_matches_baseline_and_zero_quality': raw_base_ok,
            'future_cv_support_violation': aux['future_cv_support_violation'].detach().tolist(),
            'latent_support_violation': aux['latent_support_violation'].detach().tolist(),
            'moe_balance_loss_aux': float(aux['moe_balance_loss'].item()),
            'ood_below_min_zero': ood_below_zero,
            'ood_dist_active': ood_dist_active,
            'nll_mu': nll_mu.detach().tolist(),
            'nll_log_sigma_sq': nll_lv.detach().tolist(),
            'nll_loss': nll_loss,
            'nll_exceed_upper': nll_exc.detach().tolist(),
            'nll_sigma_clamped': nll_clamped,
            'invalid_seq_mixer_error': err_seq,
            'invalid_future_mixer_error': err_fut,
            'invalid_target_hist_error': err_th,
            'invalid_attn_backend_error': err_ab,
            'invalid_main_mode_error': err_mm,
            'invalid_hybrid_blend_error': err_bl,
            'bad_baseline_shape_error': err_bs,
            'const_y_main': c_ym.detach().tolist(),
            'const_y_quality': c_yq.detach().tolist(),
        },
    }

    scan_x = _build_scan_x(values, 4, base_cfg['d_model'], 0.31)
    scan_res = _check_mamba_scan_chunk(m_mamba.blocks[0].mixer.mamba, scan_x, 2)
    scan_t = torch.tensor(scan_x, dtype=torch.float32)
    moe_res = _check_lightweight_moe(m_mamba.blocks[0].moe, scan_t, 'FutureCVCondMambaMoEWorld.blocks[0].moe')
    with torch.no_grad():
        mx_mamba = m_mamba.blocks[0].mixer(scan_t)
        mx_gru = m_gru.blocks[0].mixer(scan_t)
        mx_ffn = m_ffn.blocks[0].mixer(scan_t)
        mamba_vs_gru_diff = float((mx_mamba - mx_gru).abs().max().item())

    mixer_and_moe = {
        'inputs': {
            'config': base_cfg,
            'config_gru': cfg_gru,
            'config_ffn': cfg_ffn,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            'x': scan_x,
            'split_at': 2,
        },
        'outputs': {
            **scan_res,
            **moe_res,
            'mixer_mamba_out': mx_mamba.detach().tolist(),
            'mixer_gru_out': mx_gru.detach().tolist(),
            'mixer_ffn_out': mx_ffn.detach().tolist(),
            'mamba_vs_gru_diff': mamba_vs_gru_diff,
        },
    }

    train_cfg = {
        **base_cfg,
        'target_history_encoder_type': 'gru',
        'enable_ood_head': False,
        'enable_nll_head': False,
    }
    cases = {'contract': contract, 'mixer_and_moe': mixer_and_moe}
    for seed in _SEEDS:
        cases[f'train_{seed}'] = _train_fcv_world(
            _COND_MAMBA_MOE,
            train_cfg,
            values,
            seed,
            use_mamba_ref=True,
            compute_layer='mamba_ssm_cpu_ref',
            mamba_ssm_used=True,
            train_loss_mode='main_plus_quality',
            quality_target_mode='chunk_mean_shift',
        )
    return cases


# ---------------------------------------------------------------------------
# 2. FutureCVDirectFusionWorldModel
# ---------------------------------------------------------------------------


def _direct_fusion_cases(values: list[float]) -> dict:
    import torch

    base_cfg = {
        'n_hist_features': 5,
        'n_future_cv_features': 2,
        'n_quality_features': 3,
        'pred_len': 4,
        'c_out': 3,
        'd_model': 8,
        'n_heads': 2,
        'dropout': 0.0,
        'main_output_mode': 'direct',
        'main_residual_scale': 0.5,
        'hybrid_direct_residual_blend': 0.25,
        'enable_cv_skip': True,
        'cv_skip_init': 'default',
    }
    cfg_hyb = {**base_cfg, 'main_output_mode': 'hybrid'}
    cfg_noskip = {**base_cfg, 'enable_cv_skip': False}
    cfg_zskip = {**base_cfg, 'cv_skip_init': 'zeros'}
    cfg_pre = {**base_cfg, 'world_model_stage': 'process_pretrain'}

    batch = _build_contract_batch(values, 0.21)
    xh = torch.tensor(batch['x_hist'], dtype=torch.float32)
    qc = torch.tensor(batch['quality_ctx'], dtype=torch.float32)
    fcv = torch.tensor(batch['future_cv'], dtype=torch.float32)
    fcv_pt = torch.tensor(batch['future_cv_perturbed'], dtype=torch.float32)
    fcv_rev = torch.tensor(batch['future_cv_reversed'], dtype=torch.float32)
    yb = torch.tensor(batch['y_baseline'], dtype=torch.float32)
    yh = torch.tensor(batch['y_history'], dtype=torch.float32)
    yh_pt = torch.tensor(batch['y_history_perturbed'], dtype=torch.float32)
    c_xh = torch.tensor(batch['const_x_hist'], dtype=torch.float32)
    c_qc = torch.tensor(batch['const_quality_ctx'], dtype=torch.float32)
    c_fcv = torch.tensor(batch['const_future_cv'], dtype=torch.float32)
    c_yb = torch.tensor(batch['const_y_baseline'], dtype=torch.float32)

    m = _build_model(_DIRECT_FUSION, base_cfg, 401, use_mamba_ref=False)
    m_hyb = _build_model(_DIRECT_FUSION, cfg_hyb, 401, use_mamba_ref=False)
    m_noskip = _build_model(_DIRECT_FUSION, cfg_noskip, 401, use_mamba_ref=False)
    m_pre = _build_model(_DIRECT_FUSION, cfg_pre, 401, use_mamba_ref=False)
    for mod in (m, m_hyb, m_noskip, m_pre):
        mod.eval()
    with torch.no_grad():
        ym, yf = m(xh, qc, fcv, yb, yh)
        ym_h, yf_h = m(xh, qc, fcv, yb, yh_pt)
        ym_nb, _ = m(xh, qc, fcv, None, yh)
        ym_pt, _ = m(xh, qc, fcv_pt, yb, yh)
        ym_rev, _ = m(xh, qc, fcv_rev, yb, yh)
        hyb_ym, hyb_yf = m_hyb(xh, qc, fcv, yb, yh)
        ns_ym, _ = m_noskip(xh, qc, fcv, yb, yh)
        pre_out = m_pre(xh, qc, fcv, yb, yh)
        c_ym, c_yf = m(c_xh, c_qc, c_fcv, c_yb, None)

    alias_exact = bool(torch.equal(yf, ym[..., -1:]))
    hidden_inv = bool(
        float((ym - ym_h).abs().max().item()) == 0.0
        and float((yf - yf_h).abs().max().item()) == 0.0
    )
    pert_diff = float((ym - ym_pt).abs().max().item())
    cv_sens = bool(pert_diff > 1e-4)
    if not cv_sens:
        raise ValueError(f'FutureCVDirectFusionWorldModel 候选扰动差值过小：{pert_diff:.3e}')
    order_sens = bool(float((ym - ym_rev).abs().max().item()) > 1e-4)
    skip_diff = float((ym - ns_ym).abs().max().item())

    m_zskip = _build_raw_model(_DIRECT_FUSION, cfg_zskip, use_mamba_ref=False, torch_seed=401)
    zskip_exact = bool(
        float(m_zskip.cv_skip.weight.abs().max().item()) == 0.0
        and float(m_zskip.cv_skip.bias.abs().max().item()) == 0.0
    )

    m_bwd = _build_model(_DIRECT_FUSION, base_cfg, 401, use_mamba_ref=False)
    m_bwd.train()
    xh_r = xh.clone().requires_grad_(True)
    fcv_r = fcv.clone().requires_grad_(True)
    bm, _ = m_bwd(xh_r, qc, fcv_r, yb, yh)
    bm.sum().backward()
    bwd_ok = bool(
        xh_r.grad is not None and torch.isfinite(xh_r.grad).all() and float(xh_r.grad.abs().sum().item()) > 0.0
        and fcv_r.grad is not None and torch.isfinite(fcv_r.grad).all() and float(fcv_r.grad.abs().sum().item()) > 0.0
    )

    err_mm = _expect_value_error(
        lambda: _build_raw_model(_DIRECT_FUSION, {**base_cfg, 'main_output_mode': 'residual'}, use_mamba_ref=False),
        'invalid_main_output_mode',
    )
    err_bl = _expect_value_error(
        lambda: _build_raw_model(_DIRECT_FUSION, {**base_cfg, 'hybrid_direct_residual_blend': -0.1}, use_mamba_ref=False),
        'invalid_hybrid_direct_residual_blend',
    )
    err_si = _expect_value_error(
        lambda: _build_raw_model(_DIRECT_FUSION, {**base_cfg, 'cv_skip_init': 'bad'}, use_mamba_ref=False),
        'invalid_cv_skip_init',
    )
    err_bs = _expect_value_error(
        lambda: m(xh, qc, fcv, torch.zeros((2, 3, 3))),
        'baseline_shape_mismatch',
    )

    contract = {
        'inputs': {
            'config': base_cfg,
            'config_hybrid': cfg_hyb,
            'config_no_skip': cfg_noskip,
            'config_zero_skip': cfg_zskip,
            'config_pretrain': cfg_pre,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            **batch,
        },
        'outputs': {
            'compute_layer': 'native_pytorch_cpu',
            'mamba_ssm_used': False,
            'cuda_fast_path_used': False,
            'backward_reachable': bwd_ok,
            'const_all_finite': bool(torch.isfinite(c_ym).all() and torch.isfinite(c_yf).all()),
            'quality_axis': 'fcao_alias_last_channel',
            'fcao_alias_exact': alias_exact,
            'pretrain_returns_single': isinstance(pre_out, torch.Tensor),
            'hidden_future_invariant': hidden_inv,
            'future_cv_sensitive': cv_sens,
            'respond_eligible': cv_sens,
            'non_responsive_rejected': True,
            'direct_y_main': ym.detach().tolist(),
            'direct_y_fcao': yf.detach().tolist(),
            'hybrid_y_main': hyb_ym.detach().tolist(),
            'hybrid_y_fcao': hyb_yf.detach().tolist(),
            'no_baseline_y_main': ym_nb.detach().tolist(),
            'no_cv_skip_y_main': ns_ym.detach().tolist(),
            'cv_skip_diff': skip_diff,
            'cv_skip_zeros_init_exact': zskip_exact,
            'perturbed_y_main': ym_pt.detach().tolist(),
            'future_cv_pert_max_diff': pert_diff,
            'reversed_cv_y_main': ym_rev.detach().tolist(),
            'future_cv_order_sensitive': order_sens,
            'invalid_main_mode_error': err_mm,
            'invalid_hybrid_blend_error': err_bl,
            'invalid_cv_skip_init_error': err_si,
            'bad_baseline_shape_error': err_bs,
            'const_y_main': c_ym.detach().tolist(),
            'const_y_fcao': c_yf.detach().tolist(),
        },
    }

    cases = {'contract': contract}
    for seed in _SEEDS:
        cases[f'train_{seed}'] = _train_fcv_world(
            _DIRECT_FUSION,
            cfg_hyb,
            values,
            seed,
            use_mamba_ref=False,
            compute_layer='native_pytorch_cpu',
            mamba_ssm_used=False,
            train_loss_mode='main_only_fcao_alias',
            quality_target_mode='alias_last_channel',
        )
    return cases


# ---------------------------------------------------------------------------
# 3. FutureCVInvertedWorldModel
# ---------------------------------------------------------------------------


def _inverted_cases(values: list[float]) -> dict:
    import torch

    base_cfg = {
        'n_hist_features': 5,
        'n_future_cv_features': 2,
        'n_quality_features': 3,
        'seq_len': 12,
        'pred_len': 4,
        'c_out': 3,
        'd_model': 8,
        'n_heads': 2,
        'e_layers': 2,
        'dropout': 0.0,
        'main_output_mode': 'direct',
        'main_residual_scale': 0.5,
        'hybrid_direct_residual_blend': 0.25,
        'inverted_revin_affine': False,
        'cv_encoder_mode': 'linear',
        'cv_injection_mode': 'none',
    }
    cfg_patch = {**base_cfg, 'cv_encoder_mode': 'patch', 'cv_patch_size': 2}
    cfg_hyb = {**base_cfg, 'main_output_mode': 'hybrid'}
    cfg_rfilm = {
        **base_cfg,
        'cv_injection_mode': 'residual_film',
        'cv_injection_gamma_init': 0.75,
        'cv_inject_freeze': False,
    }
    cfg_rfilm_freeze = {**cfg_rfilm, 'cv_inject_freeze': True}
    cfg_pre = {**base_cfg, 'world_model_stage': 'process_pretrain'}

    batch = _build_contract_batch(values, 0.31)
    xh = torch.tensor(batch['x_hist'], dtype=torch.float32)
    qc = torch.tensor(batch['quality_ctx'], dtype=torch.float32)
    fcv = torch.tensor(batch['future_cv'], dtype=torch.float32)
    fcv_pt = torch.tensor(batch['future_cv_perturbed'], dtype=torch.float32)
    fcv_perm = torch.tensor(batch['future_cv_permuted'], dtype=torch.float32)
    yb = torch.tensor(batch['y_baseline'], dtype=torch.float32)
    yh = torch.tensor(batch['y_history'], dtype=torch.float32)
    yh_pt = torch.tensor(batch['y_history_perturbed'], dtype=torch.float32)
    c_xh = torch.tensor(batch['const_x_hist'], dtype=torch.float32)
    c_qc = torch.tensor(batch['const_quality_ctx'], dtype=torch.float32)
    c_fcv = torch.tensor(batch['const_future_cv'], dtype=torch.float32)
    c_yb = torch.tensor(batch['const_y_baseline'], dtype=torch.float32)

    m = _build_model(_INVERTED, base_cfg, 401, use_mamba_ref=False)
    m_patch = _build_model(_INVERTED, cfg_patch, 401, use_mamba_ref=False)
    m_hyb = _build_model(_INVERTED, cfg_hyb, 401, use_mamba_ref=False)
    m_rf = _build_model(_INVERTED, cfg_rfilm, 401, use_mamba_ref=False)
    m_pre = _build_model(_INVERTED, cfg_pre, 401, use_mamba_ref=False)
    for mod in (m, m_patch, m_hyb, m_rf, m_pre):
        mod.eval()
    with torch.no_grad():
        ym, yf = m(xh, qc, fcv, yb, yh)
        ym_h, yf_h = m(xh, qc, fcv, yb, yh_pt)
        ym_nb, _ = m(xh, qc, fcv, None, yh)
        ym_pt, _ = m(xh, qc, fcv_pt, yb, yh)
        ym_perm, _ = m(xh, qc, fcv_perm, yb, yh)
        p_ym, p_yf = m_patch(xh, qc, fcv, yb, yh)
        hyb_ym, _ = m_hyb(xh, qc, fcv, yb, yh)
        rf_ym, _ = m_rf(xh, qc, fcv, yb, yh)
        pre_out = m_pre(xh, qc, fcv, yb, yh)
        c_ym, c_yf = m(c_xh, c_qc, c_fcv, c_yb, None)

    alias_exact = bool(torch.equal(yf, ym[..., -1:]))
    hidden_inv = bool(
        float((ym - ym_h).abs().max().item()) == 0.0
        and float((yf - yf_h).abs().max().item()) == 0.0
    )
    pert_diff = float((ym - ym_pt).abs().max().item())
    cv_sens = bool(pert_diff > 1e-4)
    if not cv_sens:
        raise ValueError(f'FutureCVInvertedWorldModel 候选扰动差值过小：{pert_diff:.3e}')
    # 通道轴检验：residual_film（或 patch 模式）对通道顺序敏感，而 linear 无位置编码对称共享 cv_embed 时在置换下可能不变；
    # 用 m_rf（cv_flat 按通道顺序展平）与 m 同时核对通道轴！
    with torch.no_grad():
        rf_perm, _ = m_rf(xh, qc, fcv_perm, yb, yh)
    perm_sens = bool(float((rf_ym - rf_perm).abs().max().item()) > 1e-4)

    m_rf_frz = _build_raw_model(_INVERTED, cfg_rfilm_freeze, use_mamba_ref=False, torch_seed=401)
    frz_ok = bool(
        all(not p.requires_grad for p in m_rf_frz.cv_inject_proj.parameters())
        and not m_rf_frz.cv_inject_gamma.requires_grad
    )

    m_bwd = _build_model(_INVERTED, base_cfg, 401, use_mamba_ref=False)
    m_bwd.train()
    xh_r = xh.clone().requires_grad_(True)
    fcv_r = fcv.clone().requires_grad_(True)
    bm, _ = m_bwd(xh_r, qc, fcv_r, yb, yh)
    bm.sum().backward()
    bwd_ok = bool(
        xh_r.grad is not None and torch.isfinite(xh_r.grad).all() and float(xh_r.grad.abs().sum().item()) > 0.0
        and fcv_r.grad is not None and torch.isfinite(fcv_r.grad).all() and float(fcv_r.grad.abs().sum().item()) > 0.0
    )

    err_hlt = _expect_value_error(
        lambda: _build_raw_model(_INVERTED, {**base_cfg, 'n_hist_features': 2, 'c_out': 3}, use_mamba_ref=False),
        'hist_dim_lt_target_dim',
    )
    err_mm = _expect_value_error(
        lambda: _build_raw_model(_INVERTED, {**base_cfg, 'main_output_mode': 'residual'}, use_mamba_ref=False),
        'invalid_main_output_mode',
    )
    err_bl = _expect_value_error(
        lambda: _build_raw_model(_INVERTED, {**base_cfg, 'hybrid_direct_residual_blend': 2.0}, use_mamba_ref=False),
        'invalid_hybrid_direct_residual_blend',
    )
    err_cm = _expect_value_error(
        lambda: _build_raw_model(_INVERTED, {**base_cfg, 'cv_encoder_mode': 'bad'}, use_mamba_ref=False),
        'invalid_cv_encoder_mode',
    )
    err_ps = _expect_value_error(
        lambda: _build_raw_model(_INVERTED, {**base_cfg, 'cv_encoder_mode': 'patch', 'cv_patch_size': 3}, use_mamba_ref=False),
        'invalid_cv_patch_size',
    )
    err_im = _expect_value_error(
        lambda: _build_raw_model(_INVERTED, {**base_cfg, 'cv_injection_mode': 'bad'}, use_mamba_ref=False),
        'invalid_cv_injection_mode',
    )
    err_bs = _expect_value_error(
        lambda: m_hyb(xh, qc, fcv, torch.zeros((2, 3, 3))),
        'baseline_shape_mismatch',
    )

    contract = {
        'inputs': {
            'config': base_cfg,
            'config_patch': cfg_patch,
            'config_hybrid': cfg_hyb,
            'config_residual_film': cfg_rfilm,
            'config_residual_film_freeze': cfg_rfilm_freeze,
            'config_pretrain': cfg_pre,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            **batch,
        },
        'outputs': {
            'compute_layer': 'native_pytorch_cpu',
            'mamba_ssm_used': False,
            'cuda_fast_path_used': False,
            'backward_reachable': bwd_ok,
            'const_all_finite': bool(torch.isfinite(c_ym).all() and torch.isfinite(c_yf).all()),
            'quality_axis': 'fcao_alias_last_channel',
            'fcao_alias_exact': alias_exact,
            'pretrain_returns_single': isinstance(pre_out, torch.Tensor),
            'hidden_future_invariant': hidden_inv,
            'future_cv_sensitive': cv_sens,
            'respond_eligible': cv_sens,
            'non_responsive_rejected': True,
            'output_var_start': int(m.output_var_start),
            'linear_n_tokens': int(m.hist_dim + m.future_cv_dim * m.cv_n_patches),
            'patch_n_tokens': int(m_patch.hist_dim + m_patch.future_cv_dim * m_patch.cv_n_patches),
            'linear_y_main': ym.detach().tolist(),
            'linear_y_fcao': yf.detach().tolist(),
            'patch_y_main': p_ym.detach().tolist(),
            'patch_y_fcao': p_yf.detach().tolist(),
            'hybrid_y_main': hyb_ym.detach().tolist(),
            'no_baseline_y_main': ym_nb.detach().tolist(),
            'residual_film_y_main': rf_ym.detach().tolist(),
            'residual_film_freeze_grads_disabled': frz_ok,
            'perturbed_y_main': ym_pt.detach().tolist(),
            'future_cv_pert_max_diff': pert_diff,
            'permuted_cv_y_main': rf_perm.detach().tolist(),
            'cv_channel_perm_sensitive': perm_sens,
            'hist_lt_target_error': err_hlt,
            'invalid_main_mode_error': err_mm,
            'invalid_hybrid_blend_error': err_bl,
            'invalid_cv_encoder_mode_error': err_cm,
            'invalid_cv_patch_size_error': err_ps,
            'invalid_cv_injection_mode_error': err_im,
            'bad_baseline_shape_error': err_bs,
            'const_y_main': c_ym.detach().tolist(),
            'const_y_fcao': c_yf.detach().tolist(),
        },
    }

    cases = {'contract': contract}
    for seed in _SEEDS:
        cases[f'train_{seed}'] = _train_fcv_world(
            _INVERTED,
            cfg_hyb,
            values,
            seed,
            use_mamba_ref=False,
            compute_layer='native_pytorch_cpu',
            mamba_ssm_used=False,
            train_loss_mode='main_only_fcao_alias',
            quality_target_mode='alias_last_channel',
        )
    return cases


# ---------------------------------------------------------------------------
# 4. FutureCVPaperAlignedWorldModel
# ---------------------------------------------------------------------------


def _paper_aligned_base_cfg() -> dict:
    return {
        'n_hist_features': 5,
        'n_future_cv_features': 2,
        'n_quality_features': 3,
        'pred_len': 4,
        'c_out': 3,
        'd_model': 8,
        'n_heads': 2,
        'e_layers': 2,
        'd_state': 4,
        'd_conv': 2,
        'expand': 2,
        'num_experts': 3,
        'moe_top_k': 2,
        'dropout': 0.0,
        'history_wavelet': 'db4',
        'history_gcn_depth': 2,
        'history_gcn_alpha': 0.05,
        'main_output_mode': 'direct',
        'main_residual_scale': 0.5,
        'hybrid_direct_residual_blend': 0.25,
        'target_history_encoder_type': 'none',
        'residual_shortcut_enabled': False,
        'residual_shortcut_scale': 1.0,
        'residual_shortcut_hidden': 16,
        'residual_head_init': 'default',
        'residual_shortcut_init': 'match_residual_head',
        'world_model_mixer_safe_mode': 'auto',
        'sequence_mixer_type': 'mamba',
        'future_mixer_type': 'mamba',
        'attention_backend': 'math',
        'enable_future_cv_branch': True,
        'enable_quality_ctx': True,
        'enable_dwt_gp': True,
        'enable_mamba_in_blocks': True,
        'enable_moe': True,
        'enable_attn_res': True,
    }


def _paper_aligned_cases(values: list[float]) -> dict:
    import torch

    base_cfg = _paper_aligned_base_cfg()
    cfg_gru = {**base_cfg, 'world_model_mixer_safe_mode': 'strict_gru'}
    cfg_ffn = {**base_cfg, 'enable_mamba_in_blocks': False}
    cfg_hyb = {**base_cfg, 'main_output_mode': 'hybrid'}
    cfg_nocv = {**base_cfg, 'enable_future_cv_branch': False}
    cfg_noq = {**base_cfg, 'enable_quality_ctx': False}
    cfg_nodwt = {**base_cfg, 'enable_dwt_gp': False}
    cfg_noar = {**base_cfg, 'enable_attn_res': False}
    cfg_nomoe = {**base_cfg, 'enable_moe': False}
    cfg_th = {**base_cfg, 'target_history_encoder_type': 'gru'}
    cfg_sc = {**base_cfg, 'main_output_mode': 'hybrid', 'residual_shortcut_enabled': True}
    cfg_sc_z_match = {**cfg_sc, 'residual_head_init': 'zero', 'residual_shortcut_init': 'match_residual_head'}
    cfg_sc_z_def = {**cfg_sc, 'residual_head_init': 'zero', 'residual_shortcut_init': 'default'}
    cfg_pre = {**base_cfg, 'world_model_stage': 'process_pretrain'}

    batch = _build_contract_batch(values, 0.41)
    xh = torch.tensor(batch['x_hist'], dtype=torch.float32)
    qc = torch.tensor(batch['quality_ctx'], dtype=torch.float32)
    qc_pt = torch.tensor(batch['quality_ctx_perturbed'], dtype=torch.float32)
    fcv = torch.tensor(batch['future_cv'], dtype=torch.float32)
    fcv_pt = torch.tensor(batch['future_cv_perturbed'], dtype=torch.float32)
    yb = torch.tensor(batch['y_baseline'], dtype=torch.float32)
    yh = torch.tensor(batch['y_history'], dtype=torch.float32)
    yh_pt = torch.tensor(batch['y_history_perturbed'], dtype=torch.float32)
    c_xh = torch.tensor(batch['const_x_hist'], dtype=torch.float32)
    c_qc = torch.tensor(batch['const_quality_ctx'], dtype=torch.float32)
    c_fcv = torch.tensor(batch['const_future_cv'], dtype=torch.float32)
    c_yb = torch.tensor(batch['const_y_baseline'], dtype=torch.float32)

    m = _build_model(_PAPER_ALIGNED, base_cfg, 401, use_mamba_ref=True)
    m_gru = _build_model(_PAPER_ALIGNED, cfg_gru, 401, use_mamba_ref=True)
    m_ffn = _build_model(_PAPER_ALIGNED, cfg_ffn, 401, use_mamba_ref=True)
    m_hyb = _build_model(_PAPER_ALIGNED, cfg_hyb, 401, use_mamba_ref=True)
    m_nocv = _build_model(_PAPER_ALIGNED, cfg_nocv, 401, use_mamba_ref=True)
    m_noq = _build_model(_PAPER_ALIGNED, cfg_noq, 401, use_mamba_ref=True)
    m_nodwt = _build_model(_PAPER_ALIGNED, cfg_nodwt, 401, use_mamba_ref=True)
    m_noar = _build_model(_PAPER_ALIGNED, cfg_noar, 401, use_mamba_ref=True)
    m_nomoe = _build_model(_PAPER_ALIGNED, cfg_nomoe, 401, use_mamba_ref=True)
    m_th = _build_model(_PAPER_ALIGNED, cfg_th, 401, use_mamba_ref=True)
    m_sc = _build_model(_PAPER_ALIGNED, cfg_sc, 401, use_mamba_ref=True)
    m_pre = _build_model(_PAPER_ALIGNED, cfg_pre, 401, use_mamba_ref=True)
    for mod in (m, m_gru, m_ffn, m_hyb, m_nocv, m_noq, m_nodwt, m_noar, m_nomoe, m_th, m_sc, m_pre):
        mod.eval()

    with torch.no_grad():
        ym, yf = m(xh, qc, fcv, yb, yh)
        ym_h, yf_h = m(xh, qc, fcv, yb, yh_pt)
        ym_nb, _ = m(xh, qc, fcv, None, yh)
        ym_pt, _ = m(xh, qc, fcv_pt, yb, yh)
        gru_ym, gru_yf = m_gru(xh, qc, fcv, yb, yh)
        ffn_ym, ffn_yf = m_ffn(xh, qc, fcv, yb, yh)
        hyb_ym, _ = m_hyb(xh, qc, fcv, yb, yh)
        nocv_ym, _ = m_nocv(xh, qc, fcv, yb, yh)
        nocv_ym_pt, _ = m_nocv(xh, qc, fcv_pt, yb, yh)
        noq_ym, _ = m_noq(xh, qc, fcv, yb, yh)
        noq_ym_pt, _ = m_noq(xh, qc_pt, fcv, yb, yh)
        nodwt_ym, _ = m_nodwt(xh, qc, fcv, yb, yh)
        noar_ym, _ = m_noar(xh, qc, fcv, yb, yh)
        nomoe_ym, _ = m_nomoe(xh, qc, fcv, yb, yh)
        th_ym, _ = m_th(xh, qc, fcv, yb, yh)
        th_ym_pt, _ = m_th(xh, qc, fcv, yb, yh_pt)
        sc_ym, _ = m_sc(xh, qc, fcv, yb, yh)
        sc_delta = m_sc._last_aux['world_model_shortcut_delta_output'].clone()
        pre_out = m_pre(xh, qc, fcv, yb, yh)
        c_ym, c_yf = m(c_xh, c_qc, c_fcv, c_yb, None)

    alias_exact = bool(torch.equal(yf, ym[..., -1:]))
    hidden_inv = bool(
        float((ym - ym_h).abs().max().item()) == 0.0
        and float((yf - yf_h).abs().max().item()) == 0.0
    )
    pert_diff = float((ym - ym_pt).abs().max().item())
    cv_sens = bool(pert_diff > 1e-4)
    if not cv_sens:
        raise ValueError(f'FutureCVPaperAlignedWorldModel 候选扰动差值过小：{pert_diff:.3e}')
    nocv_inv = bool(float((nocv_ym - nocv_ym_pt).abs().max().item()) == 0.0)
    noq_inv = bool(float((noq_ym - noq_ym_pt).abs().max().item()) == 0.0)
    th_diff = float((th_ym - th_ym_pt).abs().max().item())
    th_sens = bool(th_diff > 5e-5)
    if not th_sens:
        raise ValueError(
            f'FutureCVPaperAlignedWorldModel target_history 扰动差值过小：{th_diff:.3e}'
        )

    m_sc_zm = _build_raw_model(_PAPER_ALIGNED, cfg_sc_z_match, use_mamba_ref=True, torch_seed=401).eval()
    m_sc_zd = _build_raw_model(_PAPER_ALIGNED, cfg_sc_z_def, use_mamba_ref=True, torch_seed=401).eval()
    with torch.no_grad():
        zm_ym, _ = m_sc_zm(xh, qc, fcv, yb, yh)
        zd_ym, _ = m_sc_zd(xh, qc, fcv, yb, yh)
    zm_eq_base = bool(float((zm_ym - yb).abs().max().item()) == 0.0)
    zd_diff_base = bool(float((zd_ym - yb).abs().max().item()) > 1e-4)

    m_bwd = _build_model(_PAPER_ALIGNED, base_cfg, 401, use_mamba_ref=True)
    m_bwd.train()
    xh_r = xh.clone().requires_grad_(True)
    fcv_r = fcv.clone().requires_grad_(True)
    bm, _ = m_bwd(xh_r, qc, fcv_r, yb, yh)
    bm.sum().backward()
    bwd_ok = bool(
        xh_r.grad is not None and torch.isfinite(xh_r.grad).all() and float(xh_r.grad.abs().sum().item()) > 0.0
        and fcv_r.grad is not None and torch.isfinite(fcv_r.grad).all() and float(fcv_r.grad.abs().sum().item()) > 0.0
    )

    err_mm = _expect_value_error(
        lambda: _build_raw_model(_PAPER_ALIGNED, {**base_cfg, 'main_output_mode': 'residual'}),
        'invalid_main_output_mode',
    )
    err_bl = _expect_value_error(
        lambda: _build_raw_model(_PAPER_ALIGNED, {**base_cfg, 'hybrid_direct_residual_blend': 1.2}),
        'invalid_hybrid_direct_residual_blend',
    )
    err_th = _expect_value_error(
        lambda: _build_raw_model(_PAPER_ALIGNED, {**base_cfg, 'target_history_encoder_type': 'bad'}),
        'invalid_target_history_encoder_type',
    )
    err_rhi = _expect_value_error(
        lambda: _build_raw_model(_PAPER_ALIGNED, {**base_cfg, 'residual_head_init': 'bad'}),
        'invalid_residual_head_init',
    )
    err_rsi = _expect_value_error(
        lambda: _build_raw_model(_PAPER_ALIGNED, {**base_cfg, 'residual_shortcut_init': 'bad'}),
        'invalid_residual_shortcut_init',
    )
    err_sm = _expect_value_error(
        lambda: _build_raw_model(_PAPER_ALIGNED, {**base_cfg, 'world_model_mixer_safe_mode': 'bad'}),
        'invalid_safe_mode',
    )
    err_seq = _expect_value_error(
        lambda: _build_raw_model(_PAPER_ALIGNED, {**base_cfg, 'sequence_mixer_type': 'bad'}),
        'invalid_sequence_mixer_type',
    )
    err_fut = _expect_value_error(
        lambda: _build_raw_model(_PAPER_ALIGNED, {**base_cfg, 'future_mixer_type': 'bad'}),
        'invalid_future_mixer_type',
    )
    err_ab = _expect_value_error(
        lambda: _build_raw_model(_PAPER_ALIGNED, {**base_cfg, 'attention_backend': 'bad'}),
        'invalid_attention_backend',
    )
    err_bs = _expect_value_error(
        lambda: m(xh, qc, fcv, torch.zeros((2, 3, 3))),
        'baseline_shape_mismatch',
    )

    contract = {
        'inputs': {
            'config': base_cfg,
            'config_gru': cfg_gru,
            'config_ffn': cfg_ffn,
            'config_hybrid': cfg_hyb,
            'config_no_cv_branch': cfg_nocv,
            'config_no_quality_ctx': cfg_noq,
            'config_no_dwt_gp': cfg_nodwt,
            'config_no_attn_res': cfg_noar,
            'config_no_moe': cfg_nomoe,
            'config_target_hist': cfg_th,
            'config_shortcut': cfg_sc,
            'config_shortcut_zero_match': cfg_sc_z_match,
            'config_shortcut_zero_default': cfg_sc_z_def,
            'config_pretrain': cfg_pre,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            **batch,
        },
        'outputs': {
            'compute_layer': 'mamba_ssm_cpu_ref',
            'mamba_ssm_used': True,
            'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
            'gru_compute_layer': 'native_pytorch_cpu',
            'gru_mamba_ssm_used': False,
            'cuda_fast_path_used': False,
            'backward_reachable': bwd_ok,
            'const_all_finite': bool(torch.isfinite(c_ym).all() and torch.isfinite(c_yf).all()),
            'quality_axis': 'fcao_alias_last_channel',
            'fcao_alias_exact': alias_exact,
            'pretrain_returns_single': isinstance(pre_out, torch.Tensor),
            'hidden_future_invariant': hidden_inv,
            'future_cv_sensitive': cv_sens,
            'respond_eligible': cv_sens,
            'non_responsive_rejected': True,
            'mamba_y_main': ym.detach().tolist(),
            'mamba_y_fcao': yf.detach().tolist(),
            'gru_y_main': gru_ym.detach().tolist(),
            'gru_y_fcao': gru_yf.detach().tolist(),
            'ffn_y_main': ffn_ym.detach().tolist(),
            'ffn_y_fcao': ffn_yf.detach().tolist(),
            'hybrid_y_main': hyb_ym.detach().tolist(),
            'no_baseline_y_main': ym_nb.detach().tolist(),
            'perturbed_y_main': ym_pt.detach().tolist(),
            'future_cv_pert_max_diff': pert_diff,
            'no_cv_branch_y_main': nocv_ym.detach().tolist(),
            'no_cv_branch_future_invariant': nocv_inv,
            'no_quality_ctx_y_main': noq_ym.detach().tolist(),
            'no_quality_ctx_invariant': noq_inv,
            'no_dwt_gp_y_main': nodwt_ym.detach().tolist(),
            'no_attn_res_y_main': noar_ym.detach().tolist(),
            'no_moe_y_main': nomoe_ym.detach().tolist(),
            'target_hist_y_main': th_ym.detach().tolist(),
            'target_hist_perturbed_y_main': th_ym_pt.detach().tolist(),
            'target_hist_sensitive': th_sens,
            'shortcut_y_main': sc_ym.detach().tolist(),
            'shortcut_delta_aux': sc_delta.detach().tolist(),
            'zero_head_match_shortcut_equals_baseline': zm_eq_base,
            'zero_head_default_shortcut_differs_baseline': zd_diff_base,
            'invalid_main_mode_error': err_mm,
            'invalid_hybrid_blend_error': err_bl,
            'invalid_target_hist_error': err_th,
            'invalid_residual_head_init_error': err_rhi,
            'invalid_residual_shortcut_init_error': err_rsi,
            'invalid_safe_mode_error': err_sm,
            'invalid_seq_mixer_error': err_seq,
            'invalid_future_mixer_error': err_fut,
            'invalid_attn_backend_error': err_ab,
            'bad_baseline_shape_error': err_bs,
            'const_y_main': c_ym.detach().tolist(),
            'const_y_fcao': c_yf.detach().tolist(),
        },
    }

    scan_x = _build_scan_x(values, 4, base_cfg['d_model'], 0.43)
    scan_res = _check_mamba_scan_chunk(m.blocks[0].mixer.mamba, scan_x, 2)
    scan_t = torch.tensor(scan_x, dtype=torch.float32)
    moe_res = _check_lightweight_moe(m.blocks[0].moe, scan_t, 'FutureCVPaperAlignedWorldModel.blocks[0].moe')
    with torch.no_grad():
        h_low, h_high = m.hist_dwt(xh.permute(0, 2, 1))
        dwt_shapes = [list(h_low.shape), list(h_high.shape)]
        dyn_adj = m._build_dynamic_adjacency(qc)
        ar_sources = torch.stack([scan_t, scan_t * 0.5 + 0.1], dim=0)
        ar_out = m.blocks[1].attn_res(ar_sources)
        mx_mamba = m.blocks[0].mixer(scan_t)
        mx_gru = m_gru.blocks[0].mixer(scan_t)
        mx_ffn = m_ffn.blocks[0].mixer(scan_t)
        mamba_vs_gru_diff = float((mx_mamba - mx_gru).abs().max().item())

    mixer_and_moe = {
        'inputs': {
            'config': base_cfg,
            'config_gru': cfg_gru,
            'config_ffn': cfg_ffn,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            'x': scan_x,
            'x_hist': batch['x_hist'],
            'quality_ctx': batch['quality_ctx'],
            'split_at': 2,
        },
        'outputs': {
            **scan_res,
            **moe_res,
            'dwt_shapes': dwt_shapes,
            'dynamic_adj': dyn_adj.detach().tolist(),
            'attn_res_out': ar_out.detach().tolist(),
            'mixer_mamba_out': mx_mamba.detach().tolist(),
            'mixer_gru_out': mx_gru.detach().tolist(),
            'mixer_ffn_out': mx_ffn.detach().tolist(),
            'mamba_vs_gru_diff': mamba_vs_gru_diff,
        },
    }

    cases = {'contract': contract, 'mixer_and_moe': mixer_and_moe}
    for seed in _SEEDS:
        cases[f'train_{seed}'] = _train_fcv_world(
            _PAPER_ALIGNED,
            cfg_hyb,
            values,
            seed,
            use_mamba_ref=True,
            compute_layer='mamba_ssm_cpu_ref',
            mamba_ssm_used=True,
            train_loss_mode='main_only_fcao_alias',
            quality_target_mode='alias_last_channel',
        )
    return cases


# ---------------------------------------------------------------------------
# 5. FutureCVPaperAlignedWorldModelConcatFusion
# ---------------------------------------------------------------------------


def _concat_fusion_cases(values: list[float]) -> dict:
    import torch

    base_cfg = _paper_aligned_base_cfg()
    cfg_gru = {**base_cfg, 'world_model_mixer_safe_mode': 'strict_gru'}
    cfg_hyb = {**base_cfg, 'main_output_mode': 'hybrid'}
    cfg_pre = {**base_cfg, 'world_model_stage': 'process_pretrain'}

    batch = _build_contract_batch(values, 0.51)
    xh = torch.tensor(batch['x_hist'], dtype=torch.float32)
    qc = torch.tensor(batch['quality_ctx'], dtype=torch.float32)
    fcv = torch.tensor(batch['future_cv'], dtype=torch.float32)
    fcv_pt = torch.tensor(batch['future_cv_perturbed'], dtype=torch.float32)
    yb = torch.tensor(batch['y_baseline'], dtype=torch.float32)
    yh = torch.tensor(batch['y_history'], dtype=torch.float32)
    yh_pt = torch.tensor(batch['y_history_perturbed'], dtype=torch.float32)
    c_xh = torch.tensor(batch['const_x_hist'], dtype=torch.float32)
    c_qc = torch.tensor(batch['const_quality_ctx'], dtype=torch.float32)
    c_fcv = torch.tensor(batch['const_future_cv'], dtype=torch.float32)
    c_yb = torch.tensor(batch['const_y_baseline'], dtype=torch.float32)

    m = _build_model(_CONCAT_FUSION, base_cfg, 401, use_mamba_ref=True)
    m_gru = _build_model(_CONCAT_FUSION, cfg_gru, 401, use_mamba_ref=True)
    m_hyb = _build_model(_CONCAT_FUSION, cfg_hyb, 401, use_mamba_ref=True)
    m_pre = _build_model(_CONCAT_FUSION, cfg_pre, 401, use_mamba_ref=True)
    for mod in (m, m_gru, m_hyb, m_pre):
        mod.eval()

    has_fusion_attn = hasattr(m, 'fusion_attn')
    removed_from_sd = not any(k.startswith('fusion_attn.') for k in m.state_dict())
    has_concat_proj = hasattr(m, 'fusion_concat_proj')

    with torch.no_grad():
        adj = m._build_dynamic_adjacency(qc)
        z_hist = m._encode_history(xh, adj)
        z_cv = m._encode_future_cv(fcv)
        fused = m._fuse(z_cv, z_hist)
        expected_fused = m.fusion_ln(
            z_cv + m.fusion_concat_proj(
                torch.cat([z_cv, z_hist.mean(dim=1, keepdim=True).expand(-1, z_cv.shape[1], -1)], dim=-1)
            )
        )
        stepwise_exact = bool(float((fused - expected_fused).abs().max().item()) == 0.0)

        ym, yf = m(xh, qc, fcv, yb, yh)
        ym_h, yf_h = m(xh, qc, fcv, yb, yh_pt)
        ym_nb, _ = m(xh, qc, fcv, None, yh)
        ym_pt, _ = m(xh, qc, fcv_pt, yb, yh)
        gru_ym, gru_yf = m_gru(xh, qc, fcv, yb, yh)
        hyb_ym, _ = m_hyb(xh, qc, fcv, yb, yh)
        pre_out = m_pre(xh, qc, fcv, yb, yh)
        c_ym, c_yf = m(c_xh, c_qc, c_fcv, c_yb, None)

    alias_exact = bool(torch.equal(yf, ym[..., -1:]))
    hidden_inv = bool(
        float((ym - ym_h).abs().max().item()) == 0.0
        and float((yf - yf_h).abs().max().item()) == 0.0
    )
    pert_diff = float((ym - ym_pt).abs().max().item())
    cv_sens = bool(pert_diff > 1e-4)
    if not cv_sens:
        raise ValueError(f'FutureCVPaperAlignedWorldModelConcatFusion 候选扰动差值过小：{pert_diff:.3e}')

    m_bwd = _build_model(_CONCAT_FUSION, base_cfg, 401, use_mamba_ref=True)
    m_bwd.train()
    xh_r = xh.clone().requires_grad_(True)
    fcv_r = fcv.clone().requires_grad_(True)
    bm, _ = m_bwd(xh_r, qc, fcv_r, yb, yh)
    bm.sum().backward()
    bwd_ok = bool(
        xh_r.grad is not None and torch.isfinite(xh_r.grad).all() and float(xh_r.grad.abs().sum().item()) > 0.0
        and fcv_r.grad is not None and torch.isfinite(fcv_r.grad).all() and float(fcv_r.grad.abs().sum().item()) > 0.0
    )

    contract = {
        'inputs': {
            'config': base_cfg,
            'config_gru': cfg_gru,
            'config_hybrid': cfg_hyb,
            'config_pretrain': cfg_pre,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            **batch,
        },
        'outputs': {
            'compute_layer': 'mamba_ssm_cpu_ref',
            'mamba_ssm_used': True,
            'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
            'gru_compute_layer': 'native_pytorch_cpu',
            'gru_mamba_ssm_used': False,
            'cuda_fast_path_used': False,
            'backward_reachable': bwd_ok,
            'const_all_finite': bool(torch.isfinite(c_ym).all() and torch.isfinite(c_yf).all()),
            'quality_axis': 'fcao_alias_last_channel',
            'fcao_alias_exact': alias_exact,
            'pretrain_returns_single': isinstance(pre_out, torch.Tensor),
            'hidden_future_invariant': hidden_inv,
            'future_cv_sensitive': cv_sens,
            'respond_eligible': cv_sens,
            'non_responsive_rejected': True,
            'has_fusion_attn': has_fusion_attn,
            'fusion_attn_removed_from_state_dict': removed_from_sd,
            'has_fusion_concat_proj': has_concat_proj,
            'stepwise_concat_fuse_exact': stepwise_exact,
            'fused_repr': fused.detach().tolist(),
            'mamba_y_main': ym.detach().tolist(),
            'mamba_y_fcao': yf.detach().tolist(),
            'gru_y_main': gru_ym.detach().tolist(),
            'gru_y_fcao': gru_yf.detach().tolist(),
            'hybrid_y_main': hyb_ym.detach().tolist(),
            'no_baseline_y_main': ym_nb.detach().tolist(),
            'perturbed_y_main': ym_pt.detach().tolist(),
            'future_cv_pert_max_diff': pert_diff,
            'const_y_main': c_ym.detach().tolist(),
            'const_y_fcao': c_yf.detach().tolist(),
        },
    }

    cases = {'contract': contract}
    for seed in _SEEDS:
        cases[f'train_{seed}'] = _train_fcv_world(
            _CONCAT_FUSION,
            cfg_hyb,
            values,
            seed,
            use_mamba_ref=True,
            compute_layer='mamba_ssm_cpu_ref',
            mamba_ssm_used=True,
            train_loss_mode='main_only_fcao_alias',
            quality_target_mode='alias_last_channel',
        )
    return cases


# ---------------------------------------------------------------------------
# 6. FutureCVPaperAlignedWorldModelOracleZeroed（负对照，禁止开放 Respond）
# ---------------------------------------------------------------------------


def _oracle_zeroed_cases(values: list[float]) -> dict:
    import torch

    base_cfg = _paper_aligned_base_cfg()
    cfg_gru = {**base_cfg, 'world_model_mixer_safe_mode': 'strict_gru'}
    cfg_hyb = {**base_cfg, 'main_output_mode': 'hybrid'}
    cfg_sc = {**base_cfg, 'residual_shortcut_enabled': True}
    cfg_pre = {**base_cfg, 'world_model_stage': 'process_pretrain'}

    batch = _build_contract_batch(values, 0.61)
    xh = torch.tensor(batch['x_hist'], dtype=torch.float32)
    qc = torch.tensor(batch['quality_ctx'], dtype=torch.float32)
    fcv = torch.tensor(batch['future_cv'], dtype=torch.float32)
    fcv_pt = torch.tensor(batch['future_cv_perturbed'], dtype=torch.float32)
    yb = torch.tensor(batch['y_baseline'], dtype=torch.float32)
    yh = torch.tensor(batch['y_history'], dtype=torch.float32)
    yh_pt = torch.tensor(batch['y_history_perturbed'], dtype=torch.float32)
    c_xh = torch.tensor(batch['const_x_hist'], dtype=torch.float32)
    c_qc = torch.tensor(batch['const_quality_ctx'], dtype=torch.float32)
    c_fcv = torch.tensor(batch['const_future_cv'], dtype=torch.float32)
    c_yb = torch.tensor(batch['const_y_baseline'], dtype=torch.float32)

    last_cv = xh[:, -1:, :2].expand(-1, fcv.shape[1], -1).contiguous()
    last_cv_nonzero = bool(float(last_cv.abs().min().item()) > 0.05)

    m = _build_model(_ORACLE_ZEROED, base_cfg, 401, use_mamba_ref=True)
    m_parent = _build_model(_PAPER_ALIGNED, base_cfg, 401, use_mamba_ref=True)
    m_gru = _build_model(_ORACLE_ZEROED, cfg_gru, 401, use_mamba_ref=True)
    m_hyb = _build_model(_ORACLE_ZEROED, cfg_hyb, 401, use_mamba_ref=True)
    m_sc = _build_model(_ORACLE_ZEROED, cfg_sc, 401, use_mamba_ref=True)
    m_parent_sc = _build_model(_PAPER_ALIGNED, cfg_sc, 401, use_mamba_ref=True)
    m_pre = _build_model(_ORACLE_ZEROED, cfg_pre, 401, use_mamba_ref=True)
    for mod in (m, m_parent, m_gru, m_hyb, m_sc, m_parent_sc, m_pre):
        mod.eval()

    with torch.no_grad():
        ym, yf = m(xh, qc, fcv, yb, yh)
        ym_h, yf_h = m(xh, qc, fcv, yb, yh_pt)
        ym_nb, _ = m(xh, qc, fcv, None, yh)
        ym_pt, _ = m(xh, qc, fcv_pt, yb, yh)
        parent_last_ym, parent_last_yf = m_parent(xh, qc, last_cv, yb, yh)
        # 在 residual_shortcut_enabled=True 下核实：OracleZeroed 传入的是非零历史末行扩展，
        # 与父模型传入 last_cv 完全一致，且与父模型传入全零 future_cv 明显不同！
        sc_oz_ym, _ = m_sc(xh, qc, fcv, yb, yh)
        sc_parent_last_ym, _ = m_parent_sc(xh, qc, last_cv, yb, yh)
        sc_parent_zeros_ym, _ = m_parent_sc(xh, qc, torch.zeros_like(fcv), yb, yh)
        gru_ym, gru_yf = m_gru(xh, qc, fcv, yb, yh)
        hyb_ym, _ = m_hyb(xh, qc, fcv, yb, yh)
        pre_out = m_pre(xh, qc, fcv, yb, yh)
        c_ym, c_yf = m(c_xh, c_qc, c_fcv, c_yb, None)

    alias_exact = bool(torch.equal(yf, ym[..., -1:]))
    hidden_inv = bool(
        float((ym - ym_h).abs().max().item()) == 0.0
        and float((yf - yf_h).abs().max().item()) == 0.0
    )
    pert_diff = float((ym - ym_pt).abs().max().item())
    cv_sens = bool(pert_diff > 1e-6)
    matches_parent_last = bool(
        float((ym - parent_last_ym).abs().max().item()) == 0.0
        and float((yf - parent_last_yf).abs().max().item()) == 0.0
    )
    sc_matches_last = bool(float((sc_oz_ym - sc_parent_last_ym).abs().max().item()) == 0.0)
    sc_vs_zeros_diff = float((sc_oz_ym - sc_parent_zeros_ym).abs().max().item())
    sc_differs_zeros = bool(sc_vs_zeros_diff > 1e-4)

    # 反向可达：对 x_hist / quality_ctx 有梯度，对 future_cv 无梯度（grad is None）
    m_bwd = _build_model(_ORACLE_ZEROED, base_cfg, 401, use_mamba_ref=True)
    m_bwd.train()
    xh_r = xh.clone().requires_grad_(True)
    qc_r = qc.clone().requires_grad_(True)
    fcv_r = fcv.clone().requires_grad_(True)
    bm, _ = m_bwd(xh_r, qc_r, fcv_r, yb, yh)
    bm.sum().backward()
    fcv_grad_none = fcv_r.grad is None
    bwd_ok = bool(
        xh_r.grad is not None and torch.isfinite(xh_r.grad).all() and float(xh_r.grad.abs().sum().item()) > 0.0
        and qc_r.grad is not None and torch.isfinite(qc_r.grad).all() and float(qc_r.grad.abs().sum().item()) > 0.0
    )

    contract = {
        'inputs': {
            'config': base_cfg,
            'config_gru': cfg_gru,
            'config_hybrid': cfg_hyb,
            'config_shortcut': cfg_sc,
            'config_pretrain': cfg_pre,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            **batch,
        },
        'outputs': {
            'compute_layer': 'mamba_ssm_cpu_ref',
            'mamba_ssm_used': True,
            'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
            'gru_compute_layer': 'native_pytorch_cpu',
            'gru_mamba_ssm_used': False,
            'cuda_fast_path_used': False,
            'backward_reachable': bwd_ok,
            'const_all_finite': bool(torch.isfinite(c_ym).all() and torch.isfinite(c_yf).all()),
            'quality_axis': 'fcao_alias_last_channel',
            'fcao_alias_exact': alias_exact,
            'pretrain_returns_single': isinstance(pre_out, torch.Tensor),
            'hidden_future_invariant': hidden_inv,
            'last_cv_nonzero': last_cv_nonzero,
            'matches_parent_with_last_cv': matches_parent_last,
            'shortcut_matches_parent_with_last_cv': sc_matches_last,
            'shortcut_differs_from_all_zeros_cv': sc_differs_zeros,
            'shortcut_vs_all_zeros_diff': sc_vs_zeros_diff,
            'future_cv_grad_is_none': fcv_grad_none,
            'future_cv_sensitive': cv_sens,
            # 负对照：单改候选主预测不变，禁止开放 Respond！
            'respond_eligible': False,
            'non_responsive_rejected': True,
            'mamba_y_main': ym.detach().tolist(),
            'mamba_y_fcao': yf.detach().tolist(),
            'gru_y_main': gru_ym.detach().tolist(),
            'gru_y_fcao': gru_yf.detach().tolist(),
            'hybrid_y_main': hyb_ym.detach().tolist(),
            'no_baseline_y_main': ym_nb.detach().tolist(),
            'perturbed_y_main': ym_pt.detach().tolist(),
            'future_cv_pert_max_diff': pert_diff,
            'const_y_main': c_ym.detach().tolist(),
            'const_y_fcao': c_yf.detach().tolist(),
        },
    }

    cases = {'contract': contract}
    for seed in _SEEDS:
        cases[f'train_{seed}'] = _train_fcv_world(
            _ORACLE_ZEROED,
            cfg_hyb,
            values,
            seed,
            use_mamba_ref=True,
            compute_layer='mamba_ssm_cpu_ref',
            mamba_ssm_used=True,
            train_loss_mode='main_only_fcao_alias',
            quality_target_mode='alias_last_channel',
        )
    return cases


# ---------------------------------------------------------------------------
# 7. FutureCVMambaCrossAttnOnly（方案 A）
# ---------------------------------------------------------------------------


def _mamba_cross_attn_only_cases(values: list[float]) -> dict:
    import torch

    base_cfg = {
        **_paper_aligned_base_cfg(),
        'world_model_stage': 'joint',
        # 故意传入 enable_moe=True, enable_attn_res=True, enable_mamba_in_blocks=False，
        # 核验 _override_flags 强制将其覆写为 (False, False, True)
        'enable_moe': True,
        'enable_attn_res': True,
        'enable_mamba_in_blocks': False,
    }
    cfg_gru = {**base_cfg, 'world_model_mixer_safe_mode': 'strict_gru'}
    cfg_pre = {**base_cfg, 'world_model_stage': 'process_pretrain'}
    cfg_hyb = {**base_cfg, 'main_output_mode': 'hybrid'}

    batch = _build_contract_batch(values, 0.71)
    xh = torch.tensor(batch['x_hist'], dtype=torch.float32)
    qc = torch.tensor(batch['quality_ctx'], dtype=torch.float32)
    fcv = torch.tensor(batch['future_cv'], dtype=torch.float32)
    fcv_pt = torch.tensor(batch['future_cv_perturbed'], dtype=torch.float32)
    yb = torch.tensor(batch['y_baseline'], dtype=torch.float32)
    yh = torch.tensor(batch['y_history'], dtype=torch.float32)
    yh_pt = torch.tensor(batch['y_history_perturbed'], dtype=torch.float32)
    c_xh = torch.tensor(batch['const_x_hist'], dtype=torch.float32)
    c_qc = torch.tensor(batch['const_quality_ctx'], dtype=torch.float32)
    c_fcv = torch.tensor(batch['const_future_cv'], dtype=torch.float32)
    c_yb = torch.tensor(batch['const_y_baseline'], dtype=torch.float32)

    m = _build_model(_MAMBA_CROSS_ONLY, base_cfg, 401, use_mamba_ref=True)
    m_gru = _build_model(_MAMBA_CROSS_ONLY, cfg_gru, 401, use_mamba_ref=True)
    m_hyb = _build_model(_MAMBA_CROSS_ONLY, cfg_hyb, 401, use_mamba_ref=True)
    m_pre = _build_model(_MAMBA_CROSS_ONLY, cfg_pre, 401, use_mamba_ref=True)
    # 共享 inner 权重以便核对 process_pretrain 单输出与 joint 主输出严格一致
    shared_inner = {k: v.clone() for k, v in m.state_dict().items() if not k.startswith('quality_head.')}
    m_pre.load_state_dict(shared_inner, strict=True)
    for mod in (m, m_gru, m_hyb, m_pre):
        mod.eval()

    with torch.no_grad():
        ym, yf = m(xh, qc, fcv, yb, yh)
        ym_h, yf_h = m(xh, qc, fcv, yb, yh_pt)
        ym_nb, _ = m(xh, qc, fcv, None, yh)
        ym_pt, _ = m(xh, qc, fcv_pt, yb, yh)
        gru_ym, gru_yf = m_gru(xh, qc, fcv, yb, yh)
        hyb_ym, _ = m_hyb(xh, qc, fcv, yb, yh)
        pre_out = m_pre(xh, qc, fcv, yb, yh)
        c_ym, c_yf = m(c_xh, c_qc, c_fcv, c_yb, None)

    hidden_inv = bool(
        float((ym - ym_h).abs().max().item()) == 0.0
        and float((yf - yf_h).abs().max().item()) == 0.0
    )
    pert_diff = float((ym - ym_pt).abs().max().item())
    cv_sens = bool(pert_diff > 1e-4)
    if not cv_sens:
        raise ValueError(f'FutureCVMambaCrossAttnOnly 候选扰动差值过小：{pert_diff:.3e}')
    pre_single = isinstance(pre_out, torch.Tensor)
    pre_has_qh = m_pre.quality_head is not None
    pre_matches_joint = bool(pre_single and float((pre_out - ym).abs().max().item()) == 0.0)

    # IndependentQualityHead 原始零初始化 & 非别名核验
    m_raw = _build_raw_model(_MAMBA_CROSS_ONLY, base_cfg, use_mamba_ref=True, torch_seed=401).eval()
    with torch.no_grad():
        raw_ym, raw_yf = m_raw(xh, qc, fcv, yb, yh)
    q_zero_ok = bool(float(raw_yf.abs().max().item()) == 0.0)
    q_not_alias = bool(not torch.equal(raw_yf, raw_ym[..., -1:]))

    # 质量头梯度断链（y_main.detach()）
    m_qgrad = _build_model(_MAMBA_CROSS_ONLY, base_cfg, 401, use_mamba_ref=True)
    m_qgrad.train()
    m_qgrad.zero_grad(set_to_none=True)
    _, q_b = m_qgrad(xh, qc, fcv, yb, yh)
    torch.nn.functional.mse_loss(q_b, torch.ones_like(q_b)).backward()
    q_grad_main_zero = all(
        p.grad is None or float(p.grad.abs().sum().item()) == 0.0
        for p in m_qgrad.inner.parameters()
    ) and any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in m_qgrad.quality_head.parameters()
    )

    # legacy 全缺 quality_head 可加载 vs 半缺报错
    m_leg = _build_model(_MAMBA_CROSS_ONLY, base_cfg, 401, use_mamba_ref=True)
    m_leg.load_state_dict(shared_inner, strict=True)
    part_state = dict(shared_inner)
    part_state['quality_head.network.0.weight'] = m.state_dict()['quality_head.network.0.weight'].clone()
    try:
        m_leg.load_state_dict(part_state, strict=True)
        raise AssertionError('quality_head 半缺未被拦截')
    except RuntimeError:
        part_err = 'partial_legacy_quality_head'

    # 反向可达
    m_bwd = _build_model(_MAMBA_CROSS_ONLY, base_cfg, 401, use_mamba_ref=True)
    m_bwd.train()
    xh_r = xh.clone().requires_grad_(True)
    fcv_r = fcv.clone().requires_grad_(True)
    bm, bq = m_bwd(xh_r, qc, fcv_r, yb, yh)
    (bm.sum() + bq.sum()).backward()
    bwd_ok = bool(
        xh_r.grad is not None and torch.isfinite(xh_r.grad).all() and float(xh_r.grad.abs().sum().item()) > 0.0
        and fcv_r.grad is not None and torch.isfinite(fcv_r.grad).all() and float(fcv_r.grad.abs().sum().item()) > 0.0
    )

    # 核验被禁用分支（moe / attn_res）梯度为 None，而 moe_replacement / cross_attn 梯度非零
    bypassed_moe_none = all(
        p.grad is None
        for k, p in m_bwd.inner.named_parameters()
        if '.moe.' in k
    )
    bypassed_ar_none = all(
        p.grad is None
        for k, p in m_bwd.inner.named_parameters()
        if '.attn_res.' in k
    )
    moe_rep_nz = any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for k, p in m_bwd.inner.named_parameters()
        if '.moe_replacement.' in k
    )
    cross_attn_nz = any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for k, p in m_bwd.inner.named_parameters()
        if '.cross_attn.' in k or 'fusion_attn.' in k
    )

    contract = {
        'inputs': {
            'config': base_cfg,
            'config_gru': cfg_gru,
            'config_pretrain': cfg_pre,
            'config_hybrid': cfg_hyb,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            **batch,
        },
        'outputs': {
            'compute_layer': 'mamba_ssm_cpu_ref',
            'mamba_ssm_used': True,
            'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
            'gru_compute_layer': 'native_pytorch_cpu',
            'gru_mamba_ssm_used': False,
            'cuda_fast_path_used': False,
            'backward_reachable': bwd_ok,
            'const_all_finite': bool(torch.isfinite(c_ym).all() and torch.isfinite(c_yf).all()),
            'quality_axis': 'independent_absolute_scaled',
            'pretrain_returns_single': pre_single,
            'pretrain_has_quality_head': pre_has_qh,
            'pretrain_matches_joint_main': pre_matches_joint,
            'hidden_future_invariant': hidden_inv,
            'future_cv_sensitive': cv_sens,
            'respond_eligible': cv_sens,
            'non_responsive_rejected': True,
            'inner_enable_moe': bool(m.inner.enable_moe),
            'inner_enable_attn_res': bool(m.inner.enable_attn_res),
            'inner_enable_mamba_in_blocks': bool(m.inner.enable_mamba_in_blocks),
            'joint_y_main': ym.detach().tolist(),
            'joint_y_fcao': yf.detach().tolist(),
            'gru_y_main': gru_ym.detach().tolist(),
            'gru_y_fcao': gru_yf.detach().tolist(),
            'pretrain_y_main': pre_out.detach().tolist(),
            'hybrid_y_main': hyb_ym.detach().tolist(),
            'no_baseline_y_main': ym_nb.detach().tolist(),
            'perturbed_y_main': ym_pt.detach().tolist(),
            'future_cv_pert_max_diff': pert_diff,
            'quality_head_zero_init': q_zero_ok,
            'quality_not_alias_of_main': q_not_alias,
            'quality_grad_to_main_zero': q_grad_main_zero,
            'legacy_full_missing_ok': True,
            'legacy_partial_missing_error': part_err,
            'const_y_main': c_ym.detach().tolist(),
            'const_y_fcao': c_yf.detach().tolist(),
        },
    }

    scan_x = _build_scan_x(values, 4, base_cfg['d_model'], 0.73)
    scan_res = _check_mamba_scan_chunk(m.inner.blocks[0].mixer.mamba, scan_x, 2)
    scan_t = torch.tensor(scan_x, dtype=torch.float32)
    with torch.no_grad():
        mx_mamba = m.inner.blocks[0].mixer(scan_t)
        mx_gru = m_gru.inner.blocks[0].mixer(scan_t)
        mamba_vs_gru_diff = float((mx_mamba - mx_gru).abs().max().item())

    mixer_and_ablation = {
        'inputs': {
            'config': base_cfg,
            'config_gru': cfg_gru,
            'init_seed': 401,
            'init_spec': INIT_SPEC,
            'x': scan_x,
            'split_at': 2,
        },
        'outputs': {
            **scan_res,
            'bypassed_moe_grad_all_none': bypassed_moe_none,
            'bypassed_attn_res_grad_all_none': bypassed_ar_none,
            'moe_replacement_grad_nonzero': moe_rep_nz,
            'cross_attn_grad_nonzero': cross_attn_nz,
            'mixer_mamba_out': mx_mamba.detach().tolist(),
            'mixer_gru_out': mx_gru.detach().tolist(),
            'mamba_vs_gru_diff': mamba_vs_gru_diff,
        },
    }

    cases = {'contract': contract, 'mixer_and_ablation': mixer_and_ablation}
    for seed in _SEEDS:
        cases[f'train_{seed}'] = _train_fcv_world(
            _MAMBA_CROSS_ONLY,
            cfg_hyb,
            values,
            seed,
            use_mamba_ref=True,
            compute_layer='mamba_ssm_cpu_ref',
            mamba_ssm_used=True,
            train_loss_mode='main_plus_quality',
            quality_target_mode='scaled_shift',
        )
    return cases


def legacy_checkpoint(name: str, inputs: dict) -> bytes:
    """导出与 train_401 初始权重严格一致的合成 .pth（用于离线无 Python 转换测试）。"""
    use_mamba = name not in (_DIRECT_FUSION, _INVERTED)
    model = _build_model(name, inputs['config'], int(inputs['init_seed']), use_mamba_ref=use_mamba)
    return _checkpoint_bytes(model)


def generate(values: list[float]) -> dict:
    """为 #26 的 7 个 FutureCV 条件世界模型生成 31 分支纯 CPU 参考。"""
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return {
        _COND_MAMBA_MOE: _cond_mamba_moe_cases(values),
        _DIRECT_FUSION: _direct_fusion_cases(values),
        _INVERTED: _inverted_cases(values),
        _MAMBA_CROSS_ONLY: _mamba_cross_attn_only_cases(values),
        _PAPER_ALIGNED: _paper_aligned_cases(values),
        _CONCAT_FUSION: _concat_fusion_cases(values),
        _ORACLE_ZEROED: _oracle_zeroed_cases(values),
    }
