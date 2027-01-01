"""4.0.1 Mamba-1 时序预测与软测量模型（#22，方案 A）的纯 CPU 参考采集。"""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
from io import BytesIO
import math
from statistics import fmean, pstdev
from types import SimpleNamespace

PINNED_MAMBA_SSM_REV = '9beb79e76dcb109d99e82ffe9a7e3d89af17740c'

_MAMBA = 'time_series:forecasting:Mamba'
_MAMBA_SIMPLE = 'time_series:forecasting:MambaSimple'
_MAMBA_SOFT = 'time_series:soft_sensor:MambaSoftSensor'
_POWER_MAMBA = 'time_series:forecasting:PowerMamba'
_ITRANSFORMER_MAMBA_MOE = 'time_series:forecasting:iTransformer_Mamba_MOE'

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

_COMMON_CONTRACT = {
    'pinned_mamba_ssm_rev': 'exact',
    'compute_layer': 'exact',
    'cuda_fast_path_used': 'exact',
    'backward_reachable': 'exact',
    'const_output': 'tensor',
    'const_all_finite': 'exact',
    'permuted_output': 'tensor',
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

OUTPUTS = {
    _MAMBA: {
        **_COMMON_CONTRACT,
        **_COMMON_SCAN,
        **_TRAIN_OUTPUTS,
        'output_no_mark': 'tensor',
        'output_with_mark': 'tensor',
        'short_term_output': 'tensor',
        'mean_enc': 'tensor',
        'std_enc': 'tensor',
        'step_out': 'tensor',
        'step_conv_state': 'tensor',
        'step_ssm_state': 'tensor',
        'unsupported_task_errors': 'exact',
    },
    _MAMBA_SIMPLE: {
        **_COMMON_CONTRACT,
        **_COMMON_SCAN,
        **_TRAIN_OUTPUTS,
        'output_no_mark': 'tensor',
        'output_with_mark': 'tensor',
        'short_term_output': 'tensor',
        'mean_enc': 'tensor',
        'std_enc': 'tensor',
        'step_states': 'tensor',
        'skip_term': 'tensor',
        'scan_out_ref': 'tensor',
        'scan_out_native': 'tensor',
        'scan_grad_u': 'gradient',
        'scan_grad_delta': 'gradient',
        'scan_grad_a_log': 'gradient',
        'scan_grad_b': 'gradient',
        'scan_grad_c': 'gradient',
        'scan_grad_d': 'gradient',
        'one_step_updated_l2': 'tensor',
        'unsupported_task_errors': 'exact',
    },
    _MAMBA_SOFT: {
        **_COMMON_CONTRACT,
        **_COMMON_SCAN,
        **_TRAIN_OUTPUTS,
        'output_no_mask': 'tensor',
        'output_with_mask': 'tensor',
        'layer_outputs': 'tensor',
        'final_norm_out': 'tensor',
        'pooled_out': 'tensor',
        'alt_config_output': 'tensor',
        'invalid_mask_error': 'exact',
    },
    _POWER_MAMBA: {
        **_COMMON_CONTRACT,
        **_COMMON_SCAN,
        **_TRAIN_OUTPUTS,
        'output_std': 'tensor',
        'output_include_pred': 'tensor',
        'revin_norm_out': 'tensor',
        'seasonal_init': 'tensor',
        'trend_init': 'tensor',
        'x_e': 'tensor',
        'x_m': 'tensor',
        'x_im': 'tensor',
        'revin_no_affine_output': 'tensor',
        'revin_subtract_last_output': 'tensor',
        'mamba2_whole_out': 'tensor',
        'mamba2_chunked_out': 'tensor',
        'mamba2_whole_conv_state': 'tensor',
        'mamba2_chunked_conv_state': 'tensor',
        'mamba2_whole_ssm_state': 'tensor',
        'mamba2_chunked_ssm_state': 'tensor',
        'mamba2_whole_input_grad': 'gradient',
        'mamba2_chunked_input_grad': 'gradient',
        'mamba2_whole_param_grad_l2': 'gradient',
        'mamba2_chunked_param_grad_l2': 'gradient',
    },
    _ITRANSFORMER_MAMBA_MOE: {
        **_COMMON_CONTRACT,
        **_COMMON_SCAN,
        **{k: v for k, v in _TRAIN_OUTPUTS.items() if k != 'input_gradient'},
        'input_backward': 'exact',
        'no_norm_input_gradient': 'gradient',
        'output_no_mark': 'tensor',
        'output_with_mark': 'tensor',
        'output_no_norm': 'tensor',
        'output_dim_var': 'tensor',
        'emb_out': 'tensor',
        'enc_out': 'tensor',
        'moe_out': 'tensor',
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
    },
}

TASKS = {
    _MAMBA: {
        'contract': 'long_term_forecast',
        'scan_and_chunk': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _MAMBA_SIMPLE: {
        'contract': 'long_term_forecast',
        'scan_and_chunk': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _MAMBA_SOFT: {
        'contract': 'soft_sensor',
        'scan_and_chunk': 'soft_sensor',
        **{f'train_{s}': 'soft_sensor' for s in _SEEDS},
    },
    _POWER_MAMBA: {
        'contract': 'long_term_forecast',
        'scan_and_chunk': 'long_term_forecast',
        **{f'train_{s}': 'long_term_forecast' for s in _SEEDS},
    },
    _ITRANSFORMER_MAMBA_MOE: {
        'contract': 'long_term_forecast',
        'scan_and_moe': 'long_term_forecast',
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
    if key.endswith('A_log'):
        return INIT_SPEC['a_log_center'], INIT_SPEC['a_log_scale']
    if key.endswith('.D') or key == 'D':
        return INIT_SPEC['d_skip_center'], INIT_SPEC['d_skip_scale']
    if key.endswith('dt_proj.bias'):
        return INIT_SPEC['dt_bias_center'], INIT_SPEC['dt_bias_scale']
    if (key.endswith('affine_weight') or key.endswith('.gamma') or key.endswith('.mult_bias')
            or ('norm' in key and key.endswith('.weight'))):
        return INIT_SPEC['norm_weight_center'], INIT_SPEC['norm_weight_scale']
    if key.endswith('affine_bias') or ('norm' in key and key.endswith('.bias')):
        return INIT_SPEC['norm_bias_center'], INIT_SPEC['norm_bias_scale']
    if ndim == 1:
        return INIT_SPEC['bias_center'], INIT_SPEC['bias_scale']
    return INIT_SPEC['weight_center'], INIT_SPEC['weight_scale']


def _init_model_deterministic(model, seed: int) -> None:
    """按 data_ptr 去重初始化全部可训练参数，不覆写位置编码等非训练缓冲区。"""
    import torch

    seen: set[int] = set()
    with torch.no_grad():
        for key, param in model.named_parameters():
            ptr = param.data_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            shape = tuple(param.shape)
            center, scale = _param_center_scale(key, param.ndim)
            arr = _gen_f32_array(seed, key, shape, center, scale)
            param.copy_(torch.from_numpy(arr))


def _unique_named_tensors(model) -> list[tuple[str, object]]:
    """按字典序返回去重（data_ptr）后的可训练参数与静态缓冲区（含 pe）。"""
    seen: set[int] = set()
    out = []
    for key, tensor in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        ptr = tensor.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        out.append((key, tensor))
    for key, buf in sorted(model.named_buffers(), key=lambda kv: kv[0]):
        if key.endswith('.pe') or key == 'pe':
            ptr = buf.data_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            out.append((key, buf))
    return out


def _weights_sha256(model) -> str:
    import numpy as np

    h = hashlib.sha256()
    for key, tensor in _unique_named_tensors(model):
        h.update(f'{key}\0'.encode('utf-8'))
        arr = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype='<f4')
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
        if param.grad is None:
            out[key] = 0.0
        else:
            out[key] = float(param.grad.detach().double().norm().item())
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
        _MAMBA: ('mamba.A_log', 'mamba.D', 'mamba.dt_proj.bias', 'out_layer.weight'),
        _MAMBA_SIMPLE: ('layers.0.mixer.A_log', 'layers.0.mixer.D', 'layers.0.mixer.dt_proj.bias', 'out_layer.weight'),
        _MAMBA_SOFT: ('mamba_layers.0.A_log', 'mamba_layers.0.D', 'mamba_layers.0.dt_proj.bias', 'output_layer.weight'),
        _POWER_MAMBA: ('revin_layer.affine_weight', 'mamba1.A_log', 'mamba2.D', 'lin3.weight'),
        _ITRANSFORMER_MAMBA_MOE: (
            'enc_embedding.mamba_embedding.A_log',
            'moe.gate.to_gates.weight',
            'projector.weight',
            'projector.bias',
        ),
    }[name]
    params = dict(model.named_parameters())
    return {k: params[k].detach().cpu().tolist() for k in want}


def _assert_finite(label: str, tensor) -> None:
    import torch

    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f'{label} 出现非有限数值')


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


def _make_time_marks(batch: int, seq_len: int, width: int, seed_offset: float) -> list[list[list[float]]]:
    out = []
    for b in range(batch):
        seq = []
        for t in range(seq_len):
            seq.append([
                float(0.5 * math.sin(0.23 * (t + 1) + 0.37 * (b + 1) + 0.41 * k + seed_offset))
                for k in range(width)
            ])
        out.append(seq)
    return out


def _build_windows_from_series(series: list[float], seq_len: int, pred_len: int, channels: int, seed_offset: float):
    mc = _multichannel(series, channels, seed_offset)
    xs, ys = [], []
    limit = len(mc) - seq_len - pred_len + 1
    for i in range(limit):
        xs.append(mc[i : i + seq_len])
        ys.append(mc[i + seq_len : i + seq_len + pred_len])
    return xs, ys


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


def _assert_no_topk_ties(gate, x, probs_tensor) -> None:
    """确认 MoE 门控 top-2 候选之间不存在可导致 f32 翻转的近零并列。"""
    import torch

    with torch.no_grad():
        logits = gate.to_gates(x)
        raw_gates = logits.softmax(dim=-1)
        if probs_tensor is not None:
            raw_gates_1 = raw_gates * probs_tensor[0].unsqueeze(-1)
        else:
            raw_gates_1 = raw_gates
        top_vals, _ = raw_gates_1.topk(min(3, raw_gates_1.shape[-1]), dim=-1)
        for col in range(top_vals.shape[-1] - 1):
            gap = float((top_vals[..., col] - top_vals[..., col + 1]).min().item())
            if gap < 1e-6:
                raise ValueError(f'MoE 门控出现近零并列（gap={gap:.3e}）')


def _build_model(name: str, config: dict, seed: int):
    from mamba_ref import install_mamba_ssm_cpu_ref

    cfg = SimpleNamespace(**config)
    with install_mamba_ssm_cpu_ref():
        if name == _MAMBA:
            from industrytslib.models.time_series.forecasting.state_space.Mamba import Mamba as Model
        elif name == _MAMBA_SIMPLE:
            from industrytslib.models.time_series.forecasting.state_space.MambaSimple import MambaSimple as Model
        elif name == _MAMBA_SOFT:
            from industrytslib.models.time_series.soft_sensor.state_space.mambaformer import MambaSoftSensor as Model
        elif name == _POWER_MAMBA:
            from industrytslib.models.time_series.forecasting.state_space.PowerMamba import PowerMamba as Model
        elif name == _ITRANSFORMER_MAMBA_MOE:
            from industrytslib.models.time_series.forecasting.state_space.iTransformer_Mamba_MOE import (
                iTransformer_Mamba_MOE as Model,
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
        batch, _seq, d_model = x_whole.shape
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


def _check_mambasimple_block_scan_chunk(mixer, x_list: list, split_at: int, d_conv: int, d_state: int) -> dict:
    """对齐 MambaSimple.MambaBlock 逐步状态、跳接项、扫描反传梯度与单步更新。"""
    import torch
    import torch.nn.functional as F
    from mamba_ref import selective_scan_ref

    def _run_block(x_in, conv_state=None, ssm_state=None, want_steps=False):
        batch, seq_len, _d = x_in.shape
        x_and_res = mixer.in_proj(x_in)
        x_part, res = x_and_res.split([mixer.d_inner, mixer.d_inner], dim=-1)
        x_bdl = x_part.transpose(1, 2)
        if conv_state is None:
            x_cat = F.pad(x_bdl, (d_conv - 1, 0))
        else:
            x_cat = torch.cat([conv_state[:, :, 1:], x_bdl], dim=-1) if d_conv > 1 else x_bdl
        new_conv = x_cat[:, :, -d_conv:]
        u_bdl = F.silu(F.conv1d(x_cat, mixer.conv1d.weight, mixer.conv1d.bias, groups=mixer.d_inner))
        u_bld = u_bdl.transpose(1, 2)
        x_dbl = mixer.x_proj(u_bld)
        delta_raw, b_raw, c_raw = x_dbl.split([mixer.dt_rank, d_state, d_state], dim=-1)
        delta = F.softplus(mixer.dt_proj(delta_raw)).transpose(1, 2)
        a_mat = -torch.exp(mixer.A_log.float())
        d_vec = mixer.D.float()
        if want_steps:
            y_bdl, new_ssm, steps = selective_scan_ref(
                u_bdl, delta, a_mat, b_raw.transpose(1, 2), c_raw.transpose(1, 2), d_vec,
                initial_state=ssm_state, return_last_state=True, return_step_states=True,
            )
            return mixer.out_proj(y_bdl.transpose(1, 2) * F.silu(res)), new_conv, new_ssm, steps, u_bdl, delta, a_mat, b_raw, c_raw, d_vec
        y_bdl, new_ssm = selective_scan_ref(
            u_bdl, delta, a_mat, b_raw.transpose(1, 2), c_raw.transpose(1, 2), d_vec,
            initial_state=ssm_state, return_last_state=True,
        )
        return mixer.out_proj(y_bdl.transpose(1, 2) * F.silu(res)), new_conv, new_ssm

    x_whole = torch.tensor(x_list, dtype=torch.float32, requires_grad=True)
    mixer.zero_grad(set_to_none=True)
    w_out, w_conv, w_ssm, w_steps, w_u, w_delta, w_a, w_b, w_c, w_d = _run_block(x_whole, want_steps=True)
    (w_out.sum() + 0.5 * w_ssm.sum() + 0.25 * w_conv.sum()).backward()
    w_ig = x_whole.grad.detach().clone()
    w_pg = _grad_l2_map(mixer)

    x_chunk = torch.tensor(x_list, dtype=torch.float32, requires_grad=True)
    mixer.zero_grad(set_to_none=True)
    c1, conv1, ssm1 = _run_block(x_chunk[:, :split_at, :])
    c2, c_conv, c_ssm = _run_block(x_chunk[:, split_at:, :], conv_state=conv1, ssm_state=ssm1)
    c_out = torch.cat([c1, c2], dim=1)
    (c_out.sum() + 0.5 * c_ssm.sum() + 0.25 * c_conv.sum()).backward()
    c_ig = x_chunk.grad.detach().clone()
    c_pg = _grad_l2_map(mixer)

    out_diff = float((w_out - c_out).abs().max().item())
    conv_diff = float((w_conv - c_conv).abs().max().item())
    ssm_diff = float((w_ssm - c_ssm).abs().max().item())
    ig_diff = float((w_ig - c_ig).abs().max().item())
    pg_diff = max(abs(w_pg[k] - c_pg[k]) for k in w_pg)
    if max(out_diff, conv_diff, ssm_diff, ig_diff, pg_diff) >= 1e-5:
        raise ValueError(
            f'MambaSimple 整段与分块超差：out={out_diff:.3e} conv={conv_diff:.3e} '
            f'ssm={ssm_diff:.3e} ig={ig_diff:.3e} pg={pg_diff:.3e}'
        )

    # 独立校验 selective_scan 反传梯度与 skip_term = u * D。
    u_g = w_u.detach().clone().requires_grad_(True)
    dt_g = w_delta.detach().clone().requires_grad_(True)
    a_log_g = mixer.A_log.detach().clone().requires_grad_(True)
    b_g = w_b.detach().transpose(1, 2).clone().requires_grad_(True)
    c_g = w_c.detach().transpose(1, 2).clone().requires_grad_(True)
    d_g = mixer.D.detach().clone().requires_grad_(True)
    scan_ref = selective_scan_ref(u_g, dt_g, -torch.exp(a_log_g.float()), b_g, c_g, d_g.float())
    scan_ref.sum().backward()
    with torch.no_grad():
        scan_native = mixer.selective_scan(
            u_g.transpose(1, 2),
            dt_g.transpose(1, 2),
            -torch.exp(a_log_g.float()),
            b_g.transpose(1, 2),
            c_g.transpose(1, 2),
            d_g.float(),
        ).transpose(1, 2)
        if float((scan_ref.detach() - scan_native).abs().max().item()) >= 1e-5:
            raise ValueError('MambaSimple selective_scan 与参考实现不一致')
        skip_term = u_g.detach() * d_g.detach().unsqueeze(1)

        batch = x_whole.shape[0]
        x_a = x_whole.detach() * 2.0 + 2.5
        x_b = x_whole.detach() * -1.0 + 1.5
        cold_b, cold_cb, cold_sb = _run_block(x_b)
        _oa, dirty_ca, dirty_sa = _run_block(x_a)
        dirty_b, _, _ = _run_block(x_b, conv_state=dirty_ca, ssm_state=dirty_sa)
        zero_conv = torch.zeros((batch, mixer.d_inner, d_conv), dtype=torch.float32)
        zero_ssm = torch.zeros((batch, mixer.d_inner, d_state), dtype=torch.float32)
        reset_b, reset_cb, reset_sb = _run_block(x_b, conv_state=zero_conv, ssm_state=zero_ssm)
        reset_exact = bool(
            torch.equal(reset_b, cold_b)
            and torch.equal(reset_cb, cold_cb)
            and torch.equal(reset_sb, cold_sb)
        )
        unreset_diff = float((dirty_b - cold_b).abs().norm().item())
        if not reset_exact or unreset_diff <= 1e-4:
            raise ValueError(f'MambaSimple 首态重置核验失败：reset_exact={reset_exact} unreset_diff={unreset_diff:.3e}')

    # 单步 Adam 更新 L2（独立副本，不污染后续逻辑）。
    copy_block = deepcopy(mixer)
    opt = torch.optim.Adam(copy_block.parameters(), lr=_LR)
    opt.zero_grad()
    cb_out = copy_block(x_whole.detach())
    (cb_out.pow(2).mean()).backward()
    opt.step()
    one_step_l2 = _param_l2_map(copy_block)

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
        'step_states': w_steps.detach().tolist(),
        'skip_term': skip_term.tolist(),
        'scan_out_ref': scan_ref.detach().tolist(),
        'scan_out_native': scan_native.tolist(),
        'scan_grad_u': u_g.grad.detach().tolist(),
        'scan_grad_delta': dt_g.grad.detach().tolist(),
        'scan_grad_a_log': a_log_g.grad.detach().tolist(),
        'scan_grad_b': b_g.grad.detach().tolist(),
        'scan_grad_c': c_g.grad.detach().tolist(),
        'scan_grad_d': d_g.grad.detach().tolist(),
        'one_step_updated_l2': one_step_l2,
    }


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
    mark_width: int = 0,
    is_soft_sensor: bool = False,
    use_moe_routing: bool = False,
    allow_inactive_prefix: tuple[str, ...] = (),
    skip_input_grad: bool = False,
):
    import torch
    import torch.nn.functional as F

    mean, scale, norm = _make_norm_series(values, 48)
    xs_all, ys_all = _build_windows_from_series(norm, seq_len, pred_len, max(in_width, c_out), seed_offset=0.13)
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
        return torch.tensor([[row[:in_width] for row in xs_all[i]] for i in batch_indices], dtype=torch.float32)

    def _slice_y(batch_indices):
        if is_soft_sensor:
            return torch.tensor([ys_all[i][-1][:c_out] for i in batch_indices], dtype=torch.float32)
        return torch.tensor([[row[:c_out] for row in ys_all[i]] for i in batch_indices], dtype=torch.float32)

    def _make_mark(batch_indices, tag: str):
        if mark_width <= 0:
            return None
        off = 0.07 * (sum(batch_indices) % 17) + (0.01 * len(tag))
        return torch.tensor(_make_time_marks(len(batch_indices), seq_len, mark_width, off), dtype=torch.float32)

    def _call(x, mark, step_key: str, *, target_model=None):
        m = model if target_model is None else target_model
        if is_soft_sensor:
            return m(x)
        e_mark = mark if mark is not None else torch.empty(x.shape[0], seq_len, 0, dtype=torch.float32)
        d0 = torch.empty(x.shape[0], pred_len, 0, dtype=torch.float32)
        if use_moe_routing:
            group_size = in_width + (mark.shape[-1] if mark is not None else 0)
            probs = torch.tensor(
                _routing_probs_list(seed, step_key, 2, x.shape[0], group_size),
                dtype=torch.float32,
            )
            with _fixed_routing_probs(probs):
                return m(x, mark, d0, d0)
        if name == _POWER_MAMBA:
            return m(x, e_mark, d0, d0)
        return m(x, mark, d0, d0)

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
    input_backward_status = None

    for epoch in range(1, _EPOCHS + 1):
        model.train()
        for off in range(0, len(train_idx), _BATCH):
            chunk = train_idx[off : off + _BATCH]
            step_key = f'{name}.train.{seed}.s{step}'
            x = _slice_x(chunk)
            y = _slice_y(chunk)
            mark = _make_mark(chunk, step_key)
            if use_moe_routing:
                group_size = in_width + (mark.shape[-1] if mark is not None else 0)
                routing_table[step_key] = _routing_probs_list(seed, step_key, 2, len(chunk), group_size)
            if step == 0 and skip_input_grad:
                probe_model = deepcopy(model)
                probe_model.zero_grad(set_to_none=True)
                px = x.detach().requires_grad_(True)
                try:
                    p_out = _call(px, mark, step_key, target_model=probe_model)
                    F.mse_loss(p_out, y).backward()
                    input_backward_status = 'ok'
                except RuntimeError as exc:
                    if 'modified by an inplace operation' not in str(exc):
                        raise
                    input_backward_status = 'inplace_version'
                del probe_model
            if step == 0 and not skip_input_grad:
                x = x.requires_grad_(True)
            opt.zero_grad()
            out = _call(x, mark, step_key)
            loss = F.mse_loss(out, y)
            _assert_finite(f'{name}/loss', loss)
            loss.backward()
            if step == 0:
                first_pred = out.detach().tolist()
                if not skip_input_grad:
                    input_grad = x.grad.detach().tolist() if x.grad is not None else None
                first_grad_l2 = _grad_l2_map(model)
                zero_bad = [
                    k for k, v in first_grad_l2.items()
                    if v <= 0.0 and not any(k.startswith(p) for p in allow_inactive_prefix)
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
        vmark = _make_mark(val_idx, vkey)
        if use_moe_routing:
            group_size = in_width + (vmark.shape[-1] if vmark is not None else 0)
            routing_table[vkey] = _routing_probs_list(seed, vkey, 2, len(val_idx), group_size)
        with torch.no_grad():
            vo = _call(vx, vmark, vkey)
            v_mae, v_rmse = _metrics_mae_rmse(vo * scale + mean, vy * scale + mean)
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
    tmark = _make_mark(test_idx, tkey)
    if use_moe_routing:
        group_size = in_width + (tmark.shape[-1] if tmark is not None else 0)
        routing_table[tkey] = _routing_probs_list(seed, tkey, 2, len(test_idx), group_size)
    with torch.no_grad():
        to = _call(tx, tmark, tkey)
        test_pred_t = to * scale + mean
        t_mae, t_rmse = _metrics_mae_rmse(test_pred_t, ty * scale + mean)

    blob = _checkpoint_bytes(model)
    reloaded = _build_model(name, config, seed)
    with BytesIO(blob) as stream:
        reloaded.load_state_dict(torch.load(stream, map_location='cpu', weights_only=True), strict=True)
    reloaded.eval()
    with torch.no_grad():
        ro = _call(tx, tmark, tkey, target_model=reloaded)
        reloaded_pred = (ro * scale + mean).tolist()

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
        'in_width': in_width,
        'c_out': c_out,
        'mark_width': mark_width,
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
        'first_pred': first_pred,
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
    if skip_input_grad:
        outputs['input_backward'] = input_backward_status
    else:
        outputs['input_gradient'] = input_grad
    return {'inputs': inputs, 'outputs': outputs}


def _check_unsupported_tasks(name: str, base_cfg: dict, x, d0) -> dict[str, str]:
    import torch

    errs = {}
    for bad_task in ('imputation', 'classification', 'anomaly_detection', 'unknown'):
        m = _build_model(name, dict(base_cfg, task_name=bad_task), _SEED).eval()
        with torch.no_grad():
            try:
                res = m(x, None, d0, d0)
                errs[bad_task] = 'returns_none' if res is None else 'accepted'
            except Exception as exc:
                errs[bad_task] = type(exc).__name__
    return errs


def _mamba_branches(series: list[float]) -> dict:
    import torch

    cfg = dict(
        task_name='long_term_forecast', seq_len=8, pred_len=4, enc_in=3, c_out=3,
        d_model=8, d_ff=4, d_conv=4, expand=2, embed='timeF', freq='h', dropout=0.0,
    )
    model = _build_model(_MAMBA, cfg, _SEED).eval()
    xs_l, cst_l = _build_input_variants(series, 8, 3, 2, _SEED)
    mark_l = _make_time_marks(2, 8, 4, 0.25)
    x = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    mark = torch.tensor(mark_l, dtype=torch.float32)
    d0 = torch.empty(2, 4, 0, dtype=torch.float32)

    out_wm = model(x, mark, d0, d0)
    out_wm.sum().backward()
    backward_ok = bool(x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum().item()) > 0.0)

    with torch.no_grad():
        out_nm = model(x.detach(), None, d0, d0)
        mean_enc = x.detach().mean(1, keepdim=True)
        std_enc = torch.sqrt(torch.var(x.detach() - mean_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        perm_out = model(x.detach()[[1, 0]], mark[[1, 0]], d0, d0)
        const_out = model(torch.tensor(cst_l, dtype=torch.float32), None, d0, d0)
        short_m = _build_model(_MAMBA, dict(cfg, task_name='short_term_forecast'), _SEED).eval()
        short_out = short_m(x.detach(), mark, d0, d0)
        unsup = _check_unsupported_tasks(_MAMBA, cfg, x.detach(), d0)

    scan_inputs = {
        'config': cfg,
        'init_spec': INIT_SPEC,
        'init_seed': _SEED,
        'x': xs_l,
        'mark': mark_l,
        'split_at': 4,
    }
    emb_x = model.embedding(x.detach(), mark)
    scan_out = _check_module_scan_chunk(model.mamba, emb_x.tolist(), 4, label='Mamba')
    # 单步 step() 对照（L=1 逐 token 递推）。
    with torch.no_grad():
        c_state = torch.zeros((2, model.mamba.d_inner, model.mamba.d_conv), dtype=torch.float32)
        s_state = torch.zeros((2, model.mamba.d_inner, model.mamba.d_state), dtype=torch.float32)
        step_outs = []
        for t in range(emb_x.shape[1]):
            so, c_state, s_state = model.mamba.step(emb_x[:, t : t + 1, :], c_state, s_state)
            step_outs.append(so)
        step_all = torch.cat(step_outs, dim=1)
        w_ref = torch.tensor(scan_out['whole_out'], dtype=torch.float32)
        if float((step_all - w_ref).abs().max().item()) >= 1e-5:
            raise ValueError('Mamba 逐 token step 与 whole_out 不一致')
    scan_out['step_out'] = step_all.tolist()
    scan_out['step_conv_state'] = c_state.tolist()
    scan_out['step_ssm_state'] = s_state.tolist()

    branches = {
        'contract': {
            'inputs': {'config': cfg, 'init_spec': INIT_SPEC, 'init_seed': _SEED, 'x': xs_l, 'mark': mark_l, 'const_x': cst_l},
            'outputs': {
                'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
                'compute_layer': 'mamba_ssm_cpu_ref',
                'cuda_fast_path_used': False,
                'backward_reachable': backward_ok,
                'output_no_mark': out_nm.tolist(),
                'output_with_mark': out_wm.detach().tolist(),
                'short_term_output': short_out.tolist(),
                'mean_enc': mean_enc.tolist(),
                'std_enc': std_enc.tolist(),
                'permuted_output': perm_out.tolist(),
                'const_output': const_out.tolist(),
                'const_all_finite': bool(torch.isfinite(const_out).all()),
                'unsupported_task_errors': unsup,
            },
        },
        'scan_and_chunk': {'inputs': scan_inputs, 'outputs': scan_out},
    }
    for s in _SEEDS:
        branches[f'train_{s}'] = _run_generic_train(
            _MAMBA, series, cfg, s, seq_len=8, pred_len=4, in_width=3, c_out=3, mark_width=4
        )
    return branches


def _mamba_simple_branches(series: list[float]) -> dict:
    import torch

    cfg = dict(
        task_name='long_term_forecast', seq_len=8, pred_len=4, enc_in=3, c_out=3,
        d_model=8, d_ff=4, d_conv=4, expand=2, e_layers=2, embed='timeF', freq='h', dropout=0.0,
    )
    model = _build_model(_MAMBA_SIMPLE, cfg, _SEED).eval()
    xs_l, cst_l = _build_input_variants(series, 8, 3, 2, _SEED + 1.0)
    mark_l = _make_time_marks(2, 8, 4, 0.55)
    x = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    mark = torch.tensor(mark_l, dtype=torch.float32)
    d0 = torch.empty(2, 4, 0, dtype=torch.float32)

    out_wm = model(x, mark, d0, d0)
    out_wm.sum().backward()
    backward_ok = bool(x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum().item()) > 0.0)

    with torch.no_grad():
        out_nm = model(x.detach(), None, d0, d0)
        mean_enc = x.detach().mean(1, keepdim=True)
        std_enc = torch.sqrt(torch.var(x.detach() - mean_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        perm_out = model(x.detach()[[1, 0]], mark[[1, 0]], d0, d0)
        const_out = model(torch.tensor(cst_l, dtype=torch.float32), None, d0, d0)
        short_m = _build_model(_MAMBA_SIMPLE, dict(cfg, task_name='short_term_forecast'), _SEED).eval()
        short_out = short_m(x.detach(), mark, d0, d0)
        unsup = _check_unsupported_tasks(_MAMBA_SIMPLE, cfg, x.detach(), d0)
        emb_norm = model.layers[0].norm(model.embedding(x.detach(), mark))

    scan_out = _check_mambasimple_block_scan_chunk(
        model.layers[0].mixer, emb_norm.tolist(), 4, d_conv=4, d_state=4
    )
    branches = {
        'contract': {
            'inputs': {'config': cfg, 'init_spec': INIT_SPEC, 'init_seed': _SEED, 'x': xs_l, 'mark': mark_l, 'const_x': cst_l},
            'outputs': {
                'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
                'compute_layer': 'mamba_simple_cpu_native',
                'cuda_fast_path_used': False,
                'backward_reachable': backward_ok,
                'output_no_mark': out_nm.tolist(),
                'output_with_mark': out_wm.detach().tolist(),
                'short_term_output': short_out.tolist(),
                'mean_enc': mean_enc.tolist(),
                'std_enc': std_enc.tolist(),
                'permuted_output': perm_out.tolist(),
                'const_output': const_out.tolist(),
                'const_all_finite': bool(torch.isfinite(const_out).all()),
                'unsupported_task_errors': unsup,
            },
        },
        'scan_and_chunk': {
            'inputs': {'config': cfg, 'init_spec': INIT_SPEC, 'init_seed': _SEED, 'x': xs_l, 'mark': mark_l, 'split_at': 4},
            'outputs': scan_out,
        },
    }
    for s in _SEEDS:
        branches[f'train_{s}'] = _run_generic_train(
            _MAMBA_SIMPLE, series, cfg, s, seq_len=8, pred_len=4, in_width=3, c_out=3, mark_width=4
        )
    return branches


def _mamba_soft_sensor_branches(series: list[float]) -> dict:
    import torch

    cfg = dict(
        in_channels=4, d_model=8, num_mamba_layers=2, out_features=2,
        dropout=0.0, max_len=32, d_state=4, d_conv=4, expand=2,
        dt_rank='auto', conv_bias=True, bias=False,
    )
    alt_cfg = dict(cfg, conv_bias=False, bias=True, dt_rank=2)
    model = _build_model(_MAMBA_SOFT, cfg, _SEED).eval()
    alt_model = _build_model(_MAMBA_SOFT, alt_cfg, _SEED).eval()

    xs_l, cst_l = _build_input_variants(series, 8, 4, 2, _SEED + 2.0)
    # 样本 0 仅尾部 2 步有效掩码；样本 1 全被掩码，验证 clamp(min=1)。
    mask_l = [
        [False, False, False, False, False, False, True, True],
        [True, True, True, True, True, True, True, True],
    ]
    x = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    mask = torch.tensor(mask_l, dtype=torch.bool)

    out_nm = model(x)
    out_nm.sum().backward()
    backward_ok = bool(x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum().item()) > 0.0)

    with torch.no_grad():
        out_wm = model(x.detach(), mask)
        perm_out = model(x.detach()[[1, 0]], mask[[1, 0]])
        const_out = model(torch.tensor(cst_l, dtype=torch.float32))
        alt_out = alt_model(x.detach())

        h = model.pos_encoder(model.input_embedding(x.detach()))
        layer_outs = []
        for idx, layer in enumerate(model.mamba_layers):
            h = h + model.dropouts[idx](layer(model.norms[idx](h)))
            layer_outs.append(h.tolist())
        final_norm_out = model.final_norm(h)
        pooled_out = final_norm_out.mean(dim=1)

        try:
            model(x.detach(), torch.zeros((2, 3), dtype=torch.bool))
            bad_mask_err = 'accepted'
        except Exception as exc:
            bad_mask_err = type(exc).__name__

    # 多层整段 vs 2 分块（每层显式传递 conv_state / ssm_state，第二块按绝对位置偏移 4..8 取位置编码）。
    def _run_stack_pos(x_in, offset: int, states=None):
        emb = model.input_embedding(x_in)
        pe = model.pos_encoder.pe[offset : offset + x_in.shape[1], :, :].permute(1, 0, 2)
        h_s = emb + pe
        new_states = []
        for idx, layer in enumerate(model.mamba_layers):
            c_in, s_in = (None, None) if states is None else states[idx]
            m_out, c_out, s_out = layer.forward_with_state(model.norms[idx](h_s), conv_state=c_in, ssm_state=s_in)
            h_s = h_s + model.dropouts[idx](m_out)
            new_states.append((c_out, s_out))
        return h_s, new_states

    x_w = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    model.zero_grad(set_to_none=True)
    hw, sw = _run_stack_pos(x_w, 0)
    pw_out = model.output_layer(model.final_norm(hw).mean(dim=1))
    (pw_out.sum() + 0.5 * sum(s.sum() for _c, s in sw) + 0.25 * sum(c.sum() for c, _s in sw)).backward()
    w_ig = x_w.grad.detach().clone()
    w_pg = _grad_l2_map(model)

    x_c = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    model.zero_grad(set_to_none=True)
    hc1, sc1 = _run_stack_pos(x_c[:, :4, :], 0)
    hc2, sc2 = _run_stack_pos(x_c[:, 4:, :], 4, states=sc1)
    pc_out = model.output_layer(model.final_norm(torch.cat([hc1, hc2], dim=1)).mean(dim=1))
    (pc_out.sum() + 0.5 * sum(s.sum() for _c, s in sc2) + 0.25 * sum(c.sum() for c, _s in sc2)).backward()
    c_ig = x_c.grad.detach().clone()
    c_pg = _grad_l2_map(model)

    pg_diff = max(abs(w_pg[k] - c_pg[k]) for k in w_pg)
    if max(
        float((pw_out - pc_out).abs().max().item()),
        float((w_ig - c_ig).abs().max().item()),
        pg_diff,
    ) >= 1e-5:
        raise ValueError(f'MambaSoftSensor 绝对位置编码分块超差：pg={pg_diff:.3e}')

    with torch.no_grad():
        emb0 = model.pos_encoder(model.input_embedding(x.detach()))
        x_a = emb0 * 2.0 + 2.5
        x_b = emb0 * -1.0 + 1.5
        cold_b, cold_cb, cold_sb = model.mamba_layers[0].forward_with_state(model.norms[0](x_b))
        _oa, dirty_ca, dirty_sa = model.mamba_layers[0].forward_with_state(model.norms[0](x_a))
        dirty_b, _, _ = model.mamba_layers[0].forward_with_state(model.norms[0](x_b), conv_state=dirty_ca, ssm_state=dirty_sa)
        z_c = torch.zeros((2, model.mamba_layers[0].d_inner, model.mamba_layers[0].d_conv), dtype=torch.float32)
        z_s = torch.zeros((2, model.mamba_layers[0].d_inner, model.mamba_layers[0].d_state), dtype=torch.float32)
        reset_b, reset_cb, reset_sb = model.mamba_layers[0].forward_with_state(model.norms[0](x_b), conv_state=z_c, ssm_state=z_s)
        reset_exact = bool(torch.equal(reset_b, cold_b) and torch.equal(reset_cb, cold_cb) and torch.equal(reset_sb, cold_sb))
        unreset_diff = float((dirty_b - cold_b).abs().norm().item())
        if not reset_exact or unreset_diff <= 1e-4:
            raise ValueError('MambaSoftSensor 首态重置核验失败')

    branches = {
        'contract': {
            'inputs': {
                'config': cfg,
                'alt_config': alt_cfg,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x': xs_l,
                'src_key_padding_mask': mask_l,
                'const_x': cst_l,
            },
            'outputs': {
                'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
                'compute_layer': 'mamba_ssm_cpu_ref',
                'cuda_fast_path_used': False,
                'backward_reachable': backward_ok,
                'output_no_mask': out_nm.detach().tolist(),
                'output_with_mask': out_wm.tolist(),
                'layer_outputs': layer_outs,
                'final_norm_out': final_norm_out.tolist(),
                'pooled_out': pooled_out.tolist(),
                'permuted_output': perm_out.tolist(),
                'alt_config_output': alt_out.tolist(),
                'const_output': const_out.tolist(),
                'const_all_finite': bool(torch.isfinite(const_out).all()),
                'invalid_mask_error': bad_mask_err,
            },
        },
        'scan_and_chunk': {
            'inputs': {'config': cfg, 'init_spec': INIT_SPEC, 'init_seed': _SEED, 'x': xs_l, 'split_at': 4},
            'outputs': {
                'whole_out': pw_out.detach().tolist(),
                'chunked_out': pc_out.detach().tolist(),
                'whole_conv_state': [c.detach().tolist() for c, _s in sw],
                'chunked_conv_state': [c.detach().tolist() for c, _s in sc2],
                'whole_ssm_state': [s.detach().tolist() for _c, s in sw],
                'chunked_ssm_state': [s.detach().tolist() for _c, s in sc2],
                'whole_input_grad': w_ig.tolist(),
                'chunked_input_grad': c_ig.tolist(),
                'whole_param_grad_l2': w_pg,
                'chunked_param_grad_l2': c_pg,
                'reset_vs_cold_exact_zero': reset_exact,
                'unreset_diff_norm': unreset_diff,
            },
        },
    }
    for s in _SEEDS:
        branches[f'train_{s}'] = _run_generic_train(
            _MAMBA_SOFT, series, cfg, s, seq_len=8, pred_len=1, in_width=4, c_out=2, is_soft_sensor=True
        )
    return branches


def _power_mamba_branches(series: list[float]) -> dict:
    import torch
    from industrytslib.models.time_series.layers.RevIN import RevIN

    cfg = dict(
        seq_len=8, pred_len=4, enc_in=3, c_out=3, kernel_size=3,
        n_embed=8, d_state=4, dconv=4, e_fact=2, dropout=0.0, include_pred=0,
    )
    inc_cfg = dict(
        seq_len=8, pred_len=4, enc_in=3, c_out=3, kernel_size=3,
        n_embed=8, d_state=4, dconv=4, e_fact=2, dropout=0.0, include_pred=1,
        project_dict={'ext0': [1, 2]},
    )
    model = _build_model(_POWER_MAMBA, cfg, _SEED).eval()
    inc_model = _build_model(_POWER_MAMBA, inc_cfg, _SEED + 11).eval()

    xs_l, cst_l = _build_input_variants(series, 8, 3, 2, _SEED + 3.0)
    inc_xs_l, _ = _build_input_variants(series, 8, 6, 2, _SEED + 13.0)
    x = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    inc_x = torch.tensor(inc_xs_l, dtype=torch.float32)
    e0 = torch.empty(2, 8, 0, dtype=torch.float32)
    d0 = torch.empty(2, 4, 0, dtype=torch.float32)

    out_std = model(x, e0, d0, d0)
    out_std.sum().backward()
    backward_ok = bool(x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum().item()) > 0.0)

    with torch.no_grad():
        revin_norm = model.revin_layer(x.detach(), 'norm')
        seasonal, trend = model.decompsition(revin_norm)
        x_e = model.lin2(torch.cat([seasonal, trend], dim=1).permute(0, 2, 1))
        x_m = model.mamba1(x_e)
        x_im = model.mamba2(x_e.permute(0, 2, 1)).permute(0, 2, 1)
        perm_out = model(x.detach()[[1, 0]], e0, d0, d0)
        const_out = model(torch.tensor(cst_l, dtype=torch.float32), e0, d0, d0)
        out_inc = inc_model(inc_x, e0, d0, d0)

        m_na = _build_model(_POWER_MAMBA, cfg, _SEED).eval()
        m_na.revin_layer = RevIN(3, affine=False)
        out_na = m_na(x.detach(), e0, d0, d0)

        m_sl = _build_model(_POWER_MAMBA, cfg, _SEED).eval()
        m_sl.revin_layer = RevIN(3, affine=True, subtract_last=True)
        _init_model_deterministic(m_sl.revin_layer, _SEED + 17)
        out_sl = m_sl(x.detach(), e0, d0, d0)

    s1 = _check_module_scan_chunk(model.mamba1, x_e.tolist(), 2, label='PowerMamba.mamba1')
    s2 = _check_module_scan_chunk(model.mamba2, x_e.permute(0, 2, 1).tolist(), 4, label='PowerMamba.mamba2')

    scan_outputs = {
        **s1,
        'mamba2_whole_out': s2['whole_out'],
        'mamba2_chunked_out': s2['chunked_out'],
        'mamba2_whole_conv_state': s2['whole_conv_state'],
        'mamba2_chunked_conv_state': s2['chunked_conv_state'],
        'mamba2_whole_ssm_state': s2['whole_ssm_state'],
        'mamba2_chunked_ssm_state': s2['chunked_ssm_state'],
        'mamba2_whole_input_grad': s2['whole_input_grad'],
        'mamba2_chunked_input_grad': s2['chunked_input_grad'],
        'mamba2_whole_param_grad_l2': s2['whole_param_grad_l2'],
        'mamba2_chunked_param_grad_l2': s2['chunked_param_grad_l2'],
    }
    branches = {
        'contract': {
            'inputs': {
                'config': cfg,
                'include_pred_config': inc_cfg,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'include_pred_seed': _SEED + 11,
                'subtract_last_revin_seed': _SEED + 17,
                'x': xs_l,
                'include_pred_x': inc_xs_l,
                'const_x': cst_l,
            },
            'outputs': {
                'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
                'compute_layer': 'mamba_ssm_cpu_ref',
                'cuda_fast_path_used': False,
                'backward_reachable': backward_ok,
                'output_std': out_std.detach().tolist(),
                'output_include_pred': out_inc.tolist(),
                'revin_norm_out': revin_norm.tolist(),
                'seasonal_init': seasonal.tolist(),
                'trend_init': trend.tolist(),
                'x_e': x_e.tolist(),
                'x_m': x_m.tolist(),
                'x_im': x_im.tolist(),
                'revin_no_affine_output': out_na.tolist(),
                'revin_subtract_last_output': out_sl.tolist(),
                'permuted_output': perm_out.tolist(),
                'const_output': const_out.tolist(),
                'const_all_finite': bool(torch.isfinite(const_out).all()),
            },
        },
        'scan_and_chunk': {
            'inputs': {
                'config': cfg,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x': xs_l,
                'mamba1_split_at': 2,
                'mamba2_split_at': 4,
            },
            'outputs': scan_outputs,
        },
    }
    for s in _SEEDS:
        branches[f'train_{s}'] = _run_generic_train(
            _POWER_MAMBA, series, cfg, s, seq_len=8, pred_len=4, in_width=3, c_out=3,
            allow_inactive_prefix=('revin_layer_enc.',),
        )
    return branches


def _itransformer_mamba_moe_branches(series: list[float]) -> dict:
    import torch
    import torch.nn.functional as F

    cfg = dict(
        seq_len=8, pred_len=4, in_channels=3, c_out=3, d_model=8, n_heads=2,
        e_layers=1, d_ff=16, factor=1, dropout=0.0, activation='gelu',
        embed='timeF', freq='h', output_attention=False, use_norm=True,
        class_strategy='projection',
    )
    cfg_no_norm = dict(cfg, use_norm=False)
    cfg_dim_var = dict(cfg, c_out=5)

    model = _build_model(_ITRANSFORMER_MAMBA_MOE, cfg, _SEED).eval()
    m_nn = _build_model(_ITRANSFORMER_MAMBA_MOE, cfg_no_norm, _SEED).eval()
    m_dv = _build_model(_ITRANSFORMER_MAMBA_MOE, cfg_dim_var, _SEED + 23).eval()

    xs_l, cst_l = _build_input_variants(series, 8, 3, 2, _SEED + 4.0)
    mark_l = _make_time_marks(2, 8, 4, 0.77)
    x = torch.tensor(xs_l, dtype=torch.float32)
    mark = torch.tensor(mark_l, dtype=torch.float32)
    d0 = torch.empty(2, 4, 0, dtype=torch.float32)

    rp3_list = _routing_probs_list(_SEED, 'immoe.rp3', 2, 2, 3)
    rp7_list = _routing_probs_list(_SEED, 'immoe.rp7', 2, 2, 7)
    rp3 = torch.tensor(rp3_list, dtype=torch.float32)
    rp7 = torch.tensor(rp7_list, dtype=torch.float32)

    # 隔离探针忠实记录上游 use_norm=True 原地归一化 x_enc /= stdev 在输入反传时的版本冲突。
    probe_model = deepcopy(model)
    probe_model.zero_grad(set_to_none=True)
    x_probe = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    try:
        with _fixed_routing_probs(rp7):
            probe_out = probe_model(x_probe, mark, d0, d0)
        probe_out.sum().backward()
        input_backward_status = 'ok'
    except RuntimeError as exc:
        if 'modified by an inplace operation' not in str(exc):
            raise
        input_backward_status = 'inplace_version'
    del probe_model

    model.zero_grad(set_to_none=True)
    with _fixed_routing_probs(rp7):
        out_wm = model(x, mark, d0, d0)
    out_wm.sum().backward()
    param_grads = _grad_l2_map(model)
    non_exp_zero = [k for k, v in param_grads.items() if v <= 0.0 and not k.startswith('moe.experts.experts.')]
    backward_ok = bool(not non_exp_zero and all(math.isfinite(v) for v in param_grads.values()))

    m_nn.zero_grad(set_to_none=True)
    x_nn = torch.tensor(xs_l, dtype=torch.float32, requires_grad=True)
    with _fixed_routing_probs(rp7):
        out_nn = m_nn(x_nn, mark, d0, d0)
    out_nn.sum().backward()
    if x_nn.grad is None or not bool(torch.isfinite(x_nn.grad).all()) or float(x_nn.grad.abs().sum().item()) <= 0.0:
        raise ValueError('iTransformer_Mamba_MOE use_norm=False 输入梯度异常')
    no_norm_ig = x_nn.grad.detach().tolist()
    m_nn.zero_grad(set_to_none=True)

    with torch.no_grad():
        with _fixed_routing_probs(rp3):
            out_nm = model(x.detach(), None, d0, d0)
            perm_out = model(x.detach()[[1, 0]], None, d0, d0)
            const_out = model(torch.tensor(cst_l, dtype=torch.float32), None, d0, d0)
        with _fixed_routing_probs(rp7):
            out_dv = m_dv(x.detach(), mark, d0, d0)

        means = x.detach().mean(1, keepdim=True)
        x_norm = x.detach() - means
        stdev = torch.sqrt(torch.var(x_norm, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_norm = x_norm / stdev
        emb_out = model.enc_embedding(x_norm, mark)
        enc_out, _ = model.encoder(emb_out, attn_mask=None)
        _assert_no_topk_ties(model.moe.gate, enc_out, rp7)
        with _fixed_routing_probs(rp7):
            moe_ret_ev = model.moe_block(enc_out)
        moe_out = moe_ret_ev[0]

    # Mamba 嵌入层整段 vs 分块（7 token 拆 3+4）。
    with torch.no_grad():
        inv_x = torch.cat([x_norm.permute(0, 2, 1), mark.permute(0, 2, 1)], dim=1)
    scan_out = _check_module_scan_chunk(
        model.enc_embedding.mamba_embedding, inv_x.tolist(), 3, label='iTransformer_Mamba_MOE'
    )

    # 独立核验 MoE train/eval 辅助项、容量溢出与全零门控并列规则。
    model.train()
    with _fixed_routing_probs(rp7):
        tr_out, tr_tot, tr_bal, tr_z = model.moe_block(enc_out.detach())
    model.eval()
    with _fixed_routing_probs(rp7):
        ev_out, ev_tot, ev_bal, ev_z = model.moe_block(enc_out.detach())

    moe_ov = deepcopy(model.moe_block).train()
    with torch.no_grad():
        moe_ov.moe.gate.to_gates.weight.zero_()
        moe_ov.moe.gate.to_gates.weight[0, 0] = 8.0
    ov_x = enc_out.detach()[0:1, :1, :].abs().repeat(1, 80, 1) + 1.0
    ov_rp = torch.full((2, 1, 80), 0.01, dtype=torch.float32)
    with _fixed_routing_probs(ov_rp):
        disp, _comb, _ob, _oz = moe_ov.moe.gate(ov_x)
    ov_counts = [int(c) for c in disp.sum(dim=(0, 1, 3)).tolist()]
    ov_dropped = int(80 - disp[:, :, 0, :].sum().item())

    moe_tie = deepcopy(model.moe_block).eval()
    with torch.no_grad():
        moe_tie.moe.gate.to_gates.weight.zero_()
    with _fixed_routing_probs(rp7):
        tie_out = moe_tie(enc_out.detach())[0]

    # 主干损失不含 aux_loss；单列 aux_loss 对照值。
    tgt = torch.zeros_like(out_wm.detach())
    loss_no_aux = float(F.mse_loss(out_wm.detach(), tgt).item())
    loss_with_aux = float(loss_no_aux + tr_tot.detach().item())

    branches = {
        'contract': {
            'inputs': {
                'config': cfg,
                'no_norm_config': cfg_no_norm,
                'dim_var_config': cfg_dim_var,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'dim_var_seed': _SEED + 23,
                'x': xs_l,
                'mark': mark_l,
                'const_x': cst_l,
                'routing_probs_3': rp3_list,
                'routing_probs_7': rp7_list,
            },
            'outputs': {
                'pinned_mamba_ssm_rev': PINNED_MAMBA_SSM_REV,
                'compute_layer': 'mamba_ssm_cpu_ref',
                'cuda_fast_path_used': False,
                'backward_reachable': backward_ok,
                'input_backward': input_backward_status,
                'no_norm_input_gradient': no_norm_ig,
                'output_no_mark': out_nm.tolist(),
                'output_with_mark': out_wm.detach().tolist(),
                'output_no_norm': out_nn.detach().tolist(),
                'output_dim_var': out_dv.tolist(),
                'emb_out': emb_out.tolist(),
                'enc_out': enc_out.tolist(),
                'moe_out': moe_out.tolist(),
                'permuted_output': perm_out.tolist(),
                'const_output': const_out.tolist(),
                'const_all_finite': bool(torch.isfinite(const_out).all()),
            },
        },
        'scan_and_moe': {
            'inputs': {
                'config': cfg,
                'init_spec': INIT_SPEC,
                'init_seed': _SEED,
                'x': xs_l,
                'mark': mark_l,
                'split_at': 3,
                'routing_probs_7': rp7_list,
                'overflow_seq_len': 80,
            },
            'outputs': {
                **scan_out,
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
            },
        },
    }
    for s in _SEEDS:
        branches[f'train_{s}'] = _run_generic_train(
            _ITRANSFORMER_MAMBA_MOE, series, cfg, s, seq_len=8, pred_len=4, in_width=3, c_out=3,
            mark_width=4, use_moe_routing=True,
            allow_inactive_prefix=('moe.experts.experts.',),
            skip_input_grad=True,
        )
    return branches


def legacy_checkpoint(name: str, inputs: dict) -> bytes:
    model = _build_model(name, inputs['config'], inputs['init_seed'])
    return _checkpoint_bytes(model)


def generate(series: list[float]) -> dict:
    return {
        _MAMBA: _mamba_branches(series),
        _MAMBA_SIMPLE: _mamba_simple_branches(series),
        _MAMBA_SOFT: _mamba_soft_sensor_branches(series),
        _POWER_MAMBA: _power_mamba_branches(series),
        _ITRANSFORMER_MAMBA_MOE: _itransformer_mamba_moe_branches(series),
    }
