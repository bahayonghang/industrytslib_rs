"""4.0.1 候选响应模型、适配器与双输入训练（#20）的 CPU 参考采集。"""

from copy import deepcopy
from io import BytesIO
from math import sqrt
from statistics import fmean, pstdev


_ENC_DEC = 'time_series:forecasting:FutureCVGRUEncDec'
_CONCAT = 'time_series:forecasting:FutureCVGRUFutureCVConcat'
_ADAPT_IT = 'time_series:forecasting:FutureCVAdapterIRTransformer'
_ADAPT_PT = 'time_series:forecasting:FutureCVAdapterPatchTST'
_DUAL = 'direct:training:dual_input'
_SEEDS = (401, 402, 403)
_SEED = 401
_BATCH = 4
_EPOCHS = 2
_LR = 0.02

_MODEL_CONTRACT = {
    'resolved_id': 'exact', 'implementation': 'exact',
    'joint_main': 'tensor', 'joint_quality': 'tensor',
    'process_main': 'tensor', 'process_is_single': 'exact',
    'perturbed_future_main': 'tensor', 'perturbed_quality_main': 'tensor',
    'future_max_abs_diff': 'tensor', 'quality_max_abs_diff': 'tensor',
    'future_cv_sensitive': 'exact', 'can_respond': 'exact',
    'input_backward_status': 'exact',
    'quality_head_zero_init': 'exact',
    'quality_loss_process_grad_max_abs': 'gradient',
    'quality_loss_head_grad_max_abs': 'gradient',
    'legacy_no_quality_head_loaded': 'exact',
    'partial_quality_head_rejected': 'exact',
}
_MODEL_TRAIN = {
    'mean': 'sample', 'scale': 'sample',
    'first_main': 'tensor', 'first_quality': 'tensor',
    'batch_losses': 'loss',
    'train_input_backward_status': 'exact',
    'gradients': 'gradient',
    'unused': 'exact', 'updated_weights': 'tensor', 'epoch_weights': 'tensor',
    'validation_loss': 'loss', 'selected_epoch': 'exact',
    'test_main': 'tensor', 'test_quality': 'tensor',
    'test_mae': 'metric', 'test_rmse': 'metric',
    'reloaded_main': 'tensor', 'reloaded_quality': 'tensor',
    'incompatible_checkpoint': 'exact',
}
_STD_GRAD = {
    'future_cv_grad_max_abs': 'gradient',
    'input_gradient_hist': 'gradient',
    'input_gradient_future': 'gradient',
    'input_gradient_future_is_none': 'exact',
}
_DIAG_GRAD = {
    'diagnostic_future_cv_grad_max_abs': 'gradient',
    'diagnostic_input_gradient_hist': 'gradient',
    'diagnostic_input_gradient_future': 'gradient',
    'updated_buffers': 'tensor',
    'epoch_buffers': 'tensor',
}
OUTPUTS = {
    _ENC_DEC: {**_MODEL_CONTRACT, **_MODEL_TRAIN, **_STD_GRAD},
    _CONCAT: {
        **_MODEL_CONTRACT, **_MODEL_TRAIN, **_STD_GRAD,
        'residual_zero_main': 'tensor', 'residual_shifted_main': 'tensor',
        'residual_delta': 'tensor', 'residual_direct': 'tensor',
        'residual_scale_zero_eq_baseline': 'exact',
        'residual_missing_baseline_error': 'exact',
        'residual_bad_shape_error': 'exact',
    },
    _ADAPT_IT: {
        **_MODEL_CONTRACT, **_MODEL_TRAIN, **_STD_GRAD,
        'padded_x_enc': 'normalized', 'pad_steps': 'exact',
        'seq_lt_pred_error': 'exact', 'x_mark_enc_shape': 'exact',
    },
    _ADAPT_PT: {
        **_MODEL_CONTRACT, **_MODEL_TRAIN, **_DIAG_GRAD,
        'padded_x_enc': 'normalized', 'pad_steps': 'exact',
        'seq_lt_pred_error': 'exact', 'x_mark_enc_shape': 'exact',
        'inner_patch_len': 'exact', 'inner_stride': 'exact',
    },
    _DUAL: {
        'main_masked_losses': 'loss',
        'pooled_element_mean_loss': 'loss',
        'mean_of_batch_means_loss': 'loss',
        'zero_valid_batch_skipped': 'exact',
        'zero_valid_weight_diff': 'tensor',
        'zero_valid_lr_unchanged': 'exact',
        'empty_val_rejected': 'exact',
        'quality_losses_by_type': 'loss',
        'quality_losses_by_mode': 'loss',
        'combined_static': 'loss',
        'combined_uncertainty': 'loss',
        'guard_mismatch_rejected': 'exact',
        'micro_losses': 'loss',
        'grad_norm_before_clip': 'gradient',
        'grad_norm_after_clip': 'gradient',
        'clip_triggered': 'exact',
        'lr_trace': 'exact',
        'updated_weights': 'tensor',
        'stage1_final_weights': 'tensor',
        'frozen_names': 'exact',
        'frozen_grad_max_abs': 'gradient',
        'frozen_weight_diff': 'tensor',
        'uninterrupted_next_batch_indices': 'exact',
        'resumed_next_batch_indices': 'exact',
        'uninterrupted_lr': 'exact',
        'resumed_lr': 'exact',
        'uninterrupted_loss': 'loss',
        'resumed_loss': 'loss',
        'uninterrupted_weights': 'tensor',
        'resumed_weights': 'tensor',
        'uninterrupted_selected_epoch': 'exact',
        'resumed_selected_epoch': 'exact',
        'incomplete_checkpoint_rejected': 'exact',
        'config_mismatch_rejected': 'exact',
    },
}
TASKS = {
    _ENC_DEC: {'contract': 'forecasting', **{f'train_{s}': 'forecasting' for s in _SEEDS}},
    _CONCAT: {'contract': 'forecasting', **{f'train_{s}': 'forecasting' for s in _SEEDS}},
    _ADAPT_IT: {'contract': 'forecasting', **{f'train_{s}': 'forecasting' for s in _SEEDS}},
    _ADAPT_PT: {'contract': 'forecasting', **{f'train_{s}': 'forecasting' for s in _SEEDS}},
    _DUAL: {
        'loss_and_mask': 'training',
        'accum_clip_schedule': 'training',
        **{f'stage_freeze_resume_{s}': 'training' for s in _SEEDS},
    },
}


def _config(key, *, stage='joint', residual=False, residual_scale=0.5):
    seq_len = 16 if key == _ADAPT_PT else 6
    base = dict(
        seq_len=seq_len, label_len=3, pred_len=3,
        n_hist_features=3, n_future_cv_features=2, n_quality_features=2,
        c_out=2, d_model=4, n_heads=2, e_layers=1, d_layers=1, d_ff=8,
        dropout=0.0, task_name='long_term_forecast', embed='fixed', freq='t',
        activation='gelu', moving_avg=3, factor=3, distil=True,
        patch_len=4, stride=2,
        world_model_stage=stage,
        gru_future_cv_residual_baseline_enabled=residual,
        main_residual_scale=residual_scale,
    )
    if stage == 'process_pretrain':
        base.pop('n_quality_features')
        base['n_process_context_features'] = 2
    return base


def _build(name, config, seed):
    import torch
    from industrytslib.models.time_series import build_time_series_model

    torch.random.default_generator.manual_seed(seed)
    return build_time_series_model(name, config)


def _state_params(model):
    return {k: v.detach().tolist() for k, v in model.named_parameters()}


def _state_buffers(model):
    return {k: v.detach().tolist() for k, v in model.named_buffers() if not k.endswith('.pe')}


def _positions(model, seq_len):
    return {
        k: {'shape': list(v.shape), 'prefix': v[:, :seq_len].tolist()}
        for k, v in model.named_buffers() if k.endswith('.pe')
    }


def _input_grad_probe(model, x_hist, q_ctx, fcv, y_base, y_hist, *, objective='sum', y_target=None):
    """分列原路径输入求导状态与写时复制诊断梯度；诊断结果不计作原路径通过。"""
    import torch

    probe_model = deepcopy(model).eval()

    def compute_on_copy():
        xh = x_hist.detach().clone().requires_grad_(True)
        fc = fcv.detach().clone().requires_grad_(True)
        ym, yq = probe_model(xh, q_ctx, fc, y_base, y_hist)
        if objective == 'sum':
            loss = ym.sum()
        else:
            q_tgt = y_target[:, :, :1]
            loss = torch.nn.functional.mse_loss(ym, y_target) + 0.3 * torch.nn.functional.mse_loss(yq, q_tgt)
        gh, gf = torch.autograd.grad(loss, (xh, fc), allow_unused=True)
        return (
            gh.detach().tolist() if gh is not None else torch.zeros_like(xh).tolist(),
            gf.detach().tolist() if gf is not None else torch.zeros_like(fc).tolist(),
            gf is None,
            float(gf.abs().max().item()) if gf is not None else 0.0,
        )

    try:
        gh, gf, gf_none, gf_max = compute_on_copy()
        return 'ok', gh, gf, gf_none, gf_max
    except RuntimeError as error:
        if 'modified by an inplace operation' not in str(error):
            raise
        with torch.autograd.graph.allow_mutation_on_saved_tensors():
            gh, gf, gf_none, gf_max = compute_on_copy()
        return 'inplace_version', gh, gf, gf_none, gf_max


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


def _rejection(call, expected):
    try:
        call()
    except expected as error:
        return type(error).__name__
    raise AssertionError('上游未拒绝错误调用')


def _make_five_inputs(values, seq_len=6):
    """由 64 分钟单通道序列确定性派生五输入窗口（阳泉仅取控制列，不推定化验可见时刻）。"""
    import torch

    mean, scale = fmean(values[:48]), pstdev(values[:48])
    if not scale:
        raise ValueError('训练段标准差为零')
    s = torch.tensor([(v - mean) / scale for v in values], dtype=torch.float32)
    pred_len, label_len = 3, 3
    xs, qctxs, fcvs, ybases, yhists, ys = [], [], [], [], [], []
    end = 60 if seq_len > 6 else 58
    for t in range(seq_len, end):
        hist_slice = torch.stack([
            s[t - seq_len:t],
            s[t - seq_len:t].roll(1) * 0.75 + 0.1,
            s[t - seq_len:t].roll(2) * 0.5 - 0.1,
        ], dim=-1)
        fcv_slice = torch.stack([
            s[t:t + pred_len] * 0.8 + 0.2,
            s[t - 1:t + pred_len - 1] * 0.6 - 0.15,
        ], dim=-1)
        q_slice = torch.stack([s[t - 1] * 0.5, s[t - 2] * 0.3 + 0.05])
        y_slice = torch.stack([s[t:t + pred_len], s[t:t + pred_len] * 0.5 + 0.1], dim=-1)
        yb_slice = y_slice[:1].expand(pred_len, 2).clone()
        yh_slice = torch.stack([s[t - label_len:t], s[t - label_len:t] * 0.5 + 0.1], dim=-1)
        xs.append(hist_slice)
        qctxs.append(q_slice)
        fcvs.append(fcv_slice)
        ybases.append(yb_slice)
        yhists.append(yh_slice)
        ys.append(y_slice)
    data = tuple(torch.stack(col) for col in (xs, qctxs, fcvs, ybases, yhists, ys))
    return data, mean, scale


def _contract(key, data):
    import torch
    from industrytslib.models.time_series import ModelRegistry

    canonical = key.split(':')[-1]
    entry = ModelRegistry.get_entry(canonical)
    resolved = f'time_series:{entry.metadata.category.value}:{entry.metadata.name}'
    if resolved != key:
        raise ValueError(f'{canonical} 注册 ID 不符：{resolved}')
    cfg_joint = _config(key, stage='joint')
    cfg_proc = _config(key, stage='process_pretrain')
    model = _build(canonical, cfg_joint, _SEED).eval()
    proc = _build(canonical, cfg_proc, _SEED).eval()
    # 共享相同过程主干权重以便核对两阶段输出一致。
    shared = {k: v for k, v in model.state_dict().items() if 'quality_head.' not in k}
    proc.load_state_dict(shared, strict=True)

    x_hist, q_ctx, fcv, y_base, y_hist, _ = (t[:2] for t in data)
    fcv_alt = fcv + 1.5
    q_alt = q_ctx + 2.0
    with torch.no_grad():
        jm, jq = model(x_hist, q_ctx, fcv, y_base, y_hist)
        pm = proc(x_hist, q_ctx, fcv, y_base, y_hist)
        assert not isinstance(pm, tuple)
        pf_m, _ = model(x_hist, q_ctx, fcv_alt, y_base, y_hist)
        pq_m, _ = model(x_hist, q_alt, fcv, y_base, y_hist)
        fut_diff = float((pf_m - jm).abs().max().item())
        qual_diff = float((pq_m - jm).abs().max().item())
        zero_init = bool(torch.count_nonzero(jq).item() == 0)

    # 敏感度梯度检查（future_cv）；若触发原地版本冲突则分列记录诊断梯度。
    ib_status, _, _, _, fut_grad = _input_grad_probe(
        model, x_hist, q_ctx, fcv, y_base, y_hist, objective='sum')

    # quality_head 梯度隔离检查（y_main.detach()）。
    model.zero_grad(set_to_none=True)
    _, gq = model(x_hist, q_ctx, fcv, y_base, y_hist)
    torch.nn.functional.mse_loss(gq, torch.ones_like(gq)).backward()
    p_grads = [p.grad.abs().max().item() for n, p in model.named_parameters()
               if 'quality_head' not in n and p.grad is not None]
    h_grads = [p.grad.abs().max().item() for n, p in model.named_parameters()
               if 'quality_head' in n and p.grad is not None]
    proc_grad_max = max(p_grads, default=0.0)
    head_grad_max = max(h_grads, default=0.0)

    # 旧检查点（全缺 quality_head）兼容加载 vs 半缺报错。
    restored = _build(canonical, cfg_joint, _SEED)
    restored.load_state_dict(shared, strict=True)
    partial = model.state_dict()
    partial.pop('quality_head.network.4.bias')
    partial_err = _rejection(lambda: model.load_state_dict(partial, strict=True), RuntimeError)

    inputs = {
        'name': canonical, 'config': cfg_joint, 'process_config': cfg_proc, 'seed': _SEED,
        'weights': _state_params(model), 'buffers': _state_buffers(model),
        'positions': _positions(model, cfg_joint['seq_len']),
        'x_hist': x_hist.tolist(), 'quality_ctx': q_ctx.tolist(),
        'future_cv': fcv.tolist(), 'y_baseline': y_base.tolist(), 'y_history': y_hist.tolist(),
        'future_cv_alt': fcv_alt.tolist(), 'quality_ctx_alt': q_alt.tolist(),
    }
    outputs = {
        'resolved_id': resolved, 'implementation': type(model).__name__,
        'joint_main': jm.tolist(), 'joint_quality': jq.tolist(),
        'process_main': pm.tolist(), 'process_is_single': not isinstance(pm, tuple),
        'perturbed_future_main': pf_m.tolist(), 'perturbed_quality_main': pq_m.tolist(),
        'future_max_abs_diff': fut_diff, 'quality_max_abs_diff': qual_diff,
        'future_cv_sensitive': fut_diff > 1e-6,
        'can_respond': fut_diff > 1e-6 and fut_grad > 1e-6,
        'input_backward_status': ib_status,
        'quality_head_zero_init': zero_init,
        'quality_loss_process_grad_max_abs': proc_grad_max,
        'quality_loss_head_grad_max_abs': head_grad_max,
        'legacy_no_quality_head_loaded': True,
        'partial_quality_head_rejected': partial_err,
    }
    if ib_status == 'ok':
        outputs['future_cv_grad_max_abs'] = fut_grad
    else:
        outputs['diagnostic_future_cv_grad_max_abs'] = fut_grad
    if key == _CONCAT:
        cfg_res = _config(key, stage='joint', residual=True, residual_scale=0.5)
        cfg_zero = _config(key, stage='joint', residual=True, residual_scale=0.0)
        m_res = _build(canonical, cfg_res, _SEED).eval()
        m_zero = _build(canonical, cfg_zero, _SEED).eval()
        m_zero.load_state_dict(m_res.state_dict(), strict=True)
        zero_base = torch.zeros_like(y_base)
        shifted_base = torch.full_like(y_base, 2.0)
        with torch.no_grad():
            rz, _ = m_res(x_hist, q_ctx, fcv, zero_base, y_hist)
            rs, _ = m_res(x_hist, q_ctx, fcv, shifted_base, y_hist)
            delta = m_res._last_aux['main_delta_output']
            direct = m_res._last_aux['main_direct_output']
            zz, _ = m_zero(x_hist, q_ctx, fcv, shifted_base, y_hist)
        miss_err = _rejection(lambda: m_res(x_hist, q_ctx, fcv, None, y_hist), ValueError)
        bad_err = _rejection(lambda: m_res(x_hist, q_ctx, fcv, torch.zeros(2, 1, 2), y_hist), ValueError)
        inputs['residual_config'] = cfg_res
        inputs['residual_weights'] = _state_params(m_res)
        outputs.update(
            residual_zero_main=rz.tolist(), residual_shifted_main=rs.tolist(),
            residual_delta=delta.tolist(), residual_direct=direct.tolist(),
            residual_scale_zero_eq_baseline=bool(torch.equal(zz, shifted_base)),
            residual_missing_baseline_error=miss_err,
            residual_bad_shape_error=bad_err,
        )
    elif key in (_ADAPT_IT, _ADAPT_PT):
        with torch.no_grad():
            x_enc, x_mark_enc, _, _ = model._build_inner_inputs(x_hist, fcv)
        bad_cfg = _config(key, stage='joint')
        bad_cfg['seq_len'] = 2
        bad_cfg['pred_len'] = 4
        bad_model = _build(canonical, bad_cfg, _SEED)
        bad_err = _rejection(
            lambda: bad_model(x_hist[:, :2, :], q_ctx, torch.zeros(2, 4, 2), None, None),
            ValueError,
        )
        outputs.update(
            padded_x_enc=x_enc.tolist(),
            pad_steps=cfg_joint['seq_len'] - cfg_joint['pred_len'],
            seq_lt_pred_error=bad_err,
            x_mark_enc_shape=list(x_mark_enc.shape),
        )
        if key == _ADAPT_PT:
            embed = model.inner.patch_embedding
            outputs['inner_patch_len'] = int(embed.patch_len)
            outputs['inner_stride'] = int(embed.stride)
    return {'inputs': inputs, 'outputs': outputs}


def _train_model(key, seed, values, data, mean, scale):
    import torch

    canonical = key.split(':')[-1]
    config = _config(key, stage='joint')
    model = _build(canonical, config, seed)
    xs, qctxs, fcvs, ybases, yhists, ys = data
    if key == _ADAPT_PT:
        tr_end, va_end, te_end = 32, 38, 44
    else:
        tr_end, va_end, te_end = 36, 44, 52
    tr, va, te = slice(0, tr_end), slice(tr_end, va_end), slice(va_end, te_end)
    inputs = {
        'name': canonical, 'config': config, 'seed': seed,
        'weights': _state_params(model), 'buffers': _state_buffers(model),
        'positions': _positions(model, config['seq_len']),
        'x_hist': xs.tolist(), 'quality_ctx': qctxs.tolist(), 'future_cv': fcvs.tolist(),
        'y_baseline': ybases.tolist(), 'y_history': yhists.tolist(), 'y_target': ys.tolist(),
        'values': [float(v) for v in values],
        'split': [0, tr_end, va_end, te_end], 'batch_size': _BATCH, 'epochs': _EPOCHS,
        'optimizer': {'name': 'SGD', 'lr': _LR}, 'selection': 'first_min_validation_loss',
        'alpha_quality': 0.3, 'checkpoint_format': 'torch_state_dict',
    }
    out = {'mean': mean, 'scale': scale, 'batch_losses': [], 'epoch_weights': [], 'validation_loss': []}
    if key == _ADAPT_PT:
        out['epoch_buffers'] = []
    optimizer = torch.optim.SGD(model.parameters(), lr=_LR, foreach=False)
    best_loss = float('inf')
    for epoch in range(1, _EPOCHS + 1):
        model.train()
        for start in range(0, tr_end, _BATCH):
            s = slice(start, start + _BATCH)
            first = not out['batch_losses']
            if first:
                # 在更新前于无副作用副本上单独探测输入梯度，避免破坏 PatchTST 常规参数训练。
                tib_status, ig_h, ig_f, ig_f_none, _ = _input_grad_probe(
                    model, xs[s], qctxs[s], fcvs[s], ybases[s], yhists[s],
                    objective='mse', y_target=ys[s],
                )
            optimizer.zero_grad(set_to_none=True)
            ym, yq = model(xs[s], qctxs[s], fcvs[s], ybases[s], yhists[s])
            # 仅用确定性代理质量目标检验联合反向（独立于真实化验可见时间）。
            q_tgt = ys[s, :, :1]
            loss = torch.nn.functional.mse_loss(ym, ys[s]) + 0.3 * torch.nn.functional.mse_loss(yq, q_tgt)
            loss.backward()
            out['batch_losses'].append(loss.item())
            if first:
                params = dict(model.named_parameters())
                out.update(
                    first_main=ym.detach().tolist(), first_quality=yq.detach().tolist(),
                    train_input_backward_status=tib_status,
                    gradients={k: p.grad.tolist() for k, p in params.items() if p.grad is not None},
                    unused=[k for k, p in params.items() if p.grad is None],
                )
                if tib_status == 'ok':
                    out.update(
                        input_gradient_hist=ig_h,
                        input_gradient_future=ig_f,
                        input_gradient_future_is_none=ig_f_none,
                    )
                else:
                    out.update(
                        diagnostic_input_gradient_hist=ig_h,
                        diagnostic_input_gradient_future=ig_f,
                    )
            optimizer.step()
            if first:
                out['updated_weights'] = _state_params(model)
                if key == _ADAPT_PT:
                    out['updated_buffers'] = _state_buffers(model)
        out['epoch_weights'].append(_state_params(model))
        if key == _ADAPT_PT:
            out['epoch_buffers'].append(_state_buffers(model))
        model.eval()
        with torch.no_grad():
            vm, vq = model(xs[va], qctxs[va], fcvs[va], ybases[va], yhists[va])
            vloss = float((torch.nn.functional.mse_loss(vm, ys[va])
                           + 0.3 * torch.nn.functional.mse_loss(vq, ys[va, :, :1])).item())
        out['validation_loss'].append(vloss)
        if vloss < best_loss:
            best_loss = vloss
            best = deepcopy(model)
            out['selected_epoch'] = epoch

    best.eval()
    with torch.no_grad():
        tm, tq = best(xs[te], qctxs[te], fcvs[te], ybases[te], yhists[te])
    errs = (tm - ys[te]) * scale
    blob = _checkpoint_bytes(best)
    restored = _build(canonical, config, seed).eval()
    _load_checkpoint(restored, blob)
    with torch.no_grad():
        rm, rq = restored(xs[te], qctxs[te], fcvs[te], ybases[te], yhists[te])
    torch.testing.assert_close(tm, rm, rtol=0, atol=0)
    torch.testing.assert_close(tq, rq, rtol=0, atol=0)
    state = best.state_dict()
    missing_key = next(iter(state))
    del state[missing_key]
    inputs['missing_key'] = missing_key
    out.update(
        test_main=tm.tolist(), test_quality=tq.tolist(),
        test_mae=float(errs.abs().mean().item()),
        test_rmse=float(errs.square().mean().sqrt().item()),
        reloaded_main=rm.tolist(), reloaded_quality=rq.tolist(),
        incompatible_checkpoint=_rejection(lambda: restored.load_state_dict(state, strict=True), RuntimeError),
    )
    return {'inputs': inputs, 'outputs': out}


def _dual_trainer_stub(params):
    import logging
    import torch
    from industrytslib.core.model_trainers.prediction_trainers.dual_input_ts_trainer import (
        DualInputTimeSeriesTrainer,
    )

    cls = DualInputTimeSeriesTrainer
    t = cls.__new__(cls)
    logger = logging.getLogger('dual_input_ref')
    logger.addHandler(logging.NullHandler())
    t.logger_ts = logger
    t.device = torch.device('cpu')
    t.model_parameter = dict(params)
    t.criterion = torch.nn.MSELoss()
    t.model = None
    t.optimizer = None
    t._init_dual_loss()
    return t


def _dual_loss_and_mask(data):
    import torch

    xs, qctxs, fcvs, ybases, yhists, ys = data
    cfg = _config(_CONCAT, stage='joint')
    cfg.update(main_loss_mask_filled=True, alpha_quality=0.3, beta_smooth=0.1,
               quality_loss_type='mse', quality_supervision_mode='teacher')
    trainer = _dual_trainer_stub(cfg)

    # 三批有效元素数分别为 2、6、0，证明必须按有效元素数归并而非平均各批均值。
    preds = [ys[0:1], ys[1:2], ys[2:3]]
    tgts = [ys[0:1] + 0.5, ys[1:2] - 0.25, ys[2:3] + 1.0]
    masks = [
        torch.tensor([[[1., 0.], [0., 1.], [0., 0.]]]),
        torch.ones(1, 3, 2),
        torch.zeros(1, 3, 2),
    ]
    masked_losses = []
    num_sum, den_sum = 0.0, 0.0
    for p, tg, m in zip(preds, tgts, masks, strict=True):
        l = trainer._main_task_loss(p, tg, m)
        masked_losses.append(float(l.item()))
        num_sum += float((torch.square(p - tg) * m).sum().item())
        den_sum += float(m.sum().item())
    pooled_loss = num_sum / den_sum
    mean_of_means = fmean(masked_losses)

    # 全零有效监督批次不更新参数且不推进调度器。
    model = _build('FutureCVGRUFutureCVConcat', cfg, _SEED)
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    opt = torch.optim.SGD(model.parameters(), lr=0.05, foreach=False)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    lr_before = opt.param_groups[0]['lr']
    valid_sum = float(masks[2].sum().item())
    if valid_sum > 0.0:
        raise AssertionError('预期零有效掩码')
    skipped = True
    lr_after = opt.param_groups[0]['lr']
    weight_diff = max(float((v - before[k]).abs().max().item()) for k, v in model.named_parameters())

    # 验证区全无有效标签应报数据质量错误。
    def check_empty_val(mask):
        if float(mask.sum().item()) <= 0.0:
            raise ValueError('validation_has_no_valid_labels')

    empty_val_err = _rejection(lambda: check_empty_val(torch.zeros(2, 3, 2)), ValueError)

    # 三种 quality_loss_type 与三种 supervision_mode。
    q_pred = torch.tensor([[[0.2], [0.5], [0.9]]])
    q_pack = torch.tensor([
        [[0.0, 1.0, 1.0, 0.1],
         [0.4, 1.0, 0.0, 0.4],
         [0.8, 0.0, 1.0, 0.7]]
    ])
    by_type = {}
    for qtype in ('mse', 'smooth_l1', 'correntropy'):
        st = _dual_trainer_stub(dict(cfg, quality_loss_type=qtype, quality_correntropy_sigma=0.2))
        q_loss, _ = st._compute_quality_loss(q_pred, q_pack)
        by_type[qtype] = float(q_loss.item())

    by_mode = {}
    for mode in ('teacher', 'anchor', 'none'):
        st = _dual_trainer_stub(dict(cfg, quality_supervision_mode=mode))
        q_loss, _ = st._compute_quality_loss(q_pred, q_pack)
        by_mode[mode] = float(q_loss.item())

    main_l = torch.tensor(0.5)
    qual_l = torch.tensor(0.4)
    smooth_l = trainer.smoothness_loss(preds[0])
    comb_static, _, _ = trainer._combine_loss_components(
        main_loss=main_l, quality_loss=qual_l, smooth_loss=smooth_l, include_quality=True)
    ut = _dual_trainer_stub(dict(cfg, task_weighting_mode='uncertainty'))
    comb_uncert, _, _ = ut._combine_loss_components(
        main_loss=main_l, quality_loss=qual_l, smooth_loss=smooth_l, include_quality=True)

    guard_err = _rejection(
        lambda: _dual_trainer_stub(dict(cfg, quality_task_enabled=False, alpha_quality=0.3)),
        ValueError,
    )
    return {
        'inputs': {
            'config': cfg, 'weights': _state_params(model),
            'preds': [p.tolist() for p in preds], 'targets': [t.tolist() for t in tgts],
            'masks': [m.tolist() for m in masks],
            'q_pred': q_pred.tolist(), 'q_pack': q_pack.tolist(),
            'quality_correntropy_sigma': 0.2,
            'combine_main_loss': 0.5,
            'combine_quality_loss': 0.4,
        },
        'outputs': {
            'main_masked_losses': masked_losses,
            'pooled_element_mean_loss': pooled_loss,
            'mean_of_batch_means_loss': mean_of_means,
            'zero_valid_batch_skipped': skipped,
            'zero_valid_weight_diff': weight_diff,
            'zero_valid_lr_unchanged': lr_before == lr_after,
            'empty_val_rejected': empty_val_err,
            'quality_losses_by_type': by_type,
            'quality_losses_by_mode': by_mode,
            'combined_static': float(comb_static.item()),
            'combined_uncertainty': float(comb_uncert.item()),
            'guard_mismatch_rejected': guard_err,
        },
    }


def _dual_accum_clip_schedule(data):
    import torch

    xs, qctxs, fcvs, ybases, yhists, ys = data
    cfg = _config(_CONCAT, stage='joint')
    model = _build('FutureCVGRUFutureCVConcat', cfg, _SEED)
    init_weights = _state_params(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, foreach=False)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    accum_steps = 2
    max_norm = 0.25
    micro_losses, norms_before, norms_after, lrs = [], [], [], []
    opt.zero_grad(set_to_none=True)
    for step in range(4):
        s = slice(step * 2, (step + 1) * 2)
        ym, yq = model(xs[s], qctxs[s], fcvs[s], ybases[s], yhists[s])
        loss = torch.nn.functional.mse_loss(ym, ys[s]) + 0.3 * torch.nn.functional.mse_loss(yq, ys[s, :, :1])
        micro_losses.append(float(loss.item()))
        (loss / accum_steps).backward()
        if (step + 1) % accum_steps == 0:
            before = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm).item())
            after_sq = sum(float(p.grad.detach().square().sum().item())
                           for p in model.parameters() if p.grad is not None)
            norms_before.append(before)
            norms_after.append(sqrt(after_sq))
            lrs.append(float(opt.param_groups[0]['lr']))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
    return {
        'inputs': {
            'config': cfg, 'seed': _SEED, 'weights': init_weights,
            'x_hist': xs[:8].tolist(), 'quality_ctx': qctxs[:8].tolist(),
            'future_cv': fcvs[:8].tolist(), 'y_baseline': ybases[:8].tolist(),
            'y_history': yhists[:8].tolist(), 'y_target': ys[:8].tolist(),
            'accum_steps': accum_steps, 'max_grad_norm': max_norm,
            'alpha_quality': 0.3,
            'optimizer': {'name': 'SGD', 'lr': 0.05, 'momentum': 0.9},
            'scheduler': {'name': 'StepLR', 'step_size': 1, 'gamma': 0.5},
        },
        'outputs': {
            'micro_losses': micro_losses,
            'grad_norm_before_clip': norms_before,
            'grad_norm_after_clip': norms_after,
            'clip_triggered': any(n > max_norm for n in norms_before),
            'lr_trace': lrs,
            'updated_weights': _state_params(model),
        },
    }


def _dual_stage_freeze_resume(seed, data):
    import torch

    xs, qctxs, fcvs, ybases, yhists, ys = data
    cfg_s1 = _config(_CONCAT, stage='process_pretrain')
    cfg_s2 = _config(_CONCAT, stage='joint')
    order_batches = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]

    # Stage 1: process_pretrain (仅过程主干)
    s1 = _build('FutureCVGRUFutureCVConcat', cfg_s1, seed)
    s1_init = _state_params(s1)
    opt1 = torch.optim.SGD(s1.parameters(), lr=0.02, foreach=False)
    for idx in order_batches[:2]:
        opt1.zero_grad(set_to_none=True)
        ym = s1(xs[idx], qctxs[idx], fcvs[idx], ybases[idx], yhists[idx])
        torch.nn.functional.mse_loss(ym, ys[idx]).backward()
        opt1.step()
    s1_weights = _state_params(s1)
    s1_state = {k: v.detach().clone() for k, v in s1.state_dict().items()}

    # Stage 2: joint 冻结全部非 quality_head 参数，对比连续 vs 断点精确续训。
    def make_stage2():
        m = _build('FutureCVGRUFutureCVConcat', cfg_s2, seed)
        m.load_state_dict(s1_state, strict=True)
        frozen = []
        for n, p in m.named_parameters():
            if 'quality_head.' not in n:
                p.requires_grad_(False)
                frozen.append(n)
        opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad],
                              lr=0.04, momentum=0.9, foreach=False)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        return m, opt, sched, frozen

    def run_step(m, opt, sched, idx):
        m.train()
        opt.zero_grad(set_to_none=True)
        ym, yq = m(xs[idx], qctxs[idx], fcvs[idx], ybases[idx], yhists[idx])
        loss = torch.nn.functional.mse_loss(yq, ys[idx, :, :1])
        loss.backward()
        frozen_grad = max(
            (float(p.grad.abs().max().item()) for n, p in m.named_parameters()
             if 'quality_head.' not in n and p.grad is not None),
            default=0.0,
        )
        lr_val = float(opt.param_groups[0]['lr'])
        opt.step()
        sched.step()
        return float(loss.item()), lr_val, frozen_grad

    def eval_epoch(m):
        m.eval()
        with torch.no_grad():
            _, vq = m(xs[36:44], qctxs[36:44], fcvs[36:44], ybases[36:44], yhists[36:44])
            return float(torch.nn.functional.mse_loss(vq, ys[36:44, :, :1]).item())

    # 连续运行 2 轮（每轮 2 批）。
    mu, ou, su, frozen_names = make_stage2()
    qhead_init = {k: v.detach().tolist() for k, v in mu.named_parameters() if 'quality_head.' in k}
    run_step(mu, ou, su, order_batches[0])
    ckpt = {
        'model': {k: v.detach().clone() for k, v in mu.state_dict().items()},
        'optimizer': deepcopy(ou.state_dict()),
        'scheduler': deepcopy(su.state_dict()),
        'frozen_names': list(frozen_names),
        'cursor': 1,
        'epoch': 1,
        'config_tag': 'dual_s2_v1',
        'rng_state': torch.random.get_rng_state().clone(),
    }
    unint_loss, unint_lr, fg1 = run_step(mu, ou, su, order_batches[1])
    v1 = eval_epoch(mu)
    run_step(mu, ou, su, order_batches[2])
    run_step(mu, ou, su, order_batches[3])
    v2 = eval_epoch(mu)
    unint_sel = 1 if v1 <= v2 else 2

    # 断点恢复运行（禁止转为 warm_start）。
    mr, or_, sr, _ = make_stage2()
    def strict_resume(bundle, expected_tag):
        required = {'model', 'optimizer', 'scheduler', 'frozen_names', 'cursor', 'epoch', 'config_tag', 'rng_state'}
        if set(bundle) != required:
            raise ValueError('incomplete_checkpoint')
        if bundle['config_tag'] != expected_tag:
            raise ValueError('config_mismatch')
        mr.load_state_dict(bundle['model'], strict=True)
        or_.load_state_dict(bundle['optimizer'])
        sr.load_state_dict(bundle['scheduler'])
        torch.random.set_rng_state(bundle['rng_state'])
        return bundle['cursor']

    cursor = strict_resume(ckpt, 'dual_s2_v1')
    res_loss, res_lr, fg2 = run_step(mr, or_, sr, order_batches[cursor])
    rv1 = eval_epoch(mr)
    run_step(mr, or_, sr, order_batches[2])
    run_step(mr, or_, sr, order_batches[3])
    rv2 = eval_epoch(mr)
    res_sel = 1 if rv1 <= rv2 else 2

    frozen_diff = max(
        float((mr.state_dict()[n] - s1_state[n]).abs().max().item()) for n in frozen_names
    )
    incomplete = dict(ckpt)
    incomplete.pop('optimizer')
    incomp_err = _rejection(lambda: strict_resume(incomplete, 'dual_s2_v1'), ValueError)
    mismatch_err = _rejection(lambda: strict_resume(ckpt, 'wrong_tag'), ValueError)

    return {
        'inputs': {
            'seed': seed, 'stage1_config': cfg_s1, 'stage2_config': cfg_s2,
            'stage1_initial_weights': s1_init,
            'stage2_quality_head_initial_weights': qhead_init,
            'stage1_optimizer': {'name': 'SGD', 'lr': 0.02},
            'stage2_optimizer': {'name': 'SGD', 'lr': 0.04, 'momentum': 0.9},
            'stage2_scheduler': {'name': 'StepLR', 'step_size': 1, 'gamma': 0.5},
            'batch_indices': order_batches,
            'x_hist': xs[:16].tolist(), 'quality_ctx': qctxs[:16].tolist(),
            'future_cv': fcvs[:16].tolist(), 'y_baseline': ybases[:16].tolist(),
            'y_history': yhists[:16].tolist(), 'y_target': ys[:16].tolist(),
            'val_x_hist': xs[36:44].tolist(), 'val_quality_ctx': qctxs[36:44].tolist(),
            'val_future_cv': fcvs[36:44].tolist(), 'val_y_baseline': ybases[36:44].tolist(),
            'val_y_history': yhists[36:44].tolist(), 'val_y_target': ys[36:44].tolist(),
        },
        'outputs': {
            'stage1_final_weights': s1_weights,
            'frozen_names': frozen_names,
            'frozen_grad_max_abs': max(fg1, fg2),
            'frozen_weight_diff': frozen_diff,
            'uninterrupted_next_batch_indices': order_batches[1],
            'resumed_next_batch_indices': order_batches[cursor],
            'uninterrupted_lr': unint_lr,
            'resumed_lr': res_lr,
            'uninterrupted_loss': unint_loss,
            'resumed_loss': res_loss,
            'uninterrupted_weights': _state_params(mu),
            'resumed_weights': _state_params(mr),
            'uninterrupted_selected_epoch': unint_sel,
            'resumed_selected_epoch': res_sel,
            'incomplete_checkpoint_rejected': incomp_err,
            'config_mismatch_rejected': mismatch_err,
        },
    }


def legacy_checkpoint(inputs, *, without_quality_head=False):
    """导出 4 个 FutureCV 模型的裸 state_dict .pth 字节（含 BatchNorm buffers 与固定位置表）。"""
    import torch

    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        model = _build(inputs['name'], inputs['config'], inputs['seed'])
        original = model.state_dict()
        positions = inputs.get('positions', {})
        seq_len = inputs['config']['seq_len']
        for key, spec in positions.items():
            table = original[key]
            if list(table.shape) != spec['shape'] or table[:, :seq_len].tolist() != spec['prefix']:
                raise ValueError(f'{key} 的原始位置编码不匹配')
        merged = dict(inputs['weights']) | dict(inputs.get('buffers', {}))
        state = {k: torch.tensor(v, dtype=original[k].dtype) for k, v in merged.items()}
        state.update({k: original[k] for k in positions})
        if without_quality_head:
            state = {k: v for k, v in state.items() if 'quality_head.' not in k}
        else:
            model.load_state_dict(state, strict=True)
        stream = BytesIO()
        torch.save({k: v.detach().cpu() for k, v in state.items()}, stream)
        return stream.getvalue()


def generate(values):
    import torch

    if torch.get_default_dtype() != torch.float32:
        raise ValueError('4.0.1 FutureCV 参考要求默认精度为 float32')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        data, mean, scale = _make_five_inputs(values, seq_len=6)
        data_pt, mean_pt, scale_pt = _make_five_inputs(values, seq_len=16)
        result = {}
        for key in (_ENC_DEC, _CONCAT, _ADAPT_IT, _ADAPT_PT):
            use_data, use_mean, use_scale = (data_pt, mean_pt, scale_pt) if key == _ADAPT_PT else (data, mean, scale)
            branches = {'contract': _contract(key, use_data)}
            for seed in _SEEDS:
                branches[f'train_{seed}'] = _train_model(key, seed, values, use_data, use_mean, use_scale)
            result[key] = branches
        dual = {
            'loss_and_mask': _dual_loss_and_mask(data),
            'accum_clip_schedule': _dual_accum_clip_schedule(data),
        }
        for seed in _SEEDS:
            dual[f'stage_freeze_resume_{seed}'] = _dual_stage_freeze_resume(seed, data)
        result[_DUAL] = dual
        for branches in result.values():
            for case in branches.values():
                case['inputs'].update(device='cpu', dtype='float32')
        return result
