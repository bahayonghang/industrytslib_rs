"""在固定参数和评估态下分开观察训练器隔离、模型本体与误用反例。"""

from contextlib import ExitStack
from types import SimpleNamespace

import torch

from attention_data import forward


@torch.no_grad()
def unsupported_task(model, inputs, x):
    cfg = dict(inputs['config'], task_name=inputs['invalid_task'])
    invalid = type(model)(SimpleNamespace(**cfg), **inputs['kwargs'])
    try:
        invalid(x, None, None, None)
    except ValueError as error:
        if str(error) != f"Unsupported task: {cfg['task_name']}":
            raise
        return type(error).__name__
    raise AssertionError('原模型意外接受未声明任务')


@torch.no_grad()
def mask_probe(model, batch, fill):
    model.eval()
    x, valid = batch[0], batch[-1]
    classification = model.task_name == 'classification'
    hidden = ~valid.unsqueeze(-1) if classification else ~valid

    def predict(value, mask):
        if classification:
            return model(value, mask.float(), None, None).tolist()
        return model(value, batch[2], None, None, mask).tolist()

    altered = x.masked_fill(hidden, fill)
    return dict(masked_baseline=predict(x, valid),
                hidden_changed=predict(altered.masked_fill(hidden, 0), valid),
                exposed_hidden=predict(altered, valid),
                all_visible_mask=predict(x, torch.ones_like(valid)))


def input_backward(trainer, batch):
    trainer.model.eval()
    x = batch[0].detach().requires_grad_()

    def gradient(value):
        _, loss = forward(trainer, (value, *batch[1:]))
        grad, = torch.autograd.grad(loss, x)
        return grad.tolist()

    status = {}
    for mode, value in (('leaf', x), ('nonleaf', x * 1)):
        try:
            result = gradient(value)
        except RuntimeError as error:
            if 'modified by an inplace operation' not in str(error):
                raise
            status[mode] = 'inplace_version'
        else:
            status[mode] = 'ok'
            return {'input_backward': status, 'input_gradient': result}
    # 保留两种原始失败。另行启用 PyTorch 写时复制，只作诊断，不作为原始路径通过。
    with torch.autograd.graph.allow_mutation_on_saved_tensors():
        diagnostic = gradient(x)
    return {'input_backward': status, 'diagnostic_input_gradient': diagnostic}


def _observe(model, hooks, outputs):
    probabilities = outputs['attention_probabilities'] = {}

    def capture(target, key, index=0, transpose=False):
        def observe(module, args):
            value = args[index]
            target[key] = (value.transpose(1, 2) if transpose else value).tolist()
        return observe

    def projection(module, args, result):
        outputs['projected'] = result.transpose(1, 2).tolist()

    def decoder(module, args, result):
        outputs['full_decoder'] = result.tolist()

    hooks.enter_context(model.register_forward_pre_hook(capture(outputs, 'decoder_input', 2)))
    for name, module in model.named_modules():
        if name.endswith('.inner_attention'):
            key = name.removesuffix('.inner_attention')
            hooks.enter_context(module.dropout.register_forward_pre_hook(capture(probabilities, key)))
    if hasattr(model, 'decoder'):
        hooks.enter_context(model.decoder.register_forward_hook(decoder))
    elif hasattr(model, 'patch_embedding'):
        embed = model.patch_embedding
        hooks.enter_context(embed.register_forward_pre_hook(capture(outputs, 'normalized', transpose=True)))
        hooks.enter_context(embed.value_embedding.register_forward_pre_hook(capture(outputs, 'patches')))
        hooks.enter_context(model.head.register_forward_hook(projection))
    else:
        embed = model.enc_embedding
        hooks.enter_context(embed.register_forward_pre_hook(capture(outputs, 'normalized')))
        hooks.enter_context(embed.value_embedding.register_forward_pre_hook(capture(outputs, 'tokens')))
        hooks.enter_context(model.projection.register_forward_hook(projection))


def _decoder(model, batch, delta):
    from industrytslib.models.time_series.utils.masking import TriangularCausalMask

    x, y, xm, ym = batch
    prefix = y.size(1) - model.pred_len
    dec = y.clone()
    dec[:, prefix:] = 0
    changed = ym.clone()
    changed[:, -1, 0] += delta
    last_mark = model(x, xm, dec, changed)
    dec[:, -1, 0] += delta
    last_value = model(x, xm, dec, ym)
    return {'last_decoder_mark': last_mark.tolist(), 'last_decoder_value': last_value.tolist(),
            'causal_mask': TriangularCausalMask(*y.shape[:2]).mask.tolist()}


def _patch(model, config, x, inputs):
    # 同参数、同头宽下改变步幅及历史长度；另一个长度会改变头宽而被原模型拒绝。
    inputs.update(alternate_stride=4, short_length=7, incompatible_length=5,
                  padding_control='replace_replicated_suffix_with_zeros')
    outputs = {}

    def run(key, module, history):
        def observe(_, args):
            outputs[key] = args[0].tolist()
        with module.patch_embedding.value_embedding.register_forward_pre_hook(observe):
            return module(history, None, None, None).tolist()

    embed = model.patch_embedding
    other = type(model)(SimpleNamespace(**config), patch_len=embed.patch_len, stride=inputs['alternate_stride'])
    other.load_state_dict(model.state_dict(), strict=True)
    outputs['changed_stride'] = run('stride_patches', other.eval(), x)
    outputs['short_history'] = run('short_patches', model, x[:, -inputs['short_length']:])
    tail = x.clone()
    tail[:, -1, 0] += inputs['delta']
    outputs['changed_tail'] = model(tail, None, None, None).tolist()

    def wrong_padding(module, args, padded):
        # 仅注入本次反例：保持卷积前的所有真实位置、张量形状和后续原模型计算不变。
        padded[..., args[0].size(-1):] = 0

    with embed.padding_patch_layer.register_forward_hook(wrong_padding):
        outputs['zero_padding'] = model(x, None, None, None).tolist()
    try:
        model(x[:, -inputs['incompatible_length']:], None, None, None)
    except RuntimeError as error:
        if 'mat1 and mat2 shapes cannot be multiplied' not in str(error):
            raise
        outputs['incompatible_length'] = 'head_width_mismatch'
    else:
        raise AssertionError('原模型意外接受与固定预测头宽度不符的块数')
    return outputs


@torch.no_grad()
def probe(trainer, batch):
    x, y, xm, ym = batch
    model = trainer.model.eval()
    prefix = trainer.model_parameter['label_len']
    inputs = {k: v.tolist() for k, v in zip(('x', 'y', 'xm', 'ym'), batch, strict=True)}
    inputs.update(delta=3.0, mark_column=0, permutation=[1, 0], channel_index=[1, 0])
    outputs = {}

    def predict(*args):
        return trainer._process_one_batch_test(model, *args)[0].tolist()

    with ExitStack() as hooks:
        _observe(model, hooks, outputs)
        outputs['baseline'] = predict(*batch)
    future = y.clone()
    future[:, prefix:] += inputs['delta']
    known = y.clone()
    known[:, prefix - 1, 0] += inputs['delta']
    marks = xm.clone()
    marks[:, :, inputs['mark_column']] += inputs['delta']
    one_channel = x.clone()
    t, c = inputs['channel_index']
    one_channel[:, t, c] += inputs['delta']
    outputs['changed_channel'] = predict(one_channel, y, xm, ym)
    outputs['changed_future'] = predict(x, future, xm, ym)
    outputs['changed_prefix'] = predict(x, known, xm, ym)
    outputs['changed_marks'] = predict(x, y, marks, ym)
    outputs['swapped_channels'] = predict(x.flip(-1), y.flip(-1), xm, ym)
    # 直接把目标交给模型是错误调用；环形卷积先于因果注意力。
    outputs['unsafe_decoder'] = model(x, xm, future, ym).tolist()
    if hasattr(model, 'decoder'):
        outputs.update(_decoder(model, batch, inputs['delta']))
    else:
        outputs['without_marks'] = model(x, None, None, None).tolist()
        if hasattr(model, 'patch_embedding'):
            outputs.update(_patch(model, trainer.model_parameter, x, inputs))
    return inputs, outputs
