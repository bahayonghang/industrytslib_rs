"""真实参数更新和内存检查点；只观测实际执行过的张量。"""

from contextlib import ExitStack
from io import BytesIO

import torch

from attention_data import evaluate, forward


def state(model):
    return {name: value.detach().tolist() for name, value in model.named_parameters()}


def buffers(model):
    return {name: value.tolist() for name, value in model.named_buffers() if not name.endswith('.pe')}


def positional(model, cfg):
    # 固定正弦位置表只消费前几个位置。完整表仍在原始 torch.save 检查点中。
    length = cfg['seq_len']
    return {name: {'shape': list(value.shape), 'prefix': value[:, :length].tolist()}
            for name, value in model.named_buffers() if name.endswith('.pe')}


def checkpoint(model):
    stream = BytesIO()
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, stream)
    stream.seek(0)
    return stream


def _capture_layers(model, hooks, layers):
    def capture(name):
        def observe(module, args, output):
            value = output[0] if isinstance(output, tuple) else output
            value.retain_grad()
            layers[name] = value
        return observe

    for name, module in model.named_modules():
        if (name in ('enc_embedding', 'dec_embedding', 'patch_embedding', 'encoder.norm',
                     'decoder.norm', 'decoder.projection', 'head', 'projection') or
                name.rpartition('.')[0] in ('encoder.attn_layers', 'decoder.layers') or
                name.endswith('.inner_attention')):
            hooks.enter_context(module.register_forward_hook(capture(name)))


def _dropout(model, hooks, masks):
    def capture(name):
        def observe(module, args, result):
            if module.training:
                # 零输入也可能被保留。读取实际 dropout 局部导数，不按输出是否为零猜掩码。
                mask, = torch.autograd.grad(result, args[0], torch.ones_like(result), retain_graph=True)
                bits = ''.join('1' if v else '0' for v in mask.flatten().tolist())
                masks.append({'module': name, 'shape': list(mask.shape), 'bits': bits})
        return observe

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Dropout) and module.p:
            hooks.enter_context(module.register_forward_hook(capture(name)))


def _first_step(model, prediction, layers):
    params = dict(model.named_parameters())
    return dict(first_prediction=prediction.detach().tolist(),
                gradients={k: p.grad.tolist() for k, p in params.items() if p.grad is not None},
                unused=[k for k, p in params.items() if p.grad is None],
                layers={k: t.detach().tolist() for k, t in layers.items()},
                layer_gradients={k: t.grad.tolist() for k, t in layers.items()},
                updated_weights=state(model), updated_buffers=buffers(model))


def train(trainer, build, inputs, folds, mean, scale):
    model = trainer.model
    inputs.update(weights=state(model), buffers=buffers(model), positions=positional(model, inputs['config']),
                  dropout_masks=[], batch_size=4, lr=0.005, optimizer='SGD', epochs=2,
                  selection='min_validation_loss_first', shuffle=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=inputs['lr'], foreach=False)
    outputs = dict(batch_losses=[], validation_loss=[], mean=mean.item(), scale=scale.item())
    size = inputs['batch_size']
    best = float('inf')
    with ExitStack() as random_hooks:
        _dropout(model, random_hooks, inputs['dropout_masks'])
        for epoch in range(inputs['epochs']):
            model.train()
            losses = []
            for i in range(0, len(inputs['train']), size):
                batch = tuple(t[i:i + size] for t in folds['train'])
                optimizer.zero_grad(set_to_none=True)
                first = epoch == i == 0
                with ExitStack() as hooks:
                    if first:
                        layers = {}
                        _capture_layers(model, hooks, layers)
                    prediction, loss = forward(trainer, batch)
                losses.append(loss.item())
                loss.backward()
                optimizer.step()
                if first:
                    outputs.update(_first_step(model, prediction, layers))
            outputs['batch_losses'].append(losses)
            if epoch == 0:
                outputs.update(epoch_weights=state(model), epoch_buffers=buffers(model))
            model.eval()
            with torch.no_grad():
                _, loss = forward(trainer, folds['validation'])
            if not torch.isfinite(loss):
                raise ValueError('非有限验证损失')
            outputs['validation_loss'].append(loss.item())
            if loss.item() < best:
                best = loss.item()
                outputs['best_epoch'] = epoch + 1
                # 位置表固定不变，只有参数与 BN 统计量随轮次更新。
                selected = {k: v if k.endswith('.pe') else v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(selected, strict=True)
    with torch.no_grad():
        prediction, _ = forward(trainer, folds['test'])
        outputs.update(evaluate(trainer, folds, prediction, inputs, mean, scale))
        stream = checkpoint(model)
        restored = build().eval()
        restored.load_state_dict(torch.load(stream, weights_only=True, map_location='cpu'), strict=True)
        trainer.model = restored
        reloaded, _ = forward(trainer, folds['test'])
        torch.testing.assert_close(prediction, reloaded, rtol=0, atol=0)
    outputs.update(test_prediction=prediction.tolist(), reloaded_prediction=reloaded.tolist())
    return outputs
