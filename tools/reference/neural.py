"""采集固定 CPU 短序列的 4.0.1 数值对照；不读取训练检查点。"""

from contextlib import ExitStack
from types import SimpleNamespace


_SEED = 401
_LR = 0.0001


def _lists(tensors):
    result = {}
    for name, value in tensors.items():
        if not value.isfinite().all():
            raise ValueError(f"参考张量 {name} 超出 float32 有限范围")
        result[name] = value.detach().tolist()
    return result


def _inputs(parameters, x, target):
    return {
        "device": "cpu", "dtype": "float32", "seed": _SEED,
        "channels": ["lag_1", "current"], "x": x.tolist(), "target": target.tolist(),
        "valid": x.isfinite().tolist(), "target_valid": target.isfinite().tolist(),
        "loss": "mse_mean", "optimizer": {"name": "SGD", "lr": _LR},
        "weights": _lists(parameters),
    }


def _step(parameters, x, prediction, target):
    import torch

    optimizer = torch.optim.SGD(parameters.values(), lr=_LR, foreach=False)
    loss = torch.nn.functional.mse_loss(prediction, target, reduction="mean")
    if not loss.isfinite():
        raise ValueError("参考损失超出 float32 有限范围")
    loss.backward()
    gradients = _lists({name: p.grad for name, p in parameters.items()})
    optimizer.step()
    return {
        **_lists({"prediction": prediction, "input_gradient": x.grad}),
        "loss": loss.item(), "gradients": gradients,
        "updated_weights": _lists(parameters),
    }


def _dlinear(sequence):
    import torch
    from industrytslib.models.time_series.forecasting.linear.DLinear import DLinear

    inputs, outputs = {}, {}
    for length in (7, 8):
        config = SimpleNamespace(task_name="short_term_forecast", seq_len=length,
                                 moving_avg=3, pred_len=2, enc_in=2)
        for individual in (False, True):
            name = f"{'individual' if individual else 'shared'}_{length}"
            torch.random.default_generator.manual_seed(_SEED)
            model = DLinear(config, individual=individual)
            parameters = dict(model.named_parameters())
            # 默认均值权重会掩盖分支互换和列错位，用可复现的非对称小权重。
            with torch.no_grad():
                for parameter in parameters.values():
                    parameter.uniform_(-0.25, 0.25)
            x = sequence[:, -length - 2:-2].requires_grad_()
            target = sequence[:, -2:]
            inputs[name] = {
                **_inputs(parameters, x, target), "config": vars(config), "individual": individual,
                "x_mark_enc": None, "x_dec": None, "x_mark_dec": None, "mask": None,
            }
            traces = {}
            projections = {"seasonal_projection": [], "trend_projection": []}

            def collect_pool_input(module, args):
                traces["padded"] = args[0].transpose(1, 2)

            def collect_decomposition(module, args, result):
                traces["residual"], traces["trend"] = result

            with ExitStack() as hooks:
                decomp = model.decompsition
                hooks.enter_context(decomp.moving_avg.avg.register_forward_pre_hook(collect_pool_input))
                hooks.enter_context(decomp.register_forward_hook(collect_decomposition))
                for key, layer in zip(projections, (model.Linear_Seasonal, model.Linear_Trend), strict=True):
                    for linear in layer if individual else (layer,):
                        hooks.enter_context(linear.register_forward_hook(
                            lambda module, args, result, key=key: projections[key].append(result)
                        ))
                prediction = model(x, None, None, None)
            for key, parts in projections.items():
                traces[key] = torch.stack(parts, dim=-1) if individual else parts[0].transpose(1, 2)
            outputs[name] = {**_lists(traces), **_step(parameters, x, prediction, target)}
            with torch.no_grad():
                updated = model(x, None, None, None)
                reloaded = DLinear(config, individual=individual)
                reloaded.load_state_dict(model.state_dict())
                restored = reloaded(x, None, None, None)
                torch.testing.assert_close(updated, restored, rtol=0, atol=0)
                outputs[name].update(_lists({"updated_prediction": updated, "reloaded_prediction": restored}))
    return {"inputs": inputs, "outputs": outputs}


def _scan_block(scan, args, carry):
    """观测原扫描送往读出的状态；只有续块把零初态替换成上块末态。"""
    import torch
    from torch.overrides import TorchFunctionMode

    u, _, a, _, _, _ = args
    batch, length, channels = u.shape
    shape = (batch, channels, a.shape[1])

    class Observer(TorchFunctionMode):
        def __init__(self):
            super().__init__()
            self.initial = None
            self.states = []

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if kwargs is None:
                kwargs = {}
            if func is torch.zeros:
                if self.initial is not None or tuple(args[0]) != shape:
                    raise RuntimeError("扫描初态分配次数或形状不符")
                self.initial = func(*args, **kwargs) if carry is None else carry
                return self.initial
            if self.initial is not None and func is torch.einsum:
                state = args[1]
                if state.shape != shape:
                    raise RuntimeError("扫描的逐步状态形状不符")
                state.retain_grad()
                self.states.append(state)
            return func(*args, **kwargs)

    with Observer() as observer:
        result = scan(*args)
    if observer.initial is None or len(observer.states) != length or result.shape != u.shape:
        raise RuntimeError("未完整观测到原库扫描的初态、逐步状态和输出")
    return observer.initial, observer.states, result


def _scan_run(mixer, x, target, parameters, lengths):
    import torch

    with torch.no_grad():
        baseline = mixer.ssm(x)
    scan = mixer.selective_scan
    states, starts, scan_inputs = [], [], {}

    def observe(u, delta, A, B, C, D):
        if scan_inputs:
            raise RuntimeError("原库单次 ssm 重复调用了扫描")
        scan_inputs.update(u=u, delta=delta, A=A, B=B, C=C, D=D)
        for tensor in scan_inputs.values():
            tensor.retain_grad()
        outputs = []
        offset = 0
        for length in lengths:
            span = slice(offset, offset + length)
            args = (u[:, span], delta[:, span], A, B[:, span], C[:, span], D)
            initial, block, result = _scan_block(scan, args, states[-1] if states else None)
            starts.append(initial)
            states.extend(block)
            outputs.append(result)
            offset += length
        return torch.cat(outputs, dim=1) if len(outputs) > 1 else outputs[0]

    # 包装仅限这个实例的一次调用；投影、步长、递推和跳接均执行原库实现。
    mixer.selective_scan = observe
    try:
        prediction = mixer.ssm(x)
    finally:
        del mixer.selective_scan
    if len(states) != x.size(1) or len(starts) != len(lengths):
        raise RuntimeError("扫描未覆盖固定短序列")
    torch.testing.assert_close(prediction, baseline, rtol=0, atol=0)
    # D 在 float32 下就是参数本身，必须先固化前向实参再原地更新。
    result = {"scan_inputs": _lists(scan_inputs)}
    result.update(_step(parameters, x, prediction, target))
    result["scan_gradients"] = _lists({name: value.grad for name, value in scan_inputs.items()})
    result.update(_lists({
        "block_initial_states": torch.stack(starts, dim=1),
        "states": torch.stack(states, dim=1),
        "state_gradients": torch.stack([s.grad for s in states], dim=1),
        "final_state": states[-1],
    }))
    return starts[0].tolist(), result


def _mamba(sequence):
    import torch
    from industrytslib.models.time_series.forecasting.state_space.MambaSimple import MambaBlock

    config = SimpleNamespace(d_model=2, d_ff=3, d_conv=2)
    dimensions = {"d_inner": 2, "dt_rank": 1}
    lengths = [3, 2, 2]
    # 按可见窗口缩放，下一分钟只作监督，避免原单位的量级主导递推。
    scale = max(1.0, sequence[:, -8:-1].abs().max().item())
    window = sequence[:, -8:] / scale
    target = window[:, 1:]
    outputs = {}
    for key, blocks in (("whole", [7]), ("chunk_diagnostic", lengths)):
        torch.random.default_generator.manual_seed(_SEED)
        mixer = MambaBlock(config, **dimensions)
        # 仅冻结 ssm 参与训练的参数，不含未执行的卷积和外围投影。
        parameters = {
            name: p for name, p in mixer.named_parameters()
            if name in ("A_log", "D") or name.startswith(("dt_proj.", "x_proj."))
        }
        x = window[:, :-1].requires_grad_()
        if key == "whole":
            inputs = {
                **_inputs(parameters, x, target), "config": vars(config), **dimensions,
                "scope": "MambaBlock.ssm/selective_scan", "scale": scale,
                "chunk_lengths": lengths, "chunk_mode": "diagnostic_injected_carry",
            }
        initial, outputs[key] = _scan_run(mixer, x, target, parameters, blocks)
        if key == "whole":
            inputs["initial_state"] = initial
    for field in ("states", "state_gradients", "prediction", "input_gradient"):
        torch.testing.assert_close(outputs["whole"][field], outputs["chunk_diagnostic"][field],
                                   rtol=0, atol=0)
    return {"inputs": inputs, "outputs": outputs}


def generate(values: list[float]) -> dict[str, dict]:
    import torch

    if torch.get_default_dtype() != torch.float32:
        raise ValueError("4.0.1 参考要求默认精度为 float32")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            series = torch.tensor(values, dtype=torch.float32)
            if series.shape != (64,) or not series.isfinite().all():
                raise ValueError("需要连续 64 分钟的有限单通道值")
            sequence = series.unfold(0, 2, 1).unsqueeze(0)
            return {
                "time_series:forecasting:DLinear": _dlinear(sequence),
                "time_series:forecasting:MambaSimple": _mamba(sequence),
            }
    finally:
        torch.set_num_threads(threads)
