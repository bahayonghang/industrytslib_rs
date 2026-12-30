"""用安装的 wheel 采集 DLinear 前向、反向、更新和独立重载。"""

from time import perf_counter_ns

import industrytslib_rs as its
import numpy as np


def _values(array):
    if array.dtype != np.float32 or array.flags.writeable:
        raise AssertionError("DLinear 应返回只读 float32 张量")
    return array.tolist()


def exercise(name, branch, inputs, *, token, package, scratch):
    cfg = inputs["config"]
    projection = "individual" if inputs["individual"] else "shared"
    channels = inputs["channels"]
    if (
        name != "time_series:forecasting:DLinear"
        or package is not None
        or branch != f"{projection}_{cfg['seq_len']}"
        or cfg["seq_len"] not in (7, 8)
        or cfg["task_name"] != "short_term_forecast"
        or cfg["enc_in"] != len(channels)
        or inputs["device"] != "cpu"
        or inputs["dtype"] != "float32"
        or inputs["loss"] != "mse_mean"
        or inputs["optimizer"]["name"] != "SGD"
        or any(
            inputs[key] is not None
            for key in ("x_mark_enc", "x_dec", "x_mark_dec", "mask")
        )
    ):
        raise ValueError("DLinear 规范 ID、分支或训练协议不符")
    config = {
        "seq_len": cfg["seq_len"],
        "pred_len": cfg["pred_len"],
        "moving_avg": cfg["moving_avg"],
        "individual": inputs["individual"],
        "channels": channels,
    }
    weights = {
        key: np.asarray(value, np.float32) for key, value in inputs["weights"].items()
    }
    x = np.asarray(inputs["x"], np.float32)
    valid = np.asarray(inputs["valid"], np.bool_)
    target = np.asarray(inputs["target"], np.float32)
    target_valid = np.asarray(inputs["target_valid"], np.bool_)
    start = perf_counter_ns()
    model = its.DLinear(**config, weights=weights, token=token)
    result = model.step(
        x,
        target,
        channels=channels,
        valid=valid,
        target_valid=target_valid,
        lr=inputs["optimizer"]["lr"],
    )
    parameters = model.parameters()
    updated = model.predict(x, channels=channels, valid=valid)
    call_ns = perf_counter_ns() - start
    outputs = {"loss": result.pop("loss")}
    outputs["gradients"] = {
        key: _values(value) for key, value in result.pop("gradients").items()
    }
    outputs.update({key: _values(value) for key, value in result.items()})
    outputs["updated_weights"] = {key: _values(value) for key, value in parameters.items()}
    outputs["updated_prediction"] = _values(updated)
    directory = scratch / "dlinear"
    check = its.CancelToken()
    model.save_inference(directory, token=check)
    restored = its.DLinear.load_inference(directory, **config, token=check)
    reloaded = restored.predict(x, channels=channels, valid=valid)
    if not np.array_equal(updated, reloaded):
        raise AssertionError("DLinear 重载后预测改变")
    outputs["reloaded_prediction"] = _values(reloaded)

    # 保持数值和形状不变，只交换列名；反例不计入原始计算的复制与工作区。
    try:
        restored.predict(x, channels=channels[::-1], token=its.CancelToken())
    except its.ShapeError as exc:
        if exc.code != "invalid_shape" or exc.field != "channels":
            raise
        return outputs, exc.code, call_ns
    raise AssertionError("DLinear 未拒绝同形但列序不符的窗口")
