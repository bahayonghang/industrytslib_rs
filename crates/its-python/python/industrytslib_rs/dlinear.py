"""按批次、时间、通道顺序交接 CPU float32 数据，不自动转换类型或重排列。"""

from . import _native


class DLinear:
    """从具名投影权重创建 DLinear。时间窗口和列序必须与推理包一致。"""

    __slots__ = ("_model",)

    def __init__(
        self,
        *,
        seq_len,
        pred_len,
        moving_avg,
        individual,
        channels,
        weights,
        copy=True,
        token=None,
    ):
        self._model = _native.DLinear(
            (seq_len, pred_len, moving_avg, individual, channels), weights, copy, token
        )

    @classmethod
    def load_inference(
        cls,
        directory,
        *,
        seq_len,
        pred_len,
        moving_avg,
        individual,
        channels,
        token=None,
    ):
        """只读完整推理包，按给定结构核对通道、窗口及投影模式。"""
        instance = cls.__new__(cls)
        instance._model = _native.DLinear.load_inference(
            (seq_len, pred_len, moving_avg, individual, channels), directory, token
        )
        return instance

    def save_inference(self, directory, *, token=None):
        """保存当前权重和结构，不含优化器状态，不覆盖已有目录。"""
        self._model.save_inference(directory, token)

    def parameters(self, *, token=None):
        """按参数名返回当前权重的只读快照。"""
        return self._model.parameters(token)

    def predict(self, x, *, channels, valid=None, copy=True, token=None):
        """返回 [批次, 预测步, 通道] 只读预测；传入掩码时要求所有观测有效。"""
        return self._model.predict((x, valid), channels, copy, token)

    def step(
        self,
        x,
        target,
        *,
        channels,
        lr,
        valid=None,
        target_valid=None,
        copy=True,
        token=None,
    ):
        """全批次均方误差、无动量 SGD。返回更新前的前向分解、损失和梯度。"""
        return self._model.step(
            (x, valid), (target, target_valid), channels, lr, copy, token
        )
