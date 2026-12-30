"""只用已安装包的公开导入检查数据集、模型工厂及预测类型。"""

from collections import UserList
from typing import assert_type

import numpy as np
from industrytslib_rs import CancelToken, Dataset, DatasetBatch, DLinear, Ridge, capabilities
from numpy.typing import NDArray


def consume(
    values: NDArray[np.float64],
    valid: NDArray[np.bool_],
    time: NDArray[np.int64],
    weights: dict[str, NDArray[np.float32]],
) -> None:
    assert_type(capabilities()["devices"], list[str])
    token = CancelToken()
    data = Dataset.from_numpy(
        values, valid=valid, time=time, columns=["x"], step_ms=1000, token=token,
        features=("x",), targets=["x"], history=3, horizon=1,
        train_end=8000, validation_end=12000,
    )
    batch = assert_type(next(data.train.batches(2)), DatasetBatch)
    for cost in token.copies.values():
        assert_type(cost["bytes"], int)
    ridge = Ridge.fit(
        batch.inputs, batch.labels, columns=data.features, target_columns=data.targets,
        pred_len=1, mean=[0.0], scale=[1.0], fit_range=(0, 8),
    )
    assert_type(ridge.predict(batch.inputs, columns=UserList(data.features)), NDArray[np.float64])
    model = DLinear(
        seq_len=3, pred_len=1, moving_avg=3, individual=False,
        channels=("x",), weights=weights,
    )
    x = batch.inputs.astype(np.float32)
    step = model.step(x, batch.labels.astype(np.float32), channels=data.features, lr=0.001)
    assert_type(step["prediction"], NDArray[np.float32])
    assert_type(model.predict(x, channels=("x",)), NDArray[np.float32])
