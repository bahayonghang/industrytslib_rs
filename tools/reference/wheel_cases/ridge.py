"""从冻结特征调用已安装的 Ridge 绑定，不读取参考输出或旧模型对象。"""

from time import perf_counter_ns

import industrytslib_rs as its
import numpy as np

_COLUMNS = ["value", "double_value"]


def exercise(name, branch, inputs, *, token, package, scratch):
    if name != "MLTrainer:regressor:Ridge" or branch not in (
        "rank_deficient",
        "joblib_import",
    ):
        raise ValueError("Ridge 规范 ID 或分支不匹配")
    if (branch == "joblib_import") != (package is not None):
        raise ValueError("仅导入分支需要预先核验的原生推理包")
    windows = np.asarray(inputs["windows"], dtype=np.float64)
    targets = np.asarray(inputs["targets"], dtype=np.float64)
    holdout = np.asarray(inputs["holdout"], dtype=np.float64)
    parameters = inputs["parameters"]
    spec = dict(
        columns=_COLUMNS,
        target_columns=_COLUMNS,
        pred_len=parameters["pred_len"],
        **parameters["ml_params"],
    )
    start = perf_counter_ns()
    if package is None:
        # 原样本第二通道为 2*z，使用同一缩放值而非分别标准化两列。
        model = its.Ridge.fit(
            windows,
            targets,
            mean=[inputs["mean"], 2 * inputs["mean"]],
            scale=[inputs["scale"]] * 2,
            fit_range=inputs["fit_range"],
            standardized=True,
            token=token,
            **spec,
        )
    else:
        model = its.Ridge.load(package, seq_len=windows.shape[1], token=token, **spec)

    prediction = model.predict(
        windows, columns=_COLUMNS, standardized=True, original_units=False
    )
    test = model.predict(holdout, columns=_COLUMNS, standardized=True)
    design = model.design(windows, columns=_COLUMNS, standardized=True)
    labels = model.labels(targets, target_columns=_COLUMNS, standardized=True)
    coefficients, intercept = model.coefficients, model.intercept
    call_ns = perf_counter_ns() - start
    outputs = {
        "design": design.tolist(),
        "labels": labels.tolist(),
        "coefficients": coefficients.tolist(),
        "intercept": intercept.tolist(),
        "prediction": prediction.reshape(len(windows), -1).tolist(),
        "holdout_first_channel": test[:, :, 0].tolist(),
    }

    # 单独计量重载和反例，不让它们占用原调用的配额或复制统计。
    check = its.CancelToken()
    path = scratch / "ridge"
    model.save(path, package_id="ridge", token=check)
    restored = its.Ridge.load(path, seq_len=windows.shape[1], token=check, **spec)
    actual = restored.predict(holdout, columns=_COLUMNS, standardized=True)
    if (
        not np.array_equal(actual, test)
        or actual.dtype != np.float64
        or actual.flags.writeable
    ):
        raise AssertionError("Ridge 重载预测的数值、精度或只读约束不符")
    try:
        restored.predict(holdout, columns=_COLUMNS[::-1], standardized=True)
    except its.IndustryTSError as exc:
        if exc.code != "invalid_ridge" or exc.field != "columns":
            raise
        return outputs, exc.code, call_ns
    raise AssertionError("Ridge 接受了顺序不符的输入列")
