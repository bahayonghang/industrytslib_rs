"""从 4.0.1 的预处理入口采集对照；模式是使用范围，不是上游实参。"""

from datetime import UTC, datetime, timedelta
from math import isfinite, isnan


def _snapshot(frame) -> dict:
    # JSON 不保留对象键序；另存列序和类型。NaN 也算缺失，但保留它与 null 的区别。
    values = frame.to_dict(as_series=False)
    missing = {}
    nan_indices = {}
    for name, column in values.items():
        for i, value in enumerate(column):
            if isinstance(value, datetime):
                column[i] = value.isoformat()
            elif isinstance(value, float) and not isfinite(value):
                if not isnan(value):
                    raise ValueError(f"{name} 第 {i} 行出现无穷值")
                nan_indices.setdefault(name, []).append(i)
                column[i] = None
        missing[name] = [v is None for v in column]
    return {
        "columns": frame.columns,
        "dtypes": [str(dtype) for dtype in frame.dtypes],
        "values": values,
        "missing": missing,
        "nan_indices": nan_indices,
    }


def generate(values: list[float]) -> dict[str, dict]:
    import polars as pl
    from industrytslib.utils import ts_process as ts

    start = datetime(2000, 1, 1, tzinfo=UTC)
    times = [start + timedelta(minutes=i) for i in range(len(values))]
    # 固定位置加入脉冲，避免平稳片段使二阶、季节差分退化；不从未来估计幅度。
    signal = values.copy()
    for i in range(6, len(signal), 11):
        signal[i] += 3.0
    other = values.copy()
    other[2] = None
    full = pl.DataFrame({"DateTime": times, "signal": signal, "other": other})
    gapped = signal.copy()
    for i in (0, 1, 4, 5, *range(18, 26), -2, -1):
        gapped[i] = None
    gaps = full.with_columns(pl.Series("signal", gapped))
    base = {"time_column": "DateTime"}
    records = {}

    def capture(name, branch, scope, frame, entrypoint, *, constructor=base, **parameters):
        parameters.setdefault("columns", ["signal"])
        record = records.setdefault(f"direct:preprocess:{name}", {"inputs": {}, "outputs": {}})
        record["inputs"][branch] = {
            "mode": scope,
            "entrypoint": f"{entrypoint.__module__}.{entrypoint.__qualname__}",
            "constructor": constructor,
            "parameters": parameters,
            **_snapshot(frame),
        }
        result = entrypoint(frame, **parameters)
        if name == "series_difference":
            result, info = result
            if info["summary"]["successful_difference"] != len(parameters["columns"]):
                raise RuntimeError(info["columns"])
            output = {**_snapshot(result), "info": info}
        else:
            output = _snapshot(result)
        record["outputs"][branch] = output
        return output

    # 禁用按整段缺失比例跳列，否则未来缺口能改变前向填充的历史结果。
    impute = {**base, "missing_threshold": 1.0}
    forward = ts.ForwardFillHandler(**impute).handle_missing_values
    for branch, limit in (("limited", 2), ("unlimited", None)):
        capture("impute_forward_fill", branch, "online", gaps, forward,
                constructor=impute, limit=limit)

    # 同一缺口的第 2 个采样时刻向后移动半分钟，区分时间插值与按行插值。
    irregular_times = times.copy()
    irregular_times[5] += timedelta(seconds=30)
    irregular = gaps.with_columns(pl.Series("DateTime", irregular_times))
    linear = ts.LinearInterpolationHandler(**impute).handle_missing_values
    for branch, trend in (("time", True), ("row", False)):
        output = capture("impute_linear", branch, "offline", irregular, linear,
                         constructor=impute, consider_trend=trend, limit_direction="both", limit=None)
        if trend and 0 not in output["nan_indices"].get("signal", []):
            raise RuntimeError("时间插值未返回预期的边界 NaN，请检查上游是否回退到按行插值")

    spline = ts.SplineInterpolationHandler(**impute).handle_missing_values
    for branch, frame in (("cubic", gaps), ("insufficient", gaps.head(6))):
        output = capture("impute_spline", branch, "offline", frame, spline,
                         constructor=impute, smoothing_factor=0.0, degree=3, consider_trend=True)
        if branch == "cubic" and any(output["missing"]["signal"]):
            raise RuntimeError("样条插补未完成外推，请检查上游是否回退到线性插值")

    difference = ts.DifferenceProcessor(**base).difference
    for branch, order, seasonal, period in (
        ("first", 1, False, 4),
        ("second", 2, False, 4),
        ("seasonal", 2, True, 4),
        ("period_one", 2, True, 1),
    ):
        capture("series_difference", branch, "online", full, difference,
                order=order, seasonal=seasonal, seasonal_periods=period)

    moving = ts.MovingAverageSmoothing(**base).smooth
    for method, weights in (("simple", None), ("weighted", [1.0, 1.0, 2.0])):
        capture("smooth_moving_average", method, "online", full, moving,
                method=method, window_size=3, center=False, weights=weights, min_periods=None)
    capture("smooth_moving_average", "exponential", "online", full, moving,
            method="exponential", alpha=0.5, adjust=True)

    # 检测器拟合整列，只作离线对照。给平坦测点叠加小幅阶梯，避免尖峰被零跨度分支跳过。
    spikes = [v + (i % 7) * 0.25 for i, v in enumerate(signal)]
    span = max(spikes) - min(spikes) + 1.0
    spikes[0] -= 20 * span
    spikes[len(spikes) // 2] += 20 * span
    spikes[-1] -= 20 * span
    spikes[4] = None
    anomalies = full.with_columns(pl.Series("signal", spikes))
    edges = full.head(9).with_columns(
        pl.Series("signal", [-4.0, -3.0, 0.0, 0.0, 1.0, 2.0, 2.0, 5.0, 6.0]),
        pl.Series("boundary", [-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, None]),
        pl.lit(7.0).alias("constant"),
    )
    for name, detect, options in (
        ("outlier_iqr", ts.IQROutlierDetector(**base).detect, {"iqr_factor": 1.5}),
        ("outlier_zscore", ts.ZScoreOutlierDetector(**base).detect, {"threshold": 2.0}),
    ):
        capture(name, "spikes", "offline", anomalies, detect, **options)
        capture(name, "edges", "offline", edges, detect,
                columns=["signal", "boundary", "constant"], **options)

    median = ts.MedianSmoothing(**base).smooth
    for branch, frame, size, center in (
        ("odd", full, 3, False),
        ("even", full, 4, False),
        ("gaps", gaps, 3, False),
        ("centered", full, 3, True),
    ):
        capture("smooth_median", branch, "offline" if center else "online", frame, median,
                window_size=size, center=center, min_periods=None)

    quantile = ts.QuantileSmoothing(**base).smooth
    capture("smooth_quantile", "linear", "online", full, quantile,
            window_size=4, quantile=0.25, interpolation="linear", center=False, min_periods=2)
    capture("smooth_quantile", "centered", "offline", full, quantile,
            window_size=3, quantile=0.25, interpolation="higher", center=True, min_periods=None)

    gaussian = ts.GaussianKernelSmoothing(**base).smooth
    capture("smooth_gaussian_kernel", "three", "offline", full.head(3), gaussian, bandwidth=1.0)
    loess = ts.LOESSSmoothing(**base).smooth
    savgol = ts.SavitzkyGolaySmoothing(**base).smooth
    capture("smooth_savgol", "short", "offline", full.head(4), savgol,
            window_length=5, polyorder=2, mode="interp")
    smoothing = ts.SplineSmoothing(**base).smooth
    for branch, frame in (("full", full), ("gaps", gaps)):
        capture("smooth_gaussian_kernel", branch, "offline", frame, gaussian, bandwidth=1.5)
        capture("smooth_loess", branch, "offline", frame, loess, frac=0.09, it=3, delta=0.0)
        capture("smooth_savgol", branch, "offline", frame, savgol,
                window_length=5, polyorder=2, mode="interp")
        output = capture("smooth_spline", branch, "offline", frame, smoothing,
                         smoothing_factor=4.0, degree=3)
        if output["values"]["signal"] == (signal if branch == "full" else gapped):
            raise RuntimeError("样条平滑原样返回，请检查上游拟合失败日志")
    return records
