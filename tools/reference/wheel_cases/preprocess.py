"""把冻结列快照转换成已安装 wheel 的公开输入，不加载上游实现或参考输出。"""

from datetime import UTC, datetime, timedelta
from math import inf, isnan, nan
from time import perf_counter_ns

import industrytslib_rs as its


def _request(name, inputs):
    constructor = inputs["constructor"]
    time = constructor["time_column"]
    options = inputs["parameters"].copy()
    if name == "impute_forward_fill":
        if constructor["missing_threshold"] != 1.0:
            raise ValueError("前填不能按整列缺失比例跳过")
    elif name in ("impute_linear", "impute_spline"):
        options["missing_threshold"] = constructor["missing_threshold"]
    elif name == "series_difference":
        if not options.pop("seasonal"):
            del options["seasonal_periods"]
    elif name == "smooth_moving_average" and options["method"] != "exponential":
        if options.pop("center") or options.pop("min_periods") is not None:
            raise ValueError("移动平均必须为完整的后向窗口")
        if options["method"] == "simple" and options.pop("weights") is not None:
            raise ValueError("简单平均不接受权重")

    columns = inputs["columns"]
    if (
        len(set(columns)) != len(columns)
        or time not in columns
        or inputs["mode"] not in ("online", "offline")
    ):
        raise ValueError("列或处理模式无效")
    data = {}
    for key, dtype in zip(columns, inputs["dtypes"], strict=True):
        values = inputs["values"][key]
        if [v is None for v in values] != inputs["missing"][key]:
            raise ValueError("冻结缺失掩码与值不一致")
        if key == time:
            continue
        if dtype != "Float64":
            raise ValueError("不是 Float64 测点")
        data[key] = values.copy()
    for key, indices in inputs["nan_indices"].items():
        for i in indices:
            if i < 0 or data[key][i] is not None:
                raise ValueError("冻结 NaN 与空值位不一致")
            data[key][i] = nan
    times = None
    if options.get("consider_trend"):
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        tick = timedelta(microseconds=1)
        times = [(datetime.fromisoformat(t) - epoch) // tick for t in inputs["values"][time]]
    return data, times, options


def _snapshot(inputs, result):
    # 时间轴不参与数值变换，按原位置插回；其余顺序和所有数值掩码均来自绑定。
    time = inputs["constructor"]["time_column"]
    position = inputs["columns"].index(time)
    columns = list(result["values"])
    if columns != list(result["missing"]):
        raise AssertionError("输出值和掩码的列序不同")
    columns.insert(position, time)
    values = {time: inputs["values"][time]}
    missing = {time: inputs["missing"][time], **result["missing"]}
    dtypes = []
    nan_indices = {}
    for key in columns:
        if key == time:
            dtypes.append(inputs["dtypes"][position])
            continue
        column = result["values"][key]
        dtypes.append("Boolean" if isinstance(column[0], bool) else "Float64")
        values[key] = column.copy()
        for row, (value, mask) in enumerate(zip(column, missing[key], strict=True)):
            if value is not None and isnan(value):
                nan_indices.setdefault(key, []).append(row)
                values[key][row] = None
            if (values[key][row] is None) != mask:
                raise AssertionError("绑定输出值与缺失掩码不一致")
    output = {
        "columns": columns,
        "dtypes": dtypes,
        "values": values,
        "missing": missing,
        "nan_indices": nan_indices,
    }
    if "info" in result:
        output["info"] = result["info"]
    return output


def _reload(name, data, times, online, options):
    processor = its.Preprocessor(name, online=online, **options)
    if not online:
        return its.Preprocessor.loads(processor.dumps()).transform(data, times=times)
    # 在窗口内部切开，重载后不再提供前半段。差分统计由尾块返回累计值。
    cut = len(next(iter(data.values()))) // 2
    first = processor.transform({key: values[:cut] for key, values in data.items()})
    restored = its.Preprocessor.loads(processor.dumps())
    tail = restored.transform({key: values[cut:] for key, values in data.items()})
    for field in ("values", "missing", "original_missing", "filled"):
        for key, head in first[field].items():
            head.extend(tail[field][key])
        tail[field] = first[field]
    return tail


def exercise(name, branch, inputs, *, token, package, scratch):
    if not name.startswith("direct:preprocess:") or package is not None:
        raise ValueError("预处理规范 ID 或推理包参数无效")
    name = name.removeprefix("direct:preprocess:")
    data, times, options = _request(name, inputs)
    online = inputs["mode"] == "online"
    start = perf_counter_ns()
    actual = its.preprocess(name, data, online=online, times=times, token=token, **options)
    call_ns = perf_counter_ns() - start
    output = _snapshot(inputs, actual)
    restored = _reload(name, data, times, online, options)
    if _snapshot(inputs, restored) != output or any(
        restored[key] != actual[key] for key in ("original_missing", "filled")
    ):
        raise AssertionError(f"{name}/{branch} 重载后数值、列序、掩码或差分统计不同")
    # 只记录实际掩码；由父进程根据冻结输入和上游输出独立推导真值。
    original, filled = actual["original_missing"], actual["filled"]
    if list(original) != options["columns"] or list(filled) != options["columns"]:
        raise AssertionError("所选列与原始缺失、填补掩码的列序不符")
    output["masks"] = [[key, original[key], filled[key]] for key in original]
    try:
        if online:
            bad = {key: [inf] for key in options["columns"]}
            its.preprocess(name, bad, **options)
        else:
            its.Preprocessor(name, online=True, **options)
    except its.IndustryTSError as exc:
        if exc.code != "invalid_preprocess" or exc.field != ("value" if online else "mode"):
            raise
        return output, exc.code, call_ns
    raise AssertionError(f"{name}/{branch} 未拒绝非法观测或在线未来依赖")
