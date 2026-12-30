"""对等长数值列应用 Rust 预处理步骤；None 与 float('nan') 是不同的输入。"""

from functools import wraps

from . import _native


def _checked_keywords(function):
    # 显式参数绑定也会调用字符串子类的比较方法，必须先检查原始关键字。
    @wraps(function)
    def checked(*args, **kwargs):
        _native.check_preprocess_keywords(kwargs)
        return function(*args, **kwargs)

    return checked


class Preprocessor:
    """每个实例处理一个连续工况段，columns 指定参与运算的列名。

    默认在线，跨 transform 调用保留历史；online=False 时每批为独立整段。
    非因果配置只能离线使用。参数直接命名，不需要提供参考分支或入口：

    - impute_forward_fill: limit 可选；series_difference: order 为固定阶数，
      seasonal_periods 可选，不指定则不做季节差分。
    - smooth_moving_average: method='simple' 或 'weighted' 配 window_size，
      后者可配从旧到新的 weights；'exponential' 配 alpha、adjust。
    - impute_linear 和 impute_spline: missing_threshold、consider_trend；
      线性插补另需 limit_direction，可选 limit；样条另需 degree，可选 smoothing_factor。
    - outlier_iqr: iqr_factor；outlier_zscore: threshold。
    - smooth_median 和 smooth_quantile: window_size、center，可选 min_periods；
      分位数另需 quantile 和 interpolation。
    - smooth_gaussian_kernel: bandwidth；smooth_loess: frac、it、delta；
      smooth_savgol: window_length、polyorder、mode；smooth_spline: degree，可选 smoothing_factor。
    """

    __slots__ = ("_processor",)

    @_checked_keywords
    def __init__(self, name, *, columns, online=True, token=None, **options):
        self._processor = _native.Preprocessor(
            {"name": name, "columns": columns, "online": online, "options": options}, token
        )

    @_checked_keywords
    def transform(self, data, *, times=None):
        """输入为列名到列表的字典；按时间插值须传严格递增、同单位的整数 times。

        values 和 missing 按输出列排列；original_missing 和 filled 按所选输入列排列。
        差分保留原列并返回累计 info；检测追加布尔标识和浮点分数。失败不推进历史。
        """
        return self._processor.transform(data, times)

    def dumps(self):
        """保存步骤、所选列和已提交的在线历史，不保存执行令牌。"""
        return self._processor.dumps()

    @classmethod
    @_checked_keywords
    def loads(cls, state, *, token=None):
        """从 dumps 生成的字节重建并校验步骤和历史。"""
        obj = cls.__new__(cls)
        obj._processor = _native.Preprocessor.loads(state, token)
        return obj


@_checked_keywords
def preprocess(name, data, *, columns=None, online=True, times=None, token=None, **options):
    """对一个独立工况段执行一次 Preprocessor；省略 columns 时处理全部列。"""
    config = {"name": name, "online": online, "options": options}
    if columns is None:
        config["data"] = data
    else:
        config["columns"] = columns
    return _native.Preprocessor(config, token).transform(data, times)
