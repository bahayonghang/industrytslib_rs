"""CPU float64 Ridge：按样本、时间、通道交接窗口，列序由调用方显式声明。"""

from . import _native


class Ridge:
    """调用 fit 训练或 load 加载，只使用 Rust 的标准化状态与回归模型。"""

    __slots__ = ("_model",)

    def __new__(cls):
        raise TypeError("请使用 Ridge.fit 或 Ridge.load")

    @classmethod
    def fit(
        cls,
        windows,
        targets,
        *,
        columns,
        target_columns,
        pred_len,
        mean,
        scale,
        fit_range,
        alpha=1.0,
        fit_intercept=True,
        solver="svd",
        standardized=False,
        copy=True,
        token=None,
    ):
        """按训练区的均值、缩放值和半开区间拟合。标签仅取末尾 pred_len 步。

        两个输入均为三维 float64 数组；已在同一空间标准化时传 standardized=True。
        目标列可按任意顺序选取输入列的子集。
        """
        instance = object.__new__(cls)
        instance._model = _native.Ridge.fit(
            windows,
            targets,
            (columns, target_columns, pred_len, alpha, fit_intercept, solver),
            (mean, scale, fit_range),
            standardized,
            copy,
            token,
        )
        return instance

    @classmethod
    def load(
        cls,
        path,
        *,
        columns,
        target_columns,
        seq_len,
        pred_len,
        alpha=1.0,
        fit_intercept=True,
        solver="svd",
        token=None,
    ):
        """只读原生推理目录，逐项核验结构、列序和载荷摘要，不解析旧模型对象。"""
        instance = object.__new__(cls)
        instance._model = _native.Ridge.load(
            path,
            seq_len,
            (columns, target_columns, pred_len, alpha, fit_intercept, solver),
            token,
        )
        return instance

    def save(self, path, *, package_id, token=None):
        """将推理包写入新目录，不覆盖已有版本。"""
        self._model.save(path, package_id, token)

    def predict(
        self,
        windows,
        *,
        columns,
        standardized=False,
        original_units=True,
        copy=True,
        token=None,
    ):
        """返回只读的 [样本, 预测步, 目标列] 数组。输入和输出空间分开指定。"""
        return self._model.predict(
            windows, columns, standardized, original_units, copy, token
        )

    def design(self, windows, *, columns, standardized=False, copy=True, token=None):
        """返回标准化后按时间、输入列展开的只读设计矩阵。"""
        return self._model.matrix(windows, columns, False, standardized, copy, token)

    def labels(
        self, targets, *, target_columns, standardized=False, copy=True, token=None
    ):
        """截取末尾预测步，返回按时间、目标列展开的只读标准化标签矩阵。"""
        return self._model.matrix(
            targets, target_columns, True, standardized, copy, token
        )

    @property
    def coefficients(self):
        """系数只读快照，行对应展开的标签，列对应展开的特征。"""
        return self._model.coefficients

    @property
    def intercept(self):
        """按预测步和目标列展开的截距只读快照。"""
        return self._model.intercept
