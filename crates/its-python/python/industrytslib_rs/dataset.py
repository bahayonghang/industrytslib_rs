"""单段监督窗口，构建、拟合、冻结和重载均由 Rust 数据集 SDK 执行。

三个入口均须按原始顺序声明 columns，另以 features、targets 指定模型列序。
step_ms、train_end 和 validation_end 均为毫秒，分区按标签区间右开切分，
严格隔离历史用 strict=True；standardize=True 使用 SDK 的训练前缀及冻结统计量。
重载时保留相同的数据、时间、掩码、columns、step_ms，用 state=data.save()
替代 features、targets、history、horizon、train_end、validation_end 及可选项。

NumPy 使用 float64 矩阵、同形 bool 有效掩码和 int64 UTC 毫秒向量。
Arrow/Polars 的 time 和可选 available_at 指明时间字段，timestamp 按物理 UTC
刻度、int64 按毫秒读取。其余字段须与 columns 逐一对应，空值来自 Arrow 位图。
未声明 available_at 表示采样时即可见。禁止交接期间并发写入；不支持 copy=False。
"""

from . import _native

Dataset = _native.Dataset
DatasetPartition = _native.DatasetPartition
DatasetBatch = _native.DatasetBatch

__all__ = ["Dataset", "DatasetBatch", "DatasetPartition"]
