# Python 接口

## 安装与分层调用

[从源码安装](../README.md#安装-python-cpu-包)或在干净的虚拟环境中用 `python -m pip install "$WHEEL"` 安装对应平台和解释器的 CPU wheel。常规数组和模型只依赖 NumPy。`Dataset.from_arrow` 另需 PyArrow，`from_polars` 还需 Polars。

```python
import numpy as np
import industrytslib_rs as its

token = its.CancelToken(memory_bytes=64 << 20)
values = np.arange(12, dtype=np.float64).reshape(-1, 1)
data = its.Dataset.from_numpy(
    values, time=np.arange(12, dtype=np.int64) * 1000,
    valid=np.ones_like(values, dtype=np.bool_), columns=["v"],
    features=["v"], targets=["v"], history=2, horizon=1,
    step_ms=1000, train_end=6000, validation_end=9000, token=token,
)
batch = next(data.train.batches(32))
stats = data.fit["features"]["v"]
model = its.Ridge.fit(
    batch.inputs, batch.labels, columns=data.features, target_columns=data.targets,
    pred_len=1, mean=[stats["mean"]], scale=[stats["scale"]],
    fit_range=[0, 5], token=token,
)
test = next(data.test.batches(32))
prediction = model.predict(test.inputs, columns=data.features)
print(test.anchors, prediction.shape, token.copies)
```

时间和可见时刻 `available_at` 都用 UTC 毫秒。省略可见时刻表示采样时已经可见。批次保留 `[样本, 时间步, 通道]` 三个轴，历史和标签的无效格填零，以 `valid` 和 `label_valid` 为准。示例没有缺口。有缺口时先按业务规则处理，不能直接把填入的零当作观测。用 `data.save()` 保存训练统计和窗口计划，重载时向相同数据入口传入数据、列序、`step_ms` 和 `state`，不重新拟合。

Ridge 接收 `float64`。训练和推理都按声明的列序交接，已按同一变换标准化的输入须传 `standardized=True`。`Ridge.save` 和 `Ridge.load` 读写 SDK 推理包。DLinear 接收 `float32` 和具名初值，`step` 执行一次无动量 SGD，返回更新前的预测、损失、分解和梯度。更新后的参数由 `parameters()` 读取。`save_inference` 和 `load_inference` 不保存或恢复优化器。两种模型都只写新目录，见[双向互读测试](../tests/python)。

```python
stream = its.Preprocessor("impute_forward_fill", columns=["v"], limit=2)
stream.transform({"v": [7., None]})
restored = its.Preprocessor.loads(stream.dumps())
assert restored.transform({"v": [None, None]})["values"]["v"] == [7., None]
```

`Preprocessor` 按列保存当前工况段的历史。单次处理用 `its.preprocess`。输入字典的键和通过 `**` 传给预处理或数据集工厂的参数名必须是内建 `str`，包括 `online`、`time`、`token` 等显式参数。省略 `columns` 时，按字典插入顺序选择全部列，不调用自定义迭代器。绑定直接读取列名、标量和权重，不生成整份配置文本或临时列名列表。列名按 UTF-8 字节数计费，不在调用方字符串上缓存编码副本。

复制观测前先核对所选列是否齐全、所有列是否等长、追加的结果列是否重名。线性和样条插补启用 `consider_trend=True` 时，须提供严格递增的整数时间轴 `times`，各时刻使用相同的单位。

`None` 和浮点 NaN 含义不同，`missing` 描述输出，`original_missing` 和 `filled` 描述所选输入列。差分保留原列，`order` 指定固定阶，`seasonal_periods` 指定季节周期，不支持自动定阶。居中窗口、整列拟合和读取未来值的插补须传 `online=False`。完整参数见[预处理入口](../crates/its-python/python/industrytslib_rs/preprocess.py)。

参加预处理的观测值、移动平均权重等浮点参数，以及 Ridge 的均值、缩放值和正则系数，传入整数时都须能精确表示为 `float64`。例如，选中列的 `2**53 + 1` 会触发 `DataQualityError`，同一批的其他列也不会推进历史。未选列保留原值。窗口长度、阶数等整数参数不转浮点。在线移动平均遇到 `None` 会清空窗口，下一批按各列还保留的历史和本批长度申请空间。

Ridge 训练和加载的列名、DLinear 的通道名使用普通列表或元组。Ridge 的预测和矩阵转换也接受其他有序序列。DLinear 的权重字典只接受内建 `str` 键。学习率按 `float32` 计算，必须是有限正数，传入整数时不得丢失精度。两种模型对 Python 和 NumPy 整数都按原值核对精度。训练在复制历史和监督前核对优化器、两组窗口和掩码的类型及形状。

`Dataset.from_numpy` 在复制前核对数值、掩码和两个时间轴的类型、对齐和形状。`Dataset.from_arrow` 在打开流前检查窗口长度、分区顺序、时间范围是否可表示，以及输入输出列和时间列是否冲突。训练区必须放得下历史和预测窗口。验证区和测试区须各自放得下预测窗口，严格隔离时还要放得下历史窗口。

新建和重载都会先为最短可行时间段的窗口索引预留空间。即使只有几行观测，跨度大的稀疏序列也可能超出配额。如果连最小索引都放不下，可以调高配额后重用原流。重载时还要先检查保存状态的格式和时间步长。实际时间范围、完整索引所需空间和来源摘要只能在读取快照后核对。

NumPy 输入按整组数组、形状和冻结后的行表预留空间，配额不足时不复制任何数组。Arrow 和 Polars 只能在取到一个批次后确定行数和空值分布。每批在复制时间轴前一并预留数值、有效性掩码、临时列和行表空间。此时若超额，该批已从流中取出，重试须重新提供数据源。

打开 Arrow 流后，先按模式核对列序、数值类型和两个时间字段的单位，再取第一批。`time` 和 `available_at` 各自接受 `int64` 毫秒或能无损转换为毫秒的 `timestamp`。取批期间取消时，不使用返回的批次，也不再取下一批。`Dataset.from_polars` 只接受 `polars.DataFrame`，其他实现 `__arrow_c_stream__` 的对象请用 `Dataset.from_arrow`。

`CancelToken` 共享内存配额和截止时间。计算和等待期间释放 GIL，另一线程可调用 `cancel()`。多个请求共用令牌时会一同取消，需要分别取消时传入不同的令牌。构造参数字典、只读视图或状态字节串时超过截止时间，不会返回迟到的结果。

`used_bytes` 和 `peak_bytes` 统计 Rust 许可，`copies` 按原因列出次数、字节和纳秒。`preprocess_times` 单独记录时间轴快照，`preprocess_columns` 不重复统计时间轴。转换中途失败时，已写入的部分仍计入对应的复制量；复制前拒绝则不记该项。同一请求将数组交给 SDK 不重复收费。

取消数据集请求后，不能再导出 `features`、`targets` 或 `fit`。取消前已取得的列名、统计量和批次视图仍可用。

导入 DLinear 前，配额须能同时容纳权重、参数表和替换最大投影矩阵的临时空间。预测和单步训练先按输入快照、计算和输出交付三个阶段中的最大用量预留空间，不足时不会复制历史、监督或掩码。用另一个令牌调用或保存 Ridge、DLinear 时，该请求要独立容纳模型和工作区。DLinear 更新后仍由原令牌持有模型。

Ridge 拟合和预测在复制窗口前先预留求解或输出空间。预处理在复制观测前先预留结果、掩码和步骤所需的临时空间。异常检测只为选中列保留原表顺序。`Preprocessor.dumps()` 和 `Dataset.save()` 在编码前就为 Rust 缓冲区和 Python 字节串预留两份空间，返回后释放两份临时许可。

取监督批次时，先预留原生批次和转成 NumPy 数值与掩码所需的空间。锚点数组直接移交，不计为复制。配额不足时不推进迭代器，可释放仍持有的视图或用较小的批次重试。

外部数组即使只读也可能存在可写别名，当前入口都要快照，`copy=False` 会报错。返回的 NumPy 视图只读，保留切片也会占用原缓冲区的许可。分层调用的 `IndustryTSError` 保留 `code`、`field`、`origin`、`reason`，不把模块名当作运行任务标识。

## 项目回放与组合接口

当前 CPU 包可直接[回放项目](../README.md#回放同一个项目)，也可[独立求解](#独立求解和批量评价)。`its.run(path, token=token)` 接收 TOML 文件路径，返回普通字典。`manifest` 记录设备及其来源、配额、版本和输入摘要。`outputs` 是本次操作的结果。只有配置了候选搜索才返回非空的 `search`。`token.copies["project_json"]` 记录结果从 Rust 交给 Python 的一次字节复制。解码后的字典由 Python 持有，不计入 Rust 常驻内存。

项目失败时，`IndustryTSError` 保留 `code`、`field`、`origin` 和 `reason`。`stage` 区分配置检查、读取输入、训练、加载、搜索和结果交付等阶段。解析出有效运行标识后，`run_id` 与项目一致。项目尚未解析或标识无效时不填运行标识。SDK 和 CLI 的诊断使用相同字段，缺失的可选项不写入 JSON。

参数错误的 `field` 指向项目中的输入键。例如，移动平均的居中选项报 `parameters.center`，DLinear 的学习率报 `optimizer.lr`。固定初代中，`tol_h` 指等式容差，`H` 指评价矩阵。

### 后续配置和模型接口

下面两节的 `Overrides`、`TrainResult`、`Config`、`Trainer` 和通用模型工厂是目标接口，当前 wheel 尚未提供。

```python
from pathlib import Path
import industrytslib_rs as its

project = Path("ridge.toml")
result = its.run(project, overrides=its.Overrides(device="cpu"))
if isinstance(result, its.TrainResult):
    print(result.run_id, result.metrics)
    model = its.load_model(result.package_path, device="cpu")
    print(model.model_id, model.version, model.capabilities)
```

示例中的 `ridge.toml` 由调用方提供，声明训练任务、数据、时间划分、特征、模型和输出位置。`run(config, *, overrides=None) -> RunResult` 接收 `str | PathLike[str] | Config`，字符串只表示文件路径。`Config.load(path, *, overrides=None)` 和 `run` 共用 Rust 解析器，按默认值、带 `schema_version` 的 TOML、显式 `Overrides` 的顺序合并。未传的字段不覆盖，改训练轮数不连带修改调度器。未知字段、类型错误、冲突及缺失能力在执行前报错。每次运行冻结生效配置、参数来源、实现和模型版本，记录时剔除凭据。

`RunResult` 是按任务区分的结果联合，每种结果都带 `run_id` 和任务类型。`TrainResult` 返回指标和完整写入的候选模型包路径，不自动切换正式版本。`PredictResult` 返回带样本标识的预测批次，求解和决策分开返回。`load_model(path, *, device) -> Model` 只读完整推理包，核对格式、摘要、特征顺序、频率、预处理参数和权重。加载时解析一次版本，后续切换发布指针不改变已有句柄。旧配置和权重须显式转换，不在加载时执行旧项目代码。

### 分开使用数据集、训练器和模型

```python
cfg = its.Config.load("dlinear.toml")
data = its.Dataset.open(cfg)
trainer = its.Trainer.from_config(cfg)
model = its.Model.from_config(cfg)
fit = trainer.fit(model, train=data.train, validation=data.validation)
for batch in data.test.batches(batch_size=64):
    prediction = fit.model.predict(batch.inputs)
    print(prediction.sample_ids, prediction.values.shape)
```

- `Dataset.open` 按配置读取。已有数据可用 `Dataset.from_arrow(table, config=cfg)`、`from_polars(frame, config=cfg)` 或 `from_numpy(values, schema=..., config=cfg)`。数组须显式给出列名、时间和有效性信息。各入口执行相同的[时间划分和可见性检查](数据与性能.md)，`batch.inputs` 不含未来标签。
- `Model.from_config` 创建待训练实例。`Trainer.fit` 只在训练集拟合预处理参数，验证集择优，返回 `FitResult`，含冻结的 `model`、指标和训练记录。推理句柄按包内规则处理输入一次，检查字段、形状、精度及能力。示例中 DLinear 的预测值按 `[批量, 预测步, 目标列]` 排列，不压缩长度为一的轴。测试集仅用于最终评估。
- 用 `fit(..., warm_start=package)` 以指定权重重新开始训练，用 `trainer.resume(checkpoint, data=...)` 恢复完整训练状态。缺少精确续训所需状态时拒绝恢复，不能改作热启动。包与检查点的区别见[模型与实验](模型与实验.md)。

### 独立求解和批量评价

以下问题有两个连续变量、两个最小化目标和一个不等式约束。示例预算是调用参数，不是性能标准。

```python
import numpy as np
from industrytslib_rs import opt

spec = opt.ProblemSpec(
    variables=[opt.Real(-2.0, 2.0), opt.Real(-2.0, 2.0)],
    directions=["min", "min"], n_ineq=1, n_eq=0,
)

def evaluate_batch(batch: opt.CandidateBatch) -> opt.EvaluationBatch:
    x = batch.x
    f = np.column_stack(((x ** 2).sum(axis=1), ((x - 1) ** 2).sum(axis=1)))
    g = x.sum(axis=1, keepdims=True) - 1.0
    return opt.EvaluationBatch(ids=batch.ids, F=f, G=g)

problem = opt.Problem(spec, evaluate_batch=evaluate_batch)
solver = opt.NSGA2(population_size=32)
result = solver.solve(problem, budget=320, seed=7)
print(result.termination, result.archive, result.stats)
```

`Problem.evaluate_batch` 每批调用一次，目标和约束共用计算。连续变量的 `x` 是只读 `float64[N,D]`，混合变量按声明提供有类型的列及枚举字典，不能把大整数转成浮点数。按原目标方向返回有限的 `float64` 矩阵 `F[N,M]`、`G[N,I]`、`H[N,E]`。`G ≤ 0`，等式按约定容差判断。仅零列项可省略。结果必须逐行对应候选 ID，禁止广播、按完成顺序猜测对应关系或用无穷大代替异常。

外部批量评价时，改用同一个 `Solver` 创建独立的 `AskTell` 会话。两段示例各自从零计预算，不接续种群。

```python
with solver.start(spec, budget=320, seed=7) as session:
    while (batch := session.ask()) is not None:
        scores = evaluate_batch(batch)
        session.tell(scores)
    result = session.result()
```

`ask()` 发出带会话、批次和候选标识的批次，只有正常终止才返回 `None`。首版每次只允许一批未结算。Python 绑定的 `tell` 接收整批结果，外部并行评价后按 ID 恢复原序。跨会话、重复、缺行、过期或形状不符的提交整批拒绝，不更新种群。发出时占用预算，命中缓存或取消都不退回。同一事件拒绝重复回传；再次发出相同内容是新事件，另占预算。提前退出上下文取消未完成任务。初始化、额外搜索、档案和计数按[优化与决策](优化与决策.md)执行。

全量接口允许 Python 自定义 `Solver`。工厂按 `ProblemSpec` 和种子创建每次运行独占的策略状态，实现 `ask(limit)` 提议变量、`tell(batch, scores)` 更新状态、`done()` 报告终止。外层会话分配 ID、检查变量和预算、管理取消并生成 `SolveResult`，直接求解也走同一套规则。自定义问题可直接传入，需从配置引用时用 `Registry.register_problem(id, factory)`、`register_solver(id, factory)`，再用 `Runtime(registry=registry).run(config)`。注册时声明参数、能力和版本，使用独立命名空间，重名拒绝，运行中不替换工厂。

同样的注册方式用于数据源、预处理、特征、模型、损失、指标、训练步骤、进化算子和选解策略。事件回调只收只读快照。可训练的 Python 损失须提供对应梯度或接管训练步骤，不能把返回的 NumPy 标量当作可微张量。依赖 Python 回调的任务标明运行条件，不计入 Rust 原生覆盖。目录查询区分已注册、当前可运行和已验证，不加载权重。

### 结果、异常与取消

| 情况 | Python 调用方看到的结果 |
|---|---|
| 达到正常终止条件或用完候选预算 | `SolveResult` 给出终止原因、档案、可行性和统计。不可行候选仅供分析 |
| 决策层完成复核 | `DecisionResult` 区分建议调整、主动保持、无可执行解，附约束判定和原因。无解没有可执行建议，不能沿用旧建议 |
| 配置、数据、模型或执行错误 | 统一基类 `IndustryTSError`，按 Rust 类别映射到 `ConfigurationError`、`DataSourceError`、`DataQualityError`、`ShapeError`、`ModelError`、`DeviceError`、`NumericalError`、`OptimizationError`、`ResourceError`。保留错误码、阶段、任务标识和脱敏上下文 |
| Python 回调抛错 | 停止派发。在调用线程抛出异常，保留原异常和回溯为 `__cause__`，不记为无解。回调和 `tell` 的批次错误都带 `run_id`、`batch_id` 和 `stage`（初代 `initial`，后代 `offspring`）。两批之间的错误不归到上一批 |
| 请求取消或超过时限 | 分别抛 `its.CancelledError`、`its.TimeoutError`，保留诊断信息，不发布半包或返回成功建议。用户中断清理后重抛 `KeyboardInterrupt` |

同步 `run`、分层训练、预测和求解都可传入 `CancelToken`，从另一线程调用 `token.cancel()`。交互求解可调用 `session.cancel()`。取消请求幂等，在读取、批次、训练步、求解迭代和发布前检查。同步等待期间定期检查 Python 信号。

已经启动的 Python 回调须等它安全退出。取消或超时后，首次合法回传仍报告会话记录的停止原因，只计一次工作量，不更新种群。会话因超时停止后再调用 `cancel()`，仍报超时。此前传错事件 ID 不占用这次核算，再次提交同一批则报 `closed`。从 `IndustryTSError.batch_id` 读取批次号，从 `stats` 读取求解统计。没有对应批次或求解统计时，相应字段为 `None`。

问题规格从 Python 复制到求解器的过程中持续占用同一份配额。每个事件 ID 单独计费，释放一个就归还一份。提前退出 `with` 会释放种群和求解工作区。外部仍持有在途事件 ID 时，保留该批核账所需的冻结规格、候选身份和应答额度，直到首次合法回传、释放最后一个在途 ID 或销毁会话。

## GIL 和缓冲区所有权

绑定在持有 GIL 时检查 Python 对象并取得安全的所有权。长时间读取、训练、推理、求解及等待工作线程时用 PyO3 `detach`。跨线程只传可安全共享的自有数据和受管理的回调句柄，不能传借用的 Python 引用或裸指针。回调线程先 `attach`，不持有求解器锁调用 Python，默认每个会话串行调用，返回后先验证并取得结果快照，再继续计算。参见 [PyO3 并行调用](https://github.com/PyO3/pyo3/blob/2e717de77d14bb82238c2eeabfa656221d3f5531/guide/src/parallelism.md#L155-L174)。

| 数据方向 | 交接规则 |
|---|---|
| NumPy 输入和回调返回值 | 调用方须保证交接期间无并发写入或重分配。一般数组先复制成 Rust 独占快照。仅来源能保证底层不可变、生命周期足够且类型、布局、对齐、设备均匹配时才借用。`WRITEABLE=False`、持有 GIL 或 [rust-numpy 只读借用](https://github.com/PyO3/rust-numpy/blob/5ec313275586b77667b6efaabfa05e665074c356/src/borrow/mod.rs#L138-L149)都不能排除别名写入 |
| Arrow 和 Polars 输入 | 经 [Arrow PyCapsule](https://github.com/apache/arrow/blob/99a0ad520f6ddff8066041d06341ba9f0140fd2d/docs/source/format/CDataInterface/PyCapsuleInterface.rst#L101-L116) 的 `__arrow_c_array__` 或 `__arrow_c_stream__` 逐批接收，每个胶囊只消费一次。保留分块、偏移、空值位图和时间单位。校验实际模式及所有者的跨线程读取和释放条件。不能保证不可变性时在交接期复制，需要 Python 的读取或释放操作只在允许的线程附着解释器后执行 |
| Rust 输出和候选视图 | 每批冻结缓冲区，NumPy 只读视图的 [base](https://github.com/PyO3/rust-numpy/blob/5ec313275586b77667b6efaabfa05e665074c356/src/array.rs#L304-L312) 持有所有者，Arrow 按[顶层释放协议](https://github.com/apache/arrow/blob/99a0ad520f6ddff8066041d06341ba9f0140fd2d/docs/source/format/CDataInterface.rst#L608-L633)释放。最后一个视图和设备操作都结束后才可回池。回调返回、下一批开始或任务取消均不能提前复用 |

`copy=False` 表示禁止复制，条件不满足直接报错。默认安全模式允许必要的快照和布局转换，不允许静默改变精度或设备。布尔位打包、分块合并、列转连续矩阵、主机与设备间传输分别记录复制量和耗时。长期保留视图占用内存预算，超限时报资源错误，不能覆盖旧视图。

## 打包和分阶段验收

正式绑定对照要求 `tools/reference` 下的测量脚本及本地依赖与构建提交一致。采集开始和归档前各检查一次，回执的 `measurement_sha256` 记录该提交下测量目录的 Git 树清单摘要，与原生源码和锁文件摘要分开复核。

发行名 `industrytslib-rs`，导入名 `industrytslib_rs`，不占用[原包](https://github.com/bahayonghang/industrytslib/blob/6e4c6938bb58fdf5f7d747aea1da39b2f36c7254/pyproject.toml#L3-L7)或[原命令](https://github.com/bahayonghang/industrytslib/blob/6e4c6938bb58fdf5f7d747aea1da39b2f36c7254/pyproject.toml#L124)。CLI 为 `industryts-rs`。采用 [maturin 混合项目布局](https://github.com/PyO3/maturin/blob/6ed9b9cbd62452aea4f773beb81baa45bc01dbfc/guide/src/project_layout.md#L187-L253)，PyO3 扩展放在 `industrytslib_rs._native`，随包分发公开接口的 `.pyi` 和 `py.typed`。面向常规 CPython 3.12 及以上版本，按已验证的解释器、系统和架构构建 wheel，不以普通 [abi3](https://github.com/PyO3/pyo3/blob/2e717de77d14bb82238c2eeabfa656221d3f5531/guide/src/building-and-distribution.md#L253-L265) 推断自由线程支持。依赖兼容线见[技术选型](技术选型.md)。

CPU 和 CUDA 使用同一发行名，按构建特性互斥发包。默认渠道仅放 CPU，CUDA 通过独立渠道分发带本地版本标识的 wheel。按精确文件和摘要锁定，单个环境只装一种，切换时新建环境。不得用两个不同发行名写入同一个 `_native`，也不靠 extras 替换二进制。导入后可查询构建能力，请求不可用的设备直接报错。

1. P1 在 Windows 和 Linux 的干净 CPU 环境中安装 wheel，验证新旧包共存、类型提示和不装旧包也能独立执行。以同一数据和配置对照 Rust SDK、CLI、Python 高层及分层调用，核对时间窗口、有效性、Ridge 和 DLinear 训练、推理包双向加载及预测。用 NSGA-II 分别跑批回调和 Ask/Tell，检查目标、约束、候选预算及异常路径。
2. P1 还要覆盖可写别名、非连续切片、带空值的分块表、跨批保留视图、回调抛错、迟到提交和取消。分开测绑定、转换和计算开销。确定性结果逐项核对，随机搜索按预设多种子和相同预算比较解集质量。
3. P2 至 P5 随[迁移清单](算法迁移清单.csv)补齐任务能力、扩展协议和对照用例。Linux CUDA 优先验证，Windows CUDA 单独验收。P3 阳泉回转窑影子回放分开验收冻结候选和真实搜索，只输出建议，不向设备写入。P1 样例不代表业务验收或全量覆盖。
