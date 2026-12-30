# IndustryTSLib Rust 版（Python 4.0.1 迁移基线）

本项目以 [IndustryTSLib 4.0.1](https://github.com/bahayonghang/industrytslib/tree/6e4c6938bb58fdf5f7d747aea1da39b2f36c7254) 为功能目标，计划将全部算法迁移到 Rust。Rust 要能在没有 Python 的环境中独立完成工业时序数据读取、预处理、模型训练、推理和决策优化。Python 通过 PyO3 调用同一套实现。

Rust SDK 可从文件、SQLite、PostgreSQL 和 InfluxDB 读取历史，按已确认的分区位点重建决策窗口。预处理区分离线清洗和在线因果变换。CPU 端可训练和重载 Ridge、DLinear，按验证集选优并[整包发布与回滚](docs/模型与实验.md#打包发布与重载)。独立求解器可处理约束问题。短序列选择性扫描试验不能代表整模型。CLI 默认提供目录查询、配置和模型包清单检查，启用 `project` 后可运行 CPU 回放。

[迁移规格和子任务 #1](https://github.com/bahayonghang/industrytslib_rs/issues/1) 跟踪各项验收。设计见[总体架构与核心接口](docs/架构与接口.md)、[分阶段实施计划](.trellis/work/12-28-industrytslib-rust/task_plan.md)和[领域术语](GLOSSARY.md)。

## 运行 Rust 示例与测试

```sh
cargo test --locked -p its-data -p its-dataset --features its-dataset/files
cargo test --locked -p its-preprocess --all-targets
cargo test --locked -p its-models --features ridge --test ridge --example ridge_reference
cargo test --locked -p its-train --features dlinear --test resume --test step --example dlinear_reference
cargo test --locked -p its-runtime --features 'ridge dlinear' --test selection --test publication
cargo run --release --locked --manifest-path tests/opt-consumer/Cargo.toml
cargo test --locked -p its-nn --all-targets
```

[文件与窗口测试](crates/its-dataset/tests/windows.rs)用两种格式表示同一组乱序、晚到和修订数据。[独立求解示例](tests/opt-consumer/src/main.rs)不依赖模型库。跨语言数值对照另见[复算命令](docs/迁移验收.md#核对原生分支)。

数据库驱动默认关闭。[实库验收](docs/数据与性能.md#实库与分区回放)用本机临时服务和合成修订记录，不接生产库。模型特性也可分别启用，见[模型包与恢复](docs/模型与实验.md#训练和重载两个-cpu-模型)。

## 安装 Python CPU 包

在装有 Rust 工具链的仓库根目录，用常规 CPython 3.12 至 3.15 的虚拟环境执行：

```sh
python -m pip install ./crates/its-python
python -c "import industrytslib_rs as its; print(its.capabilities())"
```

`industrytslib_rs` 不依赖原 Python 包。可从 NumPy、Arrow 流或 Polars 构造监督窗口，调用 13 项预处理，训练和重载 Ridge、DLinear，或用 NSGA-II [逐批评价候选](docs/Python接口.md#独立求解和批量评价)。见[安装与分层调用](docs/Python接口.md#安装与分层调用)和[绑定复算](docs/迁移验收.md#核对已安装的-python-绑定)。

## 回放同一个项目

在仓库根目录运行下列命令，生成一份公开合成项目。生成脚本只提取历史、监督和配置，不取参考答案。两个 Rust 程序运行时都不需要 Python。

```bash
(cd tools/reference && python -B -S - <<'PY'
from pathlib import Path
from evidence import ROOT, encode, load
from project_case import project

row = dict(id="MLTrainer:regressor:Ridge", branch="rank_deficient", scenario="synthetic")
inputs = load(ROOT / "evidence/references/synthetic.json")["items"][row["id"]][row["branch"]]["inputs"]
folder = ROOT / "target/ridge-example"
folder.mkdir(parents=True, exist_ok=True)
(folder / "input.json").write_bytes(encode(inputs).encode())
(folder / "project.toml").write_bytes(project(row, inputs))
PY
)
file=target/ridge-example/project.toml
cargo run --locked -p its-runtime --features project --example project_consumer -- "$file"
cargo run --locked -p its-cli --features project -- run "$file"
python -c 'import sys, industrytslib_rs as its; print(its.run(sys.argv[1]))' "$file"
```

同一份 TOML 可交给 `its_runtime::project::run`、`industryts-rs run` 或已安装的 Python 包。`input` 和 `package` 的相对路径以 TOML 所在目录为准。三端都返回 `manifest`、`outputs` 和 `search`。示例分别训练、保存并重载两个临时 Ridge 包。历史模型只做留出段预测。响应模型固定历史观测，只改变独立的动作列。每代 8 个候选共用一次批预测，24 次评价后停止。临时包不发布，结果不下发到设备。详见[项目回放与复算](docs/迁移验收.md#核对三端项目)。

## 检查项目

在仓库根目录用 Rust 1.95.0 或当前稳定版运行，无需 Python、数据库或 GPU：

```sh
cargo build --release --locked --no-default-features
cargo run --release --locked --no-default-features -p its-cli -- list
cargo run --release --locked --no-default-features -p its-cli -- check tests/consumer/project.toml
cargo run --release --locked --no-default-features --manifest-path tests/consumer/Cargo.toml -- list
cargo run --release --locked --no-default-features --manifest-path tests/consumer/Cargo.toml -- tests/consumer/project.toml
```

[独立消费者](tests/consumer/src/main.rs)和 CLI 都把示例中的 `LSTM` 解析为 `time_series:soft_sensor:VanillaLSTM`。`capabilities` 表示声明的能力。`callable: false` 和 `unavailable: "not_implemented"` 表示没有对应工厂。配置错误时，CLI 以状态码 2 退出，在标准错误输出带字段路径的 JSON。

第三方 crate 可以实现 `its_models::Predictor`，用 `its_runtime::Registry::register_predictor` 注册直接返回预测器的构造器，冻结目录后再构造实例。见[扩展示例](tests/consumer/tests/extension.rs)和[配置与包清单](docs/模型与实验.md)。[CPU 验证脚本](ci/cpu.sh)另验独立消费者的依赖和运行结果。

| 查阅内容 | 设计和验收入口 |
|---|---|
| 数据库、实时测点、化验修订、训练窗口和性能 | [数据与性能](docs/数据与性能.md) |
| 依赖版本、兼容性、替代条件和平台要求 | [技术选型](docs/技术选型.md) |
| 配置、算法注册、训练恢复、模型发布和错误 | [模型与实验](docs/模型与实验.md) |
| 自定义优化、候选评价、PG-MOEA/D 和回转窑 | [优化与决策](docs/优化与决策.md) |
| PyO3、批量调用、数据所有权和打包 | [Python 接口](docs/Python接口.md) |
| 按规范 ID 查源码、测试和各项覆盖 | [算法迁移清单](docs/算法迁移清单.csv)、[统计口径与验收](docs/迁移验收.md) |

## Python 基线与迁移范围

迁移基线是 Python **4.0.1**，固定在 `dev` 提交 `6e4c693`，要求 Python 3.12 或更高版本。上游后续变更按提交差异单独跟踪。这个版本号指 Python 对照版本，不是 Rust 包的发布版本。

4.0.1 静态盘点有 257 个目录候选和 15 个目录外回归入口，共 272 项。另列 122 个直接调用的模型、预处理、训练、搜索和业务流程，可能复用前述算法，不计入同一分母。以上均不是已迁移数量。按规范 ID 和任务区分别名，分别验收旧模型转换、原生加载、推理和训练。

算法由 Rust 实现时可以复用 Rust 库，也可以调用 BLAS、CUDA、cuBLAS 或自定义 GPU 算子。分别标明纯 Rust CPU 构建能力和加速依赖。调用 Python 或 XGBoost C API 等完整外部算法运行时的结果单独记录，不计入原生覆盖。

## 设计范围

核心交付物是可分别使用的 Rust 算法库。Rust SDK、Python 和命令行共用同一套实现，运行时负责按配置组合模块。服务、定时调度和权限管理由上层应用负责。只用优化算法时，无需引入数据库驱动、Candle、CUDA 或 Python。

第三方可以扩展数据源、预处理、特征、模型、损失函数、指标、优化问题、求解器、进化算子和选解策略。Rust 扩展通过独立 crate 实现 trait 并显式注册，不依赖 Rust 动态库 ABI。Python 使用新接口，支持运行时注册和显式导入旧项目配置、权重，不要求兼容全部旧接口。

### 工程组织与调用方式

采用 Rust 2024 和 Cargo Workspace，按独立使用和依赖隔离的需要逐步拆包，不按算法逐个建包。数据库驱动、CUDA 和 Python 按需编译。

| 模块 | 职责 |
|---|---|
| `its-core` | 基础类型、时间语义与错误 |
| `its-data`、`its-preprocess`、`its-dataset` | 数据接入、特征处理、窗口与批次 |
| `its-ml`、`its-nn`、`its-models`、`its-train` | 传统算法、神经网络算子、时序模型与注册、训练 |
| `its-opt`、`its-decision` | 通用求解与工业决策，行业规则只进入后者 |
| `its-runtime`、`its-cli`、`its-python` | 任务编排、资源与模型管理、命令行和 Python 绑定 |

Python 发行包名为 `industrytslib-rs`，导入名为 `industrytslib_rs`，可与原版并存。首批面向常规 CPython 3.12 及以上版本，用 PyO3 和 maturin 构建，提供类型提示。用户可以按配置运行任务，直接组合数据集、模型、训练器与求解器，也可以注册自定义实现。

支持 NumPy、Arrow 和 Polars。只有能保证内存生命周期和不可变性时才零拷贝。长时间 Rust 计算释放 GIL，调用 Python 评价函数时优先批量传入候选。只要 Python 还持有视图，Rust 就不能回收复用底层缓冲区。

### 数据读取与预处理

首批支持 PostgreSQL 和 SQLite（SQLx）、SQL Server（优先评估 `mssql-rs`）、InfluxDB、CSV 和 Parquet。InfluxDB 2.x 和 3.x 使用独立适配器。业务按需使用历史测点、实时订阅、化验和快照接口，通用参数化查询是可选能力。厂商历史库无需模拟 SQL。结果写入与读取分权，写入建议不授予设备控制权限。

模块间用 Arrow 批次交换数据，Polars 负责列式处理。传统算法使用连续数值矩阵，深度学习使用 Candle 张量，仅在布局、类型、设备或内存安全要求不同时转换。

离线批处理与在线流处理共享特征定义和已拟合的预处理参数。在线用有界队列、环形缓冲区和增量计算维护窗口。同一数据版本、同一预测时刻，两种处理方式应得到一致的输入和有效性标记。

默认沿时间轴划分数据集，不先随机打乱。训练标签与验证标签不得重叠，验证窗口可使用分界点前已经观测到的历史输入。需要更严格隔离时，整个窗口都不得跨集合重叠。预处理参数只在训练集拟合。

生产模式只用预测时刻已知的数据。保留采样时间、可用时间、修订时间、质量状态和缺失标记。按采样时间判断新鲜度，按可用时间和当时可见的修订版本选值。缺少发布时间时必须显式配置延迟规则。复现历史实验时显式指定原始规则版本，单独报告结果。

### 模型与训练

模型声明身份、配置和能力。预测、训练、概率采样、异常评分和候选轨迹响应各有独立接口，装配时检查任务与模型是否匹配。深度学习首选 Candle，补齐缺失的算子，允许模型使用其他后端。不另建通用张量框架，不因设备或依赖变化静默切换算法。

传统学习优先复用 ndarray、faer 等数值库，按算法评估 SmartCore 和 Linfa。同名实现不代表等价。XGBoost、LightGBM、CatBoost 分别核对旧权重导入、缺失值分支、分裂阈值、有效树范围和原生训练。

`its-nn` 维护线性层、卷积、循环网络、注意力、嵌入、归一化、状态空间、信号与小波变换、图传播、专家路由和损失函数。先验证可微分参考实现的前向输出、反向梯度和参数更新，再优化 CPU 路径和 CUDA 融合算子。优先迁移 Mamba-1 及原库变体，Mamba-2 作为独立扩展。

默认训练器管理设备、数据、训练状态、指标和事件回调。允许替换单个训练步骤或完整流程，支持多任务损失加权、学习率调度、早停、梯度裁剪与累积、混合精度、预训练、冻结与微调、断点续训和实验复现。

Rust 与 Python 共用带版本的推理模型包，包含模型配置、权重、特征顺序、采样频率、预处理参数和所需的校准信息。训练检查点另存优化器、调度器和随机状态等续训信息。旧 PyTorch 权重通过显式转换工具导入，部署时不依赖 Python。

### 优化与工业决策

优化库独立定义问题、变量、目标和约束，支持单目标、多目标、多约束及连续、整数、二进制、枚举和混合变量。求解器支持批量评价、CPU 并行、外部 GPU 模型批量评价、自定义终止条件和评价预算。支持外部提交评价结果的 Ask/Tell 模式、Pareto 档案和解集质量指标。

每批候选联合计算目标和约束，复用同一次模型推理结果。仅当评价确定且输入、模型和工况版本一致时才复用缓存。公平比较使用约定的候选评价预算，明确计入初始化和额外搜索。分别记录候选评价次数、唯一候选数、缓存命中、模型实际计算量和耗时。

求解器可以返回不可行解供分析。工业决策层独立复核所有必要约束，区分无可执行解、超时、取消、数据失效和模型异常，报告具体原因。上一轮的建议不能算本轮求解成功。

### 平台与性能

Windows 和 Linux 均以 CPU 为支持目标。优先验证 Linux CUDA 训练，Windows CUDA 单独验收。性能依次关注在线推理延迟、完整优化周期耗时、训练吞吐量和内存占用。

运行时统一限制并发、队列和内存，协调 Tokio 异步 I/O、Rayon CPU 计算与第三方库的内部线程池。按设备管理 GPU 任务，在线推理优先于离线训练。计算任务在可中断处检查取消和超时，不能假定已经启动的计算会立即停止。

原始数据保留源类型，时间戳用整数。统计、归一化参数、传统学习、优化和约束判定默认用 `f64`，神经网络默认用 `f32`。GPU 按算子能力启用 `bf16` 或 `f16` 混合精度。浮点误差按模型和设备设定，约束通过与否及拒绝原因另行核对。

按设备分别对照 Python，固定硬件、数据、模型、精度和评价预算。记录读取、预处理和窗口生成吞吐量，单次预测的 P50、P95、P99 延迟，批量预测与训练吞吐量，内存和显存峰值，求解耗时、评价次数与解集质量，以及 Python 调用和数据转换开销。实测基线后再定提升目标。

长期按需提供实验管理、模型注册、超参数优化、时序交叉验证、模型解释、数据漂移检测、模型性能监测、日志与追踪、物理约束建模和离线回放。首条链路优先验证数据处理、训练、预测、优化与回放。

## 迁移顺序

按依赖分批交付，Python 绑定、性能基准和对照测试贯穿各阶段。提前验证 Mamba 等高风险算子，不用阶段样例代替全量覆盖。

| 阶段 | 交付范围 |
|---|---|
| P1 | 数据接入、预处理、Ridge、DLinear、NSGA-II，验证基础计算链 |
| P2 | CNN、LSTM、GRU、Transformer 和条件预测模型，验证完整训练和预测 |
| P3 | Mamba、小波、MoE、图网络、RTC 世界模型和 PG-MOEA/D，验证工业决策 |
| P4 | 其余预测、软测量、传统学习、分类、异常检测、插补及表征学习 |
| P5 | 生成模型、强化学习、故障诊断、其余优化算法及特殊训练流程，核清全部清单项 |

## 如何验证第一次迁移

首条业务验证链路采用阳泉回转窑历史数据，覆盖离线训练、预测、优化和影子回放。只输出建议，不向设备下发指令。行业规则与通用算法分开，回放结果不能当作现场节能实绩。

使用现有原始数据重新训练，建立可重复执行的 Python 与 Rust 对照基准。原始冻结材料齐备后，另行复现 S42 历史实验，两者不能互相替代。原库的[冻结候选对照](https://github.com/bahayonghang/industrytslib/blob/6e4c6938bb58fdf5f7d747aea1da39b2f36c7254/src/industrytslib/core/decision_agents/decision_agents_seq/world_model/agent.py#L1493-L1510)在进化搜索前返回，不能用它代替求解器验收。

1. 固定决策时刻，只取当时已知的测点和化验结果。比较两端的样本、窗口边界和有效性标记，修改未来数据不应改变历史输入。
2. 新基准采用 5 路温压参考，固定权重和候选轨迹，比较未来 30 步的操作响应、能耗和质量预测。原版另一套搜索配置交换了输入和响应角色，须按[各自的通道表](docs/优化与决策.md)单独核对。
3. 逐条比较目标值、约束判定、拒绝原因和最终选中的轨迹。即使两端选中同一条轨迹，硬约束判定有差异也不能视为通过。
4. 随机搜索按相同评价预算比较解集质量，不要求同一种子逐代产生相同种群。需要逐代复现的实验单独标明并验收。

## 历史调研资料

4.0.1 的范围和状态以[算法迁移清单](docs/算法迁移清单.csv)和[迁移验收](docs/迁移验收.md)为准。`ref/` 下的早期调研材料仅供历史对照，不纳入 Git，克隆仓库后不会自动下载：

- `IndustryTSLib_Rust迁移可行性报告.md`：迁移范围、技术选型和验证建议。
- `IndustryTSLib_Rust迁移可行性报告.html`：用浏览器按名称、别名或类名检索。
- `IndustryTSLib_Rust迁移清单.csv`：按清单 ID 查注册条件、源码位置和验收重点。
