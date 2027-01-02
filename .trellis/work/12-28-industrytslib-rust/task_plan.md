# IndustryTSLib 4.0.1 全量 Rust 迁移计划

## 目标、现状和下一步

目标是在没有 Python 的环境中独立完成数据接入、特征处理、训练、推理、优化和影子回放，并通过 PyO3 暴露同一套计算。以 [Python 4.0.1 固定提交](https://github.com/bahayonghang/industrytslib/tree/6e4c6938bb58fdf5f7d747aea1da39b2f36c7254) 为范围，3.7.8 只用于追溯变化。

**已验收（累计 29/72 已合入并关单）：[#2](https://github.com/bahayonghang/industrytslib_rs/pull/74)、[#3](https://github.com/bahayonghang/industrytslib_rs/pull/75)、[#4、#13、#14](https://github.com/bahayonghang/industrytslib_rs/pull/76)、[#5、#6、#8 至 #11](https://github.com/bahayonghang/industrytslib_rs/pull/77)、[#12](https://github.com/bahayonghang/industrytslib_rs/pull/78)、[#15](https://github.com/bahayonghang/industrytslib_rs/pull/79)、[#16](https://github.com/bahayonghang/industrytslib_rs/pull/80)、[#7](https://github.com/bahayonghang/industrytslib_rs/pull/81)（SQL Server 已获维护者签核并合入 `5674cb3`）、[#18、#19、#29、#34、#35、#72](https://github.com/bahayonghang/industrytslib_rs/pull/82)（已合入 `53aad07`）、[#17、#20、#30](https://github.com/bahayonghang/industrytslib_rs/pull/83)（已合入 `f4de615`）、[#23](https://github.com/bahayonghang/industrytslib_rs/pull/84)（已合入 `e2e1427`）、[#27](https://github.com/bahayonghang/industrytslib_rs/pull/85)（已合入 `9f39e4d`）、[#22](https://github.com/bahayonghang/industrytslib_rs/pull/86)（已合入 `2e760ec`）、[#24](https://github.com/bahayonghang/industrytslib_rs/pull/87)（已合入 `af78c76`）以及 [#25](https://github.com/bahayonghang/industrytslib_rs/pull/88)（已合入 `fe396a8`）。** 维护者 `bahayonghang` 已复核阳泉受控结果并批准[首批 CPU 规则](../../../evidence/rules/4.0.1-p1-candidate-1.json)、[第二批 CPU 规则](../../../evidence/rules/4.0.1-cpu-2.json)、[第三批 CPU 规则](../../../evidence/rules/4.0.1-cpu-3.json)、[第四批 CPU 规则](../../../evidence/rules/4.0.1-cpu-4.json)、[第五批 CPU 规则](../../../evidence/rules/4.0.1-cpu-5.json)、[第六批 CPU 规则](../../../evidence/rules/4.0.1-cpu-6.json)、[第七批 CPU 规则](../../../evidence/rules/4.0.1-cpu-7.json)、[第八批 CPU 规则](../../../evidence/rules/4.0.1-cpu-8.json)及[第九批 CPU 规则](../../../evidence/rules/4.0.1-cpu-9.json)。按[首批对照](../../../docs/迁移验收.md#复核-401-参考包)和各票职责，在生成原生结果前划定以下范围。Windows x64 和 Linux x86_64 的 CPU 分开记录，未实测组合不放行。

**当前批次 3c（#26，共 7 个规范 ID；本地双工具链与增量双轴复审已全绿，待远端 CI 与合并）：**

- **预批规则（`frozen01-a`，方案 A）**：沿用维护者批准的 `mamba_ssm` 方案 A（`PINNED_MAMBA_SSM_REV = 9beb79e76dcb109d99e82ffe9a7e3d89af17740c`，适用 `#24/#25/#26`）；全 7 个模型含 `MultiheadAttention` Key 偏置、`AttnResidualBlock.query_proj.bias` 及 `OracleZeroed` 常量 `cv_revin.affine_weight` 等解析零梯度位，前置体检后统一显式冻结 `adam_eps=1e-5`（零改模型、零放宽容差）。维护者 `bahayonghang` 于 `2027-01-02T10:42:57Z` 批准[第九批 CPU 表](../../../evidence/rules/4.0.1-cpu-9.json)（剔除 `approval` 后 SHA-256 为 `01649179857f192cb1e1989d2518214759bc583ad8c5e8db591b61ae1d0f4a7f`，440 档，覆盖 #26 合成与原阳泉双次一致参考 `frozen01-a`）。此批准不放行 `mamba_ssm` CUDA fused kernel / GPU（`#21`）、生产/私有旧权重、现场控制、S42（`#33`）或后续 PR。
- **双工具链 `ci/cpu.sh`、`ci/wheel.sh`、离线加载与受控 62/62 对照（基于源码 `4d81a9d`，Windows x64）**：
  - `1.95.0-x86_64-pc-windows-msvc`（`59807616e1fa2540724bfbac14d7976d7e4a3860`）：`ci/cpu.sh` 通过（含 `future-cv-world` 正交特性边界与单测、21 个 release examples 动态库检查、22 项纯标准库单测、`native`/`cpu2`–`cpu9` 公开回放、`publication`、`project`）；空 `PATH` 无 Python `cpu9_converted_load` `6 passed; 0 failed`（0.58s）；正式受控采集 `20270102T120837Z` 通过 **62/62**（`synthetic` 31/31 + `yangquan` 31/31）。
  - `stable-x86_64-pc-windows-msvc`（`rustc 1.100.0`，`0ef1bc386059596dada8fb65b50425aab2ea637a`）：`ci/cpu.sh` 通过；空 `PATH` 无 Python `cpu9_converted_load` `6 passed; 0 failed`（0.61s）；`ci/wheel.sh` 四版 CPython（`3.12.12`、`3.13.14`、`3.14.11`、`3.15.3`）全部 `194/194 OK`（含 `test_cpu9.py` 7/7、三端项目 123/123），`mypy --strict` `Success: no issues found in 1 source file`；正式受控采集 `20270102T120837Z` 通过 **62/62**（`synthetic` 31/31 + `yangquan` 31/31）。
  - **跨工具链核对与归档**：两套工具链全部 62 条状态及输入/结果 SHA-256 逐条一致（`PASSED_1_95_0=62/62 PASSED_STABLE=62/62 SHA_DIFFS=0`）。公开索引归档至 `evidence/{issues,runs}/26.json` 并纳入 `evidence.py::issue_paths()`；十八个受控根复算全部 **29/29** 票均为 `受控待复核 0`。
- **双轴审查与修复（`4d81a9d`）**：首轮双轴 `/code-review`（Standards 5 项硬违规、Spec 4 项 `BLOCKING`）已全部修净（`evidence.py::verify()` 接入 `CPU9_VERSION`/`CPU9_TICKETS`、`DirectFusion`/`Inverted` 实现真实 `can_respond()`/`require_respond()` 与 `Respond` 门控并移除合同硬编码、`FutureCVPaperAlignedConfig::resolve_and_validate` 补齐 `task_name` 白名单返回 `UnsupportedTask`、`PaDwt1d`/`PaIdwt1d::from_buffers` 校验 CPU F32 有限性与 `wavelet_filters` 逐元素一致、`forward_with_origin` 无条件校验 `horizon`/`fc` 防御 `horizon - 1` 下溢、`DWT`/`IDWT` Toeplitz 与 `MultiheadAttention`/`LightweightMoEBlock` 补齐除零/溢出/安全下标保护、`train_loss_mode` 白名单校验与 `missing_key` 删除核验、动态 `train_compute_layer`/`train_mamba_ssm_used`、零输出头与零 shortcut 响应门控、统一 `From<FutureCvWorldError> for FutureCvError` 与 safetensors 编解码出口），双轴增量复审均为 **PASS（`0 Hard Violations`、`0 BLOCKING`）**。
- **离线转换合成旧对象（7/7，空 `PATH` 无 Python）**：`tools/convert_cpu9_pth.py` 在导入 `torch` 前两遍全量完成 `os.path.lexists`、全路径符号链接/目录联接、多余 `.pth` 与 SHA-256 白名单核验，采用 `tempfile + flush + fsync + os.link` 排他原子落盘；共写出 697 个有限连续 CPU `float32` 张量（0 `int64` 缓冲、0 共享存储别名，最窄白名单拒绝任何非 `float32` 与共享存储）。纯 Rust 空 `PATH` 核验全部 7 份 `weights_sha256` 逐位一致、safetensors 与版本化推理包往返零差及篡改小波缓冲/非有限/非白名单 I64/符号链接拒绝。
- **不变量与已知边界（未验证项单列不报通过）**：`Cargo.lock` 零变更，`its-python --no-default-features` 保持单节点 `0its-python v0.1.0`，`its.capabilities()` 未变动；`mamba_ssm` CUDA fused kernel 与 GPU/CUDA 推理（留 `#21`，`cuda_fast_path_used=false`）、Linux x86_64 受控阳泉对照、生产/私有旧权重、现场控制、化验真实发布时间、阳泉新基准双模式完整回放（`#31`/`#32`）与 S42（`#33` 缺原始材料，保持 OPEN）均显式保留未验证。

| 归属与规范 ID | 旧权重导入 | GPU 推理 | 业务验证 | 独立验收摘要 |
|---|---|---|---|---|
| #26 `time_series:forecasting:FutureCVCondMambaMoEWorld` | 合成 `.pth` → `.safetensors` 已验（124 张量；生产/私有未验） | 适用但未验（留 `#21`，方案 A `mamba_ssm_used=true`） | 适用（阳泉离线窗口已验，现场未验） | Mamba/GRU/FFN 混合器、Block AttnRes、`LightweightMoEBlock`、分块质量头、中性初始化、`OODHead`/`NLLHead`、7 类配置反例与 5/5 分支全通 |
| #26 `time_series:forecasting:FutureCVDirectFusionWorldModel` | 同上（55 张量） | 适用但未验（留 `#21`，`mamba_ssm_used=false`） | 同上 | `RevIN`、顺序敏感、`cv_skip` 零初始化、`fcao` 末通道别名、真实 `Respond` 门控与 4/4 分支全通 |
| #26 `time_series:forecasting:FutureCVInvertedWorldModel` | 同上（36 张量） | 适用但未验（留 `#21`，`mamba_ssm_used=false`） | 同上 | 倒置变量令牌（linear 7 / patch 9）、`output_var_start=2`、通道置换敏感、`residual_film_freeze` 冻结缓冲、真实 `Respond` 门控与 4/4 分支全通 |
| #26 `time_series:forecasting:FutureCVPaperAlignedWorldModel` | 同上（120 张量，含小波缓冲内容校验） | 适用但未验（留 `#21`，方案 A `mamba_ssm_used=true`） | 同上 | `DWT1D`/`IDWT1D`、`LightweightGraphProp`、`AttnResOperator`、MoE、快捷残差头、消融开关与 5/5 分支全通 |
| #26 `time_series:forecasting:FutureCVPaperAlignedWorldModelConcatFusion` | 同上（120 张量） | 同上 | 同上 | 移除 `fusion_attn` 改用逐时间步 `fusion_concat_proj` 融合与 4/4 分支全通 |
| #26 `time_series:forecasting:FutureCVPaperAlignedWorldModelOracleZeroed` | 同上（120 张量） | 同上 | 同上 | 负对照：历史末步替代 `future_cv`、`future_cv_grad_is_none=true`、`future_cv_pert_max_diff=0.0`、严格拒绝 `Respond` 与 4/4 分支全通 |
| #26 `time_series:forecasting:FutureCVMambaCrossAttnOnly` | 同上（122 张量） | 同上 | 同上 | 复用 `#20` `IndependentQualityHead`、`enable_moe=false`/`enable_attn_res=false` 零梯度、`pretrain`/`joint` 与 legacy 全缺放行/半缺报错、5/5 分支全通 |

**历史批次 3b（已通过 [PR #88](https://github.com/bahayonghang/industrytslib_rs/pull/88) 合入 `fe396a8` 并关闭，#25 共 8 个规范 ID）：**

- **预批规则（v2，`frozen02-a`，方案 A）**：沿用维护者批准的 `mamba_ssm` 方案 A（`PINNED_MAMBA_SSM_REV = 9beb79e76dcb109d99e82ffe9a7e3d89af17740c`，适用 `#24/#25/#26`）。参照 `#23`（`45cf5fa`）与 `#27`（`4ef3e65`）先例，对共用 `QualityRiskHead`（首增量解析梯度恒零）与 `LFCondPatchTSTWorld`（`BatchNorm1d` 前置 `norm2.bias` 解析梯度恒零）的 `_train_lf_world` 显式冻结 `adam_eps=1e-5`（零改模型结构、零放宽容差，其余 5 模型与 8 份 `.pth` 摘要逐位不变）。维护者 `bahayonghang` 于 `2027-01-02T06:50:56Z` 批准[第八批 CPU 表 v2](../../../evidence/rules/4.0.1-cpu-8.json)（剔除 `approval` 后 SHA-256 为 `1194317c3045f2dc3e222e27107af2651aecc4cdb14c39e84d3bfc05c6a30145`，368 档，覆盖 #25 合成与原阳泉双次一致参考 `frozen02-a`，原 `frozen01-a-private` 保持只读未改动）。此批准不放行 `mamba_ssm` CUDA fused kernel / GPU（`#21`）、生产/私有旧权重、现场控制、S42（`#33`）或后续 PR。
- **双工具链 `ci/cpu.sh`、`ci/wheel.sh`、离线加载与受控 70/70 对照（基于源码 `cea2876`，Windows x64）**：
  - `1.95.0-x86_64-pc-windows-msvc`（`59807616e1fa2540724bfbac14d7976d7e4a3860`）：`ci/cpu.sh` 通过（含 20 个 release examples 动态库检查、`graph-lf-world` 正交特性边界与单测、20 项纯标准库单测、`native`/`cpu2`–`cpu8` 公开回放、`publication`、`project`）；空 `PATH` 无 Python `cpu8_converted_load` `4 passed; 0 failed`（1.50s）；正式受控采集 `20270102T071634Z` 通过 **70/70**（`synthetic` 35/35 + `yangquan` 35/35）。
  - `stable-x86_64-pc-windows-msvc`（`rustc 1.100.0`，`0ef1bc386059596dada8fb65b50425aab2ea637a`）：`ci/cpu.sh` 通过；空 `PATH` 无 Python `cpu8_converted_load` `4 passed; 0 failed`；`ci/wheel.sh` 四版 CPython（`3.12.12`、`3.13.14`、`3.14.11`、`3.15.3`）全部 `187/187 OK`（含 `test_cpu8.py` 6/6、三端项目 123/123），`mypy --strict` `Success: no issues found in 1 source file`；正式受控采集 `20270102T071634Z` 通过 **70/70**（`synthetic` 35/35 + `yangquan` 35/35）。
  - **跨工具链核对与归档**：两套工具链全部 70 条状态及输入/结果 SHA-256 逐条一致（`PASSED_1_95_0=70/70 PASSED_STABLE=70/70 SHA_DIFFS=0`）。公开索引归档至 `evidence/{issues,runs}/25.json` 并纳入 `evidence.py::issue_paths()`；十六个受控根复算全部 **28/28** 票均为 `受控待复核 0`。
- **双轴审查与修复（`f072ec6`、`cea2876`）**：首轮双轴 `/code-review`（Spec `0 BLOCKING`、Standards 6 项硬违规）已全部修净（保留 `resource_exhausted`/`deadline_exceeded` 错误码、补齐训练切片行宽/步长与溢出校验、公共窗口辅助函数与 `DagConfig::num_patches`/`head_nf` 零 panic `Result` 化、`PastDecomposableMixing` 尺度数守卫、`NamedAdam::step_named` 长度与步数饱和校验、3 处未知分支文案静态脱敏、`ood_head.support_count` `I64[1]` 与 `*.num_batches_tracked` `I64[]` 形状严格对齐、`LFCondPatchTSTWorld` PE 内容防篡改核验、`convert_cpu8_pth.py` 批处理全量两遍白名单前置校验及 `test_cpu8_reference.py` 规则集成单测），双轴增量复审均为 **PASS（`0 Hard Violations`、`0 BLOCKING`）**。
- **离线转换合成旧对象（8/8，空 `PATH` 无 Python）**：`tools/convert_cpu8_pth.py` 在导入 `torch` 前两遍全量完成 `os.path.lexists`、全路径符号链接/目录联接与 SHA-256 白名单核验，采用 `tempfile + fsync + os.link` 排他原子落盘；共写出 633 个张量、核验并跳过 66 项 `LFCondMambaMoEWorld` 共享存储别名，保留 2 处受限 `int64` 缓冲（`ood_head.support_count` `[1]`、`backbone.encoder.norm.1.num_batches_tracked` `[]`）。纯 Rust 空 `PATH` 核验全部 8 份 `weights_sha256` 逐位一致、safetensors 与版本化推理包往返前向零差及篡改/缺键/错 dtype/符号链接拒绝。
- **上游许可声明与不变量**：`GTFTS` 保留上游 `Apache-2.0` 声明，`DAG` 保留上游 `MIT`（`Copyright (c) 2025 ZY LI`）声明；`Cargo.lock` 零变更，`its-python --no-default-features` 保持单节点 `0its-python v0.1.0`，`its.capabilities()` 未变动。
- **已知边界与未验证项（单列不报通过）**：`mamba_ssm` CUDA fused kernel 与 GPU/CUDA 推理（留 `#21`，`cuda_fast_path_used=false`）、Linux x86_64 受控阳泉对照、生产/私有旧权重、现场控制、化验真实发布时间、`FutureCVAdapterTimeMixer` 真实业务验证、阳泉新基准双模式完整回放（`#31`/`#32`）与 S42（`#33` 缺原始材料，保持 OPEN）。

| 归属与规范 ID | 旧权重导入 | GPU 推理 | 业务验证 | 独立验收摘要 |
|---|---|---|---|---|
| #25 `time_series:forecasting:TimeMixer` | 合成 `.pth` → `.safetensors` 已验（55 张量，含 1 缓冲；生产/私有未验） | 适用但未验（留 `#21`） | 适用（阳泉离线窗口已验，现场未验） | 5 任务契约、`FixedEmbedding`/`TemporalEmbedding` 冻结隔离出 `weights_sha256`、拒 `conv`/`down_sampling_layers=0`、`channel_independence=0` 与 5/5 分支全通 |
| #25 `time_series:forecasting:GCGNet` | 同上（50 张量，含 1 缓冲） | 同上 | 同上 | 冻结 `randn_like` 复放、`ffn.{0,3}.*` 零梯度、缺外生训练报错、图对称与 L1 行归一、节点置换与 5/5 分支全通 |
| #25 `time_series:forecasting:GTFTS` | 同上（26 张量，0 缓冲） | 同上 | 同上 | 保留 Apache-2.0、矩形窗 STFT、`MultiGAT -1e9`、不对称相关项、`graph_threshold=0.12`、`C_out`/`c_out` 与 `n_fft` 校验、4/4 分支全通 |
| #25 `time_series:forecasting:DAG` | 同上（132 张量，含 2 缓冲） | 同上 | 同上 | 保留 MIT（Copyright (c) 2025 ZY LI）、忽略 `attn_mask` 双 softmax、`series_dim==1`、忽略 `x_mark_dec`、6 类反例与 4/4 分支全通 |
| #25 `time_series:forecasting:LFCondMambaMoEWorld` | 同上（177 张量，去重 66 别名，含 `ood_head.support_count: I64[1]`） | 同上（方案 A，`mamba_ssm_used=true`） | 同上 | `DynamicModulator`、zero-init `LFContextFiLM`、三次 Hermite `QualityRiskHead`、可选 `OODHead`/`NLLHead`、扫描/MoE 与 5/5 分支全通（`adam_eps=1e-5`） |
| #25 `time_series:forecasting:LFCondPatchTSTWorld` | 同上（55 张量，含 3 F32 缓冲与 0D `num_batches_tracked: I64[]`） | 同上（`mamba_ssm_used=false`） | 同上 | `PatchTST` `input_backward="inplace_version"`、无/有调制低频敏感性、PE 防篡改与 4/4 分支全通（`adam_eps=1e-5`） |
| #25 `time_series:forecasting:LFCondTimeMixerWorld` | 同上（85 张量，含 1 缓冲） | 同上（`mamba_ssm_used=false`） | 同上 | 复用 `TimeMixer`、时间标记对齐至 5 宽、无/有调制低频敏感性与 4/4 分支全通（`adam_eps=1e-5`） |
| #25 `time_series:forecasting:FutureCVAdapterTimeMixer` | 同上（53 张量，含 6 冻结缓冲） | 同上（`mamba_ssm_used=false`） | 未验证（阳泉离线窗口对照已验，业务待后续） | 复用 `#20` `future_cv`、`Respond` 门禁、零初始化质量头与梯度阻断、隐藏未来不变、legacy 兼容、拒 `seq_len < pred_len` 与 4/4 分支全通 |

**历史批次 3a（已通过 [PR #87](https://github.com/bahayonghang/industrytslib_rs/pull/87) 合入 `af78c76` 并关闭，#24 共 8 个规范 ID）：**

- **预批规则（`frozen01-a`，方案 A）**：沿用维护者批准的 `mamba_ssm` 方案 A（纯 PyTorch `state-spaces/mamba` `Mamba(use_fast_path=False)` / `selective_scan_ref` 数学等价参考，`PINNED_MAMBA_SSM_REV = 9beb79e76dcb109d99e82ffe9a7e3d89af17740c`），维护者 `bahayonghang` 于 `2027-01-01T14:32:07Z` 批准[第七批 CPU 表](../../../evidence/rules/4.0.1-cpu-7.json)（剔除 `approval` 后 SHA-256 为 `8bd9140803887eb11132f724bf1d421e379728fbb65be3e83acb009e694b27b4`，528 档，零容差放宽；覆盖 #24 合成与原阳泉双次一致参考 `frozen01-a`）。此批准不放行 `mamba_ssm` CUDA fused kernel / GPU（`#21`）、生产/私有旧权重、现场控制、S42（`#33`）或后续 PR。
- **双工具链 `ci/cpu.sh`、`ci/wheel.sh`、离线加载与受控 80/80 对照（基于源码 `a9d3b8e`，Windows x64）**：
  - `1.95.0-x86_64-pc-windows-msvc`（`59807616e1fa2540724bfbac14d7976d7e4a3860`）：`ci/cpu.sh` 通过（含 19 个 release examples 动态库检查、正交特性边界与单测、18 项纯标准库单测 `130 tests / OK (skipped=7)`、`native`/`cpu2`–`cpu7` 公开回放、`publication`、`project`）；空 `PATH` 无 Python `cpu7_converted_load` `2 passed; 0 failed`（0.63s）；`ci/wheel.sh` 四版 CPython（`3.12.12`、`3.13.14`、`3.14.11`、`3.15.3`）全部 `181/181 OK`（含 `test_cpu7.py` 6/6），`mypy --strict` `Success: no issues found in 1 source file`；正式受控采集 `20270102T011139Z` 通过 **80/80**（`synthetic` 40/40 + `yangquan` 40/40）。
  - `stable-x86_64-pc-windows-msvc`（`rustc 1.100.0`，`0ef1bc386059596dada8fb65b50425aab2ea637a`）：`ci/cpu.sh` 通过（18 项纯标准库单测 `130 tests / OK (skipped=7)`）；空 `PATH` 无 Python `cpu7_converted_load` `2 passed; 0 failed`（0.68s）；`ci/wheel.sh` 四版 CPython 全部 `181/181 OK`（含 `test_cpu7.py` 6/6），`mypy --strict` `Success: no issues found in 1 source file`；正式受控采集 `20270102T011139Z` 通过 **80/80**（`synthetic` 40/40 + `yangquan` 40/40）。
  - **跨工具链核对与归档**：两套工具链全部 80 条状态及输入/结果 SHA-256 逐条一致（`TOTAL=80 SHA_DIFFS=0 NON_PASSED=0 RUN_ITEM_DIFFS=0`）。公开索引归档至 `evidence/{issues,runs}/24.json` 并纳入 `evidence.py::issue_paths()`；十四个受控根复算全部 **27/27** 票均为 `受控待复核 0`。
- **双轴审查、工具链与数值对齐修复（`a1579fe`、`6017d1e`、`20b14c1`、`8dd123e`、`36ce63b`、`a9d3b8e`）**：首轮双轴 `/code-review`（Spec `BLOCKING: 0`、Standards 5 项硬违规）中 Standards #1 经核对 `docs/技术选型.md:25` 确认排他重命名约束归属 `its-python`（`its-models` 其余 7 个既有子模块统一采用 `fs::rename` 且零 `Cargo.lock` 改动），Standards #2–#5 及附加项已修净并经增量 Standards 复审确认 **`Hard Violations: 0`、`Status: PASS`**；随后对齐 `CPU7_TICKETS` 特性列表、`build.py` 逐 `--example` 构建以防覆盖同名二进制、`evidence.py::verify` 分支、`check_st_moe_block` 张量 `(0,1,3)` 累加再截断 `u64`、`AdamOptimizer` 逐参数 `steps` 计数器对齐 `torch.optim.Adam` 以及 `RevIN::norm`（`f64` 累加转 `f32` 除以 `seq_len as f32` 对齐 `torch.mean`、方差仍按 `f64` 均值中心化保证常量窗口 `var == 0`），全部零容差放宽达 80/80。
- **离线转换合成旧对象（8/8，空 `PATH` 无 Python）**：`tools/convert_cpu7_pth.py` 在导入 `torch` 前校验普通文件、非符号链接/目录联接与规则表 SHA-256 白名单，并全部内存预检通过后再落盘；共写出 590 个张量、核验并跳过 132 项允许别名（`MTMambaBase` 19/0、`MTMambaDWT` 99/12、`MTMambaMoE` 50/18、`MTMambaRevIN` 21/0、`MTWaveMamba` 101/12、`MTWaveMambaMOE` 132/78、`QCMTWaveSME` 65/0、`WaveMamba` 103/12）。纯 Rust 空 `PATH` 核验全部 8 份 `weights_sha256` 逐位一致、safetensors 往返与版本化推理包重载前向零差，以及篡改/缺缓冲/额外键/禁用质量键拒绝。
- **已知边界与未验证项（单列不报通过）**：`mamba_ssm` CUDA fused kernel 与 GPU/CUDA 推理（留 `#21`，`cuda_fast_path_used=false`）、Linux x86_64 受控阳泉对照、生产/私有旧权重、现场控制、化验真实发布时间、阳泉新基准双模式完整回放（`#31`/`#32`）与 S42（`#33` 缺原始材料，保持 OPEN）。

| 归属与规范 ID | 旧权重导入 | GPU 推理 | 业务验证 | 独立验收摘要 |
|---|---|---|---|---|
| #24 `time_series:forecasting:MTMambaBase` | 合成 `.pth` → `.safetensors` 已验（19 张量；生产/私有未验） | 适用但未验（留 `#21`，`cuda_fast_path_used=false`） | 适用（阳泉离线窗口已验，现场未验） | 消融基线、合成/阳泉 5/5 分支（合同/分块/三轮训练）全通 |
| #24 `time_series:forecasting:MTMambaRevIN` | 同上（21 张量，0 别名） | 同上 | 同上 | `RevIN` 归一/反归一与 `torch.mean` 舍入对齐、5/5 分支全通 |
| #24 `time_series:forecasting:MTMambaDWT` | 同上（99 张量，12 别名） | 同上 | 同上 | 小波子带分解与图传播、固定关闭 `RevIN`、5/5 分支全通 |
| #24 `time_series:forecasting:MTMambaMoE` | 同上（50 张量，18 别名） | 同上 | 同上 | 稀疏 `st_moe` 路由、辅助损失与 5/5 分支全通 |
| #24 `time_series:forecasting:WaveMamba` | 同上（103 张量，12 别名） | 同上 | 同上 | 小波图传播 + `WaveMambaBlock`、可选双头输出与 5/5 分支全通 |
| #24 `time_series:forecasting:MTWaveMamba` | 同上（101 张量，12 别名） | 同上 | 同上 | 多任务主/辅输出、`const_extra_output` 逐位对齐与 5/5 分支全通 |
| #24 `time_series:forecasting:MTWaveMambaMOE` | 同上（132 张量，78 别名） | 同上 | 同上 | `st_moe` 溢出截断（`[32,0,0]` / `47`）、别名去重与 5/5 分支全通 |
| #24 `time_series:forecasting:QCMTWaveSME` | 同上（65 张量，0 别名） | 同上 | 同上 | 质量门控、残差反归一化、稀疏专家逐参数 Adam 步数对齐与 5/5 分支全通 |

**历史批次 2d（已通过 [PR #86](https://github.com/bahayonghang/industrytslib_rs/pull/86) 合入 `2e760ec` 并关闭，#22 共 5 个规范 ID）：**

- **预批规则（v2，`frozen02-a`，方案 A）**：维护者 `bahayonghang` 批准以纯 PyTorch `state-spaces/mamba` `Mamba(use_fast_path=False)` / `selective_scan_ref` 数学等价参考（`PINNED_MAMBA_SSM_REV = 9beb79e76dcb109d99e82ffe9a7e3d89af17740c`）作为 CPU 基线，并于 `2027-01-01T05:46:03Z` 批准[第六批 CPU 表](../../../evidence/rules/4.0.1-cpu-6.json)（剔除 `approval` 后 SHA-256 为 `67ce73f031ec02be63ad3dce0956e9ec484ed4d1693835b8924febb0a4b8410a`，243 档，零容差放宽；覆盖 #22 合成与原阳泉双次一致参考 `frozen02-a`，仅哈希可训练参数）。此批准不放行 `mamba_ssm` CUDA fused kernel / GPU（`#21`）、生产/私有旧权重、现场控制、S42（`#33`）或后续 PR。
- **双工具链 `ci/cpu.sh`、`ci/wheel.sh`、离线加载与受控 50/50 对照（基于源码 `4602a3d`，Windows x64）**：
  - `1.95.0-x86_64-pc-windows-msvc`（`59807616e1fa2540724bfbac14d7976d7e4a3860`）：`ci/cpu.sh` 通过（含 `mamba` 正交特性边界与 `its-nn`/`its-models` 单测、16 项纯标准库单测 `121 tests / OK (skipped=5)`、`native`/`cpu2`/`cpu3`/`cpu4`/`cpu5`/`cpu6` 公开回放、`publication`、`project`）；空 `PATH` 无 Python `cpu6_converted_load` `2 passed; 0 failed`（0.11s）；`ci/wheel.sh` 四版 CPython（`3.12.12`、`3.13.14`、`3.14.11`、`3.15.3`）全部 `175/175 OK`（含 `test_cpu6.py` 6/6），`mypy --strict` `Success: no issues found in 1 source file`；正式受控采集 `20270101T062952Z` 通过 **50/50**（`synthetic` 25/25 + `yangquan` 25/25）。
  - `stable-x86_64-pc-windows-msvc`（`rustc 1.100.0`，`0ef1bc386059596dada8fb65b50425aab2ea637a`）：`ci/cpu.sh` 通过（16 项纯标准库单测 `121 tests / OK (skipped=5)`）；空 `PATH` 无 Python `cpu6_converted_load` `2 passed; 0 failed`（0.12s）；`ci/wheel.sh` 四版 CPython 全部 `175/175 OK`（含 `test_cpu6.py` 6/6），`mypy --strict` `Success: no issues found in 1 source file`；正式受控采集 `20270101T062952Z` 通过 **50/50**（`synthetic` 25/25 + `yangquan` 25/25）。
  - **跨工具链核对与归档**：两套工具链全部 50 条状态及输入/结果 SHA-256 逐条一致（`TOTAL=50, SHA_DIFFS=0, RUN_ITEM_DIFFS=0`）。公开索引归档至 `evidence/{issues,runs}/22.json` 并纳入 `evidence.py::issue_paths()`；十二个受控根复算全部 **26/26** 票均为 `受控待复核 0`。
- **双轴审查与修复（`f17f856`、`65d5116`、`4602a3d`）**：首轮双轴 `/code-review`（Standards 6 项硬违规、Spec 2 项 `BLOCKING`）及增量复审已全部收敛至 **0 新增 Hard Violations、0 `BLOCKING`**：收紧 4 个含缓冲模型精确缓冲键校验并保存/往返 `iTransformer_Mamba_MOE` 阈值缓冲；修正 `package.rs` 吞掉 `symlink_metadata` I/O 错误、`cpu6.rs` 零分配 `ByteCounter` 先预留输出 JSON 配额再分配、`tensor_ops::sigmoid_f32` 去重、`layers.rs` `checked_sub(1)`、全部 5 模型校验 `dropout=0.0`、`PowerMamba` 校验 `pred_len <= seq_len` 与 `include_pred=1` 时的 `enc_in == c_out` 且重构 `apply_include_pred` 为全可微 `narrow`+`cat` 保留输入梯度、以 `ITransformerMambaMoe::has_inplace_input_backward_error()` 显式建模上游 `use_norm=true` 就地反传契约（仿 `WPMixer`）、`check_unsupported_tasks`/`invalid_mask_error` 仅转换预期错误码并脱敏调用方输入回显、`convert_cpu6_pth.py` 使用 `os.path.lexists` 优先拦截悬空符号链接。
- **离线转换合成旧对象（5/5，空 `PATH` 无 Python）**：`tools/convert_cpu6_pth.py` 在导入 `torch` 前校验普通文件、非符号链接/目录联接与规则表 SHA-256 白名单，仅对 `iTransformer_Mamba_MOE` 允许核验存储范围与 `torch.equal` 一致的 `moe_block.moe.*` → `moe.*` 别名去重（写出 127 个张量、跳过 83 项别名）。纯 Rust 空 `PATH` 核验全部 5 份 `weights_sha256` 逐位一致、safetensors 往返与全部 5 份版本化推理包重载前向零差，以及缺缓冲/额外键/篡改或孤立别名拒绝。
- **已知边界与未验证项（单列不报通过）**：`PowerMamba` `project_dict` 因工作区 `serde_json` 未启 `preserve_order` 在多键时按字典序迭代（当前夹具仅单键 `{"ext0": [1, 2]}`）；`iTransformer_Mamba_MOE` `use_norm=true` 在 Rust 端采用非原地等价实现并按上游契约回报 `input_backward="inplace_version"`；`mamba_ssm` CUDA fused kernel 与 GPU/CUDA 推理（留 `#21`）、Linux x86_64 受控阳泉对照、生产/私有旧权重、现场控制、化验真实发布时间、阳泉新基准双模式完整回放（`#31`/`#32`）与 S42（`#33` 缺原始材料，保持 OPEN）。

| 归属与规范 ID | 旧权重导入 | GPU 推理 | 业务验证 | 独立验收摘要 |
|---|---|---|---|---|
| #22 `time_series:forecasting:Mamba` | 合成 `.pth` → `.safetensors` 已验（13 张量；生产/私有未验） | 适用但未验（留 `#21`，`cuda_fast_path_used=false`） | 适用（阳泉离线窗口已验，现场未验） | `d_state=d_ff`、逐窗均值/标准差 detach 与末 H 步、分块/重置/梯度对齐、非预测任务拒绝 |
| #22 `time_series:forecasting:MambaSimple` | 同上（25 张量） | 同上 | 同上 | 逐步状态、跳接 `D*u`、扫描反传、一步更新与非预测任务拒绝 |
| #22 `time_series:soft_sensor:MambaSoftSensor` | 同上（29 张量） | 同上 | 同上 | 掩码池化（全掩码仅输出偏置）、绝对位置偏移分块、中间量与非法掩码拒绝 |
| #22 `time_series:forecasting:PowerMamba` | 同上（26 张量，拒收任意缓冲区） | 同上 | 同上 | 双分支 `Mamba1/2`、`RevIN`（含 `subtract_last`）、`include_pred=1` 可微拼接与通道/长度校验 |
| #22 `time_series:forecasting:iTransformer_Mamba_MOE` | 同上（127 张量，去重 83 项 `moe_block.moe.*` 别名，含 2 项阈值缓冲） | 同上 | 同上 | 复用 `#23` `st_moe`（top-2、容量、权重与并列规则）、主干损失不含 `aux_loss`、别名与阈值缓冲往返 |

**历史批次 2c（已通过 [PR #85](https://github.com/bahayonghang/industrytslib_rs/pull/85) 合入 `9f39e4d` 并关闭，#27 共 4 个规范 ID）：**

- **预批规则（v2，`frozen02-a`）**：维护者 `bahayonghang` 于 `2027-01-01T01:56:45Z` 批准[第五批 CPU 表](../../../evidence/rules/4.0.1-cpu-5.json)（剔除 `approval` 后 SHA-256 为 `96ec307f86a8ec8acd59de34efd70a8938352bde109bd894fd73b7d861531f69`，共 159 档，零容差放宽；覆盖 #27 合成与原阳泉双次一致参考 `frozen02-a`）。此前对 `frozen01` 排查出的两处参考脚本缺陷（`OAMNet` `register_forward_hook` 污染 `overlap_head` 输出改为返回 `None` 的 `_capture_overlap`、`WaFiNet`/`WaFiNetControlOnly` `BatchNorm1d` 前置卷积偏置零梯度探针 `adam_eps=1e-5`）已冻结进参考输入。此批准不放行 GPU（`#21`）、生产/私有旧权重、现场控制、实验室发布时间戳、S42（`#33`）或后续 PR。
- **双工具链 `ci/cpu.sh`、`ci/wheel.sh`、离线加载与受控 42/42 对照（基于源码 `88ed207`，Windows x64）**：
  - `1.95.0-x86_64-pc-windows-msvc`（`59807616e1fa2540724bfbac14d7976d7e4a3860`）：`ci/cpu.sh` 通过（11 项正交特性边界与单测含 `fusion`、14 项纯标准库单测 `110 tests / OK (skipped=2)`、`native`/`cpu2`/`cpu3`/`cpu4`/`cpu5` 公开回放、`publication`、`project`）；空 `PATH` 无 Python `cpu5_converted_load` `2 passed; 0 failed`（0.10s）；`ci/wheel.sh` 四版 CPython（`3.12.12`、`3.13.14`、`3.14.11`、`3.15.3`）全部 `169/169 OK`（含 `test_cpu5.py` 6/6），`mypy --strict` `Success: no issues found in 1 source file`；正式受控采集 `20270101T023758Z` 通过 **42/42**（`synthetic` 21/21 + `yangquan` 21/21）。
  - `stable-x86_64-pc-windows-msvc`（`rustc 1.100.0`，`0ef1bc386059596dada8fb65b50425aab2ea637a`）：`ci/cpu.sh` 通过（同上）；空 `PATH` 无 Python `cpu5_converted_load` `2 passed; 0 failed`（0.10s）；`ci/wheel.sh` 四版 CPython 全部 `169/169 OK`（含 `test_cpu5.py` 6/6），`mypy --strict` `Success: no issues found in 1 source file`；正式受控采集 `20270101T023758Z` 通过 **42/42**（`synthetic` 21/21 + `yangquan` 21/21）。
  - **跨工具链核对与归档**：两套工具链全部 42 条状态及输入/结果 SHA-256 逐条一致（`SHA_DIFFS=0`）。公开索引归档至 `evidence/{issues,runs}/27.json` 并纳入 `evidence.py::issue_paths()`；十个受控根复算全部 **25/25** 票均为 `受控待复核 0`。
- **双轴审查与修复（`f2a0487`、`3e46a52`、`7042498`、`88ed207`）**：首轮双轴 `/code-review`（Standards 10 项硬违规、Spec 2 项 `BLOCKING`）及增量复审已全部修净（修正 `deadline_exceeded`/`resource_exhausted` 错误码映射、消除 3 处裸 `.expect()`、补齐 `run_minute_trace` 与 `resolve_causal_quality` 严格递增/`cutoff_count == 0`/`x_time.dim(0) == timestamps_ms.len()`/`fit_range`/`scale > 0`/越界/逆因果/非有限/溢出校验、补齐 `lr > 0`/`train_idx` 非空/`optimizer == "adam"`/指标有限性/`f64 -> f32` 溢出与嵌套深度/空数组拦截、加固 `package.rs` 事前零分配 `ByteCounter` 与双倍 safetensors 峰值/清单配额预留及包目录/父目录符号链接与非覆盖校验、补齐 `RunContext` 批内取消与化验预留、脱敏全部 `serde_json` 错误原文、加固 `convert_cpu5_pth.py` 单次读防 TOCTOU/非连续视图与重叠存储别名拦截/`is_junction()`/`fullmatch` SHA-256/`tempfile+fsync+hardlink` 排他原子写及多余 `.pth` 拒绝），并补充全部可证伪单测。
- **离线转换合成旧对象（4/4，空 `PATH` 无 Python）**：`tools/convert_cpu5_pth.py` 在导入 `torch` 前校验普通文件、非符号链接/目录联接与规则表 SHA-256 白名单，拒收非连续视图与共享存储别名，保留 `WaFiNet`/`WaFiNetControlOnly` 各 6 处标量 `int64` `num_batches_tracked` 缓冲。纯 Rust 空 `PATH` 核验全部 4 份 `weights_sha256` 逐位一致、safetensors 往返零差、全部 4 份版本化推理包重载零差及 `WaFiNetControlOnly` 忽略扰动 `x_quality` 零差。
- **边界与未验证项（单列不报通过）**：`OAMNetTrainer` 专用预训练、条件生成与阶段编排归 `#64` 单验（本票未实现）；Linux x86_64 CI（待本批 PR 触发实跑）与 Linux 受控阳泉对照、GPU/CUDA 推理（留 `#21`）、生产/私有旧权重、现场控制、化验真实发布时间、阳泉新基准双模式完整回放（`#31`/`#32`）与 S42（`#33` 缺原始材料，保持 OPEN）。

| 归属与规范 ID | 旧权重导入 | GPU 推理 | 业务验证 | 独立验收摘要 |
|---|---|---|---|---|
| #27 `time_series:fusion:OAMNet` | 合成 `.pth` → `.safetensors` 已验（生产/私有未验） | 适用但未验（留 `#21`） | 适用（阳泉离线窗口已验，现场未验） | 多输入可见性、7 种融合策略、控制标记、可靠性加权、`overlap_head` 无污染、前反向单步更新、加载与分钟级追溯 |
| #27 `time_series:fusion:WaFiNet` | 同上（含 6 处 `int64` BN 缓冲） | 适用但未验（留 `#21`） | 适用（阳泉离线窗口已验，现场未验） | 小波 `symmetric`/`zero` 边界、奇偶输入、多尺度 TCN、`FiLM` 与 `f-CaO` 分钟级因果追溯（`adam_eps=1e-5`） |
| #27 `time_series:fusion:WaFiNetControlOnly` | 同上（含 6 处 `int64` BN 缓冲） | 适用但未验（留 `#21`） | 适用（阳泉离线窗口已验，现场未验） | 仅消费 `x_time`；缺省/原始/扰动 `x_quality` 输出零差、控制扰动敏感、延迟化验零影响、`source="control_only"` |
| #27 `time_series:fusion:WaFiNetV2` | 同上（默认 `group` 归一化，无 BN 缓冲） | 适用但未验（留 `#21`） | 适用（阳泉离线窗口已验，现场未验） | B1 归一化切换、B2 质量残差锚、B3 窗口级 RevIN、常量通道有限性、非法 `norm_type` 拒绝与三开关关闭零差等价 `WaFiNet` |

**历史批次 2b（已通过 [PR #84](https://github.com/bahayonghang/industrytslib_rs/pull/84) 合入 `e2e1427` 并关闭，#23 共 6 个规范 ID）：**

- **预批规则（v2，`frozen02`）**：维护者 `bahayonghang` 于 `2026-12-31T18:44:03Z` 批准[第四批 CPU 表](../../../evidence/rules/4.0.1-cpu-4.json)（剔除 `approval` 后 SHA-256 为 `4ebfd5f2f3a3dd1b0071e790ec243b9d92241a13f2dad3637c0b24104c2249d0`，共 186 条规则，零容差放宽；覆盖 #23 合成与原阳泉双次一致参考 `frozen02`）。此前对 `frozen01` 排查出的三处数学病态探针（`WaveForM/zero_growth` 时间加权求导 `grad_weights=[1.0,-1.0]`、`FreqMoE` 零频列 `adam_eps=1e-5`、`WaveMOE`/`MTWaveMOE` `norm_bias_scale=0.02`）已冻结进参考输入。此批准不放行 GPU、现场控制、S42 或后续 PR。
- **双工具链 `ci/cpu.sh`、`ci/wheel.sh`、离线加载与受控 60/60 对照（基于源码 `dfb37a9`，Windows x64）**：
  - `1.95.0-x86_64-pc-windows-msvc`（`59807616e1fa2540724bfbac14d7976d7e4a3860`）：`ci/cpu.sh` 通过（10 项正交特性边界与单测、12 项纯标准库单测、`native`/`cpu2`/`cpu3`/`cpu4` 公开回放、`publication`、`project`）；空 `PATH` 无 Python `cpu4_converted_load` `1 passed`（0.45s）；`ci/wheel.sh` 四版 CPython（`3.12.12`、`3.13.14`、`3.14.11`、`3.15.3`）全部 `163/163 OK`（含 `test_cpu4.py` 5/5），`mypy --strict` `Success: no issues found in 1 source file`；正式受控采集 `20261231T190127Z` 通过 **60/60**（`synthetic` 30/30 + `yangquan` 30/30）。
  - `stable-x86_64-pc-windows-msvc`（`rustc 1.100.0`，`0ef1bc386059596dada8fb65b50425aab2ea637a`）：`ci/cpu.sh` 通过（同上）；空 `PATH` 无 Python `cpu4_converted_load` `1 passed`（0.44s）；`ci/wheel.sh` 四版 CPython 全部 `163/163 OK`（含 `test_cpu4.py` 5/5），`mypy --strict` `Success: no issues found in 1 source file`；正式受控采集 `20261231T190127Z` 通过 **60/60**（`synthetic` 30/30 + `yangquan` 30/30）。
  - **跨工具链核对与归档**：两套工具链全部 60 条状态及输入/结果 SHA-256 逐条一致（`SHA_DIFFS=0`）。公开索引归档至 `evidence/{issues,runs}/23.json` 并纳入 `evidence.py::issue_paths()`；八个受控根复算全部 **24/24** 票均为 `受控待复核 0`。
- **双轴审查与修复（`dfb37a9`）**：首轮双轴 `/code-review`（Standards 4 类硬违规、Spec 2 项 `BLOCKING`）已全部修净（消除 `WaveForM::f32_buffers` 静默吞错、`WaveMoe::from_state` 保留并校验 `moe.gate.threshold_*`、`decode_model_safetensors`/`rebuild_model` 不再将空 `f32_buf` 静默回退默认滤波器、消除 7 处 `.as_u64().unwrap()` 与错类型回退默认值、`WPMixer` `compute_patch_num` checked 减法与预测任务限定、`convert_cpu4_pth.py` 路径遍历拦截、精确统计活动图构建层数及强断言单测），双轴增量复审均为 **PASS（0 硬违规、0 `BLOCKING`）**。
- **离线转换合成旧对象（6/6，空 `PATH` 无 Python）**：`tools/convert_cpu4_pth.py` 在导入 `torch` 前校验普通文件、非符号链接与规则表 SHA-256 白名单，核验并剥离 `WaveForM`/`WaveForMSharedAdjacency` 各 12 处与 `WaveMOE`/`MTWaveMOE` 各 35 处共享内存别名，拆分 `FreqMoE` 8 处 `complex64` 参数为 `float32` `.real`/`.imag`，保留 `WPMixer` 18 处标量 `int64` `num_batches_tracked` 缓冲。纯 Rust 空 `PATH` 核验全部 6 份 `weights_sha256` 逐位一致、往返零差及 `WaveForM` 权重零差载入 `WaveForMSharedAdjacency`。
- **未验证项（单列不报通过）**：Linux x86_64 CI（待本批 PR 触发实跑）与 Linux 受控阳泉对照、GPU/CUDA 推理（留 `#21`）、生产/私有旧权重、现场控制、化验真实发布时间、阳泉新基准双模式完整回放（`#31`/`#32`）与 S42（`#33` 缺原始材料，保持 OPEN）。

| 归属与规范 ID | 旧权重导入 | GPU 推理 | 业务验证 | 独立验收摘要 |
|---|---|---|---|---|
| #23 `time_series:forecasting:FreqMoE` | 合成 `.pth` → `.safetensors` 已验（生产/私有未验） | 适用但未验（留 `#21`） | 适用（阳泉离线窗口已验，现场未验） | 频带边界、频谱分配、复数独立二阶矩 Adam、`odd_sum_error` 与缺失复数键拒绝 |
| #23 `time_series:forecasting:WaveForM` | 同上（剥离 12 处共享别名） | 适用但未验（留 `#21`） | 适用（阳泉离线窗口已验，现场未验） | 多尺度节点序、手算邻接、`zero_growth` 时间加权梯度与活动图构建计数 |
| #23 `time_series:forecasting:WaveForMSharedAdjacency` | 同上（`WaveForMOptimized` 别名解析） | 适用但未验（留 `#21`） | 适用（阳泉离线窗口已验，现场未验） | 跨尺度复用单次邻接（`adj_build_calls=1`）、节点重排与零差等价 |
| #23 `time_series:forecasting:WaveMOE` | 同上（剥离 35 处共享别名，保留 `threshold_*`） | 适用但未验（留 `#21`） | 适用（阳泉离线窗口已验，现场未验） | 小波边界、TopN 专家容量截断/并列、辅助损失与 5 列拒绝 |
| #23 `time_series:forecasting:MTWaveMOE` | 同上（剥离 35 处共享别名，保留 `threshold_*`） | 适用但未验（留 `#21`） | 适用（阳泉离线窗口已验，现场未验） | 子带顺序、双输出、`use_revin=false` 与额外列切片验收 |
| #23 `time_series:forecasting:WPMixer` | 同上（含 18 处 `int64` BN 缓冲） | 适用但未验（留 `#21`） | 适用（阳泉离线窗口已验，现场未验） | 分解层级、`no_decomposition`、补齐分块、逆变换与非预测任务拒绝 |

**历史批次 2a（已通过 [PR #83](https://github.com/bahayonghang/industrytslib_rs/pull/83) 合入 `f4de615` 并关闭，#17、#20、#30 共 10 个规范 ID）：**

- **预批规则**：维护者 `bahayonghang` 于 `2026-12-31T14:33:26Z` 批准[第三批 CPU 表](../../../evidence/rules/4.0.1-cpu-3.json)（剔除 `approval` 后 SHA-256 为 `fc764dbf8169bb125db80d10a6ca75fbc1eb4eac9a7abdbc93cc185094ef6d1b`，共 318 条规则；覆盖 #17/#20/#30 合成与原阳泉双次一致参考 `frozen04`）。此批准不放行 GPU、现场控制、S42 或后续 PR。
- **双工具链 `ci/cpu.sh` 与 `ci/wheel.sh`（基于源码 `ca4d32d`，Windows x64；其后增量复审修复 `276265e` 已重跑受影响门禁与受控复采）**：
  - `1.95.0-x86_64-pc-windows-msvc`（`59807616e1fa2540724bfbac14d7976d7e4a3860`）：`ci/cpu.sh` 通过（9 项正交特性边界与单测、94 项纯标准库单测、`native`/`cpu2`/`cpu3` 公开回放、`publication`、`project` 与离线 `.safetensors` 无 Python 加载）；`ci/wheel.sh` 四版 CPython（`3.12.12`、`3.13.14`、`3.14.11`、`3.15.3`）全部 `158/158 OK`（含 `test_cpu3.py` 5/5），`mypy --strict` `Success: no issues found in 1 source file`。
  - `stable-x86_64-pc-windows-msvc`（`rustc 1.100.0`，`0ef1bc386059596dada8fb65b50425aab2ea637a`）：`ci/cpu.sh` 通过（同上）；`ci/wheel.sh` 四版 CPython 全部 `158/158 OK`（含 `test_cpu3.py` 5/5），`mypy --strict` `Success: no issues found in 1 source file`。
- **增量复审修复与最新受控对照（源码提交 `276265e`）**：修复 `FutureCvConfig::stage()` 移除 `.expect`、`from_legacy_compat` 前置 `config.validate()`、三处 `impl Respond::respond_forward` 加固、`pg_moead::search_with_replay` 救援前取消检查与新增契约单测；重跑受影响 Cargo 门禁（`its-models` 25、`its-train` conv 2 / future-cv 6 / dlinear 29、`its-decision` 8、双工具链 `its-python --features cpu` 编译）全绿。最新正式受控采集批次 `20261231T161243Z`（私有原件仅留仓库外受控目录）两套工具链各通过 **104/104**（#17: 52/52、#20: 42/42、#30: 10/10），全 104 条 `result_sha256` 跨工具链一致（`SHA_DIFFS=0`）且与前批 `20261231T153422Z` 逐条一致（`DIFF_VS_PREV=0`）。公开索引已同步至 `evidence/{issues,runs}/{17,20,30}.json` 并纳入 `evidence.py` 的 `issue_paths()`；六受控根复算全部 **23/23** 个分票均 `受控待复核 0`。10 项纯标准库单测 `94/94 OK`。
- **离线转换合成旧对象（9/9，空 `PATH` 无 Python）**：#17 的 4 份 `.safetensors`（含校验并剥离 `Forecasting_TCN`/`TCN` 各 12 处 PyTorch `TemporalBlock` 重复共享内存别名）与 #20 的 5 份 `.safetensors`（含 `FutureCVGRUEncDec-legacy_no_qhead.safetensors` 兼容默认权重，隐藏层 `network.1.weight` 非零且输出层 `network.4` 与评估 `y_quality` 严格 0）全部通过纯 Rust 独立加载与往返核验；转换脚本在导入 `torch` 前校验非符号链接与 SHA-256（含模拟符号链接拦截单测）。
- **未验证项（单列不报通过）**：Linux x86_64 CI（待本批 PR 触发实跑）、GPU/CUDA 推理（留 #21）、现场控制、业务真实化验发布时间、阳泉新基准双模式完整回放（#31/#32）与 S42（#33 缺原始材料，保持 OPEN）。

| 归属与规范 ID | 旧权重导入 | GPU 推理 | 业务验证 | 独立验收摘要 |
|---|---|---|---|---|
| #17 `time_series:soft_sensor:CNN` | 离线转换合成 `.pth` → `.safetensors`（无 Python 加载） | 适用但未验（留 #21） | 适用（阳泉孪生样本离线窗口） | 轴向、随机态、尾批与三轮训练对照 |
| #17 `time_series:classification:CNN1D` | 同上 | 适用但未验（留 #21） | 适用（阳泉孪生样本离线窗口） | 分类合同、BatchNorm buffer 与训练对照 |
| #17 `time_series:forecasting:Forecasting_TCN` | 同上（核验并剥离 12 处别名） | 适用但未验（留 #21） | 适用（阳泉孪生样本离线窗口） | 四任务分验、不支持任务拒绝与首层几何 |
| #17 `time_series:soft_sensor:TCN` | 同上（核验并剥离 12 处别名） | 适用但未验（留 #21） | 适用（阳泉孪生样本离线窗口） | 多输出、尾批与 `importance=true` 拒绝 |
| #20 `time_series:forecasting:FutureCVGRUEncDec` | 同上（含 `legacy_no_qhead` 兼容注入） | 适用但未验（留 #21） | 适用（阳泉孪生样本离线窗口） | 负对照（`Respond=false`）与输入梯度探测 |
| #20 `time_series:forecasting:FutureCVGRUFutureCVConcat` | 同上 | 适用但未验（留 #21） | 适用（阳泉孪生样本离线窗口） | 正对照；残差零缩放拒绝声明 `Respond` |
| #20 `time_series:forecasting:FutureCVAdapterIRTransformer` | 同上 | 适用但未验（留 #21） | 适用（阳泉孪生样本离线窗口） | 适配器补齐（允许 `embed="fixed"`）与 `seq_len < pred_len` 拒绝 |
| #20 `time_series:forecasting:FutureCVAdapterPatchTST` | 同上 | 适用但未验（留 #21） | 适用（阳泉孪生样本离线窗口） | 固定默认 `(16, 8)` 切块、就地反传异常与诊断梯度 |
| #20 `direct:training:dual_input` | 不适用（训练器流程） | 不适用（CPU 训练器协议） | 适用（阳泉孪生样本训练窗口） | 掩码池化、`SmoothL1` 可微梯度、零监督跳过、冻结与严格续训 |
| #30 `direct:search:pg_moead_iepsilon` | 不适用（独立搜索引擎） | 不适用（CPU 搜索协议） | 适用（合成与阳泉派生固定输入；完整回放留 #31/#32） | 偏好角点、一般位置 `neighbor_dirs`、重放/自由搜索与中断错误码 |

**历史批次 1（已通过 PR #82 合入 `53aad07` 并关闭）：** [PR #80](https://github.com/bahayonghang/industrytslib_rs/pull/80) 合入后，#18、#19、#29、#34、#35 和 #72 的直接前置均已验收并关闭。按原始三表核验连续 64 分钟，不把化验采样时间视作可见时间。两次独立采集的 141 条合成、119 条原阳泉参考和 28 份合成旧格式对象逐文件一致。

- **原生与双工具链对照**：Windows x64 下 Rust `1.95.0` 与 `stable`（`1.100.0`）的 `ci/cpu.sh`（含 6 条正交特性边界与测试、`tests/consumer --features monitoring` 离线扩展核验、12 个示例动态库链接、`publication`、`project`、P1 与 CPU2 公开回放）与 `ci/wheel.sh`（CPython 3.12.12–3.15.3 四版 wheel、`mypy --strict`、153/153 单测含 `test_cpu2.py` 全 22 规范 ID + #72 四分支）均全绿。源码提交 `cfb364c` 下正式受控采集（批次 `20261230T234100Z`）两套工具链各通过 **260/260**（#18: 62、#19: 90、#29: 31、#34: 20、#35: 50、#72: 7），且全 260 条 `result_sha256` 逐位一致（`SHA_DIFFS=0`）。公开索引已归档至 `evidence/{issues,runs}/{18,19,29,34,35,72}.json` 并纳入 `evidence.py` 的 `issue_paths()`，受控三根复算全部 20 个票号均 `受控待复核 0`。
- **离线转换合成旧对象（28/28，无 Python `PATH`）**：#19 的 15 份 `.safetensors`（`max_weight_diff=0e0`、`max_roundtrip_diff=0e0`）、#34 的 9 份 JSON（`max_abs=7.11e-15`，含 `direct:external:pls` 仅当次拟合管道）、#35 的 4 份 JSON（`max_abs=0e0`）全部通过纯 Rust 独立加载与预测核验；两套转换脚本已补充导入 `torch`/`joblib` 前拦截篡改 SHA-256 的单测。

维护者 `bahayonghang` 于 2026-12-31 00:54 UTC 复核受控结果，批准[本批 CPU 表](../../../evidence/rules/4.0.1-cpu-2.json)及以下适用范围和例外。剔除 `approval` 后的 SHA-256 为 `13d437c62b438837268e46be8b01f0e4e6030ee4a64a8aa683780d3ff310c890`。929 个数值档按任务、输出、精度和单位适用，每个种子逐项复核，不抵消超差。此批准不放行 GPU、现场控制、S42 或后续 PR。

| 归属 | 独立验收 |
|---|---|
| [#18](https://github.com/bahayonghang/industrytslib_rs/issues/18) | 同一多变量切分区分预测 LSTM、软测量 LSTM、GRU 和 Linear。验证别名、递推轴、门序、初态、层间 dropout 和梯度。 |
| [#19](https://github.com/bahayonghang/industrytslib_rs/issues/19) | Transformer、iTransformer、PatchTST 分别核对可见输入、解码前缀、时间标记、尾部填充和通道扰动，分任务验证。 |
| [#29](https://github.com/bahayonghang/industrytslib_rs/issues/29) | 固定基、NURBS、保持、规则平滑和虚拟跟踪分验。核对 55 个参数、50 个自由度、30 步 6 块与最终评分输入，复用 #16 独立响应，不代验现场控制。 |
| [#34](https://github.com/bahayonghang/industrytslib_rs/issues/34) | ElasticNet、Lasso、KNeighbors、LinearRegression、SVR 和直达 PLS 分别比较训练段变换、选参、转换、独立加载与预测。 |
| [#35](https://github.com/bahayonghang/industrytslib_rs/issues/35) | ExtraTrees、GradientBoosting、HistGradientBoosting 和 RandomForest 分别核对分裂、阈值两侧和等号、缺失路由、样本权重、逐树输出和有效轮数。 |
| [#72](https://github.com/bahayonghang/industrytslib_rs/issues/72) | 按折重拟合、调参和测试区扰动，独立核对版本化贡献、漂移、物理残差、标签重复与修订，以及断开服务后的第三方注册、训练、重载和评价。不增算法 ID。 |

### 新增六票的能力判据

下表按[清单](../../../docs/算法迁移清单.csv)的规范名定位，依据固定提交 `6e4c6938`，不是通过记录。模型均须独立训练、加载、CPU 推理、重载、调用 Python 绑定并实测性能。Windows x64 和 Linux x86_64 分验。业务验证均保留，先验原阳泉过程窗口的离线输出或决策，不以合成标签代验现场任务。未测平台、设备和真实业务标签单列。无独立求解要求，不涉及 S42。

| 归属与规范名 | 旧权重、设备和任务边界 |
|---|---|
| #18 `Forecasting_LSTM`、`Linear` | 分别按预测器具名张量导入，保留分类头。前者把时间轴转到输入宽度，沿变量递推；后者共享线性投影。长短预测、分类、插补、异常重构分验。 |
| #18 `VanillaLSTM`、`GRU` | 分别按软测量的循环层和末端映射导入。前者是裸 `LSTM` 的唯一归属。4.0.1 的构建器只查名字，不能假定会拦截错误任务。记录实际误调，Rust 在预测构造前就拒绝。后者核对双偏置、重置门内的隐侧偏置和双向输出。 |
| #19 `Transformer`、`iTransformer`、`PatchTST` | 分别按任务导入，包含适用的位置表和归一化状态。长短预测、分类、插补和异常重构分列。Transformer 按原训练器用已知前缀拼零，不假定掩码能隔离已送入环形卷积的未来真值。iTransformer 核对变量和时间标记，PatchTST 核对右端复制和逐通道还原。未消费的字段作不变性对照。 |
| #29 `fixed_basis`、`nurbs`、`keep_last`、`rule_smoothing`、`virtual_tracking` | 业务验证各自适用。分别验三种固定基、权重归一化、主动保持、向边界中点平移四分之一、代理跟踪。五项无自有可训练权重、推理包或 GPU 模型，均需绑定和计量。保持与平滑有真实评价但不扣进化搜索预算。 |
| #34 `ElasticNet`、`Lasso`、`KNeighbors`、`LinearRegression`、`SVR` | 逐项离线转换可信合成 joblib。前两项的默认交叉验证不是时间折，另用显式过去折选参。近邻保留训练行序；最小二乘核对秩亏多输出；SVR 不隐式包装多目标。 |
| #34 `direct:external:pls` | 原生训练、加载、CPU 推理、重载均适用。按示例转换拟合后的填补器、尺度和 PLS 参数。原脚本只保留内存对象，保存的检查点属于神经模型，不当作 PLS 历史权重。 |
| #35 `ExtraTrees`、`RandomForest`、`GradientBoosting`、`HistGradientBoosting` | 逐项转换可信合成 joblib。前两项含多目标，后两项核对单目标限制。训练器普通拟合与回归器的加权拟合分验，分别保留随机阈值、自助抽样、残差更新、分箱及有效树范围。 |
| #72 时间折和监测 | 关联 Ridge 和第三方闭式解，按事件和版本验收。不把手算训练器登记为新模型，不推定真实化验发布时间或历史检查点。 |

#18 和 #19 的 PyTorch 路径均适用 GPU 推理，先验 CPU f32；CUDA 留待 #21 分平台实测。[4.0.1 预测训练器](https://github.com/bahayonghang/industrytslib/blob/6e4c6938bb58fdf5f7d747aea1da39b2f36c7254/src/industrytslib/core/model_trainers/prediction_trainers/time_series_trainer.py#L609-L619)定义前缀与未来后缀。PatchTST 部分任务和 iTransformer 异常重构对标准差作就地除法，原输入反传报错与保留中间张量的诊断分列，不把诊断结果记为原路径通过。#34 和 #35 的 [MLTrainer 工厂](https://github.com/bahayonghang/industrytslib/blob/6e4c6938bb58fdf5f7d747aea1da39b2f36c7254/src/industrytslib/core/model_trainers/prediction_trainers/ml_trainer.py#L81-L95)及 [PLS 示例](https://github.com/bahayonghang/industrytslib/blob/6e4c6938bb58fdf5f7d747aea1da39b2f36c7254/examples/scripts/tie_oamnet/audit_fcao_model_baselines.py#L449-L490)使用 sklearn 的 CPU 路径，无 GPU 分派。旧对象不交给在线运行时。

### 三端项目与发布

**[三端回放 #16](https://github.com/bahayonghang/industrytslib_rs/pull/80) 已合入并关闭。** 沿用 [#15 的 77 项绑定](../../../evidence/issues/15.json)和 [#13 的 3 项求解](../../../evidence/issues/13.json)。[三端索引](../../../evidence/issues/16.json)覆盖 16 个规范 ID 的 41 项合成和 39 项原阳泉孪生样本。两套 Windows MSVC 工具链分别通过 240 条。每个项目用相同配置和输入分别运行 Rust SDK、CLI 和安装的 Python 包，核对结果、实验清单、配额、错误和运行成本。缺端、输入摘要不符、重复或漏项均不结算。合入树与[九组 CI](https://github.com/bahayonghang/industrytslib_rs/actions/runs/52783116855) 的受测树一致。

回归组合验证固定历史，只改变独立响应包的动作列。历史 Ridge 和 DLinear 均不能充当候选响应。以单位矩阵、标签 `[1, 2]`、无截距和正则系数 1 标定另一份 Ridge，按 `y=h/2+x` 逐行核对历史 `h` 与动作 `x` 的响应。逐批核对一次预测返回的实际行数、目标与两类约束。组合路径只验证跨端一致性和数学契约，不设新的业务通过阈值。独立验证第三方注册、Python 回调和外部乱序回传；取消、错误或迟到的响应不得推进种群。五种子统计仍只适用于二维合成 ZDT1，不代表现场搜索。

**[Python 绑定 #15](https://github.com/bahayonghang/industrytslib_rs/pull/79) 已合入并关闭。** 以干净环境实际安装的 CPU wheel 为入口。下表中 #4、#5、#10、#11 的 15 个规范 ID 均沿用各自的适用性、冻结输入和已批准规则。合成 39 项、原阳泉孪生样本 38 项，逐项关联原生结果与 4.0.1 参考摘要。固定阶和季节差分分列，自动定阶留给 #40。Ridge 的合成旧包只读已验收的离线转换结果，不加载 joblib。两类推理包分别验证 Rust 导出后由 Python 重载、Python 导出后由独立 Rust 进程重载。

Windows x64 上，Rust 1.95.0 和 1.100.0 分别构建常规 CPython 3.12 至 3.15 的 wheel。[安装测试](../../../tests/python)检查窗口、列序、掩码、在线拒绝、异常、视图生命周期、并发取消和双向互读。两种工具链在 CPython 3.12.12 上按[绑定复算规程](../../../docs/迁移验收.md#核对已安装的-python-绑定)各核对 77 项，输入、输出和异常码逐项一致。[索引](../../../evidence/issues/15.json)记录复制原因及耗时，受控输入、输出和派生模型只在库外保存。

**模型发布 #12 已由 [PR #78](https://github.com/bahayonghang/industrytslib_rs/pull/78) 合入并关闭。** [五组 CI](https://github.com/bahayonghang/industrytslib_rs/actions/runs/52644430239) 的受测树与合并提交 `2b78170` 一致。复用 #10 和 #11 的原生 CPU 推理包，只在验证集按原单位均方误差选优，同分保留首项。切换时核对前置版本，旧请求继续使用原包。损坏版本不能替换当前包，冷启动可显式回滚。

Windows x64 上，Rust 1.95.0 和 1.100.0 的[公开契约](../../../evidence/issues/12.json)与影子回放均按三次冷启动核对。合成序列选中 Ridge `fit-40` 和 DLinear `lag`，阳泉选中 `fit-48` 和 `last`，均与独立计算一致。受控结果和临时包不进仓库。[复验命令](../../../docs/迁移验收.md#整包发布的证据)区分两类样本和两个平台的计量口径。

**待实测：[SQL Server #7](https://github.com/bahayonghang/industrytslib_rs/issues/7)。** 维护者于 2026-12-30 改为允许使用 SQL Server 容器，此前的拒绝不再有效。容器只作开发测试，用回环端口、临时证书、合成夹具和临时账户，不接生产库。据此核对加密连接、历史续读、取消、重连和写入分权，实测证据请维护者复核后才能关单。不能用 #6 代验。

| 票和规范 ID | 本票的适用性与验收边界 |
|---|---|
| #4 `direct:preprocess:impute_forward_fill` | 业务验证适用：阳泉控制序列叠加缺口，验原始、填补和有效掩码；无发布时间的化验不作历史特征。 |
| #4 `direct:preprocess:series_difference` | 业务验证适用：阳泉普通、季节差分和跨块恢复，自动定阶归 #40。 |
| #4 `direct:preprocess:smooth_moving_average` | 业务验证适用：阳泉单向简单、加权和指数平滑；不验使用未来值的居中模式。 |
| #13 `optimization:solver:NSGA2` | 业务验证适用：阳泉派生固定种群的可行性、前沿和离线选解行对应；通用算子与混合约束另验。随机协议仅限二维合成 ZDT1，不能替代现场搜索、工业轨迹复核或 S42。 |
| #14 `time_series:forecasting:MambaSimple` | 仅测合成短序列 CPU 扫描的状态、梯度、更新和内存。该算子试验无历史模型包、独立 GPU 任务或业务输出，不裁决整模型的旧权重、设备和业务验证，留 #22 按模型核定。 |

Windows x64 本地 SDK 按 `e205cbc` 的 release 构建复核以下范围。Rust 1.95.0 和 stable 分目录构建，各通过 22 项对照，输出摘要一致。公开索引记录 stable 实测，原始受控结果留在库外。独立复审与维护者审核通过，[四组 CPU 作业](https://github.com/bahayonghang/industrytslib_rs/actions/runs/52514594591) 的文件树与合并提交 `330b436` 相同。

- [#4](../../../evidence/issues/4.json)：合成和阳泉各 9 项。另用原控制表同一 64 分钟窗口做只读文件复验，时间按 UTC+8、控制量同刻可用作离线约定，不推定化验发布时间。历史 8、预测 2，前 48 分钟训练、随后各 8 分钟验证和测试。CSV 和 Parquet 各得 39、7、7 个窗口，批量 7 和 11 的尾批分别为 4 和 9。重载后历史、标签和训练拟合一致。
- [#13](../../../evidence/issues/13.json)：合成和阳泉固定初代经实际提议、去重、外部回传与档案选解。另验合成五种子 ZDT1，末代超体积差中位数为 +0.00217159。
- [#14](../../../evidence/issues/14.json)：合成短序列状态、梯度与一步更新通过，最大绝对误差 5.96e-8。另存 7、128、1024、4096 步的实测峰值。

### 文件窗口之后的验收边界

#5 的十个直达入口均适用业务验证：在 #3 封存的阳泉控制序列上逐列核对，另用合成数据检查相同分支。离线结果不进入在线历史。三端互读、GPU 实机和总清单结算分别归 #15 和 #16、#21 和 #73。

| 票和规范 ID | 原生结果生成前确定的验收边界 |
|---|---|
| #5 `direct:preprocess:impute_linear` | 离线按时间与按行插值，核对不等间隔、端点缺失类型、已知值和掩码。 |
| #5 `direct:preprocess:impute_spline` | 离线三次插补，核对有效拟合点、外推和点数不足。 |
| #5 `direct:preprocess:outlier_iqr` | 离线拟合，核对围栏、尖峰、边界等值和零跨度。 |
| #5 `direct:preprocess:outlier_zscore` | 离线拟合，核对各列标准差、分数、常量和阈值。 |
| #5 `direct:preprocess:smooth_gaussian_kernel` | 离线核距离、带宽、端点、缺口和短序列。 |
| #5 `direct:preprocess:smooth_loess` | 离线局部加权均值，按原实现核对窗口、边界与缺口。 |
| #5 `direct:preprocess:smooth_median` | 单向奇偶窗口与缺口可在线；居中只作离线参考。 |
| #5 `direct:preprocess:smooth_quantile` | 单向分位数可在线；居中只作离线参考，核对最小样本及插值方式。 |
| #5 `direct:preprocess:smooth_savgol` | 离线多项式滤波，核对边界、缺口及短序列。 |
| #5 `direct:preprocess:smooth_spline` | 离线带平滑因子的拟合，核对有效点及端点，不用插补结果代验。 |
| #10 `MLTrainer:regressor:Ridge` | 旧权重适用：仅离线转换 #3 摘要匹配的合成 sklearn joblib；Rust 按版本和列序独立加载。重新训练与导入分验。业务验证适用：阳泉前 48 分钟拟合，核对留出预测反变换。原 sklearn 路径不提供 GPU 推理，本 CPU 实现不声明 GPU 能力。 |
| #11 `time_series:forecasting:DLinear` | 旧权重适用：映射 #3 固定的 PyTorch 具名参数，验证共享与逐列模型，不将权重视作训练状态。业务验证适用：阳泉奇偶长度多通道输入，核对分解、梯度和重载。GPU 推理适用但未验，待 #21 实机独立核对；本票仅放行 CPU f32。 |

#6、#8、#9 是数据源和订阅能力，不新增清单 ID。以同一套可分发的测点和化验修订记录验证历史；已知发布时间由合成夹具提供，不能反推阳泉化验可见时刻。#6 固定 PostgreSQL 17.6 与随 SQLx 编译的 SQLite，核对事务续读、锁、取消、权限和幂等写入。#8 固定 InfluxDB 2.7.12 的 Flux/注释 CSV 与 3.5.0 Core 的 SQL/JSONL，分别验写入、截断和认证。#9 在每个决策时刻核对重启、断流、乱序、背压及失效原因。

Windows x64 已用 Rust 1.95.0 和 stable 分别完成[清洗](../../../evidence/issues/5.json) 48 项、[Ridge](../../../evidence/issues/10.json) 3 项和 [DLinear](../../../evidence/issues/11.json) 8 项。合成 30 项、阳泉 29 项，两套工具链的结果摘要相同。Ridge 旧包只用合成权重，不导出阳泉参数。[实库与订阅](../../../docs/迁移验收.md#实库和订阅的证据)单列，不计入数值覆盖。[两代 InfluxDB 实测及变更审核](https://github.com/bahayonghang/industrytslib_rs/issues/8#issuecomment-8192425653)与[五项 CI](https://github.com/bahayonghang/industrytslib_rs/actions/runs/52559763285)均对应 PR #77 的合入内容。

#9 另用原阳泉控制表的同一段 64 分钟分解炉出口温度做影子回放。按 UTC+8，假设控制量采样即本次可用。历史 8 步，保留 10 分钟，允许乱序 1 分钟。核对原值和前填上限 1 步后取 3 步均值两列。第 32 批确认前断开，从已确认的第 31 批续订。57 个决策窗口共 912 个单元的历史、缺失、填补、有效性和失效原因均与离线一致，结束后配额归零。不据此推定化验发布时间。

Q1 至 Q41 已确认，迁移基线为 Python 4.0.1。[GitHub 迁移规格 #1](https://github.com/bahayonghang/industrytslib_rs/issues/1) 只跟踪进度。按[任务跟踪约定](../../../docs/agents/issue-tracker.md)用原生子票和阻塞关系管理以下 72 项交付。子票列出对应的用户故事、验收条件和负责的规范 ID。编号表示归属，不表示必须串行。

| 阶段 | 子票标识 | 独立验收的结果 |
|---|---|---|
| P1 | T01 至 T15 | 数据到求解的三端运行、独立求解及扫描试验 |
| P2 | T16 至 T20 | 标准时序模型、候选响应、训练恢复与平台实测 |
| P3 | T21 至 T32 | 世界模型、轨迹、搜索和新基准；T32 单独追踪历史缺件 |
| P4 | T33 至 T57 | 其余表格学习、预测、软测量和时序任务 |
| P5 | T58 至 T72 | 生成、强化学习、诊断、专用训练、策略与逐项结算 |

按实时依赖推进无人占用、无竞争 PR、前置已验收的开放子票。维护者于 2026-12-29 授权继续执行含人工票在内的工作，指定原数据集 `阳泉回转窑孪生样本` 为测试数据。#3 先在本地对照这份样本，另保留允许分发的合成小样本和反例。不得用联合训练集替换，不得把事后化验当作当时可见的输入。按[两套阳泉协议](../../../docs/优化与决策.md)分开记录角色与结论。

从 `origin/main` 隔离开发，经独立 PR、双轴评审、平台实测与审批后交付。不改变分诊标签和原生依赖，不以执行授权代替具体规则的预批、受控环境复核或未完成的验收。父票与缺件的 #33 不自动关闭。不发布软件包，不提交原始数据、凭据、受限权重及上游私有代码。

**单独受阻：原 S42 复现。** `V6ROLE_FROZEN_ATTAINABILITY` 引用的 11 项冻结模型与统计文件尚未齐备，另缺 `data_in_control_oamnet_fcao.csv` 等材料。已有原始 CSV 不等于已有训练输入或历史权重。只阻止历史验收，不阻止建立新基准。不得用重训结果补签原实验。

## 决策、交付物与检验入口

所有阶段均须满足[项目范围](../../../README.md)、[领域用语](../../../GLOSSARY.md)和[验收规则](../../../docs/迁移验收.md)。表中“已设计”表示有实施依据，不是运行结果。版本和具体 API 名是候选方案，验收语义和原生覆盖目标不因换库而缩减。

| 交付物与已确认决策 | 工作和验收位置 | 现状 |
|---|---|---|
| 总体架构，Q2、Q9、Q10、Q21、Q22 | [工作区与依赖](../../../docs/架构与接口.md)，P1.1、P1.5 检查独立消费、扩展和组合，P5.4 核查长期能力 | 已设计 |
| 核心接口，Q3、Q12、Q13、Q15、Q16、Q18、Q19、Q24、Q30 | [数据](../../../docs/数据与性能.md)、[模型与训练](../../../docs/架构与接口.md)、[优化与决策](../../../docs/优化与决策.md)，P1.2 至 P3.3 分层检查 | 已设计 |
| 技术选型，Q11、Q14、Q23、Q28、Q29 | [候选组合和替换条件](../../../docs/技术选型.md)，P1.1 锁依赖，P2、P3 核对可微算子，P4 检验同名算法差异 | 待构建验证 |
| 数据与模型规范，Q4、Q17、Q25、Q33 至 Q39 | [可见性与窗口](../../../docs/数据与性能.md)、[模型与实验](../../../docs/模型与实验.md)，P1.2、P1.3、P1.5、P2.2 验证切分、配置、恢复、发布和错误 | 已设计 |
| 算法清单，Q1、Q34、Q41 | [逐项清单](../../../docs/算法迁移清单.csv)，P1.1 建立按任务分解的证据，P5.4 检查遗漏、误计和材料缺口 | 已核对 Python 注册与差集，未结算 Rust 覆盖 |
| 性能，Q7、Q20、Q26、Q27 | [调度和基准](../../../docs/数据与性能.md)，每阶段分别测延迟、优化周期、吞吐量和峰值，禁止跨设备代验 | P1 已有 CPU 冷进程记录，不能外推到生产周期或 GPU |
| Python 调用，Q6、Q31 | [接口与打包](../../../docs/Python接口.md)，P1.5 及后续每阶段验收安装、互操作、批量回调与资源释放 | #15 已实测分层调用；#16 已在安装包实测批量回调、乱序、异常和取消 |
| 分阶段交付，Q5、Q8、Q32、Q40 | 本计划，各阶段按依赖执行。P3.3、P3.H 分开验收新旧业务，P5.4 审核全部适用能力 | 代理票按前置验收结果实施 |

## 顺序与共同完成条件

```mermaid
flowchart TD
    A[P1.1 基线与最小构建] --> B[P1.2 数据与批次]
    B --> C[P1.3 Ridge 与 DLinear]
    A --> D[P1.4 NSGA-II]
    C --> E[P1.5 三端集成]
    D --> E
    A --> F[P1.R 扫描算子试验]
    E --> G[P2.1 标准时序模型]
    G --> H[P2.2 条件预测与训练恢复]
    H --> I[P3.1 状态空间与融合]
    F --> I
    E --> J[P3.2 轨迹与搜索]
    I --> K[P3.3 阳泉新基准]
    J --> K
    I --> L[P3.H 历史复现]
    J --> L
    M[原材料及摘要齐备] --> L
    K --> N[P4 剩余预测与传统学习]
    N --> O[P5 生成、强化学习、诊断与优化]
    O --> P[逐项覆盖结算]
    L --> Q[历史结果单列]
```

[#2](https://github.com/bahayonghang/industrytslib_rs/issues/2) 只验 SDK 与 CLI 的配置和目录、第三方注册、模型包清单预验及最小 CPU 构建。原始记录由 [#3](https://github.com/bahayonghang/industrytslib_rs/issues/3) 制定格式后关联。#3 的目录差集、预批规则、首批真值和证据索引由维护者验收，放行前不得启动 #4、#13 或 #14。独立求解器消费者归 #13。图表示主要依赖，以原生阻塞关系为准，不因单个分支通过而签收整阶段。

每项交付前都要在固定 Python 环境中生成参考输入、输出与规则，登记允许误差、统计方法、设备和种子，再检查 Rust。每次只测试被改动能力及其调用端。官方能力须有独立 Rust 路径、对应 Python 演示和对照、适用的旧权重转换与跨进程重载、性能记录、反例及可追溯清单状态。环境不可用时列出未验证组合，不用 CPU 替代 CUDA，不用别的模型替代失败项。

P1 的对照由 [#3](https://github.com/bahayonghang/industrytslib_rs/issues/3) 提供脱敏参考包或受控复核记录，缺少真值不得签收。13 个预处理入口、Ridge 和 DLinear 的绑定由 [#15](https://github.com/bahayonghang/industrytslib_rs/issues/15) 接收，[#16](https://github.com/bahayonghang/industrytslib_rs/issues/16) 接入 NSGA2 并逐项复核 16 个 ID。平台矩阵从 P2 起复用，新增模型或内核须自行补验，不能沿用既有模型的实测记录。

模型、专用训练、决策组合分票验收。RTC 模型先交付固定输入的直接前向与滚动首步，双模式完整回放由 [#31](https://github.com/bahayonghang/industrytslib_rs/issues/31) 负责。潜空间扩散训练与其 VAE、DiT 同归 [#60](https://github.com/bahayonghang/industrytslib_rs/issues/60)，不反向阻塞基础扩散。清单每个规范 ID 只有一个主责票，复用不重复计数。

各阶段还须逐项完成清单 `阶段` 列筛出的直达入口。P1 的双向插值与居中平滑只验离线或明确的历史协议，生产因果路径必须拒绝未来依赖。P2 验双输入训练。P3 先完成 TimeMixer，再做低频条件模型及适配器。P4、P5 分别补齐统计、实验、采样、诊断和选解流程。每项按清单的验收重点验实际行为，引用同一模型不免验上层流程。

## P1：独立可用的基础计算链

| 编号与前置 | 交付与验收条件 |
|---|---|
| P1.1 基线 | 固定源码、依赖和数据摘要。对照静态清单、显式依赖启用后的 Python 运行目录与任务分派，输出差集和原因。用最小 Rust 2024 工作区验证锁文件、工具链、无 Python 的 CPU 包和独立 `its-opt` 消费者。测试别名歧义、重复注册、未知字段、参数冲突和无设备目录查询。未通过的技术组合不得进入发布清单 |
| P1.2 数据，依赖 P1.1 | 先用小型 CSV、Parquet、SQLite 对照，再接 PostgreSQL、SQL Server、InfluxDB 2.x 与 3.x。按相同的时序夹具验证各源声明的读、写、续读和订阅能力。覆盖分页断点、重复、晚到、修订、停机、跨年、低频化验、填补和跨分区标签。分片重放和在线更新须得到与离线一致的样本、特征和掩码，改未来值不影响历史。每个首批来源单列结果 |
| P1.3 两类训练，依赖 P1.2 | `MLTrainer:regressor:Ridge` 核对展平顺序、截距、正则尺度、秩亏和多输出。`time_series:forecasting:DLinear` 核对分解边界、按列与共享投影、梯度、一步更新、整轮恢复和重载。训练集外加极值，拟合参数不变；改测试集不改变最佳模型。模拟预处理文件缺失、发布冲突和指定版本损坏，不能产生混合包或静默改版 |
| P1.4 独立求解，依赖 P1.1 | `optimization:solver:NSGA2` 完成单批联合评价、约束排序、交叉变异、生存选择、档案、预算、取消和 Ask/Tell。解析解与可枚举小问题验证变量域和可行性；固定种群逐项核对排序和拥挤距离；多种子同预算比较解集。重复输入可合算但照计预算，少行或跨会话 ID 不更新种群，无可行解保留诊断 |
| P1.5 端到端，依赖 P1.3、P1.4 | 同一小样本经 Rust SDK、`industryts-rs run <项目.toml>` 和 `industrytslib_rs.run` 分别训练、重载与预测。再用含候选特征的已训练回归模型组装批量评价问题，验证候选改变预测、目标与约束只用一次预测、结果顺序一致。不得把只读取固定历史的 DLinear 当成候选响应模型。用第三方问题、算子和外部批回调验证扩展；包含取消、失败、视图存活与资源耗尽。验证实验清单能重放并记录首轮性能，不作为真实回转窑验收 |
| P1.R 技术试验，依赖 P1.1 | 从 `MambaSimple` 抽取短序列扫描，验证 CPU 前向、反向和一次更新，记录缺失算子及内存规模。即使试验通过也不把模型记作完成。若梯度不符，定位到首个偏离状态后再做融合优化 |

## P2：多输入预测与训练策略

- **P2.1** 依赖 P1.5。完成清单 P2 的线性、卷积、循环和注意力模型。预测 LSTM 与软测量 LSTM 分开。固定 CNN 随机初态和 dropout，验证输入轴、掩码、逐层结果和权重映射。核对分类与预测两条调用路径，用不同长度、通道、批量和尾批排除偶然同形。
- **P2.2** 依赖 P2.1。以 `FutureCVGRUEncDec` 和 `FutureCVGRUFutureCVConcat` 做负、正对照。固定历史，只改候选，前者主预测不应变化，后者须在已知敏感样本上按参考变化。验证多任务损失、质量监督点、冻结与微调、梯度累积、裁剪和调度。对比不中断与断点恢复，恢复失败不得改成热启动。单独验证 Linux CUDA，记录 Windows CUDA 的独立结果。

## P3：世界模型和阳泉回转窑

- **P3.1** 依赖 P1.R、P2.2。完成 Mamba-1 及相关变体、小波、图传播、专家路由、OAMNet 和 RTC。固定分支而非跟随设备换层。核对分块与整段扫描的状态、反传、子带重构、专家选择和最终响应。分钟级 f-CaO 输入须记录生成模型、训练区、可用时刻及来源，不能用未来化验真值补齐。
- **P3.2** 依赖 P1.4、P1.5，真实响应接入依赖 P3.1。分开核对轨迹编码、投影、限速、分块、联合评价、ε 变化、邻域替换、代表集与最终复核。分别记录初代、额外搜索、缓存、模型行数和约束失败。主动保持、无可执行解、超时、取消或模型错误必须能区分。
- **P3.3 新基准** 依赖 P3.1、P3.2。用原始数据按生产可见性重新训练并冻结权重。温压参考角色下先验 128 条固定候选的两种推演，再另建关闭探针的 PG-MOEA/D 搜索。核对逐步响应、能耗、末点质量、目标、每条约束和选中 ID。按时间滚动影子回放，只出建议。采集单请求和并发训练期间的完整周期时间、峰值内存和拒绝原因。缺失关键可见性证据的区间不能算作通过。
- **P3.H 历史复现** 依赖 P3.1、P3.2 和配套材料。分别依照[两套配置](../../../docs/优化与决策.md)核对清单、摘要、预注册点、种子、角色和原输出。A 走冻结探针，B 按自己的五路变量执行真实搜索。两者结果分报。缺件时停在材料核对，不生成历史通过记录。新基准不依赖这一项。

## P4 和 P5：其余清单与覆盖结算

| 编号 | 工作与验收 |
|---|---|
| P4.1 传统学习 | 依赖 P1.3。完成其余回归器与 TabM，分别核对转换、原生推理、训练与多输出。树模型要用分裂阈值两侧和恰等于阈值、缺失分支、最佳树区间、类别编码样本。完整外部运行时只能给出对照 |
| P4.2 时序任务 | 依赖对应算子。逐项完成 P4 剩余预测、软测量、分类、异常检测、插补和表征任务。先核查基础网络，再验适配器、外部预训练参数、检索库与校准。`GC_LSTM` 的图学习先交付所需 `DE/rand/1/bin` 内核与邻接问题，不能用相关系数图替代。完整 DE 工厂仍在 P5 验收 |
| P5.1 生成与强化学习 | 依赖 P2 的训练状态和 P4 所需编码器。对照扩散、GAN、DQN、PPO、SAC 的训练目标、采样日程、环境终止、目标网络和恢复；按预注册的统计标准比较生成质量与策略回报，不要求随机样本逐项相同 |
| P5.2 诊断与特殊训练 | 依赖已验收的对应骨干。逐个核对诊断器、阈值校准、正常类、事件窗口、误报和延迟。专用训练器分别验预训练、教师与学生、联合微调、切阶段恢复及导出。普通训练器通过不能代验特殊流程 |
| P5.3 其余求解和策略 | 依赖 P1.4、P3.2，按清单完成其余工厂及目录外直接策略。核实 PSO 实际运行的是 PSO，区分通用 MOEA/D 与业务变体。问题定义、动态边界和选解方法另验，不计作新求解器 |
| P5.4 结算 | 按[迁移验收](../../../docs/迁移验收.md)逐 ID、任务、能力、构建、平台与设备核对证据。新增发现先补清单，不能改小分母。缺测试先补参考，缺材料单列，外部实现不算原生。汇总未完成项与历史复现状态，不把注册数当交付数 |

长期能力沿已设计的接口独立交付：以验证集完成时序交叉验证和调参，用只读事件和延迟标签验证解释、漂移及性能监测，用明确单位和边界验证物理约束。不得为这些能力引入核心库必需的外部服务。

## 失败后的处理

运行或对照失败时定位到首个不同的样本、算子、更新或候选事件，保留双方输入版本与差异。修正后使用相同冻结材料重验受影响能力及调用路径。修改目标、误差规则、设备、原始协议或基准数据须开新版本，旧证据不能顺延。读流从已确认位点恢复，训练从兼容完整检查点恢复，发布失败保留原正式指针。任何失败均不得触发设备控制，也不得冒充一次成功保持。
