use std::fs;
use std::path::Path;

use its_core::{Error, MemoryPermit, Object, RunContext};
use serde_json::{Value, json};

use super::{Config, DLinear, FlatPrediction, ID, Named, workspace};
use crate::{
    Expected, FileSpec, MANIFEST, Manifest, PackageKind, PackagePin, checked_manifest, invalid,
    payload::{encode, payload, read_object, write},
};

mod state;

#[cfg(test)]
mod tests;

fn io(error: std::io::Error) -> Error {
    invalid("directory", error.to_string())
}

// 解析具名字段和字符串列表时，原文、解码暂存和未填满的数组同时存在。
fn structure(
    directory: &Path,
    file: &FileSpec,
    ctx: &RunContext,
) -> Result<(Config, MemoryPermit), Error> {
    let mut permit = ctx.reserve((file.length as usize).saturating_mul(2 * size_of::<String>()))?;
    let config: Config = read_object(directory, file, "structure", ctx)?;
    // 当前模型和最佳模型只持有同一份结构。
    let bytes = size_of::<Config>()
        + 2 * size_of::<usize>()
        + config.channels.capacity() * size_of::<String>()
        + config.channels.iter().map(String::capacity).sum::<usize>();
    Ok((config, permit.split_off(bytes)?))
}

struct Partition {
    _data: MemoryPermit,
    _index: MemoryPermit,
}

fn tensors<T>(
    directory: &Path,
    file: &FileSpec,
    field: &str,
    ctx: &RunContext,
    decode: impl FnOnce(&[u8]) -> candle_core::Result<T>,
    index: impl FnOnce(&T) -> std::num::Saturating<usize>,
) -> Result<(T, Partition), Error> {
    let error = || {
        Error::new(
            "invalid_package",
            field,
            &file.path,
            "张量格式、参数名称、维度或数值无效",
        )
    };
    // safetensors 的前八字节给出 JSON 头长。仅对头部按元数据展开计费，
    // 数值区另计文件、解码和构建训练变量时可能同时存在的副本。
    let size = usize::try_from(file.length).map_err(|_| error())?;
    let mut buffer = ctx.reserve(size.saturating_mul(3))?;
    let bytes = payload(directory, file, ctx)?;
    let header = u64::from_le_bytes(bytes.first_chunk().copied().ok_or_else(error)?);
    if header > file.length - 8 {
        return Err(error());
    }
    let mut metadata = ctx.reserve((header as usize).saturating_mul(2 * size_of::<String>()))?;
    let result = decode(&bytes).map_err(|_| error())?;
    ctx.check()?;
    // 后续分区解码时，数值、键、映射和列投影仍由本分区持有。
    let retained = Partition {
        _data: buffer.split_off(size - 8 - header as usize)?,
        _index: metadata.split_off(workspace::bytes(index(&result))?)?,
    };
    Ok((result, retained))
}

fn identity(directory: &Path) -> Result<&str, Error> {
    directory
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| invalid("package_id", "需要有效的包目录名"))
}

/// 训练状态交给恢复器后，整组许可保留至本次恢复校验结束。
pub struct TrainingPackage {
    model: DLinear,
    best: DLinear,
    velocity: Named,
    state: Value,
    _partitions: [Partition; 3],
    _structure: MemoryPermit,
    _state: MemoryPermit,
}

impl TrainingPackage {
    /// 一次性交付当前模型、最佳模型、动量和状态。恢复器返回前不能单独释放分区许可。
    /// 恢复后的训练器在下一次计算时按实际工作集计费。
    pub fn restore<T>(
        self,
        initialize: impl FnOnce(DLinear, DLinear, Named, Value) -> Result<T, Error>,
    ) -> Result<T, Error> {
        initialize(self.model, self.best, self.velocity, self.state)
    }
}

/// 发布后由所有读者共享同一份参数和结构许可，不允许取走或改写模型。
pub struct InferencePackage {
    model: DLinear,
    _weights: Partition,
    _structure: MemoryPermit,
}

impl InferencePackage {
    pub fn predict_flat(&self, input: &[f64], ctx: &RunContext) -> Result<FlatPrediction, Error> {
        self.model.project_flat(input, ctx, std::num::Saturating(0))
    }
}

struct Bundle {
    model: DLinear,
    manifest: Manifest,
    _manifest: Option<MemoryPermit>,
    weights: Partition,
    _structure: MemoryPermit,
}

struct Training<'a> {
    best: &'a DLinear,
    velocity: &'a Named,
    state: &'a Value,
}

fn expected<'a>(config: &'a Config, kind: PackageKind, partitions: &'a [String]) -> Expected<'a> {
    Expected {
        id: ID,
        task: "forecasting",
        implementation_version: "1",
        kind,
        columns: &config.channels,
        transforms: &[],
        partitions,
    }
}

// 结构、权重、清单依次写出，三个编码缓冲区不同时存活。仅预留新增工作区，
// 不再为调用方持有的模型本身收费。
fn encoding_bytes(model: &DLinear, package_id: &str) -> Result<usize, Error> {
    use std::num::Saturating as N;

    let config = model.config();
    let names = config
        .channels
        .iter()
        .fold(N(package_id.len()), |sum, name| sum + N(name.len()));
    let columns = N(config.channels.len());
    // 控制字节最多变成六字节的 \uXXXX，每列另有两个引号和分隔符。
    // 1 KiB 覆盖固定字段、十进制整数及两个文件摘要。Vec 翻倍时新旧缓冲可能共存。
    let json = N(1024) + N(6) * names + N(3) * columns;
    let manifest = N(3) * json + names + columns * N(size_of::<Value>());

    // safetensors 一次分配整个分区；Candle 每次另拷出一个张量，最大的是投影矩阵。
    // 每个参数名由模型限定，头项至多两个维度和两个偏移（各 20 位），不超过
    // 192 字节。每项 1 KiB 覆盖头部扩容、对齐、排序、形状及名称索引。
    let matrix = N(config.seq_len) * N(config.pred_len) * N(size_of::<f32>());
    let weights = N(workspace::bytes(workspace::parameters(config))?)
        + matrix
        + N(model.parameters.len()) * N(1024);

    // 固定对象包括清单根、分区、文件描述及其副本和最终摘要。每个对象至多
    // 一个 B 树节点（清单根至多三个），连同固定键值、数组和路径暂存预留 16 KiB。
    let bytes = (N(16 * 1024) + manifest.max(weights)).0;
    if bytes > isize::MAX as usize {
        return Err(Error::new(
            "resource_exhausted",
            "memory_bytes",
            ID,
            "推理包编码工作区过大",
        ));
    }
    Ok(bytes)
}

impl DLinear {
    /// 写入同级临时目录，全部文件落盘且清单检查通过后再整体发布。
    pub fn save_inference(&self, directory: &Path) -> Result<(), Error> {
        self.save_bundle(directory, None, None)
    }

    /// 在同一请求的配额内编码、验包。取消或超时不发布临时目录。
    pub fn save_inference_with_context(
        &self,
        directory: &Path,
        ctx: &RunContext,
    ) -> Result<(), Error> {
        self.save_bundle(directory, None, Some(ctx))
    }

    /// 训练器提供已冻结的最佳模型、具名动量和逐项结构化状态。
    pub fn save_training(
        &self,
        directory: &Path,
        best: &DLinear,
        velocity: &Named,
        state: &Value,
    ) -> Result<(), Error> {
        if self.config() != best.config() {
            return Err(invalid("best", "最佳模型结构与当前模型不一致"));
        }
        self.save_bundle(
            directory,
            Some(Training {
                best,
                velocity,
                state,
            }),
            None,
        )
    }

    fn save_bundle(
        &self,
        directory: &Path,
        training: Option<Training<'_>>,
        ctx: Option<&RunContext>,
    ) -> Result<(), Error> {
        ctx.map_or(Ok(()), RunContext::check)?;
        if directory.try_exists().map_err(io)? {
            return Err(invalid("directory", "不能覆盖已存在的包"));
        }
        let parent = directory
            .parent()
            .ok_or_else(|| invalid("directory", "缺少父目录"))?;
        let package_id = identity(directory)?;
        let encoding = ctx
            .map(|ctx| ctx.reserve(encoding_bytes(self, package_id)?))
            .transpose()?;
        let temporary = tempfile::tempdir_in(parent).map_err(io)?;
        let dir = temporary.path();
        let (kind, partitions) = self.write_bundle(dir, package_id, training, ctx)?;
        drop(encoding);
        ctx.map_or(Ok(()), RunContext::check)?;
        checked_manifest(dir, &expected(self.config(), kind, &partitions), ctx, None)?;
        #[cfg(test)]
        tests::cancel_before_publish();
        ctx.map_or(Ok(()), RunContext::check)?;
        fs::rename(dir, directory).map_err(io)
    }

    fn write_bundle(
        &self,
        dir: &Path,
        package_id: &str,
        training: Option<Training<'_>>,
        ctx: Option<&RunContext>,
    ) -> Result<(PackageKind, Vec<String>), Error> {
        let structure = write(dir, "structure.json", &encode("structure", self.config())?)?;
        ctx.map_or(Ok(()), RunContext::check)?;
        let bytes = self
            .encode()
            .map_err(|_| invalid("weights", "无法编码模型权重"))?;
        ctx.map_or(Ok(()), RunContext::check)?;
        let weights = write(dir, "weights.safetensors", &bytes)?;
        drop(bytes);
        ctx.map_or(Ok(()), RunContext::check)?;
        let mut manifest = json!({
            "schema_version":1, "package_id":package_id, "kind":"inference",
            "id":ID, "task":"forecasting", "implementation_version":"1", "structure_version":1,
            "columns":self.config().channels, "structure":structure, "transforms":[],
            "partitions":[{"name":"weights", "file":weights}],
        });
        let mut partitions = vec!["weights".into()];
        let mut kind = PackageKind::Inference;
        if let Some(training) = training {
            kind = PackageKind::Training;
            partitions.push("best".into());
            manifest["kind"] = json!("training");
            let best = training
                .best
                .encode()
                .map_err(|_| invalid("best", "无法编码最佳模型权重"))?;
            let file = write(dir, "best.safetensors", &best)?;
            manifest["partitions"]
                .as_array_mut()
                .unwrap()
                .push(json!({"name":"best", "file":file}));
            let velocity = safetensors::serialize(training.velocity, None)
                .map_err(|_| invalid("optimizer", "无法编码优化器动量"))?;
            let mut files = json!({"optimizer":write(dir, "optimizer.safetensors", &velocity)?});
            for name in [
                "scheduler",
                "scaler",
                "rng",
                "sampler",
                "progress",
                "selection",
                "snapshot",
                "config",
            ] {
                let value = training
                    .state
                    .get(name)
                    .ok_or_else(|| invalid(name, "缺少训练状态"))?;
                files[name] = write(dir, &format!("{name}.json"), &encode(name, value)?)?;
            }
            manifest["training_state"] = files;
        }
        write(dir, MANIFEST, &encode(MANIFEST, &manifest)?)?;
        Ok((kind, partitions))
    }

    /// 上下文限制包校验与解码工作区，模型在计算时按实际参数计入工作集。
    pub fn load_inference(
        directory: &Path,
        config: &Config,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        Self::load_reserved(directory, config, ctx).map(|(model, _)| model)
    }

    /// 将结构、权重和参数索引的加载许可一并移交给长期持有模型的调用方。
    pub fn load_reserved(
        directory: &Path,
        config: &Config,
        ctx: &RunContext,
    ) -> Result<(Self, MemoryPermit), Error> {
        let bundle = Self::load_bundle(
            directory,
            &expected(config, PackageKind::Inference, &["weights".into()]),
            config,
            None,
            ctx,
        )?;
        let mut permit = bundle._structure;
        permit.merge(bundle.weights._data)?;
        permit.merge(bundle.weights._index)?;
        Ok((bundle.model, permit))
    }

    /// 按发布记录核对清单原文和版本，保留常驻模型占用的加载许可。
    pub fn load_pinned(
        directory: &Path,
        config: &Config,
        pin: PackagePin<'_>,
        ctx: &RunContext,
    ) -> Result<InferencePackage, Error> {
        let bundle = Self::load_bundle(
            directory,
            &expected(config, PackageKind::Inference, &["weights".into()]),
            config,
            Some(pin),
            ctx,
        )?;
        Ok(InferencePackage {
            model: bundle.model,
            _weights: bundle.weights,
            _structure: bundle._structure,
        })
    }

    pub fn load_training(
        directory: &Path,
        config: &Config,
        ctx: &RunContext,
    ) -> Result<TrainingPackage, Error> {
        let Bundle {
            model,
            manifest,
            _manifest,
            weights,
            _structure,
        } = Self::load_bundle(
            directory,
            &expected(
                config,
                PackageKind::Training,
                &["weights".into(), "best".into()],
            ),
            config,
            None,
            ctx,
        )?;
        let (best, best_permit) = tensors(
            directory,
            &manifest.partitions[1].0.file.0,
            "best",
            ctx,
            |bytes| {
                let weights =
                    candle_core::safetensors::load_buffer(bytes, &candle_core::Device::Cpu)?;
                model.with_parameters(weights.into_iter().collect())
            },
            workspace::model_index,
        )?;
        let files = manifest
            .training_state
            .ok_or_else(|| invalid("training_state", "缺少训练状态"))?;
        let (velocity, velocity_permit) = tensors(
            directory,
            &files.optimizer.0,
            "optimizer",
            ctx,
            |bytes| {
                let velocity: Named =
                    candle_core::safetensors::load_buffer(bytes, &candle_core::Device::Cpu)?
                        .into_iter()
                        .collect();
                if !velocity.is_empty()
                    && !model
                        .parameters()
                        .same_shapes(super::NamedView::from(&velocity))
                {
                    candle_core::bail!("动量的参数名或形状与模型不符")
                }
                for value in velocity.values() {
                    super::check_finite(value)?;
                }
                Ok(velocity)
            },
            workspace::named_index,
        )?;
        let sections = [
            ("scheduler", files.scheduler),
            ("scaler", files.scaler),
            ("rng", files.rng),
            ("sampler", files.sampler),
            ("progress", files.progress),
            ("selection", files.selection),
            ("snapshot", files.snapshot),
            ("config", files.config),
        ];
        // 前面解码的状态对象会保留到最后一个分区完成。一次预留所有对象、键和解析暂存。
        let state_bytes = sections
            .iter()
            .try_fold(0usize, |total, (_, Object(file))| {
                total.checked_add(usize::try_from(file.length).ok()?)
            })
            .ok_or_else(|| invalid("training_state", "训练状态大小溢出"))?;
        let state_permit = ctx.reserve(state_bytes.saturating_mul(4 * size_of::<Value>()))?;
        let mut state = json!({});
        for (name, Object(file)) in sections {
            state[name] = state::decode(&payload(directory, &file, ctx)?).map_err(|_| {
                Error::new(
                    "invalid_package",
                    name,
                    &file.path,
                    "训练状态不是有效的 JSON 或存在重复字段",
                )
            })?;
        }
        ctx.check()?;
        Ok(TrainingPackage {
            model,
            best,
            velocity,
            state,
            _partitions: [weights, best_permit, velocity_permit],
            _structure,
            _state: state_permit,
        })
    }

    fn load_bundle(
        directory: &Path,
        wanted: &Expected<'_>,
        config: &Config,
        pin: Option<PackagePin<'_>>,
        ctx: &RunContext,
    ) -> Result<Bundle, Error> {
        ctx.check()?;
        if !config.valid_window() {
            return Err(invalid("structure", "历史、预测长度或滑窗无效"));
        }
        if !config.check_channels(ctx)? {
            return Err(invalid("columns", "列缺失、重复或顺序与配置不一致"));
        }
        let (manifest, permit) = checked_manifest(directory, wanted, Some(ctx), pin)?;
        #[cfg(test)]
        tests::replace_after_check(directory);
        if manifest.package_id != identity(directory)? {
            return Err(invalid("package_id", "包目录与发布标识不符"));
        }
        let (structure, _structure) = structure(directory, &manifest.structure.0, ctx)?;
        if structure != *config {
            return Err(Error::new(
                "invalid_package",
                "structure",
                manifest.structure.0.path,
                "模型结构与配置不一致",
            ));
        }
        let (model, weights) = tensors(
            directory,
            &manifest.partitions[0].0.file.0,
            "weights",
            ctx,
            // 已与预检通过的调用方配置逐项比较，不再为包内结构分配去重表。
            |bytes| Self::decode_validated(structure, bytes),
            workspace::model_index,
        )?;
        Ok(Bundle {
            model,
            manifest,
            _manifest: permit,
            weights,
            _structure,
        })
    }
}
