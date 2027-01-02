use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::Path;

use its_core::{Error, MemoryPermit, Object, RunContext};
use serde::{Deserialize, Deserializer};
use sha2::{Digest, Sha256};

#[cfg(feature = "attention")]
pub mod attention;
#[cfg(feature = "conv")]
pub mod conv;
#[cfg(feature = "dlinear")]
pub mod dlinear;
#[cfg(feature = "ensemble")]
pub mod ensemble;
#[cfg(feature = "frequency")]
pub mod frequency;
#[cfg(feature = "fusion")]
pub mod fusion;
#[cfg(feature = "future-cv")]
pub mod future_cv;
#[cfg(feature = "future-cv-world")]
pub mod future_cv_world;
#[cfg(feature = "graph-lf-world")]
pub mod graph_lf_world;
#[cfg(feature = "mamba")]
pub mod mamba;
#[cfg(feature = "multiscale-mamba")]
pub mod multiscale_mamba;
#[cfg(any(feature = "ridge", feature = "dlinear"))]
mod payload;
#[cfg(feature = "recurrent")]
pub mod recurrent;
#[cfg(feature = "regression")]
pub mod regression;
#[cfg(feature = "ridge")]
pub mod ridge;
#[cfg(any(feature = "ridge", feature = "dlinear"))]
mod score;
#[cfg(any(feature = "ridge", feature = "dlinear"))]
pub use score::SquaredErrorSum;

const MANIFEST: &str = "manifest.json";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackageKind {
    Inference,
    Training,
}

/// 由发布记录冻结的包身份。摘要覆盖整个清单原文，包括末尾空白。
pub struct PackagePin<'a> {
    pub version: &'a str,
    pub manifest: [u8; 32],
}

impl<'a> PackagePin<'a> {
    /// 固定本地包的当前版本。它不是发布授权；加载时仍须验身份、结构和各分区。
    pub fn capture(directory: &'a Path, ctx: &RunContext) -> Result<Self, Error> {
        ctx.check()?;
        if !metadata(directory, "directory")?.is_dir() {
            return Err(invalid("directory", "需要普通包目录"));
        }
        let version = directory
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| invalid("package_id", "包目录名须是有效的版本号"))?;
        let mut file = open_file(&directory.join(MANIFEST), MANIFEST)?;
        let io_error = |err: std::io::Error| invalid(MANIFEST, err.to_string());
        let mut remaining = file.metadata().map_err(io_error)?.len();
        let mut hash = Sha256::new();
        let _permit = ctx.reserve(8192)?;
        let mut buffer = [0u8; 8192];
        while remaining != 0 {
            ctx.check()?;
            let n = remaining.min(buffer.len() as u64) as usize;
            file.read_exact(&mut buffer[..n]).map_err(io_error)?;
            hash.update(&buffer[..n]);
            remaining -= n as u64;
        }
        if file.read(&mut buffer[..1]).map_err(io_error)? != 0 {
            return Err(invalid(MANIFEST, "读取期间清单长度改变"));
        }
        ctx.check()?;
        Ok(Self {
            version,
            manifest: hash.finalize().into(),
        })
    }
}

/// 由配置和注册表确定，不能从待验包反推。
pub struct Expected<'a> {
    pub id: &'a str,
    pub task: &'a str,
    pub implementation_version: &'a str,
    pub kind: PackageKind,
    pub columns: &'a [String],
    pub transforms: &'a [String],
    pub partitions: &'a [String],
}

/// 规范 ID 的三个分段分别为领域、任务和名称。
#[derive(Debug, Clone, Copy)]
pub struct Descriptor {
    pub id: &'static str,
    pub implementation_version: &'static str,
    pub aliases: &'static [&'static str],
}

/// 单行数值预测扩展。声明目录项本身不会获得此能力。
pub trait Predictor {
    fn predict(&self, input: &[f64]) -> Result<f64, Error>;
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    package_id: String,
    kind: PackageKind,
    id: String,
    task: String,
    implementation_version: String,
    structure_version: u32,
    columns: Vec<String>,
    structure: Object<FileSpec>,
    transforms: Vec<Object<NamedFile>>,
    partitions: Vec<Object<NamedFile>>,
    #[serde(default, deserialize_with = "training_state")]
    training_state: Option<TrainingState>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainingState {
    optimizer: Object<FileSpec>,
    scheduler: Object<FileSpec>,
    scaler: Object<FileSpec>,
    rng: Object<FileSpec>,
    sampler: Object<FileSpec>,
    progress: Object<FileSpec>,
    selection: Object<FileSpec>,
    snapshot: Object<FileSpec>,
    config: Object<FileSpec>,
}

// 允许推理包省略此键，但不接受显式 null。
fn training_state<'de, D: Deserializer<'de>>(input: D) -> Result<Option<TrainingState>, D::Error> {
    Object::deserialize(input).map(|Object(state)| Some(state))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NamedFile {
    name: String,
    file: Object<FileSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileSpec {
    path: String,
    length: u64,
    sha256: String,
}

fn invalid(field: impl Into<String>, reason: impl Into<String>) -> Error {
    Error::new("invalid_package", field, MANIFEST, reason)
}

fn json_error(field: &str, detail: &str, error: &serde_json::Error) -> Error {
    invalid(
        field,
        format!(
            "{detail}（第 {} 行，第 {} 列）",
            error.line(),
            error.column()
        ),
    )
}

fn parse_error(error: serde_path_to_error::Error<serde_json::Error>) -> Error {
    let mut field = error.path().to_string();
    let mut detail = "JSON 类型或语法错误";
    // 仅从对象层错误中补回键名。反序列化错误原文可能含有敏感值。
    if let Some((kind @ ("missing field " | "duplicate field " | "unknown field "), tail)) =
        error.inner().to_string().split_once('`')
        && let Some((key, _)) = tail.split_once('`')
    {
        detail = match kind {
            "missing field " => "缺少必需字段",
            "duplicate field " => "字段重复",
            _ => "未知字段",
        };
        if field == "." {
            field = key.to_owned();
        } else if field.rsplit('.').next() != Some(key) {
            field.push('.');
            field.push_str(key);
        }
    }
    json_error(
        if field == "." { MANIFEST } else { &field },
        detail,
        error.inner(),
    )
}

impl Manifest {
    fn compatible(&self, expected: &Expected<'_>) -> Result<(), Error> {
        if self.schema_version != 1 {
            return Err(invalid("schema_version", "仅支持清单格式版本 1"));
        }
        if self.structure_version != 1 {
            return Err(invalid("structure_version", "仅支持模型结构版本 1"));
        }
        if self.package_id.trim().is_empty() {
            return Err(invalid("package_id", "包 ID 不能为空"));
        }
        if self.kind != expected.kind {
            return Err(invalid("kind", "推理包和训练状态不能互用"));
        }
        if self.training_state.is_some() != (self.kind == PackageKind::Training) {
            return Err(invalid("training_state", "仅训练包必须包含完整训练状态"));
        }
        for (field, actual, wanted) in [
            ("id", self.id.as_str(), expected.id),
            ("task", self.task.as_str(), expected.task),
            (
                "implementation_version",
                self.implementation_version.as_str(),
                expected.implementation_version,
            ),
        ] {
            if actual.trim().is_empty() || actual != wanted {
                return Err(invalid(field, "与注册的模型不匹配"));
            }
        }
        let mut seen = HashSet::new();
        if self.columns.is_empty()
            || self.columns != expected.columns
            || self
                .columns
                .iter()
                .any(|s| s.trim().is_empty() || !seen.insert(s))
        {
            return Err(invalid("columns", "列缺失、重复或顺序与配置不一致"));
        }
        if self.partitions.is_empty() {
            return Err(invalid("partitions", "缺少权重分区"));
        }
        for (field, files, wanted) in [
            ("transforms", &self.transforms, expected.transforms),
            ("partitions", &self.partitions, expected.partitions),
        ] {
            if files.len() != wanted.len() {
                return Err(invalid(field, "文件项数量与配置不一致"));
            }
            let mut names = HashSet::new();
            for (i, (Object(item), name)) in files.iter().zip(wanted).enumerate() {
                if item.name.trim().is_empty() || item.name != *name || !names.insert(name) {
                    return Err(invalid(
                        format!("{field}[{i}].name"),
                        "名称为空、重复或与配置不一致",
                    ));
                }
            }
        }
        Ok(())
    }
}

fn metadata(path: &Path, field: &str) -> Result<fs::Metadata, Error> {
    let meta = fs::symlink_metadata(path).map_err(|e| invalid(field, e.to_string()))?;
    // Windows 目录联接也能把后续路径指向包外。
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(invalid(field, "不允许重解析点"));
        }
    }
    Ok(meta)
}

fn open_file(path: &Path, field: &str) -> Result<File, Error> {
    if !metadata(path, field)?.is_file() {
        return Err(invalid(field, "需要包内普通文件"));
    }
    File::open(path).map_err(|e| invalid(field, e.to_string()))
}

impl FileSpec {
    fn verify(
        &self,
        mut file: File,
        field: Option<&str>,
        ctx: Option<&RunContext>,
        mut output: Option<&mut Vec<u8>>,
    ) -> Result<(), Error> {
        let error = |part: &str, reason: &str| match field {
            Some(field) => invalid(format!("{field}.{part}"), reason),
            None => Error::new("invalid_package", part, &self.path, reason),
        };
        let io_error = |e: std::io::Error| error("path", &e.to_string());
        if self.length == 0 || file.metadata().map_err(io_error)?.len() != self.length {
            return Err(error("length", "文件为空或长度不符"));
        }
        if self.sha256.len() != 64 || !self.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(error("sha256", "需要 64 位十六进制摘要"));
        }

        let mut sha = Sha256::new();
        let mut buffer = [0u8; 32 * 1024];
        let mut remaining = self.length;
        loop {
            if let Some(ctx) = ctx {
                ctx.check()?;
            }
            let limit = remaining.saturating_add(1).min(buffer.len() as u64) as usize;
            match file.read(&mut buffer[..limit]) {
                Ok(0) => break,
                Ok(n) => {
                    remaining = remaining
                        .checked_sub(n as u64)
                        .ok_or_else(|| error("length", "读取期间文件长度改变"))?;
                    sha.update(&buffer[..n]);
                    if let Some(bytes) = &mut output {
                        bytes.extend_from_slice(&buffer[..n]);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(io_error(e)),
            }
        }
        if remaining != 0 {
            return Err(error("length", "读取期间文件长度改变"));
        }
        for (i, &byte) in sha.finalize().iter().enumerate() {
            if u8::from_str_radix(&self.sha256[2 * i..2 * i + 2], 16) != Ok(byte) {
                return Err(error("sha256", "文件摘要不符"));
            }
        }
        Ok(())
    }
}

fn check_files<'a>(
    directory: &Path,
    manifest: &'a Manifest,
    ctx: Option<&RunContext>,
) -> Result<(), Error> {
    // 前缀都借用清单中的相对路径，避免为深层目录保存每一级绝对路径副本。
    let mut files = HashSet::from([Path::new(MANIFEST)]);
    let mut dirs = HashSet::from([Path::new("")]);
    let mut check = |field: &str, Object(spec): &'a Object<FileSpec>| {
        let key = format!("{field}.path");
        if spec.path.split('/').any(|part| {
            part.is_empty() || part.contains(['\\', ':', '\0']) || part.ends_with([' ', '.'])
        }) {
            return Err(invalid(key, "需要用 / 分隔的包内相对路径"));
        }
        for (end, _) in spec.path.match_indices('/') {
            if let Some(ctx) = ctx {
                ctx.check()?;
            }
            let prefix = Path::new(&spec.path[..end]);
            if dirs.insert(prefix) && !metadata(&directory.join(prefix), &key)?.is_dir() {
                return Err(invalid(key, "路径中存在链接或非目录项"));
            }
        }
        let path = Path::new(&spec.path);
        if !files.insert(path) {
            return Err(invalid(key, "文件已被其他项占用"));
        }
        spec.verify(
            open_file(&directory.join(path), &key)?,
            Some(field),
            ctx,
            None,
        )
    };
    check("structure", &manifest.structure)?;
    for (group, items) in [
        ("transforms", &manifest.transforms),
        ("partitions", &manifest.partitions),
    ] {
        for (i, Object(item)) in items.iter().enumerate() {
            check(&format!("{group}[{i}].file"), &item.file)?;
        }
    }
    if let Some(state) = &manifest.training_state {
        for (name, file) in [
            ("optimizer", &state.optimizer),
            ("scheduler", &state.scheduler),
            ("scaler", &state.scaler),
            ("rng", &state.rng),
            ("sampler", &state.sampler),
            ("progress", &state.progress),
            ("selection", &state.selection),
            ("snapshot", &state.snapshot),
            ("config", &state.config),
        ] {
            check(&format!("training_state.{name}"), file)?;
        }
    }
    let io_error = |e: std::io::Error| invalid("files", e.to_string());
    for dir in &dirs {
        for entry in fs::read_dir(directory.join(dir)).map_err(io_error)? {
            if let Some(ctx) = ctx {
                ctx.check()?;
            }
            let path = dir.join(entry.map_err(io_error)?.file_name());
            if !files.remove(path.as_path()) && !dirs.contains(path.as_path()) {
                return Err(invalid("files", "包中包含未声明的文件或目录"));
            }
        }
    }
    if !files.is_empty() {
        return Err(invalid("files", "文件路径与目录中实际名称不符"));
    }
    Ok(())
}

/// 在读取模型之前检查指定的不可变目录，不反序列化模型和训练状态。
pub fn check_package(directory: &Path, expected: &Expected<'_>) -> Result<(), Error> {
    checked_manifest(directory, expected, None, None).map(|_| ())
}

// 在缓冲器下方计算摘要，保证送入反序列化器的正是被验收的字节，不另开文件。
struct ManifestSource {
    file: std::io::Take<File>,
    digest: Option<Sha256>,
}

impl Read for ManifestSource {
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        let n = self.file.read(output)?;
        if let Some(digest) = &mut self.digest {
            digest.update(&output[..n]);
        }
        Ok(n)
    }
}

fn checked_manifest(
    directory: &Path,
    expected: &Expected<'_>,
    ctx: Option<&RunContext>,
    pin: Option<PackagePin<'_>>,
) -> Result<(Manifest, Option<MemoryPermit>), Error> {
    if let Some(pin) = &pin
        && (!metadata(directory, "directory")?.is_dir()
            || directory.file_name().and_then(|s| s.to_str()) != Some(pin.version))
    {
        return Err(invalid("package_id", "包目录与指定版本不匹配"));
    }
    let path = directory.join(MANIFEST);
    let file = open_file(&path, MANIFEST)?;
    let len = file
        .metadata()
        .map_err(|e| invalid(MANIFEST, e.to_string()))?
        .len();
    let permit = ctx
        .map(|ctx| {
            // 最密的字符串列表每个元素至少占两个引号和分隔符，预留扩容、解码和路径集合。
            let bytes = usize::try_from(len)
                .ok()
                .and_then(|n| n.checked_mul(2 * size_of::<String>()))
                .and_then(|n| n.checked_add(8192))
                .ok_or_else(|| invalid(MANIFEST, "清单大小溢出"))?;
            ctx.reserve(bytes)
        })
        .transpose()?;
    // 限定预留时看到的长度，多读一字节以区别正常 EOF 与并发追加。
    let mut source = ManifestSource {
        file: file.take(
            len.checked_add(1)
                .ok_or_else(|| invalid(MANIFEST, "清单大小溢出"))?,
        ),
        digest: pin.as_ref().map(|_| Sha256::new()),
    };
    let mut input =
        serde_json::Deserializer::from_reader(BufReader::with_capacity(8192, &mut source));
    let Object(manifest): Object<Manifest> =
        serde_path_to_error::deserialize(&mut input).map_err(parse_error)?;
    input
        .end()
        .map_err(|e| json_error(MANIFEST, "清单末尾存在多余内容", &e))?;
    if source.file.limit() != 1 {
        return Err(invalid(MANIFEST, "读取期间清单长度改变"));
    }
    if let Some(pin) = pin {
        if source.digest.map(|hash| hash.finalize().into()) != Some(pin.manifest) {
            return Err(invalid("manifest.sha256", "清单摘要与指定版本不匹配"));
        }
        if manifest.package_id != pin.version {
            return Err(invalid("package_id", "清单标识与指定版本不匹配"));
        }
    }
    if let Some(ctx) = ctx {
        ctx.check()?;
    }
    manifest.compatible(expected)?;
    check_files(directory, &manifest, ctx)?;
    Ok((manifest, permit))
}
