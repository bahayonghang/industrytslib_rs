use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::Path;

use its_core::Error;
use serde::de::{MapAccess, Visitor, value::MapAccessDeserializer};
use serde::{Deserialize, Deserializer};
use sha2::{Digest, Sha256};

const MANIFEST: &str = "manifest.json";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackageKind {
    Inference,
    Training,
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

// serde 默认还接受按字段位置排列的数组。清单必须显式写出每个键。
struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        struct Keys<T>(std::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for Keys<T> {
            type Value = Object<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("JSON 对象")
            }

            fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                T::deserialize(MapAccessDeserializer::new(map)).map(Object)
            }
        }

        input.deserialize_map(Keys(std::marker::PhantomData))
    }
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
    fn verify(&self, mut file: File, field: &str) -> Result<(), Error> {
        let io_error = |e: std::io::Error| invalid(format!("{field}.path"), e.to_string());
        if self.length == 0 || file.metadata().map_err(io_error)?.len() != self.length {
            return Err(invalid(format!("{field}.length"), "文件为空或长度不符"));
        }
        if self.sha256.len() != 64 || !self.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(invalid(format!("{field}.sha256"), "需要 64 位十六进制摘要"));
        }

        let mut sha = Sha256::new();
        let mut buffer = [0u8; 32 * 1024];
        let mut total = 0;
        loop {
            match file.read(&mut buffer) {
                Ok(0) => break,
                Ok(n) => {
                    total += n as u64;
                    sha.update(&buffer[..n]);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(io_error(e)),
            }
        }
        if total != self.length {
            return Err(invalid(format!("{field}.length"), "读取期间文件长度改变"));
        }
        for (i, &byte) in sha.finalize().iter().enumerate() {
            if u8::from_str_radix(&self.sha256[2 * i..2 * i + 2], 16) != Ok(byte) {
                return Err(invalid(format!("{field}.sha256"), "文件摘要不符"));
            }
        }
        Ok(())
    }
}

fn check_files(directory: &Path, manifest: &Manifest) -> Result<(), Error> {
    let mut files = HashSet::from([directory.join(MANIFEST)]);
    let mut dirs = HashSet::from([directory.to_owned()]);
    let mut check = |field: &str, Object(spec): &Object<FileSpec>| {
        let key = format!("{field}.path");
        let mut path = directory.to_owned();
        let mut parts = spec.path.split('/').peekable();
        while let Some(part) = parts.next() {
            if part.is_empty() || part.contains(['\\', ':', '\0']) || part.ends_with([' ', '.']) {
                return Err(invalid(key, "需要用 / 分隔的包内相对路径"));
            }
            path.push(part);
            if parts.peek().is_some() && !dirs.contains(&path) {
                if !metadata(&path, &key)?.is_dir() {
                    return Err(invalid(key, "路径中存在链接或非目录项"));
                }
                dirs.insert(path.clone());
            }
        }
        if files.contains(&path) {
            return Err(invalid(key, "文件已被其他项占用"));
        }
        spec.verify(open_file(&path, &key)?, field)?;
        files.insert(path);
        Ok(())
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
        for entry in fs::read_dir(dir).map_err(io_error)? {
            let path = entry.map_err(io_error)?.path();
            if !files.remove(&path) && !dirs.contains(&path) {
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
    let path = directory.join(MANIFEST);
    let file = open_file(&path, MANIFEST)?;
    let mut input = serde_json::Deserializer::from_reader(BufReader::new(file));
    let Object(manifest): Object<Manifest> =
        serde_path_to_error::deserialize(&mut input).map_err(parse_error)?;
    input
        .end()
        .map_err(|e| json_error(MANIFEST, "清单末尾存在多余内容", &e))?;
    manifest.compatible(expected)?;
    check_files(directory, &manifest)
}
