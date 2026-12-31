use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use its_core::{Error, Object, RunContext};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    Expected, FileSpec, MANIFEST, PackageKind, checked_manifest, invalid, metadata, open_file,
    parse_error,
};

fn encode(field: &str, value: &impl Serialize) -> Result<Vec<u8>, Error> {
    serde_json::to_vec(value).map_err(|_| invalid(field, "无法编码 JSON"))
}

fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> Result<Value, Error> {
    let io = |e: std::io::Error| invalid(name, e.to_string());
    let path = dir.join(name);
    let mut file = File::create_new(&path).map_err(io)?;
    if let Err(reason) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        return Err(match fs::remove_file(path) {
            Ok(()) => io(reason),
            Err(cleanup) => invalid(name, format!("{reason}；清理未写完文件失败：{cleanup}")),
        });
    }
    let mut digest = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(digest, "{byte:02x}").expect("写入字符串不会失败");
    }
    Ok(json!({ "path": name, "length": bytes.len(), "sha256": digest }))
}

fn read_verified_bytes(dir: &Path, spec: &FileSpec, ctx: &RunContext) -> Result<Vec<u8>, Error> {
    let error =
        |field: &str, reason: &str| Error::new("invalid_package", field, &spec.path, reason);
    let mut path = dir.to_owned();
    let mut parts = spec.path.split('/').peekable();
    while let Some(part) = parts.next() {
        path.push(part);
        if parts.peek().is_some() && !metadata(&path, &spec.path)?.is_dir() {
            return Err(error("path", "路径中存在链接或非目录项"));
        }
    }
    let file = open_file(&path, &spec.path)?;
    let len = usize::try_from(spec.length).map_err(|_| error("length", "文件长度溢出"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| error("length", "无法分配文件缓冲区"))?;
    spec.verify(file, None, Some(ctx), Some(&mut bytes))?;
    Ok(bytes)
}

fn read_json<T: DeserializeOwned>(
    dir: &Path,
    spec: &FileSpec,
    field: &str,
    ctx: &RunContext,
) -> Result<T, Error> {
    let bytes = read_verified_bytes(dir, spec, ctx)?;
    let mut input = serde_json::Deserializer::from_slice(&bytes);
    let Object(value) = serde_path_to_error::deserialize(&mut input).map_err(|e| {
        let mut err = parse_error(e);
        if err.field == MANIFEST {
            err.field = field.into();
        }
        err.origin = spec.path.clone();
        err
    })?;
    input
        .end()
        .map_err(|_| Error::new("invalid_package", field, &spec.path, "文件末尾存在多余内容"))?;
    Ok(value)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn save_bundle<S: Serialize, T: Serialize, W: Serialize>(
    dir: &Path,
    package_id: &str,
    id: &str,
    task: &str,
    columns: &[String],
    structure: &S,
    transform: Option<(&str, &T)>,
    weights: &W,
) -> Result<(), Error> {
    if package_id.trim().is_empty() {
        return Err(invalid("package_id", "包 ID 不能为空"));
    }
    fs::create_dir(dir).map_err(|e| invalid("directory", e.to_string()))?;
    let mut created: Vec<&str> = Vec::with_capacity(4);
    let res = (|| -> Result<(), Error> {
        let s_meta = write_file(dir, "structure.json", &encode("structure.json", structure)?)?;
        created.push("structure.json");
        let mut transforms = Vec::new();
        if let Some((name, payload)) = transform {
            let t_meta = write_file(dir, "transform.json", &encode("transform.json", payload)?)?;
            created.push("transform.json");
            transforms.push(json!({ "name": name, "file": t_meta }));
        }
        let w_meta = write_file(dir, "weights.json", &encode("weights.json", weights)?)?;
        created.push("weights.json");
        let manifest = json!({
            "schema_version": 1,
            "package_id": package_id,
            "kind": "inference",
            "id": id,
            "task": task,
            "implementation_version": "1",
            "structure_version": 1,
            "columns": columns,
            "structure": s_meta,
            "transforms": transforms,
            "partitions": [{ "name": "main", "file": w_meta }],
        });
        write_file(dir, MANIFEST, &encode(MANIFEST, &manifest)?)?;
        created.push(MANIFEST);
        Ok(())
    })();
    res.map_err(|mut err| {
        for name in created.iter().rev() {
            if let Err(e) = fs::remove_file(dir.join(name)) {
                err.reason.push_str(&format!("；清理 {name} 失败：{e}"));
            }
        }
        if let Err(e) = fs::remove_dir(dir) {
            err.reason.push_str(&format!("；清理包目录失败：{e}"));
        }
        err
    })
}

pub(super) fn load_bundle<S, T, W>(
    dir: &Path,
    id: &str,
    task: &str,
    columns: &[String],
    expected_structure: &S,
    transform_name: Option<&str>,
    ctx: &RunContext,
) -> Result<(Vec<String>, S, Option<T>, W), Error>
where
    S: DeserializeOwned + PartialEq,
    T: DeserializeOwned,
    W: DeserializeOwned,
{
    let expected_transforms: Vec<String> = transform_name.into_iter().map(str::to_owned).collect();
    let expected_partitions = vec!["main".to_owned()];
    let (manifest, _manifest_permit) = checked_manifest(
        dir,
        &Expected {
            id,
            task,
            implementation_version: "1",
            kind: PackageKind::Inference,
            columns,
            transforms: &expected_transforms,
            partitions: &expected_partitions,
        },
        Some(ctx),
        None,
    )?;
    let structure: S = read_json(dir, &manifest.structure.0, "structure", ctx)?;
    if &structure != expected_structure {
        return Err(Error::new(
            "invalid_package",
            "structure",
            &manifest.structure.0.path,
            "输入窗口、输出顺序或模型参数与配置不一致",
        ));
    }
    let transform: Option<T> = match manifest.transforms.first() {
        Some(item) => Some(read_json(dir, &item.0.file.0, "transform", ctx)?),
        None => None,
    };
    let weights: W = read_json(dir, &manifest.partitions[0].0.file.0, "weights", ctx)?;
    Ok((manifest.columns, structure, transform, weights))
}
