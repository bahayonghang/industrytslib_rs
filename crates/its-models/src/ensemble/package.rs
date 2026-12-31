//! 集成回归推理包（manifest / structure / transform / model）的导出与严格重载。

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use its_core::{Error, Object, RunContext};
use its_ml::ensemble::{
    BinMapper, ClassicNode, ClassicTree, Forest, GradientBoosting, HistGradientBoosting, HistNode,
    HistTree,
};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{
    BinMapperPayload, ClassicNodePayload, ClassicTreePayload, EnsembleModel, HistNodePayload,
    HistTreePayload, IMPLEMENTATION_VERSION, ModelPayload, NativeEnsemble, Structure,
    TransformSpec, invalid,
};
use crate::{
    Expected, FileSpec, MANIFEST, PackageKind, PackagePin, checked_manifest, metadata, open_file,
    parse_error,
};

fn read_payload_bytes(
    directory: &Path,
    spec: &FileSpec,
    ctx: &RunContext,
) -> Result<Vec<u8>, Error> {
    let error =
        |field: &str, reason: &str| Error::new("invalid_package", field, &spec.path, reason);
    let mut path = directory.to_owned();
    let mut parts = spec.path.split('/').peekable();
    while let Some(part) = parts.next() {
        path.push(part);
        if parts.peek().is_some() && !metadata(&path, &spec.path)?.is_dir() {
            return Err(error("path", "路径中存在链接或非目录项"));
        }
    }
    let file = open_file(&path, &spec.path)?;
    let len =
        usize::try_from(spec.length).map_err(|_| error("length", "文件长度超出可读取范围"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| error("length", "无法分配文件缓冲区"))?;
    spec.verify(file, None, Some(ctx), Some(&mut bytes))?;
    ctx.check()?;
    Ok(bytes)
}

fn read_json_object<T: DeserializeOwned>(
    directory: &Path,
    spec: &FileSpec,
    field: &str,
    ctx: &RunContext,
) -> Result<T, Error> {
    let bytes = read_payload_bytes(directory, spec, ctx)?;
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
    ctx.check()?;
    Ok(value)
}

fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> Result<Value, Error> {
    let io = |e: std::io::Error| invalid(name, e.to_string());
    let path = dir.join(name);
    let mut file = File::create_new(&path).map_err(io)?;
    if let Err(reason) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        return Err(match fs::remove_file(path) {
            Ok(()) => io(reason),
            Err(cleanup) => invalid(name, format!("{reason}；清理未写完的文件失败：{cleanup}")),
        });
    }
    let mut digest = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(digest, "{byte:02x}").expect("写入字符串不会失败");
    }
    Ok(json!({ "path": name, "length": bytes.len(), "sha256": digest }))
}

fn to_classic_payload(tree: &ClassicTree) -> ClassicTreePayload {
    ClassicTreePayload {
        nodes: tree
            .nodes()
            .iter()
            .map(|n| ClassicNodePayload {
                feature: n.feature,
                left: n.left,
                right: n.right,
                count: n.count,
                missing_left: n.missing_left,
                missing_only: n.missing_only,
            })
            .collect(),
        thresholds: tree.thresholds(),
        values: tree.node_values().to_vec(),
        node_weights: tree.node_weights().to_vec(),
        candidate_features: tree.candidate_features().to_vec(),
        candidate_thresholds: tree.candidate_thresholds().map(|v| v.to_vec()),
    }
}

fn to_hist_payload(tree: &HistTree) -> HistTreePayload {
    HistTreePayload {
        nodes: tree
            .nodes()
            .iter()
            .map(|n| HistNodePayload {
                feature: n.feature,
                left: n.left,
                right: n.right,
                count: n.count,
                missing_left: n.missing_left,
                missing_only: n.missing_only,
                bin_threshold: n.bin_threshold,
                bitset_idx: n.bitset_idx,
            })
            .collect(),
        thresholds: tree.thresholds(),
        values: tree.node_values().to_vec(),
        left_cat_bitsets: tree.left_cat_bitsets().to_vec(),
    }
}

fn to_model_payload(inner: &NativeEnsemble) -> ModelPayload {
    match inner {
        NativeEnsemble::Forest(f) => ModelPayload::Forest {
            trees: f.trees().iter().map(to_classic_payload).collect(),
            tree_seeds: f.tree_seeds().to_vec(),
            splitter_seeds: f.splitter_seeds().to_vec(),
            sample_indices: f.sample_indices().to_vec(),
        },
        NativeEnsemble::GradientBoosting(gb) => ModelPayload::GradientBoosting {
            initial: gb.initial(),
            trees: gb.trees().iter().map(to_classic_payload).collect(),
            splitter_seeds: gb.splitter_seeds().to_vec(),
            train_score: gb.train_score().to_vec(),
        },
        NativeEnsemble::HistGradientBoosting(h) => {
            let m = h.mapper();
            ModelPayload::HistGradientBoosting {
                bin_seed: h.bin_seed(),
                mapper: BinMapperPayload {
                    n_features: m.n_features,
                    max_bins: m.max_bins,
                    missing_bin: m.missing_bin,
                    categorical_features: m.categorical_features.clone(),
                    feature_order: m.feature_order.clone(),
                    is_categorical_remapped: m.is_categorical_remapped.clone(),
                    categories: m.categories.clone(),
                    bin_thresholds: m.bin_thresholds.clone(),
                    n_bins_non_missing: m.n_bins_non_missing.clone(),
                },
                initial: h.initial(),
                trees: h.trees().iter().map(to_hist_payload).collect(),
                train_score: h.train_score().map(|v| v.to_vec()),
                validation_score: h.validation_score().map(|v| v.to_vec()),
            }
        }
    }
}

fn build_classic_tree(
    n_features: usize,
    n_outputs: usize,
    p: ClassicTreePayload,
    ctx: &RunContext,
) -> Result<ClassicTree, Error> {
    let nodes = p
        .nodes
        .into_iter()
        .map(|n| ClassicNode {
            feature: n.feature,
            left: n.left,
            right: n.right,
            count: n.count,
            missing_left: n.missing_left,
            missing_only: n.missing_only,
        })
        .collect();
    ClassicTree::from_parts(
        n_features,
        n_outputs,
        nodes,
        p.thresholds,
        p.values,
        p.node_weights,
        p.candidate_features,
        p.candidate_thresholds,
        ctx,
    )
}

pub(super) fn build_native(
    structure: &Structure,
    payload: ModelPayload,
    ctx: &RunContext,
) -> Result<NativeEnsemble, Error> {
    match payload {
        ModelPayload::Forest {
            trees,
            tree_seeds,
            splitter_seeds,
            sample_indices,
        } => {
            let params = structure.forest_params()?;
            let built: Result<Vec<_>, _> = trees
                .into_iter()
                .map(|t| build_classic_tree(structure.n_features, structure.n_outputs, t, ctx))
                .collect();
            Ok(NativeEnsemble::Forest(Forest::from_parts(
                &params,
                structure.n_features,
                structure.n_outputs,
                built?,
                tree_seeds,
                splitter_seeds,
                sample_indices,
            )?))
        }
        ModelPayload::GradientBoosting {
            initial,
            trees,
            splitter_seeds,
            train_score,
        } => {
            let params = structure.boosting_params()?;
            let built: Result<Vec<_>, _> = trees
                .into_iter()
                .map(|t| build_classic_tree(structure.n_features, 1, t, ctx))
                .collect();
            Ok(NativeEnsemble::GradientBoosting(
                GradientBoosting::from_parts(
                    &params,
                    structure.n_features,
                    initial,
                    built?,
                    splitter_seeds,
                    train_score,
                )?,
            ))
        }
        ModelPayload::HistGradientBoosting {
            bin_seed,
            mapper,
            initial,
            trees,
            train_score,
            validation_score,
        } => {
            let params = structure.hist_params()?;
            let bm = BinMapper {
                n_features: mapper.n_features,
                max_bins: mapper.max_bins,
                missing_bin: mapper.missing_bin,
                categorical_features: mapper.categorical_features,
                feature_order: mapper.feature_order,
                is_categorical_remapped: mapper.is_categorical_remapped,
                categories: mapper.categories,
                bin_thresholds: mapper.bin_thresholds,
                n_bins_non_missing: mapper.n_bins_non_missing,
            };
            let built: Result<Vec<_>, _> = trees
                .into_iter()
                .map(|t| {
                    let nodes = t
                        .nodes
                        .into_iter()
                        .map(|n| HistNode {
                            feature: n.feature,
                            left: n.left,
                            right: n.right,
                            count: n.count,
                            missing_left: n.missing_left,
                            missing_only: n.missing_only,
                            bin_threshold: n.bin_threshold,
                            bitset_idx: n.bitset_idx,
                        })
                        .collect();
                    HistTree::from_parts(
                        structure.n_features,
                        nodes,
                        t.thresholds,
                        t.values,
                        t.left_cat_bitsets,
                        ctx,
                    )
                })
                .collect();
            Ok(NativeEnsemble::HistGradientBoosting(Box::new(
                HistGradientBoosting::from_parts(
                    &params,
                    bin_seed,
                    bm,
                    initial,
                    built?,
                    train_score,
                    validation_score,
                )?,
            )))
        }
    }
}

impl EnsembleModel {
    /// 在新目录导出版本化原生推理包（清单最后写入，绝不覆盖既有目录）。
    pub fn save(&self, directory: &Path, package_id: &str) -> Result<(), Error> {
        if package_id.trim().is_empty() {
            return Err(invalid("package_id", "包 ID 不能为空"));
        }
        fs::create_dir(directory).map_err(|e| invalid("directory", e.to_string()))?;
        let mut created = [""; 4];
        let mut count = 0;
        let encode = |field: &str, bytes: Result<Vec<u8>, serde_json::Error>| {
            bytes.map_err(|e| invalid(field, e.to_string()))
        };
        let result = (|| -> Result<(), Error> {
            let s_bytes = encode("structure.json", serde_json::to_vec(&self.structure))?;
            let structure = write_file(directory, "structure.json", &s_bytes)?;
            created[count] = "structure.json";
            count += 1;

            let t_bytes = encode("transform.json", serde_json::to_vec(&self.transform))?;
            let transform = write_file(directory, "transform.json", &t_bytes)?;
            created[count] = "transform.json";
            count += 1;

            let m_bytes = encode(
                "model.json",
                serde_json::to_vec(&to_model_payload(&self.inner)),
            )?;
            let model = write_file(directory, "model.json", &m_bytes)?;
            created[count] = "model.json";
            count += 1;

            let manifest = json!({
                "schema_version": 1,
                "package_id": package_id,
                "kind": "inference",
                "id": self.structure.kind.id(),
                "task": "regressor",
                "implementation_version": IMPLEMENTATION_VERSION,
                "structure_version": 1,
                "columns": self.columns,
                "structure": structure,
                "transforms": [{ "name": "transform", "file": transform }],
                "partitions": [{ "name": "main", "file": model }],
            });
            let manifest_bytes = encode(MANIFEST, serde_json::to_vec(&manifest))?;
            write_file(directory, MANIFEST, &manifest_bytes)?;
            created[count] = MANIFEST;
            count += 1;
            Ok(())
        })();
        result.map_err(|mut error| {
            for name in created[..count].iter().rev() {
                if let Err(e) = fs::remove_file(directory.join(name)) {
                    error.reason.push_str(&format!("；清理 {name} 失败：{e}"));
                }
            }
            if let Err(e) = fs::remove_dir(directory) {
                error.reason.push_str(&format!("；清理包目录失败：{e}"));
            }
            error
        })
    }

    pub fn load(
        directory: &Path,
        columns: Vec<String>,
        expected: &Structure,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        Self::load_expected(directory, &columns, expected, None, ctx)
    }

    pub fn load_pinned(
        directory: &Path,
        columns: &[String],
        expected: &Structure,
        pin: PackagePin<'_>,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        Self::load_expected(directory, columns, expected, Some(pin), ctx)
    }

    fn load_expected(
        directory: &Path,
        columns: &[String],
        expected: &Structure,
        pin: Option<PackagePin<'_>>,
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        expected.validate(columns)?;
        let (manifest, _manifest_permit) = checked_manifest(
            directory,
            &Expected {
                id: expected.kind.id(),
                task: "regressor",
                implementation_version: IMPLEMENTATION_VERSION,
                kind: PackageKind::Inference,
                columns,
                transforms: &["transform".into()],
                partitions: &["main".into()],
            },
            Some(ctx),
            pin,
        )?;
        let structure: Structure =
            read_json_object(directory, &manifest.structure.0, "structure", ctx)?;
        if &structure != expected {
            return Err(Error::new(
                "invalid_package",
                "structure",
                &manifest.structure.0.path,
                "模型结构或超参数与配置不一致",
            ));
        }
        let transform: TransformSpec = read_json_object(
            directory,
            &manifest.transforms[0].0.file.0,
            "transform",
            ctx,
        )?;
        if let TransformSpec::Standardize(stdz) = &transform {
            stdz.validate()?;
        }
        let payload: ModelPayload =
            read_json_object(directory, &manifest.partitions[0].0.file.0, "model", ctx)?;
        let inner = build_native(&structure, payload, ctx).map_err(|e| {
            if e.code == "invalid_ensemble" {
                Error::new(
                    "invalid_package",
                    e.field,
                    &manifest.partitions[0].0.file.0.path,
                    e.reason,
                )
            } else {
                e
            }
        })?;
        Ok(Self {
            columns: manifest.columns,
            structure,
            transform,
            inner,
        })
    }
}
