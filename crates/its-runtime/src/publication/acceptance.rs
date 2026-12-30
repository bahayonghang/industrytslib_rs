//! 将业务契约、验证选优结果和固定样本绑定到同一份推理清单。父子进程独立解码。

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

use its_core::{Error, MemoryPermit, Object, RunContext};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::journal::{local, version_name};
use super::{Best, Candidate, Contract, Hash, Loaded, LocalStore, hex, invalid, io};

const ACCEPTANCE: &str = "acceptance.json";

/// 校验器的独立内存配额不足。只用退出状态传递原因，不转发子进程诊断文本。
pub const VERIFIER_RESOURCE_EXHAUSTED: u8 = 3;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Proof<C, T, S> {
    schema_version: u32,
    version: T,
    run_id: T,
    validation_mse: f64,
    contract: C,
    manifest: Hash,
    input: S,
    output: Hash,
}

pub(super) struct Warm {
    pub model: Loaded,
    pub run_id: String,
    pub validation_mse: f64,
    pub output: Hash,
    _permit: MemoryPermit,
}

fn manifest_hash(path: &Path, ctx: &RunContext) -> Result<Hash, Error> {
    let mut hash = Sha256::new();
    let mut file = File::open(path).map_err(io)?;
    let mut buf = [0; 8192];
    loop {
        ctx.check()?;
        let n = file.read(&mut buf).map_err(io)?;
        if n == 0 {
            return Ok(hash.finalize().into());
        }
        hash.update(&buf[..n]);
    }
}

impl Candidate {
    pub(super) fn write(
        dir: &Path,
        version: &str,
        best: &Best<'_>,
        input: &[f64],
        ctx: &RunContext,
    ) -> Result<Self, Error> {
        let output = best.probe(input, ctx)?;
        let model = dir.join(version);
        best.export(&model, version, ctx)?;
        let proof = Proof {
            schema_version: 1,
            version,
            run_id: best.run_id(),
            validation_mse: best.mse(),
            contract: best.contract(),
            manifest: manifest_hash(&model.join("manifest.json"), ctx)?,
            input,
            output,
        };
        let path = dir.join(ACCEPTANCE);
        let mut file = std::io::BufWriter::new(File::create_new(&path).map_err(io)?);
        serde_json::to_writer(&mut file, &proof).map_err(|_| invalid(ACCEPTANCE))?;
        file.flush().map_err(io)?;
        file.get_ref().sync_all().map_err(io)?;
        Ok(Self {
            version: version.into(),
            acceptance: manifest_hash(&path, ctx)?,
        })
    }
}

pub(super) fn reload(
    directory: &Path,
    digest: Hash,
    expected: Option<(&str, &Contract)>,
    ctx: &RunContext,
) -> Result<Warm, Error> {
    ctx.check()?;
    local(directory, true)?;
    let path = directory.join(ACCEPTANCE);
    local(&path, false)?;
    let mut file = File::open(path).map_err(io)?;
    // 在分配前核预算。一个 JSON 字节最多展开成一个元素，覆盖字符串表、样本与解析暂存。
    let n = usize::try_from(file.metadata().map_err(io)?.len()).map_err(|_| invalid(ACCEPTANCE))?;
    let mut permit = ctx.reserve(
        n.checked_mul(2 * size_of::<String>())
            .ok_or_else(|| invalid(ACCEPTANCE))?,
    )?;
    let mut bytes = vec![0; n];
    for block in bytes.chunks_mut(8192) {
        ctx.check()?;
        file.read_exact(block).map_err(io)?;
    }
    if file.read(&mut [0]).map_err(io)? != 0 || Hash::from(Sha256::digest(&bytes)) != digest {
        return Err(invalid(ACCEPTANCE));
    }
    let Object(proof): Object<Proof<Object<Contract>, String, Vec<f64>>> =
        serde_json::from_slice(&bytes).map_err(|_| invalid(ACCEPTANCE))?;
    let contract = proof.contract.0;
    version_name(&proof.version)?;
    if expected.is_none() && directory.file_name().and_then(|v| v.to_str()) != Some(&proof.version)
    {
        return Err(invalid("version"));
    }
    contract.check()?;
    if proof.schema_version != 1
        || proof.run_id.trim().is_empty()
        || !proof.validation_mse.is_finite()
        || proof.validation_mse < 0.
        || expected.is_some_and(|(v, c)| v != proof.version || *c != contract)
    {
        return Err(invalid("acceptance"));
    }
    let model = Loaded::load(
        &directory.join(&proof.version),
        &proof.version,
        proof.manifest,
        &contract,
        ctx,
    )?;
    let output = model.probe(&contract, &proof.input, ctx)?;
    if output != proof.output {
        return Err(invalid("prediction"));
    }
    ctx.check()?;
    Ok(Warm {
        model,
        _permit: permit.split_off(proof.run_id.capacity())?,
        run_id: proof.run_id,
        validation_mse: proof.validation_mse,
        output,
    })
}

/// 供独立验证程序使用。只有完整重载并实际计算出固定输出后才返回预测摘要。
pub fn verify(directory: &Path, digest: Hash, limit: usize) -> Result<Hash, Error> {
    let warm = reload(directory, digest, None, &RunContext::new(limit, None))?;
    Ok(warm.output)
}

impl LocalStore {
    pub(super) fn verify_process(
        &self,
        directory: &Path,
        digest: Hash,
        output: Hash,
        ctx: &RunContext,
    ) -> Result<(), Error> {
        ctx.check()?;
        let failed = |reason| Error::new("verification_failed", "worker", "publication", reason);
        let mut child = Command::new(&self.verifier)
            .arg(directory)
            .arg(hex(digest))
            .arg(self.worker_limit.to_string())
            .env_remove("RUST_LOG")
            .env("RAYON_NUM_THREADS", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| failed("无法启动独立校验器"))?;
        // 受信校验器最多写一行摘要。取消时先回收子进程而非留下后台计算。
        loop {
            match ctx.check().and_then(|_| child.try_wait().map_err(io)) {
                Err(error) => {
                    let killed = child.kill();
                    let status = child.wait().map_err(io)?;
                    if !status.success()
                        && let Err(e) = killed
                        && e.kind() != std::io::ErrorKind::InvalidInput
                    {
                        return Err(io(e));
                    }
                    return Err(error);
                }
                Ok(Some(status)) if !status.success() => {
                    let reason = if status.code() == Some(i32::from(VERIFIER_RESOURCE_EXHAUSTED)) {
                        "resource_exhausted：独立校验器内存配额不足"
                    } else {
                        "独立重载或固定样本预测失败"
                    };
                    return Err(failed(reason));
                }
                Ok(Some(_)) => break,
                Ok(None) => std::thread::sleep(Duration::from_millis(2)),
            }
        }
        let mut response = String::new();
        child
            .stdout
            .take()
            .unwrap()
            .take(67)
            .read_to_string(&mut response)
            .map_err(io)?;
        if response != format!("{}\n", hex(output)) {
            return Err(failed("独立校验器返回的预测摘要不符"));
        }
        ctx.check()
    }
}
