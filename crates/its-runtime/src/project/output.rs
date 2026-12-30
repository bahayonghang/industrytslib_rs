use std::io::{self, Write};
use std::path::Path;

use its_core::{Error, MemoryPermit, RunContext};
use its_models::PackagePin;
use serde::Serialize;

use super::{Operation, Project, hex, invalid};

/// 原生调用者借用整个 JSON。最后一个字节离开作用域时才归还编码空间。
#[derive(Debug)]
pub struct RunResult {
    data: Vec<u8>,
    permit: MemoryPermit,
    pub(super) run_id: String,
}

impl RunResult {
    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }
}

// 不生成完整的 serde_json::Value 树；扩容时新旧缓冲可能短暂共存。
struct Writer<'a> {
    ctx: &'a RunContext,
    result: RunResult,
    failure: Option<Error>,
}

impl Writer<'_> {
    fn append(&mut self, bytes: &[u8]) -> Result<(), Error> {
        let required = self.result.data.len().saturating_add(bytes.len());
        let capacity = self.result.data.capacity();
        if required > capacity {
            let next = required.max(capacity.saturating_mul(2)).max(1024);
            let permit = self.ctx.reserve(next)?;
            self.result
                .data
                .try_reserve_exact(next - self.result.data.len())
                .map_err(|_| invalid("resource_exhausted", "outputs", "无法扩展项目输出"))?;
            self.result.permit = permit;
        }
        self.result.data.extend_from_slice(bytes);
        Ok(())
    }

    fn json(&mut self, value: &impl Serialize) -> Result<(), Error> {
        self.ctx.check()?;
        serde_json::to_writer(&mut *self, value).map_err(|_| {
            self.failure
                .take()
                .unwrap_or_else(|| invalid("invalid_data", "outputs", "不能编码项目结果"))
        })
    }
}

impl Write for Writer<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.append(bytes).map_err(|err| {
            self.failure = Some(err);
            io::Error::other("写入项目结果失败")
        })?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[derive(Serialize)]
struct Manifest<'a> {
    schema_version: u32,
    run_id: &'a str,
    id: &'a str,
    operation: Operation,
    device: &'static str,
    device_source: &'static str,
    implementation_version: &'static str,
    memory_bytes: usize,
    project_sha256: String,
    input_sha256: String,
    package_sha256: Option<String>,
}

pub(super) struct Output<'a> {
    writer: Writer<'a>,
    package_sha256: Option<String>,
}

impl<'a> Output<'a> {
    pub(super) fn new(ctx: &'a RunContext) -> Result<Self, Error> {
        let result = RunResult {
            data: Vec::new(),
            permit: ctx.reserve(0)?,
            run_id: String::new(),
        };
        let mut writer = Writer {
            result,
            ctx,
            failure: None,
        };
        writer.append(b"{")?;
        Ok(Self {
            writer,
            package_sha256: None,
        })
    }

    /// 摘要取自加载前的清单。加载器校验同一份摘要和每个载荷，不能事后再读另一个版本登记。
    pub(super) fn package<'p>(&mut self, path: &'p Path) -> Result<PackagePin<'p>, Error> {
        let pin = PackagePin::capture(path, self.writer.ctx)?;
        self.package_sha256 = Some(hex(pin.manifest));
        Ok(pin)
    }

    pub(super) fn search(&mut self, search: &impl Serialize) -> Result<(), Error> {
        self.writer.append(b"\"search\":")?;
        self.writer.json(search)?;
        self.writer.append(b",")
    }

    pub(super) fn write(&mut self, outputs: &impl Serialize) -> Result<(), Error> {
        self.writer.append(b"\"outputs\":")?;
        self.writer.json(outputs)?;
        self.writer.append(b",")
    }

    pub(super) fn finish(
        mut self,
        config: &Project,
        project_sha256: String,
        input_sha256: String,
        id_permit: MemoryPermit,
    ) -> Result<RunResult, Error> {
        if config.search.is_none() {
            self.writer.append(b"\"search\":null,")?;
        }
        self.writer.append(b"\"manifest\":")?;
        self.writer.json(&Manifest {
            schema_version: config.schema_version,
            run_id: &config.run_id,
            id: &config.id,
            operation: config.operation,
            device: "cpu",
            device_source: if config.device.is_some() {
                "project"
            } else {
                "default"
            },
            implementation_version: env!("CARGO_PKG_VERSION"),
            memory_bytes: self.writer.ctx.memory_limit(),
            project_sha256,
            input_sha256,
            package_sha256: self.package_sha256,
        })?;
        self.writer.append(b"}")?;
        self.writer.ctx.check()?;
        self.writer.result.permit.merge(id_permit)?;
        Ok(self.writer.result)
    }
}
