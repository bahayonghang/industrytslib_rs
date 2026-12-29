use super::{Protocol, all_revisions, truncated};
use crate::{
    Access, Capability, HistorySource, Observation, Scan, Snapshot, SnapshotBuilder, Source,
};
use its_core::{Error, MemoryPermit, RunContext};
use reqwest::{Client, RequestBuilder, Response, Url, header};
use serde::{Serialize, Serializer};
use sha2::{Digest, Sha256};
use std::{fmt, io, time::Duration};
use tokio::runtime::{Builder, Handle, Runtime};

#[derive(Clone, Copy)]
pub enum Deployment<'a> {
    V2 { org: &'a str, bucket: &'a str },
    V3 { database: &'a str },
}

pub struct Influx<'a> {
    id: &'a str,
    url: Url,
    authorization_bytes: usize,
    deployment: Deployment<'a>,
    client: Client,
    runtime: Option<Runtime>,
}

/// 单次导出不跨请求拼页；清单行数计入区间内的所有修订，不计重复写入。
pub struct History<'a> {
    db: &'a Influx<'a>,
    expected_rows: usize,
}

#[derive(Clone, Copy)]
enum Operation {
    Query,
    Write,
}

// Flux 字符串和 LP 标签使用相同白名单，禁止插值、转义和换行。
fn label(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || "_.-".contains(c))
}

fn validate(id: &str, req: &Scan<'_>) -> Result<(), Error> {
    if req.projection.len() != 1 {
        return Err(Error::new(
            "unsupported_capability",
            "projection",
            id,
            "仅支持单测点历史",
        ));
    }
    let signal = &req.projection[0];
    if ![req.entity, req.segment, &signal.name, &signal.unit]
        .into_iter()
        .all(label)
        || req.samples.is_empty()
        || !(-1439..=1439).contains(&req.utc_offset_minutes)
        || req.samples.start.checked_mul(1_000_000).is_none()
        || req.samples.end.checked_mul(1_000_000).is_none()
        || req.page_bytes == 0
    {
        return Err(Error::new(
            "invalid_scan",
            "scan",
            id,
            "标签、区间或页上限无效",
        ));
    }
    Ok(())
}

// 首遍仅计字节，超过页上限就停止，不为超长标签或浮点展开分配字符串。
struct Remaining(usize);

impl fmt::Write for Remaining {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.0 = self.0.checked_sub(text.len()).ok_or(fmt::Error)?;
        Ok(())
    }
}

impl io::Write for Remaining {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self
            .0
            .checked_sub(bytes.len())
            .ok_or(io::ErrorKind::FileTooLarge)?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

// JSON 编码器直接转义格式化片段，不生成中间 Flux 字符串或复制查询参数。
struct FluxText<'a>(fmt::Arguments<'a>);

impl Serialize for FluxText<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&self.0)
    }
}

#[derive(Serialize)]
struct Dialect {
    header: bool,
    annotations: [&'static str; 3],
}

#[derive(Serialize)]
struct Parameters<'a> {
    entity: &'a str,
    segment: &'a str,
    signal: &'a str,
    unit: &'a str,
    lo: i64,
    hi: i64,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Query<'a> {
    Flux {
        query: FluxText<'a>,
        r#type: &'static str,
        dialect: Dialect,
    },
    Sql {
        db: &'a str,
        format: &'static str,
        q: &'static str,
        params: Parameters<'a>,
    },
}

impl Query<'_> {
    fn encode(&self, id: &str, ctx: &RunContext) -> Result<(Vec<u8>, MemoryPermit), Error> {
        let limit = || Error::new("resource_exhausted", "memory_bytes", id, "查询请求体过大");
        let mut count = Remaining(usize::MAX);
        serde_json::to_writer(&mut count, self).map_err(|_| limit())?;
        let size = usize::MAX - count.0;
        let permit = ctx.reserve(size)?;
        let mut body = Vec::new();
        body.try_reserve_exact(size).map_err(|_| limit())?;
        serde_json::to_writer(&mut body, self).map_err(|_| limit())?;
        Ok((body, permit))
    }
}

// 摘要只覆盖快照判定同版异值的字段，源行号不属于载荷。可空字段单独编码存在位。
fn payload(row: &Observation) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(row.available_at.to_le_bytes());
    hash.update([
        u8::from(row.quality),
        u8::from(row.revised_at.is_some()),
        u8::from(row.values[0].is_some()),
    ]);
    if let Some(time) = row.revised_at {
        hash.update(time.to_le_bytes());
    }
    if let Some(value) = row.values[0] {
        hash.update(value.to_le_bytes());
    }
    hash.finalize().into()
}

fn line(
    lp: &mut impl fmt::Write,
    req: &Scan<'_>,
    row: &Observation,
    digest: &[u8; 32],
) -> fmt::Result {
    let signal = &req.projection[0];
    write!(
        lp,
        "its_history,entity={},segment={},signal={},unit={},sample_id={},revision_id={},payload=",
        req.entity, req.segment, signal.name, signal.unit, row.sample_id, row.revision_id,
    )?;
    for byte in digest {
        write!(lp, "{byte:02x}")?;
    }
    write!(
        lp,
        " available_at={}i,source_row={}i,quality={}",
        row.available_at, row.source_row, row.quality
    )?;
    if let Some(t) = row.revised_at {
        write!(lp, ",revised_at={t}i")?;
    }
    if let Some(v) = row.values[0] {
        write!(lp, ",value={v}")?;
    }
    writeln!(lp, " {}", row.sample_at)
}

impl Deployment<'_> {
    fn protocol(self) -> Protocol {
        match self {
            Self::V2 { .. } => Protocol::Flux,
            Self::V3 { .. } => Protocol::Sql,
        }
    }
}

impl Drop for Influx<'_> {
    fn drop(&mut self) {
        // 连接也可能被移交给异步任务，在那里不能阻塞等待运行时关闭。
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

impl<'a> Influx<'a> {
    /// 同步 SDK 独占当前线程的 Tokio 运行时，不在异步任务内嵌套阻塞。
    pub fn new(
        id: &'a str,
        endpoint: &str,
        deployment: Deployment<'a>,
        token: &str,
    ) -> Result<Self, Error> {
        let invalid = || Error::new("invalid_source", "influx", "influx", "连接配置或凭据无效");
        let url = Url::parse(endpoint).map_err(|_| invalid())?;
        let local = matches!(url.host_str(), Some("127.0.0.1" | "[::1]"));
        if !label(id)
            || !url.username().is_empty()
            || url.password().is_some()
            || url.path() != "/"
            || url.query().is_some()
            || url.fragment().is_some()
            || !(url.scheme() == "https" || (local && url.scheme() == "http"))
            || token.is_empty()
        {
            return Err(invalid());
        }
        let scheme = match deployment {
            Deployment::V2 { org, bucket } if label(org) && label(bucket) => "Token",
            Deployment::V3 { database } if label(database) => "Bearer",
            _ => return Err(invalid()),
        };
        let mut auth =
            header::HeaderValue::from_str(&format!("{scheme} {token}")).map_err(|_| invalid())?;
        auth.set_sensitive(true);
        let authorization_bytes = auth.len();
        let mut headers = header::HeaderMap::new();
        headers.insert(header::AUTHORIZATION, auth);
        let client = Client::builder()
            .default_headers(headers)
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .no_proxy()
            .timeout(Duration::from_secs(15))
            .build()
            .map_err(|_| Error::new("transport", "client", id, "无法初始化 HTTP 客户端"))?;
        let runtime = if Handle::try_current().is_ok() {
            None
        } else {
            Some(
                Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|_| Error::new("transport", "runtime", id, "无法初始化 Tokio"))?,
            )
        };
        Ok(Self {
            id,
            url,
            authorization_bytes,
            deployment,
            client,
            runtime,
        })
    }

    pub fn history(&self, protocol: Protocol, expected_rows: usize) -> Result<History<'_>, Error> {
        if self.deployment.protocol() != protocol {
            return Err(Error::new(
                "unsupported_capability",
                "protocol",
                self.id,
                "部署不支持请求的查询协议",
            ));
        }
        Ok(History {
            db: self,
            expected_rows,
        })
    }

    fn run<T>(&self, task: impl Future<Output = Result<T, Error>>) -> Result<T, Error> {
        match &self.runtime {
            Some(runtime) if Handle::try_current().is_err() => runtime.block_on(task),
            _ => Err(Error::new(
                "unsupported_capability",
                "runtime",
                self.id,
                "同步访问须在 Tokio 任务之外创建和调用",
            )),
        }
    }

    fn post(
        &self,
        operation: Operation,
        ctx: &RunContext,
    ) -> Result<(RequestBuilder, MemoryPermit), Error> {
        let build = |path: &str, parameters: &[(&str, &str)]| {
            // 配置只允许字母数字和 _.-，其中仅非 ASCII 字节需要展开为 %XX。
            let mut len = (self.url.as_str().len() - 1).saturating_add(path.len());
            for &(key, value) in parameters {
                let escaped = value.bytes().filter(|b| !b.is_ascii()).count();
                len = len
                    .saturating_add(key.len() + 2)
                    .saturating_add(value.len())
                    .saturating_add(escaped.saturating_mul(2));
            }
            // URL 增长时按两倍容量预留，另计 HTTP URI、发送行和 Host。
            // 查询还保留一份可重试的 URL；不可变正文与认证头在重试间共享。
            let retry = usize::from(matches!(operation, Operation::Query));
            let bytes = len
                .saturating_mul(2 + 1 + 1 + retry)
                .saturating_add(self.authorization_bytes);
            let permit = ctx.reserve(bytes)?;
            let mut url = self.url.clone();
            url.set_path(path);
            if !parameters.is_empty() {
                url.query_pairs_mut()
                    .extend_pairs(parameters.iter().copied());
            }
            Ok((self.client.post(url), permit))
        };
        match (operation, self.deployment) {
            (Operation::Query, Deployment::V2 { org, .. }) => {
                build("/api/v2/query", &[("org", org)])
            }
            (Operation::Query, Deployment::V3 { .. }) => build("/api/v3/query_sql", &[]),
            (Operation::Write, Deployment::V2 { org, bucket }) => build(
                "/api/v2/write",
                &[("org", org), ("bucket", bucket), ("precision", "ms")],
            ),
            (Operation::Write, Deployment::V3 { database }) => build(
                "/api/v3/write_lp",
                &[
                    ("db", database),
                    ("precision", "millisecond"),
                    ("accept_partial", "true"),
                ],
            ),
        }
    }

    fn query(&self, req: &Scan<'_>, ctx: &RunContext) -> Result<(Vec<u8>, MemoryPermit), Error> {
        let signal = &req.projection[0];
        match self.deployment {
            Deployment::V2 { bucket, .. } => Query::Flux {
                query: FluxText(format_args!(
                    r#"from(bucket: "{bucket}")
                    |> range(start: time(v: {}), stop: time(v: {}))
                    |> filter(fn: (r) => r._measurement == "its_history" and
                        r.entity == "{}" and r.segment == "{}" and
                        r.signal == "{}" and r.unit == "{}")
                    |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")"#,
                    req.samples.start * 1_000_000,
                    req.samples.end * 1_000_000,
                    req.entity,
                    req.segment,
                    signal.name,
                    signal.unit
                )),
                r#type: "flux",
                dialect: Dialect {
                    header: true,
                    annotations: ["group", "datatype", "default"],
                },
            }
            .encode(self.id, ctx),
            Deployment::V3 { database } => {
                // Core 3.5.0 对无类型占位符会在响应头送出后中断 JSONL；明确按毫秒整数绑定。
                Query::Sql {
                    db: database,
                    format: "jsonl",
                    q: "SELECT * FROM its_history WHERE entity = $entity AND segment = $segment \
                          AND signal = $signal AND unit = $unit \
                          AND time >= to_timestamp_millis(CAST($lo AS BIGINT)) \
                          AND time < to_timestamp_millis(CAST($hi AS BIGINT)) \
                          ORDER BY time, sample_id, revision_id",
                    params: Parameters {
                        entity: req.entity,
                        segment: req.segment,
                        signal: &signal.name,
                        unit: &signal.unit,
                        lo: req.samples.start,
                        hi: req.samples.end,
                    },
                }
                .encode(self.id, ctx)
            }
        }
    }

    async fn read_page(&self, req: &Scan<'_>, ctx: &RunContext) -> Result<Vec<u8>, Error> {
        let (mut query, _target) = self.post(Operation::Query, ctx)?;
        let (body, _body) = self.query(req, ctx)?;
        if self.deployment.protocol() == Protocol::Flux {
            query = query.header(header::ACCEPT, "application/csv");
        }
        let query = query
            .header(header::CONTENT_TYPE, "application/json")
            .body(body);
        // 只在尚未接收成功响应头时重试一次。两次发送共享不可变请求体和同一份许可。
        for attempt in 1..=2 {
            ctx.check()?;
            let request = query
                .try_clone()
                .ok_or_else(|| Error::new("transport", "query", self.id, "无法构建查询请求"))?;
            ctx.check()?;
            let result = request.send().await;
            ctx.check()?;
            match result {
                Ok(response) if response.status().is_success() => {
                    return self.page(response, req.page_bytes, ctx).await;
                }
                Ok(response) => {
                    let status = response.status().as_u16();
                    let code = match status {
                        401 | 403 => "authentication",
                        404 | 405 | 501 => "unsupported_capability",
                        429 | 502..=504 if attempt == 1 => continue,
                        _ => "query_failed",
                    };
                    return Err(Error::new(
                        code,
                        "query",
                        self.id,
                        format!("HTTP {status}，attempts={attempt}"),
                    ));
                }
                Err(e) if (e.is_connect() || e.is_timeout()) && attempt == 1 => continue,
                Err(_) => {
                    return Err(Error::new(
                        "transport",
                        "query",
                        self.id,
                        format!("读取请求失败，attempts={attempt}"),
                    ));
                }
            }
        }
        unreachable!()
    }

    async fn page(
        &self,
        mut res: Response,
        cap: usize,
        ctx: &RunContext,
    ) -> Result<Vec<u8>, Error> {
        let limit = || {
            Error::new(
                "resource_exhausted",
                "page_bytes",
                self.id,
                "响应超出页上限",
            )
        };
        if res.content_length().is_some_and(|n| n > cap as u64) {
            return Err(limit());
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(cap).map_err(|_| limit())?;
        loop {
            let next = res.chunk().await;
            ctx.check()?;
            let Some(chunk) = next.map_err(|_| truncated(self.id))? else {
                break;
            };
            if chunk.len() > cap - bytes.len() {
                return Err(limit());
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok(bytes)
    }

    /// 身份、修订号和载荷摘要共同标识存储点，跨批同版异值留给查询端拒绝，不能互相覆盖。
    pub fn write(
        &self,
        req: &Scan<'_>,
        rows: &[Observation],
        ctx: &RunContext,
    ) -> Result<(), Error> {
        ctx.check()?;
        validate(self.id, req)?;
        let too_large = || Error::new("resource_exhausted", "page_bytes", self.id, "写入超页");
        // 单行没有批内冲突，直接借用；多行才需要快照的身份核对和重投合并。
        let mut batch = if rows.len() > 1 {
            let signal = &req.projection[0];
            let mut tags = Remaining(req.page_bytes);
            for tag in [req.entity, req.segment, &signal.name, &signal.unit] {
                fmt::Write::write_str(&mut tags, tag).map_err(|_| too_large())?;
            }
            let mut full = all_revisions(req);
            full.version = None;
            Some(SnapshotBuilder::new(self.id, &full, [0; 32], ctx)?)
        } else {
            None
        };
        for row in rows {
            ctx.check()?;
            if row.values.len() != 1
                || row.values[0].is_some_and(|v| !v.is_finite())
                || row.source_row > i64::MAX as u64
                || !req.samples.contains(&row.sample_at)
                || row.available_at < row.sample_at
            {
                return Err(Error::new(
                    "invalid_observation",
                    "row",
                    self.id,
                    "写入行无效",
                ));
            }
            if let Some(batch) = &mut batch {
                batch.push_with(|| row.clone())?;
            }
        }
        let batch = batch.map(SnapshotBuilder::finish).transpose()?;
        let rows = batch.as_ref().map_or(rows, Snapshot::rows);
        let mut remaining = Remaining(req.page_bytes);
        for row in rows {
            ctx.check()?;
            line(&mut remaining, req, row, &[0; 32]).map_err(|_| too_large())?;
        }
        let size = req.page_bytes - remaining.0;
        let permit = ctx.reserve(size)?;
        let mut lp = String::new();
        lp.try_reserve_exact(size).map_err(|_| {
            Error::new(
                "resource_exhausted",
                "memory_bytes",
                self.id,
                "写入内存不足",
            )
        })?;
        for row in rows {
            ctx.check()?;
            line(&mut lp, req, row, &payload(row)).unwrap();
        }
        drop(batch);
        self.send_lp(lp, permit, ctx)
    }

    /// 原始 LP 接口只提交一次。部分成功或结果未知时，由调用方核对已入库的点。
    pub fn write_lp(&self, lp: String, ctx: &RunContext) -> Result<(), Error> {
        let permit = ctx.reserve(lp.capacity())?;
        self.send_lp(lp, permit, ctx)
    }

    fn send_lp(&self, lp: String, _permit: MemoryPermit, ctx: &RunContext) -> Result<(), Error> {
        ctx.check()?;
        if lp.is_empty() {
            return Err(Error::new(
                "invalid_observation",
                "write",
                self.id,
                "空写入批次",
            ));
        }
        let (request, _target) = self.post(Operation::Write, ctx)?;
        self.run(async {
            ctx.check()?;
            let unknown =
                || Error::new("write_unknown", "write", self.id, "写入未确认，attempts=1");
            let response = request
                .header(header::CONTENT_TYPE, "text/plain")
                .body(lp)
                .send()
                .await
                .map_err(|_| unknown())?;
            let status = response.status().as_u16();
            if status == 204 {
                return Ok(());
            }
            let protocol = self.deployment.protocol();
            if !matches!(status, 400 | 422) {
                return Err(protocol.write_error(self.id, status, &[], ctx));
            }
            const LIMIT: usize = 64 * 1024;
            let _permit = ctx.reserve(LIMIT).map_err(|_| unknown())?;
            let body = self
                .page(response, LIMIT, ctx)
                .await
                .map_err(|_| unknown())?;
            Err(protocol.write_error(self.id, status, &body, ctx))
        })
    }
}

impl Source for History<'_> {
    fn id(&self) -> &str {
        self.db.id
    }

    fn access(&self) -> Access {
        Access::READ_ONLY
    }
}

impl HistorySource for History<'_> {
    fn scan(&self, req: &Scan<'_>, ctx: &RunContext) -> Result<Snapshot, Error> {
        self.db.run(self.scan_async(req, ctx))
    }
}

impl History<'_> {
    pub async fn scan_async(&self, req: &Scan<'_>, ctx: &RunContext) -> Result<Snapshot, Error> {
        self.require(Capability::Read, ctx)?;
        validate(self.id(), req)?;
        let _page = ctx.reserve(req.page_bytes)?;
        let data = self.db.read_page(req, ctx).await?;
        self.db
            .deployment
            .protocol()
            .decode_page(self.id(), req, self.expected_rows, &data, ctx)
    }
}
