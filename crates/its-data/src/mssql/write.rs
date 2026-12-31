use super::{
    BoolRowWriter, Capability, Digest, Error, MemoryPermit, MssqlSource, RunContext, Sha256,
    Source, begin_write_tx, commit_tx, exec_sp_no_rows, nvarchar_param, param, rollback_tx,
    run_query_single_row,
};
use mssql_tds::datatypes::sqltypes::SqlType;
use mssql_tds::message::parameters::rpc_parameters::RpcParameter;

/// 幂等键在结果表中唯一，不得跨任务或快照复用。
pub struct Submission<'a> {
    pub key: &'a str,
    pub run_id: &'a str,
    pub snapshot: [u8; 32],
    pub payload: &'a [u8],
}

#[derive(Debug)]
pub struct Receipt {
    pub digest: [u8; 32],
    pub inserted: bool,
}

// UPDLOCK + HOLDLOCK 在主键索引范围上串行化同键并发写，避免竞争时抛出重复键异常。
const INSERT: &str = "INSERT INTO its_results (idempotency_key,run_id,snapshot,digest,payload)
    SELECT @P1,@P2,@P3,@P4,@P5
    WHERE NOT EXISTS (
        SELECT 1 FROM its_results WITH (UPDLOCK, HOLDLOCK)
        WHERE idempotency_key=@P1
    )";

// 补查 DATALENGTH 以消除 SQL Server 等值比较忽略尾随空格的差异。
const VERIFY: &str = "SELECT CASE
        WHEN DATALENGTH(idempotency_key)=DATALENGTH(@P1)
         AND run_id=@P2 AND DATALENGTH(run_id)=DATALENGTH(@P2)
         AND snapshot=@P3 AND digest=@P4
        THEN CAST(1 AS BIT) ELSE CAST(0 AS BIT) END AS same
    FROM its_results WHERE idempotency_key=@P1";

impl MssqlSource {
    fn submission(
        &self,
        batch: &Submission<'_>,
        ctx: &RunContext,
        bound_payload: usize,
    ) -> Result<(MemoryPermit, [u8; 32]), Error> {
        self.require(Capability::Write, ctx)?;
        if batch.key.is_empty() || batch.run_id.is_empty() {
            return Err(Error::new(
                "invalid_submission",
                "write",
                self.id(),
                "缺少幂等键或任务 ID",
            ));
        }
        let permit = self.bindings(
            ctx,
            &[
                super::str_binding_bytes(batch.key),
                super::str_binding_bytes(batch.run_id),
                batch.snapshot.len(),
                size_of::<[u8; 32]>(),
                bound_payload,
            ],
        )?;
        Ok((permit, Sha256::digest(batch.payload).into()))
    }

    fn verify_params(batch: &Submission<'_>, digest: &[u8; 32]) -> Vec<RpcParameter> {
        vec![
            param("@P1", nvarchar_param(batch.key)),
            param("@P2", nvarchar_param(batch.run_id)),
            param("@P3", SqlType::VarBinary(Some(batch.snapshot.to_vec()), 32)),
            param("@P4", SqlType::VarBinary(Some(digest.to_vec()), 32)),
        ]
    }

    async fn verify(
        &self,
        conn: &mut mssql_rs::PooledConnection,
        batch: &Submission<'_>,
        digest: &[u8; 32],
        ctx: &RunContext,
    ) -> Result<bool, Error> {
        let mut writer = BoolRowWriter::default();
        let params = Self::verify_params(batch, digest);
        let found =
            run_query_single_row(self, conn, "receipt", VERIFY, params, &mut writer, ctx).await?;
        let same = if found { Some(writer.take()?) } else { None };
        match same {
            Some(false) => Err(Error::new(
                "idempotency_conflict",
                "idempotency_key",
                self.id(),
                "该键已绑定不同任务、快照或内容",
            )),
            _ => Ok(same.is_some()),
        }
    }

    /// 提交结果未知时只核验已提交的回执，绝不自动重写。
    pub async fn receipt(
        &self,
        batch: &Submission<'_>,
        ctx: &RunContext,
    ) -> Result<Option<[u8; 32]>, Error> {
        let (_bindings, digest) = self.submission(batch, ctx, 0)?;
        let mut conn = self.acquire(ctx).await?;
        begin_write_tx(self, &mut conn, ctx).await?;
        let found = match self.verify(&mut conn, batch, &digest, ctx).await {
            Ok(found) => found,
            Err(err) => {
                rollback_tx(self, &mut conn, ctx).await;
                return Err(err);
            }
        };
        rollback_tx(self, &mut conn, ctx).await;
        ctx.check()?;
        Ok(found.then_some(digest))
    }

    pub async fn write(&self, batch: &Submission<'_>, ctx: &RunContext) -> Result<Receipt, Error> {
        let (_bindings, digest) = self.submission(batch, ctx, batch.payload.len())?;
        let mut conn = self.acquire(ctx).await?;
        begin_write_tx(self, &mut conn, ctx).await?;
        let params = vec![
            param("@P1", nvarchar_param(batch.key)),
            param("@P2", nvarchar_param(batch.run_id)),
            param("@P3", SqlType::VarBinary(Some(batch.snapshot.to_vec()), 32)),
            param("@P4", SqlType::VarBinary(Some(digest.to_vec()), 32)),
            param("@P5", SqlType::VarBinaryMax(Some(batch.payload.to_vec()))),
        ];
        let affected = match exec_sp_no_rows(self, &mut conn, "write", INSERT, params, ctx).await {
            Ok(n) => n,
            Err(err) => {
                rollback_tx(self, &mut conn, ctx).await;
                return Err(err);
            }
        };
        let inserted = affected == 1;
        if !inserted {
            match self.verify(&mut conn, batch, &digest, ctx).await {
                Ok(true) => {}
                Ok(false) => {
                    rollback_tx(self, &mut conn, ctx).await;
                    return Err(Error::new(
                        "receipt_missing",
                        "write",
                        self.id(),
                        "幂等记录已消失",
                    ));
                }
                Err(err) => {
                    rollback_tx(self, &mut conn, ctx).await;
                    return Err(err);
                }
            }
        }
        if let Err(err) = ctx.check() {
            rollback_tx(self, &mut conn, ctx).await;
            return Err(err);
        }
        commit_tx(self, &mut conn, ctx).await.map_err(|_| {
            Error::new(
                "commit_unknown",
                "commit",
                self.id(),
                "提交状态未知，请按幂等键核验回执",
            )
        })?;
        Ok(Receipt { digest, inserted })
    }
}
