use super::{Capability, Digest, Error, MemoryPermit, RunContext, Sha256, Source, SqlSource, Tx};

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

const INSERT: &str = "INSERT INTO its_results (idempotency_key,run_id,snapshot,digest,payload)
    VALUES ($1,$2,$3,$4,$5) ON CONFLICT (idempotency_key) DO NOTHING";
const VERIFY: &str = "SELECT run_id=$2 AND snapshot=$3 AND digest=$4
    FROM its_results WHERE idempotency_key=$1";

impl SqlSource {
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
        // 核对只绑定摘要，不发送原始载荷；重复写的两次语句串行复用同一份预算。
        let permit = self.bindings(
            ctx,
            &[
                batch.key.len(),
                batch.run_id.len(),
                batch.snapshot.len(),
                size_of::<[u8; 32]>(),
                bound_payload,
            ],
        )?;
        Ok((permit, Sha256::digest(batch.payload).into()))
    }

    async fn verify(
        &self,
        tx: &mut Tx,
        batch: &Submission<'_>,
        digest: &[u8; 32],
        ctx: &RunContext,
    ) -> Result<bool, Error> {
        let result = on_tx!(tx, |t| sqlx::query_scalar(VERIFY)
            .bind(batch.key)
            .bind(batch.run_id)
            .bind(batch.snapshot.as_slice())
            .bind(digest.as_slice())
            .fetch_optional(&mut **t)
            .await);
        let same: Option<bool> = self.completed("receipt", result, ctx)?;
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
        let mut tx = self.begin(ctx, false).await?;
        let found = self.verify(&mut tx, batch, &digest, ctx).await?;
        self.completed("receipt", on_tx!(tx, |t| t.rollback().await), ctx)?;
        Ok(found.then_some(digest))
    }

    pub async fn write(&self, batch: &Submission<'_>, ctx: &RunContext) -> Result<Receipt, Error> {
        let (_bindings, digest) = self.submission(batch, ctx, batch.payload.len())?;
        let mut tx = self.begin(ctx, false).await?;
        let inserted = on_tx!(&mut tx, |t| sqlx::query(INSERT)
            .bind(batch.key)
            .bind(batch.run_id)
            .bind(batch.snapshot.as_slice())
            .bind(digest.as_slice())
            .bind(batch.payload)
            .execute(&mut **t)
            .await
            .map(|result| result.rows_affected() == 1));
        let inserted = self.completed("write", inserted, ctx)?;
        if !inserted && !self.verify(&mut tx, batch, &digest, ctx).await? {
            return Err(Error::new(
                "receipt_missing",
                "write",
                self.id(),
                "幂等记录已消失",
            ));
        }
        ctx.check()?;
        on_tx!(tx, |t| t.commit().await).map_err(|_| {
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
