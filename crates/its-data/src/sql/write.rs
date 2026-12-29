use super::{Capability, Digest, Error, RunContext, Sha256, Source, SqlSource, Tx};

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
    async fn submission(
        &self,
        batch: &Submission<'_>,
        ctx: &RunContext,
    ) -> Result<(Tx, [u8; 32]), Error> {
        self.require(Capability::Write, ctx)?;
        if batch.key.is_empty() || batch.run_id.is_empty() {
            return Err(Error::new(
                "invalid_submission",
                "write",
                self.id(),
                "缺少幂等键或任务 ID",
            ));
        }
        let digest = Sha256::digest(batch.payload).into();
        let tx = self.begin(ctx, false).await?;
        Ok((tx, digest))
    }

    async fn verify(
        &self,
        tx: &mut Tx,
        batch: &Submission<'_>,
        digest: &[u8; 32],
    ) -> Result<bool, Error> {
        let same: Option<bool> = on_tx!(tx, |t| sqlx::query_scalar(VERIFY)
            .bind(batch.key)
            .bind(batch.run_id)
            .bind(batch.snapshot.as_slice())
            .bind(digest.as_slice())
            .fetch_optional(&mut **t)
            .await)
        .map_err(|e| self.error("receipt", e))?;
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
        let (mut tx, digest) = self.submission(batch, ctx).await?;
        let found = self.verify(&mut tx, batch, &digest).await?;
        on_tx!(tx, |t| t.rollback().await).map_err(|e| self.error("receipt", e))?;
        ctx.check()?;
        Ok(found.then_some(digest))
    }

    pub async fn write(&self, batch: &Submission<'_>, ctx: &RunContext) -> Result<Receipt, Error> {
        let (mut tx, digest) = self.submission(batch, ctx).await?;
        let _payload = ctx.reserve(batch.payload.len())?;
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
        if !inserted && !self.verify(&mut tx, batch, &digest).await? {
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
