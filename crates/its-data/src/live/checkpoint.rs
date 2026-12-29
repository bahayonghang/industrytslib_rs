//! 位点与保留的全部修订一次替换。固定宽度的小端编码保留非有限数的原始位模式。
use super::{Position, Subscription};
use crate::{Observation, Snapshot};
use its_core::Error;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, Read, Write};

const HEADER: usize = 32 + 8 + 8;
const DIGEST: usize = 32;

fn take<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    // 解码前已核对头长及整行倍数。
    let (chunk, rest) = input.split_first_chunk().unwrap();
    *input = rest;
    *chunk
}

impl Subscription<'_> {
    fn row_bytes(&self) -> usize {
        6 * 8 + 2 + 9 * self.request.projection.len()
    }

    pub(super) fn io(&self, e: io::Error) -> Error {
        self.error("checkpoint_io", "checkpoint", &e.to_string())
    }

    pub(super) fn persist(&self, pos: Position, snap: &Snapshot) -> Result<(), Error> {
        let length = snap
            .rows()
            .len()
            .saturating_mul(self.row_bytes())
            .saturating_add(HEADER + DIGEST);
        let _scratch = self.ctx.reserve(length)?;
        let mut bytes = Vec::with_capacity(length);
        bytes.extend(self.identity);
        bytes.extend(pos.offset.to_le_bytes());
        bytes.extend(pos.watermark.to_le_bytes());
        for row in snap.rows() {
            self.ctx.check()?;
            bytes.extend(row.sample_id.to_le_bytes());
            bytes.extend(row.revision_id.to_le_bytes());
            bytes.extend(row.source_row.to_le_bytes());
            bytes.extend(row.sample_at.to_le_bytes());
            bytes.extend(row.available_at.to_le_bytes());
            bytes.push(row.revised_at.is_some() as u8);
            bytes.extend(row.revised_at.unwrap_or_default().to_le_bytes());
            bytes.push(row.quality as u8);
            for value in &row.values {
                bytes.push(value.is_some() as u8);
                bytes.extend(value.unwrap_or_default().to_le_bytes());
            }
        }
        bytes.extend(Sha256::digest(&bytes));
        // 与目标同目录独占创建，避免覆盖其他分区的位点，失败时只清理本次写入。
        let parent = self
            .path
            .parent()
            .ok_or_else(|| self.error("invalid_checkpoint", "checkpoint", "位点路径须指向文件"))?;
        let mut pending = tempfile::NamedTempFile::new_in(parent).map_err(|e| self.io(e))?;
        pending
            .write_all(&bytes)
            .and_then(|_| pending.as_file().sync_all())
            .map_err(|e| self.io(e))?;
        self.ctx.check()?;
        pending
            .persist(self.path)
            .map(drop)
            .map_err(|e| self.io(e.error))
    }

    pub(super) fn restore(&self) -> Result<Option<(Position, Snapshot)>, Error> {
        let mut file = match File::open(self.path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(self.io(e)),
        };
        let invalid = || {
            self.error(
                "invalid_checkpoint",
                "checkpoint",
                "位点文件不完整或摘要不符",
            )
        };
        let length = file.metadata().map_err(|e| self.io(e))?.len();
        let length = usize::try_from(length).map_err(|_| invalid())?;
        if length < HEADER + DIGEST || !(length - HEADER - DIGEST).is_multiple_of(self.row_bytes())
        {
            return Err(invalid());
        }
        let _scratch = self.ctx.reserve(length)?;
        let mut bytes = vec![0; length];
        file.read_exact(&mut bytes).map_err(|e| self.io(e))?;
        let (mut input, digest) = bytes.split_at(length - DIGEST);
        if Sha256::digest(input).as_slice() != digest {
            return Err(invalid());
        }
        if take::<32>(&mut input) != self.identity {
            return Err(self.error(
                "version_changed",
                "checkpoint",
                "数据源版本、分区或订阅规则改变",
            ));
        }
        let pos = Position {
            offset: u64::from_le_bytes(take(&mut input)),
            watermark: i64::from_le_bytes(take(&mut input)),
        };
        if pos.offset == 0 || pos.watermark < self.request.start_ms || pos.watermark == i64::MAX {
            return Err(invalid());
        }
        let mut builder = self.builder(pos)?;
        while !input.is_empty() {
            let sample_id = u64::from_le_bytes(take(&mut input));
            let revision_id = u64::from_le_bytes(take(&mut input));
            let source_row = u64::from_le_bytes(take(&mut input));
            let sample_at = i64::from_le_bytes(take(&mut input));
            let available_at = i64::from_le_bytes(take(&mut input));
            let revised = take::<1>(&mut input)[0] != 0;
            let revised_at = revised.then_some(i64::from_le_bytes(take(&mut input)));
            let quality = take::<1>(&mut input)[0] != 0;
            builder.push_with(|| Observation {
                sample_id,
                revision_id,
                source_row,
                sample_at,
                available_at,
                revised_at,
                quality,
                values: self
                    .request
                    .projection
                    .iter()
                    .map(|_| {
                        let present = take::<1>(&mut input)[0] != 0;
                        present.then_some(f64::from_le_bytes(take(&mut input)))
                    })
                    .collect(),
            })?;
        }
        Ok(Some((pos, builder.finish()?)))
    }
}
