use super::{FileSource, READ_BUFFER, Reader};
use arrow_schema::{DataType, Field, TimeUnit};
use chrono::FixedOffset;
use its_core::{Error, RunContext};
use parquet::{
    arrow::{
        ProjectionMask,
        arrow_reader::{ParquetRecordBatchReader, RowGroups},
        parquet_to_arrow_field_levels, parquet_to_arrow_schema,
    },
    basic::Type,
    column::{
        page::{Page, PageIterator, PageMetadata, PageReader},
        reader::ColumnReader,
    },
    errors::{ParquetError, Result as ParquetResult},
    file::{
        FOOTER_SIZE,
        metadata::{FooterTail, ParquetMetaData, ParquetMetaDataReader, RowGroupMetaData},
        serialized_reader::SerializedPageReader,
    },
};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    sync::Arc,
};

impl FileSource {
    pub(in crate::files) fn parquet(
        &self,
        mut file: File,
        names: &[&str],
        rows: usize,
        offset: FixedOffset,
        ctx: &RunContext,
    ) -> Result<Reader, Error> {
        // 只先读固定尾标，不能让驱动按文件声明的长度先行分配。直接解码这份
        // 已计费的尾部，不再让驱动二次读取可能已变更的长度或整文件缓存。
        let end = file.seek(SeekFrom::End(0)).map_err(|e| self.io(e))?;
        let tail_pos = end
            .checked_sub(FOOTER_SIZE as u64)
            .ok_or_else(|| self.parquet_error(ParquetError::EOF("缺少尾标".into())))?;
        file.seek(SeekFrom::Start(tail_pos))
            .map_err(|e| self.io(e))?;
        let mut tail = [0; FOOTER_SIZE];
        file.read_exact(&mut tail).map_err(|e| self.io(e))?;
        let tail = FooterTail::try_new(&tail).map_err(|e| self.parquet_error(e))?;
        let len = tail.metadata_length();
        let start = tail_pos
            .checked_sub(len as u64)
            .ok_or_else(|| self.parquet_error(ParquetError::EOF("尾部超出文件".into())))?;
        // 紧凑 Thrift 的列表长度受剩余字节数约束，元素在线上最少占一字节。
        // 解析期间同时持有原文和展开的行组、模式；与列页分开预留。
        let entry = size_of::<RowGroupMetaData>().max(size_of::<Field>());
        let temporary = ctx.reserve(len * (1 + entry))?;
        let mut footer = vec![0; len];
        file.seek(SeekFrom::Start(start)).map_err(|e| self.io(e))?;
        file.read_exact(&mut footer).map_err(|e| self.io(e))?;
        ctx.check()?;
        let metadata =
            ParquetMetaDataReader::decode_metadata(&footer).map_err(|e| self.parquet_error(e))?;
        drop(footer);
        let info = metadata.file_metadata();
        let schema = parquet_to_arrow_schema(info.schema_descr(), info.key_value_metadata())
            .map_err(|e| self.parquet_error(e))?;
        let columns = self.indices(&schema, names)?;
        let zone = offset.to_string();
        for (position, &index) in columns.iter().enumerate() {
            let dtype = schema.field(index).data_type();
            let valid = match position {
                0 | 1 => dtype == &DataType::UInt64,
                2..=4 => matches!(dtype, DataType::Timestamp(TimeUnit::Millisecond, Some(tz))
                    if tz.as_ref() == zone || (offset.local_minus_utc() == 0 && tz.as_ref() == "UTC")),
                5 => dtype == &DataType::Boolean,
                _ => dtype == &DataType::Float64,
            };
            if !valid {
                return Err(self.schema_error());
            }
        }
        let mask = ProjectionMask::roots(info.schema_descr(), columns);
        let pages = self.column_workspace(&metadata, &mask, start, ctx)?;
        let levels =
            parquet_to_arrow_field_levels(info.schema_descr(), mask, Some(schema.fields()))
                .map_err(|e| self.parquet_error(e))?;
        let fields = schema.fields().iter().map(|f| f.size()).sum::<usize>();
        let retained = ctx.reserve(metadata.memory_size() + 2 * fields)?;
        drop(schema);
        drop(temporary);

        // 每列独立跨行组读取，最坏情况各持有本列最大列块。另计驱动读缓存、
        // 列读取器和定宽解码临时值、定义层级、位图及对齐；输出另有页许可。
        // parquet 60 的 RleDecoder 每列缓存 1024 个字典索引，不能按本批行数折算。
        let per_column = size_of::<ColumnReader>()
            + size_of::<CheckedPages>()
            + size_of::<Chunks>()
            + size_of::<[i32; 1024]>()
            + rows * (size_of::<u64>() + 2 * size_of::<i16>())
            + 3 * 64;
        let decoder = ctx.reserve(
            pages
                .checked_add(READ_BUFFER + names.len() * per_column)
                .ok_or_else(|| self.schema_error())?,
        )?;
        let groups = Groups {
            file: Arc::new(file),
            metadata: Arc::new(metadata),
        };
        let batches =
            ParquetRecordBatchReader::try_new_with_row_groups(&levels, &groups, rows, None)
                .map_err(|e| self.parquet_error(e))?;
        Ok(Reader {
            batches: Box::new(batches),
            _schema: retained,
            _decoder: decoder,
        })
    }

    fn column_workspace(
        &self,
        metadata: &ParquetMetaData,
        mask: &ProjectionMask,
        data_end: u64,
        ctx: &RunContext,
    ) -> Result<usize, Error> {
        let mut total = 0usize;
        for index in 0..metadata.file_metadata().schema_descr().num_columns() {
            if !mask.leaf_included(index) {
                continue;
            }
            let mut max = 0;
            for group in metadata.row_groups() {
                ctx.check()?;
                let chunk = group.column(index);
                let start = chunk
                    .dictionary_page_offset()
                    .unwrap_or(chunk.data_page_offset());
                let compressed = chunk.compressed_size();
                let uncompressed = chunk.uncompressed_size();
                if group.num_rows() < 0
                    || chunk.num_values() != group.num_rows()
                    || start < 0
                    || compressed < 0
                    || uncompressed < 0
                    || start as u64 + compressed as u64 > data_end
                {
                    return Err(self.schema_error());
                }
                // 列块包含字典及所有数据页，物理页可远大于输出批次。压缩输入、
                // 解压区及定宽字典可能同时存活；不能用请求行数代替它们。
                let bytes = (uncompressed as usize)
                    .checked_mul(2)
                    .and_then(|n| n.checked_add(compressed as usize))
                    .ok_or_else(|| self.schema_error())?;
                max = max.max(bytes);
            }
            total = total.checked_add(max).ok_or_else(|| self.schema_error())?;
        }
        Ok(total)
    }
}

// Arrow 的字典解码器会按页头 num_values 直接扩容。用公开 RowGroups 接口在
// 页交付前核对实际定宽负载，防止伪造计数绕过列块许可；不复制或预读列数据。
#[derive(Clone)]
struct Groups {
    file: Arc<File>,
    metadata: Arc<ParquetMetaData>,
}

impl RowGroups for Groups {
    fn num_rows(&self) -> usize {
        self.metadata.file_metadata().num_rows() as usize
    }

    fn column_chunks(&self, index: usize) -> ParquetResult<Box<dyn PageIterator>> {
        Ok(Box::new(Chunks {
            groups: self.clone(),
            index,
            next: 0,
        }))
    }

    fn row_groups(&self) -> Box<dyn Iterator<Item = &RowGroupMetaData> + '_> {
        Box::new(self.metadata.row_groups().iter())
    }

    fn metadata(&self) -> &ParquetMetaData {
        &self.metadata
    }
}

struct Chunks {
    groups: Groups,
    index: usize,
    next: usize,
}

impl PageIterator for Chunks {}

impl Iterator for Chunks {
    type Item = ParquetResult<Box<dyn PageReader>>;

    fn next(&mut self) -> Option<Self::Item> {
        let group = self.groups.metadata.row_groups().get(self.next)?;
        self.next += 1;
        let column = group.column(self.index);
        let pages = SerializedPageReader::new(
            self.groups.file.clone(),
            column,
            group.num_rows() as usize,
            None,
        );
        let width = match column.column_type() {
            Type::INT96 => 12,
            Type::BOOLEAN => 1,
            _ => size_of::<u64>(),
        };
        Some(pages.map(|pages| Box::new(CheckedPages { pages, width }) as Box<dyn PageReader>))
    }
}

struct CheckedPages {
    pages: SerializedPageReader<File>,
    width: usize,
}

impl Iterator for CheckedPages {
    type Item = ParquetResult<Page>;

    fn next(&mut self) -> Option<Self::Item> {
        self.get_next_page().transpose()
    }
}

impl PageReader for CheckedPages {
    fn get_next_page(&mut self) -> ParquetResult<Option<Page>> {
        let page = self.pages.get_next_page()?;
        if let Some(Page::DictionaryPage {
            buf, num_values, ..
        }) = &page
            && *num_values as usize > buf.len() / self.width
        {
            return Err(ParquetError::General("定宽列字典计数超过实际负载".into()));
        }
        Ok(page)
    }

    fn peek_next_page(&mut self) -> ParquetResult<Option<PageMetadata>> {
        self.pages.peek_next_page()
    }

    fn skip_next_page(&mut self) -> ParquetResult<()> {
        self.pages.skip_next_page()
    }
}
