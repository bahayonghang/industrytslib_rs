use super::{CsvWidths, FileSource, READ_BUFFER, Source};
use arrow_array::{RecordBatch, StringArray};
use arrow_schema::{ArrowError, DataType, Field, Fields, Schema};
use its_core::{Error, MemoryPermit, RunContext};
use parquet::errors::ParquetError;
use std::{
    fs::File,
    io::{self, BufReader, Read, Seek},
    sync::Arc,
};

mod parquet_pages;

// 字段按声明顺序释放；先销毁驱动、缓存和模式，最后才归还许可。
pub(super) struct Reader {
    pub(super) batches: Box<dyn Iterator<Item = Result<RecordBatch, ArrowError>>>,
    _schema: MemoryPermit,
    _decoder: MemoryPermit,
}

impl FileSource {
    fn indices(&self, schema: &Schema, names: &[&str]) -> Result<Vec<usize>, Error> {
        names
            .iter()
            .map(|name| {
                let mut matches = schema
                    .fields()
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| f.name() == *name);
                let (i, _) = matches.next().ok_or_else(|| self.schema_error())?;
                if matches.next().is_some() {
                    return Err(self.schema_error());
                }
                Ok(i)
            })
            .collect()
    }

    pub(super) fn csv(
        &self,
        mut file: File,
        names: &[&str],
        rows: usize,
        widths: CsvWidths,
        ctx: &RunContext,
    ) -> Result<Reader, Error> {
        // infer_schema 同时持有 CSV 表头、字段名、推断类型和 Arrow 字段；
        // 构造指定类型的模式时，原模式与新模式及各自的 Arc 仍同时存活。
        let columns = widths.max_columns;
        let field_bytes = 2 * size_of::<Field>() + size_of::<String>() + 12 * size_of::<usize>();
        let schema = ctx.reserve(READ_BUFFER + columns * field_bytes + 6 * widths.max)?;
        let (header, _) = arrow_csv::reader::Format::default()
            .with_header(true)
            .infer_schema(CheckedCsv::new(&mut file, &widths), Some(0))
            .map_err(|e| self.driver_error("invalid_schema", &e, 0, 1))?;
        let projection = self.indices(&header, names)?;
        let fields: Fields = header
            .fields()
            .iter()
            .map(|f| {
                let kind = match f.name().as_str() {
                    "sample_id" | "revision_id" => DataType::UInt64,
                    "sample_at" | "available_at" | "revised_at" => DataType::Utf8,
                    "quality" => DataType::Boolean,
                    _ => DataType::Float64,
                };
                Field::new(f.name(), kind, true)
            })
            .collect();
        drop(header);

        // arrow-csv 60 的 RecordDecoder 在投影前按全部字段留偏移和数据区，
        // 每字段预估 8 字节，最小扩容 1024。跨缓存续读会追加预估量，Vec 容量可翻倍。
        let cells = rows * columns;
        let offsets = (cells + columns + 1) * size_of::<usize>();
        let raw = rows * widths.max;
        let data = raw + (8 * cells).max(1024);
        // 定宽结果已计入输出页；另留时间字符串、空值位图、对齐及列对象。
        let arrays = names.len() * (size_of::<StringArray>() + 3 * 64);
        let decoder = ctx.reserve(
            size_of::<arrow_csv::Reader<CheckedCsv<File>>>() + 2 * (offsets + data + raw) + arrays,
        )?;
        file.rewind().map_err(|e| self.io(e))?;
        let input = CheckedCsv::new(file, &widths);
        let batches = arrow_csv::ReaderBuilder::new(Arc::new(Schema::new(fields)))
            .with_header(true)
            .with_projection(projection)
            .with_batch_size(rows)
            .build_buffered(BufReader::with_capacity(READ_BUFFER, input))
            .map_err(|e| self.driver_error("invalid_schema", &e, 0, 1))?;
        Ok(Reader {
            batches: Box::new(batches),
            _schema: schema,
            _decoder: decoder,
        })
    }

    // 驱动错误文本可能包含整行数据和路径；仅导出变体及逻辑重读位置。
    pub(super) fn driver_error(
        &self,
        code: &'static str,
        error: &ArrowError,
        batch: usize,
        source_row: u64,
    ) -> Error {
        use ArrowError::*;
        let category = match error {
            NotYetImplemented(_) => "NotYetImplemented",
            ExternalError(_) => "ExternalError",
            CastError(_) => "CastError",
            MemoryError(_) => "MemoryError",
            ParseError(_) => "ParseError",
            SchemaError(_) => "SchemaError",
            ComputeError(_) => "ComputeError",
            ArithmeticOverflow(_) => "ArithmeticOverflow",
            DivideByZero => "DivideByZero",
            CsvError(_) => "CsvError",
            JsonError(_) => "JsonError",
            AvroError(_) => "AvroError",
            IoError(_, e) => {
                return self.read_error(
                    code,
                    &format!("IoError::{:?}", e.kind()),
                    batch,
                    source_row,
                );
            }
            IpcError(_) => "IpcError",
            InvalidArgumentError(_) => "InvalidArgumentError",
            ParquetError(_) => "ParquetError",
            CDataInterface(_) => "CDataInterface",
            DictionaryKeyOverflowError => "DictionaryKeyOverflowError",
            RunEndIndexOverflowError => "RunEndIndexOverflowError",
            OffsetOverflowError(_) => "OffsetOverflowError",
        };
        self.read_error(code, category, batch, source_row)
    }

    fn parquet_error(&self, error: ParquetError) -> Error {
        let category = match error {
            ParquetError::General(_) => "ParquetError::General",
            ParquetError::NYI(_) => "ParquetError::NYI",
            ParquetError::EOF(_) => "ParquetError::EOF",
            ParquetError::ArrowError(_) => "ParquetError::ArrowError",
            ParquetError::IndexOutOfBound(..) => "ParquetError::IndexOutOfBound",
            ParquetError::External(_) => "ParquetError::External",
            ParquetError::NeedMoreData(_) => "ParquetError::NeedMoreData",
            ParquetError::NeedMoreDataRange(_) => "ParquetError::NeedMoreDataRange",
            _ => "ParquetError",
        };
        self.read_error("invalid_schema", category, 0, 1)
    }

    fn read_error(
        &self,
        code: &'static str,
        category: &str,
        batch: usize,
        source_row: u64,
    ) -> Error {
        Error::new(
            code,
            "read",
            self.id(),
            format!(
                "{:?} 读取失败：{category}, batch={batch}, source_row={source_row}",
                self.format
            ),
        )
    }
}

// 两次摘要只能事后检测变更。把新字节交给驱动之前也要拦截超出已计费宽度的记录。
struct CheckedCsv<R> {
    input: R,
    scan: CsvWidths,
    max: usize,
    columns: usize,
}

impl<R> CheckedCsv<R> {
    fn new(input: R, widths: &CsvWidths) -> Self {
        Self {
            input,
            scan: CsvWidths::default(),
            max: widths.max,
            columns: widths.max_columns,
        }
    }
}

impl<R: Read> Read for CheckedCsv<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.input.read(buf)?;
        if self.scan.feed(&buf[..n], self.max, "csv").is_err()
            || self.scan.max_columns > self.columns
        {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(n)
    }
}
