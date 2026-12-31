//! 仅依赖公开 SDK 的命令行消费者，独立于 industryts-rs 的命令解析和分派。
use its_runtime::project::{DEFAULT_BYTES, RunContext, run};
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> Result<ExitCode, Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = PathBuf::from(args.next().ok_or("需要项目文件")?);
    let limit = args
        .next()
        .map(|s| s.to_string_lossy().parse())
        .transpose()?
        .unwrap_or(DEFAULT_BYTES);
    if args.next().is_some() {
        return Err("只接受项目文件和可选的内存字节数".into());
    }
    let ctx = RunContext::new(limit, None);
    let status = match run(&path, &ctx) {
        Ok(result) => {
            io::stdout().lock().write_all(result.as_bytes())?;
            ExitCode::SUCCESS
        }
        Err(error) => {
            serde_json::to_writer(io::stderr().lock(), &error)?;
            ExitCode::from(2)
        }
    };
    assert_eq!(ctx.used_bytes(), 0, "项目返回后仍有未释放的请求缓冲");
    Ok(status)
}
