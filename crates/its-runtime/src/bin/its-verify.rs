//! 只向发布者返回验收预测的摘要；路径、输入和错误上下文均不写入进程输出。

use std::process::ExitCode;

#[cfg(any(feature = "ridge", feature = "dlinear"))]
fn run() -> Result<(), &'static str> {
    use std::io::Write;
    use std::path::Path;

    const USAGE: &str = "invalid_arguments";
    let mut args = std::env::args_os().skip(1);
    let directory = args.next().ok_or(USAGE)?;
    let digest = args.next().ok_or(USAGE)?;
    let limit = args.next().ok_or(USAGE)?;
    if directory.is_empty() || args.next().is_some() {
        return Err(USAGE);
    }
    let digest = digest.to_str().ok_or(USAGE)?;
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
    {
        return Err(USAGE);
    }
    let mut expected = [0; 32];
    for (i, byte) in expected.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&digest[2 * i..2 * i + 2], 16).map_err(|_| USAGE)?;
    }
    let limit = limit.to_str().ok_or(USAGE)?;
    if !limit.bytes().all(|b| b.is_ascii_digit()) {
        return Err(USAGE);
    }
    let limit = limit.parse().map_err(|_| USAGE)?;
    let actual = its_runtime::publication::verify(Path::new(&directory), expected, limit)
        .map_err(|error| error.code)?;
    const HEX: &[u8] = b"0123456789abcdef";
    let mut output = [b'\n'; 65];
    for (pair, byte) in output.chunks_exact_mut(2).zip(actual) {
        pair[0] = HEX[(byte >> 4) as usize];
        pair[1] = HEX[(byte & 15) as usize];
    }
    std::io::stdout()
        .lock()
        .write_all(&output)
        .map_err(|_| "output_error")
}

#[cfg(not(any(feature = "ridge", feature = "dlinear")))]
fn run() -> Result<(), &'static str> {
    Err("missing_backend")
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(code) => {
            eprintln!("{code}");
            #[cfg(any(feature = "ridge", feature = "dlinear"))]
            if code == "resource_exhausted" {
                return ExitCode::from(its_runtime::publication::VERIFIER_RESOURCE_EXHAUSTED);
            }
            ExitCode::FAILURE
        }
    }
}
