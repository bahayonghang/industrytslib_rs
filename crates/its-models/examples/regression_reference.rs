use std::env;
use std::error::Error;
use std::io::{self, Read, Write};
use std::path::Path;

use its_core::RunContext;
use its_models::regression::reference::{predict_from_package_json, run_reference_with_export};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let mut raw = String::new();
    io::stdin().lock().read_to_string(&mut raw)?;
    let ctx = RunContext::new(4 << 20, None);
    let output = match args.as_slice() {
        [] => run_reference_with_export(&raw, None, &ctx)?,
        [flag, dir] if flag == "--export" => {
            run_reference_with_export(&raw, Some(Path::new(dir)), &ctx)?
        }
        [flag, dir] if flag == "--predict" => {
            predict_from_package_json(&raw, Path::new(dir), &ctx)?
        }
        _ => return Err("用法：regression_reference [--export <目录> | --predict <目录>]".into()),
    };
    let mut stdout = io::stdout().lock();
    serde_json::to_writer(&mut stdout, &output)?;
    stdout.flush()?;
    Ok(())
}
