use std::error::Error;
use std::io::{self, Read, Write};

use its_core::RunContext;
use its_models::ensemble::reference::run_reference_json;

fn main() -> Result<(), Box<dyn Error>> {
    let mut raw = String::new();
    io::stdin().lock().read_to_string(&mut raw)?;
    let ctx = RunContext::new(1 << 24, None);
    let output = run_reference_json(&raw, &ctx)?;
    let mut stdout = io::stdout().lock();
    serde_json::to_writer(&mut stdout, &output)?;
    stdout.flush()?;
    Ok(())
}
