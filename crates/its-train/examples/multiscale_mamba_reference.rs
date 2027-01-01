use std::error::Error;
use std::io::{self, Read, Write};

use its_core::RunContext;
use its_train::multiscale_mamba::reference::run_reference_json;

fn main() -> Result<(), Box<dyn Error>> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let ctx = RunContext::new(256 << 20, None);
    let output = run_reference_json(&input, &ctx)?;
    let encoded = serde_json::to_string(&output)?;
    let mut out = io::stdout().lock();
    out.write_all(encoded.as_bytes())?;
    out.write_all(b"\n")?;
    Ok(())
}
