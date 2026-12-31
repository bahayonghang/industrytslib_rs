use std::error::Error;
use std::io::{self, Read, Write};

use its_core::RunContext;
use its_train::attention::{Request, run_reference};

fn main() -> Result<(), Box<dyn Error>> {
    let mut raw = String::new();
    io::stdin().lock().read_to_string(&mut raw)?;
    let request: Request = serde_json::from_str(&raw)?;
    let ctx = RunContext::new(64 * 1024 * 1024, None);
    let output = run_reference(&request, &ctx)?;
    serde_json::to_writer(io::stdout().lock(), &output)?;
    io::stdout().lock().flush()?;
    Ok(())
}
