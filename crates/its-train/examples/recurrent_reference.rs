use std::error::Error;
use std::io::{self, Read, Write};

use its_core::RunContext;
use its_train::recurrent::reference::run_reference_json;

fn main() -> Result<(), Box<dyn Error>> {
    let mut raw = String::new();
    io::stdin().lock().read_to_string(&mut raw)?;
    let ctx = RunContext::new(32 << 20, None);
    let output = run_reference_json(&raw, &ctx)?;
    serde_json::to_writer(io::stdout().lock(), &output)?;
    io::stdout().lock().flush()?;
    Ok(())
}
