use its_runtime::Registry;
use std::process::ExitCode;

fn main() -> ExitCode {
    let Some(project) = std::env::args_os().nth(1) else {
        eprintln!("用法：its-consumer <项目.toml>");
        return ExitCode::from(2);
    };
    let runtime = Registry::builtin().freeze();
    match runtime.check(project) {
        Ok(entry) => {
            println!("{}", serde_json::to_string(&entry).unwrap());
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{}", serde_json::to_string(&err).unwrap());
            ExitCode::from(2)
        }
    }
}
