use clap::{Parser, Subcommand};
use its_runtime::Registry;
use std::{path::PathBuf, process::ExitCode};

#[derive(Parser)]
#[command(
    name = "industryts-rs",
    version,
    about = "查看算法目录并检查版本化项目配置"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// 列出当前注册说明、可调用性及不可用原因
    List,
    /// 校验配置和可选的模型包，输出解析后的规范 ID
    Check { project: PathBuf },
}

fn main() -> ExitCode {
    let args = Args::parse();
    let runtime = Registry::builtin().freeze();
    let result = match args.command {
        Command::List => Ok(serde_json::to_string(&runtime.list())),
        Command::Check { project } => runtime
            .check(project)
            .map(|entry| serde_json::to_string(&entry)),
    };
    match result {
        Ok(Ok(json)) => {
            println!("{json}");
            ExitCode::SUCCESS
        }
        Ok(Err(err)) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
        Err(err) => {
            eprintln!("{}", serde_json::to_string(&err).unwrap());
            ExitCode::from(2)
        }
    }
}
