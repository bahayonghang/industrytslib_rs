use clap::{Parser, Subcommand};
use its_runtime::Registry;
use std::{path::PathBuf, process::ExitCode};

#[derive(Parser)]
#[command(
    name = "industryts-rs",
    version,
    about = "查询算法目录、检查配置及运行已装配的项目"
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
    /// 运行版本化项目，返回 JSON 结果和实验清单
    #[cfg(feature = "project")]
    Run {
        project: PathBuf,
        #[arg(long, default_value_t = its_runtime::project::DEFAULT_BYTES)]
        memory_bytes: usize,
    },
}

fn main() -> ExitCode {
    let args = Args::parse();
    let runtime = || Registry::builtin().freeze();
    let result = match args.command {
        Command::List => Ok(serde_json::to_string(&runtime().list())),
        Command::Check { project } => runtime()
            .check(project)
            .map(|entry| serde_json::to_string(&entry)),
        #[cfg(feature = "project")]
        Command::Run {
            project,
            memory_bytes,
        } => {
            use its_runtime::project::{RunContext, run};
            use std::io::{self, Write};
            match run(&project, &RunContext::new(memory_bytes, None)) {
                Ok(result) => {
                    return match io::stdout().lock().write_all(result.as_bytes()) {
                        Ok(()) => ExitCode::SUCCESS,
                        Err(err) => {
                            eprintln!("{err}");
                            ExitCode::FAILURE
                        }
                    };
                }
                Err(err) => Err(err),
            }
        }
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
