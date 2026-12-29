//! 从标准输入读取一段连续的 64 分钟序列。只输出选中名称，不输出原始值、参数或预测。

use std::io;
use std::path::Path;

use candle_core::{Device, Tensor};
use its_core::RunContext;
use its_models::dlinear::{Config, DLinear, Named};
use its_models::ridge::{RidgeModel, RidgePlan, Solver, Space, Standardize, Structure};
use its_runtime::publication::{
    Best, Contract, LocalStore, Network, Predictor, Revision, Validation,
};
use serde_json::json;

type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;
const LIMIT: usize = 16 << 20;

fn columns() -> Vec<String> {
    vec!["temperature".into()]
}

fn structure() -> Structure {
    Structure {
        seq_len: 1,
        pred_len: 1,
        target_columns: columns(),
        alpha: 1.,
        fit_intercept: true,
        solver: Solver::Svd,
    }
}

fn fit(train: &[f64], ctx: &RunContext) -> Result<RidgeModel> {
    let rows: Vec<_> = train.iter().map(|&v| vec![v]).collect();
    let scale = Standardize::fit(&rows, [0, rows.len()], ctx)?;
    let plan = RidgePlan::new(columns(), structure(), scale, ctx)?;
    let windows: Vec<_> = rows.into_iter().map(|row| vec![row]).collect();
    let x = plan.design(&windows[..train.len() - 1], Space::Raw, ctx)?;
    let y = plan.labels(&windows[1..], Space::Raw, ctx)?;
    Ok(plan.fit(&x, &y, ctx)?)
}

fn config() -> Config {
    Config {
        seq_len: 2,
        pred_len: 1,
        moving_avg: 3,
        individual: false,
        channels: columns(),
    }
}

fn projection(weights: [f32; 2]) -> Result<DLinear> {
    let mut parameters = Named::new();
    for branch in ["Linear_Trend", "Linear_Seasonal"] {
        parameters.insert(
            format!("{branch}.weight"),
            Tensor::new(&[weights], &Device::Cpu)?,
        );
        parameters.insert(
            format!("{branch}.bias"),
            Tensor::new(&[0f32], &Device::Cpu)?,
        );
    }
    Ok(DLinear::from_named(config(), parameters)?)
}

// 用相同的验证优胜者导出两个不同版本。谁先提交都不影响本次测试区的模型和评价。
fn competing_writers(
    store: &LocalStore,
    old: &Revision,
    winner: &Best<'_>,
    sample: &[f64],
    ctx: &RunContext,
) -> Result<Revision> {
    let left = store.prepare("left", winner, sample, ctx)?;
    let right = store.prepare("right", winner, sample, ctx)?;
    let ready = std::sync::Barrier::new(2);
    let publish = |candidate| {
        ready.wait();
        store.publish(candidate, Some(old), ctx)
    };
    let (a, b) = std::thread::scope(|scope| {
        let task = scope.spawn(|| publish(&left));
        let b = publish(&right);
        (task.join().unwrap(), b)
    });
    match (a, b) {
        (Ok(revision), Err(error)) | (Err(error), Ok(revision))
            if error.code == "version_conflict" =>
        {
            Ok(revision)
        }
        _ => Err("两个写者必须恰好一次成功、一次版本冲突".into()),
    }
}

fn replay(
    verifier: &Path,
    series: &[f64],
    network: Network,
    candidates: [(&str, Predictor<'_>); 2],
    ctx: &RunContext,
) -> Result<(Revision, f64)> {
    let history = match &network {
        Network::Ridge { structure, .. } => structure.seq_len,
        Network::DLinear { config } => config.seq_len,
    };
    let contract = Contract {
        role: "温度预测".into(),
        units: vec!["摄氏度".into()],
        period_ms: 60000,
        network,
    };
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("store");
    let store = LocalStore::create(&root, contract, verifier, LIMIT, ctx)?;
    let x: Vec<_> = (48..56)
        .flat_map(|i| &series[i - history..i])
        .copied()
        .collect();
    let validation = || Validation {
        input: &x,
        target: &series[48..56],
    };
    let sample = &x[..history];
    let columns = store.contract().columns();
    let first = store
        .contract()
        .select([candidates[0]], validation(), ctx)?;
    let initial = store.prepare("baseline", &first, sample, ctx)?;
    let old = store.publish(&initial, None, ctx)?;
    let held = store.bind(columns, sample, ctx)?;
    let before = held.predict(ctx)?;
    let winner = store.contract().select(candidates, validation(), ctx)?;
    let selected = store.prepare(winner.run_id(), &winner, sample, ctx)?;
    let revision = store.publish(&selected, Some(&old), ctx)?;
    if held.predict(ctx)?.values() != before.values() || held.revision() != &old {
        return Err("在途请求使用了新版本".into());
    }
    // 测试区只做最后一次评价，首个测试窗只用验证区末尾的可见历史。
    let mut loss = 0.;
    for i in 56..64 {
        let request = store.bind(columns, &series[i - history..i], ctx)?;
        if request.revision() != &revision || request.run_id() != winner.run_id() {
            return Err("测试窗口未使用验证集最佳版本".into());
        }
        loss += (request.predict(ctx)?.values()[0] - series[i]).powi(2);
    }
    let restored = store.rollback("baseline", &revision, ctx)?;
    let current = store.bind(columns, sample, ctx)?;
    if current.revision() != &restored || current.predict(ctx)?.values() != before.values() {
        return Err("回滚未恢复原预测".into());
    }
    let active = competing_writers(&store, &restored, &winner, sample, ctx)?;
    let version = active.version();
    let pinned = store.bind_version(version, columns, sample, ctx)?;
    if pinned.revision() != &active || current.predict(ctx)?.values() != before.values() {
        return Err("竞争后的读者未绑定正确版本".into());
    }
    let expected = pinned.predict(ctx)?;
    std::fs::remove_file(
        root.join("versions")
            .join(version)
            .join(version)
            .join("manifest.json"),
    )?;
    if store.bind_version(version, columns, sample, ctx).is_ok()
        || pinned.predict(ctx)?.values() != expected.values()
    {
        return Err("指定损坏版本时替换了模型或改变了已绑定请求".into());
    }
    let recovered = store.rollback("baseline", &active, ctx)?;
    let request = store.bind(columns, sample, ctx)?;
    if request.revision() != &recovered || request.predict(ctx)?.values() != before.values() {
        return Err("损坏版本回滚后无法复现原预测".into());
    }
    Ok((revision, loss / 8.))
}

fn experiment(verifier: &Path, series: &[f64]) -> Result<[(Revision, f64); 2]> {
    let ctx = RunContext::new(LIMIT, None);
    let short = fit(&series[..40], &ctx)?;
    let long = fit(&series[..48], &ctx)?;
    let ridge = replay(
        verifier,
        series,
        Network::Ridge {
            columns: columns(),
            structure: structure(),
        },
        [
            ("fit-40", Predictor::Ridge(&short)),
            ("fit-48", Predictor::Ridge(&long)),
        ],
        &ctx,
    )?;
    drop((short, long));
    let lag = projection([1., 0.])?;
    let last = projection([0., 1.])?;
    let dlinear = replay(
        verifier,
        series,
        Network::DLinear { config: config() },
        [
            ("lag", Predictor::DLinear(&lag)),
            ("last", Predictor::DLinear(&last)),
        ],
        &ctx,
    )?;
    if ctx.used_bytes() != 0 {
        return Err("释放模型和请求后未归还配额".into());
    }
    Ok([ridge, dlinear])
}

fn main() -> Result<()> {
    let verifier = std::env::args_os().nth(1).ok_or("缺少 its-verify 路径")?;
    let mut series: Vec<f64> = serde_json::from_reader(io::stdin().lock())?;
    if series.len() != 64 || series.iter().any(|v| !v.is_finite()) {
        return Err("需要连续 64 分钟的有限输入".into());
    }
    let original = experiment(Path::new(&verifier), &series)?;
    for (i, value) in series[56..].iter_mut().enumerate() {
        *value = if i % 2 == 0 { 1e6 } else { -1e6 };
    }
    let changed = experiment(Path::new(&verifier), &series)?;
    for ((version, loss), (other, altered)) in original.iter().zip(changed) {
        if *version != other || *loss == altered || !loss.is_finite() || !altered.is_finite() {
            return Err("测试区替换必须改变最终评价，不能改变选包结果".into());
        }
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({"ridge":original[0].0.version(), "dlinear":original[1].0.version()}),
    )?;
    Ok(())
}
