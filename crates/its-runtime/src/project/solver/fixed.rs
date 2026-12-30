use super::{Output, budget, check_budget, coordinates, invalid, problem, reserve_rows};
use crate::project::number;
use its_core::{Error, Object, RunContext};
use its_opt::{
    Constraint, Gene, Nsga2, Point, Proposal, Ranked, Reply, Report, Selection, Solver, Values,
    survivors,
};
use serde::{Deserialize, Serialize, Serializer, ser::SerializeStruct};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Initial {
    pop_size: usize,
    seed: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Fixed {
    #[serde(deserialize_with = "number::checked::<_, Vec<f64>>")]
    values: Vec<f64>,
    config: Object<Initial>,
    generations: usize,
    survivor_count: usize,
    selection_types: Vec<String>,
    directions: [String; 2],
    #[serde(rename = "X", deserialize_with = "number::checked::<_, Vec<[f64; 2]>>")]
    x: Vec<[f64; 2]>,
    #[serde(rename = "F", deserialize_with = "number::checked::<_, Vec<[f64; 2]>>")]
    f: Vec<[f64; 2]>,
    #[serde(rename = "G", deserialize_with = "number::checked::<_, Vec<[f64; 1]>>")]
    g: Vec<[f64; 1]>,
    #[serde(rename = "H", deserialize_with = "number::checked::<_, Vec<[f64; 1]>>")]
    h: Vec<[f64; 1]>,
    #[serde(deserialize_with = "number::checked::<_, f64>")]
    tol_g: f64,
    #[serde(deserialize_with = "number::checked::<_, f64>")]
    tol_h: f64,
}

impl Fixed {
    pub(super) fn run(self, ctx: &RunContext, out: &mut Output) -> Result<(), Error> {
        let Initial { pop_size, seed } = self.config.0;
        // values 是制表时的来源通道；评价只接受冻结的 X/F/G/H，不从通道重建样例。
        if self.values.len() != 64 || self.values.iter().all(|&v| v == self.values[0]) {
            return Err(invalid("values", "固定初代来源须为 64 个非恒定读数"));
        }
        if self.generations != 1 {
            return Err(invalid("generations", "固定初代没有后代评价表"));
        }
        let sizes = [self.x.len(), self.f.len(), self.g.len(), self.h.len()];
        if pop_size == 0 || (sizes == [sizes[0]; 4] && sizes[0] != pop_size) {
            return Err(invalid("config.pop_size", "初代须非空，数量须与评价表一致"));
        }
        for (name, size) in ["X", "F", "G", "H"].into_iter().zip(sizes) {
            if size != pop_size {
                return Err(invalid(name, "评价表行数须与 config.pop_size 一致"));
            }
        }
        if !(1..=pop_size).contains(&self.survivor_count) {
            return Err(invalid("survivor_count", "生存数量须在原始初代范围内"));
        }
        let mut modes = [None; 2];
        for name in &self.selection_types {
            let (slot, mode) = match name.as_str() {
                "均衡" => (&mut modes[0], Selection::Balanced),
                "能耗" => (&mut modes[1], Selection::Energy),
                _ => return Err(invalid("selection_types", "不支持的选解方式")),
            };
            if slot.replace(mode).is_some() {
                return Err(invalid("selection_types", "选解方式不能重复"));
            }
        }
        let bounds = std::array::from_fn(|i| {
            self.x
                .iter()
                .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], x| {
                    [lo.min(x[i]), hi.max(x[i])]
                })
        });
        let mut spec = problem("fixed_population", bounds, &self.directions)?;
        spec.g.push(Constraint::new("G", "", self.tol_g, 1.));
        spec.h.push(Constraint::new("H", "", self.tol_h, 1.));
        spec.validate().map_err(|mut e| {
            // 域由 X 的列极值推导；约束标记的是评价列，容差来自单独的输入字段。
            match (e.code, e.field.as_str()) {
                ("invalid_domain", name) => {
                    let column = spec.variables.iter().position(|v| v.name == name).unwrap();
                    e.reason = format!("X 第 {column} 列的跨度必须有限，列号从零开始");
                    e.field = "X".into();
                }
                ("invalid_constraint", "G") => e.field = "tol_g".into(),
                ("invalid_constraint", "H") => e.field = "tol_h".into(),
                _ => {}
            }
            e
        })?;

        let _sources = reserve_rows(ctx, pop_size, size_of::<usize>())?;
        let proposals = reserve_rows(
            ctx,
            pop_size,
            size_of::<Point>() + size_of::<Proposal>() + 2 * size_of::<Gene>(),
        )?;
        let mut solver = Nsga2::new(pop_size);
        let points = self.x.iter().map(|x| x.map(Gene::Real).into()).collect();
        let rows = solver.fix_initial(&spec, points)?;
        if self.survivor_count > rows.len() {
            return Err(invalid("survivor_count", "生存数量须在去重后的初代范围内"));
        }
        let mut session =
            solver.start_reserved(spec, budget(rows.len(), seed), ctx.clone(), proposals)?;
        {
            let batch = session
                .ask()?
                .ok_or_else(|| invalid("initial", "未发出初代"))?;
            let _replies = reserve_rows(ctx, batch.len(), size_of::<Reply>())?;
            let mut replies = Vec::with_capacity(batch.len());
            for candidate in &batch {
                let i = rows[candidate.id.row];
                if coordinates(candidate) != self.x[i] {
                    return Err(invalid("X", "实际候选与冻结评价行不匹配"));
                }
                replies.push(candidate.reply(Values::new(
                    self.f[i].into(),
                    self.g[i].into(),
                    self.h[i].into(),
                )));
            }
            if !session.tell(replies)? || session.ask()?.is_some() {
                return Err(invalid("initial", "固定初代必须完整提交且只提交一批"));
            }
        }
        let report = session.report();
        check_budget(report, rows.len(), "config.pop_size")?;
        if report.stats.discarded != pop_size - rows.len() {
            return Err(invalid("initial", "初代去重计数不符"));
        }
        // 单代且不限档案容量，先按事件核对档案与末代前沿，再让 SDK 按原目标方向选解。
        let front = &report.archive;
        if !report
            .final_front()
            .map(|p| p.candidate.id)
            .eq(front.iter().map(|p| p.candidate.id))
        {
            return Err(invalid("front", "初代前沿与档案不一致"));
        }
        let mut selected = Selected::default();
        if !front.is_empty() && !self.selection_types.is_empty() {
            let _selection =
                reserve_rows(ctx, front.len(), size_of::<&Values>() + size_of::<f64>())?;
            let values: Vec<_> = front.iter().map(|p| p.values.as_ref()).collect();
            for mode in modes.into_iter().flatten() {
                let index = session.spec().select(&values, mode)?;
                let p = &front[index];
                let slot = match mode {
                    Selection::Balanced => &mut selected.balanced,
                    Selection::Energy => &mut selected.energy,
                };
                *slot = Some(Choice {
                    selected_index: index,
                    row: rows[p.candidate.id.row],
                    x: coordinates(&p.candidate),
                    f: &p.values.f,
                });
            }
        }
        // SDK 截断可能临时保留整个边界层及其排序缓冲；原始种群和排名保持只读。
        let _ranking = reserve_rows(ctx, rows.len(), 4 * size_of::<Ranked>())?;
        let order: Vec<_> = report
            .population
            .iter()
            .map(|p| Ranked {
                row: rows[p.candidate.id.row],
                cv: p.cv,
                rank: p.rank,
                crowding: p.crowding,
            })
            .collect();
        let kept = survivors(&order, self.survivor_count);
        ctx.check()?;
        out.write(&FixedResult {
            report,
            rows: &rows,
            kept: &kept,
            selected,
        })
    }
}

#[derive(Default, Serialize)]
struct Selected<'a> {
    #[serde(rename = "均衡", skip_serializing_if = "Option::is_none")]
    balanced: Option<Choice<'a>>,
    #[serde(rename = "能耗", skip_serializing_if = "Option::is_none")]
    energy: Option<Choice<'a>>,
}

#[derive(Serialize)]
struct Choice<'a> {
    selected_index: usize,
    row: usize,
    #[serde(rename = "X")]
    x: [f64; 2],
    #[serde(rename = "F")]
    f: &'a [f64],
}

struct FixedResult<'a> {
    report: &'a Report,
    rows: &'a [usize],
    kept: &'a [Ranked],
    selected: Selected<'a>,
}

// 直接从会话视图写列，避免为每一列再复制一份种群。
struct Column<I>(I);
impl<I: Iterator + Clone> Serialize for Column<I>
where
    I::Item: Serialize,
{
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.clone())
    }
}

impl Serialize for FixedResult<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let pop = &self.report.population;
        let front = &self.report.archive;
        let mut s = serializer.serialize_struct("FixedResult", 12)?;
        s.serialize_field(
            "evaluated_rows",
            &Column(
                self.report
                    .events
                    .iter()
                    .map(|e| self.rows[e.candidate.id.row]),
            ),
        )?;
        s.serialize_field(
            "sorted_rows",
            &Column(pop.iter().map(|p| self.rows[p.candidate.id.row])),
        )?;
        s.serialize_field("feasible", &Column(pop.iter().map(|p| p.cv == 0.)))?;
        s.serialize_field("CV", &Column(pop.iter().map(|p| p.cv)))?;
        s.serialize_field("rank", &Column(pop.iter().map(|p| p.rank)))?;
        s.serialize_field(
            "crowding",
            &Column(
                pop.iter()
                    .map(|p| p.crowding.filter(|&d| d != f64::INFINITY)),
            ),
        )?;
        s.serialize_field(
            "crowding_infinite",
            &Column(pop.iter().map(|p| p.crowding == Some(f64::INFINITY))),
        )?;
        s.serialize_field(
            "pareto_rows",
            &Column(front.iter().map(|p| self.rows[p.candidate.id.row])),
        )?;
        s.serialize_field(
            "X",
            &Column(front.iter().map(|p| coordinates(&p.candidate))),
        )?;
        s.serialize_field("F", &Column(front.iter().map(|p| &p.values.f)))?;
        s.serialize_field("selected", &self.selected)?;
        s.serialize_field("survivor_rows", &Column(self.kept.iter().map(|p| p.row)))?;
        s.end()
    }
}
