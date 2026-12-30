use crate::{Result, RunContext, error};
use std::sync::Mutex;

#[derive(Debug, Clone, PartialEq)]
pub enum Domain {
    Real { min: f64, max: f64 },
    Integer { min: i64, max: i64, step: u64 },
    Binary,
    Choice(Vec<String>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gene {
    Real(f64),
    Integer(i64),
    Binary(bool),
    Choice(usize),
}
pub type Point = Vec<Gene>;

#[derive(Debug, Clone, PartialEq)]
pub struct Variable {
    pub name: String,
    pub unit: String,
    pub domain: Domain,
}
impl Variable {
    pub fn new(name: &str, unit: &str, domain: Domain) -> Self {
        Self {
            name: name.into(),
            unit: unit.into(),
            domain,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Direction {
    Min,
    Max,
}
impl Direction {
    pub fn loss(self, value: f64) -> f64 {
        match self {
            Self::Min => value,
            Self::Max => -value,
        }
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct Objective {
    pub name: String,
    pub unit: String,
    pub direction: Direction,
}
impl Objective {
    pub fn new(name: &str, unit: &str, direction: Direction) -> Self {
        Self {
            name: name.into(),
            unit: unit.into(),
            direction,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Constraint {
    pub name: String,
    pub unit: String,
    pub tolerance: f64,
    pub scale: f64,
}
impl Constraint {
    pub fn new(name: &str, unit: &str, tolerance: f64, scale: f64) -> Self {
        Self {
            name: name.into(),
            unit: unit.into(),
            tolerance,
            scale,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Aggregation {
    Sum,
    Maximum,
}

/// 版本标识覆盖全部规则；只有调用方明确声明实际输入足以决定结果时才允许缓存。
#[derive(Debug, Clone, PartialEq)]
pub struct ProblemSpec {
    pub id: String,
    pub version: String,
    pub variables: Vec<Variable>,
    pub objectives: Vec<Objective>,
    pub g: Vec<Constraint>,
    pub h: Vec<Constraint>,
    pub aggregation: Aggregation,
    pub deterministic: bool,
    /// 窗口、修订、模型、缩放器、基线、精度、设备等完整依赖的冻结指纹。
    pub context: Option<String>,
    pub depends_on_proposal: bool,
}

#[derive(Debug)]
pub struct Values {
    pub f: Vec<f64>,
    pub g: Vec<f64>,
    pub h: Vec<f64>,
    pub(crate) permit: Mutex<Option<crate::protocol::ValuePermit>>,
}
impl Clone for Values {
    fn clone(&self) -> Self {
        // 深复制产生调用方自己的缓冲区，不延长会话中原分配的寿命。
        Self::new(self.f.clone(), self.g.clone(), self.h.clone())
    }
}
impl PartialEq for Values {
    fn eq(&self, other: &Self) -> bool {
        self.f == other.f && self.g == other.g && self.h == other.h
    }
}
impl Values {
    pub fn new(f: Vec<f64>, g: Vec<f64>, h: Vec<f64>) -> Self {
        Self {
            f,
            g,
            h,
            permit: Mutex::new(None),
        }
    }
    pub fn objectives(f: Vec<f64>) -> Self {
        Self::new(f, Vec::new(), Vec::new())
    }
}

// 只排序借用的指针，不复制字符串或改动枚举编码。小规格直接逐项比对，无须工作区。
fn unique<'a>(
    names: impl Iterator<Item = &'a String> + Clone,
    ctx: Option<&RunContext>,
) -> Result<bool> {
    let count = names.clone().count();
    if count <= 8 {
        return Ok(names.clone().enumerate().all(|(i, name)| {
            !name.trim().is_empty() && !names.clone().take(i).any(|other| other == name)
        }));
    }
    let _scratch = ctx
        .map(|ctx| ctx.reserve(count * size_of::<&String>()))
        .transpose()?;
    let mut sorted = Vec::with_capacity(count);
    for name in names {
        if name.trim().is_empty() {
            return Ok(false);
        }
        sorted.push(name);
    }
    sorted.sort_unstable();
    Ok(!sorted.windows(2).any(|pair| pair[0] == pair[1]))
}

impl ProblemSpec {
    pub fn new(
        id: &str,
        version: &str,
        variables: Vec<Variable>,
        objectives: Vec<Objective>,
    ) -> Self {
        Self {
            id: id.into(),
            version: version.into(),
            variables,
            objectives,
            g: vec![],
            h: vec![],
            aggregation: Aggregation::Sum,
            deterministic: false,
            context: None,
            depends_on_proposal: false,
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.validate_in(None)
    }

    pub(crate) fn validate_in(&self, ctx: Option<&RunContext>) -> Result<()> {
        if self.id.trim().is_empty()
            || self.version.trim().is_empty()
            || self.variables.is_empty()
            || self.objectives.is_empty()
            || !unique(self.variables.iter().map(|v| &v.name), ctx)?
            || !unique(self.objectives.iter().map(|v| &v.name), ctx)?
            || !unique(self.g.iter().chain(&self.h).map(|v| &v.name), ctx)?
        {
            return Err(error(
                "invalid_spec",
                "problem",
                "问题标识、版本、变量与目标不能为空，各组列名必须唯一",
            ));
        }
        for var in &self.variables {
            let valid = match &var.domain {
                Domain::Real { min, max } => min <= max && (max - min).is_finite(),
                Domain::Integer { min, max, step } => min <= max && *step != 0,
                Domain::Binary => true,
                Domain::Choice(dictionary) => {
                    !dictionary.is_empty() && unique(dictionary.iter(), ctx)?
                }
            };
            if !valid {
                return Err(error(
                    "invalid_domain",
                    &var.name,
                    "变量上下界、步长或字典不合法",
                ));
            }
        }
        for c in self.g.iter().chain(&self.h) {
            if !c.scale.is_finite() || c.scale <= 0. || !c.tolerance.is_finite() || c.tolerance < 0.
            {
                return Err(error(
                    "invalid_constraint",
                    &c.name,
                    "约束尺度必须有限且为正，容差必须有限且非负",
                ));
            }
        }
        Ok(())
    }

    pub fn validate_point(&self, x: &[Gene]) -> Result<()> {
        self.validate_genes(x, true)
    }

    // 修复前允许越界或偏离整数步长，不接受额外列、错误编码和非有限值。
    pub(crate) fn validate_genes(&self, x: &[Gene], repaired: bool) -> Result<()> {
        if x.len() != self.variables.len() {
            return Err(error("shape", "X", "变量列数不符"));
        }
        for (v, gene) in self.variables.iter().zip(x) {
            let valid = match (&v.domain, gene) {
                (Domain::Real { min, max }, Gene::Real(x)) => {
                    x.is_finite() && (!repaired || min <= x && x <= max)
                }
                (Domain::Integer { min, max, step }, Gene::Integer(x)) => {
                    !repaired
                        || min <= x
                            && x <= max
                            && *step != 0
                            && x.abs_diff(*min).is_multiple_of(*step)
                }
                (Domain::Binary, Gene::Binary(_)) => true,
                (Domain::Choice(dict), Gene::Choice(i)) => *i < dict.len(),
                _ => false,
            };
            if !valid {
                return Err(error("invalid_point", &v.name, "变量类型或取值不符合声明"));
            }
        }
        Ok(())
    }

    pub fn violation(&self, row: &Values) -> Result<f64> {
        for (field, values, width) in [
            ("F", &row.f, self.objectives.len()),
            ("G", &row.g, self.g.len()),
            ("H", &row.h, self.h.len()),
        ] {
            if values.len() != width {
                return Err(error("shape", field, "评价列数不符"));
            }
            if !values.iter().all(|v| v.is_finite()) {
                return Err(error("nonfinite", field, "评价值必须有限"));
            }
        }
        let residuals = row
            .g
            .iter()
            .copied()
            .zip(&self.g)
            .chain(row.h.iter().map(|v| v.abs()).zip(&self.h));
        let mut cv: f64 = 0.;
        for (value, c) in residuals {
            let excess = (value - c.tolerance).max(0.);
            let part = excess / c.scale;
            cv = match self.aggregation {
                Aggregation::Sum => cv + part,
                Aggregation::Maximum => cv.max(part),
            };
            if !cv.is_finite() || (part == 0. && excess > 0.) {
                return Err(error("numeric_range", &c.name, "归一化违规量超出表示范围"));
            }
        }
        Ok(cv)
    }
}
