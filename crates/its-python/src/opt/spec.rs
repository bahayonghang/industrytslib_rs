//! 在解释器内冻结有序变量、取值字典和约束。数值域及容差的语义由 SDK 校验。

use super::{Session, invalid};
use crate::{CancelToken, buffer::names_bytes, compute, error, scalar, text::Text};
use its_core::Error;
use its_opt::{
    Config, Constraint, Direction, Domain, Nsga2, Objective, ProblemSpec, Solver, Variable,
};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList, PyTuple};

pub(super) type Group<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);
pub(super) type Variables<'py> = (Bound<'py, PyTuple>, Bound<'py, PyAny>);

fn config(field: &str) -> PyErr {
    invalid(
        "invalid_config",
        field,
        "求解设置与声明的类型、列数或精度不符",
    )
}

fn sequence(value: &Bound<'_, PyAny>, field: &str) -> PyResult<usize> {
    if !value.is_exact_instance_of::<PyList>() && !value.is_exact_instance_of::<PyTuple>() {
        return Err(config(field));
    }
    value.len()
}

fn integer<T>(value: &Bound<'_, PyAny>, field: &str) -> PyResult<T>
where
    T: for<'a, 'py> FromPyObject<'a, 'py>,
{
    if !value.is_exact_instance_of::<PyInt>() {
        return Err(config(field));
    }
    value.extract().map_err(|_| config(field))
}

fn real(value: &Bound<'_, PyAny>, field: &str) -> PyResult<f64> {
    if !value.is_exact_instance_of::<PyFloat>() && !value.is_exact_instance_of::<PyInt>() {
        return Err(config(field));
    }
    scalar::float64(value, || config(field))
}

fn constraints(
    group: &Group<'_>,
    field: &str,
    count: usize,
    token: &CancelToken,
    copy: &mut crate::context::CopyProgress<'_>,
) -> PyResult<Vec<Constraint>> {
    let scalar = |x: &Bound<'_, PyAny>| {
        if x.is_exact_instance_of::<PyList>() || x.is_exact_instance_of::<PyTuple>() {
            if x.len()? != count {
                return Err(config(field));
            }
            Ok(None)
        } else {
            real(x, field).map(Some)
        }
    };
    let tolerance = scalar(&group.1)?;
    let scale = scalar(&group.2)?;
    let mut columns = Vec::with_capacity(count);
    for i in 0..count {
        if i.is_multiple_of(1024) {
            token.ctx.check().map_err(error)?;
        }
        copy.push(
            &mut columns,
            Constraint {
                name: format!("{field}{i}"),
                unit: String::new(),
                tolerance: match tolerance {
                    Some(v) => v,
                    None => real(&group.1.get_item(i)?, field)?,
                },
                scale: match scale {
                    Some(v) => v,
                    None => real(&group.2.get_item(i)?, field)?,
                },
            },
        );
    }
    Ok(columns)
}

pub(super) fn start(
    (kinds, variables): Variables<'_>,
    directions: &Bound<'_, PyAny>,
    g: Group<'_>,
    h: Group<'_>,
    settings: &Bound<'_, PyTuple>,
    token: &CancelToken,
) -> PyResult<(Session, usize, Py<PyTuple>)> {
    let py = variables.py();
    token.ctx.check().map_err(error)?;
    let population = integer(&settings.get_item(0)?, "population_size")?;
    let dedup = settings
        .get_item(1)?
        .extract::<bool>()
        .map_err(|_| config("eliminate_duplicates"))?;
    let budget = integer(&settings.get_item(2)?, "budget")?;
    let seed = integer(&settings.get_item(3)?, "seed")?;
    let dims = sequence(&variables, "variables")?;
    let objectives = sequence(directions, "directions")?;
    let ng: usize = integer(&g.0, "n_ineq")?;
    let nh: usize = integer(&h.0, "n_eq")?;
    // 列名为一字母加十进制下标。即使约束数量来自单个大整数，也要先准入再建表。
    let table =
        |n: usize, width: usize| n.saturating_mul(width + 1 + usize::MAX.ilog10() as usize + 1);
    let mut bytes = table(dims, size_of::<Variable>() + size_of::<Py<PyAny>>())
        .saturating_add(table(objectives, size_of::<Objective>()))
        .saturating_add(table(ng.saturating_add(nh), size_of::<Constraint>()));
    let choice = kinds.get_item(3)?;
    for item in variables.try_iter()? {
        let var = item?;
        if var.get_type().is(&choice) {
            bytes = bytes.saturating_add(names_bytes(
                &var.get_item(0)?,
                "choice",
                size_of::<String>(),
            )?);
        }
    }
    if bytes > isize::MAX as usize {
        return Err(error(Error::new(
            "resource_exhausted",
            "problem",
            "context",
            "规格字节数溢出",
        )));
    }
    let permit = token.ctx.reserve(bytes).map_err(error)?;
    let mut columns = Vec::with_capacity(dims);
    let mut dictionaries = Vec::with_capacity(dims);
    let mut copy = token.copying("opt_spec");
    for (i, item) in variables.try_iter()?.enumerate() {
        let var = item?;
        let kind = var.get_type();
        let mut dictionary = py.None().into_bound(py);
        let domain = if kind.is(&kinds.get_item(0)?) {
            Domain::Real {
                min: real(&var.get_item(0)?, "lower")?,
                max: real(&var.get_item(1)?, "upper")?,
            }
        } else if kind.is(&kinds.get_item(1)?) {
            Domain::Integer {
                min: integer(&var.get_item(0)?, "lower")?,
                max: integer(&var.get_item(1)?, "upper")?,
                step: integer(&var.get_item(2)?, "step")?,
            }
        } else if kind.is(&kinds.get_item(2)?) {
            Domain::Binary
        } else if kind.is(&choice) {
            let labels = var.get_item(0)?;
            dictionary = py.get_type::<PyTuple>().call1((&labels,))?;
            let mut names = Vec::with_capacity(labels.len()?);
            for item in labels.try_iter()? {
                let name = Text::new(&item?)?.owned();
                copy.add(name.len());
                copy.push(&mut names, name);
            }
            Domain::Choice(names)
        } else {
            return Err(config("variables"));
        };
        dictionaries.push(dictionary);
        copy.push(
            &mut columns,
            Variable {
                name: format!("X{i}"),
                unit: String::new(),
                domain,
            },
        );
    }
    let dictionaries = PyTuple::new(py, dictionaries)?.unbind();
    let mut targets = Vec::with_capacity(objectives);
    for (i, item) in directions.try_iter()?.enumerate() {
        let value = item?;
        let text = Text::new(&value).map_err(|_| config("directions"))?;
        let direction = if text.equals("min") {
            Direction::Min
        } else if text.equals("max") {
            Direction::Max
        } else {
            return Err(config("directions"));
        };
        copy.push(
            &mut targets,
            Objective {
                name: format!("F{i}"),
                unit: String::new(),
                direction,
            },
        );
    }
    let mut spec = ProblemSpec::new("python", "1", columns, targets);
    spec.g = constraints(&g, "G", ng, token, &mut copy)?;
    spec.h = constraints(&h, "H", nh, token, &mut copy)?;
    drop(copy);
    let mut solver = Nsga2::new(population);
    solver.eliminate_duplicates = dedup;
    // SDK 接管规格后按实际容量重新计费，不在会话期间重复持有临时许可。
    let session = compute(py, token, move |ctx| {
        drop(permit);
        solver.start(spec, Config::new(budget, seed), ctx.clone())
    })?;
    Ok((session, population, dictionaries))
}
