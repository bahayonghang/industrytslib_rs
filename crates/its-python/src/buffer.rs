//! 在解释器内取得快照。输出的底层存储和许可只能随 NumPy 的最后一个视图释放。

use std::any::Any;
use std::ops::Deref;
use std::time::Instant;

use its_core::{Error, MemoryPermit, RunContext};
use its_models::ridge::Values;
use ndarray::{ArrayViewD, IxDyn};
use numpy::{Element, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use crate::{CancelToken, error, text::Text};

pub(crate) struct Snapshot<T> {
    pub(crate) values: Vec<T>,
    pub(crate) shape: Vec<usize>,
    pub(crate) permit: MemoryPermit,
    pub(crate) _shape: MemoryPermit,
}

fn value_bytes<T>(shape: &[usize]) -> Result<usize, Error> {
    shape
        .iter()
        .try_fold(size_of::<T>(), |n, &d| n.checked_mul(d))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| invalid_array("快照字节数溢出"))
}

pub(crate) fn snapshot_bytes<T: Element>(array: &Bound<'_, PyArrayDyn<T>>) -> Result<usize, Error> {
    Ok(value_bytes::<T>(array.shape())? + size_of_val(array.shape()))
}

impl<T> Snapshot<T> {
    /// 取得全部额度后才允许复制。形状单独归还，数值可以移交给模型或视图。
    pub(crate) fn copy_from(
        token: &CancelToken,
        shape: &[usize],
        reason: &'static str,
        reserve: impl FnOnce(usize) -> Result<MemoryPermit, Error>,
        copy: impl FnOnce() -> Result<Vec<T>, Error>,
    ) -> Result<Self, Error> {
        let bytes = value_bytes::<T>(shape)?;
        let dims = size_of_val(shape);
        let mut permit = reserve(bytes + dims)?;
        let shape_permit = permit.split_off(dims)?;
        let start = Instant::now();
        let values = copy()?;
        token.record_copy(reason, bytes, start.elapsed());
        Ok(Self {
            values,
            shape: shape.to_vec(),
            permit,
            _shape: shape_permit,
        })
    }
}

/// 只排列下标，不复制名称或打乱用户声明的列序。构造时调用者已交出解释器。
pub(crate) struct NameIndex {
    order: Vec<usize>,
    _permit: MemoryPermit,
}

impl NameIndex {
    pub(crate) fn new<T>(
        ctx: &RunContext,
        items: &[T],
        name: impl Fn(&T) -> &str,
        invalid: impl Fn() -> Error,
    ) -> Result<Self, Error> {
        if items.is_empty() {
            return Err(invalid());
        }
        let permit = ctx.reserve(items.len().saturating_mul(size_of::<usize>()))?;
        let mut order: Vec<_> = (0..items.len()).collect();
        order.sort_unstable_by(|&a, &b| name(&items[a]).cmp(name(&items[b])));
        for (i, &position) in order.iter().enumerate() {
            if i.is_multiple_of(1024) {
                ctx.check()?;
            }
            let text = name(&items[position]);
            if text.is_empty() || i > 0 && name(&items[order[i - 1]]) == text {
                return Err(invalid());
            }
        }
        Ok(Self {
            order,
            _permit: permit,
        })
    }

    pub(crate) fn position(&self, columns: &[String], key: Text<'_>) -> Option<usize> {
        self.order
            .binary_search_by(|&i| key.compare(&columns[i]).reverse())
            .ok()
            .map(|i| self.order[i])
    }

    pub(crate) fn contains(&self, columns: &[String], key: &str) -> bool {
        self.order
            .binary_search_by(|&i| columns[i].as_str().cmp(key))
            .is_ok()
    }
}

/// Python 的 **kwargs 可保留 str 子类。先遍历槽位，确保查表和按文本解码看到同一组参数。
pub(crate) fn check_keywords(
    options: &Bound<'_, PyDict>,
    invalid: impl Fn() -> PyErr,
) -> PyResult<()> {
    if options
        .iter()
        .any(|(key, _)| !key.is_exact_instance_of::<PyString>())
    {
        return Err(invalid());
    }
    Ok(())
}

/// 只从具体序列读取，防止自定义迭代器在计量和快照之间改变长度或内容。
pub(crate) fn names_bytes(
    value: &Bound<'_, PyAny>,
    field: &'static str,
    item_bytes: usize,
) -> PyResult<usize> {
    let invalid = || {
        error(Error::new(
            "invalid_config",
            field,
            "config",
            "需要非空的列名列表或元组",
        ))
    };
    if !(value.is_exact_instance_of::<PyList>() || value.is_exact_instance_of::<PyTuple>()) {
        return Err(invalid());
    }
    let count = value.len()?;
    if count == 0 {
        return Err(invalid());
    }
    let mut bytes = count.saturating_mul(item_bytes);
    for item in value.try_iter()? {
        let text = item?;
        bytes = bytes.saturating_add(Text::new(&text).map_err(|_| invalid())?.len());
    }
    Ok(bytes)
}

pub(crate) fn names(
    value: &Bound<'_, PyAny>,
    field: &'static str,
    token: &CancelToken,
) -> PyResult<(Vec<String>, MemoryPermit)> {
    token.ctx.check().map_err(error)?;
    let bytes = names_bytes(value, field, size_of::<String>())?;
    let permit = token.ctx.reserve(bytes).map_err(error)?;
    let start = Instant::now();
    let mut result = Vec::with_capacity(value.len()?);
    for item in value.try_iter()? {
        result.push(Text::new(&item?)?.owned());
    }
    token.record_copy("config_names", bytes, start.elapsed());
    Ok((result, permit))
}

/// 仅比较调用方传入的序列，不复制列名；各模型自行限定允许的序列容器。
pub(crate) fn check_names(
    ctx: &RunContext,
    sequence: &Bound<'_, PyAny>,
    expected: &[String],
    mismatch: impl Fn() -> PyErr,
) -> PyResult<()> {
    if sequence.len().map_err(|_| mismatch())? != expected.len() {
        return Err(mismatch());
    }
    for (i, name) in expected.iter().enumerate() {
        if i.is_multiple_of(4096) {
            ctx.check().map_err(error)?;
        }
        let item = sequence.get_item(i).map_err(|_| mismatch())?;
        if !Text::new(&item).map_err(|_| mismatch())?.equals(name) {
            return Err(mismatch());
        }
    }
    Ok(())
}

fn invalid_array(reason: &str) -> Error {
    Error::new("invalid_shape", "array", "numpy", reason)
}

fn invalid(reason: &str) -> PyErr {
    error(invalid_array(reason))
}

pub(crate) fn require_copy(copy: bool) -> PyResult<()> {
    if !copy {
        return Err(error(Error::new(
            "copy_required",
            "copy",
            "numpy",
            "不能排除底层数组存在可写别名",
        )));
    }
    Ok(())
}

/// 只借用数组元数据。多输入请求须在制作第一份快照前核对完全部输入。
pub(crate) fn input<'a, 'py, T: Element>(
    value: &'a Bound<'py, PyAny>,
    field: &str,
    origin: &str,
) -> PyResult<&'a Bound<'py, PyArrayDyn<T>>> {
    let shape = |reason: &str| error(Error::new("invalid_shape", field, origin, reason));
    let array = value
        .cast::<PyArrayDyn<T>>()
        .map_err(|_| shape("需要指定精度和本机字节序的 NumPy 数组"))?;
    if !array.is_aligned() {
        return Err(shape("数组未按元素类型对齐"));
    }
    Ok(array)
}

/// 从整组输入的同一份预算切分，不在复制途中重新竞争额度。
pub(crate) fn snapshot_with<T: Element + Copy + 'static>(
    array: &Bound<'_, PyArrayDyn<T>>,
    token: &CancelToken,
    reserve: impl FnOnce(usize) -> Result<MemoryPermit, Error>,
) -> PyResult<Snapshot<T>> {
    token.ctx.check().map_err(error)?;
    // 安全性：已附着解释器，类型已核实且借用仍有效。按当前 ABI 读取标志，不回调子类的 flags 属性。
    let flags = unsafe { (*numpy::npyffi::_PyArray_GET_ITEM_DATA(array.as_array_ptr())).flags };
    let reason = if !array.is_c_contiguous() {
        "numpy_strided"
    } else if flags & numpy::npyffi::NPY_ARRAY_WRITEABLE != 0 {
        "numpy_writable"
    } else {
        "numpy_readonly_alias"
    };
    let source = array.try_readonly().map_err(|_| invalid("数组正在写入"))?;
    Snapshot::copy_from(token, array.shape(), reason, reserve, || {
        // NumPy 允许把非零字节视作真，Rust bool 的有效表示只有 0 和 1。
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<bool>() {
            let raw = array.as_raw_array().cast::<u8>();
            // 安全性：已持有只读借用，bool 与 u8 等宽，按原始步长检查，不构造非法 bool 引用。
            if unsafe { raw.deref_into_view() }.iter().any(|&v| v > 1) {
                return Err(invalid_array("布尔掩码的存储字节必须为 0 或 1"));
            }
        }
        Ok(if array.is_c_contiguous() {
            source
                .as_slice()
                .map_err(|_| invalid_array("无法读取连续数组"))?
                .to_vec()
        } else {
            // 普通迭代器 collect 会为短切片分配额外槽位，超出随视图保留的许可。
            let view = source.as_array();
            let mut values = Vec::with_capacity(view.len());
            values.extend(view.iter().copied());
            values
        })
    })
    .map_err(error)
}

#[pyclass(frozen, module = "industrytslib_rs._native")]
struct Owner {
    storage: Box<dyn Any + Send + Sync>,
    _permit: Option<MemoryPermit>,
}

fn frozen<'py, T, B>(
    py: Python<'py>,
    values: B,
    shape: &[usize],
    permit: Option<MemoryPermit>,
) -> PyResult<Bound<'py, PyArrayDyn<T>>>
where
    T: Element + 'static,
    B: Deref<Target = [T]> + Send + Sync + 'static,
{
    let owner = Bound::new(
        py,
        Owner {
            storage: Box::new(values),
            _permit: permit,
        },
    )?;
    let data = owner.get().storage.downcast_ref::<B>().unwrap();
    let slice = ArrayViewD::from_shape(IxDyn(shape), &**data)
        .map_err(|_| invalid("输出形状与缓冲区不符"))?;
    // 安全性：不可变 Owner 持有底层存储，注册为 base。发布前清除 WRITEABLE，
    // 不向调用方交出能改变地址或重新分配该缓冲区的句柄。
    let result = unsafe { PyArrayDyn::borrow_from_array(&slice, owner.clone().into_any()) };
    result
        .try_readwrite()
        .map_err(|_| invalid("不能冻结输出缓冲区"))?
        .make_nonwriteable();
    Ok(result)
}

pub(crate) fn view<'py, T: Element + 'static>(
    py: Python<'py>,
    values: Vec<T>,
    shape: &[usize],
    permit: MemoryPermit,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    frozen(py, values, shape, Some(permit))
}

pub(crate) fn ridge_view<'py>(
    py: Python<'py>,
    values: Values,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    // Values 自带许可，不能把底层向量拆出或重复收费。
    frozen(py, values, shape, None)
}
