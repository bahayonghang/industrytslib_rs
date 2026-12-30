//! 直接借用 CPython 码点。计量或比较不能在调用者的字符串上留下 UTF-8 缓存。

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyString, string::PyStringData};
use std::cmp::Ordering;

#[derive(Clone, Copy)]
pub(crate) struct Text<'a>(PyStringData<'a>);

impl<'a> Text<'a> {
    pub(crate) fn new(value: &'a Bound<'_, PyAny>) -> PyResult<Self> {
        let text = value.cast::<PyString>()?;
        // 安全性：仅发布常规 CPython 3.12+ 的 x86_64 小端 wheel；借用不跨越解释器附着期。
        let data = unsafe { text.data()? };
        let invalid = match data {
            PyStringData::Ucs1(_) => false,
            PyStringData::Ucs2(s) => s.iter().any(|v| (0xd800..=0xdfff).contains(v)),
            PyStringData::Ucs4(s) => s.iter().any(|&v| char::from_u32(v).is_none()),
        };
        if invalid {
            return Err(PyValueError::new_err("字符串含无效 Unicode 码点"));
        }
        Ok(Self(data))
    }

    fn chars(self) -> impl DoubleEndedIterator<Item = char> + 'a {
        let count = self.0.as_bytes().len() / self.0.value_width_bytes();
        (0..count).map(move |i| match self.0 {
            PyStringData::Ucs1(s) => char::from(s[i]),
            PyStringData::Ucs2(s) => char::from_u32(u32::from(s[i])).expect("已检查码点"),
            PyStringData::Ucs4(s) => char::from_u32(s[i]).expect("已检查码点"),
        })
    }

    pub(crate) fn is_empty(self) -> bool {
        self.0.as_bytes().is_empty()
    }

    pub(crate) fn len(self) -> usize {
        if let PyStringData::Ucs1(s) = self.0 {
            return s.len() + s.iter().filter(|v| !v.is_ascii()).count();
        }
        self.chars().map(char::len_utf8).sum()
    }

    pub(crate) fn owned(self) -> String {
        let mut result = String::with_capacity(self.len());
        result.extend(self.chars());
        result
    }

    pub(crate) fn compare(self, other: &str) -> Ordering {
        self.chars().cmp(other.chars())
    }

    pub(crate) fn equals(self, other: &str) -> bool {
        self.compare(other).is_eq()
    }

    pub(crate) fn strip_suffix(self, suffix: &str) -> Option<Self> {
        let mut end = self.chars().rev();
        let mut count = 0;
        for c in suffix.chars().rev() {
            if end.next() != Some(c) {
                return None;
            }
            count += 1;
        }
        Some(Self(match self.0 {
            PyStringData::Ucs1(s) => PyStringData::Ucs1(&s[..s.len() - count]),
            PyStringData::Ucs2(s) => PyStringData::Ucs2(&s[..s.len() - count]),
            PyStringData::Ucs4(s) => PyStringData::Ucs4(&s[..s.len() - count]),
        }))
    }
}
