//! 用最终目录名生成推理包，调用线程复核取消和信号后再整体移交。

use crate::{CancelToken, compute, error};
use its_core::{Error, RunContext};
use pyo3::prelude::*;
use std::path::Path;

pub(super) fn publish(
    py: Python<'_>,
    token: &CancelToken,
    path: &Path,
    model: &str,
    write: impl FnOnce(&RunContext, &Path) -> Result<(), Error> + Send,
) -> PyResult<()> {
    let invalid = || {
        Error::new(
            "invalid_package",
            "directory",
            model,
            "不能创建或覆盖推理包目录",
        )
    };
    let (_temporary, staged) = compute(py, token, |ctx| {
        let parent = path.parent().ok_or_else(invalid)?;
        let name = path.file_name().ok_or_else(invalid)?;
        let temporary = tempfile::tempdir_in(parent).map_err(|_| invalid())?;
        let staged = temporary.path().join(name);
        write(ctx, &staged)?;
        Ok((temporary, staged))
    })?;
    token.ctx.check().map_err(error)?;
    // POSIX rename 允许覆盖空目录，不能用先查再改替代原子排他提交。
    #[cfg(target_os = "linux")]
    {
        use rustix::fs::{CWD, RenameFlags, renameat_with};
        renameat_with(CWD, &staged, CWD, path, RenameFlags::NOREPLACE).map_err(|_| error(invalid()))
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::MoveFileW;
        // std::fs::rename 允许覆盖。MoveFileW 在目标存在时失败，包括空目录。
        let wide = |path: &Path| {
            let mut name: Vec<_> = path.as_os_str().encode_wide().collect();
            if name.contains(&0) {
                return Err(error(invalid()));
            }
            name.push(0);
            Ok(name)
        };
        let from = wide(&staged)?;
        let to = wide(path)?;
        // 安全性：两块以 NUL 结尾的 UTF-16 缓冲在同步调用返回前均有效。
        if unsafe { MoveFileW(from.as_ptr(), to.as_ptr()) } == 0 {
            return Err(error(invalid()));
        }
        Ok(())
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    compile_error!("此平台尚未验证推理包的排他发布语义");
}
