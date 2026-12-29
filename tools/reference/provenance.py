"""按回执声明的 Git 提交还原原生源码和锁文件，不用当前分支冒充历史版本。"""

import hashlib
import subprocess
from functools import lru_cache

from evidence import ROOT

PATHS = ('Cargo.toml', 'Cargo.lock', 'crates')


def git(*args):
    return subprocess.check_output(['git', '--no-replace-objects', *args], cwd=ROOT,
                                   stderr=subprocess.PIPE)


@lru_cache(maxsize=32)
def committed(commit):
    try:
        if git('cat-file', '-t', commit).strip() != b'commit':
            raise ValueError('源码版本不是 Git 提交')
        tree = git('ls-tree', '-r', commit, '--', *PATHS)
        lock = git('cat-file', 'blob', f'{commit}:Cargo.lock')
    except subprocess.CalledProcessError as exc:
        raise ValueError(f'不能核实源码或锁文件，请获取完整提交历史：{commit}') from exc
    return hashlib.sha256(tree).hexdigest(), hashlib.sha256(lock).hexdigest()
