#!/usr/bin/env bash
# 只验收本机常规 CPython。工作区原生隔离验证另由 cpu.sh 负责。
set -euo pipefail

mkdir -p target/wheel
out=$(mktemp -d target/wheel/run.XXXXXXXX)
envs=$(mktemp -d target/wheel-env.XXXXXXXX)
export PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=-1
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER RUSTC RUSTDOC

verify() {
    : "${RUSTUP_TOOLCHAIN:?请指定 RUSTUP_TOOLCHAIN}" "${CPU_TARGET:?请指定 CPU_TARGET}"
    git rev-parse --verify HEAD > "$out/HEAD.txt"
    cp Cargo.lock "$out/"
    cp crates/its-python/{Cargo.toml,pyproject.toml} "$out/"
    { rustc -Vv; cargo -V; uv --version; } | tee "$out/toolchain.txt"
    local compiler host python
    compiler=$(awk '/^commit-hash:/ { sub(/\r$/, ""); print $2 }' "$out/toolchain.txt")
    host=$(awk '/^host:/ { sub(/\r$/, ""); print $2 }' "$out/toolchain.txt")
    [[ "$compiler" =~ ^[0-9a-f]{40}$ && "$host" == "$CPU_TARGET" ]]
    local target="target/${compiler:0:16}"
    ITS_SDK_EXAMPLES="$PWD/$target/$host/release/examples"
    case "$host" in
        x86_64-unknown-linux-gnu) python=bin/python ;;
        x86_64-pc-windows-msvc)
            python=Scripts/python.exe
            ITS_SDK_EXAMPLES=$(cygpath -aw "$ITS_SDK_EXAMPLES") ;;
        *) echo "未验收的平台：$host" >&2; return 1 ;;
    esac
    export ITS_SDK_EXAMPLES
    cargo metadata --locked --format-version 1 --no-default-features --features its-python/cpu \
        --filter-platform "$host" > "$out/metadata.json"
    local args=(--locked --no-default-features --target "$host")
    local tree=(cargo tree "${args[@]}" -p its-python --features cpu)
    "${tree[@]}" -e normal,build --prefix depth --format '{p} [{f}]' > "$out/normal-build.txt"
    "${tree[@]}" -e features > "$out/features.txt"
    "${tree[@]}" -d -e normal,build > "$out/duplicates.txt"
    # 反查短包名，解析到两个版本时 Cargo 必须拒绝歧义。
    local dep
    for dep in pyo3 pyo3-ffi numpy ndarray; do
        "${tree[@]}" -e normal,build -i "$dep" > "$out/$dep.txt"
        test -s "$out/$dep.txt"
    done
    cargo build "${args[@]}" --target-dir "$target" --release -p its-models --features ridge --example ridge_reference
    cargo build "${args[@]}" --target-dir "$target" --release -p its-train --features dlinear --example dlinear_reference
    python -B -S tools/reference/build_projects.py
    cp "$target/$host/release/examples/projects.json" "$out/"

    local version build client run wheels
    for version in 3.12.12 3.13.14 3.14.11 3.15.3; do
        run="$out/$version"
        build="$envs/$version-build/$python"
        client="$envs/$version-client/$python"
        uv venv --python "$version" "$envs/$version-build"
        uv pip install --python "$build" 'maturin==1.17.1'
        if [[ "$version" == 3.12.12 ]]; then
            "$build" -I -B - "$out/metadata.json" <<'PY'
import json, sys
from pathlib import Path

metadata = json.loads(Path(sys.argv[1]).read_bytes())
packages = metadata["packages"]
binding, = [p for p in packages if p["name"] == "its-python"]
node, = [n for n in metadata["resolve"]["nodes"] if n["id"] == binding["id"]]
if node["features"] != ["cpu"]:
    raise SystemExit("绑定功能组合不符")
for name, version, links in (
    ("pyo3", "0.30.1", "pyo3-python"),
    ("pyo3-ffi", "0.30.1", "python"),
    ("numpy", "0.30.0", None),
    ("ndarray", "0.16.1", None),
):
    package, = [p for p in packages if p["name"] == name]
    if (package["source"] != "registry+https://github.com/rust-lang/crates.io-index"
            or package["version"] != version or package["links"] != links
            or tuple(map(int, package["rust_version"].split(".")[:2])) > (1, 95)):
        raise SystemExit(f"{name} 来源、版本、链接标识或最低 Rust 版本不符")
    print(name, version, package["rust_version"], links)
PY
        fi
        "$build" -B tools/reference/build_wheel.py --output "$run/dist"
        wheels=("$run"/dist/*.whl)
        [[ ${#wheels[@]} == 1 ]]
        uv venv --python "$version" "$envs/$version-client"
        uv pip install --python "$client" 'numpy==2.5.5' "${wheels[0]}"
        "$client" -I -B -m unittest discover -s tests/python -p test_install.py
        "$client" -I -B -m unittest discover -s tests/python -p test_context.py
        if [[ "$version" == 3.12.12 ]]; then
            # 在构建环境运行检查器，只从干净的消费环境解析已安装的类型声明。
            uv pip install --python "$build" 'mypy==2.5.0'
            "$build" -I -B -m mypy --strict --python-executable "$client" \
                --cache-dir "$envs/mypy" tests/python/typing_consumer.py
        fi
        uv pip install --python "$client" 'pyarrow==27.0.0' 'polars==2.2.0'
        uv pip check --python "$client"
        uv pip list --python "$client" --format freeze > "$run/packages.txt"
        "$client" -I -B -m unittest discover -s tests/python -v
        "$client" -B tools/reference/capture_bindings.py --wheel "${wheels[0]}" --output "$run/measurements"
        "$client" -B tools/reference/capture_projects.py --wheel "${wheels[0]}" --output "$run/projects"
    done
}

verify 2>&1 | tee "$out/verify.log"
