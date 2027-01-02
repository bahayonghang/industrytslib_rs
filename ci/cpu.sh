#!/usr/bin/env bash
set -euo pipefail

mkdir -p target/cpu
out=$(mktemp -d target/cpu/run.XXXXXXXX)

# 只查发行依赖和动态库名，不把源码目录、开发依赖或配置中的算法名当成依赖。
check_dependencies() {
    awk -v opt="${2:-0}" '
        { sub(/^[0-9]+[[:space:]]*/, "") }
        opt && tolower($1) ~ /candle|polars|its-(models|train|runtime|nn)/ {
            print "独立优化库引入模型或数据框架：" $1 > "/dev/stderr"
            failed = 1
        }
        tolower($1) ~ /python|pyo3|numpy|cuda|cudnn|cublas|cufft|curand|cusparse|nvrtc|nvml|nvidia|rocm|hipblas|amdhip|opencl|vulkan|gpu|tensorrt|sql|postgres|libpq|odbc|influxdb|mongodb|redis|duckdb|mariadb|tiberius/ {
            print "CPU 构建含禁用依赖：" $0 > "/dev/stderr"
            failed = 1
        }
        END {
            if (!NR) print "未读到依赖：" FILENAME > "/dev/stderr"
            exit (failed || !NR)
        }
    ' "$1"
}

check_workspace() {
    local name=$1 manifest=$2 target_dir=$3 package
    shift 3
    "${cargo[@]}" metadata --locked --format-version 1 --no-default-features --filter-platform "$target" \
        --manifest-path "$manifest" > "$out/$name.metadata.json"
    for package in "$@"; do
        local tree=("${cargo[@]}" tree --locked -p "$package" --target "$target" --no-default-features --manifest-path "$manifest")
        "${tree[@]}" -e normal,build --prefix depth --format '{p} [{f}]' > "$out/$package.normal-build.txt"
        "${tree[@]}" -e features > "$out/$package.features.txt"
        "${tree[@]}" -d -e normal,build > "$out/$package.duplicates.txt"
        case "$package" in
            its-opt|its-opt-consumer) check_dependencies "$out/$package.normal-build.txt" 1 ;;
            *) check_dependencies "$out/$package.normal-build.txt" ;;
        esac
    done
    "${cargo[@]}" fmt --all --manifest-path "$manifest" -- --check
    local args=(--locked --no-default-features --target "$target" --manifest-path "$manifest" --target-dir "$target_dir")
    "${cargo[@]}" test --workspace "${args[@]}"
    # 编译器产物消息记录实际启用的特性，区别于元数据中的可选特性声明。
    "${cargo[@]}" build --release "${args[@]}" --workspace --message-format=json-render-diagnostics > "$out/$name.release.jsonl"
}

check_linkage() {
    local binary=$1 name=$2
    "$objdump" -p "$binary" > "$out/$name.headers.txt"
    awk '$1 == "NEEDED" || ($1 == "DLL" && $2 == "Name:") { print $NF }' \
        "$out/$name.headers.txt" > "$out/$name.libraries.txt"
    check_dependencies "$out/$name.libraries.txt"
}

verify() {
    set -x
    cp Cargo.lock "$out/Cargo.lock"
    cp tests/consumer/Cargo.lock "$out/consumer.lock"
    cp tests/opt-consumer/Cargo.lock "$out/opt-consumer.lock"
    cp tests/consumer/project.toml "$out/project.toml"
    git rev-parse --verify HEAD > "$out/HEAD.txt"
    : "${RUSTUP_TOOLCHAIN:?请指定 RUSTUP_TOOLCHAIN}"
    {
        rustup show active-toolchain
        rustc -Vv
        cargo -V
        rustfmt --version
    } > "$out/toolchain.txt"
    cat "$out/toolchain.txt"
    local host target sysroot suffix='' objdump cli consumer linker tool compiler artifacts
    host=$(awk '/^host:/ { sub(/\r$/, ""); print $2; exit }' "$out/toolchain.txt")
    target=${CPU_TARGET:-$host}
    [[ "$target" == "$host" ]]
    # 同一 target 中的无哈希同名程序可能由另一版编译器留下。整组产物按编译器提交隔离。
    compiler=$(awk '/^commit-hash:/ { sub(/\r$/, ""); print $2; exit }' "$out/toolchain.txt")
    [[ "$compiler" =~ ^[0-9a-f]{40}$ ]]
    artifacts="target/${compiler:0:16}"
    sysroot=$(rustc --print sysroot)
    local isolated=(env -i PATH="$PWD/$out/empty")
    mkdir "$out/empty"
    case "$(uname -s):$target" in
        Linux:x86_64-unknown-linux-gnu)
            linker=$(mktemp -d "$PWD/target/linker.XXXXXXXX")
            for tool in cc ld as ar; do
                ln -s "$(command -v "$tool")" "$linker/$tool"
            done
            ;;
        MINGW*:x86_64-pc-windows-msvc|MSYS*:x86_64-pc-windows-msvc|UCRT*:x86_64-pc-windows-msvc)
            suffix=.exe
            sysroot=$(cygpath -u "${sysroot%$'\r'}")
            isolated+=(SYSTEMROOT="$(cygpath -wW)")
            ;;
        *) echo "不支持在当前主机验证 $target" >&2; return 1 ;;
    esac
    objdump="$sysroot/lib/rustlib/$target/bin/llvm-objdump$suffix"

    # 编译和测试只在工具链与链接工具中查找命令。MSVC 由 rustc 定位。
    local build_path="$sysroot/bin"
    if [[ -z "$suffix" ]]; then
        build_path+=":$linker"
    fi
    local cargo=(env -u PYTHONHOME -u PYTHONPATH -u VIRTUAL_ENV -u CUDA_PATH -u CUDA_HOME
        -u RUSTC_WRAPPER -u RUSTC_WORKSPACE_WRAPPER -u RUSTC -u RUSTDOC
        PATH="$build_path" "$sysroot/bin/cargo$suffix")
    if PATH="$build_path" command -v python python3 py nvcc nvidia-smi > "$out/unexpected-tools.txt"; then
        echo "构建路径中存在 Python 或 GPU 工具" >&2
        return 1
    fi

    check_workspace workspace Cargo.toml "$artifacts" its-core its-models its-runtime its-cli \
        its-data its-dataset its-preprocess its-opt its-nn its-ml its-train its-decision
    # 未启用 cpu 时 Python 发行成员只剩一个空的动态库，不得向工作区传播链接依赖。
    "${cargo[@]}" tree --locked -p its-python --target "$target" --no-default-features \
        -e normal,build --prefix depth > "$out/its-python.disabled.txt"
    awk 'NR != 1 || $1 != "0its-python" { exit 1 } END { if (!NR) exit 1 }' "$out/its-python.disabled.txt"
    if [[ -n "$suffix" ]]; then
        check_linkage "$PWD/$artifacts/$target/release/_native.dll" python-disabled
    else
        check_linkage "$PWD/$artifacts/$target/release/lib_native.so" python-disabled
    fi
    cli="$PWD/$artifacts/$target/release/industryts-rs$suffix"
    check_linkage "$cli" its-cli
    ITS_CLI=$cli
    if [[ -n "$suffix" ]]; then
        ITS_CLI=$(cygpath -aw "$cli")
    fi
    export ITS_CLI
    check_workspace consumer tests/consumer/Cargo.toml "$artifacts/consumer" its-consumer
    consumer="$PWD/$artifacts/consumer/$target/release/its-consumer$suffix"
    check_linkage "$consumer" its-consumer

    "${isolated[@]}" "$cli" list > "$out/list.json"
    "${isolated[@]}" "$consumer" list > "$out/consumer-list.json"
    "${isolated[@]}" "$cli" check tests/consumer/project.toml > "$out/cli.json"
    "${isolated[@]}" "$consumer" tests/consumer/project.toml > "$out/consumer.json"
    grep -q '"id":"time_series:soft_sensor:VanillaLSTM"' "$out/list.json"
    diff -u "$out/list.json" "$out/consumer-list.json"
    test -s "$out/cli.json"
    diff -u "$out/cli.json" "$out/consumer.json"

    # 第三方优化消费者只链接独立求解库，不能由工作区其它成员带入模型后端。
    check_workspace opt-consumer tests/opt-consumer/Cargo.toml "$artifacts/opt-consumer" its-opt-consumer
    local opt="$PWD/$artifacts/opt-consumer/$target/release/its-opt-consumer$suffix"
    check_linkage "$opt" its-opt-consumer
    "${isolated[@]}" "$opt" > "$out/optimization.txt"
    test -s "$out/optimization.txt"

    local args=(--locked --no-default-features --target "$target" --target-dir "$artifacts")
    local files=(-p its-data -p its-dataset --features its-dataset/files)
    "${cargo[@]}" test "${args[@]}" "${files[@]}"
    local python=python3 native_path="$build_path"
    if [[ -n "$suffix" ]]; then
        python=python
        native_path=$(cygpath -aw "$build_path")
    fi
    export PYTHONUTF8=1
    "${cargo[@]}" test "${args[@]}" --release "${files[@]}" --test windows --no-run \
        --message-format=json-render-diagnostics > "$out/files.release.jsonl"
    local windows
    windows=$("$python" -B -S -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    entries = map(json.loads, stream)
    binary, = [e["executable"] for e in entries if e["reason"] == "compiler-artifact"
               and e["target"]["name"] == "windows" and e["target"]["kind"] == ["test"]]
    print(binary, end="")
' "$out/files.release.jsonl")
    if [[ -n "$suffix" ]]; then
        windows=$(cygpath -u "$windows")
    fi
    check_linkage "$windows" files
    PATH="$build_path" "$windows" --exact files_produce_identical_causal_windows_and_fitted_replay \
        | tee "$out/files-replay.txt"
    grep -q 'test result: ok. 1 passed;' "$out/files-replay.txt"
    local tree=("${cargo[@]}" tree --locked --no-default-features --target "$target" "${files[@]}")
    "${tree[@]}" -e normal,build --prefix depth --format '{p} [{f}]' > "$out/files.normal-build.txt"
    "${tree[@]}" -e features > "$out/files.features.txt"
    "${tree[@]}" -d -e normal,build > "$out/files.duplicates.txt"
    check_dependencies "$out/files.normal-build.txt"

    local examples=(-p its-nn -p its-preprocess -p its-opt --examples)
    "${cargo[@]}" test "${args[@]}" "${examples[@]}"
    local backend
    for backend in ridge dlinear; do
        local packages
        if [[ "$backend" == ridge ]]; then
            packages=(-p its-ml -p its-models -p its-runtime --features its-runtime/ridge)
        else
            packages=(-p its-nn -p its-models -p its-train -p its-runtime --features its-train/dlinear,its-runtime/dlinear)
        fi
        tree=("${cargo[@]}" tree --locked --no-default-features --target "$target" "${packages[@]}")
        "${tree[@]}" -e normal,build --prefix depth --format '{p} [{f}]' > "$out/$backend.normal-build.txt"
        "${tree[@]}" -e features > "$out/$backend.features.txt"
        "${tree[@]}" -d -e normal,build > "$out/$backend.duplicates.txt"
        check_dependencies "$out/$backend.normal-build.txt"
        "${cargo[@]}" test "${args[@]}" "${packages[@]}" --tests --examples
        if [[ "$backend" == dlinear ]]; then
            # 默认工作区关闭模型特性，无法覆盖训练结果和参数视图的编译期反例。
            "${cargo[@]}" test "${args[@]}" "${packages[@]}" --doc
        fi
    done
    grep -Eq '^[0-9]+faer ' "$out/ridge.normal-build.txt"
    grep -Eq '^[0-9]+candle-core ' "$out/dlinear.normal-build.txt"
    if grep -E '^[0-9]+(its-nn|candle-core) ' "$out/ridge.normal-build.txt" ||
        grep -E '^[0-9]+(its-ml|faer) ' "$out/dlinear.normal-build.txt" ||
        grep -E '^[0-9]+(faer|candle-core|reqwest) ' "$out"/its-*.normal-build.txt; then
        echo '模型或网络后端越过特性边界' >&2
        return 1
    fi
    for spec in \
        'recurrent:its-train:recurrent:its-ml|faer' \
        'attention:its-train:attention:its-ml|faer' \
        'regression:its-models:regression:its-nn|candle-core' \
        'ensemble:its-models:ensemble:its-nn|candle-core|faer' \
        'trajectory:its-decision:ridge:its-nn|candle-core|its-data' \
        'monitoring:its-runtime:monitoring:its-nn|candle-core|its-data' \
        'conv:its-train:conv:its-ml|faer' \
        'future-cv:its-train:future-cv:its-ml|faer' \
        'frequency:its-train:frequency:its-ml|faer' \
        'fusion:its-train:fusion:its-ml|faer' \
        'mamba:its-train:mamba:its-ml|faer' \
        'multiscale-mamba:its-train:multiscale-mamba:its-ml|faer' \
        'graph-lf-world:its-train:graph-lf-world:its-ml|faer' \
        'future-cv-world:its-train:future-cv-world:its-ml|faer' \
        'pg-moead:its-decision:pg-moead:its-nn|candle-core|its-data|its-ml|faer'; do
        IFS=: read -r label pkg feat forbidden <<< "$spec"
        "${cargo[@]}" tree --locked --no-default-features --target "$target" -p "$pkg" --features "$feat" \
            -e normal,build --prefix depth --format '{p} [{f}]' > "$out/$label.normal-build.txt"
        check_dependencies "$out/$label.normal-build.txt"
        if grep -E "^[0-9]+($forbidden) " "$out/$label.normal-build.txt"; then
            echo "$label 特性越界引入禁用依赖" >&2
            return 1
        fi
        if [[ "$label" == regression ]]; then
            "${cargo[@]}" build "${args[@]}" -p "$pkg" --features "$feat" --example regression_reference \
                --message-format=json-render-diagnostics > "$out/regression-example.debug.jsonl"
            ITS_REGRESSION_EXAMPLE=$("$python" -B -S -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    entries = map(json.loads, stream)
    binary, = [e["executable"] for e in entries if e["reason"] == "compiler-artifact"
               and e["target"]["name"] == "regression_reference" and e["target"]["kind"] == ["example"]]
    print(binary, end="")
' "$out/regression-example.debug.jsonl")
            export ITS_REGRESSION_EXAMPLE
        fi
        "${cargo[@]}" test "${args[@]}" -p "$pkg" --features "$feat" --tests --examples
        if [[ "$label" == frequency ]]; then
            "${cargo[@]}" test "${args[@]}" -p its-nn -p its-models \
                --features its-nn/frequency,its-models/frequency --tests
        fi
        if [[ "$label" == fusion ]]; then
            "${cargo[@]}" test "${args[@]}" -p its-nn -p its-models \
                --features its-nn/fusion,its-models/fusion --tests
        fi
        if [[ "$label" == mamba ]]; then
            "${cargo[@]}" test "${args[@]}" -p its-nn -p its-models \
                --features its-nn/mamba,its-models/mamba --tests
        fi
        if [[ "$label" == multiscale-mamba ]]; then
            "${cargo[@]}" test "${args[@]}" -p its-nn -p its-models \
                --features its-nn/multiscale-mamba,its-models/multiscale-mamba --tests
        fi
        if [[ "$label" == graph-lf-world ]]; then
            "${cargo[@]}" test "${args[@]}" -p its-nn -p its-models \
                --features its-nn/graph-lf-world,its-models/graph-lf-world --tests
        fi
        if [[ "$label" == future-cv-world ]]; then
            "${cargo[@]}" test "${args[@]}" -p its-nn -p its-models \
                --features its-nn/future-cv-world,its-models/future-cv-world --tests
        fi
    done
    local consumer_mon=(--locked --no-default-features --target "$target"
        --manifest-path tests/consumer/Cargo.toml --features monitoring)
    "${cargo[@]}" tree "${consumer_mon[@]}" -e normal,build --prefix depth --format '{p} [{f}]' \
        > "$out/consumer-monitoring.normal-build.txt"
    check_dependencies "$out/consumer-monitoring.normal-build.txt"
    if grep -E '^[0-9]+(its-nn|candle-core|its-data|reqwest) ' "$out/consumer-monitoring.normal-build.txt"; then
        echo 'consumer monitoring 特性越界引入禁用依赖' >&2
        return 1
    fi
    "${cargo[@]}" test "${consumer_mon[@]}" --target-dir "$artifacts/consumer" --test monitoring_extension
    "$python" -B -S tools/reference/build.py --group all --build-path "$native_path"
    local bin="$PWD/$artifacts/$target/release/examples" example
    for example in preprocess_reference clean_reference ridge_reference dlinear_reference solver_reference scan_reference \
        recurrent_reference attention_reference trajectory_reference regression_reference ensemble_reference monitoring_reference \
        conv_reference future_cv_reference frequency_reference fusion_reference mamba_reference multiscale_mamba_reference graph_lf_world_reference future_cv_world_reference pg_moead_reference; do
        check_linkage "$bin/$example$suffix" "$example"
    done

    # Python 仅作对照与计量，原生示例运行时仍隔离 PATH，不安装私库，不读取生产数据。
    "$python" -B -S tools/reference/evidence.py
    (cd tools/reference && "$python" -B -S -m unittest test_public test_evidence test_zdt1 test_native test_catalog test_services test_bindings test_projects test_cpu2_evidence test_convert_cpu3_pth test_cpu4_reference test_convert_cpu4_pth test_cpu5_reference test_convert_cpu5_pth test_cpu6_reference test_convert_cpu6_pth test_cpu7_reference test_convert_cpu7_pth test_cpu8_reference test_convert_cpu8_pth test_cpu9_reference test_convert_cpu9_pth)
    "$python" -B -S tools/reference/replay.py --bin "$bin" --output "$out/native"
    "$python" -B -S tools/reference/replay.py --bin "$bin" --output "$out/cpu2" \
        --issue 18 --issue 19 --issue 29 --issue 34 --issue 35 --issue 72
    "$python" -B -S tools/reference/replay.py --bin "$bin" --output "$out/cpu3" \
        --issue 17 --issue 20 --issue 30
    "$python" -B -S tools/reference/replay.py --bin "$bin" --output "$out/cpu4" \
        --issue 23
    "$python" -B -S tools/reference/replay.py --bin "$bin" --output "$out/cpu5" \
        --issue 27
    "$python" -B -S tools/reference/replay.py --bin "$bin" --output "$out/cpu6" \
        --issue 22
    "$python" -B -S tools/reference/replay.py --bin "$bin" --output "$out/cpu7" \
        --issue 24
    "$python" -B -S tools/reference/replay.py --bin "$bin" --output "$out/cpu8" \
        --issue 25
    "$python" -B -S tools/reference/replay.py --bin "$bin" --output "$out/cpu9" \
        --issue 26

    # 两个后端独立验收后再组合；重载程序与发布测试必须来自同一轮 Cargo 构建。
    local publication=(-p its-runtime --no-default-features --features ridge,dlinear --locked --target "$target")
    tree=("${cargo[@]}" tree "${publication[@]}")
    "${tree[@]}" -e normal,build --prefix depth --format '{p} [{f}]' > "$out/publication.normal-build.txt"
    "${tree[@]}" -e features > "$out/publication.features.txt"
    "${tree[@]}" -d -e normal,build > "$out/publication.duplicates.txt"
    check_dependencies "$out/publication.normal-build.txt"
    "$python" -B -S tools/reference/capture_publication.py --build-path "$native_path" --output "$out/publication"
    "$python" -B -S tools/reference/publication_shadow.py --build-path "$native_path" --output "$out/publication-shadow.json"
    check_linkage "$bin/publication_shadow$suffix" publication_shadow

    # 最小构建和分别启用两种模型的检查通过后，才装配项目运行入口。
    local project=(-p its-runtime -p its-cli --features its-cli/project,its-runtime/project)
    tree=("${cargo[@]}" tree --locked --no-default-features --target "$target" "${project[@]}")
    "${tree[@]}" -e normal,build --prefix depth --format '{p} [{f}]' > "$out/project.normal-build.txt"
    "${tree[@]}" -e features > "$out/project.features.txt"
    "${tree[@]}" -d -e normal,build > "$out/project.duplicates.txt"
    check_dependencies "$out/project.normal-build.txt"
    "${cargo[@]}" test "${args[@]}" "${project[@]}" --tests --examples
    "$python" -B -S tools/reference/build_projects.py --build-path "$native_path"
    cp "$bin/projects.json" "$out/projects.json"
    check_linkage "$bin/project_consumer$suffix" project-consumer
    check_linkage "$cli" project-cli
    check_linkage "$bin/../its-verify$suffix" its-verify
}

verify 2>&1 | tee "$out/verify.log"
