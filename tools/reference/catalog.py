"""在独立 CPU 子进程核对 IndustryTSLib 4.0.1 目录；不生成数值基准。"""

import argparse
import ast
import csv
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter
from pathlib import Path


GATES = {
    "mamba_ssm": ("mamba_ssm",),
    "torch_geometric": ("torch_geometric",),
    "statsmodels + vmdpy": ("statsmodels", "vmdpy"),
    "torchcde + torchdiffeq": ("torchcde", "torchdiffeq"),
}
SCOPES = {"目录": 257, "扩展": 15, "直达": 122}
ADAPTERS = {
    "RocketClassifierAdapter": "aeon", "MiniRocketClassifierAdapter": "aeon",
    "MultiRocketHydraClassifierAdapter": "aeon", "SAITSImputer": "pypots", "TS2VecEncoder": "ts2vec",
}


def record_failure(item, stage, exc):
    # 私库异常常含本机路径、配置或输入。只保留错误类型和可定位的包名。
    item[stage] = stage + "_failed"
    item["error"] = type(exc).__name__
    while exc.__cause__ is not None:
        exc = exc.__cause__
    item["cause"] = type(exc).__name__
    if isinstance(exc, ModuleNotFoundError) and exc.name and re.fullmatch(r"[\w.]+", exc.name):
        item["missing_dependency"] = exc.name.split(".")[0]
    elif isinstance(exc, ImportError):
        # ScatterAD 等工厂用 find_spec 主动抛 ImportError，没有结构化的 name。
        for deps in GATES.values():
            for dep in deps:
                if dep in str(exc) and importlib.util.find_spec(dep) is None:
                    item["missing_dependency"] = dep
                    return


def construct(item, factory, *args, **kwargs):
    item["factory"] = factory.__name__
    try:
        instance = factory(*args, **kwargs)
    except Exception as exc:
        record_failure(item, "construction", exc)
        return None
    if instance is None:
        raise ValueError("工厂未返回实例")
    item.update(construction="constructed", product=type(instance).__name__)
    return instance


def dlinear(task):
    from industrytslib.models.time_series import build_time_series_model
    import torch

    item = {"task": task, "evidence": "build_time_series_model", "execution": "not_attempted"}
    model = construct(item, build_time_series_model, "DLinear", {
        "task_name": task, "seq_len": 8, "pred_len": 2, "enc_in": 1, "moving_avg": 3, "num_class": 3,
    })
    if model is not None:
        with torch.inference_mode():
            try:
                output = model(torch.zeros(1, 8, 1), None, None, None)
            except Exception as exc:
                record_failure(item, "execution", exc)
            else:
                item.update(execution="executed", shape=list(output.shape))
    return item


def negative_controls():
    from industrytslib.models.time_series import ModelRegistry, build_time_series_model

    before = ModelRegistry.get_metadata("LSTM").name
    if before != "VanillaLSTM" or ModelRegistry.get_metadata("DLinear") is None:
        raise ValueError("别名冲突对照前提不符")
    try:
        ModelRegistry.register_alias("LSTM", "DLinear")
    except ValueError:
        after = ModelRegistry.get_metadata("LSTM").name
        if before != after:
            raise ValueError("冲突后别名目标改变") from None
    else:
        raise ValueError("别名冲突未被拒绝")

    adapter = "RocketClassifierAdapter"
    if ModelRegistry.get_metadata(adapter) is None:
        raise ValueError("缺依赖对照入口未注册")
    # 只在子进程最后注入，避免污染正常采集。覆盖已安装或已缓存的可选依赖。
    for name in list(sys.modules):
        if name.startswith("aeon."):
            del sys.modules[name]
    sys.modules["aeon"] = None
    missing = {"id": "time_series:classification:" + adapter, "registration": "registered",
               "execution": "not_attempted", "masked": "aeon"}
    construct(missing, build_time_series_model, adapter, {})
    if missing.get("missing_dependency") != "aeon":
        raise ValueError("缺依赖对照未捕获指定包")
    failure = dlinear("invalid_task")
    if failure["execution"] != "execution_failed" or failure["error"] != "ValueError":
        raise ValueError("非法任务对照未触发执行失败")
    return {
        "missing_dependency": {**missing, "status": missing["construction"]},
        "alias_conflict": {"alias": "LSTM", "target": before, "attempted": "DLinear",
                           "status": "rejected", "after": after, "error": "ValueError"},
        "execution_failure": {"id": "time_series:forecasting:DLinear", "registration": "registered",
                              "status": failure["execution"], **failure},
    }


def inspect_dispatch(observed):
    from industrytslib import get_trainer
    from industrytslib.core.decision_pipeline import DECISION_CLASS_MAP
    from industrytslib.core.predictor_pipeline import PREDICTOR_CLASS_MAP, PREDICTOR_TYPE_ALIASES, normalize_predictor_type
    from industrytslib.core.training_pipeline import TRAINER_CLASS_MAP, normalize_model_type
    from industrytslib.core.model_trainers.prediction_trainers.ml_trainer import ML_ALGORITHM_REGISTRY, MLTrainer
    from industrytslib.core.model_trainers.prediction_trainers.canonical_bundle_ml_comparison_trainer import (
        CanonicalBundleMLComparisonTrainer, SUPPORTED_ESTIMATORS,
    )
    from industrytslib.models.time_series import SAMPLING_MODEL_NAMES
    from industrytslib.models.time_series.forecasting.world_model_contract import FUTURE_CV_WORLD_MODEL_NAMES

    trainers = {str(key): cls.__name__ for key, cls in TRAINER_CLASS_MAP.items() if cls is not None}
    aliases = {str(key): normalize_model_type(key, warn_deprecated=False) for key in TRAINER_CLASS_MAP}
    trainer = get_trainer(project_name="catalog", dbconfig=None, model_type="ml_trainer")
    trainers["ml_trainer"] = type(trainer).__name__
    try:
        for name, target in sorted(ML_ALGORITHM_REGISTRY.items()):
            item = {"evidence": "ML_ALGORITHM_REGISTRY", "symbol": target["class"], "factory": "MLTrainer.build_model"}
            observed["MLTrainer:regressor:" + name] = item
            trainer.algorithm_name, trainer.model_parameter = name, {}
            trainer.ml_model = None
            try:
                trainer.build_model()
            except Exception as exc:
                record_failure(item, "construction", exc)
            else:
                item.update(construction="constructed", product=type(trainer.ml_model).__name__)
                if item["product"] != target["class"] or type(trainer) is not MLTrainer:
                    item["differences"] = ["factory_substitution"]
    finally:
        trainer.writer.close()

    # XGBoost 是同一个回归器的第二条调用链，不另分配 ID。
    for name in SUPPORTED_ESTIMATORS:
        if name not in ML_ALGORITHM_REGISTRY:
            item = {"evidence": "SUPPORTED_ESTIMATORS"}
            observed["comparison:regressor:" + name] = item
            estimator = construct(item, CanonicalBundleMLComparisonTrainer._build_estimator, name, {}, seed=2025)
            if estimator is not None:
                item["symbol"] = item["product"]

    return {
        "trainers": trainers, "trainer_aliases": {k: v for k, v in aliases.items() if k != v},
        "predictors": {str(k): v.__name__ for k, v in PREDICTOR_CLASS_MAP.items()},
        "predictor_aliases": {k: normalize_predictor_type(k, warn_deprecated=False) for k in PREDICTOR_TYPE_ALIASES},
        "decisions": {str(k): v.__name__ for k, v in DECISION_CLASS_MAP.items()},
        "comparison": sorted(SUPPORTED_ESTIMATORS), "sampling": sorted(SAMPLING_MODEL_NAMES),
        "future_cv": sorted(FUTURE_CV_WORLD_MODEL_NAMES),
    }


def inspect_time_series(descriptor, item, dispatch):
    from industrytslib.models.time_series import ModelRegistry, build_time_series_model

    name = descriptor.name
    item.update(evidence="build_algorithm_catalog + ModelRegistry.get", future_cv=name in dispatch["future_cv"])
    for alias in descriptor.aliases:
        if ModelRegistry.get_entry(alias) is not ModelRegistry.get_entry(name):
            item.setdefault("differences", []).append("alias_target_mismatch")
    try:
        model = ModelRegistry.get(name)
    except Exception as exc:
        record_failure(item, "resolution", exc)
        item.update(status="resolution_failed", differences=["resolution_failed"])
        return
    item.update(symbol=model.__name__, resolution="resolved")
    if name in ADAPTERS:
        item["reference_dependency"] = ADAPTERS[name]
        construct(item, build_time_series_model, name, {
            "seq_len": 8, "enc_in": 1, "n_layers": 1, "n_heads": 1,
            "d_model": 8, "d_ff": 16, "dropout": 0.0, "device": "cpu",
        })
    elif name == "DLinear":
        tasks = ["long_term_forecast", "short_term_forecast", "classification", "imputation", "anomaly_detection"]
        item["tasks"] = [dlinear(task) for task in tasks]
        for stage in ("construction", "execution"):
            states = {task[stage] for task in item["tasks"]}
            item[stage] = stage + "_failed" if stage + "_failed" in states else (
                "not_attempted" if "not_attempted" in states else states.pop()
            )


def inspect_catalog(descriptors, observed, dispatch):
    from industrytslib.core.fault_diagnosis import FAULT_DIAGNOSIS_CLASS_MAP, FaultDiagnosisConfig, create_fault_diagnoser
    from industrytslib.core.rl import trainers
    from industrytslib.models.gen_models import build_generative_model
    from industrytslib.models.gen_models.Diffusion.models import DIFFUSION_MODEL_REGISTRY
    from industrytslib.models.gen_models.GAN.registry import GAN_MODEL_REGISTRY
    from industrytslib.models.optmodels.opt_algorithms import AlgorithmRegistry

    dispatch["generative"] = {"gan": sorted(GAN_MODEL_REGISTRY), "diffusion": sorted(DIFFUSION_MODEL_REGISTRY)}
    dispatch["diagnosers"] = {str(k): v.__name__ for k, v in FAULT_DIAGNOSIS_CLASS_MAP.items()}
    dispatch["solvers"] = sorted(AlgorithmRegistry.list_algorithms())
    for desc in descriptors:
        item = observed[desc.id]
        name = desc.name
        if desc.domain == "time_series":
            inspect_time_series(desc, item, dispatch)
        elif desc.domain == "optimization":
            n_obj = 1 if name in {"DE", "GA", "PSO"} else 3
            item.update(evidence="AlgorithmRegistry.get", n_obj=n_obj, n_var=5)
            algorithm = construct(item, AlgorithmRegistry.get, name, n_obj=n_obj, n_var=5)
            if algorithm is not None and item["product"].upper() != name.replace("/", ""):
                item["differences"] = ["factory_substitution"]
        elif desc.domain == "generative":
            registry = GAN_MODEL_REGISTRY if desc.category == "gan" else DIFFUSION_MODEL_REGISTRY
            if name not in registry:
                item["differences"] = ["family_factory_missing"]
            else:
                item["symbol"] = registry[name].__name__
            kwargs = {}
            if desc.category == "diffusion":
                kwargs = {"num_timesteps": 4}
                if name != "timeldm":
                    kwargs["sample_shape"] = (8, 2)
            elif name == "rgan":
                kwargs["generator"] = {"latent_dim": 4, "feature_dim": 2}
            construct(item, build_generative_model, desc.category, name, **kwargs)
        elif desc.domain == "fault_diagnosis":
            item["symbol"] = dispatch["diagnosers"][name]
            # 残差窗口包含目标端点：96 步预测历史加 1 步目标。
            config = FaultDiagnosisConfig(project_name="catalog", diagnoser_type=name, feature_columns=["x"],
                                          window_size=97 if name == "prediction_residual" else 64)
            construct(item, create_fault_diagnoser, name, config)
        elif desc.domain == "reinforcement_learning":
            trainer = getattr(trainers, desc.source.split(".")[-1])
            item["symbol"] = trainer.__name__
            # 上游按项目键缓存日志器；强化学习与 MLTrainer 的日志配置不同。
            construct(item, trainer, trainers.RLConfig(project_name="rl_" + name, algo=name.lower()))


def inspect_script(path, line, symbol):
    # 只读核实脚本中定义/调用所在行；既不导入脚本，也不把静态调用点记为已分派。
    if not path.is_file():
        return {"status": "source_unavailable", "evidence": "inventory_only", "differences": ["source_unavailable"]}
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    for node in ast.walk(tree):
        if getattr(node, "lineno", None) != line:
            continue
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == symbol:
            return {"status": "not_attempted", "evidence": "script_definition", "differences": ["script_not_executed"]}
        if isinstance(node, ast.Call) and symbol in (getattr(node.func, "id", None), getattr(node.func, "attr", None)):
            return {"status": "not_attempted", "evidence": "script_call", "differences": ["script_not_executed"]}
    return {"status": "source_mismatch", "evidence": "script_anchor", "differences": ["source_mismatch"]}


def enumerate_direct(rows, observed, dispatch):
    """先枚举实际分派表；独立类和策略名不能替代消失的工厂键。"""
    for name, symbol in dispatch["samplers"].items():
        observed["direct:sampler:" + name] = {
            "evidence": "SAMPLER_REGISTRY", "symbol": symbol, "status": "resolved",
        }
    for name in dispatch["search"]:
        observed["direct:search:" + name] = {"evidence": "PYMOO_SEARCH_ALGORITHMS", "status": "resolved"}
    for row in rows:
        key = row["规范ID"]
        if row["范围"] != "直达" or key in observed:
            continue
        _, group, name = key.split(":")
        if ((group == "sampler" and name != "pfg_ddpm")
                or (group == "search" and name not in {
                    "keep_last", "rule_smoothing", "pg_moead_iepsilon", "sp_nsga2", "sp_rt_nsga2",
                })):
            observed[key] = {"status": "unregistered", "evidence": "dispatch",
                             "differences": ["missing_from_dispatch"]}


def inspect_direct(rows, observed, dispatch, root):
    from industrytslib.core.decision_agents.decision_agents_seq.world_model import search
    from industrytslib.core.decision_agents.decision_agents_seq.world_model.configuration import WorldModelConfigurationMixin
    from industrytslib.models.gen_models.Diffusion.core.samplers import SAMPLER_REGISTRY, build_sampler

    dispatch["samplers"] = {name: cls.__name__ for name, cls in SAMPLER_REGISTRY.items()}
    dispatch["search"] = sorted(search.PYMOO_SEARCH_ALGORITHMS)
    enumerate_direct(rows, observed, dispatch)
    config = WorldModelConfigurationMixin()
    search_labels = {"keep_last": "apc_nominal_keep_last", "rule_smoothing": "rule_based_smoothing", "ctaea": "c_taea"}
    for row in rows:
        if row["范围"] != "直达":
            continue
        key, symbol = row["规范ID"], row["实现符号"]
        _, group, name = key.split(":")
        filename, line = row["实现或工厂位置"].rsplit(":", 1)
        if filename.startswith("examples/"):
            observed[key] = inspect_script(root / filename, int(line), symbol)
            continue
        item = observed.setdefault(key, {"evidence": "callable", "status": "resolved"})
        if item["status"] == "unregistered":
            continue
        if group == "search":
            label = search_labels.get(name, name)
            profile, = config._resolve_paper_profiles({"comparison_modes": [label]})
            item.update(evidence="comparison_modes", selector=label, resolved=profile.algorithm)
            if name != profile.algorithm:
                item["differences"] = ["dispatch_mismatch"]
            if name in search.PYMOO_SEARCH_ALGORITHMS:
                construct(item, search.build_pymoo_algorithm, algorithm_name=name, population=4,
                          ref_dirs=[[1, 0], [0.75, 0.25], [0.25, 0.75], [0, 1]])
                expected = "ConstrainedMOEAD" if name == "c_moead" else symbol
                if item.get("product", expected) != expected:
                    item.setdefault("differences", []).append("factory_substitution")
            continue
        if group == "sampler" and name in SAMPLER_REGISTRY:
            construct(item, build_sampler, name)
            if item.get("product", symbol) != symbol:
                item.setdefault("differences", []).append("factory_substitution")
            continue
        module_name = filename.removeprefix("src/").removesuffix(".py").replace("/", ".")
        try:
            module = importlib.import_module(module_name)
            if key in {"direct:world:attainability", "direct:world:candidate_rollout"}:
                module = module.WorldModelSequenceDecision
            elif key == "direct:world:counterfactual":
                module = module.WorldModelReplayMixin
            target = getattr(module, symbol)
            if not callable(target):
                raise TypeError("目标不可调用")
        except Exception as exc:
            record_failure(item, "resolution", exc)
            item.update(status="resolution_failed", differences=["resolution_failed"])
        else:
            item["symbol"] = target.__name__
            item["routes"] = [f"{kind}:{route}" for kind in ("trainers", "decisions")
                              for route, cls in dispatch[kind].items() if cls == target.__name__]


def profiles(available):
    # 联合条件只关闭一个模块，避免误伤其他模块对 statsmodels 的正常调用。
    enabled = {gate: deps[-1] for gate, deps in GATES.items() if set(deps) <= available}
    yield "installed", []
    yield "minimal", list(enabled.values())
    if len(enabled) > 1:
        for gate in enabled:
            yield gate, [package for other, package in enabled.items() if other != gate]


def run_child(name, masked, rows):
    with tempfile.TemporaryDirectory() as sandbox:
        env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "PATH", "PYTHONPATH") if key in os.environ}
        for key in ("USERPROFILE", "HOME", "TEMP", "TMP", "TMPDIR", "APPDATA", "LOCALAPPDATA",
                    "XDG_CACHE_HOME", "MPLCONFIGDIR", "TORCH_HOME", "HF_HOME", "NUMBA_CACHE_DIR"):
            env[key] = sandbox
        env.update(CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
                   PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHON_DOTENV_DISABLED="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MPLBACKEND="Agg", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        # 日志与警告可能带路径。父进程只读取明确选择的 JSON 字段。
        child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child"],
                               cwd=sandbox, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               input=json.dumps([name, masked, rows]).encode(), timeout=180)
        if child.returncode:
            raise RuntimeError(f"目录子进程异常终止：{child.returncode}")
        result = json.loads((Path(sandbox) / "result.json").read_text(encoding="utf-8"))
        if "fatal" in result:
            raise RuntimeError(f"目录采集失败：{result['fatal']}")
        return result


def worker():
    name, masked, rows = json.load(sys.stdin)
    for package in masked:
        sys.modules[package] = None
    switches = {gate: all(importlib.util.find_spec(dep) is not None for dep in deps)
                for gate, deps in GATES.items()}
    root = Path(importlib.util.find_spec("industrytslib").origin).resolve().parents[2]
    with (root / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    if version != "4.0.1":
        raise ValueError("基线版本不匹配")

    from industrytslib.experiments.algorithm_catalog import build_algorithm_catalog
    import torch

    torch.manual_seed(2025)
    catalog = build_algorithm_catalog(package_version=version)
    observed = {}
    for descriptor in catalog.algorithms:
        if descriptor.id in observed:
            raise ValueError("目录返回重复 ID")
        observed[descriptor.id] = {"evidence": "build_algorithm_catalog", "aliases": descriptor.aliases}
    dispatch = inspect_dispatch(observed)
    inspect_catalog(catalog.algorithms, observed, dispatch)
    inspect_direct(rows, observed, dispatch, root)
    profile = compare(rows, observed, switches)
    profile.update(name=name, masked=masked, switches=switches, dispatch=dispatch,
                   absent=[dep for deps in GATES.values() for dep in deps
                           if dep not in masked and importlib.util.find_spec(dep) is None])
    if name == "installed":
        profile["negative_controls"] = negative_controls()
    return profile


def collect(rows):
    available = {dep for deps in GATES.values() for dep in deps if importlib.util.find_spec(dep) is not None}
    results = [run_child(name, masked, rows) for name, masked in profiles(available)]
    controls = results[0].pop("negative_controls")
    controls["unregistered"] = next(item for item in results[1]["items"]
                                    if item["id"] == "time_series:forecasting:STL_VMD_Informer_LSTM")
    if controls["unregistered"]["registration"] != "unregistered":
        raise ValueError("关闭依赖门后入口仍注册")
    return {"version": "4.0.1", "counts": scope_counts(rows), "negative_controls": controls, "profiles": results}


def read_inventory(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    for row in rows:
        key = row["规范ID"]
        if key in seen or not re.fullmatch(r"[\w-]+:[\w-]+:(?:[\w-]+|MOEA/D)", key):
            raise ValueError("重复或非法规范 ID")
        if row["上游显式注册条件"] and row["上游显式注册条件"] not in GATES:
            raise ValueError("未知注册条件")
        if row["范围"] == "直达" and not re.fullmatch(
                r"(?:src/industrytslib|examples/scripts)/(?:[\w-]+/)*[\w-]+\.py:\d+", row["实现或工厂位置"]):
            raise ValueError("非法直达入口")
        seen.add(key)
    if scope_counts(rows) != SCOPES:
        raise ValueError("清单范围或分母改变")
    return rows


def scope_counts(rows):
    return dict(Counter(row["范围"] for row in rows))


def compare(rows, observed, switches):
    """按完整 ID 比对，直达和扩展不计入统一目录的实际注册数。"""
    items = []
    remaining = set(observed)
    for row in rows:
        key, scope = row["规范ID"], row["范围"]
        remaining.discard(key)
        gate = row["上游显式注册条件"]
        observed_item = observed.get(key)
        item = {"id": key, "scope": scope, "registration": "not_applicable",
                "construction": "not_attempted", "execution": "not_attempted"}
        differences = []
        if observed_item is None:
            if scope == "目录":
                item.update(registration="unregistered", status="unregistered", evidence="build_algorithm_catalog")
                if row["别名"]:
                    item["expected_alias"] = row["别名"]
                differences.append("registration_gate_closed" if switches.get(gate) is False else "missing_from_catalog")
            elif scope == "扩展":
                item.update(status="unregistered", registration="unregistered", evidence="estimator_dispatch")
                differences.append("missing_from_dispatch")
            else:
                item.update(status="not_attempted", evidence="inventory_only")
                differences.append("no_runtime_evidence")
        else:
            if scope == "目录":
                item["registration"] = "registered"
            elif scope == "扩展":
                item["registration"] = "extension"
            item.update(observed_item)
            differences.extend(observed_item.get("differences", []))
            if gate and switches.get(gate) is False:
                differences.append("registered_despite_gate")
            if sorted(item.get("aliases", [])) != ([row["别名"]] if row["别名"] else []):
                differences.append("alias_mismatch")
                item["expected_aliases"] = [row["别名"]] if row["别名"] else []
            if "symbol" in item and item["symbol"] != row["实现符号"].split(".")[-1]:
                differences.append("implementation_mismatch")
            if "future_cv" in item and item["future_cv"] != (row["FutureCV五输入"] == "是"):
                differences.append("future_cv_mismatch")
            for stage in ("construction", "execution"):
                if item[stage] != "not_attempted":
                    item["status"] = item[stage]
                if item[stage].endswith("_failed"):
                    differences.append(item[stage])
            item.setdefault("status", item["registration"])
        if gate:
            item["gate"] = gate
        if differences:
            item["owner"] = "基线维护者" if scope != "直达" else "对应直达入口票负责人"
        item["differences"] = differences
        items.append(item)
    extra = [{"id": key, **observed[key], "differences": ["runtime_only"], "owner": "基线维护者"}
             for key in sorted(remaining)]
    return {"items": items, "runtime_only": extra, "counts": {
        "registered": sum(not key.startswith(("direct:", "MLTrainer:", "comparison:")) for key in observed),
        "scopes": {scope: dict(Counter(i["status"] for i in items if i["scope"] == scope)) for scope in SCOPES},
        "status": dict(Counter(item["status"] for item in items)),
        "differences": dict(Counter(d for item in items + extra for d in item["differences"])),
    }}


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        try:
            report = worker()
        except Exception as exc:
            failure = {}
            record_failure(failure, "probe", exc)
            frame = exc.__traceback__
            while frame and frame.tb_frame.f_code.co_filename == __file__:
                failure["stage"] = frame.tb_frame.f_code.co_name
                failure["line"] = frame.tb_lineno
                frame = frame.tb_next
            report = {"fatal": failure}
        output = Path("result.json")
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--inventory", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        report = collect(read_inventory(args.inventory))
        output = args.output
    output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                      encoding="utf-8", newline="\n")
