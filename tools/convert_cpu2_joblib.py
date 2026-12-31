"""离线转换 4.0.1-cpu-2 登记的 13 份合成 joblib 对象（#34 九份、#35 四份）为 JSON 载荷。

仅在反序列化前校验 SHA-256 白名单，拒绝任何未登记或篡改文件。
direct:external:pls 仅作当次拟合管道转换，不作为历史模型包。产物不含本机路径或用户名。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_allowlist(rules_path: Path) -> dict[str, dict[str, str]]:
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    allowlist: dict[str, dict[str, str]] = {}
    for ticket in ("34", "35"):
        cases = data["tickets"][ticket]["references"]["synthetic"]["cases"]
        for model_id, branches in cases.items():
            for branch, entry in branches.items():
                obj = entry.get("object")
                if obj is None:
                    continue
                ref = obj["reference"]
                if not ref.startswith("controlled:") or not ref.endswith(".joblib"):
                    raise ValueError(f"非法 joblib 引用：{ref}")
                filename = ref.removeprefix("controlled:")
                allowlist[filename] = {
                    "ticket": ticket,
                    "id": model_id,
                    "branch": branch,
                    "task": entry["task"],
                    "purpose": obj["purpose"],
                    "sha256": obj["sha256"],
                    "reference": ref,
                }
    if len(allowlist) != 13:
        raise ValueError(f"期望 13 份登记的合成 joblib，实际 {len(allowlist)}")
    return allowlist


def _extract_classic_tree(estimator: Any) -> dict[str, Any]:
    tree = estimator.tree_
    values = tree.value[:, :, 0]
    node_values = values[:, 0] if tree.n_outputs == 1 else values
    return {
        "nodes": [
            {
                "feature": int(tree.feature[i]),
                "left": int(tree.children_left[i]),
                "right": int(tree.children_right[i]),
                "count": int(tree.n_node_samples[i]),
                "missing_left": bool(tree.missing_go_to_left[i]),
                "missing_only": bool(tree.threshold[i] == float("inf")),
            }
            for i in range(tree.node_count)
        ],
        "thresholds": [
            None if int(tree.children_left[i]) == -1 or tree.threshold[i] == float("inf")
            else float(tree.threshold[i])
            for i in range(tree.node_count)
        ],
        "values": node_values.tolist(),
        "node_weights": tree.weighted_n_node_samples.tolist(),
    }


def _extract_regression(model_id: str, obj: Any) -> dict[str, Any]:
    import numpy as np

    name = model_id.split(":")[-1]
    if name == "pls":
        model = obj.named_steps["model"]
        return {
            "kind": "pls_fitted_pipeline",
            "medians": obj.named_steps["imputer"].statistics_.tolist(),
            "x_mean": model._x_mean.tolist(),
            "x_std": model._x_std.tolist(),
            "y_mean": model._y_mean.tolist(),
            "y_std": model._y_std.tolist(),
            "components": int(model.n_components),
            "coefficients": model.coef_.tolist(),
            "intercept": model.intercept_.tolist(),
        }
    if name == "LinearRegression":
        return {
            "kind": "linear_regression",
            "coefficients": obj.coef_.tolist(),
            "intercept": np.asarray(obj.intercept_).tolist(),
            "rank": int(obj.rank_),
            "singular": obj.singular_.tolist(),
        }
    if name in ("Lasso", "ElasticNet"):
        return {
            "kind": name.lower(),
            "alpha": float(obj.alpha_),
            "l1_ratio": float(getattr(obj, "l1_ratio_", 1.0)),
            "coefficients": obj.coef_.tolist(),
            "intercept": np.asarray(obj.intercept_).tolist(),
        }
    if name == "KNeighbors":
        return {
            "kind": "kneighbors",
            "n_neighbors": int(obj.n_neighbors),
            "weights": str(obj.weights),
            "p": float(obj.p),
            "metric": str(obj.metric),
            "fit_x": obj._fit_X.tolist(),
            "fit_y": obj._y.tolist(),
        }
    if name == "SVR":
        return {
            "kind": "svr",
            "gamma": float(obj._gamma),
            "epsilon": float(obj.epsilon),
            "c": float(obj.C),
            "support": obj.support_.tolist(),
            "support_vectors": obj.support_vectors_.tolist(),
            "dual_coefficients": obj.dual_coef_.tolist(),
            "intercept": obj.intercept_.tolist(),
        }
    raise ValueError(f"未登记的回归模型：{model_id}")


def _extract_ensemble(model_id: str, obj: Any) -> dict[str, Any]:
    import numpy as np

    name = model_id.split(":")[-1]
    if name in ("ExtraTrees", "RandomForest"):
        return {
            "kind": name.lower(),
            "effective_rounds": len(obj.estimators_),
            "trees": [_extract_classic_tree(est) for est in obj.estimators_],
        }
    if name == "GradientBoosting":
        return {
            "kind": "gradient_boosting",
            "initial": float(obj.init_.constant_.item()),
            "learning_rate": float(obj.learning_rate),
            "effective_rounds": int(obj.n_estimators_),
            "trees": [_extract_classic_tree(est) for (est,) in obj.estimators_],
        }
    if name == "HistGradientBoosting":
        mapper = obj._bin_mapper
        trees = []
        for (predictor,) in obj._predictors:
            raw = predictor.nodes
            nodes = []
            for r in raw:
                node: dict[str, Any] = {
                    "feature": -2 if r["is_leaf"] else int(r["feature_idx"]),
                    "left": -1 if r["is_leaf"] else int(r["left"]),
                    "right": -1 if r["is_leaf"] else int(r["right"]),
                    "count": int(r["count"]),
                    "missing_left": bool(r["missing_go_to_left"]),
                    "missing_only": bool(r["num_threshold"] == float("inf")),
                    "bin_threshold": int(r["bin_threshold"]),
                    "value": float(r["value"]),
                    "num_threshold": None if r["is_leaf"] or r["num_threshold"] == float("inf")
                    else float(r["num_threshold"]),
                }
                if r["is_categorical"]:
                    node["bitset_idx"] = int(r["bitset_idx"])
                nodes.append(node)
            trees.append({
                "nodes": nodes,
                "raw_left_cat_bitsets": predictor.raw_left_cat_bitsets.tolist()
                if obj.is_categorical_ is not None else [],
            })
        payload: dict[str, Any] = {
            "kind": "hist_gradient_boosting",
            "initial": float(obj._baseline_prediction.item()),
            "learning_rate": float(obj.learning_rate),
            "effective_rounds": int(obj.n_iter_),
            "missing_bin": int(mapper.missing_values_bin_idx_),
            "bin_thresholds": [v.tolist() for v in mapper.bin_thresholds_],
            "trees": trees,
        }
        if obj.is_categorical_ is not None:
            levels = obj._preprocessor.named_transformers_["encoder"].categories_
            payload["categories"] = [v[~np.isnan(v)].tolist() for v in levels]
        return payload
    raise ValueError(f"未登记的集成模型：{model_id}")


def convert_one(src: Path, dst_dir: Path, spec: dict[str, str]) -> dict[str, Any]:
    if src.is_symlink() or not src.is_file():
        raise ValueError(f"输入 joblib 必须是普通文件：{src.name}")
    actual_sha = _sha256_file(src)
    if actual_sha != spec["sha256"]:
        raise ValueError(
            f"joblib SHA-256 不匹配：{src.name}（期望 {spec['sha256']}，实际 {actual_sha}）"
        )
    import joblib

    obj = joblib.load(src)
    payload = (
        _extract_regression(spec["id"], obj)
        if spec["ticket"] == "34"
        else _extract_ensemble(spec["id"], obj)
    )
    out_path = dst_dir / f"{src.stem}.json"
    dst_dir.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    out_path.write_text(encoded + "\n", encoding="utf-8", newline="\n")
    out_sha = _sha256_file(out_path)
    return {
        "file": out_path.name,
        "ticket": int(spec["ticket"]),
        "id": spec["id"],
        "branch": spec["branch"],
        "task": spec["task"],
        "purpose": spec["purpose"],
        "source_reference": spec["reference"],
        "source_sha256": actual_sha,
        "payload_sha256": out_sha,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", type=Path, default=Path("evidence/rules/4.0.1-cpu-2.json"))
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    allowlist = load_allowlist(args.rules)
    receipts = []
    for filename in sorted(allowlist):
        src = args.input_dir / filename
        if not src.exists():
            raise FileNotFoundError(f"缺少登记的合成 joblib：{filename}")
        receipts.append(convert_one(src, args.output_dir, allowlist[filename]))

    manifest = {
        "schema_version": 1,
        "rule_version": "4.0.1-cpu-2",
        "tickets": [34, 35],
        "converted_count": len(receipts),
        "files": receipts,
    }
    manifest_path = args.output_dir / "joblib-conversion.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"已转换 {len(receipts)} 份合成 joblib -> {manifest_path.name}")


if __name__ == "__main__":
    main()
