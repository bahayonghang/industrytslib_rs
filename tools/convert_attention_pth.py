"""离线转换 4.0.1-cpu-2 登记的 15 份合成注意力模型 .pth 权重为 safetensors。

仅在加载前校验 SHA-256 白名单，拒绝任何未登记或篡改文件；产物不含本机路径或用户名。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_allowlist(rules_path: Path) -> dict[str, dict[str, str]]:
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    cases = data["tickets"]["19"]["references"]["synthetic"]["cases"]
    allowlist: dict[str, dict[str, str]] = {}
    for model_id, branches in cases.items():
        for branch, entry in branches.items():
            obj = entry.get("object")
            if obj is None:
                continue
            ref = obj["reference"]
            if not ref.startswith("controlled:") or not ref.endswith(".pth"):
                raise ValueError(f"非法权重引用：{ref}")
            filename = ref.removeprefix("controlled:")
            allowlist[filename] = {
                "id": model_id,
                "branch": branch,
                "task": entry["task"],
                "sha256": obj["sha256"],
                "reference": ref,
            }
    if len(allowlist) != 15:
        raise ValueError(f"期望 15 份登记的合成 .pth，实际 {len(allowlist)}")
    return allowlist


def convert_one(src: Path, dst_dir: Path, spec: dict[str, str]) -> dict[str, object]:
    if src.is_symlink() or not src.is_file():
        raise ValueError(f"输入权重必须是普通文件：{src.name}")
    actual_sha = _sha256_file(src)
    if actual_sha != spec["sha256"]:
        raise ValueError(
            f"权重 SHA-256 不匹配：{src.name}（期望 {spec['sha256']}，实际 {actual_sha}）"
        )

    import torch
    from safetensors.torch import save_file

    raw_state = torch.load(src, map_location="cpu", weights_only=True)
    if not isinstance(raw_state, dict) or not raw_state:
        raise ValueError(f"权重文件不是非空字典：{src.name}")

    tensors: dict[str, torch.Tensor] = {}
    tensor_meta: dict[str, dict[str, object]] = {}
    for key in sorted(raw_state):
        value = raw_state[key]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"非张量条目：{key}")
        if value.device.type != "cpu":
            raise ValueError(f"仅支持 CPU 张量：{key}")
        if value.dtype == torch.float32:
            if not torch.isfinite(value).all():
                raise ValueError(f"浮点张量包含非有限值：{key}")
            tensor = value.detach().contiguous()
        elif value.dtype == torch.int64 and value.ndim == 0 and key.endswith(".num_batches_tracked"):
            tensor = value.detach().contiguous()
        else:
            raise ValueError(f"不支持的张量类型或形状：{key} ({value.dtype}, {list(value.shape)})")
        tensors[key] = tensor
        tensor_meta[key] = {"dtype": str(tensor.dtype).removeprefix("torch."), "shape": list(tensor.shape)}

    stem = src.stem
    out_path = dst_dir / f"{stem}.safetensors"
    dst_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path))
    out_sha = _sha256_file(out_path)
    return {
        "file": out_path.name,
        "id": spec["id"],
        "branch": spec["branch"],
        "task": spec["task"],
        "source_reference": spec["reference"],
        "source_sha256": actual_sha,
        "safetensors_sha256": out_sha,
        "tensor_count": len(tensors),
        "tensors": tensor_meta,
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
            raise FileNotFoundError(f"缺少登记的合成权重：{filename}")
        receipts.append(convert_one(src, args.output_dir, allowlist[filename]))

    manifest = {
        "schema_version": 1,
        "rule_version": "4.0.1-cpu-2",
        "ticket": 19,
        "converted_count": len(receipts),
        "files": receipts,
    }
    manifest_path = args.output_dir / "attention-conversion.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"已转换 {len(receipts)} 份合成 .pth -> {manifest_path.name}")


if __name__ == "__main__":
    main()
