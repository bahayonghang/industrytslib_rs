"""离线转换 4.0.1-cpu-4 登记的 6 份合成模型 .pth 权重为 safetensors。

仅在加载前校验 SHA-256 白名单，拒绝任何未登记、符号链接或篡改文件；产物不含本机路径或用户名。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

_GRAPH_ALIAS_RE = re.compile(r"^nets\.\d+\._graph_constructor\.")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_allowlist(rules_path: Path) -> dict[str, dict[str, object]]:
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    allowlist: dict[str, dict[str, object]] = {}
    cases = data["tickets"]["23"]["references"]["synthetic"]["cases"]
    for model_id, branches in cases.items():
        for branch, entry in branches.items():
            obj = entry.get("object")
            if obj is None:
                continue
            ref = obj["reference"]
            if not ref.startswith("controlled:") or not ref.endswith(".pth"):
                raise ValueError(f"非法权重引用：{ref}")
            filename = ref.removeprefix("controlled:")
            if not filename or "/" in filename or "\\" in filename or ".." in filename or Path(filename).name != filename:
                raise ValueError(f"非法权重文件名：{filename}")
            if filename in allowlist:
                raise ValueError(f"重复登记的权重文件：{filename}")
            allowlist[filename] = {
                "ticket": 23,
                "id": model_id,
                "branch": branch,
                "task": entry["task"],
                "purpose": obj.get("purpose", "weights"),
                "sha256": obj["sha256"],
                "reference": ref,
            }
    if len(allowlist) != 6:
        raise ValueError(f"期望 6 份登记的合成 .pth，实际 {len(allowlist)}")
    return allowlist


def _canonical_alias(key: str) -> str:
    if _GRAPH_ALIAS_RE.match(key):
        return _GRAPH_ALIAS_RE.sub("_graph_constructor.", key, count=1)
    if key.startswith("moe_block.moe."):
        return key.removeprefix("moe_block.")
    return key


def convert_one(src: Path, dst_dir: Path, spec: dict[str, object]) -> dict[str, object]:
    if src.is_symlink() or not src.is_file():
        raise ValueError(f"输入权重必须是普通文件：{src.name}")
    actual_sha = _sha256_file(src)
    expected_sha = str(spec["sha256"])
    if actual_sha != expected_sha:
        raise ValueError(
            f"权重 SHA-256 不匹配：{src.name}（期望 {expected_sha}，实际 {actual_sha}）"
        )

    import torch
    from safetensors.torch import save_file

    raw_state = torch.load(src, map_location="cpu", weights_only=True)
    if not isinstance(raw_state, dict) or not raw_state:
        raise ValueError(f"权重文件不是非空字典：{src.name}")

    tensors: dict[str, torch.Tensor] = {}
    tensor_meta: dict[str, dict[str, object]] = {}
    aliases_removed: list[str] = []
    complex_split: list[str] = []
    # WaveForM/WaveMOE 族的 nets.{i}._graph_constructor.* 与 moe_block.moe.* 是共享内存别名；
    # 先校验逐位一致再去除重复键，避免 safetensors 拒绝共享存储。
    canonical_state: dict[str, torch.Tensor] = {}
    for key in sorted(raw_state):
        value = raw_state[key]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"非张量条目：{key}")
        if value.device.type != "cpu":
            raise ValueError(f"仅支持 CPU 张量：{key}")
        canon = _canonical_alias(key)
        if canon != key and canon in raw_state:
            other = raw_state[canon]
            if not (isinstance(other, torch.Tensor) and torch.equal(value, other)):
                raise ValueError(f"共享别名与主干张量不一致：{key} vs {canon}")
            aliases_removed.append(key)
            continue
        canonical_state[key] = value

    for key in sorted(canonical_state):
        value = canonical_state[key]
        if value.dtype == torch.complex64:
            real_part = value.real.detach().contiguous().to(torch.float32)
            imag_part = value.imag.detach().contiguous().to(torch.float32)
            if not torch.isfinite(real_part).all() or not torch.isfinite(imag_part).all():
                raise ValueError(f"复数张量包含非有限值：{key}")
            real_key = f"{key}.real"
            imag_key = f"{key}.imag"
            if real_key in tensors or imag_key in tensors:
                raise ValueError(f"复数拆分键冲突：{key}")
            tensors[real_key] = real_part
            tensors[imag_key] = imag_part
            tensor_meta[real_key] = {"dtype": "float32", "shape": list(real_part.shape)}
            tensor_meta[imag_key] = {"dtype": "float32", "shape": list(imag_part.shape)}
            complex_split.append(key)
            continue
        if value.dtype == torch.float32:
            if not torch.isfinite(value).all():
                raise ValueError(f"浮点张量包含非有限值：{key}")
            tensor = value.detach().contiguous()
        elif value.dtype == torch.int64 and value.ndim == 0 and key.endswith(".num_batches_tracked"):
            tensor = value.detach().contiguous()
        else:
            raise ValueError(f"不支持的张量类型或形状：{key} ({value.dtype}, {list(value.shape)})")
        if key in tensors:
            raise ValueError(f"张量键冲突：{key}")
        tensors[key] = tensor
        tensor_meta[key] = {"dtype": str(tensor.dtype).removeprefix("torch."), "shape": list(tensor.shape)}

    out_path = dst_dir / f"{src.stem}.safetensors"
    dst_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path))
    out_sha = _sha256_file(out_path)
    return {
        "file": out_path.name,
        "ticket": spec["ticket"],
        "id": spec["id"],
        "branch": spec["branch"],
        "task": spec["task"],
        "purpose": spec["purpose"],
        "source_reference": spec["reference"],
        "source_sha256": actual_sha,
        "safetensors_sha256": out_sha,
        "tensor_count": len(tensors),
        "aliases_removed": aliases_removed,
        "complex_split": complex_split,
        "tensors": tensor_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", type=Path, default=Path("evidence/rules/4.0.1-cpu-4.json"))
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
        "rule_version": "4.0.1-cpu-4",
        "tickets": [23],
        "converted_count": len(receipts),
        "files": receipts,
    }
    manifest_path = args.output_dir / "cpu4-conversion.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"已转换 {len(receipts)} 份合成 .pth -> {manifest_path.name}")


if __name__ == "__main__":
    main()
