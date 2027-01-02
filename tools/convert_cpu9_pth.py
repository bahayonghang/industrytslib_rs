"""离线转换 4.0.1-cpu-9（#26）登记的 7 份合成模型 .pth 权重为 safetensors。

仅在导入 torch 前完成整批 7 份目标文件与输出目录的 lexists、全路径符号链接/目录联接、
多余 .pth、单次读入与 SHA-256 白名单预检；
全部 7 份冻结权重经实测均仅含有限连续 CPU float32 张量（无任何 int64 缓冲，无任何共享存储别名），
故采用最窄白名单拒绝任何非 float32 张量与任意共享存储别名；
使用 tempfile + flush + fsync + os.link 排他原子落盘，产物与错误消息不含本机绝对路径或用户名。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import tempfile
from pathlib import Path

_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")

_RULE_VERSION = "4.0.1-cpu-9"
_TICKET_NO = 26

_COND_MAMBA_MOE_ID = "time_series:forecasting:FutureCVCondMambaMoEWorld"
_DIRECT_FUSION_ID = "time_series:forecasting:FutureCVDirectFusionWorldModel"
_INVERTED_ID = "time_series:forecasting:FutureCVInvertedWorldModel"
_MAMBA_CROSS_ATTN_ONLY_ID = "time_series:forecasting:FutureCVMambaCrossAttnOnly"
_PAPER_ALIGNED_ID = "time_series:forecasting:FutureCVPaperAlignedWorldModel"
_PAPER_ALIGNED_CONCAT_ID = "time_series:forecasting:FutureCVPaperAlignedWorldModelConcatFusion"
_PAPER_ALIGNED_ORACLE_ZEROED_ID = "time_series:forecasting:FutureCVPaperAlignedWorldModelOracleZeroed"

_EXPECTED_MODEL_IDS = frozenset(
    {
        _COND_MAMBA_MOE_ID,
        _DIRECT_FUSION_ID,
        _INVERTED_ID,
        _MAMBA_CROSS_ATTN_ONLY_ID,
        _PAPER_ALIGNED_ID,
        _PAPER_ALIGNED_CONCAT_ID,
        _PAPER_ALIGNED_ORACLE_ZEROED_ID,
    }
)


def _check_no_symlink_components(path: Path, *, is_input: bool) -> None:
    label = "输入权重" if is_input else "输出"
    abs_path = Path(os.path.abspath(path))
    cur = abs_path
    while True:
        is_junc = getattr(cur, "is_junction", None)
        if cur.is_symlink() or (callable(is_junc) and is_junc()):
            target = cur.name if cur == abs_path and cur.name else "上级目录"
            raise ValueError(f"{label}路径包含符号链接或目录联接：{target}")
        parent = cur.parent
        if parent == cur:
            break
        cur = parent


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_allowlist(rules_path: Path) -> dict[str, dict[str, object]]:
    _check_no_symlink_components(rules_path, is_input=True)
    if not os.path.lexists(rules_path) or rules_path.is_symlink() or not rules_path.is_file():
        raise ValueError(f"规则表必须是普通文件：{rules_path.name}")
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    if data.get("version") != _RULE_VERSION:
        raise ValueError(f"规则表版本与 {_RULE_VERSION} 不符：{data.get('version')}")
    allowlist: dict[str, dict[str, object]] = {}
    cases = data["tickets"][str(_TICKET_NO)]["references"]["synthetic"]["cases"]
    for model_id, branches in cases.items():
        for branch, entry in branches.items():
            obj = entry.get("object")
            if obj is None:
                continue
            ref = obj.get("reference")
            if not isinstance(ref, str) or not ref.startswith("controlled:") or not ref.endswith(".pth"):
                raise ValueError(f"非法权重引用：{ref}")
            filename = ref.removeprefix("controlled:")
            if (
                not filename
                or "/" in filename
                or "\\" in filename
                or ".." in filename
                or Path(filename).name != filename
            ):
                raise ValueError(f"非法权重文件名：{filename}")
            expected_sha = obj.get("sha256")
            if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha):
                raise ValueError(f"非法权重摘要：{filename}")
            if filename in allowlist:
                raise ValueError(f"重复登记的权重文件：{filename}")
            allowlist[filename] = {
                "ticket": _TICKET_NO,
                "id": model_id,
                "branch": branch,
                "task": entry["task"],
                "purpose": obj.get("purpose", "weights"),
                "sha256": expected_sha,
                "reference": ref,
            }
    if len(allowlist) != len(_EXPECTED_MODEL_IDS):
        raise ValueError(f"期望 {len(_EXPECTED_MODEL_IDS)} 份登记的合成 .pth，实际 {len(allowlist)}")
    actual_ids = {str(entry["id"]) for entry in allowlist.values()}
    if actual_ids != _EXPECTED_MODEL_IDS:
        raise ValueError(f"登记模型集合与 {_RULE_VERSION} 不符：{sorted(actual_ids)}")
    return allowlist


def _write_exclusive(path: Path, data: bytes) -> None:
    if os.path.lexists(path):
        raise ValueError(f"拒绝覆盖已存在的输出文件或链接：{path.name}")
    _check_no_symlink_components(path, is_input=False)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp_path, path)
    except FileExistsError as exc:
        raise ValueError(f"拒绝覆盖已存在的输出文件或链接：{path.name}") from exc
    finally:
        if tmp_path is not None and os.path.lexists(tmp_path):
            tmp_path.unlink()


def _storage_span(tensor) -> tuple[int, int, int]:
    elem_size = int(tensor.element_size())
    start_byte = int(tensor.storage_offset()) * elem_size
    end_byte = start_byte + int(tensor.numel()) * elem_size
    ptr = int(tensor.untyped_storage().data_ptr())
    return ptr, start_byte, end_byte


def _read_and_verify_one(src: Path, spec: dict[str, object]) -> tuple[bytes, str]:
    _check_no_symlink_components(src, is_input=True)
    if not os.path.lexists(src) or src.is_symlink() or not src.is_file():
        raise ValueError(f"输入权重必须是普通文件：{src.name}")
    model_id = str(spec.get("id", ""))
    if model_id not in _EXPECTED_MODEL_IDS:
        raise ValueError(f"未登记的模型 ID：{model_id}")
    raw = src.read_bytes()
    actual_sha = _sha256_bytes(raw)
    expected_sha = str(spec.get("sha256", ""))
    if not _SHA256_RE.fullmatch(expected_sha) or actual_sha != expected_sha:
        raise ValueError(
            f"权重 SHA-256 不匹配：{src.name}（期望 {expected_sha}，实际 {actual_sha}）"
        )
    return raw, actual_sha


def _encode_verified_one(
    src: Path,
    raw: bytes,
    actual_sha: str,
    spec: dict[str, object],
) -> tuple[str, bytes, dict[str, object]]:
    import torch
    from safetensors.torch import save as safetensors_save

    raw_state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not isinstance(raw_state, dict) or not raw_state:
        raise ValueError(f"权重文件不是非空字典：{src.name}")
    if any(not isinstance(k, str) for k in raw_state):
        raise ValueError(f"权重字典包含非字符串键：{src.name}")
    if any(not k for k in raw_state):
        raise ValueError(f"权重字典包含空键：{src.name}")

    tensors: dict[str, torch.Tensor] = {}
    tensor_meta: dict[str, dict[str, object]] = {}
    storage_ranges: dict[int, list[tuple[int, int, str]]] = {}

    for key in sorted(raw_state):
        value = raw_state[key]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"非张量条目：{key}")
        if value.device.type != "cpu":
            raise ValueError(f"仅支持 CPU 张量：{key}")
        if value.layout != torch.strided or value.is_conj() or value.is_neg():
            raise ValueError(f"不支持的张量布局或视图标志：{key}")
        if not value.is_contiguous():
            raise ValueError(f"不支持非连续张量视图：{key}")
        if value.dtype != torch.float32:
            raise ValueError(
                f"不支持的张量类型或形状：{key} ({value.dtype}, {list(value.shape)})"
            )
        if not torch.isfinite(value).all():
            raise ValueError(f"浮点张量包含非有限值：{key}")

        ptr, start_byte, end_byte = _storage_span(value)
        prior = storage_ranges.setdefault(ptr, [])
        for prev_start, prev_end, prev_key in prior:
            if (start_byte < prev_end and prev_start < end_byte) or (
                start_byte == prev_start and end_byte == prev_end
            ):
                raise ValueError(f"检测到未预期的共享存储别名：{key} vs {prev_key}")
        prior.append((start_byte, end_byte, key))

        tensor = value.detach().contiguous()
        if key in tensors:
            raise ValueError(f"张量键冲突：{key}")
        tensors[key] = tensor
        tensor_meta[key] = {"dtype": "float32", "shape": list(tensor.shape)}

    out_name = f"{src.stem}.safetensors"
    encoded = safetensors_save(tensors)
    out_sha = _sha256_bytes(encoded)
    receipt = {
        "file": out_name,
        "ticket": spec["ticket"],
        "id": spec["id"],
        "branch": spec["branch"],
        "task": spec["task"],
        "purpose": spec["purpose"],
        "source_reference": spec["reference"],
        "source_sha256": actual_sha,
        "safetensors_sha256": out_sha,
        "tensor_count": len(tensors),
        "skipped_aliases": 0,
        "tensors": tensor_meta,
    }
    return out_name, encoded, receipt


def convert_one(src: Path, dst_dir: Path, spec: dict[str, object]) -> dict[str, object]:
    raw, actual_sha = _read_and_verify_one(src, spec)
    _check_no_symlink_components(dst_dir, is_input=False)
    if os.path.lexists(dst_dir) and not dst_dir.is_dir():
        raise ValueError(f"输出路径不是目录：{dst_dir.name}")
    target = dst_dir / f"{src.stem}.safetensors"
    if os.path.lexists(target):
        raise ValueError(f"拒绝覆盖已存在的输出文件或链接：{target.name}")
    out_name, encoded, receipt = _encode_verified_one(src, raw, actual_sha, spec)
    _check_no_symlink_components(dst_dir, is_input=False)
    dst_dir.mkdir(parents=True, exist_ok=True)
    _write_exclusive(dst_dir / out_name, encoded)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", type=Path, default=Path("evidence/rules/4.0.1-cpu-9.json"))
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    _check_no_symlink_components(args.rules, is_input=True)
    _check_no_symlink_components(args.input_dir, is_input=True)
    _check_no_symlink_components(args.output_dir, is_input=False)
    if os.path.lexists(args.output_dir):
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{args.output_dir.name}")
    if not os.path.lexists(args.input_dir) or not args.input_dir.is_dir():
        raise FileNotFoundError(f"输入目录不存在或不是目录：{args.input_dir.name}")
    allowlist = load_allowlist(args.rules)
    present_pths = {
        p.name for p in args.input_dir.iterdir() if p.name.lower().endswith(".pth")
    }
    extra = sorted(present_pths - set(allowlist))
    if extra:
        raise ValueError(f"输入目录包含未登记的 .pth 文件：{extra}")
    # 第一遍：在导入 torch 前对全部 7 份登记权重完成 lexists、全路径符号链接/目录联接检查、
    # 单次读入与 SHA-256 白名单校验，确保任一文件异常时绝不触发 import torch。
    verified: list[tuple[Path, bytes, str, dict[str, object]]] = []
    for filename in sorted(allowlist):
        src = args.input_dir / filename
        if not os.path.lexists(src):
            raise FileNotFoundError(f"缺少登记的合成权重：{filename}")
        spec = allowlist[filename]
        raw, actual_sha = _read_and_verify_one(src, spec)
        verified.append((src, raw, actual_sha, spec))

    # 第二遍：确认 7/7 全部通过白名单校验后，再统一进入 torch 解析与编码阶段。
    prepared = [
        _encode_verified_one(src, raw, actual_sha, spec)
        for src, raw, actual_sha, spec in verified
    ]

    _check_no_symlink_components(args.output_dir, is_input=False)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    receipts = []
    for out_name, encoded, receipt in prepared:
        _write_exclusive(args.output_dir / out_name, encoded)
        receipts.append(receipt)

    manifest = {
        "schema_version": 1,
        "rule_version": _RULE_VERSION,
        "tickets": [_TICKET_NO],
        "converted_count": len(receipts),
        "files": receipts,
    }
    manifest_path = args.output_dir / "cpu9-conversion.json"
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    _write_exclusive(manifest_path, manifest_bytes)
    print(f"已转换 {len(receipts)} 份合成 .pth -> {manifest_path.name}")


if __name__ == "__main__":
    main()
