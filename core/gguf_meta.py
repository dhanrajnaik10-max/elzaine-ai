"""
Elzaine AI v0.0.4 — Pure-Python GGUF Binary Metadata Reader
=============================================================
Reads GGUF magic header (v2/v3) and extracts architecture hyperparameters
(block_count, head_count_kv, key_length, expert_count, context_length)
in milliseconds without loading model weights into RAM.
"""

import struct
from pathlib import Path
from typing import Any, Dict, Optional

from .compatibility import BYTES_PER_GB, ModelArchSpec

_GGUF_MAGIC = b"GGUF"
_TYPE_UINT8 = 0
_TYPE_INT8 = 1
_TYPE_UINT16 = 2
_TYPE_INT16 = 3
_TYPE_UINT32 = 4
_TYPE_INT32 = 5
_TYPE_FLOAT32 = 6
_TYPE_BOOL = 7
_TYPE_STRING = 8
_TYPE_ARRAY = 9
_TYPE_UINT64 = 10
_TYPE_INT64 = 11
_TYPE_FLOAT64 = 12

_SCALAR_FMT = {
    _TYPE_UINT8: ("<B", 1),
    _TYPE_INT8: ("<b", 1),
    _TYPE_UINT16: ("<H", 2),
    _TYPE_INT16: ("<h", 2),
    _TYPE_UINT32: ("<I", 4),
    _TYPE_INT32: ("<i", 4),
    _TYPE_FLOAT32: ("<f", 4),
    _TYPE_BOOL: ("<?", 1),
    _TYPE_UINT64: ("<Q", 8),
    _TYPE_INT64: ("<q", 8),
    _TYPE_FLOAT64: ("<d", 8),
}


def verify_gguf_magic(file_path: Path, min_bytes: int = 1024 * 1024) -> bool:
    """Fast binary check verifying GGUF magic bytes and minimum file size."""
    try:
        if not file_path.is_file() or file_path.stat().st_size < min_bytes:
            return False
        with file_path.open("rb") as f:
            return f.read(4) == _GGUF_MAGIC
    except OSError:
        return False


def _read_str(f) -> str:
    raw_len = f.read(8)
    if len(raw_len) < 8:
        raise EOFError("Truncated GGUF string length")
    str_len = struct.unpack("<Q", raw_len)[0]
    if str_len > 16 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {str_len}")
    return f.read(str_len).decode("utf-8", errors="replace")


def _skip_value(f, vtype: int) -> Optional[int]:
    if vtype in _SCALAR_FMT:
        _, sz = _SCALAR_FMT[vtype]
        f.seek(sz, 1)
        return None
    if vtype == _TYPE_STRING:
        raw_len = f.read(8)
        str_len = struct.unpack("<Q", raw_len)[0]
        f.seek(str_len, 1)
        return None
    if vtype == _TYPE_ARRAY:
        elem_type = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        if elem_type in _SCALAR_FMT:
            _, sz = _SCALAR_FMT[elem_type]
            f.seek(sz * count, 1)
        else:
            for _ in range(count):
                _skip_value(f, elem_type)
        return int(count)
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def _read_value(f, vtype: int, capture: bool, capture_array_len: bool = False) -> Any:
    if not capture:
        arr_len = _skip_value(f, vtype)
        return arr_len if (capture_array_len and vtype == _TYPE_ARRAY) else None
    if vtype in _SCALAR_FMT:
        fmt, sz = _SCALAR_FMT[vtype]
        raw = f.read(sz)
        if len(raw) < sz:
            raise EOFError("Truncated GGUF scalar")
        return struct.unpack(fmt, raw)[0]
    if vtype == _TYPE_STRING:
        return _read_str(f)
    if vtype == _TYPE_ARRAY:
        arr_len = _skip_value(f, vtype)
        return arr_len if capture_array_len else None
    raise ValueError(f"Unknown GGUF value type: {vtype}")


_WANTED_SUFFIXES = (
    "general.architecture",
    "general.name",
    "general.file_type",
    ".block_count",
    ".context_length",
    ".embedding_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".expert_count",
    ".expert_used_count",
)

_QUANT_GB_PER_B = {
    "F32": 4.00,
    "BF16": 2.00,
    "F16": 2.00,
    "Q8_0": 1.06,
    "Q6_K": 0.82,
    "Q5_K_M": 0.72,
    "Q5_K_S": 0.70,
    "Q5_0": 0.70,
    "Q4_K_M": 0.58,
    "Q4_K_S": 0.56,
    "Q4_0": 0.56,
    "IQ4_XS": 0.53,
    "IQ4_NL": 0.55,
    "Q3_K_L": 0.48,
    "Q3_K_M": 0.44,
    "Q3_K_S": 0.40,
    "IQ3_M": 0.42,
    "IQ3_S": 0.40,
    "IQ3_XS": 0.38,
    "IQ3_XXS": 0.35,
    "Q2_K": 0.36,
    "IQ2_M": 0.32,
    "IQ2_S": 0.30,
    "IQ2_XS": 0.28,
    "IQ2_XXS": 0.25,
}


def read_gguf_metadata(file_path: Path) -> Dict[str, Any]:
    """Parses key architecture metadata (incl. vocab_size) from a GGUF header without loading tensors."""
    meta: Dict[str, Any] = {"valid": False, "path": str(file_path)}
    if not file_path.is_file():
        return meta

    try:
        file_size = file_path.stat().st_size
        meta["size_bytes"] = file_size
        meta["size_gb"] = round(file_size / BYTES_PER_GB, 3)

        with file_path.open("rb") as f:
            magic = f.read(4)
            if magic != _GGUF_MAGIC:
                return meta
            version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
            meta["valid"] = True
            meta["version"] = int(version)
            meta["tensor_count"] = int(tensor_count)
            meta["kv_count"] = int(kv_count)

            # Cap KV scan to protect startup latency on corrupted files
            kv_data: Dict[str, Any] = {}
            for _ in range(min(kv_count, 512)):
                key = _read_str(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                is_vocab = key == "tokenizer.ggml.tokens"
                want = any(key == s or key.endswith(s) for s in _WANTED_SUFFIXES)
                val = _read_value(f, vtype, capture=want, capture_array_len=is_vocab)
                if is_vocab and isinstance(val, int) and val > 0:
                    kv_data["vocab_size"] = val
                elif want and val is not None:
                    kv_data[key] = val

            arch = str(kv_data.get("general.architecture", "llama"))
            meta["architecture"] = arch
            meta["model_name"] = str(kv_data.get("general.name", file_path.stem))
            meta["file_type"] = int(kv_data.get("general.file_type", -1))
            meta["vocab_size"] = int(kv_data.get("vocab_size", 0) or 0)
            meta["num_layers"] = int(kv_data.get(f"{arch}.block_count", 32) or 32)
            meta["native_ctx"] = int(kv_data.get(f"{arch}.context_length", 32768) or 32768)
            emb = int(kv_data.get(f"{arch}.embedding_length", 4096) or 4096)
            heads = int(kv_data.get(f"{arch}.attention.head_count", 32) or 32)
            kv_heads = int(kv_data.get(f"{arch}.attention.head_count_kv", heads) or heads)
            key_len = int(
                kv_data.get(f"{arch}.attention.key_length", emb // max(heads, 1))
                or 128
            )
            meta["num_kv_heads"] = kv_heads
            meta["head_dim"] = key_len
            meta["expert_count"] = int(kv_data.get(f"{arch}.expert_count", 0) or 0)
            meta["active_experts"] = int(kv_data.get(f"{arch}.expert_used_count", 0) or 0)
            meta["is_moe"] = meta["expert_count"] > 1
    except Exception as err:
        meta["error"] = str(err)
    return meta


def read_gguf_tensor_names(file_path: Path, max_tensors: int = 20_000) -> list[str]:
    """Reads tensor names from GGUF header so mixed-precision flags only target real tensors."""
    names: list[str] = []
    if not file_path.is_file():
        return names
    try:
        with file_path.open("rb") as f:
            if f.read(4) != _GGUF_MAGIC:
                return names
            _version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
            if tensor_count > 100_000 or kv_count > 50_000:
                return names
            for _ in range(kv_count):
                _read_str(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                _skip_value(f, vtype)
            for _ in range(min(tensor_count, max_tensors)):
                tname = _read_str(f)
                n_dims = struct.unpack("<I", f.read(4))[0]
                if n_dims > 8:
                    break
                f.seek(8 * n_dims + 12, 1)  # dims + uint32 type + uint64 offset
                names.append(tname)
    except Exception:
        return names
    return names


def count_gguf_parameters(file_path: Path, fallback_param_b: float = 0.0) -> Dict[str, Any]:
    """
    Reads real tensor shapes from the GGUF header (no weights loaded) and sums
    total parameter count. If the header is corrupted/truncated, uses a
    precision-aware bytes-per-param fallback (so F16 7B is not mistaken for 24B).
    """
    out: Dict[str, Any] = {
        "valid": False,
        "total_params": 0,
        "param_b": float(fallback_param_b or 0.0),
        "source": "fallback",
        "uncertain_size": False,
    }
    if not file_path.is_file():
        return out

    size_bytes = file_path.stat().st_size
    try:
        with file_path.open("rb") as f:
            if f.read(4) != _GGUF_MAGIC:
                raise ValueError("Invalid GGUF magic header")
            version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
            if tensor_count > 100_000 or kv_count > 50_000:
                raise ValueError("Header counts out of range")
            for _ in range(kv_count):
                _read_str(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                _skip_value(f, vtype)

            total_params = 0
            for _ in range(tensor_count):
                _read_str(f)  # tensor name
                n_dims = struct.unpack("<I", f.read(4))[0]
                if n_dims > 8:
                    raise ValueError(f"Unreasonable tensor rank: {n_dims}")
                dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)) if n_dims else ()
                f.seek(12, 1)  # uint32 ggml_type + uint64 rel_offset
                if dims:
                    prod = 1
                    for d in dims:
                        prod *= max(1, int(d))
                    total_params += prod

            out["valid"] = True
            out["version"] = int(version)
            out["total_params"] = int(total_params)
            if total_params > 0:
                out["param_b"] = round(total_params / 1e9, 3)
                out["source"] = "gguf_header"
                return out
    except Exception as err:
        out["error"] = str(err)

    # Precision-aware fallback for real corrupted/truncated GGUF files (>100 MB)
    out["uncertain_size"] = True
    detected_q = detect_quant_from_filename(file_path.name, default="")
    if size_bytes >= 100 * 1024 * 1024 and (detected_q or out["param_b"] <= 0):
        bpp = _QUANT_GB_PER_B.get(detected_q, 0.58)
        est_b = (size_bytes / BYTES_PER_GB) / bpp
        out["param_b"] = round(max(0.1, est_b), 2)
        out["detected_quant"] = detected_q or "unknown(assumed_Q4)"
        out["source"] = "filename_precision_fallback" if detected_q else "file_size_estimate"
    elif size_bytes > 0 and out["param_b"] <= 0:
        bpp = _QUANT_GB_PER_B.get(detected_q, 0.58)
        est_b = (size_bytes / BYTES_PER_GB) / bpp
        out["param_b"] = round(max(0.1, est_b), 2)
        out["source"] = "filename_precision_fallback" if detected_q else "file_size_estimate"
    return out


def gguf_to_arch_spec(file_path: Path, fallback_param_b: float = 7.0) -> ModelArchSpec:
    """Builds a ModelArchSpec directly from a local GGUF header."""
    m = read_gguf_metadata(file_path)
    counted = count_gguf_parameters(file_path, fallback_param_b=fallback_param_b)
    real_param_b = float(counted["param_b"]) if counted["param_b"] > 0 else float(fallback_param_b)
    if not m.get("valid"):
        size_gb = round(file_path.stat().st_size / BYTES_PER_GB, 3) if file_path.is_file() else 4.5
        return ModelArchSpec(param_b=real_param_b, weight_gb=size_gb)
    return ModelArchSpec(
        param_b=real_param_b,
        weight_gb=float(m.get("size_gb", 4.5)),
        num_layers=int(m.get("num_layers", 32)),
        num_kv_heads=int(m.get("num_kv_heads", 8)),
        head_dim=int(m.get("head_dim", 128)),
        expert_count=int(m.get("expert_count", 0)),
        active_experts=int(m.get("active_experts", 0)),
        architecture=str(m.get("architecture", "llama")),
        native_ctx=int(m.get("native_ctx", 32768)),
    )


def detect_quant_from_filename(filename: str, default: str = "Q4_K_M") -> str:
    """Extracts standard GGUF quantization label from filename."""
    upper = filename.upper()
    for q in (
        "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
        "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M",
        "IQ4_XS", "IQ4_NL",
        "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L",
        "Q4_K_S", "Q4_K_M", "Q4_0",
        "Q5_K_S", "Q5_K_M", "Q5_0",
        "Q6_K", "Q8_0", "BF16", "F16", "F32",
    ):
        if q in upper:
            return q
    return default
