"""
Elzaine AI v0.0.4 — Core Inference, Smart HF Routing & Quantization Engine
===========================================================================
No stubs, no mock responses, zero VRAM/RAM leaks:
  - Tier 1: Hugging Face `?blobs=true` exact GGUF size/SHA-256 inspection,
    sharded GGUF grouping, and live-budget quant auto-selection.
  - Resumable Downloader: HTTP Range `.part` files, SQLite state persistence,
    Pause / Resume / Refresh / Restart, and streaming SHA-256 verification.
  - Tier 2: Local "Compress & Run" pipeline (`convert_hf_to_gguf.py` +
    `llama-quantize` with `--max-buffer-size 2048`, `--imatrix`, `--state-file`,
    16 GB RAM Safety Lock, and automatic FP16 intermediate cleanup).
  - Managed `llama-server` subprocess with Dense `-ngl` / MoE `--n-cpu-moe`,
    `--flash-attn on`, quantized KV cache, `--mmap`, and clean process teardown.
  - Pro OpenAI-Compatible local API endpoint (`/v1/models`, `/v1/chat/completions`).
"""

import atexit
import hashlib
import http.server
import json
import logging
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import APP_EXE_DIR, BASE_DIR, DATA_DIR, LLAMA_CPP_DIR, MODELS_DIR
from .catalog import HF_STRUCTURED_CATALOG, PROFESSION_PROMPTS
from .compatibility import (
    BYTES_PER_GB,
    BYTES_PER_MB,
    COMPUTE_BUFFER_GB,
    ElzaineCompatibilityEngine,
    infer_arch_spec,
)
from .db import ElzaineDB
from .gguf_meta import (
    count_gguf_parameters,
    detect_quant_from_filename,
    gguf_to_arch_spec,
    read_gguf_metadata,
    read_gguf_tensor_names,
    verify_gguf_magic,
)
from .licensing import PRO_RECOMMENDED_MAX_PARAM_B

CALIBRATION_CORPUS_PATH: Path = BASE_DIR / "core" / "calibration_sample.txt"
if not CALIBRATION_CORPUS_PATH.is_file():
    CALIBRATION_CORPUS_PATH = Path(__file__).resolve().parent / "calibration_sample.txt"
SLOT_CACHE_DIR: Path = DATA_DIR / "prompt_cache"
PROMPT_CACHE_MAX_MB: float = 512.0
PROMPT_CACHE_MAX_AGE_DAYS: int = 14
_BINARY_FLAG_CACHE: Dict[Tuple[str, float], set[str]] = {}
_FLAG_TOKEN_RE = re.compile(r"(?:^|[\s,\[])(--?[a-zA-Z0-9][a-zA-Z0-9_-]*)")

logger = logging.getLogger("elzaine.engine")

_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_PARAM_B_RE = re.compile(r"(?:^|[-_.\s])(\d+(?:\.\d+)?)b(?:$|[-_.\s])", re.IGNORECASE)


def _ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    return ctx


def _find_free_port(preferred: int = 18080) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return preferred


def _find_binary(name: str) -> Optional[Path]:
    """Finds native llama.cpp binaries in bundled _internal, beside exe, bin/, or PATH."""
    candidates = [name, f"{name}.exe"] if os.name == "nt" else [name]
    search_dirs = (
        APP_EXE_DIR / "tools" / "llama-cpp",
        APP_EXE_DIR / "tools" / "llama-cpp" / "bin",
        LLAMA_CPP_DIR,
        LLAMA_CPP_DIR / "bin",
        APP_EXE_DIR / "bin",
        BASE_DIR / "bin",
    )
    for folder in search_dirs:
        for c in candidates:
            p = folder / c
            if p.is_file():
                return p
    for root_dir in (APP_EXE_DIR / "tools" / "llama-cpp", LLAMA_CPP_DIR):
        if root_dir.is_dir():
            for c in candidates:
                for match in sorted(root_dir.rglob(c)):
                    if match.is_file():
                        return match
    for c in candidates:
        found = shutil.which(c)
        if found:
            return Path(found)
    return None


def probe_binary_flags(binary_path: Optional[Path]) -> Optional[set[str]]:
    """
    Runs `<binary> --help` once (cached by path + mtime) to discover supported CLI
    flags so older llama.cpp builds never crash on newer flags like -ot or --slot-save-path.
    Returns None if the binary cannot be probed.
    """
    if binary_path is None or not binary_path.is_file():
        return None
    try:
        key = (str(binary_path.resolve()), binary_path.stat().st_mtime)
    except OSError:
        return None
    if key in _BINARY_FLAG_CACHE:
        return _BINARY_FLAG_CACHE[key]
    try:
        proc = subprocess.run(
            [str(binary_path), "--help"],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        flags = set(_FLAG_TOKEN_RE.findall(out))
        if flags:
            _BINARY_FLAG_CACHE[key] = flags
            return flags
    except Exception as err:
        logger.debug("Could not probe flags for %s: %s", binary_path, err)
    return None


def _strip_cli_flags(flags: List[str], banned: set[str]) -> List[str]:
    """Removes banned flags (and their single following value, if non-flag) from a CLI list."""
    out: List[str] = []
    i = 0
    while i < len(flags):
        tok = flags[i]
        if tok in banned:
            if i + 1 < len(flags) and not flags[i + 1].startswith("-"):
                i += 2
            else:
                i += 1
            continue
        out.append(tok)
        i += 1
    return out


def get_prompt_cache_size_mb() -> float:
    """Returns total size in MB of persistent llama-server slot cache files."""
    if not SLOT_CACHE_DIR.is_dir():
        return 0.0
    total = sum(f.stat().st_size for f in SLOT_CACHE_DIR.rglob("*") if f.is_file())
    return round(total / BYTES_PER_MB, 2)


def prune_prompt_cache(
    max_mb: float = PROMPT_CACHE_MAX_MB,
    max_age_days: int = PROMPT_CACHE_MAX_AGE_DAYS,
) -> Dict[str, Any]:
    """Removes expired or LRU prompt cache files so data/prompt_cache never bloats SSD."""
    if not SLOT_CACHE_DIR.is_dir():
        return {"removed": 0, "remaining_mb": 0.0}
    now = time.time()
    cutoff = now - (max(1, int(max_age_days)) * 86400)
    files: List[Tuple[float, int, Path]] = []
    removed = 0
    for f in SLOT_CACHE_DIR.rglob("*"):
        if not f.is_file():
            continue
        try:
            st = f.stat()
            if st.st_mtime < cutoff:
                f.unlink(missing_ok=True)
                removed += 1
            else:
                files.append((st.st_mtime, st.st_size, f))
        except OSError:
            continue
    # Evict oldest-first until total <= max_mb
    total_bytes = sum(sz for _, sz, _ in files)
    limit_bytes = int(max(0.0, float(max_mb)) * BYTES_PER_MB)
    for _mtime, sz, f in sorted(files, key=lambda x: x[0]):
        if total_bytes <= limit_bytes:
            break
        try:
            f.unlink(missing_ok=True)
            total_bytes -= sz
            removed += 1
        except OSError:
            continue
    return {"removed": removed, "remaining_mb": round(max(0, total_bytes) / BYTES_PER_MB, 2)}


def clear_prompt_cache() -> Dict[str, Any]:
    """Deletes all saved prompt slot cache files immediately."""
    if not SLOT_CACHE_DIR.is_dir():
        return {"success": True, "removed": 0, "remaining_mb": 0.0}
    removed = 0
    for f in SLOT_CACHE_DIR.rglob("*"):
        if f.is_file():
            try:
                f.unlink(missing_ok=True)
                removed += 1
            except OSError:
                continue
    return {"success": True, "removed": removed, "remaining_mb": get_prompt_cache_size_mb()}


def _estimate_param_b(text: str) -> float:
    low = text.lower()
    if "8x22b" in low:
        return 141.0
    if "8x7b" in low:
        return 47.0
    if "v2-lite" in low:
        return 16.0
    m = _PARAM_B_RE.search(low)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    for tok, b in (("70b", 70.0), ("34b", 34.0), ("32b", 32.0), ("30b", 30.0), ("27b", 27.0), ("24b", 24.0), ("14b", 14.0), ("13b", 13.0), ("12b", 12.0), ("9b", 9.0), ("8b", 8.0), ("7b", 7.0), ("6.7b", 6.7), ("3.8b", 3.8), ("3b", 3.0), ("2b", 2.0), ("1.7b", 1.7), ("1.5b", 1.5), ("1b", 1.0), ("0.5b", 0.5)):
        if tok in low:
            return b
    return 7.0


def _compute_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class _DownloadState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self.cancel_flags: Dict[str, int] = {}
        self.generations: Dict[str, int] = {}


class _QuantJobState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.procs: Dict[str, subprocess.Popen[str]] = {}


class ElzaineInferenceEngine:
    """Manages local GGUF models, downloads, quantization jobs, and llama-server."""

    def __init__(self, db: ElzaineDB, license_checker: Optional[Any] = None) -> None:
        self.db = db
        self._license_checker = license_checker
        self._downloads = _DownloadState()
        self._quant = _QuantJobState()
        self._server_lock = threading.RLock()
        self._server_proc: Optional[subprocess.Popen[str]] = None
        self._server_port: int = 0
        self.active_model_name: str = ""
        self.active_model_path: Optional[Path] = None
        self.active_offload_info: Dict[str, Any] = {}
        self._api_proxy_server: Optional[http.server.ThreadingHTTPServer] = None
        self._api_proxy_thread: Optional[threading.Thread] = None
        self._api_proxy_port: int = 0

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self._restore_partial_downloads()
        prune_prompt_cache()
        atexit.register(self.shutdown)

    def _is_pro(self) -> bool:
        # 100% free & open-source edition: all optimizations and tools are unlocked for everyone.
        return True

    # ------------------------------------------------------------------
    # Startup Partial Download Recovery (inherited from v0.0.7 + SQLite)
    # ------------------------------------------------------------------
    def _restore_partial_downloads(self) -> None:
        saved = {d["model_name"]: d for d in self.db.list_downloads()}
        for model_name, rec in saved.items():
            part_file = MODELS_DIR / f"{rec['filename']}.part"
            final_file = MODELS_DIR / rec["filename"]
            if final_file.is_file() and rec.get("status") == "completed":
                continue
            dl_bytes = part_file.stat().st_size if part_file.is_file() else int(rec.get("downloaded_bytes", 0))
            tot_bytes = int(rec.get("total_bytes", 0))
            pct = round((dl_bytes / tot_bytes) * 100.0, 1) if tot_bytes > 0 else 0.0
            status = "paused" if dl_bytes > 0 else rec.get("status", "paused")
            if status in ("downloading", "verifying"):
                status = "paused"
            self._downloads.tasks[model_name] = {
                "model_name": model_name,
                "title": rec.get("title", model_name),
                "repo_id": rec.get("repo_id", ""),
                "filename": rec.get("filename", model_name),
                "shard_files": rec.get("shard_files", []),
                "expected_sha256": rec.get("expected_sha256", ""),
                "downloaded_bytes": dl_bytes,
                "total_bytes": tot_bytes,
                "downloaded_mb": round(dl_bytes / BYTES_PER_MB, 1),
                "total_mb": round(tot_bytes / BYTES_PER_MB, 1),
                "percent": min(pct, 99.9),
                "speed_str": "Paused",
                "status": status,
                "message": f"Paused at {dl_bytes / BYTES_PER_MB:.1f} MB — Click Resume",
            }

        # Also catch orphan *.gguf.part files not yet in SQLite
        for part_file in sorted(MODELS_DIR.glob("*.gguf.part")):
            model_name = part_file.name[:-5]
            if model_name in self._downloads.tasks:
                continue
            cat_match = next((m for m in HF_STRUCTURED_CATALOG if m["name"] == model_name), None)
            dl_bytes = part_file.stat().st_size
            tot_bytes = int(float(cat_match["size_gb"]) * BYTES_PER_GB) if cat_match else 0
            pct = round((dl_bytes / tot_bytes) * 100.0, 1) if tot_bytes > 0 else 0.0
            rec = {
                "model_name": model_name,
                "title": cat_match["title"] if cat_match else model_name,
                "repo_id": cat_match["repo_id"] if cat_match else "",
                "filename": model_name,
                "shard_files": [],
                "expected_sha256": "",
                "downloaded_bytes": dl_bytes,
                "total_bytes": tot_bytes,
                "downloaded_mb": round(dl_bytes / BYTES_PER_MB, 1),
                "total_mb": round(tot_bytes / BYTES_PER_MB, 1),
                "percent": min(pct, 99.9),
                "speed_str": "Paused",
                "status": "paused",
                "message": f"Recovered partial download ({dl_bytes / BYTES_PER_MB:.1f} MB) — Click Resume",
            }
            self._downloads.tasks[model_name] = rec
            self.db.upsert_download(rec)

    # ------------------------------------------------------------------
    # Tier 1: HF Hub ?blobs=true Exact Quant Inspector & Sharded Grouping
    # ------------------------------------------------------------------
    @classmethod
    def inspect_hf_repo_quants(cls, repo_id: str, param_b: float = 0.0) -> Dict[str, Any]:
        """Queries Hugging Face API with ?blobs=true for exact .gguf sizes and SHA-256."""
        clean_repo = repo_id.strip()
        if not clean_repo or "/" not in clean_repo:
            return {"success": False, "message": "Invalid Hugging Face repo_id", "quants": []}

        url = f"https://huggingface.co/api/models/{urllib.parse.quote(clean_repo, safe='/')}?blobs=true"
        req = urllib.request.Request(url, headers={"User-Agent": "ElzaineAI/0.0.4"})
        try:
            with urllib.request.urlopen(req, timeout=8.0, context=_ssl_context()) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as err:
            return {"success": False, "message": f"HF API unreachable: {err}", "quants": []}

        siblings = data.get("siblings") or []
        gguf_entries: Dict[str, Dict[str, Any]] = {}
        shard_groups: Dict[str, List[Dict[str, Any]]] = {}

        for s in siblings:
            rfile = str(s.get("rfilename", ""))
            if not rfile.lower().endswith(".gguf") or "mmproj" in rfile.lower():
                continue
            size_bytes = int(s.get("size") or (s.get("lfs") or {}).get("size") or 0)
            sha256 = str((s.get("lfs") or {}).get("sha256") or "")
            m = _SHARD_RE.match(rfile)
            if m:
                group_key = f"{m.group(1)}.gguf"
                shard_groups.setdefault(group_key, []).append(
                    {"filename": rfile, "size_bytes": size_bytes, "sha256": sha256, "index": int(m.group(2))}
                )
            else:
                gguf_entries[rfile] = {
                    "filename": rfile,
                    "size_bytes": size_bytes,
                    "size_gb": round(size_bytes / BYTES_PER_GB, 2),
                    "quant": detect_quant_from_filename(rfile),
                    "sha256": sha256,
                    "shard_files": [{"filename": rfile, "size_bytes": size_bytes, "sha256": sha256}],
                    "shard_count": 1,
                }

        for group_key, parts in shard_groups.items():
            parts.sort(key=lambda x: x["index"])
            total_bytes = sum(p["size_bytes"] for p in parts)
            gguf_entries[group_key] = {
                "filename": parts[0]["filename"],
                "display_name": group_key,
                "size_bytes": total_bytes,
                "size_gb": round(total_bytes / BYTES_PER_GB, 2),
                "quant": detect_quant_from_filename(group_key),
                "sha256": parts[0]["sha256"],
                "shard_files": [{"filename": p["filename"], "size_bytes": p["size_bytes"], "sha256": p["sha256"]} for p in parts],
                "shard_count": len(parts),
            }

        quants = sorted(gguf_entries.values(), key=lambda x: x["size_bytes"])
        est_b = param_b if param_b > 0 else _estimate_param_b(clean_repo)
        budget = ElzaineCompatibilityEngine.get_memory_budget()
        usable = max(0.5, budget["total_safe_budget_gb"] - COMPUTE_BUFFER_GB - 0.5)
        recommended = (
            ElzaineCompatibilityEngine.select_optimal_quant(est_b, usable, candidate_quants=quants)
            if quants
            else ElzaineCompatibilityEngine.select_optimal_quant(est_b, usable)
        )
        return {
            "success": True,
            "repo_id": clean_repo,
            "param_b": est_b,
            "safe_budget_gb": round(usable, 2),
            "quants": quants,
            "recommended": recommended,
        }

    # ------------------------------------------------------------------
    # Model Library & Catalog
    # ------------------------------------------------------------------
    def list_downloaded_models(self) -> List[Dict[str, Any]]:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        models: List[Dict[str, Any]] = []
        seen: set[str] = set()
        db_meta = {m["name"]: m for m in self.db.list_installed_models()}
        is_pro = self._is_pro()

        for file_path in sorted(MODELS_DIR.glob("*.gguf")):
            # Skip non-first shards so sharded models appear as a single entry
            sm = _SHARD_RE.match(file_path.name)
            if sm and int(sm.group(2)) > 1:
                continue
            size_gb = round(file_path.stat().st_size / BYTES_PER_GB, 2)
            meta_row = db_meta.get(file_path.name, {})
            hdr = read_gguf_metadata(file_path)
            counted = count_gguf_parameters(
                file_path,
                fallback_param_b=float(meta_row.get("param_b") or _estimate_param_b(file_path.name)),
            )
            param_b = float(counted["param_b"])
            is_moe = bool(hdr.get("is_moe") or meta_row.get("is_moe"))
            spec = gguf_to_arch_spec(file_path, fallback_param_b=param_b)
            pf = ElzaineCompatibilityEngine.preflight_check(spec, is_pro=is_pro)
            fits_free = pf["fits"] if not is_pro else ElzaineCompatibilityEngine.preflight_check(spec, is_pro=False)["fits"]
            models.append(
                {
                    "name": file_path.name,
                    "title": meta_row.get("title") or hdr.get("model_name") or file_path.stem,
                    "repo_id": meta_row.get("repo_id", ""),
                    "file_path": str(file_path),
                    "size_gb": size_gb,
                    "quant": meta_row.get("quant") or detect_quant_from_filename(file_path.name),
                    "param_b": param_b,
                    "param_source": counted["source"],
                    "uncertain_size": bool(counted.get("uncertain_size", False)),
                    "is_moe": is_moe,
                    "download_allowed": True,
                    "free_runs_natively": bool(fits_free),
                    "needs_pro_ram_opt": (not is_pro) and (not fits_free),
                    "pro_required": False,
                    "pro_locked": False,
                    "run_locked": (not is_pro) and (not pf["fits"]),
                    "exceeds_pro_recommended": param_b > PRO_RECOMMENDED_MAX_PARAM_B,
                    "status": pf["status"],
                    "message": pf["message"],
                    "can_run": bool(pf["fits"]) or is_pro,
                    "on_disk": True,
                    "active": file_path.name == self.active_model_name,
                }
            )
            seen.add(file_path.name)

        return models

    def _suggest_compatible_alternatives(self, max_weight_gb: float, limit: int = 3) -> List[Dict[str, Any]]:
        """Finds smaller curated models that this device can actually run safely."""
        alts: List[Dict[str, Any]] = []
        is_pro = self._is_pro()
        seen: set[str] = set()
        for item in sorted(HF_STRUCTURED_CATALOG, key=lambda x: float(x["size_gb"]), reverse=True):
            if item["name"] in seen:
                continue
            sz = float(item["size_gb"])
            pb = float(item.get("param_b", 7.0))
            if sz > max_weight_gb:
                continue
            spec = infer_arch_spec(param_b=pb, weight_gb=sz, name=item["name"], is_moe=bool(item.get("is_moe", False)))
            dc = ElzaineCompatibilityEngine.assess_device_capability(spec, is_pro=is_pro)
            if dc["alert_level"] in ("compatible", "tight") and (is_pro or dc["fits_free_unoptimized"]):
                alts.append({
                    "title": item["title"],
                    "name": item["name"],
                    "repo_id": item["repo_id"],
                    "size_gb": sz,
                    "quant": item["quant"],
                    "param_b": pb,
                })
                seen.add(item["name"])
            if len(alts) >= limit:
                break
        return alts

    def get_all_catalog_models(self) -> List[Dict[str, Any]]:
        downloaded = {m["name"] for m in self.list_downloaded_models()}
        is_pro = self._is_pro()
        result: List[Dict[str, Any]] = []
        for item in HF_STRUCTURED_CATALOG:
            entry = dict(item)
            param_b = float(entry.get("param_b") or _estimate_param_b(entry["title"] + " " + entry["name"]))
            is_moe = bool(entry.get("is_moe", False))
            spec = infer_arch_spec(param_b=param_b, weight_gb=float(entry["size_gb"]), name=entry["name"], is_moe=is_moe)
            pf = ElzaineCompatibilityEngine.preflight_check(spec, is_pro=is_pro)
            dc = ElzaineCompatibilityEngine.assess_device_capability(spec, disk_needed_gb=float(entry["size_gb"]), is_pro=is_pro)
            fits_free = bool(dc["fits_free_unoptimized"])
            entry["param_b"] = param_b
            entry["is_moe"] = is_moe
            entry["download_allowed"] = True
            entry["free_runs_natively"] = fits_free
            entry["needs_pro_ram_opt"] = (not is_pro) and (not fits_free) and dc["alert_level"] != "unsupported"
            entry["pro_required"] = False
            entry["pro_locked"] = False
            entry["run_locked"] = (not is_pro) and (not pf["fits"])
            entry["exceeds_pro_recommended"] = param_b > PRO_RECOMMENDED_MAX_PARAM_B
            entry["downloaded"] = entry["name"] in downloaded
            entry["compatibility"] = dc["status_label"] if not dc["can_handle"] else pf["status"]
            entry["compat_msg"] = dc["summary"] if not dc["can_handle"] else pf["message"]
            entry["alert_level"] = dc["alert_level"]
            entry["can_handle"] = dc["can_handle"]
            entry["device_check"] = dc
            entry["offload_preview"] = pf["offload"]["cli_preview"]
            result.append(entry)
        return result

    def search_huggingface_hub(self, query: str = "", limit: int = 30) -> List[Dict[str, Any]]:
        clean_q = str(query).strip()
        params = {
            "filter": "gguf",
            "sort": "downloads",
            "direction": "-1",
            "limit": str(min(max(int(limit), 5), 50)),
        }
        if clean_q:
            params["search"] = clean_q
        url = "https://huggingface.co/api/models?" + urllib.parse.urlencode(params)
        downloaded = {m["name"] for m in self.list_downloaded_models()}
        is_pro = self._is_pro()
        results: List[Dict[str, Any]] = []

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ElzaineAI/0.0.4"})
            with urllib.request.urlopen(req, timeout=6.0, context=_ssl_context()) as resp:
                raw_data = json.loads(resp.read().decode("utf-8"))
                if not isinstance(raw_data, list):
                    return results
                for repo in raw_data:
                    repo_id = str(repo.get("id", ""))
                    if not repo_id:
                        continue
                    short = repo_id.rsplit("/", 1)[-1].replace("-GGUF", "")
                    param_b = _estimate_param_b(short)
                    is_moe = any(t in short.lower() for t in ("moe", "mixtral", "8x", "a3b", "v2-lite"))
                    rec = ElzaineCompatibilityEngine.select_optimal_quant(param_b)
                    gguf_name = f"{short}-{rec['quant']}.gguf"
                    spec = infer_arch_spec(param_b=param_b, weight_gb=rec["estimated_size_gb"], name=short, is_moe=is_moe)
                    pf = ElzaineCompatibilityEngine.preflight_check(spec, is_pro=is_pro)
                    dc = ElzaineCompatibilityEngine.assess_device_capability(spec, disk_needed_gb=rec["estimated_size_gb"], is_pro=is_pro)
                    fits_free = bool(dc["fits_free_unoptimized"])
                    results.append(
                        {
                            "category": "Hugging Face Hub Live",
                            "subcategory": "Live GGUF Search",
                            "title": short,
                            "repo_id": repo_id,
                            "name": gguf_name,
                            "size_gb": rec["estimated_size_gb"],
                            "quant": rec["quant"],
                            "param_b": param_b,
                            "is_moe": is_moe,
                            "download_allowed": True,
                            "free_runs_natively": fits_free,
                            "needs_pro_ram_opt": (not is_pro) and (not fits_free) and dc["alert_level"] != "unsupported",
                            "pro_required": False,
                            "pro_locked": False,
                            "run_locked": (not is_pro) and (not pf["fits"]),
                            "exceeds_pro_recommended": param_b > PRO_RECOMMENDED_MAX_PARAM_B,
                            "tier": f"HF Hub • ⬇ {int(repo.get('downloads', 0)):,} • ♥ {int(repo.get('likes', 0)):,}",
                            "compatibility": dc["status_label"] if not dc["can_handle"] else pf["status"],
                            "compat_msg": dc["summary"] if not dc["can_handle"] else pf["message"],
                            "alert_level": dc["alert_level"],
                            "can_handle": dc["can_handle"],
                            "device_check": dc,
                            "downloaded": gguf_name in downloaded,
                        }
                    )
        except Exception as err:
            logger.warning("HF Hub search failed: %s", err)
        return results

    # ------------------------------------------------------------------
    # Resumable HTTP Range Downloader + Shards + SHA-256 Verification
    # ------------------------------------------------------------------
    def start_download(
        self,
        model_name: str,
        title: str = "",
        size_gb: float = 4.7,
        repo_id: str = "",
        filename: str = "",
        force_restart: bool = False,
        force_download: bool = False,
        override_hardware: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        cat_match = next((m for m in HF_STRUCTURED_CATALOG if m["name"] == model_name), None)
        final_repo = repo_id or (cat_match["repo_id"] if cat_match else "")
        final_title = title or (cat_match["title"] if cat_match else model_name)
        param_b = float(cat_match["param_b"]) if cat_match and "param_b" in cat_match else _estimate_param_b(final_title + " " + model_name)
        is_moe = bool(cat_match.get("is_moe", False)) if cat_match else False
        est_size_gb = float(cat_match["size_gb"]) if cat_match and size_gb <= 0 else float(size_gb or 4.7)
        if not final_repo:
            return {"success": False, "message": "Missing Hugging Face repo_id for download."}

        is_pro = self._is_pro()
        dl_warnings: List[str] = []
        hw = override_hardware or {}
        spec = infer_arch_spec(param_b=param_b, weight_gb=est_size_gb, name=final_title, is_moe=is_moe)
        dc = ElzaineCompatibilityEngine.assess_device_capability(
            spec,
            disk_needed_gb=est_size_gb,
            is_pro=is_pro,
            override_total_ram_gb=hw.get("total_ram_gb"),
            override_available_ram_gb=hw.get("available_ram_gb"),
            override_total_vram_gb=hw.get("total_vram_gb"),
            override_free_vram_gb=hw.get("free_vram_gb"),
            override_disk_free_gb=hw.get("disk_free_gb"),
        )

        # Unconditional OS disk safety block (<2 GB free): cannot be overridden by force_download
        disk_free_now = float(dc.get("disk_free_gb", 0.0) or 0.0)
        if disk_free_now > 0 and disk_free_now < 2.0:
            return {
                "success": False,
                "safety_blocked": True,
                "device_alert": True,
                "alert_level": "unsupported",
                "block_reason": "critical_low_disk",
                "recommended_action": "free_disk",
                "model_name": model_name,
                "title": final_title,
                "repo_id": final_repo,
                "size_gb": est_size_gb,
                "filename": filename,
                "message": (
                    f"Safety block: only {disk_free_now:.2f} GB disk space is free (<2.0 GB OS safety margin). "
                    "Free up disk space before downloading to prevent OS crashes or file corruption."
                ),
                "device_check": dc,
                "alternatives": [],
            }

        # Alert on insufficient free disk space for this file (overridable if OS margin >=2 GB)
        if not force_download and "insufficient_disk" in dc.get("reasons", []):
            safe_max = max(1.0, dc["live_safe_total_gb"] - COMPUTE_BUFFER_GB - 0.5)
            return {
                "success": False,
                "device_alert": True,
                "alert_level": dc["alert_level"],
                "model_name": model_name,
                "title": final_title,
                "repo_id": final_repo,
                "size_gb": est_size_gb,
                "filename": filename,
                "message": dc["summary"],
                "device_check": dc,
                "alternatives": self._suggest_compatible_alternatives(max_weight_gb=safe_max),
            }

        # Non-blocking warnings: anyone can download any model, with honest hardware warnings upfront
        if not is_pro and not dc.get("fits_free_unoptimized", False):
            dl_warnings.append(
                f"{final_title} ({est_size_gb:.1f} GB download) needs ~{dc['free_unoptimized_required_gb']:.1f} GB "
                f"unoptimized (F16 KV) vs {dc['live_safe_total_gb']:.1f} GB safe free — running it on this PC "
                "requires RAM optimization (or freeing RAM)."
            )
        if param_b > PRO_RECOMMENDED_MAX_PARAM_B:
            dl_warnings.append(
                f"{final_title} ({param_b:.0f}B) exceeds the recommended {PRO_RECOMMENDED_MAX_PARAM_B:.0f}B desktop tier."
            )
        if dc["alert_level"] in ("disk_streaming", "needs_compression", "unsupported"):
            dl_warnings.append(dc["summary"])

        with self._downloads.lock:
            gen = self._downloads.generations.get(model_name, 0) + 1
            self._downloads.generations[model_name] = gen
            self._downloads.cancel_flags[model_name] = 0
            self._downloads.tasks[model_name] = {
                "model_name": model_name,
                "title": final_title,
                "repo_id": final_repo,
                "filename": filename or model_name,
                "shard_files": [],
                "expected_sha256": "",
                "downloaded_bytes": 0,
                "total_bytes": int(est_size_gb * BYTES_PER_GB),
                "downloaded_mb": 0.0,
                "total_mb": round(est_size_gb * 1024.0, 1),
                "percent": 0.0,
                "speed_str": "Resolving...",
                "status": "downloading",
                "message": "Querying Hugging Face ?blobs=true for exact GGUF size & SHA-256...",
            }

        t = threading.Thread(
            target=self._download_worker,
            args=(model_name, final_title, final_repo, filename, param_b, is_moe, force_restart, gen),
            name=f"elzaine-dl-{model_name[:20]}",
            daemon=True,
        )
        t.start()
        msg = f"Started download for {final_title}."
        if dl_warnings:
            msg += f" Note: {dl_warnings[0]}"
        return {
            "success": True,
            "message": msg,
            "warnings": dl_warnings,
            "device_check": dc,
        }

    def _download_worker(
        self,
        model_name: str,
        title: str,
        repo_id: str,
        requested_file: str,
        param_b: float,
        is_moe: bool,
        force_restart: bool,
        my_gen: int,
    ) -> None:
        # Resolve exact files via ?blobs=true
        info = self.inspect_hf_repo_quants(repo_id, param_b=param_b)
        quants = info.get("quants") or []
        chosen: Optional[Dict[str, Any]] = None
        if requested_file:
            chosen = next((q for q in quants if q["filename"] == requested_file or q.get("display_name") == requested_file), None)
        if chosen is None:
            chosen = next((q for q in quants if q["filename"] == model_name), None)
        if chosen is None and quants:
            chosen = info.get("recommended") if info.get("recommended") in quants else quants[0]
        if chosen is None:
            chosen = {
                "filename": requested_file or model_name,
                "quant": detect_quant_from_filename(requested_file or model_name),
                "size_bytes": 0,
                "sha256": "",
                "shard_files": [{"filename": requested_file or model_name, "size_bytes": 0, "sha256": ""}],
            }

        shard_files: List[Dict[str, Any]] = chosen["shard_files"]
        primary_file = shard_files[0]["filename"]
        total_expected = sum(int(s.get("size_bytes", 0)) for s in shard_files)

        def _is_stale() -> bool:
            return self._downloads.generations.get(model_name, 0) != my_gen

        def _update(status: str, dl_bytes: int, tot_bytes: int, speed_bps: float, msg: str) -> None:
            pct = round((dl_bytes / tot_bytes) * 100.0, 1) if tot_bytes > 0 else 0.0
            rec = {
                "model_name": model_name,
                "title": title,
                "repo_id": repo_id,
                "filename": primary_file,
                "shard_files": shard_files,
                "expected_sha256": shard_files[0].get("sha256", ""),
                "downloaded_bytes": dl_bytes,
                "total_bytes": tot_bytes,
                "downloaded_mb": round(dl_bytes / BYTES_PER_MB, 1),
                "total_mb": round(tot_bytes / BYTES_PER_MB, 1),
                "percent": min(pct, 100.0),
                "speed_str": f"{speed_bps / BYTES_PER_MB:.1f} MB/s" if speed_bps > 0 else status.title(),
                "status": status,
                "message": msg,
            }
            with self._downloads.lock:
                self._downloads.tasks[model_name] = rec
            self.db.upsert_download(rec)

        bytes_before_shard = 0
        try:
            for idx, shard in enumerate(shard_files):
                if _is_stale():
                    return
                sf_name = shard["filename"]
                sf_sha = str(shard.get("sha256", "")).strip().lower()
                sf_expected = int(shard.get("size_bytes", 0))
                final_path = MODELS_DIR / Path(sf_name).name
                part_path = MODELS_DIR / f"{Path(sf_name).name}.part"

                if force_restart and part_path.is_file():
                    part_path.unlink(missing_ok=True)
                if final_path.is_file() and (sf_expected == 0 or final_path.stat().st_size == sf_expected):
                    bytes_before_shard += final_path.stat().st_size
                    continue

                resume_offset = part_path.stat().st_size if part_path.is_file() else 0
                enc_file = urllib.parse.quote(sf_name, safe="/")
                dl_url = f"https://huggingface.co/{repo_id}/resolve/main/{enc_file}?download=true"
                headers = {"User-Agent": "ElzaineAI/0.0.4"}
                if resume_offset > 0:
                    headers["Range"] = f"bytes={resume_offset}-"

                req = urllib.request.Request(dl_url, headers=headers)
                with urllib.request.urlopen(req, timeout=30.0, context=_ssl_context()) as resp:
                    code = getattr(resp, "status", 200)
                    if code == 206 and resume_offset > 0:
                        mode = "ab"
                        written_shard = resume_offset
                        cr = resp.headers.get("Content-Range", "")
                        if "/" in cr and cr.rsplit("/", 1)[-1].isdigit():
                            sf_expected = int(cr.rsplit("/", 1)[-1])
                    else:
                        mode = "wb"
                        written_shard = 0
                        cl = resp.headers.get("Content-Length", "")
                        if cl.isdigit():
                            sf_expected = int(cl)
                    if total_expected <= 0:
                        total_expected = sf_expected

                    last_tick = time.monotonic()
                    last_bytes = written_shard
                    with part_path.open(mode) as out_f:
                        while True:
                            if _is_stale():
                                return
                            if self._downloads.cancel_flags.get(model_name, 0) == 1:
                                _update("paused", bytes_before_shard + written_shard, total_expected, 0.0, "Paused — click Resume anytime.")
                                return
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            written_shard += len(chunk)
                            now = time.monotonic()
                            if now - last_tick >= 0.45:
                                spd = (written_shard - last_bytes) / max(now - last_tick, 0.001)
                                last_tick = now
                                last_bytes = written_shard
                                shard_label = f" (shard {idx + 1}/{len(shard_files)})" if len(shard_files) > 1 else ""
                                _update(
                                    "downloading",
                                    bytes_before_shard + written_shard,
                                    total_expected,
                                    spd,
                                    f"Downloading{shard_label}: {(bytes_before_shard + written_shard)/BYTES_PER_MB:.1f} / {max(total_expected,1)/BYTES_PER_MB:.1f} MB",
                                )

                # Verify GGUF magic header & SHA-256 checksum
                _update("verifying", bytes_before_shard + written_shard, total_expected, 0.0, f"Verifying SHA-256 & GGUF magic for {final_path.name}...")
                if not verify_gguf_magic(part_path, min_bytes=64 * 1024):
                    raise ValueError(f"Downloaded file {sf_name} failed GGUF magic header check.")
                if sf_sha:
                    actual_sha = _compute_sha256(part_path)
                    if actual_sha.lower() != sf_sha:
                        raise ValueError(f"SHA-256 mismatch for {sf_name}: expected {sf_sha[:12]}..., got {actual_sha[:12]}...")

                part_path.replace(final_path)
                bytes_before_shard += final_path.stat().st_size

            # Register completed model in SQLite
            final_primary_path = MODELS_DIR / Path(primary_file).name
            size_gb = round(bytes_before_shard / BYTES_PER_GB, 2)
            self.db.upsert_installed_model(
                name=final_primary_path.name,
                title=title,
                repo_id=repo_id,
                file_path=str(final_primary_path),
                size_gb=size_gb,
                quant=chosen.get("quant") or detect_quant_from_filename(primary_file),
                param_b=param_b,
                is_moe=is_moe,
                sha256=shard_files[0].get("sha256", ""),
                shard_count=len(shard_files),
            )
            _update("completed", bytes_before_shard, max(total_expected, bytes_before_shard), 0.0, f"Verified & ready ({size_gb:.2f} GB)")
        except Exception as err:
            if not _is_stale():
                logger.error("Download failed for %s: %s", model_name, err)
                _update("error", bytes_before_shard, total_expected, 0.0, f"Error: {err}")

    def pause_download(self, model_name: str) -> Dict[str, Any]:
        with self._downloads.lock:
            self._downloads.cancel_flags[model_name] = 1
        return {"success": True, "message": f"Pausing {model_name}..."}

    def resume_download(self, model_name: str) -> Dict[str, Any]:
        rec = self._downloads.tasks.get(model_name)
        if not rec:
            return {"success": False, "message": f"No paused download found for {model_name}."}
        return self.start_download(
            model_name=model_name,
            title=rec.get("title", model_name),
            size_gb=max(0.1, rec.get("total_bytes", 0) / BYTES_PER_GB),
            repo_id=rec.get("repo_id", ""),
            filename=rec.get("filename", model_name),
            force_restart=False,
            force_download=True,
        )

    def restart_download(self, model_name: str) -> Dict[str, Any]:
        rec = self._downloads.tasks.get(model_name) or {}
        return self.start_download(
            model_name=model_name,
            title=rec.get("title", model_name),
            size_gb=max(0.1, rec.get("total_bytes", 0) / BYTES_PER_GB),
            repo_id=rec.get("repo_id", ""),
            filename=rec.get("filename", model_name),
            force_restart=True,
            force_download=True,
        )

    def get_download_progress(self) -> Dict[str, Dict[str, Any]]:
        with self._downloads.lock:
            return {k: dict(v) for k, v in self._downloads.tasks.items()}

    def remove_installed_model(self, model_name: str) -> Dict[str, Any]:
        if self.active_model_name == model_name:
            self.stop_server()
        target = MODELS_DIR / Path(model_name).name
        if target.is_file():
            target.unlink(missing_ok=True)
        part = MODELS_DIR / f"{Path(model_name).name}.part"
        part.unlink(missing_ok=True)
        self.db.remove_installed_model(model_name)
        self.db.delete_download(model_name)
        with self._downloads.lock:
            self._downloads.tasks.pop(model_name, None)
        return {"success": True, "models": self.list_downloaded_models()}

    # ------------------------------------------------------------------
    # Tier 2: Local "Compress & Run" Quantization Pipeline
    # ------------------------------------------------------------------
    def start_quantization_job(
        self,
        source_path: str,
        target_quant: str = "IQ3_M",
        imatrix_path: str = "",
        target_size_mb: int = 0,
        target_bpw: float = 0.0,
        delete_intermediate_fp16: bool = True,
        max_buffer_mb: int = 2048,
        preserve_quality: bool = True,
        auto_imatrix: bool = True,
        corpus_path: str = "",
    ) -> Dict[str, Any]:
        if not self._is_pro():
            return {
                "success": False,
                "pro_required": True,
                "message": "Local Quantization Lab is unavailable.",
            }

        src = Path(source_path).expanduser().resolve()
        if not src.exists():
            return {"success": False, "message": f"Source path not found: {src}"}

        counted = count_gguf_parameters(src, fallback_param_b=_estimate_param_b(src.name)) if src.is_file() else {"param_b": _estimate_param_b(src.name)}
        param_b = float(counted["param_b"] or _estimate_param_b(src.name))
        if src.is_dir():
            locked, lock_msg = ElzaineCompatibilityEngine.is_fp16_conversion_locked(param_b)
            if locked:
                return {"success": False, "safety_locked": True, "device_alert": True, "message": lock_msg}

        src_gb = (
            sum(f.stat().st_size for f in src.rglob("*") if f.is_file()) / BYTES_PER_GB
            if src.is_dir()
            else src.stat().st_size / BYTES_PER_GB
        )
        est_out_gb = param_b * 0.45
        disk_needed_gb = (src_gb if src.is_dir() else 0.0) + est_out_gb + 2.0
        _, free_disk_gb, _, _ = ElzaineCompatibilityEngine.get_vault_storage_gb()
        if free_disk_gb > 0 and disk_needed_gb > free_disk_gb:
            return {
                "success": False,
                "device_alert": True,
                "message": (
                    f"Insufficient disk space for compression: needs ~{disk_needed_gb:.1f} GB "
                    f"(incl. temp FP16 & 2 GB OS buffer), but only {free_disk_gb:.1f} GB is free."
                ),
            }

        quantize_bin = _find_binary("llama-quantize")
        if quantize_bin is None:
            return {
                "success": False,
                "message": (
                    "llama-quantize binary not found. Place llama.cpp release binaries inside "
                    f"{LLAMA_CPP_DIR} (or run python3 tools/fetch_llama_cpp.py)."
                ),
            }

        job_id = f"qjob-{int(time.time())}"
        out_name = f"{src.stem}-{target_quant}.gguf"
        out_path = MODELS_DIR / out_name
        state_file = MODELS_DIR / f".{out_name}.state"
        with self._quant.lock:
            self._quant.jobs[job_id] = {
                "job_id": job_id,
                "source": str(src),
                "output": str(out_path),
                "target_quant": target_quant,
                "status": "running",
                "progress_pct": 0.0,
                "log_tail": "Initializing quantization pipeline...",
            }

        t = threading.Thread(
            target=self._quant_worker,
            args=(
                job_id, src, out_path, state_file, quantize_bin, target_quant,
                imatrix_path, target_size_mb, target_bpw, delete_intermediate_fp16,
                max_buffer_mb, param_b, bool(preserve_quality), bool(auto_imatrix), str(corpus_path or ""),
            ),
            daemon=True,
        )
        t.start()
        return {"success": True, "job_id": job_id, "output": str(out_path)}

    def _quant_worker(
        self,
        job_id: str,
        src: Path,
        out_path: Path,
        state_file: Path,
        quantize_bin: Path,
        target_quant: str,
        imatrix_path: str,
        target_size_mb: int,
        target_bpw: float,
        delete_fp16: bool,
        max_buffer_mb: int,
        param_b: float,
        preserve_quality: bool = True,
        auto_imatrix: bool = True,
        corpus_path: str = "",
    ) -> None:
        intermediate_fp16: Optional[Path] = None
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            gguf_input = src
            if src.is_dir():
                converter = _find_binary("convert_hf_to_gguf.py")
                if converter is None:
                    raise FileNotFoundError(
                        "convert_hf_to_gguf.py not found in tools/llama-cpp/ or PATH."
                    )
                intermediate_fp16 = MODELS_DIR / f".tmp-{src.name}-f16.gguf"
                conv_cmd = [
                    os.environ.get("PYTHON", "python3"),
                    str(converter),
                    str(src),
                    "--outfile", str(intermediate_fp16),
                    "--outtype", "f16",
                ]
                with self._quant.lock:
                    self._quant.jobs[job_id]["log_tail"] = "Converting Safetensors -> FP16 GGUF (memory-mapped)..."
                proc = subprocess.run(conv_cmd, capture_output=True, text=True, check=False, creationflags=creation_flags)
                if proc.returncode != 0:
                    raise RuntimeError(f"Conversion failed: {proc.stderr[-400:]}")
                gguf_input = intermediate_fp16

            q_flags_supported = probe_binary_flags(quantize_bin)
            def _q_supports(flag: str) -> bool:
                return True if q_flags_supported is None else (flag in q_flags_supported)

            base_cmd = [str(quantize_bin)]
            active_corpus = Path(corpus_path).expanduser().resolve() if corpus_path and Path(corpus_path).expanduser().is_file() else CALIBRATION_CORPUS_PATH
            if imatrix_path and Path(imatrix_path).is_file():
                base_cmd.extend(["--imatrix", str(Path(imatrix_path).resolve())])
            elif (
                auto_imatrix
                and active_corpus.is_file()
                and target_quant.upper().startswith(("IQ2", "IQ3"))
            ):
                imatrix_bin = _find_binary("llama-imatrix")
                if imatrix_bin is not None:
                    corpus_hash = _compute_sha256(active_corpus)[:8]
                    cached_imatrix = MODELS_DIR / f".{gguf_input.stem}.{corpus_hash}.imatrix.dat"
                    if cached_imatrix.is_file():
                        base_cmd.extend(["--imatrix", str(cached_imatrix)])
                        with self._quant.lock:
                            self._quant.jobs[job_id]["log_tail"] = f"Reusing cached imatrix: {cached_imatrix.name}"
                    else:
                        with self._quant.lock:
                            self._quant.jobs[job_id]["log_tail"] = f"Calibrating imatrix with {active_corpus.name} (may take several minutes)..."
                        im_cmd = [
                            str(imatrix_bin),
                            "-m", str(gguf_input),
                            "-f", str(active_corpus),
                            "-o", str(cached_imatrix),
                            "--chunks", "16",
                        ]
                        try:
                            im_proc = subprocess.run(
                                im_cmd, capture_output=True, text=True, timeout=600, check=False, creationflags=creation_flags
                            )
                            if im_proc.returncode == 0 and cached_imatrix.is_file():
                                base_cmd.extend(["--imatrix", str(cached_imatrix)])
                            else:
                                logger.warning("Auto llama-imatrix failed (rc=%s); proceeding without imatrix.", im_proc.returncode)
                        except subprocess.TimeoutExpired:
                            cached_imatrix.unlink(missing_ok=True)
                            logger.warning("Auto llama-imatrix timed out (>600s); proceeding without imatrix.")
                else:
                    logger.info(
                        "Calibration corpus ready at %s (install llama-imatrix to auto-calibrate).",
                        active_corpus,
                    )

            if _q_supports("--max-buffer-size"):
                base_cmd.extend(["--max-buffer-size", str(max(256, int(max_buffer_mb)))])
            if _q_supports("--state-file"):
                base_cmd.extend(["--state-file", str(state_file)])

            hdr_meta = read_gguf_metadata(gguf_input)
            tensor_names = read_gguf_tensor_names(gguf_input)
            mp_flags: List[str] = []
            if preserve_quality and _q_supports("--tensor-type"):
                mp_flags = ElzaineCompatibilityEngine.get_mixed_precision_flags(
                    target_quant,
                    is_moe=bool(hdr_meta.get("is_moe", False)),
                    available_tensors=tensor_names if tensor_names else None,
                    preserve_quality=preserve_quality,
                )

            def _build_quant_cmd(extra_flags: List[str]) -> List[str]:
                c = list(base_cmd) + list(extra_flags)
                if target_size_mb > 0 and _q_supports("--target-size"):
                    c.extend(["--target-size", str(int(target_size_mb))])
                elif target_bpw > 0 and _q_supports("--target-bpw"):
                    c.extend(["--target-bpw", f"{float(target_bpw):.2f}"])
                c.extend([str(gguf_input), str(out_path), target_quant])
                return c

            def _run_quant(cmd_list: List[str]) -> Tuple[int, str]:
                with self._quant.lock:
                    self._quant.jobs[job_id]["log_tail"] = f"Running: {' '.join(cmd_list)}"
                proc = subprocess.Popen(
                    cmd_list,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    creationflags=creation_flags,
                )
                with self._quant.lock:
                    self._quant.procs[job_id] = proc
                tail_buf: List[str] = []
                pct_re = re.compile(r"\[\s*(\d+)\s*/\s*(\d+)\s*\]")
                if proc.stdout:
                    for line in proc.stdout:
                        clean = line.strip()
                        if clean:
                            tail_buf.append(clean)
                            if len(tail_buf) > 20:
                                tail_buf.pop(0)
                        m = pct_re.search(clean)
                        with self._quant.lock:
                            if m and int(m.group(2)) > 0:
                                self._quant.jobs[job_id]["progress_pct"] = round(
                                    (int(m.group(1)) / int(m.group(2))) * 100.0, 1
                                )
                            if clean:
                                self._quant.jobs[job_id]["log_tail"] = clean[-240:]
                return proc.wait(), "\n".join(tail_buf)

            rc, tail = _run_quant(_build_quant_cmd(mp_flags))
            if rc != 0 and mp_flags and any(k in tail.lower() for k in ("tensor-type", "unknown", "invalid", "unrecognized")):
                logger.warning("llama-quantize rejected --tensor-type; retrying uniformly without mixed-precision flags.")
                with self._quant.lock:
                    self._quant.jobs[job_id]["log_tail"] = "Retrying uniformly (binary rejected --tensor-type)..."
                rc, tail = _run_quant(_build_quant_cmd([]))
            if rc != 0:
                raise RuntimeError(f"llama-quantize exited with code {rc}: {tail[-240:]}")
            if not verify_gguf_magic(out_path, min_bytes=64 * 1024):
                raise RuntimeError("Quantized output failed GGUF verification.")

            state_file.unlink(missing_ok=True)
            size_gb = round(out_path.stat().st_size / BYTES_PER_GB, 2)
            self.db.upsert_installed_model(
                name=out_path.name,
                title=f"{src.stem} ({target_quant})",
                file_path=str(out_path),
                size_gb=size_gb,
                quant=target_quant,
                param_b=param_b,
            )
            with self._quant.lock:
                self._quant.jobs[job_id]["status"] = "completed"
                self._quant.jobs[job_id]["progress_pct"] = 100.0
                self._quant.jobs[job_id]["log_tail"] = f"Compressed to {out_path.name} ({size_gb:.2f} GB)"
        except Exception as err:
            logger.error("Quantization job %s failed: %s", job_id, err)
            with self._quant.lock:
                self._quant.jobs[job_id]["status"] = "error"
                self._quant.jobs[job_id]["log_tail"] = str(err)
        finally:
            if delete_fp16 and intermediate_fp16 and intermediate_fp16.is_file():
                intermediate_fp16.unlink(missing_ok=True)
            with self._quant.lock:
                self._quant.procs.pop(job_id, None)

    def get_quantization_jobs(self) -> List[Dict[str, Any]]:
        with self._quant.lock:
            return [dict(v) for v in self._quant.jobs.values()]

    # ------------------------------------------------------------------
    # Town-to-Neighborhood Layer Sharder (.elzpack) & Streaming Planner
    # ------------------------------------------------------------------
    def plan_streaming_for_model(
        self,
        filename: str,
        storage_profile: str = "nvme_gen3",
    ) -> Dict[str, Any]:
        from .layer_streamer import check_airllm_available, estimate_streaming_speed

        target = MODELS_DIR / Path(filename).name
        cat_match = next((m for m in HF_STRUCTURED_CATALOG if m["name"] == filename), None)
        param_b = float(cat_match["param_b"]) if cat_match and "param_b" in cat_match else _estimate_param_b(filename)
        if target.is_file():
            spec = gguf_to_arch_spec(target, fallback_param_b=param_b)
        else:
            sz = float(cat_match["size_gb"]) if cat_match else round(param_b * 0.58, 2)
            spec = infer_arch_spec(param_b=param_b, weight_gb=sz, name=filename, is_moe=bool(cat_match.get("is_moe", False)) if cat_match else False)
        est = estimate_streaming_speed(
            model_size_gb=spec.weight_gb,
            num_layers=spec.num_layers,
            storage_profile=storage_profile,
            is_moe=spec.is_moe,
        )
        est["offload"] = ElzaineCompatibilityEngine.compute_offload_flags(
            spec, ctx_size=2048, kv_cache_type="q4_0", streaming_mode=True
        )
        est["airllm"] = check_airllm_available()
        return est

    def shard_model_to_layers(self, source_path: str) -> Dict[str, Any]:
        """Splits a large GGUF file into bounded per-layer chunks (.elzpack) on SSD using <10 MB RAM."""
        from .layer_streamer import shard_gguf_to_layers

        if not self._is_pro():
            return {
                "success": False,
                "pro_required": True,
                "message": "Layer-by-Layer Sharder (.elzpack) is unavailable.",
            }
        src = Path(source_path).expanduser().resolve()
        if not src.is_file() or src.suffix.lower() != ".gguf":
            return {"success": False, "message": f"Select a valid .gguf file to shard: {src}"}

        src_gb = src.stat().st_size / BYTES_PER_GB
        _, free_disk_gb, _, _ = ElzaineCompatibilityEngine.get_vault_storage_gb()
        if free_disk_gb > 0 and free_disk_gb < 2.0:
            return {
                "success": False,
                "safety_blocked": True,
                "device_alert": True,
                "block_reason": "critical_low_disk",
                "message": (
                    f"Safety block: only {free_disk_gb:.2f} GB disk space is free (<2.0 GB OS safety margin). "
                    "Free up disk space before sharding."
                ),
            }
        if free_disk_gb > 0 and (src_gb + 2.0) > free_disk_gb:
            return {
                "success": False,
                "device_alert": True,
                "message": (
                    f"Not enough disk space to shard {src.name}: needs ~{src_gb + 2.0:.1f} GB "
                    f"(incl. 2 GB buffer), only {free_disk_gb:.1f} GB free."
                ),
            }

        out_dir = MODELS_DIR / f"{src.stem}.elzpack"
        try:
            manifest = shard_gguf_to_layers(src, out_dir)
            return {
                "success": True,
                "pack_dir": str(out_dir),
                "chunk_count": manifest["chunk_count"],
                "max_chunk_mb": manifest["max_chunk_mb"],
                "total_gb": manifest["total_gb"],
                "message": (
                    f"Sharded into {manifest['chunk_count']} layer chunks in {out_dir.name} "
                    f"(largest single chunk: {manifest['max_chunk_mb']} MB)."
                ),
            }
        except Exception as err:
            return {"success": False, "message": f"Sharding failed: {err}"}

    # ------------------------------------------------------------------
    # Managed llama-server Subprocess Lifecycle (Zero Leak)
    # ------------------------------------------------------------------
    def preflight_for_model(
        self,
        filename: str,
        ctx_size: Optional[int] = None,
        kv_cache_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        settings = self.db.get_all_settings()
        target = MODELS_DIR / Path(filename).name
        cat_match = next((m for m in HF_STRUCTURED_CATALOG if m["name"] == filename), None)
        param_b = float(cat_match["param_b"]) if cat_match and "param_b" in cat_match else _estimate_param_b(filename)
        if target.is_file():
            spec = gguf_to_arch_spec(target, fallback_param_b=param_b)
        else:
            size_gb = float(cat_match["size_gb"]) if cat_match else round(param_b * 0.58, 2)
            is_moe = bool(cat_match.get("is_moe", False)) if cat_match else False
            spec = infer_arch_spec(param_b=param_b, weight_gb=size_gb, name=filename, is_moe=is_moe)

        eff_ctx = int(ctx_size or settings.get("n_ctx") or ElzaineCompatibilityEngine.default_ctx_size())
        eff_kv = str(kv_cache_type or settings.get("kv_cache_type") or "q8_0")
        pf = ElzaineCompatibilityEngine.preflight_check(
            spec, ctx_size=eff_ctx, kv_cache_type=eff_kv, is_pro=self._is_pro()
        )
        pf["device_check"] = ElzaineCompatibilityEngine.assess_device_capability(
            spec, ctx_size=eff_ctx, kv_cache_type=eff_kv, is_pro=self._is_pro()
        )
        return pf

    def get_runtime_status(self) -> Dict[str, Any]:
        """Reports bundled llama.cpp binary status, probed flags, and prompt cache usage."""
        srv = _find_binary("llama-server")
        qnt = _find_binary("llama-quantize")
        imx = _find_binary("llama-imatrix")
        srv_flags = sorted(probe_binary_flags(srv) or [])
        return {
            "llama_cpp_dir": str(LLAMA_CPP_DIR),
            "llama_server_found": srv is not None,
            "llama_server_path": str(srv) if srv else "",
            "llama_quantize_found": qnt is not None,
            "llama_imatrix_found": imx is not None,
            "probed_server_flags_count": len(srv_flags),
            "supports_ot": "-ot" in srv_flags if srv_flags else None,
            "supports_slot_cache": "--slot-save-path" in srv_flags if srv_flags else None,
            "supports_draft": "--model-draft" in srv_flags if srv_flags else None,
            "prompt_cache_mb": get_prompt_cache_size_mb(),
            "prompt_cache_cap_mb": PROMPT_CACHE_MAX_MB,
            "fetch_hint": "python3 tools/fetch_llama_cpp.py",
        }

    def _find_local_draft_model(self, target_path: Path) -> Tuple[str, float]:
        """
        Finds an already-downloaded tiny same-family draft GGUF whose architecture
        AND vocab_size match the target model, returning (path, actual_reserve_gb).
        """
        suggestion = ElzaineCompatibilityEngine.suggest_draft_model(target_path.name)
        if not suggestion:
            return "", 0.0
        target_meta = read_gguf_metadata(target_path)
        t_arch = str(target_meta.get("architecture", "")) if target_meta.get("valid") else ""
        t_vocab = int(target_meta.get("vocab_size", 0) or 0) if target_meta.get("valid") else 0
        tokens = [t.strip().lower() for t in suggestion["match_tokens"].split(",") if t.strip()]
        for g in sorted(MODELS_DIR.glob("*.gguf")):
            if g.name == target_path.name:
                continue
            low = g.name.lower()
            size_bytes = g.stat().st_size
            if any(tok in low for tok in tokens) and size_bytes <= int(2.2 * BYTES_PER_GB):
                d_meta = read_gguf_metadata(g)
                if d_meta.get("valid") and t_arch:
                    if str(d_meta.get("architecture", "")) != t_arch:
                        continue
                    d_vocab = int(d_meta.get("vocab_size", 0) or 0)
                    if t_vocab > 0 and d_vocab > 0 and d_vocab != t_vocab:
                        continue
                reserve_gb = round((size_bytes / BYTES_PER_GB) + 0.15, 2)
                return str(g), reserve_gb
        return "", 0.0

    def load_model(
        self,
        filename: str,
        ctx_size: Optional[int] = None,
        kv_cache_type: Optional[str] = None,
        dual_gpu_split: bool = False,
        tensor_split: str = "",
        force_load: bool = False,
        streaming_mode: bool = False,
    ) -> Dict[str, Any]:
        """
        Fair hardware-respecting runtime rules:
          - Free users: NO parameter cap! Can run ANY model size (even 50B+) natively
            IF it fits unoptimized (f16 KV, no MoE offload, no Quant/SSD/Cache/Speculative opt).
            Blocked ONLY if unoptimized memory exceeds current safe system capacity.
          - Pro users: NEVER blocked; unlocks full RAM/KV/MoE/SSD/Speculative/Cache/OOM-ladder
            optimizations, warns explicitly on >50B or capacity exceedance, and lowers process
            priority when running over capacity so the desktop stays responsive.
        """
        target = MODELS_DIR / Path(filename).name
        if not target.is_file():
            return {"success": False, "message": f"Model file not found on disk: {target.name}. Download it first."}

        counted = count_gguf_parameters(target, fallback_param_b=_estimate_param_b(target.name))
        param_b = float(counted["param_b"])
        is_pro = self._is_pro()
        settings = self.db.get_all_settings()
        eff_ctx = int(ctx_size or settings.get("n_ctx") or ElzaineCompatibilityEngine.default_ctx_size())
        kv_quality_mode = str(settings.get("kv_quality_mode") or "balanced")
        spec_mode = str(settings.get("speculative_mode") or "auto").lower()

        if is_pro:
            eff_kv = str(kv_cache_type or settings.get("kv_cache_type") or "q8_0")
        else:
            # Free tier never uses RAM/KV compression optimization
            eff_kv = "f16"
            streaming_mode = False

        spec = gguf_to_arch_spec(target, fallback_param_b=param_b)
        pf = ElzaineCompatibilityEngine.preflight_check(
            spec,
            ctx_size=eff_ctx,
            kv_cache_type=eff_kv,
            is_pro=is_pro,
            free_unoptimized=(not is_pro),
            kv_quality_mode=kv_quality_mode,
        )
        dc = ElzaineCompatibilityEngine.assess_device_capability(
            spec, ctx_size=eff_ctx, kv_cache_type=eff_kv, is_pro=is_pro
        )
        pf["device_check"] = dc

        # Hard OS/Hardware Stability Safety Gate (applies to BOTH Free and Pro!)
        safety = ElzaineCompatibilityEngine.assess_safety_block(
            spec,
            ctx_size=eff_ctx,
            kv_cache_type=eff_kv,
            streaming_mode=streaming_mode,
        )
        warnings: List[str] = []
        if safety["blocked"]:
            # Safe Pro UX: if user clicked normal Load (not forcing direct RAM overload) and read-only
            # SSD Layer Streaming is physically safe (<=2 layers fit + >=2 GB disk), switch to streaming.
            if (
                is_pro
                and not force_load
                and not streaming_mode
                and safety["block_reason"] == "exceeds_physical_ceiling"
                and safety["recommended_action"] == "ssd_streaming"
            ):
                stream_safety = ElzaineCompatibilityEngine.assess_safety_block(
                    spec, ctx_size=eff_ctx, kv_cache_type="q4_0", streaming_mode=True
                )
                if not stream_safety["blocked"]:
                    streaming_mode = True
                    warnings.append(
                        "Direct in-memory load blocked for stability; automatically switched to safe read-only SSD Layer Streaming (~2 layers in RAM)."
                    )
                    safety = stream_safety

        if safety["blocked"]:
            return {
                "success": False,
                "safety_blocked": True,
                "blocked_by_safety": True,
                "force_load_allowed": False,
                "block_reason": safety["block_reason"],
                "recommended_action": safety["recommended_action"],
                "safety": safety,
                "real_param_b": param_b,
                "param_source": counted["source"],
                "preflight": pf,
                "device_check": dc,
                "message": safety["message"],
            }

        # Free users: NO 9B cap — blocked ONLY if model exceeds raw unoptimized system capacity
        if not is_pro and not pf["fits"]:
            return {
                "success": False,
                "blocked_by_capacity": True,
                "needs_pro_ram_opt": True,
                "preflight_blocked": True,
                "real_param_b": param_b,
                "param_source": counted["source"],
                "preflight": pf,
                "device_check": dc,
                "message": (
                    f"Cannot run {target.name} natively on Free without RAM optimization. "
                    f"{pf['message']}"
                ),
            }

        # Gather explicit honest warnings
        if counted.get("uncertain_size"):
            warnings.append(
                f"Header unreadable/corrupted; estimated size as ~{param_b:.1f}B ({counted['source']})."
            )

        exceeds_pro_recommended = param_b > PRO_RECOMMENDED_MAX_PARAM_B
        exceeds_system_capacity = (not pf["fits"]) or (dc["alert_level"] in ("disk_streaming", "unsupported", "needs_compression"))
        deficit_gb = float(pf.get("deficit_gb", 0.0) or 0.0)
        risk_level = "low"
        if exceeds_pro_recommended:
            risk_level = "high"
            warnings.append(
                f"Exceeds the recommended {PRO_RECOMMENDED_MAX_PARAM_B:.0f}B desktop tier "
                f"(detected {param_b:.1f}B actual parameters). Expect slower responses or heavy RAM/SSD usage."
            )
        if is_pro and exceeds_system_capacity:
            risk_level = "critical" if (deficit_gb > 2.0 or dc.get("alert_level") in ("disk_streaming", "unsupported")) else "high"
            warnings.append(dc["summary"])
            if risk_level == "critical":
                warnings.append("Running at lowered OS process priority to keep your desktop responsive; use Stop if swapping heavily.")
            if not streaming_mode and dc.get("alert_level") == "disk_streaming":
                streaming_mode = True
                warnings.append("Automatically switched to SSD Layer Streaming (--no-warmup, q4_0 KV, 2K ctx).")

        draft_path, draft_reserve_gb = ("", 0.0)
        if is_pro and spec_mode != "off":
            draft_path, draft_reserve_gb = self._find_local_draft_model(target)
        if is_pro:
            SLOT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            prune_prompt_cache()
            slot_dir = str(SLOT_CACHE_DIR)
        else:
            slot_dir = ""

        server_bin = _find_binary("llama-server")
        supported_flags = probe_binary_flags(server_bin)
        if server_bin is None:
            computed = ElzaineCompatibilityEngine.compute_offload_flags(
                spec,
                ctx_size=eff_ctx,
                kv_cache_type=eff_kv,
                dual_gpu_split=bool(dual_gpu_split and is_pro),
                tensor_split=tensor_split or str(settings.get("tensor_split", "")),
                streaming_mode=streaming_mode,
                surgical_moe=bool(is_pro and spec.is_moe),
                draft_model_path=draft_path,
                draft_reserve_gb=draft_reserve_gb if draft_path else None,
                speculative_enabled=(is_pro and spec_mode != "off"),
                slot_cache_dir=slot_dir,
                free_unoptimized=(not is_pro),
                kv_quality_mode=kv_quality_mode,
                supported_flags=supported_flags,
            )
            if computed.get("kv_warning"):
                warnings.append(computed["kv_warning"])
            if computed.get("draft_skipped_reason"):
                warnings.append(computed["draft_skipped_reason"])
            return {
                "success": False,
                "missing_runtime": True,
                "preflight": pf,
                "device_check": dc,
                "offload": computed,
                "warnings": warnings,
                "risk_level": risk_level,
                "confirm_recommended": risk_level == "critical",
                "real_param_b": param_b,
                "param_source": counted["source"],
                "exceeds_pro_recommended": exceeds_pro_recommended,
                "exceeds_system_capacity": exceeds_system_capacity,
                "free_unoptimized": (not is_pro),
                "message": (
                    f"llama-server binary not found. Place llama.cpp release binaries in {LLAMA_CPP_DIR} "
                    "(or run python3 tools/fetch_llama_cpp.py). Computed flags: " + computed["cli_preview"]
                ),
            }

        # Always stop prior child llama-server before loading new model (zero VRAM/RAM leak)
        self.stop_server()

        use_dual = bool(dual_gpu_split and is_pro)
        t_split = tensor_split or str(settings.get("tensor_split", ""))
        raw_attempts = (
            [
                {"ctx": eff_ctx, "kv_k": eff_kv, "kv_v": None, "stream": streaming_mode, "penalty": 0, "draft": draft_path, "label": "optimal"},
                {"ctx": eff_ctx, "kv_k": "q8_0", "kv_v": "q4_0", "stream": streaming_mode, "penalty": 4, "draft": draft_path, "label": "asymmetric-kv+step-down"},
                {"ctx": min(eff_ctx, 4096), "kv_k": "q4_0", "kv_v": "q4_0", "stream": streaming_mode, "penalty": 8, "draft": "", "label": "q4-kv-no-draft"},
                {"ctx": 2048, "kv_k": "q4_0", "kv_v": "q4_0", "stream": True, "penalty": 12, "draft": "", "label": "ssd-stream-fallback"},
            ]
            if is_pro
            else [{"ctx": eff_ctx, "kv_k": "f16", "kv_v": "f16", "stream": False, "penalty": 0, "draft": "", "label": "native-unoptimized"}]
        )

        # Deduplicate mathematically identical attempt configurations to avoid wasting retry seconds
        seen_sigs: set[Tuple[Any, ...]] = set()
        attempts: List[Dict[str, Any]] = []
        for a in raw_attempts:
            sig = (a["ctx"], a["kv_k"], a["kv_v"] or a["kv_k"], a["stream"], a["penalty"], bool(a["draft"]))
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                attempts.append(a)

        last_err = ""
        stripped_flags: set[str] = set()
        low_priority = bool(is_pro and exceeds_system_capacity)
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if os.name == "nt":
            creation_flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            if low_priority:
                creation_flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)

        preexec = (lambda: os.nice(10)) if (low_priority and os.name != "nt" and hasattr(os, "nice")) else None
        unknown_flag_re = re.compile(r"(?:unknown|unrecognized|invalid)\s+(?:argument|option|flag)[:\s]+['\"]?(--?[a-zA-Z0-9_-]+)", re.IGNORECASE)

        for attempt in attempts:
            eff_supported = (supported_flags - stripped_flags) if supported_flags is not None else None
            offload = ElzaineCompatibilityEngine.compute_offload_flags(
                spec,
                ctx_size=attempt["ctx"],
                kv_cache_type=attempt["kv_k"],
                kv_cache_type_v=attempt["kv_v"],
                dual_gpu_split=use_dual,
                tensor_split=t_split,
                streaming_mode=attempt["stream"],
                surgical_moe=bool(is_pro and spec.is_moe and not attempt["stream"]),
                draft_model_path=attempt["draft"],
                draft_reserve_gb=draft_reserve_gb if attempt["draft"] else None,
                speculative_enabled=(is_pro and spec_mode != "off"),
                slot_cache_dir=slot_dir,
                gpu_layer_penalty=attempt["penalty"],
                free_unoptimized=(not is_pro),
                kv_quality_mode=kv_quality_mode,
                supported_flags=eff_supported,
            )
            # Also drop any flag previously identified as rejected by stderr even if probe returned None
            clean_flags = _strip_cli_flags(offload["flags"], stripped_flags) if stripped_flags else offload["flags"]
            port = _find_free_port(18080)
            cmd = [
                str(server_bin),
                "-m", str(target),
                "--host", "127.0.0.1",
                "--port", str(port),
                *clean_flags,
            ]

            with self._server_lock:
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        text=True,
                        start_new_session=(os.name != "nt"),
                        preexec_fn=preexec,
                        creationflags=creation_flags,
                    )
                except OSError as err:
                    return {"success": False, "message": f"Failed to start llama-server: {err}"}

                self._server_proc = proc
                self._server_port = port
                self.active_model_name = target.name
                self.active_model_path = target
                self.active_offload_info = offload

            # Adaptive deadline: 20s fast-fail for normal attempts, 45s only for SSD streaming
            timeout_s = 45.0 if attempt["stream"] else 20.0
            deadline = time.monotonic() + timeout_s
            health_url = f"http://127.0.0.1:{port}/health"
            exited_early = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    try:
                        if proc.stderr:
                            last_err = proc.stderr.read()[-500:]
                    except Exception:
                        pass
                    self.stop_server()
                    exited_early = True
                    break
                try:
                    with urllib.request.urlopen(health_url, timeout=1.0) as r:
                        if r.status == 200:
                            if offload.get("kv_warning"):
                                warnings.append(offload["kv_warning"])
                            if offload.get("draft_skipped_reason"):
                                warnings.append(offload["draft_skipped_reason"])
                            auto_healed_from = None
                            auto_healed_to = None
                            if attempt["label"] not in ("optimal", "native-unoptimized"):
                                auto_healed_from = {"ctx_size": eff_ctx, "kv_cache_type": eff_kv}
                                auto_healed_to = {"ctx_size": offload["ctx_size"], "kv_cache_type": offload["kv_cache_type"], "mode": attempt["label"]}
                                warnings.append(
                                    f"Auto-healed launch: {eff_ctx} ctx / {eff_kv} → {offload['ctx_size']} ctx / {offload['kv_cache_type']} ({attempt['label']})."
                                )
                            return {
                                "success": True,
                                "message": f"Loaded {target.name} ({offload['offload_mode']}, {attempt['label']}).",
                                "port": port,
                                "offload": offload,
                                "preflight": pf,
                                "device_check": dc,
                                "warnings": warnings,
                                "risk_level": risk_level,
                                "auto_healed_from": auto_healed_from,
                                "auto_healed_to": auto_healed_to,
                                "exceeds_pro_recommended": exceeds_pro_recommended,
                                "exceeds_system_capacity": exceeds_system_capacity,
                            }
                except Exception:
                    time.sleep(0.35)

            if not exited_early:
                if offload.get("kv_warning"):
                    warnings.append(offload["kv_warning"])
                return {
                    "success": True,
                    "message": f"Started llama-server for {target.name} (warming up on port {port}).",
                    "port": port,
                    "offload": offload,
                    "preflight": pf,
                    "device_check": dc,
                    "warnings": warnings,
                    "risk_level": risk_level,
                    "exceeds_pro_recommended": exceeds_pro_recommended,
                    "exceeds_system_capacity": exceeds_system_capacity,
                }

            # Fast flag-strip check before burning next retry step
            bad_m = unknown_flag_re.search(last_err)
            if bad_m:
                bad_flag = bad_m.group(1)
                stripped_flags.add(bad_flag)
                warnings.append(f"Binary did not recognize {bad_flag}; stripped automatically.")
            else:
                warnings.append(f"Attempt '{attempt['label']}' exited early; retrying safer memory config...")

        return {
            "success": False,
            "warnings": warnings,
            "message": f"llama-server exited across all auto-recovery attempts: {last_err}",
        }

    def stop_server(self) -> Dict[str, Any]:
        """Cleanly terminates child llama-server process tree so zero VRAM/RAM leaks occur."""
        with self._server_lock:
            proc = self._server_proc
            self._server_proc = None
            self._server_port = 0
            self.active_model_name = ""
            self.active_model_path = None
            self.active_offload_info = {}

        if proc is None:
            return {"success": True, "stopped": False}

        try:
            if proc.poll() is None:
                if os.name != "nt":
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    if os.name != "nt":
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        proc.kill()
                    proc.wait(timeout=2.0)
        except Exception as err:
            logger.debug("Error terminating llama-server: %s", err)
        return {"success": True, "stopped": True}

    def get_server_status(self) -> Dict[str, Any]:
        with self._server_lock:
            running = self._server_proc is not None and self._server_proc.poll() is None
            return {
                "running": running,
                "active_model": self.active_model_name if running else "",
                "port": self._server_port if running else 0,
                "offload": self.active_offload_info if running else {},
                "llama_server_found": _find_binary("llama-server") is not None,
                "llama_quantize_found": _find_binary("llama-quantize") is not None,
                "api_proxy_running": self._api_proxy_server is not None,
                "api_proxy_port": self._api_proxy_port,
            }

    # ------------------------------------------------------------------
    # Real Inference via Managed llama-server /v1/chat/completions
    # ------------------------------------------------------------------
    def generate_response(
        self,
        prompt: str,
        profession: str = "general",
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Dict[str, Any]:
        clean_prompt = str(prompt).strip()
        if not clean_prompt:
            return {"success": False, "text": "Please enter a prompt."}

        status = self.get_server_status()
        if not status["running"]:
            return {
                "success": False,
                "no_model_loaded": True,
                "text": (
                    "No model is currently running in llama-server. "
                    "Download a GGUF model from All Models and click Load to start local inference."
                ),
            }

        sys_prompt = PROFESSION_PROMPTS.get(profession.lower(), PROFESSION_PROMPTS["general"])
        payload = json.dumps(
            {
                "model": self.active_model_name,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": clean_prompt},
                ],
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "cache_prompt": bool(self._is_pro()),
                "stream": False,
            }
        ).encode("utf-8")

        url = f"http://127.0.0.1:{status['port']}/v1/chat/completions"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                reply = str(body["choices"][0]["message"]["content"])
                if self.db.get_all_settings().get("auto_save_history", True):
                    self.db.append_chat(
                        user_msg=clean_prompt,
                        assistant_msg=reply,
                        profession=profession,
                        model_name=self.active_model_name,
                    )
                return {
                    "success": True,
                    "text": reply,
                    "usage": body.get("usage", {}),
                    "model": self.active_model_name,
                }
        except Exception as err:
            logger.error("Inference request failed: %s", err)
            return {"success": False, "text": f"llama-server inference error: {err}"}

    # ------------------------------------------------------------------
    # Local OpenAI-Compatible API Server (VS Code / Cursor)
    # ------------------------------------------------------------------
    def toggle_openai_api_server(self, enable: bool, port: int = 8080) -> Dict[str, Any]:
        if enable and not self._is_pro():
            return {
                "success": False,
                "pro_required": True,
                "message": "Local OpenAI-Compatible API Server is unavailable.",
            }
        if not enable:
            self._stop_api_proxy()
            self.db.set_setting("api_server_enabled", False)
            return {"success": True, "running": False, "message": "Local API server stopped."}

        self._stop_api_proxy()
        engine = self

        class _ProxyHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path.rstrip("/") == "/v1/models":
                    models = [
                        {"id": m["name"], "object": "model", "owned_by": "elzaine-local"}
                        for m in engine.list_downloaded_models()
                    ]
                    self._send_json(200, {"object": "list", "data": models})
                elif self.path.rstrip("/") == "/health":
                    self._send_json(200, {"status": "ok", "backend": engine.get_server_status()})
                else:
                    self._send_json(404, {"error": "Not found"})

            def do_POST(self) -> None:  # noqa: N802
                if self.path.rstrip("/") != "/v1/chat/completions":
                    self._send_json(404, {"error": "Not found"})
                    return
                st = engine.get_server_status()
                if not st["running"]:
                    self._send_json(503, {"error": {"message": "No model loaded in Elzaine AI"}})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length)
                upstream_url = f"http://127.0.0.1:{st['port']}/v1/chat/completions"
                req = urllib.request.Request(
                    upstream_url,
                    data=raw_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=180.0) as resp:
                        data = resp.read()
                        self.send_response(resp.status)
                        self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                except Exception as err:
                    self._send_json(502, {"error": {"message": str(err)}})

        try:
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", int(port)), _ProxyHandler)
            self._api_proxy_server = srv
            self._api_proxy_port = int(srv.server_address[1])
            self._api_proxy_thread = threading.Thread(target=srv.serve_forever, daemon=True)
            self._api_proxy_thread.start()
            self.db.update_settings({"api_server_enabled": True, "api_server_port": self._api_proxy_port})
            return {
                "success": True,
                "running": True,
                "port": self._api_proxy_port,
                "endpoint": f"http://127.0.0.1:{self._api_proxy_port}/v1",
                "message": f"OpenAI-compatible API live at http://127.0.0.1:{self._api_proxy_port}/v1",
            }
        except OSError as err:
            return {"success": False, "message": f"Could not bind port {port}: {err}"}

    def _stop_api_proxy(self) -> None:
        if self._api_proxy_server is not None:
            try:
                self._api_proxy_server.shutdown()
                self._api_proxy_server.server_close()
            except Exception:
                pass
            self._api_proxy_server = None
            self._api_proxy_port = 0

    def shutdown(self) -> None:
        """Clean exit hook: cancels quant jobs, stops API proxy, and kills llama-server."""
        self._stop_api_proxy()
        with self._quant.lock:
            for p in list(self._quant.procs.values()):
                try:
                    p.terminate()
                except Exception:
                    pass
            self._quant.procs.clear()
        self.stop_server()
