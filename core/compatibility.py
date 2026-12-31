"""
Elzaine AI v0.0.4 — Hardware Telemetry, Memory Budget & Quantization Optimizer
===============================================================================
Provides real (zero-mock) hardware discovery, 1 Hz telemetry snapshots,
exact KV-cache byte math, Pre-Flight RAM Guard with top-5 RAM-hungry processes,
16 GB RAM safety lock, smart quant selection, and Dense/MoE llama-server flags.
"""

from dataclasses import dataclass
import logging
import math
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from . import MODELS_DIR

try:
    import psutil  # type: ignore
except ImportError:
    psutil = None

try:
    import pynvml  # type: ignore
    NVML_AVAILABLE = True
except ImportError:
    pynvml = None
    NVML_AVAILABLE = False

try:
    import winreg  # type: ignore
except ImportError:
    winreg = None

logger = logging.getLogger("elzaine.compatibility")

BYTES_PER_GB: float = float(1024 ** 3)
BYTES_PER_MB: float = float(1024 ** 2)

# Memory safety constants (from v0.0.4 spec)
VRAM_HEADROOM_GB: float = 0.75
RAM_HEADROOM_GB: float = 2.50
COMPUTE_BUFFER_GB: float = 1.50

# Exact KV-cache element byte sizes (effective bytes/element incl. block scales)
KV_BYTES_PER_ELEM: Dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}

# Approximate GB per billion parameters per quantization format
QUANT_GB_PER_B: Dict[str, float] = {
    "F16": 2.0,
    "Q8_0": 1.06,
    "Q6_K": 0.82,
    "Q5_K_M": 0.72,
    "Q4_K_M": 0.58,
    "IQ4_XS": 0.53,
    "Q3_K_M": 0.48,
    "IQ3_M": 0.42,
    "IQ3_XS": 0.38,
    "IQ2_M": 0.32,
    "IQ2_XS": 0.29,
    "IQ2_XXS": 0.25,
}

# Preferred order from highest fidelity to tightest compression
QUANT_PRIORITY: List[str] = [
    "Q4_K_M",
    "IQ4_XS",
    "IQ3_M",
    "IQ3_XS",
    "IQ2_M",
    "IQ2_XXS",
]


@dataclass
class ModelArchSpec:
    """Architecture metadata used for exact KV-cache and offloading math."""

    param_b: float = 7.0
    weight_gb: float = 4.5
    num_layers: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    expert_count: int = 0
    active_experts: int = 0
    architecture: str = "llama"
    quant: str = "Q4_K_M"
    native_ctx: int = 32768

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 1


def infer_arch_spec(
    param_b: float = 7.0,
    weight_gb: float = 4.5,
    name: str = "",
    is_moe: bool = False,
) -> ModelArchSpec:
    """Infers sensible layer/KV-head defaults when a GGUF file isn't local yet."""
    lower = name.lower()
    detected_moe = is_moe or any(
        tok in lower for tok in ("moe", "mixtral", "8x7b", "8x22b", "a3b", "a2.4b", "v2-lite")
    )
    if param_b >= 45:
        layers, kv_heads, head_dim = 64, 8, 128
    elif param_b >= 28:
        layers, kv_heads, head_dim = (48, 4, 128) if detected_moe else (64, 8, 128)
    elif param_b >= 20:
        layers, kv_heads, head_dim = 40, 8, 128
    elif param_b >= 12:
        layers, kv_heads, head_dim = 40, 8, 128
    elif param_b >= 6.5:
        layers, kv_heads, head_dim = 32, 8, 128 if "7b" not in lower else 128
    elif param_b >= 3.0:
        layers, kv_heads, head_dim = 28, 8, 128
    else:
        layers, kv_heads, head_dim = 22, 4, 64

    return ModelArchSpec(
        param_b=max(param_b, 0.1),
        weight_gb=max(weight_gb, 0.05),
        num_layers=layers,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        expert_count=8 if detected_moe else 0,
        active_experts=2 if detected_moe else 0,
    )


class _TelemetryState:
    last_net_bytes: Optional[Tuple[int, int]] = None
    last_net_time: float = 0.0
    last_cpu_times: Optional[Tuple[int, int]] = None
    non_nvidia_adapters: List[str] = []
    nvml_ready: bool = False


def _discover_display_adapters() -> List[str]:
    """Discovers real non-NVIDIA display adapters without hardcoding fake models."""
    adapters: List[str] = []
    system = platform.system()

    if system == "Windows" and winreg is not None:
        reg_path = (
            r"SYSTEM\CurrentControlSet\Control\Class"
            r"\{4d36e968-e325-11ce-bfc1-08002be10318}"
        )
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, reg_path) as base_key:
                for idx in range(16):
                    try:
                        with winreg.OpenKey(base_key, f"{idx:04d}") as sub_key:
                            desc, _ = winreg.QueryValueEx(sub_key, "DriverDesc")
                            clean = str(desc).strip()
                            if clean and "microsoft basic" not in clean.lower() and clean not in adapters:
                                adapters.append(clean)
                    except OSError:
                        continue
        except OSError:
            pass
    elif system == "Linux":
        if shutil.which("lspci"):
            try:
                proc = subprocess.run(
                    ["lspci"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                for line in proc.stdout.splitlines():
                    low = line.lower()
                    if any(k in low for k in ("vga compatible", "3d controller", "display controller")):
                        parts = line.split(":", 2)
                        name = parts[-1].strip() if len(parts) >= 3 else line.strip()
                        if name and name not in adapters:
                            adapters.append(name)
            except Exception:
                pass
    return adapters


def _init_telemetry() -> None:
    if psutil is not None:
        try:
            psutil.cpu_percent(interval=None)
            io = psutil.net_io_counters()
            _TelemetryState.last_net_bytes = (io.bytes_recv, io.bytes_sent)
            _TelemetryState.last_net_time = time.monotonic()
        except Exception:
            pass
    else:
        _TelemetryState.last_cpu_times = _read_proc_cpu_times()
        _TelemetryState.last_net_bytes = _read_proc_net_bytes()
        _TelemetryState.last_net_time = time.monotonic()

    if NVML_AVAILABLE and pynvml is not None:
        try:
            pynvml.nvmlInit()
            _TelemetryState.nvml_ready = True
        except Exception:
            _TelemetryState.nvml_ready = False

    _TelemetryState.non_nvidia_adapters = _discover_display_adapters()


def _read_proc_meminfo() -> Tuple[float, float]:
    """Pure-Python Linux /proc/meminfo fallback returning (total_gb, avail_gb)."""
    meminfo: Dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    meminfo[parts[0].rstrip(":")] = int(parts[1]) * 1024
        total = meminfo.get("MemTotal", 0)
        avail = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
        if total > 0:
            return round(total / BYTES_PER_GB, 2), round(avail / BYTES_PER_GB, 2)
    except OSError:
        pass
    return 0.0, 0.0


def _read_proc_cpu_times() -> Optional[Tuple[int, int]]:
    try:
        with open("/proc/stat", "r", encoding="utf-8") as f:
            first = f.readline().split()
        if first and first[0] == "cpu":
            vals = [int(v) for v in first[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            return idle, total
    except (OSError, ValueError):
        pass
    return None


def _read_proc_cpu_freq_ghz() -> float:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("cpu MHz"):
                    mhz = float(line.split(":", 1)[1].strip())
                    return round(mhz / 1000.0, 2)
    except (OSError, ValueError):
        pass
    return 0.0


def _read_proc_net_bytes() -> Optional[Tuple[int, int]]:
    try:
        rx, tx = 0, 0
        with open("/proc/net/dev", "r", encoding="utf-8") as f:
            for line in f.readlines()[2:]:
                if ":" not in line:
                    continue
                iface, rest = line.split(":", 1)
                if iface.strip() == "lo":
                    continue
                cols = rest.split()
                if len(cols) >= 9:
                    rx += int(cols[0])
                    tx += int(cols[8])
        return rx, tx
    except (OSError, ValueError):
        pass
    return None


def _format_speed(bytes_sec: float) -> str:
    val = max(bytes_sec, 0.0)
    if val >= BYTES_PER_MB:
        return f"{val / BYTES_PER_MB:.1f} MB/s"
    return f"{val / 1024.0:.1f} KB/s"


_init_telemetry()


class ElzaineCompatibilityEngine:
    """Real-time hardware monitor, memory budget calculator, and offload planner."""

    # ------------------------------------------------------------------
    # Live Hardware Probes
    # ------------------------------------------------------------------
    @staticmethod
    def get_system_ram_gb() -> Tuple[float, float]:
        """Returns (total_ram_gb, available_ram_gb)."""
        if psutil is not None:
            try:
                mem = psutil.virtual_memory()
                return (
                    round(mem.total / BYTES_PER_GB, 2),
                    round(mem.available / BYTES_PER_GB, 2),
                )
            except Exception as err:
                logger.debug("psutil RAM read failed: %s", err)
        return _read_proc_meminfo()

    @classmethod
    def get_memory_metrics(cls) -> Dict[str, Any]:
        total_gb, avail_gb = cls.get_system_ram_gb()
        used_gb = round(max(total_gb - avail_gb, 0.0), 2)
        pct = round((used_gb / total_gb) * 100.0, 1) if total_gb > 0 else 0.0
        safe_ram_gb = round(max(0.0, avail_gb - RAM_HEADROOM_GB), 2)
        return {
            "total_ram": total_gb,
            "total_ram_str": f"{total_gb:.1f} GB",
            "free_ram": avail_gb,
            "free_ram_str": f"{avail_gb:.1f} GB",
            "used_ram": used_gb,
            "used_ram_str": f"{used_gb:.1f} GB",
            "safe_ram": safe_ram_gb,
            "safe_ram_str": f"{safe_ram_gb:.1f} GB",
            "ram_percent": pct,
            "ram_percent_str": f"{pct:.1f}%",
        }

    @staticmethod
    def get_cpu_metrics() -> Dict[str, Any]:
        cores = os.cpu_count() or 1
        pct = 0.0
        freq_ghz = 0.0

        if psutil is not None:
            try:
                pct = round(float(psutil.cpu_percent(interval=None)), 1)
                freq = psutil.cpu_freq()
                if freq and freq.current:
                    raw = float(freq.current)
                    freq_ghz = round(raw / 1000.0 if raw > 100.0 else raw, 2)
            except Exception:
                pass
        else:
            cur = _read_proc_cpu_times()
            prev = _TelemetryState.last_cpu_times
            if cur and prev and cur[1] > prev[1]:
                d_idle = cur[0] - prev[0]
                d_total = cur[1] - prev[1]
                pct = round(max(0.0, min(100.0, (1.0 - d_idle / d_total) * 100.0)), 1)
            _TelemetryState.last_cpu_times = cur
            freq_ghz = _read_proc_cpu_freq_ghz()

        return {
            "cpu_percent": pct,
            "cpu_percent_str": f"{pct:.1f}%",
            "cpu_freq_ghz": freq_ghz,
            "cpu_freq_str": f"{freq_ghz:.2f} GHz" if freq_ghz > 0 else "N/A",
            "cpu_cores": cores,
            "cpu_cores_str": f"{cores} Cores",
        }

    @staticmethod
    def get_gpu_metrics() -> Dict[str, Any]:
        """Returns real GPU list, free/total VRAM, and formatted multi-GPU string."""
        gpus: List[Dict[str, Any]] = []
        total_vram_gb = 0.0
        free_vram_gb = 0.0
        has_nvidia = False

        if _TelemetryState.nvml_ready and pynvml is not None:
            try:
                count = pynvml.nvmlDeviceGetCount()
                for idx in range(count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                    raw_name = pynvml.nvmlDeviceGetName(handle)
                    name = (
                        raw_name.decode("utf-8", errors="replace")
                        if isinstance(raw_name, bytes)
                        else str(raw_name)
                    )
                    short_name = (
                        name.replace("NVIDIA GeForce ", "")
                        .replace(" Laptop GPU", "")
                        .strip()
                    )
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    v_total = round(mem.total / BYTES_PER_GB, 2)
                    v_used = round(mem.used / BYTES_PER_GB, 2)
                    v_free = round(mem.free / BYTES_PER_GB, 2)
                    total_vram_gb += v_total
                    free_vram_gb += v_free
                    gpus.append(
                        {
                            "index": idx,
                            "name": short_name,
                            "vendor": "nvidia",
                            "dedicated": True,
                            "util_pct": float(util.gpu),
                            "vram_used_gb": v_used,
                            "vram_free_gb": v_free,
                            "vram_total_gb": v_total,
                            "label": f"{short_name}: {util.gpu}% ({v_used:.1f}/{v_total:.1f} GB)",
                        }
                    )
                    has_nvidia = True
            except Exception as err:
                logger.debug("NVML query error: %s", err)

        for adapter in _TelemetryState.non_nvidia_adapters:
            low = adapter.lower()
            if "nvidia" in low:
                if not has_nvidia:
                    gpus.append(
                        {
                            "index": len(gpus),
                            "name": adapter,
                            "vendor": "nvidia",
                            "dedicated": True,
                            "util_pct": 0.0,
                            "vram_used_gb": 0.0,
                            "vram_free_gb": 0.0,
                            "vram_total_gb": 0.0,
                            "label": f"{adapter} (NVML unavailable)",
                        }
                    )
                    has_nvidia = True
            elif "intel" in low or "arc" in low:
                gpus.append(
                    {
                        "index": len(gpus),
                        "name": adapter,
                        "vendor": "intel",
                        "dedicated": "arc a" in low or "arc b" in low,
                        "util_pct": 0.0,
                        "vram_used_gb": 0.0,
                        "vram_free_gb": 0.0,
                        "vram_total_gb": 0.0,
                        "label": "Intel iGPU/Arc (Shared)" if "arc" in low else "Intel Graphics (Shared)",
                    }
                )
            elif "amd" in low or "radeon" in low:
                gpus.append(
                    {
                        "index": len(gpus),
                        "name": adapter,
                        "vendor": "amd",
                        "dedicated": False,
                        "util_pct": 0.0,
                        "vram_used_gb": 0.0,
                        "vram_free_gb": 0.0,
                        "vram_total_gb": 0.0,
                        "label": f"{adapter[:32]}",
                    }
                )

        if not gpus:
            combined_str = "CPU-Only (No GPU detected)"
            gpu_name = "0 GPUs"
        else:
            combined_str = " | ".join(g["label"] for g in gpus)
            gpu_name = "1 GPU" if len(gpus) == 1 else f"{len(gpus)} GPUs"

        safe_vram_gb = round(max(0.0, free_vram_gb - VRAM_HEADROOM_GB), 2)
        dedicated_count = sum(1 for g in gpus if g["dedicated"])
        return {
            "gpu_count": len(gpus),
            "dedicated_gpu_count": dedicated_count,
            "gpu_name": gpu_name,
            "gpus": gpus,
            "total_vram_gb": round(total_vram_gb, 2),
            "free_vram_gb": round(free_vram_gb, 2),
            "safe_vram_gb": safe_vram_gb,
            "gpu_util_str": combined_str,
            "vram_str": f"{free_vram_gb:.1f}/{total_vram_gb:.1f} GB free" if total_vram_gb > 0 else "Shared / CPU",
        }

    @staticmethod
    def get_network_speeds() -> Dict[str, Any]:
        now = time.monotonic()
        cur_bytes: Optional[Tuple[int, int]] = None
        if psutil is not None:
            try:
                io = psutil.net_io_counters()
                cur_bytes = (io.bytes_recv, io.bytes_sent)
            except Exception:
                cur_bytes = None
        else:
            cur_bytes = _read_proc_net_bytes()

        if cur_bytes is None or _TelemetryState.last_net_bytes is None:
            _TelemetryState.last_net_bytes = cur_bytes
            _TelemetryState.last_net_time = now
            return {"download_bps": 0.0, "upload_bps": 0.0, "download_str": "0.0 KB/s", "upload_str": "0.0 KB/s"}

        dt = max(now - _TelemetryState.last_net_time, 0.001)
        dl_bps = max(0.0, (cur_bytes[0] - _TelemetryState.last_net_bytes[0]) / dt)
        ul_bps = max(0.0, (cur_bytes[1] - _TelemetryState.last_net_bytes[1]) / dt)
        _TelemetryState.last_net_bytes = cur_bytes
        _TelemetryState.last_net_time = now
        return {
            "download_bps": round(dl_bps, 1),
            "upload_bps": round(ul_bps, 1),
            "download_str": _format_speed(dl_bps),
            "upload_str": _format_speed(ul_bps),
        }

    @staticmethod
    def get_vault_storage_gb(
        vault_path: Union[str, Path] = MODELS_DIR,
    ) -> Tuple[float, float, str, str]:
        try:
            candidate = Path(vault_path).resolve()
            while not candidate.exists() and candidate.parent != candidate:
                candidate = candidate.parent
            target = candidate if candidate.exists() else Path.home()
            usage = shutil.disk_usage(target)
            total_gb = round(usage.total / BYTES_PER_GB, 1)
            free_gb = round(usage.free / BYTES_PER_GB, 1)
            return total_gb, free_gb, f"{total_gb} GB", f"{free_gb} GB"
        except OSError:
            return 0.0, 0.0, "0.0 GB", "0.0 GB"

    @staticmethod
    def get_app_rss_mb() -> float:
        """Returns this Elzaine AI process's own resident RAM in MB."""
        if psutil is not None:
            try:
                return round(psutil.Process(os.getpid()).memory_info().rss / BYTES_PER_MB, 1)
            except Exception:
                pass
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return round(int(line.split()[1]) / 1024.0, 1)
        except (OSError, ValueError):
            pass
        return 0.0

    @staticmethod
    def get_top_ram_processes(limit: int = 5) -> List[Dict[str, Any]]:
        """Lists top RAM-hungry running processes for Pre-Flight RAM Optimizer."""
        my_pid = os.getpid()
        procs: List[Dict[str, Any]] = []

        if psutil is not None:
            for p in psutil.process_iter(["pid", "name", "memory_info"]):
                try:
                    info = p.info
                    pid = int(info.get("pid") or 0)
                    mem_info = info.get("memory_info")
                    if not mem_info or pid == my_pid:
                        continue
                    rss_mb = round(mem_info.rss / BYTES_PER_MB, 1)
                    if rss_mb >= 20.0:
                        procs.append({"pid": pid, "name": str(info.get("name") or f"pid-{pid}"), "ram_mb": rss_mb})
                except Exception:
                    continue
        else:
            # Pure-Python Linux /proc fallback
            proc_dir = Path("/proc")
            if proc_dir.is_dir():
                for entry in proc_dir.iterdir():
                    if not entry.name.isdigit():
                        continue
                    pid = int(entry.name)
                    if pid == my_pid:
                        continue
                    try:
                        status_txt = (entry / "status").read_text(encoding="utf-8")
                        name = entry.name
                        rss_kb = 0
                        for line in status_txt.splitlines():
                            if line.startswith("Name:"):
                                name = line.split(":", 1)[1].strip()
                            elif line.startswith("VmRSS:"):
                                rss_kb = int(line.split()[1])
                        rss_mb = round(rss_kb / 1024.0, 1)
                        if rss_mb >= 10.0:
                            procs.append({"pid": pid, "name": name, "ram_mb": rss_mb})
                    except (OSError, ValueError):
                        continue

        procs.sort(key=lambda x: x["ram_mb"], reverse=True)
        return procs[: max(1, limit)]

    # ------------------------------------------------------------------
    # Exact Memory Budget & KV-Cache Math
    # ------------------------------------------------------------------
    @staticmethod
    def calculate_kv_cache_bytes(
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        ctx_size: int,
        kv_cache_type: str = "q8_0",
        kv_cache_type_v: Optional[str] = None,
    ) -> int:
        """
        Calculates exact KV cache bytes supporting asymmetric K/V types:
          K_bytes = num_layers * num_kv_heads * head_dim * bpe_k * ctx_size
          V_bytes = num_layers * num_kv_heads * head_dim * bpe_v * ctx_size
        """
        bpe_k = KV_BYTES_PER_ELEM.get(kv_cache_type.lower(), KV_BYTES_PER_ELEM["q8_0"])
        v_key = (kv_cache_type_v or kv_cache_type).lower()
        bpe_v = KV_BYTES_PER_ELEM.get(v_key, bpe_k)
        return int(math.ceil(num_layers * num_kv_heads * head_dim * (bpe_k + bpe_v) * ctx_size))

    @classmethod
    def calculate_kv_cache_gb(
        cls,
        spec: ModelArchSpec,
        ctx_size: int = 4096,
        kv_cache_type: str = "q8_0",
        kv_cache_type_v: Optional[str] = None,
    ) -> float:
        raw = cls.calculate_kv_cache_bytes(
            spec.num_layers,
            spec.num_kv_heads,
            spec.head_dim,
            ctx_size,
            kv_cache_type,
            kv_cache_type_v=kv_cache_type_v,
        )
        return round(raw / BYTES_PER_GB, 3)

    @staticmethod
    def detect_physical_cores() -> int:
        """Detects physical CPU cores (skips hyperthread siblings) for smoother hybrid MoE inference."""
        if psutil is not None:
            try:
                phys = psutil.cpu_count(logical=False)
                if phys and phys > 0:
                    return int(phys)
            except Exception:
                pass
        # Linux /sys fallback counting unique (physical_package_id, core_id) pairs
        cpu_root = Path("/sys/devices/system/cpu")
        if cpu_root.is_dir():
            pairs = set()
            for entry in cpu_root.glob("cpu[0-9]*/topology"):
                try:
                    pkg = (entry / "physical_package_id").read_text(encoding="utf-8").strip()
                    cid = (entry / "core_id").read_text(encoding="utf-8").strip()
                    pairs.add((pkg, cid))
                except OSError:
                    continue
            if pairs:
                return len(pairs)
        logical = os.cpu_count() or 4
        return max(1, logical // 2 if logical >= 4 else logical)

    @staticmethod
    def get_mixed_precision_flags(
        target_quant: str,
        is_moe: bool = False,
        available_tensors: Optional[List[str]] = None,
        preserve_quality: bool = True,
    ) -> List[str]:
        """
        Dynamic mixed-precision `--tensor-type` recipes for llama-quantize:
        preserves sensitive attention/embedding/output/router tensors at Q6_K/Q8_0
        while crushing giant MLP/routed-expert matrices to IQ2/IQ3.
        Only emits rules for tensor patterns actually present when available_tensors is supplied.
        """
        if not preserve_quality:
            return []
        q = target_quant.upper()
        if q not in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M"):
            return []
        candidates = [
            ("token_embd.weight", "Q6_K"),
            ("output.weight", "Q6_K"),
            ("attn_v", "Q6_K"),
        ]
        if is_moe:
            candidates.append(("ffn_gate_inp", "Q8_0"))
        flags: List[str] = []
        for pattern, qtype in candidates:
            if available_tensors is not None and not any(pattern in t for t in available_tensors):
                continue
            flags.extend(["--tensor-type", f"{pattern}={qtype}"])
        return flags

    @staticmethod
    def suggest_draft_model(target_model_name: str) -> Optional[Dict[str, str]]:
        """Maps heavy models to tiny same-family draft models for speculative decoding (~1.8-3x speedup)."""
        low = target_model_name.lower()
        if "qwen3" in low and not any(s in low for s in ("0.6b", "1.7b", "4b")):
            return {"family": "qwen3", "match_tokens": "qwen3-0.6b,qwen3-1.7b", "repo_id": "unsloth/Qwen3-0.6B-GGUF"}
        if "qwen2.5-coder" in low and not any(s in low for s in ("0.5b", "1.5b")):
            return {"family": "qwen2.5-coder", "match_tokens": "qwen2.5-coder-0.5b,qwen2.5-coder-1.5b", "repo_id": "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF"}
        if "qwen2.5" in low and not any(s in low for s in ("0.5b", "1.5b")):
            return {"family": "qwen2.5", "match_tokens": "qwen2.5-0.5b,qwen2.5-1.5b", "repo_id": "Qwen/Qwen2.5-0.5B-Instruct-GGUF"}
        if "llama-3" in low or "llama3" in low:
            if not any(s in low for s in ("1b", "3b")):
                return {"family": "llama-3", "match_tokens": "llama-3.2-1b,llama-3.2-3b", "repo_id": "bartowski/Llama-3.2-1B-Instruct-GGUF"}
        return None

    @classmethod
    def get_memory_budget(cls) -> Dict[str, Any]:
        """Calculates live Safe_VRAM, Safe_RAM, Compute_Buffer, and 16GB safety lock."""
        mem = cls.get_memory_metrics()
        gpu = cls.get_gpu_metrics()
        safe_vram = gpu["safe_vram_gb"]
        safe_ram = mem["safe_ram"]
        total_safe = round(safe_vram + safe_ram, 2)
        return {
            "total_ram_gb": mem["total_ram"],
            "available_ram_gb": mem["free_ram"],
            "safe_ram_gb": safe_ram,
            "total_vram_gb": gpu["total_vram_gb"],
            "free_vram_gb": gpu["free_vram_gb"],
            "safe_vram_gb": safe_vram,
            "compute_buffer_gb": COMPUTE_BUFFER_GB,
            "total_safe_budget_gb": total_safe,
            "fp16_safety_lock_active": mem["total_ram"] <= 16.5,
            "allow_mlock": mem["total_ram"] > 20.0,
        }

    @classmethod
    def is_fp16_conversion_locked(cls, param_b: float) -> Tuple[bool, str]:
        """16 GB RAM Safety Lock: disables local FP16-to-GGUF conversion >14B on <=16 GB RAM."""
        total_ram, _ = cls.get_system_ram_gb()
        if total_ram > 0 and total_ram <= 16.5 and param_b > 14.0:
            return (
                True,
                f"16 GB RAM Safety Lock: Local FP16 conversion for {param_b:.0f}B models "
                f"is disabled on {total_ram:.1f} GB RAM machines to prevent SSD thrashing "
                "and OOM crashes. Use Tier 1 pre-quantized GGUF routing instead.",
            )
        return False, ""

    @classmethod
    def default_ctx_size(cls, total_vram_gb: Optional[float] = None) -> int:
        if total_vram_gb is None:
            total_vram_gb = cls.get_gpu_metrics()["total_vram_gb"]
        if total_vram_gb >= 15.0:
            return 8192
        return 4096

    @classmethod
    def select_optimal_quant(
        cls,
        param_b: float,
        available_budget_gb: Optional[float] = None,
        candidate_quants: Optional[List[Dict[str, Any]]] = None,
        prefer_imatrix: bool = True,
    ) -> Dict[str, Any]:
        """
        Tier 1 smart quantization selector:
        - Fits in 4-bit (~0.55 GB/B) -> Q4_K_M or IQ4_XS
        - Tight fit (~0.35-0.45 GB/B) -> IQ3_M or IQ3_XS (prioritize imatrix below 4-bit)
        - Extreme squeeze (30B-50B, ~0.25-0.32 GB/B) -> IQ2_M or IQ2_XXS
        """
        if available_budget_gb is None:
            b = cls.get_memory_budget()
            available_budget_gb = max(0.5, b["total_safe_budget_gb"] - COMPUTE_BUFFER_GB - 0.5)

        gb_per_b = available_budget_gb / max(param_b, 0.1)

        if candidate_quants:
            # Filter exact HF GGUF candidates that fit budget first
            def _rank(item: Dict[str, Any]) -> Tuple[int, int, int, float]:
                q = str(item.get("quant", "")).upper()
                name = str(item.get("filename", "")).lower()
                is_ud = 1 if ("-ud-" in name or "ud_" in name or "dynamic" in name) else 0
                is_imatrix = 1 if ("iq" in q.lower() or "imatrix" in name or is_ud) else 0
                try:
                    pri = QUANT_PRIORITY.index(q)
                except ValueError:
                    pri = 99
                # Prefer Unsloth/Dynamic UD-* quants first, then imatrix below 4-bit
                imatrix_boost = 1 if (prefer_imatrix and ("3" in q or "2" in q) and is_imatrix) else 0
                return (-is_ud, -imatrix_boost, pri, -float(item.get("size_gb", 0.0)))

            fitting = [c for c in candidate_quants if float(c.get("size_gb", 999)) <= available_budget_gb]
            if fitting:
                fitting.sort(key=_rank)
                best = dict(fitting[0])
                best["fits_budget"] = True
                best["gb_per_b_budget"] = round(gb_per_b, 3)
                best["reason"] = (
                    f"Fits live safe budget ({best['size_gb']:.2f} GB ≤ {available_budget_gb:.2f} GB)"
                )
                return best

            # Nothing fits strictly: return smallest available quant with warning
            smallest = min(candidate_quants, key=lambda x: float(x.get("size_gb", 999)))
            out = dict(smallest)
            out["fits_budget"] = False
            out["gb_per_b_budget"] = round(gb_per_b, 3)
            out["reason"] = (
                f"Smallest available quant ({out['size_gb']:.2f} GB) exceeds safe budget "
                f"({available_budget_gb:.2f} GB). Close background apps or reduce context."
            )
            return out

        if gb_per_b >= 0.56:
            quant, note = "Q4_K_M", "4-bit optimal fidelity (~0.55-0.58 GB/B)"
        elif gb_per_b >= 0.50:
            quant, note = "IQ4_XS", "4-bit imatrix compact (~0.53 GB/B)"
        elif gb_per_b >= 0.40:
            quant, note = "IQ3_M", "Tight fit — 3-bit imatrix dynamic quant recommended (~0.42 GB/B)"
        elif gb_per_b >= 0.34:
            quant, note = "IQ3_XS", "Very tight fit — 3-bit XS imatrix recommended (~0.38 GB/B)"
        elif param_b >= 25.0 and gb_per_b >= 0.29:
            quant, note = "IQ2_M", "Extreme squeeze (30B-50B) — 2-bit imatrix (~0.32 GB/B)"
        else:
            quant, note = "IQ2_XXS", "Extreme squeeze — lowest footprint 2-bit imatrix (~0.25 GB/B)"

        est_gb = round(param_b * QUANT_GB_PER_B[quant], 2)
        return {
            "quant": quant,
            "estimated_size_gb": est_gb,
            "gb_per_b_budget": round(gb_per_b, 3),
            "fits_budget": est_gb <= available_budget_gb,
            "reason": note,
        }

    # ------------------------------------------------------------------
    # Pre-Flight RAM Guard & Dense / MoE Offloading Flags
    # ------------------------------------------------------------------
    @classmethod
    def compute_offload_flags(
        cls,
        spec: ModelArchSpec,
        ctx_size: int = 4096,
        kv_cache_type: str = "q8_0",
        kv_cache_type_v: Optional[str] = None,
        dual_gpu_split: bool = False,
        tensor_split: str = "",
        override_safe_vram_gb: Optional[float] = None,
        override_total_ram_gb: Optional[float] = None,
        streaming_mode: bool = False,
        surgical_moe: bool = False,
        draft_model_path: str = "",
        draft_reserve_gb: Optional[float] = None,
        speculative_enabled: bool = True,
        slot_cache_dir: str = "",
        gpu_layer_penalty: int = 0,
        free_unoptimized: bool = False,
        kv_quality_mode: str = "balanced",
        supported_flags: Optional[set[str]] = None,
    ) -> Dict[str, Any]:
        """Generates llama-server flags for Unoptimized Native Free runs and Pro Optimized runs."""
        budget = cls.get_memory_budget()
        safe_vram = budget["safe_vram_gb"] if override_safe_vram_gb is None else max(0.0, override_safe_vram_gb)
        total_ram = budget["total_ram_gb"] if override_total_ram_gb is None else max(0.0, override_total_ram_gb)

        def _supports(flag: str) -> bool:
            if supported_flags is None:
                return True
            return flag in supported_flags

        # FREE TIER: Respect big PC hardware natively with ZERO Pro RAM/KV/MoE/SSD optimizations
        if free_unoptimized:
            eff_ctx = int(ctx_size)
            kv_k, kv_v = "f16", "f16"
            kv_gb = cls.calculate_kv_cache_gb(spec, ctx_size=eff_ctx, kv_cache_type="f16", kv_cache_type_v="f16")
            flags = [
                "--cache-type-k", "f16",
                "--cache-type-v", "f16",
                "--ctx-size", str(eff_ctx),
                "--mmap",
            ]
            # Strip --cache-type-* if legacy binary doesn't know them (default is f16 anyway)
            if not _supports("--cache-type-k"):
                flags = ["--ctx-size", str(eff_ctx), "--mmap"]
            if not _supports("--mmap"):
                flags = [f for f in flags if f != "--mmap"]
            per_layer_gb = spec.weight_gb / max(spec.num_layers, 1)
            available_for_weights_vram = max(0.0, safe_vram - kv_gb - COMPUTE_BUFFER_GB)
            if safe_vram <= 0.1 or available_for_weights_vram <= 0:
                n_gpu_layers = 0
                offload_mode = "native_cpu"
            else:
                raw_layers = int(math.floor(available_for_weights_vram / max(per_layer_gb, 0.001)))
                n_gpu_layers = max(0, min(spec.num_layers, raw_layers))
                offload_mode = "native_full_gpu" if n_gpu_layers >= spec.num_layers else "native_hybrid"
            flags.extend(["-ngl", str(n_gpu_layers)])
            return {
                "flags": flags,
                "cli_preview": " ".join(flags),
                "offload_mode": offload_mode,
                "n_gpu_layers": n_gpu_layers,
                "n_cpu_moe": 0,
                "alt_override_flag": "",
                "kv_cache_type": "f16",
                "kv_cache_type_k": "f16",
                "kv_cache_type_v": "f16",
                "kv_cache_gb": kv_gb,
                "kv_warning": "",
                "ctx_size": eff_ctx,
                "threads": 0,
                "draft_model_path": "",
                "draft_skipped_reason": "",
                "free_unoptimized": True,
                "mmap": _supports("--mmap"),
                "mlock": False,
            }

        eff_ctx = min(int(ctx_size), 2048) if streaming_mode else int(ctx_size)
        q_mode = (kv_quality_mode or "balanced").lower()
        kv_warning = ""
        if streaming_mode:
            kv_k, kv_v = "q4_0", "q4_0"
            kv_warning = "SSD streaming uses q4_0 KV (~47% smaller than q8_0; mild long-context recall trade-off)."
        else:
            kv_k = kv_cache_type.lower() if kv_cache_type.lower() in KV_BYTES_PER_ELEM else "q8_0"
            kv_v = (kv_cache_type_v or kv_k).lower()
            if kv_v not in KV_BYTES_PER_ELEM:
                kv_v = kv_k

        kv_gb = cls.calculate_kv_cache_gb(spec, ctx_size=eff_ctx, kv_cache_type=kv_k, kv_cache_type_v=kv_v)

        # Asymmetric KV auto-ladder honoring kv_quality_mode (never silently degrade >8K in balanced/precision!)
        if not streaming_mode and safe_vram > 0:
            if q_mode == "max_ram_save" and kv_k == "q8_0" and (safe_vram - kv_gb - COMPUTE_BUFFER_GB) < 3.0:
                kv_k, kv_v = "q4_0", "q4_0"
                kv_gb = cls.calculate_kv_cache_gb(spec, ctx_size=eff_ctx, kv_cache_type=kv_k, kv_cache_type_v=kv_v)
            elif q_mode == "balanced" and eff_ctx <= 8192:
                if kv_k == "q8_0" and kv_v == "q8_0" and (safe_vram - kv_gb - COMPUTE_BUFFER_GB) < 1.5:
                    kv_v = "q4_0"
                    kv_gb = cls.calculate_kv_cache_gb(spec, ctx_size=eff_ctx, kv_cache_type=kv_k, kv_cache_type_v=kv_v)
                if kv_k == "q8_0" and (safe_vram - kv_gb - COMPUTE_BUFFER_GB) < 0.75:
                    kv_k = "q4_0"
                    kv_gb = cls.calculate_kv_cache_gb(spec, ctx_size=eff_ctx, kv_cache_type=kv_k, kv_cache_type_v=kv_v)
            # In "precision" mode we keep q8_0/q8_0 and prefer stepping down layers instead of quantizing V

        if not kv_warning:
            if kv_k == "q8_0" and kv_v == "q4_0":
                kv_warning = "Asymmetric q8_0/q4_0 KV saves ~23.5% KV RAM vs q8_0/q8_0 (mild needle-in-a-haystack recall drop)."
            elif kv_k == "q4_0" and kv_v == "q4_0":
                kv_warning = "q4_0 KV saves ~47% KV RAM vs q8_0/q8_0 (best for ≤8K ctx; slight long-context precision trade-off)."

        phys_cores = cls.detect_physical_cores()
        flags: List[str] = []
        if _supports("--flash-attn"):
            flags.extend(["--flash-attn", "on"])
        if _supports("--cache-type-k"):
            flags.extend(["--cache-type-k", kv_k])
        if _supports("--cache-type-v"):
            flags.extend(["--cache-type-v", kv_v])
        flags.extend(["--ctx-size", str(eff_ctx)])
        if _supports("--threads"):
            flags.extend(["--threads", str(phys_cores)])
        if _supports("--mmap"):
            flags.append("--mmap")
        if streaming_mode:
            # Demand-page layers from SSD without pre-faulting entire model into RAM
            flags.extend(["--batch-size", "128", "--ubatch-size", "64"])
            if _supports("--no-warmup"):
                flags.append("--no-warmup")
        if slot_cache_dir and _supports("--slot-save-path"):
            flags.extend(["--slot-save-path", slot_cache_dir])

        # Gate speculative decoding dynamically using actual draft size + >=1.0 GB spare VRAM headroom
        eff_draft_path = draft_model_path if (speculative_enabled and _supports("--model-draft") and not streaming_mode) else ""
        draft_reserve = float(draft_reserve_gb) if draft_reserve_gb is not None else (0.7 if eff_draft_path else 0.0)
        draft_skipped_reason = ""
        if eff_draft_path:
            spare_after_main = safe_vram - spec.weight_gb - kv_gb - COMPUTE_BUFFER_GB
            if safe_vram <= 0.1 or spare_after_main < (draft_reserve + 1.0):
                # Allow speculative decoding only when GPU has spare room so it doesn't evict target layers
                draft_skipped_reason = (
                    f"Skipped speculative draft (needs ~{draft_reserve + 1.0:.1f} GB spare VRAM headroom; "
                    f"only {max(0.0, spare_after_main):.1f} GB free after target weights+KV)."
                )
                eff_draft_path = ""
                draft_reserve = 0.0

        # NEVER pass --mlock on 16 GB RAM machines
        allow_mlock = (total_ram > 20.0) and (not streaming_mode)
        if not allow_mlock and "--mlock" in flags:
            flags.remove("--mlock")

        per_layer_gb = spec.weight_gb / max(spec.num_layers, 1)
        available_for_weights_vram = max(0.0, safe_vram - kv_gb - COMPUTE_BUFFER_GB - draft_reserve)

        if spec.is_moe:
            attn_est_gb = spec.weight_gb * 0.18
            expert_pool_gb = max(0.01, spec.weight_gb - attn_est_gb)
            expert_per_layer_gb = expert_pool_gb / max(spec.num_layers, 1)
            vram_for_experts = max(0.0, available_for_weights_vram - attn_est_gb)
            gpu_expert_layers = min(spec.num_layers, max(0, int(math.floor(vram_for_experts / max(expert_per_layer_gb, 0.001)))))
            n_cpu_moe = max(0, spec.num_layers - gpu_expert_layers + max(0, gpu_layer_penalty))
            n_cpu_moe = min(spec.num_layers, n_cpu_moe)
            if safe_vram <= 0.1:
                flags.extend(["-ngl", "0"])
                offload_mode = "cpu_only_moe"
                alt_tensor_override = ""
            elif surgical_moe and n_cpu_moe == spec.num_layers and _supports("-ot"):
                flags.extend(["-ngl", "99", "-ot", r"blk\.\d+\.ffn_(up|down|gate)_exps=CPU"])
                offload_mode = "moe_surgical"
                alt_tensor_override = r'-ot "blk\.\d+\.ffn_(up|down|gate)_exps=CPU"'
            else:
                flags.extend(["-ngl", "99"])
                if n_cpu_moe > 0 and _supports("--n-cpu-moe"):
                    flags.extend(["--n-cpu-moe", str(n_cpu_moe)])
                offload_mode = "moe_hybrid"
                alt_tensor_override = r'-ot "blk\.\d+\.ffn_(up|down|gate)_exps=CPU"' if n_cpu_moe == spec.num_layers else ""
            n_gpu_layers = 99 if safe_vram > 0.1 else 0
        else:
            if safe_vram <= 0.1 or available_for_weights_vram <= 0:
                n_gpu_layers = 0
                offload_mode = "cpu_only"
            else:
                raw_layers = int(math.floor(available_for_weights_vram / max(per_layer_gb, 0.001)))
                n_gpu_layers = max(0, min(spec.num_layers, raw_layers - max(0, gpu_layer_penalty)))
                offload_mode = "full_gpu" if n_gpu_layers >= spec.num_layers else "dense_hybrid"
            flags.extend(["-ngl", str(n_gpu_layers)])
            n_cpu_moe = 0
            alt_tensor_override = ""

        if eff_draft_path:
            flags.extend(["--model-draft", eff_draft_path])
            if _supports("--draft-max"):
                flags.extend(["--draft-max", "4"])

        if dual_gpu_split and tensor_split.strip() and _supports("--tensor-split"):
            flags.extend(["--split-mode", "layer", "--tensor-split", tensor_split.strip()])

        return {
            "flags": flags,
            "cli_preview": " ".join(flags),
            "offload_mode": offload_mode,
            "n_gpu_layers": n_gpu_layers,
            "n_cpu_moe": n_cpu_moe,
            "alt_override_flag": alt_tensor_override,
            "kv_cache_type": kv_k if kv_k == kv_v else f"{kv_k}/{kv_v}",
            "kv_cache_type_k": kv_k,
            "kv_cache_type_v": kv_v,
            "kv_cache_gb": kv_gb,
            "kv_warning": kv_warning,
            "ctx_size": eff_ctx,
            "threads": phys_cores,
            "draft_model_path": eff_draft_path,
            "draft_skipped_reason": draft_skipped_reason,
            "free_unoptimized": False,
            "mmap": _supports("--mmap"),
            "mlock": False,
        }

    @classmethod
    def preflight_check(
        cls,
        spec: ModelArchSpec,
        ctx_size: int = 4096,
        kv_cache_type: str = "q8_0",
        is_pro: bool = False,
        free_unoptimized: Optional[bool] = None,
        kv_quality_mode: str = "balanced",
    ) -> Dict[str, Any]:
        """
        Pre-Flight RAM Guard:
        - Free (`free_unoptimized=True` by default): Checks raw `Weight_GB + F16_KV_GB + Compute_Buffer <= Safe_VRAM + Safe_RAM`
          so big PCs can run ANY model size natively without Pro RAM/KV/MoE/SSD optimization.
        - Pro (`free_unoptimized=False`): Checks optimized KV/offload plan and supports Auto-Compress + SSD streaming.
        """
        budget = cls.get_memory_budget()
        unopt = (not is_pro) if free_unoptimized is None else bool(free_unoptimized)
        if unopt:
            kv_type = "f16"
        else:
            kv_type = kv_cache_type.lower() if kv_cache_type.lower() in KV_BYTES_PER_ELEM else "q8_0"

        kv_gb = cls.calculate_kv_cache_gb(spec, ctx_size=ctx_size, kv_cache_type=kv_type)
        required_gb = round(spec.weight_gb + kv_gb + COMPUTE_BUFFER_GB, 2)
        total_safe = budget["total_safe_budget_gb"]
        fits = required_gb <= total_safe
        deficit_gb = round(max(0.0, required_gb - total_safe), 2)

        offload = cls.compute_offload_flags(
            spec,
            ctx_size=ctx_size,
            kv_cache_type=kv_type,
            free_unoptimized=unopt,
            kv_quality_mode=kv_quality_mode,
        )
        fp16_locked, lock_msg = cls.is_fp16_conversion_locked(spec.param_b)

        # Build 1-click "Auto-Compress Context & KV Cache" recommendation (Pro feature)
        auto_ctx = min(ctx_size, 2048 if deficit_gb > 0.4 else 4096)
        auto_kv = "q4_0" if deficit_gb > 0.0 else (kv_type if not unopt else "q8_0")
        auto_kv_gb = cls.calculate_kv_cache_gb(spec, ctx_size=auto_ctx, kv_cache_type=auto_kv)
        saved_gb = round(max(0.0, kv_gb - auto_kv_gb), 2)
        auto_req_gb = round(spec.weight_gb + auto_kv_gb + COMPUTE_BUFFER_GB, 2)

        top_procs = cls.get_top_ram_processes(limit=5) if (not fits or spec.param_b >= 20.0) else []
        reclaimable_mb = round(sum(p["ram_mb"] for p in top_procs), 1)

        if fits:
            status = "Compatible" if (total_safe - required_gb) >= 2.0 else "Tight Fit"
            mode_note = " (Native, no RAM opt)" if unopt else ""
            message = (
                f"{status}{mode_note}: {required_gb:.1f} GB needed vs {total_safe:.1f} GB safe "
                f"(VRAM {budget['safe_vram_gb']:.1f} + RAM {budget['safe_ram_gb']:.1f} GB)."
            )
        else:
            status = "Needs Pro RAM Opt" if (unopt and auto_req_gb <= total_safe) else "Low Memory"
            if unopt:
                pro_hint = (
                    f" Elzaine Pro would fit it at ~{auto_req_gb:.1f} GB with KV/context optimization!"
                    if auto_req_gb <= total_safe
                    else " Upgrade to Elzaine Pro for IQ2/IQ3 compression, MoE offloading & SSD layer streaming."
                )
                message = (
                    f"Needs {required_gb:.1f} GB unoptimized ({spec.weight_gb:.1f}G weights + {kv_gb:.2f}G F16 KV + "
                    f"{COMPUTE_BUFFER_GB:.1f}G compute), but only {total_safe:.1f} GB safe is free "
                    f"(short by {deficit_gb:.1f} GB).{pro_hint}"
                )
            else:
                message = (
                    f"Needs {required_gb:.1f} GB ({spec.weight_gb:.1f}G weights + {kv_gb:.2f}G KV + "
                    f"{COMPUTE_BUFFER_GB:.1f}G compute), but only {total_safe:.1f} GB safe is free "
                    f"(short by {deficit_gb:.1f} GB). Close heavy apps, auto-compress KV/context, or stream from SSD."
                )

        return {
            "fits": fits,
            "free_unoptimized": unopt,
            "status": status,
            "message": message,
            "required_gb": required_gb,
            "pro_optimized_required_gb": auto_req_gb,
            "weight_gb": round(spec.weight_gb, 2),
            "kv_cache_gb": kv_gb,
            "compute_buffer_gb": COMPUTE_BUFFER_GB,
            "deficit_gb": deficit_gb,
            "budget": budget,
            "offload": offload,
            "top_processes": top_procs,
            "reclaimable_mb": reclaimable_mb,
            "fp16_conversion_locked": fp16_locked,
            "fp16_lock_message": lock_msg,
            "auto_compress_plan": {
                "ctx_size": auto_ctx,
                "kv_cache_type": auto_kv,
                "kv_cache_gb": auto_kv_gb,
                "saved_gb": saved_gb,
                "new_required_gb": auto_req_gb,
                "fits_after_compress": auto_req_gb <= total_safe,
            },
            "suggested_quant": cls.select_optimal_quant(
                spec.param_b, available_budget_gb=max(0.5, total_safe - COMPUTE_BUFFER_GB - auto_kv_gb)
            ),
        }

    @classmethod
    def assess_device_capability(
        cls,
        spec: ModelArchSpec,
        ctx_size: int = 4096,
        kv_cache_type: str = "q8_0",
        disk_needed_gb: Optional[float] = None,
        is_pro: bool = False,
        override_total_ram_gb: Optional[float] = None,
        override_available_ram_gb: Optional[float] = None,
        override_total_vram_gb: Optional[float] = None,
        override_free_vram_gb: Optional[float] = None,
        override_disk_free_gb: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Hard Device Capability Alert Guard:
        Determines whether a device can physically handle a model (even after
        closing apps and applying maximum IQ2_XXS + q4_0 KV + 2K ctx compression)
        and checks free disk space with OS headroom.
        """
        budget = cls.get_memory_budget()
        _, live_disk_free, _, _ = cls.get_vault_storage_gb()

        total_ram = budget["total_ram_gb"] if override_total_ram_gb is None else max(0.0, float(override_total_ram_gb))
        avail_ram = budget["available_ram_gb"] if override_available_ram_gb is None else max(0.0, float(override_available_ram_gb))
        total_vram = budget["total_vram_gb"] if override_total_vram_gb is None else max(0.0, float(override_total_vram_gb))
        free_vram = budget["free_vram_gb"] if override_free_vram_gb is None else max(0.0, float(override_free_vram_gb))
        disk_free = live_disk_free if override_disk_free_gb is None else max(0.0, float(override_disk_free_gb))

        safe_ram = round(max(0.0, avail_ram - RAM_HEADROOM_GB), 2)
        safe_vram = round(max(0.0, free_vram - VRAM_HEADROOM_GB), 2)
        live_safe_total = round(safe_ram + safe_vram, 2)

        # Absolute ceiling if the user closed every non-OS process
        max_ram_usable = round(max(0.0, total_ram - RAM_HEADROOM_GB), 2)
        max_vram_usable = round(max(0.0, total_vram - VRAM_HEADROOM_GB), 2)
        total_hardware_ceiling_gb = round(max_ram_usable + max_vram_usable, 2)

        kv_type = kv_cache_type.lower() if kv_cache_type.lower() in KV_BYTES_PER_ELEM else "q8_0"
        kv_gb = cls.calculate_kv_cache_gb(spec, ctx_size=ctx_size, kv_cache_type=kv_type)
        live_required_gb = round(spec.weight_gb + kv_gb + COMPUTE_BUFFER_GB, 2)

        min_kv_gb = cls.calculate_kv_cache_gb(spec, ctx_size=2048, kv_cache_type="q4_0")
        min_this_file_gb = round(spec.weight_gb + min_kv_gb + COMPUTE_BUFFER_GB, 2)
        iq2_floor_weight_gb = round(spec.param_b * QUANT_GB_PER_B["IQ2_XXS"], 2)
        min_iq2_gb = round(iq2_floor_weight_gb + min_kv_gb + COMPUTE_BUFFER_GB, 2)

        disk_headroom_gb = 2.0
        dl_gb = round(float(disk_needed_gb if disk_needed_gb is not None else spec.weight_gb), 2)
        disk_required_gb = round(dl_gb + disk_headroom_gb, 2)

        reasons: List[str] = []
        alerts: List[str] = []

        if total_hardware_ceiling_gb > 0 and min_iq2_gb > total_hardware_ceiling_gb:
            short = round(min_iq2_gb - total_hardware_ceiling_gb, 1)
            reasons.append("exceeds_total_hardware")
            alerts.append(
                f"Device cannot physically run this {spec.param_b:.0f}B model: even extreme IQ2_XXS "
                f"compression with 2K ctx / q4_0 KV needs ~{min_iq2_gb:.1f} GB, exceeding your total "
                f"usable hardware ceiling of {total_hardware_ceiling_gb:.1f} GB by {short:.1f} GB."
            )
        elif total_hardware_ceiling_gb > 0 and min_this_file_gb > total_hardware_ceiling_gb:
            short = round(min_this_file_gb - total_hardware_ceiling_gb, 1)
            reasons.append("quant_exceeds_total_hardware")
            alerts.append(
                f"This quantization ({spec.weight_gb:.1f} GB) exceeds your device's total usable "
                f"memory ceiling ({total_hardware_ceiling_gb:.1f} GB) by {short:.1f} GB. "
                f"A smaller quant (e.g. IQ2_XXS ≈ {iq2_floor_weight_gb:.1f} GB) may still fit."
            )

        if disk_free > 0 and disk_required_gb > disk_free:
            short_disk = round(disk_required_gb - disk_free, 1)
            reasons.append("insufficient_disk")
            alerts.append(
                f"Not enough disk space: needs {dl_gb:.1f} GB + {disk_headroom_gb:.0f} GB safety margin "
                f"({disk_required_gb:.1f} GB total), but only {disk_free:.1f} GB is free "
                f"(short by {short_disk:.1f} GB)."
            )

        if live_required_gb > live_safe_total:
            short_live = round(live_required_gb - live_safe_total, 1)
            reasons.append("exceeds_live_budget")
            alerts.append(
                f"Exceeds current free safe memory ({live_required_gb:.1f} GB needed vs "
                f"{live_safe_total:.1f} GB free now, short by {short_live:.1f} GB)."
            )

        # Town-to-Neighborhood layer-by-layer streaming feasibility (only 2 layers resident at once)
        single_layer_gb = round(spec.weight_gb / max(spec.num_layers, 1), 3)
        peak_streaming_ram_gb = round((single_layer_gb * 2.0) + 0.7, 2)
        est_bw_gbps = 2.8  # NVMe Gen3 typical sequential read speed
        effective_stream_gb = spec.weight_gb * (0.20 if spec.is_moe else 1.0)
        est_sec_per_tok = round((effective_stream_gb / est_bw_gbps) * 1.15, 1)
        can_stream_from_ssd = (
            total_hardware_ceiling_gb > 0
            and peak_streaming_ram_gb <= max(live_safe_total, total_hardware_ceiling_gb)
            and (disk_free <= 0 or disk_required_gb <= disk_free)
        )

        if "insufficient_disk" in reasons:
            level = "unsupported"
            can_handle = False
            streaming_recommended = False
            label = "Too Large for Disk"
            headline = "Device Cannot Handle This Model (Low Disk)"
        elif "exceeds_total_hardware" in reasons and can_stream_from_ssd:
            level = "disk_streaming"
            can_handle = True
            streaming_recommended = True
            label = "SSD Stream Mode"
            headline = "Exceeds RAM — Runs via SSD Layer Streaming (Slower)"
            alerts.insert(
                0,
                f"Full model exceeds RAM+VRAM, so Elzaine can stream it layer-by-layer from SSD "
                f"(~{peak_streaming_ram_gb:.1f} GB peak RAM, ~{est_sec_per_tok:.1f}s/token on NVMe Gen3).",
            )
        elif "exceeds_total_hardware" in reasons:
            level = "unsupported"
            can_handle = False
            streaming_recommended = False
            label = "Too Large for Device"
            headline = "Device Cannot Handle This Model"
        elif "quant_exceeds_total_hardware" in reasons or "exceeds_live_budget" in reasons:
            level = "needs_compression"
            can_handle = True
            streaming_recommended = can_stream_from_ssd
            label = "Needs Compression"
            headline = "Memory Warning — Compression or App Cleanup Required"
        elif (live_safe_total - live_required_gb) < 2.0:
            level = "tight"
            can_handle = True
            streaming_recommended = False
            label = "Tight Fit"
            headline = "Runs With Tight Memory Margin"
        else:
            level = "compatible"
            can_handle = True
            streaming_recommended = False
            label = "Compatible"
            headline = "Device Ready"

        f16_kv_gb = cls.calculate_kv_cache_gb(spec, ctx_size=ctx_size, kv_cache_type="f16")
        free_unoptimized_required_gb = round(spec.weight_gb + f16_kv_gb + COMPUTE_BUFFER_GB, 2)
        fits_free_unoptimized = free_unoptimized_required_gb <= live_safe_total
        max_safe_param_b = round(max(1.0, (total_hardware_ceiling_gb - COMPUTE_BUFFER_GB - 0.3) / 0.58), 1)
        return {
            "can_handle": can_handle,
            "can_stream_from_ssd": can_stream_from_ssd,
            "streaming_recommended": streaming_recommended,
            "fits_free_unoptimized": fits_free_unoptimized,
            "free_unoptimized_required_gb": free_unoptimized_required_gb,
            "single_layer_gb": single_layer_gb,
            "peak_streaming_ram_gb": peak_streaming_ram_gb,
            "estimated_sec_per_token": est_sec_per_tok,
            "alert_level": level,
            "status_label": label,
            "headline": headline,
            "reasons": reasons,
            "alerts": alerts,
            "summary": alerts[0] if alerts else (
                f"Fits safely: {live_required_gb:.1f} GB needed vs {live_safe_total:.1f} GB live safe "
                f"(hardware ceiling {total_hardware_ceiling_gb:.1f} GB)."
            ),
            "live_required_gb": live_required_gb,
            "live_safe_total_gb": live_safe_total,
            "min_this_file_gb": min_this_file_gb,
            "min_iq2_gb": min_iq2_gb,
            "iq2_floor_weight_gb": iq2_floor_weight_gb,
            "total_hardware_ceiling_gb": total_hardware_ceiling_gb,
            "disk_needed_gb": dl_gb,
            "disk_required_gb": disk_required_gb,
            "disk_free_gb": round(disk_free, 1),
            "max_comfortable_param_b": max_safe_param_b,
            "recommended_tier": cls.get_recommended_quantization(total_hardware_ceiling_gb),
            "fp16_conversion_locked": total_ram > 0 and total_ram <= 16.5 and spec.param_b > 14.0,
        }

    @classmethod
    def assess_safety_block(
        cls,
        spec: ModelArchSpec,
        ctx_size: int = 4096,
        kv_cache_type: str = "q8_0",
        streaming_mode: bool = False,
        override_total_ram_gb: Optional[float] = None,
        override_total_vram_gb: Optional[float] = None,
        override_disk_free_gb: Optional[float] = None,
        min_os_disk_gb: float = 2.0,
    ) -> Dict[str, Any]:
        """
        Hard OS/Hardware Stability Safety Gate (applies to BOTH Free and Pro):
        Blocks launches that cannot run safely even after closing every background app:
          1. Critically low OS free disk (<2.0 GB) -> risks OS swap failure / file corruption.
          2. SSD streaming where even 2 layers exceed total physical usable RAM+VRAM.
          3. Direct in-memory load exceeding total physical usable RAM+VRAM (even at q4_0 / 2K ctx)
             or exceeding 1.15x physical ceiling at requested ctx/KV (causes heavy swap thrashing / BSOD).
        Safe read-only SSD Layer Streaming (<= ceiling, >=2 GB disk) and normal tight-RAM warnings remain allowed.
        """
        budget = cls.get_memory_budget()
        _, live_disk_free, _, _ = cls.get_vault_storage_gb()
        total_ram = budget["total_ram_gb"] if override_total_ram_gb is None else max(0.0, float(override_total_ram_gb))
        total_vram = budget["total_vram_gb"] if override_total_vram_gb is None else max(0.0, float(override_total_vram_gb))
        disk_free = live_disk_free if override_disk_free_gb is None else max(0.0, float(override_disk_free_gb))

        ceiling = round(max(0.0, total_ram - RAM_HEADROOM_GB) + max(0.0, total_vram - VRAM_HEADROOM_GB), 2)
        kv_type = kv_cache_type.lower() if kv_cache_type.lower() in KV_BYTES_PER_ELEM else "q8_0"
        kv_gb = cls.calculate_kv_cache_gb(spec, ctx_size=ctx_size, kv_cache_type=kv_type)
        required_gb = round(spec.weight_gb + kv_gb + COMPUTE_BUFFER_GB, 2)
        min_kv_gb = cls.calculate_kv_cache_gb(spec, ctx_size=2048, kv_cache_type="q4_0")
        min_this_file_gb = round(spec.weight_gb + min_kv_gb + COMPUTE_BUFFER_GB, 2)

        single_layer_gb = round(spec.weight_gb / max(spec.num_layers, 1), 3)
        peak_streaming_ram_gb = round((single_layer_gb * 2.0) + 0.7, 2)
        can_stream = ceiling > 0 and peak_streaming_ram_gb <= ceiling and (disk_free <= 0 or disk_free >= min_os_disk_gb)

        # 1. Critically low disk space (<2 GB free)
        if disk_free > 0 and disk_free < min_os_disk_gb:
            return {
                "blocked": True,
                "block_reason": "critical_low_disk",
                "recommended_action": "free_disk",
                "total_hardware_ceiling_gb": ceiling,
                "required_gb": required_gb,
                "peak_streaming_ram_gb": peak_streaming_ram_gb,
                "disk_free_gb": round(disk_free, 2),
                "message": (
                    f"Safety block: only {disk_free:.2f} GB disk space is free (<{min_os_disk_gb:.1f} GB OS safety margin). "
                    "Free up disk space before downloading, sharding, or loading models to avoid OS crashes or file corruption."
                ),
            }

        # 2. Physically impossible SSD Layer Streaming (even ~2 layers exceed total RAM+VRAM)
        if streaming_mode and ceiling > 0 and peak_streaming_ram_gb > ceiling:
            return {
                "blocked": True,
                "block_reason": "single_layer_exceeds_ceiling",
                "recommended_action": "smaller_model",
                "total_hardware_ceiling_gb": ceiling,
                "required_gb": required_gb,
                "peak_streaming_ram_gb": peak_streaming_ram_gb,
                "disk_free_gb": round(disk_free, 2),
                "message": (
                    f"Safety block: even 2 layers of this model (~{peak_streaming_ram_gb:.1f} GB RAM) exceed your device's "
                    f"total usable hardware ceiling ({ceiling:.1f} GB). Choose a smaller model or heavier quantization."
                ),
            }

        # 3. Direct in-memory load exceeds physical RAM+VRAM ceiling even at q4_0 / 2K ctx
        if not streaming_mode and ceiling > 0 and min_this_file_gb > ceiling:
            rec = "ssd_streaming" if can_stream else "smaller_model"
            hint = (
                f"Use SSD Layer Streaming (~{peak_streaming_ram_gb:.1f} GB peak RAM, read-only) or a smaller quant instead."
                if can_stream
                else "Choose a smaller model or heavier quantization."
            )
            return {
                "blocked": True,
                "block_reason": "exceeds_physical_ceiling",
                "recommended_action": rec,
                "total_hardware_ceiling_gb": ceiling,
                "required_gb": required_gb,
                "min_this_file_gb": min_this_file_gb,
                "peak_streaming_ram_gb": peak_streaming_ram_gb,
                "disk_free_gb": round(disk_free, 2),
                "message": (
                    f"Safety block: direct in-memory loading needs at least ~{min_this_file_gb:.1f} GB (q4_0 KV / 2K ctx), "
                    f"far above your device's usable ceiling of {ceiling:.1f} GB. Blocked to prevent heavy swap thrashing / OS freeze. {hint}"
                ),
            }

        # 4. Requested ctx/KV blows way past physical ceiling (>1.15x) even though smaller ctx/KV fits
        if not streaming_mode and ceiling > 0 and required_gb > round(ceiling * 1.15, 2):
            return {
                "blocked": True,
                "block_reason": "exceeds_safe_ceiling_margin",
                "recommended_action": "lower_ctx_or_kv",
                "total_hardware_ceiling_gb": ceiling,
                "required_gb": required_gb,
                "min_this_file_gb": min_this_file_gb,
                "peak_streaming_ram_gb": peak_streaming_ram_gb,
                "disk_free_gb": round(disk_free, 2),
                "message": (
                    f"Safety block: {ctx_size} ctx with {kv_type} KV needs ~{required_gb:.1f} GB (>115% of your "
                    f"{ceiling:.1f} GB hardware ceiling). Lower context/KV cache (fits around ~{min_this_file_gb:.1f} GB) or use SSD Layer Streaming."
                ),
            }

        return {
            "blocked": False,
            "block_reason": "",
            "recommended_action": "",
            "total_hardware_ceiling_gb": ceiling,
            "required_gb": required_gb,
            "min_this_file_gb": min_this_file_gb,
            "peak_streaming_ram_gb": peak_streaming_ram_gb,
            "disk_free_gb": round(disk_free, 2),
            "message": "",
        }

    # ------------------------------------------------------------------
    # Legacy-Compatible Telemetry & Simple Evaluation Wrappers
    # ------------------------------------------------------------------
    @classmethod
    def get_system_stats(cls) -> Dict[str, Any]:
        mem = cls.get_memory_metrics()
        cpu = cls.get_cpu_metrics()
        gpu = cls.get_gpu_metrics()
        net = cls.get_network_speeds()
        disk_total, disk_free, disk_total_str, disk_free_str = cls.get_vault_storage_gb()
        safe_budget = round(gpu["safe_vram_gb"] + mem["safe_ram"], 2)

        return {
            "ts": int(time.time() * 1000),
            "app_rss_mb": cls.get_app_rss_mb(),
            "total_ram": mem["total_ram"],
            "total_ram_str": mem["total_ram_str"],
            "free_ram": mem["free_ram"],
            "free_ram_str": mem["free_ram_str"],
            "used_ram": mem["used_ram"],
            "used_ram_str": mem["used_ram_str"],
            "safe_ram": mem["safe_ram"],
            "safe_ram_str": mem["safe_ram_str"],
            "ram_percent": mem["ram_percent"],
            "ram_percent_str": mem["ram_percent_str"],
            "cpu_percent": cpu["cpu_percent"],
            "cpu_percent_str": cpu["cpu_percent_str"],
            "cpu_freq_str": cpu["cpu_freq_str"],
            "cpu_cores": cpu["cpu_cores"],
            "cpu_cores_str": cpu["cpu_cores_str"],
            "gpu_count": gpu["gpu_count"],
            "dedicated_gpu_count": gpu["dedicated_gpu_count"],
            "gpu_name": gpu["gpu_name"],
            "gpus": gpu["gpus"],
            "total_vram_gb": gpu["total_vram_gb"],
            "free_vram_gb": gpu["free_vram_gb"],
            "safe_vram_gb": gpu["safe_vram_gb"],
            "gpu_util_str": gpu["gpu_util_str"],
            "vram_str": gpu["vram_str"],
            "safe_budget_gb": safe_budget,
            "fp16_safety_lock": mem["total_ram"] <= 16.5,
            "download_bps": net["download_bps"],
            "upload_bps": net["upload_bps"],
            "download_str": net["download_str"],
            "upload_str": net["upload_str"],
            "disk_total_gb": disk_total,
            "disk_free_gb": disk_free,
            "disk_total_str": disk_total_str,
            "disk_free_str": disk_free_str,
            "platform": f"{platform.system()} {platform.release()}",
            "recommended_tier": cls.get_recommended_quantization(safe_budget),
        }

    @staticmethod
    def get_recommended_quantization(safe_budget_gb: float) -> str:
        b = float(safe_budget_gb)
        if b >= 18.0:
            return "Up to 32B Dense / 50B MoE (IQ3_M / IQ4_XS)"
        if b >= 12.0:
            return "Up to 24B Dense / 30B MoE (IQ3_XS / IQ2_M)"
        if b >= 6.5:
            return "Up to 9B (Q4_K_M) / 14B (IQ3_M)"
        if b >= 3.5:
            return "Up to 4B (Q4_K_M) / 7B (IQ3_XS)"
        return "Ultra-Light 1.5B - 3B (Q4_K_M)"

    @classmethod
    def evaluate_model(
        cls,
        file_size_gb: float,
        n_ctx: int = 4096,
        param_b: float = 0.0,
        kv_cache_type: str = "q8_0",
        is_moe: bool = False,
    ) -> Tuple[str, str, bool]:
        est_b = param_b if param_b > 0 else max(1.0, file_size_gb / 0.58)
        spec = infer_arch_spec(param_b=est_b, weight_gb=file_size_gb, is_moe=is_moe)
        pf = cls.preflight_check(spec, ctx_size=n_ctx, kv_cache_type=kv_cache_type, is_pro=True)
        return (pf["status"], pf["message"], pf["fits"])
