# Elzaine AI v0.0.4

**100% free and open-source (MIT License)** private, offline local LLM desktop app. Every optimization and tool is unlocked for everyone—zero paywalls, zero subscriptions, zero license keys, zero cloud tracking.

## Features (All Unlocked Free)

- **Ultra-lean footprint:** Zero `venv/`, zero Go/Rust sidecar bloat, compressed logo assets, and WAL-mode SQLite (`data/elzaine.db`).
- **Live 1 Hz WebSocket telemetry:** Zero-dependency RFC 6455 broadcaster (`core/ws_telemetry.py`) with real NVML/OS hardware discovery.
- **Full RAM & KV-Cache Optimization:** Exact `Safe_VRAM`, `Safe_RAM`, `Compute_Buffer`, KV-cache byte calculation (`f16` / `q8_0` / asymmetric `q8_0/q4_0` / `q4_0`), KV quality modes, and physical P-core thread auto-detection.
- **Dense & Surgical MoE Offloading:** `-ngl` layer splits, `--n-cpu-moe` and surgical `-ot` regex pinning, Dual-GPU `--tensor-split`, and automatic binary flag probing for older `llama.cpp` builds.
- **SSD Layer Streaming (`.elzpack`):** Bounded double-buffered layer sharding (~2 layers resident in RAM at once) with honest NVMe/SATA wait-time estimates.
- **Local Quantization Lab:** Dynamic `UD-*` routing, tensor-verified mixed-precision `--tensor-type` recipes, built-in multi-domain `calibration_sample.txt`, cached auto-`llama-imatrix`, and automatic FP16 cleanup.
- **Speculative Decoding & Prompt Caching:** Architecture/vocab-verified draft pairing with VRAM headroom gating, plus LRU-capped (`512 MB`) persistent `--slot-save-path` caching and `cache_prompt: true`.
- **Self-Healing OOM Retry Ladder:** Deduplicated adaptive-timeout step-downs with explicit `auto_healed` banners.
- **Hard OS/Hardware Safety Blocks:** Unconditionally blocks `< 2.0 GB` free OS disk, direct in-memory loads far above physical usable RAM+VRAM, physically impossible streaming, and heavy FP16 conversions on `≤ 16 GB` RAM.
- **Local OpenAI-Compatible API Server:** Plug into VS Code, Cursor, or local scripts at `/v1/chat/completions`.

## Quick Start

```bash
pip install -r requirements.txt
python3 tools/fetch_llama_cpp.py --backend cpu   # or cuda / vulkan
python3 main.py --health-check
python3 main.py
```

## Build Windows Installer

Push a `v*` tag to trigger `.github/workflows/build-windows.yml`, or build locally on Windows:

```powershell
.\build_windows.ps1 -FetchLlamaCpp -Backend cpu
```

## Run Tests

```bash
python3 -m unittest discover -s tests -v
```

## License & Safety Notice
Released under the [MIT License](LICENSE). See [TERMS.md](TERMS.md) for the hardware safety disclaimer. Contact: `elzaineai@gmail.com`.
