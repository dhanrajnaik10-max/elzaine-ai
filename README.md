# Elzaine AI v0.0.4

Private, 100% offline local LLM desktop application upgraded from the cleanest best-of-breed elements of `elzaine.ai.001`–`007` (`007` clean core + `003` 40-entry taxonomy + 4 flagship 20B–50B Dense/MoE Pro models).

## Highlights

- **Ultra-lean footprint:** Zero `venv/`, zero Go/Rust sidecar bloat, compressed logo assets (`2.66 MB` → `25.3 KB` WebP / `77.1 KB` PNG / `28.3 KB` ICO), and WAL-mode SQLite (`data/elzaine.db`).
- **Live 1 Hz WebSocket telemetry:** Zero-dependency RFC 6455 broadcaster (`core/ws_telemetry.py`) with real NVML/OS hardware discovery.
- **Pre-Flight RAM Guard & Smart Quantization:** Exact `Safe_VRAM`, `Safe_RAM`, `Compute_Buffer`, KV-cache byte calculation (`f16` / `q8_0` / `q4_0`), top-5 RAM-hungry process list, 1-click Auto-Compress, and 16 GB RAM Safety Lock.
- **Tier 1 & Tier 2 Compression:** Hugging Face `?blobs=true` exact GGUF routing + sharded grouping + resumable HTTP `Range` + SHA-256 verification; local `llama-quantize --max-buffer-size 2048 --state-file` Quantization Lab with auto-cleanup of FP16 intermediates.
- **Zero-leak `llama-server` lifecycle:** Dense `-ngl` and MoE `--n-cpu-moe` offloading, `--flash-attn on`, `--mmap` (never `--mlock` on ≤16 GB RAM), clean termination on switch/exit.
- **Offline Pro Licensing:** Ed25519 `ELZ1` signed keys (public key only in client) + Lemon Squeezy activation cached locally.
- **Zero-cost Distribution:** `build_windows.ps1` + `packaging/ElzaineAI.iss` for GitHub Releases, plus `website/` + `DEPLOY_CLOUDFLARE.md` for Cloudflare Pages Free Tier.

## Quick Start

```bash
pip install -r requirements.txt
python3 main.py --health-check
python3 main.py
```

Place `llama-server` / `llama-quantize` binaries from [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) inside `tools/llama-cpp/` (or on `PATH`).

## Running Verification Tests

```bash
python3 -m unittest discover -s tests -v
```
