# Elzaine AI — Android APK Architecture & Roadmap

> **Honest Technical Note:** The desktop release (`ElzaineAI-Setup-v0.0.4.exe`) uses Python + `pywebview` + Windows `llama.cpp` `.exe`/`.dll` binaries. It cannot be directly wrapped or converted into an Android `.apk`. Trying to bundle CPython + Windows DLLs for Android would fail or bloat past usability.

## Target Android Companion Stack (v0.1.0 Roadmap)

- **Shell:** Flutter (preferred for 60 fps telemetry charts & Material/glass dark UI) *or* Capacitor + thin Kotlin JNI plugin.
- **Inference Engine:** Native `llama.cpp` compiled via **Android NDK r27+** for `arm64-v8a` with:
  - `GGML_OPENCL` / Adreno GPU acceleration (optional Snapdragon backend)
  - CPU NEON / `dotprod` / `i8mm` quantized matmul fallback for universal Android devices
- **Memory Guard (Mobile):**
  - Phones typically have 6–12 GB unified LPDDR5X RAM with strict OS LMK (Low Memory Killer).
  - Default tier: **1B–4B models (`Q4_K_M` / `IQ4_XS`)**; clamp `--ctx-size` to `2048` and KV cache to `q8_0`/`q4_0`.
  - Reuse the exact KV-cache byte formula from `core/compatibility.py`.
- **Shared Assets & Monetization:**
  - Same `core/catalog_data.json` filtered to `param_b <= 4.0`.
  - Same **Ed25519 `ELZ1` offline license keys** (verified via pure Dart/Kotlin Ed25519 against the same embedded public key) so **one Pro purchase unlocks Desktop + Android**.
  - Same HTTP `Range` resumable `.gguf.part` downloads + SHA-256 verification.

## Milestones

1. **M1:** NDK build of `libllama.so` (`arm64-v8a`) + Kotlin/Dart FFI bridge (`loadModel`, `generateStream`, `unloadModel`).
2. **M2:** On-device model downloader (`?blobs=true` + WorkManager background resume).
3. **M3:** Dark glassmorphic chat UI + live RAM / thermal headroom bar.
4. **M4:** Signed release `.apk` distributed via **GitHub Releases** + waitlist launch from `elzaine-ai.pages.dev`.
