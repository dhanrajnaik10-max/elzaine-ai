#!/usr/bin/env python3
"""
Elzaine AI v0.0.4 — Official llama.cpp Runtime Fetcher
=======================================================
Fetches official prebuilt release binaries (`llama-server`, `llama-quantize`,
`llama-imatrix` + DLLs/SOs) from `ggml-org/llama.cpp` Releases, prints SHA-256,
and extracts cleanly into `tools/llama-cpp/`.

Usage:
  python3 tools/fetch_llama_cpp.py --check
  python3 tools/fetch_llama_cpp.py --backend cpu
  python3 tools/fetch_llama_cpp.py --backend cuda --tag b5000
"""

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "tools" / "llama-cpp"
GITHUB_API_LATEST = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
GITHUB_API_RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"
GITHUB_API_TAG = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _select_asset(assets: List[Dict], system: str, backend: str) -> Optional[Dict]:
    sys_low = system.lower()
    if sys_low.startswith("win"):
        patterns = (
            [r"^llama-.*win-cuda.*x64\.zip$", r"win-cuda.*x64\.zip$"] if backend == "cuda"
            else [r"win-vulkan-x64\.zip$"] if backend == "vulkan"
            else [r"bin-win-cpu-x64\.zip$", r"win-cpu-x64\.zip$", r"win-avx2-x64\.zip$"]
        )
    elif sys_low == "darwin":
        patterns = [r"macos-arm64\.zip$"] if platform.machine().lower() in ("arm64", "aarch64") else [r"macos-x64\.zip$"]
    else:
        patterns = [r"ubuntu-vulkan-x64\.zip$"] if backend == "vulkan" else [r"ubuntu-x64\.zip$"]

    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for a in assets:
            if rx.search(str(a.get("name", ""))):
                return a
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch official llama.cpp runtime binaries for Elzaine AI.")
    parser.add_argument("--backend", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--tag", default="latest", help="Release tag (e.g. b5000) or 'latest'.")
    parser.add_argument("--check", action="store_true", help="Only inspect existing tools/llama-cpp/ and print matching release URL.")
    parser.add_argument("--expected-sha256", default="", help="Optional SHA-256 digest to enforce before extraction.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    needed = ["llama-server", "llama-quantize", "llama-imatrix"]
    ext = ".exe" if os.name == "nt" else ""
    found = [b for b in needed if (OUT_DIR / f"{b}{ext}").is_file()]
    print(f"Runtime dir: {OUT_DIR}")
    print(f"Installed binaries: {found or 'none'}")

    def _fetch_json(api_url: str):
        req = urllib.request.Request(api_url, headers={"User-Agent": "ElzaineAI-Fetcher/0.0.4"})
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    url = GITHUB_API_LATEST if args.tag == "latest" else GITHUB_API_TAG.format(tag=args.tag)
    rel = _fetch_json(url)
    asset = _select_asset(rel.get("assets", []), platform.system(), args.backend)

    # ggml-org/llama.cpp 'latest' can be a meta-release (only nightly-tag.txt); scan recent b* builds.
    if not asset and args.tag == "latest":
        for cand in _fetch_json(GITHUB_API_RELEASES):
            hit = _select_asset(cand.get("assets", []), platform.system(), args.backend)
            if hit:
                rel = cand
                asset = hit
                break

    if not asset:
        print(f"ERROR: No matching asset found in release {rel.get('tag_name')} for {platform.system()}/{args.backend}.", file=sys.stderr)
        sys.exit(1)

    dl_url = str(asset["browser_download_url"])
    asset_name = str(asset["name"])
    print(f"Matched release: {rel.get('tag_name')} -> {asset_name}")
    print(f"URL: {dl_url}")
    if args.check:
        return

    tmp_zip = OUT_DIR / f".tmp-{asset_name}"
    print(f"Downloading {asset_name}...")
    urllib.request.urlretrieve(dl_url, tmp_zip)
    digest = _sha256_file(tmp_zip)
    print(f"SHA-256: {digest}")
    if args.expected_sha256 and digest.lower() != args.expected_sha256.strip().lower():
        tmp_zip.unlink(missing_ok=True)
        print("ERROR: SHA-256 mismatch! Archive deleted.", file=sys.stderr)
        sys.exit(2)

    with zipfile.ZipFile(tmp_zip, "r") as zf:
        zf.extractall(OUT_DIR)
    tmp_zip.unlink(missing_ok=True)
    # Ensure POSIX executables stay runnable
    if os.name != "nt":
        for p in OUT_DIR.rglob("llama-*"):
            if p.is_file() and not p.suffix:
                p.chmod(p.stat().st_mode | 0o755)
    print(f"Extracted cleanly to {OUT_DIR}")


if __name__ == "__main__":
    main()
