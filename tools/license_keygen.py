#!/usr/bin/env python3
"""
Elzaine AI v0.0.4 — Owner Ed25519 License Key Generator CLI
============================================================
Keep `private_ed25519.pem` strictly SECRET (never commit or ship in the app!).
Embed ONLY the printed base64url PUBLIC key inside `core/licensing.py`.

Usage:
  1. Generate keypair:
       python3 tools/license_keygen.py init --out-dir ./keys
  2. Issue a Lifetime Pro key for a buyer (e.g., after Razorpay UPI payment):
       python3 tools/license_keygen.py issue --priv ./keys/private_ed25519.pem --email buyer@example.com
"""

import argparse
import base64
import json
from datetime import datetime, timezone
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def cmd_init(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    priv_path = out_dir / "private_ed25519.pem"
    pub_path = out_dir / "public_ed25519_b64url.txt"
    if priv_path.exists():
        raise SystemExit(f"Refusing to overwrite existing private key: {priv_path}")

    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_raw = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    priv_path.write_bytes(priv_pem)
    pub_b64 = _b64url(pub_raw)
    pub_path.write_text(pub_b64 + "\n", encoding="utf-8")

    print(f"[OK] Private key saved (KEEP SECRET): {priv_path}")
    print(f"[OK] Public key saved: {pub_path}")
    print("\nPaste this into DEFAULT_ED25519_PUBKEY_B64 in core/licensing.py:")
    print(pub_b64)


def cmd_issue(priv_path: Path, email: str, expires_at: str, order_id: str) -> None:
    priv = serialization.load_pem_private_key(priv_path.read_bytes(), password=None)
    if not isinstance(priv, Ed25519PrivateKey):
        raise SystemExit("Key file is not an Ed25519 private key.")

    payload = {
        "tier": "pro",
        "email": email.strip().lower(),
        "order_id": order_id.strip(),
        "issued_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expires_at": expires_at.strip() or None,
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    sig_bytes = priv.sign(payload_bytes)
    license_key = f"ELZ1.{_b64url(payload_bytes)}.{_b64url(sig_bytes)}"
    print(license_key)


def main() -> None:
    ap = argparse.ArgumentParser(description="Elzaine AI Ed25519 License Keygen")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Generate a new Ed25519 keypair")
    p_init.add_argument("--out-dir", type=Path, default=Path("./keys"))

    p_issue = sub.add_parser("issue", help="Sign an offline Pro license key")
    p_issue.add_argument("--priv", type=Path, required=True)
    p_issue.add_argument("--email", required=True)
    p_issue.add_argument("--expires-at", default="", help="Optional ISO-8601 expiry; blank = lifetime")
    p_issue.add_argument("--order-id", default="")

    args = ap.parse_args()
    if args.cmd == "init":
        cmd_init(args.out_dir)
    else:
        cmd_issue(args.priv, args.email, args.expires_at, args.order_id)


if __name__ == "__main__":
    main()
