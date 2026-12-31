"""
Elzaine AI v0.0.4 — Freemium Monetization & Offline License Verification
=========================================================================
Supports:
  1. Offline Ed25519 cryptographically signed license keys:
       ELZ1.<base64url-json-payload>.<base64url-ed25519-signature>
     Verified strictly with the embedded PUBLIC key (zero secret in client!).
  2. Lemon Squeezy free License Activation API (`/v1/licenses/activate`) with
     local SQLite caching so Pro works 100% offline after initial activation.
  3. Clear Free vs. Pro feature gating (Free <= 9B; Pro unlocks 20B-50B,
     Local Quantization Lab, Dual-GPU splitting, q4_0 KV compression, and
     Local OpenAI-compatible API server).
"""

import base64
import hashlib
import json
import logging
import os
import platform
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .db import ElzaineDB

try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    CRYPTO_AVAILABLE = True
except ImportError:
    Ed25519PublicKey = None  # type: ignore
    CRYPTO_AVAILABLE = False

logger = logging.getLogger("elzaine.licensing")

# Embedded Ed25519 public key (base64url 32 bytes) — safe to ship in client.
# Private signing key lives ONLY in gitignored keys/private_ed25519.pem.
DEFAULT_ED25519_PUBKEY_B64 = os.environ.get(
    "ELZAINE_PUBKEY_B64",
    "PLQt-fjEZJgtVDmzdEIqN6po0vilELR3H4KhZkx_38E",
)

# Lemon Squeezy public activation endpoint (free tier, no API key required for /activate)
LEMON_SQUEEZY_ACTIVATE_URL = "https://api.lemonsqueezy.com/v1/licenses/activate"
# Legacy constant retained for informational UI/comparisons; Free is no longer capped by param count
# when a model fits natively without RAM/KV/MoE/SSD optimization.
FREE_MAX_PARAM_B = 9.5
PRO_RECOMMENDED_MAX_PARAM_B = 50.0

PRO_FEATURES = {
    "large_models_20b_50b",
    "ram_kv_optimization",
    "moe_offloading",
    "quantization_lab",
    "mixed_precision_quant",
    "ssd_layer_streaming",
    "speculative_decoding",
    "prompt_disk_caching",
    "self_healing_oom_ladder",
    "dual_gpu_split",
    "kv_cache_q4_0",
    "openai_api_server",
}

FREE_FEATURES = {
    "native_unoptimized_any_size",
    "models_up_to_9b",
    "download_any_model",
    "hardware_telemetry_ws",
    "hf_browser_resumable_dl",
    "standard_chat",
}


def _b64url_decode(data: str) -> bytes:
    pad = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode((data + pad).encode("ascii"))


def _machine_fingerprint() -> str:
    raw = f"{platform.node()}|{platform.system()}|{platform.machine()}|{os.environ.get('USER', '')}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class ElzaineLicenseManager:
    """Manages Free vs. Pro license activation, offline caching, and settings."""

    def __init__(self, db: ElzaineDB, public_key_b64: Optional[str] = None) -> None:
        self.db = db
        self._pubkey_b64 = (public_key_b64 or DEFAULT_ED25519_PUBKEY_B64).strip()

    def _load_public_key(self) -> Optional[Any]:
        if not CRYPTO_AVAILABLE or Ed25519PublicKey is None:
            return None
        if not self._pubkey_b64 or self._pubkey_b64.startswith("REPLACE_WITH_"):
            return None
        try:
            raw = _b64url_decode(self._pubkey_b64)
            if len(raw) != 32:
                return None
            return Ed25519PublicKey.from_public_bytes(raw)
        except Exception as err:
            logger.warning("Invalid Ed25519 public key config: %s", err)
            return None

    def verify_offline_ed25519_key(self, key_str: str) -> Tuple[bool, str, Dict[str, Any]]:
        """Verifies an ELZ1.<payload>.<sig> offline cryptographic Pro license key."""
        clean = str(key_str).strip()
        parts = clean.split(".")
        if len(parts) != 3 or parts[0] != "ELZ1":
            return False, "Not an ELZ1 offline signed key.", {}

        pub = self._load_public_key()
        if pub is None:
            return (
                False,
                "Offline Ed25519 public key is not configured in this build yet. "
                "Generate one with tools/license_keygen.py init.",
                {},
            )

        try:
            payload_bytes = _b64url_decode(parts[1])
            sig_bytes = _b64url_decode(parts[2])
            pub.verify(sig_bytes, payload_bytes)
            payload = json.loads(payload_bytes.decode("utf-8"))
        except Exception as err:
            return False, f"Invalid cryptographic license signature: {err}", {}

        if not isinstance(payload, dict) or str(payload.get("tier", "")).lower() != "pro":
            return False, "License payload does not grant Pro tier.", {}

        exp = payload.get("expires_at")
        if exp:
            try:
                exp_dt = datetime.fromisoformat(str(exp).replace("Z", "+00:00"))
                if datetime.now(timezone.utc) > exp_dt:
                    return False, f"License expired on {exp}.", payload
            except ValueError:
                return False, "Malformed license expiry timestamp.", payload

        return True, "Valid offline Ed25519 Pro license.", payload

    def activate_via_lemon_squeezy(self, key_str: str) -> Tuple[bool, str, Dict[str, Any]]:
        """Calls Lemon Squeezy free /v1/licenses/activate API and caches locally for offline use."""
        clean = str(key_str).strip()
        instance_name = f"ElzaineAI-{_machine_fingerprint()}"
        form = urllib.parse.urlencode({"license_key": clean, "instance_name": instance_name}).encode("utf-8")
        req = urllib.request.Request(
            LEMON_SQUEEZY_ACTIVATE_URL,
            data=form,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "ElzaineAI/0.0.4",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            try:
                body = json.loads(err.read().decode("utf-8"))
                return False, str(body.get("error") or f"HTTP {err.code}"), {}
            except Exception:
                return False, f"License server rejected key (HTTP {err.code}).", {}
        except Exception as err:
            return False, f"Could not reach Lemon Squeezy activation API: {err}", {}

        if not data.get("activated"):
            return False, str(data.get("error") or "License key could not be activated."), {}

        meta = data.get("meta") or {}
        lic_obj = data.get("license_key") or {}
        instance = data.get("instance") or {}
        payload = {
            "tier": "pro",
            "provider": "lemonsqueezy",
            "email": str(meta.get("customer_email", "")),
            "product_name": str(meta.get("product_name", "Elzaine AI Pro")),
            "expires_at": lic_obj.get("expires_at") or "",
            "instance_id": str(instance.get("id", "")),
        }
        return True, "Activated via Lemon Squeezy (cached for 100% offline use).", payload

    def activate_license_key(self, key_str: str) -> Dict[str, Any]:
        """Activates either an offline ELZ1 Ed25519 key or a Lemon Squeezy / Gumroad key."""
        clean = str(key_str).strip()
        if not clean:
            return {"success": False, "message": "Please enter a license key."}

        # 1. Try offline Ed25519 cryptographic verification first
        if clean.startswith("ELZ1."):
            ok, msg, payload = self.verify_offline_ed25519_key(clean)
            if not ok:
                return {"success": False, "message": msg}
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            self.db.save_license_state(
                tier="pro",
                license_key=clean,
                activation_mode="ed25519_offline",
                email=str(payload.get("email", "")),
                instance_id=_machine_fingerprint(),
                activated_at=now,
                expires_at=str(payload.get("expires_at") or ""),
                payload=payload,
                verified_offline=True,
            )
            return {
                "success": True,
                "message": "Elzaine AI Pro unlocked (100% offline cryptographic verification)!",
                "status": self.get_status(),
            }

        # 2. Otherwise activate online via Lemon Squeezy free API and cache locally
        ok, msg, payload = self.activate_via_lemon_squeezy(clean)
        if not ok:
            return {"success": False, "message": msg}

        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.db.save_license_state(
            tier="pro",
            license_key=clean,
            activation_mode="lemonsqueezy_cached",
            email=str(payload.get("email", "")),
            instance_id=str(payload.get("instance_id", "")),
            activated_at=now,
            expires_at=str(payload.get("expires_at") or ""),
            payload=payload,
            verified_offline=True,
        )
        return {
            "success": True,
            "message": "Elzaine AI Pro activated and cached for offline use!",
            "status": self.get_status(),
        }

    def deactivate_license(self) -> Dict[str, Any]:
        self.db.save_license_state(tier="free", verified_offline=False)
        return {"success": True, "status": self.get_status()}

    def is_pro(self) -> bool:
        state = self.db.get_license_state()
        if str(state.get("tier", "free")).lower() != "pro":
            return False
        # Re-verify Ed25519 keys offline every check (prevents DB tampering)
        if state.get("activation_mode") == "ed25519_offline":
            ok, _, _ = self.verify_offline_ed25519_key(str(state.get("license_key", "")))
            return ok
        exp = state.get("expires_at")
        if exp:
            try:
                exp_dt = datetime.fromisoformat(str(exp).replace("Z", "+00:00"))
                if datetime.now(timezone.utc) > exp_dt:
                    return False
            except ValueError:
                pass
        return bool(state.get("license_key"))

    def has_feature(self, feature_name: str) -> bool:
        if feature_name in FREE_FEATURES:
            return True
        if feature_name in PRO_FEATURES:
            return self.is_pro()
        return False

    def get_status(self) -> Dict[str, Any]:
        state = self.db.get_license_state()
        pro = self.is_pro()
        key = str(state.get("license_key", ""))
        masked = f"{key[:8]}...{key[-4:]}" if len(key) > 14 else ("*" * len(key))
        return {
            "tier": "pro" if pro else "free",
            "tier_label": "Elzaine Pro (Lifetime)" if pro else "Elzaine Free",
            "is_pro": pro,
            "free_max_param_b": FREE_MAX_PARAM_B,
            "activation_mode": state.get("activation_mode", "") if pro else "",
            "email": state.get("email", "") if pro else "",
            "key_masked": masked if pro else "",
            "activated_at": state.get("activated_at", "") if pro else "",
            "expires_at": state.get("expires_at", "") if pro else "",
            "features": {
                "large_models_20b_50b": pro,
                "moe_offloading": pro,
                "quantization_lab": pro,
                "dual_gpu_split": pro,
                "kv_cache_q4_0": pro,
                "openai_api_server": pro,
            },
            "checkout_urls": {
                "global_lemonsqueezy": "https://elzaine.lemonsqueezy.com/buy/pro-lifetime",
                "india_razorpay": "https://pages.razorpay.com/elzaine-ai-pro",
            },
            "pricing": {
                "global_usd": "$15 one-time",
                "india_inr": "₹799 one-time",
            },
        }

    # Settings & feedback wrappers backed by SQLite
    def load_ui_settings(self) -> Dict[str, Any]:
        return self.db.get_all_settings()

    def save_ui_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        self.db.update_settings(updates)
        return {"success": True}

    def submit_feedback(self, category: str, rating: int, message: str) -> Dict[str, Any]:
        count = self.db.add_feedback(category, rating, message)
        return {"success": True, "count": count}
