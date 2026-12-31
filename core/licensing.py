"""
Elzaine AI v0.0.4 — Open-Source Feature & Settings Manager
===========================================================
Elzaine AI is 100% free and open source (MIT License). All features—including
20B–50B+ Dense/MoE offloading, q4_0 & asymmetric q8_0/q4_0 KV compression,
SSD Layer Streaming (.elzpack), Local Quantization Lab, Speculative Decoding,
Prompt Caching, Dual-GPU splitting, and Local OpenAI API—are unlocked for everyone.
Hard OS/hardware safety blocks remain active in core/compatibility.py.
"""

from typing import Any, Dict, Optional

from .db import ElzaineDB

PRO_RECOMMENDED_MAX_PARAM_B = 50.0
FREE_MAX_PARAM_B = 9999.0

ALL_FEATURES = {
    "native_unoptimized_any_size",
    "models_up_to_9b",
    "large_models_20b_50b",
    "download_any_model",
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
    "hardware_telemetry_ws",
    "hf_browser_resumable_dl",
    "standard_chat",
}


class ElzaineLicenseManager:
    """Unlocked open-source settings/feedback wrapper (kept compatible with callers)."""

    def __init__(self, db: ElzaineDB, public_key_b64: Optional[str] = None) -> None:
        self.db = db

    def is_pro(self) -> bool:
        return True

    def has_feature(self, feature_name: str) -> bool:
        return True

    def activate_license_key(self, key_str: str = "") -> Dict[str, Any]:
        return {
            "success": True,
            "message": "Elzaine AI is 100% free and open source — all features are already unlocked!",
            "status": self.get_status(),
        }

    def deactivate_license(self) -> Dict[str, Any]:
        return {"success": True, "status": self.get_status()}

    def get_status(self) -> Dict[str, Any]:
        return {
            "tier": "free_open",
            "tier_label": "Free & Open Source (MIT)",
            "is_pro": True,
            "free_max_param_b": FREE_MAX_PARAM_B,
            "activation_mode": "open_source",
            "email": "",
            "key_masked": "",
            "activated_at": "",
            "expires_at": "",
            "features": {name: True for name in sorted(ALL_FEATURES)},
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
