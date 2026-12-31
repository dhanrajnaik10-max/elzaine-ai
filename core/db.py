"""
Elzaine AI v0.0.4 — Lightweight SQLite Storage Layer (data/elzaine.db)
======================================================================
Replaces bloated flat JSON files (ui_settings.json, chat_history.json,
installed_models.json, feedback.json) with WAL-mode SQLite storage.
Automatically migrates legacy JSON data once and strips oversized base64 keys.
"""

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from . import (
    DATA_DIR,
    DB_PATH,
    LEGACY_HISTORY_PATH,
    LEGACY_MODELS_PATH,
    LEGACY_SETTINGS_PATH,
)

logger = logging.getLogger("elzaine.db")

DEFAULT_SETTINGS: Dict[str, Any] = {
    "workspace_name": "Local Workspace",
    "default_profession": "general",
    "bg_image_path": "",
    "bg_opacity": 0.45,
    "bg_blur": 4,
    "chatbox_alpha": 0.56,
    "n_ctx": 4096,
    "kv_cache_type": "q8_0",
    "gpu_mode": "auto",
    "tensor_split": "",
    "api_server_enabled": False,
    "api_server_port": 8080,
    "language": "en-US",
    "voice_lang": "en-US",
    "auto_save_history": True,
    "stream_tokens": True,
    "daily_limit_mins": 180,
    "break_reminder_mins": 45,
    "break_reminder_enabled": True,
    "notify_completion": True,
    "notify_hardware": True,
    "active_ai_provider": "local",
    "display_name": "ELZAINE USER",
}

# Stale or bloated keys stripped during migration from v0.0.3 / v0.0.7 JSON
STRIPPED_LEGACY_KEYS = {
    "bg_image",
    "api_keys",
    "active_provider",
    "use_go_streamer",
    "use_rust_sanitizer",
    "plan_tier",
}

_SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL DEFAULT 'default',
    title TEXT NOT NULL,
    user_msg TEXT NOT NULL,
    assistant_msg TEXT NOT NULL,
    profession TEXT NOT NULL DEFAULT 'general',
    model_name TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_created ON chat_history(id DESC);

CREATE TABLE IF NOT EXISTS installed_models (
    name TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    repo_id TEXT NOT NULL DEFAULT '',
    file_path TEXT NOT NULL DEFAULT '',
    size_gb REAL NOT NULL DEFAULT 0.0,
    quant TEXT NOT NULL DEFAULT '',
    param_b REAL NOT NULL DEFAULT 0.0,
    is_moe INTEGER NOT NULL DEFAULT 0,
    sha256 TEXT NOT NULL DEFAULT '',
    shard_count INTEGER NOT NULL DEFAULT 1,
    installed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS downloads (
    model_name TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    repo_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    shard_files_json TEXT NOT NULL DEFAULT '[]',
    expected_sha256 TEXT NOT NULL DEFAULT '',
    downloaded_bytes INTEGER NOT NULL DEFAULT 0,
    total_bytes INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'queued',
    speed_bps REAL NOT NULL DEFAULT 0.0,
    message TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS license_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    tier TEXT NOT NULL DEFAULT 'free',
    license_key TEXT NOT NULL DEFAULT '',
    activation_mode TEXT NOT NULL DEFAULT '',
    email TEXT NOT NULL DEFAULT '',
    instance_id TEXT NOT NULL DEFAULT '',
    activated_at TEXT NOT NULL DEFAULT '',
    expires_at TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    verified_offline INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS provider_keys (
    provider TEXT PRIMARY KEY,
    api_key TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    base_url TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    rating INTEGER NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ElzaineDB:
    """Thread-safe lightweight SQLite repository for Elzaine AI."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()
        self._migrate_legacy_files_once()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            conn.execute(
                """
                INSERT OR IGNORE INTO license_state
                (id, tier, updated_at) VALUES (1, 'free', ?)
                """,
                (_utc_now_iso(),),
            )
            conn.commit()

    def _migrate_legacy_files_once(self) -> None:
        """One-time migration from legacy JSON files in data/."""
        if self.get_setting("_legacy_migrated", False):
            return

        if LEGACY_SETTINGS_PATH.is_file():
            try:
                raw = json.loads(LEGACY_SETTINGS_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cleaned = {
                        k: v for k, v in raw.items()
                        if k not in STRIPPED_LEGACY_KEYS
                        and not (isinstance(v, str) and len(v) > 8192)
                    }
                    custom_bg = DATA_DIR / "custom_bg.webp"
                    if custom_bg.is_file():
                        cleaned["bg_image_path"] = str(custom_bg)
                    if cleaned:
                        self.update_settings(cleaned)
                    logger.info(
                        "Migrated %d clean settings keys from legacy ui_settings.json",
                        len(cleaned),
                    )
            except (OSError, ValueError, TypeError) as err:
                logger.warning("Skipping legacy settings migration: %s", err)

        if LEGACY_HISTORY_PATH.is_file():
            try:
                rows = json.loads(LEGACY_HISTORY_PATH.read_text(encoding="utf-8"))
                if isinstance(rows, list) and not self.get_chat_history(limit=1):
                    for item in reversed(rows[:100]):
                        if isinstance(item, dict) and item.get("user"):
                            self.append_chat(
                                user_msg=str(item.get("user", "")),
                                assistant_msg=str(item.get("assistant", "")),
                                profession=str(item.get("profession", "general")),
                                title=str(item.get("title", "")),
                            )
            except (OSError, ValueError) as err:
                logger.warning("Skipping legacy chat history migration: %s", err)

        if LEGACY_MODELS_PATH.is_file():
            try:
                models = json.loads(LEGACY_MODELS_PATH.read_text(encoding="utf-8"))
                if isinstance(models, list):
                    for m in models:
                        if isinstance(m, dict) and m.get("name"):
                            self.upsert_installed_model(
                                name=str(m["name"]),
                                title=str(m.get("title", m["name"])),
                                repo_id=str(m.get("repo_id", "")),
                                size_gb=float(m.get("size_gb", 0.0) or 0.0),
                            )
            except (OSError, ValueError) as err:
                logger.warning("Skipping legacy models migration: %s", err)

        self.set_setting("_legacy_migrated", True)

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM settings WHERE key = ?",
                (key,),
            ).fetchone()
            if not row:
                return default
            try:
                return json.loads(row["value_json"])
            except ValueError:
                return default

    def set_setting(self, key: str, value: Any) -> None:
        if key in STRIPPED_LEGACY_KEYS:
            return
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO settings(key, value_json, updated_at)
                VALUES(?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), now),
            )
            conn.commit()

    def get_all_settings(self) -> Dict[str, Any]:
        result = dict(DEFAULT_SETTINGS)
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
            for r in rows:
                k = r["key"]
                if k.startswith("_") or k in STRIPPED_LEGACY_KEYS:
                    continue
                try:
                    result[k] = json.loads(r["value_json"])
                except ValueError:
                    continue
        return result

    def update_settings(self, updates: Dict[str, Any]) -> None:
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            for k, v in updates.items():
                if k in STRIPPED_LEGACY_KEYS:
                    continue
                if isinstance(v, str) and v.startswith("data:image") and len(v) > 4096:
                    # Never persist raw base64 wallpapers in SQLite/JSON settings
                    continue
                conn.execute(
                    """
                    INSERT INTO settings(key, value_json, updated_at)
                    VALUES(?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at
                    """,
                    (str(k), json.dumps(v), now),
                )
            conn.commit()

    # ------------------------------------------------------------------
    # Chat history
    # ------------------------------------------------------------------
    def append_chat(
        self,
        user_msg: str,
        assistant_msg: str,
        profession: str = "general",
        model_name: str = "",
        title: str = "",
        session_id: str = "default",
    ) -> int:
        clean_title = title.strip() or (
            user_msg[:42] + ("..." if len(user_msg) > 42 else "")
        )
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_history
                (session_id, title, user_msg, assistant_msg, profession, model_name, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, clean_title, user_msg, assistant_msg, profession, model_name, now),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def get_chat_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, title, user_msg, assistant_msg,
                       profession, model_name, created_at
                FROM chat_history ORDER BY id DESC LIMIT ?
                """,
                (max(1, min(int(limit), 500)),),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "session_id": r["session_id"],
                    "title": r["title"],
                    "user": r["user_msg"],
                    "assistant": r["assistant_msg"],
                    "profession": r["profession"],
                    "model_name": r["model_name"],
                    "timestamp": r["created_at"],
                }
                for r in rows
            ]

    def clear_chat_history(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM chat_history")
            conn.commit()

    # ------------------------------------------------------------------
    # Installed models
    # ------------------------------------------------------------------
    def upsert_installed_model(
        self,
        name: str,
        title: str = "",
        repo_id: str = "",
        file_path: str = "",
        size_gb: float = 0.0,
        quant: str = "",
        param_b: float = 0.0,
        is_moe: bool = False,
        sha256: str = "",
        shard_count: int = 1,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO installed_models
                (name, title, repo_id, file_path, size_gb, quant, param_b, is_moe,
                 sha256, shard_count, installed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    title = excluded.title,
                    repo_id = excluded.repo_id,
                    file_path = excluded.file_path,
                    size_gb = excluded.size_gb,
                    quant = excluded.quant,
                    param_b = excluded.param_b,
                    is_moe = excluded.is_moe,
                    sha256 = excluded.sha256,
                    shard_count = excluded.shard_count
                """,
                (
                    name,
                    title or name,
                    repo_id,
                    file_path,
                    float(size_gb),
                    quant,
                    float(param_b),
                    1 if is_moe else 0,
                    sha256,
                    int(shard_count),
                    _utc_now_iso(),
                ),
            )
            conn.commit()

    def list_installed_models(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM installed_models ORDER BY installed_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def remove_installed_model(self, name: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM installed_models WHERE name = ?", (name,))
            conn.commit()

    # ------------------------------------------------------------------
    # Download states
    # ------------------------------------------------------------------
    def upsert_download(self, record: Dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO downloads
                (model_name, title, repo_id, filename, shard_files_json,
                 expected_sha256, downloaded_bytes, total_bytes, status,
                 speed_bps, message, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_name) DO UPDATE SET
                    title = excluded.title,
                    repo_id = excluded.repo_id,
                    filename = excluded.filename,
                    shard_files_json = excluded.shard_files_json,
                    expected_sha256 = excluded.expected_sha256,
                    downloaded_bytes = excluded.downloaded_bytes,
                    total_bytes = excluded.total_bytes,
                    status = excluded.status,
                    speed_bps = excluded.speed_bps,
                    message = excluded.message,
                    updated_at = excluded.updated_at
                """,
                (
                    str(record["model_name"]),
                    str(record.get("title", record["model_name"])),
                    str(record.get("repo_id", "")),
                    str(record.get("filename", record["model_name"])),
                    json.dumps(record.get("shard_files", [])),
                    str(record.get("expected_sha256", "")),
                    int(record.get("downloaded_bytes", 0)),
                    int(record.get("total_bytes", 0)),
                    str(record.get("status", "queued")),
                    float(record.get("speed_bps", 0.0)),
                    str(record.get("message", "")),
                    _utc_now_iso(),
                ),
            )
            conn.commit()

    def list_downloads(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM downloads ORDER BY updated_at DESC").fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                try:
                    d["shard_files"] = json.loads(d.pop("shard_files_json", "[]"))
                except ValueError:
                    d["shard_files"] = []
                out.append(d)
            return out

    def delete_download(self, model_name: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM downloads WHERE model_name = ?", (model_name,))
            conn.commit()

    # ------------------------------------------------------------------
    # License state
    # ------------------------------------------------------------------
    def get_license_state(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM license_state WHERE id = 1").fetchone()
            if not row:
                return {"tier": "free", "verified_offline": False}
            d = dict(row)
            try:
                d["payload"] = json.loads(d.pop("payload_json", "{}"))
            except ValueError:
                d["payload"] = {}
            d["verified_offline"] = bool(d.get("verified_offline"))
            return d

    def save_license_state(
        self,
        tier: str,
        license_key: str = "",
        activation_mode: str = "",
        email: str = "",
        instance_id: str = "",
        activated_at: str = "",
        expires_at: str = "",
        payload: Optional[Dict[str, Any]] = None,
        verified_offline: bool = False,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE license_state SET
                    tier = ?,
                    license_key = ?,
                    activation_mode = ?,
                    email = ?,
                    instance_id = ?,
                    activated_at = ?,
                    expires_at = ?,
                    payload_json = ?,
                    verified_offline = ?,
                    updated_at = ?
                WHERE id = 1
                """,
                (
                    tier,
                    license_key,
                    activation_mode,
                    email,
                    instance_id,
                    activated_at,
                    expires_at,
                    json.dumps(payload or {}),
                    1 if verified_offline else 0,
                    _utc_now_iso(),
                ),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Local BYOK Online AI provider keys (never echoed unmasked to UI)
    # ------------------------------------------------------------------
    def set_provider_config(
        self,
        provider: str,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        prov = str(provider).strip().lower()
        if not prov:
            return
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT api_key, model, base_url FROM provider_keys WHERE provider = ?",
                (prov,),
            ).fetchone()
            cur_key = existing["api_key"] if existing else ""
            cur_model = existing["model"] if existing else ""
            cur_base = existing["base_url"] if existing else ""
            new_key = cur_key if api_key is None else str(api_key).strip()
            new_model = cur_model if model is None else str(model).strip()
            new_base = cur_base if base_url is None else str(base_url).strip()
            conn.execute(
                """
                INSERT INTO provider_keys(provider, api_key, model, base_url, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(provider) DO UPDATE SET
                    api_key = excluded.api_key,
                    model = excluded.model,
                    base_url = excluded.base_url,
                    updated_at = excluded.updated_at
                """,
                (prov, new_key, new_model, new_base, _utc_now_iso()),
            )
            conn.commit()

    def get_provider_config(self, provider: str) -> Dict[str, Any]:
        prov = str(provider).strip().lower()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT provider, api_key, model, base_url, updated_at FROM provider_keys WHERE provider = ?",
                (prov,),
            ).fetchone()
            return dict(row) if row else {"provider": prov, "api_key": "", "model": "", "base_url": "", "updated_at": ""}

    def list_provider_configs(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT provider, api_key, model, base_url, updated_at FROM provider_keys ORDER BY provider"
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_provider_key(self, provider: str) -> None:
        prov = str(provider).strip().lower()
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM provider_keys WHERE provider = ?", (prov,))
            conn.commit()

    # ------------------------------------------------------------------
    # Feedback & summary
    # ------------------------------------------------------------------
    def add_feedback(self, category: str, rating: int, message: str) -> int:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback(category, rating, message, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (str(category).strip(), int(rating), str(message).strip(), _utc_now_iso()),
            )
            conn.commit()
            row = conn.execute("SELECT COUNT(*) AS cnt FROM feedback").fetchone()
            return int(row["cnt"]) if row else 0

    def get_summary_counts(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            h_cnt = conn.execute("SELECT COUNT(*) AS c FROM chat_history").fetchone()["c"]
            m_cnt = conn.execute("SELECT COUNT(*) AS c FROM installed_models").fetchone()["c"]
            d_cnt = conn.execute("SELECT COUNT(*) AS c FROM downloads").fetchone()["c"]
        db_bytes = self.db_path.stat().st_size if self.db_path.is_file() else 0
        return {
            "db_path": str(self.db_path),
            "db_size_kb": round(db_bytes / 1024.0, 1),
            "history_count": int(h_cnt),
            "models_count": int(m_cnt),
            "downloads_count": int(d_cnt),
        }
