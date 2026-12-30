"""
Elzaine AI v0.0.4 — Core Package Initialization
================================================
Centralizes cross-platform runtime directories (AppData on Windows, XDG or
local project folder during development) and configures lightweight logging.
"""

import logging
import os
import sys
from pathlib import Path

APP_NAME = "ElzaineAI"
APP_VERSION = "0.0.4"

# Bundle/source root (read-only inside PyInstaller installs)
if getattr(sys, "frozen", False):
    BASE_DIR: Path = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent.parent

UI_DIR: Path = BASE_DIR / "ui"
TOOLS_DIR: Path = BASE_DIR / "tools"
LLAMA_CPP_DIR: Path = TOOLS_DIR / "llama-cpp"


def _resolve_user_root() -> Path:
    """Uses writable per-user storage when installed/frozen, else repo dir."""
    env_override = os.environ.get("ELZAINE_HOME", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    if getattr(sys, "frozen", False):
        if os.name == "nt":
            local_app_data = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
            if local_app_data:
                return Path(local_app_data) / APP_NAME
        return Path.home() / f".{APP_NAME.lower()}"
    return BASE_DIR


USER_ROOT: Path = _resolve_user_root()
DATA_DIR: Path = USER_ROOT / "data"
MODELS_DIR: Path = USER_ROOT / "models"
DB_PATH: Path = DATA_DIR / "elzaine.db"
LEGACY_SETTINGS_PATH: Path = DATA_DIR / "ui_settings.json"
LEGACY_HISTORY_PATH: Path = DATA_DIR / "chat_history.json"
LEGACY_MODELS_PATH: Path = DATA_DIR / "installed_models.json"
LEGACY_USERS_CSV_PATH: Path = DATA_DIR / "users.csv"

for _d in (DATA_DIR, MODELS_DIR, UI_DIR):
    _d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("elzaine.core")

__all__ = [
    "APP_NAME",
    "APP_VERSION",
    "BASE_DIR",
    "USER_ROOT",
    "UI_DIR",
    "TOOLS_DIR",
    "LLAMA_CPP_DIR",
    "DATA_DIR",
    "MODELS_DIR",
    "DB_PATH",
    "LEGACY_SETTINGS_PATH",
    "LEGACY_HISTORY_PATH",
    "LEGACY_MODELS_PATH",
    "LEGACY_USERS_CSV_PATH",
    "logger",
]
