"""
Elzaine AI v0.0.4 — Native Desktop Entry Point
=================================================
Lightweight pywebview shell (<150-200 MB idle RAM) backed by SQLite,
1 Hz WebSocket telemetry, managed llama-server lifecycle, smart HF
?blobs=true quant routing, Quantization Lab, and hard OS/hardware safety guards.
"""

import atexit
import base64
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR: Path = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    import webview  # type: ignore
except ImportError:
    webview = None

from core import APP_VERSION, DATA_DIR, MODELS_DIR, UI_DIR, logger
from core.compatibility import ElzaineCompatibilityEngine
from core.db import ElzaineDB
from core.engine import ElzaineInferenceEngine
from core.licensing import ElzaineLicenseManager
from core.ws_telemetry import WebSocketTelemetryServer


class ElzaineDesktopAPI:
    """Minimal JS-to-Python API bridge exposed to pywebview."""

    def __init__(self) -> None:
        self.db = ElzaineDB()
        self.licensing = ElzaineLicenseManager(self.db)
        self.engine = ElzaineInferenceEngine(self.db, license_checker=self.licensing)
        self.ws_server = WebSocketTelemetryServer(
            snapshot_fn=self.get_telemetry,
            host="127.0.0.1",
            port=18765,
            interval_sec=1.0,
        )
        self.ws_url = self.ws_server.start()
        atexit.register(self.shutdown)

    # ------------------------------------------------------------------
    # Telemetry & Bootstrap
    # ------------------------------------------------------------------
    def get_bootstrap_info(self) -> Dict[str, Any]:
        return {
            "app_version": APP_VERSION,
            "ws_url": self.ws_url,
            "license": self.licensing.get_status(),
            "settings": self.licensing.load_ui_settings(),
            "server": self.engine.get_server_status(),
            "telemetry": self.get_telemetry(),
            "vault": self.get_vault_summary(),
        }

    def get_telemetry(self) -> Dict[str, Any]:
        snap = ElzaineCompatibilityEngine.get_system_stats()
        snap["ws_url"] = self.ws_url
        snap["server"] = self.engine.get_server_status()
        return snap

    def get_ws_url(self) -> str:
        return self.ws_url

    # ------------------------------------------------------------------
    # License & Monetization (Free vs. Pro)
    # ------------------------------------------------------------------
    def get_license_status(self) -> Dict[str, Any]:
        return self.licensing.get_status()

    def activate_license_key(self, key: str) -> Dict[str, Any]:
        return self.licensing.activate_license_key(key)

    def deactivate_license(self) -> Dict[str, Any]:
        res = self.licensing.deactivate_license()
        # Ensure Pro-only services stop immediately if downgraded
        self.engine.toggle_openai_api_server(False)
        return res

    # ------------------------------------------------------------------
    # Settings & Wallpaper (Compressed file on disk, never base64 in JSON)
    # ------------------------------------------------------------------
    def save_ui_settings(self, settings: Dict[str, Any]) -> Dict[str, Any]:
        return self.licensing.save_ui_settings(settings)

    def load_ui_settings(self) -> Dict[str, Any]:
        return self.licensing.load_ui_settings()

    def save_custom_wallpaper(self, data_url: str) -> Dict[str, Any]:
        """Stores uploaded wallpaper as compressed WebP in data/custom_bg.webp."""
        if not data_url:
            wp = DATA_DIR / "custom_bg.webp"
            wp.unlink(missing_ok=True)
            self.db.set_setting("bg_image_path", "")
            return {"success": True, "path": ""}
        try:
            _, b64 = data_url.split(",", 1)
            raw = base64.b64decode(b64)
            tmp = DATA_DIR / "_tmp_wallpaper.bin"
            wp = DATA_DIR / "custom_bg.webp"
            tmp.write_bytes(raw)
            try:
                from PIL import Image
                im = Image.open(tmp).convert("RGB")
                im.thumbnail((1920, 1080), Image.Resampling.LANCZOS)
                im.save(wp, "WEBP", quality=78, method=6)
            finally:
                tmp.unlink(missing_ok=True)
            self.db.set_setting("bg_image_path", str(wp))
            return {"success": True, "path": str(wp)}
        except Exception as err:
            return {"success": False, "message": str(err)}

    def submit_feedback(self, category: str, rating: int, message: str) -> Dict[str, Any]:
        return self.licensing.submit_feedback(category, rating, message)

    # ------------------------------------------------------------------
    # Models, Tier 1 Smart Quant Routing & Downloads
    # ------------------------------------------------------------------
    def list_models(self) -> List[Dict[str, Any]]:
        return self.engine.list_downloaded_models()

    def list_catalog_models(self) -> List[Dict[str, Any]]:
        return self.engine.get_all_catalog_models()

    def inspect_hf_repo_quants(self, repo_id: str, param_b: float = 0.0) -> Dict[str, Any]:
        return self.engine.inspect_hf_repo_quants(repo_id, param_b=param_b)

    def search_huggingface(self, query: str = "") -> List[Dict[str, Any]]:
        return self.engine.search_huggingface_hub(query=query, limit=30)

    def install_catalog_model(
        self,
        model_name: str,
        title: str = "",
        size_gb: float = 4.7,
        repo_id: str = "",
        filename: str = "",
        force_download: bool = False,
    ) -> Dict[str, Any]:
        return self.engine.start_download(
            model_name=model_name,
            title=title,
            size_gb=size_gb,
            repo_id=repo_id,
            filename=filename,
            force_download=force_download,
        )

    def pause_model_download(self, model_name: str) -> Dict[str, Any]:
        return self.engine.pause_download(model_name)

    def resume_model_download(self, model_name: str) -> Dict[str, Any]:
        return self.engine.resume_download(model_name)

    def restart_model_download(self, model_name: str) -> Dict[str, Any]:
        return self.engine.restart_download(model_name)

    def get_download_progress(self) -> Dict[str, Dict[str, Any]]:
        return self.engine.get_download_progress()

    def remove_installed_model(self, model_name: str) -> Dict[str, Any]:
        return self.engine.remove_installed_model(model_name)

    # ------------------------------------------------------------------
    # Pre-Flight RAM Guard, Inference & Quantization Lab
    # ------------------------------------------------------------------
    def preflight_check_model(
        self,
        filename: str,
        ctx_size: Optional[int] = None,
        kv_cache_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.engine.preflight_for_model(filename, ctx_size=ctx_size, kv_cache_type=kv_cache_type)

    def get_top_ram_processes(self) -> List[Dict[str, Any]]:
        return ElzaineCompatibilityEngine.get_top_ram_processes(limit=5)

    def load_model(
        self,
        filename: str,
        ctx_size: Optional[int] = None,
        kv_cache_type: Optional[str] = None,
        dual_gpu_split: bool = False,
        tensor_split: str = "",
        force_load: bool = False,
        streaming_mode: bool = False,
    ) -> Dict[str, Any]:
        return self.engine.load_model(
            filename=filename,
            ctx_size=ctx_size,
            kv_cache_type=kv_cache_type,
            dual_gpu_split=dual_gpu_split,
            tensor_split=tensor_split,
            force_load=force_load,
            streaming_mode=streaming_mode,
        )

    def plan_streaming_for_model(self, filename: str, storage_profile: str = "nvme_gen3") -> Dict[str, Any]:
        return self.engine.plan_streaming_for_model(filename, storage_profile=storage_profile)

    def shard_model_to_layers(self, source_path: str) -> Dict[str, Any]:
        return self.engine.shard_model_to_layers(source_path)

    def stop_model(self) -> Dict[str, Any]:
        return self.engine.stop_server()

    def generate(
        self,
        prompt: str,
        profession: str = "general",
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Dict[str, Any]:
        return self.engine.generate_response(
            prompt=prompt,
            profession=profession,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def start_quantization_job(
        self,
        source_path: str,
        target_quant: str = "IQ3_M",
        imatrix_path: str = "",
        target_size_mb: int = 0,
        target_bpw: float = 0.0,
        delete_intermediate_fp16: bool = True,
        max_buffer_mb: int = 2048,
        preserve_quality: bool = True,
        auto_imatrix: bool = True,
        corpus_path: str = "",
    ) -> Dict[str, Any]:
        return self.engine.start_quantization_job(
            source_path=source_path,
            target_quant=target_quant,
            imatrix_path=imatrix_path,
            target_size_mb=target_size_mb,
            target_bpw=target_bpw,
            delete_intermediate_fp16=delete_intermediate_fp16,
            max_buffer_mb=max_buffer_mb,
            preserve_quality=preserve_quality,
            auto_imatrix=auto_imatrix,
            corpus_path=corpus_path,
        )

    def get_quantization_jobs(self) -> List[Dict[str, Any]]:
        return self.engine.get_quantization_jobs()

    def get_runtime_status(self) -> Dict[str, Any]:
        return self.engine.get_runtime_status()

    def clear_prompt_cache(self) -> Dict[str, Any]:
        from core.engine import clear_prompt_cache
        return clear_prompt_cache()

    def toggle_openai_api_server(self, enable: bool, port: int = 8080) -> Dict[str, Any]:
        return self.engine.toggle_openai_api_server(enable=enable, port=port)

    # ------------------------------------------------------------------
    # SQLite History & Vault Summary
    # ------------------------------------------------------------------
    def get_chat_history(self) -> List[Dict[str, Any]]:
        return self.db.get_chat_history(limit=100)

    def clear_chat_history(self) -> Dict[str, Any]:
        self.db.clear_chat_history()
        return {"success": True}

    def get_vault_summary(self) -> Dict[str, Any]:
        from core.engine import get_prompt_cache_size_mb
        summary = self.db.get_summary_counts()
        summary["models_dir"] = str(MODELS_DIR)
        summary["data_dir"] = str(DATA_DIR)
        summary["app_rss_mb"] = ElzaineCompatibilityEngine.get_app_rss_mb()
        summary["prompt_cache_mb"] = get_prompt_cache_size_mb()
        summary["runtime"] = self.engine.get_runtime_status()
        return summary

    def shutdown(self) -> None:
        self.ws_server.stop()
        self.engine.shutdown()


def main() -> None:
    ui_path = (UI_DIR / "index.html").resolve()
    if "--health-check" in sys.argv:
        if not ui_path.is_file():
            logger.error("UI entrypoint missing at %s", ui_path)
            sys.exit(2)
        api = ElzaineDesktopAPI()
        info = api.get_bootstrap_info()
        print(
            f"Elzaine AI v{info['app_version']} OK | UI={ui_path} | "
            f"RSS={info['vault']['app_rss_mb']} MB | WS={info['ws_url']}"
        )
        api.shutdown()
        return

    if webview is None:
        logger.error("pywebview is not installed. Install via: pip install -r requirements.txt")
        sys.exit(1)

    if not ui_path.is_file():
        logger.error("Bundled UI missing at %s", ui_path)
        sys.exit(2)

    api = ElzaineDesktopAPI()
    window = webview.create_window(
        title=f"Elzaine AI v{APP_VERSION} — Private Local LLM Engine",
        url=str(ui_path),
        js_api=api,
        width=1420,
        height=900,
        min_size=(980, 660),
        background_color="#05060b",
    )
    window.events.closing += api.shutdown
    webview.start(debug=False)


if __name__ == "__main__":
    main()
