"""
Elzaine AI v0.0.4 — Optional Online AI (BYOK) Provider Router
==============================================================
Pure-stdlib HTTPS client allowing users to switch seamlessly between:
  - Offline local GGUF inference (llama-server, 100% air-gapped)
  - Online Bring-Your-Own-Key (BYOK) cloud APIs (Gemini, OpenAI, Claude,
    Groq, OpenRouter, DeepSeek, or any custom OpenAI-compatible endpoint)

Keys stay strictly inside the local SQLite database (`provider_keys` table)
and are never logged, echoed unmasked, or sent anywhere except the chosen
provider endpoint when the user explicitly selects Online mode.
"""

import json
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

PROVIDER_SPECS: Dict[str, Dict[str, str]] = {
    "gemini": {
        "label": "Google Gemini",
        "default_model": "gemini-2.5-flash",
        "default_base_url": "https://generativelanguage.googleapis.com/v1beta",
        "placeholder": "AIzaSy...",
        "env_var": "GEMINI_API_KEY",
    },
    "openai": {
        "label": "OpenAI (ChatGPT)",
        "default_model": "gpt-4o-mini",
        "default_base_url": "https://api.openai.com/v1",
        "placeholder": "sk-proj-...",
        "env_var": "OPENAI_API_KEY",
    },
    "claude": {
        "label": "Anthropic Claude",
        "default_model": "claude-3-5-sonnet-latest",
        "default_base_url": "https://api.anthropic.com/v1",
        "placeholder": "sk-ant-...",
        "env_var": "ANTHROPIC_API_KEY",
    },
    "groq": {
        "label": "Groq",
        "default_model": "llama-3.3-70b-versatile",
        "default_base_url": "https://api.groq.com/openai/v1",
        "placeholder": "gsk_...",
        "env_var": "GROQ_API_KEY",
    },
    "openrouter": {
        "label": "OpenRouter",
        "default_model": "openai/gpt-4o-mini",
        "default_base_url": "https://openrouter.ai/api/v1",
        "placeholder": "sk-or-v1-...",
        "env_var": "OPENROUTER_API_KEY",
    },
    "deepseek": {
        "label": "DeepSeek",
        "default_model": "deepseek-chat",
        "default_base_url": "https://api.deepseek.com/v1",
        "placeholder": "sk-...",
        "env_var": "DEEPSEEK_API_KEY",
    },
    "custom": {
        "label": "Custom OpenAI-Compatible",
        "default_model": "default",
        "default_base_url": "",
        "placeholder": "Optional API key",
        "env_var": "CUSTOM_API_KEY",
    },
}

_ENV_KEY_MAP = {
    "GEMINI_API_KEY": "gemini",
    "GOOGLE_API_KEY": "gemini",
    "OPENAI_API_KEY": "openai",
    "CHATGPT_API_KEY": "openai",
    "ANTHROPIC_API_KEY": "claude",
    "CLAUDE_API_KEY": "claude",
    "GROQ_API_KEY": "groq",
    "OPENROUTER_API_KEY": "openrouter",
    "DEEPSEEK_API_KEY": "deepseek",
    "CUSTOM_API_KEY": "custom",
}

_JSON_KEY_MAP = {
    "gemini": "gemini",
    "google": "gemini",
    "gemini_api_key": "gemini",
    "google_api_key": "gemini",
    "openai": "openai",
    "chatgpt": "openai",
    "openai_api_key": "openai",
    "claude": "claude",
    "anthropic": "claude",
    "anthropic_api_key": "claude",
    "groq": "groq",
    "groq_api_key": "groq",
    "openrouter": "openrouter",
    "openrouter_api_key": "openrouter",
    "deepseek": "deepseek",
    "deepseek_api_key": "deepseek",
    "custom": "custom",
    "custom_api_key": "custom",
}


def mask_api_key(key: str) -> str:
    k = (key or "").strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "••••" + k[-2:] if len(k) >= 2 else "••••"
    return f"{k[:4]}••••{k[-4:]}"


def detect_provider_from_key(raw_key: str) -> str:
    k = (raw_key or "").strip()
    if k.startswith("AIza"):
        return "gemini"
    if k.startswith("sk-ant-"):
        return "claude"
    if k.startswith("gsk_"):
        return "groq"
    if k.startswith("sk-or-"):
        return "openrouter"
    if k.startswith("sk-"):
        return "openai"
    return ""


def parse_api_key_file_content(
    filename: str, content: str, fallback_provider: str = ""
) -> List[Dict[str, str]]:
    """
    Extracts provider API keys from an uploaded `.txt`, `.env`, or `.json` file.
    Returns a list of dicts: `[{"provider": ..., "api_key": ..., "model": ..., "base_url": ...}]`.
    """
    raw = (content or "").lstrip("\ufeff").strip()
    if not raw:
        return []
    fname = (filename or "").lower()
    found: List[Dict[str, str]] = []

    def _add(provider: str, api_key: str, model: str = "", base_url: str = "") -> None:
        prov = (provider or "").strip().lower()
        key = (api_key or "").strip().strip('"').strip("'")
        if not key:
            return
        if prov not in PROVIDER_SPECS:
            prov = detect_provider_from_key(key) or (fallback_provider if fallback_provider in PROVIDER_SPECS else "")
        if prov not in PROVIDER_SPECS:
            return
        found.append({
            "provider": prov,
            "api_key": key,
            "model": (model or "").strip(),
            "base_url": (base_url or "").strip(),
        })

    # 1. JSON format
    if fname.endswith(".json") or raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                if isinstance(obj.get("api_key"), str):
                    _add(
                        str(obj.get("provider", fallback_provider)),
                        obj["api_key"],
                        str(obj.get("model", "")),
                        str(obj.get("base_url", "")),
                    )
                for k, v in obj.items():
                    kl = str(k).strip().lower()
                    if kl in _JSON_KEY_MAP:
                        if isinstance(v, str):
                            _add(_JSON_KEY_MAP[kl], v)
                        elif isinstance(v, dict) and isinstance(v.get("api_key"), str):
                            _add(
                                _JSON_KEY_MAP[kl],
                                v["api_key"],
                                str(v.get("model", "")),
                                str(v.get("base_url", "")),
                            )
                if found:
                    return found
        except ValueError:
            pass

    # 2. .env or KEY=VALUE lines
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.lower().startswith("export "):
            s = s[7:].strip()
        m = re.match(r"^([A-Za-z0-9_.-]+)\s*[:=]\s*(.+)$", s)
        if m:
            k_name, val = m.group(1).strip().upper(), m.group(2).strip()
            mapped = _ENV_KEY_MAP.get(k_name) or _JSON_KEY_MAP.get(k_name.lower())
            if mapped:
                _add(mapped, val)
            elif k_name in ("API_KEY", "KEY", "TOKEN"):
                _add(fallback_provider or detect_provider_from_key(val.strip("\"'")), val)
    if found:
        return found

    # 3. Plain single-key .txt file
    first_token = raw.splitlines()[0].strip().strip('"').strip("'")
    if first_token and " " not in first_token:
        prov = detect_provider_from_key(first_token) or (fallback_provider if fallback_provider in PROVIDER_SPECS else "")
        if prov:
            _add(prov, first_token)
    return found


def _validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise ValueError("Invalid endpoint URL (must start with https:// or http://).")
    return url.strip().rstrip("/")


def _redact(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def call_online_provider(
    provider: str,
    api_key: str,
    prompt: str,
    system_prompt: str = "",
    model: str = "",
    base_url: str = "",
    temperature: float = 0.7,
    max_tokens: int = 1024,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    """Dispatches a single non-streaming chat request to the selected BYOK provider."""
    prov = (provider or "").strip().lower()
    if prov not in PROVIDER_SPECS:
        return {"success": False, "text": f"Unknown online provider: {provider}", "mode": "online"}

    spec = PROVIDER_SPECS[prov]
    key = (api_key or "").strip()
    if prov != "custom" and not key:
        return {
            "success": False,
            "missing_api_key": True,
            "text": f"No API key configured for {spec['label']}. Open Settings → Online AI & API Keys to paste or upload a key file.",
            "provider": prov,
            "mode": "online",
        }

    chosen_model = (model or spec["default_model"]).strip()
    raw_base = (base_url or spec["default_base_url"]).strip()
    if not raw_base:
        return {
            "success": False,
            "text": f"Set a Base URL for {spec['label']} (e.g. https://your-host/v1) in Settings → Online AI & API Keys.",
            "provider": prov,
            "mode": "online",
        }

    try:
        endpoint_base = _validate_http_url(raw_base)
    except ValueError as err:
        return {"success": False, "text": str(err), "provider": prov, "mode": "online"}

    headers = {"Content-Type": "application/json", "User-Agent": "ElzaineAI/0.0.4"}
    if prov == "gemini":
        url = f"{endpoint_base}/models/{urllib.parse.quote(chosen_model, safe='-_.')}:generateContent"
        headers["x-goog-api-key"] = key
        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": float(temperature), "maxOutputTokens": int(max_tokens)},
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
    elif prov == "claude":
        url = f"{endpoint_base}/messages"
        headers["x-api-key"] = key
        headers["anthropic-version"] = "2023-06-01"
        payload = {
            "model": chosen_model,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            payload["system"] = system_prompt
    else:
        url = endpoint_base if endpoint_base.endswith("/chat/completions") else f"{endpoint_base}/chat/completions"
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if prov == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/dhanrajnaik10-max/elzaine-ai"
            headers["X-Title"] = "Elzaine AI"
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": prompt})
        payload = {
            "model": chosen_model,
            "messages": msgs,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        ctx = ssl.create_default_context()
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as err:
        body = ""
        try:
            body = err.read().decode("utf-8", errors="replace")[:350]
        except Exception:
            pass
        safe_body = _redact(body, key)
        return {
            "success": False,
            "text": f"{spec['label']} API returned HTTP {err.code}: {safe_body or err.reason}",
            "provider": prov,
            "model": chosen_model,
            "mode": "online",
        }
    except Exception as err:
        return {
            "success": False,
            "text": f"{spec['label']} connection error: {_redact(str(err), key)}",
            "provider": prov,
            "model": chosen_model,
            "mode": "online",
        }

    text = ""
    try:
        if prov == "gemini":
            parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            text = "".join(str(p.get("text", "")) for p in parts).strip()
        elif prov == "claude":
            blocks = data.get("content", [])
            text = "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text").strip()
        else:
            choice = data.get("choices", [{}])[0]
            msg = choice.get("message", {})
            content_val = msg.get("content", "")
            text = content_val.strip() if isinstance(content_val, str) else str(content_val)
    except (IndexError, KeyError, TypeError):
        text = ""

    if not text:
        return {
            "success": False,
            "text": f"{spec['label']} returned an empty response.",
            "provider": prov,
            "model": chosen_model,
            "mode": "online",
        }

    return {
        "success": True,
        "text": text,
        "provider": prov,
        "provider_label": spec["label"],
        "model": chosen_model,
        "mode": "online",
    }
