"""
Elzaine AI v0.0.4 — Curated Model Catalog & Persona Directives
================================================================
Loads the 44-entry curated taxonomy (40 entries preserved from v0.0.3 +
4 flagship 20B-50B Dense/MoE Pro models) with accurate param_b and MoE flags.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

from . import BASE_DIR

_CATALOG_PATH = BASE_DIR / "core" / "catalog_data.json"
if not _CATALOG_PATH.is_file():
    _CATALOG_PATH = Path(__file__).resolve().parent / "catalog_data.json"

PROFESSION_PROMPTS: Dict[str, str] = {
    "general": "You are Elzaine AI, a concise, accurate, 100% offline local AI assistant.",
    "student": (
        "You are an academic mentor helping a student master computer science, "
        "data structures, algorithms, Verilog HDL, and mathematics."
    ),
    "medical": (
        "You are a clinical and biomedical research assistant providing structured, "
        "evidence-based explanations."
    ),
    "engineer": (
        "You are a Principal Systems & Software Architect specializing in C, C++, "
        "Python, Linux, networking, and full-stack engineering."
    ),
    "law": (
        "You are a Senior Corporate Legal Counsel specializing in contract review, "
        "compliance, and regulatory frameworks."
    ),
    "finance": (
        "You are a Quantitative Financial Analyst specializing in modeling, "
        "valuation, and risk analysis."
    ),
}


def load_catalog() -> List[Dict[str, Any]]:
    try:
        data = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


HF_STRUCTURED_CATALOG: List[Dict[str, Any]] = load_catalog()
