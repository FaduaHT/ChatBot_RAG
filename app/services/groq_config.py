"""Configuración en tiempo de ejecución para Groq: clave activa y modelos disponibles."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import requests

_RUNTIME_API_KEY: Optional[str] = None

# Modelos que Groq ofrece pero no sirven para chat/RAG (voz, guardrails, etc.)
_EXCLUDED_PREFIXES = ("whisper", "canopylabs/orpheus")
_EXCLUDED_SUBSTRINGS = ("prompt-guard",)


def get_active_api_key() -> Optional[str]:
    """Clave activa: la fijada en memoria (vía /config/api-key) o, si no hay, la de .env."""
    return _RUNTIME_API_KEY or os.getenv("GROQ_API_KEY")


def set_api_key(api_key: str) -> None:
    """Sobrescribe la clave en memoria para el proceso actual (no persiste en .env)."""
    global _RUNTIME_API_KEY
    _RUNTIME_API_KEY = api_key or None


def _is_chat_model(model_id: str) -> bool:
    if any(model_id.startswith(p) for p in _EXCLUDED_PREFIXES):
        return False
    if any(s in model_id for s in _EXCLUDED_SUBSTRINGS):
        return False
    return True


def list_models() -> List[Dict[str, Any]]:
    """Consulta a Groq los modelos activos y filtra solo los de chat/texto."""
    api_key = get_active_api_key()
    if not api_key:
        raise RuntimeError("No hay GROQ_API_KEY configurada")

    resp = requests.get(
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json().get("data", [])

    models = [
        {"id": m.get("id"), "context_window": m.get("context_window")}
        for m in data
        if m.get("active", True) and m.get("id") and _is_chat_model(m["id"])
    ]
    return sorted(models, key=lambda m: m["id"])
