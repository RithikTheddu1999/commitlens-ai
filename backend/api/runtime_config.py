import os
from typing import Any

VALID_APP_MODES = {"demo", "local", "external"}
VALID_LLM_PROVIDERS = {"mock", "ollama", "groq"}

DISABLED_IN_DEMO = [
    "video_downloading",
    "web_search",
    "groq",
    "youtube",
    "external_media_proxy",
]

MOCKED_IN_DEMO = [
    "model_provider",
]


def get_app_mode() -> str:
    mode = (os.getenv("APP_MODE") or "demo").lower()
    if mode not in VALID_APP_MODES:
        return "demo"
    return mode


def get_llm_provider() -> str:
    provider = (os.getenv("LLM_PROVIDER") or "mock").lower()
    if provider not in VALID_LLM_PROVIDERS:
        return "mock"
    if get_app_mode() == "demo":
        return "mock"
    return provider


def url_ingestion_enabled() -> bool:
    """Whether opt-in URL ingestion (live network fetch) is allowed.

    Off by default so the app never makes external network calls unless the operator
    explicitly enables it, regardless of APP_MODE.
    """
    return (os.getenv("ENABLE_URL_INGESTION") or "0").strip().lower() in ("1", "true", "yes")


def evidence_search_enabled() -> bool:
    """Whether opt-in web evidence search is allowed (live network + web search)."""
    return (os.getenv("ENABLE_EVIDENCE_SEARCH") or "0").strip().lower() in ("1", "true", "yes")


def parse_cors_origins() -> list[str]:
    raw = os.getenv("BACKEND_CORS_ORIGINS") or os.getenv("FRONTEND_ORIGIN")
    if not raw:
        raw = "http://127.0.0.1:3000,http://localhost:3000"
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def model_provider_status() -> dict[str, Any]:
    app_mode = get_app_mode()
    configured_provider = (os.getenv("LLM_PROVIDER") or "mock").lower()
    effective_provider = get_llm_provider()
    status: dict[str, Any] = {
        "configured_provider": configured_provider,
        "effective_provider": effective_provider,
        "available": True,
        "external_calls_enabled": app_mode == "external" and effective_provider == "groq",
        "message": "Deterministic mock model provider is active.",
        "mocked_components": [],
        "disabled_components": [],
    }

    if app_mode == "demo":
        status["mocked_components"] = MOCKED_IN_DEMO
        status["disabled_components"] = DISABLED_IN_DEMO
        if configured_provider != "mock":
            status["message"] = (
                f"APP_MODE=demo overrides LLM_PROVIDER={configured_provider!r}; "
                "external model calls are disabled."
            )
        return status

    if effective_provider == "mock":
        status["mocked_components"] = ["model_provider"]
        return status

    if effective_provider == "ollama":
        status["external_calls_enabled"] = False
        status["base_url"] = os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434"
        status["model"] = os.getenv("OLLAMA_MODEL") or "llama3.1"
        status["connect_timeout_seconds"] = float(os.getenv("OLLAMA_CONNECT_TIMEOUT") or 3)
        status["response_timeout_seconds"] = float(os.getenv("OLLAMA_RESPONSE_TIMEOUT") or 30)
        status["message"] = (
            "Ollama provider is configured. It uses local HTTP calls and returns "
            "visible errors if connection, timeout, or JSON validation fails."
        )
        return status

    if effective_provider == "groq":
        has_key = bool(os.getenv("GROQ_API_KEY"))
        status["available"] = has_key
        status["model"] = os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile"
        status["message"] = (
            "Groq verifier is configured."
            if has_key
            else "Groq verifier is configured but GROQ_API_KEY is missing."
        )
        return status

    status["available"] = False
    status["message"] = "Unsupported provider was replaced with mock mode."
    status["mocked_components"] = ["model_provider"]
    return status
