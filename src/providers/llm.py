"""Small provider selection boundary for the existing RAG and research graph."""

from src.core.config import CONFIG
from src.providers.deepseek import api_key as deepseek_key


def agent_configured():
    """Check the selected controller's credentials without contacting a provider."""
    key = deepseek_key() if CONFIG.AGENT_PROVIDER == "DEEPSEEK" else CONFIG.GEMINI_API_KEY
    return bool(CONFIG.AGENT_ENABLED and key)


def controller():
    """Construct the configured adapter without automatic fallback or paid calls."""
    if CONFIG.AGENT_PROVIDER == "DEEPSEEK":
        from src.providers.deepseek import DeepSeekController
        return DeepSeekController()
    from src.providers.gemini import GeminiController
    return GeminiController()


def provider_error_message(exc, label="The model provider"):
    """Translate SDK status codes without reflecting raw errors or credentials."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status == 402:
        return f"{label} balance is exhausted; check the provider billing balance"
    if status in {401, 403}:
        return f"{label} authentication/access failed; check server-side provider settings"
    if status == 429:
        return f"{label} rate limit reached; try again later"
    if status in {500, 502, 503, 504}:
        return f"{label} is temporarily unavailable; try a new question later"
    if type(exc).__name__ in {"APITimeoutError", "TimeoutError"}:
        return f"{label} request timed out; try a narrower question"
    return "Research failed; check provider and checkpoint configuration, then start a new question"
