import copy
import json
import os

# User config file (not tracked by git)
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")

# Per-source sections. None means "inherit": proxy/timeout fall back to the
# civitai section (then env vars), token falls back to the HF_TOKEN env var.
DEFAULT_CONFIG = {
    "civitai": {
        "proxy": None,
        "timeout_seconds": 30,
    },
    "huggingface": {
        "token": None,
        "proxy": None,
        "timeout_seconds": None,
    },
}


def load_config() -> dict:
    """Load user config from config.json, fall back to defaults."""
    if not os.path.exists(CONFIG_PATH):
        return copy.deepcopy(DEFAULT_CONFIG)
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            user_config = json.load(f)
        config = copy.deepcopy(DEFAULT_CONFIG)
        for section in ("civitai", "huggingface"):
            if section in user_config and isinstance(user_config[section], dict):
                config[section].update(user_config[section])
        return config
    except (json.JSONDecodeError, OSError):
        return copy.deepcopy(DEFAULT_CONFIG)


def get_proxy_url() -> str | None:
    """Get proxy URL string (e.g. 'http://127.0.0.1:7890') or None.

    Priority:
      1. config.json 'civitai.proxy' (explicit user setting)
      2. HTTP_PROXY / HTTPS_PROXY environment variables
      3. No proxy
    """
    config = load_config()
    proxy = config.get("civitai", {}).get("proxy")
    if proxy is not None:
        return str(proxy) if proxy else None

    # Fallback to environment variables
    https_proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if https_proxy:
        return https_proxy
    http_proxy = os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
    if http_proxy:
        return http_proxy
    return None


def get_timeout() -> int:
    """Get request timeout in seconds."""
    config = load_config()
    return config.get("civitai", {}).get("timeout_seconds", 30)


def get_hf_token() -> str | None:
    """Hugging Face access token, or None for anonymous access.

    Priority:
      1. config.json 'huggingface.token' (explicit user setting)
      2. HF_TOKEN environment variable (standard HF convention)
      3. No token (public repos still work, lower rate limits, no gated repos)
    """
    config = load_config()
    token = config.get("huggingface", {}).get("token")
    if token:
        return str(token)
    return os.environ.get("HF_TOKEN") or None


def get_hf_proxy_url() -> str | None:
    """Proxy URL for Hugging Face requests. Falls back to the civitai
    proxy setting, then to the HTTP(S)_PROXY environment variables."""
    config = load_config()
    proxy = config.get("huggingface", {}).get("proxy")
    if proxy is not None:
        return str(proxy) if proxy else None
    return get_proxy_url()


def get_hf_timeout() -> int:
    """Request timeout for Hugging Face requests. Falls back to the civitai
    timeout when the huggingface section does not set one."""
    config = load_config()
    timeout = config.get("huggingface", {}).get("timeout_seconds")
    if timeout is not None:
        return int(timeout)
    return get_timeout()
