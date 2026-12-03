"""Configuration from environment variables / .env (owned by B). No third-party imports."""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent

JSON_MODES = ("json_object", "json_schema", "none")
TOOL_BACKENDS = ("mcp", "inprocess", "stub")


def load_dotenv(path: Optional[os.PathLike] = None, override: bool = False) -> dict[str, str]:
    """Tiny .env loader (KEY=VALUE, '#' comments, optional quotes). Real env vars win unless override."""
    path = Path(path) if path else PROJECT_ROOT / ".env"
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if override or key not in os.environ:
            os.environ[key] = value
        loaded[key] = value
    return loaded


@dataclass(frozen=True)
class Config:
    base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    api_key: str = ""
    model: str = "gemini-3.5-flash-lite"
    json_mode: str = "json_object"
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_s: float = 60.0
    min_interval_s: float = 0.0
    max_transient_retries: int = 4
    retry_backoff_s: float = 2.0
    max_parse_retries: int = 2
    cache_dir: str = ".llm_cache"
    tool_backend: str = "mcp"
    log_dir: str = "logs"
    logging_enabled: bool = True

    def redacted(self) -> dict:
        """Safe to log: everything except the API key."""
        d = dict(self.__dict__)
        d["api_key"] = "set" if self.api_key else "MISSING"
        return d

    def with_overrides(self, **kw) -> "Config":
        return replace(self, **kw)


def load_config(env: Optional[Mapping[str, str]] = None, dotenv: bool = True) -> Config:
    """Build a Config. With env=None, reads os.environ (after loading .env if dotenv)."""
    if env is None:
        if dotenv:
            load_dotenv()
        env = os.environ
    d = Config()

    def get(name: str, default, cast=str):
        raw = env.get(name)
        if raw is None or raw == "":
            return default
        try:
            return cast(raw)
        except ValueError as exc:
            raise ValueError(f"{name}={raw!r} is not a valid {cast.__name__}") from exc

    def get_bool(name: str, default: bool) -> bool:
        raw = env.get(name)
        if raw is None or raw == "":
            return default
        value = raw.strip().lower()
        if value in ("1", "true", "yes", "on"):
            return True
        if value in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"{name}={raw!r} is not a valid boolean")

    cfg = Config(
        base_url=get("LLM_BASE_URL", d.base_url),
        api_key=get("LLM_API_KEY", d.api_key),
        model=get("LLM_MODEL", d.model),
        json_mode=get("LLM_JSON_MODE", d.json_mode),
        temperature=get("LLM_TEMPERATURE", d.temperature, float),
        max_tokens=get("LLM_MAX_TOKENS", d.max_tokens, int),
        timeout_s=get("LLM_TIMEOUT_S", d.timeout_s, float),
        min_interval_s=get("LLM_MIN_INTERVAL_S", d.min_interval_s, float),
        max_transient_retries=get("LLM_MAX_TRANSIENT_RETRIES", d.max_transient_retries, int),
        retry_backoff_s=get("LLM_RETRY_BACKOFF_S", d.retry_backoff_s, float),
        max_parse_retries=get("LLM_MAX_PARSE_RETRIES", d.max_parse_retries, int),
        cache_dir=get("LLM_CACHE_DIR", d.cache_dir),
        tool_backend=get("TOOL_BACKEND", d.tool_backend),
        log_dir=get("LOG_DIR", d.log_dir),
        logging_enabled=get_bool("LOG_ENABLED", d.logging_enabled),
    )
    if cfg.json_mode not in JSON_MODES:
        raise ValueError(f"LLM_JSON_MODE must be one of {JSON_MODES}, got {cfg.json_mode!r}")
    if cfg.tool_backend not in TOOL_BACKENDS:
        raise ValueError(f"TOOL_BACKEND must be one of {TOOL_BACKENDS}, got {cfg.tool_backend!r}")
    return cfg
