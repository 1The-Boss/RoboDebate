"""LLM wrapper (owned by B): JSON output, validation, retry, disk cache, call counting, throttling.

Works with any OpenAI-compatible endpoint (Gemini's compat endpoint, OpenAI, third-party resellers).

Counting rule (this is what RunResult.llm_calls reports):
  * every response obtained from the model counts as 1 call, INCLUDING parse retries
    (the model returned bad JSON and we asked again);
  * a cache hit counts the same number of calls the original answer needed, so cached
    reruns report the same llm_calls as the first run (stats["cache_hits"] shows how many
    were served from disk);
  * transient failures (rate limit, timeout, 5xx) are retried with backoff and are NOT
    counted as calls (they produced no answer); see stats["transient_retries"].

Schemas are duck-typed: anything with `.model_validate(obj)` (raising ValueError on bad
input; pydantic's ValidationError is a ValueError) and `.model_json_schema()`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from agents.config import Config


class TransientLLMError(RuntimeError):
    """Rate limit / timeout / 5xx. Safe to retry after a pause."""


class LLMOutputError(RuntimeError):
    """The model never produced valid JSON for the schema, even after retries."""


@dataclass
class ChatResponse:
    text: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


class Transport(Protocol):
    def chat(self, messages: list[dict], *, json_mode: str, schema_name: str, schema: dict,
             temperature: float, max_tokens: int) -> ChatResponse: ...


# --------------------------------------------------------------------------- #
# JSON extraction
# --------------------------------------------------------------------------- #
_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```\s*$", re.DOTALL)


def extract_json(text: str) -> Any:
    """Parse a JSON value from model output. Tolerates ```json fences and text around one object."""
    if text is None:
        raise ValueError("empty reply")
    s = text.strip()
    if not s:
        raise ValueError("empty reply")
    m = _FENCE_RE.match(s)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        start, end = s.find("{"), s.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(s[start:end + 1])
            except json.JSONDecodeError as exc:
                raise ValueError(f"reply is not valid JSON ({exc.msg} at char {exc.pos})") from exc
        raise ValueError("reply contains no JSON object")


# --------------------------------------------------------------------------- #
# Transient-error detection and the OpenAI-compatible transport
# --------------------------------------------------------------------------- #
_TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504}
_TRANSIENT_NAMES = {"APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError", "Timeout", "ConnectionError"}
_NON_TRANSIENT_ERROR_MESSAGES = ("insufficient balance", "insufficient quota", "no resource package")


def is_transient_error(exc: BaseException) -> bool:
    message = str(exc).casefold()
    if any(fragment in message for fragment in _NON_TRANSIENT_ERROR_MESSAGES):
        return False
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status in _TRANSIENT_STATUS:
        return True
    return type(exc).__name__ in _TRANSIENT_NAMES


class OpenAICompatTransport:
    """Chat-completions client. `pip install openai`. Pass `client=` to inject a fake in tests."""

    def __init__(self, config: Config, client: Any = None) -> None:
        if client is None:
            if not config.api_key:
                raise RuntimeError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
            from openai import OpenAI  # lazy: only needed for real requests

            client = OpenAI(base_url=config.base_url, api_key=config.api_key, timeout=config.timeout_s, max_retries=0)
        self._client = client
        self._model = config.model

    def chat(self, messages, *, json_mode, schema_name, schema, temperature, max_tokens) -> ChatResponse:
        kwargs: dict[str, Any] = dict(model=self._model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        if json_mode == "json_object":
            kwargs["response_format"] = {"type": "json_object"}
        elif json_mode == "json_schema":
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {"name": schema_name, "schema": schema, "strict": False}}
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            if is_transient_error(exc):
                raise TransientLLMError(f"{type(exc).__name__}: {exc}") from exc
            raise
        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        return ChatResponse(text, getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None))


# --------------------------------------------------------------------------- #
# Disk cache
# --------------------------------------------------------------------------- #
class DiskCache:
    def __init__(self, directory: os.PathLike | str) -> None:
        self.dir = Path(directory)

    def _file(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, key: str) -> Optional[dict]:
        try:
            return json.loads(self._file(key).read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return None

    def put(self, key: str, entry: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(entry, fh)
            os.replace(tmp, self._file(key))  # atomic, safe against a crash mid-write
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)


# --------------------------------------------------------------------------- #
# The client
# --------------------------------------------------------------------------- #
_SCHEMA_INSTRUCTION = (
    "\n\nReply with ONLY a single JSON object (no markdown fences, no commentary) "
    "that validates against this JSON Schema:\n{schema}"
)


def _with_schema_instruction(messages: list[dict], schema_json: str) -> list[dict]:
    msgs = [dict(m) for m in messages]
    text = _SCHEMA_INSTRUCTION.format(schema=schema_json)
    if msgs and msgs[0]["role"] == "system":
        msgs[0]["content"] = msgs[0]["content"] + text
    else:
        msgs.insert(0, {"role": "system", "content": text.strip()})
    return msgs


class LLMClient:
    def __init__(
        self,
        config: Config,
        transport: Optional[Transport] = None,
        cache: Optional[DiskCache] = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._transport = transport
        self.cache = cache
        self._sleep, self._clock = sleep, clock
        self._lock = threading.Lock()
        self._throttle_lock = threading.Lock()
        self._last_request = float("-inf")
        self._calls = self._cache_hits = self._parse_retries = self._transient_retries = 0
        self._prompt_tokens = self._completion_tokens = 0

    # -- public -------------------------------------------------------------
    @property
    def stats(self) -> dict:
        with self._lock:
            return {
                "calls": self._calls,
                "cache_hits": self._cache_hits,
                "real_requests": self._calls - self._cache_hits,
                "parse_retries": self._parse_retries,
                "transient_retries": self._transient_retries,
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
            }

    def complete_json(self, system: str, user: str, schema: Any, tag: str = "") -> Any:
        return self.chat_json([{"role": "system", "content": system}, {"role": "user", "content": user}], schema, tag)

    def chat_json(self, messages: list[dict], schema: Any, tag: str = "") -> Any:
        """Ask the model for JSON matching `schema`; return the validated object."""
        schema_dict = schema.model_json_schema()
        schema_json = json.dumps(schema_dict, sort_keys=True)
        msgs = _with_schema_instruction(messages, schema_json)
        key = self._cache_key(msgs, schema_json)

        entry = self.cache.get(key) if self.cache else None
        if entry is not None:
            try:
                parsed = schema.model_validate(extract_json(entry["text"]))
            except (ValueError, KeyError, TypeError):
                pass  # stale or corrupt entry: fall through to a real request
            else:
                with self._lock:
                    self._calls += int(entry.get("attempts", 1))
                    self._cache_hits += 1
                return parsed

        conversation = list(msgs)
        last_text, last_err = "", ""
        for attempt in range(self.config.max_parse_retries + 1):
            resp = self._request(conversation, schema_dict, getattr(schema, "__name__", "Schema"))
            last_text = resp.text
            try:
                parsed = schema.model_validate(extract_json(resp.text))
            except ValueError as exc:
                last_err = str(exc)
                with self._lock:
                    self._parse_retries += 1
                conversation += [
                    {"role": "assistant", "content": resp.text},
                    {"role": "user", "content": f"Your reply was not valid: {last_err}\nReply again with ONLY the corrected JSON object."},
                ]
                continue
            if self.cache:
                self.cache.put(key, {"text": resp.text, "attempts": attempt + 1})
            return parsed
        raise LLMOutputError(
            f"[{tag}] no valid JSON after {self.config.max_parse_retries + 1} attempts. "
            f"Last error: {last_err}. Last reply: {last_text[:300]!r}"
        )

    # -- internals ----------------------------------------------------------
    def _cache_key(self, msgs: list[dict], schema_json: str) -> str:
        blob = json.dumps(
            {"model": self.config.model, "temperature": self.config.temperature, "messages": msgs, "schema": schema_json},
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]

    def _get_transport(self) -> Transport:
        if self._transport is None:
            self._transport = OpenAICompatTransport(self.config)  # raises a clear error if no API key
        return self._transport

    def _throttle(self) -> None:
        interval = self.config.min_interval_s
        if interval <= 0:
            return
        with self._throttle_lock:
            wait = self._last_request + interval - self._clock()
            if wait > 0:
                self._sleep(wait)
            self._last_request = self._clock()

    def _request(self, conversation: list[dict], schema_dict: dict, schema_name: str) -> ChatResponse:
        transport = self._get_transport()
        retries = self.config.max_transient_retries
        for n in range(retries + 1):
            self._throttle()
            try:
                resp = transport.chat(
                    conversation, json_mode=self.config.json_mode, schema_name=schema_name, schema=schema_dict,
                    temperature=self.config.temperature, max_tokens=self.config.max_tokens,
                )
            except TransientLLMError:
                if n == retries:
                    raise
                with self._lock:
                    self._transient_retries += 1
                self._sleep(min(30.0, self.config.retry_backoff_s * (2 ** n)))
                continue
            with self._lock:
                self._calls += 1
                self._prompt_tokens += resp.prompt_tokens or 0
                self._completion_tokens += resp.completion_tokens or 0
            return resp
        raise AssertionError("unreachable")
