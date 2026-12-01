"""Day-1 check: one structured call to your LLM provider.

    python scripts/smoke_llm.py

Reads .env. If it fails, the message says what to change (usually LLM_JSON_MODE or the model name).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import BaseModel  # noqa: E402

from agents.config import load_config  # noqa: E402
from agents.llm import LLMClient, LLMOutputError, TransientLLMError  # noqa: E402


class Ping(BaseModel):
    answer: int
    note: str


config = load_config()
config = config.with_overrides(max_tokens=min(config.max_tokens, 512))
print("config:", config.redacted())
llm = LLMClient(config)  # no cache here: we want a real round trip
try:
    out = llm.complete_json("You are a terse assistant.", "What is 2 + 3? Put the number in 'answer' and a short remark in 'note'.", Ping, tag="smoke")
except TransientLLMError as exc:
    sys.exit(f"Provider is rate-limiting or unreachable after retries: {exc}\nTry LLM_MIN_INTERVAL_S=6, or check the base URL / network.")
except LLMOutputError as exc:
    sys.exit(f"Model replied but not with valid JSON: {exc}\nTry LLM_JSON_MODE=none (prompt-only) or json_schema.")
except Exception as exc:  # noqa: BLE001
    sys.exit(
        f"Request failed: {type(exc).__name__}: {exc}\n"
        "Check the provider error, credentials, endpoint/model, and account billing or quota."
    )
print("parsed:", out)
print("stats :", llm.stats)
assert out.answer == 5, "model answered wrongly"
print("\nLLM provider OK")
