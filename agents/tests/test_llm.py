import json
import tempfile
from types import SimpleNamespace

from agents.llm import (
    DiskCache, LLMClient, LLMOutputError, OpenAICompatTransport, TransientLLMError,
    extract_json, is_transient_error,
)
from agents.tests.helpers import FakeSchema, ScriptedTransport, make_config


def _client(replies, cache=None, sleep=None, clock=None, **cfg):
    t = ScriptedTransport(replies)
    kw = {}
    if sleep is not None:
        kw["sleep"] = sleep
    if clock is not None:
        kw["clock"] = clock
    return LLMClient(make_config(**cfg), transport=t, cache=cache, **kw), t


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('```\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here you go: {"a": {"b": 2}} Hope that helps.') == {"a": {"b": 2}}
    for bad in ("", "   ", "no json here", "{broken", None):
        try:
            extract_json(bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad!r}")


def test_happy_path_counts_one_call_and_adds_schema_instruction():
    c, t = _client([{"n": 7}])
    assert c.complete_json("sys", "user", FakeSchema) == 7
    assert c.stats["calls"] == 1 and c.stats["parse_retries"] == 0 and c.stats["cache_hits"] == 0
    msgs = t.requests[0]["messages"]
    assert msgs[0]["role"] == "system" and msgs[0]["content"].startswith("sys")
    assert "JSON Schema" in msgs[0]["content"] and '"n"' in msgs[0]["content"]
    assert t.requests[0]["json_mode"] == "json_object" and t.requests[0]["schema_name"] == "FakeSchema"


def test_message_without_system_gets_one_inserted():
    c, t = _client([{"n": 1}])
    c.chat_json([{"role": "user", "content": "hi"}], FakeSchema)
    assert t.requests[0]["messages"][0]["role"] == "system" and t.requests[0]["messages"][1]["content"] == "hi"


def test_parse_retry_feeds_error_back_and_counts_each_response():
    c, t = _client(["not json at all", {"n": "wrong type"}, {"n": 3}])
    assert c.complete_json("s", "u", FakeSchema) == 3
    assert c.stats["calls"] == 3 and c.stats["parse_retries"] == 2
    last = t.requests[2]["messages"]
    assert last[-1]["role"] == "user" and "not valid" in last[-1]["content"] and last[-2]["role"] == "assistant"


def test_gives_up_after_max_parse_retries():
    c, _ = _client(["x"] * 3, max_parse_retries=2)
    try:
        c.complete_json("s", "u", FakeSchema, tag="t1")
    except LLMOutputError as exc:
        assert "t1" in str(exc) and "3 attempts" in str(exc)
    else:
        raise AssertionError("expected LLMOutputError")
    assert c.stats["calls"] == 3


def test_cache_hit_skips_transport_and_reports_same_call_count():
    with tempfile.TemporaryDirectory() as d:
        c1, _ = _client(["garbage", {"n": 5}], cache=DiskCache(d))
        assert c1.complete_json("s", "u", FakeSchema) == 5
        assert c1.stats["calls"] == 2  # one parse retry
        c2, t2 = _client([], cache=DiskCache(d))  # no replies: any request would fail
        assert c2.complete_json("s", "u", FakeSchema) == 5
        assert t2.requests == []
        assert c2.stats["calls"] == 2 and c2.stats["cache_hits"] == 1 and c2.stats["real_requests"] == 1


def test_cache_key_depends_on_prompt_and_model():
    with tempfile.TemporaryDirectory() as d:
        cache = DiskCache(d)
        c, _ = _client([{"n": 1}, {"n": 2}, {"n": 3}], cache=cache)
        assert c.complete_json("s", "u1", FakeSchema) == 1
        assert c.complete_json("s", "u2", FakeSchema) == 2
        c2, _ = _client([{"n": 3}], cache=cache, model="another-model")
        assert c2.complete_json("s", "u1", FakeSchema) == 3  # different model => different key


def test_corrupt_cache_entry_is_ignored():
    with tempfile.TemporaryDirectory() as d:
        c, _ = _client([{"n": 1}], cache=DiskCache(d))
        c.complete_json("s", "u", FakeSchema)
        for f in __import__("pathlib").Path(d).glob("*.json"):
            f.write_text("{not json")
        c2, t2 = _client([{"n": 9}], cache=DiskCache(d))
        assert c2.complete_json("s", "u", FakeSchema) == 9 and len(t2.requests) == 1


def test_transient_errors_retried_with_exponential_backoff_not_counted_as_calls():
    sleeps = []
    c, t = _client([TransientLLMError("429"), TransientLLMError("503"), {"n": 4}], sleep=sleeps.append, retry_backoff_s=2.0)
    assert c.complete_json("s", "u", FakeSchema) == 4
    assert sleeps == [2.0, 4.0]
    assert c.stats["calls"] == 1 and c.stats["transient_retries"] == 2


def test_transient_errors_exhausted_raise():
    c, _ = _client([TransientLLMError("429")] * 3, sleep=lambda s: None, max_transient_retries=2)
    try:
        c.complete_json("s", "u", FakeSchema)
    except TransientLLMError:
        pass
    else:
        raise AssertionError("expected TransientLLMError")
    assert c.stats["calls"] == 0 and c.stats["transient_retries"] == 2


def test_non_transient_error_propagates_immediately():
    c, _ = _client([ValueError("bad api key")], sleep=lambda s: None)
    try:
        c.complete_json("s", "u", FakeSchema)
    except ValueError as exc:
        assert "bad api key" in str(exc)
    else:
        raise AssertionError("expected the error to propagate")


def test_throttle_spaces_requests():
    now = [100.0]
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        now[0] += s

    c, _ = _client([{"n": 1}, {"n": 2}, {"n": 3}], sleep=sleep, clock=lambda: now[0], min_interval_s=6.0)
    for u in ("a", "b", "c"):
        c.complete_json("s", u, FakeSchema)
    assert len(sleeps) == 2 and all(abs(s - 6.0) < 1e-9 for s in sleeps)


def test_token_usage_accumulates():
    c, _ = _client([{"n": 1}, {"n": 2}])
    c.complete_json("s", "a", FakeSchema)
    c.complete_json("s", "b", FakeSchema)
    assert c.stats["prompt_tokens"] == 20 and c.stats["completion_tokens"] == 10


def test_no_transport_and_no_key_gives_clear_error_only_when_a_request_is_needed():
    c = LLMClient(make_config(api_key=""))
    try:
        c.complete_json("s", "u", FakeSchema)
    except RuntimeError as exc:
        assert "LLM_API_KEY" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")


# --- OpenAI-compatible transport with a fake client ---------------------------------
class _FakeCompletions:
    def __init__(self, behaviour):
        self.behaviour, self.kwargs = behaviour, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.behaviour, Exception):
            raise self.behaviour
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.behaviour))],
                               usage=SimpleNamespace(prompt_tokens=11, completion_tokens=22))


def _fake_client(behaviour):
    comp = _FakeCompletions(behaviour)
    return SimpleNamespace(chat=SimpleNamespace(completions=comp)), comp


def test_transport_json_modes_and_usage():
    for mode, expected in (("json_object", {"type": "json_object"}), ("none", None)):
        client, comp = _fake_client('{"n": 1}')
        r = OpenAICompatTransport(make_config(), client=client).chat(
            [{"role": "user", "content": "x"}], json_mode=mode, schema_name="S", schema={}, temperature=0.0, max_tokens=50)
        assert r.text == '{"n": 1}' and r.prompt_tokens == 11 and r.completion_tokens == 22
        assert comp.kwargs.get("response_format") == expected and comp.kwargs["max_tokens"] == 50
    client, comp = _fake_client("{}")
    OpenAICompatTransport(make_config(), client=client).chat([], json_mode="json_schema", schema_name="S", schema={"a": 1}, temperature=0, max_tokens=1)
    assert comp.kwargs["response_format"]["json_schema"]["name"] == "S"


def test_transport_maps_transient_errors():
    class RateLimitError(Exception):
        status_code = 429

    class WeirdServerError(Exception):
        status_code = 503

    class AuthError(Exception):
        status_code = 401

    for exc_type, transient in ((RateLimitError, True), (WeirdServerError, True), (AuthError, False)):
        client, _ = _fake_client(exc_type("boom"))
        tr = OpenAICompatTransport(make_config(), client=client)
        try:
            tr.chat([], json_mode="none", schema_name="S", schema={}, temperature=0, max_tokens=1)
        except TransientLLMError:
            assert transient
        except exc_type:
            assert not transient
    assert not is_transient_error(RateLimitError("Insufficient balance or no resource package. Please recharge."))
    assert is_transient_error(type("APITimeoutError", (Exception,), {})("t"))
    assert not is_transient_error(ValueError("nope"))


def test_transport_none_content_becomes_empty_text():
    client, _ = _fake_client(None)
    r = OpenAICompatTransport(make_config(), client=client).chat([], json_mode="none", schema_name="S", schema={}, temperature=0, max_tokens=1)
    assert r.text == ""


def test_default_config_completion_cap_reaches_provider_request():
    from agents.config import load_config

    config = load_config(env={"LLM_API_KEY": "test-key"}, dotenv=False)
    client, completions = _fake_client('{"n": 1}')
    llm = LLMClient(config, transport=OpenAICompatTransport(config, client=client))

    assert llm.complete_json("system", "user", FakeSchema) == 1
    assert completions.kwargs["max_tokens"] == 1024
