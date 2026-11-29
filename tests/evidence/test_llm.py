"""The model client: JSON shape checks, retries, reasoning ignored, spend counted. Fake transports only."""

import pytest
from evidence_fakes import FakeClaude, FakeLocal

from evidence import llm as L

KEYS = ["population", "n"]


def test_json_inside_fences_is_returned_as_a_dict():
    fake = FakeLocal(['Here you go:\n```json\n{"population": "animal", "n": 12}\n```'])
    m = L.LLM(local_api=fake)
    assert m.ask_json("local", "q", KEYS) == {"population": "animal", "n": 12}
    assert m.calls == 1


def test_two_bad_replies_give_none():
    fake = FakeLocal(["I think the study used rats.", '{"population": "animal"'])
    m = L.LLM(local_api=fake)
    assert m.ask_json("local", "q", KEYS) is None
    assert m.calls == 2


def test_one_bad_reply_then_good_is_retried():
    fake = FakeLocal(["prose", '{"population": "human", "n": 40}'])
    assert L.LLM(local_api=fake).ask_json("local", "q", KEYS) == {"population": "human", "n": 40}


def test_missing_key_counts_as_bad_shape():
    fake = FakeLocal(['{"population": "human"}'])
    assert L.LLM(local_api=fake).ask_json("local", "q", KEYS) is None


def test_reasoning_content_is_never_read():
    fake = FakeLocal(['{"population": "human", "n": 1}'],
                     reasoning='{"population": "WRONG", "n": 999}')
    assert L.LLM(local_api=fake).ask_json("local", "q", KEYS) == {"population": "human", "n": 1}


def test_leaked_think_block_is_stripped():
    fake = FakeLocal(['<think>{"population": "WRONG", "n": 0}</think>{"population": "animal", "n": 3}'])
    assert L.LLM(local_api=fake).ask_json("local", "q", KEYS) == {"population": "animal", "n": 3}


def test_local_calls_cost_nothing_and_get_thinking_headroom():
    fake = FakeLocal(["ok"])
    m = L.LLM(local_api=fake)
    m.ask("local", "q", max_tokens=900)
    assert m.spend == 0.0
    assert fake.sent[0]["max_tokens"] == 900 + L.THINKING_HEADROOM
    assert fake.sent[0]["model"] == L.LOCAL_MODEL


def test_claude_spend_uses_the_app_price_table():
    fake = FakeClaude(["ok"], tin=1_000_000, tout=100_000)
    m = L.LLM(claude_api=fake, claude_model="claude-sonnet-5-5")
    assert m.ask("claude", "q", system="be brief") == "ok"
    pin, pout = L.PRICES["claude-sonnet-5-5"]
    assert m.spend == pytest.approx(pin + pout * 0.1)
    assert fake.sent[0]["system"] == "be brief"


def test_budget_cap_stops_claude():
    m = L.LLM(cap=0.01, claude_api=FakeClaude(["ok"]))
    m.ask("claude", "q")
    with pytest.raises(RuntimeError, match="Budget cap"):
        m.ask("claude", "q")


def test_transient_error_is_retried_with_backoff():
    class APITimeoutError(Exception):
        pass
    waits = []
    fake = FakeLocal([APITimeoutError(), "fine"])
    m = L.LLM(local_api=fake, sleep=waits.append)
    assert m.ask("local", "q") == "fine"
    assert waits == [2]


def test_fatal_error_is_not_retried():
    class AuthenticationError(Exception):
        pass
    fake = FakeClaude([AuthenticationError(), "never"])
    with pytest.raises(AuthenticationError):
        L.LLM(claude_api=fake, sleep=lambda s: None).ask("claude", "q")
    assert len(fake.sent) == 1


def test_available_families(monkeypatch):
    class R:
        status_code = 200
    monkeypatch.setattr(L.httpx, "get", lambda *a, **k: R())
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert L.available_families() == ["local", "claude"]
    monkeypatch.setenv("OPENAI_API_KEY", "y")
    assert L.available_families() == ["local", "claude", "openai"]
    monkeypatch.delenv("OPENAI_API_KEY")

    def down(*a, **k):
        raise L.httpx.ConnectError("no")
    monkeypatch.setattr(L.httpx, "get", down)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert L.available_families() == []


def test_openai_reads_with_the_small_model_and_is_priced_and_capped():
    fake = FakeLocal(['{"population": "human", "n": 4}'])  # the OpenAI SDK shape, priced per token
    m = L.LLM(cap=0.0009, openai_api=fake)
    assert m.ask_json("openai", "q", KEYS) == {"population": "human", "n": 4}
    sent = fake.sent[0]
    assert sent["model"] == "gpt-4.1-mini" and sent["max_tokens"] == 900  # no thinking headroom
    pin, pout = L.PRICES["gpt-4.1-mini"]
    assert m.spend == pytest.approx((1000 * pin + 500 * pout) / 1e6)
    with pytest.raises(RuntimeError, match="Budget cap"):
        m.ask("openai", "q")
    assert m.model("openai") == "gpt-4.1-mini" and m.model("local") == L.LOCAL_MODEL


def test_openai_chat_model_is_the_larger_one():
    fake = FakeLocal(["ok"])
    m = L.LLM(openai_api=fake, openai_model=L.OPENAI_CHAT_MODEL)
    m.ask("openai", "q")
    assert fake.sent[0]["model"] == "gpt-4.1"
