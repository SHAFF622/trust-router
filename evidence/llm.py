"""
One client for the model families the evidence graph uses.

"claude" goes to Anthropic and "openai" to OpenAI; both cost money, so each
only exists when its key (ANTHROPIC_API_KEY, OPENAI_API_KEY) is set. "local"
goes to the oMLX server on this laptop and costs nothing. Two families matter because two models from the same family
tend to make the same mistakes; agreement only means something when the
readers were built differently.

The local model reasons before it answers, and that reasoning eats tokens. A
budget sized for the answer alone gets used up mid-thought and the unfinished
thought lands in the reply, so every local call gets 6000 extra tokens of
headroom. Its reasoning comes back in `reasoning_content`; only `content` is
read, and even that is checked for shape rather than trusted.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time

import httpx

# Copied from app.py (importing app.py starts the whole app).
PRICES = {"claude-sonnet-5-5": (2, 10), "claude-haiku-5-5": (0.10, 0.50),
          "claude-opus-5-5": (4, 20),
          "gpt-4.1": (2, 8), "gpt-4.1-mini": (0.40, 1.60), "gpt-4o": (2.50, 10)}

# The oMLX server and model by default. Both can be pointed elsewhere (for
# example Ollama on :11434 with a smaller model when the big one does not fit
# in memory); whatever runs is recorded in the saved graph.
LOCAL_URL = os.environ.get("EVIDENCE_LOCAL_URL", "http://127.0.0.1:8000/v1")
LOCAL_MODEL = os.environ.get("EVIDENCE_LOCAL_MODEL", "qwen3.6-35b-a3b-4bit")
CLAUDE_MODEL = "claude-sonnet-5-5"
# The smaller OpenAI model reads papers (many short calls); the larger one answers chat.
OPENAI_MODEL = "gpt-4.1-mini"
OPENAI_CHAT_MODEL = "gpt-4.1"
FAMILIES = ("claude", "openai", "local")
PAID = ("claude", "openai")
THINKING_HEADROOM = 6000


def available_families() -> list[str]:
    """Which model families can be called right now."""
    out = []
    try:
        if httpx.get(f"{LOCAL_URL}/models", timeout=3).status_code == 200:
            out.append("local")
    except httpx.HTTPError:
        pass
    if os.environ.get("ANTHROPIC_API_KEY"):
        out.append("claude")
    if os.environ.get("OPENAI_API_KEY"):
        out.append("openai")
    return out


def parse_json(text: str, schema_keys: list[str]) -> dict | None:
    """
    The JSON object in a model reply, or None if there isn't a whole one with
    every expected key. Handles ```json fences and stray words around it.
    """
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    candidates = fenced + [text]
    for chunk in candidates:
        start = chunk.find("{")
        while start != -1:
            try:
                obj, _ = json.JSONDecoder().raw_decode(chunk[start:])
            except ValueError:
                start = chunk.find("{", start + 1)
                continue
            if isinstance(obj, dict) and all(k in obj for k in schema_keys):
                return obj
            start = chunk.find("{", start + 1)
    return None


class LLM:
    """
    Asks any family a question, keeps paid spending under a cap, and
    survives a dropped connection: three tries, waiting 2s then 4s, like
    app.Client. Errors retrying cannot fix, such as a bad key, fail at once.
    The cap is checked before each call, so with several threads in flight
    it can be overrun by the calls already started (a few cents at most).

    `claude_api`, `openai_api` and `local_api` let tests pass fake clients;
    normally they are built on first use.
    """

    TRIES = 3
    FATAL = ("AuthenticationError", "PermissionDeniedError",
             "BadRequestError", "NotFoundError")

    def __init__(self, cap: float = 2.0, *, claude_api=None, local_api=None, openai_api=None,
                 claude_model: str = CLAUDE_MODEL, openai_model: str = OPENAI_MODEL, sleep=time.sleep):
        self.cap = cap
        self.spend = 0.0
        self.calls = 0
        self.claude_model = claude_model
        self.openai_model = openai_model
        self._apis = {"claude": claude_api, "local": local_api, "openai": openai_api}
        self._sleep = sleep
        self._lock = threading.Lock()

    def _api(self, family: str):
        if self._apis.get(family) is not None:
            return self._apis[family]
        try:
            if family == "claude":
                from anthropic import Anthropic
                api = Anthropic(timeout=120.0, max_retries=0)
            elif family == "openai":
                from openai import OpenAI
                api = OpenAI(timeout=120.0, max_retries=0)  # the key comes from OPENAI_API_KEY
            else:
                from openai import OpenAI
                # Long timeout: a hard abstract can take the local model a while to think through.
                api = OpenAI(base_url=LOCAL_URL, api_key="local", timeout=300.0, max_retries=0)
        except ImportError:
            lib = "anthropic" if family == "claude" else "openai"
            raise RuntimeError(f"The {lib} library is missing from this Python. "
                               f"Run: {sys.executable} -m pip install {lib}") from None
        self._apis[family] = api
        return api

    def model(self, family: str) -> str:
        """The model name a family's calls go to."""
        return {"claude": self.claude_model, "openai": self.openai_model}.get(family, LOCAL_MODEL)

    def ask(self, family: str, prompt: str, max_tokens: int = 900, system: str = "",
            temperature: float | None = None) -> str:
        """The reply's text. `temperature` is sent only when given; otherwise the API's default."""
        if family not in FAMILIES:
            raise ValueError(f"Unknown model family {family!r}")
        if family in PAID and self.spend >= self.cap:
            raise RuntimeError(f"Budget cap of ${self.cap:.2f} reached.")
        api = self._api(family)
        temp = {} if temperature is None else {"temperature": temperature}
        for attempt in range(1, self.TRIES + 1):
            try:
                if family == "claude":
                    kw = {"system": system} if system else {}
                    r = api.messages.create(
                        model=self.claude_model, max_tokens=max_tokens,
                        messages=[{"role": "user", "content": prompt}], **kw, **temp)
                else:
                    msgs = ([{"role": "system", "content": system}] if system else []) + \
                           [{"role": "user", "content": prompt}]
                    local = family == "local"  # only the local model thinks before it answers
                    r = api.chat.completions.create(
                        model=self.model(family), messages=msgs,
                        max_tokens=max_tokens + (THINKING_HEADROOM if local else 0), **temp)
                break
            except Exception as e:  # noqa: BLE001 - judged by name, not by type
                name = e.__class__.__name__
                if name in self.FATAL or attempt == self.TRIES:
                    raise
                self._sleep(2 ** attempt)  # 2s, then 4s
        if family == "claude":
            pin, pout = PRICES.get(self.claude_model, (4, 20))
            cost = (r.usage.input_tokens * pin + r.usage.output_tokens * pout) / 1e6
            text = "".join(b.text for b in r.content if b.type == "text")
        elif family == "openai":
            pin, pout = PRICES.get(self.openai_model, (2, 8))
            cost = (r.usage.prompt_tokens * pin + r.usage.completion_tokens * pout) / 1e6
            text = r.choices[0].message.content or ""
        else:
            cost = 0.0
            # Only `content`. The reasoning sits in `reasoning_content` and is never read.
            text = r.choices[0].message.content or ""
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        with self._lock:
            self.spend += cost
            self.calls += 1
        return text.strip()

    def ask_json(self, family: str, prompt: str, schema_keys: list[str],
                 max_tokens: int = 900, system: str = "", temperature: float | None = None) -> dict | None:
        """A dict with every key in `schema_keys`, asking twice at most; None if both replies are malformed."""
        for _ in range(2):
            got = parse_json(self.ask(family, prompt, max_tokens=max_tokens, system=system,
                                      temperature=temperature), schema_keys)
            if got is not None:
                return got
        return None
