"""Fake model clients shaped like the Anthropic and OpenAI SDKs, so no test touches the network."""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)


class FakeLocal:
    """Stands in for openai.OpenAI. Replies are handed out in order; the last one repeats."""

    def __init__(self, replies, reasoning=""):
        self.replies = list(replies)
        self.reasoning = reasoning
        self.sent = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.sent.append(kw)
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(text, Exception):
            raise text
        msg = NS(content=text, reasoning_content=self.reasoning)
        return NS(choices=[NS(message=msg)],
                  usage=NS(prompt_tokens=1000, completion_tokens=500))


class FakeClaude:
    """Stands in for anthropic.Anthropic."""

    def __init__(self, replies, tin=1_000_000, tout=100_000):
        self.replies = list(replies)
        self.sent = []
        self.tin, self.tout = tin, tout
        self.messages = NS(create=self._create)

    def _create(self, **kw):
        self.sent.append(kw)
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(text, Exception):
            raise text
        return NS(content=[NS(type="text", text=text)],
                  usage=NS(input_tokens=self.tin, output_tokens=self.tout))


class FakeLLM:
    """
    Stands in for evidence.llm.LLM at the ask_json level. `answers` maps a
    family to a dict of fields (or a callable taking the prompt).
    """

    def __init__(self, answers):
        self.answers = answers
        self.asked = []
        self.spend, self.calls = 0.0, 0

    def ask_json(self, family, prompt, schema_keys, max_tokens=900, system=""):
        self.asked.append((family, prompt))
        self.calls += 1
        a = self.answers.get(family)
        a = a(prompt) if callable(a) else a
        if a is None or not all(k in a for k in schema_keys):
            return None
        return dict(a)
