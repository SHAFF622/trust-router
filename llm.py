"""
One place that decides which model service the command-line scripts call.

The rule matches app.py: if OPENAI_API_KEY is set and ANTHROPIC_API_KEY is not,
use OpenAI. Otherwise use Anthropic. So a machine with both keys keeps its old
Claude behaviour, and a machine with only an OpenAI key now works too.

Scripts name a model by its job size ("big", "mid", "small") and this module
turns that into a real model id for whichever service is in use.
"""

from __future__ import annotations

import os
import sys

USE_OPENAI = bool(os.environ.get("OPENAI_API_KEY")) and not os.environ.get("ANTHROPIC_API_KEY")
PROVIDER = "openai" if USE_OPENAI else "anthropic"

# Same pairs app.py uses: Opus <-> gpt-4o, Sonnet <-> gpt-4.1, Haiku <-> gpt-4.1-mini.
_MODELS = {
    "anthropic": {"big": "claude-opus-5-5", "mid": "claude-sonnet-5-5", "small": "claude-haiku-5-5"},
    "openai": {"big": "gpt-4o", "mid": "gpt-4.1", "small": "gpt-4.1-mini"},
}

# Dollars per million tokens, (input, output).
PRICES = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
}


def model(size: str) -> str:
    """The model id for a job size ("big", "mid" or "small") on the service in use."""
    return _MODELS[PROVIDER][size]


def price(model_id: str) -> tuple[float, float]:
    """Per-million-token prices. An unknown model is priced like the dearest one, so caps stay safe."""
    return PRICES.get(model_id, (4.00, 20.00))


def require_key(hint: str = "") -> None:
    """Exit with a clear message when neither key is set."""
    if not (os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")):
        sys.exit("Set OPENAI_API_KEY or ANTHROPIC_API_KEY" + (f", {hint}" if hint else " first."))


def make_api():
    """The raw SDK client for the service in use."""
    try:
        if USE_OPENAI:
            from openai import OpenAI
            return OpenAI()
        from anthropic import Anthropic
        return Anthropic()
    except ImportError:
        sys.exit(f"The {PROVIDER} library is missing. Run: {sys.executable} -m pip install {PROVIDER}")


def complete(api, model_id: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    """One user-turn call. Returns (text, input tokens, output tokens)."""
    if USE_OPENAI:
        r = api.chat.completions.create(
            model=model_id, max_completion_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}])
        return ((r.choices[0].message.content or "").strip(),
                r.usage.prompt_tokens, r.usage.completion_tokens)
    r = api.messages.create(
        model=model_id, max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}])
    return ("".join(b.text for b in r.content if b.type == "text").strip(),
            r.usage.input_tokens, r.usage.output_tokens)
