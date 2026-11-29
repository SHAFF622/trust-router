"""Shared fakes for the workspace tests: a fake LLM and a saved-topics folder in tmp. No network."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

from evidence import topics  # noqa: E402

SAVED = json.loads((ROOT / "data" / "topics" / "bpc-157.json").read_text())


class FakeLLM:
    """
    Stands in for evidence.llm.LLM. `reply(family, prompt, system)` gives the
    text for ask(); `json_reply` the dict for ask_json(). Every call adds
    `cost` to spend, as a paid family would.
    """

    def __init__(self, reply=None, json_reply=None, cost=0.0):
        self.reply = reply or (lambda family, prompt, system: "")
        self.json_reply = json_reply or (lambda family, prompt: None)
        self.cost = cost
        self.spend, self.calls = 0.0, 0
        self.asked = []

    def model(self, family):
        return f"fake-{family}"

    def _charge(self):
        self.spend += self.cost
        self.calls += 1

    def ask(self, family, prompt, max_tokens=900, system="", temperature=None):
        self._charge()
        self.asked.append((family, system, prompt))
        out = self.reply(family, prompt, system)
        if isinstance(out, Exception):
            raise out
        return out

    def ask_json(self, family, prompt, schema_keys, max_tokens=900, system="", temperature=None):
        self._charge()
        self.asked.append((family, system, prompt))
        return self.json_reply(family, prompt)


def topics_in(tmp_path, monkeypatch, saved: bool = True) -> Path:
    """Point evidence.topics at a tmp folder, holding a copy of the real saved BPC-157 graph if `saved`."""
    folder = tmp_path / "topics"
    folder.mkdir()
    monkeypatch.setattr(topics, "TOPICS", folder)
    monkeypatch.setattr(topics, "WRITE_DIR", folder)
    if saved:
        (folder / "bpc-157.json").write_text(json.dumps(SAVED))
    return folder
