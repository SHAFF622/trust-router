"""Env loader, session store and run log. No network; sessions go to a temp folder."""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

from workspace import env, runlog, store  # noqa: E402


# --- env -------------------------------------------------------------------

def test_env_sets_allowed_names_only_and_returns_names(tmp_path, monkeypatch, capsys):
    for k in env.ALLOWED + ("SOMETHING_ELSE",):
        monkeypatch.delenv(k, raising=False)
    f = tmp_path / ".env.local"
    f.write_text("# a comment\n\n"
                 "OPENAI_API_KEY=sk-secret-one\n"
                 "export ANTHROPIC_API_KEY='sk-secret-two'\n"
                 'EVIDENCE_LOCAL_URL="http://127.0.0.1:9/v1"\n'
                 "SOMETHING_ELSE=nope\n"
                 "LIVE_PASSWORD=\n"
                 "not a pair\n")
    names = env.load(f)
    assert names == ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "EVIDENCE_LOCAL_URL"]
    assert os.environ["OPENAI_API_KEY"] == "sk-secret-one"
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-secret-two"
    assert os.environ["EVIDENCE_LOCAL_URL"] == "http://127.0.0.1:9/v1"
    assert "SOMETHING_ELSE" not in os.environ and "LIVE_PASSWORD" not in os.environ
    out = capsys.readouterr()
    assert "secret" not in out.out + out.err
    assert not any("secret" in n for n in names)


def test_env_never_overrides_what_is_already_set(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "from-the-shell")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    f = tmp_path / ".env.local"
    f.write_text("OPENAI_API_KEY=from-the-file\nANTHROPIC_API_KEY=from-the-file\n")
    assert env.load(f) == []
    assert os.environ["OPENAI_API_KEY"] == "from-the-shell"
    assert os.environ["ANTHROPIC_API_KEY"] == ""


def test_env_missing_file_sets_nothing(tmp_path):
    assert env.load(tmp_path / "nope") == []


# --- store -----------------------------------------------------------------

def test_new_session_saves_and_loads(tmp_path):
    s = store.new_session("Is   BPC-157 safe?", folder=tmp_path)
    assert store.valid_id(s["id"])
    assert s["title"] == "Is BPC-157 safe?" and s["turns"] == [] and s["log"] == []
    assert store.load(s["id"], folder=tmp_path) == s
    assert not list(tmp_path.glob(".*.tmp"))   # the temp file was renamed into place


def test_bad_ids_never_reach_outside_the_folder(tmp_path):
    for bad in ("../x", "..", "a/b", "", None, "20261129-141503-a1b2c3/../../etc", "x.json"):
        assert not store.valid_id(bad)
        assert store.load(bad, folder=tmp_path) is None
    with pytest.raises(ValueError):
        store.save({"id": "../evil"}, folder=tmp_path)


def test_list_sessions_newest_first(tmp_path):
    a = store.new_session("first", folder=tmp_path)
    b = store.new_session("second " + "word " * 40, folder=tmp_path)
    b["created"] = a["created"] + 1
    b["turns"].append({"question": "q?"})
    store.save(b, folder=tmp_path)
    (tmp_path / "junk.json").write_text("{}")
    got = store.list_sessions(folder=tmp_path)
    assert [x["id"] for x in got] == [b["id"], a["id"]]
    assert got[0]["turns"] == 1 and got[0]["last"] == "q?"
    assert len(got[0]["title"]) <= store.MAX_TITLE


# --- run log ---------------------------------------------------------------

def _session():
    return {"id": "20261129-000000-abcdef", "log": []}


def test_chain_verifies_and_survives_a_save(tmp_path):
    s = _session()
    runlog.append(s, turn=1, step_id="t1-s1", event="start", tool="evidence", args={"compound": "BPC-157"})
    runlog.append(s, turn=1, step_id="t1-s1", event="end", tool="evidence", result={"tier": "CHECK"}, ms=12)
    assert [e["seq"] for e in s["log"]] == [1, 2]
    assert s["log"][0]["prev"] == runlog.GENESIS and s["log"][1]["prev"] == s["log"][0]["hash"]
    assert runlog.verify(s["log"]) is None
    store.save(s, folder=tmp_path)
    assert runlog.verify(store.load(s["id"], folder=tmp_path)["log"]) is None


def test_edited_entry_is_named(tmp_path):   # Review Focus 3
    s = _session()
    for i in range(4):
        runlog.append(s, turn=1, step_id=f"t1-s{i}", event="end", tool="claim", result={"verdict": "UNCLEAR"})
    store.save(s, folder=tmp_path)
    p = tmp_path / f"{s['id']}.json"
    raw = json.loads(p.read_text())
    raw["log"][2]["result"]["verdict"] = "SUPPORTED"   # edited by hand
    p.write_text(json.dumps(raw))
    assert runlog.verify(store.load(s["id"], folder=tmp_path)["log"]) == 3


def test_removed_or_reordered_entries_are_named():
    s = _session()
    for i in range(3):
        runlog.append(s, event="start", tool="x", args={"i": i})
    assert runlog.verify(s["log"][:1] + s["log"][2:]) == 2
    assert runlog.verify([s["log"][1], s["log"][0], s["log"][2]]) == 1
    assert runlog.verify([]) is None


def test_chain_continues_across_turns():   # Review Focus 5
    s = _session()
    runlog.append(s, turn=1, event="start", tool="plan")
    runlog.append(s, turn=1, event="end", tool="plan")
    first_end = s["log"][-1]["hash"]
    runlog.append(s, turn=2, event="start", tool="plan")
    assert s["log"][-1]["prev"] == first_end and s["log"][-1]["seq"] == 3
    assert runlog.verify(s["log"]) is None


def test_append_rejects_unknown_fields_and_events():
    with pytest.raises(TypeError):
        runlog.append(_session(), event="start", hash="forged")
    with pytest.raises(ValueError):
        runlog.append(_session(), event="rewrite")


def test_env_handles_a_bom_and_inline_comments(tmp_path, monkeypatch):   # M6
    for k in env.ALLOWED:
        monkeypatch.delenv(k, raising=False)
    f = tmp_path / ".env.local"
    f.write_text("OPENAI_API_KEY=sk-one # the work key\n"
                 'ANTHROPIC_API_KEY="sk-two"  # quoted, then a comment\n'
                 "EVIDENCE_LOCAL_URL=http://127.0.0.1:9/v1#frag\n"
                 "EVIDENCE_LOCAL_MODEL='a # b'\n", encoding="utf-8-sig")
    assert env.load(f) == list(env.ALLOWED[:4])
    assert os.environ["OPENAI_API_KEY"] == "sk-one"
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-two"
    assert os.environ["EVIDENCE_LOCAL_URL"] == "http://127.0.0.1:9/v1#frag"   # no space before #: kept
    assert os.environ["EVIDENCE_LOCAL_MODEL"] == "a # b"                     # inside quotes: kept


def test_head_catches_a_deleted_tail():   # M8
    s = _session()
    for i in range(3):
        runlog.append(s, event="start", tool="x", args={"i": i})
    assert s["head"] == s["log"][-1]["hash"]
    assert runlog.verify(s["log"], head=s["head"]) is None and runlog.verify_session(s) is None
    assert runlog.verify(s["log"][:2]) is None                  # without the head, a cut tail cannot be seen
    assert runlog.verify(s["log"][:2], head=s["head"]) == 3      # with it, the first missing seq is named
    assert runlog.verify([], head=s["head"]) == 1
    assert runlog.verify_session({**s, "log": s["log"][:2]}) == 3
    assert runlog.verify_session({"log": s["log"]}) is None     # a session saved before "head" existed
