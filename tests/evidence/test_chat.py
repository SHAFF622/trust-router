"""The topic chat: answers only from the graph, cites only its papers, says when it cannot answer. No network."""

import io
import json
import threading
from pathlib import Path

import pytest
from evidence_fakes import FakeLocal

from evidence import chat, topics
from evidence.llm import LLM

ROOT = Path(__file__).resolve().parents[2]
# The saved graph, without what a running app adds to the file (safety record, chat).
BPC = {k: v for k, v in json.loads((ROOT / "data" / "topics" / "bpc-157.json").read_text()).items()
       if k not in ("safety", "chat")}
PILOT = "39325560"   # Effect of BPC-157 on Symptoms in Patients with Interstitial Cystitis: A Pilot Study


def llm_saying(*replies):
    fake = FakeLocal(list(replies))
    return LLM(local_api=fake), fake


def test_invented_pmid_is_stripped():
    llm, _ = llm_saying(f"Twelve patients had less pain [PMID:{PILOT}]. A large trial agreed [PMID:99999999].")
    got = chat.answer(BPC, [], "Was it tested in patients with interstitial cystitis?", llm)
    assert got["cited"] == [PILOT]
    assert "99999999" not in got["answer"]
    assert f"[PMID:{PILOT}]" in got["answer"]


def test_mixed_and_bare_citations_keep_only_graph_papers():
    llm, _ = llm_saying(f"Pain fell [PMID: {PILOT}, 12345678]. See also PMID 87654321 and PMID {PILOT}.")
    got = chat.answer(BPC, [], "interstitial cystitis pain", llm)
    assert got["cited"] == [PILOT]
    assert "12345678" not in got["answer"] and "87654321" not in got["answer"]


def test_uncovered_question_says_so_and_cites_nothing():
    # Review Focus 4: even if the model adds a citation after saying so, nothing is cited.
    llm, _ = llm_saying(f"The papers in this topic don't cover that. But [PMID:{PILOT}] is about the bladder.")
    got = chat.answer(BPC, [], "Does it work for hair loss?", llm)
    assert "The papers in this topic don't cover that" in got["answer"]
    assert got["cited"] == []


def test_uncovered_in_the_models_own_words_cites_nothing():
    # What granite3.1-dense:8b really said to this question, cut short.
    llm, _ = llm_saying("The provided information does not directly address the effectiveness of BPC-157 "
                        f"for hair loss. A rat study used 10 µg/kg [PMID:{PILOT}].")
    got = chat.answer(BPC, [], "Does it work for hair loss?", llm)
    assert got["answer"] == chat.UNCOVERED and got["cited"] == []


def test_a_gap_mentioned_later_does_not_hide_a_grounded_answer():
    llm, _ = llm_saying(f"Twelve patients had less pain [PMID:{PILOT}]. It does not address hair loss.")
    assert chat.answer(BPC, [], "interstitial cystitis", llm)["cited"] == [PILOT]


def test_turns_the_model_invents_are_cut_off():
    llm, _ = llm_saying(f"Twelve patients [PMID:{PILOT}].\n\nQuestion: What dose?\n\nAnswer: 10 µg/kg [PMID:41599743].")
    got = chat.answer(BPC, [], "interstitial cystitis", llm)
    assert got["cited"] == [PILOT] and "What dose" not in got["answer"]


def test_answer_with_no_source_is_treated_as_uncovered():
    llm, _ = llm_saying("Yes, it regrows hair in most people within a month.")
    got = chat.answer(BPC, [], "Does it work for hair loss?", llm)
    assert got == {"answer": chat.UNCOVERED, "cited": [], "model": got["model"]}


def test_summary_numbers_count_as_a_source():
    llm, _ = llm_saying("12 people were studied across trials and case reports [summary].")
    got = chat.answer(BPC, [], "How many people has BPC-157 been tested in?", llm)
    assert got["answer"].startswith("12 people") and got["cited"] == []


def test_context_has_the_counts_the_groups_and_at_most_twelve_papers():
    llm, fake = llm_saying("[summary] 0 controlled trials.")
    chat.answer(BPC, [{"role": "user", "content": "earlier question"},
                      {"role": "assistant", "content": "earlier answer"}],
                "How many people has BPC-157 been tested in? Any human trial in patients?", llm)
    sent = fake.sent[0]["messages"]
    assert sent[0]["role"] == "system" and "[PMID:12345]" in sent[0]["content"]
    prompt = sent[1]["content"]
    assert "Controlled trials in people: 0" in prompt
    assert "Sikiric P lab, University of Zagreb with 177 papers (55% of all papers found)" in prompt
    assert "Group 1: Skrtic A lab, University of Zagreb" in prompt
    assert f"[PMID:{PILOT}]" in prompt          # the human pilot is among the papers chosen
    assert prompt.count("\nAbstract: ") <= chat.TOP
    assert "earlier question" in prompt and "earlier answer" in prompt


def test_relevant_ranks_by_overlap_and_ignores_the_compound_name():
    assert chat.relevant(BPC, "BPC-157") == []
    top = chat.relevant(BPC, "interstitial cystitis bladder")
    assert top and top[0]["pmid"] == PILOT


def test_model_name_says_who_answered():
    llm, _ = llm_saying("[summary] x")
    assert chat.answer(BPC, [], "people", llm, family="local")["model"].endswith("(local)")


@pytest.mark.parametrize("name,want", [("BPC-157", "bpc-157"), ("  TB 500 ", "tb-500"),
                                       ("Thymosin β4", "thymosin-4"), ("../etc/passwd", "etc-passwd")])
def test_slug(name, want):
    assert topics.slug(name) == want


@pytest.mark.parametrize("bad", ["", "-", "..", "../x", "a/b", "a\\b", "BPC-157", "a..b", "x.json",
                                 "a--b", "-a", "a" * 81, None])
def test_valid_slug_refuses_ways_out_of_the_folder(bad):
    assert not topics.valid_slug(bad)
    if isinstance(bad, str):
        with pytest.raises(ValueError):
            topics.load(bad, (Path("/tmp"),))


def test_slug_of_nothing_is_an_error():
    with pytest.raises(ValueError):
        topics.slug("!!!")


def _tmp_topic(tmp_path, **extra):
    topics.save("bpc-157", {**BPC, **extra}, tmp_path)
    return (tmp_path,)


def test_ask_saves_both_turns_atomically(tmp_path):
    dirs = _tmp_topic(tmp_path)
    llm, _ = llm_saying(f"Twelve patients [PMID:{PILOT}].")
    got = topics.ask("bpc-157", "interstitial cystitis?", llm, "local", folder=tmp_path, read_dirs=dirs)
    saved = topics.load("bpc-157", dirs)
    assert [t["role"] for t in saved["chat"]] == ["user", "assistant"]
    assert saved["chat"][1]["cited"] == [PILOT] and saved["chat"][1]["model"] == got["model"]
    assert saved["papers"] == BPC["papers"]
    assert not list(tmp_path.glob(".*.tmp"))


def test_two_questions_at_once_both_kept(tmp_path):
    dirs = _tmp_topic(tmp_path)
    errors = []

    def one(q):
        try:
            llm, _ = llm_saying("[summary] 12 people.")
            topics.ask("bpc-157", q, llm, "local", folder=tmp_path, read_dirs=dirs)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=one, args=(f"question {i}",)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert len(topics.load("bpc-157", dirs)["chat"]) == 12


def test_ask_refuses_an_empty_question_and_a_missing_topic(tmp_path):
    llm, fake = llm_saying("x")
    with pytest.raises(ValueError):
        topics.ask("bpc-157", "   ", llm, "local", folder=tmp_path, read_dirs=(tmp_path,))
    with pytest.raises(LookupError):
        topics.ask("nothing-here", "q", llm, "local", folder=tmp_path, read_dirs=(tmp_path,))
    assert fake.sent == []


def test_safety_record_fetched_once_and_kept(tmp_path):
    _tmp_topic(tmp_path)
    calls = []

    def record(compound, names):
        calls.append((compound, names))
        return {"summary": {"reported": [], "flagged": ["FDA compounding list: x"], "not_found": []}}

    t = topics.with_safety("bpc-157", topics.load("bpc-157", (tmp_path,)), record, tmp_path)
    t = topics.with_safety("bpc-157", topics.load("bpc-157", (tmp_path,)), record, tmp_path)
    assert len(calls) == 1 and t["safety"]["summary"]["flagged"]
    assert not any('"' in n or " AND " in n for n in calls[0][1])   # search expressions are not names


def test_failed_safety_fetch_is_reported_not_saved(tmp_path):
    _tmp_topic(tmp_path)

    def record(compound, names):
        raise OSError("offline")

    t = topics.with_safety("bpc-157", topics.load("bpc-157", (tmp_path,)), record, tmp_path)
    assert "safety_error" in t and "safety" not in topics.load("bpc-157", (tmp_path,))


# ---- the HTTP routes in app.py, through its real Handler ----------------------

@pytest.fixture
def app_mod(tmp_path, monkeypatch):
    import knowledge
    monkeypatch.setattr(knowledge, "open_world", lambda: None)   # no world model database in tests
    import app
    monkeypatch.setattr(topics, "TOPICS", tmp_path)
    monkeypatch.setattr(topics, "WRITE_DIR", tmp_path)
    topics.save("bpc-157", {**BPC, "safety": {"summary": {"reported": [], "flagged": [], "not_found": []}}},
                tmp_path)
    monkeypatch.setattr(app, "chat_family", lambda: "local")
    monkeypatch.setattr(app, "LLM", lambda cap: LLM(local_api=FakeLocal([f"Pilot study [PMID:{PILOT}]."])))
    monkeypatch.setitem(app.STATE, "topic", None)
    return app


def call(app, method, path, body=None):
    raw = json.dumps(body or {}).encode()
    h = app.Handler.__new__(app.Handler)
    h.path, h.headers = path, {"Content-Length": str(len(raw))}
    h.rfile, h.wfile = io.BytesIO(raw), io.BytesIO()
    h.send_response = lambda code: None
    h.send_header = lambda k, v: None
    h.end_headers = lambda: None
    (h.do_GET if method == "GET" else h.do_POST)()
    return json.loads(h.wfile.getvalue())


def test_get_topic_returns_the_saved_graph_and_shows_it_on_the_brain_view(app_mod):
    got = call(app_mod, "GET", "/api/topic/bpc-157")
    assert got["compound"] == "BPC-157" and got["slug"] == "bpc-157" and len(got["papers"]) == 60
    steps = [s["key"] for s in app_mod.STATE["topic"]["steps"]]
    assert steps == ["search", "extract:local", "group", "tier"]
    assert call(app_mod, "GET", "/api/topics")["topics"][0]["slug"] == "bpc-157"


def test_get_topic_refuses_a_path_outside_the_folder(app_mod):
    assert "error" in call(app_mod, "GET", "/api/topic/..%2F..%2Fapp")
    assert "error" in call(app_mod, "GET", "/api/topic/../app")
    assert call(app_mod, "GET", "/api/topic/not-built")["missing"] is True


def test_chat_endpoint_answers_and_appends_history(app_mod, tmp_path):
    got = call(app_mod, "POST", "/api/topic/bpc-157/chat", {"question": "interstitial cystitis?"})
    assert got["cited"] == [PILOT] and got["model"].endswith("(local)")
    assert len(topics.load("bpc-157", (tmp_path,))["chat"]) == 2
    assert "error" in call(app_mod, "POST", "/api/topic/bpc-157/chat", {"question": ""})
    assert "error" in call(app_mod, "POST", "/api/topic/..%2Fx/chat", {"question": "q"})


def test_panel_run_needs_a_key(app_mod, monkeypatch):
    monkeypatch.setattr(app_mod, "PANEL_READY", False)
    assert call(app_mod, "POST", "/api/run", {"question": "q"})["error"] == app_mod.NO_KEY
