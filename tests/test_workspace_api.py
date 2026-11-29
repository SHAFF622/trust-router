"""
The Workspace routes in app.py and api/index.py, with a fake workspace package.

The real package (workspace/agent.py, store.py, runlog.py) is built on its own;
these tests put a stand-in in sys.modules, so they check only the routes: input
checks, same-origin rules, status codes, and that a hosted session needs the password.
"""

import asyncio
import http.client
import importlib
import json
import sys
import threading
import types
from http.server import ThreadingHTTPServer

import pytest

SESSION = {"id": "s-1", "title": "q", "created": 1.0,
           "turns": [{"question": "q", "asked": 1.0, "plan": {"tools": [], "source": "model"},
                      "steps": [{"id": "a", "state": "done"}], "notebook": [],
                      "answer": {"text": "x", "cited": [], "tier": "CHECK", "trust": 0.5, "votes": [], "model": "m"},
                      "spend": 0}],
           "log": [{"seq": 1}, {"seq": 2}]}


@pytest.fixture
def fake_ws(monkeypatch):
    """A fake workspace package; .calls records each start_turn."""
    calls, sessions = [], {"s-1": SESSION}

    def start_turn(session_id, question, hosted):
        calls.append((session_id, question, hosted))
        return session_id or "s-new"

    agent = types.SimpleNamespace(start_turn=start_turn, load_session=lambda sid: sessions.get(sid))
    store = types.SimpleNamespace(load=lambda sid: pytest.fail("reads go through agent.load_session"),
                                  list_sessions=lambda: [{"id": "s-1", "title": "q", "created": 1.0}])
    runlog = types.SimpleNamespace(
        verify_session=lambda s: 2 if len(s["log"]) == 2 and s["log"][1].get("bad") else None)
    pkg = types.ModuleType("workspace")
    pkg.agent, pkg.store, pkg.runlog = agent, store, runlog
    monkeypatch.setitem(sys.modules, "workspace", pkg)
    for name, mod in (("agent", agent), ("store", store), ("runlog", runlog)):
        monkeypatch.setitem(sys.modules, f"workspace.{name}", mod)
    pkg.calls, pkg.sessions = calls, sessions
    return pkg


@pytest.fixture
def app_mod():
    import app
    return app


def test_ask_starts_a_turn_and_returns_the_session(app_mod, fake_ws):
    assert app_mod.ask_post({"question": "  Is BPC-157 safe?  "}) == (200, {"session": "s-new"})
    assert app_mod.ask_post({"session": "s-1", "question": "again"}) == (200, {"session": "s-1"})
    assert fake_ws.calls == [(None, "Is BPC-157 safe?", False), ("s-1", "again", False)]


@pytest.mark.parametrize("body, code", [
    ({"question": ""}, 400),
    ({"question": "   "}, 400),
    ({"question": "x" * 2001}, 400),
    ({"session": "../etc", "question": "q"}, 400),
    ({"session": "S/1", "question": "q"}, 400),
    ({"session": "no-such", "question": "q"}, 404),
    ([], 400),
])
def test_ask_rejects_bad_input(app_mod, fake_ws, body, code):
    status, out = app_mod.ask_post(body)
    assert status == code and out["error"]
    assert fake_ws.calls == []


def test_ask_reports_a_start_failure(app_mod, fake_ws):
    def boom(*a):
        raise OSError("no model")
    fake_ws.agent.start_turn = boom
    status, out = app_mod.ask_post({"question": "q"})
    assert status == 500 and "no model" in out["error"]


def test_session_reads_and_verify(app_mod, fake_ws):
    assert app_mod.session_get("/api/sessions") == (200, {"sessions": [{"id": "s-1", "title": "q", "created": 1.0}]})
    assert app_mod.session_get("/api/session/s-1") == (200, SESSION)
    assert app_mod.session_get("/api/session/s-1/verify") == (200, {"ok": True, "broken_at": None})
    fake_ws.sessions["s-2"] = {**SESSION, "id": "s-2", "log": [{"seq": 1}, {"seq": 2, "bad": True}]}
    assert app_mod.session_get("/api/session/s-2/verify") == (200, {"ok": False, "broken_at": 2})
    assert app_mod.session_get("/api/session/nope")[0] == 404
    assert app_mod.session_get("/api/session/nope/verify")[0] == 404
    assert app_mod.session_get("/api/session/..%2Fx")[0] == 400
    assert app_mod.session_get("/api/session/s-1/other")[0] == 400


def test_a_missing_backend_answers_503(app_mod, monkeypatch):
    monkeypatch.setitem(sys.modules, "workspace", None)   # import fails
    for name in ("agent", "store", "runlog"):
        monkeypatch.setitem(sys.modules, f"workspace.{name}", None)
    assert app_mod.session_get("/api/sessions")[0] == 503
    status, out = app_mod.ask_post({"question": "q"})
    assert status == 503 and "workspace backend is missing" in out["error"]


def test_turn_state(app_mod):
    assert app_mod.turn_state({"turns": []}) == "idle"
    assert app_mod.turn_state({"turns": [{"steps": []}]}) == "running"
    assert app_mod.turn_state({"turns": [{"steps": [{"state": "done"}, {"state": "pending"}]}]}) == "running"
    assert app_mod.turn_state({"turns": [{"steps": [{"state": "done"}, {"state": "skipped"}]}]}) == "settled"


# ---- the laptop server: same-origin, Content-Type and size rules ----------------

@pytest.fixture
def server(app_mod, fake_ws, monkeypatch):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app_mod.Handler)
    monkeypatch.setattr(app_mod, "PORT", srv.server_address[1])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def _req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    out = r.status, json.loads(r.read() or b"{}")
    c.close()
    return out


def test_http_ask_and_reads(server, fake_ws):
    json_ct = {"Content-Type": "application/json"}
    assert _req(server, "POST", "/api/ask", b'{"question": "q"}', json_ct) == (200, {"session": "s-new"})
    own = {**json_ct, "Origin": f"http://localhost:{server}"}
    assert _req(server, "POST", "/api/ask", b'{"question": "q"}', own)[0] == 200
    assert _req(server, "GET", "/api/sessions")[0] == 200
    assert _req(server, "GET", "/api/session/s-1")[1]["id"] == "s-1"
    assert _req(server, "GET", "/api/session/s-1/verify")[1] == {"ok": True, "broken_at": None}
    assert _req(server, "GET", "/api/session/missing")[0] == 404


def test_http_ask_refuses_other_sites_and_bad_bodies(server, fake_ws):
    json_ct = {"Content-Type": "application/json"}
    # A form post from another site (CSRF) and a JSON post from another origin.
    assert _req(server, "POST", "/api/ask", b'{"question": "q"}', {"Content-Type": "text/plain"})[0] == 403
    assert _req(server, "POST", "/api/ask", b'{"question": "q"}',
                {**json_ct, "Origin": "http://evil.example"})[0] == 403
    assert _req(server, "POST", "/api/ask", b"[1]", json_ct)[0] == 400
    assert _req(server, "POST", "/api/ask", b"not json", json_ct)[0] == 400
    assert _req(server, "POST", "/api/ask", b"x" * (64 * 1024 + 1), json_ct)[0] == 413
    assert fake_ws.calls == []


# ---- the hosted site: everything needs the password ------------------------------

def _hit(index, method, path, body=b"{}", pw="pw"):
    sent, msgs = [], [{"body": body, "more_body": False}]

    async def receive():
        return msgs.pop(0)

    async def send(m):
        sent.append(m)

    headers = [(b"x-live-password", pw.encode())] if pw is not None else []
    asyncio.run(index.app({"type": "http", "method": method, "path": path, "headers": headers}, receive, send))
    status = sent[0]["status"]
    raw = b"".join(m.get("body", b"") for m in sent[1:])
    if dict(sent[0]["headers"]).get(b"content-type") == b"application/x-ndjson":
        return status, [json.loads(x) for x in raw.splitlines() if x.strip()]
    return status, json.loads(raw)


@pytest.fixture
def index(fake_ws, monkeypatch):
    monkeypatch.setenv("LIVE_PASSWORD", "pw")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    return importlib.import_module("api.index")


def test_hosted_session_reads_need_the_password(index):
    for path in ("/api/sessions", "/api/session/s-1", "/api/session/s-1/verify"):
        assert _hit(index, "GET", path, pw=None)[0] == 401
        assert _hit(index, "GET", path, pw="wrong")[0] == 401
        assert _hit(index, "GET", path)[0] == 200
    assert _hit(index, "GET", "/api/session/s-1")[1]["id"] == "s-1"
    assert _hit(index, "GET", "/api/session/missing")[0] == 404


def test_hosted_reads_without_a_password_set_answer_503(index, monkeypatch):
    monkeypatch.delenv("LIVE_PASSWORD")
    assert _hit(index, "GET", "/api/sessions")[0] == 503


def test_hosted_ask_needs_the_password_and_streams_the_session(index, fake_ws):
    assert _hit(index, "POST", "/api/live/ask", b'{"question": "q"}', pw=None)[0] == 401
    assert _hit(index, "POST", "/api/live/ask", b'{"question": ""}')[0] == 400
    assert _hit(index, "POST", "/api/live/ask", b"[]")[0] == 400
    assert _hit(index, "POST", "/api/live/ask", b"x" * 70000)[0] == 413
    status, lines = _hit(index, "POST", "/api/live/ask", b'{"session": "s-1", "question": "q"}')
    assert status == 200 and lines[-1]["id"] == "s-1"   # the finished session ends the stream
    assert fake_ws.calls == [("s-1", "q", True)]          # hosted=True: no fresh reading


# ---- the backend's own rules: its id check, busy sessions, interrupted turns -----

def test_ask_maps_the_agents_errors(app_mod, fake_ws):
    def busy(*a):
        raise RuntimeError("A question is still running in this session.")
    fake_ws.agent.start_turn = busy
    assert app_mod.ask_post({"session": "s-1", "question": "q"})[0] == 409

    def gone(*a):
        raise LookupError("There is no such session.")
    fake_ws.agent.start_turn = gone
    assert app_mod.ask_post({"question": "q"})[0] == 404


def test_the_stores_id_rule_wins(app_mod, fake_ws):
    fake_ws.store.valid_id = lambda sid: sid == "s-1"
    assert app_mod.session_get("/api/session/s-1")[0] == 200
    assert app_mod.session_get("/api/session/s-2")[0] == 400
    assert app_mod.ask_post({"session": "other", "question": "q"})[0] == 400


def test_reads_go_through_load_session_so_a_dead_turn_ends(app_mod, fake_ws):
    # agent.load_session marks a turn a stopped server left "running" as failed; the route returns that.
    failed = {**SESSION["turns"][0], "state": "failed"}
    fake_ws.agent.load_session = lambda sid: {**SESSION, "turns": [failed]} if sid == "s-1" else None
    status, out = app_mod.session_get("/api/session/s-1")
    assert status == 200 and out["turns"][0]["state"] == "failed" and app_mod.turn_state(out) == "settled"


def test_a_hosted_stream_ends_when_the_session_is_gone(index, fake_ws):   # M9
    fake_ws.agent.start_turn = lambda sid, q, hosted: "s-gone"   # started, then lost by this server copy
    status, lines = _hit(index, "POST", "/api/live/ask", b'{"question": "q"}')
    assert status == 200 and len(lines) == 1 and lines[0] == {"id": "s-gone", "turns": []}


def test_turn_state_follows_the_turns_own_state(app_mod):
    assert app_mod.turn_state({"turns": [{"state": "running", "steps": [{"state": "done"}]}]}) == "running"
    assert app_mod.turn_state({"turns": [{"state": "failed", "steps": [{"state": "pending"}]}]}) == "settled"
