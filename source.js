/*
  Where the run comes from. Both pages (app.html and brain.html) use this file.

  There are three ways to open the app:
    local  On this laptop, with `python3 app.py`. The server holds the run.
    demo   The public site. It shows one recorded run. Nobody can start a run,
           so no AI key is used and it costs nothing.
    live   The public site at /live. It needs a password. The server streams
           the run, and this browser keeps it, so the brain tab can read it.

  For a test, add ?mode=demo or ?mode=live to the address.
*/
(function () {
  const params = new URLSearchParams(location.search);
  const local = ["localhost", "127.0.0.1", "::1", ""].includes(location.hostname);
  const mode = params.get("mode") ||
    (local ? "local" : location.pathname.startsWith("/live") ? "live" : "demo");

  const KEY_STATE = "tr-live-state", KEY_PW = "tr-live-password";
  const EMPTY = () => ({status: "idle", question: "", steps: [], claims: [], papers: [],
    lit_stats: {}, spend: 0, calls: 0, error: "", trace: {shared: [], lanes: []}});
  const store = {
    get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* private window */ } },
    del(k) { try { localStorage.removeItem(k); } catch (e) { /* private window */ } },
  };

  let demo = null, demoChanges = {};   // the recorded run, and dismissals made while viewing it
  let liveMemory = null;               // a copy in memory, if the browser blocks storage

  async function demoState() {
    if (!demo) {
      try {
        const r = await fetch("/demo-run.json", {cache: "no-store"});
        demo = r.ok ? await r.json() : null;
        // A file saved before a run finished has no findings. Treat it as not ready.
        if (!demo || !(demo.trace && demo.trace.lanes && demo.trace.lanes.length))
          demo = {...EMPTY(), demoMissing: true, error: "The recorded run is not ready yet."};
      } catch (e) { demo = {...EMPTY(), demoMissing: true, error: "The recorded run is not ready yet."}; }
    }
    const s = JSON.parse(JSON.stringify(demo));
    (s.trace.lanes || []).forEach((ln, i) => { if (demoChanges[i]) ln.dismissed = true; });
    return s;
  }

  function liveState() {
    const raw = store.get(KEY_STATE);
    if (raw) { try { return JSON.parse(raw); } catch (e) { /* fall through */ } }
    return liveMemory || EMPTY();
  }
  function saveLive(s) { liveMemory = s; store.set(KEY_STATE, JSON.stringify(s)); }

  // Read a server stream: one full JSON copy per line. Returns the last one.
  async function lines(path, body, onLine) {
    const r = await fetch(path, {method: "POST",
      headers: {"Content-Type": "application/json", "X-Live-Password": TR.password() || ""},
      body: JSON.stringify(body)});
    if (!r.ok || !r.body) {
      let msg = `The server said ${r.status}.`;
      try { msg = (await r.json()).error || msg; } catch (e) { /* not JSON */ }
      const err = new Error(msg); err.status = r.status; throw err;
    }
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "", last = null;
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim(); buf = buf.slice(nl + 1);
        if (!line) continue;
        last = JSON.parse(line); onLine(last);
      }
    }
    return last;
  }

  // The panel's run, streamed in live mode; this browser keeps it.
  async function stream(path, body, onUpdate) {
    const last = await lines(path, body, s => { saveLive(s); if (onUpdate) onUpdate(s); });
    // If the line dropped mid-run, say so, rather than look busy forever.
    if (last && (last.status === "running" || last.fixing != null)) {
      last.status = "error"; last.fixing = null;
      last.error = "The connection stopped before the run ended. Start the run again.";
      saveLive(last); if (onUpdate) onUpdate(last);
    }
    return last;
  }

  // A GET that answers JSON or throws the server's own error message.
  async function getJSON(path, password) {
    const r = await fetch(path, {cache: "no-store",
      headers: password ? {"X-Live-Password": TR.password() || ""} : {}});
    const b = await r.json().catch(() => ({}));
    if (!r.ok) { const e = new Error(b.error || `The server said ${r.status}.`); e.status = r.status; throw e; }
    return b;
  }
  const wsSeen = {};   // live mode: the sessions streamed to this browser, if another server copy has lost them

  const post = async (path, body) =>
    (await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body)})).json();

  const TR = window.TR = {
    mode,
    // Where this mode's pages live, for links between the main page and the brain view.
    home: mode === "live" ? "/live" : "/",
    brain: mode === "live" ? "/live/brain" : "/brain",

    async getState() {
      if (mode === "local") return (await fetch("/api/state")).json();
      if (mode === "demo") return demoState();
      return liveState();
    },

    async run(question, budget, onUpdate) {
      if (mode === "local") {
        const b = await post("/api/run", {question, budget});
        if (b.error) throw new Error(b.error);
        return;
      }
      if (mode === "demo") throw new Error("This is a recorded run. Open the live app to ask a new question.");
      saveLive({...EMPTY(), status: "running", question, started: Date.now() / 1000});
      return stream("/api/live/run", {question, budget}, onUpdate);
    },

    async fix(i, claim, budget, onUpdate) {
      if (mode === "local") {
        const b = await post("/api/fix", {i, claim, budget});
        if (b.error) throw new Error(b.error);
        return;
      }
      if (mode === "demo") throw new Error("You can only correct a finding in the live app, at /live/brain.");
      const s = liveState();
      s.fixing = i; saveLive(s);
      return stream("/api/live/fix", {state: s, i, claim}, onUpdate);
    },

    async dismiss(i) {
      if (mode === "local") {
        const b = await post("/api/dismiss", {i});
        if (b.error) throw new Error(b.error);
        return;
      }
      if (mode === "demo") { demoChanges[i] = true; return; }
      const s = liveState();
      if (s.trace && s.trace.lanes && s.trace.lanes[i]) s.trace.lanes[i].dismissed = true;
      saveLive(s);
    },

    // The Peptide tab. Saved graphs can be read in every mode. Building one needs
    // the laptop server; asking about one needs the laptop server or, in live
    // mode, the password, because each answer is a model call.
    async topics() { return (await fetch("/api/topics")).json(); },
    async topic(slug) { return (await fetch(`/api/topic/${encodeURIComponent(slug)}`)).json(); },

    async buildTopic(compound) {
      if (mode !== "local") throw new Error("Building a compound's graph takes minutes. Run app.py on your computer to do it.");
      const b = await post("/api/topic", {compound});
      if (b.error) throw new Error(b.error);
      return b;
    },

    async chat(slug, question) {
      const path = `/api/topic/${encodeURIComponent(slug)}/chat`;
      if (mode === "local") return post(path, {question});
      if (mode === "demo") throw new Error("This is the recorded site. Open the live app at /live to ask questions.");
      if (!TR.password()) throw new Error("Sign in with the live password on the Ask the panel tab first.");
      const r = await fetch("/api/live" + path.slice(4), {method: "POST",
        headers: {"Content-Type": "application/json", "X-Live-Password": TR.password()},
        body: JSON.stringify({question})});
      const b = await r.json().catch(() => ({error: `The server said ${r.status}.`}));
      return r.ok ? b : {error: b.error || `The server said ${r.status}.`};
    },

    // The Workspace tab. A turn runs on the server and saves its session; the page
    // reads it back. Locally the page polls; in live mode the ask streams it,
    // because the next request may reach a server copy that does not have it.
    // Sessions hold the asker's questions, so live mode needs the password to read them.
    async ask(session, question, onUpdate) {
      if (mode === "demo") throw new Error("This is the recorded site. Open the live app at /live to ask questions.");
      if (mode === "local") {
        const r = await fetch("/api/ask", {method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({session, question})});
        const b = await r.json().catch(() => ({}));
        if (!r.ok || b.error) throw new Error(b.error || `The server said ${r.status}.`);
        return b.session;
      }
      if (!TR.password()) throw new Error("Sign in with the live password at the top of the page first.");
      let id = session;
      await lines("/api/live/ask", {session, question}, s => {
        id = s.id || id; if (id) wsSeen[id] = s; if (onUpdate) onUpdate(s);
      });
      return id;
    },
    async sessions() {
      if (mode === "demo" || (mode === "live" && !TR.password())) return {sessions: []};
      return getJSON("/api/sessions", mode === "live");
    },
    async session(id) {
      try { return await getJSON(`/api/session/${encodeURIComponent(id)}`, mode === "live"); }
      catch (e) { if (e.status === 404 && wsSeen[id]) return wsSeen[id]; throw e; }
    },
    async verify(id) { return getJSON(`/api/session/${encodeURIComponent(id)}/verify`, mode === "live"); },
    cached(id) { return wsSeen[id] || null; },   // the last copy streamed to this browser, if any

    // The live password stays in this browser only.
    password() { return store.get(KEY_PW) || TR._pw || ""; },
    async signIn(pw) {
      const r = await fetch("/api/live/check", {method: "POST",
        headers: {"Content-Type": "application/json", "X-Live-Password": pw}, body: "{}"});
      const b = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(b.error || `The server said ${r.status}.`);
      TR._pw = pw; store.set(KEY_PW, pw);
    },
    signOut() { TR._pw = ""; store.del(KEY_PW); },
  };
})();
