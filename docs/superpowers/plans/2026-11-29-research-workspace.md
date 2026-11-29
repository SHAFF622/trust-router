# Research Workspace Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Ask a question; watch the agent plan and run our tools as live step cards, with a notebook, a hash-chained run log and files beside it; get a tiered, cited answer.

**Architecture:** New `workspace/` package (env loader, session store + run log, tool registry, planner, agent loop) driven by app.py in a thread; the page polls a session JSON. Frontend is a new Workspace mode in app.html.

**Tech Stack:** Python stdlib server, existing evidence/claims/safety/predict packages, OpenAI SDK, vanilla JS.

**Spec:** `docs/superpowers/specs/2026-11-29-research-workspace-design.md` (the data shape there is the contract between Tasks 1–3 and Task 4).

## Global Constraints

- `.venv/bin/python`; tests offline (fake LLM, fake tools); `-W error`.
- Never log or echo key values. `.env.local` loader sets only `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `EVIDENCE_LOCAL_URL`, `EVIDENCE_LOCAL_MODEL`, `LIVE_PASSWORD`, and only if not already set in the environment.
- OpenAI models: planner and answer `gpt-4.1-mini` / `gpt-4.1`; paper reading uses evidence/llm.py's openai family.
- Do not edit root llm.py, pipeline.py, kosmos_adapter.py, recursive.py (another author).
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Planner returns prose / unknown tool / empty plan → fallback plan, `plan.source == "fallback"`, no crash.
2. A tool raises mid-run → its step `failed` with the error, later steps still run if they don't depend on it, answer says which step failed.
3. Run log edited by hand → `verify(log)` names the first broken seq.
4. Hosted request for fresh reading → step `skipped` with "needs the laptop app", nothing paid runs.
5. Two questions in one session → turns append; the log chain continues across turns.

---

### Task 1: Env loader + session store + run log — `workspace/env.py`, `workspace/store.py`, `workspace/runlog.py`
- `env.load(path=".env.local") -> list[str]` (names set; never values). Called from app.py and api/index.py at import.
- `store.new_session(title) -> dict`, `store.load(id)`, `store.save(session)` (atomic, lock, slug-safe ids, dir `data/sessions/` or `/tmp/trust-router-sessions` on Vercel), `store.list_sessions()`.
- `runlog.append(session, **entry) -> dict` computes seq/prev/hash; `runlog.verify(log) -> int | None` (first broken seq).
- Tests: env never overrides existing vars and returns names only; chain verifies; edited entry detected (Review Focus 3); chain continues across turns (RF 5).

### Task 2: Tool registry — `workspace/tools.py`
- `TOOLS: dict[name, Tool]`; `Tool(name, label, run(args, ctx) -> Result, hosted_ok: bool, needs_reading: bool)`. `ctx` gives `step(progress=…, summary=…)`, `note(text)`, `file(path)`, `llm`, `hosted: bool`.
- `evidence(compound)`: load `data/topics/<slug>.json` if present (cached=True), else `graph.build` with `on_step` → progress (laptop only; hosted → skipped). Result summary: papers, top-lab share, tier.
- `claim(text)`: `claims.trace.trace`. `safety(compound)`: `safety.record` (reuse topic's saved block when present). `predict(path)`: `predict.grade` via the CLI path; only files under `predict/data/` or uploads dir. `answer`: evidence/chat.answer over the topic graph, plus tier + votes.
- Tests with fakes: hosted + no saved graph → skipped (RF 4); cached graph marked cached; failure → Result.error.

### Task 3: Planner + agent loop — `workspace/agent.py`
- `plan(question, llm) -> {"tools": [...], "source"}` — JSON from the model with the tool menu + one-line descriptions; validate names/args; fallback rules: compound regex (reuse claims.find_compound) → evidence; claim-shaped sentence (compound + verb + outcome) → claim; safety/side effect/FDA/adverse → safety; always end with `answer`.
- `run_turn(session, question, llm, hosted) -> None` — appends a turn, plan step card, then each tool as a step (pending → running → done/failed/skipped), notebook entry per step (model's one-line reasoning; fallback: code-written "why" from the plan), run-log start/end/fail/skip/file entries, spend cap $1, saves the session after every state change.
- Tests: RF 1, RF 2, two turns (RF 5), hosted skip path, spend cap stops remaining steps with a skipped reason.

### Task 4: Workspace UI + endpoints + brain
- app.py: `POST /api/ask {session?, question}` → starts `run_turn` in a thread, returns session id; `GET /api/sessions`; `GET /api/session/<id>`; `GET /api/session/<id>/verify`. Same CSRF/body/size rules as the topic routes. api/index.py: hosted equivalents behind the password, hosted=True.
- app.html: "Workspace" mode (default tab): left sessions + New; center conversation with step cards (icon, label, state, ms, one-line summary, progress bar for reading, "cached" chip, expandable input/output preview), answer card with tier badge, votes, cited PubMed chips; right tabs Notebook / Run log (with "chain verified ✓ / broken at #n") / Files. Poll every 500 ms while a turn runs. Phone width stacks panels. Escape everything.
- brain.html: show the current session's steps as the node chain.
- Remove the old Peptide tab only after Workspace covers it (topic picker becomes a session started with "Open BPC-157").
- Playwright check: question "Is BPC-157 safe and does it work for tendons in people?" on the saved graph; screenshots.

### Task 5: README + live run with OpenAI
- With `OPENAI_API_KEY` from .env.local: one live question end to end; record spend and the step list in README "Workspace" section. Re-run `python -m evidence --retier` is NOT needed; if a two-family re-read of BPC-157 (openai + local) is cheap (<$0.50), do it, keep the old file as `bpc-157.onefamily.json`, and update README numbers from the new file honestly.
