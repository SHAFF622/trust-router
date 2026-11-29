# Research workspace: design

Approved 2026-11-29. Replaces the Peptide tab. "Ask the panel" and `/brain` stay.

## Intent

A researcher types a question in plain words ("Is BPC-157 safe and does it work
for tendons in people?"). An agent plans which of our tools to run, and every
tool call appears live as a step card. Beside the conversation: a notebook of
the agent's reasoning and a run log recorded by code (tool, inputs, timings,
outputs, files written), hash-chained so later edits show. The answer comes
last, tiered by the router, citing papers. Like K-Dense BYOK's Kady, but the
agent calls our fixed, tested tools instead of writing code.

## Goals

1. Workspace page: sessions list, conversation with live step cards, right
   panel with Notebook / Run log / Files tabs.
2. Agent loop with a fixed tool menu: `evidence` (search + read + group + tier,
   reusing a saved graph when present), `claim` (trace a claim), `safety`,
   `predict` (grade a predictions CSV), `chat` (answer from a topic graph).
3. Planner: model returns a JSON plan from the menu; plain-code fallback when
   the plan is malformed or names an unknown tool.
4. Run log: append-only, each entry `hash = sha256(prev_hash + canonical json)`,
   written by code only; a verify function reports the first broken link.
5. OpenAI key support end to end: `.env.local` loaded at startup (keys only,
   never logged); OpenAI is a reading family, so OpenAI + local granite gives
   two families and a real agreement signal.
6. `/brain` shows the session's steps.

## Non-goals

Code execution / sandbox. Arbitrary file analysis. Multi-user accounts.

## Anti-goals

- The model writes the run log or the tier. (Code does both.)
- A step shown as done that did not run, or a cached result shown as fresh.
- The hosted site starting paid paper reading.

## Constraints

- Stdlib server and one HTML page, as now. Live updates by polling (500 ms).
- Hosted (VERCEL set): only `chat` on saved topics, `claim`, `safety`, and
  `evidence` that loads a saved graph; behind the existing password. A question
  that needs fresh reading gets a step card "needs the laptop app" (skipped).
- Spend cap per question ($1 default), shown in the run log.
- Never overstate (all invariants from the peptide-evidence design hold).

## Approaches

Picked: fixed tools + planner (user chose "plan and call our fixed tools").
Rejected: code-writing agent with sandbox (cost, safety, days of work).

## Data shape (shared contract)

Session file `data/sessions/<id>.json` (gitignored; /tmp on Vercel):

```
{id, title, created,
 turns: [{question, asked,
          plan: {tools: [{tool, args, why}], source: "model"|"fallback"},
          steps: [{id, tool, label, state: pending|running|done|failed|skipped,
                   started, ms, summary, input, output_preview, files: [path],
                   progress: {done, total} | null, cached: bool, error}],
          notebook: [{step_id, text}],
          answer: {text, cited: [pmid], tier, trust, votes, model} | null,
          spend}],
 log: [{seq, time, session, turn, step_id, event: start|end|fail|skip|file,
        tool, args, result, files, ms, prev, hash}]}
```
