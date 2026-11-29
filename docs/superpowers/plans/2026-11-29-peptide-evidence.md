# Peptide Evidence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Take a peptide name and return its papers grouped into independent labs and tiered by the trust router, plus claim-to-source, safety record and prediction-check tools, and a topic side chat in the app.

**Architecture:** New Python packages beside the existing scripts (`evidence/`, `claims/`, `safety/`, `predict/`), stdlib HTTP + `httpx`, model calls through one client that speaks to Claude (Anthropic SDK) or local oMLX (OpenAI-compatible). Tiers come from `router.decide`. The UI stays one HTML page served by `app.py`.

**Tech Stack:** Python 3 (`.venv`), httpx, anthropic, openai SDK (for oMLX), pytest; vanilla JS in `app.html`.

**Spec:** `docs/superpowers/specs/2026-11-29-peptide-evidence-design.md`

## Global Constraints

- Run everything with `.venv/bin/python`. Add `pytest` to the venv (`.venv/bin/python -m pip install pytest`); do not add it to `requirements.txt` (Vercel).
- Tests never touch the network: recorded JSON fixtures under `tests/fixtures/<package>/`. Live calls only in CLIs.
- No signal may read a gold answer. Gold files are opened only by `*/score*.py`.
- Local model: base URL `http://127.0.0.1:8000/v1`, model `qwen3.6-35b-a3b-4bit`, `max_tokens` ≥ answer budget + 6000, read only `message.content`, validate JSON shape, retry once on bad shape.
- Claude models: `claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-opus-5-5`. Used only when `ANTHROPIC_API_KEY` is set.
- NCBI: ≤3 requests/second, `tool=trust-router` param, no email param. Europe PMC REST base `https://www.ebi.ac.uk/europepmc/webservices/rest`.
- Cache every HTTP response on disk under `vendor/data_cache/<package>/` (already gitignored), keyed by URL hash.
- Plain-language comments and user-facing copy, matching the existing files' voice.
- Commit after each task with the attribution line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A compound with zero search hits (e.g. typo "BPC-517") → empty graph, tier SET_ASIDE with a "no papers found" vote, no crash. Test in Task 5.
2. Local model returns prose or truncated JSON → extractor records fields as `None` with `agree=False`, never raises. Test in Task 3.
3. Authors missing affiliations or given as collective names ("BPC Study Group") → grouping still works; collective names never merge unrelated papers. Test in Task 4.
4. Chat question the evidence does not cover → answer says so and cites nothing. Test in Task 9.
5. Second run on the same compound → served from cache, no new HTTP calls. Test in Task 2.

---

### Task 0: Fix the referee-3 leak

**Files:** Modify `router.py` (referees, main), `README.md` (results table); Test: `tests/test_router.py`

**Interfaces:** Produces `referees(q, difficulty, use_difficulty: bool = False)`; `decide(votes) -> (tier, trust)` unchanged and reused by Task 5.

- [ ] Test `test_difficulty_off_by_default`: `referees(q, {qid: 0.9})` contains no vote named "Others find this question easy"; with `use_difficulty=True` it does.
- [ ] Run, see it fail. Implement; add `--with-difficulty` CLI flag; record the flag in the results JSON as `"used_difficulty"`.
- [ ] Run `python router.py` and `python router.py --with-difficulty`; put both rows in the README table, honest one first. Commit.

### Task 1: Model client — `evidence/llm.py`

**Files:** Create `evidence/__init__.py`, `evidence/llm.py`; Test `tests/evidence/test_llm.py`

**Interfaces:** Produces
- `class LLM: __init__(self, cap: float = 2.0)`; `ask(self, family: str, prompt: str, max_tokens: int = 900, system: str = "") -> str` where `family in {"claude", "local"}`; `ask_json(self, family, prompt, schema_keys: list[str], ...) -> dict | None` (one retry on bad shape, `None` after); attributes `spend: float`, `calls: int`.
- `available_families() -> list[str]` (`"local"` if oMLX answers `/v1/models`, `"claude"` if key set).

- [ ] Tests with a fake transport: `ask_json` returns dict when content is valid JSON inside ```json fences; returns `None` after two bad replies; strips `reasoning_content`; spend counted with PRICES copied from `app.py`; local calls cost 0.
- [ ] Implement (Anthropic SDK for claude, `openai.OpenAI(base_url=..., api_key="local")` for local; 3 tries, 2s/4s backoff like `app.Client`). Pass. Commit.

### Task 2: Paper sources — `evidence/sources.py`

**Files:** Create `evidence/sources.py`, `evidence/cache.py`; Test `tests/evidence/test_sources.py`, fixtures `tests/fixtures/evidence/`

**Interfaces:** Produces
- `Paper` = dict with keys `pmid, doi, pmcid, title, year, journal, abstract, pub_types: list[str], authors: list[{"name": str, "last": str, "initials": str, "affiliation": str}]`.
- `search(compound: str, synonyms: list[str] = (), limit: int = 500) -> list[Paper]` — PubMed esearch + efetch (XML) and Europe PMC search, merged, deduped by pmid then doi.
- `references(pmid: str) -> list[Paper]` (Europe PMC `/MED/{pmid}/references`).
- `full_text(pmcid: str) -> str` (reuse `vendor/quorum/literature.full_text`).
- `cache.get(url, params) -> bytes` (disk cache, rate limit per host).

- [ ] Record fixtures once from live calls for "BPC-157" (efetch XML of ~20 papers, EPMC JSON). Tests: parsing gives authors with affiliations; dedupe merges a PMID seen in both sources; zero-hit query returns `[]`; second call with same URL makes no transport call (Review Focus 5).
- [ ] Implement. Pass. Commit.

### Task 3: Two-family extraction — `evidence/extract.py`

**Files:** Create `evidence/extract.py`; Test `tests/evidence/test_extract.py`

**Interfaces:** Consumes `LLM.ask_json`, `Paper`. Produces
- `FIELDS = ["population", "species", "study_type", "n", "dose", "dose_unit", "route", "outcome"]`; `population ∈ {"human","animal","in_vitro","review","other"}`.
- `extract_one(llm, paper, family) -> dict` (field → value or None, plus `"_quotes": {field: str}`).
- `extract(llm, paper, families: list[str]) -> dict` → `{"fields": {f: value}, "by_family": {fam: {...}}, "agree": {f: bool}}`; value is the first family's when they agree, else `None`-safe first family's with `agree=False`. Numeric `n` agrees within ±10%; strings compare case/space-normalized; `dose` compares after unit normalization to mg/kg or µg/kg where possible.
- Prompt loads `skills/scientific-critical-thinking` excerpt via Task 8's `skills.load(name)` if present, else none.

- [ ] Tests with fake LLM: agreement rules above; prose reply → all fields None, agree False (Review Focus 2); review paper (pub_types contains "Review") → population "review" without calling the model.
- [ ] Implement. Pass. Commit.

### Task 4: Independent groups — `evidence/groups.py`

**Files:** Create `evidence/groups.py`; Test `tests/evidence/test_groups.py`

**Interfaces:** Produces `group(papers: list[Paper]) -> list[{"id": int, "label": str, "pmids": list[str], "institution": str}]`.

Rule (spec): edge if same last author (surname + first initial, accents stripped), or ≥2 shared authors, or same normalized institution (lowercase, drop dept/street/zip, keep the first token containing "univ"/"institute"/"hospital"/"college"). Collective names (no initials, or containing "group"/"consortium"/"investigators") are ignored. Connected components = groups (union-find).

- [ ] Tests: three Sikiric-led papers + one unrelated → 2 groups; "BPC Study Group" on two unrelated papers does not merge them (Review Focus 3); missing affiliation still groups by author.
- [ ] Implement. Pass. Commit.

### Task 5: Compound graph and tier — `evidence/graph.py`

**Files:** Create `evidence/graph.py`, `evidence/__main__.py` (CLI); Test `tests/evidence/test_graph.py`

**Interfaces:** Consumes Tasks 1–4, `router.decide`. Produces
- `build(compound: str, synonyms=(), families=None, limit=200, llm=None, on_step=None) -> dict` → `{"compound", "papers": [Paper + "extract" + "tier" + "trust"], "groups", "votes", "tier", "trust", "stats": {"papers", "groups", "human_papers", "animal_papers", "human_n", "agreement"}}`. `on_step(key, label, state)` drives `/brain`.
- Compound referees exactly as in the spec (groups ≥3 → +1, ==1 → −1; any human trial → +1 else −1; human n ≥100 → +1; agreement ≥0.8 → +1, <0.5 → −1), plus "No papers found" −2 when empty.
- CLI: `python -m evidence "BPC-157" --limit 60 --out data/topics/bpc-157.json`.

- [ ] Tests with fixture papers + fake LLM: Zagreb-only fixture → groups==1, tier CHECK or SET_ASIDE, a vote named "One independent group"; empty search → SET_ASIDE (Review Focus 1).
- [ ] Implement. Pass. Run the CLI live on BPC-157 with `--limit 60` using local family (+claude if key). Commit the output JSON.

### Task 6: Gold set and extraction score — `evidence/gold/`

**Files:** Create `evidence/gold/bpc157_gold.json`, `evidence/gold/score_extract.py`; Test `tests/evidence/test_score_extract.py`

**Interfaces:** Gold = `[{"pmid", "population", "species", "n", "dose", "dose_unit", "route", "lab"}]`, ~30 papers, hand-verified from abstracts, `"verified_by": "subagent, spot-checked"`. `score(graph_json, gold) -> {"per_field": {f: acc}, "agreed_acc", "disagreed_acc", "group_purity"}`.

- [ ] Test with a tiny synthetic gold/graph pair: accuracies computed as expected; agreed vs disagreed split.
- [ ] Build gold from the Task 5 papers' abstracts. Implement scorer. Run on Task 5 output; record numbers in `results_evidence.json`. Commit.

### Task 7: Claim to source — `claims/`

**Files:** Create `claims/__init__.py`, `claims/trace.py`, `claims/__main__.py`; Test `tests/claims/test_trace.py`

**Interfaces:** Consumes `sources.search`, `sources.references`, `LLM`. Produces `trace(claim: str, llm, max_depth: int = 2) -> {"claim", "primary": Paper | None, "quote": str, "chain": [pmid], "verdict": "SUPPORTED"|"UNSUPPORTED"|"UNCLEAR", "is_review_only": bool}`. A paper is a review if pub_types has "Review"/"Systematic Review"/"Meta-Analysis". Walk: search → top hits → if review, rank its references by term overlap, check top 5 with `ask_json` → stop at first primary that SUPPORTS.

- [ ] Tests with fixtures + fake LLM: claim found only in a review → follows to primary at depth 1; nothing supports → primary None, verdict UNSUPPORTED.
- [ ] Implement + CLI `python -m claims "BPC-157 heals tendons in humans"`. Commit.

### Task 8: Safety record + skills — `safety/`, `skills/`

**Files:** Create `safety/__init__.py`, `safety/record.py`, `safety/__main__.py`, `skills/__init__.py`, `skills/<name>/SKILL.md` ×4, `skills/LICENSE-kdense.md`; Tests `tests/safety/test_record.py`, `tests/test_skills.py`

**Interfaces:** Produces
- `record(compound, synonyms=()) -> {"faers": {"total": int, "reports": [{"id","date","reactions": list[str],"serious": bool}]}, "fda_lists": [{"list","category","note"}], "case_reports": [Paper], "summary": {"reported": list[str], "not_found": list[str]}}`. openFDA `https://api.fda.gov/drug/event.json?search=patient.drug.medicinalproduct:"<name>"`; 404 means zero, not error. FDA bulk lists: download the published 503A/503B category tables once into `safety/data/` (record source URL + date); if the download fails, ship what was fetched and say so.
- `skills.load(name: str, max_chars: int = 4000) -> str` (empty string if missing).

- [ ] Tests: openFDA 404 fixture → total 0; fixture with reports → reactions parsed; compound present in category-2 fixture list is reported. `skills.load("nope") == ""`.
- [ ] Vendor the four SKILL.md files from github.com/K-Dense-AI/scientific-agent-skills (`gh api`), MIT notice + commit SHA. Implement. Commit.

### Task 9: Prediction-check grader — `predict/`

**Files:** Create `predict/__init__.py`, `predict/grade.py`, `predict/split.py`, `predict/baseline.py`, `predict/__main__.py`; Test `tests/predict/test_grade.py`

**Interfaces:** Produces
- `split.by_identity(seqs: list[str], threshold: float = 0.4, test_frac: float = 0.2, seed: int = 0) -> (train_idx, test_idx)` — greedy clustering on k-mer (k=3) Jaccard as identity proxy; whole clusters go to one side.
- `baseline.fit_predict(train_seqs, train_y, test_seqs) -> list[float]` — amino-acid composition + length, ridge (numpy, closed form) or logistic for binary.
- `grade(y_true, y_pred, trust=None, task="binary"|"regression") -> {"metric": AUROC or Spearman, "baseline_metric", "beats_baseline": bool, "top_tier_lift", "shuffle_p"}` (2,000 shuffles, seed 0).
- Data: try a public peptide hemolysis set (e.g. HemoPI) into `predict/data/`; if none downloads cleanly, a 200-row synthetic fixture and a `load_csv(path, seq_col, y_col)` for the day.

- [ ] Tests: no test sequence shares a cluster with train; perfect predictions → AUROC 1.0, beats baseline; random trust → shuffle_p > 0.05.
- [ ] Implement. Commit.

### Task 10: Topic side chat + brain view

**Files:** Modify `app.py` (Handler routes), `app.html`, `brain.html`, `vercel.json` (includeFiles add `evidence/**,claims/**,safety/**,skills/**,router.py`); Create `evidence/chat.py`; Test `tests/evidence/test_chat.py`

**Interfaces:** Consumes `graph.build`, `LLM`. Produces
- `chat.answer(graph: dict, history: list[{"role","content"}], question: str, llm) -> {"answer": str, "cited": list[pmid]}`. Context = groups + papers' extracted fields + abstracts (top 12 by term overlap). Prompt requires `[PMID:n]` citations; citations not in the graph are stripped; if nothing relevant, answer contains "The papers in this topic don't cover that" and `cited == []` (Review Focus 4).
- Endpoints: `POST /api/topic {compound}` starts `graph.build` in a thread (state in `STATE["topic"]`); `GET /api/topic/<slug>` returns saved JSON; `POST /api/topic/<slug>/chat {question}` → chat.answer, history appended to `data/topics/<slug>.json`.
- UI: a "Peptide" tab beside the existing question box. Main: compound tier badge + votes, groups list (label, papers, human/animal), papers table sortable by tier. Right panel (360px, collapses under main below 900px): chat thread + input, citations link to PubMed. `/brain` shows nodes search → extract (claude) / extract (local) → group → tier fed by `on_step`.

- [ ] Tests for `chat.answer` with fake LLM: invented PMID stripped; uncovered question path.
- [ ] Implement endpoints and UI; run `python app.py` (local family works without key — guard the startup key check to allow local-only), drive it with Playwright: pick BPC-157 from saved JSON, ask two chat questions, screenshot. Commit.

### Task 11: Docs and final check

- [ ] README: new "Peptides" section — what each package does, CLI lines, the honest evidence numbers from `results_evidence.json`, limits. Run full `pytest -q`. Commit.
