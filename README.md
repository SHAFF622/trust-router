# Trust router for AI scientists

AI agents doing science are right somewhere between a third and two thirds of
the time, and they sound equally sure either way. A scientist handed 300
answers with no way to sort them cannot use any of them, because checking one
costs about as much as doing the work.

This does not try to make the agents smarter. It sorts their answers into
three tiers, using signals about *how* each answer was produced and never the
answer itself:

- **Act on it** — the signals agree; worth the bench time
- **Check first** — something is off; look before committing
- **Set aside** — the model is out of its depth here

## The measured result

On [BixBench](https://arxiv.org/abs/2503.00096) (FutureHouse), 296
bioinformatics questions:

| Tier | Coverage | Accuracy |
| --- | --- | --- |
| Act on it | 9% | **59.3%** |
| Check first | 50% | 34.0% |
| Set aside | 41% | 23.8% |
| **Agent alone** | 100% | **32.1%** |

1.8x lift on the top tier. Random sorting did as well 0.3% of the time in
2,000 shuffles. The most-trusted 5% runs at 60%. The top tier is 27 answers,
so read 59% as "somewhere around 40–75%".

**An earlier version of this table said 2.2x (69.6%).** That run included a
signal, "others find this question easy", built from other runs' right
answers. It left out the run being judged, but it still came from the answer
key, and it cannot exist for a new question. It is now off by default
(`python router.py --with-difficulty` reproduces the old number into
`results_with_difficulty.json`). The 1.8x above uses only signals that would
exist for a question nobody has answered yet.

## The finding that cost us a result

A second run used four agents that were all Claude Sonnet. The router scored
1.1x, and "check first" came out *more* accurate than "act on it" — no signal
at all. Random sorting matched it 58% of the time.

The working version's agreement signal came from GPT-4o versus Claude, two
different model families. Same model in three roles makes the same mistakes,
so agreement means nothing.

**Independence between agents matters more than the number of agents.** The
live app now runs its three agents on Sonnet, Haiku and Opus for that reason.

## What is here

| File | What it does |
| --- | --- |
| `app.py`, `app.html` | Ask a question, watch three agents work, get sorted findings. Reuses Quorum's literature code for real papers and PDFs |
| `serve.py` | Live view of the architecture during a benchmark run |
| `router.py` | The router scored on BixBench's shipped results. Free, no API calls |
| `pipeline.py` | Four agents answering the benchmark live, with a hard dollar cap |
| `score.py` | Opens the golden answers and scores a run. The only place answers are read |
| `golden.py` | Builds the held-out dataset: options re-shuffled, ids hashed, no answer columns in the agents' copy |
| `kosmos_adapter.py` | Routes open-source Kosmos hypotheses into tiers |
| `fetch_benchmark.py` | Pulls the OpenFE protein-ligand benchmark into one clean table |
| `run_boltz.py` | Runs Boltz-2 and records every signal a referee could use |
| `baseline_fingerprint.py` | The cheap laptop baseline a structure model has to beat |
| `BENCHMARK_PROMPT.md` | The per-case scoring task, word for word, for every system tested |
| `OPEN_PROBLEM_PROMPT.md` | The open task, to compare how different systems approach it |

## Running it

Every script takes either key. With only `OPENAI_API_KEY` set it uses gpt-4.1 /
gpt-4.1-mini / gpt-4o; with `ANTHROPIC_API_KEY` set (even alongside the OpenAI
key) it uses Claude Sonnet / Haiku / Opus. The choice lives in `llm.py`.

```bash
# The live app: ask a question, get sorted findings
OPENAI_API_KEY=sk-... python3 app.py      # http://localhost:8800

# The free result, no API calls
python3 router.py

# A live benchmark run, hard-capped
OPENAI_API_KEY=sk-... python3 pipeline.py --split dev --limit 40 --budget 8
python3 score.py
```

`app.py` imports `literature.py` from [Quorum](https://github.com/SHAFF622/quorum)
for Europe PMC search, PubMed Central full text and PDF reading. Without it the
app still runs; it just has no papers.

## Peptides

The same idea, pointed at peptides sold online as research chemicals. Built for
the AGI House / Sundai peptide hack, Track 1.

Pick a compound. Every paper about it is found, grouped by the lab that wrote
it, read by a model, and given a tier by the same plain-code rule
(`router.decide`). A side chat answers questions about that compound using only
those papers, and cites them.

**BPC-157, measured** (`data/topics/bpc-157.json`):

- 322 papers found (242 in PubMed). **55% of them come from one lab**
  (Sikirić, Zagreb).
- **0 controlled trials in people.** Two uncontrolled pilots are listed. 12
  people in total across trials and case reports.
- 17 separate labs published original data in the 60 papers read (counted
  from authors, affiliations and PubMed's publication types, not from a model).
- Tier: **Check first** (trust 0.5). Votes: +1 independent labs, −1 no
  controlled human trial, 0 people studied, 0 reader agreement (one model
  family only).
- FDA: 24 adverse-event reports name it. On the compounding list it was
  nominated, then withdrawn by the nominator (formerly category 2). One case
  report.

**Reading accuracy** against a 30-paper hand-filled gold set
(`evidence/gold/`): 78% on fields a model had to read, against 43% for leaving
every field blank. Lab grouping: pairwise F1 0.99.

| Package | What it does | Run |
| --- | --- | --- |
| `evidence/` | Compound → papers → lab groups → tier; side-chat answers | `python -m evidence "BPC-157" --limit 60` |
| `claims/` | Claim as written on a vendor page → the primary paper, or "nothing supports it" | `python -m claims "BPC-157 heals tendons in humans"` |
| `safety/` | FDA adverse-event reports, FDA compounding lists, PubMed case reports | `python -m safety "BPC-157"` |
| `predict/` | Grades a model's predictions of a measured property on unseen sequences | `python -m predict --data predict/data/hemopi2.csv ...` |
| `skills/` | Four K-Dense Scientific Agent Skills (MIT); `scientific-critical-thinking` is loaded into the paper-reading prompt | |

`claims` keeps "true in rats" apart from "true in people":

- "BPC-157 accelerates tendon healing in rats" comes back **Supported**
  (PMID 14554208, rat Achilles tendon).
- "BPC-157 heals tendons in humans" comes back **Unclear**. No study in people
  backs it.

`predict` splits by sequence similarity, so no test peptide has a near-copy in
training. It compares the model against a cheap composition baseline and
reports lift with the 2,000-shuffle null. Data: HemoPI-2 hemolysis (1,014
peptides).

The app opens without an API key in peptide-only mode if a local model is
running. Set `EVIDENCE_LOCAL_URL` / `EVIDENCE_LOCAL_MODEL` for an
OpenAI-compatible local server.

**A rule we follow:** a model's reading can lower trust but never raise it on
its own word. The lab count, the one vote that can earn +1 without a model,
comes from author and affiliation metadata, and "original data" from PubMed's
publication types (not a review, letter, editorial or comment, not retracted).
Every field a model reads (people studied, trials, sample size), for the
compound and for each paper, earns +1 only when two model families (any two of
Claude, OpenAI and a local model) read it the same way; one family's reading
votes 0 at most.

## Honest limits

- The top tier on the working run holds 27 answers, so its true accuracy is
  roughly 40–75%.
- Peptides: the BPC-157 run used one local model family (granite3.1-dense:8b),
  so reader agreement is untested. The gold set was filled from abstracts by an
  agent and has not been checked by a person. The model reads the 60 newest
  papers; the other 262 are grouped by author but not read. "Original data"
  trusts PubMed's publication types, so a lab whose only paper is mistyped (a
  website survey filed as a journal article) still counts as a lab.
- Those are zero-shot baselines, not full agentic runs. The agentic benchmark
  needs Docker and hours.
- Applied to Kosmos hypotheses the router sorts but cannot be scored, because
  nobody knows which fresh hypotheses are true. Every accuracy figure here
  comes from BixBench, where the answers exist.
- Nobody on this project is a biologist. We can tell a wrong answer from a
  right one because the benchmark says so; we cannot tell a catastrophically
  wrong answer from a trivially wrong one.

## Credits

Benchmarks: [BixBench](https://arxiv.org/abs/2503.00096),
[OpenFE protein-ligand benchmark](https://github.com/OpenFreeEnergy/protein-ligand-benchmark).
Architecture borrowed from [Kosmos](https://arxiv.org/abs/2511.02824) and its
[open-source implementation](https://github.com/jimmc414/Kosmos).
