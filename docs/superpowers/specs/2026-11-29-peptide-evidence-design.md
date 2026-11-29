# Peptide evidence: design

Approved 2026-11-29. For the AGI House / Sundai peptide hack, Track 1.

## Intent

Bring the trust router to peptides. A researcher picks a compound (BPC-157),
gets every paper behind it sorted into Act on it / Check first / Set aside, and
keeps asking questions about that compound in a side chat grounded in those
papers. The headline the demo has to earn: **"500 papers, 1 independent group
→ Check first."** It is the same lesson as the repo's same-family finding:
agreement only counts when the sources are independent.

## Goals

1. Fix the leak: referee 3 ("others find this question easy") reads the answer
   key. Off by default, re-score honestly, update README.
2. Evidence graph, done properly (the core).
3. Claim to source, safety record, prediction checks, each working end to end
   at a smaller depth, built in parallel.
4. Topic side chat in the existing app; `/brain` stays and shows the new steps.
5. Load the relevant K-Dense Scientific Agent Skills (MIT) into agent prompts.

## Non-goals

- Track 2 (blood panels). Dilutes the story.
- Forking K-Dense BYOK or changing stack. Stays Python stdlib server + one HTML page.
- Making agents smarter. The router sorts; it does not answer.

## Anti-goals

- Any signal that reads a gold answer (the referee-3 mistake again).
- Two extractors from the same model family counted as independent.
- Numbers in the demo that the gold set did not produce.

## Constraints

- No Anthropic key on this laptop yet. Everything must run on recorded fixtures
  and the local model; Claude calls switch on when `ANTHROPIC_API_KEY` is set.
- Local model: oMLX `qwen3.6-35b-a3b-4bit` at `127.0.0.1:8000/v1` (OpenAI API).
  Budget thinking tokens; read only `content`; validate output shape.
- Public APIs only: NCBI E-utilities, Europe PMC (search, fullTextXML,
  references), openFDA, FDA bulk substance lists. Be polite: ≤3 req/s to NCBI.
- Hackathon gold sets arrive on the day. Our own BPC-157 gold set stands in.
- Vercel deploy keeps working (`api/index.py`, `vercel.json` includeFiles).

## Approaches considered

- **Fork K-Dense BYOK for the UI.** Full research workspace, but a TypeScript
  stack, and our tiers become one feature among hundreds. Rejected.
- **Side chat added to `app.html` (picked).** Keeps the three-agent tiers in
  front, keeps `/brain`, no new stack.
- **Six sub-tracks shallow vs one deep.** Picked: evidence graph deep, the other
  three Track 1 pieces via parallel subagents, Track 2 skipped.

## Design

### Package layout

```
evidence/
  sources.py      PubMed + Europe PMC search, dedupe, abstracts, PMC full text
  extract.py      per-paper fields from two model families, field agreement
  groups.py       author/affiliation graph → independent groups
  graph.py        compound → papers → groups → tier (uses router.decide)
  llm.py          one client for Claude and local oMLX, budget + retries
  gold/           bpc157_gold.json (hand-checked), score_extract.py
claims/           claim → primary document (citation-chain walk)
safety/           FAERS + FDA lists + case reports, reported vs assumed
predict/          grader: similarity split, baseline, lift, shuffle null
skills/           vendored K-Dense SKILL.md files + LICENSE attribution
tests/            pytest per package, fixtures recorded, no network
```

### Evidence graph

Per paper record: pmid, doi, pmcid, title, year, journal, authors (ordered,
with affiliations), publication types, abstract, and extracted fields:
`population` (human | animal | in_vitro | review | other), `species`,
`study_type`, `n`, `dose`, `dose_unit`, `route`, `outcome`, plus per-field
`agree` (bool) between the two extractors and the quote each used.

Independent groups: build a graph where papers are nodes; connect two papers
if they share a last/corresponding author (normalized surname + first initial)
or share ≥2 authors, or share a normalized affiliation institution. Connected
components = groups. Report each group's lab label (most frequent last author
+ institution), paper count, human/animal split.

Compound tier via `router.decide` with these referees (none reads gold):
- independent groups: ≥3 → +1, 1 → −1
- human evidence: any human RCT/trial → +1, none → −1
- total human n: ≥100 → +1
- extractor agreement on key fields: ≥80% → +1, <50% → −1
Each paper also gets a tier (its own extraction agreement, population, n),
so the UI can sort papers.

### Gold set and scoring

`evidence/gold/bpc157_gold.json`: ~30 BPC-157 papers, fields hand-verified from
the abstracts (by a subagent, marked as such, spot-checked by me). Score per
field accuracy for each extractor, and accuracy on agreed vs disagreed fields
(the router claim: agreed fields are more accurate). Group count scored
against a hand-assigned lab label.

### Other Track 1 pieces

- **Claim to source:** claim text → search → for each hit, if it is a review
  (publication type or wording), walk Europe PMC references to find the
  primary paper that supports the claim; return primary doc + quote + chain.
- **Safety record:** openFDA drug/event search by substance name and synonyms,
  FDA 503A/503B bulk substance category lists, PubMed case reports
  (publication type "Case Reports"). Output: counts, each report linked,
  "reported" vs "commonly claimed" separated.
- **Prediction checks:** grader takes (sequence, measured value) data and a
  model's predictions; splits by sequence identity clusters; compares against
  a k-mer/composition baseline; reports metric, lift of the router's top tier,
  and a 2,000-shuffle null. Ships with a public hemolysis dataset if one is
  freely downloadable; otherwise a fixture and a loader stub for the day's data.

### UI

`app.html` gets a topic mode: compound picker → main area lists groups and
tiered papers; right side panel is a chat scoped to that compound. Chat
answers only from the compound's evidence graph, cites PMIDs, says when the
evidence does not cover the question. History saved per compound in
`data/topics/<slug>.json`. New endpoints: `POST /api/topic`, `GET
/api/topic/<slug>`, `POST /api/topic/<slug>/chat`. `/brain` gets nodes for
search → extract (×2) → group → tier.

### Skills

Vendor `literature-review`, `paper-lookup`, `database-lookup`,
`scientific-critical-thinking` SKILL.md into `skills/` with MIT notice; a
loader injects the relevant one into each agent's system prompt.

## Left to the builder

Exact prompt wording, thresholds beyond those above (tune on the dev half
only), CSS details, which hemolysis dataset.
