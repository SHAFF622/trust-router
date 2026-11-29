"""
The safety record for a compound.

Three places, each answering a different question:
  - FAERS (through openFDA): has anyone reported harm to FDA, and what?
  - FDA's bulk drug substance lists: has FDA flagged the compound for compounding?
  - PubMed case reports: has a clinician written up a case?

Each is reported as found. Nothing here scores or weighs them. A compound with no
reports in any of them is "not found", which is not the same as "safe", and the
summary says so by listing it under not_found.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Iterable

from . import lists

CACHE_DIR = Path(__file__).resolve().parent.parent / "vendor" / "data_cache" / "safety"
OPENFDA = "https://api.fda.gov/drug/event.json"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
FAERS_LIMIT = 20
CASE_REPORT_LIMIT = 20
NCBI_GAP = 0.34  # at most 3 requests a second

# fetch(url) -> (http status, body text). Tests pass their own.
Fetch = Callable[[str], "tuple[int, str]"]

_last_ncbi = 0.0


def fetch_cached(url: str) -> tuple[int, str]:
    """GET a URL, keeping the answer on disk keyed by the URL's hash. A 404 is kept too."""
    path = CACHE_DIR / (hashlib.sha256(url.encode()).hexdigest() + ".json")
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        return saved["status"], saved["body"]
    except (OSError, ValueError, KeyError):
        pass
    global _last_ncbi
    if "ncbi.nlm.nih.gov" in url:
        time.sleep(max(0.0, NCBI_GAP - (time.monotonic() - _last_ncbi)))
        _last_ncbi = time.monotonic()
    req = urllib.request.Request(url, headers={"User-Agent": "trust-router"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            status, body = resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        status, body = e.code, e.read().decode("utf-8", "replace")
    if status < 500 and status != 429:  # do not keep a passing outage
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"status": status, "body": body}), encoding="utf-8")
    return status, body


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _names(compound: str, synonyms: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for name in (compound, *synonyms):
        name = (name or "").strip()
        if name and _norm(name) not in seen:
            seen.add(_norm(name))
            out.append(name)
    return out


def _faers(names: list[str], fetch: Fetch) -> dict:
    """Adverse event reports that name the compound. A 404 from openFDA means zero reports."""
    total = 0
    reports: dict[str, dict] = {}
    for name in names:
        query = urllib.parse.urlencode(
            {"search": f'patient.drug.medicinalproduct:"{name}"', "limit": FAERS_LIMIT})
        status, body = fetch(f"{OPENFDA}?{query}")
        if status == 404:
            continue
        if status != 200:
            raise RuntimeError(f"openFDA answered {status} for {name!r}")
        data = json.loads(body)
        total += int(data.get("meta", {}).get("results", {}).get("total", 0))
        for r in data.get("results", []):
            rid = str(r.get("safetyreportid", ""))
            if rid and rid not in reports:
                reports[rid] = {
                    "id": rid,
                    "date": r.get("receivedate", ""),
                    "reactions": [x["reactionmeddrapt"] for x in r.get("patient", {}).get("reaction", [])
                                  if x.get("reactionmeddrapt")],
                    "serious": r.get("serious") == "1",
                }
    return {"total": total, "reports": list(reports.values())}


def _fda_lists(names: list[str], rows: list[dict]) -> list[dict]:
    """List entries whose substance name contains the compound or one of its synonyms."""
    keys = [_norm(n) for n in names if len(_norm(n)) >= 4]
    found = []
    for row in rows:
        substance = _norm(row["substance"])
        if any(k in substance for k in keys):
            where = f' ({row["applies_to"]})' if row.get("applies_to") else ""
            note = f'{row["substance"]}{where}. {row.get("risk", "")}'.strip()
            if row.get("date_added"):
                note += f' Added {row["date_added"]}.'
            found.append({"list": "FDA bulk drug substances (compounding)",
                          "category": row["category"], "note": note})
    return found


def _case_reports(names: list[str], fetch: Fetch) -> list[dict]:
    """PubMed papers typed as case reports that mention the compound in title or abstract."""
    papers: dict[str, dict] = {}
    for name in names:
        term = f'"{name}"[tiab] AND "Case Reports"[pt]'
        params = {"db": "pubmed", "retmode": "json", "retmax": CASE_REPORT_LIMIT,
                  "tool": "trust-router", "term": term}
        status, body = fetch(f"{EUTILS}/esearch.fcgi?{urllib.parse.urlencode(params)}")
        if status != 200:
            raise RuntimeError(f"PubMed search answered {status} for {name!r}")
        ids = [i for i in json.loads(body).get("esearchresult", {}).get("idlist", []) if i not in papers]
        if not ids:
            continue
        params = {"db": "pubmed", "retmode": "json", "tool": "trust-router", "id": ",".join(ids)}
        status, body = fetch(f"{EUTILS}/esummary.fcgi?{urllib.parse.urlencode(params)}")
        if status != 200:
            raise RuntimeError(f"PubMed summary answered {status} for {name!r}")
        result = json.loads(body).get("result", {})
        for pmid in ids:
            item = result.get(pmid)
            if not item:
                continue
            year = re.match(r"\d{4}", item.get("pubdate", "") or "")
            papers[pmid] = {"pmid": pmid, "title": (item.get("title") or "").strip(),
                            "year": int(year.group()) if year else None,
                            "journal": item.get("source", ""), "pub_types": item.get("pubtype", [])}
    return list(papers.values())


def _top_reactions(reports: list[dict], n: int = 5) -> list[str]:
    counts: dict[str, int] = {}
    for r in reports:
        for reaction in set(r["reactions"]):
            counts[reaction] = counts.get(reaction, 0) + 1
    return [k for k, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


def record(compound: str, synonyms: Iterable[str] = (), fetch: Fetch | None = None,
           list_rows: list[dict] | None = None) -> dict:
    """What has been reported about this compound's harms, and where nothing was found."""
    fetch = fetch or fetch_cached
    names = _names(compound, synonyms)
    faers = _faers(names, fetch)
    fda = _fda_lists(names, lists.load() if list_rows is None else list_rows)
    cases = _case_reports(names, fetch)

    reported: list[str] = []
    not_found: list[str] = []
    if faers["total"]:
        top = _top_reactions(faers["reports"])
        line = f'FAERS: {faers["total"]} adverse event reports name it'
        reported.append(line + (f'; most often {", ".join(top)}' if top else ""))
    else:
        not_found.append("FAERS adverse event reports")
    for entry in fda:
        reported.append(f'FDA bulk list, category {entry["category"]}: {entry["note"]}')
    if not fda:
        not_found.append("FDA bulk drug substance lists")
    if cases:
        reported.append(f"PubMed: {len(cases)} case reports")
    else:
        not_found.append("PubMed case reports")
    return {"faers": faers, "fda_lists": fda, "case_reports": cases,
            "summary": {"reported": reported, "not_found": not_found}}
