"""
The safety record for a compound.

Three places, each answering a different question:
  - FAERS (through openFDA): has anyone reported harm to FDA, and what?
  - FDA's bulk drug substance lists: has FDA flagged the compound for compounding?
  - PubMed case reports: has a clinician written up a case?

Each is reported as found. Nothing here scores or weighs them. FDA list entries are
regulatory risk assessments, not harm reports, so they are filed under "flagged", never
under "reported". A compound with no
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

from evidence import cache as http_cache  # its per-host limiter, shared with the evidence graph's NCBI calls

from . import lists

CACHE_DIR = Path(__file__).resolve().parent.parent / "vendor" / "data_cache" / "safety"
OPENFDA = "https://api.fda.gov/drug/event.json"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
FAERS_LIMIT = 20
CASE_REPORT_LIMIT = 20
CACHE_TTL = 7 * 24 * 3600  # seconds

# fetch(url) -> (http status, body text). Tests pass their own.
Fetch = Callable[[str], "tuple[int, str]"]


def fetch_cached(url: str) -> tuple[int, str]:
    """GET a URL, keeping the answer on disk for CACHE_TTL. Only 200s and 404s are kept."""
    path = CACHE_DIR / (hashlib.sha256(url.encode()).hexdigest() + ".json")
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if time.time() - saved["saved_at"] < CACHE_TTL:
            return saved["status"], saved["body"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    host = urllib.parse.urlparse(url).netloc
    if host.endswith("ncbi.nlm.nih.gov"):  # NCBI allows ~3 a second across everything this process sends
        http_cache.wait_turn(host)
    req = urllib.request.Request(url, headers={"User-Agent": "trust-router"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            status, body = resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        status, body = e.code, e.read().decode("utf-8", "replace")
    if status < 400 or status == 404:  # a 400, 403 or 429 may be our request or a passing limit; do not keep it
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"status": status, "body": body, "saved_at": time.time()}),
                        encoding="utf-8")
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


def _openfda(search: str, fetch: Fetch, extra: dict | None = None) -> dict | None:
    """One openFDA query. None means 404, which openFDA uses for zero matches."""
    params = "&".join(f"{k}={v}" for k, v in {"search": search, **(extra or {})}.items())
    status, body = fetch(f"{OPENFDA}?{params}")
    if status == 404:
        return None
    if status != 200:
        raise RuntimeError(f"openFDA answered {status} for {search!r}")
    return json.loads(body)


def _faers(names: list[str], fetch: Fetch) -> dict:
    """
    Adverse event reports that name the compound under any of its names.

    One query ORs every name, so openFDA counts a report once however many of the names
    it carries. The top reactions come from openFDA's count endpoint over every matching
    report; "reports" is only a sample of up to FAERS_LIMIT for listing examples.
    """
    drug = "+OR+".join(f'"{urllib.parse.quote_plus(n)}"' for n in names)
    search = f"patient.drug.medicinalproduct:({drug})"
    data = _openfda(search, fetch, {"limit": FAERS_LIMIT})
    if data is None:
        return {"total": 0, "top_reactions": [], "reports": []}
    total = int(data.get("meta", {}).get("results", {}).get("total", 0))
    # Do not add "+AND+patient.drug.drugcharacterization:1" to narrow to suspect-drug reports:
    # openFDA does not tie array fields together, so it matches reports where ANY drug is suspect.
    counted = _openfda(search, fetch, {"count": "patient.reaction.reactionmeddrapt.exact"})
    top = [{"reaction": x["term"], "count": int(x["count"])} for x in (counted or {}).get("results", [])]
    reports = []
    for r in data.get("results", []):
        rid = str(r.get("safetyreportid", ""))
        if rid:
            reports.append({
                "id": rid,
                "date": r.get("receivedate", ""),
                "reactions": [x["reactionmeddrapt"] for x in r.get("patient", {}).get("reaction", [])
                              if x.get("reactionmeddrapt")],
                "serious": r.get("serious") == "1",
            })
    return {"total": total, "top_reactions": top, "reports": reports}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _fda_lists(names: list[str], rows: list[dict]) -> list[dict]:
    """List entries whose substance name contains a whole name of the compound or of a synonym."""
    keys = [t for t in (_tokens(n) for n in names) if len("".join(t)) >= 3]
    found = []
    for row in rows:
        substance = _tokens(row["substance"])
        if any(_contains(substance, k) for k in keys):
            where = f' ({row["applies_to"]})' if row.get("applies_to") else ""
            note = f'{row["substance"]}{where}. {row.get("risk", "")}'.strip()
            if row.get("date_added"):
                note += f' Added {row["date_added"]}.'
            found.append({"list": "FDA bulk drug substances (compounding)",
                          "category": row["category"], "note": note})
    return found


def _contains(tokens: list[str], key: list[str]) -> bool:
    """True if key appears in tokens as a run of whole tokens."""
    return any(tokens[i:i + len(key)] == key for i in range(len(tokens) - len(key) + 1))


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
        found = json.loads(body)
        if "error" in found or "esearchresult" not in found:  # NCBI can answer 200 with an error
            raise RuntimeError(f"PubMed search failed for {name!r}: {found.get('error', 'no esearchresult')}")
        if "ERROR" in found["esearchresult"]:
            raise RuntimeError(f"PubMed search failed for {name!r}: {found['esearchresult']['ERROR']}")
        ids = [i for i in found["esearchresult"].get("idlist", []) if i not in papers]
        if not ids:
            continue
        params = {"db": "pubmed", "retmode": "json", "tool": "trust-router", "id": ",".join(ids)}
        status, body = fetch(f"{EUTILS}/esummary.fcgi?{urllib.parse.urlencode(params)}")
        if status != 200:
            raise RuntimeError(f"PubMed summary answered {status} for {name!r}")
        summary = json.loads(body)
        if "error" in summary or "result" not in summary:  # 200 with an error, as esearch can: never "not found"
            raise RuntimeError(f"PubMed summary failed for {name!r}: {summary.get('error', 'no result')}")
        result = summary["result"]
        for pmid in ids:
            item = result.get(pmid)
            if not item:
                continue
            year = re.match(r"\d{4}", item.get("pubdate", "") or "")
            papers[pmid] = {"pmid": pmid, "title": (item.get("title") or "").strip(),
                            "year": int(year.group()) if year else None,
                            "journal": item.get("source", ""), "pub_types": item.get("pubtype", [])}
    return list(papers.values())


def record(compound: str, synonyms: Iterable[str] = (), fetch: Fetch | None = None,
           list_rows: list[dict] | None = None) -> dict:
    """What has been reported about this compound's harms, and where nothing was found."""
    fetch = fetch or fetch_cached
    names = _names(compound, synonyms)
    faers = _faers(names, fetch)
    fda = _fda_lists(names, lists.load() if list_rows is None else list_rows)
    cases = _case_reports(names, fetch)
    return {"faers": faers, "fda_lists": fda, "case_reports": cases, "summary": summarize(faers, fda, cases)}


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def summarize(faers: dict, fda: list[dict], cases: list[dict]) -> dict:
    """The record in words: what was reported, what FDA flagged, and where nothing was found."""
    reported: list[str] = []
    flagged: list[str] = []
    not_found: list[str] = []
    if faers["total"]:
        reactions = faers["top_reactions"]
        line = "FAERS: " + _count(faers["total"], "adverse event report names it", "adverse event reports name it")
        top = ", ".join(x["reaction"] for x in reactions[:5])
        if len(reactions) > 5 and reactions[5]["count"] == reactions[4]["count"]:
            # The fifth place is shared, so the five shown are not "the" five most often reported.
            line += f'; most often reported (ties at {reactions[4]["count"]}): {top}'
        elif top:
            line += f"; most often {top}"
        reported.append(line)
    else:
        not_found.append("FAERS adverse event reports")
    for entry in fda:
        if entry["category"].startswith("2 (withdrawn"):
            head = "FDA compounding list: nominated, then withdrawn by the nominator (formerly category 2)"
        else:
            head = f'FDA compounding list, category {entry["category"]}'
        flagged.append(f'{head}: {entry["note"]}')
    if not fda:
        not_found.append("FDA bulk drug substance lists")
    if cases:
        reported.append("PubMed: " + _count(len(cases), "case report", "case reports"))
    else:
        not_found.append("PubMed case reports")
    return {"reported": reported, "flagged": flagged, "not_found": not_found}
