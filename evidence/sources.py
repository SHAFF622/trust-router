"""
Every paper about a compound, from PubMed and Europe PMC, merged into one list.

PubMed gives the cleanest author lists, with an affiliation for each author,
which is what lab grouping needs. Europe PMC finds some papers PubMed misses
and knows which are in PubMed Central (so their full text can be read). Both
are searched, then merged: one record per PMID, or per DOI when there is no
PMID.

A Paper is a plain dict:
    pmid, doi, pmcid, title, year, journal, abstract,
    pub_types: [str], authors: [{"name", "last", "initials", "affiliation"}]
"""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from evidence import cache

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vendor"))
from quorum import literature as LIT  # noqa: E402

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
NCBI_TOOL = {"tool": "trust-router"}
FETCH_BATCH = 200


def _term(s: str) -> str:
    """A search phrase in quotes, unless it is already a written-out query like '"PL-10" AND pentadecapeptide'."""
    return f"({s})" if '"' in s else f'"{s}"'


def _query(compound: str, synonyms) -> str:
    seen, terms = set(), []
    for s in [compound, *synonyms]:
        if s and s.lower() not in seen:
            seen.add(s.lower())
            terms.append(_term(s))
    return " OR ".join(terms)


def _text(el) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip() if el is not None else ""


def _paper(**kw) -> dict:
    base = {"pmid": None, "doi": None, "pmcid": None, "title": "", "year": None, "journal": "",
            "abstract": "", "pub_types": [], "authors": []}
    base.update({k: v for k, v in kw.items() if v not in (None, "")})
    return base


# --- PubMed -----------------------------------------------------------------

def _pubmed_ids(query: str, limit: int, fresh: bool = False) -> list[str]:
    body = cache.get(f"{EUTILS}/esearch.fcgi",
                     {"db": "pubmed", "term": query, "retmode": "json", "retmax": limit, **NCBI_TOOL}, fresh)
    return json.loads(body).get("esearchresult", {}).get("idlist", [])


def _author_from_pubmed(a) -> dict:
    collective = a.findtext("CollectiveName")
    if collective:
        return {"name": collective.strip(), "last": collective.strip(), "initials": "", "affiliation": ""}
    last = (a.findtext("LastName") or "").strip()
    initials = (a.findtext("Initials") or "").strip()
    fore = (a.findtext("ForeName") or "").strip()
    affs = [_text(x) for x in a.findall("AffiliationInfo/Affiliation")]
    return {"name": f"{fore} {last}".strip(), "last": last, "initials": initials,
            "affiliation": "; ".join(x for x in affs if x)}


def parse_pubmed_xml(xml: bytes | str) -> list[dict]:
    """Papers from a PubMed efetch XML reply."""
    root = ET.fromstring(xml)
    out = []
    for art in root.iter("PubmedArticle"):
        mc = art.find("MedlineCitation")
        a = mc.find("Article")
        ids = {i.get("IdType"): (i.text or "").strip() for i in art.findall("PubmedData/ArticleIdList/ArticleId")}
        parts = []
        for t in a.findall("Abstract/AbstractText"):
            label = t.get("Label")
            parts.append(f"{label}: {_text(t)}" if label else _text(t))
        date = a.find("Journal/JournalIssue/PubDate")
        year = None
        if date is not None:
            year = date.findtext("Year") or (re.findall(r"\d{4}", date.findtext("MedlineDate") or "") or [None])[0]
        out.append(_paper(
            pmid=mc.findtext("PMID"),
            doi=ids.get("doi") or None,
            pmcid=ids.get("pmc") or None,
            title=_text(a.find("ArticleTitle")).rstrip("."),
            year=int(year) if year else None,
            journal=a.findtext("Journal/ISOAbbreviation") or a.findtext("Journal/Title") or "",
            abstract=" ".join(p for p in parts if p),
            pub_types=[_text(p) for p in a.findall("PublicationTypeList/PublicationType")],
            authors=[_author_from_pubmed(x) for x in a.findall("AuthorList/Author")],
        ))
    return out


def _pubmed(query: str, limit: int, fresh: bool = False) -> list[dict]:
    ids = _pubmed_ids(query, limit, fresh)
    out = []
    for i in range(0, len(ids), FETCH_BATCH):
        batch = ids[i:i + FETCH_BATCH]
        body = cache.get(f"{EUTILS}/efetch.fcgi",
                         {"db": "pubmed", "id": ",".join(batch), "retmode": "xml", **NCBI_TOOL}, fresh)
        out.extend(parse_pubmed_xml(body))
    return out


# --- Europe PMC -------------------------------------------------------------

def _author_from_epmc(a: dict) -> dict:
    if a.get("collectiveName"):
        n = a["collectiveName"].strip()
        return {"name": n, "last": n, "initials": "", "affiliation": ""}
    affs = [x.get("affiliation", "") for x in
            (a.get("authorAffiliationDetailsList") or {}).get("authorAffiliation", [])]
    last = (a.get("lastName") or "").strip()
    return {"name": f"{a.get('firstName', '')} {last}".strip() or a.get("fullName", ""),
            "last": last, "initials": (a.get("initials") or "").strip(),
            "affiliation": "; ".join(x for x in affs if x) or (a.get("affiliation") or "")}


def paper_from_epmc(r: dict) -> dict:
    """A Paper from one Europe PMC 'core' search result."""
    year = r.get("pubYear")
    return _paper(
        pmid=r.get("pmid"),
        doi=r.get("doi"),
        pmcid=r.get("pmcid"),
        title=LIT._clean(r.get("title", "")).rstrip("."),
        year=int(year) if str(year or "").isdigit() else None,
        journal=(r.get("journalInfo") or {}).get("journal", {}).get("medlineAbbreviation")
                or r.get("journalTitle", ""),
        abstract=LIT._clean(r.get("abstractText", "")),
        pub_types=(r.get("pubTypeList") or {}).get("pubType", []),
        authors=[_author_from_epmc(a) for a in (r.get("authorList") or {}).get("author", [])],
    )


def _epmc(query: str, limit: int, fresh: bool = False) -> list[dict]:
    # Journal articles and preprints only; Europe PMC also indexes patents and theses.
    q = f"({query}) AND (SRC:MED OR SRC:PMC OR SRC:PPR)"
    out, cursor, size = [], "*", min(1000, limit)
    while len(out) < limit:
        body = cache.get(f"{EUROPE_PMC}/search",
                         {"query": q, "format": "json", "resultType": "core",
                          "pageSize": size, "cursorMark": cursor}, fresh)
        data = json.loads(body)
        results = data.get("resultList", {}).get("result", [])
        out.extend(paper_from_epmc(r) for r in results)
        nxt = data.get("nextCursorMark")
        if len(results) < size or not nxt or nxt == cursor:  # a short page is the last one
            break
        cursor = nxt
    return out[:limit]


# --- Merging ----------------------------------------------------------------

def merge(*lists: list[dict]) -> list[dict]:
    """
    One record per paper. Earlier lists win, so pass PubMed first; a later
    list only fills fields the earlier one left empty. Matched by PMID, then
    by DOI (case-insensitive).
    """
    out: list[dict] = []
    by_pmid: dict[str, dict] = {}
    by_doi: dict[str, dict] = {}
    for papers in lists:
        for p in papers:
            doi = (p.get("doi") or "").lower() or None
            have = by_pmid.get(p.get("pmid")) if p.get("pmid") else None
            have = have or (by_doi.get(doi) if doi else None)
            if have is None:
                have = dict(p)
                out.append(have)
            else:
                for k, v in p.items():
                    if not have.get(k) and v:
                        have[k] = v
            if have.get("pmid"):
                by_pmid[have["pmid"]] = have
            if have.get("doi"):
                by_doi[have["doi"].lower()] = have
    return out


def search(compound: str, synonyms: list[str] = (), limit: int = 500, fresh: bool = False) -> list[dict]:
    """
    Every paper naming the compound or a synonym, newest first by PubMed's
    order, at most `limit`. `fresh` searches again instead of reading the
    cache (and refreshes it), so papers published since show up.
    """
    query = _query(compound, synonyms)
    return merge(_pubmed(query, limit, fresh), _epmc(query, limit, fresh))[:limit]


def count(compound: str, synonyms: list[str] = (), fresh: bool = False) -> int:
    """How many PubMed papers name the compound, without fetching any of them."""
    body = cache.get(f"{EUTILS}/esearch.fcgi",
                     {"db": "pubmed", "term": _query(compound, synonyms), "retmode": "json",
                      "retmax": 0, **NCBI_TOOL}, fresh)
    return int(json.loads(body).get("esearchresult", {}).get("count") or 0)


def references(pmid: str) -> list[dict]:
    """The papers a PubMed paper cites, as Europe PMC lists them. Authors come without affiliations."""
    body = cache.get(f"{EUROPE_PMC}/MED/{pmid}/references", {"format": "json", "pageSize": 1000})
    out = []
    for r in json.loads(body).get("referenceList", {}).get("reference", []):
        authors = []
        for name in (r.get("authorString") or "").rstrip(".").split(","):
            bits = name.strip().split()
            if bits:
                last = " ".join(bits[:-1]) if len(bits) > 1 else bits[0]
                initials = bits[-1] if len(bits) > 1 else ""
                authors.append({"name": name.strip(), "last": last, "initials": initials, "affiliation": ""})
        year = r.get("pubYear")
        out.append(_paper(
            pmid=r.get("id") if r.get("source") == "MED" else None,
            doi=r.get("doi"),
            title=LIT._clean(r.get("title", "")).rstrip("."),
            year=int(year) if str(year or "").isdigit() else None,
            journal=r.get("journalAbbreviation", ""),
            authors=authors,
        ))
    return out


def full_text(pmcid: str) -> str:
    """The paper's body text when it is in PubMed Central, else an empty string."""
    return "\n\n".join(f"{s.get('section', '')}: {s.get('text', '')}".strip(": ")
                       for s in LIT.full_text(pmcid))
