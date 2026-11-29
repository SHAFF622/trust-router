"""Paper search: parsing, merging, zero hits, and the disk cache. Recorded fixtures only, no network."""

import json
from pathlib import Path

import evidence_fakes  # noqa: F401 - puts the repo on sys.path
import pytest

from evidence import cache, sources

FX = Path(__file__).resolve().parents[1] / "fixtures" / "evidence"
SYN = json.loads((FX / "query.json").read_text())["syn"]


@pytest.fixture
def offline(tmp_path, monkeypatch):
    """Serve recorded replies and count every request that would have gone out."""
    calls = []

    def fake(url, params):
        calls.append(url)
        zero = "517" in (params.get("term") or params.get("query") or "")
        if "esearch" in url:
            return (FX / ("pubmed_esearch_zero.json" if zero else "pubmed_esearch.json")).read_bytes()
        if "efetch" in url:
            return (FX / "pubmed_efetch.xml").read_bytes()
        if "europepmc" in url and url.endswith("/search"):
            return (FX / ("epmc_search_zero.json" if zero else "epmc_search.json")).read_bytes()
        raise AssertionError(f"unexpected request {url}")

    monkeypatch.setattr(cache, "TRANSPORT", fake)
    monkeypatch.setattr(cache, "DIR", tmp_path)
    monkeypatch.setattr(cache, "DEFAULT_GAP", 0)
    monkeypatch.setattr(cache, "MIN_GAP", {})
    return calls


def test_pubmed_parsing_gives_authors_with_affiliations():
    papers = sources.parse_pubmed_xml((FX / "pubmed_efetch.xml").read_bytes())
    assert len(papers) == 20
    p = papers[0]
    assert p["pmid"] == "43065586" and p["year"] == 2026 and p["pmcid"] == "PMC13785157"
    assert p["doi"] and p["abstract"] and p["pub_types"]
    a = p["authors"][0]
    assert set(a) == {"name", "last", "initials", "affiliation"}
    assert a["last"] == "Yettapu" and a["initials"] == "D" and "University" in a["affiliation"]


def test_search_merges_and_dedupes(offline):
    papers = sources.search("BPC-157", SYN, limit=500)
    pmids = [p["pmid"] for p in papers if p["pmid"]]
    assert len(pmids) == len(set(pmids))
    dois = [p["doi"].lower() for p in papers if p["doi"]]
    assert len(dois) == len(set(dois))
    # 20 from PubMed + 20 from Europe PMC, 7 seen in both.
    assert len(papers) == 33
    keys = {"pmid", "doi", "pmcid", "title", "year", "journal", "abstract", "pub_types", "authors"}
    assert all(set(p) == keys for p in papers)


def test_merge_keeps_first_source_and_fills_gaps():
    a = [{"pmid": "1", "doi": None, "pmcid": None, "title": "PubMed title", "abstract": ""}]
    b = [{"pmid": "1", "doi": "10.1/X", "pmcid": "PMC9", "title": "EPMC title", "abstract": "text"},
         {"pmid": None, "doi": "10.1/x", "pmcid": None, "title": "Same paper by DOI", "abstract": ""}]
    out = sources.merge(a, b)
    assert len(out) == 1
    assert out[0]["title"] == "PubMed title"
    assert out[0]["pmcid"] == "PMC9" and out[0]["abstract"] == "text"


def test_zero_hits_returns_empty_list(offline):
    assert sources.search("BPC-517", [], limit=50) == []


def test_second_identical_search_makes_no_requests(offline):
    first = sources.search("BPC-157", SYN, limit=500)
    n = len(offline)
    assert n == 3  # esearch, efetch, Europe PMC
    second = sources.search("BPC-157", SYN, limit=500)
    assert len(offline) == n
    assert second == first


def test_cache_key_depends_on_params(offline, tmp_path):
    cache.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", {"term": "a"})
    cache.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", {"term": "b"})
    cache.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", {"term": "a"})
    assert len(offline) == 2
    assert len(list(tmp_path.glob("*.bin"))) == 2


def test_synonym_query_quotes_plain_terms_only():
    q = sources._query("BPC-157", ["bpc-157", "BPC 157", '"PL-10" AND pentadecapeptide'])
    assert q == '"BPC-157" OR "BPC 157" OR ("PL-10" AND pentadecapeptide)'


def test_references_parse(monkeypatch, tmp_path):
    body = json.dumps({"referenceList": {"reference": [
        {"id": "123", "source": "MED", "title": "Gastric pentadecapeptide", "authorString": "Sikiric P, Seiwerth S.",
         "pubYear": "2010", "journalAbbreviation": "Curr Pharm Des"},
        {"id": "AGR1", "source": "AGR", "title": "Other", "authorString": "", "pubYear": "1999"}]}}).encode()
    monkeypatch.setattr(cache, "TRANSPORT", lambda url, params: body)
    monkeypatch.setattr(cache, "DIR", tmp_path)
    refs = sources.references("999")
    assert refs[0]["pmid"] == "123" and refs[0]["year"] == 2010
    assert refs[0]["authors"][0] == {"name": "Sikiric P", "last": "Sikiric", "initials": "P", "affiliation": ""}
    assert refs[1]["pmid"] is None


def test_full_text_joins_sections(monkeypatch):
    monkeypatch.setattr(sources.LIT, "full_text",
                        lambda pmcid: [{"section": "Methods", "text": "Rats got 10 µg/kg."}])
    assert sources.full_text("PMC1") == "Methods: Rats got 10 µg/kg."
    monkeypatch.setattr(sources.LIT, "full_text", lambda pmcid: [])
    assert sources.full_text("PMC1") == ""


def test_fresh_search_asks_again_and_refreshes_the_cache(offline):
    sources.search("BPC-157", SYN, limit=50)
    sources.count("BPC-157", SYN)
    n = len(offline)
    sources.search("BPC-157", SYN, limit=50)
    sources.count("BPC-157", SYN)
    assert len(offline) == n  # from disk
    sources.search("BPC-157", SYN, limit=50, fresh=True)
    sources.count("BPC-157", SYN, fresh=True)
    assert len(offline) == 2 * n  # every search call went out again
    sources.search("BPC-157", SYN, limit=50)
    assert len(offline) == 2 * n  # and what came back is what the cache now holds


def test_fresh_get_overwrites_the_saved_answer(offline, tmp_path, monkeypatch):
    replies = iter([b"old", b"new"])
    monkeypatch.setattr(cache, "TRANSPORT", lambda url, params: next(replies))
    assert cache.get("https://x.test/a", {"q": 1}) == b"old"
    assert cache.get("https://x.test/a", {"q": 1}) == b"old"
    assert cache.get("https://x.test/a", {"q": 1}, fresh=True) == b"new"
    assert cache.get("https://x.test/a", {"q": 1}) == b"new"
