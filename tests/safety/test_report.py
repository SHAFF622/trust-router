"""Safety record tests. Recorded answers only, no network."""

import json
import time
from pathlib import Path

import pytest

from safety import lists, record
from safety import report as report_mod

FIX = Path(__file__).resolve().parent.parent / "fixtures" / "safety"


def _text(name):
    return (FIX / name).read_text(encoding="utf-8")


def _router(faers=None, esearch=None, esummary=None):
    """A fake fetch that answers by URL and counts the calls.

    faers is (sample, count) fixture names; None means openFDA answers 404 to all.
    """
    calls = []

    def fetch(url):
        calls.append(url)
        if "api.fda.gov" in url:
            if faers is None:
                return 404, _text("openfda_404.json")
            sample, count = faers
            if "count=" in url:
                return 200, _text(count)
            return 200, _text(sample)
        if "esearch" in url:
            return 200, esearch or json.dumps({"esearchresult": {"idlist": []}})
        if "esummary" in url:
            return 200, esummary or "{}"
        raise AssertionError(url)

    fetch.calls = calls
    return fetch


SEMA = ("openfda_semaglutide_or.json", "openfda_semaglutide_count.json")


def _fda_rows():
    return lists.parse(_text("fda_category2.html"), fetched="2026-11-29")


def test_openfda_404_means_zero_reports():
    out = record("BPC-517ZZ", fetch=_router(), list_rows=[])
    assert out["faers"] == {"total": 0, "top_reactions": [], "reports": []}
    assert "FAERS adverse event reports" in out["summary"]["not_found"]


def test_openfda_reports_are_parsed():
    out = record("semaglutide", fetch=_router(faers=SEMA), list_rows=[])
    assert out["faers"]["total"] == 78930
    first = out["faers"]["reports"][0]
    assert first["id"] == "10188271" and first["date"] == "20140522" and first["serious"] is True
    assert out["faers"]["reports"][1]["serious"] is False  # serious == "2"
    assert out["summary"]["reported"][0].startswith("FAERS: 78930")


def test_several_names_are_one_query_so_one_report_is_counted_once():
    fetch = _router(faers=SEMA)
    out = record("semaglutide", ["Ozempic"], fetch=fetch, list_rows=[])
    sample = [u for u in fetch.calls if "api.fda.gov" in u and "count=" not in u]
    assert len(sample) == 1 and '"semaglutide"+OR+"Ozempic"' in sample[0]
    # the total is whatever the server reports for the OR query, not a sum over names
    assert out["faers"]["total"] == 78930
    assert len(out["faers"]["reports"]) == 3


def test_a_multiword_name_is_quoted_in_the_query():
    fetch = _router(faers=SEMA)
    record("BPC-157", ["BPC 157", "PL 14736"], fetch=fetch, list_rows=[])
    assert '"BPC-157"+OR+"PL+14736"' in fetch.calls[0]


def test_faers_asks_openfda_twice_and_has_no_suspect_total():
    # openFDA does not tie array fields together, so a drugcharacterization:1 AND would match
    # reports where ANY drug is the suspect. Only the OR query and the count query are made.
    fetch = _router(faers=SEMA)
    out = record("semaglutide", fetch=fetch, list_rows=[])
    openfda = [u for u in fetch.calls if "api.fda.gov" in u]
    assert len(openfda) == 2
    assert sum("count=" in u for u in openfda) == 1
    assert not any("drugcharacterization" in u for u in openfda)
    assert "suspect_total" not in out["faers"]
    assert "as the suspect drug" not in out["summary"]["reported"][0]


def test_top_reactions_come_from_the_count_endpoint_not_the_sample():
    fetch = _router(faers=SEMA)
    out = record("semaglutide", fetch=fetch, list_rows=[])
    assert any("count=patient.reaction.reactionmeddrapt.exact" in u for u in fetch.calls)
    assert out["faers"]["top_reactions"][0] == {"reaction": "NAUSEA", "count": 11308}
    assert ("most often NAUSEA, OFF LABEL USE, VOMITING, DIARRHOEA, DECREASED APPETITE"
            in out["summary"]["reported"][0])
    assert len(out["faers"]["reports"]) == 3  # the sample is only for example reports


def test_compound_on_category_2_list_is_reported():
    out = record("GHRP-6", fetch=_router(), list_rows=_fda_rows())
    assert [e["category"] for e in out["fda_lists"]] == ["2"]
    assert "503B" in out["fda_lists"][0]["note"]
    assert any(line.startswith("FDA compounding list, category 2") for line in out["summary"]["flagged"])
    assert out["summary"]["reported"] == []  # a regulatory risk assessment is not a harm report


def test_synonym_matches_the_list():
    out = record("Thymosin beta-4 fragment", ["TB-500"], fetch=_router(), list_rows=_fda_rows())
    assert len(out["fda_lists"]) == 1


def test_withdrawn_entry_is_labelled_withdrawn():
    # FDA's page today lists BPC-157 as nominated-but-withdrawn, not as current category 2.
    out = record("BPC-157", ["BPC 157"], fetch=_router(), list_rows=_fda_rows())
    assert [e["category"] for e in out["fda_lists"]] == ["2 (withdrawn by nominator)"]
    [line] = out["summary"]["flagged"]
    assert line.startswith("FDA compounding list: nominated, then withdrawn by the nominator "
                           "(formerly category 2)")
    assert out["summary"]["reported"] == []


def test_short_name_matches_whole_names_only():
    rows = [{"substance": "KPV", "category": "2 (withdrawn by nominator)", "risk": ""},
            {"substance": "Ipamorelin acetate", "category": "2", "risk": ""},
            {"substance": "Tranilast", "category": "2", "risk": ""}]
    assert len(record("KPV", fetch=_router(), list_rows=rows)["fda_lists"]) == 1
    # inside a longer name, or a longer name containing it, is not a match
    assert record("ipam", fetch=_router(), list_rows=rows)["fda_lists"] == []
    assert record("last", fetch=_router(), list_rows=rows)["fda_lists"] == []
    assert record("peptide KPV analog", fetch=_router(), list_rows=rows)["fda_lists"] == []


def test_compound_not_on_list_is_not_found():
    out = record("aspirin", fetch=_router(), list_rows=_fda_rows())
    assert out["fda_lists"] == []
    assert "FDA bulk drug substance lists" in out["summary"]["not_found"]


def test_case_reports_from_pubmed():
    fetch = _router(esearch=_text("pubmed_esearch.json"), esummary=_text("pubmed_esummary.json"))
    out = record("BPC-157", fetch=fetch, list_rows=[])
    [paper] = out["case_reports"]
    assert paper["pmid"] == "42876687"
    assert paper["year"] == 2026 and paper["journal"] == "Front Oral Health"
    assert paper["title"].startswith("Case Report: Regenerative peptides")
    assert "Case Reports" in paper["pub_types"]
    assert "PubMed: 1 case report" in out["summary"]["reported"]


def test_nothing_found_anywhere_lists_all_three_as_not_found():
    out = record("BPC-517ZZ", fetch=_router(), list_rows=_fda_rows())
    assert out["summary"]["reported"] == [] and out["summary"]["flagged"] == []
    assert len(out["summary"]["not_found"]) == 3


def test_a_pubmed_error_with_http_200_raises_instead_of_looking_like_zero():
    fetch = _router(esearch=json.dumps({"error": "Invalid db name specified"}))
    with pytest.raises(RuntimeError, match="PubMed"):
        record("BPC-157", fetch=fetch, list_rows=[])


def test_a_server_error_raises_instead_of_looking_like_zero():
    with pytest.raises(RuntimeError):
        record("x" * 5, fetch=lambda url: (503, "down"), list_rows=[])


class _Resp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return b'{"ok": true}'


def _fake_urlopen(monkeypatch, tmp_path, outcome):
    """Point the cache at tmp_path and make every network call do outcome(); returns the call log."""
    monkeypatch.setattr(report_mod, "CACHE_DIR", tmp_path)
    hits = []

    def urlopen(*a, **k):
        hits.append(a)
        return outcome()

    monkeypatch.setattr(report_mod.urllib.request, "urlopen", urlopen)
    return hits


def _http_error(code):
    import io
    import urllib.error
    return urllib.error.HTTPError("u", code, "m", {}, io.BytesIO(b"{}"))


def test_cached_fetch_does_not_repeat_the_request(tmp_path, monkeypatch):
    hits = _fake_urlopen(monkeypatch, tmp_path, _Resp)
    assert report_mod.fetch_cached("https://api.fda.gov/x") == (200, '{"ok": true}')
    assert report_mod.fetch_cached("https://api.fda.gov/x") == (200, '{"ok": true}')
    assert len(hits) == 1


def test_a_404_is_cached_but_other_4xx_are_not(tmp_path, monkeypatch):
    def not_found():
        raise _http_error(404)

    hits = _fake_urlopen(monkeypatch, tmp_path, not_found)
    report_mod.fetch_cached("https://api.fda.gov/missing")
    report_mod.fetch_cached("https://api.fda.gov/missing")
    assert len(hits) == 1

    for code in (400, 403, 429):
        def bad(code=code):
            raise _http_error(code)

        hits.clear()
        monkeypatch.setattr(report_mod.urllib.request, "urlopen", lambda *a, bad=bad, **k: hits.append(a) or bad())
        url = f"https://api.fda.gov/bad{code}"
        assert report_mod.fetch_cached(url)[0] == code
        assert report_mod.fetch_cached(url)[0] == code
        assert len(hits) == 2, code


def test_a_cached_answer_older_than_seven_days_is_fetched_again(tmp_path, monkeypatch):
    hits = _fake_urlopen(monkeypatch, tmp_path, _Resp)
    real = time.time()
    report_mod.fetch_cached("https://api.fda.gov/x")
    monkeypatch.setattr(report_mod.time, "time", lambda: real + 6 * 24 * 3600)
    report_mod.fetch_cached("https://api.fda.gov/x")
    assert len(hits) == 1
    monkeypatch.setattr(report_mod.time, "time", lambda: real + 8 * 24 * 3600)
    report_mod.fetch_cached("https://api.fda.gov/x")
    assert len(hits) == 2


def test_parse_drops_footnote_rows_that_are_not_substances():
    rows = _fda_rows()
    assert rows and not any("appears in the table" in r["substance"] for r in rows)
    assert any(r["substance"] == "Ipamorelin acetate" for r in rows)


def test_saved_list_file_has_its_source():
    rows = lists.load()
    assert rows, "safety/data/fda_bulk_lists.csv is missing"
    assert not any("appears in the table" in r["substance"] for r in rows)
    assert all(r["source_url"].startswith("https://www.fda.gov/") and r["fetched"] for r in rows)


def test_ncbi_calls_share_the_evidence_graphs_rate_limiter(tmp_path, monkeypatch):
    # Safety and the evidence graph both call NCBI; one limiter keeps the two under 3 a second together.
    from evidence import cache
    _fake_urlopen(monkeypatch, tmp_path, _Resp)
    turns = []
    monkeypatch.setattr(cache, "wait_turn", turns.append)
    report_mod.fetch_cached("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?term=x")
    report_mod.fetch_cached("https://api.fda.gov/drug/event.json?search=x")
    assert turns == ["eutils.ncbi.nlm.nih.gov"]
    assert not hasattr(report_mod, "_last_ncbi")


def _faers(total, counts):
    return {"total": total, "reports": [],
            "top_reactions": [{"reaction": f"R{i}", "count": c} for i, c in enumerate(counts, 1)]}


def test_a_tie_at_fifth_place_is_said_and_counts_are_pluralised():
    tied = report_mod.summarize(_faers(24, [3, 3, 3, 3, 2, 2, 2]), [], [{"pmid": "1"}])
    assert tied["reported"] == ["FAERS: 24 adverse event reports name it; most often reported (ties at 2): "
                                "R1, R2, R3, R4, R5", "PubMed: 1 case report"]
    one = report_mod.summarize(_faers(1, [1]), [], [{"pmid": "1"}, {"pmid": "2"}])
    assert one["reported"] == ["FAERS: 1 adverse event report names it; most often R1", "PubMed: 2 case reports"]
    untied = report_mod.summarize(_faers(9, [5, 4, 3, 2, 2, 1]), [], [])
    assert untied["reported"] == ["FAERS: 9 adverse event reports name it; most often R1, R2, R3, R4, R5"]


def test_a_pubmed_summary_error_with_http_200_raises_instead_of_looking_like_not_found():
    fetch = _router(esearch=_text("pubmed_esearch.json"),
                    esummary=json.dumps({"error": "API rate limit exceeded"}))
    with pytest.raises(RuntimeError, match="PubMed summary"):
        record("BPC-157", fetch=fetch, list_rows=[])
