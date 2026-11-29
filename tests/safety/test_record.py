"""Safety record tests. Recorded answers only, no network."""

import importlib
import json
from pathlib import Path

from safety import lists
from safety.record import record

record_mod = importlib.import_module("safety.record")  # the package also exports a function named record

FIX = Path(__file__).resolve().parent.parent / "fixtures" / "safety"


def _text(name):
    return (FIX / name).read_text(encoding="utf-8")


def _router(faers=(404, None), esearch=None, esummary=None):
    """A fake fetch that answers by URL and counts the calls."""
    calls = []

    def fetch(url):
        calls.append(url)
        if "api.fda.gov" in url:
            status, body = faers
            return status, body if body is not None else _text("openfda_404.json")
        if "esearch" in url:
            return 200, esearch or json.dumps({"esearchresult": {"idlist": []}})
        if "esummary" in url:
            return 200, esummary or "{}"
        raise AssertionError(url)

    fetch.calls = calls
    return fetch


def _fda_rows():
    return lists.parse(_text("fda_category2.html"), fetched="2026-11-29")


def test_openfda_404_means_zero_reports():
    out = record("BPC-517ZZ", fetch=_router(), list_rows=[])
    assert out["faers"] == {"total": 0, "reports": []}
    assert "FAERS adverse event reports" in out["summary"]["not_found"]


def test_openfda_reports_are_parsed():
    out = record("semaglutide", fetch=_router(faers=(200, _text("openfda_semaglutide.json"))), list_rows=[])
    assert out["faers"]["total"] == 8260
    first = out["faers"]["reports"][0]
    assert first["id"] == "10600444" and first["date"] == "20141124" and first["serious"] is True
    assert "Abdominal pain upper" in first["reactions"]
    assert out["faers"]["reports"][2]["serious"] is False  # serious == "2"
    assert out["summary"]["reported"][0].startswith("FAERS: 8260")


def test_a_different_name_for_the_same_report_is_not_counted_twice():
    fetch = _router(faers=(200, _text("openfda_semaglutide.json")))
    out = record("semaglutide", ["Ozempic"], fetch=fetch, list_rows=[])
    assert len(out["faers"]["reports"]) == 3
    assert len([u for u in fetch.calls if "api.fda.gov" in u]) == 2


def test_compound_on_category_2_list_is_reported():
    out = record("GHRP-6", fetch=_router(), list_rows=_fda_rows())
    assert [e["category"] for e in out["fda_lists"]] == ["2"]
    assert "503B" in out["fda_lists"][0]["note"]
    assert any(line.startswith("FDA bulk list, category 2") for line in out["summary"]["reported"])


def test_synonym_matches_the_list():
    out = record("Thymosin beta-4 fragment", ["TB-500"], fetch=_router(), list_rows=_fda_rows())
    assert len(out["fda_lists"]) == 1


def test_withdrawn_entry_is_labelled_withdrawn():
    # FDA's page today lists BPC-157 as nominated-but-withdrawn, not as current category 2.
    out = record("BPC-157", ["BPC 157"], fetch=_router(), list_rows=_fda_rows())
    assert [e["category"] for e in out["fda_lists"]] == ["2 (withdrawn by nominator)"]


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
    assert "PubMed: 1 case reports" in out["summary"]["reported"]


def test_nothing_found_anywhere_lists_all_three_as_not_found():
    out = record("BPC-517ZZ", fetch=_router(), list_rows=_fda_rows())
    assert out["summary"]["reported"] == []
    assert len(out["summary"]["not_found"]) == 3


def test_a_server_error_raises_instead_of_looking_like_zero():
    import pytest
    with pytest.raises(RuntimeError):
        record("x" * 5, fetch=_router(faers=(503, "down")), list_rows=[])


def test_cached_fetch_does_not_repeat_the_request(tmp_path, monkeypatch):
    monkeypatch.setattr(record_mod, "CACHE_DIR", tmp_path)
    hits = []

    class Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"ok": true}'

    monkeypatch.setattr(record_mod.urllib.request, "urlopen", lambda *a, **k: hits.append(a) or Resp())
    assert record_mod.fetch_cached("https://api.fda.gov/x") == (200, '{"ok": true}')
    assert record_mod.fetch_cached("https://api.fda.gov/x") == (200, '{"ok": true}')
    assert len(hits) == 1


def test_saved_list_file_has_its_source():
    rows = lists.load()
    assert rows, "safety/data/fda_bulk_lists.csv is missing"
    assert all(r["source_url"].startswith("https://www.fda.gov/") and r["fetched"] for r in rows)
