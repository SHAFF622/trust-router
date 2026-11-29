"""The Peptide tab's papers table says when a field has no supporting quote. Runs the page's own JS in node."""

import html
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGE = (ROOT / "app.html").read_text()


def _js(name: str) -> str:
    """One top-level function (up to its closing brace) or one-line const from app.html, by name."""
    m = (re.search(rf"^function {name}\(.*?^}}$", PAGE, re.S | re.M)
         or re.search(rf"^const {name} = .*$", PAGE, re.M))
    assert m, f"{name} is missing from app.html"
    return m.group(0) + "\n"


def _field(paper: dict, name: str) -> str:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    helpers = "".join(_js(n) for n in ("esc", "quotes", "field"))
    script = f"{helpers}\nprocess.stdout.write(field({json.dumps(paper)}, {json.dumps(name)}));"
    return subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout


def reading(fields, quotes, agree=None):
    return {"extract": {"fields": fields, "agree": {k: agree for k in fields},
                        "by_family": {"local": {**fields, "_quotes": quotes}}}}


def test_a_field_without_a_quote_is_marked():
    p = reading({"n": 3, "population": "human"}, {"population": "three patients"})
    assert html.unescape(re.sub(r"<[^>]+>", "", _field(p, "n"))) == "3 · no quote"
    assert "no quote" not in _field(p, "population")


def test_a_quoted_field_and_a_review_are_not_marked():
    assert _field(reading({"n": 12}, {"n": "12 women"}), "n") == "12"
    assert "no quote" not in _field(reading({"population": "review"}, {}), "population")


def test_the_footer_claims_only_what_the_code_checks():
    assert "Fields read by a model are checked against the abstract" not in PAGE
    assert "a field with no quote is marked" in re.sub(r"\s+", " ", PAGE)
