"""
FDA's bulk drug substance lists for compounding (section 503A and 503B).

FDA publishes a "category 2" table (substances with significant safety risks) and a
second table of substances that were once in category 2 but were withdrawn by the
nominators. `parse` reads both out of the page, `refresh` downloads the page and
writes safety/data/fda_bulk_lists.csv, and `load` reads that CSV back.
"""

from __future__ import annotations

import csv
import re
import urllib.request
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

SOURCE_URL = ("https://www.fda.gov/drugs/human-drug-compounding/"
              "certain-bulk-drug-substances-use-compounding-may-present-significant-safety-risks")
CSV_PATH = Path(__file__).resolve().parent / "data" / "fda_bulk_lists.csv"
COLUMNS = ["substance", "category", "applies_to", "date_added", "risk", "source_url", "fetched", "note"]


class _Tables(HTMLParser):
    """Collects every <table> as a list of rows, each row a list of cell texts."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self.tables[-1].append([])
        elif tag in ("td", "th") and self.tables and self.tables[-1]:
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            text = re.sub(r"\s+", " ", "".join(self._cell)).strip()
            self.tables[-1][-1].append(text)
            self._cell = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def parse(html: str, fetched: str, note: str = "") -> list[dict]:
    """Rows for the category 2 table and the withdrawn table. Raises ValueError if neither is found."""
    parser = _Tables()
    parser.feed(html.replace("\xa0", " "))
    rows: list[dict] = []
    for table in parser.tables:
        header = [c.lower() for c in (table[0] if table else [])]
        if not header or not header[0].startswith("bulk drug substance"):
            continue
        for cells in table[1:]:
            if len(cells) < 2:
                continue
            if "appears in the table" in cells[0]:  # a footnote FDA put in the name cell, not a substance
                continue
            base = {"source_url": SOURCE_URL, "fetched": fetched, "note": note}
            if len(cells) >= 4:  # the current category 2 table
                rows.append({**base, "substance": cells[0], "category": "2", "applies_to": cells[1],
                             "date_added": cells[2], "risk": cells[3]})
            else:  # the withdrawn table: substance and risk only
                rows.append({**base, "substance": cells[0], "category": "2 (withdrawn by nominator)",
                             "applies_to": "", "date_added": "", "risk": cells[1]})
    if not rows:
        raise ValueError("no bulk drug substance tables found in the page")
    return rows


def write(rows: list[dict], path: Path = CSV_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def load(path: Path = CSV_PATH) -> list[dict]:
    """The saved list rows. Empty if the file is missing."""
    try:
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def refresh(path: Path = CSV_PATH) -> list[dict]:
    """Download FDA's page and save the tables. Live call; run it from the CLI, never from tests."""
    req = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "Mozilla/5.0 (trust-router)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", "replace")
    rows = parse(html, fetched=date.today().isoformat())
    write(rows, path)
    return rows
