"""
Which papers come from the same lab.

Five hundred papers from one lab is one lab's opinion, repeated. To count
independent groups, papers are joined when they share a last author (the lab
head, by convention), share two or more authors, or come from the same
institution. Each connected cluster is one group.

People are matched on surname plus first initial with accents stripped, so
"Sikirić P" and "Sikiric Predrag" are the same person. Collective names such
as "BPC Study Group" are skipped: they are not people, and two unrelated
papers using the same committee-style name must not be merged.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

COLLECTIVE = re.compile(r"\b(group|consortium|investigators|collaborat\w*|committee|network)\b", re.I)
# In order of preference: "College of Dental Medicine, X University" is X University.
# Matched against the accent-free text, so "Sveučilište" is "sveuciliste".
INSTITUTION = [re.compile(w) for w in (r"univ|sveucilist", r"institut", r"hospital", r"college")]
# Institution names written in another language, mapped to the English key.
ALIASES = {"sveuciliste u zagrebu": "university of zagreb"}
# A faculty or department named in front of its university: "medical faculty
# university of zagreb" is the University of Zagreb. "Medical University of
# Gdansk" has no such word in front, so it stays a university of its own.
FACULTY_PREFIX = re.compile(r"^.*\b(faculty|school|department|dept|division|college)\b.*?\s(?=university of\b)")
# And one named after it: "case western reserve university school of medicine".
FACULTY_SUFFIX = re.compile(r"^(.+?\buniversity)\s+(school|faculty|college|medical (school|center|centre))\b.*$")
# Words that name a kind of place, not which one. A key made only of these
# ("university hospital", "institute of pharmacology") would join every city's
# hospital, so the next part of the address (usually the city) is added.
GENERIC = {"university", "hospital", "hospitals", "general", "institute", "of", "for", "the", "and", "in",
           "pharmacology", "medical", "medicine", "center", "centre", "college", "clinic", "clinical",
           "school", "science", "sciences", "technology", "research", "national", "health", "faculty"}


def _plain(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    # Letters NFKD leaves alone (đ, ł, ø) still need a plain spelling.
    s = s.translate(str.maketrans({"đ": "d", "Đ": "D", "ł": "l", "Ł": "L", "ø": "o", "Ø": "O"}))
    return re.sub(r"\s+", " ", s).strip().lower()


def paper_id(p: dict) -> str:
    """PMID when there is one, else the DOI, so preprints still have a name."""
    return p.get("pmid") or (f"doi:{p['doi'].lower()}" if p.get("doi") else f"title:{_plain(p.get('title', ''))[:80]}")


def is_collective(a: dict) -> bool:
    return not (a.get("initials") or "").strip() or bool(COLLECTIVE.search(a.get("name") or a.get("last") or ""))


def person(a: dict) -> str | None:
    """'sikiric p' for Predrag Sikirić; None for a collective name."""
    if is_collective(a):
        return None
    last = _plain(a.get("last") or "")
    initial = _plain(a.get("initials") or "")[:1]
    return f"{last} {initial}" if last and initial else None


def _institution_key(part: str) -> str:
    key = _plain(part).replace("&", " and ")
    key = re.sub(r"[^a-z0-9 ]", " ", key)
    key = re.sub(r"\s+", " ", key).strip()
    key = ALIASES.get(key, key)
    key = FACULTY_PREFIX.sub("", key)
    key = FACULTY_SUFFIX.sub(r"\1", key)
    return re.sub(r"^(\w+) university$", r"university of \1", key)  # "zagreb university"


def institution(affiliation: str) -> tuple[str, str]:
    """
    (key, display) for the first university/institute/hospital/college named
    in one affiliation, or ("", "") if none. Departments, streets and postcodes
    are dropped by taking only that one comma-separated part. A name that says
    only what kind of place it is gets the next part (the city) added to its
    key; with no next part it is not used, so it never joins two cities.
    """
    parts = [x.strip().rstrip(".") for x in (affiliation or "").split(";")[0].split(",")]
    for pattern in INSTITUTION:
        for i, part in enumerate(parts):
            if pattern.search(_plain(part)):
                key = _institution_key(part)
                if key and set(key.split()) <= GENERIC:
                    rest = next((_institution_key(x) for x in parts[i + 1:] if _institution_key(x)), "")
                    if not rest:
                        return "", ""
                    key = f"{key} {rest}"
                # Some records run the whole address together with no commas; keep the label short.
                display = part if len(part) <= 70 else part[:70].rsplit(" ", 1)[0] + "…"
                return key, display
    return "", ""


def _lab_institution(p: dict) -> tuple[str, str]:
    """The institution of the last named author; failing that, the nearest author before them who lists one."""
    people = [a for a in p.get("authors") or [] if not is_collective(a)]
    for a in reversed(people):
        key, display = institution(a.get("affiliation") or "")
        if key:
            return key, display
    return "", ""


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        self.parent[self.find(i)] = self.find(j)


def group(papers: list[dict]) -> list[dict]:
    """
    Independent groups, largest first:
    [{"id", "label", "pmids", "institution"}]. `pmids` holds paper_id() values.
    """
    n = len(papers)
    uf = _UnionFind(n)
    people = [[k for k in (person(a) for a in p.get("authors") or []) if k] for p in papers]
    last = [ps[-1] if ps else None for ps in people]
    inst = [_lab_institution(p) for p in papers]

    # Index each signal so joining is linear rather than every pair of papers.
    by_last: dict[str, int] = {}
    by_inst: dict[str, int] = {}
    for i in range(n):
        for key, index in ((last[i], by_last), (inst[i][0], by_inst)):
            if key:
                if key in index:
                    uf.union(i, index[key])
                else:
                    index[key] = i
    author_sets = [set(ps) for ps in people]
    for i in range(n):
        for j in range(i + 1, n):
            if uf.find(i) != uf.find(j) and len(author_sets[i] & author_sets[j]) >= 2:
                uf.union(i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(uf.find(i), []).append(i)
    ordered = sorted(clusters.values(), key=lambda m: (-len(m), m[0]))

    out = []
    for gid, members in enumerate(ordered, 1):
        heads = Counter(last[i] for i in members if last[i])
        insts = Counter(inst[i][0] for i in members if inst[i][0])
        head = heads.most_common(1)[0][0] if heads else None
        key = insts.most_common(1)[0][0] if insts else ""
        display = next((inst[i][1] for i in members if inst[i][0] == key), "") if key else ""
        if head:
            surname, initial = head.rsplit(" ", 1)
            # Show the name as the papers spell it, accents and all.
            shown = next((f"{a['last']} {a['initials'][:1]}" for i in members for a in papers[i]["authors"]
                          if person(a) == head), f"{surname.title()} {initial.upper()}")
            label = f"{shown} lab" + (f", {display}" if display else "")
        else:
            label = display or "Unattributed"
        out.append({"id": gid, "label": label, "pmids": [paper_id(papers[i]) for i in members],
                    "institution": display})
    return out
