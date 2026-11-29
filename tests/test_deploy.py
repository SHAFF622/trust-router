"""
What Vercel uploads: every file the function says it needs must survive .vercelignore.

.vercelignore uses gitignore rules, so a bare `data/` drops every folder named
data, and a folder that is dropped cannot have files brought back inside it.
The matcher below follows those rules closely enough for the patterns this
repo uses.
"""

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "node_modules"}  # never part of a deploy, and slow to walk


def _rules() -> list[tuple[bool, bool, bool, str]]:
    """(negated, dir_only, anchored, pattern) for each line of .vercelignore."""
    out = []
    for line in (ROOT / ".vercelignore").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        neg = line.startswith("!")
        line = line[1:] if neg else line
        dir_only = line.endswith("/")
        line = line.rstrip("/")
        if line.startswith("**/"):
            line, anchored = line[3:], "/" in line[3:]
        else:
            anchored = "/" in line
        out.append((neg, dir_only, anchored, line.lstrip("/")))
    return out


def glob_match(path: str, pat: str) -> bool:
    """Glob with path segments: `*` and `?` stay inside one folder, `**` crosses folders."""
    rx = ""
    for tok in re.split(r"(\*\*/?|\*|\?)", pat):
        if tok.startswith("**"):
            rx += "(?:.*/)?" if tok.endswith("/") else ".*"
        elif tok == "*":
            rx += "[^/]*"
        elif tok == "?":
            rx += "[^/]"
        else:
            rx += re.escape(tok)
    return re.fullmatch(rx, path) is not None


def _matches(rule, rel: str, is_dir: bool) -> bool:
    _, dir_only, anchored, pat = rule
    if dir_only and not is_dir:
        return False
    return glob_match(rel if anchored else rel.rsplit("/", 1)[-1], pat)


def ignored(rel: str, rules=None) -> bool:
    """Would .vercelignore leave out this file (path relative to the repo, with /)?"""
    rules = rules if rules is not None else _rules()
    parts = rel.split("/")
    for depth in range(1, len(parts) + 1):
        sub, is_dir = "/".join(parts[:depth]), depth < len(parts)
        out = False
        for rule in rules:
            if _matches(rule, sub, is_dir):
                out = not rule[0]
        if out:
            return True  # a dropped folder takes everything inside it
    return False


def _expand(glob: str) -> list[str]:
    m = re.search(r"\{([^{}]*)\}", glob)
    if not m:
        return [glob]
    return [x for alt in m.group(1).split(",") for x in _expand(glob[:m.start()] + alt + glob[m.end():])]


def _files() -> list[str]:
    out = []
    for dirpath, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP]
        out += [Path(dirpath, f).relative_to(ROOT).as_posix() for f in files]
    return out


def _include_globs() -> list[str]:
    cfg = json.loads((ROOT / "vercel.json").read_text())
    return [g for fn in cfg["functions"].values() for g in _expand(fn.get("includeFiles", ""))]


def test_every_include_glob_matches_an_uploaded_file():
    rules, files = _rules(), _files()
    uploaded = [f for f in files if not ignored(f, rules)]
    for glob in _include_globs():
        hits = [f for f in uploaded if glob_match(f, glob)]
        assert hits, f"includeFiles {glob!r} matches no file that .vercelignore lets through"


def test_saved_topics_are_uploaded_but_chat_history_is_not():
    assert not ignored("data/topics/bpc-157.json")
    assert ignored("data/topics/bpc-157.chat.json")
    assert ignored("data/world.sqlite")
    assert ignored("bixdata/x.csv")
    assert ignored("data/sessions/20261129-000000-abcdef.json")


def test_the_matcher_follows_gitignore_rules():
    rules = [(False, True, False, "data"), (True, True, True, "data/topics")]
    # A bare `data/` drops every folder named data, and one cannot re-include inside it.
    assert ignored("data/topics/a.json", rules)
    assert ignored("safety/data/x.csv", rules)
    rules = [(False, False, True, "data/*"), (True, True, True, "data/topics")]
    assert not ignored("data/topics/a.json", rules)
    assert ignored("data/world.sqlite", rules)
    assert not ignored("safety/data/x.csv", rules)


def test_hosted_function_only_bundles_what_it_imports():
    globs = _include_globs()
    # The hosted site never builds a graph, so it never reaches router.py, the skills or root llm.py.
    for unused in ("router.py", "llm.py", "skills/**"):
        assert unused not in globs


def test_chat_history_is_never_committed():
    assert "data/topics/*.chat.json" in (ROOT / ".gitignore").read_text().split()


def test_workspace_sessions_are_never_committed():
    assert "data/sessions/" in (ROOT / ".gitignore").read_text().split()


def test_no_test_stub_ships_with_the_hosted_function():
    globs = _include_globs()
    # Each workspace module is named, so a stand-in left in the package never reaches the hosted site.
    assert not any(g.startswith("workspace/") and "*" in g for g in globs)
    bundled = [f for f in _files() if not ignored(f) and any(glob_match(f, g) for g in globs)]
    assert {f for f in bundled if f.startswith("workspace/")} == {
        f"workspace/{m}.py" for m in ("__init__", "env", "store", "runlog", "tools", "agent")}
    assert not any("stub" in f for f in bundled)
