"""
Every HTTP response the evidence graph needs, kept on disk.

Searching 500 papers twice should not mean asking NCBI twice. Each response
is saved under vendor/data_cache/evidence/, named by a hash of the URL and its
parameters, and a second request for the same thing is read from disk, unless
the caller asks for a fresh answer (a rebuild searching again).

NCBI allows about three requests a second without a key, so calls to the same
host are spaced out. Busy or failing servers (429, 5xx) get three tries.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

DIR = Path(__file__).resolve().parent.parent / "vendor" / "data_cache" / "evidence"
MIN_GAP = {"eutils.ncbi.nlm.nih.gov": 0.34}  # seconds between calls; ≤3 a second
DEFAULT_GAP = 0.1
TRIES = 3

_last: dict[str, float] = {}
_lock = threading.Lock()


def _transport(url: str, params: dict) -> bytes:
    """The one place a real request is made. Tests replace this."""
    for attempt in range(1, TRIES + 1):
        r = httpx.get(url, params=params, timeout=60, follow_redirects=True)
        if r.status_code == 200:
            return r.content
        if r.status_code == 429 or r.status_code >= 500:
            if attempt < TRIES:
                time.sleep(2 ** attempt)
                continue
        r.raise_for_status()
    raise RuntimeError(f"{url} kept failing")  # unreachable: the last try raises above


TRANSPORT = _transport


def key(url: str, params: dict | None = None) -> str:
    raw = url + "?" + json.dumps(params or {}, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def wait_turn(host: str) -> None:
    """Wait until this host may be called again. Shared by every caller in the process (safety/ too)."""
    gap = MIN_GAP.get(host, DEFAULT_GAP)
    with _lock:
        now = time.monotonic()
        start = max(now, _last.get(host, 0.0) + gap)
        _last[host] = start
    if start > now:
        time.sleep(start - now)


def get(url: str, params: dict | None = None, fresh: bool = False) -> bytes:
    """
    The response body for this URL and parameters, from disk if it was fetched
    before. `fresh` asks the server again and replaces what is on disk.
    """
    params = dict(params or {})
    path = DIR / f"{key(url, params)}.bin"
    if path.exists() and not fresh:
        return path.read_bytes()
    wait_turn(urlparse(url).netloc)
    body = TRANSPORT(url, params)
    DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_bytes(body)
    tmp.replace(path)  # a half-written file must never look like a cached answer
    return body
