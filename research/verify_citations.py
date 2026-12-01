"""Verify every arXiv citation in research/*.md against the live arXiv API.

Checks two things for every citation:

  1. Does the arXiv ID exist?  (a hallucinated ID fails here)
  2. Does the title we attribute to it match the real arXiv record?

Also flags author attributions whose surname does not appear in the real
author list, which is how a paper gets attached to the wrong research group.

Run:  python3 research/verify_citations.py
Exit code 0 = all IDs resolve and no title/author mismatch is unexplained.

The arXiv API is polite: it asks for ~3 s between requests.
"""
from __future__ import annotations

import difflib
import glob
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

API = "http://export.arxiv.org/api/query"
SLEEP = 3.0
TIMEOUT = 60

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = sorted(glob.glob(os.path.join(HERE, "*.md")))

# Citation shapes used in our docs:
#   **Some Title** (arXiv:1234.56789)
#   **"Some Title"** (arXiv:1234.56789, May 2026)
#   | **Row name** | ... | arXiv:1234.56789 | ... |   (table row)
QUOTED = re.compile(r'"([^"]{15,180})"\s*\)?\s*\(?\s*arXiv:(\d{4}\.\d{4,5})')
BOLD = re.compile(r"\*\*([^*]{8,180})\*\*\s*\(?\s*arXiv:(\d{4}\.\d{4,5})")
ROW = re.compile(r"\|\s*\*\*([^*]{4,60})\*\*\s*\|.*?arXiv:(\d{4}\.\d{4,5})")
ANY_ID = re.compile(r"arXiv:(\d{4}\.\d{4,5})")
# An author attribution such as "Karagiannis et al." or "Cohn et al.".
# The "et al." is REQUIRED, so that method nicknames (ECR-Net, TCD-Arena,
# TSCD, CausalBN-Bench, ...) are not mistaken for surnames. Author lists
# without "et al." are checked by the surname rule inside the title branch.
AUTHOR_CLAIM = re.compile(
    r"\*\*([A-Z][A-Za-z\-']+\s+et al\.)[^*]{0,40}?\*\*\s*\(?\s*arXiv:(\d{4}\.\d{4,5})"
)


def fetch_entries(ids: list[str]) -> dict:
    """Query the arXiv API in chunks and return {id: {"title":..., "authors":[...]}}."""
    out: dict = {}
    for start in range(0, len(ids), 40):
        chunk = ids[start:start + 40]
        url = f"{API}?id_list={','.join(chunk)}&max_results=100"
        data = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=TIMEOUT) as fh:
                    data = fh.read().decode("utf-8", "replace")
                break
            except (urllib.error.URLError, OSError) as exc:
                print(f"  retry {start}: {type(exc).__name__} {exc}", flush=True)
                time.sleep(5)
        if data is None:
            print(f"  FAILED chunk {start}", flush=True)
            continue
        entries = re.findall(r"<entry>(.*?)</entry>", data, re.S)
        print(f"  chunk {start}: {len(entries)} entries", flush=True)
        for entry in entries:
            idm = re.search(r"<id>http://arxiv\.org/abs/([^<]+)</id>", entry)
            if not idm:
                continue
            tm = re.search(r"<title>(.*?)</title>", entry, re.S)
            authors = re.findall(r"<name>([^<]+)</name>", entry)
            base = idm.group(1).split("v")[0]
            out[base] = {
                "title": " ".join(tm.group(1).split()) if tm else "",
                "authors": authors,
            }
        time.sleep(SLEEP)
    return out


# Labels that are deliberately NOT paper titles. Each one was checked by hand
# against the arXiv record; the reason is recorded so a reviewer can audit it.
#   key: (arXiv id, exact label text)
#   value: why it is not expected to match the real title
VERIFIED_LABELS = {
    ("2003.03685", "PCMCI+ / LPCMCI"):
        "method names introduced by the cited paper (Runge), not its title",
    ("2304.03382", "DAS (Discovery At Scale)"):
        "method name introduced by the cited paper",
    ("2006.10833", "Amortized CD (AVICI / CSIvA)"):
        "method names introduced by the cited paper",
    ("2404.11341", "Causal Chambers / CausalRivers (temporal)"):
        "row label for a row citing both Causal Chambers and CausalRivers",
    ("2306.16902", "LLM-assisted CD"):
        "our own short name for the cited paper",
    ("2503.17452", "ICLR 2025."):
        "venue tag, not a title",
    ("2306.08946", "Per-edge bootstrap confidence / stability"):
        "our own feature name in a prior-art-vs-our-work table",
    ("2611.17556", "Target-centric scoping (alarm ancestors only)"):
        "our own feature name in a prior-art-vs-our-work table",
    ("2610.22846", "LLM-generated operator-facing explanation"):
        "our own feature name in a prior-art-vs-our-work table",
    ("2306.05836", "Corr2Cause"):
        "method name introduced by the cited paper (Jin et al.)",
    ("2605.25211", "ECR-Net"):
        "method name introduced by the cited paper",
    ("2606.18074", "TSCD"):
        "method name introduced by the cited paper",
    ("2605.03045", "TCD-Arena"):
        "benchmark name introduced by the cited paper",
    ("2511.03168", "UnCLe"):
        "method name introduced by the cited paper",
}


def normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\b(et al|and|the|of|for|in|on|a|an)\b", " ", text)
    return " ".join(text.split())


def title_matches(claimed: str, real: str) -> tuple[bool, float, float]:
    """A claimed title matches when it is a prefix/suffix/substring of the real
    title, or shares enough significant words with it."""
    c, r = normalise(claimed), normalise(real)
    if not c or not r:
        return False, 0.0, 0.0
    if c in r or r in c:
        return True, 1.0, 1.0
    ratio = difflib.SequenceMatcher(None, c, r).ratio()
    cw = set(re.findall(r"[a-z]{4,}", c))
    rw = set(re.findall(r"[a-z]{4,}", r))
    overlap = len(cw & rw) / max(len(cw), 1)
    return (ratio >= 0.62 or overlap >= 0.6), ratio, overlap


def surname_in(claimed: str, authors: list[str]) -> bool:
    """Does the surname we attribute appear in the real author list?"""
    m = re.match(r"([A-Z][A-Za-z\-']+)", claimed.strip())
    if not m:
        return True
    surname = m.group(1).lower()
    for a in authors:
        parts = a.split()
        if not parts:
            continue
        last = parts[-1].lower()
        if last == surname or last.startswith(surname):
            return True
    return False


def main() -> int:
    ids: list[str] = []
    for path in DOCS:
        with open(path) as fh:
            for m in ANY_ID.finditer(fh.read()):
                if m.group(1) not in ids:
                    ids.append(m.group(1))
    print(f"unique arXiv IDs cited in {len(DOCS)} markdown files: {len(ids)}", flush=True)

    print("querying arXiv ...", flush=True)
    real = fetch_entries(ids)

    missing = [i for i in ids if i not in real]
    print(f"\nresolved {len(real)}/{len(ids)}")
    if missing:
        print("NOT FOUND ON ARXIV:")
        for i in missing:
            print("  ", i)

    problems: list[dict] = []
    checked = 0
    for path in DOCS:
        fname = os.path.basename(path)
        with open(path) as fh:
            for lineno, line in enumerate(fh, 1):
                for rx, kind in ((QUOTED, "quoted"), (BOLD, "bold"), (ROW, "row")):
                    for m in rx.finditer(line):
                        claimed, iid = m.group(1), m.group(2)
                        info = real.get(iid)
                        if info is None:
                            continue
                        checked += 1
                        if (iid, claimed.strip()) in VERIFIED_LABELS:
                            continue
                        # A bold author list (e.g. "Karimi, Scholkopf & Valera,
                        # FAccT '21") is checked by the author rule below, not
                        # by the title rule.
                        if surname_in(claimed, info["authors"]) and (
                                "et al." in claimed or "&" in claimed
                                or "," in claimed):
                            continue
                        ok, ratio, overlap = title_matches(claimed, info["title"])
                        if not ok:
                            problems.append({
                                "kind": "title", "file": fname, "line": lineno,
                                "id": iid, "claimed": claimed, "real": info["title"],
                                "ratio": round(ratio, 3), "overlap": round(overlap, 3),
                                "real_authors": info["authors"][:8],
                            })
                for m in AUTHOR_CLAIM.finditer(line):
                    claimed, iid = m.group(1), m.group(2)
                    info = real.get(iid)
                    if info is None:
                        continue
                    if not surname_in(claimed, info["authors"]):
                        problems.append({
                            "kind": "author", "file": fname, "line": lineno,
                            "id": iid, "claimed": claimed, "real": info["title"],
                            "ratio": None, "overlap": None,
                            "real_authors": info["authors"][:8],
                        })

    print(f"\ntitle contexts checked: {checked}")
    print(f"problems found: {len(problems)}")
    for p in problems:
        print()
        print(f"  [{p['kind']}] {p['file']}:L{p['line']}  arXiv:{p['id']}")
        print(f"     claimed: {p['claimed']}")
        print(f"     real   : {p['real']}")
        if p["real_authors"]:
            print(f"     authors: {p['real_authors']}")

    with open(os.path.join(HERE, "citation_verification.json"), "w") as fh:
        json.dump({
            "n_ids": len(ids),
            "n_resolved": len(real),
            "missing_ids": missing,
            "n_title_contexts_checked": checked,
            "problems": problems,
            "records": real,
        }, fh, indent=1)
    print("\nwrote research/citation_verification.json")
    return 1 if (missing or problems) else 0


if __name__ == "__main__":
    raise SystemExit(main())
