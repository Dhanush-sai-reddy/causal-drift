"""Download the Causal Chambers wind-tunnel validation dataset and verify it.

The archive is published with an MD5 checksum.  We verify it after download
and refuse to use a file that does not match.

  curl -sL -o wt_validate_v1.zip \
    https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/wt_validate_v1.zip
  md5sum wt_validate_v1.zip   -> bde214eb50abc801307bf7d4aadcafc9

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/download_chamber.py
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "causalchamber"

URL = ("https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/"
       "wt_validate_v1.zip")
EXPECTED_MD5 = "bde214eb50abc801307bf7d4aadcafc9"


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    if DATA_ROOT.exists() and any(DATA_ROOT.glob("wt_validate_v1/*.csv")):
        print(f"already present: {DATA_ROOT}")
        return 0

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    archive = DATA_ROOT / "wt_validate_v1.zip"

    print(f"downloading {URL}")
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=300) as response:
        with open(archive, "wb") as fh:
            shutil.copyfileobj(response, fh)

    got = md5_of(archive)
    print(f"md5 {got}")
    if got != EXPECTED_MD5:
        print(f"FAILED: expected {EXPECTED_MD5}")
        return 1
    print("checksum OK")

    with zipfile.ZipFile(archive) as zf:
        zf.extractall(DATA_ROOT)
    archive.unlink()
    n_csv = len(list((DATA_ROOT / "wt_validate_v1").glob("*.csv")))
    print(f"extracted {n_csv} csv files into {DATA_ROOT / 'wt_validate_v1'}")
    if n_csv != 28:
        print(f"FAILED: expected 28 csv files, got {n_csv}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
