"""Download the causRCA dataset and verify it against the published checksum.

Zenodo record 15876410, "causRCA: Real-World Dataset for Causal Discovery
and Root Cause Analysis in Machinery", Apache-2.0.

The record publishes one file:

    dataset_causRCA.zip
    size     3616850 bytes
    checksum md5:5d57a40184697a4c2bf9eef7c385ebb5

We verify that checksum after download and refuse to unpack a file that does
not match, so a corrupted or substituted download cannot silently change a
result.

The API content URL redirects through a bot check, so the download is done
with the record's /files/ form and a browser User-Agent, which is what works.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/scripts/download_causrca.py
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
DATA_ROOT = ROOT / "data"

URL = ("https://zenodo.org/records/15876410/files/"
       "dataset_causRCA.zip?download=1")
EXPECTED_MD5 = "5d57a40184697a4c2bf9eef7c385ebb5"
EXPECTED_SIZE = 3616850
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64)"


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> None:
    """Fetch the archive with curl, which follows the redirect the API URL
    does not."""
    subprocess.run(
        ["curl", "-sL", "--retry", "3", "-A", USER_AGENT, "-o", str(dest), url],
        check=True,
    )


def main() -> int:
    target = DATA_ROOT / "causrca"
    if target.exists() and (target / "expert_graph" / "all_nodes.csv").exists():
        print(f"already present: {target}")
        return 0

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    archive = DATA_ROOT / "dataset_causRCA.zip"

    print(f"downloading {URL}")
    try:
        download(URL, archive)
    except subprocess.CalledProcessError:
        print("curl failed, trying urllib")
        request = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=300) as response:
            with open(archive, "wb") as fh:
                shutil.copyfileobj(response, fh)

    size = archive.stat().st_size
    print(f"size {size} bytes")
    if size != EXPECTED_SIZE:
        print(f"FAILED: expected {EXPECTED_SIZE} bytes")
        return 1

    got = md5_of(archive)
    print(f"md5 {got}")
    if got != EXPECTED_MD5:
        print(f"FAILED: expected {EXPECTED_MD5}")
        return 1
    print("checksum OK")

    # The archive unpacks its contents at the top level (dig_twin/,
    # expert_graph/, real_op/, README_DATASET.md) with no wrapper directory,
    # so extract into a staging folder and move the contents into place.
    staging = DATA_ROOT / "_causrca_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(staging)
    archive.unlink()

    unpacked = DATA_ROOT / "causrca"
    if unpacked.exists():
        shutil.rmtree(unpacked)
    shutil.move(str(staging), str(unpacked))

    nodes_csv = unpacked / "expert_graph" / "all_nodes.csv"
    edges_csv = unpacked / "expert_graph" / "all_edges.csv"
    if not nodes_csv.exists() or not edges_csv.exists():
        print("FAILED: expert_graph/all_nodes.csv or all_edges.csv missing "
              "after unzip")
        return 1
    n_nodes = sum(1 for _ in nodes_csv.open()) - 1
    n_edges = sum(1 for _ in edges_csv.open()) - 1
    n_real_op = len(list((unpacked / "real_op").glob("*.csv")))
    n_dig = sum(1 for _ in (unpacked / "dig_twin").rglob("*.csv"))
    print(f"extracted to {unpacked}:")
    print(f"  expert graph: {n_nodes} nodes, {n_edges} edges")
    print(f"  real_op recordings: {n_real_op}, dig_twin csv files: {n_dig}")
    if n_nodes != 94 or n_edges != 113 or n_real_op != 170:
        print(f"FAILED: unexpected dataset shape (nodes {n_nodes}, "
              f"edges {n_edges}, real_op {n_real_op})")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
