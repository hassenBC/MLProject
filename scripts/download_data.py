"""Download the data archives from Zenodo into data/ and verify their checksums

Usage: uv run python scripts/download_data.py
"""

from __future__ import annotations

import hashlib
import urllib.request

from change_retrieval.data import DATA

RECORD = "https://zenodo.org/records/25311693/files"
ARCHIVES = {
    "fsc180/FSC180_retrieval.zip": "bea5557fe43206ba6439150ea09a84a9c1a49a46dbadfd45f2919cf25d99d954",
    "cafedino/CAFEDINO.zip": "5dabd20c188054831de1336e3ca200e05869cfbd078a93cdffc3991f20e75c8d",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    for rel, digest in ARCHIVES.items():
        path = DATA / rel
        if path.exists() and sha256(path) == digest:
            print(f"{rel} already present")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {rel} ...")
        urllib.request.urlretrieve(f"{RECORD}/{path.name}?download=1", path)
        if sha256(path) != digest:
            raise SystemExit(f"checksum mismatch for {rel}")
    print("done")


if __name__ == "__main__":
    main()
