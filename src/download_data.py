"""Download the two public data sets from the UCI Machine Learning Repository into data/raw/.

  Taiwan credit card clients (UCI 350, doi:10.24432/C55S3H)  -> data/raw/default of credit card clients.xls
  Statlog German Credit      (UCI 144, doi:10.24432/C5NC77)  -> data/raw/german/german.data (+ documentation)

Both are licensed CC BY 4.0 by UCI. Files that already exist are left untouched.
Run:   cd src && ../.venv/bin/python download_data.py
"""
import io
import urllib.request
import zipfile

from common import RAW

SOURCES = {
    "taiwan": ("https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip",
               RAW, "default of credit card clients.xls"),
    "german": ("https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip",
               RAW / "german", "german.data"),
}


def fetch(name):
    url, dest, check = SOURCES[name]
    if (dest / check).exists():
        print(f"{name}: already present ({dest / check})")
        return
    dest.mkdir(parents=True, exist_ok=True)
    print(f"{name}: downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "credit-decisions-reproduction"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for member in z.namelist():
            if member.endswith("/") or ".." in member:        # skip folders and unsafe paths
                continue
            (dest / member.split("/")[-1]).write_bytes(z.read(member))
    assert (dest / check).exists(), f"{check} not found in the archive"
    print(f"{name}: saved to {dest}")


if __name__ == "__main__":
    for n in SOURCES:
        fetch(n)
