"""Download the NASA C-MAPSS turbofan dataset into data/CMaps/.

The dataset is public (NASA Prognostics Center of Excellence, Saxena et al., 2008) and is
NOT redistributed in this repository. The script first tries the official NASA archive and,
if it is unreachable, falls back to a public GitHub mirror of the same text files.

Usage:
    python scripts/download_data.py [--dest data/CMaps]
"""
import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NASA_ZIP = "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
MIRROR = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/"
FILES = [f"{kind}_FD00{i}.txt" for i in range(1, 5) for kind in ("train", "test", "RUL")]


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "energy-based-rul/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def _extract(blob, dest):
    """Extract the C-MAPSS text files from a (possibly nested) zip archive."""
    found = 0
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            base = name.rsplit("/", 1)[-1]
            if base in FILES:
                (dest / base).write_bytes(z.read(name))
                found += 1
            elif name.lower().endswith(".zip"):
                found += _extract(z.read(name), dest)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", type=Path, default=ROOT / "data" / "CMaps")
    dest = ap.parse_args().dest
    dest.mkdir(parents=True, exist_ok=True)
    if all((dest / f).exists() for f in FILES):
        print(f"All files already present in {dest}")
        return
    try:
        print("Downloading the official NASA archive...")
        _extract(_get(NASA_ZIP), dest)
    except Exception as e:                     # network block, moved URL, etc.
        print(f"  official archive not available ({e}); using the GitHub mirror")
    for f in FILES:
        if not (dest / f).exists():
            (dest / f).write_bytes(_get(MIRROR + f))
            print(f"  {f}")
    missing = [f for f in FILES if not (dest / f).exists()]
    if missing:
        raise SystemExit(f"Missing files: {missing}")
    print(f"C-MAPSS ready in {dest}")


if __name__ == "__main__":
    main()
